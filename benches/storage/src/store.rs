//! `ProllyStore` against `prolly-map` and `redb`.
//!
//! 1M entries of 8-byte keys and values, then 100 commits of 100 random updates each. Every
//! commit is synced to disk before it counts. `redb` is a plain B+ tree and keeps only the newest
//! version; it is here as the reference for what a durable commit costs.

use crate::{Rng, Scratch, median};
use mouklib::prolly::{ProllyStore, ProllyTree};
use prolly::{BatchOp, Config, FileNodeStore, Mutation, Prolly, Store, Tree};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

const N: u64 = 1_000_000;
const COMMITS: usize = 100;
const UPDATES: usize = 100;
const GETS: usize = 200_000;
/// Nodes of 16 entries on average, the default of `ProllyTree::new`.
const FANOUT_BITS: u32 = 4;

type Batch = Vec<([u8; 8], u64)>;

/// Bytes this process has passed to `write` calls.
fn written() -> f64 {
    let io = std::fs::read_to_string("/proc/self/io").unwrap_or_default();
    let line = io.lines().find_map(|l| l.strip_prefix("wchar: "));
    line.and_then(|l| l.trim().parse().ok()).unwrap_or(f64::NAN)
}

/// Space taken on disk, which for many small files is more than the sum of their lengths.
fn disk(path: &Path) -> f64 {
    use std::os::unix::fs::MetadataExt;
    let meta = path.metadata().unwrap();
    if !meta.is_dir() {
        return meta.blocks() as f64 * 512.0;
    }
    let entries = std::fs::read_dir(path).unwrap();
    meta.blocks() as f64 * 512.0 + entries.map(|e| disk(&e.unwrap().path())).sum::<f64>()
}

#[derive(Default)]
struct Row {
    load: f64,
    loaded: f64,
    commits: Vec<f64>,
    written: f64,
    total: f64,
    reopen: f64,
    get: f64,
    diff: Option<f64>,
}

impl Row {
    fn print(self, name: &str) {
        println!(
            "| {name} | {:.2} s | {:.1} MB | {:.2} ms | {:.0} KB | {:.1} MB | {:.0} us | {:.0} ns | {} |",
            self.load,
            self.loaded / 1e6,
            median(self.commits),
            self.written / COMMITS as f64 / 1e3,
            (self.total - self.loaded) / 1e6,
            self.reopen,
            self.get,
            self.diff.map_or("none".into(), |d| format!("{d:.1} ms")),
        );
    }

    fn load(&mut self, path: &Path, f: impl FnOnce()) {
        let t = Instant::now();
        f();
        self.load = t.elapsed().as_secs_f64();
        self.loaded = disk(path);
    }

    fn commit(&mut self, f: impl FnOnce()) {
        let before = written();
        let t = Instant::now();
        f();
        self.commits.push(t.elapsed().as_secs_f64() * 1e3);
        self.written += written() - before;
    }

    fn gets(&mut self, probes: &[[u8; 8]], expected: u64, get: impl Fn(&[u8; 8]) -> u64) {
        self.get = f64::MAX;
        for _ in 0..3 {
            let t = Instant::now();
            let sum = probes.iter().fold(0u64, |s, k| s.wrapping_add(get(k)));
            self.get = self
                .get
                .min(t.elapsed().as_nanos() as f64 / probes.len() as f64);
            assert_eq!(sum, expected);
        }
    }
}

fn key(i: u64) -> [u8; 8] {
    i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_be_bytes()
}

pub fn run() {
    let mut rng = Rng(4);
    let mut entries: Batch = (0..N).map(|i| (key(i), i)).collect();
    entries.sort_unstable();
    let batches: Vec<Batch> = (0..COMMITS)
        .map(|_| {
            (0..UPDATES)
                .map(|_| (key(rng.below(N)), rng.next_u64()))
                .collect()
        })
        .collect();
    let probes: Vec<[u8; 8]> = (0..GETS).map(|_| key(rng.below(N))).collect();
    let first: HashMap<[u8; 8], u64> = entries.iter().copied().collect();
    let mut newest = first.clone();
    newest.extend(batches.iter().flatten().copied());
    let expected = probes.iter().fold(0u64, |s, k| s.wrapping_add(newest[k]));
    let changed = newest.iter().filter(|(k, v)| first[*k] != **v).count();

    println!(
        "\n## store: {N} entries, then {COMMITS} durable commits of {UPDATES} random updates\n"
    );
    println!(
        "| store | load | size | commit | written per commit | growth over {COMMITS} commits \
         | reopen + first get | warm get | diff first and last version |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    ours(&entries, &batches, &probes, expected, changed);
    prolly_map(&entries, &batches, &probes, expected, changed);
    redb(&entries, &batches, &probes, expected);
}

fn ours(entries: &Batch, batches: &[Batch], probes: &[[u8; 8]], expected: u64, changed: usize) {
    let scratch = Scratch::new("store");
    let path = scratch.path("data.prolly");
    let mut row = Row::default();
    let mut store = ProllyStore::open(&path).unwrap();
    let mut tree = ProllyTree::new();
    row.load(&path, || {
        tree = ProllyTree::from_sorted(entries.iter().copied(), FANOUT_BITS);
        store.commit("0", &tree).unwrap();
    });
    for (i, batch) in batches.iter().enumerate() {
        let name = (i + 1).to_string();
        row.commit(|| {
            for (k, v) in batch {
                tree.insert(k, *v);
            }
            store.commit(&name, &tree).unwrap();
        });
    }
    row.total = disk(&path);
    drop((store, tree));

    let last = COMMITS.to_string();
    let t = Instant::now();
    let store = ProllyStore::<u64>::open(&path).unwrap();
    let tree = store.checkout(&last).unwrap().unwrap();
    tree.get(&probes[0]).unwrap();
    row.reopen = t.elapsed().as_secs_f64() * 1e6;
    let (a, b) = (
        store.checkout("0").unwrap().unwrap(),
        store.checkout(&last).unwrap().unwrap(),
    );
    let t = Instant::now();
    assert_eq!(a.diff(&b).len(), changed);
    row.diff = Some(t.elapsed().as_secs_f64() * 1e3);
    row.gets(probes, expected, |k| *tree.get(k).unwrap());
    row.print("ProllyStore, all versions kept");
}

const NODES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("nodes");

/// `prolly-map` nodes in a `redb` table. Nodes wait in memory until the version is complete and
/// are then written in one transaction, which is the cheapest durable commit this pair allows.
struct NodesInRedb {
    db: Database,
    pending: Mutex<HashMap<Vec<u8>, Vec<u8>>>,
}

impl NodesInRedb {
    fn open(path: &Path) -> Self {
        let db = Database::create(path).unwrap();
        let tx = db.begin_write().unwrap();
        tx.open_table(NODES).unwrap();
        tx.commit().unwrap();
        Self {
            db,
            pending: Mutex::default(),
        }
    }

    fn commit(&self, name: &str, tree: &Tree) {
        let tx = self.db.begin_write().unwrap();
        {
            let mut table = tx.open_table(NODES).unwrap();
            for (k, v) in self.pending.lock().unwrap().drain() {
                table.insert(&k[..], &v[..]).unwrap();
            }
            table
                .insert(name.as_bytes(), tree.root.as_ref().unwrap().as_bytes())
                .unwrap();
        }
        tx.commit().unwrap();
    }

    fn checkout(&self, name: &str) -> Tree {
        let bytes = Store::get(self, name.as_bytes()).unwrap().unwrap();
        Tree {
            root: Some(prolly::Cid(bytes.try_into().unwrap())),
            config: Config::default(),
        }
    }
}

impl Store for NodesInRedb {
    type Error = redb::Error;

    fn get(&self, key: &[u8]) -> Result<Option<Vec<u8>>, redb::Error> {
        if let Some(v) = self.pending.lock().unwrap().get(key) {
            return Ok(Some(v.clone()));
        }
        let table = self.db.begin_read()?.open_table(NODES)?;
        Ok(table.get(key)?.map(|v| v.value().to_vec()))
    }

    fn put(&self, key: &[u8], value: &[u8]) -> Result<(), redb::Error> {
        self.pending
            .lock()
            .unwrap()
            .insert(key.to_vec(), value.to_vec());
        Ok(())
    }

    fn delete(&self, key: &[u8]) -> Result<(), redb::Error> {
        self.pending.lock().unwrap().remove(key);
        Ok(())
    }

    fn batch(&self, ops: &[BatchOp]) -> Result<(), redb::Error> {
        ops.iter().try_for_each(|op| match op {
            BatchOp::Upsert { key, value } => self.put(key, value),
            BatchOp::Delete { key } => self.delete(key),
        })
    }
}

fn prolly_map(
    entries: &Batch,
    batches: &[Batch],
    probes: &[[u8; 8]],
    expected: u64,
    changed: usize,
) {
    fn contest<S: Store>(
        name: &str,
        path: &Path,
        data: (&Batch, &[Batch], &[[u8; 8]]),
        answers: (u64, usize),
        open: impl Fn() -> Prolly<S>,
        save: impl Fn(&Prolly<S>, &str, &Tree),
        checkout: impl Fn(&Prolly<S>, &str) -> Tree,
    ) {
        let (entries, batches, probes) = data;
        let mut row = Row::default();
        let map = open();
        let mut tree = map.create();
        row.load(path, || {
            let entries = entries
                .iter()
                .map(|(k, v)| (k.to_vec(), v.to_le_bytes().to_vec()));
            tree = map.build_from_sorted_entries(entries.collect()).unwrap();
            save(&map, "0", &tree);
        });
        for (i, batch) in batches.iter().enumerate() {
            let name = (i + 1).to_string();
            row.commit(|| {
                let updates = batch.iter().map(|(k, v)| Mutation::Upsert {
                    key: k.to_vec(),
                    val: v.to_le_bytes().to_vec(),
                });
                tree = map.batch(&tree, updates.collect()).unwrap();
                save(&map, &name, &tree);
            });
        }
        row.total = disk(path);
        drop(map);

        let last = COMMITS.to_string();
        let t = Instant::now();
        let map = open();
        let tree = checkout(&map, &last);
        map.get(&tree, &probes[0]).unwrap().unwrap();
        row.reopen = t.elapsed().as_secs_f64() * 1e6;
        let base = checkout(&map, "0");
        let t = Instant::now();
        assert_eq!(map.diff(&base, &tree).unwrap().len(), answers.1);
        row.diff = Some(t.elapsed().as_secs_f64() * 1e3);
        row.gets(probes, answers.0, |k| {
            u64::from_le_bytes(map.get(&tree, k).unwrap().unwrap().try_into().unwrap())
        });
        row.print(name);
    }

    let data = (entries, batches, probes);
    let answers = (expected, changed);
    let scratch = Scratch::new("prolly-map-redb");
    let path = scratch.path("nodes.redb");
    contest(
        "prolly-map on redb, all versions kept",
        &path,
        data,
        answers,
        || Prolly::new(NodesInRedb::open(&path), Config::default()),
        |map, name, tree| map.store().commit(name, tree),
        |map, name| map.store().checkout(name),
    );
    let scratch = Scratch::new("prolly-map-files");
    contest(
        "prolly-map on its FileNodeStore, all versions kept",
        &scratch.0,
        data,
        answers,
        || Prolly::new(FileNodeStore::open(&scratch.0).unwrap(), Config::default()),
        |map, name, tree| map.publish_named_root(name.as_bytes(), tree).unwrap(),
        |map, name| map.load_named_root(name.as_bytes()).unwrap().unwrap(),
    );
}

fn redb(entries: &Batch, batches: &[Batch], probes: &[[u8; 8]], expected: u64) {
    const DATA: TableDefinition<[u8; 8], u64> = TableDefinition::new("data");
    let scratch = Scratch::new("redb");
    let path = scratch.path("data.redb");
    let mut row = Row::default();
    let db = Database::create(&path).unwrap();
    let insert = |batch: &Batch| {
        let tx = db.begin_write().unwrap();
        {
            let mut table = tx.open_table(DATA).unwrap();
            for (k, v) in batch {
                table.insert(k, v).unwrap();
            }
        }
        tx.commit().unwrap();
    };
    row.load(&path, || insert(entries));
    for batch in batches {
        row.commit(|| insert(batch));
    }
    row.total = disk(&path);
    drop(db);

    let t = Instant::now();
    let db = Database::open(&path).unwrap();
    let table = db.begin_read().unwrap().open_table(DATA).unwrap();
    table.get(&probes[0]).unwrap().unwrap();
    row.reopen = t.elapsed().as_secs_f64() * 1e6;
    row.gets(probes, expected, |k| table.get(k).unwrap().unwrap().value());
    row.print("redb, newest version only");
}
