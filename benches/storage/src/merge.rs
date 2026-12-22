//! Three-way merges of `ProllyTree` against `prolly-map`, both in memory.

use crate::{Rng, median};
use mouklib::prolly::ProllyTree;
use prolly::{Config, Diff, MemStore, Mutation, Prolly, Tree};
use std::collections::BTreeMap;
use std::time::Instant;

const N: u64 = 1_000_000;
/// Whether keys are added and removed, or only values changed, and keys changed by ours and theirs.
const ROWS: [(bool, usize, usize); 7] = [
    (false, 10, 10),
    (false, 1_000, 1_000),
    (false, 100_000, 10),
    (false, 100_000, 100_000),
    (true, 10, 10),
    (true, 100, 100),
    (true, 100_000, 10),
];

type Edits = BTreeMap<[u8; 8], Option<u64>>;

fn key(i: u64) -> [u8; 8] {
    i.wrapping_mul(0x9e37_79b9_7f4a_7c15).to_be_bytes()
}

/// Changes all over the tree, half of them to keys that are new or removed if `keys` is set. The two
/// sides never collide.
fn edits(rng: &mut Rng, keys: bool, side: u64, count: usize) -> Edits {
    let mut out = Edits::new();
    while out.len() < count {
        let i = rng.below(N / 2) * 2 + side;
        match out.len() % 4 {
            0 if keys => out.insert(key(i), None),
            1 if keys => out.insert(key(i + N), Some(i)),
            _ => out.insert(key(i), Some(!i)),
        };
    }
    out
}

/// Median time in ms over half a second and at least 3 runs, unless one takes 10 s.
fn time<R>(mut f: impl FnMut() -> R) -> f64 {
    let mut runs = Vec::new();
    while runs.iter().sum::<f64>() < 500.0 || (runs.len() < 3 && runs[0] < 10_000.0) {
        let t = Instant::now();
        let r = f();
        runs.push(t.elapsed().as_secs_f64() * 1e3);
        drop(r);
    }
    median(runs)
}

pub fn run() {
    let mut rng = Rng(6);
    let mut entries: Vec<_> = (0..N).map(|i| (key(i), i)).collect();
    entries.sort_unstable();
    let base = ProllyTree::from_sorted(entries.iter().copied(), 4);
    let map = Prolly::new(MemStore::new(), Config::default());
    let pairs = entries
        .iter()
        .map(|(k, v)| (k.to_vec(), v.to_le_bytes().to_vec()));
    let map_base = map.build_from_sorted_entries(pairs.collect()).unwrap();

    println!("\n## merge: {N} entries, time of a three-way merge without conflicts\n");
    println!(
        "| change | by ours | by theirs | `ProllyTree` | `prolly-map` | `prolly-map`, diff and batch |"
    );
    println!("|---|---:|---:|---:|---:|---:|");
    for (keys, ours, theirs) in ROWS {
        let sides = [
            edits(&mut rng, keys, 0, ours),
            edits(&mut rng, keys, 1, theirs),
        ];
        let [a, b] = sides.each_ref().map(|edits| {
            let mut t = base.branch();
            for (k, v) in edits {
                match v {
                    Some(v) => t.insert(k, *v),
                    None => t.remove(k),
                };
            }
            t
        });
        let [x, y]: [Tree; 2] = sides.each_ref().map(|edits| {
            let edits = edits.iter().map(|(k, v)| match v {
                Some(v) => Mutation::Upsert {
                    key: k.to_vec(),
                    val: v.to_le_bytes().to_vec(),
                },
                None => Mutation::Delete { key: k.to_vec() },
            });
            map.batch(&map_base, edits.collect()).unwrap()
        });
        // Finds no conflicts, of which there are none here.
        let by_batch = || {
            let changes = map
                .diff(&map_base, &y)
                .unwrap()
                .into_iter()
                .map(|d| match d {
                    Diff::Added { key, val } | Diff::Changed { key, new: val, .. } => {
                        Mutation::Upsert { key, val }
                    }
                    Diff::Removed { key, .. } => Mutation::Delete { key },
                });
            map.batch(&x, changes.collect()).unwrap()
        };

        let merged = ProllyTree::three_way_merge(&base, &a, &b);
        assert!(merged.conflicts.is_empty());
        let other = by_batch();
        for (k, v) in sides.iter().flatten() {
            assert_eq!(merged.tree.get(k), v.as_ref());
            let v = v.map(|v| v.to_le_bytes().to_vec());
            assert_eq!(map.get(&other, k).unwrap(), v);
        }
        println!(
            "| {} | {ours} | {theirs} | {:.3} ms | {:.1} ms | {:.1} ms |",
            if keys { "keys" } else { "values" },
            time(|| ProllyTree::three_way_merge(&base, &a, &b)),
            time(|| map.merge(&map_base, &x, &y, None).unwrap()),
            time(by_batch),
        );
    }
}
