use super::*;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        crate::hash::mix64(self.0)
    }
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mouklib-store-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn file(&self) -> PathBuf {
        self.0.join("s")
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn key(i: u64) -> Vec<u8> {
    format!("dir{:02}/file{i:06}", i % 17).into_bytes()
}

fn tree_of(n: u64, bits: u32) -> ProllyTree<Vec<u8>> {
    let m: BTreeMap<_, _> = (0..n)
        .map(|i| (key(i), i.to_string().into_bytes()))
        .collect();
    ProllyTree::from_sorted(m, bits)
}

fn same<V: ProllyStored + std::fmt::Debug>(a: &ProllyTree<V>, b: &ProllyTree<V>) {
    assert_eq!(a.root_hash(), b.root_hash());
    assert_eq!(a.len(), b.len());
    assert_eq!(a.height(), b.height());
    assert_eq!(a.iter(), b.iter());
}

/// Nodes of `tree` whose entries are in memory.
fn loaded<V>(tree: &ProllyTree<V>) -> usize {
    fn count<V>(n: &ProllyNode<V>) -> usize {
        match n.body.get() {
            None => 0,
            Some(NodeKind::Leaf(_)) => 1,
            Some(NodeKind::Internal(cs)) => 1 + cs.iter().map(|c| count(&c.child)).sum::<usize>(),
        }
    }
    tree.root.as_ref().map_or(0, |r| count(r))
}

#[test]
fn versions_survive_reopening_with_every_value_type() {
    fn round_trip<V: ProllyStored + std::fmt::Debug>(name: &str, make: impl Fn(u64) -> V) {
        let dir = Dir::new(name);
        for bits in [2, 4, 7] {
            let trees: Vec<_> = [0u64, 1, 2, 40, 3_000]
                .map(|n| {
                    (
                        n.to_string(),
                        ProllyTree::from_sorted((0..n).map(|i| (i.to_be_bytes(), make(i))), bits),
                    )
                })
                .into();
            let mut s = ProllyStore::open(dir.file()).unwrap();
            s.commit_all(trees.iter().map(|(n, t)| (n.as_str(), t)))
                .unwrap();
            drop(s);
            let s = ProllyStore::open(dir.file()).unwrap();
            assert!(!s.rolled_back());
            for (n, t) in &trees {
                let back = s.checkout(n).unwrap().unwrap();
                assert_eq!(back.fanout_mask, t.fanout_mask);
                same(&back, t);
            }
            assert_eq!(s.versions().unwrap().len(), trees.len());
            assert!(s.checkout("nope").unwrap().is_none());
            s.verify().unwrap();
        }
    }
    round_trip("bytes", |i| vec![i as u8; i as usize % 40]);
    round_trip("boxed", |i| {
        vec![i as u8; i as usize % 40].into_boxed_slice()
    });
    round_trip("string", |i| "é".repeat(i as usize % 9));
    round_trip("u64", |i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    round_trip("u32", |i| i as u32);
    round_trip("array", |i| [i as u8; 32]);
    round_trip("unit", |_| ());
}

#[test]
fn random_history_matches_a_model() {
    let dir = Dir::new("model");
    let mut r = Rng(5);
    let mut model: BTreeMap<String, ProllyTree<Vec<u8>>> = BTreeMap::new();
    let mut s = ProllyStore::<Vec<u8>>::open(dir.file()).unwrap();
    for step in 0..400 {
        let name = format!("v{}", r.next() % 60);
        match r.next() % 10 {
            0 => {
                assert_eq!(s.delete(&name).unwrap(), model.remove(&name).is_some());
            }
            1 if step % 5 == 0 => {
                s.compact().unwrap();
            }
            2 => {
                drop(s);
                s = ProllyStore::open(dir.file()).unwrap();
                assert!(!s.rolled_back());
            }
            _ => {
                // Start from a stored version, an in-memory one, or nothing.
                let from = format!("v{}", r.next() % 60);
                let mut t = match r.next() % 3 {
                    0 => s.checkout(&from).unwrap(),
                    1 => model.get(&from).cloned(),
                    _ => None,
                }
                .unwrap_or_else(|| tree_of(r.next() % 600, 3));
                for _ in 0..r.next() % 12 {
                    let k = key(r.next() % 700);
                    if r.next().is_multiple_of(3) {
                        t.remove(&k);
                    } else {
                        t.insert(&k, r.next().to_le_bytes()[..r.next() as usize % 8].to_vec());
                    }
                }
                s.commit(&name, &t).unwrap();
                // Rebuilt from its contents, so that nothing in the model refers to the store.
                let pairs: Vec<_> = t
                    .iter()
                    .into_iter()
                    .map(|(k, v)| (k.to_vec(), v.clone()))
                    .collect();
                let bits = (t.fanout_mask + 1).trailing_zeros();
                let fresh = ProllyTree::from_sorted(pairs, bits);
                assert_eq!(fresh.root_hash(), t.root_hash());
                model.insert(name, fresh);
            }
        }
        if step % 40 == 0 {
            s.verify().unwrap();
        }
        let have = s.versions().unwrap();
        assert!(
            have.iter()
                .map(|v| (&v.name, v.root_hash, v.len))
                .eq(model.iter().map(|(n, t)| (n, t.root_hash(), t.len())))
        );
        let pick = format!("v{}", r.next() % 60);
        match (s.checkout(&pick).unwrap(), model.get(&pick)) {
            (Some(a), Some(b)) => same(&a, b),
            (a, b) => assert!(a.is_none() && b.is_none()),
        }
    }
}

#[test]
fn equal_nodes_are_shared_even_between_unrelated_trees() {
    let dir = Dir::new("sharing");
    let mut s = ProllyStore::open(dir.file()).unwrap();
    let full = s.commit("a", &tree_of(20_000, 4)).unwrap();
    // Built from scratch, under another name, after a restart: only the catalog is written.
    drop(s);
    let mut s = ProllyStore::open(dir.file()).unwrap();
    let mut t = tree_of(20_000, 4);
    let again = s.commit("b", &t).unwrap();
    assert!(again.nodes <= 2 && again.bytes < 400, "{again:?}");
    // One edit writes one path, also when the tree shares no memory with the store's.
    t = tree_of(20_000, 4);
    t.insert(&key(4_321), b"changed".to_vec());
    let edit = s.commit("c", &t).unwrap();
    assert!(edit.nodes <= t.height() as usize + 2, "{edit:?}");
    assert!(edit.bytes * 100 < full.bytes, "{edit:?} {full:?}");
    // Nor does the next edit write more, although most of the tree in memory was found on disk and
    // not written from there.
    t.insert(&key(12_345), b"changed".to_vec());
    assert!(s.commit("c", &t).unwrap().nodes <= t.height() as usize + 2);
    // Nor does committing the same tree again cost more than the catalog entry.
    assert!(s.commit("d", &t).unwrap().nodes <= 2);
    // With one version left, compaction brings the file back to the size of one.
    for name in ["a", "b", "d"] {
        assert!(s.delete(name).unwrap());
    }
    let before = s.file_len();
    let saved = s.compact().unwrap();
    assert!(saved > 0);
    assert_eq!(s.file_len() + saved, before);
    assert!(s.file_len() <= full.bytes + DATA_START + 1_000);
    same(&s.checkout("c").unwrap().unwrap(), &t);
    s.verify().unwrap();
    // The tree in memory still belongs to the file from before, and is recognized all the same.
    t.insert(&key(777), b"changed".to_vec());
    assert!(s.commit("c", &t).unwrap().nodes <= t.height() as usize + 2);
    // The file on disk is as long as the store thinks.
    assert_eq!(std::fs::metadata(dir.file()).unwrap().len(), s.file_len());
}

#[test]
fn only_touched_nodes_are_read() {
    let dir = Dir::new("lazy");
    let mut s = ProllyStore::open(dir.file()).unwrap();
    let a = tree_of(50_000, 4);
    let mut b = a.branch();
    b.insert(&key(123), b"x".to_vec());
    b.remove(&key(40_000));
    s.commit("a", &a).unwrap();
    s.commit("b", &b).unwrap();
    let height = a.height() as usize;

    let t = s.checkout("a").unwrap().unwrap();
    assert_eq!(
        (loaded(&t), t.len(), t.root_hash()),
        (0, 50_000, a.root_hash())
    );
    assert_eq!(t.get(&key(7)), a.get(&key(7)));
    assert_eq!(loaded(&t), height);

    let t = s.checkout("a").unwrap().unwrap();
    let (from, to) = (key(20_000), key(20_100));
    assert_eq!(t.range(&from[..]..&to[..]), a.range(&from[..]..&to[..]));
    assert!(loaded(&t) < 12 * height, "{}", loaded(&t));

    let (x, y) = (
        s.checkout("a").unwrap().unwrap(),
        s.checkout("b").unwrap().unwrap(),
    );
    assert_eq!(x.diff(&y), a.diff(&b));
    assert_eq!(x.diff(&y).len(), 2);
    assert!(
        loaded(&x) + loaded(&y) < 60,
        "{} {}",
        loaded(&x),
        loaded(&y)
    );

    let mut t = s.checkout("a").unwrap().unwrap();
    t.insert(&key(123), b"x".to_vec());
    t.remove(&key(40_000));
    assert_eq!(t.root_hash(), b.root_hash());
    assert!(loaded(&t) < 40);
    let proof = t.prove_inclusion(&key(9)).unwrap();
    assert!(proof.verify(&b.root_hash(), &key(9), b.get(&key(9)).unwrap()));
    let merged = ProllyTree::three_way_merge(&x, &x, &t);
    assert!(merged.conflicts.is_empty());
    assert_eq!(merged.tree.root_hash(), b.root_hash());
}

/// However much one side changed, a merge reads and writes only around what the other changed.
#[test]
fn merges_touch_only_overlapping_changes() {
    let dir = Dir::new("merge");
    let mut s = ProllyStore::open(dir.file()).unwrap();
    let base = tree_of(50_000, 4);
    let (mut ours, mut theirs) = (base.branch(), base.branch());
    for i in (0..50_000).step_by(7) {
        ours.insert(&key(i), b"ours".to_vec());
    }
    theirs.insert(&key(20_002), b"theirs".to_vec());
    theirs.remove(&key(40_003));
    for (name, tree) in [("base", &base), ("ours", &ours), ("theirs", &theirs)] {
        s.commit(name, tree).unwrap();
    }
    let [b, o, t] = ["base", "ours", "theirs"].map(|n| s.checkout(n).unwrap().unwrap());
    let merged = ProllyTree::three_way_merge(&b, &o, &t);
    let read = [&b, &o, &t].map(loaded);
    assert!(read.iter().sum::<usize>() < 60, "{read:?}");
    let commit = s.commit("merged", &merged.tree).unwrap();
    assert!(commit.nodes < 20, "{commit:?}");

    ours.insert(&key(20_002), b"theirs".to_vec());
    ours.remove(&key(40_003));
    assert_eq!(merged.conflicts, []);
    same(&merged.tree, &ours);
}

#[test]
fn trees_outlive_compaction_and_the_store() {
    let dir = Dir::new("outlive");
    let mut s = ProllyStore::open(dir.file()).unwrap();
    let a = tree_of(3_000, 4);
    s.commit("a", &a).unwrap();
    let mut held = s.checkout("a").unwrap().unwrap();
    s.delete("a").unwrap();
    s.compact().unwrap();
    assert_eq!(s.versions().unwrap(), []);
    // Its nodes come from the old file and have to be copied into the new one.
    held.insert(&key(1), b"new".to_vec());
    s.commit("b", &held).unwrap();
    s.verify().unwrap();
    drop(s);
    let s = ProllyStore::<Vec<u8>>::open(dir.file()).unwrap();
    let b = s.checkout("b").unwrap().unwrap();
    drop(s);
    same(&b, &held);
    drop((held, b));

    // A tree known to one store can be committed to another.
    let other = Dir::new("other");
    let mut s1 = ProllyStore::open(dir.file()).unwrap();
    let mut s2 = ProllyStore::open(other.file()).unwrap();
    s1.commit("a", &a).unwrap();
    s2.commit("a", &s1.checkout("a").unwrap().unwrap()).unwrap();
    same(&s2.checkout("a").unwrap().unwrap(), &a);
}

#[test]
fn compact_empty_store_reopens() {
    let dir = Dir::new("compact-empty");
    let mut s = ProllyStore::<u64>::open(dir.file()).unwrap();
    for after_delete in [false, true] {
        if after_delete {
            s.commit("v", &ProllyTree::new()).unwrap();
            assert!(s.delete("v").unwrap());
        }
        s.compact().unwrap();
        drop(s);
        s = ProllyStore::open(dir.file()).unwrap();
        assert!(!s.rolled_back());
        assert_eq!(s.file_len(), DATA_START);
        assert!(s.versions().unwrap().is_empty());
        s.verify().unwrap();
    }
}

#[cfg(unix)]
#[test]
fn compact_through_symlink_uses_the_target_and_its_lock() {
    let dir = Dir::new("compact-symlink");
    let alias = dir.0.join("alias");
    std::os::unix::fs::symlink("s", &alias).unwrap();
    assert_eq!(
        ProllyStore::<u64>::open(&alias).unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
    assert!(alias.is_symlink());
    let s = ProllyStore::<u64>::open(dir.file()).unwrap();
    let locked = |path: &Path| {
        let err = ProllyStore::<u64>::open(path).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::WouldBlock);
    };
    locked(&alias);
    drop(s);

    let mut s = ProllyStore::<u64>::open(&alias).unwrap();
    locked(&dir.file());
    s.compact().unwrap();
    assert!(alias.is_symlink());
    locked(&dir.file());
    s.commit("next", &ProllyTree::new()).unwrap();
    drop(s);
    let s = ProllyStore::<u64>::open(dir.file()).unwrap();
    assert!(s.checkout("next").unwrap().is_some());
}

#[test]
fn a_second_writer_and_foreign_files_are_refused() {
    let dir = Dir::new("refuse");
    let s = ProllyStore::<u64>::open(dir.file()).unwrap();
    let e = ProllyStore::<u64>::open(dir.file()).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::WouldBlock);
    drop(s);
    assert_eq!(
        ProllyStore::<u32>::open(dir.file()).unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    ProllyStore::<u64>::open(dir.file()).unwrap();
    let foreign = dir.0.join("foreign");
    for content in [&b""[..], b"hello", &[7; 20_000]] {
        std::fs::write(&foreign, content).unwrap();
        assert_eq!(
            ProllyStore::<u64>::open(&foreign).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(std::fs::read(&foreign).unwrap(), content);
    }
}

/// Every state a crash can leave behind: any subset of the 512-byte sectors written since the last
/// `fsync` reached the disk.
#[test]
fn a_crash_leaves_the_last_commit() {
    let dir = Dir::new("crash");
    let mut r = Rng(11);
    let (old, mut new) = (tree_of(2_000, 4), tree_of(2_000, 4));
    let mut s = ProllyStore::open(dir.file()).unwrap();
    s.commit("base", &old).unwrap();
    s.commit("v", &old).unwrap();
    let before = std::fs::read(dir.file()).unwrap();
    for i in 0..5 {
        new.insert(&key(i * 300), b"new".to_vec());
    }
    s.commit("v", &new).unwrap();
    drop(s);
    let after = std::fs::read(dir.file()).unwrap();
    let sectors: Vec<usize> = (0..after.len())
        .step_by(512)
        .filter(|&i| before.get(i..i + 512) != Some(&after[i..(i + 512).min(after.len())]))
        .collect();
    assert!(sectors.len() > 10);
    let (mut kept, mut lost) = (0, 0);
    for round in 0..600 {
        let mut disk = before.clone();
        // The file may also have grown only partly.
        let grown = before.len() + r.next() as usize % (after.len() - before.len() + 1);
        disk.resize(if round % 2 == 0 { after.len() } else { grown }, 0);
        for &i in &sectors {
            // Vary the odds, so that nearly complete and nearly empty commits are both common.
            if round != 0 && r.next() % 64 >= [63, 60, 32, 4][round % 4] {
                continue;
            }
            if i < disk.len() {
                let end = (i + 512).min(disk.len());
                disk[i..end].copy_from_slice(&after[i..end]);
            }
        }
        std::fs::write(dir.file(), &disk).unwrap();
        let mut s = ProllyStore::<Vec<u8>>::open(dir.file()).unwrap();
        let hash = s.checkout("v").unwrap().unwrap().root_hash();
        assert!(hash == old.root_hash() || hash == new.root_hash());
        if hash == new.root_hash() {
            kept += 1
        } else {
            lost += 1
        }
        assert_eq!(
            s.checkout("base").unwrap().unwrap().root_hash(),
            old.root_hash()
        );
        s.verify().unwrap();
        if round % 20 == 0 {
            // The store keeps working from wherever it recovered to.
            s.commit("next", &new).unwrap();
            drop(s);
            let s = ProllyStore::<Vec<u8>>::open(dir.file()).unwrap();
            assert!(!s.rolled_back());
            same(&s.checkout("next").unwrap().unwrap(), &new);
            s.verify().unwrap();
        }
    }
    assert!(kept > 0 && lost > 0, "{kept} {lost}");
}

#[test]
fn damage_is_reported_and_never_misread() {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let result = catch_unwind(|| {
        let dir = Dir::new("damage");
        let mut r = Rng(12);
        let tree = tree_of(1_500, 4);
        let mut s = ProllyStore::open(dir.file()).unwrap();
        // The second commit leaves the first one's nodes outside the checksummed tail.
        s.commit("a", &tree).unwrap();
        s.commit("b", &ProllyTree::new()).unwrap();
        drop(s);
        let good = std::fs::read(dir.file()).unwrap();
        let mut reported = 0;
        for _ in 0..300 {
            let mut bad = good.clone();
            let at = DATA_START as usize + r.next() as usize % (bad.len() - DATA_START as usize);
            bad[at] ^= 1 << (r.next() % 8);
            std::fs::write(dir.file(), &bad).unwrap();
            let Ok(s) = ProllyStore::<Vec<u8>>::open(dir.file()) else {
                reported += 1;
                continue;
            };
            reported += (s.verify().is_err() || s.rolled_back()) as usize;
            if let Ok(Some(t)) = s.checkout("a") {
                // Reading either panics or gives the true contents.
                if let Ok(pairs) = catch_unwind(AssertUnwindSafe(|| t.iter())) {
                    assert_eq!(pairs, tree.iter());
                }
            }
        }
        // Only bytes that nothing refers to any more, the first catalog, may go unnoticed.
        assert!(reported > 290, "{reported}");
    });
    std::panic::set_hook(hook);
    result.unwrap();
}
