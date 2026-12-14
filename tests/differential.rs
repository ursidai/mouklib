//! Exhaustive differential property tests, drop/leak checks, adversarial hash-collision
//! stress tests, and edge-case verification for every module in `mouklib`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use mouklib::art::ArtMap;
use mouklib::bit_trie::BitTrie64;
use mouklib::cache::SieveCache;
use mouklib::elias_fano::EliasFano;
use mouklib::f14::{F14Set, F14ValueMap, F14VectorMap};
use mouklib::filter::{BinaryFuse8, BinaryFuse16, BlockedSimdBloom};
use mouklib::ops;
use mouklib::stree::{STreeMapU32, STreeU32, STreeU64};

/// Deterministic fast PRNG (xoshiro256++ / splitmix64) for reproducible fuzzing.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Adversarial hasher forcing 100% hash collisions onto chunk 0 / same tag!
#[derive(Clone, Copy, Default)]
struct AdversarialZeroBuildHasher;
struct AdversarialZeroHasher;
impl Hasher for AdversarialZeroHasher {
    fn finish(&self) -> u64 {
        0
    }
    fn write(&mut self, _bytes: &[u8]) {}
}
impl BuildHasher for AdversarialZeroBuildHasher {
    type Hasher = AdversarialZeroHasher;
    fn build_hasher(&self) -> Self::Hasher {
        AdversarialZeroHasher
    }
}

/// Tracks exact live allocations to catch memory leaks or double drops.
struct DropToken {
    id: u64,
    live: Arc<AtomicUsize>,
}
impl Clone for DropToken {
    fn clone(&self) -> Self {
        self.live.fetch_add(1, Ordering::Relaxed);
        Self {
            id: self.id,
            live: Arc::clone(&self.live),
        }
    }
}
impl DropToken {
    fn new(id: u64, live: &Arc<AtomicUsize>) -> Self {
        live.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            live: Arc::clone(live),
        }
    }
}
impl Drop for DropToken {
    fn drop(&mut self) {
        let prev = self.live.fetch_sub(1, Ordering::Relaxed);
        assert!(prev > 0, "DOUBLE DROP DETECTED for token {}", self.id);
    }
}

// ============================================================================
// 1. F14ValueMap, F14Set, F14VectorMap
// ============================================================================

#[test]
fn f14_value_map_differential_and_churn() {
    let mut rng = Rng::new(0xF140_0001);
    let mut map = F14ValueMap::new();
    let mut reference = HashMap::new();

    assert!(map.is_empty());
    assert_eq!(map.num_chunks(), 0); // Zero allocation on empty!

    // 100,000 mixed insert / overwrite / remove / lookup ops across bounded keyspace
    // to trigger heavy churn and verify zero-tombstone behavior!
    for step in 0..100_000usize {
        let k = rng.next_u64() % 4_000;
        let op = rng.next_u32() % 10;
        if op < 5 {
            let v = rng.next_u64();
            assert_eq!(map.insert(k, v), reference.insert(k, v));
        } else if op < 8 {
            assert_eq!(map.remove(&k), reference.remove(&k));
        } else if op == 8 {
            assert_eq!(map.get(&k), reference.get(&k));
        } else {
            let delta = rng.next_u64() % 100;
            *map.entry(k)
                .and_modify(|x| *x = x.wrapping_add(delta))
                .or_insert(delta) += 1;
            *reference
                .entry(k)
                .and_modify(|x| *x = x.wrapping_add(delta))
                .or_insert(delta) += 1;
        }
        if step % 10_000 == 0 {
            assert_eq!(map.len(), reference.len());
        }
    }

    assert_eq!(map.len(), reference.len());
    for (&k, &v) in &reference {
        assert_eq!(map.get(&k), Some(&v));
    }

    // Verify AMAC batch lookup matches 100% on hits & misses.
    let queries: Vec<u64> = (0..5_000).map(|i| i as u64).collect();
    let batch = map.get_batch(&queries);
    for (q, res) in queries.iter().zip(batch.iter()) {
        assert_eq!(*res, reference.get(q));
    }

    // Verify iter(), iter_mut(), clone(), PartialEq.
    let cloned = map.clone();
    assert_eq!(map, cloned);
    assert_eq!(map.iter().count(), reference.len());
    for (_, v) in map.iter_mut() {
        *v = v.wrapping_add(7);
    }
    for (&k, &v) in &reference {
        assert_eq!(map.get(&k), Some(&v.wrapping_add(7)));
    }
}

#[test]
fn f14_value_map_adversarial_collisions_and_overflow_saturation() {
    // 400 keys all hashing to 0 -> forces 28+ full chunks & overflow_count saturation (> 255)!
    let mut map = F14ValueMap::with_hasher(AdversarialZeroBuildHasher);
    let mut reference = HashMap::new();
    for i in 0..400u64 {
        assert_eq!(map.insert(i, i * 3), reference.insert(i, i * 3));
    }
    for i in 0..400u64 {
        assert_eq!(map.get(&i), Some(&(i * 3)));
    }
    // Delete half, reinsert different keys, verify every single lookup.
    for i in (0..400u64).step_by(2) {
        assert_eq!(map.remove(&i), reference.remove(&i));
    }
    for i in 1000..1200u64 {
        assert_eq!(map.insert(i, i + 1), reference.insert(i, i + 1));
    }
    let queries: Vec<u64> = (0..1300).collect();
    let batch = map.get_batch(&queries);
    for (q, res) in queries.iter().zip(batch.iter()) {
        assert_eq!(*res, reference.get(q));
    }
}

#[test]
fn f14_value_map_drop_and_leak_safety() {
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut map = F14ValueMap::new();
        for i in 0..500u64 {
            map.insert(i, DropToken::new(i, &live));
        }
        assert_eq!(live.load(Ordering::Relaxed), 500);
        // Overwrite half.
        for i in 0..250u64 {
            map.insert(i, DropToken::new(i + 1000, &live));
        }
        assert_eq!(live.load(Ordering::Relaxed), 500);
        // Remove 100.
        for i in 0..100u64 {
            assert!(map.remove(&i).is_some());
        }
        assert_eq!(live.load(Ordering::Relaxed), 400);
        // Partial IntoIter drop!
        let mut it = map.into_iter();
        for _ in 0..50 {
            assert!(it.next().is_some());
        }
        // `it` drops here and must drop remaining 350 items!
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "Memory leak in F14ValueMap!"
    );
}

#[test]
fn f14_set_and_vector_map_differential() {
    let mut set = F14Set::new();
    for i in 0..1000u32 {
        assert!(set.insert(i));
    }
    assert!(!set.insert(42));
    assert_eq!(set.len(), 1000);
    for i in (0..1000u32).step_by(2) {
        assert!(set.remove(&i));
    }
    assert_eq!(set.len(), 500);

    // F14VectorMap differential test + dense slice integrity + 2-stage AMAC batch!
    let mut rng = Rng::new(0xF14B_ECE5);
    let mut vmap = F14VectorMap::new();
    let mut reference = HashMap::new();

    for _ in 0..60_000 {
        let k = rng.next_u64() % 3_000;
        let op = rng.next_u32() % 10;
        if op < 5 {
            let v = format!("val_{}", rng.next_u32());
            assert_eq!(vmap.insert(k, v.clone()), reference.insert(k, v));
        } else if op < 8 {
            assert_eq!(vmap.remove(&k), reference.remove(&k));
        } else {
            assert_eq!(vmap.get(&k), reference.get(&k));
        }
    }
    assert_eq!(vmap.len(), reference.len());
    assert_eq!(vmap.as_slice().len(), reference.len());
    for (k, v) in vmap.as_slice() {
        assert_eq!(reference.get(k), Some(v));
        assert_eq!(vmap.get(k), Some(v));
    }

    let queries: Vec<u64> = (0..3_500).collect();
    let batch = vmap.get_batch(&queries);
    for (q, res) in queries.iter().zip(batch.iter()) {
        assert_eq!(*res, reference.get(q));
    }

    // Adversarial collision test on F14VectorMap.
    let mut adv = F14VectorMap::with_hasher(AdversarialZeroBuildHasher);
    for i in 0..200u64 {
        adv.insert(i, i * 10);
    }
    for i in (0..200u64).step_by(3) {
        assert_eq!(adv.remove(&i), Some(i * 10));
    }
    for i in 0..200u64 {
        let expected = if i % 3 == 0 { None } else { Some(&(i * 10)) };
        assert_eq!(adv.get(&i), expected);
    }
}

// ============================================================================
// 2. SieveCache
// ============================================================================

#[test]
fn sieve_cache_semantics_and_drop_safety() {
    let mut cache = SieveCache::new(3);
    cache.insert("a", 1);
    cache.insert("b", 2);
    cache.insert("c", 3);
    // Shared `&self` get marks "a" visited without mutating list order!
    assert_eq!(cache.get(&"a"), Some(&1));
    // Insert "d": hand starts at tail ("a"), clears "a"'s visited bit, moves to "b" (unvisited) -> evicts "b"!
    cache.insert("d", 4);
    assert_eq!(cache.peek(&"b"), None);
    assert_eq!(cache.peek(&"a"), Some(&1));
    assert_eq!(cache.peek(&"c"), Some(&3));
    assert_eq!(cache.peek(&"d"), Some(&4));

    // Stress & drop check.
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut c = SieveCache::new(128);
        let mut rng = Rng::new(0x51E7_E001);
        for i in 0..50_000u64 {
            let k = rng.next_u64() % 512;
            match rng.next_u32() % 10 {
                0..=5 => {
                    let _ = c.get(&k);
                }
                6..=8 => {
                    c.insert(k, DropToken::new(i, &live));
                }
                _ => {
                    let _ = c.remove(&k);
                }
            }
            assert!(c.len() <= 128);
            assert_eq!(live.load(Ordering::Relaxed), c.len());
        }
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "Memory leak in SieveCache!"
    );
}

// ============================================================================
// 3. STreeU32, STreeU64, STreeMapU32
// ============================================================================

#[test]
fn stree_u32_and_u64_exact_match_across_all_boundaries() {
    let mut rng = Rng::new(0x57EE_0032);
    let sizes = [
        0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 255, 256, 257, 4096, 4097, 20_000,
    ];

    for &n in &sizes {
        let mut data: Vec<u32> = (0..n).map(|_| rng.next_u32()).collect();
        // Inject edge values including 0, u32::MAX, and duplicates.
        if n >= 3 {
            data[0] = 0;
            data[1] = u32::MAX;
            data[2] = u32::MAX;
        }
        if n >= 10 {
            let dup = data[5];
            data[6] = dup;
            data[7] = dup;
        }
        data.sort_unstable();

        let tree = STreeU32::from_sorted(&data);
        assert_eq!(tree.len(), n);
        for (i, &val) in data.iter().enumerate() {
            assert_eq!(tree.get(i), Some(val));
        }
        assert_eq!(tree.get(n), None);

        let mut queries = vec![0u32, 1, u32::MAX - 1, u32::MAX];
        for _ in 0..200 {
            queries.push(rng.next_u32());
            if n > 0 {
                let sample = data[rng.next_usize(n)];
                queries.push(sample);
                queries.push(sample.saturating_sub(1));
                queries.push(sample.saturating_add(1));
            }
        }

        let batch = tree.lower_bound_batch(&queries);
        for (q, &b_idx) in queries.iter().zip(batch.iter()) {
            let expected = data.partition_point(|&k| k < *q);
            let s_idx = tree.lower_bound(*q);
            assert_eq!(s_idx, expected, "STreeU32 scalar mismatch n={n} q={q}");
            assert_eq!(b_idx, expected, "STreeU32 batch mismatch n={n} q={q}");
        }
    }

    // STreeU64 boundary test.
    for &n in &[0usize, 1, 7, 8, 9, 63, 64, 65, 513, 10_000] {
        let mut data: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        if n >= 2 {
            data[0] = 0;
            data[1] = u64::MAX;
        }
        data.sort_unstable();
        let tree = STreeU64::from_sorted(&data);
        let queries: Vec<u64> = (0..300)
            .map(|i| match i {
                0 => 0,
                1 => u64::MAX,
                _ if n > 0 && i % 3 == 0 => data[rng.next_usize(n)],
                _ => rng.next_u64(),
            })
            .collect();
        let batch = tree.lower_bound_batch(&queries);
        for (q, &b_idx) in queries.iter().zip(batch.iter()) {
            let expected = data.partition_point(|&k| k < *q);
            assert_eq!(tree.lower_bound(*q), expected);
            assert_eq!(b_idx, expected);
        }
    }

    // STreeMapU32 test.
    let pairs: Vec<(u32, u64)> = (0..1000u32).map(|k| (k * 3, (k as u64) * 100)).collect();
    let smap = STreeMapU32::from_sorted_pairs(pairs);
    assert_eq!(smap.get(0), Some(&0));
    assert_eq!(smap.get(30), Some(&1000));
    assert_eq!(smap.get(31), None);
    assert_eq!(smap.lower_bound(31), Some((33, &1100)));
}

// ============================================================================
// 4. BitTrie64
// ============================================================================

#[test]
fn bit_trie64_differential_vs_btreeset() {
    let universe = 300_000u32; // Spans all 4 levels (> 262,144)!
    let mut trie = BitTrie64::with_universe(universe);
    let mut reference = BTreeSet::new();
    let mut rng = Rng::new(0xB177_41E0);

    // Boundary keys across level transitions.
    for k in [0u32, 1, 63, 64, 4095, 4096, 262_143, 262_144, universe - 1] {
        assert_eq!(trie.insert(k), reference.insert(k));
    }

    for _ in 0..30_000 {
        let k = rng.next_u32() % universe;
        match rng.next_u32() % 10 {
            0..=3 => assert_eq!(trie.insert(k), reference.insert(k)),
            4..=6 => assert_eq!(trie.remove(k), reference.remove(&k)),
            7 => assert_eq!(trie.contains(k), reference.contains(&k)),
            8 => {
                let expected = reference.range(k..).next().copied();
                assert_eq!(trie.successor(k), expected);
            }
            _ => {
                let expected = reference.range(..=k).next_back().copied();
                assert_eq!(trie.predecessor(k), expected);
            }
        }
    }

    assert_eq!(trie.len(), reference.len());
    assert_eq!(trie.min(), reference.first().copied());
    assert_eq!(trie.max(), reference.last().copied());
    let trie_vec: Vec<u32> = trie.iter().collect();
    let ref_vec: Vec<u32> = reference.iter().copied().collect();
    assert_eq!(trie_vec, ref_vec);

    // Range query check.
    let range_trie: Vec<u32> = trie.range(4090, 262_200).collect();
    let range_ref: Vec<u32> = reference.range(4090..=262_200).copied().collect();
    assert_eq!(range_trie, range_ref);

    // Union & intersect check.
    let mut other = BitTrie64::with_universe(universe);
    let mut other_ref = BTreeSet::new();
    for _ in 0..5_000 {
        let k = rng.next_u32() % universe;
        other.insert(k);
        other_ref.insert(k);
    }
    let mut u_trie = trie.clone();
    u_trie.union_with(&other);
    let u_ref: Vec<u32> = reference.union(&other_ref).copied().collect();
    assert_eq!(u_trie.iter().collect::<Vec<_>>(), u_ref);

    let mut i_trie = trie.clone();
    i_trie.intersect_with(&other);
    let i_ref: Vec<u32> = reference.intersection(&other_ref).copied().collect();
    assert_eq!(i_trie.iter().collect::<Vec<_>>(), i_ref);

    // Pop min / max.
    while let Some(m) = i_trie.pop_min() {
        assert_eq!(Some(m), reference.contains(&m).then_some(m));
    }
    assert!(i_trie.is_empty());
}

// ============================================================================
// 5. EliasFano
// ============================================================================

#[test]
fn elias_fano_compression_random_access_and_next_geq() {
    // Edge cases: empty, zeros, single u64::MAX, duplicates.
    let empty = EliasFano::from_sorted(&[]);
    assert!(empty.is_empty());
    assert_eq!(empty.get(0), None);
    assert_eq!(empty.next_geq(0), None);

    let zeros = EliasFano::from_sorted(&[0, 0, 0, 0]);
    assert_eq!(zeros.iter().collect::<Vec<_>>(), vec![0, 0, 0, 0]);
    assert_eq!(zeros.next_geq(0), Some((0, 0)));
    assert_eq!(zeros.next_geq(1), None);

    let max_only = EliasFano::from_sorted(&[u64::MAX]);
    assert_eq!(max_only.get(0), Some(u64::MAX));
    assert_eq!(max_only.next_geq(0), Some((0, u64::MAX)));
    assert_eq!(max_only.next_geq(u64::MAX), Some((0, u64::MAX)));

    // Realistic 50,000 sorted document IDs with gaps and duplicates.
    let mut rng = Rng::new(0xE11A_5FA0);
    let mut data = Vec::with_capacity(50_000);
    let mut cur = 0u64;
    for _ in 0..50_000 {
        let gap = match rng.next_u32() % 20 {
            0 => 0, // duplicate
            1..=15 => (rng.next_u32() % 64) as u64,
            _ => (rng.next_u32() % 5000) as u64,
        };
        cur += gap;
        data.push(cur);
    }

    let ef = EliasFano::from_sorted(&data);
    assert_eq!(ef.len(), data.len());
    // Must compress significantly better than 64 bits/element!
    assert!(
        ef.bits_per_element() < 16.0,
        "expected < 16 bpe, got {}",
        ef.bits_per_element()
    );

    // Exhaustive `get(i)` verification across ALL 50,000 elements.
    for (i, &expected) in data.iter().enumerate() {
        assert_eq!(ef.get(i), Some(expected), "get({i}) mismatch");
    }
    // Exhaustive `iter()` verification.
    assert_eq!(ef.iter().collect::<Vec<_>>(), data);

    // 10,000 `next_geq` queries verified against `partition_point`.
    let max_v = *data.last().unwrap();
    for t in 0..10_000 {
        let q = match t {
            0 => 0,
            1 => max_v,
            2 => max_v + 1,
            3 => u64::MAX,
            _ if t % 2 == 0 => data[rng.next_usize(data.len())],
            _ => rng.next_u64() % (max_v + 100),
        };
        let expected_idx = data.partition_point(|&x| x < q);
        let expected = data.get(expected_idx).map(|&v| (expected_idx, v));
        assert_eq!(ef.next_geq(q), expected, "next_geq({q}) mismatch");
    }
}

// ============================================================================
// 6. ArtMap (Adaptive Radix Tree)
// ============================================================================

#[test]
fn art_map_differential_prefixes_growth_shrink_and_amac() {
    let mut art = ArtMap::new();
    let mut reference = BTreeMap::new();

    // Test tricky prefix chains, empty key, embedded NULs, long >16-byte prefixes!
    let special_keys: &[&[u8]] = &[
        b"",
        b"\0",
        b"\0\0",
        b"a",
        b"ab",
        b"abc",
        b"abcd",
        b"abce",
        b"https://example.com/api/v1/users/profile/settings/alpha",
        b"https://example.com/api/v1/users/profile/settings/beta",
        b"https://example.com/api/v1/users/profile/other",
        b"https://example.com/api/v1/users/profile",
        b"https://example.com/api/v1/users/profile_extra",
        b"https://example.com/api/v1/x",
        b"https://example.com/api/v1",
        b"https://example.com/api/v2/items",
        b"https://example.org/api/v1/users/profile/settings/alpha",
    ];
    for (i, &k) in special_keys.iter().enumerate() {
        assert_eq!(
            art.insert(k, i as u64),
            reference.insert(k.to_vec(), i as u64)
        );
    }

    // Force Node4 -> Node16 -> Node48 -> Node256 promotion on a single branch!
    for b in 0..=255u8 {
        let key = vec![b'x', b'y', b'z', b, 0x42];
        assert_eq!(
            art.insert(&key, 1000 + b as u64),
            reference.insert(key, 1000 + b as u64)
        );
    }

    // Randomized workload with shared prefixes + mutations + deletions.
    let mut rng = Rng::new(0xA470_0001);
    let prefixes = [
        "users/",
        "users/admin/",
        "users/guest/",
        "orders/2026/",
        "orders/2026/q4/",
        "metrics/cpu/core/",
    ];
    for _ in 0..25_000 {
        let p = prefixes[rng.next_usize(prefixes.len())];
        let suffix = rng.next_u32() % 400;
        let key = format!("{p}{suffix:04}").into_bytes();
        match rng.next_u32() % 10 {
            0..=5 => {
                let v = rng.next_u64();
                assert_eq!(art.insert(&key, v), reference.insert(key, v));
            }
            6..=7 => {
                assert_eq!(art.remove(&key), reference.remove(&key));
            }
            _ => {
                assert_eq!(art.get(&key), reference.get(&key));
            }
        }
    }

    // Force Node256 -> Node48 -> Node16 -> Node4 -> Leaf shrink!
    for b in 0..=254u8 {
        let key = vec![b'x', b'y', b'z', b, 0x42];
        assert_eq!(art.remove(&key), reference.remove(&key));
    }

    assert_eq!(art.len(), reference.len());

    // Exact lexicographical order check!
    let art_ordered: Vec<(Vec<u8>, u64)> =
        art.iter_vec().into_iter().map(|(k, &v)| (k, v)).collect();
    let ref_ordered: Vec<(Vec<u8>, u64)> = reference.iter().map(|(k, &v)| (k.clone(), v)).collect();
    assert_eq!(art_ordered, ref_ordered);

    // Prefix scan check!
    for p in [
        "users/",
        "orders/2026/",
        "https://example.com/api/v1/",
        "nonexistent/",
    ] {
        let got: Vec<(Vec<u8>, u64)> = art
            .prefix_scan(p.as_bytes())
            .into_iter()
            .map(|(k, &v)| (k, v))
            .collect();
        let expected: Vec<(Vec<u8>, u64)> = reference
            .iter()
            .filter(|(k, _)| k.starts_with(p.as_bytes()))
            .map(|(k, &v)| (k.clone(), v))
            .collect();
        assert_eq!(got, expected, "prefix_scan({p}) mismatch");
    }

    // AMAC batch lookup check!
    let batch_keys: Vec<Vec<u8>> = reference
        .keys()
        .take(500)
        .cloned()
        .chain((0..200).map(|i| format!("missing/{i}").into_bytes()))
        .collect();
    let batch = art.get_batch(&batch_keys);
    for (k, res) in batch_keys.iter().zip(batch.iter()) {
        assert_eq!(*res, reference.get(k));
    }

    // first(), last(), lower_bound(), range() exhaustive differential checks!
    assert_eq!(
        art.first().map(|(k, &v)| (k.to_vec(), v)),
        reference.first_key_value().map(|(k, &v)| (k.clone(), v))
    );
    assert_eq!(
        art.last().map(|(k, &v)| (k.to_vec(), v)),
        reference.last_key_value().map(|(k, &v)| (k.clone(), v))
    );

    let all_keys: Vec<Vec<u8>> = reference.keys().cloned().collect();
    let mut probe_keys: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\0".to_vec(),
        b"a".to_vec(),
        b"ab".to_vec(),
        b"abb".to_vec(),
        b"https://example.com/api/v1/users/profile/settings/alpha".to_vec(),
        b"https://example.com/api/v1/users/profile/settings/alphb".to_vec(),
        b"users/".to_vec(),
        b"users/admin/0050".to_vec(),
        b"users/guest/9999".to_vec(),
        b"zzzzz".to_vec(),
    ];
    for i in (0..all_keys.len()).step_by((all_keys.len() / 25).max(1)) {
        probe_keys.push(all_keys[i].clone());
    }

    for k in &probe_keys {
        let got_lb = art.lower_bound(k).map(|(bk, &v)| (bk.to_vec(), v));
        let exp_lb = reference
            .range(k.clone()..)
            .next()
            .map(|(bk, &v)| (bk.clone(), v));
        assert_eq!(got_lb, exp_lb, "lower_bound mismatch for {k:?}");
    }

    // Test all bound combinations (Included/Excluded/Unbounded) against BTreeMap::range.
    use std::ops::Bound;
    type BoundCase<'a> = (
        Bound<&'a [u8]>,
        Bound<&'a [u8]>,
        Bound<Vec<u8>>,
        Bound<Vec<u8>>,
    );
    for a in &probe_keys[..12] {
        for b in &probe_keys[..12] {
            if a <= b {
                let pairs: &[BoundCase<'_>] = &[
                    (
                        Bound::Included(a.as_slice()),
                        Bound::Included(b.as_slice()),
                        Bound::Included(a.clone()),
                        Bound::Included(b.clone()),
                    ),
                    (
                        Bound::Included(a.as_slice()),
                        Bound::Excluded(b.as_slice()),
                        Bound::Included(a.clone()),
                        Bound::Excluded(b.clone()),
                    ),
                    (
                        Bound::Excluded(a.as_slice()),
                        Bound::Included(b.as_slice()),
                        Bound::Excluded(a.clone()),
                        Bound::Included(b.clone()),
                    ),
                    (
                        Bound::Excluded(a.as_slice()),
                        Bound::Excluded(b.as_slice()),
                        Bound::Excluded(a.clone()),
                        Bound::Excluded(b.clone()),
                    ),
                ];
                for (sa, eb, ra, rb) in pairs {
                    if matches!((sa, eb), (Bound::Excluded(_), Bound::Excluded(_))) && a == b {
                        // BTreeMap panics on (Excluded(x), Excluded(x)); ArtMap returns empty.
                        assert_eq!(art.range((*sa, *eb)).count(), 0);
                        continue;
                    }
                    let got: Vec<(Vec<u8>, u64)> = art
                        .range((*sa, *eb))
                        .map(|(k, &v)| (k.to_vec(), v))
                        .collect();
                    let exp: Vec<(Vec<u8>, u64)> = reference
                        .range((ra.clone(), rb.clone()))
                        .map(|(k, &v)| (k.clone(), v))
                        .collect();
                    assert_eq!(got, exp, "range({sa:?}, {eb:?}) mismatch");
                }
            } else {
                // Reversed range: ArtMap returns empty without panicking.
                assert_eq!(art.range(a.as_slice()..=b.as_slice()).count(), 0);
            }
        }
    }
    // Unbounded start and end ranges.
    assert_eq!(
        art.range(..b"users/".as_slice())
            .map(|(k, &v)| (k.to_vec(), v))
            .collect::<Vec<_>>(),
        reference
            .range(..b"users/".to_vec())
            .map(|(k, &v)| (k.clone(), v))
            .collect::<Vec<_>>()
    );
    assert_eq!(
        art.range(b"users/".as_slice()..)
            .map(|(k, &v)| (k.to_vec(), v))
            .collect::<Vec<_>>(),
        reference
            .range(b"users/".to_vec()..)
            .map(|(k, &v)| (k.clone(), v))
            .collect::<Vec<_>>()
    );
}

#[test]
fn art_map_drop_leak_clone_deep_stack_and_special_value_types() {
    use mouklib::prefetch::CacheAligned;

    // 1. Exhaustive DropToken leak / double-drop test across splits, overwrites, shrinks, clone, clear.
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut art = ArtMap::new();
        let mut rng = Rng::new(0xA470_D409);

        // Prefix chain & long >16B shared prefix keys.
        for k in [
            b"".as_slice(),
            b"a",
            b"ab",
            b"abc",
            b"long/shared/prefix/exceeding/sixteen/bytes/one",
            b"long/shared/prefix/exceeding/sixteen/bytes/two",
            b"long/shared/prefix/exceeding/eight/branch",
        ] {
            art.insert(k, DropToken::new(1, &live));
        }

        // Grow to Node256 then shrink back down.
        for b in 0..=255u8 {
            art.insert(&[b'p', b'r', b'e', b], DropToken::new(b as u64, &live));
        }
        assert_eq!(live.load(Ordering::Relaxed), art.len());

        for i in 0..10_000u64 {
            let bucket = rng.next_u32() % 300;
            let k = format!("k/{bucket:04}/sub/{:02}", rng.next_u32() % 5).into_bytes();
            match rng.next_u32() % 10 {
                0..=5 => {
                    art.insert(&k, DropToken::new(i, &live));
                }
                6..=8 => {
                    let _ = art.remove(&k);
                }
                _ => {
                    if let Some(v) = art.get_mut(&k) {
                        v.id = i;
                    }
                }
            }
            assert_eq!(live.load(Ordering::Relaxed), art.len());
        }

        // Deep clone + drop clone!
        let cloned = art.clone();
        assert_eq!(live.load(Ordering::Relaxed), art.len() + cloned.len());
        assert_eq!(
            art.iter()
                .map(|(k, v)| (k.to_vec(), v.id))
                .collect::<Vec<_>>(),
            cloned
                .iter()
                .map(|(k, v)| (k.to_vec(), v.id))
                .collect::<Vec<_>>()
        );
        drop(cloned);
        assert_eq!(live.load(Ordering::Relaxed), art.len());

        for b in 0..=255u8 {
            let _ = art.remove(&[b'p', b'r', b'e', b]);
        }
        assert_eq!(live.load(Ordering::Relaxed), art.len());

        art.clear();
        assert_eq!(art.len(), 0);
        assert_eq!(live.load(Ordering::Relaxed), 0);

        // Re-insert after clear to ensure clean reuse.
        art.insert(b"after_clear", DropToken::new(99, &live));
        assert_eq!(live.load(Ordering::Relaxed), 1);
    }
    assert_eq!(live.load(Ordering::Relaxed), 0, "Memory leak in ArtMap!");

    // 2. Deep > 40-level tree spilling FrameStack inline buffer.
    {
        let mut deep = ArtMap::new();
        let mut ref_bt = BTreeMap::new();
        for len in 1..=60usize {
            let mut k1 = vec![b'a'; len];
            let mut k2 = vec![b'a'; len];
            k2[len - 1] = b'b';
            deep.insert(&k1, len as u64);
            ref_bt.insert(k1.clone(), len as u64);
            deep.insert(&k2, (len + 100) as u64);
            ref_bt.insert(k2, (len + 100) as u64);
            k1.push(b'c');
            deep.insert(&k1, (len + 200) as u64);
            ref_bt.insert(k1, (len + 200) as u64);
        }
        let got: Vec<(Vec<u8>, u64)> = deep.iter().map(|(k, &v)| (k.to_vec(), v)).collect();
        let exp: Vec<(Vec<u8>, u64)> = ref_bt.iter().map(|(k, &v)| (k.clone(), v)).collect();
        assert_eq!(got, exp, "deep FrameStack spill iter mismatch");
    }

    // 3. Zero-sized value `V = ()` and over-aligned 64B `V = CacheAligned<u64>`.
    {
        let mut zst = ArtMap::<()>::new();
        zst.insert(b"", ());
        zst.insert(b"hello", ());
        zst.insert(b"hello/world", ());
        assert_eq!(zst.get(b""), Some(&()));
        assert_eq!(zst.get(b"hello"), Some(&()));
        assert_eq!(zst.remove(b"hello"), Some(()));
        assert_eq!(zst.len(), 2);

        let mut aligned = ArtMap::<CacheAligned<u64>>::new();
        for i in 0..100u64 {
            let k = format!("aligned/{i:04}");
            aligned.insert(k.as_bytes(), CacheAligned(i * 7));
        }
        for i in 0..100u64 {
            let k = format!("aligned/{i:04}");
            let v = aligned.get(k.as_bytes()).unwrap();
            assert_eq!((v as *const CacheAligned<u64>).addr() % 64, 0);
            assert_eq!(v.0, i * 7);
        }
    }
}

// ============================================================================
// 7. Probabilistic Filters (BlockedSimdBloom, BinaryFuse8, BinaryFuse16)
// ============================================================================

#[test]
fn filters_zero_false_negatives_and_empirical_fpr() {
    let n = 50_000usize;
    let keys: Vec<u64> = (0..n as u64).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    let absent: Vec<u64> = (n as u64..(2 * n) as u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9))
        .collect();

    // BlockedSimdBloom
    let mut bloom = BlockedSimdBloom::with_fpr(n, 0.01);
    for &k in &keys {
        bloom.insert(&k);
    }
    for &k in &keys {
        assert!(bloom.contains(&k), "BlockedSimdBloom false negative!");
    }
    let batch_hits = bloom.contains_batch(&keys[..1000]);
    assert!(batch_hits.iter().all(|&b| b));
    let fp_bloom = absent.iter().filter(|&&k| bloom.contains(&k)).count();
    let fpr_bloom = fp_bloom as f64 / absent.len() as f64;
    assert!(
        fpr_bloom < 0.025,
        "BlockedSimdBloom FPR too high: {fpr_bloom}"
    );

    // BinaryFuse8 (including duplicate input keys!)
    let mut keys_with_dups = keys.clone();
    keys_with_dups.extend_from_slice(&keys[..500]);
    let fuse8 = BinaryFuse8::from_keys(&keys_with_dups);
    assert_eq!(fuse8.len(), n);
    assert!(
        fuse8.bits_per_key() < 10.5,
        "BinaryFuse8 bits/key too large: {}",
        fuse8.bits_per_key()
    );
    for &k in &keys {
        assert!(fuse8.contains(&k), "BinaryFuse8 false negative!");
    }
    let fp8 = absent.iter().filter(|&&k| fuse8.contains(&k)).count();
    let fpr8 = fp8 as f64 / absent.len() as f64;
    assert!(fpr8 < 0.01, "BinaryFuse8 FPR too high: {fpr8}");

    // BinaryFuse16
    let fuse16 = BinaryFuse16::from_keys(&keys);
    for &k in &keys {
        assert!(fuse16.contains(&k), "BinaryFuse16 false negative!");
    }
    let fp16 = absent.iter().filter(|&&k| fuse16.contains(&k)).count();
    let fpr16 = fp16 as f64 / absent.len() as f64;
    assert!(fpr16 < 0.001, "BinaryFuse16 FPR too high: {fpr16}");

    // Edge cases: empty and 1-key BinaryFuse.
    let empty_f = BinaryFuse8::from_keys::<u64>(&[]);
    assert!(!empty_f.contains(&0u64));
    let one_f = BinaryFuse8::from_keys(&[42u64]);
    assert!(one_f.contains(&42u64));
}

// ============================================================================
// 8. SIMD Processing Kernels (`ops`)
// ============================================================================

#[test]
fn ops_filter_partition_intersect_radix_sort_and_prefix_sum() {
    let mut rng = Rng::new(0x0F50_51AD);
    let lengths = [
        0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 1000, 20_003,
    ];

    for &n in &lengths {
        let data: Vec<u32> = (0..n)
            .map(|i| match i {
                0 => 0,
                1 => u32::MAX,
                2 => i32::MAX as u32,
                3 => (i32::MAX as u32) + 1,
                _ => rng.next_u32(),
            })
            .collect();

        // Filter GT / LT / Range
        let thresh = u32::MAX / 2;
        let mut out = vec![0u32; n];
        let k_gt = ops::filter_gt_u32(&data, thresh, &mut out);
        let exp_gt: Vec<u32> = data.iter().copied().filter(|&x| x > thresh).collect();
        assert_eq!(&out[..k_gt], exp_gt.as_slice(), "filter_gt_u32 n={n}");

        let k_lt = ops::filter_lt_u32(&data, thresh, &mut out);
        let exp_lt: Vec<u32> = data.iter().copied().filter(|&x| x < thresh).collect();
        assert_eq!(&out[..k_lt], exp_lt.as_slice(), "filter_lt_u32 n={n}");

        let lo = u32::MAX / 4;
        let hi = (u32::MAX / 4) * 3;
        let k_rng = ops::filter_range_u32(&data, lo, hi, &mut out);
        let exp_rng: Vec<u32> = data
            .iter()
            .copied()
            .filter(|&x| x >= lo && x <= hi)
            .collect();
        assert_eq!(&out[..k_rng], exp_rng.as_slice(), "filter_range_u32 n={n}");

        // Bitmask compress
        let words = n.div_ceil(64).max(1);
        let bitmask: Vec<u64> = (0..words).map(|_| rng.next_u64()).collect();
        let k_cm = ops::compress_u32_by_bitmask(&data, &bitmask, &mut out);
        let exp_cm: Vec<u32> = data
            .iter()
            .enumerate()
            .filter(|(i, _)| (bitmask[i >> 6] & (1u64 << (i & 63))) != 0)
            .map(|(_, &x)| x)
            .collect();
        assert_eq!(
            &out[..k_cm],
            exp_cm.as_slice(),
            "compress_u32_by_bitmask n={n}"
        );

        // Two-way partition
        let mut part = data.clone();
        let split = ops::partition_u32(&mut part, thresh);
        assert!(part[..split].iter().all(|&x| x < thresh));
        assert!(part[split..].iter().all(|&x| x >= thresh));
        let mut sorted_part = part.clone();
        let mut sorted_orig = data.clone();
        sorted_part.sort_unstable();
        sorted_orig.sort_unstable();
        assert_eq!(
            sorted_part, sorted_orig,
            "partition multiset mismatch n={n}"
        );

        // Radix sort u32 & i32
        let mut r32 = data.clone();
        ops::radix_sort_u32(&mut r32);
        assert_eq!(r32, sorted_orig, "radix_sort_u32 n={n}");

        let mut i32_data: Vec<i32> = data.iter().map(|&x| x as i32).collect();
        let mut i32_exp = i32_data.clone();
        i32_exp.sort_unstable();
        ops::radix_sort_i32(&mut i32_data);
        assert_eq!(i32_data, i32_exp, "radix_sort_i32 n={n}");

        // Prefix sum u32
        let mut ps = data.clone();
        ops::prefix_sum_u32_in_place(&mut ps);
        let mut exp_ps = Vec::with_capacity(n);
        let mut acc = 0u32;
        for &x in &data {
            acc = acc.wrapping_add(x);
            exp_ps.push(acc);
        }
        assert_eq!(ps, exp_ps, "prefix_sum_u32 n={n}");
    }

    // u64 / i64 filter, radix sort, prefix sum
    for &n in &[0usize, 1, 7, 8, 9, 64, 65, 10_007] {
        let data: Vec<u64> = (0..n)
            .map(|i| match i {
                0 => 0,
                1 => u64::MAX,
                2 => i64::MAX as u64,
                3 => (i64::MAX as u64) + 1,
                _ => rng.next_u64(),
            })
            .collect();
        let mut out = vec![0u64; n];
        let k = ops::filter_gt_u64(&data, u64::MAX / 2, &mut out);
        let exp: Vec<u64> = data.iter().copied().filter(|&x| x > u64::MAX / 2).collect();
        assert_eq!(&out[..k], exp.as_slice());

        let mut r64 = data.clone();
        let mut exp64 = data.clone();
        exp64.sort_unstable();
        ops::radix_sort_u64(&mut r64);
        assert_eq!(r64, exp64);

        let mut i64_data: Vec<i64> = data.iter().map(|&x| x as i64).collect();
        let mut i64_exp = i64_data.clone();
        i64_exp.sort_unstable();
        ops::radix_sort_i64(&mut i64_data);
        assert_eq!(i64_data, i64_exp);

        let mut ps64 = data.clone();
        ops::prefix_sum_u64_in_place(&mut ps64);
        let mut acc = 0u64;
        for (&got, &orig) in ps64.iter().zip(data.iter()) {
            acc = acc.wrapping_add(orig);
            assert_eq!(got, acc);
        }
    }

    // Sorted-set intersection (balanced + skewed/galloping + disjoint + identical)
    for (na, nb) in [(0, 10), (1, 1), (100, 100), (10_000, 10_000), (200, 50_000)] {
        let mut a: Vec<u32> = (0..na).map(|_| rng.next_u32() % 40_000).collect();
        let mut b: Vec<u32> = (0..nb).map(|_| rng.next_u32() % 40_000).collect();
        a.sort_unstable();
        a.dedup();
        b.sort_unstable();
        b.dedup();

        let mut got = Vec::new();
        let added = ops::intersect_sorted_u32(&a, &b, &mut got);
        assert_eq!(added, got.len());

        let set_b: BTreeSet<u32> = b.iter().copied().collect();
        let expected: Vec<u32> = a.iter().copied().filter(|x| set_b.contains(x)).collect();
        assert_eq!(got, expected, "intersect_sorted_u32 ({na}, {nb})");

        let a64: Vec<u64> = a.iter().map(|&x| x as u64).collect();
        let b64: Vec<u64> = b.iter().map(|&x| x as u64).collect();
        let mut got64 = Vec::new();
        ops::intersect_sorted_u64(&a64, &b64, &mut got64);
        let exp64: Vec<u64> = expected.iter().map(|&x| x as u64).collect();
        assert_eq!(got64, exp64, "intersect_sorted_u64 ({na}, {nb})");
    }
}

// ============================================================================
// 9. TDigest (Folly-grade Merging Digest with Radix-Sorted Compression)
// ============================================================================

#[test]
fn tdigest_tail_accuracy_and_associative_merge() {
    use mouklib::tdigest::TDigest;

    let mut rng = Rng::new(0x7D16_E570);
    let n = 100_000usize;
    let mut samples = Vec::with_capacity(n);
    for _ in 0..n {
        // Uniform [0, 1000) + heavy exponential-like tail
        let u = (rng.next_u64() as f64) / (u64::MAX as f64);
        let x = -((1.0 - u).max(1e-12)).ln() * 100.0; // Exponential(mean=100)
        samples.push(x);
    }

    let mut td = TDigest::new(150.0);
    td.add_batch(&samples);
    td.add(f64::NAN);
    td.add(f64::INFINITY);

    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);

    for &q in &[0.01, 0.1, 0.5, 0.9, 0.95, 0.99, 0.999] {
        let exact = sorted[((q * (n as f64)) as usize).min(n - 1)];
        let est = td.quantile(q);
        let rel_err = (est - exact).abs() / exact.max(1.0);
        assert!(
            rel_err < 0.03,
            "TDigest quantile({q}) too inaccurate: est={est:.3} exact={exact:.3} rel_err={rel_err:.4}"
        );
    }

    // Verify CDF inverse consistency.
    let p99 = td.quantile(0.99);
    let cdf_at_p99 = td.cdf(p99);
    assert!((cdf_at_p99 - 0.99).abs() < 0.005, "CDF(p99) = {cdf_at_p99}");

    // Verify associative parallel merge matches single-digest accuracy!
    let mut td_a = TDigest::new(150.0);
    let mut td_b = TDigest::new(150.0);
    td_a.add_batch(&samples[..n / 2]);
    td_b.add_batch(&samples[n / 2..]);
    td_a.merge(&td_b);
    assert!((td_a.count() - n as f64).abs() < 1e-6);
    let merged_p99 = td_a.quantile(0.99);
    let exact_p99 = sorted[(0.99 * n as f64) as usize];
    assert!(
        (merged_p99 - exact_p99).abs() / exact_p99 < 0.03,
        "Merged TDigest p99={merged_p99:.3} vs exact={exact_p99:.3}"
    );
}

// ============================================================================
// 10. UltraLogLog (VLDB 2024 Cardinality Estimator)
// ============================================================================

#[test]
fn ultraloglog_accuracy_across_orders_of_magnitude_and_merge() {
    use mouklib::ultraloglog::UltraLogLog;

    let mut ull = UltraLogLog::new(12); // 4 KiB -> ~1.2% std error
    assert_eq!(ull.estimate(), 0.0);

    // Check small cardinalities (1, 10, 100), medium (10k), large (500k) with duplicates!
    let mut rng = Rng::new(0x0110_6106);
    let mut seen = 0usize;
    for &target in &[1usize, 10, 100, 1_000, 10_000, 100_000, 500_000] {
        while seen < target {
            let x = seen as u64;
            ull.add(&x);
            // Insert duplicates too — must not bias estimate!
            if seen.is_multiple_of(3) {
                ull.add(&x);
            }
            seen += 1;
        }
        let est = ull.estimate();
        let rel_err = (est - target as f64).abs() / (target as f64);
        assert!(
            rel_err < 0.03,
            "UltraLogLog(p=12) at n={target}: est={est:.2} rel_err={rel_err:.4}"
        );
    }

    // Verify exact merge homomorphism: merge(A, B) == union(A U B) byte-for-byte!
    let mut a = UltraLogLog::new(10);
    let mut b = UltraLogLog::new(10);
    let mut combined = UltraLogLog::new(10);
    for _ in 0..20_000 {
        let x = rng.next_u64();
        a.add(&x);
        combined.add(&x);
    }
    for _ in 0..20_000 {
        let x = rng.next_u64();
        b.add(&x);
        combined.add(&x);
    }
    a.merge(&b);
    assert_eq!(
        a, combined,
        "UltraLogLog merge must be an exact homomorphism!"
    );
}

// ============================================================================
// 11. PGM-Index (VLDB 2020 Optimal Learned Index + AVX-512 Local Search)
// ============================================================================

#[test]
fn pgm_index_exact_match_and_compression() {
    use mouklib::pgm::PgmIndex;

    let mut rng = Rng::new(0x0641_0DE0);

    // Test empty, tiny, duplicates, extreme u64::MAX, and skewed real-world timestamps!
    let empty = PgmIndex::build(&[], 16);
    assert_eq!(empty.lower_bound(&[], 42), 0);

    let single = [u64::MAX];
    let pgm1 = PgmIndex::build(&single, 16);
    assert_eq!(pgm1.lower_bound(&single, 0), 0);
    assert_eq!(pgm1.lower_bound(&single, u64::MAX), 0);

    // 200,000 realistic monotonically increasing timestamps with bursts + gaps + duplicates.
    let n = 200_000usize;
    let mut data = Vec::with_capacity(n);
    let mut t = 1_700_000_000_000u64;
    for i in 0..n {
        if i % 50 != 0 {
            t += (rng.next_u32() % 50) as u64;
        }
        if i % 10_000 == 0 {
            t += 500_000; // burst gap!
        }
        data.push(t);
    }

    let pgm = PgmIndex::build(&data, 32);
    // PGM index should be massively smaller than the 1.6 MiB data slice!
    assert!(
        pgm.index_bytes() < 32_768,
        "PGM index unexpectedly large: {} bytes ({} segments)",
        pgm.index_bytes(),
        pgm.total_segments()
    );

    let mut queries = vec![0u64, data[0], data[0] - 1, *data.last().unwrap(), u64::MAX];
    for _ in 0..10_000 {
        let sample = data[rng.next_usize(n)];
        queries.push(sample);
        queries.push(sample.wrapping_add(rng.next_u32() as u64 % 100));
    }

    let mut batch_out = vec![0usize; queries.len()];
    pgm.lower_bound_batch_into(&data, &queries, &mut batch_out);

    for (q, &b_idx) in queries.iter().zip(batch_out.iter()) {
        let expected = data.partition_point(|&k| k < *q);
        let got = pgm.lower_bound(&data, *q);
        assert_eq!(got, expected, "PGM scalar mismatch for q={q}");
        assert_eq!(b_idx, expected, "PGM AMAC mismatch for q={q}");
    }
}

// ============================================================================
// 12. ElasticHashMap (2025 Optimal Open Addressing at 95% Load Factor)
// ============================================================================

#[test]
fn elastic_hashmap_95_percent_load_differential_and_drop() {
    use mouklib::elastic::ElasticHashMap;

    let mut rng = Rng::new(0xE1A5_71C0);
    let mut emap = ElasticHashMap::with_capacity_and_load(50_000, 0.95);
    let mut reference = HashMap::new();

    // Fill right up to ~95% load!
    for i in 0..50_000u64 {
        let k = rng.next_u64();
        assert_eq!(emap.insert(k, i), reference.insert(k, i));
    }
    let stats = emap.stats();
    assert!(stats.load_factor > 0.70, "unexpected low load: {stats:?}");
    assert_eq!(emap.len(), reference.len());

    // Delete 10,000, insert 15,000 more, update 5,000.
    let existing: Vec<u64> = reference.keys().copied().take(15_000).collect();
    for &k in &existing[..10_000] {
        assert_eq!(emap.remove(&k), reference.remove(&k));
    }
    for &k in &existing[10_000..15_000] {
        assert_eq!(emap.insert(k, 999_999), reference.insert(k, 999_999));
    }
    for i in 0..15_000u64 {
        let k = rng.next_u64();
        assert_eq!(
            emap.insert(k, i + 100_000),
            reference.insert(k, i + 100_000)
        );
    }

    assert_eq!(emap.len(), reference.len());
    let queries: Vec<u64> = reference
        .keys()
        .copied()
        .take(5_000)
        .chain((0..2_000).map(|_| rng.next_u64()))
        .collect();
    let mut batch_out = vec![None; queries.len()];
    emap.get_batch_into(&queries, &mut batch_out);
    for (q, res) in queries.iter().zip(batch_out.iter()) {
        assert_eq!(emap.get(q), reference.get(q));
        assert_eq!(*res, reference.get(q));
    }

    // Drop / leak check.
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut dm = ElasticHashMap::with_capacity_and_load(500, 0.95);
        for i in 0..600u64 {
            dm.insert(i, DropToken::new(i, &live));
        }
        for i in 0..200u64 {
            assert!(dm.remove(&i).is_some());
        }
        assert_eq!(live.load(Ordering::Relaxed), 400);
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "Memory leak in ElasticHashMap!"
    );
}

// ============================================================================
// 13. ConcurrentF14U64Map & ShardedF14Map (Multi-threaded Stress Test)
// ============================================================================

#[test]
fn concurrent_f14_multithreaded_linearizability_and_resize() {
    use mouklib::concurrent::{ConcurrentF14U64Map, ShardedF14Map};
    use std::thread;

    let map = Arc::new(ConcurrentF14U64Map::new());
    let n_threads = 8usize;
    let per_thread = 10_000u64;

    // Concurrent inserts causing multiple concurrent shard resizes + concurrent readers!
    let mut handles = Vec::new();
    for tid in 0..n_threads {
        let m = Arc::clone(&map);
        handles.push(thread::spawn(move || {
            let base = (tid as u64) * 100_000;
            for i in 0..per_thread {
                let k = base + i;
                assert_eq!(m.insert(k, k ^ 0x5555), None);
                assert_eq!(m.get(k), Some(k ^ 0x5555));
            }
            // Concurrent reads across other threads' key ranges while others write/resize!
            for i in 0..per_thread {
                let other_k = (((tid + 1) % n_threads) as u64) * 100_000 + i;
                if let Some(v) = m.get(other_k) {
                    assert_eq!(v, other_k ^ 0x5555, "Torn read detected!");
                }
            }
            // Remove half of own keys.
            for i in (0..per_thread).step_by(2) {
                let k = base + i;
                assert_eq!(m.remove(k), Some(k ^ 0x5555));
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    assert_eq!(map.len(), n_threads * (per_thread as usize / 2));
    for tid in 0..n_threads {
        let base = (tid as u64) * 100_000;
        for i in 0..per_thread {
            let k = base + i;
            let expected = if i % 2 == 0 { None } else { Some(k ^ 0x5555) };
            assert_eq!(map.get(k), expected);
        }
    }

    // Generic ShardedF14Map test.
    let smap = Arc::new(ShardedF14Map::new());
    let mut sh = Vec::new();
    for tid in 0..4usize {
        let m = Arc::clone(&smap);
        sh.push(thread::spawn(move || {
            for i in 0..1000 {
                let k = format!("t{tid}_k{i}");
                m.insert(k.clone(), i as u64);
                assert_eq!(m.get_cloned(&k), Some(i as u64));
            }
        }));
    }
    for h in sh {
        h.join().unwrap();
    }
    assert_eq!(smap.len(), 4_000);
}

// ============================================================================
// 14. UddSketch (IEEE Access 2020 — Bounded-Memory Provable Relative-Error Quantiles)
// ============================================================================

#[test]
fn uddsketch_signed_collapse_and_merge_guarantees() {
    use mouklib::uddsketch::UddSketch;

    let mut rng = Rng::new(0x0DD5_CE7C);
    let n = 50_000usize;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        // Wide dynamic range spanning negative, zero, and positive exponential tails!
        let x = if i % 25 == 0 {
            0.0
        } else {
            let u = (rng.next_u64() as f64) / (u64::MAX as f64);
            let mag = (-((1.0 - u).max(1e-10)).ln() * 500.0).max(0.01);
            if i % 4 == 0 { -mag } else { mag }
        };
        samples.push(x);
    }

    let max_buckets = 128;
    let mut udd = UddSketch::new(0.005, max_buckets);
    udd.add_batch(&samples);
    assert!(udd.num_buckets() <= max_buckets);
    assert_eq!(udd.count(), n as u64);

    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);

    let alpha = udd.current_alpha();
    for &q in &[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999] {
        let exact = sorted[((q * (n as f64)).ceil() as usize)
            .saturating_sub(1)
            .min(n - 1)];
        let est = udd.quantile(q);
        if exact.abs() > 1e-6 {
            let rel_err = (est - exact).abs() / exact.abs();
            assert!(
                rel_err <= alpha + 1e-6,
                "UDDSketch violated worst-case alpha={alpha:.4} at q={q}: est={est:.4} exact={exact:.4} rel_err={rel_err:.4}"
            );
        }
    }

    // Associative merge across independently compacted halves!
    let mut a = UddSketch::new(0.005, max_buckets);
    let mut b = UddSketch::new(0.005, max_buckets);
    a.add_batch(&samples[..n / 2]);
    b.add_batch(&samples[n / 2..]);
    a.merge(&b);
    assert_eq!(a.count(), n as u64);
    assert!(a.num_buckets() <= max_buckets);
    let m_alpha = a.current_alpha();
    let exact99 = sorted[((0.99 * n as f64).ceil() as usize) - 1];
    let est99 = a.quantile(0.99);
    assert!(
        (est99 - exact99).abs() / exact99.abs() <= m_alpha + 1e-6,
        "Merged UDDSketch p99 exceeded alpha={m_alpha}: est={est99} exact={exact99}"
    );
}

// ============================================================================
// 15. KllSketch (FOCS 2016 — Distribution-Free Provable Rank-Error Quantiles)
// ============================================================================

#[test]
fn kll_sketch_rank_accuracy_bimodal_and_merge() {
    use mouklib::kll::KllSketch;

    let mut rng = Rng::new(0x0000_C110);
    let n = 60_000usize;
    let mut data = Vec::with_capacity(n);
    for i in 0..n {
        // Adversarial bimodal + discrete cluster distribution!
        let v = match i % 5 {
            0 | 1 => (rng.next_u64() % 1_000) as i64 - 500_000,
            2 => 0,
            _ => (rng.next_u64() % 100_000) as i64 + 1_000_000,
        };
        data.push(v);
    }

    let mut kll = KllSketch::new(200);
    for &x in &data {
        kll.add(x);
    }
    assert_eq!(kll.count(), n as u64);
    assert!(kll.retained_items() < 1_500);

    let mut sorted = data.clone();
    sorted.sort_unstable();

    // Verify normalized rank error <= 2.5% across every quantile!
    for &q in &[0.05, 0.25, 0.5, 0.75, 0.95, 0.99] {
        let est_val = *kll.quantile(q).unwrap();
        let lo_rank = sorted.partition_point(|&x| x < est_val) as f64 / (n as f64);
        let hi_rank = sorted.partition_point(|&x| x <= est_val) as f64 / (n as f64);
        let rank_err = if q < lo_rank {
            lo_rank - q
        } else if q > hi_rank {
            q - hi_rank
        } else {
            0.0
        };
        assert!(
            rank_err < 0.025,
            "KLL rank error too large at q={q}: val={est_val}, true_rank=[{lo_rank:.4}, {hi_rank:.4}]"
        );
    }

    // Parallel merge check.
    let mut a = KllSketch::new(200);
    let mut b = KllSketch::new(200);
    for &x in &data[..n / 2] {
        a.add(x);
    }
    for &x in &data[n / 2..] {
        b.add(x);
    }
    a.merge(&b);
    assert_eq!(a.count(), n as u64);
    let merged_cdf = a.cdf(&0);
    let exact_cdf = sorted.partition_point(|&x| x <= 0) as f64 / (n as f64);
    assert!((merged_cdf - exact_cdf).abs() < 0.025);
}

// ============================================================================
// 16. ExponentialHistogram (Sliding-Window Counter: Unit & Weighted)
// ============================================================================

#[test]
fn exponential_histogram_sliding_window_bounds() {
    use mouklib::exp_histogram::ExponentialHistogram;
    use std::collections::VecDeque;

    let window = 5_000u64;
    let eps = 0.02;
    let mut eh = ExponentialHistogram::new(window, eps);
    let mut exact_win: VecDeque<(u64, u64)> = VecDeque::new();
    let mut exact_sum = 0u64;
    let mut rng = Rng::new(0xE0F0_1234);

    let mut ts = 0u64;
    for step in 0..30_000usize {
        ts += rng.next_u64() % 3; // 0, 1, or 2 ticks between arrivals
        let weight = if step % 5 == 0 {
            1 + (rng.next_u64() % 37)
        } else {
            1
        };
        eh.add_weighted(ts, weight);
        exact_win.push_back((ts, weight));
        exact_sum += weight;
        while let Some(&(old_t, old_w)) = exact_win.front() {
            if ts.saturating_sub(old_t) >= window {
                exact_win.pop_front();
                exact_sum -= old_w;
            } else {
                break;
            }
        }

        if step % 1_000 == 0 && exact_sum > 0 {
            let est = eh.query(ts);
            let (lo, hi) = eh.query_bounds(ts);
            assert!(
                exact_sum >= lo && exact_sum <= hi,
                "Exact sum {exact_sum} outside guaranteed bounds [{lo}, {hi}] at step {step}"
            );
            let rel_err = (est - exact_sum as f64).abs() / (exact_sum as f64);
            assert!(
                rel_err <= eps + 0.005,
                "ExpHistogram rel_err={rel_err:.4} exceeded eps={eps} (est={est}, exact={exact_sum})"
            );
        }
    }
    assert!(eh.num_buckets() < 500);
}

// ============================================================================
// 17. WeightedHeavyHitters (Space-Saving + F14 + Indexed Min-Heap)
// ============================================================================

#[test]
fn weighted_heavy_hitters_zero_false_negatives_and_merge() {
    use mouklib::heavy_hitters::WeightedHeavyHitters;

    let mut rng = Rng::new(0x4EA7_7177);
    let mut hh = WeightedHeavyHitters::new(32);
    let mut exact: HashMap<u32, u64> = HashMap::new();

    // 5 true heavy keys + 5,000 long-tail noise keys!
    for i in 0..50_000u32 {
        let (k, w) = if i % 10 == 0 {
            let hk = (i / 10) % 5; // keys 0..5 get massive weight!
            (hk, 20 + (hk as u64) * 10)
        } else {
            (100 + (rng.next_u32() % 5_000), 1 + (rng.next_u64() % 3))
        };
        hh.add(k, w);
        *exact.entry(k).or_insert(0) += w;
    }

    let total = hh.total_weight();
    assert_eq!(total, exact.values().sum::<u64>());

    // Zero false negatives for every key with true_weight > total / capacity!
    let guarantee_thresh = total / 32;
    for (&k, &true_w) in &exact {
        if true_w > guarantee_thresh {
            let entry = hh
                .get(&k)
                .unwrap_or_else(|| panic!("False negative on heavy hitter key {k} (w={true_w})"));
            assert!(
                entry.estimate >= true_w && entry.guaranteed_min() <= true_w,
                "Bounds violated for {k}: true={true_w}, entry={entry:?}"
            );
        }
    }

    let top5 = hh.top_k(5);
    let top5_keys: BTreeSet<u32> = top5.iter().map(|h| h.key).collect();
    assert_eq!(top5_keys, BTreeSet::from([0, 1, 2, 3, 4]));

    // Merge test.
    let mut a = WeightedHeavyHitters::new(32);
    let mut b = WeightedHeavyHitters::new(32);
    for i in 0..10_000u32 {
        a.add(i % 4, 10);
        b.add(i % 4, 15);
        a.add(1000 + (i % 500), 1);
        b.add(2000 + (i % 500), 1);
    }
    a.merge(&b);
    let top4 = a.top_k(4);
    for h in &top4 {
        assert!(h.key < 4);
        assert!(h.estimate >= 25_000 * 10 / 4); // exact per key = 2500 * 25 = 62,500
        assert!(h.guaranteed_min() <= 62_500 && h.estimate >= 62_500);
    }
}

// ============================================================================
// 18. CountMinCu & AliasTable
// ============================================================================

#[test]
fn count_min_cu_and_alias_table_verification() {
    use mouklib::alias_table::AliasTable;
    use mouklib::count_min::CountMinCu;

    // CountMinCu: never underestimates, tight accuracy, exact merge.
    let mut cms_a = CountMinCu::with_error(0.001, 0.01);
    let mut cms_b = CountMinCu::with_error(0.001, 0.01);
    let mut exact: HashMap<u64, u64> = HashMap::new();
    for i in 0..20_000u64 {
        let k = if i % 4 == 0 {
            i % 10
        } else {
            100 + (i % 5_000)
        };
        let w = 1 + (i % 5);
        if i % 2 == 0 {
            cms_a.add(&k, w);
        } else {
            cms_b.add(&k, w);
        }
        *exact.entry(k).or_insert(0) += w;
    }
    cms_a.merge(&cms_b);
    let eps_bound = (cms_a.total_weight() as f64 * 0.002) as u64 + 10;
    for (&k, &true_w) in &exact {
        let est = cms_a.estimate(&k);
        assert!(
            est >= true_w,
            "CountMinCu underestimated key {k}: {est} < {true_w}"
        );
        assert!(
            est - true_w <= eps_bound,
            "CountMinCu error too large for key {k}: est={est} true={true_w}"
        );
    }

    // AliasTable: exact zero-weight exclusion + empirical distribution match!
    let weights = [0.0, 1.0, 2.0, 3.0, 4.0, 0.0];
    let table = AliasTable::from_weights(&weights);
    let mut rng = Rng::new(0xA11A_57AB);
    let mut counts = [0usize; 6];
    let draws = 200_000usize;
    for _ in 0..draws {
        counts[table.sample_u64(rng.next_u64())] += 1;
    }
    assert_eq!(counts[0], 0, "Zero-weight outcome 0 must never be sampled!");
    assert_eq!(counts[5], 0, "Zero-weight outcome 5 must never be sampled!");
    let total_w: f64 = weights.iter().sum();
    for (i, &w) in weights.iter().enumerate() {
        let expected_p = w / total_w;
        let got_p = counts[i] as f64 / draws as f64;
        assert!(
            (got_p - expected_p).abs() < 0.005,
            "AliasTable outcome {i}: got_p={got_p:.4} expected={expected_p:.4}"
        );
    }
}

// ============================================================================
// 19. FastHasher Statistical Avalanche, Collision-Freedom & Uniformity
// ============================================================================

#[test]
fn fast_hasher_avalanche_collisions_and_uniformity() {
    use core::hash::BuildHasher;
    use mouklib::hash::{FastBuildHasher, hash_bytes_seeded};

    let bh = FastBuildHasher::new();
    let bh2 = FastBuildHasher::with_seed(0x1234_5678_9ABC_DEF0);
    let mut rng = Rng::new(0xFA57_4A54);

    // 1. Strict Avalanche Criterion (SAC) on u64 across every input bit 0..64.
    let samples = 1_000usize;
    for bit in 0..64 {
        let mut flipped_total = 0u64;
        for _ in 0..samples {
            let x = rng.next_u64();
            let h0 = bh.hash_one(x);
            let h1 = bh.hash_one(x ^ (1u64 << bit));
            flipped_total += (h0 ^ h1).count_ones() as u64;
        }
        let avg = flipped_total as f64 / samples as f64;
        assert!(
            (28.0..=36.0).contains(&avg),
            "FastHasher u64 SAC failed on bit {bit}: avg={avg:.2}"
        );
    }

    // 2. Byte-slice SAC across EVERY length tier boundary (1..=4096, both portable & VAES/AES-NI).
    let lengths = [
        1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 32, 33, 48, 49, 63, 64, 65, 96, 127, 128, 129, 160,
        192, 255, 256, 300, 1024, 4096,
    ];
    for &len in &lengths {
        let mut buf = vec![0u8; len];
        for b in &mut buf {
            *b = rng.next_u32() as u8;
        }
        let h_base = {
            let mut h = bh.build_hasher();
            h.write(&buf);
            h.finish()
        };
        let p_base = hash_bytes_seeded(&buf, 0);

        // Seed sensitivity check.
        let h_seed2 = {
            let mut h = bh2.build_hasher();
            h.write(&buf);
            h.finish()
        };
        assert_ne!(h_base, h_seed2, "Seed collision at len={len}");

        // Test bit flips at start, middle, and end positions.
        let positions = [0, len / 2, len - 1];
        let mut hw_flips = 0u64;
        let mut port_flips = 0u64;
        let mut trials = 0u64;
        for &pos in &positions {
            for bit in 0..8 {
                buf[pos] ^= 1u8 << bit;
                let h_mut = {
                    let mut h = bh.build_hasher();
                    h.write(&buf);
                    h.finish()
                };
                let p_mut = hash_bytes_seeded(&buf, 0);
                hw_flips += (h_base ^ h_mut).count_ones() as u64;
                port_flips += (p_base ^ p_mut).count_ones() as u64;
                trials += 1;
                buf[pos] ^= 1u8 << bit;
            }
        }
        let avg_hw = hw_flips as f64 / trials as f64;
        let avg_port = port_flips as f64 / trials as f64;
        assert!(
            (25.0..=39.0).contains(&avg_hw),
            "FastHasher byte SAC failed at len={len}: avg_hw={avg_hw:.2}"
        );
        assert!(
            (25.0..=39.0).contains(&avg_port),
            "hash_bytes_seeded SAC failed at len={len}: avg_port={avg_port:.2}"
        );
    }

    // 3. Zero-byte length sensitivity (0..=512 all-zero slices produce distinct hashes).
    let mut seen = std::collections::HashSet::with_capacity(513);
    for len in 0..=512usize {
        let buf = vec![0u8; len];
        let mut h = bh.build_hasher();
        h.write(&buf);
        assert!(seen.insert(h.finish()), "All-zero collision at len={len}");
    }

    // 4. Tuple prefix-freedom & F14 top-7-bit tag uniformity on sequential integers.
    assert_ne!(bh.hash_one(("ab", "c")), bh.hash_one(("a", "bc")));
    let mut tag_counts = [0usize; 128];
    let n = 128_000u64;
    for i in 0..n {
        let h = bh.hash_one(i);
        tag_counts[(h >> 57) as usize] += 1;
    }
    let expected = (n / 128) as f64;
    for (t, &c) in tag_counts.iter().enumerate() {
        let rel = ((c as f64) - expected).abs() / expected;
        assert!(
            rel < 0.15,
            "FastHasher top-7-bit skew on sequential u64 at tag {t}: count={c} expected={expected}"
        );
    }
}

// ============================================================================
// 20. ProllyTree (BLAKE3 Vectors, History Independence, Diff, 3-Way Merge, Proofs)
// ============================================================================

#[test]
fn prolly_tree_blake3_vectors_history_independence_diff_merge_and_proofs() {
    use mouklib::prolly::{ProllyDiff, ProllyTree, blake3_hash};

    // 1. Official BLAKE3-256 test vectors + exhaustive differential vs official `blake3` crate!
    use mouklib::prolly::blake3_hash_portable;
    for &len in &[0usize, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 4096, 16_385] {
        let buf: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let expected = *blake3::hash(&buf).as_bytes();
        assert_eq!(
            blake3_hash_portable(&buf),
            expected,
            "portable BLAKE3 mismatch at len={len}"
        );
        assert_eq!(
            blake3_hash(&buf),
            expected,
            "blake3_hash mismatch at len={len}"
        );
    }

    // 2. Strict history-independence across sorted, reverse, random permutations & insert+delete!
    let n = 400usize;
    let items: Vec<(Vec<u8>, u64)> = (0..n)
        .map(|i| {
            (
                format!("dir/{:02}/file_{:04}.dat", i % 16, i).into_bytes(),
                i as u64 * 13,
            )
        })
        .collect();

    let mut sorted_items = items.clone();
    sorted_items.sort_by(|a, b| a.0.cmp(&b.0));

    let t_bulk = ProllyTree::from_sorted(
        sorted_items.iter().map(|(k, v)| (k.as_slice(), *v)),
        3, // avg fanout 8 -> multi-level tree (height 3-4)
    );
    let expected_root = t_bulk.root_hash();
    assert_ne!(expected_root, ProllyTree::<u64>::EMPTY_HASH);
    assert!(t_bulk.height() >= 3);

    let mut t_sorted = ProllyTree::with_fanout_bits(3);
    for (k, v) in &sorted_items {
        t_sorted.insert(k, *v);
    }
    assert_eq!(
        t_sorted.root_hash(),
        expected_root,
        "sorted insert root mismatch"
    );

    let mut t_rev = ProllyTree::with_fanout_bits(3);
    for (k, v) in sorted_items.iter().rev() {
        t_rev.insert(k, *v);
    }
    assert_eq!(
        t_rev.root_hash(),
        expected_root,
        "reverse insert root mismatch"
    );

    let mut rng = Rng::new(0x9401_1700);
    for trial in 0..3 {
        let mut perm = sorted_items.clone();
        for i in (1..perm.len()).rev() {
            let j = rng.next_usize(i + 1);
            perm.swap(i, j);
        }
        let mut t = ProllyTree::with_fanout_bits(3);
        // Also insert extra keys and delete them to test canonical right-edge coalescing!
        for extra in 0..150usize {
            let ek = format!("dir/{:02}/extra_{:04}.tmp", extra % 16, extra).into_bytes();
            t.insert(&ek, 9999);
        }
        for (k, v) in &perm {
            t.insert(k, *v);
        }
        for extra in 0..150usize {
            let ek = format!("dir/{:02}/extra_{:04}.tmp", extra % 16, extra).into_bytes();
            assert_eq!(t.remove(&ek), Some(9999));
        }
        assert_eq!(t.len(), n);
        assert_eq!(
            t.root_hash(),
            expected_root,
            "history-independence violated on permutation+delete trial {trial}!"
        );
    }

    // 3. CoW branch, subtree-skipping diff, and 3-way merge (clean + conflict).
    let base = t_bulk;
    let mut ours = base.branch();
    let mut theirs = base.branch();

    // Non-overlapping changes
    ours.insert(b"dir/00/added_ours.txt", 111);
    ours.remove(&sorted_items[10].0);
    theirs.insert(b"dir/07/added_theirs.txt", 222);
    theirs.insert(&sorted_items[200].0, 7777);
    // Identical change on both sides -> not a conflict
    ours.insert(&sorted_items[50].0, 5555);
    theirs.insert(&sorted_items[50].0, 5555);
    // Conflicting change on same key
    ours.insert(&sorted_items[100].0, 1001);
    theirs.insert(&sorted_items[100].0, 1002);

    // Verify `diff` matches brute-force BTreeMap diff!
    let mut ref_base: BTreeMap<Vec<u8>, u64> = sorted_items.iter().cloned().collect();
    let mut ref_ours = ref_base.clone();
    ref_ours.insert(b"dir/00/added_ours.txt".to_vec(), 111);
    ref_ours.remove(&sorted_items[10].0);
    ref_ours.insert(sorted_items[50].0.clone(), 5555);
    ref_ours.insert(sorted_items[100].0.clone(), 1001);

    let got_diff = base.diff(&ours);
    let mut exp_diff = Vec::new();
    for (k, &v) in &ref_base {
        match ref_ours.get(k) {
            None => exp_diff.push(ProllyDiff::Removed {
                key: k.clone(),
                old: v,
            }),
            Some(&nv) if nv != v => exp_diff.push(ProllyDiff::Modified {
                key: k.clone(),
                old: v,
                new: nv,
            }),
            _ => {}
        }
    }
    for (k, &v) in &ref_ours {
        if !ref_base.contains_key(k) {
            exp_diff.push(ProllyDiff::Added {
                key: k.clone(),
                new: v,
            });
        }
    }
    exp_diff.sort_by(|a, b| {
        let ka = match a {
            ProllyDiff::Added { key, .. }
            | ProllyDiff::Removed { key, .. }
            | ProllyDiff::Modified { key, .. } => key,
        };
        let kb = match b {
            ProllyDiff::Added { key, .. }
            | ProllyDiff::Removed { key, .. }
            | ProllyDiff::Modified { key, .. } => key,
        };
        ka.cmp(kb)
    });
    assert_eq!(got_diff, exp_diff);

    // 3-way merge check
    let merged = ProllyTree::three_way_merge(&base, &ours, &theirs);
    assert_eq!(merged.conflicts.len(), 1);
    assert_eq!(merged.conflicts[0].key, sorted_items[100].0);
    assert_eq!(merged.tree.get(b"dir/00/added_ours.txt"), Some(&111));
    assert_eq!(merged.tree.get(b"dir/07/added_theirs.txt"), Some(&222));
    assert_eq!(merged.tree.get(&sorted_items[10].0), None);
    assert_eq!(merged.tree.get(&sorted_items[200].0), Some(&7777));
    assert_eq!(merged.tree.get(&sorted_items[50].0), Some(&5555));

    // 4. Cryptographic Merkle inclusion proof verification + tamper rejection.
    let target = &sorted_items[123];
    let proof = base.prove_inclusion(&target.0).unwrap();
    assert!(proof.verify(&base.root_hash(), &target.0, &target.1));
    assert!(!proof.verify(&base.root_hash(), &target.0, &(target.1 + 1)));
    assert!(!proof.verify(&ours.root_hash(), &target.0, &target.1));

    // 5. Prefix & range scans match BTreeMap exactly.
    let prefix_got: Vec<(Vec<u8>, u64)> = base
        .prefix_scan(b"dir/03/")
        .into_iter()
        .map(|(k, &v)| (k.to_vec(), v))
        .collect();
    let prefix_exp: Vec<(Vec<u8>, u64)> = ref_base
        .iter()
        .filter(|(k, _)| k.starts_with(b"dir/03/"))
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    assert_eq!(prefix_got, prefix_exp);
    ref_base.clear();
}

// ============================================================================
// 21. Rateless IBLT (SIGCOMM '24 Set Reconciliation)
// ============================================================================

#[test]
fn rateless_iblt_reconciliation_overhead_and_exactness() {
    use mouklib::prolly::blake3_hash;
    use mouklib::reconcile::{RatelessDecoder, RatelessEncoder};

    // Test d = 0, 1, 10, 250, 2000 on u64 keys!
    for &(common, only_l, only_r) in &[
        (500, 0, 0),
        (500, 1, 0),
        (500, 5, 5),
        (2_000, 125, 125),
        (5_000, 1_000, 1_000),
    ] {
        let d = only_l + only_r;
        let mut local = Vec::with_capacity(common + only_l);
        let mut remote = Vec::with_capacity(common + only_r);
        for i in 0..common as u64 {
            local.push(i);
            remote.push(i);
        }
        for i in 0..only_l as u64 {
            local.push(1_000_000 + i);
        }
        for i in 0..only_r as u64 {
            remote.push(2_000_000 + i);
        }

        let mut enc = RatelessEncoder::from_iter(remote.iter().copied());
        let mut dec = RatelessDecoder::from_iter(local.iter().copied());
        let mut sent = 0usize;
        let max_budget = (d * 3).max(20);
        while !dec.is_decoded() && sent < max_budget {
            dec.add_remote_symbol(enc.next_symbol());
            sent += 1;
        }
        assert!(
            dec.is_decoded(),
            "Rateless IBLT failed to decode for d={d} in {sent} symbols"
        );
        let (mut got_l, mut got_r) = dec.into_diff();
        got_l.sort_unstable();
        got_r.sort_unstable();
        let exp_l: Vec<u64> = (0..only_l as u64).map(|i| 1_000_000 + i).collect();
        let exp_r: Vec<u64> = (0..only_r as u64).map(|i| 2_000_000 + i).collect();
        assert_eq!(got_l, exp_l);
        assert_eq!(got_r, exp_r);
        if d >= 250 {
            let overhead = sent as f64 / d as f64;
            assert!(
                overhead < 1.85,
                "Rateless IBLT overhead too high for d={d}: {overhead:.2}x ({sent} symbols)"
            );
        }
    }

    // Test 32-byte BLAKE3 chunk IDs!
    let mut local_hashes = Vec::new();
    let mut remote_hashes = Vec::new();
    for i in 0..1_000u64 {
        let h = blake3_hash(&i.to_le_bytes());
        local_hashes.push(h);
        remote_hashes.push(h);
    }
    let mut exp_l = Vec::new();
    let mut exp_r = Vec::new();
    for i in 0..40u64 {
        let hl = blake3_hash(&(10_000 + i).to_le_bytes());
        let hr = blake3_hash(&(20_000 + i).to_le_bytes());
        local_hashes.push(hl);
        remote_hashes.push(hr);
        exp_l.push(hl);
        exp_r.push(hr);
    }
    let mut enc = RatelessEncoder::from_iter(remote_hashes);
    let mut dec = RatelessDecoder::from_iter(local_hashes);
    while !dec.is_decoded() {
        dec.add_remote_symbol(enc.next_symbol());
    }
    let (mut gl, mut gr) = dec.into_diff();
    gl.sort_unstable();
    gr.sort_unstable();
    exp_l.sort_unstable();
    exp_r.sort_unstable();
    assert_eq!(gl, exp_l);
    assert_eq!(gr, exp_r);
}

// ============================================================================
// 22. Range Filters: Grafite (SIGMOD '24) & Memento Filter (SIGMOD '25)
// ============================================================================

#[test]
fn range_filters_grafite_and_memento_zero_fn_and_adversarial_fpr() {
    use mouklib::range_filter::{GrafiteFilter, MementoFilter, bytes_prefix_to_u64};

    let mut rng = Rng::new(0x67AF_AEAE);
    // Clustered keys (mimicking correlated timestamps/inodes) + sparse large keys.
    let mut keys = Vec::with_capacity(20_000);
    for c in 0..200u64 {
        let base = c * 100_000_000;
        for j in 0..100u64 {
            keys.push(base + j * 10_000);
        }
    }

    let grafite = GrafiteFilter::build(&keys, 14);
    let mut memento = MementoFilter::new(keys.len(), 10, 14);
    for &k in &keys {
        memento.insert(k);
    }

    // 1. ZERO false negatives for all point queries & overlapping range queries!
    for &k in keys.iter().step_by(5) {
        assert!(grafite.may_contain(k), "Grafite point FN on {k}");
        assert!(memento.may_contain(k), "Memento point FN on {k}");
        assert!(
            grafite.may_contain_range(k.saturating_sub(50), k + 50),
            "Grafite range FN around {k}"
        );
        assert!(
            memento.may_contain_range(k.saturating_sub(50), k + 50),
            "Memento range FN around {k}"
        );
    }

    // 2. Adversarial correlated empty queries RIGHT NEXT to real keys ([k+1, k+100])!
    let mut g_fp = 0usize;
    let mut m_fp = 0usize;
    let trials = 5_000usize;
    for i in 0..trials {
        let k = keys[rng.next_usize(keys.len())];
        let lo = k + 1 + (i as u64 % 50);
        let hi = lo + 32; // strictly between k and k + 10_000 -> guaranteed empty!
        if grafite.may_contain_range(lo, hi) {
            g_fp += 1;
        }
        if memento.may_contain_range(lo, hi) {
            m_fp += 1;
        }
    }
    let g_fpr = g_fp as f64 / trials as f64;
    let m_fpr = m_fp as f64 / trials as f64;
    // Grafite theoretical worst-case bound for ell=33, B=14 is 33 / 2^12 = 0.00805!
    assert!(
        g_fpr < 0.02,
        "Grafite adversarial correlated FPR too high: {g_fpr:.4}"
    );
    assert!(
        m_fpr < 0.02,
        "Memento adversarial correlated FPR too high: {m_fpr:.4}"
    );

    // 3. Dynamic Memento removal preserves zero FN on remaining keys.
    for &k in keys.iter().take(500) {
        assert!(memento.remove(k));
    }
    assert_eq!(memento.len(), keys.len() - 500);
    for &k in keys.iter().skip(500).step_by(10) {
        assert!(memento.may_contain(k), "Memento FN after remove on {k}");
    }

    // 4. Byte-prefix range filtering (`ListObjectsV2` / POSIX `readdir`).
    let mut path_keys: Vec<u64> = (0..2_048u32)
        .map(|i| {
            let s = if i % 2 == 0 {
                format!("alpha/{:02}", i % 100)
            } else {
                format!("gamma/{:02}", i % 100)
            };
            bytes_prefix_to_u64(s.as_bytes())
        })
        .collect();
    path_keys.push(bytes_prefix_to_u64(b"alpha/01"));
    let gf_paths = GrafiteFilter::build(&path_keys, 18);
    assert!(gf_paths.may_contain_prefix_bytes(b"alpha/"));
    assert!(gf_paths.may_contain_prefix_bytes(b"gamma/"));
    assert!(!gf_paths.may_contain_prefix_bytes(b"beta/00"));
    assert!(!gf_paths.may_contain_prefix_bytes(b"beta/"));
}

// ============================================================================
// 23. Content-Defined Chunking (VectorCDC VRAM-512/AVX2 & FastCDC)
// ============================================================================

#[test]
fn cdc_vram_and_fastcdc_partitioning_and_shift_invariance() {
    use mouklib::cdc::{FastCdc, VramCdc};

    let mut rng = Rng::new(0xCDC0_2025);
    let n = 512 * 1024usize;
    let data: Vec<u8> = (0..n).map(|_| rng.next_u32() as u8).collect();

    // Shift test: prepend 43 arbitrary bytes at offset 0.
    let mut shifted = Vec::with_capacity(n + 43);
    shifted.extend_from_slice(&[0x42u8; 43]);
    shifted.extend_from_slice(&data);

    let vram = VramCdc::with_avg_size(8 * 1024);
    let c1: Vec<_> = vram.chunks(&data).collect();
    let c2: Vec<_> = vram.chunks(&shifted).collect();
    assert_eq!(c1.iter().map(|c| c.len).sum::<usize>(), data.len());
    assert_eq!(c2.iter().map(|c| c.len).sum::<usize>(), shifted.len());

    // Measure chunk hash overlap after a 43-byte front insertion (true CDC shift-invariance!).
    let set1: std::collections::HashSet<&[u8]> = c1.iter().map(|c| c.as_slice(&data)).collect();
    let matched_bytes: usize = c2
        .iter()
        .filter(|c| set1.contains(c.as_slice(&shifted)))
        .map(|c| c.len)
        .sum();
    let dedup_ratio = matched_bytes as f64 / data.len() as f64;
    assert!(
        dedup_ratio > 0.80,
        "VramCdc shift-invariance dedup ratio too low: {dedup_ratio:.3}"
    );

    // Edge inputs: empty, tiny, all-zero, ASCII.
    assert_eq!(vram.chunks(b"").count(), 0);
    assert_eq!(vram.chunks(b"tiny").count(), 1);
    let zeros = vec![0u8; 32_768];
    assert_eq!(
        vram.chunks(&zeros).map(|c| c.len).sum::<usize>(),
        zeros.len()
    );

    // FastCDC partition + shift-invariance check.
    let fast = FastCdc::with_avg_size(8 * 1024);
    let f1: Vec<_> = fast.chunks(&data).collect();
    let f2: Vec<_> = fast.chunks(&shifted).collect();
    assert_eq!(f1.iter().map(|c| c.len).sum::<usize>(), data.len());
    assert_eq!(f2.iter().map(|c| c.len).sum::<usize>(), shifted.len());
    let fset1: std::collections::HashSet<&[u8]> = f1.iter().map(|c| c.as_slice(&data)).collect();
    let fmatched: usize = f2
        .iter()
        .filter(|c| fset1.contains(c.as_slice(&shifted)))
        .map(|c| c.len)
        .sum();
    let fdedup = fmatched as f64 / data.len() as f64;
    assert!(
        fdedup > 0.80,
        "FastCdc shift-invariance dedup ratio too low: {fdedup:.3}"
    );
}

// ============================================================================
// 24. S3FifoCache (SOSP '23), KangarooCache (SOSP '21), & LeapPrefetcher (ATC '20)
// ============================================================================

#[test]
fn s3_fifo_kangaroo_and_leap_prefetcher_verification() {
    use mouklib::cache::{KangarooCache, S3FifoCache};
    use mouklib::prefetch::LeapPrefetcher;

    // 1. S3FifoCache: scan resistance + zero DropToken leaks!
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut s3 = S3FifoCache::new(100);
        // Warm up 20 hot keys with hits so they promote to Main.
        for k in 0..20u64 {
            s3.insert(k, DropToken::new(k, &live));
            assert!(s3.get(&k).is_some());
        }
        // Flood with 500 one-hit scan items!
        for k in 1_000..1_500u64 {
            s3.insert(k, DropToken::new(k, &live));
        }
        assert!(s3.len() <= 100);
        assert_eq!(live.load(Ordering::Relaxed), s3.len());
        let survived = (0..20u64).filter(|k| s3.peek(k).is_some()).count();
        assert!(
            survived >= 15,
            "S3FifoCache failed scan resistance: only {survived}/20 hot keys survived"
        );

        // Randomized churn & remove check.
        let mut rng = Rng::new(0x53F1_F023);
        for i in 0..20_000u64 {
            let k = rng.next_u64() % 300;
            match rng.next_u32() % 10 {
                0..=4 => {
                    let _ = s3.get(&k);
                }
                5..=8 => {
                    s3.insert(k, DropToken::new(i, &live));
                }
                _ => {
                    let _ = s3.remove(&k);
                }
            }
            assert!(s3.len() <= 100);
            assert_eq!(live.load(Ordering::Relaxed), s3.len());
        }
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "Memory leak in S3FifoCache!"
    );

    // 2. KangarooCache: 3x-5x flash write reduction + zero DropToken leaks!
    let klive = Arc::new(AtomicUsize::new(0));
    {
        // 64-entry KLog, 64 sets × 8 ways = 512 KSet capacity, threshold = 2
        let mut kc = KangarooCache::new(64, 64, 8, 2);
        let mut rng = Rng::new(0x4A96_A400);
        for i in 0..5_000u64 {
            let k = if rng.next_u32().is_multiple_of(4) {
                rng.next_u64() % 50 // hot working set
            } else {
                100 + i // cold one-hit items
            };
            if kc.get(&k).is_none() {
                kc.insert(k, DropToken::new(i, &klive));
            }
            assert_eq!(klive.load(Ordering::Relaxed), kc.len());
        }
        let st = kc.stats();
        assert!(
            st.write_reduction_factor() > 2.5,
            "KangarooCache flash write reduction too low: {:.2}x (stats={st:?})",
            st.write_reduction_factor()
        );
    }
    assert_eq!(
        klive.load(Ordering::Relaxed),
        0,
        "Memory leak in KangarooCache!"
    );

    // 3. LeapPrefetcher: sequential, reverse, noisy multi-threaded stride, and random!
    let mut leap = LeapPrefetcher::new(8);
    let mut plan = [0i64; 8];

    // Noisy interleaved stride +4 (every 4th access is a random unrelated thread offset!)
    let mut hits = 0usize;
    for step in 0..40i64 {
        let off = step * 4;
        let n = leap.on_access(off, &mut plan);
        if n > 0 && plan[..n].contains(&(off + 4)) {
            hits += 1;
        }
        if step % 5 == 3 {
            // Interleaved noise from another thread!
            let _ = leap.on_access(999_999 + step * 73, &mut plan);
        }
    }
    assert!(
        hits >= 20,
        "Leap failed to track noisy stride +4: hits={hits}"
    );

    // Reverse sequential (-1)
    leap.reset();
    for step in 0..12i64 {
        let _ = leap.on_access(1_000 - step, &mut plan);
    }
    let n = leap.on_access(988, &mut plan);
    assert!(n >= 2 && plan[0] == 987 && plan[1] == 986);

    // Pure random accesses -> window must drop to 0 (no wasted WAN prefetches!)
    let mut rng = Rng::new(0x1EAF_2020);
    let mut rand_prefetches = 0usize;
    for _ in 0..50 {
        let off = (rng.next_u64() % 1_000_000) as i64;
        rand_prefetches += leap.on_access(off, &mut plan);
    }
    assert!(
        rand_prefetches <= 16,
        "Leap over-prefetched on pure random stream: {rand_prefetches}"
    );
}

#[test]
fn v030_f14_retain_iter_mut_and_zero_tombstone_invariants() {
    let mut rng = Rng::new(0x0300_F141);
    let live_val = Arc::new(AtomicUsize::new(0));
    let live_vec = Arc::new(AtomicUsize::new(0));

    {
        let mut val_map = F14ValueMap::with_capacity_and_hasher(64, AdversarialZeroBuildHasher);
        let mut vec_map = F14VectorMap::new();
        let mut ref_map: HashMap<u64, u64> = HashMap::new();

        for step in 0..5_000u64 {
            let k = rng.next_u64() % 300;
            let v = rng.next_u64();
            val_map.insert(k, (v, DropToken::new(step, &live_val)));
            vec_map.insert(k, (v, DropToken::new(step, &live_vec)));
            ref_map.insert(k, v);

            if step % 250 == 249 {
                let rem = (step / 250) % 5;
                val_map.retain(|&k, (v, _)| {
                    *v = v.wrapping_add(1);
                    k % 5 != rem
                });
                vec_map.retain(|&k, (v, _)| {
                    *v = v.wrapping_add(1);
                    k % 5 != rem
                });
                ref_map.retain(|&k, v| {
                    *v = v.wrapping_add(1);
                    k % 5 != rem
                });

                assert_eq!(val_map.len(), ref_map.len());
                assert_eq!(vec_map.len(), ref_map.len());
                assert_eq!(live_val.load(Ordering::Relaxed), ref_map.len());
                assert_eq!(live_vec.load(Ordering::Relaxed), ref_map.len());

                for (&k, &v) in &ref_map {
                    assert_eq!(val_map.get(&k).map(|x| x.0), Some(v));
                    assert_eq!(vec_map.get(&k).map(|x| x.0), Some(v));
                }

                // Verify `F14VectorMap::iter_mut` mutates values in place safely.
                for (_, (v, _)) in vec_map.iter_mut() {
                    *v ^= 0x55AA;
                }
                for (_, (v, _)) in val_map.iter_mut() {
                    *v ^= 0x55AA;
                }
                for v in ref_map.values_mut() {
                    *v ^= 0x55AA;
                }
            }
        }
    }
    assert_eq!(
        live_val.load(Ordering::Relaxed),
        0,
        "F14ValueMap::retain drop leak!"
    );
    assert_eq!(
        live_vec.load(Ordering::Relaxed),
        0,
        "F14VectorMap::retain drop leak!"
    );
}

#[test]
fn v030_weighted_caches_sync_aba_and_eviction_callbacks() {
    use mouklib::cache::{S3FifoCache, WeightedS3FifoCache, WeightedSieveCache};
    use std::sync::RwLock;

    // 1. Verify Send + Sync on all caches (concurrent RwLock::read `&self` hits).
    fn assert_sync<T: Send + Sync>() {}
    assert_sync::<SieveCache<u64, u64>>();
    assert_sync::<S3FifoCache<u64, u64>>();
    assert_sync::<WeightedSieveCache<u64, u64>>();
    assert_sync::<WeightedS3FifoCache<u64, u64>>();
    assert_sync::<mouklib::cache::KangarooCache<u64, u64>>();

    let shared = Arc::new(RwLock::new(WeightedS3FifoCache::<u64, u64>::new(10_000)));
    {
        let mut g = shared.write().unwrap();
        for i in 0..100u64 {
            g.insert(i, i * 10, 50);
        }
    }
    std::thread::scope(|sc| {
        for tid in 0..4u64 {
            let s = Arc::clone(&shared);
            sc.spawn(move || {
                let g = s.read().unwrap();
                for i in 0..100u64 {
                    assert_eq!(g.get(&((i + tid) % 100)), Some(&(((i + tid) % 100) * 10)));
                }
            });
        }
    });

    // 2. S3FifoCache remove + reinsert ABA regression test.
    let mut s3 = S3FifoCache::<u64, u64>::new(16);
    for i in 0..16u64 {
        s3.insert(i, i);
    }
    for round in 0..200u64 {
        let base = round * 16;
        for j in 0..8u64 {
            s3.remove(&(base + j));
        }
        for j in 0..16u64 {
            let k = base + 16 + j;
            s3.insert(k, k * 2);
            assert_eq!(s3.get(&k), Some(&(k * 2)));
        }
        assert!(s3.len() <= 16);
    }

    // 3. WeightedSieveCache & WeightedS3FifoCache weight budget, callbacks, and drop leaks.
    let live_ws = Arc::new(AtomicUsize::new(0));
    let live_w3 = Arc::new(AtomicUsize::new(0));
    {
        let mut ws = WeightedSieveCache::<u64, DropToken>::new(2_000);
        let mut w3 = WeightedS3FifoCache::<u64, DropToken>::new(2_000);
        let mut rng = Rng::new(0xCACE_0300);
        let mut evicted_ws = 0usize;
        let mut evicted_w3 = 0usize;

        // Oversized entry refused cleanly without corrupting cache.
        assert!(
            ws.insert(999_999, DropToken::new(0, &live_ws), 2_001)
                .is_none()
        );
        assert!(
            w3.insert(999_999, DropToken::new(0, &live_w3), 2_001)
                .is_none()
        );
        assert_eq!(ws.len(), 0);
        assert_eq!(w3.len(), 0);

        for step in 0..10_000u64 {
            let k = if step % 4 == 0 {
                rng.next_u64() % 20
            } else {
                rng.next_u64() % 500
            };
            let w = ((rng.next_u64() % 250) + 1) as usize;
            let op = rng.next_u32() % 10;
            if op < 5 {
                let _ = ws.get(&k);
                let _ = w3.get(&k);
            } else if op < 8 {
                ws.insert_with_evict(k, DropToken::new(step, &live_ws), w, |_, _, ew| {
                    assert!(ew > 0);
                    evicted_ws += 1;
                });
                w3.insert_with_evict(k, DropToken::new(step, &live_w3), w, |_, _, ew| {
                    assert!(ew > 0);
                    evicted_w3 += 1;
                });
            } else {
                let _ = ws.remove(&k);
                let _ = w3.remove(&k);
            }
            assert!(
                ws.weight() <= 2_000,
                "WeightedSieve exceeded budget: {}",
                ws.weight()
            );
            assert!(
                w3.weight() <= 2_000,
                "WeightedS3Fifo exceeded budget: {}",
                w3.weight()
            );
            assert_eq!(live_ws.load(Ordering::Relaxed), ws.len());
            assert_eq!(live_w3.load(Ordering::Relaxed), w3.len());
        }
        assert!(evicted_ws > 100);
        assert!(evicted_w3 > 100);
    }
    assert_eq!(
        live_ws.load(Ordering::Relaxed),
        0,
        "WeightedSieveCache drop leak!"
    );
    assert_eq!(
        live_w3.load(Ordering::Relaxed),
        0,
        "WeightedS3FifoCache drop leak!"
    );
}

#[test]
fn v031_loser_tree_and_prefix_loser_tree_differential_and_drop_safety() {
    use mouklib::merge::{
        LoserTree, PrefixLoserTree, common_prefix_len, merge_slices, merge_slices_dedup_into,
    };
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    let mut rng = Rng::new(0x7163_BEE7_0310);

    // 1. Differential test LoserTree<u64> against BinaryHeap oracle across odd, prime,
    //    and power-of-two run counts including heavy duplicates and sparse empty runs.
    for k in [
        0usize, 1, 2, 3, 4, 5, 7, 8, 13, 16, 24, 31, 32, 33, 64, 129, 260,
    ] {
        let mut runs: Vec<Vec<u64>> = Vec::with_capacity(k);
        for r in 0..k {
            let len = if r % 5 == 0 { 0 } else { rng.next_usize(35) };
            let mut v: Vec<u64> = (0..len).map(|_| rng.next_u64() % 40).collect();
            v.sort_unstable();
            runs.push(v);
        }

        // BinaryHeap oracle preserving (key, run_idx) stability.
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::new();
        let mut hpos = vec![0usize; k];
        for (r, run) in runs.iter().enumerate() {
            if let Some(&first) = run.first() {
                heap.push(Reverse((first, r)));
                hpos[r] = 1;
            }
        }
        let mut oracle = Vec::new();
        while let Some(Reverse((key, r))) = heap.pop() {
            oracle.push((r, key));
            if hpos[r] < runs[r].len() {
                heap.push(Reverse((runs[r][hpos[r]], r)));
                hpos[r] += 1;
            }
        }

        // LoserTree streaming pop_and_refill
        let mut lpos = vec![0usize; k];
        let init = (0..k).map(|r| {
            if let Some(&first) = runs[r].first() {
                lpos[r] = 1;
                Some(first)
            } else {
                None
            }
        });
        let mut tree = LoserTree::from_initial(init);
        let mut actual = Vec::new();
        while let Some(item) = tree.pop_and_refill(|r| {
            if lpos[r] < runs[r].len() {
                let v = runs[r][lpos[r]];
                lpos[r] += 1;
                Some(v)
            } else {
                None
            }
        }) {
            actual.push(item);
        }
        assert_eq!(actual, oracle, "LoserTree stability mismatch for k={k}");

        // merge_slices and merge_slices_dedup_into
        let slices: Vec<&[u64]> = runs.iter().map(|v| v.as_slice()).collect();
        let oracle_keys: Vec<u64> = oracle.iter().map(|&(_, key)| key).collect();
        assert_eq!(merge_slices(&slices), oracle_keys);

        let mut dedup_oracle = oracle_keys;
        dedup_oracle.dedup();
        let mut dedup_actual = Vec::new();
        merge_slices_dedup_into(&slices, &mut dedup_actual);
        assert_eq!(dedup_actual, dedup_oracle);
    }

    // 2. Differential + DropToken leak test for PrefixLoserTree across shared-prefix,
    //    NUL-heavy, early-drop, and fallible-refill paths.
    let live_tokens = Arc::new(AtomicUsize::new(0));
    {
        let prefix = b"tenant-9/bucket-a/shard-00/";
        let lo = b"tenant-9/bucket-a/shard-00/\x00";
        let hi = b"tenant-9/bucket-a/shard-00/\xff";
        let off = common_prefix_len(lo, hi);
        assert_eq!(off, prefix.len());

        for &use_offset in &[0usize, off] {
            for k in [0usize, 1, 2, 3, 6, 16, 25, 32, 48] {
                let mut runs: Vec<Vec<(Vec<u8>, u64)>> = Vec::with_capacity(k);
                for r in 0..k {
                    let len = if r % 4 == 0 { 0 } else { rng.next_usize(25) };
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len {
                        let mut key = prefix.to_vec();
                        let mode = rng.next_u32() % 4;
                        if mode == 0 {
                            // Force identical 8-byte prefixes with distinct tails and NUL bytes.
                            key.extend_from_slice(b"samepref");
                            let tail_len = rng.next_usize(4);
                            for _ in 0..tail_len {
                                key.push((rng.next_u32() % 3) as u8);
                            }
                        } else if mode == 1 {
                            // Short tail (< 8 bytes) with NULs.
                            let tail_len = rng.next_usize(8);
                            for _ in 0..tail_len {
                                key.push((rng.next_u32() % 4) as u8);
                            }
                        } else {
                            let id = rng.next_u64() % 128;
                            key.extend_from_slice(format!("{id:08x}-suffix").as_bytes());
                        }
                        v.push((key, rng.next_u64()));
                    }
                    v.sort_by(|a, b| a.0.cmp(&b.0));
                    runs.push(v);
                }

                // Oracle
                let mut expected = Vec::new();
                for (r, run) in runs.iter().enumerate() {
                    for (k, val) in run {
                        expected.push((k.clone(), r, *val));
                    }
                }
                expected.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

                let mut iters: Vec<_> = runs
                    .into_iter()
                    .map(|run| {
                        run.into_iter()
                            .map(|(key, val)| (key, (val, DropToken::new(val, &live_tokens))))
                            .collect::<Vec<_>>()
                            .into_iter()
                    })
                    .collect();
                let init: Vec<_> = iters.iter_mut().map(|it| it.next()).collect();
                let mut tree = PrefixLoserTree::with_prefix_offset(init, use_offset);

                let mut actual = Vec::new();
                while let Some((run, key, (val, _tok))) = tree.pop_and_refill(|r| iters[r].next()) {
                    actual.push((key, run, val));
                }
                assert_eq!(
                    actual, expected,
                    "PrefixLoserTree mismatch (k={k}, off={use_offset})"
                );
            }
        }

        // Drop a partially consumed tree early to prove zero DropToken leaks.
        let mut early = PrefixLoserTree::from_initial([
            Some((b"alpha".to_vec(), DropToken::new(1, &live_tokens))),
            Some((b"beta".to_vec(), DropToken::new(2, &live_tokens))),
            Some((b"gamma".to_vec(), DropToken::new(3, &live_tokens))),
        ]);
        let _ = early.pop_and_replace(Some((b"delta".to_vec(), DropToken::new(4, &live_tokens))));
        drop(early);
    }
    assert_eq!(
        live_tokens.load(Ordering::Relaxed),
        0,
        "PrefixLoserTree DropToken leak!"
    );
}
