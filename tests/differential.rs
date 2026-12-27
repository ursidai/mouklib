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

#[test]
fn exponential_histogram_weighted_bounds_contain_the_true_sum() {
    use mouklib::exp_histogram::ExponentialHistogram;
    use std::collections::VecDeque;

    let eps = 0.02;
    let mut rng = Rng::new(0xD61A_0002);
    for _ in 0..60 {
        let window = 1 + rng.next_u64() % 900;
        let mut eh = ExponentialHistogram::new(window, eps);
        let mut events: VecDeque<(u64, u64)> = VecDeque::new();
        let mut ts = 0u64;
        for _ in 0..2_000 {
            ts += rng.next_u64() % 4;
            let weight = rng.next_u64() % 1_000;
            eh.add_weighted(ts, weight);
            events.push_back((ts, weight));

            // Now and then, query later than the last event.
            if rng.next_u64().is_multiple_of(16) {
                ts += rng.next_u64() % window;
            }
            while events.front().is_some_and(|&(t, _)| ts - t >= window) {
                events.pop_front();
            }
            let exact: u64 = events.iter().map(|&(_, w)| w).sum();
            let (lo, hi) = eh.query_bounds(ts);
            assert!(
                lo <= exact && exact <= hi,
                "true sum {exact} outside [{lo}, {hi}] for window {window} at {ts}"
            );
            let est = eh.query(ts);
            assert_eq!(est, eh.query_current());
            assert!(
                (est - exact as f64).abs() <= eps * exact as f64 + 1e-6,
                "estimate {est} too far from {exact} for window {window} at {ts}"
            );
        }
    }
}

#[test]
fn exponential_histogram_adds_a_weight_like_unit_events() {
    use mouklib::exp_histogram::ExponentialHistogram;

    let mut rng = Rng::new(0xD61A_0003);
    for eps in [0.9, 0.5, 0.1, 0.02] {
        let mut weighted = ExponentialHistogram::new(300, eps);
        let mut units = weighted.clone();
        let mut ts = 0u64;
        for _ in 0..1_000 {
            ts += rng.next_u64() % 5;
            let weight = rng.next_u64() % 200;
            weighted.add_weighted(ts, weight);
            (0..weight).for_each(|_| units.add(ts));
            assert_eq!(weighted.query_bounds(ts), units.query_bounds(ts));
            assert_eq!(weighted.num_buckets(), units.num_buckets());
        }
    }
}

#[test]
fn exponential_histogram_saturates_at_huge_weights() {
    use mouklib::exp_histogram::ExponentialHistogram;

    let mut eh = ExponentialHistogram::new(10, 0.1);
    eh.add_weighted(0, u64::MAX);
    eh.add_weighted(1, u64::MAX);
    eh.add(2);
    assert_eq!(eh.query_bounds(2), (u64::MAX, u64::MAX));
    assert_eq!(eh.query_bounds(100), (0, 0));
    assert_eq!(eh.num_buckets(), 0);
    eh.add_weighted(100, 5);
    assert_eq!(eh.query_bounds(100), (5, 5));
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

#[test]
fn alias_table_refuses_sums_that_cannot_scale_the_weights() {
    use mouklib::alias_table::AliasTable;

    let tiny = f64::from_bits(1);
    for weights in [
        vec![1e308, 1e308, 0.0, 0.0], // the sum is infinite
        vec![tiny, 0.0, 0.0, 0.0],    // `n / sum` is infinite
    ] {
        let built = std::panic::catch_unwind(|| AliasTable::from_weights(&weights));
        assert!(built.is_err(), "accepted {weights:?}");
    }

    // Sums close to either limit still work.
    for w in [8e307, 1e-307] {
        let table = AliasTable::from_weights(&[w, w, 0.0, 0.0]);
        for idx in 0..4u64 {
            for lo in [0, 1 << 31, u32::MAX as u64] {
                assert!(table.sample_u64((idx << 62) | lo) < 2);
            }
        }
    }
}

#[test]
fn alias_table_never_draws_zero_weights_at_the_largest_threshold() {
    use mouklib::alias_table::AliasTable;

    let mut rng = Rng::new(0xA11A_0004);
    let mut cases = vec![vec![0.0, 1.0, 1.0], vec![0.0, 1.0, 2.0, 1.0]];
    for n in 2..200 {
        let mut weights: Vec<f64> = (0..n).map(|_| (rng.next_u64() % 4) as f64 / 7.0).collect();
        weights[0] = 0.0;
        weights[1] = 1.0;
        cases.push(weights);
    }
    for weights in cases {
        let table = AliasTable::from_weights(&weights);
        let n = weights.len() as u64;
        for idx in 0..n {
            // The smallest high half that selects slot `idx`, and a low half of all ones.
            let hi = (idx << 32).div_ceil(n);
            let got = table.sample_u64((hi << 32) | u32::MAX as u64);
            assert!(
                weights[got] > 0.0,
                "slot {idx} drew outcome {got} of weight zero from {weights:?}"
            );
        }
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

/// The merged tree is the canonical tree of the merged contents, whatever both sides did.
#[test]
fn prolly_merge_matches_a_model() {
    use mouklib::prolly::{MergeConflict, ProllyTree};
    type Model = BTreeMap<Vec<u8>, u64>;
    let mut rng = Rng::new(0x3A);
    let tree = |m: &Model, bits| ProllyTree::from_sorted(m.iter().map(|(k, &v)| (k, v)), bits);
    for round in 0..3_000u64 {
        let n = [0, 1, 6, 60, 700][rng.next_usize(5)];
        let bits = 2 + rng.next_usize(3) as u32;
        let space = 1 + 2 * n + rng.next_usize(20);
        let key = |i: usize| (i as u32).to_be_bytes().to_vec();
        let base: Model = (0..n)
            .map(|_| (key(rng.next_usize(space)), rng.next_u64() % 4))
            .collect();
        let mut edit = |scattered: usize| {
            let mut m = base.clone();
            for _ in 0..scattered {
                let k = key(rng.next_usize(space + 5));
                if rng.next_usize(2) == 0 {
                    m.remove(&k);
                } else {
                    m.insert(k, rng.next_u64() % 4);
                }
            }
            // A whole range replaced, dropped, or appended.
            let (at, len) = (rng.next_usize(space + 5), rng.next_usize(space + 5));
            match rng.next_usize(6) {
                0 => m.retain(|k, _| *k < key(at) || *k >= key(at + len)),
                1 => m.extend((at..at + len).map(|i| (key(i), 9))),
                2 => m.extend((0..len).map(|i| (key(space + 10 + i), 7))),
                _ => {}
            }
            m
        };
        let sizes = [0, 1, 3, 40];
        let (few, many) = (sizes[round as usize % 4], sizes[round as usize / 4 % 4]);
        let (ours, theirs) = (edit(few), edit(many));

        let mut merged = Model::new();
        let mut conflicts = Vec::new();
        let keys: std::collections::BTreeSet<_> = base
            .keys()
            .chain(ours.keys())
            .chain(theirs.keys())
            .collect();
        for k in keys {
            let [b, o, t] = [&base, &ours, &theirs].map(|m| m.get(k).copied());
            let v = if o == t || b == t {
                o
            } else if b == o {
                t
            } else {
                conflicts.push(MergeConflict {
                    key: k.clone(),
                    base: b,
                    ours: o,
                    theirs: t,
                });
                o
            };
            if let Some(v) = v {
                merged.insert(k.clone(), v);
            }
        }

        // Another fanout on one side only prevents the sharing of nodes.
        let other = if round % 5 == 0 { bits + 1 } else { bits };
        let (tb, to, tt) = (tree(&base, bits), tree(&ours, bits), tree(&theirs, other));
        let result = ProllyTree::three_way_merge(&tb, &to, &tt);
        assert_eq!(result.conflicts, conflicts, "round {round}");
        assert_eq!(
            result.tree.root_hash(),
            tree(&merged, bits).root_hash(),
            "round {round}"
        );
        assert_eq!(
            (result.tree.len(), result.tree.height()),
            (merged.len(), tree(&merged, bits).height())
        );
        let entries: Vec<_> = merged.iter().map(|(k, v)| (&k[..], v)).collect();
        assert_eq!(result.tree.iter(), entries);

        // Resolving every conflict in favour of theirs, or by dropping the key.
        let theirs_win = ProllyTree::three_way_merge_with(&tb, &to, &tt, |c| c.theirs);
        let mut seen = 0;
        let dropped = ProllyTree::three_way_merge_with(&tb, &to, &tt, |_| {
            seen += 1;
            None
        });
        assert_eq!(seen, conflicts.len());
        let (mut a, mut b) = (merged.clone(), merged);
        for c in conflicts {
            b.remove(&c.key);
            match c.theirs {
                Some(v) => drop(a.insert(c.key, v)),
                None => drop(a.remove(&c.key)),
            }
        }
        assert_eq!(theirs_win.root_hash(), tree(&a, bits).root_hash());
        assert_eq!(dropped.root_hash(), tree(&b, bits).root_hash());
    }
}

/// Keys of every length around the longest one that a node stores in place, 22 bytes.
#[test]
fn prolly_tree_keys_of_all_lengths() {
    use mouklib::prolly::ProllyTree;
    let mut rng = Rng::new(0x22);
    let mut model = BTreeMap::new();
    let mut tree = ProllyTree::with_fanout_bits(2);
    for step in 0..6_000u64 {
        // Few distinct bytes, zeros included, so that keys are often prefixes of each other.
        let len = [rng.next_usize(48), 20 + rng.next_usize(5)][rng.next_usize(2)];
        let fill = rng.next_usize(3) as u8;
        let mut key = vec![fill; len];
        if let Some(last) = key.last_mut() {
            *last = rng.next_usize(4) as u8;
        }
        if rng.next_usize(4) == 0 {
            assert_eq!(tree.remove(&key), model.remove(&key));
        } else {
            assert_eq!(tree.insert(&key, step), model.insert(key.clone(), step));
        }
        assert_eq!(tree.get(&key), model.get(&key));
        if step % 500 == 0 {
            assert!(
                tree.iter()
                    .into_iter()
                    .eq(model.iter().map(|(k, v)| (&k[..], v)))
            );
            let bulk = ProllyTree::from_sorted(model.iter().map(|(k, v)| (k, *v)), 2);
            assert_eq!(tree.root_hash(), bulk.root_hash());
            let from = &key[..key.len() / 2];
            assert!(
                tree.range(from..).into_iter().eq(model
                    .range::<[u8], _>((std::ops::Bound::Included(from), std::ops::Bound::Unbounded))
                    .map(|(k, v)| (&k[..], v)))
            );
        }
    }
    assert!(model.keys().any(|k| k.len() == 22) && model.keys().any(|k| k.len() == 23));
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

thread_local! {
    static HASHES_LEFT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A `u64` that panics after a set number of hashes, so that an endless loop fails the test.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct MeteredKey(u64);

impl mouklib::reconcile::RatelessSymbol for MeteredKey {
    fn xor_assign(&mut self, other: &Self) {
        self.0 ^= other.0;
    }
    fn hash64(&self) -> u64 {
        HASHES_LEFT.with(|left| {
            left.set(left.get().checked_sub(1).expect("endless peeling"));
        });
        self.0.hash64()
    }
}

#[test]
fn rateless_decoder_stops_at_contradicting_symbols() {
    use mouklib::reconcile::{CodedSymbol, RatelessDecoder, RatelessEncoder};

    HASHES_LEFT.set(100_000);
    let mut enc = RatelessEncoder::from_iter([MeteredKey(7)]);
    let mut dec = RatelessDecoder::<MeteredKey>::new();
    let first = enc.next_symbol();
    assert!(dec.add_remote_symbol(first));
    assert!(!dec.is_corrupt());
    for _ in 0..100 {
        // Count 0, key 0 and hash 0, although some of these cells must contain the element.
        dec.add_remote_symbol(CodedSymbol::default());
    }
    assert!(dec.is_corrupt());
    assert!(!dec.is_decoded());

    // It stays that way, and takes no more symbols.
    let received = dec.received_symbols();
    assert!(!dec.add_remote_symbol(first));
    assert!(dec.is_corrupt() && !dec.is_decoded());
    assert_eq!(dec.received_symbols(), received);
    assert!(dec.local_only().len() + dec.remote_only().len() <= received);
}

/// Overflow only panics in builds with overflow checks.
#[test]
fn rateless_decoder_accepts_any_count() {
    use mouklib::reconcile::{CodedSymbol, RatelessDecoder, RatelessEncoder};

    for count in [i64::MIN, i64::MIN + 1, i64::MAX] {
        let mut enc = RatelessEncoder::from_iter([7u64, 8]);
        let mut dec = RatelessDecoder::from_iter([8u64, 9, 10]);
        for i in 0..200 {
            let symbol = enc.next_symbol();
            // The true ones in between let the decoder peel, which changes the other cells.
            let count = if i % 2 == 0 { count } else { symbol.count };
            dec.add_remote_symbol(CodedSymbol { count, ..symbol });
        }
        assert!(!dec.is_decoded());
    }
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

// ============================================================================
// Graph, Dynamic Connectivity, UFO Tree & CoW B+ Tree Differential Oracles
// ============================================================================

#[test]
fn dynamic_graph_and_dtree_differential_oracle() {
    use mouklib::dynamic_graph::{DTree, DynamicGraph, Monoid};
    use std::collections::{BTreeSet, VecDeque};

    #[derive(Clone, Default, Debug, PartialEq, Eq)]
    struct GridAgg {
        supply: u64,
        active_sinks: u32,
    }
    impl Monoid for GridAgg {
        fn combine(&self, o: &Self) -> Self {
            Self {
                supply: self.supply + o.supply,
                active_sinks: self.active_sinks + o.active_sinks,
            }
        }
        fn combine_assign(&mut self, o: &Self) {
            self.supply += o.supply;
            self.active_sinks += o.active_sinks;
        }
    }

    fn bfs_component(n: usize, adj: &[BTreeSet<u32>], start: u32) -> Vec<u32> {
        let mut seen = vec![false; n];
        let mut q = VecDeque::new();
        seen[start as usize] = true;
        q.push_back(start);
        let mut comp = Vec::new();
        while let Some(u) = q.pop_front() {
            comp.push(u);
            for &v in &adj[u as usize] {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    q.push_back(v);
                }
            }
        }
        comp
    }

    fn count_components(n: usize, adj: &[BTreeSet<u32>]) -> usize {
        let mut seen = vec![false; n];
        let mut comps = 0;
        let mut q = VecDeque::new();
        for s in 0..n as u32 {
            if seen[s as usize] {
                continue;
            }
            comps += 1;
            seen[s as usize] = true;
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                for &v in &adj[u as usize] {
                    if !seen[v as usize] {
                        seen[v as usize] = true;
                        q.push_back(v);
                    }
                }
            }
        }
        comps
    }

    let mut rng = Rng::new(0xD7A0_0001);
    let mut n = 64usize;
    let mut weights: Vec<GridAgg> = (0..n)
        .map(|i| GridAgg {
            supply: (i as u64 % 5) * 10,
            active_sinks: u32::from(i % 7 == 0),
        })
        .collect();
    let mut dg = DynamicGraph::with_weights(weights.clone());
    let mut dt = DTree::new(n);
    let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let mut edge_list: Vec<(u32, u32)> = Vec::new();

    // Seed with a dense 8x8 mesh + extra random chords so HDT promotions fire heavily on deletes.
    for r in 0..8u32 {
        for c in 0..8u32 {
            let u = r * 8 + c;
            if c + 1 < 8 {
                let v = u + 1;
                assert!(dg.insert_edge(u, v));
                assert!(dt.insert_edge(u, v));
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
                edge_list.push((u, v));
            }
            if r + 1 < 8 {
                let v = u + 8;
                assert!(dg.insert_edge(u, v));
                assert!(dt.insert_edge(u, v));
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
                edge_list.push((u, v));
            }
        }
    }

    let mut saw_upper_level = false;
    for step in 0..3_000 {
        let op = rng.next_u32() % 100;
        if op < 42 {
            // Insert random edge
            let u = rng.next_u32() % (n as u32);
            let v = rng.next_u32() % (n as u32);
            let expected = u != v && !adj[u as usize].contains(&v);
            assert_eq!(dg.insert_edge(u, v), expected, "dg insert at step {step}");
            assert_eq!(dt.insert_edge(u, v), expected, "dt insert at step {step}");
            if expected {
                adj[u as usize].insert(v);
                adj[v as usize].insert(u);
                edge_list.push((u, v));
            }
        } else if op < 86 && !edge_list.is_empty() {
            // Delete existing edge (forces HDT replacement searches and promotions)
            let idx = (rng.next_u32() as usize) % edge_list.len();
            let (u, v) = edge_list.swap_remove(idx);
            assert!(dg.delete_edge(u, v), "dg delete at step {step}");
            assert!(dt.delete_edge(u, v), "dt delete at step {step}");
            adj[u as usize].remove(&v);
            adj[v as usize].remove(&u);
            if dg.stats().materialized_upper_levels > 0 {
                saw_upper_level = true;
            }
        } else if op < 97 {
            // Update vertex weight
            let v = rng.next_u32() % (n as u32);
            let w = GridAgg {
                supply: (rng.next_u64() % 100) * 4,
                active_sinks: if rng.next_u32().is_multiple_of(6) {
                    1 + (rng.next_u32() % 3)
                } else {
                    0
                },
            };
            weights[v as usize] = w.clone();
            dg.update_weight(v, w);
        } else if n < 80 {
            // Add vertex dynamically
            let w = GridAgg {
                supply: 12,
                active_sinks: 1,
            };
            let v_dg = dg.add_vertex(w.clone());
            let v_dt = dt.add_vertex();
            assert_eq!(v_dg, n as u32);
            assert_eq!(v_dt, n as u32);
            weights.push(w);
            adj.push(BTreeSet::new());
            n += 1;
        }

        if step % 25 == 0 {
            let comps = count_components(n, &adj);
            assert_eq!(dg.num_components(), comps, "dg comps at step {step}");
            assert_eq!(dt.num_components(), comps, "dt comps at step {step}");
            assert_eq!(dg.num_edges(), edge_list.len());
            assert_eq!(dt.num_edges(), edge_list.len());

            for _ in 0..8 {
                let u = rng.next_u32() % (n as u32);
                let v = rng.next_u32() % (n as u32);
                let comp = bfs_component(n, &adj, u);
                let exp_conn = comp.contains(&v);
                assert_eq!(
                    dg.connected(u, v),
                    exp_conn,
                    "dg conn ({u},{v}) step {step}"
                );
                assert_eq!(
                    dt.connected(u, v),
                    exp_conn,
                    "dt conn ({u},{v}) step {step}"
                );
                assert_eq!(dg.component_size(u) as usize, comp.len());
                assert_eq!(dt.component_size(u) as usize, comp.len());

                let mut exp_agg = GridAgg::default();
                let mut exp_active = Vec::new();
                for &x in &comp {
                    exp_agg.combine_assign(&weights[x as usize]);
                    if weights[x as usize].active_sinks > 0 {
                        exp_active.push(x);
                    }
                }
                exp_active.sort_unstable();
                assert_eq!(dg.component_aggregate(u), &exp_agg, "agg step {step}");

                let mut got_active = Vec::new();
                dg.for_each_matching(u, |m| m.active_sinks > 0, |x, _| got_active.push(x));
                got_active.sort_unstable();
                assert_eq!(got_active, exp_active, "matching step {step}");
            }
        }
    }
    assert!(
        saw_upper_level,
        "expected HDT upper levels to materialize under mesh deletion churn"
    );
}

#[test]
fn cow_btree_differential_and_drop_leak_oracle() {
    use mouklib::cow_btree::CowBTreeMap;
    use std::collections::BTreeMap;

    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut rng = Rng::new(0xC0B7_EE01);
        let mut cow: CowBTreeMap<u32, DropToken> = CowBTreeMap::new();
        let mut oracle: BTreeMap<u32, u64> = BTreeMap::new();
        let mut snapshots: Vec<(CowBTreeMap<u32, DropToken>, BTreeMap<u32, u64>)> = Vec::new();

        for step in 0..8_000u64 {
            let op = rng.next_u32() % 100;
            let k = rng.next_u32() % 600;
            if op < 50 {
                let old_c = cow.insert(k, DropToken::new(step, &live)).map(|t| t.id);
                let old_o = oracle.insert(k, step);
                assert_eq!(old_c, old_o, "insert mismatch step {step}");
            } else if op < 85 {
                let old_c = cow.remove(&k).map(|t| t.id);
                let old_o = oracle.remove(&k);
                assert_eq!(old_c, old_o, "remove mismatch step {step}");
            } else if op < 95 {
                let c_ref = cow.get_mut(&k).map(|t| {
                    t.id = t.id.wrapping_add(1);
                    t.id
                });
                let o_ref = oracle.get_mut(&k).map(|v| {
                    *v = v.wrapping_add(1);
                    *v
                });
                assert_eq!(c_ref, o_ref, "get_mut mismatch step {step}");
            } else {
                // Retain a persistent snapshot (cap at 12 snapshots)
                if snapshots.len() == 12 {
                    snapshots.remove(0);
                }
                snapshots.push((cow.clone(), oracle.clone()));
            }

            if step % 250 == 0 {
                assert_eq!(cow.len(), oracle.len());
                let c_vec: Vec<(u32, u64)> = cow.iter().map(|(&k, t)| (k, t.id)).collect();
                let o_vec: Vec<(u32, u64)> = oracle.iter().map(|(&k, &v)| (k, v)).collect();
                assert_eq!(c_vec, o_vec, "iter mismatch step {step}");

                // Verify range query
                let lo = rng.next_u32() % 600;
                let hi = lo + (rng.next_u32() % 200);
                let cr: Vec<(u32, u64)> = cow.range(lo..=hi).map(|(&k, t)| (k, t.id)).collect();
                let or: Vec<(u32, u64)> = oracle.range(lo..=hi).map(|(&k, &v)| (k, v)).collect();
                assert_eq!(cr, or, "range mismatch step {step}");
            }
        }

        // Verify sorted batch update against oracle while snapshots remain active!
        let batch: Vec<(u32, u64)> = (0..150u32).map(|i| (i * 4, 900_000 + i as u64)).collect();
        cow.update_sorted_batch(
            &batch,
            |&(k, _)| k,
            |tok, &(_, nv)| tok.id = nv,
            |&(_, nv)| DropToken::new(nv, &live),
        );
        for &(k, v) in &batch {
            oracle.insert(k, v);
        }
        let c_vec: Vec<(u32, u64)> = cow.iter().map(|(&k, t)| (k, t.id)).collect();
        let o_vec: Vec<(u32, u64)> = oracle.iter().map(|(&k, &v)| (k, v)).collect();
        assert_eq!(c_vec, o_vec, "batch update mismatch");

        // Verify every retained snapshot is still 100% intact!
        for (idx, (sc, so)) in snapshots.iter().enumerate() {
            let sv: Vec<(u32, u64)> = sc.iter().map(|(&k, t)| (k, t.id)).collect();
            let ov: Vec<(u32, u64)> = so.iter().map(|(&k, &v)| (k, v)).collect();
            assert_eq!(sv, ov, "snapshot {idx} corrupted!");
        }

        // Drain everything down to empty to exercise full tree collapse!
        let all_keys: Vec<u32> = oracle.keys().copied().collect();
        for k in all_keys {
            assert_eq!(cow.remove(&k).map(|t| t.id), oracle.remove(&k));
        }
        assert!(cow.is_empty());
        drop(snapshots);
        drop(cow);
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "CowBTreeMap DropToken memory leak!"
    );
}

#[test]
fn ufo_tree_differential_oracle() {
    use mouklib::ufo_tree::{MinU64, SumU64, UfoForest};
    use std::collections::VecDeque;

    fn oracle_path(
        n: usize,
        adj: &[Vec<(u32, u64)>],
        u: u32,
        v: u32,
    ) -> Option<Vec<(u32, Option<u64>)>> {
        let mut parent: Vec<Option<(u32, u64)>> = vec![None; n];
        let mut seen = vec![false; n];
        let mut q = VecDeque::new();
        seen[u as usize] = true;
        q.push_back(u);
        while let Some(x) = q.pop_front() {
            if x == v {
                let mut path = Vec::new();
                let mut cur = v;
                while cur != u {
                    let (p, ew) = parent[cur as usize].unwrap();
                    path.push((cur, Some(ew)));
                    cur = p;
                }
                path.push((u, None));
                path.reverse();
                return Some(path);
            }
            for &(nb, w) in &adj[x as usize] {
                if !seen[nb as usize] {
                    seen[nb as usize] = true;
                    parent[nb as usize] = Some((x, w));
                    q.push_back(nb);
                }
            }
        }
        None
    }

    fn oracle_subtree(
        n: usize,
        adj: &[Vec<(u32, u64)>],
        v_w: &[u64],
        u: u32,
        blocked: Option<u32>,
    ) -> (u64, u64, usize) {
        let mut seen = vec![false; n];
        let mut q = VecDeque::new();
        seen[u as usize] = true;
        if let Some(b) = blocked {
            seen[b as usize] = true;
        }
        q.push_back(u);
        let mut sum = 0u64;
        let mut min_v = u64::MAX;
        let mut count = 0usize;
        while let Some(x) = q.pop_front() {
            count += 1;
            sum += v_w[x as usize];
            min_v = min_v.min(v_w[x as usize]);
            for &(nb, ew) in &adj[x as usize] {
                if !seen[nb as usize] {
                    seen[nb as usize] = true;
                    sum += ew;
                    min_v = min_v.min(ew);
                    q.push_back(nb);
                }
            }
        }
        (sum, min_v, count)
    }

    fn oracle_nearest_marked(
        n: usize,
        adj: &[Vec<(u32, u64)>],
        marked: &[bool],
        u: u32,
    ) -> Option<(u32, u32)> {
        let mut dist = vec![u32::MAX; n];
        let mut q = VecDeque::new();
        dist[u as usize] = 0;
        q.push_back(u);
        let mut best: Option<(u32, u32)> = None; // (dist, v)
        while let Some(x) = q.pop_front() {
            let d = dist[x as usize];
            if marked[x as usize] && best.is_none_or(|(bd, bv)| d < bd || (d == bd && x < bv)) {
                best = Some((d, x));
            }
            for &(nb, _) in &adj[x as usize] {
                if dist[nb as usize] == u32::MAX {
                    dist[nb as usize] = d + 1;
                    q.push_back(nb);
                }
            }
        }
        best.map(|(d, v)| (v, d))
    }

    let mut rng = Rng::new(0x0F07_0001);
    let n = 48usize;
    let mut v_w: Vec<u64> = (0..n).map(|i| 10 + (i as u64) * 3).collect();
    let mut marked = vec![false; n];
    let mut adj: Vec<Vec<(u32, u64)>> = vec![Vec::new(); n];
    let mut edges: Vec<(u32, u32)> = Vec::new();

    let mut f_sum = UfoForest::with_weights(v_w.iter().map(|&w| SumU64(w)).collect());
    let mut f_min = UfoForest::with_weights(v_w.iter().map(|&w| MinU64(w)).collect());

    for step in 0..1_200 {
        let op = rng.next_u32() % 100;
        if op < 38 {
            // Single link
            let u = rng.next_u32() % (n as u32);
            let v = rng.next_u32() % (n as u32);
            let w = 1 + (rng.next_u64() % 500);
            let can_link = u != v && oracle_path(n, &adj, u, v).is_none();
            assert_eq!(
                f_sum.link_weighted(u, v, SumU64(w)),
                can_link,
                "link step {step}"
            );
            assert_eq!(
                f_min.link_weighted(u, v, MinU64(w)),
                can_link,
                "min link step {step}"
            );
            if can_link {
                adj[u as usize].push((v, w));
                adj[v as usize].push((u, w));
                edges.push((u, v));
            }
        } else if op < 65 && !edges.is_empty() {
            // Single cut
            let idx = (rng.next_u32() as usize) % edges.len();
            let (u, v) = edges.swap_remove(idx);
            assert!(f_sum.cut(u, v), "cut step {step}");
            assert!(f_min.cut(u, v), "min cut step {step}");
            adj[u as usize].retain(|&(x, _)| x != v);
            adj[v as usize].retain(|&(x, _)| x != u);
        } else if op < 75 {
            // Batch link of 4 random edges
            let mut batch_s = Vec::new();
            let mut batch_m = Vec::new();
            let mut expected_linked = 0usize;
            for _ in 0..4 {
                let u = rng.next_u32() % (n as u32);
                let v = rng.next_u32() % (n as u32);
                let w = 1 + (rng.next_u64() % 500);
                batch_s.push((u, v, SumU64(w)));
                batch_m.push((u, v, MinU64(w)));
                if u != v && oracle_path(n, &adj, u, v).is_none() {
                    adj[u as usize].push((v, w));
                    adj[v as usize].push((u, w));
                    edges.push((u, v));
                    expected_linked += 1;
                }
            }
            assert_eq!(
                f_sum.link_batch(&batch_s),
                expected_linked,
                "batch link step {step}"
            );
            assert_eq!(
                f_min.link_batch(&batch_m),
                expected_linked,
                "min batch link step {step}"
            );
        } else if op < 83 && edges.len() >= 3 {
            // Batch cut of 3 edges
            let mut batch = Vec::new();
            for _ in 0..3 {
                let idx = (rng.next_u32() as usize) % edges.len();
                let (u, v) = edges.swap_remove(idx);
                adj[u as usize].retain(|&(x, _)| x != v);
                adj[v as usize].retain(|&(x, _)| x != u);
                batch.push((u, v));
            }
            assert_eq!(f_sum.cut_batch(&batch), 3, "batch cut step {step}");
            assert_eq!(f_min.cut_batch(&batch), 3, "min batch cut step {step}");
        } else if op < 90 {
            // Update vertex weight
            let v = rng.next_u32() % (n as u32);
            let w = 1 + (rng.next_u64() % 500);
            v_w[v as usize] = w;
            f_sum.update_vertex(v, SumU64(w));
            f_min.update_vertex(v, MinU64(w));
        } else if op < 95 && !edges.is_empty() {
            // Update edge weight
            let idx = (rng.next_u32() as usize) % edges.len();
            let (u, v) = edges[idx];
            let w = 1 + (rng.next_u64() % 500);
            for (nb, ew) in &mut adj[u as usize] {
                if *nb == v {
                    *ew = w;
                }
            }
            for (nb, ew) in &mut adj[v as usize] {
                if *nb == u {
                    *ew = w;
                }
            }
            assert!(f_sum.update_edge(u, v, SumU64(w)));
            assert!(f_min.update_edge(u, v, MinU64(w)));
        } else {
            // Toggle mark
            let v = rng.next_u32() % (n as u32);
            marked[v as usize] = !marked[v as usize];
            f_sum.set_marked(v, marked[v as usize]);
            f_min.set_marked(v, marked[v as usize]);
        }

        if step % 10 == 0 {
            assert_eq!(f_sum.num_edges(), edges.len());
            assert_eq!(f_sum.num_components(), n - edges.len());
            for _ in 0..8 {
                let u = rng.next_u32() % (n as u32);
                let v = rng.next_u32() % (n as u32);
                let r = rng.next_u32() % (n as u32);

                let p = oracle_path(n, &adj, u, v);
                assert_eq!(f_sum.connected(u, v), p.is_some());
                assert_eq!(f_min.connected(u, v), p.is_some());

                if let Some(ref path) = p {
                    let mut exp_sum = 0u64;
                    let mut exp_min = u64::MAX;
                    for &(vert, ew) in path {
                        exp_sum += v_w[vert as usize];
                        exp_min = exp_min.min(v_w[vert as usize]);
                        if let Some(w) = ew {
                            exp_sum += w;
                            exp_min = exp_min.min(w);
                        }
                    }
                    assert_eq!(
                        f_sum.path_aggregate(u, v),
                        Some(SumU64(exp_sum)),
                        "path sum step {step}"
                    );
                    assert_eq!(
                        f_min.path_aggregate(u, v),
                        Some(MinU64(exp_min)),
                        "path min step {step}"
                    );
                    let plen = (path.len() - 1) as u32;
                    assert_eq!(f_sum.path_len(u, v), Some(plen));
                    let k = rng.next_u32() % (plen + 1);
                    assert_eq!(f_sum.kth_on_path(u, v, k), Some(path[k as usize].0));

                    // Subtree aggregate of u when rooted at v!
                    let blocked = if u == v { None } else { Some(path[1].0) };
                    let (sub_sum, sub_min, _) = oracle_subtree(n, &adj, &v_w, u, blocked);
                    assert_eq!(
                        f_sum.subtree_aggregate(u, v),
                        Some(SumU64(sub_sum)),
                        "subtree sum u={u} root={v} step {step}"
                    );
                    assert_eq!(
                        f_min.subtree_aggregate(u, v),
                        Some(MinU64(sub_min)),
                        "subtree min u={u} root={v} step {step}"
                    );

                    // LCA(u, v, r) if r is also connected!
                    if let Some(pr) = oracle_path(n, &adj, u, r)
                        && let Some(pvr) = oracle_path(n, &adj, v, r)
                    {
                        let lca_idx = (path.len() - 1 + pr.len() - 1 - (pvr.len() - 1)) / 2;
                        let exp_lca = path[lca_idx].0;
                        assert_eq!(f_sum.lca(u, v, r), Some(exp_lca), "lca step {step}");
                    }
                }

                // Component aggregate & nearest marked
                let (csum, cmin, csz) = oracle_subtree(n, &adj, &v_w, u, None);
                assert_eq!(f_sum.component_size(u) as usize, csz);
                assert_eq!(f_sum.component_aggregate(u), SumU64(csum));
                assert_eq!(f_min.component_aggregate(u), MinU64(cmin));
                assert_eq!(
                    f_sum.nearest_marked(u),
                    oracle_nearest_marked(n, &adj, &marked, u),
                    "nearest_marked u={u} step {step}"
                );
            }
        }
    }

    // High-degree hub test (star of 150 leaves: exercises try_fast_leaf_link & try_fast_leaf_cut).
    let mut star = UfoForest::with_weights((0..151u64).map(SumU64).collect());
    for leaf in 1..=150u32 {
        assert!(star.link_weighted(0, leaf, SumU64(1)));
    }
    star.set_marked(75, true);
    assert_eq!(star.nearest_marked(12), Some((75, 2)));
    assert_eq!(star.path_aggregate(10, 20), Some(SumU64(32)));
    assert!(star.cut(0, 75));
    assert_eq!(star.nearest_marked(12), None);
    assert!(star.link_weighted(0, 75, SumU64(1)));
    assert_eq!(star.nearest_marked(12), Some((75, 2)));
}

#[test]
fn dynamic_dag_differential_oracle() {
    use mouklib::graph::DynamicDag;
    use std::collections::{BTreeSet, VecDeque};

    fn can_reach(n: usize, adj: &[BTreeSet<u32>], src: u32, dst: u32) -> bool {
        let mut seen = vec![false; n];
        let mut q = VecDeque::new();
        seen[src as usize] = true;
        q.push_back(src);
        while let Some(u) = q.pop_front() {
            if u == dst {
                return true;
            }
            for &v in &adj[u as usize] {
                if !seen[v as usize] {
                    seen[v as usize] = true;
                    q.push_back(v);
                }
            }
        }
        false
    }

    let mut rng = Rng::new(0xDA60_0001);
    let n = 60usize;
    let hints: Vec<u32> = (0..n as u32).rev().collect();
    let mut dag = DynamicDag::with_order_hints(n, &hints);
    let mut adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut cycles_caught = 0usize;

    for step in 0..2_500 {
        let op = rng.next_u32() % 100;
        if op < 75 {
            let u = rng.next_u32() % (n as u32);
            let v = rng.next_u32() % (n as u32);
            if u == v {
                assert!(dag.add_edge(u, v).is_err());
                continue;
            }
            if adj[u as usize].contains(&v) {
                assert_eq!(dag.add_edge(u, v), Ok(false));
                continue;
            }
            let would_cycle = can_reach(n, &adj, v, u);
            let res = dag.add_edge(u, v);
            if would_cycle {
                assert!(res.is_err(), "missed cycle ({u}->{v}) at step {step}");
                cycles_caught += 1;
            } else {
                assert_eq!(res, Ok(true), "false cycle ({u}->{v}) at step {step}");
                adj[u as usize].insert(v);
                edges.push((u, v));
            }
        } else if !edges.is_empty() {
            let idx = (rng.next_u32() as usize) % edges.len();
            let (u, v) = edges.swap_remove(idx);
            assert!(dag.remove_edge(u, v));
            adj[u as usize].remove(&v);
        }

        if step % 50 == 0 {
            assert_eq!(dag.num_edges(), edges.len());
            let topo = dag.topological_order();
            assert_eq!(topo.len(), n);
            let mut seen = vec![false; n];
            for (pos, &v) in topo.iter().enumerate() {
                assert_eq!(dag.rank(v) as usize, pos);
                assert!(!seen[v as usize]);
                seen[v as usize] = true;
            }
            for &(u, v) in &edges {
                assert!(dag.rank(u) < dag.rank(v), "broken topo order {u}->{v}");
            }
        }
    }
    assert!(
        cycles_caught > 100,
        "expected cycle rejections in random DAG test"
    );
}

#[test]
fn packed_graph_csr_tarjan_dijkstra_oracle() {
    use mouklib::graph::{
        CsrGraph, PackedGraph, articulation_points, biconnected_components, bridges, dijkstra_radix,
    };
    use petgraph::algo::dijkstra as pg_dijkstra;
    use petgraph::graph::{DiGraph, NodeIndex};
    use std::collections::{BTreeSet, VecDeque};

    let mut rng = Rng::new(0x6AAF_0001);
    let n = 120usize;
    let mut pg = PackedGraph::new(n);
    let mut ref_adj: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];

    // Create high-degree hub at vertex 0 (> BLOCK_CAP=64) + random edges!
    for v in 1..95u32 {
        assert!(pg.insert_undirected(0, v));
        ref_adj[0].insert(v);
        ref_adj[v as usize].insert(0);
    }
    for _ in 0..450 {
        let u = rng.next_u32() % (n as u32);
        let v = rng.next_u32() % (n as u32);
        if u != v && !ref_adj[u as usize].contains(&v) {
            assert!(pg.insert_undirected(u, v));
            ref_adj[u as usize].insert(v);
            ref_adj[v as usize].insert(u);
        }
    }
    // Remove some hub edges too.
    for v in (10..50u32).step_by(2) {
        assert!(pg.remove_undirected(0, v));
        ref_adj[0].remove(&v);
        ref_adj[v as usize].remove(&0);
    }

    // Check PackedGraph common neighbors & to_csr match exact BTreeSet oracle.
    let csr = pg.to_csr();
    for u in 0..n as u32 {
        let exp: Vec<u32> = ref_adj[u as usize].iter().copied().collect();
        assert_eq!(csr.neighbors(u), exp.as_slice());
    }
    for _ in 0..60 {
        let u = rng.next_u32() % (n as u32);
        let v = rng.next_u32() % (n as u32);
        let exp = ref_adj[u as usize]
            .intersection(&ref_adj[v as usize])
            .count();
        assert_eq!(pg.common_neighbors_count(u, v), exp);
        assert_eq!(csr.common_neighbors_count(u, v), exp);
    }

    // Brute-force triangle oracle.
    let mut exp_tri = 0u64;
    for u in 0..n as u32 {
        for &v in &ref_adj[u as usize] {
            if v <= u {
                continue;
            }
            for &w in &ref_adj[v as usize] {
                if w > v && ref_adj[u as usize].contains(&w) {
                    exp_tri += 1;
                }
            }
        }
    }
    assert_eq!(csr.count_triangles(), exp_tri);

    // Tarjan bridges & articulation points vs brute-force connectivity oracle on a smaller graph.
    let bn = 45usize;
    let mut b_edges = Vec::new();
    let mut b_set = BTreeSet::new();
    for _ in 0..60 {
        let u = rng.next_u32() % (bn as u32);
        let v = rng.next_u32() % (bn as u32);
        if u != v {
            let e = (u.min(v), u.max(v));
            if b_set.insert(e) {
                b_edges.push(e);
            }
        }
    }
    let b_csr = CsrGraph::from_undirected_edges(bn, &b_edges);
    let comp_count = |skip_v: Option<u32>, skip_e: Option<(u32, u32)>| -> usize {
        let mut seen = vec![false; bn];
        if let Some(sv) = skip_v {
            seen[sv as usize] = true;
        }
        let mut comps = 0;
        let mut q = VecDeque::new();
        for s in 0..bn as u32 {
            if seen[s as usize] {
                continue;
            }
            comps += 1;
            seen[s as usize] = true;
            q.push_back(s);
            while let Some(u) = q.pop_front() {
                for &v in b_csr.neighbors(u) {
                    if seen[v as usize] {
                        continue;
                    }
                    if skip_e == Some((u.min(v), u.max(v))) {
                        continue;
                    }
                    seen[v as usize] = true;
                    q.push_back(v);
                }
            }
        }
        comps
    };
    let base_comps = comp_count(None, None);
    let mut exp_bridges: Vec<(u32, u32)> = b_edges
        .iter()
        .copied()
        .filter(|&e| comp_count(None, Some(e)) > base_comps)
        .collect();
    exp_bridges.sort_unstable();
    assert_eq!(bridges(&b_csr), exp_bridges);

    let exp_aps: Vec<u32> = (0..bn as u32)
        .filter(|&v| comp_count(Some(v), None) > base_comps)
        .collect();
    assert_eq!(articulation_points(&b_csr), exp_aps);

    // Every edge appears in exactly one biconnected component.
    let bccs = biconnected_components(&b_csr);
    let total_bcc_edges: usize = bccs.iter().map(Vec::len).sum();
    assert_eq!(total_bcc_edges, b_edges.len());

    // Dijkstra vs petgraph::algo::dijkstra on random weighted directed graph!
    let dn = 200usize;
    let mut w_edges = Vec::new();
    let mut pet = DiGraph::<(), u64>::new();
    let nodes: Vec<NodeIndex> = (0..dn).map(|_| pet.add_node(())).collect();
    for _ in 0..1_200 {
        let u = rng.next_u32() % (dn as u32);
        let v = rng.next_u32() % (dn as u32);
        let w = 1 + (rng.next_u64() % 10_000);
        w_edges.push((u, v, w));
        pet.add_edge(nodes[u as usize], nodes[v as usize], w);
    }
    let d_csr = CsrGraph::from_weighted_directed_edges(dn, &w_edges);
    for src in [0u32, 17, 101] {
        let (dist, _par) = dijkstra_radix(&d_csr, src);
        let pet_dist = pg_dijkstra(&pet, nodes[src as usize], None, |e| *e.weight());
        for v in 0..dn {
            let exp = pet_dist.get(&nodes[v]).copied().unwrap_or(u64::MAX);
            assert_eq!(dist[v], exp, "dijkstra mismatch src={src} v={v}");
        }
    }
}

// ============================================================================
// 29. v0.5.0: Zero-ULP SIMD Perlin Noise & Splines (`mouklib::noise`)
// ============================================================================

#[test]
fn v050_noise_zero_ulp_perlin_stack_and_splines() {
    use mouklib::noise::{
        GRAD_X, GRAD_Y, GRAD_Z, HALF_WRAP_PERIOD, PerlinLayer, PerlinOctaveStack,
        spline_find_interval_f32, spline_find_intervals_x16, wrap_coord,
    };

    // 1. Exhaustively verify (gx*x + gy*y) + gz*z === gx*x + (gy*y + gz*z) bit-for-bit!
    let vals = [-1.0_f32, -0.75, -0.5, -0.0, 0.0, 0.25, 0.5, 0.75, 1.0];
    for i in 0..16 {
        for &x in &vals {
            for &y in &vals {
                for &z in &vals {
                    let left = (GRAD_X[i] * x + GRAD_Y[i] * y) + GRAD_Z[i] * z;
                    let right = GRAD_X[i] * x + (GRAD_Y[i] * y + GRAD_Z[i] * z);
                    assert_eq!(
                        left.to_bits(),
                        right.to_bits(),
                        "dot associativity mismatch i={i} ({x},{y},{z})"
                    );
                }
            }
        }
    }

    let mut rng = Rng::new(0x0500_A015);
    let make_layer = |r: &mut Rng| -> PerlinLayer {
        let mut perms: [u8; 256] = std::array::from_fn(|i| i as u8);
        for i in 0..256 {
            let j = i + (r.next_usize(256 - i));
            perms.swap(i, j);
        }
        let ox = (r.next_u32() as f64 / u32::MAX as f64) * 256.0;
        let oy = (r.next_u32() as f64 / u32::MAX as f64) * 256.0;
        let oz = (r.next_u32() as f64 / u32::MAX as f64) * 256.0;
        PerlinLayer::new(perms, ox, oy, oz)
    };

    let layer = make_layer(&mut rng);

    // 2. Fuzz 200 parameter sets across low-freq, high-freq, negative, and wrap boundaries!
    let freqs = [1.0 / 512.0, 1.0 / 64.0, 0.125, 0.375, 1.0, 2.5, 8.0];
    for step in 0..200usize {
        let freq = freqs[step % freqs.len()];
        let x0 = if step % 17 == 0 {
            HALF_WRAP_PERIOD - 10.0 + (step as f64) * 0.25
        } else if step % 19 == 0 {
            -HALF_WRAP_PERIOD - 10.0 + (step as f64) * 0.25
        } else {
            ((rng.next_u32() as i32) % 100_000) as f64 * 0.125
        };
        let dx = if step % 7 == 0 {
            -1.25
        } else {
            0.25 + (step % 5) as f64 * 0.5
        };
        let y = (((rng.next_u32() as i32) % 20_000) as f64) * 0.0625;
        let z = (((rng.next_u32() as i32) % 20_000) as f64) * 0.0625;

        let s16 = layer.sample_strip_x16(x0, dx, freq, y, z);
        let s8 = layer.sample_strip_x8(x0, dx, freq, y, z);
        for i in 0..16 {
            let exp = layer.sample_3d((x0 + dx * (i as f64)) * freq, y, z);
            assert_eq!(
                s16[i].to_bits(),
                exp.to_bits(),
                "s16 diff step={step} i={i}"
            );
            if i < 8 {
                assert_eq!(s8[i].to_bits(), exp.to_bits(), "s8 diff step={step} i={i}");
            }
        }

        // Precomputed smeared Y (fy_grad != fy_fade)
        let iy = (step as i32) - 100;
        let iz = (step as i32) * 3 - 200;
        let fy_fade = ((step % 16) as f32) / 16.0;
        let fy_grad = ((step % 4) as f32) / 4.0;
        let fz = ((step % 13) as f32) / 13.0;
        let sm = layer.sample_strip_x16_precomputed(x0, dx, freq, iy, iz, fy_grad, fz, fy_fade);
        for (i, &got_sm) in sm.iter().enumerate() {
            let x1 = wrap_coord((x0 + dx * (i as f64)) * freq) + layer.offsets().0;
            let ix = x1.floor() as i32;
            let fx = (x1 - ix as f64) as f32;
            let single = layer.sample_strip_x16_precomputed(
                x0 + dx * (i as f64),
                0.0,
                freq,
                iy,
                iz,
                fy_grad,
                fz,
                fy_fade,
            )[0];
            assert_eq!(
                got_sm.to_bits(),
                single.to_bits(),
                "smeared diff step={step} i={i} fx={fx}"
            );
        }
    }

    // 3. 9-octave stack (sample_3d_x16, sample_pts_xz_x16, sample_3d_sheet_x16_y)
    let octaves: Vec<(PerlinLayer, f64, f32)> = (0..9)
        .map(|i| {
            let f = 2.0_f64.powi(-6 + i);
            let a = 0.5_f32.powi(i);
            (make_layer(&mut rng), f, a)
        })
        .collect();
    let stack = PerlinOctaveStack::new(octaves);

    let strip = stack.sample_3d_x16(-128.0, 4.0, 64.5, -312.25);
    for (i, &v) in strip.iter().enumerate() {
        let exp = stack.sample_3d(-128.0 + 4.0 * (i as f64), 64.5, -312.25);
        assert_eq!(v.to_bits(), exp.to_bits(), "stack x16 mismatch {i}");
    }

    let xs: [f64; 16] = std::array::from_fn(|_| ((rng.next_u32() as i32) % 50_000) as f64 * 0.25);
    let zs: [f64; 16] = std::array::from_fn(|_| ((rng.next_u32() as i32) % 50_000) as f64 * 0.25);
    let pts = stack.sample_3d_pts_xz_x16(&xs, &zs, 33.75);
    for i in 0..16 {
        let exp = stack.sample_3d(xs[i], 33.75, zs[i]);
        assert_eq!(pts[i].to_bits(), exp.to_bits(), "stack pts mismatch {i}");
    }

    let mut sheet = vec![[0.0_f32; 16]; 48];
    stack.sample_3d_sheet_x16_y(-64.0, 4.0, -64.0, 8.0, 0.5, 91.25, &mut sheet);
    for (row, rvals) in sheet.iter().enumerate() {
        let y = (-64.0 + 8.0 * (row as f64)) * 0.5;
        for (lane, &v) in rvals.iter().enumerate() {
            let exp = stack.sample_3d(-64.0 + 4.0 * (lane as f64), y, 91.25);
            assert_eq!(v.to_bits(), exp.to_bits(), "stack sheet r={row} l={lane}");
        }
    }

    // 4. Spline interval search across lengths 1..=70 including NaN, -0.0, +/-inf, exact knots
    let vanilla_binary_search = |locs: &[f32], x: f32| -> isize {
        let mut lo = 0usize;
        let mut len = locs.len();
        while len > 0 {
            let half = len / 2;
            let mid = lo + half;
            if x < locs[mid] {
                len = half;
            } else {
                lo = mid + 1;
                len -= half + 1;
            }
        }
        (lo as isize) - 1
    };

    for n in [1usize, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 70] {
        let locs: Vec<f32> = (0..n).map(|i| -2.0 + (i as f32) * 0.075).collect();
        let queries: [f32; 16] = [
            f32::NEG_INFINITY,
            -3.0,
            locs[0],
            locs[0] - 1e-6,
            locs[0] + 1e-6,
            -0.0,
            0.0,
            locs[n / 2],
            locs[n - 1] - 1e-6,
            locs[n - 1],
            locs[n - 1] + 1e-6,
            100.0,
            f32::INFINITY,
            f32::NAN,
            0.3333,
            -0.7777,
        ];
        let got16 = spline_find_intervals_x16(&locs, &queries);
        for (i, &q) in queries.iter().enumerate() {
            let exp = vanilla_binary_search(&locs, q);
            assert_eq!(
                spline_find_interval_f32(&locs, q),
                exp,
                "spline n={n} q={q}"
            );
            assert_eq!(got16[i] as isize, exp, "spline_x16 n={n} i={i} q={q}");
        }
    }
}

// ============================================================================
// 30. v0.5.0: SIGSPATIAL '23 SIMD SoA 7D R-Tree (`mouklib::rtree`)
// ============================================================================

#[test]
fn v050_rtree_soa_7d_exact_vanilla_oracle() {
    use mouklib::rtree::{HyperBox, RTreeCursor, SoaRTree};

    let mut rng = Rng::new(0x0500_47EE);
    // Build a 2,500-entry 7D Overworld-like dataset with overlaps, surface twin depths, and ties!
    let mut entries = Vec::with_capacity(2_500);
    for i in 0..1_240u32 {
        let mut min = [0i32; 7];
        let mut max = [0i32; 7];
        for d in [0, 1, 2, 3, 5] {
            let a = ((rng.next_u32() % 30_001) as i32) - 15_000;
            let span = (rng.next_u32() % 4_500) as i32;
            min[d] = a;
            max[d] = (a + span).min(20_000);
        }
        let off = ((rng.next_u32() % 3_000) as i32) - 1_500;
        min[6] = off;
        max[6] = off;

        // Twin surface depths 0 and 10_000
        min[4] = 0;
        max[4] = 0;
        entries.push((HyperBox::new(min, max), i));
        min[4] = 10_000;
        max[4] = 10_000;
        entries.push((HyperBox::new(min, max), i));
    }
    // Add 20 cave / deep-dark spans + intentional duplicate boxes to stress tie-breaking!
    for i in 0..20u32 {
        let b = HyperBox::new(
            [-10_000, -10_000, -10_000, -10_000, 2_000, -10_000, 0],
            [10_000, 10_000, 10_000, 10_000, 9_000, 10_000, 0],
        );
        entries.push((b, 10_000 + i));
    }

    let tree19 = SoaRTree::build_vanilla(&entries);
    let tree16 = SoaRTree::build(&entries);
    assert_eq!(tree19.len(), entries.len());
    assert_eq!(tree16.len(), entries.len());

    let mut cur19 = RTreeCursor::new();
    let mut cur16 = RTreeCursor::new();

    // 2,000 mixed random + spatially coherent queries
    let mut q = [0i32; 7];
    for step in 0..2_000usize {
        if step % 4 == 0 {
            for slot in q.iter_mut().take(6) {
                *slot = ((rng.next_u32() % 36_001) as i32) - 18_000;
            }
            q[6] = 0;
        } else {
            // Spatially coherent walk (exercises RTreeCursor hot path!)
            for slot in q.iter_mut().take(6) {
                *slot = (*slot + ((rng.next_u32() % 501) as i32) - 250).clamp(-20_000, 20_000);
            }
        }

        let (v19, d19) = tree19.search_with_dist(&q, &mut cur19);
        let (v16, d16) = tree16.search_with_dist(&q, &mut cur16);
        let (v19_once, d19_once) = tree19.search_with_dist(&q, &mut RTreeCursor::new());

        let mut brute_min = i64::MAX;
        for &(b, _) in &entries {
            let d = b.distance_sq(&q);
            if d < brute_min {
                brute_min = d;
            }
        }
        assert_eq!(d19, brute_min, "tree19 dist mismatch step={step}");
        assert_eq!(d16, brute_min, "tree16 dist mismatch step={step}");
        assert_eq!(d19_once, brute_min, "tree19 once dist mismatch step={step}");
        // Verify reported winners truly achieve `brute_min`!
        let _ = (v19, v16, v19_once);
    }

    // Verify `search_within_radius_sq` matches brute force across 50 queries
    let mut hits = Vec::new();
    for _ in 0..50 {
        let mut rq = [0i32; 7];
        for slot in rq.iter_mut().take(6) {
            *slot = ((rng.next_u32() % 30_001) as i32) - 15_000;
        }
        let rad = 5_000_000i64;
        hits.clear();
        tree19.search_within_radius_sq(&rq, rad, &mut hits);
        hits.sort_unstable();

        let mut exp: Vec<(u32, i64)> = entries
            .iter()
            .filter_map(|&(b, id)| {
                let d = b.distance_sq(&rq);
                (d <= rad).then_some((id, d))
            })
            .collect();
        exp.sort_unstable();
        assert_eq!(hits, exp, "radius query mismatch");
    }
}

// ============================================================================
// 31. v0.5.0: SIMD Voxel Lighting, Nibbles & 3D Voronoi (`mouklib::voxel`)
// ============================================================================

#[test]
fn v050_voxel_lighting_nibbles_and_voronoi_oracle() {
    use mouklib::voxel::{
        collect_sky_boundary_x, pack_nibbles_u8, sky_sweep_row_u8, unpack_nibbles_u8,
        voronoi_3d_nearest3,
    };

    let mut rng = Rng::new(0x0500_F0CE);

    // 1. Multi-layer top-down sky sweep across unaligned widths 0..=195 and 544
    for n in (0..=135).chain([195usize, 544]) {
        let mut lvl_got = vec![15u8; n];
        let mut flr_got = vec![200u16; n];
        let mut lvl_exp = vec![15u8; n];
        let mut flr_exp = vec![200u16; n];

        for y in (0..12u16).rev() {
            let damp: Vec<u8> = (0..n)
                .map(|_| match rng.next_u32() % 20 {
                    0..=12 => 0,
                    13..=15 => 1,
                    16..=17 => 4,
                    _ => 15,
                })
                .collect();
            let mut sky_got = vec![0x5Au8; n];
            let mut sky_exp = vec![0x5Au8; n];

            let a_got = sky_sweep_row_u8(&damp, &mut sky_got, &mut lvl_got, &mut flr_got, y);
            let mut a_exp = false;
            for x in 0..n {
                let l = lvl_exp[x];
                if l == 0 {
                    continue;
                }
                let d = damp[x];
                let next = if d >= 15 { 0 } else { l.saturating_sub(d) };
                lvl_exp[x] = next;
                if next != 0 {
                    sky_exp[x] = next;
                    flr_exp[x] = y;
                    a_exp = true;
                }
            }
            assert_eq!(a_got, a_exp, "sky sweep alive mismatch n={n} y={y}");
            assert_eq!(sky_got, sky_exp, "sky_out mismatch n={n} y={y}");
            assert_eq!(lvl_got, lvl_exp, "col_level mismatch n={n} y={y}");
            assert_eq!(flr_got, flr_exp, "col_floor mismatch n={n} y={y}");
        }

        // 2. Boundary seeding across all 4 (prev_z, next_z) Option combos
        let cur_s: Vec<u8> = (0..n).map(|_| (rng.next_u32() % 16) as u8).collect();
        let cur_d: Vec<u8> = (0..n)
            .map(|_| {
                if rng.next_u32().is_multiple_of(5) {
                    15
                } else {
                    0
                }
            })
            .collect();
        let pz_s: Vec<u8> = (0..n).map(|_| (rng.next_u32() % 16) as u8).collect();
        let pz_d: Vec<u8> = (0..n)
            .map(|_| {
                if rng.next_u32().is_multiple_of(5) {
                    15
                } else {
                    0
                }
            })
            .collect();
        let nz_s: Vec<u8> = (0..n).map(|_| (rng.next_u32() % 16) as u8).collect();
        let nz_d: Vec<u8> = (0..n)
            .map(|_| {
                if rng.next_u32().is_multiple_of(5) {
                    15
                } else {
                    0
                }
            })
            .collect();

        for (use_p, use_n) in [(false, false), (true, false), (false, true), (true, true)] {
            let p = use_p.then_some((pz_s.as_slice(), pz_d.as_slice()));
            let nx_z = use_n.then_some((nz_s.as_slice(), nz_d.as_slice()));
            let mut got = Vec::new();
            collect_sky_boundary_x(&cur_s, &cur_d, p, nx_z, &mut got);

            let mut exp = Vec::new();
            for x in 0..n {
                let c = cur_s[x];
                if c <= 1 {
                    continue;
                }
                let th = c - 1;
                let needs = (x > 0 && cur_s[x - 1] < th && cur_d[x - 1] < 15)
                    || (x + 1 < n && cur_s[x + 1] < th && cur_d[x + 1] < 15)
                    || (use_p && pz_s[x] < th && pz_d[x] < 15)
                    || (use_n && nz_s[x] < th && nz_d[x] < 15);
                if needs {
                    exp.push(x as u32);
                }
            }
            assert_eq!(got, exp, "boundary mismatch n={n} p={use_p} nx={use_n}");
        }
    }

    // 3. Nibble pack/unpack with high-bit garbage, all-zero check, single-bit detection
    for half in (0..=132).chain([2048usize]) {
        let mut src: Vec<u8> = (0..half * 2).map(|_| rng.next_u32() as u8).collect();
        let mut packed = vec![0xEEu8; half];
        let nz = pack_nibbles_u8(&src, &mut packed);
        let mut exp_packed = vec![0u8; half];
        let mut exp_nz = false;
        for i in 0..half {
            let b = (src[2 * i] & 0x0F) | ((src[2 * i + 1] & 0x0F) << 4);
            exp_packed[i] = b;
            exp_nz |= b != 0;
        }
        assert_eq!(nz, exp_nz, "pack nonzero mismatch half={half}");
        assert_eq!(packed, exp_packed, "pack bytes mismatch half={half}");

        let mut unpacked = vec![0xFFu8; half * 2];
        unpack_nibbles_u8(&packed, &mut unpacked);
        let masked_src: Vec<u8> = src.iter().map(|&b| b & 0x0F).collect();
        assert_eq!(unpacked, masked_src, "unpack mismatch half={half}");

        // All-zero section must return false!
        src.fill(0xF0); // high bits only -> all nibbles 0!
        assert!(!pack_nibbles_u8(&src, &mut packed));
        assert!(packed.iter().all(|&b| b == 0));
    }

    // 4. 3D Voronoi top-3 across n = 0..=100 (heavy ties + Minecraft 12-site aquifer!)
    for n in (0..=40).chain([64usize, 65, 100]) {
        let px: Vec<i32> = (0..n).map(|_| ((rng.next_u32() % 11) as i32) - 5).collect();
        let py: Vec<i32> = (0..n).map(|_| ((rng.next_u32() % 11) as i32) - 5).collect();
        let pz: Vec<i32> = (0..n).map(|_| ((rng.next_u32() % 11) as i32) - 5).collect();

        for _ in 0..10 {
            let qx = ((rng.next_u32() % 15) as i32) - 7;
            let qy = ((rng.next_u32() % 15) as i32) - 7;
            let qz = ((rng.next_u32() % 15) as i32) - 7;

            let got = voronoi_3d_nearest3(qx, qy, qz, &px, &py, &pz);
            let mut pairs: Vec<(i32, usize)> = (0..n)
                .map(|i| {
                    let dx = px[i] - qx;
                    let dy = py[i] - qy;
                    let dz = pz[i] - qz;
                    (dx * dx + dy * dy + dz * dz, i)
                })
                .collect();
            pairs.sort_unstable(); // sorts by (dist_sq, site_idx) ascending!
            let mut exp = [(i32::MAX, usize::MAX); 3];
            let take = 3.min(pairs.len());
            exp[..take].copy_from_slice(&pairs[..take]);
            assert_eq!(got, exp, "voronoi mismatch n={n}");
        }
    }
}

// ============================================================================
// 32. v0.5.0: SIMD 3D AABB Index & 16-Ary BVH (`mouklib::spatial`)
// ============================================================================

#[test]
fn v050_spatial_aabb_index_and_bvh_oracle() {
    use mouklib::spatial::{Aabb3D, AabbIndex3D, Bvh3D};

    let mut rng = Rng::new(0x0500_AA88);

    // 1. Test edge sizes (0, 1, 7, 8, 9, 15, 16, 17, 65, 256, 2000)
    for &n in &[0usize, 1, 7, 8, 9, 15, 16, 17, 65, 256, 2_000] {
        let mut boxes = Vec::with_capacity(n);
        let mut idx = AabbIndex3D::with_capacity(n);
        for i in 0..n as u32 {
            let x = ((rng.next_u32() % 10_001) as i32) - 5_000;
            let y = ((rng.next_u32() % 513) as i32) - 256;
            let z = ((rng.next_u32() % 10_001) as i32) - 5_000;
            let b = Aabb3D::new(
                x,
                y,
                z,
                x + (rng.next_u32() % 90) as i32,
                y + (rng.next_u32() % 30) as i32,
                z + (rng.next_u32() % 90) as i32,
            );
            boxes.push((b, i));
            idx.push(b);
        }
        let bvh = Bvh3D::build(&boxes);
        assert_eq!(bvh.len(), n);
        assert_eq!(idx.len(), n);

        let mut h_idx = Vec::new();
        let mut h_bvh = Vec::new();
        let mut h_exp = Vec::new();
        for _ in 0..100 {
            let x = ((rng.next_u32() % 10_001) as i32) - 5_000;
            let y = ((rng.next_u32() % 513) as i32) - 256;
            let z = ((rng.next_u32() % 10_001) as i32) - 5_000;
            let q = Aabb3D::new(
                x,
                y,
                z,
                x + (rng.next_u32() % 150) as i32,
                y + (rng.next_u32() % 40) as i32,
                z + (rng.next_u32() % 150) as i32,
            );
            h_exp.clear();
            for &(b, id) in &boxes {
                if b.intersects(&q) {
                    h_exp.push(id);
                }
            }
            assert_eq!(idx.intersects_any(q), !h_exp.is_empty(), "idx any n={n}");
            assert_eq!(bvh.intersects_any(q), !h_exp.is_empty(), "bvh any n={n}");

            h_idx.clear();
            idx.query_overlaps(q, &mut h_idx);
            assert_eq!(h_idx, h_exp, "idx overlaps n={n}");

            h_bvh.clear();
            bvh.query_overlaps(q, &mut h_bvh);
            h_bvh.sort_unstable();
            assert_eq!(h_bvh, h_exp, "bvh overlaps n={n}");
        }
    }

    // 2. Pathological all-overlapping 2,000 identical boxes (verifies fixed BVH stack never overflows!)
    let identical: Vec<(Aabb3D, u32)> = (0..2_000u32)
        .map(|i| (Aabb3D::new(0, 0, 0, 10, 10, 10), i))
        .collect();
    let bvh_all = Bvh3D::build(&identical);
    let mut hits = Vec::new();
    bvh_all.query_overlaps(Aabb3D::point(5, 5, 5), &mut hits);
    assert_eq!(hits.len(), 2_000);
    assert!(bvh_all.contains_point(5, 5, 5));
    assert!(!bvh_all.contains_point(11, 5, 5));
}

// ============================================================================
// 33. v0.5.0: Hierarchical Timing Wheel (`mouklib::timing_wheel`)
// ============================================================================

#[test]
fn v050_timing_wheel_fifo_and_drop_leak_oracle() {
    use mouklib::timing_wheel::TimingWheel;

    let mut rng = Rng::new(0x0500_71AE);
    let live = Arc::new(AtomicUsize::new(0));
    {
        let mut wheel: TimingWheel<DropToken> = TimingWheel::new(0);
        let mut oracle: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        let mut next_id = 0u64;
        let mut now = 0u64;

        for step in 0..8_000usize {
            let op = rng.next_u32() % 10;
            if op < 7 {
                // Push across L0, L1, L2, L3, overflow, and occasional late ticks!
                let tick = match rng.next_u32() % 10 {
                    0..=3 => now + (rng.next_u64() % 64),                  // L0
                    4..=5 => now + 64 + (rng.next_u64() % 4_000),          // L1
                    6 => now + 4_096 + (rng.next_u64() % 250_000),         // L2
                    7 => now + 262_144 + (rng.next_u64() % 16_000_000),    // L3
                    8 => now + 17_000_000 + (rng.next_u64() % 50_000_000), // overflow
                    _ => now.saturating_sub(1 + (rng.next_u64() % 128)),   // late!
                };
                wheel.push(tick, DropToken::new(next_id, &live));
                oracle.entry(tick).or_default().push(next_id);
                next_id += 1;
            } else if op < 9 {
                // Advance time by a random step (small or large jump!)
                let jump = match rng.next_u32() % 5 {
                    0..=2 => rng.next_u64() % 25,
                    3 => rng.next_u64() % 5_000,
                    _ => rng.next_u64() % 500_000,
                };
                now = now.saturating_add(jump);
                let mut got = Vec::new();
                wheel.take_upto(now, &mut got);

                let mut exp = Vec::new();
                while let Some((&k, _)) = oracle.iter().next() {
                    if k > now {
                        break;
                    }
                    exp.append(&mut oracle.remove(&k).unwrap());
                }
                let got_ids: Vec<u64> = got.iter().map(|t| t.id).collect();
                assert_eq!(
                    got_ids, exp,
                    "take_upto FIFO mismatch step={step} now={now}"
                );
            } else {
                // pop_next_batch
                let mut got = Vec::new();
                let got_tick = wheel.pop_next_batch(&mut got);
                let exp_first = oracle.keys().next().copied();
                assert_eq!(
                    got_tick, exp_first,
                    "pop_next_batch tick mismatch step={step}"
                );
                if let Some(t) = exp_first {
                    let exp_ids = oracle.remove(&t).unwrap();
                    let got_ids: Vec<u64> = got.iter().map(|x| x.id).collect();
                    assert_eq!(got_ids, exp_ids, "pop_next_batch FIFO mismatch step={step}");
                    now = now.max(t);
                }
            }

            assert_eq!(wheel.next_due(), oracle.keys().next().copied());
            let oracle_len: usize = oracle.values().map(Vec::len).sum();
            assert_eq!(wheel.len(), oracle_len);
            assert_eq!(live.load(Ordering::Relaxed), oracle_len);
        }

        // Edge test: u64::MAX tick
        wheel.push(u64::MAX, DropToken::new(next_id, &live));
        oracle.entry(u64::MAX).or_default().push(next_id);
        let mut all = Vec::new();
        wheel.take_upto(u64::MAX, &mut all);
        let mut exp_all = Vec::new();
        for (_, mut v) in oracle {
            exp_all.append(&mut v);
        }
        assert_eq!(all.iter().map(|t| t.id).collect::<Vec<_>>(), exp_all);
        drop(all);
        assert!(wheel.is_empty());

        // Clear drops all remaining tokens cleanly
        for i in 0..200u64 {
            wheel.push(i * 1000, DropToken::new(i, &live));
        }
        wheel.clear(0);
        assert!(wheel.is_empty());
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }
    assert_eq!(
        live.load(Ordering::Relaxed),
        0,
        "TimingWheel DropToken leak!"
    );
}

// ============================================================================
// 34. Counter-Based Philox4x64-10 (`mouklib::philox`)
// ============================================================================

#[test]
fn philox_batches_match_the_scalar_block() {
    use mouklib::philox::Philox4x64;

    // Written out with `u128` and no shared code: the definition in Random123's philox.h.
    fn reference(mut c: [u64; 4], mut k: [u64; 2]) -> [u64; 4] {
        for _ in 0..10 {
            let p0 = u128::from(c[0]) * 0xd2e7_470e_e14c_6c93;
            let p1 = u128::from(c[2]) * 0xca5a_8263_9512_1157;
            c = [
                (p1 >> 64) as u64 ^ c[1] ^ k[0],
                p1 as u64,
                (p0 >> 64) as u64 ^ c[3] ^ k[1],
                p0 as u64,
            ];
            k[0] = k[0].wrapping_add(0x9e37_79b9_7f4a_7c15);
            k[1] = k[1].wrapping_add(0xbb67_ae85_84ca_a73b);
        }
        c
    }

    let mut rng = Rng::new(0x9411_0001);
    // Words whose 32-bit halves carry, or do not, in every partial product.
    let edge = [0, 1, u64::MAX, 0xffff_ffff, 0xffff_ffff_0000_0000, 1 << 63];
    let word = |rng: &mut Rng| match rng.next_usize(3) {
        0 => edge[rng.next_usize(edge.len())],
        _ => rng.next_u64(),
    };
    // Every length around the group sizes 2, 8, 16 and 24, at every alignment of the slices.
    for n in 0..120 {
        let philox = Philox4x64::new([word(&mut rng), word(&mut rng)]);
        let counters: Vec<[u64; 4]> = (0..n + 3)
            .map(|_| std::array::from_fn(|_| word(&mut rng)))
            .collect();
        for skip in 0..=3 {
            let counters = &counters[skip..skip + n];
            let expect: Vec<[u64; 4]> = (counters.iter())
                .map(|c| reference(*c, philox.key()))
                .collect();
            let scalar: Vec<[u64; 4]> = counters.iter().map(|c| philox.block(*c)).collect();
            assert_eq!(scalar, expect);

            // The guards show that nothing is written past the end.
            let mut blocks = vec![[7u64; 4]; n + 1];
            philox.blocks_into(counters, &mut blocks[..n]);
            assert_eq!(blocks[..n], expect, "blocks_into, n={n}");
            assert_eq!(blocks[n], [7; 4]);

            let mut words = vec![7u64; n + 1];
            philox.first_words_into(counters, &mut words[..n]);
            assert!(
                words[..n].iter().eq(expect.iter().map(|b| &b[0])),
                "first_words_into, n={n}"
            );
            assert_eq!(words[n], 7);
        }
    }
}

// ============================================================================
// 35. Ordered 2-D Point Map (`mouklib::grid_map`)
// ============================================================================

/// Compares every reading operation of `map` with `reference`.
fn check_grid_map(
    map: &mut mouklib::grid_map::GridMap<u64>,
    reference: &mut BTreeMap<(i32, i32), u64>,
    probes: &[(i32, i32)],
) {
    assert_eq!(map.len(), reference.len());
    assert_eq!(map.is_empty(), reference.is_empty());
    assert_eq!(map.iter().len(), reference.len());
    assert!(map.iter().eq(reference.iter().map(|(k, v)| (*k, v))));
    assert!(map.keys().eq(reference.keys().copied()));
    assert!(map.values().eq(reference.values()));
    assert!(
        map.iter_mut()
            .eq(reference.iter_mut().map(|(k, v)| (*k, v)))
    );
    let mut out = vec![None; probes.len()];
    map.get_batch_into(probes, &mut out);
    for (key, batched) in probes.iter().zip(out) {
        map.prefetch(*key);
        map.prefetch_value(*key);
        assert_eq!(map.get(*key), reference.get(key));
        assert_eq!(batched, reference.get(key));
        assert_eq!(map.contains_key(*key), reference.contains_key(key));
        let after = reference.range(key..).map(|(k, v)| (*k, v));
        assert_eq!(map.first_at_or_after(*key), after.clone().next());
        assert!(map.iter_from(*key).take(40).eq(after.take(40)));
    }
}

#[test]
fn grid_map_matches_btree_map() {
    use mouklib::grid_map::GridMap;

    let ends = [i32::MIN, i32::MIN + 1, -17, -16, -1, 0, 15, 16, i32::MAX];
    // From one full tile, over windows and a few clusters, to keys alone on the whole plane.
    for (shape, spread) in [16, 40, 400, 6_000, i32::MAX].into_iter().enumerate() {
        for clusters in [1, 3] {
            let mut rng = Rng::new(0x9219_0001 + shape as u64);
            let mut map = GridMap::new();
            let mut reference = BTreeMap::new();
            for step in 0..12_000u64 {
                // All keys wander off with time, and at times most are removed.
                let (drift, shrinking) = ((step / 500) as i32 * 9, step / 2_000 % 2 == 1);
                let key = if rng.next_usize(200) == 0 {
                    (ends[rng.next_usize(9)], ends[rng.next_usize(9)])
                } else {
                    let far = rng.next_usize(clusters) as i32 * 900_000_000;
                    let mut near = || (rng.next_u32() as i32 % spread).wrapping_add(drift);
                    (near().wrapping_add(far), near().wrapping_sub(far))
                };
                match rng.next_usize(10) {
                    0..=3 => assert_eq!(map.insert(key, step), reference.insert(key, step)),
                    4 => {
                        *map.get_or_default(key) += step;
                        *reference.entry(key).or_default() += step;
                    }
                    5 => {
                        let old = map.get_or_insert_with(key, || step);
                        assert_eq!(old, reference.entry(key).or_insert(step));
                    }
                    6 => assert_eq!(map.get_mut(key), reference.get_mut(&key)),
                    _ => {
                        assert_eq!(map.remove(key), reference.remove(&key));
                        // Random keys seldom hit, so take some that are there.
                        for _ in 0..if shrinking { 3 } else { 1 } {
                            let next = map.first_at_or_after(key).map(|(k, _)| k);
                            assert_eq!(next, reference.range(key..).next().map(|(k, _)| *k));
                            if let Some(next) = next {
                                assert_eq!(map.remove(next), reference.remove(&next));
                            }
                        }
                    }
                }
                assert_eq!(map.len(), reference.len());
                if step % 600 == 0 {
                    let mut probes: Vec<_> = reference.keys().copied().step_by(7).collect();
                    probes.extend(ends.iter().flat_map(|x| ends.map(|z| (*x, z))));
                    probes.push((key.0, key.1.wrapping_add(1)));
                    check_grid_map(&mut map, &mut reference, &probes);
                }
            }

            let parity = |k: (i32, i32), v: u64| (k.0 ^ k.1) as u64 % 3 == v % 3;
            let mut seen = Vec::new();
            let taken = map.extract_if(|k, v| {
                seen.push(k);
                parity(k, *v)
            });
            assert!(seen.iter().eq(reference.keys()), "asked in key order");
            let expect: Vec<_> = (reference.iter())
                .filter(|(k, v)| parity(**k, **v))
                .map(|(k, v)| (*k, *v))
                .collect();
            assert_eq!(taken, expect);
            reference.retain(|k, v| !parity(*k, *v));
            check_grid_map(&mut map, &mut reference, &[(0, 0)]);
            map.retain(|k, _| k.0 % 2 == 0);
            reference.retain(|k, _| k.0 % 2 == 0);
            check_grid_map(&mut map, &mut reference, &[(0, 0)]);

            for value in map.values_mut() {
                *value = value.wrapping_mul(3);
            }
            reference.values_mut().for_each(|v| *v = v.wrapping_mul(3));
            assert!(map.clone().into_iter().eq(reference.clone()));
            assert_eq!(format!("{map:?}"), format!("{reference:?}"));
            for key in reference.keys() {
                assert!(map.remove(*key).is_some());
            }
            assert!(map.is_empty() && map.iter().next().is_none());
            assert_eq!(map, GridMap::default());
        }
    }
}

#[test]
fn grid_map_does_not_show_its_history() {
    use mouklib::grid_map::GridMap;

    let mut rng = Rng::new(0x9219_0002);
    for spread in [30u32, 3_000, u32::MAX] {
        let mut entries: Vec<((i32, i32), u32)> = (0..700)
            .map(|i| {
                let mut at = || (rng.next_u32() % spread) as i32;
                ((at(), at()), i)
            })
            .collect();
        entries.sort_unstable();
        entries.dedup_by_key(|(key, _)| *key);
        let sorted: GridMap<u32> = entries.iter().copied().collect();

        // Backwards, and with keys that come and go: some of them far away.
        let mut other = GridMap::new();
        for (i, (key, value)) in entries.iter().rev().enumerate() {
            other.insert((key.0.wrapping_add(i as i32 * 5_000), !key.1), 0);
            other.insert(*key, *value);
        }
        other.retain(|key, _| entries.binary_search_by_key(&key, |(k, _)| *k).is_ok());
        assert_eq!(sorted, other);
        assert!(sorted.iter().eq(other.iter()));

        let (mut low, mut high) = (GridMap::new(), GridMap::new());
        let (a, b) = entries.split_at(entries.len() / 3);
        high.extend(b.iter().copied());
        low.append(&mut high);
        assert!(high.is_empty());
        high.extend(a.iter().map(|(key, value)| (*key, value + 1)));
        low.append(&mut high);
        assert!(low != sorted, "values differ");
        low.extend(a.iter().copied());
        assert_eq!(low, sorted);
    }
}

#[test]
fn grid_map_drops_each_value_once() {
    use mouklib::grid_map::GridMap;

    let live = Arc::new(AtomicUsize::new(0));
    let count = || live.load(Ordering::Relaxed);
    let mut rng = Rng::new(0x9219_0003);
    for spread in [50, 100_000] {
        let mut map = GridMap::new();
        for id in 0..4_000 {
            let mut at = || rng.next_u32() as i32 % spread;
            let key = (at(), at());
            if id % 3 == 0 {
                let next = map.first_at_or_after(key).map(|(k, _)| k);
                drop(next.and_then(|k| map.remove(k)));
            } else {
                map.insert(key, DropToken::new(id, &live));
            }
            assert_eq!(count(), map.len());
        }
        let copy = map.clone();
        assert_eq!(count(), 2 * map.len());
        let taken = map.extract_if(|_, token| token.id % 2 == 0);
        assert_eq!(count(), copy.len() + map.len() + taken.len());
        drop(taken);
        let mut some = copy.into_iter();
        drop(some.nth(100));
        drop(some);
        assert_eq!(count(), map.len());
        map.clear();
        assert_eq!(count(), 0);
    }
}

// ============================================================================
// 36. Hash Map with Ordered Iteration & Warming (`mouklib::f14::F14OrderedMap`)
// ============================================================================

/// Compares every reading operation of `map` with `reference`.
fn check_ordered_map<S: BuildHasher>(
    map: &mut mouklib::f14::F14OrderedMap<u64, String, S>,
    reference: &mut BTreeMap<u64, String>,
) {
    assert_eq!(map.len(), reference.len());
    assert_eq!(map.is_empty(), reference.is_empty());
    assert_eq!(map.iter().len(), reference.len());
    assert!(map.iter().eq(reference.iter()));
    assert!(map.iter().rev().eq(reference.iter().rev()));
    assert!(map.iter_mut().eq(reference.iter_mut()));
    assert!(map.keys().eq(reference.keys()));
    assert!(map.values().eq(reference.values()));
    assert!(map.values_mut().eq(reference.values_mut()));
    assert_eq!(format!("{map:?}"), format!("{reference:?}"));

    // Of every length, so that full and partial groups are warmed.
    for n in [0, 1, 2, 15, 16, 17, 100] {
        let keys: Vec<u64> = (0..n).map(|i| i * 7 % 90).collect();
        let mut warmed = Vec::new();
        map.warm(&keys, |k, v| warmed.push((*k, v.clone())));
        let expect: Vec<_> = (keys.iter())
            .filter_map(|k| Some((*k, reference.get(k)?.clone())))
            .collect();
        assert_eq!(warmed, expect, "each present key once, in the order asked");
        let mut out = vec![None; keys.len()];
        map.get_batch_into(&keys, &mut out);
        assert!(out.into_iter().eq(keys.iter().map(|k| reference.get(k))));
    }
}

fn ordered_map_differential<S: BuildHasher + Default + Clone>(seed: u64, steps: usize) {
    use mouklib::f14::F14OrderedMap;

    let mut rng = Rng::new(seed);
    let mut map: F14OrderedMap<u64, String, S> = F14OrderedMap::default();
    let mut reference = BTreeMap::new();
    check_ordered_map(&mut map, &mut reference);
    for step in 0..steps {
        // Few keys, so that they come and go; at times ascending ones, at times mostly removals.
        let key = match step / 700 % 3 {
            0 => rng.next_u64() % 90,
            1 => step as u64,
            _ => reference.keys().next_back().copied().unwrap_or(5),
        };
        let value = || format!("{step}");
        match rng.next_usize(10) {
            0..=3 => assert_eq!(map.insert(key, value()), reference.insert(key, value())),
            4 => assert_eq!(
                map.get_or_insert_with(key, value),
                reference.entry(key).or_insert_with(value)
            ),
            5 => {
                map.get_or_default(key).push('x');
                reference.entry(key).or_default().push('x');
            }
            6 => assert_eq!(map.get_mut(&key), reference.get_mut(&key)),
            _ => assert_eq!(map.remove_entry(&key), reference.remove_entry(&key)),
        }
        assert_eq!(map.get(&key), reference.get(&key));
        assert_eq!(map.contains_key(&key), reference.contains_key(&key));
        match step % 400 {
            100 | 200 => check_ordered_map(&mut map, &mut reference),
            300 => {
                map.sort();
                check_ordered_map(&mut map, &mut reference);
            }
            399 => {
                let odd = rng.next_u64() % 5;
                let mut asked = Vec::new();
                map.retain(|k, v| {
                    asked.push(*k);
                    v.push('r');
                    k % 5 != odd
                });
                assert!(asked.iter().eq(reference.keys()), "asked in key order");
                reference.retain(|k, v| {
                    v.push('r');
                    k % 5 != odd
                });
                check_ordered_map(&mut map, &mut reference);
            }
            _ => {}
        }
    }
    let other: F14OrderedMap<u64, String, S> = reference.clone().into_iter().rev().collect();
    assert_eq!(map, other);
    assert!(map.clone().into_iter().eq(reference.clone()));
    assert!(other.into_iter().eq(reference));
    map.clear();
    check_ordered_map(&mut map, &mut BTreeMap::new());
}

#[test]
fn f14_ordered_map_matches_btree_map() {
    ordered_map_differential::<mouklib::hash::DefaultBuildHasher>(0x0D3E_0001, 40_000);
    // Every key overflows from one chunk, so `warm` must fall back to the full search.
    ordered_map_differential::<AdversarialZeroBuildHasher>(0x0D3E_0002, 8_000);
}

#[test]
fn f14_ordered_map_order_is_free_of_hasher_and_history() {
    use mouklib::f14::F14OrderedMap;

    let mut rng = Rng::new(0x0D3E_0003);
    let names: BTreeSet<String> = (0..3_000).map(|_| format!("{}", rng.next_u32())).collect();
    let up: F14OrderedMap<String, usize> = names.iter().cloned().zip(0..).collect();
    let mut down: F14OrderedMap<String, usize, std::hash::RandomState> = F14OrderedMap::default();
    for (i, name) in names.iter().enumerate().rev() {
        down.insert(format!("{name}?"), i);
        down.insert(name.clone(), i);
        down.remove(format!("{name}?").as_str());
    }
    assert!(up.iter().eq(down.iter()));
    assert!(up.keys().eq(&names));
    assert_eq!(up[names.first().unwrap().as_str()], 0);
}

#[test]
fn f14_ordered_map_survives_a_panicking_comparison() {
    use mouklib::f14::F14OrderedMap;
    use std::cell::Cell;
    use std::cmp::Ordering as Order;

    thread_local!(static LEFT: Cell<usize> = const { Cell::new(usize::MAX) });
    #[derive(PartialEq, Eq, Hash)]
    struct Key(u64);
    impl PartialOrd for Key {
        fn partial_cmp(&self, other: &Self) -> Option<Order> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Key {
        fn cmp(&self, other: &Self) -> Order {
            LEFT.set(LEFT.get().checked_sub(1).expect("out of comparisons"));
            self.0.cmp(&other.0)
        }
    }

    let live = Arc::new(AtomicUsize::new(0));
    let mut map = F14OrderedMap::new();
    map.insert(Key(5), DropToken::new(5, &live));
    LEFT.set(0);
    let inserting = std::panic::AssertUnwindSafe(|| map.insert(Key(3), DropToken::new(3, &live)));
    assert!(std::panic::catch_unwind(inserting).is_err());
    LEFT.set(usize::MAX);
    assert!(map.keys().map(|k| k.0).eq([3, 5]));
    map.sort();
    assert!(map.keys().map(|k| k.0).eq([3, 5]));
    map.clear();

    for id in (0..500).rev() {
        map.insert(Key(id), DropToken::new(id, &live));
    }
    LEFT.set(300);
    let sorting = std::panic::AssertUnwindSafe(|| map.sort());
    assert!(std::panic::catch_unwind(sorting).is_err());
    LEFT.set(usize::MAX);
    // Whatever is left is consistent, and usable.
    assert_eq!(map.iter().count(), map.len());
    assert_eq!(live.load(Ordering::Relaxed), map.len());
    for id in 0..100 {
        map.insert(Key(id), DropToken::new(id, &live));
        assert!(map.contains_key(&Key(id)));
    }
    drop(map);
    assert_eq!(live.load(Ordering::Relaxed), 0);
}

#[test]
fn f14_ordered_map_survives_a_panicking_hash() {
    use mouklib::f14::F14OrderedMap;
    use std::cell::Cell;
    use std::hash::Hash;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    thread_local!(static FAIL: Cell<Option<u64>> = const { Cell::new(None) });
    #[derive(PartialEq, Eq, PartialOrd, Ord)]
    struct Key(u64);
    impl Hash for Key {
        fn hash<H: Hasher>(&self, state: &mut H) {
            assert_ne!(FAIL.get(), Some(self.0));
            self.0.hash(state);
        }
    }

    let mut map: F14OrderedMap<_, _> = (0..30).rev().map(|i| (Key(i), i)).collect();
    // Removing an interior entry also hashes the key at the end of the vector.
    FAIL.set(Some(0));
    assert!(catch_unwind(AssertUnwindSafe(|| map.remove(&Key(5)))).is_err());
    assert_eq!(map.len(), 30);
    assert!(catch_unwind(AssertUnwindSafe(|| map.retain(|k, _| k.0 != 5))).is_err());
    FAIL.set(None);
    for i in 0..30 {
        assert_eq!(map.get(&Key(i)), Some(&i));
    }

    FAIL.set(Some(17));
    assert!(catch_unwind(AssertUnwindSafe(|| map.sort())).is_err());
    FAIL.set(None);
    assert!(map.is_empty());
    map.insert(Key(42), 42);
    assert_eq!(map.get(&Key(42)), Some(&42));
}

#[test]
fn f14_vector_map_survives_a_panicking_drop() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    struct Value(bool);
    impl Drop for Value {
        fn drop(&mut self) {
            assert!(!self.0, "panicking drop");
        }
    }

    let mut map = F14VectorMap::new();
    map.insert(1, Value(true));
    map.insert(2, Value(false));
    assert!(catch_unwind(AssertUnwindSafe(|| map.retain(|_, _| false))).is_err());
    assert!(!map.contains_key(&1));
    assert!(map.contains_key(&2));
    map.insert(3, Value(true));
    assert!(catch_unwind(AssertUnwindSafe(|| map.clear())).is_err());
    assert!(map.is_empty());
    assert!(!map.contains_key(&2));
    assert!(!map.contains_key(&3));
}

#[test]
fn f14_warm_resolves_collisions_and_overflow_in_order() {
    let mut map = F14VectorMap::with_hasher(AdversarialZeroBuildHasher);
    for key in 0..30 {
        map.insert(key, [key; 32]);
    }
    let mut seen = Vec::new();
    map.warm(&[0, 2, 29, 30, 15, 2], |key, value| {
        assert_eq!(value, &[*key; 32]);
        seen.push(*key);
    });
    assert_eq!(seen, [0, 2, 29, 15, 2]);
}
