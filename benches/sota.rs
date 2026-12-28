//! Head-to-head `divan` benchmark suite pitting `mouklib` directly against the reigning
//! State-of-the-Art (SOTA) crates in the Rust ecosystem:
//!
//! - Hash maps: `hashbrown` (SwissTable), `indexmap`, `std::HashMap`
//! - Concurrent maps: `scc::HashIndex`, `scc::HashMap`
//! - Ordered maps / B-trees / ART: `bbtree` (unsync + batch `get_many`), `blart`, `std::BTreeMap`
//! - Integer sets: `roaring`, `bbtree::unsync::BBTreeSet`, `std::BTreeSet`
//! - Eviction caches: `quick_cache`, `lru`
//! - Probabilistic filters: `fastbloom`, `xorf`
//! - Streaming quantiles: `tdigest`
//! - Radix sorting & SIMD ops: `radsort`, `slice::sort_unstable`, scalar baselines
//! - Hashers: `foldhash`, `rapidhash`, `xxhash-rust` (XXH3)

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::num::NonZeroUsize;
use std::sync::LazyLock;

use divan::counter::ItemsCount;
use divan::{Bencher, black_box};

use mouklib::alias_table::AliasTable;
use mouklib::art::ArtMap;
use mouklib::bit_trie::BitTrie64;
use mouklib::cache::SieveCache;
use mouklib::concurrent::ConcurrentF14U64Map;
use mouklib::count_min::CountMinCu;
use mouklib::elastic::ElasticHashMap;
use mouklib::elias_fano::EliasFano;
use mouklib::exp_histogram::ExponentialHistogram;
use mouklib::f14::{F14ValueMap, F14VectorMap};
use mouklib::filter::{BinaryFuse8, BlockedSimdBloom};
use mouklib::hash::{DefaultBuildHasher, FastBuildHasher, hash_one};
use mouklib::heavy_hitters::WeightedHeavyHitters;
use mouklib::kll::KllSketch;
use mouklib::merge::{PrefixLoserTree, common_prefix_len, merge_slices_into};
use mouklib::ops;
use mouklib::pgm::PgmIndex;
use mouklib::stree::STreeU32;
use mouklib::tdigest::TDigest;
use mouklib::uddsketch::UddSketch;
use mouklib::ultraloglog::UltraLogLog;

fn main() {
    let caps = mouklib::hardware_caps();
    eprintln!(
        "mouklib SOTA divan suite | HW: AVX-512F={} AVX2={} SSE2={} BMI2={} POPCNT={}",
        caps.avx512f, caps.avx2, caps.sse2, caps.bmi2, caps.popcnt
    );
    divan::main();
}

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
}

// ============================================================================
// 1. Hash Map DRAM-Bound Lookups (1M keys, 100k queries, 50% hit rate)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod hashmap_lookup_1m {
    use super::*;

    const N: usize = 1_000_000;
    const Q: usize = 100_000;

    struct Fixtures {
        queries: Vec<u64>,
        f14_val: F14ValueMap<u64, u64>,
        f14_vec: F14VectorMap<u64, u64>,
        elastic: ElasticHashMap<u64, u64>,
        hb: hashbrown::HashMap<u64, u64, DefaultBuildHasher>,
        idx: indexmap::IndexMap<u64, u64, DefaultBuildHasher>,
        std_map: HashMap<u64, u64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(1001);
        let keys: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
        let queries: Vec<u64> = (0..Q)
            .map(|i| {
                if i % 2 == 0 {
                    keys[rng.next_u64() as usize % N]
                } else {
                    rng.next_u64()
                }
            })
            .collect();

        let mut f14_val = F14ValueMap::with_capacity(N);
        let mut f14_vec = F14VectorMap::with_capacity(N);
        let mut elastic = ElasticHashMap::with_capacity_and_load(N, 0.95);
        let mut hb = hashbrown::HashMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        let mut idx =
            indexmap::IndexMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        let mut std_map = HashMap::with_capacity(N);

        for (i, &k) in keys.iter().enumerate() {
            let v = i as u64;
            f14_val.insert(k, v);
            f14_vec.insert(k, v);
            elastic.insert(k, v);
            hb.insert(k, v);
            idx.insert(k, v);
            std_map.insert(k, v);
        }
        Fixtures {
            queries,
            f14_val,
            f14_vec,
            elastic,
            hb,
            idx,
            std_map,
        }
    });

    #[divan::bench]
    fn mouklib_f14_value_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.f14_val.get_batch_into(&f.queries, &mut out);
            let mut s = 0u64;
            for &v in &out {
                if let Some(&x) = v {
                    s = s.wrapping_add(x);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_f14_value_scalar(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.f14_val.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_f14_vector_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.f14_vec.get_batch_into(&f.queries, &mut out);
            let mut s = 0u64;
            for &v in &out {
                if let Some(&x) = v {
                    s = s.wrapping_add(x);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_elastic_95pct_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.elastic.get_batch_into(&f.queries, &mut out);
            let mut s = 0u64;
            for &v in &out {
                if let Some(&x) = v {
                    s = s.wrapping_add(x);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_hashbrown_swisstable(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.hb.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_indexmap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.idx.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn std_hashmap_siphash(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.std_map.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 1b. True DRAM-Bound Lookups (8M keys -> ~200 MiB, > 3x L3 Cache!)
// ============================================================================

#[divan::bench_group(sample_count = 10)]
mod hashmap_lookup_dram_8m {
    use super::*;

    const N: usize = 8_000_000;
    const Q: usize = 100_000;

    struct Fixtures {
        queries: Vec<u64>,
        f14_val: F14ValueMap<u64, u64>,
        hb: hashbrown::HashMap<u64, u64, DefaultBuildHasher>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(18_008);
        let keys: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
        let queries: Vec<u64> = (0..Q)
            .map(|i| {
                if i % 2 == 0 {
                    keys[rng.next_u64() as usize % N]
                } else {
                    rng.next_u64()
                }
            })
            .collect();
        let mut f14_val = F14ValueMap::with_capacity(N);
        let mut hb = hashbrown::HashMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        for (i, &k) in keys.iter().enumerate() {
            f14_val.insert(k, i as u64);
            hb.insert(k, i as u64);
        }
        Fixtures {
            queries,
            f14_val,
            hb,
        }
    });

    #[divan::bench]
    fn mouklib_f14_value_amac16(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.f14_val.get_batch_into(&f.queries, &mut out);
            let mut s = 0u64;
            for &v in &out {
                if let Some(&x) = v {
                    s = s.wrapping_add(x);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_f14_value_scalar(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.f14_val.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_hashbrown_swisstable(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.hb.get(&q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 2. Hash Map Delete/Insert Churn (Zero-Tombstone F14 vs SwissTable / IndexMap)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod hashmap_churn {
    use super::*;

    const CAP: usize = 60_000;
    const OPS: usize = 300_000;

    static STREAM: LazyLock<Vec<u64>> = LazyLock::new(|| {
        let mut rng = Rng::new(2002);
        (0..OPS).map(|_| rng.next_u64()).collect()
    });

    #[divan::bench]
    fn mouklib_f14_value_zero_tombstone(bencher: Bencher) {
        let s = &*STREAM;
        bencher.counter(ItemsCount::new(OPS - CAP)).bench_local(|| {
            let mut m = F14ValueMap::with_capacity(CAP);
            for (i, &k) in s[..CAP].iter().enumerate() {
                m.insert(k, i as u64);
            }
            for i in CAP..OPS {
                m.remove(&s[i - CAP]);
                m.insert(s[i], i as u64);
            }
            black_box(m.len())
        });
    }

    #[divan::bench]
    fn sota_hashbrown_swisstable(bencher: Bencher) {
        let s = &*STREAM;
        bencher.counter(ItemsCount::new(OPS - CAP)).bench_local(|| {
            let mut m =
                hashbrown::HashMap::with_capacity_and_hasher(CAP, DefaultBuildHasher::default());
            for (i, &k) in s[..CAP].iter().enumerate() {
                m.insert(k, i as u64);
            }
            for i in CAP..OPS {
                m.remove(&s[i - CAP]);
                m.insert(s[i], i as u64);
            }
            black_box(m.len())
        });
    }

    #[divan::bench]
    fn sota_indexmap_swap_remove(bencher: Bencher) {
        let s = &*STREAM;
        bencher.counter(ItemsCount::new(OPS - CAP)).bench_local(|| {
            let mut m =
                indexmap::IndexMap::with_capacity_and_hasher(CAP, DefaultBuildHasher::default());
            for (i, &k) in s[..CAP].iter().enumerate() {
                m.insert(k, i as u64);
            }
            for i in CAP..OPS {
                m.swap_remove(&s[i - CAP]);
                m.insert(s[i], i as u64);
            }
            black_box(m.len())
        });
    }
}

// ============================================================================
// 3. Large-Value Dense Iteration (100k x 128-byte values)
// ============================================================================

#[divan::bench_group(sample_count = 20)]
mod hashmap_iter_128b {
    use super::*;

    const N: usize = 100_000;

    struct Fixtures {
        f14_vec: F14VectorMap<u64, [u64; 16]>,
        idx: indexmap::IndexMap<u64, [u64; 16], DefaultBuildHasher>,
        hb: hashbrown::HashMap<u64, [u64; 16], DefaultBuildHasher>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut f14_vec = F14VectorMap::with_capacity(N);
        let mut idx =
            indexmap::IndexMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        let mut hb = hashbrown::HashMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        for i in 0..N as u64 {
            f14_vec.insert(i, [i; 16]);
            idx.insert(i, [i; 16]);
            hb.insert(i, [i; 16]);
        }
        Fixtures { f14_vec, idx, hb }
    });

    #[divan::bench]
    fn mouklib_f14_vector_as_slice(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (_, v) in f.f14_vec.as_slice() {
                s = s.wrapping_add(v[0]);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_indexmap_iter(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (_, v) in &f.idx {
                s = s.wrapping_add(v[0]);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_hashbrown_iter(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (_, v) in &f.hb {
                s = s.wrapping_add(v[0]);
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 4. Concurrent Hash Map Scaling (mouklib ConcurrentF14 vs scc::HashIndex & scc::HashMap)
// ============================================================================

#[divan::bench_group(sample_count = 15, threads = [1, 4, 8])]
mod concurrent_map_reads {
    use super::*;

    const N: usize = 200_000;
    const Q: usize = 50_000;

    struct Fixtures {
        queries: Vec<u64>,
        f14: ConcurrentF14U64Map,
        scc_index: scc::HashIndex<u64, u64, DefaultBuildHasher>,
        scc_map: scc::HashMap<u64, u64, DefaultBuildHasher>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(4004);
        let keys: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
        let queries: Vec<u64> = (0..Q)
            .map(|i| {
                if i % 2 == 0 {
                    keys[rng.next_u64() as usize % N]
                } else {
                    rng.next_u64()
                }
            })
            .collect();

        let f14 = ConcurrentF14U64Map::with_capacity(N);
        let scc_index = scc::HashIndex::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        let scc_map = scc::HashMap::with_capacity_and_hasher(N, DefaultBuildHasher::default());
        for (i, &k) in keys.iter().enumerate() {
            f14.insert(k, i as u64);
            let _ = scc_index.insert_sync(k, i as u64);
            let _ = scc_map.insert_sync(k, i as u64);
        }
        Fixtures {
            queries,
            f14,
            scc_index,
            scc_map,
        }
    });

    #[divan::bench]
    fn mouklib_concurrent_f14_seqlock(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(v) = f.f14.get(q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_scc_hashindex_ebr(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(v) = f.scc_index.peek_with(&q, |_, &v| v) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_scc_hashmap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(v) = f.scc_map.read_sync(&q, |_, &v| v) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 5. Ordered Search: STree, PGM-Index, EliasFano vs bbtree & std::BTreeMap
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod ordered_lookup_1m {
    use super::*;

    const N: usize = 1_000_000;
    const Q: usize = 100_000;

    struct Fixtures {
        sorted_u32: Vec<u32>,
        sorted_u64: Vec<u64>,
        queries_u32: Vec<u32>,
        queries_u64: Vec<u64>,
        stree: STreeU32,
        pgm: PgmIndex,
        ef: EliasFano,
        bb: bbtree::unsync::BBTreeMap<u32, u32>,
        std_bt: BTreeMap<u32, u32>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(5005);
        // Realistic monotonically increasing timestamp/ID keys (gap 1..64)
        let mut sorted_u32 = Vec::with_capacity(N);
        let mut sorted_u64 = Vec::with_capacity(N);
        let mut cur = 100u32;
        for _ in 0..N {
            cur = cur.wrapping_add(1 + (rng.next_u32() % 63));
            sorted_u32.push(cur);
            sorted_u64.push(cur as u64);
        }
        let max_v = *sorted_u32.last().unwrap();
        let queries_u32: Vec<u32> = (0..Q).map(|_| rng.next_u32() % max_v).collect();
        let queries_u64: Vec<u64> = queries_u32.iter().map(|&x| x as u64).collect();

        let stree = STreeU32::from_sorted(&sorted_u32);
        let pgm = PgmIndex::build(&sorted_u64, 32);
        let ef = EliasFano::from_sorted(&sorted_u64);
        let mut bb = bbtree::unsync::BBTreeMap::new();
        let mut std_bt = BTreeMap::new();
        for (i, &k) in sorted_u32.iter().enumerate() {
            bb.insert(k, i as u32);
            std_bt.insert(k, i as u32);
        }

        eprintln!(
            "  [ordered_lookup_1m] PGM index = {} B ({} segs) | EliasFano = {:.2} MiB ({:.2} bpe)",
            pgm.index_bytes(),
            pgm.total_segments(),
            ef.memory_bytes() as f64 / 1_048_576.0,
            ef.bits_per_element()
        );

        Fixtures {
            sorted_u32,
            sorted_u64,
            queries_u32,
            queries_u64,
            stree,
            pgm,
            ef,
            bb,
            std_bt,
        }
    });

    #[divan::bench]
    fn mouklib_stree_avx512_batch(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![0usize; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.stree.lower_bound_batch_into(&f.queries_u32, &mut out);
            black_box(out.iter().fold(0usize, |a, &b| a.wrapping_add(b)))
        });
    }

    #[divan::bench]
    fn mouklib_stree_avx512_single(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0usize;
            for &q in &f.queries_u32 {
                s = s.wrapping_add(f.stree.lower_bound(q));
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_pgm_index_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![0usize; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.pgm
                .lower_bound_batch_into(&f.sorted_u64, &f.queries_u64, &mut out);
            black_box(out.iter().fold(0usize, |a, &b| a.wrapping_add(b)))
        });
    }

    #[divan::bench]
    fn mouklib_pgm_index_single(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0usize;
            for &q in &f.queries_u64 {
                s = s.wrapping_add(f.pgm.lower_bound(&f.sorted_u64, q));
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_elias_fano_next_geq(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries_u64 {
                if let Some((_, v)) = f.ef.next_geq(q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_bbtree_batch16(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for chunk in f.queries_u32.as_chunks::<16>().0 {
                let refs: [&u32; 16] = core::array::from_fn(|i| &chunk[i]);
                for &x in f.bb.get_many(refs).into_iter().flatten() {
                    s = s.wrapping_add(x as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_bbtree_single(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries_u32 {
                if let Some(&v) = f.bb.get(&q) {
                    s = s.wrapping_add(v as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries_u32 {
                if let Some(&v) = f.std_bt.get(&q) {
                    s = s.wrapping_add(v as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn std_slice_binary_search(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0usize;
            for &q in &f.queries_u32 {
                s = s.wrapping_add(f.sorted_u32.partition_point(|&x| x < q));
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 6. Ordered Integer Sets: BitTrie64 vs bbtree::BBTreeSet, Roaring, std::BTreeSet
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod int_set_successor {
    use super::*;

    const U: u32 = 1_048_576;
    const N: usize = 200_000;
    const Q: usize = 100_000;

    struct Fixtures {
        queries: Vec<u32>,
        trie: BitTrie64,
        bb_set: bbtree::unsync::BBTreeSet<u32>,
        std_set: BTreeSet<u32>,
        roaring: roaring::RoaringBitmap,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(6006);
        let mut trie = BitTrie64::with_universe(U);
        let mut bb_set = bbtree::unsync::BBTreeSet::new();
        let mut std_set = BTreeSet::new();
        let mut roaring = roaring::RoaringBitmap::new();
        for _ in 0..N {
            let k = rng.next_u32() % U;
            trie.insert(k);
            bb_set.insert(k);
            std_set.insert(k);
            roaring.insert(k);
        }
        let queries: Vec<u32> = (0..Q).map(|_| rng.next_u32() % U).collect();
        Fixtures {
            queries,
            trie,
            bb_set,
            std_set,
            roaring,
        }
    });

    #[divan::bench]
    fn mouklib_bittrie64_successor(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(v) = f.trie.successor(q) {
                    s = s.wrapping_add(v as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_bbtree_set_successor(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.bb_set.range(q..).next() {
                    s = s.wrapping_add(v as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn std_btreeset_successor(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for &q in &f.queries {
                if let Some(&v) = f.std_set.range(q..).next() {
                    s = s.wrapping_add(v as u64);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_bittrie64_contains(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.trie.contains(q) as usize;
            }
            black_box(c)
        });
    }

    #[divan::bench]
    fn sota_roaring_contains(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.roaring.contains(q) as usize;
            }
            black_box(c)
        });
    }
}

// ============================================================================
// 7. String / Prefix Ordered Map: ArtMap vs blart (SOTA ART), bbtree, std::BTreeMap
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod prefix_map_urls {
    use super::*;

    const N: usize = 100_000;
    const Q: usize = 50_000;

    struct Fixtures {
        queries: Vec<Vec<u8>>,
        blart_queries: Vec<Box<[u8]>>,
        art: ArtMap<u64>,
        blart_map: blart::TreeMap<Box<[u8]>, u64>,
        bb: bbtree::unsync::BBTreeMap<Vec<u8>, u64>,
        std_bt: BTreeMap<Vec<u8>, u64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(7007);
        let keys: Vec<Vec<u8>> = (0..N)
            .map(|i| {
                format!(
                    "https://api.service.internal/v2/tenants/{:03}/resources/{:08x}/meta",
                    i % 64,
                    rng.next_u32()
                )
                .into_bytes()
            })
            .collect();
        let queries: Vec<Vec<u8>> = (0..Q)
            .map(|_| keys[rng.next_u64() as usize % N].clone())
            .collect();
        let blart_queries: Vec<Box<[u8]>> = queries
            .iter()
            .map(|q| q.clone().into_boxed_slice())
            .collect();

        let mut art = ArtMap::new();
        let mut blart_map = blart::TreeMap::new();
        let mut bb = bbtree::unsync::BBTreeMap::new();
        let mut std_bt = BTreeMap::new();
        for (i, k) in keys.iter().enumerate() {
            art.insert(k, i as u64);
            let _ = blart_map.try_insert(k.clone().into_boxed_slice(), i as u64);
            bb.insert(k.clone(), i as u64);
            std_bt.insert(k.clone(), i as u64);
        }
        Fixtures {
            queries,
            blart_queries,
            art,
            blart_map,
            bb,
            std_bt,
        }
    });

    #[divan::bench]
    fn mouklib_art_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.art.get_batch_into(&f.queries, &mut out);
            let mut s = 0u64;
            for &v in &out {
                if let Some(&x) = v {
                    s = s.wrapping_add(x);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn mouklib_art_scalar(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for q in &f.queries {
                if let Some(&v) = f.art.get(q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_blart_art(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for q in &f.blart_queries {
                if let Some(&v) = f.blart_map.get(q.as_ref()) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sota_bbtree_urls(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for q in &f.queries {
                if let Some(&v) = f.bb.get(q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn std_btreemap_urls(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut s = 0u64;
            for q in &f.queries {
                if let Some(&v) = f.std_bt.get(q) {
                    s = s.wrapping_add(v);
                }
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 7b. Storage Engine MemTable Workloads (Insert, Range Scan 32, Full Flush Iter)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod memtable_workloads {
    use super::*;

    const N: usize = 100_000;
    const SCANS: usize = 10_000;
    const TAKE_K: usize = 32;

    struct Fixtures {
        keys: Vec<Vec<u8>>,
        blart_keys: Vec<Box<[u8]>>,
        scan_starts: Vec<Vec<u8>>,
        art: ArtMap<u64>,
        blart_map: blart::TreeMap<Box<[u8]>, u64>,
        bb: bbtree::unsync::BBTreeMap<Vec<u8>, u64>,
        std_bt: BTreeMap<Vec<u8>, u64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(7777);
        let keys: Vec<Vec<u8>> = (0..N)
            .map(|i| {
                format!(
                    "https://api.service.internal/v2/tenants/{:03}/resources/{:08x}/meta",
                    i % 64,
                    rng.next_u32()
                )
                .into_bytes()
            })
            .collect();
        let blart_keys: Vec<Box<[u8]>> =
            keys.iter().map(|k| k.clone().into_boxed_slice()).collect();
        let scan_starts: Vec<Vec<u8>> = (0..SCANS)
            .map(|_| keys[rng.next_u64() as usize % N].clone())
            .collect();

        let mut art = ArtMap::new();
        let mut blart_map = blart::TreeMap::new();
        let mut bb = bbtree::unsync::BBTreeMap::new();
        let mut std_bt = BTreeMap::new();
        for (i, k) in keys.iter().enumerate() {
            art.insert(k, i as u64);
            let _ = blart_map.try_insert(k.clone().into_boxed_slice(), i as u64);
            bb.insert(k.clone(), i as u64);
            std_bt.insert(k.clone(), i as u64);
        }
        Fixtures {
            keys,
            blart_keys,
            scan_starts,
            art,
            blart_map,
            bb,
            std_bt,
        }
    });

    #[divan::bench]
    fn insert_100k_mouklib_art(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut art = ArtMap::new();
            for (i, k) in f.keys.iter().enumerate() {
                art.insert(k, i as u64);
            }
            black_box(art.len())
        });
    }

    #[divan::bench]
    fn insert_100k_sota_blart(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut m = blart::TreeMap::new();
            for (i, k) in f.blart_keys.iter().enumerate() {
                let _ = m.try_insert(k.clone(), i as u64);
            }
            black_box(m.len())
        });
    }

    #[divan::bench]
    fn insert_100k_sota_bbtree(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut m = bbtree::unsync::BBTreeMap::new();
            for (i, k) in f.keys.iter().enumerate() {
                m.insert(k.clone(), i as u64);
            }
            black_box(m.len())
        });
    }

    #[divan::bench]
    fn insert_100k_std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut m = BTreeMap::new();
            for (i, k) in f.keys.iter().enumerate() {
                m.insert(k.clone(), i as u64);
            }
            black_box(m.len())
        });
    }

    #[divan::bench]
    fn range_scan32_10k_mouklib_art(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(SCANS * TAKE_K))
            .bench_local(|| {
                let mut s = 0u64;
                for start in &f.scan_starts {
                    for (k, &v) in f.art.range(start.as_slice()..).take(TAKE_K) {
                        s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
                    }
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn range_scan32_10k_sota_bbtree(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(SCANS * TAKE_K))
            .bench_local(|| {
                let mut s = 0u64;
                for start in &f.scan_starts {
                    for (k, &v) in f.bb.range::<Vec<u8>, _>(start..).take(TAKE_K) {
                        s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
                    }
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn range_scan32_10k_std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(SCANS * TAKE_K))
            .bench_local(|| {
                let mut s = 0u64;
                for start in &f.scan_starts {
                    for (k, &v) in f.std_bt.range::<Vec<u8>, _>(start..).take(TAKE_K) {
                        s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
                    }
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn full_flush_iter_100k_mouklib_art(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (k, &v) in f.art.iter() {
                s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn full_flush_iter_100k_sota_blart(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (k, &v) in f.blart_map.iter() {
                s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn full_flush_iter_100k_sota_bbtree(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (k, &v) in f.bb.iter() {
                s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn full_flush_iter_100k_std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0u64;
            for (k, &v) in f.std_bt.iter() {
                s = s.wrapping_add(v).wrapping_add(k[k.len() - 1] as u64);
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 8. Eviction Cache: SieveCache vs quick_cache (SOTA) vs lru
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod cache_eviction {
    use super::*;

    const CAP: usize = 16_384;
    const OPS: usize = 200_000;

    static TRACE: LazyLock<Vec<u64>> = LazyLock::new(|| {
        let mut rng = Rng::new(8008);
        (0..OPS)
            .map(|_| {
                if rng.next_u32() % 10 < 8 {
                    rng.next_u64() % 8_192
                } else {
                    8_192 + (rng.next_u64() % 100_000)
                }
            })
            .collect()
    });

    #[divan::bench]
    fn mouklib_sieve_cache(bencher: Bencher) {
        let t = &*TRACE;
        bencher.counter(ItemsCount::new(OPS)).bench_local(|| {
            let mut c = SieveCache::new(CAP);
            let mut hits = 0usize;
            for &k in t {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.insert(k, k * 2);
                }
            }
            black_box(hits)
        });
    }

    #[divan::bench]
    fn sota_quick_cache_unsync(bencher: Bencher) {
        let t = &*TRACE;
        bencher.counter(ItemsCount::new(OPS)).bench_local(|| {
            let mut c = quick_cache::unsync::Cache::new(CAP);
            let mut hits = 0usize;
            for &k in t {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.insert(k, k * 2);
                }
            }
            black_box(hits)
        });
    }

    #[divan::bench]
    fn sota_lru_cache(bencher: Bencher) {
        let t = &*TRACE;
        bencher.counter(ItemsCount::new(OPS)).bench_local(|| {
            let mut c = lru::LruCache::new(NonZeroUsize::new(CAP).unwrap());
            let mut hits = 0usize;
            for &k in t {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.put(k, k * 2);
                }
            }
            black_box(hits)
        });
    }
}

// ============================================================================
// 9. Probabilistic Filters & Streaming Sketches (vs fastbloom, xorf, tdigest)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod filters_and_sketches {
    use super::*;
    use xorf::Filter as XorfFilter;

    const N: usize = 500_000;
    const Q: usize = 100_000;

    struct Fixtures {
        hashes: Vec<u64>,
        queries: Vec<u64>,
        bloom: BlockedSimdBloom,
        fast_bloom: fastbloom::BloomFilter,
        fuse8: BinaryFuse8,
        xorf_fuse8: xorf::BinaryFuse8,
        floats: Vec<f64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(9009);
        let hb = FastBuildHasher::new();
        let mut hashes: Vec<u64> = (0..N).map(|i| hash_one(&hb, &(i as u64))).collect();
        let queries: Vec<u64> = (0..Q).map(|_| rng.next_u64()).collect();

        let mut bloom = BlockedSimdBloom::with_fpr(N, 0.004);
        let mut fast_bloom = fastbloom::BloomFilter::with_false_pos(0.004).expected_items(N);
        for &h in &hashes {
            bloom.insert_hash(h);
            fast_bloom.insert_hash(h);
        }
        let fuse8 = BinaryFuse8::from_hashes(&mut hashes);
        let xorf_fuse8 = xorf::BinaryFuse8::try_from(&hashes).unwrap();

        let floats: Vec<f64> = (0..100_000)
            .map(|_| {
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                -((1.0 - u).max(1e-12)).ln() * 100.0
            })
            .collect();

        Fixtures {
            hashes,
            queries,
            bloom,
            fast_bloom,
            fuse8,
            xorf_fuse8,
            floats,
        }
    });

    #[divan::bench]
    fn mouklib_blocked_simd_bloom_avx2(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.bloom.contains_hash(q) as usize;
            }
            black_box(c)
        });
    }

    #[divan::bench]
    fn mouklib_blocked_simd_bloom_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![false; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.bloom.contains_hashes_batch_into(&f.queries, &mut out);
            black_box(out.iter().filter(|&&b| b).count())
        });
    }

    #[divan::bench]
    fn sota_fastbloom(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.fast_bloom.contains_hash(q) as usize;
            }
            black_box(c)
        });
    }

    #[divan::bench]
    fn mouklib_binary_fuse8_amac(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![false; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            f.fuse8.contains_hashes_batch_into(&f.queries, &mut out);
            black_box(out.iter().filter(|&&b| b).count())
        });
    }

    #[divan::bench]
    fn mouklib_binary_fuse8_scalar(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.fuse8.contains_hash(q) as usize;
            }
            black_box(c)
        });
    }

    #[divan::bench]
    fn sota_xorf_binary_fuse8(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut c = 0usize;
            for &q in &f.queries {
                c += f.xorf_fuse8.contains(&q) as usize;
            }
            black_box(c)
        });
    }

    #[divan::bench]
    fn mouklib_tdigest_ingest_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.floats.len()))
            .bench_local(|| {
                let mut td = TDigest::new(100.0);
                td.add_batch(&f.floats);
                black_box(td.quantile(0.99))
            });
    }

    #[divan::bench]
    fn sota_tdigest_crate_ingest_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.floats.len()))
            .bench_local(|| {
                let td = tdigest::TDigest::new_with_size(100);
                let td = td.merge_unsorted(f.floats.clone());
                black_box(td.estimate_quantile(0.99))
            });
    }

    #[divan::bench]
    fn mouklib_ultraloglog_100k(bencher: Bencher) {
        let f = &*FIX;
        let sample = &f.hashes[..100_000];
        bencher
            .counter(ItemsCount::new(sample.len()))
            .bench_local(|| {
                let mut ull = UltraLogLog::new(12);
                for &h in sample {
                    ull.add_hash(h);
                }
                black_box(ull.estimate())
            });
    }
}

// ============================================================================
// 10. SIMD Processing Kernels & Sorting (vs radsort, roaring, std, hashers)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod simd_ops_and_sort {
    use super::*;

    const N: usize = 1_000_000;

    struct Fixtures {
        data_u32: Vec<u32>,
        sorted_a: Vec<u32>,
        sorted_b: Vec<u32>,
        roaring_a: roaring::RoaringBitmap,
        roaring_b: roaring::RoaringBitmap,
        bytes_64: Vec<[u8; 64]>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(10_010);
        let data_u32: Vec<u32> = (0..N).map(|_| rng.next_u32()).collect();

        let mut sorted_a: Vec<u32> = (0..250_000).map(|_| rng.next_u32() % 5_000_000).collect();
        let mut sorted_b: Vec<u32> = (0..250_000).map(|_| rng.next_u32() % 5_000_000).collect();
        ops::radix_sort_u32(&mut sorted_a);
        sorted_a.dedup();
        ops::radix_sort_u32(&mut sorted_b);
        sorted_b.dedup();
        let roaring_a: roaring::RoaringBitmap = sorted_a.iter().copied().collect();
        let roaring_b: roaring::RoaringBitmap = sorted_b.iter().copied().collect();

        let bytes_64: Vec<[u8; 64]> = (0..50_000)
            .map(|i| {
                let mut b = [0u8; 64];
                b[..8].copy_from_slice(&(i as u64).to_le_bytes());
                b
            })
            .collect();

        Fixtures {
            data_u32,
            sorted_a,
            sorted_b,
            roaring_a,
            roaring_b,
            bytes_64,
        }
    });

    #[divan::bench]
    fn sort_mouklib_radix_u32(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            ops::radix_sort_u32(&mut buf);
            black_box(buf[0])
        });
    }

    #[divan::bench]
    fn sort_sota_radsort_u32(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            radsort::sort(&mut buf);
            black_box(buf[0])
        });
    }

    #[divan::bench]
    fn sort_std_unstable_u32(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            buf.sort_unstable();
            black_box(buf[0])
        });
    }

    #[divan::bench]
    fn filter_50pct_mouklib_avx512(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![0u32; N];
        let thresh = u32::MAX / 2;
        bencher
            .counter(ItemsCount::new(N))
            .bench_local(|| black_box(ops::filter_gt_u32(&f.data_u32, thresh, &mut out)));
    }

    #[divan::bench]
    fn filter_50pct_scalar(bencher: Bencher) {
        let f = &*FIX;
        let mut out = vec![0u32; N];
        let thresh = u32::MAX / 2;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut k = 0;
            for &x in &f.data_u32 {
                if x > thresh {
                    out[k] = x;
                    k += 1;
                }
            }
            black_box(k)
        });
    }

    #[divan::bench]
    fn partition_50pct_mouklib_avx512(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        let thresh = u32::MAX / 2;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            black_box(ops::partition_u32(&mut buf, thresh))
        });
    }

    #[divan::bench]
    fn partition_50pct_scalar(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        let thresh = u32::MAX / 2;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            let mut i = 0;
            let mut j = buf.len();
            while i < j {
                if buf[i] < thresh {
                    i += 1;
                } else {
                    j -= 1;
                    buf.swap(i, j);
                }
            }
            black_box(i)
        });
    }

    #[divan::bench]
    fn intersect_mouklib_avx512(bencher: Bencher) {
        let f = &*FIX;
        let mut out = Vec::with_capacity(f.sorted_a.len());
        bencher
            .counter(ItemsCount::new(f.sorted_a.len() + f.sorted_b.len()))
            .bench_local(|| {
                out.clear();
                black_box(ops::intersect_sorted_u32(
                    &f.sorted_a,
                    &f.sorted_b,
                    &mut out,
                ))
            });
    }

    #[divan::bench]
    fn intersect_scalar_merge(bencher: Bencher) {
        let f = &*FIX;
        let mut out = Vec::with_capacity(f.sorted_a.len());
        bencher
            .counter(ItemsCount::new(f.sorted_a.len() + f.sorted_b.len()))
            .bench_local(|| {
                out.clear();
                let (mut i, mut j) = (0, 0);
                while i < f.sorted_a.len() && j < f.sorted_b.len() {
                    let a = f.sorted_a[i];
                    let b = f.sorted_b[j];
                    if a == b {
                        out.push(a);
                        i += 1;
                        j += 1;
                    } else if a < b {
                        i += 1;
                    } else {
                        j += 1;
                    }
                }
                black_box(out.len())
            });
    }

    #[divan::bench]
    fn intersect_sota_roaring(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.sorted_a.len() + f.sorted_b.len()))
            .bench_local(|| {
                let c = (&f.roaring_a & &f.roaring_b).len();
                black_box(c)
            });
    }

    #[divan::bench]
    fn prefix_sum_mouklib_avx2(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            ops::prefix_sum_u32_in_place(&mut buf);
            black_box(buf[N - 1])
        });
    }

    #[divan::bench]
    fn prefix_sum_scalar(bencher: Bencher) {
        let f = &*FIX;
        let mut buf = f.data_u32.clone();
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            buf.copy_from_slice(&f.data_u32);
            let mut acc = 0u32;
            for x in &mut buf {
                acc = acc.wrapping_add(*x);
                *x = acc;
            }
            black_box(buf[N - 1])
        });
    }

    #[divan::bench]
    fn hasher_64b_mouklib_fast(bencher: Bencher) {
        let f = &*FIX;
        let bh = FastBuildHasher::new();
        bencher
            .counter(ItemsCount::new(f.bytes_64.len()))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.bytes_64 {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn hasher_64b_foldhash(bencher: Bencher) {
        let f = &*FIX;
        let bh = foldhash::fast::FixedState::default();
        bencher
            .counter(ItemsCount::new(f.bytes_64.len()))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.bytes_64 {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn hasher_64b_rapidhash(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.bytes_64.len()))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.bytes_64 {
                    s ^= rapidhash::v3::rapidhash_v3(b);
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn hasher_64b_xxh3(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.bytes_64.len()))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.bytes_64 {
                    s ^= xxhash_rust::xxh3::xxh3_64(b);
                }
                black_box(s)
            });
    }
}

// ============================================================================
// 10b. Hashers Across Key Sizes: u64, 64B, 256B, 4KiB (FastHasher vs foldhash/rapidhash/xxh3)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod hashers_sota {
    use super::*;
    use divan::counter::BytesCount;

    const NU64: usize = 200_000;
    const N256: usize = 50_000;
    const N4K: usize = 10_000;

    struct Fixtures {
        u64s: Vec<u64>,
        b256: Vec<[u8; 256]>,
        b4k: Vec<Vec<u8>>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(10_555);
        let u64s: Vec<u64> = (0..NU64).map(|_| rng.next_u64()).collect();
        let b256: Vec<[u8; 256]> = (0..N256)
            .map(|i| {
                let mut buf = [0u8; 256];
                buf[..8].copy_from_slice(&(i as u64).to_le_bytes());
                buf[248..].copy_from_slice(&rng.next_u64().to_le_bytes());
                buf
            })
            .collect();
        let b4k: Vec<Vec<u8>> = (0..N4K)
            .map(|i| {
                let mut buf = vec![0xA5u8; 4096];
                buf[..8].copy_from_slice(&(i as u64).to_le_bytes());
                buf[4088..].copy_from_slice(&rng.next_u64().to_le_bytes());
                buf
            })
            .collect();
        Fixtures { u64s, b256, b4k }
    });

    #[divan::bench]
    fn u64_mouklib_fast(bencher: Bencher) {
        let f = &*FIX;
        let bh = FastBuildHasher::new();
        bencher.counter(ItemsCount::new(NU64)).bench_local(|| {
            let mut s = 0u64;
            for &x in &f.u64s {
                s ^= bh.hash_one(x);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn u64_foldhash(bencher: Bencher) {
        let f = &*FIX;
        let bh = foldhash::fast::FixedState::default();
        bencher.counter(ItemsCount::new(NU64)).bench_local(|| {
            let mut s = 0u64;
            for &x in &f.u64s {
                s ^= bh.hash_one(x);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn u64_rapidhash_fast(bencher: Bencher) {
        let f = &*FIX;
        let bh = rapidhash::fast::RandomState::default();
        bencher.counter(ItemsCount::new(NU64)).bench_local(|| {
            let mut s = 0u64;
            for &x in &f.u64s {
                s ^= bh.hash_one(x);
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn bytes_256_mouklib_fast_vaes(bencher: Bencher) {
        let f = &*FIX;
        let bh = FastBuildHasher::new();
        bencher
            .counter(BytesCount::new(N256 * 256))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b256 {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_256_rapidhash(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(BytesCount::new(N256 * 256))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b256 {
                    s ^= rapidhash::v3::rapidhash_v3(b);
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_256_foldhash(bencher: Bencher) {
        let f = &*FIX;
        let bh = foldhash::fast::FixedState::default();
        bencher
            .counter(BytesCount::new(N256 * 256))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b256 {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_256_xxh3(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(BytesCount::new(N256 * 256))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b256 {
                    s ^= xxhash_rust::xxh3::xxh3_64(b);
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_4k_mouklib_fast_vaes(bencher: Bencher) {
        let f = &*FIX;
        let bh = FastBuildHasher::new();
        bencher
            .counter(BytesCount::new(N4K * 4096))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b4k {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_4k_rapidhash(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(BytesCount::new(N4K * 4096))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b4k {
                    s ^= rapidhash::v3::rapidhash_v3(b);
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_4k_foldhash(bencher: Bencher) {
        let f = &*FIX;
        let bh = foldhash::fast::FixedState::default();
        bencher
            .counter(BytesCount::new(N4K * 4096))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b4k {
                    let mut h = bh.build_hasher();
                    h.write(b);
                    s ^= h.finish();
                }
                black_box(s)
            });
    }

    #[divan::bench]
    fn bytes_4k_xxh3(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(BytesCount::new(N4K * 4096))
            .bench_local(|| {
                let mut s = 0u64;
                for b in &f.b4k {
                    s ^= xxhash_rust::xxh3::xxh3_64(b);
                }
                black_box(s)
            });
    }
}

// ============================================================================
// 11. Streaming Statistical Sketches & Weighted Sampling
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod streaming_stats {
    use super::*;

    const N: usize = 100_000;

    struct Fixtures {
        floats: Vec<f64>,
        u64s: Vec<u64>,
        zipf_keys: Vec<u32>,
        rands: Vec<u64>,
        alias: AliasTable,
        cdf: Vec<f64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(11_011);
        let floats: Vec<f64> = (0..N)
            .map(|_| {
                let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                -((1.0 - u).max(1e-12)).ln() * 100.0
            })
            .collect();
        let u64s: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
        let weights: Vec<f64> = (1..=4_096).map(|i| 1.0 / (i as f64)).collect();
        let alias = AliasTable::from_weights(&weights);
        let total: f64 = weights.iter().sum();
        let mut cdf = Vec::with_capacity(weights.len());
        let mut acc = 0.0;
        for w in &weights {
            acc += w / total;
            cdf.push(acc);
        }
        let rands: Vec<u64> = (0..N).map(|_| rng.next_u64()).collect();
        let zipf_keys: Vec<u32> = rands.iter().map(|&r| alias.sample_u64(r) as u32).collect();

        Fixtures {
            floats,
            u64s,
            zipf_keys,
            rands,
            alias,
            cdf,
        }
    });

    #[divan::bench]
    fn mouklib_uddsketch_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut udd = UddSketch::new(0.01, 256);
            udd.add_batch(&f.floats);
            black_box(udd.quantile(0.99))
        });
    }

    #[divan::bench]
    fn mouklib_kll_sketch_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut kll = KllSketch::new(200);
            for &x in &f.u64s {
                kll.add(x);
            }
            black_box(kll.quantile(0.99).copied())
        });
    }

    #[divan::bench]
    fn mouklib_exp_histogram_100k(bencher: Bencher) {
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut eh = ExponentialHistogram::new(10_000, 0.01);
            for t in 0..N as u64 {
                eh.add(t);
            }
            black_box(eh.query(N as u64 - 1))
        });
    }

    #[divan::bench]
    fn mouklib_weighted_heavy_hitters_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut hh = WeightedHeavyHitters::new(64);
            for &k in &f.zipf_keys {
                hh.add(k, 1 + (k as u64 & 7));
            }
            black_box(hh.top_k(5))
        });
    }

    #[divan::bench]
    fn mouklib_count_min_cu_100k(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut cms = CountMinCu::new(4, 2048);
            for &k in &f.zipf_keys {
                cms.add(&k, 1);
            }
            black_box(cms.estimate(&0u32))
        });
    }

    #[divan::bench]
    fn sampling_mouklib_alias_table_4096(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0usize;
            for &r in &f.rands {
                s = s.wrapping_add(f.alias.sample_u64(r));
            }
            black_box(s)
        });
    }

    #[divan::bench]
    fn sampling_baseline_cdf_binary_search_4096(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut s = 0usize;
            for &r in &f.rands {
                let u = (r as f64) * (1.0 / (u64::MAX as f64));
                let idx = f.cdf.partition_point(|&p| p < u);
                s = s.wrapping_add(idx);
            }
            black_box(s)
        });
    }
}

// ============================================================================
// 12. Storage Fabric SOTA: VectorCDC, Prolly Diff, Rateless IBLT, Grafite/Memento, S3-FIFO, Leap
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod fabric_sota {
    use super::*;
    use divan::counter::BytesCount;
    use mouklib::cache::{KangarooCache, S3FifoCache};
    use mouklib::cdc::{FastCdc, VramCdc};
    use mouklib::prefetch::LeapPrefetcher;
    use mouklib::prolly::ProllyTree;
    use mouklib::range_filter::{GrafiteFilter, MementoFilter};
    use mouklib::reconcile::{RatelessDecoder, RatelessEncoder};

    const CDC_BYTES: usize = 16 * 1024 * 1024; // 16 MiB stream
    const RF_N: usize = 100_000;
    const RF_Q: usize = 50_000;

    struct Fixtures {
        cdc_buf: Vec<u8>,
        prolly_a: ProllyTree<u64>,
        prolly_b: ProllyTree<u64>,
        bt_a: BTreeMap<Vec<u8>, u64>,
        bt_b: BTreeMap<Vec<u8>, u64>,
        grafite: GrafiteFilter,
        memento: MementoFilter,
        rf_queries: Vec<(u64, u64)>,
        reconcile_local: Vec<u64>,
        reconcile_remote: Vec<u64>,
        cache_trace: Vec<u64>,
        leap_trace: Vec<i64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(12_012);

        // 16 MiB pseudo-random stream for CDC throughput
        let mut cdc_buf = vec![0u8; CDC_BYTES];
        for chunk in cdc_buf.as_chunks_mut::<8>().0 {
            *chunk = rng.next_u64().to_le_bytes();
        }

        // 50,000-entry ProllyTree & BTreeMap with 50 mutations (0.1% delta!)
        let entries: Vec<(Vec<u8>, u64)> = (0..50_000u64)
            .map(|i| (format!("extents/{:03}/{:08x}", i % 128, i).into_bytes(), i))
            .collect();
        let mut sorted_entries = entries;
        sorted_entries.sort_by(|a, b| a.0.cmp(&b.0));

        let prolly_a =
            ProllyTree::from_sorted(sorted_entries.iter().map(|(k, v)| (k.as_slice(), *v)), 4);
        let mut prolly_b = prolly_a.branch();
        let mut bt_a = BTreeMap::new();
        for (k, v) in &sorted_entries {
            bt_a.insert(k.clone(), *v);
        }
        let mut bt_b = bt_a.clone();
        for i in (0..50_000usize).step_by(1_000) {
            prolly_b.insert(&sorted_entries[i].0, 999_999 + i as u64);
            bt_b.insert(sorted_entries[i].0.clone(), 999_999 + i as u64);
        }

        // Range filters: 100k keys spaced by 10_000 + 50k adversarial correlated queries
        let rf_keys: Vec<u64> = (0..RF_N as u64).map(|i| i * 10_000).collect();
        let grafite = GrafiteFilter::build(&rf_keys, 14);
        let mut memento = MementoFilter::new(RF_N, 10, 14);
        for &k in &rf_keys {
            memento.insert(k);
        }
        let rf_queries: Vec<(u64, u64)> = (0..RF_Q)
            .map(|_| {
                let k = rf_keys[rng.next_u64() as usize % RF_N];
                (k + 100, k + 200) // adversarial empty query right next to real key
            })
            .collect();

        // Rateless IBLT: 10k local vs 10k remote with d = 200 unknown differences
        let mut reconcile_local: Vec<u64> = (0..10_000u64).collect();
        let mut reconcile_remote: Vec<u64> = (100..10_100u64).collect();
        reconcile_local.shrink_to_fit();
        reconcile_remote.shrink_to_fit();

        // Every fifth key is unique; remaining draws mix two uniform ranges 80:20.
        let cache_trace: Vec<u64> = (0..200_000)
            .map(|i| {
                if i % 5 == 0 {
                    1_000_000 + i as u64 // one-hit scan item
                } else if rng.next_u32() % 10 < 8 {
                    rng.next_u64() % 4_096 // hot working set
                } else {
                    4_096 + (rng.next_u64() % 50_000)
                }
            })
            .collect();

        // Leap prefetcher trace: 100k strided + interleaved noise accesses
        let leap_trace: Vec<i64> = (0..100_000i64)
            .map(|i| {
                if i % 6 == 5 {
                    9_000_000 + i * 17
                } else {
                    i * 4
                }
            })
            .collect();

        Fixtures {
            cdc_buf,
            prolly_a,
            prolly_b,
            bt_a,
            bt_b,
            grafite,
            memento,
            rf_queries,
            reconcile_local,
            reconcile_remote,
            cache_trace,
            leap_trace,
        }
    });

    #[divan::bench]
    fn cdc_mouklib_vram_avx512_16mb(bencher: Bencher) {
        let f = &*FIX;
        let cdc = VramCdc::with_avg_size(8 * 1024);
        bencher.counter(BytesCount::new(CDC_BYTES)).bench_local(|| {
            let mut count = 0usize;
            for c in cdc.chunks(&f.cdc_buf) {
                count += c.len;
            }
            black_box(count)
        });
    }

    #[divan::bench]
    fn cdc_mouklib_fastcdc_16mb(bencher: Bencher) {
        let f = &*FIX;
        let cdc = FastCdc::with_avg_size(8 * 1024);
        bencher.counter(BytesCount::new(CDC_BYTES)).bench_local(|| {
            let mut count = 0usize;
            for c in cdc.chunks(&f.cdc_buf) {
                count += c.len;
            }
            black_box(count)
        });
    }

    #[divan::bench]
    fn diff_50k_50delta_mouklib_prolly(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(50_000usize))
            .bench_local(|| black_box(f.prolly_a.diff(&f.prolly_b).len()));
    }

    #[divan::bench]
    fn diff_50k_50delta_std_btreemap_scan(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(50_000usize))
            .bench_local(|| {
                let mut diffs = 0usize;
                let mut ia = f.bt_a.iter().peekable();
                let mut ib = f.bt_b.iter().peekable();
                while let (Some(&(ka, va)), Some(&(kb, vb))) = (ia.peek(), ib.peek()) {
                    match ka.cmp(kb) {
                        core::cmp::Ordering::Less => {
                            diffs += 1;
                            ia.next();
                        }
                        core::cmp::Ordering::Greater => {
                            diffs += 1;
                            ib.next();
                        }
                        core::cmp::Ordering::Equal => {
                            if va != vb {
                                diffs += 1;
                            }
                            ia.next();
                            ib.next();
                        }
                    }
                }
                black_box(diffs)
            });
    }

    #[divan::bench]
    fn range_filter_50k_grafite_sigmod24(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(RF_Q)).bench_local(|| {
            let mut fp = 0usize;
            for &(lo, hi) in &f.rf_queries {
                fp += f.grafite.may_contain_range(lo, hi) as usize;
            }
            black_box(fp)
        });
    }

    #[divan::bench]
    fn range_filter_50k_memento_sigmod25(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(RF_Q)).bench_local(|| {
            let mut fp = 0usize;
            for &(lo, hi) in &f.rf_queries {
                fp += f.memento.may_contain_range(lo, hi) as usize;
            }
            black_box(fp)
        });
    }

    #[divan::bench]
    fn reconcile_rateless_iblt_10k_d200(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(200usize)).bench_local(|| {
            let mut enc = RatelessEncoder::from_iter(f.reconcile_remote.iter().copied());
            let mut dec = RatelessDecoder::from_iter(f.reconcile_local.iter().copied());
            while !dec.is_decoded() {
                dec.add_remote_symbol(enc.next_symbol());
            }
            black_box(dec.received_symbols())
        });
    }

    // Report once outside the timed samples, using the same trace and configuration.
    fn scan_bench<T>(bencher: Bencher, name: &str, replay: impl Fn(&[u64]) -> (usize, T))
    where
        T: std::fmt::Debug,
    {
        let trace = &FIX.cache_trace;
        if std::env::var_os("MOUKLIB_CACHE_STATS").is_some() {
            let (hits, stats) = replay(trace);
            eprintln!(
                "{name}: hits={hits}/{} misses={} {stats:?}",
                trace.len(),
                trace.len() - hits
            );
        }
        bencher
            .counter(ItemsCount::new(trace.len()))
            .bench_local(|| black_box(replay(trace)));
    }

    #[divan::bench]
    fn cache_scan_200k_s3_fifo(bencher: Bencher) {
        scan_bench(bencher, "S3-FIFO", |trace| {
            let mut c = S3FifoCache::new(8_192);
            let mut hits = 0usize;
            for &k in trace {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.insert(k, k);
                }
            }
            (hits, ())
        });
    }

    #[divan::bench]
    fn cache_scan_200k_sieve(bencher: Bencher) {
        scan_bench(bencher, "SIEVE", |trace| {
            let mut c = SieveCache::new(8_192);
            let mut hits = 0usize;
            for &k in trace {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.insert(k, k);
                }
            }
            (hits, ())
        });
    }

    #[divan::bench]
    fn cache_scan_200k_kangaroo(bencher: Bencher) {
        scan_bench(bencher, "Kangaroo", |trace| {
            let mut c = KangarooCache::new(512, 960, 8, 2);
            let mut hits = 0;
            for &k in trace {
                if c.get(&k).is_some() {
                    hits += 1;
                } else {
                    c.insert(k, k);
                }
            }
            (hits, c.stats())
        });
    }

    #[divan::bench]
    fn cache_flash_50k_kangaroo(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(50_000usize))
            .bench_local(|| {
                let mut kc = KangarooCache::new(128, 256, 8, 2);
                for &k in &f.cache_trace[..50_000] {
                    if kc.get(&k).is_none() {
                        kc.insert(k, k);
                    }
                }
                black_box(kc.stats().kset_page_writes)
            });
    }

    #[divan::bench]
    fn blake3_1k_mouklib_portable(bencher: Bencher) {
        let f = &*FIX;
        let slice = &f.cdc_buf[..1024];
        bencher
            .counter(BytesCount::new(1024 * 1000usize))
            .bench_local(|| {
                let mut acc = 0u8;
                for _ in 0..1000 {
                    acc ^= mouklib::prolly::blake3_hash_portable(black_box(slice))[0];
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn blake3_1k_official_crate(bencher: Bencher) {
        let f = &*FIX;
        let slice = &f.cdc_buf[..1024];
        bencher
            .counter(BytesCount::new(1024 * 1000usize))
            .bench_local(|| {
                let mut acc = 0u8;
                for _ in 0..1000 {
                    acc ^= blake3::hash(black_box(slice)).as_bytes()[0];
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn blake3_16k_mouklib_portable(bencher: Bencher) {
        let f = &*FIX;
        let slice = &f.cdc_buf[..16 * 1024];
        bencher
            .counter(BytesCount::new(16 * 1024 * 200usize))
            .bench_local(|| {
                let mut acc = 0u8;
                for _ in 0..200 {
                    acc ^= mouklib::prolly::blake3_hash_portable(black_box(slice))[0];
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn blake3_16k_official_crate(bencher: Bencher) {
        let f = &*FIX;
        let slice = &f.cdc_buf[..16 * 1024];
        bencher
            .counter(BytesCount::new(16 * 1024 * 200usize))
            .bench_local(|| {
                let mut acc = 0u8;
                for _ in 0..200 {
                    acc ^= blake3::hash(black_box(slice)).as_bytes()[0];
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn prefetcher_100k_leap_boyer_moore(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.leap_trace.len()))
            .bench_local(|| {
                let mut leap = LeapPrefetcher::new(8);
                let mut plan = [0i64; 8];
                let mut total = 0usize;
                for &off in &f.leap_trace {
                    total += leap.on_access(off, &mut plan);
                }
                black_box(total)
            });
    }
}

// ============================================================================
// k-Way Merge (k = 32 runs x 10k elements = 320k elements):
// LoserTree (branchless cmov) vs BinaryHeap vs slice::sort_unstable vs naive branching tree
// + PrefixLoserTree vs BinaryHeap on 48-byte S3 keys with shared bucket prefix
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod kway_merge_32 {
    use super::*;
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    const K: usize = 32;
    const PER_RUN: usize = 10_000;
    const TOTAL: usize = K * PER_RUN;

    struct Fixtures {
        u64_runs: Vec<Vec<u64>>,
        u128_runs: Vec<Vec<u128>>,
        byte_runs: Vec<Vec<(Vec<u8>, u64)>>,
        byte_prefix_offset: usize,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(0x7163_BEE7_0032);
        let mut u64_runs = Vec::with_capacity(K);
        let mut u128_runs = Vec::with_capacity(K);
        let mut byte_runs = Vec::with_capacity(K);

        let shared_prefix = b"tenant-0042/bucket-prod-logs/2026/12/14/";
        for _ in 0..K {
            let mut r64: Vec<u64> = (0..PER_RUN).map(|_| rng.next_u64()).collect();
            r64.sort_unstable();
            u64_runs.push(r64);

            let mut r128: Vec<u128> = (0..PER_RUN)
                .map(|_| ((rng.next_u64() as u128) << 64) | (rng.next_u64() as u128))
                .collect();
            r128.sort_unstable();
            u128_runs.push(r128);

            let mut rb: Vec<(Vec<u8>, u64)> = (0..PER_RUN / 4)
                .map(|_| {
                    let mut key = Vec::with_capacity(shared_prefix.len() + 16);
                    key.extend_from_slice(shared_prefix);
                    let id = rng.next_u64();
                    key.extend_from_slice(format!("{id:016x}").as_bytes());
                    (key, id)
                })
                .collect();
            rb.sort_by(|a, b| a.0.cmp(&b.0));
            byte_runs.push(rb);
        }

        let lo = b"tenant-0042/bucket-prod-logs/2026/12/14/0000000000000000";
        let hi = b"tenant-0042/bucket-prod-logs/2026/12/14/ffffffffffffffff";
        let byte_prefix_offset = common_prefix_len(lo, hi);

        Fixtures {
            u64_runs,
            u128_runs,
            byte_runs,
            byte_prefix_offset,
        }
    });

    fn merge_naive_branching_u64(runs: &[&[u64]], out: &mut Vec<u64>) {
        let m = runs.len().next_power_of_two();
        let mut nodes = vec![(u64::MAX, usize::MAX); m];
        let mut pos = vec![0usize; runs.len()];
        let mut winners = vec![(u64::MAX, usize::MAX); m];
        for (i, r) in runs.iter().enumerate() {
            if !r.is_empty() {
                winners[i] = (r[0], i);
                pos[i] = 1;
            }
        }
        let mut base = m >> 1;
        while base > 0 {
            for i in 0..base {
                let a = winners[i * 2];
                let b = winners[i * 2 + 1];
                if a <= b {
                    winners[i] = a;
                    nodes[base + i] = b;
                } else {
                    winners[i] = b;
                    nodes[base + i] = a;
                }
            }
            base >>= 1;
        }
        let mut winner = winners[0];
        while winner.1 != usize::MAX {
            out.push(winner.0);
            let r = winner.1;
            winner = if pos[r] < runs[r].len() {
                let k = runs[r][pos[r]];
                pos[r] += 1;
                (k, r)
            } else {
                (u64::MAX, usize::MAX)
            };
            let mut p = (m + r) >> 1;
            while p > 0 {
                if nodes[p] < winner {
                    std::mem::swap(&mut nodes[p], &mut winner);
                }
                p >>= 1;
            }
        }
    }

    #[divan::bench]
    fn u64_mouklib_loser_tree_branchless(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u64]> = f.u64_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            merge_slices_into(black_box(&slices), &mut out);
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn u64_naive_branching_loser_tree(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u64]> = f.u64_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            merge_naive_branching_u64(black_box(&slices), &mut out);
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn u64_std_binary_heap(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u64]> = f.u64_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            let mut pos = [0usize; K];
            let mut heap: BinaryHeap<Reverse<(u64, usize)>> = BinaryHeap::with_capacity(K);
            for (r, s) in slices.iter().enumerate() {
                if let Some(&first) = s.first() {
                    heap.push(Reverse((first, r)));
                    pos[r] = 1;
                }
            }
            while let Some(Reverse((k, r))) = heap.pop() {
                out.push(k);
                let idx = pos[r];
                if idx < slices[r].len() {
                    pos[r] = idx + 1;
                    heap.push(Reverse((slices[r][idx], r)));
                }
            }
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn u64_concat_sort_unstable(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u64]> = f.u64_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            for &s in &slices {
                out.extend_from_slice(s);
            }
            out.sort_unstable();
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn u128_mouklib_loser_tree_branchless(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u128]> = f.u128_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            merge_slices_into(black_box(&slices), &mut out);
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn u128_std_binary_heap(bencher: Bencher) {
        let f = &*FIX;
        let slices: Vec<&[u128]> = f.u128_runs.iter().map(|v| v.as_slice()).collect();
        let mut out = Vec::with_capacity(TOTAL);
        bencher.counter(ItemsCount::new(TOTAL)).bench_local(|| {
            out.clear();
            let mut pos = [0usize; K];
            let mut heap: BinaryHeap<Reverse<(u128, usize)>> = BinaryHeap::with_capacity(K);
            for (r, s) in slices.iter().enumerate() {
                if let Some(&first) = s.first() {
                    heap.push(Reverse((first, r)));
                    pos[r] = 1;
                }
            }
            while let Some(Reverse((k, r))) = heap.pop() {
                out.push(k);
                let idx = pos[r];
                if idx < slices[r].len() {
                    pos[r] = idx + 1;
                    heap.push(Reverse((slices[r][idx], r)));
                }
            }
            black_box(out.last().copied())
        });
    }

    #[divan::bench]
    fn bytes_mouklib_prefix_loser_tree(bencher: Bencher) {
        let f = &*FIX;
        let total = K * (PER_RUN / 4);
        bencher.counter(ItemsCount::new(total)).bench_local(|| {
            let mut pos = [0usize; K];
            let init = (0..K).map(|r| {
                pos[r] = 1;
                let (ref k, v) = f.byte_runs[r][0];
                Some((k.as_slice(), v))
            });
            let mut tree = PrefixLoserTree::with_prefix_offset(init, f.byte_prefix_offset);
            let mut acc = 0u64;
            while let Some((_run, _k, v)) = tree.pop_and_refill(|r| {
                let idx = pos[r];
                if idx < f.byte_runs[r].len() {
                    pos[r] = idx + 1;
                    let (ref k, val) = f.byte_runs[r][idx];
                    Some((k.as_slice(), val))
                } else {
                    None
                }
            }) {
                acc = acc.wrapping_add(v);
            }
            black_box(acc)
        });
    }

    #[divan::bench]
    fn bytes_std_binary_heap(bencher: Bencher) {
        let f = &*FIX;
        let total = K * (PER_RUN / 4);
        bencher.counter(ItemsCount::new(total)).bench_local(|| {
            let mut pos = [0usize; K];
            let mut heap: BinaryHeap<Reverse<(&[u8], usize, u64)>> = BinaryHeap::with_capacity(K);
            for r in 0..K {
                pos[r] = 1;
                let (ref k, v) = f.byte_runs[r][0];
                heap.push(Reverse((k.as_slice(), r, v)));
            }
            let mut acc = 0u64;
            while let Some(Reverse((_k, r, v))) = heap.pop() {
                acc = acc.wrapping_add(v);
                let idx = pos[r];
                if idx < f.byte_runs[r].len() {
                    pos[r] = idx + 1;
                    let (ref k, val) = f.byte_runs[r][idx];
                    heap.push(Reverse((k.as_slice(), r, val)));
                }
            }
            black_box(acc)
        });
    }
}

// ============================================================================
// 17. Dynamic Connectivity & NetGraph Drop-In Benchmark (Thermine 00300fd5)
//     Models exact ADR 0019 workloads:
//     - line 65536 (cut / rejoin 65,536-column chain)
//     - mesh 4096 (64x64 column mesh, non-disconnecting interior edit)
//     - factory 4096 (4,096 cols, 1,048,576 sinks: source off / source on / 1 debit)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod dynamic_connectivity_and_netgraph {
    use super::*;
    use mouklib::cow_btree::CowBTreeMap;
    use mouklib::dynamic_graph::{DTree, DynamicGraph, Monoid};
    use std::sync::Arc;

    #[derive(Clone, Default, Debug, PartialEq, Eq)]
    struct PowerAgg {
        supply: u64,
        active_sinks: u32,
    }
    impl Monoid for PowerAgg {
        #[inline]
        fn combine(&self, o: &Self) -> Self {
            Self {
                supply: self.supply + o.supply,
                active_sinks: self.active_sinks + o.active_sinks,
            }
        }
        #[inline]
        fn combine_assign(&mut self, o: &Self) {
            self.supply += o.supply;
            self.active_sinks += o.active_sinks;
        }
    }

    // ---- Workload A: line 65536 (cut & rejoin middle edge) ----

    #[divan::bench]
    fn line_65536_cut_rejoin_mouklib_dynamic_graph(bencher: Bencher) {
        const N: usize = 65_536;
        let mut weights = vec![PowerAgg::default(); N];
        weights[0].supply = 4;
        weights[N - 1].active_sinks = 1;
        let mut g = DynamicGraph::with_weights(weights);
        for i in 0..(N - 1) as u32 {
            g.insert_edge(i, i + 1);
        }
        let mid = (N / 2) as u32;
        bencher.bench_local(|| {
            g.delete_edge(mid - 1, mid);
            let s_off = g.component_aggregate(N as u32 - 1).supply;
            g.insert_edge(mid - 1, mid);
            let s_on = g.component_aggregate(N as u32 - 1).supply;
            black_box((s_off, s_on))
        });
    }

    #[divan::bench]
    fn line_65536_cut_rejoin_mouklib_dtree(bencher: Bencher) {
        const N: usize = 65_536;
        let mut dt = DTree::new(N);
        for i in 0..(N - 1) as u32 {
            dt.insert_edge(i, i + 1);
        }
        let mid = (N / 2) as u32;
        bencher.bench_local(|| {
            dt.delete_edge(mid - 1, mid);
            let c1 = dt.connected(0, N as u32 - 1);
            dt.insert_edge(mid - 1, mid);
            let c2 = dt.connected(0, N as u32 - 1);
            black_box((c1, c2))
        });
    }

    #[divan::bench]
    fn line_65536_cut_rejoin_baseline_dfs_rebuild(bencher: Bencher) {
        const N: usize = 65_536;
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); N];
        for i in 0..(N - 1) as u32 {
            adj[i as usize].push(i + 1);
            adj[i as usize + 1].push(i);
        }
        let mid = (N / 2) as u32;
        let mut roots = vec![u32::MAX; N];
        let mut stack = Vec::with_capacity(N);
        bencher.bench_local(|| {
            // Cut (mid-1, mid) -> full DFS rebuild of both halves (as in Grid::rebuild)
            adj[mid as usize - 1].retain(|&x| x != mid);
            adj[mid as usize].retain(|&x| x != mid - 1);
            roots.fill(u32::MAX);
            for seed in [0u32, mid] {
                if roots[seed as usize] != u32::MAX {
                    continue;
                }
                roots[seed as usize] = seed;
                stack.push(seed);
                while let Some(u) = stack.pop() {
                    for &v in &adj[u as usize] {
                        if roots[v as usize] == u32::MAX {
                            roots[v as usize] = seed;
                            stack.push(v);
                        }
                    }
                }
            }
            let c1 = roots[0] == roots[N - 1];
            // Rejoin -> full DFS rebuild of whole line
            adj[mid as usize - 1].push(mid);
            adj[mid as usize].push(mid - 1);
            roots.fill(u32::MAX);
            roots[0] = 0;
            stack.push(0);
            while let Some(u) = stack.pop() {
                for &v in &adj[u as usize] {
                    if roots[v as usize] == u32::MAX {
                        roots[v as usize] = 0;
                        stack.push(v);
                    }
                }
            }
            let c2 = roots[0] == roots[N - 1];
            black_box((c1, c2))
        });
    }

    // ---- Workload B: mesh 4096 (64x64 column mesh, non-disconnecting interior edge edit) ----

    #[divan::bench]
    fn mesh_4096_cycle_edit_mouklib_dynamic_graph(bencher: Bencher) {
        const SIDE: u32 = 64;
        const N: usize = (SIDE * SIDE) as usize;
        let mut g = DynamicGraph::<PowerAgg>::new(N);
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    g.insert_edge(u, u + 1);
                }
                if r + 1 < SIDE {
                    g.insert_edge(u, u + SIDE);
                }
            }
        }
        let u = 32 * SIDE + 32;
        let v = u + 1;
        bencher.bench_local(|| {
            g.delete_edge(u, v);
            let c1 = g.connected(0, N as u32 - 1);
            g.insert_edge(u, v);
            let c2 = g.connected(0, N as u32 - 1);
            black_box((c1, c2))
        });
    }

    #[divan::bench]
    fn mesh_4096_cycle_edit_mouklib_dtree(bencher: Bencher) {
        const SIDE: u32 = 64;
        const N: usize = (SIDE * SIDE) as usize;
        let mut dt = DTree::new(N);
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    dt.insert_edge(u, u + 1);
                }
                if r + 1 < SIDE {
                    dt.insert_edge(u, u + SIDE);
                }
            }
        }
        let u = 32 * SIDE + 32;
        let v = u + 1;
        bencher.bench_local(|| {
            dt.delete_edge(u, v);
            let c1 = dt.connected(0, N as u32 - 1);
            dt.insert_edge(u, v);
            let c2 = dt.connected(0, N as u32 - 1);
            black_box((c1, c2))
        });
    }

    #[divan::bench]
    fn mesh_4096_cycle_edit_baseline_dfs_rebuild(bencher: Bencher) {
        const SIDE: u32 = 64;
        const N: usize = (SIDE * SIDE) as usize;
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); N];
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    adj[u as usize].push(u + 1);
                    adj[u as usize + 1].push(u);
                }
                if r + 1 < SIDE {
                    adj[u as usize].push(u + SIDE);
                    adj[(u + SIDE) as usize].push(u);
                }
            }
        }
        let u = 32 * SIDE + 32;
        let v = u + 1;
        let mut roots = vec![u32::MAX; N];
        let mut stack = Vec::with_capacity(N);
        bencher.bench_local(|| {
            adj[u as usize].retain(|&x| x != v);
            adj[v as usize].retain(|&x| x != u);
            roots.fill(u32::MAX);
            roots[0] = 0;
            stack.push(0);
            while let Some(x) = stack.pop() {
                for &y in &adj[x as usize] {
                    if roots[y as usize] == u32::MAX {
                        roots[y as usize] = 0;
                        stack.push(y);
                    }
                }
            }
            let c1 = roots[N - 1] == 0;
            adj[u as usize].push(v);
            adj[v as usize].push(u);
            roots.fill(u32::MAX);
            roots[0] = 0;
            stack.push(0);
            while let Some(x) = stack.pop() {
                for &y in &adj[x as usize] {
                    if roots[y as usize] == u32::MAX {
                        roots[y as usize] = 0;
                        stack.push(y);
                    }
                }
            }
            let c2 = roots[N - 1] == 0;
            black_box((c1, c2))
        });
    }

    // ---- Workload C: factory 4096 (4,096 cols, 1,048,576 sinks: generator off/on + 1 debit) ----

    #[divan::bench]
    fn factory_4096_gen_off_on_mouklib_dropin(bencher: Bencher) {
        const SIDE: u32 = 64;
        const COLS: usize = (SIDE * SIDE) as usize; // 4,096 columns = 1,048,576 sinks (256/col)
        let mut weights = vec![PowerAgg::default(); COLS];
        weights[0].supply = 2_097_152;
        weights[COLS - 1].active_sinks = 1; // 1 hungry far sink among 1,048,576 sinks!
        let mut g = DynamicGraph::with_weights(weights);
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    g.insert_edge(u, u + 1);
                }
                if r + 1 < SIDE {
                    g.insert_edge(u, u + SIDE);
                }
            }
        }
        // CoW column balance directory (4,096 columns, 256 sinks/page)
        let mut balances: CowBTreeMap<u32, Arc<Vec<(u32, u32)>>> = CowBTreeMap::new();
        for col in 0..COLS as u32 {
            let page: Vec<(u32, u32)> = (0..256u32).map(|i| (col * 256 + i, 128)).collect();
            balances.insert(col, Arc::new(page));
        }
        let mut active_cols = Vec::with_capacity(16);

        bencher.bench_local(|| {
            // Retain tick snapshot (as in split-world Power::clone)
            let snap = balances.clone();

            // 1. Source OFF: only O(log 4096) vertex weight update!
            g.mutate_weight(0, |w| w.supply = 0);
            let off_supply = g.component_aggregate(0).supply;

            // 2. Source ON: O(log 4096) vertex weight update + O(k log(V/k)) sparse wakeup of ONLY hungry column!
            g.mutate_weight(0, |w| w.supply = 2_097_152);
            let on_agg = g.component_aggregate(0).clone();
            active_cols.clear();
            if on_agg.supply > 0 && on_agg.active_sinks > 0 {
                g.for_each_matching(0, |m| m.active_sinks > 0, |col, _| active_cols.push(col));
            }
            // Charge the 1 hungry sink on the CoW balance directory (path-copies 3 nodes, NOT 4,096 cols!)
            for &col in &active_cols {
                if let Some(page_arc) = balances.get_mut(&col) {
                    let page = Arc::make_mut(page_arc);
                    page[255].1 = 128;
                }
            }
            black_box((off_supply, on_agg, active_cols.len(), snap))
        });
    }

    #[divan::bench]
    fn factory_4096_gen_off_on_baseline_00300fd5(bencher: Bencher) {
        const SIDE: u32 = 64;
        const COLS: usize = (SIDE * SIDE) as usize;
        const SINKS_PER_COL: usize = 256;
        // Faithful mirror of Grid::rebuild + Arc<BTreeMap<Column, Arc<Charges>>> in 00300fd5:
        // Dismantling & re-DFS'ing all 4,096 groups + re-indexing & sorting 1,048,576 sinks!
        let mut adj: Vec<Vec<u32>> = vec![Vec::new(); COLS];
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    adj[u as usize].push(u + 1);
                    adj[u as usize + 1].push(u);
                }
                if r + 1 < SIDE {
                    adj[u as usize].push(u + SIDE);
                    adj[(u + SIDE) as usize].push(u);
                }
            }
        }
        let mut group_sinks: Vec<Vec<u32>> = Vec::with_capacity(COLS);
        for col in 0..COLS as u32 {
            group_sinks.push((0..SINKS_PER_COL as u32).map(|i| col * 256 + i).collect());
        }
        type Page = Arc<Vec<(u32, u32)>>;
        let mut balances: Arc<BTreeMap<u32, Page>> = Arc::new(
            (0..COLS as u32)
                .map(|col| {
                    let page: Vec<(u32, u32)> = (0..256u32).map(|i| (col * 256 + i, 128)).collect();
                    (col, Arc::new(page))
                })
                .collect(),
        );
        let mut roots = F14ValueMap::<u32, u32>::with_capacity(COLS * (SINKS_PER_COL + 1));

        bencher.bench_local(|| {
            let snap = Arc::clone(&balances);
            // Mirrors `source off` + `source on`: full Grid::rebuild over 4,096 groups & 1M sinks!
            let mut total_sinks = 0usize;
            for supply in [0u64, 2_097_152] {
                roots.clear();
                let mut stack = vec![0u32];
                roots.insert(0, 0);
                let mut circuit_sinks = Vec::with_capacity(COLS * SINKS_PER_COL);
                while let Some(u) = stack.pop() {
                    for &spos in &group_sinks[u as usize] {
                        roots.insert(spos + 10_000, 0);
                        circuit_sinks.push(spos);
                    }
                    for &v in &adj[u as usize] {
                        if roots.insert(v, 0).is_none() {
                            stack.push(v);
                        }
                    }
                }
                if supply > 0 {
                    circuit_sinks.sort_unstable();
                    // Clone Arc<BTreeMap> directory on shared snapshot write
                    let map = Arc::make_mut(&mut balances);
                    let page = Arc::make_mut(map.get_mut(&(COLS as u32 - 1)).unwrap());
                    page[255].1 = 128;
                }
                total_sinks += circuit_sinks.len();
            }
            black_box((total_sinks, snap))
        });
    }
}

// ============================================================================
// 18. Persistent Copy-on-Write Ordered Maps (CowBTreeMap vs imbl vs Arc<BTreeMap>)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod persistent_cow_map {
    use super::*;
    use mouklib::cow_btree::CowBTreeMap;
    use std::sync::Arc;

    const N: u32 = 65_536;

    struct Fixtures {
        cow: CowBTreeMap<u32, u64>,
        imbl_map: imbl::OrdMap<u32, u64>,
        arc_std: Arc<BTreeMap<u32, u64>>,
        queries: Vec<u32>,
        sorted_batch: Vec<(u32, u64)>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut cow = CowBTreeMap::new();
        let mut imbl_map = imbl::OrdMap::new();
        let mut std_map = BTreeMap::new();
        for i in 0..N {
            cow.insert(i, i as u64 * 10);
            imbl_map.insert(i, i as u64 * 10);
            std_map.insert(i, i as u64 * 10);
        }
        let mut rng = Rng::new(7777);
        let queries = (0..10_000).map(|_| rng.next_u32() % N).collect();
        let sorted_batch = (0..256u32).map(|i| (i * 200, i as u64 + 999)).collect();
        Fixtures {
            cow,
            imbl_map,
            arc_std: Arc::new(std_map),
            queries,
            sorted_batch,
        }
    });

    #[divan::bench]
    fn shared_single_write_65k_mouklib_cow_btree(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let mut live = f.cow.clone(); // shared with f.cow!
            let old = live.insert(32_768, 42);
            black_box((live, old))
        });
    }

    #[divan::bench]
    fn shared_single_write_65k_imbl_ordmap(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let mut live = f.imbl_map.clone();
            let old = live.insert(32_768, 42);
            black_box((live, old))
        });
    }

    #[divan::bench]
    fn shared_single_write_65k_arc_std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let mut live = Arc::clone(&f.arc_std);
            let old = Arc::make_mut(&mut live).insert(32_768, 42);
            black_box((live, old))
        });
    }

    #[divan::bench]
    fn shared_batch_256_sorted_mouklib_cow_batch(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(256u32)).bench_local(|| {
            let mut live = f.cow.clone();
            live.update_sorted_batch(
                &f.sorted_batch,
                |&(k, _)| k,
                |v, &(_, nv)| *v = nv,
                |&(_, nv)| nv,
            );
            black_box(live)
        });
    }

    #[divan::bench]
    fn shared_batch_256_sorted_imbl_ordmap(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(256u32)).bench_local(|| {
            let mut live = f.imbl_map.clone();
            for &(k, v) in &f.sorted_batch {
                live.insert(k, v);
            }
            black_box(live)
        });
    }

    #[divan::bench]
    fn lookup_10k_in_65k_mouklib_cow_btree(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.queries.len()))
            .bench_local(|| {
                let mut sum = 0u64;
                for &q in &f.queries {
                    if let Some(&v) = f.cow.get(&q) {
                        sum = sum.wrapping_add(v);
                    }
                }
                black_box(sum)
            });
    }

    #[divan::bench]
    fn lookup_10k_in_65k_imbl_ordmap(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.queries.len()))
            .bench_local(|| {
                let mut sum = 0u64;
                for &q in &f.queries {
                    if let Some(&v) = f.imbl_map.get(&q) {
                        sum = sum.wrapping_add(v);
                    }
                }
                black_box(sum)
            });
    }

    #[divan::bench]
    fn lookup_10k_in_65k_std_btreemap(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.queries.len()))
            .bench_local(|| {
                let mut sum = 0u64;
                for &q in &f.queries {
                    if let Some(&v) = f.arc_std.get(&q) {
                        sum = sum.wrapping_add(v);
                    }
                }
                black_box(sum)
            });
    }
}

// ============================================================================
// 19. UFO Dynamic Trees (2025 Unbounded Fan-Out Trees: Path, Subtree, Hub, Nearest)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod ufo_dynamic_tree {
    use super::*;
    use mouklib::ufo_tree::{MinU64, SumU64, UfoForest};

    const N: usize = 32_768;

    struct Fixtures {
        path_tree: UfoForest<MinU64>,
        path_weights: Vec<u64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(8888);
        let path_weights: Vec<u64> = (0..N).map(|_| 100 + (rng.next_u64() % 10_000)).collect();
        let mut path_tree =
            UfoForest::with_weights(path_weights.iter().map(|&w| MinU64(w)).collect());
        let batch: Vec<(u32, u32, MinU64)> = (0..(N - 1) as u32)
            .map(|i| (i, i + 1, MinU64(50 + (rng.next_u64() % 10_000))))
            .collect();
        path_tree.link_batch(&batch);
        path_tree.set_marked(1_000, true);
        path_tree.set_marked(31_000, true);
        Fixtures {
            path_tree,
            path_weights,
        }
    });

    #[divan::bench]
    fn path_bottleneck_32k_mouklib_ufo(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let a = f.path_tree.path_aggregate(10, 32_700);
            let b = f.path_tree.nearest_marked(16_000);
            let c = f.path_tree.lca(500, 30_000, 16_000);
            black_box((a, b, c))
        });
    }

    #[divan::bench]
    fn path_bottleneck_32k_linear_scan_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let mut min_w = u64::MAX;
            for &w in &f.path_weights[10..=32_700] {
                min_w = min_w.min(w);
            }
            black_box(min_w)
        });
    }

    #[divan::bench]
    fn hub_10k_leaf_cut_relink_mouklib_ufo(bencher: Bencher) {
        const LEAVES: u32 = 10_000;
        let mut star = UfoForest::with_weights(vec![SumU64(1); LEAVES as usize + 1]);
        let batch: Vec<(u32, u32, SumU64)> = (1..=LEAVES).map(|i| (0, i, SumU64(1))).collect();
        star.link_batch(&batch);
        star.set_marked(5_000, true);
        bencher.bench_local(|| {
            star.cut(0, 7_777);
            star.link_weighted(0, 7_777, SumU64(1));
            let near = star.nearest_marked(7_777);
            black_box(near)
        });
    }
}

// ============================================================================
// 20. Graph Kernels: Radix-Heap Dijkstra, Incremental DAG, SIMD Triangles
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod graph_kernels_sota {
    use super::*;
    use mouklib::graph::{CsrGraph, DynamicDag, bridges, dijkstra_radix};
    use petgraph::algo::{dijkstra as pg_dijkstra, is_cyclic_directed};
    use petgraph::graph::{DiGraph, NodeIndex};
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    struct Fixtures {
        csr_weighted: CsrGraph,
        pet_weighted: DiGraph<(), u64>,
        pet_nodes: Vec<NodeIndex>,
        csr_tri: CsrGraph,
        dag_edges: Vec<(u32, u32)>,
        dag_hints: Vec<u32>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        // 1. Weighted 160x160 2D grid + random shortcuts (25,600 vertices, ~128k directed edges)
        const SIDE: u32 = 160;
        const VN: usize = (SIDE * SIDE) as usize;
        let mut rng = Rng::new(9090);
        let mut w_edges = Vec::with_capacity(VN * 5);
        let mut pet_weighted = DiGraph::<(), u64>::with_capacity(VN, VN * 5);
        let pet_nodes: Vec<NodeIndex> = (0..VN).map(|_| pet_weighted.add_node(())).collect();
        for r in 0..SIDE {
            for c in 0..SIDE {
                let u = r * SIDE + c;
                if c + 1 < SIDE {
                    let v = u + 1;
                    let w1 = 1 + (rng.next_u64() % 1_000);
                    let w2 = 1 + (rng.next_u64() % 1_000);
                    w_edges.push((u, v, w1));
                    w_edges.push((v, u, w2));
                    pet_weighted.add_edge(pet_nodes[u as usize], pet_nodes[v as usize], w1);
                    pet_weighted.add_edge(pet_nodes[v as usize], pet_nodes[u as usize], w2);
                }
                if r + 1 < SIDE {
                    let v = u + SIDE;
                    let w1 = 1 + (rng.next_u64() % 1_000);
                    let w2 = 1 + (rng.next_u64() % 1_000);
                    w_edges.push((u, v, w1));
                    w_edges.push((v, u, w2));
                    pet_weighted.add_edge(pet_nodes[u as usize], pet_nodes[v as usize], w1);
                    pet_weighted.add_edge(pet_nodes[v as usize], pet_nodes[u as usize], w2);
                }
            }
        }
        for _ in 0..25_000 {
            let u = rng.next_u32() % (VN as u32);
            let v = rng.next_u32() % (VN as u32);
            if u != v {
                let w = 1 + (rng.next_u64() % 5_000);
                w_edges.push((u, v, w));
                pet_weighted.add_edge(pet_nodes[u as usize], pet_nodes[v as usize], w);
            }
        }
        let csr_weighted = CsrGraph::from_weighted_directed_edges(VN, &w_edges);

        // 2. Dense-ish clustered undirected graph for SIMD triangle counting (4,000 vertices, ~80k edges)
        const TN: u32 = 4_000;
        let mut tri_edges = Vec::with_capacity(80_000);
        for u in 0..TN {
            // Local cluster of 40 neighbors + random chords
            for off in 1..=20u32 {
                let v = (u + off) % TN;
                tri_edges.push((u, v));
            }
            for _ in 0..2 {
                let v = rng.next_u32() % TN;
                if u != v {
                    tri_edges.push((u, v));
                }
            }
        }
        let csr_tri = CsrGraph::from_undirected_edges(TN as usize, &tri_edges);

        // 3. Incremental DAG workload (500 vertices, 2,000 edges in randomized permutation)
        const DN: u32 = 500;
        let mut perm: Vec<u32> = (0..DN).collect();
        for i in (1..DN as usize).rev() {
            let j = (rng.next_u32() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let mut dag_edges = Vec::with_capacity(2_000);
        for _ in 0..2_000 {
            let a = (rng.next_u32() as usize) % (DN as usize - 1);
            let b = a + 1 + ((rng.next_u32() as usize) % (DN as usize - 1 - a));
            dag_edges.push((perm[a], perm[b]));
        }

        Fixtures {
            csr_weighted,
            pet_weighted,
            pet_nodes,
            csr_tri,
            dag_edges,
            dag_hints: perm,
        }
    });

    #[divan::bench]
    fn dijkstra_25k_mouklib_radix_heap(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let (dist, _) = dijkstra_radix(&f.csr_weighted, 0);
            black_box(dist[25_599])
        });
    }

    #[divan::bench]
    fn dijkstra_25k_std_binary_heap_csr(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let n = f.csr_weighted.num_vertices();
            let mut dist = vec![u64::MAX; n];
            dist[0] = 0;
            let mut heap = BinaryHeap::new();
            heap.push(Reverse((0u64, 0u32)));
            while let Some(Reverse((d, u))) = heap.pop() {
                if d > dist[u as usize] {
                    continue;
                }
                let nbrs = f.csr_weighted.neighbors(u);
                let ws = f.csr_weighted.edge_weights(u).unwrap();
                for (&v, &w) in nbrs.iter().zip(ws.iter()) {
                    let nd = d + w;
                    if nd < dist[v as usize] {
                        dist[v as usize] = nd;
                        heap.push(Reverse((nd, v)));
                    }
                }
            }
            black_box(dist[25_599])
        });
    }

    #[divan::bench]
    fn dijkstra_25k_petgraph(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let res = pg_dijkstra(&f.pet_weighted, f.pet_nodes[0], None, |e| *e.weight());
            black_box(res.get(&f.pet_nodes[25_599]).copied())
        });
    }

    #[divan::bench]
    fn incremental_dag_2k_edges_mouklib_cold(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.dag_edges.len()))
            .bench_local(|| {
                let mut dag = DynamicDag::new(500);
                for &(u, v) in &f.dag_edges {
                    let _ = dag.add_edge(u, v);
                }
                black_box(dag.num_edges())
            });
    }

    #[divan::bench]
    fn incremental_dag_2k_edges_mouklib_warm_hints(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.dag_edges.len()))
            .bench_local(|| {
                let mut dag = DynamicDag::with_order_hints(500, &f.dag_hints);
                for &(u, v) in &f.dag_edges {
                    let _ = dag.add_edge(u, v);
                }
                black_box(dag.num_edges())
            });
    }

    #[divan::bench]
    fn incremental_dag_2k_edges_petgraph_recheck(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.dag_edges.len()))
            .bench_local(|| {
                let mut g = DiGraph::<(), ()>::with_capacity(500, 2_000);
                let nodes: Vec<NodeIndex> = (0..500).map(|_| g.add_node(())).collect();
                for &(u, v) in &f.dag_edges {
                    let e = g.add_edge(nodes[u as usize], nodes[v as usize], ());
                    if is_cyclic_directed(&g) {
                        g.remove_edge(e);
                    }
                }
                black_box(g.edge_count())
            });
    }

    #[divan::bench]
    fn triangles_4k_mouklib_simd_csr(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| black_box(f.csr_tri.count_triangles()));
    }

    #[divan::bench]
    fn triangles_4k_scalar_merge_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| {
            let n = f.csr_tri.num_vertices();
            let mut tri = 0u64;
            for u in 0..n as u32 {
                let nu = f.csr_tri.neighbors(u);
                for &v in nu {
                    if v <= u {
                        continue;
                    }
                    let nv = f.csr_tri.neighbors(v);
                    // Classic scalar two-pointer intersection for w > v
                    let mut i = nu.partition_point(|&x| x <= v);
                    let mut j = nv.partition_point(|&x| x <= v);
                    while i < nu.len() && j < nv.len() {
                        if nu[i] == nv[j] {
                            tri += 1;
                            i += 1;
                            j += 1;
                        } else if nu[i] < nv[j] {
                            i += 1;
                        } else {
                            j += 1;
                        }
                    }
                }
            }
            black_box(tri)
        });
    }

    #[divan::bench]
    fn tarjan_bridges_4k_mouklib_iterative(bencher: Bencher) {
        let f = &*FIX;
        bencher.bench_local(|| black_box(bridges(&f.csr_tri).len()));
    }
}

// ============================================================================
// 20. v0.5.0: Zero-ULP SIMD Perlin Noise & Splines (`mouklib::noise`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod noise_perlin_and_splines_sota {
    use super::*;
    use mouklib::noise::{PerlinLayer, PerlinOctaveStack, spline_find_intervals_x16};

    struct Fixtures {
        layer: PerlinLayer,
        stack9: PerlinOctaveStack,
        knots: Vec<f32>,
        spline_qs: Vec<[f32; 16]>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(20_501);
        let make_layer = |r: &mut Rng| -> PerlinLayer {
            let mut perms: [u8; 256] = std::array::from_fn(|i| i as u8);
            for i in 0..256 {
                let j = i + ((r.next_u32() as usize) % (256 - i));
                perms.swap(i, j);
            }
            PerlinLayer::new(
                perms,
                (r.next_u32() as f64 / u32::MAX as f64) * 256.0,
                (r.next_u32() as f64 / u32::MAX as f64) * 256.0,
                (r.next_u32() as f64 / u32::MAX as f64) * 256.0,
            )
        };
        let layer = make_layer(&mut rng);
        let octaves: Vec<(PerlinLayer, f64, f32)> = (0..9)
            .map(|i| (make_layer(&mut rng), 2.0_f64.powi(-6 + i), 0.5_f32.powi(i)))
            .collect();
        let stack9 = PerlinOctaveStack::new(octaves);
        let knots: Vec<f32> = (0..24).map(|i| -1.2 + (i as f32) * 0.105).collect();
        let spline_qs: Vec<[f32; 16]> = (0..1_000)
            .map(|_| {
                std::array::from_fn(|_| -1.5 + (rng.next_u32() as f32 / u32::MAX as f32) * 3.0)
            })
            .collect();
        Fixtures {
            layer,
            stack9,
            knots,
            spline_qs,
        }
    });

    #[divan::bench]
    fn perlin_highfreq_64_mouklib_vbmi(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(64usize)).bench_local(|| {
            let mut sum = 0.0_f32;
            for b in 0..4 {
                let v =
                    f.layer
                        .sample_strip_x16(-100.0 + (b as f64) * 20.0, 1.25, 1.0, 13.7, -42.3);
                sum += v[0] + v[15];
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn perlin_highfreq_64_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(64usize)).bench_local(|| {
            let mut sum = 0.0_f32;
            for i in 0..64 {
                sum += f.layer.sample_3d(-100.0 + (i as f64) * 1.25, 13.7, -42.3);
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn perlin_lowfreq_64_mouklib_simd(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(64usize)).bench_local(|| {
            let mut sum = 0.0_f32;
            let step = 4.0 / 512.0;
            for b in 0..4 {
                let v = f.layer.sample_strip_x16(
                    -1.25 + (b as f64) * 16.0 * step,
                    step,
                    1.0,
                    0.35,
                    0.72,
                );
                sum += v[0] + v[15];
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn perlin_lowfreq_64_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(64usize)).bench_local(|| {
            let mut sum = 0.0_f32;
            let step = 4.0 / 512.0;
            for i in 0..64 {
                sum += f.layer.sample_3d(-1.25 + (i as f64) * step, 0.35, 0.72);
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn octave9_sheet_16x96_mouklib_vbmi(bencher: Bencher) {
        let f = &*FIX;
        let mut sheet = vec![[0.0_f32; 16]; 96];
        bencher
            .counter(ItemsCount::new(16 * 96usize))
            .bench_local(|| {
                f.stack9
                    .sample_3d_sheet_x16_y(-64.0, 4.0, -64.0, 8.0, 0.5, 128.25, &mut sheet);
                black_box(sheet[48][7])
            });
    }

    #[divan::bench]
    fn octave9_sheet_16x96_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        let mut sheet = vec![[0.0_f32; 16]; 96];
        bencher
            .counter(ItemsCount::new(16 * 96usize))
            .bench_local(|| {
                for (row, rslot) in sheet.iter_mut().enumerate() {
                    let y = (-64.0 + 8.0 * (row as f64)) * 0.5;
                    for (lane, slot) in rslot.iter_mut().enumerate() {
                        *slot = f.stack9.sample_3d(-64.0 + 4.0 * (lane as f64), y, 128.25);
                    }
                }
                black_box(sheet[48][7])
            });
    }

    #[divan::bench]
    fn spline_intervals_16k_mouklib_avx512(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.spline_qs.len() * 16))
            .bench_local(|| {
                let mut acc = 0i32;
                for q in &f.spline_qs {
                    let idx = spline_find_intervals_x16(&f.knots, q);
                    acc = acc.wrapping_add(idx[0]).wrapping_add(idx[15]);
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn spline_intervals_16k_binary_search_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.spline_qs.len() * 16))
            .bench_local(|| {
                let mut acc = 0isize;
                let locs = &f.knots;
                for q in &f.spline_qs {
                    for &x in q {
                        let mut lo = 0usize;
                        let mut len = locs.len();
                        while len > 0 {
                            let half = len >> 1;
                            let mid = lo + half;
                            if x < locs[mid] {
                                len = half;
                            } else {
                                lo = mid + 1;
                                len -= half + 1;
                            }
                        }
                        acc = acc.wrapping_add((lo as isize) - 1);
                    }
                }
                black_box(acc)
            });
    }
}

// ============================================================================
// 21. v0.5.0: SIGSPATIAL '23 SIMD SoA 7D Climate R-Tree (`mouklib::rtree`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod rtree_7d_climate_sota {
    use super::*;
    use mouklib::rtree::{HyperBox, RTreeCursor, SoaRTree};

    // Exact AoS scalar 19-way flat-arena R-Tree baseline (matching climate.rs).
    #[derive(Clone)]
    struct AosNode {
        min: [i64; 7],
        max: [i64; 7],
        is_leaf: bool,
        start_or_val: u32,
        len: u16,
    }

    struct AosRTree {
        nodes: Vec<AosNode>,
        root: u32,
    }

    impl AosRTree {
        fn build(entries: &[(HyperBox<7>, u32)]) -> Self {
            enum BN {
                Leaf([i64; 7], [i64; 7], u32),
                Branch([i64; 7], [i64; 7], Vec<BN>),
            }
            impl BN {
                fn mm(&self) -> (&[i64; 7], &[i64; 7]) {
                    match self {
                        BN::Leaf(a, b, _) | BN::Branch(a, b, _) => (a, b),
                    }
                }
            }
            fn union_mm(cs: &[BN]) -> ([i64; 7], [i64; 7]) {
                let (mut lo, mut hi) = (*cs[0].mm().0, *cs[0].mm().1);
                for c in &cs[1..] {
                    let (a, b) = c.mm();
                    for d in 0..7 {
                        lo[d] = lo[d].min(a[d]);
                        hi[d] = hi[d].max(b[d]);
                    }
                }
                (lo, hi)
            }
            fn sort_bn(ns: &mut [BN], primary: usize, use_abs: bool) {
                ns.sort_by(|a, b| {
                    let (al, ah) = a.mm();
                    let (bl, bh) = b.mm();
                    for o in 0..7 {
                        let d = (primary + o) % 7;
                        let ka = (al[d] + ah[d]) / 2;
                        let kb = (bl[d] + bh[d]) / 2;
                        let ord = if use_abs {
                            ka.abs().cmp(&kb.abs())
                        } else {
                            ka.cmp(&kb)
                        };
                        if ord != std::cmp::Ordering::Equal {
                            return ord;
                        }
                    }
                    std::cmp::Ordering::Equal
                });
            }
            fn rec(mut ns: Vec<BN>) -> BN {
                if ns.len() == 1 {
                    return ns.pop().unwrap();
                }
                if ns.len() <= 19 {
                    ns.sort_by_key(|n| {
                        let (l, h) = n.mm();
                        (0..7).map(|d| ((l[d] + h[d]) / 2).abs()).sum::<i64>()
                    });
                    let (lo, hi) = union_mm(&ns);
                    return BN::Branch(lo, hi, ns);
                }
                let mut bs = 1usize;
                while bs * 19 < ns.len() {
                    bs *= 19;
                }
                let mut best_cost = i64::MAX;
                let mut best_dim = 0;
                for dim in 0..7 {
                    sort_bn(&mut ns, dim, false);
                    let mut cost = 0i64;
                    for chunk in ns.chunks(bs) {
                        let (l, h) = union_mm(chunk);
                        cost += (0..7).map(|d| (h[d] - l[d]).abs()).sum::<i64>();
                    }
                    if cost < best_cost {
                        best_cost = cost;
                        best_dim = dim;
                    }
                }
                sort_bn(&mut ns, best_dim, false);
                let mut buckets = Vec::new();
                let mut it = ns.into_iter();
                loop {
                    let c: Vec<BN> = it.by_ref().take(bs).collect();
                    if c.is_empty() {
                        break;
                    }
                    let (l, h) = union_mm(&c);
                    buckets.push(BN::Branch(l, h, c));
                }
                sort_bn(&mut buckets, best_dim, true);
                let children: Vec<BN> = buckets
                    .into_iter()
                    .map(|b| match b {
                        BN::Branch(_, _, cs) => rec(cs),
                        leaf => leaf,
                    })
                    .collect();
                let (lo, hi) = union_mm(&children);
                BN::Branch(lo, hi, children)
            }
            fn flat(n: &BN, out: &mut Vec<AosNode>) -> u32 {
                match n {
                    BN::Leaf(lo, hi, v) => {
                        let idx = out.len() as u32;
                        out.push(AosNode {
                            min: *lo,
                            max: *hi,
                            is_leaf: true,
                            start_or_val: *v,
                            len: 0,
                        });
                        idx
                    }
                    BN::Branch(lo, hi, cs) => {
                        let start = out.len() as u32;
                        for _ in cs {
                            out.push(AosNode {
                                min: [0; 7],
                                max: [0; 7],
                                is_leaf: false,
                                start_or_val: 0,
                                len: 0,
                            });
                        }
                        for (i, c) in cs.iter().enumerate() {
                            let cidx = flat(c, out);
                            out[start as usize + i] = out[cidx as usize].clone();
                        }
                        let idx = out.len() as u32;
                        out.push(AosNode {
                            min: *lo,
                            max: *hi,
                            is_leaf: false,
                            start_or_val: start,
                            len: cs.len() as u16,
                        });
                        idx
                    }
                }
            }
            let leaves: Vec<BN> = entries
                .iter()
                .map(|&(b, v)| {
                    BN::Leaf(
                        std::array::from_fn(|d| b.min[d] as i64),
                        std::array::from_fn(|d| b.max[d] as i64),
                        v,
                    )
                })
                .collect();
            let r = rec(leaves);
            let mut nodes = Vec::with_capacity(entries.len() * 2);
            let root = flat(&r, &mut nodes);
            Self { nodes, root }
        }

        #[inline]
        fn dist_sq(n: &AosNode, q: &[i64; 7]) -> i64 {
            let mut sum = 0i64;
            for d in 0..7 {
                let a = q[d] - n.max[d];
                let delta = if a > 0 {
                    a
                } else {
                    let b = n.min[d] - q[d];
                    if b > 0 { b } else { 0 }
                };
                sum += delta * delta;
            }
            sum
        }

        fn search_node(&self, idx: u32, q: &[i64; 7], best_leaf: &mut u32, best_d: &mut i64) {
            let n = &self.nodes[idx as usize];
            let s = n.start_or_val as usize;
            let e = s + n.len as usize;
            for ci in s..e {
                let ch = &self.nodes[ci];
                let d = Self::dist_sq(ch, q);
                if d < *best_d {
                    if ch.is_leaf {
                        *best_d = d;
                        *best_leaf = ci as u32;
                    } else {
                        self.search_node(ci as u32, q, best_leaf, best_d);
                    }
                }
            }
        }

        #[inline]
        fn search(&self, q32: &[i32; 7], cursor: &mut Option<u32>) -> u32 {
            let q: [i64; 7] = std::array::from_fn(|d| q32[d] as i64);
            let mut best_leaf = u32::MAX;
            let mut best_d = i64::MAX;
            if let Some(ci) = *cursor {
                let d = Self::dist_sq(&self.nodes[ci as usize], &q);
                if d == 0 {
                    return self.nodes[ci as usize].start_or_val;
                }
                best_leaf = ci;
                best_d = d;
            }
            self.search_node(self.root, &q, &mut best_leaf, &mut best_d);
            *cursor = Some(best_leaf);
            self.nodes[best_leaf as usize].start_or_val
        }
    }

    struct Fixtures {
        soa16: SoaRTree<7, u32>,
        soa19: SoaRTree<7, u32>,
        aos19: AosRTree,
        rand_qs: Vec<[i32; 7]>,
        walk_qs: Vec<[i32; 7]>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(21_501);
        let mut entries = Vec::with_capacity(2_500);
        for i in 0..2_500u32 {
            let mut min = [0i32; 7];
            let mut max = [0i32; 7];
            for d in 0..6 {
                let a = ((rng.next_u32() % 30_001) as i32) - 15_000;
                min[d] = a;
                max[d] = (a + (rng.next_u32() % 4_500) as i32).min(20_000);
            }
            let off = ((rng.next_u32() % 2_000) as i32) - 1_000;
            min[6] = off;
            max[6] = off;
            entries.push((HyperBox::new(min, max), i));
        }
        let rand_qs: Vec<[i32; 7]> = (0..2_000)
            .map(|_| {
                let mut q = [0i32; 7];
                for slot in q.iter_mut().take(6) {
                    *slot = ((rng.next_u32() % 36_001) as i32) - 18_000;
                }
                q
            })
            .collect();
        let mut walk_qs = Vec::with_capacity(2_000);
        let mut cur = [0i32; 7];
        for _ in 0..2_000 {
            for slot in cur.iter_mut().take(6) {
                *slot = (*slot + ((rng.next_u32() % 1_201) as i32) - 600).clamp(-18_000, 18_000);
            }
            walk_qs.push(cur);
        }
        Fixtures {
            soa16: SoaRTree::build(&entries),
            soa19: SoaRTree::build_vanilla(&entries),
            aos19: AosRTree::build(&entries),
            rand_qs,
            walk_qs,
        }
    });

    #[divan::bench]
    fn rtree_7d_2k_random_mouklib_soa16(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.rand_qs.len()))
            .bench_local(|| {
                let mut acc = 0u32;
                for q in &f.rand_qs {
                    acc = acc.wrapping_add(f.soa16.search_once(q));
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn rtree_7d_2k_random_mouklib_soa19_vanilla(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.rand_qs.len()))
            .bench_local(|| {
                let mut acc = 0u32;
                for q in &f.rand_qs {
                    acc = acc.wrapping_add(f.soa19.search_once(q));
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn rtree_7d_2k_random_aos_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.rand_qs.len()))
            .bench_local(|| {
                let mut acc = 0u32;
                for q in &f.rand_qs {
                    let mut c = None;
                    acc = acc.wrapping_add(f.aos19.search(q, &mut c));
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn rtree_7d_2k_coherent_mouklib_soa19_cursor(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.walk_qs.len()))
            .bench_local(|| {
                let mut acc = 0u32;
                let mut cur = RTreeCursor::new();
                for q in &f.walk_qs {
                    acc = acc.wrapping_add(f.soa19.search(q, &mut cur));
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn rtree_7d_2k_coherent_aos_scalar_cursor(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.walk_qs.len()))
            .bench_local(|| {
                let mut acc = 0u32;
                let mut cur = None;
                for q in &f.walk_qs {
                    acc = acc.wrapping_add(f.aos19.search(q, &mut cur));
                }
                black_box(acc)
            });
    }
}

// ============================================================================
// 22. v0.5.0: SIMD Voxel Lighting, Nibbles & 3D Voronoi (`mouklib::voxel`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod voxel_light_and_voronoi_sota {
    use super::*;
    use divan::counter::BytesCount;
    use mouklib::voxel::{
        collect_sky_boundary_x, pack_nibbles_u8, sky_sweep_row_u8, voronoi_3d_nearest3,
    };

    const ROW_W: usize = 544; // 34 chunks wide (Overworld tile + halo)
    const ROWS: usize = 64;

    struct Fixtures {
        damp: Vec<u8>,
        sky: Vec<u8>,
        nib_src: Vec<u8>,
        vx: Vec<[i32; 12]>,
        vy: Vec<[i32; 12]>,
        vz: Vec<[i32; 12]>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(22_501);
        let damp: Vec<u8> = (0..ROW_W * ROWS)
            .map(|i| {
                if (i / ROW_W) > 50 && rng.next_u32().is_multiple_of(4) {
                    15
                } else if rng.next_u32().is_multiple_of(32) {
                    1
                } else {
                    0
                }
            })
            .collect();
        let sky: Vec<u8> = (0..ROW_W * ROWS)
            .map(|i| if damp[i] == 15 { 0 } else { 15 })
            .collect();
        let nib_src: Vec<u8> = (0..4096 * 64)
            .map(|_| (rng.next_u32() & 15) as u8)
            .collect();
        let mut vx = Vec::with_capacity(4_096);
        let mut vy = Vec::with_capacity(4_096);
        let mut vz = Vec::with_capacity(4_096);
        for _ in 0..4_096 {
            vx.push(std::array::from_fn(|_| ((rng.next_u32() % 48) as i32) - 24));
            vy.push(std::array::from_fn(|_| ((rng.next_u32() % 32) as i32) - 16));
            vz.push(std::array::from_fn(|_| ((rng.next_u32() % 48) as i32) - 24));
        }
        Fixtures {
            damp,
            sky,
            nib_src,
            vx,
            vy,
            vz,
        }
    });

    #[divan::bench]
    fn sky_sweep_34k_mouklib_avx512bw(bencher: Bencher) {
        let f = &*FIX;
        let mut sky_out = vec![0u8; ROW_W * ROWS];
        let mut lvl = vec![15u8; ROW_W];
        let mut flr = vec![256u16; ROW_W];
        bencher
            .counter(BytesCount::new(ROW_W * ROWS))
            .bench_local(|| {
                lvl.fill(15);
                let mut alive = 0usize;
                for r in 0..ROWS {
                    let off = r * ROW_W;
                    if sky_sweep_row_u8(
                        &f.damp[off..off + ROW_W],
                        &mut sky_out[off..off + ROW_W],
                        &mut lvl,
                        &mut flr,
                        (ROWS - r) as u16,
                    ) {
                        alive += 1;
                    }
                }
                black_box(alive)
            });
    }

    #[divan::bench]
    fn sky_sweep_34k_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        let mut sky_out = vec![0u8; ROW_W * ROWS];
        let mut lvl = vec![15u8; ROW_W];
        let mut flr = vec![256u16; ROW_W];
        bencher
            .counter(BytesCount::new(ROW_W * ROWS))
            .bench_local(|| {
                lvl.fill(15);
                let mut alive = 0usize;
                for r in 0..ROWS {
                    let off = r * ROW_W;
                    let damp_row = &f.damp[off..off + ROW_W];
                    let sky_row = &mut sky_out[off..off + ROW_W];
                    let y_u16 = (ROWS - r) as u16;
                    let mut row_a = false;
                    for x in 0..ROW_W {
                        let l = lvl[x];
                        if l == 0 {
                            continue;
                        }
                        let d = damp_row[x];
                        if d >= 15 {
                            lvl[x] = 0;
                            continue;
                        }
                        let next = l.saturating_sub(d);
                        lvl[x] = next;
                        if next != 0 {
                            sky_row[x] = next;
                            flr[x] = y_u16;
                            row_a = true;
                        }
                    }
                    if row_a {
                        alive += 1;
                    }
                }
                black_box(alive)
            });
    }

    #[divan::bench]
    fn sky_boundary_34k_mouklib_avx512bw(bencher: Bencher) {
        let f = &*FIX;
        let mut seeds = Vec::with_capacity(1024);
        bencher
            .counter(BytesCount::new(ROW_W * (ROWS - 2)))
            .bench_local(|| {
                seeds.clear();
                for r in 1..(ROWS - 1) {
                    let p = (r - 1) * ROW_W;
                    let c = r * ROW_W;
                    let n = (r + 1) * ROW_W;
                    collect_sky_boundary_x(
                        &f.sky[c..c + ROW_W],
                        &f.damp[c..c + ROW_W],
                        Some((&f.sky[p..p + ROW_W], &f.damp[p..p + ROW_W])),
                        Some((&f.sky[n..n + ROW_W], &f.damp[n..n + ROW_W])),
                        &mut seeds,
                    );
                }
                black_box(seeds.len())
            });
    }

    #[divan::bench]
    fn sky_boundary_34k_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        let mut seeds = Vec::with_capacity(1024);
        bencher
            .counter(BytesCount::new(ROW_W * (ROWS - 2)))
            .bench_local(|| {
                seeds.clear();
                for r in 1..(ROWS - 1) {
                    let p = (r - 1) * ROW_W;
                    let c = r * ROW_W;
                    let n = (r + 1) * ROW_W;
                    let cs = &f.sky[c..c + ROW_W];
                    let cd = &f.damp[c..c + ROW_W];
                    let ps = &f.sky[p..p + ROW_W];
                    let pd = &f.damp[p..p + ROW_W];
                    let ns = &f.sky[n..n + ROW_W];
                    let nd = &f.damp[n..n + ROW_W];
                    for x in 0..ROW_W {
                        let cur = cs[x];
                        if cur <= 1 {
                            continue;
                        }
                        let th = cur - 1;
                        let needs = (x > 0 && cs[x - 1] < th && cd[x - 1] < 15)
                            || (x + 1 < ROW_W && cs[x + 1] < th && cd[x + 1] < 15)
                            || (ps[x] < th && pd[x] < 15)
                            || (ns[x] < th && nd[x] < 15);
                        if needs {
                            seeds.push(x as u32);
                        }
                    }
                }
                black_box(seeds.len())
            });
    }

    #[divan::bench]
    fn pack_nibbles_256k_mouklib_avx512bw(bencher: Bencher) {
        let f = &*FIX;
        let mut dst = vec![0u8; f.nib_src.len() / 2];
        bencher
            .counter(BytesCount::new(f.nib_src.len()))
            .bench_local(|| black_box(pack_nibbles_u8(&f.nib_src, &mut dst)));
    }

    #[divan::bench]
    fn pack_nibbles_256k_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        let mut dst = vec![0u8; f.nib_src.len() / 2];
        bencher
            .counter(BytesCount::new(f.nib_src.len()))
            .bench_local(|| {
                let mut acc = 0u8;
                for (i, slot) in dst.iter_mut().enumerate() {
                    let b = (f.nib_src[2 * i] & 0x0F) | ((f.nib_src[2 * i + 1] & 0x0F) << 4);
                    *slot = b;
                    acc |= b;
                }
                black_box(acc != 0)
            });
    }

    #[divan::bench]
    fn voronoi12_top3_4k_mouklib_avx512(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.vx.len()))
            .bench_local(|| {
                let mut acc = 0i32;
                for i in 0..f.vx.len() {
                    let top = voronoi_3d_nearest3(0, 0, 0, &f.vx[i], &f.vy[i], &f.vz[i]);
                    acc = acc.wrapping_add(top[0].0 + top[1].0 + top[2].0);
                }
                black_box(acc)
            });
    }

    #[divan::bench]
    fn voronoi12_top3_4k_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.vx.len()))
            .bench_local(|| {
                let mut acc = 0i32;
                for i in 0..f.vx.len() {
                    let (mut d1, mut d2, mut d3) = (i32::MAX, i32::MAX, i32::MAX);
                    for s in 0..12 {
                        let dx = f.vx[i][s];
                        let dy = f.vy[i][s];
                        let dz = f.vz[i][s];
                        let d = dx * dx + dy * dy + dz * dz;
                        if d < d1 {
                            d3 = d2;
                            d2 = d1;
                            d1 = d;
                        } else if d < d2 {
                            d3 = d2;
                            d2 = d;
                        } else if d < d3 {
                            d3 = d;
                        }
                    }
                    acc = acc.wrapping_add(d1 + d2 + d3);
                }
                black_box(acc)
            });
    }
}

// ============================================================================
// 23. v0.5.0: SIMD 3D AABB Index & 16-Ary BVH (`mouklib::spatial`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod spatial_aabb_and_bvh_sota {
    use super::*;
    use mouklib::spatial::{Aabb3D, AabbIndex3D, Bvh3D};

    struct Fixtures {
        jigsaw_aos: Vec<Aabb3D>,
        jigsaw_soa: AabbIndex3D,
        jigsaw_qs: Vec<Aabb3D>,

        world_aos: Vec<(Aabb3D, u32)>,
        world_soa: AabbIndex3D,
        world_bvh: Bvh3D<u32>,
        world_qs: Vec<Aabb3D>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(23_501);
        let mut jigsaw_aos = Vec::with_capacity(256);
        let mut jigsaw_soa = AabbIndex3D::with_capacity(256);
        for _ in 0..256 {
            let x = ((rng.next_u32() % 512) as i32) - 256;
            let y = ((rng.next_u32() % 96) as i32) - 48;
            let z = ((rng.next_u32() % 512) as i32) - 256;
            let b = Aabb3D::new(x, y, z, x + 12, y + 10, z + 12);
            jigsaw_aos.push(b);
            jigsaw_soa.push(b);
        }
        let jigsaw_qs: Vec<Aabb3D> = (0..2_000)
            .map(|_| {
                let x = ((rng.next_u32() % 540) as i32) - 270;
                let y = ((rng.next_u32() % 96) as i32) - 48;
                let z = ((rng.next_u32() % 540) as i32) - 270;
                Aabb3D::new(x, y, z, x + 10, y + 8, z + 10)
            })
            .collect();

        let mut world_aos = Vec::with_capacity(2_000);
        let mut world_soa = AabbIndex3D::with_capacity(2_000);
        for i in 0..2_000u32 {
            let x = ((rng.next_u32() % 16_000) as i32) - 8_000;
            let y = ((rng.next_u32() % 256) as i32) - 64;
            let z = ((rng.next_u32() % 16_000) as i32) - 8_000;
            let b = Aabb3D::new(x, y, z, x + 48, y + 32, z + 48);
            world_aos.push((b, i));
            world_soa.push(b);
        }
        let world_bvh = Bvh3D::build(&world_aos);
        let world_qs: Vec<Aabb3D> = (0..2_000)
            .map(|_| {
                let x = ((rng.next_u32() % 16_000) as i32) - 8_000;
                let y = ((rng.next_u32() % 256) as i32) - 64;
                let z = ((rng.next_u32() % 16_000) as i32) - 8_000;
                Aabb3D::new(x, y, z, x + 64, y + 40, z + 64)
            })
            .collect();

        Fixtures {
            jigsaw_aos,
            jigsaw_soa,
            jigsaw_qs,
            world_aos,
            world_soa,
            world_bvh,
            world_qs,
        }
    });

    #[divan::bench]
    fn jigsaw_256_intersects_any_mouklib_soa_avx512(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.jigsaw_qs.len()))
            .bench_local(|| {
                let mut hits = 0usize;
                for &q in &f.jigsaw_qs {
                    hits += usize::from(f.jigsaw_soa.intersects_any(q));
                }
                black_box(hits)
            });
    }

    #[divan::bench]
    fn jigsaw_256_intersects_any_aos_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher
            .counter(ItemsCount::new(f.jigsaw_qs.len()))
            .bench_local(|| {
                let mut hits = 0usize;
                for &q in &f.jigsaw_qs {
                    hits += usize::from(f.jigsaw_aos.iter().any(|b| b.intersects(&q)));
                }
                black_box(hits)
            });
    }

    #[divan::bench]
    fn broadphase_2k_overlaps_mouklib_bvh16_avx512(bencher: Bencher) {
        let f = &*FIX;
        let mut out = Vec::with_capacity(64);
        bencher
            .counter(ItemsCount::new(f.world_qs.len()))
            .bench_local(|| {
                let mut total = 0usize;
                for &q in &f.world_qs {
                    out.clear();
                    f.world_bvh.query_overlaps(q, &mut out);
                    total += out.len();
                }
                black_box(total)
            });
    }

    #[divan::bench]
    fn broadphase_2k_overlaps_mouklib_soa_avx512(bencher: Bencher) {
        let f = &*FIX;
        let mut out = Vec::with_capacity(64);
        bencher
            .counter(ItemsCount::new(f.world_qs.len()))
            .bench_local(|| {
                let mut total = 0usize;
                for &q in &f.world_qs {
                    out.clear();
                    f.world_soa.query_overlaps(q, &mut out);
                    total += out.len();
                }
                black_box(total)
            });
    }

    #[divan::bench]
    fn broadphase_2k_overlaps_aos_scalar_baseline(bencher: Bencher) {
        let f = &*FIX;
        let mut out = Vec::with_capacity(64);
        bencher
            .counter(ItemsCount::new(f.world_qs.len()))
            .bench_local(|| {
                let mut total = 0usize;
                for &q in &f.world_qs {
                    out.clear();
                    for &(b, id) in &f.world_aos {
                        if b.intersects(&q) {
                            out.push(id);
                        }
                    }
                    total += out.len();
                }
                black_box(total)
            });
    }
}

// ============================================================================
// 24. v0.5.0: Hierarchical Timing Wheel (`mouklib::timing_wheel`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod timing_wheel_calendar_sota {
    use super::*;
    use mouklib::timing_wheel::TimingWheel;
    use std::collections::BTreeMap;

    const EVENTS: usize = 100_000;

    struct Fixtures {
        // (relative_delay, item_id) scheduled in batches as simulation time advances
        delays: Vec<u64>,
    }

    static FIX: LazyLock<Fixtures> = LazyLock::new(|| {
        let mut rng = Rng::new(24_501);
        let delays: Vec<u64> = (0..EVENTS)
            .map(|_| match rng.next_u32() % 10 {
                0..=6 => 1 + (rng.next_u64() % 60), // 70% short (fluid / redstone)
                7..=8 => 64 + (rng.next_u64() % 3_500), // 20% medium
                _ => 4_096 + (rng.next_u64() % 120_000), // 10% far
            })
            .collect();
        Fixtures { delays }
    });

    #[divan::bench]
    fn calendar_100k_mouklib_timing_wheel(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(EVENTS)).bench_local(|| {
            let mut wheel = TimingWheel::new(0);
            let mut due = Vec::with_capacity(64);
            let mut now = 0u64;
            let mut sum = 0u64;
            for (i, &d) in f.delays.iter().enumerate() {
                wheel.push(now + d, i as u64);
                if (i & 7) == 7 {
                    now += 1;
                    due.clear();
                    wheel.take_upto(now, &mut due);
                    for &x in &due {
                        sum = sum.wrapping_add(x);
                    }
                }
            }
            while wheel.pop_next_batch(&mut due).is_some() {
                for &x in &due {
                    sum = sum.wrapping_add(x);
                }
                due.clear();
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn calendar_100k_ring128_btreemap_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(EVENTS)).bench_local(|| {
            // Exact `settle.rs`-style 128-slot ring + BTreeMap overflow!
            const RING: usize = 128;
            let mut ring: [Vec<u64>; RING] = std::array::from_fn(|_| Vec::new());
            let mut overflow: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            let mut ring_base = 0u64;
            let mut due = Vec::with_capacity(64);
            let mut now = 0u64;
            let mut sum = 0u64;

            for (i, &d) in f.delays.iter().enumerate() {
                let tick = now + d;
                if tick >= ring_base && tick < ring_base + RING as u64 {
                    ring[(tick as usize) & (RING - 1)].push(i as u64);
                } else {
                    overflow.entry(tick).or_default().push(i as u64);
                }
                if (i & 7) == 7 {
                    now += 1;
                    due.clear();
                    while ring_base <= now {
                        due.append(&mut ring[(ring_base as usize) & (RING - 1)]);
                        ring_base += 1;
                    }
                    while let Some((&t, _)) = overflow.iter().next() {
                        if t > now {
                            break;
                        }
                        due.append(&mut overflow.remove(&t).unwrap());
                    }
                    for &x in &due {
                        sum = sum.wrapping_add(x);
                    }
                }
            }
            // Drain remainder
            for off in 0..RING as u64 {
                let t = ring_base + off;
                let s = &mut ring[(t as usize) & (RING - 1)];
                if !s.is_empty() {
                    overflow.entry(t).or_default().append(s);
                }
            }
            for (_, v) in overflow {
                for x in v {
                    sum = sum.wrapping_add(x);
                }
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn calendar_100k_std_btreemap_baseline(bencher: Bencher) {
        let f = &*FIX;
        bencher.counter(ItemsCount::new(EVENTS)).bench_local(|| {
            let mut map: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            let mut now = 0u64;
            let mut sum = 0u64;
            for (i, &d) in f.delays.iter().enumerate() {
                map.entry(now + d).or_default().push(i as u64);
                if (i & 7) == 7 {
                    now += 1;
                    while let Some((&t, _)) = map.iter().next() {
                        if t > now {
                            break;
                        }
                        for x in map.remove(&t).unwrap() {
                            sum = sum.wrapping_add(x);
                        }
                    }
                }
            }
            for (_, v) in map {
                for x in v {
                    sum = sum.wrapping_add(x);
                }
            }
            black_box(sum)
        });
    }
}

// ============================================================================
// 25. Counter-Based Philox4x64-10 (`mouklib::philox`)
// ============================================================================

#[divan::bench_group(sample_count = 100)]
mod philox_draws {
    use super::*;
    use mouklib::philox::Philox4x64;

    const RNG: Philox4x64 = Philox4x64::new([0x1234_5678_9abc_def0, 77]);

    /// One draw per cell of a 2-D field at one step, as a simulation asks for them.
    fn counters(n: usize) -> Vec<[u64; 4]> {
        (0..n as u64)
            .map(|i| [(i % 32) | ((i / 32) << 32), 3, 123_456, (1 << 32) | i])
            .collect()
    }

    /// All in L1, and 160 MiB of counters and results.
    const SIZES: [usize; 2] = [1_024, 4 << 20];

    #[divan::bench(args = SIZES)]
    fn words_mouklib_batched(bencher: Bencher, n: usize) {
        let (counters, mut out) = (counters(n), vec![0; n]);
        bencher.counter(ItemsCount::new(n)).bench_local(|| {
            RNG.first_words_into(&counters, &mut out);
            black_box(&mut out);
        });
    }

    /// Batches too short for a group of SIMD lanes.
    #[divan::bench(args = [1_024])]
    fn words_mouklib_batches_of_4(bencher: Bencher, n: usize) {
        let (counters, mut out) = (counters(n), vec![0; n]);
        bencher.counter(ItemsCount::new(n)).bench_local(|| {
            for (counters, out) in counters.chunks(4).zip(out.chunks_mut(4)) {
                RNG.first_words_into(counters, out);
            }
            black_box(&mut out);
        });
    }

    #[divan::bench(args = SIZES)]
    fn words_scalar_baseline(bencher: Bencher, n: usize) {
        let (counters, mut out) = (counters(n), vec![0; n]);
        bencher.counter(ItemsCount::new(n)).bench_local(|| {
            for (counter, out) in counters.iter().zip(&mut out) {
                *out = RNG.block(*counter)[0];
            }
            black_box(&mut out);
        });
    }

    #[divan::bench(args = [1_024])]
    fn blocks_mouklib_batched(bencher: Bencher, n: usize) {
        let (counters, mut out) = (counters(n), vec![[0; 4]; n]);
        bencher.counter(ItemsCount::new(n)).bench_local(|| {
            RNG.blocks_into(&counters, &mut out);
            black_box(&mut out);
        });
    }

    #[divan::bench(args = [1_024])]
    fn blocks_scalar_baseline(bencher: Bencher, n: usize) {
        let (counters, mut out) = (counters(n), vec![[0; 4]; n]);
        bencher.counter(ItemsCount::new(n)).bench_local(|| {
            for (counter, out) in counters.iter().zip(&mut out) {
                *out = RNG.block(*counter);
            }
            black_box(&mut out);
        });
    }
}

/// Lookups to make, a different part of them in each round. With one fixed set, the lines it
/// touches would be in L3 from the second round on, however large the table is.
struct Rounds<T> {
    asks: Vec<T>,
    per_round: usize,
    at: usize,
}
impl<T> Rounds<T> {
    const COUNT: usize = 40;

    fn new(per_round: usize, ask: impl FnMut() -> T) -> Self {
        Self {
            asks: std::iter::repeat_with(ask)
                .take(per_round * Self::COUNT)
                .collect(),
            per_round,
            at: 0,
        }
    }

    fn next(&mut self) -> &[T] {
        self.at = (self.at + 1) % Self::COUNT;
        &self.asks[self.at * self.per_round..][..self.per_round]
    }
}

// ============================================================================
// 26. Ordered 2-D Point Map (`mouklib::grid_map`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod grid_map_points {
    use super::*;
    use mouklib::grid_map::GridMap;

    type Point = (i32, i32);
    /// 80 bytes. The second word is 0, which the compiler does not know.
    type Val = [u64; 10];

    trait PointMap: Default {
        fn look(&self, key: Point) -> Option<&Val>;
        fn put(&mut self, key: Point, value: Val);
        fn take(&mut self, key: Point) -> Option<Val>;
    }
    /// Those that iterate in key order.
    trait Ordered: PointMap {
        fn sum(&self) -> u64;
    }

    impl PointMap for GridMap<Val> {
        fn look(&self, key: Point) -> Option<&Val> {
            self.get(key)
        }
        fn put(&mut self, key: Point, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: Point) -> Option<Val> {
            self.remove(key)
        }
    }
    impl Ordered for GridMap<Val> {
        fn sum(&self) -> u64 {
            self.iter().fold(0u64, |sum, ((x, _), v)| {
                sum.wrapping_add(v[0]).wrapping_add(x as u64)
            })
        }
    }
    impl PointMap for BTreeMap<Point, Val> {
        fn look(&self, key: Point) -> Option<&Val> {
            self.get(&key)
        }
        fn put(&mut self, key: Point, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: Point) -> Option<Val> {
            self.remove(&key)
        }
    }
    impl Ordered for BTreeMap<Point, Val> {
        fn sum(&self) -> u64 {
            self.iter().fold(0u64, |sum, ((x, _), v)| {
                sum.wrapping_add(v[0]).wrapping_add(*x as u64)
            })
        }
    }
    impl PointMap for F14ValueMap<Point, Val> {
        fn look(&self, key: Point) -> Option<&Val> {
            self.get(&key)
        }
        fn put(&mut self, key: Point, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: Point) -> Option<Val> {
            self.remove(&key)
        }
    }

    /// The keys around each centre: 21×21, a square of loaded cells around a player.
    const SIDE: i32 = 21;
    const PER_MAP: usize = (SIDE * SIDE) as usize;
    /// 144 KiB of values, within L2, and 140 MiB, beyond L3.
    const FEW: usize = 4;
    const MANY: usize = 4_096;
    const Q: usize = 50_000;

    /// `n` maps of 21×21 keys, inserted in random order, each somewhere else.
    fn small_maps<M: PointMap>(n: usize) -> (Vec<M>, Vec<Point>) {
        let mut rng = Rng::new(26_001);
        let mut maps: Vec<M> = (0..n).map(|_| M::default()).collect();
        let mut centres = Vec::new();
        for map in &mut maps {
            let low = (
                rng.next_u32() as i32 % 100_000,
                rng.next_u32() as i32 % 100_000,
            );
            let mut keys: Vec<Point> = (0..SIDE * SIDE)
                .map(|i| (low.0 + i / SIDE, low.1 + i % SIDE))
                .collect();
            for i in (1..keys.len()).rev() {
                keys.swap(i, rng.next_u64() as usize % (i + 1));
            }
            for key in keys {
                map.put(key, [rng.next_u64() >> 32, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
            centres.push(low);
        }
        (maps, centres)
    }

    fn asks(centres: &[Point]) -> Rounds<(usize, Point)> {
        let mut rng = Rng::new(26_002);
        Rounds::new(Q, || {
            let map = rng.next_u64() as usize % centres.len();
            let mut near = || (rng.next_u32() % SIDE as u32) as i32;
            (map, (centres[map].0 + near(), centres[map].1 + near()))
        })
    }

    /// Each lookup in a random map, once the one before it is answered.
    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>], consts = [FEW, MANY])]
    fn small_maps_lookup_in_turn<M: PointMap, const N: usize>(bencher: Bencher) {
        let (maps, centres) = small_maps::<M>(N);
        let mut asks = asks(&centres);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for (map, key) in asks.next() {
                let value = maps[map + zero].look(*key).expect("a held key");
                zero = value[1] as usize;
                sum += value[0];
            }
            black_box(sum)
        });
    }

    /// A 3×3 neighbourhood in a random map, once the one before it is answered.
    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>], consts = [FEW, MANY])]
    fn small_maps_lookup_3x3<M: PointMap, const N: usize>(bencher: Bencher) {
        let (maps, centres) = small_maps::<M>(N);
        let mut asks = asks(&centres);
        bencher.counter(ItemsCount::new(Q / 9 * 9)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for (map, key) in &asks.next()[..Q / 9] {
                let map = &maps[map + zero];
                for i in 0..9 {
                    if let Some(value) = map.look((key.0 + i / 3 - 1, key.1 + i % 3 - 1)) {
                        zero |= value[1] as usize;
                        sum += value[0];
                    }
                }
            }
            black_box(sum)
        });
    }

    /// The same lookups as `small_maps_lookup_in_turn`, known 16 ahead.
    #[divan::bench(consts = [FEW, MANY])]
    fn small_maps_lookup_prefetched<const N: usize>(bencher: Bencher) {
        let (maps, centres) = small_maps::<GridMap<Val>>(N);
        let mut asks = asks(&centres);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let mut sum = 0;
            for asks in asks.next().chunks(16) {
                for (map, _) in asks {
                    mouklib::prefetch::prefetch_value(&maps[*map]);
                }
                for (map, key) in asks {
                    maps[*map].prefetch(*key);
                }
                for (map, key) in asks {
                    maps[*map].prefetch_value(*key);
                }
                for (map, key) in asks {
                    sum += maps[*map].get(*key).expect("a held key")[0];
                }
            }
            black_box(sum)
        });
    }

    /// Every entry of each map in key order.
    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>], consts = [FEW, MANY])]
    fn small_maps_iterate<M: Ordered, const N: usize>(bencher: Bencher) {
        let (maps, _) = small_maps::<M>(N);
        bencher
            .counter(ItemsCount::new(N * PER_MAP))
            .bench_local(|| black_box(maps.iter().map(M::sum).fold(0, u64::wrapping_add)));
    }

    /// A square of keys that moves on: a row of 21 added, a row removed.
    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>], consts = [FEW, MANY])]
    fn small_maps_walk<M: PointMap, const N: usize>(bencher: Bencher) {
        let (mut maps, mut centres) = small_maps::<M>(N);
        let mut rng = Rng::new(26_003);
        const STEPS: usize = 500;
        bencher
            .counter(ItemsCount::new(2 * STEPS * SIDE as usize))
            .bench_local(|| {
                for _ in 0..STEPS {
                    let i = rng.next_u64() as usize % N;
                    let (map, low) = (&mut maps[i], &mut centres[i]);
                    for z in low.1..low.1 + SIDE {
                        map.put((low.0 + SIDE, z), [0; 10]);
                        black_box(map.take((low.0, z)));
                    }
                    low.0 += 1;
                }
            });
    }

    /// One map with a square of 1,400×1,400 keys: 150 MiB of values.
    const WIDE: i32 = 1_400;

    fn big_map<M: PointMap>() -> (M, Rounds<Point>) {
        let mut map = M::default();
        for x in 0..WIDE {
            for z in 0..WIDE {
                map.put((x, z), [(x ^ z) as u64, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            }
        }
        let mut rng = Rng::new(26_004);
        let mut at = || (rng.next_u32() % WIDE as u32) as i32;
        (map, Rounds::new(Q, || (at(), at())))
    }

    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>])]
    fn big_map_lookup_in_turn<M: PointMap>(bencher: Bencher) {
        let (map, mut asks) = big_map::<M>();
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for key in asks.next() {
                let value = map.look((key.0 + zero, key.1)).expect("a held key");
                zero = value[1] as i32;
                sum += value[0];
            }
            black_box(sum)
        });
    }

    #[divan::bench]
    fn big_map_lookup_batch_grid_map(bencher: Bencher) {
        let (map, mut asks) = big_map::<GridMap<Val>>();
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            map.get_batch_into(asks.next(), &mut out);
            black_box(out.iter().flatten().map(|v| v[0]).sum::<u64>())
        });
    }

    #[divan::bench]
    fn big_map_lookup_batch_f14(bencher: Bencher) {
        let (map, mut asks) = big_map::<F14ValueMap<Point, Val>>();
        let mut out = vec![None; Q];
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            map.get_batch_into(asks.next(), &mut out);
            black_box(out.iter().flatten().map(|v| v[0]).sum::<u64>())
        });
    }

    /// Keys all over the plane, each alone in its tile: what the type is not for.
    fn scattered(n: usize) -> Vec<Point> {
        let mut rng = Rng::new(26_005);
        (0..n)
            .map(|_| (rng.next_u32() as i32, rng.next_u32() as i32))
            .collect()
    }

    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>], consts = [1_000, 1_000_000])]
    fn scattered_lookup_in_turn<M: PointMap, const N: usize>(bencher: Bencher) {
        let keys = scattered(N);
        let mut map = M::default();
        for key in &keys {
            map.put(*key, [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        }
        let mut rng = Rng::new(26_006);
        let mut asks = Rounds::new(Q, || keys[rng.next_u64() as usize % N]);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for key in asks.next() {
                let value = map.look((key.0 + zero, key.1)).expect("a held key");
                zero = value[1] as i32;
                sum += value[0];
            }
            black_box(sum)
        });
    }

    #[divan::bench(types = [GridMap<Val>, BTreeMap<Point, Val>, F14ValueMap<Point, Val>], consts = [100_000])]
    fn scattered_build<M: PointMap, const N: usize>(bencher: Bencher) {
        let keys = scattered(N);
        bencher.counter(ItemsCount::new(N)).bench_local(|| {
            let mut map = M::default();
            for key in &keys {
                map.put(*key, [0; 10]);
            }
            map
        });
    }
}

// ============================================================================
// 27. Hash Map with Ordered Iteration & Warming (`mouklib::f14::F14OrderedMap`)
// ============================================================================

#[divan::bench_group(sample_count = 15)]
mod ordered_hash_map {
    use super::*;
    use mouklib::f14::F14OrderedMap;

    /// 256 bytes, all of which a use reads. The second word is 0.
    type Val = [u64; 32];

    trait Table: Default {
        fn look(&self, key: u64) -> Option<&Val>;
        fn put(&mut self, key: u64, value: Val);
        fn take(&mut self, key: u64) -> Option<Val>;
    }
    /// Those that iterate in key order.
    trait Ordered: Table {
        fn sum(&self) -> u64;
    }
    /// Those that can be told what comes next.
    trait Ahead: Table {
        fn ahead(&self, keys: &[u64]);
    }

    impl Table for F14OrderedMap<u64, Val> {
        fn look(&self, key: u64) -> Option<&Val> {
            self.get(&key)
        }
        fn put(&mut self, key: u64, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: u64) -> Option<Val> {
            self.remove(&key)
        }
    }
    impl Ordered for F14OrderedMap<u64, Val> {
        fn sum(&self) -> u64 {
            self.iter().fold(0, |sum, (k, v)| sum ^ k ^ v[0])
        }
    }
    impl Ahead for F14OrderedMap<u64, Val> {
        fn ahead(&self, keys: &[u64]) {
            self.warm(keys, |_, _| {});
        }
    }
    impl Table for BTreeMap<u64, Val> {
        fn look(&self, key: u64) -> Option<&Val> {
            self.get(&key)
        }
        fn put(&mut self, key: u64, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: u64) -> Option<Val> {
            self.remove(&key)
        }
    }
    impl Ordered for BTreeMap<u64, Val> {
        fn sum(&self) -> u64 {
            self.iter().fold(0, |sum, (k, v)| sum ^ k ^ v[0])
        }
    }
    impl Table for F14ValueMap<u64, Val> {
        fn look(&self, key: u64) -> Option<&Val> {
            self.get(&key)
        }
        fn put(&mut self, key: u64, value: Val) {
            self.insert(key, value);
        }
        fn take(&mut self, key: u64) -> Option<Val> {
            self.remove(&key)
        }
    }
    impl Ahead for F14ValueMap<u64, Val> {
        fn ahead(&self, keys: &[u64]) {
            let mut out = [None; 16];
            self.get_batch_into(keys, &mut out[..keys.len()]);
            black_box(&out);
        }
    }

    /// 256 KiB of values, within L2, and 256 MiB, beyond L3.
    const SIZES: [usize; 2] = [1_000, 1_000_000];
    const Q: usize = 48_000;

    fn table<T: Table>(n: usize) -> (T, Rounds<u64>) {
        let mut rng = Rng::new(27_001);
        let keys: Vec<u64> = (0..n).map(|_| rng.next_u64()).collect();
        let mut table = T::default();
        for key in &keys {
            let mut value = [*key; 32];
            value[1] = 0;
            table.put(*key, value);
        }
        let asks = Rounds::new(Q, || keys[rng.next_u64() as usize % n]);
        (table, asks)
    }

    /// A use of a value reads one word of each of its lines.
    fn read(value: &Val) -> u64 {
        value[0] ^ value[8] ^ value[16] ^ value[24]
    }

    #[divan::bench(types = [F14OrderedMap<u64, Val>, BTreeMap<u64, Val>, F14ValueMap<u64, Val>], args = SIZES)]
    fn lookup_in_turn<T: Table>(bencher: Bencher, n: usize) {
        let (table, mut asks) = table::<T>(n);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for key in asks.next() {
                let value = table.look(key ^ zero).expect("a held key");
                zero = value[1];
                sum ^= read(value);
            }
            black_box(sum)
        });
    }

    /// The same lookups, each still after the one before it, but announced 16 at a time.
    #[divan::bench(types = [F14OrderedMap<u64, Val>, F14ValueMap<u64, Val>], args = SIZES)]
    fn lookup_announced_by_16<T: Ahead>(bencher: Bencher, n: usize) {
        announced::<T, 16>(bencher, n);
    }

    #[divan::bench(types = [F14OrderedMap<u64, Val>, F14ValueMap<u64, Val>], args = SIZES)]
    fn lookup_announced_by_6<T: Ahead>(bencher: Bencher, n: usize) {
        announced::<T, 6>(bencher, n);
    }

    fn announced<T: Ahead, const GROUP: usize>(bencher: Bencher, n: usize) {
        let (table, mut asks) = table::<T>(n);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            let (mut sum, mut zero) = (0, 0);
            for keys in asks.next().chunks(GROUP) {
                table.ahead(keys);
                for key in keys {
                    let value = table.look(key ^ zero).expect("a held key");
                    zero = value[1];
                    sum ^= read(value);
                }
            }
            black_box(sum)
        });
    }

    #[divan::bench(types = [F14OrderedMap<u64, Val>, BTreeMap<u64, Val>], args = SIZES)]
    fn iterate_in_key_order<T: Ordered>(bencher: Bencher, n: usize) {
        let (table, _) = table::<T>(n);
        bencher
            .counter(ItemsCount::new(n))
            .bench_local(|| black_box(table.sum()));
    }

    /// As above, after `F14OrderedMap::sort`.
    #[divan::bench(args = SIZES)]
    fn iterate_in_key_order_sorted_f14(bencher: Bencher, n: usize) {
        let (mut table, _) = table::<F14OrderedMap<u64, Val>>(n);
        table.sort();
        bencher
            .counter(ItemsCount::new(n))
            .bench_local(|| black_box(table.sum()));
    }

    /// Entries leave and come back.
    #[divan::bench(types = [F14OrderedMap<u64, Val>, BTreeMap<u64, Val>, F14ValueMap<u64, Val>], args = SIZES)]
    fn remove_and_insert<T: Table>(bencher: Bencher, n: usize) {
        let (mut table, mut asks) = table::<T>(n);
        bencher.counter(ItemsCount::new(Q)).bench_local(|| {
            for key in asks.next() {
                let value = table.take(*key).expect("a held key");
                table.put(*key, value);
            }
        });
    }
}
