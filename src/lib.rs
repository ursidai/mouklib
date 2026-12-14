//! # `mouklib`
//!
//! **Algorithmically optimal native Rust data structures, streaming statistical sketches,
//! and AVX-512/AVX2 processing kernels** — crafted to go beyond `std`, Meta's `folly`, and
//! Google's `abseil` with 2020–2025 systems and algorithmic breakthroughs.
//!
//! Automatic runtime **AVX-512F + AVX-512BW → AVX2 → SSE2 / BMI2 → Portable Scalar**
//! dispatch on stable Rust (Edition 2024, MSRV 1.89).
//!
//! ## Complete Module Guide (22 High-Performance Modules)
//!
//! ### Core Containers, Concurrency & Latency Hiding
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`amac`] | [`amac::AmacJob`], [`amac::run_amac`] | Zero-alloc **AMAC** (VLDB '15) hiding DRAM latency across 16 concurrent prefetched chains |
//! | [`f14`] | [`f14::F14ValueMap`], [`f14::F14VectorMap`], [`f14::F14Set`] | **Split-Header F14**: zero tombstones (beats `hashbrown` on churn), dense vector scans, dTLB-friendly headers |
//! | [`elastic`] | [`elastic::ElasticHashMap`] | **Elastic Hashing (Jan 2025)**: $O(1)$ amortized probes at **95%+ load** with zero element reordering |
//! | [`concurrent`] | [`concurrent::ConcurrentF14U64Map`], [`concurrent::ShardedF14Map`] | **Zero-RMW Optimistic Seqlock F14**: flat multi-core read scaling (**3.65× faster than `scc::HashMap`** at 8 threads) |
//! | [`cache`] | [`cache::SieveCache`] | **NSDI '24 SIEVE** on F14 + flat slab: immutable `&self` hits, **1.6×–1.8× faster** than `lru` & `quick_cache` |
//!
//! ### Ordered, Learned, Succinct & Prefix Indexes
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`stree`] | [`stree::STreeU32`], [`stree::STreeU64`], [`stree::STreeMapU32`] | 64-byte cache-line **AVX-512 Static B+ Tree** (**4.1× faster than `bbtree::get_many`**, **11.5× faster than `std`**) |
//! | [`pgm`] | [`pgm::PgmIndex`] | **VLDB '20 Optimal Learned PGM-Index**: **2.2 KiB total index for 1M keys** (3,750× smaller than data) + AVX-512 scan |
//! | [`bit_trie`] | [`bit_trie::BitTrie64`] | 64-ary hardware **van Emde Boas Tree**: $O(1)$ `succ`/`pred` (**55× faster than `bbtree`**, **8× faster `contains` than `roaring`**) |
//! | [`elias_fano`] | [`elias_fano::EliasFano`] | **Succinct Monotone Sequence**: **8.5× smaller than `Vec<u64>`** with BMI2 `pdep` $O(1)$ `get` & `next_geq` |
//! | [`art`] | [`art::ArtMap`], [`art::ArtIter`] | Tagged-pointer optimistic **Adaptive Radix Tree** (64B `Node4`, SSE2 `Node16`, single-alloc leaves, zero-alloc `range`/`iter`/`prefix_iter`; **4.4×–5.7× faster than `std::BTreeMap`**, **1.8×–2.4× faster than `blart`**) |
//!
//! ### Streaming Statistics, Quantiles, Cardinality & Sampling
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`tdigest`] | [`tdigest::TDigest`] | Folly-grade buffered Merging **T-Digest** ($O(N)$ radix-sorted compression, extreme tail precision, **1.4× faster than `tdigest`**) |
//! | [`uddsketch`] | [`uddsketch::UddSketch`] | **IEEE Access '20 UDDSketch**: strict bounded bucket memory + **provable worst-case relative value error** across +/- ranges |
//! | [`kll`] | [`kll::KllSketch`] | **FOCS '16 KLL Sketch**: space-optimal, distribution-free **provable rank-error quantiles** for any `Ord + Clone` type |
//! | [`ultraloglog`] | [`ultraloglog::UltraLogLog`] | **VLDB '24 UltraLogLog** ($d=2$): **28% smaller than HyperLogLog** + Cramér–Rao optimal MLE (≤ 1% error in 4 KiB) |
//! | [`exp_histogram`] | [`exp_histogram::ExponentialHistogram`] | **DGIM Exponential Histogram**: sliding-window counting & weighted sums within $\varepsilon$ error in $O(\frac{1}{\varepsilon}\log^2(\varepsilon W))$ space |
//! | [`heavy_hitters`] | [`heavy_hitters::WeightedHeavyHitters`] | **Weighted Space-Saving Top-$k$** backed by F14 + indexed min-heap: zero false negatives, mergeable, exact bounds |
//! | [`count_min`] | [`count_min::CountMinCu`] | **Conservative-Update Count-Min Sketch**: 5×–10× lower error than classic CMS, mergeable, inner-product estimation |
//! | [`alias_table`] | [`alias_table::AliasTable`] | **Walker–Vose Alias Table**: $O(n)$ build, **branchless $O(1)$ exact weighted discrete sampling** (~2 ns/sample) |
//!
//! ### Probabilistic Filters & SIMD Processing Kernels
//! | Module | Key Types / Functions | Where It Shines |
//! |---|---|---|
//! | [`filter`] | [`filter::BlockedSimdBloom`], [`filter::BinaryFuse8`], [`filter::BinaryFuse16`] | Single-cache-line AVX2 Bloom (**7.46× faster than `fastbloom`**) + ~9-bit/key Binary Fuse (beats `xorf`) |
//! | [`ops`] | `filter_*`, `partition_u32`, `intersect_sorted_*`, `radix_sort_*`, `prefix_sum_*` | AVX-512 `VPCOMPRESSD/Q` (**34.7× faster filter at 51 GB/s**), 3-pass 11-11-10 radix sort (**beats `radsort`**), AVX-512 prefix scan |
//! | [`hash`] | [`hash::DefaultBuildHasher`], [`hash::FastHasher`], [`hash::mix64`] | **Zero-dep built-in default hasher**: single-`mum` integers + 4-lane parallel `mum` + runtime VAES/AES-NI (**75 GB/s**, beats `foldhash`, `rapidhash`, & `xxh3`) |
//! | [`prefetch`] | [`prefetch::prefetch_read_l1`], [`prefetch::CacheAligned`] | Cross-platform software prefetching & 64-byte alignment |
//!
//! ## Quick Example
//! ```
//! use mouklib::{
//!     f14::F14ValueMap,
//!     stree::STreeU32,
//!     uddsketch::UddSketch,
//!     ultraloglog::UltraLogLog,
//!     ops,
//! };
//!
//! // Fast zero-tombstone map
//! let mut map = F14ValueMap::new();
//! map.insert("latency_ms", 42u64);
//! assert_eq!(map.get(&"latency_ms"), Some(&42));
//!
//! // 3-pass radix sort + AVX-512 static B+ tree
//! let mut keys = vec![90u32, 10, 50, 30, 70];
//! ops::radix_sort_u32(&mut keys);
//! let stree = STreeU32::from_sorted(&keys);
//! assert_eq!(stree.lower_bound(50), 2);
//!
//! // Provable relative-error quantiles + VLDB '24 distinct count
//! let mut udd = UddSketch::new(0.01, 128);
//! let mut ull = UltraLogLog::new(10);
//! for i in 1..=1_000u64 {
//!     udd.add(i as f64);
//!     ull.add(&i);
//! }
//! assert!((udd.quantile(0.95) - 950.0).abs() < 20.0);
//! assert!((ull.estimate() - 1_000.0).abs() < 100.0);
//! ```

pub mod alias_table;
pub mod amac;
pub mod art;
pub mod bit_trie;
pub mod cache;
pub mod concurrent;
pub mod count_min;
pub mod elastic;
pub mod elias_fano;
pub mod exp_histogram;
pub mod f14;
pub mod filter;
pub mod hash;
pub mod heavy_hitters;
pub mod kll;
pub mod ops;
pub mod pgm;
pub mod prefetch;
pub mod stree;
pub mod tdigest;
pub mod uddsketch;
pub mod ultraloglog;

/// Runtime report of detected hardware acceleration features active in `mouklib`.
#[derive(Clone, Copy, Debug)]
pub struct HardwareCaps {
    pub avx512f: bool,
    pub avx2: bool,
    pub sse2: bool,
    pub bmi2: bool,
    pub popcnt: bool,
}

/// Inspect active CPU SIMD / bit-manipulation capabilities at runtime.
pub fn hardware_caps() -> HardwareCaps {
    #[cfg(target_arch = "x86_64")]
    {
        HardwareCaps {
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            sse2: std::arch::is_x86_feature_detected!("sse2"),
            bmi2: std::arch::is_x86_feature_detected!("bmi2"),
            popcnt: std::arch::is_x86_feature_detected!("popcnt"),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        HardwareCaps {
            avx512f: false,
            avx2: false,
            sse2: false,
            bmi2: false,
            popcnt: false,
        }
    }
}
