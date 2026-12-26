//! # `mouklib`
//!
//! **Algorithmically optimal native Rust data structures, streaming statistical sketches,
//! and AVX-512/AVX2 processing kernels** — crafted to go beyond `std`, Meta's `folly`, and
//! Google's `abseil` with 2020–2026 systems and algorithmic breakthroughs.
//!
//! Automatic runtime **AVX-512F + AVX-512BW + AVX-512 VBMI → AVX2 → SSE2 / BMI2 → Portable Scalar**
//! dispatch on stable Rust (Edition 2024, MSRV 1.89).
//!
//! ## Start with a task
//!
//! - [`search`] groups byte dictionaries, frozen maps, posting lists and row masks.
//! - [`analytics`] groups exact time-window queries and streaming sketches.
//! - [`image`] writes indexes individually or together in a [`Bundle`](image::Bundle).
//!
//! These modules expose the same types as the individual algorithm modules.
//!
//! ## Module guide
//!
//! ### Core Containers, Concurrency & Latency Hiding
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`amac`] | [`amac::AmacJob`], [`amac::run_amac`] | Zero-alloc **AMAC** (VLDB '15) hiding DRAM latency across 16 concurrent prefetched chains |
//! | [`f14`] | [`f14::F14ValueMap`], [`f14::F14VectorMap`], [`f14::F14OrderedMap`], [`f14::F14Set`] | **Split-Header F14**: zero tombstones (beats `hashbrown` on churn), dense vector scans, dTLB-friendly headers; `F14OrderedMap` iterates in key order and is told which keys come next (`warm`) |
//! | [`frozen`] | [`frozen::FrozenMapU64`], [`frozen::FrozenSetU64`], [`frozen::MphfU64`] | Immutable sparse IDs with exact membership, in-place mapped queries and about three bits per key of routing data |
//! | [`elastic`] | [`elastic::ElasticHashMap`] | **Elastic Hashing (Jan 2025)**: $O(1)$ amortized probes at **95%+ load** with zero element reordering |
//! | [`concurrent`] | [`concurrent::ConcurrentF14U64Map`], [`concurrent::ShardedF14Map`] | **Zero-RMW Optimistic Seqlock F14**: flat multi-core read scaling (**3.65× faster than `scc::HashMap`** at 8 threads) |
//! | [`cache`] | [`cache::SieveCache`], [`cache::WeightedSieveCache`], [`cache::S3FifoCache`], [`cache::WeightedS3FifoCache`], [`cache::KangarooCache`] | `Sync` **NSDI '24 SIEVE** + **SOSP '23 S3-FIFO** (count- and byte-weighted) + $O(1)$-indexed **SOSP '21 Kangaroo** |
//!
//! ### Ordered, Learned, Succinct, Merkle & Prefix Indexes
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`stree`] | [`stree::STreeU32`], [`stree::STreeU64`], [`stree::STreeMapU32`] | 64-byte cache-line **AVX-512 Static B+ Tree** (**4.1× faster than `bbtree::get_many`**, **11.5× faster than `std`**) |
//! | [`pgm`] | [`pgm::PgmIndex`] | **VLDB '20 Optimal Learned PGM-Index**: **2.2 KiB total index for 1M keys** (3,750× smaller than data) + AVX-512 scan |
//! | [`bit_trie`] | [`bit_trie::BitTrie64`] | 64-ary hardware **van Emde Boas Tree**: $O(1)$ `succ`/`pred` (**55× faster than `bbtree`**, **8× faster `contains` than `roaring`**) |
//! | [`elias_fano`] | [`elias_fano::EliasFano`] | **Succinct Monotone Sequence**: **8.5× smaller than `Vec<u64>`** with BMI2 `pdep` $O(1)$ `get` & `next_geq` |
//! | [`search`] | [`search::InvertedIndex`], [`search::PostingList`] | Exact document sets for tags, terms and prefixes on owned or mapped data |
//! | [`dictionary`] | [`dictionary::LoudsDictionary`] | Compressed byte strings with sorted IDs, exact lookup, reverse lookup and prefix ranges |
//! | [`hybrid`] | [`hybrid::HybridBitVec`] | Compressed immutable masks with rank and select on zeros and ones, including in mapped files |
//! | [`wavelet`] | [`wavelet::WaveletMatrixU32`], [`wavelet::TimeSeriesU32`] | Exact counts and order statistics within row ranges or time windows on immutable data |
//! | [`strata`] | [`strata::StrataBitmap`] | **Transposed Elias-Fano Bitmap**: immutable compressed `u32` set intersected 64 buckets per instruction on the compressed form; smaller than Roaring on sparse and clustered sets |
//! | [`image`] | [`image::Mappable`], [`image::Image`], [`image::Bundle`], [`image::SharedSlice`] | **Zero-Copy Index Files**: search trees, [`pgm::PgmIndex`], [`elias_fano::EliasFano`], [`hybrid::HybridBitVec`], [`dictionary::LoudsDictionary`], [`search::InvertedIndex`], [`wavelet::WaveletMatrixU32`], [`wavelet::TimeSeriesU32`], [`strata::StrataBitmap`], filters, graphs, and your own types query a memory-mapped file in place |
//! | [`art`] | [`art::ArtMap`], [`art::ArtIter`] | Tagged-pointer optimistic **Adaptive Radix Tree** (64B `Node4`, SSE2 `Node16`, single-alloc leaves, zero-alloc `range`/`iter`/`prefix_iter`; **4.4×–5.7× faster than `std::BTreeMap`**, **1.8×–2.4× faster than `blart`**) |
//! | [`prolly`] | [`prolly::ProllyTree`], [`prolly::ProllyStore`], [`prolly::blake3_hash`] | **History-Independent BLAKE3 Prolly B+ Tree** (SRDS '19 / Prolly): $O(1)$ CoW branches, $O(\|\Delta\|\log N)$ subtree-skipping `diff`, `three_way_merge` that takes over whole subtrees, Merkle proofs, crash-safe version store that writes only changed nodes |
//! | [`cow_btree`] | [`cow_btree::CowBTreeMap`] | **Non-Cryptographic Path-Copying CoW B+ Tree** (`B = 32`): $O(1)$ snapshots, $O(\log_{32} N)$ shared writes, zero-alloc unique mutations, batched sorted-run updates |
//!
//! ### Dynamic Graphs, Dynamic Trees & Graph Kernels
//! | Module | Key Types / Functions | Where It Shines |
//! |---|---|---|
//! | [`dynamic_graph`] | [`dynamic_graph::DynamicGraph`], [`dynamic_graph::EulerTourForest`], [`dynamic_graph::DTree`] | **Lazy-Level HDT** (PVLDB '24/'25 + JACM '01) over flat-arena Treap ETT: $O(1)$ cycle-edge delete, $O(\log V)$ monoid updates, $O(k \log(V/k))$ sparse predicate descent, $O(\log^2 V)$ worst-case cuts + **PVLDB '22 / SIGMOD '25 D-Tree** |
//! | [`ufo_tree`] | [`ufo_tree::UfoForest`], [`ufo_tree::UfoMonoid`] | **2025 Unbounded Fan-Out Dynamic Tree** (Acar et al. '25): $O(\log V)$ **path + rooted subtree** monoids, LCA, $k$-th on path, nearest marked vertex, batch `link`/`cut`, no binary ternarization |
//! | [`graph`] | [`graph::CsrGraph`], [`graph::PackedGraph`], [`graph::DynamicDag`], [`graph::dijkstra_radix`], [`graph::bridges`] | **Sortledton/CPMA-style** sorted-block dynamic graph + flat CSR with AVX-512/AVX2 neighbor intersection & L1-bitset triangle counting, **BFGT/Pearce–Kelly** incremental DAG cycle detection (**55×–130× faster than `petgraph`**), iterative Tarjan bridges/BCC, **65-bucket `lzcnt` Radix-Heap Dijkstra** (**1.73× faster than `petgraph`**) |
//!
//! ### Streaming Statistics, Quantiles, Cardinality & Sampling
//! | Module | Key Types | Where It Shines |
//! |---|---|---|
//! | [`tdigest`] | [`tdigest::TDigest`] | Folly-grade buffered Merging **T-Digest** ($O(N)$ radix-sorted compression, extreme tail precision, **1.4× faster than `tdigest`**) |
//! | [`uddsketch`] | [`uddsketch::UddSketch`] | **IEEE Access '20 UDDSketch**: strict bounded bucket memory + **provable worst-case relative value error** across +/- ranges |
//! | [`kll`] | [`kll::KllSketch`] | **FOCS '16 KLL Sketch**: space-optimal, distribution-free **provable rank-error quantiles** for any `Ord + Clone` type |
//! | [`ultraloglog`] | [`ultraloglog::UltraLogLog`] | **VLDB '24 UltraLogLog** ($d=2$): **28% smaller than HyperLogLog** + Cramér–Rao optimal MLE (≤ 1% error in 4 KiB) |
//! | [`histogram`] | [`histogram::Histogram`], [`histogram::Histogram32`], [`histogram::ThresholdCount`] | Mergeable integer distributions, percentile intervals and exact threshold counts |
//! | [`exp_histogram`] | [`exp_histogram::ExponentialHistogram`] | **DGIM Exponential Histogram**: sliding-window counting & weighted sums within $\varepsilon$ error in $O(\frac{1}{\varepsilon}\log^2(\varepsilon W))$ space |
//! | [`heavy_hitters`] | [`heavy_hitters::WeightedHeavyHitters`] | **Weighted Space-Saving Top-$k$** backed by F14 + indexed min-heap: zero false negatives, mergeable, exact bounds |
//! | [`count_min`] | [`count_min::CountMinCu`], [`count_min::AdaptiveCountMin`] | Conservative-update frequency sketches with mergeable full-width counters or short counters and optional growth |
//! | [`alias_table`] | [`alias_table::AliasTable`] | **Walker–Vose Alias Table**: $O(n)$ build, **branchless $O(1)$ exact weighted discrete sampling** (~2 ns/sample) |
//!
//! ### Sync, Range Filters, Dedup Chunking & Probabilistic Filters
//! | Module | Key Types / Functions | Where It Shines |
//! |---|---|---|
//! | [`reconcile`] | [`reconcile::RatelessEncoder`], [`reconcile::RatelessDecoder`] | **MIT SIGCOMM '24 Rateless IBLT**: 1-RTT streaming set reconciliation in $\approx 1.35\cdot d$ coded symbols without knowing $d$ in advance |
//! | [`range_filter`] | [`range_filter::GrafiteFilter`], [`range_filter::MementoFilter`] | **SIGMOD '24 Grafite** (static Elias-Fano optimal range filter) + **SIGMOD '25 Memento Filter** (dynamic range filter) — adversary-proof range emptiness |
//! | [`cdc`] | [`cdc::VramCdc`], [`cdc::FastCdc`] | **USENIX FAST '25 VectorCDC** (AVX-512BW / AVX2 hashless RAM CDC @ 20–60+ GB/s) + **ATC '16 FastCDC** normalized Gear chunking |
//! | [`filter`] | [`filter::BlockedSimdBloom`], [`filter::BinaryFuse8`], [`filter::BinaryFuse16`] | Single-cache-line AVX2 Bloom (**7.46× faster than `fastbloom`**) + ~9-bit/key Binary Fuse (beats `xorf`) |
//! | [`ops`] | `filter_*`, `partition_u32`, `intersect_sorted_*`, `radix_sort_*`, `prefix_sum_*` | AVX-512 `VPCOMPRESSD/Q` (**34.7× faster filter at 51 GB/s**), 3-pass 11-11-10 radix sort (**beats `radsort`**), AVX-512 prefix scan |
//! | [`merge`] | [`merge::LoserTree`], [`merge::PrefixLoserTree`], [`merge::merge_slices`] | **Branchless `cmov` Tree of Losers**: 1 comparison/level + parallel L1 loads + 16-byte prefix nodes for LSM $k$-way merges |
//! | [`hash`] | [`hash::DefaultBuildHasher`], [`hash::FastHasher`], [`hash::mix64`] | **Zero-dep built-in default hasher**: single-`mum` integers + 4-lane parallel `mum` + runtime VAES/AES-NI (**75 GB/s**, beats `foldhash`, `rapidhash`, & `xxh3`) |
//! | [`prefetch`] | [`prefetch::LeapPrefetcher`], [`prefetch::prefetch_read_l1`], [`prefetch::prefetch_value`], [`prefetch::CacheAligned`] | **ATC '20 Leap** Boyer-Moore $O(1)$ strided WAN/NVMe prefetcher + software prefetching & 64-byte alignment |
//!
//! ### Procedural Worldgen, Spatial Indexing, Voxel Kernels & Simulation Calendars
//! | Module | Key Types / Functions | Where It Shines |
//! |---|---|---|
//! | [`noise`] | [`noise::PerlinLayer`], [`noise::PerlinOctaveStack`], [`noise::spline_find_intervals_x16`] | **0-ULP Non-FMA AVX-512 VBMI Perlin** (4-ZMM in-register 256B perms + `vpermps` LUT, zero gathers: **15.8× faster** 9-octave Y-sheets, **6.7×–13.0× faster** strips) + **22.8× faster** AVX-512 spline interval search |
//! | [`rtree`] | [`rtree::SoaRTree`], [`rtree::HyperBox`], [`rtree::RTreeCursor`] | **SIGSPATIAL '23 Half-Interleaved 16-Wide SoA R-Tree**: exact `i32 → i64` squared distance with zero shuffles & strict child-order tie-breaking (**11.1×–13.9× faster** 7D climate search, **6.2× faster** with cursor) |
//! | [`voxel`] | [`voxel::sky_sweep_row_u8`], [`voxel::collect_sky_boundary_x`], [`voxel::pack_nibbles_u8`], [`voxel::voronoi_3d_nearest3`] | AVX-512BW 64-col sky sweep (**11.3× faster**), 4-neighbor boundary seed (**7.0× faster**), zero-shuffle 64→32 nibble pack (**52.7× faster @ 136 GB/s**), & 9-op sorting-network 3D Voronoi top-3 (**2.81× faster @ 202 Mq/s**) |
//! | [`spatial`] | [`spatial::Aabb3D`], [`spatial::AabbIndex3D`], [`spatial::Bvh3D`] | Branchless 2×16 AVX-512 dynamic SoA AABB index (**3.97× faster** `intersects_any` on 256 boxes) + static 16-ary SoA BVH (**43.5× faster** `query_overlaps` on 2,000 boxes) |
//! | [`timing_wheel`] | [`timing_wheel::TimingWheel`] | **4-Level 64-Ary XOR-Prefix Bitmask Timing Wheel**: $O(1)$ `push`, 1-cycle `tzcnt` `next_due`, zero-alloc cascades, exact per-tick FIFO (**2.36× faster** than 128-ring+BTreeMap, **4.09× faster** than `BTreeMap`) |
//! | [`micro_batcher`] | [`micro_batcher::MicroBatcher`] | **Event-driven micro-batching per key**: learns when waiting for company pays, at most 2.125× the cost of a schedule that knows the future, no delay to tune, no clock or threads |
//! | [`grid_map`] | [`grid_map::GridMap`] | **Ordered map from 2-D points** in 16×16 tiles of one cache line each: 2-load lookups, ascending `(x, z)` iteration independent of history, batched prefetch (**2.0×–2.8× faster** cold lookups than `BTreeMap`) |
//! | [`philox`] | [`philox::Philox4x64`] | **Counter-based Philox4x64-10** (SC '11, bit-exact with Random123): stateless draws by counter, 24 interleaved AVX-512 blocks (**2.5× faster** than one at a time) |
//!
//! ## Choosing the Right Data Structure
//! - **Hash Maps:** Use [`f14::F14ValueMap`] for high delete/insert churn or tight tail latency;
//!   [`f14::F14VectorMap`] for large values or full scans; [`elastic::ElasticHashMap`] when you
//!   need **95%+ load factor** with zero element movement; [`f14::F14OrderedMap`] when hashed
//!   lookups dominate but listings must come in key order; [`concurrent::ConcurrentF14U64Map`]
//!   for read-heavy multi-core `u64` maps. For immutable sparse IDs, use [`frozen::FrozenMapU64`]
//!   or [`frozen::FrozenSetU64`] to query the table directly from a file.
//! - **Ordered / Prefix / Persistent / Merkle Indexes:** Use [`art::ArtMap`] for mutable LSM MemTables and
//!   shared-prefix byte keys (4.4× faster reads and 1.7× faster writes than `std::BTreeMap`);
//!   [`cow_btree::CowBTreeMap`] for **in-memory persistent snapshots** (`clone()` = $O(1)$,
//!   $O(\log_{32} N)$ path-copied writes without BLAKE3 hashing);
//!   [`prolly::ProllyTree`] when you need **$O(1)$ CoW branching, $O(|\Delta|\log N)$ subtree-skipping
//!   diff/merge, or BLAKE3 Merkle proofs**, with [`prolly::ProllyStore`] to keep its versions on
//!   disk; [`strata::StrataBitmap`] for compressed `u32` sets that are built once and intersected
//!   often; [`hybrid::HybridBitVec`] for positions and prefix counts in immutable masks;
//!   [`image::Mappable`] to query indexes in memory-mapped files; [`stree::STreeU32`] / [`stree::STreeU64`] for
//!   static SIMD-searched sorted integer arrays; [`pgm::PgmIndex`] for tiny-footprint learned
//!   indexes; [`elias_fano::EliasFano`] for 4×–10× compressed monotone `u64` sequences;
//!   [`bit_trie::BitTrie64`] for $O(1)$ `successor`/`predecessor` over `[0, 2^24)`.
//! - **Dynamic Graphs, Trees & Graph Algorithms:** Use [`dynamic_graph::DynamicGraph`] for
//!   fully-dynamic undirected graphs **with cycles** needing component monoid totals (`supply`,
//!   `active_sinks`), $O(k \log(V/k))$ sparse active-vertex descent, and worst-case $O(\log^2 V)$
//!   cuts; [`dynamic_graph::EulerTourForest`] for cycle-free dynamic forests with component
//!   aggregates; [`dynamic_graph::DTree`] for connectivity-only meshes/grids with minimum RAM;
//!   [`ufo_tree::UfoForest`] for dynamic trees needing **path queries** (resistance, bottleneck
//!   capacity), **rooted subtree queries** (even non-invertible `min`/`max`), LCA, nearest
//!   marked vertex, or batch `link`/`cut`; [`graph::DynamicDag`] for incremental cycle detection
//!   & topological order (plugin call graphs, recipe/build DAGs); [`graph::PackedGraph`] /
//!   [`graph::CsrGraph`] for mutable/static sorted-neighborhood graphs with SIMD triangle counting,
//!   iterative Tarjan [`graph::bridges`]/[`graph::articulation_points`], and [`graph::dijkstra_radix`].
//! - **Caches:** Use [`cache::SieveCache`] for peak throughput on skewed Zipf workloads;
//!   [`cache::S3FifoCache`] when sequential scans/backups must not evict your hot set;
//!   [`cache::KangarooCache`] for NVMe/SSD flash caches where reducing write wear (3×–5×) matters.
//! - **Filters:** Use [`filter::BlockedSimdBloom`] for dynamic point membership (~1.1 ns);
//!   [`filter::BinaryFuse8`] / [`filter::BinaryFuse16`] for static ~9-bit/key point membership;
//!   [`range_filter::GrafiteFilter`] for static adversary-proof **range** emptiness (SSTables);
//!   [`range_filter::MementoFilter`] for dynamic **range** emptiness (MemTables / dirty overlays).
//! - For **documents with multiple tags**, [`search::InvertedIndex`] resolves
//!   exact terms and prefixes. Filter hits with [`strata::StrataBitmap::retain_common`].
//! - For **prefix counts over time**, encode paths with [`dictionary::LoudsDictionary`]
//!   and pass its ID ranges to [`wavelet::TimeSeriesU32`]. Use [`art::ArtMap`] for
//!   mutable byte keys.
//! - For **exact historical quantiles**, use [`wavelet::WaveletMatrixU32`] for an integer
//!   column or [`wavelet::TimeSeriesU32`] for timestamped measurements.
//! - **Quantiles & Streaming Stats:** Use [`tdigest::TDigest`] for extreme tail precision
//!   (`p99.9` / `p99.99`) on numeric latencies; [`uddsketch::UddSketch`] for strict bounded
//!   bucket memory + worst-case relative value error across `+/-` ranges; [`kll::KllSketch`] for
//!   distribution-free rank-error quantiles on any `Ord + Clone` type; [`ultraloglog::UltraLogLog`]
//!   for distinct counting (28% smaller than HLL); [`exp_histogram::ExponentialHistogram`] for
//!   sliding-window counts/sums; [`heavy_hitters::WeightedHeavyHitters`] for Top-$k$ streams;
//!   [`count_min::CountMinCu`] for mergeable counts or [`count_min::AdaptiveCountMin`]
//!   for streams with many infrequent keys; [`alias_table::AliasTable`] for $O(1)$ sampling.
//! - **CDC & Sync:** Use [`cdc::VramCdc`] for 100+ GB/s AVX-512 hashless dedup chunking,
//!   [`cdc::FastCdc`] for normalized Gear-hash chunking, and [`reconcile::RatelessEncoder`] /
//!   [`reconcile::RatelessDecoder`] for 1-RTT unknown-delta set reconciliation.
//! - **Worldgen, Spatial Broadphase, Voxel Engines & Tick Calendars:** Use [`noise::PerlinLayer`] /
//!   [`noise::PerlinOctaveStack`] + [`noise::spline_find_intervals_x16`] for 0-ULP deterministic
//!   terrain noise and cubic splines; [`rtree::SoaRTree`] for exact high-dimensional ($D \le 16$)
//!   nearest-hyperbox lookup (`build_vanilla` for exact 19-way Vanilla tie-breaking, `build` for
//!   16-way native AVX-512); [`spatial::AabbIndex3D`] for dynamic/backtracking 3D AABB sets
//!   (`N <= 512`) and [`spatial::Bvh3D`] for large static 3D broadphase (`N > 256`);
//!   [`voxel`] kernels for dense sky-light sweeps, boundary seeding, Anvil nibble packing, and
//!   3D Voronoi top-3; [`timing_wheel::TimingWheel`] for $O(1)$ FIFO discrete-tick calendars;
//!   [`grid_map::GridMap`] for values at clustered 2-D points (chunk columns, map tiles); and
//!   [`philox::Philox4x64`] for random draws named by *what they are for* instead of by call order.
//! - **Batching Writes, Requests & Logs:** Use [`micro_batcher::MicroBatcher`] with the cost of a flush
//!   to decide how long items should wait for each other.
//!
//! ## Optional Cargo Features
//! - **Default (`[]`):** **Zero runtime dependencies** (includes portable spec-exact BLAKE3-256).
//! - **`blake3`:** Delegates [`prolly::Blake3Hasher`] to the official AVX-512/AVX2 assembly
//!   `blake3` crate while producing 100% bit-identical Merkle roots.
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
pub mod analytics;
pub mod art;
pub mod bit_trie;
pub mod cache;
pub mod cdc;
pub mod concurrent;
pub mod count_min;
pub mod cow_btree;
pub mod dictionary;
pub mod dynamic_graph;
pub mod elastic;
pub mod elias_fano;
pub mod exp_histogram;
pub mod f14;
pub mod filter;
pub mod frozen;
pub mod graph;
pub mod grid_map;
pub mod hash;
pub mod heavy_hitters;
pub mod histogram;
pub mod hybrid;
pub mod image;
pub mod kll;
pub mod merge;
pub mod micro_batcher;
pub mod noise;
pub mod ops;
pub mod pgm;
pub mod philox;
pub mod prefetch;
pub mod prolly;
pub mod range_filter;
pub mod reconcile;
pub mod rtree;
pub mod search;
pub mod spatial;
pub mod strata;
pub mod stree;
pub mod tdigest;
pub mod timing_wheel;
pub mod uddsketch;
pub mod ufo_tree;
pub mod ultraloglog;
pub mod voxel;
pub mod wavelet;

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
