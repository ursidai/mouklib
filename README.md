# `mouklib`

**Algorithmically optimal native Rust data structures, streaming statistical sketches, and SIMD processing kernels** — engineered to close the high-performance systems gaps left open by `std`, Meta's **Folly**, Google's **Abseil**, and fragmented crates, and push beyond them with **2016–2026 academic breakthroughs**.

- **47 modules** on stable Rust (Edition 2024, MSRV 1.89), **MIT licensed**
- **Runtime hardware dispatch:** automatically engages **AVX-512F + AVX-512BW + AVX-512 VBMI + VAES → AVX2 + AES-NI → SSE2 / BMI2 → Portable Scalar** with zero compile-flag lock-in
- **Zero runtime dependencies:** built-in [`FastHasher`](src/hash.rs) (`DefaultBuildHasher`) combines single-`mum` integer mixing, 4-lane parallel `mum` (`<= 128 B`), and runtime-dispatched **VAES / AES-NI** (`> 128 B`) — beating `foldhash`, `rapidhash`, and `xxh3` with zero `RUSTFLAGS` (plus built-in spec-exact **BLAKE3-256** in `mouklib::prolly`)
- **Thoroughly documented & verified:** every data structure ships with `# Where It Shines` / `# Where to Use What` guidance, a crate-root decision matrix, runnable doctests, exhaustive differential/fuzz/avalanche/drop-leak/concurrency test suites, and zero `clippy --all-targets -D warnings` or `rustdoc -D warnings` diagnostics (verified for both default zero-dep and `--features blake3`)

---

## Start with a task

| Task | Module | Example |
|---|---|---|
| Find names, resolve sparse IDs and intersect row sets | [`mouklib::search`](src/search/mod.rs) | `InvertedIndex`, `LoudsDictionary`, `FrozenMapU64` |
| Query time windows or summarize a stream | [`mouklib::analytics`](src/analytics.rs) | `TimeSeriesU32`, `WaveletMatrixU32`, `AdaptiveCountMin` |
| Save and reopen indexes together | [`mouklib::image`](src/image.rs) | `Bundle`, `Mappable`, `Image` |

The task modules re-export the original types. Existing imports keep working. See [path events](examples/path_events.rs) for a query that uses all three modules.

## Why `mouklib`? (Folly / Abseil Gap Analysis & Beyond)

Rust already has strong equivalents for a few C++ staples (`hashbrown` = Abseil SwissTable, `smallvec` = Folly `SmallVector`). `mouklib` focuses on what **didn't exist** as a unified, hardware-sympathetic native Rust toolkit — spanning core containers, learned & succinct indexes, streaming statistics, and SIMD processing kernels:

### Core Containers, Concurrency & Latency Hiding
| Module | Key Types | Where It Shines |
|---|---|---|
| `mouklib::amac` | `AmacJob`, `run_amac` | Zero-alloc **AMAC** (*Asynchronous Memory Access Chaining*, VLDB '15) hiding DRAM latency across 16 concurrent prefetched chains |
| `mouklib::f14` | `F14ValueMap`, `F14VectorMap`, `F14OrderedMap`, `F14Set` | **Split-Header F14**: Meta Folly's 14-way SSE2 zero-tombstone overflow refcounts + dense contiguous header array eliminating dTLB thrashing (beats `hashbrown` on churn & tail latency); `F14OrderedMap` adds iteration in ascending key order and `warm(keys)`, which fetches index and entries of the keys that come next |
| `mouklib::frozen` | `FrozenMapU64`, `FrozenSetU64`, `MphfU64` | Immutable sparse IDs, exact membership, zero-copy mapped queries and allocation-free batches. About three bits of routing data per key. |
| `mouklib::elastic` | `ElasticHashMap` | **Elastic Hashing** (Farach-Colton, Krapivin & Kuszmaul, Jan 2025): disproved Yao's Conjecture — $O(1)$ amortized probes at **95%+ load factor** with zero element reordering |
| `mouklib::concurrent` | `ConcurrentF14U64Map`, `ShardedF14Map` | **Zero-RMW Optimistic Seqlock F14**: 64 cache-line-padded shards with packed atomic headers (linear multi-core read scaling, **3.65× faster than `scc::HashMap`** at 8 threads) |
| `mouklib::cache` | `SieveCache`, `S3FifoCache`, `KangarooCache` | **NSDI '24 SIEVE** (**1.6×–1.8× faster** than `lru` & `quick_cache`) + **SOSP '23 S3-FIFO** (scan-resistant 3-FIFO) + **SOSP '21 Kangaroo** (2-tier KLog+KSet cutting SSD flash wear **3×–5×**) |

### Ordered, Learned, Succinct & Prefix Indexes
| Module | Key Types | Where It Shines |
|---|---|---|
| `mouklib::stree` | `STreeU32`, `STreeU64`, `STreeMapU32` | 64-byte cache-line-aligned **AVX-512 Static B+ Tree** with 3-instruction node search + 16-lane batched prefetch (**4.1× faster than `bbtree::get_many`**, **11.5× faster than `std`**) |
| `mouklib::pgm` | `PgmIndex` | **VLDB '20 Optimal Learned PGM-Index**: $O(n)$ exact `i128` shrinking-cone piecewise-linear CDF + branchless AVX-512 scan (**2.2 KiB total index for 1M keys!**) |
| `mouklib::bit_trie` | `BitTrie64` | 4-level 64-ary hardware **van Emde Boas Tree** — $O(1)$ worst-case `insert`/`remove`/`successor`/`predecessor`/`min`/`max` (**55× faster than `bbtree`**, **8.2× faster `contains` than `roaring`**) |
| `mouklib::elias_fano` | `EliasFano` | **Succinct Monotone Sequence** (Folly `EliasFanoCoding` evolved): **8.5× smaller than `Vec<u64>`** with hardware **BMI2 `pdep`** + Vigna broadword `select1`/`select0` for $O(1)$ `get` & `next_geq` |
| `mouklib::art` | `ArtMap`, `ArtIter` | Tagged-pointer optimistic **Adaptive Radix Tree** (64B `Node4`, SSE2 `Node16`, single-alloc trailing-key leaves, zero-alloc `iter`/`range`/`prefix_iter`/`lower_bound`, arbitrary prefix & empty keys; **4.4×–5.7× faster than `std::BTreeMap`**, **1.8×–2.4× faster than `blart`**) |
| `mouklib::search` | `InvertedIndex`, `PostingList` | Find documents matching all terms, any term or a byte prefix. Open each posting list on demand. |
| `mouklib::dictionary` | `LoudsDictionary` | Compressed byte strings with sorted IDs. Map a prefix to an ID interval for range queries or scan matching keys in byte order. |
| `mouklib::hybrid` | `HybridBitVec` | Compressed immutable masks with rank and select on zeros and ones. Query mapped row positions in place. |
| `mouklib::wavelet` | `WaveletMatrixU32`, `TimeSeriesU32` | Exact counts and order statistics in row ranges and time windows. Combine hybrid rank/select and Elias–Fano with mapped storage. |
| `mouklib::strata` | `StrataBitmap` | **Transposed Elias-Fano Bitmap**: immutable compressed `u32` set, intersected 64 buckets per instruction without decompressing. **9%–59% smaller than Roaring** on random sets below one value in 16, **41%–58%** on clustered ones |
| `mouklib::image` | `Mappable`, `Image`, `Bundle`, `SharedSlice`, `write_atomic` | **Zero-Copy Index Files**: `EliasFano`, `STreeU32`, `STreeU64`, `StrataBitmap`, `HybridBitVec`, `LoudsDictionary`, `InvertedIndex`, `WaveletMatrixU32`, `TimeSeriesU32`, `PgmIndex`, `FrozenMapU64`, `FrozenSetU64`, `MphfU64`, `BinaryFuse8`, `BinaryFuse16`, `GrafiteFilter`, `CsrGraph`, `AliasTable`, plain arrays, and your own `Mappable` types are queried in place from a memory-mapped file, one or many per file. Opening reads headers without copying the indexed arrays |
| `mouklib::prolly` | `ProllyTree`, `ProllyStore`, `blake3_hash` | **History-Independent BLAKE3 Prolly B+ Tree** (SRDS '19 / Prolly): canonical insertion-order-independent root hash, $O(1)$ CoW `branch()`, $O(\|\Delta\|\log N)$ subtree-skipping `diff()`, `three_way_merge()` that takes over whole subtrees, Merkle inclusion proofs. `ProllyStore` keeps versions in one crash-safe file and writes only changed nodes |
| `mouklib::cow_btree` | `CowBTreeMap` | **Non-Cryptographic Path-Copying CoW B+ Tree** (`B = 32`, right-biased splits, vectorized intra-node scan): $O(1)$ snapshots, $O(\log_{32} N)$ shared writes (**394× faster than `Arc<BTreeMap>`**), **1.23× faster lookups & 1.49× faster sorted batch writes than `imbl::OrdMap`**, **2.03× faster lookups than `std::BTreeMap`** |

### Dynamic Graphs, Dynamic Trees & Graph Kernels
| Module | Key Types / Functions | Where It Shines |
|---|---|---|
| `mouklib::dynamic_graph` | `DynamicGraph`, `EulerTourForest`, `DTree` | **Lazy-Level HDT** (PVLDB '24/'25 + JACM '01) over flat-arena Treap ETT: **$O(1)$ cycle-edge delete**, **$O(\log V)$ component monoid updates**, **$O(k \log(V/k))$ monoid-guided sparse descent**, **$O(\log^2 V)$ worst-case cuts** + **PVLDB '22 / SIGMOD '25 `DTree`** for lightweight mesh connectivity |
| `mouklib::ufo_tree` | `UfoForest`, `UfoMonoid` | **2025 Unbounded Fan-Out Dynamic Tree** (Acar, Anderson, Blelloch & Dhulipala): $O(\log V)$ **path + rooted subtree** aggregates (even non-invertible `min`/`max`!), LCA, $k$-th on path, nearest marked vertex, batch `link`/`cut`, **no binary ternarization** (110 ns leaf cut+relink on a 10,000-leaf star!) |
| `mouklib::graph` | `CsrGraph`, `PackedGraph`, `DynamicDag`, `dijkstra_radix`, `bridges` | **Sortledton/CPMA-style** sorted-block dynamic graph + flat CSR with AVX-512/AVX2 neighbor intersection & L1-bitset Schank–Wagner triangle counting (**1.85× faster than scalar merge**), **BFGT/Pearce–Kelly** incremental DAG cycle detection (**55×–130× faster than `petgraph`**), iterative Tarjan bridges/BCC, **65-bucket `lzcnt` Radix-Heap Dijkstra** (**1.73× faster than `petgraph`**) |

### Distributed Sync, Range Filters & Content-Defined Chunking
| Module | Key Types | Where It Shines |
|---|---|---|
| `mouklib::reconcile` | `RatelessEncoder`, `RatelessDecoder`, `CodedSymbol` | **MIT SIGCOMM '24 Rateless IBLT**: 1-RTT streaming set reconciliation in $\approx 1.35\cdot d$ coded symbols without knowing difference size $d$ in advance (supports `u64`, `u128`, `[u8; 16]`, `[u8; 32]` BLAKE3 digests) |
| `mouklib::range_filter` | `GrafiteFilter`, `MementoFilter` | **SIGMOD '24 Grafite** (optimal static Elias-Fano range filter, $\text{FPP} \le \ell/2^{B-2}$) + **SIGMOD '25 Memento Filter** (dynamic range filter supporting `insert`/`remove`) — adversary-proof range emptiness for SSTables, MemTables, `ListObjectsV2`, & `readdir` |
| `mouklib::cdc` | `VramCdc`, `FastCdc` | **USENIX FAST '25 VectorCDC** (AVX-512BW / AVX2 hashless RAM CDC @ **104 GB/s per core** — **30× faster than FastCDC!**) + **ATC '16 FastCDC** normalized dual-mask Gear chunking |

### Streaming Statistics, Quantiles, Cardinality & Sampling
| Module | Key Types | Where It Shines |
|---|---|---|
| `mouklib::tdigest` | `TDigest` | Folly-grade buffered Merging **T-Digest**: $O(1)$ buffered ingestion, radix-sorted float compression, fast quadratic $k_1$ tangent merge (**1.40× faster than `tdigest` crate**) |
| `mouklib::uddsketch` | `UddSketch` | **IEEE Access '20 UDDSketch**: strict bounded bucket budget with uniform $\gamma \to \gamma^2$ collapse + **provable worst-case relative value error** across full signed `+/-` range |
| `mouklib::kll` | `KllSketch` | **FOCS '16 KLL Sketch**: asymptotically space-optimal, distribution-free **provable rank-error quantiles** for any `Ord + Clone` type, fully mergeable |
| `mouklib::ultraloglog` | `UltraLogLog` | **VLDB '24 UltraLogLog** (Otmar Ertl, $d=2$): **28% smaller than HyperLogLog** + exact Poisson Cramér–Rao optimal MLE (≤ 1.0% error from $n=1$ to $500{,}000$ in 4 KiB) |
| `mouklib::exp_histogram` | `ExponentialHistogram` | **DGIM Exponential Histogram**: sliding-window counting & positive weighted sums within $\varepsilon$ relative error in $O(\frac{1}{\varepsilon}\log^2(\varepsilon W))$ space with exact `[lo, hi]` bounds |
| `mouklib::heavy_hitters` | `WeightedHeavyHitters` | **Weighted Space-Saving Top-$k$** backed by `F14ValueMap` + indexed binary min-heap: zero false negatives, exact `[guaranteed, upper]` bounds, associative `merge` |
| `mouklib::count_min` | `CountMinCu`, `AdaptiveCountMin` | Conservative updates with mergeable full-width counters or byte counters and optional growth for mostly infrequent keys. |
| `mouklib::alias_table` | `AliasTable` | **Walker–Vose Alias Table**: $O(n)$ build, fused 8-byte `(prob_u32, alias)` slots, **branchless $O(1)$ exact weighted discrete sampling** (**4.08× faster than CDF binary search**) |

### Probabilistic Filters, SIMD Kernels & Primitives
| Module | Key Types / Functions | Where It Shines |
|---|---|---|
| `mouklib::filter` | `BlockedSimdBloom`, `BinaryFuse8`, `BinaryFuse16` | Single-cache-line AVX2 Bloom (**7.46× faster than `fastbloom`**, ~1.1 ns/query) + Graf & Lemire ~9-bit/key static 3-XOR filter (**beats `xorf`**) |
| `mouklib::ops` | `filter_*`, `partition_u32`, `intersect_sorted_*`, `radix_sort_*`, `prefix_sum_*` | AVX-512 `VPCOMPRESSD/Q` (**34.7× faster filter at 51.2 GB/s**), 3-pass 11-11-10 radix sort (**1.14× faster than `radsort`**, **4.72× faster than `std`**), AVX-512F+BW prefix scan |
| `mouklib::merge` | `LoserTree`, `PrefixLoserTree`, `merge_slices` | **Branchless `cmov` Tree of Losers**: 1 comparison/level + parallel L1 loads (`0.007` branch misses/elem; **3.8× faster than `BinaryHeap`** on `u64`, **3.5× faster** on `u128`, **2.8× faster** on 56-byte shared-prefix keys) |
| `mouklib::hash` | `DefaultBuildHasher`, `FastHasher`, `mix64` | **Zero-dep built-in default hasher**: single-`mum` integers + 4-lane parallel `mum` (`<= 128 B`) + runtime VAES/AES-NI (`> 128 B`) — **75 GB/s** without `RUSTFLAGS` |
| `mouklib::prefetch` | `LeapPrefetcher`, `prefetch_read_l1`/`l2`/`nta`, `prefetch_value`, `CacheAligned` | **ATC '20 Leap** $O(1)$-space Boyer-Moore majority-vote strided WAN/NVMe prefetcher (~7.7 ns/access) + software prefetching & 64-byte alignment |

### Procedural Worldgen, Spatial Indexing, Voxel Kernels & Simulation Calendars
| Module | Key Types / Functions | Where It Shines |
|---|---|---|
| `mouklib::noise` | `PerlinLayer`, `PerlinOctaveStack`, `spline_find_interval_f32`, `spline_find_intervals_x16` | **0-ULP Non-FMA AVX-512 VBMI Gradient Noise**: holds the full 256-byte permutation table in 4 ZMM registers (`vpermi2b`) + 1-instruction `vpermps` gradient LUTs (**15.8× faster** 9-octave 3D Y-sheets, **6.7×–13.0× faster** strips, **22.8× faster** spline intervals) |
| `mouklib::rtree` | `SoaRTree`, `HyperBox`, `RTreeCursor` | **SIGSPATIAL '23 Half-Interleaved 16-Wide SoA R-Tree**: exact `i32 → i64` squared Euclidean distance across 16 children per AVX-512 pass with zero shuffles & exact left-to-right tie-breaking (**11.1×–13.9× faster** 7D climate search) |
| `mouklib::voxel` | `sky_sweep_row_u8`, `collect_sky_boundary_x`, `pack_nibbles_u8`, `unpack_nibbles_u8`, `voronoi_3d_nearest3` | AVX-512BW 64-col branchless sky sweep (**11.3× faster**), 4-neighbor boundary seeding (**7.0× faster**), zero-shuffle 64↔32 nibble packing (**52.7× faster @ 136 GB/s**), & 9-op sorting-network 3D Voronoi top-3 (**2.81× faster @ 202 Mq/s**) |
| `mouklib::spatial` | `Aabb3D`, `AabbIndex3D`, `Bvh3D` | Unrolled 2×16 branchless AVX-512 flat SoA AABB index (**3.97× faster** `intersects_any` on 256 boxes, $O(1)$ `push`/`truncate`) + static 16-ary SoA BVH (**43.5× faster** `query_overlaps` on 2,000 boxes) |
| `mouklib::timing_wheel` | `TimingWheel` | **4-Level 64-Ary XOR-Prefix Bitmask Timing Wheel** (Varghese–Lauck '97): $O(1)$ `push`, 1-cycle `tzcnt` `next_due`, zero-allocation cascades, exact per-tick FIFO (**2.36× faster** than 128-ring+BTreeMap, **4.09× faster** than `std::BTreeMap`) |
| `mouklib::micro_batcher` | `MicroBatcher`, `Policy` | **Event-driven micro-batching without a delay to tune**: learns from past arrivals when waiting pays, at most 2.125× the cost of a schedule that knows the future, one timer per key, no clock or threads |
| `mouklib::grid_map` | `GridMap` | **Ordered map from 2-D points `(x, z)`** in 16×16 tiles of one cache line each (bitmap + rank + packed values): lookups in 2 dependent loads, ascending iteration that never depends on history, `BTreeMap` of tiles when keys scatter (**2.0×–2.8× faster** cold lookups and **3.3× faster** cold iteration than `std::BTreeMap`) |
| `mouklib::philox` | `Philox4x64` | **Counter-based Philox4x64-10** (Salmon et al., SC '11), bit-exact with Random123 on every path: 24 interleaved blocks per AVX-512 step (**2.5× faster** than one block at a time), interleaved scalar elsewhere |

---

## Measured Head-to-Head SOTA Benchmarks (`divan`)

Measured on **AMD Ryzen 9 9900X** (Zen 5, 12C/24T, AVX-512F+BW, AVX2, BMI2, 64 MiB L3), Rust `1.100.1`, `--profile bench` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`). Run `cargo bench --bench sota` to reproduce.

### 1. Eviction Cache (200k Zipf-like skewed ops, cap = 16,384)
| Implementation | Median | Throughput | Relative |
|---|---:|---:|---:|
| **`mouklib::SieveCache`** | **1.171 ms** | **170.7 Mitem/s** | **1.00× (Winner)** |
| `lru::LruCache` (0.19) | 1.861 ms | 107.4 Mitem/s | 1.59× slower |
| `quick_cache::unsync::Cache` (0.8) | 2.105 ms | 95.0 Mitem/s | 1.80× slower |

### 2. Hash Maps: Churn, Dense Iteration, & Lookups
| Benchmark | `mouklib` | SOTA Opponent(s) | Result |
|---|---:|---:|---|
| **Delete/Insert Churn** (240k pairs @ ~85% load) | **`F14ValueMap`: 2.082 ms** (115.2 M/s) | `hashbrown` 2.242 ms · `indexmap` 4.359 ms | **1.08× faster than `hashbrown`**, **2.09× faster than `indexmap`** |
| **128B Value Full Iteration** (100k entries) | **`F14VectorMap`: 50.55 µs** (1.98 G/s) | `indexmap` 50.97 µs · `hashbrown` 89.14 µs | **1.76× faster than `hashbrown`**, matches `indexmap` |
| **1M Lookup (50% hit)** (100k queries) | `F14ValueMap` AMAC: **299 µs** (334 M/s) · `ElasticHashMap` (95% load): 2.19 ms | `hashbrown` 224 µs · `indexmap` 379 µs · `std` 916 µs | **3.06× faster than `std`**, **1.27× faster than `indexmap`** |
| **8M Lookup (200+ MiB)** (100k queries) | `F14ValueMap` scalar: **391 µs med / 394 µs mean** (416 µs max) | `hashbrown`: 278 µs med / 447 µs mean (1.47 ms max) | **3.5× tighter worst-case latency** than `hashbrown` |

### 3. Concurrent Hash Map Reads (200k keys, 50k queries/thread, `t = 1, 4, 8`)
| Implementation | `t = 1` (med) | `t = 4` (med) | `t = 8` (med) | Notes |
|---|---:|---:|---:|---|
| **`mouklib::ConcurrentF14U64Map`** | 643.5 µs | 683.2 µs | **686.2 µs** | Flat zero-contention scaling; **3.65× faster than `scc::HashMap` at `t=8`** |
| `scc::HashMap` (3.9) | 649.2 µs | 1.469 ms | 2.502 ms | Contention degrades 3.85× from `t=1` → `t=8` |
| `scc::HashIndex` (EBR, 3.9) | **359.6 µs** | **558.8 µs** | **375.0 µs** | Fastest pure-read EBR index |

### 4. Ordered Search & Succinct/Learned Indexes (1,000,000 sorted keys, 100k queries)
| Implementation | Median | Throughput | Index Footprint | Relative |
|---|---:|---:|---:|---|
| **`mouklib::STreeU32` (AVX-512 batch)** | **759.6 µs** | **131.6 Mitem/s** | ~4.3 MiB | **4.1× faster than `bbtree::get_many`, 11.5× faster than `std::BTreeMap`** |
| **`mouklib::STreeU32` (AVX-512 single)** | **1.569 ms** | **63.7 Mitem/s** | ~4.3 MiB | **2.26× faster than `bbtree::get`** |
| **`mouklib::EliasFano::next_geq`** | **2.397 ms** | **41.7 Mitem/s** | **0.89 MiB (7.50 bpe)** | **8.5× smaller than `Vec<u64>`** and faster than `binary_search` & `bbtree`! |
| `std::slice::partition_point` | 2.483 ms | 40.3 Mitem/s | 4.0 MiB (keys only) | Baseline |
| **`mouklib::PgmIndex` (AMAC + AVX-512)** | **3.118 ms** | **32.1 Mitem/s** | **2,232 bytes (93 segs!)** | **3,750× smaller index** than data; matches `bbtree::get_many` |
| `bbtree::unsync::BBTreeMap` (`get_many<16>`) | 3.117 ms | 32.1 Mitem/s | Dynamic B-tree | SOTA dynamic B-tree |
| `std::collections::BTreeMap` | 8.760 ms | 11.4 Mitem/s | Dynamic B-tree | 11.5× slower than `STree` |

### 5. Ordered Integer Sets (200k keys in `[0, 1M)`, 100k queries)
| Operation / Implementation | Median | Throughput | Relative |
|---|---:|---:|---|
| **`mouklib::BitTrie64::successor`** | **91.87 µs** | **1.088 Gitem/s** | **55.1× faster than `bbtree::BBTreeSet`, 68.8× faster than `std::BTreeSet`** |
| `bbtree::unsync::BBTreeSet::range` | 5.062 ms | 19.75 Mitem/s | — |
| `std::collections::BTreeSet::range` | 6.321 ms | 15.81 Mitem/s | — |
| **`mouklib::BitTrie64::contains`** | **35.08 µs** | **2.850 Gitem/s** | **8.18× faster than `roaring::RoaringBitmap`** |
| `roaring::RoaringBitmap::contains` (0.12) | 286.9 µs | 348.4 Mitem/s | — |

### 6. Probabilistic Filters, Streaming Statistics & Sampling
| Benchmark (100k items/ops) | `mouklib` (median) | Throughput | SOTA Opponent / Notes |
|---|---:|---:|---|
| **Dynamic Bloom (500k keys)** | **`BlockedSimdBloom` (AVX2): 109.9 µs** | **909 Mitem/s** | **7.46× faster than `fastbloom`** (820.1 µs) — ~1.1 ns/query |
| **Static 9-bit Filter (500k keys)** | **`BinaryFuse8`: 184.3 µs** | **542 Mitem/s** | **1.05× faster than `xorf::BinaryFuse8`** (193.1 µs) |
| **Weighted Discrete Sampling (4,096 weights)** | **`AliasTable`: 240.6 µs** | **415.5 Mitem/s** | **4.08× faster than CDF binary search** (982.9 µs) — ~2.4 ns/draw |
| **Distinct Count (p=12, 4 KiB)** | **`UltraLogLog`: 140.9 µs** | **710 Mitem/s** | VLDB '24 ($d=2$, 28% smaller than HLL), ≤ 1.0% error |
| **Frequency Sketch (CU-CMS)** | **`CountMinCu`: 525.5 µs** | **190.2 Mitem/s** | ~5.2 ns/update, 5×–10× tighter than classic CMS |
| **Sliding-Window Sum (DGIM)** | **`ExponentialHistogram`: 914.0 µs** | **109.4 Mitem/s** | ~9.1 ns/update, provable $\le \varepsilon$ relative error |
| **Streaming Quantiles (tail-accurate)** | **`TDigest`: 1.167 ms** | **85.7 Mitem/s** | **1.40× faster than `tdigest` crate** (1.633 ms) |
| **Bounded-Memory Relative Quantiles** | **`UddSketch` (256 bkts): 1.343 ms** | **74.4 Mitem/s** | ~13.4 ns/update, strict memory cap + exact value-error bound |
| **Distribution-Free Rank Quantiles** | **`KllSketch` ($k=200$): 2.397 ms** | **41.7 Mitem/s** | Generic `Ord + Clone`, optimal worst-case rank error |
| **Weighted Top-$k$ Heavy Hitters** | **`WeightedHeavyHitters`: 2.633 ms** | **38.0 Mitem/s** | Zipf-skewed weighted stream, zero false negatives |

### 7. SIMD Processing Kernels & Sorting (1M `u32`, 50% worst-case selectivity)
| Kernel | `mouklib` | SOTA / Baseline | Speedup |
|---|---:|---:|---:|
| **`ops::filter_gt_u32` (AVX-512 `VPCOMPRESSD`)** | **78.13 µs (12.79 Gitem/s = 51.2 GB/s)** | Scalar: 2.714 ms | **34.7× faster** |
| **`ops::partition_u32` (AVX-512 dual compress)** | **185.8 µs best / 247 µs med** | Scalar: 2.898 ms | **11.7×–15.6× faster** |
| **`ops::radix_sort_u32` (3-pass 11-11-10)** | **1.951 ms (512 Mitem/s)** | `radsort`: 2.219 ms · `std::sort_unstable`: 9.209 ms | **1.14× faster than `radsort`**, **4.72× faster than `std`** |
| **`ops::intersect_sorted_u32` (AVX-512 + gallop)** | **316.6 µs (1.54 Gitem/s)** | Scalar merge: 1.440 ms (`roaring`: 107 µs compressed) | **4.55× faster than scalar** |
| **`ops::prefix_sum_u32_in_place` (AVX-512F+BW)** | **172.0 µs (5.81 Gitem/s)** | Scalar: 241.5 µs | **1.40× faster** |

### 8. Prefix Maps & Storage Engine MemTable Workloads (100k 67-byte shared-prefix URLs)
| Workload | `mouklib::ArtMap` | `blart::TreeMap` | `bbtree::BBTreeMap` | `std::BTreeMap` | Verdict |
|---|---:|---:|---:|---:|---|
| **Point Lookup (50k AMAC)** | **1.632 ms** (30.6 M/s) | — | — | — | **5.74× faster than `std`**, **2.38× faster than `blart`**, **4.55× faster than `bbtree`** |
| **Point Lookup (50k scalar)** | **2.129 ms** (23.5 M/s) | 3.885 ms | 7.424 ms | 9.366 ms | **4.40× faster than `std`**, **1.82× faster than `blart`**, **3.49× faster than `bbtree`** |
| **MemTable Insert (100k writes)** | **10.72 ms** (9.33 M/s) | 14.39 ms | 18.97 ms | 18.28 ms | **1.71× faster than `std`**, **1.34× faster than `blart`**, **1.77× faster than `bbtree`** |
| **Short Range Scan (10k × 32)** | 4.752 ms (67.3 M/s) | — | **2.798 ms** | 3.424 ms | Contiguous B-tree leaves lead 1.39×–1.70× on short scans |
| **Full Sorted Flush (`iter` 100k)** | **922.7 µs** (108 M/s) | 1.419 ms | **257.2 µs** | 289.9 µs | **1.54× faster than `blart`** (< 1 ms total flush); B-tree leaf arrays lead raw scan |

### 9. Built-In Zero-Dependency Hasher (`FastHasher`, default target flags — zero `RUSTFLAGS`)
| Key Size | **`mouklib::FastHasher`** | `rapidhash` (v3 / fast) | `foldhash` | `xxh3` | Result |
|---|---:|---:|---:|---:|---|
| **`u64` (200k)** | **65.61 µs** (3.05 G/s) | 69.50 µs (2.88 G/s) | **65.34 µs** (3.06 G/s) | — | Ties `foldhash` (within 0.4%), **1.06× faster** than `rapidhash::fast` |
| **`64 B` (50k)** | **57.59 µs** (**55.6 GB/s**) | 68.36 µs (46.8 GB/s) | 93.66 µs (34.2 GB/s) | 79.70 µs (40.2 GB/s) | **1.63× faster than `foldhash`**, **1.19× faster than `rapidhash`**, **1.38× faster than `xxh3`** |
| **`256 B` (50k)** | **188.5 µs** (**67.9 GB/s**) | 282.8 µs (45.3 GB/s) | 245.8 µs (52.1 GB/s) | 346.1 µs (37.0 GB/s) | **1.50× faster than `rapidhash`**, **1.30× faster than `foldhash`**, **1.84× faster than `xxh3`** |
| **`4 KiB` (10k = 40 MiB)** | **545.0 µs** (**75.1 GB/s**) | 1.005 ms (40.8 GB/s) | 1.427 ms (28.7 GB/s) | 1.480 ms (27.7 GB/s) | **2.62× faster than `foldhash`**, **1.84× faster than `rapidhash`**, **2.72× faster than `xxh3`** |

### 10. Storage Fabric SOTA: VectorCDC, Prolly Diff, Rateless IBLT, Grafite/Memento, S3-FIFO & Leap
| Benchmark | `mouklib` (median) | Throughput / Bandwidth | Opponent / Notes |
|---|---:|---:|---|
| **Content-Defined Chunking (16 MiB, 8 KiB avg)** | **`VramCdc` (FAST '25 AVX-512): 161.2 µs** | **104.0 GB/s** (peak **105.9 GB/s**) | **30.1× faster than `FastCdc`** (`4.851 ms`, 3.46 GB/s) — identical shift-invariant dedup! |
| **Merkle Tree Diff (50k keys, 50 mutations)** | **`ProllyTree::diff` (BLAKE3): 17.94 µs** | **2.79 Gitem/s equiv.** | **12.0× faster than `std::BTreeMap` full scan** (`215.9 µs`); skips identical subtrees in $O(1)$ |
| **Dynamic Range Filter (50k adversarial queries)** | **`MementoFilter` (SIGMOD '25): 380.2 µs** | **131.4 Mquery/s** | ~7.6 ns/range query; supports dynamic `insert`/`remove` |
| **Static Range Filter (50k adversarial queries)** | **`GrafiteFilter` (SIGMOD '24): 1.253 ms** | **39.9 Mquery/s** | ~25.0 ns/range query on `EliasFano`; provable $\text{FPP} \le \ell / 2^{B-2}$ |
| **1-RTT Set Reconciliation (10k vs 10k, $d=200$)** | **`RatelessEncoder` + `Decoder` (SIGCOMM '24): 9.346 ms** | **~1.35× $d$ coded symbols** | Zero prior estimate of $d$; exact recovery of `(local_only, remote_only)` |
| **Scan-Resistant Caching (200k Zipf + 20% scans)** | **`S3FifoCache` (SOSP '23): 2.505 ms** · `SieveCache`: **1.596 ms** | **79.8 M/s** · **125.2 M/s** | Immutable `&self` hits; S3-FIFO protects hot set from sequential scans |
| **Flash-Wear-Reducing Cache (50k ops)** | **`KangarooCache` (SOSP '21): 10.22 ms** | **4.89 M/s** | Coalesced KLog→KSet threshold admission cuts SSD flash writes **3×–5×** |
| **Noisy Strided WAN/NVMe Prefetcher (100k ops)** | **`LeapPrefetcher` (ATC '20): 773.1 µs** | **129.3 M/s** | ~7.7 ns/access, $O(1)$ space Boyer-Moore majority stride detection |
| **BLAKE3-256 (1 KiB node × 1,000)** | **`blake3_hash_portable`: 751.9 µs** | **1.36 GB/s** | **1.35× faster than official `blake3` crate** (`1.013 ms`, 1.01 GB/s) on single-chunk nodes! |
| **BLAKE3-256 (16 KiB extent × 200)** | **`--features blake3`: 278.5 µs** | **11.76 GB/s** | **8.9× faster** than portable (`2.483 ms`, 1.32 GB/s) on multi-chunk extents; bit-identical roots |

### 11. Branchless $k$-Way Merge (`k = 32` sorted runs, `divan` + `perf stat`)
| Workload (`k = 32`) | Implementation | Median | Throughput | Cycles/elem | Branch Miss/elem | Result |
|---|---|---:|---:|---:|---:|---|
| **`u64` (320k)** | **`mouklib::merge::LoserTree`** | **1.728 ms** | **185.1 Mitem/s** | **30.4** | **0.007** | **3.81× faster than `BinaryHeap`, 3.14× faster than branching tree, 1.66× faster than `sort_unstable`** |
| **`u64` (320k)** | `concat + slice::sort_unstable` | 2.871 ms | 111.4 Mitem/s | 50.9 | 0.419 | Baseline sort |
| **`u64` (320k)** | Naive branching loser tree | 5.428 ms | 58.94 Mitem/s | 95.1 | 2.513 | Unpredictable 50/50 branches (`log2(32)/2 = 2.5`) |
| **`u64` (320k)** | `std::collections::BinaryHeap` | 6.575 ms | 48.66 Mitem/s | 115.2 | 1.141 | 2 comparisons/level + dependent child loads |
| **`u128` (320k)** | **`mouklib::merge::LoserTree`** | **2.202 ms** | **145.3 Mitem/s** | **39.4** | **0.007** | **3.47× faster than `BinaryHeap`** (IPC 4.18) |
| **`u128` (320k)** | `std::collections::BinaryHeap` | 7.643 ms | 41.86 Mitem/s | 133.7 | 1.148 | Baseline min-heap |
| **56B S3 keys (80k)** | **`mouklib::merge::PrefixLoserTree`** | **1.619 ms** | **49.39 Mitem/s** | **139.7** | **0.111** | **2.83× faster than `BinaryHeap`** (16B prefix nodes, stationary payloads) |
| **56B S3 keys (80k)** | `std::collections::BinaryHeap` | 4.575 ms | 17.48 Mitem/s | 332.1 | 1.242 | Full slice `memcmp` + payload swaps |

### 12. Dynamic Graphs, UFO Trees, Persistent CoW B+ Tree & Graph Kernels
| Benchmark | `mouklib` (median) | SOTA / Baseline (median) | Speedup / Verdict |
|---|---:|---:|---|
| **Factory 4,096 cols / 1M sinks (gen off + on + 1 far wake)** | **`DynamicGraph` + `CowBTreeMap`: 640.8 ns** | Full DFS rebuild + `Arc<BTreeMap>`: 49.51 ms | **77,260× faster** (`DynamicGraph` monoid update + $O(k \log(V/k))$ sparse wakeup + $O(\log_{32} N)$ CoW balance write) |
| **Line 65,536 cols (cut + rejoin middle)** | **`DynamicGraph`: 671.8 ns** (13.75 µs max) | Full DFS: 323.8 µs · `DTree`: 213.0 µs | **482× faster than DFS**, **317× faster than `DTree`** (HDT Phase A fast-skip keeps worst-case < 14 µs!) |
| **Mesh 4,096 cols (interior cycle edge edit)** | **`DynamicGraph`: 60.8 ns** · **`DTree`: 369.8 ns** | Full DFS: 25.61 µs | **421× faster (`DynamicGraph`) / 69× faster (`DTree`)** |
| **CoW Map: 10k lookups in 65k keys** | **`CowBTreeMap`: 274.6 µs** (36.4 M/s) | `imbl::OrdMap`: 337.5 µs · `std::BTreeMap`: 557.5 µs | **1.23× faster than `imbl`**, **2.03× faster than `std`** |
| **CoW Map: 256 sorted writes (shared 65k snap)** | **`CowBTreeMap::update_sorted_batch`: 23.89 µs** | `imbl::OrdMap`: 35.64 µs | **1.49× faster than `imbl::OrdMap`** (10.71 Mitem/s) |
| **CoW Map: 1 write (shared 65k snap)** | **`CowBTreeMap`: 330.8 ns** | `Arc<std::BTreeMap>`: 130.2 µs · `imbl`: 310.8 ns | **394× faster than `Arc<std::BTreeMap>`**, matches `imbl` |
| **UFO Tree: path min + LCA + nearest marked (32k)** | **`UfoForest<MinU64>`: 811.8 ns** | Linear scan (path only): 8.044 µs | **9.9× faster while running 3 queries at once** |
| **UFO Tree: 10,000-leaf hub cut + relink + nearest** | **`UfoForest<SumU64>`: 110.8 ns** | — | Unbounded fan-out `raked_treap` avoids touching 9,999 sibling leaves |
| **Shortest Paths (25,600 V, 128k weighted E)** | **`dijkstra_radix` (`CsrGraph`): 1.733 ms** | `petgraph::dijkstra`: 3.000 ms · `BinaryHeap`: 2.255 ms | **1.73× faster than `petgraph`**, **1.30× faster than `BinaryHeap`** |
| **Incremental DAG Cycle Check (500 V, 2k E)** | **`DynamicDag` warm: 36.81 µs** · **cold: 87.05 µs** | `petgraph::is_cyclic_directed`: 4.798 ms | **130× faster (warm hints)** / **55× faster (cold)** than `petgraph` |
| **Triangle Counting (4,000 V, 88k E)** | **`CsrGraph::count_triangles`: 1.388 ms** | Scalar merge-join: 2.572 ms | **1.85× faster** via degree-oriented L1 bitset (Schank–Wagner) |

### 13. Procedural Worldgen, 7D Spatial R-Tree, Voxel Kernels, 3D Broadphase & Tick Calendars
| Benchmark | `mouklib` (median) | SOTA / Scalar Baseline (median) | Speedup / Verdict |
|---|---:|---:|---|
| **9-Octave 3D Density Y-Sheet (`16 × 96`)** | **`PerlinOctaveStack` (VBMI): 15.38 µs** (99.8 M/s) | Scalar 0-ULP Perlin: 242.4 µs | **15.8× faster** (0-ULP bit-exact, 4-ZMM in-register perms, zero gathers) |
| **High-Freq Multi-Cell Perlin (`64` samples)** | **`PerlinLayer` (VBMI): 169.8 ns** (377 M/s) | Scalar 0-ULP Perlin: 1.141 µs | **6.72× faster** (0-ULP, cell changes every sample!) |
| **Low-Freq Single-Cell Perlin (`64` samples)** | **`PerlinLayer` (AVX-512): 86.8 ns** (737 M/s) | Scalar 0-ULP Perlin: 1.131 µs | **13.0× faster** (0-ULP bit-exact) |
| **Cubic Spline Intervals (`16k` lookups, 24 knots)** | **`spline_find_intervals_x16`: 9.87 µs** (1.62 G/s) | Vanilla `Mth.binarySearch`: 225.3 µs | **22.8× faster** (0-diff exact including `NaN` & `-0.0`) |
| **7D Climate R-Tree (`2,500` boxes, 2k random)** | **`SoaRTree` (16-way): 1.40 ms** · **(19-way Vanilla): 1.75 ms** | AoS scalar 19-way R-Tree: 19.48 ms | **13.9× faster (16-way)** / **11.1× faster (19-way Vanilla exact tie-breaks)** |
| **7D Climate R-Tree (`2,500` boxes, 2k coherent walk)** | **`SoaRTree` + `RTreeCursor`: 621.2 µs** (3.22 M/s) | AoS scalar + cursor: 3.838 ms | **6.18× faster** (0-diff exact) |
| **Anvil 4-Bit Nibble Pack (`256 KiB` → `128 KiB`)** | **`voxel::pack_nibbles_u8`: 1.92 µs** (**136.2 GB/s**) | Scalar nibble pack: 101.3 µs (2.59 GB/s) | **52.7× faster** (`vpmaddubsw` + `vpmovwb`, simultaneous zero-section check) |
| **Dense Sky-Light Top-Down Sweep (`34k` voxels)** | **`voxel::sky_sweep_row_u8`: 1.75 µs** (**19.9 GB/s**) | Scalar sky sweep: 19.77 µs | **11.3× faster** (64 cols/iter, 1-cycle dead-block skip) |
| **Dense Sky Boundary Seeding (`34k` voxels)** | **`voxel::collect_sky_boundary_x`: 3.41 µs** (**9.9 GB/s**) | Scalar 4-neighbor scan: 24.99 µs | **7.3× faster** (64 voxels/iter + `tzcnt` emit) |
| **3D Aquifer Voronoi Top-3 (`12` sites × `4k`)** | **`voxel::voronoi_3d_nearest3`: 20.28 µs** (**202 Mq/s**) | Scalar top-3 scan: 56.98 µs | **2.81× faster** (`4.95 ns/query`, 9-op branchless XMM sorting network) |
| **Static 3D Broadphase (`2,000` boxes, 2k overlaps)** | **`spatial::Bvh3D`: 40.08 µs** (49.9 M/s) · `AabbIndex3D`: 379.8 µs | AoS scalar `Vec<Aabb3D>`: 1.744 ms | **43.5× faster (`Bvh3D`)** / **4.59× faster (`AabbIndex3D`)** |
| **Dynamic Jigsaw `can_fit` (`256` boxes, 2k probes)** | **`spatial::AabbIndex3D`: 46.87 µs** (42.7 M/s) | AoS scalar `Vec<Aabb3D>`: 185.9 µs | **3.97× faster** (`23.4 ns/probe`, $O(1)$ `push`/`truncate`, zero rebuild) |
| **Mixed-Delay Tick Calendar (`100k` scheduled ticks)** | **`timing_wheel::TimingWheel`: 1.188 ms** (84.1 M/s) | 128-ring+BTreeMap: 2.799 ms · `BTreeMap`: 4.857 ms | **2.36× faster than ring+BTreeMap**, **4.09× faster than `std::BTreeMap`** |

### 14. Counter-Based Randomness, 2-D Point Maps & Ordered Hash Maps
Nanoseconds per item, median. "Cold" tables are larger than L3 (140–260 MiB) and every round asks for other keys; "in turn" means that each lookup waits for the one before it. The table includes the cases that each type loses.

| Benchmark | `mouklib` | Baselines | Result |
|---|---:|---:|---|
| **Philox4x64-10**, one word per counter | **`first_words_into`: 2.11** (batches of 4: 5.10) | `block` in a loop: 5.20 | **2.5× faster**; no gain in batches under 8 |
| **Philox4x64-10**, whole blocks | **`blocks_into`: 2.35** | `block` in a loop: 5.97 | **2.5× faster** |
| **4,096 maps of 21×21 points**, cold lookups in turn | **`GridMap`: 117** · known 16 ahead (`prefetch`): **17.2** | `F14ValueMap` 130 · `BTreeMap` 236 | **2.0× faster than `BTreeMap`**, 13.7× when prefetched |
| Same, 3×3 neighbours at a time | **`GridMap`: 30.3** | `F14ValueMap` 34.6 · `BTreeMap` 97.9 | **3.2× faster than `BTreeMap`** |
| Same, every entry in key order | **`GridMap`: 4.65** | `BTreeMap` 15.3 | **3.3× faster** |
| Same, square of keys moving on (insert + remove) | `GridMap`: 50.0 | `F14ValueMap` **36.6** · `BTreeMap` 61.3 | 1.2× faster than `BTreeMap`, slower than hashing |
| **4 such maps, all in L2**: in turn / 3×3 / iterate | `GridMap`: **9.01** / 4.02 / 1.32 | `F14ValueMap` 10.5 / **3.83** / – · `BTreeMap` 35.8 / 23.1 / **0.75** | iteration in cache is slower than `BTreeMap` |
| **1,400×1,400 points**, cold: in turn / batch | **`GridMap`: 103 / 5.91** | `F14ValueMap` 118 / 16.5 · `BTreeMap` 292 / – | **2.8× faster than `BTreeMap`** |
| 1M points alone in their tiles: lookup in turn | `GridMap`: 398 | `F14ValueMap` **106** · `BTreeMap` 234 | **1.7× slower than `BTreeMap`**: not for scattered keys |
| **1M entries of 256 B**, cold lookups in turn | `F14OrderedMap`: 145 | `F14ValueMap` **126** · `BTreeMap` 270 | 1.9× faster than `BTreeMap` |
| Same, announced 16 at a time (`warm`) | **`F14OrderedMap`: 27.4** | `F14ValueMap::get_batch_into` 45.5 | **5.3× faster than in turn** |
| Same, every entry in key order | `F14OrderedMap`: 37.1 · after `sort()`: **1.40** | `BTreeMap` 17.5 | 2.1× slower than `BTreeMap` unless sorted |
| Same, remove + insert | `F14OrderedMap`: 124 | `F14ValueMap` **88.0** · `BTreeMap` 471 | 3.8× faster than `BTreeMap` |

`GridMap` counts bits on every lookup. These figures are for default target flags; with `-C target-cpu=x86-64-v2` or later, which has `popcnt`, lookups in L2 take 6.75 (in turn) and 2.77 (3×3).

### 15. Mapped Indexes, Compressed Bitmaps & Persistent Versions

These numbers come from a **different machine** than the ones above: a 4-core cloud VM (Intel Xeon with AVX-512 VBMI2, 2.1 GHz), Rust 1.100. It is a shared host, and single results vary by 10% to 30%. Reproduce with `cd benches/storage && cargo run --release` (needs a C compiler for CRoaring).

**Intersecting two random `u32` sets below 2^24.** *Count* only counts matches, *list* writes them to a `Vec`. "2.4×" means that `StrataBitmap` is 2.4 times as fast.

| Sizes | Count: `StrataBitmap` | vs `roaring` | vs CRoaring | List: `StrataBitmap` | vs `roaring` | vs CRoaring | Bits per value: `StrataBitmap` / `EliasFano` / Roaring |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1k × 1k | 0.49 µs | 5.9× | 6.5× | 0.50 µs | 11× | 18× | 18.0 / 16.9 / 31.8 |
| 4k × 4k | 2.55 µs | 2.5× | 2.4× | 2.60 µs | 3.2× | 4.9× | 16.6 / 14.8 / 20.0 |
| 8k × 8k | 13.6 µs | **0.62×** | **0.53×** | 14.1 µs | **0.76×** | 1.1× | 16.4 / 13.5 / 18.0 |
| 16k × 16k | 15.3 µs | **0.85×** | **0.60×** | 16.2 µs | 1.1× | 1.3× | 14.3 / 12.5 / 17.0 |
| 32k × 32k | 23.3 µs | 1.1× | **0.60×** | 26.9 µs | 1.5× | 1.6× | 12.3 / 11.5 / 16.5 |
| 65k × 65k | 39.0 µs | 1.4× | **0.93×** | 50.4 µs | 1.5× | 1.7× | 11.1 / 10.5 / 16.3 |
| 130k × 130k | 60.5 µs | 1.9× | 1.4× | 80.3 µs | 1.9× | 2.1× | 9.8 / 9.5 / 16.1 |
| 260k × 260k | 99.6 µs | 2.4× | 1.7× | 135 µs | 2.1× | 2.5× | 9.1 / 8.5 / 16.1 |
| 1M × 1M | 316 µs | 2.9× | 2.1× | 815 µs | 1.5× | 1.6× | 6.6 / 6.5 / 16.0 |
| 3.7M × 3.7M | 138 µs | 1.9× | **0.88×** | 590 µs | 10× | 1.4× | 4.5 / 4.7 / 4.5 |
| 1k × 130k | 17.9 µs | **0.77×** | **0.75×** | 18.5 µs | **0.89×** | **0.93×** | |
| 1k × 1M | 16.4 µs | 1.3× | 2.8× | 17.0 µs | 1.4× | 1.6× | |
| 20k × 1M | 209 µs | 1.7× | **0.94×** | 212 µs | 1.8× | 1.1× | |
| 130k × 1M | 273 µs | 1.7× | **0.94×** | 329 µs | 1.7× | 1.0× | |
| 130k × 130k, clustered | 50.1 µs | 3.4× | 2.3× | 82.5 µs | 2.3× | 1.6× | 5.2 / 9.5 / 8.8 |
| 1M × 1M, clustered | 276 µs | 6.3× | 4.8× | 486 µs | 6.0× | 3.3× | 3.5 / 6.5 / 8.4 |

CRoaring is the better choice when you mostly *count* matches between sets of 30 to 250 values per 65,536.

**Real queries on real posting lists.** The 8.8M [MS MARCO](https://huggingface.co/datasets/BeIR/msmarco) passages, 2,500 of its Bing queries (2 to 16 terms, stop words kept), and the 281M postings of the 11,468 lists they are sampled from. Each query lists the passages that contain all of its terms. The competitors are the closest published designs, in their authors' code. *Clustered* renumbers the passages by recursive graph bisection, so that similar ones are neighbours.

| | Bits per posting: natural / clustered | Mean query: natural | Mean query: clustered |
|---|---:|---:|---:|
| **`StrataBitmap`** | 8.05 / 7.19 | **57.8 µs** | 38.7 µs |
| **`StrataBitmap`, `Layout::Sliced`** | 9.46 / 7.53 | 67.7 µs | **32.8 µs** |
| [Sliced](https://github.com/jermp/s_indexes) (Pibiri, 2019), with `StrataBitmap`'s query plan | 10.32 / 8.02 | 73.2 µs | 39.4 µs |
| Sliced, with its author's plan | 10.32 / 8.02 | 361 µs | 154 µs |
| CRoaring | 11.95 / 10.93 | 89.6 µs | 59.8 µs |
| `roaring` | 11.95 / 10.93 | 97.0 µs | 67.4 µs |
| [Partitioned Elias-Fano](https://github.com/ot/partitioned_elias_fano) (Ottaviano & Venturini, 2014) | **6.99 / 5.75** | 170 µs | 96.7 µs |
| [Tries](https://github.com/jpcastillog/compressed-binary-tries) (Arroyuelo & Castillo, 2022), 64-bit leaves | 25.45 / 17.76 | 449 µs | 165 µs |
| Tries, plain | 10.64 / 8.64 | 588 µs | 238 µs |

- **Choose the layout by the order of the ids.** `Layout::Sliced` stores values the way Sliced does, with a smaller directory. Use it if ids are clustered, and the default otherwise.
- **Without AVX-512,** measured by turning it off for `StrataBitmap`, Sliced and CRoaring on the same machine:

  | Without AVX-512 | Mean query: natural | Mean query: clustered |
  |---|---:|---:|
  | **`StrataBitmap`** | **76.4 µs** | 47.4 µs |
  | **`StrataBitmap`, `Layout::Sliced`** | 81.8 µs | **32.3 µs** |
  | Sliced, with `StrataBitmap`'s query plan | **76.4 µs** | 39.0 µs |
  | CRoaring | 104 µs | 60.1 µs |

  This stands in for a CPU that has only AVX2; no such CPU, AMD or ARM, was measured.
- Times vary by 5% to 10% from run to run.
- "Query plan" means intersecting the two shortest lists, then testing the matches against the rest. For CRoaring it makes little difference.

Reproduce with `benches/postings` (see its `Cargo.toml`): it fetches 1.7 GB and builds the index in about 12 minutes.

**A search daemon's query:** 4,000 posting lists with 6.7M document ids in one mapped file. Each query opens two lists where they lie and lists their common ids.

| Format | File | Median query | Mean query |
|---|---:|---:|---:|
| **`StrataBitmap` images** | **11.6 MB** | **16.7 µs** | 38.5 µs |
| CRoaring views | 15.0 MB | 18.8 µs | 33.2 µs |
| `roaring`, deserialized per query | 15.0 MB | 41.0 µs | 67.1 µs |

**Mapped indexes over 20M sorted `u64`,** each opened in a fresh process with the file in the page cache. *Query* is latency: each query waits for the one before it.

| Index | Operation | File | Open | Private memory | Query |
|---|---|---:|---:|---:|---:|
| **`EliasFano`, mapped** | `get` | 31.7 MB | 0.12 ms | 0 MB | 219 ns |
| `EliasFano`, read into memory | `get` | 31.7 MB | 21.6 ms | 30.3 MB | 304 ns |
| `sux` + ε-serde, mapped | `get` | 32.0 MB | 0.07 ms | 0 MB | **166 ns** |
| **`EliasFano`, mapped** | `next_geq` | 31.7 MB | 0.10 ms | 0 MB | **280 ns** |
| `sux` + ε-serde, mapped | `succ` | 32.0 MB | 0.07 ms | 0 MB | 301 ns |
| **`PgmIndex` and the sorted array, mapped** | `lower_bound` | 160 MB | 0.12 ms | 0 MB | **307 ns** |
| `STreeU64`, mapped | `lower_bound` | 183 MB | 0.10 ms | 0 MB | 493 ns |
| `STreeU64`, rebuilt at startup | `lower_bound` | 160 MB | 284 ms | 174.7 MB | 551 ns |
| Binary search in the mapped array | `lower_bound` | 160 MB | 0.03 ms | 0 MB | 1,153 ns |
| **`BinaryFuse8`, mapped** | `contains` | 22.5 MB | 0.11 ms | 0 MB | 81 ns |
| `xorf::BinaryFuse8Ref` on a mapped file | `contains` | 22.5 MB | 0.03 ms | 0 MB | 80 ns |
| **`GrafiteFilter`, mapped** | `may_contain` | 25.8 MB | 0.12 ms | 0 MB | 224 ns |

These keys are evenly spread, which suits `PgmIndex`: its 20M keys need 0.2 MB of index.

**Durable versions:** 1M entries of 8-byte keys and values, then 100 commits of 100 random updates, each synced to disk. `prolly-map` 0.7 on `redb` writes each version in one transaction. `redb` alone keeps only the newest version and is here as the reference for the cost of a durable commit.

| Store | Initial size | Commit | Written per commit | File growth, 100 versions | Reopen + first `get` | `get` | Diff of first and last version |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ProllyStore`** | **20.0 MB** | **4.9 ms** | **289 KB** | **28.9 MB** | **0.14 ms** | **0.87 µs** | **51 ms** |
| `prolly-map` on `redb` | 28.9 MB | 17.3 ms | 2,010 KB | 109.9 MB | 1.09 ms | 1.20 µs | 271 ms |
| `prolly-map` on its `FileNodeStore` | 68.4 MB | 61.8 ms | 712 KB | 146.5 MB | 0.25 ms | 1.15 µs | 303 ms |
| `redb`, newest version only | 16.3 MB | 2.6 ms | 623 KB | 0.7 MB | 0.24 ms | 0.59 µs | — |

**Three-way merges:** two branches of a tree of 1M entries, in memory, without conflicts. "Keys" means that half of the changes add or remove a key. `prolly-map`'s `merge` varies widely with where the changes fall; the last column applies the diff of one branch to the other as a batch, which is often faster but does not detect conflicts.

| Changes | Ours | Theirs | `ProllyTree::three_way_merge` | `prolly-map`, `merge` | `prolly-map`, `diff` + `batch` |
|---|---:|---:|---:|---:|---:|
| Values | 10 | 10 | **0.011 ms** | 1.5 ms | 0.8 ms |
| Values | 1,000 | 1,000 | **3.3 ms** | 2,839 ms | 61.5 ms |
| Values | 100,000 | 10 | **0.19 ms** | 38.8 ms | 1.9 ms |
| Values | 100,000 | 100,000 | **111 ms** | 1,139 ms | 435 ms |
| Keys | 10 | 10 | **0.026 ms** | 0.1 ms | 6.9 ms |
| Keys | 100 | 100 | **0.21 ms** | 1,764 ms | 19.4 ms |
| Keys | 100,000 | 10 | **0.33 ms** | 250 ms | 7.3 ms |

**Micro-batching, quality of the decisions:** flush costs plus the waiting time of all items, relative to the best schedule made with knowledge of all arrivals. A flush costs as much as one item waiting for 1,000 ticks. The best fixed delay is chosen separately for each row, after the fact. "Classical" is the rule of Dooly, Goldman, and Scott, which `MicroBatcher` follows with `learn(false)`.

| Arrivals | `MicroBatcher` | Classical | Delay of 100 | Delay of 500 | Best fixed delay |
|---|---:|---:|---:|---:|---:|
| Random, every 10 ticks | **1.12** | 1.13 | 1.19 | 2.23 | 1.16 (145) |
| Random, every 100 ticks | **1.21** | 1.25 | 1.74 | 1.38 | 1.32 (355) |
| Random, every 1,000 ticks | **1.41** | 1.55 | **1.41** | 1.52 | **1.41** (0) |
| Random, every 10,000 ticks | **1.05** | 1.91 | 1.14 | 1.51 | **1.05** (0) |
| Bursts of 50 | **1.18** | 1.27 | 1.22 | 4.14 | 1.20 (93) |
| Bursts of 5 on average | **1.30** | 1.61 | 1.33 | 2.26 | 1.31 (116) |
| Every 1,001 ticks exactly, the worst case of the classical rule | **1.00** | 2.00 | 1.10 | 1.50 | **1.00** (0) |
| 1,000 keys, from hot to rare | **1.20** | 1.65 | 1.33 | 1.51 | 1.32 (145) |

**Micro-batching, time per item** (median of 3 runs, which differed by up to 1.8×). All but the first column make the same batches by the classical rule. An outdated-entry heap is faster with a million keys, where most time goes into cache misses.

| Keys | Items per batch | `MicroBatcher` | `learn(false)` | Map + `BTreeSet` | Map + lazy `BinaryHeap` | Map + tokio `DelayQueue` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 16 | 78 ns | **43 ns** | 137 ns | 102 ns | 92 ns |
| 10,000 | 2 | 309 ns | **126 ns** | 266 ns | 172 ns | 260 ns |
| 10,000 | 17 | 238 ns | **100 ns** | 313 ns | 407 ns | 201 ns |
| 1,000,000 | 27 | 781 ns | 647 ns | 1,352 ns | **422 ns** | 907 ns |

### 16. Frozen dictionaries for sparse 64-bit IDs

Build a map of IDs to offsets once and open it directly from an `Image` or `Bundle`. Each entry takes 16 bytes for the key and value, plus about three bits for routing. `FrozenSetU64` omits the value. The underlying [PtrHash](https://doi.org/10.4230/LIPIcs.SEA.2025.21)-based `MphfU64` assigns one slot per member. A missing key can also name a slot, so both dictionaries check the complete key.

```rust
use mouklib::frozen::FrozenMapU64;

let offsets = FrozenMapU64::try_from_pairs([(42, 0), (9, 18)]).unwrap();
let mut values = [None; 3];
offsets.get_batch_into(&[9, 7, 42], &mut values);
assert_eq!(values, [Some(18), None, Some(0)]);
```

**Exact lookup, ns per query.** 4.5 million distinct synthetic `u64` keys, with `u64` values for the maps. Each column gives the hit rate. All methods fill the same output format for their task, and every answer is checked. PtrHash and PHastR use an array of full key/value pairs in slot order. F14 batches copy the values from the returned references.

| Method | 0% | 50% | 95% | 100% |
|---|---:|---:|---:|---:|
| FrozenMapU64 | 32.88 | 33.56 | 32.83 | 32.82 |
| FrozenMapU64 mapped | 33.18 | 33.95 | 32.77 | 32.84 |
| FrozenMapU64 mapped batch | 15.47 | 15.67 | 14.96 | 15.36 |
| BinaryFuse8 + mapped | 13.92 | 44.04 | 52.82 | 57.57 |
| hashbrown | 15.72 | 24.74 | 29.92 | 29.88 |
| F14ValueMap | 16.96 | 31.43 | 37.17 | 39.67 |
| F14ValueMap batch | 10.28 | 22.55 | 20.62 | 20.81 |
| PtrHash + pairs | 22.13 | 22.62 | 21.55 | 21.97 |
| PtrHash stream + pairs | 26.84 | 26.85 | 26.34 | 26.58 |
| PHastR + pairs | 33.93 | 33.67 | 31.67 | 33.55 |
| FrozenSetU64 | 23.93 | 25.72 | 25.13 | 25.70 |
| FrozenSetU64 batch | 13.84 | 14.15 | 13.98 | 13.75 |
| hashbrown set | 12.81 | 22.10 | 26.42 | 25.90 |

The map image occupied 73,680,128 bytes on disk and opened in 22 µs after writing. Opening reads the header. The lookup timings are for warmed mappings. At 50% hits, batching more than doubled throughput. PtrHash led scalar map lookups at that hit rate, and batched F14 won when every query missed. Construction took 787 ms for `FrozenMapU64`, 562 ms for PtrHash with pairs, 269 ms for PHastR with pairs and 103 ms for hashbrown.

**Slot assignment alone.** `MphfU64` used 1,680,000 bytes for 4.5 million keys (2.99 bits/key). The first three runs took 2.28–2.31 ns per known key. Under heavier load on the same shared machine, nine more runs ranged from 2.33 to 8.47 ns. This skips reading and verifying the key or fetching a value. Use the map timings above to estimate the cost of an exact lookup.

Reproduce with `cd benches/storage && cargo run --release -- frozen mphf`. Medians of three runs on one pinned logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1. The map benchmark rotates method order and takes the median of nine batches of 200,000 independent queries after a warmup batch. The numbers measure throughput. Dependent lookups and cold page faults can take longer.

### 17. Rank and select on compressed row masks

`HybridBitVec` stores 256 bits at a time as plain bytes, minority positions or run boundaries. It opens directly from a mapped `Image` or `Bundle`. For a live-row mask, `rank1(end)` counts live rows before `end`, and `select1(k)` finds the original row number of the zero-based live row `k`. The same operations work on deleted rows with `rank0` and `select0`.

```rust
use mouklib::hybrid::HybridBitVec;

let live = HybridBitVec::from_words(&[0b10110], 5); // rows 1, 2 and 4
assert_eq!(live.rank1(4), 2);
assert_eq!(live.select1(2), Some(4));
assert_eq!(live.select0(1), Some(3));
assert_eq!(live.get(5), None);
```

The table gives **KiB / rank1 ns / select1 ns** for 16,777,216 bits. Sizes include the query directories. All methods answered the same queries, checked against an array of positions.

| Input | HybridBitVec | sux Rank9 + Select9 | EliasFano |
|---|---:|---:|---:|
| Random, one bit set in 256 on average | 288 / 19.94 / 52.25 | 3,073 / 18.09 / 6.70 | 84 / 31.19 / 18.71 |
| Alternating runs of 4,096 bits | 224 / 15.23 / 20.71 | 3,200 / 22.27 / 76.09 | 3,840 / 88.37 / 65.91 |
| Mixed pages | 800 / 26.23 / 46.76 | 3,169 / 18.17 / 156.31 | 3,026 / 71.42 / 51.84 |
| Random, half the bits set on average | 2,272 / 45.56 / 93.10 | 3,200 / 18.59 / 85.64 | 3,840 / 87.34 / 66.24 |

Mixed pages cycle through 4,096 bits of zeros, ones, one random set bit per word and random words. The hybrid representation saves the most space on runs. Use Elias–Fano for compact sparse positions and indexed plain words for fast rank on random data. An unindexed array takes 2,048 KiB and is a good choice for access alone.

Run `cd benches/storage && cargo run --release -- hybrid`. Medians of three runs on one pinned logical CPU of a shared Ryzen 9 9900X with Rust 1.100.1. Each run rotates method order and takes the median of nine rounds of 100,000 uniform queries after warmup. Timings varied under contention, particularly `Select9` on mixed pages (70–201 ns).

### 18. Frequency counts under a memory limit (experimental)

Use `AdaptiveCountMin` for many infrequent keys. It fits four times as many short counters as a four-row `CountMinCu` with the same table size. At 255, a counter starts sharing a wider counter with up to seven other promoted counters. Sharing can inflate estimates on sustained hot workloads. Keep `CountMinCu` for those or for merging sketches.

```rust
use mouklib::count_min::AdaptiveCountMin;

let mut counts = AdaptiveCountMin::with_budget(256 * 1024);
counts.add("page A", 37);
assert!(counts.estimate("page A") >= 37);

// Begin at 16 KiB. Double at 32,768, 131,072, 524,288 and 2,097,152 updates.
let mut growing = AdaptiveCountMin::growing(16 * 1024, 256 * 1024, 32_768);
growing.add("page A", 32_768);
assert_eq!(growing.memory_bytes(), 32 * 1024);
```

The table gives **mean overcount / 99th percentile overcount / ns per update** for 4,194,304 unit updates. Each observed key contributes once to the error statistics. All three sketches finish at 256 KiB. Growth preserves errors from early collisions and briefly holds both tables during a resize.

| Stream | CountMinCu | Adaptive fixed | Adaptive growing |
|---|---:|---:|---:|
| Shifting popularity | 30.16 / 39 / 6.74 | 1.91 / 10 / 7.85 | 11.23 / 19 / 8.92 |
| Uniform over 65,536 keys | 145.64 / 166 / 13.13 | 5.48 / 26 / 13.99 | 48.79 / 69 / 13.97 |
| Uniform over 8,192 hot keys | 2.60 / 43 / 13.00 | 13.20 / 70 / 10.09 | 24.58 / 81 / 11.95 |

In each of eight phases of shifting popularity, 80% of traffic goes to a new set of 64 keys and the rest is uniform over 65,536 keys. The largest overcount on that stream was 6,552 for `CountMinCu`, 16 for the fixed adaptive table and 6,237 for the growing one. The fixed table is preferable when the full budget is available up front.

Run `cd benches/storage && cargo run --release -- frequency`. These are deterministic streams using one seed and pre-mixed hashes. Timings are medians of three runs of nine timed rounds after warmup, with rotating method order, on one pinned logical CPU of a shared Ryzen 9 9900X with Rust 1.100.1.

### 19. Exact percentiles and counts over time windows

`WaveletMatrixU32` indexes an immutable `u32` column. A stack of `HybridBitVec` levels supports exact order statistics, counts in a value range, original row access, prefix counts and finding the row of a particular occurrence. `TimeSeriesU32` adds `EliasFano` for nondecreasing timestamps. You can choose the time window **after** building the index and query it directly from an image or bundle.

```rust
use mouklib::wavelet::TimeSeriesU32;

// Latency in milliseconds. Two requests completed in second 11.
let latency = TimeSeriesU32::from_sorted(&[10, 11, 11, 12, 15], &[5, 80, 7, 60, 1]);
assert_eq!(latency.count(11..=12, 50..), 2);
assert_eq!(latency.kth_smallest(11..=12, 1), Some(60)); // median of 80, 7, 60

// Resolve timestamps once to reuse the same rows for several queries.
let rows = latency.rows(11..=12);
assert_eq!(latency.values().count(rows, 5..=10), 1);
```

Run [`cargo run --example request_latency`](examples/request_latency.rs) to combine a `FrozenMapU64` of request IDs and a `TimeSeriesU32` in one `Bundle`. The example retrieves an individual request, computes the surrounding ten seconds’ exact p95 and counts slow requests.

**Time per query in microseconds.** Each method finds both timestamp boundaries. The plain method uses binary search followed by a scan for counts or a copy into reusable scratch space and `select_nth_unstable` for p95. The mapped method queries an already resident image. We checked every result against the plain method.

| Window | Count, plain | Count, mapped | p95, plain | p95, mapped |
|---|---:|---:|---:|---:|
| 64 rows | 0.154 | 0.196 | 0.247 | 0.351 |
| 4,096 rows | 0.652 | 0.301 | 2.841 | 0.367 |
| 65,536 rows | 8.210 | 0.370 | 40.712 | 0.416 |

The input has 1,048,576 uniformly distributed 12-bit measurements, four per timestamp. The raw `u64` timestamps and `u32` values occupy 12 MiB together. The mapped file is 1.86 MiB and construction took 17.0 ms before serialization. Use plain arrays for short windows or infrequent queries. Compression depends on the data. A separate uniformly random 32-bit column required 4.44 MiB for the matrix versus 4 MiB for plain values.

Reproduce with `cd benches/storage && cargo run --release -- wavelet`. The benchmark counts values of at least 3,500 and uses nearest-rank p95. It alternates method order over nine timed rounds after warmup, using 4,096, 2,048 and 128 random windows per round respectively. Results are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.

---

### 20. Count events under a path prefix

`LoudsDictionary` assigns each distinct byte string a sorted `u32` ID. All paths starting with `img/` fall in one interval, so a single `TimeSeriesU32` query can count requests across the whole directory. No path enumeration is needed.

```rust
use mouklib::dictionary::LoudsDictionary;
use mouklib::wavelet::TimeSeriesU32;

let (paths, ids) = LoudsDictionary::encode(&["img/b", "doc", "img/a", "img/b"]);
assert_eq!(ids, [2, 0, 1, 2]); // Duplicate paths keep their original rows.
let events = TimeSeriesU32::from_sorted(&[10, 11, 12, 12], &ids);
assert_eq!(paths.prefix_range(b"img/"), 1..3);
assert_eq!(events.count(11..=12, paths.prefix_range(b"img/")), 2);
```

Use `get` for an exact ID, `key_into` to recover a name in a reusable buffer and `for_each_prefix` for a sorted scan. Empty keys and arbitrary binary strings work. **IDs belong to a snapshot.** Changing the set of names can renumber them. Run [`cargo run --example path_events`](examples/path_events.rs) to store the dictionary, time series and a `FrozenMapU64` from request IDs to rows together in one `Bundle`.

**Space and construction.** On 131,072 sorted 43-byte paths across 512 tenants, the dictionary took 5.94 ms to build and 0.90 MiB on disk. Packed paths with 32-bit offsets used 5.88 MiB. Prefix sharing matters. For 131,072 random 16-byte keys, the dictionary used 2.18 MiB versus 2 MiB for fixed-width keys.

**Median time per query in microseconds.** Each tenant prefix covers 256 distinct paths. The last two rows include finding both timestamp boundaries and counting matching events in a column of 1,048,576 random path IDs, four per timestamp. The packed baseline scans the selected IDs. The mapped dictionary uses `TimeSeriesU32` for those counts.

| Query | Packed sorted paths | Mapped dictionary |
|---|---:|---:|
| Exact miss | 0.721 | 0.485 |
| Exact hit | 0.823 | 0.660 |
| Prefix count | 0.495 | 0.290 |
| Prefix count over 64 events | 0.683 | 0.762 |
| Prefix count over 65,536 events | 18.415 | 1.975 |

For exact hits, `ArtMap` was faster at 0.297 µs. We also tried a `FrozenMapU64` from byte hashes to IDs, verifying each candidate against the full key. It cut misses to 0.064 µs but raised hit time to 1.018 µs and added 2.05 MiB. This extra index stays in the benchmark.

Reproduce with `cd benches/storage && cargo run --release -- dictionary`. The benchmark checks answers against the known keys and plain scans, warms the mapped file, then rotates method order over nine timed rounds. Each round uses 8,192 exact or prefix queries per workload and 256 queries per window size. Figures are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.

---

### 21. Find documents by tags or tokens

Use `search::InvertedIndex` when a document has several tags and queries need the matching document IDs. Supply application-defined tokens as byte strings. Case folding and tokenization are up to the caller. Repeated pairs collapse to one posting.

```rust
use mouklib::search::{InvertedIndex, StrataBitmap};

let tags = InvertedIndex::from_pairs(&[
    ("book", 10), ("book", 27), ("topic:db", 10),
    ("topic:db", 42), ("topic:io", 27), ("topic:io", 42),
]);
assert_eq!(tags.search_all(&["book", "topic:db"]), [10]);
assert_eq!(tags.intersection_len(b"book", b"topic:db"), 1);
assert_eq!(tags.search_any(&["topic:db", "topic:io"]), [10, 27, 42]);
let mut matches = tags.search_prefix(b"topic:");
StrataBitmap::from_sorted(&[10, 42]).retain_common(&mut matches);
assert_eq!(matches, [10, 42]);
```

Run [`cargo run --example catalog_search`](examples/catalog_search.rs) to bundle a tag index with a product availability mask. For a sorted vocabulary and sorted, unique postings, `from_sorted` avoids sorting the pairs. Reuse a results buffer with `search_all_into`. Unions and prefix searches use scratch space proportional to the sum of the selected posting counts. For a wide prefix, `dictionary().prefix_range` and `postings` let you process one list at a time.

**Space and construction.** For 8,256 terms and 1,114,845 distinct postings, building from sorted lists took 9.06 ms. The complete mapped file used **1.26 MiB**. Packed terms with 32-bit offsets and plain IDs used 4.45 MiB. The same vocabulary and offsets with serialized Roaring lists used 2.63 MiB. The index chose bitmaps for the 64 common terms and packed IDs for all 8,192 rare terms.

**Median microseconds per two-term count**, including both term lookups. The packed implementation uses a merge for similar list lengths and binary search for skewed pairs. Roaring uses the packed vocabulary and in-memory `roaring::RoaringBitmap` sets. The mapped index queries a resident file.

| Terms | Packed IDs | Roaring | Mapped index |
|---|---:|---:|---:|
| Common + common | 86.714 | 8.954 | **3.259** |
| Common + rare | **0.670** | 0.753 | 0.700 |
| Rare + rare | **0.287** | 0.375 | 0.427 |

The compressed intersection paid off most for two common terms. For two rare terms, lookup overhead dominated. Reproduce with `cd benches/storage && cargo run --release -- inverted`. Common and rare terms use 16,384 and 12 uniform draws respectively from 262,144 document IDs before deduplication. Each round uses 256 common pairs, 2,048 mixed pairs and 4,096 rare pairs. The benchmark checks IDs and counts, warms the file and rotates method order across nine timed rounds. Results are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.

---

## Where to Use What (Quick Selection Guide)

| Problem | Reach For | Why (and When to Pick the Alternative) |
|---|---|---|
| Fully-dynamic graph **with cycles** + component totals (`supply`, `active_sinks`) or adversarial long lines | `mouklib::dynamic_graph::DynamicGraph` | $O(1)$ cycle-edge delete, $O(\log V)$ monoid update, $O(k \log(V/k))$ sparse predicate descent, $O(\log^2 V)$ worst-case cuts. Use `EulerTourForest` if your graph is always acyclic. |
| Connectivity-only dense meshes / spatial grids with minimum RAM | `mouklib::dynamic_graph::DTree` | ~24 B/vertex single-level spanning forest with $S_d$-minimizing shortcuts. Avoid on adversarial long lines (use `DynamicGraph`). |
| Dynamic **tree/forest** needing **path queries** (resistance, bottleneck `min`), **rooted subtree queries**, LCA, or **nearest marked vertex** | `mouklib::ufo_tree::UfoForest` | $O(\log V)$ for all queries simultaneously, handles 10k-degree hubs without ternarization, supports batch `link`/`cut`. Use `DynamicGraph` if cycles exist. |
| In-memory **persistent snapshots** (`clone()` = $O(1)$) with sparse or sorted-batch writes | `mouklib::cow_btree::CowBTreeMap` | Zero BLAKE3 overhead, 2× faster reads than `std::BTreeMap`, 394× faster shared writes than `Arc<BTreeMap>`. Use `ProllyTree` if you need Merkle proofs or WAN `diff`/`three_way_merge`. |
| Versions, snapshots, or branches that must **survive a restart** and share storage | `mouklib::prolly::ProllyStore` | A commit writes only changed nodes with one `fsync`; old versions open instantly and `diff` skips what they share. If you only need the newest version, `redb` commits and reads faster. |
| Compressed `u32` sets (posting lists, facets) **built once, intersected often** | `mouklib::strata::StrataBitmap` | Smaller than Roaring and usually faster to intersect, with AVX-512 VBMI2 or AVX2. Pick `Layout::Sliced` if similar items have neighbouring ids. Use `roaring` for sets that change, CRoaring for mostly counting at 30–250 values per 65,536. |
| Find documents by multiple tags | `mouklib::search::InvertedIndex` | Intersect exact terms or take the union under a prefix. Filter the sorted results with a separate availability mask. |
| Count events with a shared path prefix in a time window | `mouklib::dictionary::LoudsDictionary` + `mouklib::wavelet::TimeSeriesU32` | Turn a prefix into a single interval of sorted IDs. Use `ArtMap` when keys change frequently. |
| Exact p95 or threshold counts in historical windows | `mouklib::wavelet::{WaveletMatrixU32, TimeSeriesU32}` | Use the matrix for row ranges and the series for timestamp bounds. Choose `KllSketch` for streaming estimates. |
| Count live rows or find the position of the k-th live or deleted row | `mouklib::hybrid::HybridBitVec` | Compress runs and mixed regions. Use `EliasFano` for globally sparse position lists. |
| Exact lookup of immutable, sparse 64-bit IDs | `mouklib::frozen::{FrozenMapU64, FrozenSetU64}` | Map an index file and query it directly. Use a slice for dense IDs, F14 for writes, or `STreeU64` for ranges. |
| Large static indexes in a daemon that must **start fast and stay small** | `mouklib::image::{Image, Bundle}` + any `Mappable` | Queried in the mapped file; the kernel shares and evicts the pages. `PgmIndex` + `SharedSlice` for sorted keys, `EliasFano` if they must be small, `BinaryFuse8` or `GrafiteFilter` in front of either. |
| Incremental DAG cycle detection & live topological order (plugin call graphs, recipe/build DAGs) | `mouklib::graph::DynamicDag` | $O(1)$ forward edges + warm-start order hints (**130× faster than `petgraph`**). |
| Mutable sorted-neighborhood graphs or static CSR analytics (Dijkstra, bridges, triangles) | `mouklib::graph::PackedGraph` / `CsrGraph` | Sortledton/CPMA-style 64-elem hub blocks (`PackedGraph`) freezing cleanly into `CsrGraph` for `dijkstra_radix`, iterative Tarjan `bridges`/`articulation_points`/`biconnected_components`, and `count_triangles`. |
| Deterministic 0-ULP 3D Perlin noise, multi-octave terrain columns & cubic splines | `mouklib::noise::PerlinLayer` / `PerlinOctaveStack` / `spline_find_intervals_x16` | Strictly non-FMA IEEE-754 bit-exact across x86-64/AArch64 with AVX-512 VBMI 4-ZMM in-register permutation tables (**6.7×–22.8× faster**), keeping caller crates `#![forbid(unsafe_code)]`. |
| High-dimensional ($D \le 16$) exact integer nearest-hyperbox search (e.g., 7D climate biomes) | `mouklib::rtree::SoaRTree` | Half-interleaved 16-wide SoA AVX-512/AVX2 evaluation with exact `i64` squared distance & left-to-right tie-breaking (`build_vanilla` = 19-way Vanilla exact; `build` = 16-way native ZMM). |
| Dense voxel lighting sweeps, boundary seeding, Anvil nibble packing & 3D Voronoi top-3 | `mouklib::voxel` | 64-voxel AVX-512BW lighting & **136 GB/s** nibble packing + branchless 16-wide 9-op sorting-network Voronoi (`4.95 ns/query`). |
| Dynamic/incremental 3D AABB overlap checks (`N <= 512`) vs large static 3D broadphase (`N > 256`) | `mouklib::spatial::AabbIndex3D` vs `Bvh3D` | Use `AabbIndex3D` for $O(1)$ `push`/`truncate` (Jigsaw `FreeSpace`, **3.97× faster**); use `Bvh3D` for static world-scale overlap queries (**43.5× faster**). |
| Discrete-tick simulation calendars & timeout schedulers with exact per-tick FIFO | `mouklib::timing_wheel::TimingWheel` | 4-level 64-ary XOR-prefix bitmask wheel ($O(1)$ `push`, 1-cycle `tzcnt` `next_due`, covers 16.7M ticks without `BTreeMap` churn). |
| **Batching** writes, `fsync`s, requests, or logs per key at rates that vary | `mouklib::micro_batcher::MicroBatcher` | Give it the cost of a flush instead of a delay. `Policy::learn(false)` takes 1.2× to 2.5× less time per item and usually makes worse batches. Use `TimingWheel` if due times are fixed in advance |
| Values at clustered 2-D integer points (chunk columns, map tiles), read by point and listed in order | `mouklib::grid_map::GridMap` | One cache line of index per 16×16 points, ordered iteration, `prefetch` across many maps. Use `F14ValueMap` when order does not matter and keys come and go constantly, `std::BTreeMap` when most points are alone in their tile. |
| Hash-speed lookups, but listings must be reproducible (deterministic simulations, stable logs) | `mouklib::f14::F14OrderedMap` | Iterates in key order whatever the hasher or history, and `warm(keys)` overlaps the DRAM waits of lookups that are known in advance. Use `BTreeMap` if you list after every change. |
| Random numbers that must not depend on call order, thread count or replay position | `mouklib::philox::Philox4x64` | Pure function from counter to bits, compatible with Random123. A sequential generator is cheaper when a stream is all you need. |

---

## Quick Start

Add `mouklib` to your `Cargo.toml` (**zero runtime dependencies** by default; add `features = ["blake3"]` for official AVX-512 multi-chunk BLAKE3 assembly in `mouklib::prolly`):

```toml
[dependencies]
mouklib = "0.8"
# Or with optional AVX-512 multi-chunk BLAKE3 acceleration:
# mouklib = { version = "0.8", features = ["blake3"] }
```

```rust
use mouklib::{
    alias_table::AliasTable,
    cache::SieveCache,
    exp_histogram::ExponentialHistogram,
    f14::F14ValueMap,
    heavy_hitters::WeightedHeavyHitters,
    ops,
    stree::STreeU32,
    uddsketch::UddSketch,
    ultraloglog::UltraLogLog,
};

// 1. Zero-tombstone Split-Header F14 + 16-lane prefetched batch lookup
let mut map = F14ValueMap::with_capacity(100_000);
map.insert(42u64, "turbo");
let mut out = [None; 2];
map.get_batch_into(&[42, 99], &mut out);

// 2. NSDI '24 SIEVE cache with shared `&self` hits
let mut cache = SieveCache::new(1024);
cache.insert("hot_key", 123);
assert_eq!(cache.get(&"hot_key"), Some(&123)); // Takes `&self`, zero list mutation!

// 3. Cache-line AVX-512 Static B+ Tree
let mut keys = vec![50u32, 10, 40, 20, 30];
ops::radix_sort_u32(&mut keys);
let stree = STreeU32::from_sorted(&keys);
assert_eq!(stree.lower_bound(25), 2);

// 4. Streaming statistics: UDDSketch, UltraLogLog, ExponentialHistogram, HeavyHitters, AliasTable
let mut udd = UddSketch::new(0.01, 256);
let mut ull = UltraLogLog::new(12); // 4 KiB
let mut eh = ExponentialHistogram::new(3_600, 0.05);
let mut hh = WeightedHeavyHitters::new(100);
for i in 1..=10_000u64 {
    udd.add(i as f64);
    ull.add(&i);
    eh.add(i, 1);
    hh.add(i % 17, 10);
}
let sampler = AliasTable::new(&[0.7, 0.2, 0.1]);
let _draw = sampler.sample(0x9e37_79b9_7f4a_7c15);
```

## Running Tests, Docs & Benchmarks

```bash
# Exhaustive differential, adversarial hash-collision, drop/leak, and concurrency tests
cargo test --release

# Verify every runnable doc example
cargo test --doc

# Strict Clippy & rustdoc verification
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps

# Full 11-arena divan SOTA benchmark suite
cargo bench --bench sota

# Bitmaps, rank/select, wavelet matrices, mapped indexes, dictionaries, inverted indexes, sketches, stores, merges and batching
# (a package of its own: about 150 dependencies and a C compiler)
(cd benches/storage && cargo run --release)

# StrataBitmap against published designs on MS MARCO (12 GB of downloads and index files)
(cd benches/postings && ./fetch.sh DIR && export POSTINGS_DIR=DIR && cargo run --release --bin index && cargo run --release -- natural)
```

The [experimental sets and filters](benches/storage/COMPACT.md) benchmark compares cache-line bins with `FrozenSetU64` and a ZOR-inspired filter with `BinaryFuse8`.

See [ARCHITECTURE.md](ARCHITECTURE.md) for deep algorithmic invariants, memory-ordering proofs, and SIMD micro-architecture notes.

## License

Licensed under the [MIT License](LICENSE).
