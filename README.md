# `mouklib`

**Algorithmically optimal native Rust data structures, streaming statistical sketches, and SIMD processing kernels** — engineered to close the high-performance systems gaps left open by `std`, Meta's **Folly**, Google's **Abseil**, and fragmented crates, and push beyond them with **2016–2025 academic breakthroughs**.

- **39 cohesive, production-hardened modules** on stable Rust (Edition 2024, MSRV 1.89), **MIT licensed**
- **Runtime hardware dispatch:** automatically engages **AVX-512F + AVX-512BW + AVX-512 VBMI + VAES → AVX2 + AES-NI → SSE2 / BMI2 → Portable Scalar** with zero compile-flag lock-in
- **Zero runtime dependencies:** built-in [`FastHasher`](src/hash.rs) (`DefaultBuildHasher`) combines single-`mum` integer mixing, 4-lane parallel `mum` (`<= 128 B`), and runtime-dispatched **VAES / AES-NI** (`> 128 B`) — beating `foldhash`, `rapidhash`, and `xxh3` with zero `RUSTFLAGS` (plus built-in spec-exact **BLAKE3-256** in `mouklib::prolly`)
- **Thoroughly documented & verified:** every data structure ships with `# Where It Shines` / `# Where to Use What` guidance, a crate-root decision matrix, runnable doctests, exhaustive differential/fuzz/avalanche/drop-leak/concurrency test suites, and zero `clippy --all-targets -D warnings` or `rustdoc -D warnings` diagnostics (verified for both default zero-dep and `--features blake3`)

---

## Why `mouklib`? (Folly / Abseil Gap Analysis & Beyond)

Rust already has strong equivalents for a few C++ staples (`hashbrown` = Abseil SwissTable, `smallvec` = Folly `SmallVector`). `mouklib` focuses on what **didn't exist** as a unified, hardware-sympathetic native Rust toolkit — spanning core containers, learned & succinct indexes, streaming statistics, and SIMD processing kernels:

### Core Containers, Concurrency & Latency Hiding
| Module | Key Types | Where It Shines |
|---|---|---|
| `mouklib::amac` | `AmacJob`, `run_amac` | Zero-alloc **AMAC** (*Asynchronous Memory Access Chaining*, VLDB '15) hiding DRAM latency across 16 concurrent prefetched chains |
| `mouklib::f14` | `F14ValueMap`, `F14VectorMap`, `F14OrderedMap`, `F14Set` | **Split-Header F14**: Meta Folly's 14-way SSE2 zero-tombstone overflow refcounts + dense contiguous header array eliminating dTLB thrashing (beats `hashbrown` on churn & tail latency); `F14OrderedMap` adds iteration in ascending key order and `warm(keys)`, which fetches index and entries of the keys that come next |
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
| `mouklib::prolly` | `ProllyTree`, `blake3_hash` | **History-Independent BLAKE3 Prolly B+ Tree** (SRDS '19 / Prolly): canonical insertion-order-independent root hash, $O(1)$ CoW `branch()`, $O(\|\Delta\|\log N)$ subtree-skipping `diff()` & `three_way_merge()`, Merkle inclusion proofs |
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
| `mouklib::count_min` | `CountMinCu` | **Conservative-Update Count-Min Sketch**: 5×–10× tighter point estimates than classic CMS under Zipf skew, mergeable, plus `inner_product` join-size estimation |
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
| `mouklib::grid_map` | `GridMap` | **Ordered map from 2-D points `(x, z)`** in 16×16 tiles of one cache line each (bitmap + rank + packed values): lookups in 2 dependent loads, ascending iteration that never depends on history, `BTreeMap` of tiles when keys scatter (**2.0×–2.8× faster** cold lookups and **3.3× faster** cold iteration than `std::BTreeMap`) |
| `mouklib::philox` | `Philox4x64` | **Counter-based Philox4x64-10** (Salmon et al., SC '11), bit-exact with Random123 on every path: 24 interleaved blocks per AVX-512 step (**2.5× faster** than one block at a time), interleaved scalar elsewhere |
| `mouklib::crowd` | `Crowd`, `Sight`, `Rule` | **Provisional.** Who sees whom among thousands of moving points: visible sets with hysteresis, who came and went, and levels by closeness rank, in one AVX-512 pass per viewer (**16×–48× faster** than the best simple alternative at 2,000–10,000 points in a dense crowd, 6×–14× if cut to the 512 nearest) and bit-identical on every CPU |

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

### 15. Who Sees Whom in a Crowd (provisional)
One tick: `n` positions laid out anew, then visible set, changes and six closeness levels for each of `n / 4` viewers, on one core. Median, `cargo bench --bench crowd`. "Disc" is a dense crowd of radius 12, "even" is spread 2 units apart; "near" sees within 8 and keeps within 11, "all" 48 and 56, "top 512" is "all" cut to the 512 nearest, 576 once visible. The grid keeps exact distances, selects, sorts what is ranked and compares sorted lists; the columns are compared by autovectorized code, sorted in full and kept as bitmaps.

| Tick of 1,000 / 2,000 / 4,000 / 10,000 points, ms | `Crowd::look` | Same, AVX2 · portable, at 10,000 | Grid + selection | Columns + sort | Pairs + hash sets, at 10,000 |
|---|---:|---:|---:|---:|---:|
| **Disc, near** | **0.19 / 0.44 / 1.12 / 4.29** | 11.6 · 16.7 | 1.92 / 7.56 / 29.5 / 178 | 1.62 / 6.91 / 28.4 / 180 | 473 |
| **Disc, all** | **0.19 / 0.45 / 1.10 / 4.25** | 11.5 · 16.3 | 2.44 / 9.56 / 38.4 / 247 | 1.77 / 7.40 / 30.7 / 203 | 741 |
| **Disc, top 512** | **0.58 / 1.17 / 2.53 / 7.42** | 13.5 · 14.7 | 2.41 / 6.71 / 20.7 / 106 | 1.83 / 7.71 / 32.0 / 209 | 523 |
| **Even, near** | **0.083 / 0.21 / 0.56 / 1.72** | 3.52 · 5.28 | 0.36 / 0.79 / 1.60 / 4.16 | 0.31 / 0.96 / 2.93 / 14.3 | 24.9 |
| **Even, all** | **0.18 / 0.43 / 1.09 / 4.26** | 11.5 · 16.4 | 2.50 / 7.50 / 19.0 / 56.5 | 1.74 / 7.06 / 23.2 / 76.3 | 198 |
| **Even, top 512** | **0.56 / 1.12 / 2.32 / 6.37** | 12.3 · 13.5 | 2.35 / 5.75 / 13.2 / 37.2 | 1.79 / 7.22 / 23.8 / 77.0 | 168 |

| Part | `mouklib` | Baselines | Result |
|---|---:|---:|---|
| Disc, near, by Hilbert blocks instead of the scan, 10,000 | 20.3 ms | scan **4.37 ms** | **an index loses** where most are in range |
| Even, near, the same | **1.57 ms** | scan 2.98 ms | and wins where few are |
| Disc, top 512, one slot in 16 exempt from the limit, 10,000 | 15.6 ms | without exemptions **7.42 ms** | **2.1× slower**: exempt slots rule the index out |
| Every fourth viewer looks and all walk who is due (disc, near), 2,000 / 10,000 | 0.256 / **2.90 ms** | a bitmap per level: **0.238** / 3.21 ms | **bitmaps per level win slightly in small crowds** |
| Walking alone (disc, all), 2,000 / 10,000 | 124 / 895 µs | a bitmap per level: **89** / 945 µs | the list costs 1.2×–1.8× up to 4,000 slots |
| 128 lowest of 192 / 2,000 / 10,000 keys, sorted (`lowest_sorted`) | 0.53 / **0.98 / 3.85 µs** | `select_nth_unstable` + sort 0.54 / 1.99 / 7.41 · histogram 1.55 / 8.18 / 33.9 · radix sort 1.12 / 9.72 / 69.0 | up to 2× faster, **no gain for few keys** |
| Changes between two sets of 512 / 5,000 out of 10,000 (`changes`) | **0.52 / 2.42 µs** | sorted lists 1.96 / 24.5 · hash sets 4.36 / 40.2 | 4×–10× faster |

---

## Where to Use What (Quick Selection Guide)

| Problem | Reach For | Why (and When to Pick the Alternative) |
|---|---|---|
| Fully-dynamic graph **with cycles** + component totals (`supply`, `active_sinks`) or adversarial long lines | `mouklib::dynamic_graph::DynamicGraph` | $O(1)$ cycle-edge delete, $O(\log V)$ monoid update, $O(k \log(V/k))$ sparse predicate descent, $O(\log^2 V)$ worst-case cuts. Use `EulerTourForest` if your graph is always acyclic. |
| Connectivity-only dense meshes / spatial grids with minimum RAM | `mouklib::dynamic_graph::DTree` | ~24 B/vertex single-level spanning forest with $S_d$-minimizing shortcuts. Avoid on adversarial long lines (use `DynamicGraph`). |
| Dynamic **tree/forest** needing **path queries** (resistance, bottleneck `min`), **rooted subtree queries**, LCA, or **nearest marked vertex** | `mouklib::ufo_tree::UfoForest` | $O(\log V)$ for all queries simultaneously, handles 10k-degree hubs without ternarization, supports batch `link`/`cut`. Use `DynamicGraph` if cycles exist. |
| In-memory **persistent snapshots** (`clone()` = $O(1)$) with sparse or sorted-batch writes | `mouklib::cow_btree::CowBTreeMap` | Zero BLAKE3 overhead, 2× faster reads than `std::BTreeMap`, 394× faster shared writes than `Arc<BTreeMap>`. Use `ProllyTree` if you need Merkle proofs or WAN `diff`/`three_way_merge`. |
| Incremental DAG cycle detection & live topological order (plugin call graphs, recipe/build DAGs) | `mouklib::graph::DynamicDag` | $O(1)$ forward edges + warm-start order hints (**130× faster than `petgraph`**). |
| Mutable sorted-neighborhood graphs or static CSR analytics (Dijkstra, bridges, triangles) | `mouklib::graph::PackedGraph` / `CsrGraph` | Sortledton/CPMA-style 64-elem hub blocks (`PackedGraph`) freezing cleanly into `CsrGraph` for `dijkstra_radix`, iterative Tarjan `bridges`/`articulation_points`/`biconnected_components`, and `count_triangles`. |
| Deterministic 0-ULP 3D Perlin noise, multi-octave terrain columns & cubic splines | `mouklib::noise::PerlinLayer` / `PerlinOctaveStack` / `spline_find_intervals_x16` | Strictly non-FMA IEEE-754 bit-exact across x86-64/AArch64 with AVX-512 VBMI 4-ZMM in-register permutation tables (**6.7×–22.8× faster**), keeping caller crates `#![forbid(unsafe_code)]`. |
| High-dimensional ($D \le 16$) exact integer nearest-hyperbox search (e.g., 7D climate biomes) | `mouklib::rtree::SoaRTree` | Half-interleaved 16-wide SoA AVX-512/AVX2 evaluation with exact `i64` squared distance & left-to-right tie-breaking (`build_vanilla` = 19-way Vanilla exact; `build` = 16-way native ZMM). |
| Dense voxel lighting sweeps, boundary seeding, Anvil nibble packing & 3D Voronoi top-3 | `mouklib::voxel` | 64-voxel AVX-512BW lighting & **136 GB/s** nibble packing + branchless 16-wide 9-op sorting-network Voronoi (`4.95 ns/query`). |
| Dynamic/incremental 3D AABB overlap checks (`N <= 512`) vs large static 3D broadphase (`N > 256`) | `mouklib::spatial::AabbIndex3D` vs `Bvh3D` | Use `AabbIndex3D` for $O(1)$ `push`/`truncate` (Jigsaw `FreeSpace`, **3.97× faster**); use `Bvh3D` for static world-scale overlap queries (**43.5× faster**). |
| Discrete-tick simulation calendars & timeout schedulers with exact per-tick FIFO | `mouklib::timing_wheel::TimingWheel` | 4-level 64-ary XOR-prefix bitmask wheel ($O(1)$ `push`, 1-cycle `tzcnt` `next_due`, covers 16.7M ticks without `BTreeMap` churn). |
| Values at clustered 2-D integer points (chunk columns, map tiles), read by point and listed in order | `mouklib::grid_map::GridMap` | One cache line of index per 16×16 points, ordered iteration, `prefetch` across many maps. Use `F14ValueMap` when order does not matter and keys come and go constantly, `std::BTreeMap` when most points are alone in their tile. |
| Hash-speed lookups, but listings must be reproducible (deterministic simulations, stable logs) | `mouklib::f14::F14OrderedMap` | Iterates in key order whatever the hasher or history, and `warm(keys)` overlaps the DRAM waits of lookups that are known in advance. Use `BTreeMap` if you list after every change. |
| Random numbers that must not depend on call order, thread count or replay position | `mouklib::philox::Philox4x64` | Pure function from counter to bits, compatible with Random123. A sequential generator is cheaper when a stream is all you need. |
| Who sees whom, and how closely, among up to 65,536 moving points, most of them in range of each other | `mouklib::crowd::Crowd` (provisional) | One pass over 16-bit coordinates yields bitmap, changes and closeness ranks. Without AVX-512 it is 2–4× slower. Use `spatial` for boxes, and a grid if viewers see few out of very many. |

---

## Quick Start

Add `mouklib` to your `Cargo.toml` (**zero runtime dependencies** by default; add `features = ["blake3"]` for official AVX-512 multi-chunk BLAKE3 assembly in `mouklib::prolly`):

```toml
[dependencies]
mouklib = "0.5"
# Or with optional AVX-512 multi-chunk BLAKE3 acceleration:
# mouklib = { version = "0.5", features = ["blake3"] }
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
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for deep algorithmic invariants, memory-ordering proofs, and SIMD micro-architecture notes.

## License

Licensed under the [MIT License](LICENSE).
