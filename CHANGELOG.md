# mouklib changelog

Dates use UTC. See [benchmarks by workload](BENCHMARKS.md) for measurements.

## Unreleased

### Added

- `reconcile::RatelessDecoder::is_corrupt` reports that the symbols of the remote peer contradict each other. The decoder then never counts as decoded and ignores further symbols.

### Fixed

- `RatelessDecoder::add_remote_symbol` no longer loops forever with growing memory when a peer sends made-up symbols. Counts from the peer can't overflow either.
- `ExponentialHistogram` keeps its buckets in order when weights are above 1. Before, `query_bounds` could exclude the true sum and `query` could exceed the error bound. A weight now acts like that many unit events, and a query looks at one bucket only. Results for unit events are unchanged.
- `AliasTable::from_weights` panics if the sum of the weights overflows, or is too small to scale them by. It used to sample uniformly, including outcomes of weight zero.
- `AliasTable` no longer returns outcome 0 in rare draws when its weight is zero. Table images written by earlier versions keep the flaw until they are rebuilt.

## [0.9.0](https://github.com/ursidai/mouklib/compare/v0.8.0...v0.9.0) - 2026-12-26

### Added

- `analytics::Histogram` and `Histogram32` record integer distributions with explicit boundaries, geometric spacing, or both. They support weighted updates, compatible bucket vectors, checked merging and retraction, percentile intervals and strict threshold count ranges.
- `analytics::ThresholdCount` tracks one exact predicate in two counters. The sliding-window `ExponentialHistogram` remains available for recent totals.
- [Histogram measurements](docs/benchmarks/histograms.md) cover update cost, accuracy, memory, sharded merges, decision ambiguity and interleaved groups. Run `cargo bench --bench histograms` to reproduce.

### Documentation

- The README links to a [selection guide](GUIDE.md) and a [benchmark index](BENCHMARKS.md). Existing measurements are organized by workload with reproduction commands.

## [0.8.0](https://github.com/ursidai/mouklib/compare/v0.7.0...v0.8.0) - 2026-12-25

### Added

- `search::InvertedIndex` builds an immutable index from term and document pairs or sorted posting lists. It supports exact intersections, unions, prefix searches and two-term counts. Callers supply the tokens and document IDs.
- `search::PostingList` shares packed IDs or a `StrataBitmap` with the index. The mapped format opens individual lists on demand and works in `Image` and `Bundle`.
- The [catalog example](examples/catalog_search.rs) filters tags by availability. The `inverted` storage benchmark compares common and rare term pairs with packed IDs and Roaring.

### Fixed

- Compile x86-64 dispatch fields, masks and lookup tables only on their target. This clears the strict Clippy failures on Apple Silicon and an unused import under Miri. The serialized layouts are unchanged.

## [0.7.0](https://github.com/ursidai/mouklib/compare/v0.6.0...v0.7.0) - 2026-12-25

### Added

- `search` and `analytics` group common imports by task. All original module paths remain available.
- The benchmark-only compact sets experiment compares cache-line bins and peeling with existing static sets and filters. See [measurements and tradeoffs](https://github.com/ursidai/mouklib/blob/v0.9.0/benches/storage/COMPACT.md).

- `frozen::{FrozenMapU64, FrozenSetU64, MphfU64}` for immutable 64-bit keys. The map and set check full keys, support allocation-free batch lookups and use about three extra bits per entry. All three types can open in place from `Image` and `Bundle`.
- The `frozen` section in `benches/storage` compares scalar, batched and mapped lookups with F14, hashbrown, PtrHash and PHastR. The `mphf` section measures slot assignment on known members.
- `hybrid::HybridBitVec` supports access, rank and select for both bit values in compressed and mapped masks. The `hybrid` benchmark compares it with indexed plain words and Elias–Fano.
- `count_min::AdaptiveCountMin` estimates frequencies with short counters and optional growth up to a specified table budget. The `frequency` benchmark compares its error with `CountMinCu`.
- `wavelet::WaveletMatrixU32` combines hybrid bit vectors for exact access, rank, select, range counts and order statistics. `wavelet::TimeSeriesU32` adds Elias–Fano timestamps. Both open from images and bundles.
- The `request_latency` example links a frozen request-ID map to a time series. The `wavelet` storage benchmark compares exact window counts and p95 with plain arrays.
- `dictionary::LoudsDictionary` maps arbitrary byte strings to sorted IDs. It supports bulk encoding, prefix ranges, ordered scans and reverse lookup on owned or mapped data. The `path_events` example joins it to `TimeSeriesU32` and `FrozenMapU64`. The `dictionary` storage benchmark compares lookups and time-window queries.

## [0.6.0](https://github.com/ursidai/mouklib/compare/v0.5.0...v0.6.0) - 2026-12-25

### Added

- `image::{Mappable, Image, SharedSlice, Pod, Store, Load, write_atomic, Advice, ImageError}`: `EliasFano`, `STreeU32`, `STreeU64`, `StrataBitmap`, `PgmIndex`, `BinaryFuse8`, `BinaryFuse16`, `GrafiteFilter`, `CsrGraph`, `AliasTable`, plain arrays, and user types that implement `Mappable` can be written with `write_image` and queried in place from a memory-mapped file with `from_image`. Opening is $O(1)$ and allocates nothing in proportion to the data; `Image::verify` checks the payload.
- `image::{Bundle, BundleWriter}`: many structures in one file, found by key.
- `strata::StrataBitmap`: immutable compressed `u32` set that stores Elias-Fano suffixes transposed, so that SIMD intersects 64 buckets at a time on the compressed form. AVX-512 VBMI2, AVX2, and portable kernels; faster than CRoaring on real queries with either of the first two. `Layout::Sliced` is for clustered values.
- `prolly::{ProllyStore, ProllyStored, Commit, Version}`: named `ProllyTree` versions in one crash-safe file. Nodes are stored once by hash, commits append only changed nodes, and checked-out trees read nodes when they are first used.
- `prolly::ProllyTree::three_way_merge_with`: a three-way merge that resolves conflicts with a function.
- `micro_batcher::{MicroBatcher, Policy, Batch}`: groups items into batches per key and decides when each should go, from the cost of a flush instead of a delay. It learns from past arrivals, and costs at most 2.125× as much as a schedule that knows the future, plus four flushes and about one tick per item. The caller passes the time, so it fits any event loop.
- `benches/storage`: comparison with CRoaring, `roaring`, `sux`, `prolly-map`, `redb`, and tokio's `DelayQueue`. Results are in the README.
- `benches/postings`: `StrataBitmap` against sliced indexes, compressed tries, partitioned Elias-Fano, and Roaring on MS MARCO posting lists and queries.
- `philox::Philox4x64`, a counter-based Philox4x64-10 generator that is bit-exact with Random123. `block` is a `const fn`; `blocks_into` and `first_words_into` compute many independent counters at once (AVX-512F with 24 interleaved blocks, or 2 interleaved scalar blocks) with the same bits.
- `grid_map::GridMap<V>`, an ordered map keyed by 2-D integer points `(x, z)`: 16×16 tiles of one cache line each, lookups in two dependent loads, iteration in ascending key order that never depends on insertion history, `first_at_or_after`/`iter_from`, `extract_if`, `get_batch_into`, and `prefetch`/`prefetch_value` for overlapping lookups in different maps. Scattered keys fall back to a `BTreeMap` of tiles.
- `f14::F14OrderedMap<K, V, S>`, a hash map that iterates in ascending key order whatever the hasher and history, with `sort` to make repeated iteration a slice scan.
- `f14::F14VectorMap::warm` (also on `F14OrderedMap`), which fetches index chunks and entries of the keys that come next with overlapping waits, and hands each entry to a callback that can go on to what it points to.
- `prefetch::prefetch_value`, which asks for the cache lines a value lies on.

### Changed

- `ProllyTree::three_way_merge` walks all three trees at once and takes over subtrees that only one side changed, instead of applying their changes one by one: 6× to 390× faster on 1M entries. The result is the same.
- `ProllyTree` stores keys of up to 22 bytes in place and prefetches nodes: `get` is 2× faster on 1M entries and about 10% faster on 50k, `insert` about 12% faster. A full `iter` takes about 0.6 ns more per entry.
- Single lookups in `F14VectorMap` ask for both cache lines of an index chunk at once.

### Fixed

- `PgmIndex::lower_bound` and `lower_bound_batch_into` read out of bounds in release builds if given an array of another length than the index was built over. They now panic.
- `F14VectorMap` keeps its index consistent if hashing a moved key or dropping a removed entry panics.

### Benchmarks (median, Ryzen 9 9900X Zen 5)

| Workload | `mouklib` | Reference |
| --- | ---: | ---: |
| Philox4x64-10, one word per counter | `first_words_into` 2.11 ns | One block at a time 5.20 ns |
| 4,096 maps of 21×21 points, cold lookup | `GridMap` 117 ns · prefetched 17.2 ns | `BTreeMap` 236 ns · `F14ValueMap` 130 ns |
| Same, iteration in key order | `GridMap` 4.65 ns | `BTreeMap` 15.3 ns |
| 1M scattered points, cold lookup | `GridMap` 398 ns | `BTreeMap` 234 ns |
| 1M entries of 256 B, cold lookup | `F14OrderedMap` 145 ns · after `warm` 27.4 ns | `BTreeMap` 270 ns · `F14ValueMap` 126 ns |
| Same, iteration in key order | `F14OrderedMap` 37.1 ns · after `sort` 1.40 ns | `BTreeMap` 17.5 ns |

## [0.5.0](https://github.com/ursidai/mouklib/compare/v0.4.0...v0.5.0) - 2026-12-17

### Added

- `noise::{PerlinLayer, PerlinOctaveStack, spline_find_interval_f32, spline_find_intervals_x16, wrap_coord}` for strictly non-FMA, 0-ULP bit-exact gradient/Perlin noise across x86-64 and AArch64. Dispatches at runtime to AVX-512 VBMI (4-ZMM in-register 256B permutation tables via `vpermi2b`, zero memory gathers, 1-instruction `vpermps` gradient LUTs, 2-row-paired `add_sheet_x8_y*` and `add_sheet_x16_y` vertical Y-sheets, and `sample_pts_xz_x8`/`x16`), AVX-512F, AVX2, and scalar. Includes branchless AVX-512/AVX2 cubic-spline interval search matching `Mth.binarySearch` (including `NaN` and `-0.0`).
- `rtree::{SoaRTree, HyperBox, RTreeCursor}` implementing SIGSPATIAL '23 SIMD-ified exact integer hyperbox R-Trees (`D <= 16`) with a half-interleaved 16-lane SoA layout yielding contiguous child-order `i64` squared Euclidean distances via `vpmuldq` with zero shuffles under both AVX-512 and AVX2, exact left-to-right tie-breaking (`build_vanilla` 19-way and `build` 16-way), `RTreeCursor` spatial coherence, and `search_within_radius_sq`.
- `voxel::{sky_sweep_row_u8, collect_sky_boundary_x, pack_nibbles_u8, pack_nibbles_section_16x16x16, unpack_nibbles_u8, voronoi_3d_nearest3}` providing AVX-512BW/AVX2 64-column branchless sky-light sweeps, 4-neighbor boundary seeding, zero-shuffle `vpmaddubsw` + `vpmovwb` 4-bit nibble packing/unpacking (plus single-dispatch `16×16×16` strided section packing), and a branchless 4-lane vertical sorting network + 9-op sorted-triple XMM merge for 3D Voronoi top-3 nearest sites.
- `spatial::{Aabb3D, AabbIndex3D, Bvh3D}` providing a flat dynamic SoA 3D integer AABB index (`AabbIndex3D`, unrolled 2×16 branchless AVX-512 `intersects_any` and $O(1)$ `push`/`truncate`) and a static 16-ary SoA BVH (`Bvh3D`, 4-level longest-axis median splits and fixed-stack SIMD traversal).
- `timing_wheel::TimingWheel<T>` implementing a 4-level 64-ary XOR-prefix bitmask hierarchical timing wheel (covering 16,777,216 ticks ahead + `late`/`overflow`) with $O(1)$ `push`, 1-cycle `tzcnt` `next_due()`, capacity-reused top-down cascades, and exact per-tick FIFO order.

### Benchmarks (median, Ryzen 9 9900X Zen 5)

| Workload | `mouklib` | Reference | Speedup |
| --- | ---: | ---: | ---: |
| 9-Octave 3D Density Y-Sheet (`16×96`) | `PerlinOctaveStack` (VBMI) 15.38 µs | Scalar 0-ULP 242.4 µs | 15.8× |
| High-freq / low-freq Perlin (`64` samples) | `PerlinLayer` 169.8 ns / 86.8 ns | Scalar 1.14 µs / 1.13 µs | 6.72× / 13.0× |
| Cubic spline intervals (`16k` lookups, 24 knots) | `spline_find_intervals_x16` 9.87 µs | Binary search 225.3 µs | 22.8× |
| 7D Climate R-Tree (`2,500` boxes, 2k random) | `SoaRTree` 1.40 ms (16w) / 1.75 ms (19w) | AoS scalar 19w 19.48 ms | 13.9× / 11.1× |
| Anvil 4-bit nibble pack (`256 KiB`) | `pack_nibbles_u8` 1.92 µs (136.2 GB/s) | Scalar 101.3 µs | 52.7× |
| Dense sky-light sweep / boundary (`34k` voxels) | `sky_sweep_row_u8` 1.75 µs / `collect_sky_boundary_x` 3.41 µs | Scalar 19.77 µs / 24.99 µs | 11.3× / 7.3× |
| 3D Aquifer Voronoi top-3 (`12` sites × `4k`) | `voronoi_3d_nearest3` 20.28 µs (202 Mq/s) | Scalar 56.98 µs | 2.81× |
| Static 3D broadphase (`2,000` boxes) / Dynamic (`256`) | `Bvh3D` 40.08 µs / `AabbIndex3D` 46.87 µs | AoS scalar 1.744 ms / 185.9 µs | 43.5× / 3.97× |
| Mixed-delay tick calendar (`100k` ticks) | `TimingWheel` 1.188 ms | 128-ring+BTreeMap 2.799 ms · `BTreeMap` 4.857 ms | 2.36× / 4.09× |

## [0.4.0](https://github.com/ursidai/mouklib/compare/v0.3.1...v0.4.0) - 2026-12-16

### Added

- `dynamic_graph::{EulerTourForest, DynamicGraph, DTree, Monoid, SumU64}` for fully-dynamic undirected connectivity and whole-component commutative monoid aggregation. `EulerTourForest<M>` uses a flat-arena randomized Treap ETT with O(log V) `link`/`cut`/`update_weight` and O(k log(V/k)) monotone-predicate sparse descent (`for_each_matching`). `DynamicGraph<M>` layers lazy-level HDT (JACM '01 + PVLDB '24/'25) with O(1) non-tree edge deletion and an O(log V) `BIT_NONTREE` fast-skip that avoids tree-edge promotion on non-cyclic cuts. `DTree` implements Chen, Böhlen & Helmer's shallow spanning forest (PVLDB '22 / SIGMOD '25) with $S_d$-minimizing shortcuts.
- `cow_btree::CowBTreeMap<K, V>` for non-cryptographic path-copying persistent B+ trees (`B = 32`) with inline `Arc` nodes, right-biased 3/4 splits on sequential appends, auto-vectorized small-key node scans, zero-alloc unique mutations, and `update_sorted_batch`.
- `ufo_tree::{UfoForest, UfoMonoid, SumU64, MinU64, MaxU64}` implementing Unbounded Fan-Out dynamic trees (Acar, Anderson, Blelloch & Dhulipala, 2025) supporting O(log V) path aggregates, `&self` rooted subtree aggregates (including non-invertible `min`/`max`), `path_len`, `kth_on_path`, `lca`, `nearest_marked`, and `link_batch`/`cut_batch` without binary ternarization.
- `graph::{CsrGraph, PackedGraph, DynamicDag, CycleError, bridges, articulation_points, biconnected_components, dijkstra_radix}` providing Sortledton/CPMA-style sorted-block dynamic adjacency lists, flat CSR with AVX-512/AVX2 `common_neighbors_count` and degree-oriented L1-bitset triangle counting (Schank–Wagner), bidirectional Pearce–Kelly/BFGT incremental cycle detection with warm-start order hints, iterative Tarjan fault-point analysis, and 65-bucket `lzcnt` Radix-Heap Dijkstra.
- Added per-module `# Where to Use What` / `# Where It Shines` guidance and an updated crate-level selection guide in `src/lib.rs`, `README.md`, and `ARCHITECTURE.md`.

### Benchmarks (median)

| Workload | Result | Reference |
| --- | --- | --- |
| Factory 4,096 cols / 1M sinks (gen off + on + 1 far wake) | `DynamicGraph` + `CowBTreeMap` 640.8 ns | DFS rebuild + `Arc<BTreeMap>` 49.51 ms (77,260×) |
| Line 65,536 cols (cut + rejoin middle) | `DynamicGraph` 671.8 ns (13.75 µs max) | DFS rebuild 323.8 µs · `DTree` 213.0 µs |
| Mesh 4,096 cols (interior cycle edge edit) | `DynamicGraph` 60.8 ns · `DTree` 369.8 ns | DFS rebuild 25.61 µs |
| Persistent map: 10,000 lookups in 65,536 keys | `CowBTreeMap` 274.6 µs | `imbl::OrdMap` 337.5 µs · `std::BTreeMap` 557.5 µs |
| Persistent map: 256 sorted writes (shared 65k snapshot) | `CowBTreeMap::update_sorted_batch` 23.89 µs | `imbl::OrdMap` 35.64 µs |
| Persistent map: 1 write (shared 65k snapshot) | `CowBTreeMap` 330.8 ns | `Arc<std::BTreeMap>` 130.2 µs · `imbl` 310.8 ns |
| UFO Tree: path min + LCA + nearest marked (32k) | `UfoForest<MinU64>` 811.8 ns | Linear path scan alone 8.044 µs |
| UFO Tree: 10,000-leaf hub cut + relink + nearest | `UfoForest<SumU64>` 110.8 ns | — |
| Dijkstra (25,600 V, 128k weighted E) | `dijkstra_radix` 1.733 ms | `petgraph` 3.000 ms · `BinaryHeap` 2.255 ms |
| Incremental DAG cycle check (500 V, 2k E) | `DynamicDag` warm 36.81 µs · cold 87.05 µs | `petgraph::is_cyclic_directed` 4.798 ms |
| Triangle counting (4,000 V, 88k E) | `CsrGraph::count_triangles` 1.388 ms | Scalar merge-join 2.572 ms |

Release [17b8104](https://github.com/ursidai/mouklib/commit/17b8104) · [Benchmark tables](https://github.com/ursidai/mouklib/blob/v0.4.0/README.md)

## [0.3.1](https://github.com/ursidai/mouklib/compare/v0.3.0...v0.3.1) - 2026-12-14

### Added

- Added `mouklib::merge` for k-way merges. `LoserTree<K>` takes `K: Copy + Ord`. `PrefixLoserTree<K, V>` takes `K: AsRef<[u8]>` and keeps values in the leaves. Both use conditional moves and break ties by lowest run index.
- `merge_slices` returns a new vector. `merge_slices_into` appends to an existing vector. `merge_slices_dedup_into` emits each distinct key once.
- Both trees implement `from_initial`, `peek_winner` and `pop_and_refill`. The prefix tree also supports `try_pop_and_refill` for fallible reads and `with_prefix_offset` to skip bytes common to all keys.

### Merge benchmarks

| Input (32 sorted runs) | API | Median | `BinaryHeap` median | Speedup |
| --- | --- | ---: | ---: | ---: |
| 320,000 `u64` keys | `LoserTree` | 1.728 ms | 6.575 ms | 3.81× |
| 320,000 `u128` keys | `LoserTree` | 2.202 ms | 7.643 ms | 3.47× |
| 80,000 shared-prefix byte keys (56 B) | `PrefixLoserTree` | 1.619 ms | 4.575 ms | 2.83× |

The byte-key benchmark computes the prefix offset before timing. For `u64`, concatenation plus `sort_unstable` took 2.871 ms and a branching loser tree took 5.428 ms. `perf stat` recorded 0.007 branch misses per key for both integer widths.

Implementation [0a5802f](https://github.com/ursidai/mouklib/commit/0a5802f4b9093d7fcde1aad97e774a76c2aa86d4) · Release [62fdbc3](https://github.com/ursidai/mouklib/commit/62fdbc368d8835fa694911c51929ddbee67cfd31) · [Benchmark tables](https://github.com/ursidai/mouklib/blob/62fdbc368d8835fa694911c51929ddbee67cfd31/README.md)

## [0.3.0](https://github.com/ursidai/mouklib/compare/v0.2.0...v0.3.0) - 2026-12-14

### Changed and fixed

- Lowered the F14 growth threshold from 12 to 9 entries per 14-slot chunk on average. This shortens overflow chains under sustained insert/delete churn at the cost of more table space.
- Replaced hit tracking in `SieveCache` and `S3FifoCache` with relaxed atomics. Readers can share a cache when its fields implement `Sync`. Inserts and removals still require `&mut self`.
- Added generation counters to S3-FIFO. Stale queue entries can no longer evict a new entry that reused the same slot.
- Indexed the `KangarooCache` log by hash for expected O(1) lookups and by destination set for eviction.

No before/after timings were published for F14 or Kangaroo.

### Added

- Added `retain` to `F14ValueMap`, `F14VectorMap` and `F14Set`, and `or_default` to `F14ValueMap` entries.
- Added `iter_mut`, `values_mut` and `get_index_mut` to `F14VectorMap`. Only values are mutable.
- `WeightedSieveCache` and `WeightedS3FifoCache` track total weight. Set the budget with `new(max_weight)` and pass each entry’s weight to `insert(key, value, weight)`. Query it with `weight()`, `max_weight()` and `entry_weight(&key)`.
- Added `insert_with_evict` callbacks to both weighted caches and `SieveCache`.

[Source and regression tests](https://github.com/ursidai/mouklib/commit/de4d0aa6406a468989069c2edb03481278fa6d79)

## [0.2.0](https://github.com/ursidai/mouklib/compare/v0.1.2...v0.2.0) - 2026-12-14

### Added

- `prolly::ProllyTree` computes the same BLAKE3 root regardless of insertion order. It supports copy-on-write branches, diffs that skip identical subtrees, three-way merges and inclusion proofs. The optional `blake3` feature switches to the official crate and produces identical roots.
- `reconcile::{RatelessEncoder, RatelessDecoder, CodedSymbol}` reconcile sets without estimating the size of the difference up front.
- `range_filter::GrafiteFilter` is static. `MementoFilter` supports `insert` and `remove`.
- `cdc::{VramCdc, FastCdc}` split byte streams into content-defined chunks with `cut_point` and `chunks`.
- `prefetch::LeapPrefetcher::on_access` detects access strides.
- Added `S3FifoCache` for scan-heavy workloads and `KangarooCache` with two tiers and write counters in `KangarooStats`.
- Added a selection guide and examples to the crate docs.

### Benchmarks (median)

| Workload | Result | Reference |
| --- | --- | --- |
| 16 MiB buffer, 8 KiB target chunks | AVX-512 `VramCdc` 161.2 µs (104.0 GB/s) | `FastCdc` 4.851 ms (3.46 GB/s), 30.1× speedup for `VramCdc` |
| 50,000 keys, 50 mutations | `ProllyTree::diff` 17.94 µs | Full `BTreeMap` scan 215.9 µs |
| 50,000 adversarial range queries | Memento 380.2 µs | Grafite 1.253 ms |
| Two 10,000-element sets, difference 200 | Rateless reconciliation 9.346 ms | About 1.35 coded symbols per differing element |
| 200,000 Zipfian accesses with 20% scans | S3-FIFO 2.505 ms | SIEVE 1.596 ms |
| 100,000 stride observations | Leap 773.1 µs | About 7.7 ns/access |
| 200 × 16 KiB BLAKE3 inputs | Optional backend 278.5 µs | Portable backend 2.483 ms |

`KangarooCache` took 10.22 ms for 50,000 operations. The benchmark counts simulated page writes. It provides no SSD endurance data.

[d5fc2c6](https://github.com/ursidai/mouklib/commit/d5fc2c6689396b0fdfbf6ed915158657678149b3) · [Benchmark tables](https://github.com/ursidai/mouklib/blob/d5fc2c6689396b0fdfbf6ed915158657678149b3/README.md)

## [0.1.2](https://github.com/ursidai/mouklib/compare/v0.1.1...v0.1.2) - 2026-12-14

### Changed

- Changed `hash::DefaultBuildHasher` from `foldhash::fast::FixedState` to `FastBuildHasher`. Default builds now have no runtime dependencies. If you persist hashes, rebuild them or pass the old builder explicitly.
- `FastHasher` uses folded multiplication for integers and short inputs. Above 128 bytes it dispatches to VAES or AES-NI on supported CPUs, with a portable fallback.
- Added CI and a crates.io release workflow using OIDC.

With default target flags, `FastHasher` hashed 10,000 4 KiB buffers in 545.0 µs (75.1 GB/s). `foldhash` took 1.427 ms. For 200,000 `u64` keys, the times were 65.61 µs and 65.34 µs respectively.

[882f76a](https://github.com/ursidai/mouklib/commit/882f76a9b741caffe88e7f04f62896450094d3c5) · [Benchmark tables](https://github.com/ursidai/mouklib/blob/882f76a9b741caffe88e7f04f62896450094d3c5/README.md)

## [0.1.1](https://github.com/ursidai/mouklib/compare/336330b190c4200ee8265570d72ec3900eab6bc9...v0.1.1) - 2026-12-14

### ArtMap

- Reworked `art::ArtMap` around tagged pointers, optimistic prefix checks and single-allocation leaves. Empty keys and keys that prefix other keys remain supported.
- Added `first`, `last`, `lower_bound`, `iter`, `range`, `prefix_iter` and `for_each_range`. `ArtIter` yields borrowed `(&[u8], &V)` pairs. Its first 16 traversal frames fit inline, with heap storage for deeper paths. Existing `iter_vec` and `prefix_scan` remain available.

On 100,000 shared-prefix 67-byte URLs, 50,000 lookups took 1.632 ms batched (AMAC) or 2.129 ms scalar, versus 9.366 ms for scalar `BTreeMap`. For 10,000 scans of 32 items, `BTreeMap` led at 3.424 ms versus 4.752 ms for `ArtMap`.

[96c32d1](https://github.com/ursidai/mouklib/commit/96c32d1a967a2527ca64a724002e59ccba451532) · [Benchmark tables](https://github.com/ursidai/mouklib/blob/96c32d1a967a2527ca64a724002e59ccba451532/README.md)

## [0.1.0](https://github.com/ursidai/mouklib/commit/336330b190c4200ee8265570d72ec3900eab6bc9) - 2026-12-13

Initial release. Rust 2024, MSRV 1.89, MIT. Includes F14 maps and sets, `ArtMap`, SIEVE, ordered indexes, streaming sketches and SIMD kernels. Comparisons start at the initial commit because there is no `v0.1.0` tag.

## Benchmark setup

AMD Ryzen 9 9900X (Zen 5), Rust 1.100.1, Divan, `opt-level = 3`, fat LTO, one codegen unit. Run `cargo bench --bench sota` at the corresponding release commit.
