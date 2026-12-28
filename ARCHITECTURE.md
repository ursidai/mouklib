# `mouklib` Architecture & Algorithmic Design

This document details the mathematical invariants, cache/TLB geometry, memory-ordering proofs, and SIMD micro-architecture decisions behind the modules in `mouklib`.

---

## 1. Split-Header F14 (`src/f14/`)

### Zero-Tombstone Overflow Refcount Invariant
SwissTable (`hashbrown`) uses a `DELETED` tombstone sentinel whenever a deletion occurs inside a full 16-slot group. Under long-running delete/insert churn, tombstones fill up empty budget and force periodic full-table rehashes even when `len` never increases.

`mouklib::f14` implements Meta Folly's 14-way chunked double-hashing with per-chunk saturating `overflow_count: u8`:
- **Chunk Header (`#[repr(C, align(16))]`, 16 bytes):**
  - `tags[0..14]`: `0x00` = empty, `0x80..=0xFF` = occupied 7-bit hash tag (`(h >> 57) | 0x80`).
  - `occupied: u8`: count of live slots (`0..=14`).
  - `overflow_count: u8`: saturating count (`255` = sticky saturated sentinel until next rehash) of live keys whose deterministic probe sequence `(home + k * stride) & mask` (with odd `stride` guaranteed coprime to power-of-2 `num_chunks`) skipped this chunk.
- **Insert invariant:** Probe along `c_0, c_1, ...` checking for duplicates while remembering the *earliest* empty slot `(c_k, s)` encountered. If the key is new, write it into `(c_k, s)` and increment `overflow_count` strictly on `c_0 .. c_{k-1}`.
- **Delete invariant:** Locate the key at `(c_k, s)`, clear `tags[s] = 0x00` immediately (zero tombstones!), and decrement `overflow_count` (if `< 255`) on `c_0 .. c_{k-1}`. Because every decrement matches its own insertion's increments 1-to-1 and saturated `255` never decrements, `overflow_count` is guaranteed $\ge$ the exact count of live keys routed past that chunk.

### Why Split-Header F14 Beats Interleaved Chunks on Large Tables (dTLB Analysis)
Interleaving 16-byte headers inside 256-byte chunks spreads headers across **268 MiB (68,608 4-KiB pages)** at 8M keys — 22× larger than Zen 5's L2 dTLB (3,072 entries), causing a page-table walk on every negative lookup.

`F14ValueMap` decouples `headers: Box<[ChunkHeader]>` (**16 MiB total at 8M keys**, fitting inside L3 and ~8 huge pages!) from `slots: Box<[SlotGroup<K, V>]>`:
- Negative lookups touch **only `headers`** (zero slot loads, zero dTLB thrashing).
- Two-stage 16-lane batch lookup (`get_batch_into`) prefetches 16 headers in parallel, runs SSE2 `pcmpeqb` + `pmovmskb`, and prefetches *only* the exact matching slot cache lines.
- Result: **1.81× speedup at 8M keys** (`708 µs → 391 µs`), **1.08× faster than `hashbrown` on steady-state churn**, and **3.5× tighter worst-case tail latency**.

---

## 2. Generic AMAC Latency-Hiding Engine (`src/amac.rs`)

Out-of-order CPU cores cannot look far enough ahead across independent pointer chases or multi-probe chains to hide 60–100 ns DRAM latency. `mouklib::amac` implements **Asynchronous Memory Access Chaining** (Kocberber et al., VLDB 2015) as a zero-allocation, stack-resident generic scheduler:
- Each lookup is a tiny state machine implementing `AmacJob { fn step(&mut self) -> Step<Self::Output> }`.
- `run_amac<const LANES: usize>` multiplexes `LANES` (default 16, matching CPU Line Fill Buffers) active jobs in a stack array `[Option<(usize, J)>; LANES]`.
- Before yielding `Step::Pending`, a job issues `prefetch_read_l1(next_addr)`. As soon as any lane returns `Step::Done`, it is immediately refilled from the input iterator — eliminating head-of-line blocking across heterogeneous chain depths (hash overflows, radix trees, variable-level probes).

---

## 3. Zero-RMW Optimistic Seqlock Concurrent F14 (`src/concurrent.rs`)

`ConcurrentF14U64Map` eliminates reader cache-line ping-pong across 64 cache-line-padded shards:
- **Packed Atomic Chunk (`#[repr(C, align(64))]`, exact 256 bytes):**
  - `meta_lo: AtomicU64` (`tags[0..8]`) + `meta_hi: AtomicU64` (`tags[8..14]`, `occupied`, `overflow_count`).
  - `slots: [(AtomicU64, AtomicU64); 14]` — interleaved `(key, val)` pairs guarantee that a key match reads its value from the exact same 64-byte cache line.
  - Matching loads `(lo, hi)` with `Relaxed` atomic loads and evaluates all 14 tags in 3 register-only SSE2 instructions (`_mm_set_epi64x` + `_mm_cmpeq_epi8` + `_mm_movemask_epi8`), with a pure SWAR fallback under Miri / non-x86_64.
- **Weak-Memory-Sound Lock-Free Resize Ordering:**
  - Writers publish `chunks_ptr.store(new_ptr, Release)` *before* `mask.store(new_mask, Release)`, and keep retired `Box<[AtomicF14Chunk]>` slices alive until `Drop`.
  - Readers load `mask.load(Acquire)` *before* `chunks_ptr.load(Acquire)`:
    - `(old_mask, old_ptr)` → exact bounds;
    - `(old_mask, new_ptr)` → `old_mask < new_ptr.len()` (safe, version check retries);
    - `(new_mask, ptr)` → `Acquire` synchronizes-with `mask.store(Release)`, guaranteeing `ptr == new_ptr`!
  - Readers execute **zero locks and zero atomic RMW instructions**, maintaining flat latency (`643 µs → 686 µs`) from 1 to 8 threads (**3.65× faster than `scc::HashMap`** at 8 threads).

---

## 4. VLDB '24 `UltraLogLog` Exact Poisson MLE (`src/ultraloglog.rs`)

Each 8-bit register stores `(k: 6 bits, b1: 1 bit, b0: 1 bit)` — recording the maximum leading-zero rank $k$ plus whether $k - 1$ and $k - 2$ were also observed ($d = 2$ state homomorphism: associative, commutative, idempotent).

Under the exact Poissonized model ($\lambda = n / m$ per register), rank $j$ receives $\text{Poisson}(\lambda \cdot 2^{-j})$ hits independently:
- Ranks $> k$ are absent with weight $2^{-k}$; rank $k$ is present; ranks $k - 1, k - 2$ contribute either to observed-present counts $p_j$ or absent weight $A$.
- Setting $\frac{d}{d\lambda} \log L(\lambda) = 0$ yields a strictly monotone 1D convex root equation over at most 62 non-zero bins:
  $$\sum_{j=1}^{62} \frac{p_j \cdot 2^{-j}}{e^{\lambda \cdot 2^{-j}} - 1} = A$$
- Solved via Newton–Raphson on $u = \ln \lambda$ with Taylor protection for $x < 10^{-5}$ in ~5 iterations (< 2 µs). Achieves the Cramér–Rao variance bound (**28% less memory than HyperLogLog**) across $[0, 10^{15}]$ with **zero heuristic small-range linear-counting switchovers**.

---

## 5. Streaming Statistical Sketches & Sampling (`uddsketch`, `kll`, `exp_histogram`, `heavy_hitters`, `count_min`, `alias_table`)

- **`UddSketch` (IEEE Access '20, `src/uddsketch.rs`):** Maps values into logarithmic buckets of width $\gamma = \frac{1 + \alpha}{1 - \alpha}$ across separate positive, zero, and negative domains. Unlike DDSketch's local oldest-bucket collapse (which destroys worst-case guarantees on one tail), exceeding `max_buckets` triggers a **uniform collapse** pairing every adjacent bucket $(2k, 2k+1) \mapsto k$ and updating $\gamma \leftarrow \gamma^2$ ($\alpha' = \frac{2\alpha}{1+\alpha^2}$), preserving a **strict global worst-case relative value error bound** across the entire real line.
- **`KllSketch` (FOCS '16, `src/kll.rs`):** Maintains a hierarchy of levels $h = 0, \dots, H-1$ whose capacities decay geometrically as $c^{H - 1 - h} \cdot k$ ($c = 2/3$, floor 2). Level $h$ items carry weight $2^h$; when full, the level sorts and promotes either all even or all odd indices (coin-flipped via `mix64` RNG for zero drift bias) to level $h+1$. Achieves asymptotically optimal $O(\frac{1}{\varepsilon} \sqrt{\log \log (1/\varepsilon)})$ space with distribution-free rank error for arbitrary `Ord + Clone` types.
- **`ExponentialHistogram` (DGIM, `src/exp_histogram.rs`):** Organizes power-of-2 buckets into chronological per-tier `VecDeque`s (`tiers[r]` holds buckets of weight $2^r$), each tracking exact `(start_ts, end_ts)`. Maintaining at most $k_{\max} = \lceil 1 / \varepsilon \rceil + 1$ buckets per tier ensures that when an oldest bucket straddles the sliding window boundary `now - window`, its weight is bounded by $\varepsilon$ times the exact sum of strictly-inside buckets — holding for **both unit counts and arbitrary positive integer weights** (decomposed into powers of 2 on insertion), while returning exact `[lo, hi]` bounds alongside the midpoint estimate.
- **`WeightedHeavyHitters` (`src/heavy_hitters.rs`):** Implements Metwally et al.'s Weighted Space-Saving algorithm over `F14ValueMap<K, usize>` + an indexed binary min-heap (`Vec<Entry<K>>`). Every tracked item carries `(estimate, max_error)` with the exact invariant `estimate - max_error <= true_weight <= estimate`, guaranteeing **zero false negatives** for any item exceeding $W / k$ total weight and supporting associative parallel `merge`.
- **`CountMinCu` (`src/count_min.rs`):** Estan & Varghese's Conservative Update increments only row counters currently tied at $\min_r C[r, h_r(x)]$, shrinking overestimation noise by 5×–10× on Zipfian streams while preserving the one-sided guarantee $\hat{f}(x) \ge f(x)$ and supporting `merge` and `inner_product`.
- **`AliasTable` (`src/alias_table.rs`):** Walker–Vose $O(n)$ construction packs every outcome into a single 8-byte `#[repr(C)]` slot `(prob_u32: u32, alias: u32)`. Sampling extracts two independent 32-bit halves from a single `u64` random word (using Lemire's multiply-high fast range reduction for `idx` and a branchless comparison `lo < prob_u32` for the coin flip), hitting **415 Mitem/s (~2.4 ns/draw) — 4.08× faster than CDF binary search**.

---

## 6. Optimal Learned `PgmIndex` & Cache-Line `STree` (`src/pgm.rs`, `src/stree.rs`)

- **`PgmIndex` (VLDB '20):** Builds the mathematically minimal set of $\pm\varepsilon$ piecewise-linear CDF segments in exact $O(n)$ time using `i128` shrinking-cone convex hulls (zero floating-point drift during hull construction). On 1M sorted timestamps/IDs with $\varepsilon = 32$, the entire recursive multi-level index shrinks to **93 segments (2,232 bytes — fits in L1 cache!)**. Queries predict in 1 multiply-add per level, narrow the window branchlessly to ≤ 16 elements, and finish with 2 AVX-512 `vpcmpuq` loads.
- **`STreeU32` / `STreeU64`:** Packs 64-byte aligned blocks top-down (root at index 0, permanently hot in L1). By setting the rightmost valid routing slot at every internal level to `MAX`, `count(r_j < x)` is mathematically guaranteed to stay in `0..B` with zero branches, zero clamping inside the tree descent, and exact handling of duplicates and `u32::MAX`/`u64::MAX`. Each level runs in **3 AVX-512 instructions** (`vmovdqa32` + `vpcmpud` + `popcnt`).

---

## 7. Elastic Hashing (Jan 2025) (`src/elastic.rs`)

Implements Farach-Colton, Krapivin & Kuszmaul's non-reordering open addressing:
- Partitions capacity into geometrically halving power-of-2 levels $A_0, A_1, \dots, A_{L-1}$.
- While level $i + 1$ has $> 25\%$ free space, insertion spends only a bounded logarithmic probe budget $\lceil 3 \log_2(1/\varepsilon_i) \rceil$ in $A_i$ before spilling early to $A_{i+1}$.
- Tracks exact `max_probe_len` per level so misses short-circuit immediately without scanning empty levels, supporting **95%–97% load factors** with zero element movement.

---

## 8. Tagged-Pointer Optimistic Adaptive Radix Tree (`src/art.rs`)

`ArtMap<V>` implements Leis et al. (ICDE 2013) engineered specifically for LSM MemTables and URL/path indexes:
- **8-Byte Strict-Provenance Tagged `NodePtr`:** Encodes `Leaf = 0`, `N4 = 1`, `N16 = 2`, `N48 = 3`, `N256 = 4` in the bottom 3 bits via Rust strict-provenance `addr` / `map_addr` (zero masking needed to dereference a `Leaf`; halves every child array vs 16-byte `Option<Box<Enum>>`).
- **Cache-Line Geometry:** Common 24-byte `InnerHeader` (`exact_leaf`, 8-byte aligned inline `prefix`, `prefix_len`, `num_children`) sits at offset 0 of every inner node, enabling uniform prefix checks without node-type branching. `Node4` is **exact 64 bytes** (1 cache line), `Node16` is **192 bytes** (header + all 16 SSE2 keys + first 3 children in Cache Line 0), `Node48` is **704 bytes** (with 1-instruction `(!occupied_mask).trailing_zeros()` allocation and SSE2 16-byte skip iteration), and `Node256` is **2,112 bytes**.
- **Single-Allocation Trailing-Key `Leaf`:** Packs `LeafHeader<V>` + `[u8; key_len]` into one contiguous allocation (`leaf_layout::<V>`), eliminating the extra `Box<[u8]>` pointer chase on every hit and reusing existing leaves in-place during splits.
- **Hybrid Optimistic Path Compression & Fast-Path Insert:** Prefixes `<= 8` bytes are verified branchlessly via masked `u64` XOR; longer prefixes skip directly and verify once at the leaf via inline SSE2 `fast_bytes_eq` (zero heap prefix allocations). `insert()` also descends optimistically and falls back to a `#[cold]` pessimistic split only when a `> 8`-byte ancestor prefix diverges.
- **Zero-Allocation MemTable Iterators (`iter`, `range`, `prefix_iter`, `lower_bound`):** Uses a zero-`memset` `[MaybeUninit<IterFrame>; 16]` inline stack with tail-frame replacement, direct leaf returns, and sibling prefetching — achieving **4.40×–5.74× faster lookups** and **1.71× faster inserts** than `std::BTreeMap` while beating `blart` by **1.82×–2.38×** on lookups, **1.34×** on inserts, and **1.54×** on full iteration.

---

## 9. Zero-Dependency Hybrid `FastHasher` (`src/hash.rs`)

`FastHasher` (`DefaultBuildHasher`) removes all runtime dependencies from `mouklib` while beating `foldhash`, `rapidhash`, and `xxh3` across key sizes without requiring `-C target-cpu=native`:
- **Integer Keys (`write_u8`..`write_u128`):** Single 128-bit folded multiply `mum(state ^ word, SECRET1)` with `SECRET1 ≈ 0.545 * 2^64` (balancing `lo → hi` carry probability at ~50% so all 64 input bits pass the Strict Avalanche Criterion in 1 multiply) and zero-cost `finish()`.
- **Short/Medium Slices (`<= 128 B`):** Bounds-check-free pointer reads with 3-lane/4-lane parallel `mum` (2-multiply critical path at 64 B: **55.6 GB/s**, **1.63× faster than `foldhash`**, **1.19× faster than `rapidhash`**).
- **Large Slices (`> 128 B`):** Runtime-dispatched **4-lane 256-bit VAES (`_mm256_aesenc_epi128`) → 4-lane 128-bit AES-NI (`_mm_aesenc_si128`) → 4-lane scalar `mum`**, hitting **67.9 GB/s** on 256 B and **75.1 GB/s** on 4 KiB (**2.62× faster than `foldhash`**, **1.84× faster than `rapidhash`**) with 4–5 finalization AES rounds for cryptographic-grade avalanche.

---

## 10. SIMD Processing Kernels (`src/ops.rs`)

- **Filter (`filter_gt_u32`, `filter_range_u32`, `compress_u32_by_bitmask`):** AVX-512F `_mm512_cmpgt_epu32_mask` + `_mm512_mask_compressstoreu_epi32` (`VPCOMPRESSD` writes *only* `popcnt(mask)` elements contiguously, hitting **51.2 GB/s** at 50% selectivity — **34.7× faster** than scalar!). Falls back to an L1-resident 8 KiB 256-entry AVX2 `vpermvar8x32` LUT, then scalar.
- **Two-Way In-Place Partition (`partition_u32`):** Double-ended buffered VQSort-style AVX-512 partition compressing `< pivot` left and `>= pivot` right simultaneously with zero branch mispredictions (**11.7×–15.6× faster** than scalar).
- **3-Pass 11-11-10 LSD Radix Sort (`radix_sort_u32`/`i32`):** Fuses all 3 histograms (`2048 + 2048 + 1024 = 40 KiB`, fitting in L1d) into a single input read, skips constant passes, and runs branchless `MaybeUninit` scatter (**25% fewer memory passes** than 8-bit radix sort; **1.14× faster than `radsort`**, **4.72× faster than `std::sort_unstable`**).
- **Decoupled 2×16 AVX-512F+BW Prefix Sum (`prefix_sum_u32_in_place`):** Computes local 16-lane Kogge-Stone scans on two 512-bit vectors concurrently (`v0`, `v1`) to break the loop-carried carry latency chain (**1.40× faster** than auto-vectorized scalar).

---

## 11. Storage Fabric Algorithms (`prolly`, `reconcile`, `range_filter`, `cdc`, `cache`, `prefetch`)

- **History-Independent BLAKE3 `ProllyTree` (`src/prolly.rs`):** Every level $\ell$ partitions sorted entries using a deterministic key-only boundary predicate `is_chunk_boundary(key, level, fanout_mask)`. Mutations coalesce broken right edges recursively across levels `0..=H`, guaranteeing bit-for-bit identical tree topology and 32-byte spec-exact BLAKE3-256 root digests regardless of insertion/deletion order. `Arc<ProllyNode<V>>` enables $O(1)$ CoW branching and $O(|\Delta| \log N)$ subtree-skipping `diff()`.
- **Three-Way Merge as One Walk (`src/prolly/merge.rs`):** Cursors of base, ours, and theirs always stand behind the same key. If two of them stand before subtrees of equal hash, at most one side changed anything up to the end of these subtrees, and the merged tree has whatever the third cursor holds up to there. A builder appends that range: a whole node where the builder's open nodes on that level and below are empty, so that a canonical node starts there, and single entries otherwise. Key-only boundaries make such a node canonical in the merged tree too, whatever surrounds it; only nodes on the right edge of a tree, which end without a boundary, are taken apart unless nothing follows. So a merge reads and hashes nodes only where both sides changed something nearby, and never inspects the rest of the larger change.
- **`ProllyStore`, Where the Tree Is the Index (`src/prolly/store.rs`):** A content-addressed store normally needs a map from hash to offset, which costs memory and writes of its own. Canonical topology makes it unnecessary: chunk boundaries depend on keys alone, so a node equal to a new one can only sit at the same `(level, max_key)` of the version before. Finding out whether a node is stored is a descent in an older tree, which the commit walks anyway.
  - *Commit:* new nodes are appended children first, then one of two alternating superblocks is written. The superblock carries a checksum of the bytes appended with it, so data and superblock go to disk under a **single `fsync`**, in any order: after a crash, an incomplete tail fails its checksum and the other superblock is used. Commits above 1 MiB sync the data first, which bounds what opening has to verify.
  - *Checkout:* nodes hold a hash and a file extent, and are read, checked and decoded the first time something looks inside. `diff` compares hashes kept in the parent, so shared subtrees are never read.
  - *Nodes in memory:* keys of up to 22 bytes are stored in the entry itself, and a lookup prefetches a whole node instead of missing the cache once per comparison: **2× faster `get`** on 1M entries.
- **Rateless IBLT (`src/reconcile.rs`, MIT SIGCOMM '24):** Maps each symbol deterministically to coded index `0`, then jumps via the $\alpha = 0.5$ inverse-CDF $j = i + \lceil (i + 1.5)(u^{-1/2} - 1) \rceil$ driven by a min-heap encoder ($O(1)$ amortized per symbol). The cascading peeling decoder strips already-peeled symbols lazily from future coded symbols, recovering exact `(local_only, remote_only)` in ~1.35× $d$ coded symbols without prior knowledge of $d$.
- **`GrafiteFilter` (SIGMOD '24) & `MementoFilter` (SIGMOD '25) (`src/range_filter.rs`):** `GrafiteFilter` hashes keys via block-local cyclic LPH $h(x) = (\text{mix64}(\lfloor x / M \rfloor \oplus s) + (x \bmod M)) \bmod M$ ($M = 2^{\lceil \log_2 n \rceil + (B - 2)}$) into `mouklib::elias_fano::EliasFano`, guaranteeing worst-case $\text{FPP} \le \min(1, \ell / 2^{B-2})$ in 1–2 $O(1)$ BMI2 `next_geq` calls. `MementoFilter` dynamically stores `log2(n) + fp_bits` prefix signatures mapped to inline-first sorted `u16` memento buckets in `F14ValueMap` for $O(1)$ mutable range checks (~7.6 ns/query).
- **VectorCDC `VramCdc` (USENIX FAST '25) & `FastCdc` (ATC '16) (`src/cdc.rs`):** `VramCdc` vectorizes hashless Rapid Asymmetric Maximum using 4-way unrolled AVX-512BW `_mm512_max_epu8` (256 B/iter) + `_mm512_cmpge_epu8_mask` + `tzcnt` (64 B/instr) — reaching **104 GB/s per core (30.1× faster than normalized Gear `FastCdc`)** with >80% shift-invariant deduplication under arbitrary insertions.
- **`S3FifoCache` (SOSP '23):** Small targets 10% at eviction and can borrow unused Main capacity. One hit qualifies an entry for promotion. Hits update a 2-bit frequency through `&self`; Ghost stores hashes.
- **`KangarooCache` (SOSP '21):** `KLog` queues sets by oldest sibling. Batches meeting the threshold enter `KSet` with one modeled set write. Smaller batches retry hit entries in the log and discard cold entries. Sets use FIFO with second chances. The counters exclude device I/O.
- **`LeapPrefetcher` (ATC '20):** Runs expanding-window Boyer-Moore majority vote (`w = 4, 8, 16, 32`) with exponential hit ramp-up and miss backoff in ~7.7 ns/access.


---

## 12. Dynamic Graphs, UFO Trees, Persistent CoW B+ Tree & Graph Kernels (`dynamic_graph`, `ufo_tree`, `cow_btree`, `graph`)

- **Flat-Arena Treap `EulerTourForest<M>` & Lazy-Level HDT `DynamicGraph<M>` (`src/dynamic_graph.rs`):**
  - `EulerTourForest` stores all vertex nodes (`0..V`) and recycled directed edge-dart nodes in a single flat `Vec<EtNode<M>>` slab indexed by `u32`. Bottom-up treap splits (`split_before`/`split_after`) preserve both BST inorder and deterministic SplitMix heap priorities in $O(\log V)$ without rank queries, and `detach_node` identifies dart order via `find_root_node(d2)` without extra node-count fields. Commutative [`Monoid`](src/dynamic_graph.rs) values aggregate upward, enabling $O(\log V)$ vertex-weight updates without touching connectivity and $O(k \log(V/k))$ monotone-predicate sparse descent (`for_each_matching`).
  - `DynamicGraph<M>` layers **Space-Optimized Lazy-Level HDT** (Holm–de Lichtenberg–Thorup, JACM '01 + De Man et al., PVLDB '24/'25) over `EulerTourForest<M>` at Level 0, materializing sparse, monoid-free `SparseEtt` upper levels `1..log2(V)` lazily on demand. Intrusive `(idx_u, idx_v)` adjacency `swap_remove` guarantees strict $O(1)$ edge deletion even on high-degree hubs. Non-tree cycle-edge deletions complete in $O(1)$ without touching any tree, and an $O(\log V)$ `BIT_NONTREE` root-bit check skips Phase A tree-edge promotion whenever the smaller separated component has zero level-`i` non-tree edges (eliminating one-time promotion spikes on long chains: `line 65536` worst-case drops 991× from 13.6 ms to 13.75 µs, median 671.8 ns).
  - **`DTree` (Chen, Böhlen & Helmer, PVLDB '22 / SIGMOD '25):** Single-level parent/size/intrusive-child-list forest (~24 B/vertex) applying $S_d$-reducing shortcut re-parenting on non-tree inserts (guaranteed acyclic because `du + 1 < dv` forbids `u` from descending from `v`) and monotonic-stamped shallowest-anchor replacement search on tree cuts. Excels on connectivity-only dense meshes while `DynamicGraph` dominates adversarial long paths and monoid aggregation.
- **Unbounded Fan-Out Dynamic Tree `UfoForest<M>` (`src/ufo_tree.rs`, Acar, Anderson, Blelloch & Dhulipala 2025):**
  - Contracts arbitrary-degree forests into $O(\log V)$ levels without binary ternarization using four cluster kinds (`Vertex`, `Promote`, `Hub`, `Compress`). Every cluster maintains exact half-open path monoid aggregates `[boundary_a .. boundary_b)` and `[boundary_b .. boundary_a)` (preventing endpoint double-counting and supporting non-commutative path monoids via `reverse()`), full `subtree_agg`, and boundary-relative `nearest_marked` distances.
  - High-degree `Hub` clusters store unbounded degree-1 raked children in a flat-slab `RakedNode` treap (`raked_insert`, `raked_remove`, `raked_aggregate_excluding`), delivering $O(\log \deg)$ leaf cuts/links (`try_fast_leaf_cut` / `try_fast_leaf_link`: **110.8 ns** on a 10,000-leaf hub!) and `&self` $O(\log V)$ `subtree_aggregate(u, root)` even for **non-invertible** monoids such as `MinU64`/`MaxU64`.
- **Non-Cryptographic Persistent `CowBTreeMap<K, V>` (`src/cow_btree.rs`):**
  - Path-copying B+ tree (`B = 32`) storing keys and values inline in `InlineVec<T, 32>` inside single-allocation `Arc<Node<K, V>>` nodes (zero double indirection). Right-biased 3/4 splits on sequential appends keep ordered builds dense (~75% fill), and small keys (`size_of::<K>() <= 8`) use a linear count loop that auto-vectorizes on SSE2/AVX2/AVX-512 to eliminate serial binary-search load-to-use stalls — achieving **1.23× faster lookups** and **1.49× faster sorted batch writes** than `imbl::OrdMap`, **2.03× faster lookups** than `std::BTreeMap`, and **394× faster shared-snapshot writes** than `Arc<std::BTreeMap>`.
- **Compact/Dynamic Graph Storage & Fast Kernels (`src/graph.rs`):**
  - `PackedGraph` (inspired by Sortledton VLDB '22 & CPMA PPoPP '24) keeps small neighborhoods (`<= 64`) in contiguous sorted `Vec<u32>` and promotes hubs to sorted 64-element blocks with `max_keys` skip indexing, freezing linearly into `CsrGraph`.
  - `CsrGraph::count_triangles` orients edges from lower to higher degree ($O(m \cdot \alpha(G))$) and probes an L1/L2-resident sparse-cleared 1-bit-per-vertex bitset (Schank–Wagner, **1.85× faster** than scalar merge-join), while `common_neighbors_count` uses zero-write AVX-512/AVX2 register-only block matching.
  - `DynamicDag` runs synchronized bidirectional Pearce–Kelly / BFGT search inside `[rank(v), rank(u)]` with sparse `|B| + |F|` slot relabeling and optional warm-start permutation hints (*McCauley et al., 2024*), delivering **55×–130× faster** incremental cycle checks than `petgraph`.
  - Iterative (zero-recursion) Tarjan `bridges` / `articulation_points` / `biconnected_components` handle million-node lines safely, and 65-bucket `lzcnt` `dijkstra_radix` beats `petgraph::algo::dijkstra` by **1.73×** and `BinaryHeap` on CSR by **1.30×**.


---

## 13. Procedural Worldgen, Spatial Broadphase, Voxel Kernels & Simulation Calendars (`noise`, `rtree`, `voxel`, `spatial`, `timing_wheel`)

- **0-ULP Non-FMA AVX-512 VBMI Gradient Noise & Splines (`src/noise.rs`):**
  - Strictly emits separate `mul` + `add`/`sub` instructions (never fused multiply-add contraction), guaranteeing 100% `f32::to_bits()` identity with scalar Java/Rust IEEE-754 arithmetic across x86-64 and AArch64.
  - Because every 3D Perlin gradient vector in `GRAD_{X,Y,Z}` contains at least one `0.0` component, `(gx * x + gy * y) + gz * z` is IEEE-754 bit-identical to `gx * x + (gy * y + gz * z)` across all finite inputs including `-0.0`, allowing `yz00..yz11` tables to be hoisted outside X loops into single 512-bit ZMM registers queried in 1 cycle via `_mm512_permutexvar_ps` (`vpermps`).
  - On AVX-512 VBMI CPUs, the entire 256-byte permutation table stays pinned in 4 ZMM registers (`t0..t3`); packing 4 lattice corners × 16 lanes = 64 byte indices into one ZMM resolves 64 arbitrary permutation lookups in 4 register instructions (`vpermi2b` × 2 + `vpmovb2m` + `vpblendmb`) with **zero memory gathers**, driving **15.8× faster** 9-octave vertical Y-sheets (`add_sheet_x16_y`) and **6.7×–13.0× faster** strips.
  - `spline_find_intervals_x16` uses `_mm512_cmp_ps_mask::<_CMP_NLT_UQ>` (`!(x < loc)`) so `NaN` and `-0.0` match Vanilla `Mth.binarySearch` identically (**22.8× faster**).
- **SIGSPATIAL '23 Half-Interleaved 16-Wide SoA R-Tree (`src/rtree.rs`):**
  - Stores each branch's child bounding boxes in 64-byte-aligned 16-lane `SoaBlock<D>` arrays where children `0..8` occupy even `i32` lanes `(0, 2, ..., 14)` and children `8..16` occupy odd lanes `(1, 3, ..., 15)`.
  - Under **AVX-512**, `_mm512_mul_epi32(delta, delta)` produces children `0..8`'s exact `i64` squared deltas in one contiguous ZMM and `_mm512_srli_epi64::<32>` + `_mm512_mul_epi32` produces children `8..16` in a second contiguous ZMM — **zero shuffles**. Under **AVX2**, splitting the same array into `[0..8]` and `[8..16]` yields four contiguous 4-lane `i64` YMMs — again zero shuffles.
  - Blocks with `<= 8` children (like the 3-child tail of Vanilla 19-way branches) skip the odd half completely, and `mask.trailing_zeros()` visits `< best_dist` candidates in exact left-to-right order (**11.1×–13.9× faster** 7D climate queries with 100% identical Vanilla tie-breaking).
- **Dense Voxel Lighting, Zero-Shuffle Nibbles & 9-Op Voronoi Top-3 (`src/voxel.rs`):**
  - `sky_sweep_row_u8` processes 64 columns/iter in AVX-512BW (`vpmovb2m` dead-block skip, `_mm512_maskz_subs_epu8`, masked `u8`/`u16` stores — **11.3× faster**).
  - `collect_sky_boundary_x` evaluates all 4 horizontal neighbors across 64 voxels in parallel and extracts sparse boundary hits via `tzcnt` (**7.3× faster**).
  - `pack_nibbles_u8` fuses 64→32 byte packing via `vpmaddubsw(v & 0x0F, 0x1001)` + `vpmovwb` while accumulating an `or_acc` vector for zero-section omission (**136.2 GB/s, 52.7× faster** than scalar); `unpack_nibbles_u8` reverses 32→64 bytes via `vpmovzxbw` + shift/mask/OR with zero shuffles.
  - `voronoi_3d_nearest3` packs `(dist << 4) | idx` into a single `i32` ZMM for `n <= 16` (baking lowest-index tie-breaking into the low 4 bits) and runs a branchless 4-lane vertical sorting network + 9-op sorted-triple XMM merge (**202 Mq/s = 4.95 ns/query, 2.81× faster** than scalar).
- **Dynamic SoA `AabbIndex3D` & Static 16-Ary `Bvh3D` (`src/spatial.rs`):**
  - `AabbIndex3D` uses an unrolled 2×16 branchless 6-axis masked `vpcmpd` loop (`m0 | m1 != 0`), eliminating 50/50 X/Z branch mispredictions on unsorted box sets (**3.97× faster** than AoS scalar while preserving $O(1)$ `push`/`truncate`).
  - `Bvh3D` builds spatially tight 16-child clusters via 4-level binary longest-axis median splits (`select_nth_unstable_by_key`) into 64-byte-aligned nodes traversed with a fixed `[u32; 256]` stack and single X+Z short-circuit (**43.5× faster** than AoS scalar on 2,000 boxes).
- **4-Level 64-Ary XOR-Prefix `TimingWheel<T>` (`src/timing_wheel.rs`):**
  - Partitions ticks by `(due ^ cursor)` 6-bit radix epochs across 4 levels (`64^4 = 16,777,216` ticks) plus `late` / `overflow` maps. Because buckets are strictly disjoint by epoch prefix and `advance_cursor_empty_gap` cascades top-down (`overflow → L3 → L2 → L1`) using a capacity-reused `cascade_buf`, per-tick FIFO order is unconditionally preserved, `l{1,2,3}_min[slot]` tracks exact per-slot minimum ticks for 1-cycle `tzcnt` `next_due()`, and empty gaps skip millions of ticks in $O(1)$ (**2.36× faster** than 128-ring+BTreeMap, **4.09× faster** than `std::BTreeMap`).

- **`MicroBatcher`, Predictions on Credit (`src/micro_batcher.rs`, `src/micro_batcher/learn.rs`):**
  - *Problem.* Each flush costs $C$, each item its waiting time. Sending a batch when its items have together waited $C$ is 2-competitive (Dooly, Goldman & Scott, JACM 2001), and no deterministic rule beats 2. On random arrivals it is mediocre: a rare item waits $C$ for nothing.
  - *Prediction.* Gaps fall into half-octave bins relative to $C$. A key's average gap is its context, and each context has a histogram of the next gap over all keys. With $n$ items waiting, a step in time pays if $n \cdot E[\text{time}] < w \cdot P(\text{arrival})$, where $w$ is the average cost of an item in batches that passed through the context. Merging adjacent bins until arrivals per time only fall (pool adjacent violators) turns the best waiting time into a count of bins above $n / w$.
  - *Credit.* The batcher simulates the classical rule's batch of each key next to the real one. The bank holds $(1 + 1/16)$ times what the classical rule has paid, minus what was paid and set aside for open batches, plus $4C$ to start. An open batch goes no later than a classical batch that contains all its items, which then pays for it, unless the bank covers its whole cost up to the planned tick. So the bank never goes below zero, and the total is at most $2.125 \cdot \text{OPT} + 4C$ and about one tick per item, whatever arrives. The bank is shared by all keys. The tests audit it on every step.
  - *Bookkeeping.* Classical batches need no timer of their own: they go at most $C$ ticks after they open, so a FIFO settles them in amortized $O(1)$. Real batches sit in an indexed 4-ary heap. `next_due` is exact, so a caller never wakes up in vain. Gaps of keys without open batches are kept in a direct-mapped table of up to 1 MiB.

---

## 14. Counter-Based Randomness, 2-D Point Maps & Ordered Hash Maps (`philox`, `grid_map`, `f14::ordered_map`)

- **Batched Philox4x64-10 (`src/philox.rs`):**
  - Round function, multipliers and Weyl key schedule are Random123's (`key` is bumped *between* rounds, so round `r` uses `key + r·W`). `block` is a `const fn` checked against the published known-answer vectors; the batched paths are checked against it at every length from 0 to 119.
  - AVX-512F has no 64×64→128-bit multiplication. `mul_wide` adds four `vpmuludq` partial products in an order in which no sum can carry out of 64 bits, and takes the low half from the same products instead of from `vpmullq` (which would need AVX-512DQ).
  - One group of 8 blocks is bound by latency, so 3 groups advance together. Two groups, then one, finish a batch; fewer than 8 blocks use the scalar path, which interleaves 2. An AVX2 path was measured and left out: 4.9 ns a block against 4.4 for interleaved scalar code.
  - `first_words_into` drops one multiplication of the last round and three quarters of the output.
  - **Shared middle words (`first_words_shared_into`):** draws of one step and purpose differ in two of the four counter words only. The caller passes these as two arrays, so nothing is transposed, and the products of the shared words in rounds one and two are computed once. In a caller that builds 24 whole counters in memory for each call, building and transposing them cost as much as the vectors saved.
- **Tiled `GridMap<V>` (`src/grid_map.rs`):**
  - **Tile = one cache line:** `bits: [u64; 4]` (one per point of 16×16, in key order), `before: [u8; 4]` (bits set in earlier words, at most 192) and `Vec<V>` with the values in the same order. The place of a value is `before[w] + popcount(bits[w] & below)`. Keys are not stored: they follow from tile and bit.
  - **Order without a list:** ascending `(x, z)` order is a property of the bitmaps, so nothing about insertion history is kept. A row of constant `x` runs through all tiles of a band, therefore iteration passes 16 times over the tiles of each band and takes up to 16 consecutive values from each.
  - **Window or tree.** Tiles lie in a row-major array. Above 64 tiles, the window grows by at least a quarter and keeps its previous bounds, so alternating outliers can reuse the space on both sides. If growth would exceed four slots per occupied tile, a `BTreeMap` maps coordinates to `usize` tile indices. A dense window shrinks above eight slots per occupied tile. Sparse maps reconsider a window when the occupied count halves or doubles, or on removal at 64 tiles or fewer. Moving tiles costs $O(1)$ amortized per tile.
  - **Alternatives measured:** an array of `u32` slot numbers per point with swap-removed entries has faster hits in L2 (1.3 against 2.8 ns in 3×3 neighbourhoods, with `popcnt`) and cheaper `insert`/`remove`, but needs 16 times the index memory and iterates cold maps 1.6× slower, because the values of neighbours do not lie together. A rank byte per point saves the population count, but adds 256 bytes to each tile and a second line to each cold lookup, which made that 7 % slower.
  - **`unsafe`:** only `IterMut`, because a row takes values from several tiles and a tile gives values to several rows, which no safe split of the borrow expresses. It holds a raw pointer to the tiles and turns each run of set bits into a slice exactly once.
- **`F14OrderedMap<K, V>` (`src/f14/ordered_map.rs`):**
  - A wrapper over `F14VectorMap` without `unsafe`. It is a type of its own because order must be a guarantee: no method, `Debug` and the order of `retain`'s questions included, shows the order swap-removes leave behind.
  - A flag records whether the dense entries happen to ascend. Appending greater keys and removing the greatest keep it, `sort()` restores it (sorting `u32` places, then moving each entry about once). While it holds, iteration is a slice scan; otherwise it sorts references.
- **`F14VectorMap::warm`** goes over 16 keys in three passes: ask for both lines of each index chunk, match tags and ask for all lines of the entry (up to 8), then verify and hand the entry to the caller, who can ask for what it points to. Groups shorter than 16 overlap as well. For the same reason single lookups in `F14VectorMap` now ask for the second line of the 80-byte chunk before reading the first (**6 % faster** at 1M entries of 256 B).

---

## 15. Mapped Images & Transposed Elias-Fano (`image`, `strata`)

- **Images (`src/image.rs`):**
  - The heap layout and the file layout are the same bytes: a 64-byte header (kind, format version, four words for the structure, checksums), then the arrays, each 64-byte aligned. Opening checks the header and section sizes in $O(1)$ and points into the mapping.
  - `Mappable` separates what a structure *contains* from how it is laid out. `store` lists words, arrays and nested structures, and `load` takes them back in the same order. Header, padding, checksums and bounds are handled once, outside. A nested structure is a complete image, so it can also be opened and verified by itself. `PgmIndex` nests one array per level, and `GrafiteFilter` nests its `EliasFano`.
  - Arrays are `SharedSlice<T>`: a pointer, a length, and an owner that is a `Vec` or the mapping. Reading costs the same either way, so there is one type and one query path for both.
  - Opening does not read the payload, so the payload is untrusted. Queries on a damaged file may return wrong answers or panic, but never read outside the mapping: every offset taken from a file is bounds-checked. `STree` pays for that check only on image-opened trees, through a const-generic flag. `Image::verify` checks any image on request, without knowing its type.
  - `FastHasher` uses AES instructions for long keys, so hashes can differ between CPUs, and a filter opened on another one would miss keys. Filters built from keys therefore record a fingerprint of the hasher and refuse to open where it differs. Filters built from the caller's hashes open anywhere.
  - A `Bundle` streams images one after another and ends with a sorted key directory and a footer line, so writing needs memory only for the keys, and opening reads only the end.
  - `write_atomic` writes to a temporary file, syncs it, renames it, and syncs the directory, so readers that map the old file keep it.
- **`StrataBitmap` (`src/strata/`):**
  - Elias-Fano stores suffixes bucket by bucket, so locating a bucket is a `select`. Strata stores the same suffixes transposed: stratum $j$ holds the $j$-th suffix of every bucket that has one, and per-bucket counts are small fixed-width fields. The lanes present in stratum $j$ are `counts > j`, one `vpexpandb` puts the suffixes into their lanes, and one `vpcmpeqb` compares 64 buckets of two sets.
  - Lane sets are nested, so as the left side goes deeper the number of right-hand strata that still matter only falls. A monotone cursor tracks it.
  - A chunk of 65,536 values uses the smallest of six forms. The encoder computes the size of each form for the chunk at hand. Only the 16-bit form is also capped, at 28 values, which bounds the depth of the strata that a whole span shares.
  - AVX2 + BMI2 and portable kernels read the same bytes and are tested against the AVX-512 one. AVX2 has no `vpexpandb`, so placing 64 suffixes takes four table-driven `vpshufb`.
  - Real nodes are sparse and skewed: most strata of a deep node serve a few long buckets, so comparing whole strata is mostly wasted. *Sifting* takes the values of the sparser side as a list and looks all of them up in one stratum of the other side at a time, at `popcount(lanes & below)`. After each stratum it keeps only the values that can still match. The cost follows the list and not the depth of the node. AVX2 sifts wherever one side is a short list or a 64-lane node, AVX-512 only where the strata are deep.
  - Kernel methods must not be called from closures. A closure does not inherit `#[target_feature]`, so the intrinsics in it compile to function calls.
- **Related work, and what `StrataBitmap` takes from it:**
  - [On Slicing Sorted Integer Sequences](https://arxiv.org/abs/1907.01032) (Pibiri, 2019) cuts the universe into chunks of $2^{16}$ and blocks of $2^8$ values and stores a sparse block as an array of 8-bit suffixes. The 256-lane form holds the same suffixes. It differs in their order, across blocks instead of block by block, and in fixed-width counts instead of a 2-byte header per block.
    In `benches/postings` (MS MARCO) the transposed order and the smaller counts save 22% of the space, 10% on clustered lists. With the same query plan and AVX-512, `StrataBitmap` answers in 0.8 times the time on lists in natural order and is level on clustered ones. With AVX2 it is level on natural lists and slicing is about 1.2 times as fast on clustered ones.
    `Layout::Sliced` is the answer to that: slices as in the paper, but with a presence bitmap and one size byte each instead of a 2-byte header, runs, and the span-level strata for sparse chunks. It takes 6% to 8% less space than the original and 0.83 times its time on clustered lists.
  - Mixing the two layouts chunk by chunk does not work. Choosing the smaller form per chunk saved 6% of the space on clustered lists but no time, because a pair of unlike forms is decoded to a bitmap. The layout is therefore a property of the whole set.
  - [BATMAP](https://arxiv.org/abs/1102.1003) (Amossen & Pagh, 2011) already compares two sets position by position, without data-dependent branches, on 8-bit remainders, and replicates the smaller table over the larger. It hashes and stores every element twice so that one slot per position suffices. Strata keeps values in order and stores each once, and handles crowded buckets with further strata.
  - [Trie-Compressed Intersectable Sets](https://arxiv.org/abs/2212.00946) (Arroyuelo & Castillo, 2022) intersects compressed binary tries, and reports less space and up to 1.9 times the speed of Roaring on web collections. That did not carry over to `benches/postings`, where its tries are the slowest.
  - [Roaring Bitmaps: Implementation of an Optimized Software Library](https://arxiv.org/abs/1709.07821) and [SIMD Compression and the Intersection of Sorted Integers](https://arxiv.org/abs/1401.6399) (both Lemire et al.) cover the containers and SIMD kernels it is benchmarked against.

---

## 16. Frozen integer dictionaries (`src/frozen/`)

`MphfU64` assigns each of $n$ distinct keys its own slot in $[0,n)$. The design follows [PtrHash (Groot Koerkamp, SEA 2025)](https://doi.org/10.4230/LIPIcs.SEA.2025.21) with a single partition, one byte per bucket and a plain array for remapping overflow slots.

- **Partitioning.** XOR with a fixed seed and `mix64` are both permutations of 64-bit words. Sorting the result therefore puts duplicate keys next to one another and groups the hashes by bucket. The bucket number comes from the high half of the product of the hash and $\lceil n/3\rceil$. The input order has no effect on the image.
- **Placement.** Process larger buckets first. A pilot byte selects a salt for the second hash. Try the 256 pilots against an occupancy bitmap, rejecting any that put two members in the same slot. If none finds only free slots, consult the slot owners. Score each collision by the square of the displaced bucket's size and protect the four most recent placements against immediate eviction. Clear every affected bucket in full and queue it for reinsertion. Each placed bucket therefore owns all of its slots and every pending bucket owns none.
- **Termination.** Each attempt permits at most $\lceil n/3\rceil + 64$ displacements. Buckets larger than 64 keys, exhausted budgets and impossible placements trigger a new seed. After eight attempts construction returns `PlacementFailed`. Construction takes $O(n\log n)$ time including sorting and $O(n)$ temporary space. Offsets and remap entries are checked to fit in 32 bits by limiting input to `u32::MAX` keys.
- **Removing slack.** Placement uses $n + \lceil n/100\rceil$ slots. Every occupied overflow slot implies one hole in the first $n$ slots. Pairing the two in order gives a bijection onto $[0,n)$. An unused overflow slot maps to zero and can only be reached by a nonmember. The two routing arrays use $\lceil n/3\rceil + 4\lceil n/100\rceil$ bytes.
- **Membership.** A nonmember may land in any slot. `FrozenSetU64` checks its stored key, and `FrozenMapU64` checks the first word of a two-word record before returning its value. This needs no reserved key or value. Batches prefetch pilot bytes and then records for groups of 16 queries. The tail uses scalar lookups.
- **Images.** The header records the count and seed. Array sizes follow from the count. The three versioned image kinds share the same routing layout, with zero, one or two words of record data per slot. A remap destination from disk is bounded before indexing, even when the payload is damaged. The stored hash calculation is part of the file format. Changing it requires a new version. Clients should persist external IDs, since rebuilding can change slot numbers.

---

## 17. Hybrid rank and select (`src/hybrid.rs`)

`HybridBitVec` stores an immutable mask in 256-bit blocks, following the local encoding approach of [Chiu and Kempa, SEA 2026](https://doi.org/10.4230/LIPIcs.SEA.2026.12). Our layout uses absolute offsets every 16 blocks and separate samples for each bit value.

- **Encoding.** Number bits from the low end of each word and zero-fill the last block. Choose the shortest of 32 literal bytes, one byte per minority position or one byte per change of bit. A change at the start of a word counts only if its low bit differs from the high bit of the preceding word in the same block. Uniform blocks need no payload.
- **Decoding.** A 16-bit header stores the one count in bits 0–8, byte length in bits 9–14 and a flag in bit 15. Literal blocks win ties at 32 bytes. A shorter block whose length equals the minority count is a list of positions of the bit given by the flag. Otherwise the flag gives the first bit and each listed position starts a new run. These tie rules are part of the image format.
- **Rank and access.** Each group of 4,096 bits has a 64-bit prefix count and a 64-bit byte offset. Sum at most 15 preceding headers to locate the payload and its rank. A rank counts the half-open prefix and clamps at the logical length.
- **Select.** Sample the group containing every 4,096th occurrence of each bit, beginning at occurrence zero. Binary-search the sampled interval for the rightmost group with prefix count at most the requested occurrence. This skips arbitrarily long stretches of the other bit. Walk up to 16 headers and decode one block. Padded zeros cannot be selected because the global count excludes them. Select takes logarithmic time in the number of groups between samples in the worst case.
- **Images.** The `HBV1` header gives the logical length, one count and payload length. The two directories, payload and zero and one samples are mapped in place. Opening checks their sizes. As with other image types, validating the file contents is the caller's responsibility for untrusted data.

---

## 18. Bounded adaptive frequency counters (`src/count_min/adaptive.rs`)

`AdaptiveCountMin` combines [Sublime's copying approach to expansion](https://arxiv.org/abs/2603.14190) with conservative updates and fixed-size shared overflow counters. Sublime uses variable-length extensions and can allocate external tails. Here the maximum retained table size is explicit and the overflow cells can introduce extra collisions. The paper's error bounds do not transfer to this variant.

- **Layout.** A 64-byte aligned line contains 32 byte counters and four `u64` counters. Values 0 through 254 are literal. Byte 255 directs lane `i` to wide counter `i % 4`. A promoted lane never returns to literal mode until `clear`. Unpromoted lanes remain independent even when their wide counter is occupied.
- **Update.** Use the same four-row double hashing as `CountMinCu`. Find the minimum of the four addressed counts, add the weight with saturation and raise each count to at least that target. Promotion takes the maximum of the target and the existing shared value. Thus counts never decrease. The estimate increases by at least the added weight up to saturation, preserving the upper bound on the true frequency.
- **Growth.** Each group contains one line per row. The low five hash bits select a lane. The next bits masked by the group count minus one select the group. Doubling copies the groups in order, so each key sees its old count in either half. The next threshold quadruples until it would overflow or the table reaches its budget. A weighted update that crosses several thresholds allocates the final size once. Resizing can temporarily require both tables. `clear` returns to the initial size and schedule.

---

## 19. Wavelet matrices and timestamped observations (`src/wavelet/`)

`WaveletMatrixU32` implements the [wavelet matrix of Claude, Navarro and Ordóñez](https://www.sciencedirect.com/science/article/pii/S0306437914000945) with one `HybridBitVec` per level. `TimeSeriesU32` adds an `EliasFano` index on timestamps. The two indexes share the original row order, so neither needs to store a row permutation.

- **Encoding.** Subtract the minimum value and store one level per significant bit of the resulting span. Empty and constant columns have no levels. At each bit, starting at the most significant, record the current order’s bit vector. Stably partition the entire column into zeros then ones for the next level. Two reusable arrays of codes and a packed bit buffer take linear scratch space. Construction takes O(n × (1 + d)) time for n rows and d levels.
- **Mapping a range.** At a level with Z zeros, a prefix of length p contains r = rank1(p) ones. Its zero endpoint maps to p − r and its one endpoint to Z + r. Applying this to both ends of a half-open interval gives both child intervals. Stability preserves each child’s original ordering. Access reads a bit and its rank from one decoded block and follows the corresponding branch.
- **Counts and order statistics.** When following a search value’s one branch, add the size of the skipped zero interval to the count of smaller values. The final interval length counts equal values. Its position alone cannot give the sorted rank because global partitioning leaves codes in bit-reversed order. Two lower bounds give a value-range count. To find the k-th smallest value, take the zero branch if it contains more than k rows. Otherwise subtract its length and take the one branch.
- **Select.** Follow the requested value, then pick occurrence k within its final interval. Walk the levels backwards. A zero position j came from select0(j) and a one position j came from select1(j − Z). This recovers the original row even for duplicates. Each reverse step has the select cost described in §17. Other queries use at most two descents of at most 32 levels. No query allocates.
- **Time windows.** Store nondecreasing offsets from the first timestamp. Each boundary becomes a lower bound in the timestamp column using `next_geq`. To include all rows tied at an upper endpoint, search for its checked successor. A missing successor means the end of the column. The same conversion handles inclusive value bounds. Queries with the same time bounds can reuse the result of `rows`.
- **Images.** `WM32` stores the length, minimum and maximum in its header. Their span determines how many nested `HBV1` images follow. `TS32` stores the time origin, followed by `ELFA` and `WM32` images. Opening checks the nested kinds, dimensions and matching row counts. It allocates at most 32 level descriptors and keeps each array in the image. The optional full checksum covers the nested images too.

The [request latency example](examples/request_latency.rs) bundles an exact `FrozenMapU64` from external request IDs to original row numbers with the time series. Its two components must describe the same snapshot. Rebuilding the frozen map can change its internal slots without changing the row numbers stored as values.

---

## 20. Succinct byte dictionaries (`src/dictionary/`)

`LoudsDictionary` combines [Jacobson’s level-order unary degree sequence (LOUDS)](https://gwern.net/doc/cs/algorithm/information/compression/1988-jacobson.pdf#page=106) with path compression. A node has two numbers. Its breadth-first position locates its children. Its first key’s lexicographic ID locates the corresponding interval of values in a sorted dictionary.

- **Construction.** Sort borrowed keys by byte order and fold duplicates. For `encode`, scatter each sorted ID to all its original row positions. Process the root and successive child groups in a queue. Each group is a contiguous slice of sorted keys with a known number of bytes consumed. If the first key ends here, mark this node terminal and skip that key before forming child groups. Within each group the first and last keys determine the longest common prefix. This collapses unary paths while preserving every stored prefix, including the empty key at the root.
- **Topology.** Number nodes from zero in breadth-first order. A node with d children emits d ones then a zero into a `HybridBitVec`. Each one introduces a nonroot node. With zero-based select, `end(i) = select0(i) − i + 1` counts the root and all children introduced through node i. Its children occupy `end(i − 1)..end(i)`, with start 1 for the root. A second `HybridBitVec` holds terminal flags.
- **Labels.** Edge i into node i > 0 begins with `heads[i − 1]`. Binary search only the sorted first bytes for the current parent's children. Compare the selected edge's remaining bytes in `tails[ends[i − 1]..ends[i]]`, where `ends` is a nondecreasing `EliasFano` sequence beginning at zero. A prefix ending inside a matching edge covers the whole child subtree. An exact key must end at a terminal node.
- **Sorted IDs.** Every subtree occupies a contiguous ID interval. Store only its start, using a run of consecutive IDs wherever possible. Node i starts a run when `first(i) − i` changes, with arithmetic modulo 2³². Mark the root and each change in a third `HybridBitVec`. Adding i to `offsets[rank1(i + 1) − 1]` recovers the first ID, even when a breadth-first node number exceeds the key count. The next sibling's first ID is the upper bound. A last child inherits its parent's upper bound, starting with the key count at the root. On a miss the next subtree identifies the insertion position.
- **Reverse lookup and scans.** To recover a key by ID, descend through the last child whose start does not exceed the ID, appending its label. Stop at a terminal with the requested ID. An ordered scan instead visits each terminal before its children. It reuses a key buffer and a stack of pending siblings, so storing every prefix of a long key does not consume the call stack.
- **Images.** The `LCD1` header records the number of keys and tail bytes. Nested images hold degrees, terminal flags, tail ends and run starts. The run offsets, first bytes and tails follow as mapped arrays. Opening checks dimensions and counts. The usual image trust and verification rules apply.

The [path events example](examples/path_events.rs) passes a prefix interval directly to `TimeSeriesU32::count`. Each row holds a path ID, so repeated names count as separate events. A `FrozenMapU64` maps each external request ID to a row. Keep the three indexes together when publishing a snapshot because changes to the name set can change the sorted IDs.

---

## 21. Inverted indexes (`src/search/inverted.rs`)

`InvertedIndex` joins a `LoudsDictionary` vocabulary to immutable posting lists. A term ID selects a list. A document ID identifies an application record and can occur in any number of lists. The two ID spaces are independent.

- **Construction.** Sort borrowed (term, document ID) pairs first by byte string, then by ID, and remove duplicate pairs. The sorted builder accepts strictly increasing terms and strictly increasing nonempty lists, skipping the sort of all pairs. The pair builder uses one reusable buffer for the current group. Both builders write a single byte buffer and copy it once into aligned storage when finished.
- **Representation.** One 64-bit directory entry per term records the byte position immediately after the previous list. The last entry records the total byte count. Positions are multiples of four, so bit zero selects a bitmap. Packed IDs occupy the entire interval between consecutive masked positions. A bitmap starts at the next 64-byte boundary within that interval. Charge its alignment gap, image header and padded bitmap words to the current term. Choose it only when that sum is smaller than four bytes per ID. Lists of up to 32 IDs skip the bitmap trial altogether. A rare term therefore needs no per-list image header.
- **Intersection.** Two packed lists advance a cursor in the longer list for each ID in the shorter one. A gap of at least 16 entries triggers binary search. Two bitmaps use the compressed `StrataBitmap` kernels. For a mixed pair, counting probes the packed IDs individually and listing filters a copy in place. For three or more terms, start with the two shortest lists and filter survivors in order of increasing list length. An absent required term ends the search.
- **Union.** Exact terms resolve to sorted, deduplicated term IDs. Prefixes already give a contiguous range of IDs, including prefixes ending inside a compressed edge. Append each posting list, radix sort if needed and deduplicate. Peak scratch space scales with the number of postings visited. For wide prefixes with many overlapping lists, callers can visit individual lists via `dictionary().prefix_range` and `postings`.
- **Images.** The `INV1` header stores the posting data length. A nested `LCD1` dictionary determines the directory length. The directory and data follow as aligned sections. Opening checks the outer dimensions, first position and sentinel. Each lookup checks its byte range and opens one packed slice or nested `STRA` image. A retained posting list shares the owner of the original bytes. Opening a large index therefore needs no per-term allocations. Use `Image::verify` to check the whole snapshot before querying it.

The [catalog example](examples/catalog_search.rs) keeps product availability in a separate `StrataBitmap`. Intersecting availability with the sorted results lets the application change stock independently of the tag vocabulary.

## 22. Integer value histograms

[`Histogram` and `Histogram32`](src/histogram/mod.rs) classify nonnegative integer observations. A fixed immutable layout is shared by workers. The upper edges are inclusive. The first bucket starts at zero and each next bucket starts one tick after the preceding upper edge. No input is rounded to a floating-point tick.

For geometric scale `s`, each octave has up to `w = 2^s` intervals. The grid stores exact floors of `2^(e+j/w)`. The [mantissa table](src/histogram/edges.rs) contains `floor(2^(63+i/256))` for `i = 0..255`. Because every supported width divides 256, the appropriate table entry shifted right by `63−e` gives the required floor. Exact powers of two are handled separately. Duplicate edges disappear and the last interval ends at the caller's maximum. Zero and one are singleton buckets when present.

For `x > 1`, the leading bit of `x−1` selects the octave, placing exact powers of two in the preceding interval. A compact directory narrows the binary search to that octave. Extra explicit thresholds split the grid before constructing the directory. If the resulting edge count exceeds u16, or for arbitrary explicit layouts, use a global binary search. Only the counters are per group.

Each update checks the value, total and bucket width before mutation. A merge requires identical edges. If the combined total fits a single counter, every bucket sum must fit. Otherwise a validation pass precedes the addition. Retraction first checks every bucket for underflow. Callers must identify the original contribution and ensure common units.

Select the nearest rank with an exact u128 product and scan from the nearer tail. The selected interval is exact even when its representative is approximate. For a strict threshold inside one bucket, count the suffix beyond that bucket as definite and include the straddling bucket only in the possible total. At an upper edge the two answers coincide. See [measurements and error bounds](docs/benchmarks/histograms.md).
