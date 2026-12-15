# mouklib changelog

Dates use UTC. Benchmark results come from each version’s README.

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
