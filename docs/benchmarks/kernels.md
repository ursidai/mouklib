# SIMD operations, hashes and sorted merges

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Select the row matching your key size, input distribution and available CPU instructions.

Run from the repository root.

```sh
cargo bench --bench sota -- simd_ops_and_sort hashers_sota kway_merge_32
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

## SIMD Processing Kernels & Sorting (1M `u32`, 50% worst-case selectivity)

| Kernel | `mouklib` | Baseline | Speedup |
|---|---:|---:|---:|
| **`ops::filter_gt_u32` (AVX-512 `VPCOMPRESSD`)** | **78.13 µs (12.79 Gitem/s = 51.2 GB/s)** | Scalar: 2.714 ms | **34.7× faster** |
| **`ops::partition_u32` (AVX-512 dual compress)** | **185.8 µs best / 247 µs med** | Scalar: 2.898 ms | **11.7×–15.6× faster** |
| **`ops::radix_sort_u32` (3-pass 11-11-10)** | **1.951 ms (512 Mitem/s)** | `radsort`: 2.219 ms · `std::sort_unstable`: 9.209 ms | **1.14× faster than `radsort`**, **4.72× faster than `std`** |
| **`ops::intersect_sorted_u32` (AVX-512 + gallop)** | **316.6 µs (1.54 Gitem/s)** | Scalar merge: 1.440 ms (`roaring`: 107 µs compressed) | **4.55× faster than scalar** |
| **`ops::prefix_sum_u32_in_place` (AVX-512F+BW)** | **172.0 µs (5.81 Gitem/s)** | Scalar: 241.5 µs | **1.40× faster** |

## Built-In Zero-Dependency Hasher (`FastHasher`, default target flags — zero `RUSTFLAGS`)

| Key Size | **`mouklib::FastHasher`** | `rapidhash` (v3 / fast) | `foldhash` | `xxh3` | Result |
|---|---:|---:|---:|---:|---|
| **`u64` (200k)** | **65.61 µs** (3.05 G/s) | 69.50 µs (2.88 G/s) | **65.34 µs** (3.06 G/s) | — | Ties `foldhash` (within 0.4%), **1.06× faster** than `rapidhash::fast` |
| **`64 B` (50k)** | **57.59 µs** (**55.6 GB/s**) | 68.36 µs (46.8 GB/s) | 93.66 µs (34.2 GB/s) | 79.70 µs (40.2 GB/s) | **1.63× faster than `foldhash`**, **1.19× faster than `rapidhash`**, **1.38× faster than `xxh3`** |
| **`256 B` (50k)** | **188.5 µs** (**67.9 GB/s**) | 282.8 µs (45.3 GB/s) | 245.8 µs (52.1 GB/s) | 346.1 µs (37.0 GB/s) | **1.50× faster than `rapidhash`**, **1.30× faster than `foldhash`**, **1.84× faster than `xxh3`** |
| **`4 KiB` (10k = 40 MiB)** | **545.0 µs** (**75.1 GB/s**) | 1.005 ms (40.8 GB/s) | 1.427 ms (28.7 GB/s) | 1.480 ms (27.7 GB/s) | **2.62× faster than `foldhash`**, **1.84× faster than `rapidhash`**, **2.72× faster than `xxh3`** |

## Branchless $k$-Way Merge (`k = 32` sorted runs, `divan` + `perf stat`)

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
