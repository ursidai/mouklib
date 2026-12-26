# Ordered lookups, integer sets and prefix maps

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

The choice depends on whether keys change after construction. For frozen IDs see [minimal perfect hashing](frozen.md).

Run from the repository root.

```sh
cargo bench --bench sota -- ordered_lookup int_set_successor prefix_map_urls memtable_workloads
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

## Ordered Search & Succinct/Learned Indexes (1,000,000 sorted keys, 100k queries)

| Implementation | Median | Throughput | Index Footprint | Relative |
|---|---:|---:|---:|---|
| **`mouklib::STreeU32` (AVX-512 batch)** | **759.6 µs** | **131.6 Mitem/s** | ~4.3 MiB | **4.1× faster than `bbtree::get_many`, 11.5× faster than `std::BTreeMap`** |
| **`mouklib::STreeU32` (AVX-512 single)** | **1.569 ms** | **63.7 Mitem/s** | ~4.3 MiB | **2.26× faster than `bbtree::get`** |
| **`mouklib::EliasFano::next_geq`** | **2.397 ms** | **41.7 Mitem/s** | **0.89 MiB (7.50 bpe)** | **8.5× smaller than `Vec<u64>`** and faster than `binary_search` & `bbtree`! |
| `std::slice::partition_point` | 2.483 ms | 40.3 Mitem/s | 4.0 MiB (keys only) | Baseline |
| **`mouklib::PgmIndex` (AMAC + AVX-512)** | **3.118 ms** | **32.1 Mitem/s** | **2,232 bytes (93 segs!)** | **3,750× smaller index** than data; matches `bbtree::get_many` |
| `bbtree::unsync::BBTreeMap` (`get_many<16>`) | 3.117 ms | 32.1 Mitem/s | Dynamic B-tree | SOTA dynamic B-tree |
| `std::collections::BTreeMap` | 8.760 ms | 11.4 Mitem/s | Dynamic B-tree | 11.5× slower than `STree` |

## Ordered Integer Sets (200k keys in `[0, 1M)`, 100k queries)

| Operation / Implementation | Median | Throughput | Relative |
|---|---:|---:|---|
| **`mouklib::BitTrie64::successor`** | **91.87 µs** | **1.088 Gitem/s** | **55.1× faster than `bbtree::BBTreeSet`, 68.8× faster than `std::BTreeSet`** |
| `bbtree::unsync::BBTreeSet::range` | 5.062 ms | 19.75 Mitem/s | — |
| `std::collections::BTreeSet::range` | 6.321 ms | 15.81 Mitem/s | — |
| **`mouklib::BitTrie64::contains`** | **35.08 µs** | **2.850 Gitem/s** | **8.18× faster than `roaring::RoaringBitmap`** |
| `roaring::RoaringBitmap::contains` (0.12) | 286.9 µs | 348.4 Mitem/s | — |

## Prefix Maps & Storage Engine MemTable Workloads (100k 67-byte shared-prefix URLs)

| Workload | `mouklib::ArtMap` | `blart::TreeMap` | `bbtree::BBTreeMap` | `std::BTreeMap` | Verdict |
|---|---:|---:|---:|---:|---|
| **Point Lookup (50k AMAC)** | **1.632 ms** (30.6 M/s) | — | — | — | **5.74× faster than `std`**, **2.38× faster than `blart`**, **4.55× faster than `bbtree`** |
| **Point Lookup (50k scalar)** | **2.129 ms** (23.5 M/s) | 3.885 ms | 7.424 ms | 9.366 ms | **4.40× faster than `std`**, **1.82× faster than `blart`**, **3.49× faster than `bbtree`** |
| **MemTable Insert (100k writes)** | **10.72 ms** (9.33 M/s) | 14.39 ms | 18.97 ms | 18.28 ms | **1.71× faster than `std`**, **1.34× faster than `blart`**, **1.77× faster than `bbtree`** |
| **Short Range Scan (10k × 32)** | 4.752 ms (67.3 M/s) | — | **2.798 ms** | 3.424 ms | Contiguous B-tree leaves lead 1.39×–1.70× on short scans |
| **Full Sorted Flush (`iter` 100k)** | **922.7 µs** (108 M/s) | 1.419 ms | **257.2 µs** | 289.9 µs | **1.54× faster than `blart`** (< 1 ms total flush); B-tree leaf arrays lead raw scan |
