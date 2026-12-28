# Hash maps and caches

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Compare mutation cost with scan speed. For sorted listings and clustered points see [ordered maps and grids](grids.md).

Run from the repository root.

```sh
cargo bench --bench sota -- cache_eviction hashmap concurrent_map_reads
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

## Eviction Cache (200k accesses, cap = 16,384)

Each access draws from `0..8_192` with 80% probability and `8_192..108_192`
otherwise, using a uniform draw within the selected range.

| Implementation | Median | Throughput | Relative |
|---|---:|---:|---:|
| **`mouklib::cache::SieveCache`** | **1.171 ms** | **170.7 Mitem/s** | **1.00× (Winner)** |
| `lru::LruCache` (0.19) | 1.861 ms | 107.4 Mitem/s | 1.59× slower |
| `quick_cache::unsync::Cache` (0.8) | 2.105 ms | 95.0 Mitem/s | 1.80× slower |

## Hash map churn, dense iteration and lookup

| Benchmark | `mouklib` | Comparison | Result |
|---|---:|---:|---|
| **Delete/Insert Churn** (240k pairs @ ~85% load) | **`F14ValueMap`: 2.082 ms** (115.2 M/s) | `hashbrown` 2.242 ms · `indexmap` 4.359 ms | **1.08× faster than `hashbrown`**, **2.09× faster than `indexmap`** |
| **128B Value Full Iteration** (100k entries) | **`F14VectorMap`: 50.55 µs** (1.98 G/s) | `indexmap` 50.97 µs · `hashbrown` 89.14 µs | **1.76× faster than `hashbrown`**, matches `indexmap` |
| **1M Lookup (50% hit)** (100k queries) | `F14ValueMap` AMAC: **299 µs** (334 M/s) · `ElasticHashMap` (95% load): 2.19 ms | `hashbrown` 224 µs · `indexmap` 379 µs · `std` 916 µs | **3.06× faster than `std`**, **1.27× faster than `indexmap`** |
| **8M Lookup (200+ MiB)** (100k queries) | `F14ValueMap` scalar: **391 µs med / 394 µs mean** (416 µs max) | `hashbrown`: 278 µs med / 447 µs mean (1.47 ms max) | **3.5× tighter worst-case latency** than `hashbrown` |

## Concurrent Hash Map Reads (200k keys, 50k queries/thread, `t = 1, 4, 8`)

| Implementation | `t = 1` (med) | `t = 4` (med) | `t = 8` (med) | Notes |
|---|---:|---:|---:|---|
| **`mouklib::ConcurrentF14U64Map`** | 643.5 µs | 683.2 µs | **686.2 µs** | Flat zero-contention scaling; **3.65× faster than `scc::HashMap` at `t=8`** |
| `scc::HashMap` (3.9) | 649.2 µs | 1.469 ms | 2.502 ms | Contention degrades 3.85× from `t=1` → `t=8` |
| `scc::HashIndex` (EBR, 3.9) | **359.6 µs** | **558.8 µs** | **375.0 µs** | Fastest pure-read EBR index |
