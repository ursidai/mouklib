# Membership, frequencies and sampling

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Choose the error metric first. See the [histogram comparison](histograms.md) for p99 value error, threshold ambiguity and merge cost.

Run from the repository root.

```sh
cargo bench --bench sota -- filters_and_sketches streaming_stats
cargo run --release --manifest-path benches/storage/Cargo.toml -- frequency
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

## Probabilistic Filters, Streaming Statistics & Sampling

| Benchmark (100k items/ops) | `mouklib` (median) | Throughput | Comparison and notes |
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

## Frequency counts under a memory limit (experimental)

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
