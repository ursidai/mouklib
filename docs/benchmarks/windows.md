# Exact time-window analytics

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

For bounded approximate live distributions see [histograms](histograms.md).

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- wavelet
```

Measurements carried forward from v0.8.0.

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

Run [`cargo run --example request_latency`](../../examples/request_latency.rs) to combine a `FrozenMapU64` of request IDs and a `TimeSeriesU32` in one `Bundle`. The example retrieves an individual request, computes the surrounding ten seconds’ exact p95 and counts slow requests.

**Time per query in microseconds.** Each method finds both timestamp boundaries. The plain method uses binary search followed by a scan for counts or a copy into reusable scratch space and `select_nth_unstable` for p95. The mapped method queries an already resident image. We checked every result against the plain method.

| Window | Count, plain | Count, mapped | p95, plain | p95, mapped |
|---|---:|---:|---:|---:|
| 64 rows | 0.154 | 0.196 | 0.247 | 0.351 |
| 4,096 rows | 0.652 | 0.301 | 2.841 | 0.367 |
| 65,536 rows | 8.210 | 0.370 | 40.712 | 0.416 |

The input has 1,048,576 uniformly distributed 12-bit measurements, four per timestamp. The raw `u64` timestamps and `u32` values occupy 12 MiB together. The mapped file is 1.86 MiB and construction took 17.0 ms before serialization. Use plain arrays for short windows or infrequent queries. Compression depends on the data. A separate uniformly random 32-bit column required 4.44 MiB for the matrix versus 4 MiB for plain values.

Reproduce with `cd benches/storage && cargo run --release -- wavelet`. The benchmark counts values of at least 3,500 and uses nearest-rank p95. It alternates method order over nine timed rounds after warmup, using 4,096, 2,048 and 128 random windows per round respectively. Results are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.
