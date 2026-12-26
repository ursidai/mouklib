# Latency histograms and alert accuracy

[All benchmarks](../../BENCHMARKS.md) · [What to use](../../GUIDE.md#latency-and-distributions) · [Implementation](../../src/histogram/mod.rs)

**For raw integer durations and a mix of dashboards and standing alerts, start with scale 6 and insert the alert thresholds as explicit boundaries.** In this test adding a 500 ms boundary took four extra bytes per group, resolved all six ambiguous windows and left observed p99 error unchanged. For one fixed rule, two exact counters cost much less.

## How much accuracy costs

The input has 96 deterministic populations of 50,000 durations each. We compare each p99 against the exact sorted 49,500th value. The error columns show the 95th percentile and maximum of absolute relative **value** error across populations. They measure a different property from rank error. The time columns measure updates, warm reads and merging eight summaries, respectively.

| Method | Bytes/group | ns/update | p99 read ns | Merge 8 ns | p95 error | Worst error |
|---|---:|---:|---:|---:|---:|---:|
| Scale 3 | 736 | 3.26 | 12.13 | 131 | 4.212% | 4.312% |
| Scale 5 | 2,584 | 4.54 | 50.41 | 380 | 1.065% | 1.079% |
| Scale 6 | 4,876 | 5.27 | 80.93 | 662 | 0.528% | 0.540% |
| Scale 6 + 500 ms | 4,880 | 5.27 | 80.77 | 662 | 0.528% | 0.540% |
| Scale 6, u64 | 9,720 | 12.42 | 81.40 | 1,262 | 0.528% | 0.540% |
| Scale 8 | 17,352 | 6.50 | 259.62 | 2,194 | 0.131% | 0.134% |
| UDD, 1,024 buckets, initial 1% | varies | 15.94 | 103.95 | 8,376 | 0.907% | 0.974% |

The grid estimates agreed exactly between single-stream and eight-way merges in all trials. The UDD merged p95 error was 0.907% here. UDD adapts to a changing value range and accepts floating-point data. The grid needs a chosen tick size and rejects observations above its maximum.

Grid rows use `Histogram32` unless marked u64. Bytes count the inline object plus the actual counter slice on this 64-bit host. They exclude allocation overhead and the immutable layout shared by `empty_like()`. The scale-6 layout with a cut has 1,212 upper edges of eight bytes each and a shared directory. `Histogram32` checks bucket overflow. Use `Histogram` if a single bucket could exceed 4,294,967,295, including after merging.

## Where a percentile estimate can mislead

Suppose 200 requests include two definitely above 500 ms and one in a bucket spanning 500 ms. The answer to “is p99 over 500 ms?” depends on the ambiguous request. Assigning a midpoint would guess. `count_above` returns a range. An explicit boundary removes the ambiguity without requiring a finer grid everywhere.

We enumerated all 81 integer millisecond values from 460 to 540 for one request. Each appeared alongside either one or two slow requests at 900 ms, with the rest at 100 ms. The strict comparison fires above two slow requests. All definitive decisions agreed with the raw observations.

| Layout | Ambiguous windows out of 162 |
|---|---:|
| Scale 3 | 44 |
| Scale 5 | 11 |
| Scale 6 | 6 |
| Scale 8 | 1 |
| Scale 6 with 500 ms boundary | 0 |
| Two explicit buckets split at 500 ms | 0 |

This test intentionally targets the decision boundary. Its ambiguity rate cannot predict the rate on a different distribution. A new boundary can classify incoming raw observations exactly. It cannot split a previously collected bucket without extra information.

## High cardinality changes the choice

Each of 8,192 groups received 128 durations, one per shuffled pass. Times include the indexed update using a preassigned group ordinal. Allocation and generating the input are outside the timer.

| Question | Structure | ns/update |
|---|---|---:|
| One exact threshold | `ThresholdCount` | 1.42 |
| Two explicit bins | `Histogram32::explicit` | 3.25 |
| Approximate percentiles | Scale 5 | 11.92 |
| Approximate percentiles | Scale 6 | 17.53 |
| Percentiles and one exact objective | Scale 6 + 500 ms | 18.29 |
| Wider counts | Scale 6, u64 | 25.97 |
| Streaming relative quantiles | UDD, 1,024 buckets | 46.04 |

A `ThresholdCount` costs 16 bytes. Across 8,192 groups that's 128 KiB, compared with 38.1 MiB for scale 6 with one extra boundary. Retaining a full grid for every possible label combination and pane can easily dominate storage. Pick the dimensions and time resolution before multiplying this by retention.

## Why we trust the intervals

Every positive bin has integer endpoints `a ≤ b`. Its harmonic representative `2ab/(a+b)` equalizes the two endpoint relative errors at `(b−a)/(b+a)` in real arithmetic. With scale `s` the ratio `b/a` is at most `2^(1/2^s)`. Rounding edges down and using an open lower boundary can only tighten the interval of allowed integers. Adding cuts refines it further. Zero is separate. Integer rank selection avoids floating-point rank drift above 2^53 observations.

The [integer checker](../../benches/verify_histogram.py) verifies the 256 fixed-point constants and the ratio inequality for 29,580 positive intervals across scales 0 through 8 over the full u64 domain. The [Rust tests](../../tests/histograms.rs) exercise each generated edge and its neighbors, powers of two, clipped endpoints, counters, overflow and retraction. The [design notes](../../ARCHITECTURE.md#22-integer-value-histograms) describe the lookup.

## Reproduce

```sh
cargo test --test histograms
python3 benches/verify_histogram.py
cargo bench --bench histograms
```

The [benchmark](../../benches/histograms.rs) uses the v0.9.0 library, Rust 1.101.0 with the standard LLVM backend, the repository bench profile, and one pinned logical CPU on a shared Ryzen 9 9900X. Timings are the median of three runs, each reporting the lower median across 96 trials or 14 interleaved-group trials. The per-run results are [run 1](histograms-1.txt), [run 2](histograms-2.txt) and [run 3](histograms-3.txt).

Inputs are integer microseconds from a lognormal mixture. The medians of the components are 8,000 and 400,000 µs, their probabilities are 97% and 3%, and the log standard deviation is 0.95. The generator clamps to 1 through 2^24. The API rejects values outside the configured domain. Method order rotates. Each read timing averages 128 repeated queries. A merge folds eight independently built summaries into an initially empty destination. No ingestion protocol, label lookup, disk, or network cost is included.
