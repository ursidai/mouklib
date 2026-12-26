# Rank and select on row masks

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Choose a layout based on both density and clustering.

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- hybrid
```

Measurements carried forward from v0.8.0.

`HybridBitVec` stores 256 bits at a time as plain bytes, minority positions or run boundaries. It opens directly from a mapped `Image` or `Bundle`. For a live-row mask, `rank1(end)` counts live rows before `end`, and `select1(k)` finds the original row number of the zero-based live row `k`. The same operations work on deleted rows with `rank0` and `select0`.

```rust
use mouklib::hybrid::HybridBitVec;

let live = HybridBitVec::from_words(&[0b10110], 5); // rows 1, 2 and 4
assert_eq!(live.rank1(4), 2);
assert_eq!(live.select1(2), Some(4));
assert_eq!(live.select0(1), Some(3));
assert_eq!(live.get(5), None);
```

The table gives **KiB / rank1 ns / select1 ns** for 16,777,216 bits. Sizes include the query directories. All methods answered the same queries, checked against an array of positions.

| Input | HybridBitVec | sux Rank9 + Select9 | EliasFano |
|---|---:|---:|---:|
| Random, one bit set in 256 on average | 288 / 19.94 / 52.25 | 3,073 / 18.09 / 6.70 | 84 / 31.19 / 18.71 |
| Alternating runs of 4,096 bits | 224 / 15.23 / 20.71 | 3,200 / 22.27 / 76.09 | 3,840 / 88.37 / 65.91 |
| Mixed pages | 800 / 26.23 / 46.76 | 3,169 / 18.17 / 156.31 | 3,026 / 71.42 / 51.84 |
| Random, half the bits set on average | 2,272 / 45.56 / 93.10 | 3,200 / 18.59 / 85.64 | 3,840 / 87.34 / 66.24 |

Mixed pages cycle through 4,096 bits of zeros, ones, one random set bit per word and random words. The hybrid representation saves the most space on runs. Use Elias–Fano for compact sparse positions and indexed plain words for fast rank on random data. An unindexed array takes 2,048 KiB and is a good choice for access alone.

Run `cd benches/storage && cargo run --release -- hybrid`. Medians of three runs on one pinned logical CPU of a shared Ryzen 9 9900X with Rust 1.100.1. Each run rotates method order and takes the median of nine rounds of 100,000 uniform queries after warmup. Timings varied under contention, particularly `Select9` on mixed pages (70–201 ns).
