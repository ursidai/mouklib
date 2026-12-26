# Mapped indexes, compressed sets, durable versions and batching

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

For real posting lists the [postings package](https://github.com/ursidai/mouklib/blob/v0.9.0/benches/postings/Cargo.toml) requires a separate dataset and a C++ toolchain.

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- bitmap postings index store merge batch
```

Measurements carried forward from v0.8.0.

These measurements used a four-core cloud VM (Intel Xeon with AVX-512 VBMI2, 2.1 GHz), Rust 1.100. It is a shared host, and single results vary by 10% to 30%. Reproduce with `cd benches/storage && cargo run --release` (needs a C compiler for CRoaring).

**Intersecting two random `u32` sets below 2^24.** *Count* only counts matches, *list* writes them to a `Vec`. "2.4×" means that `StrataBitmap` is 2.4 times as fast.

| Sizes | Count: `StrataBitmap` | vs `roaring` | vs CRoaring | List: `StrataBitmap` | vs `roaring` | vs CRoaring | Bits per value: `StrataBitmap` / `EliasFano` / Roaring |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1k × 1k | 0.49 µs | 5.9× | 6.5× | 0.50 µs | 11× | 18× | 18.0 / 16.9 / 31.8 |
| 4k × 4k | 2.55 µs | 2.5× | 2.4× | 2.60 µs | 3.2× | 4.9× | 16.6 / 14.8 / 20.0 |
| 8k × 8k | 13.6 µs | **0.62×** | **0.53×** | 14.1 µs | **0.76×** | 1.1× | 16.4 / 13.5 / 18.0 |
| 16k × 16k | 15.3 µs | **0.85×** | **0.60×** | 16.2 µs | 1.1× | 1.3× | 14.3 / 12.5 / 17.0 |
| 32k × 32k | 23.3 µs | 1.1× | **0.60×** | 26.9 µs | 1.5× | 1.6× | 12.3 / 11.5 / 16.5 |
| 65k × 65k | 39.0 µs | 1.4× | **0.93×** | 50.4 µs | 1.5× | 1.7× | 11.1 / 10.5 / 16.3 |
| 130k × 130k | 60.5 µs | 1.9× | 1.4× | 80.3 µs | 1.9× | 2.1× | 9.8 / 9.5 / 16.1 |
| 260k × 260k | 99.6 µs | 2.4× | 1.7× | 135 µs | 2.1× | 2.5× | 9.1 / 8.5 / 16.1 |
| 1M × 1M | 316 µs | 2.9× | 2.1× | 815 µs | 1.5× | 1.6× | 6.6 / 6.5 / 16.0 |
| 3.7M × 3.7M | 138 µs | 1.9× | **0.88×** | 590 µs | 10× | 1.4× | 4.5 / 4.7 / 4.5 |
| 1k × 130k | 17.9 µs | **0.77×** | **0.75×** | 18.5 µs | **0.89×** | **0.93×** | |
| 1k × 1M | 16.4 µs | 1.3× | 2.8× | 17.0 µs | 1.4× | 1.6× | |
| 20k × 1M | 209 µs | 1.7× | **0.94×** | 212 µs | 1.8× | 1.1× | |
| 130k × 1M | 273 µs | 1.7× | **0.94×** | 329 µs | 1.7× | 1.0× | |
| 130k × 130k, clustered | 50.1 µs | 3.4× | 2.3× | 82.5 µs | 2.3× | 1.6× | 5.2 / 9.5 / 8.8 |
| 1M × 1M, clustered | 276 µs | 6.3× | 4.8× | 486 µs | 6.0× | 3.3× | 3.5 / 6.5 / 8.4 |

CRoaring is the better choice when you mostly *count* matches between sets of 30 to 250 values per 65,536.

**Real queries on real posting lists.** The 8.8M [MS MARCO](https://huggingface.co/datasets/BeIR/msmarco) passages, 2,500 of its Bing queries (2 to 16 terms, stop words kept), and the 281M postings of the 11,468 lists they are sampled from. Each query lists the passages that contain all of its terms. The competitors are the closest published designs, in their authors' code. *Clustered* renumbers the passages by recursive graph bisection, so that similar ones are neighbours.

| | Bits per posting: natural / clustered | Mean query: natural | Mean query: clustered |
|---|---:|---:|---:|
| **`StrataBitmap`** | 8.05 / 7.19 | **57.8 µs** | 38.7 µs |
| **`StrataBitmap`, `Layout::Sliced`** | 9.46 / 7.53 | 67.7 µs | **32.8 µs** |
| [Sliced](https://github.com/jermp/s_indexes) (Pibiri, 2019), with `StrataBitmap`'s query plan | 10.32 / 8.02 | 73.2 µs | 39.4 µs |
| Sliced, with its author's plan | 10.32 / 8.02 | 361 µs | 154 µs |
| CRoaring | 11.95 / 10.93 | 89.6 µs | 59.8 µs |
| `roaring` | 11.95 / 10.93 | 97.0 µs | 67.4 µs |
| [Partitioned Elias-Fano](https://github.com/ot/partitioned_elias_fano) (Ottaviano & Venturini, 2014) | **6.99 / 5.75** | 170 µs | 96.7 µs |
| [Tries](https://github.com/jpcastillog/compressed-binary-tries) (Arroyuelo & Castillo, 2022), 64-bit leaves | 25.45 / 17.76 | 449 µs | 165 µs |
| Tries, plain | 10.64 / 8.64 | 588 µs | 238 µs |

- **Choose the layout by the order of the ids.** `Layout::Sliced` stores values the way Sliced does, with a smaller directory. Use it if ids are clustered, and the default otherwise.
- **Without AVX-512,** measured by turning it off for `StrataBitmap`, Sliced and CRoaring on the same machine:

  | Without AVX-512 | Mean query: natural | Mean query: clustered |
  |---|---:|---:|
  | **`StrataBitmap`** | **76.4 µs** | 47.4 µs |
  | **`StrataBitmap`, `Layout::Sliced`** | 81.8 µs | **32.3 µs** |
  | Sliced, with `StrataBitmap`'s query plan | **76.4 µs** | 39.0 µs |
  | CRoaring | 104 µs | 60.1 µs |

  This stands in for a CPU that has only AVX2; no such CPU, AMD or ARM, was measured.
- Times vary by 5% to 10% from run to run.
- "Query plan" means intersecting the two shortest lists, then testing the matches against the rest. For CRoaring it makes little difference.

Reproduce with `benches/postings` (see its `Cargo.toml`): it fetches 1.7 GB and builds the index in about 12 minutes.

**A search daemon's query:** 4,000 posting lists with 6.7M document ids in one mapped file. Each query opens two lists where they lie and lists their common ids.

| Format | File | Median query | Mean query |
|---|---:|---:|---:|
| **`StrataBitmap` images** | **11.6 MB** | **16.7 µs** | 38.5 µs |
| CRoaring views | 15.0 MB | 18.8 µs | 33.2 µs |
| `roaring`, deserialized per query | 15.0 MB | 41.0 µs | 67.1 µs |

**Mapped indexes over 20M sorted `u64`,** each opened in a fresh process with the file in the page cache. *Query* is latency: each query waits for the one before it.

| Index | Operation | File | Open | Private memory | Query |
|---|---|---:|---:|---:|---:|
| **`EliasFano`, mapped** | `get` | 31.7 MB | 0.12 ms | 0 MB | 219 ns |
| `EliasFano`, read into memory | `get` | 31.7 MB | 21.6 ms | 30.3 MB | 304 ns |
| `sux` + ε-serde, mapped | `get` | 32.0 MB | 0.07 ms | 0 MB | **166 ns** |
| **`EliasFano`, mapped** | `next_geq` | 31.7 MB | 0.10 ms | 0 MB | **280 ns** |
| `sux` + ε-serde, mapped | `succ` | 32.0 MB | 0.07 ms | 0 MB | 301 ns |
| **`PgmIndex` and the sorted array, mapped** | `lower_bound` | 160 MB | 0.12 ms | 0 MB | **307 ns** |
| `STreeU64`, mapped | `lower_bound` | 183 MB | 0.10 ms | 0 MB | 493 ns |
| `STreeU64`, rebuilt at startup | `lower_bound` | 160 MB | 284 ms | 174.7 MB | 551 ns |
| Binary search in the mapped array | `lower_bound` | 160 MB | 0.03 ms | 0 MB | 1,153 ns |
| **`BinaryFuse8`, mapped** | `contains` | 22.5 MB | 0.11 ms | 0 MB | 81 ns |
| `xorf::BinaryFuse8Ref` on a mapped file | `contains` | 22.5 MB | 0.03 ms | 0 MB | 80 ns |
| **`GrafiteFilter`, mapped** | `may_contain` | 25.8 MB | 0.12 ms | 0 MB | 224 ns |

These keys are evenly spread, which suits `PgmIndex`: its 20M keys need 0.2 MB of index.

**Durable versions:** 1M entries of 8-byte keys and values, then 100 commits of 100 random updates, each synced to disk. `prolly-map` 0.7 on `redb` writes each version in one transaction. `redb` alone keeps only the newest version and is here as the reference for the cost of a durable commit.

| Store | Initial size | Commit | Written per commit | File growth, 100 versions | Reopen + first `get` | `get` | Diff of first and last version |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`ProllyStore`** | **20.0 MB** | **4.9 ms** | **289 KB** | **28.9 MB** | **0.14 ms** | **0.87 µs** | **51 ms** |
| `prolly-map` on `redb` | 28.9 MB | 17.3 ms | 2,010 KB | 109.9 MB | 1.09 ms | 1.20 µs | 271 ms |
| `prolly-map` on its `FileNodeStore` | 68.4 MB | 61.8 ms | 712 KB | 146.5 MB | 0.25 ms | 1.15 µs | 303 ms |
| `redb`, newest version only | 16.3 MB | 2.6 ms | 623 KB | 0.7 MB | 0.24 ms | 0.59 µs | — |

**Three-way merges:** two branches of a tree of 1M entries, in memory, without conflicts. "Keys" means that half of the changes add or remove a key. `prolly-map`'s `merge` varies widely with where the changes fall; the last column applies the diff of one branch to the other as a batch, which is often faster but does not detect conflicts.

| Changes | Ours | Theirs | `ProllyTree::three_way_merge` | `prolly-map`, `merge` | `prolly-map`, `diff` + `batch` |
|---|---:|---:|---:|---:|---:|
| Values | 10 | 10 | **0.011 ms** | 1.5 ms | 0.8 ms |
| Values | 1,000 | 1,000 | **3.3 ms** | 2,839 ms | 61.5 ms |
| Values | 100,000 | 10 | **0.19 ms** | 38.8 ms | 1.9 ms |
| Values | 100,000 | 100,000 | **111 ms** | 1,139 ms | 435 ms |
| Keys | 10 | 10 | **0.026 ms** | 0.1 ms | 6.9 ms |
| Keys | 100 | 100 | **0.21 ms** | 1,764 ms | 19.4 ms |
| Keys | 100,000 | 10 | **0.33 ms** | 250 ms | 7.3 ms |

**Micro-batching, quality of the decisions:** flush costs plus the waiting time of all items, relative to the best schedule made with knowledge of all arrivals. A flush costs as much as one item waiting for 1,000 ticks. The best fixed delay is chosen separately for each row, after the fact. "Classical" is the rule of Dooly, Goldman, and Scott, which `MicroBatcher` follows with `learn(false)`.

| Arrivals | `MicroBatcher` | Classical | Delay of 100 | Delay of 500 | Best fixed delay |
|---|---:|---:|---:|---:|---:|
| Random, every 10 ticks | **1.12** | 1.13 | 1.19 | 2.23 | 1.16 (145) |
| Random, every 100 ticks | **1.21** | 1.25 | 1.74 | 1.38 | 1.32 (355) |
| Random, every 1,000 ticks | **1.41** | 1.55 | **1.41** | 1.52 | **1.41** (0) |
| Random, every 10,000 ticks | **1.05** | 1.91 | 1.14 | 1.51 | **1.05** (0) |
| Bursts of 50 | **1.18** | 1.27 | 1.22 | 4.14 | 1.20 (93) |
| Bursts of 5 on average | **1.30** | 1.61 | 1.33 | 2.26 | 1.31 (116) |
| Every 1,001 ticks exactly, the worst case of the classical rule | **1.00** | 2.00 | 1.10 | 1.50 | **1.00** (0) |
| 1,000 keys, from hot to rare | **1.20** | 1.65 | 1.33 | 1.51 | 1.32 (145) |

**Micro-batching, time per item** (median of 3 runs, which differed by up to 1.8×). All but the first column make the same batches by the classical rule. An outdated-entry heap is faster with a million keys, where most time goes into cache misses.

| Keys | Items per batch | `MicroBatcher` | `learn(false)` | Map + `BTreeSet` | Map + lazy `BinaryHeap` | Map + tokio `DelayQueue` |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 16 | 78 ns | **43 ns** | 137 ns | 102 ns | 92 ns |
| 10,000 | 2 | 309 ns | **126 ns** | 266 ns | 172 ns | 260 ns |
| 10,000 | 17 | 238 ns | **100 ns** | 313 ns | 407 ns | 201 ns |
| 1,000,000 | 27 | 781 ns | 647 ns | 1,352 ns | **422 ns** | 907 ns |
