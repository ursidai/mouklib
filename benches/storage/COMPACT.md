# Experimental sets and filters

Run `cargo run --release --example compact` from `benches/storage`. Both prototypes are private to the benchmark. The goal is to decide whether either merits a library implementation.

- [Non-minimal k-perfect hashing, ESA 2026](https://doi.org/10.4230/LIPIcs.ESA.2026.20) motivates `LineSet`. Each 64-byte bin holds eight full keys. A one-byte seed per bucket routes to a bin, and a lookup compares all eight slots. Padding uses a member of the set. This prototype targets 90% occupancy with uniform buckets of mean size six and a greedy builder limited to 256 seeds per bucket. It can fail to place a bucket. The paper also optimizes bucket sizes and placement.
- [ZOR filters, SEA 2026](https://doi.org/10.4230/LIPIcs.SEA.2026.24) motivate `Continued`. Each key touches five consecutive segments, one byte per segment. At a minimum-degree cell keep one equation and send competing keys to a separate `BinaryFuse16`. The benchmark always checks this auxiliary filter after a primary miss. The main table uses deterministic continuation. The auxiliary construction uses the library's usual fuse builder. A sweep of 256 to 4,096 bytes per segment gave the smallest combined table at 2,048 on this dataset, with 19,677 keys in the auxiliary filter.

All members are checked individually. Each method also gets as many distinct nonmembers as members. The exact sets must reject all of them. For the filters we report how many nonmembers pass. Queries use pre-mixed IDs. The mixed workload alternates blocks of 50 hits and 50 misses. Body sizes include the routing tables or auxiliary filter. The benchmark excludes the input array and temporary build memory.

The machine was a shared Ryzen 9 9900X running Rust 1.100.1. Each process measures nine rounds of 100,000 queries after one warmup. The table uses medians across three processes pinned to one logical CPU. Methods run in fixed order, and the machine was heavily loaded. These measurements describe the local prototypes, without reproducing the paper implementations or hardware.

| Method | Keys | Bytes | Build ms | Miss ns | Mixed ns | Hit ns |
|---|---:|---:|---:|---:|---:|---:|
| FrozenSetU64 | 1M | 8,373,334 | 138 | 15.93 | 16.72 | 15.07 |
| LineSet | 1M | 9,055,563 | 57 | 61.57 | 48.95 | 48.66 |
| FrozenSetU64 | 4.5M | 37,680,000 | 1,280 | 34.67 | 36.30 | 33.92 |
| LineSet | 4.5M | 40,750,000 | 459 | 50.07 | 90.90 | 68.47 |
| FrozenSetU64 | 32M | 267,946,667 | 13,147 | 64.13 | 57.24 | 64.51 |
| LineSet | 32M | 289,777,814 | 5,914 | 128.26 | 133.85 | 104.07 |
| BinaryFuse8 | 1M | 1,130,496 | 80 | 2.34 | 3.03 | 2.35 |
| Continued | 1M | 1,050,624 | 1,034 | 8.43 | 7.56 | 8.72 |

`LineSet` built faster at all three sizes and occupied about 8% more space. Its 32M mixed results ranged from 39.91 to 161.09 ns, including a win in one of three trials. The median favors `FrozenSetU64`. An isolated comparison with rotating method order is needed to make a stronger speed claim.

The continued filter saved 7.1% of the space of `BinaryFuse8` but took about 13 times as long to build. It returned 3,902 false positives per million nonmembers versus 3,894 for `BinaryFuse8`. Neither filter missed an inserted key. For this workload, retain both prototypes as experiments.
