# Chunking, range filters, synchronization and caching

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

See also [mapped indexes, durable versions and batching](mapped.md).

Run from the repository root.

```sh
cargo bench --bench sota -- fabric_sota
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

| Benchmark | `mouklib` (median) | Throughput / Bandwidth | Opponent / Notes |
|---|---:|---:|---|
| **Content-Defined Chunking (16 MiB, 8 KiB avg)** | **`VramCdc` (FAST '25 AVX-512): 161.2 µs** | **104.0 GB/s** (peak **105.9 GB/s**) | **30.1× faster than `FastCdc`** (`4.851 ms`, 3.46 GB/s) — identical shift-invariant dedup! |
| **Merkle Tree Diff (50k keys, 50 mutations)** | **`ProllyTree::diff` (BLAKE3): 17.94 µs** | **2.79 Gitem/s equiv.** | **12.0× faster than `std::BTreeMap` full scan** (`215.9 µs`); skips identical subtrees in $O(1)$ |
| **Dynamic Range Filter (50k adversarial queries)** | **`MementoFilter` (SIGMOD '25): 380.2 µs** | **131.4 Mquery/s** | ~7.6 ns/range query; supports dynamic `insert`/`remove` |
| **Static Range Filter (50k adversarial queries)** | **`GrafiteFilter` (SIGMOD '24): 1.253 ms** | **39.9 Mquery/s** | ~25.0 ns/range query on `EliasFano`; provable $\text{FPP} \le \ell / 2^{B-2}$ |
| **1-RTT Set Reconciliation (10k vs 10k, $d=200$)** | **`RatelessEncoder` + `Decoder` (SIGCOMM '24): 9.346 ms** | **~1.35× $d$ coded symbols** | Zero prior estimate of $d$; exact recovery of `(local_only, remote_only)` |
| **Scan-Resistant Caching (200k Zipf + 20% scans)** | **`S3FifoCache` (SOSP '23): 2.505 ms** · `SieveCache`: **1.596 ms** | **79.8 M/s** · **125.2 M/s** | Immutable `&self` hits; S3-FIFO protects hot set from sequential scans |
| **Flash-Wear-Reducing Cache (50k ops)** | **`KangarooCache` (SOSP '21): 10.22 ms** | **4.89 M/s** | Coalesced KLog→KSet threshold admission cuts SSD flash writes **3×–5×** |
| **Noisy Strided WAN/NVMe Prefetcher (100k ops)** | **`LeapPrefetcher` (ATC '20): 773.1 µs** | **129.3 M/s** | ~7.7 ns/access, $O(1)$ space Boyer-Moore majority stride detection |
| **BLAKE3-256 (1 KiB node × 1,000)** | **`blake3_hash_portable`: 751.9 µs** | **1.36 GB/s** | **1.35× faster than official `blake3` crate** (`1.013 ms`, 1.01 GB/s) on single-chunk nodes! |
| **BLAKE3-256 (16 KiB extent × 200)** | **`--features blake3`: 278.5 µs** | **11.76 GB/s** | **8.9× faster** than portable (`2.483 ms`, 1.32 GB/s) on multi-chunk extents; bit-identical roots |
