# Benchmarks by workload

[README](README.md) · [What to use](GUIDE.md) · [How the structures work](ARCHITECTURE.md)

Pick the operation closest to your query. Each page includes the workload, measurements and commands. The [histogram study](docs/benchmarks/histograms.md) uses the v0.9.0 API. The other pages preserve earlier measurements with their original conditions. Comparisons apply within a workload and machine.

| Question | Measurements |
|---|---|
| How much precision does a latency histogram buy per byte? | [Percentiles, exact thresholds, sharded merges and many groups](docs/benchmarks/histograms.md) |
| How fast are exact percentiles over arbitrary historical ranges? | [Time windows](docs/benchmarks/windows.md) |
| Which sketch or filter fits the error budget? | [Frequency, membership, distinct counts, sampling and quantiles](docs/benchmarks/streaming.md) |
| How do deletion, scanning and parallel reads change map throughput? | [Hash maps and eviction](docs/benchmarks/maps.md) |
| What if I need ordered iteration, clustered points or reproducible random streams? | [Ordered maps, grids and Philox](docs/benchmarks/grids.md) |
| How should I handle ranges, successors or mutable prefix lookups? | [Ordered indexes and prefix maps](docs/benchmarks/ordered.md) |
| Can I map sparse IDs directly to offsets? | [Frozen maps, sets and minimal perfect hashing](docs/benchmarks/frozen.md) · [Experimental sets and filters](https://github.com/ursidai/mouklib/blob/v0.9.0/benches/storage/COMPACT.md) |
| How much do rank and select cost on compressed masks? | [Row masks](docs/benchmarks/masks.md) |
| Can I count events under a path prefix? | [Dictionary and wavelet queries](docs/benchmarks/dictionary.md) |
| How do common and rare term combinations compare? | [Inverted index](docs/benchmarks/inverted.md) |
| How fast can I open mapped indexes, intersect sets, persist versions or batch writes? | [Mapped indexes, postings, stores, merges and batching](docs/benchmarks/mapped.md) |
| What does chunking, reconciliation or range filtering cost? | [Storage and synchronization](docs/benchmarks/storage.md) |
| Which layout fits a mutable or frozen graph? | [Graphs and dynamic trees](docs/benchmarks/graphs.md) |
| How do sorting, hashing and merging scale with key size? | [SIMD kernels, hashes and sorted merges](docs/benchmarks/kernels.md) |
| How fast are spatial queries, voxel operations and timers? | [Spatial queries and simulation](docs/benchmarks/spatial.md) |

## Run a specific workload

From the repository root, use a current stable toolchain and record `rustc -Vv`, CPU, build flags and compiler backend. Run on an idle machine and repeat trials before comparing small differences. Compare query time, construction time, memory and error separately.

```sh
cargo bench --bench histograms
cargo bench --bench sota -- streaming_stats
cargo bench --bench sota -- hashmap_churn
cargo run --release --manifest-path benches/storage/Cargo.toml -- inverted
```

The [Divan suite](benches/sota.rs) accepts name filters. Omit them for the full suite. The [storage comparisons](https://github.com/ursidai/mouklib/blob/v0.9.0/benches/storage/src/main.rs) live in a separate Cargo package with additional dependencies and require a C compiler. The [MS MARCO experiments](docs/benchmarks/mapped.md) also need a large external dataset. Ordinary tests and histogram measurements do not download it.

```sh
cargo bench --bench sota
cargo run --release --manifest-path benches/storage/Cargo.toml
(cd benches/postings && ./fetch.sh DIR && export POSTINGS_DIR=DIR && cargo run --release --bin index && cargo run --release -- natural)
```
