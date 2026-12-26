# mouklib

Rust data structures for indexing, streaming analytics, storage and simulation. The default build has no runtime dependencies. CPU-specific kernels select an implementation at runtime.

[What to use](GUIDE.md) · [Benchmarks by workload](BENCHMARKS.md) · [API documentation](https://docs.rs/mouklib/) · [Architecture](ARCHITECTURE.md) · [Changelog](CHANGELOG.md)

## Install

```toml
[dependencies]
mouklib = "0.9"
```

Requires stable Rust 1.89 or later, edition 2024. The optional `blake3` feature uses the official BLAKE3 crate in `prolly`.

## Start with a task

| Task | Start here |
|---|---|
| Look up names, resolve IDs and intersect postings | [`search`](src/search/mod.rs) · [Catalog example](examples/catalog_search.rs) |
| Measure latency or count events over time | [`analytics`](src/analytics.rs) · [Window query example](examples/request_latency.rs) |
| Save and reopen immutable indexes together | [`image`](src/image.rs) · [Path query example](examples/path_events.rs) |
| Pick a mutable map, ordered index or cache | [Maps and caches](GUIDE.md#maps-and-caches) |
| Choose storage, graph or simulation primitives | [Selection guide](GUIDE.md) |

## Example

Track a percentile and count requests strictly over 500 ms. Durations are integer microseconds. The extra boundary makes the count exact.

```rust
use mouklib::analytics::Histogram32;

let mut latency = Histogram32::geometric_with_bounds(6, 60_000_000, &[500_000]).unwrap();
for us in [7_400, 12_500, 500_000, 510_000] {
    latency.add(us).unwrap();
}
assert_eq!(latency.count_above(500_000), 1..=1);
let p99 = latency.percentile(99).unwrap();
assert!(p99.lower <= 510_000 && 510_000 <= p99.upper);
```

Use `empty_like()` to share the layout between workers and `merge()` to combine their counts before querying. See [how to choose histogram precision](GUIDE.md#latency-and-distributions).

## Development

```sh
cargo test --release
cargo test --release --all-features
cargo clippy --all-targets --all-features -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
```

Use current stable Rust for development dependencies. See [benchmark commands and measurements](BENCHMARKS.md) for reproducible workloads.

## License

[MIT](LICENSE)
