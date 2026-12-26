# Path prefixes and event counts

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Measure name resolution and filtering over repeated names separately.

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- dictionary
```

Measurements carried forward from v0.8.0.

`LoudsDictionary` assigns each distinct byte string a sorted `u32` ID. All paths starting with `img/` fall in one interval, so a single `TimeSeriesU32` query can count requests across the whole directory. No path enumeration is needed.

```rust
use mouklib::dictionary::LoudsDictionary;
use mouklib::wavelet::TimeSeriesU32;

let (paths, ids) = LoudsDictionary::encode(&["img/b", "doc", "img/a", "img/b"]);
assert_eq!(ids, [2, 0, 1, 2]); // Duplicate paths keep their original rows.
let events = TimeSeriesU32::from_sorted(&[10, 11, 12, 12], &ids);
assert_eq!(paths.prefix_range(b"img/"), 1..3);
assert_eq!(events.count(11..=12, paths.prefix_range(b"img/")), 2);
```

Use `get` for an exact ID, `key_into` to recover a name in a reusable buffer and `for_each_prefix` for a sorted scan. Empty keys and arbitrary binary strings work. **IDs belong to a snapshot.** Changing the set of names can renumber them. Run [`cargo run --example path_events`](../../examples/path_events.rs) to store the dictionary, time series and a `FrozenMapU64` from request IDs to rows together in one `Bundle`.

**Space and construction.** On 131,072 sorted 43-byte paths across 512 tenants, the dictionary took 5.94 ms to build and 0.90 MiB on disk. Packed paths with 32-bit offsets used 5.88 MiB. Prefix sharing matters. For 131,072 random 16-byte keys, the dictionary used 2.18 MiB versus 2 MiB for fixed-width keys.

**Median time per query in microseconds.** Each tenant prefix covers 256 distinct paths. The last two rows include finding both timestamp boundaries and counting matching events in a column of 1,048,576 random path IDs, four per timestamp. The packed baseline scans the selected IDs. The mapped dictionary uses `TimeSeriesU32` for those counts.

| Query | Packed sorted paths | Mapped dictionary |
|---|---:|---:|
| Exact miss | 0.721 | 0.485 |
| Exact hit | 0.823 | 0.660 |
| Prefix count | 0.495 | 0.290 |
| Prefix count over 64 events | 0.683 | 0.762 |
| Prefix count over 65,536 events | 18.415 | 1.975 |

For exact hits, `ArtMap` was faster at 0.297 µs. We also tried a `FrozenMapU64` from byte hashes to IDs, verifying each candidate against the full key. It cut misses to 0.064 µs but raised hit time to 1.018 µs and added 2.05 MiB. This extra index stays in the benchmark.

Reproduce with `cd benches/storage && cargo run --release -- dictionary`. The benchmark checks answers against the known keys and plain scans, warms the mapped file, then rotates method order over nine timed rounds. Each round uses 8,192 exact or prefix queries per workload and 256 queries per window size. Figures are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.
