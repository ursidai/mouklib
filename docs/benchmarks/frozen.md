# Sparse integer IDs and minimal perfect hashing

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Compare routing known members with lookups that also rule out absent keys.

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- frozen mphf
```

Measurements carried forward from v0.8.0.

Build a map of IDs to offsets once and open it directly from an `Image` or `Bundle`. Each entry takes 16 bytes for the key and value, plus about three bits for routing. `FrozenSetU64` omits the value. The underlying [PtrHash](https://doi.org/10.4230/LIPIcs.SEA.2025.21)-based `MphfU64` assigns one slot per member. A missing key can also name a slot, so both dictionaries check the complete key.

```rust
use mouklib::frozen::FrozenMapU64;

let offsets = FrozenMapU64::try_from_pairs([(42, 0), (9, 18)]).unwrap();
let mut values = [None; 3];
offsets.get_batch_into(&[9, 7, 42], &mut values);
assert_eq!(values, [Some(18), None, Some(0)]);
```

**Exact lookup, ns per query.** 4.5 million distinct synthetic `u64` keys, with `u64` values for the maps. Each column gives the hit rate. All methods fill the same output format for their task, and every answer is checked. PtrHash and PHastR use an array of full key/value pairs in slot order. F14 batches copy the values from the returned references.

| Method | 0% | 50% | 95% | 100% |
|---|---:|---:|---:|---:|
| FrozenMapU64 | 32.88 | 33.56 | 32.83 | 32.82 |
| FrozenMapU64 mapped | 33.18 | 33.95 | 32.77 | 32.84 |
| FrozenMapU64 mapped batch | 15.47 | 15.67 | 14.96 | 15.36 |
| BinaryFuse8 + mapped | 13.92 | 44.04 | 52.82 | 57.57 |
| hashbrown | 15.72 | 24.74 | 29.92 | 29.88 |
| F14ValueMap | 16.96 | 31.43 | 37.17 | 39.67 |
| F14ValueMap batch | 10.28 | 22.55 | 20.62 | 20.81 |
| PtrHash + pairs | 22.13 | 22.62 | 21.55 | 21.97 |
| PtrHash stream + pairs | 26.84 | 26.85 | 26.34 | 26.58 |
| PHastR + pairs | 33.93 | 33.67 | 31.67 | 33.55 |
| FrozenSetU64 | 23.93 | 25.72 | 25.13 | 25.70 |
| FrozenSetU64 batch | 13.84 | 14.15 | 13.98 | 13.75 |
| hashbrown set | 12.81 | 22.10 | 26.42 | 25.90 |

The map image occupied 73,680,128 bytes on disk and opened in 22 µs after writing. Opening reads the header. The lookup timings are for warmed mappings. At 50% hits, batching more than doubled throughput. PtrHash led scalar map lookups at that hit rate, and batched F14 won when every query missed. Construction took 787 ms for `FrozenMapU64`, 562 ms for PtrHash with pairs, 269 ms for PHastR with pairs and 103 ms for hashbrown.

**Slot assignment alone.** `MphfU64` used 1,680,000 bytes for 4.5 million keys (2.99 bits/key). The first three runs took 2.28–2.31 ns per known key. Under heavier load on the same shared machine, nine more runs ranged from 2.33 to 8.47 ns. This skips reading and verifying the key or fetching a value. Use the map timings above to estimate the cost of an exact lookup.

Reproduce with `cd benches/storage && cargo run --release -- frozen mphf`. Medians of three runs on one pinned logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1. The map benchmark rotates method order and takes the median of nine batches of 200,000 independent queries after a warmup batch. The numbers measure throughput. Dependent lookups and cold page faults can take longer.
