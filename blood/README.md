# `mouklib` in Blood

A port of the [`mouklib`](../README.md) data structures to
[Blood](https://github.com/anomalyco/blood), pinned to compiler `v0.0.19`.

[PLAN.md](PLAN.md) says how each module will be ported and why.

```blood
let e = mouklib.EliasFano.from_sorted([5, 10, 42, 100, 1_000])?
assert e.next_geq(43) == .Some(mouklib.Found { index: 3, value: 100 })
std.sys.Fs.write("list.ef", e.image().to_vec())?          // the Rust crate can map this file

let map = std.sys.Fs.mmap_ro_os(std.path.OsPath.from_str("list.ef"))?
let v = mouklib.EliasFano.View.open(map.view_of())?       // queried in place
```

- Tests: `blood test .` and `blood test . --release`
- Test vectors from Rust: `BLESS=1 cargo test --test blood_vectors`, in the crate's root
- Benchmarks: `bench/run.sh`

Run one `blood` command at a time in this folder. After an edit, two at once share a store and refuse
each other's work (`superseded K2 test selection`). To run some in parallel, use a copy.

A module is *ported* when the compiler accepts it, *tested* when it agrees with the Rust version and
a naive model, and *measured* when it was benchmarked against both the Rust version and the closest
Blood equivalent.

## Status

| Module | Plan | Ported | Tested | Measured |
|---|---|---|---|---|
| `hash` | Direct, partly | yes, without `FastHasher` | yes | yes |
| `prefetch` | Split | no | no | no |
| `amac` | Blocked | no | no | no |
| `elias_fano` | Direct | yes | yes | yes |
| `bit_trie` | Direct | no | no | no |
| `stree` | Redesign, small | no | no | no |
| `pgm` | Redesign, small | no | no | no |
| `art` | Redesign | no | no | no |
| `strata` | Redesign, hard | no | no | no |
| `cow_btree` | Redesign | no | no | no |
| `f14` | Redesign, small | no | no | no |
| `elastic` | Redesign, small | no | no | no |
| `cache` | Direct, after `f14` | no | no | no |
| `concurrent` | Redesign | no | no | no |
| `uddsketch` | Direct | yes | yes | yes |
| `tdigest` | Direct | no | no | no |
| `ultraloglog` | Direct | no | no | no |
| `exp_histogram` | Redesign | yes | yes | yes |
| `kll` | Direct | no | no | no |
| `count_min` | Direct | no | no | no |
| `heavy_hitters` | Direct, after `f14` | no | no | no |
| `alias_table` | Direct | yes | yes | yes |
| `filter` | Direct | no | no | no |
| `range_filter` | Direct, after `elias_fano` and `f14` | no | no | no |
| `reconcile` | Direct | yes | yes | yes |
| `cdc` | Direct | no | no | no |
| `merge` | Direct, with a risk | no | no | no |
| `ops` | Redesign | no | no | no |
| `dynamic_graph` | Direct | no | no | no |
| `ufo_tree` | Direct | no | no | no |
| `graph` | Direct | no | no | no |
| `timing_wheel` | Direct | yes | yes | yes |
| `micro_batcher` | Direct, after `f14` | no | no | no |
| `spatial` | Redesign, small | no | no | no |
| `rtree` | Redesign | no | no | no |
| `voxel` | Redesign, small | no | no | no |
| `noise` | Redesign | no | no | no |
| `image` | Redesign | in part: header, checksum, `elias_fano`, `alias_table` | that part | no |
| `prolly` | Redesign | no | no | no |
| `prolly/store` | Redesign, last | no | no | no |

## Differences from the Rust crate

The port found four bugs in the Rust crate at `a0b74db`. It does not reproduce them:

- **`reconcile`: a peer can make the decoder loop forever**, with growing memory, by sending two made-up
  coded symbols. Here `receive` fails with `BadCodedSymbols`: every element empties one cell for good,
  so there can't be more elements than cells.
- **`exp_histogram`: the bounds can be wrong when weights are above 1.** Buckets get out of order, and
  the query stops too early. With random weights below 1000 and an error bound of 2%, 6% of the
  queries had bounds that excluded the true sum, and estimates were off by up to 10.6%. Here a weight
  acts like that many events, which keeps the order. For counts, both give the same results.
- **`alias_table`: weights whose sum overflows are sampled uniformly**, even those that are zero. Here
  `from_weights` fails with `BadTotal`, also when the sum is too small.
- **`alias_table`: a slot may lack its own number**, so that once in 2^32 draws of it, outcome 0 comes
  out, even if its weight is zero.

## Measurements

Nanoseconds per operation, best of 8 interleaved runs with 15 rounds each, on a shared virtual machine
with an Intel Xeon at 2.3 GHz (Rocket Lake). Rust 1.97, with overflow checks off as the crate ships.
Blood keeps its checks. **Bold** marks the faster one if they differ by more than 10%.

| Work | Blood | Rust | Closest in Blood |
|---|---:|---:|---:|
| Elias-Fano, build, per value (1M values) | 2.56 | 2.40 | |
| Elias-Fano, `get`, random | 31.0 | **26.0** | |
| Elias-Fano, `next_geq`, random | 43.2 | **33.8** | `partition_point` on the plain list: 159 |
| Elias-Fano, iterate | 4.61 | **3.92** | |
| `hash_u64_seeded` | 0.64 | 0.62 | |
| `hash_bytes_seeded`, 8 bytes | 2.18 | **1.88** | `std.hash.wyhash`: 2.83 |
| `hash_bytes_seeded`, 64 bytes | 3.20 | 3.25 | 5.44 |
| `hash_bytes_seeded`, 256 bytes | 9.54 | 10.1 | 23.0 |
| `hash_bytes_seeded`, 4 KiB | 112 | 115 | 627 |
| Timing wheel, push and take | 13.9 | **11.0** | `std.BinaryHeap`: 75.0 |
| Exponential histogram, add 1 | 22.4 | **15.3** | |
| Exponential histogram, add a weight below 1000 | 375 | 180, with wrong results | |
| Exponential histogram, query | **3.08** | 55.5 | |
| UDDSketch, add | 28.6 | **17.3** | |
| Alias table, build, per weight | **4.87** | 6.44 | |
| Alias table, sample from 4096 | **0.85** | 3.24 | search in cumulative weights: 43.2 |
| Reconcile, one coded symbol of a set of 10,000 | **18,100** | 24,800 | |
| Reconcile, two sets of 10,000 with 200 differences | **11.4 ms** | 15.7 ms | |

- `get` and `next_geq` lose 19% and 28% to Rust, which has `pdep` for `select`.
- `std`'s `partition_point` takes 159 here and 46 in Rust, because LLVM compiles its choice to a branch
  that can't be predicted. `branchless.blood` avoids that, and nearly halved the time of UDDSketch.
- The histogram's query and reconciling are faster because of a different method, not the language: a
  query looks at one bucket instead of all tiers, and the encoder's heap replaces its top instead of
  removing and adding an element. Both would help Rust as well. Why the alias
  table samples faster has not been looked into.
- Rust's faster AES path for hash maps (`FastHasher`, above 128 bytes) is not part of this table.
