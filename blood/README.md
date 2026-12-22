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
| `uddsketch` | Direct | no | no | no |
| `tdigest` | Direct | no | no | no |
| `ultraloglog` | Direct | no | no | no |
| `exp_histogram` | Direct | no | no | no |
| `kll` | Direct | no | no | no |
| `count_min` | Direct | no | no | no |
| `heavy_hitters` | Direct, after `f14` | no | no | no |
| `alias_table` | Direct | no | no | no |
| `filter` | Direct | no | no | no |
| `range_filter` | Direct, after `elias_fano` and `f14` | no | no | no |
| `reconcile` | Direct | no | no | no |
| `cdc` | Direct | no | no | no |
| `merge` | Direct, with a risk | no | no | no |
| `ops` | Redesign | no | no | no |
| `dynamic_graph` | Direct | no | no | no |
| `ufo_tree` | Direct | no | no | no |
| `graph` | Direct | no | no | no |
| `timing_wheel` | Direct | no | no | no |
| `micro_batcher` | Direct, after `f14` | no | no | no |
| `spatial` | Redesign, small | no | no | no |
| `rtree` | Redesign | no | no | no |
| `voxel` | Redesign, small | no | no | no |
| `noise` | Redesign | no | no | no |
| `image` | Redesign | in part: header, checksum, `elias_fano` | that part | no |
| `prolly` | Redesign | no | no | no |
| `prolly/store` | Redesign, last | no | no | no |

## Measurements

Nanoseconds per operation, best of 7 interleaved runs with 15 rounds each, on a shared virtual
machine with an Intel Xeon at 2.8 GHz (AVX-512, no VAES). Between runs of the same program, most
rows repeat within a few percent, but the hash rows varied by up to 20%. Rust 1.97, with overflow
checks off as the crate ships. Blood keeps its checks.

| Work | Blood | Rust | Closest in Blood |
|---|---:|---:|---:|
| Elias-Fano, build, per value (1M values) | 3.21 | 3.66 | |
| Elias-Fano, `get`, random | 36.7 | 33.9 | |
| Elias-Fano, `next_geq`, random | 48.5 | 42.3 | `partition_point` on the plain list: 389 |
| Elias-Fano, iterate | 5.35 | 4.92 | |
| `hash_u64_seeded` | 0.75 | 0.76 | |
| `hash_bytes_seeded`, 8 bytes | 2.21 | 2.53 | `std.hash.wyhash`: 4.60 |
| `hash_bytes_seeded`, 64 bytes | 4.29 | 4.71 | 8.56 |
| `hash_bytes_seeded`, 256 bytes | 18.0 | 15.1 | 31.9 |
| `hash_bytes_seeded`, 4 KiB | 164 | 171 | 754 |

- `get` and `next_geq` lose 8% and 15% to Rust, which has `pdep` for `select`.
- `partition_point` took 389 in the AVX2 build, 197 in an AVX-512 build and 72 in Rust, on the same
  list. So most of its distance to `next_geq` is that function's own slowness: against Rust's binary
  search, `next_geq` is about 1.5 times faster.
- The AVX-512 build (`BLOOD_CPU=x86-64-v4`) changes nothing else here.
- Rust's faster AES path for hash maps (`FastHasher`, above 128 bytes) is not part of this table.
