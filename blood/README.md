# `mouklib` in Blood

A port of the [`mouklib`](../README.md) data structures to
[Blood](https://github.com/anomalyco/blood), pinned to compiler `v0.0.19`.

**There is no Blood code yet.** [PLAN.md](PLAN.md) says how each module will be ported and why.

A module is *ported* when the compiler accepts it, *tested* when it agrees with the Rust version and
a naive model, and *measured* when it was benchmarked against both the Rust version and the closest
Blood equivalent.

## Status

| Module | Plan | Ported | Tested | Measured |
|---|---|---|---|---|
| `hash` | Direct, partly | no | no | no |
| `prefetch` | Split | no | no | no |
| `amac` | Blocked | no | no | no |
| `elias_fano` | Direct | no | no | no |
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
| `image` | Redesign | no | no | no |
| `prolly` | Redesign | no | no | no |
| `prolly/store` | Redesign, last | no | no | no |
