# Random streams, grids and ordered map iteration

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

The cold and warm cases distinguish a small working set from lookups scattered across many maps.

Run from the repository root.

```sh
cargo bench --bench sota -- philox_draws grid_map_points ordered_hash_map
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

Nanoseconds per item, median. "Cold" tables are larger than L3 (140–260 MiB) and every round asks for other keys; "in turn" means that each lookup waits for the one before it. The table includes the cases that each type loses.

| Benchmark | `mouklib` | Baselines | Result |
|---|---:|---:|---|
| **Philox4x64-10**, one word per counter | **`first_words_into`: 2.11** (batches of 4: 5.10) | `block` in a loop: 5.20 | **2.5× faster**; no gain in batches under 8 |
| **Philox4x64-10**, whole blocks | **`blocks_into`: 2.35** | `block` in a loop: 5.97 | **2.5× faster** |
| **4,096 maps of 21×21 points**, cold lookups in turn | **`GridMap`: 117** · known 16 ahead (`prefetch`): **17.2** | `F14ValueMap` 130 · `BTreeMap` 236 | **2.0× faster than `BTreeMap`**, 13.7× when prefetched |
| Same, 3×3 neighbours at a time | **`GridMap`: 30.3** | `F14ValueMap` 34.6 · `BTreeMap` 97.9 | **3.2× faster than `BTreeMap`** |
| Same, every entry in key order | **`GridMap`: 4.65** | `BTreeMap` 15.3 | **3.3× faster** |
| Same, square of keys moving on (insert + remove) | `GridMap`: 50.0 | `F14ValueMap` **36.6** · `BTreeMap` 61.3 | 1.2× faster than `BTreeMap`, slower than hashing |
| **4 such maps, all in L2**: in turn / 3×3 / iterate | `GridMap`: **9.01** / 4.02 / 1.32 | `F14ValueMap` 10.5 / **3.83** / – · `BTreeMap` 35.8 / 23.1 / **0.75** | iteration in cache is slower than `BTreeMap` |
| **1,400×1,400 points**, cold: in turn / batch | **`GridMap`: 103 / 5.91** | `F14ValueMap` 118 / 16.5 · `BTreeMap` 292 / – | **2.8× faster than `BTreeMap`** |
| 1M points alone in their tiles: lookup in turn | `GridMap`: 398 | `F14ValueMap` **106** · `BTreeMap` 234 | **1.7× slower than `BTreeMap`**: not for scattered keys |
| **1M entries of 256 B**, cold lookups in turn | `F14OrderedMap`: 145 | `F14ValueMap` **126** · `BTreeMap` 270 | 1.9× faster than `BTreeMap` |
| Same, announced 16 at a time (`warm`) | **`F14OrderedMap`: 27.4** | `F14ValueMap::get_batch_into` 45.5 | **5.3× faster than in turn** |
| Same, every entry in key order | `F14OrderedMap`: 37.1 · after `sort()`: **1.40** | `BTreeMap` 17.5 | 2.1× slower than `BTreeMap` unless sorted |
| Same, remove + insert | `F14OrderedMap`: 124 | `F14ValueMap` **88.0** · `BTreeMap` 471 | 3.8× faster than `BTreeMap` |

`GridMap` counts bits on every lookup. These figures are for default target flags; with `-C target-cpu=x86-64-v2` or later, which has `popcnt`, lookups in L2 take 6.75 (in turn) and 2.77 (3×3).
