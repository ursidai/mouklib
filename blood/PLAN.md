# Porting `mouklib` to Blood

Plan for a port of this crate to the [Blood](https://github.com/anomalyco/blood) language, written
from the documentation, the Blood sources and the Rust sources. The pilot (`hash`, `elias_fano`)
has since confirmed the approach. Points that only the compiler can settle are listed under
[Probes](#probes).

- **Compiler:** pinned to `v0.0.19` (commit `2d107f1`), a pre-alpha with no compatibility promise.
  Paths below such as `std/simd.blood` refer to that tag.
- **Rust reference:** `mouklib` 0.5.0 plus the unreleased work at commit `a0b74db`.
- **Status of each module:** [README.md](README.md).

## What the language decides for us

| Fact | Where | Consequence |
|---|---|---|
| `@target_feature` and `@intrinsic` are refused outside `std` and the compiler | `compiler/resolve/items_more.blood`, `names.blood` | **No runtime CPU dispatch.** The build chooses the CPU with `BLOOD_CPU`: AVX2 (`x86-64-v3`) by default, AVX-512 with `x86-64-v4` |
| `std.simd` has `u8`x16/32/64, `u16`x16, `u32`x4/8, `i32`x4/8, `f32`x4/8 and `f64`x2/4, but no 64-bit integer lanes and no 16-lane `u32` | `std/simd.blood` | `u64` kernels are scalar, or rely on LLVM to vectorize them |
| No prefetch, `pdep`/`pext`, gather, compress/expand or general permute. `swizzle` works within 16-byte lanes | `std/simd.blood`, `std/bits.blood` | The AVX-512 VBMI, `vpcompress`, `vpexpand` and `vpermps` kernels have no counterpart |
| No AES instructions as a building block | same | `FastHasher` keeps its portable path only |
| Raw pointers need `std.Unsafe`, which a downloaded package can't hold | `docs/guide/ffi.md` | The port is safe Blood: arenas with `u32` indices instead of pointers |
| Bounds and overflow checks stay on in release builds | `docs/guide/perf.md` | Loops are written so that the prover can remove checks. Mixing code is marked `@overflow(wrap)` |
| `Shared<T>` is `linear`: every handle must be released by hand | `std/sync/shared.blood` | Trees made of `Arc` nodes need another design |
| No `u128`. `std.u64.mul_wide` and `mul_hi` give the full product | `std/bits.blood` | `mum` is direct. The `i128` hull of `PgmIndex` needs a small two-word type |
| Memory mapping is public and safe: `std.sys.Fs.mmap_ro_os` gives a `std.ReadMap`, whose `view_of` is a `[u8]` | `std/sys/fs.blood`, `std/mem/mmap_table.blood` | **Mapped images need no FFI** |
| Bytes can't be viewed as `[u64]`, but `std.bytes.load_u64_le` and `std.simd.*.load` read from `[u8]` at any offset | `std/bytes.blood` | Kernels that must run on mapped data take `[u8]` |
| Closures can't be stored. Traits and generics over types work | `docs/guide/language.md` | Hashers, monoids and values are traits, as in Rust |
| Clang gets `-ffp-contract=off` | `compiler/emit/cc.blood` | Bit-exact floating point (`noise`) is possible |

An optional FFI package could reach the missing instructions through C kernels with runtime
dispatch. Users would have to accept `allow_ffi`, and every call would cross a function boundary.
It is out of scope until measurements show a loss that matters.

## Design rules

1. **One package**, in `blood/`, with `caps: []`, no FFI and no dependencies. Others add it with
   `blood pkg add <repository> --path blood`. Benchmarks live in a second package,
   `bench/`.
2. **Same algorithms, same stored bytes.** Where Rust has a stable format (images, Merkle roots,
   coded symbols), the port produces identical bytes. In-memory layouts may differ.
3. **Blood's surface, not Rust's.** Names and signatures follow `docs/guide/naming.md` and
   `docs/blood-style.md`: `fails` instead of panics on bad input, `view` for borrowed results.
4. **Scalar first, SIMD second.** Each SIMD kernel keeps its scalar version as a tested reference.
5. **A static structure is its own image.** Building one produces the bytes of the file, and all
   queries run on a view over `[u8]`, so owned and mapped data share one kernel. In the pilot this
   costs nothing measurable.
6. **No copied code** from Blood's own packages, which serve as opponents only.
7. **Known compiler bug to avoid:** in `f(p, g(mut p))`, `f` can see `p` after `g` changed it (release
   notes of 0.0.19). Bind arguments with `let` first.

## Modules

**Direct**: same algorithm and data layout. **Redesign**: same purpose, different mechanics.
**Blocked**: the language lacks what the module is about. "Opponent" is the closest thing in Blood's
`std` or `pkg`; "none" means that I found no equivalent.

### Foundations

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `hash` | Direct, partly | `mum`, `mix64`, `hash_u64_seeded` and `hash_bytes_seeded` are deterministic and must match bit for bit. AES paths above 128 bytes are dropped | `std.hash.wyhash`, `mix64` |
| `prefetch` | Split | The hints are **blocked**. `LeapPrefetcher` is plain arithmetic and ports directly | none |
| `amac` | Blocked | It exists to interleave prefetches. A two-phase batch (load one word per lane, then resolve) may recover part of it, because independent misses overlap in the CPU. To be measured, not assumed | none |

### Succinct, ordered and learned indexes

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `elias_fano` | Direct | Broadword `select` instead of `pdep`. Byte format checked against Rust | none |
| `bit_trie` | Direct | Four levels of `u64` words | `bitmap.Dense`, `bitmap.Roaring`, `std.BTreeSet` |
| `stree` | Redesign, small | `u32`: a 64-byte node is two `u32x8`, as in today's AVX2 path. `u64`: scalar count, vectorized by LLVM if at all. No prefetched batches | `std.BTreeMap`, binary search |
| `pgm` | Redesign, small | Two-word signed type for the hull. Scalar window scan | binary search |
| `art` | Redesign | Node arenas with `u32` ids. This is close to what `trie.RadixMap` already does, so it goes ahead only if a prototype beats it | `trie.RadixMap` |
| `strata` | Redesign, hard | Rust has AVX2 kernels, but they use shuffles across lanes and `u64` lanes. Scalar decoding first, then intersection with `u8x32`. The format stays the same | `bitmap.Roaring` |
| `cow_btree` | Redesign | Nodes in an arena with reference counts, snapshots as root ids that belong to the arena. Snapshots can't outlive or leave it, unlike in Rust | `std.BTreeMap` with `.clone()` |

### Hash maps and caches

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `f14` | Redesign, small | Headers scanned with `u8x16`. No uninitialized slots in safe code: dense entries (`F14VectorMap`) come first, `F14ValueMap` if a slot layout proves cheap | `std.Map` |
| `elastic` | Redesign, small | Same question about empty slots | `std.Map` |
| `cache` | Direct, after `f14` | Rust updates frequency bits through `&self` with atomics; `Atomic` allows the same here | `cache.Lru`, `cache.Cache` (TinyLFU) |
| `concurrent` | Redesign | Atomics and fences are available, so the seqlock is expressible. Swapping in a grown table under readers is not, in safe code: fixed capacity, or growth through `mut`. The generic map uses `Mutex`, since `std` has no `RwLock` | `Mutex<Map>` shards, `cache.ShardedLru` |

### Sketches, statistics and sampling

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `uddsketch` | Direct | `ln` and `pow` may differ from Rust in the last bit, so bucket choice at boundaries needs a tolerance | none |
| `tdigest` | Direct | Same caution: the scale function uses `asin` and `sin` | none |
| `ultraloglog` | Direct | Registers must match exactly, estimates within a tolerance | `sketch.HyperLogLog` |
| `exp_histogram` | Redesign | Weights are added as single events, stored as runs, since the Rust version gives wrong bounds for them | none |
| `kll` | Direct | Generic over `Ord`, while Blood's takes `f64` only. For `f64`, theirs may simply be better | `sketch.Kll` |
| `count_min` | Direct | Blood's already has conservative update. Ported only if it wins, or if another module needs it | `sketch.CountMin` |
| `heavy_hitters` | Direct, after `f14` | | none |
| `alias_table` | Direct | Slots of two `u32` | none |

### Filters, synchronization and chunking

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `filter` | Direct | The split-block Bloom filter fits `u32x8`. Binary fuse filters are scalar | `sketch.Bloom`, `sketch.Cuckoo` |
| `range_filter` | Direct, after `elias_fano` and `f14` | | none |
| `reconcile` | Direct | Symbols, hashes and the `sqrt`-based index jumps must match exactly, so that a Blood peer can talk to a Rust peer | none |
| `cdc` | Direct | `u8x32`/`u8x64` have `max`, `>=` and `bitmask`. Cut points must match Rust | none |

### Merging and kernels

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `merge` | Direct, with a risk | The speed comes from `cmov`, which can't be requested. The assembly must be checked | `std.BinaryHeap`, concatenate and sort |
| `ops` | Redesign | Intersection, prefix sum and radix sort fit. Filter and partition lose `vpcompress` and need a table with `swizzle` | `std.slice.sort_u32` (already a radix sort), scalar loops |

### Graphs and dynamic trees

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `dynamic_graph` | Direct | Already flat arenas with `u32` ids | none |
| `ufo_tree` | Direct | Same. The largest scalar module (2,526 lines) | none |
| `graph` | Direct | CSR, packed adjacency, dynamic DAG, Tarjan, radix-heap Dijkstra | `graph.CsrDiGraph` and its Dijkstra |

### Simulation and space

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `timing_wheel` | Direct | `std.BTreeMap` for the overflow and late maps | `std.BinaryHeap`, `std.BTreeMap` |
| `micro_batcher` | Direct, after `f14` | | none |
| `spatial` | Redesign, small | Two `i32x8` instead of one 16-lane vector | none |
| `rtree` | Redesign | Exact `i64` distances have no vector type. Dimensions are a const parameter in Rust | none |
| `voxel` | Redesign, small | Sky sweep fits `u8x32`/`u8x64`. Nibble packing needs `swizzle` steps, and `voronoi` two `i32x8` | none |
| `noise` | Redesign | No table lookup in registers: scalar permutation lookups with `f32x8` arithmetic. Results must stay bit-identical | `noise.Noise.perlin3` (another variant, speed only) |

### Storage

| Module | Verdict | Notes | Opponent |
|---|---|---|---|
| `image` | Redesign | Mapped types are view structs over `[u8]`. Files must be readable by both languages | none |
| `prolly` | Redesign | BLAKE3 comes from `std.hash`. Nodes live in an arena, as for `cow_btree`. Roots must match Rust | none (`merkle.Tree` is a fixed binary tree) |
| `prolly/store` | Redesign, last | `std.sys.Fs` has `read_at`, `write_at`, `sync` and `lock`, so no FFI is expected | `kv`, `bsqlite` |

## Order

After the pilot, the port was narrowed to structures without a Blood equivalent that don't depend on
special CPU instructions. Besides those already done: `range_filter`, `dynamic_graph` and `ufo_tree`.
The rest of this list stands as an option.

1. **Scaffold, `hash`, `elias_fano`.** `elias_fano` is the pilot: small, scalar, without a Blood
   equivalent, with a byte format to compare, and needed by `range_filter`. It settles the
   conventions for tests, vectors, benchmarks and mapped data.
2. **Scalar structures without a Blood equivalent:** `timing_wheel`, `exp_histogram`, `uddsketch`,
   `alias_table`, `reconcile`, `tdigest`, `bit_trie`, `ultraloglog`, `merge`.
3. **Flat-arena graphs:** `dynamic_graph`, `ufo_tree`, `graph`. The maps they use start as `std.Map`.
4. **Hash tables and what builds on them:** `f14`, `heavy_hitters`, `cache`, `range_filter`,
   `micro_batcher`, `elastic`.
5. **SIMD:** `cdc`, `filter`, `stree`, `pgm`, `ops`, `spatial`, `voxel`, `rtree`, `noise`, `strata`.
6. **Sharing and storage:** `concurrent`, `cow_btree`, `image` for the remaining types, `prolly`,
   `prolly/store`.
7. **Decided by a measurement first:** `kll`, `count_min`, `art`.

## Proof of equivalence

- **Shared inputs.** Both sides generate inputs with the same SplitMix64 generator that
  `tests/differential.rs` uses, so large inputs are not stored.
- **Vectors from Rust.** A generator under `tests/` writes small `.blood` files with constants: full
  answers for small cases, and a hash over all answers for large ones. An ordinary Rust test fails
  when the committed files are out of date.
- **Bytes.** Images, Merkle roots and coded symbols are compared byte for byte.
- **Model tests.** Every structure also runs random operations against a naive model in Blood,
  including empty input, duplicates, `0` and `u64.MAX`.
- **Floating point.** Results that pass through `ln`, `exp` or `pow` are compared with a stated
  tolerance, everything else exactly.

A module counts as *tested* when these pass in both the default and the `--release` test build.

## Benchmarks

- Rust version, Blood version and Blood opponent run on the same machine with the same input, with
  interleaved runs. The figures in the crate's README come from another CPU (Zen 5) and are not used.
- Rust is measured as it ships. If Blood is slower, a second Rust build with
  `-C overflow-checks=yes` shows how much of the gap comes from the checks.
- AVX2 is the headline, since it is Blood's default. AVX-512 builds are listed separately.
- Losses are reported next to wins. If Blood's own package is as good, the table says "use that".

## Probes

To answer with the compiler before the design of the modules that depend on them is fixed:

| Question | Affects |
|---|---|
| Can application structs use `@align(64)`, and does a `Vec` of them stay aligned? | `stree`, `f14`, `filter`, `spatial` |
| Are there const parameters (`struct Box<const D>`)? I found none in `std` | `rtree` |
| Does the prover remove bounds checks behind a mask or a `requires`? **Partly answered:** slicing a block first and loading at constant offsets leaves one check per block, which made hashing 4 KiB 1.9 times faster | all kernels |
| Does LLVM vectorize a `u64` count loop with checks on? | `stree`, `pgm` |
| Does an `if` expression become `cmov` in a tournament loop? **No.** LLVM makes a branch even of masks and multiplications. Passing the mask through `black_box` prevents it (`branchless.blood`) | `merge`, `pgm`, `stree` |
| What does `Option<(K, V)>` cost as a slot, compared with dense entries? | `f14`, `elastic` |
| Does touching memory ahead with plain loads recover part of the batching gain? | `amac` and all batch lookups |

## Open point outside this directory

`Cargo.toml` excludes only `.github/`, so a published crate would contain `blood/`. Adding `"blood/"`
and `"tests/blood_vectors.rs"` to `exclude` fixes that. It is left alone here because the port is not
supposed to touch the crate.
