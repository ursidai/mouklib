# Spatial queries, terrain and simulation

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Use the dynamic and static overlap rows to compare update cost with repeated broadphase queries.

Run from the repository root.

```sh
cargo bench --bench sota -- noise_perlin rtree_7d voxel_light spatial_aabb timing_wheel
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

| Benchmark | `mouklib` (median) | Baseline (median) | Speedup / Verdict |
|---|---:|---:|---|
| **9-Octave 3D Density Y-Sheet (`16 × 96`)** | **`PerlinOctaveStack` (VBMI): 15.38 µs** (99.8 M/s) | Scalar 0-ULP Perlin: 242.4 µs | **15.8× faster** (0-ULP bit-exact, 4-ZMM in-register perms, zero gathers) |
| **High-Freq Multi-Cell Perlin (`64` samples)** | **`PerlinLayer` (VBMI): 169.8 ns** (377 M/s) | Scalar 0-ULP Perlin: 1.141 µs | **6.72× faster** (0-ULP, cell changes every sample!) |
| **Low-Freq Single-Cell Perlin (`64` samples)** | **`PerlinLayer` (AVX-512): 86.8 ns** (737 M/s) | Scalar 0-ULP Perlin: 1.131 µs | **13.0× faster** (0-ULP bit-exact) |
| **Cubic Spline Intervals (`16k` lookups, 24 knots)** | **`spline_find_intervals_x16`: 9.87 µs** (1.62 G/s) | Vanilla `Mth.binarySearch`: 225.3 µs | **22.8× faster** (0-diff exact including `NaN` & `-0.0`) |
| **7D Climate R-Tree (`2,500` boxes, 2k random)** | **`SoaRTree` (16-way): 1.40 ms** · **(19-way Vanilla): 1.75 ms** | AoS scalar 19-way R-Tree: 19.48 ms | **13.9× faster (16-way)** / **11.1× faster (19-way Vanilla exact tie-breaks)** |
| **7D Climate R-Tree (`2,500` boxes, 2k coherent walk)** | **`SoaRTree` + `RTreeCursor`: 621.2 µs** (3.22 M/s) | AoS scalar + cursor: 3.838 ms | **6.18× faster** (0-diff exact) |
| **Anvil 4-Bit Nibble Pack (`256 KiB` → `128 KiB`)** | **`voxel::pack_nibbles_u8`: 1.92 µs** (**136.2 GB/s**) | Scalar nibble pack: 101.3 µs (2.59 GB/s) | **52.7× faster** (`vpmaddubsw` + `vpmovwb`, simultaneous zero-section check) |
| **Dense Sky-Light Top-Down Sweep (`34k` voxels)** | **`voxel::sky_sweep_row_u8`: 1.75 µs** (**19.9 GB/s**) | Scalar sky sweep: 19.77 µs | **11.3× faster** (64 cols/iter, 1-cycle dead-block skip) |
| **Dense Sky Boundary Seeding (`34k` voxels)** | **`voxel::collect_sky_boundary_x`: 3.41 µs** (**9.9 GB/s**) | Scalar 4-neighbor scan: 24.99 µs | **7.3× faster** (64 voxels/iter + `tzcnt` emit) |
| **3D Aquifer Voronoi Top-3 (`12` sites × `4k`)** | **`voxel::voronoi_3d_nearest3`: 20.28 µs** (**202 Mq/s**) | Scalar top-3 scan: 56.98 µs | **2.81× faster** (`4.95 ns/query`, 9-op branchless XMM sorting network) |
| **Static 3D Broadphase (`2,000` boxes, 2k overlaps)** | **`spatial::Bvh3D`: 40.08 µs** (49.9 M/s) · `AabbIndex3D`: 379.8 µs | AoS scalar `Vec<Aabb3D>`: 1.744 ms | **43.5× faster (`Bvh3D`)** / **4.59× faster (`AabbIndex3D`)** |
| **Dynamic Jigsaw `can_fit` (`256` boxes, 2k probes)** | **`spatial::AabbIndex3D`: 46.87 µs** (42.7 M/s) | AoS scalar `Vec<Aabb3D>`: 185.9 µs | **3.97× faster** (`23.4 ns/probe`, $O(1)$ `push`/`truncate`, zero rebuild) |
| **Mixed-Delay Tick Calendar (`100k` scheduled ticks)** | **`timing_wheel::TimingWheel`: 1.188 ms** (84.1 M/s) | 128-ring+BTreeMap: 2.799 ms · `BTreeMap`: 4.857 ms | **2.36× faster than ring+BTreeMap**, **4.09× faster than `std::BTreeMap`** |
