# Dynamic connectivity, versioned trees and graph traversal

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Measure your mix of edge mutations, snapshots and traversal queries.

Run from the repository root.

```sh
cargo bench --bench sota -- dynamic_connectivity persistent_cow_map ufo_dynamic_tree graph_kernels
```

Measurements carried forward from v0.8.0. The Divan results used an AMD Ryzen 9 9900X, Rust 1.100.1, fat LTO and one code generation unit.

| Benchmark | `mouklib` (median) | Baseline (median) | Speedup / Verdict |
|---|---:|---:|---|
| **Factory 4,096 cols / 1M sinks (gen off + on + 1 far wake)** | **`DynamicGraph` + `CowBTreeMap`: 640.8 ns** | Full DFS rebuild + `Arc<BTreeMap>`: 49.51 ms | **77,260× faster** (`DynamicGraph` monoid update + $O(k \log(V/k))$ sparse wakeup + $O(\log_{32} N)$ CoW balance write) |
| **Line 65,536 cols (cut + rejoin middle)** | **`DynamicGraph`: 671.8 ns** (13.75 µs max) | Full DFS: 323.8 µs · `DTree`: 213.0 µs | **482× faster than DFS**, **317× faster than `DTree`** (HDT Phase A fast-skip keeps worst-case < 14 µs!) |
| **Mesh 4,096 cols (interior cycle edge edit)** | **`DynamicGraph`: 60.8 ns** · **`DTree`: 369.8 ns** | Full DFS: 25.61 µs | **421× faster (`DynamicGraph`) / 69× faster (`DTree`)** |
| **CoW Map: 10k lookups in 65k keys** | **`CowBTreeMap`: 274.6 µs** (36.4 M/s) | `imbl::OrdMap`: 337.5 µs · `std::BTreeMap`: 557.5 µs | **1.23× faster than `imbl`**, **2.03× faster than `std`** |
| **CoW Map: 256 sorted writes (shared 65k snap)** | **`CowBTreeMap::update_sorted_batch`: 23.89 µs** | `imbl::OrdMap`: 35.64 µs | **1.49× faster than `imbl::OrdMap`** (10.71 Mitem/s) |
| **CoW Map: 1 write (shared 65k snap)** | **`CowBTreeMap`: 330.8 ns** | `Arc<std::BTreeMap>`: 130.2 µs · `imbl`: 310.8 ns | **394× faster than `Arc<std::BTreeMap>`**, matches `imbl` |
| **UFO Tree: path min + LCA + nearest marked (32k)** | **`UfoForest<MinU64>`: 811.8 ns** | Linear scan (path only): 8.044 µs | **9.9× faster while running 3 queries at once** |
| **UFO Tree: 10,000-leaf hub cut + relink + nearest** | **`UfoForest<SumU64>`: 110.8 ns** | — | Unbounded fan-out `raked_treap` avoids touching 9,999 sibling leaves |
| **Shortest Paths (25,600 V, 128k weighted E)** | **`dijkstra_radix` (`CsrGraph`): 1.733 ms** | `petgraph::dijkstra`: 3.000 ms · `BinaryHeap`: 2.255 ms | **1.73× faster than `petgraph`**, **1.30× faster than `BinaryHeap`** |
| **Incremental DAG Cycle Check (500 V, 2k E)** | **`DynamicDag` warm: 36.81 µs** · **cold: 87.05 µs** | `petgraph::is_cyclic_directed`: 4.798 ms | **130× faster (warm hints)** / **55× faster (cold)** than `petgraph` |
| **Triangle Counting (4,000 V, 88k E)** | **`CsrGraph::count_triangles`: 1.388 ms** | Scalar merge-join: 2.572 ms | **1.85× faster** via degree-oriented L1 bitset (Schank–Wagner) |
