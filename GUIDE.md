# What to use

[README](README.md) · [Benchmarks by workload](BENCHMARKS.md) · [API](https://docs.rs/mouklib/) · [Architecture](ARCHITECTURE.md)

Start with what the consumer needs to recover. A fixed yes/no decision, a percentile interval and an exact historical query need different state. Then consider how often data changes, how many groups are live, and whether startup or steady-state time dominates.

## Latency and distributions

| Need | Start with | Tradeoff |
|---|---|---|
| One standing rule such as p99 over 500 ms | `analytics::ThresholdCount` | Two exact counts. Changing the predicate later requires the source observations. |
| Several exact thresholds | `Histogram32::explicit` | One count per interval. A threshold inside an interval can be ambiguous. |
| Live percentiles and exact latency objectives | `Histogram32::geometric_with_bounds` | Scale 6 keeps the relative value error below 0.55% for positive integers. Include each objective as a bound. |
| Arbitrary integer percentiles over a bounded range | `Histogram::geometric` | Wider counters accept heavier bins. Choose the upper limit and tick size explicitly. |
| Signed or floating-point values with limited buckets | `UddSketch` | Uniform collapse widens the value error. Inspect `current_alpha()` after ingestion and merging. |
| Approximate ranks of ordered items | `KllSketch` | A small rank error can become a large value error across a gap in the distribution. |
| Empirical tail percentiles | `TDigest` | Check accuracy with the actual order of shard merges and the expected distribution. |
| Exact counts or quantiles over arbitrary time windows | `TimeSeriesU32` or `WaveletMatrixU32` | Build an immutable index over retained measurements. |
| Approximate count or weight over the last W ticks | `ExponentialHistogram` | Supply monotone times. The buckets summarize event age. |

### Choosing a grid for an analytics backend

For integer microseconds, a one-second observation is 1,000,000 ticks. Scale 5 has a worst-case relative value error of about 1.083%, scale 6 about 0.542%, and scale 8 about 0.1354%. These bounds concern the selected **value**. They do not bound how many observations can fit inside a bucket. At a 500 ms objective, a scale-6 estimate could differ from the exact value by about 2.71 ms. Even a small difference can reverse an alert.

Use `geometric_with_bounds(6, maximum, &[500_000])` when that decision matters. A new cut costs one counter per group and one shared edge. If the input is already aggregated, the producer must supply the relevant boundary or an exact companion count. Never manufacture raw observations at a bin midpoint. Only import counts after checking units, complete edges, zero handling and population semantics. Mouklib’s integer grid is independent of any wire format.

```rust
use mouklib::analytics::Histogram32;

let mut all = Histogram32::geometric_with_bounds(6, 60_000_000, &[500_000]).unwrap();
let mut pane = all.empty_like();
pane.add_weighted(500_000, 99).unwrap();
pane.add(500_001).unwrap();
all.merge(&pane).unwrap();

let band = all.count_above(500_000);
assert_eq!(band, 1..=1);
assert_eq!(all.percentile(99).unwrap().upper, 500_000);
all.subtract(&pane).unwrap();
assert!(all.is_empty());
```

- For a complete nonempty population of `N` and a strict p99 rule, fire if `100 × lower > N`. Clear if `100 × upper ≤ N`. Otherwise the available buckets leave the answer unknown. Use wide arithmetic. For a single rule `ThresholdCount::exceeds(1, 100)` handles the comparison.
- A `Histogram32` holds at most `u32::MAX` observations **per bucket**. Its total uses `u64`. Choose `Histogram` when a bucket or a merged result might exceed the narrow limit. Both reject overflow before changing any counts.
- Use `empty_like()` per owner to share immutable edges. Merge counts before taking a percentile. Keep the original pane to retract it on expiry or replacement. The caller tracks timestamps, provenance, and which intervals are complete.
- Budget by active groups and panes. A 4,880-byte layout per group costs about 38 MiB at 8,192 groups for a single pane. Retaining 60 such panes would exceed 2 GiB. For high cardinality, keep cheap standing counts everywhere and materialize distributions for selected groups or immutable blocks. Retain raw events if new queries must recover details absent from the summaries.

[Histogram tradeoffs](docs/benchmarks/histograms.md) · [Exact time windows](docs/benchmarks/windows.md) · [Sketches and filters](docs/benchmarks/streaming.md)

## Maps and caches

| Access pattern | Pick | When to reconsider |
|---|---|---|
| Frequent inserts and removals | `F14ValueMap` or `F14Set` | With large values and frequent full scans, try `F14VectorMap`. |
| Dense iteration | `F14VectorMap` | Swap removal can change iteration order. |
| Key-ordered listings after many lookups | `F14OrderedMap` | A `BTreeMap` maintains order incrementally when every edit is followed by a listing. |
| High occupancy | `ElasticHashMap` | Measure misses and update latency at the intended load factor. |
| Concurrent reads | `ConcurrentF14U64Map` for integer keys or `ShardedF14Map` | Contended keys can concentrate work on one shard. |
| Immutable sparse IDs | `FrozenMapU64` or `FrozenSetU64` | Use a slice for dense IDs. `MphfU64` alone assigns slots to known members and cannot reject every nonmember. |
| Cache hot values, tolerate occasional scans | `SieveCache` or `S3FifoCache` | Use their weighted forms for unequal object sizes. `KangarooCache` models a log and set tier. |
| Overlap unrelated memory accesses | Batched map APIs, `amac` or `prefetch` | Useful when the working set exceeds cache and the next keys are known. |

[Map and cache results](docs/benchmarks/maps.md) · [Frozen keys](docs/benchmarks/frozen.md) · [Ordered listings](docs/benchmarks/grids.md)

## Ordered indexes and search

- **Sorted numbers.** Use `STreeU32` or `STreeU64` for static lower bounds. `PgmIndex` adds a small model above a sorted slice. `EliasFano` compresses monotone sequences. `BitTrie64` serves predecessor and successor queries in a bounded integer universe.
- **Strings.** Use `ArtMap` for mutable byte keys, `LoudsDictionary` for compact immutable names with reverse lookup and ordered prefix ranges. The [path example](examples/path_events.rs) combines dictionary ranges with a time series.
- **Documents with several terms.** Use `search::InvertedIndex` to combine posting lists. Supply your own tokenization. Intersect with `StrataBitmap` for visibility or availability, as in the [catalog example](examples/catalog_search.rs).
- **Row sets.** Use `HybridBitVec` to map positions to ranks or select the k-th set or unset bit. Use `StrataBitmap` for immutable integer sets dominated by intersections. For very sparse or highly uneven inputs compare packed sorted lists.
- **Repeated startup.** Put one mapped structure in an `Image` or multiple indexes in a `Bundle`. Account for cold page faults separately from opening the file.

[Ordered comparisons](docs/benchmarks/ordered.md) · [Dictionaries](docs/benchmarks/dictionary.md) · [Search](docs/benchmarks/inverted.md) · [Masks](docs/benchmarks/masks.md) · [Mapped indexes](docs/benchmarks/mapped.md)

## Membership and stream summaries

Use `BlockedSimdBloom` when inserts continue, `BinaryFuse8` or `BinaryFuse16` after freezing a set. For range-emptiness predicates compare `GrafiteFilter` for static keys with `MementoFilter` for changing keys. Verify positives against the source if false positives matter.

For approximate frequencies use `CountMinCu`, or try `AdaptiveCountMin` when most keys are rare. Use `WeightedHeavyHitters` to discover frequent keys, `UltraLogLog` for distinct counts and `AliasTable` for repeated weighted sampling.

[Filters and statistics](docs/benchmarks/streaming.md) · [Range filters](docs/benchmarks/storage.md)

## Storage and data processing

| Task | Suggested starting point |
|---|---|
| Cheap in-memory snapshots of an ordered map | `CowBTreeMap` shares unchanged nodes between versions. |
| Durable versions, diffs and reconciliation | `ProllyTree` and `ProllyStore` for versioned trees. `RatelessEncoder` and `RatelessDecoder` for reconciling sets. |
| Chunk similar byte streams | Compare `VramCdc` and `FastCdc` on your own file distribution. |
| Merge sorted runs | `LoserTree` for fixed keys or `PrefixLoserTree` for long keys with repeated prefixes. |
| Filter, partition, intersect, sum or sort columns | `ops` provides slice-based kernels. For custom maps see `hash::DefaultBuildHasher`. |
| Batch requests with variable arrival rates | `MicroBatcher` uses the cost of a flush. For fixed deadlines, use `TimingWheel`. |

[Storage](docs/benchmarks/storage.md) · [Persistence and batching](docs/benchmarks/mapped.md) · [Kernels](docs/benchmarks/kernels.md)

## Graphs and simulation

Use `DynamicDag` when incoming edges must preserve a topological order. For fully dynamic undirected connectivity use `DynamicGraph`. For forests with path or component aggregates explore `EulerTourForest` and `UfoForest`. Update sorted neighborhoods in `PackedGraph` and freeze into `CsrGraph` for repeated graph traversals.

For clustered 2-D coordinates choose `GridMap`. Consider a hash map when points rarely share tiles. Use `AabbIndex3D` for small mutable overlap sets or `Bvh3D` for static scenes. Use `SoaRTree` for nearest integer hyperboxes. `noise` and `voxel` cover terrain, lighting and packed data. `Philox4x64` lets workers draw from named counters independently of execution order.

[Graphs](docs/benchmarks/graphs.md) · [Spatial operations](docs/benchmarks/spatial.md) · [Grids and Philox](docs/benchmarks/grids.md)
