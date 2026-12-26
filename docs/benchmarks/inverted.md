# Tag and text search

[All benchmarks](../../BENCHMARKS.md) · [Selection guide](../../GUIDE.md)

Separate queries with two common terms from those with one or two rare terms.

Run from the repository root.

```sh
cargo run --release --manifest-path benches/storage/Cargo.toml -- inverted
```

Measurements carried forward from v0.8.0.

Use `search::InvertedIndex` when a document has several tags and queries need the matching document IDs. Supply application-defined tokens as byte strings. Case folding and tokenization are up to the caller. Repeated pairs collapse to one posting.

```rust
use mouklib::search::{InvertedIndex, StrataBitmap};

let tags = InvertedIndex::from_pairs(&[
    ("book", 10), ("book", 27), ("topic:db", 10),
    ("topic:db", 42), ("topic:io", 27), ("topic:io", 42),
]);
assert_eq!(tags.search_all(&["book", "topic:db"]), [10]);
assert_eq!(tags.intersection_len(b"book", b"topic:db"), 1);
assert_eq!(tags.search_any(&["topic:db", "topic:io"]), [10, 27, 42]);
let mut matches = tags.search_prefix(b"topic:");
StrataBitmap::from_sorted(&[10, 42]).retain_common(&mut matches);
assert_eq!(matches, [10, 42]);
```

Run [`cargo run --example catalog_search`](../../examples/catalog_search.rs) to bundle a tag index with a product availability mask. For a sorted vocabulary and sorted, unique postings, `from_sorted` avoids sorting the pairs. Reuse a results buffer with `search_all_into`. Unions and prefix searches use scratch space proportional to the sum of the selected posting counts. For a wide prefix, `dictionary().prefix_range` and `postings` let you process one list at a time.

**Space and construction.** For 8,256 terms and 1,114,845 distinct postings, building from sorted lists took 9.06 ms. The complete mapped file used **1.26 MiB**. Packed terms with 32-bit offsets and plain IDs used 4.45 MiB. The same vocabulary and offsets with serialized Roaring lists used 2.63 MiB. The index chose bitmaps for the 64 common terms and packed IDs for all 8,192 rare terms.

**Median microseconds per two-term count**, including both term lookups. The packed implementation uses a merge for similar list lengths and binary search for skewed pairs. Roaring uses the packed vocabulary and in-memory `roaring::RoaringBitmap` sets. The mapped index queries a resident file.

| Terms | Packed IDs | Roaring | Mapped index |
|---|---:|---:|---:|
| Common + common | 86.714 | 8.954 | **3.259** |
| Common + rare | **0.670** | 0.753 | 0.700 |
| Rare + rare | **0.287** | 0.375 | 0.427 |

The compressed intersection paid off most for two common terms. For two rare terms, lookup overhead dominated. Reproduce with `cd benches/storage && cargo run --release -- inverted`. Common and rare terms use 16,384 and 12 uniform draws respectively from 262,144 document IDs before deduplication. Each round uses 256 common pairs, 2,048 mixed pairs and 4,096 rare pairs. The benchmark checks IDs and counts, warms the file and rotates method order across nine timed rounds. Results are medians across three processes pinned to one logical CPU of a shared Ryzen 9 9900X, Rust 1.100.1.
