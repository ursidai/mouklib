//! Query an immutable tag index and a separately updatable availability
//! mask. Run with `cargo run --example catalog_search`.

use mouklib::image::{Bundle, BundleWriter, Image};
use mouklib::search::{InvertedIndex, StrataBitmap};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A product can have multiple tags. Product IDs stay the same across
    // indexes even when a different vocabulary changes the sorted term IDs.
    let products = [
        (10, ["type:book", "topic:databases", "lang:en"]),
        (27, ["type:book", "topic:databases", "lang:fr"]),
        (42, ["type:video", "topic:databases", "lang:en"]),
        (56, ["type:book", "topic:design", "lang:en"]),
        (83, ["type:book", "topic:databases", "lang:en"]),
    ];
    let pairs: Vec<_> = products
        .iter()
        .flat_map(|&(id, tags)| tags.map(|tag| (tag, id)))
        .collect();
    let index = InvertedIndex::from_pairs(&pairs);
    let available = StrataBitmap::from_sorted(&[10, 27, 42, 56]);

    let mut bytes = Vec::new();
    let mut writer = BundleWriter::new(&mut bytes);
    writer.add("tags", &index)?;
    writer.add("available", &available)?;
    writer.finish()?;

    let bundle = Bundle::open(&Image::copy_from(&bytes))?;
    bundle.verify()?;
    let tags: InvertedIndex = bundle.get("tags")?.unwrap();
    let available: StrataBitmap = bundle.get("available")?.unwrap();

    let mut books = tags.search_all(&["type:book", "topic:databases", "lang:en"]);
    assert_eq!(books, [10, 83]);
    available.retain_common(&mut books);
    assert_eq!(books, [10]);
    println!("Available English database books {books:?}");

    // A prefix can end in the middle of a compressed edge. Reuse the
    // resulting document set to restrict a search to a product type.
    let mut suggestions = tags.search_prefix(b"topic:d");
    tags.get(b"type:book")
        .unwrap()
        .retain_common(&mut suggestions);
    available.retain_common(&mut suggestions);
    assert_eq!(suggestions, [10, 27, 56]);
    println!("Available books under topic:d {suggestions:?}");
    Ok(())
}
