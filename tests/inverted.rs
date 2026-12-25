use mouklib::hash::mix64;
use mouklib::image::{Bundle, BundleWriter, Image, ImageError, Mappable};
use mouklib::search::{InvertedIndex, Layout, PostingList, StrataBitmap};
use std::collections::{BTreeMap, BTreeSet};

fn encode(index: &InvertedIndex) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_image(&mut bytes).unwrap();
    bytes
}

fn reopen(index: &InvertedIndex) -> InvertedIndex {
    let bytes = encode(index);
    let image = Image::copy_from(&bytes);
    image.verify().unwrap();
    let copy = InvertedIndex::from_image(&image).unwrap();
    drop(image);
    assert_eq!(encode(&copy), bytes);
    assert_eq!(index.memory_bytes(), copy.memory_bytes());
    copy
}

#[test]
fn empty_and_binary_terms() {
    let index = reopen(&InvertedIndex::from_pairs::<&str>(&[]));
    assert!(index.is_empty());
    assert!(index.get(b"").is_none());
    assert!(index.search_prefix(b"").is_empty());
    assert!(index.postings(0).is_none());

    let pairs = [
        (b"".as_slice(), 0),
        (b"\x00\xff", u32::MAX),
        (b"\xff", 5),
        (b"\x00", 7),
        (b"\x00", 7),
        (b"\x00", u32::MAX),
        (b"", 5),
    ];
    let index = reopen(&InvertedIndex::from_pairs(&pairs));
    assert_eq!(index.len(), 4);
    assert_eq!(index.intersection_len(b"", b""), 2);
    assert_eq!(index.intersection_len(b"", b"missing"), 0);
    assert_eq!(index.intersection_len(b"missing", b""), 0);
    assert!(index.postings(u32::MAX).is_none());
    assert_eq!(index.search_prefix(b""), [0, 5, 7, u32::MAX]);
    assert_eq!(index.search_prefix(&[0]), [7, u32::MAX]);
    assert_eq!(index.search_all(&[""]), [0, 5]);
    assert_eq!(index.search_any(&["absent", "", ""]), [0, 5]);
    assert!(index.search_any::<&str>(&[]).is_empty());
    assert!(index.search_all::<&str>(&[]).is_empty());
    let mut out = vec![1, 4];
    index.search_all_into(&["", "missing"], &mut out);
    assert!(out.is_empty());
    assert_eq!(index.search_all(&[&[0][..], &[0, 255]]), [u32::MAX]);
}

#[test]
fn interleaved_formats_and_lifetimes() {
    let n = if cfg!(miri) { 768 } else { 140_000 };
    let lists = [
        ("env/a", vec![1, 9, u32::MAX]),
        ("env/b", (0..n).step_by(2).collect()),
        ("env/c", vec![0, 1, 12, 25, 63, 66]),
        ("env/d", (0..n).step_by(3).collect()),
        ("env/e", vec![7, 12, 33]),
    ];
    for layout in [Layout::Strata, Layout::Sliced] {
        let index = reopen(&InvertedIndex::from_sorted(&lists, layout));
        let mut bytes = Vec::new();
        let mut writer = BundleWriter::new(&mut bytes);
        writer.add("terms", &index).unwrap();
        writer.finish().unwrap();
        let bundle = Bundle::open(&Image::copy_from(&bytes)).unwrap();
        bundle.verify().unwrap();
        let index: InvertedIndex = bundle.get("terms").unwrap().unwrap();
        drop(bundle);

        let first = index.get(b"env/a").unwrap();
        let even = index.get(b"env/b").unwrap();
        let thirds = index.get(b"env/d").unwrap();
        assert!(matches!(first, PostingList::Packed(_)));
        assert!(matches!(even, PostingList::Bitmap(_)));
        assert!(matches!(thirds, PostingList::Bitmap(_)));
        assert_eq!(first.intersection_len(&even), 0);
        assert_eq!(thirds.intersection_len(&first), 1);
        assert_eq!(even.intersection_len(&thirds), n.div_ceil(6) as usize);
        assert_eq!(
            index.search_all(&["env/d", "env/b"]),
            (0..n).step_by(6).collect::<Vec<_>>()
        );
        let mut results = Vec::new();
        index.search_all_into(&["env/d", "env/c", "env/b"], &mut results);
        assert_eq!(results, [0, 12, 66]);
        index.search_all_into(&["env/c", "env/d"], &mut results);
        assert_eq!(results, [0, 12, 63, 66]);
        StrataBitmap::from_sorted(&[12, 66, 72]).retain_common(&mut results);
        assert_eq!(results, [12, 66]);
        index.search_all_into(&["env/b", "missing", "env/c"], &mut results);
        assert!(results.is_empty());
        assert_eq!(
            index.search_all(&["env/d", "env/e", "env/c", "env/b"]),
            [12]
        );
        drop(index);
        assert!(even.contains(100));
        assert!(!even.contains(99));
        assert_eq!(even.iter().take(3).collect::<Vec<_>>(), [0, 2, 4]);
        assert_eq!(first.iter().collect::<Vec<_>>(), lists[0].1);
    }
}

#[test]
fn differential_set_queries_and_reproducible_encoding() {
    let n = if cfg!(miri) { 90 } else { 36_000 };
    let mut reference: BTreeMap<String, BTreeSet<u32>> = BTreeMap::new();
    let mut pairs = Vec::new();
    for i in 0..n {
        let x = mix64(2 * i);
        let bucket = if i % 3 == 0 { x % 6 } else { x % 112 };
        let term = format!("topic/{bucket:03}");
        let doc = (mix64(2 * i + 1) % 10_000) as u32;
        reference.entry(term.clone()).or_default().insert(doc);
        pairs.push((term, doc));
    }
    let index = reopen(&InvertedIndex::from_pairs(&pairs));
    pairs.reverse();
    assert_eq!(encode(&index), encode(&InvertedIndex::from_pairs(&pairs)));
    let lists: Vec<_> = reference
        .iter()
        .map(|(k, v)| (k, v.iter().copied().collect::<Vec<_>>()))
        .collect();
    assert_eq!(
        encode(&index),
        encode(&InvertedIndex::from_sorted(&lists, Layout::Strata))
    );
    for (i, (name, docs)) in lists.iter().enumerate() {
        assert_eq!(index.dictionary().get(name.as_bytes()), Some(i as u32));
        let list = index.postings(i as u32).unwrap();
        assert!(!list.is_empty());
        assert_eq!(list.len(), docs.len());
        assert!(list.iter().eq(docs.iter().copied()));
        let other = index.postings(0).unwrap();
        let count = docs
            .iter()
            .filter(|id| reference[lists[0].0].contains(*id))
            .count();
        assert_eq!(list.intersection_len(&other), count);
    }
    for prefix in [
        "",
        "t",
        "topic/0",
        "topic/00",
        "topic/109",
        "topic/1111",
        "u",
    ] {
        let want: BTreeSet<_> = reference
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .flat_map(|(_, v)| v.iter().copied())
            .collect();
        assert!(index.search_prefix(prefix.as_bytes()).into_iter().eq(want));
    }
    for i in 1..if cfg!(miri) { 8 } else { 300 } {
        let terms: Vec<_> = (0..=i % 4)
            .map(|j| lists[mix64(i * 8 + j) as usize % lists.len()].0)
            .collect();
        let mut both = reference[terms[0]].clone();
        let mut any = BTreeSet::new();
        for term in &terms {
            both.retain(|id| reference[*term].contains(id));
            any.extend(reference[*term].iter().copied());
        }
        assert!(index.search_all(&terms).into_iter().eq(both));
        assert!(index.search_any(&terms).into_iter().eq(any));
    }
}

#[test]
fn rejects_invalid_sorted_inputs() {
    for bad in [
        vec![("a", vec![])],
        vec![("a", vec![0, 0])],
        vec![("a", vec![2, 1])],
        vec![("a", vec![1]), ("a", vec![2])],
        vec![("b", vec![1]), ("a", vec![2])],
    ] {
        assert!(
            std::panic::catch_unwind(|| InvertedIndex::from_sorted(&bad, Layout::Strata)).is_err()
        );
    }
}

#[test]
fn truncated_and_damaged_posting_data() {
    let index = InvertedIndex::from_pairs(&[("a", 1), ("b", 2), ("b", 4)]);
    let mut bytes = encode(&index);
    let short = Image::copy_from(&bytes[..bytes.len() - 1]);
    assert_eq!(
        InvertedIndex::from_image(&short).unwrap_err(),
        ImageError::Truncated
    );
    // This small index ends with one line of directory and one of data.
    // Point the second list far beyond its payload.
    let offset = bytes.len() - 128 + 8;
    bytes[offset..offset + 8].copy_from_slice(&u64::MAX.to_le_bytes());
    let damaged = Image::copy_from(&bytes);
    assert_eq!(damaged.verify(), Err(ImageError::ChecksumMismatch));
    let view = InvertedIndex::from_image(&damaged).unwrap();
    assert!(view.postings(0).is_none());
    assert!(view.postings(1).is_none());
}
