use mouklib::dictionary::LoudsDictionary;
use mouklib::hash::mix64;
use mouklib::image::{Image, ImageError, Mappable};
use std::collections::BTreeSet;

fn encode(dict: &LoudsDictionary) -> Vec<u8> {
    let mut bytes = Vec::new();
    dict.write_image(&mut bytes).unwrap();
    bytes
}

fn check(keys: &[Vec<u8>], queries: &[Vec<u8>]) {
    let dict = LoudsDictionary::from_keys(keys);
    let sorted: Vec<_> = keys
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let bytes = encode(&dict);
    assert_eq!(encode(&LoudsDictionary::from_keys(&sorted)), bytes);
    let image = Image::copy_from(&bytes);
    image.verify().unwrap();
    let opened = LoudsDictionary::from_image(&image).unwrap();
    drop(image);
    assert_eq!(dict.memory_bytes(), opened.memory_bytes());
    assert_eq!(encode(&opened), bytes);
    assert_eq!(opened.len(), sorted.len());
    assert_eq!(opened.is_empty(), sorted.is_empty());
    let mut buf = vec![7; 19];
    for (i, key) in sorted.iter().enumerate() {
        let id = i as u32;
        assert_eq!(opened.get(key), Some(id));
        assert!(opened.key_into(id, &mut buf));
        assert_eq!(&buf, key);
    }
    assert!(!opened.key_into(sorted.len() as u32, &mut buf));
    assert!(buf.is_empty());
    assert_eq!(opened.key(u32::MAX), None);

    for query in queries.iter().map(Vec::as_slice).chain([&[][..]]) {
        let lo = sorted.partition_point(|k| k.as_slice() < query);
        let n = sorted[lo..]
            .iter()
            .take_while(|k| k.starts_with(query))
            .count();
        let exact = sorted.get(lo).is_some_and(|k| k == query);
        assert_eq!(opened.get(query), exact.then_some(lo as u32), "{query:?}");
        assert_eq!(opened.lower_bound(query), lo as u32, "{query:?}");
        assert_eq!(
            opened.prefix_range(query),
            lo as u32..(lo + n) as u32,
            "{query:?}"
        );
        let mut next = lo;
        opened.for_each_prefix(query, |key, id| {
            assert_eq!(id as usize, next);
            assert_eq!(key, sorted[next]);
            next += 1;
        });
        assert_eq!(next, lo + n);
    }
}

#[test]
fn empty_duplicate_and_binary_keys() {
    let queries = [b"".to_vec(), vec![0], vec![0, 0], vec![255], vec![255, 255]];
    check(&[], &queries);
    check(&[vec![], vec![]], &queries);
    check(&[vec![0]], &queries);
    let mut keys = queries.to_vec();
    keys.extend([vec![255], vec![0, 255], vec![0, 0, 4], vec![255, 255, 0]]);
    check(&keys, &keys);
}

#[test]
fn compressed_edge_interiors_and_missing_siblings() {
    let keys = [
        "abc/run", "abc", "abc/ruby", "abf/p", "abf/p/a", "bar", "baz/long", "abc/run",
    ];
    let mut queries = Vec::new();
    for x in keys {
        for end in 0..=x.len() {
            let part = x.as_bytes()[..end].to_vec();
            queries.push(part.clone());
            queries.push([part.as_slice(), &[0]].concat());
            queries.push([part.as_slice(), &[255]].concat());
        }
    }
    if cfg!(miri) {
        queries.truncate(12);
    }
    check(&keys.map(|k| k.as_bytes().to_vec()), &queries);
}

#[test]
fn all_byte_fanout_and_all_prefixes() {
    let mut keys: Vec<_> = (0..=255u8).map(|x| vec![x]).collect();
    let n = if cfg!(miri) { 8 } else { 1536 };
    keys.extend((2..=n).map(|i| vec![128; i]));
    let dict = LoudsDictionary::from_keys(&keys);
    for x in [0, 1, 127, 128, 129, 254, 255] {
        assert_eq!(dict.key(dict.get(&[x]).unwrap()).unwrap(), [x]);
    }
    assert_eq!(dict.prefix_range(&[128]), 128..128 + n as u32);
    let mut visits = 0;
    dict.for_each_prefix(&[128], |key, id| {
        visits += 1;
        assert_eq!(key.len(), visits);
        assert_eq!(id, 127 + visits as u32);
    });
    assert_eq!(visits, n);
    assert_eq!(dict.key(127 + n as u32).unwrap(), vec![128; n]);
}

#[test]
fn random_dictionary_across_sample_boundaries() {
    let n = if cfg!(miri) { 14 } else { 15_000 };
    let mut keys = Vec::new();
    let mut probes = Vec::new();
    for i in 0..n {
        let x = mix64(i + 34);
        let mut key = format!("tenant/{:03}/", x % 103).into_bytes();
        key.extend_from_slice(&mix64(x).to_le_bytes()[..(x % 9) as usize]);
        if i % 113 == 0 {
            probes.push(key[..(i as usize * 7 % key.len())].to_vec());
            probes.push([key.as_slice(), &[0xfe]].concat());
        }
        keys.push(key);
    }
    check(&keys, &probes);
}

#[test]
fn long_single_edge_and_truncated_image() {
    let key = vec![42; if cfg!(miri) { 270 } else { 100_000 }];
    let dict = LoudsDictionary::from_keys(&[&key]);
    assert_eq!(dict.key(0).unwrap(), key);
    assert_eq!(dict.get(&key[..key.len() - 1]), None);
    assert_eq!(dict.prefix_range(&key[..key.len() - 1]), 0..1);
    let mut bytes = encode(&dict);
    bytes.pop();
    assert_eq!(
        LoudsDictionary::from_image(&Image::copy_from(&bytes)).unwrap_err(),
        ImageError::Truncated
    );
}

#[test]
fn encoded_prefix_queries_match_scanning_events() {
    use mouklib::wavelet::TimeSeriesU32;
    let n = if cfg!(miri) { 25 } else { 10_000 };
    let times: Vec<_> = (0..n).map(|i| i / 3).collect();
    let paths: Vec<_> = (0..n)
        .map(|i| format!("tenant/{:02}/{}", mix64(i) % 12, i % 31))
        .collect();
    let (dictionary, ids) = LoudsDictionary::encode(&paths);
    let series = TimeSeriesU32::from_sorted(&times, &ids);
    assert_eq!(
        encode(&dictionary),
        encode(&LoudsDictionary::from_keys(&paths))
    );
    for (s, &id) in paths.iter().zip(&ids) {
        assert_eq!(dictionary.get(s.as_bytes()), Some(id));
    }
    for i in 0..if cfg!(miri) { 4 } else { 128 } {
        let start = mix64(2 * i) % n;
        let end = start + mix64(2 * i + 1) % n;
        let prefix = format!("tenant/{:02}/", i % 14);
        let want = paths
            .iter()
            .zip(&times)
            .filter(|(p, t)| p.starts_with(&prefix) && (start..=end).contains(*t))
            .count();
        assert_eq!(
            series.count(start..=end, dictionary.prefix_range(prefix.as_bytes())),
            want
        );
    }
}
