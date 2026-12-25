use mouklib::frozen::{BuildError, FrozenMapU64, FrozenSetU64, MphfU64};
use mouklib::hash::mix64;
use mouklib::image::{Image, ImageError, Mappable};
use std::collections::BTreeMap;

fn encode(index: &impl Mappable) -> Vec<u8> {
    let mut bytes = Vec::new();
    index.write_image(&mut bytes).unwrap();
    bytes
}

#[test]
fn empty_singleton_and_all_bit_patterns() {
    for pairs in [
        vec![],
        vec![(0, u64::MAX)],
        vec![(u64::MAX, 0), (0, 0), (1, u64::MAX)],
    ] {
        let keys: Vec<_> = pairs.iter().map(|p| p.0).collect();
        let map = FrozenMapU64::try_from_pairs(&pairs).unwrap();
        let set = FrozenSetU64::try_from_keys(&keys).unwrap();
        let f = MphfU64::try_from_keys(&keys).unwrap();
        assert_eq!(map.is_empty(), keys.is_empty());
        assert_eq!(set.is_empty(), keys.is_empty());
        assert_eq!(f.is_empty(), keys.is_empty());
        assert_eq!(f.index(42).is_none(), keys.is_empty());
        assert_eq!(map.len(), keys.len());
        assert_eq!(set.len(), keys.len());
        for key in [0, 1, 2, 42, u64::MAX] {
            let want = pairs.iter().find(|p| p.0 == key).map(|p| p.1);
            assert_eq!(map.get(key), want);
            assert_eq!(map.contains_key(key), want.is_some());
            assert_eq!(set.contains(key), want.is_some());
        }
        let mut values = [Some(99); 17];
        let mut present = [true; 17];
        map.get_batch_into(&[42; 17], &mut values);
        set.contains_batch_into(&[42; 17], &mut present);
        assert_eq!(values, [None; 17]);
        assert_eq!(present, [false; 17]);
    }
}

#[test]
fn duplicates_are_errors_even_when_the_values_agree() {
    for v in [9, 10] {
        assert_eq!(
            FrozenMapU64::try_from_pairs([(7, 9), (0, 7), (7, v)]).unwrap_err(),
            BuildError::DuplicateKey
        );
    }
    let keys = [u64::MAX, 1, 0, u64::MAX];
    assert_eq!(
        FrozenSetU64::try_from_keys(keys).unwrap_err(),
        BuildError::DuplicateKey
    );
    assert_eq!(
        MphfU64::try_from_keys(keys).unwrap_err(),
        BuildError::DuplicateKey
    );
}

fn differential(keys: &[u64]) {
    let n = keys.len();
    let pairs: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, mix64(i as u64)))
        .collect();
    let expected: BTreeMap<_, _> = pairs.iter().copied().collect();
    let index = MphfU64::try_from_keys(keys).unwrap();
    let map = FrozenMapU64::try_from_pairs(&pairs).unwrap();
    let set = FrozenSetU64::try_from_keys(keys).unwrap();
    assert_eq!(index.len(), n);
    assert_eq!(index.memory_bytes(), n.div_ceil(3) + 4 * n.div_ceil(100));
    assert_eq!(map.memory_bytes(), index.memory_bytes() + 16 * n);
    assert_eq!(set.memory_bytes(), index.memory_bytes() + 8 * n);
    let mut seen = vec![false; n];
    for &k in keys {
        let i = index.index(k).unwrap();
        assert!(!std::mem::replace(&mut seen[i], true));
    }
    assert!(seen.iter().all(|&x| x));
    assert_eq!(map.iter().collect::<BTreeMap<_, _>>(), expected);
    assert!(set.iter().eq(map.iter().map(|(k, _)| k)));
    let queries: Vec<_> = keys.iter().flat_map(|&k| [k, !k, mix64(k)]).collect();
    let want: Vec<_> = queries.iter().map(|k| expected.get(k).copied()).collect();
    for (&k, &v) in queries.iter().zip(&want) {
        assert_eq!(map.get(k), v);
        assert_eq!(set.contains(k), v.is_some());
    }
    let mut values = vec![Some(13); queries.len()];
    let mut hits = vec![true; queries.len()];
    map.get_batch_into(&queries, &mut values);
    set.contains_batch_into(&queries, &mut hits);
    assert_eq!(values, want);
    assert!(hits.iter().copied().eq(want.iter().map(Option::is_some)));
}

#[test]
fn exact_scalar_and_batch_queries_across_boundaries() {
    for n in [0, 1, 2, 5, 6, 15, 16, 17, 63, 64, 65, 99, 100, 101] {
        differential(&(0..n).map(mix64).collect::<Vec<_>>());
    }
}

#[test]
fn large_and_patterned_inputs() {
    let n = if cfg!(miri) { 32 } else { 100_000 };
    differential(&(0..n).map(|x| x << 40).collect::<Vec<_>>());
    differential(&(0..n).map(|x| u64::MAX - x).collect::<Vec<_>>());
    differential(&(0..n).map(mix64).collect::<Vec<_>>());
}

#[test]
fn image_survives_owner_drop_and_is_independent_of_input_order() {
    let mut pairs: Vec<_> = (0..121).map(|x| (mix64(x), x)).collect();
    let bytes = encode(&FrozenMapU64::try_from_pairs(&pairs).unwrap());
    pairs.reverse();
    assert_eq!(
        bytes,
        encode(&FrozenMapU64::try_from_pairs(&pairs).unwrap())
    );
    let image = Image::copy_from(&bytes);
    image.verify().unwrap();
    assert_eq!(
        FrozenSetU64::from_image(&image).unwrap_err(),
        ImageError::WrongKind
    );
    assert_eq!(
        MphfU64::from_image(&image).unwrap_err(),
        ImageError::WrongKind
    );
    let map = FrozenMapU64::from_image(&image).unwrap();
    drop(image);
    for (key, value) in pairs {
        assert_eq!(map.get(key), Some(value));
    }
}

#[test]
#[should_panic(expected = "one output per key")]
fn mismatched_batch_lengths() {
    FrozenSetU64::default().contains_batch_into(&[0], &mut []);
}
