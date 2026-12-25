use std::ops::Bound::{Excluded, Included, Unbounded};

use mouklib::hash::mix64;
use mouklib::image::{Bundle, BundleWriter, Image, ImageError, Mappable};
use mouklib::wavelet::{TimeSeriesU32, WaveletMatrixU32};

fn bytes(value: &impl Mappable) -> Vec<u8> {
    let mut out = Vec::new();
    assert_eq!(value.write_image(&mut out).unwrap(), out.len() as u64);
    out
}

#[test]
fn empty_constant_and_extreme_columns() {
    for v in [vec![], vec![u32::MAX], vec![17; 4097]] {
        let w = WaveletMatrixU32::new(&v);
        assert_eq!(w.is_empty(), v.is_empty());
        assert_eq!(w.memory_bytes(), 0);
        assert_eq!(bytes(&w).len(), 64);
        let w = WaveletMatrixU32::from_image(&Image::copy_from(&bytes(&w))).unwrap();
        assert_eq!(w.get(v.len()), None);
        assert_eq!(w.get(0), v.first().copied());
        assert_eq!(w.count(0..usize::MAX, ..), v.len());
        assert_eq!(w.count(usize::MAX..usize::MAX, ..), 0);
        assert_eq!(w.kth_smallest(0..usize::MAX, 0), v.first().copied());
        assert_eq!(w.kth_smallest(0..usize::MAX, v.len()), None);
        if let Some(&x) = v.first() {
            assert_eq!(w.rank(x, usize::MAX), v.len());
            assert_eq!(w.rank(x - 1, usize::MAX), 0);
            assert_eq!(w.select(x, v.len() - 1), Some(v.len() - 1));
            assert_eq!(w.select(x, usize::MAX), None);
            assert_eq!(w.count(0..usize::MAX, x..=x), v.len());
        }
    }
    let w = WaveletMatrixU32::new(&[u32::MAX, 0, 10, u32::MAX, 1]);
    assert_eq!(w.count(0..5, ..=u32::MAX), 5);
    assert_eq!(w.count(0..5, (Excluded(u32::MAX), Unbounded)), 0);
    assert_eq!(w.count(0..5, (Excluded(0), Included(10))), 2);
    assert_eq!(w.count(0..5, (Included(10), Excluded(1))), 0);
    assert_eq!(w.select(u32::MAX, 1), Some(3));
    assert_eq!(w.select(u32::MAX, 2), None);
    assert_eq!(w.kth_smallest(1..5, 2), Some(10));
}

#[test]
fn exhaustive_short_sequences() {
    for n in 0..=if cfg!(miri) { 2 } else { 6usize } {
        for code in 0..3usize.pow(n as u32) {
            let v: Vec<u32> = (0..n)
                .map(|i| [9, 11, 14][code / 3usize.pow(i as u32) % 3])
                .collect();
            let w = WaveletMatrixU32::new(&v);
            for i in 0..=n {
                assert_eq!(w.get(i), v.get(i).copied());
                for x in 8..=15 {
                    assert_eq!(w.rank(x, i), v[..i].iter().filter(|&&y| y == x).count());
                    assert_eq!(w.select(x, i), (0..n).filter(|&j| v[j] == x).nth(i));
                }
                for j in 0..=n + 1 {
                    let mut sorted = v.get(i..j.min(n)).unwrap_or_default().to_vec();
                    sorted.sort_unstable();
                    for k in 0..=sorted.len() {
                        assert_eq!(w.kth_smallest(i..j, k), sorted.get(k).copied());
                    }
                    for lo in 8..=15 {
                        for hi in lo..=15 {
                            assert_eq!(
                                w.count(i..j, lo..hi),
                                sorted.iter().filter(|&&x| (lo..hi).contains(&x)).count()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn mixed_columns_and_image_round_trips() {
    let n = if cfg!(miri) { 72 } else { 20_133 };
    for mode in 0..3 {
        let values: Vec<_> = (0..n)
            .map(|i| {
                let x = mix64(i as u64 + 97) as u32;
                match mode {
                    0 => x,
                    1 => u32::MAX - x % 257,
                    _ => [1, 7, 1, 9, x % 31][i / 129 % 5],
                }
            })
            .collect();
        let w = WaveletMatrixU32::new(&values);
        let original = bytes(&w);
        let opened = WaveletMatrixU32::from_image(&Image::copy_from(&original)).unwrap();
        assert_eq!(bytes(&opened), original);
        assert_eq!(opened.memory_bytes(), w.memory_bytes());
        let mut seen = std::collections::HashMap::<_, usize>::new();
        for (i, &x) in values.iter().enumerate() {
            let num = seen.entry(x).or_default();
            if !cfg!(miri) || i % 35 == 0 {
                assert_eq!(opened.get(i), Some(x));
                assert_eq!(opened.rank(x, i), *num);
                assert_eq!(opened.select(x, *num), Some(i));
            }
            *num += 1;
        }
        for trial in 0u64..if cfg!(miri) { 3 } else { 128 } {
            let pick = |offset| mix64(trial * 7 + offset) as usize % n;
            let (a, b) = (pick(0), pick(1));
            let range = a.min(b)..a.max(b) + 1;
            let (x, y) = (values[pick(2)], values[pick(3)]);
            let bounds = x.min(y)..=x.max(y);
            let mut sorted = values[range.clone()].to_vec();
            assert_eq!(
                opened.count(range.clone(), bounds.clone()),
                sorted.iter().filter(|v| bounds.contains(v)).count()
            );
            sorted.sort_unstable();
            for k in [0, sorted.len() / 2, sorted.len() - 1, sorted.len()] {
                assert_eq!(
                    opened.kth_smallest(range.clone(), k),
                    sorted.get(k).copied()
                );
            }
        }
    }
}

#[test]
fn timestamps_keep_ties_and_extreme_endpoints() {
    let times = [0, 0, 1, 7, 7, 11, u64::MAX - 1, u64::MAX, u64::MAX];
    let vals = [2, 0, u32::MAX, 4, 9, 12, 0, 36, 1];
    let s = TimeSeriesU32::from_sorted(&times, &vals);
    for (i, (&t, &v)) in times.iter().zip(&vals).enumerate() {
        assert_eq!(s.get(i), Some((t, v)));
    }
    assert_eq!(s.get(times.len()), None);
    assert_eq!(s.rows(..), 0..9);
    assert_eq!(s.rows(7..=7), 3..5);
    assert_eq!(s.rows((Excluded(7), Excluded(u64::MAX))), 5..7);
    assert_eq!(s.rows((Excluded(u64::MAX), Unbounded)), 9..9);
    assert_eq!(s.count(u64::MAX.., 0..=36), 2);
    assert_eq!(s.kth_smallest(..=u64::MAX, 8), Some(u32::MAX));
    assert_eq!(s.kth_smallest(..0, 0), None);
    let empty = TimeSeriesU32::from_sorted(&[], &[]);
    assert!(empty.is_empty());
    assert_eq!(empty.count(.., ..), 0);
    assert_eq!(empty.rows(..), 0..0);
}

#[test]
fn timestamp_queries_match_scan_after_bundle_drop() {
    let n = if cfg!(miri) { 20 } else { 8193 };
    let times: Vec<_> = (0..n)
        .map(|i| u64::MAX - ((n - 1 - i) / 5) as u64)
        .collect();
    let values: Vec<_> = (0..n).map(|i| (mix64(i as u64) % 3000) as u32).collect();
    let s = TimeSeriesU32::from_sorted(&times, &values);
    let mut file = Vec::new();
    let mut writer = BundleWriter::new(&mut file);
    writer.add("requests", &s).unwrap();
    writer.finish().unwrap();
    let loaded: TimeSeriesU32 = Bundle::open(&Image::copy_from(&file))
        .unwrap()
        .get("requests")
        .unwrap()
        .unwrap();
    drop(file);
    assert_eq!(loaded.memory_bytes(), s.memory_bytes());
    assert_eq!(loaded.rows(..times[0]), 0..0);
    assert_eq!(loaded.rows(times[0]..), 0..n);
    for trial in 0u64..if cfg!(miri) { 3 } else { 256 } {
        let a = times[mix64(trial) as usize % n];
        let b = times[mix64(trial + 74) as usize % n];
        let window = a..=b;
        let mut actual: Vec<_> = times
            .iter()
            .zip(&values)
            .filter_map(|(t, &v)| window.contains(t).then_some(v))
            .collect();
        assert_eq!(loaded.rows(window.clone()).len(), actual.len());
        assert_eq!(
            loaded.count(window.clone(), 500..1000),
            actual.iter().filter(|&&v| (500..1000).contains(&v)).count()
        );
        actual.sort_unstable();
        let k = actual.len() / 2;
        assert_eq!(loaded.kth_smallest(window, k), actual.get(k).copied());
    }
    let mut damaged = bytes(&s);
    assert_eq!(
        WaveletMatrixU32::from_image(&Image::copy_from(&damaged)).unwrap_err(),
        ImageError::WrongKind
    );
    damaged.pop();
    assert!(TimeSeriesU32::from_image(&Image::copy_from(&damaged)).is_err());
}

#[test]
#[should_panic]
fn descending_time_rejected() {
    TimeSeriesU32::from_sorted(&[2, 3, 2], &[0, 0, 0]);
}

#[test]
#[should_panic]
fn mismatched_lengths_rejected() {
    TimeSeriesU32::from_sorted(&[2], &[]);
}

#[test]
fn reject_mismatched_nested_lengths_before_querying() {
    // Swap in valid nested images of the same byte size but a different
    // number of rows. Opening checks geometry without scanning the payload.
    let mut matrix = bytes(&WaveletMatrixU32::new(&[0, 1, 1, 0]));
    let child = bytes(&mouklib::hybrid::HybridBitVec::from_words(&[0b110], 3));
    matrix[mouklib::image::IMAGE_ALIGN..].copy_from_slice(&child);
    assert_eq!(
        WaveletMatrixU32::from_image(&Image::copy_from(&matrix)).unwrap_err(),
        ImageError::BadHeader
    );

    let mut series = bytes(&TimeSeriesU32::from_sorted(&[0, 1, 2], &[4, 4, 4]));
    let short = bytes(&WaveletMatrixU32::new(&[4, 4]));
    let start = series.len() - short.len();
    series[start..].copy_from_slice(&short);
    assert_eq!(
        TimeSeriesU32::from_image(&Image::copy_from(&series)).unwrap_err(),
        ImageError::BadHeader
    );
}
