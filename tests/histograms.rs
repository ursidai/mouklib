use mouklib::analytics::{Histogram, Histogram32, HistogramBin, HistogramError::*, ThresholdCount};

#[test]
fn every_integer_edge_and_its_neighbors() {
    for scale in 0..=8 {
        let mut h = Histogram::geometric(scale, u64::MAX).unwrap();
        let edges = h.upper_bounds().to_vec();
        assert_eq!(&edges[..2], &[0, 1]);
        assert_eq!(edges.last(), Some(&u64::MAX));
        let r = 2f64.powf(1. / (1u32 << scale) as f64);
        let bound = (r - 1.) / (r + 1.);
        let mut expected = vec![0; edges.len()];
        for (i, &hi) in edges.iter().enumerate() {
            let lo = if i == 0 { 0 } else { edges[i - 1] + 1 };
            assert!(lo <= hi);
            let estimate = HistogramBin {
                lower: lo,
                upper: hi,
            }
            .estimate()
            .unwrap();
            for x in [lo, hi] {
                if x == 0 {
                    assert_eq!(estimate, 0.)
                } else {
                    assert!((estimate / x as f64 - 1.).abs() <= bound + 1e-15);
                }
            }
            for x in [hi.saturating_sub(1), hi, hi.saturating_add(1)] {
                h.add(x).unwrap();
                let j = edges.partition_point(|&b| b < x);
                expected[j] += 1;
                assert_eq!(h.counts()[j], expected[j]);
            }
        }
        assert_eq!(h.counts(), expected);
        for k in 0..64 {
            assert!(edges.binary_search(&(1 << k)).is_ok());
        }
    }
}

#[test]
fn layouts_validate_limits_and_clip_only_the_last_edge() {
    assert_eq!(Histogram::geometric(9, 1).unwrap_err(), InvalidScale);
    for xs in [&[][..], &[5, 5], &[9, 0]] {
        assert_eq!(Histogram::explicit(xs).unwrap_err(), InvalidBounds);
    }
    assert_eq!(
        Histogram::geometric_with_bounds(2, 5, &[6]).unwrap_err(),
        OutOfRange
    );
    for max in [0, 1, 2, 3, 10, 127, 1000, 65535, u64::MAX - 1] {
        let mut h = Histogram::geometric(4, max).unwrap();
        assert_eq!(h.upper_bounds().last(), Some(&max));
        assert_eq!(h.add(max + 1), Err(OutOfRange));
        assert_eq!(h.add_weighted(max + 1, 0), Err(OutOfRange));
        assert!(h.is_empty());
        assert_eq!(h.percentile(50), None);
        h.add(max).unwrap();
        assert_eq!(h.percentile(0).unwrap().upper, max);
        assert_eq!(h.percentile(101), None);
        assert_eq!(h.quantile_ratio(0, 0), None);
        assert_eq!(h.quantile_ratio(2, 1), None);
        h.clear();
        assert_eq!(h.count(), 0);
        assert!(h.counts().iter().all(|&x| x == 0));
    }
}

#[test]
fn cuts_refine_intervals_and_make_alerts_exact() {
    let mut raw = Vec::new();
    let cuts = [500_000, 500_000, 1, 0, 9, 999_999];
    let mut grid = Histogram32::geometric(5, 1_000_000).unwrap();
    let mut split = Histogram32::geometric_with_bounds(5, 1_000_000, &cuts).unwrap();
    let mut workers: Vec<_> = (0..8).map(|_| split.empty_like()).collect();
    for i in 0..10_000usize {
        let x = if i % 4 == 0 {
            500_000
        } else {
            (i as u64 * 71_341) % 1_000_001
        };
        raw.push(x);
        grid.add(x).unwrap();
        workers[i % 8].add(x).unwrap();
    }
    let mut direct = split.empty_like();
    for &v in &raw {
        direct.add(v).unwrap()
    }
    for worker in &workers {
        split.merge(worker).unwrap()
    }
    assert_eq!(split.counts(), direct.counts());
    raw.sort_unstable();
    for p in 0..=100 {
        let x = raw[(p as usize * 100).saturating_sub(1)];
        let b = split.percentile(p).unwrap();
        let g = grid.percentile(p).unwrap();
        assert!(g.lower <= b.lower && b.lower <= x && x <= b.upper && b.upper <= g.upper);
    }
    for cut in (0..=1_000_000).step_by(997).chain(cuts) {
        let exact = (raw.len() - raw.partition_point(|&x| x <= cut)) as u64;
        let bounds = split.count_above(cut);
        assert!(bounds.contains(&exact));
        if cuts.contains(&cut) {
            assert_eq!(bounds, exact..=exact)
        }
    }
    for worker in &workers {
        split.subtract(worker).unwrap()
    }
    assert!(split.is_empty());
    let mut many =
        Histogram::geometric_with_bounds(0, 70_000, &(0..70_000).collect::<Vec<_>>()).unwrap();
    many.add(69_999).unwrap();
    assert_eq!(many.count_above(69_998), 1..=1);
}

#[test]
fn counts_cover_all_weights_and_errors_are_atomic() {
    let mut h = Histogram::explicit(&[10, 100]).unwrap();
    assert_eq!(h.add_counts(&[1, 2, 3]), Err(IncompatibleBounds));
    h.add_counts(&[1, 0]).unwrap();
    assert_eq!(h.add_counts(&[1, u64::MAX]), Err(Overflow));
    assert_eq!(h.counts(), &[1, 0]);
    assert_eq!(h.percentile(0).unwrap().estimate(), None);
    h.add_weighted(11, u64::MAX - 1).unwrap();
    assert_eq!(h.count(), u64::MAX);
    assert_eq!(h.quantile_ratio(1, u64::MAX).unwrap().upper, 10);
    assert_eq!(h.quantile_ratio(2, u64::MAX).unwrap().lower, 11);
    assert_eq!(h.quantile_ratio(u64::MAX, u64::MAX).unwrap().upper, 100);
    assert_eq!(h.add(0), Err(Overflow));
    assert_eq!(h.merge(&h.clone()), Err(Overflow));
    let bad = Histogram::explicit(&[11, 100]).unwrap();
    assert_eq!(h.merge(&bad), Err(IncompatibleBounds));
    assert_eq!(h.subtract(&bad), Err(IncompatibleBounds));
    assert_eq!(h.counts(), &[1, u64::MAX - 1]);
    let mut small = Histogram32::explicit(&[1, 2]).unwrap();
    let max = u32::MAX as u64;
    small.add_counts(&[1, max]).unwrap();
    assert_eq!(small.add(2), Err(Overflow));
    assert_eq!(small.add_counts(&[1, 1]), Err(Overflow));
    let mut other = small.empty_like();
    other.add_counts(&[1, 1]).unwrap();
    assert_eq!(small.merge(&other), Err(Overflow));
    assert_eq!(other.subtract(&small), Err(Underflow));
    assert_eq!(other.counts(), &[1, 1]);
    assert_eq!(small.counts(), &[1, u32::MAX]);
    assert_eq!(small.count(), max + 1);
    small.subtract(&other).unwrap();
    small.merge(&other).unwrap();
    assert_eq!(small.counts(), &[1, u32::MAX]);
}

#[test]
fn strict_alert_handles_equality_empty_and_false_underflow() {
    let mut h = ThresholdCount::default();
    assert_eq!(h.exceeds(1, 100), None);
    let mut slow = h;
    slow.add(true).unwrap();
    for _ in 0..99 {
        h.add(false).unwrap()
    }
    h.merge(&slow).unwrap();
    assert_eq!(h.exceeds(1, 100), Some(false));
    h.add(true).unwrap();
    assert_eq!(h.exceeds(1, 100), Some(true));
    assert_eq!(h.exceeds(1, 0), None);
    assert_eq!(h.exceeds(2, 1), None);
    let mut fast = ThresholdCount::default();
    fast.add(false).unwrap();
    assert_eq!(slow.subtract(&fast), Err(Underflow));
    h.subtract(&slow).unwrap();
    assert_eq!((h.above(), h.count()), (1, 100));
    for _ in 0..63 {
        let old = slow;
        slow.merge(&old).unwrap()
    }
    let old = slow;
    assert_eq!(slow.merge(&old), Err(Overflow));
    assert_eq!(slow, old);
}
