use mouklib::count_min::{AdaptiveCountMin, CountMinCu};
use mouklib::hash::mix64;

#[test]
fn same_as_four_times_wider_count_min_before_promotion() {
    let mut packed = AdaptiveCountMin::with_budget(1536);
    let mut regular = CountMinCu::new(4, 128);
    assert_eq!(packed.memory_bytes(), 1024);
    for i in 0..if cfg!(miri) { 100 } else { 4000 } {
        let key = mix64(i);
        packed.add_hash(key, 1);
        regular.add_hash(key, 1);
        assert_eq!(packed.estimate_hash(key), regular.estimate_hash(key));
        assert!(packed.estimate_hash(key) < 255);
    }
    assert_eq!(packed.total_weight(), regular.total_weight());
}

#[test]
fn promotion_shares_only_between_hot_lanes() {
    let mut sketch = AdaptiveCountMin::with_budget(256);
    // Step one puts these keys in lanes four apart in all four rows.
    sketch.add_hash(0, 254);
    sketch.add_hash(4, 1000);
    assert_eq!(sketch.estimate_hash(0), 254);
    sketch.add_hash(0, 1);
    assert_eq!(sketch.estimate_hash(0), 1000);
    assert_eq!(sketch.estimate_hash(4), 1000);
    assert_eq!(sketch.estimate_hash(8), 0);
    sketch.add_hash(0, u64::MAX);
    sketch.add_hash(0, 1);
    assert_eq!(sketch.estimate_hash(0), u64::MAX);
    assert_eq!(sketch.total_weight(), u64::MAX);
    sketch.clear();
    assert_eq!(sketch.estimate_hash(4), 0);
    assert_eq!(sketch.total_weight(), 0);
}

#[test]
fn growth_copies_history_and_separates_new_updates() {
    let mut sketch = AdaptiveCountMin::growing(256, 1024, 4);
    sketch.add_hash(0, 3);
    assert_eq!(sketch.estimate_hash(32), 3);
    sketch.add_hash(32, 0);
    assert_eq!(sketch.memory_bytes(), 256);
    sketch.add_hash(32, 1);
    assert_eq!(sketch.memory_bytes(), 512);
    assert_eq!(sketch.estimate_hash(0), 3);
    assert_eq!(sketch.estimate_hash(32), 4);
    sketch.add_hash(32, 12);
    assert_eq!(sketch.memory_bytes(), 1024);
    assert_eq!(sketch.estimate_hash(32), 16);
    assert_eq!(sketch.estimate_hash(96), 4);
    sketch.add_hash(32, u64::MAX);
    assert_eq!(sketch.memory_bytes(), 1024);
    sketch.clear();
    assert_eq!(sketch.memory_bytes(), 256);
    sketch.add("hello", 20);
    assert_eq!(sketch.memory_bytes(), 1024);
    assert_eq!(sketch.estimate("hello"), 20);
}

#[test]
fn threshold_overflow_and_skipped_sizes() {
    let mut sketch = AdaptiveCountMin::growing(256, 4096, u64::MAX / 2);
    sketch.add_hash(0, u64::MAX);
    sketch.add_hash(0, 1);
    assert_eq!(sketch.memory_bytes(), 512);
    let mut sketch = AdaptiveCountMin::growing(256, 4500, 1);
    sketch.add_hash(u64::MAX, u64::MAX);
    assert_eq!(sketch.memory_bytes(), 4096);
    assert_eq!(sketch.estimate_hash(u64::MAX), u64::MAX);
}

#[test]
fn estimates_bound_exact_weights_after_resizing() {
    let mut sketch = AdaptiveCountMin::growing(256, 65536, 1000);
    let mut truth = [0u64; 401];
    let mut prior = truth;
    for round in 0..if cfg!(miri) { 3 } else { 200 } {
        for i in 0..200 {
            let x = mix64(200 * round + i);
            let id = x as usize % truth.len();
            let weight = if id.is_multiple_of(23) {
                x >> 48
            } else {
                x % 7
            };
            truth[id] += weight;
            sketch.add_hash(mix64(id as u64), weight);
        }
        assert_eq!(sketch.total_weight(), truth.iter().sum::<u64>());
        assert!(sketch.memory_bytes() <= 65536);
        for (id, &count) in truth.iter().enumerate() {
            let estimate = sketch.estimate_hash(mix64(id as u64));
            assert!((count.max(prior[id])..=sketch.total_weight()).contains(&estimate));
            prior[id] = estimate;
        }
    }
}

#[test]
fn rejects_inconsistent_budgets_and_schedules() {
    for (start, limit, threshold) in [(255, 512, 8), (512, 256, 8), (256, 512, 0)] {
        assert!(
            std::panic::catch_unwind(|| { AdaptiveCountMin::growing(start, limit, threshold) })
                .is_err()
        );
    }
}
