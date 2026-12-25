//! Equal final memory and exactly the same stream for all sketches. Report
//! point error per observed key, so heavy hitters do not hide cold-key errors.
use crate::{Rng, median};
use mouklib::count_min::{AdaptiveCountMin, CountMinCu};
use mouklib::hash::mix64;
use std::hint::black_box;
use std::time::Instant;

const BUDGET: usize = 256 * 1024;
const EVENTS: usize = 1 << 22;
const KEYS: usize = 1 << 16;

fn report(name: &str, truth: &[u64], times: Vec<f64>, estimate: impl Fn(u64) -> u64) {
    let mut errors = Vec::new();
    for (key, &actual) in truth.iter().enumerate() {
        if actual != 0 {
            let value = estimate(mix64(key as u64));
            assert!(value >= actual && value <= EVENTS as u64);
            errors.push(value - actual);
        }
    }
    errors.sort_unstable();
    let mean = errors.iter().sum::<u64>() as f64 / errors.len() as f64;
    let p99 = errors[(errors.len() * 99).div_ceil(100) - 1];
    let max = errors.last().unwrap();
    println!(
        "{name:>16} | {mean:>8.3} mean | {p99:>6} p99 | {max:>7} max | {:.2} ns/update",
        median(times)
    );
}

fn trial(name: &str, mut key: impl FnMut(&mut Rng, usize) -> usize) {
    let mut rng = Rng(71);
    let mut truth = vec![0; KEYS];
    let stream: Vec<_> = (0..EVENTS)
        .map(|i| {
            let k = key(&mut rng, i);
            truth[k] += 1;
            mix64(k as u64)
        })
        .collect();
    println!("\n## {name}, {EVENTS} updates, {BUDGET} final bytes");
    let mut baseline = CountMinCu::new(4, BUDGET / 32);
    let mut fixed = AdaptiveCountMin::with_budget(BUDGET);
    let mut growing = AdaptiveCountMin::growing(BUDGET / 16, BUDGET, 1 << 15);
    let mut times: [Vec<f64>; 3] = Default::default();
    for round in 0..=9 {
        baseline.clear();
        fixed.clear();
        growing.clear();
        for j in 0..3 {
            let method = (j + round) % 3;
            let start = Instant::now();
            match method {
                0 => {
                    for &hash in black_box(&stream) {
                        baseline.add_hash(hash, 1);
                    }
                    black_box(&baseline);
                }
                1 => {
                    for &hash in black_box(&stream) {
                        fixed.add_hash(hash, 1);
                    }
                    black_box(&fixed);
                }
                _ => {
                    for &hash in black_box(&stream) {
                        growing.add_hash(hash, 1);
                    }
                    black_box(&growing);
                }
            }
            let elapsed = start.elapsed().as_secs_f64() * 1e9 / EVENTS as f64;
            if round != 0 {
                times[method].push(elapsed);
            }
        }
    }
    assert_eq!(baseline.memory_bytes(), BUDGET);
    assert_eq!(fixed.memory_bytes(), BUDGET);
    assert_eq!(growing.memory_bytes(), BUDGET);
    let [a, b, c] = times;
    report("CountMinCu", &truth, a, |h| baseline.estimate_hash(h));
    report("Adaptive fixed", &truth, b, |h| fixed.estimate_hash(h));
    report("Adaptive growing", &truth, c, |h| growing.estimate_hash(h));
}

pub fn run() {
    // In each of eight phases a different set of 64 keys gets 80% of traffic.
    trial("Shifting skew", |rng, i| {
        if rng.below(5) == 0 {
            rng.below(KEYS as u64) as usize
        } else {
            (i / (EVENTS / 8)) * 64 + rng.below(64) as usize
        }
    });
    trial("Uniform", |rng, _| rng.below(KEYS as u64) as usize);
    // Almost every key overflows its short counter.
    trial("Hot working set", |rng, _| rng.below(8192) as usize);
}
