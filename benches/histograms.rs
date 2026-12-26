//! Run with cargo bench --bench histograms. Each method consumes the same
//! traces. The oracle, validation, group allocation and printing are untimed.
use mouklib::analytics::{Histogram, Histogram32, ThresholdCount, UddSketch};
use std::{hint::black_box, mem::size_of_val, time::Instant};

const CUT: u64 = 500_000;
const N: usize = 50_000;
const MAX: u64 = 1 << 24;
const TRIALS: usize = 96;
fn random(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
fn samples(seed: &mut u64) -> Vec<u64> {
    (0..N)
        .map(|_| {
            let u = (random(seed) >> 11) as f64 / (1u64 << 53) as f64;
            // Log-normal service times with a slower secondary population.
            let v = (random(seed) >> 11) as f64 / (1u64 << 53) as f64;
            let z = (-2. * (1. - u).ln()).sqrt() * (std::f64::consts::TAU * v).cos();
            let base = if random(seed) % 100 < 3 {
                400_000.
            } else {
                8_000.
            };
            (base * (0.95 * z).exp()).round().clamp(1., MAX as f64) as u64
        })
        .collect()
}

trait Summary: Sized {
    fn empty(&self) -> Self;
    fn record(&mut self, x: u64);
    fn combine(&mut self, other: &Self);
    fn p99(&self) -> f64;
    fn state(&self) -> Option<usize> {
        None
    }
}
macro_rules! histogram {
    ($t:ty) => {
        impl Summary for $t {
            fn empty(&self) -> Self {
                self.empty_like()
            }
            fn record(&mut self, x: u64) {
                self.add(x).unwrap()
            }
            fn combine(&mut self, other: &Self) {
                self.merge(other).unwrap()
            }
            fn p99(&self) -> f64 {
                self.percentile(99).unwrap().estimate().unwrap()
            }
            fn state(&self) -> Option<usize> {
                Some(size_of_val(self) + size_of_val(self.counts()))
            }
        }
    };
}
histogram!(Histogram);
histogram!(Histogram32);
impl Summary for UddSketch {
    fn empty(&self) -> Self {
        Self::new(0.01, 1024)
    }
    fn record(&mut self, x: u64) {
        self.add(x as f64)
    }
    fn combine(&mut self, other: &Self) {
        self.merge(other)
    }
    fn p99(&self) -> f64 {
        self.quantile(0.99)
    }
}

fn ns(start: Instant, n: usize) -> f64 {
    start.elapsed().as_secs_f64() * 1e9 / n as f64
}
fn percentile(xs: &mut [f64], p: usize) -> f64 {
    xs.sort_unstable_by(f64::total_cmp);
    xs[(xs.len() * p).div_ceil(100) - 1]
}
#[derive(Default)]
struct Report {
    build: Vec<f64>,
    query: Vec<f64>,
    merge: Vec<f64>,
    errors: Vec<f64>,
    merged_errors: Vec<f64>,
}

fn run<T: Summary>(template: &T, row: &mut Report, x: &[u64], truth: f64) {
    let mut hist = template.empty();
    let start = Instant::now();
    for &v in black_box(x) {
        hist.record(v)
    }
    black_box(&hist);
    row.build.push(ns(start, N));
    let estimate = hist.p99();
    let start = Instant::now();
    for _ in 0..128 {
        black_box(black_box(&hist).p99());
    }
    row.query.push(ns(start, 128));
    let mut shards: [T; 8] = std::array::from_fn(|_| template.empty());
    for (shard, part) in shards.iter_mut().zip(x.as_chunks::<{ N / 8 }>().0) {
        for &v in part {
            shard.record(v)
        }
    }
    let mut merged = template.empty();
    let start = Instant::now();
    for shard in &shards {
        merged.combine(black_box(shard))
    }
    black_box(&merged);
    row.merge.push(ns(start, 1));
    let after = merged.p99();
    if hist.state().is_some() {
        assert_eq!(estimate, after)
    }
    row.errors.push(100. * (estimate / truth - 1.).abs());
    row.merged_errors.push(100. * (after / truth - 1.).abs());
}

// 100% coverage of all 81 near-threshold observations and both base rates.
// No assumed within-bucket distribution.
fn decisions(mut h: Histogram32) -> usize {
    let mut unknown = 0;
    for near in 460..=540 {
        for slow in 1..=2 {
            h.clear();
            h.add_weighted(100_000, 199 - slow).unwrap();
            h.add_weighted(900_000, slow).unwrap();
            h.add(near * 1000).unwrap();
            let band = h.count_above(CUT);
            let actual = slow + u64::from(near > 500);
            assert!(band.contains(&actual));
            unknown += usize::from(*band.start() <= 2 && *band.end() > 2);
        }
    }
    unknown
}

fn many<T>(
    template: impl Fn() -> T,
    f: impl Fn(&mut T, u64),
    trace: &[(usize, u64)],
    groups: usize,
) -> f64 {
    let mut h: Vec<_> = (0..groups).map(|_| template()).collect();
    let start = Instant::now();
    for &(i, x) in black_box(trace) {
        f(&mut h[i], x)
    }
    black_box(&h);
    ns(start, trace.len())
}

fn main() {
    let g3 = Histogram32::geometric(3, MAX).unwrap();
    let g5 = Histogram32::geometric(5, MAX).unwrap();
    let g6 = Histogram32::geometric(6, MAX).unwrap();
    let split = Histogram32::geometric_with_bounds(6, MAX, &[CUT]).unwrap();
    let wide = Histogram::geometric(6, MAX).unwrap();
    let g8 = Histogram32::geometric(8, MAX).unwrap();
    let udd = UddSketch::new(0.01, 1024);
    let labels = [
        "grid3",
        "grid5",
        "grid6",
        "grid6_cut",
        "grid6_u64",
        "grid8",
        "udd1024",
    ];
    let states = [
        g3.state(),
        g5.state(),
        g6.state(),
        split.state(),
        wide.state(),
        g8.state(),
        udd.state(),
    ];
    let mut rows: [Report; 7] = std::array::from_fn(|_| Report::default());
    for trial in 0..TRIALS {
        let x = samples(&mut (12345 + trial as u64));
        let mut sorted = x.clone();
        sorted.sort_unstable();
        let truth = sorted[N - N / 100 - 1];
        for offset in 0..labels.len() {
            let i = (trial + offset) % labels.len();
            let row = &mut rows[i];
            match i {
                0 => run(&g3, row, &x, truth as f64),
                1 => run(&g5, row, &x, truth as f64),
                2 => run(&g6, row, &x, truth as f64),
                3 => run(&split, row, &x, truth as f64),
                4 => run(&wide, row, &x, truth as f64),
                5 => run(&g8, row, &x, truth as f64),
                _ => run(&udd, row, &x, truth as f64),
            }
        }
    }
    println!(
        "method,state_B,add_ns,p99_ns,merge8_ns,p95_error_pct,max_error_pct,merged_p95_error_pct"
    );
    for ((label, state), r) in labels.iter().zip(states).zip(&mut rows) {
        println!(
            "{label},{},{:.3},{:.2},{:.2},{:.5},{:.5},{:.5}",
            state.map(|b| b.to_string()).unwrap_or_default(),
            percentile(&mut r.build, 50),
            percentile(&mut r.query, 50),
            percentile(&mut r.merge, 50),
            percentile(&mut r.errors, 95),
            percentile(&mut r.errors, 100),
            percentile(&mut r.merged_errors, 95)
        );
    }
    let explicit = Histogram32::explicit(&[CUT, MAX]).unwrap();
    for (name, h) in [
        ("scale3", &g3),
        ("scale5", &g5),
        ("scale6", &g6),
        ("scale6_cut", &split),
        ("scale8", &g8),
        ("explicit", &explicit),
    ] {
        println!(
            "{name} unknown decisions out of 162: {}",
            decisions(h.empty_like())
        );
    }
    let groups = 8192;
    let mut timings: [Vec<f64>; 7] = Default::default();
    for trial in 0..14 {
        let mut seed = 99 + trial as u64;
        let mut ids: Vec<_> = (0..groups).collect();
        let mut trace = Vec::with_capacity(128 * groups);
        let mut input = Vec::new();
        for _ in 0..128 {
            for j in (1..groups).rev() {
                ids.swap(j, random(&mut seed) as usize % (j + 1))
            }
            for &i in &ids {
                if input.is_empty() {
                    input = samples(&mut seed)
                }
                trace.push((i, input.pop().unwrap()));
            }
        }
        for j in 0..timings.len() {
            let i = (trial + j) % timings.len();
            let t = match i {
                0 => many(
                    ThresholdCount::default,
                    |h, v| h.add(v > CUT).unwrap(),
                    &trace,
                    groups,
                ),
                1 => many(|| explicit.empty(), Summary::record, &trace, groups),
                2 => many(|| g5.empty(), Summary::record, &trace, groups),
                3 => many(|| split.empty(), Summary::record, &trace, groups),
                4 => many(|| wide.empty(), Summary::record, &trace, groups),
                5 => many(|| g6.empty(), Summary::record, &trace, groups),
                _ => many(|| udd.empty(), Summary::record, &trace, groups),
            };
            timings[i].push(t);
        }
    }
    for (name, t) in [
        "threshold",
        "explicit",
        "grid5",
        "grid6_cut",
        "grid6_u64",
        "grid6",
        "udd1024",
    ]
    .iter()
    .zip(&mut timings)
    {
        println!(
            "{name} ns/update at {groups} groups: {:.3}",
            percentile(t, 50)
        );
    }
}
