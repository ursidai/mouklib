//! Mapped images, `StrataBitmap`, `ProllyStore`, and `MicroBatcher` against the best crates for each job.
//!
//! Run all sections, or name the ones to run: `cargo run --release -- bitmap postings`.
//! Every section checks that all contestants return the same answers.

mod batch;
mod bitmap;
mod dictionary;
mod frequency;
mod frozen;
mod hybrid;
mod index;
mod merge;
mod store;
mod wavelet;

use std::hint::black_box;
use std::path::PathBuf;
use std::time::{Duration, Instant};

/// SplitMix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        ((self.next_u64() as u128 * n as u128) >> 64) as u64
    }
}

/// The fastest of many runs of `f` in nanoseconds, and its result. At least 5 runs and 40 ms.
pub fn best<T>(mut f: impl FnMut() -> T) -> (f64, T) {
    let start = Instant::now();
    let mut min = Duration::MAX;
    let mut runs = 0;
    loop {
        let t = Instant::now();
        let out = black_box(f());
        min = min.min(t.elapsed());
        runs += 1;
        if runs >= 5 && start.elapsed() > Duration::from_millis(40) {
            return (min.as_nanos() as f64, out);
        }
    }
}

pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A directory that is removed when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("mouklib-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn main() {
    let args: Vec<String> = std::env::args()
        .skip(1)
        .filter(|a| !a.starts_with('-'))
        .collect();
    if let [first, rest @ ..] = &args[..]
        && first == index::ROW
    {
        return index::row_process(rest);
    }
    let sections: [(&str, fn()); 12] = [
        ("bitmap", bitmap::operations),
        ("postings", bitmap::postings),
        ("index", index::run),
        ("store", store::run),
        ("merge", merge::run),
        ("batch", batch::run),
        ("frozen", frozen::run),
        ("mphf", frozen::mphf),
        ("hybrid", hybrid::run),
        ("frequency", frequency::run),
        ("wavelet", wavelet::run),
        ("dictionary", dictionary::run),
    ];
    for (name, run) in sections {
        if args.is_empty() || args.iter().any(|a| a == name) {
            run();
        }
    }
}
