//! The work of `../main.blood`, done by the Rust crate.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::hint::black_box;
use std::time::Instant;

use mouklib::alias_table::AliasTable;
use mouklib::elias_fano::EliasFano;
use mouklib::exp_histogram::ExponentialHistogram;
use mouklib::hash::{hash_bytes_seeded, hash_u64_seeded, mix64};
use mouklib::reconcile::{RatelessDecoder, RatelessEncoder};
use mouklib::timing_wheel::TimingWheel;
use mouklib::uddsketch::UddSketch;

const N: u64 = 1_000_000;
const QUERIES: u64 = 100_000;
const ROUNDS: u64 = 15;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
}

fn time(name: &str, ops: u64, mut f: impl FnMut() -> u64) {
    if !name.contains(&std::env::args().nth(1).unwrap_or_default()) {
        return;
    }
    let best = (0..ROUNDS)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed().as_nanos()
        })
        .min();
    println!("{name}\t{:.2}", best.unwrap() as f64 / ops as f64);
}

fn main() {
    let mut rng = Rng(42);
    let mut x = 0;
    let xs: Vec<u64> = (0..N)
        .map(|_| {
            x += rng.next() % 64;
            x
        })
        .collect();
    let at: Vec<u64> = (0..QUERIES).map(|_| rng.next() % N).collect();
    let qs: Vec<u64> = (0..QUERIES).map(|_| rng.next() % x).collect();
    let ef = EliasFano::from_sorted(&xs);

    time("elias_fano/build", N, || EliasFano::from_sorted(&xs).len() as u64);
    time("elias_fano/get", QUERIES, || at.iter().fold(0, |s, &i| s.wrapping_add(ef.get(i as usize).unwrap_or(0))));
    time("elias_fano/next_geq", QUERIES, || {
        qs.iter().fold(0, |s, &q| s.wrapping_add(ef.next_geq(q).map_or(0, |(i, _)| i as u64)))
    });
    time("elias_fano/iterate", N, || ef.iter().fold(0, |s, x| s.wrapping_add(x)));
    time("list/partition_point", QUERIES, || {
        qs.iter().fold(0, |s, &q| s.wrapping_add(xs.partition_point(|&x| x < q) as u64))
    });

    let data: Vec<u8> = (0..65_536).map(|_| rng.next() as u8).collect();
    time("hash/u64", N, || (0..N).fold(0, |h, i| h ^ hash_u64_seeded(i, 7)));
    for size in [8, 32, 64, 256, 4096] {
        let last = data.len() - size;
        time(&format!("hash/{size}"), QUERIES, || {
            (0..QUERIES).fold(0, |h, i| {
                let from = (i as usize * 64) % last;
                h ^ hash_bytes_seeded(&data[from..from + size], i)
            })
        });
    }
    more(&mut rng);
}

const EVENTS: u64 = 100_000;

fn more(rng: &mut Rng) {
    let delays: Vec<u64> =
        (0..EVENTS).map(|i| 1 + rng.next() % (if i % 10 == 0 { 100_000 } else { 200 })).collect();
    time("timing_wheel/push+take", EVENTS, || {
        let (mut w, mut out, mut sum) = (TimingWheel::new(0), Vec::new(), 0);
        for i in 0..EVENTS {
            w.push(i / 8 + delays[i as usize], i);
            if i % 8 == 7 {
                out.clear();
                w.take_upto(i / 8, &mut out);
                sum += out.len();
            }
        }
        out.clear();
        w.take_upto(1_000_000, &mut out);
        (sum + out.len()) as u64
    });
    time("binary_heap/push+take", EVENTS, || {
        let (mut h, mut sum) = (BinaryHeap::new(), 0);
        for i in 0..EVENTS {
            h.push(Reverse((i / 8 + delays[i as usize], i)));
            if i % 8 == 7 {
                while h.peek().is_some_and(|e| e.0.0 <= i / 8) {
                    h.pop();
                    sum += 1;
                }
            }
        }
        while h.pop().is_some() {
            sum += 1;
        }
        sum
    });

    let weights: Vec<u64> = (0..EVENTS).map(|_| rng.next() % 1000).collect();
    time("exp_histogram/add 1", EVENTS, || {
        let mut h = ExponentialHistogram::new(10_000, 0.01);
        (0..EVENTS).for_each(|i| h.add(i));
        h.query_bounds(EVENTS).0
    });
    time("exp_histogram/add weight", EVENTS, || {
        let mut h = ExponentialHistogram::new(10_000, 0.01);
        (0..EVENTS).for_each(|i| h.add_weighted(i, weights[i as usize]));
        h.query_bounds(EVENTS).0
    });
    let mut hist = ExponentialHistogram::new(10_000, 0.01);
    (0..EVENTS).for_each(|i| hist.add_weighted(i, weights[i as usize]));
    time("exp_histogram/query", EVENTS, || {
        (0..EVENTS).fold(0u64, |s, _| s.wrapping_add(black_box(hist.query_bounds(EVENTS).0)))
    });

    let values: Vec<f64> = (0..EVENTS).map(|_| (1 + rng.next() % 1_000_000) as f64 / 1000.0).collect();
    time("uddsketch/add", EVENTS, || {
        let mut s = UddSketch::new(0.01, 256);
        values.iter().for_each(|&x| s.add(x));
        s.count()
    });

    let shares: Vec<f64> = (0..4096).map(|i| 1.0 / (i + 1) as f64).collect();
    let mut total = 0.0;
    let sums: Vec<f64> = shares
        .iter()
        .map(|x| {
            total += x;
            total
        })
        .collect();
    let picks: Vec<u64> = (0..EVENTS).map(|_| rng.next()).collect();
    time("alias_table/build", 4096, || AliasTable::from_weights(&shares).len() as u64);
    let table = AliasTable::from_weights(&shares);
    time("alias_table/sample", EVENTS, || picks.iter().map(|&r| table.sample_u64(r) as u64).sum());
    time("cumulative/sample", EVENTS, || {
        picks
            .iter()
            .map(|&r| {
                let at = r as f64 / 18_446_744_073_709_551_616.0 * total;
                sums.partition_point(|&x| x <= at) as u64
            })
            .sum()
    });

    time("reconcile/encode 10k, 300 symbols", 300, || {
        let mut e = RatelessEncoder::from_iter(0..10_000u64);
        (0..300).fold(0, |h, _| h ^ e.next_symbol().hash_xor)
    });
    time("reconcile/10k vs 10k, 200 differ", 1, || {
        let mut e = RatelessEncoder::from_iter(0..10_000u64);
        let mut d = RatelessDecoder::from_iter(100..10_100u64);
        while !d.add_remote_symbol(e.next_symbol()) {}
        d.received_symbols() as u64
    });
}
