//! The work of `../main.blood`, done by the Rust crate.

use std::hint::black_box;
use std::time::Instant;

use mouklib::elias_fano::EliasFano;
use mouklib::hash::{hash_bytes_seeded, hash_u64_seeded, mix64};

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
}
