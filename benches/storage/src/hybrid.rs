//! Compare the same positional queries on a hybrid mask, indexed plain
//! words and a sorted list of one positions. All results are checked.
use crate::{Rng, median};
use mem_dbg::{MemSize, SizeFlags};
use mouklib::elias_fano::EliasFano;
use mouklib::hybrid::HybridBitVec;
use std::hint::black_box;
use std::time::Instant;
use sux::bits::BitVec;
use sux::rank_sel::{Rank9, Select9};
use sux::traits::{Rank, Select};

const BITS: usize = 1 << 24;
const QUERIES: usize = 100_000;

type Method<'a> = (&'a str, usize, &'a dyn Fn(&[usize], &mut [usize]));

fn scalar(f: impl Fn(usize) -> usize) -> impl Fn(&[usize], &mut [usize]) {
    move |queries, out| {
        for (&q, dest) in queries.iter().zip(out) {
            *dest = f(q);
        }
    }
}

fn measure(op: &str, limit: usize, answer: impl Fn(usize) -> usize, methods: &[Method<'_>]) {
    let mut rng = Rng(42);
    let mut times = vec![Vec::new(); methods.len()];
    let mut out = vec![0; QUERIES];
    for round in 0..=9 {
        let queries: Vec<_> = (0..QUERIES)
            .map(|_| rng.below(limit as u64) as usize)
            .collect();
        let expected: Vec<_> = queries.iter().copied().map(&answer).collect();
        for j in 0..methods.len() {
            let i = (round + j) % methods.len();
            let (name, _, query) = methods[i];
            out.fill(usize::MAX);
            let start = Instant::now();
            query(black_box(&queries), black_box(&mut out));
            let elapsed = start.elapsed().as_secs_f64() * 1e9 / QUERIES as f64;
            assert_eq!(out, expected, "{op} {name}");
            if round != 0 {
                times[i].push(elapsed);
            }
        }
    }
    for ((name, bytes, _), times) in methods.iter().zip(times) {
        println!(
            "{op} | {name:<15} | {bytes:>8} bytes | {:.2} ns",
            median(times)
        );
    }
}

fn compare(name: &str, words: &[u64]) {
    let mut plain = BitVec::<Vec<u64>>::new(BITS);
    plain.as_mut().copy_from_slice(words);
    let plain = Select9::new(Rank9::new(plain));
    let plain_bytes = plain.mem_size(SizeFlags::empty()) - size_of_val(&plain);
    let bits = HybridBitVec::from_words(words, BITS);
    let mut positions = Vec::with_capacity(bits.count_ones());
    for (i, &w) in words.iter().enumerate() {
        let mut w = w;
        while w != 0 {
            positions.push((64 * i) as u64 + w.trailing_zeros() as u64);
            w &= w - 1;
        }
    }
    let ef = EliasFano::from_sorted(&positions);
    println!("\n## {name}, {} ones in {BITS} bits", positions.len());
    measure(
        "rank1",
        BITS,
        |i| positions.partition_point(|&p| p < i as u64),
        &[
            (
                "HybridBitVec",
                bits.memory_bytes(),
                &scalar(|i| bits.rank1(i)),
            ),
            ("Rank9 + Select9", plain_bytes, &scalar(|i| plain.rank(i))),
            (
                "EliasFano",
                ef.memory_bytes(),
                &scalar(|i| ef.next_geq(i as u64).map_or(ef.len(), |p| p.0)),
            ),
        ],
    );
    measure(
        "select1",
        positions.len(),
        |k| positions[k] as usize,
        &[
            (
                "HybridBitVec",
                bits.memory_bytes(),
                &scalar(|k| bits.select1(k).unwrap()),
            ),
            (
                "Rank9 + Select9",
                plain_bytes,
                &scalar(|k| plain.select(k).unwrap()),
            ),
            (
                "EliasFano",
                ef.memory_bytes(),
                &scalar(|k| ef.get(k).unwrap() as usize),
            ),
        ],
    );
}

pub fn run() {
    let mut rng = Rng(3);
    let mut words = vec![0u64; BITS / 64];
    for w in &mut words {
        *w = rng.next_u64()
            & rng.next_u64()
            & rng.next_u64()
            & rng.next_u64()
            & rng.next_u64()
            & rng.next_u64()
            & rng.next_u64()
            & rng.next_u64();
    }
    compare("Sparse", &words);
    for (i, w) in words.iter_mut().enumerate() {
        *w = if i / 64 % 2 == 0 { 0 } else { !0 };
    }
    compare("4096-bit runs", &words);
    for (i, w) in words.iter_mut().enumerate() {
        *w = match i / 64 % 4 {
            0 => 0,
            1 => !0,
            2 => 1 << rng.below(64),
            _ => rng.next_u64(),
        };
    }
    compare("Mixed pages", &words);
    words.iter_mut().for_each(|w| *w = rng.next_u64());
    compare("Random", &words);
}
