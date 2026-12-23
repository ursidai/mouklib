//! Test vectors for the Blood port in `blood/`: answers of this crate that the port must reproduce.
//!
//! The test fails if the committed file is out of date. To rewrite it:
//! `BLESS=1 cargo test --test blood_vectors`

use std::fmt::Write;

use mouklib::alias_table::AliasTable;
use mouklib::elias_fano::EliasFano;
use mouklib::exp_histogram::ExponentialHistogram;
use mouklib::hash::{hash_bytes_seeded, hash_u64_seeded, mix64};
use mouklib::image::Mappable;
use mouklib::reconcile::{RatelessDecoder, RatelessEncoder, RatelessSymbol};
use mouklib::timing_wheel::TimingWheel;
use mouklib::uddsketch::UddSketch;

/// SplitMix64, as in `blood/testing_tests.blood`.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.0)
    }
}

/// Folds answers into one word, in order.
struct Digest(u64);

impl Digest {
    fn add(&mut self, x: u64) {
        self.0 = mix64(self.0.rotate_left(5) ^ x ^ 1);
    }
}

/// `n` sorted values whose gaps are below `bound`.
fn sorted(seed: u64, n: u64, bound: u64) -> Vec<u64> {
    let (mut rng, mut x) = (Rng(seed), 0);
    (0..n)
        .map(|_| {
            x += rng.next() % bound;
            x
        })
        .collect()
}

fn hash_vectors(out: &mut String) {
    let mut rng = Rng(1);
    let data: Vec<u8> = (0..300).map(|_| rng.next() as u8).collect();
    writeln!(out, "/// `hash_bytes_seeded` of the first `i` bytes drawn from `Rng {{ 1 }}`, with seed `i * i`.").unwrap();
    writeln!(out, "pub const VEC_HASH_BYTES: [u64; 300] = [").unwrap();
    for i in 0..300u64 {
        writeln!(out, "    {:#018x},", hash_bytes_seeded(&data[..i as usize], i * i)).unwrap();
    }
    writeln!(out, "]").unwrap();
    let mut d = Digest(0);
    for _ in 0..1000 {
        let (x, seed) = (rng.next(), rng.next());
        d.add(hash_u64_seeded(x, seed));
    }
    writeln!(out, "pub const VEC_HASH_U64: u64 = {:#018x}", d.0).unwrap();
}

fn elias_fano_answers(xs: &[u64]) -> [u64; 4] {
    let ef = EliasFano::from_sorted(xs);
    let mut image = Vec::new();
    ef.write_image(&mut image).unwrap();
    let mut gets = Digest(0);
    for i in 0..ef.len() {
        gets.add(ef.get(i).unwrap());
    }
    let mut found = Digest(0);
    let mut look = |q: u64| {
        let (i, x) = ef.next_geq(q).map_or((u64::MAX, u64::MAX), |(i, x)| (i as u64, x));
        found.add(i);
        found.add(x);
    };
    for &x in xs {
        look(x.wrapping_sub(1));
        look(x);
        look(x.wrapping_add(1));
    }
    let mut rng = Rng(9);
    for _ in 0..500 {
        look(rng.next() % xs.last().map_or(1, |&m| m.max(1)));
    }
    [image.len() as u64, hash_bytes_seeded(&image, 0), gets.0, found.0]
}

fn elias_fano_vectors(out: &mut String) {
    // Seed, length and bound of the gaps.
    let cases = [
        (1, 0, 1), (2, 1, 100), (3, 64, 1), (4, 255, 3), (5, 256, 64), (6, 257, 1000), (7, 5000, 1),
        (8, 5000, 2), (9, 5000, 77), (10, 5000, 1 << 40), (11, 60, 1 << 58), (12, 3, 1 << 62), (13, 1000, 1 << 54),
    ];
    writeln!(out, "/// Seed, length, bound of gaps; image length, image hash, digest of `get`, digest of `next_geq`.").unwrap();
    writeln!(out, "pub const VEC_ELIAS_FANO: [[u64; 7]; {}] = [", cases.len()).unwrap();
    for (seed, n, bound) in cases {
        let [len, image, gets, found] = elias_fano_answers(&sorted(seed, n, bound));
        writeln!(out, "    [{seed}, {n}, {bound}, {len}, {image:#x}, {gets:#x}, {found:#x}],").unwrap();
    }
    writeln!(out, "]").unwrap();

    let mut image = Vec::new();
    EliasFano::from_sorted(&[5, 10, 42, 100, 1_000]).write_image(&mut image).unwrap();
    writeln!(out, "/// The image of `[5, 10, 42, 100, 1_000]`.").unwrap();
    writeln!(out, "pub const VEC_ELIAS_FANO_IMAGE: [u8; {}] = [", image.len()).unwrap();
    for line in image.chunks(16) {
        let line: Vec<String> = line.iter().map(|b| b.to_string()).collect();
        writeln!(out, "    {},", line.join(", ")).unwrap();
    }
    writeln!(out, "]").unwrap();
}

/// Seed, number of steps, and digest of everything that the wheel answers.
fn timing_wheel_vectors(out: &mut String) {
    writeln!(out, "pub const VEC_TIMING_WHEEL: [[u64; 3]; 4] = [").unwrap();
    for (seed, steps) in [(1, 300), (2, 5000), (3, 20_000), (4, 20_000)] {
        let mut rng = Rng(seed);
        let mut wheel = TimingWheel::new(rng.next() >> 20);
        let (mut d, mut taken) = (Digest(0), Vec::new());
        for step in 0..steps {
            let r = rng.next();
            let far = rng.next() % (1 << ((r >> 8) % 30));
            if !r.is_multiple_of(4) {
                let due = if r % 64 == 1 { wheel.cursor().saturating_sub(far) } else { wheel.cursor() + far };
                wheel.push(due, step);
            } else {
                if r.is_multiple_of(8) {
                    wheel.take_upto(wheel.cursor() + far, &mut taken);
                } else {
                    d.add(wheel.pop_next_batch(&mut taken).unwrap_or(u64::MAX));
                }
                taken.drain(..).for_each(|x| d.add(x));
            }
            d.add(wheel.cursor());
            d.add(wheel.len() as u64);
            d.add(wheel.next_due().unwrap_or(u64::MAX));
        }
        writeln!(out, "    [{seed}, {steps}, {:#x}],", d.0).unwrap();
    }
    writeln!(out, "]").unwrap();
}

/// Window, inverse of epsilon, bound of the weights, and digest of bounds, estimate and size.
///
/// Weights are 0 or 1. For others, the port has different buckets: those of this crate can be out of
/// order, and then its bounds are wrong.
fn exp_histogram_vectors(out: &mut String) {
    writeln!(out, "pub const VEC_EXP_HISTOGRAM: [[u64; 4]; 5] = [").unwrap();
    for (window, inverse, bound) in [(1, 2, 2), (100, 4, 2), (5000, 50, 2), (5000, 7, 2), (100_000, 50, 2)] {
        let mut h = ExponentialHistogram::new(window, 1.0 / inverse as f64);
        let (mut rng, mut d, mut ts) = (Rng(window), Digest(0), 0);
        for _ in 0..10_000 {
            ts += rng.next() % 3;
            h.add_weighted(ts, rng.next() % bound);
            let (low, high) = h.query_bounds(ts);
            d.add(low);
            d.add(high);
            d.add(h.query(ts).to_bits());
            d.add(h.num_buckets() as u64);
        }
        writeln!(out, "    [{window}, {inverse}, {bound}, {:#x}],", d.0).unwrap();
    }
    writeln!(out, "]").unwrap();
}

const UDD_QS: [f64; 7] = [0.001, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999];

/// A number between about 2^-20 and 2^20, sometimes zero or negative.
fn udd_value(rng: &mut Rng) -> f64 {
    let (r, m) = (rng.next(), (rng.next() % 1_000_003) as f64 / 1_000_003.0 + 1.0);
    let x = m * (1u64 << ((r >> 8) % 40)) as f64 / (1u64 << 20) as f64;
    [x, x, x, -x, 0.0][(r % 5) as usize]
}

/// Collapses, buckets, and the bits of each quantile.
fn uddsketch_vectors(out: &mut String) {
    writeln!(out, "pub const VEC_UDDSKETCH: [[u64; 9]; 4] = [").unwrap();
    let mut rng = Rng(5);
    let mut sketches = [(0.005, 128), (0.01, 4096), (0.02, 64)].map(|(alpha, max)| UddSketch::new(alpha, max));
    let mut extra = UddSketch::new(0.005, 1000);
    for s in sketches.iter_mut().chain([&mut extra]) {
        (0..3000).for_each(|_| s.add(udd_value(&mut rng)));
    }
    let mut merged = sketches[0].clone();
    merged.merge(&extra);
    for s in sketches.iter().chain([&merged]) {
        let mut row = vec![s.compactions() as u64, s.num_buckets() as u64];
        row.extend(UDD_QS.map(|q| s.quantile(q).to_bits()));
        writeln!(out, "    {row:?},").unwrap();
    }
    writeln!(out, "]").unwrap();
}

/// Number of outcomes, digest of the slots, and digest of 10000 samples.
fn alias_table_vectors(out: &mut String) {
    writeln!(out, "pub const VEC_ALIAS_TABLE: [[u64; 3]; 6] = [").unwrap();
    for n in [1u64, 2, 3, 100, 1000, 4096] {
        let mut rng = Rng(n);
        let mut weights: Vec<f64> = (0..n).map(|_| (rng.next() % 1000 / 3 * 3) as f64 / 7.0).collect();
        weights[0] = 1.5;
        let table = AliasTable::from_weights(&weights);
        let (mut image, mut d) = (Vec::new(), Digest(0));
        table.write_image(&mut image).unwrap();
        for (i, slot) in image[64..64 + 8 * n as usize].chunks(8).enumerate() {
            let slot = u64::from_le_bytes(slot.try_into().unwrap());
            // Slots of a single outcome need no alternative. This crate leaves 0 in some of them.
            d.add(if slot as u32 == u32::MAX { i as u64 } else { slot });
        }
        let slots = std::mem::replace(&mut d, Digest(0)).0;
        (0..10_000).for_each(|_| d.add(table.sample_u64(rng.next()) as u64));
        writeln!(out, "    [{n}, {slots:#x}, {:#x}],", d.0).unwrap();
    }
    writeln!(out, "]").unwrap();
}

fn id32(x: u64) -> [u8; 32] {
    std::array::from_fn(|i| (mix64(x + i as u64 / 8) >> (8 * (i % 8))) as u8)
}

/// Sets of `0..common + local`, and of `0..common` with `remote` more from a million on.
fn reconcile_case<S: RatelessSymbol>(id: impl Fn(u64) -> S, [common, local, remote]: [u64; 3]) -> [u64; 2] {
    let theirs = || (0..common).chain(1_000_000..1_000_000 + remote).map(&id);
    let (mut d, mut enc) = (Digest(0), RatelessEncoder::from_iter(theirs()));
    for _ in 0..500 {
        let c = enc.next_symbol();
        [c.count as u64, c.key_xor.hash64(), c.hash_xor].iter().for_each(|&x| d.add(x));
    }
    let (mut enc, mut dec) = (RatelessEncoder::from_iter(theirs()), RatelessDecoder::from_iter((0..common + local).map(&id)));
    while !dec.add_remote_symbol(enc.next_symbol()) {}
    [d.0, dec.received_symbols() as u64]
}

/// Common, only local and only remote elements; digest of 500 coded symbols and number needed to
/// decode, for `u64` and for 32 bytes.
fn reconcile_vectors(out: &mut String) {
    writeln!(out, "pub const VEC_RECONCILE: [[u64; 7]; 5] = [").unwrap();
    for case in [[0, 0, 0], [50, 0, 1], [500, 5, 5], [2000, 125, 100], [100, 1000, 700]] {
        let (a, b) = (reconcile_case(|x| x, case), reconcile_case(id32, case));
        let [common, local, remote] = case;
        writeln!(out, "    [{common}, {local}, {remote}, {:#x}, {}, {:#x}, {}],", a[0], a[1], b[0], b[1]).unwrap();
    }
    writeln!(out, "]").unwrap();
}

#[test]
fn blood_vectors_are_up_to_date() {
    let mut out = String::from("/// Generated from the Rust crate by `tests/blood_vectors.rs`. Do not edit.\nnamespace mouklib\n\n");
    hash_vectors(&mut out);
    elias_fano_vectors(&mut out);
    timing_wheel_vectors(&mut out);
    exp_histogram_vectors(&mut out);
    uddsketch_vectors(&mut out);
    alias_table_vectors(&mut out);
    reconcile_vectors(&mut out);

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/blood/vectors_tests.blood");
    if std::env::var_os("BLESS").is_some() {
        std::fs::write(path, &out).unwrap();
    }
    let committed = std::fs::read_to_string(path).unwrap_or_default();
    assert!(committed == out, "blood/vectors_tests.blood is out of date, see the top of this file");
}
