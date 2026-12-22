//! Test vectors for the Blood port in `blood/`: answers of this crate that the port must reproduce.
//!
//! The test fails if the committed file is out of date. To rewrite it:
//! `BLESS=1 cargo test --test blood_vectors`

use std::fmt::Write;

use mouklib::elias_fano::EliasFano;
use mouklib::hash::{hash_bytes_seeded, hash_u64_seeded, mix64};
use mouklib::image::Mappable;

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

#[test]
fn blood_vectors_are_up_to_date() {
    let mut out = String::from("/// Generated from the Rust crate by `tests/blood_vectors.rs`. Do not edit.\nnamespace mouklib\n\n");
    hash_vectors(&mut out);
    elias_fano_vectors(&mut out);

    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/blood/vectors_tests.blood");
    if std::env::var_os("BLESS").is_some() {
        std::fs::write(path, &out).unwrap();
    }
    let committed = std::fs::read_to_string(path).unwrap_or_default();
    assert!(committed == out, "blood/vectors_tests.blood is out of date, see the top of this file");
}
