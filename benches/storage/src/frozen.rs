//! Exact lookup, including stored-key checks on both competing perfect hashes.
//! All methods fill the same output slice. Report the median time per probe.

use crate::{Rng, Scratch, median};
use dsi_progress_logger::no_logs;
use hashbrown::HashMap;
use mouklib::f14::F14ValueMap;
use mouklib::filter::BinaryFuse8;
use mouklib::frozen::{FrozenMapU64, FrozenSetU64, MphfU64};
use mouklib::hash::mix64;
use mouklib::image::{Image, Mappable, write_atomic};
use ptr_hash::{DefaultPtrHash, PtrHashParams};
use std::hint::black_box;
use std::time::Instant;
use sux::func::PHastR;
use sux::utils::FromCloneableIntoIterator;

const N: usize = 4_500_000;
const QUERIES: usize = 200_000;
const ROUNDS: usize = 9;

fn build<T>(name: &str, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let value = f();
    println!("{name} build {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    value
}

type Pair = (u64, u64);

#[inline(always)]
fn check((stored, v): Pair, key: u64) -> Option<u64> {
    std::hint::select_unpredictable(stored == key, Some(v), None)
}

fn records(pairs: &[Pair], slot: impl Fn(u64) -> usize) -> Vec<Pair> {
    let mut rows = vec![(0, 0); pairs.len()];
    for &(k, v) in pairs {
        rows[slot(k)] = (k, v);
    }
    rows
}

fn scalar(f: impl Fn(u64) -> Option<u64>) -> impl Fn(&[u64], &mut [Option<u64>]) {
    move |keys, out| {
        for (&k, value) in keys.iter().zip(out) {
            *value = f(k);
        }
    }
}

type Probe<'a, T> = (&'a str, &'a dyn Fn(&[u64], &mut [T]));

fn measure<T: Copy + Default + std::fmt::Debug + PartialEq>(
    methods: &[Probe<'_, T>],
    answer: impl Fn(Option<u64>) -> T,
) {
    let mut rng = Rng(10);
    let mut out = vec![T::default(); QUERIES];
    let mut times = vec![[0.0; ROUNDS]; methods.len()];
    for hits in [0, 50, 95, 100] {
        for round in 0..=ROUNDS {
            let (keys, expected): (Vec<_>, Vec<_>) = (0..QUERIES)
                .map(|_| {
                    let i = rng.below(N as u64);
                    if rng.below(100) < hits {
                        (mix64(i), answer(Some(i + 1)))
                    } else {
                        (mix64(N as u64 + i), answer(None))
                    }
                })
                .unzip();
            for j in 0..methods.len() {
                let idx = (round + j) % methods.len();
                let (name, probe) = methods[idx];
                out.fill(T::default());
                let start = Instant::now();
                probe(black_box(&keys), black_box(&mut out));
                let elapsed = start.elapsed().as_secs_f64() * 1e9 / QUERIES as f64;
                assert_eq!(out, expected, "{name}");
                if round != 0 {
                    times[idx][round - 1] = elapsed;
                }
            }
        }
        for ((name, _), ns) in methods.iter().zip(&times) {
            println!(
                "{hits:>3}% hits | {name:<24} | {:.2} ns",
                median(ns.to_vec())
            );
        }
    }
}

// A bare MPHF only assigns slots to members. Check that the slots form a
// permutation, then measure known keys without touching any stored records.
pub fn mphf() {
    let keys: Vec<_> = (0..N as u64).map(mix64).collect();
    let index = build("MphfU64", || MphfU64::try_from_keys(&keys).unwrap());
    let mut seen = vec![false; N];
    for &key in &keys {
        let slot = index.index(key).unwrap();
        assert!(!std::mem::replace(&mut seen[slot], true));
    }
    let mut times = Vec::new();
    let mut out = vec![0usize; QUERIES];
    for round in 0..=ROUNDS {
        let queries: Vec<_> = (0..QUERIES)
            .map(|i| keys[(mix64((i + round * QUERIES) as u64) % N as u64) as usize])
            .collect();
        let start = Instant::now();
        for (dest, &key) in out.iter_mut().zip(black_box(&queries)) {
            *dest = index.index(key).unwrap();
        }
        black_box(&out);
        let elapsed = start.elapsed().as_secs_f64() * 1e9 / QUERIES as f64;
        if round != 0 {
            times.push(elapsed);
        }
    }
    println!(
        "MphfU64 on {N} keys, {} bytes, {:.3} ns per known key (slot only)",
        index.memory_bytes(),
        median(times)
    );
}

pub fn run() {
    println!("\n## Exact point lookup on {N} distinct u64 IDs");
    let keys: Vec<u64> = (0..N as u64).map(mix64).collect();
    let pairs: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, &k)| (k, i as u64 + 1))
        .collect();
    let map = build("FrozenMapU64", || {
        FrozenMapU64::try_from_pairs(&pairs).unwrap()
    });
    let scratch = Scratch::new("frozen");
    let path = scratch.path("map.img");
    let bytes = write_atomic(&path, |w| map.write_image(w)).unwrap();
    let start = Instant::now();
    // SAFETY: this private file is immutable for the lifetime of the mapping.
    let mapped = FrozenMapU64::from_image(&unsafe { Image::map(&path).unwrap() }).unwrap();
    let open = start.elapsed();
    println!("{bytes} bytes on disk, opened in {open:?}");
    let table = build("hashbrown", || {
        let mut t = HashMap::with_capacity(N);
        for &(k, v) in &pairs {
            t.insert(k, v);
        }
        t
    });
    let f14 = build("F14ValueMap", || {
        let mut t = F14ValueMap::with_capacity(N);
        for &(k, v) in &pairs {
            t.insert(k, v);
        }
        t
    });
    let (ptr, pt) = build("PtrHash + pairs", || {
        let f = DefaultPtrHash::<ptr_hash::hash::FastIntHash>::new(&keys, PtrHashParams::default());
        let rows = records(&pairs, |k| f.index(&k));
        (f, rows)
    });
    let (ph, ph_rows) = build("PHastR + pairs", || {
        let f = PHastR::<u64>::try_new(
            FromCloneableIntoIterator::new(keys.iter().copied()),
            no_logs![],
        )
        .unwrap();
        let rows = records(&pairs, |k| f.get(k));
        (f, rows)
    });
    let filter = BinaryFuse8::from_keys(&keys);
    measure(
        &[
            ("FrozenMapU64", &scalar(|k| map.get(k))),
            ("FrozenMapU64 mapped", &scalar(|k| mapped.get(k))),
            ("FrozenMapU64 mapped batch", &|keys, out| {
                mapped.get_batch_into(keys, out)
            }),
            (
                "BinaryFuse8 + mapped",
                &scalar(|k| {
                    if filter.contains(&k) {
                        mapped.get(k)
                    } else {
                        None
                    }
                }),
            ),
            ("hashbrown", &scalar(|k| table.get(&k).copied())),
            ("F14ValueMap", &scalar(|k| f14.get(&k).copied())),
            ("F14ValueMap batch", &|keys, out| {
                // F14 returns references. Copy the values into the same
                // output format as the other maps, using stack scratch.
                let mut refs = [None; 256];
                for (chunk, dest) in keys.chunks(256).zip(out.chunks_mut(256)) {
                    f14.get_batch_into(chunk, &mut refs[..chunk.len()]);
                    for (o, r) in dest.iter_mut().zip(&refs) {
                        *o = r.copied();
                    }
                }
            }),
            ("PtrHash + pairs", &scalar(|k| check(pt[ptr.index(&k)], k))),
            ("PtrHash stream + pairs", &|keys, out| {
                // ptr_hash 2.1 implements the stream via Iterator::fold only.
                let count = ptr.index_stream::<32, _>(keys).fold(0, |j, slot| {
                    out[j] = check(pt[slot], keys[j]);
                    j + 1
                });
                assert_eq!(count, keys.len());
            }),
            ("PHastR + pairs", &scalar(|k| check(ph_rows[ph.get(k)], k))),
        ],
        |v| v,
    );

    let set = build("FrozenSetU64", || {
        FrozenSetU64::try_from_keys(&keys).unwrap()
    });
    let other: hashbrown::HashSet<_> = keys.iter().copied().collect();
    measure(
        &[
            ("FrozenSetU64", &|keys, out| {
                for (&k, dest) in keys.iter().zip(out) {
                    *dest = set.contains(k);
                }
            }),
            ("FrozenSetU64 batch", &|keys, out| {
                set.contains_batch_into(keys, out)
            }),
            ("hashbrown set", &|keys, out| {
                for (k, dest) in keys.iter().zip(out) {
                    *dest = other.contains(k);
                }
            }),
        ],
        |v| v.is_some(),
    );
}
