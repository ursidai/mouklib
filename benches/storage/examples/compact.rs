//! Two research baselines. Run with `cargo run --release --example compact`
//! from benches/storage. These assume a nonempty, distinct set of mixed keys.
//! They deliberately stay private to the benchmark.
use mouklib::filter::{BinaryFuse8, BinaryFuse16};
use mouklib::frozen::FrozenSetU64;
use mouklib::hash::mix64;
use std::cmp::Reverse;
use std::hint::black_box;
use std::time::Instant;

fn reduce(hash: u64, count: usize) -> usize {
    ((hash as u128 * count as u128) >> 64) as usize
}

// A small-scale variant of the k-PHF-set from ESA 2026, paper 20.
// Use uniform buckets, greedy placement and 90% load. A bucket gets 256
// independent attempts. Report construction failure instead of evicting.
#[repr(align(64))]
#[derive(Clone)]
struct Bin([u64; 8]);

struct LineSet {
    seeds: Vec<u8>,
    bins: Vec<Bin>,
}

impl LineSet {
    fn bin(hash: u64, seed: u8, bins: usize) -> usize {
        reduce(mix64(hash ^ mix64(seed as u64 + 1)), bins)
    }

    fn build(keys: &[u64]) -> Option<Self> {
        let buckets = keys.len().div_ceil(6);
        let count = (keys.len() * 10).div_ceil(8 * 9);
        let bucket = |k| reduce(mix64(k), buckets);
        let mut starts = vec![0; buckets + 1];
        for &k in keys {
            starts[bucket(k) + 1] += 1;
        }
        for i in 1..=buckets {
            starts[i] += starts[i - 1];
        }
        let mut at = starts.clone();
        let mut ordered = vec![0; keys.len()];
        for &k in keys {
            let b = bucket(k);
            ordered[at[b]] = k;
            at[b] += 1;
        }
        let mut order: Vec<_> = (0..buckets).collect();
        order.sort_unstable_by_key(|&i| Reverse(starts[i + 1] - starts[i]));
        let mut seeds = vec![0; buckets];
        // Pad with a member so unused slots cannot match a missing key.
        let mut bins = vec![Bin([keys[0]; 8]); count];
        let mut used = vec![0usize; count];
        let mut placed = Vec::new();
        for b in order {
            let group = &ordered[starts[b]..starts[b + 1]];
            seeds[b] = (0..=u8::MAX).find(|&seed| {
                placed.clear();
                for &k in group {
                    let bin = Self::bin(mix64(k), seed, count);
                    if used[bin] == 8 {
                        for &prior in &placed {
                            used[prior] -= 1;
                        }
                        return false;
                    }
                    placed.push(bin);
                    used[bin] += 1;
                }
                true
            })?;
            // All reservations succeeded. Fill from the end of the reserved
            // range so two keys of this group may safely name the same bin.
            for (&i, &key) in placed.iter().zip(group) {
                used[i] -= 1;
                bins[i].0[used[i]] = key;
            }
            for &i in &placed {
                used[i] += 1;
            }
        }
        Some(Self { seeds, bins })
    }

    fn contains(&self, key: u64) -> bool {
        let h = mix64(key);
        let seed = self.seeds[reduce(h, self.seeds.len())];
        // Compare all eight lanes without a data-dependent early exit.
        let bin = &self.bins[Self::bin(h, seed, self.bins.len())];
        bin.0.iter().fold(false, |hit, &k| hit | (k == key))
    }
}

// Deterministic continuation inspired by ZOR, SEA 2026, paper 24. Five
// consecutive segments per key, roughly one byte per key, minimum-degree tie
// breaking and BinaryFuse16 as the auxiliary filter. Only the main peeling
// step has the deterministic continuation property.
const D: usize = 5;
const SEGMENT: usize = 2048;

struct Continued {
    cells: Vec<u8>,
    spare: BinaryFuse16,
}

impl Continued {
    fn addresses(key: u64, n: usize) -> [usize; D] {
        // Vary the start by key. Edge segments see fewer keys, so
        // degree-one cells there can start a cascade towards the middle.
        let start = reduce(mix64(key), n / SEGMENT + 1 - D);
        core::array::from_fn(|i| {
            (start + i) * SEGMENT + (mix64(key ^ (i as u64 + 1)) as usize & (SEGMENT - 1))
        })
    }

    fn build(keys: &[u64]) -> Self {
        let n = keys.len().div_ceil(SEGMENT).max(D) * SEGMENT;
        let mut cells = vec![0u8; n];
        let mut incident = vec![Vec::new(); n];
        for (i, &key) in keys.iter().enumerate() {
            for cell in Self::addresses(key, n) {
                incident[cell].push(i);
            }
        }
        let mut degree: Vec<_> = incident.iter().map(Vec::len).collect();
        let mut active = vec![true; keys.len()];
        let mut by_degree = vec![Vec::new(); degree.iter().max().unwrap() + 1];
        for (cell, &d) in degree.iter().enumerate() {
            by_degree[d].push(cell);
        }
        let mut stack = Vec::with_capacity(keys.len());
        let mut abandoned = Vec::new();
        let mut min = 1;
        while min < by_degree.len() {
            let Some(cell) = by_degree[min].pop() else {
                min += 1;
                continue;
            };
            if degree[cell] != min {
                continue; // obsolete entry after a decrement
            }
            // Retain one equation at this cell. If peeling stalled, remove
            // every competing equation and send its key to the auxiliary set.
            let mut keep = true;
            for &i in &incident[cell] {
                if !std::mem::take(&mut active[i]) {
                    continue;
                }
                if keep {
                    stack.push((keys[i], cell));
                    keep = false;
                } else {
                    abandoned.push(keys[i]);
                }
                for j in Self::addresses(keys[i], n) {
                    degree[j] -= 1;
                    if degree[j] != 0 {
                        by_degree[degree[j]].push(j);
                        min = min.min(degree[j]);
                    }
                }
            }
        }
        assert_eq!(stack.len() + abandoned.len(), keys.len());
        // Reverse peeling fixes one free cell at a time. XOR in the old
        // value as well, so the new equation holds after the update.
        for (key, free) in stack.into_iter().rev() {
            let mut delta = key as u8;
            for j in Self::addresses(key, n) {
                delta ^= cells[j];
            }
            cells[free] ^= delta;
        }
        let spare = BinaryFuse16::from_hashes(&mut abandoned);
        Self { cells, spare }
    }

    fn contains(&self, key: u64) -> bool {
        let mut delta = key as u8;
        for j in Self::addresses(key, self.cells.len()) {
            delta ^= self.cells[j];
        }
        delta == 0 || self.spare.contains_hash(key)
    }
}

fn measure(
    name: &str,
    keys: &[u64],
    bytes: usize,
    build: f64,
    exact: bool,
    contains: impl Fn(u64) -> bool,
) {
    assert!(keys.iter().copied().all(&contains), "{name} false negative");
    let n = keys.len() as u64;
    let false_positives = (n..2 * n).filter(|&i| contains(mix64(i))).count();
    if exact {
        assert_eq!(false_positives, 0);
    }
    let mut ns = Vec::new();
    const Q: usize = 100_000;
    for hits in [0, 50, 100] {
        let mut samples = Vec::new();
        for round in 0..=9 {
            let queries: Vec<_> = (0..Q)
                .map(|i| {
                    let j = mix64((i + Q * round) as u64) % n;
                    mix64(if i % 100 < hits { j } else { n + j })
                })
                .collect();
            let t = Instant::now();
            let positives = black_box(&queries).iter().filter(|&&k| contains(k)).count();
            black_box(positives);
            let elapsed = t.elapsed().as_secs_f64() * 1e9 / Q as f64;
            if exact {
                assert_eq!(positives, Q * hits / 100);
            }
            if round > 0 {
                samples.push(elapsed);
            }
        }
        samples.sort_by(f64::total_cmp);
        ns.push(samples[4]);
    }
    println!(
        "{name},{n},{bytes},{build:.2},{false_positives},{:.2},{:.2},{:.2}",
        ns[0], ns[1], ns[2]
    );
}

fn main() {
    println!("method,keys,bytes,build_ms,false_positives,miss_ns,mixed_ns,hit_ns");
    for n in [1_000_000, 4_500_000, 32_000_000] {
        let keys: Vec<_> = (0..n).map(mix64).collect();
        let start = Instant::now();
        let set = FrozenSetU64::try_from_keys(&keys).unwrap();
        let build = start.elapsed().as_secs_f64() * 1000.;
        measure(
            "FrozenSetU64",
            &keys,
            set.memory_bytes(),
            build,
            true,
            |k| set.contains(k),
        );
        drop(set);
        let start = Instant::now();
        if let Some(set) = LineSet::build(&keys) {
            let build = start.elapsed().as_secs_f64() * 1000.;
            let bytes = set.seeds.len() + size_of_val(&set.bins[..]);
            measure("LineSet", &keys, bytes, build, true, |k| set.contains(k));
        } else {
            eprintln!("LineSet exhausted all 256 seeds on {n} keys");
        }
        if n == 1_000_000 {
            let mut copy = keys.clone();
            let start = Instant::now();
            let fuse = BinaryFuse8::from_hashes(&mut copy);
            let build = start.elapsed().as_secs_f64() * 1000.;
            measure(
                "BinaryFuse8",
                &keys,
                fuse.memory_bytes(),
                build,
                false,
                |k| fuse.contains_hash(k),
            );
            let start = Instant::now();
            let alt = Continued::build(&keys);
            let build = start.elapsed().as_secs_f64() * 1000.;
            let bytes = alt.cells.len() + alt.spare.memory_bytes();
            eprintln!("{} keys in the auxiliary filter", alt.spare.len());
            measure("Continued", &keys, bytes, build, false, |k| alt.contains(k));
        }
    }
}
