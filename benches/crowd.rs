//! `mouklib::crowd` against simpler ways to the same answer: one tick of `n` players, of whom
//! every fourth is a viewer, standing in a disc of radius 12 or spread evenly, 2 units apart.
//!
//! ```sh
//! cargo bench --bench crowd            # all, several minutes
//! cargo bench --bench crowd -- look    # one group
//! ```

use std::collections::HashSet;
use std::f64::consts::TAU;

use divan::{Bencher, black_box};
use mouklib::crowd::{Crowd, Isa, Rule, Scratch, Sight, Way, changes, lowest_sorted};
use mouklib::hash::DefaultBuildHasher;
use mouklib::ops;

fn main() {
    divan::main();
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// In `0.0..1.0`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[derive(Clone, Copy)]
enum Shape {
    Disc,
    Even,
}
use Shape::{Disc, Even};

type Positions = Vec<[f64; 3]>;

/// Ticks after which everyone is back where they were.
const ROUND: usize = 16;

/// Everyone walks in a circle of their own, by up to 0.3 a tick.
fn walk(n: usize, shape: Shape) -> Vec<Positions> {
    let mut rng = Rng(n as u64);
    let side = 2.0 * (n as f64).sqrt();
    let walkers: Vec<_> = (0..n)
        .map(|_| {
            let (x, z) = match shape {
                Disc => {
                    let (r, angle) = (12.0 * rng.unit().sqrt(), TAU * rng.unit());
                    (r * angle.cos(), r * angle.sin())
                }
                Even => (side * rng.unit(), side * rng.unit()),
            };
            let radius = 0.3 * rng.unit() * ROUND as f64 / TAU;
            let at = [1000.0 + x, 64.0 + rng.unit(), -500.0 + z];
            (at, radius, TAU * rng.unit())
        })
        .collect();
    (0..ROUND)
        .map(|tick| {
            let turn = TAU * tick as f64 / ROUND as f64;
            walkers
                .iter()
                .map(|([x, y, z], r, phase)| {
                    [
                        x + r * (phase + turn).cos(),
                        *y,
                        z + r * (phase + turn).sin(),
                    ]
                })
                .collect()
        })
        .collect()
}

/// Everyone within 8 becomes and within 11 stays visible.
const NEAR: Rule = Rule::new(8.0, 11.0);
/// In the disc, that is everyone.
const WIDE: Rule = Rule::new(48.0, 56.0);
/// The 512 nearest, or 576 once visible.
const TOP: Rule = Rule {
    nearest: Some((512, 576)),
    ..WIDE
};

const SIZES: [usize; 4] = [1_000, 2_000, 4_000, 10_000];

/// All viewers' visible sets, changes and levels, by some method.
trait Method {
    fn new(viewers: usize, rule: Rule) -> Self;
    fn tick(&mut self, positions: &Positions);
}

fn run(bencher: Bencher, mut method: impl Method, n: usize, shape: Shape) {
    let ticks = walk(n, shape);
    let mut at = ticks.iter().cycle();
    let mut tick = || method.tick(at.next().expect("endless"));
    (0..2).for_each(|_| tick());
    bencher.bench_local(tick);
}

struct Mouklib {
    rule: Rule,
    exempt: Vec<u64>,
    crowd: Crowd,
    scratch: Scratch,
    sights: Vec<Sight>,
}

impl Mouklib {
    fn with(viewers: usize, rule: Rule, isa: Isa, way: Way) -> Self {
        Self {
            rule,
            exempt: Vec::new(),
            crowd: Crowd::new(),
            scratch: Scratch::with(isa, way),
            sights: vec![Sight::new(); viewers],
        }
    }
}

impl Method for Mouklib {
    fn new(viewers: usize, rule: Rule) -> Self {
        Self::with(viewers, rule, Isa::Avx512, Way::Best)
    }
    fn tick(&mut self, positions: &Positions) {
        self.crowd.rebuild(positions, &self.exempt);
        for (viewer, sight) in (0..).step_by(4).zip(&mut self.sights) {
            black_box(
                self.crowd
                    .look(viewer, &self.rule, sight, &mut self.scratch),
            );
        }
    }
}

fn distance(a: &[f64; 3], b: &[f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
}

/// Applies `rule` to the others in reach, nearest first.
fn sees(rule: &Rule, rank: usize, far: f64, known: bool) -> bool {
    let (enter, leave) = rule.nearest.unwrap_or((u32::MAX, u32::MAX));
    (far <= rule.show * rule.show && rank < enter as usize)
        || (known && far <= rule.keep * rule.keep && rank < leave as usize)
}

/// What one would write first: measure every pair, sort, and keep hash sets.
struct Plain {
    rule: Rule,
    seen: Vec<HashSet<u16, DefaultBuildHasher>>,
    others: Vec<(f64, u16)>,
}

impl Method for Plain {
    fn new(viewers: usize, rule: Rule) -> Self {
        Self {
            rule,
            seen: vec![HashSet::default(); viewers],
            others: Vec::new(),
        }
    }
    fn tick(&mut self, positions: &Positions) {
        for (viewer, seen) in self.seen.iter_mut().enumerate() {
            let eye = &positions[4 * viewer];
            self.others.clear();
            for (slot, at) in positions.iter().enumerate() {
                let far = distance(eye, at);
                if far <= self.rule.keep * self.rule.keep && slot != 4 * viewer {
                    self.others.push((far, slot as u16));
                }
            }
            self.others
                .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let mut rank = 0;
            self.others.retain(|(far, slot)| {
                rank += 1;
                sees(&self.rule, rank - 1, *far, seen.contains(slot))
            });
            let now: HashSet<u16, _> = self.others.iter().map(|(_, slot)| *slot).collect();
            black_box(now.difference(seen).count());
            black_box(seen.difference(&now).count());
            // Levels are ranges of the sorted list.
            black_box(&self.others);
            *seen = now;
        }
    }
}

/// The same with single-precision columns that `rustc` vectorises (for SSE2, by default), a full
/// sort of integer keys, and bitmaps.
struct Columns {
    rule: Rule,
    seen: Vec<Vec<u64>>,
    columns: [Vec<f32>; 3],
    far: Vec<f32>,
    keys: Vec<u64>,
    now: Vec<u64>,
    entered: Vec<u32>,
    left: Vec<u32>,
}

impl Method for Columns {
    fn new(viewers: usize, rule: Rule) -> Self {
        Self {
            rule,
            seen: vec![Vec::new(); viewers],
            columns: Default::default(),
            far: Vec::new(),
            keys: Vec::new(),
            now: Vec::new(),
            entered: Vec::new(),
            left: Vec::new(),
        }
    }
    fn tick(&mut self, positions: &Positions) {
        for (axis, column) in self.columns.iter_mut().enumerate() {
            column.clear();
            column.extend(
                positions
                    .iter()
                    .map(|p| (p[axis] - positions[0][axis]) as f32),
            );
        }
        let [x, y, z] = &self.columns;
        for (viewer, seen) in self.seen.iter_mut().enumerate() {
            let own = 4 * viewer;
            let eye = [x[own], y[own], z[own]];
            self.far.clear();
            self.far.extend(x.iter().zip(y).zip(z).map(|((x, y), z)| {
                let d = [x - eye[0], y - eye[1], z - eye[2]];
                d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
            }));
            let keep = (self.rule.keep * self.rule.keep) as f32;
            self.keys.clear();
            for (slot, far) in self.far.iter().enumerate() {
                if *far <= keep && slot != own {
                    self.keys.push(u64::from(far.to_bits()) << 32 | slot as u64);
                }
            }
            self.keys.sort_unstable();
            seen.resize(positions.len().div_ceil(64), 0);
            self.now.clear();
            self.now.resize(seen.len(), 0);
            for (rank, key) in self.keys.iter().enumerate() {
                let (word, bit) = ((*key as u32 / 64) as usize, key % 64);
                let far = f64::from(f32::from_bits((key >> 32) as u32));
                let sees = sees(&self.rule, rank, far, seen[word] >> bit & 1 != 0);
                self.now[word] |= u64::from(sees) << bit;
            }
            self.entered.clear();
            self.left.clear();
            changes(seen, &self.now, &mut self.entered, &mut self.left);
            black_box((&self.keys, &self.entered, &self.left));
            seen.copy_from_slice(&self.now);
        }
    }
}

/// A grid of cells 4 wide in scalar code: only cells in reach are measured, levels are selected
/// instead of sorted, and visible sets are sorted lists.
struct Grid {
    rule: Rule,
    seen: Vec<Vec<u16>>,
    starts: Vec<u32>,
    sorted: Vec<([f64; 3], u16)>,
    keys: Vec<(u64, u16)>,
    entered: Vec<u16>,
    left: Vec<u16>,
}

impl Method for Grid {
    fn new(viewers: usize, rule: Rule) -> Self {
        Self {
            rule,
            seen: vec![Vec::new(); viewers],
            starts: Vec::new(),
            sorted: Vec::new(),
            keys: Vec::new(),
            entered: Vec::new(),
            left: Vec::new(),
        }
    }
    fn tick(&mut self, positions: &Positions) {
        let bound = |axis: usize, pick: fn(f64, f64) -> f64| {
            positions
                .iter()
                .map(|p| p[axis])
                .reduce(pick)
                .expect("somebody")
        };
        let low = [bound(0, f64::min), bound(2, f64::min)];
        let high = [bound(0, f64::max), bound(2, f64::max)];
        let cell =
            |c: f64, axis: usize| ((c.clamp(low[axis], high[axis]) - low[axis]) / 4.0) as usize;
        let size = [cell(high[0], 0) + 1, cell(high[1], 1) + 1];
        let place = |p: &[f64; 3]| cell(p[2], 1) * size[0] + cell(p[0], 0);
        self.starts.clear();
        self.starts.resize(size[0] * size[1] + 1, 0);
        for p in positions {
            self.starts[place(p) + 1] += 1;
        }
        for i in 1..self.starts.len() {
            self.starts[i] += self.starts[i - 1];
        }
        self.sorted.resize(positions.len(), ([0.0; 3], 0));
        let mut next = self.starts.clone();
        for (slot, p) in positions.iter().enumerate() {
            let next = &mut next[place(p)];
            self.sorted[*next as usize] = (*p, slot as u16);
            *next += 1;
        }
        for (viewer, seen) in self.seen.iter_mut().enumerate() {
            let own = (4 * viewer) as u16;
            let eye = &positions[4 * viewer];
            let keep = self.rule.keep;
            self.keys.clear();
            for z in cell(eye[2] - keep, 1)..=cell(eye[2] + keep, 1) {
                let from = self.starts[z * size[0] + cell(eye[0] - keep, 0)] as usize;
                let to = self.starts[z * size[0] + cell(eye[0] + keep, 0) + 1] as usize;
                for (p, slot) in &self.sorted[from..to] {
                    let far = distance(eye, p);
                    if far <= keep * keep && *slot != own {
                        self.keys.push((far.to_bits(), *slot));
                    }
                }
            }
            let (enter, leave) = match self.rule.nearest {
                Some((enter, leave)) => (enter as usize, leave as usize),
                None => (usize::MAX, usize::MAX),
            };
            for k in [leave, enter] {
                if k < self.keys.len() {
                    self.keys.select_nth_unstable(k);
                }
            }
            self.keys.truncate(leave);
            let mut rank = 0;
            self.keys.retain(|(far, slot)| {
                rank += 1;
                let far = f64::from_bits(*far);
                // Ranks are right on either side of the two limits.
                sees(&self.rule, rank - 1, far, false)
                    || sees(&self.rule, rank - 1, far, seen.binary_search(slot).is_ok())
            });
            let mut end = self.keys.len();
            for k in [128, 64, 32, 16, 8] {
                if k < end {
                    self.keys[..end].select_nth_unstable(k);
                    end = k;
                }
            }
            black_box(&self.keys);
            let mut now: Vec<u16> = self.keys.iter().map(|(_, slot)| *slot).collect();
            now.sort_unstable();
            self.entered.clear();
            self.left.clear();
            merge(seen, &now, &mut self.entered, &mut self.left);
            black_box((&self.entered, &self.left));
            *seen = now;
        }
    }
}

/// The differences of two sorted lists.
fn merge(old: &[u16], new: &[u16], entered: &mut Vec<u16>, left: &mut Vec<u16>) {
    let (mut o, mut n) = (0, 0);
    while o < old.len() && n < new.len() {
        match old[o].cmp(&new[n]) {
            std::cmp::Ordering::Less => {
                left.push(old[o]);
                o += 1;
            }
            std::cmp::Ordering::Greater => {
                entered.push(new[n]);
                n += 1;
            }
            std::cmp::Ordering::Equal => {
                o += 1;
                n += 1;
            }
        }
    }
    left.extend(&old[o..]);
    entered.extend(&new[n..]);
}

/// One tick: positions laid out, then the visible set, changes and levels of `n / 4` viewers.
macro_rules! looks {
    ($($name:ident: $shape:expr, $rule:expr;)*) => {$(
        #[divan::bench_group(max_time = 0.35, sample_size = 1)]
        mod $name {
            use super::*;

            #[divan::bench(args = SIZES)]
            fn a_mouklib(bencher: Bencher, n: usize) {
                run(bencher, Mouklib::new(n / 4, $rule), n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn b_mouklib_scan_only(bencher: Bencher, n: usize) {
                let method = Mouklib::with(n / 4, $rule, Isa::Avx512, Way::Scan);
                run(bencher, method, n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn c_mouklib_blocks_only(bencher: Bencher, n: usize) {
                let method = Mouklib::with(n / 4, $rule, Isa::Avx512, Way::Blocks);
                run(bencher, method, n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn d_mouklib_avx2(bencher: Bencher, n: usize) {
                run(bencher, Mouklib::with(n / 4, $rule, Isa::Avx2, Way::Best), n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn e_mouklib_portable(bencher: Bencher, n: usize) {
                run(bencher, Mouklib::with(n / 4, $rule, Isa::Portable, Way::Best), n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn f_grid_select_sorted_lists(bencher: Bencher, n: usize) {
                run(bencher, Grid::new(n / 4, $rule), n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn g_columns_sort_bitmaps(bencher: Bencher, n: usize) {
                run(bencher, Columns::new(n / 4, $rule), n, $shape);
            }
            #[divan::bench(args = SIZES)]
            fn h_pairs_sort_hash_sets(bencher: Bencher, n: usize) {
                run(bencher, Plain::new(n / 4, $rule), n, $shape);
            }
        }
    )*};
}

looks! {
    look_disc_near: Disc, NEAR;
    look_disc_all: Disc, WIDE;
    look_disc_top_512: Disc, TOP;
    look_even_near: Even, NEAR;
    look_even_wide: Even, WIDE;
    look_even_top_512: Even, TOP;
}

/// `Crowd::rebuild`, once for all viewers.
/// Every 16th slot is exempt, visible within 48 whatever its rank: with a limit, that rules the
/// blocks out.
#[divan::bench_group(max_time = 0.35, sample_size = 1)]
mod look_disc_exempt {
    use super::*;

    fn with_exempt(bencher: Bencher, n: usize, rule: Rule) {
        let mut method = Mouklib::new(n / 4, rule);
        method.exempt = vec![0x0001_0001_0001_0001; n.div_ceil(64)];
        run(bencher, method, n, Disc);
    }

    #[divan::bench(args = SIZES)]
    fn near(bencher: Bencher, n: usize) {
        with_exempt(
            bencher,
            n,
            Rule {
                ordinary: 48.0,
                ..NEAR
            },
        );
    }
    #[divan::bench(args = SIZES)]
    fn top_512(bencher: Bencher, n: usize) {
        with_exempt(
            bencher,
            n,
            Rule {
                ordinary: 48.0,
                ..TOP
            },
        );
    }
}

#[divan::bench(args = SIZES, max_time = 0.3)]
fn rebuild(bencher: Bencher, n: usize) {
    let ticks = walk(n, Disc);
    let mut at = ticks.iter().cycle();
    let mut crowd = Crowd::new();
    bencher.bench_local(|| crowd.rebuild(black_box(at.next().expect("endless")), &[]));
}

/// A tick in which every fourth viewer looks and all of them walk the slots that are due.
#[divan::bench_group(max_time = 0.5, sample_size = 1)]
mod staggered {
    use super::*;

    /// `fires[tick][level]`: at level `l`, a slot's turn comes every `2^l` ticks.
    fn fires(n: usize) -> Vec<Vec<Vec<u64>>> {
        let at = |tick: usize, level: usize| {
            let mut bits = vec![0u64; n.div_ceil(64)];
            for slot in (0..n).filter(|slot| (slot + tick).is_multiple_of(1 << level)) {
                bits[slot / 64] |= 1 << (slot % 64);
            }
            bits
        };
        let levels = |tick| (0..6).map(|level| at(tick, level)).collect();
        (0..32).map(levels).collect()
    }

    fn sum_of(due: impl Iterator<Item = u64>) -> usize {
        let mut sum = 0;
        for (w, mut bits) in due.enumerate() {
            while bits != 0 {
                sum += w * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
            }
        }
        sum
    }

    fn whole(bencher: Bencher, n: usize, rule: Rule, looks: bool) {
        let (ticks, fires) = (walk(n, Disc), fires(n));
        let mut all = Mouklib::new(n / 4, rule);
        all.tick(&ticks[0]);
        let mut tick = 0;
        bencher.bench_local(|| {
            tick += 1;
            if looks {
                all.crowd.rebuild(&ticks[tick % ROUND], &[]);
            }
            let fires: Vec<&[u64]> = fires[tick % 32].iter().map(|f| &f[..]).collect();
            for (viewer, sight) in all.sights.iter_mut().enumerate() {
                if looks && (viewer + tick).is_multiple_of(4) {
                    let slot = 4 * viewer as u32;
                    black_box(all.crowd.look(slot, &rule, sight, &mut all.scratch));
                }
                black_box(sum_of(sight.due(&fires, &mut all.scratch).iter().copied()));
            }
        });
    }

    #[divan::bench(args = SIZES)]
    fn near_look_and_walk(bencher: Bencher, n: usize) {
        whole(bencher, n, NEAR, true);
    }
    #[divan::bench(args = SIZES)]
    fn all_look_and_walk(bencher: Bencher, n: usize) {
        whole(bencher, n, WIDE, true);
    }
    #[divan::bench(args = SIZES)]
    fn top_512_look_and_walk(bencher: Bencher, n: usize) {
        whole(bencher, n, TOP, true);
    }
    #[divan::bench(args = SIZES)]
    fn all_walk_only(bencher: Bencher, n: usize) {
        whole(bencher, n, WIDE, false);
    }

    /// The same with a bitmap per level instead of a list of the nearest.
    fn whole_with_rows(bencher: Bencher, n: usize, rule: Rule, looks: bool) {
        let (ticks, fires) = (walk(n, Disc), fires(n));
        let words = n.div_ceil(64);
        let mut all = Mouklib::new(n / 4, rule);
        all.tick(&ticks[0]);
        let mut rows = vec![vec![0u64; 6 * words]; n / 4];
        let write = |sight: &Sight, rows: &mut [u64]| {
            let mut rows = rows.chunks_exact_mut(words);
            sight.levels_into(&mut [(); 6].map(|()| rows.next().expect("six rows")));
        };
        for (sight, rows) in all.sights.iter().zip(&mut rows) {
            write(sight, rows);
        }
        let mut tick = 0;
        bencher.bench_local(|| {
            tick += 1;
            if looks {
                all.crowd.rebuild(&ticks[tick % ROUND], &[]);
            }
            let fires = &fires[tick % 32];
            for (viewer, (sight, rows)) in all.sights.iter_mut().zip(&mut rows).enumerate() {
                if looks && (viewer + tick).is_multiple_of(4) {
                    let slot = 4 * viewer as u32;
                    black_box(all.crowd.look(slot, &rule, sight, &mut all.scratch));
                    write(sight, rows);
                }
                let row = |level: usize| rows[level * words..(level + 1) * words].iter();
                let due = |level: usize| row(level).zip(&fires[level]).map(|(a, b)| a & b);
                let near = due(0).zip(due(1)).zip(due(2)).map(|((a, b), c)| a | b | c);
                let far = due(3).zip(due(4)).zip(due(5)).map(|((a, b), c)| a | b | c);
                black_box(sum_of(near.zip(far).map(|(a, b)| a | b)));
            }
        });
    }

    #[divan::bench(args = SIZES)]
    fn near_look_and_walk_bitmap_per_level(bencher: Bencher, n: usize) {
        whole_with_rows(bencher, n, NEAR, true);
    }
    #[divan::bench(args = SIZES)]
    fn all_walk_only_bitmap_per_level(bencher: Bencher, n: usize) {
        whole_with_rows(bencher, n, WIDE, false);
    }
}

/// The 128 lowest of `n` evenly spread keys, in order.
#[divan::bench_group(max_time = 0.3)]
mod lowest_128 {
    use super::*;

    const SIZES: [usize; 4] = [192, 600, 2_000, 10_000];

    fn rank(bencher: Bencher, n: usize, mut by: impl FnMut(&mut Vec<u64>)) {
        let mut rng = Rng(n as u64);
        let lists: Vec<Vec<u64>> = (0..64)
            .map(|_| {
                (0..n as u64)
                    .map(|i| (rng.next() % 590_000) << 32 | i)
                    .collect()
            })
            .collect();
        let mut lists = lists.iter().cycle();
        let mut keys = Vec::new();
        bencher.bench_local(|| {
            keys.clone_from(lists.next().expect("endless"));
            by(&mut keys);
            black_box(&keys);
        });
    }

    #[divan::bench(args = SIZES)]
    fn a_lowest_sorted(bencher: Bencher, n: usize) {
        let mut scratch = Scratch::new();
        rank(bencher, n, |keys| {
            lowest_sorted(keys, 128, &mut scratch);
        });
    }
    #[divan::bench(args = SIZES)]
    fn b_lowest_sorted_portable(bencher: Bencher, n: usize) {
        let mut scratch = Scratch::with(Isa::Portable, Way::Best);
        rank(bencher, n, |keys| {
            lowest_sorted(keys, 128, &mut scratch);
        });
    }
    #[divan::bench(args = SIZES)]
    fn c_std_select_then_sort(bencher: Bencher, n: usize) {
        rank(bencher, n, |keys| {
            keys.select_nth_unstable(127);
            keys[..128].sort_unstable();
        });
    }
    #[divan::bench(args = SIZES)]
    fn d_std_sort(bencher: Bencher, n: usize) {
        rank(bencher, n, |keys| keys.sort_unstable());
    }
    #[divan::bench(args = SIZES)]
    fn e_radix_sort(bencher: Bencher, n: usize) {
        rank(bencher, n, |keys| ops::radix_sort_u64(keys));
    }
    /// 256 buckets of equal width, then a sort of each: for evenly spread keys.
    #[divan::bench(args = SIZES)]
    fn f_histogram(bencher: Bencher, n: usize) {
        let mut out = Vec::new();
        rank(bencher, n, |keys| {
            let top = keys.iter().fold(0, |top, key| top.max(key >> 32)) + 1;
            let bucket = |key: u64| ((key >> 32) * 256 / top) as usize;
            let mut ends = [0u32; 257];
            for key in keys.iter() {
                ends[bucket(*key) + 1] += 1;
            }
            let mut last = 0;
            for i in 1..257 {
                ends[i] += ends[i - 1];
                last = if ends[i - 1] < 128 { i } else { last };
            }
            let starts = ends;
            out.resize(keys.len(), 0);
            for key in keys.iter() {
                let b = bucket(*key);
                if b < last {
                    out[ends[b] as usize] = *key;
                    ends[b] += 1;
                }
            }
            for b in 0..last {
                out[starts[b] as usize..starts[b + 1] as usize].sort_unstable();
            }
            core::mem::swap(keys, &mut out);
        });
    }
}

/// Who came and went, given the visible slots in no order, of whom one in 20 is new.
#[divan::bench_group(max_time = 0.3)]
mod difference {
    use super::*;

    /// Slots, and how many of them are visible.
    const CASES: [(usize, usize); 5] = [
        (1_000, 512),
        (4_000, 512),
        (10_000, 512),
        (4_000, 2_000),
        (10_000, 5_000),
    ];

    fn lists((slots, visible): (usize, usize)) -> [Vec<u16>; 2] {
        let mut rng = Rng(slots as u64);
        let mut all: Vec<u16> = (0..slots as u16).collect();
        for i in (1..slots).rev() {
            all.swap(i, rng.next() as usize % (i + 1));
        }
        [
            all[..visible].to_vec(),
            all[visible / 20..visible + visible / 20].to_vec(),
        ]
    }

    #[divan::bench(args = CASES)]
    fn a_bitmaps(bencher: Bencher, case: (usize, usize)) {
        let lists = lists(case);
        let words = case.0.div_ceil(64);
        let (mut old, mut new) = (vec![0; words], vec![0; words]);
        let (mut entered, mut left) = (Vec::new(), Vec::new());
        let mut turn = 0;
        bencher.bench_local(|| {
            turn ^= 1;
            new.fill(0);
            for slot in &lists[turn] {
                new[usize::from(slot / 64)] |= 1 << (slot % 64);
            }
            entered.clear();
            left.clear();
            changes(&old, &new, &mut entered, &mut left);
            core::mem::swap(&mut old, &mut new);
            black_box((&entered, &left));
        });
    }
    #[divan::bench(args = CASES)]
    fn b_sorted_lists(bencher: Bencher, case: (usize, usize)) {
        let lists = lists(case);
        let (mut old, mut new) = (Vec::new(), Vec::new());
        let (mut entered, mut left) = (Vec::new(), Vec::new());
        let mut turn = 0;
        bencher.bench_local(|| {
            turn ^= 1;
            new.clone_from(&lists[turn]);
            new.sort_unstable();
            entered.clear();
            left.clear();
            merge(&old, &new, &mut entered, &mut left);
            core::mem::swap(&mut old, &mut new);
            black_box((&entered, &left));
        });
    }
    #[divan::bench(args = CASES)]
    fn c_hash_sets(bencher: Bencher, case: (usize, usize)) {
        let lists = lists(case);
        let mut old: HashSet<u16, DefaultBuildHasher> = HashSet::default();
        let mut new = old.clone();
        let (mut entered, mut left) = (Vec::<u16>::new(), Vec::<u16>::new());
        let mut turn = 0;
        bencher.bench_local(|| {
            turn ^= 1;
            new.clear();
            new.extend(&lists[turn]);
            entered.clear();
            left.clear();
            entered.extend(new.difference(&old));
            left.extend(old.difference(&new));
            core::mem::swap(&mut old, &mut new);
            black_box((&entered, &left));
        });
    }
}
