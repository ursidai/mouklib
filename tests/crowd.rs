//! `mouklib::crowd` against a reference that follows its definitions word by word, on every
//! instruction set this CPU has and with and without the spatial index.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;

use mouklib::crowd::{
    Crowd, Isa, MAX_RADIUS, MAX_SLOTS, Rule, Scratch, Sight, Way, changes, level_of_rank,
    lowest_sorted,
};

/// Counts the allocations of each thread.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: forwards to the system allocator; the counter does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller keeps the contract of `alloc`.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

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
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    /// In `-1.0..1.0`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

type Position = [f64; 3];

fn has(bits: &[u64], slot: usize) -> bool {
    bits.get(slot / 64)
        .is_some_and(|w| w >> (slot % 64) & 1 != 0)
}

/// Per slot, the level at which `viewer` sees it; and those before the last level, nearest first.
fn reference(
    positions: &[Position],
    exempt: &[u64],
    viewer: usize,
    rule: &Rule,
    before: &[Option<u32>],
) -> (Vec<Option<u32>>, Vec<u16>) {
    let slots = positions.len().max(before.len());
    let (mut now, mut near) = (vec![None; slots], vec![]);
    let here = |p: &Position| p.iter().all(|c| c.is_finite());
    let Some(eye) = positions.get(viewer).filter(|p| here(p)) else {
        return (now, near);
    };
    let lattice = |c: f64| ((c * 64.0 + 0.5).floor()).clamp(-2147483648.0, 2147483647.0) as i128;
    // Everyone else, nearest first, lowest slot first among equals.
    let mut others: Vec<(i128, usize)> = positions
        .iter()
        .enumerate()
        .filter(|(slot, p)| *slot != viewer && here(p))
        .map(|(slot, p)| {
            let d = [0, 1, 2].map(|i| lattice(p[i]) - lattice(eye[i]));
            (d.iter().map(|d| d * d).sum(), slot)
        })
        .collect();
    others.sort_unstable();
    let within = |far: i128, radius: f64| {
        let radius = if radius.is_nan() {
            0.0
        } else {
            radius.clamp(0.0, MAX_RADIUS)
        };
        far as f64 <= radius * 64.0 * (radius * 64.0)
    };
    let mut seen = 0;
    for (rank, (far, slot)) in others.into_iter().enumerate() {
        let (enter, leave) = rule
            .nearest
            .map_or((usize::MAX, usize::MAX), |(enter, leave)| {
                (enter as usize, leave.max(enter) as usize)
            });
        let known = before.get(slot).is_some_and(Option::is_some);
        if (within(far, rule.show) && rank < enter)
            || (known && within(far, rule.show.max(rule.keep)) && rank < leave)
            || (has(exempt, slot) && within(far, rule.ordinary))
        {
            let mut level = 0;
            while level + 1 < rule.levels && seen >= 8usize << level {
                level += 1;
            }
            now[slot] = Some(level);
            if level + 1 < rule.levels {
                near.push(slot as u16);
            }
            seen += 1;
        }
    }
    (now, near)
}

const RULES: [Rule; 10] = {
    const R: Rule = Rule {
        show: 8.0,
        keep: 11.0,
        ordinary: 48.0,
        nearest: None,
        levels: 6,
    };
    [
        R,
        Rule {
            nearest: Some((100, 130)),
            ..R
        },
        Rule {
            nearest: Some((512, 640)),
            show: 48.0,
            keep: 56.0,
            ..R
        },
        Rule {
            show: 256.0,
            keep: 256.0,
            levels: 9,
            ..R
        },
        Rule {
            show: 0.0,
            keep: 3.0,
            levels: 2,
            ..R
        },
        Rule {
            nearest: Some((8, 8)),
            levels: 1,
            ..R
        },
        Rule {
            nearest: Some((0, 40)),
            levels: 3,
            ..R
        },
        Rule {
            nearest: Some((1, 2)),
            show: f64::INFINITY,
            keep: f64::NAN,
            ..R
        },
        Rule {
            show: 20.0,
            keep: 5.0,
            ordinary: 2.0,
            levels: 5,
            ..R
        },
        Rule {
            nearest: Some((40, 20)),
            show: 30.0,
            levels: 8,
            ordinary: f64::MAX,
            ..R
        },
    ]
};

/// Follows a few viewers through `ticks`, each a list of positions and an exempt mask, under
/// every rule, and compares everything the crate reports with the reference.
fn check(ticks: &[(Vec<Position>, Vec<u64>)], viewers: &[usize]) {
    let mut kinds = Vec::new();
    for isa in [Isa::Portable, Isa::Avx2, Isa::Avx512] {
        kinds.extend([Way::Scan, Way::Blocks].map(|way| Scratch::with(isa, way)));
    }
    kinds.push(Scratch::new());
    let mut crowd = Crowd::new();
    let crowds: Vec<Crowd> = ticks
        .iter()
        .map(|(positions, exempt)| {
            crowd.rebuild(positions, exempt);
            crowd.clone()
        })
        .collect();
    for rule in &RULES {
        for viewer in viewers {
            let mut before = Vec::new();
            let mut sights = vec![Sight::new(); kinds.len()];
            for ((positions, exempt), crowd) in ticks.iter().zip(&crowds) {
                let (now, near) = reference(positions, exempt, *viewer, rule, &before);
                let was = |slot: usize| before.get(slot).is_some_and(Option::is_some);
                let entered: Vec<u32> = (0..now.len())
                    .filter(|s| now[*s].is_some() && !was(*s))
                    .map(|s| s as u32)
                    .collect();
                let left: Vec<u32> = (0..now.len())
                    .filter(|s| now[*s].is_none() && was(*s))
                    .map(|s| s as u32)
                    .collect();
                for (sight, scratch) in sights.iter_mut().zip(&mut kinds) {
                    let changes = crowd.look(*viewer as u32, rule, sight, scratch);
                    assert_eq!(changes.entered, entered, "entered, {rule:?}");
                    assert_eq!(changes.left, left, "left, {rule:?}");
                    let visible: Vec<bool> = now.iter().map(Option::is_some).collect();
                    let bits: Vec<bool> = (0..now.len()).map(|s| has(sight.visible(), s)).collect();
                    assert_eq!(bits, visible, "{rule:?}");
                    let ones: u32 = sight.visible().iter().map(|w| w.count_ones()).sum();
                    assert_eq!(ones as usize, sight.len());
                    assert_eq!(sight.near(), near, "{rule:?}");
                    for level in 0..rule.levels {
                        for slot in sight.near_level(level) {
                            assert_eq!(now[usize::from(*slot)], Some(level));
                        }
                    }
                    let mut rows = vec![vec![!0; now.len().div_ceil(64)]; rule.levels as usize];
                    sight.levels_into(&mut rows.iter_mut().map(|r| &mut r[..]).collect::<Vec<_>>());
                    for (level, row) in (0..).zip(&rows) {
                        for (slot, now) in now.iter().enumerate() {
                            assert_eq!(has(row, slot), *now == Some(level));
                        }
                    }
                    // Any sets of slots may fire, some of them cut short.
                    let fires: Vec<Vec<u64>> = (0..u64::from(rule.levels))
                        .map(|l| vec![0x1234_5678_9abc_def1 << l; now.len().div_ceil(64) * 2 / 3])
                        .collect();
                    let fires: Vec<&[u64]> = fires.iter().map(|f| &f[..]).collect();
                    let due = sight.due(&fires, scratch);
                    assert!(now.iter().enumerate().all(|(slot, level)| {
                        has(due, slot) == level.is_some_and(|l| has(fires[l as usize], slot))
                    }));
                }
                before = now;
            }
        }
    }
}

fn mask(rng: &mut Rng, slots: usize, one_in: usize) -> Vec<u64> {
    let mut bits = vec![0; slots.div_ceil(64)];
    for slot in 0..slots {
        bits[slot / 64] |= u64::from(rng.below(one_in) == 0) << (slot % 64);
    }
    bits
}

/// `start`, then the same with everyone moved by up to `step` a few times.
fn walk(
    rng: &mut Rng,
    mut at: Vec<Position>,
    step: f64,
    exempt: usize,
) -> Vec<(Vec<Position>, Vec<u64>)> {
    (0..4)
        .map(|_| {
            for p in &mut at {
                *p = p.map(|c| c + rng.unit() * step);
            }
            let slots = at.len();
            (
                at.clone(),
                if exempt == 0 {
                    vec![]
                } else {
                    mask(rng, slots, exempt)
                },
            )
        })
        .collect()
}

#[test]
fn random_crowds() {
    let mut rng = Rng(1);
    for (n, spread, height, step, exempt) in [
        (40, 5.0, 1.0, 0.5, 0),
        (700, 12.0, 0.5, 0.5, 0),
        (700, 12.0, 0.5, 0.5, 20),
        (1500, 40.0, 0.0, 0.5, 100),
        (900, 100.0, 60.0, 5.0, 1),
        (600, 2_000.0, 1.0, 50.0, 10),
        (600, 3.0e7, 1.0, 50.0, 10),
    ] {
        let origin = [rng.unit() * 1e5, 70.0, rng.unit() * 1e5];
        let at = (0..n)
            .map(|_| {
                [
                    origin[0] + rng.unit() * spread,
                    origin[1] + rng.unit() * height,
                    origin[2] + rng.unit() * spread,
                ]
            })
            .collect();
        let ticks = walk(&mut rng, at, step, exempt);
        check(&ticks, &[0, n / 2, n - 1]);
    }
}

#[test]
fn ties_and_borders() {
    let mut rng = Rng(2);
    // Everyone in one point; on the corners of cells; on a lattice full of equal distances; on
    // a circle around the first.
    let point = vec![[-0.25, 64.0, 1e6]; 600];
    let corners = (0..600)
        .map(|_| [0; 3].map(|_| (rng.below(9) as f64 - 4.0) * 0.25))
        .collect::<Vec<_>>();
    let lattice = (0..625)
        .map(|i| [f64::from(i % 25), 0.0, f64::from(i / 25)])
        .collect::<Vec<_>>();
    let circle = (0..600)
        .map(|i| match i {
            0 => [0.0; 3],
            _ => [
                [3.0, 0.0, 4.0],
                [-4.0, 0.0, 3.0],
                [0.0, 5.0, 0.0],
                [0.0, 8.0, 0.0],
            ][i % 4],
        })
        .collect::<Vec<_>>();
    for at in [point, corners, lattice, circle] {
        let ticks = [0.0, 0.0, 0.25].map(|x| {
            let moved = at.iter().enumerate().map(|(i, p)| match i % 3 {
                0 => *p,
                _ => [p[0] + x, p[1], p[2]],
            });
            (moved.collect(), mask(&mut rng, at.len(), 50))
        });
        check(&ticks, &[0, 1, 311, at.len() - 1]);
    }
}

#[test]
fn few_none_and_impossible_positions() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let far = 33_554_431.0;
    check(
        &[(vec![], vec![]), (vec![[1.0; 3]], vec![u64::MAX; 3])],
        &[0, 7],
    );
    let odd = vec![
        [0.0; 3],
        [nan, 0.0, 0.0],
        [0.0, inf, 0.0],
        [0.0, 0.0, -inf],
        [far, 0.0, far],
        [f64::MAX; 3],
        [-f64::MAX; 3],
        [-far, 0.0, -far],
        [-0.0; 3],
        [f64::MIN_POSITIVE; 3],
    ];
    let mut later = odd.clone();
    later.rotate_left(3);
    let mut crowded = vec![[nan; 3]; 700];
    crowded.extend_from_slice(&later);
    let viewers: Vec<usize> = (0..odd.len()).chain([700, 705, 709]).collect();
    // The number of slots grows and shrinks.
    check(
        &[
            (odd.clone(), vec![]),
            (later, vec![1 << 4]),
            (crowded, vec![u64::MAX; 20]),
            (odd, vec![]),
        ],
        &viewers,
    );
}

#[test]
fn points_that_alias_in_16_bits_are_told_apart() {
    // 2^16 lattice steps are 1,024 units.
    let mut at: Vec<Position> = (0..200).map(|i| [f64::from(i) * 0.1, 0.0, 0.0]).collect();
    for (x, z) in [
        (1024.0, 0.0),
        (0.0, -1024.0),
        (-1024.0, 2048.0),
        (767.0, 0.0),
        (0.0, 768.5),
    ] {
        at.extend((0..50).map(|i| [x + f64::from(i) * 0.1, 0.0, z]));
    }
    check(
        &[
            (at.clone(), vec![]),
            (at[..350].to_vec(), vec![u64::MAX; 9]),
        ],
        &[0, 199, 210, 349],
    );
}

#[test]
fn slots_can_get_new_occupants() {
    let rule = Rule::new(8.0, 11.0);
    let at: Vec<Position> = (0..100).map(|i| [f64::from(i) * 0.1, 0.0, 0.0]).collect();
    let mut crowd = Crowd::new();
    crowd.rebuild(&at, &[]);
    let (mut sight, mut scratch) = (Sight::new(), Scratch::new());
    crowd.look(0, &rule, &mut sight, &mut scratch);
    assert_eq!(sight.len(), 80);
    for slot in [3, 70, 70, 99, 5_000, u32::MAX] {
        sight.forget(slot);
    }
    assert_eq!(sight.len(), 78);
    assert!(!sight.near().contains(&3));
    let seen = crowd.look(0, &rule, &mut sight, &mut scratch);
    assert_eq!((seen.entered, seen.left), (&[3, 70][..], &[][..]));
}

#[test]
fn neither_order_nor_scratch_matters_and_warm_looks_do_not_allocate() {
    let mut rng = Rng(3);
    let at = (0..3_000)
        .map(|_| [rng.unit() * 40.0, 0.0, rng.unit() * 40.0])
        .collect::<Vec<Position>>();
    let ticks = walk(&mut rng, at, 0.5, 40);
    for rule in &RULES {
        let run = |reverse: bool, fresh: bool| {
            let mut crowd = Crowd::new();
            let mut scratch = Scratch::new();
            let mut sights = vec![Sight::new(); 50];
            let mut seen = Vec::new();
            for round in 0..2 {
                for (positions, exempt) in &ticks {
                    if fresh {
                        (crowd, scratch) = (Crowd::new(), Scratch::new());
                    }
                    let before = ALLOCATIONS.get();
                    crowd.rebuild(positions, exempt);
                    for i in 0..sights.len() {
                        let i = if reverse { sights.len() - 1 - i } else { i };
                        crowd.look(i as u32 * 60, rule, &mut sights[i], &mut scratch);
                    }
                    if round == 1 && !fresh {
                        assert_eq!(ALLOCATIONS.get(), before, "{rule:?}");
                    }
                    let results = sights
                        .iter()
                        .map(|s| (s.visible().to_vec(), s.near().to_vec()));
                    seen.push(results.collect::<Vec<_>>());
                }
            }
            seen
        };
        let first = run(false, false);
        assert_eq!(first, run(true, false));
        assert_eq!(first, run(true, true));
    }
}

#[test]
#[should_panic(expected = "at most")]
fn too_many_slots() {
    Crowd::new().rebuild(&vec![[0.0; 3]; MAX_SLOTS + 1], &[]);
}

#[test]
fn as_many_slots_as_there_can_be() {
    let mut at = vec![[f64::NAN; 3]; MAX_SLOTS];
    at[MAX_SLOTS - 1] = [0.0; 3];
    at[MAX_SLOTS - 2] = [1.0; 3];
    let mut crowd = Crowd::new();
    crowd.rebuild(&at, &[]);
    let (mut sight, mut scratch) = (Sight::new(), Scratch::new());
    let slot = MAX_SLOTS as u32 - 1;
    crowd.look(slot, &Rule::new(8.0, 8.0), &mut sight, &mut scratch);
    assert_eq!(sight.near(), [(slot - 1) as u16]);
}

#[test]
fn lowest_sorted_matches_a_full_sort() {
    let mut rng = Rng(4);
    // Evenly spread, skewed either way, in clusters, nearly equal, and already in order.
    let kinds: [fn(&mut Rng, u64) -> u64; 7] = [
        |rng, _| rng.next(),
        |rng, _| rng.next() >> (rng.next() % 60),
        |rng, _| !(rng.next() >> (rng.next() % 60)),
        |rng, _| ((rng.next() % 4) << 60) + rng.next() % 1000,
        |_, i| 7 << 32 | i,
        |_, i| i << 32 | i,
        |_, i| u64::MAX - i,
    ];
    for isa in [Isa::Portable, Isa::Avx2, Isa::Avx512] {
        let mut scratch = Scratch::with(isa, Way::Best);
        for kind in kinds {
            for n in [0, 1, 7, 31, 32, 33, 64, 65, 100, 1_000, 5_000] {
                let keys: BTreeSet<u64> = (0..n).map(|i| kind(&mut rng, i)).collect();
                let mut keys: Vec<u64> = keys.into_iter().collect();
                let sorted = keys.clone();
                for i in (1..keys.len()).rev() {
                    keys.swap(i, rng.below(i + 1));
                }
                for most in [0, 1, 8, 32, 33, 128, 999, 5_000, usize::MAX] {
                    let mut keys = keys.clone();
                    let lowest = lowest_sorted(&mut keys, most, &mut scratch);
                    assert_eq!(lowest, &sorted[..most.min(sorted.len())]);
                    keys.sort_unstable();
                    assert_eq!(keys, sorted, "keys were lost");
                }
            }
        }
    }
}

#[test]
fn changes_match_sets() {
    let mut rng = Rng(5);
    for (old, new) in [(0, 0), (0, 9), (9, 0), (8, 8), (30, 30), (17, 40), (40, 16)] {
        for one_in in [1, 2, 300] {
            let old = mask(&mut rng, old * 64, one_in);
            let new = mask(&mut rng, new * 64, one_in);
            let only = |a: &[u64], b: &[u64]| -> Vec<u32> {
                (0..3_000)
                    .filter(|s| has(a, *s) && !has(b, *s))
                    .map(|s| s as u32)
                    .collect()
            };
            let (mut entered, mut left) = (vec![7], vec![]);
            changes(&old, &new, &mut entered, &mut left);
            assert_eq!(entered[1..], only(&new, &old));
            assert_eq!(left, only(&old, &new));
        }
    }
    assert_eq!(
        [0, 7, 8, 15, 16, 31, 32, 127, 128].map(level_of_rank),
        [0, 0, 1, 1, 2, 2, 3, 4, 5]
    );
}
