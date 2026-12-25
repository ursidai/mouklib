use super::*;
use crate::image::Image;
use std::collections::BTreeSet;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        crate::hash::mix64(self.0)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

/// Sets that between them exercise every container kind and every pairing of kinds.
fn shapes() -> Vec<(&'static str, Vec<u32>)> {
    let mut r = Rng(7);
    let mut v: Vec<(&'static str, Vec<u32>)> = vec![
        ("empty", vec![]),
        ("zero", vec![0]),
        ("max", vec![u32::MAX]),
        (
            "extremes",
            vec![
                0,
                1,
                0xFFFF,
                0x1_0000,
                0xFF_FFFF,
                0x100_0000,
                u32::MAX - 1,
                u32::MAX,
            ],
        ),
        ("full chunk", (0x3_0000..0x4_0000).collect()),
        ("evens", (0..200_000).step_by(2).collect()),
        (
            "deep buckets",
            (0..40u32)
                .flat_map(|c| (0..40).map(move |i| (c << 16) | (i * 6)))
                .collect(),
        ),
        (
            "one deep chunk",
            (0..39)
                .map(|i| 0x5_0000 + i * 3)
                .chain((6..90).map(|c| c << 16 | 9))
                .collect(),
        ),
    ];
    for (name, n, universe) in [
        ("d=2^-16", 300, 1u64 << 24),
        ("d=2^-13", 2_000, 1 << 24),
        ("d=2^-11", 1_500, 3 << 20),
        ("d=2^-10", 4_000, 1 << 22),
        ("d=2^-9", 2_000, 1 << 20),
        ("d=2^-7", 2_000, 1 << 18),
        ("d=2^-6", 4_000, 1 << 18),
        ("d=2^-4", 12_000, 200_000),
        ("d=2^-3", 25_000, 200_000),
        ("d=2^-1", 70_000, 140_000),
        ("u32", 3_000, 1 << 32),
    ] {
        v.push((name, (0..n).map(|_| r.below(universe) as u32).collect()));
    }
    let mut runs = Vec::new();
    let mut x = 0u32;
    while x < 400_000 {
        let l = 1 + r.below(900) as u32;
        runs.extend(x..x + l);
        x += l + 1 + r.below(3_000) as u32;
    }
    v.push(("runs", runs));
    // Each chunk drawn at its own density, so neighbours use different forms.
    let mut mixed = Vec::new();
    for c in 0..24u32 {
        let n = 1u64 << r.below(17);
        mixed.extend((0..n).map(|_| c << 16 | r.below(1 << 16) as u32));
    }
    v.push(("mixed", mixed));
    // Chunks whose values crowd into a few buckets: strata that are deep but nearly empty.
    for (name, seed) in [("skewed", 11), ("skewed too", 12)] {
        let (mut r, mut skewed) = (Rng(seed), Vec::new());
        for c in 0..40u32 {
            for _ in 0..3 + r.below(24) {
                let (area, n) = (r.below(256) as u32, r.below(28));
                skewed.extend((0..n).map(|_| c << 16 | area << 8 | r.below(256) as u32));
            }
        }
        v.push((name, skewed));
    }
    for (_, s) in &mut v {
        s.sort_unstable();
        s.dedup();
    }
    v
}

fn both_layouts() -> impl Iterator<Item = ((&'static str, Vec<u32>), Layout)> {
    shapes()
        .into_iter()
        .flat_map(|s| [Layout::Strata, Layout::Sliced].map(|l| (s.clone(), l)))
}

fn on(set: &StrataBitmap, backend: Backend) -> StrataBitmap {
    StrataBitmap {
        backend,
        ..set.clone()
    }
}

#[test]
fn strata_match_a_sorted_vec() {
    every_backend_matches_a_sorted_vec(Layout::Strata, Layout::Strata);
}

#[test]
fn slices_match_a_sorted_vec() {
    every_backend_matches_a_sorted_vec(Layout::Sliced, Layout::Sliced);
}

#[test]
fn slices_match_strata() {
    every_backend_matches_a_sorted_vec(Layout::Sliced, Layout::Strata);
}

fn every_backend_matches_a_sorted_vec(left: Layout, right: Layout) {
    let shapes = shapes();
    let build = |l| {
        shapes
            .iter()
            .map(|(_, v)| StrataBitmap::with_layout(v, l))
            .collect()
    };
    let (built, rights): (Vec<_>, Vec<_>) = (build(left), build(right));
    let mut r = Rng(9);
    for backend in Backend::all() {
        for ((name, v), s) in shapes.iter().zip(&built) {
            let s = on(s, backend);
            assert_eq!(s.len(), v.len(), "{name}");
            assert_eq!(&s.to_vec(), v, "{name} {backend:?}");
            assert_eq!(&s.iter().collect::<Vec<_>>(), v, "{name} {backend:?}");
            assert_eq!((s.min(), s.max()), (v.first().copied(), v.last().copied()));
            let near = v
                .iter()
                .step_by(v.len() / 300 + 1)
                .flat_map(|&x| [x.wrapping_sub(1), x, x.wrapping_add(1)]);
            let random: Vec<u32> = (0..300).map(|_| r.next() as u32 >> r.below(32)).collect();
            for x in near.chain(random) {
                assert_eq!(
                    s.contains(x),
                    v.binary_search(&x).is_ok(),
                    "{name} {backend:?} {x}"
                );
            }
        }
        for ((na, va), a) in shapes.iter().zip(&built) {
            let a = on(a, backend);
            for ((nb, vb), b) in shapes.iter().zip(&rights) {
                let want: Vec<u32> = va
                    .iter()
                    .copied()
                    .filter(|x| vb.binary_search(x).is_ok())
                    .collect();
                assert_eq!(a.intersection_len(b), want.len(), "{na} & {nb} {backend:?}");
                let mut got = vec![42];
                a.intersect_into(b, &mut got);
                assert_eq!(got[1..], want[..], "{na} & {nb} {backend:?}");
                let mut kept = va.clone();
                on(b, backend).retain_common(&mut kept);
                assert_eq!(kept, want, "{na} retain {nb} {backend:?}");
            }
        }
    }
}

#[test]
fn set_algebra_matches_btreeset() {
    let shapes = shapes();
    for i in 0..shapes.len() {
        let (a, b) = (&shapes[i].1, &shapes[(i * 5 + 3) % shapes.len()].1);
        let (sa, sb) = (
            StrataBitmap::with_layout(a, Layout::Sliced),
            StrataBitmap::from_sorted(b),
        );
        assert_eq!(
            (sa.union(&sb).layout(), sb.union(&sa).layout()),
            (sa.layout(), sb.layout())
        );
        let (ta, tb): (BTreeSet<u32>, BTreeSet<u32>) =
            (a.iter().copied().collect(), b.iter().copied().collect());
        assert!(sa.union(&sb).iter().eq(ta.union(&tb).copied()));
        assert!(sa.difference(&sb).iter().eq(ta.difference(&tb).copied()));
        assert!(
            sa.symmetric_difference(&sb)
                .iter()
                .eq(ta.symmetric_difference(&tb).copied())
        );
        assert_eq!(
            sa.intersection(&sb),
            StrataBitmap::from_iter(ta.intersection(&tb).copied())
        );
        let third = StrataBitmap::from_sorted(&shapes[(i + 1) % shapes.len()].1);
        let mut out = Vec::new();
        StrataBitmap::intersect_many_into(&[&sa, &sb, &third], &mut out);
        assert!(
            out.iter()
                .copied()
                .eq(ta.intersection(&tb).copied().filter(|&x| third.contains(x)))
        );
    }
}

/// The k-way filter works on batches of one chunk's values, whatever their order.
#[test]
fn retain_keeps_order_and_duplicates() {
    let mut r = Rng(5);
    for ((name, v), layout) in both_layouts() {
        let s = StrataBitmap::with_layout(&v, layout);
        let mut input = Vec::new();
        for _ in 0..30 {
            let chunk = if v.is_empty() {
                0
            } else {
                v[r.below(v.len() as u64) as usize] & !0xFFFF
            };
            let here =
                &v[v.partition_point(|&x| x < chunk)..v.partition_point(|&x| x <= chunk | 0xFFFF)];
            for _ in 0..r.below(700) {
                input.push(match r.below(2) {
                    0 if !here.is_empty() => here[r.below(here.len() as u64) as usize],
                    _ => chunk | r.below(1 << 16) as u32,
                });
            }
        }
        let want: Vec<u32> = input
            .iter()
            .copied()
            .filter(|x| v.binary_search(x).is_ok())
            .collect();
        for backend in Backend::all() {
            let mut got = input.clone();
            on(&s, backend).retain_common(&mut got);
            assert_eq!(got, want, "{name} {backend:?}");
        }
    }
}

#[test]
fn every_container_kind_is_exercised() {
    let mut kinds = BTreeSet::new();
    let (mut light, mut masked) = (false, BTreeSet::new());
    // Deepest narrow and 256-lane node of each chunk number.
    let mut depths = [[0; 2]; 256];
    for ((_, v), layout) in both_layouts() {
        let s = StrataBitmap::with_layout(&v, layout);
        for i in 0..s.spans {
            let span = s.span(i).unwrap();
            light |= span.light.n > 0;
            let heavy = (0..256).filter(|&c| has(&span.heavy, c));
            for (c, d) in heavy.zip(span.dir) {
                if let Some(k) = [KIND_NARROW, KIND_LANES].iter().position(|&k| k == d >> 60) {
                    depths[c][k] = depths[c][k].max(d >> 52 & 0x3F);
                }
                kinds.insert(d >> 60);
                if d >> 60 == KIND_LANES {
                    masked.insert(d >> 51 & 1);
                }
            }
        }
    }
    assert!(light);
    assert!(depths.iter().any(|d| d[0] * d[1] >= SIFT_DEEP as u64));
    assert_eq!(
        kinds,
        BTreeSet::from([
            KIND_LANES,
            KIND_BLOCKS,
            KIND_RAW,
            KIND_RUNS,
            KIND_NARROW,
            KIND_SLICES
        ])
    );
    assert_eq!(masked.len(), 2);
}

#[test]
fn damaged_payloads_are_memory_safe_and_detected() {
    let mut r = Rng(3);
    let shapes = shapes();
    let other = StrataBitmap::from_sorted(&shapes.last().unwrap().1);
    for ((name, v), layout) in both_layouts() {
        let mut bytes = Vec::new();
        StrataBitmap::with_layout(&v, layout)
            .write_image(&mut bytes)
            .unwrap();
        for round in 0..40 {
            let mut bad = bytes.clone();
            for _ in 0..1 + round % 8 {
                let span = if round % 2 == 0 {
                    bad.len() - 64
                } else {
                    (bad.len() - 64).min(600)
                };
                let at = 64 + r.below(span as u64) as usize;
                bad[at] = r.next() as u8;
            }
            let image = Image::copy_from(&bad);
            assert_eq!(image.verify().is_err(), bad != bytes, "{name}");
            let s = StrataBitmap::from_image(&image).unwrap();
            for backend in Backend::all() {
                // Any answer is acceptable; reading out of bounds is not.
                let s = on(&s, backend);
                let mut out = Vec::new();
                s.intersect_into(&other, &mut out);
                other.intersect_into(&s, &mut out);
                s.contains(r.next() as u32 >> 8);
                std::hint::black_box((s.intersection_len(&s), s.iter().count(), s.to_vec()));
            }
        }
    }
}

#[test]
fn unsorted_input_panics_and_duplicates_collapse() {
    assert!(std::panic::catch_unwind(|| StrataBitmap::from_sorted(&[2, 1])).is_err());
    let s: StrataBitmap = [5, 1, 5, 1, 9].into_iter().collect();
    assert_eq!((s.to_vec(), s.len()), (vec![1, 5, 9], 3));
}
