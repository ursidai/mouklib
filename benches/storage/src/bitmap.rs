//! `StrataBitmap` against `roaring` (pure Rust) and `croaring` (CRoaring, the C library).

use crate::{Rng, Scratch, best, median};
use croaring::{Bitmap as CBitmap, BitmapView, Portable};
use mouklib::elias_fano::EliasFano;
use mouklib::image::{Image, Mappable, write_atomic};
use mouklib::strata::StrataBitmap;
use roaring::RoaringBitmap;
use std::io::Write;
use std::time::Instant;

const UNIVERSE: u64 = 1 << 24;

fn uniform(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut v: Vec<u32> = (0..n).map(|_| rng.below(UNIVERSE) as u32).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Groups of up to 64 neighbours, three in four of them present.
fn clustered(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut v = Vec::new();
    while v.len() < n {
        let start = rng.below(UNIVERSE - 64) as u32;
        let len = 1 + rng.below(64) as u32;
        v.extend((start..start + len).filter(|_| !rng.next_u64().is_multiple_of(4)));
    }
    v.sort_unstable();
    v.dedup();
    v
}

struct Sets {
    strata: StrataBitmap,
    roaring: RoaringBitmap,
    croaring: CBitmap,
}

impl Sets {
    fn new(v: &[u32]) -> Self {
        let mut roaring = RoaringBitmap::from_sorted_iter(v.iter().copied()).unwrap();
        roaring.optimize();
        let mut croaring = CBitmap::of(v);
        croaring.run_optimize();
        Self {
            strata: StrataBitmap::from_sorted(v),
            roaring,
            croaring,
        }
    }
}

pub fn operations() {
    println!("\n## bitmap: intersections of sorted u32 sets below 2^24\n");
    println!(
        "| A | B | count: strata | roaring | croaring | list: strata | roaring | croaring \
         | bits/value A: strata | Elias-Fano | roaring |"
    );
    println!("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut rng = Rng(1);
    let k = 1 << 10;
    let same = [
        k,
        4 * k,
        8 * k,
        16 * k,
        32 * k,
        64 * k,
        128 * k,
        256 * k,
        1 << 20,
        1 << 22,
    ];
    let skewed = [
        (k, 128 * k),
        (k, 1 << 20),
        (20 * k, 1 << 20),
        (128 * k, 1 << 20),
    ];
    let cases = same
        .map(|n| (n, n, false))
        .into_iter()
        .chain(skewed.map(|(a, b)| (a, b, false)))
        .chain([(128 * k, 128 * k, true), (1 << 20, 1 << 20, true)]);
    for (n, m, grouped) in cases {
        let make = if grouped { clustered } else { uniform };
        let (va, vb) = (make(&mut rng, n), make(&mut rng, m));
        let (a, b) = (Sets::new(&va), Sets::new(&vb));

        // Contestants take turns, and each is credited with its best round.
        let mut ns = [f64::MAX; 6];
        let mut out = Vec::new();
        for _ in 0..4 {
            let s = best(|| a.strata.intersection_len(&b.strata) as u64);
            let r = best(|| a.roaring.intersection_len(&b.roaring));
            let c = best(|| a.croaring.and_cardinality(&b.croaring));
            assert!(s.1 == r.1 && r.1 == c.1);
            let sl = best(|| {
                out.clear();
                a.strata.intersect_into(&b.strata, &mut out);
                out.len()
            });
            let rl = best(|| (&a.roaring & &b.roaring).iter().collect::<Vec<u32>>());
            let cl = best(|| a.croaring.and(&b.croaring).to_vec());
            assert!(out == rl.1 && rl.1 == cl.1);
            for (ns, t) in ns.iter_mut().zip([s.0, r.0, c.0, sl.0, rl.0, cl.0]) {
                *ns = ns.min(t);
            }
        }
        let [s, r, c, sl, rl, cl] = ns;

        let wide: Vec<u64> = va.iter().map(|&x| x as u64).collect();
        let bits = |bytes: usize| bytes as f64 * 8.0 / va.len() as f64;
        println!(
            "| {}{} | {} | {:.2} us | {:.2}x | {:.2}x | {:.2} us | {:.2}x | {:.2}x | {:.1} | {:.1} | {:.1} |",
            va.len(),
            if grouped { " grouped" } else { "" },
            vb.len(),
            s / 1e3,
            r / s,
            c / s,
            sl / 1e3,
            rl / sl,
            cl / sl,
            a.strata.bits_per_element(),
            EliasFano::from_sorted(&wide).bits_per_element(),
            bits(a.roaring.serialized_size()),
        );
    }
}

/// An index file of many posting lists. Each query opens two of them where they lie in the mapped
/// file and intersects them, as a search daemon does that keeps nothing decoded.
pub fn postings() {
    const LISTS: usize = 4000;
    const DOCS: f64 = 4e6;
    let scratch = Scratch::new("postings");
    let mut rng = Rng(2);
    let lists: Vec<Vec<u32>> = (0..LISTS)
        .map(|rank| {
            let n = (DOCS / 8.0 / (rank as f64 + 1.0).powf(0.9)) as usize + 1;
            let mut v: Vec<u32> = (0..n).map(|_| rng.below(DOCS as u64) as u32).collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();
    let total: usize = lists.iter().map(Vec::len).sum();

    // Every format is padded to 64 bytes per list, which images require.
    let pack = |name: &str, encode: &dyn Fn(&[u32]) -> Vec<u8>| {
        let mut ends = vec![0];
        let path = scratch.path(name);
        write_atomic(&path, |w| {
            for list in &lists {
                let mut bytes = encode(list);
                bytes.resize(bytes.len().next_multiple_of(64), 0);
                w.write_all(&bytes)?;
                ends.push(ends.last().unwrap() + bytes.len());
            }
            Ok(())
        })
        .unwrap();
        // SAFETY: only this process knows the file, and it does not change it.
        (unsafe { Image::map(&path) }.unwrap(), ends)
    };
    let strata = pack("strata", &|v| {
        let mut bytes = Vec::new();
        StrataBitmap::from_sorted(v)
            .write_image(&mut bytes as &mut dyn Write)
            .unwrap();
        bytes
    });
    let portable = pack("roaring", &|v| {
        let mut bytes = Vec::new();
        Sets::new(v).roaring.serialize_into(&mut bytes).unwrap();
        bytes
    });

    let queries: Vec<(usize, usize)> = (0..20_000)
        .map(|_| {
            // Skewed towards the long lists, as query terms are.
            let mut pick = || (LISTS as f64).powf(rng.below(1 << 30) as f64 / (1u64 << 30) as f64);
            (pick() as usize - 1, pick() as usize - 1)
        })
        .collect();

    println!("\n## postings: {LISTS} lists, {total} document ids, two lists opened per query\n");
    println!("| format | file | median query | mean query |");
    println!("|---|---:|---:|---:|");
    let mut expected = None;
    let mut row = |name: &str, bytes: usize, query: &mut dyn FnMut(usize, usize) -> u64| {
        let mut times = vec![f64::MAX; queries.len()];
        let mut sum = 0;
        for _ in 0..3 {
            sum = 0;
            for (t, &(a, b)) in times.iter_mut().zip(&queries) {
                let start = Instant::now();
                sum += query(a, b);
                *t = t.min(start.elapsed().as_nanos() as f64);
            }
        }
        assert_eq!(*expected.get_or_insert(sum), sum);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "| {name} | {:.1} MB | {:.2} us | {:.2} us |",
            bytes as f64 / 1e6,
            median(times) / 1e3,
            mean / 1e3
        );
    };
    let slice = |(image, ends): &(Image, Vec<usize>), i: usize| {
        ends[i]..ends[i + 1].min(image.as_bytes().len())
    };

    let open = |i| StrataBitmap::from_image(&strata.0.slice(slice(&strata, i)).unwrap()).unwrap();
    let mut out = Vec::new();
    row(
        "StrataBitmap images",
        strata.0.as_bytes().len(),
        &mut |a, b| {
            out.clear();
            open(a).intersect_into(&open(b), &mut out);
            out.iter().map(|&x| x as u64).sum()
        },
    );
    let bytes = |i| &portable.0.as_bytes()[slice(&portable, i)];
    row(
        "croaring views",
        portable.0.as_bytes().len(),
        &mut |a, b| {
            // SAFETY: the bytes are a serialized bitmap, and stay mapped and unchanged.
            let view = |i| unsafe { BitmapView::deserialize::<Portable>(bytes(i)) };
            view(a)
                .and(&view(b))
                .to_vec()
                .iter()
                .map(|&x| x as u64)
                .sum()
        },
    );
    row(
        "roaring, deserialized",
        portable.0.as_bytes().len(),
        &mut |a, b| {
            let read = |i| RoaringBitmap::deserialize_unchecked_from(bytes(i)).unwrap();
            (read(a) & read(b)).iter().map(|x| x as u64).sum()
        },
    );
}
