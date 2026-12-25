//! Term resolution and exact document intersections, including lookup costs.
use crate::{Rng, Scratch, compare};
use mouklib::image::{Image, Mappable, write_atomic};
use mouklib::search::{InvertedIndex, Layout, PostingList};
use roaring::RoaringBitmap;
use std::time::Instant;

const COMMON: usize = 64;
const RARE: usize = 8192;

struct Packed {
    keys: Vec<u8>,
    docs: Vec<u32>,
    offsets: Vec<[u32; 2]>,
}

impl Packed {
    fn new(lists: &[(String, Vec<u32>)]) -> Self {
        let mut keys = Vec::new();
        let mut docs = Vec::new();
        let mut offsets = vec![[0, 0]];
        for (term, ids) in lists {
            keys.extend_from_slice(term.as_bytes());
            docs.extend_from_slice(ids);
            offsets.push([
                keys.len().try_into().unwrap(),
                docs.len().try_into().unwrap(),
            ]);
        }
        Self {
            keys,
            docs,
            offsets,
        }
    }

    fn lookup(&self, term: &[u8]) -> usize {
        let key =
            |i: usize| &self.keys[self.offsets[i][0] as usize..self.offsets[i + 1][0] as usize];
        let (mut lo, mut hi) = (0, self.offsets.len() - 1);
        while lo < hi {
            let mid = lo.midpoint(hi);
            match key(mid).cmp(term) {
                std::cmp::Ordering::Equal => return mid,
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        panic!("benchmark queried a missing term");
    }

    fn get(&self, term: &[u8]) -> &[u32] {
        let i = self.lookup(term);
        &self.docs[self.offsets[i][1] as usize..self.offsets[i + 1][1] as usize]
    }
}

fn count(a: &[u32], b: &[u32]) -> usize {
    let (short, mut rest) = if a.len() < b.len() { (a, b) } else { (b, a) };
    if short.len() * 16 < rest.len() {
        return short
            .iter()
            .filter(|id| rest.binary_search(id).is_ok())
            .count();
    }
    let mut n = 0;
    for &x in short {
        while rest.first().is_some_and(|&y| y < x) {
            rest = &rest[1..];
        }
        n += usize::from(rest.first() == Some(&x));
    }
    n
}

pub fn run() {
    let mut rng = Rng(107);
    let lists: Vec<_> = (0..COMMON + RARE)
        .map(|i| {
            let draws = if i < COMMON { 16_384 } else { 12 };
            let mut docs: Vec<_> = (0..draws).map(|_| rng.below(1 << 18) as u32).collect();
            docs.sort_unstable();
            docs.dedup();
            (format!("catalog/tag/{i:05}"), docs)
        })
        .collect();
    let packed = Packed::new(&lists);
    let roaring: Vec<_> = lists
        .iter()
        .map(|(_, v)| RoaringBitmap::from_sorted_iter(v.iter().copied()).unwrap())
        .collect();
    let start = Instant::now();
    let built = InvertedIndex::from_sorted(&lists, Layout::Strata);
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    let scratch = Scratch::new("inverted");
    let path = scratch.path("tags.img");
    let size = write_atomic(&path, |w| built.write_image(w)).unwrap();
    drop(built);
    // SAFETY: no other process writes this private file, and the mapping
    // and all opened lists drop before Scratch deletes the file.
    let image = unsafe { Image::map(&path).unwrap() };
    image.verify().unwrap();
    let index = InvertedIndex::from_image(&image).unwrap();
    let mut bitmaps = 0;
    for (term, docs) in &lists {
        let view = index.get(term.as_bytes()).unwrap();
        bitmaps += usize::from(matches!(view, PostingList::Bitmap(_)));
        assert!(view.iter().eq(docs.iter().copied()));
    }
    let vocabulary = packed.keys.len() + size_of_val(&packed.offsets[..]);
    let plain = vocabulary + size_of_val(&packed.docs[..]);
    let portable = vocabulary
        + roaring
            .iter()
            .map(RoaringBitmap::serialized_size)
            .sum::<usize>();
    println!(
        "## Inverted index, {} terms, {} postings, {bitmaps} bitmaps, {build_ms:.2} ms build",
        lists.len(),
        packed.docs.len()
    );
    println!("packed {plain} bytes, roaring {portable} bytes, mapped {size} bytes");
    println!("workload,method,ns_per_query");
    for (op, common_a, common_b, n) in [
        ("common_common", true, true, 256),
        ("common_rare", true, false, 2048),
        ("rare_rare", false, false, 4096),
    ] {
        let mut choose = |common| {
            let i = if common {
                rng.below(COMMON as u64) as usize
            } else {
                COMMON + rng.below(RARE as u64) as usize
            };
            lists[i].0.as_bytes()
        };
        let pairs: Vec<_> = (0..n)
            .map(|_| {
                let a = choose(common_a);
                let mut b = choose(common_b);
                while a == b {
                    b = choose(common_b);
                }
                (a, b)
            })
            .collect();
        let plain = |&(a, b): &(&[u8], &[u8])| count(packed.get(a), packed.get(b));
        let want: Vec<_> = pairs.iter().map(plain).collect();
        for (&(a, b), &n) in pairs.iter().zip(&want) {
            let hits = index.search_all(&[a, b]);
            assert_eq!(hits.len(), n);
            assert!(hits.windows(2).all(|x| x[0] < x[1]));
            let (x, y) = (packed.get(a), packed.get(b));
            assert!(
                hits.iter()
                    .all(|id| x.binary_search(id).is_ok() && y.binary_search(id).is_ok())
            );
        }
        compare(
            op,
            &pairs,
            &want,
            &mut [
                ("packed", &mut { plain }),
                ("roaring", &mut |&(a, b)| {
                    roaring[packed.lookup(a)].intersection_len(&roaring[packed.lookup(b)]) as usize
                }),
                ("mapped", &mut |&(a, b)| index.intersection_len(a, b)),
            ],
        );
    }
}
