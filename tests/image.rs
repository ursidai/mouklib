//! Images: every structure must behave the same in place as on the heap, and damaged files must be
//! rejected or, at worst, answer wrongly. They must never read out of bounds.

use std::panic::{AssertUnwindSafe, catch_unwind};

use mouklib::alias_table::AliasTable;
use mouklib::dictionary::LoudsDictionary;
use mouklib::elias_fano::EliasFano;
use mouklib::filter::{BinaryFuse8, BinaryFuse16};
use mouklib::frozen::{FrozenMapU64, FrozenSetU64, MphfU64};
use mouklib::graph::{CsrGraph, bridges};
use mouklib::hybrid::HybridBitVec;
use mouklib::image::{
    Advice, Bundle, BundleWriter, Image, ImageError, Load, Mappable, SharedSlice, Store,
    write_atomic,
};
use mouklib::pgm::PgmIndex;
use mouklib::range_filter::GrafiteFilter;
use mouklib::search::InvertedIndex;
use mouklib::strata::{Layout, StrataBitmap};
use mouklib::stree::{STreeU32, STreeU64};
use mouklib::wavelet::{TimeSeriesU32, WaveletMatrixU32};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mouklib::hash::mix64(self.0)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((self.next() as u128 * n as u128) >> 64) as u64
    }
}

struct Temp(std::path::PathBuf);
impl Temp {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("mouklib-{}-{name}.img", std::process::id())))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Sorted inputs with the shapes that stress section sizes: empty, tiny, dense, sparse, extremes.
fn inputs() -> Vec<Vec<u64>> {
    let mut r = Rng(1);
    let mut v = vec![
        vec![],
        vec![0],
        vec![u64::MAX],
        vec![0, u64::MAX],
        vec![7; 300],
    ];
    for n in [15, 16, 17, 64, 65, 255, 256, 257, 4_097, 20_000] {
        for shift in [0, 20, 44, 58] {
            let mut x: Vec<u64> = (0..n).map(|_| r.next() >> shift).collect();
            x.sort_unstable();
            v.push(x);
        }
    }
    v
}

fn image_of(value: &impl Mappable) -> Vec<u8> {
    let mut bytes = Vec::new();
    let n = value.write_image(&mut bytes).unwrap();
    assert_eq!(n as usize, bytes.len());
    assert_eq!(bytes.len() % 64, 0);
    bytes
}

fn check_ef(ef: &EliasFano, v: &[u64], r: &mut Rng) {
    assert_eq!(ef.len(), v.len());
    assert!(ef.iter().eq(v.iter().copied()));
    assert_eq!(ef.get(v.len()), None);
    for _ in 0..200.min(v.len() * 4) {
        let i = r.below(v.len() as u64) as usize;
        assert_eq!(ef.get(i), Some(v[i]));
        let t = v[i].wrapping_add(r.below(3)).wrapping_sub(1);
        let at = v.partition_point(|&x| x < t);
        assert_eq!(ef.next_geq(t), v.get(at).map(|&x| (at, x)));
    }
}

fn check_tree(t: &STreeU64, v: &[u64], r: &mut Rng) {
    assert_eq!(t.len(), v.len());
    let queries: Vec<u64> = (0..100)
        .map(|_| match v.len() {
            0 => r.next(),
            n => v[r.below(n as u64) as usize]
                .wrapping_add(r.below(3))
                .wrapping_sub(1),
        })
        .chain([0, u64::MAX])
        .collect();
    let want: Vec<usize> = queries
        .iter()
        .map(|&q| v.partition_point(|&x| x < q))
        .collect();
    assert_eq!(t.lower_bound_batch(&queries), want);
    for (&q, &w) in queries.iter().zip(&want) {
        assert_eq!(t.lower_bound(q), w);
        assert_eq!(t.get(w), v.get(w).copied());
    }
}

fn check_tree32(t: &STreeU32, v: &[u32], r: &mut Rng) {
    assert_eq!(t.len(), v.len());
    let queries: Vec<u32> = (0..100)
        .map(|_| r.next() as u32 >> r.below(32))
        .chain([0, u32::MAX])
        .collect();
    let want: Vec<usize> = queries
        .iter()
        .map(|&q| v.partition_point(|&x| x < q))
        .collect();
    assert_eq!(t.lower_bound_batch(&queries), want);
    for (&q, &w) in queries.iter().zip(&want) {
        assert_eq!(t.lower_bound(q), w);
        assert_eq!(t.get(w), v.get(w).copied());
    }
}

#[test]
fn many_structures_share_one_mapped_file() {
    let file = Temp::new("concat");
    let inputs = inputs();
    let narrow = |v: &[u64]| {
        let mut n: Vec<u32> = v.iter().map(|&x| x as u32).collect();
        n.sort_unstable();
        n
    };
    let mut ends = Vec::new();
    write_atomic(&file.0, |w| {
        let mut at = 0;
        for v in &inputs {
            let n = narrow(v);
            at += EliasFano::from_sorted(v).write_image(w)?;
            ends.push(at as usize);
            at += STreeU64::from_sorted(v).write_image(w)?;
            ends.push(at as usize);
            at += STreeU32::from_sorted(&n).write_image(w)?;
            ends.push(at as usize);
            at += StrataBitmap::from_sorted(&n).write_image(w)?;
            ends.push(at as usize);
        }
        Ok(())
    })
    .unwrap();

    // SAFETY: only this test touches the file, and it never modifies it in place.
    let mapped = unsafe { Image::map(&file.0) }.unwrap();
    assert_eq!(
        mapped.is_mapped(),
        cfg!(all(unix, target_pointer_width = "64"))
    );
    mapped.advise(Advice::Random).unwrap();
    mapped.advise(Advice::WillNeed).unwrap();
    let read = Image::read(&file.0).unwrap();
    assert_eq!(mapped.as_bytes(), read.as_bytes());
    // The mapping outlives the name of the file.
    drop(file);

    let mut r = Rng(2);
    for image in [mapped, read] {
        let mut start = 0;
        let mut parts = ends.iter().map(|&end| {
            let s = image.slice(start..).unwrap();
            start = end;
            s
        });
        ends.iter().fold(0, |start, &end| {
            (image.slice(start..).unwrap().verify().unwrap(), end).1
        });
        let mut opened = Vec::new();
        for v in &inputs {
            let ef = EliasFano::from_image(&parts.next().unwrap()).unwrap();
            let t64 = STreeU64::from_image(&parts.next().unwrap()).unwrap();
            let t32 = STreeU32::from_image(&parts.next().unwrap()).unwrap();
            let bitmap = StrataBitmap::from_image(&parts.next().unwrap()).unwrap();
            opened.push((v, ef, t64, t32, bitmap));
        }
        drop(parts);
        // Whatever was opened keeps the storage alive.
        drop(image);
        for (v, ef, t64, t32, bitmap) in opened {
            let mut n = narrow(v);
            check_ef(&ef, v, &mut r);
            check_tree(&t64, v, &mut r);
            check_tree32(&t32, &n, &mut r);
            n.dedup();
            assert_eq!(bitmap.to_vec(), n);
        }
    }
}

#[test]
fn headers_are_checked() {
    let v: Vec<u64> = (0..5_000).map(|i| i * 37).collect();
    let good = image_of(&EliasFano::from_sorted(&v));
    let open = |b: &[u8]| EliasFano::from_image(&Image::copy_from(b)).map(drop);
    assert_eq!(open(&good), Ok(()));
    for cut in [0, 1, 63, 64, 128, good.len() - 64, good.len() - 1] {
        assert_eq!(open(&good[..cut]), Err(ImageError::Truncated), "{cut}");
    }
    for byte in 0..64 {
        let mut bad = good.clone();
        bad[byte] ^= 0x10;
        assert!(open(&bad).is_err(), "header byte {byte}");
    }
    assert_eq!(
        STreeU64::from_image(&Image::copy_from(&good)).err(),
        Some(ImageError::WrongKind)
    );
    let shifted = Image::copy_from(&[&[0u8; 8][..], &good].concat());
    assert_eq!(
        EliasFano::from_image(&shifted.slice(8..).unwrap()).err(),
        Some(ImageError::Misaligned)
    );
    assert!(shifted.slice(8..good.len() + 9).is_none());
}

/// A structure of the user's: weighted words, sorted.
struct Dictionary {
    ends: EliasFano,
    letters: SharedSlice<u8>,
    weights: SharedSlice<[f32; 2]>,
}

impl Mappable for Dictionary {
    const KIND: [u8; 4] = *b"dict";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.letters.len() as u64);
        out.slice(&self.letters);
        out.nested(&self.ends);
        out.word(self.weights.len() as u64);
        out.slice(&self.weights);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let letters = from.size()?;
        let letters = from.slice(letters)?;
        let ends = from.nested()?;
        let weights = from.size()?;
        Ok(Self {
            letters,
            ends,
            weights: from.slice(weights)?,
        })
    }
}

type Probe = Box<dyn Fn(&Image) -> Result<Vec<u64>, ImageError> + Send + Sync>;

struct Case {
    name: String,
    image: Vec<u8>,
    /// Everything observable about the structure in an image, as numbers.
    probe: Probe,
    want: Vec<u64>,
}

fn case<M: Mappable>(
    name: String,
    value: M,
    probe: impl Fn(&M) -> Vec<u64> + Send + Sync + 'static,
) -> Case {
    let (image, want) = (image_of(&value), probe(&value));
    Case {
        name,
        image,
        probe: Box::new(move |i| M::from_image(i).map(|m| probe(&m))),
        want,
    }
}

/// Every type that can be mapped, over inputs of many sizes.
fn cases() -> Vec<Case> {
    // Damaged structures may panic; go on with the next query.
    fn all<T>(queries: impl IntoIterator<Item = T>, f: impl Fn(T) -> u64) -> Vec<u64> {
        let one = |q| catch_unwind(AssertUnwindSafe(|| f(q))).unwrap_or(u64::MAX - 1);
        queries.into_iter().map(one).collect()
    }
    let mut r = Rng(3);
    let mut out = Vec::new();
    for v in inputs() {
        let n = v.len();
        let narrow: Vec<u32> = v.iter().map(|&x| (x >> 32) as u32).collect();
        let near = |&x: &u64| [x.wrapping_sub(1), x, x.wrapping_add(1)];
        let queries: Vec<u64> = v
            .iter()
            .step_by(n / 40 + 1)
            .flat_map(near)
            .chain([0, 1 << 40, !0])
            .collect();
        let q32: Vec<u32> = queries.iter().map(|&q| (q >> 32) as u32).collect();
        let name = |s: &str| format!("{s} of {n}");

        let q = queries.clone();
        out.push(case(
            name("EliasFano"),
            EliasFano::from_sorted(&v),
            move |s| {
                let mut a = all(&q, |&q| s.next_geq(q).map_or(!0, |(i, x)| x ^ i as u64));
                a.extend(all(0..n, |i| s.get(i).unwrap_or(7)));
                a.extend(all([()], |()| s.iter().count() as u64));
                a
            },
        ));
        let bits = n * 64;
        let positions: Vec<_> = queries.iter().map(|&q| q as usize % (bits + 1)).collect();
        out.push(case(
            name("HybridBitVec"),
            HybridBitVec::from_words(&v, bits),
            move |s| {
                let mut a = all(&positions, |&i| s.get(i).map_or(!0, u64::from));
                a.extend(all(&positions, |&i| s.rank1(i) as u64));
                a.extend(all(&positions, |&i| s.select1(i).map_or(!0, |x| x as u64)));
                a.extend(all(&positions, |&i| s.select0(i).map_or(!0, |x| x as u64)));
                a
            },
        ));
        let names: Vec<_> = v.iter().map(|x| x.to_be_bytes()).collect();
        let key = names.get(n / 2).copied().unwrap_or_default();
        out.push(case(
            name("LoudsDictionary"),
            LoudsDictionary::from_keys(&names),
            move |s| {
                let mut a = all([0, 2, 8], |i| s.get(&key[..i]).map_or(!0, u64::from));
                a.extend(all([0, 3, 8], |i| {
                    let r = s.prefix_range(&key[..i]);
                    u64::from(r.start) << 32 | u64::from(r.end)
                }));
                a.extend(all([0, s.len() as u32 / 2], |i| {
                    s.key(i)
                        .map_or(!0, |v| u64::from_be_bytes(v.try_into().unwrap()))
                }));
                a
            },
        ));
        let pairs: Vec<_> = narrow
            .iter()
            .enumerate()
            .map(|(i, &x)| (if i % 3 == 0 { "tag/a" } else { "tag/b" }, x))
            .collect();
        out.push(case(
            name("InvertedIndex"),
            InvertedIndex::from_pairs(&pairs),
            |s| {
                let mut a = all([0, 1, 2], |i| s.postings(i).map_or(!0, |p| p.len() as u64));
                a.extend(all([()], |()| {
                    s.search_all(&["tag/a", "tag/b"]).len() as u64
                }));
                a.extend(all([()], |()| s.search_prefix(b"tag/").len() as u64));
                a
            },
        ));
        let values: Vec<_> = v.iter().map(|&x| x as u32).collect();
        out.push(case(
            name("WaveletMatrixU32"),
            WaveletMatrixU32::new(&values),
            move |s| {
                let mut a = all([0, n / 2, n], |i| s.get(i).map_or(!0, u64::from));
                a.extend(all([0, 7, u32::MAX], |x| s.rank(x, n) as u64));
                a.extend(all([0, 7, u32::MAX], |x| {
                    s.select(x, 0).map_or(!0, |i| i as u64)
                }));
                a
            },
        ));
        let mid = v.get(n / 2).copied().unwrap_or(0);
        out.push(case(
            name("TimeSeriesU32"),
            TimeSeriesU32::from_sorted(&v, &values),
            move |s| {
                let mut a = all([0, mid, u64::MAX], |t| s.count(t.., 4..=999) as u64);
                a.extend(all([0, n / 2, n], |k| {
                    s.kth_smallest(..=mid, k).map_or(!0, u64::from)
                }));
                a
            },
        ));
        let q = queries.clone();
        out.push(case(
            name("STreeU64"),
            STreeU64::from_sorted(&v),
            move |s| {
                let mut a = all(&q, |&q| s.lower_bound(q) as u64);
                a.extend(all([()], |()| {
                    s.lower_bound_batch(&q).iter().sum::<usize>() as u64
                }));
                a
            },
        ));
        let q = q32.clone();
        out.push(case(
            name("STreeU32"),
            STreeU32::from_sorted(&narrow),
            move |s| {
                let mut a = all(&q, |&q| s.lower_bound(q) as u64);
                a.extend(all([()], |()| {
                    s.lower_bound_batch(&q).iter().sum::<usize>() as u64
                }));
                a
            },
        ));
        for layout in [Layout::Strata, Layout::Sliced] {
            let q = q32.clone();
            out.push(case(
                name("StrataBitmap"),
                StrataBitmap::with_layout(&narrow, layout),
                move |s| {
                    let mut a = all(&q, |&q| s.contains(q) as u64);
                    a.push(s.len() as u64 ^ (s.layout() == layout) as u64);
                    a.extend(s.to_vec().iter().map(|&x| x as u64));
                    a
                },
            ));
        }
        let (q, keys) = (queries.clone(), v.clone());
        out.push(case(name("PgmIndex"), PgmIndex::build(&v, 8), move |s| {
            let mut a = all(&q, |&q| s.lower_bound(&keys, q) as u64);
            let mut batch = vec![0; q.len()];
            a.extend(all([()], |()| s.approximate_range(q[0]).1 as u64));
            let _ = catch_unwind(AssertUnwindSafe(|| {
                s.lower_bound_batch_into(&keys, &q, &mut batch)
            }));
            a.extend(batch.iter().map(|&x| x as u64));
            a
        }));
        let mut unique = v.clone();
        unique.dedup();
        let q = queries.clone();
        out.push(case(
            name("MphfU64"),
            MphfU64::try_from_keys(&unique).unwrap(),
            move |s| {
                q.iter()
                    .map(|&k| s.index(k).map_or(!0, |i| i as u64))
                    .collect()
            },
        ));
        let q = queries.clone();
        out.push(case(
            name("FrozenSetU64"),
            FrozenSetU64::try_from_keys(&unique).unwrap(),
            move |s| {
                let mut out = vec![false; q.len()];
                s.contains_batch_into(&q, &mut out);
                out.into_iter().map(u64::from).collect()
            },
        ));
        let pairs: Vec<_> = unique.iter().map(|&k| (k, k.rotate_left(17))).collect();
        let q = queries.clone();
        out.push(case(
            name("FrozenMapU64"),
            FrozenMapU64::try_from_pairs(pairs).unwrap(),
            move |s| {
                let mut out = vec![None; q.len()];
                s.get_batch_into(&q, &mut out);
                out.into_iter().map(|v| v.unwrap_or(0)).collect()
            },
        ));
        let q = queries.clone();
        out.push(case(
            name("BinaryFuse8"),
            BinaryFuse8::from_keys(&v),
            move |s| {
                q.iter()
                    .map(|q| s.contains(q) as u64)
                    .chain([s.len() as u64])
                    .collect()
            },
        ));
        let q = queries.clone();
        out.push(case(
            name("BinaryFuse16"),
            BinaryFuse16::from_hashes(&mut v.clone()),
            move |s| {
                q.iter()
                    .map(|&q| s.contains_hash(q) as u64)
                    .chain([s.len() as u64])
                    .collect()
            },
        ));
        let q = queries.clone();
        out.push(case(
            name("GrafiteFilter"),
            GrafiteFilter::build(&v, 14),
            move |s| {
                let mut a = all(&q, |&q| {
                    s.may_contain_range(q, q.saturating_add(q % 50)) as u64
                });
                a.push(s.len() as u64);
                a
            },
        ));
        out.push(case(
            name("SharedSlice"),
            SharedSlice::from(v.clone()),
            |s| s.to_vec(),
        ));

        let vertices = n.min(3_000) as u32 + 1;
        let edges: Vec<_> = (0..n)
            .map(|_| [0; 2].map(|_| r.below(vertices as u64) as u32))
            .collect();
        let edges: Vec<(u32, u32)> = edges.into_iter().map(|[a, b]| (a, b)).collect();
        out.push(case(
            name("CsrGraph"),
            CsrGraph::from_undirected_edges(vertices as usize, &edges),
            move |s| {
                let mut a = all(0..vertices, |u| {
                    s.neighbors(u).iter().map(|&v| v as u64 + 1).product()
                });
                a.extend(all([()], |()| s.count_triangles()));
                a.extend(all([()], |()| bridges(s).len() as u64));
                a.extend(all(1..vertices, |u| {
                    s.common_neighbors_count(u, u - 1) as u64
                }));
                a
            },
        ));
        let edges: Vec<_> = edges
            .iter()
            .zip(&v)
            .map(|(&(a, b), &w)| (a, b, w))
            .collect();
        let g = CsrGraph::from_weighted_directed_edges(vertices as usize, &edges);
        out.push(case(name("weighted CsrGraph"), g, move |s| {
            all(0..vertices, |u| {
                s.edge_weights(u).unwrap().iter().fold(1, |a, &w| a ^ w)
            })
        }));
        if n > 0 {
            let weights: Vec<f64> = v.iter().map(|&x| x as f64 + 1.0).collect();
            let q = queries.clone();
            out.push(case(
                name("AliasTable"),
                AliasTable::from_weights(&weights),
                move |s| {
                    q.iter()
                        .map(|&q| s.sample_u64(q.wrapping_mul(0x9e37_79b9_7f4a_7c15)) as u64)
                        .collect()
                },
            ));
        }
        let mut end = 0;
        let ends: Vec<u64> = v.iter().map(|&x| (end += x % 9, end).1).collect();
        let dictionary = Dictionary {
            ends: EliasFano::from_sorted(&ends),
            letters: (0..end).map(|i| i as u8).collect::<Vec<_>>().into(),
            weights: v
                .iter()
                .map(|&x| [x as f32, 1.0 / (x as f32 + 1.0)])
                .collect::<Vec<_>>()
                .into(),
        };
        out.push(case(name("Dictionary"), dictionary, move |s| {
            all(0..n, |i| {
                let start = if i == 0 {
                    0
                } else {
                    s.ends.get(i - 1).unwrap()
                };
                let word = &s.letters[start as usize..s.ends.get(i).unwrap() as usize];
                let sum = word
                    .iter()
                    .fold(0, |a: u64, &b| a.wrapping_mul(31) + b as u64);
                sum ^ s.weights[i][0].to_bits() as u64 ^ (s.weights[i][1].to_bits() as u64) << 32
            })
        }));
    }
    out
}

/// Silence the panics that damaged images may cause.
fn without_panic_messages<R>(f: impl FnOnce() -> R) -> R {
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let r = f();
    std::panic::set_hook(hook);
    r
}

#[test]
fn a_bundle_holds_every_type() {
    let file = Temp::new("bundle");
    let cases = cases();
    let size = write_atomic(&file.0, |w| {
        w.write_all(&[1; 64])?;
        let mut bundle = BundleWriter::new(w);
        for (i, c) in cases.iter().enumerate() {
            bundle.add(format!("{} #{i}", c.name), &Raw(Image::copy_from(&c.image)))?;
        }
        bundle.add([0xFF, 0x00], &SharedSlice::from(vec![1.5f64]))?;
        bundle.finish()
    })
    .unwrap();
    // SAFETY: only this test touches the file, and it never modifies it in place.
    let image = unsafe { Image::map(&file.0) }.unwrap();
    assert_eq!(size as usize + 64, image.as_bytes().len());
    let bundle = Bundle::open(&image).unwrap();
    bundle.verify().unwrap();
    assert_eq!(bundle.len(), cases.len() + 1);
    assert!(bundle.iter().map(|(k, _)| k).is_sorted());
    for (i, c) in cases.iter().enumerate() {
        let raw = bundle.image(format!("{} #{i}", c.name)).unwrap();
        let raw = Raw::from_image(&raw).unwrap().0;
        assert_eq!((c.probe)(&raw).unwrap(), c.want, "{}", c.name);
    }
    let number: SharedSlice<f64> = bundle.get([0xFF, 0x00]).unwrap().unwrap();
    assert_eq!(number[..], [1.5]);
    assert_eq!(
        bundle.get::<EliasFano>([0xFF, 0x00]).err(),
        Some(ImageError::WrongKind)
    );
    assert_eq!(
        bundle.get::<SharedSlice<u8>>([0xFF, 0x00]).err(),
        Some(ImageError::WrongKind)
    );
    assert!(bundle.get::<EliasFano>("none").unwrap().is_none());

    let bytes = image.as_bytes();
    for cut in [0, 63, 64, bytes.len() - 64, bytes.len() - 1] {
        assert!(
            Bundle::open(&Image::copy_from(&bytes[..cut])).is_err(),
            "{cut}"
        );
    }
    let mut sink = Vec::new();
    let mut twice = BundleWriter::new(&mut sink);
    twice.add("a", &number).unwrap();
    twice.add("a", &number).unwrap();
    assert!(twice.finish().is_err());
    let mut empty = Vec::new();
    BundleWriter::new(&mut empty).finish().unwrap();
    assert!(Bundle::open(&Image::copy_from(&empty)).unwrap().is_empty());
}

/// Bytes that happen to be an image, stored as one array.
struct Raw(Image);
impl Mappable for Raw {
    const KIND: [u8; 4] = *b"raw ";
    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.0.as_bytes().len() as u64);
        out.slice(self.0.as_bytes());
    }
    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = from.size()?;
        Ok(Self(Image::copy_from(&from.slice::<u8>(len)?)))
    }
}

#[test]
fn damaged_payloads_are_memory_safe_and_detected() {
    let cases = cases();
    without_panic_messages(|| {
        std::thread::scope(|s| {
            for part in 0..4 {
                let cases = cases.iter().skip(part).step_by(4);
                s.spawn(move || cases.for_each(damage));
            }
        });
    });
}

fn damage(
    Case {
        name,
        image: good,
        probe,
        ..
    }: &Case,
) {
    let mut r = Rng(good.len() as u64);
    let span = (good.len() - 64) as u64;
    for round in 0..if span == 0 { 0 } else { 24 } {
        let mut bad = good.clone();
        for _ in 0..1 + round % 16 {
            // Aim half the damage at the end, where small sections are.
            let back = r.below(if round % 2 == 0 { span } else { span.min(256) }) as usize;
            let at = bad.len() - 1 - back;
            bad[at] = if round % 3 == 0 { 0xFF } else { r.next() as u8 };
        }
        let image = Image::copy_from(&bad);
        assert_eq!(image.verify().is_err(), bad != *good, "{name}");
        // Any answer, error, or panic is acceptable; reading out of bounds is not.
        let _ = catch_unwind(AssertUnwindSafe(|| std::hint::black_box(probe(&image))));
    }
}

#[test]
fn headers_of_every_type_are_checked() {
    for c in cases() {
        let mut r = Rng(c.image.len() as u64);
        for _ in 0..8 {
            let mut bad = c.image.clone();
            bad[r.below(64) as usize] ^= 1 << r.below(8);
            assert!((c.probe)(&Image::copy_from(&bad)).is_err(), "{}", c.name);
        }
        let cut = &c.image[..c.image.len() - 64];
        assert!((c.probe)(&Image::copy_from(cut)).is_err(), "{}", c.name);
    }
}

#[test]
fn write_atomic_replaces_or_leaves_alone() {
    let file = Temp::new("atomic");
    write_atomic(&file.0, |w| w.write_all(b"one")).unwrap();
    // SAFETY: the file is only ever replaced by rename.
    let old = unsafe { Image::map(&file.0) }.unwrap();
    assert!(
        write_atomic(&file.0, |w| {
            w.write_all(b"half")?;
            Err::<(), _>(std::io::Error::other("stop"))
        })
        .is_err()
    );
    assert_eq!(std::fs::read(&file.0).unwrap(), b"one");
    write_atomic(&file.0, |w| w.write_all(b"two!")).unwrap();
    assert_eq!(std::fs::read(&file.0).unwrap(), b"two!");
    assert_eq!(old.as_bytes(), b"one");
    let dir = file.0.parent().unwrap();
    let name = file.0.file_name().unwrap().to_str().unwrap().to_owned();
    let stray = std::fs::read_dir(dir).unwrap().filter(|e| {
        let n = e.as_ref().unwrap().file_name();
        n.to_str()
            .is_some_and(|n| n.contains(&name) && n.ends_with(".tmp"))
    });
    assert_eq!(stray.count(), 0);
}
