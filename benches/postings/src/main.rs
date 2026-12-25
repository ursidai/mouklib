//! Conjunctive queries of real users over the posting lists of a real collection: `StrataBitmap`
//! against the published designs closest to it, in their authors' own code.
//!
//! Every contestant writes the matching passage numbers to memory, holds its lists on the heap,
//! and runs on one thread. All answers are compared with a plain merge.

use std::hint::black_box;
use std::path::Path;
use std::time::Instant;
use std::{env, ffi::c_void, fs};

use croaring::Bitmap;
use croaring_sys as sys;
use mouklib::strata::{Layout, StrataBitmap};
use roaring::RoaringBitmap;

unsafe extern "C" {
    fn sliced_new() -> *mut c_void;
    fn sliced_push(p: *mut c_void, v: *const u32, n: usize) -> usize;
    fn sliced_and(p: *mut c_void, ids: *const u32, k: usize, out: *mut u32) -> usize;
    fn sliced_probe_and(p: *mut c_void, ids: *const u32, k: usize, out: *mut u32) -> usize;
    fn trie_new() -> *mut c_void;
    fn trie_push(p: *mut c_void, v: *const u32, n: usize, universe: u64) -> usize;
    fn trie_and(p: *mut c_void, ids: *const u32, k: usize) -> usize;
    fn trie_out(p: *mut c_void) -> *const u64;
    fn trie_plain_new(small: bool) -> *mut c_void;
    fn trie_plain_push(p: *mut c_void, v: *const u32, n: usize, universe: u64) -> usize;
    fn trie_plain_and(p: *mut c_void, ids: *const u32, k: usize) -> usize;
    fn trie_plain_out(p: *mut c_void) -> *const u64;
    fn pef_new(universe: u64) -> *mut c_void;
    fn pef_push(p: *mut c_void, v: *const u32, n: usize) -> usize;
    fn pef_and(p: *mut c_void, ids: *const u32, k: usize, out: *mut u32) -> usize;
}

struct Lists {
    universe: u32,
    lists: Vec<Vec<u32>>,
}

/// Where a contestant left its answer.
enum Out {
    Narrow(usize),
    Wide(*const u64, usize),
}

type Query = Box<dyn FnMut(&[u32], &mut Vec<u32>) -> Out>;

struct Contestant {
    name: &'static str,
    /// Bytes of each list.
    bytes: Vec<usize>,
    query: Query,
}

/// `out` has room for every passage and a vector more, which the C++ kernels may overwrite.
fn native(
    f: unsafe extern "C" fn(*mut c_void, *const u32, usize, *mut u32) -> usize,
    p: *mut c_void,
) -> Query {
    // SAFETY: `p` came from the constructor that belongs to `f`, and ids are below the list count.
    Box::new(move |q, out| Out::Narrow(unsafe { f(p, q.as_ptr(), q.len(), out.as_mut_ptr()) }))
}

fn shortest_first<T>(sets: &[T], q: &[u32], len: impl Fn(&T) -> u64) -> Vec<u32> {
    let mut q = q.to_vec();
    q.sort_by_key(|&i| len(&sets[i as usize]));
    q
}

/// Those whose name contains one of the comma-separated parts of `only`.
fn contestants(l: &Lists, only: &str) -> Vec<Contestant> {
    let u = l.universe as u64;
    let push = |f: &dyn Fn(&[u32]) -> usize| l.lists.iter().map(|v| f(v)).collect::<Vec<_>>();
    let mut all = Vec::new();
    let want = |name: &str| only.split(',').any(|part| name.contains(part));

    for (name, layout) in [
        ("StrataBitmap", Layout::Strata),
        ("StrataBitmap, sliced", Layout::Sliced),
    ] {
        if !want(name) {
            continue;
        }
        let sets: Vec<_> = l
            .lists
            .iter()
            .map(|v| StrataBitmap::with_layout(v, layout))
            .collect();
        all.push(Contestant {
            name,
            bytes: sets.iter().map(StrataBitmap::memory_bytes).collect(),
            query: Box::new(move |q, out| {
                out.clear();
                match q {
                    &[a, b] => sets[a as usize].intersect_into(&sets[b as usize], out),
                    _ => {
                        let q: Vec<_> = q.iter().map(|&i| &sets[i as usize]).collect();
                        StrataBitmap::intersect_many_into(&q, out);
                    }
                }
                Out::Narrow(out.len())
            }),
        });
    }

    if want("CRoaring") {
        let sets: Vec<_> = l
            .lists
            .iter()
            .map(|v| {
                let mut b = Bitmap::of(v);
                b.run_optimize();
                b.shrink_to_fit();
                b
            })
            .collect();
        all.push(Contestant {
            name: "CRoaring",
            bytes: sets
                .iter()
                .map(|b| b.get_serialized_size_in_bytes::<croaring::Portable>())
                .collect(),
            query: Box::new(move |q, out| {
                let q = shortest_first(&sets, q, Bitmap::cardinality);
                let mut r = sets[q[0] as usize].and(&sets[q[1] as usize]);
                for &i in &q[2..] {
                    r.and_inplace(&sets[i as usize]);
                }
                *out = r.to_vec();
                Out::Narrow(out.len())
            }),
        });
    }

    if want("CRoaring, our plan") {
        let sets: Vec<_> = l
            .lists
            .iter()
            .map(|v| {
                let mut b = Bitmap::of(v);
                b.run_optimize();
                b.shrink_to_fit();
                b
            })
            .collect();
        all.push(Contestant {
            name: "CRoaring, our plan",
            bytes: sets
                .iter()
                .map(|b| b.get_serialized_size_in_bytes::<croaring::Portable>())
                .collect(),
            // As `StrataBitmap` does it: test the matches of the two shortest lists against the
            // others, here with CRoaring's cached lookup.
            query: Box::new(move |q, out| {
                let q = shortest_first(&sets, q, Bitmap::cardinality);
                *out = sets[q[0] as usize].and(&sets[q[1] as usize]).to_vec();
                for &i in &q[2..] {
                    let set: *const Bitmap = &sets[i as usize];
                    // SAFETY: an all-zero context is the documented start, and `Bitmap` is a
                    // transparent wrapper of the C struct.
                    let mut ctx: sys::roaring_bulk_context_t = unsafe { std::mem::zeroed() };
                    out.retain(|&x| unsafe {
                        sys::roaring_bitmap_contains_bulk(set.cast(), &mut ctx, x)
                    });
                }
                Out::Narrow(out.len())
            }),
        });
    }

    if want("roaring crate") {
        let sets: Vec<_> = l
            .lists
            .iter()
            .map(|v| {
                let mut b = RoaringBitmap::from_sorted_iter(v.iter().copied()).unwrap();
                b.optimize();
                b
            })
            .collect();
        all.push(Contestant {
            name: "roaring crate",
            bytes: sets.iter().map(RoaringBitmap::serialized_size).collect(),
            query: Box::new(move |q, out| {
                let q = shortest_first(&sets, q, RoaringBitmap::len);
                let mut r = &sets[q[0] as usize] & &sets[q[1] as usize];
                for &i in &q[2..] {
                    r &= &sets[i as usize];
                }
                out.clear();
                out.extend(&r);
                Out::Narrow(out.len())
            }),
        });
    }

    // SAFETY: the pointers come from the matching constructors, and the slices are valid.
    unsafe {
        if want("Sliced") {
            let p = sliced_new();
            let bytes = push(&|v| sliced_push(p, v.as_ptr(), v.len()));
            all.push(Contestant {
                name: "Sliced, authors' plan",
                bytes: bytes.clone(),
                query: native(sliced_and, p),
            });
            all.push(Contestant {
                name: "Sliced, our plan",
                bytes,
                query: native(sliced_probe_and, p),
            });
        }
        if want("Trie, 64-bit leaves") {
            let p = trie_new();
            all.push(Contestant {
                name: "Trie, 64-bit leaves",
                bytes: push(&|v| trie_push(p, v.as_ptr(), v.len(), u)),
                query: Box::new(move |q, _| {
                    let n = trie_and(p, q.as_ptr(), q.len());
                    Out::Wide(trie_out(p), n)
                }),
            });
        }
        for (name, small) in [("Trie, plain", false), ("Trie, plain, small rank", true)] {
            if !want(name) {
                continue;
            }
            let p = trie_plain_new(small);
            all.push(Contestant {
                name,
                bytes: push(&|v| trie_plain_push(p, v.as_ptr(), v.len(), u)),
                query: Box::new(move |q, _| {
                    let n = trie_plain_and(p, q.as_ptr(), q.len());
                    Out::Wide(trie_plain_out(p), n)
                }),
            });
        }
        if want("Partitioned Elias-Fano") {
            let p = pef_new(u);
            all.push(Contestant {
                name: "Partitioned Elias-Fano",
                bytes: push(&|v| pef_push(p, v.as_ptr(), v.len())),
                query: native(pef_and, p),
            });
        }
    }
    all
}

fn merge(l: &Lists, q: &[u32]) -> Vec<u32> {
    let mut q: Vec<_> = q.iter().map(|&i| &l.lists[i as usize]).collect();
    q.sort_by_key(|v| v.len());
    let mut r = q[0].clone();
    for v in &q[1..] {
        let mut at = 0;
        r.retain(|x| {
            at += v[at..].partition_point(|y| y < x);
            v.get(at) == Some(x)
        });
    }
    r
}

fn load(dir: &Path, order: &str) -> (Lists, Vec<Vec<u32>>) {
    let bytes = fs::read(dir.join(format!("{order}.lists"))).expect("run the `index` binary first");
    let mut words = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| u32::from_le_bytes(b));
    let universe = words.next().unwrap();
    let mut lists = Vec::new();
    while let Some(n) = words.next() {
        lists.push(words.by_ref().take(n as usize).collect());
    }
    let queries = fs::read_to_string(dir.join("queries.ids")).unwrap();
    let queries = queries
        .lines()
        .map(|l| l.split_whitespace().map(|x| x.parse().unwrap()).collect());
    (Lists { universe, lists }, queries.collect())
}

fn main() {
    let order = env::args().nth(1).unwrap_or_else(|| "natural".into());
    let rounds: usize = env::args().nth(2).map_or(5, |r| r.parse().unwrap());
    let dir = Path::new(&env::var("POSTINGS_DIR").expect("POSTINGS_DIR")).join("data");
    // Every fourth query keeps a run near two minutes; the slowest contestants take most of it.
    let every: usize = env::args().nth(3).map_or(4, |e| e.parse().unwrap());
    let only = env::args().nth(4).unwrap_or_default();
    let (lists, queries) = load(&dir, &order);
    let queries: Vec<_> = queries.into_iter().step_by(every).collect();
    let lens: Vec<usize> = lists.lists.iter().map(Vec::len).collect();
    let mut all = contestants(&lists, &only);
    let mut out: Vec<u32> = vec![0; lists.universe as usize + 64];
    let room = out.len();

    // Check every answer once, untimed.
    let mut matches = 0;
    for q in &queries {
        let expected = merge(&lists, q);
        matches += expected.len();
        for c in &mut all {
            out.resize(room, 0);
            let same = match (c.query)(q, &mut out) {
                Out::Narrow(n) => out[..n] == expected[..],
                // SAFETY: the contestant's buffer stays as it is until its next query.
                Out::Wide(p, n) => unsafe { std::slice::from_raw_parts(p, n) }
                    .iter()
                    .copied()
                    .eq(expected.iter().map(|&x| x as u64)),
            };
            assert!(same, "{} got query {q:?} wrong", c.name);
        }
    }
    drop(lists);

    // Each contestant is credited with its best of all rounds, query by query.
    let mut ns = vec![vec![f64::MAX; queries.len()]; all.len()];
    for round in 0..rounds {
        for i in 0..all.len() {
            // Take turns in going first.
            let i = (i + round) % all.len();
            out.resize(room, 0);
            for (q, best) in queries.iter().zip(&mut ns[i]) {
                if out.capacity() < room {
                    out.reserve(room);
                }
                let start = Instant::now();
                black_box((all[i].query)(q, &mut out));
                *best = best.min(start.elapsed().as_nanos() as f64);
            }
        }
    }

    let postings: usize = lens.iter().sum();
    println!(
        "\n## {order}: {} lists, {postings} postings, {} queries, {matches} matches\n",
        lens.len(),
        queries.len()
    );
    println!("| | bits/posting | mean | median | p99 | 2 terms | 3 | 4-5 | 6-8 | 9-16 |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mean = |ns: &[f64], keep: &dyn Fn(usize) -> bool| {
        let kept: Vec<f64> = (0..ns.len()).filter(|&i| keep(i)).map(|i| ns[i]).collect();
        kept.iter().sum::<f64>() / kept.len() as f64 / 1e3
    };
    for (c, ns) in all.iter().zip(&ns) {
        let mut sorted = ns.clone();
        sorted.sort_by(f64::total_cmp);
        let bits = c.bytes.iter().sum::<usize>() as f64 * 8.0 / postings as f64;
        print!(
            "| {} | {bits:.2} | {:.1} us | {:.1} us | {:.0} us |",
            c.name,
            mean(ns, &|_| true),
            sorted[sorted.len() / 2] / 1e3,
            sorted[sorted.len() * 99 / 100] / 1e3
        );
        for terms in [2..=2, 3..=3, 4..=5, 6..=8, 9..=16] {
            print!(" {:.1} |", mean(ns, &|i| terms.contains(&queries[i].len())));
        }
        println!();
    }

    println!(
        "\nBits per posting by list length; mean time in us by the length of the shortest list:\n"
    );
    let classes = [
        1..256,
        256..4096,
        4096..65536,
        65536..1 << 20,
        1 << 20..usize::MAX,
    ];
    println!("| | <256 | <4 Ki | <64 Ki | <1 Mi | more | time <256 | <4 Ki | <64 Ki | more |");
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    for (c, ns) in all.iter().zip(&ns) {
        print!("| {} |", c.name);
        for class in &classes {
            let (mut bytes, mut n) = (0, 0);
            for (b, len) in c
                .bytes
                .iter()
                .zip(&lens)
                .filter(|(_, len)| class.contains(len))
            {
                (bytes, n) = (bytes + b, n + len);
            }
            print!(" {:.2} |", bytes as f64 * 8.0 / n as f64);
        }
        for class in &[
            classes[0].clone(),
            classes[1].clone(),
            classes[2].clone(),
            65536..usize::MAX,
        ] {
            let shortest = |i: usize| queries[i].iter().map(|&t| lens[t as usize]).min().unwrap();
            print!(" {:.1} |", mean(ns, &|i| class.contains(&shortest(i))));
        }
        println!();
    }
}
