//! Turns the passages and queries into posting lists, under two numberings of the passages:
//! `natural`, the order of the collection, and `clustered`, by recursive graph bisection
//! (Dhulipala et al., "Compressing Graphs and Indexes with Recursive Graph Bisection", 2016),
//! which gives similar passages neighbouring numbers, as sorting web pages by address does.

use std::collections::HashMap;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::{env, fs, thread};

const QUERIES: usize = 10_000;
/// Shorter lists do not guide the bisection, as in the paper.
const MIN_GUIDE: u32 = 4096;
const THREADS: usize = 4;

/// Lowercase runs of letters and digits. No stemming, no stop words.
fn tokens<'a>(line: &'a str, word: &'a mut String, mut f: impl FnMut(&str)) {
    for c in line.chars().chain([' ']) {
        if c.is_alphanumeric() {
            word.extend(c.to_lowercase());
        } else if !word.is_empty() {
            f(word);
            word.clear();
        }
    }
}

/// Passages as sorted sets of term numbers.
struct Forward {
    ends: Vec<usize>,
    terms: Vec<u32>,
}

impl Forward {
    fn doc(&self, d: u32) -> &[u32] {
        &self.terms[self.ends[d as usize]..self.ends[d as usize + 1]]
    }
    fn len(&self) -> usize {
        self.ends.len() - 1
    }
}

fn read(text: &str) -> (Forward, HashMap<String, u32>) {
    let mut cuts = vec![0];
    for i in 1..THREADS {
        let mut at = text.len() * i / THREADS;
        while text.as_bytes()[at] != b'\n' {
            at += 1;
        }
        cuts.push(at + 1);
    }
    cuts.push(text.len());
    let parts: Vec<_> = thread::scope(|s| {
        let part = |w: &[usize]| {
            let text = &text[w[0]..w[1]];
            s.spawn(move || {
                let mut ids: HashMap<String, u32> = HashMap::new();
                let (mut ends, mut terms, mut word) = (vec![], Vec::new(), String::new());
                let mut doc = Vec::new();
                for line in text.lines() {
                    doc.clear();
                    tokens(line, &mut word, |w| {
                        let next = ids.len() as u32;
                        doc.push(match ids.get(w) {
                            Some(&id) => id,
                            None => *ids.entry(w.to_owned()).or_insert(next),
                        });
                    });
                    doc.sort_unstable();
                    doc.dedup();
                    terms.extend_from_slice(&doc);
                    ends.push(terms.len());
                }
                (ids, ends, terms)
            })
        };
        let handles: Vec<_> = cuts.windows(2).map(part).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all: HashMap<String, u32> = HashMap::new();
    let mut forward = Forward {
        ends: vec![0],
        terms: Vec::new(),
    };
    for (ids, ends, terms) in parts {
        let mut to = vec![0; ids.len()];
        for (word, id) in ids {
            let next = all.len() as u32;
            to[id as usize] = *all.entry(word).or_insert(next);
        }
        let base = forward.terms.len();
        forward.ends.extend(ends.iter().map(|e| e + base));
        forward.terms.extend(terms.iter().map(|&t| to[t as usize]));
    }
    (forward, all)
}

/// Scratch space of one thread: how many passages of either half contain each term.
struct Degrees {
    left: Vec<u32>,
    right: Vec<u32>,
    gain: Vec<[f32; 2]>,
    touched: Vec<u32>,
}

impl Degrees {
    fn new(terms: usize) -> Self {
        Self {
            left: vec![0; terms],
            right: vec![0; terms],
            gain: vec![[0.0; 2]; terms],
            touched: Vec::new(),
        }
    }
}

/// Swap passages between the halves of `docs` while that shortens the estimated gaps.
fn split(f: &Forward, docs: &mut [u32], d: &mut Degrees) {
    let half = docs.len() / 2;
    let (l, r) = docs.split_at_mut(half);
    let cost = |deg: u32, n: usize| deg as f32 * (n as f32 / (deg as f32 + 1.0)).log2();
    let mut by_gain: [Vec<(f32, u32)>; 2] = [Vec::new(), Vec::new()];
    for _ in 0..20 {
        for (docs, right) in [(&*l, false), (&*r, true)] {
            for &t in docs.iter().flat_map(|&x| f.doc(x)) {
                let t = t as usize;
                if d.left[t] + d.right[t] == 0 {
                    d.touched.push(t as u32);
                }
                if right {
                    d.right[t] += 1
                } else {
                    d.left[t] += 1
                }
            }
        }
        for &t in &d.touched {
            let (a, b) = (d.left[t as usize], d.right[t as usize]);
            let (nl, nr) = (l.len(), r.len());
            let now = cost(a, nl) + cost(b, nr);
            d.gain[t as usize] = [
                if a > 0 {
                    now - cost(a - 1, nl) - cost(b + 1, nr)
                } else {
                    0.0
                },
                if b > 0 {
                    now - cost(a + 1, nl) - cost(b - 1, nr)
                } else {
                    0.0
                },
            ];
        }
        for (side, docs) in [(0, &*l), (1, &*r)] {
            by_gain[side].clear();
            by_gain[side].extend(
                docs.iter()
                    .map(|&x| (f.doc(x).iter().map(|&t| d.gain[t as usize][side]).sum(), x)),
            );
            by_gain[side].sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        }
        for t in d.touched.drain(..) {
            (d.left[t as usize], d.right[t as usize]) = (0, 0);
        }
        let [gl, gr] = &by_gain;
        let swaps = gl
            .iter()
            .zip(gr)
            .take_while(|(a, b)| a.0 + b.0 > 0.0)
            .count();
        for (i, x) in l.iter_mut().enumerate() {
            *x = if i < swaps { gr[i].1 } else { gl[i].1 };
        }
        for (i, x) in r.iter_mut().enumerate() {
            *x = if i < swaps { gl[i].1 } else { gr[i].1 };
        }
        if swaps * 200 < half {
            break;
        }
    }
}

fn bisect(f: &Forward, docs: &mut [u32], d: &mut Degrees, terms: usize, spawn: u32) {
    if docs.len() <= 32 {
        return docs.sort_unstable();
    }
    split(f, docs, d);
    let (l, r) = docs.split_at_mut(docs.len() / 2);
    if spawn > 0 {
        thread::scope(|s| {
            s.spawn(|| bisect(f, l, &mut Degrees::new(terms), terms, spawn - 1));
            bisect(f, r, d, terms, spawn - 1);
        });
    } else {
        bisect(f, l, d, terms, 0);
        bisect(f, r, d, terms, 0);
    }
}

/// `new[d]` is the new number of passage `d`.
fn cluster(f: &Forward, len_of: &[u32]) -> Vec<u32> {
    // Only the guiding terms, renumbered.
    let mut to = vec![u32::MAX; len_of.len()];
    let mut terms = 0;
    for (to, &len) in to.iter_mut().zip(len_of) {
        if len >= MIN_GUIDE {
            *to = terms;
            terms += 1;
        }
    }
    let mut guide = Forward {
        ends: vec![0],
        terms: Vec::new(),
    };
    for d in 0..f.len() as u32 {
        guide.terms.extend(
            f.doc(d)
                .iter()
                .map(|&t| to[t as usize])
                .filter(|&t| t != u32::MAX),
        );
        guide.ends.push(guide.terms.len());
    }
    eprintln!("{terms} terms guide the bisection");
    let mut order: Vec<u32> = (0..f.len() as u32).collect();
    let mut degrees = Degrees::new(terms as usize);
    bisect(
        &guide,
        &mut order,
        &mut degrees,
        terms as usize,
        THREADS.ilog2() + 1,
    );
    let mut new = vec![0; order.len()];
    for (i, &d) in order.iter().enumerate() {
        new[d as usize] = i as u32;
    }
    new
}

/// The number of passages, then each list after its length, all little-endian `u32`.
fn write(
    path: &Path,
    f: &Forward,
    new: Option<&[u32]>,
    slot: &[u32],
    lens: &[u32],
) -> io::Result<()> {
    let mut starts = vec![0usize];
    for &n in lens {
        starts.push(starts.last().unwrap() + n as usize);
    }
    let mut lists = vec![0u32; *starts.last().unwrap()];
    let mut old = vec![0; f.len()];
    for d in 0..f.len() as u32 {
        old[new.map_or(d, |n| n[d as usize]) as usize] = d;
    }
    let mut at = starts.clone();
    for (d, &o) in old.iter().enumerate() {
        for &t in f.doc(o) {
            let s = slot[t as usize];
            if s != u32::MAX {
                lists[at[s as usize]] = d as u32;
                at[s as usize] += 1;
            }
        }
    }
    let mut w = BufWriter::new(fs::File::create(path)?);
    w.write_all(&(f.len() as u32).to_le_bytes())?;
    for list in starts.windows(2).map(|s| &lists[s[0]..s[1]]) {
        w.write_all(&(list.len() as u32).to_le_bytes())?;
        for &d in list {
            w.write_all(&d.to_le_bytes())?;
        }
    }
    w.flush()
}

fn main() -> io::Result<()> {
    let dir = Path::new(&env::var("POSTINGS_DIR").expect("POSTINGS_DIR")).join("data");
    let (forward, ids) = read(&fs::read_to_string(dir.join("corpus.txt"))?);
    let mut len_of = vec![0u32; ids.len()];
    forward.terms.iter().for_each(|&t| len_of[t as usize] += 1);
    eprintln!(
        "{} passages, {} terms, {} postings",
        forward.len(),
        ids.len(),
        forward.terms.len()
    );

    // Every k-th query, of those with 2 to 16 different terms that all occur in the collection.
    let text = fs::read_to_string(dir.join("queries.txt"))?;
    let mut word = String::new();
    let mut usable = Vec::new();
    for line in text.lines() {
        let mut q = Vec::new();
        tokens(line, &mut word, |w| q.push(ids.get(w).copied()));
        q.sort_unstable();
        q.dedup();
        if let Some(q) = q.into_iter().collect::<Option<Vec<u32>>>()
            && (2..=16).contains(&q.len())
        {
            usable.push(q);
        }
    }
    let queries: Vec<_> = (0..QUERIES)
        .map(|i| &usable[i * usable.len() / QUERIES])
        .collect();
    eprintln!("{} usable queries", usable.len());

    let mut slot = vec![u32::MAX; ids.len()];
    let mut lens = Vec::new();
    let mut out = String::new();
    for q in queries {
        for &t in q {
            if slot[t as usize] == u32::MAX {
                slot[t as usize] = lens.len() as u32;
                lens.push(len_of[t as usize]);
            }
            out += &format!("{} ", slot[t as usize]);
        }
        out += "\n";
    }
    fs::write(dir.join("queries.ids"), out)?;
    write(&dir.join("natural.lists"), &forward, None, &slot, &lens)?;
    eprintln!(
        "wrote {} lists, {} postings",
        lens.len(),
        lens.iter().map(|&n| n as u64).sum::<u64>()
    );
    let new = cluster(&forward, &len_of);
    write(
        &dir.join("clustered.lists"),
        &forward,
        Some(&new),
        &slot,
        &lens,
    )
}
