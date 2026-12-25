//! Exact byte keys, prefix counts and time-window counts. Run with
//! `cargo run --release -- dictionary` from benches/storage.
use crate::{Rng, Scratch, median};
use mouklib::art::ArtMap;
use mouklib::dictionary::LoudsDictionary;
use mouklib::frozen::FrozenMapU64;
use mouklib::hash::hash_bytes_seeded;
use mouklib::image::{Bundle, BundleWriter, Image, Mappable, write_atomic};
use mouklib::wavelet::TimeSeriesU32;
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

const N: usize = 1 << 17;
const GROUP: usize = 256;
const EVENTS: usize = 1 << 20;

fn path(i: usize, miss: bool) -> String {
    // Misses are interleaved with members and differ late in the path.
    format!(
        "tenant/{:04}/exports/2026/12/part-{:06}.bin",
        i / GROUP,
        2 * (i % GROUP) + usize::from(miss)
    )
}

struct Packed {
    data: Vec<u8>,
    ends: Vec<u32>,
}

impl Packed {
    fn new(keys: &[String]) -> Self {
        // This corpus has uniform-length paths. Both exact and prefix
        // comparisons can read query.len() bytes from any key start.
        assert_eq!(keys.len(), N);
        assert!(keys.iter().all(|k| k.len() == keys[0].len()));
        let mut data = Vec::new();
        let mut ends = vec![0];
        for k in keys {
            data.extend_from_slice(k.as_bytes());
            ends.push(u32::try_from(data.len()).unwrap());
        }
        Self { data, ends }
    }

    fn key(&self, i: usize) -> &[u8] {
        &self.data[self.ends[i] as usize..self.ends[i + 1] as usize]
    }

    fn lower(&self, query: &[u8]) -> usize {
        assert!(query.len() <= self.ends[1] as usize);
        self.ends[..N].partition_point(|&start| {
            let start = start as usize;
            &self.data[start..start + query.len()] < query
        })
    }

    fn get(&self, query: &[u8]) -> Option<u32> {
        let i = self.lower(query);
        (i < N && self.key(i) == query).then_some(i as u32)
    }

    fn range(&self, prefix: &[u8]) -> Range<u32> {
        let start = self.lower(prefix);
        let width = self.ends[start..N]
            .partition_point(|&offset| self.data[offset as usize..].starts_with(prefix));
        start as u32..(start + width) as u32
    }
}

type Method<'a, Q> = (&'a str, &'a mut dyn FnMut(&Q) -> usize);

fn compare<Q>(op: &str, queries: &[Q], expected: &[usize], methods: &mut [Method<'_, Q>]) {
    let mut out = vec![0; queries.len()];
    let mut times = vec![Vec::new(); methods.len()];
    for round in 0..=9 {
        for j in 0..methods.len() {
            let i = (round + j) % methods.len();
            let (name, f) = &mut methods[i];
            let start = Instant::now();
            for (result, query) in out.iter_mut().zip(black_box(queries)) {
                *result = f(query);
            }
            let elapsed = start.elapsed().as_secs_f64() * 1e9 / queries.len() as f64;
            assert_eq!(out, expected, "{op} {name}");
            if round > 0 {
                times[i].push(elapsed);
            }
        }
    }
    for ((name, _), samples) in methods.iter().zip(times) {
        println!("{op},{name},{:.2}", median(samples));
    }
}

pub fn run() {
    // A control with little shared structure. Fixed-width keys need no
    // offset array in a plain sorted table.
    let mut random = Rng(61);
    let mut opaque: Vec<_> = (0..N)
        .map(|_| {
            ((u128::from(random.next_u64()) << 64) | u128::from(random.next_u64())).to_be_bytes()
        })
        .collect();
    opaque.sort_unstable();
    let control = LoudsDictionary::from_keys(&opaque);
    assert_eq!(control.len(), N);
    for i in (0..N).step_by(127) {
        assert_eq!(control.get(&opaque[i]), Some(i as u32));
    }
    println!(
        "random16 {} raw bytes, {} dictionary bytes on disk",
        size_of_val(&opaque[..]),
        control.write_image(&mut std::io::sink()).unwrap()
    );
    drop((opaque, control));
    let mut rng = Rng(99);
    let keys: Vec<_> = (0..N).map(|i| path(i, false)).collect();
    assert!(keys.is_sorted());
    let packed = Packed::new(&keys);
    let start = Instant::now();
    let dict = LoudsDictionary::from_keys(&keys);
    let build_ms = start.elapsed().as_secs_f64() * 1000.;
    let size = dict.write_image(&mut std::io::sink()).unwrap();
    let mut art = ArtMap::new();
    for (i, k) in keys.iter().enumerate() {
        art.insert(k.as_bytes(), i as u32);
    }
    let hash = |key: &[u8]| hash_bytes_seeded(key, 68);
    let pairs: Vec<_> = keys
        .iter()
        .enumerate()
        .map(|(i, k)| (hash(k.as_bytes()), i as u64))
        .collect();
    // The benchmark corpus must have distinct hashes. Still verify every
    // candidate because any other byte string could hash to the same ID.
    let by_hash = FrozenMapU64::try_from_pairs(&pairs).unwrap();
    let stamps: Vec<_> = (0..EVENTS as u64).map(|i| i / 4).collect();
    let ids: Vec<_> = (0..EVENTS).map(|_| rng.below(N as u64) as u32).collect();
    let events = TimeSeriesU32::from_sorted(&stamps, &ids);
    println!("\n## Dictionary on {N} paths, {build_ms:.2} ms build");
    println!(
        "packed {} bytes, dictionary {size} bytes on disk, extra hash index {} bytes",
        packed.data.len() + size_of_val(&packed.ends[..]),
        by_hash.memory_bytes()
    );

    let scratch = Scratch::new("dictionary");
    let file = scratch.path("events.img");
    write_atomic(&file, |w| {
        let mut bundle = BundleWriter::new(w);
        bundle.add("names", &dict)?;
        bundle.add("by_hash", &by_hash)?;
        bundle.add("events", &events)?;
        bundle.finish()
    })
    .unwrap();
    // SAFETY: the private benchmark file is immutable until all readers drop.
    let bundle = Bundle::open(&unsafe { Image::map(&file).unwrap() }).unwrap();
    bundle.verify().unwrap();
    let dict: LoudsDictionary = bundle.get("names").unwrap().unwrap();
    let by_hash: FrozenMapU64 = bundle.get("by_hash").unwrap().unwrap();
    let events: TimeSeriesU32 = bundle.get("events").unwrap().unwrap();
    let mut seen = 0;
    dict.for_each_prefix(b"", |key, id| {
        assert_eq!(seen, id as usize);
        assert_eq!(key, packed.key(seen));
        seen += 1;
    });
    assert_eq!(seen, N);
    println!("workload,method,ns_per_query");
    for hits in [0, 50, 100] {
        let (queries, answers): (Vec<_>, Vec<_>) = (0..8192)
            .map(|_| {
                let i = rng.below(N as u64) as usize;
                let hit = rng.below(100) < hits;
                (path(i, !hit), if hit { i } else { usize::MAX })
            })
            .unzip();
        let id = |i: Option<u32>| i.map_or(usize::MAX, |id| id as usize);
        let mut buf = Vec::new();
        compare(
            &format!("hits{hits}"),
            &queries,
            &answers,
            &mut [
                ("packed", &mut |k| id(packed.get(k.as_bytes()))),
                ("art", &mut |k| id(art.get(k.as_bytes()).copied())),
                ("dictionary", &mut |k| id(dict.get(k.as_bytes()))),
                ("frozen_checked", &mut |k| {
                    let Some(i) = by_hash.get(hash(k.as_bytes())) else {
                        return usize::MAX;
                    };
                    if dict.key_into(i as u32, &mut buf) && buf == k.as_bytes() {
                        i as usize
                    } else {
                        usize::MAX
                    }
                }),
            ],
        );
    }
    let prefixes: Vec<_> = (0..8192)
        .map(|_| format!("tenant/{:04}/", rng.below((N / GROUP) as u64)))
        .collect();
    compare(
        "prefix",
        &prefixes,
        &vec![GROUP; prefixes.len()],
        &mut [
            ("packed", &mut |p| packed.range(p.as_bytes()).len()),
            ("dictionary", &mut |p| dict.prefix_range(p.as_bytes()).len()),
        ],
    );

    for size in [64, 65_536] {
        let queries: Vec<_> = prefixes
            .iter()
            .take(256)
            .map(|p| {
                let lo = rng.below(((EVENTS - size) / 4 + 1) as u64);
                (lo..lo + size as u64 / 4, p.as_bytes())
            })
            .collect();
        let scan = |(window, prefix): &(Range<u64>, &[u8])| {
            let range = packed.range(prefix);
            let lo = stamps.partition_point(|&t| t < window.start);
            let hi = stamps.partition_point(|&t| t < window.end);
            ids[lo..hi].iter().filter(|id| range.contains(id)).count()
        };
        let answers: Vec<_> = queries.iter().map(scan).collect();
        compare(
            &format!("window{size}"),
            &queries,
            &answers,
            &mut [
                ("packed_scan", &mut { scan }),
                ("dictionary_series", &mut |(w, p)| {
                    events.count(w.clone(), dict.prefix_range(p))
                }),
            ],
        );
    }
}
