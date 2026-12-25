//! Mapped `EliasFano`, search trees and filters against `sux` with ε-serde, `xorf`, and a plain
//! sorted array.
//!
//! Every row runs in a process of its own, started like a daemon that opens one index.

use crate::{Rng, Scratch};
use epserde::prelude::*;
use mouklib::elias_fano::EliasFano;
use mouklib::filter::BinaryFuse8;
use mouklib::image::{Advice, Bundle, BundleWriter, Image, Mappable, SharedSlice, write_atomic};
use mouklib::pgm::PgmIndex;
use mouklib::range_filter::GrafiteFilter;
use mouklib::stree::STreeU64;
use std::path::Path;
use std::process::Command;
use std::time::Instant;
use sux::dict::elias_fano::{EfSeqDict, EliasFanoBuilder};
use sux::traits::{IndexedSeq, Succ};
use xorf::{BinaryFuse8Ref, DmaSerializable, Filter, FilterRef};

/// First argument of a process that measures one row.
pub const ROW: &str = "index-row";
const N: usize = 20_000_000;
const GAP: u64 = 1000;
const QUERIES: usize = 1_000_000;

const EF: &str = "ef.img";
const SUX: &str = "ef.sux";
const TREE: &str = "stree.img";
const RAW: &str = "sorted.raw";
const PGM: &str = "pgm.bundle";
const FUSE: &str = "fuse.img";
const XORF: &str = "fuse.xorf";
const GRAFITE: &str = "grafite.img";

/// What to query, and the rows: name, file, and how to open and query it.
type Row = (&'static str, &'static str, fn(&Path, &[u64]));
const SECTIONS: [(&str, bool, &[Row]); 4] = [
    (
        "Elias-Fano, value at a random position",
        true,
        &[
            ("`EliasFano`, mapped", EF, |p, q| {
                measure(p, q, map_ef, |s, i| s.get(i as usize).unwrap())
            }),
            ("`EliasFano`, read into memory", EF, |p, q| {
                measure(p, q, read_ef, |s, i| s.get(i as usize).unwrap())
            }),
            ("`sux` + ε-serde, mapped", SUX, |p, q| {
                measure(p, q, map_sux, |s, i| s.uncase().get(i as usize))
            }),
            ("`sux` + ε-serde, read into memory", SUX, |p, q| {
                measure(p, q, load_sux, |s, i| s.get(i as usize))
            }),
        ],
    ),
    (
        "Elias-Fano, smallest value at or above a target",
        false,
        &[
            ("`EliasFano`, mapped", EF, |p, q| {
                measure(p, q, map_ef, |s, x| s.next_geq(x).unwrap().1)
            }),
            ("`sux` + ε-serde, mapped", SUX, |p, q| {
                measure(p, q, map_sux, |s, x| s.uncase().succ(x).unwrap().1)
            }),
        ],
    ),
    (
        "static search tree, rank of a target",
        false,
        &[
            ("`STreeU64`, mapped", TREE, |p, q| {
                measure(
                    p,
                    q,
                    |p| STreeU64::from_image(&map(p)).unwrap(),
                    |s, x| s.lower_bound(x) as u64,
                )
            }),
            ("`STreeU64`, rebuilt from the sorted array", RAW, |p, q| {
                measure(p, q, rebuild, |s, x| s.lower_bound(x) as u64)
            }),
            ("`PgmIndex` and the sorted array, mapped", PGM, |p, q| {
                measure(p, q, map_pgm, |(pgm, keys), x| {
                    pgm.lower_bound(keys, x) as u64
                })
            }),
            ("binary search in the mapped sorted array", RAW, |p, q| {
                measure(p, q, map, binary_search)
            }),
        ],
    ),
    (
        "filter, whether a value may be present",
        false,
        &[
            ("`BinaryFuse8`, mapped", FUSE, |p, q| {
                measure(
                    p,
                    q,
                    |p| BinaryFuse8::from_image(&map(p)).unwrap(),
                    |s, x| s.contains(&x) as u64,
                )
            }),
            ("`xorf::BinaryFuse8Ref`, mapped", XORF, |p, q| {
                measure(p, q, map_xorf, |s, x| s.contains(&x) as u64)
            }),
            ("`GrafiteFilter`, mapped", GRAFITE, |p, q| {
                measure(
                    p,
                    q,
                    |p| GrafiteFilter::from_image(&map(p)).unwrap(),
                    |s, x| s.may_contain(x) as u64,
                )
            }),
        ],
    ),
];

fn map(path: &Path) -> Image {
    // SAFETY: only this benchmark knows the file, and nothing changes it.
    let image = unsafe { Image::map(path) }.unwrap();
    image.advise(Advice::Random).unwrap();
    image
}

fn map_pgm(path: &Path) -> (PgmIndex, SharedSlice<u64>) {
    let bundle = Bundle::open(&map(path)).unwrap();
    let pgm = bundle.get("pgm").unwrap().unwrap();
    (pgm, bundle.get("keys").unwrap().unwrap())
}

fn map_xorf(path: &Path) -> BinaryFuse8Ref<'static> {
    let image: &'static Image = Box::leak(Box::new(map(path)));
    let (descriptor, fingerprints) = image.as_bytes().split_at(64);
    BinaryFuse8Ref::from_dma(descriptor, fingerprints)
}

fn map_ef(path: &Path) -> EliasFano {
    EliasFano::from_image(&map(path)).unwrap()
}

fn read_ef(path: &Path) -> EliasFano {
    EliasFano::from_image(&Image::read(path).unwrap()).unwrap()
}

fn map_sux(path: &Path) -> MemCase<EfSeqDict<u64>> {
    // SAFETY: the file was written by `sux` with the same type, and nothing changes it.
    unsafe { EfSeqDict::<u64>::mmap_unchecked(path, Flags::RANDOM_ACCESS) }.unwrap()
}

fn load_sux(path: &Path) -> EfSeqDict<u64> {
    // SAFETY: as above.
    unsafe { EfSeqDict::<u64>::load_full_unchecked(path) }.unwrap()
}

fn rebuild(path: &Path) -> STreeU64 {
    let bytes = std::fs::read(path).unwrap();
    let values = bytes.as_chunks().0.iter().map(|&c| u64::from_le_bytes(c));
    STreeU64::from_sorted(&values.collect::<Vec<_>>())
}

fn binary_search(image: &Image, target: u64) -> u64 {
    let below = |i: usize| {
        u64::from_le_bytes(image.as_bytes()[i * 8..i * 8 + 8].try_into().unwrap()) < target
    };
    let (mut base, mut len) = (0, N);
    while len > 1 {
        let half = len / 2;
        base = core::hint::select_unpredictable(below(base + half - 1), base + half, base);
        len -= half;
    }
    base as u64 + u64::from(below(base))
}

/// Resident private memory in MB. Pages of a mapped file are not in it: they are the page cache,
/// shared by all processes and dropped under memory pressure.
fn private_mb() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let line = status.lines().find_map(|l| l.strip_prefix("RssAnon:"));
    let kb = line.and_then(|l| l.split_whitespace().next()?.parse::<f64>().ok());
    kb.map_or(f64::NAN, |kb| kb / 1024.0)
}

/// Prints open time in µs, private memory gained in MB, ns per query, and the sum of answers.
fn measure<T>(
    path: &Path,
    probes: &[u64],
    open: impl Fn(&Path) -> T,
    query: impl Fn(&T, u64) -> u64,
) {
    let before = private_mb();
    let t = Instant::now();
    let index = open(path);
    let opened = t.elapsed().as_secs_f64() * 1e6;
    let mut fastest = f64::MAX;
    let mut sum = 0u64;
    for _ in 0..3 {
        let t = Instant::now();
        (sum, _) = probes.iter().fold((0u64, 0u64), |(sum, link), &q| {
            // Answers are below 2^63, which the compiler must not know: each query waits for the one
            // before it, so this is latency.
            let link = query(&index, q | (std::hint::black_box(link) & (1 << 63)));
            (sum.wrapping_add(link), link)
        });
        fastest = fastest.min(t.elapsed().as_nanos() as f64 / probes.len() as f64);
    }
    println!("{opened} {} {fastest} {sum}", private_mb() - before);
}

/// `index-row <section> <row> <directory> <largest value>`
pub fn row_process(args: &[String]) {
    let [section, row, dir, max] = args else {
        panic!("{ROW} is for internal use")
    };
    let (_, positions, rows) = SECTIONS[section.parse::<usize>().unwrap()];
    let limit = if positions {
        N as u64
    } else {
        max.parse().unwrap()
    };
    let mut rng = Rng(5);
    let probes: Vec<u64> = (0..QUERIES).map(|_| rng.below(limit)).collect();
    let (_, file, run) = rows[row.parse::<usize>().unwrap()];
    run(&Path::new(dir).join(file), &probes);
}

fn write_files(scratch: &Scratch) -> u64 {
    let mut rng = Rng(3);
    let mut x = 0;
    let mut step = || {
        x += 1 + rng.below(2 * GAP);
        x
    };
    let values: Vec<u64> = (0..N).map(|_| step()).collect();
    let max = *values.last().unwrap();
    write_atomic(scratch.path(EF), |w| {
        EliasFano::from_sorted(&values).write_image(w)
    })
    .unwrap();
    write_atomic(scratch.path(TREE), |w| {
        STreeU64::from_sorted(&values).write_image(w)
    })
    .unwrap();
    write_atomic(scratch.path(FUSE), |w| {
        BinaryFuse8::from_keys(&values).write_image(w)
    })
    .unwrap();
    write_atomic(scratch.path(GRAFITE), |w| {
        GrafiteFilter::build(&values, 9).write_image(w)
    })
    .unwrap();
    write_atomic(scratch.path(XORF), |w| {
        let filter = xorf::BinaryFuse8::try_from(&values).unwrap();
        let mut descriptor = [0; 64];
        filter.dma_copy_descriptor_to(&mut descriptor[..xorf::BinaryFuse8::DESCRIPTOR_LEN]);
        w.write_all(&descriptor)?;
        w.write_all(filter.dma_fingerprints())
    })
    .unwrap();
    write_atomic(scratch.path(PGM), |w| {
        let mut bundle = BundleWriter::new(w);
        bundle.add("pgm", &PgmIndex::build(&values, 16))?;
        bundle.add("keys", &SharedSlice::from(values.clone()))?;
        bundle.finish()
    })
    .unwrap();
    let mut builder = EliasFanoBuilder::<u64>::new(N, max);
    values.iter().for_each(|&v| builder.push(v));
    // SAFETY: the type has no padding bytes.
    unsafe {
        builder
            .build_with_seq_and_dict()
            .store_unchecked(scratch.path(SUX))
    }
    .unwrap();
    write_atomic(scratch.path(RAW), |w| {
        let mut parts = values.chunks(1 << 13);
        parts.try_for_each(|c| {
            w.write_all(&c.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>())
        })
    })
    .unwrap();
    max
}

pub fn run() {
    let scratch = Scratch::new("index");
    let max = write_files(&scratch).to_string();
    for (section, (title, _, rows)) in SECTIONS.iter().enumerate() {
        println!("\n## index: {title}, {N} sorted u64\n");
        println!("| structure | file | open | private memory | query |");
        println!("|---|---:|---:|---:|---:|");
        let mut expected = None;
        for (row, (name, file, _)) in rows.iter().enumerate() {
            // The best of three processes, as which physical pages one gets is luck.
            let mut best = [f64::MAX; 3];
            for _ in 0..3 {
                let out = Command::new(std::env::current_exe().unwrap())
                    .args([ROW, &section.to_string(), &row.to_string()])
                    .args([scratch.0.as_os_str(), max.as_ref()])
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "{name}: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
                let out = String::from_utf8(out.stdout).unwrap();
                let (numbers, sum) = out.trim().rsplit_once(' ').unwrap();
                // Each filter has its own false positives.
                if !title.starts_with("filter") {
                    assert_eq!(*expected.get_or_insert(sum.to_owned()), sum, "{name}");
                }
                for (best, number) in best.iter_mut().zip(numbers.split(' ')) {
                    *best = best.min(number.parse().unwrap());
                }
            }
            let [opened, private, query] = best;
            println!(
                "| {name} | {:.1} MB | {:.0} us | {:.1} MB | {:.0} ns |",
                scratch.path(file).metadata().unwrap().len() as f64 / 1e6,
                opened,
                private,
                query,
            );
        }
    }
}
