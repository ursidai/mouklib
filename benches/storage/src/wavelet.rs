//! Time-window queries over a warm mapped index versus binary search on
//! timestamps followed by a scan or selection on the corresponding values.
use crate::{Rng, Scratch, median};
use mouklib::image::{Image, Mappable, write_atomic};
use mouklib::wavelet::{TimeSeriesU32, WaveletMatrixU32};
use std::hint::black_box;
use std::ops::Range;
use std::time::Instant;

const N: usize = 1 << 20;
const ORIGIN: u64 = 1_735_689_600_000_000_000;
const LIMIT: u32 = 3500;

fn compare(
    name: &str,
    size: usize,
    mut plain: impl FnMut(Range<u64>) -> usize,
    mut indexed: impl FnMut(Range<u64>) -> usize,
) {
    let queries = (8_388_608 / size).clamp(128, 4096);
    let mut rng = Rng(97);
    let mut times: [Vec<_>; 2] = Default::default();
    let mut answers = [vec![0; queries], vec![0; queries]];
    for round in 0..=9 {
        let windows: Vec<_> = (0..queries)
            .map(|_| {
                let start = ORIGIN + rng.below(((N - size) / 4 + 1) as u64);
                start..start + (size / 4) as u64
            })
            .collect();
        for j in 0..2 {
            let method = (j + round) % 2;
            let output = black_box(&mut answers[method]);
            let start = Instant::now();
            if method == 0 {
                for (out, window) in output.iter_mut().zip(black_box(&windows)) {
                    *out = plain(window.clone());
                }
            } else {
                for (out, window) in output.iter_mut().zip(black_box(&windows)) {
                    *out = indexed(window.clone());
                }
            }
            let elapsed = start.elapsed().as_secs_f64() * 1e9 / queries as f64;
            if round != 0 {
                times[method].push(elapsed);
            }
        }
        assert_eq!(answers[0], answers[1], "{name} in {size} rows");
    }
    let [raw, mapped] = times;
    println!("{name},{size},{:.2},{:.2}", median(raw), median(mapped));
}

pub fn run() {
    println!("\n## Wavelet matrix on {N} values");
    let mut rng = Rng(73);
    for (name, values) in [
        (
            "runs",
            (0..N).map(|i| (i / 4096) as u32).collect::<Vec<_>>(),
        ),
        ("random32", (0..N).map(|_| rng.next_u64() as u32).collect()),
    ] {
        let w = WaveletMatrixU32::new(&values);
        for (i, &x) in values.iter().enumerate().step_by(97) {
            assert_eq!(w.get(i), Some(x));
        }
        println!("{name} column,{} bytes", w.memory_bytes());
    }

    // Four events at each tick, independent 12-bit measurements.
    let stamps: Vec<_> = (0..N).map(|i| ORIGIN + (i / 4) as u64).collect();
    let values: Vec<_> = (0..N).map(|_| rng.below(4096) as u32).collect();
    let start = Instant::now();
    let series = TimeSeriesU32::from_sorted(&stamps, &values);
    let build_ms = start.elapsed().as_secs_f64() * 1e3;
    let scratch = Scratch::new("wavelet");
    let path = scratch.path("series.img");
    let bytes = write_atomic(&path, |file| series.write_image(file)).unwrap();
    println!("random12 column,{} bytes", series.values().memory_bytes());
    println!("series,{bytes} bytes on disk,{build_ms:.2} ms build");
    drop(series);
    // SAFETY: only this benchmark uses the private file and it is immutable.
    let image = unsafe { Image::map(&path).unwrap() };
    image.verify().unwrap(); // also touch every page before timing
    let mapped = TimeSeriesU32::from_image(&image).unwrap();
    let plain = |window: Range<u64>| {
        let lo = stamps.partition_point(|&t| t < window.start);
        let hi = stamps.partition_point(|&t| t < window.end);
        &values[lo..hi]
    };
    println!("operation,rows,plain_ns,mapped_ns");
    for size in [64, 4096, 65536] {
        compare(
            "threshold",
            size,
            |w| plain(w).iter().filter(|&&v| v >= LIMIT).count(),
            |w| mapped.count(w, LIMIT..),
        );
        // Nearest-rank p95. Reuse the scratch buffer and charge the plain
        // baseline for copying because the source must remain in time order.
        let k = (size * 95).div_ceil(100) - 1;
        let mut buf = vec![0u32; size];
        compare(
            "p95",
            size,
            |w| {
                buf.copy_from_slice(plain(w));
                *buf.select_nth_unstable(k).1 as usize
            },
            |w| mapped.kth_smallest(w, k).unwrap() as usize,
        );
    }
}
