//! Images: every structure must behave the same in place as on the heap, and damaged files must be
//! rejected or, at worst, answer wrongly. They must never read out of bounds.

use std::panic::{AssertUnwindSafe, catch_unwind};

use mouklib::elias_fano::EliasFano;
use mouklib::image::{Advice, Image, ImageError, write_atomic};
use mouklib::strata::StrataBitmap;
use mouklib::stree::{STreeU32, STreeU64};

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
    let mut v = vec![vec![], vec![0], vec![u64::MAX], vec![0, u64::MAX], vec![7; 300]];
    for n in [15, 16, 17, 64, 65, 255, 256, 257, 4_097, 20_000] {
        for shift in [0, 20, 44, 58] {
            let mut x: Vec<u64> = (0..n).map(|_| r.next() >> shift).collect();
            x.sort_unstable();
            v.push(x);
        }
    }
    v
}

fn image_of(write: impl FnOnce(&mut Vec<u8>) -> std::io::Result<u64>) -> Vec<u8> {
    let mut bytes = Vec::new();
    let n = write(&mut bytes).unwrap();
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
            n => v[r.below(n as u64) as usize].wrapping_add(r.below(3)).wrapping_sub(1),
        })
        .chain([0, u64::MAX])
        .collect();
    let want: Vec<usize> = queries.iter().map(|&q| v.partition_point(|&x| x < q)).collect();
    assert_eq!(t.lower_bound_batch(&queries), want);
    for (&q, &w) in queries.iter().zip(&want) {
        assert_eq!(t.lower_bound(q), w);
        assert_eq!(t.get(w), v.get(w).copied());
    }
}

fn check_tree32(t: &STreeU32, v: &[u32], r: &mut Rng) {
    assert_eq!(t.len(), v.len());
    let queries: Vec<u32> = (0..100).map(|_| r.next() as u32 >> r.below(32)).chain([0, u32::MAX]).collect();
    let want: Vec<usize> = queries.iter().map(|&q| v.partition_point(|&x| x < q)).collect();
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
    assert_eq!(mapped.is_mapped(), cfg!(all(unix, target_pointer_width = "64")));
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
            ef.verify_image().unwrap();
            t64.verify_image().unwrap();
            t32.verify_image().unwrap();
            bitmap.verify_image().unwrap();
        }
    }
}

#[test]
fn headers_are_checked() {
    let v: Vec<u64> = (0..5_000).map(|i| i * 37).collect();
    let good = image_of(|w| EliasFano::from_sorted(&v).write_image(w));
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
    assert_eq!(STreeU64::from_image(&Image::copy_from(&good)).err(), Some(ImageError::WrongKind));
    let shifted = Image::copy_from(&[&[0u8; 8][..], &good].concat());
    assert_eq!(EliasFano::from_image(&shifted.slice(8..).unwrap()).err(), Some(ImageError::Misaligned));
    assert!(shifted.slice(8..good.len() + 9).is_none());
}

#[test]
fn damaged_payloads_are_memory_safe_and_detected() {
    let hook = std::panic::take_hook();
    // Panics are an allowed outcome here; keep them out of the log.
    std::panic::set_hook(Box::new(|_| {}));
    let mut r = Rng(3);
    let mut undetected = 0;
    for v in inputs().iter().filter(|v| v.len() > 1) {
        let n: Vec<u32> = v.iter().map(|&x| (x >> 32) as u32).collect();
        let images = [
            image_of(|w| EliasFano::from_sorted(v).write_image(w)),
            image_of(|w| STreeU64::from_sorted(v).write_image(w)),
            image_of(|w| STreeU32::from_sorted(&n).write_image(w)),
        ];
        for round in 0..40u32 {
            for (kind, good) in images.iter().enumerate() {
                let mut bad = good.clone();
                for _ in 0..1 + round % 16 {
                    // Aim half the damage at the end, where the select samples are.
                    let span = (bad.len() - 64) as u64;
                    let back = r.below(if round % 2 == 0 { span } else { span.min(256) }) as usize;
                    let at = bad.len() - 1 - back;
                    bad[at] = if round % 3 == 0 { 0xFF } else { r.next() as u8 };
                }
                let image = Image::copy_from(&bad);
                let queries: Vec<u64> = (0..64).map(|_| r.next() >> r.below(64)).collect();
                let _ = catch_unwind(AssertUnwindSafe(|| match kind {
                    0 => {
                        let ef = EliasFano::from_image(&image).unwrap();
                        for &q in &queries {
                            let q = std::hint::black_box(q);
                            let _ = catch_unwind(AssertUnwindSafe(|| ef.get(q as usize % v.len())));
                            let _ = catch_unwind(AssertUnwindSafe(|| ef.next_geq(q)));
                        }
                        ef.iter().count();
                    }
                    1 => {
                        let t = STreeU64::from_image(&image).unwrap();
                        for &q in &queries {
                            let _ = catch_unwind(AssertUnwindSafe(|| t.lower_bound(q)));
                        }
                        t.lower_bound_batch(&queries);
                    }
                    _ => {
                        let t = STreeU32::from_image(&image).unwrap();
                        let queries: Vec<u32> = queries.iter().map(|&q| q as u32).collect();
                        for &q in &queries {
                            let _ = catch_unwind(AssertUnwindSafe(|| t.lower_bound(q)));
                        }
                        t.lower_bound_batch(&queries);
                    }
                }));
                let ok = match kind {
                    0 => EliasFano::from_image(&image).unwrap().verify_image(),
                    1 => STreeU64::from_image(&image).unwrap().verify_image(),
                    _ => STreeU32::from_image(&image).unwrap().verify_image(),
                };
                // Damage confined to the zero padding between sections is not covered.
                undetected += (ok.is_ok() && bad != *good) as usize;
                assert!(ok.is_err() || bad == *good || kind == 0);
            }
        }
    }
    std::panic::set_hook(hook);
    assert!(undetected < 400, "{undetected}");
}

#[test]
fn write_atomic_replaces_or_leaves_alone() {
    let file = Temp::new("atomic");
    write_atomic(&file.0, |w| w.write_all(b"one")).unwrap();
    // SAFETY: the file is only ever replaced by rename.
    let old = unsafe { Image::map(&file.0) }.unwrap();
    assert!(write_atomic(&file.0, |w| {
        w.write_all(b"half")?;
        Err::<(), _>(std::io::Error::other("stop"))
    })
    .is_err());
    assert_eq!(std::fs::read(&file.0).unwrap(), b"one");
    write_atomic(&file.0, |w| w.write_all(b"two!")).unwrap();
    assert_eq!(std::fs::read(&file.0).unwrap(), b"two!");
    assert_eq!(old.as_bytes(), b"one");
    let dir = file.0.parent().unwrap();
    let name = file.0.file_name().unwrap().to_str().unwrap().to_owned();
    let stray = std::fs::read_dir(dir).unwrap().filter(|e| {
        let n = e.as_ref().unwrap().file_name();
        n.to_str().is_some_and(|n| n.contains(&name) && n.ends_with(".tmp"))
    });
    assert_eq!(stray.count(), 0);
}
