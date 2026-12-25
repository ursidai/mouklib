use mouklib::hash::mix64;
use mouklib::hybrid::HybridBitVec;
use mouklib::image::{Image, Mappable};

fn image(bits: &HybridBitVec) -> Vec<u8> {
    let mut buf = Vec::new();
    bits.write_image(&mut buf).unwrap();
    buf
}

fn check(bits: &HybridBitVec, words: &[u64], len: usize) {
    assert_eq!(bits.len(), len);
    assert_eq!(bits.is_empty(), len == 0);
    let mut n = [0usize; 2];
    for i in 0..len {
        let bit = words[i / 64] >> (i % 64) & 1 != 0;
        if !cfg!(miri) || i % 127 <= 1 || i + 1 == len {
            assert_eq!(bits.get(i), Some(bit), "get({i})");
            assert_eq!(bits.rank1(i), n[1], "rank1({i})");
            assert_eq!(bits.rank0(i), n[0], "rank0({i})");
            let pos = if bit {
                bits.select1(n[1])
            } else {
                bits.select0(n[0])
            };
            assert_eq!(pos, Some(i), "select({bit}, {n:?})");
        }
        n[bit as usize] += 1;
    }
    assert_eq!(bits.count_ones(), n[1]);
    assert_eq!(bits.count_zeros(), n[0]);
    for end in [len, usize::MAX] {
        assert_eq!(bits.get(end), None);
        assert_eq!(bits.rank1(end), n[1]);
        assert_eq!(bits.rank0(end), n[0]);
        assert_eq!(bits.select0(end), None);
        assert_eq!(bits.select1(end), None);
    }
    assert_eq!(bits.select0(n[0]), None);
    assert_eq!(bits.select1(n[1]), None);
}

#[test]
fn short_vectors_and_unused_bits() {
    check(&HybridBitVec::default(), &[], 0);
    for len in 0..=if cfg!(miri) { 4 } else { 11 } {
        for pattern in 0..1u64 << len {
            let bits = HybridBitVec::from_words(&[pattern], len);
            check(&bits, &[pattern], len);
        }
    }
    for len in [0, 1, 63, 64, 65, 191, 192, 255, 256, 257, 4095, 4096, 4097] {
        let dirty = HybridBitVec::from_words(&[!0; 66], len);
        let mut clean = vec![u64::MAX; len.div_ceil(64)];
        if !len.is_multiple_of(64) {
            *clean.last_mut().unwrap() >>= 64 - len % 64;
        }
        assert_eq!(image(&dirty), image(&HybridBitVec::from_words(&clean, len)));
        check(&dirty, &clean, len);
    }
}

#[test]
#[should_panic]
fn too_few_words() {
    HybridBitVec::from_words(&[0], 65);
}

#[test]
fn boundaries_between_encodings() {
    for n in [0, 1, 2, 15, 30, 31, 32, 33, 63, 64, 127, 128] {
        let mut words = [0u64; 4];
        for i in 0..n {
            words[i / 32] |= 1 << (2 * (i % 32));
        }
        for w in [words, words.map(|x| !x)] {
            check(&HybridBitVec::from_words(&w, 256), &w, 256);
        }
    }
    for words in [[0, !0, 0, !0], [!0, !0, 0, 0], [0, 1, !0, 1 << 63]] {
        check(&HybridBitVec::from_words(&words, 256), &words, 256);
    }
}

#[test]
fn long_uniform_gaps_between_samples() {
    // The next occurrence can be dozens of groups away, even within a sample.
    let mut words = vec![0; if cfg!(miri) { 256 } else { 8192 }];
    words[..64].fill(!0);
    let end = words.len() - 65;
    words[end..].fill(!0);
    let len = words.len() * 64 - 5;
    for gap in [!1, u64::MAX >> 1] {
        words[63] = gap;
        let bits = HybridBitVec::from_words(&words, len);
        assert!(bits.memory_bytes() < len / 32);
        assert_eq!(bits.select1(4095), Some(end * 64));
        assert_eq!(bits.select1(4096), Some(end * 64 + 1));
        check(&bits, &words, len);
        words.iter_mut().for_each(|w| *w = !*w);
        let flipped = HybridBitVec::from_words(&words, len);
        assert_eq!(flipped.select0(4095), Some(end * 64));
        assert_eq!(flipped.select0(4096), Some(end * 64 + 1));
        check(&flipped, &words, len);
        words.iter_mut().for_each(|w| *w = !*w);
    }
}

#[test]
fn mixed_blocks_survive_image_round_trip() {
    let words: Vec<_> = (0..if cfg!(miri) { 198 } else { 4099 })
        .map(|i| {
            let x = mix64(i + 83);
            match (i / 4) % 7 {
                0 => x,
                1 => 1 << (x % 64),
                2 => !(1 << (x % 64)),
                3 => !0 << (x % 64),
                4 => 0,
                5 => !0,
                _ => x & x.rotate_left(13) & x.rotate_left(27),
            }
        })
        .collect();
    let len = words.len() * 64 - 17;
    let bits = HybridBitVec::from_words(&words, len);
    let restored = HybridBitVec::from_image(&Image::copy_from(&image(&bits))).unwrap();
    assert_eq!(bits.memory_bytes(), restored.memory_bytes());
    check(&restored, &words, len);
}
