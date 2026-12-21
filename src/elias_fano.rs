//! [`EliasFano`]: Quasi-succinct monotone integer sequence (Folly `EliasFanoCoding` evolved).
//!
//! Stores $n$ non-decreasing `u64` integers in $[0, U]$ using $\approx n(2 + \lceil \log_2(U/n) \rceil)$
//! bits — often **4×–10× smaller** than `Vec<u64>` — while supporting:
//! - **$O(1)$ random access** [`EliasFano::get`] via sampled `select1` + hardware BMI2 `pdep` /
//!   Vigna broadword `select_in_word`.
//! - **$O(1)$ expected-time [`EliasFano::next_geq`]** (forward skip / successor search directly
//!   on compressed bits without decompressing!) via sampled `select0` + `tzcnt` scanning.
//! - Zero external dependencies, handles duplicates, all-zero sequences, and values up to `u64::MAX`.
//! - **Zero-copy images:** [`EliasFano::write_image`] / [`EliasFano::from_image`] query a
//!   memory-mapped file in place, with the select samples included. See [`crate::image`].

use std::io::{self, Write};

use crate::image::{self, Image, ImageError, ImageKind, Sections, SharedSlice, bytes_of};

/// Sampling interval for `select1` and `select0` acceleration pointers (every 256 bits).
const SELECT_SAMPLE_SHIFT: usize = 8;
const SELECT_SAMPLE_RATE: usize = 1 << SELECT_SAMPLE_SHIFT; // 256

/// Quasi-succinct compressed representation of a sorted (non-decreasing) `u64` sequence.
///
/// # Where It Shines
/// - **Compressed Posting Lists, Timestamps & Offsets:** Achieves **4×–10× memory savings**
///   over `Vec<u64>` (e.g., 7.5 bits/element vs 64 bits) while supporting $O(1)$ random access
///   [`EliasFano::get`] and [`EliasFano::next_geq`] **faster than uncompressed binary search**
///   via hardware BMI2 `pdep` / Vigna broadword `select1` & `select0`.
///
/// # Example
/// ```
/// use mouklib::elias_fano::EliasFano;
///
/// let ef = EliasFano::from_sorted(&[5, 10, 42, 100, 1_000]);
/// assert_eq!(ef.get(2), Some(42));
/// assert_eq!(ef.next_geq(43), Some((3, 100)));
/// ```
#[derive(Clone, Debug)]
pub struct EliasFano {
    len: usize,
    lower_bits: u32,
    lower_mask: u64,
    min_val: u64,
    max_val: u64,
    /// Tightly bit-packed lower `lower_bits` of each element (+1 zero padding word).
    lower: SharedSlice<u64>,
    /// Unary-coded upper bits: `len` ones and `(max_val >> lower_bits)` zeros (+1 padding word).
    upper: SharedSlice<u64>,
    /// Bit position of every `SELECT_SAMPLE_RATE`-th `1`-bit in `upper`.
    select1_samples: SharedSlice<u64>,
    /// Bit position of every `SELECT_SAMPLE_RATE`-th `0`-bit in `upper`.
    select0_samples: SharedSlice<u64>,
    use_bmi2: bool,
    /// Payload checksum of the image this was opened from.
    checksum: Option<u64>,
}

impl EliasFano {
    /// Compress a **non-decreasing** slice of `u64` integers into an Elias-Fano sequence.
    ///
    /// # Panics
    /// Panics if `sorted` is not sorted in non-decreasing order.
    pub fn from_sorted(sorted: &[u64]) -> Self {
        let len = sorted.len();
        let use_bmi2 = detect_bmi2();

        if len == 0 {
            return Self {
                len: 0,
                lower_bits: 0,
                lower_mask: 0,
                min_val: 0,
                max_val: 0,
                lower: SharedSlice::empty(),
                upper: SharedSlice::empty(),
                select1_samples: SharedSlice::empty(),
                select0_samples: SharedSlice::empty(),
                use_bmi2,
                checksum: None,
            };
        }

        assert!(
            sorted.windows(2).all(|w| w[0] <= w[1]),
            "EliasFano input must be non-decreasing"
        );

        let min_val = sorted[0];
        let max_val = sorted[len - 1];

        // Optimal lower-bit width l = floor(log2(U / n)), clamped to 0..=63.
        let ratio = max_val / (len as u64);
        let lower_bits = if ratio == 0 {
            0u32
        } else {
            (63 - ratio.leading_zeros()).min(63)
        };
        let lower_mask = if lower_bits == 0 {
            0u64
        } else {
            (1u64 << lower_bits) - 1
        };

        // Allocate tightly bit-packed lower array (+1 padding word for branchless unaligned reads).
        let total_lower_bits = len.checked_mul(lower_bits as usize).expect("bit overflow");
        let lower_words = total_lower_bits.div_ceil(64) + 1;
        let mut lower = vec![0u64; lower_words];

        // Allocate upper unary bitvector (+1 padding word).
        let max_hi = (max_val >> lower_bits) as usize;
        let upper_len_bits = len.checked_add(max_hi).expect("upper bitvector overflow") + 1;
        let upper_words = upper_len_bits.div_ceil(64) + 1;
        let mut upper = vec![0u64; upper_words];

        let mut select1_samples = Vec::with_capacity(len / SELECT_SAMPLE_RATE + 1);

        for (i, &val) in sorted.iter().enumerate() {
            // Write lower bits.
            if lower_bits > 0 {
                let lo = val & lower_mask;
                let bit_pos = i * (lower_bits as usize);
                let w = bit_pos >> 6;
                let off = (bit_pos & 63) as u32;
                lower[w] |= lo << off;
                if off + lower_bits > 64 {
                    lower[w + 1] |= lo >> (64 - off);
                }
            }
            // Set unary 1-bit in upper at position `(val >> l) + i`.
            let hi = (val >> lower_bits) as usize;
            let pos = hi + i;
            upper[pos >> 6] |= 1u64 << (pos & 63);
            if (i & (SELECT_SAMPLE_RATE - 1)) == 0 {
                select1_samples.push(pos as u64);
            }
        }

        // Build `select0` samples (position of every 256th zero bit in `upper[0..upper_len_bits]`).
        let num_zeros = max_hi + 1;
        let mut select0_samples = Vec::with_capacity(num_zeros / SELECT_SAMPLE_RATE + 1);
        let mut seen_zeros = 0usize;
        let mut next_sample = 0usize;
        for (w_idx, &word) in upper.iter().enumerate() {
            let base_bit = w_idx << 6;
            if base_bit >= upper_len_bits {
                break;
            }
            let valid_bits = (upper_len_bits - base_bit).min(64);
            let valid_mask = if valid_bits == 64 {
                !0u64
            } else {
                (1u64 << valid_bits) - 1
            };
            let inv = (!word) & valid_mask;
            let zc = inv.count_ones() as usize;
            while next_sample < seen_zeros + zc {
                let in_word_rank = (next_sample - seen_zeros) as u32;
                let bit = select_in_word_broadword(inv, in_word_rank) as usize;
                select0_samples.push((base_bit + bit) as u64);
                next_sample += SELECT_SAMPLE_RATE;
            }
            seen_zeros += zc;
        }

        Self {
            len,
            lower_bits,
            lower_mask,
            min_val,
            max_val,
            lower: lower.into(),
            upper: upper.into(),
            select1_samples: select1_samples.into(),
            select0_samples: select0_samples.into(),
            use_bmi2,
            checksum: None,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total footprint in bytes, on the heap or mapped (lower bits + upper unary bits + select
    /// indexes).
    pub fn memory_bytes(&self) -> usize {
        (self.lower.len()
            + self.upper.len()
            + self.select1_samples.len()
            + self.select0_samples.len())
            * core::mem::size_of::<u64>()
    }

    /// Bits stored per element (excluding struct header).
    pub fn bits_per_element(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            (self.memory_bytes() * 8) as f64 / (self.len as f64)
        }
    }

    /// Random access to the `index`-th integer in $O(1)$ without decompressing!
    #[inline]
    pub fn get(&self, index: usize) -> Option<u64> {
        if index >= self.len {
            return None;
        }
        let pos = self.select1(index);
        // Wrapping, here and below, matters only for a damaged image.
        let hi = pos.wrapping_sub(index) as u64;
        let lo = self.get_lower(index);
        Some((hi << self.lower_bits) | lo)
    }

    /// Find the first `(index, value)` with `value >= target` directly on compressed bits
    /// in $O(1)$ expected time!
    #[inline]
    pub fn next_geq(&self, target: u64) -> Option<(usize, u64)> {
        if self.len == 0 || target > self.max_val {
            return None;
        }
        if target <= self.min_val {
            return Some((0, self.min_val));
        }

        let hi_target = (target >> self.lower_bits) as usize;
        let lo_target = target & self.lower_mask;

        // Locate the bit position immediately following the `(hi_target - 1)`-th zero bit.
        let (mut pos, mut idx) = if hi_target == 0 {
            (0usize, 0usize)
        } else {
            let p = self.select0(hi_target - 1).wrapping_add(1);
            (p, p.wrapping_sub(hi_target))
        };

        // Scan forward through `1`-bits in `upper`.
        loop {
            // Never taken on sound data: `target <= max_val`, so some element qualifies.
            if idx >= self.len {
                return None;
            }
            pos = self.next_one_from(pos);
            let hi = pos.wrapping_sub(idx);
            let lo = self.get_lower(idx);
            if hi > hi_target || lo >= lo_target {
                return Some((idx, ((hi as u64) << self.lower_bits) | lo));
            }
            idx += 1;
            pos += 1;
        }
    }

    /// Iterate over all elements in ascending order directly from compressed bits.
    #[inline]
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            ef: self,
            idx: 0,
            pos: 0,
        }
    }

    #[inline(always)]
    fn get_lower(&self, index: usize) -> u64 {
        if self.lower_bits == 0 {
            return 0;
        }
        let bit_pos = index * (self.lower_bits as usize);
        let w = bit_pos >> 6;
        let off = (bit_pos & 63) as u32;
        // SAFETY: every caller checked `index < len`, and `lower` has +1 trailing padding word
        // (`from_image` checks its size), so `w + 1 < lower.len()`.
        let mut v = unsafe { *self.lower.get_unchecked(w) } >> off;
        if off + self.lower_bits > 64 {
            v |= unsafe { *self.lower.get_unchecked(w + 1) } << (64 - off);
        }
        v & self.lower_mask
    }

    #[inline(always)]
    fn select_in_word(&self, word: u64, rank: u32) -> u32 {
        #[cfg(target_arch = "x86_64")]
        if self.use_bmi2 {
            // SAFETY: `self.use_bmi2` checked `is_x86_feature_detected!("bmi2")`.
            return unsafe { select_in_word_bmi2(word, rank) };
        }
        select_in_word_broadword(word, rank)
    }

    /// Write this sequence as an [image](crate::image) and return its length in bytes.
    pub fn write_image(&self, w: &mut dyn Write) -> io::Result<u64> {
        let geometry = [self.len as u64, self.lower_bits as u64, self.min_val, self.max_val];
        image::write_image(w, ImageKind::EliasFano, geometry, &self.sections())
    }

    /// Open a sequence in place from an [`Image`] that starts with one written by
    /// [`EliasFano::write_image`]. $O(1)$: only the header is read.
    pub fn from_image(image: &Image) -> Result<Self, ImageError> {
        let ([len, lower_bits, min_val, max_val], total) = image.open_header(ImageKind::EliasFano)?;
        let sizes = Self::section_words(len, lower_bits, max_val).ok_or(ImageError::BadHeader)?;
        if min_val > max_val {
            return Err(ImageError::BadHeader);
        }
        let mut sections = Sections::new(image, total);
        let lower = sections.next(sizes[0])?;
        let upper = sections.next(sizes[1])?;
        let select1_samples = sections.next(sizes[2])?;
        let select0_samples = sections.next(sizes[3])?;
        sections.finish()?;
        Ok(Self {
            len: len as usize,
            lower_bits: lower_bits as u32,
            lower_mask: (1u64 << lower_bits) - 1,
            min_val,
            max_val,
            lower,
            upper,
            select1_samples,
            select0_samples,
            use_bmi2: detect_bmi2(),
            checksum: image::recorded_checksum(image),
        })
    }

    /// Check the payload of a sequence opened with [`EliasFano::from_image`] against its
    /// checksum. Reads every page. Always `Ok` for a sequence built in memory.
    pub fn verify_image(&self) -> Result<(), ImageError> {
        image::verify(self.checksum, &self.sections())
    }

    fn sections(&self) -> [&[u8]; 4] {
        [&self.lower, &self.upper, &self.select1_samples, &self.select0_samples].map(|s| bytes_of(s))
    }

    /// Words in each section of a sequence with this header, or `None` if it cannot exist.
    fn section_words(len: u64, lower_bits: u64, max_val: u64) -> Option<[usize; 4]> {
        if len == 0 {
            return (lower_bits == 0 && max_val == 0).then_some([0; 4]);
        }
        if lower_bits > 63 {
            return None;
        }
        let zeros = (max_val >> lower_bits).checked_add(1)?;
        let rate = SELECT_SAMPLE_RATE as u64;
        let words = [
            len.checked_mul(lower_bits)?.div_ceil(64) + 1,
            len.checked_add(zeros)?.div_ceil(64) + 1,
            len.div_ceil(rate),
            zeros.div_ceil(rate),
        ];
        // Also keeps every bit position within `usize`.
        words.iter().all(|&w| w <= usize::MAX as u64 / 64).then(|| words.map(|w| w as usize))
    }

    /// Return the bit position of the `rank`-th `1`-bit (0-indexed) in `self.upper`.
    #[inline]
    fn select1(&self, rank: usize) -> usize {
        let sample_idx = rank >> SELECT_SAMPLE_SHIFT;
        let start_bit = self.select1_samples[sample_idx] as usize;
        let mut rem = rank & (SELECT_SAMPLE_RATE - 1);
        if rem == 0 {
            return start_bit;
        }
        let mut w_idx = start_bit >> 6;
        let bit_off = start_bit & 63;
        // Mask out bits strictly before `start_bit` so `start_bit` is rank 0 in this window.
        let mut word = self.upper[w_idx] & (!0u64 << bit_off);
        loop {
            let pop = word.count_ones() as usize;
            if rem < pop {
                return (w_idx << 6) + self.select_in_word(word, rem as u32) as usize;
            }
            rem -= pop;
            w_idx += 1;
            word = self.upper[w_idx];
        }
    }

    /// Return the bit position of the `rank`-th `0`-bit (0-indexed) in `self.upper`.
    #[inline]
    fn select0(&self, rank: usize) -> usize {
        let sample_idx = rank >> SELECT_SAMPLE_SHIFT;
        let start_bit = self.select0_samples[sample_idx] as usize;
        let mut rem = rank & (SELECT_SAMPLE_RATE - 1);
        if rem == 0 {
            return start_bit;
        }
        let mut w_idx = start_bit >> 6;
        let bit_off = start_bit & 63;
        let mut inv = (!self.upper[w_idx]) & (!0u64 << bit_off);
        loop {
            let pop = inv.count_ones() as usize;
            if rem < pop {
                return (w_idx << 6) + self.select_in_word(inv, rem as u32) as usize;
            }
            rem -= pop;
            w_idx += 1;
            inv = !self.upper[w_idx];
        }
    }

    /// Return the index of the first `1`-bit at or after bit position `pos`.
    #[inline(always)]
    fn next_one_from(&self, pos: usize) -> usize {
        let mut w_idx = pos >> 6;
        let bit_off = pos & 63;
        let mut word = self.upper[w_idx] & (!0u64 << bit_off);
        while word == 0 {
            w_idx += 1;
            word = self.upper[w_idx];
        }
        (w_idx << 6) + word.trailing_zeros() as usize
    }
}

#[inline]
fn detect_bmi2() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("bmi2");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

/// Streaming forward iterator over an [`EliasFano`] sequence.
pub struct Iter<'a> {
    ef: &'a EliasFano,
    idx: usize,
    pos: usize,
}

impl Iterator for Iter<'_> {
    type Item = u64;

    #[inline]
    fn next(&mut self) -> Option<u64> {
        if self.idx >= self.ef.len {
            return None;
        }
        let p = self.ef.next_one_from(self.pos);
        let hi = p.wrapping_sub(self.idx) as u64;
        let lo = self.ef.get_lower(self.idx);
        self.idx += 1;
        self.pos = p + 1;
        Some((hi << self.ef.lower_bits) | lo)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.ef.len - self.idx;
        (rem, Some(rem))
    }
}

impl ExactSizeIterator for Iter<'_> {}

/// Hardware BMI2 `select_in_word`: 2 instructions (`pdep` + `tzcnt`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2")]
#[inline]
pub(crate) unsafe fn select_in_word_bmi2(word: u64, rank: u32) -> u32 {
    debug_assert!(rank < word.count_ones());
    core::arch::x86_64::_pdep_u64(1u64 << rank, word).trailing_zeros()
}

/// Branchless portable broadword `select_in_word` (Vigna 2008 / Pandey-Bender-Johnson).
/// Returns the 0-based bit index of the `rank`-th set bit in `word`.
#[inline]
pub(crate) fn select_in_word_broadword(word: u64, rank: u32) -> u32 {
    debug_assert!(rank < word.count_ones());
    // Compute byte-wise popcounts in parallel (SWAR).
    let mut s = word - ((word & 0xAAAA_AAAA_AAAA_AAAA) >> 1);
    s = (s & 0x3333_3333_3333_3333) + ((s >> 2) & 0x3333_3333_3333_3333);
    s = ((s + (s >> 4)) & 0x0F0F_0F0F_0F0F_0F0F).wrapping_mul(0x0101_0101_0101_0101);
    // `s` now holds inclusive byte-wise cumulative popcounts in each byte!
    // Find the first byte whose cumulative popcount exceeds `rank`.
    let r = rank as u64;
    let r_bcast = r.wrapping_mul(0x0101_0101_0101_0101);
    // Parallel bytewise `<=` comparison: bit 7 of byte j is set iff cum_pop[j] <= r.
    let le_mask = ((r_bcast | 0x8080_8080_8080_8080) - s) & 0x8080_8080_8080_8080;
    // Number of bytes with cum_pop <= r gives the target byte index `byte_idx`!
    let byte_idx = le_mask.count_ones() * 8;
    let prev_pop = if byte_idx == 0 {
        0
    } else {
        ((s >> (byte_idx - 8)) & 0xFF) as u32
    };
    let rem_in_byte = rank - prev_pop;
    let byte_val = ((word >> byte_idx) & 0xFF) as u8;
    // Locate the `rem_in_byte`-th set bit in `byte_val`.
    let mut b = byte_val;
    let mut k = rem_in_byte;
    while k > 0 {
        b &= b - 1;
        k -= 1;
    }
    byte_idx + b.trailing_zeros()
}
