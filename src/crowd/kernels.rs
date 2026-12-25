//! The loops of [`crowd`](super): portable Rust, and AVX2 and AVX-512 where those beat it.
//! Every path returns the same bits.

use super::{Block, Boxes, LANES, Line, Sixteen};

/// Which version of the kernels runs.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Portable,
    Avx2,
    Avx512,
}

/// An [`Isa`] that this CPU has: the only way to the kernels.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cpu(Isa);

impl Cpu {
    /// The best this CPU has, but no more than `most`.
    pub fn at_most(most: Isa) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx2") && has!("bmi1") && has!("bmi2") && has!("popcnt") {
                let wide = has!("avx512f") && has!("avx512bw");
                return Self(most.min(if wide { Isa::Avx512 } else { Isa::Avx2 }));
            }
        }
        Self(most.min(Isa::Portable))
    }

    /// Whether [`partition`] and [`sort_few`] are vectorised.
    pub fn has_compress(self) -> bool {
        self.0 == Isa::Avx512
    }
}

/// A viewer as the kernels need it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Eye {
    /// Lattice coordinates.
    pub at: [u32; 3],
    /// The viewer's own slot, which it does not see.
    pub own: u32,
}

/// Squared distances, each the first that is too far; 0 lets nobody pass.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Bounds {
    pub show: u32,
    pub keep: u32,
    /// For exempt slots.
    pub ordinary: u32,
    /// For what is written out as a key.
    pub key: u32,
    /// Whether keys are written only for those who are visible by the other bounds.
    pub key_visible: bool,
}

/// Everyone in slot order, 512 to a line of `present`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Flat<'a> {
    pub at: &'a [[Sixteen; 32]],
    pub present: &'a [Line],
    pub exempt: &'a [Line],
}

macro_rules! dispatch {
    ($cpu:expr, $name:ident($($arg:expr),*), avx512, avx2) => {
        match $cpu.0 {
            // SAFETY: only `Cpu::at_most` makes a `Cpu`, after it detected the features that
            // the functions of `avx512` enable.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { avx512::$name($($arg),*) },
            // SAFETY: as above, for `avx2`.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx2 => unsafe { avx2::$name($($arg),*) },
            _ => portable::$name($($arg),*),
        }
    };
    ($cpu:expr, $name:ident($($arg:expr),*), avx512) => {
        match $cpu.0 {
            // SAFETY: only `Cpu::at_most` makes a `Cpu`, after it detected the features that
            // the functions of `avx512` enable.
            #[cfg(target_arch = "x86_64")]
            Isa::Avx512 => unsafe { avx512::$name($($arg),*) },
            _ => portable::$name($($arg),*),
        }
    };
}

/// Makes `buffer` at least `len` long.
pub(super) fn grow<T: Copy + Default>(buffer: &mut Vec<T>, len: usize) {
    if buffer.len() < len {
        buffer.resize(len, T::default());
    }
}

/// One pass over all slots. Sets in `next` who is within `show`, or within `keep` and in `seen`,
/// or within `ordinary` and exempt; and writes `distance² << 32 | slot` of those within `key` to
/// the front of `keys`, by ascending slot. Returns the number of keys.
///
/// This and the other kernels that write keys need room for [`LANES`] more than they return.
#[inline]
pub(super) fn scan(
    cpu: Cpu,
    flat: Flat<'_>,
    eye: Eye,
    bounds: Bounds,
    seen: &[Line],
    next: &mut [Line],
    keys: &mut [u64],
) -> usize {
    dispatch!(cpu, scan(flat, eye, bounds, seen, next, keys), avx512, avx2)
}

/// Writes the keys of all `chosen` slots to the front of `keys` and returns their number.
#[inline]
pub(super) fn pick(
    cpu: Cpu,
    at: &[[Sixteen; 32]],
    eye: Eye,
    chosen: &[Line],
    keys: &mut [u64],
) -> usize {
    dispatch!(cpu, pick(at, eye, chosen, keys), avx512, avx2)
}

/// Writes the numbers of the blocks whose box has a point within `bound` to the front of `out`,
/// ascending, and returns their number.
#[inline]
pub(super) fn near_blocks(
    cpu: Cpu,
    boxes: &[Boxes],
    eye: Eye,
    bound: u32,
    out: &mut Vec<u32>,
) -> usize {
    grow(out, boxes.len() * LANES + LANES);
    dispatch!(cpu, near_blocks(boxes, eye, bound, out), avx512, avx2)
}

/// Writes the keys of everyone in the `picked` blocks within `bound` to the front of `keys` and
/// returns their number.
#[inline]
pub(super) fn gather(
    cpu: Cpu,
    blocks: &[Block],
    picked: &[u32],
    eye: Eye,
    bound: u32,
    keys: &mut [u64],
) -> usize {
    dispatch!(cpu, gather(blocks, picked, eye, bound, keys), avx512, avx2)
}

/// Moves the keys below `pivot` to the front and returns their number. `spill` is overwritten.
#[inline]
pub(super) fn partition(cpu: Cpu, keys: &mut [u64], pivot: u64, spill: &mut Vec<u64>) -> usize {
    grow(spill, keys.len() + LANES);
    dispatch!(cpu, partition(keys, pivot, spill), avx512)
}

/// The largest of `keys`, or 0.
#[inline]
pub(super) fn farthest(cpu: Cpu, keys: &[u64]) -> u64 {
    dispatch!(cpu, farthest(keys), avx512)
}

/// Most keys [`sort_few`] takes.
pub(super) const FEW: usize = 32;

/// Sorts at most [`FEW`] distinct keys.
#[inline]
pub(super) fn sort_few(cpu: Cpu, keys: &mut [u64]) {
    assert!(keys.len() <= FEW, "too many keys");
    dispatch!(cpu, sort_few(keys), avx512)
}

/// Sets the bits of the slots of `keys`.
#[inline]
pub(super) fn mark(cpu: Cpu, keys: &[u64], bits: &mut [Line]) {
    dispatch!(cpu, mark(keys, bits), avx512, avx2)
}

mod portable {
    use super::{Block, Bounds, Boxes, Eye, Flat, LANES, Line, Sixteen};
    use crate::crowd::FAR;

    /// Squared distances to 16 points whose coordinates differ from the eye's by less than 2^15
    /// (else to one of the points they alias).
    #[inline(always)]
    pub(super) fn distances(points: &Sixteen, eye: [i16; 3]) -> [u32; LANES] {
        let square = |a: i16, b: i16| {
            let d = i32::from(a.wrapping_sub(b));
            (d * d) as u32
        };
        core::array::from_fn(|i| {
            square(points.xz[i][0], eye[0])
                .wrapping_add(square(points.xz[i][1], eye[2]))
                .wrapping_add(square(points.yw[i][0], eye[1]))
                .wrapping_add(square(points.yw[i][1], 0))
        })
    }

    #[inline(always)]
    fn below(far: &[u32; LANES], bound: u32) -> u64 {
        (0..LANES).fold(0, |mask, i| mask | u64::from(far[i] < bound) << i)
    }

    /// `next` of [`super::scan`] for one word, and the slots whose keys are wanted if near.
    #[inline(always)]
    pub(super) fn decide(
        [show, keep, ordinary]: [u64; 3],
        others: u64,
        seen: u64,
        exempt: u64,
        key_visible: bool,
    ) -> (u64, u64) {
        let visible = (show | keep & seen | ordinary & exempt) & others;
        (visible, if key_visible { visible } else { others })
    }

    /// Everyone present in word `w` but the viewer.
    #[inline(always)]
    pub(super) fn others(present: u64, w: usize, eye: Eye) -> u64 {
        present & !(u64::from(w == eye.own as usize / 64) << (eye.own % 64))
    }

    /// Appends the keys of the points in `mask`, whose slots start at `base`.
    #[inline(always)]
    pub(super) fn append_keys(
        mut mask: u32,
        far: &[u32; LANES],
        slot: impl Fn(usize) -> u32,
        keys: &mut [u64],
        n: &mut usize,
    ) {
        while mask != 0 {
            let i = mask.trailing_zeros() as usize % LANES;
            keys[*n] = u64::from(far[i]) << 32 | u64::from(slot(i));
            *n += 1;
            mask &= mask - 1;
        }
    }

    pub(super) fn scan(
        flat: Flat<'_>,
        eye: Eye,
        bounds: Bounds,
        seen: &[Line],
        next: &mut [Line],
        keys: &mut [u64],
    ) -> usize {
        let at = eye.at.map(|c| c as i16);
        let mut n = 0;
        for (l, points) in flat.at.iter().enumerate() {
            for (w, points) in points.as_chunks::<4>().0.iter().enumerate() {
                let word = l * 8 + w;
                let far = points.each_ref().map(|p| distances(p, at));
                let mask = |bound| (0..4).fold(0, |m, i| m | below(&far[i], bound) << (16 * i));
                let (visible, wanted) = decide(
                    [bounds.show, bounds.keep, bounds.ordinary].map(mask),
                    others(flat.present[l].0[w], word, eye),
                    seen[l].0[w],
                    flat.exempt[l].0[w],
                    bounds.key_visible,
                );
                next[l].0[w] = visible;
                let near = mask(bounds.key) & wanted;
                for (i, far) in far.iter().enumerate() {
                    let base = (word * 64 + 16 * i) as u32;
                    let near = (near >> (16 * i)) as u32 & 0xffff;
                    append_keys(near, far, |i| base + i as u32, keys, &mut n);
                }
            }
        }
        n
    }

    pub(super) fn pick(at: &[[Sixteen; 32]], eye: Eye, chosen: &[Line], keys: &mut [u64]) -> usize {
        let eye = eye.at.map(|c| c as i16);
        let mut n = 0;
        for (l, (points, chosen)) in at.iter().zip(chosen).enumerate() {
            for (i, points) in points.iter().enumerate() {
                let mask = (chosen.0[i / 4] >> (16 * (i % 4))) as u32 & 0xffff;
                if mask != 0 {
                    let base = (l * 512 + i * LANES) as u32;
                    let far = distances(points, eye);
                    append_keys(mask, &far, |i| base + i as u32, keys, &mut n);
                }
            }
        }
        n
    }

    #[inline(always)]
    pub(super) fn near_blocks(boxes: &[Boxes], eye: Eye, bound: u32, out: &mut [u32]) -> usize {
        let mut n = 0;
        for (g, group) in boxes.iter().enumerate() {
            let mut far = [0u32; LANES];
            for axis in 0..3 {
                let at = eye.at[axis];
                for (i, far) in far.iter_mut().enumerate() {
                    let (low, high) = (group.low[axis][i], group.high[axis][i]);
                    // One of the two is zero.
                    let gap = (low.max(at) - at) + (high.max(at) - high);
                    let gap = gap.min(FAR);
                    *far += gap * gap;
                }
            }
            for (i, far) in far.into_iter().enumerate() {
                out[n] = (g * LANES + i) as u32;
                n += usize::from(far < bound);
            }
        }
        n
    }

    pub(super) fn gather(
        blocks: &[Block],
        picked: &[u32],
        eye: Eye,
        bound: u32,
        keys: &mut [u64],
    ) -> usize {
        let at = eye.at.map(|c| c as i16);
        let mut n = 0;
        for block in picked.iter().map(|b| &blocks[*b as usize]) {
            let far = distances(&block.at, at);
            for (far, slot) in far.into_iter().zip(block.slot) {
                keys[n] = u64::from(far) << 32 | u64::from(slot);
                n += usize::from((far < bound) & (slot != eye.own));
            }
        }
        n
    }

    pub(super) fn partition(keys: &mut [u64], pivot: u64, spill: &mut [u64]) -> usize {
        let mut n = 0;
        for i in 0..keys.len() {
            let key = keys[i];
            keys[n] = key;
            spill[i - n] = key;
            n += usize::from(key < pivot);
        }
        let above = keys.len() - n;
        keys[n..].copy_from_slice(&spill[..above]);
        n
    }

    #[inline(always)]
    pub(super) fn farthest(keys: &[u64]) -> u64 {
        keys.iter().fold(0, |far, key| far.max(*key))
    }

    pub(super) fn sort_few(keys: &mut [u64]) {
        keys.sort_unstable();
    }

    #[inline(always)]
    pub(super) fn mark(keys: &[u64], bits: &mut [Line]) {
        for key in keys {
            let slot = *key as u32 as usize;
            bits[slot / 512].0[slot % 512 / 64] |= 1 << (slot % 64);
        }
    }
}

/// `scan`, `pick` and `gather` written out, because `rustc` does not find the
/// multiply-and-add; the rest are the portable loops, compiled for AVX2 and BMI.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Block, Bounds, Boxes, Eye, Flat, LANES, Line, Sixteen, portable};
    use core::arch::x86_64::*;

    type Pair = (__m256i, __m256i);

    /// The viewer's coordinates as [`distances`] subtracts them.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn splat(eye: Eye) -> Pair {
        let [x, y, z] = eye.at;
        (
            _mm256_set1_epi32((x & 0xffff | z << 16) as i32),
            _mm256_set1_epi32((y & 0xffff) as i32),
        )
    }

    /// Sixteen squared distances.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn distances(points: &Sixteen, eye: Pair) -> Pair {
        let half = |i: usize| {
            // SAFETY: `xz` and `yw` are 64 readable bytes each and `i` is 0 or 1, so 32 bytes
            // are read within them; `loadu` needs no alignment.
            let (xz, yw) = unsafe {
                (
                    _mm256_loadu_si256(points.xz.as_ptr().cast::<__m256i>().add(i)),
                    _mm256_loadu_si256(points.yw.as_ptr().cast::<__m256i>().add(i)),
                )
            };
            let (xz, yw) = (_mm256_sub_epi16(xz, eye.0), _mm256_sub_epi16(yw, eye.1));
            _mm256_add_epi32(_mm256_madd_epi16(xz, xz), _mm256_madd_epi16(yw, yw))
        };
        (half(0), half(1))
    }

    /// Which of 32 squared distances are below `bound`, a vector of equal lanes under 2^30.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn below(far: [Pair; 2], bound: __m256i) -> u32 {
        let near = |far| {
            // Distances use all 32 bits, but the comparison is signed.
            let far = _mm256_min_epu32(far, _mm256_set1_epi32(1 << 30));
            _mm256_cmpgt_epi32(bound, far)
        };
        let low = _mm256_packs_epi32(near(far[0].0), near(far[0].1));
        let high = _mm256_packs_epi32(near(far[1].0), near(far[1].1));
        // Packing works within 128-bit halves; put the pieces in order.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let bytes = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(low, high), order);
        _mm256_movemask_epi8(bytes) as u32
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn array(far: Pair) -> [u32; LANES] {
        let mut out = [0; LANES];
        // SAFETY: `out` is 64 writable bytes, and `storeu` needs no alignment.
        unsafe {
            _mm256_storeu_si256(out.as_mut_ptr().cast(), far.0);
            _mm256_storeu_si256(out.as_mut_ptr().add(8).cast(), far.1);
        }
        out
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    pub(super) fn scan(
        flat: Flat<'_>,
        eye: Eye,
        bounds: Bounds,
        seen: &[Line],
        next: &mut [Line],
        keys: &mut [u64],
    ) -> usize {
        let at = splat(eye);
        let limit = |bound: u32| _mm256_set1_epi32(bound.min(1 << 30) as i32);
        let (show, keep) = (limit(bounds.show), limit(bounds.keep));
        let (ordinary, key) = (limit(bounds.ordinary), limit(bounds.key));
        let mut n = 0;
        for (l, points) in flat.at.iter().enumerate() {
            for (w, points) in points.as_chunks::<4>().0.iter().enumerate() {
                let word = l * 8 + w;
                let far = [0, 2].map(|i| [i, i + 1].map(|i| distances(&points[i], at)));
                let mask =
                    |bound| u64::from(below(far[1], bound)) << 32 | u64::from(below(far[0], bound));
                let exempt = flat.exempt[l].0[w];
                let ordinary = if exempt == 0 { 0 } else { mask(ordinary) };
                let (visible, wanted) = portable::decide(
                    [mask(show), mask(keep), ordinary],
                    portable::others(flat.present[l].0[w], word, eye),
                    seen[l].0[w],
                    exempt,
                    bounds.key_visible,
                );
                next[l].0[w] = visible;
                let near = mask(key) & wanted;
                if near == 0 {
                    continue;
                }
                for (i, far) in far.into_iter().flatten().enumerate() {
                    let base = (word * 64 + 16 * i) as u32;
                    let near = (near >> (16 * i)) as u32 & 0xffff;
                    if near != 0 {
                        let far = array(far);
                        portable::append_keys(near, &far, |i| base + i as u32, keys, &mut n);
                    }
                }
            }
        }
        n
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    pub(super) fn pick(at: &[[Sixteen; 32]], eye: Eye, chosen: &[Line], keys: &mut [u64]) -> usize {
        let eye = splat(eye);
        let mut n = 0;
        for (l, (points, chosen)) in at.iter().zip(chosen).enumerate() {
            for (i, points) in points.iter().enumerate() {
                let mask = (chosen.0[i / 4] >> (16 * (i % 4))) as u32 & 0xffff;
                if mask != 0 {
                    let base = (l * 512 + i * LANES) as u32;
                    let far = array(distances(points, eye));
                    portable::append_keys(mask, &far, |i| base + i as u32, keys, &mut n);
                }
            }
        }
        n
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    pub(super) fn near_blocks(boxes: &[Boxes], eye: Eye, bound: u32, out: &mut [u32]) -> usize {
        portable::near_blocks(boxes, eye, bound, out)
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    pub(super) fn gather(
        blocks: &[Block],
        picked: &[u32],
        eye: Eye,
        bound: u32,
        keys: &mut [u64],
    ) -> usize {
        let at = splat(eye);
        let mut n = 0;
        for block in picked.iter().map(|b| &blocks[*b as usize]) {
            // Most points of a block that is near enough are too: no branches.
            for (far, slot) in array(distances(&block.at, at)).into_iter().zip(block.slot) {
                keys[n] = u64::from(far) << 32 | u64::from(slot);
                n += usize::from((far < bound) & (slot != eye.own));
            }
        }
        n
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,popcnt")]
    pub(super) fn mark(keys: &[u64], bits: &mut [Line]) {
        portable::mark(keys, bits);
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{Block, Bounds, Boxes, Eye, FEW, Flat, LANES, Line, Sixteen, portable};
    use crate::crowd::FAR;
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load<T: Copy, const N: usize>(from: &[T; N]) -> __m512i {
        const { assert!(size_of::<[T; N]>() == 64) };
        // SAFETY: `from` is 64 readable bytes, and `loadu` needs no alignment.
        unsafe { _mm512_loadu_si512(from.as_ptr().cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store_u64(to: &mut [u64; 8], v: __m512i) {
        // SAFETY: `to` is 64 writable bytes, and `storeu` needs no alignment.
        unsafe { _mm512_storeu_si512(to.as_mut_ptr().cast(), v) }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store_u32(to: &mut [u32; 16], v: __m512i) {
        // SAFETY: `to` is 64 writable bytes, and `storeu` needs no alignment.
        unsafe { _mm512_storeu_si512(to.as_mut_ptr().cast(), v) }
    }

    /// `N` elements of `slice` from `at`.
    #[inline(always)]
    fn chunk<T, const N: usize>(slice: &mut [T], at: usize) -> &mut [T; N] {
        (&mut slice[at..at + N]).try_into().expect("N long")
    }

    /// The viewer's coordinates as [`distances`] subtracts them.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn splat(eye: Eye) -> (__m512i, __m512i) {
        let [x, y, z] = eye.at;
        (
            _mm512_set1_epi32((x & 0xffff | z << 16) as i32),
            _mm512_set1_epi32((y & 0xffff) as i32),
        )
    }

    /// Sixteen squared distances.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn distances(points: &Sixteen, eye: (__m512i, __m512i)) -> __m512i {
        let xz = _mm512_sub_epi16(load(&points.xz), eye.0);
        let yw = _mm512_sub_epi16(load(&points.yw), eye.1);
        _mm512_add_epi32(_mm512_madd_epi16(xz, xz), _mm512_madd_epi16(yw, yw))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn lanes() -> __m512i {
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)
    }

    /// Writes the keys of the points in `mask` to `keys[n..]` and returns `n` after them.
    #[inline]
    #[target_feature(enable = "avx512f,popcnt")]
    fn append_keys(mask: u16, far: __m512i, slot: __m512i, keys: &mut [u64], n: usize) -> usize {
        let far = _mm512_maskz_compress_epi32(mask, far);
        let slot = _mm512_maskz_compress_epi32(mask, slot);
        // The slot is the low half of a key, the distance the high one.
        let low = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        let high = _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
        let out: &mut [u64; LANES] = chunk(keys, n);
        store_u64(chunk(out, 0), _mm512_permutex2var_epi32(slot, low, far));
        store_u64(chunk(out, 8), _mm512_permutex2var_epi32(slot, high, far));
        n + mask.count_ones() as usize
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn scan(
        flat: Flat<'_>,
        eye: Eye,
        bounds: Bounds,
        seen: &[Line],
        next: &mut [Line],
        keys: &mut [u64],
    ) -> usize {
        if bounds.ordinary == 0 {
            scan_for::<false>(flat, eye, bounds, seen, next, keys)
        } else {
            scan_for::<true>(flat, eye, bounds, seen, next, keys)
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    fn scan_for<const EXEMPT: bool>(
        flat: Flat<'_>,
        eye: Eye,
        bounds: Bounds,
        seen: &[Line],
        next: &mut [Line],
        keys: &mut [u64],
    ) -> usize {
        /// `a & b | c`.
        const AND_OR: i32 = 0xea;
        /// Lines measured before the first of them is read: a load that covers several stores
        /// has to wait until they have left the store buffer.
        const AHEAD: usize = 8;
        type Bits = [[u16; 32]; AHEAD];
        let at = splat(eye);
        let limit = |bound: u32| _mm512_set1_epi32(bound as i32);
        let (show, keep) = (limit(bounds.show), limit(bounds.keep));
        let (ordinary, key) = (limit(bounds.ordinary), limit(bounds.key));
        let [mut shown, mut kept, mut spared, mut near]: [Bits; 4] = [[[0; 32]; AHEAD]; 4];
        let mut n = 0;
        for (first, group) in (0..).step_by(AHEAD).zip(flat.at.chunks(AHEAD)) {
            // Masks leave through memory: that is cheaper than joining them to words first.
            for (l, points) in group.iter().enumerate() {
                for (i, points) in points.iter().enumerate() {
                    let far = distances(points, at);
                    shown[l][i] = _mm512_cmplt_epu32_mask(far, show);
                    kept[l][i] = _mm512_cmplt_epu32_mask(far, keep);
                    near[l][i] = _mm512_cmplt_epu32_mask(far, key);
                    if EXEMPT {
                        spared[l][i] = _mm512_cmplt_epu32_mask(far, ordinary);
                    }
                }
            }
            for (i, points) in group.iter().enumerate() {
                let l = first + i;
                let mut others = flat.present[l];
                if l == eye.own as usize / 512 {
                    others.0[eye.own as usize % 512 / 64] &= !(1 << (eye.own % 64));
                }
                let others = load(&others.0);
                let mut visible = _mm512_ternarylogic_epi64::<AND_OR>(
                    load(&kept[i]),
                    load(&seen[l].0),
                    load(&shown[i]),
                );
                if EXEMPT {
                    let exempt = load(&flat.exempt[l].0);
                    visible =
                        _mm512_ternarylogic_epi64::<AND_OR>(load(&spared[i]), exempt, visible);
                }
                let visible = _mm512_and_si512(visible, others);
                store_u64(&mut next[l].0, visible);
                let wanted = if bounds.key_visible { visible } else { others };
                let near = _mm512_and_si512(load(&near[i]), wanted);
                n = pick_line(points, l, at, near, keys, n);
            }
        }
        n
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn pick(at: &[[Sixteen; 32]], eye: Eye, chosen: &[Line], keys: &mut [u64]) -> usize {
        let eye = splat(eye);
        let mut n = 0;
        for (l, (points, chosen)) in at.iter().zip(chosen).enumerate() {
            n = pick_line(points, l, eye, load(&chosen.0), keys, n);
        }
        n
    }

    /// Writes the keys of the `chosen` slots of line `l` to `keys[n..]` and returns `n` after
    /// them.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    fn pick_line(
        points: &[Sixteen; 32],
        l: usize,
        eye: (__m512i, __m512i),
        chosen: __m512i,
        keys: &mut [u64],
        mut n: usize,
    ) -> usize {
        let mut some = _mm512_test_epi16_mask(chosen, chosen);
        let mut masks = [0u16; 32];
        // SAFETY: `masks` is 64 writable bytes, and `storeu` needs no alignment.
        unsafe { _mm512_storeu_si512(masks.as_mut_ptr().cast(), chosen) };
        while some != 0 {
            let i = some.trailing_zeros() as usize % 32;
            some &= some - 1;
            let base = _mm512_set1_epi32((l * 512 + i * LANES) as i32);
            let slot = _mm512_add_epi32(base, lanes());
            n = append_keys(masks[i], distances(&points[i], eye), slot, keys, n);
        }
        n
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn near_blocks(boxes: &[Boxes], eye: Eye, bound: u32, out: &mut [u32]) -> usize {
        let at = eye.at.map(|c| _mm512_set1_epi32(c as i32));
        let bound = _mm512_set1_epi32(bound as i32);
        let most = _mm512_set1_epi32(FAR as i32);
        let mut number = lanes();
        let mut n = 0;
        for group in boxes {
            let [x, y, z] = [0, 1, 2].map(|axis| {
                let (low, high) = (load(&group.low[axis]), load(&group.high[axis]));
                let gap = _mm512_add_epi32(
                    _mm512_sub_epi32(_mm512_max_epu32(low, at[axis]), at[axis]),
                    _mm512_sub_epi32(_mm512_max_epu32(high, at[axis]), high),
                );
                let gap = _mm512_min_epu32(gap, most);
                // The upper halves are zero and `FAR` fits the lower, so this is the square.
                _mm512_madd_epi16(gap, gap)
            });
            let far = _mm512_add_epi32(_mm512_add_epi32(x, y), z);
            let near = _mm512_cmplt_epu32_mask(far, bound);
            store_u32(chunk(out, n), _mm512_maskz_compress_epi32(near, number));
            n += near.count_ones() as usize;
            number = _mm512_add_epi32(number, _mm512_set1_epi32(LANES as i32));
        }
        n
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn gather(
        blocks: &[Block],
        picked: &[u32],
        eye: Eye,
        bound: u32,
        keys: &mut [u64],
    ) -> usize {
        let at = splat(eye);
        let bound = _mm512_set1_epi32(bound as i32);
        let own = _mm512_set1_epi32(eye.own as i32);
        let mut n = 0;
        for block in picked.iter().map(|b| &blocks[*b as usize]) {
            let far = distances(&block.at, at);
            let slot = load(&block.slot);
            let near = _mm512_cmplt_epu32_mask(far, bound);
            let near = _mm512_mask_cmpneq_epi32_mask(near, slot, own);
            n = append_keys(near, far, slot, keys, n);
        }
        n
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn partition(keys: &mut [u64], pivot: u64, spill: &mut [u64]) -> usize {
        let split = _mm512_set1_epi64(pivot as i64);
        let whole = keys.len() / 8 * 8;
        let (mut n, mut above) = (0, 0);
        for at in (0..whole).step_by(8) {
            let v = load::<u64, 8>(chunk(keys, at));
            let under = _mm512_cmplt_epu64_mask(v, split);
            // `n <= at`, so this overwrites only what has been read.
            store_u64(chunk(keys, n), _mm512_maskz_compress_epi64(under, v));
            store_u64(chunk(spill, above), _mm512_maskz_compress_epi64(!under, v));
            let under = under.count_ones() as usize;
            n += under;
            above += 8 - under;
        }
        for at in whole..keys.len() {
            let key = keys[at];
            keys[n] = key;
            spill[above] = key;
            n += usize::from(key < pivot);
            above += usize::from(key >= pivot);
        }
        keys[n..].copy_from_slice(&spill[..above]);
        n
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn farthest(keys: &[u64]) -> u64 {
        portable::farthest(keys)
    }

    /// Counts for each key the smaller ones: that is its place.
    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn sort_few(keys: &mut [u64]) {
        let n = keys.len();
        let mut all = [u64::MAX; FEW];
        all[..n].copy_from_slice(keys);
        let eights: [&[u64; 8]; 4] = core::array::from_fn(|i| &all.as_chunks().0[i]);
        let eights = eights.map(|eight| load(eight));
        let mut places = [_mm512_setzero_si512(); 4];
        for key in &all[..n] {
            let key = _mm512_set1_epi64(*key as i64);
            for (places, eight) in places.iter_mut().zip(eights) {
                let above = _mm512_cmpgt_epu64_mask(eight, key);
                *places = _mm512_mask_add_epi64(*places, above, *places, _mm512_set1_epi64(1));
            }
        }
        let mut to = [0; FEW];
        for (to, places) in to.as_chunks_mut::<8>().0.iter_mut().zip(places) {
            store_u64(to, places);
        }
        for (key, to) in all[..n].iter().zip(to) {
            keys[to as usize] = *key;
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,bmi1,bmi2,popcnt")]
    pub(super) fn mark(keys: &[u64], bits: &mut [Line]) {
        portable::mark(keys, bits);
    }
}
