//! The handful of 64-lane primitives [`StrataBitmap`](super::StrataBitmap) is built from, for
//! AVX-512 VBMI2, AVX2, and portable scalar code.
//!
//! Every method is `#[inline(always)]` so that it is compiled inside the `#[target_feature]`
//! entry points in [`dispatch`] and picks up their instruction set. The code between the two must
//! follow: never call a kernel method from a closure. Closures do not inherit the features, and
//! unless LLVM happens to inline one early, every intrinsic in it becomes a function call.

/// 64 bytes, aligned.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub(super) struct B64(pub [u8; 64]);

/// # Safety
/// Callers of any method must have verified the implementor's CPU features. Pointer arguments
/// must have 64 readable bytes unless stated otherwise.
pub(super) trait Kernel: Copy {
    /// A 512-bit vector.
    type V: Copy;
    /// Whether expanding and permuting 64 bytes takes an instruction each. If not, looking a short
    /// list up with a [`Sieve`](super::Sieve) beats comparing whole strata.
    const PERMUTES: bool = false;
    unsafe fn zero() -> Self::V;
    unsafe fn load(p: *const u8) -> Self::V;
    unsafe fn store(v: Self::V) -> B64;
    /// Store to 64 writable bytes of any alignment.
    unsafe fn write(v: Self::V, p: *mut u8);
    /// Add one to the byte lanes in `m`.
    unsafe fn increment(v: Self::V, m: u64) -> Self::V;
    unsafe fn and(a: Self::V, b: Self::V) -> Self::V;
    unsafe fn popcount(v: Self::V) -> u32;
    /// Deposit the low bits of `x` at the set positions of `mask`.
    unsafe fn pdep(x: u64, mask: u64) -> u64;
    /// Unpack 64 little-endian `b`-bit fields into bytes (`b <= 6`).
    unsafe fn unpack(p: *const u8, b: u32) -> Self::V;
    /// Move byte `r` of `v`, plus one, to the lane of the `r`-th set bit of `m`; zero elsewhere.
    unsafe fn expand_inc(m: u64, v: Self::V) -> Self::V;
    /// Mask of byte lanes greater than `x < 64`.
    unsafe fn gt8(v: Self::V, x: u8) -> u64;
    /// Sum of all byte lanes.
    unsafe fn sum8(v: Self::V) -> usize;
    /// Consecutive bytes at `p` fill the lanes in `m`; other lanes keep `keep`.
    unsafe fn expand8(keep: Self::V, m: u64, p: *const u8) -> Self::V;
    /// Consecutive `u16`s at `p` fill the lanes in `m`; other lanes keep `keep`.
    unsafe fn expand16(keep: Self::V, m: u32, p: *const u8) -> Self::V;
    /// Byte lanes of `a` equal to the same lane of any of `bs[..n]`, `n` even.
    unsafe fn hits8(a: Self::V, bs: *const Self::V, n: usize) -> u64;
    /// Byte lanes equal in both `a` and `c` to those of any one of `(bs, ds)[..n]`, `n` even.
    unsafe fn hits10(
        a: Self::V,
        c: Self::V,
        bs: *const Self::V,
        ds: *const Self::V,
        n: usize,
    ) -> u64;
    /// 64 packed 2-bit fields starting with field `first`, one per byte. Reads 64 bytes at
    /// `p + first / 4`.
    unsafe fn crumbs(p: *const u8, first: usize) -> Self::V;
    /// Consecutive bytes of `v` fill the lanes in `m`; other lanes keep `keep`.
    unsafe fn expand(keep: Self::V, m: u64, v: Self::V) -> Self::V;
    /// [`expand8`](Self::expand8) of the suffixes at `p`, together with [`expand`](Self::expand)
    /// of their [`crumbs`](Self::crumbs).
    #[inline(always)]
    unsafe fn expand10(
        keep: [Self::V; 2],
        m: u64,
        p: *const u8,
        crumbs: *const u8,
        first: usize,
    ) -> [Self::V; 2] {
        // SAFETY: the same contract.
        unsafe {
            [
                Self::expand8(keep[0], m, p),
                Self::expand(keep[1], m, Self::crumbs(crumbs, first)),
            ]
        }
    }
    /// `u16` lanes of `a` equal to the same lane of any of `bs[..n]`, `n` even.
    unsafe fn hits16(a: Self::V, bs: *const Self::V, n: usize) -> u32;
    /// Decode a block: bytes in `m & !x` hold one bit, given by 3-bit indexes at `singles`;
    /// bytes in `x` are copied from `literals`.
    unsafe fn block(m: u64, x: u64, singles: *const u8, literals: *const u8) -> Self::V;
    /// The `r`-th lane set in `m` names the byte `(lane, p[r])`; bit `r` of the result is bit
    /// `lane * 256 + p[r]` of the 2 KiB bitmap at `bits`.
    unsafe fn probe(bits: *const u64, m: u64, p: *const u8) -> u64;
    /// Whether `x` is among the first `n < 32` of the 32 bytes at `p`.
    #[inline(always)]
    unsafe fn find(p: *const u8, n: usize, x: u8) -> bool {
        // SAFETY: `n` bytes are readable.
        unsafe { core::slice::from_raw_parts(p, n) }.contains(&x)
    }
    /// Hint that the cache line of `p`, which may be any address, is needed soon.
    #[inline(always)]
    unsafe fn prefetch(p: *const u8) {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: a prefetch never faults, and SSE is part of x86-64.
        unsafe {
            core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T0 }>(p.cast());
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = p;
    }
    /// Append `base + i` for every set bit `i` of `w` at `out` (80 writable slots). Returns the
    /// number of values.
    unsafe fn emit(out: *mut u32, base: u32, w: u64) -> usize;

    // The rest is called only if `PERMUTES`.

    /// Mask of equal byte lanes.
    #[inline(always)]
    unsafe fn eq8(_a: Self::V, _b: Self::V) -> u64 {
        unreachable!()
    }
    /// Byte `i` of the result is byte `16 * w + i / 4` of `v`, `w < 4`.
    #[inline(always)]
    unsafe fn quad(_v: Self::V, _w: usize) -> Self::V {
        unreachable!()
    }
    /// `x` in every byte.
    #[inline(always)]
    unsafe fn splat(_x: u8) -> Self::V {
        unreachable!()
    }
    /// Byte `i` of the result is byte `at[i] < 64` of `v`.
    #[inline(always)]
    unsafe fn pick(_v: Self::V, _at: Self::V) -> Self::V {
        unreachable!()
    }
    /// Byte `i` of the result is `(p[i] >> SHIFT) as u8 & mask`, for 64 `u16`s at `p`.
    #[inline(always)]
    unsafe fn field<const SHIFT: u32>(_p: *const u16, _mask: u8) -> Self::V {
        unreachable!()
    }
}

/// Work that is generic over the kernel.
pub(super) trait Op {
    type Out;
    /// # Safety
    /// The CPU must support `K`.
    unsafe fn run<K: Kernel>(self) -> Self::Out;
}

/// Instruction set selected for the current CPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Backend {
    #[cfg(target_arch = "x86_64")]
    Avx512,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    Scalar,
}

impl Backend {
    #[inline]
    pub(super) fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected as has;
            if has!("avx2") && has!("bmi1") && has!("bmi2") && has!("lzcnt") && has!("popcnt") {
                if has!("avx512f")
                    && has!("avx512bw")
                    && has!("avx512vl")
                    && has!("avx512vbmi")
                    && has!("avx512vbmi2")
                    && has!("avx512vpopcntdq")
                {
                    return Self::Avx512;
                }
                return Self::Avx2;
            }
        }
        Self::Scalar
    }

    /// Every backend this CPU can run, for differential tests.
    #[cfg(test)]
    pub(super) fn all() -> Vec<Self> {
        let mut v = vec![Self::Scalar];
        #[cfg(target_arch = "x86_64")]
        {
            let best = Self::detect();
            if best != Self::Scalar {
                v.push(Self::Avx2);
            }
            if best == Self::Avx512 {
                v.push(best);
            }
        }
        v
    }

    #[inline]
    pub(super) fn dispatch<O: Op>(self, op: O) -> O::Out {
        // SAFETY: `detect` (and `all`) only yield backends whose features are present.
        unsafe {
            match self {
                #[cfg(target_arch = "x86_64")]
                Self::Avx512 => x86::run_avx512(op),
                #[cfg(target_arch = "x86_64")]
                Self::Avx2 => x86::run_avx2(op),
                Self::Scalar => op.run::<Scalar>(),
            }
        }
    }
}

#[inline(always)]
pub(super) unsafe fn read_u64(p: *const u8) -> u64 {
    // SAFETY: the caller guarantees 8 readable bytes.
    unsafe { p.cast::<u64>().read_unaligned() }
}

/// Spread bits 0..8 to the low bit of each byte.
const LSB: u64 = 0x0101_0101_0101_0101;

// ============================================================================
// Portable scalar (written so LLVM vectorizes the lane loops on SSE2 / NEON)
// ============================================================================

#[derive(Clone, Copy)]
pub(super) struct Scalar;

#[inline(always)]
fn collect_mask(acc: &[u8; 64]) -> u64 {
    let mut m = 0u64;
    for (g, c) in acc.as_chunks::<8>().0.iter().enumerate() {
        let x = u64::from_le_bytes(*c) & LSB;
        m |= (x.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (8 * g);
    }
    m
}

#[inline(always)]
unsafe fn emit_scalar(out: *mut u32, base: u32, mut w: u64) -> usize {
    let n = w.count_ones() as usize;
    let mut o = out;
    while w != 0 {
        // SAFETY: at most 64 values are written.
        unsafe {
            *o = base + w.trailing_zeros();
            o = o.add(1);
        }
        w &= w - 1;
    }
    n
}

#[inline(always)]
unsafe fn probe_scalar(bits: *const u64, mut m: u64, p: *const u8) -> u64 {
    let mut hits = 0;
    let mut r = 0;
    while m != 0 {
        // SAFETY: `lane * 4 + (x >> 6) < 256`, and at most 64 suffixes are read.
        unsafe {
            let x = *p.add(r) as usize;
            let word = *bits.add(m.trailing_zeros() as usize * 4 + (x >> 6));
            hits |= (word >> (x & 63) & 1) << r;
        }
        r += 1;
        m &= m - 1;
    }
    hits
}

// SAFETY (all methods): pointers follow the trait contract; everything else is plain Rust.
impl Kernel for Scalar {
    type V = B64;
    #[inline(always)]
    unsafe fn zero() -> B64 {
        B64([0; 64])
    }
    #[inline(always)]
    unsafe fn load(p: *const u8) -> B64 {
        unsafe { p.cast::<B64>().read_unaligned() }
    }
    #[inline(always)]
    unsafe fn store(v: B64) -> B64 {
        v
    }
    #[inline(always)]
    unsafe fn write(v: B64, p: *mut u8) {
        unsafe { p.cast::<B64>().write_unaligned(v) }
    }
    #[inline(always)]
    unsafe fn increment(mut v: B64, mut m: u64) -> B64 {
        while m != 0 {
            v.0[m.trailing_zeros() as usize] += 1;
            m &= m - 1;
        }
        v
    }
    #[inline(always)]
    unsafe fn and(a: B64, b: B64) -> B64 {
        B64(core::array::from_fn(|i| a.0[i] & b.0[i]))
    }
    #[inline(always)]
    unsafe fn popcount(v: B64) -> u32 {
        v.0.as_chunks::<8>()
            .0
            .iter()
            .map(|c| u64::from_le_bytes(*c).count_ones())
            .sum()
    }
    #[inline(always)]
    unsafe fn pdep(mut x: u64, mut mask: u64) -> u64 {
        let mut r = 0;
        while mask != 0 {
            let low = mask & mask.wrapping_neg();
            r |= low & (x & 1).wrapping_neg();
            x >>= 1;
            mask ^= low;
        }
        r
    }
    #[inline(always)]
    unsafe fn unpack(p: *const u8, b: u32) -> B64 {
        let mut out = [0u8; 64];
        let low = (1u64 << b) - 1;
        for (g, lanes) in out.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let x = u64::from_le(unsafe { read_u64(p.add(g * b as usize)) });
            for (i, l) in lanes.iter_mut().enumerate() {
                *l = ((x >> (i as u32 * b)) & low) as u8;
            }
        }
        B64(out)
    }
    #[inline(always)]
    unsafe fn expand_inc(mut m: u64, v: B64) -> B64 {
        let mut out = [0u8; 64];
        let mut r = 0;
        while m != 0 {
            out[m.trailing_zeros() as usize] = v.0[r & 63] + 1;
            r += 1;
            m &= m - 1;
        }
        B64(out)
    }
    #[inline(always)]
    unsafe fn gt8(v: B64, x: u8) -> u64 {
        collect_mask(&core::array::from_fn(|i| (v.0[i] > x) as u8))
    }
    #[inline(always)]
    unsafe fn sum8(v: B64) -> usize {
        v.0.iter().map(|&x| x as usize).sum()
    }
    #[inline(always)]
    unsafe fn expand8(keep: B64, mut m: u64, mut p: *const u8) -> B64 {
        let mut out = keep.0;
        while m != 0 {
            unsafe {
                out[m.trailing_zeros() as usize] = *p;
                p = p.add(1);
            }
            m &= m - 1;
        }
        B64(out)
    }
    #[inline(always)]
    unsafe fn expand16(keep: B64, mut m: u32, mut p: *const u8) -> B64 {
        let mut out = keep.0;
        while m != 0 {
            let l = 2 * m.trailing_zeros() as usize;
            unsafe {
                out[l] = *p;
                out[l + 1] = *p.add(1);
                p = p.add(2);
            }
            m &= m - 1;
        }
        B64(out)
    }
    #[inline(always)]
    unsafe fn hits8(a: B64, bs: *const B64, n: usize) -> u64 {
        let mut acc = [0u8; 64];
        for j in 0..n {
            let b = unsafe { &(*bs.add(j)).0 };
            for i in 0..64 {
                acc[i] |= (a.0[i] == b[i]) as u8;
            }
        }
        collect_mask(&acc)
    }
    #[inline(always)]
    unsafe fn hits10(a: B64, c: B64, bs: *const B64, ds: *const B64, n: usize) -> u64 {
        let mut acc = [0u8; 64];
        for j in 0..n {
            let (b, d) = unsafe { (&(*bs.add(j)).0, &(*ds.add(j)).0) };
            for i in 0..64 {
                acc[i] |= (((a.0[i] ^ b[i]) | (c.0[i] ^ d[i])) == 0) as u8;
            }
        }
        collect_mask(&acc)
    }
    #[inline(always)]
    unsafe fn crumbs(p: *const u8, first: usize) -> B64 {
        B64(core::array::from_fn(|i| {
            let i = first % 4 + i;
            unsafe { *p.add(first / 4 + i / 4) >> (2 * (i % 4)) & 3 }
        }))
    }
    #[inline(always)]
    unsafe fn expand(keep: B64, m: u64, v: B64) -> B64 {
        unsafe { Self::expand8(keep, m, v.0.as_ptr()) }
    }
    #[inline(always)]
    unsafe fn hits16(a: B64, bs: *const B64, n: usize) -> u32 {
        let mut acc = [0u8; 64];
        for j in 0..n {
            let b = unsafe { &(*bs.add(j)).0 };
            for i in 0..32 {
                let x = u16::from_ne_bytes([a.0[2 * i], a.0[2 * i + 1]]);
                let y = u16::from_ne_bytes([b[2 * i], b[2 * i + 1]]);
                acc[i] |= (x == y) as u8;
            }
        }
        collect_mask(&acc) as u32
    }
    #[inline(always)]
    unsafe fn block(m: u64, x: u64, singles: *const u8, mut literals: *const u8) -> B64 {
        let idx = unsafe { Self::unpack(singles, 3) };
        let mut out = [0u8; 64];
        let mut s = m & !x;
        let mut r = 0;
        while s != 0 {
            out[s.trailing_zeros() as usize] = 1 << idx.0[r & 63];
            r += 1;
            s &= s - 1;
        }
        let mut l = x;
        while l != 0 {
            unsafe {
                out[l.trailing_zeros() as usize] = *literals;
                literals = literals.add(1);
            }
            l &= l - 1;
        }
        B64(out)
    }
    #[inline(always)]
    unsafe fn probe(bits: *const u64, m: u64, p: *const u8) -> u64 {
        unsafe { probe_scalar(bits, m, p) }
    }
    #[inline(always)]
    unsafe fn emit(out: *mut u32, base: u32, w: u64) -> usize {
        unsafe { emit_scalar(out, base, w) }
    }
}

// ============================================================================
// x86-64
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{B64, Kernel, LSB, Op, emit_scalar, probe_scalar, read_u64};
    use core::arch::x86_64::*;

    #[target_feature(
        enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512vpopcntdq,avx2,bmi1,bmi2,lzcnt,popcnt"
    )]
    pub(super) unsafe fn run_avx512<O: Op>(op: O) -> O::Out {
        // SAFETY: features enabled on this function.
        unsafe { op.run::<Avx512>() }
    }

    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt,popcnt")]
    pub(super) unsafe fn run_avx2<O: Op>(op: O) -> O::Out {
        // SAFETY: features enabled on this function.
        unsafe { op.run::<Avx2>() }
    }

    /// Byte `i` of field group `g = i / 8` comes from packed byte `g * b + i % 8`.
    static SPREAD: [B64; 7] = {
        let mut t = [B64([0; 64]); 7];
        let mut b = 0;
        while b < 7 {
            let mut i = 0;
            while i < 64 {
                t[b].0[i] = ((i / 8) * b + i % 8) as u8;
                i += 1;
            }
            b += 1;
        }
        t
    };
    /// Field `i % 8` of each group starts at bit `(i % 8) * b`.
    static SHIFTS: [B64; 7] = {
        let mut t = [B64([0; 64]); 7];
        let mut b = 0;
        while b < 7 {
            let mut i = 0;
            while i < 64 {
                t[b].0[i] = ((i % 8) * b) as u8;
                i += 1;
            }
            b += 1;
        }
        t
    };
    /// `SPLAT[x]` holds `x` in every byte.
    static SPLAT: [u32; 64] = {
        let mut t = [0; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = i as u32 * 0x0101_0101;
            i += 1;
        }
        t
    };
    /// Like `SHIFTS[2]`, for fields that start `r` fields into their byte.
    static CRUMB_SHIFTS: [B64; 4] = {
        let mut t = [B64([0; 64]); 4];
        let mut r = 0;
        while r < 4 {
            let mut i = 0;
            while i < 64 {
                t[r].0[i] = ((i % 8 + r) * 2) as u8;
                i += 1;
            }
            r += 1;
        }
        t
    };
    /// Byte `i` comes from byte `16 * w + i / 4`.
    static QUADS: [B64; 4] = {
        let mut t = [B64([0; 64]); 4];
        let mut w = 0;
        while w < 4 {
            let mut i = 0;
            while i < 64 {
                t[w].0[i] = (16 * w + i / 4) as u8;
                i += 1;
            }
            w += 1;
        }
        t
    };
    static ONE_HOT: B64 = {
        let mut t = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = 1 << (i % 8);
            i += 1;
        }
        B64(t)
    };
    static IDENTITY: B64 = {
        let mut t = [0u8; 64];
        let mut i = 0;
        while i < 64 {
            t[i] = i as u8;
            i += 1;
        }
        B64(t)
    };

    #[derive(Clone, Copy)]
    pub(super) struct Avx512;

    #[inline(always)]
    unsafe fn table(t: &B64) -> __m512i {
        unsafe { _mm512_load_si512(t.0.as_ptr().cast()) }
    }

    // SAFETY (all methods): run only inside `run_avx512`; pointers follow the trait contract.
    impl Kernel for Avx512 {
        type V = __m512i;
        const PERMUTES: bool = true;
        #[inline(always)]
        unsafe fn zero() -> __m512i {
            unsafe { _mm512_setzero_si512() }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> __m512i {
            unsafe { _mm512_loadu_si512(p.cast()) }
        }
        #[inline(always)]
        unsafe fn store(v: __m512i) -> B64 {
            let mut o = B64([0; 64]);
            unsafe { _mm512_store_si512(o.0.as_mut_ptr().cast(), v) };
            o
        }
        #[inline(always)]
        unsafe fn write(v: __m512i, p: *mut u8) {
            unsafe { _mm512_storeu_si512(p.cast(), v) }
        }
        #[inline(always)]
        unsafe fn increment(v: __m512i, m: u64) -> __m512i {
            unsafe { _mm512_mask_add_epi8(v, m, v, _mm512_set1_epi8(1)) }
        }
        #[inline(always)]
        unsafe fn and(a: __m512i, b: __m512i) -> __m512i {
            unsafe { _mm512_and_si512(a, b) }
        }
        #[inline(always)]
        unsafe fn popcount(v: __m512i) -> u32 {
            unsafe { _mm512_reduce_add_epi64(_mm512_popcnt_epi64(v)) as u32 }
        }
        #[inline(always)]
        unsafe fn pdep(x: u64, mask: u64) -> u64 {
            unsafe { _pdep_u64(x, mask) }
        }
        #[inline(always)]
        unsafe fn unpack(p: *const u8, b: u32) -> __m512i {
            unsafe {
                let b = b as usize;
                let groups = _mm512_permutexvar_epi8(table(&SPREAD[b]), Self::load(p));
                let fields = _mm512_multishift_epi64_epi8(table(&SHIFTS[b]), groups);
                _mm512_and_si512(fields, _mm512_set1_epi8(((1u32 << b) - 1) as i8))
            }
        }
        #[inline(always)]
        unsafe fn expand_inc(m: u64, v: __m512i) -> __m512i {
            unsafe { _mm512_maskz_expand_epi8(m, _mm512_add_epi8(v, _mm512_set1_epi8(1))) }
        }
        #[inline(always)]
        unsafe fn gt8(v: __m512i, x: u8) -> u64 {
            // A dword broadcast from memory needs only a load port; a byte broadcast would compete
            // with `vpexpandb` for the shuffle port.
            unsafe {
                let x = _mm512_set1_epi32(*SPLAT.as_ptr().add(x as usize & 63) as i32);
                _mm512_cmpgt_epu8_mask(v, x)
            }
        }
        #[inline(always)]
        unsafe fn sum8(v: __m512i) -> usize {
            unsafe { _mm512_reduce_add_epi64(_mm512_sad_epu8(v, _mm512_setzero_si512())) as usize }
        }
        // Load, then expand register-to-register: the memory form is microcoded on some cores.
        #[inline(always)]
        unsafe fn expand8(keep: __m512i, m: u64, p: *const u8) -> __m512i {
            unsafe { _mm512_mask_expand_epi8(keep, m, Self::load(p)) }
        }
        #[inline(always)]
        unsafe fn expand16(keep: __m512i, m: u32, p: *const u8) -> __m512i {
            unsafe { _mm512_mask_expand_epi16(keep, m, Self::load(p)) }
        }
        #[inline(always)]
        unsafe fn hits8(a: __m512i, bs: *const __m512i, n: usize) -> u64 {
            unsafe {
                let mut acc = 0;
                let mut j = 0;
                while j < n {
                    let eq = |k| _mm512_cmpeq_epi8_mask(a, *bs.add(j + k));
                    acc = _kor_mask64(acc, _kor_mask64(eq(0), eq(1)));
                    j += 2;
                }
                acc
            }
        }
        #[inline(always)]
        unsafe fn hits10(
            a: __m512i,
            c: __m512i,
            bs: *const __m512i,
            ds: *const __m512i,
            n: usize,
        ) -> u64 {
            // A lane of `acc` reaches zero when both bytes of some pair agree. Unlike a pair of
            // mask compares, none of these operations is confined to a single port.
            unsafe {
                let mut acc = _mm512_set1_epi32(-1);
                for j in 0..n {
                    let low = _mm512_xor_si512(a, *bs.add(j));
                    // low | (c ^ d)
                    let both = _mm512_ternarylogic_epi64::<0b1111_0110>(low, c, *ds.add(j));
                    acc = _mm512_min_epu8(acc, both);
                }
                _mm512_testn_epi8_mask(acc, acc)
            }
        }
        #[inline(always)]
        unsafe fn eq8(a: __m512i, b: __m512i) -> u64 {
            unsafe { _mm512_cmpeq_epi8_mask(a, b) }
        }
        #[inline(always)]
        unsafe fn crumbs(p: *const u8, first: usize) -> __m512i {
            unsafe {
                let packed = Self::load(p.add(first / 4));
                let groups = _mm512_permutexvar_epi8(table(&SPREAD[2]), packed);
                let fields = _mm512_multishift_epi64_epi8(table(&CRUMB_SHIFTS[first % 4]), groups);
                _mm512_and_si512(fields, _mm512_set1_epi32(0x0303_0303))
            }
        }
        #[inline(always)]
        unsafe fn expand(keep: __m512i, m: u64, v: __m512i) -> __m512i {
            unsafe { _mm512_mask_expand_epi8(keep, m, v) }
        }
        #[inline(always)]
        unsafe fn quad(v: __m512i, w: usize) -> __m512i {
            unsafe { _mm512_permutexvar_epi8(table(&QUADS[w]), v) }
        }
        #[inline(always)]
        unsafe fn splat(x: u8) -> __m512i {
            unsafe { _mm512_set1_epi8(x as i8) }
        }
        #[inline(always)]
        unsafe fn pick(v: __m512i, at: __m512i) -> __m512i {
            unsafe { _mm512_permutexvar_epi8(at, v) }
        }
        #[inline(always)]
        unsafe fn field<const SHIFT: u32>(p: *const u16, mask: u8) -> __m512i {
            unsafe {
                let half = |i: usize| {
                    let v = Self::load(p.add(32 * i).cast());
                    _mm512_cvtepi16_epi8(_mm512_srli_epi16::<SHIFT>(v))
                };
                let v = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(half(0)), half(1));
                _mm512_and_si512(v, _mm512_set1_epi8(mask as i8))
            }
        }
        #[inline(always)]
        unsafe fn hits16(a: __m512i, bs: *const __m512i, n: usize) -> u32 {
            unsafe {
                let mut acc = 0;
                let mut j = 0;
                while j < n {
                    let eq = |k| _mm512_cmpeq_epi16_mask(a, *bs.add(j + k));
                    acc = _kor_mask32(acc, _kor_mask32(eq(0), eq(1)));
                    j += 2;
                }
                acc
            }
        }
        #[inline(always)]
        unsafe fn block(m: u64, x: u64, singles: *const u8, literals: *const u8) -> __m512i {
            unsafe {
                let idx = Self::unpack(singles, 3);
                let hot = _mm512_shuffle_epi8(table(&ONE_HOT), idx);
                let ones = _mm512_maskz_expand_epi8(m & !x, hot);
                _mm512_mask_expand_epi8(ones, x, Self::load(literals))
            }
        }
        #[inline(always)]
        unsafe fn probe(bits: *const u64, m: u64, p: *const u8) -> u64 {
            unsafe {
                let n = m.count_ones() as usize;
                let mut lanes = _mm512_maskz_compress_epi8(m, table(&IDENTITY));
                let mut vals = Self::load(p);
                let mut hits = 0u64;
                let mut i = 0;
                while i < n {
                    let lane = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(lanes));
                    let x = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(vals));
                    // Dword `lane * 8 + x / 32` is below 512 for every lane, used or not.
                    let at =
                        _mm512_or_si512(_mm512_slli_epi32::<3>(lane), _mm512_srli_epi32::<5>(x));
                    let word = _mm512_i32gather_epi32::<4>(at, bits.cast());
                    // `vprolvd` takes its count modulo 32.
                    let bit = _mm512_rolv_epi32(_mm512_set1_epi32(1), x);
                    hits |= (_mm512_test_epi32_mask(word, bit) as u64) << i;
                    lanes = _mm512_alignr_epi32::<4>(lanes, lanes);
                    vals = _mm512_alignr_epi32::<4>(vals, vals);
                    i += 16;
                }
                _bzhi_u64(hits, n as u32)
            }
        }
        #[inline(always)]
        unsafe fn find(p: *const u8, n: usize, x: u8) -> bool {
            unsafe {
                let v = _mm256_loadu_si256(p.cast());
                let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(x as i8)));
                _bzhi_u32(eq as u32, n as u32) != 0
            }
        }
        #[inline(always)]
        unsafe fn emit(out: *mut u32, base: u32, w: u64) -> usize {
            unsafe {
                let n = w.count_ones() as usize;
                let mut idx = _mm512_maskz_compress_epi8(w, table(&IDENTITY));
                let base = _mm512_set1_epi32(base as i32);
                let mut i = 0;
                loop {
                    let v = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(idx));
                    _mm512_storeu_si512(out.add(i).cast(), _mm512_add_epi32(v, base));
                    i += 16;
                    if i >= n {
                        return n;
                    }
                    idx = _mm512_alignr_epi32::<4>(idx, idx);
                }
            }
        }
    }

    /// Where each lane of a group of eight finds its byte: the rank of the lane in the mask, or
    /// `0x80`, which `vpshufb` turns into zero, if it has none.
    static RANKS: [u64; 256] = {
        let mut t = [0; 256];
        let mut m = 0;
        while m < 256 {
            let (mut i, mut r) = (0, 0);
            while i < 8 {
                let set = m >> i & 1 != 0;
                t[m] |= (if set { r } else { 0x80 }) << (8 * i);
                r += set as u64;
                i += 1;
            }
            m += 1;
        }
        t
    };
    /// Added to the ranks of the upper eight lanes when the lower eight hold `n` bytes.
    static UPPER: [[u64; 2]; 9] = {
        let mut t = [[0; 2]; 9];
        let mut n = 0;
        while n < 9 {
            t[n][1] = n as u64 * LSB;
            n += 1;
        }
        t
    };
    /// Per field width `b`: for each of 16 consecutive fields, the two bytes that contain it and
    /// the power of two that moves it to bit 8 of that pair.
    static FIELDS: [([u8; 32], [u16; 16]); 7] = {
        let mut t = [([0; 32], [0; 16]); 7];
        let mut b = 0;
        while b < 7 {
            let mut i = 0;
            while i < 16 {
                let at = i * b;
                t[b].0[2 * i] = (at / 8) as u8;
                t[b].0[2 * i + 1] = (at / 8 + 1) as u8;
                t[b].1[i] = 1 << (8 - at % 8);
                i += 1;
            }
            b += 1;
        }
        t
    };

    /// AVX2. Two things stand in for `vpexpandb`: a table of ranks for `vpshufb`, 16 lanes at a
    /// time, or, for sparse sides, no expansion at all ([`Kernel::PERMUTES`]). Expansion avoids
    /// `pdep`, which AMD's cores before Zen 3 emulate in microcode.
    #[derive(Clone, Copy)]
    pub(super) struct Avx2;

    #[inline(always)]
    unsafe fn load128(p: *const u8) -> __m128i {
        unsafe { _mm_loadu_si128(p.cast()) }
    }

    #[inline(always)]
    unsafe fn join(lo: __m128i, hi: __m128i) -> __m256i {
        unsafe { _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi) }
    }

    /// Both 256-bit halves of a 64-lane mask.
    #[inline(always)]
    unsafe fn movemask(v: [__m256i; 2]) -> u64 {
        unsafe {
            let (l, h) = (
                _mm256_movemask_epi8(v[0]) as u32,
                _mm256_movemask_epi8(v[1]) as u32,
            );
            (h as u64) << 32 | l as u64
        }
    }

    /// `vpshufb` control that expands consecutive bytes to the lanes in `m`.
    #[inline(always)]
    unsafe fn ranks16(m: usize) -> __m128i {
        unsafe {
            let (lo, hi) = (m & 0xFF, m >> 8 & 0xFF);
            let r = _mm_set_epi64x(RANKS[hi] as i64, RANKS[lo] as i64);
            _mm_add_epi8(
                r,
                load128(
                    UPPER
                        .get_unchecked(lo.count_ones() as usize)
                        .as_ptr()
                        .cast(),
                ),
            )
        }
    }

    /// For lanes `32 * h..32 * h + 32`: the `vpshufb` control, and how many bytes precede those
    /// of either 16 lanes.
    #[inline(always)]
    unsafe fn ranks32(m: u64, h: u32) -> (__m256i, [usize; 2]) {
        let part = m >> (32 * h);
        let first = if h == 0 {
            0
        } else {
            (m as u32).count_ones() as usize
        };
        let second = first + (part as u16).count_ones() as usize;
        unsafe {
            let at = join(
                ranks16(part as usize & 0xFFFF),
                ranks16(part as usize >> 16 & 0xFFFF),
            );
            (at, [first, second])
        }
    }

    /// Shuffle `v` by `at`; lanes that `at` leaves out keep `keep`.
    #[inline(always)]
    unsafe fn place(keep: __m256i, v: __m256i, at: __m256i) -> __m256i {
        unsafe {
            let absent = _mm256_cmpgt_epi8(_mm256_setzero_si256(), at);
            _mm256_or_si256(_mm256_shuffle_epi8(v, at), _mm256_and_si256(keep, absent))
        }
    }

    /// 32 packed 2-bit fields, one per byte.
    #[inline(always)]
    unsafe fn spread_crumbs(x: u64) -> __m256i {
        unsafe {
            let x = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(x as i64));
            let x = _mm256_or_si256(x, _mm256_slli_epi32::<6>(x));
            let x = _mm256_or_si256(x, _mm256_slli_epi32::<12>(x));
            _mm256_and_si256(x, _mm256_set1_epi8(3))
        }
    }

    /// Add one to the byte lanes in `m`.
    #[inline(always)]
    unsafe fn increment32(v: __m256i, m: u32) -> __m256i {
        unsafe {
            // Byte `i` takes the mask byte that holds its bit.
            let spread = _mm256_shuffle_epi8(
                _mm256_set1_epi32(m as i32),
                _mm256_set_epi64x(3 * LSB as i64, 2 * LSB as i64, LSB as i64, 0),
            );
            let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            _mm256_sub_epi8(v, _mm256_cmpeq_epi8(_mm256_and_si256(spread, bit), bit))
        }
    }

    /// 32 `b`-bit fields, starting with field `32 * h`.
    #[inline(always)]
    unsafe fn unpack32(p: *const u8, b: usize, h: usize) -> __m256i {
        unsafe {
            let (bytes, shift) = FIELDS.get_unchecked(b);
            let bytes = _mm256_loadu_si256(bytes.as_ptr().cast());
            let shift = _mm256_loadu_si256(shift.as_ptr().cast());
            let mut v = [_mm256_setzero_si256(); 2];
            for (i, v) in v.iter_mut().enumerate() {
                let fields = _mm256_broadcastsi128_si256(load128(p.add(2 * b * (2 * h + i))));
                let fields = _mm256_mullo_epi16(_mm256_shuffle_epi8(fields, bytes), shift);
                *v = _mm256_srli_epi16::<8>(fields);
            }
            let v = _mm256_permute4x64_epi64::<0b1101_1000>(_mm256_packus_epi16(v[0], v[1]));
            _mm256_and_si256(v, _mm256_set1_epi8(((1u32 << b) - 1) as i8))
        }
    }

    /// The 16-bit version of [`ranks16`] and [`place`], for the 16 lanes in `m`.
    #[inline(always)]
    unsafe fn expand16x16(keep: __m256i, m: usize, p: *const u8) -> __m256i {
        unsafe {
            let (lo, hi) = (m & 0xFF, m >> 8 & 0xFF);
            // Rank `r` becomes the bytes `2 r` and `2 r + 1`; saturation keeps `0x80`.
            let r = _mm256_cvtepu8_epi16(_mm_set_epi64x(RANKS[hi] as i64, RANKS[lo] as i64));
            let r = _mm256_or_si256(r, _mm256_slli_epi16::<8>(r));
            let at = _mm256_add_epi8(_mm256_adds_epi8(r, r), _mm256_set1_epi16(0x0100));
            let v = join(load128(p), load128(p.add(2 * lo.count_ones() as usize)));
            place(keep, v, at)
        }
    }

    #[inline(always)]
    unsafe fn expand10x32(
        keep: [__m256i; 2],
        (m, h): (u64, u32),
        p: *const u8,
        crumbs: *const u8,
        first: usize,
    ) -> [__m256i; 2] {
        unsafe {
            let (at, [a, b]) = ranks32(m, h);
            let low = join(load128(p.add(a)), load128(p.add(b)));
            // 16 crumbs each, aligned to start at bit 0.
            let (a, b) = (first + a, first + b);
            let lo = read_u64(crumbs.add(a / 4)) >> (2 * (a % 4)) & 0xFFFF_FFFF;
            let hi = read_u64(crumbs.add(b / 4)) >> (2 * (b % 4)) << 32;
            [
                place(keep[0], low, at),
                place(keep[1], spread_crumbs(lo | hi), at),
            ]
        }
    }

    // SAFETY (all methods): run only inside `run_avx2`; pointers follow the trait contract.
    impl Kernel for Avx2 {
        type V = [__m256i; 2];
        #[inline(always)]
        unsafe fn zero() -> Self::V {
            unsafe { [_mm256_setzero_si256(); 2] }
        }
        #[inline(always)]
        unsafe fn load(p: *const u8) -> Self::V {
            unsafe {
                [
                    _mm256_loadu_si256(p.cast()),
                    _mm256_loadu_si256(p.add(32).cast()),
                ]
            }
        }
        #[inline(always)]
        unsafe fn store(v: Self::V) -> B64 {
            let mut out = B64([0; 64]);
            unsafe { Self::write(v, out.0.as_mut_ptr()) };
            out
        }
        #[inline(always)]
        unsafe fn write(v: Self::V, p: *mut u8) {
            unsafe {
                _mm256_storeu_si256(p.cast(), v[0]);
                _mm256_storeu_si256(p.add(32).cast(), v[1]);
            }
        }
        #[inline(always)]
        unsafe fn increment(v: Self::V, m: u64) -> Self::V {
            unsafe {
                [
                    increment32(v[0], m as u32),
                    increment32(v[1], (m >> 32) as u32),
                ]
            }
        }
        #[inline(always)]
        unsafe fn and(a: Self::V, b: Self::V) -> Self::V {
            unsafe { [_mm256_and_si256(a[0], b[0]), _mm256_and_si256(a[1], b[1])] }
        }
        #[inline(always)]
        unsafe fn popcount(v: Self::V) -> u32 {
            unsafe {
                Self::store(v)
                    .0
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| u64::from_le_bytes(*c).count_ones())
                    .sum()
            }
        }
        #[inline(always)]
        unsafe fn pdep(x: u64, mask: u64) -> u64 {
            unsafe { _pdep_u64(x, mask) }
        }
        #[inline(always)]
        unsafe fn unpack(p: *const u8, b: u32) -> Self::V {
            unsafe { [unpack32(p, b as usize, 0), unpack32(p, b as usize, 1)] }
        }
        #[inline(always)]
        unsafe fn expand_inc(m: u64, v: Self::V) -> Self::V {
            unsafe {
                let one = _mm256_set1_epi8(1);
                let v = [_mm256_add_epi8(v[0], one), _mm256_add_epi8(v[1], one)];
                Self::expand(Self::zero(), m, v)
            }
        }
        #[inline(always)]
        unsafe fn gt8(v: Self::V, x: u8) -> u64 {
            unsafe {
                // Lanes hold counts of at most 64, so signed comparison is exact.
                let x = _mm256_set1_epi8(x as i8);
                movemask([_mm256_cmpgt_epi8(v[0], x), _mm256_cmpgt_epi8(v[1], x)])
            }
        }
        #[inline(always)]
        unsafe fn sum8(v: Self::V) -> usize {
            unsafe {
                let z = _mm256_setzero_si256();
                let s = _mm256_add_epi64(_mm256_sad_epu8(v[0], z), _mm256_sad_epu8(v[1], z));
                let s = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s));
                (_mm_cvtsi128_si64(s) + _mm_extract_epi64::<1>(s)) as usize
            }
        }
        #[inline(always)]
        unsafe fn expand8(keep: Self::V, m: u64, p: *const u8) -> Self::V {
            unsafe {
                let (at, [a, b]) = ranks32(m, 0);
                let lo = place(keep[0], join(load128(p.add(a)), load128(p.add(b))), at);
                let (at, [a, b]) = ranks32(m, 1);
                [
                    lo,
                    place(keep[1], join(load128(p.add(a)), load128(p.add(b))), at),
                ]
            }
        }
        #[inline(always)]
        unsafe fn expand10(
            keep: [Self::V; 2],
            m: u64,
            p: *const u8,
            crumbs: *const u8,
            first: usize,
        ) -> [Self::V; 2] {
            unsafe {
                let lo = expand10x32([keep[0][0], keep[1][0]], (m, 0), p, crumbs, first);
                let hi = expand10x32([keep[0][1], keep[1][1]], (m, 1), p, crumbs, first);
                [[lo[0], hi[0]], [lo[1], hi[1]]]
            }
        }
        #[inline(always)]
        unsafe fn expand16(keep: Self::V, m: u32, p: *const u8) -> Self::V {
            unsafe {
                let (lo, hi) = (m as usize & 0xFFFF, m as usize >> 16);
                let q = p.add(2 * lo.count_ones() as usize);
                [expand16x16(keep[0], lo, p), expand16x16(keep[1], hi, q)]
            }
        }
        #[inline(always)]
        unsafe fn hits8(a: Self::V, bs: *const Self::V, n: usize) -> u64 {
            unsafe {
                let mut acc = Self::zero();
                for j in 0..n {
                    let b = *bs.add(j);
                    for h in 0..2 {
                        acc[h] = _mm256_or_si256(acc[h], _mm256_cmpeq_epi8(a[h], b[h]));
                    }
                }
                movemask(acc)
            }
        }
        #[inline(always)]
        unsafe fn hits10(
            a: Self::V,
            c: Self::V,
            bs: *const Self::V,
            ds: *const Self::V,
            n: usize,
        ) -> u64 {
            unsafe {
                let mut acc = Self::zero();
                for j in 0..n {
                    let (b, d) = (*bs.add(j), *ds.add(j));
                    for h in 0..2 {
                        let eq = _mm256_and_si256(
                            _mm256_cmpeq_epi8(a[h], b[h]),
                            _mm256_cmpeq_epi8(c[h], d[h]),
                        );
                        acc[h] = _mm256_or_si256(acc[h], eq);
                    }
                }
                movemask(acc)
            }
        }
        #[inline(always)]
        unsafe fn crumbs(p: *const u8, first: usize) -> Self::V {
            unsafe {
                let p = p.add(first / 4);
                let shift = 2 * (first % 4);
                // 32 fields take 8 bytes, but may start up to 6 bits into the first.
                let lo = read_u64(p) >> shift | (*p.add(8) as u64) << 1 << (63 - shift);
                let hi = read_u64(p.add(8)) >> shift | (*p.add(16) as u64) << 1 << (63 - shift);
                [spread_crumbs(lo), spread_crumbs(hi)]
            }
        }
        #[inline(always)]
        unsafe fn expand(keep: Self::V, m: u64, v: Self::V) -> Self::V {
            // `expand8` reads up to 16 bytes past the last one it uses.
            unsafe {
                let padded = [v, Self::zero()];
                Self::expand8(keep, m, padded.as_ptr().cast())
            }
        }
        #[inline(always)]
        unsafe fn hits16(a: Self::V, bs: *const Self::V, n: usize) -> u32 {
            unsafe {
                let mut acc = Self::zero();
                for j in 0..n {
                    let b = *bs.add(j);
                    for h in 0..2 {
                        acc[h] = _mm256_or_si256(acc[h], _mm256_cmpeq_epi16(a[h], b[h]));
                    }
                }
                let packed = _mm256_packs_epi16(acc[0], acc[1]);
                _mm256_movemask_epi8(_mm256_permute4x64_epi64::<0b1101_1000>(packed)) as u32
            }
        }
        #[inline(always)]
        unsafe fn block(m: u64, x: u64, singles: *const u8, literals: *const u8) -> Self::V {
            unsafe {
                let idx = Self::unpack(singles, 3);
                let lut = _mm256_load_si256(ONE_HOT.0.as_ptr().cast());
                let hot = [
                    _mm256_shuffle_epi8(lut, idx[0]),
                    _mm256_shuffle_epi8(lut, idx[1]),
                ];
                Self::expand8(Self::expand(Self::zero(), m & !x, hot), x, literals)
            }
        }
        #[inline(always)]
        unsafe fn probe(bits: *const u64, m: u64, p: *const u8) -> u64 {
            unsafe { probe_scalar(bits, m, p) }
        }
        #[inline(always)]
        unsafe fn find(p: *const u8, n: usize, x: u8) -> bool {
            unsafe {
                let v = _mm256_loadu_si256(p.cast());
                let eq = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, _mm256_set1_epi8(x as i8)));
                _bzhi_u32(eq as u32, n as u32) != 0
            }
        }
        #[inline(always)]
        unsafe fn emit(out: *mut u32, base: u32, w: u64) -> usize {
            unsafe { emit_scalar(out, base, w) }
        }
    }
}
