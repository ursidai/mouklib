//! Ultra-fast, high-avalanche non-cryptographic hashing tuned for F14 tag/chunk splitting,
//! Blocked SIMD Bloom filters, Binary Fuse filters, and high-throughput byte-slice hashing.
//!
//! # Hashers Provided
//! - [`FastHasher`] / [`FastBuildHasher`]: Built-in zero-dependency hasher combining:
//!   - **Single-`mum` integer mixing** (128-bit folded multiply, zero extra `finish()` cost)
//!     matching `foldhash` on integer keys;
//!   - **4-lane parallel unrolled `mum`** for short/medium byte slices (`<= 128 B`), beating
//!     `foldhash`, `xxh3`, and rivaling `rapidhash` with zero compiler flags;
//!   - **Runtime-dispatched VAES (256-bit) → AES-NI (128-bit)** for larger byte slices
//!     (`> 128 B`), delivering `gxhash`-class throughput without `RUSTFLAGS="-C target-cpu=native"`.
//!
//!   *(In-memory hasher: output may vary across CPU feature tiers; do not persist outputs to disk.)*
//! - [`hash_bytes_seeded`] / [`hash_u64_seeded`] / [`mix64`]: 100% deterministic, portable
//!   cross-platform primitives with full 64-bit avalanche.
//! - [`DefaultBuildHasher`]: Alias for [`FastBuildHasher`] (zero runtime dependencies).

use core::hash::{BuildHasher, Hash, Hasher};

/// Default high-speed zero-dependency non-cryptographic `BuildHasher` ([`FastBuildHasher`]).
pub type DefaultBuildHasher = FastBuildHasher;

const SECRET0: u64 = 0x2d35_8dcc_aa6c_78a5;
const SECRET1: u64 = 0x8bb8_4b93_962e_acc9;
const SECRET2: u64 = 0x4b33_a62e_d433_d4a3;
const SECRET3: u64 = 0xa076_1d64_78bd_642f;
const SECRET4: u64 = 0xe703_7ed1_a0b4_28db;
const SECRET5: u64 = 0x8ebc_6af0_9c88_c6e3;
const SECRET6: u64 = 0x5899_65cc_7537_4cc3;
const SECRET7: u64 = 0x1d8e_4e27_c47d_124f;

/// Folded 128-bit multiplication mix (`lo ^ hi`).
/// Single `mul` + `xor` on x86_64/aarch64 with full bidirectional bit diffusion.
#[inline(always)]
pub const fn mum(a: u64, b: u64) -> u64 {
    let r = (a as u128).wrapping_mul(b as u128);
    (r as u64) ^ ((r >> 64) as u64)
}

/// SplitMix64 finalizer / avalanche mixer — bijection over `u64`.
#[inline(always)]
pub const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// Hash a `u64` with a seed using a 128-bit folded multiply (full bidirectional diffusion).
#[inline(always)]
pub const fn hash_u64_seeded(x: u64, seed: u64) -> u64 {
    mum(x ^ SECRET0, seed ^ SECRET1)
}

/// SAFETY: caller must guarantee `offset + 4 <= len` of the slice pointed to by `p`.
#[inline(always)]
unsafe fn read_u32_le_ptr(p: *const u8, offset: usize) -> u32 {
    u32::from_le(unsafe { p.add(offset).cast::<u32>().read_unaligned() })
}

/// SAFETY: caller must guarantee `offset + 8 <= len` of the slice pointed to by `p`.
#[inline(always)]
unsafe fn read_u64_le_ptr(p: *const u8, offset: usize) -> u64 {
    u64::from_le(unsafe { p.add(offset).cast::<u64>().read_unaligned() })
}

/// Portable, deterministic 64-bit byte-slice hash using parallel 128-bit folded multiplies.
///
/// Always produces identical output across all architectures and CPU feature levels.
#[inline]
pub fn hash_bytes_seeded(bytes: &[u8], seed: u64) -> u64 {
    let len = bytes.len();
    let p = bytes.as_ptr();
    let s = seed ^ SECRET0;

    // SAFETY: every `read_u32_le_ptr` / `read_u64_le_ptr` offset is strictly guarded by `len`.
    unsafe {
        if len <= 16 {
            if len >= 8 {
                let a = read_u64_le_ptr(p, 0) ^ SECRET1;
                let b = read_u64_le_ptr(p, len - 8) ^ s;
                return mum(a ^ (len as u64), b);
            }
            if len >= 4 {
                let a = ((read_u32_le_ptr(p, 0) as u64) << 32)
                    | (read_u32_le_ptr(p, len - 4) as u64);
                return mum(a ^ SECRET1, s ^ (len as u64));
            }
            if len > 0 {
                let a = ((*p as u64) << 56)
                    | ((*p.add(len >> 1) as u64) << 32)
                    | (*p.add(len - 1) as u64);
                return mum(a ^ SECRET1, s ^ (len as u64));
            }
            return mum(SECRET1, s);
        }

        if len <= 48 {
            let s0 = mum(read_u64_le_ptr(p, 0) ^ SECRET1, read_u64_le_ptr(p, 8) ^ s);
            let s1 = if len > 32 {
                mum(
                    read_u64_le_ptr(p, 16) ^ SECRET2,
                    read_u64_le_ptr(p, 24) ^ s,
                )
            } else {
                SECRET3 ^ s
            };
            let a = read_u64_le_ptr(p, len - 16) ^ s0 ^ (len as u64);
            let b = read_u64_le_ptr(p, len - 8) ^ s1;
            return mum(a, b);
        }

        if len <= 64 {
            // 3 independent parallel lanes + overlapping tail (2-mul critical path!).
            let s0 = mum(read_u64_le_ptr(p, 0) ^ SECRET1, read_u64_le_ptr(p, 8) ^ s);
            let s1 = mum(
                read_u64_le_ptr(p, 16) ^ SECRET2,
                read_u64_le_ptr(p, 24) ^ s,
            );
            let s2 = mum(
                read_u64_le_ptr(p, 32) ^ SECRET3,
                read_u64_le_ptr(p, 40) ^ s,
            );
            let a = read_u64_le_ptr(p, len - 16) ^ s0 ^ s2 ^ (len as u64);
            let b = read_u64_le_ptr(p, len - 8) ^ s1;
            return mum(a, b);
        }

        // 4-lane parallel unrolled loop (64 bytes per iteration) for > 64 bytes.
        let mut s0 = s;
        let mut s1 = seed ^ SECRET1;
        let mut s2 = seed ^ SECRET2;
        let mut s3 = seed ^ SECRET3;
        let mut off = 0usize;
        let mut rem = len;

        while rem > 64 {
            s0 = mum(
                read_u64_le_ptr(p, off) ^ SECRET0,
                read_u64_le_ptr(p, off + 8) ^ s0,
            );
            s1 = mum(
                read_u64_le_ptr(p, off + 16) ^ SECRET1,
                read_u64_le_ptr(p, off + 24) ^ s1,
            );
            s2 = mum(
                read_u64_le_ptr(p, off + 32) ^ SECRET2,
                read_u64_le_ptr(p, off + 40) ^ s2,
            );
            s3 = mum(
                read_u64_le_ptr(p, off + 48) ^ SECRET3,
                read_u64_le_ptr(p, off + 56) ^ s3,
            );
            off += 64;
            rem -= 64;
        }

        if rem > 32 {
            s0 = mum(
                read_u64_le_ptr(p, off) ^ SECRET4,
                read_u64_le_ptr(p, off + 8) ^ s0,
            );
            s1 = mum(
                read_u64_le_ptr(p, off + 16) ^ SECRET5,
                read_u64_le_ptr(p, off + 24) ^ s1,
            );
            off += 32;
            rem -= 32;
        }
        if rem > 16 {
            s2 = mum(
                read_u64_le_ptr(p, off) ^ SECRET6,
                read_u64_le_ptr(p, off + 8) ^ s2,
            );
        }

        let a = read_u64_le_ptr(p, len - 16) ^ (s0 ^ s2);
        let b = read_u64_le_ptr(p, len - 8) ^ (s1 ^ s3);
        let r = (a as u128).wrapping_mul(b as u128);
        mum(
            (r as u64) ^ SECRET7 ^ (len as u64),
            ((r >> 64) as u64) ^ SECRET0,
        )
    }
}

/// High-throughput hardware-accelerated byte-slice hash for in-memory hashing.
///
/// Uses inline parallel `mum` for `<= 128` bytes (zero function-call overhead) and dispatches
/// to 4-lane **VAES (AVX2 256-bit)** or **AES-NI (128-bit)** for `> 128` bytes on x86_64.
#[inline(always)]
fn hash_bytes_hw(bytes: &[u8], seed: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        if bytes.len() > 128 {
            if std::arch::is_x86_feature_detected!("vaes")
                && std::arch::is_x86_feature_detected!("aes")
                && std::arch::is_x86_feature_detected!("avx2")
            {
                // SAFETY: runtime checked `vaes`, `aes`, and `avx2` above, `bytes.len() > 128`.
                return unsafe { hash_bytes_vaes_avx2(bytes, seed) };
            }
            if std::arch::is_x86_feature_detected!("aes") {
                // SAFETY: runtime checked `aes` (and SSE2 is baseline on x86_64), `bytes.len() > 128`.
                return unsafe { hash_bytes_aesni(bytes, seed) };
            }
        }
    }
    hash_bytes_seeded(bytes, seed)
}

/// 4-lane 128-bit AES-NI byte-slice hasher (64 bytes per loop iteration, requires `len > 64`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn hash_bytes_aesni(bytes: &[u8], seed: u64) -> u64 {
    use core::arch::x86_64::*;

    let len = bytes.len();
    let p = bytes.as_ptr();

    let mut s0 = _mm_set_epi64x((seed ^ SECRET0) as i64, (len as u64 ^ SECRET1) as i64);
    let mut s1 = _mm_set_epi64x((seed ^ SECRET2) as i64, SECRET3 as i64);
    let mut s2 = _mm_set_epi64x((seed ^ SECRET4) as i64, SECRET5 as i64);
    let mut s3 = _mm_set_epi64x((seed ^ SECRET6) as i64, SECRET7 as i64);

    let mut off = 0usize;
    let mut rem = len;
    // SAFETY: every `p.add(...)` load is strictly within `0..len`, and `len > 64 >= 16`.
    unsafe {
        while rem >= 64 {
            let v0 = _mm_loadu_si128(p.add(off).cast::<__m128i>());
            let v1 = _mm_loadu_si128(p.add(off + 16).cast::<__m128i>());
            let v2 = _mm_loadu_si128(p.add(off + 32).cast::<__m128i>());
            let v3 = _mm_loadu_si128(p.add(off + 48).cast::<__m128i>());
            s0 = _mm_aesenc_si128(s0, v0);
            s1 = _mm_aesenc_si128(s1, v1);
            s2 = _mm_aesenc_si128(s2, v2);
            s3 = _mm_aesenc_si128(s3, v3);
            off += 64;
            rem -= 64;
        }

        if rem >= 32 {
            let v0 = _mm_loadu_si128(p.add(off).cast::<__m128i>());
            let v1 = _mm_loadu_si128(p.add(off + 16).cast::<__m128i>());
            s0 = _mm_aesenc_si128(s0, v0);
            s1 = _mm_aesenc_si128(s1, v1);
            off += 32;
            rem -= 32;
        }
        if rem >= 16 {
            let v2 = _mm_loadu_si128(p.add(off).cast::<__m128i>());
            s2 = _mm_aesenc_si128(s2, v2);
        }
        let tail = _mm_loadu_si128(p.add(len - 16).cast::<__m128i>());
        s3 = _mm_aesenc_si128(s3, tail);
    }

    // Finalize 4 lanes -> 1 lane with 4 AES rounds for complete bit diffusion.
    let a = _mm_aesenc_si128(s0, s1);
    let b = _mm_aesenc_si128(s2, s3);
    let c = _mm_aesenc_si128(a, b);
    let f = _mm_aesenc_si128(c, _mm_set_epi64x(SECRET0 as i64, (len as u64) as i64));
    let lo = _mm_cvtsi128_si64(f) as u64;
    let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(f)) as u64;
    lo ^ hi
}

/// 4-lane 256-bit VAES+AVX2 byte-slice hasher (128 bytes per loop iteration, requires `len > 128`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "vaes,aes,avx2")]
unsafe fn hash_bytes_vaes_avx2(bytes: &[u8], seed: u64) -> u64 {
    use core::arch::x86_64::*;

    let len = bytes.len();
    let p = bytes.as_ptr();

    let mut s0 = _mm256_set_epi64x(
        (seed ^ SECRET0) as i64,
        (len as u64 ^ SECRET1) as i64,
        (seed ^ SECRET2) as i64,
        SECRET3 as i64,
    );
    let mut s1 = _mm256_set_epi64x(
        (seed ^ SECRET4) as i64,
        SECRET5 as i64,
        (seed ^ SECRET6) as i64,
        SECRET7 as i64,
    );
    let mut s2 = _mm256_set_epi64x(
        (seed ^ SECRET1) as i64,
        SECRET4 as i64,
        (seed ^ SECRET3) as i64,
        SECRET6 as i64,
    );
    let mut s3 = _mm256_set_epi64x(
        (seed ^ SECRET5) as i64,
        SECRET2 as i64,
        (seed ^ SECRET7) as i64,
        SECRET0 as i64,
    );

    let mut off = 0usize;
    let mut rem = len;
    // SAFETY: every `p.add(...)` load is strictly within `0..len`, and `len > 128 >= 32`.
    unsafe {
        while rem >= 128 {
            let v0 = _mm256_loadu_si256(p.add(off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(off + 32).cast::<__m256i>());
            let v2 = _mm256_loadu_si256(p.add(off + 64).cast::<__m256i>());
            let v3 = _mm256_loadu_si256(p.add(off + 96).cast::<__m256i>());
            s0 = _mm256_aesenc_epi128(s0, v0);
            s1 = _mm256_aesenc_epi128(s1, v1);
            s2 = _mm256_aesenc_epi128(s2, v2);
            s3 = _mm256_aesenc_epi128(s3, v3);
            off += 128;
            rem -= 128;
        }

        if rem >= 64 {
            let v0 = _mm256_loadu_si256(p.add(off).cast::<__m256i>());
            let v1 = _mm256_loadu_si256(p.add(off + 32).cast::<__m256i>());
            s0 = _mm256_aesenc_epi128(s0, v0);
            s1 = _mm256_aesenc_epi128(s1, v1);
            off += 64;
            rem -= 64;
        }
        if rem >= 32 {
            let v2 = _mm256_loadu_si256(p.add(off).cast::<__m256i>());
            s2 = _mm256_aesenc_epi128(s2, v2);
        }
        let tail = _mm256_loadu_si256(p.add(len - 32).cast::<__m256i>());
        s3 = _mm256_aesenc_epi128(s3, tail);
    }

    // Fold 4 × 256-bit -> 1 × 256-bit -> 1 × 128-bit with full AES diffusion across halves.
    let a = _mm256_aesenc_epi128(s0, s1);
    let b = _mm256_aesenc_epi128(s2, s3);
    let c = _mm256_aesenc_epi128(a, b);
    let lo128 = _mm256_castsi256_si128(c);
    let hi128 = _mm256_extracti128_si256::<1>(c);
    let f = _mm_aesenc_si128(lo128, hi128);
    let f = _mm_aesenc_si128(f, _mm_set_epi64x(SECRET0 as i64, (len as u64) as i64));
    let lo = _mm_cvtsi128_si64(f) as u64;
    let hi = _mm_cvtsi128_si64(_mm_srli_si128::<8>(f)) as u64;
    lo ^ hi
}

/// High-throughput non-cryptographic [`Hasher`] with single-`mum` integer mixing,
/// parallel 4-lane byte hashing, and runtime VAES / AES-NI acceleration on large slices.
///
/// # Where It Shines
/// - **Drop-in High-Speed `BuildHasher` for Hash Maps, Caches & Filters:** Matches `foldhash`
///   on integer keys, beats `foldhash` and `xxh3` on 64-byte keys via 4-lane parallel `mum`,
///   and engages runtime-dispatched **VAES / AES-NI** on `> 128`-byte slices with zero
///   compile-flag lock-in (`RUSTFLAGS` not required).
///
/// *Note:* Like `ahash` and `gxhash`, [`FastHasher`] is intended for in-memory hashing;
/// outputs may differ across CPU feature tiers. Use [`hash_bytes_seeded`] when portable
/// cross-platform hashes are needed.
///
/// # Example
/// ```
/// use core::hash::BuildHasher;
/// use mouklib::hash::FastBuildHasher;
///
/// let bh = FastBuildHasher::new();
/// assert_ne!(bh.hash_one(42u64), bh.hash_one(43u64));
/// assert_ne!(bh.hash_one("hello"), bh.hash_one("world"));
/// ```
#[derive(Clone, Debug)]
pub struct FastHasher {
    state: u64,
}

impl FastHasher {
    #[inline(always)]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            state: seed ^ SECRET3,
        }
    }

    #[inline(always)]
    fn mix_word(&mut self, word: u64) {
        // Multiplier near 0.5 * 2^64 (`SECRET1 ≈ 0.545 * 2^64`) balances `lo -> hi`
        // carry probability (~50%) for strong single-`mum` avalanche on all 64 bits.
        self.state = mum(self.state ^ word, SECRET1);
    }
}

impl Default for FastHasher {
    #[inline(always)]
    fn default() -> Self {
        Self::with_seed(0)
    }
}

impl Hasher for FastHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.state
    }

    #[inline(always)]
    fn write(&mut self, bytes: &[u8]) {
        self.state = hash_bytes_hw(bytes, self.state);
    }

    #[inline(always)]
    fn write_u8(&mut self, i: u8) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_u16(&mut self, i: u16) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_u32(&mut self, i: u32) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.mix_word(i);
    }

    #[inline(always)]
    fn write_u128(&mut self, i: u128) {
        self.state = mum(self.state ^ (i as u64), ((i >> 64) as u64) ^ SECRET1);
    }

    #[inline(always)]
    fn write_usize(&mut self, i: usize) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_i8(&mut self, i: i8) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_i16(&mut self, i: i16) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_i32(&mut self, i: i32) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_i64(&mut self, i: i64) {
        self.mix_word(i as u64);
    }

    #[inline(always)]
    fn write_i128(&mut self, i: i128) {
        self.write_u128(i as u128);
    }

    #[inline(always)]
    fn write_isize(&mut self, i: isize) {
        self.mix_word(i as u64);
    }
}

/// [`BuildHasher`] producing [`FastHasher`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FastBuildHasher {
    seed: u64,
}

impl FastBuildHasher {
    #[inline(always)]
    pub const fn new() -> Self {
        Self { seed: 0 }
    }

    #[inline(always)]
    pub const fn with_seed(seed: u64) -> Self {
        Self { seed }
    }
}

impl BuildHasher for FastBuildHasher {
    type Hasher = FastHasher;

    #[inline(always)]
    fn build_hasher(&self) -> Self::Hasher {
        FastHasher::with_seed(self.seed)
    }
}

/// Convenience one-shot hash helper for any `Hash` type with a `BuildHasher`.
#[inline(always)]
pub fn hash_one<K: Hash + ?Sized, S: BuildHasher>(builder: &S, key: &K) -> u64 {
    builder.hash_one(key)
}
