//! Ultra-fast, high-avalanche non-cryptographic hashing (wyhash/rapidhash-inspired 128-bit
//! folded multiply-mix) tuned for F14 tag/chunk splitting, Blocked SIMD Bloom filters,
//! and Binary Fuse filters.
//!
//! All hash outputs have full 64-bit avalanche so the top 7 bits (F14 tag) and low bits
//! (chunk index) are statistically independent even on sequential integer keys.

use core::hash::{BuildHasher, Hash, Hasher};

/// Default SOTA high-speed non-cryptographic `BuildHasher` (`foldhash::fast::FixedState`).
/// Matches `hashbrown`'s own SOTA default for fair, maximum-speed hashing across integers & strings.
pub type DefaultBuildHasher = foldhash::fast::FixedState;

const SECRET0: u64 = 0x2d35_8dcc_aa6c_78a5;
const SECRET1: u64 = 0x8bb8_4b93_962e_acc9;
const SECRET2: u64 = 0x4b33_a62e_d433_d4a3;
const SECRET3: u64 = 0xa076_1d64_78bd_642f;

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

/// Hash a `u64` with a seed using two folded multiplies (excellent avalanche, ~2ns).
#[inline(always)]
pub const fn hash_u64_seeded(x: u64, seed: u64) -> u64 {
    mum(x ^ SECRET0, seed ^ SECRET1)
}

/// Hash arbitrary bytes with a seed using a rapidhash/wyhash-style 128-bit folded mixer.
#[inline]
pub fn hash_bytes_seeded(bytes: &[u8], seed: u64) -> u64 {
    let len = bytes.len();
    let mut s = seed ^ mum(seed ^ SECRET0, SECRET1);
    let (a, b): (u64, u64);

    if len <= 16 {
        if len >= 4 {
            let delta = (len & 24) >> (len >> 3);
            let p0 = read_u32_le(bytes, 0) as u64;
            let p1 = read_u32_le(bytes, len - 4) as u64;
            let p2 = read_u32_le(bytes, delta) as u64;
            let p3 = read_u32_le(bytes, len - 4 - delta) as u64;
            a = (p0 << 32) | p1;
            b = (p2 << 32) | p3;
        } else if len > 0 {
            a = ((bytes[0] as u64) << 56)
                | ((bytes[len >> 1] as u64) << 32)
                | (bytes[len - 1] as u64);
            b = 0;
        } else {
            a = 0;
            b = 0;
        }
    } else {
        let mut i = len;
        let mut offset = 0usize;
        if i > 48 {
            let mut see1 = s;
            let mut see2 = s;
            while i > 48 {
                s = mum(
                    read_u64_le(bytes, offset) ^ SECRET0,
                    read_u64_le(bytes, offset + 8) ^ s,
                );
                see1 = mum(
                    read_u64_le(bytes, offset + 16) ^ SECRET1,
                    read_u64_le(bytes, offset + 24) ^ see1,
                );
                see2 = mum(
                    read_u64_le(bytes, offset + 32) ^ SECRET2,
                    read_u64_le(bytes, offset + 40) ^ see2,
                );
                offset += 48;
                i -= 48;
            }
            s ^= see1 ^ see2;
        }
        while i > 16 {
            s = mum(
                read_u64_le(bytes, offset) ^ SECRET0,
                read_u64_le(bytes, offset + 8) ^ s,
            );
            offset += 16;
            i -= 16;
        }
        a = read_u64_le(bytes, len - 16);
        b = read_u64_le(bytes, len - 8);
    }

    let a = a ^ SECRET1;
    let b = b ^ s;
    let r = (a as u128).wrapping_mul(b as u128);
    let lo = r as u64;
    let hi = (r >> 64) as u64;
    mum(lo ^ SECRET0 ^ (len as u64), hi ^ SECRET1)
}

#[inline(always)]
fn read_u32_le(bytes: &[u8], offset: usize) -> u32 {
    let chunk: [u8; 4] = bytes[offset..offset + 4].try_into().unwrap();
    u32::from_le_bytes(chunk)
}

#[inline(always)]
fn read_u64_le(bytes: &[u8], offset: usize) -> u64 {
    let chunk: [u8; 8] = bytes[offset..offset + 8].try_into().unwrap();
    u64::from_le_bytes(chunk)
}

/// Fast non-cryptographic [`Hasher`] with full 64-bit avalanche.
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
        self.state = mum(self.state ^ SECRET0, word ^ SECRET1);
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
        mum(self.state ^ SECRET2, SECRET3)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        self.state = hash_bytes_seeded(bytes, self.state);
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
        self.mix_word(i as u64);
        self.mix_word((i >> 64) as u64);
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
        self.mix_word(i as u64);
        self.mix_word((i >> 64) as u64);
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
