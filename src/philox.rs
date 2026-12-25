//! **Counter-based Philox4x64-10 ([`Philox4x64`])**, one block at a time or many side by side.
//!
//! A counter-based generator is a keyed bijection: the random words belonging to counter `c`
//! under key `k` are a pure function of `(k, c)`. There is no state to carry, no order to
//! preserve and nothing to seed per thread, so a simulation can name a draw by *what it is for*
//! (an entity, a cell, a tick, a purpose) and get the same bits whoever asks and whenever.
//!
//! The rounds, multipliers and Weyl key schedule are those of **Random123**'s `philox4x64`
//! (Salmon, Moraes, Dror & Shaw, *Parallel Random Numbers: As Easy as 1, 2, 3*, SC '11) at its
//! default of ten rounds. It is checked against Random123's published known-answer vectors, and
//! every batched path returns exactly the bits of the scalar one.
//!
//! # Why a Batch API?
//! One block is ten *dependent* rounds of two 64×64→128-bit multiplications. The rounds of
//! different counters are independent of each other, so a batch turns waiting into work:
//! - **AVX-512F (8 blocks/ZMM group):** each 128-bit product is built from four `vpmuludq`, and
//!   both three-way XORs of a round are single `vpternlogq`s.
//! - **Everywhere else:** two blocks are interleaved, whose eight words, multipliers and keys
//!   fit the general-purpose registers. There is deliberately no AVX2 path: four lanes of
//!   schoolbook multiplication were slower than the scalar 64-bit multiplier (4.9 against
//!   4.4 ns a block on Zen 5).
//!
//! # Where It Shines
//! - **Many independent draws at once:** one draw per cell, entity or particle of a step.
//! - **Reproducible parallelism:** results do not depend on batch size, order, thread count or
//!   the CPU's vector width.
//!
//! Not a cryptographic generator. For a *sequential* stream a stateful generator is cheaper.
//!
//! # Example
//! ```
//! use mouklib::philox::Philox4x64;
//!
//! let rng = Philox4x64::new([0xdead_beef, 7]);
//! let counters: Vec<[u64; 4]> = (0..100).map(|cell| [cell, 0, 0, 1]).collect();
//!
//! let mut blocks = vec![[0u64; 4]; counters.len()];
//! rng.blocks_into(&counters, &mut blocks);
//! assert_eq!(blocks[42], rng.block(counters[42]));
//!
//! // One word per counter is enough? It is also cheaper.
//! let mut words = vec![0u64; counters.len()];
//! rng.first_words_into(&counters, &mut words);
//! assert_eq!(words[42], blocks[42][0]);
//! ```

/// The two round multipliers (`PHILOX_M4x64_{0,1}` in Random123).
const M: [u64; 2] = [0xd2e7_470e_e14c_6c93, 0xca5a_8263_9512_1157];
/// The two Weyl increments of the key schedule (`PHILOX_W64_{0,1}` in Random123).
const W: [u64; 2] = [0x9e37_79b9_7f4a_7c15, 0xbb67_ae85_84ca_a73b];
const ROUNDS: usize = 10;

/// Blocks computed side by side without SIMD.
const PORTABLE_LANES: usize = 2;

/// High and low half of a 64×64→128-bit product.
#[inline(always)]
const fn mul_wide(a: u64, b: u64) -> (u64, u64) {
    let p = a as u128 * b as u128;
    ((p >> 64) as u64, p as u64)
}

#[inline(always)]
const fn round(c: [u64; 4], k: [u64; 2]) -> [u64; 4] {
    let (h0, l0) = mul_wide(c[0], M[0]);
    let (h1, l1) = mul_wide(c[2], M[1]);
    [h1 ^ c[1] ^ k[0], l1, h0 ^ c[3] ^ k[1], l0]
}

#[inline(always)]
const fn bump(k: [u64; 2]) -> [u64; 2] {
    [k[0].wrapping_add(W[0]), k[1].wrapping_add(W[1])]
}

/// Philox4x64-10 under one key: a pure function from 256-bit counters to 256 random bits.
///
/// See the [module docs](self) for where it shines and an example.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Philox4x64 {
    key: [u64; 2],
}

impl Philox4x64 {
    /// A generator for `key`. Every key gives an independent function; nothing is precomputed.
    #[inline]
    #[must_use]
    pub const fn new(key: [u64; 2]) -> Self {
        Self { key }
    }

    /// The key this generator was made with.
    #[inline]
    #[must_use]
    pub const fn key(&self) -> [u64; 2] {
        self.key
    }

    /// The four random words of `counter`: Random123's `philox4x64(counter, key)`.
    #[inline]
    #[must_use]
    pub const fn block(&self, counter: [u64; 4]) -> [u64; 4] {
        let mut k = self.key;
        let mut c = round(counter, k);
        let mut r = 1;
        while r < ROUNDS {
            k = bump(k);
            c = round(c, k);
            r += 1;
        }
        c
    }

    /// `out[i] = self.block(counters[i])` for every `i`, several blocks at a time.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn blocks_into(&self, counters: &[[u64; 4]], out: &mut [[u64; 4]]) {
        assert_eq!(counters.len(), out.len(), "one output block per counter");
        let done = self.simd_blocks(counters, out);
        self.portable(&counters[done..], &mut out[done..], |block| block);
    }

    /// `out[i] = self.block(counters[i])[0]` for every `i`, several blocks at a time.
    ///
    /// Cheaper than [`Philox4x64::blocks_into`] when 64 bits per counter are enough.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn first_words_into(&self, counters: &[[u64; 4]], out: &mut [u64]) {
        assert_eq!(counters.len(), out.len(), "one output word per counter");
        let done = self.simd_first_words(counters, out);
        self.portable(&counters[done..], &mut out[done..], |block| block[0]);
    }

    /// Interleaves [`PORTABLE_LANES`] blocks. `pick` is inlined, so words it drops cost nothing.
    #[inline(always)]
    fn portable<T>(&self, counters: &[[u64; 4]], out: &mut [T], pick: impl Fn([u64; 4]) -> T) {
        let (groups, rest) = counters.as_chunks::<PORTABLE_LANES>();
        let (out_groups, out_rest) = out.as_chunks_mut::<PORTABLE_LANES>();
        for (group, out) in groups.iter().zip(out_groups) {
            let mut k = self.key;
            let mut c = group.map(|c| round(c, k));
            for _ in 1..ROUNDS {
                k = bump(k);
                c = c.map(|c| round(c, k));
            }
            *out = c.map(&pick);
        }
        for (counter, out) in rest.iter().zip(out_rest) {
            *out = pick(self.block(*counter));
        }
    }

    /// Computes a prefix of `counters` with SIMD and returns its length.
    #[inline(always)]
    fn simd_blocks(&self, counters: &[[u64; 4]], out: &mut [[u64; 4]]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if counters.len() >= avx512::LANES && std::arch::is_x86_feature_detected!("avx512f") {
            let (groups, _) = counters.as_chunks();
            // SAFETY: AVX-512F was detected on this CPU.
            unsafe { avx512::blocks(self.key, groups, out.as_chunks_mut().0) };
            return groups.len() * avx512::LANES;
        }
        let _ = (counters, out);
        0
    }

    /// Computes a prefix of `counters` with SIMD and returns its length.
    #[inline(always)]
    fn simd_first_words(&self, counters: &[[u64; 4]], out: &mut [u64]) -> usize {
        #[cfg(target_arch = "x86_64")]
        if counters.len() >= avx512::LANES && std::arch::is_x86_feature_detected!("avx512f") {
            let (groups, _) = counters.as_chunks();
            // SAFETY: AVX-512F was detected on this CPU.
            unsafe { avx512::first_words(self.key, groups, out.as_chunks_mut().0) };
            return groups.len() * avx512::LANES;
        }
        let _ = (counters, out);
        0
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::{M, ROUNDS, W};
    use core::arch::x86_64::*;

    /// Blocks per group.
    pub(super) const LANES: usize = 8;

    /// XOR of three operands.
    const XOR3: i32 = 0x96;

    /// Eight counters as one vector per word.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn load(group: &[[u64; 4]; LANES]) -> [__m512i; 4] {
        let words = group.as_flattened();
        // SAFETY: `words` is 32 initialized `u64`, so offsets 0, 8, 16 and 24 each start 64
        // readable bytes, and `loadu` needs no alignment.
        let [a, b, c, d] =
            [0, 8, 16, 24].map(|at| unsafe { _mm512_loadu_si512(words.as_ptr().add(at).cast()) });
        // Each input holds two counters. First words 0|1 and 2|3 of four counters, then of eight.
        let even = _mm512_setr_epi64(0, 4, 8, 12, 1, 5, 9, 13);
        let odd = _mm512_setr_epi64(2, 6, 10, 14, 3, 7, 11, 15);
        let ab01 = _mm512_permutex2var_epi64(a, even, b);
        let ab23 = _mm512_permutex2var_epi64(a, odd, b);
        let cd01 = _mm512_permutex2var_epi64(c, even, d);
        let cd23 = _mm512_permutex2var_epi64(c, odd, d);
        [
            _mm512_shuffle_i64x2::<0b01_00_01_00>(ab01, cd01),
            _mm512_shuffle_i64x2::<0b11_10_11_10>(ab01, cd01),
            _mm512_shuffle_i64x2::<0b01_00_01_00>(ab23, cd23),
            _mm512_shuffle_i64x2::<0b11_10_11_10>(ab23, cd23),
        ]
    }

    /// The inverse of [`load`].
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn store(c: [__m512i; 4], group: &mut [[u64; 4]; LANES]) {
        let lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
        let hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
        let ab01 = _mm512_permutex2var_epi64(c[0], lo, c[1]);
        let cd01 = _mm512_permutex2var_epi64(c[0], hi, c[1]);
        let ab23 = _mm512_permutex2var_epi64(c[2], lo, c[3]);
        let cd23 = _mm512_permutex2var_epi64(c[2], hi, c[3]);
        let first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let second = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        let out = [
            _mm512_permutex2var_epi64(ab01, first, ab23),
            _mm512_permutex2var_epi64(ab01, second, ab23),
            _mm512_permutex2var_epi64(cd01, first, cd23),
            _mm512_permutex2var_epi64(cd01, second, cd23),
        ];
        let words = group.as_flattened_mut();
        for (at, v) in out.into_iter().enumerate() {
            // SAFETY: `words` is 32 `u64`, so offsets 0, 8, 16 and 24 each start 64 writable
            // bytes, and `storeu` needs no alignment.
            unsafe { _mm512_storeu_si512(words.as_mut_ptr().add(8 * at).cast(), v) };
        }
    }

    /// High half of each 64×64-bit product, and its low half if `LOW` (else unspecified).
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn mul_wide<const LOW: bool>(x: __m512i, m: u64) -> (__m512i, __m512i) {
        let low32 = _mm512_set1_epi64(0xffff_ffff);
        let (ml, mh) = (
            _mm512_set1_epi64((m & 0xffff_ffff) as i64),
            _mm512_set1_epi64((m >> 32) as i64),
        );
        // `vpmuludq` reads the low 32 bits of each lane.
        let xh = _mm512_srli_epi64::<32>(x);
        let ll = _mm512_mul_epu32(x, ml);
        let hl = _mm512_mul_epu32(xh, ml);
        let lh = _mm512_mul_epu32(x, mh);
        let hh = _mm512_mul_epu32(xh, mh);
        // Neither sum can carry out: (2^32 - 1)^2 + 2^32 - 1 < 2^64.
        let mid = _mm512_add_epi64(hl, _mm512_srli_epi64::<32>(ll));
        let mid2 = _mm512_add_epi64(lh, _mm512_and_si512(mid, low32));
        let high = _mm512_add_epi64(
            _mm512_add_epi64(hh, _mm512_srli_epi64::<32>(mid)),
            _mm512_srli_epi64::<32>(mid2),
        );
        let low = if LOW {
            // The low half's upper 32 bits are those of `mid2`'s lower.
            _mm512_mask_shuffle_epi32::<0b10_10_00_00>(ll, 0xaaaa, mid2)
        } else {
            ll
        };
        (high, low)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn round(c: [__m512i; 4], k: [__m512i; 2]) -> [__m512i; 4] {
        let (h0, l0) = mul_wide::<true>(c[0], M[0]);
        let (h1, l1) = mul_wide::<true>(c[2], M[1]);
        [
            _mm512_ternarylogic_epi64::<XOR3>(h1, c[1], k[0]),
            l1,
            _mm512_ternarylogic_epi64::<XOR3>(h0, c[3], k[1]),
            l0,
        ]
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn keys(key: [u64; 2]) -> [[__m512i; 2]; ROUNDS] {
        core::array::from_fn(|r| {
            [0, 1]
                .map(|i| _mm512_set1_epi64(key[i].wrapping_add(W[i].wrapping_mul(r as u64)) as i64))
        })
    }

    /// Computes all of `counters`, handing the final state of each group to `finish`.
    ///
    /// One group alone mostly waits for its own multiplications, so three advance together (on
    /// Zen 5: 2.1 ns a block against 3.8 for one group at a time, 2.5 for two and 2.3 for four),
    /// and what is left of the batch in twos and ones.
    #[inline]
    #[target_feature(enable = "avx512f")]
    fn run<T>(
        keys: &[[__m512i; 2]],
        counters: &[[[u64; 4]; LANES]],
        out: &mut [T],
        finish: impl Fn([__m512i; 4], &mut T) + Copy,
    ) {
        let (threes, rest) = counters.as_chunks::<3>();
        let (out_threes, out) = out.as_chunks_mut::<3>();
        let (twos, ones) = rest.as_chunks::<2>();
        let (out_twos, out_ones) = out.as_chunks_mut::<2>();
        interleave(keys, threes, out_threes, finish);
        interleave(keys, twos, out_twos, finish);
        interleave(
            keys,
            ones.as_chunks::<1>().0,
            out_ones.as_chunks_mut::<1>().0,
            finish,
        );
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    fn interleave<const G: usize, T>(
        keys: &[[__m512i; 2]],
        counters: &[[[[u64; 4]; LANES]; G]],
        out: &mut [[T; G]],
        finish: impl Fn([__m512i; 4], &mut T),
    ) {
        for (groups, out) in counters.iter().zip(out) {
            let mut state = [[_mm512_setzero_si512(); 4]; G];
            for (c, group) in state.iter_mut().zip(groups) {
                *c = load(group);
            }
            for k in keys {
                for c in &mut state {
                    *c = round(*c, *k);
                }
            }
            for (c, out) in state.into_iter().zip(out) {
                finish(c, out);
            }
        }
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn blocks(
        key: [u64; 2],
        counters: &[[[u64; 4]; LANES]],
        out: &mut [[[u64; 4]; LANES]],
    ) {
        run(&keys(key), counters, out, |c, out| store(c, out));
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn first_words(
        key: [u64; 2],
        counters: &[[[u64; 4]; LANES]],
        out: &mut [[u64; LANES]],
    ) {
        let keys = keys(key);
        let ([last_key, _], keys) = keys.split_last().expect("ten rounds");
        run(keys, counters, out, |c, out| {
            // Word zero of the last round needs the high half of one of its products.
            let (h1, _) = mul_wide::<false>(c[2], M[1]);
            let word = _mm512_ternarylogic_epi64::<XOR3>(h1, c[1], *last_key);
            // SAFETY: `out` is 64 writable bytes, and `storeu` needs no alignment.
            unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), word) };
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `tests/kat_vectors` of Random123, the lines `philox4x64 10`: counter, key, answer.
    const KNOWN: [([u64; 4], [u64; 2], [u64; 4]); 3] = [
        (
            [0; 4],
            [0; 2],
            [
                0x1655_4d9e_ca36_314c,
                0xdb20_fe9d_672d_0fdc,
                0xd7e7_72ce_e186_176b,
                0x7e68_b68a_ec7b_a23b,
            ],
        ),
        (
            [u64::MAX; 4],
            [u64::MAX; 2],
            [
                0x87b0_92c3_013f_e90b,
                0x438c_3c67_be8d_0224,
                0x9cc7_d7c6_9cd7_77b6,
                0xa09c_aebf_594f_0ba0,
            ],
        ),
        (
            [
                0x243f_6a88_85a3_08d3,
                0x1319_8a2e_0370_7344,
                0xa409_3822_299f_31d0,
                0x082e_fa98_ec4e_6c89,
            ],
            [0x4528_21e6_38d0_1377, 0xbe54_66cf_34e9_0c6c],
            [
                0xa528_f454_03e6_1d95,
                0x38c7_2dbd_566e_9788,
                0xa5a1_610e_72fd_18b5,
                0x57bd_43b5_e52b_7fe6,
            ],
        ),
    ];

    #[test]
    fn matches_random123_known_answers() {
        for (counter, key, answer) in KNOWN {
            let rng = Philox4x64::new(key);
            assert_eq!(rng.block(counter), answer);
            // In every lane of every path.
            let mut blocks = [[0; 4]; 19];
            rng.blocks_into(&[counter; 19], &mut blocks);
            assert_eq!(blocks, [answer; 19]);
            let mut words = [0; 19];
            rng.first_words_into(&[counter; 19], &mut words);
            assert_eq!(words, [answer[0]; 19]);
        }
    }

    #[test]
    fn portable_path_matches_the_scalar_one() {
        // On a CPU with AVX-512F the public functions reach it with short remainders only.
        let rng = Philox4x64::new([3, u64::MAX - 5]);
        let counters: Vec<[u64; 4]> = (0..33u64)
            .map(|i| [i, !i, i << 57, i.wrapping_mul(W[0])])
            .collect();
        for n in 0..counters.len() {
            let mut out = vec![[0; 4]; n];
            rng.portable(&counters[..n], &mut out, |block| block);
            assert!(counters.iter().zip(&out).all(|(c, o)| rng.block(*c) == *o));
        }
    }
}
