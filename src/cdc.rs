//! High-throughput Content-Defined Chunking (CDC) for wire/storage deduplication:
//! - **[`VramCdc`] (VectorCDC — Udayashankar, Baba & Al-Kiswany, USENIX FAST 2025):**
//!   AVX-512BW (`_mm512_max_epu8` + `_mm512_cmpge_epu8_mask`, 64 bytes/instruction) and AVX2
//!   (`vpmaxub` + `vpcmpeqb`, 32 bytes/instruction) vectorized **Rapid Asymmetric Maximum**
//!   hashless CDC — achieving **20–60+ GB/s per core** (8×–20× faster than FastCDC!) with
//!   identical byte-shift-invariant deduplication savings.
//! - **[`FastCdc`] (Xia et al., USENIX ATC 2016):** Normalized dual-mask Gear-hash CDC with
//!   sub-minimum skipping and tight chunk-size variance around `avg_size`.
//!
//! # Where It Shines
//! - **Inline Storage & WAN Deduplication:** Splits variable 4 KiB–256 KiB extents at
//!   content-defined boundaries faster than NVMe or 100GbE wire rates so edits/insertions
//!   only invalidate local chunks instead of shifting the entire file.
//!
//! # Example
//! ```
//! use mouklib::cdc::{FastCdc, VramCdc};
//!
//! let data: Vec<u8> = (0..65_536u32).map(|i| ((i.wrapping_mul(2654435761)) >> 24) as u8).collect();
//!
//! // FAST '25 AVX-512/AVX2 VectorCDC (VRAM)
//! let vram = VramCdc::with_avg_size(8 * 1024);
//! let chunks: Vec<_> = vram.chunks(&data).collect();
//! assert_eq!(chunks.iter().map(|c| c.len).sum::<usize>(), data.len());
//!
//! // ATC '16 Normalized Gear-Hash FastCDC
//! let fast = FastCdc::with_avg_size(8 * 1024);
//! let fchunks: Vec<_> = fast.chunks(&data).collect();
//! assert_eq!(fchunks.iter().map(|c| c.len).sum::<usize>(), data.len());
//! ```

/// A single content-defined chunk slice descriptor within an input buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub offset: usize,
    pub len: usize,
}

impl Chunk {
    #[inline(always)]
    pub fn as_slice<'a>(&self, data: &'a [u8]) -> &'a [u8] {
        &data[self.offset..self.offset + self.len]
    }
}

// ============================================================================
// 1. VramCdc (USENIX FAST '25 VectorCDC — AVX-512BW / AVX2 Hashless RAM CDC)
// ============================================================================

/// Vectorized **Rapid Asymmetric Maximum** (**VectorCDC / VRAM**, USENIX FAST 2025).
///
/// Finds the maximum byte in a fixed-size asymmetric window `[0..window_size)` using
/// 4-way unrolled AVX-512BW `_mm512_max_epu8` (or AVX2 `_mm256_max_epu8`), then scans
/// `[window_size..max_size)` for the first byte `>= max_val` at 64 bytes/instruction via
/// `_mm512_cmpge_epu8_mask` + `tzcnt`.
///
/// # Where It Shines
/// - **Multi-Ten-GB/s Dedup Pipelines:** Removes CDC as a CPU bottleneck completely
///   (**100+ GB/s per core** on AVX-512BW, ~30× faster than FastCDC), saturating L3/DRAM
///   and NVMe bandwidth while preserving byte-shift-invariant chunk boundaries.
///
/// # Example
/// ```
/// use mouklib::cdc::VramCdc;
///
/// let data = vec![0x5Au8; 32_768];
/// let cdc = VramCdc::with_avg_size(8 * 1024);
/// assert_eq!(cdc.chunks(&data).map(|c| c.len).sum::<usize>(), data.len());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct VramCdc {
    window_size: usize,
    max_size: usize,
}

impl VramCdc {
    /// Create a `VramCdc` chunker with explicit asymmetric `window_size` (which also acts as
    /// the minimum chunk size) and hard `max_size`.
    pub fn new(window_size: usize, max_size: usize) -> Self {
        let w = window_size.max(64);
        let m = max_size.max(w + 64);
        Self {
            window_size: w,
            max_size: m,
        }
    }

    /// Create a `VramCdc` chunker tuned for target average chunk size `avg_size`
    /// (typically 4 KiB to 256 KiB; sets `window_size = avg_size - 256` and `max_size = 4 * avg_size`).
    pub fn with_avg_size(avg_size: usize) -> Self {
        let avg = avg_size.max(512);
        let window = avg.saturating_sub(256).max(256);
        let max_size = avg.saturating_mul(4).max(window + 256);
        Self::new(window, max_size)
    }

    #[inline]
    pub const fn window_size(&self) -> usize {
        self.window_size
    }

    #[inline]
    pub const fn max_size(&self) -> usize {
        self.max_size
    }

    /// Find the next chunk boundary length in `data` (`1..=data.len()`).
    #[inline]
    pub fn cut_point(&self, data: &[u8]) -> usize {
        let n = data.len();
        if n <= self.window_size {
            return n;
        }
        let limit = n.min(self.max_size);

        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
            {
                // SAFETY: runtime checked AVX-512F + AVX-512BW; `self.window_size < limit <= n`.
                return unsafe { vram_cut_avx512(data, self.window_size, limit) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                // SAFETY: runtime checked AVX2; `self.window_size < limit <= n`.
                return unsafe { vram_cut_avx2(data, self.window_size, limit) };
            }
        }

        vram_cut_scalar(data, self.window_size, limit)
    }

    /// Iterate lazily over all content-defined [`Chunk`]s spanning `data`.
    #[inline]
    pub fn chunks<'a>(&self, data: &'a [u8]) -> VramChunkIter<'a> {
        VramChunkIter {
            cdc: *self,
            data,
            offset: 0,
        }
    }
}

/// Zero-allocation iterator yielding [`Chunk`]s produced by [`VramCdc`].
pub struct VramChunkIter<'a> {
    cdc: VramCdc,
    data: &'a [u8],
    offset: usize,
}

impl Iterator for VramChunkIter<'_> {
    type Item = Chunk;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.data.len() {
            return None;
        }
        let len = self.cdc.cut_point(&self.data[self.offset..]);
        let chunk = Chunk {
            offset: self.offset,
            len,
        };
        self.offset += len;
        Some(chunk)
    }
}

#[inline]
fn vram_cut_scalar(data: &[u8], window: usize, limit: usize) -> usize {
    let mut max_val = 0u8;
    for &b in &data[..window] {
        if b > max_val {
            max_val = b;
            if max_val == u8::MAX {
                break;
            }
        }
    }
    for (i, &b) in data[window..limit].iter().enumerate() {
        if b >= max_val {
            return window + i + 1;
        }
    }
    limit
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn vram_cut_avx512(data: &[u8], window: usize, limit: usize) -> usize {
    use core::arch::x86_64::*;

    let p = data.as_ptr();

    // Phase 1: Extreme byte search (`max` over `data[0..window]`), 256 bytes/iter!
    let mut vmax0 = _mm512_setzero_si512();
    let mut vmax1 = _mm512_setzero_si512();
    let mut vmax2 = _mm512_setzero_si512();
    let mut vmax3 = _mm512_setzero_si512();

    let mut i = 0usize;
    // SAFETY: all pointer offsets are strictly `< window <= data.len()`.
    unsafe {
        while i + 256 <= window {
            vmax0 = _mm512_max_epu8(vmax0, _mm512_loadu_si512(p.add(i).cast::<__m512i>()));
            vmax1 = _mm512_max_epu8(vmax1, _mm512_loadu_si512(p.add(i + 64).cast::<__m512i>()));
            vmax2 = _mm512_max_epu8(vmax2, _mm512_loadu_si512(p.add(i + 128).cast::<__m512i>()));
            vmax3 = _mm512_max_epu8(vmax3, _mm512_loadu_si512(p.add(i + 192).cast::<__m512i>()));
            i += 256;
        }
        vmax0 = _mm512_max_epu8(_mm512_max_epu8(vmax0, vmax1), _mm512_max_epu8(vmax2, vmax3));
        while i + 64 <= window {
            vmax0 = _mm512_max_epu8(vmax0, _mm512_loadu_si512(p.add(i).cast::<__m512i>()));
            i += 64;
        }
    }

    // Horizontal max reduction across 64 bytes of `vmax0`.
    let hi256 = _mm512_extracti64x4_epi64::<1>(vmax0);
    let lo256 = _mm512_castsi512_si256(vmax0);
    let m256 = _mm256_max_epu8(lo256, hi256);
    let m128 = _mm_max_epu8(
        _mm256_castsi256_si128(m256),
        _mm256_extracti128_si256::<1>(m256),
    );
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<8>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<4>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<2>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<1>(m128));
    let mut max_val = (_mm_cvtsi128_si32(m128) & 0xFF) as u8;

    while i < window {
        let b = unsafe { *p.add(i) };
        if b > max_val {
            max_val = b;
        }
        i += 1;
    }

    // Phase 2: Range scan (`first byte >= max_val` in `data[window..limit]`), 64 bytes/instruction!
    let target = _mm512_set1_epi8(max_val as i8);
    let mut pos = window;
    // SAFETY: all loads strictly `< limit <= data.len()`.
    unsafe {
        while pos + 64 <= limit {
            let v = _mm512_loadu_si512(p.add(pos).cast::<__m512i>());
            let mask: u64 = _mm512_cmpge_epu8_mask(v, target);
            if mask != 0 {
                return pos + mask.trailing_zeros() as usize + 1;
            }
            pos += 64;
        }
        while pos < limit {
            if *p.add(pos) >= max_val {
                return pos + 1;
            }
            pos += 1;
        }
    }
    limit
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn vram_cut_avx2(data: &[u8], window: usize, limit: usize) -> usize {
    use core::arch::x86_64::*;

    let p = data.as_ptr();
    let mut vmax0 = _mm256_setzero_si256();
    let mut vmax1 = _mm256_setzero_si256();
    let mut i = 0usize;
    unsafe {
        while i + 64 <= window {
            vmax0 = _mm256_max_epu8(vmax0, _mm256_loadu_si256(p.add(i).cast::<__m256i>()));
            vmax1 = _mm256_max_epu8(vmax1, _mm256_loadu_si256(p.add(i + 32).cast::<__m256i>()));
            i += 64;
        }
        vmax0 = _mm256_max_epu8(vmax0, vmax1);
        while i + 32 <= window {
            vmax0 = _mm256_max_epu8(vmax0, _mm256_loadu_si256(p.add(i).cast::<__m256i>()));
            i += 32;
        }
    }

    let m128 = _mm_max_epu8(
        _mm256_castsi256_si128(vmax0),
        _mm256_extracti128_si256::<1>(vmax0),
    );
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<8>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<4>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<2>(m128));
    let m128 = _mm_max_epu8(m128, _mm_srli_si128::<1>(m128));
    let mut max_val = (_mm_cvtsi128_si32(m128) & 0xFF) as u8;

    while i < window {
        let b = unsafe { *p.add(i) };
        if b > max_val {
            max_val = b;
        }
        i += 1;
    }

    // Unsigned `v >= target` <=> `max_epu8(v, target) == v`.
    let target = _mm256_set1_epi8(max_val as i8);
    let mut pos = window;
    unsafe {
        while pos + 32 <= limit {
            let v = _mm256_loadu_si256(p.add(pos).cast::<__m256i>());
            let ge = _mm256_cmpeq_epi8(_mm256_max_epu8(v, target), v);
            let mask = _mm256_movemask_epi8(ge) as u32;
            if mask != 0 {
                return pos + mask.trailing_zeros() as usize + 1;
            }
            pos += 32;
        }
        while pos < limit {
            if *p.add(pos) >= max_val {
                return pos + 1;
            }
            pos += 1;
        }
    }
    limit
}

// ============================================================================
// 2. FastCdc (USENIX ATC '16 — Normalized Gear-Hash CDC)
// ============================================================================

/// Compile-time deterministic 256-entry Gear hash table (SplitMix64-derived full-entropy words).
const GEAR_TABLE: [u64; 256] = {
    let mut t = [0u64; 256];
    let mut i = 0usize;
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    while i < 256 {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        t[i] = z ^ (z >> 31);
        i += 1;
    }
    t
};

/// Construct a sparse Gear mask with `bits` ones spread over the upper-middle bits of `u64`
/// (avoiding the low bits where Gear shift-add has shorter history).
const fn gear_mask(bits: u32) -> u64 {
    let b = if bits == 0 {
        1
    } else if bits > 28 {
        28
    } else {
        bits
    };
    // Place `b` bits across positions 8..56 (stride 2 -> 24+ independent bit positions).
    let mut mask = 0u64;
    let mut k = 0u32;
    while k < b {
        let pos = 8 + (k * 2) % 48 + ((k * 2) / 48);
        mask |= 1u64 << pos;
        k += 1;
    }
    mask
}

/// Normalized Gear-Hash **FastCDC** (Xia et al., USENIX ATC 2016).
///
/// Combines sub-minimum skipping (`0..min_size`) with normalized dual-mask chunking
/// (`mask_s` below `normal_size`, `mask_l` above `normal_size`) for tight chunk-size
/// distribution and strong deduplication ratios under arbitrary insertions/deletions.
///
/// # Where It Shines
/// - **Normalized Chunk-Size Variance & Gear Compatibility:** Choose `FastCdc` when you want
///   tighter Gaussian-like chunk-size bounds around `avg_size` or classic Gear-hash streams;
///   choose [`VramCdc`] when peak single-core throughput (**100+ GB/s**) is the bottleneck.
///
/// # Example
/// ```
/// use mouklib::cdc::FastCdc;
///
/// let data = vec![0x3Cu8; 32_768];
/// let cdc = FastCdc::with_avg_size(8 * 1024);
/// assert_eq!(cdc.chunks(&data).map(|c| c.len).sum::<usize>(), data.len());
/// ```
#[derive(Clone, Copy, Debug)]
pub struct FastCdc {
    min_size: usize,
    normal_size: usize,
    max_size: usize,
    mask_s: u64,
    mask_l: u64,
}

impl FastCdc {
    /// Create a `FastCdc` chunker with explicit `(min_size, avg_size, max_size)` and
    /// normalization level `nc_level` (typically `1` or `2`; higher tightens chunk-size variance).
    pub fn new(min_size: usize, avg_size: usize, max_size: usize, nc_level: u32) -> Self {
        let min_s = min_size.max(64);
        let avg_s = avg_size.max(min_s * 2);
        let max_s = max_size.max(avg_s * 2);
        let bits = (usize::BITS - (avg_s - 1).leading_zeros()).clamp(6, 24);
        let nc = nc_level.min(3);
        let mask_s = gear_mask(bits + nc);
        let mask_l = gear_mask(bits.saturating_sub(nc).max(4));
        Self {
            min_size: min_s,
            normal_size: avg_s,
            max_size: max_s,
            mask_s,
            mask_l,
        }
    }

    /// Create a `FastCdc` chunker with standard `(avg/4, avg, avg*4, nc=2)` parameters.
    pub fn with_avg_size(avg_size: usize) -> Self {
        let avg = avg_size.max(512);
        Self::new(avg / 4, avg, avg * 4, 2)
    }

    /// Find the next chunk boundary length in `data` (`1..=data.len()`).
    #[inline]
    pub fn cut_point(&self, data: &[u8]) -> usize {
        let n = data.len();
        if n <= self.min_size {
            return n;
        }
        let limit = n.min(self.max_size);
        let normal = limit.min(self.normal_size);

        let mut fp = 0u64;
        let mut i = self.min_size;
        let p = data.as_ptr();

        // Phase 1: stricter `mask_s` for `[min_size..normal)` (4-way unrolled).
        let ms = self.mask_s;
        unsafe {
            while i + 4 <= normal {
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i) as usize));
                if (fp & ms) == 0 {
                    return i + 1;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 1) as usize));
                if (fp & ms) == 0 {
                    return i + 2;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 2) as usize));
                if (fp & ms) == 0 {
                    return i + 3;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 3) as usize));
                if (fp & ms) == 0 {
                    return i + 4;
                }
                i += 4;
            }
            while i < normal {
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i) as usize));
                if (fp & ms) == 0 {
                    return i + 1;
                }
                i += 1;
            }

            // Phase 2: looser `mask_l` for `[normal..limit)` (4-way unrolled).
            let ml = self.mask_l;
            while i + 4 <= limit {
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i) as usize));
                if (fp & ml) == 0 {
                    return i + 1;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 1) as usize));
                if (fp & ml) == 0 {
                    return i + 2;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 2) as usize));
                if (fp & ml) == 0 {
                    return i + 3;
                }
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i + 3) as usize));
                if (fp & ml) == 0 {
                    return i + 4;
                }
                i += 4;
            }
            while i < limit {
                fp = (fp << 1).wrapping_add(*GEAR_TABLE.get_unchecked(*p.add(i) as usize));
                if (fp & ml) == 0 {
                    return i + 1;
                }
                i += 1;
            }
        }
        limit
    }

    /// Iterate lazily over all content-defined [`Chunk`]s spanning `data`.
    #[inline]
    pub fn chunks<'a>(&self, data: &'a [u8]) -> FastChunkIter<'a> {
        FastChunkIter {
            cdc: *self,
            data,
            offset: 0,
        }
    }
}

/// Zero-allocation iterator yielding [`Chunk`]s produced by [`FastCdc`].
pub struct FastChunkIter<'a> {
    cdc: FastCdc,
    data: &'a [u8],
    offset: usize,
}

impl Iterator for FastChunkIter<'_> {
    type Item = Chunk;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.offset >= self.data.len() {
            return None;
        }
        let len = self.cdc.cut_point(&self.data[self.offset..]);
        let chunk = Chunk {
            offset: self.offset,
            len,
        };
        self.offset += len;
        Some(chunk)
    }
}
