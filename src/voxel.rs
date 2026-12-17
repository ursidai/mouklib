//! **SIMD Dense Voxel Lighting, 4-Bit Nibble Packing & 3D Voronoi Top-3 Kernels**.
//!
//! Runtime-dispatched **AVX-512BW / AVX-512F → AVX2 → Portable Scalar** building blocks
//! for dense voxel chunk engines (such as Minecraft 26.3 lighting and aquifer Voronoi
//! sampling), delivering bit-exact results across every slice length and alignment.
//!
//! # Key Micro-Architectural Tricks
//! - **64-Column Branchless Sky Sweep ([`sky_sweep_row_u8`]):** Processes 64 voxel columns
//!   per iteration in AVX-512BW (`vpmovb2m`, `vpsubusb`, masked byte/u16 stores), skipping
//!   all-dead 64-column spans in 1 cycle and preserving untouched floor/sky cells identically
//!   to scalar loops.
//! - **64-Voxel Boundary-Only Light Seeding ([`collect_sky_boundary_x`]):** Evaluates all 4
//!   horizontal neighbors (`±x`, `±z`) across 64 voxels in parallel, collapsing ~98% of
//!   interior sky rows to a single `hit == 0` branch and extracting boundary coordinates via
//!   `tzcnt`.
//! - **Zero-Shuffle 64→32 Anvil Nibble Pack ([`pack_nibbles_u8`]) & Unpack ([`unpack_nibbles_u8`]):**
//!   Uses `vpmaddubsw(v & 0x0F, 0x1001)` + `vpmovwb` to pack 64 bytes into 32 4-bit nibble
//!   bytes (and simultaneously track `any_nonzero`) in 6 instructions, and `vpmovzxbw` +
//!   shift/mask/OR to unpack 32→64 bytes with zero shuffles.
//! - **16-Wide ZMM 3D Voronoi Top-3 ([`voronoi_3d_nearest3`]):** Computes all 12–16 site
//!   squared distances in one AVX-512 register and extracts the 3 smallest `(dist_sq, idx)`
//!   with exact lowest-index tie-breaking via branchless horizontal reduction (plus SIMD
//!   `dist < d3` whole-block pruning for `len > 16`).
//!
//! # Where to Use What
//! | Function | Best For | Avoid When |
//! |---|---|---|
//! | [`sky_sweep_row_u8`] | Top-down Y-outer dense sky-light attenuation across chunk rows (`nx = 16..2048`) | Sparse column updates (single block edit) |
//! | [`collect_sky_boundary_x`] | Seeding only active light-gradient boundaries before monotonic radix BFS | Fully shadowed rows (skip via `sky_sweep_row_u8` return flag) |
//! | [`pack_nibbles_u8`] / [`unpack_nibbles_u8`] | Anvil 4-bit nibble section encoding/decoding (`4096 ↔ 2048` bytes) with zero-section detection | Arbitrary bit-widths (e.g. 5–7 bit paletted block states) |
//! | [`voronoi_3d_nearest3`] | 3D aquifer / cellular Voronoi top-3 nearest integer lattice sites (`len = 3..1024`) | High-dimensional hyperbox queries (use [`crate::rtree::SoaRTree`]) |

/// Top-down sky-light attenuation sweep across one horizontal row of `n` voxel columns.
///
/// For each column `x in 0..n`:
/// - If `col_level[x] == 0`, the column is dead: `sky_out[x]` and `col_floor[x]` are untouched.
/// - Otherwise `next = if damp[x] >= 15 { 0 } else { col_level[x].saturating_sub(damp[x]) }`.
/// - `col_level[x]` is updated to `next`.
/// - If `next != 0`, `sky_out[x] = next`, `col_floor[x] = y`, and the function returns `true`.
///
/// Dispatches to **AVX-512BW (64 cols/iter) → AVX2 (32 cols/iter) → Scalar**.
///
/// # Panics
/// Panics if `damp`, `sky_out`, `col_level`, and `col_floor` do not all have the same length.
///
/// # Example
/// ```
/// use mouklib::voxel::sky_sweep_row_u8;
///
/// let damp = [0u8, 1, 15, 2];
/// let mut sky = [0u8; 4];
/// let mut lvl = [15u8; 4];
/// let mut floor = [256u16; 4];
///
/// assert!(sky_sweep_row_u8(&damp, &mut sky, &mut lvl, &mut floor, 100));
/// assert_eq!(lvl, [15, 14, 0, 13]);
/// assert_eq!(sky, [15, 14, 0, 13]);
/// assert_eq!(floor, [100, 100, 256, 100]);
/// ```
#[inline]
pub fn sky_sweep_row_u8(
    damp: &[u8],
    sky_out: &mut [u8],
    col_level: &mut [u8],
    col_floor: &mut [u16],
    y: u16,
) -> bool {
    let n = damp.len();
    assert_eq!(sky_out.len(), n, "sky_out length mismatch");
    assert_eq!(col_level.len(), n, "col_level length mismatch");
    assert_eq!(col_floor.len(), n, "col_floor length mismatch");
    if n == 0 {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 64
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { sky_sweep_row_avx512bw(damp, sky_out, col_level, col_floor, y) };
        }
        if n >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { sky_sweep_row_avx2(damp, sky_out, col_level, col_floor, y) };
        }
    }
    sky_sweep_row_scalar(damp, sky_out, col_level, col_floor, y)
}

#[inline]
fn sky_sweep_row_scalar(
    damp: &[u8],
    sky_out: &mut [u8],
    col_level: &mut [u8],
    col_floor: &mut [u16],
    y: u16,
) -> bool {
    let mut alive = false;
    for x in 0..damp.len() {
        let lvl = col_level[x];
        if lvl == 0 {
            continue;
        }
        let d = damp[x];
        if d >= 15 {
            col_level[x] = 0;
            continue;
        }
        let next = lvl.saturating_sub(d);
        col_level[x] = next;
        if next != 0 {
            sky_out[x] = next;
            col_floor[x] = y;
            alive = true;
        }
    }
    alive
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn sky_sweep_row_avx512bw(
    damp: &[u8],
    sky_out: &mut [u8],
    col_level: &mut [u8],
    col_floor: &mut [u16],
    y: u16,
) -> bool {
    use std::arch::x86_64::*;

    let n = damp.len();
    let zero = _mm512_setzero_si512();
    let v15 = _mm512_set1_epi8(15);
    let vy = _mm512_set1_epi16(y as i16);
    let mut any_alive = false;
    let mut x = 0usize;

    while x + 64 <= n {
        let lvl = unsafe { _mm512_loadu_si512(col_level.as_ptr().add(x).cast()) };
        let non_zero_in = _mm512_cmpneq_epu8_mask(lvl, zero);
        if non_zero_in != 0 {
            let d = unsafe { _mm512_loadu_si512(damp.as_ptr().add(x).cast()) };
            let transparent = _mm512_cmplt_epu8_mask(d, v15);
            let next = _mm512_maskz_subs_epu8(transparent, lvl, d);
            unsafe { _mm512_storeu_si512(col_level.as_mut_ptr().add(x).cast(), next) };

            let alive_mask = _mm512_cmpneq_epu8_mask(next, zero);
            if alive_mask != 0 {
                any_alive = true;
                unsafe {
                    _mm512_mask_storeu_epi8(sky_out.as_mut_ptr().add(x).cast(), alive_mask, next);
                    _mm512_mask_storeu_epi16(
                        col_floor.as_mut_ptr().add(x).cast(),
                        alive_mask as u32,
                        vy,
                    );
                    _mm512_mask_storeu_epi16(
                        col_floor.as_mut_ptr().add(x + 32).cast(),
                        (alive_mask >> 32) as u32,
                        vy,
                    );
                }
            }
        }
        x += 64;
    }

    if x < n {
        any_alive |= sky_sweep_row_scalar(
            &damp[x..],
            &mut sky_out[x..],
            &mut col_level[x..],
            &mut col_floor[x..],
            y,
        );
    }
    any_alive
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sky_sweep_row_avx2(
    damp: &[u8],
    sky_out: &mut [u8],
    col_level: &mut [u8],
    col_floor: &mut [u16],
    y: u16,
) -> bool {
    use std::arch::x86_64::*;

    let n = damp.len();
    let zero = _mm256_setzero_si256();
    let v14 = _mm256_set1_epi8(14);
    let vy = _mm256_set1_epi16(y as i16);
    let mut any_alive = false;
    let mut x = 0usize;

    while x + 32 <= n {
        let lvl = unsafe { _mm256_loadu_si256(col_level.as_ptr().add(x).cast()) };
        if _mm256_testz_si256(lvl, lvl) == 0 {
            let d = unsafe { _mm256_loadu_si256(damp.as_ptr().add(x).cast()) };
            // `d <= 14` unsigned iff `max_epu8(d, 14) == 14`
            let transparent = _mm256_cmpeq_epi8(_mm256_max_epu8(d, v14), v14);
            let next = _mm256_and_si256(_mm256_subs_epu8(lvl, d), transparent);
            unsafe { _mm256_storeu_si256(col_level.as_mut_ptr().add(x).cast(), next) };

            let dead_mask = _mm256_cmpeq_epi8(next, zero);
            let alive_bits = !(_mm256_movemask_epi8(dead_mask) as u32);
            if alive_bits != 0 {
                any_alive = true;
                let cur_sky = unsafe { _mm256_loadu_si256(sky_out.as_ptr().add(x).cast()) };
                let merged_sky = _mm256_blendv_epi8(next, cur_sky, dead_mask);
                unsafe { _mm256_storeu_si256(sky_out.as_mut_ptr().add(x).cast(), merged_sky) };

                // Widen 32 byte masks -> 2 × 16 u16 masks via sign-extension (0xFF -> 0xFFFF).
                let dead_lo = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(dead_mask));
                let dead_hi = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(dead_mask));
                let flr_lo = unsafe { _mm256_loadu_si256(col_floor.as_ptr().add(x).cast()) };
                let flr_hi = unsafe { _mm256_loadu_si256(col_floor.as_ptr().add(x + 16).cast()) };
                unsafe {
                    _mm256_storeu_si256(
                        col_floor.as_mut_ptr().add(x).cast(),
                        _mm256_blendv_epi8(vy, flr_lo, dead_lo),
                    );
                    _mm256_storeu_si256(
                        col_floor.as_mut_ptr().add(x + 16).cast(),
                        _mm256_blendv_epi8(vy, flr_hi, dead_hi),
                    );
                }
            }
        }
        x += 32;
    }

    if x < n {
        any_alive |= sky_sweep_row_scalar(
            &damp[x..],
            &mut sky_out[x..],
            &mut col_level[x..],
            &mut col_floor[x..],
            y,
        );
    }
    any_alive
}

/// Collect all `x` indices along a `(y, z)` voxel row that require horizontal sky-light BFS
/// propagation, pushing them into `out_x` in strictly ascending order.
///
/// An index `x` is emitted iff `cur_sky[x] > 1` and at least one existing 4-neighbor
/// (`x - 1`, `x + 1`, `prev_z`, `next_z`) has `neighbor_sky < cur_sky[x] - 1` AND
/// `neighbor_damp < 15`.
///
/// Dispatches to **AVX-512BW (64 voxels/iter) → AVX2 (32 voxels/iter) → Scalar**.
///
/// # Panics
/// Panics if any supplied slice does not have length `cur_sky.len()`.
///
/// # Example
/// ```
/// use mouklib::voxel::collect_sky_boundary_x;
///
/// let cur_sky = [15u8, 15, 0, 0];
/// let cur_damp = [0u8, 0, 0, 15];
/// let mut seeds = Vec::new();
/// collect_sky_boundary_x(&cur_sky, &cur_damp, None, None, &mut seeds);
/// assert_eq!(seeds, vec![1]);
/// ```
pub fn collect_sky_boundary_x(
    cur_sky: &[u8],
    cur_damp: &[u8],
    prev_z: Option<(&[u8], &[u8])>,
    next_z: Option<(&[u8], &[u8])>,
    out_x: &mut Vec<u32>,
) {
    let n = cur_sky.len();
    assert_eq!(cur_damp.len(), n, "cur_damp length mismatch");
    if let Some((ps, pd)) = prev_z {
        assert_eq!(ps.len(), n, "prev_z sky length mismatch");
        assert_eq!(pd.len(), n, "prev_z damp length mismatch");
    }
    if let Some((ns, nd)) = next_z {
        assert_eq!(ns.len(), n, "next_z sky length mismatch");
        assert_eq!(nd.len(), n, "next_z damp length mismatch");
    }
    if n == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 66
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            unsafe {
                collect_sky_boundary_avx512bw(cur_sky, cur_damp, prev_z, next_z, out_x);
            }
            return;
        }
        if n >= 34 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe {
                collect_sky_boundary_avx2(cur_sky, cur_damp, prev_z, next_z, out_x);
            }
            return;
        }
    }

    collect_sky_boundary_scalar_range(cur_sky, cur_damp, prev_z, next_z, 0, n, out_x);
}

#[inline]
fn collect_sky_boundary_scalar_range(
    cur_sky: &[u8],
    cur_damp: &[u8],
    prev_z: Option<(&[u8], &[u8])>,
    next_z: Option<(&[u8], &[u8])>,
    start: usize,
    end: usize,
    out_x: &mut Vec<u32>,
) {
    let n = cur_sky.len();
    for x in start..end {
        let cur = cur_sky[x];
        if cur <= 1 {
            continue;
        }
        let thresh = cur - 1;
        let mut needs = (x > 0 && cur_sky[x - 1] < thresh && cur_damp[x - 1] < 15)
            || (x + 1 < n && cur_sky[x + 1] < thresh && cur_damp[x + 1] < 15);
        if !needs && let Some((ps, pd)) = prev_z {
            needs = ps[x] < thresh && pd[x] < 15;
        }
        if !needs && let Some((ns, nd)) = next_z {
            needs = ns[x] < thresh && nd[x] < 15;
        }
        if needs {
            out_x.push(x as u32);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn collect_sky_boundary_avx512bw(
    cur_sky: &[u8],
    cur_damp: &[u8],
    prev_z: Option<(&[u8], &[u8])>,
    next_z: Option<(&[u8], &[u8])>,
    out_x: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;

    let n = cur_sky.len();
    // Handle x == 0 via scalar so interior loads at `x - 1` and `x + 1` are always in-bounds!
    collect_sky_boundary_scalar_range(cur_sky, cur_damp, prev_z, next_z, 0, 1, out_x);

    let v1 = _mm512_set1_epi8(1);
    let v15 = _mm512_set1_epi8(15);
    let mut x = 1usize;

    while x + 64 < n {
        let vcur = unsafe { _mm512_loadu_si512(cur_sky.as_ptr().add(x).cast()) };
        let gt1 = _mm512_cmpgt_epu8_mask(vcur, v1);
        if gt1 != 0 {
            let vthresh = _mm512_subs_epu8(vcur, v1);

            let xm_s = unsafe { _mm512_loadu_si512(cur_sky.as_ptr().add(x - 1).cast()) };
            let xm_d = unsafe { _mm512_loadu_si512(cur_damp.as_ptr().add(x - 1).cast()) };
            let mut hit = _mm512_cmplt_epu8_mask(xm_s, vthresh) & _mm512_cmplt_epu8_mask(xm_d, v15);

            let xp_s = unsafe { _mm512_loadu_si512(cur_sky.as_ptr().add(x + 1).cast()) };
            let xp_d = unsafe { _mm512_loadu_si512(cur_damp.as_ptr().add(x + 1).cast()) };
            hit |= _mm512_cmplt_epu8_mask(xp_s, vthresh) & _mm512_cmplt_epu8_mask(xp_d, v15);

            if let Some((ps, pd)) = prev_z {
                let zm_s = unsafe { _mm512_loadu_si512(ps.as_ptr().add(x).cast()) };
                let zm_d = unsafe { _mm512_loadu_si512(pd.as_ptr().add(x).cast()) };
                hit |= _mm512_cmplt_epu8_mask(zm_s, vthresh) & _mm512_cmplt_epu8_mask(zm_d, v15);
            }
            if let Some((ns, nd)) = next_z {
                let zp_s = unsafe { _mm512_loadu_si512(ns.as_ptr().add(x).cast()) };
                let zp_d = unsafe { _mm512_loadu_si512(nd.as_ptr().add(x).cast()) };
                hit |= _mm512_cmplt_epu8_mask(zp_s, vthresh) & _mm512_cmplt_epu8_mask(zp_d, v15);
            }

            hit &= gt1;
            while hit != 0 {
                let bit = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                out_x.push((x + bit) as u32);
            }
        }
        x += 64;
    }

    collect_sky_boundary_scalar_range(cur_sky, cur_damp, prev_z, next_z, x, n, out_x);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collect_sky_boundary_avx2(
    cur_sky: &[u8],
    cur_damp: &[u8],
    prev_z: Option<(&[u8], &[u8])>,
    next_z: Option<(&[u8], &[u8])>,
    out_x: &mut Vec<u32>,
) {
    use std::arch::x86_64::*;

    let n = cur_sky.len();
    collect_sky_boundary_scalar_range(cur_sky, cur_damp, prev_z, next_z, 0, 1, out_x);

    let v1 = _mm256_set1_epi8(1);
    let v14 = _mm256_set1_epi8(14);
    let sign = _mm256_set1_epi8(i8::MIN); // XOR with 0x80 maps unsigned u8 -> signed i8 order!
    let v1_s = _mm256_xor_si256(v1, sign);
    let mut x = 1usize;

    let lt_u8 = |a: __m256i, b: __m256i| -> __m256i {
        _mm256_cmpgt_epi8(_mm256_xor_si256(b, sign), _mm256_xor_si256(a, sign))
    };

    while x + 32 < n {
        let vcur = unsafe { _mm256_loadu_si256(cur_sky.as_ptr().add(x).cast()) };
        let gt1_v = _mm256_cmpgt_epi8(_mm256_xor_si256(vcur, sign), v1_s);
        let gt1 = _mm256_movemask_epi8(gt1_v) as u32;
        if gt1 != 0 {
            let vthresh = _mm256_subs_epu8(vcur, v1);

            let check_pair = |s: __m256i, d: __m256i| -> __m256i {
                let s_lt = lt_u8(s, vthresh);
                let d_lt15 = _mm256_cmpeq_epi8(_mm256_max_epu8(d, v14), v14);
                _mm256_and_si256(s_lt, d_lt15)
            };

            let xm_s = unsafe { _mm256_loadu_si256(cur_sky.as_ptr().add(x - 1).cast()) };
            let xm_d = unsafe { _mm256_loadu_si256(cur_damp.as_ptr().add(x - 1).cast()) };
            let mut hit_v = check_pair(xm_s, xm_d);

            let xp_s = unsafe { _mm256_loadu_si256(cur_sky.as_ptr().add(x + 1).cast()) };
            let xp_d = unsafe { _mm256_loadu_si256(cur_damp.as_ptr().add(x + 1).cast()) };
            hit_v = _mm256_or_si256(hit_v, check_pair(xp_s, xp_d));

            if let Some((ps, pd)) = prev_z {
                let zm_s = unsafe { _mm256_loadu_si256(ps.as_ptr().add(x).cast()) };
                let zm_d = unsafe { _mm256_loadu_si256(pd.as_ptr().add(x).cast()) };
                hit_v = _mm256_or_si256(hit_v, check_pair(zm_s, zm_d));
            }
            if let Some((ns, nd)) = next_z {
                let zp_s = unsafe { _mm256_loadu_si256(ns.as_ptr().add(x).cast()) };
                let zp_d = unsafe { _mm256_loadu_si256(nd.as_ptr().add(x).cast()) };
                hit_v = _mm256_or_si256(hit_v, check_pair(zp_s, zp_d));
            }

            let mut hit = (_mm256_movemask_epi8(hit_v) as u32) & gt1;
            while hit != 0 {
                let bit = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                out_x.push((x + bit) as u32);
            }
        }
        x += 32;
    }

    collect_sky_boundary_scalar_range(cur_sky, cur_damp, prev_z, next_z, x, n, out_x);
}

/// Pack `2 * dst.len()` byte-per-voxel light values into Minecraft Anvil 4-bit nibbles:
/// `dst[i] = (src[2*i] & 0x0F) | ((src[2*i + 1] & 0x0F) << 4)`.
///
/// Returns `true` if **any** packed byte in `dst` is non-zero (allowing callers to skip
/// heap-allocating all-zero light sections).
///
/// Dispatches to **AVX-512BW (`vpmaddubsw` + `vpmovwb`, 64→32B/iter) → AVX2 (32→16B/iter) → Scalar**.
///
/// # Panics
/// Panics if `src.len() != dst.len() * 2`.
///
/// # Example
/// ```
/// use mouklib::voxel::{pack_nibbles_u8, unpack_nibbles_u8};
///
/// let src = [3u8, 12, 0, 15, 7, 1, 0, 0];
/// let mut packed = [0u8; 4];
/// assert!(pack_nibbles_u8(&src, &mut packed));
/// assert_eq!(packed, [0xC3, 0xF0, 0x17, 0x00]);
///
/// let mut roundtrip = [0u8; 8];
/// unpack_nibbles_u8(&packed, &mut roundtrip);
/// assert_eq!(roundtrip, src);
/// ```
#[inline]
pub fn pack_nibbles_u8(src: &[u8], dst: &mut [u8]) -> bool {
    assert_eq!(src.len(), dst.len() * 2, "src.len() must equal dst.len() * 2");
    if dst.is_empty() {
        return false;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if dst.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { pack_nibbles_avx512bw(src, dst) };
        }
        if dst.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { pack_nibbles_avx2(src, dst) };
        }
        if dst.len() >= 8 && std::arch::is_x86_feature_detected!("ssse3") {
            return unsafe { pack_nibbles_ssse3(src, dst) };
        }
    }
    pack_nibbles_scalar(src, dst)
}

#[inline]
fn pack_nibbles_scalar(src: &[u8], dst: &mut [u8]) -> bool {
    let mut acc = 0u8;
    for (i, out) in dst.iter_mut().enumerate() {
        let b = (src[2 * i] & 0x0F) | ((src[2 * i + 1] & 0x0F) << 4);
        *out = b;
        acc |= b;
    }
    acc != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn pack_nibbles_avx512bw(src: &[u8], dst: &mut [u8]) -> bool {
    use std::arch::x86_64::*;

    let n = dst.len();
    let mask_lo = _mm512_set1_epi8(0x0F);
    let mul_pair = _mm512_set1_epi16(0x1001); // lo*1 + hi*16 -> exact packed byte in u16!
    let mut or_acc = _mm256_setzero_si256();
    let mut i = 0usize;

    while i + 32 <= n {
        let v = unsafe { _mm512_loadu_si512(src.as_ptr().add(2 * i).cast()) };
        let masked = _mm512_and_si512(v, mask_lo);
        let paired_u16 = _mm512_maddubs_epi16(masked, mul_pair);
        let packed = _mm512_cvtepi16_epi8(paired_u16);
        or_acc = _mm256_or_si256(or_acc, packed);
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(i).cast(), packed) };
        i += 32;
    }

    let mut nonzero = _mm256_testz_si256(or_acc, or_acc) == 0;
    if i < n {
        nonzero |= pack_nibbles_scalar(&src[2 * i..], &mut dst[i..]);
    }
    nonzero
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn pack_nibbles_avx2(src: &[u8], dst: &mut [u8]) -> bool {
    use std::arch::x86_64::*;

    let n = dst.len();
    let mask_lo = _mm256_set1_epi8(0x0F);
    let mul_pair = _mm256_set1_epi16(0x1001);
    let zero = _mm256_setzero_si256();
    let mut or_acc = _mm_setzero_si128();
    let mut i = 0usize;

    while i + 16 <= n {
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(2 * i).cast()) };
        let masked = _mm256_and_si256(v, mask_lo);
        let paired_u16 = _mm256_maddubs_epi16(masked, mul_pair);
        // packus packs each 128-bit lane independently -> permute4x64 puts [lo0..lo7, hi0..hi7] in low 128 bits!
        let packed_lanes = _mm256_packus_epi16(paired_u16, zero);
        let packed_256 = _mm256_permute4x64_epi64::<0xD8>(packed_lanes);
        let packed = _mm256_castsi256_si128(packed_256);
        or_acc = _mm_or_si128(or_acc, packed);
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().add(i).cast(), packed) };
        i += 16;
    }

    let mut nonzero = _mm_testz_si128(or_acc, or_acc) == 0;
    if i < n {
        nonzero |= pack_nibbles_scalar(&src[2 * i..], &mut dst[i..]);
    }
    nonzero
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn pack_nibbles_ssse3(src: &[u8], dst: &mut [u8]) -> bool {
    use std::arch::x86_64::*;

    let n = dst.len();
    let mask_lo = _mm_set1_epi8(0x0F);
    let mul_pair = _mm_set1_epi16(0x1001);
    let zero = _mm_setzero_si128();
    let mut or_acc = 0u64;
    let mut i = 0usize;

    while i + 8 <= n {
        let v = unsafe { _mm_loadu_si128(src.as_ptr().add(2 * i).cast()) };
        let masked = _mm_and_si128(v, mask_lo);
        let paired_u16 = _mm_maddubs_epi16(masked, mul_pair);
        let packed = _mm_packus_epi16(paired_u16, zero);
        let word = _mm_cvtsi128_si64(packed) as u64;
        or_acc |= word;
        unsafe {
            std::ptr::copy_nonoverlapping(
                word.to_le_bytes().as_ptr(),
                dst.as_mut_ptr().add(i),
                8,
            );
        }
        i += 8;
    }

    let mut nonzero = or_acc != 0;
    if i < n {
        nonzero |= pack_nibbles_scalar(&src[2 * i..], &mut dst[i..]);
    }
    nonzero
}

/// Pack a `16 × 16 × 16` (`Y × Z × X`) chunk section embedded in a larger 3D flat `u8`
/// grid into a contiguous Minecraft Anvil 2,048-byte `YZX` nibble buffer (`dst`).
///
/// Performs **one** runtime SIMD dispatch per 4,096-voxel section (instead of 256 per-row
/// calls) and returns `true` iff any packed nibble is non-zero.
///
/// # Panics
/// Panics if `base_offset + 15 * stride_y + 15 * stride_z + 16 > src.len()`.
#[inline]
pub fn pack_nibbles_section_16x16x16(
    src: &[u8],
    base_offset: usize,
    stride_z: usize,
    stride_y: usize,
    dst: &mut [u8; 2048],
) -> bool {
    let last_end = base_offset
        .checked_add(15 * stride_y)
        .and_then(|v| v.checked_add(15 * stride_z))
        .and_then(|v| v.checked_add(16))
        .expect("section offset overflow");
    assert!(last_end <= src.len(), "section exceeds source slice bounds");

    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("ssse3") {
            return unsafe {
                pack_nibbles_section_ssse3(src, base_offset, stride_z, stride_y, dst)
            };
        }
    }
    pack_nibbles_section_scalar(src, base_offset, stride_z, stride_y, dst)
}

#[inline]
fn pack_nibbles_section_scalar(
    src: &[u8],
    base_offset: usize,
    stride_z: usize,
    stride_y: usize,
    dst: &mut [u8; 2048],
) -> bool {
    let mut acc = 0u8;
    for ly in 0..16 {
        let y_off = base_offset + ly * stride_y;
        let nib_y = ly << 7;
        for lz in 0..16 {
            let row = y_off + lz * stride_z;
            let nib_yz = nib_y | (lz << 3);
            let s = &src[row..row + 16];
            for pair in 0..8 {
                let b = (s[pair * 2] & 0x0F) | ((s[pair * 2 + 1] & 0x0F) << 4);
                dst[nib_yz | pair] = b;
                acc |= b;
            }
        }
    }
    acc != 0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn pack_nibbles_section_ssse3(
    src: &[u8],
    base_offset: usize,
    stride_z: usize,
    stride_y: usize,
    dst: &mut [u8; 2048],
) -> bool {
    use std::arch::x86_64::*;

    let mask_lo = _mm_set1_epi8(0x0F);
    let mul_pair = _mm_set1_epi16(0x1001);
    let zero = _mm_setzero_si128();
    let mut or_acc = zero;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();

    for ly in 0..16 {
        let y_off = base_offset + ly * stride_y;
        let nib_y = ly << 7;
        for lz in 0..16 {
            let row = y_off + lz * stride_z;
            let nib_yz = nib_y | (lz << 3);
            let v = unsafe { _mm_loadu_si128(src_ptr.add(row).cast()) };
            let masked = _mm_and_si128(v, mask_lo);
            let paired = _mm_maddubs_epi16(masked, mul_pair);
            let packed = _mm_packus_epi16(paired, zero);
            or_acc = _mm_or_si128(or_acc, packed);
            let word = _mm_cvtsi128_si64(packed) as u64;
            unsafe {
                std::ptr::copy_nonoverlapping(word.to_le_bytes().as_ptr(), dst_ptr.add(nib_yz), 8);
            }
        }
    }
    (_mm_cvtsi128_si64(or_acc) as u64) != 0
}

/// Unpack Minecraft Anvil 4-bit nibbles `src` into `2 * src.len()` bytes in `dst`:
/// `dst[2*i] = src[i] & 0x0F`, `dst[2*i + 1] = src[i] >> 4`.
///
/// Dispatches to **AVX-512BW (32→64B/iter, zero shuffles) → AVX2 (16→32B/iter) → Scalar**.
///
/// # Panics
/// Panics if `dst.len() != src.len() * 2`.
#[inline]
pub fn unpack_nibbles_u8(src: &[u8], dst: &mut [u8]) {
    assert_eq!(dst.len(), src.len() * 2, "dst.len() must equal src.len() * 2");
    if src.is_empty() {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            unsafe { unpack_nibbles_avx512bw(src, dst) };
            return;
        }
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { unpack_nibbles_avx2(src, dst) };
            return;
        }
    }
    unpack_nibbles_scalar(src, dst);
}

#[inline]
fn unpack_nibbles_scalar(src: &[u8], dst: &mut [u8]) {
    for (i, &b) in src.iter().enumerate() {
        dst[2 * i] = b & 0x0F;
        dst[2 * i + 1] = b >> 4;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn unpack_nibbles_avx512bw(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;

    let n = src.len();
    let mask_lo = _mm512_set1_epi16(0x000F);
    let mask_hi = _mm512_set1_epi16(0x0F00);
    let mut i = 0usize;

    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(src.as_ptr().add(i).cast()) };
        let w = _mm512_cvtepu8_epi16(v); // 0x00HL per u16 lane
        let lo = _mm512_and_si512(w, mask_lo); // [L, 0]
        let hi = _mm512_and_si512(_mm512_slli_epi16::<4>(w), mask_hi); // [0, H]
        let out = _mm512_or_si512(lo, hi); // [L, H] contiguous!
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().add(2 * i).cast(), out) };
        i += 32;
    }

    if i < n {
        unpack_nibbles_scalar(&src[i..], &mut dst[2 * i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_nibbles_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;

    let n = src.len();
    let mask_lo = _mm256_set1_epi16(0x000F);
    let mask_hi = _mm256_set1_epi16(0x0F00);
    let mut i = 0usize;

    while i + 16 <= n {
        let v = unsafe { _mm_loadu_si128(src.as_ptr().add(i).cast()) };
        let w = _mm256_cvtepu8_epi16(v);
        let lo = _mm256_and_si256(w, mask_lo);
        let hi = _mm256_and_si256(_mm256_slli_epi16::<4>(w), mask_hi);
        let out = _mm256_or_si256(lo, hi);
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().add(2 * i).cast(), out) };
        i += 16;
    }

    if i < n {
        unpack_nibbles_scalar(&src[i..], &mut dst[2 * i..]);
    }
}

/// Find the 3 nearest 3D integer lattice sites to `(x, y, z)` by exact squared Euclidean
/// distance (`dx^2 + dy^2 + dz^2`), returning `[(dist_sq, site_idx); 3]` sorted in ascending
/// distance order with strict lowest-`site_idx` tie-breaking.
///
/// Unused slots (when `px.len() < 3`) are returned as `(i32::MAX, usize::MAX)`.
///
/// Assumes squared distances fit in signed `i32` (i.e. `|dx|, |dy|, |dz| <= 26_754`, which
/// holds with ~1000× headroom for Minecraft aquifer Voronoi cells and local 3D grids).
///
/// Dispatches to **AVX-512F (16 sites/ZMM) → AVX2 (8 sites/YMM) → Scalar**.
///
/// # Panics
/// Panics if `px`, `py`, and `pz` do not have equal lengths.
///
/// # Example
/// ```
/// use mouklib::voxel::voronoi_3d_nearest3;
///
/// let px = [10, 2, 0, -5, 20];
/// let py = [0, 2, 0, 0, 0];
/// let pz = [0, 0, 1, 0, 0];
/// let top3 = voronoi_3d_nearest3(0, 0, 0, &px, &py, &pz);
/// assert_eq!(top3, [(1, 2), (8, 1), (25, 3)]);
/// ```
#[inline]
#[must_use]
pub fn voronoi_3d_nearest3(
    x: i32,
    y: i32,
    z: i32,
    px: &[i32],
    py: &[i32],
    pz: &[i32],
) -> [(i32, usize); 3] {
    let n = px.len();
    assert_eq!(py.len(), n, "py length mismatch");
    assert_eq!(pz.len(), n, "pz length mismatch");
    if n == 0 {
        return [(i32::MAX, usize::MAX); 3];
    }

    #[cfg(target_arch = "x86_64")]
    {
        if n >= 8 && std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { voronoi_3d_nearest3_avx512(x, y, z, px, py, pz) };
        }
        if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { voronoi_3d_nearest3_avx2(x, y, z, px, py, pz) };
        }
    }
    voronoi_3d_nearest3_scalar(x, y, z, px, py, pz)
}

#[inline(always)]
fn insert_top3(top: &mut [(i32, usize); 3], dist: i32, idx: usize) {
    // Strict `<` guarantees ties always prefer the smaller (earlier) `site_idx`.
    if dist < top[2].0 {
        if dist < top[0].0 {
            top[2] = top[1];
            top[1] = top[0];
            top[0] = (dist, idx);
        } else if dist < top[1].0 {
            top[2] = top[1];
            top[1] = (dist, idx);
        } else {
            top[2] = (dist, idx);
        }
    }
}

#[inline]
fn voronoi_3d_nearest3_scalar(
    x: i32,
    y: i32,
    z: i32,
    px: &[i32],
    py: &[i32],
    pz: &[i32],
) -> [(i32, usize); 3] {
    let mut top = [(i32::MAX, usize::MAX); 3];
    for i in 0..px.len() {
        let dx = px[i] - x;
        let dy = py[i] - y;
        let dz = pz[i] - z;
        let d = dx * dx + dy * dy + dz * dz;
        insert_top3(&mut top, d, i);
    }
    top
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn voronoi_3d_nearest3_avx512(
    x: i32,
    y: i32,
    z: i32,
    px: &[i32],
    py: &[i32],
    pz: &[i32],
) -> [(i32, usize); 3] {
    use std::arch::x86_64::*;

    let n = px.len();
    let vx = _mm512_set1_epi32(x);
    let vy = _mm512_set1_epi32(y);
    let vz = _mm512_set1_epi32(z);
    let vmax = _mm512_set1_epi32(i32::MAX);

    // Fast path for `n <= 16` (e.g. Minecraft's 12 aquifer Voronoi sites!):
    // Single ZMM distance calculation + branchless 4-lane vertical sorting network +
    // 9-op sorted-triple XMM merge (zero branches, zero serial reduce_min chains!).
    if n <= 16 {
        let kmask: u16 = if n == 16 { u16::MAX } else { (1u16 << n) - 1 };
        let sx = unsafe { _mm512_maskz_loadu_epi32(kmask, px.as_ptr()) };
        let sy = unsafe { _mm512_maskz_loadu_epi32(kmask, py.as_ptr()) };
        let sz = unsafe { _mm512_maskz_loadu_epi32(kmask, pz.as_ptr()) };
        let dx = _mm512_sub_epi32(sx, vx);
        let dy = _mm512_sub_epi32(sy, vy);
        let dz = _mm512_sub_epi32(sz, vz);
        let raw_d = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(dx, dx), _mm512_mullo_epi32(dy, dy)),
            _mm512_mullo_epi32(dz, dz),
        );

        // When every valid distance < 2^27 - 1 (~134M), pack `(dist << 4) | idx` into one signed
        // i32 strictly < i32::MAX so lowest-index tie-breaking is baked into the low 4 bits!
        let limit = _mm512_set1_epi32((1 << 27) - 1);
        if _mm512_mask_cmpge_epu32_mask(kmask, raw_d, limit) == 0 {
            let idxs = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            let packed = _mm512_or_si512(_mm512_slli_epi32::<4>(raw_d), idxs);
            let vkey = _mm512_mask_mov_epi32(vmax, kmask, packed);

            // Split into 4-lane XMM columns: a = [0..4], b = [4..8], c = [8..12], d = [12..16].
            let a = _mm512_castsi512_si128(vkey);
            let b = _mm512_extracti32x4_epi32::<1>(vkey);
            let c = _mm512_extracti32x4_epi32::<2>(vkey);

            // 3-element vertical sorting network across 4 parallel lanes -> r1 <= r2 <= r3.
            let lo1 = _mm_min_epi32(a, b);
            let hi1 = _mm_max_epi32(a, b);
            let mid_tmp = _mm_min_epi32(hi1, c);
            let mut r3 = _mm_max_epi32(hi1, c);
            let mut r1 = _mm_min_epi32(lo1, mid_tmp);
            let mut r2 = _mm_max_epi32(lo1, mid_tmp);

            // Fold lanes 12..16 if present (`n > 12`).
            if n > 12 {
                let d = _mm512_extracti32x4_epi32::<3>(vkey);
                let nr1 = _mm_min_epi32(r1, d);
                let sp1 = _mm_max_epi32(r1, d);
                let nr2 = _mm_min_epi32(r2, sp1);
                let sp2 = _mm_max_epi32(r2, sp1);
                r3 = _mm_min_epi32(r3, sp2);
                r1 = nr1;
                r2 = nr2;
            }

            // 9-op branchless merge of two sorted 3-tuples (a1<=a2<=a3) and (b1<=b2<=b3) -> top-3!
            let merge_top3 = |a1: __m128i,
                              a2: __m128i,
                              a3: __m128i,
                              b1: __m128i,
                              b2: __m128i,
                              b3: __m128i|
             -> (__m128i, __m128i, __m128i) {
                let t1 = _mm_min_epi32(a1, b1);
                let s1 = _mm_max_epi32(a1, b1);
                let t2 = _mm_min_epi32(a2, s1);
                let s2 = _mm_max_epi32(a2, s1);
                let t3 = _mm_min_epi32(a3, s2);

                let u2 = _mm_min_epi32(t2, b2);
                let s3 = _mm_max_epi32(t2, b2);
                let u3 = _mm_min_epi32(t3, s3);

                let v3 = _mm_min_epi32(u3, b3);
                (t1, u2, v3)
            };

            // Fold 4 columns -> 2 columns: merge lanes (0,1) with (2,3).
            let (m1, m2, m3) = merge_top3(
                r1,
                r2,
                r3,
                _mm_shuffle_epi32::<0x0E>(r1), // [2, 3, _, _]
                _mm_shuffle_epi32::<0x0E>(r2),
                _mm_shuffle_epi32::<0x0E>(r3),
            );
            // Fold 2 columns -> 1 column: merge lane 0 with lane 1.
            let (f1, f2, f3) = merge_top3(
                m1,
                m2,
                m3,
                _mm_shuffle_epi32::<0x01>(m1), // [1, _, _, _]
                _mm_shuffle_epi32::<0x01>(m2),
                _mm_shuffle_epi32::<0x01>(m3),
            );

            let unpack = |k: i32| -> (i32, usize) {
                if k == i32::MAX {
                    (i32::MAX, usize::MAX)
                } else {
                    (k >> 4, (k & 15) as usize)
                }
            };
            return [
                unpack(_mm_cvtsi128_si32(f1)),
                unpack(_mm_cvtsi128_si32(f2)),
                unpack(_mm_cvtsi128_si32(f3)),
            ];
        }

        // Overflow-safe fallback for distances >= 2^27
        let mut vdist = _mm512_mask_mov_epi32(vmax, kmask, raw_d);
        let mut top = [(i32::MAX, usize::MAX); 3];
        let mut active = kmask;
        for slot in &mut top {
            if active == 0 {
                break;
            }
            let min_d = _mm512_reduce_min_epi32(vdist);
            let eq = _mm512_cmpeq_epi32_mask(vdist, _mm512_set1_epi32(min_d)) & active;
            let idx = eq.trailing_zeros() as usize;
            *slot = (min_d, idx);
            let clear = 1u16 << idx;
            active &= !clear;
            vdist = _mm512_mask_mov_epi32(vdist, clear, vmax);
        }
        return top;
    }

    // General `n > 16`: 16-wide SIMD distance + whole-block `d < top[2]` pruning!
    let mut top = [(i32::MAX, usize::MAX); 3];
    let mut i = 0usize;
    while i < n {
        let rem = (n - i).min(16);
        let kmask: u16 = if rem == 16 {
            u16::MAX
        } else {
            (1u16 << rem) - 1
        };
        let sx = unsafe { _mm512_maskz_loadu_epi32(kmask, px.as_ptr().add(i)) };
        let sy = unsafe { _mm512_maskz_loadu_epi32(kmask, py.as_ptr().add(i)) };
        let sz = unsafe { _mm512_maskz_loadu_epi32(kmask, pz.as_ptr().add(i)) };
        let dx = _mm512_sub_epi32(sx, vx);
        let dy = _mm512_sub_epi32(sy, vy);
        let dz = _mm512_sub_epi32(sz, vz);
        let vdist = _mm512_add_epi32(
            _mm512_add_epi32(_mm512_mullo_epi32(dx, dx), _mm512_mullo_epi32(dy, dy)),
            _mm512_mullo_epi32(dz, dz),
        );
        let vthresh = _mm512_set1_epi32(top[2].0);
        let mut hit = _mm512_cmpgt_epi32_mask(vthresh, vdist) & kmask;
        if hit != 0 {
            let mut dists = [0i32; 16];
            unsafe { _mm512_storeu_si512(dists.as_mut_ptr().cast(), vdist) };
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                insert_top3(&mut top, dists[lane], i + lane);
            }
        }
        i += 16;
    }
    top
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn voronoi_3d_nearest3_avx2(
    x: i32,
    y: i32,
    z: i32,
    px: &[i32],
    py: &[i32],
    pz: &[i32],
) -> [(i32, usize); 3] {
    use std::arch::x86_64::*;

    let n = px.len();
    let vx = _mm256_set1_epi32(x);
    let vy = _mm256_set1_epi32(y);
    let vz = _mm256_set1_epi32(z);
    let mut top = [(i32::MAX, usize::MAX); 3];
    let mut i = 0usize;

    while i + 8 <= n {
        let sx = unsafe { _mm256_loadu_si256(px.as_ptr().add(i).cast()) };
        let sy = unsafe { _mm256_loadu_si256(py.as_ptr().add(i).cast()) };
        let sz = unsafe { _mm256_loadu_si256(pz.as_ptr().add(i).cast()) };
        let dx = _mm256_sub_epi32(sx, vx);
        let dy = _mm256_sub_epi32(sy, vy);
        let dz = _mm256_sub_epi32(sz, vz);
        let vdist = _mm256_add_epi32(
            _mm256_add_epi32(_mm256_mullo_epi32(dx, dx), _mm256_mullo_epi32(dy, dy)),
            _mm256_mullo_epi32(dz, dz),
        );
        let vthresh = _mm256_set1_epi32(top[2].0);
        let cmp = _mm256_cmpgt_epi32(vthresh, vdist);
        let mut hit = _mm256_movemask_ps(_mm256_castsi256_ps(cmp)) as u32;
        if hit != 0 {
            let mut dists = [0i32; 8];
            unsafe { _mm256_storeu_si256(dists.as_mut_ptr().cast(), vdist) };
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                insert_top3(&mut top, dists[lane], i + lane);
            }
        }
        i += 8;
    }

    while i < n {
        let dx = px[i] - x;
        let dy = py[i] - y;
        let dz = pz[i] - z;
        insert_top3(&mut top, dx * dx + dy * dy + dz * dz, i);
        i += 1;
    }
    top
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxel_all_kernels_exact() {
        // Test unaligned lengths across scalar, AVX2, and AVX-512BW boundaries.
        for &n in &[0usize, 1, 15, 31, 32, 33, 63, 64, 65, 130, 544] {
            let damp: Vec<u8> = (0..n)
                .map(|i| match (i * 37 + 13) % 19 {
                    0..=11 => 0,
                    12..=14 => 1,
                    15..=16 => 3,
                    _ => 15,
                })
                .collect();
            let init_lvl: Vec<u8> = (0..n).map(|i| if i % 11 == 0 { 0 } else { 15 }).collect();

            let mut sky_got = vec![0xA5u8; n];
            let mut lvl_got = init_lvl.clone();
            let mut flr_got = vec![999u16; n];
            let alive_got = sky_sweep_row_u8(&damp, &mut sky_got, &mut lvl_got, &mut flr_got, 77);

            let mut sky_exp = vec![0xA5u8; n];
            let mut lvl_exp = init_lvl.clone();
            let mut flr_exp = vec![999u16; n];
            let alive_exp =
                sky_sweep_row_scalar(&damp, &mut sky_exp, &mut lvl_exp, &mut flr_exp, 77);

            assert_eq!(alive_got, alive_exp, "alive mismatch n={n}");
            assert_eq!(sky_got, sky_exp, "sky mismatch n={n}");
            assert_eq!(lvl_got, lvl_exp, "lvl mismatch n={n}");
            assert_eq!(flr_got, flr_exp, "flr mismatch n={n}");

            // Boundary mask
            let cur_sky: Vec<u8> = (0..n).map(|i| ((i * 7) % 16) as u8).collect();
            let prev_s: Vec<u8> = (0..n).map(|i| ((i * 11 + 3) % 16) as u8).collect();
            let next_s: Vec<u8> = (0..n).map(|i| ((i * 13 + 5) % 16) as u8).collect();
            let mut b_got = Vec::new();
            let mut b_exp = Vec::new();
            collect_sky_boundary_x(
                &cur_sky,
                &damp,
                Some((&prev_s, &damp)),
                Some((&next_s, &damp)),
                &mut b_got,
            );
            collect_sky_boundary_scalar_range(
                &cur_sky,
                &damp,
                Some((&prev_s, &damp)),
                Some((&next_s, &damp)),
                0,
                n,
                &mut b_exp,
            );
            assert_eq!(b_got, b_exp, "boundary mismatch n={n}");

            // Nibble pack + unpack round-trip
            let even_n = n & !1;
            let src_nib: Vec<u8> = (0..even_n).map(|i| ((i * 5 + 3) & 0x0F) as u8).collect();
            let mut packed_got = vec![0u8; even_n / 2];
            let mut packed_exp = vec![0u8; even_n / 2];
            let nz_got = pack_nibbles_u8(&src_nib, &mut packed_got);
            let nz_exp = pack_nibbles_scalar(&src_nib, &mut packed_exp);
            assert_eq!(nz_got, nz_exp);
            assert_eq!(packed_got, packed_exp);

            let mut unpacked = vec![0xFFu8; even_n];
            unpack_nibbles_u8(&packed_got, &mut unpacked);
            assert_eq!(unpacked, src_nib);
        }

        // 16×16×16 strided section packer exactness (including all-zero check)
        let stride_z = 48usize;
        let stride_y = stride_z * 48;
        let mut grid = vec![0u8; stride_y * 20];
        let base = 2 * stride_y + 7 * stride_z + 13;
        for ly in 0..16 {
            for lz in 0..16 {
                for lx in 0..16 {
                    grid[base + ly * stride_y + lz * stride_z + lx] =
                        (((ly * 7 + lz * 5 + lx * 3) & 0x0F) | 0xA0) as u8;
                }
            }
        }
        let mut sec_got = [0u8; 2048];
        let mut sec_exp = [0u8; 2048];
        assert!(pack_nibbles_section_16x16x16(
            &grid,
            base,
            stride_z,
            stride_y,
            &mut sec_got
        ));
        assert!(pack_nibbles_section_scalar(
            &grid,
            base,
            stride_z,
            stride_y,
            &mut sec_exp
        ));
        assert_eq!(sec_got, sec_exp);
        grid.fill(0xF0);
        assert!(!pack_nibbles_section_16x16x16(
            &grid,
            base,
            stride_z,
            stride_y,
            &mut sec_got
        ));
        assert!(sec_got.iter().all(|&b| b == 0));

        // Voronoi top-3 exactness including ties across n = 1..=65
        for &n in &[1usize, 2, 3, 7, 8, 12, 16, 17, 33, 65] {
            let px: Vec<i32> = (0..n).map(|i| ((i as i32 * 17) % 23) - 11).collect();
            let py: Vec<i32> = (0..n).map(|i| ((i as i32 * 13) % 19) - 9).collect();
            let pz: Vec<i32> = (0..n).map(|i| ((i as i32 * 7) % 17) - 8).collect();
            let got = voronoi_3d_nearest3(1, -2, 3, &px, &py, &pz);
            let exp = voronoi_3d_nearest3_scalar(1, -2, 3, &px, &py, &pz);
            assert_eq!(got, exp, "voronoi mismatch n={n}");
        }
    }
}
