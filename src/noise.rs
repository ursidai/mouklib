//! **0-ULP Bit-Exact Runtime-Dispatched SIMD Gradient Noise** (AVX-512 VBMI / AVX-512F /
//! AVX2 / Scalar) and **SIMD Cubic-Spline Interval Search**.
//!
//! Designed for deterministic procedural terrain generators and simulations (such as
//! Vanilla-compliant Minecraft 26.3 worldgen) that require **0-ULP IEEE-754 bit-identity**
//! across `x86-64` and `AArch64` while keeping caller crates `#![forbid(unsafe_code)]` and
//! portable across target CPUs.
//!
//! # Key Micro-Architectural Tricks
//! - **Strict non-FMA IEEE-754:** All SIMD paths explicitly emit separate `mul` + `add` /
//!   `sub` instructions (never fused multiply-add contraction), guaranteeing 100% bit-exact
//!   `f32::to_bits()` agreement with scalar Java/Rust arithmetic across architectures.
//! - **In-register 256-byte permutation table (AVX-512 VBMI):** On Zen 4/5 and Ice Lake+,
//!   four 512-bit ZMM registers hold the entire 256-byte permutation table (`perms[0..256]`).
//!   Packing all 4 lattice corners × 16 lanes = **64 bytes into one ZMM register** looks up
//!   64 arbitrary permutation entries in just **4 register instructions** (`vpermi2b` × 2 +
//!   `vpmovb2m` + `vpblendmb`) — **zero memory loads and zero gather stalls** even on
//!   high-frequency multi-cell octaves!
//! - **1-instruction ZMM gradient LUT (`vpermps`):** All 16 standard Perlin gradient
//!   components (`GRAD_X` and hoisted `yz00..yz11`) fit in a single 512-bit ZMM register,
//!   replacing 128 scalar LUT loads per 16 samples with 8 register permutes.
//! - **Y-Sheet Register Pinning (`add_sheet_x16_y`):** Hoists `t0..t3`, `fx`, `smoothstep(fx)`,
//!   and X-permutation bytes once across an entire vertical Y column (`96+` rows).
//!
//! # Where to Use What
//! | Item | Best For | Avoid When |
//! |---|---|---|
//! | [`PerlinLayer::sample_strip_x16`] / [`PerlinOctaveStack::sample_3d_x16`] | Uniform-step X strips (density lattices, 2D climate maps, terrain fill) — 16 lanes in 1 ZMM | Single isolated point lookups (use [`PerlinLayer::sample_3d`]) |
//! | [`PerlinLayer::add_sheet_x16_y`] / [`PerlinOctaveStack::sample_3d_sheet_x16_y`] | 3D density columns / chunks (amortizes X/Z math & keeps `perms` in ZMM across all Y rows) | Single-Y 2D noise (use `sample_2d_x16`) |
//! | [`PerlinLayer::sample_pts_xz_x16`] | Warped / shifted `(x[i], z[i])` coordinates sharing constant `y` | Uniform X steps (use `sample_strip_x16`) |
//! | [`spline_find_interval_f32`] / [`spline_find_intervals_x16`] | Branchless piecewise cubic-spline interval lookup (`len <= 64`) | Huge sorted arrays (use [`crate::stree::STreeU32`]) |

/// Full coordinate wrap period (`2^25 = 33,554,432.0`) matching Vanilla 26.3 `GradientNoise.wrap`.
pub const WRAP_PERIOD: f64 = 33_554_432.0;

/// Half-period threshold (`next_down(16,777,216.0)`) below which [`wrap_coord`] is a no-op.
pub const HALF_WRAP_PERIOD: f64 = 16_777_216.0_f64.next_down();

/// Standard 16-entry Perlin gradient X components (`f32`).
pub const GRAD_X: [f32; 16] = [
    1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
];

/// Standard 16-entry Perlin gradient Y components (`f32`).
pub const GRAD_Y: [f32; 16] = [
    1.0, 1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0,
];

/// Standard 16-entry Perlin gradient Z components (`f32`).
pub const GRAD_Z: [f32; 16] = [
    0.0, 0.0, 0.0, 0.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 0.0, 1.0, 0.0, -1.0,
];

/// Exact coordinate wrap matching Vanilla `GradientNoise.wrap(double)`.
#[inline(always)]
#[must_use]
pub fn wrap_coord(value: f64) -> f64 {
    if (-HALF_WRAP_PERIOD..HALF_WRAP_PERIOD).contains(&value) {
        return value;
    }
    value - (value / WRAP_PERIOD + 0.5).floor() * WRAP_PERIOD
}

#[inline(always)]
fn floor_f64(v: f64) -> i32 {
    v.floor() as i32
}

#[inline(always)]
fn smoothstep_f32(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp_f32(t: f32, a: f32, b: f32) -> f32 {
    a + t * (b - a)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn lerp3_f32(
    u: f32,
    v: f32,
    w: f32,
    c000: f32,
    c100: f32,
    c010: f32,
    c110: f32,
    c001: f32,
    c101: f32,
    c011: f32,
    c111: f32,
) -> f32 {
    let x00 = lerp_f32(u, c000, c100);
    let x10 = lerp_f32(u, c010, c110);
    let x01 = lerp_f32(u, c001, c101);
    let x11 = lerp_f32(u, c011, c111);
    let y0 = lerp_f32(v, x00, x10);
    let y1 = lerp_f32(v, x01, x11);
    lerp_f32(w, y0, y1)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn yz_table(fy: f32, fz: f32) -> [f32; 16] {
    let mut t = [0.0_f32; 16];
    let mut h = 0;
    while h < 16 {
        t[h] = GRAD_Y[h] * fy + GRAD_Z[h] * fz;
        h += 1;
    }
    t
}

/// 64-byte aligned single-octave 3D Perlin noise layer with runtime-dispatched
/// **AVX-512 VBMI → AVX-512F → AVX2 → Scalar** kernels.
///
/// Construct directly from any 256-byte permutation table and `(offset_x, offset_y, offset_z)`.
/// All SIMD entry points guarantee **0-ULP bit-identity** with [`Self::sample_3d`].
///
/// # Where It Shines
/// - **High-frequency multi-cell strips (`dx * x_freq >= 0.25`):** AVX-512 VBMI evaluates
///   all 16 lanes in registers using 4 ZMM permutation tables (`vpermi2b`) and 1-instruction
///   `vpermps` gradient lookups — zero memory gathers and zero scalar fallbacks.
/// - **Vertical Y-sheets (`add_sheet_x16_y`):** Pins permutation tables and X-axis math
///   in ZMM registers across an entire 96–384 row chunk column.
///
/// # Example
/// ```
/// use mouklib::noise::PerlinLayer;
///
/// let mut perms = [0u8; 256];
/// for i in 0..256 {
///     perms[i] = ((i * 73 + 19) & 255) as u8;
/// }
/// let layer = PerlinLayer::new(perms, 12.34, 56.78, 90.12);
///
/// let strip = layer.sample_strip_x16(-10.0, 0.75, 1.0, 3.25, -7.5);
/// for (i, &v) in strip.iter().enumerate() {
///     let expected = layer.sample_3d(-10.0 + 0.75 * (i as f64), 3.25, -7.5);
///     assert_eq!(v.to_bits(), expected.to_bits(), "0-ULP mismatch at lane {i}");
/// }
/// ```
#[repr(align(64))]
#[derive(Clone, Debug)]
pub struct PerlinLayer {
    perms: [u8; 256],
    perms_512: [u8; 512],
    #[cfg(target_arch = "x86_64")]
    perms_u32: [u32; 512],
    offset_x: f64,
    offset_y: f64,
    offset_z: f64,
}

impl PerlinLayer {
    /// Create a [`PerlinLayer`] from a 256-byte permutation table and origin offsets.
    #[must_use]
    pub fn new(perms: [u8; 256], offset_x: f64, offset_y: f64, offset_z: f64) -> Self {
        let mut perms_512 = [0u8; 512];
        perms_512[..256].copy_from_slice(&perms);
        perms_512[256..].copy_from_slice(&perms);
        #[cfg(target_arch = "x86_64")]
        let perms_u32 = {
            let mut tbl = [0u32; 512];
            for i in 0..512 {
                tbl[i] = u32::from(perms_512[i]);
            }
            tbl
        };
        Self {
            perms,
            perms_512,
            #[cfg(target_arch = "x86_64")]
            perms_u32,
            offset_x,
            offset_y,
            offset_z,
        }
    }

    /// Borrow the underlying 256-byte permutation table.
    #[inline]
    #[must_use]
    pub const fn perms(&self) -> &[u8; 256] {
        &self.perms
    }

    /// Return the `(offset_x, offset_y, offset_z)` origin offsets.
    #[inline]
    #[must_use]
    pub const fn offsets(&self) -> (f64, f64, f64) {
        (self.offset_x, self.offset_y, self.offset_z)
    }

    /// Canonical 0-ULP scalar 3D Perlin sample matching Vanilla `PerlinNoise.get(x, y, z)`.
    #[inline]
    #[must_use]
    pub fn sample_3d(&self, x: f64, y: f64, z: f64) -> f32 {
        let x1 = wrap_coord(x) + self.offset_x;
        let y1 = wrap_coord(y) + self.offset_y;
        let z1 = wrap_coord(z) + self.offset_z;

        let ix = floor_f64(x1);
        let iy = floor_f64(y1);
        let iz = floor_f64(z1);

        let fx = (x1 - ix as f64) as f32;
        let fy = (y1 - iy as f64) as f32;
        let fz = (z1 - iz as f64) as f32;

        self.sample_scalar_core(ix, iy, iz, fx, fy, fz, fy)
    }

    /// Canonical scalar 2D Perlin sample (`y = 0.0`).
    #[inline]
    #[must_use]
    pub fn sample_2d(&self, x: f64, z: f64) -> f32 {
        self.sample_3d(wrap_coord(x), 0.0, wrap_coord(z))
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn sample_scalar_core(
        &self,
        ix: i32,
        iy: i32,
        iz: i32,
        fx: f32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> f32 {
        let p = &self.perms_512;
        let ix_m = (ix & 255) as usize;
        let iy_m = (iy & 255) as usize;
        let iz_m = (iz & 255) as usize;

        let px0 = p[ix_m] as usize;
        let px1 = p[ix_m + 1] as usize;
        let p00 = p[px0 + iy_m] as usize;
        let p01 = p[px0 + iy_m + 1] as usize;
        let p10 = p[px1 + iy_m] as usize;
        let p11 = p[px1 + iy_m + 1] as usize;

        let fx1 = fx - 1.0;
        let fy1 = fy_grad - 1.0;
        let fz1 = fz - 1.0;

        let dot = |h: u8, dx: f32, dy: f32, dz: f32| -> f32 {
            let idx = (h & 15) as usize;
            GRAD_X[idx] * dx + (GRAD_Y[idx] * dy + GRAD_Z[idx] * dz)
        };

        let d000 = dot(p[p00 + iz_m], fx, fy_grad, fz);
        let d100 = dot(p[p10 + iz_m], fx1, fy_grad, fz);
        let d010 = dot(p[p01 + iz_m], fx, fy1, fz);
        let d110 = dot(p[p11 + iz_m], fx1, fy1, fz);
        let d001 = dot(p[p00 + iz_m + 1], fx, fy_grad, fz1);
        let d101 = dot(p[p10 + iz_m + 1], fx1, fy_grad, fz1);
        let d011 = dot(p[p01 + iz_m + 1], fx, fy1, fz1);
        let d111 = dot(p[p11 + iz_m + 1], fx1, fy1, fz1);

        let u = smoothstep_f32(fx);
        let v = smoothstep_f32(fy_fade);
        let w = smoothstep_f32(fz);
        lerp3_f32(u, v, w, d000, d100, d010, d110, d001, d101, d011, d111)
    }

    /// Evaluate 16 contiguous X samples `((x0 + dx * i) * x_freq, y_scaled, z_scaled)`
    /// for `i in 0..16`, bit-identically (0 ULP) to calling [`Self::sample_3d`].
    ///
    /// Automatically dispatches to **AVX-512 VBMI → AVX-512F → AVX2 → Scalar**.
    #[inline]
    #[must_use]
    pub fn sample_strip_x16(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y_scaled: f64,
        z_scaled: f64,
    ) -> [f32; 16] {
        let y1 = wrap_coord(y_scaled) + self.offset_y;
        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iy = floor_f64(y1);
        let iz = floor_f64(z1);
        let fy = (y1 - iy as f64) as f32;
        let fz = (z1 - iz as f64) as f32;
        self.sample_strip_x16_precomputed(x0, dx, x_freq, iy, iz, fy, fz, fy)
    }

    /// Evaluate 8 contiguous X samples `((x0 + dx * i) * x_freq, y_scaled, z_scaled)`
    /// for `i in 0..8` with 0-ULP bit-identity.
    ///
    /// Automatically dispatches to **AVX-512 VBMI → AVX2 → Scalar**.
    #[inline]
    #[must_use]
    pub fn sample_strip_x8(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y_scaled: f64,
        z_scaled: f64,
    ) -> [f32; 8] {
        let y1 = wrap_coord(y_scaled) + self.offset_y;
        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iy = floor_f64(y1);
        let iz = floor_f64(z1);
        let fy = (y1 - iy as f64) as f32;
        let fz = (z1 - iz as f64) as f32;
        self.sample_strip_x8_precomputed(x0, dx, x_freq, iy, iz, fy, fz, fy)
    }

    /// Evaluate 8 contiguous X samples using precomputed `(iy, iz, fy_grad, fz, fy_fade)`
    /// (supports both standard Perlin and Vanilla `SmearedPerlinNoise`).
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_strip_x8_precomputed(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 8] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return unsafe {
                    self.sample_strip_x8_avx512_vbmi(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe {
                    self.sample_strip_x8_avx2(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
            }
        }
        self.sample_strip_x8_scalar(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
    }

    /// Evaluate 16 contiguous X samples using precomputed integer/fractional `(iy, iz, fy_grad, fz, fy_fade)`.
    ///
    /// Separating `fy_grad` from `fy_fade` supports both standard Perlin (`fy_grad == fy_fade`)
    /// and Vanilla `SmearedPerlinNoise` (where `fy_grad` is quantized before dot products while
    /// `fy_fade` remains smooth).
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn sample_strip_x16_precomputed(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 16] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return unsafe {
                    self.sample_strip_x16_avx512_vbmi(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe {
                    self.sample_strip_x16_avx512f(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                let lo = unsafe {
                    self.sample_strip_x8_avx2(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
                let hi = unsafe {
                    self.sample_strip_x8_avx2(
                        x0 + dx * 8.0,
                        dx,
                        x_freq,
                        iy,
                        iz,
                        fy_grad,
                        fz,
                        fy_fade,
                    )
                };
                let mut out = [0.0_f32; 16];
                out[..8].copy_from_slice(&lo);
                out[8..].copy_from_slice(&hi);
                return out;
            }
        }
        self.sample_strip_x16_scalar(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
    }

    /// Evaluate 16 arbitrary `(xs[i] * freq, y_scaled, zs[i] * freq)` points sharing a
    /// constant `y_scaled` (e.g. shifted climate noises) with 0-ULP bit-identity.
    #[inline]
    #[must_use]
    pub fn sample_pts_xz_x16(
        &self,
        xs: &[f64; 16],
        zs: &[f64; 16],
        freq: f64,
        y_scaled: f64,
    ) -> [f32; 16] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return unsafe { self.sample_pts_xz_x16_avx512_vbmi(xs, zs, freq, y_scaled) };
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { self.sample_pts_xz_x16_avx512f(xs, zs, freq, y_scaled) };
            }
        }
        let mut out = [0.0_f32; 16];
        for i in 0..16 {
            out[i] = self.sample_3d(xs[i] * freq, y_scaled, zs[i] * freq);
        }
        out
    }

    /// Evaluate 8 arbitrary `(xs[i] * freq, y_scaled, zs[i] * freq)` points sharing a
    /// constant `y_scaled` (e.g. shifted 2D/3D climate noises) with 0-ULP bit-identity.
    #[inline]
    #[must_use]
    pub fn sample_pts_xz_x8(
        &self,
        xs: &[f64; 8],
        zs: &[f64; 8],
        freq: f64,
        y_scaled: f64,
    ) -> [f32; 8] {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                return unsafe { self.sample_pts_xz_x8_avx512_vbmi(xs, zs, freq, y_scaled) };
            }
        }
        let mut out = [0.0_f32; 8];
        for i in 0..8 {
            out[i] = self.sample_3d(xs[i] * freq, y_scaled, zs[i] * freq);
        }
        out
    }

    /// Evaluate an `8 × acc.len()` vertical Y-sheet and accumulate `acc[row][lane] += amp * sample`
    /// in strict non-FMA IEEE-754 order.
    ///
    /// On AVX-512 VBMI CPUs, pairs **two Y rows at once into one 16-lane ZMM pass** with
    /// zero memory gathers and zero per-row gradient table builds.
    #[allow(clippy::too_many_arguments)]
    pub fn add_sheet_x8_y(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y0_block: f64,
        dy_block: f64,
        y_scale: f64,
        y_freq: f64,
        z_scaled: f64,
        amp: f32,
        acc: &mut [[f32; 8]],
    ) {
        if acc.is_empty() {
            return;
        }
        let mut rows_buf = [(0usize, 0i32, 0.0_f32, 0.0_f32); 64];
        if acc.len() <= 64 {
            for (row, slot) in rows_buf.iter_mut().enumerate().take(acc.len()) {
                let ny = (y0_block + dy_block * (row as f64)) * y_scale;
                let y1 = wrap_coord(ny * y_freq) + self.offset_y;
                let iy = floor_f64(y1);
                let fy = (y1 - iy as f64) as f32;
                *slot = (row, iy, fy, fy);
            }
            self.add_sheet_x8_y_precomputed(
                x0,
                dx,
                x_freq,
                z_scaled,
                amp,
                &rows_buf[..acc.len()],
                acc,
            );
            return;
        }
        let rows: Vec<(usize, i32, f32, f32)> = (0..acc.len())
            .map(|row| {
                let ny = (y0_block + dy_block * (row as f64)) * y_scale;
                let y1 = wrap_coord(ny * y_freq) + self.offset_y;
                let iy = floor_f64(y1);
                let fy = (y1 - iy as f64) as f32;
                (row, iy, fy, fy)
            })
            .collect();
        self.add_sheet_x8_y_precomputed(x0, dx, x_freq, z_scaled, amp, &rows, acc);
    }

    /// Accumulate `amp * sample(x0 + dx * lane, y_row, z_scaled)` into `acc[row]` for each
    /// precomputed `(row, iy, fy_grad, fy_fade)` entry in `rows` (supporting sparse masks and
    /// Vanilla `SmearedPerlinNoise` Y-quantization!).
    ///
    /// Pairs **two active Y rows per 16-lane AVX-512 VBMI ZMM pass** with `perms` (`t0..t3`)
    /// and `GRAD_{X,Y,Z}` pinned in registers across the entire column.
    #[allow(clippy::too_many_arguments)]
    pub fn add_sheet_x8_y_precomputed(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        z_scaled: f64,
        amp: f32,
        rows: &[(usize, i32, f32, f32)],
        acc: &mut [[f32; 8]],
    ) {
        if rows.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                unsafe {
                    self.add_sheet_x8_y_precomputed_vbmi(x0, dx, x_freq, z_scaled, amp, rows, acc);
                }
                return;
            }
        }
        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iz = floor_f64(z1);
        let fz = (z1 - iz as f64) as f32;
        for &(row, iy, fy_grad, fy_fade) in rows {
            let vals =
                self.sample_strip_x8_precomputed(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade);
            let dst = &mut acc[row];
            for lane in 0..8 {
                dst[lane] += amp * vals[lane];
            }
        }
    }

    /// Evaluate an `16 × acc.len()` vertical Y-sheet at
    /// `((x0 + dx * lane) * x_freq, (y0_block + dy_block * row) * y_scale * y_freq, z_scaled)`
    /// and accumulate `acc[row][lane] += amp * sample` in strict non-FMA IEEE-754 order.
    ///
    /// Pins `perms` (in 4 ZMM registers on AVX-512 VBMI!), `fx`, `smoothstep(fx)`, and
    /// X-permutation lookups across ALL Y rows for maximum chunk-generation throughput.
    #[allow(clippy::too_many_arguments)]
    pub fn add_sheet_x16_y(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y0_block: f64,
        dy_block: f64,
        y_scale: f64,
        y_freq: f64,
        z_scaled: f64,
        amp: f32,
        acc: &mut [[f32; 16]],
    ) {
        if acc.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512vbmi")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512f")
            {
                unsafe {
                    self.add_sheet_x16_y_avx512_vbmi(
                        x0, dx, x_freq, y0_block, dy_block, y_scale, y_freq, z_scaled, amp, acc,
                    );
                }
                return;
            }
            if std::arch::is_x86_feature_detected!("avx512f") {
                unsafe {
                    self.add_sheet_x16_y_avx512f(
                        x0, dx, x_freq, y0_block, dy_block, y_scale, y_freq, z_scaled, amp, acc,
                    );
                }
                return;
            }
        }
        for (row, dst) in acc.iter_mut().enumerate() {
            let ny = (y0_block + dy_block * (row as f64)) * y_scale;
            let vals = self.sample_strip_x16(x0, dx, x_freq, ny * y_freq, z_scaled);
            for lane in 0..16 {
                dst[lane] += amp * vals[lane];
            }
        }
    }

    // ------------------------------------------------------------------------
    // Scalar Fallbacks
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn sample_strip_x8_scalar(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 8] {
        let mut out = [0.0_f32; 8];
        for (lane, slot) in out.iter_mut().enumerate() {
            let x1 = wrap_coord((x0 + dx * (lane as f64)) * x_freq) + self.offset_x;
            let ix = floor_f64(x1);
            let fx = (x1 - ix as f64) as f32;
            *slot = self.sample_scalar_core(ix, iy, iz, fx, fy_grad, fz, fy_fade);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn sample_strip_x16_scalar(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 16] {
        let mut out = [0.0_f32; 16];
        for (lane, slot) in out.iter_mut().enumerate() {
            let x1 = wrap_coord((x0 + dx * (lane as f64)) * x_freq) + self.offset_x;
            let ix = floor_f64(x1);
            let fx = (x1 - ix as f64) as f32;
            *slot = self.sample_scalar_core(ix, iy, iz, fx, fy_grad, fz, fy_fade);
        }
        out
    }

    // ------------------------------------------------------------------------
    // AVX2 8-wide 0-ULP Non-FMA Kernel
    // ------------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_strip_x8_avx2(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 8] {
        use std::arch::x86_64::*;

        let lerp_v8 = |t: __m256, a: __m256, b: __m256| -> __m256 {
            _mm256_add_ps(a, _mm256_mul_ps(t, _mm256_sub_ps(b, a)))
        };

        let smoothstep_v8 = |t: __m256| -> __m256 {
            let t2 = _mm256_mul_ps(t, t);
            let t3 = _mm256_mul_ps(t2, t);
            let inner = _mm256_add_ps(
                _mm256_mul_ps(
                    t,
                    _mm256_sub_ps(_mm256_mul_ps(t, _mm256_set1_ps(6.0)), _mm256_set1_ps(15.0)),
                ),
                _mm256_set1_ps(10.0),
            );
            _mm256_mul_ps(t3, inner)
        };

        let p = &self.perms_512;
        let iy_m = (iy & 255) as usize;
        let iz_m = (iz & 255) as usize;
        let fy1 = fy_grad - 1.0;
        let fz1 = fz - 1.0;
        let v = _mm256_set1_ps(smoothstep_f32(fy_fade));
        let w = _mm256_set1_ps(smoothstep_f32(fz));

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 7.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        if no_wrap {
            let ix0 = floor_f64(x_first + self.offset_x);
            let ix_last = floor_f64(x_last + self.offset_x);
            if ix0 == ix_last {
                let ix_f64 = ix0 as f64;
                let mut fx_arr = [0.0_f32; 8];
                for (lane, slot) in fx_arr.iter_mut().enumerate() {
                    *slot = (((x0 + dx * (lane as f64)) * x_freq + self.offset_x) - ix_f64) as f32;
                }
                let fx0 = unsafe { _mm256_loadu_ps(fx_arr.as_ptr()) };
                let fx1 = _mm256_sub_ps(fx0, _mm256_set1_ps(1.0));
                let u = smoothstep_v8(fx0);

                let ix_m = (ix0 & 255) as usize;
                let px0 = p[ix_m] as usize;
                let px1 = p[ix_m + 1] as usize;
                let p00 = p[px0 + iy_m] as usize;
                let p01 = p[px0 + iy_m + 1] as usize;
                let p10 = p[px1 + iy_m] as usize;
                let p11 = p[px1 + iy_m + 1] as usize;

                let dot_u = |h: u8, fx: __m256, fy: f32, fzv: f32| -> __m256 {
                    let i = (h & 15) as usize;
                    let gx = _mm256_set1_ps(GRAD_X[i]);
                    let yz = _mm256_set1_ps(GRAD_Y[i] * fy + GRAD_Z[i] * fzv);
                    _mm256_add_ps(_mm256_mul_ps(gx, fx), yz)
                };

                let d000 = dot_u(p[p00 + iz_m], fx0, fy_grad, fz);
                let d100 = dot_u(p[p10 + iz_m], fx1, fy_grad, fz);
                let d010 = dot_u(p[p01 + iz_m], fx0, fy1, fz);
                let d110 = dot_u(p[p11 + iz_m], fx1, fy1, fz);
                let d001 = dot_u(p[p00 + iz_m + 1], fx0, fy_grad, fz1);
                let d101 = dot_u(p[p10 + iz_m + 1], fx1, fy_grad, fz1);
                let d011 = dot_u(p[p01 + iz_m + 1], fx0, fy1, fz1);
                let d111 = dot_u(p[p11 + iz_m + 1], fx1, fy1, fz1);

                let x00 = lerp_v8(u, d000, d100);
                let x10 = lerp_v8(u, d010, d110);
                let x01 = lerp_v8(u, d001, d101);
                let x11 = lerp_v8(u, d011, d111);
                let y0 = lerp_v8(v, x00, x10);
                let y1 = lerp_v8(v, x01, x11);
                let res = lerp_v8(w, y0, y1);
                let mut out = [0.0_f32; 8];
                unsafe { _mm256_storeu_ps(out.as_mut_ptr(), res) };
                return out;
            }
        }

        // General multi-cell AVX2 path using hoisted yz tables + vectorized smoothstep/lerp3.
        let yz00 = yz_table(fy_grad, fz);
        let yz10 = yz_table(fy1, fz);
        let yz01 = yz_table(fy_grad, fz1);
        let yz11 = yz_table(fy1, fz1);
        let mut fx_arr = [0.0_f32; 8];
        let mut d000 = [0.0_f32; 8];
        let mut d100 = [0.0_f32; 8];
        let mut d010 = [0.0_f32; 8];
        let mut d110 = [0.0_f32; 8];
        let mut d001 = [0.0_f32; 8];
        let mut d101 = [0.0_f32; 8];
        let mut d011 = [0.0_f32; 8];
        let mut d111 = [0.0_f32; 8];
        let mut prev_ix = i32::MIN;
        let (mut h000, mut h100, mut h010, mut h110) = (0, 0, 0, 0);
        let (mut h001, mut h101, mut h011, mut h111) = (0, 0, 0, 0);

        for lane in 0..8 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            let fx = (x1 - ix as f64) as f32;
            let fx1 = fx - 1.0;
            fx_arr[lane] = fx;
            if ix != prev_ix {
                prev_ix = ix;
                let ix_m = (ix & 255) as usize;
                let px0 = p[ix_m] as usize;
                let px1 = p[ix_m + 1] as usize;
                let p00 = p[px0 + iy_m] as usize;
                let p01 = p[px0 + iy_m + 1] as usize;
                let p10 = p[px1 + iy_m] as usize;
                let p11 = p[px1 + iy_m + 1] as usize;
                h000 = (p[p00 + iz_m] & 15) as usize;
                h100 = (p[p10 + iz_m] & 15) as usize;
                h010 = (p[p01 + iz_m] & 15) as usize;
                h110 = (p[p11 + iz_m] & 15) as usize;
                h001 = (p[p00 + iz_m + 1] & 15) as usize;
                h101 = (p[p10 + iz_m + 1] & 15) as usize;
                h011 = (p[p01 + iz_m + 1] & 15) as usize;
                h111 = (p[p11 + iz_m + 1] & 15) as usize;
            }
            d000[lane] = GRAD_X[h000] * fx + yz00[h000];
            d100[lane] = GRAD_X[h100] * fx1 + yz00[h100];
            d010[lane] = GRAD_X[h010] * fx + yz10[h010];
            d110[lane] = GRAD_X[h110] * fx1 + yz10[h110];
            d001[lane] = GRAD_X[h001] * fx + yz01[h001];
            d101[lane] = GRAD_X[h101] * fx1 + yz01[h101];
            d011[lane] = GRAD_X[h011] * fx + yz11[h011];
            d111[lane] = GRAD_X[h111] * fx1 + yz11[h111];
        }

        let u = unsafe { smoothstep_v8(_mm256_loadu_ps(fx_arr.as_ptr())) };
        let x00 = unsafe {
            lerp_v8(
                u,
                _mm256_loadu_ps(d000.as_ptr()),
                _mm256_loadu_ps(d100.as_ptr()),
            )
        };
        let x10 = unsafe {
            lerp_v8(
                u,
                _mm256_loadu_ps(d010.as_ptr()),
                _mm256_loadu_ps(d110.as_ptr()),
            )
        };
        let x01 = unsafe {
            lerp_v8(
                u,
                _mm256_loadu_ps(d001.as_ptr()),
                _mm256_loadu_ps(d101.as_ptr()),
            )
        };
        let x11 = unsafe {
            lerp_v8(
                u,
                _mm256_loadu_ps(d011.as_ptr()),
                _mm256_loadu_ps(d111.as_ptr()),
            )
        };
        let y0 = lerp_v8(v, x00, x10);
        let y1 = lerp_v8(v, x01, x11);
        let res = lerp_v8(w, y0, y1);
        let mut out = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), res) };
        out
    }

    // ------------------------------------------------------------------------
    // AVX-512F 16-wide 0-ULP Non-FMA Kernel (1-instruction ZMM vpermps LUT!)
    // ------------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_strip_x16_avx512f(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 16] {
        use std::arch::x86_64::*;

        let p = &self.perms_512;
        let iy_m = (iy & 255) as usize;
        let iz_m = (iz & 255) as usize;
        let fy1 = fy_grad - 1.0;
        let fz1 = fz - 1.0;
        let v = _mm512_set1_ps(smoothstep_f32(fy_fade));
        let w = _mm512_set1_ps(smoothstep_f32(fz));

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 15.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        if no_wrap {
            let ix0 = floor_f64(x_first + self.offset_x);
            let ix_last = floor_f64(x_last + self.offset_x);
            if ix0 == ix_last {
                let ix_f64 = ix0 as f64;
                let mut fx_arr = [0.0_f32; 16];
                for (lane, slot) in fx_arr.iter_mut().enumerate() {
                    *slot = (((x0 + dx * (lane as f64)) * x_freq + self.offset_x) - ix_f64) as f32;
                }
                let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
                let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
                let u = unsafe { smoothstep_v16(fx0) };

                let ix_m = (ix0 & 255) as usize;
                let px0 = p[ix_m] as usize;
                let px1 = p[ix_m + 1] as usize;
                let p00 = p[px0 + iy_m] as usize;
                let p01 = p[px0 + iy_m + 1] as usize;
                let p10 = p[px1 + iy_m] as usize;
                let p11 = p[px1 + iy_m + 1] as usize;

                let dot_u = |h: u8, fx: __m512, fy: f32, fzv: f32| -> __m512 {
                    let i = (h & 15) as usize;
                    let gx = _mm512_set1_ps(GRAD_X[i]);
                    let yz = _mm512_set1_ps(GRAD_Y[i] * fy + GRAD_Z[i] * fzv);
                    _mm512_add_ps(_mm512_mul_ps(gx, fx), yz)
                };

                let res = unsafe {
                    lerp3_v16(
                        u,
                        v,
                        w,
                        dot_u(p[p00 + iz_m], fx0, fy_grad, fz),
                        dot_u(p[p10 + iz_m], fx1, fy_grad, fz),
                        dot_u(p[p01 + iz_m], fx0, fy1, fz),
                        dot_u(p[p11 + iz_m], fx1, fy1, fz),
                        dot_u(p[p00 + iz_m + 1], fx0, fy_grad, fz1),
                        dot_u(p[p10 + iz_m + 1], fx1, fy_grad, fz1),
                        dot_u(p[p01 + iz_m + 1], fx0, fy1, fz1),
                        dot_u(p[p11 + iz_m + 1], fx1, fy1, fz1),
                    )
                };
                let mut out = [0.0_f32; 16];
                unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
                return out;
            }
        }

        // General multi-cell AVX-512F path: gather from L1-resident `perms_u32` + 1-instr vpermps LUT!
        let mut ix_arr = [0_i32; 16];
        let mut fx_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            ix_arr[lane] = ix & 255;
            fx_arr[lane] = (x1 - ix as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_arr.as_ptr().cast()) };
        let one = _mm512_set1_epi32(1);
        let mask15 = _mm512_set1_epi32(15);
        let iy_v = _mm512_set1_epi32(iy_m as i32);
        let iy1_v = _mm512_set1_epi32(iy_m as i32 + 1);
        let iz_v = _mm512_set1_epi32(iz_m as i32);
        let iz1_v = _mm512_set1_epi32(iz_m as i32 + 1);
        let base = self.perms_u32.as_ptr().cast::<i32>();

        let px0 = unsafe { _mm512_i32gather_epi32::<4>(ix_v, base) };
        let px1 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(ix_v, one), base) };
        let p00 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy_v), base) };
        let p01 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy1_v), base) };
        let p10 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy_v), base) };
        let p11 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy1_v), base) };

        let h000 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p00, iz_v), base) },
            mask15,
        );
        let h100 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p10, iz_v), base) },
            mask15,
        );
        let h010 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p01, iz_v), base) },
            mask15,
        );
        let h110 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p11, iz_v), base) },
            mask15,
        );
        let h001 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p00, iz1_v), base) },
            mask15,
        );
        let h101 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p10, iz1_v), base) },
            mask15,
        );
        let h011 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p01, iz1_v), base) },
            mask15,
        );
        let h111 = _mm512_and_si512(
            unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p11, iz1_v), base) },
            mask15,
        );

        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
        let yz00 = unsafe { _mm512_loadu_ps(yz_table(fy_grad, fz).as_ptr()) };
        let yz10 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz).as_ptr()) };
        let yz01 = unsafe { _mm512_loadu_ps(yz_table(fy_grad, fz1).as_ptr()) };
        let yz11 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz1).as_ptr()) };

        let dot_lut = |h: __m512i, fx: __m512, yz: __m512| -> __m512 {
            let gx = _mm512_permutexvar_ps(h, gx_lut);
            let yzv = _mm512_permutexvar_ps(h, yz);
            _mm512_add_ps(_mm512_mul_ps(gx, fx), yzv)
        };

        let res = unsafe {
            lerp3_v16(
                u,
                v,
                w,
                dot_lut(h000, fx0, yz00),
                dot_lut(h100, fx1, yz00),
                dot_lut(h010, fx0, yz10),
                dot_lut(h110, fx1, yz10),
                dot_lut(h001, fx0, yz01),
                dot_lut(h101, fx1, yz01),
                dot_lut(h011, fx0, yz11),
                dot_lut(h111, fx1, yz11),
            )
        };
        let mut out = [0.0_f32; 16];
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
        out
    }

    // ------------------------------------------------------------------------
    // AVX-512 VBMI 8-wide Strip, 8-point XZ, and 2-Row-Paired Y-Sheet Kernels
    // ------------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_strip_x8_avx512_vbmi(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 8] {
        use std::arch::x86_64::*;

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 7.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        if no_wrap {
            let ix0 = floor_f64(x_first + self.offset_x);
            let ix_last = floor_f64(x_last + self.offset_x);
            if ix0 == ix_last {
                return unsafe {
                    self.sample_strip_x8_avx2(x0, dx, x_freq, iy, iz, fy_grad, fz, fy_fade)
                };
            }
        }

        let iy_m = (iy & 255) as u8;
        let iz_m = (iz & 255) as u8;
        let fy1 = fy_grad - 1.0;
        let fz1 = fz - 1.0;
        let v = _mm512_set1_ps(smoothstep_f32(fy_fade));
        let w = _mm512_set1_ps(smoothstep_f32(fz));

        let mut ix_bytes = [0u8; 64];
        let mut fx_arr = [0.0_f32; 16];
        for lane in 0..8 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            let ixm = (ix & 255) as u8;
            ix_bytes[lane] = ixm;
            ix_bytes[16 + lane] = ixm.wrapping_add(1);
            fx_arr[lane] = (x1 - ix as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };

        let t0 = unsafe { _mm512_load_si512(self.perms.as_ptr().cast()) };
        let t1 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(64).cast()) };
        let t2 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(128).cast()) };
        let t3 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(192).cast()) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_bytes.as_ptr().cast()) };
        let px_01 = unsafe { perm_lookup_64(ix_v, t0, t1, t2, t3) };
        let px_01_lo = _mm512_castsi512_si256(px_01);
        let px_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_01_lo), px_01_lo);

        let iy_lo = _mm256_set1_epi8(iy_m as i8);
        let iy_hi = _mm256_set1_epi8(iy_m.wrapping_add(1) as i8);
        let iy_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(iy_lo), iy_hi);

        let p_corners = unsafe { perm_lookup_64(_mm512_add_epi8(px_all, iy_all), t0, t1, t2, t3) };
        let mask15 = _mm512_set1_epi8(15);
        let h_z0 = _mm512_and_si512(
            unsafe {
                perm_lookup_64(
                    _mm512_add_epi8(p_corners, _mm512_set1_epi8(iz_m as i8)),
                    t0,
                    t1,
                    t2,
                    t3,
                )
            },
            mask15,
        );
        let h_z1 = _mm512_and_si512(
            unsafe {
                perm_lookup_64(
                    _mm512_add_epi8(p_corners, _mm512_set1_epi8(iz_m.wrapping_add(1) as i8)),
                    t0,
                    t1,
                    t2,
                    t3,
                )
            },
            mask15,
        );

        let res =
            unsafe { eval_corners_vbmi_v16(h_z0, h_z1, fx0, fx1, u, v, w, fy_grad, fy1, fz, fz1) };
        let mut out = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm512_castps512_ps256(res)) };
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    unsafe fn sample_pts_xz_x8_avx512_vbmi(
        &self,
        xs: &[f64; 8],
        zs: &[f64; 8],
        freq: f64,
        y_scaled: f64,
    ) -> [f32; 8] {
        use std::arch::x86_64::*;

        let y1 = wrap_coord(y_scaled) + self.offset_y;
        let iy = floor_f64(y1);
        let iy_m = (iy & 255) as u8;
        let fy = (y1 - iy as f64) as f32;
        let fy1 = fy - 1.0;

        let mut ix_bytes = [0u8; 64];
        let mut iz_bytes = [0u8; 64];
        let mut fx_arr = [0.0_f32; 16];
        let mut fz_arr = [0.0_f32; 16];
        for lane in 0..8 {
            let x1 = wrap_coord(xs[lane] * freq) + self.offset_x;
            let z1 = wrap_coord(zs[lane] * freq) + self.offset_z;
            let ix = floor_f64(x1);
            let iz = floor_f64(z1);
            let ixm = (ix & 255) as u8;
            let izm = (iz & 255) as u8;
            ix_bytes[lane] = ixm;
            ix_bytes[16 + lane] = ixm.wrapping_add(1);
            iz_bytes[lane] = izm;
            iz_bytes[16 + lane] = izm;
            iz_bytes[32 + lane] = izm;
            iz_bytes[48 + lane] = izm;
            fx_arr[lane] = (x1 - ix as f64) as f32;
            fz_arr[lane] = (z1 - iz as f64) as f32;
        }

        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let fz0 = unsafe { _mm512_loadu_ps(fz_arr.as_ptr()) };
        let fz1 = _mm512_sub_ps(fz0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };
        let v = _mm512_set1_ps(smoothstep_f32(fy));
        let w = unsafe { smoothstep_v16(fz0) };

        let t0 = unsafe { _mm512_load_si512(self.perms.as_ptr().cast()) };
        let t1 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(64).cast()) };
        let t2 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(128).cast()) };
        let t3 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(192).cast()) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_bytes.as_ptr().cast()) };
        let px_01 = unsafe { perm_lookup_64(ix_v, t0, t1, t2, t3) };
        let px_01_lo = _mm512_castsi512_si256(px_01);
        let px_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_01_lo), px_01_lo);

        let iy_lo = _mm256_set1_epi8(iy_m as i8);
        let iy_hi = _mm256_set1_epi8(iy_m.wrapping_add(1) as i8);
        let iy_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(iy_lo), iy_hi);

        let p_corners = unsafe { perm_lookup_64(_mm512_add_epi8(px_all, iy_all), t0, t1, t2, t3) };
        let iz_all = unsafe { _mm512_loadu_si512(iz_bytes.as_ptr().cast()) };
        let one_b = _mm512_set1_epi8(1);
        let mask15 = _mm512_set1_epi8(15);

        let h_z0 = _mm512_and_si512(
            unsafe { perm_lookup_64(_mm512_add_epi8(p_corners, iz_all), t0, t1, t2, t3) },
            mask15,
        );
        let h_z1 = _mm512_and_si512(
            unsafe {
                perm_lookup_64(
                    _mm512_add_epi8(p_corners, _mm512_add_epi8(iz_all, one_b)),
                    t0,
                    t1,
                    t2,
                    t3,
                )
            },
            mask15,
        );

        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
        let gz_lut = unsafe { _mm512_loadu_ps(GRAD_Z.as_ptr()) };
        let mut gy0_arr = [0.0_f32; 16];
        let mut gy1_arr = [0.0_f32; 16];
        for i in 0..16 {
            gy0_arr[i] = GRAD_Y[i] * fy;
            gy1_arr[i] = GRAD_Y[i] * fy1;
        }
        let gy0_lut = unsafe { _mm512_loadu_ps(gy0_arr.as_ptr()) };
        let gy1_lut = unsafe { _mm512_loadu_ps(gy1_arr.as_ptr()) };

        let h000 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z0));
        let h100 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z0));
        let h010 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z0));
        let h110 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z0));
        let h001 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z1));
        let h101 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z1));
        let h011 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z1));
        let h111 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z1));

        let dot_xz = |h: __m512i, fx: __m512, gy_lut: __m512, fz: __m512| -> __m512 {
            let gx = _mm512_permutexvar_ps(h, gx_lut);
            let gy_y = _mm512_permutexvar_ps(h, gy_lut);
            let gz = _mm512_permutexvar_ps(h, gz_lut);
            _mm512_add_ps(
                _mm512_mul_ps(gx, fx),
                _mm512_add_ps(gy_y, _mm512_mul_ps(gz, fz)),
            )
        };

        let res = unsafe {
            lerp3_v16(
                u,
                v,
                w,
                dot_xz(h000, fx0, gy0_lut, fz0),
                dot_xz(h100, fx1, gy0_lut, fz0),
                dot_xz(h010, fx0, gy1_lut, fz0),
                dot_xz(h110, fx1, gy1_lut, fz0),
                dot_xz(h001, fx0, gy0_lut, fz1),
                dot_xz(h101, fx1, gy0_lut, fz1),
                dot_xz(h011, fx0, gy1_lut, fz1),
                dot_xz(h111, fx1, gy1_lut, fz1),
            )
        };
        let mut out = [0.0_f32; 8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), _mm512_castps512_ps256(res)) };
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_sheet_x8_y_precomputed_vbmi(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        z_scaled: f64,
        amp: f32,
        rows: &[(usize, i32, f32, f32)],
        acc: &mut [[f32; 8]],
    ) {
        use std::arch::x86_64::*;

        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iz = floor_f64(z1);
        let iz_m = (iz & 255) as u8;
        let fz = (z1 - iz as f64) as f32;
        let fz1 = fz - 1.0;
        let w = _mm512_set1_ps(smoothstep_f32(fz));
        let vamp = _mm512_set1_ps(amp);
        let one_f = _mm512_set1_ps(1.0);

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 7.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        // Hoist X coordinates & duplicate into both halves [0..8, 0..8] of ZMM!
        let mut fx_arr = [0.0_f32; 16];
        let mut ix_bytes = [0u8; 64];
        let mut same_cell = false;
        let mut single_ix = 0i32;

        if no_wrap {
            let ix0 = floor_f64(x_first + self.offset_x);
            let ix_last = floor_f64(x_last + self.offset_x);
            if ix0 == ix_last {
                same_cell = true;
                single_ix = ix0;
                let ix_f64 = ix0 as f64;
                for lane in 0..8 {
                    let fx = (((x0 + dx * (lane as f64)) * x_freq + self.offset_x) - ix_f64) as f32;
                    fx_arr[lane] = fx;
                    fx_arr[8 + lane] = fx;
                }
            }
        }

        if same_cell {
            // Ultra-fast single-cell Y-sheet: 8 scalar byte lookups per row, 8-lane YMM math!
            let p = &self.perms_512;
            let ix_m = (single_ix & 255) as usize;
            let px0 = p[ix_m] as usize;
            let px1 = p[ix_m + 1] as usize;
            let iz_u = iz_m as usize;
            let fx0_8 = unsafe { _mm256_loadu_ps(fx_arr.as_ptr()) };
            let fx1_8 = _mm256_sub_ps(fx0_8, _mm256_set1_ps(1.0));
            let u_8 =
                _mm512_castps512_ps256(unsafe { smoothstep_v16(_mm512_castps256_ps512(fx0_8)) });
            let w_8 = _mm256_set1_ps(smoothstep_f32(fz));
            let amp_8 = _mm256_set1_ps(amp);

            let lerp8 = |t: __m256, a: __m256, b: __m256| -> __m256 {
                _mm256_add_ps(a, _mm256_mul_ps(t, _mm256_sub_ps(b, a)))
            };
            let dot_u8 = |h: u8, fx: __m256, fy: f32, fzv: f32| -> __m256 {
                let i = (h & 15) as usize;
                _mm256_add_ps(
                    _mm256_mul_ps(_mm256_set1_ps(GRAD_X[i]), fx),
                    _mm256_set1_ps(GRAD_Y[i] * fy + GRAD_Z[i] * fzv),
                )
            };

            for &(row, iy, fy_grad, fy_fade) in rows {
                let iy_u = (iy & 255) as usize;
                let fy1 = fy_grad - 1.0;
                let v_8 = _mm256_set1_ps(smoothstep_f32(fy_fade));
                let p00 = p[px0 + iy_u] as usize;
                let p01 = p[px0 + iy_u + 1] as usize;
                let p10 = p[px1 + iy_u] as usize;
                let p11 = p[px1 + iy_u + 1] as usize;

                let x00 = lerp8(
                    u_8,
                    dot_u8(p[p00 + iz_u], fx0_8, fy_grad, fz),
                    dot_u8(p[p10 + iz_u], fx1_8, fy_grad, fz),
                );
                let x10 = lerp8(
                    u_8,
                    dot_u8(p[p01 + iz_u], fx0_8, fy1, fz),
                    dot_u8(p[p11 + iz_u], fx1_8, fy1, fz),
                );
                let x01 = lerp8(
                    u_8,
                    dot_u8(p[p00 + iz_u + 1], fx0_8, fy_grad, fz1),
                    dot_u8(p[p10 + iz_u + 1], fx1_8, fy_grad, fz1),
                );
                let x11 = lerp8(
                    u_8,
                    dot_u8(p[p01 + iz_u + 1], fx0_8, fy1, fz1),
                    dot_u8(p[p11 + iz_u + 1], fx1_8, fy1, fz1),
                );
                let res = lerp8(w_8, lerp8(v_8, x00, x10), lerp8(v_8, x01, x11));
                let dst_ptr = acc[row].as_mut_ptr();
                let cur = unsafe { _mm256_loadu_ps(dst_ptr) };
                unsafe { _mm256_storeu_ps(dst_ptr, _mm256_add_ps(cur, _mm256_mul_ps(amp_8, res))) };
            }
            return;
        }

        // General multi-cell X path: pair TWO active Y rows into ONE 16-lane AVX-512 VBMI pass!
        for lane in 0..8 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            let ixm = (ix & 255) as u8;
            let fx = (x1 - ix as f64) as f32;
            fx_arr[lane] = fx;
            fx_arr[8 + lane] = fx;
            // Pack [ix0 (0..8), ix0 (8..16), ix1 (16..24), ix1 (24..32)]
            ix_bytes[lane] = ixm;
            ix_bytes[8 + lane] = ixm;
            ix_bytes[16 + lane] = ixm.wrapping_add(1);
            ix_bytes[24 + lane] = ixm.wrapping_add(1);
        }

        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, one_f);
        let u = unsafe { smoothstep_v16(fx0) };

        let t0 = unsafe { _mm512_load_si512(self.perms.as_ptr().cast()) };
        let t1 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(64).cast()) };
        let t2 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(128).cast()) };
        let t3 = unsafe { _mm512_load_si512(self.perms.as_ptr().add(192).cast()) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_bytes.as_ptr().cast()) };
        let px_01 = unsafe { perm_lookup_64(ix_v, t0, t1, t2, t3) };
        let px_01_lo = _mm512_castsi512_si256(px_01);
        // [px0_8, px0_8 | px1_8, px1_8 | px0_8, px0_8 | px1_8, px1_8]
        let px_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_01_lo), px_01_lo);

        // Hoist ALL 4 gradient LUTs outside the Y-row loop (zero yz_table builds per row!)
        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
        let gy_lut = unsafe { _mm512_loadu_ps(GRAD_Y.as_ptr()) };
        let mut gz0_arr = [0.0_f32; 16];
        let mut gz1_arr = [0.0_f32; 16];
        for i in 0..16 {
            gz0_arr[i] = GRAD_Z[i] * fz;
            gz1_arr[i] = GRAD_Z[i] * fz1;
        }
        let gz0_lut = unsafe { _mm512_loadu_ps(gz0_arr.as_ptr()) };
        let gz1_lut = unsafe { _mm512_loadu_ps(gz1_arr.as_ptr()) };

        let iz0_v = _mm512_set1_epi8(iz_m as i8);
        let iz1_v = _mm512_set1_epi8(iz_m.wrapping_add(1) as i8);
        let mask15 = _mm512_set1_epi8(15);

        let dot_lut = |h: __m512i, fx: __m512, vy: __m512, gz_z: __m512| -> __m512 {
            let gx = _mm512_permutexvar_ps(h, gx_lut);
            let gy = _mm512_permutexvar_ps(h, gy_lut);
            let gz = _mm512_permutexvar_ps(h, gz_z);
            _mm512_add_ps(
                _mm512_mul_ps(gx, fx),
                _mm512_add_ps(_mm512_mul_ps(gy, vy), gz),
            )
        };

        let mut idx = 0usize;
        let nrows = rows.len();
        while idx < nrows {
            let (r0, iy0, fy0, ffade0) = rows[idx];
            let has_r1 = idx + 1 < nrows;
            let (r1, iy1, fy1, ffade1) = if has_r1 {
                rows[idx + 1]
            } else {
                (r0, iy0, fy0, ffade0)
            };

            let iy0_m = (iy0 & 255) as i8;
            let iy1_m = (iy1 & 255) as i8;
            let iy0_1 = iy0_m.wrapping_add(1);
            let iy1_1 = iy1_m.wrapping_add(1);

            // Build 16-byte [iy0×8, iy1×8] and [iy0+1×8, iy1+1×8], then broadcast across 64B ZMM!
            let pair_lo = _mm_set_epi64x(
                i64::from_ne_bytes([iy1_m as u8; 8]),
                i64::from_ne_bytes([iy0_m as u8; 8]),
            );
            let pair_hi = _mm_set_epi64x(
                i64::from_ne_bytes([iy1_1 as u8; 8]),
                i64::from_ne_bytes([iy0_1 as u8; 8]),
            );
            let lo_256 = _mm256_broadcastsi128_si256(pair_lo);
            let hi_256 = _mm256_broadcastsi128_si256(pair_hi);
            let iy_all = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo_256), hi_256);

            let p_corners =
                unsafe { perm_lookup_64(_mm512_add_epi8(px_all, iy_all), t0, t1, t2, t3) };
            let h_z0 = _mm512_and_si512(
                unsafe { perm_lookup_64(_mm512_add_epi8(p_corners, iz0_v), t0, t1, t2, t3) },
                mask15,
            );
            let h_z1 = _mm512_and_si512(
                unsafe { perm_lookup_64(_mm512_add_epi8(p_corners, iz1_v), t0, t1, t2, t3) },
                mask15,
            );

            let h000 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z0));
            let h100 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z0));
            let h010 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z0));
            let h110 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z0));
            let h001 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z1));
            let h101 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z1));
            let h011 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z1));
            let h111 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z1));

            let vy0 = _mm512_castsi512_ps(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_set1_ps(fy0))),
                _mm256_castps_si256(_mm256_set1_ps(fy1)),
            ));
            let vy1 = _mm512_sub_ps(vy0, one_f);
            let v = _mm512_castsi512_ps(_mm512_inserti64x4::<1>(
                _mm512_castsi256_si512(_mm256_castps_si256(_mm256_set1_ps(smoothstep_f32(ffade0)))),
                _mm256_castps_si256(_mm256_set1_ps(smoothstep_f32(ffade1))),
            ));

            let res = unsafe {
                lerp3_v16(
                    u,
                    v,
                    w,
                    dot_lut(h000, fx0, vy0, gz0_lut),
                    dot_lut(h100, fx1, vy0, gz0_lut),
                    dot_lut(h010, fx0, vy1, gz0_lut),
                    dot_lut(h110, fx1, vy1, gz0_lut),
                    dot_lut(h001, fx0, vy0, gz1_lut),
                    dot_lut(h101, fx1, vy0, gz1_lut),
                    dot_lut(h011, fx0, vy1, gz1_lut),
                    dot_lut(h111, fx1, vy1, gz1_lut),
                )
            };
            let scaled = _mm512_mul_ps(vamp, res);

            let p0 = acc[r0].as_mut_ptr();
            let c0 = unsafe { _mm256_loadu_ps(p0) };
            unsafe { _mm256_storeu_ps(p0, _mm256_add_ps(c0, _mm512_castps512_ps256(scaled))) };

            if has_r1 {
                let p1 = acc[r1].as_mut_ptr();
                let c1 = unsafe { _mm256_loadu_ps(p1) };
                let hi8 = _mm256_castsi256_ps(_mm512_extracti64x4_epi64::<1>(_mm512_castps_si512(
                    scaled,
                )));
                unsafe { _mm256_storeu_ps(p1, _mm256_add_ps(c1, hi8)) };
            }
            idx += 2;
        }
    }

    // ------------------------------------------------------------------------
    // AVX-512 VBMI 16-wide 0-ULP Non-FMA Kernel
    // ZERO MEMORY GATHERS: entire 256-byte perms table lives in 4 ZMM registers!
    // ------------------------------------------------------------------------

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn sample_strip_x16_avx512_vbmi(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        iy: i32,
        iz: i32,
        fy_grad: f32,
        fz: f32,
        fy_fade: f32,
    ) -> [f32; 16] {
        use std::arch::x86_64::*;

        let iy_m = (iy & 255) as u8;
        let iz_m = (iz & 255) as u8;
        let fy1 = fy_grad - 1.0;
        let fz1 = fz - 1.0;
        let v = _mm512_set1_ps(smoothstep_f32(fy_fade));
        let w = _mm512_set1_ps(smoothstep_f32(fz));

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 15.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        if no_wrap {
            let ix0 = floor_f64(x_first + self.offset_x);
            let ix_last = floor_f64(x_last + self.offset_x);
            if ix0 == ix_last {
                // Single-cell ZMM fast path (identical to AVX-512F, zero gathers).
                let ix_f64 = ix0 as f64;
                let mut fx_arr = [0.0_f32; 16];
                for (lane, slot) in fx_arr.iter_mut().enumerate() {
                    *slot = (((x0 + dx * (lane as f64)) * x_freq + self.offset_x) - ix_f64) as f32;
                }
                let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
                let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
                let u = unsafe { smoothstep_v16(fx0) };

                let p = &self.perms_512;
                let ix_m = (ix0 & 255) as usize;
                let px0 = p[ix_m] as usize;
                let px1 = p[ix_m + 1] as usize;
                let p00 = p[px0 + iy_m as usize] as usize;
                let p01 = p[px0 + iy_m as usize + 1] as usize;
                let p10 = p[px1 + iy_m as usize] as usize;
                let p11 = p[px1 + iy_m as usize + 1] as usize;

                let dot_u = |h: u8, fx: __m512, fy: f32, fzv: f32| -> __m512 {
                    let i = (h & 15) as usize;
                    let gx = _mm512_set1_ps(GRAD_X[i]);
                    let yz = _mm512_set1_ps(GRAD_Y[i] * fy + GRAD_Z[i] * fzv);
                    _mm512_add_ps(_mm512_mul_ps(gx, fx), yz)
                };

                let res = unsafe {
                    lerp3_v16(
                        u,
                        v,
                        w,
                        dot_u(p[p00 + iz_m as usize], fx0, fy_grad, fz),
                        dot_u(p[p10 + iz_m as usize], fx1, fy_grad, fz),
                        dot_u(p[p01 + iz_m as usize], fx0, fy1, fz),
                        dot_u(p[p11 + iz_m as usize], fx1, fy1, fz),
                        dot_u(p[p00 + iz_m as usize + 1], fx0, fy_grad, fz1),
                        dot_u(p[p10 + iz_m as usize + 1], fx1, fy_grad, fz1),
                        dot_u(p[p01 + iz_m as usize + 1], fx0, fy1, fz1),
                        dot_u(p[p11 + iz_m as usize + 1], fx1, fy1, fz1),
                    )
                };
                let mut out = [0.0_f32; 16];
                unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
                return out;
            }
        }

        // Load all 256 bytes of `perms` into 4 ZMM registers!
        let (t0, t1, t2, t3) = unsafe { load_perm_zmm(&self.perms) };

        let mut ix_bytes = [0u8; 64];
        let mut fx_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            let b = (ix & 255) as u8;
            ix_bytes[lane] = b;
            ix_bytes[16 + lane] = b.wrapping_add(1);
            fx_arr[lane] = (x1 - ix as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };

        // Step 1: Lookup px0 (bytes 0..16) and px1 (bytes 16..32) in ONE 4-instruction VBMI lookup!
        let px_in = unsafe { _mm512_loadu_si512(ix_bytes.as_ptr().cast()) };
        let px_out = unsafe { perm_lookup_64(px_in, t0, t1, t2, t3) };

        // Pack [px0 + iy, px1 + iy, px0 + iy + 1, px1 + iy + 1] into 64 bytes -> ONE VBMI lookup!
        let px_lo256 = _mm512_castsi512_si256(px_out);
        let px_dup = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_lo256), px_lo256);
        let iy_add = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi8(iy_m as i8)),
            _mm256_set1_epi8(iy_m.wrapping_add(1) as i8),
        );
        // p_quad = [p00 (0..16), p10 (16..32), p01 (32..48), p11 (48..64)]
        let p_quad = unsafe { perm_lookup_64(_mm512_add_epi8(px_dup, iy_add), t0, t1, t2, t3) };

        // Step 2: Lookup all 4 z0 corners in ONE 64-byte VBMI lookup, and all 4 z1 corners in ONE!
        let mask15_b = _mm512_set1_epi8(15);
        let h_z0 = _mm512_and_si512(
            unsafe {
                perm_lookup_64(
                    _mm512_add_epi8(p_quad, _mm512_set1_epi8(iz_m as i8)),
                    t0,
                    t1,
                    t2,
                    t3,
                )
            },
            mask15_b,
        );
        let h_z1 = _mm512_and_si512(
            unsafe {
                perm_lookup_64(
                    _mm512_add_epi8(p_quad, _mm512_set1_epi8(iz_m.wrapping_add(1) as i8)),
                    t0,
                    t1,
                    t2,
                    t3,
                )
            },
            mask15_b,
        );

        let res =
            unsafe { eval_corners_vbmi_v16(h_z0, h_z1, fx0, fx1, u, v, w, fy_grad, fy1, fz, fz1) };
        let mut out = [0.0_f32; 16];
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_sheet_x16_y_avx512_vbmi(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y0_block: f64,
        dy_block: f64,
        y_scale: f64,
        y_freq: f64,
        z_scaled: f64,
        amp: f32,
        acc: &mut [[f32; 16]],
    ) {
        use std::arch::x86_64::*;

        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iz = floor_f64(z1);
        let iz_m = (iz & 255) as u8;
        let fz = (z1 - iz as f64) as f32;
        let fz1 = fz - 1.0;
        let w = _mm512_set1_ps(smoothstep_f32(fz));
        let amp_v = _mm512_set1_ps(amp);

        // Pin all 256 bytes of `perms` in 4 ZMM registers across ALL Y rows!
        let (t0, t1, t2, t3) = unsafe { load_perm_zmm(&self.perms) };

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 15.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        // Precompute fx0, fx1, u, and [px0, px1, px0, px1] ONCE for the entire Y column!
        let mut ix_bytes = [0u8; 64];
        let mut fx_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            let b = (ix & 255) as u8;
            ix_bytes[lane] = b;
            ix_bytes[16 + lane] = b.wrapping_add(1);
            fx_arr[lane] = (x1 - ix as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };

        let px_out =
            unsafe { perm_lookup_64(_mm512_loadu_si512(ix_bytes.as_ptr().cast()), t0, t1, t2, t3) };
        let px_lo256 = _mm512_castsi512_si256(px_out);
        let px_dup = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_lo256), px_lo256);

        let iz0_v = _mm512_set1_epi8(iz_m as i8);
        let iz1_v = _mm512_set1_epi8(iz_m.wrapping_add(1) as i8);
        let mask15_b = _mm512_set1_epi8(15);

        let mut prev_iy = i32::MIN;
        let mut h_z0 = _mm512_setzero_si512();
        let mut h_z1 = _mm512_setzero_si512();

        for (row, dst) in acc.iter_mut().enumerate() {
            let ny = (y0_block + dy_block * (row as f64)) * y_scale;
            let y1 = wrap_coord(ny * y_freq) + self.offset_y;
            let iy = floor_f64(y1);
            let fy = (y1 - iy as f64) as f32;
            let fy1 = fy - 1.0;
            let v = _mm512_set1_ps(smoothstep_f32(fy));

            if iy != prev_iy {
                prev_iy = iy;
                let iy_m = (iy & 255) as u8;
                let iy_add = _mm512_inserti64x4::<1>(
                    _mm512_castsi256_si512(_mm256_set1_epi8(iy_m as i8)),
                    _mm256_set1_epi8(iy_m.wrapping_add(1) as i8),
                );
                let p_quad =
                    unsafe { perm_lookup_64(_mm512_add_epi8(px_dup, iy_add), t0, t1, t2, t3) };
                h_z0 = _mm512_and_si512(
                    unsafe { perm_lookup_64(_mm512_add_epi8(p_quad, iz0_v), t0, t1, t2, t3) },
                    mask15_b,
                );
                h_z1 = _mm512_and_si512(
                    unsafe { perm_lookup_64(_mm512_add_epi8(p_quad, iz1_v), t0, t1, t2, t3) },
                    mask15_b,
                );
            }

            let val =
                unsafe { eval_corners_vbmi_v16(h_z0, h_z1, fx0, fx1, u, v, w, fy, fy1, fz, fz1) };
            let cur = unsafe { _mm512_loadu_ps(dst.as_ptr()) };
            let next = _mm512_add_ps(cur, _mm512_mul_ps(amp_v, val));
            unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), next) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn add_sheet_x16_y_avx512f(
        &self,
        x0: f64,
        dx: f64,
        x_freq: f64,
        y0_block: f64,
        dy_block: f64,
        y_scale: f64,
        y_freq: f64,
        z_scaled: f64,
        amp: f32,
        acc: &mut [[f32; 16]],
    ) {
        use std::arch::x86_64::*;

        let z1 = wrap_coord(z_scaled) + self.offset_z;
        let iz = floor_f64(z1);
        let iz_m = iz & 255;
        let fz = (z1 - iz as f64) as f32;
        let fz1 = fz - 1.0;
        let w = _mm512_set1_ps(smoothstep_f32(fz));
        let amp_v = _mm512_set1_ps(amp);
        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };

        let x_first = x0 * x_freq;
        let x_last = (x0 + dx * 15.0) * x_freq;
        let no_wrap =
            dx >= 0.0 && x_freq >= 0.0 && x_first >= -HALF_WRAP_PERIOD && x_last < HALF_WRAP_PERIOD;

        let mut ix_arr = [0_i32; 16];
        let mut fx_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let xs = (x0 + dx * (lane as f64)) * x_freq;
            let x1 = if no_wrap { xs } else { wrap_coord(xs) } + self.offset_x;
            let ix = floor_f64(x1);
            ix_arr[lane] = ix & 255;
            fx_arr[lane] = (x1 - ix as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_arr.as_ptr().cast()) };
        let base = self.perms_u32.as_ptr().cast::<i32>();
        let px0 = unsafe { _mm512_i32gather_epi32::<4>(ix_v, base) };
        let px1 = unsafe {
            _mm512_i32gather_epi32::<4>(_mm512_add_epi32(ix_v, _mm512_set1_epi32(1)), base)
        };
        let iz_v = _mm512_set1_epi32(iz_m);
        let iz1_v = _mm512_set1_epi32(iz_m + 1);
        let mask15 = _mm512_set1_epi32(15);

        let mut prev_iy = i32::MIN;
        let mut h = [_mm512_setzero_si512(); 8];

        for (row, dst) in acc.iter_mut().enumerate() {
            let ny = (y0_block + dy_block * (row as f64)) * y_scale;
            let y1 = wrap_coord(ny * y_freq) + self.offset_y;
            let iy = floor_f64(y1);
            let fy = (y1 - iy as f64) as f32;
            let fy1 = fy - 1.0;
            let v = _mm512_set1_ps(smoothstep_f32(fy));

            if iy != prev_iy {
                prev_iy = iy;
                let iy_m = iy & 255;
                let iy_v = _mm512_set1_epi32(iy_m);
                let iy1_v = _mm512_set1_epi32(iy_m + 1);
                let p00 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy_v), base) };
                let p01 =
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy1_v), base) };
                let p10 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy_v), base) };
                let p11 =
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy1_v), base) };
                h[0] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p00, iz_v), base) },
                    mask15,
                );
                h[1] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p10, iz_v), base) },
                    mask15,
                );
                h[2] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p01, iz_v), base) },
                    mask15,
                );
                h[3] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p11, iz_v), base) },
                    mask15,
                );
                h[4] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p00, iz1_v), base) },
                    mask15,
                );
                h[5] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p10, iz1_v), base) },
                    mask15,
                );
                h[6] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p01, iz1_v), base) },
                    mask15,
                );
                h[7] = _mm512_and_si512(
                    unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(p11, iz1_v), base) },
                    mask15,
                );
            }

            let yz00 = unsafe { _mm512_loadu_ps(yz_table(fy, fz).as_ptr()) };
            let yz10 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz).as_ptr()) };
            let yz01 = unsafe { _mm512_loadu_ps(yz_table(fy, fz1).as_ptr()) };
            let yz11 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz1).as_ptr()) };
            let dot_lut = |hv: __m512i, fx: __m512, yz: __m512| -> __m512 {
                _mm512_add_ps(
                    _mm512_mul_ps(_mm512_permutexvar_ps(hv, gx_lut), fx),
                    _mm512_permutexvar_ps(hv, yz),
                )
            };
            let val = unsafe {
                lerp3_v16(
                    u,
                    v,
                    w,
                    dot_lut(h[0], fx0, yz00),
                    dot_lut(h[1], fx1, yz00),
                    dot_lut(h[2], fx0, yz10),
                    dot_lut(h[3], fx1, yz10),
                    dot_lut(h[4], fx0, yz01),
                    dot_lut(h[5], fx1, yz01),
                    dot_lut(h[6], fx0, yz11),
                    dot_lut(h[7], fx1, yz11),
                )
            };
            let cur = unsafe { _mm512_loadu_ps(dst.as_ptr()) };
            let next = _mm512_add_ps(cur, _mm512_mul_ps(amp_v, val));
            unsafe { _mm512_storeu_ps(dst.as_mut_ptr(), next) };
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
    unsafe fn sample_pts_xz_x16_avx512_vbmi(
        &self,
        xs: &[f64; 16],
        zs: &[f64; 16],
        freq: f64,
        y_scaled: f64,
    ) -> [f32; 16] {
        use std::arch::x86_64::*;

        let y1 = wrap_coord(y_scaled) + self.offset_y;
        let iy = floor_f64(y1);
        let iy_m = (iy & 255) as u8;
        let fy = (y1 - iy as f64) as f32;
        let fy1 = fy - 1.0;
        let v = _mm512_set1_ps(smoothstep_f32(fy));

        let (t0, t1, t2, t3) = unsafe { load_perm_zmm(&self.perms) };
        let mut ix_bytes = [0u8; 64];
        let mut iz_bytes = [0u8; 64];
        let mut fx_arr = [0.0_f32; 16];
        let mut fz_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let x1 = wrap_coord(xs[lane] * freq) + self.offset_x;
            let z1 = wrap_coord(zs[lane] * freq) + self.offset_z;
            let ix = floor_f64(x1);
            let iz = floor_f64(z1);
            let bx = (ix & 255) as u8;
            let bz = (iz & 255) as u8;
            ix_bytes[lane] = bx;
            ix_bytes[16 + lane] = bx.wrapping_add(1);
            iz_bytes[lane] = bz;
            iz_bytes[16 + lane] = bz;
            iz_bytes[32 + lane] = bz;
            iz_bytes[48 + lane] = bz;
            fx_arr[lane] = (x1 - ix as f64) as f32;
            fz_arr[lane] = (z1 - iz as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let fz0 = unsafe { _mm512_loadu_ps(fz_arr.as_ptr()) };
        let fz1 = _mm512_sub_ps(fz0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };
        let w = unsafe { smoothstep_v16(fz0) };

        let px_out =
            unsafe { perm_lookup_64(_mm512_loadu_si512(ix_bytes.as_ptr().cast()), t0, t1, t2, t3) };
        let px_lo256 = _mm512_castsi512_si256(px_out);
        let px_dup = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(px_lo256), px_lo256);
        let iy_add = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi8(iy_m as i8)),
            _mm256_set1_epi8(iy_m.wrapping_add(1) as i8),
        );
        let p_quad = unsafe { perm_lookup_64(_mm512_add_epi8(px_dup, iy_add), t0, t1, t2, t3) };

        let iz0_b = unsafe { _mm512_loadu_si512(iz_bytes.as_ptr().cast()) };
        let iz1_b = _mm512_add_epi8(iz0_b, _mm512_set1_epi8(1));
        let mask15_b = _mm512_set1_epi8(15);
        let h_z0 = _mm512_and_si512(
            unsafe { perm_lookup_64(_mm512_add_epi8(p_quad, iz0_b), t0, t1, t2, t3) },
            mask15_b,
        );
        let h_z1 = _mm512_and_si512(
            unsafe { perm_lookup_64(_mm512_add_epi8(p_quad, iz1_b), t0, t1, t2, t3) },
            mask15_b,
        );

        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
        let gy_lut = unsafe { _mm512_loadu_ps(GRAD_Y.as_ptr()) };
        let gz_lut = unsafe { _mm512_loadu_ps(GRAD_Z.as_ptr()) };
        let gy_fy = _mm512_mul_ps(gy_lut, _mm512_set1_ps(fy));
        let gy_fy1 = _mm512_mul_ps(gy_lut, _mm512_set1_ps(fy1));

        let unpack = |h: __m512i, q: i32| -> __m512i {
            let chunk128 = match q {
                0 => _mm512_castsi512_si128(h),
                1 => _mm512_extracti32x4_epi32::<1>(h),
                2 => _mm512_extracti32x4_epi32::<2>(h),
                _ => _mm512_extracti32x4_epi32::<3>(h),
            };
            _mm512_cvtepu8_epi32(chunk128)
        };
        let dot_xz = |h: __m512i, fx: __m512, gy_y: __m512, fz_v: __m512| -> __m512 {
            let gx = _mm512_permutexvar_ps(h, gx_lut);
            let gyv = _mm512_permutexvar_ps(h, gy_y);
            let gz = _mm512_permutexvar_ps(h, gz_lut);
            // Match exact `GRAD_X * fx + (GRAD_Y * fy + GRAD_Z * fz)` 0-ULP order.
            _mm512_add_ps(
                _mm512_mul_ps(gx, fx),
                _mm512_add_ps(gyv, _mm512_mul_ps(gz, fz_v)),
            )
        };

        let res = unsafe {
            lerp3_v16(
                u,
                v,
                w,
                dot_xz(unpack(h_z0, 0), fx0, gy_fy, fz0),
                dot_xz(unpack(h_z0, 1), fx1, gy_fy, fz0),
                dot_xz(unpack(h_z0, 2), fx0, gy_fy1, fz0),
                dot_xz(unpack(h_z0, 3), fx1, gy_fy1, fz0),
                dot_xz(unpack(h_z1, 0), fx0, gy_fy, fz1),
                dot_xz(unpack(h_z1, 1), fx1, gy_fy, fz1),
                dot_xz(unpack(h_z1, 2), fx0, gy_fy1, fz1),
                dot_xz(unpack(h_z1, 3), fx1, gy_fy1, fz1),
            )
        };
        let mut out = [0.0_f32; 16];
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
        out
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn sample_pts_xz_x16_avx512f(
        &self,
        xs: &[f64; 16],
        zs: &[f64; 16],
        freq: f64,
        y_scaled: f64,
    ) -> [f32; 16] {
        use std::arch::x86_64::*;

        let y1 = wrap_coord(y_scaled) + self.offset_y;
        let iy = floor_f64(y1);
        let iy_m = iy & 255;
        let fy = (y1 - iy as f64) as f32;
        let fy1 = fy - 1.0;
        let v = _mm512_set1_ps(smoothstep_f32(fy));

        let mut ix_arr = [0_i32; 16];
        let mut iz_arr = [0_i32; 16];
        let mut fx_arr = [0.0_f32; 16];
        let mut fz_arr = [0.0_f32; 16];
        for lane in 0..16 {
            let x1 = wrap_coord(xs[lane] * freq) + self.offset_x;
            let z1 = wrap_coord(zs[lane] * freq) + self.offset_z;
            let ix = floor_f64(x1);
            let iz = floor_f64(z1);
            ix_arr[lane] = ix & 255;
            iz_arr[lane] = iz & 255;
            fx_arr[lane] = (x1 - ix as f64) as f32;
            fz_arr[lane] = (z1 - iz as f64) as f32;
        }
        let fx0 = unsafe { _mm512_loadu_ps(fx_arr.as_ptr()) };
        let fx1 = _mm512_sub_ps(fx0, _mm512_set1_ps(1.0));
        let fz0 = unsafe { _mm512_loadu_ps(fz_arr.as_ptr()) };
        let fz1 = _mm512_sub_ps(fz0, _mm512_set1_ps(1.0));
        let u = unsafe { smoothstep_v16(fx0) };
        let w = unsafe { smoothstep_v16(fz0) };

        let ix_v = unsafe { _mm512_loadu_si512(ix_arr.as_ptr().cast()) };
        let iz_v = unsafe { _mm512_loadu_si512(iz_arr.as_ptr().cast()) };
        let one = _mm512_set1_epi32(1);
        let iz1_v = _mm512_add_epi32(iz_v, one);
        let iy_v = _mm512_set1_epi32(iy_m);
        let iy1_v = _mm512_set1_epi32(iy_m + 1);
        let mask15 = _mm512_set1_epi32(15);
        let base = self.perms_u32.as_ptr().cast::<i32>();

        let px0 = unsafe { _mm512_i32gather_epi32::<4>(ix_v, base) };
        let px1 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(ix_v, one), base) };
        let p00 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy_v), base) };
        let p01 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px0, iy1_v), base) };
        let p10 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy_v), base) };
        let p11 = unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(px1, iy1_v), base) };

        let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
        let gy_lut = unsafe { _mm512_loadu_ps(GRAD_Y.as_ptr()) };
        let gz_lut = unsafe { _mm512_loadu_ps(GRAD_Z.as_ptr()) };
        let gy_fy = _mm512_mul_ps(gy_lut, _mm512_set1_ps(fy));
        let gy_fy1 = _mm512_mul_ps(gy_lut, _mm512_set1_ps(fy1));

        let dot_xz = |pv: __m512i, izv: __m512i, fx: __m512, gy_y: __m512, fzv: __m512| -> __m512 {
            let h = _mm512_and_si512(
                unsafe { _mm512_i32gather_epi32::<4>(_mm512_add_epi32(pv, izv), base) },
                mask15,
            );
            let gx = _mm512_permutexvar_ps(h, gx_lut);
            let gyv = _mm512_permutexvar_ps(h, gy_y);
            let gz = _mm512_permutexvar_ps(h, gz_lut);
            _mm512_add_ps(
                _mm512_mul_ps(gx, fx),
                _mm512_add_ps(gyv, _mm512_mul_ps(gz, fzv)),
            )
        };

        let res = unsafe {
            lerp3_v16(
                u,
                v,
                w,
                dot_xz(p00, iz_v, fx0, gy_fy, fz0),
                dot_xz(p10, iz_v, fx1, gy_fy, fz0),
                dot_xz(p01, iz_v, fx0, gy_fy1, fz0),
                dot_xz(p11, iz_v, fx1, gy_fy1, fz0),
                dot_xz(p00, iz1_v, fx0, gy_fy, fz1),
                dot_xz(p10, iz1_v, fx1, gy_fy, fz1),
                dot_xz(p01, iz1_v, fx0, gy_fy1, fz1),
                dot_xz(p11, iz1_v, fx1, gy_fy1, fz1),
            )
        };
        let mut out = [0.0_f32; 16];
        unsafe { _mm512_storeu_ps(out.as_mut_ptr(), res) };
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn lerp_v16(
    t: std::arch::x86_64::__m512,
    a: std::arch::x86_64::__m512,
    b: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    _mm512_add_ps(a, _mm512_mul_ps(t, _mm512_sub_ps(b, a)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
unsafe fn smoothstep_v16(t: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let t2 = _mm512_mul_ps(t, t);
    let t3 = _mm512_mul_ps(t2, t);
    let inner = _mm512_add_ps(
        _mm512_mul_ps(
            t,
            _mm512_sub_ps(_mm512_mul_ps(t, _mm512_set1_ps(6.0)), _mm512_set1_ps(15.0)),
        ),
        _mm512_set1_ps(10.0),
    );
    _mm512_mul_ps(t3, inner)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn lerp3_v16(
    u: std::arch::x86_64::__m512,
    v: std::arch::x86_64::__m512,
    w: std::arch::x86_64::__m512,
    d000: std::arch::x86_64::__m512,
    d100: std::arch::x86_64::__m512,
    d010: std::arch::x86_64::__m512,
    d110: std::arch::x86_64::__m512,
    d001: std::arch::x86_64::__m512,
    d101: std::arch::x86_64::__m512,
    d011: std::arch::x86_64::__m512,
    d111: std::arch::x86_64::__m512,
) -> std::arch::x86_64::__m512 {
    let x00 = unsafe { lerp_v16(u, d000, d100) };
    let x10 = unsafe { lerp_v16(u, d010, d110) };
    let x01 = unsafe { lerp_v16(u, d001, d101) };
    let x11 = unsafe { lerp_v16(u, d011, d111) };
    let y0 = unsafe { lerp_v16(v, x00, x10) };
    let y1 = unsafe { lerp_v16(v, x01, x11) };
    unsafe { lerp_v16(w, y0, y1) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
#[inline]
unsafe fn load_perm_zmm(
    perms: &[u8; 256],
) -> (
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
    std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::*;
    let p = perms.as_ptr();
    unsafe {
        (
            _mm512_loadu_si512(p.cast()),
            _mm512_loadu_si512(p.add(64).cast()),
            _mm512_loadu_si512(p.add(128).cast()),
            _mm512_loadu_si512(p.add(192).cast()),
        )
    }
}

/// Look up 64 arbitrary byte indices in `0..256` from the 4 in-register ZMM chunks
/// `(t0, t1, t2, t3)` in **4 instructions** with zero memory accesses!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
#[inline]
unsafe fn perm_lookup_64(
    idx: std::arch::x86_64::__m512i,
    t0: std::arch::x86_64::__m512i,
    t1: std::arch::x86_64::__m512i,
    t2: std::arch::x86_64::__m512i,
    t3: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    // `_mm512_permutex2var_epi8(a, idx, b)` uses bits 0..7 of each byte in `idx` (0..127), ignoring bit 7.
    let lo = _mm512_permutex2var_epi8(t0, idx, t1);
    let hi = _mm512_permutex2var_epi8(t2, idx, t3);
    let sel_hi = _mm512_movepi8_mask(idx); // bit 7 of each byte
    _mm512_mask_blend_epi8(sel_hi, lo, hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn eval_corners_vbmi_v16(
    h_z0: std::arch::x86_64::__m512i,
    h_z1: std::arch::x86_64::__m512i,
    fx0: std::arch::x86_64::__m512,
    fx1: std::arch::x86_64::__m512,
    u: std::arch::x86_64::__m512,
    v: std::arch::x86_64::__m512,
    w: std::arch::x86_64::__m512,
    fy: f32,
    fy1: f32,
    fz: f32,
    fz1: f32,
) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let gx_lut = unsafe { _mm512_loadu_ps(GRAD_X.as_ptr()) };
    let yz00 = unsafe { _mm512_loadu_ps(yz_table(fy, fz).as_ptr()) };
    let yz10 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz).as_ptr()) };
    let yz01 = unsafe { _mm512_loadu_ps(yz_table(fy, fz1).as_ptr()) };
    let yz11 = unsafe { _mm512_loadu_ps(yz_table(fy1, fz1).as_ptr()) };

    let h000 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z0));
    let h100 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z0));
    let h010 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z0));
    let h110 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z0));
    let h001 = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(h_z1));
    let h101 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<1>(h_z1));
    let h011 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<2>(h_z1));
    let h111 = _mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32::<3>(h_z1));

    let dot_lut = |h: __m512i, fx: __m512, yz: __m512| -> __m512 {
        _mm512_add_ps(
            _mm512_mul_ps(_mm512_permutexvar_ps(h, gx_lut), fx),
            _mm512_permutexvar_ps(h, yz),
        )
    };

    unsafe {
        lerp3_v16(
            u,
            v,
            w,
            dot_lut(h000, fx0, yz00),
            dot_lut(h100, fx1, yz00),
            dot_lut(h010, fx0, yz10),
            dot_lut(h110, fx1, yz10),
            dot_lut(h001, fx0, yz01),
            dot_lut(h101, fx1, yz01),
            dot_lut(h011, fx0, yz11),
            dot_lut(h111, fx1, yz11),
        )
    }
}

// ============================================================================
// Multi-Octave Perlin Stack
// ============================================================================

/// Weighted multi-octave Perlin noise stack with 0-ULP SIMD evaluation.
///
/// Matches Vanilla `NoiseStack$Perlin`: `sum += amplitude * octave.sample_3d(x * freq, y * freq, z * freq)`.
#[derive(Clone, Debug)]
pub struct PerlinOctaveStack {
    layers: Vec<(PerlinLayer, f64, f32)>,
}

impl PerlinOctaveStack {
    /// Construct from `(layer, frequency, amplitude)` tuples.
    #[must_use]
    pub fn new(layers: Vec<(PerlinLayer, f64, f32)>) -> Self {
        Self { layers }
    }

    /// Number of octave layers in this stack.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// Returns `true` if there are no octave layers.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// Exact scalar 3D evaluation.
    #[inline]
    #[must_use]
    pub fn sample_3d(&self, x: f64, y: f64, z: f64) -> f32 {
        let mut sum = 0.0_f32;
        for (layer, freq, amp) in &self.layers {
            sum += *amp * layer.sample_3d(x * *freq, y * *freq, z * *freq);
        }
        sum
    }

    /// Evaluate 16 contiguous 3D X samples `(x0 + dx * i, y, z)` with 0-ULP bit-identity.
    #[must_use]
    pub fn sample_3d_x16(&self, x0: f64, dx: f64, y: f64, z: f64) -> [f32; 16] {
        let mut sum = [0.0_f32; 16];
        for (layer, freq, amp) in &self.layers {
            let vals = layer.sample_strip_x16(x0, dx, *freq, y * *freq, z * *freq);
            let a = *amp;
            for i in 0..16 {
                sum[i] += a * vals[i];
            }
        }
        sum
    }

    /// Evaluate 16 contiguous 2D X samples `(x0 + dx * i, z)` (`y = 0.0`) with 0-ULP bit-identity.
    #[must_use]
    pub fn sample_2d_x16(&self, x0: f64, dx: f64, z: f64) -> [f32; 16] {
        self.sample_3d_x16(x0, dx, 0.0, z)
    }

    /// Evaluate 16 arbitrary `(xs[i], y, zs[i])` samples sharing constant `y`.
    #[must_use]
    pub fn sample_3d_pts_xz_x16(&self, xs: &[f64; 16], zs: &[f64; 16], y: f64) -> [f32; 16] {
        let mut sum = [0.0_f32; 16];
        for (layer, freq, amp) in &self.layers {
            let vals = layer.sample_pts_xz_x16(xs, zs, *freq, y * *freq);
            let a = *amp;
            for i in 0..16 {
                sum[i] += a * vals[i];
            }
        }
        sum
    }

    /// Evaluate a `16 × out.len()` vertical Y-sheet with the octave loop outer so each
    /// octave's permutation table and X-axis math stay pinned in ZMM registers across all rows!
    #[allow(clippy::too_many_arguments)]
    pub fn sample_3d_sheet_x16_y(
        &self,
        x0: f64,
        dx: f64,
        y0_block: f64,
        dy_block: f64,
        y_scale: f64,
        z: f64,
        out: &mut [[f32; 16]],
    ) {
        out.fill([0.0_f32; 16]);
        for (layer, freq, amp) in &self.layers {
            layer.add_sheet_x16_y(
                x0,
                dx,
                *freq,
                y0_block,
                dy_block,
                y_scale,
                *freq,
                z * *freq,
                *amp,
                out,
            );
        }
    }
}

// ============================================================================
// SIMD Cubic-Spline Interval Search (0-diff exact with Vanilla findIntervalStart)
// ============================================================================

/// Branchless SIMD interval search matching `CubicSpline$Multipoint.findIntervalStart`.
///
/// Given strictly ascending `locations`, returns:
/// - `-1` when `x < locations[0]`
/// - `(locations.len() - 1) as isize` when `x >= locations[last]`
/// - Otherwise the largest index `i` such that `locations[i] <= x`.
///
/// Uses single-instruction AVX-512F `_mm512_cmp_ps_mask` (`<=`) + `popcnt` for short
/// spline tables (`<= 64` knots) and binary search for longer tables.
#[inline]
#[must_use]
pub fn spline_find_interval_f32(locations: &[f32], x: f32) -> isize {
    let n = locations.len();
    if n == 0 {
        return -1;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if n <= 64 && std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { spline_interval_avx512(locations, x) };
        }
        if n <= 32 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { spline_interval_avx2(locations, x) };
        }
    }
    spline_interval_scalar(locations, x)
}

/// Evaluate [`spline_find_interval_f32`] across 16 query values `xs` simultaneously
/// with AVX-512F / AVX2 vectorization.
#[inline]
#[must_use]
pub fn spline_find_intervals_x16(locations: &[f32], xs: &[f32; 16]) -> [i32; 16] {
    #[cfg(target_arch = "x86_64")]
    {
        if !locations.is_empty()
            && locations.len() <= 32
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { spline_intervals_x16_avx512(locations, xs) };
        }
    }
    let mut out = [0i32; 16];
    for i in 0..16 {
        out[i] = spline_find_interval_f32(locations, xs[i]) as i32;
    }
    out
}

#[inline]
fn spline_interval_scalar(locations: &[f32], x: f32) -> isize {
    let mut lo = 0usize;
    let mut len = locations.len();
    while len > 0 {
        let half = len >> 1;
        let mid = lo + half;
        if x < locations[mid] {
            len = half;
        } else {
            lo = mid + 1;
            len -= half + 1;
        }
    }
    (lo as isize) - 1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn spline_interval_avx512(locations: &[f32], x: f32) -> isize {
    use std::arch::x86_64::*;
    let vx = _mm512_set1_ps(x);
    let mut cnt = 0u32;
    let mut i = 0usize;
    let n = locations.len();
    while i + 16 <= n {
        let vl = unsafe { _mm512_loadu_ps(locations.as_ptr().add(i)) };
        // `!(x < loc)` matches Vanilla `Mth.binarySearch(i -> x < locations[i]) - 1` (handles NaN identically: `!(NaN < loc)` is true).
        let mask = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(vx, vl);
        cnt += mask.count_ones();
        i += 16;
    }
    if i < n {
        let rem = n - i;
        let kmask = (1u16 << rem) - 1;
        let vl = unsafe { _mm512_maskz_loadu_ps(kmask, locations.as_ptr().add(i)) };
        let mask = _mm512_mask_cmp_ps_mask::<_CMP_NLT_UQ>(kmask, vx, vl);
        cnt += mask.count_ones();
    }
    (cnt as isize) - 1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn spline_interval_avx2(locations: &[f32], x: f32) -> isize {
    use std::arch::x86_64::*;
    let vx = _mm256_set1_ps(x);
    let mut cnt = 0u32;
    let mut i = 0usize;
    let n = locations.len();
    while i + 8 <= n {
        let vl = unsafe { _mm256_loadu_ps(locations.as_ptr().add(i)) };
        let cmp = _mm256_cmp_ps::<_CMP_NLT_UQ>(vx, vl);
        cnt += (_mm256_movemask_ps(cmp) as u32).count_ones();
        i += 8;
    }
    while i < n {
        cnt += u32::from(x.partial_cmp(&locations[i]) != Some(std::cmp::Ordering::Less));
        i += 1;
    }
    (cnt as isize) - 1
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn spline_intervals_x16_avx512(locations: &[f32], xs: &[f32; 16]) -> [i32; 16] {
    use std::arch::x86_64::*;
    let vx = unsafe { _mm512_loadu_ps(xs.as_ptr()) };
    let mut cnt = _mm512_set1_epi32(-1);
    let one = _mm512_set1_epi32(1);
    for &loc in locations {
        let vl = _mm512_set1_ps(loc);
        let m = _mm512_cmp_ps_mask::<_CMP_NLT_UQ>(vx, vl);
        cnt = _mm512_mask_add_epi32(cnt, m, cnt, one);
    }
    let mut out = [0i32; 16];
    unsafe { _mm512_storeu_si512(out.as_mut_ptr().cast(), cnt) };
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perlin_zero_ulp_all_paths() {
        let mut perms = [0u8; 256];
        for (i, slot) in perms.iter_mut().enumerate() {
            *slot = ((i * 97 + 31) & 255) as u8;
        }
        let layer = PerlinLayer::new(perms, 143.729, -88.125, 211.40625);

        // Low-frequency (single-cell) + high-frequency (multi-cell) + wrap boundary!
        for &(x0, dx, freq, y, z) in &[
            (-1.25, 4.0 / 512.0, 1.0, 0.125, 0.375),
            (-10.0, 1.25, 1.0, 12.5, 34.25),
            (16_777_210.0, 1.5, 1.0, -4.25, 9.75),
            (-200.0, 4.0, 0.25, -64.0, 128.0),
        ] {
            let strip16 = layer.sample_strip_x16(x0, dx, freq, y, z);
            for (i, &v) in strip16.iter().enumerate() {
                let exp = layer.sample_3d((x0 + dx * (i as f64)) * freq, y, z);
                assert_eq!(v.to_bits(), exp.to_bits(), "x16 mismatch at lane {i}");
            }
            let strip8 = layer.sample_strip_x8(x0, dx, freq, y, z);
            for (i, &v) in strip8.iter().enumerate() {
                let exp = layer.sample_3d((x0 + dx * (i as f64)) * freq, y, z);
                assert_eq!(v.to_bits(), exp.to_bits(), "x8 mismatch at lane {i}");
            }

            // Explicitly exercise EVERY compiled x86-64 SIMD backend against scalar!
            #[cfg(target_arch = "x86_64")]
            {
                let y1 = wrap_coord(y) + layer.offset_y;
                let z1 = wrap_coord(z) + layer.offset_z;
                let iy = floor_f64(y1);
                let iz = floor_f64(z1);
                let fy = (y1 - iy as f64) as f32;
                let fz = (z1 - iz as f64) as f32;
                let sc = layer.sample_strip_x16_scalar(x0, dx, freq, iy, iz, fy, fz, fy);
                for (i, &v) in sc.iter().enumerate() {
                    let exp = layer.sample_3d((x0 + dx * (i as f64)) * freq, y, z);
                    assert_eq!(
                        v.to_bits(),
                        exp.to_bits(),
                        "scalar x16 mismatch at lane {i}"
                    );
                }
                if std::arch::is_x86_feature_detected!("avx2") {
                    let avx2_lo =
                        unsafe { layer.sample_strip_x8_avx2(x0, dx, freq, iy, iz, fy, fz, fy) };
                    let avx2_hi = unsafe {
                        layer.sample_strip_x8_avx2(x0 + dx * 8.0, dx, freq, iy, iz, fy, fz, fy)
                    };
                    for i in 0..8 {
                        assert_eq!(
                            avx2_lo[i].to_bits(),
                            sc[i].to_bits(),
                            "avx2 lo mismatch {i}"
                        );
                        assert_eq!(
                            avx2_hi[i].to_bits(),
                            sc[i + 8].to_bits(),
                            "avx2 hi mismatch {i}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx512f") {
                    let a512 =
                        unsafe { layer.sample_strip_x16_avx512f(x0, dx, freq, iy, iz, fy, fz, fy) };
                    for i in 0..16 {
                        assert_eq!(
                            a512[i].to_bits(),
                            sc[i].to_bits(),
                            "avx512f x16 mismatch {i}"
                        );
                    }
                }
                if std::arch::is_x86_feature_detected!("avx512vbmi")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512f")
                {
                    let vbmi = unsafe {
                        layer.sample_strip_x16_avx512_vbmi(x0, dx, freq, iy, iz, fy, fz, fy)
                    };
                    for i in 0..16 {
                        assert_eq!(vbmi[i].to_bits(), sc[i].to_bits(), "vbmi x16 mismatch {i}");
                    }
                }
            }
        }

        // Arbitrary (xs, zs) shifted points
        let xs: [f64; 16] = std::array::from_fn(|i| -50.0 + (i as f64) * 3.7);
        let zs: [f64; 16] = std::array::from_fn(|i| 120.0 - (i as f64) * 2.9);
        let pts = layer.sample_pts_xz_x16(&xs, &zs, 0.5, 11.25);
        for i in 0..16 {
            let exp = layer.sample_3d(xs[i] * 0.5, 11.25, zs[i] * 0.5);
            assert_eq!(pts[i].to_bits(), exp.to_bits(), "pts mismatch at {i}");
        }

        // Vertical Y-sheet accumulation (x16 + x8 paired-row VBMI + x8 XZ pts!)
        let mut sheet = vec![[0.0_f32; 16]; 24];
        layer.add_sheet_x16_y(
            -32.0, 4.0, 0.375, -64.0, 8.0, 0.5, 0.375, 12.5, 0.625, &mut sheet,
        );
        for (row, rvals) in sheet.iter().enumerate() {
            let ny = (-64.0 + 8.0 * (row as f64)) * 0.5;
            for (lane, &v) in rvals.iter().enumerate() {
                let exp = 0.625
                    * layer.sample_3d((-32.0 + 4.0 * (lane as f64)) * 0.375, ny * 0.375, 12.5);
                assert_eq!(
                    v.to_bits(),
                    exp.to_bits(),
                    "sheet mismatch r={row} l={lane}"
                );
            }
        }
        let mut sheet8 = vec![[0.0_f32; 8]; 25]; // odd row count tests pair + tail!
        layer.add_sheet_x8_y(
            -32.0,
            4.0,
            0.375,
            -64.0,
            8.0,
            0.5,
            0.375,
            12.5,
            0.625,
            &mut sheet8,
        );
        for (row, rvals) in sheet8.iter().enumerate() {
            let ny = (-64.0 + 8.0 * (row as f64)) * 0.5;
            for (lane, &v) in rvals.iter().enumerate() {
                let exp = 0.625
                    * layer.sample_3d((-32.0 + 4.0 * (lane as f64)) * 0.375, ny * 0.375, 12.5);
                assert_eq!(
                    v.to_bits(),
                    exp.to_bits(),
                    "sheet8 mismatch r={row} l={lane}"
                );
            }
        }
        let xs8: [f64; 8] = std::array::from_fn(|i| xs[i]);
        let zs8: [f64; 8] = std::array::from_fn(|i| zs[i]);
        let pts8 = layer.sample_pts_xz_x8(&xs8, &zs8, 0.5, 11.25);
        for i in 0..8 {
            assert_eq!(pts8[i].to_bits(), pts[i].to_bits(), "pts8 mismatch {i}");
        }

        // Spline interval search
        let locs = [-1.0_f32, -0.45, -0.15, 0.0, 0.2, 0.55, 0.9, 1.0];
        let qs = [
            -2.0, -1.0, -0.5, -0.45, -0.15, 0.0, 0.1, 0.2, 0.55, 0.89, 0.9, 1.0, 1.5, -0.0, 0.21,
            0.99,
        ];
        let got16 = spline_find_intervals_x16(&locs, &qs);
        for i in 0..16 {
            let exp = spline_interval_scalar(&locs, qs[i]);
            assert_eq!(spline_find_interval_f32(&locs, qs[i]), exp);
            assert_eq!(got16[i] as isize, exp);
        }
    }
}
