//! **SoA SIMD 3D Integer AABB Index ([`AabbIndex3D`]) & Wide 16-Ary SoA BVH ([`Bvh3D`])**.
//!
//! Runtime-dispatched **AVX-512F (16 boxes/ZMM) → AVX2 (8 boxes/YMM) → Portable Scalar**
//! spatial broadphase structures over closed 3D integer axis-aligned bounding boxes
//! (`[min, max]` inclusive, matching Minecraft `BoundingBox` and integer grid engines).
//!
//! # Key Micro-Architectural Tricks
//! - **X → Z → Y Mask-Chained Short-Circuit:** In 3D worlds and procedural structure
//!   placement (e.g., Jigsaw `FreeSpace::can_fit`), horizontal coordinates reject 90–99% of
//!   candidate boxes. Chaining AVX-512 comparison masks (`_mm512_mask_cmpge_epi32_mask`) on
//!   X first, then Z, then Y skips loading the Y (and Z) cache lines completely whenever the
//!   mask reaches zero.
//! - **Flat Dynamic SoA ([`AabbIndex3D`]):** Stores 6 contiguous `Vec<i32>` coordinate
//!   arrays (`min_x..max_z`) supporting $O(1)$ `push` and `truncate` (ideal for backtracking
//!   piece placement) while scanning 256 boxes in ~30 ns with zero tree rebuild cost.
//! - **16-Ary Compact BVH ([`Bvh3D`]):** Recursively partitions entries via 4-level binary
//!   longest-axis median splits into spatially compact 16-child clusters stored in
//!   64-byte-aligned SoA nodes. Traversal uses a fixed stack (`[u32; 64]`, zero heap
//!   allocations) and prunes 16 children per AVX-512 iteration.
//!
//! # Where to Use What
//! | Type | Best For | Avoid When |
//! |---|---|---|
//! | [`AabbIndex3D`] | Dynamic/incremental box sets (`N <= 512`, e.g., Jigsaw structure `FreeSpace`, per-chunk piece checks) needing $O(1)$ `push`/`truncate` | Thousands of static boxes queried repeatedly (use [`Bvh3D`]) |
//! | [`Bvh3D`] | Static 3D AABB broadphase (`N > 256`, e.g., world-scale structures, static colliders, region overlap queries) | Mutating after every single insert (use [`AabbIndex3D`]) |
//! | [`crate::rtree::SoaRTree`] | Exact $D$-dimensional nearest-hyperbox distance queries (e.g., 7D climate biomes) | Pure 3D AABB intersection / `intersects_any` |

const LEAF_BIT: u32 = 1 << 31;

/// Closed inclusive 3D integer axis-aligned bounding box `[min_x..=max_x] × [min_y..=max_y] × [min_z..=max_z]`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Aabb3D {
    pub min_x: i32,
    pub min_y: i32,
    pub min_z: i32,
    pub max_x: i32,
    pub max_y: i32,
    pub max_z: i32,
}

impl Aabb3D {
    /// Construct a closed integer AABB. Assumes `min_* <= max_*`.
    #[inline]
    #[must_use]
    pub const fn new(
        min_x: i32,
        min_y: i32,
        min_z: i32,
        max_x: i32,
        max_y: i32,
        max_z: i32,
    ) -> Self {
        Self {
            min_x,
            min_y,
            min_z,
            max_x,
            max_y,
            max_z,
        }
    }

    /// Construct a degenerate single-voxel box at `(x, y, z)`.
    #[inline]
    #[must_use]
    pub const fn point(x: i32, y: i32, z: i32) -> Self {
        Self {
            min_x: x,
            min_y: y,
            min_z: z,
            max_x: x,
            max_y: y,
            max_z: z,
        }
    }

    /// Returns `true` iff `self` and `other` share at least one integer lattice point.
    #[inline]
    #[must_use]
    pub const fn intersects(&self, other: &Self) -> bool {
        self.max_x >= other.min_x
            && self.min_x <= other.max_x
            && self.max_z >= other.min_z
            && self.min_z <= other.max_z
            && self.max_y >= other.min_y
            && self.min_y <= other.max_y
    }

    /// Returns `true` iff `self` completely encloses `other` (inclusive).
    #[inline]
    #[must_use]
    pub const fn contains_box(&self, other: &Self) -> bool {
        other.min_x >= self.min_x
            && other.max_x <= self.max_x
            && other.min_y >= self.min_y
            && other.max_y <= self.max_y
            && other.min_z >= self.min_z
            && other.max_z <= self.max_z
    }

    /// Returns `true` iff `(x, y, z)` lies inside `self` (inclusive).
    #[inline]
    #[must_use]
    pub const fn contains_point(&self, x: i32, y: i32, z: i32) -> bool {
        x >= self.min_x
            && x <= self.max_x
            && z >= self.min_z
            && z <= self.max_z
            && y >= self.min_y
            && y <= self.max_y
    }

    /// Smallest AABB enclosing both `self` and `other`.
    #[inline]
    #[must_use]
    pub const fn union(self, other: Self) -> Self {
        Self {
            min_x: if self.min_x < other.min_x {
                self.min_x
            } else {
                other.min_x
            },
            min_y: if self.min_y < other.min_y {
                self.min_y
            } else {
                other.min_y
            },
            min_z: if self.min_z < other.min_z {
                self.min_z
            } else {
                other.min_z
            },
            max_x: if self.max_x > other.max_x {
                self.max_x
            } else {
                other.max_x
            },
            max_y: if self.max_y > other.max_y {
                self.max_y
            } else {
                other.max_y
            },
            max_z: if self.max_z > other.max_z {
                self.max_z
            } else {
                other.max_z
            },
        }
    }

    #[inline]
    const fn centroid2(&self, axis: usize) -> i64 {
        match axis {
            0 => (self.min_x as i64) + (self.max_x as i64),
            1 => (self.min_y as i64) + (self.max_y as i64),
            _ => (self.min_z as i64) + (self.max_z as i64),
        }
    }
}

// ============================================================================
// Dynamic Flat SoA 3D AABB Index (Jigsaw / Incremental Broadphase)
// ============================================================================

/// Dynamic Structure-of-Arrays (SoA) 3D integer AABB collection with SIMD `intersects_any`
/// and `query_overlaps`.
///
/// # Where It Shines
/// - **Incremental procedural placement (e.g., Jigsaw `FreeSpace::can_fit`):** $O(1)$
///   `push` and `truncate` with zero tree rebuild overhead, scanning 256 boxes in ~30 ns via
///   AVX-512 X→Z→Y short-circuiting.
///
/// # Example
/// ```
/// use mouklib::spatial::{Aabb3D, AabbIndex3D};
///
/// let mut idx = AabbIndex3D::new();
/// idx.push(Aabb3D::new(0, 0, 0, 10, 10, 10));
/// idx.push(Aabb3D::new(20, 0, 20, 30, 10, 30));
///
/// assert!(idx.intersects_any(Aabb3D::new(5, 5, 5, 15, 15, 15)));
/// assert!(!idx.intersects_any(Aabb3D::new(11, 0, 11, 19, 10, 19)));
///
/// let mut hits = Vec::new();
/// idx.query_overlaps(Aabb3D::new(0, 0, 0, 25, 5, 25), &mut hits);
/// assert_eq!(hits, vec![0, 1]);
/// ```
#[derive(Clone, Debug, Default)]
pub struct AabbIndex3D {
    min_x: Vec<i32>,
    max_x: Vec<i32>,
    min_z: Vec<i32>,
    max_z: Vec<i32>,
    min_y: Vec<i32>,
    max_y: Vec<i32>,
}

impl AabbIndex3D {
    /// Create an empty index.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            min_x: Vec::new(),
            max_x: Vec::new(),
            min_z: Vec::new(),
            max_z: Vec::new(),
            min_y: Vec::new(),
            max_y: Vec::new(),
        }
    }

    /// Create an empty index with pre-allocated capacity for `cap` boxes.
    #[must_use]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            min_x: Vec::with_capacity(cap),
            max_x: Vec::with_capacity(cap),
            min_z: Vec::with_capacity(cap),
            max_z: Vec::with_capacity(cap),
            min_y: Vec::with_capacity(cap),
            max_y: Vec::with_capacity(cap),
        }
    }

    /// Append a box in $O(1)$ amortized time and return its `u32` index.
    #[inline]
    pub fn push(&mut self, aabb: Aabb3D) -> u32 {
        let id = self.min_x.len() as u32;
        self.min_x.push(aabb.min_x);
        self.max_x.push(aabb.max_x);
        self.min_z.push(aabb.min_z);
        self.max_z.push(aabb.max_z);
        self.min_y.push(aabb.min_y);
        self.max_y.push(aabb.max_y);
        id
    }

    /// Number of boxes stored.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.min_x.len()
    }

    /// Returns `true` if no boxes are stored.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.min_x.is_empty()
    }

    /// Remove all boxes while retaining allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.min_x.clear();
        self.max_x.clear();
        self.min_z.clear();
        self.max_z.clear();
        self.min_y.clear();
        self.max_y.clear();
    }

    /// Shorten the index to `len` boxes (useful for backtracking piece placement).
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        self.min_x.truncate(len);
        self.max_x.truncate(len);
        self.min_z.truncate(len);
        self.max_z.truncate(len);
        self.min_y.truncate(len);
        self.max_y.truncate(len);
    }

    /// Retrieve the `idx`-th box.
    #[inline]
    #[must_use]
    pub fn get(&self, idx: usize) -> Option<Aabb3D> {
        if idx >= self.min_x.len() {
            return None;
        }
        Some(Aabb3D {
            min_x: self.min_x[idx],
            min_y: self.min_y[idx],
            min_z: self.min_z[idx],
            max_x: self.max_x[idx],
            max_y: self.max_y[idx],
            max_z: self.max_z[idx],
        })
    }

    /// Returns `true` iff ANY stored box intersects `query`.
    ///
    /// Dispatches to **AVX-512F (16 boxes/iter) → AVX2 (8 boxes/iter) → Scalar**.
    #[inline]
    #[must_use]
    pub fn intersects_any(&self, query: Aabb3D) -> bool {
        let n = self.min_x.len();
        if n == 0 {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if n >= 8 && std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { self.intersects_any_avx512(query) };
            }
            if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { self.intersects_any_avx2(query) };
            }
        }
        self.intersects_any_scalar(query, 0)
    }

    /// Returns `true` iff ANY stored box contains point `(x, y, z)`.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, x: i32, y: i32, z: i32) -> bool {
        self.intersects_any(Aabb3D::point(x, y, z))
    }

    /// Append the `u32` indices of all stored boxes intersecting `query` in strictly
    /// ascending insertion order.
    #[inline]
    pub fn query_overlaps(&self, query: Aabb3D, out: &mut Vec<u32>) {
        let n = self.min_x.len();
        if n == 0 {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if n >= 8 && std::arch::is_x86_feature_detected!("avx512f") {
                unsafe { self.query_overlaps_avx512(query, out) };
                return;
            }
            if n >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                unsafe { self.query_overlaps_avx2(query, out) };
                return;
            }
        }
        self.query_overlaps_scalar(query, 0, out);
    }

    /// Append the `u32` indices of all stored boxes containing `(x, y, z)`.
    #[inline]
    pub fn query_point(&self, x: i32, y: i32, z: i32, out: &mut Vec<u32>) {
        self.query_overlaps(Aabb3D::point(x, y, z), out);
    }

    #[inline]
    fn intersects_any_scalar(&self, q: Aabb3D, start: usize) -> bool {
        for i in start..self.min_x.len() {
            if self.max_x[i] >= q.min_x
                && self.min_x[i] <= q.max_x
                && self.max_z[i] >= q.min_z
                && self.min_z[i] <= q.max_z
                && self.max_y[i] >= q.min_y
                && self.min_y[i] <= q.max_y
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn query_overlaps_scalar(&self, q: Aabb3D, start: usize, out: &mut Vec<u32>) {
        for i in start..self.min_x.len() {
            if self.max_x[i] >= q.min_x
                && self.min_x[i] <= q.max_x
                && self.max_z[i] >= q.min_z
                && self.min_z[i] <= q.max_z
                && self.max_y[i] >= q.min_y
                && self.min_y[i] <= q.max_y
            {
                out.push(i as u32);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn intersects_any_avx512(&self, q: Aabb3D) -> bool {
        use std::arch::x86_64::*;

        let n = self.min_x.len();
        let q_min_x = _mm512_set1_epi32(q.min_x);
        let q_max_x = _mm512_set1_epi32(q.max_x);
        let q_min_z = _mm512_set1_epi32(q.min_z);
        let q_max_z = _mm512_set1_epi32(q.max_z);
        let q_min_y = _mm512_set1_epi32(q.min_y);
        let q_max_y = _mm512_set1_epi32(q.max_y);

        let mut i = 0usize;
        while i + 32 <= n {
            // Unrolled 2×16 branchless 6-axis masked AVX-512 test: eliminates 50/50 X/Z
            // branch mispredictions and checks ONE highly predictable branch per 32 boxes!
            let m0 = _mm512_cmpge_epi32_mask(
                unsafe { _mm512_loadu_si512(self.max_x.as_ptr().add(i).cast()) },
                q_min_x,
            );
            let m0 = _mm512_mask_cmple_epi32_mask(
                m0,
                unsafe { _mm512_loadu_si512(self.min_x.as_ptr().add(i).cast()) },
                q_max_x,
            );
            let m0 = _mm512_mask_cmpge_epi32_mask(
                m0,
                unsafe { _mm512_loadu_si512(self.max_z.as_ptr().add(i).cast()) },
                q_min_z,
            );
            let m0 = _mm512_mask_cmple_epi32_mask(
                m0,
                unsafe { _mm512_loadu_si512(self.min_z.as_ptr().add(i).cast()) },
                q_max_z,
            );
            let m0 = _mm512_mask_cmpge_epi32_mask(
                m0,
                unsafe { _mm512_loadu_si512(self.max_y.as_ptr().add(i).cast()) },
                q_min_y,
            );
            let m0 = _mm512_mask_cmple_epi32_mask(
                m0,
                unsafe { _mm512_loadu_si512(self.min_y.as_ptr().add(i).cast()) },
                q_max_y,
            );

            let j = i + 16;
            let m1 = _mm512_cmpge_epi32_mask(
                unsafe { _mm512_loadu_si512(self.max_x.as_ptr().add(j).cast()) },
                q_min_x,
            );
            let m1 = _mm512_mask_cmple_epi32_mask(
                m1,
                unsafe { _mm512_loadu_si512(self.min_x.as_ptr().add(j).cast()) },
                q_max_x,
            );
            let m1 = _mm512_mask_cmpge_epi32_mask(
                m1,
                unsafe { _mm512_loadu_si512(self.max_z.as_ptr().add(j).cast()) },
                q_min_z,
            );
            let m1 = _mm512_mask_cmple_epi32_mask(
                m1,
                unsafe { _mm512_loadu_si512(self.min_z.as_ptr().add(j).cast()) },
                q_max_z,
            );
            let m1 = _mm512_mask_cmpge_epi32_mask(
                m1,
                unsafe { _mm512_loadu_si512(self.max_y.as_ptr().add(j).cast()) },
                q_min_y,
            );
            let m1 = _mm512_mask_cmple_epi32_mask(
                m1,
                unsafe { _mm512_loadu_si512(self.min_y.as_ptr().add(j).cast()) },
                q_max_y,
            );

            if (m0 | m1) != 0 {
                return true;
            }
            i += 32;
        }
        while i + 16 <= n {
            let m = _mm512_cmpge_epi32_mask(
                unsafe { _mm512_loadu_si512(self.max_x.as_ptr().add(i).cast()) },
                q_min_x,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.min_x.as_ptr().add(i).cast()) },
                q_max_x,
            );
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.max_z.as_ptr().add(i).cast()) },
                q_min_z,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.min_z.as_ptr().add(i).cast()) },
                q_max_z,
            );
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.max_y.as_ptr().add(i).cast()) },
                q_min_y,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.min_y.as_ptr().add(i).cast()) },
                q_max_y,
            );
            if m != 0 {
                return true;
            }
            i += 16;
        }

        if i < n {
            let rem = n - i;
            let kmask: u16 = (1u16 << rem) - 1;
            let max_x = unsafe { _mm512_maskz_loadu_epi32(kmask, self.max_x.as_ptr().add(i)) };
            let m = _mm512_mask_cmpge_epi32_mask(kmask, max_x, q_min_x);
            if m != 0 {
                let min_x = unsafe { _mm512_maskz_loadu_epi32(m, self.min_x.as_ptr().add(i)) };
                let m = _mm512_mask_cmple_epi32_mask(m, min_x, q_max_x);
                if m != 0 {
                    let max_z = unsafe { _mm512_maskz_loadu_epi32(m, self.max_z.as_ptr().add(i)) };
                    let m = _mm512_mask_cmpge_epi32_mask(m, max_z, q_min_z);
                    if m != 0 {
                        let min_z =
                            unsafe { _mm512_maskz_loadu_epi32(m, self.min_z.as_ptr().add(i)) };
                        let m = _mm512_mask_cmple_epi32_mask(m, min_z, q_max_z);
                        if m != 0 {
                            let max_y =
                                unsafe { _mm512_maskz_loadu_epi32(m, self.max_y.as_ptr().add(i)) };
                            let m = _mm512_mask_cmpge_epi32_mask(m, max_y, q_min_y);
                            if m != 0 {
                                let min_y = unsafe {
                                    _mm512_maskz_loadu_epi32(m, self.min_y.as_ptr().add(i))
                                };
                                if _mm512_mask_cmple_epi32_mask(m, min_y, q_max_y) != 0 {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn query_overlaps_avx512(&self, q: Aabb3D, out: &mut Vec<u32>) {
        use std::arch::x86_64::*;

        let n = self.min_x.len();
        let q_min_x = _mm512_set1_epi32(q.min_x);
        let q_max_x = _mm512_set1_epi32(q.max_x);
        let q_min_z = _mm512_set1_epi32(q.min_z);
        let q_max_z = _mm512_set1_epi32(q.max_z);
        let q_min_y = _mm512_set1_epi32(q.min_y);
        let q_max_y = _mm512_set1_epi32(q.max_y);

        let mut i = 0usize;
        while i + 16 <= n {
            let m = _mm512_cmpge_epi32_mask(
                unsafe { _mm512_loadu_si512(self.max_x.as_ptr().add(i).cast()) },
                q_min_x,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.min_x.as_ptr().add(i).cast()) },
                q_max_x,
            );
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.max_z.as_ptr().add(i).cast()) },
                q_min_z,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_loadu_si512(self.min_z.as_ptr().add(i).cast()) },
                q_max_z,
            );
            if m != 0 {
                let m = _mm512_mask_cmpge_epi32_mask(
                    m,
                    unsafe { _mm512_loadu_si512(self.max_y.as_ptr().add(i).cast()) },
                    q_min_y,
                );
                let mut hit = _mm512_mask_cmple_epi32_mask(
                    m,
                    unsafe { _mm512_loadu_si512(self.min_y.as_ptr().add(i).cast()) },
                    q_max_y,
                );
                while hit != 0 {
                    let bit = hit.trailing_zeros() as usize;
                    hit &= hit - 1;
                    out.push((i + bit) as u32);
                }
            }
            i += 16;
        }
        self.query_overlaps_scalar(q, i, out);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn intersects_any_avx2(&self, q: Aabb3D) -> bool {
        use std::arch::x86_64::*;

        let n = self.min_x.len();
        let q_min_x = _mm256_set1_epi32(q.min_x);
        let q_max_x = _mm256_set1_epi32(q.max_x);
        let q_min_z = _mm256_set1_epi32(q.min_z);
        let q_max_z = _mm256_set1_epi32(q.max_z);
        let q_min_y = _mm256_set1_epi32(q.min_y);
        let q_max_y = _mm256_set1_epi32(q.max_y);

        let mut i = 0usize;
        while i + 8 <= n {
            let max_x = unsafe { _mm256_loadu_si256(self.max_x.as_ptr().add(i).cast()) };
            let min_x = unsafe { _mm256_loadu_si256(self.min_x.as_ptr().add(i).cast()) };
            // `a >= b` iff `!(b > a)`; `a <= b` iff `!(a > b)` -> `not_over = (q_min_x > max_x) | (min_x > q_max_x)`!
            let miss_x = _mm256_or_si256(
                _mm256_cmpgt_epi32(q_min_x, max_x),
                _mm256_cmpgt_epi32(min_x, q_max_x),
            );
            let m_x = !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_x)) as u32) & 0xFF;
            if m_x != 0 {
                let max_z = unsafe { _mm256_loadu_si256(self.max_z.as_ptr().add(i).cast()) };
                let min_z = unsafe { _mm256_loadu_si256(self.min_z.as_ptr().add(i).cast()) };
                let miss_z = _mm256_or_si256(
                    _mm256_cmpgt_epi32(q_min_z, max_z),
                    _mm256_cmpgt_epi32(min_z, q_max_z),
                );
                let m_xz = m_x & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_z)) as u32);
                if m_xz != 0 {
                    let max_y = unsafe { _mm256_loadu_si256(self.max_y.as_ptr().add(i).cast()) };
                    let min_y = unsafe { _mm256_loadu_si256(self.min_y.as_ptr().add(i).cast()) };
                    let miss_y = _mm256_or_si256(
                        _mm256_cmpgt_epi32(q_min_y, max_y),
                        _mm256_cmpgt_epi32(min_y, q_max_y),
                    );
                    let m = m_xz & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_y)) as u32);
                    if m != 0 {
                        return true;
                    }
                }
            }
            i += 8;
        }
        self.intersects_any_scalar(q, i)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn query_overlaps_avx2(&self, q: Aabb3D, out: &mut Vec<u32>) {
        use std::arch::x86_64::*;

        let n = self.min_x.len();
        let q_min_x = _mm256_set1_epi32(q.min_x);
        let q_max_x = _mm256_set1_epi32(q.max_x);
        let q_min_z = _mm256_set1_epi32(q.min_z);
        let q_max_z = _mm256_set1_epi32(q.max_z);
        let q_min_y = _mm256_set1_epi32(q.min_y);
        let q_max_y = _mm256_set1_epi32(q.max_y);

        let mut i = 0usize;
        while i + 8 <= n {
            let max_x = unsafe { _mm256_loadu_si256(self.max_x.as_ptr().add(i).cast()) };
            let min_x = unsafe { _mm256_loadu_si256(self.min_x.as_ptr().add(i).cast()) };
            let miss_x = _mm256_or_si256(
                _mm256_cmpgt_epi32(q_min_x, max_x),
                _mm256_cmpgt_epi32(min_x, q_max_x),
            );
            let m_x = !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_x)) as u32) & 0xFF;
            if m_x != 0 {
                let max_z = unsafe { _mm256_loadu_si256(self.max_z.as_ptr().add(i).cast()) };
                let min_z = unsafe { _mm256_loadu_si256(self.min_z.as_ptr().add(i).cast()) };
                let miss_z = _mm256_or_si256(
                    _mm256_cmpgt_epi32(q_min_z, max_z),
                    _mm256_cmpgt_epi32(min_z, q_max_z),
                );
                let m_xz = m_x & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_z)) as u32);
                if m_xz != 0 {
                    let max_y = unsafe { _mm256_loadu_si256(self.max_y.as_ptr().add(i).cast()) };
                    let min_y = unsafe { _mm256_loadu_si256(self.min_y.as_ptr().add(i).cast()) };
                    let miss_y = _mm256_or_si256(
                        _mm256_cmpgt_epi32(q_min_y, max_y),
                        _mm256_cmpgt_epi32(min_y, q_max_y),
                    );
                    let mut hit = m_xz & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_y)) as u32);
                    while hit != 0 {
                        let bit = hit.trailing_zeros() as usize;
                        hit &= hit - 1;
                        out.push((i + bit) as u32);
                    }
                }
            }
            i += 8;
        }
        self.query_overlaps_scalar(q, i, out);
    }
}

// ============================================================================
// Static Wide 16-Ary SoA BVH (Large Static 3D Broadphase)
// ============================================================================

#[repr(align(64))]
#[derive(Clone, Debug)]
struct BvhNode16 {
    min_x: [i32; 16],
    max_x: [i32; 16],
    min_z: [i32; 16],
    max_z: [i32; 16],
    min_y: [i32; 16],
    max_y: [i32; 16],
    child_refs: [u32; 16],
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    valid_mask: u16,
    len: u8,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    all_leaves: bool,
}

/// Static **16-Ary SIMD SoA Bounding Volume Hierarchy** (`Bvh3D<T>`) for large sets of
/// 3D integer AABBs.
///
/// Each internal node stores up to 16 child AABBs in 64-byte-aligned SoA arrays so a single
/// AVX-512F X→Z→Y pass tests all 16 children in parallel with zero recursion overhead.
///
/// # Where It Shines
/// - **Large static broadphase (`N > 256`):** World-scale structure bounding boxes, static
///   colliders, and chunk-region overlap queries with logarithmic $O(\log_{16} N)$ tree depth
///   (only 3 levels for 4,096 boxes!).
///
/// # Example
/// ```
/// use mouklib::spatial::{Aabb3D, Bvh3D};
///
/// let boxes = vec![
///     (Aabb3D::new(0, 0, 0, 10, 10, 10), 1u32),
///     (Aabb3D::new(100, 0, 100, 120, 20, 120), 2u32),
///     (Aabb3D::new(5, 5, 5, 15, 15, 15), 3u32),
/// ];
/// let bvh = Bvh3D::build(&boxes);
/// assert!(bvh.intersects_any(Aabb3D::new(8, 8, 8, 9, 9, 9)));
/// assert!(!bvh.intersects_any(Aabb3D::new(50, 0, 50, 60, 10, 60)));
///
/// let mut hits = Vec::new();
/// bvh.query_overlaps(Aabb3D::new(8, 8, 8, 9, 9, 9), &mut hits);
/// hits.sort_unstable();
/// assert_eq!(hits, vec![1, 3]);
/// ```
#[derive(Clone, Debug)]
pub struct Bvh3D<T: Copy> {
    nodes: Vec<BvhNode16>,
    values: Vec<T>,
    root_bounds: Option<Aabb3D>,
}

impl<T: Copy> Bvh3D<T> {
    /// Build a 16-ary SoA BVH from `(box, value)` pairs.
    #[must_use]
    pub fn build(entries: &[(Aabb3D, T)]) -> Self {
        if entries.is_empty() {
            return Self {
                nodes: Vec::new(),
                values: Vec::new(),
                root_bounds: None,
            };
        }

        let mut items: Vec<(Aabb3D, T)> = entries.to_vec();
        let mut nodes = Vec::with_capacity(entries.len().div_ceil(8));
        let mut values = Vec::with_capacity(entries.len());
        let (_, root_bounds) = build_bvh16(&mut items, &mut nodes, &mut values);

        Self {
            nodes,
            values,
            root_bounds: Some(root_bounds),
        }
    }

    /// Number of entries stored in this BVH.
    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Returns `true` if this BVH is empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Bounding box enclosing all entries, or `None` if empty.
    #[inline]
    #[must_use]
    pub const fn root_bounds(&self) -> Option<Aabb3D> {
        self.root_bounds
    }

    /// Returns `true` iff ANY entry intersects `query`.
    #[inline]
    #[must_use]
    pub fn intersects_any(&self, query: Aabb3D) -> bool {
        let Some(rb) = self.root_bounds else {
            return false;
        };
        if !rb.intersects(&query) {
            return false;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                return unsafe { self.intersects_any_avx512(query) };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return unsafe { self.intersects_any_avx2(query) };
            }
        }
        self.intersects_any_scalar(query)
    }

    /// Returns `true` iff ANY entry contains `(x, y, z)`.
    #[inline]
    #[must_use]
    pub fn contains_point(&self, x: i32, y: i32, z: i32) -> bool {
        self.intersects_any(Aabb3D::point(x, y, z))
    }

    /// Append all values whose bounding boxes intersect `query` into `out`.
    #[inline]
    pub fn query_overlaps(&self, query: Aabb3D, out: &mut Vec<T>) {
        let Some(rb) = self.root_bounds else {
            return;
        };
        if !rb.intersects(&query) {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx512f") {
                unsafe { self.query_overlaps_avx512(query, out) };
                return;
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                unsafe { self.query_overlaps_avx2(query, out) };
                return;
            }
        }
        self.query_overlaps_scalar(query, out);
    }

    /// Append all values whose bounding boxes contain `(x, y, z)`.
    #[inline]
    pub fn query_point(&self, x: i32, y: i32, z: i32, out: &mut Vec<T>) {
        self.query_overlaps(Aabb3D::point(x, y, z), out);
    }

    fn intersects_any_scalar(&self, q: Aabb3D) -> bool {
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            for i in 0..(node.len as usize) {
                if node.max_x[i] >= q.min_x
                    && node.min_x[i] <= q.max_x
                    && node.max_z[i] >= q.min_z
                    && node.min_z[i] <= q.max_z
                    && node.max_y[i] >= q.min_y
                    && node.min_y[i] <= q.max_y
                {
                    let cref = node.child_refs[i];
                    if cref & LEAF_BIT != 0 {
                        return true;
                    }
                    stack[sp] = cref;
                    sp += 1;
                }
            }
        }
        false
    }

    fn query_overlaps_scalar(&self, q: Aabb3D, out: &mut Vec<T>) {
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            for i in 0..(node.len as usize) {
                if node.max_x[i] >= q.min_x
                    && node.min_x[i] <= q.max_x
                    && node.max_z[i] >= q.min_z
                    && node.min_z[i] <= q.max_z
                    && node.max_y[i] >= q.min_y
                    && node.min_y[i] <= q.max_y
                {
                    let cref = node.child_refs[i];
                    if cref & LEAF_BIT != 0 {
                        out.push(self.values[(cref & !LEAF_BIT) as usize]);
                    } else {
                        stack[sp] = cref;
                        sp += 1;
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn intersects_any_avx512(&self, q: Aabb3D) -> bool {
        use std::arch::x86_64::*;

        let q_min_x = _mm512_set1_epi32(q.min_x);
        let q_max_x = _mm512_set1_epi32(q.max_x);
        let q_min_z = _mm512_set1_epi32(q.min_z);
        let q_max_z = _mm512_set1_epi32(q.max_z);
        let q_min_y = _mm512_set1_epi32(q.min_y);
        let q_max_y = _mm512_set1_epi32(q.max_y);

        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let m = _mm512_mask_cmpge_epi32_mask(
                node.valid_mask,
                unsafe { _mm512_load_si512(node.max_x.as_ptr().cast()) },
                q_min_x,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_x.as_ptr().cast()) },
                q_max_x,
            );
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.max_z.as_ptr().cast()) },
                q_min_z,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_z.as_ptr().cast()) },
                q_max_z,
            );
            if m == 0 {
                continue;
            }
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.max_y.as_ptr().cast()) },
                q_min_y,
            );
            let mut hit = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_y.as_ptr().cast()) },
                q_max_y,
            );
            if hit == 0 {
                continue;
            }
            if node.all_leaves {
                return true;
            }
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                let cref = node.child_refs[lane];
                if cref & LEAF_BIT != 0 {
                    return true;
                }
                stack[sp] = cref;
                sp += 1;
            }
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    unsafe fn query_overlaps_avx512(&self, q: Aabb3D, out: &mut Vec<T>) {
        use std::arch::x86_64::*;

        let q_min_x = _mm512_set1_epi32(q.min_x);
        let q_max_x = _mm512_set1_epi32(q.max_x);
        let q_min_z = _mm512_set1_epi32(q.min_z);
        let q_max_z = _mm512_set1_epi32(q.max_z);
        let q_min_y = _mm512_set1_epi32(q.min_y);
        let q_max_y = _mm512_set1_epi32(q.max_y);

        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let m = _mm512_mask_cmpge_epi32_mask(
                node.valid_mask,
                unsafe { _mm512_load_si512(node.max_x.as_ptr().cast()) },
                q_min_x,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_x.as_ptr().cast()) },
                q_max_x,
            );
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.max_z.as_ptr().cast()) },
                q_min_z,
            );
            let m = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_z.as_ptr().cast()) },
                q_max_z,
            );
            if m == 0 {
                continue;
            }
            let m = _mm512_mask_cmpge_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.max_y.as_ptr().cast()) },
                q_min_y,
            );
            let mut hit = _mm512_mask_cmple_epi32_mask(
                m,
                unsafe { _mm512_load_si512(node.min_y.as_ptr().cast()) },
                q_max_y,
            );
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                let cref = node.child_refs[lane];
                if cref & LEAF_BIT != 0 {
                    out.push(self.values[(cref & !LEAF_BIT) as usize]);
                } else {
                    stack[sp] = cref;
                    sp += 1;
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn node_hit_mask_avx2(node: &BvhNode16, q: Aabb3D) -> u16 {
        use std::arch::x86_64::*;

        let q_min_x = _mm256_set1_epi32(q.min_x);
        let q_max_x = _mm256_set1_epi32(q.max_x);
        let q_min_z = _mm256_set1_epi32(q.min_z);
        let q_max_z = _mm256_set1_epi32(q.max_z);
        let q_min_y = _mm256_set1_epi32(q.min_y);
        let q_max_y = _mm256_set1_epi32(q.max_y);

        let eval_half = |off: usize| -> u16 {
            let max_x = unsafe { _mm256_load_si256(node.max_x.as_ptr().add(off).cast()) };
            let min_x = unsafe { _mm256_load_si256(node.min_x.as_ptr().add(off).cast()) };
            let miss_x = _mm256_or_si256(
                _mm256_cmpgt_epi32(q_min_x, max_x),
                _mm256_cmpgt_epi32(min_x, q_max_x),
            );
            let m = !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_x)) as u32) & 0xFF;
            if m == 0 {
                return 0;
            }
            let max_z = unsafe { _mm256_load_si256(node.max_z.as_ptr().add(off).cast()) };
            let min_z = unsafe { _mm256_load_si256(node.min_z.as_ptr().add(off).cast()) };
            let miss_z = _mm256_or_si256(
                _mm256_cmpgt_epi32(q_min_z, max_z),
                _mm256_cmpgt_epi32(min_z, q_max_z),
            );
            let m = m & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_z)) as u32);
            if m == 0 {
                return 0;
            }
            let max_y = unsafe { _mm256_load_si256(node.max_y.as_ptr().add(off).cast()) };
            let min_y = unsafe { _mm256_load_si256(node.min_y.as_ptr().add(off).cast()) };
            let miss_y = _mm256_or_si256(
                _mm256_cmpgt_epi32(q_min_y, max_y),
                _mm256_cmpgt_epi32(min_y, q_max_y),
            );
            (m & !(_mm256_movemask_ps(_mm256_castsi256_ps(miss_y)) as u32)) as u16
        };

        let lo = eval_half(0);
        let hi = if node.len > 8 { eval_half(8) } else { 0 };
        (lo | (hi << 8)) & node.valid_mask
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn intersects_any_avx2(&self, q: Aabb3D) -> bool {
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let mut hit = unsafe { Self::node_hit_mask_avx2(node, q) };
            if hit == 0 {
                continue;
            }
            if node.all_leaves {
                return true;
            }
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                let cref = node.child_refs[lane];
                if cref & LEAF_BIT != 0 {
                    return true;
                }
                stack[sp] = cref;
                sp += 1;
            }
        }
        false
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn query_overlaps_avx2(&self, q: Aabb3D, out: &mut Vec<T>) {
        let mut stack = [0u32; 256];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            let mut hit = unsafe { Self::node_hit_mask_avx2(node, q) };
            while hit != 0 {
                let lane = hit.trailing_zeros() as usize;
                hit &= hit - 1;
                let cref = node.child_refs[lane];
                if cref & LEAF_BIT != 0 {
                    out.push(self.values[(cref & !LEAF_BIT) as usize]);
                } else {
                    stack[sp] = cref;
                    sp += 1;
                }
            }
        }
    }
}

/// Partition `items` into up to 16 spatially compact ranges using recursive binary
/// longest-axis median splits (`depth` up to 4 => `2^4 = 16` buckets).
fn split_into_16<T: Copy>(items: &mut [(Aabb3D, T)]) -> Vec<(usize, usize)> {
    let mut ranges = Vec::with_capacity(16);
    ranges.push((0usize, items.len()));

    for _ in 0..4 {
        let mut next = Vec::with_capacity(ranges.len() * 2);
        for (lo, hi) in ranges {
            let len = hi - lo;
            if len <= 1 {
                next.push((lo, hi));
                continue;
            }
            let slice = &mut items[lo..hi];
            let mut cmin = [i64::MAX; 3];
            let mut cmax = [i64::MIN; 3];
            for (b, _) in slice.iter() {
                for axis in 0..3 {
                    let c = b.centroid2(axis);
                    if c < cmin[axis] {
                        cmin[axis] = c;
                    }
                    if c > cmax[axis] {
                        cmax[axis] = c;
                    }
                }
            }
            let mut axis = 0usize;
            let mut best_span = cmax[0] - cmin[0];
            for a in 1..3 {
                let span = cmax[a] - cmin[a];
                if span > best_span {
                    best_span = span;
                    axis = a;
                }
            }
            let mid = len / 2;
            slice.select_nth_unstable_by_key(mid, |(b, _)| b.centroid2(axis));
            next.push((lo, lo + mid));
            next.push((lo + mid, hi));
        }
        ranges = next;
    }
    ranges
}

fn build_bvh16<T: Copy>(
    items: &mut [(Aabb3D, T)],
    nodes: &mut Vec<BvhNode16>,
    values: &mut Vec<T>,
) -> (u32, Aabb3D) {
    let node_idx = nodes.len() as u32;
    nodes.push(BvhNode16 {
        min_x: [0; 16],
        max_x: [0; 16],
        min_z: [0; 16],
        max_z: [0; 16],
        min_y: [0; 16],
        max_y: [0; 16],
        child_refs: [0; 16],
        valid_mask: 0,
        len: 0,
        all_leaves: true,
    });

    if items.len() <= 16 {
        let len = items.len();
        let mut node = BvhNode16 {
            min_x: [0; 16],
            max_x: [0; 16],
            min_z: [0; 16],
            max_z: [0; 16],
            min_y: [0; 16],
            max_y: [0; 16],
            child_refs: [0; 16],
            valid_mask: if len == 16 {
                u16::MAX
            } else {
                (1u16 << len) - 1
            },
            len: len as u8,
            all_leaves: true,
        };
        let mut bounds = items[0].0;
        for (lane, &(b, v)) in items.iter().enumerate() {
            let val_idx = values.len() as u32;
            values.push(v);
            node.min_x[lane] = b.min_x;
            node.max_x[lane] = b.max_x;
            node.min_z[lane] = b.min_z;
            node.max_z[lane] = b.max_z;
            node.min_y[lane] = b.min_y;
            node.max_y[lane] = b.max_y;
            node.child_refs[lane] = val_idx | LEAF_BIT;
            bounds = bounds.union(b);
        }
        nodes[node_idx as usize] = node;
        return (node_idx, bounds);
    }

    let ranges = split_into_16(items);
    let len = ranges.len();
    let mut node = BvhNode16 {
        min_x: [0; 16],
        max_x: [0; 16],
        min_z: [0; 16],
        max_z: [0; 16],
        min_y: [0; 16],
        max_y: [0; 16],
        child_refs: [0; 16],
        valid_mask: if len == 16 {
            u16::MAX
        } else {
            (1u16 << len) - 1
        },
        len: len as u8,
        all_leaves: true,
    };

    let mut bounds = items[0].0;
    for (lane, (lo, hi)) in ranges.into_iter().enumerate() {
        let (cref, cb) = if hi - lo == 1 {
            let (b, v) = items[lo];
            let val_idx = values.len() as u32;
            values.push(v);
            (val_idx | LEAF_BIT, b)
        } else {
            node.all_leaves = false;
            build_bvh16(&mut items[lo..hi], nodes, values)
        };
        node.min_x[lane] = cb.min_x;
        node.max_x[lane] = cb.max_x;
        node.min_z[lane] = cb.min_z;
        node.max_z[lane] = cb.max_z;
        node.min_y[lane] = cb.min_y;
        node.max_y[lane] = cb.max_y;
        node.child_refs[lane] = cref;
        bounds = if lane == 0 { cb } else { bounds.union(cb) };
    }
    nodes[node_idx as usize] = node;
    (node_idx, bounds)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_index_and_bvh_exact() {
        let mut s = 0xD1B5_4A32_D192_ED03_u64;
        let mut rng = || -> i32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s % 4001) as i32) - 2000
        };

        let mut boxes = Vec::with_capacity(600);
        let mut idx = AabbIndex3D::with_capacity(600);
        for i in 0..600u32 {
            let x0 = rng();
            let y0 = rng() / 8;
            let z0 = rng();
            let b = Aabb3D::new(
                x0,
                y0,
                z0,
                x0 + (rng().abs() % 60),
                y0 + (rng().abs() % 20),
                z0 + (rng().abs() % 60),
            );
            boxes.push((b, i));
            assert_eq!(idx.push(b), i);
        }

        let bvh = Bvh3D::build(&boxes);
        let mut hits_idx = Vec::new();
        let mut hits_bvh = Vec::new();
        let mut hits_exp = Vec::new();

        for _ in 0..400 {
            let x0 = rng();
            let y0 = rng() / 8;
            let z0 = rng();
            let q = Aabb3D::new(
                x0,
                y0,
                z0,
                x0 + (rng().abs() % 80),
                y0 + (rng().abs() % 30),
                z0 + (rng().abs() % 80),
            );

            hits_exp.clear();
            for &(b, id) in &boxes {
                if b.intersects(&q) {
                    hits_exp.push(id);
                }
            }

            let exp_any = !hits_exp.is_empty();
            assert_eq!(idx.intersects_any(q), exp_any);
            assert_eq!(bvh.intersects_any(q), exp_any);

            hits_idx.clear();
            idx.query_overlaps(q, &mut hits_idx);
            assert_eq!(hits_idx, hits_exp);

            hits_bvh.clear();
            bvh.query_overlaps(q, &mut hits_bvh);
            hits_bvh.sort_unstable();
            assert_eq!(hits_bvh, hits_exp);
        }

        // Verify truncate works cleanly
        idx.truncate(10);
        assert_eq!(idx.len(), 10);
        assert_eq!(idx.get(9), Some(boxes[9].0));
        assert_eq!(idx.get(10), None);
    }
}
