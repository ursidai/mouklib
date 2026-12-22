//! Compact & dynamic graph storage, incremental DAG cycle detection, and fast graph kernels.
//!
//! This module pairs cache-friendly graph storage with battle-tested iterative algorithms
//! that compose directly with [`crate::ops::intersect_sorted_u32`]:
//!
//! 1. **[`CsrGraph`]** — Immutable flat Compressed Sparse Row graph with sorted
//!    neighborhoods, AVX2/AVX-512 SIMD common-neighbor intersection, and degree-oriented
//!    L1/L2-bitset triangle counting (Schank–Wagner).
//! 2. **[`PackedGraph`]** — Dynamic sorted-block adjacency graph inspired by
//!    **Sortledton** (*VLDB '22*) and **CPMA** (*PPoPP '24*): stores small neighborhoods
//!    as contiguous sorted `Vec<u32>` (CSR scan speed) and transparently promotes
//!    high-degree hubs into 64-element sorted blocks so hub mutations stay sublinear.
//! 3. **[`DynamicDag`]** — Bidirectional **Pearce–Kelly / Bender–Fineman–Gilbert–Tarjan**
//!    (*JEA '06* / *TALG '15*) incremental cycle detection & strict topological order
//!    maintenance with optional warm-start order hints (*McCauley et al., 2024*).
//! 4. **Iterative Tarjan [`bridges`], [`articulation_points`], & [`biconnected_components`]** —
//!    Zero-recursion $O(V + E)$ fault-point analysis (safe on million-node lines).
//! 5. **[`dijkstra_radix`]** — 65-bucket hardware-`lzcnt` **Monotone Radix-Heap Dijkstra**
//!    outperforming binary-heap implementations on integer-weighted shortest paths.
//!
//! # Where to Use What
//! | Type / Function | Best For | Avoid When |
//! |---|---|---|
//! | [`CsrGraph`] | Read-heavy analytics, SIMD triangle counting, Dijkstra, Tarjan bridges/BCC | Frequent edge insertions/deletions (use [`PackedGraph`]) |
//! | [`PackedGraph`] | Mutable graphs with sorted neighborhoods, fast neighbor scans & SIMD intersections | Need $O(\log V)$ dynamic connectivity queries (use [`crate::dynamic_graph::DynamicGraph`]) |
//! | [`DynamicDag`] | Incremental dependency graphs, plugin call-graph verification, recipe cycle checks, build DAGs | One-shot static toposort on a frozen graph |
//! | [`dijkstra_radix`] | Non-negative `u64` edge-weighted shortest paths (routing, cable loss, grid pathfinding) | Negative weights or floating-point weights |

use crate::image::{ImageError, Load, Mappable, SharedSlice, Store};
use crate::ops;

const NONE: u32 = u32::MAX;
const BLOCK_CAP: usize = 64;

// ============================================================================
// 1. Flat Compressed Sparse Row Graph (CsrGraph) + SIMD Intersections
// ============================================================================

/// Immutable flat Compressed Sparse Row (**CSR**) graph with strictly sorted,
/// deduplicated adjacency lists and optional `u64` edge weights.
///
/// # Where It Shines
/// - **Zero pointer chasing:** All adjacency lists live in one contiguous `Vec<u32>`.
/// - **Fast neighbor intersection & triangle counting:** [`Self::common_neighbors_into`]
///   dispatches to [`crate::ops::intersect_sorted_u32`], [`Self::common_neighbors_count`]
///   uses a zero-write AVX-512/AVX2 kernel, and [`Self::count_triangles`] uses degree-oriented
///   L1/L2-bitset probing (Schank–Wagner, $O(m \cdot \alpha(G))$).
/// - **Fast shortest paths & fault analysis:** Feeds directly into [`dijkstra_radix`],
///   [`bridges`], [`articulation_points`], and [`biconnected_components`].
///
/// # Example
/// ```
/// use mouklib::graph::{CsrGraph, bridges, dijkstra_radix};
///
/// // Two triangles joined by bridge (2, 3)
/// let g = CsrGraph::from_undirected_edges(6, &[
///     (0, 1), (1, 2), (2, 0),
///     (2, 3),
///     (3, 4), (4, 5), (5, 3),
/// ]);
/// assert_eq!(g.count_triangles(), 2);
/// assert_eq!(bridges(&g), vec![(2, 3)]);
///
/// let gw = CsrGraph::from_weighted_directed_edges(4, &[
///     (0, 1, 5), (1, 2, 3), (0, 2, 10), (2, 3, 2),
/// ]);
/// let (dist, _parent) = dijkstra_radix(&gw, 0);
/// assert_eq!(dist, vec![0, 5, 8, 10]);
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CsrGraph {
    offsets: SharedSlice<u32>,
    neighbors: SharedSlice<u32>,
    weights: Option<SharedSlice<u64>>,
}

impl Mappable for CsrGraph {
    const KIND: [u8; 4] = *b"CSRG";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.offsets.len() as u64);
        out.word(self.neighbors.len() as u64);
        out.word(self.weights.is_some() as u64);
        out.slice(&self.offsets);
        out.slice(&self.neighbors);
        if let Some(w) = &self.weights {
            out.slice(w);
        }
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let (offsets, edges, weighted) = (from.size()?, from.size()?, from.word()?);
        if offsets == 0 || weighted > 1 {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            offsets: from.slice(offsets)?,
            neighbors: from.slice(edges)?,
            weights: (weighted == 1).then(|| from.slice(edges)).transpose()?,
        })
    }
}

impl CsrGraph {
    /// Build an unweighted **undirected** CSR graph from `(u, v)` edge pairs.
    /// Self-loops and duplicate edges are ignored; each vertex's neighbors are sorted.
    pub fn from_undirected_edges(num_vertices: usize, edges: &[(u32, u32)]) -> Self {
        let mut deg = vec![0u32; num_vertices];
        for &(u, v) in edges {
            if u != v {
                deg[u as usize] += 1;
                deg[v as usize] += 1;
            }
        }
        let mut offsets = vec![0u32; num_vertices + 1];
        for i in 0..num_vertices {
            offsets[i + 1] = offsets[i] + deg[i];
        }
        let mut raw = vec![0u32; offsets[num_vertices] as usize];
        let mut cur = offsets[..num_vertices].to_vec();
        for &(u, v) in edges {
            if u != v {
                raw[cur[u as usize] as usize] = v;
                cur[u as usize] += 1;
                raw[cur[v as usize] as usize] = u;
                cur[v as usize] += 1;
            }
        }
        Self::compact_sorted(num_vertices, &offsets, &mut raw)
    }

    /// Build an unweighted **directed** CSR graph from `(u, v)` edge pairs.
    /// Duplicate edges are deduplicated; each vertex's outgoing list is sorted.
    pub fn from_directed_edges(num_vertices: usize, edges: &[(u32, u32)]) -> Self {
        let mut deg = vec![0u32; num_vertices];
        for &(u, _) in edges {
            deg[u as usize] += 1;
        }
        let mut offsets = vec![0u32; num_vertices + 1];
        for i in 0..num_vertices {
            offsets[i + 1] = offsets[i] + deg[i];
        }
        let mut raw = vec![0u32; offsets[num_vertices] as usize];
        let mut cur = offsets[..num_vertices].to_vec();
        for &(u, v) in edges {
            raw[cur[u as usize] as usize] = v;
            cur[u as usize] += 1;
        }
        Self::compact_sorted(num_vertices, &offsets, &mut raw)
    }

    fn compact_sorted(num_vertices: usize, offsets: &[u32], raw: &mut [u32]) -> Self {
        let mut new_offsets = vec![0u32; num_vertices + 1];
        let mut neighbors = Vec::with_capacity(raw.len());
        for u in 0..num_vertices {
            let s = offsets[u] as usize;
            let e = offsets[u + 1] as usize;
            let slice = &mut raw[s..e];
            slice.sort_unstable();
            let mut prev = NONE;
            for &v in slice.iter() {
                if v != prev {
                    neighbors.push(v);
                    prev = v;
                }
            }
            new_offsets[u + 1] = neighbors.len() as u32;
        }
        Self {
            offsets: new_offsets.into(),
            neighbors: neighbors.into(),
            weights: None,
        }
    }

    /// Build a weighted **directed** CSR graph from `(u, v, weight)` tuples.
    /// If duplicate `(u, v)` edges are passed, the minimum weight is kept.
    pub fn from_weighted_directed_edges(num_vertices: usize, edges: &[(u32, u32, u64)]) -> Self {
        let mut buckets: Vec<Vec<(u32, u64)>> = vec![Vec::new(); num_vertices];
        for &(u, v, w) in edges {
            buckets[u as usize].push((v, w));
        }
        Self::from_weighted_buckets(buckets)
    }

    /// Build a weighted **undirected** CSR graph from `(u, v, weight)` tuples.
    pub fn from_weighted_undirected_edges(num_vertices: usize, edges: &[(u32, u32, u64)]) -> Self {
        let mut buckets: Vec<Vec<(u32, u64)>> = vec![Vec::new(); num_vertices];
        for &(u, v, w) in edges {
            if u != v {
                buckets[u as usize].push((v, w));
                buckets[v as usize].push((u, w));
            }
        }
        Self::from_weighted_buckets(buckets)
    }

    fn from_weighted_buckets(mut buckets: Vec<Vec<(u32, u64)>>) -> Self {
        let n = buckets.len();
        let total: usize = buckets.iter().map(Vec::len).sum();
        let mut offsets = vec![0u32; n + 1];
        let mut neighbors = Vec::with_capacity(total);
        let mut weights = Vec::with_capacity(total);
        for (u, list) in buckets.iter_mut().enumerate() {
            list.sort_unstable();
            for &(v, w) in list.iter() {
                if neighbors.len() > offsets[u] as usize && *neighbors.last().unwrap() == v {
                    // Already sorted ascending by `(v, w)` so first entry has min weight.
                    continue;
                }
                neighbors.push(v);
                weights.push(w);
            }
            offsets[u + 1] = neighbors.len() as u32;
        }
        Self {
            offsets: offsets.into(),
            neighbors: neighbors.into(),
            weights: Some(weights.into()),
        }
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Total number of directed adjacency entries (twice edge count for undirected graphs).
    #[inline]
    pub fn num_directed_edges(&self) -> usize {
        self.neighbors.len()
    }

    /// Sorted neighbor slice of vertex `u` in $O(1)$.
    #[inline]
    pub fn neighbors(&self, u: u32) -> &[u32] {
        let s = self.offsets[u as usize] as usize;
        let e = self.offsets[u as usize + 1] as usize;
        &self.neighbors[s..e]
    }

    /// Parallel edge weight slice for vertex `u` (if weighted).
    #[inline]
    pub fn edge_weights(&self, u: u32) -> Option<&[u64]> {
        let w = self.weights.as_ref()?;
        let s = self.offsets[u as usize] as usize;
        let e = self.offsets[u as usize + 1] as usize;
        Some(&w[s..e])
    }

    /// Degree (out-degree) of vertex `u` in $O(1)$.
    #[inline]
    pub fn degree(&self, u: u32) -> usize {
        let u = u as usize;
        (self.offsets[u + 1] - self.offsets[u]) as usize
    }

    /// Check whether directed edge `(u, v)` exists in $O(\log \deg(u))$.
    #[inline]
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        self.neighbors(u).binary_search(&v).is_ok()
    }

    /// Compute sorted common neighbors of `u` and `v` into `out` using runtime AVX2/AVX-512
    /// [`crate::ops::intersect_sorted_u32`].
    #[inline]
    pub fn common_neighbors_into(&self, u: u32, v: u32, out: &mut Vec<u32>) -> usize {
        let a = self.neighbors(u);
        let b = self.neighbors(v);
        out.clear();
        ops::intersect_sorted_u32(a, b, out)
    }

    /// Count common neighbors of `u` and `v` using zero-allocation SIMD sorted intersection.
    #[inline]
    pub fn common_neighbors_count(&self, u: u32, v: u32) -> usize {
        intersect_count_u32(self.neighbors(u), self.neighbors(v))
    }

    /// Exact triangle count for an **undirected** CSR graph using **degree orientation**
    /// ($O(m \cdot \alpha(G))$) + branchless L1/L2-resident bitset probing (Schank–Wagner).
    ///
    /// Uses a sparse-cleared 1-bit-per-vertex bitset (`V / 8` bytes — just 500 bytes for
    /// 4,000 vertices, 125 KiB for 1,000,000 vertices) so every edge `u -> v` probes `v`'s
    /// outgoing neighbors in 2 instructions with zero binary searches and zero branches.
    pub fn count_triangles(&self) -> u64 {
        let n = self.num_vertices();
        if n < 3 {
            return 0;
        }
        // Orient every edge from lower degree to higher degree (tie-break by vertex ID).
        let mut dag_offsets = vec![0u32; n + 1];
        let mut degs = vec![0u32; n];
        for (u, d) in degs.iter_mut().enumerate() {
            *d = self.offsets[u + 1] - self.offsets[u];
        }
        let mut dag_adj = Vec::with_capacity(self.neighbors.len() / 2);
        for u in 0..n {
            let du = degs[u];
            let s = self.offsets[u] as usize;
            let e = self.offsets[u + 1] as usize;
            for &v in &self.neighbors[s..e] {
                let dv = degs[v as usize];
                if du < dv || (du == dv && (u as u32) < v) {
                    dag_adj.push(v);
                }
            }
            dag_offsets[u + 1] = dag_adj.len() as u32;
        }

        // 1-bit-per-vertex L1/L2-resident bitset (sparse-cleared per vertex `u`).
        let mut bits = vec![0u64; n.div_ceil(64)];
        let mut triangles = 0u64;
        for u in 0..n {
            let su = dag_offsets[u] as usize;
            let eu = dag_offsets[u + 1] as usize;
            let nu = &dag_adj[su..eu];
            if nu.len() < 2 {
                continue;
            }
            for &w in nu {
                let wi = w as usize;
                // SAFETY: `w < n`, so `wi >> 6 < bits.len()`.
                unsafe {
                    *bits.get_unchecked_mut(wi >> 6) |= 1u64 << (wi & 63);
                }
            }
            for &v in nu {
                let sv = dag_offsets[v as usize] as usize;
                let ev = dag_offsets[v as usize + 1] as usize;
                let nv = &dag_adj[sv..ev];
                for &w in nv {
                    let wi = w as usize;
                    // SAFETY: `w < n`, so `wi >> 6 < bits.len()`.
                    let word = unsafe { *bits.get_unchecked(wi >> 6) };
                    triangles += (word >> (wi & 63)) & 1;
                }
            }
            for &w in nu {
                let wi = w as usize;
                // SAFETY: `w < n`, so `wi >> 6 < bits.len()`.
                unsafe {
                    *bits.get_unchecked_mut(wi >> 6) = 0;
                }
            }
        }
        triangles
    }
}

/// Zero-write sorted-slice intersection count with runtime AVX-512 / AVX2 dispatch.
#[inline]
fn intersect_count_u32(a: &[u32], b: &[u32]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            return unsafe { intersect_count_avx512(a, b) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { intersect_count_avx2(a, b) };
        }
    }
    intersect_count_scalar(a, b)
}

#[inline(always)]
fn intersect_count_scalar(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut cnt) = (0usize, 0usize, 0usize);
    let (na, nb) = (a.len(), b.len());
    while i < na && j < nb {
        let va = unsafe { *a.get_unchecked(i) };
        let vb = unsafe { *b.get_unchecked(j) };
        cnt += usize::from(va == vb);
        i += usize::from(va <= vb);
        j += usize::from(va >= vb);
    }
    cnt
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn intersect_count_avx512(a: &[u32], b: &[u32]) -> usize {
    use std::arch::x86_64::*;
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let ns = small.len();
    let nl = large.len();
    if ns == 0 || nl == 0 {
        return 0;
    }
    if unsafe { *small.get_unchecked(ns - 1) < *large.get_unchecked(0) }
        || unsafe { *large.get_unchecked(nl - 1) < *small.get_unchecked(0) }
    {
        return 0;
    }
    let mut cnt = 0usize;
    let mut j = 0usize;
    let mut i = 0usize;

    while j + 16 <= nl && i < ns {
        let b_max = unsafe { *large.get_unchecked(j + 15) };
        let b_min = unsafe { *large.get_unchecked(j) };
        while i < ns && unsafe { *small.get_unchecked(i) } < b_min {
            i += 1;
        }
        if i >= ns {
            break;
        }
        if unsafe { *small.get_unchecked(i) } > b_max {
            j += 16;
            continue;
        }
        let vb = unsafe { _mm512_loadu_si512(large.as_ptr().add(j).cast()) };
        while i < ns {
            let x = unsafe { *small.get_unchecked(i) };
            if x > b_max {
                break;
            }
            let vx = _mm512_set1_epi32(x as i32);
            let mask = _mm512_cmpeq_epi32_mask(vx, vb);
            cnt += usize::from(mask != 0);
            i += 1;
        }
        j += 16;
    }
    if i < ns && j < nl {
        cnt += intersect_count_scalar(&small[i..], &large[j..]);
    }
    cnt
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn intersect_count_avx2(a: &[u32], b: &[u32]) -> usize {
    use std::arch::x86_64::*;
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let ns = small.len();
    let nl = large.len();
    if ns == 0 || nl == 0 {
        return 0;
    }
    if unsafe { *small.get_unchecked(ns - 1) < *large.get_unchecked(0) }
        || unsafe { *large.get_unchecked(nl - 1) < *small.get_unchecked(0) }
    {
        return 0;
    }
    let mut cnt = 0usize;
    let mut i = 0usize;
    let mut j = 0usize;
    while j + 8 <= nl && i < ns {
        let b_min = unsafe { *large.get_unchecked(j) };
        let b_max = unsafe { *large.get_unchecked(j + 7) };
        while i < ns && unsafe { *small.get_unchecked(i) } < b_min {
            i += 1;
        }
        if i >= ns {
            break;
        }
        if unsafe { *small.get_unchecked(i) } > b_max {
            j += 8;
            continue;
        }
        let vb = unsafe { _mm256_loadu_si256(large.as_ptr().add(j).cast()) };
        while i < ns {
            let x = unsafe { *small.get_unchecked(i) };
            if x > b_max {
                break;
            }
            let vx = _mm256_set1_epi32(x as i32);
            let cmp = _mm256_cmpeq_epi32(vx, vb);
            let mask = _mm256_movemask_ps(_mm256_castsi256_ps(cmp));
            cnt += usize::from(mask != 0);
            i += 1;
        }
        j += 8;
    }
    if i < ns && j < nl {
        cnt += intersect_count_scalar(&small[i..], &large[j..]);
    }
    cnt
}

// ============================================================================
// 2. Dynamic Sorted-Block PackedGraph (Sortledton VLDB '22 / CPMA PPoPP '24)
// ============================================================================

#[derive(Clone, Debug)]
enum AdjList {
    /// Small/medium neighborhoods (`<= BLOCK_CAP`): single contiguous sorted `Vec<u32>`.
    Inline(Vec<u32>),
    /// High-degree hubs: sorted 64-element blocks + separator max-keys for $O(\log B + 64)$ updates.
    Blocks {
        max_keys: Vec<u32>,
        blocks: Vec<Vec<u32>>,
        len: usize,
    },
}

impl Default for AdjList {
    #[inline]
    fn default() -> Self {
        Self::Inline(Vec::new())
    }
}

impl AdjList {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Inline(v) => v.len(),
            Self::Blocks { len, .. } => *len,
        }
    }

    #[inline]
    fn contains(&self, v: u32) -> bool {
        match self {
            Self::Inline(arr) => arr.binary_search(&v).is_ok(),
            Self::Blocks {
                max_keys, blocks, ..
            } => {
                let bidx = max_keys.partition_point(|&m| m < v);
                bidx < blocks.len() && blocks[bidx].binary_search(&v).is_ok()
            }
        }
    }

    fn insert(&mut self, v: u32) -> bool {
        match self {
            Self::Inline(arr) => {
                let idx = arr.partition_point(|&x| x < v);
                if idx < arr.len() && arr[idx] == v {
                    return false;
                }
                if arr.len() < BLOCK_CAP {
                    arr.insert(idx, v);
                    return true;
                }
                // Promote to 2 sorted blocks of size ~32!
                let mut right = arr.split_off(BLOCK_CAP / 2);
                let mut left = std::mem::take(arr);
                if idx <= BLOCK_CAP / 2 {
                    left.insert(idx, v);
                } else {
                    right.insert(idx - BLOCK_CAP / 2, v);
                }
                let max_keys = vec![*left.last().unwrap(), *right.last().unwrap()];
                let len = left.len() + right.len();
                *self = Self::Blocks {
                    max_keys,
                    blocks: vec![left, right],
                    len,
                };
                true
            }
            Self::Blocks {
                max_keys,
                blocks,
                len,
            } => {
                let mut bidx = max_keys.partition_point(|&m| m < v);
                if bidx == blocks.len() {
                    bidx = blocks.len() - 1;
                }
                let blk = &mut blocks[bidx];
                let idx = blk.partition_point(|&x| x < v);
                if idx < blk.len() && blk[idx] == v {
                    return false;
                }
                if blk.len() < BLOCK_CAP {
                    blk.insert(idx, v);
                    max_keys[bidx] = *blk.last().unwrap();
                    *len += 1;
                    return true;
                }
                // Split full block into two ~32-element blocks.
                let mid = blk.len() / 2;
                let mut right = blk.split_off(mid);
                if idx <= mid {
                    blk.insert(idx, v);
                } else {
                    right.insert(idx - mid, v);
                }
                max_keys[bidx] = *blk.last().unwrap();
                let rmax = *right.last().unwrap();
                max_keys.insert(bidx + 1, rmax);
                blocks.insert(bidx + 1, right);
                *len += 1;
                true
            }
        }
    }

    fn remove(&mut self, v: u32) -> bool {
        match self {
            Self::Inline(arr) => {
                let Ok(idx) = arr.binary_search(&v) else {
                    return false;
                };
                arr.remove(idx);
                true
            }
            Self::Blocks {
                max_keys,
                blocks,
                len,
            } => {
                let bidx = max_keys.partition_point(|&m| m < v);
                if bidx >= blocks.len() {
                    return false;
                }
                let Ok(idx) = blocks[bidx].binary_search(&v) else {
                    return false;
                };
                blocks[bidx].remove(idx);
                *len -= 1;
                if blocks[bidx].is_empty() {
                    blocks.remove(bidx);
                    max_keys.remove(bidx);
                } else {
                    max_keys[bidx] = *blocks[bidx].last().unwrap();
                }
                if blocks.len() == 1 {
                    let single = blocks.pop().unwrap();
                    *self = Self::Inline(single);
                } else if blocks.is_empty() {
                    *self = Self::Inline(Vec::new());
                }
                true
            }
        }
    }

    fn for_each(&self, mut f: impl FnMut(u32)) {
        match self {
            Self::Inline(arr) => {
                for &x in arr {
                    f(x);
                }
            }
            Self::Blocks { blocks, .. } => {
                for blk in blocks {
                    for &x in blk {
                        f(x);
                    }
                }
            }
        }
    }

    fn copy_into(&self, out: &mut Vec<u32>) {
        match self {
            Self::Inline(arr) => out.extend_from_slice(arr),
            Self::Blocks { blocks, .. } => {
                for blk in blocks {
                    out.extend_from_slice(blk);
                }
            }
        }
    }
}

/// Dynamic sorted-block adjacency graph inspired by **Sortledton** (*VLDB '22*) and
/// **CPMA** (*PPoPP '24*).
///
/// # Where It Shines
/// - **Best of CSR and dynamic trees:** Vertices with degree $\le 64$ store a single
///   contiguous sorted `Vec<u32>` (giving CSR-speed sequential scans and direct AVX2/AVX-512
///   [`crate::ops::intersect_sorted_u32`] intersections); high-degree hubs automatically
///   promote to sorted 64-element blocks so edge insertions/deletions stay $O(\log(\deg/64) + 64)$
///   instead of $O(\deg)$ `memmove`.
/// - **Instant freeze to [`CsrGraph`]:** [`Self::to_csr`] builds a flat CSR in one linear pass
///   without re-sorting any neighborhood.
///
/// # Example
/// ```
/// use mouklib::graph::PackedGraph;
///
/// let mut pg = PackedGraph::new(5);
/// pg.insert_undirected(0, 1);
/// pg.insert_undirected(0, 2);
/// pg.insert_undirected(1, 2);
/// pg.insert_undirected(1, 3);
/// pg.insert_undirected(2, 3);
///
/// assert_eq!(pg.common_neighbors_count(1, 2), 2); // vertices 0 and 3
/// let csr = pg.to_csr();
/// assert_eq!(csr.count_triangles(), 2);
/// ```
#[derive(Clone, Debug)]
pub struct PackedGraph {
    adj: Vec<AdjList>,
    directed_edges: usize,
}

impl PackedGraph {
    /// Create an empty mutable graph with `num_vertices` vertices.
    pub fn new(num_vertices: usize) -> Self {
        Self {
            adj: vec![AdjList::default(); num_vertices],
            directed_edges: 0,
        }
    }

    /// Add a new isolated vertex and return its ID.
    pub fn add_vertex(&mut self) -> u32 {
        let v = self.adj.len() as u32;
        self.adj.push(AdjList::default());
        v
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.adj.len()
    }

    /// Total directed adjacency entries.
    #[inline]
    pub fn num_directed_edges(&self) -> usize {
        self.directed_edges
    }

    /// Insert directed edge `u -> v`. Returns `true` if newly inserted.
    #[inline]
    pub fn insert_directed(&mut self, u: u32, v: u32) -> bool {
        if self.adj[u as usize].insert(v) {
            self.directed_edges += 1;
            true
        } else {
            false
        }
    }

    /// Remove directed edge `u -> v`. Returns `true` if existed.
    #[inline]
    pub fn remove_directed(&mut self, u: u32, v: u32) -> bool {
        if self.adj[u as usize].remove(v) {
            self.directed_edges -= 1;
            true
        } else {
            false
        }
    }

    /// Insert undirected edge `(u, v)` (`u != v`). Returns `true` if newly inserted.
    #[inline]
    pub fn insert_undirected(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let a = self.insert_directed(u, v);
        let b = self.insert_directed(v, u);
        a || b
    }

    /// Remove undirected edge `(u, v)`. Returns `true` if existed.
    #[inline]
    pub fn remove_undirected(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let a = self.remove_directed(u, v);
        let b = self.remove_directed(v, u);
        a || b
    }

    /// Check if directed edge `u -> v` exists.
    #[inline]
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        self.adj[u as usize].contains(v)
    }

    /// Degree of vertex `u` in $O(1)$.
    #[inline]
    pub fn degree(&self, u: u32) -> usize {
        self.adj[u as usize].len()
    }

    /// Iterate over `u`'s neighbors in strictly ascending vertex order.
    #[inline]
    pub fn for_each_neighbor(&self, u: u32, f: impl FnMut(u32)) {
        self.adj[u as usize].for_each(f);
    }

    /// Count common neighbors of `u` and `v`, using direct SIMD intersection when both
    /// neighborhoods are inline (and block-skipping SIMD intersection for hubs!).
    pub fn common_neighbors_count(&self, u: u32, v: u32) -> usize {
        match (&self.adj[u as usize], &self.adj[v as usize]) {
            (AdjList::Inline(a), AdjList::Inline(b)) => intersect_count_u32(a, b),
            (
                AdjList::Inline(small),
                AdjList::Blocks {
                    max_keys, blocks, ..
                },
            )
            | (
                AdjList::Blocks {
                    max_keys, blocks, ..
                },
                AdjList::Inline(small),
            ) => {
                if small.is_empty() || blocks.is_empty() {
                    return 0;
                }
                let mut total = 0usize;
                let s_min = small[0];
                let s_max = *small.last().unwrap();
                let mut bidx = max_keys.partition_point(|&m| m < s_min);
                while bidx < blocks.len() {
                    let blk = &blocks[bidx];
                    if blk[0] > s_max {
                        break;
                    }
                    total += intersect_count_u32(small, blk);
                    bidx += 1;
                }
                total
            }
            (
                AdjList::Blocks {
                    max_keys: ma,
                    blocks: ba,
                    ..
                },
                AdjList::Blocks {
                    max_keys: mb,
                    blocks: bb,
                    ..
                },
            ) => {
                let mut i = 0usize;
                let mut j = 0usize;
                let mut total = 0usize;
                while i < ba.len() && j < bb.len() {
                    let a = &ba[i];
                    let b = &bb[j];
                    if ma[i] < b[0] {
                        i += 1;
                    } else if mb[j] < a[0] {
                        j += 1;
                    } else {
                        total += intersect_count_u32(a, b);
                        if ma[i] <= mb[j] {
                            i += 1;
                        } else {
                            j += 1;
                        }
                    }
                }
                total
            }
        }
    }

    /// Snapshot into an immutable flat [`CsrGraph`] in $O(V + E)$ without re-sorting.
    pub fn to_csr(&self) -> CsrGraph {
        let n = self.adj.len();
        let mut offsets = vec![0u32; n + 1];
        let mut neighbors = Vec::with_capacity(self.directed_edges);
        for (u, list) in self.adj.iter().enumerate() {
            list.copy_into(&mut neighbors);
            offsets[u + 1] = neighbors.len() as u32;
        }
        CsrGraph {
            offsets: offsets.into(),
            neighbors: neighbors.into(),
            weights: None,
        }
    }
}

// ============================================================================
// 3. DynamicDag — Incremental Cycle Detection & Topological Ordering
//    (Pearce-Kelly JEA '06 / Bender-Fineman-Gilbert-Tarjan TALG '15
//     + McCauley et al. 2024 warm-start hints)
// ============================================================================

/// Error returned by [`DynamicDag::add_edge`] when adding `u -> v` would create a cycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CycleError {
    pub from: u32,
    pub to: u32,
}

/// Incremental cycle detection and strict topological order maintenance
/// (**Pearce–Kelly** *JEA '06* / **Bender–Fineman–Gilbert–Tarjan** *TALG '15*
/// with optional warm-start order hints à la *McCauley et al. 2024*).
///
/// Maintains a strict dense permutation `rank(v) ∈ 0..V` such that `rank(u) < rank(v)`
/// holds for **every** directed edge `u -> v` at all times.
///
/// # Where It Shines
/// - **$O(1)$ fast path for forward edges:** Adding an edge consistent with the current
///   order (`rank(u) < rank(v)`) takes 1 integer comparison and zero graph traversal.
/// - **Warm-start predictions ([`Self::with_order_hints`]):** Repeated plugin-linker
///   call-graph checks or recipe-graph rebuilds that supply the previous topological order
///   verify every edge in $O(1)$!
/// - **Sparse affected-region shift:** Out-of-order edges run bidirectional search inside
///   `[rank(v), rank(u)]` (aborting immediately on cycle without mutating the DAG) and
///   relabel **only** the `|F| + |B|` reachable vertices — never scanning unrelated vertices.
///
/// # Example
/// ```
/// use mouklib::graph::{CycleError, DynamicDag};
///
/// let mut dag = DynamicDag::new(4);
/// assert_eq!(dag.add_edge(2, 0), Ok(true));
/// assert_eq!(dag.add_edge(0, 3), Ok(true));
/// assert_eq!(dag.add_edge(3, 1), Ok(true));
/// // Adding 1 -> 2 would close 2 -> 0 -> 3 -> 1 -> 2!
/// assert_eq!(dag.add_edge(1, 2), Err(CycleError { from: 1, to: 2 }));
///
/// // Topological invariant always holds:
/// assert!(dag.rank(2) < dag.rank(0));
/// assert!(dag.rank(0) < dag.rank(3));
/// assert!(dag.rank(3) < dag.rank(1));
/// assert_eq!(dag.topological_order(), &[2, 0, 3, 1]);
/// ```
#[derive(Clone, Debug)]
pub struct DynamicDag {
    out_adj: Vec<Vec<u32>>,
    in_adj: Vec<Vec<u32>>,
    ord: Vec<u32>,     // vertex -> topological rank in 0..n
    vert_at: Vec<u32>, // rank -> vertex
    fwd_stamp: Vec<u32>,
    bwd_stamp: Vec<u32>,
    stamp_gen: u32,
    num_edges: usize,
}

impl DynamicDag {
    /// Create an empty DAG with `num_vertices` vertices initialized in identity order `0..n`.
    pub fn new(num_vertices: usize) -> Self {
        let ord: Vec<u32> = (0..num_vertices as u32).collect();
        let vert_at = ord.clone();
        Self {
            out_adj: vec![Vec::new(); num_vertices],
            in_adj: vec![Vec::new(); num_vertices],
            ord,
            vert_at,
            fwd_stamp: vec![0; num_vertices],
            bwd_stamp: vec![0; num_vertices],
            stamp_gen: 0,
            num_edges: 0,
        }
    }

    /// Create an empty DAG warm-started with a predicted topological permutation `order_hint`
    /// (*McCauley et al., 2024*).
    ///
    /// Vertices listed earlier in `order_hint` receive smaller initial ranks; any vertices
    /// omitted from `order_hint` are appended in ID order. When incoming edges agree with the
    /// predicted order, every [`Self::add_edge`] executes in **$O(1)$**.
    pub fn with_order_hints(num_vertices: usize, order_hint: &[u32]) -> Self {
        let mut seen = vec![false; num_vertices];
        let mut vert_at = Vec::with_capacity(num_vertices);
        for &v in order_hint {
            if (v as usize) < num_vertices && !seen[v as usize] {
                seen[v as usize] = true;
                vert_at.push(v);
            }
        }
        for (v, &was_seen) in seen.iter().enumerate() {
            if !was_seen {
                vert_at.push(v as u32);
            }
        }
        let mut ord = vec![0u32; num_vertices];
        for (pos, &v) in vert_at.iter().enumerate() {
            ord[v as usize] = pos as u32;
        }
        Self {
            out_adj: vec![Vec::new(); num_vertices],
            in_adj: vec![Vec::new(); num_vertices],
            ord,
            vert_at,
            fwd_stamp: vec![0; num_vertices],
            bwd_stamp: vec![0; num_vertices],
            stamp_gen: 0,
            num_edges: 0,
        }
    }

    /// Add a new isolated vertex and return its ID.
    pub fn add_vertex(&mut self) -> u32 {
        let v = self.ord.len() as u32;
        self.out_adj.push(Vec::new());
        self.in_adj.push(Vec::new());
        self.ord.push(v);
        self.vert_at.push(v);
        self.fwd_stamp.push(0);
        self.bwd_stamp.push(0);
        v
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.ord.len()
    }

    /// Number of directed edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.num_edges
    }

    /// Current topological rank of `v` in `0..num_vertices()` ($O(1)$).
    /// Guaranteed `rank(u) < rank(v)` for every edge `u -> v`.
    #[inline]
    pub fn rank(&self, v: u32) -> u32 {
        self.ord[v as usize]
    }

    /// Current valid topological ordering of all vertices in $O(1)$ (zero copy!).
    #[inline]
    pub fn topological_order(&self) -> &[u32] {
        &self.vert_at
    }

    /// Outgoing neighbors of `u`.
    #[inline]
    pub fn out_neighbors(&self, u: u32) -> &[u32] {
        &self.out_adj[u as usize]
    }

    /// Incoming neighbors of `u`.
    #[inline]
    pub fn in_neighbors(&self, u: u32) -> &[u32] {
        &self.in_adj[u as usize]
    }

    /// Check if directed edge `u -> v` exists.
    #[inline]
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        self.out_adj[u as usize].contains(&v)
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.fwd_stamp.fill(0);
            self.bwd_stamp.fill(0);
            self.stamp_gen = 1;
        }
        self.stamp_gen
    }

    /// Incrementally add directed edge `u -> v`.
    ///
    /// - Returns `Ok(true)` if newly added and acyclic.
    /// - Returns `Ok(false)` if edge `u -> v` already existed.
    /// - Returns `Err(CycleError)` without modifying the DAG if adding `u -> v` would
    ///   introduce a cycle.
    pub fn add_edge(&mut self, u: u32, v: u32) -> Result<bool, CycleError> {
        if u == v {
            return Err(CycleError { from: u, to: v });
        }
        if self.out_adj[u as usize].contains(&v) {
            return Ok(false);
        }

        let lo = self.ord[v as usize];
        let hi = self.ord[u as usize];

        if hi < lo {
            // O(1) fast path: already topologically ordered!
            self.out_adj[u as usize].push(v);
            self.in_adj[v as usize].push(u);
            self.num_edges += 1;
            return Ok(true);
        }

        // Synchronized bidirectional search inside `[lo, hi]`:
        // - Forward frontier `F` starts at `v`, visits outgoing edges with `ord[w] <= hi`.
        // - Backward frontier `B` starts at `u`, visits incoming edges with `ord[w] >= lo`.
        // If `F` and `B` intersect, there is a path `v ->* w ->* u`, so `u -> v` creates a cycle!
        let stamp = self.next_stamp();
        let mut f_list = vec![v];
        let mut b_list = vec![u];
        let mut f_head = 0usize;
        let mut b_head = 0usize;
        self.fwd_stamp[v as usize] = stamp;
        self.bwd_stamp[u as usize] = stamp;

        while f_head < f_list.len() || b_head < b_list.len() {
            if f_head < f_list.len() {
                let x = f_list[f_head];
                f_head += 1;
                for &w in &self.out_adj[x as usize] {
                    if self.bwd_stamp[w as usize] == stamp {
                        return Err(CycleError { from: u, to: v });
                    }
                    if self.ord[w as usize] <= hi && self.fwd_stamp[w as usize] != stamp {
                        self.fwd_stamp[w as usize] = stamp;
                        f_list.push(w);
                    }
                }
            }
            if b_head < b_list.len() {
                let y = b_list[b_head];
                b_head += 1;
                for &w in &self.in_adj[y as usize] {
                    if self.fwd_stamp[w as usize] == stamp {
                        return Err(CycleError { from: u, to: v });
                    }
                    if self.ord[w as usize] >= lo && self.bwd_stamp[w as usize] != stamp {
                        self.bwd_stamp[w as usize] = stamp;
                        b_list.push(w);
                    }
                }
            }
        }

        // Acyclic! Sparse Pearce-Kelly / BFGT shift touching ONLY the `|B| + |F|` slots of `B ∪ F`:
        // Every `b ∈ B` shifts left/stays, every `f ∈ F` shifts right/stays, preserving relative order.
        b_list.sort_unstable_by_key(|&x| self.ord[x as usize]);
        f_list.sort_unstable_by_key(|&x| self.ord[x as usize]);

        let mut slots = Vec::with_capacity(b_list.len() + f_list.len());
        // Merge the two sorted `ord` lists in linear time!
        let (mut bi, mut fi) = (0usize, 0usize);
        while bi < b_list.len() && fi < f_list.len() {
            let ob = self.ord[b_list[bi] as usize];
            let of = self.ord[f_list[fi] as usize];
            if ob < of {
                slots.push(ob);
                bi += 1;
            } else {
                slots.push(of);
                fi += 1;
            }
        }
        while bi < b_list.len() {
            slots.push(self.ord[b_list[bi] as usize]);
            bi += 1;
        }
        while fi < f_list.len() {
            slots.push(self.ord[f_list[fi] as usize]);
            fi += 1;
        }

        // Place `B` into the first `|B|` slots and `F` into the last `|F|` slots.
        for (i, &b) in b_list.iter().enumerate() {
            let pos = slots[i];
            self.ord[b as usize] = pos;
            self.vert_at[pos as usize] = b;
        }
        let b_len = b_list.len();
        for (i, &f) in f_list.iter().enumerate() {
            let pos = slots[b_len + i];
            self.ord[f as usize] = pos;
            self.vert_at[pos as usize] = f;
        }

        self.out_adj[u as usize].push(v);
        self.in_adj[v as usize].push(u);
        self.num_edges += 1;
        Ok(true)
    }

    /// Remove directed edge `u -> v` in $O(\deg)$ (never invalidates the topological order!).
    pub fn remove_edge(&mut self, u: u32, v: u32) -> bool {
        let Some(pos) = self.out_adj[u as usize].iter().position(|&x| x == v) else {
            return false;
        };
        self.out_adj[u as usize].swap_remove(pos);
        if let Some(ipos) = self.in_adj[v as usize].iter().position(|&x| x == u) {
            self.in_adj[v as usize].swap_remove(ipos);
        }
        self.num_edges -= 1;
        true
    }
}

// ============================================================================
// 4. Iterative Tarjan Bridges, Articulation Points & Biconnected Components
// ============================================================================

/// Find all **bridges** (single-point-of-failure cut edges) of an undirected [`CsrGraph`]
/// in $O(V + E)$ using a 100% iterative (zero-recursion) Tarjan DFS.
///
/// Returned pairs are canonicalized as `(u.min(v), u.max(v))` and sorted.
pub fn bridges(graph: &CsrGraph) -> Vec<(u32, u32)> {
    let n = graph.num_vertices();
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;
    let mut out = Vec::new();
    // Explicit DFS frames: `(u, parent, next_neighbor_idx)`
    let mut stack: Vec<(u32, u32, usize)> = Vec::new();

    for start in 0..n as u32 {
        if disc[start as usize] != 0 {
            continue;
        }
        timer += 1;
        disc[start as usize] = timer;
        low[start as usize] = timer;
        stack.push((start, NONE, 0));

        while let Some((u, parent, idx)) = stack.last_mut() {
            let u = *u;
            let parent = *parent;
            let nbrs = graph.neighbors(u);
            if *idx < nbrs.len() {
                let v = nbrs[*idx];
                *idx += 1;
                if v == parent {
                    continue;
                }
                if disc[v as usize] == 0 {
                    timer += 1;
                    disc[v as usize] = timer;
                    low[v as usize] = timer;
                    stack.push((v, u, 0));
                } else {
                    low[u as usize] = low[u as usize].min(disc[v as usize]);
                }
            } else {
                stack.pop();
                if parent != NONE {
                    low[parent as usize] = low[parent as usize].min(low[u as usize]);
                    if low[u as usize] > disc[parent as usize] {
                        let (a, b) = if parent < u { (parent, u) } else { (u, parent) };
                        out.push((a, b));
                    }
                }
            }
        }
    }
    out.sort_unstable();
    out
}

/// Find all **articulation points** (cut vertices whose removal increases component count)
/// of an undirected [`CsrGraph`] in $O(V + E)$ iteratively (zero recursion).
pub fn articulation_points(graph: &CsrGraph) -> Vec<u32> {
    let n = graph.num_vertices();
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut is_ap = vec![false; n];
    let mut root_children = vec![0u32; n];
    let mut timer = 0u32;
    let mut stack: Vec<(u32, u32, usize)> = Vec::new();

    for start in 0..n as u32 {
        if disc[start as usize] != 0 {
            continue;
        }
        timer += 1;
        disc[start as usize] = timer;
        low[start as usize] = timer;
        stack.push((start, NONE, 0));

        while let Some((u, parent, idx)) = stack.last_mut() {
            let u = *u;
            let parent = *parent;
            let nbrs = graph.neighbors(u);
            if *idx < nbrs.len() {
                let v = nbrs[*idx];
                *idx += 1;
                if v == parent {
                    continue;
                }
                if disc[v as usize] == 0 {
                    if parent == NONE {
                        root_children[u as usize] += 1;
                    }
                    timer += 1;
                    disc[v as usize] = timer;
                    low[v as usize] = timer;
                    stack.push((v, u, 0));
                } else {
                    low[u as usize] = low[u as usize].min(disc[v as usize]);
                }
            } else {
                stack.pop();
                if parent != NONE {
                    low[parent as usize] = low[parent as usize].min(low[u as usize]);
                    if disc[parent as usize] != disc[start as usize]
                        && low[u as usize] >= disc[parent as usize]
                    {
                        is_ap[parent as usize] = true;
                    }
                } else if root_children[u as usize] > 1 {
                    is_ap[u as usize] = true;
                }
            }
        }
    }

    is_ap
        .into_iter()
        .enumerate()
        .filter_map(|(v, ap)| ap.then_some(v as u32))
        .collect()
}

/// Decompose an undirected [`CsrGraph`] into **edge-biconnected components** (blocks)
/// iteratively in $O(V + E)$. Each returned `Vec<(u32, u32)>` is one biconnected block's edges.
pub fn biconnected_components(graph: &CsrGraph) -> Vec<Vec<(u32, u32)>> {
    let n = graph.num_vertices();
    let mut disc = vec![0u32; n];
    let mut low = vec![0u32; n];
    let mut timer = 0u32;
    let mut edge_stack: Vec<(u32, u32)> = Vec::new();
    let mut blocks: Vec<Vec<(u32, u32)>> = Vec::new();
    let mut stack: Vec<(u32, u32, usize)> = Vec::new();

    for start in 0..n as u32 {
        if disc[start as usize] != 0 {
            continue;
        }
        timer += 1;
        disc[start as usize] = timer;
        low[start as usize] = timer;
        stack.push((start, NONE, 0));

        while let Some((u, parent, idx)) = stack.last_mut() {
            let u = *u;
            let parent = *parent;
            let nbrs = graph.neighbors(u);
            if *idx < nbrs.len() {
                let v = nbrs[*idx];
                *idx += 1;
                if v == parent {
                    continue;
                }
                if disc[v as usize] == 0 {
                    edge_stack.push((u, v));
                    timer += 1;
                    disc[v as usize] = timer;
                    low[v as usize] = timer;
                    stack.push((v, u, 0));
                } else if disc[v as usize] < disc[u as usize] {
                    // Back-edge to ancestor.
                    edge_stack.push((u, v));
                    low[u as usize] = low[u as usize].min(disc[v as usize]);
                }
            } else {
                stack.pop();
                if parent != NONE {
                    low[parent as usize] = low[parent as usize].min(low[u as usize]);
                    if low[u as usize] >= disc[parent as usize] {
                        let mut comp = Vec::new();
                        while let Some(e) = edge_stack.pop() {
                            comp.push(e);
                            if e == (parent, u) {
                                break;
                            }
                        }
                        blocks.push(comp);
                    }
                }
            }
        }
    }
    blocks
}

// ============================================================================
// 5. Monotone Radix-Heap Dijkstra (65-bucket hardware lzcnt)
// ============================================================================

struct RadixHeap {
    buckets: [Vec<(u64, u32)>; 65],
    last: u64,
    len: usize,
}

impl RadixHeap {
    fn new() -> Self {
        Self {
            buckets: std::array::from_fn(|_| Vec::new()),
            last: 0,
            len: 0,
        }
    }

    #[inline]
    fn bucket_of(key: u64, last: u64) -> usize {
        let diff = key ^ last;
        if diff == 0 {
            0
        } else {
            64 - diff.leading_zeros() as usize
        }
    }

    #[inline]
    fn push(&mut self, key: u64, val: u32) {
        debug_assert!(key >= self.last);
        let b = Self::bucket_of(key, self.last);
        self.buckets[b].push((key, val));
        self.len += 1;
    }

    #[inline]
    fn pop(&mut self) -> Option<(u64, u32)> {
        if self.len == 0 {
            return None;
        }
        if self.buckets[0].is_empty() {
            let mut b = 1usize;
            while self.buckets[b].is_empty() {
                b += 1;
            }
            let mut min_k = u64::MAX;
            for &(k, _) in &self.buckets[b] {
                min_k = min_k.min(k);
            }
            self.last = min_k;
            // Redistribute bucket `b` into strictly lower buckets `0..b`.
            let items = std::mem::take(&mut self.buckets[b]);
            for (k, v) in items {
                let nb = Self::bucket_of(k, self.last);
                self.buckets[nb].push((k, v));
            }
        }
        self.len -= 1;
        self.buckets[0].pop()
    }
}

/// Single-source shortest paths over non-negative `u64` edge weights using a **65-bucket
/// hardware-`lzcnt` Monotone Radix Heap** (Ahuja–Mehlhorn–Orlin–Tarjan).
///
/// Returns `(distances, parents)` where unreachable vertices have distance `u64::MAX`
/// and parent `u32::MAX` (source has distance `0` and parent `source`).
/// If `graph` is unweighted, every edge is treated as weight `1`.
///
/// # Where It Shines
/// - **Outperforms `BinaryHeap` & `petgraph::algo::dijkstra`** on integer-weighted grids,
///   road networks, and cable/freight graphs: `push` is $O(1)$ (`xor + lzcnt`) with zero
///   sift-up pointer chasing, and each item moves to strictly lower buckets at most 64 times.
pub fn dijkstra_radix(graph: &CsrGraph, source: u32) -> (Vec<u64>, Vec<u32>) {
    let n = graph.num_vertices();
    let mut dist = vec![u64::MAX; n];
    let mut parent = vec![NONE; n];
    if (source as usize) >= n {
        return (dist, parent);
    }
    dist[source as usize] = 0;
    parent[source as usize] = source;

    let mut heap = RadixHeap::new();
    heap.push(0, source);

    while let Some((d, u)) = heap.pop() {
        if d > dist[u as usize] {
            continue;
        }
        let nbrs = graph.neighbors(u);
        if let Some(ws) = graph.edge_weights(u) {
            for (&v, &w) in nbrs.iter().zip(ws.iter()) {
                let nd = d.saturating_add(w);
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    parent[v as usize] = u;
                    heap.push(nd, v);
                }
            }
        } else {
            let nd = d.saturating_add(1);
            for &v in nbrs {
                if nd < dist[v as usize] {
                    dist[v as usize] = nd;
                    parent[v as usize] = u;
                    heap.push(nd, v);
                }
            }
        }
    }
    (dist, parent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_graph_hub_promotion_and_simd_triangles() {
        let mut pg = PackedGraph::new(100);
        // Star hub 0 connected to 1..=80 (> BLOCK_CAP=64 -> promotes to Blocks!)
        for v in 1..=80u32 {
            assert!(pg.insert_undirected(0, v));
        }
        // Connect consecutive leaves 1-2, 2-3, ..., 79-80 -> 79 triangles!
        for v in 1..80u32 {
            assert!(pg.insert_undirected(v, v + 1));
        }
        assert_eq!(pg.degree(0), 80);
        assert_eq!(pg.common_neighbors_count(0, 10), 2); // 9 and 11
        let csr = pg.to_csr();
        assert_eq!(csr.count_triangles(), 79);

        // Remove edges and verify demotion/consistency.
        for v in 20..=80u32 {
            assert!(pg.remove_undirected(0, v));
        }
        assert_eq!(pg.degree(0), 19);
        assert_eq!(pg.to_csr().count_triangles(), 18);
    }

    #[test]
    fn dynamic_dag_cycles_and_hints() {
        let mut dag = DynamicDag::with_order_hints(5, &[4, 3, 2, 1, 0]);
        assert_eq!(dag.add_edge(4, 3), Ok(true));
        assert_eq!(dag.add_edge(3, 2), Ok(true));
        assert_eq!(dag.add_edge(2, 1), Ok(true));
        assert_eq!(dag.add_edge(1, 0), Ok(true));
        assert_eq!(dag.add_edge(0, 4), Err(CycleError { from: 0, to: 4 }));
        assert_eq!(dag.topological_order(), &[4, 3, 2, 1, 0]);
        assert!(dag.remove_edge(2, 1));
        assert_eq!(dag.add_edge(0, 4), Ok(true));
        assert!(dag.rank(0) < dag.rank(4));
    }

    #[test]
    fn tarjan_and_radix_dijkstra() {
        let g = CsrGraph::from_undirected_edges(
            7,
            &[
                (0, 1),
                (1, 2),
                (2, 0),
                (2, 3),
                (3, 4),
                (4, 5),
                (5, 3),
                (4, 6),
            ],
        );
        assert_eq!(bridges(&g), vec![(2, 3), (4, 6)]);
        assert_eq!(articulation_points(&g), vec![2, 3, 4]);
        assert_eq!(biconnected_components(&g).len(), 4);

        let gw = CsrGraph::from_weighted_directed_edges(
            5,
            &[
                (0, 1, 10),
                (0, 2, 3),
                (2, 1, 4),
                (1, 3, 2),
                (2, 3, 9),
                (3, 4, 1),
            ],
        );
        let (dist, parent) = dijkstra_radix(&gw, 0);
        assert_eq!(dist, vec![0, 7, 3, 9, 10]);
        assert_eq!(parent, vec![0, 2, 0, 1, 3]);
    }
}
