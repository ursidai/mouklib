//! **UFO Trees** (*Unbounded Fan-Out Dynamic Trees* — Acar, Anderson, Blelloch & Dhulipala, 2025).
//!
//! A native Rust, zero-dependency implementation of unbounded-fan-out tree contraction
//! supporting **both path AND subtree monoid queries**, lowest common ancestor (**LCA**),
//! **$k$-th vertex on path**, **nearest marked vertex**, and **batch `link`/`cut`** in
//! $O(\log V)$ without binary ternarization.
//!
//! # Key Advantages Over Classic Dynamic Trees
//! - **No binary ternarization:** High-degree hub vertices (e.g. a busbar with 10,000
//!   attached machines) rake all degree-1 neighbors directly into an internal balanced
//!   treap on the hub cluster. Cutting or linking 1 leaf takes $O(\log \deg)$ (~15 steps)
//!   without touching the other 9,999 leaves.
//! - **Both Path & Subtree Queries:** Unlike [`crate::dynamic_graph::EulerTourForest`]
//!   (which only supports whole-component commutative monoids) and classic Link-Cut Trees
//!   (which only support path queries without awkward secondary trees), [`UfoForest`]
//!   answers path aggregates, rooted subtree aggregates (even for non-invertible monoids
//!   like `min`/`max`!), LCA, and nearest marked vertex simultaneously in $O(\log V)$.
//! - **Batch Updates:** [`UfoForest::link_batch`] and [`UfoForest::cut_batch`] dissolve
//!   and re-contract shared ancestor clusters once across the batch.
//!
//! # Where to Use What
//! | Type | Best For | Avoid When |
//! |---|---|---|
//! | [`UfoForest`] | Dynamic **trees/forests** needing **path queries** (cable resistance, min-bottleneck capacity), **rooted subtree queries**, **LCA**, **nearest marked vertex** (closest battery/relay), or **batch `link`/`cut`** | Graph has **cycles** (use [`crate::dynamic_graph::DynamicGraph`]) or you only need whole-component totals + sparse descent (use [`crate::dynamic_graph::EulerTourForest`]) |

use crate::f14::F14ValueMap;

const NONE: u32 = u32::MAX;

#[inline]
fn edge_key(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn mix32(x: u64) -> u32 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u32
}

#[inline]
fn min_near(a: (u32, u32), b: (u32, u32)) -> (u32, u32) {
    if a.0 < b.0 || (a.0 == b.0 && a.1 <= b.1) {
        a
    } else {
        b
    }
}

#[inline]
fn add_near(n: (u32, u32), delta: u32) -> (u32, u32) {
    if n.0 == u32::MAX {
        (u32::MAX, NONE)
    } else {
        (n.0.saturating_add(delta), n.1)
    }
}

/// Associative monoid for [`UfoForest`] supporting both **path** and **subtree** queries.
///
/// - `Self::default()` is the identity element.
/// - `combine(&self, other)` must be associative; for subtree/component queries it should
///   also be commutative.
/// - Override [`Self::reverse`] if your path monoid is non-commutative (e.g. affine maps
///   or directed transformations); symmetric monoids (`sum`, `min`, `max`, `xor`) keep the
///   default `self.clone()`.
pub trait UfoMonoid: Clone + Default {
    /// Associative combination `self ⊕ other`.
    fn combine(&self, other: &Self) -> Self;

    /// Reverse path orientation for non-commutative path monoids (defaults to `clone`).
    #[inline]
    fn reverse(&self) -> Self {
        self.clone()
    }
}

impl UfoMonoid for () {
    #[inline]
    fn combine(&self, _other: &Self) {}
}

/// Built-in additive `u64` [`UfoMonoid`] (e.g. total cable resistance / total supply).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SumU64(pub u64);

impl UfoMonoid for SumU64 {
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }
}

/// Built-in minimum `u64` [`UfoMonoid`] (e.g. bottleneck pipe/cable throughput).
/// Identity is `u64::MAX`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MinU64(pub u64);

impl Default for MinU64 {
    #[inline]
    fn default() -> Self {
        Self(u64::MAX)
    }
}

impl UfoMonoid for MinU64 {
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.min(other.0))
    }
}

/// Built-in maximum `u64` [`UfoMonoid`]. Identity is `0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MaxU64(pub u64);

impl UfoMonoid for MaxU64 {
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.max(other.0))
    }
}

// ============================================================================
// Internal Raked-Child Treap (O(log deg) unbounded fan-out on Hub clusters)
// ============================================================================

#[derive(Clone, Debug)]
struct RakedNode<M> {
    left: u32,
    right: u32,
    parent: u32,
    prio: u32,
    child_cluster: u32,
    attach_edge: u32,
    // Own contribution (child.subtree_agg ⊕ edge.weight)
    own_agg: M,
    own_size: u32,
    own_near: (u32, u32), // (child.near_a.0 + 1, child.near_a.1)
    // Treap subtree totals
    sub_agg: M,
    sub_size: u32,
    sub_near: (u32, u32),
}

// ============================================================================
// Internal Cluster & Level-Edge Representation
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct OrigEdge<M> {
    weight: M,
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
struct LevelEdge {
    c_u: u32,
    c_v: u32,
    orig_edge: u32,
    end_u: u32, // original vertex in c_u
    end_v: u32, // original vertex in c_v
    idx_u: u32,
    idx_v: u32,
    alive: bool,
}

#[derive(Clone, Copy, Debug)]
enum ClusterKind {
    Vertex {
        vertex: u32,
    },
    Promote {
        child: u32,
    },
    Hub {
        spine: u32,
        raked_root: u32,
    },
    Compress {
        left: u32,
        right: u32,
        mid_edge: u32,
        m1: u32,
        m2: u32,
        left_has_outer: bool,
        right_has_outer: bool,
    },
}

#[derive(Clone, Debug)]
struct Cluster<M> {
    level: u8,
    parent: u32,
    raked_slot: u32, // NONE unless raked into parent Hub
    kind: ClusterKind,
    boundary_a: u32,
    boundary_b: u32,
    ext_edges: Vec<u32>, // LevelEdge IDs incident to this cluster at `self.level`
    // Summaries
    subtree_agg: M,
    subtree_size: u32,
    // Half-open spine path aggregates: [boundary_a .. boundary_b) and [boundary_b .. boundary_a)
    path_a_to_b: M,
    path_b_to_a: M,
    path_hops: u32,
    near_a: (u32, u32),
    near_b: (u32, u32),
    alive: bool,
}

#[derive(Clone, Debug)]
struct UpStep<M> {
    cluster: u32,
    agg_a: M, // [u .. cluster.boundary_a)
    agg_b: M, // [u .. cluster.boundary_b)
    hops_a: u32,
    hops_b: u32,
}

/// **UFO Forest** (*Unbounded Fan-Out Dynamic Trees*, Acar et al. 2025).
///
/// Maintains a forest of dynamic trees with vertex weights, edge weights, and marked-vertex
/// flags, answering connectivity, path aggregates, path lengths, $k$-th vertex on path,
/// LCA, rooted subtree aggregates (for arbitrary non-invertible monoids!), and nearest
/// marked vertex queries in **$O(\log V)$** time without binary ternarization.
///
/// # Where It Shines
/// - **Path + Subtree simultaneously:** Compute cable resistance (`SumU64`), bottleneck
///   freight throughput (`MinU64`), rooted sub-grid load, LCA, and nearest battery/coupler
///   on the same dynamic forest in $O(\log V)$.
/// - **High-degree hubs without ternarization:** Star topologies and busbars with 10,000+
///   degree stay $O(\log V)$ per leaf insert/delete/query.
/// - **Batch updates:** [`Self::link_batch`] and [`Self::cut_batch`] amortize ancestor
///   uncontraction/recontraction across bursts of topology edits.
///
/// # When to Use Alternatives
/// - Need undirected graphs **with cycles**? Use [`crate::dynamic_graph::DynamicGraph`].
/// - Only need whole-component totals + monoid-guided sparse vertex enumeration on a tree?
///   [`crate::dynamic_graph::EulerTourForest`] has smaller constant factors.
///
/// # Example
/// ```
/// use mouklib::ufo_tree::{MinU64, UfoForest};
///
/// // Pipe network tracking minimum bottleneck capacity along any path
/// let mut net = UfoForest::with_weights(vec![MinU64::default(); 5]);
/// assert!(net.link_weighted(0, 1, MinU64(100)));
/// assert!(net.link_weighted(1, 2, MinU64(40)));
/// assert!(net.link_weighted(2, 3, MinU64(80)));
/// assert!(net.link_weighted(1, 4, MinU64(60)));
///
/// // Bottleneck from 0 -> 3 is min(100, 40, 80) = 40; from 0 -> 4 is min(100, 60) = 60
/// assert_eq!(net.path_aggregate(0, 3), Some(MinU64(40)));
/// assert_eq!(net.path_aggregate(0, 4), Some(MinU64(60)));
/// assert_eq!(net.path_len(3, 4), Some(3));
/// assert_eq!(net.lca(3, 4, 0), Some(1));
///
/// // Mark vertices 0 and 3 as batteries; query nearest battery to vertex 4!
/// net.set_marked(0, true);
/// net.set_marked(3, true);
/// assert_eq!(net.nearest_marked(4), Some((0, 2)));
/// ```
#[derive(Clone, Debug)]
pub struct UfoForest<M: UfoMonoid = ()> {
    n: usize,
    v_val: Vec<M>,
    v_marked: Vec<bool>,
    edges: Vec<OrigEdge<M>>,
    free_edges: Vec<u32>,
    edge_map: F14ValueMap<u64, u32>,
    clusters: Vec<Cluster<M>>,
    free_clusters: Vec<u32>,
    ledges: Vec<LevelEdge>,
    free_ledges: Vec<u32>,
    raked_nodes: Vec<RakedNode<M>>,
    free_raked: Vec<u32>,
    prio_gen: u64,
    num_components: usize,
}

impl<M: UfoMonoid> UfoForest<M> {
    /// Create a forest of `num_vertices` isolated vertices with `M::default()` weights.
    pub fn new(num_vertices: usize) -> Self {
        Self::with_weights(vec![M::default(); num_vertices])
    }

    /// Create a forest of isolated vertices initialized with `weights`.
    pub fn with_weights(weights: Vec<M>) -> Self {
        let n = weights.len();
        let mut clusters = Vec::with_capacity(n.saturating_mul(3).max(16));
        for (i, w) in weights.iter().enumerate() {
            let v = i as u32;
            clusters.push(Cluster {
                level: 0,
                parent: NONE,
                raked_slot: NONE,
                kind: ClusterKind::Vertex { vertex: v },
                boundary_a: NONE,
                boundary_b: NONE,
                ext_edges: Vec::new(),
                subtree_agg: w.clone(),
                subtree_size: 1,
                path_a_to_b: M::default(),
                path_b_to_a: M::default(),
                path_hops: 0,
                near_a: (u32::MAX, NONE),
                near_b: (u32::MAX, NONE),
                alive: true,
            });
        }
        Self {
            n,
            v_val: weights,
            v_marked: vec![false; n],
            edges: Vec::new(),
            free_edges: Vec::new(),
            edge_map: F14ValueMap::new(),
            clusters,
            free_clusters: Vec::new(),
            ledges: Vec::new(),
            free_ledges: Vec::new(),
            raked_nodes: Vec::new(),
            free_raked: Vec::new(),
            prio_gen: 1,
            num_components: n,
        }
    }

    /// Number of vertices in the forest.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.n
    }

    /// Number of edges in the forest.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_map.len()
    }

    /// Number of connected components in the forest.
    #[inline]
    pub fn num_components(&self) -> usize {
        self.num_components
    }

    /// Returns `true` if edge `(u, v)` exists in the forest.
    #[inline]
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        u != v && self.edge_map.contains_key(&edge_key(u, v))
    }

    #[inline]
    fn find_root_cluster(&self, mut c: u32) -> u32 {
        while self.clusters[c as usize].parent != NONE {
            c = self.clusters[c as usize].parent;
        }
        c
    }

    /// Returns `true` if `u` and `v` are in the same tree in $O(\log V)$.
    #[inline]
    pub fn connected(&self, u: u32, v: u32) -> bool {
        if u == v {
            return true;
        }
        self.find_root_cluster(u) == self.find_root_cluster(v)
    }

    /// Number of vertices in `u`'s connected component in $O(\log V)$.
    #[inline]
    pub fn component_size(&self, u: u32) -> u32 {
        let r = self.find_root_cluster(u);
        self.clusters[r as usize].subtree_size
    }

    /// Whole-component monoid aggregate (all vertices & edges in `u`'s tree) in $O(\log V)$.
    #[inline]
    pub fn component_aggregate(&self, u: u32) -> M {
        let r = self.find_root_cluster(u);
        self.clusters[r as usize].subtree_agg.clone()
    }

    /// Read vertex `v`'s weight in $O(1)$.
    #[inline]
    pub fn vertex_weight(&self, v: u32) -> &M {
        &self.v_val[v as usize]
    }

    /// Returns whether vertex `v` is currently marked in $O(1)$.
    #[inline]
    pub fn is_marked(&self, v: u32) -> bool {
        self.v_marked[v as usize]
    }

    // ------------------------------------------------------------------------
    // Raked-Child Treap Primitives (O(log deg))
    // ------------------------------------------------------------------------

    fn alloc_raked(&mut self, child_cluster: u32, attach_edge: u32) -> u32 {
        self.prio_gen = self.prio_gen.wrapping_add(1);
        let ch = &self.clusters[child_cluster as usize];
        let ew = &self.edges[attach_edge as usize].weight;
        let own_agg = ch.subtree_agg.combine(ew);
        let own_size = ch.subtree_size;
        let own_near = add_near(ch.near_a, 1);
        let node = RakedNode {
            left: NONE,
            right: NONE,
            parent: NONE,
            prio: mix32(self.prio_gen),
            child_cluster,
            attach_edge,
            sub_agg: own_agg.clone(),
            sub_size: own_size,
            sub_near: own_near,
            own_agg,
            own_size,
            own_near,
        };
        if let Some(slot) = self.free_raked.pop() {
            self.raked_nodes[slot as usize] = node;
            slot
        } else {
            let slot = self.raked_nodes.len() as u32;
            self.raked_nodes.push(node);
            slot
        }
    }

    #[inline]
    fn pull_raked(&mut self, r: u32) {
        let n = &self.raked_nodes[r as usize];
        let l = n.left;
        let rch = n.right;
        let mut agg = n.own_agg.clone();
        let mut sz = n.own_size;
        let mut near = n.own_near;
        if l != NONE {
            let ln = &self.raked_nodes[l as usize];
            agg = ln.sub_agg.combine(&agg);
            sz += ln.sub_size;
            near = min_near(near, ln.sub_near);
        }
        if rch != NONE {
            let rn = &self.raked_nodes[rch as usize];
            agg = agg.combine(&rn.sub_agg);
            sz += rn.sub_size;
            near = min_near(near, rn.sub_near);
        }
        let cur = &mut self.raked_nodes[r as usize];
        cur.sub_agg = agg;
        cur.sub_size = sz;
        cur.sub_near = near;
    }

    fn raked_merge(&mut self, a: u32, b: u32) -> u32 {
        if a == NONE {
            return b;
        }
        if b == NONE {
            return a;
        }
        if self.raked_nodes[a as usize].prio >= self.raked_nodes[b as usize].prio {
            let ar = self.raked_nodes[a as usize].right;
            let nr = self.raked_merge(ar, b);
            self.raked_nodes[a as usize].right = nr;
            self.raked_nodes[nr as usize].parent = a;
            self.raked_nodes[a as usize].parent = NONE;
            self.pull_raked(a);
            a
        } else {
            let bl = self.raked_nodes[b as usize].left;
            let nl = self.raked_merge(a, bl);
            self.raked_nodes[b as usize].left = nl;
            self.raked_nodes[nl as usize].parent = b;
            self.raked_nodes[b as usize].parent = NONE;
            self.pull_raked(b);
            b
        }
    }

    fn raked_insert(&mut self, root: u32, node: u32) -> u32 {
        self.raked_nodes[node as usize].left = NONE;
        self.raked_nodes[node as usize].right = NONE;
        self.raked_nodes[node as usize].parent = NONE;
        self.pull_raked(node);
        self.raked_merge(root, node)
    }

    fn raked_remove(&mut self, root: u32, node: u32) -> u32 {
        let p = self.raked_nodes[node as usize].parent;
        let l = self.raked_nodes[node as usize].left;
        let r = self.raked_nodes[node as usize].right;
        if l != NONE {
            self.raked_nodes[l as usize].parent = NONE;
        }
        if r != NONE {
            self.raked_nodes[r as usize].parent = NONE;
        }
        let merged = self.raked_merge(l, r);
        let new_root = if p == NONE {
            merged
        } else {
            if self.raked_nodes[p as usize].left == node {
                self.raked_nodes[p as usize].left = merged;
            } else {
                self.raked_nodes[p as usize].right = merged;
            }
            if merged != NONE {
                self.raked_nodes[merged as usize].parent = p;
            }
            let mut cur = p;
            while cur != NONE {
                self.pull_raked(cur);
                cur = self.raked_nodes[cur as usize].parent;
            }
            root
        };
        self.raked_nodes[node as usize].left = NONE;
        self.raked_nodes[node as usize].right = NONE;
        self.raked_nodes[node as usize].parent = NONE;
        new_root
    }

    fn raked_refresh(&mut self, rslot: u32) {
        let rn = &self.raked_nodes[rslot as usize];
        let cc = rn.child_cluster;
        let ae = rn.attach_edge;
        let ch = &self.clusters[cc as usize];
        let ew = &self.edges[ae as usize].weight;
        let own_agg = ch.subtree_agg.combine(ew);
        let own_size = ch.subtree_size;
        let own_near = add_near(ch.near_a, 1);
        let cur = &mut self.raked_nodes[rslot as usize];
        cur.own_agg = own_agg;
        cur.own_size = own_size;
        cur.own_near = own_near;
        let mut x = rslot;
        while x != NONE {
            self.pull_raked(x);
            x = self.raked_nodes[x as usize].parent;
        }
    }

    /// Combine `(agg, near)` across ALL raked children in `node`'s treap EXCEPT `exclude_slot`
    /// in $O(\log \deg)$.
    fn raked_aggregate_excluding(&self, exclude_slot: u32) -> (M, (u32, u32)) {
        let mut agg = M::default();
        let mut near = (u32::MAX, NONE);
        let en = &self.raked_nodes[exclude_slot as usize];
        if en.left != NONE {
            let ln = &self.raked_nodes[en.left as usize];
            agg = agg.combine(&ln.sub_agg);
            near = min_near(near, ln.sub_near);
        }
        if en.right != NONE {
            let rn = &self.raked_nodes[en.right as usize];
            agg = agg.combine(&rn.sub_agg);
            near = min_near(near, rn.sub_near);
        }
        let mut cur = exclude_slot;
        let mut p = en.parent;
        while p != NONE {
            let pn = &self.raked_nodes[p as usize];
            agg = agg.combine(&pn.own_agg);
            near = min_near(near, pn.own_near);
            let sib = if pn.left == cur { pn.right } else { pn.left };
            if sib != NONE {
                let sn = &self.raked_nodes[sib as usize];
                agg = agg.combine(&sn.sub_agg);
                near = min_near(near, sn.sub_near);
            }
            cur = p;
            p = pn.parent;
        }
        (agg, near)
    }

    fn collect_raked_children(&self, root: u32, out: &mut Vec<(u32, u32, u32)>) {
        if root == NONE {
            return;
        }
        let mut stack = vec![root];
        while let Some(r) = stack.pop() {
            let rn = &self.raked_nodes[r as usize];
            out.push((r, rn.child_cluster, rn.attach_edge));
            if rn.left != NONE {
                stack.push(rn.left);
            }
            if rn.right != NONE {
                stack.push(rn.right);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Cluster & Level-Edge Allocation + Summary Pull
    // ------------------------------------------------------------------------

    fn alloc_cluster(&mut self, c: Cluster<M>) -> u32 {
        if let Some(id) = self.free_clusters.pop() {
            self.clusters[id as usize] = c;
            id
        } else {
            let id = self.clusters.len() as u32;
            self.clusters.push(c);
            id
        }
    }

    fn add_level_edge(
        &mut self,
        c_u: u32,
        c_v: u32,
        orig_edge: u32,
        end_u: u32,
        end_v: u32,
    ) -> u32 {
        let idx_u = self.clusters[c_u as usize].ext_edges.len() as u32;
        let idx_v = self.clusters[c_v as usize].ext_edges.len() as u32;
        let le = LevelEdge {
            c_u,
            c_v,
            orig_edge,
            end_u,
            end_v,
            idx_u,
            idx_v,
            alive: true,
        };
        let lid = if let Some(slot) = self.free_ledges.pop() {
            self.ledges[slot as usize] = le;
            slot
        } else {
            let slot = self.ledges.len() as u32;
            self.ledges.push(le);
            slot
        };
        self.clusters[c_u as usize].ext_edges.push(lid);
        self.clusters[c_v as usize].ext_edges.push(lid);
        lid
    }

    fn remove_level_edge(&mut self, lid: u32) {
        let le = self.ledges[lid as usize];
        if !le.alive {
            return;
        }
        self.ledges[lid as usize].alive = false;

        let lu = &mut self.clusters[le.c_u as usize].ext_edges;
        lu.swap_remove(le.idx_u as usize);
        if (le.idx_u as usize) < lu.len() {
            let moved = lu[le.idx_u as usize];
            let m = &mut self.ledges[moved as usize];
            if m.c_u == le.c_u {
                m.idx_u = le.idx_u;
            } else {
                m.idx_v = le.idx_u;
            }
        }

        let lv = &mut self.clusters[le.c_v as usize].ext_edges;
        lv.swap_remove(le.idx_v as usize);
        if (le.idx_v as usize) < lv.len() {
            let moved = lv[le.idx_v as usize];
            let m = &mut self.ledges[moved as usize];
            if m.c_u == le.c_v {
                m.idx_u = le.idx_v;
            } else {
                m.idx_v = le.idx_v;
            }
        }

        self.free_ledges.push(lid);
    }

    #[inline]
    fn other_cluster(&self, lid: u32, c: u32) -> (u32, u32, u32) {
        let le = &self.ledges[lid as usize];
        if le.c_u == c {
            (le.c_v, le.end_u, le.end_v)
        } else {
            (le.c_u, le.end_v, le.end_u)
        }
    }

    /// Recompute boundary endpoints and all monoid / nearest-marked summaries of cluster `c`.
    fn pull_cluster(&mut self, c: u32) {
        let kind = self.clusters[c as usize].kind;
        let ext_deg = self.clusters[c as usize].ext_edges.len();
        match kind {
            ClusterKind::Vertex { vertex: v } => {
                let b = if ext_deg == 0 { NONE } else { v };
                let near = if self.v_marked[v as usize] {
                    (0, v)
                } else {
                    (u32::MAX, NONE)
                };
                let agg = self.v_val[v as usize].clone();
                let cl = &mut self.clusters[c as usize];
                cl.boundary_a = b;
                cl.boundary_b = b;
                cl.subtree_agg = agg;
                cl.subtree_size = 1;
                cl.path_a_to_b = M::default();
                cl.path_b_to_a = M::default();
                cl.path_hops = 0;
                cl.near_a = near;
                cl.near_b = near;
            }
            ClusterKind::Promote { child } => {
                let ch = self.clusters[child as usize].clone();
                let (ba, bb) = if ext_deg == 0 {
                    (NONE, NONE)
                } else {
                    (ch.boundary_a, ch.boundary_b)
                };
                let cl = &mut self.clusters[c as usize];
                cl.boundary_a = ba;
                cl.boundary_b = bb;
                cl.subtree_agg = ch.subtree_agg;
                cl.subtree_size = ch.subtree_size;
                cl.path_a_to_b = if ba == bb {
                    M::default()
                } else {
                    ch.path_a_to_b
                };
                cl.path_b_to_a = if ba == bb {
                    M::default()
                } else {
                    ch.path_b_to_a
                };
                cl.path_hops = if ba == bb { 0 } else { ch.path_hops };
                cl.near_a = ch.near_a;
                cl.near_b = ch.near_b;
            }
            ClusterKind::Hub { spine, raked_root } => {
                let sp = &self.clusters[spine as usize];
                let h = sp.boundary_a;
                debug_assert_eq!(sp.boundary_a, sp.boundary_b);
                let mut agg = sp.subtree_agg.clone();
                let mut sz = sp.subtree_size;
                let mut near = sp.near_a;
                if raked_root != NONE {
                    let rn = &self.raked_nodes[raked_root as usize];
                    agg = agg.combine(&rn.sub_agg);
                    sz += rn.sub_size;
                    near = min_near(near, rn.sub_near);
                }
                let b = if ext_deg == 0 { NONE } else { h };
                let cl = &mut self.clusters[c as usize];
                cl.boundary_a = b;
                cl.boundary_b = b;
                cl.subtree_agg = agg;
                cl.subtree_size = sz;
                cl.path_a_to_b = M::default();
                cl.path_b_to_a = M::default();
                cl.path_hops = 0;
                cl.near_a = near;
                cl.near_b = near;
            }
            ClusterKind::Compress {
                left,
                right,
                mid_edge,
                m1,
                m2,
                left_has_outer,
                right_has_outer,
            } => {
                let lc = &self.clusters[left as usize];
                let rc = &self.clusters[right as usize];
                let ew = &self.edges[mid_edge as usize].weight;
                let val_m1 = &self.v_val[m1 as usize];
                let val_m2 = &self.v_val[m2 as usize];

                let subtree_agg = lc.subtree_agg.combine(ew).combine(&rc.subtree_agg);
                let subtree_size = lc.subtree_size + rc.subtree_size;

                // Orient left so `a` is outer and `m1` is inner.
                let (la, left_a_to_m1, left_m1_to_a, left_near_outer, left_near_inner) =
                    if lc.boundary_a == lc.boundary_b {
                        (
                            lc.boundary_a,
                            M::default(),
                            M::default(),
                            lc.near_a,
                            lc.near_a,
                        )
                    } else if lc.boundary_b == m1 {
                        (
                            lc.boundary_a,
                            lc.path_a_to_b.clone(),
                            lc.path_b_to_a.clone(),
                            lc.near_a,
                            lc.near_b,
                        )
                    } else {
                        debug_assert_eq!(lc.boundary_a, m1);
                        (
                            lc.boundary_b,
                            lc.path_b_to_a.clone(),
                            lc.path_a_to_b.clone(),
                            lc.near_b,
                            lc.near_a,
                        )
                    };

                // Orient right so `m2` is inner and `b` is outer.
                let (rb, right_m2_to_b, right_b_to_m2, right_near_inner, right_near_outer) =
                    if rc.boundary_a == rc.boundary_b {
                        (
                            rc.boundary_a,
                            M::default(),
                            M::default(),
                            rc.near_a,
                            rc.near_a,
                        )
                    } else if rc.boundary_a == m2 {
                        (
                            rc.boundary_b,
                            rc.path_a_to_b.clone(),
                            rc.path_b_to_a.clone(),
                            rc.near_a,
                            rc.near_b,
                        )
                    } else {
                        debug_assert_eq!(rc.boundary_b, m2);
                        (
                            rc.boundary_a,
                            rc.path_b_to_a.clone(),
                            rc.path_a_to_b.clone(),
                            rc.near_b,
                            rc.near_a,
                        )
                    };

                let lh = lc.path_hops;
                let rh = rc.path_hops;

                let (ba, bb, p_ab, p_ba, phops, na, nb) = match (left_has_outer, right_has_outer) {
                    (true, true) => {
                        let p_ab = left_a_to_m1
                            .combine(val_m1)
                            .combine(ew)
                            .combine(&right_m2_to_b);
                        let p_ba = right_b_to_m2
                            .combine(val_m2)
                            .combine(&ew.reverse())
                            .combine(&left_m1_to_a);
                        let near_a = min_near(left_near_outer, add_near(right_near_inner, lh + 1));
                        let near_b = min_near(right_near_outer, add_near(left_near_inner, rh + 1));
                        (la, rb, p_ab, p_ba, lh + 1 + rh, near_a, near_b)
                    }
                    (true, false) => {
                        let near_a = min_near(left_near_outer, add_near(right_near_inner, lh + 1));
                        (la, la, M::default(), M::default(), 0, near_a, near_a)
                    }
                    (false, true) => {
                        let near_b = min_near(right_near_outer, add_near(left_near_inner, rh + 1));
                        (rb, rb, M::default(), M::default(), 0, near_b, near_b)
                    }
                    (false, false) => (
                        NONE,
                        NONE,
                        M::default(),
                        M::default(),
                        0,
                        (u32::MAX, NONE),
                        (u32::MAX, NONE),
                    ),
                };

                let cl = &mut self.clusters[c as usize];
                cl.boundary_a = ba;
                cl.boundary_b = bb;
                cl.subtree_agg = subtree_agg;
                cl.subtree_size = subtree_size;
                cl.path_a_to_b = p_ab;
                cl.path_b_to_a = p_ba;
                cl.path_hops = phops;
                cl.near_a = na;
                cl.near_b = nb;
            }
        }
    }

    fn pull_up_from(&mut self, mut c: u32) {
        while c != NONE {
            self.pull_cluster(c);
            let rslot = self.clusters[c as usize].raked_slot;
            let p = self.clusters[c as usize].parent;
            if rslot != NONE {
                self.raked_refresh(rslot);
            }
            c = p;
        }
    }

    // ------------------------------------------------------------------------
    // Dynamic Contraction & Uncontraction (Acar et al. 2025)
    // ------------------------------------------------------------------------

    /// Dissolve all ancestor clusters strictly above `c` (never dissolving raked children
    /// of unrelated hubs!). Returns newly exposed clusters grouped by level into `dirty`.
    fn dissolve_ancestors(&mut self, start: u32, dirty: &mut Vec<Vec<u32>>) {
        let mut chain = Vec::new();
        let mut cur = self.clusters[start as usize].parent;
        while cur != NONE {
            chain.push(cur);
            cur = self.clusters[cur as usize].parent;
        }
        // Dissolve top-down from root -> immediate parent of `start`.
        for &anc in chain.iter().rev() {
            if !self.clusters[anc as usize].alive {
                continue;
            }
            self.dissolve_one(anc, dirty);
        }
    }

    fn mark_dirty(dirty: &mut Vec<Vec<u32>>, level: usize, c: u32) {
        if dirty.len() <= level {
            dirty.resize_with(level + 1, Vec::new);
        }
        dirty[level].push(c);
    }

    /// Dissolve a single level-`L` cluster `c` (`L >= 1`), detaching its external edges at
    /// level `L` and marking its level-`(L-1)` children dirty.
    fn dissolve_one(&mut self, c: u32, dirty: &mut Vec<Vec<u32>>) {
        if !self.clusters[c as usize].alive {
            return;
        }
        let lvl = self.clusters[c as usize].level as usize;
        debug_assert!(lvl >= 1);
        debug_assert_eq!(self.clusters[c as usize].parent, NONE);

        // Remove all level-`lvl` external edges incident to `c`.
        while let Some(&lid) = self.clusters[c as usize].ext_edges.last() {
            let (other, _, _) = self.other_cluster(lid, c);
            self.remove_level_edge(lid);
            // If `other` had an ancestor, it must also be dissolved before re-contraction
            // because its external edge at `lvl` was detached!
            if self.clusters[other as usize].parent != NONE {
                self.dissolve_ancestors(other, dirty);
            }
            Self::mark_dirty(dirty, lvl, other);
        }

        let kind = self.clusters[c as usize].kind;
        self.clusters[c as usize].alive = false;
        self.free_clusters.push(c);

        let child_lvl = lvl - 1;
        match kind {
            ClusterKind::Vertex { .. } => unreachable!(),
            ClusterKind::Promote { child } => {
                self.clusters[child as usize].parent = NONE;
                Self::mark_dirty(dirty, child_lvl, child);
            }
            ClusterKind::Compress { left, right, .. } => {
                self.clusters[left as usize].parent = NONE;
                self.clusters[right as usize].parent = NONE;
                Self::mark_dirty(dirty, child_lvl, left);
                Self::mark_dirty(dirty, child_lvl, right);
            }
            ClusterKind::Hub { spine, raked_root } => {
                self.clusters[spine as usize].parent = NONE;
                Self::mark_dirty(dirty, child_lvl, spine);
                let mut raked = Vec::new();
                self.collect_raked_children(raked_root, &mut raked);
                for (rslot, ch, _) in raked {
                    self.free_raked.push(rslot);
                    self.clusters[ch as usize].parent = NONE;
                    self.clusters[ch as usize].raked_slot = NONE;
                    Self::mark_dirty(dirty, child_lvl, ch);
                }
            }
        }
    }

    /// Re-contract all dirty clusters bottom-up from level 0 until every connected
    /// component reaches a single root cluster.
    fn recontract(&mut self, dirty: &mut Vec<Vec<u32>>) {
        let mut lvl = 0usize;
        while lvl < dirty.len() {
            if dirty[lvl].is_empty() {
                lvl += 1;
                continue;
            }
            // Deduplicate alive, parentless clusters at `lvl`.
            let mut active = std::mem::take(&mut dirty[lvl]);
            active.sort_unstable();
            active.dedup();
            active.retain(|&c| {
                self.clusters[c as usize].alive && self.clusters[c as usize].parent == NONE
            });
            if active.is_empty() {
                lvl += 1;
                continue;
            }

            // Refresh level-0 boundary info (in case an isolated vertex gained/lost edges).
            if lvl == 0 {
                for &c in &active {
                    self.pull_cluster(c);
                }
            }

            // Expand frontier: any neighbor of an active cluster whose parent is NOT a Hub
            // absorbing leaves (or whose degree <= 2) must be exposed so edges lift cleanly!
            // Also: if an active leaf `u` is adjacent to a 1-boundary cluster `p` whose parent
            // IS ALREADY a `Hub`, we can rake `u` directly into `p.parent` in O(log deg(p))
            // WITHOUT dissolving `p.parent`!
            let mut fast_raked = Vec::new();
            let mut need_dissolve = Vec::new();
            for &c in &active {
                let deg = self.clusters[c as usize].ext_edges.len();
                if deg == 0 {
                    continue;
                }
                if deg == 1 {
                    let lid = self.clusters[c as usize].ext_edges[0];
                    let (nbr, _, _) = self.other_cluster(lid, c);
                    let np = self.clusters[nbr as usize].parent;
                    if np != NONE {
                        // Fast path: if `np` is a Hub with `spine == nbr`, rake `c` directly into `np`!
                        if matches!(self.clusters[np as usize].kind, ClusterKind::Hub { spine, .. } if spine == nbr)
                        {
                            fast_raked.push((c, lid, np));
                            continue;
                        }
                        need_dissolve.push(nbr);
                    }
                } else {
                    for &lid in &self.clusters[c as usize].ext_edges {
                        let (nbr, _, _) = self.other_cluster(lid, c);
                        if self.clusters[nbr as usize].parent != NONE {
                            need_dissolve.push(nbr);
                        }
                    }
                }
            }

            // Execute fast O(log deg) leaf rakes into existing Hubs!
            for (leaf, lid, hub) in fast_raked {
                if !self.clusters[leaf as usize].alive
                    || self.clusters[leaf as usize].parent != NONE
                    || !self.clusters[hub as usize].alive
                {
                    continue;
                }
                let orig_edge = self.ledges[lid as usize].orig_edge;
                let rslot = self.alloc_raked(leaf, orig_edge);
                let ClusterKind::Hub { spine, raked_root } = self.clusters[hub as usize].kind
                else {
                    unreachable!();
                };
                let new_root = self.raked_insert(raked_root, rslot);
                self.clusters[hub as usize].kind = ClusterKind::Hub {
                    spine,
                    raked_root: new_root,
                };
                self.clusters[leaf as usize].parent = hub;
                self.clusters[leaf as usize].raked_slot = rslot;
                self.pull_up_from(hub);
            }

            // Dissolve any neighbors that were already paired/promoted at `lvl`.
            for nbr in need_dissolve {
                if self.clusters[nbr as usize].alive && self.clusters[nbr as usize].parent != NONE {
                    self.dissolve_ancestors(nbr, dirty);
                }
            }

            // Re-collect any newly exposed clusters at `lvl` from those dissolutions.
            if !dirty[lvl].is_empty() {
                active.append(&mut dirty[lvl]);
            }
            active.sort_unstable();
            active.dedup();
            active.retain(|&c| {
                self.clusters[c as usize].alive && self.clusters[c as usize].parent == NONE
            });
            if active.is_empty() {
                lvl += 1;
                continue;
            }

            // Also include any unparented neighbor of an active cluster at `lvl` so all
            // participating endpoints are in `active`.
            let mut extra = Vec::new();
            for &c in &active {
                for &lid in &self.clusters[c as usize].ext_edges {
                    let (nbr, _, _) = self.other_cluster(lid, c);
                    if self.clusters[nbr as usize].parent == NONE {
                        extra.push(nbr);
                    }
                }
            }
            if !extra.is_empty() {
                active.extend(extra);
                active.sort_unstable();
                active.dedup();
            }

            // Classify active clusters by degree in T_lvl.
            // Phase 1: Collect degree-1 rakes & isolated-edge pairs.
            let mut merged = F14ValueMap::<u32, ()>::new();
            let mut rakes_for_hub: F14ValueMap<u32, Vec<(u32, u32)>> = F14ValueMap::new(); // hub -> [(leaf, lid)]
            let mut leaf_into_binary: F14ValueMap<u32, (u32, u32)> = F14ValueMap::new(); // bin_cluster -> (leaf, lid)
            let mut created_next: Vec<u32> = Vec::new();

            for &c in &active {
                if merged.contains_key(&c) {
                    continue;
                }
                let deg = self.clusters[c as usize].ext_edges.len();
                if deg == 0 {
                    // Already a root cluster at `lvl` — stays at `lvl` (done!).
                    merged.insert(c, ());
                    continue;
                }
                if deg == 1 {
                    let lid = self.clusters[c as usize].ext_edges[0];
                    let (nbr, end_c, end_n) = self.other_cluster(lid, c);
                    if merged.contains_key(&nbr) {
                        continue;
                    }
                    let ndeg = self.clusters[nbr as usize].ext_edges.len();
                    if ndeg == 1 {
                        // Isolated edge (c, nbr): Compress into a degree-0 root!
                        let orig_edge = self.ledges[lid as usize].orig_edge;
                        let par = self.alloc_cluster(Cluster {
                            level: (lvl + 1) as u8,
                            parent: NONE,
                            raked_slot: NONE,
                            kind: ClusterKind::Compress {
                                left: c,
                                right: nbr,
                                mid_edge: orig_edge,
                                m1: end_c,
                                m2: end_n,
                                left_has_outer: false,
                                right_has_outer: false,
                            },
                            boundary_a: NONE,
                            boundary_b: NONE,
                            ext_edges: Vec::new(),
                            subtree_agg: M::default(),
                            subtree_size: 0,
                            path_a_to_b: M::default(),
                            path_b_to_a: M::default(),
                            path_hops: 0,
                            near_a: (u32::MAX, NONE),
                            near_b: (u32::MAX, NONE),
                            alive: true,
                        });
                        self.clusters[c as usize].parent = par;
                        self.clusters[nbr as usize].parent = par;
                        self.pull_cluster(par);
                        merged.insert(c, ());
                        merged.insert(nbr, ());
                        created_next.push(par);
                    } else if self.clusters[nbr as usize].boundary_a
                        == self.clusters[nbr as usize].boundary_b
                    {
                        // Single-boundary neighbor (hub or single-vertex deg-2): unbounded fan-out rake!
                        rakes_for_hub.entry(nbr).or_default().push((c, lid));
                        merged.insert(c, ());
                    } else if !leaf_into_binary.contains_key(&nbr) {
                        // Binary deg-2 cluster absorbs at most 1 leaf via Compress this round.
                        leaf_into_binary.insert(nbr, (c, lid));
                        merged.insert(c, ());
                    }
                }
            }

            // Materialize Hub clusters (unbounded fan-out rake!).
            for (hub_spine, leaves) in rakes_for_hub {
                merged.insert(hub_spine, ());
                let mut raked_root = NONE;
                for &(leaf, lid) in &leaves {
                    let orig_edge = self.ledges[lid as usize].orig_edge;
                    let rslot = self.alloc_raked(leaf, orig_edge);
                    raked_root = self.raked_insert(raked_root, rslot);
                    self.clusters[leaf as usize].raked_slot = rslot;
                }
                let par = self.alloc_cluster(Cluster {
                    level: (lvl + 1) as u8,
                    parent: NONE,
                    raked_slot: NONE,
                    kind: ClusterKind::Hub {
                        spine: hub_spine,
                        raked_root,
                    },
                    boundary_a: NONE,
                    boundary_b: NONE,
                    ext_edges: Vec::new(),
                    subtree_agg: M::default(),
                    subtree_size: 0,
                    path_a_to_b: M::default(),
                    path_b_to_a: M::default(),
                    path_hops: 0,
                    near_a: (u32::MAX, NONE),
                    near_b: (u32::MAX, NONE),
                    alive: true,
                });
                self.clusters[hub_spine as usize].parent = par;
                for &(leaf, _) in &leaves {
                    self.clusters[leaf as usize].parent = par;
                }
                created_next.push(par);
            }

            // Materialize Leaf-into-Binary Compress clusters.
            for (bin_c, (leaf, lid)) in leaf_into_binary {
                merged.insert(bin_c, ());
                let (_, end_leaf, end_bin) = self.other_cluster(lid, leaf);
                let orig_edge = self.ledges[lid as usize].orig_edge;
                let par = self.alloc_cluster(Cluster {
                    level: (lvl + 1) as u8,
                    parent: NONE,
                    raked_slot: NONE,
                    kind: ClusterKind::Compress {
                        left: leaf,
                        right: bin_c,
                        mid_edge: orig_edge,
                        m1: end_leaf,
                        m2: end_bin,
                        left_has_outer: false,
                        right_has_outer: true,
                    },
                    boundary_a: NONE,
                    boundary_b: NONE,
                    ext_edges: Vec::new(),
                    subtree_agg: M::default(),
                    subtree_size: 0,
                    path_a_to_b: M::default(),
                    path_b_to_a: M::default(),
                    path_hops: 0,
                    near_a: (u32::MAX, NONE),
                    near_b: (u32::MAX, NONE),
                    alive: true,
                });
                self.clusters[leaf as usize].parent = par;
                self.clusters[bin_c as usize].parent = par;
                created_next.push(par);
            }

            // Phase 2: Compress adjacent unmerged degree-2 clusters using deterministic hash matching!
            let mut deg2_candidates: Vec<u32> = Vec::new();
            for &c in &active {
                if !merged.contains_key(&c) && self.clusters[c as usize].ext_edges.len() == 2 {
                    deg2_candidates.push(c);
                }
            }
            // Sort by deterministic hash priority so local maxima match greedily (independent set, >= 1/3 matched!).
            deg2_candidates.sort_unstable_by_key(|&c| {
                std::cmp::Reverse(mix32(((lvl as u64) << 32) ^ (c as u64)))
            });

            for &c in &deg2_candidates {
                if merged.contains_key(&c) {
                    continue;
                }
                // Try pairing with an unmerged degree-2 neighbor!
                let mut partner = None;
                for &lid in &self.clusters[c as usize].ext_edges {
                    let (nbr, end_c, end_n) = self.other_cluster(lid, c);
                    if !merged.contains_key(&nbr)
                        && self.clusters[nbr as usize].parent == NONE
                        && self.clusters[nbr as usize].ext_edges.len() == 2
                    {
                        partner = Some((nbr, lid, end_c, end_n));
                        break;
                    }
                }
                if let Some((nbr, lid, end_c, end_n)) = partner {
                    merged.insert(c, ());
                    merged.insert(nbr, ());
                    let orig_edge = self.ledges[lid as usize].orig_edge;
                    let par = self.alloc_cluster(Cluster {
                        level: (lvl + 1) as u8,
                        parent: NONE,
                        raked_slot: NONE,
                        kind: ClusterKind::Compress {
                            left: c,
                            right: nbr,
                            mid_edge: orig_edge,
                            m1: end_c,
                            m2: end_n,
                            left_has_outer: true,
                            right_has_outer: true,
                        },
                        boundary_a: NONE,
                        boundary_b: NONE,
                        ext_edges: Vec::new(),
                        subtree_agg: M::default(),
                        subtree_size: 0,
                        path_a_to_b: M::default(),
                        path_b_to_a: M::default(),
                        path_hops: 0,
                        near_a: (u32::MAX, NONE),
                        near_b: (u32::MAX, NONE),
                        alive: true,
                    });
                    self.clusters[c as usize].parent = par;
                    self.clusters[nbr as usize].parent = par;
                    created_next.push(par);
                }
            }

            // Phase 3: Promote remaining unmerged clusters with deg >= 1 to level `lvl + 1`.
            for &c in &active {
                if merged.contains_key(&c) {
                    continue;
                }
                let par = self.alloc_cluster(Cluster {
                    level: (lvl + 1) as u8,
                    parent: NONE,
                    raked_slot: NONE,
                    kind: ClusterKind::Promote { child: c },
                    boundary_a: NONE,
                    boundary_b: NONE,
                    ext_edges: Vec::new(),
                    subtree_agg: M::default(),
                    subtree_size: 0,
                    path_a_to_b: M::default(),
                    path_b_to_a: M::default(),
                    path_hops: 0,
                    near_a: (u32::MAX, NONE),
                    near_b: (u32::MAX, NONE),
                    alive: true,
                });
                self.clusters[c as usize].parent = par;
                created_next.push(par);
            }

            // Lift surviving external edges between distinct parents onto level `lvl + 1`.
            let mut lifted_edges = F14ValueMap::<u32, ()>::new();
            for &c in &active {
                let pc = self.clusters[c as usize].parent;
                if pc == NONE {
                    continue;
                }
                let ext_copy: Vec<u32> = self.clusters[c as usize].ext_edges.clone();
                for lid in ext_copy {
                    if !self.ledges[lid as usize].alive || lifted_edges.contains_key(&lid) {
                        continue;
                    }
                    let (nbr, end_c, end_n) = self.other_cluster(lid, c);
                    let pn = self.clusters[nbr as usize].parent;
                    debug_assert_ne!(pn, NONE);
                    if pc != pn {
                        lifted_edges.insert(lid, ());
                        let orig_edge = self.ledges[lid as usize].orig_edge;
                        self.add_level_edge(pc, pn, orig_edge, end_c, end_n);
                    }
                }
            }

            // Pull summaries on all newly created level-(lvl+1) clusters & enqueue if non-root.
            for &par in &created_next {
                self.pull_cluster(par);
                if !self.clusters[par as usize].ext_edges.is_empty() {
                    Self::mark_dirty(dirty, lvl + 1, par);
                }
            }

            lvl += 1;
        }
    }

    // ------------------------------------------------------------------------
    // Public Mutations: link, cut, batch, update_vertex, update_edge, mark
    // ------------------------------------------------------------------------

    /// Link two **disconnected** trees with an edge carrying `M::default()` weight in $O(\log V)$.
    #[inline]
    pub fn link(&mut self, u: u32, v: u32) -> bool {
        self.link_weighted(u, v, M::default())
    }

    /// Link two **disconnected** trees with edge `(u, v)` carrying `weight` in $O(\log V)$.
    ///
    /// Returns `false` if `u == v` or `u` and `v` are already connected.
    pub fn link_weighted(&mut self, u: u32, v: u32, weight: M) -> bool {
        if u == v || self.connected(u, v) {
            return false;
        }
        let eid = self.alloc_orig_edge(weight);
        self.edge_map.insert(edge_key(u, v), eid);

        // Fast O(log deg) leaf-link when attaching an isolated vertex onto an existing Hub.
        if !self.try_fast_leaf_link(u, v, eid) && !self.try_fast_leaf_link(v, u, eid) {
            let mut dirty = Vec::new();
            self.dissolve_ancestors(u, &mut dirty);
            self.dissolve_ancestors(v, &mut dirty);
            self.add_level_edge(u, v, eid, u, v);
            Self::mark_dirty(&mut dirty, 0, u);
            Self::mark_dirty(&mut dirty, 0, v);
            self.recontract(&mut dirty);
        }
        self.num_components -= 1;
        true
    }

    fn try_fast_leaf_link(&mut self, leaf: u32, hub_v: u32, eid: u32) -> bool {
        if self.clusters[leaf as usize].parent != NONE
            || !self.clusters[leaf as usize].ext_edges.is_empty()
        {
            return false;
        }
        let hub = self.clusters[hub_v as usize].parent;
        if hub == NONE {
            return false;
        }
        let ClusterKind::Hub { spine, raked_root } = self.clusters[hub as usize].kind else {
            return false;
        };
        if spine != hub_v {
            return false;
        }
        self.add_level_edge(leaf, hub_v, eid, leaf, hub_v);
        self.pull_cluster(leaf);
        let rslot = self.alloc_raked(leaf, eid);
        let new_root = self.raked_insert(raked_root, rslot);
        self.clusters[hub as usize].kind = ClusterKind::Hub {
            spine,
            raked_root: new_root,
        };
        self.clusters[leaf as usize].parent = hub;
        self.clusters[leaf as usize].raked_slot = rslot;
        self.pull_up_from(hub);
        true
    }

    /// Cut existing tree edge `(u, v)` in $O(\log V)$.
    pub fn cut(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let Some(eid) = self.edge_map.remove(&edge_key(u, v)) else {
            return false;
        };

        let mut dirty = Vec::new();
        // Fast O(log deg) leaf-cut check: if one endpoint is a leaf raked directly into
        // a Hub whose spine is the other endpoint, detach ONLY that leaf!
        let fast_done = self.try_fast_leaf_cut(u, v, eid) || self.try_fast_leaf_cut(v, u, eid);
        if !fast_done {
            self.dissolve_ancestors(u, &mut dirty);
            self.dissolve_ancestors(v, &mut dirty);
            if let Some(lid) = self.find_level0_edge(u, eid) {
                self.remove_level_edge(lid);
            }
            Self::mark_dirty(&mut dirty, 0, u);
            Self::mark_dirty(&mut dirty, 0, v);
            self.recontract(&mut dirty);
        }

        self.edges[eid as usize].alive = false;
        self.free_edges.push(eid);
        self.num_components += 1;
        true
    }

    /// Fast O(log deg) leaf cut when `leaf` is a degree-1 vertex raked directly into
    /// a Hub cluster whose spine is `hub_v` (never touches the other 9,999 raked leaves!).
    fn try_fast_leaf_cut(&mut self, leaf: u32, hub_v: u32, eid: u32) -> bool {
        let rslot = self.clusters[leaf as usize].raked_slot;
        let hub = self.clusters[leaf as usize].parent;
        if rslot == NONE || hub == NONE {
            return false;
        }
        let ClusterKind::Hub { spine, raked_root } = self.clusters[hub as usize].kind else {
            return false;
        };
        if spine != hub_v || self.raked_nodes[rslot as usize].attach_edge != eid {
            return false;
        }
        // Only take the fast path if hub still has at least one other raked leaf!
        let new_root = self.raked_remove(raked_root, rslot);
        if new_root == NONE {
            // Re-insert and fall back to normal uncontract so the empty Hub collapses cleanly.
            let restored = self.raked_insert(NONE, rslot);
            self.clusters[hub as usize].kind = ClusterKind::Hub {
                spine,
                raked_root: restored,
            };
            return false;
        }
        self.clusters[hub as usize].kind = ClusterKind::Hub {
            spine,
            raked_root: new_root,
        };
        self.free_raked.push(rslot);
        self.clusters[leaf as usize].parent = NONE;
        self.clusters[leaf as usize].raked_slot = NONE;

        if let Some(lid) = self.find_level0_edge(leaf, eid) {
            self.remove_level_edge(lid);
        }
        self.pull_cluster(leaf);
        self.pull_up_from(hub);
        true
    }

    /// Batch-link multiple edges `(u, v, weight)`, amortizing uncontraction and
    /// recontraction across all shared ancestor clusters.
    ///
    /// Edges whose endpoints are already connected (or `u == v`) are skipped. Returns the
    /// number of edges actually linked.
    pub fn link_batch(&mut self, batch: &[(u32, u32, M)]) -> usize {
        if batch.is_empty() {
            return 0;
        }
        // First dissolve ancestors for all candidate endpoints that can be linked without creating cycles.
        let mut dirty = Vec::new();
        let mut linked = 0usize;
        // Track connectivity incrementally with a lightweight check via current roots / tiny DSU over touched roots.
        let mut parent_dsu: F14ValueMap<u32, u32> = F14ValueMap::new();
        fn find_dsu(map: &mut F14ValueMap<u32, u32>, mut x: u32) -> u32 {
            while let Some(&p) = map.get(&x) {
                if p == x {
                    break;
                }
                x = p;
            }
            x
        }

        let mut accepted = Vec::with_capacity(batch.len());
        for (u, v, w) in batch {
            let (u, v) = (*u, *v);
            if u == v {
                continue;
            }
            let ru = self.find_root_cluster(u);
            let rv = self.find_root_cluster(v);
            let du = find_dsu(&mut parent_dsu, ru);
            let dv = find_dsu(&mut parent_dsu, rv);
            if du == dv {
                continue;
            }
            parent_dsu.insert(du, dv);
            accepted.push((u, v, w.clone()));
        }

        for &(u, v, _) in &accepted {
            self.dissolve_ancestors(u, &mut dirty);
            self.dissolve_ancestors(v, &mut dirty);
        }
        for (u, v, w) in accepted {
            let eid = self.alloc_orig_edge(w);
            self.edge_map.insert(edge_key(u, v), eid);
            self.add_level_edge(u, v, eid, u, v);
            Self::mark_dirty(&mut dirty, 0, u);
            Self::mark_dirty(&mut dirty, 0, v);
            linked += 1;
            self.num_components -= 1;
        }
        self.recontract(&mut dirty);
        linked
    }

    /// Batch-cut multiple edges `(u, v)`, amortizing ancestor dissolution and recontraction
    /// across the batch. Returns the number of edges actually removed.
    pub fn cut_batch(&mut self, batch: &[(u32, u32)]) -> usize {
        if batch.is_empty() {
            return 0;
        }
        let mut dirty = Vec::new();
        let mut to_remove = Vec::with_capacity(batch.len());
        for &(u, v) in batch {
            if u == v {
                continue;
            }
            if let Some(eid) = self.edge_map.remove(&edge_key(u, v)) {
                to_remove.push((u, v, eid));
            }
        }
        if to_remove.is_empty() {
            return 0;
        }
        for &(u, v, _) in &to_remove {
            self.dissolve_ancestors(u, &mut dirty);
            self.dissolve_ancestors(v, &mut dirty);
        }
        let removed = to_remove.len();
        for (u, v, eid) in to_remove {
            if let Some(lid) = self.find_level0_edge(u, eid) {
                self.remove_level_edge(lid);
            }
            self.edges[eid as usize].alive = false;
            self.free_edges.push(eid);
            Self::mark_dirty(&mut dirty, 0, u);
            Self::mark_dirty(&mut dirty, 0, v);
            self.num_components += 1;
        }
        self.recontract(&mut dirty);
        removed
    }

    /// Update vertex `v`'s monoid weight in $O(\log V)$ without modifying topology.
    pub fn update_vertex(&mut self, v: u32, val: M) {
        self.v_val[v as usize] = val;
        self.pull_up_from(v);
    }

    /// Update edge `(u, v)`'s monoid weight in $O(\log V)$ without modifying topology.
    /// Returns `false` if `(u, v)` does not exist.
    pub fn update_edge(&mut self, u: u32, v: u32, weight: M) -> bool {
        if u == v {
            return false;
        }
        let Some(&eid) = self.edge_map.get(&edge_key(u, v)) else {
            return false;
        };
        self.edges[eid as usize].weight = weight;
        // Walk up from both `u` and `v` to refresh whichever ancestor cluster absorbs `eid`.
        self.pull_up_from(u);
        self.pull_up_from(v);
        true
    }

    /// Mark or unmark vertex `v` for [`Self::nearest_marked`] queries in $O(\log V)$.
    pub fn set_marked(&mut self, v: u32, marked: bool) {
        if self.v_marked[v as usize] == marked {
            return;
        }
        self.v_marked[v as usize] = marked;
        self.pull_up_from(v);
    }

    #[inline]
    fn alloc_orig_edge(&mut self, weight: M) -> u32 {
        let e = OrigEdge {
            weight,
            alive: true,
        };
        if let Some(id) = self.free_edges.pop() {
            self.edges[id as usize] = e;
            id
        } else {
            let id = self.edges.len() as u32;
            self.edges.push(e);
            id
        }
    }

    #[inline]
    fn find_level0_edge(&self, u: u32, orig_eid: u32) -> Option<u32> {
        self.clusters[u as usize]
            .ext_edges
            .iter()
            .copied()
            .find(|&lid| self.ledges[lid as usize].orig_edge == orig_eid)
    }

    // ------------------------------------------------------------------------
    // O(log V) Queries: path_aggregate, path_len, kth_on_path, lca,
    //                   subtree_aggregate, nearest_marked
    // ------------------------------------------------------------------------

    /// Build the upward path of half-open aggregates `[u .. c.boundary_a)` and `[u .. c.boundary_b)`
    /// from level-0 vertex `u` to the root cluster in $O(\log V)$.
    fn climb_path(&self, u: u32) -> Vec<UpStep<M>> {
        let mut steps = Vec::with_capacity(24);
        let mut cur = u;
        let mut agg_a = M::default();
        let mut agg_b = M::default();
        let mut hops_a = 0u32;
        let mut hops_b = 0u32;

        loop {
            steps.push(UpStep {
                cluster: cur,
                agg_a: agg_a.clone(),
                agg_b: agg_b.clone(),
                hops_a,
                hops_b,
            });
            let p = self.clusters[cur as usize].parent;
            if p == NONE {
                break;
            }
            let pc = &self.clusters[p as usize];
            match pc.kind {
                ClusterKind::Vertex { .. } => unreachable!(),
                ClusterKind::Promote { .. } => {
                    // Boundaries and path stay identical.
                }
                ClusterKind::Hub { spine, .. } => {
                    if cur == spine {
                        // Already at hub vertex `h`: both boundaries are `h`.
                    } else {
                        let rslot = self.clusters[cur as usize].raked_slot;
                        let ae = self.raked_nodes[rslot as usize].attach_edge;
                        let m_end = self.clusters[cur as usize].boundary_a;
                        // Exit `cur` at `m_end`, cross `ae`, arrive at `h` (excluding `h`).
                        let next_agg = agg_a
                            .combine(&self.v_val[m_end as usize])
                            .combine(&self.edges[ae as usize].weight);
                        let next_hops = hops_a + 1;
                        agg_a = next_agg.clone();
                        agg_b = next_agg;
                        hops_a = next_hops;
                        hops_b = next_hops;
                    }
                }
                ClusterKind::Compress {
                    left,
                    right,
                    mid_edge,
                    m1,
                    m2,
                    left_has_outer,
                    right_has_outer,
                } => {
                    let lc = &self.clusters[left as usize];
                    let rc = &self.clusters[right as usize];
                    let ew = &self.edges[mid_edge as usize].weight;
                    if cur == left {
                        // Extract [u .. la) and [u .. m1).
                        let (u_to_la, h_la, u_to_m1, h_m1) = if lc.boundary_a == lc.boundary_b {
                            (agg_a.clone(), hops_a, agg_a.clone(), hops_a)
                        } else if lc.boundary_b == m1 {
                            (agg_a.clone(), hops_a, agg_b.clone(), hops_b)
                        } else {
                            (agg_b.clone(), hops_b, agg_a.clone(), hops_a)
                        };
                        // Path [m2 .. rb) across right.
                        let (r_m2_to_b, rh) = if rc.boundary_a == rc.boundary_b {
                            (M::default(), 0)
                        } else if rc.boundary_a == m2 {
                            (rc.path_a_to_b.clone(), rc.path_hops)
                        } else {
                            (rc.path_b_to_a.clone(), rc.path_hops)
                        };
                        let u_to_rb = u_to_m1
                            .combine(&self.v_val[m1 as usize])
                            .combine(ew)
                            .combine(&r_m2_to_b);
                        let h_rb = h_m1 + 1 + rh;

                        match (left_has_outer, right_has_outer) {
                            (true, true) => {
                                agg_a = u_to_la;
                                hops_a = h_la;
                                agg_b = u_to_rb;
                                hops_b = h_rb;
                            }
                            (true, false) => {
                                agg_a = u_to_la.clone();
                                agg_b = u_to_la;
                                hops_a = h_la;
                                hops_b = h_la;
                            }
                            (false, true) => {
                                agg_a = u_to_rb.clone();
                                agg_b = u_to_rb;
                                hops_a = h_rb;
                                hops_b = h_rb;
                            }
                            (false, false) => {
                                agg_a = M::default();
                                agg_b = M::default();
                                hops_a = 0;
                                hops_b = 0;
                            }
                        }
                    } else {
                        debug_assert_eq!(cur, right);
                        let (u_to_m2, h_m2, u_to_rb, h_rb) = if rc.boundary_a == rc.boundary_b {
                            (agg_a.clone(), hops_a, agg_a.clone(), hops_a)
                        } else if rc.boundary_a == m2 {
                            (agg_a.clone(), hops_a, agg_b.clone(), hops_b)
                        } else {
                            (agg_b.clone(), hops_b, agg_a.clone(), hops_a)
                        };
                        // Path [m1 .. la) across left.
                        let (l_m1_to_a, lh) = if lc.boundary_a == lc.boundary_b {
                            (M::default(), 0)
                        } else if lc.boundary_b == m1 {
                            (lc.path_b_to_a.clone(), lc.path_hops)
                        } else {
                            (lc.path_a_to_b.clone(), lc.path_hops)
                        };
                        let u_to_la = u_to_m2
                            .combine(&self.v_val[m2 as usize])
                            .combine(&ew.reverse())
                            .combine(&l_m1_to_a);
                        let h_la = h_m2 + 1 + lh;

                        match (left_has_outer, right_has_outer) {
                            (true, true) => {
                                agg_a = u_to_la;
                                hops_a = h_la;
                                agg_b = u_to_rb;
                                hops_b = h_rb;
                            }
                            (true, false) => {
                                agg_a = u_to_la.clone();
                                agg_b = u_to_la;
                                hops_a = h_la;
                                hops_b = h_la;
                            }
                            (false, true) => {
                                agg_a = u_to_rb.clone();
                                agg_b = u_to_rb;
                                hops_a = h_rb;
                                hops_b = h_rb;
                            }
                            (false, false) => {
                                agg_a = M::default();
                                agg_b = M::default();
                                hops_a = 0;
                                hops_b = 0;
                            }
                        }
                    }
                }
            }
            cur = p;
        }
        steps
    }

    fn path_query_internal(&self, u: u32, v: u32) -> Option<(M, u32)> {
        if u == v {
            return Some((self.v_val[u as usize].clone(), 0));
        }
        let su = self.climb_path(u);
        let sv = self.climb_path(v);
        if su.last()?.cluster != sv.last()?.cluster {
            return None;
        }

        // Find the lowest common ancestor cluster where su and sv diverge.
        let mut iu = su.len() - 1;
        let mut iv = sv.len() - 1;
        while iu > 0 && iv > 0 && su[iu - 1].cluster == sv[iv - 1].cluster {
            iu -= 1;
            iv -= 1;
        }
        let lca = su[iu].cluster;
        let cu = &su[iu - 1];
        let cv = &sv[iv - 1];
        let lc = &self.clusters[lca as usize];

        match lc.kind {
            ClusterKind::Hub { spine, .. } => {
                let h = self.clusters[spine as usize].boundary_a;
                let (u_to_h, hu) = if cu.cluster == spine {
                    (cu.agg_a.clone(), cu.hops_a)
                } else {
                    let rslot = self.clusters[cu.cluster as usize].raked_slot;
                    let ae = self.raked_nodes[rslot as usize].attach_edge;
                    let m = self.clusters[cu.cluster as usize].boundary_a;
                    (
                        cu.agg_a
                            .combine(&self.v_val[m as usize])
                            .combine(&self.edges[ae as usize].weight),
                        cu.hops_a + 1,
                    )
                };
                let (v_to_h, hv) = if cv.cluster == spine {
                    (cv.agg_a.clone(), cv.hops_a)
                } else {
                    let rslot = self.clusters[cv.cluster as usize].raked_slot;
                    let ae = self.raked_nodes[rslot as usize].attach_edge;
                    let m = self.clusters[cv.cluster as usize].boundary_a;
                    (
                        cv.agg_a
                            .combine(&self.v_val[m as usize])
                            .combine(&self.edges[ae as usize].weight),
                        cv.hops_a + 1,
                    )
                };
                let agg = u_to_h
                    .combine(&self.v_val[h as usize])
                    .combine(&v_to_h.reverse());
                Some((agg, hu + hv))
            }
            ClusterKind::Compress {
                left,
                right,
                mid_edge,
                m1,
                m2,
                ..
            } => {
                let ew = &self.edges[mid_edge as usize].weight;
                let (u_is_left, step_l, step_r) = if cu.cluster == left {
                    (true, cu, cv)
                } else {
                    debug_assert_eq!(cu.cluster, right);
                    (false, cv, cu)
                };
                let l_cl = &self.clusters[left as usize];
                let r_cl = &self.clusters[right as usize];
                let (l_to_m1, hl) = if l_cl.boundary_a == l_cl.boundary_b {
                    (step_l.agg_a.clone(), step_l.hops_a)
                } else if l_cl.boundary_b == m1 {
                    (step_l.agg_b.clone(), step_l.hops_b)
                } else {
                    (step_l.agg_a.clone(), step_l.hops_a)
                };
                let (r_to_m2, hr) = if r_cl.boundary_a == r_cl.boundary_b || r_cl.boundary_a == m2 {
                    (step_r.agg_a.clone(), step_r.hops_a)
                } else {
                    (step_r.agg_b.clone(), step_r.hops_b)
                };
                let agg_l_to_r = l_to_m1
                    .combine(&self.v_val[m1 as usize])
                    .combine(ew)
                    .combine(&self.v_val[m2 as usize])
                    .combine(&r_to_m2.reverse());
                let agg = if u_is_left {
                    agg_l_to_r
                } else {
                    agg_l_to_r.reverse()
                };
                Some((agg, hl + 1 + hr))
            }
            ClusterKind::Vertex { .. } | ClusterKind::Promote { .. } => {
                unreachable!("LCA of distinct children must be Hub or Compress")
            }
        }
    }

    /// Fold all vertex and edge weights along the unique path `u -> ... -> v` in $O(\log V)$.
    ///
    /// Returns `None` if `u` and `v` are in different components.
    #[inline]
    pub fn path_aggregate(&self, u: u32, v: u32) -> Option<M> {
        self.path_query_internal(u, v).map(|(agg, _)| agg)
    }

    /// Exact hop count (number of edges) along the unique path `u -> ... -> v` in $O(\log V)$.
    ///
    /// Returns `None` if `u` and `v` are in different components.
    #[inline]
    pub fn path_len(&self, u: u32, v: u32) -> Option<u32> {
        self.path_query_internal(u, v).map(|(_, h)| h)
    }

    /// Descend inside cluster `c` along its spine from `start_end` toward its opposite
    /// boundary to return the vertex exactly `k` hops from `start_end` (`0 <= k <= c.path_hops`).
    fn descend_spine(&self, mut c: u32, mut start_end: u32, mut k: u32) -> u32 {
        loop {
            if k == 0 {
                return start_end;
            }
            let cl = &self.clusters[c as usize];
            match cl.kind {
                ClusterKind::Vertex { vertex } => return vertex,
                ClusterKind::Promote { child } => c = child,
                ClusterKind::Hub { spine, .. } => c = spine,
                ClusterKind::Compress {
                    left,
                    right,
                    m1,
                    m2,
                    ..
                } => {
                    let lc = &self.clusters[left as usize];
                    let rc = &self.clusters[right as usize];
                    let left_outer = if lc.boundary_a == lc.boundary_b || lc.boundary_b == m1 {
                        lc.boundary_a
                    } else {
                        lc.boundary_b
                    };
                    let right_outer = if rc.boundary_a == rc.boundary_b {
                        rc.boundary_a
                    } else if rc.boundary_a == m2 {
                        rc.boundary_b
                    } else {
                        rc.boundary_a
                    };
                    if start_end == left_outer {
                        if k <= lc.path_hops {
                            c = left;
                        } else {
                            k -= lc.path_hops + 1;
                            c = right;
                            start_end = m2;
                        }
                    } else {
                        debug_assert_eq!(start_end, right_outer);
                        if k <= rc.path_hops {
                            c = right;
                        } else {
                            k -= rc.path_hops + 1;
                            c = left;
                            start_end = m1;
                        }
                    }
                }
            }
        }
    }

    /// Extract the sequence of `(cluster, from_end, to_end, hops)` spine segments along
    /// `[u .. target_end)` inside `steps[0..=top_idx]`, then find the `k`-th vertex from `u`.
    fn walk_up_kth(&self, steps: &[UpStep<M>], top_idx: usize, end_is_a: bool, k: u32) -> u32 {
        if k == 0 {
            return steps[0].cluster; // level-0 vertex u
        }
        // Walk top-down from `top_idx` down to `0`! At each step, determine whether `k` falls
        // inside the sub-path before exiting child `cur` or in the sibling bridge!
        let mut idx = top_idx;
        let mut target_a = end_is_a;
        let rem = k;

        while idx > 0 {
            let par = steps[idx].cluster;
            let cur = steps[idx - 1].cluster;
            let pc = &self.clusters[par as usize];
            match pc.kind {
                ClusterKind::Vertex { .. } => unreachable!(),
                ClusterKind::Promote { .. } => {
                    idx -= 1;
                }
                ClusterKind::Hub { spine, .. } => {
                    if cur == spine {
                        target_a = true;
                        idx -= 1;
                    } else {
                        let cur_hops = steps[idx - 1].hops_a;
                        if rem <= cur_hops {
                            target_a = true;
                            idx -= 1;
                        } else {
                            // `rem == cur_hops + 1` -> the hub vertex itself!
                            return self.clusters[spine as usize].boundary_a;
                        }
                    }
                }
                ClusterKind::Compress {
                    left,
                    right,
                    m1,
                    m2,
                    left_has_outer,
                    right_has_outer,
                    ..
                } => {
                    let lc = &self.clusters[left as usize];
                    let rc = &self.clusters[right as usize];
                    // Determine whether parent's requested target is left's outer (`la`) or right's outer (`rb`).
                    let want_left_outer = match (left_has_outer, right_has_outer) {
                        (true, true) => target_a,
                        (true, false) => true,
                        (false, true) => false,
                        (false, false) => unreachable!(),
                    };
                    if cur == left {
                        if want_left_outer {
                            // Stay inside left toward `la`.
                            target_a = lc.boundary_a == lc.boundary_b || lc.boundary_b == m1;
                            idx -= 1;
                        } else {
                            // Go to `m1`, cross `(m1, m2)`, then along `right` from `m2` to `rb`.
                            let m1_is_a = lc.boundary_a == lc.boundary_b || lc.boundary_a == m1;
                            let h_to_m1 = if m1_is_a {
                                steps[idx - 1].hops_a
                            } else {
                                steps[idx - 1].hops_b
                            };
                            if rem <= h_to_m1 {
                                target_a = m1_is_a;
                                idx -= 1;
                            } else {
                                return self.descend_spine(right, m2, rem - h_to_m1 - 1);
                            }
                        }
                    } else {
                        debug_assert_eq!(cur, right);
                        if !want_left_outer {
                            // Stay inside right toward `rb`.
                            target_a = if rc.boundary_a == rc.boundary_b {
                                true
                            } else {
                                rc.boundary_b == m2
                            };
                            idx -= 1;
                        } else {
                            let m2_is_a = rc.boundary_a == rc.boundary_b || rc.boundary_a == m2;
                            let h_to_m2 = if m2_is_a {
                                steps[idx - 1].hops_a
                            } else {
                                steps[idx - 1].hops_b
                            };
                            if rem <= h_to_m2 {
                                target_a = m2_is_a;
                                idx -= 1;
                            } else {
                                return self.descend_spine(left, m1, rem - h_to_m2 - 1);
                            }
                        }
                    }
                }
            }
        }
        let _ = rem;
        steps[0].cluster
    }

    /// Return the `k`-th vertex along the unique path from `u` to `v` (`k = 0` returns `u`,
    /// `k = path_len(u, v)` returns `v`) in $O(\log V)$.
    ///
    /// Returns `None` if `u` and `v` are disconnected or `k > path_len(u, v)`.
    pub fn kth_on_path(&self, u: u32, v: u32, k: u32) -> Option<u32> {
        if u == v {
            return (k == 0).then_some(u);
        }
        let su = self.climb_path(u);
        let sv = self.climb_path(v);
        if su.last()?.cluster != sv.last()?.cluster {
            return None;
        }
        let mut iu = su.len() - 1;
        let mut iv = sv.len() - 1;
        while iu > 0 && iv > 0 && su[iu - 1].cluster == sv[iv - 1].cluster {
            iu -= 1;
            iv -= 1;
        }
        let lca = su[iu].cluster;
        let cu = &su[iu - 1];
        let cv = &sv[iv - 1];

        match self.clusters[lca as usize].kind {
            ClusterKind::Hub { spine, .. } => {
                let h = self.clusters[spine as usize].boundary_a;
                let hu = if cu.cluster == spine {
                    cu.hops_a
                } else {
                    cu.hops_a + 1
                };
                let hv = if cv.cluster == spine {
                    cv.hops_a
                } else {
                    cv.hops_a + 1
                };
                let total = hu + hv;
                if k > total {
                    return None;
                }
                if k == hu {
                    Some(h)
                } else if k < hu {
                    Some(self.walk_up_kth(&su, iu - 1, true, k))
                } else {
                    Some(self.walk_up_kth(&sv, iv - 1, true, total - k))
                }
            }
            ClusterKind::Compress {
                left,
                right,
                m1,
                m2,
                ..
            } => {
                let l_cl = &self.clusters[left as usize];
                let r_cl = &self.clusters[right as usize];
                let u_is_left = cu.cluster == left;
                let (m_u, m_v, cl_u, cl_v) = if u_is_left {
                    (m1, m2, l_cl, r_cl)
                } else {
                    (m2, m1, r_cl, l_cl)
                };
                let u_end_is_a = cl_u.boundary_a == cl_u.boundary_b || cl_u.boundary_a == m_u;
                let v_end_is_a = cl_v.boundary_a == cl_v.boundary_b || cl_v.boundary_a == m_v;
                let hu = if u_end_is_a { cu.hops_a } else { cu.hops_b };
                let hv = if v_end_is_a { cv.hops_a } else { cv.hops_b };
                let total = hu + 1 + hv;
                if k > total {
                    return None;
                }
                if k <= hu {
                    Some(self.walk_up_kth(&su, iu - 1, u_end_is_a, k))
                } else {
                    Some(self.walk_up_kth(&sv, iv - 1, v_end_is_a, total - k))
                }
            }
            ClusterKind::Vertex { .. } | ClusterKind::Promote { .. } => unreachable!(),
        }
    }

    /// Lowest common ancestor of `u` and `v` when their tree is rooted at `root` in $O(\log V)$.
    ///
    /// Returns `None` if `u`, `v`, and `root` are not all in the same component.
    pub fn lca(&self, u: u32, v: u32, root: u32) -> Option<u32> {
        let duv = self.path_len(u, v)?;
        let dur = self.path_len(u, root)?;
        let dvr = self.path_len(v, root)?;
        let dist_u_to_lca = (duv + dur - dvr) / 2;
        self.kth_on_path(u, v, dist_u_to_lca)
    }

    /// Monoid aggregate over all vertices and edges in `u`'s subtree when the tree is
    /// rooted at `root` in $O(\log V)$ — works on `&self` even for **non-invertible**
    /// monoids such as [`MinU64`] and [`MaxU64`].
    ///
    /// Returns `None` if `u` and `root` are in different components.
    pub fn subtree_aggregate(&self, u: u32, root: u32) -> Option<M> {
        if !self.connected(u, root) {
            return None;
        }
        if u == root {
            return Some(self.component_aggregate(u));
        }
        // `p` is the unique neighbor of `u` on the path toward `root`.
        let p = self.kth_on_path(u, root, 1)?;

        // Climb from `u` and `p` to find the exact LCA cluster `w` where edge `(u, p)` sits.
        let mut chain_u = Vec::with_capacity(24);
        let mut x = u;
        while x != NONE {
            chain_u.push(x);
            x = self.clusters[x as usize].parent;
        }
        let mut chain_p = Vec::with_capacity(24);
        let mut y = p;
        while y != NONE {
            chain_p.push(y);
            y = self.clusters[y as usize].parent;
        }
        let mut iu = chain_u.len() - 1;
        let mut ip = chain_p.len() - 1;
        while iu > 0 && ip > 0 && chain_u[iu - 1] == chain_p[ip - 1] {
            iu -= 1;
            ip -= 1;
        }
        let w = chain_u[iu];
        let cu = chain_u[iu - 1];
        let cp = chain_p[ip - 1];
        let wc = &self.clusters[w as usize];

        let (mut acc, mut a_is_u, mut b_is_u) = match wc.kind {
            ClusterKind::Hub { spine, .. } => {
                if cu != spine {
                    // `cu` was raked into hub `p` via `(u, p)` -> `cu` IS the entire subtree of `u`!
                    return Some(self.clusters[cu as usize].subtree_agg.clone());
                } else {
                    // `cp` was raked into hub `u` via `(p, u)` -> `u`'s side is spine + all raked except `cp`!
                    let rslot_p = self.clusters[cp as usize].raked_slot;
                    let (other_raked_agg, _) = self.raked_aggregate_excluding(rslot_p);
                    let acc = self.clusters[spine as usize]
                        .subtree_agg
                        .combine(&other_raked_agg);
                    (acc, true, true)
                }
            }
            ClusterKind::Compress {
                left,
                right,
                left_has_outer,
                right_has_outer,
                ..
            } => {
                if cu == left {
                    let acc = self.clusters[left as usize].subtree_agg.clone();
                    match (left_has_outer, right_has_outer) {
                        (true, true) => (acc, true, false),
                        (true, false) => (acc, true, true),
                        (false, true) | (false, false) => return Some(acc),
                    }
                } else {
                    debug_assert_eq!(cu, right);
                    let acc = self.clusters[right as usize].subtree_agg.clone();
                    match (left_has_outer, right_has_outer) {
                        (true, true) => (acc, false, true),
                        (false, true) => (acc, true, true),
                        (true, false) | (false, false) => return Some(acc),
                    }
                }
            }
            ClusterKind::Vertex { .. } | ClusterKind::Promote { .. } => unreachable!(),
        };

        // Climb from `w` to the root cluster, folding every sibling subtree attached to a
        // boundary endpoint on `u`'s side!
        let mut cur = w;
        while self.clusters[cur as usize].parent != NONE {
            let par = self.clusters[cur as usize].parent;
            let pc = &self.clusters[par as usize];
            match pc.kind {
                ClusterKind::Vertex { .. } => unreachable!(),
                ClusterKind::Promote { .. } => {
                    // Same boundaries and side flags.
                }
                ClusterKind::Hub { spine, raked_root } => {
                    if cur == spine {
                        // `cur` is 1-boundary -> `a_is_u` applies to `h`.
                        if a_is_u && raked_root != NONE {
                            acc = acc.combine(&self.raked_nodes[raked_root as usize].sub_agg);
                        }
                        b_is_u = a_is_u;
                    } else {
                        // `cur` was raked into `par` at `cur.boundary_a`.
                        if !a_is_u {
                            // Everything outside `cur` is on `p`'s side -> DONE!
                            return Some(acc);
                        }
                        let rslot = self.clusters[cur as usize].raked_slot;
                        let ae = self.raked_nodes[rslot as usize].attach_edge;
                        let (other_raked_agg, _) = self.raked_aggregate_excluding(rslot);
                        acc = acc
                            .combine(&self.edges[ae as usize].weight)
                            .combine(&self.clusters[spine as usize].subtree_agg)
                            .combine(&other_raked_agg);
                        a_is_u = true;
                        b_is_u = true;
                    }
                }
                ClusterKind::Compress {
                    left,
                    right,
                    mid_edge,
                    m1,
                    m2,
                    left_has_outer,
                    right_has_outer,
                } => {
                    let lc = &self.clusters[left as usize];
                    let rc = &self.clusters[right as usize];
                    let ew = &self.edges[mid_edge as usize].weight;
                    if cur == left {
                        let (outer_u, inner_u) = if lc.boundary_a == lc.boundary_b {
                            (a_is_u, a_is_u)
                        } else if lc.boundary_b == m1 {
                            (a_is_u, b_is_u)
                        } else {
                            (b_is_u, a_is_u)
                        };
                        if inner_u {
                            acc = acc.combine(ew).combine(&rc.subtree_agg);
                        }
                        match (left_has_outer, right_has_outer) {
                            (true, true) => {
                                a_is_u = outer_u;
                                b_is_u = inner_u;
                            }
                            (true, false) => {
                                a_is_u = outer_u;
                                b_is_u = outer_u;
                            }
                            (false, true) => {
                                a_is_u = inner_u;
                                b_is_u = inner_u;
                            }
                            (false, false) => return Some(acc),
                        }
                    } else {
                        debug_assert_eq!(cur, right);
                        let (inner_u, outer_u) = if rc.boundary_a == rc.boundary_b {
                            (a_is_u, a_is_u)
                        } else if rc.boundary_a == m2 {
                            (a_is_u, b_is_u)
                        } else {
                            (b_is_u, a_is_u)
                        };
                        if inner_u {
                            acc = acc.combine(ew).combine(&lc.subtree_agg);
                        }
                        match (left_has_outer, right_has_outer) {
                            (true, true) => {
                                a_is_u = inner_u;
                                b_is_u = outer_u;
                            }
                            (true, false) => {
                                a_is_u = inner_u;
                                b_is_u = inner_u;
                            }
                            (false, true) => {
                                a_is_u = outer_u;
                                b_is_u = outer_u;
                            }
                            (false, false) => return Some(acc),
                        }
                    }
                }
            }
            cur = par;
        }
        Some(acc)
    }

    /// Find the closest marked vertex `(vertex_id, hop_distance)` to `u` in `u`'s connected
    /// component in $O(\log V)$ (breaking ties by smallest `vertex_id`).
    ///
    /// Returns `None` if no vertex in `u`'s component is currently marked.
    pub fn nearest_marked(&self, u: u32) -> Option<(u32, u32)> {
        let mut best: (u32, u32) = if self.v_marked[u as usize] {
            (0, u)
        } else {
            (u32::MAX, NONE)
        };
        let steps = self.climb_path(u);
        for i in 0..steps.len() - 1 {
            let cur = steps[i].cluster;
            let par = steps[i + 1].cluster;
            let pc = &self.clusters[par as usize];
            match pc.kind {
                ClusterKind::Vertex { .. } => unreachable!(),
                ClusterKind::Promote { .. } => {}
                ClusterKind::Hub { spine, raked_root } => {
                    if cur == spine {
                        if raked_root != NONE {
                            let cand = add_near(
                                self.raked_nodes[raked_root as usize].sub_near,
                                steps[i].hops_a,
                            );
                            best = min_near(best, cand);
                        }
                    } else {
                        let d_to_h = steps[i].hops_a + 1;
                        let sp_near = add_near(self.clusters[spine as usize].near_a, d_to_h);
                        best = min_near(best, sp_near);
                        let rslot = self.clusters[cur as usize].raked_slot;
                        let (_, other_near) = self.raked_aggregate_excluding(rslot);
                        best = min_near(best, add_near(other_near, d_to_h));
                    }
                }
                ClusterKind::Compress {
                    left,
                    right,
                    m1,
                    m2,
                    ..
                } => {
                    let lc = &self.clusters[left as usize];
                    let rc = &self.clusters[right as usize];
                    if cur == left {
                        let d_to_m1 = if lc.boundary_a == lc.boundary_b || lc.boundary_a == m1 {
                            steps[i].hops_a
                        } else {
                            steps[i].hops_b
                        };
                        let r_near = if rc.boundary_a == rc.boundary_b || rc.boundary_a == m2 {
                            rc.near_a
                        } else {
                            rc.near_b
                        };
                        best = min_near(best, add_near(r_near, d_to_m1 + 1));
                    } else {
                        let d_to_m2 = if rc.boundary_a == rc.boundary_b || rc.boundary_a == m2 {
                            steps[i].hops_a
                        } else {
                            steps[i].hops_b
                        };
                        let l_near = if lc.boundary_a == lc.boundary_b || lc.boundary_a == m1 {
                            lc.near_a
                        } else {
                            lc.near_b
                        };
                        best = min_near(best, add_near(l_near, d_to_m2 + 1));
                    }
                }
            }
        }
        (best.0 != u32::MAX).then_some((best.1, best.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ufo_star_path_lca_subtree_and_nearest() {
        let mut f = UfoForest::with_weights(vec![
            SumU64(10),
            SumU64(20),
            SumU64(30),
            SumU64(40),
            SumU64(50),
            SumU64(60),
        ]);
        // Build tree: 0 - 1 - 2 - 3 and 1 - 4 and 1 - 5
        assert!(f.link_weighted(0, 1, SumU64(1)));
        assert!(f.link_weighted(1, 2, SumU64(2)));
        assert!(f.link_weighted(2, 3, SumU64(3)));
        assert!(f.link_weighted(1, 4, SumU64(4)));
        assert!(f.link_weighted(1, 5, SumU64(5)));

        assert_eq!(f.component_aggregate(0), SumU64(210 + 15));
        assert_eq!(
            f.path_aggregate(0, 3),
            Some(SumU64(10 + 1 + 20 + 2 + 30 + 3 + 40))
        );
        assert_eq!(
            f.path_aggregate(4, 3),
            Some(SumU64(50 + 4 + 20 + 2 + 30 + 3 + 40))
        );
        assert_eq!(f.path_len(4, 3), Some(3));
        assert_eq!(f.lca(3, 4, 0), Some(1));
        assert_eq!(f.lca(4, 5, 3), Some(1));

        // Subtree of 2 when rooted at 0 = {2, 3} + edge(2,3) = 30 + 40 + 3 = 73
        assert_eq!(f.subtree_aggregate(2, 0), Some(SumU64(73)));
        // Subtree of 1 when rooted at 0 = everything except 0 and edge(0,1) = 225 - 11 = 214
        assert_eq!(f.subtree_aggregate(1, 0), Some(SumU64(214)));

        f.set_marked(3, true);
        f.set_marked(5, true);
        assert_eq!(f.nearest_marked(4), Some((5, 2)));
        assert_eq!(f.nearest_marked(2), Some((3, 1)));

        assert!(f.cut(1, 2));
        assert!(!f.connected(0, 3));
        assert_eq!(f.nearest_marked(0), Some((5, 2)));
        assert_eq!(f.nearest_marked(2), Some((3, 1)));
    }
}
