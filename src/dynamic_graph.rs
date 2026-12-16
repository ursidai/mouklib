//! Fully-dynamic undirected graph connectivity, component monoid aggregation,
//! and shallow dynamic spanning trees.
//!
//! This module implements three complementary, flat-arena dynamic connectivity
//! engines with zero runtime dependencies:
//!
//! 1. **[`EulerTourForest`]** — Flat-slab randomized Treap Euler Tour Tree with
//!    $O(\log V)$ `link`, `cut`, `connected`, `update_weight`, `component_aggregate`,
//!    and **$O(k \log(V/k))$ monoid-guided sparse descent** (`for_each_matching`).
//! 2. **[`DynamicGraph`]** — Space-optimized **Lazy-Level HDT** (Holm–de Lichtenberg–Thorup,
//!    JACM '01 + De Man et al., PVLDB '24/'25 lazy level materialization) over
//!    [`EulerTourForest`]. Delivers **$O(1)$ non-tree edge deletion**, **$O(\log V)$
//!    vertex-weight updates without touching connectivity**, and **$O(\log^2 V)$
//!    amortized worst-case** tree-edge cuts with zero adversarial blowup on long lines
//!    or dense meshes.
//! 3. **[`DTree`]** — Chen, Böhlen & Helmer's shallow dynamic spanning tree
//!    (PVLDB '22 / SIGMOD '25) with $S_d$-minimizing re-rooting and shortcut heuristics.
//!    Lowest memory footprint (~24 B/vertex + edges) and fastest pure connectivity on
//!    mesh / real-world graphs when monoid aggregation is not required.
//!
//! # Where to Use What
//! | Type | Best For | Avoid When |
//! |---|---|---|
//! | [`DynamicGraph`] | General fully-dynamic graphs with **cycles**, component monoid totals (e.g. power grid `supply`, `active_sinks`), sparse active-vertex wakeups, or **adversarial long lines** where worst-case $O(\log^2 V)$ matters | You only maintain a forest (no cycles) — use [`EulerTourForest`] directly |
//! | [`EulerTourForest`] | Dynamic **trees / forests** (no cycles) needing fast `link`/`cut`, whole-component commutative monoids, and $O(k \log(V/k))$ filtered scans | You need path queries (use [`crate::ufo_tree::UfoForest`]) or graphs with cycles (use [`DynamicGraph`]) |
//! | [`DTree`] | **Connectivity-only** dense meshes, spatial grids, or road/social graphs where minimum RAM and fast shallow `connected()` queries dominate | You need component aggregates or adversarial long-path cuts without replacement edges (use [`DynamicGraph`]) |

use crate::f14::F14ValueMap;

const NONE: u32 = u32::MAX;
const BIT_TREE: u8 = 1 << 0;
const BIT_NONTREE: u8 = 1 << 1;

#[inline]
fn edge_key(u: u32, v: u32) -> u64 {
    let (a, b) = if u < v { (u, v) } else { (v, u) };
    ((a as u64) << 32) | (b as u64)
}

#[inline]
fn mix_prio(x: u64) -> u32 {
    let mut z = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    (z ^ (z >> 31)) as u32
}

/// Associative, **commutative** monoid used for whole-component aggregation inside
/// [`EulerTourForest`] and [`DynamicGraph`].
///
/// # Laws
/// - **Identity:** `Self::default()` is the neutral element (`a ⊕ id = id ⊕ a = a`).
/// - **Associativity:** `(a ⊕ b) ⊕ c = a ⊕ (b ⊕ c)`.
/// - **Commutativity:** `a ⊕ b = b ⊕ a` (required because Euler tours visit vertices
///   in an arbitrary tree-traversal order).
///
/// For non-commutative path aggregates along unique tree paths `u -> ... -> v`, use
/// [`crate::ufo_tree::UfoForest`] instead.
pub trait Monoid: Clone + Default {
    /// Combine two monoid values.
    fn combine(&self, other: &Self) -> Self;

    /// In-place combine (`self = self ⊕ other`). Override to avoid extra clones on
    /// larger structs.
    #[inline]
    fn combine_assign(&mut self, other: &Self) {
        *self = self.combine(other);
    }
}

impl Monoid for () {
    #[inline]
    fn combine(&self, _other: &Self) {}

    #[inline]
    fn combine_assign(&mut self, _other: &Self) {}
}

/// Built-in additive `u64` [`Monoid`] (saturating sum).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SumU64(pub u64);

impl Monoid for SumU64 {
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(self.0.saturating_add(other.0))
    }

    #[inline]
    fn combine_assign(&mut self, other: &Self) {
        self.0 = self.0.saturating_add(other.0);
    }
}

// ============================================================================
// 1. Flat-Arena Randomized Treap Euler Tour Forest (with Monoid & Bit Descent)
// ============================================================================

#[derive(Clone, Debug)]
struct EtNode<M> {
    left: u32,
    right: u32,
    parent: u32,
    prio: u32,
    vert_count: u32,
    vertex: u32, // 0..n for vertex nodes, NONE for edge darts
    bits: u8,
    sub_bits: u8,
    val: M,
    agg: M,
}

/// Flat-arena randomized Treap **Euler Tour Forest** maintaining a forest of dynamic
/// trees with $O(\log V)$ `link`, `cut`, `connected`, vertex-weight updates, whole-component
/// commutative [`Monoid`] aggregation, and **$O(k \log(V/k))$ predicate-guided sparse descent**.
///
/// # Where It Shines
/// - **Zero per-node heap allocations:** All vertex nodes and edge-dart nodes live in one
///   contiguous `Vec` slab indexed by `u32`, recycling deleted edge darts via an internal
///   free list.
/// - **Monoid-guided sparse traversal (`for_each_matching`):** When only `k` vertices in a
///   4,096-vertex component are active (e.g. hungry sinks in a power grid), descending by
///   subtree aggregate skips every inactive subtree in $O(k \log(V/k))$ time instead of
///   scanning the whole component.
/// - **Zero overhead for `M = ()`:** When instantiated as `EulerTourForest<()>`, LLVM
///   elides the zero-sized monoid fields completely.
///
/// # When to Use Alternatives
/// - Need graphs **with cycles**? Use [`DynamicGraph`].
/// - Need **path queries** (e.g. cable resistance, bottleneck capacity, LCA, or nearest
///   marked vertex)? Use [`crate::ufo_tree::UfoForest`].
///
/// # Example
/// ```
/// use mouklib::dynamic_graph::{EulerTourForest, SumU64};
///
/// let mut forest = EulerTourForest::with_weights(vec![
///     SumU64(10),
///     SumU64(20),
///     SumU64(30),
///     SumU64(40),
/// ]);
/// assert!(forest.link(0, 1));
/// assert!(forest.link(1, 2));
/// assert!(forest.connected(0, 2));
/// assert!(!forest.connected(0, 3));
/// assert_eq!(forest.component_aggregate(0), &SumU64(60));
///
/// // Update one vertex in O(log V) without touching topology
/// forest.update_weight(1, SumU64(100));
/// assert_eq!(forest.component_aggregate(2), &SumU64(140));
///
/// // Cut splits the component and immediately maintains exact aggregates
/// assert!(forest.cut(0, 1));
/// assert_eq!(forest.component_aggregate(0), &SumU64(10));
/// assert_eq!(forest.component_aggregate(2), &SumU64(130));
/// ```
#[derive(Clone, Debug)]
pub struct EulerTourForest<M: Monoid = ()> {
    nodes: Vec<EtNode<M>>,
    free_darts: Vec<u32>,
    edge_darts: F14ValueMap<u64, (u32, u32)>,
    vertex_nodes: Vec<u32>,
    num_components: usize,
    prio_gen: u64,
}

impl<M: Monoid> EulerTourForest<M> {
    /// Create a forest of `num_vertices` isolated vertices with `M::default()` weights.
    pub fn new(num_vertices: usize) -> Self {
        Self::with_weights(vec![M::default(); num_vertices])
    }

    /// Create a forest of isolated vertices initialized with `weights`.
    pub fn with_weights(weights: Vec<M>) -> Self {
        let n = weights.len();
        let mut nodes = Vec::with_capacity(n.saturating_mul(3).max(16));
        let mut vertex_nodes = Vec::with_capacity(n);
        for (i, val) in weights.into_iter().enumerate() {
            let v = i as u32;
            let agg = val.clone();
            nodes.push(EtNode {
                left: NONE,
                right: NONE,
                parent: NONE,
                prio: mix_prio(i as u64 + 1),
                vert_count: 1,
                vertex: v,
                bits: 0,
                sub_bits: 0,
                val,
                agg,
            });
            vertex_nodes.push(v);
        }
        Self {
            nodes,
            free_darts: Vec::new(),
            edge_darts: F14ValueMap::new(),
            vertex_nodes,
            num_components: n,
            prio_gen: n as u64 + 1,
        }
    }

    /// Add a new isolated vertex with weight `val` and return its vertex ID.
    pub fn add_vertex(&mut self, val: M) -> u32 {
        let v = self.vertex_nodes.len() as u32;
        let idx = self.alloc_node(v, val, true);
        self.vertex_nodes.push(idx);
        self.num_components += 1;
        v
    }

    /// Number of vertices in the forest.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.vertex_nodes.len()
    }

    /// Number of tree edges currently in the forest.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_darts.len()
    }

    /// Number of connected components (trees) in the forest.
    #[inline]
    pub fn num_components(&self) -> usize {
        self.num_components
    }

    #[inline]
    fn alloc_node(&mut self, vertex: u32, val: M, is_vertex: bool) -> u32 {
        self.prio_gen = self.prio_gen.wrapping_add(1);
        let prio = mix_prio(self.prio_gen);
        let agg = if is_vertex { val.clone() } else { M::default() };
        let node = EtNode {
            left: NONE,
            right: NONE,
            parent: NONE,
            prio,
            vert_count: u32::from(is_vertex),
            vertex,
            bits: 0,
            sub_bits: 0,
            val,
            agg,
        };
        if !is_vertex && let Some(slot) = self.free_darts.pop() {
            self.nodes[slot as usize] = node;
            return slot;
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(node);
        idx
    }

    #[inline]
    fn pull(&mut self, idx: u32) {
        let n = &self.nodes[idx as usize];
        let l = n.left;
        let r = n.right;
        let is_vert = n.vertex != NONE;
        let mut vc = u32::from(is_vert);
        let mut sb = n.bits;

        match (l != NONE, r != NONE) {
            (false, false) => {
                let agg = if is_vert {
                    self.nodes[idx as usize].val.clone()
                } else {
                    M::default()
                };
                let cur = &mut self.nodes[idx as usize];
                cur.vert_count = vc;
                cur.sub_bits = sb;
                cur.agg = agg;
            }
            (true, false) => {
                let ln = &self.nodes[l as usize];
                vc += ln.vert_count;
                sb |= ln.sub_bits;
                let mut agg = ln.agg.clone();
                if is_vert {
                    agg.combine_assign(&self.nodes[idx as usize].val);
                }
                let cur = &mut self.nodes[idx as usize];
                cur.vert_count = vc;
                cur.sub_bits = sb;
                cur.agg = agg;
            }
            (false, true) => {
                let rn = &self.nodes[r as usize];
                vc += rn.vert_count;
                sb |= rn.sub_bits;
                let mut agg = if is_vert {
                    let mut a = self.nodes[idx as usize].val.clone();
                    a.combine_assign(&rn.agg);
                    a
                } else {
                    rn.agg.clone()
                };
                let cur = &mut self.nodes[idx as usize];
                cur.vert_count = vc;
                cur.sub_bits = sb;
                std::mem::swap(&mut cur.agg, &mut agg);
            }
            (true, true) => {
                let ln = &self.nodes[l as usize];
                let rn = &self.nodes[r as usize];
                vc += ln.vert_count + rn.vert_count;
                sb |= ln.sub_bits | rn.sub_bits;
                let mut agg = ln.agg.clone();
                if is_vert {
                    agg.combine_assign(&self.nodes[idx as usize].val);
                }
                agg.combine_assign(&self.nodes[r as usize].agg);
                let cur = &mut self.nodes[idx as usize];
                cur.vert_count = vc;
                cur.sub_bits = sb;
                cur.agg = agg;
            }
        }
    }

    #[inline]
    fn find_root_node(&self, mut x: u32) -> u32 {
        loop {
            let p = self.nodes[x as usize].parent;
            if p == NONE {
                return x;
            }
            x = p;
        }
    }

    /// Bottom-up treap split strictly before `x`: returns `(before_x, x_and_after)`.
    /// Preserves both inorder sequence and heap priorities in $O(\text{depth}(x))$.
    fn split_before(&mut self, x: u32) -> (u32, u32) {
        let mut cur = x;
        let mut p = self.nodes[cur as usize].parent;
        let mut left_tree = self.nodes[cur as usize].left;
        if left_tree != NONE {
            self.nodes[left_tree as usize].parent = NONE;
        }
        self.nodes[cur as usize].left = NONE;
        self.nodes[cur as usize].parent = NONE;
        self.pull(cur);
        let mut right_tree = cur;

        while p != NONE {
            let gp = self.nodes[p as usize].parent;
            let was_right = self.nodes[p as usize].right == cur;
            self.nodes[p as usize].parent = NONE;
            if was_right {
                self.nodes[p as usize].right = left_tree;
                if left_tree != NONE {
                    self.nodes[left_tree as usize].parent = p;
                }
                self.pull(p);
                left_tree = p;
            } else {
                self.nodes[p as usize].left = right_tree;
                if right_tree != NONE {
                    self.nodes[right_tree as usize].parent = p;
                }
                self.pull(p);
                right_tree = p;
            }
            cur = p;
            p = gp;
        }
        (left_tree, right_tree)
    }

    /// Bottom-up treap split strictly after `x`: returns `(before_and_x, after_x)`.
    fn split_after(&mut self, x: u32) -> (u32, u32) {
        let mut cur = x;
        let mut p = self.nodes[cur as usize].parent;
        let mut right_tree = self.nodes[cur as usize].right;
        if right_tree != NONE {
            self.nodes[right_tree as usize].parent = NONE;
        }
        self.nodes[cur as usize].right = NONE;
        self.nodes[cur as usize].parent = NONE;
        self.pull(cur);
        let mut left_tree = cur;

        while p != NONE {
            let gp = self.nodes[p as usize].parent;
            let was_right = self.nodes[p as usize].right == cur;
            self.nodes[p as usize].parent = NONE;
            if was_right {
                self.nodes[p as usize].right = left_tree;
                if left_tree != NONE {
                    self.nodes[left_tree as usize].parent = p;
                }
                self.pull(p);
                left_tree = p;
            } else {
                self.nodes[p as usize].left = right_tree;
                if right_tree != NONE {
                    self.nodes[right_tree as usize].parent = p;
                }
                self.pull(p);
                right_tree = p;
            }
            cur = p;
            p = gp;
        }
        (left_tree, right_tree)
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == NONE {
            return b;
        }
        if b == NONE {
            return a;
        }
        if self.nodes[a as usize].prio >= self.nodes[b as usize].prio {
            let ar = self.nodes[a as usize].right;
            let nr = self.merge(ar, b);
            self.nodes[a as usize].right = nr;
            self.nodes[nr as usize].parent = a;
            self.nodes[a as usize].parent = NONE;
            self.pull(a);
            a
        } else {
            let bl = self.nodes[b as usize].left;
            let nl = self.merge(a, bl);
            self.nodes[b as usize].left = nl;
            self.nodes[nl as usize].parent = b;
            self.nodes[b as usize].parent = NONE;
            self.pull(b);
            b
        }
    }

    /// Rotate the cyclic Euler tour containing `x` so `x` is the first element.
    #[inline]
    fn reroot_node(&mut self, x: u32) -> u32 {
        let (left, right) = self.split_before(x);
        self.merge(right, left)
    }

    /// Detach a single node `x` from its treap, returning `(strictly_before, strictly_after)`.
    #[inline]
    fn detach_node(&mut self, x: u32) -> (u32, u32) {
        let (left, _) = self.split_before(x);
        let (_, right) = self.split_after(x);
        (left, right)
    }

    /// Returns `true` if `u` and `v` are in the same tree in $O(\log V)$.
    #[inline]
    pub fn connected(&self, u: u32, v: u32) -> bool {
        if u == v {
            return true;
        }
        let nu = self.vertex_nodes[u as usize];
        let nv = self.vertex_nodes[v as usize];
        self.find_root_node(nu) == self.find_root_node(nv)
    }

    /// Returns a representative root identifier for `v`'s current component in $O(\log V)$.
    ///
    /// Two vertices have equal `component_id` if and only if they are connected.
    /// The ID remains valid until a `link` or `cut` mutates the component.
    #[inline]
    pub fn component_id(&self, v: u32) -> u32 {
        self.find_root_node(self.vertex_nodes[v as usize])
    }

    /// Number of vertices in `v`'s connected component in $O(\log V)$.
    #[inline]
    pub fn component_size(&self, v: u32) -> u32 {
        let r = self.find_root_node(self.vertex_nodes[v as usize]);
        self.nodes[r as usize].vert_count
    }

    /// Read the weight stored at vertex `v` in $O(1)$.
    #[inline]
    pub fn vertex_weight(&self, v: u32) -> &M {
        &self.nodes[self.vertex_nodes[v as usize] as usize].val
    }

    /// Replace vertex `v`'s weight and propagate the component monoid in $O(\log V)$
    /// without altering connectivity.
    #[inline]
    pub fn update_weight(&mut self, v: u32, val: M) {
        let mut cur = self.vertex_nodes[v as usize];
        self.nodes[cur as usize].val = val;
        while cur != NONE {
            self.pull(cur);
            cur = self.nodes[cur as usize].parent;
        }
    }

    /// Mutate vertex `v`'s weight in place and propagate the component monoid in $O(\log V)$.
    #[inline]
    pub fn mutate_weight<R>(&mut self, v: u32, f: impl FnOnce(&mut M) -> R) -> R {
        let mut cur = self.vertex_nodes[v as usize];
        let res = f(&mut self.nodes[cur as usize].val);
        while cur != NONE {
            self.pull(cur);
            cur = self.nodes[cur as usize].parent;
        }
        res
    }

    /// Whole-component monoid aggregate for the tree containing `v` in $O(\log V)$.
    #[inline]
    pub fn component_aggregate(&self, v: u32) -> &M {
        let r = self.find_root_node(self.vertex_nodes[v as usize]);
        &self.nodes[r as usize].agg
    }

    /// Link two **disconnected** trees via edge `(u, v)` in $O(\log V)$.
    ///
    /// Returns `false` if `u == v` or `u` and `v` are already connected (a forest cannot
    /// contain cycles; use [`DynamicGraph`] for cyclic graphs).
    pub fn link(&mut self, u: u32, v: u32) -> bool {
        if u == v || self.connected(u, v) {
            return false;
        }
        let nu = self.vertex_nodes[u as usize];
        let nv = self.vertex_nodes[v as usize];
        let dart_uv = self.alloc_node(NONE, M::default(), false);
        let dart_vu = self.alloc_node(NONE, M::default(), false);
        let tour_u = self.reroot_node(nu);
        let tour_v = self.reroot_node(nv);
        let left = self.merge(tour_u, dart_uv);
        let right = self.merge(tour_v, dart_vu);
        let _ = self.merge(left, right);
        self.edge_darts.insert(edge_key(u, v), (dart_uv, dart_vu));
        self.num_components -= 1;
        true
    }

    /// Cut existing tree edge `(u, v)` in $O(\log V)$, splitting its tree into two
    /// components with exact monoid aggregates.
    ///
    /// Returns `false` if `(u, v)` is not currently a tree edge.
    pub fn cut(&mut self, u: u32, v: u32) -> bool {
        let Some((d1, d2)) = self.edge_darts.remove(&edge_key(u, v)) else {
            return false;
        };
        let (left1, right1) = self.detach_node(d1);
        let r2 = self.find_root_node(d2);
        if r2 == right1 {
            // Tour order was [left1, d1, B, d2, C] -> components are [left1 ++ C] and [B].
            let (_b, c) = self.detach_node(d2);
            let _ = self.merge(left1, c);
        } else {
            // Tour order was [A, d2, B, d1, right1] -> components are [A ++ right1] and [B].
            let (a, _b) = self.detach_node(d2);
            let _ = self.merge(a, right1);
        }
        self.free_darts.push(d1);
        self.free_darts.push(d2);
        self.num_components += 1;
        true
    }

    /// Returns `true` if `(u, v)` is currently a tree edge in this forest.
    #[inline]
    pub fn has_edge(&self, u: u32, v: u32) -> bool {
        self.edge_darts.contains_key(&edge_key(u, v))
    }

    /// Update the 8-bit auxiliary bitmask on vertex `v` in $O(\log V)$.
    ///
    /// Subtree bitmasks are OR'd upward so [`Self::find_first_with_bits`] and
    /// [`Self::for_each_with_bits`] skip entire subtrees with zero matching bits.
    #[inline]
    pub fn set_vertex_bits(&mut self, v: u32, bits: u8) {
        let mut cur = self.vertex_nodes[v as usize];
        if self.nodes[cur as usize].bits == bits {
            return;
        }
        self.nodes[cur as usize].bits = bits;
        while cur != NONE {
            let n = &self.nodes[cur as usize];
            let mut sb = n.bits;
            if n.left != NONE {
                sb |= self.nodes[n.left as usize].sub_bits;
            }
            if n.right != NONE {
                sb |= self.nodes[n.right as usize].sub_bits;
            }
            if self.nodes[cur as usize].sub_bits == sb {
                break;
            }
            self.nodes[cur as usize].sub_bits = sb;
            cur = self.nodes[cur as usize].parent;
        }
    }

    /// Read vertex `v`'s auxiliary bitmask in $O(1)$.
    #[inline]
    pub fn vertex_bits(&self, v: u32) -> u8 {
        self.nodes[self.vertex_nodes[v as usize] as usize].bits
    }

    /// Find any vertex in `v`'s component satisfying `(vertex_bits & mask) != 0` in $O(\log V)$.
    #[inline]
    pub fn find_first_with_bits(&self, v: u32, mask: u8) -> Option<u32> {
        let mut cur = self.find_root_node(self.vertex_nodes[v as usize]);
        if (self.nodes[cur as usize].sub_bits & mask) == 0 {
            return None;
        }
        loop {
            let n = &self.nodes[cur as usize];
            if (n.bits & mask) != 0 && n.vertex != NONE {
                return Some(n.vertex);
            }
            if n.left != NONE && (self.nodes[n.left as usize].sub_bits & mask) != 0 {
                cur = n.left;
            } else if n.right != NONE && (self.nodes[n.right as usize].sub_bits & mask) != 0 {
                cur = n.right;
            } else {
                return None;
            }
        }
    }

    /// Visit all vertices in `v`'s component satisfying `(vertex_bits & mask) != 0`
    /// in $O(k \log(V/k))$ time.
    pub fn for_each_with_bits(&self, v: u32, mask: u8, mut visit: impl FnMut(u32)) {
        let root = self.find_root_node(self.vertex_nodes[v as usize]);
        if (self.nodes[root as usize].sub_bits & mask) == 0 {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 0usize;
        let mut overflow = Vec::new();
        stack[sp] = root;
        sp += 1;

        while sp > 0 || !overflow.is_empty() {
            let cur = if let Some(x) = overflow.pop() {
                x
            } else {
                sp -= 1;
                stack[sp]
            };
            let n = &self.nodes[cur as usize];
            if (n.bits & mask) != 0 && n.vertex != NONE {
                visit(n.vertex);
            }
            if n.right != NONE && (self.nodes[n.right as usize].sub_bits & mask) != 0 {
                if sp < stack.len() {
                    stack[sp] = n.right;
                    sp += 1;
                } else {
                    overflow.push(n.right);
                }
            }
            if n.left != NONE && (self.nodes[n.left as usize].sub_bits & mask) != 0 {
                if sp < stack.len() {
                    stack[sp] = n.left;
                    sp += 1;
                } else {
                    overflow.push(n.left);
                }
            }
        }
    }

    /// Monoid-guided sparse descent over `v`'s component in $O(k \log(V/k))$ time.
    ///
    /// Descends only into subtrees where `pred(&subtree_agg)` returns `true`, invoking
    /// `visit(vertex, &vertex_weight)` for each vertex where `pred(&vertex_weight)` is `true`.
    ///
    /// # Requirement
    /// `pred` must be **monotone** with respect to [`Monoid::combine`]: if `pred(&a)` is
    /// `true`, then `pred(&a.combine(&b))` must also be `true` (for example:
    /// `|m| m.active_sinks > 0`, `|m| m.supply > 0`, or `|m| m.max_priority >= k`).
    pub fn for_each_matching(
        &self,
        v: u32,
        pred: impl Fn(&M) -> bool,
        mut visit: impl FnMut(u32, &M),
    ) {
        let root = self.find_root_node(self.vertex_nodes[v as usize]);
        if !pred(&self.nodes[root as usize].agg) {
            return;
        }
        let mut stack = [0u32; 128];
        let mut sp = 0usize;
        let mut overflow = Vec::new();
        stack[sp] = root;
        sp += 1;

        while sp > 0 || !overflow.is_empty() {
            let cur = if let Some(x) = overflow.pop() {
                x
            } else {
                sp -= 1;
                stack[sp]
            };
            let n = &self.nodes[cur as usize];
            if n.vertex != NONE && pred(&n.val) {
                visit(n.vertex, &n.val);
            }
            if n.right != NONE && pred(&self.nodes[n.right as usize].agg) {
                if sp < stack.len() {
                    stack[sp] = n.right;
                    sp += 1;
                } else {
                    overflow.push(n.right);
                }
            }
            if n.left != NONE && pred(&self.nodes[n.left as usize].agg) {
                if sp < stack.len() {
                    stack[sp] = n.left;
                    sp += 1;
                } else {
                    overflow.push(n.left);
                }
            }
        }
    }

    /// Visit every vertex in `v`'s connected component in $O(|C|)$ time.
    pub fn for_each_component_vertex(&self, v: u32, mut visit: impl FnMut(u32)) {
        let root = self.find_root_node(self.vertex_nodes[v as usize]);
        let mut stack = Vec::with_capacity(64);
        stack.push(root);
        while let Some(cur) = stack.pop() {
            let n = &self.nodes[cur as usize];
            if n.vertex != NONE {
                visit(n.vertex);
            }
            if n.right != NONE {
                stack.push(n.right);
            }
            if n.left != NONE {
                stack.push(n.left);
            }
        }
    }
}

// ============================================================================
// Internal Sparse ETT for HDT Levels 1..L (PVLDB '24/'25 Space Optimization)
// ============================================================================

#[derive(Clone, Debug)]
struct SparseEtNode {
    left: u32,
    right: u32,
    parent: u32,
    prio: u32,
    vert_count: u32,
    vertex: u32,
    bits: u8,
    sub_bits: u8,
}

/// On-demand sparse Euler Tour Forest for HDT levels `>= 1`.
/// Allocates nodes ONLY for vertices actually promoted to this level (no `M` duplication).
#[derive(Clone, Debug, Default)]
struct SparseEtt {
    nodes: Vec<SparseEtNode>,
    free_darts: Vec<u32>,
    vertex_to_node: F14ValueMap<u32, u32>,
    edge_darts: F14ValueMap<u64, (u32, u32)>,
    prio_gen: u64,
}

impl SparseEtt {
    #[inline]
    fn ensure_vertex(&mut self, v: u32) -> u32 {
        if let Some(&idx) = self.vertex_to_node.get(&v) {
            return idx;
        }
        self.prio_gen = self.prio_gen.wrapping_add(1);
        let idx = self.nodes.len() as u32;
        self.nodes.push(SparseEtNode {
            left: NONE,
            right: NONE,
            parent: NONE,
            prio: mix_prio(self.prio_gen ^ 0x517c_c1b7_2722_0a95),
            vert_count: 1,
            vertex: v,
            bits: 0,
            sub_bits: 0,
        });
        self.vertex_to_node.insert(v, idx);
        idx
    }

    #[inline]
    fn alloc_dart(&mut self) -> u32 {
        self.prio_gen = self.prio_gen.wrapping_add(1);
        let node = SparseEtNode {
            left: NONE,
            right: NONE,
            parent: NONE,
            prio: mix_prio(self.prio_gen ^ 0xa076_1d64_78bd_642f),
            vert_count: 0,
            vertex: NONE,
            bits: 0,
            sub_bits: 0,
        };
        if let Some(slot) = self.free_darts.pop() {
            self.nodes[slot as usize] = node;
            return slot;
        }
        let idx = self.nodes.len() as u32;
        self.nodes.push(node);
        idx
    }

    #[inline]
    fn pull(&mut self, idx: u32) {
        let n = &self.nodes[idx as usize];
        let mut vc = u32::from(n.vertex != NONE);
        let mut sb = n.bits;
        if n.left != NONE {
            let ln = &self.nodes[n.left as usize];
            vc += ln.vert_count;
            sb |= ln.sub_bits;
        }
        if n.right != NONE {
            let rn = &self.nodes[n.right as usize];
            vc += rn.vert_count;
            sb |= rn.sub_bits;
        }
        let cur = &mut self.nodes[idx as usize];
        cur.vert_count = vc;
        cur.sub_bits = sb;
    }

    #[inline]
    fn find_root_node(&self, mut x: u32) -> u32 {
        loop {
            let p = self.nodes[x as usize].parent;
            if p == NONE {
                return x;
            }
            x = p;
        }
    }

    fn split_before(&mut self, x: u32) -> (u32, u32) {
        let mut cur = x;
        let mut p = self.nodes[cur as usize].parent;
        let mut left_tree = self.nodes[cur as usize].left;
        if left_tree != NONE {
            self.nodes[left_tree as usize].parent = NONE;
        }
        self.nodes[cur as usize].left = NONE;
        self.nodes[cur as usize].parent = NONE;
        self.pull(cur);
        let mut right_tree = cur;

        while p != NONE {
            let gp = self.nodes[p as usize].parent;
            let was_right = self.nodes[p as usize].right == cur;
            self.nodes[p as usize].parent = NONE;
            if was_right {
                self.nodes[p as usize].right = left_tree;
                if left_tree != NONE {
                    self.nodes[left_tree as usize].parent = p;
                }
                self.pull(p);
                left_tree = p;
            } else {
                self.nodes[p as usize].left = right_tree;
                if right_tree != NONE {
                    self.nodes[right_tree as usize].parent = p;
                }
                self.pull(p);
                right_tree = p;
            }
            cur = p;
            p = gp;
        }
        (left_tree, right_tree)
    }

    fn split_after(&mut self, x: u32) -> (u32, u32) {
        let mut cur = x;
        let mut p = self.nodes[cur as usize].parent;
        let mut right_tree = self.nodes[cur as usize].right;
        if right_tree != NONE {
            self.nodes[right_tree as usize].parent = NONE;
        }
        self.nodes[cur as usize].right = NONE;
        self.nodes[cur as usize].parent = NONE;
        self.pull(cur);
        let mut left_tree = cur;

        while p != NONE {
            let gp = self.nodes[p as usize].parent;
            let was_right = self.nodes[p as usize].right == cur;
            self.nodes[p as usize].parent = NONE;
            if was_right {
                self.nodes[p as usize].right = left_tree;
                if left_tree != NONE {
                    self.nodes[left_tree as usize].parent = p;
                }
                self.pull(p);
                left_tree = p;
            } else {
                self.nodes[p as usize].left = right_tree;
                if right_tree != NONE {
                    self.nodes[right_tree as usize].parent = p;
                }
                self.pull(p);
                right_tree = p;
            }
            cur = p;
            p = gp;
        }
        (left_tree, right_tree)
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        if a == NONE {
            return b;
        }
        if b == NONE {
            return a;
        }
        if self.nodes[a as usize].prio >= self.nodes[b as usize].prio {
            let ar = self.nodes[a as usize].right;
            let nr = self.merge(ar, b);
            self.nodes[a as usize].right = nr;
            self.nodes[nr as usize].parent = a;
            self.nodes[a as usize].parent = NONE;
            self.pull(a);
            a
        } else {
            let bl = self.nodes[b as usize].left;
            let nl = self.merge(a, bl);
            self.nodes[b as usize].left = nl;
            self.nodes[nl as usize].parent = b;
            self.nodes[b as usize].parent = NONE;
            self.pull(b);
            b
        }
    }

    #[inline]
    fn reroot_node(&mut self, x: u32) -> u32 {
        let (l, r) = self.split_before(x);
        self.merge(r, l)
    }

    #[inline]
    fn detach_node(&mut self, x: u32) -> (u32, u32) {
        let (l, _) = self.split_before(x);
        let (_, r) = self.split_after(x);
        (l, r)
    }

    #[inline]
    fn connected(&self, u: u32, v: u32) -> bool {
        if u == v {
            return true;
        }
        let (Some(&nu), Some(&nv)) = (self.vertex_to_node.get(&u), self.vertex_to_node.get(&v))
        else {
            return false;
        };
        self.find_root_node(nu) == self.find_root_node(nv)
    }

    #[inline]
    fn component_size(&self, v: u32) -> u32 {
        let Some(&nv) = self.vertex_to_node.get(&v) else {
            return 1;
        };
        self.nodes[self.find_root_node(nv) as usize].vert_count
    }

    fn link(&mut self, u: u32, v: u32) {
        let nu = self.ensure_vertex(u);
        let nv = self.ensure_vertex(v);
        debug_assert_ne!(self.find_root_node(nu), self.find_root_node(nv));
        let d1 = self.alloc_dart();
        let d2 = self.alloc_dart();
        let tu = self.reroot_node(nu);
        let tv = self.reroot_node(nv);
        let left = self.merge(tu, d1);
        let right = self.merge(tv, d2);
        let _ = self.merge(left, right);
        self.edge_darts.insert(edge_key(u, v), (d1, d2));
    }

    fn cut(&mut self, u: u32, v: u32) {
        let Some((d1, d2)) = self.edge_darts.remove(&edge_key(u, v)) else {
            return;
        };
        let (left1, right1) = self.detach_node(d1);
        let r2 = self.find_root_node(d2);
        if r2 == right1 {
            let (_b, c) = self.detach_node(d2);
            let _ = self.merge(left1, c);
        } else {
            let (a, _b) = self.detach_node(d2);
            let _ = self.merge(a, right1);
        }
        self.free_darts.push(d1);
        self.free_darts.push(d2);
    }

    fn set_bit(&mut self, v: u32, bit: u8, on: bool) {
        let idx = if on {
            self.ensure_vertex(v)
        } else {
            let Some(&i) = self.vertex_to_node.get(&v) else {
                return;
            };
            i
        };
        let old = self.nodes[idx as usize].bits;
        let new_bits = if on { old | bit } else { old & !bit };
        if new_bits == old {
            return;
        }
        self.nodes[idx as usize].bits = new_bits;
        let mut cur = idx;
        while cur != NONE {
            let n = &self.nodes[cur as usize];
            let mut sb = n.bits;
            if n.left != NONE {
                sb |= self.nodes[n.left as usize].sub_bits;
            }
            if n.right != NONE {
                sb |= self.nodes[n.right as usize].sub_bits;
            }
            if self.nodes[cur as usize].sub_bits == sb {
                break;
            }
            self.nodes[cur as usize].sub_bits = sb;
            cur = self.nodes[cur as usize].parent;
        }
    }

    fn find_first_with_bits(&self, v: u32, mask: u8) -> Option<u32> {
        let &nv = self.vertex_to_node.get(&v)?;
        let mut cur = self.find_root_node(nv);
        if (self.nodes[cur as usize].sub_bits & mask) == 0 {
            return None;
        }
        loop {
            let n = &self.nodes[cur as usize];
            if (n.bits & mask) != 0 && n.vertex != NONE {
                return Some(n.vertex);
            }
            if n.left != NONE && (self.nodes[n.left as usize].sub_bits & mask) != 0 {
                cur = n.left;
            } else if n.right != NONE && (self.nodes[n.right as usize].sub_bits & mask) != 0 {
                cur = n.right;
            } else {
                return None;
            }
        }
    }
}

// ============================================================================
// 2. Space-Optimized Lazy-Level HDT DynamicGraph<M> (JACM '01 + PVLDB '24/'25)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct EdgeSlot {
    u: u32,
    v: u32,
    level: u8,
    is_tree: bool,
    idx_u: u32,
    idx_v: u32,
    alive: bool,
}

#[derive(Clone, Debug, Default)]
struct SparseLevel {
    ett: SparseEtt,
    tree_adj: F14ValueMap<u32, Vec<u32>>,
    nontree_adj: F14ValueMap<u32, Vec<u32>>,
}

/// Diagnostic counters for [`DynamicGraph`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DynamicGraphStats {
    /// Number of vertices in the graph.
    pub vertices: usize,
    /// Total undirected edges (tree + non-tree).
    pub edges: usize,
    /// Number of spanning-forest tree edges (`vertices - components`).
    pub tree_edges: usize,
    /// Number of redundant cycle (non-tree) edges.
    pub nontree_edges: usize,
    /// Number of connected components.
    pub components: usize,
    /// Number of HDT levels `>= 1` currently materialized (lazy on demand).
    pub materialized_upper_levels: usize,
    /// Non-tree edges probed during the most recent `delete_edge` replacement search.
    pub last_delete_probes: u64,
}

/// Fully-dynamic undirected connectivity with whole-component [`Monoid`] aggregation,
/// powered by **Space-Optimized Lazy-Level HDT** (Holm–de Lichtenberg–Thorup, JACM '01;
/// De Man et al., PVLDB '24/'25) over [`EulerTourForest`].
///
/// # Complexity
/// - `connected(u, v)`, `component_size(v)`, `component_aggregate(v)`: **$O(\log V)$**
/// - `update_weight(v, w)` / `mutate_weight(v, f)`: **$O(\log V)$** (never touches edges)
/// - `for_each_matching(v, pred, f)`: **$O(k \log(V/k))$** over the $k$ matching vertices
/// - `insert_edge(u, v)`: **$O(\log V)$**
/// - `delete_edge(u, v)` on a redundant cycle (non-tree) edge: **$O(1)$**
/// - `delete_edge(u, v)` on a spanning-tree edge: **$O(\log^2 V)$ amortized worst-case**
///
/// # Where It Shines
/// - **Power / fluid / signal grids & game worlds** (e.g. replacing a sole generator on
///   a 1M-machine factory): generator `supply` changes take $O(\log V)$ (~microseconds)
///   with zero DFS and zero waking of full machines; mesh cable removals hit the $O(1)$
///   non-tree fast path; long-line cuts/joins stay $O(\log V)$–$O(\log^2 V)$.
/// - **Lazy memory footprint:** Upper HDT levels `1..log2(V)` remain unallocated (0 bytes)
///   until replacement searches actually promote edges, saving 10×–20× RAM vs. naive HDT.
/// - **Intrusive $O(1)$ adjacency removal:** Handles high-degree hub vertices cleanly
///   without linear neighbor scans on deletion.
///
/// # When to Use Alternatives
/// - Forest with no cycles? Use [`EulerTourForest`] directly.
/// - Connectivity-only on dense meshes with minimal RAM and no adversarial long paths?
///   Consider [`DTree`].
/// - Path aggregates (resistance, bottleneck capacity), LCA, or nearest marked vertex on
///   a dynamic tree? Use [`crate::ufo_tree::UfoForest`].
///
/// # Example
/// ```
/// use mouklib::dynamic_graph::{DynamicGraph, Monoid};
///
/// #[derive(Clone, Default, Debug, PartialEq, Eq)]
/// struct GridAgg { supply: u64, active_sinks: u32 }
/// impl Monoid for GridAgg {
///     fn combine(&self, o: &Self) -> Self {
///         Self {
///             supply: self.supply + o.supply,
///             active_sinks: self.active_sinks + o.active_sinks,
///         }
///     }
/// }
///
/// // 4-node cycle (0-1-2-3-0): vertex 0 is generator, vertex 2 has 1 hungry sink
/// let mut g = DynamicGraph::with_weights(vec![
///     GridAgg { supply: 100, active_sinks: 0 },
///     GridAgg::default(),
///     GridAgg { supply: 0, active_sinks: 1 },
///     GridAgg::default(),
/// ]);
/// g.insert_edge(0, 1);
/// g.insert_edge(1, 2);
/// g.insert_edge(2, 3);
/// g.insert_edge(3, 0);
/// assert_eq!(g.component_aggregate(2), &GridAgg { supply: 100, active_sinks: 1 });
///
/// // Deleting one cycle edge keeps the ring connected!
/// assert!(g.delete_edge(0, 1));
/// assert!(g.connected(0, 2));
/// assert_eq!(g.component_aggregate(2).supply, 100);
///
/// // Deleting the remaining bridge splits the ring cleanly
/// assert!(g.delete_edge(3, 0));
/// assert!(!g.connected(0, 2));
/// assert_eq!(g.component_aggregate(2).supply, 0);
///
/// // Sparse monoid descent wakes ONLY vertex 2!
/// let mut active = Vec::new();
/// g.for_each_matching(2, |m| m.active_sinks > 0, |v, _| active.push(v));
/// assert_eq!(active, vec![2]);
/// ```
#[derive(Clone, Debug)]
pub struct DynamicGraph<M: Monoid = ()> {
    forest0: EulerTourForest<M>,
    tree_adj0: Vec<Vec<u32>>,
    nontree_adj0: Vec<Vec<u32>>,
    upper: Vec<Option<SparseLevel>>,
    edges: Vec<EdgeSlot>,
    free_edges: Vec<u32>,
    edge_map: F14ValueMap<u64, u32>,
    tree_edge_count: usize,
    last_delete_probes: u64,
}

impl<M: Monoid> DynamicGraph<M> {
    /// Create an empty undirected graph with `num_vertices` isolated vertices and
    /// `M::default()` weights.
    pub fn new(num_vertices: usize) -> Self {
        Self::with_weights(vec![M::default(); num_vertices])
    }

    /// Create an undirected graph with isolated vertices initialized to `weights`.
    pub fn with_weights(weights: Vec<M>) -> Self {
        let n = weights.len();
        Self {
            forest0: EulerTourForest::with_weights(weights),
            tree_adj0: vec![Vec::new(); n],
            nontree_adj0: vec![Vec::new(); n],
            upper: Vec::new(),
            edges: Vec::new(),
            free_edges: Vec::new(),
            edge_map: F14ValueMap::new(),
            tree_edge_count: 0,
            last_delete_probes: 0,
        }
    }

    /// Add a new isolated vertex with weight `val` and return its vertex ID.
    pub fn add_vertex(&mut self, val: M) -> u32 {
        let v = self.forest0.add_vertex(val);
        self.tree_adj0.push(Vec::new());
        self.nontree_adj0.push(Vec::new());
        v
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.forest0.num_vertices()
    }

    /// Total number of undirected edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_map.len()
    }

    /// Number of connected components in $O(1)$.
    #[inline]
    pub fn num_components(&self) -> usize {
        self.forest0.num_components()
    }

    /// Returns `true` if undirected edge `(u, v)` exists in $O(1)$.
    #[inline]
    pub fn contains_edge(&self, u: u32, v: u32) -> bool {
        u != v && self.edge_map.contains_key(&edge_key(u, v))
    }

    /// Returns `true` if `u` and `v` are in the same connected component in $O(\log V)$.
    #[inline]
    pub fn connected(&self, u: u32, v: u32) -> bool {
        self.forest0.connected(u, v)
    }

    /// Canonical component identifier for `v` in $O(\log V)$.
    #[inline]
    pub fn component_id(&self, v: u32) -> u32 {
        self.forest0.component_id(v)
    }

    /// Number of vertices in `v`'s connected component in $O(\log V)$.
    #[inline]
    pub fn component_size(&self, v: u32) -> u32 {
        self.forest0.component_size(v)
    }

    /// Read vertex `v`'s weight in $O(1)$.
    #[inline]
    pub fn vertex_weight(&self, v: u32) -> &M {
        self.forest0.vertex_weight(v)
    }

    /// Replace vertex `v`'s weight in $O(\log V)$ without modifying connectivity.
    #[inline]
    pub fn update_weight(&mut self, v: u32, val: M) {
        self.forest0.update_weight(v, val);
    }

    /// Mutate vertex `v`'s weight in place in $O(\log V)$ without modifying connectivity.
    #[inline]
    pub fn mutate_weight<R>(&mut self, v: u32, f: impl FnOnce(&mut M) -> R) -> R {
        self.forest0.mutate_weight(v, f)
    }

    /// Whole-component monoid aggregate for `v`'s component in $O(\log V)$.
    #[inline]
    pub fn component_aggregate(&self, v: u32) -> &M {
        self.forest0.component_aggregate(v)
    }

    /// Monoid-guided sparse descent over `v`'s component in $O(k \log(V/k))$ time.
    /// See [`EulerTourForest::for_each_matching`] for monotonicity requirements.
    #[inline]
    pub fn for_each_matching(&self, v: u32, pred: impl Fn(&M) -> bool, visit: impl FnMut(u32, &M)) {
        self.forest0.for_each_matching(v, pred, visit);
    }

    /// Visit every vertex in `v`'s connected component in $O(|C|)$ time.
    #[inline]
    pub fn for_each_component_vertex(&self, v: u32, visit: impl FnMut(u32)) {
        self.forest0.for_each_component_vertex(v, visit);
    }

    /// Inspect structural & search diagnostics.
    pub fn stats(&self) -> DynamicGraphStats {
        let edges = self.edge_map.len();
        DynamicGraphStats {
            vertices: self.forest0.num_vertices(),
            edges,
            tree_edges: self.tree_edge_count,
            nontree_edges: edges - self.tree_edge_count,
            components: self.forest0.num_components(),
            materialized_upper_levels: self.upper.iter().filter(|l| l.is_some()).count(),
            last_delete_probes: self.last_delete_probes,
        }
    }

    #[inline]
    fn ensure_upper(&mut self, level: usize) -> &mut SparseLevel {
        debug_assert!(level >= 1);
        let idx = level - 1;
        if self.upper.len() <= idx {
            self.upper.resize_with(idx + 1, || None);
        }
        self.upper[idx].get_or_insert_with(SparseLevel::default)
    }

    #[inline]
    fn set_level_bit(&mut self, level: usize, v: u32, bit: u8, on: bool) {
        if level == 0 {
            let old = self.forest0.vertex_bits(v);
            let next = if on { old | bit } else { old & !bit };
            self.forest0.set_vertex_bits(v, next);
        } else if on {
            self.ensure_upper(level).ett.set_bit(v, bit, true);
        } else if let Some(Some(lvl)) = self.upper.get_mut(level - 1) {
            lvl.ett.set_bit(v, bit, false);
        }
    }

    fn attach_adj(&mut self, eid: u32) {
        let e = self.edges[eid as usize];
        let lvl = e.level as usize;
        let bit = if e.is_tree { BIT_TREE } else { BIT_NONTREE };

        let (idx_u, idx_v, became_nonempty_u, became_nonempty_v) = if lvl == 0 {
            let adj = if e.is_tree {
                &mut self.tree_adj0
            } else {
                &mut self.nontree_adj0
            };
            let lu = &mut adj[e.u as usize];
            let was_empty_u = lu.is_empty();
            let iu = lu.len() as u32;
            lu.push(eid);

            let lv = &mut adj[e.v as usize];
            let was_empty_v = lv.is_empty();
            let iv = lv.len() as u32;
            lv.push(eid);
            (iu, iv, was_empty_u, was_empty_v)
        } else {
            let upper = self.ensure_upper(lvl);
            let map = if e.is_tree {
                &mut upper.tree_adj
            } else {
                &mut upper.nontree_adj
            };
            let lu = map.entry(e.u).or_default();
            let was_empty_u = lu.is_empty();
            let iu = lu.len() as u32;
            lu.push(eid);

            let lv = map.entry(e.v).or_default();
            let was_empty_v = lv.is_empty();
            let iv = lv.len() as u32;
            lv.push(eid);
            (iu, iv, was_empty_u, was_empty_v)
        };

        let slot = &mut self.edges[eid as usize];
        slot.idx_u = idx_u;
        slot.idx_v = idx_v;

        if became_nonempty_u {
            self.set_level_bit(lvl, e.u, bit, true);
        }
        if became_nonempty_v {
            self.set_level_bit(lvl, e.v, bit, true);
        }
    }

    fn detach_adj(&mut self, eid: u32) {
        let e = self.edges[eid as usize];
        let lvl = e.level as usize;
        let bit = if e.is_tree { BIT_TREE } else { BIT_NONTREE };

        let mut moved_u = None;
        let mut moved_v = None;
        let (empty_u, empty_v) = if lvl == 0 {
            let adj = if e.is_tree {
                &mut self.tree_adj0
            } else {
                &mut self.nontree_adj0
            };
            let lu = &mut adj[e.u as usize];
            lu.swap_remove(e.idx_u as usize);
            if (e.idx_u as usize) < lu.len() {
                moved_u = Some((lu[e.idx_u as usize], e.u, e.idx_u));
            }
            let eu = lu.is_empty();

            let lv = &mut adj[e.v as usize];
            lv.swap_remove(e.idx_v as usize);
            if (e.idx_v as usize) < lv.len() {
                moved_v = Some((lv[e.idx_v as usize], e.v, e.idx_v));
            }
            let ev = lv.is_empty();
            (eu, ev)
        } else {
            let upper = self.upper[lvl - 1].as_mut().expect("materialized level");
            let map = if e.is_tree {
                &mut upper.tree_adj
            } else {
                &mut upper.nontree_adj
            };
            let eu = if let Some(lu) = map.get_mut(&e.u) {
                lu.swap_remove(e.idx_u as usize);
                if (e.idx_u as usize) < lu.len() {
                    moved_u = Some((lu[e.idx_u as usize], e.u, e.idx_u));
                }
                lu.is_empty()
            } else {
                true
            };
            if eu {
                map.remove(&e.u);
            }

            let ev = if let Some(lv) = map.get_mut(&e.v) {
                lv.swap_remove(e.idx_v as usize);
                if (e.idx_v as usize) < lv.len() {
                    moved_v = Some((lv[e.idx_v as usize], e.v, e.idx_v));
                }
                lv.is_empty()
            } else {
                true
            };
            if ev {
                map.remove(&e.v);
            }
            (eu, ev)
        };

        if let Some((other_eid, endpoint, new_idx)) = moved_u {
            let oe = &mut self.edges[other_eid as usize];
            if oe.u == endpoint {
                oe.idx_u = new_idx;
            } else {
                oe.idx_v = new_idx;
            }
        }
        if let Some((other_eid, endpoint, new_idx)) = moved_v {
            let oe = &mut self.edges[other_eid as usize];
            if oe.u == endpoint {
                oe.idx_u = new_idx;
            } else {
                oe.idx_v = new_idx;
            }
        }

        if empty_u {
            self.set_level_bit(lvl, e.u, bit, false);
        }
        if empty_v {
            self.set_level_bit(lvl, e.v, bit, false);
        }
    }

    #[inline]
    fn alloc_edge(&mut self, slot: EdgeSlot) -> u32 {
        if let Some(id) = self.free_edges.pop() {
            self.edges[id as usize] = slot;
            id
        } else {
            let id = self.edges.len() as u32;
            self.edges.push(slot);
            id
        }
    }

    /// Insert undirected edge `(u, v)` in $O(\log V)$.
    ///
    /// Returns `true` if the edge was newly added, or `false` if `u == v` or the edge
    /// already existed.
    pub fn insert_edge(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let key = edge_key(u, v);
        if self.edge_map.contains_key(&key) {
            return false;
        }
        let is_tree = self.forest0.link(u, v);
        let eid = self.alloc_edge(EdgeSlot {
            u,
            v,
            level: 0,
            is_tree,
            idx_u: 0,
            idx_v: 0,
            alive: true,
        });
        self.edge_map.insert(key, eid);
        self.attach_adj(eid);
        if is_tree {
            self.tree_edge_count += 1;
        }
        true
    }

    #[inline]
    fn level_component_size(&self, level: usize, v: u32) -> u32 {
        if level == 0 {
            self.forest0.component_size(v)
        } else if let Some(Some(lvl)) = self.upper.get(level - 1) {
            lvl.ett.component_size(v)
        } else {
            1
        }
    }

    #[inline]
    fn level_connected(&self, level: usize, u: u32, v: u32) -> bool {
        if level == 0 {
            self.forest0.connected(u, v)
        } else if let Some(Some(lvl)) = self.upper.get(level - 1) {
            lvl.ett.connected(u, v)
        } else {
            u == v
        }
    }

    #[inline]
    fn level_find_with_bit(&self, level: usize, v: u32, bit: u8) -> Option<u32> {
        if level == 0 {
            self.forest0.find_first_with_bits(v, bit)
        } else if let Some(Some(lvl)) = self.upper.get(level - 1) {
            lvl.ett.find_first_with_bits(v, bit)
        } else {
            None
        }
    }

    #[inline]
    fn peek_adj(&self, level: usize, v: u32, is_tree: bool) -> Option<u32> {
        if level == 0 {
            let list = if is_tree {
                &self.tree_adj0[v as usize]
            } else {
                &self.nontree_adj0[v as usize]
            };
            list.last().copied()
        } else {
            let lvl = self.upper[level - 1].as_ref()?;
            let map = if is_tree {
                &lvl.tree_adj
            } else {
                &lvl.nontree_adj
            };
            map.get(&v).and_then(|list| list.last().copied())
        }
    }

    /// Delete undirected edge `(u, v)`.
    ///
    /// - **$O(1)$** when `(u, v)` is a redundant cycle (non-tree) edge.
    /// - **$O(\log^2 V)$ amortized** when `(u, v)` is a spanning-tree edge (automatically
    ///   searches for a replacement edge across the smaller half to preserve connectivity).
    ///
    /// Returns `true` if the edge existed and was removed.
    pub fn delete_edge(&mut self, u: u32, v: u32) -> bool {
        self.last_delete_probes = 0;
        if u == v {
            return false;
        }
        let key = edge_key(u, v);
        let Some(eid) = self.edge_map.remove(&key) else {
            return false;
        };
        let e = self.edges[eid as usize];
        self.detach_adj(eid);
        self.edges[eid as usize].alive = false;
        self.free_edges.push(eid);

        if !e.is_tree {
            // Fast path: non-tree cycle edge deletion takes O(1) and never touches trees!
            return true;
        }

        // Cut tree edge across levels 0..=e.level.
        let top_level = e.level as usize;
        self.forest0.cut(e.u, e.v);
        for l in 1..=top_level {
            if let Some(Some(lvl)) = self.upper.get_mut(l - 1) {
                lvl.ett.cut(e.u, e.v);
            }
        }
        self.tree_edge_count -= 1;

        // HDT replacement search from top_level down to 0.
        let mut probes = 0u64;
        for i in (0..=top_level).rev() {
            let su = self.level_component_size(i, e.u);
            let sv = self.level_component_size(i, e.v);
            let small = if su <= sv { e.u } else { e.v };

            // O(log V) fast-skip: if the smaller component has ZERO level-i non-tree edges,
            // no replacement edge can exist at level i and no non-tree edges will promote to
            // level i + 1, so promoting level-i tree edges would be completely wasted work!
            if self.level_find_with_bit(i, small, BIT_NONTREE).is_none() {
                continue;
            }

            // Phase A: promote all level-i tree edges inside the smaller component to level i + 1.
            while let Some(x) = self.level_find_with_bit(i, small, BIT_TREE) {
                while let Some(teid) = self.peek_adj(i, x, true) {
                    let te = self.edges[teid as usize];
                    self.detach_adj(teid);
                    self.edges[teid as usize].level = (i + 1) as u8;
                    self.attach_adj(teid);
                    self.ensure_upper(i + 1).ett.link(te.u, te.v);
                }
            }

            // Phase B: scan level-i non-tree edges incident to the smaller component.
            while let Some(x) = self.level_find_with_bit(i, small, BIT_NONTREE) {
                while let Some(neid) = self.peek_adj(i, x, false) {
                    probes += 1;
                    let ne = self.edges[neid as usize];
                    self.detach_adj(neid);
                    if self.level_connected(i, ne.u, ne.v) {
                        // Still internal to small component -> promote to level i + 1.
                        self.edges[neid as usize].level = (i + 1) as u8;
                        self.attach_adj(neid);
                    } else {
                        // Found replacement edge reconnecting the two halves!
                        self.edges[neid as usize].is_tree = true;
                        self.attach_adj(neid);
                        self.forest0.link(ne.u, ne.v);
                        for l in 1..=i {
                            self.ensure_upper(l).ett.link(ne.u, ne.v);
                        }
                        self.tree_edge_count += 1;
                        self.last_delete_probes = probes;
                        return true;
                    }
                }
            }
        }

        self.last_delete_probes = probes;
        true
    }
}

// ============================================================================
// 3. D-Tree (Chen, Böhlen & Helmer, PVLDB '22 / SIGMOD '25)
// ============================================================================

#[derive(Clone, Copy, Debug)]
struct DTreeEdge {
    u: u32,
    v: u32,
    is_tree: bool,
    idx_u: u32,
    idx_v: u32,
}

/// Space-efficient **D-Tree** for fully-dynamic undirected connectivity
/// (Chen, Böhlen & Helmer, *PVLDB '22* & *SIGMOD '25*).
///
/// Maintains a single flat-array spanning forest with intrusive child lists and uses
/// **$S_d$-minimizing re-rooting and shortcut heuristics** to keep tree heights very
/// shallow on real-world and grid/mesh graphs without maintaining multi-level HDT indices.
///
/// # Where It Shines
/// - **Lowest memory footprint** among dynamic connectivity structures (~24 B/vertex +
///   edge slots, single forest level).
/// - **Blazingly fast `connected(u, v)` and `mesh` edits:** On 2D/3D meshes, road
///   networks, and social graphs, the shortcut rule keeps spanning trees ultra-shallow
///   (typically depth 3–10), making connectivity queries a handful of L1/L2 hops and
///   non-tree edge deletes strictly $O(1)$.
///
/// # When to Use Alternatives
/// - Need **component monoid aggregates** (`supply`, `active_sinks`) or sparse filtered
///   descents? Use [`DynamicGraph`].
/// - Expect **adversarial long lines / chains** (e.g. cutting a 65,536-column 1D cable
///   with no redundant loops)? D-Tree's flat parent-array traversal is $O(\text{depth})$,
///   so use [`DynamicGraph`] for guaranteed $O(\log^2 V)$ worst-case behavior.
///
/// # Example
/// ```
/// use mouklib::dynamic_graph::DTree;
///
/// let mut dt = DTree::new(5);
/// dt.insert_edge(0, 1);
/// dt.insert_edge(1, 2);
/// dt.insert_edge(2, 3);
/// dt.insert_edge(3, 0);
/// assert!(dt.connected(0, 2));
/// assert!(!dt.connected(0, 4));
/// assert_eq!(dt.num_components(), 2);
///
/// // Removing a cycle edge keeps 0..=3 connected
/// assert!(dt.delete_edge(0, 1));
/// assert!(dt.connected(0, 2));
/// assert_eq!(dt.num_components(), 2);
///
/// // Removing the remaining bridge splits {0,1,2,3}
/// assert!(dt.delete_edge(3, 0));
/// assert!(!dt.connected(0, 2));
/// assert_eq!(dt.num_components(), 3);
/// ```
#[derive(Clone, Debug)]
pub struct DTree {
    parent: Vec<u32>,
    size: Vec<u32>,
    first_child: Vec<u32>,
    next_sibling: Vec<u32>,
    prev_sibling: Vec<u32>,
    nontree_adj: Vec<Vec<u32>>,
    edges: Vec<DTreeEdge>,
    free_edges: Vec<u32>,
    edge_map: F14ValueMap<u64, u32>,
    visit_stamp: Vec<u32>,
    stamp_gen: u32,
    scratch: Vec<u32>,
    num_components: usize,
}

impl DTree {
    /// Create a D-Tree with `num_vertices` isolated vertices.
    pub fn new(num_vertices: usize) -> Self {
        Self {
            parent: vec![NONE; num_vertices],
            size: vec![1; num_vertices],
            first_child: vec![NONE; num_vertices],
            next_sibling: vec![NONE; num_vertices],
            prev_sibling: vec![NONE; num_vertices],
            nontree_adj: vec![Vec::new(); num_vertices],
            edges: Vec::new(),
            free_edges: Vec::new(),
            edge_map: F14ValueMap::new(),
            visit_stamp: vec![0; num_vertices],
            stamp_gen: 0,
            scratch: Vec::new(),
            num_components: num_vertices,
        }
    }

    /// Add a new isolated vertex and return its ID.
    pub fn add_vertex(&mut self) -> u32 {
        let v = self.parent.len() as u32;
        self.parent.push(NONE);
        self.size.push(1);
        self.first_child.push(NONE);
        self.next_sibling.push(NONE);
        self.prev_sibling.push(NONE);
        self.nontree_adj.push(Vec::new());
        self.visit_stamp.push(0);
        self.num_components += 1;
        v
    }

    /// Number of vertices.
    #[inline]
    pub fn num_vertices(&self) -> usize {
        self.parent.len()
    }

    /// Number of edges.
    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edge_map.len()
    }

    /// Number of connected components in $O(1)$.
    #[inline]
    pub fn num_components(&self) -> usize {
        self.num_components
    }

    #[inline]
    fn root_and_depth(&self, mut v: u32) -> (u32, u32) {
        let mut d = 0u32;
        while self.parent[v as usize] != NONE {
            v = self.parent[v as usize];
            d += 1;
        }
        (v, d)
    }

    /// Returns `true` if `u` and `v` are connected.
    #[inline]
    pub fn connected(&self, u: u32, v: u32) -> bool {
        if u == v {
            return true;
        }
        self.root_and_depth(u).0 == self.root_and_depth(v).0
    }

    /// Number of vertices in `v`'s connected component.
    #[inline]
    pub fn component_size(&self, v: u32) -> u32 {
        self.size[self.root_and_depth(v).0 as usize]
    }

    /// Returns `true` if undirected edge `(u, v)` exists.
    #[inline]
    pub fn contains_edge(&self, u: u32, v: u32) -> bool {
        u != v && self.edge_map.contains_key(&edge_key(u, v))
    }

    #[inline]
    fn attach_child(&mut self, p: u32, c: u32) {
        self.parent[c as usize] = p;
        let old_first = self.first_child[p as usize];
        self.next_sibling[c as usize] = old_first;
        self.prev_sibling[c as usize] = NONE;
        if old_first != NONE {
            self.prev_sibling[old_first as usize] = c;
        }
        self.first_child[p as usize] = c;
    }

    #[inline]
    fn detach_child(&mut self, p: u32, c: u32) {
        let prev = self.prev_sibling[c as usize];
        let next = self.next_sibling[c as usize];
        if prev != NONE {
            self.next_sibling[prev as usize] = next;
        } else {
            self.first_child[p as usize] = next;
        }
        if next != NONE {
            self.prev_sibling[next as usize] = prev;
        }
        self.parent[c as usize] = NONE;
        self.prev_sibling[c as usize] = NONE;
        self.next_sibling[c as usize] = NONE;
    }

    #[inline]
    fn add_size_up(&mut self, mut v: u32, delta: i64) {
        while v != NONE {
            self.size[v as usize] = (self.size[v as usize] as i64 + delta) as u32;
            v = self.parent[v as usize];
        }
    }

    /// Re-root the tree containing `v` so `v` becomes its root, preserving exact `size`.
    fn reroot(&mut self, v: u32) {
        if self.parent[v as usize] == NONE {
            return;
        }
        self.scratch.clear();
        let mut cur = v;
        while cur != NONE {
            self.scratch.push(cur);
            cur = self.parent[cur as usize];
        }
        // scratch = [v, p1, ..., root]. Flip edges top-down from root -> v.
        for i in (1..self.scratch.len()).rev() {
            let p = self.scratch[i];
            let c = self.scratch[i - 1];
            let total = self.size[p as usize];
            let sc = self.size[c as usize];
            self.detach_child(p, c);
            self.size[p as usize] = total - sc;
            self.size[c as usize] = total;
            self.attach_child(c, p);
        }
    }

    fn attach_nontree(&mut self, eid: u32) {
        let e = self.edges[eid as usize];
        let lu = &mut self.nontree_adj[e.u as usize];
        let iu = lu.len() as u32;
        lu.push(eid);
        let lv = &mut self.nontree_adj[e.v as usize];
        let iv = lv.len() as u32;
        lv.push(eid);
        let slot = &mut self.edges[eid as usize];
        slot.idx_u = iu;
        slot.idx_v = iv;
    }

    fn detach_nontree(&mut self, eid: u32) {
        let e = self.edges[eid as usize];
        let mut moved_u = None;
        let mut moved_v = None;

        let lu = &mut self.nontree_adj[e.u as usize];
        lu.swap_remove(e.idx_u as usize);
        if (e.idx_u as usize) < lu.len() {
            moved_u = Some((lu[e.idx_u as usize], e.u, e.idx_u));
        }

        let lv = &mut self.nontree_adj[e.v as usize];
        lv.swap_remove(e.idx_v as usize);
        if (e.idx_v as usize) < lv.len() {
            moved_v = Some((lv[e.idx_v as usize], e.v, e.idx_v));
        }

        if let Some((oeid, ep, nidx)) = moved_u {
            let oe = &mut self.edges[oeid as usize];
            if oe.u == ep {
                oe.idx_u = nidx;
            } else {
                oe.idx_v = nidx;
            }
        }
        if let Some((oeid, ep, nidx)) = moved_v {
            let oe = &mut self.edges[oeid as usize];
            if oe.u == ep {
                oe.idx_u = nidx;
            } else {
                oe.idx_v = nidx;
            }
        }
    }

    #[inline]
    fn alloc_edge(&mut self, e: DTreeEdge) -> u32 {
        if let Some(id) = self.free_edges.pop() {
            self.edges[id as usize] = e;
            id
        } else {
            let id = self.edges.len() as u32;
            self.edges.push(e);
            id
        }
    }

    /// Insert undirected edge `(u, v)`.
    ///
    /// Applies D-Tree's $S_d$-minimizing shortcut rule when inserting non-tree edges so
    /// spanning trees automatically flatten as cycles are added.
    pub fn insert_edge(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let key = edge_key(u, v);
        if self.edge_map.contains_key(&key) {
            return false;
        }

        let (ru, du) = self.root_and_depth(u);
        let (rv, dv) = self.root_and_depth(v);

        if ru != rv {
            // Link smaller tree under larger tree.
            let (small_end, large_end) = if self.size[ru as usize] <= self.size[rv as usize] {
                (u, v)
            } else {
                (v, u)
            };
            self.reroot(small_end);
            let sc = self.size[small_end as usize] as i64;
            self.attach_child(large_end, small_end);
            self.add_size_up(large_end, sc);

            let eid = self.alloc_edge(DTreeEdge {
                u,
                v,
                is_tree: true,
                idx_u: 0,
                idx_v: 0,
            });
            self.edge_map.insert(key, eid);
            self.num_components -= 1;
            true
        } else {
            // Same tree: apply S_d-reducing shortcut if strict depth improvement is possible.
            // Because du + 1 < dv guarantees u is NOT a descendant of v, re-parenting v under u
            // is guaranteed acyclic and strictly shrinks depth of v's entire subtree.
            if du + 1 < dv || dv + 1 < du {
                let (higher, lower) = if du + 1 < dv { (u, v) } else { (v, u) };
                let old_p = self.parent[lower as usize];
                let old_eid = *self
                    .edge_map
                    .get(&edge_key(old_p, lower))
                    .expect("parent tree edge must exist");

                let sl = self.size[lower as usize] as i64;
                self.detach_child(old_p, lower);
                self.add_size_up(old_p, -sl);

                self.edges[old_eid as usize].is_tree = false;
                self.attach_nontree(old_eid);

                self.attach_child(higher, lower);
                self.add_size_up(higher, sl);

                let eid = self.alloc_edge(DTreeEdge {
                    u,
                    v,
                    is_tree: true,
                    idx_u: 0,
                    idx_v: 0,
                });
                self.edge_map.insert(key, eid);
            } else {
                let eid = self.alloc_edge(DTreeEdge {
                    u,
                    v,
                    is_tree: false,
                    idx_u: 0,
                    idx_v: 0,
                });
                self.edge_map.insert(key, eid);
                self.attach_nontree(eid);
            }
            true
        }
    }

    #[inline]
    fn next_stamp(&mut self) -> u32 {
        self.stamp_gen = self.stamp_gen.wrapping_add(1);
        if self.stamp_gen == 0 {
            self.visit_stamp.fill(0);
            self.stamp_gen = 1;
        }
        self.stamp_gen
    }

    /// Delete undirected edge `(u, v)`.
    ///
    /// - **$O(1)$** on non-tree cycle edges.
    /// - On tree edges, scans the smaller separated component for the shallowest
    ///   replacement edge (minimizing $S_d$).
    pub fn delete_edge(&mut self, u: u32, v: u32) -> bool {
        if u == v {
            return false;
        }
        let key = edge_key(u, v);
        let Some(eid) = self.edge_map.remove(&key) else {
            return false;
        };
        let e = self.edges[eid as usize];
        if !e.is_tree {
            self.detach_nontree(eid);
            self.free_edges.push(eid);
            return true;
        }
        self.free_edges.push(eid);

        let (p, c) = if self.parent[u as usize] == v {
            (v, u)
        } else {
            debug_assert_eq!(self.parent[v as usize], u);
            (u, v)
        };

        let sc = self.size[c as usize] as i64;
        self.detach_child(p, c);
        self.add_size_up(p, -sc);

        let root_p = self.root_and_depth(p).0;
        let small_root = if self.size[c as usize] <= self.size[root_p as usize] {
            c
        } else {
            root_p
        };

        // Collect all vertices in the smaller tree and stamp them in O(|T_small|).
        let stamp = self.next_stamp();
        self.scratch.clear();
        self.scratch.push(small_root);
        self.visit_stamp[small_root as usize] = stamp;

        let mut head = 0usize;
        while head < self.scratch.len() {
            let x = self.scratch[head];
            head += 1;
            let mut ch = self.first_child[x as usize];
            while ch != NONE {
                self.visit_stamp[ch as usize] = stamp;
                self.scratch.push(ch);
                ch = self.next_sibling[ch as usize];
            }
        }

        // Find shallowest replacement edge leaving the stamped small tree.
        let mut best: Option<(u32, u32, u32, u32)> = None; // (depth_other, eid, inside_v, outside_v)
        for i in 0..self.scratch.len() {
            let x = self.scratch[i];
            for &neid in &self.nontree_adj[x as usize] {
                let ne = self.edges[neid as usize];
                let other = if ne.u == x { ne.v } else { ne.u };
                if self.visit_stamp[other as usize] != stamp {
                    let (_, d_other) = self.root_and_depth(other);
                    if best.is_none_or(|(bd, _, _, _)| d_other < bd) {
                        best = Some((d_other, neid, x, other));
                        if d_other == 0 {
                            break;
                        }
                    }
                }
            }
            if best.is_some_and(|(bd, _, _, _)| bd == 0) {
                break;
            }
        }

        if let Some((_, rep_eid, inside, outside)) = best {
            self.detach_nontree(rep_eid);
            self.edges[rep_eid as usize].is_tree = true;
            self.reroot(inside);
            let s_in = self.size[inside as usize] as i64;
            self.attach_child(outside, inside);
            self.add_size_up(outside, s_in);
        } else {
            self.num_components += 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ett_link_cut_weights_and_sparse_descent() {
        let mut f = EulerTourForest::with_weights(vec![
            SumU64(1),
            SumU64(0),
            SumU64(5),
            SumU64(0),
            SumU64(7),
        ]);
        assert!(f.link(0, 1));
        assert!(f.link(1, 2));
        assert!(f.link(2, 3));
        assert!(f.link(3, 4));
        assert_eq!(f.component_size(0), 5);
        assert_eq!(f.component_aggregate(3), &SumU64(13));
        assert!(!f.link(0, 4)); // cycle rejected

        let mut nz = Vec::new();
        f.for_each_matching(2, |m| m.0 > 0, |v, w| nz.push((v, w.0)));
        nz.sort_unstable();
        assert_eq!(nz, vec![(0, 1), (2, 5), (4, 7)]);

        f.update_weight(2, SumU64(0));
        assert_eq!(f.component_aggregate(0), &SumU64(8));

        assert!(f.cut(1, 2));
        assert!(!f.connected(0, 4));
        assert_eq!(f.component_size(0), 2);
        assert_eq!(f.component_size(4), 3);
        assert_eq!(f.component_aggregate(0), &SumU64(1));
        assert_eq!(f.component_aggregate(4), &SumU64(7));
    }

    #[test]
    fn dynamic_graph_and_dtree_cycles_and_bridges() {
        let mut g = DynamicGraph::with_weights(vec![SumU64(10); 6]);
        let mut dt = DTree::new(6);
        let edges = [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4), (4, 5), (5, 3)];
        for &(u, v) in &edges {
            assert!(g.insert_edge(u, v));
            assert!(dt.insert_edge(u, v));
        }
        assert_eq!(g.num_components(), 1);
        assert_eq!(dt.num_components(), 1);
        assert_eq!(g.component_aggregate(0), &SumU64(60));

        // Cut bridge (2, 3) -> splits into {0,1,2} and {3,4,5}.
        assert!(g.delete_edge(2, 3));
        assert!(dt.delete_edge(2, 3));
        assert_eq!(g.num_components(), 2);
        assert_eq!(dt.num_components(), 2);
        assert!(!g.connected(0, 5));
        assert!(!dt.connected(0, 5));
        assert_eq!(g.component_aggregate(0), &SumU64(30));
        assert_eq!(g.component_aggregate(5), &SumU64(30));

        // Cut inside left triangle -> stays connected.
        assert!(g.delete_edge(0, 1));
        assert!(dt.delete_edge(0, 1));
        assert!(g.connected(0, 2));
        assert!(dt.connected(0, 2));

        // Reconnect bridge.
        assert!(g.insert_edge(2, 3));
        assert!(dt.insert_edge(2, 3));
        assert!(g.connected(0, 5));
        assert!(dt.connected(0, 5));
        assert_eq!(g.component_aggregate(4), &SumU64(60));
    }
}
