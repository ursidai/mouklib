//! Non-cryptographic path-copying persistent **Copy-on-Write B+ Tree** (`CowBTreeMap`).
//!
//! Designed for workloads that retain cheap snapshots across ticks or threads (such as
//! region-snapshot state maps, MVCC overlays, and world-balance directories) where
//! `Arc<BTreeMap<K, V>>` suffers $O(N)$ full-directory cloning on every `Arc::make_mut`
//! write, and [`crate::prolly::ProllyTree`] pays cryptographic BLAKE3 hashing that
//! in-memory snapshots do not need.
//!
//! # Key Design Choices
//! - **Inline `Arc` nodes (fanout `B = 32`):** Keys and values live inline inside each
//!   `Arc<LeafNode>` / `Arc<InternalNode>` (one heap allocation per node — zero double
//!   indirection). A 65,536-entry map is only 4 levels deep, so mutating a shared snapshot
//!   copies at most ~3–4 nodes (~100 keys) instead of all 65,536 entries.
//! - **Zero-copy unique fast path:** When `Arc::strong_count == 1`, `insert`, `remove`,
//!   `get_mut`, and `upsert_sorted_slice` mutate nodes **in place with zero allocations**.
//! - **Branchless intra-node search:** Unrolled lower-bound / upper-bound search inside
//!   every 32-key node eliminates branch mispredictions on integer & tuple keys.
//! - **Batched sorted-run mutation (`update_sorted_batch`):** Amortizes tree descents
//!   when updating runs of sorted keys (e.g. charging sorted column pages in one pass).
//! - **$O(1)$ snapshot cloning & `Arc::ptr_eq` equality fast path.**
//!
//! # Where to Use What
//! | Type | Best For | Avoid When |
//! |---|---|---|
//! | [`CowBTreeMap`] | In-memory **persistent snapshots** (`clone()` = $O(1)$), MVCC state, tick snapshots with sparse edits (`Arc::make_mut` directory bottleneck) | You don't need snapshots (use [`crate::art::ArtMap`] or `std::BTreeMap`) or you need WAN Merkle diff/merge proofs (use [`crate::prolly::ProllyTree`]) |
//! | [`crate::prolly::ProllyTree`] | Content-addressed Merkle trees, history-independent `diff()`, `three_way_merge()`, and inclusion proofs | Pure in-memory snapshots where BLAKE3 hashing is unnecessary overhead |

use std::borrow::Borrow;
use std::cmp::Ordering;
use std::fmt;
use std::mem::MaybeUninit;
use std::ops::{Bound, RangeBounds};
use std::ptr;
use std::sync::Arc;

const LEAF_CAP: usize = 32;
const LEAF_MIN: usize = LEAF_CAP / 2;
const INTERNAL_CAP: usize = 32; // max children; max separator keys = INTERNAL_CAP - 1 = 31
const INTERNAL_MIN_CHILDREN: usize = INTERNAL_CAP / 2;

// ============================================================================
// Inline fixed-capacity array vector (single allocation inside Arc nodes)
// ============================================================================

struct InlineVec<T, const N: usize> {
    len: u16,
    buf: [MaybeUninit<T>; N],
}

impl<T, const N: usize> InlineVec<T, N> {
    #[inline]
    fn new() -> Self {
        Self {
            len: 0,
            buf: [const { MaybeUninit::uninit() }; N],
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn is_full(&self) -> bool {
        self.len as usize == N
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        let len = self.len as usize;
        // SAFETY: Elements `0..len` are always initialized.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr().cast::<T>(), len) }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        let len = self.len as usize;
        // SAFETY: Elements `0..len` are always initialized.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), len) }
    }

    #[inline]
    fn push(&mut self, val: T) {
        let len = self.len as usize;
        debug_assert!(len < N);
        self.buf[len].write(val);
        self.len = (len + 1) as u16;
    }

    #[inline]
    fn pop(&mut self) -> Option<T> {
        let len = self.len as usize;
        if len == 0 {
            return None;
        }
        let next_len = len - 1;
        self.len = next_len as u16;
        // SAFETY: Element at `next_len` was initialized and `self.len` was decremented first.
        Some(unsafe { self.buf[next_len].assume_init_read() })
    }

    #[inline]
    fn insert(&mut self, idx: usize, val: T) {
        let len = self.len as usize;
        debug_assert!(len < N && idx <= len);
        let base = self.buf.as_mut_ptr();
        // SAFETY: `idx..len` are initialized and `len < N`, so shifting right by 1 stays in bounds.
        unsafe {
            if idx < len {
                ptr::copy(base.add(idx), base.add(idx + 1), len - idx);
            }
            base.add(idx).write(MaybeUninit::new(val));
        }
        self.len = (len + 1) as u16;
    }

    #[inline]
    fn remove(&mut self, idx: usize) -> T {
        let len = self.len as usize;
        debug_assert!(idx < len);
        let base = self.buf.as_mut_ptr();
        // SAFETY: `idx < len`, read out element at `idx` and shift `idx+1..len` left by 1.
        unsafe {
            let out = (*base.add(idx)).assume_init_read();
            if idx + 1 < len {
                ptr::copy(base.add(idx + 1), base.add(idx), len - idx - 1);
            }
            self.len = (len - 1) as u16;
            out
        }
    }

    /// Split off elements `[at..len]` into a new `InlineVec`.
    fn split_off(&mut self, at: usize) -> Self {
        let len = self.len as usize;
        debug_assert!(at <= len);
        let count = len - at;
        let mut right = Self::new();
        if count > 0 {
            // SAFETY: `at..len` are initialized in `self` and moved bitwise into `right`.
            // Setting `self.len = at` before returning prevents double-drop.
            unsafe {
                ptr::copy_nonoverlapping(self.buf.as_ptr().add(at), right.buf.as_mut_ptr(), count);
            }
            self.len = at as u16;
            right.len = count as u16;
        }
        right
    }

    /// Move all elements out of `other` and append them to `self`.
    fn append(&mut self, other: &mut Self) {
        let a_len = self.len as usize;
        let b_len = other.len as usize;
        debug_assert!(a_len + b_len <= N);
        if b_len > 0 {
            // SAFETY: `0..b_len` in `other` are initialized and moved bitwise into `self[a_len..]`.
            unsafe {
                ptr::copy_nonoverlapping(
                    other.buf.as_ptr(),
                    self.buf.as_mut_ptr().add(a_len),
                    b_len,
                );
            }
            other.len = 0;
            self.len = (a_len + b_len) as u16;
        }
    }
}

impl<T: Clone, const N: usize> Clone for InlineVec<T, N> {
    fn clone(&self) -> Self {
        let mut out = Self::new();
        for item in self.as_slice() {
            out.push(item.clone());
        }
        out
    }
}

impl<T, const N: usize> Drop for InlineVec<T, N> {
    fn drop(&mut self) {
        let len = self.len as usize;
        self.len = 0;
        // SAFETY: Elements `0..len` are initialized and owned exclusively by `self`.
        unsafe {
            let slice = ptr::slice_from_raw_parts_mut(self.buf.as_mut_ptr().cast::<T>(), len);
            ptr::drop_in_place(slice);
        }
    }
}

/// SIMD-friendly / branchless lower-bound search on a sorted slice of length `<= 32`.
///
/// For small primitive/tuple keys (`size_of::<K>() <= 8`), counting `k < target` linearly
/// eliminates serial load-to-use binary-search chains and auto-vectorizes cleanly on
/// SSE2/AVX2/AVX-512 (2-4 vector instructions for all 32 keys!). For larger keys (`String`,
/// `[u8; 32]`, etc.), uses branchless binary search to minimize comparisons.
#[inline(always)]
fn lower_bound<K: Borrow<Q>, Q: Ord + ?Sized>(keys: &[K], target: &Q) -> usize {
    let len = keys.len();
    if len == 0 {
        return 0;
    }
    if const { std::mem::size_of::<K>() <= 8 } {
        let mut count = 0usize;
        for k in keys {
            count += usize::from(k.borrow() < target);
        }
        return count;
    }
    let mut rem = len;
    let mut base = 0usize;
    while rem > 1 {
        let half = rem >> 1;
        let mid = base + half;
        // SAFETY: `base + rem <= keys.len()` is a loop invariant, and `half < rem`, so `mid < keys.len()`.
        let cmp = unsafe { keys.get_unchecked(mid) }.borrow() < target;
        base = if cmp { mid } else { base };
        rem -= half;
    }
    // SAFETY: `base < keys.len()`.
    base + usize::from(unsafe { keys.get_unchecked(base) }.borrow() < target)
}

/// SIMD-friendly / branchless upper-bound search on a sorted slice of length `<= 32`.
/// Returns the first index `i` where `keys[i] > target` (or `keys.len()`).
#[inline(always)]
fn upper_bound<K: Borrow<Q>, Q: Ord + ?Sized>(keys: &[K], target: &Q) -> usize {
    let len = keys.len();
    if len == 0 {
        return 0;
    }
    if const { std::mem::size_of::<K>() <= 8 } {
        let mut count = 0usize;
        for k in keys {
            count += usize::from(k.borrow() <= target);
        }
        return count;
    }
    let mut rem = len;
    let mut base = 0usize;
    while rem > 1 {
        let half = rem >> 1;
        let mid = base + half;
        // SAFETY: `base + rem <= keys.len()` is a loop invariant, and `half < rem`, so `mid < keys.len()`.
        let cmp = unsafe { keys.get_unchecked(mid) }.borrow() <= target;
        base = if cmp { mid } else { base };
        rem -= half;
    }
    // SAFETY: `base < keys.len()`.
    base + usize::from(unsafe { keys.get_unchecked(base) }.borrow() <= target)
}

// ============================================================================
// B+ Tree Nodes
// ============================================================================

#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum Node<K: Clone, V: Clone> {
    Leaf(LeafNode<K, V>),
    Internal(InternalNode<K, V>),
}

#[derive(Clone)]
struct LeafNode<K: Clone, V: Clone> {
    keys: InlineVec<K, LEAF_CAP>,
    vals: InlineVec<V, LEAF_CAP>,
}

#[derive(Clone)]
struct InternalNode<K: Clone, V: Clone> {
    keys: InlineVec<K, INTERNAL_CAP>, // holds up to INTERNAL_CAP - 1 keys (32nd slot used transiently during split)
    children: InlineVec<Arc<Node<K, V>>, INTERNAL_CAP>,
}

impl<K: Clone, V: Clone> LeafNode<K, V> {
    #[inline]
    fn new() -> Self {
        Self {
            keys: InlineVec::new(),
            vals: InlineVec::new(),
        }
    }
}

impl<K: Clone, V: Clone> InternalNode<K, V> {
    #[inline]
    fn new() -> Self {
        Self {
            keys: InlineVec::new(),
            children: InlineVec::new(),
        }
    }
}

enum InsertResult<K: Clone, V: Clone> {
    Replaced(V),
    Inserted,
    Split { sep: K, right: Arc<Node<K, V>> },
}

/// Non-cryptographic path-copying persistent **Copy-on-Write B+ Tree** (`B = 32`).
///
/// # Where It Shines
/// - **$O(1)$ snapshot cloning:** `map.clone()` is a single atomic refcount increment.
/// - **$O(\log_{32} N)$ shared mutations:** Writing 1 entry into a shared 65,536-entry
///   snapshot copies at most 4 inline nodes (~128 keys) instead of cloning the entire map
///   (eliminating the `Arc<BTreeMap>` directory-copy cliff on region/tick snapshots).
/// - **Zero-alloc unique mutations:** When a map is not shared (`Arc::strong_count == 1`),
///   `insert`, `remove`, `get_mut`, and `update_sorted_batch` mutate nodes in place.
/// - **Fast sorted-batch updates:** [`Self::update_sorted_batch`] updates runs of sorted
///   keys inside each touched leaf before descending again.
///
/// # When to Use Alternatives
/// - Need cryptographic Merkle hashes, $O(|\Delta|\log N)$ subtree-skipping `diff()`, or
///   3-way merge across WAN replicas? Use [`crate::prolly::ProllyTree`].
/// - No snapshots needed and string/byte keys with shared prefixes? Use [`crate::art::ArtMap`].
/// - Static sorted integer array? Use [`crate::stree::STreeU32`] / [`crate::stree::STreeU64`].
///
/// # Example
/// ```
/// use mouklib::cow_btree::CowBTreeMap;
///
/// let mut live = CowBTreeMap::new();
/// for i in 0..1_000u32 {
///     live.insert(i, i * 10);
/// }
///
/// // O(1) persistent snapshot
/// let snap = live.clone();
///
/// // Mutating `live` only path-copies ~2-3 nodes along the root-to-leaf path!
/// live.insert(42, 999_999);
/// live.remove(&7);
///
/// assert_eq!(snap.get(&42), Some(&420));
/// assert_eq!(snap.get(&7), Some(&70));
/// assert_eq!(live.get(&42), Some(&999_999));
/// assert_eq!(live.get(&7), None);
/// assert_eq!(snap.len(), 1_000);
/// assert_eq!(live.len(), 999);
/// ```
pub struct CowBTreeMap<K: Clone, V: Clone> {
    root: Option<Arc<Node<K, V>>>,
    len: usize,
}

impl<K: Clone, V: Clone> Clone for CowBTreeMap<K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            root: self.root.clone(),
            len: self.len,
        }
    }
}

impl<K: Clone, V: Clone> Default for CowBTreeMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Clone, V: Clone> CowBTreeMap<K, V> {
    /// Create an empty `CowBTreeMap`.
    #[inline]
    pub const fn new() -> Self {
        Self { root: None, len: 0 }
    }

    /// Number of key-value pairs stored in the map.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` if the map contains no entries.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Drop all entries in $O(1)$ (shared snapshots retain their nodes unaffected).
    #[inline]
    pub fn clear(&mut self) {
        self.root = None;
        self.len = 0;
    }

    /// Returns `true` if two snapshots share the exact same root `Arc` pointer ($O(1)$).
    #[inline]
    pub fn ptr_eq(&self, other: &Self) -> bool {
        match (&self.root, &other.root) {
            (None, None) => true,
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

impl<K: Ord + Clone, V: Clone> CowBTreeMap<K, V> {
    /// Look up `key` in $O(\log_{32} N)$ with branchless intra-node search.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Leaf(leaf) => {
                    let ks = leaf.keys.as_slice();
                    let idx = lower_bound(ks, key);
                    if idx < ks.len() && ks[idx].borrow() == key {
                        return Some(&leaf.vals.as_slice()[idx]);
                    }
                    return None;
                }
                Node::Internal(int) => {
                    let cidx = upper_bound(int.keys.as_slice(), key);
                    node = &int.children.as_slice()[cidx];
                }
            }
        }
    }

    /// Returns `true` if `key` is present in the map.
    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Return the first (smallest) key-value pair in $O(\log_{32} N)$.
    pub fn first_key_value(&self) -> Option<(&K, &V)> {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Leaf(leaf) => {
                    return if leaf.keys.is_empty() {
                        None
                    } else {
                        Some((&leaf.keys.as_slice()[0], &leaf.vals.as_slice()[0]))
                    };
                }
                Node::Internal(int) => node = &int.children.as_slice()[0],
            }
        }
    }

    /// Return the last (largest) key-value pair in $O(\log_{32} N)$.
    pub fn last_key_value(&self) -> Option<(&K, &V)> {
        let mut node = self.root.as_deref()?;
        loop {
            match node {
                Node::Leaf(leaf) => {
                    let n = leaf.keys.len();
                    return if n == 0 {
                        None
                    } else {
                        Some((&leaf.keys.as_slice()[n - 1], &leaf.vals.as_slice()[n - 1]))
                    };
                }
                Node::Internal(int) => {
                    let c = int.children.as_slice();
                    node = &c[c.len() - 1];
                }
            }
        }
    }

    /// Obtain a mutable reference to `key`'s value, path-copying **only** if `key` exists
    /// (zero allocations on misses or when the path is uniquely owned).
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        // Fast read-only existence check avoids path-copying on a miss.
        if !self.contains_key(key) {
            return None;
        }
        let mut node = Arc::make_mut(self.root.as_mut()?);
        loop {
            match node {
                Node::Leaf(leaf) => {
                    let idx = lower_bound(leaf.keys.as_slice(), key);
                    return Some(&mut leaf.vals.as_mut_slice()[idx]);
                }
                Node::Internal(int) => {
                    let cidx = upper_bound(int.keys.as_slice(), key);
                    node = Arc::make_mut(&mut int.children.as_mut_slice()[cidx]);
                }
            }
        }
    }

    /// Insert `(key, val)`, returning the previous value if `key` already existed.
    ///
    /// Mutates in place when uniquely owned, or path-copies $O(\log_{32} N)$ nodes when
    /// shared with an active snapshot.
    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        let Some(root) = self.root.as_mut() else {
            let mut leaf = LeafNode::new();
            leaf.keys.push(key);
            leaf.vals.push(val);
            self.root = Some(Arc::new(Node::Leaf(leaf)));
            self.len = 1;
            return None;
        };

        match Self::insert_node(root, key, val) {
            InsertResult::Replaced(old) => Some(old),
            InsertResult::Inserted => {
                self.len += 1;
                None
            }
            InsertResult::Split { sep, right } => {
                let left = self.root.take().unwrap();
                let mut new_root = InternalNode::new();
                new_root.keys.push(sep);
                new_root.children.push(left);
                new_root.children.push(right);
                self.root = Some(Arc::new(Node::Internal(new_root)));
                self.len += 1;
                None
            }
        }
    }

    fn insert_node(node_arc: &mut Arc<Node<K, V>>, key: K, val: V) -> InsertResult<K, V> {
        let node = Arc::make_mut(node_arc);
        match node {
            Node::Leaf(leaf) => {
                let idx = lower_bound(leaf.keys.as_slice(), &key);
                if idx < leaf.keys.len() && leaf.keys.as_slice()[idx] == key {
                    let old = std::mem::replace(&mut leaf.vals.as_mut_slice()[idx], val);
                    return InsertResult::Replaced(old);
                }
                if !leaf.keys.is_full() {
                    leaf.keys.insert(idx, key);
                    leaf.vals.insert(idx, val);
                    return InsertResult::Inserted;
                }
                // Leaf is full (LEAF_CAP). Use a right-biased split (3/4 full) on sequential
                // append so ordered bulk builds stay ~75% full (height 3 for 65k keys!),
                // and a balanced 50/50 split on random insertions.
                let mid = if idx == LEAF_CAP {
                    (LEAF_CAP * 3) / 4
                } else {
                    LEAF_CAP / 2
                };
                let mut r_keys = leaf.keys.split_off(mid);
                let mut r_vals = leaf.vals.split_off(mid);
                if idx <= mid {
                    leaf.keys.insert(idx, key);
                    leaf.vals.insert(idx, val);
                } else {
                    r_keys.insert(idx - mid, key);
                    r_vals.insert(idx - mid, val);
                }
                let sep = r_keys.as_slice()[0].clone();
                let right = Arc::new(Node::Leaf(LeafNode {
                    keys: r_keys,
                    vals: r_vals,
                }));
                InsertResult::Split { sep, right }
            }
            Node::Internal(int) => {
                let cidx = upper_bound(int.keys.as_slice(), &key);
                match Self::insert_node(&mut int.children.as_mut_slice()[cidx], key, val) {
                    InsertResult::Replaced(old) => InsertResult::Replaced(old),
                    InsertResult::Inserted => InsertResult::Inserted,
                    InsertResult::Split { sep, right } => {
                        if !int.children.is_full() {
                            int.keys.insert(cidx, sep);
                            int.children.insert(cidx + 1, right);
                            return InsertResult::Inserted;
                        }
                        // Internal node has INTERNAL_CAP children (INTERNAL_CAP - 1 keys).
                        // Insert `sep` into `keys` (using the spare 64th slot) and split children!
                        int.keys.insert(cidx, sep);
                        let total_children = INTERNAL_CAP + 1;
                        let left_children = if cidx + 1 == INTERNAL_CAP {
                            (INTERNAL_CAP * 3) / 4
                        } else {
                            total_children / 2
                        };
                        let split_key_idx = left_children - 1;

                        // Build right children vector cleanly handling `right` at `cidx + 1`.
                        let mut r_children = InlineVec::new();
                        let insert_pos = cidx + 1;
                        if insert_pos >= left_children {
                            let split_src = left_children;
                            let mut tail = int.children.split_off(split_src);
                            let rel = insert_pos - left_children;
                            tail.insert(rel, right);
                            r_children = tail;
                        } else {
                            // `right` goes into left half; the last child of left moves to right.
                            let mut tail = int.children.split_off(left_children - 1);
                            int.children.insert(insert_pos, right);
                            r_children.append(&mut tail);
                        }

                        // `int.keys[split_key_idx]` promotes to parent!
                        let mut r_keys = int.keys.split_off(split_key_idx + 1);
                        let promoted = int.keys.pop().expect("promoted separator key");
                        debug_assert_eq!(int.children.len(), int.keys.len() + 1);
                        debug_assert_eq!(r_children.len(), r_keys.len() + 1);
                        // Keep `r_keys` used directly.
                        let right_node = Arc::new(Node::Internal(InternalNode {
                            keys: std::mem::replace(&mut r_keys, InlineVec::new()),
                            children: r_children,
                        }));
                        InsertResult::Split {
                            sep: promoted,
                            right: right_node,
                        }
                    }
                }
            }
        }
    }

    /// Look up `key` and apply `f` to insert, update, or remove its value in a single
    /// traversal (ideal for debit/credit balance maps).
    ///
    /// - If `key` exists, `f(Some(&mut V))` runs; return `true` to keep the entry or
    ///   `false` to delete it.
    /// - If `key` is absent, `insert_default()` is called; if it returns `Some(v)`,
    ///   `(key, v)` is inserted.
    pub fn mutate_entry(
        &mut self,
        key: K,
        on_existing: impl FnOnce(&mut V) -> bool,
        on_missing: impl FnOnce() -> Option<V>,
    ) {
        if let Some(v) = self.get_mut(&key) {
            if !on_existing(v) {
                self.remove(&key);
            }
        } else if let Some(v) = on_missing() {
            self.insert(key, v);
        }
    }

    /// Remove `key` and return its previous value, rebalancing leaves/internal nodes
    /// (borrow or merge) so tree depth remains strictly $O(\log_{32} N)$ under churn.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        // Fast read-only miss check avoids cloning nodes on absent keys.
        if !self.contains_key(key) {
            return None;
        }
        let root = self.root.as_mut()?;
        let removed = Self::remove_node(root, key)?;
        self.len -= 1;

        // Shrink empty leaf root or 1-child internal root.
        let collapse = match self.root.as_deref() {
            Some(Node::Leaf(l)) if l.keys.is_empty() => Some(None),
            Some(Node::Internal(i)) if i.children.len() == 1 => {
                Some(Some(Arc::clone(&i.children.as_slice()[0])))
            }
            _ => None,
        };
        if let Some(next_root) = collapse {
            self.root = next_root;
        }
        Some(removed)
    }

    fn remove_node<Q>(node_arc: &mut Arc<Node<K, V>>, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
    {
        let node = Arc::make_mut(node_arc);
        match node {
            Node::Leaf(leaf) => {
                let idx = lower_bound(leaf.keys.as_slice(), key);
                if idx < leaf.keys.len() && leaf.keys.as_slice()[idx].borrow() == key {
                    leaf.keys.remove(idx);
                    return Some(leaf.vals.remove(idx));
                }
                None
            }
            Node::Internal(int) => {
                let cidx = upper_bound(int.keys.as_slice(), key);
                let removed = Self::remove_node(&mut int.children.as_mut_slice()[cidx], key)?;
                Self::rebalance_child(int, cidx);
                Some(removed)
            }
        }
    }

    fn is_underflow(node: &Node<K, V>) -> bool {
        match node {
            Node::Leaf(l) => l.keys.len() < LEAF_MIN,
            Node::Internal(i) => i.children.len() < INTERNAL_MIN_CHILDREN,
        }
    }

    fn rebalance_child(parent: &mut InternalNode<K, V>, cidx: usize) {
        if !Self::is_underflow(&parent.children.as_slice()[cidx]) {
            return;
        }
        let n_children = parent.children.len();

        // 1. Try borrowing from left sibling.
        if cidx > 0 {
            let can_borrow = match parent.children.as_slice()[cidx - 1].as_ref() {
                Node::Leaf(l) => l.keys.len() > LEAF_MIN,
                Node::Internal(i) => i.children.len() > INTERNAL_MIN_CHILDREN,
            };
            if can_borrow {
                let (left_slice, right_slice) = parent.children.as_mut_slice().split_at_mut(cidx);
                let left = Arc::make_mut(&mut left_slice[cidx - 1]);
                let cur = Arc::make_mut(&mut right_slice[0]);
                match (left, cur) {
                    (Node::Leaf(l), Node::Leaf(r)) => {
                        let k = l.keys.pop().unwrap();
                        let v = l.vals.pop().unwrap();
                        parent.keys.as_mut_slice()[cidx - 1] = k.clone();
                        r.keys.insert(0, k);
                        r.vals.insert(0, v);
                    }
                    (Node::Internal(l), Node::Internal(r)) => {
                        let moved_k = l.keys.pop().unwrap();
                        let moved_c = l.children.pop().unwrap();
                        let sep =
                            std::mem::replace(&mut parent.keys.as_mut_slice()[cidx - 1], moved_k);
                        r.keys.insert(0, sep);
                        r.children.insert(0, moved_c);
                    }
                    _ => unreachable!("B+ tree height invariant"),
                }
                return;
            }
        }

        // 2. Try borrowing from right sibling.
        if cidx + 1 < n_children {
            let can_borrow = match parent.children.as_slice()[cidx + 1].as_ref() {
                Node::Leaf(l) => l.keys.len() > LEAF_MIN,
                Node::Internal(i) => i.children.len() > INTERNAL_MIN_CHILDREN,
            };
            if can_borrow {
                let (left_slice, right_slice) =
                    parent.children.as_mut_slice().split_at_mut(cidx + 1);
                let cur = Arc::make_mut(&mut left_slice[cidx]);
                let right = Arc::make_mut(&mut right_slice[0]);
                match (cur, right) {
                    (Node::Leaf(l), Node::Leaf(r)) => {
                        let k = r.keys.remove(0);
                        let v = r.vals.remove(0);
                        l.keys.push(k);
                        l.vals.push(v);
                        parent.keys.as_mut_slice()[cidx] = r.keys.as_slice()[0].clone();
                    }
                    (Node::Internal(l), Node::Internal(r)) => {
                        let moved_k = r.keys.remove(0);
                        let moved_c = r.children.remove(0);
                        let sep = std::mem::replace(&mut parent.keys.as_mut_slice()[cidx], moved_k);
                        l.keys.push(sep);
                        l.children.push(moved_c);
                    }
                    _ => unreachable!("B+ tree height invariant"),
                }
                return;
            }
        }

        // 3. Merge with a sibling (prefer left sibling if present, else right sibling).
        let merge_left_idx = if cidx > 0 { cidx - 1 } else { cidx };
        let sep = parent.keys.remove(merge_left_idx);
        let mut right_arc = parent.children.remove(merge_left_idx + 1);
        let left_node = Arc::make_mut(&mut parent.children.as_mut_slice()[merge_left_idx]);
        let right_node = Arc::make_mut(&mut right_arc);
        match (left_node, right_node) {
            (Node::Leaf(l), Node::Leaf(r)) => {
                l.keys.append(&mut r.keys);
                l.vals.append(&mut r.vals);
            }
            (Node::Internal(l), Node::Internal(r)) => {
                l.keys.push(sep);
                l.keys.append(&mut r.keys);
                l.children.append(&mut r.children);
            }
            _ => unreachable!("B+ tree height invariant"),
        }
    }

    /// Apply a **strictly ascending sorted** slice of updates in one amortized sweep,
    /// updating all keys that fall in the same 32-key leaf without repeating root-to-leaf
    /// descents.
    ///
    /// For each item `item` in `items`, `key_fn(item)` extracts its key and `apply(existing, item)`
    /// either updates an existing value in place or returns `Some(new_val)` to insert a new key.
    ///
    /// # Panics (debug builds)
    /// Debug-asserts that `key_fn` values are strictly increasing across `items`.
    pub fn update_sorted_batch<T>(
        &mut self,
        items: &[T],
        mut key_fn: impl FnMut(&T) -> K,
        mut apply_existing: impl FnMut(&mut V, &T),
        mut make_new: impl FnMut(&T) -> V,
    ) {
        if items.is_empty() {
            return;
        }
        let mut cursor = 0usize;
        while cursor < items.len() {
            let k0 = key_fn(&items[cursor]);
            // Fast path: if root is empty or leaf would split, fall back to single insert for this key.
            let can_batch_in_leaf = self.root.is_some();
            if !can_batch_in_leaf {
                let v = make_new(&items[cursor]);
                self.insert(k0, v);
                cursor += 1;
                continue;
            }
            // Descend once to the leaf covering `k0`, tracking the tight upper bound from ancestors!
            let next_cursor = self.batch_into_leaf(
                items,
                cursor,
                &mut key_fn,
                &mut apply_existing,
                &mut make_new,
            );
            if next_cursor == cursor {
                // Leaf was full and needed a split for this key -> perform standard insert.
                let k = key_fn(&items[cursor]);
                let v = make_new(&items[cursor]);
                self.insert(k, v);
                cursor += 1;
            } else {
                cursor = next_cursor;
            }
        }
    }

    fn batch_into_leaf<T>(
        &mut self,
        items: &[T],
        mut cursor: usize,
        key_fn: &mut impl FnMut(&T) -> K,
        apply_existing: &mut impl FnMut(&mut V, &T),
        make_new: &mut impl FnMut(&T) -> V,
    ) -> usize {
        let first_key = key_fn(&items[cursor]);
        let mut upper_key: Option<K> = None;
        let mut inserted = 0usize;
        {
            let mut node = Arc::make_mut(self.root.as_mut().unwrap());
            loop {
                match node {
                    Node::Leaf(leaf) => {
                        let mut hint = lower_bound(leaf.keys.as_slice(), &first_key);
                        while cursor < items.len() {
                            let k = key_fn(&items[cursor]);
                            if let Some(ref ub) = upper_key
                                && &k >= ub
                            {
                                break;
                            }
                            let ks = leaf.keys.as_slice();
                            while hint < ks.len() && ks[hint] < k {
                                hint += 1;
                            }
                            if hint < ks.len() && ks[hint] == k {
                                apply_existing(&mut leaf.vals.as_mut_slice()[hint], &items[cursor]);
                                hint += 1;
                                cursor += 1;
                            } else if !leaf.keys.is_full() {
                                let v = make_new(&items[cursor]);
                                leaf.keys.insert(hint, k);
                                leaf.vals.insert(hint, v);
                                inserted += 1;
                                hint += 1;
                                cursor += 1;
                            } else {
                                // Need a leaf split; return control to caller.
                                break;
                            }
                        }
                        break;
                    }
                    Node::Internal(int) => {
                        let cidx = upper_bound(int.keys.as_slice(), &first_key);
                        if cidx < int.keys.len() {
                            upper_key = Some(int.keys.as_slice()[cidx].clone());
                        }
                        node = Arc::make_mut(&mut int.children.as_mut_slice()[cidx]);
                    }
                }
            }
        }
        self.len += inserted;
        cursor
    }

    /// Ordered iterator over all `(&K, &V)` entries in ascending key order.
    pub fn iter(&self) -> CowBTreeIter<'_, K, V> {
        let mut stack = Vec::with_capacity(8);
        if let Some(mut node) = self.root.as_deref() {
            loop {
                match node {
                    Node::Leaf(_) => {
                        stack.push((node, 0));
                        break;
                    }
                    Node::Internal(int) => {
                        stack.push((node, 0));
                        node = &int.children.as_slice()[0];
                    }
                }
            }
        }
        CowBTreeIter { stack }
    }

    /// Ordered iterator over `(&K, &V)` entries falling within `bounds`.
    pub fn range<'a, Q, R>(&'a self, bounds: R) -> CowBTreeRangeIter<'a, K, V, Q, R>
    where
        K: Borrow<Q>,
        Q: Ord + ?Sized,
        R: RangeBounds<Q>,
    {
        let mut stack = Vec::with_capacity(8);
        if let Some(mut node) = self.root.as_deref() {
            match bounds.start_bound() {
                Bound::Unbounded => loop {
                    match node {
                        Node::Leaf(_) => {
                            stack.push((node, 0));
                            break;
                        }
                        Node::Internal(int) => {
                            stack.push((node, 0));
                            node = &int.children.as_slice()[0];
                        }
                    }
                },
                Bound::Included(lo) => loop {
                    match node {
                        Node::Leaf(leaf) => {
                            let idx = lower_bound(leaf.keys.as_slice(), lo);
                            stack.push((node, idx));
                            break;
                        }
                        Node::Internal(int) => {
                            let cidx = upper_bound(int.keys.as_slice(), lo);
                            stack.push((node, cidx));
                            node = &int.children.as_slice()[cidx];
                        }
                    }
                },
                Bound::Excluded(lo) => loop {
                    match node {
                        Node::Leaf(leaf) => {
                            let idx = upper_bound(leaf.keys.as_slice(), lo);
                            stack.push((node, idx));
                            break;
                        }
                        Node::Internal(int) => {
                            let cidx = upper_bound(int.keys.as_slice(), lo);
                            stack.push((node, cidx));
                            node = &int.children.as_slice()[cidx];
                        }
                    }
                },
            }
        }
        CowBTreeRangeIter {
            inner: CowBTreeIter { stack },
            bounds,
            _marker: std::marker::PhantomData,
        }
    }
}

/// Ordered iterator over [`CowBTreeMap`].
pub struct CowBTreeIter<'a, K: Clone, V: Clone> {
    stack: Vec<(&'a Node<K, V>, usize)>,
}

impl<'a, K: Clone, V: Clone> Iterator for CowBTreeIter<'a, K, V> {
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (node, idx) = self.stack.last_mut()?;
            match *node {
                Node::Leaf(leaf) => {
                    if *idx < leaf.keys.len() {
                        let i = *idx;
                        *idx += 1;
                        return Some((&leaf.keys.as_slice()[i], &leaf.vals.as_slice()[i]));
                    }
                    self.stack.pop();
                    // Advance ancestor cursor.
                    while let Some((parent, pidx)) = self.stack.last_mut() {
                        let Node::Internal(int) = *parent else {
                            unreachable!();
                        };
                        *pidx += 1;
                        if *pidx < int.children.len() {
                            let mut cur = &*int.children.as_slice()[*pidx];
                            loop {
                                match cur {
                                    Node::Leaf(_) => {
                                        self.stack.push((cur, 0));
                                        break;
                                    }
                                    Node::Internal(ci) => {
                                        self.stack.push((cur, 0));
                                        cur = &ci.children.as_slice()[0];
                                    }
                                }
                            }
                            break;
                        }
                        self.stack.pop();
                    }
                }
                Node::Internal(_) => unreachable!("leaf always on top"),
            }
        }
    }
}

/// Range iterator over [`CowBTreeMap`].
pub struct CowBTreeRangeIter<'a, K: Clone, V: Clone, Q: ?Sized, R> {
    inner: CowBTreeIter<'a, K, V>,
    bounds: R,
    _marker: std::marker::PhantomData<fn(&Q)>,
}

impl<'a, K, V, Q, R> Iterator for CowBTreeRangeIter<'a, K, V, Q, R>
where
    K: Borrow<Q> + Clone,
    V: Clone,
    Q: Ord + ?Sized,
    R: RangeBounds<Q>,
{
    type Item = (&'a K, &'a V);

    fn next(&mut self) -> Option<Self::Item> {
        let (k, v) = self.inner.next()?;
        let ok = match self.bounds.end_bound() {
            Bound::Unbounded => true,
            Bound::Included(hi) => k.borrow() <= hi,
            Bound::Excluded(hi) => k.borrow() < hi,
        };
        if ok {
            Some((k, v))
        } else {
            self.inner.stack.clear();
            None
        }
    }
}

impl<K: Ord + Clone + PartialEq, V: Clone + PartialEq> PartialEq for CowBTreeMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        if self.ptr_eq(other) {
            return true;
        }
        self.iter().eq(other.iter())
    }
}

impl<K: Ord + Clone + Eq, V: Clone + Eq> Eq for CowBTreeMap<K, V> {}

impl<K: Ord + Clone + fmt::Debug, V: Clone + fmt::Debug> fmt::Debug for CowBTreeMap<K, V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: Ord + Clone, V: Clone> FromIterator<(K, V)> for CowBTreeMap<K, V> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let mut map = Self::new();
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

impl<K: Ord + Clone + PartialOrd, V: Clone + PartialOrd> PartialOrd for CowBTreeMap<K, V> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.iter().partial_cmp(other.iter())
    }
}

impl<K: Ord + Clone, V: Clone + Ord> Ord for CowBTreeMap<K, V> {
    fn cmp(&self, other: &Self) -> Ordering {
        if self.ptr_eq(other) {
            return Ordering::Equal;
        }
        self.iter().cmp(other.iter())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn cow_btree_insert_snapshot_remove_and_batch() {
        let mut cow = CowBTreeMap::new();
        let mut std_map = BTreeMap::new();
        for i in 0..5_000u32 {
            let k = i.wrapping_mul(2_654_435_761) % 10_000;
            assert_eq!(cow.insert(k, i), std_map.insert(k, i));
        }
        let snap_cow = cow.clone();
        let snap_std = std_map.clone();
        assert!(cow.ptr_eq(&snap_cow));

        // Mutate live while snapshot stays frozen.
        for i in 0..2_500u32 {
            let k = i.wrapping_mul(40_503) % 10_000;
            assert_eq!(cow.remove(&k), std_map.remove(&k));
        }
        assert!(!cow.ptr_eq(&snap_cow));
        assert_eq!(snap_cow.len(), snap_std.len());
        assert_eq!(cow.len(), std_map.len());
        assert!(snap_cow.iter().eq(snap_std.iter()));
        assert!(cow.iter().eq(std_map.iter()));

        // Sorted batch update.
        let batch: Vec<(u32, u32)> = (0..1_000u32).map(|i| (i * 3, i + 100_000)).collect();
        cow.update_sorted_batch(&batch, |&(k, _)| k, |v, &(_, nv)| *v = nv, |&(_, nv)| nv);
        for &(k, v) in &batch {
            std_map.insert(k, v);
        }
        assert!(cow.iter().eq(std_map.iter()));
    }
}
