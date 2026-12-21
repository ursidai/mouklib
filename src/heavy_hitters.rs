//! [`WeightedHeavyHitters`]: **Weighted Space-Saving Frequent Items** (Metwally, Agrawal &
//! El Abbadi; mergeable per Agarwal et al. PODS 2012) backed by our zero-tombstone
//! [`crate::f14::F14ValueMap`] and an indexed binary min-heap.
//!
//! # Where It Shines
//! - **Top-$k$ Weighted Heavy Hitters in Strict $O(k)$ Memory:** Track the top-$k$ accounts,
//!   URLs, IP flows, or SQL queries weighted by *bytes*, *latency*, or *cost* across millions
//!   of unique keys using only $O(k)$ memory (zero unbounded hash table growth!).
//! - **Provable Deterministic Guarantees:**
//!   - **Zero false negatives:** Every key whose true weight exceeds $\frac{W}{k}$ (where $W$
//!     is total stream weight) is **guaranteed** to appear in the summary.
//!   - Each returned [`HeavyHitter`] carries both its upper-bound `estimate` and its exact
//!     `guaranteed_min = estimate - max_error` lower bound!
//! - **Indexed Min-Heap + F14:** No per-item pointer chasing; $O(1)$ lookup in `F14ValueMap`
//!   and $O(\log k)$ sift-down (often $O(1)$ for dominant heavy hitters near the heap leaves).
//! - **Associative Distributed Merge:** Combine parallel shard summaries via
//!   [`WeightedHeavyHitters::merge`].
//!
//! # Example
//! ```
//! use mouklib::heavy_hitters::WeightedHeavyHitters;
//!
//! let mut hh = WeightedHeavyHitters::new(16);
//! for _ in 0..500 { hh.add("hot_endpoint", 10); }
//! for i in 0..1_000 { hh.add("noise", 1); let _ = i; }
//! let top = hh.top_k(1);
//! assert_eq!(top[0].key, "hot_endpoint");
//! assert!(top[0].guaranteed_min() >= 5_000);
//! ```

use core::hash::{BuildHasher, Hash};

use crate::f14::F14ValueMap;
use crate::hash::DefaultBuildHasher;

/// A tracked heavy-hitter entry with provable lower/upper weight bounds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeavyHitter<K> {
    pub key: K,
    /// Upper-bound estimate of the key's true stream weight.
    pub estimate: u64,
    /// Maximum possible overestimation (`true_weight in [estimate - max_error, estimate]`).
    pub max_error: u64,
}

impl<K> HeavyHitter<K> {
    /// Provable lower bound on the key's true weight (`estimate - max_error`).
    #[inline(always)]
    pub const fn guaranteed_min(&self) -> u64 {
        self.estimate.saturating_sub(self.max_error)
    }
}

/// Weighted Space-Saving Top-$k$ Frequent Items summary backed by `F14ValueMap` + indexed min-heap.
///
/// # Where It Shines
/// - **Heavy-Hitter / Hot-Key Detection & Weighted Billing:** Guarantees **zero false negatives**
///   for any key exceeding $W / k$ total stream weight, provides exact `[guaranteed, upper]`
///   weight bounds per entry, and merges associatively across shards.
#[derive(Clone, Debug)]
pub struct WeightedHeavyHitters<K, S = DefaultBuildHasher> {
    capacity: usize,
    /// Binary min-heap ordered by `estimate` (smallest estimate at index 0 for O(1) eviction).
    heap: Vec<HeavyHitter<K>>,
    /// Maps each tracked key to its live position in `self.heap`.
    index: F14ValueMap<K, usize, S>,
    /// Total cumulative stream weight observed.
    total_weight: u64,
}

impl<K: Eq + Hash + Clone> WeightedHeavyHitters<K, DefaultBuildHasher> {
    /// Create a summary tracking up to `capacity` heavy hitters (`capacity >= 1`).
    ///
    /// Any item with true weight $> \text{total\_weight} / \text{capacity}$ is guaranteed to
    /// be tracked with error $\le \text{total\_weight} / \text{capacity}$.
    pub fn new(capacity: usize) -> Self {
        Self::with_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K: Eq + Hash + Clone, S: BuildHasher> WeightedHeavyHitters<K, S> {
    pub fn with_hasher(capacity: usize, hash_builder: S) -> Self {
        assert!(capacity > 0, "WeightedHeavyHitters capacity must be >= 1");
        Self {
            capacity,
            heap: Vec::with_capacity(capacity),
            index: F14ValueMap::with_capacity_and_hasher(capacity, hash_builder),
            total_weight: 0,
        }
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.heap.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.heap.is_empty()
    }

    #[inline(always)]
    pub fn total_weight(&self) -> u64 {
        self.total_weight
    }

    /// Observe `key` with positive integer `weight` in $O(\log k)$ worst-case time.
    #[inline]
    pub fn add(&mut self, key: K, weight: u64) {
        if weight == 0 {
            return;
        }
        self.total_weight = self.total_weight.saturating_add(weight);

        if let Some(&pos) = self.index.get(&key) {
            self.heap[pos].estimate = self.heap[pos].estimate.saturating_add(weight);
            self.sift_down(pos);
            return;
        }

        if self.heap.len() < self.capacity {
            let pos = self.heap.len();
            self.index.insert(key.clone(), pos);
            self.heap.push(HeavyHitter {
                key,
                estimate: weight,
                max_error: 0,
            });
            self.sift_up(pos);
        } else {
            // Evict the minimum-weight entry at heap root (Space-Saving replacement rule).
            let min_est = self.heap[0].estimate;
            let old_key = core::mem::replace(&mut self.heap[0].key, key.clone());
            self.index.remove(&old_key);
            self.heap[0].estimate = min_est.saturating_add(weight);
            self.heap[0].max_error = min_est;
            self.index.insert(key, 0);
            self.sift_down(0);
        }
    }

    /// Look up the current tracking entry for `key` if it is in the Top-$k$ summary.
    #[inline]
    pub fn get(&self, key: &K) -> Option<&HeavyHitter<K>> {
        let &pos = self.index.get(key)?;
        self.heap.get(pos)
    }

    /// Return the top `k` tracked entries sorted by descending estimated weight.
    pub fn top_k(&self, k: usize) -> Vec<HeavyHitter<K>> {
        let mut items = self.heap.clone();
        items.sort_unstable_by_key(|a| core::cmp::Reverse(a.estimate));
        items.truncate(k);
        items
    }

    /// Return all tracked items whose estimated weight is at least `min_fraction * total_weight`.
    pub fn heavy_hitters(&self, min_fraction: f64) -> Vec<HeavyHitter<K>> {
        let threshold = ((self.total_weight as f64) * min_fraction.clamp(0.0, 1.0)) as u64;
        let mut items: Vec<HeavyHitter<K>> = self
            .heap
            .iter()
            .filter(|h| h.estimate >= threshold)
            .cloned()
            .collect();
        items.sort_unstable_by_key(|a| core::cmp::Reverse(a.estimate));
        items
    }

    /// Merge another `WeightedHeavyHitters` summary into `self` (preserving Space-Saving error bounds!).
    pub fn merge(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        let other_min = if other.heap.len() == other.capacity {
            other.heap[0].estimate
        } else {
            0
        };
        let self_min = if self.heap.len() == self.capacity {
            self.heap[0].estimate
        } else {
            0
        };
        let combined_total = self.total_weight.saturating_add(other.total_weight);

        // Build union of candidate keys with combined conservative upper bounds.
        let mut merged: Vec<HeavyHitter<K>> =
            Vec::with_capacity(self.heap.len() + other.heap.len());
        for h in &self.heap {
            if let Some(oh) = other.get(&h.key) {
                merged.push(HeavyHitter {
                    key: h.key.clone(),
                    estimate: h.estimate.saturating_add(oh.estimate),
                    max_error: h.max_error.saturating_add(oh.max_error),
                });
            } else {
                merged.push(HeavyHitter {
                    key: h.key.clone(),
                    estimate: h.estimate.saturating_add(other_min),
                    max_error: h.max_error.saturating_add(other_min),
                });
            }
        }
        for oh in &other.heap {
            if !self.index.contains_key(&oh.key) {
                merged.push(HeavyHitter {
                    key: oh.key.clone(),
                    estimate: oh.estimate.saturating_add(self_min),
                    max_error: oh.max_error.saturating_add(self_min),
                });
            }
        }

        // Keep top `self.capacity` items by descending estimate and rebuild indexed min-heap.
        merged.sort_unstable_by_key(|a| core::cmp::Reverse(a.estimate));
        merged.truncate(self.capacity);

        self.heap.clear();
        self.index.clear();
        self.total_weight = combined_total;
        for h in merged {
            let pos = self.heap.len();
            self.index.insert(h.key.clone(), pos);
            self.heap.push(h);
            self.sift_up(pos);
        }
    }

    #[inline]
    fn sift_up(&mut self, mut pos: usize) {
        while pos > 0 {
            let parent = (pos - 1) >> 1;
            if self.heap[pos].estimate < self.heap[parent].estimate {
                self.swap_nodes(pos, parent);
                pos = parent;
            } else {
                break;
            }
        }
    }

    #[inline]
    fn sift_down(&mut self, mut pos: usize) {
        let n = self.heap.len();
        loop {
            let left = (pos << 1) + 1;
            if left >= n {
                break;
            }
            let right = left + 1;
            let smallest = if right < n && self.heap[right].estimate < self.heap[left].estimate {
                right
            } else {
                left
            };
            if self.heap[smallest].estimate < self.heap[pos].estimate {
                self.swap_nodes(pos, smallest);
                pos = smallest;
            } else {
                break;
            }
        }
    }

    #[inline(always)]
    fn swap_nodes(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        if let Some(idx_a) = self.index.get_mut(&self.heap[a].key) {
            *idx_a = a;
        }
        if let Some(idx_b) = self.index.get_mut(&self.heap[b].key) {
            *idx_b = b;
        }
    }
}
