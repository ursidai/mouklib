//! An insertion-only, four-row frequency sketch with byte counters for cold keys.
//!
//! [Sublime](https://arxiv.org/abs/2603.14190) motivates short counters and
//! doubling by copying. This variant has a strict limit on retained table bytes.
//! Each group of eight byte counters shares one full-width counter when
//! they overflow. Sharing can introduce additional
//! noise when several hot keys land in the same group.

use core::hash::Hash;

use crate::hash::{DefaultBuildHasher, hash_one, mix64};

const ROWS: usize = 4;
const LANES: usize = 32;
const MARKER: u8 = u8::MAX;

#[derive(Clone, Debug, Default)]
#[repr(C, align(64))]
struct Line {
    short: [u8; LANES],
    wide: [u64; 4],
}

impl Line {
    #[inline]
    fn get(&self, lane: usize) -> u64 {
        let value = self.short[lane];
        if value == MARKER {
            self.wide[lane % 4]
        } else {
            value as u64
        }
    }

    // Promotion is permanent until clear. Only promoted lanes see the shared
    // value. Raising it can add error to another lane, but cannot lower it.
    #[inline]
    fn raise(&mut self, lane: usize, target: u64) {
        if target < MARKER as u64 {
            self.short[lane] = self.short[lane].max(target as u8);
        } else {
            let shared = &mut self.wide[lane % 4];
            *shared = (*shared).max(target);
            self.short[lane] = MARKER;
        }
    }
}

/// Conservative-update frequency estimation with a configurable memory budget.
///
/// Use for insert-only streams with many infrequent keys. For sustained high
/// counts, merging or inner products, use [`crate::count_min::CountMinCu`]. Estimates
/// are upper bounds on the true weight, with both saturating at `u64::MAX`.
/// Keys and promoted counters can collide, so estimates can be high.
/// At 255 each byte counter starts sharing a `u64` counter with up to seven
/// other promoted lanes. This is a bounded-space adaptation of the growth
/// strategy of [Sublime](https://arxiv.org/abs/2603.14190).
///
/// ```
/// use mouklib::count_min::AdaptiveCountMin;
/// let mut sketch = AdaptiveCountMin::with_budget(4096);
/// sketch.add("new", 2);
/// sketch.add("popular", 50_000);
/// assert!(sketch.estimate("popular") >= 50_000);
/// assert_eq!(sketch.memory_bytes(), 4096);
/// ```
#[derive(Clone, Debug)]
pub struct AdaptiveCountMin {
    // Consecutive groups of four lines contain one line per row. Thus a
    // doubling can copy the whole table without reordering any counters.
    table: Box<[[Line; ROWS]]>,
    hash_builder: DefaultBuildHasher,
    total: u64,
    initial: usize,
    limit: usize,
    first_growth: u64,
    next_growth: Option<u64>,
}

fn groups(bytes: usize) -> usize {
    assert!(bytes >= 256, "budget must be at least 256 bytes");
    1usize << (bytes / size_of::<[Line; ROWS]>()).ilog2()
}

impl AdaptiveCountMin {
    /// Fixed table using the largest power of two no greater than `bytes`.
    ///
    /// # Panics
    /// If the budget is below 256 bytes.
    pub fn with_budget(bytes: usize) -> Self {
        Self::growing(bytes, bytes, 1)
    }

    /// Start at `initial_bytes` and double at total weights `first_growth`,
    /// `4 * first_growth`, `16 * first_growth`, etc. Stop at `max_bytes`.
    /// Each budget rounds down to a power of two. Resizing temporarily
    /// holds both allocations. Growth preserves earlier collision errors.
    ///
    /// # Panics
    /// If the initial budget is below 256 bytes, exceeds the maximum, or
    /// the first growth threshold is zero.
    pub fn growing(initial_bytes: usize, max_bytes: usize, first_growth: u64) -> Self {
        assert!(initial_bytes <= max_bytes && first_growth > 0);
        let initial = groups(initial_bytes);
        let limit = groups(max_bytes);
        Self {
            table: vec![Default::default(); initial].into_boxed_slice(),
            hash_builder: DefaultBuildHasher::default(),
            total: 0,
            initial,
            limit,
            first_growth,
            next_growth: (initial < limit).then_some(first_growth),
        }
    }

    /// Bytes in the retained counter table, including the full-width counters.
    pub fn memory_bytes(&self) -> usize {
        size_of_val(&self.table[..])
    }

    /// Sum of the weights added since construction or the last clear.
    pub fn total_weight(&self) -> u64 {
        self.total
    }

    /// Remove all counts and reset the original table size and growth schedule.
    pub fn clear(&mut self) {
        if self.table.len() == self.initial {
            self.table.fill(Default::default());
        } else {
            self.table = vec![Default::default(); self.initial].into_boxed_slice();
        }
        self.total = 0;
        self.next_growth = (self.initial < self.limit).then_some(self.first_growth);
    }

    #[cold]
    fn grow(&mut self, total: u64) {
        let mut n = self.table.len();
        let mut threshold = self.next_growth;
        while n < self.limit && threshold.is_some_and(|t| t <= total) {
            n *= 2;
            threshold = threshold.and_then(|t| t.checked_mul(4));
        }
        // The new mask only adds high bits. Any key therefore lands on a
        // copy of its old line, even if a heavy update skipped several sizes.
        let mut larger = Vec::with_capacity(n);
        for _ in 0..n / self.table.len() {
            larger.extend_from_slice(&self.table);
        }
        self.table = larger.into_boxed_slice();
        self.next_growth = if n < self.limit { threshold } else { None };
    }

    #[inline]
    fn slots(&self, hash: u64) -> [(usize, usize); ROWS] {
        let step = (hash >> 32) as usize | 1;
        let mask = self.table.len() - 1;
        core::array::from_fn(|row| {
            let h = (hash as usize).wrapping_add(step.wrapping_mul(row));
            ((h / LANES) & mask, h % LANES)
        })
    }

    /// Add a nonnegative weight to a key.
    pub fn add<K: Hash + ?Sized>(&mut self, key: &K, weight: u64) {
        self.add_hash(mix64(hash_one(&self.hash_builder, key)), weight);
    }

    /// Add a nonnegative weight using a pre-mixed hash.
    pub fn add_hash(&mut self, hash: u64, weight: u64) {
        if weight == 0 {
            return;
        }
        let total = self.total.saturating_add(weight);
        if self.next_growth.is_some_and(|t| t <= total) {
            self.grow(total);
        }
        self.total = total;
        let slots = self.slots(hash);
        let target = self.minimum(slots).saturating_add(weight);
        for (row, (group, lane)) in slots.into_iter().enumerate() {
            self.table[group][row].raise(lane, target);
        }
    }

    #[inline]
    fn minimum(&self, slots: [(usize, usize); ROWS]) -> u64 {
        let mut min = u64::MAX;
        for (row, (group, lane)) in slots.into_iter().enumerate() {
            min = min.min(self.table[group][row].get(lane));
        }
        min
    }

    /// Estimate a key's cumulative weight.
    pub fn estimate<K: Hash + ?Sized>(&self, key: &K) -> u64 {
        self.estimate_hash(mix64(hash_one(&self.hash_builder, key)))
    }

    /// Estimate cumulative weight using the same pre-mixed hash as [`Self::add_hash`].
    pub fn estimate_hash(&self, hash: u64) -> u64 {
        self.minimum(self.slots(hash))
    }
}
