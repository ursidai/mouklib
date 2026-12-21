//! [`ElasticHashMap`]: Native Rust implementation of **Elastic Hashing** (Farach-Colton,
//! Krapivin & Kuszmaul, January 2025 — *"Optimal Bounds for Open Addressing Without Reordering"*).
//!
//! # The 2025 Breakthrough That Disproved Yao's Conjecture
//! For 40 years it was conjectured (Yao 1985) that any non-reordering open-addressing hash
//! table operating at load factor $1 - \delta$ requires $\Omega(\log \delta^{-1})$ amortized
//! expected probes per operation. Farach-Colton, Krapivin, and Kuszmaul disproved this with
//! **Elastic Hashing**, achieving:
//! - **$O(1)$ amortized expected probe complexity** AND **$O(\log \delta^{-1})$ worst-case
//!   expected probe complexity** — even at **95%–97% load factor**!
//! - **Zero element movement / reordering** after insertion (unlike Cuckoo / Robin Hood).
//! - **Tiny memory overhead:** Operates cleanly at **95% load** (vs 85.7% for F14 and 87.5%
//!   for SwissTable), saving memory on huge tables while keeping probe chains ultra-short.
//!
//! Each geometric sub-level $A_0, A_1, \dots, A_{L-1}$ pairs 1-byte hash tags (`ctrl`) with
//! flat `(K, V)` storage and tracks the exact maximum probe depth reached in that level so
//! unsuccessful lookups short-circuit immediately.

use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use core::mem::MaybeUninit;

use crate::amac::{AmacJob, DEFAULT_LANES, Step, run_amac_into};
use crate::hash::{DefaultBuildHasher, hash_one, mix64};
use crate::prefetch::prefetch_read_l1;

const CTRL_EMPTY: u8 = 0x00;
const CTRL_DELETED: u8 = 0x01;
const LEVEL_SEED_STEP: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
const fn make_tag(h: u64) -> u8 {
    ((h >> 57) as u8) | 0x80
}

struct ElasticLevel<K, V> {
    ctrl: Box<[u8]>,
    slots: Box<[MaybeUninit<(K, V)>]>,
    mask: usize,
    seed: u64,
    occupied: usize,
    used: usize, // occupied + tombstones
    max_probe_len: usize,
}

impl<K, V> ElasticLevel<K, V> {
    fn new(cap: usize, level_idx: usize) -> Self {
        debug_assert!(cap.is_power_of_two());
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(MaybeUninit::uninit());
        }
        Self {
            ctrl: vec![CTRL_EMPTY; cap].into_boxed_slice(),
            slots: slots.into_boxed_slice(),
            mask: cap - 1,
            seed: mix64((level_idx as u64 + 1).wrapping_mul(LEVEL_SEED_STEP)),
            occupied: 0,
            used: 0,
            max_probe_len: 0,
        }
    }

    #[inline(always)]
    fn cap(&self) -> usize {
        self.ctrl.len()
    }

    #[inline(always)]
    fn probe_params(&self, base_hash: u64) -> (usize, usize, u8) {
        let h = mix64(base_hash ^ self.seed);
        let start = (h as usize) & self.mask;
        let stride = (((h >> 32) as usize) << 1) | 1;
        (start, stride, make_tag(h))
    }

    #[inline(always)]
    fn free_fraction(&self) -> f64 {
        (self.cap() - self.used) as f64 / (self.cap() as f64)
    }
}

/// Statistics describing the multi-level elastic table distribution and probe bounds.
#[derive(Clone, Debug)]
pub struct ElasticStats {
    pub len: usize,
    pub total_slots: usize,
    pub load_factor: f64,
    pub num_levels: usize,
    pub max_probe_per_level: Vec<usize>,
}

/// Non-reordering open-addressing hash map implementing **Elastic Hashing (Jan 2025)** with
/// high-density 95%+ load factor support and built-in AMAC batch probing.
///
/// # Where It Shines
/// - **Memory-Constrained Hash Tables:** Operates smoothly at **95%–97% load factor** (where
///   SwissTable and F14 must resize at 85%–87.5%) with provable $O(1)$ amortized probes and
///   **zero element movement** after insertion.
///
/// # Example
/// ```
/// use mouklib::elastic::ElasticHashMap;
///
/// let mut map = ElasticHashMap::with_capacity_and_load(1_000, 0.95);
/// for i in 0..1_400u64 {
///     map.insert(i, i * 10);
/// }
/// assert_eq!(map.get(&42), Some(&420));
/// assert!(map.load_factor() > 0.90);
/// ```
pub struct ElasticHashMap<K, V, S = DefaultBuildHasher> {
    levels: Vec<ElasticLevel<K, V>>,
    len: usize,
    total_used: usize,
    total_slots: usize,
    max_load_factor: f64,
    hash_builder: S,
}

impl<K, V> ElasticHashMap<K, V, DefaultBuildHasher> {
    /// Create an empty `ElasticHashMap` with default **95% max load factor**.
    pub fn new() -> Self {
        Self::with_capacity_and_load(0, 0.95)
    }

    /// Create an `ElasticHashMap` pre-sized for `capacity` entries at **95% load factor**.
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_load(capacity, 0.95)
    }

    /// Create an `ElasticHashMap` pre-sized for `capacity` entries with custom `max_load_factor`
    /// (clamped to `0.50..=0.97`).
    pub fn with_capacity_and_load(capacity: usize, max_load_factor: f64) -> Self {
        Self::with_capacity_load_and_hasher(
            capacity,
            max_load_factor,
            DefaultBuildHasher::default(),
        )
    }
}

impl<K, V> Default for ElasticHashMap<K, V, DefaultBuildHasher> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, S> ElasticHashMap<K, V, S> {
    pub fn with_capacity_load_and_hasher(
        capacity: usize,
        max_load_factor: f64,
        hash_builder: S,
    ) -> Self {
        let max_load_factor = max_load_factor.clamp(0.50, 0.97);
        if capacity == 0 {
            return Self {
                levels: Vec::new(),
                len: 0,
                total_used: 0,
                total_slots: 0,
                max_load_factor,
                hash_builder,
            };
        }
        let min_slots = ((capacity as f64) / max_load_factor).ceil() as usize;
        let (levels, total_slots) = build_geometric_levels::<K, V>(min_slots);
        Self {
            levels,
            len: 0,
            total_used: 0,
            total_slots,
            max_load_factor,
            hash_builder,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn total_slots(&self) -> usize {
        self.total_slots
    }

    #[inline(always)]
    pub fn load_factor(&self) -> f64 {
        if self.total_slots == 0 {
            0.0
        } else {
            self.len as f64 / self.total_slots as f64
        }
    }

    pub fn stats(&self) -> ElasticStats {
        ElasticStats {
            len: self.len,
            total_slots: self.total_slots,
            load_factor: self.load_factor(),
            num_levels: self.levels.len(),
            max_probe_per_level: self.levels.iter().map(|l| l.max_probe_len).collect(),
        }
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> ElasticHashMap<K, V, S> {
    /// Look up `key` across the geometric elastic levels, short-circuiting each level at
    /// `max_probe_len` or on hitting `CTRL_EMPTY`.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.len == 0 {
            return None;
        }
        let base_h = hash_one(&self.hash_builder, key);
        for lvl in &self.levels {
            let max_p = lvl.max_probe_len;
            if max_p == 0 {
                continue;
            }
            let (mut idx, stride, tag) = lvl.probe_params(base_h);
            for _ in 0..max_p {
                // SAFETY: `idx <= lvl.mask < lvl.ctrl.len()`.
                let c = unsafe { *lvl.ctrl.get_unchecked(idx) };
                if c == tag {
                    // SAFETY: Tag has MSB set -> slot is initialized.
                    let kv = unsafe { lvl.slots.get_unchecked(idx).assume_init_ref() };
                    if kv.0.borrow() == key {
                        return Some(&kv.1);
                    }
                } else if c == CTRL_EMPTY {
                    break;
                }
                idx = idx.wrapping_add(stride) & lvl.mask;
            }
        }
        None
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Insert `(key, value)` using the non-greedy **Elastic Hashing** bounded probe budget
    /// (zero reordering of existing entries!).
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let max_allowed = ((self.total_slots as f64) * self.max_load_factor) as usize;
        if self.total_slots == 0 || self.total_used >= max_allowed {
            let target_slots = if self.total_slots == 0 {
                64
            } else {
                // Rehash in place if tombstones caused `total_used` growth while `len` is low,
                // otherwise double capacity.
                if self.len * 100 < self.total_slots * 70 {
                    self.total_slots
                } else {
                    self.total_slots * 2
                }
            };
            self.rehash(target_slots);
        }

        let base_h = hash_one(&self.hash_builder, &key);

        // 1. Check if key already exists in any level; if so, update in place.
        for lvl in &mut self.levels {
            let max_p = lvl.max_probe_len;
            if max_p == 0 {
                continue;
            }
            let (mut idx, stride, tag) = lvl.probe_params(base_h);
            for _ in 0..max_p {
                let c = unsafe { *lvl.ctrl.get_unchecked(idx) };
                if c == tag {
                    let kv = unsafe { lvl.slots.get_unchecked_mut(idx).assume_init_mut() };
                    if kv.0 == key {
                        return Some(core::mem::replace(&mut kv.1, value));
                    }
                } else if c == CTRL_EMPTY {
                    break;
                }
                idx = idx.wrapping_add(stride) & lvl.mask;
            }
        }

        // 2. Non-greedy Elastic Hashing placement!
        let delta = (1.0 - self.max_load_factor).max(0.01);
        let num_levels = self.levels.len();
        let mut chosen: Option<(usize, usize, usize, u8)> = None; // (lvl_i, slot, probe_len, tag)

        for i in 0..num_levels {
            let eps_i = self.levels[i].free_fraction();
            if self.levels[i].used >= self.levels[i].cap() {
                continue;
            }
            // Farach-Colton–Krapivin–Kuszmaul non-greedy elastic probe budget:
            // Spill early to level i+1 while level i+1 still has > 25% free slots!
            let budget = if i + 1 < num_levels
                && self.levels[i + 1].free_fraction() > 0.25
                && eps_i > delta * 0.5
            {
                let log_inv = (1.0 / eps_i.max(1e-6)).log2().max(1.0);
                ((3.0 * log_inv).ceil() as usize).min(self.levels[i].cap())
            } else {
                self.levels[i].cap()
            };

            let lvl = &self.levels[i];
            let (mut idx, stride, tag) = lvl.probe_params(base_h);
            for step in 0..budget {
                let c = unsafe { *lvl.ctrl.get_unchecked(idx) };
                if c == CTRL_EMPTY || c == CTRL_DELETED {
                    chosen = Some((i, idx, step + 1, tag));
                    break;
                }
                idx = idx.wrapping_add(stride) & lvl.mask;
            }
            if chosen.is_some() {
                break;
            }
        }

        // Fallback greedy pass if every early budget missed (guaranteed to succeed since
        // `total_used < total_slots`).
        if chosen.is_none() {
            for (i, lvl) in self.levels.iter().enumerate() {
                if lvl.used >= lvl.cap() {
                    continue;
                }
                let (mut idx, stride, tag) = lvl.probe_params(base_h);
                for step in 0..lvl.cap() {
                    let c = unsafe { *lvl.ctrl.get_unchecked(idx) };
                    if c == CTRL_EMPTY || c == CTRL_DELETED {
                        chosen = Some((i, idx, step + 1, tag));
                        break;
                    }
                    idx = idx.wrapping_add(stride) & lvl.mask;
                }
                if chosen.is_some() {
                    break;
                }
            }
        }

        let (lvl_i, slot_idx, probe_len, tag) =
            chosen.expect("ElasticHashMap capacity invariant guarantees an open slot");
        let lvl = &mut self.levels[lvl_i];
        let was_empty = lvl.ctrl[slot_idx] == CTRL_EMPTY;
        lvl.ctrl[slot_idx] = tag;
        lvl.slots[slot_idx].write((key, value));
        lvl.occupied += 1;
        if was_empty {
            lvl.used += 1;
            self.total_used += 1;
        }
        if probe_len > lvl.max_probe_len {
            lvl.max_probe_len = probe_len;
        }
        self.len += 1;
        None
    }

    /// Remove `key`, returning its value if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        if self.len == 0 {
            return None;
        }
        let base_h = hash_one(&self.hash_builder, key);
        for lvl in &mut self.levels {
            let max_p = lvl.max_probe_len;
            if max_p == 0 {
                continue;
            }
            let (mut idx, stride, tag) = lvl.probe_params(base_h);
            for _ in 0..max_p {
                let c = unsafe { *lvl.ctrl.get_unchecked(idx) };
                if c == tag {
                    let matches = unsafe { lvl.slots.get_unchecked(idx).assume_init_ref() }
                        .0
                        .borrow()
                        == key;
                    if matches {
                        lvl.ctrl[idx] = CTRL_DELETED;
                        lvl.occupied -= 1;
                        self.len -= 1;
                        // SAFETY: Slot was initialized and `ctrl` cleared to `CTRL_DELETED`.
                        let (_, v) = unsafe { lvl.slots.get_unchecked(idx).assume_init_read() };
                        return Some(v);
                    }
                } else if c == CTRL_EMPTY {
                    break;
                }
                idx = idx.wrapping_add(stride) & lvl.mask;
            }
        }
        None
    }

    /// AMAC latency-hidden batch lookup across the geometric levels.
    pub fn get_batch_into<'a, Q>(&'a self, keys: &[Q], out: &mut [Option<&'a V>])
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        if self.len == 0 {
            out.fill(None);
            return;
        }
        run_amac_into::<DEFAULT_LANES, _, _, _>(keys, out, |k| {
            let base_h = hash_one(&self.hash_builder, k);
            let mut job = ElasticProbeJob {
                levels: &self.levels,
                key: k,
                base_h,
                lvl_i: 0,
                idx: 0,
                stride: 0,
                tag: 0,
                step: 0,
                max_p: 0,
                primed: false,
            };
            job.init_level(0);
            job
        });
    }

    fn rehash(&mut self, min_slots: usize) {
        let (new_levels, new_total_slots) = build_geometric_levels::<K, V>(min_slots);
        let old_levels = core::mem::replace(&mut self.levels, new_levels);
        self.total_slots = new_total_slots;
        self.len = 0;
        self.total_used = 0;

        for lvl in old_levels {
            for (s, &c) in lvl.ctrl.iter().enumerate() {
                if (c & 0x80) != 0 {
                    // SAFETY: MSB set -> slot is live and initialized; `old_levels` won't drop it
                    // because `ElasticLevel` has no `Drop` impl (drop handled by `ElasticHashMap`).
                    let (k, v) = unsafe { lvl.slots.get_unchecked(s).assume_init_read() };
                    self.insert(k, v);
                }
            }
        }
    }
}

struct ElasticProbeJob<'a, 'q, K, V, Q: ?Sized> {
    levels: &'a [ElasticLevel<K, V>],
    key: &'q Q,
    base_h: u64,
    lvl_i: usize,
    idx: usize,
    stride: usize,
    tag: u8,
    step: usize,
    max_p: usize,
    primed: bool,
}

impl<K, V, Q: ?Sized> ElasticProbeJob<'_, '_, K, V, Q> {
    #[inline(always)]
    fn init_level(&mut self, mut start_lvl: usize) -> bool {
        while start_lvl < self.levels.len() && self.levels[start_lvl].max_probe_len == 0 {
            start_lvl += 1;
        }
        self.lvl_i = start_lvl;
        if start_lvl >= self.levels.len() {
            return false;
        }
        let lvl = &self.levels[start_lvl];
        let (idx, stride, tag) = lvl.probe_params(self.base_h);
        self.idx = idx;
        self.stride = stride;
        self.tag = tag;
        self.step = 0;
        self.max_p = lvl.max_probe_len;
        prefetch_read_l1(unsafe { lvl.ctrl.as_ptr().add(idx) });
        prefetch_read_l1(unsafe { lvl.slots.as_ptr().add(idx) });
        true
    }
}

impl<'a, K, V, Q> AmacJob for ElasticProbeJob<'a, '_, K, V, Q>
where
    K: Borrow<Q>,
    Q: Eq + ?Sized,
{
    type Output = Option<&'a V>;

    #[inline(always)]
    fn step(&mut self) -> Step<Self::Output> {
        if self.lvl_i >= self.levels.len() {
            return Step::Done(None);
        }
        if !self.primed {
            self.primed = true;
            return Step::Pending;
        }
        let lvl = unsafe { self.levels.get_unchecked(self.lvl_i) };
        let c = unsafe { *lvl.ctrl.get_unchecked(self.idx) };
        if c == self.tag {
            let kv = unsafe { lvl.slots.get_unchecked(self.idx).assume_init_ref() };
            if kv.0.borrow() == self.key {
                return Step::Done(Some(&kv.1));
            }
        }
        self.step += 1;
        if c == CTRL_EMPTY || self.step >= self.max_p {
            if self.init_level(self.lvl_i + 1) {
                return Step::Pending;
            }
            return Step::Done(None);
        }
        self.idx = self.idx.wrapping_add(self.stride) & lvl.mask;
        prefetch_read_l1(unsafe { lvl.ctrl.as_ptr().add(self.idx) });
        prefetch_read_l1(unsafe { lvl.slots.as_ptr().add(self.idx) });
        Step::Pending
    }
}

impl<K, V, S> Drop for ElasticHashMap<K, V, S> {
    fn drop(&mut self) {
        if !core::mem::needs_drop::<(K, V)>() || self.len == 0 {
            return;
        }
        for lvl in &mut self.levels {
            for (s, &c) in lvl.ctrl.iter().enumerate() {
                if (c & 0x80) != 0 {
                    // SAFETY: MSB set -> slot is live & initialized.
                    unsafe { lvl.slots.get_unchecked_mut(s).assume_init_drop() };
                }
            }
        }
    }
}

/// Partition `min_slots` into geometrically halving power-of-2 sub-tables $A_0, A_1, \dots, A_{L-1}$.
fn build_geometric_levels<K, V>(min_slots: usize) -> (Vec<ElasticLevel<K, V>>, usize) {
    let min_slots = min_slots.max(32);
    // Start A_0 at roughly half of total capacity rounded to a power of 2.
    let mut cap = min_slots.div_ceil(2).next_power_of_two().max(16);
    let mut levels = Vec::new();
    let mut total = 0usize;
    let mut idx = 0usize;

    while total < min_slots || levels.len() < 2 {
        levels.push(ElasticLevel::new(cap, idx));
        total += cap;
        idx += 1;
        if cap > 16 {
            cap >>= 1;
        } else if total >= min_slots {
            break;
        }
    }
    (levels, total)
}
