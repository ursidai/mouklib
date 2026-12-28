//! High-performance evicting caches backed by [`F14ValueMap`] and flat contiguous slab arenas:
//!
//! 1. [`SieveCache`] & [`WeightedSieveCache`] (Zhang et al., NSDI 2024): Lazy-promotion SIEVE
//!    eviction where hits take **`&self`** and flip a single relaxed [`AtomicBool`] (zero linked-list
//!    relinking, zero per-entry heap allocations, `Send + Sync`).
//! 2. [`S3FifoCache`] & [`WeightedS3FifoCache`] (Yang et al., ACM SOSP 2023): Scan-resistant
//!    3-queue Small/Main/Ghost FIFO with relaxed [`AtomicU8`] 2-bit frequency counters (`Send + Sync`,
//!    protects hot working sets from sequential exploration/compaction scans).
//! 3. [`KangarooCache`] (McAllister et al., ACM SOSP 2021): In-memory KLog+KSet
//!    model with hash-indexed KLog lookup and coalesced threshold admission.
//!
//! # Why SIEVE & S3-FIFO over `folly::EvictingCacheMap` (LRU)?
//! Classic LRU caches unlink and re-insert a doubly-linked list node on **every single cache hit**,
//! requiring `&mut self`, 4 pointer writes, and per-node heap allocations, while remaining vulnerable
//! to sequential scans wiping out the hot set.

use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use core::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::collections::VecDeque;

use crate::f14::{F14Set, F14ValueMap};
use crate::hash::{DefaultBuildHasher, hash_one};

const SENTINEL: u32 = u32::MAX;

#[inline]
#[allow(deprecated)] // try_update is newer than Rust 1.89.
fn record_frequency(freq: &AtomicU8) {
    let _ = freq.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |f| {
        (f < 3).then(|| f + 1)
    });
}

// ============================================================================
// 1. SieveCache (NSDI 2024 — Count-Bounded, Sync)
// ============================================================================

struct Slot<K, V> {
    entry: Option<(K, V)>,
    prev: u32,
    next: u32,
    visited: AtomicBool,
}

/// High-throughput, zero-per-entry-allocation, `Sync` SIEVE evicting cache (NSDI 2024).
///
/// # Where It Shines
/// - **Read-Heavy / Skewed Web & Storage Caches:** Cache hits via [`SieveCache::get`] take only
///   `&self` and set a single relaxed [`AtomicBool`] visited bit without relinking entries.
///   Readers can share the cache under `RwLock::read`.
/// - **Predictable Latency:** Flat pre-sized `Vec` slab eliminates per-entry heap allocations.
///
/// # Example
/// ```
/// use mouklib::cache::SieveCache;
///
/// let mut cache = SieveCache::new(2);
/// cache.insert("k1", 100);
/// cache.insert("k2", 200);
/// assert_eq!(cache.get(&"k1"), Some(&100)); // Immutable `&self` hit marks k1 visited!
/// cache.insert("k3", 300);                  // Evicts unvisited "k2", keeping hot "k1"
/// assert_eq!(cache.peek(&"k2"), None);
/// assert_eq!(cache.peek(&"k1"), Some(&100));
/// ```
pub struct SieveCache<K, V, S = DefaultBuildHasher> {
    index: F14ValueMap<K, u32, S>,
    slots: Vec<Slot<K, V>>,
    free_list: Vec<u32>,
    capacity: usize,
    head: u32,
    tail: u32,
    hand: u32,
}

impl<K: Eq + Hash + Clone, V> SieveCache<K, V, DefaultBuildHasher> {
    /// Create a SIEVE cache holding at most `capacity` entries (`capacity >= 1`).
    pub fn new(capacity: usize) -> Self {
        Self::with_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K: Eq + Hash + Clone, V, S: BuildHasher> SieveCache<K, V, S> {
    /// Create a SIEVE cache with a custom `BuildHasher`.
    pub fn with_hasher(capacity: usize, hash_builder: S) -> Self {
        assert!(capacity > 0, "SieveCache capacity must be >= 1");
        assert!(
            capacity < SENTINEL as usize,
            "SieveCache capacity must be < u32::MAX"
        );
        Self {
            index: F14ValueMap::with_capacity_and_hasher(capacity, hash_builder),
            slots: Vec::with_capacity(capacity),
            free_list: Vec::new(),
            capacity,
            head: SENTINEL,
            tail: SENTINEL,
            hand: SENTINEL,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Look up `key` using only a shared reference `&self`!
    /// On hit, marks the entry's `visited` bit in $O(1)$ without mutating list links.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        // SAFETY: `slot_idx` stored in `index` is always `< self.slots.len()`.
        let slot = unsafe { self.slots.get_unchecked(slot_idx as usize) };
        if !slot.visited.load(Ordering::Relaxed) {
            slot.visited.store(true, Ordering::Relaxed);
        }
        slot.entry.as_ref().map(|(_, v)| v)
    }

    /// Look up `key` without modifying its `visited` bit.
    #[inline]
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        // SAFETY: `slot_idx` is valid.
        unsafe { self.slots.get_unchecked(slot_idx as usize) }
            .entry
            .as_ref()
            .map(|(_, v)| v)
    }

    /// Look up a mutable reference to `key`'s value and mark it visited.
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        let slot = &mut self.slots[slot_idx as usize];
        *slot.visited.get_mut() = true;
        slot.entry.as_mut().map(|(_, v)| v)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.index.contains_key(key)
    }

    /// Insert `(key, value)` into the cache.
    ///
    /// - If `key` already exists, updates its value in place, marks it visited, and returns
    ///   `Some(old_value)`.
    /// - If the cache is full, evicts one victim via the SIEVE hand sweep and returns `None`.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        self.insert_with_evict(key, value, |_, _| {})
    }

    /// Insert `(key, value)`, invoking `on_evict(evicted_key, evicted_value)` if a victim
    /// was evicted to make room.
    pub fn insert_with_evict<F>(&mut self, key: K, value: V, mut on_evict: F) -> Option<V>
    where
        F: FnMut(K, V),
    {
        if let Some(&slot_idx) = self.index.get(&key) {
            let slot = &mut self.slots[slot_idx as usize];
            *slot.visited.get_mut() = true;
            let (_, v) = slot.entry.as_mut().expect("occupied slot has entry");
            return Some(core::mem::replace(v, value));
        }

        let slot_idx = if self.len() >= self.capacity {
            self.evict_one(&mut on_evict)
        } else if let Some(free_idx) = self.free_list.pop() {
            free_idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Slot {
                entry: None,
                prev: SENTINEL,
                next: SENTINEL,
                visited: AtomicBool::new(false),
            });
            idx
        };

        self.index.insert(key.clone(), slot_idx);
        let slot = &mut self.slots[slot_idx as usize];
        slot.entry = Some((key, value));
        *slot.visited.get_mut() = false;
        self.link_front(slot_idx);
        None
    }

    /// Explicitly remove `key` from the cache, returning its value if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let slot_idx = self.index.remove(key)?;
        if self.hand == slot_idx {
            self.hand = self.slots[slot_idx as usize].prev;
        }
        self.unlink(slot_idx);
        let (_, v) = self.slots[slot_idx as usize]
            .entry
            .take()
            .expect("indexed slot must hold entry");
        *self.slots[slot_idx as usize].visited.get_mut() = false;
        self.free_list.push(slot_idx);
        Some(v)
    }

    /// Clear all cached entries while keeping slab capacity allocated.
    pub fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.free_list.clear();
        self.head = SENTINEL;
        self.tail = SENTINEL;
        self.hand = SENTINEL;
    }

    /// SIEVE eviction sweep: scan backwards from `hand` (wrapping to `tail`), clearing
    /// `visited` bits until an unvisited victim is found, unlink it, remove it from `index`,
    /// and return its reusable slab slot index.
    #[inline]
    fn evict_one<F: FnMut(K, V)>(&mut self, on_evict: &mut F) -> u32 {
        let mut cursor = if self.hand != SENTINEL {
            self.hand
        } else {
            self.tail
        };
        debug_assert_ne!(cursor, SENTINEL);

        loop {
            let slot = &mut self.slots[cursor as usize];
            if !*slot.visited.get_mut() {
                break;
            }
            *slot.visited.get_mut() = false;
            cursor = if slot.prev != SENTINEL {
                slot.prev
            } else {
                self.tail
            };
        }

        let next_hand = self.slots[cursor as usize].prev;
        self.hand = next_hand;
        self.unlink(cursor);

        let (evicted_k, evicted_v) = self.slots[cursor as usize]
            .entry
            .take()
            .expect("evicted slot must hold entry");
        let removed = self.index.remove(&evicted_k);
        debug_assert_eq!(removed, Some(cursor));
        on_evict(evicted_k, evicted_v);
        cursor
    }

    #[inline(always)]
    fn link_front(&mut self, idx: u32) {
        let old_head = self.head;
        let slot = &mut self.slots[idx as usize];
        slot.prev = SENTINEL;
        slot.next = old_head;
        if old_head != SENTINEL {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline(always)]
    fn unlink(&mut self, idx: u32) {
        let prev = self.slots[idx as usize].prev;
        let next = self.slots[idx as usize].next;
        if prev != SENTINEL {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SENTINEL {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].prev = SENTINEL;
        self.slots[idx as usize].next = SENTINEL;
    }
}

// ============================================================================
// 2. WeightedSieveCache (Byte/Weight-Bounded SIEVE, Sync)
// ============================================================================

struct WeightedSlot<K, V> {
    entry: Option<(K, V)>,
    weight: usize,
    prev: u32,
    next: u32,
    visited: AtomicBool,
}

/// Byte/weight-bounded, zero-per-entry-allocation, `Sync` **SIEVE** evicting cache (NSDI 2024).
///
/// # Where It Shines
/// - **Byte-Budgeted RAM Caches (Encoded Chunks, Decoded Columns, Buffers):** Enforces a strict
///   `max_weight` budget across variable-sized values while keeping SIEVE's immutable `&self` hit
///   path and zero-relink performance.
/// - **Eviction Callbacks:** [`WeightedSieveCache::insert_with_evict`] notifies callers of every
///   evicted `(key, value, weight)` so secondary indexes stay cleanly in sync.
///
/// # Example
/// ```
/// use mouklib::cache::WeightedSieveCache;
///
/// let mut cache = WeightedSieveCache::new(100);
/// cache.insert("a", vec![1u8; 60], 60);
/// cache.insert("b", vec![2u8; 40], 40);
/// assert_eq!(cache.get(&"a").map(Vec::len), Some(60));
/// cache.insert("c", vec![3u8; 40], 40); // Evicts unvisited "b", keeping hot "a"
/// assert_eq!(cache.peek(&"b"), None);
/// assert_eq!(cache.peek(&"a").map(Vec::len), Some(60));
/// assert_eq!(cache.weight(), 100);
/// ```
pub struct WeightedSieveCache<K, V, S = DefaultBuildHasher> {
    index: F14ValueMap<K, u32, S>,
    slots: Vec<WeightedSlot<K, V>>,
    free_list: Vec<u32>,
    total_weight: usize,
    max_weight: usize,
    head: u32,
    tail: u32,
    hand: u32,
}

impl<K: Eq + Hash + Clone, V> WeightedSieveCache<K, V, DefaultBuildHasher> {
    /// Create a byte/weight-bounded SIEVE cache holding at most `max_weight` total weight.
    pub fn new(max_weight: usize) -> Self {
        Self::with_hasher(max_weight, DefaultBuildHasher::default())
    }
}

impl<K: Eq + Hash + Clone, V, S: BuildHasher> WeightedSieveCache<K, V, S> {
    /// Create a weight-bounded SIEVE cache with a custom `BuildHasher`.
    pub fn with_hasher(max_weight: usize, hash_builder: S) -> Self {
        Self {
            index: F14ValueMap::with_hasher(hash_builder),
            slots: Vec::new(),
            free_list: Vec::new(),
            total_weight: 0,
            max_weight,
            head: SENTINEL,
            tail: SENTINEL,
            hand: SENTINEL,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline(always)]
    pub const fn weight(&self) -> usize {
        self.total_weight
    }

    #[inline(always)]
    pub const fn max_weight(&self) -> usize {
        self.max_weight
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.index.contains_key(key)
    }

    /// Look up `key` with `&self` and mark it visited via a relaxed atomic store.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        let slot = unsafe { self.slots.get_unchecked(slot_idx as usize) };
        if !slot.visited.load(Ordering::Relaxed) {
            slot.visited.store(true, Ordering::Relaxed);
        }
        slot.entry.as_ref().map(|(_, v)| v)
    }

    /// Look up `key` without modifying its visited bit.
    #[inline]
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        unsafe { self.slots.get_unchecked(slot_idx as usize) }
            .entry
            .as_ref()
            .map(|(_, v)| v)
    }

    /// Mutable lookup marking `key` visited.
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        let slot = &mut self.slots[slot_idx as usize];
        *slot.visited.get_mut() = true;
        slot.entry.as_mut().map(|(_, v)| v)
    }

    /// Return the stored weight of `key` if present.
    #[inline]
    pub fn entry_weight<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &slot_idx = self.index.get(key)?;
        Some(self.slots[slot_idx as usize].weight)
    }

    /// Insert or update `(key, value)` with weight `weight`.
    ///
    /// Entries with `weight > max_weight` are not inserted (if `key` already existed, it is
    /// removed and returned).
    pub fn insert(&mut self, key: K, value: V, weight: usize) -> Option<V> {
        self.insert_with_evict(key, value, weight, |_, _, _| {})
    }

    /// Insert or update `(key, value, weight)`, invoking `on_evict(k, v, w)` for each victim
    /// evicted to keep `weight() <= max_weight()`.
    pub fn insert_with_evict<F>(
        &mut self,
        key: K,
        value: V,
        weight: usize,
        mut on_evict: F,
    ) -> Option<V>
    where
        F: FnMut(K, V, usize),
    {
        if self.max_weight == 0 || weight > self.max_weight {
            return self.remove(&key);
        }

        if let Some(&slot_idx) = self.index.get(&key) {
            let old_w = self.slots[slot_idx as usize].weight;
            while self.total_weight - old_w > self.max_weight - weight {
                self.evict_one(Some(slot_idx), &mut on_evict);
            }
            let slot = &mut self.slots[slot_idx as usize];
            *slot.visited.get_mut() = true;
            slot.weight = weight;
            self.total_weight = self.total_weight - old_w + weight;
            let (_, v) = slot.entry.as_mut().expect("occupied slot has entry");
            return Some(core::mem::replace(v, value));
        }

        while self.total_weight > self.max_weight - weight {
            self.evict_one(None, &mut on_evict);
        }

        let slot_idx = if let Some(free_idx) = self.free_list.pop() {
            free_idx
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(WeightedSlot {
                entry: None,
                weight: 0,
                prev: SENTINEL,
                next: SENTINEL,
                visited: AtomicBool::new(false),
            });
            idx
        };

        self.index.insert(key.clone(), slot_idx);
        let slot = &mut self.slots[slot_idx as usize];
        slot.entry = Some((key, value));
        slot.weight = weight;
        *slot.visited.get_mut() = false;
        self.total_weight += weight;
        self.link_front(slot_idx);
        None
    }

    /// Explicitly remove `key` from the cache.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let slot_idx = self.index.remove(key)?;
        if self.hand == slot_idx {
            self.hand = self.slots[slot_idx as usize].prev;
        }
        self.unlink(slot_idx);
        let slot = &mut self.slots[slot_idx as usize];
        let (_, v) = slot.entry.take().expect("indexed slot must hold entry");
        self.total_weight -= slot.weight;
        slot.weight = 0;
        *slot.visited.get_mut() = false;
        self.free_list.push(slot_idx);
        Some(v)
    }

    pub fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.free_list.clear();
        self.total_weight = 0;
        self.head = SENTINEL;
        self.tail = SENTINEL;
        self.hand = SENTINEL;
    }

    fn evict_one<F: FnMut(K, V, usize)>(&mut self, protected: Option<u32>, on_evict: &mut F) {
        let mut cursor = if self.hand != SENTINEL {
            self.hand
        } else {
            self.tail
        };
        debug_assert_ne!(cursor, SENTINEL);

        loop {
            let slot = &mut self.slots[cursor as usize];
            if Some(cursor) != protected && !*slot.visited.get_mut() {
                break;
            }
            if Some(cursor) != protected {
                *slot.visited.get_mut() = false;
            }
            cursor = if slot.prev != SENTINEL {
                slot.prev
            } else {
                self.tail
            };
        }

        let next_hand = self.slots[cursor as usize].prev;
        self.hand = next_hand;
        self.unlink(cursor);

        let slot = &mut self.slots[cursor as usize];
        let (evicted_k, evicted_v) = slot.entry.take().expect("evicted slot must hold entry");
        let w = slot.weight;
        slot.weight = 0;
        self.total_weight -= w;
        let removed = self.index.remove(&evicted_k);
        debug_assert_eq!(removed, Some(cursor));
        self.free_list.push(cursor);
        on_evict(evicted_k, evicted_v, w);
    }

    #[inline(always)]
    fn link_front(&mut self, idx: u32) {
        let old_head = self.head;
        let slot = &mut self.slots[idx as usize];
        slot.prev = SENTINEL;
        slot.next = old_head;
        if old_head != SENTINEL {
            self.slots[old_head as usize].prev = idx;
        } else {
            self.tail = idx;
        }
        self.head = idx;
    }

    #[inline(always)]
    fn unlink(&mut self, idx: u32) {
        let prev = self.slots[idx as usize].prev;
        let next = self.slots[idx as usize].next;
        if prev != SENTINEL {
            self.slots[prev as usize].next = next;
        } else {
            self.head = next;
        }
        if next != SENTINEL {
            self.slots[next as usize].prev = prev;
        } else {
            self.tail = prev;
        }
        self.slots[idx as usize].prev = SENTINEL;
        self.slots[idx as usize].next = SENTINEL;
    }
}

// ============================================================================
// 3. S3FifoCache (Yang et al., SOSP 2023 — 3-Queue Scan-Resistant FIFO, Sync)
// ============================================================================

struct S3Slot<K, V> {
    entry: Option<(K, V)>,
    key_hash: u64,
    generation: u32,
    freq: AtomicU8,
    in_main: bool,
}

/// Scan-resistant, `Sync` 3-queue **S3-FIFO** evicting cache (Yang et al., ACM SOSP 2023)
/// backed by [`F14ValueMap`] and a flat generation-stamped slab.
///
/// # Algorithm
/// Uses a **Small FIFO** (10% eviction target; can borrow unused space) and a **Main FIFO**
/// (~90%), plus a **Ghost FIFO** storing 64-bit hashes of cold entries evicted from Small:
/// - New inserts enter **Small** (unless they hit **Ghost**, in which case they jump
///   straight to **Main**).
/// - Cache hits via [`S3FifoCache::get`] take immutable `&self` and saturating-increment a
///   relaxed 2-bit [`AtomicU8`] frequency counter (`0..=3`, zero queue mutation!).
/// - At eviction, a single hit qualifies a Small entry for promotion to Main.
///
/// # Where It Shines
/// - **Scan-Heavy Storage Block & Object Caches:** Small absorbs new scan entries
///   while Main holds promoted entries.
///
/// # Example
/// ```
/// use mouklib::cache::S3FifoCache;
///
/// let mut cache = S3FifoCache::new(10);
/// cache.insert(0, 42);
/// assert_eq!(cache.get(&0), Some(&42)); // eligible for promotion
/// for i in 1..=20 {
///     cache.insert(i, i);
/// }
/// assert_eq!(cache.peek(&0), Some(&42));
/// ```
pub struct S3FifoCache<K, V, S = DefaultBuildHasher> {
    index: F14ValueMap<K, u32, S>,
    hash_builder: S,
    slots: Vec<S3Slot<K, V>>,
    free_list: Vec<u32>,
    small: VecDeque<(u32, u32)>,
    main: VecDeque<(u32, u32)>,
    ghost_queue: VecDeque<u64>,
    ghost_set: F14Set<u64>,
    capacity: usize,
    small_cap: usize,
    main_cap: usize,
    main_len: usize,
    ghost_cap: usize,
}

impl<K: Eq + Hash + Clone, V> S3FifoCache<K, V, DefaultBuildHasher> {
    pub fn new(capacity: usize) -> Self {
        Self::with_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K: Eq + Hash + Clone, V, S: BuildHasher + Clone> S3FifoCache<K, V, S> {
    pub fn with_hasher(capacity: usize, hash_builder: S) -> Self {
        let cap = capacity.max(1);
        let small_cap = (cap / 10).max(1);
        let main_cap = cap.saturating_sub(small_cap);
        let ghost_cap = main_cap.max(1);
        Self {
            index: F14ValueMap::with_capacity_and_hasher(cap, hash_builder.clone()),
            hash_builder,
            slots: Vec::with_capacity(cap),
            free_list: Vec::new(),
            small: VecDeque::with_capacity(small_cap + 1),
            main: VecDeque::with_capacity(main_cap + 1),
            ghost_queue: VecDeque::with_capacity(ghost_cap + 1),
            ghost_set: F14Set::with_capacity(ghost_cap),
            capacity: cap,
            small_cap,
            main_cap,
            main_len: 0,
            ghost_cap,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline(always)]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.index.contains_key(key)
    }

    /// Look up `key` with immutable `&self` — saturating-increments 2-bit frequency (`0..=3`)
    /// with zero queue relinking!
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        let slot = unsafe { self.slots.get_unchecked(idx as usize) };
        record_frequency(&slot.freq);
        slot.entry.as_ref().map(|(_, v)| v)
    }

    /// Mutable lookup incrementing 2-bit frequency.
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        let slot = &mut self.slots[idx as usize];
        let f = slot.freq.get_mut();
        if *f < 3 {
            *f += 1;
        }
        slot.entry.as_mut().map(|(_, v)| v)
    }

    /// Peek without updating frequency.
    #[inline]
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        self.slots[idx as usize].entry.as_ref().map(|(_, v)| v)
    }

    /// Insert or update `(key, value)`. Returns the previous value if `key` was already cached.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if let Some(&idx) = self.index.get(&key) {
            let slot = &mut self.slots[idx as usize];
            let f = slot.freq.get_mut();
            if *f < 3 {
                *f += 1;
            }
            if let Some((_, v)) = slot.entry.as_mut() {
                return Some(core::mem::replace(v, value));
            }
        }

        while self.index.len() >= self.capacity {
            self.evict_one();
        }

        let key_hash = hash_one(&self.hash_builder, &key);
        let in_ghost = self.ghost_set.remove(&key_hash);
        let go_main = in_ghost && self.main_cap > 0;

        let (idx, generation) = self.alloc_slot(key.clone(), value, key_hash, go_main);
        self.index.insert(key, idx);
        if go_main {
            self.main.push_back((idx, generation));
            self.main_len += 1;
            while self.main_len > self.main_cap {
                self.evict_main();
            }
        } else {
            self.small.push_back((idx, generation));
        }
        None
    }

    /// Remove `key` if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.index.remove(key)?;
        let slot = &mut self.slots[idx as usize];
        let (_, val) = slot.entry.take()?;
        if slot.in_main {
            self.main_len -= 1;
        }
        slot.generation = slot.generation.wrapping_add(1);
        *slot.freq.get_mut() = 0;
        // Generation bump ensures any stale `(idx, old_gen)` in Small/Main is skipped safely.
        self.free_list.push(idx);
        compact_queues(&mut self.small, &mut self.main, self.slots.len(), |i| {
            self.slots[i].generation
        });
        Some(val)
    }

    pub fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.free_list.clear();
        self.small.clear();
        self.main.clear();
        self.main_len = 0;
        self.ghost_queue.clear();
        self.ghost_set.clear();
    }

    fn alloc_slot(&mut self, key: K, value: V, key_hash: u64, in_main: bool) -> (u32, u32) {
        if let Some(idx) = self.free_list.pop() {
            let s = &mut self.slots[idx as usize];
            s.entry = Some((key, value));
            s.key_hash = key_hash;
            *s.freq.get_mut() = 0;
            s.in_main = in_main;
            (idx, s.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(S3Slot {
                entry: Some((key, value)),
                key_hash,
                generation: 0,
                freq: AtomicU8::new(0),
                in_main,
            });
            (idx, 0)
        }
    }

    fn record_ghost(&mut self, key_hash: u64) {
        if self.ghost_set.insert(key_hash) {
            self.ghost_queue.push_back(key_hash);
            while self.ghost_queue.len() > self.ghost_cap {
                if let Some(old) = self.ghost_queue.pop_front() {
                    self.ghost_set.remove(&old);
                }
            }
        }
    }

    fn evict_one(&mut self) {
        if self.index.len() - self.main_len >= self.small_cap || self.main_len == 0 {
            if !self.evict_small() {
                self.evict_main();
            }
        } else {
            self.evict_main();
        }
    }

    /// Evict from Small FIFO. Returns `true` if a live slot was freed.
    fn evict_small(&mut self) -> bool {
        while let Some((idx, generation)) = self.small.pop_front() {
            let slot = &mut self.slots[idx as usize];
            if slot.generation != generation || slot.entry.is_none() || slot.in_main {
                continue;
            }
            if *slot.freq.get_mut() > 0 && self.main_cap > 0 {
                *slot.freq.get_mut() = 0;
                slot.in_main = true;
                self.main.push_back((idx, generation));
                self.main_len += 1;
                if self.main_len > self.main_cap {
                    self.evict_main();
                    return true;
                }
            } else {
                let kh = slot.key_hash;
                if let Some((k, _)) = slot.entry.take() {
                    slot.generation = slot.generation.wrapping_add(1);
                    self.index.remove(&k);
                    self.free_list.push(idx);
                    self.record_ghost(kh);
                    return true;
                }
            }
        }
        false
    }

    fn evict_main(&mut self) {
        while let Some((idx, generation)) = self.main.pop_front() {
            let slot = &mut self.slots[idx as usize];
            if slot.generation != generation || slot.entry.is_none() || !slot.in_main {
                continue;
            }
            let f = slot.freq.get_mut();
            if *f > 0 {
                *f -= 1;
                self.main.push_back((idx, generation));
            } else if let Some((k, _)) = slot.entry.take() {
                self.main_len -= 1;
                slot.generation = slot.generation.wrapping_add(1);
                self.index.remove(&k);
                self.free_list.push(idx);
                return;
            }
        }
    }
}

// ============================================================================
// 4. WeightedS3FifoCache (Byte/Weight-Bounded S3-FIFO, Sync)
// ============================================================================

struct WeightedS3Slot<K, V> {
    entry: Option<(K, V)>,
    weight: usize,
    key_hash: u64,
    generation: u32,
    freq: AtomicU8,
    in_main: bool,
}

/// Byte/weight-bounded, scan-resistant, `Sync` **S3-FIFO** evicting cache (ACM SOSP 2023).
///
/// # Where It Shines
/// - **Large Byte-Budgeted Storage, Column & Template Caches:** Enforces a strict byte ceiling
///   (`max_weight`) across variable-sized values. Small targets 10% at eviction and can
///   borrow unused space. One hit qualifies an entry for promotion to Main.
/// - **Zero Queue Allocation on Hits:** [`WeightedS3FifoCache::get`] takes `&self` and increments
///   a relaxed 2-bit [`AtomicU8`] frequency counter (`Send + Sync`).
/// - **Eviction Callbacks:** [`WeightedS3FifoCache::insert_with_evict`] reports every evicted
///   `(key, value, weight)` so auxiliary indexes and telemetry counters remain exact.
///
/// # Example
/// ```
/// use mouklib::cache::WeightedS3FifoCache;
///
/// let mut cache = WeightedS3FifoCache::new(1_000);
/// cache.insert(0, vec![1u8; 100], 100);
/// assert!(cache.get(&0).is_some());
/// for i in 1..=50u64 {
///     cache.insert(i, vec![0u8; 80], 80);
/// }
/// assert!(cache.peek(&0).is_some());
/// assert!(cache.weight() <= 1_000);
/// ```
pub struct WeightedS3FifoCache<K, V, S = DefaultBuildHasher> {
    index: F14ValueMap<K, u32, S>,
    hash_builder: S,
    slots: Vec<WeightedS3Slot<K, V>>,
    free_list: Vec<u32>,
    small: VecDeque<(u32, u32)>,
    main: VecDeque<(u32, u32)>,
    ghost_queue: VecDeque<u64>,
    ghost_set: F14Set<u64>,
    small_weight: usize,
    main_weight: usize,
    total_weight: usize,
    max_weight: usize,
    small_max: usize,
    main_max: usize,
}

impl<K: Eq + Hash + Clone, V> WeightedS3FifoCache<K, V, DefaultBuildHasher> {
    /// Create a byte/weight-bounded S3-FIFO cache holding at most `max_weight` total weight.
    pub fn new(max_weight: usize) -> Self {
        Self::with_hasher(max_weight, DefaultBuildHasher::default())
    }
}

impl<K: Eq + Hash + Clone, V, S: BuildHasher + Clone> WeightedS3FifoCache<K, V, S> {
    /// Create a weight-bounded S3-FIFO cache with a custom `BuildHasher`.
    pub fn with_hasher(max_weight: usize, hash_builder: S) -> Self {
        let small_max = if max_weight == 0 {
            0
        } else {
            (max_weight / 10).max(1)
        };
        let main_max = max_weight.saturating_sub(small_max);
        Self {
            index: F14ValueMap::with_hasher(hash_builder.clone()),
            hash_builder,
            slots: Vec::new(),
            free_list: Vec::new(),
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost_queue: VecDeque::new(),
            ghost_set: F14Set::new(),
            small_weight: 0,
            main_weight: 0,
            total_weight: 0,
            max_weight,
            small_max,
            main_max,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.index.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    #[inline(always)]
    pub const fn weight(&self) -> usize {
        self.total_weight
    }

    #[inline(always)]
    pub const fn max_weight(&self) -> usize {
        self.max_weight
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.index.contains_key(key)
    }

    /// Look up `key` with immutable `&self` — saturating-increments 2-bit frequency (`0..=3`).
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        let slot = unsafe { self.slots.get_unchecked(idx as usize) };
        record_frequency(&slot.freq);
        slot.entry.as_ref().map(|(_, v)| v)
    }

    /// Mutable lookup incrementing 2-bit frequency.
    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        let slot = &mut self.slots[idx as usize];
        let f = slot.freq.get_mut();
        if *f < 3 {
            *f += 1;
        }
        slot.entry.as_mut().map(|(_, v)| v)
    }

    /// Peek without updating frequency.
    #[inline]
    pub fn peek<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        self.slots[idx as usize].entry.as_ref().map(|(_, v)| v)
    }

    /// Return the stored weight of `key` if present.
    #[inline]
    pub fn entry_weight<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &idx = self.index.get(key)?;
        Some(self.slots[idx as usize].weight)
    }

    /// Insert or update `(key, value)` with byte/unit weight `weight`.
    ///
    /// Entries with `weight > max_weight` are not stored (if `key` already existed, it is
    /// removed and returned).
    pub fn insert(&mut self, key: K, value: V, weight: usize) -> Option<V> {
        self.insert_with_evict(key, value, weight, |_, _, _| {})
    }

    /// Insert or update `(key, value, weight)`, calling `on_evict(k, v, w)` for each evicted
    /// victim.
    pub fn insert_with_evict<F>(
        &mut self,
        key: K,
        value: V,
        weight: usize,
        mut on_evict: F,
    ) -> Option<V>
    where
        F: FnMut(K, V, usize),
    {
        if self.max_weight == 0 || weight > self.max_weight {
            return self.remove(&key);
        }

        if let Some(&idx) = self.index.get(&key) {
            let old_w = self.slots[idx as usize].weight;
            while self.total_weight - old_w > self.max_weight - weight {
                assert!(self.evict_one(Some(idx), &mut on_evict));
            }
            let slot = &mut self.slots[idx as usize];
            let f = slot.freq.get_mut();
            if *f < 3 {
                *f += 1;
            }
            slot.weight = weight;
            self.total_weight = self.total_weight - old_w + weight;
            if slot.in_main {
                self.main_weight = self.main_weight - old_w + weight;
            } else {
                self.small_weight = self.small_weight - old_w + weight;
            }
            let (_, v) = slot.entry.as_mut().expect("occupied slot has entry");
            return Some(core::mem::replace(v, value));
        }

        while self.total_weight > self.max_weight - weight {
            assert!(self.evict_one(None, &mut on_evict));
        }

        let key_hash = hash_one(&self.hash_builder, &key);
        let in_ghost = self.ghost_set.remove(&key_hash);
        let go_main = in_ghost && self.main_max > 0 && weight <= self.main_max;

        let (idx, generation) = self.alloc_slot(key.clone(), value, weight, key_hash, go_main);
        self.index.insert(key, idx);
        self.total_weight += weight;
        if go_main {
            self.main.push_back((idx, generation));
            self.main_weight += weight;
            while self.main_weight > self.main_max && self.index.len() > 1 {
                if !self.evict_main(Some(idx), &mut on_evict) {
                    break;
                }
            }
        } else {
            self.small.push_back((idx, generation));
            self.small_weight += weight;
        }
        None
    }

    /// Remove `key` if present.
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.index.remove(key)?;
        let slot = &mut self.slots[idx as usize];
        let (_, val) = slot.entry.take()?;
        let w = slot.weight;
        slot.weight = 0;
        self.total_weight -= w;
        if slot.in_main {
            self.main_weight -= w;
        } else {
            self.small_weight -= w;
        }
        slot.generation = slot.generation.wrapping_add(1);
        *slot.freq.get_mut() = 0;
        self.free_list.push(idx);
        compact_queues(&mut self.small, &mut self.main, self.slots.len(), |i| {
            self.slots[i].generation
        });
        Some(val)
    }

    pub fn clear(&mut self) {
        self.index.clear();
        self.slots.clear();
        self.free_list.clear();
        self.small.clear();
        self.main.clear();
        self.ghost_queue.clear();
        self.ghost_set.clear();
        self.small_weight = 0;
        self.main_weight = 0;
        self.total_weight = 0;
    }

    fn alloc_slot(
        &mut self,
        key: K,
        value: V,
        weight: usize,
        key_hash: u64,
        in_main: bool,
    ) -> (u32, u32) {
        if let Some(idx) = self.free_list.pop() {
            let s = &mut self.slots[idx as usize];
            s.entry = Some((key, value));
            s.weight = weight;
            s.key_hash = key_hash;
            *s.freq.get_mut() = 0;
            s.in_main = in_main;
            (idx, s.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(WeightedS3Slot {
                entry: Some((key, value)),
                weight,
                key_hash,
                generation: 0,
                freq: AtomicU8::new(0),
                in_main,
            });
            (idx, 0)
        }
    }

    fn record_ghost(&mut self, key_hash: u64) {
        let ghost_cap = self.index.len().clamp(64, 262_144);
        if self.ghost_set.insert(key_hash) {
            self.ghost_queue.push_back(key_hash);
            while self.ghost_queue.len() > ghost_cap {
                if let Some(old) = self.ghost_queue.pop_front() {
                    self.ghost_set.remove(&old);
                }
            }
        }
    }

    fn evict_one<F: FnMut(K, V, usize)>(
        &mut self,
        protected: Option<u32>,
        on_evict: &mut F,
    ) -> bool {
        if (self.small_weight >= self.small_max && !self.small.is_empty()) || self.main.is_empty() {
            if self.evict_small(protected, on_evict) {
                return true;
            }
            return self.evict_main(protected, on_evict);
        }
        if self.evict_main(protected, on_evict) {
            return true;
        }
        self.evict_small(protected, on_evict)
    }

    fn evict_small<F: FnMut(K, V, usize)>(
        &mut self,
        protected: Option<u32>,
        on_evict: &mut F,
    ) -> bool {
        let mut skipped_protected = false;
        while let Some((idx, generation)) = self.small.pop_front() {
            let slot = &mut self.slots[idx as usize];
            if slot.generation != generation || slot.entry.is_none() || slot.in_main {
                continue;
            }
            if Some(idx) == protected {
                self.small.push_back((idx, generation));
                if skipped_protected {
                    return false;
                }
                skipped_protected = true;
                continue;
            }
            let w = slot.weight;
            if *slot.freq.get_mut() > 0 && self.main_max > 0 {
                *slot.freq.get_mut() = 0;
                slot.in_main = true;
                self.small_weight -= w;
                self.main_weight += w;
                self.main.push_back((idx, generation));
                if self.main_weight > self.main_max && self.evict_main(protected, on_evict) {
                    return true;
                }
            } else {
                let kh = slot.key_hash;
                if let Some((k, v)) = slot.entry.take() {
                    slot.weight = 0;
                    slot.generation = slot.generation.wrapping_add(1);
                    self.small_weight -= w;
                    self.total_weight -= w;
                    self.index.remove(&k);
                    self.free_list.push(idx);
                    self.record_ghost(kh);
                    on_evict(k, v, w);
                    return true;
                }
            }
        }
        false
    }

    fn evict_main<F: FnMut(K, V, usize)>(
        &mut self,
        protected: Option<u32>,
        on_evict: &mut F,
    ) -> bool {
        let mut protected_passes = 0usize;
        while let Some((idx, generation)) = self.main.pop_front() {
            let slot = &mut self.slots[idx as usize];
            if slot.generation != generation || slot.entry.is_none() || !slot.in_main {
                continue;
            }
            if Some(idx) == protected {
                self.main.push_back((idx, generation));
                protected_passes += 1;
                if protected_passes > 4 {
                    return false;
                }
                continue;
            }
            let f = slot.freq.get_mut();
            if *f > 0 {
                *f -= 1;
                self.main.push_back((idx, generation));
            } else if let Some((k, v)) = slot.entry.take() {
                let w = slot.weight;
                slot.weight = 0;
                slot.generation = slot.generation.wrapping_add(1);
                self.main_weight -= w;
                self.total_weight -= w;
                self.index.remove(&k);
                self.free_list.push(idx);
                on_evict(k, v, w);
                return true;
            }
        }
        false
    }
}

// Explicit remove leaves stale FIFO records. Bound their accumulation even if
// repeated removes and reinserts never trigger capacity eviction.
fn compact_queues(
    small: &mut VecDeque<(u32, u32)>,
    main: &mut VecDeque<(u32, u32)>,
    slots: usize,
    generation: impl Fn(usize) -> u32,
) {
    if small.len() + main.len() > slots.saturating_mul(2) {
        for queue in [small, main] {
            queue.retain(|&(idx, stamp)| generation(idx as usize) == stamp);
        }
    }
}

// ============================================================================
// 5. KangarooCache (McAllister et al., SOSP 2021 — Hash-Indexed KLog + KSet)
// ============================================================================

/// Logical admission counters reported by [`KangarooCache`]. No device I/O is performed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KangarooStats {
    /// External insertions into `KLog`, excluding in-place updates and internal retries.
    pub log_insertions: u64,
    /// One modeled page write per batch reaching the threshold.
    pub kset_page_writes: u64,
    /// Items admitted to `KSet`, including those displaced within the same batch.
    pub items_admitted: u64,
    /// Items discarded without a hit since insertion or last readmission.
    pub items_rejected_cold: u64,
}

impl KangarooStats {
    /// Log insertions per modeled set write, returning `log_insertions` for zero writes.
    /// Includes pending and rejected inserts. This ratio cannot measure flash wear:
    /// it omits log traffic, bytes written and device garbage collection.
    pub fn write_reduction_factor(&self) -> f64 {
        if self.kset_page_writes == 0 {
            self.log_insertions as f64
        } else {
            self.log_insertions as f64 / self.kset_page_writes as f64
        }
    }
}

#[inline]
#[allow(deprecated)] // try_update is newer than Rust 1.89.
fn record_hit(hits: &AtomicU32) {
    let _ = hits.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |h| h.checked_add(1));
}

struct KLogSlot<K, V> {
    entry: Option<(K, V)>,
    key_hash: u64,
    hits: AtomicU32,
}

#[derive(Clone, Copy)]
enum KLogHashRef {
    One(u32),
    Many,
}

struct KSetEntry<K, V> {
    key: K,
    value: V,
    hits: AtomicU32,
}

/// In-memory, `Sync` model of **Kangaroo** threshold admission
/// (McAllister et al., ACM SOSP 2021, §4.3).
///
/// # Algorithm
/// - When the log fills, gather all entries mapping to the oldest entry's set.
///   At or above `threshold`, admit the whole batch to that set. Otherwise discard
///   cold entries and move hit entries to the newest end of the log, clearing their
///   hits. A threshold above log capacity disables set admission.
/// - Each set holds up to `ways` entries and uses FIFO with hit-based second chances,
///   a simplification of the paper's replacement policy. See [`KangarooStats`] for
///   the scope of the simulated write counts.
///
/// # Example
/// ```
/// use mouklib::cache::KangarooCache;
///
/// // 64-entry KLog, 32 sets × 8 ways (= 256 KSet slots), threshold = 2
/// let mut kcache = KangarooCache::new(64, 32, 8, 2);
/// for i in 0..500u64 {
///     kcache.insert(i, i * 10);
/// }
/// // Each modeled set write requires at least two admissions.
/// assert!(kcache.stats().kset_page_writes < 250);
/// ```
pub struct KangarooCache<K, V, S = DefaultBuildHasher> {
    hash_builder: S,
    klog_slots: Vec<KLogSlot<K, V>>,
    klog_free: Vec<u32>,
    // One FIFO record per nonempty set, ordered by its oldest live sibling.
    klog_order: VecDeque<usize>,
    klog_by_hash: F14ValueMap<u64, KLogHashRef>,
    klog_by_set: F14ValueMap<usize, Vec<u32>>,
    klog_len: usize,
    klog_cap: usize,
    ksets: Vec<VecDeque<KSetEntry<K, V>>>,
    kset_len: usize,
    ways: usize,
    threshold: usize,
    stats: KangarooStats,
}

impl<K: Eq + Hash, V> KangarooCache<K, V, DefaultBuildHasher> {
    /// Create a `KangarooCache` with `klog_cap` Tier-1 log slots, `num_sets` Tier-2 sets of
    /// `ways` items each, and Kangaroo threshold `threshold` (typically `2`).
    pub fn new(klog_cap: usize, num_sets: usize, ways: usize, threshold: usize) -> Self {
        Self::with_hasher(
            klog_cap,
            num_sets,
            ways,
            threshold,
            DefaultBuildHasher::default(),
        )
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> KangarooCache<K, V, S> {
    pub fn with_hasher(
        klog_cap: usize,
        num_sets: usize,
        ways: usize,
        threshold: usize,
        hash_builder: S,
    ) -> Self {
        let log_c = klog_cap.max(1);
        let sets_c = num_sets.max(1);
        let ways_c = ways.max(1);
        let thresh = threshold.max(1);
        let mut ksets = Vec::with_capacity(sets_c);
        for _ in 0..sets_c {
            ksets.push(VecDeque::with_capacity(ways_c));
        }
        Self {
            hash_builder,
            klog_slots: Vec::with_capacity(log_c),
            klog_free: Vec::new(),
            klog_order: VecDeque::with_capacity(log_c.min(sets_c)),
            klog_by_hash: F14ValueMap::with_capacity(log_c),
            klog_by_set: F14ValueMap::with_capacity(log_c.min(sets_c)),
            klog_len: 0,
            klog_cap: log_c,
            ksets,
            kset_len: 0,
            ways: ways_c,
            threshold: thresh,
            stats: KangarooStats::default(),
        }
    }

    #[inline(always)]
    fn hash_key<Q: Hash + ?Sized>(&self, key: &Q) -> u64 {
        hash_one(&self.hash_builder, key)
    }

    #[inline(always)]
    fn set_index_from_hash(&self, h: u64) -> usize {
        (h as usize) % self.ksets.len()
    }

    #[inline]
    pub fn stats(&self) -> KangarooStats {
        self.stats
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.klog_len + self.kset_len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn find_in_klog<Q>(&self, key: &Q, kh: u64) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        match self.klog_by_hash.get(&kh) {
            None => None,
            Some(&KLogHashRef::One(idx)) => {
                let slot = &self.klog_slots[idx as usize];
                if let Some((k, _)) = slot.entry.as_ref()
                    && k.borrow() == key
                {
                    Some(idx as usize)
                } else {
                    None
                }
            }
            Some(&KLogHashRef::Many) => {
                for &idx in self.klog_by_set.get(&self.set_index_from_hash(kh))? {
                    let i = idx as usize;
                    let slot = &self.klog_slots[i];
                    if slot.key_hash == kh
                        && let Some((k, _)) = slot.entry.as_ref()
                        && k.borrow() == key
                    {
                        return Some(i);
                    }
                }
                None
            }
        }
    }

    /// Probe the log hash index (scanning siblings on collision), then the target set.
    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let kh = self.hash_key(key);
        if let Some(idx) = self.find_in_klog(key, kh) {
            let slot = &self.klog_slots[idx];
            record_hit(&slot.hits);
            return slot.entry.as_ref().map(|(_, v)| v);
        }
        let sidx = self.set_index_from_hash(kh);
        for e in self.ksets[sidx].iter().rev() {
            if e.key.borrow() == key {
                record_hit(&e.hits);
                return Some(&e.value);
            }
        }
        None
    }

    /// Insert or update `(key, value)` in the log. An in-place update counts as a hit.
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let kh = self.hash_key(&key);
        let sidx = self.set_index_from_hash(kh);

        // Update in-place if already in KLog.
        if let Some(idx) = self.find_in_klog(&key, kh) {
            let slot = &mut self.klog_slots[idx];
            let h = slot.hits.get_mut();
            *h = h.saturating_add(1);
            let (_, v) = slot.entry.as_mut().expect("occupied klog slot");
            return Some(core::mem::replace(v, value));
        }

        // Remove stale copy from KSet if present (will be re-inserted cleanly in KLog).
        let old = if let Some(pos) = self.ksets[sidx].iter().position(|e| e.key == key) {
            self.kset_len -= 1;
            self.ksets[sidx].remove(pos).map(|e| e.value)
        } else {
            None
        };

        // A fully hit, undersized batch frees nothing. Its hits are consumed,
        // so even an entirely hot log frees space within one extra pass.
        while self.klog_len >= self.klog_cap {
            self.flush_oldest_set_from_klog();
        }

        let slot_idx = if let Some(free) = self.klog_free.pop() {
            let s = &mut self.klog_slots[free as usize];
            s.entry = Some((key, value));
            s.key_hash = kh;
            *s.hits.get_mut() = 0;
            free
        } else {
            let idx = self.klog_slots.len() as u32;
            self.klog_slots.push(KLogSlot {
                entry: Some((key, value)),
                key_hash: kh,
                hits: AtomicU32::new(0),
            });
            idx
        };

        self.klog_len += 1;
        let siblings = self.klog_by_set.entry(sidx).or_default();
        if siblings.is_empty() {
            self.klog_order.push_back(sidx);
        }
        siblings.push(slot_idx);
        self.index_log_hash(kh, slot_idx);
        self.stats.log_insertions += 1;
        old
    }

    fn index_log_hash(&mut self, kh: u64, slot_idx: u32) {
        match self.klog_by_hash.get_mut(&kh) {
            Some(entry) => *entry = KLogHashRef::Many,
            None => {
                self.klog_by_hash.insert(kh, KLogHashRef::One(slot_idx));
            }
        }
    }

    fn flush_oldest_set_from_klog(&mut self) {
        let target = self.klog_order.pop_front().expect("nonempty log");
        let mut siblings = self.klog_by_set.remove(&target).expect("queued set");
        let admit = siblings.len() >= self.threshold;
        if admit {
            self.stats.kset_page_writes += 1;
            self.stats.items_admitted += siblings.len() as u64;
        }

        siblings.retain(|&idx| {
            let slot = &mut self.klog_slots[idx as usize];
            // Equal hashes always share a set. Remove even Many markers, then
            // rebuild only for readmitted entries after visiting all siblings.
            self.klog_by_hash.remove(&slot.key_hash);
            let hits = core::mem::take(slot.hits.get_mut());
            if !admit && hits > 0 {
                return true;
            }
            let (key, value) = slot.entry.take().expect("live sibling");
            self.klog_len -= 1;
            self.klog_free.push(idx);
            if admit {
                let set = &mut self.ksets[target];
                if set.len() == self.ways {
                    Self::evict_from_set(set);
                } else {
                    self.kset_len += 1;
                }
                set.push_back(KSetEntry {
                    key,
                    value,
                    hits: AtomicU32::new(hits.min(1)),
                });
            } else {
                self.stats.items_rejected_cold += 1;
            }
            false
        });
        if !siblings.is_empty() {
            for &idx in &siblings {
                self.index_log_hash(self.klog_slots[idx as usize].key_hash, idx);
            }
            self.klog_by_set.insert(target, siblings);
            self.klog_order.push_back(target);
        }
    }

    fn evict_from_set(set: &mut VecDeque<KSetEntry<K, V>>) {
        // Skip complete CLOCK revolutions in bulk. Even a saturated counter
        // must cost at most O(ways) work, with the same victim and FIFO order.
        if *set.front_mut().unwrap().hits.get_mut() > 0 {
            let rounds = set.iter_mut().map(|e| *e.hits.get_mut()).min().unwrap();
            if rounds > 0 {
                for entry in &mut *set {
                    *entry.hits.get_mut() -= rounds;
                }
            }
        }
        while let Some(mut entry) = set.pop_front() {
            let hits = entry.hits.get_mut();
            if *hits == 0 {
                break;
            }
            *hits -= 1;
            set.push_back(entry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(PartialEq, Eq, Debug)]
    struct Key(u64, u8);

    impl Hash for Key {
        fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
            self.0.hash(state);
        }
    }

    #[test]
    fn readmission_reindexes_collisions_and_moves_set_to_back() {
        let mut c = KangarooCache::new(3, 2, 4, 3);
        let hash = c.hash_key(&Key(0, 0));
        let other = (1..)
            .find(|&n| c.hash_key(&Key(n, 0)) % 2 != hash % 2)
            .unwrap();
        c.insert(Key(0, 0), 10);
        c.insert(Key(other, 0), 20);
        c.insert(Key(0, 1), 30);
        assert_eq!(c.get(&Key(0, 0)), Some(&10));
        assert!(matches!(c.klog_by_hash.get(&hash), Some(KLogHashRef::Many)));
        c.insert(Key(0, 2), 40);
        assert_eq!(c.get(&Key(0, 1)), None);
        assert_eq!(c.stats().items_rejected_cold, 1);
        assert_eq!(c.stats().kset_page_writes, 0);
        c.insert(Key(other, 1), 50);
        assert_eq!(c.get(&Key(other, 0)), None);
        assert_eq!(c.insert(Key(0, 0), 11), Some(10));
        c.insert(Key(other, 2), 60);
        assert!(matches!(
            c.klog_by_hash.get(&hash),
            Some(KLogHashRef::One(_))
        ));
        c.insert(Key(other, 3), 70);
        c.insert(Key(other, 4), 80);
        c.insert(Key(other, 5), 85);
        assert!(c.klog_by_hash.get(&hash).is_none());
        assert_eq!(c.stats().kset_page_writes, 0);
        assert_eq!(c.stats().log_insertions, 9);
        assert_eq!(c.stats().items_rejected_cold, 6);
        assert_eq!(c.len(), 3);
        c.insert(Key(0, 4), 90);
        assert_eq!(c.stats().items_admitted, 3);
        assert_eq!(c.stats().kset_page_writes, 1);
        assert_eq!(c.get(&Key(other, 3)), Some(&70));
    }

    #[test]
    fn all_hot_log_makes_progress() {
        for cap in [1, 4] {
            let mut c = KangarooCache::new(cap, 1, 1, cap + 1);
            for i in 0..cap {
                c.insert(i, i);
                assert_eq!(c.get(&i), Some(&i));
            }
            c.insert(cap, cap);
            assert_eq!(c.len(), 1);
            assert_eq!(c.stats().items_rejected_cold, cap as u64);
            assert_eq!(c.stats().write_reduction_factor(), (cap + 1) as f64);
        }
    }

    #[test]
    fn concurrent_hits_and_saturated_clock() {
        let mut c = KangarooCache::new(1, 1, 2, 1);
        let mut s = S3FifoCache::new(2);
        let mut w = WeightedS3FifoCache::new(2);
        c.insert(0, 0);
        c.insert(1, 1);
        s.insert(0, 0);
        w.insert(0, 0, 1);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..1000 {
                        c.get(&0);
                        c.get(&1);
                        s.get(&0);
                        w.get(&0);
                    }
                });
            }
        });
        assert_eq!(*s.slots[0].freq.get_mut(), 3);
        assert_eq!(*w.slots[0].freq.get_mut(), 3);
        assert_eq!(*c.klog_slots[0].hits.get_mut(), 4000);
        assert_eq!(*c.ksets[0][0].hits.get_mut(), 4000);
        c.insert(2, 2);
        *c.ksets[0][0].hits.get_mut() = u32::MAX;
        *c.ksets[0][1].hits.get_mut() = u32::MAX - 2;
        c.get(&0);
        c.insert(3, 3);
        assert_eq!(*c.ksets[0][0].hits.get_mut(), 1);
        assert_eq!(c.get(&1), None);
        assert_eq!(c.insert(0, 5), Some(0));
        assert_eq!(c.get(&0), Some(&5));
    }

    #[test]
    fn remove_churn_bounds_fifo_records() {
        let mut s = S3FifoCache::new(10);
        let mut w = WeightedS3FifoCache::new(10);
        for i in 0..100 {
            s.insert(i, i);
            w.insert(i, i, 1);
            assert_eq!(s.remove(&i), Some(i));
            assert_eq!(w.remove(&i), Some(i));
        }
        assert!(s.small.len() <= 2);
        assert!(w.small.len() <= 2);
        for i in 0..10 {
            s.insert(i, i);
            w.insert(i, i, 1);
        }
        assert_eq!(s.len(), 10);
        assert_eq!(w.weight(), 10);
    }

    #[test]
    fn weight_limit_at_usize_max() {
        macro_rules! check {
            ($cache:ident) => {{
                let mut c = $cache::new(usize::MAX);
                c.insert(1, 10, usize::MAX);
                c.insert(2, 20, 1);
                assert_eq!(c.weight(), 1);
                c.insert(3, 30, 2);
                let mut victims = Vec::new();
                let old = c.insert_with_evict(2, 21, usize::MAX, |k, v, w| victims.push((k, v, w)));
                assert_eq!(old, Some(20));
                assert_eq!(victims, [(3, 30, 2)]);
                assert_eq!(c.weight(), usize::MAX);
                assert_eq!(c.remove(&2), Some(21));
                assert_eq!(c.weight(), 0);
            }};
        }
        check!(WeightedSieveCache);
        check!(WeightedS3FifoCache);
    }
}
