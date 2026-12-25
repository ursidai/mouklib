//! [`F14VectorMap`]: Meta Folly's dense vector-backed 14-way SIMD hash map.
//!
//! Stores `(K, V)` pairs contiguously in a packed `Vec<(K, V)>` while keeping a compact
//! 14-way SIMD `u32` hash index (`ChunkHeader` + `[u32; 14]`).
//!
//! # Advantages over flat hash maps (`HashMap`, `hashbrown`, `F14ValueMap`)
//! - **Tiny memory footprint for large `K`/`V`:** Empty hash slots waste only 4 bytes (`u32`)
//!   instead of `size_of::<(K, V)>()`.
//! - **Full RAM-bandwidth iteration:** `as_slice()` / `iter()` scans a contiguous slice with
//!   zero empty-slot skipping!
//! - **Zero tombstones & $O(1)$ swap-remove:** Removing an entry decrements F14 overflow
//!   counters, swap-removes from `entries`, and patches the moved entry's `u32` slot index
//!   by tag+index match (no extra `K::eq` comparison needed!).
//! - **Two-Stage AMAC Batch Lookup:** [`F14VectorMap::get_batch`] pipelines *both* the
//!   chunk-index DRAM fetch and the dense-vector entry DRAM fetch across 16 concurrent lanes.

use core::borrow::Borrow;
use core::fmt;
use core::hash::{BuildHasher, Hash};

use crate::amac::{AmacJob, DEFAULT_LANES, Step, run_amac_into, run_amac_vec};
use crate::f14::{
    CHUNK_CAPACITY, ChunkHeader, MAX_LOAD_PER_CHUNK, chunks_for_capacity, make_stride, make_tag,
};
use crate::hash::{DefaultBuildHasher, hash_one};
use crate::prefetch::{prefetch_read_l1, prefetch_value};

/// Compact 14-slot index chunk: 16-byte SIMD header + 14 `u32` indices into `entries` (72 bytes).
#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct IndexChunk {
    header: ChunkHeader,
    indices: [u32; CHUNK_CAPACITY],
}

impl IndexChunk {
    #[inline]
    const fn new_empty() -> Self {
        Self {
            header: ChunkHeader::empty(),
            indices: [0u32; CHUNK_CAPACITY],
        }
    }

    #[inline(always)]
    fn write_index(&mut self, slot: usize, tag: u8, entry_idx: u32) {
        debug_assert!(slot < CHUNK_CAPACITY && self.header.tags[slot] == 0);
        self.header.tags[slot] = tag;
        self.header.occupied += 1;
        self.indices[slot] = entry_idx;
    }

    #[inline(always)]
    fn clear_slot(&mut self, slot: usize) {
        debug_assert!(slot < CHUNK_CAPACITY && (self.header.tags[slot] & 0x80) != 0);
        self.header.tags[slot] = 0;
        self.header.occupied -= 1;
    }
}

/// Dense vector-backed 14-way SIMD hash map (`folly::F14VectorMap` in native Rust).
///
/// # Where It Shines
/// - **Large Values (`size_of::<(K, V)>() >= 64`):** Empty hash slots waste only 4 bytes (`u32`)
///   instead of full inline value slots.
/// - **RAM-Bandwidth Full Scans:** [`F14VectorMap::as_slice`] iterates over contiguous packed
///   entries (~1.76× faster than `hashbrown` on 128-byte values) with zero empty-slot skipping.
/// - **$O(1)$ Swap-Remove & Zero Tombstones:** Updates the swapped entry's index slot without
///   re-running `K::eq`.
///
/// # Example
/// ```
/// use mouklib::f14::F14VectorMap;
///
/// let mut map = F14VectorMap::new();
/// map.insert(1u64, [42u64; 16]);
/// map.insert(2u64, [99u64; 16]);
/// assert_eq!(map.as_slice().len(), 2);
/// assert_eq!(map.get(&2).unwrap()[0], 99);
/// ```
#[derive(Clone)]
pub struct F14VectorMap<K, V, S = DefaultBuildHasher> {
    chunks: Box<[IndexChunk]>,
    entries: Vec<(K, V)>,
    hash_builder: S,
}

impl<K, V> F14VectorMap<K, V, DefaultBuildHasher> {
    /// Create an empty map without allocating.
    #[inline]
    pub fn new() -> Self {
        Self::with_hasher(DefaultBuildHasher::default())
    }

    /// Create an empty map with pre-allocated index and dense vector storage.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K, V> Default for F14VectorMap<K, V, DefaultBuildHasher> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, S> F14VectorMap<K, V, S> {
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            chunks: Box::new([]),
            entries: Vec::new(),
            hash_builder,
        }
    }

    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        let n_chunks = chunks_for_capacity(capacity);
        Self {
            chunks: vec![IndexChunk::new_empty(); n_chunks].into_boxed_slice(),
            entries: Vec::with_capacity(capacity),
            hash_builder,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.chunks.len() * MAX_LOAD_PER_CHUNK
    }

    /// Direct zero-copy slice view of all stored `(K, V)` pairs in contiguous memory.
    #[inline(always)]
    pub fn as_slice(&self) -> &[(K, V)] {
        &self.entries
    }

    /// All entries, mutable. Callers must not change a key.
    #[inline(always)]
    pub(crate) fn as_mut_slice(&mut self) -> &mut [(K, V)] {
        &mut self.entries
    }

    #[inline(always)]
    pub(crate) fn into_entries(self) -> Vec<(K, V)> {
        self.entries
    }

    /// Random access to the `i`-th stored entry in $O(1)$.
    #[inline(always)]
    pub fn get_index(&self, index: usize) -> Option<&(K, V)> {
        self.entries.get(index)
    }

    /// Mutable value access to the `i`-th stored entry in $O(1)$ (key remains immutable).
    #[inline(always)]
    pub fn get_index_mut(&mut self, index: usize) -> Option<(&K, &mut V)> {
        self.entries.get_mut(index).map(|(k, v)| (&*k, v))
    }

    #[inline]
    pub fn clear(&mut self) {
        self.entries.clear();
        for chunk in self.chunks.iter_mut() {
            chunk.header = ChunkHeader::empty();
        }
    }

    #[inline]
    pub fn iter(&self) -> core::slice::Iter<'_, (K, V)> {
        self.entries.iter()
    }

    /// Mutable contiguous slice iteration over `(&K, &mut V)` in dense vector order.
    #[inline]
    pub fn iter_mut(&mut self) -> impl ExactSizeIterator<Item = (&K, &mut V)> {
        self.entries.iter_mut().map(|(k, v)| (&*k, v))
    }

    #[inline]
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> {
        self.entries.iter().map(|(k, _)| k)
    }

    #[inline]
    pub fn values(&self) -> impl ExactSizeIterator<Item = &V> {
        self.entries.iter().map(|(_, v)| v)
    }

    /// Mutable contiguous slice iteration over values in dense vector order.
    #[inline]
    pub fn values_mut(&mut self) -> impl ExactSizeIterator<Item = &mut V> {
        self.entries.iter_mut().map(|(_, v)| v)
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> F14VectorMap<K, V, S> {
    pub fn reserve(&mut self, additional: usize) {
        let needed = self
            .entries
            .len()
            .checked_add(additional)
            .expect("overflow");
        self.entries.reserve(additional);
        if needed > self.capacity() {
            self.rehash(chunks_for_capacity(needed));
        }
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_entry_index(key)?;
        // SAFETY: Index stored in `chunks` is always `< entries.len()`.
        Some(&unsafe { self.entries.get_unchecked(idx) }.1)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let idx = self.find_entry_index(key)?;
        // SAFETY: Index stored in `chunks` is always `< entries.len()`.
        Some(&mut unsafe { self.entries.get_unchecked_mut(idx) }.1)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.find_entry_index(key).is_some()
    }

    #[inline(always)]
    pub(crate) fn find_entry_index<Q>(&self, key: &Q) -> Option<usize>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let n_chunks = self.chunks.len();
        if n_chunks == 0 {
            return None;
        }
        let h = hash_one(&self.hash_builder, key);
        let tag = make_tag(h);
        let mask = n_chunks - 1;
        let mut c_idx = (h as usize) & mask;

        // Fast path: check home chunk first.
        let chunk0 = unsafe { self.chunks.get_unchecked(c_idx) };
        // A chunk lies on two cache lines. Which entry number is read depends on the tags, so
        // without a hint the second line would be asked for only once the first has arrived.
        prefetch_read_l1(&raw const chunk0.indices[CHUNK_CAPACITY - 1]);
        let mut m = chunk0.header.match_tag(tag);
        while m != 0 {
            let s = m.trailing_zeros() as usize;
            m &= m - 1;
            let e_idx = chunk0.indices[s] as usize;
            if unsafe { self.entries.get_unchecked(e_idx) }.0.borrow() == key {
                return Some(e_idx);
            }
        }
        if !chunk0.header.has_overflow() {
            return None;
        }

        let stride = make_stride(h);
        for _ in 1..n_chunks {
            c_idx = c_idx.wrapping_add(stride) & mask;
            // SAFETY: `c_idx < n_chunks`.
            let chunk = unsafe { self.chunks.get_unchecked(c_idx) };
            let mut om = chunk.header.match_tag(tag);
            while om != 0 {
                let s = om.trailing_zeros() as usize;
                om &= om - 1;
                let e_idx = chunk.indices[s] as usize;
                // SAFETY: `e_idx < self.entries.len()`.
                if unsafe { self.entries.get_unchecked(e_idx) }.0.borrow() == key {
                    return Some(e_idx);
                }
            }
            if !chunk.header.has_overflow() {
                return None;
            }
        }
        None
    }

    /// Retains only entries matching `f(&k, &mut v)` via contiguous slice scan and
    /// $O(1)$ swap-remove (zero hashing for retained entries, deterministic swap-remove order).
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        let n_chunks = self.chunks.len();
        if self.entries.is_empty() || n_chunks == 0 {
            return;
        }
        let mask = n_chunks - 1;
        let mut i = 0usize;
        while i < self.entries.len() {
            let keep = {
                let (k, v) = unsafe { self.entries.get_unchecked_mut(i) };
                f(k, v)
            };
            if keep {
                i += 1;
                continue;
            }
            // Locate entry `i` in index chunks by tag + exact entry index (zero `K::eq`!).
            let h = hash_one(&self.hash_builder, &self.entries[i].0);
            let tag = make_tag(h);
            let stride = make_stride(h);
            let home = (h as usize) & mask;
            let mut c_idx = home;
            let target_idx = i as u32;
            for depth in 0..n_chunks {
                let chunk = unsafe { self.chunks.get_unchecked_mut(c_idx) };
                let mut m = chunk.header.match_tag(tag);
                let mut found_slot = None;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    if chunk.indices[s] == target_idx {
                        found_slot = Some(s);
                        break;
                    }
                }
                if let Some(s) = found_slot {
                    chunk.clear_slot(s);
                    let mut walk = home;
                    for _ in 0..depth {
                        unsafe { self.chunks.get_unchecked_mut(walk) }
                            .header
                            .dec_overflow();
                        walk = walk.wrapping_add(stride) & mask;
                    }
                    break;
                }
                c_idx = c_idx.wrapping_add(stride) & mask;
            }

            let old_last_idx = (self.entries.len() - 1) as u32;
            self.entries.swap_remove(i);

            if i < self.entries.len() {
                let moved_h = hash_one(&self.hash_builder, &self.entries[i].0);
                let moved_tag = make_tag(moved_h);
                let moved_stride = make_stride(moved_h);
                let mut mc = (moved_h as usize) & mask;
                'patch: loop {
                    let mchunk = unsafe { self.chunks.get_unchecked_mut(mc) };
                    let mut mm = mchunk.header.match_tag(moved_tag);
                    while mm != 0 {
                        let ms = mm.trailing_zeros() as usize;
                        mm &= mm - 1;
                        if mchunk.indices[ms] == old_last_idx {
                            mchunk.indices[ms] = target_idx;
                            break 'patch;
                        }
                    }
                    mc = mc.wrapping_add(moved_stride) & mask;
                }
            }
        }
    }

    /// Insert `(key, value)`, returning the previous value if `key` already existed.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.entries.len() >= self.capacity() {
            let new_chunks = if self.chunks.is_empty() {
                1
            } else {
                self.chunks.len() * 2
            };
            self.rehash(new_chunks);
        }
        debug_assert!(self.entries.len() < u32::MAX as usize);

        let h = hash_one(&self.hash_builder, &key);
        let tag = make_tag(h);
        let n_chunks = self.chunks.len();
        let mask = n_chunks - 1;
        let stride = make_stride(h);
        let home = (h as usize) & mask;

        let mut c_idx = home;
        let mut first_empty: Option<(usize, usize, usize)> = None;

        for depth in 0..n_chunks {
            // SAFETY: `c_idx < n_chunks`.
            let chunk = unsafe { self.chunks.get_unchecked(c_idx) };
            let mut m = chunk.header.match_tag(tag);
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let e_idx = chunk.indices[s] as usize;
                // SAFETY: `e_idx < self.entries.len()`.
                if unsafe { self.entries.get_unchecked(e_idx) }.0 == key {
                    let old = core::mem::replace(
                        &mut unsafe { self.entries.get_unchecked_mut(e_idx) }.1,
                        value,
                    );
                    return Some(old);
                }
            }
            if first_empty.is_none()
                && let Some(empty_s) = chunk.header.first_empty_slot()
            {
                first_empty = Some((c_idx, empty_s, depth));
            }
            if !chunk.header.has_overflow() && first_empty.is_some() {
                break;
            }
            c_idx = c_idx.wrapping_add(stride) & mask;
        }

        let (target_chunk, target_slot, target_depth) =
            first_empty.expect("F14 load factor guarantees an empty slot");
        let new_entry_idx = self.entries.len() as u32;
        self.entries.push((key, value));

        let mut walk = home;
        for _ in 0..target_depth {
            // SAFETY: `walk < n_chunks`.
            unsafe { self.chunks.get_unchecked_mut(walk) }
                .header
                .inc_overflow();
            walk = walk.wrapping_add(stride) & mask;
        }
        // SAFETY: `target_chunk < n_chunks`.
        unsafe { self.chunks.get_unchecked_mut(target_chunk) }.write_index(
            target_slot,
            tag,
            new_entry_idx,
        );
        None
    }

    /// Remove `key` in $O(1)$ via swap-remove from the dense vector and zero-tombstone index update.
    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.remove_entry(key).map(|(_, v)| v)
    }

    /// Remove `key` and return `(K, V)`.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let n_chunks = self.chunks.len();
        if n_chunks == 0 {
            return None;
        }
        let h = hash_one(&self.hash_builder, key);
        let tag = make_tag(h);
        let mask = n_chunks - 1;
        let stride = make_stride(h);
        let home = (h as usize) & mask;
        let mut c_idx = home;

        for depth in 0..n_chunks {
            let found = {
                // SAFETY: `c_idx < n_chunks`.
                let chunk = unsafe { self.chunks.get_unchecked(c_idx) };
                let mut m = chunk.header.match_tag(tag);
                let mut res = None;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let e_idx = chunk.indices[s] as usize;
                    // SAFETY: `e_idx < self.entries.len()`.
                    if unsafe { self.entries.get_unchecked(e_idx) }.0.borrow() == key {
                        res = Some((s, e_idx));
                        break;
                    }
                }
                res
            };

            if let Some((slot, e_idx)) = found {
                // 1. Clear slot & decrement F14 overflow counters (zero tombstones).
                // SAFETY: `c_idx < n_chunks`.
                unsafe { self.chunks.get_unchecked_mut(c_idx) }.clear_slot(slot);
                let mut walk = home;
                for _ in 0..depth {
                    // SAFETY: `walk < n_chunks`.
                    unsafe { self.chunks.get_unchecked_mut(walk) }
                        .header
                        .dec_overflow();
                    walk = walk.wrapping_add(stride) & mask;
                }

                // 2. Swap-remove from dense entries vector.
                let old_last_idx = (self.entries.len() - 1) as u32;
                let removed = self.entries.swap_remove(e_idx);

                // 3. If another entry was moved into `e_idx`, patch its index slot (no K::eq needed!).
                if e_idx < self.entries.len() {
                    let moved_h = hash_one(&self.hash_builder, &self.entries[e_idx].0);
                    let moved_tag = make_tag(moved_h);
                    let moved_stride = make_stride(moved_h);
                    let mut mc = (moved_h as usize) & mask;
                    loop {
                        // SAFETY: `mc < n_chunks`.
                        let mchunk = unsafe { self.chunks.get_unchecked_mut(mc) };
                        let mut mm = mchunk.header.match_tag(moved_tag);
                        while mm != 0 {
                            let ms = mm.trailing_zeros() as usize;
                            mm &= mm - 1;
                            if mchunk.indices[ms] == old_last_idx {
                                mchunk.indices[ms] = e_idx as u32;
                                return Some(removed);
                            }
                        }
                        mc = mc.wrapping_add(moved_stride) & mask;
                    }
                }
                return Some(removed);
            }

            // SAFETY: `c_idx < n_chunks`.
            if !unsafe { self.chunks.get_unchecked(c_idx) }
                .header
                .has_overflow()
            {
                return None;
            }
            c_idx = c_idx.wrapping_add(stride) & mask;
        }
        None
    }

    /// Two-stage AMAC latency-hidden batch lookup overlapping BOTH hash-chunk and dense-entry
    /// DRAM fetches across 16 concurrent lanes.
    pub fn get_batch_into<'a, Q>(&'a self, keys: &[Q], out: &mut [Option<&'a V>])
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        if self.chunks.is_empty() {
            out.fill(None);
            return;
        }
        run_amac_into::<DEFAULT_LANES, _, _, _>(keys, out, |k| self.make_amac_probe(k));
    }

    /// Two-stage AMAC latency-hidden batch lookup returning a `Vec<Option<&V>>`.
    pub fn get_batch<'a, Q>(&'a self, keys: &[Q]) -> Vec<Option<&'a V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        if self.chunks.is_empty() {
            return vec![None; keys.len()];
        }
        run_amac_vec::<DEFAULT_LANES, _, _, _>(keys, |k| self.make_amac_probe(k))
    }

    /// Hint that `keys` are looked up next: fetch their index chunks, then their entries (the
    /// first 8 lines of a large one), 16 keys at a time, so that the waits for memory overlap.
    ///
    /// Calls `then` with the entry of each key that is present, in the order of `keys`, once all
    /// entries of its group were asked for. There the caller can ask for what a value points to
    /// ([`prefetch_value`]) or note the keys for the next map of a chain. Changes no answer: a
    /// caller that never calls it, or with the wrong keys, only waits longer.
    ///
    /// Unlike [`F14VectorMap::get_batch_into`], which fetches the first line of an entry, this
    /// fetches all that a later use of the value reads, and it holds no borrow afterwards.
    pub fn warm<Q>(&self, keys: &[Q], mut then: impl FnMut(&K, &V))
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        if self.chunks.is_empty() {
            return;
        }
        let mask = self.chunks.len() - 1;
        for keys in keys.chunks(DEFAULT_LANES) {
            let mut hashes = [0; DEFAULT_LANES];
            for (key, hash) in keys.iter().zip(&mut hashes) {
                *hash = hash_one(&self.hash_builder, key);
                // Both lines of the chunk: the tags, and the entry numbers.
                prefetch_value(&self.chunks[*hash as usize & mask]);
            }
            let mut entries = [None; DEFAULT_LANES];
            for (hash, entry) in hashes[..keys.len()].iter().zip(&mut entries) {
                let chunk = &self.chunks[*hash as usize & mask];
                let slots = chunk.header.match_tag(make_tag(*hash));
                if slots != 0 {
                    let place = chunk.indices[slots.trailing_zeros() as usize];
                    let found = &self.entries[place as usize];
                    prefetch_value(found);
                    *entry = Some(found);
                }
            }
            for (key, entry) in keys.iter().zip(entries) {
                // A key that shares its tag with another, or overflowed its chunk, is rare.
                let entry = match entry {
                    Some(entry) if entry.0.borrow() == key => Some(entry),
                    _ => self.find_entry_index(key).map(|i| &self.entries[i]),
                };
                if let Some((key, value)) = entry {
                    then(key, value);
                }
            }
        }
    }

    /// Let `change` reorder the entries, then index them anew. If it panics the map is empty.
    pub(crate) fn reorder(&mut self, change: impl FnOnce(&mut [(K, V)])) {
        let mut entries = core::mem::take(&mut self.entries);
        let chunks = core::mem::take(&mut self.chunks).len();
        change(&mut entries);
        self.entries = entries;
        self.rehash(chunks.max(1));
    }

    #[inline(always)]
    fn make_amac_probe<'a, 'q, Q>(&'a self, key: &'q Q) -> F14VectorProbeJob<'a, 'q, K, V, Q>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let h = hash_one(&self.hash_builder, key);
        let mask = self.chunks.len() - 1;
        let c_idx = (h as usize) & mask;
        prefetch_read_l1(unsafe { self.chunks.as_ptr().add(c_idx) });
        F14VectorProbeJob {
            chunks: &self.chunks,
            entries: &self.entries,
            key,
            tag: make_tag(h),
            stride: make_stride(h),
            c_idx,
            probes: 0,
            stage: VectorProbeStage::WaitChunk,
        }
    }

    fn rehash(&mut self, new_num_chunks: usize) {
        debug_assert!(new_num_chunks.is_power_of_two());
        let mut new_chunks = vec![IndexChunk::new_empty(); new_num_chunks].into_boxed_slice();
        let mask = new_num_chunks - 1;

        for (e_idx, (k, _)) in self.entries.iter().enumerate() {
            let h = hash_one(&self.hash_builder, k);
            let tag = make_tag(h);
            let stride = make_stride(h);
            let mut c_idx = (h as usize) & mask;
            loop {
                // SAFETY: `c_idx < new_num_chunks`.
                let dst = unsafe { new_chunks.get_unchecked_mut(c_idx) };
                if let Some(empty_s) = dst.header.first_empty_slot() {
                    dst.write_index(empty_s, tag, e_idx as u32);
                    break;
                }
                dst.header.inc_overflow();
                c_idx = c_idx.wrapping_add(stride) & mask;
            }
        }
        self.chunks = new_chunks;
    }
}

enum VectorProbeStage {
    WaitChunk,
    ScanChunk,
    VerifyEntry {
        entry_idx: usize,
        remaining_mask: u32,
    },
}

struct F14VectorProbeJob<'a, 'q, K, V, Q: ?Sized> {
    chunks: &'a [IndexChunk],
    entries: &'a [(K, V)],
    key: &'q Q,
    tag: u8,
    stride: usize,
    c_idx: usize,
    probes: usize,
    stage: VectorProbeStage,
}

impl<'a, 'q, K, V, Q> AmacJob for F14VectorProbeJob<'a, 'q, K, V, Q>
where
    K: Borrow<Q>,
    Q: Eq + ?Sized,
{
    type Output = Option<&'a V>;

    #[inline(always)]
    fn step(&mut self) -> Step<Self::Output> {
        let n_chunks = self.chunks.len();
        let mask = n_chunks - 1;

        match self.stage {
            VectorProbeStage::WaitChunk => {
                self.stage = VectorProbeStage::ScanChunk;
                Step::Pending
            }
            VectorProbeStage::ScanChunk => {
                // SAFETY: `self.c_idx < n_chunks`.
                let chunk = unsafe { self.chunks.get_unchecked(self.c_idx) };
                let m = chunk.header.match_tag(self.tag);
                if m != 0 {
                    let s = m.trailing_zeros() as usize;
                    let remaining_mask = m & (m - 1);
                    let entry_idx = chunk.indices[s] as usize;
                    // Prefetch the target `(K, V)` slot in the dense vector!
                    prefetch_read_l1(unsafe { self.entries.as_ptr().add(entry_idx) });
                    self.stage = VectorProbeStage::VerifyEntry {
                        entry_idx,
                        remaining_mask,
                    };
                    return Step::Pending;
                }
                self.advance_to_next_chunk(chunk.header.has_overflow(), n_chunks, mask)
            }
            VectorProbeStage::VerifyEntry {
                entry_idx,
                mut remaining_mask,
            } => {
                // SAFETY: `entry_idx < self.entries.len()`.
                let kv = unsafe { self.entries.get_unchecked(entry_idx) };
                if kv.0.borrow() == self.key {
                    return Step::Done(Some(&kv.1));
                }
                // Rare 1/128 false tag match: check remaining matches in this chunk.
                // SAFETY: `self.c_idx < n_chunks`.
                let chunk = unsafe { self.chunks.get_unchecked(self.c_idx) };
                if remaining_mask != 0 {
                    let s = remaining_mask.trailing_zeros() as usize;
                    remaining_mask &= remaining_mask - 1;
                    let next_e = chunk.indices[s] as usize;
                    prefetch_read_l1(unsafe { self.entries.as_ptr().add(next_e) });
                    self.stage = VectorProbeStage::VerifyEntry {
                        entry_idx: next_e,
                        remaining_mask,
                    };
                    return Step::Pending;
                }
                self.advance_to_next_chunk(chunk.header.has_overflow(), n_chunks, mask)
            }
        }
    }
}

impl<'a, K, V, Q: ?Sized> F14VectorProbeJob<'a, '_, K, V, Q> {
    #[inline(always)]
    fn advance_to_next_chunk(
        &mut self,
        has_overflow: bool,
        n_chunks: usize,
        mask: usize,
    ) -> Step<Option<&'a V>> {
        self.probes += 1;
        if !has_overflow || self.probes >= n_chunks {
            return Step::Done(None);
        }
        self.c_idx = self.c_idx.wrapping_add(self.stride) & mask;
        // SAFETY: `self.c_idx < n_chunks`.
        prefetch_read_l1(unsafe { self.chunks.as_ptr().add(self.c_idx) });
        self.stage = VectorProbeStage::ScanChunk;
        Step::Pending
    }
}

impl<K: Eq + Hash, V: PartialEq, S: BuildHasher> PartialEq for F14VectorMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        if self.len() != other.len() {
            return false;
        }
        self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq, S: BuildHasher> Eq for F14VectorMap<K, V, S> {}

impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for F14VectorMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map()
            .entries(self.entries.iter().map(|(k, v)| (k, v)))
            .finish()
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for F14VectorMap<K, V, S> {
    fn from_iter<T: IntoIterator<Item = (K, V)>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        let mut map = Self::with_capacity_and_hasher(lower, S::default());
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> Extend<(K, V)> for F14VectorMap<K, V, S> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        self.reserve(lower);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<K, V, S> IntoIterator for F14VectorMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a, K, V, S> IntoIterator for &'a F14VectorMap<K, V, S> {
    type Item = &'a (K, V);
    type IntoIter = core::slice::Iter<'a, (K, V)>;
    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}
