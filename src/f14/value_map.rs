//! [`F14ValueMap`] and [`F14Set`]: **Split-Header F14** — combining Meta Folly F14's
//! zero-tombstone 14-way SIMD overflow-counter algorithm with a dense contiguous
//! `headers: Box<[ChunkHeader]>` metadata array for L3/dTLB locality!
//!
//! # Why Split-Header F14?
//! - **Zero Tombstones:** Deleting a key decrements overflow reference counts along its probe
//!   chain and clears its tag cleanly to `0x00` — zero tombstone buildup under infinite churn.
//! - **16× Denser Metadata (dTLB Win):** Keeping all 16-byte `ChunkHeader`s contiguous in
//!   `headers` (only 16 MiB for 8M entries!) means misses and tag scans stay hot in L3 cache
//!   with minimal dTLB pressure, while hits touch `slots[c_idx][s]` in a single indexed load.
//! - **Empty maps allocate zero heap memory.**
//! - **Built-in 16-lane AMAC / prefetched batch lookup** (`get_batch`, `get_batch_into`).

use core::borrow::Borrow;
use core::fmt;
use core::hash::{BuildHasher, Hash};
use core::mem::MaybeUninit;

use crate::amac::{AmacJob, DEFAULT_LANES, Step, run_amac_vec};
use crate::f14::{
    CHUNK_CAPACITY, ChunkHeader, MAX_LOAD_PER_CHUNK, chunks_for_capacity, make_stride, make_tag,
};
use crate::hash::{DefaultBuildHasher, hash_one};
use crate::prefetch::prefetch_read_l1;

/// 14 inline `(K, V)` slots corresponding to a single [`ChunkHeader`].
struct SlotGroup<K, V>([MaybeUninit<(K, V)>; CHUNK_CAPACITY]);

impl<K, V> SlotGroup<K, V> {
    #[inline]
    fn new_uninit() -> Self {
        Self([const { MaybeUninit::uninit() }; CHUNK_CAPACITY])
    }

    #[inline(always)]
    unsafe fn get_ref(&self, idx: usize) -> &(K, V) {
        debug_assert!(idx < CHUNK_CAPACITY);
        unsafe { self.0.get_unchecked(idx).assume_init_ref() }
    }

    #[inline(always)]
    unsafe fn get_mut(&mut self, idx: usize) -> &mut (K, V) {
        debug_assert!(idx < CHUNK_CAPACITY);
        unsafe { self.0.get_unchecked_mut(idx).assume_init_mut() }
    }

    #[inline(always)]
    unsafe fn take(&mut self, idx: usize) -> (K, V) {
        debug_assert!(idx < CHUNK_CAPACITY);
        unsafe { self.0.get_unchecked(idx).assume_init_read() }
    }
}

/// Zero-tombstone 14-way SIMD Split-Header F14 hash map.
///
/// # Where It Shines
/// - **High-Churn Workloads (Insert + Delete):** Beats SwissTable (`hashbrown`) on steady-state
///   delete/insert churn because overflow reference counters eliminate tombstones completely.
/// - **Large Working Sets & Tail Latency:** Separating dense 16-byte SIMD headers from inline
///   slot groups minimizes dTLB pressure on misses and delivers dramatically tighter worst-case
///   lookup latencies on 200+ MiB tables.
/// - **Batch Probing:** [`F14ValueMap::get_batch_into`] pipelines 16 prefetches across headers
///   and matched slot cache lines.
///
/// # Example
/// ```
/// use mouklib::f14::F14ValueMap;
///
/// let mut map = F14ValueMap::new();
/// map.insert("alpha", 10u64);
/// map.insert("beta", 20u64);
/// assert_eq!(map.get(&"alpha"), Some(&10));
/// assert_eq!(map.remove(&"alpha"), Some(10));
/// assert_eq!(map.get(&"alpha"), None);
/// ```
pub struct F14ValueMap<K, V, S = DefaultBuildHasher> {
    /// Dense 16-byte-aligned SIMD chunk headers (16 bytes per 14 slots -> tiny L3/dTLB footprint).
    headers: Box<[ChunkHeader]>,
    /// Parallel array of 14-slot inline `(K, V)` groups.
    slots: Box<[SlotGroup<K, V>]>,
    len: usize,
    hash_builder: S,
}

impl<K, V> F14ValueMap<K, V, DefaultBuildHasher> {
    /// Create an empty map without allocating.
    #[inline]
    pub fn new() -> Self {
        Self::with_hasher(DefaultBuildHasher::default())
    }

    /// Create an empty map pre-sized for at least `capacity` elements without reallocating.
    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K, V> Default for F14ValueMap<K, V, DefaultBuildHasher> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K, V, S> F14ValueMap<K, V, S> {
    /// Create an empty map with a custom `BuildHasher`, without allocating.
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            headers: Box::new([]),
            slots: Box::new([]),
            len: 0,
            hash_builder,
        }
    }

    /// Create an empty map with pre-allocated capacity and custom `BuildHasher`.
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        let n_chunks = chunks_for_capacity(capacity);
        let (headers, slots) = allocate_table(n_chunks);
        Self {
            headers,
            slots,
            len: 0,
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

    /// Maximum number of elements the map can hold before growing (`9 / 14 = 64.3%` load factor).
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.headers.len() * MAX_LOAD_PER_CHUNK
    }

    /// Number of 14-slot chunks currently allocated.
    #[inline(always)]
    pub fn num_chunks(&self) -> usize {
        self.headers.len()
    }

    #[inline(always)]
    pub fn hasher(&self) -> &S {
        &self.hash_builder
    }

    /// Remove all entries, retaining allocated tables.
    pub fn clear(&mut self) {
        if self.len == 0 {
            return;
        }
        let drop_items = core::mem::needs_drop::<(K, V)>();
        for (hdr, grp) in self.headers.iter_mut().zip(self.slots.iter_mut()) {
            if drop_items {
                let mut occ = hdr.match_occupied();
                while occ != 0 {
                    let idx = occ.trailing_zeros() as usize;
                    occ &= occ - 1;
                    // SAFETY: `occ` bitmask tracks live initialized slots.
                    unsafe {
                        grp.0.get_unchecked_mut(idx).assume_init_drop();
                    }
                }
            }
            *hdr = ChunkHeader::empty();
        }
        self.len = 0;
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            headers: &self.headers,
            slots: &self.slots,
            chunk_idx: 0,
            occ_mask: if self.headers.is_empty() {
                0
            } else {
                self.headers[0].match_occupied()
            },
            remaining: self.len,
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        let occ_mask = if self.headers.is_empty() {
            0
        } else {
            self.headers[0].match_occupied()
        };
        IterMut {
            headers: self.headers.as_ptr(),
            slots: self.slots.as_mut_ptr(),
            num_chunks: self.headers.len(),
            chunk_idx: 0,
            occ_mask,
            remaining: self.len,
            _marker: core::marker::PhantomData,
        }
    }

    #[inline]
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> {
        self.iter().map(|(k, _)| k)
    }

    #[inline]
    pub fn values(&self) -> impl ExactSizeIterator<Item = &V> {
        self.iter().map(|(_, v)| v)
    }
}

impl<K: Eq + Hash, V, S: BuildHasher> F14ValueMap<K, V, S> {
    pub fn reserve(&mut self, additional: usize) {
        let needed = self.len.checked_add(additional).expect("capacity overflow");
        if needed > self.capacity() {
            self.rehash(chunks_for_capacity(needed));
        }
    }

    #[inline(always)]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get_key_value(key).map(|(_, v)| v)
    }

    #[inline(always)]
    pub fn get_key_value<Q>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let n_chunks = self.headers.len();
        if n_chunks == 0 {
            return None;
        }
        let h = hash_one(&self.hash_builder, key);
        let tag = make_tag(h);
        let mask = n_chunks - 1;
        let mut c_idx = (h as usize) & mask;

        // Fast path: check home chunk first (95%+ of all lookups finish here!).
        // SAFETY: `c_idx <= mask < n_chunks`.
        let hdr0 = unsafe { self.headers.get_unchecked(c_idx) };
        let mut m = hdr0.match_tag(tag);
        if m != 0 {
            let grp0 = unsafe { self.slots.get_unchecked(c_idx) };
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let kv = unsafe { grp0.get_ref(s) };
                if kv.0.borrow() == key {
                    return Some((&kv.0, &kv.1));
                }
            }
        }
        if !hdr0.has_overflow() {
            return None;
        }

        // Slow path: follow double-hashing overflow chain.
        let stride = make_stride(h);
        for _ in 1..n_chunks {
            c_idx = c_idx.wrapping_add(stride) & mask;
            let hdr = unsafe { self.headers.get_unchecked(c_idx) };
            let mut om = hdr.match_tag(tag);
            if om != 0 {
                let grp = unsafe { self.slots.get_unchecked(c_idx) };
                while om != 0 {
                    let s = om.trailing_zeros() as usize;
                    om &= om - 1;
                    let kv = unsafe { grp.get_ref(s) };
                    if kv.0.borrow() == key {
                        return Some((&kv.0, &kv.1));
                    }
                }
            }
            if !hdr.has_overflow() {
                return None;
            }
        }
        None
    }

    #[inline(always)]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let n_chunks = self.headers.len();
        if n_chunks == 0 {
            return None;
        }
        let h = hash_one(&self.hash_builder, key);
        let tag = make_tag(h);
        let mask = n_chunks - 1;
        let mut c_idx = (h as usize) & mask;

        // Fast path: check home chunk first (95%+ of all lookups finish here!).
        // SAFETY: `c_idx <= mask < n_chunks`.
        let hdr0 = unsafe { self.headers.get_unchecked(c_idx) };
        let mut m = hdr0.match_tag(tag);
        if m != 0 {
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                if unsafe { self.slots.get_unchecked(c_idx).get_ref(s) }
                    .0
                    .borrow()
                    == key
                {
                    return Some(&mut unsafe { self.slots.get_unchecked_mut(c_idx).get_mut(s) }.1);
                }
            }
        }
        if !hdr0.has_overflow() {
            return None;
        }

        let stride = make_stride(h);
        for _ in 1..n_chunks {
            c_idx = c_idx.wrapping_add(stride) & mask;
            let hdr = unsafe { self.headers.get_unchecked(c_idx) };
            let mut om = hdr.match_tag(tag);
            while om != 0 {
                let s = om.trailing_zeros() as usize;
                om &= om - 1;
                if unsafe { self.slots.get_unchecked(c_idx).get_ref(s) }
                    .0
                    .borrow()
                    == key
                {
                    return Some(&mut unsafe { self.slots.get_unchecked_mut(c_idx).get_mut(s) }.1);
                }
            }
            if !hdr.has_overflow() {
                return None;
            }
        }
        None
    }

    /// Retains only the elements specified by the predicate, decrementing F14 overflow
    /// counters cleanly for every removed entry (zero tombstones).
    pub fn retain<F>(&mut self, mut f: F)
    where
        F: FnMut(&K, &mut V) -> bool,
    {
        let n_chunks = self.headers.len();
        if self.len == 0 || n_chunks == 0 {
            return;
        }
        let mask = n_chunks - 1;
        for c_idx in 0..n_chunks {
            let mut occ = unsafe { self.headers.get_unchecked(c_idx) }.match_occupied();
            while occ != 0 {
                let s = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                let keep = {
                    let kv = unsafe { self.slots.get_unchecked_mut(c_idx).get_mut(s) };
                    f(&kv.0, &mut kv.1)
                };
                if !keep {
                    let kv = unsafe { self.slots.get_unchecked_mut(c_idx).take(s) };
                    let hdr = unsafe { self.headers.get_unchecked_mut(c_idx) };
                    hdr.tags[s] = 0;
                    hdr.occupied -= 1;
                    self.len -= 1;

                    let h = hash_one(&self.hash_builder, &kv.0);
                    let home = (h as usize) & mask;
                    if home != c_idx {
                        let stride = make_stride(h);
                        let mut walk = home;
                        while walk != c_idx {
                            unsafe { self.headers.get_unchecked_mut(walk) }.dec_overflow();
                            walk = walk.wrapping_add(stride) & mask;
                        }
                    }
                    drop(kv);
                }
            }
        }
    }

    #[inline(always)]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.get(key).is_some()
    }

    /// Insert `(key, value)` with fast-path home-chunk insertion and zero-tombstone overflow tracking.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        if self.len >= self.capacity() {
            let new_chunks = if self.headers.is_empty() {
                1
            } else {
                self.headers.len() * 2
            };
            self.rehash(new_chunks);
        }

        let h = hash_one(&self.hash_builder, &key);
        let tag = make_tag(h);
        let n_chunks = self.headers.len();
        let mask = n_chunks - 1;
        let home = (h as usize) & mask;

        // Fast path: check home chunk first!
        let hdr0 = unsafe { self.headers.get_unchecked(home) };
        let mut m0 = hdr0.match_tag(tag);
        while m0 != 0 {
            let s = m0.trailing_zeros() as usize;
            m0 &= m0 - 1;
            let kv = unsafe { self.slots.get_unchecked_mut(home).get_mut(s) };
            if kv.0 == key {
                return Some(core::mem::replace(&mut kv.1, value));
            }
        }
        if !hdr0.has_overflow()
            && let Some(empty_s) = hdr0.first_empty_slot()
        {
            let hdr_mut = unsafe { self.headers.get_unchecked_mut(home) };
            hdr_mut.tags[empty_s] = tag;
            hdr_mut.occupied += 1;
            unsafe { self.slots.get_unchecked_mut(home) }.0[empty_s].write((key, value));
            self.len += 1;
            return None;
        }

        // General path: home chunk either has overflow or is full.
        let stride = make_stride(h);
        let mut first_empty: Option<(usize, usize, usize)> =
            hdr0.first_empty_slot().map(|s| (home, s, 0usize));
        let mut c_idx = home.wrapping_add(stride) & mask;

        for depth in 1..n_chunks {
            let hdr = unsafe { self.headers.get_unchecked(c_idx) };
            let mut m = hdr.match_tag(tag);
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let kv = unsafe { self.slots.get_unchecked_mut(c_idx).get_mut(s) };
                if kv.0 == key {
                    return Some(core::mem::replace(&mut kv.1, value));
                }
            }
            if first_empty.is_none()
                && let Some(empty_s) = hdr.first_empty_slot()
            {
                first_empty = Some((c_idx, empty_s, depth));
            }
            if !hdr.has_overflow() && first_empty.is_some() {
                break;
            }
            c_idx = c_idx.wrapping_add(stride) & mask;
        }

        let (target_chunk, target_slot, target_depth) =
            first_empty.expect("F14 load factor guarantees at least one empty slot");
        let mut walk = home;
        for _ in 0..target_depth {
            unsafe { self.headers.get_unchecked_mut(walk) }.inc_overflow();
            walk = walk.wrapping_add(stride) & mask;
        }
        let hdr_dst = unsafe { self.headers.get_unchecked_mut(target_chunk) };
        hdr_dst.tags[target_slot] = tag;
        hdr_dst.occupied += 1;
        unsafe { self.slots.get_unchecked_mut(target_chunk) }.0[target_slot].write((key, value));
        self.len += 1;
        None
    }

    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.remove_entry(key).map(|(_, v)| v)
    }

    #[inline]
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let n_chunks = self.headers.len();
        if n_chunks == 0 {
            return None;
        }
        let h = hash_one(&self.hash_builder, key);
        let tag = make_tag(h);
        let mask = n_chunks - 1;
        let home = (h as usize) & mask;

        // Fast path: check home chunk (`depth == 0`, zero overflow decrement!).
        let hdr0 = unsafe { self.headers.get_unchecked(home) };
        let mut m0 = hdr0.match_tag(tag);
        while m0 != 0 {
            let s = m0.trailing_zeros() as usize;
            m0 &= m0 - 1;
            if unsafe { self.slots.get_unchecked(home).get_ref(s) }
                .0
                .borrow()
                == key
            {
                let hdr_mut = unsafe { self.headers.get_unchecked_mut(home) };
                hdr_mut.tags[s] = 0;
                hdr_mut.occupied -= 1;
                self.len -= 1;
                return Some(unsafe { self.slots.get_unchecked_mut(home).take(s) });
            }
        }
        if !hdr0.has_overflow() {
            return None;
        }

        let stride = make_stride(h);
        let mut c_idx = home.wrapping_add(stride) & mask;
        for depth in 1..n_chunks {
            let hdr = unsafe { self.headers.get_unchecked(c_idx) };
            let mut m = hdr.match_tag(tag);
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                if unsafe { self.slots.get_unchecked(c_idx).get_ref(s) }
                    .0
                    .borrow()
                    == key
                {
                    let hdr_mut = unsafe { self.headers.get_unchecked_mut(c_idx) };
                    hdr_mut.tags[s] = 0;
                    hdr_mut.occupied -= 1;
                    let kv = unsafe { self.slots.get_unchecked_mut(c_idx).take(s) };
                    let mut walk = home;
                    for _ in 0..depth {
                        unsafe { self.headers.get_unchecked_mut(walk) }.dec_overflow();
                        walk = walk.wrapping_add(stride) & mask;
                    }
                    self.len -= 1;
                    return Some(kv);
                }
            }
            if !hdr.has_overflow() {
                return None;
            }
            c_idx = c_idx.wrapping_add(stride) & mask;
        }
        None
    }

    /// Entry API for in-place lookup/insert without hashing twice.
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, S> {
        if self.len >= self.capacity() {
            let new_chunks = if self.headers.is_empty() {
                1
            } else {
                self.headers.len() * 2
            };
            self.rehash(new_chunks);
        }

        let h = hash_one(&self.hash_builder, &key);
        let tag = make_tag(h);
        let n_chunks = self.headers.len();
        let mask = n_chunks - 1;
        let stride = make_stride(h);
        let home = (h as usize) & mask;

        let mut c_idx = home;
        let mut first_empty: Option<(usize, usize, usize)> = None;

        for depth in 0..n_chunks {
            let hdr = &self.headers[c_idx];
            let mut m = hdr.match_tag(tag);
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                if unsafe { self.slots[c_idx].get_ref(s) }.0 == key {
                    return Entry::Occupied(OccupiedEntry {
                        map: self,
                        home,
                        stride,
                        chunk_idx: c_idx,
                        slot_idx: s,
                        depth,
                    });
                }
            }
            if first_empty.is_none()
                && let Some(empty_s) = hdr.first_empty_slot()
            {
                first_empty = Some((c_idx, empty_s, depth));
            }
            if !hdr.has_overflow() && first_empty.is_some() {
                break;
            }
            c_idx = c_idx.wrapping_add(stride) & mask;
        }

        let (target_chunk, target_slot, target_depth) =
            first_empty.expect("F14 load factor guarantees an empty slot");

        Entry::Vacant(VacantEntry {
            map: self,
            key,
            tag,
            home,
            stride,
            target_chunk,
            target_slot,
            target_depth,
        })
    }

    /// Two-stage 16-lane software-prefetched batch lookup:
    /// Stage 1 prefetches dense `headers[c_idx]` (16-way parallel L3/DRAM prefetch),
    /// Stage 2 runs SSE2 SIMD tag matching and prefetches ONLY the exact matching `slots[c_idx][s]`!
    pub fn get_batch_into<'a, Q>(&'a self, keys: &[Q], out: &mut [Option<&'a V>])
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        assert_eq!(keys.len(), out.len());
        let n_chunks = self.headers.len();
        if n_chunks == 0 {
            out.fill(None);
            return;
        }
        let n = keys.len();
        let mask = n_chunks - 1;
        const P: usize = 16;
        let mut hashes = [0u64; P];
        let mut c_idxs = [0usize; P];
        let mut masks = [0u32; P];
        let mut i = 0usize;

        while i + P <= n {
            // Stage 1: Hash 16 keys and prefetch 16 dense headers in parallel.
            for j in 0..P {
                let h = hash_one(&self.hash_builder, unsafe { keys.get_unchecked(i + j) });
                let c = (h as usize) & mask;
                hashes[j] = h;
                c_idxs[j] = c;
                prefetch_read_l1(unsafe { self.headers.as_ptr().add(c) });
            }
            // Stage 2: Match 14-way SSE2 tags on all 16 headers and prefetch ONLY matched slot lines!
            for j in 0..P {
                let c = c_idxs[j];
                let tag = make_tag(hashes[j]);
                let m = unsafe { self.headers.get_unchecked(c) }.match_tag(tag);
                masks[j] = m;
                if m != 0 {
                    let s = m.trailing_zeros() as usize;
                    prefetch_read_l1(unsafe { self.slots.get_unchecked(c).0.as_ptr().add(s) });
                }
            }
            // Stage 3: Verify matched keys (and rare overflow chains).
            for j in 0..P {
                let key = unsafe { keys.get_unchecked(i + j) };
                let mut c_idx = c_idxs[j];
                let mut m = masks[j];
                let mut found = None;
                if m != 0 {
                    let grp = unsafe { self.slots.get_unchecked(c_idx) };
                    while m != 0 {
                        let s = m.trailing_zeros() as usize;
                        m &= m - 1;
                        let kv = unsafe { grp.get_ref(s) };
                        if kv.0.borrow() == key {
                            found = Some(&kv.1);
                            break;
                        }
                    }
                }
                if found.is_none() && unsafe { self.headers.get_unchecked(c_idx) }.has_overflow() {
                    let h = hashes[j];
                    let tag = make_tag(h);
                    let stride = make_stride(h);
                    for _ in 1..n_chunks {
                        c_idx = c_idx.wrapping_add(stride) & mask;
                        let hdr = unsafe { self.headers.get_unchecked(c_idx) };
                        let mut om = hdr.match_tag(tag);
                        if om != 0 {
                            let grp = unsafe { self.slots.get_unchecked(c_idx) };
                            while om != 0 {
                                let s = om.trailing_zeros() as usize;
                                om &= om - 1;
                                let kv = unsafe { grp.get_ref(s) };
                                if kv.0.borrow() == key {
                                    found = Some(&kv.1);
                                    break;
                                }
                            }
                        }
                        if found.is_some() || !hdr.has_overflow() {
                            break;
                        }
                    }
                }
                unsafe { *out.get_unchecked_mut(i + j) = found };
            }
            i += P;
        }
        while i < n {
            out[i] = self.get(&keys[i]);
            i += 1;
        }
    }

    pub fn get_batch<'a, Q>(&'a self, keys: &[Q]) -> Vec<Option<&'a V>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        if self.headers.is_empty() {
            return vec![None; keys.len()];
        }
        run_amac_vec::<DEFAULT_LANES, _, _, _>(keys, |k| self.make_amac_probe(k))
    }

    #[inline(always)]
    fn make_amac_probe<'a, 'q, Q>(&'a self, key: &'q Q) -> F14ValueProbeJob<'a, 'q, K, V, Q>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let h = hash_one(&self.hash_builder, key);
        let mask = self.headers.len() - 1;
        let c_idx = (h as usize) & mask;
        prefetch_read_l1(unsafe { self.headers.as_ptr().add(c_idx) });
        F14ValueProbeJob {
            headers: &self.headers,
            slots: &self.slots,
            key,
            tag: make_tag(h),
            stride: make_stride(h),
            c_idx,
            probes: 0,
            primed: false,
        }
    }

    fn rehash(&mut self, new_num_chunks: usize) {
        debug_assert!(new_num_chunks.is_power_of_two());
        debug_assert!(new_num_chunks * MAX_LOAD_PER_CHUNK >= self.len);

        let (mut new_headers, mut new_slots) = allocate_table::<K, V>(new_num_chunks);
        let mask = new_num_chunks - 1;

        for (old_hdr, old_grp) in self.headers.iter_mut().zip(self.slots.iter_mut()) {
            let mut occ = old_hdr.match_occupied();
            while occ != 0 {
                let s = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                old_hdr.tags[s] = 0;
                // SAFETY: `s` is initialized; tag cleared above.
                let kv = unsafe { old_grp.take(s) };
                let h = hash_one(&self.hash_builder, &kv.0);
                let tag = make_tag(h);
                let stride = make_stride(h);
                let mut c_idx = (h as usize) & mask;
                loop {
                    let dst_hdr = unsafe { new_headers.get_unchecked_mut(c_idx) };
                    if let Some(empty_s) = dst_hdr.first_empty_slot() {
                        dst_hdr.tags[empty_s] = tag;
                        dst_hdr.occupied += 1;
                        unsafe { new_slots.get_unchecked_mut(c_idx) }.0[empty_s].write(kv);
                        break;
                    }
                    dst_hdr.inc_overflow();
                    c_idx = c_idx.wrapping_add(stride) & mask;
                }
            }
        }
        self.headers = new_headers;
        self.slots = new_slots;
    }
}

struct F14ValueProbeJob<'a, 'q, K, V, Q: ?Sized> {
    headers: &'a [ChunkHeader],
    slots: &'a [SlotGroup<K, V>],
    key: &'q Q,
    tag: u8,
    stride: usize,
    c_idx: usize,
    probes: usize,
    primed: bool,
}

impl<'a, K, V, Q> AmacJob for F14ValueProbeJob<'a, '_, K, V, Q>
where
    K: Borrow<Q>,
    Q: Eq + ?Sized,
{
    type Output = Option<&'a V>;

    #[inline(always)]
    fn step(&mut self) -> Step<Self::Output> {
        if !self.primed {
            self.primed = true;
            return Step::Pending;
        }
        let n_chunks = self.headers.len();
        let mask = n_chunks - 1;
        let hdr = unsafe { self.headers.get_unchecked(self.c_idx) };
        let mut m = hdr.match_tag(self.tag);
        if m != 0 {
            let grp = unsafe { self.slots.get_unchecked(self.c_idx) };
            while m != 0 {
                let s = m.trailing_zeros() as usize;
                m &= m - 1;
                let kv = unsafe { grp.get_ref(s) };
                if kv.0.borrow() == self.key {
                    return Step::Done(Some(&kv.1));
                }
            }
        }
        self.probes += 1;
        if !hdr.has_overflow() || self.probes >= n_chunks {
            return Step::Done(None);
        }
        self.c_idx = self.c_idx.wrapping_add(self.stride) & mask;
        prefetch_read_l1(unsafe { self.headers.as_ptr().add(self.c_idx) });
        Step::Pending
    }
}

/// Entry API for [`F14ValueMap`].
pub enum Entry<'a, K, V, S = DefaultBuildHasher> {
    Occupied(OccupiedEntry<'a, K, V, S>),
    Vacant(VacantEntry<'a, K, V, S>),
}

impl<'a, K, V, S> Entry<'a, K, V, S> {
    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(default),
        }
    }

    #[inline]
    pub fn or_insert_with<F: FnOnce() -> V>(self, default: F) -> &'a mut V {
        match self {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(default()),
        }
    }

    #[inline]
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        match self {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(V::default()),
        }
    }

    #[inline]
    pub fn and_modify<F: FnOnce(&mut V)>(mut self, f: F) -> Self {
        if let Entry::Occupied(ref mut e) = self {
            f(e.get_mut());
        }
        self
    }
}

pub struct OccupiedEntry<'a, K, V, S = DefaultBuildHasher> {
    map: &'a mut F14ValueMap<K, V, S>,
    home: usize,
    stride: usize,
    chunk_idx: usize,
    slot_idx: usize,
    depth: usize,
}

impl<'a, K, V, S> OccupiedEntry<'a, K, V, S> {
    #[inline]
    pub fn key(&self) -> &K {
        &unsafe {
            self.map
                .slots
                .get_unchecked(self.chunk_idx)
                .get_ref(self.slot_idx)
        }
        .0
    }

    #[inline]
    pub fn get(&self) -> &V {
        &unsafe {
            self.map
                .slots
                .get_unchecked(self.chunk_idx)
                .get_ref(self.slot_idx)
        }
        .1
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        &mut unsafe {
            self.map
                .slots
                .get_unchecked_mut(self.chunk_idx)
                .get_mut(self.slot_idx)
        }
        .1
    }

    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        &mut unsafe {
            self.map
                .slots
                .get_unchecked_mut(self.chunk_idx)
                .get_mut(self.slot_idx)
        }
        .1
    }

    #[inline]
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    #[inline]
    pub fn remove(self) -> V {
        self.remove_entry().1
    }

    #[inline]
    pub fn remove_entry(self) -> (K, V) {
        let mask = self.map.headers.len() - 1;
        let hdr = unsafe { self.map.headers.get_unchecked_mut(self.chunk_idx) };
        hdr.tags[self.slot_idx] = 0;
        hdr.occupied -= 1;
        let kv = unsafe {
            self.map
                .slots
                .get_unchecked_mut(self.chunk_idx)
                .take(self.slot_idx)
        };
        let mut walk = self.home;
        for _ in 0..self.depth {
            unsafe { self.map.headers.get_unchecked_mut(walk) }.dec_overflow();
            walk = walk.wrapping_add(self.stride) & mask;
        }
        self.map.len -= 1;
        kv
    }
}

pub struct VacantEntry<'a, K, V, S = DefaultBuildHasher> {
    map: &'a mut F14ValueMap<K, V, S>,
    key: K,
    tag: u8,
    home: usize,
    stride: usize,
    target_chunk: usize,
    target_slot: usize,
    target_depth: usize,
}

impl<'a, K, V, S> VacantEntry<'a, K, V, S> {
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        let mask = self.map.headers.len() - 1;
        let mut walk = self.home;
        for _ in 0..self.target_depth {
            unsafe { self.map.headers.get_unchecked_mut(walk) }.inc_overflow();
            walk = walk.wrapping_add(self.stride) & mask;
        }
        let hdr = &mut self.map.headers[self.target_chunk];
        hdr.tags[self.target_slot] = self.tag;
        hdr.occupied += 1;
        let grp = &mut self.map.slots[self.target_chunk];
        grp.0[self.target_slot].write((self.key, value));
        self.map.len += 1;
        &mut unsafe { grp.get_mut(self.target_slot) }.1
    }
}

impl<K, V, S> Drop for F14ValueMap<K, V, S> {
    fn drop(&mut self) {
        if !core::mem::needs_drop::<(K, V)>() || self.len == 0 {
            return;
        }
        for (hdr, grp) in self.headers.iter().zip(self.slots.iter_mut()) {
            let mut occ = hdr.match_occupied();
            while occ != 0 {
                let s = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                unsafe {
                    grp.0.get_unchecked_mut(s).assume_init_drop();
                }
            }
        }
    }
}

impl<K: Clone, V: Clone, S: Clone> Clone for F14ValueMap<K, V, S> {
    fn clone(&self) -> Self {
        let (mut new_headers, mut new_slots) = allocate_table::<K, V>(self.headers.len());
        for ((sh, sg), (dh, dg)) in self
            .headers
            .iter()
            .zip(self.slots.iter())
            .zip(new_headers.iter_mut().zip(new_slots.iter_mut()))
        {
            *dh = *sh;
            let mut occ = sh.match_occupied();
            while occ != 0 {
                let s = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                let kv = unsafe { sg.get_ref(s) }.clone();
                dg.0[s].write(kv);
            }
        }
        Self {
            headers: new_headers,
            slots: new_slots,
            len: self.len,
            hash_builder: self.hash_builder.clone(),
        }
    }
}

impl<K: Eq + Hash, V: PartialEq, S: BuildHasher> PartialEq for F14ValueMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        if self.len != other.len {
            return false;
        }
        self.iter().all(|(k, v)| other.get(k) == Some(v))
    }
}

impl<K: Eq + Hash, V: Eq, S: BuildHasher> Eq for F14ValueMap<K, V, S> {}

impl<K: fmt::Debug, V: fmt::Debug, S> fmt::Debug for F14ValueMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for F14ValueMap<K, V, S> {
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

impl<K: Eq + Hash, V, S: BuildHasher> Extend<(K, V)> for F14ValueMap<K, V, S> {
    fn extend<T: IntoIterator<Item = (K, V)>>(&mut self, iter: T) {
        let iter = iter.into_iter();
        let (lower, _) = iter.size_hint();
        self.reserve(lower);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

pub struct Iter<'a, K, V> {
    headers: &'a [ChunkHeader],
    slots: &'a [SlotGroup<K, V>],
    chunk_idx: usize,
    occ_mask: u32,
    remaining: usize,
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.occ_mask == 0 {
            self.chunk_idx += 1;
            if self.chunk_idx >= self.headers.len() {
                return None;
            }
            self.occ_mask = self.headers[self.chunk_idx].match_occupied();
        }
        let s = self.occ_mask.trailing_zeros() as usize;
        self.occ_mask &= self.occ_mask - 1;
        self.remaining -= 1;
        let kv = unsafe { self.slots.get_unchecked(self.chunk_idx).get_ref(s) };
        Some((&kv.0, &kv.1))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}

pub struct IterMut<'a, K, V> {
    headers: *const ChunkHeader,
    slots: *mut SlotGroup<K, V>,
    num_chunks: usize,
    chunk_idx: usize,
    occ_mask: u32,
    remaining: usize,
    _marker: core::marker::PhantomData<&'a mut (K, V)>,
}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.occ_mask == 0 {
            self.chunk_idx += 1;
            if self.chunk_idx >= self.num_chunks {
                return None;
            }
            self.occ_mask = unsafe { (*self.headers.add(self.chunk_idx)).match_occupied() };
        }
        let s = self.occ_mask.trailing_zeros() as usize;
        self.occ_mask &= self.occ_mask - 1;
        self.remaining -= 1;
        let kv = unsafe { (*self.slots.add(self.chunk_idx)).get_mut(s) };
        Some((&kv.0, &mut kv.1))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {}

pub struct IntoIter<K, V> {
    headers: Box<[ChunkHeader]>,
    slots: Box<[SlotGroup<K, V>]>,
    chunk_idx: usize,
    occ_mask: u32,
    remaining: usize,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.occ_mask == 0 {
            self.chunk_idx += 1;
            if self.chunk_idx >= self.headers.len() {
                return None;
            }
            self.occ_mask = self.headers[self.chunk_idx].match_occupied();
        }
        let s = self.occ_mask.trailing_zeros() as usize;
        self.occ_mask &= self.occ_mask - 1;
        self.remaining -= 1;
        self.headers[self.chunk_idx].tags[s] = 0;
        Some(unsafe { self.slots.get_unchecked_mut(self.chunk_idx).take(s) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {}

impl<K, V> Drop for IntoIter<K, V> {
    fn drop(&mut self) {
        if core::mem::needs_drop::<(K, V)>() {
            for _ in self {}
        }
    }
}

impl<K, V, S> IntoIterator for F14ValueMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    fn into_iter(mut self) -> Self::IntoIter {
        let headers = core::mem::take(&mut self.headers);
        let slots = core::mem::take(&mut self.slots);
        let remaining = self.len;
        self.len = 0;
        let occ_mask = if headers.is_empty() {
            0
        } else {
            headers[0].match_occupied()
        };
        IntoIter {
            headers,
            slots,
            chunk_idx: 0,
            occ_mask,
            remaining,
        }
    }
}

impl<'a, K, V, S> IntoIterator for &'a F14ValueMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

type TableParts<K, V> = (Box<[ChunkHeader]>, Box<[SlotGroup<K, V>]>);

fn allocate_table<K, V>(n: usize) -> TableParts<K, V> {
    if n == 0 {
        return (Box::new([]), Box::new([]));
    }
    let headers = vec![ChunkHeader::empty(); n].into_boxed_slice();
    let mut slots = Vec::with_capacity(n);
    for _ in 0..n {
        slots.push(SlotGroup::new_uninit());
    }
    (headers, slots.into_boxed_slice())
}

/// Zero-tombstone 14-way SIMD hash set backed by [`F14ValueMap<K, (), S>`].
#[derive(Clone, Debug)]
pub struct F14Set<K, S = DefaultBuildHasher> {
    map: F14ValueMap<K, (), S>,
}

impl<K: Eq + Hash, S: BuildHasher> PartialEq for F14Set<K, S> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Eq + Hash, S: BuildHasher> Eq for F14Set<K, S> {}

impl<K> F14Set<K, DefaultBuildHasher> {
    #[inline]
    pub fn new() -> Self {
        Self {
            map: F14ValueMap::new(),
        }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: F14ValueMap::with_capacity(capacity),
        }
    }
}

impl<K> Default for F14Set<K, DefaultBuildHasher> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash, S: BuildHasher> F14Set<K, S> {
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            map: F14ValueMap::with_hasher(hash_builder),
        }
    }

    #[inline]
    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        Self {
            map: F14ValueMap::with_capacity_and_hasher(capacity, hash_builder),
        }
    }

    /// Retains only the elements specified by the predicate.
    pub fn retain<F: FnMut(&K) -> bool>(&mut self, mut f: F) {
        self.map.retain(|k, _| f(k));
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        self.map.insert(value, ()).is_none()
    }

    #[inline]
    pub fn contains<Q>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(value)
    }

    #[inline]
    pub fn remove<Q>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.remove(value).is_some()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.map.clear();
    }

    #[inline]
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &K> {
        self.map.keys()
    }
}
