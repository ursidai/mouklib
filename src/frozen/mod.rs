//! Exact immutable dictionaries for sparse 64-bit IDs.
//!
//! # Where It Shines
//! Build a [map](FrozenMapU64) of external IDs to offsets or a [set](FrozenSetU64) of allowed
//! IDs once and query it from many processes. Both open in place from an [image](crate::image).
//! The underlying [minimal perfect hash function](MphfU64) assigns one slot to each member.
//! A miss can name a valid slot too, so the map and set always compare the full stored key.
//!
//! # Where to Use What
//! Use a slice for dense IDs, [F14](crate::f14) for updates, [STree](crate::stree) for ordered
//! searches, or [BinaryFuse8](crate::filter::BinaryFuse8) for a smaller approximate set.
//! Construction sorts the key hashes and can be substantially slower than building an F14 map.
//!
//! # Example
//! ```
//! use mouklib::frozen::{FrozenMapU64, FrozenSetU64};
//! use mouklib::image::{Image, Mappable};
//!
//! let map = FrozenMapU64::try_from_pairs([(42, 0), (9, 18)])?;
//! let mut bytes = Vec::new();
//! map.write_image(&mut bytes)?;
//! let reopened = FrozenMapU64::from_image(&Image::copy_from(&bytes))?;
//! let mut out = [None; 3];
//! reopened.get_batch_into(&[9, 7, 42], &mut out);
//! assert_eq!(out, [Some(18), None, Some(0)]);
//! let set = FrozenSetU64::try_from_keys([0, u64::MAX])?;
//! assert!(set.contains(u64::MAX));
//! assert!(!set.contains(1));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

mod build;

use crate::amac::DEFAULT_LANES;
use crate::hash::mix64;
use crate::image::{ImageError, Load, Mappable, SharedSlice, Store};
use crate::prefetch::prefetch_read_l1;
use core::fmt;

/// Why a frozen dictionary could not be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BuildError {
    /// Two input keys are equal, even if their associated values agree.
    DuplicateKey,
    /// The remapping table supports at most `u32::MAX` keys.
    TooManyKeys,
    /// No collision-free placement was found within the deterministic retry budget.
    PlacementFailed,
}

impl fmt::Display for BuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::DuplicateKey => "duplicate key in frozen dictionary",
            Self::TooManyKeys => "too many keys for a frozen dictionary",
            Self::PlacementFailed => "could not find a collision-free placement",
        })
    }
}

impl std::error::Error for BuildError {}

// These functions (including mix64) define the on-disk routing format.
// Change all three image kinds if their behavior changes.
fn bucket_count(n: usize) -> usize {
    n.div_ceil(3)
}

fn extra_slots(n: usize) -> usize {
    n.div_ceil(100)
}

#[inline(always)]
fn reduce(hash: u64, count: usize) -> usize {
    ((hash as u128 * count as u128) >> 64) as usize
}

#[inline(always)]
fn position(hash: u64, pilot: u8, slots: usize) -> usize {
    let salt = (pilot as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    reduce((hash ^ salt).wrapping_mul(0xd6e8_feb8_6659_fd93), slots)
}

/// A minimal perfect hash function for a fixed set of distinct `u64` keys.
///
/// Based on [PtrHash (SEA 2025)](https://doi.org/10.4230/LIPIcs.SEA.2025.21).
/// A byte per bucket and a small overflow table cost about three bits per key.
/// This function stores no keys. Only use it by itself if membership is already known.
///
/// ```
/// use mouklib::frozen::MphfU64;
/// let keys = [500, 40, 2, 17];
/// let f = MphfU64::try_from_keys(keys)?;
/// let mut slots = keys.map(|k| f.index(k).unwrap());
/// slots.sort_unstable();
/// assert_eq!(slots, [0, 1, 2, 3]);
/// # Ok::<(), mouklib::frozen::BuildError>(())
/// ```
#[derive(Clone, Debug, Default)]
pub struct MphfU64 {
    len: usize,
    seed: u64,
    pilots: SharedSlice<u8>,
    remap: SharedSlice<u32>,
}

impl MphfU64 {
    /// Build from distinct keys in any order. See [`BuildError`] for construction limits.
    pub fn try_from_keys(keys: impl AsRef<[u64]>) -> Result<Self, BuildError> {
        Self::build(keys.as_ref(), |&k| k)
    }

    /// Number of keys in the original set.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the function has no slots.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes used by the two routing arrays, excluding headers and alignment padding.
    pub fn memory_bytes(&self) -> usize {
        self.pilots.len() + size_of_val(&self.remap[..])
    }

    /// A unique slot in `0..len()` for each original key. Returns `None` for an empty index.
    ///
    /// **An absent key also gets a slot** in a nonempty index. Use [`FrozenSetU64::contains`]
    /// for membership. Slots may change when the dictionary is rebuilt.
    #[inline]
    pub fn index(&self, key: u64) -> Option<usize> {
        if self.is_empty() {
            return None;
        }
        let hash = mix64(key ^ self.seed);
        let pilot = self.pilots[reduce(hash, self.pilots.len())];
        Some(self.resolve(hash, pilot))
    }

    #[inline(always)]
    fn resolve(&self, hash: u64, pilot: u8) -> usize {
        let slot = position(hash, pilot, self.len + self.remap.len());
        if slot < self.len {
            slot
        } else {
            // A corrupt image must not produce an out-of-range index.
            (self.remap[slot - self.len] as usize).min(self.len - 1)
        }
    }

    // Lookup depth is fixed, apart from the occasional overflow. Overlap
    // pilot reads first, then record reads, keeping all indexing checked.
    #[inline]
    fn batch<T, R: Copy>(
        &self,
        records: &[T],
        keys: &[u64],
        out: &mut [R],
        miss: R,
        check: impl Fn(&T, u64) -> R,
    ) {
        assert_eq!(keys.len(), out.len(), "one output per key");
        if self.is_empty() {
            out.fill(miss);
            return;
        }
        const LANES: usize = DEFAULT_LANES;
        let (groups, tail) = keys.as_chunks::<LANES>();
        let (dest, rest) = out.as_chunks_mut::<LANES>();
        for (keys, out) in groups.iter().zip(dest) {
            let lookups = keys.map(|key| {
                let hash = mix64(key ^ self.seed);
                let pilot = &self.pilots[reduce(hash, self.pilots.len())];
                prefetch_read_l1(pilot);
                (hash, pilot)
            });
            let candidates = lookups.map(|(hash, pilot)| {
                let row = &records[self.resolve(hash, *pilot)];
                prefetch_read_l1(row);
                row
            });
            for i in 0..LANES {
                out[i] = check(candidates[i], keys[i]);
            }
        }
        for (&k, value) in tail.iter().zip(rest) {
            *value = check(&records[self.index(k).unwrap()], k);
        }
    }
}

impl Mappable for MphfU64 {
    const KIND: [u8; 4] = *b"MPH1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.len as u64);
        out.word(self.seed);
        out.slice(&self.pilots);
        out.slice(&self.remap);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = from.size()?;
        if len > u32::MAX as usize || len.checked_add(extra_slots(len)).is_none() {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            len,
            seed: from.word()?,
            pilots: from.slice(bucket_count(len))?,
            remap: from.slice(extra_slots(len))?,
        })
    }
}

/// Exact, immutable map of sparse IDs to values. Cloning shares both arrays and records.
/// All 64-bit keys and values are valid, including zero and `u64::MAX`.
#[derive(Clone, Debug, Default)]
pub struct FrozenMapU64 {
    index: MphfU64,
    records: SharedSlice<[u64; 2]>,
}

impl FrozenMapU64 {
    /// Build from key/value pairs in any order. Repeated keys give [`BuildError::DuplicateKey`].
    pub fn try_from_pairs(pairs: impl AsRef<[(u64, u64)]>) -> Result<Self, BuildError> {
        let pairs = pairs.as_ref();
        let index = MphfU64::build(pairs, |&(k, _)| k)?;
        let mut records = vec![[0; 2]; pairs.len()];
        for &(k, v) in pairs {
            records[index.index(k).unwrap()] = [k, v];
        }
        Ok(Self {
            index,
            records: records.into(),
        })
    }

    /// Number of key/value pairs.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the map contains no keys.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Bytes in the keys, values and routing arrays, excluding headers and padding.
    pub fn memory_bytes(&self) -> usize {
        self.index.memory_bytes() + size_of_val(&self.records[..])
    }

    // Both words usually share a cache line. Let mixed hit/miss streams
    // load the value without waiting on the key comparison.
    #[inline(always)]
    fn check(&[k, v]: &[u64; 2], key: u64) -> Option<u64> {
        core::hint::select_unpredictable(k == key, Some(v), None)
    }

    /// Look up the value for an exact key.
    #[inline]
    pub fn get(&self, key: u64) -> Option<u64> {
        Self::check(&self.records[self.index.index(key)?], key)
    }

    /// Whether this exact key was present at construction.
    #[inline]
    pub fn contains_key(&self, key: u64) -> bool {
        self.get(key).is_some()
    }

    /// Look up keys in input order without allocating.
    ///
    /// # Panics
    /// If `keys` and `out` differ in length.
    pub fn get_batch_into(&self, keys: &[u64], out: &mut [Option<u64>]) {
        self.index
            .batch(&self.records, keys, out, None, Self::check);
    }

    /// Iterate in slot order, which can change on rebuild.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = (u64, u64)> + '_ {
        self.records.iter().map(|&[k, v]| (k, v))
    }
}

impl Mappable for FrozenMapU64 {
    const KIND: [u8; 4] = *b"FMP1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        self.index.store(out);
        out.slice(&self.records);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let index = MphfU64::load(from)?;
        let records = from.slice(index.len())?;
        Ok(Self { index, records })
    }
}

/// Exact, immutable set of sparse IDs. Stores one key per slot and no values.
#[derive(Clone, Debug, Default)]
pub struct FrozenSetU64 {
    index: MphfU64,
    keys: SharedSlice<u64>,
}

impl FrozenSetU64 {
    /// Build from distinct keys in any order. Repeated keys give [`BuildError::DuplicateKey`].
    pub fn try_from_keys(keys: impl AsRef<[u64]>) -> Result<Self, BuildError> {
        let keys = keys.as_ref();
        let index = MphfU64::try_from_keys(keys)?;
        let mut records = vec![0; keys.len()];
        for &key in keys {
            records[index.index(key).unwrap()] = key;
        }
        Ok(Self {
            index,
            keys: records.into(),
        })
    }

    /// Number of keys.
    pub fn len(&self) -> usize {
        self.index.len()
    }

    /// Whether the set contains no keys.
    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    /// Bytes in the keys and routing arrays, excluding headers and padding.
    pub fn memory_bytes(&self) -> usize {
        self.index.memory_bytes() + size_of_val(&self.keys[..])
    }

    /// Whether the full key is present.
    #[inline]
    pub fn contains(&self, key: u64) -> bool {
        self.index.index(key).is_some_and(|i| self.keys[i] == key)
    }

    /// Check membership in input order without allocating.
    ///
    /// # Panics
    /// If `keys` and `out` differ in length.
    pub fn contains_batch_into(&self, keys: &[u64], out: &mut [bool]) {
        self.index
            .batch(&self.keys, keys, out, false, |&k, key| k == key);
    }

    /// Iterate in slot order, which can change on rebuild.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u64> + '_ {
        self.keys.iter().copied()
    }
}

impl Mappable for FrozenSetU64 {
    const KIND: [u8; 4] = *b"FST1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        self.index.store(out);
        out.slice(&self.keys);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let index = MphfU64::load(from)?;
        let keys = from.slice(index.len())?;
        Ok(Self { index, keys })
    }
}
