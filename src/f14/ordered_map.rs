//! [`F14OrderedMap`]: hashed $O(1)$ lookups, but iteration **in ascending key order** — never in
//! an order that depends on the hasher or on what was inserted or removed before.
//!
//! # Why a type of its own on top of [`F14VectorMap`]?
//! - **On top**, because the dense vector already is the right layout: a lookup waits for two
//!   lines (index chunk, entry) where an index of slot numbers in an [`crate::f14::F14ValueMap`]
//!   waits for three, and [`F14VectorMap::warm`] can overlap the waits of both.
//! - **Of its own**, because order has to be a promise of the type. `F14VectorMap::iter` runs in
//!   the order swap-removes left behind; one such loop in a deterministic program is a bug that
//!   shows on another run or machine. No method of this type, `Debug` and the order in which
//!   [`F14OrderedMap::retain`] asks included, reveals that order.
//!
//! # What Iteration Costs
//! The map knows whether its entries happen to be in ascending order. They are after ascending
//! insertions (ids from a counter) and after [`F14OrderedMap::sort`]; iteration is then a scan of
//! a slice. Otherwise each `iter` allocates one pointer per entry and sorts these. Where every
//! change is followed by a full ordered scan, use a `BTreeMap`.

use core::borrow::Borrow;
use core::fmt;
use core::hash::{BuildHasher, Hash};
use core::ops::Index;

use crate::f14::F14VectorMap;
use crate::hash::DefaultBuildHasher;

/// Hash map that iterates in ascending key order.
///
/// # Where It Shines
/// - **Tables looked up far more often than listed**, whose listing must be reproducible:
///   sessions or worlds by id, assets by name.
/// - **Lookups that are known in advance** (a queue of messages, each naming its key):
///   [`F14OrderedMap::warm`] fetches what they read, up to 16 keys at a time.
///
/// # Example
/// ```
/// use mouklib::f14::F14OrderedMap;
///
/// let mut map = F14OrderedMap::new();
/// for id in [30u64, 10, 20] {
///     map.insert(id, vec![id; 4]);
/// }
/// assert!(map.keys().eq(&[10, 20, 30]));
///
/// // These keys come next: fetch their entries together, then what these point to.
/// let queue = [20, 99, 10];
/// map.warm(&queue, |_, ids| mouklib::prefetch::prefetch_value(&ids[..]));
/// assert_eq!(map[&20], [20; 4]);
/// ```
#[derive(Clone)]
pub struct F14OrderedMap<K, V, S = DefaultBuildHasher> {
    map: F14VectorMap<K, V, S>,
    /// The entries of `map` are in ascending key order. May be false though they are.
    sorted: bool,
}

impl<K, V> F14OrderedMap<K, V, DefaultBuildHasher> {
    /// Create an empty map without allocating.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::with_hasher(DefaultBuildHasher::default())
    }

    /// Create an empty map with room for `capacity` entries.
    #[inline]
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_hasher(capacity, DefaultBuildHasher::default())
    }
}

impl<K, V, S: Default> Default for F14OrderedMap<K, V, S> {
    #[inline]
    fn default() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K, V, S> F14OrderedMap<K, V, S> {
    #[inline]
    pub fn with_hasher(hash_builder: S) -> Self {
        Self {
            map: F14VectorMap::with_hasher(hash_builder),
            sorted: true,
        }
    }

    pub fn with_capacity_and_hasher(capacity: usize, hash_builder: S) -> Self {
        Self {
            map: F14VectorMap::with_capacity_and_hasher(capacity, hash_builder),
            sorted: true,
        }
    }

    #[inline]
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Entries the map can hold before its index grows.
    #[inline]
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    /// Remove all entries, retaining allocated tables.
    pub fn clear(&mut self) {
        self.map.clear();
        self.sorted = true;
    }
}

impl<K: Ord, V, S> F14OrderedMap<K, V, S> {
    /// Every entry in ascending key order. Allocates and sorts unless the entries are in order
    /// (see the [module docs](self)).
    pub fn iter(&self) -> Iter<'_, K, V> {
        let entries = self.map.as_slice();
        Iter(if self.sorted {
            Entries::InOrder(entries.iter())
        } else {
            let mut all: Vec<_> = entries.iter().collect();
            all.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            Entries::Sorted(all.into_iter())
        })
    }

    /// As [`F14OrderedMap::iter`], with mutable values.
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        let entries = self.map.as_mut_slice();
        IterMut(if self.sorted {
            Entries::InOrder(entries.iter_mut())
        } else {
            let mut all: Vec<_> = entries.iter_mut().collect();
            all.sort_unstable_by(|a, b| a.0.cmp(&b.0));
            Entries::Sorted(all.into_iter())
        })
    }

    /// Every key, ascending. Costs as much as [`F14OrderedMap::iter`].
    pub fn keys(&self) -> impl ExactSizeIterator<Item = &K> + DoubleEndedIterator {
        self.iter().map(|(key, _)| key)
    }

    /// Every value in ascending order of the keys. Costs as much as [`F14OrderedMap::iter`].
    pub fn values(&self) -> impl ExactSizeIterator<Item = &V> + DoubleEndedIterator {
        self.iter().map(|(_, value)| value)
    }

    /// As [`F14OrderedMap::values`], mutable.
    pub fn values_mut(&mut self) -> impl ExactSizeIterator<Item = &mut V> + DoubleEndedIterator {
        self.iter_mut().map(|(_, value)| value)
    }
}

impl<K: Ord + Hash, V, S: BuildHasher> F14OrderedMap<K, V, S> {
    pub fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
    }

    #[inline]
    pub fn get<Q>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.get(key)
    }

    #[inline]
    pub fn get_mut<Q>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.get_mut(key)
    }

    #[inline]
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.map.contains_key(key)
    }

    /// `out[i] = self.get(&keys[i])`: see [`F14VectorMap::get_batch_into`].
    pub fn get_batch_into<'a, Q>(&'a self, keys: &[Q], out: &mut [Option<&'a V>])
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        self.map.get_batch_into(keys, out);
    }

    /// Hint that `keys` are looked up next: see [`F14VectorMap::warm`].
    #[inline]
    pub fn warm<Q>(&self, keys: &[Q], then: impl FnMut(&K, &V))
    where
        K: Borrow<Q>,
        Q: Hash + Eq,
    {
        self.map.warm(keys, then);
    }

    /// Insert `(key, value)`, returning the previous value if `key` was present.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let before = self.map.len();
        let old = self.map.insert(key, value);
        if self.sorted
            && let [.., last, new] = self.map.as_slice()
            && self.map.len() > before
        {
            // The append has committed even if the comparison unwinds.
            self.sorted = false;
            self.sorted = last.0 < new.0;
        }
        old
    }

    /// The value of `key`, inserting `value()` first if there is none.
    pub fn get_or_insert_with(&mut self, key: K, value: impl FnOnce() -> V) -> &mut V {
        let place = match self.map.find_entry_index(&key) {
            Some(place) => place,
            None => {
                self.insert(key, value());
                self.len() - 1
            }
        };
        &mut self.map.as_mut_slice()[place].1
    }

    /// The value of `key`, inserting `V::default()` first if there is none.
    #[inline]
    pub fn get_or_default(&mut self, key: K) -> &mut V
    where
        V: Default,
    {
        self.get_or_insert_with(key, V::default)
    }

    /// Remove `key` in $O(1)$, returning its value.
    #[inline]
    pub fn remove<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.remove_entry(key).map(|(_, value)| value)
    }

    /// Remove `key` in $O(1)$, returning `(K, V)`.
    pub fn remove_entry<Q>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let entries = self.map.as_slice();
        let was_last = self.sorted && entries.last().is_some_and(|(last, _)| last.borrow() == key);
        let removed = self.map.remove_entry(key)?;
        // The last entry took the place of the removed one.
        self.sorted = was_last || self.map.len() <= 1;
        Some(removed)
    }

    /// Keep only the entries for which `keep` is true. It sees them in ascending key order.
    pub fn retain(&mut self, mut keep: impl FnMut(&K, &mut V) -> bool) {
        let entries = self.map.as_mut_slice();
        let mut kept = vec![true; entries.len()];
        if self.sorted {
            for ((key, value), kept) in entries.iter_mut().zip(&mut kept) {
                *kept = keep(key, value);
            }
        } else {
            for i in ascending(entries) {
                let (key, value) = &mut entries[i as usize];
                kept[i as usize] = keep(key, value);
            }
        }
        // `F14VectorMap::retain` asks about entry `at`, and swap-removes it if the answer is no.
        let mut at = 0;
        self.map.retain(|_, _| {
            let keep = kept[at];
            if keep {
                at += 1;
            } else {
                kept.swap_remove(at);
                self.sorted = false;
            }
            keep
        });
        self.sorted |= self.map.len() <= 1;
    }

    /// Bring the entries into ascending order in place, so that iteration is a scan of a slice
    /// until an insertion or removal disturbs it. Changes no answer.
    ///
    /// If comparing or hashing a key panics during the sort, the map is left empty.
    pub fn sort(&mut self) {
        if !self.sorted {
            self.map.reorder(sort_entries);
            self.sorted = true;
        }
    }
}

/// The places of `entries` in ascending order of the keys.
fn ascending<K: Ord, V>(entries: &[(K, V)]) -> Vec<u32> {
    let mut order: Vec<u32> = (0..).take(entries.len()).collect();
    order.sort_unstable_by(|a, b| entries[*a as usize].0.cmp(&entries[*b as usize].0));
    order
}

/// Sorts by key and moves each entry about once, however large it is.
fn sort_entries<K: Ord, V>(entries: &mut [(K, V)]) {
    let mut order = ascending(entries);
    for i in 0..order.len() {
        // What belongs at `i` was at `order[i]`, and may have been swapped on from there.
        let mut from = order[i] as usize;
        while from < i {
            from = order[from] as usize;
        }
        order[i] = from as u32;
        entries.swap(i, from);
    }
}

/// Entries that lie in key order (`A`), or references to them (`T`) that were sorted.
enum Entries<A, T> {
    InOrder(A),
    Sorted(std::vec::IntoIter<T>),
}

/// Every entry in ascending key order: [`F14OrderedMap::iter`].
pub struct Iter<'a, K, V>(Entries<core::slice::Iter<'a, (K, V)>, &'a (K, V)>);

/// Every entry in ascending key order, with mutable values: [`F14OrderedMap::iter_mut`].
pub struct IterMut<'a, K, V>(Entries<core::slice::IterMut<'a, (K, V)>, &'a mut (K, V)>);

macro_rules! forward_iterator {
    ($name:ident, $item:ty) => {
        impl<'a, K, V> Iterator for $name<'a, K, V> {
            type Item = $item;
            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                let (key, value) = match &mut self.0 {
                    Entries::InOrder(entries) => entries.next()?,
                    Entries::Sorted(entries) => entries.next()?,
                };
                Some((key, value))
            }
            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                match &self.0 {
                    Entries::InOrder(entries) => entries.size_hint(),
                    Entries::Sorted(entries) => entries.size_hint(),
                }
            }
        }
        impl<K, V> DoubleEndedIterator for $name<'_, K, V> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                let (key, value) = match &mut self.0 {
                    Entries::InOrder(entries) => entries.next_back()?,
                    Entries::Sorted(entries) => entries.next_back()?,
                };
                Some((key, value))
            }
        }
        impl<K, V> ExactSizeIterator for $name<'_, K, V> {}
        impl<K, V> core::iter::FusedIterator for $name<'_, K, V> {}
    };
}
forward_iterator!(Iter, (&'a K, &'a V));
forward_iterator!(IterMut, (&'a K, &'a mut V));

impl<'a, K: Ord, V, S> IntoIterator for &'a F14OrderedMap<K, V, S> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K: Ord, V, S> IntoIterator for &'a mut F14OrderedMap<K, V, S> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}

impl<K: Ord, V, S> IntoIterator for F14OrderedMap<K, V, S> {
    type Item = (K, V);
    type IntoIter = std::vec::IntoIter<(K, V)>;
    /// Every entry in ascending key order.
    fn into_iter(self) -> Self::IntoIter {
        let mut entries = self.map.into_entries();
        if !self.sorted {
            sort_entries(&mut entries);
        }
        entries.into_iter()
    }
}

impl<K, V, S, Q> Index<&Q> for F14OrderedMap<K, V, S>
where
    K: Ord + Hash + Borrow<Q>,
    S: BuildHasher,
    Q: Hash + Eq + ?Sized,
{
    type Output = V;
    /// # Panics
    /// If `key` is absent.
    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: Ord + Hash, V: PartialEq, S: BuildHasher> PartialEq for F14OrderedMap<K, V, S> {
    fn eq(&self, other: &Self) -> bool {
        self.map == other.map
    }
}

impl<K: Ord + Hash, V: Eq, S: BuildHasher> Eq for F14OrderedMap<K, V, S> {}

impl<K: Ord + fmt::Debug, V: fmt::Debug, S> fmt::Debug for F14OrderedMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self).finish()
    }
}

impl<K: Ord + Hash, V, S: BuildHasher> Extend<(K, V)> for F14OrderedMap<K, V, S> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, entries: I) {
        for (key, value) in entries {
            self.insert(key, value);
        }
    }
}

impl<K: Ord + Hash, V, S: BuildHasher + Default> FromIterator<(K, V)> for F14OrderedMap<K, V, S> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(entries: I) -> Self {
        let entries = entries.into_iter();
        let mut map = Self::with_capacity_and_hasher(entries.size_hint().0, S::default());
        map.extend(entries);
        map
    }
}
