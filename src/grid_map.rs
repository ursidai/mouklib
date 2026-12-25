//! **Ordered map from 2-D integer points ([`GridMap`])** for keys that lie in clusters: chunk
//! columns around players, tiles of a map, cells of a sparse matrix or an occupancy grid.
//!
//! # Layout
//! The plane is cut into 16×16 tiles. A tile is exactly **one 64-byte cache line**: a 256-bit
//! occupancy bitmap, three partial popcounts, and the `Vec` that holds the tile's values packed
//! in key order. The tiles of the bounding window lie in one array, row by row.
//!
//! - **Lookup is two dependent loads:** the tile's line (its address follows from the key alone)
//!   and the value, at the bitmap's rank of the key. Keys are not stored; no hashing, no search.
//! - **Iteration is in ascending `(x, z)` order and never depends on history:** it reads the
//!   bitmaps, not an insertion list, so equal contents iterate, compare and print alike.
//! - **`insert` and `remove` move at most 255 values** however large the map is, and allocate
//!   nothing per key.
//! - **Scattered keys stay correct:** when growing a large window would require more than four
//!   tiles per tile in use, a `BTreeMap` of tiles takes its place. Distant clusters cost one
//!   shallow tree descent more per lookup, not a wasted window.
//!
//! # Where It Shines
//! - **Many small maps that are cold when touched** (thousands of worlds, sessions or sheets):
//!   the index of 21×21 keys is four to nine cache lines, where an array of cells has dozens.
//! - **Point lookups in large clustered maps:** [`GridMap::get_batch_into`] overlaps the waits
//!   for both lines of 16 keys; [`GridMap::prefetch`] does so across different maps.
//!
//! # Where to Use What
//! | Keys | Reach For |
//! |---|---|
//! | Clustered points, lookups or ordered scans | [`GridMap`] |
//! | Points mostly alone in their 16×16 tile | `std::collections::BTreeMap` (a lone key costs a whole tile), or [`crate::f14::F14ValueMap`] if order does not matter |
//! | Boxes rather than points | [`crate::spatial::AabbIndex3D`] |
//!
//! # Example
//! ```
//! use mouklib::grid_map::GridMap;
//!
//! let mut map = GridMap::new();
//! map.insert((3, -1), "c");
//! map.insert((-7, 4), "a");
//! map.insert((3, -2), "b");
//! assert_eq!(map.get((3, -1)), Some(&"c"));
//! assert!(map.keys().eq([(-7, 4), (3, -2), (3, -1)])); // ascending, whatever came first
//! assert_eq!(map.first_at_or_after((0, 0)), Some(((3, -2), &"b")));
//! ```

use core::fmt;
use core::marker::PhantomData;
use std::collections::{BTreeMap, btree_map};

use crate::prefetch::{prefetch_read_l1, prefetch_value};

/// A key: `(x, z)`, ordered by `x`, then `z`.
pub type Point = (i32, i32);

/// Tiles are `1 << TILE_BITS` keys wide and deep.
const TILE_BITS: u32 = 4;
const TILE_MASK: i32 = (1 << TILE_BITS) - 1;
/// A window of this many tiles (4 KiB) is always acceptable, however empty.
const SMALL_WINDOW: usize = 64;
/// A larger window holds at most this many tiles per tile in use when it is laid.
const WINDOW_PER_USED: usize = 4;
/// Keys looked up side by side by [`GridMap::get_batch_into`].
const LANES: usize = 16;

/// The tile that holds `key`.
#[inline(always)]
const fn tile_of(key: Point) -> Point {
    (key.0 >> TILE_BITS, key.1 >> TILE_BITS)
}

/// The cell of `key` within its tile, `0..256`, ascending with the key.
#[inline(always)]
const fn cell_of(key: Point) -> usize {
    (((key.0 & TILE_MASK) << TILE_BITS) | (key.1 & TILE_MASK)) as usize
}

/// 16×16 keys: which are present, and their values in key order.
#[derive(Clone)]
#[repr(align(64))]
struct Tile<V> {
    /// Bit `cell_of(key)`; four rows of constant `x` per word.
    bits: [u64; 4],
    /// Bits set in the words before each word: at most 192.
    before: [u8; 4],
    values: Vec<V>,
}

const _: () = assert!(size_of::<Tile<u64>>() == 64);

impl<V> Tile<V> {
    const fn new() -> Self {
        Self {
            bits: [0; 4],
            before: [0; 4],
            values: Vec::new(),
        }
    }

    /// How many keys of the tile come before `cell`: its place in `values`.
    #[inline(always)]
    fn rank(&self, cell: usize) -> usize {
        let below = self.bits[cell / 64] & ((1 << (cell % 64)) - 1);
        usize::from(self.before[cell / 64]) + below.count_ones() as usize
    }

    #[inline(always)]
    fn find(&self, cell: usize) -> Option<usize> {
        (self.bits[cell / 64] >> (cell % 64) & 1 != 0).then(|| self.rank(cell))
    }

    /// Flips the bit of `cell`, which moves the words after its own by `by`.
    #[inline]
    fn flip(&mut self, cell: usize, by: i8) {
        self.bits[cell / 64] ^= 1 << (cell % 64);
        for before in &mut self.before[cell / 64 + 1..] {
            *before = before.wrapping_add_signed(by);
        }
    }

    /// Adds an absent `cell` and returns its place.
    #[inline]
    fn insert(&mut self, cell: usize, value: V) -> usize {
        let rank = self.rank(cell);
        self.values.insert(rank, value);
        self.flip(cell, 1);
        rank
    }

    /// Removes a present `cell`.
    #[inline]
    fn remove(&mut self, cell: usize) -> V {
        let value = self.values.remove(self.rank(cell));
        self.flip(cell, -1);
        if self.values.is_empty() {
            self.values = Vec::new();
        }
        value
    }
}

/// The rectangle of tiles whose array is `GridMap::tiles`, row by row. Empty in a sparse map.
#[derive(Clone, Copy, Debug, Default)]
struct Window {
    low: Point,
    size: (u32, u32),
}

impl Window {
    #[inline(always)]
    const fn area(&self) -> usize {
        self.size.0 as usize * self.size.1 as usize
    }

    #[inline(always)]
    fn index(&self, tile: Point) -> Option<usize> {
        // Tile coordinates have 28 bits, so differences do not overflow; a negative one is large.
        let x = (tile.0 - self.low.0) as u32;
        let z = (tile.1 - self.low.1) as u32;
        (x < self.size.0 && z < self.size.1).then(|| x as usize * self.size.1 as usize + z as usize)
    }

    fn fits(size: (u32, u32), used: usize) -> bool {
        u64::from(size.0) * u64::from(size.1) <= SMALL_WINDOW.max(WINDOW_PER_USED * used) as u64
    }

    /// Keep both edges of the old window, even if an outlier on one side just went away.
    /// Each growth then increases the area by at least a quarter, until we go sparse.
    fn grow(self, at: Point, used: usize) -> Option<Self> {
        fn extend(low: i32, size: u32, at: i32) -> (i32, u32) {
            let offset = at - low;
            if offset < 0 {
                let extra = size.div_ceil(4).max((-offset) as u32);
                (low - extra as i32, size + extra)
            } else if offset as u32 >= size {
                (low, (size + size.div_ceil(4)).max(offset as u32 + 1))
            } else {
                (low, size)
            }
        }
        let (x, width) = extend(self.low.0, self.size.0, at.0);
        let (z, depth) = extend(self.low.1, self.size.1, at.1);
        let size = (width, depth);
        Self::fits(size, used).then_some(Self { low: (x, z), size })
    }

    /// A window around the `used` distinct `tiles`, with room to grow, if they are close enough.
    fn around(tiles: impl Iterator<Item = Point>, used: usize) -> Option<Self> {
        let (low, high) = tiles.fold(((i32::MAX, i32::MAX), (i32::MIN, i32::MIN)), |(l, h), t| {
            ((l.0.min(t.0), l.1.min(t.1)), (h.0.max(t.0), h.1.max(t.1)))
        });
        if used == 0 {
            return Some(Self::default());
        }
        let span = ((high.0 - low.0 + 1) as u32, (high.1 - low.1 + 1) as u32);
        let room = (span.0 / 4, span.1 / 4);
        let roomy = (span.0 + 2 * room.0, span.1 + 2 * room.1);
        if Self::fits(roomy, used) {
            Some(Self {
                low: (low.0 - room.0 as i32, low.1 - room.1 as i32),
                size: roomy,
            })
        } else if u64::from(span.0) * u64::from(span.1) <= SMALL_WINDOW as u64 {
            Some(Self { low, size: span })
        } else {
            None
        }
    }
}

/// Finds the tiles of a map whose keys are too scattered for a [`Window`]. None of them is empty.
#[derive(Clone)]
struct Sparse {
    places: BTreeMap<Point, usize>,
    /// The inverse of `places`.
    tiles: Vec<Point>,
    /// Numbers of tiles, at most and at least, at which a window is considered again.
    recheck: (usize, usize),
}

/// Considering a window looks at every tile, so it waits until half have gone or as many again
/// have come.
const fn recheck_from(tiles: usize) -> (usize, usize) {
    (tiles / 2, tiles * 2)
}

/// Map from points `(x, z)` of `i32` to `V`, iterated in ascending key order.
///
/// See the [module docs](self) for the layout, where it shines and an example.
#[derive(Clone)]
pub struct GridMap<V> {
    tiles: Vec<Tile<V>>,
    window: Window,
    sparse: Option<Box<Sparse>>,
    len: usize,
    /// Tiles that are not empty.
    used: usize,
}

// A cold lookup waits for the map itself, the tile and the value.
const _: () = assert!(size_of::<GridMap<u64>>() <= 64);

impl<V> Default for GridMap<V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<V> GridMap<V> {
    /// Create an empty map without allocating.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tiles: Vec::new(),
            window: Window {
                low: (0, 0),
                size: (0, 0),
            },
            sparse: None,
            len: 0,
            used: 0,
        }
    }

    /// Number of entries.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Remove all entries and release their memory.
    pub fn clear(&mut self) {
        *self = Self::new();
    }

    #[inline(always)]
    fn tile_index(&self, tile: Point) -> Option<usize> {
        match self.window.index(tile) {
            Some(i) => Some(i),
            None => {
                let sparse = self.sparse.as_ref()?;
                sparse.places.get(&tile).copied()
            }
        }
    }

    /// The tile of `key` and its place among the tile's values.
    #[inline(always)]
    fn find(&self, key: Point) -> Option<(usize, usize)> {
        let tile = self.tile_index(tile_of(key))?;
        Some((tile, self.tiles[tile].find(cell_of(key))?))
    }

    #[inline]
    #[must_use]
    pub fn get(&self, key: Point) -> Option<&V> {
        let (tile, rank) = self.find(key)?;
        self.tiles[tile].values.get(rank)
    }

    #[inline]
    #[must_use]
    pub fn get_mut(&mut self, key: Point) -> Option<&mut V> {
        let (tile, rank) = self.find(key)?;
        self.tiles[tile].values.get_mut(rank)
    }

    #[inline]
    #[must_use]
    pub fn contains_key(&self, key: Point) -> bool {
        self.find(key).is_some()
    }

    /// Hint that `key` is looked up soon: asks for the line of its tile and does not wait.
    ///
    /// Reads only the map itself (and, in a scattered map, its tree of tiles). To overlap the
    /// waits of lookups in *different* maps, call this for each, then
    /// [`GridMap::prefetch_value`] for each, then look up. Changes no answer.
    #[inline]
    pub fn prefetch(&self, key: Point) {
        if let Some(tile) = self.tile_index(tile_of(key)) {
            prefetch_read_l1(&raw const self.tiles[tile]);
        }
    }

    /// Hint that the value of `key` is read soon: reads its tile, asks for the lines of the value
    /// (the first 8 of a large one) and does not wait for them. See [`GridMap::prefetch`].
    #[inline]
    pub fn prefetch_value(&self, key: Point) {
        if let Some(value) = self.get(key) {
            prefetch_value(value);
        }
    }

    /// `out[i] = self.get(keys[i])` for every `i`, overlapping the waits for the tiles of 16 keys
    /// and then for the first lines of their values.
    ///
    /// # Panics
    /// If the slices differ in length.
    pub fn get_batch_into<'a>(&'a self, keys: &[Point], out: &mut [Option<&'a V>]) {
        assert_eq!(keys.len(), out.len(), "one output per key");
        for (keys, out) in keys.chunks(LANES).zip(out.chunks_mut(LANES)) {
            let mut tiles = [None; LANES];
            for (key, tile) in keys.iter().zip(&mut tiles) {
                *tile = self.tile_index(tile_of(*key)).map(|i| &self.tiles[i]);
                if let Some(tile) = *tile {
                    prefetch_read_l1(core::ptr::from_ref(tile));
                }
            }
            for ((key, tile), out) in keys.iter().zip(tiles).zip(out) {
                *out = tile.and_then(|t| t.values.get(t.find(cell_of(*key))?));
                if let Some(value) = *out {
                    prefetch_read_l1(core::ptr::from_ref(value));
                }
            }
        }
    }

    /// Insert `value` at `key`, returning the previous value if there was one.
    pub fn insert(&mut self, key: Point, value: V) -> Option<V> {
        if let Some(old) = self.get_mut(key) {
            return Some(core::mem::replace(old, value));
        }
        self.insert_absent(key, value);
        None
    }

    /// The value at `key`, inserting `value()` first if there is none.
    pub fn get_or_insert_with(&mut self, key: Point, value: impl FnOnce() -> V) -> &mut V {
        let (tile, rank) = match self.find(key) {
            Some(place) => place,
            None => self.insert_absent(key, value()),
        };
        &mut self.tiles[tile].values[rank]
    }

    /// The value at `key`, inserting `V::default()` first if there is none.
    #[inline]
    pub fn get_or_default(&mut self, key: Point) -> &mut V
    where
        V: Default,
    {
        self.get_or_insert_with(key, V::default)
    }

    fn insert_absent(&mut self, key: Point, value: V) -> (usize, usize) {
        let at = tile_of(key);
        let i = match self.tile_index(at) {
            Some(i) => i,
            None => self.add_tile(at),
        };
        let tile = &mut self.tiles[i];
        self.used += usize::from(tile.values.is_empty());
        self.len += 1;
        (i, tile.insert(cell_of(key), value))
    }

    /// Remove `key`, returning its value if it was present.
    pub fn remove(&mut self, key: Point) -> Option<V> {
        let (i, _) = self.find(key)?;
        let tile = &mut self.tiles[i];
        let value = tile.remove(cell_of(key));
        self.len -= 1;
        if tile.values.is_empty() {
            self.used -= 1;
            self.tile_emptied(i);
        }
        Some(value)
    }

    /// Makes an empty tile at `at`, which has none, and returns its index.
    #[cold]
    fn add_tile(&mut self, at: Point) -> usize {
        if let Some(sparse) = &mut self.sparse {
            let i = self.tiles.len();
            let due = i >= sparse.recheck.1;
            if due {
                sparse.recheck = recheck_from(i);
            }
            let tiles = || sparse.tiles.iter().copied().chain([at]);
            if !due || Window::around(tiles(), i + 1).is_none() {
                self.tiles.push(Tile::new());
                sparse.tiles.push(at);
                sparse.places.insert(at, i);
                return i;
            }
        }
        self.lay(Some(at));
        self.tile_index(at).expect("laid around it")
    }

    /// Keeps the index in proportion after the last value of tile `i` went.
    #[cold]
    fn tile_emptied(&mut self, i: usize) {
        if self.used == 0 {
            self.clear();
            return;
        }
        let Some(sparse) = &mut self.sparse else {
            // Laid with at most half as many tiles per tile in use.
            if self.tiles.len() > SMALL_WINDOW.max(2 * WINDOW_PER_USED * self.used) {
                self.lay(None);
            }
            return;
        };
        self.tiles.swap_remove(i);
        sparse.places.remove(&sparse.tiles.swap_remove(i));
        if let Some(moved) = sparse.tiles.get(i) {
            *sparse.places.get_mut(moved).expect("a listed tile") = i;
        }
        let due = self.used <= sparse.recheck.0;
        if due {
            sparse.recheck = recheck_from(self.used);
        }
        // The outlier of a small map may be gone: a look at so few tiles costs next to nothing.
        if (due || self.used <= SMALL_WINDOW)
            && Window::around(sparse.tiles.iter().copied(), self.used).is_some()
        {
            self.lay(None);
        }
    }

    /// Lays the tiles in use anew, and an empty one at `also`: in a window if they fit one.
    fn lay(&mut self, also: Option<Point>) {
        let window = self.window;
        let sparse = self.sparse.take();
        let old = core::mem::take(&mut self.tiles);
        let place = |i: usize| match &sparse {
            Some(sparse) => sparse.tiles[i],
            None => {
                let depth = window.size.1 as usize;
                (
                    window.low.0 + (i / depth) as i32,
                    window.low.1 + (i % depth) as i32,
                )
            }
        };
        let mut used: Vec<(Point, Tile<V>)> = (old.into_iter().enumerate())
            .filter(|(_, tile)| !tile.values.is_empty())
            .map(|(i, tile)| (place(i), tile))
            .collect();
        used.extend(also.map(|at| (at, Tile::new())));

        let next = match also {
            Some(at) if window.area() > SMALL_WINDOW => window.grow(at, used.len()),
            _ => Window::around(used.iter().map(|(at, _)| *at), used.len()),
        };
        if let Some(window) = next {
            self.window = window;
            self.tiles.resize_with(window.area(), Tile::new);
            for (at, tile) in used {
                let i = window.index(at).expect("inside the window around all");
                self.tiles[i] = tile;
            }
        } else {
            self.window = Window::default();
            let places = used
                .iter()
                .enumerate()
                .map(|(i, (at, _))| (*at, i))
                .collect();
            let (tiles, all) = used.into_iter().unzip();
            self.tiles = all;
            self.sparse = Some(Box::new(Sparse {
                places,
                tiles,
                recheck: recheck_from(self.used),
            }));
        }
    }

    /// Every entry in ascending key order.
    #[inline]
    pub fn iter(&self) -> Iter<'_, V> {
        Iter {
            range: self.iter_from((i32::MIN, i32::MIN)),
            left: self.len,
        }
    }

    /// The entries whose key is `key` or comes after it, in ascending key order.
    #[inline]
    pub fn iter_from(&self, key: Point) -> Range<'_, V> {
        Range {
            tiles: &self.tiles,
            runs: Runs::new(self.window, self.sparse.as_deref(), key),
            run: Run::default(),
            values: [].iter(),
        }
    }

    /// The first entry whose key is `key` or comes after it.
    #[inline]
    #[must_use]
    pub fn first_at_or_after(&self, key: Point) -> Option<(Point, &V)> {
        self.iter_from(key).next()
    }

    /// Every entry in ascending key order, with mutable values.
    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, V> {
        IterMut {
            tiles: self.tiles.as_mut_ptr(),
            runs: Runs::new(self.window, self.sparse.as_deref(), (i32::MIN, i32::MIN)),
            run: Run::default(),
            values: [].iter_mut(),
            left: self.len,
            _marker: PhantomData,
        }
    }

    /// Every key, ascending. Reads no values.
    #[inline]
    pub fn keys(&self) -> impl ExactSizeIterator<Item = Point> + Clone {
        self.iter().map(|(key, _)| key)
    }

    /// Every value, in ascending order of the keys.
    #[inline]
    pub fn values(&self) -> impl ExactSizeIterator<Item = &V> + Clone {
        self.iter().map(|(_, value)| value)
    }

    /// Every value, mutable, in ascending order of the keys.
    #[inline]
    pub fn values_mut(&mut self) -> impl ExactSizeIterator<Item = &mut V> {
        self.iter_mut().map(|(_, value)| value)
    }

    /// Remove and return the entries for which `matches` is true, in ascending key order.
    ///
    /// Unlike `BTreeMap::extract_if` this is eager. `matches` is called once per entry, in
    /// ascending key order, before any is removed.
    pub fn extract_if(
        &mut self,
        mut matches: impl FnMut(Point, &mut V) -> bool,
    ) -> Vec<(Point, V)> {
        let keys: Vec<Point> = (self.iter_mut())
            .filter_map(|(key, value)| matches(key, value).then_some(key))
            .collect();
        keys.into_iter()
            .map(|key| (key, self.remove(key).expect("a listed key")))
            .collect()
    }

    /// Keep only the entries for which `keep` is true. It sees them in ascending key order.
    pub fn retain(&mut self, mut keep: impl FnMut(Point, &mut V) -> bool) {
        self.extract_if(|key, value| !keep(key, value));
    }

    /// Move every entry of `other` here, replacing values of equal keys. Leaves `other` empty.
    pub fn append(&mut self, other: &mut Self) {
        if self.is_empty() {
            core::mem::swap(self, other);
        } else {
            self.extend(core::mem::take(other));
        }
    }
}

/// The present keys of one row of a tile: up to 16 with equal `x`.
#[derive(Clone, Copy, Default)]
struct Run {
    x: i32,
    /// The key of bit 0 is `(x, z)`.
    z: i32,
    bits: u16,
    tile: usize,
}

impl Run {
    #[inline(always)]
    fn next(&mut self) -> Option<Point> {
        if self.bits == 0 {
            return None;
        }
        let z = self.z + self.bits.trailing_zeros() as i32;
        self.bits &= self.bits - 1;
        Some((self.x, z))
    }

    /// The first cell still present.
    #[inline(always)]
    fn cell(&self) -> usize {
        cell_of((self.x, self.bits.trailing_zeros() as i32))
    }
}

/// The tiles with one `x`, ascending: `(z, index)`.
#[derive(Clone)]
enum Band<'a> {
    Window {
        z: i32,
        tiles: core::ops::Range<usize>,
    },
    Sparse(btree_map::Range<'a, Point, usize>),
}

impl Iterator for Band<'_> {
    type Item = (i32, usize);
    #[inline(always)]
    fn next(&mut self) -> Option<(i32, usize)> {
        match self {
            Self::Window { z, tiles } => {
                let i = tiles.next()?;
                *z += 1;
                Some((*z - 1, i))
            }
            Self::Sparse(range) => range.next().map(|(at, i)| (at.1, *i)),
        }
    }
}

/// Walks the rows of the tiles in ascending key order. Several tiles share each `x`, so it goes
/// 16 times over the tiles of a band.
#[derive(Clone)]
struct Runs<'a> {
    window: Window,
    sparse: Option<&'a Sparse>,
    /// Keys before this one are skipped.
    from: Point,
    /// The `x` of the next band's tiles, if there may be one.
    next_band: Option<i32>,
    band: Band<'a>,
    /// What is left of the band in the row at hand.
    left: Band<'a>,
    x: i32,
    /// Rows of the band after this one that are not empty in every tile.
    rows: u16,
}

impl<'a> Runs<'a> {
    #[inline]
    fn new(window: Window, sparse: Option<&'a Sparse>, from: Point) -> Self {
        let none = Band::Window { z: 0, tiles: 0..0 };
        Self {
            window,
            sparse,
            from,
            next_band: Some(tile_of(from).0),
            band: none.clone(),
            left: none,
            x: 0,
            rows: 0,
        }
    }

    /// The next row with a key in it. `bits(i)` is the bitmap of tile `i`.
    #[inline]
    fn next(&mut self, bits: impl Fn(usize) -> [u64; 4]) -> Option<Run> {
        loop {
            for (z, tile) in self.left.by_ref() {
                let row = (self.x & TILE_MASK) as usize;
                let mut run = Run {
                    x: self.x,
                    z: z << TILE_BITS,
                    bits: (bits(tile)[row / 4] >> (16 * (row % 4))) as u16,
                    tile,
                };
                if run.x == self.from.0 && run.z < self.from.1 {
                    let skip = self.from.1.wrapping_sub(run.z) as u32;
                    run.bits &= u16::MAX.checked_shl(skip).unwrap_or(0);
                }
                if run.bits != 0 {
                    return Some(run);
                }
            }
            if self.rows == 0 {
                self.enter_band(&bits)?;
            }
            self.x = (self.x & !TILE_MASK) | self.rows.trailing_zeros() as i32;
            self.rows &= self.rows - 1;
            self.left = self.band.clone();
        }
    }

    /// Goes to the next band that holds a key in a row not skipped.
    fn enter_band(&mut self, bits: &impl Fn(usize) -> [u64; 4]) -> Option<()> {
        while self.rows == 0 {
            let at = self.next_band?;
            let x = if let Some(sparse) = self.sparse {
                let (first, _) = sparse.places.range((at, i32::MIN)..).next()?;
                let x = first.0;
                let band = (x, i32::MIN)..=(x, i32::MAX);
                self.band = Band::Sparse(sparse.places.range(band));
                x
            } else {
                let x = at.max(self.window.low.0);
                let row = (x - self.window.low.0) as usize;
                if row >= self.window.size.0 as usize {
                    return None;
                }
                let depth = self.window.size.1 as usize;
                self.band = Band::Window {
                    z: self.window.low.1,
                    tiles: row * depth..(row + 1) * depth,
                };
                x
            };
            self.next_band = Some(x + 1);
            let mut any = [0u64; 4];
            for (_, tile) in self.band.clone() {
                for (any, bits) in any.iter_mut().zip(bits(tile)) {
                    *any |= bits;
                }
            }
            for row in 0..16 {
                let held = (any[row / 4] >> (16 * (row % 4))) as u16 != 0;
                self.rows |= u16::from(held) << row;
            }
            self.x = x << TILE_BITS;
            if x == tile_of(self.from).0 {
                self.rows &= u16::MAX << (self.from.0 & TILE_MASK);
            }
        }
        Some(())
    }
}

/// Entries from some key on, in ascending key order: [`GridMap::iter_from`].
pub struct Range<'a, V> {
    tiles: &'a [Tile<V>],
    runs: Runs<'a>,
    run: Run,
    /// The values of `run`.
    values: core::slice::Iter<'a, V>,
}

// Not derived: that would ask for `V: Clone`.
impl<V> Clone for Range<'_, V> {
    fn clone(&self) -> Self {
        Self {
            tiles: self.tiles,
            runs: self.runs.clone(),
            run: self.run,
            values: self.values.clone(),
        }
    }
}

impl<'a, V> Iterator for Range<'a, V> {
    type Item = (Point, &'a V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.run.bits == 0 {
            self.run = self.runs.next(|i| self.tiles[i].bits)?;
            let tile = &self.tiles[self.run.tile];
            self.values = tile.values[tile.rank(self.run.cell())..].iter();
        }
        Some((self.run.next()?, self.values.next()?))
    }
}

/// Every entry in ascending key order: [`GridMap::iter`].
pub struct Iter<'a, V> {
    range: Range<'a, V>,
    left: usize,
}

impl<V> Clone for Iter<'_, V> {
    fn clone(&self) -> Self {
        Self {
            range: self.range.clone(),
            left: self.left,
        }
    }
}

impl<'a, V> Iterator for Iter<'a, V> {
    type Item = (Point, &'a V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let item = self.range.next()?;
        self.left -= 1;
        Some(item)
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<V> ExactSizeIterator for Iter<'_, V> {}
impl<V> core::iter::FusedIterator for Iter<'_, V> {}

/// Every entry in ascending key order, with mutable values: [`GridMap::iter_mut`].
pub struct IterMut<'a, V> {
    /// All tiles of the map, borrowed for `'a` through `_marker`. A row takes in several tiles
    /// and a tile several rows, so the borrow cannot be split tile by tile.
    tiles: *mut Tile<V>,
    runs: Runs<'a>,
    run: Run,
    /// The values of `run`.
    values: core::slice::IterMut<'a, V>,
    left: usize,
    _marker: PhantomData<&'a mut [Tile<V>]>,
}

// SAFETY: An `IterMut` is a `&mut [Tile<V>]` that gives out each value once (and shared
// references to the index, which holds integers only).
unsafe impl<V: Send> Send for IterMut<'_, V> {}
// SAFETY: As above; `&IterMut` gives access to no value.
unsafe impl<V: Sync> Sync for IterMut<'_, V> {}

impl<'a, V> Iterator for IterMut<'a, V> {
    type Item = (Point, &'a mut V);
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.run.bits == 0 {
            let tiles = self.tiles;
            // SAFETY: The index only names tiles of the map, which `self` borrows mutably. The
            // bitmap is copied, and no reference into a tile is ever given out.
            self.run = self.runs.next(|i| unsafe { (*tiles.add(i)).bits })?;
            // SAFETY: As above. This reference to the tile lives for this block only, and values
            // given out before are not part of the tile but of its `Vec`'s allocation.
            let (first, count) = unsafe {
                let tile = &mut *tiles.add(self.run.tile);
                let rank = tile.rank(self.run.cell());
                let count = self.run.bits.count_ones() as usize;
                debug_assert!(rank + count <= tile.values.len());
                (tile.values.as_mut_ptr().add(rank), count)
            };
            // SAFETY: `values` has one element per set bit, in the order of the bits, so the keys
            // of this row are the `count` elements from `rank`. Each row comes once, so no other
            // reference to them exists, and the map stays borrowed for `'a`.
            self.values = unsafe { core::slice::from_raw_parts_mut(first, count) }.iter_mut();
        }
        self.left -= 1;
        Some((self.run.next()?, self.values.next()?))
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl<V> ExactSizeIterator for IterMut<'_, V> {}
impl<V> core::iter::FusedIterator for IterMut<'_, V> {}

impl<'a, V> IntoIterator for &'a GridMap<V> {
    type Item = (Point, &'a V);
    type IntoIter = Iter<'a, V>;
    #[inline]
    fn into_iter(self) -> Iter<'a, V> {
        self.iter()
    }
}

impl<'a, V> IntoIterator for &'a mut GridMap<V> {
    type Item = (Point, &'a mut V);
    type IntoIter = IterMut<'a, V>;
    #[inline]
    fn into_iter(self) -> IterMut<'a, V> {
        self.iter_mut()
    }
}

impl<V> IntoIterator for GridMap<V> {
    type Item = (Point, V);
    type IntoIter = std::vec::IntoIter<(Point, V)>;
    /// Every entry in ascending key order. Gathers them in a `Vec` first.
    fn into_iter(mut self) -> Self::IntoIter {
        let tiles = &mut self.tiles;
        let mut values: Vec<_> = (tiles.iter_mut())
            .map(|tile| core::mem::take(&mut tile.values).into_iter())
            .collect();
        let mut runs = Runs::new(self.window, self.sparse.as_deref(), (i32::MIN, i32::MIN));
        let mut all = Vec::with_capacity(self.len);
        while let Some(mut run) = runs.next(|i| tiles[i].bits) {
            while let Some(key) = run.next() {
                all.push((key, values[run.tile].next().expect("a value per bit")));
            }
        }
        all.into_iter()
    }
}

impl<V> Extend<(Point, V)> for GridMap<V> {
    fn extend<I: IntoIterator<Item = (Point, V)>>(&mut self, entries: I) {
        for (key, value) in entries {
            self.insert(key, value);
        }
    }
}

impl<V> FromIterator<(Point, V)> for GridMap<V> {
    fn from_iter<I: IntoIterator<Item = (Point, V)>>(entries: I) -> Self {
        let mut map = Self::new();
        map.extend(entries);
        map
    }
}

impl<V: PartialEq> PartialEq for GridMap<V> {
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && self.iter().eq(other)
    }
}

impl<V: Eq> Eq for GridMap<V> {}

impl<V: fmt::Debug> fmt::Debug for GridMap<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self).finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl<V> GridMap<V> {
        /// Checks what the lookups and `IterMut` rely on.
        fn check(&self) {
            let held = |tile: &&Tile<V>| !tile.values.is_empty();
            assert_eq!(self.used, self.tiles.iter().filter(held).count());
            assert_eq!(self.len, self.tiles.iter().map(|t| t.values.len()).sum());
            for tile in &self.tiles {
                let mut before = 0;
                for (word, counted) in tile.bits.iter().zip(tile.before) {
                    assert_eq!(usize::from(counted), before);
                    before += word.count_ones() as usize;
                }
                assert_eq!(tile.values.len(), before);
            }
            if let Some(sparse) = &self.sparse {
                assert_eq!(self.window.area(), 0);
                assert_eq!(self.used, self.tiles.len());
                assert_eq!(sparse.places.len(), self.tiles.len());
                assert_eq!(sparse.tiles.len(), self.tiles.len());
                for (at, i) in sparse.tiles.iter().zip(0..) {
                    assert_eq!(sparse.places[at], i);
                }
            } else {
                assert_eq!(self.window.area(), self.tiles.len());
                let most = SMALL_WINDOW.max(2 * WINDOW_PER_USED * self.used);
                assert!(self.tiles.len() <= most, "in proportion");
            }
        }
    }

    #[test]
    fn alternating_outliers_stop_moving_the_window() {
        let mut map = GridMap::new();
        for x in 0..16 {
            for z in 0..16 {
                map.insert((x << TILE_BITS, z << TILE_BITS), x + z);
            }
        }
        assert!(map.sparse.is_none());
        let outliers = [(-8 << TILE_BITS, 0), (23 << TILE_BITS, 0)];
        for key in outliers {
            map.insert(key, 99);
            assert_eq!(map.remove(key), Some(99));
        }
        // Both sides fit now, or the sparse directory handles them without relocating.
        let window = map.window;
        for key in outliers {
            map.insert(key, 99);
            assert_eq!(map.window.low, window.low);
            assert_eq!(map.window.size, window.size);
            assert_eq!(map.remove(key), Some(99));
        }
        map.check();
    }

    #[test]
    fn sparse_iter_mut_keeps_rows_and_tiles_disjoint() {
        let mut map = GridMap::new();
        for key in [(0, 0), (0, 16), (1, 1), (15, 15), (16, 0), (i32::MAX, 0)] {
            map.insert(key, 0);
        }
        assert!(map.sparse.is_some());
        map.remove((16, 0)); // Swap the last tile into a hole in the sparse directory.
        map.check();
        let entries: Vec<_> = map.iter_mut().collect();
        for (i, (_, v)) in entries.into_iter().enumerate() {
            *v = i;
        }
        assert!(map.values().copied().eq(0..5));
    }

    #[test]
    fn index_stays_consistent_as_it_changes_its_form() {
        let mut map = GridMap::new();
        let (mut was_sparse, mut changes) = (false, 0);
        let mut check = |map: &GridMap<u32>| {
            map.check();
            changes += usize::from(map.sparse.is_some() != was_sparse);
            was_sparse = map.sparse.is_some();
        };
        // A cluster, then lone keys at a stride: too far apart, until those between are filled.
        for i in 0..40 {
            map.insert((i / 7, i % 7), 0);
            check(&map);
        }
        assert!(map.sparse.is_none());
        for i in 0..400 {
            map.insert((i / 20 * 48, i % 20 * 48), 1);
            check(&map);
        }
        assert!(map.sparse.is_some());
        for i in 0..3_600 {
            map.insert((i / 60 * 16, i % 60 * 16), 2);
            check(&map);
        }
        assert!(map.sparse.is_none(), "every tile of the square is in use");
        // All but one side goes, and the window with it. An outlier comes and goes.
        map.retain(|(x, _), _| x == 0);
        check(&map);
        assert!(map.sparse.is_none());
        map.insert((i32::MAX, i32::MIN), 3);
        check(&map);
        assert!(map.sparse.is_some());
        map.remove((i32::MAX, i32::MIN));
        check(&map);
        assert!(map.sparse.is_none(), "it fits a window again at once");
        // Lone keys go one by one, from a map that never fits a window.
        map.extend((0..500).map(|i| ((i * 7_919, -i * 104_729), 4)));
        check(&map);
        while let Some((key, _)) = map.first_at_or_after((0, i32::MIN)) {
            map.remove(key);
            check(&map);
        }
        assert!(map.is_empty() && changes >= 5, "{changes} changes of form");
    }
}
