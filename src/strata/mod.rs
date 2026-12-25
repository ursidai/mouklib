//! [`StrataBitmap`]: compressed, immutable `u32` set with vectorized intersection on the
//! compressed form.
//!
//! # The Idea: Transposed Elias-Fano
//! Elias-Fano splits each value into a bucket number and an $\ell$-bit suffix, and stores the
//! suffixes bucket by bucket. That is compact but serial: finding out what is in bucket $h$ needs
//! a `select`, so intersecting two lists proceeds one element at a time.
//!
//! Strata stores the *same suffixes in a different order*. Buckets become SIMD lanes, and
//! **stratum $j$ holds the $j$-th suffix of every bucket that has one**. Bucket occupancies are
//! kept as small fixed-width counts, so
//!
//! - the lanes present in stratum $j$ are `counts > j`: one instruction, with no dependency on
//!   any other stratum;
//! - `vpexpandb` drops a stratum's packed suffixes into their lanes in one instruction;
//! - two sets agree on a suffix in bucket $h$ iff lane $h$ matches in some pair of strata, so one
//!   `vpcmpeqb` tests **64 buckets at once** and there are no data-dependent branches to
//!   mispredict.
//!
//! Lane sets are nested (every lane in stratum $j+1$ is in stratum $j$). As the left side gets
//! deeper its lane set shrinks, so the number of right-hand strata worth comparing only ever goes
//! down. One monotone cursor finds it, and a deep bucket on one side costs nothing unless the
//! *same* bucket is deep on the other.
//!
//! Comparing whole strata is wasteful when one side is sparse and the other deep. Then the sparse
//! side is taken as a list and *sifted* through the other's strata: each value finds its suffix by
//! counting the lanes below its own, and drops out once it cannot match any more.
//!
//! # Layout
//! The universe is cut into $2^{24}$-value *spans* of 256 *chunks*. Each chunk uses whichever
//! form is smallest:
//!
//! | Density | Form | Bits per element |
//! |---|---|---|
//! | up to ~28 per chunk | strata of 16-bit suffixes, one lane per **chunk** of the span | $\approx 17$ + a shared 256-lane count table |
//! | up to ~190 | strata of 10-bit suffixes (a byte and a packed 2-bit *crumb*), 64 lanes per chunk | $10 + 64b/n$, $b$ = count width |
//! | up to ~2,000 | strata of 8-bit suffixes, 256 lanes per chunk | $8 + 256b/n$ |
//! | up to ~16,000 | 512-bit blocks: byte-occupancy mask, 3-bit index for one-bit bytes, literal otherwise | 8 → 4.8 |
//! | above | plain 64 Kibit bitmap | $2^{16}/n$ |
//! | clustered | runs | 32 per run |
//!
//! The block form decodes 512 bits with two `vpexpandb`; sparse and dense chunks alike are
//! intersected without a scalar merge loop. When a 64-lane chunk meets a 256-lane one, each wide
//! lane is replicated over the four beneath it and the crumb selects the right copy.
//!
//! That is [`Layout::Strata`]. [`Layout::Sliced`] stores every chunk as slices of 256 values
//! instead, each a list of bytes or a 256-bit map. Choose it if values are clustered.
//!
//! # Where It Shines
//! - **Posting lists, facets, and visibility sets** that are built once and intersected often.
//!   At random densities below one value in 16 they are 9% to 59% smaller than Roaring, above
//!   that never larger.
//! - **Memory-mapped indexes:** the in-memory form *is* the file form. See [`crate::image`].
//!
//! Speed depends on the CPU and on density. The figures below were measured with **AVX-512
//! VBMI2**. With only AVX2, real queries take about 1.3 times as long, still less than in CRoaring.
//!
//! Sparse, dense, and clustered sets intersect faster than in Roaring,
//! up to 6 times when counting and more when listing. The weak spot is the band from about 30 to
//! 250 values per 65,536: there CRoaring counts up to twice as fast, and around 30 the `roaring`
//! crate is ahead too. The repository README has the measurements.
//!
//! # Where to Use Something Else
//! - Sets that change element by element: use `roaring`, or [`crate::bit_trie::BitTrie64`] for a
//!   dense 24-bit universe. `StrataBitmap` is immutable; set operations build new ones.
//! - Millions of tiny sets: every set carries about 200 bytes of fixed overhead.
//! - `u64` values, or `select`/`next_geq` by rank: use [`crate::elias_fano::EliasFano`].
//!
//! # Example
//! ```
//! use mouklib::strata::StrataBitmap;
//!
//! let threes = StrataBitmap::from_sorted(&(0..100_000).step_by(3).collect::<Vec<u32>>());
//! let fives: StrataBitmap = (0..100_000).step_by(5).collect();
//!
//! assert_eq!(threes.intersection_len(&fives), 6_667);
//! let both = threes.intersection(&fives);
//! assert_eq!(both.iter().take(3).collect::<Vec<_>>(), [0, 15, 30]);
//! assert!(both.contains(45) && !both.contains(46));
//! ```

mod build;
mod kernel;
mod narrow;
mod slices;
#[cfg(test)]
mod tests;

use core::fmt;
use core::mem::MaybeUninit;
use core::ops::Range;

use crate::image::{ImageError, Load, Mappable, SharedSlice, Store};
use kernel::{Backend, Kernel, Op, read_u64};
use narrow::Narrow;
use slices::Slices;

/// Stack room for a node's expanded strata: at most 63, and one of padding.
const MAX_DEPTH: usize = 64;
/// Zero words after the last container, so that 64-byte loads never leave the image.
const PAD_WORDS: usize = 8;
/// Lanes per strata node: chunks of a span, or 256-value buckets of a chunk.
const LANES: usize = 256;

const KIND_LANES: u64 = 0;
const KIND_BLOCKS: u64 = 1;
const KIND_RAW: u64 = 2;
const KIND_RUNS: u64 = 3;
const KIND_NARROW: u64 = 4;
const KIND_SLICES: u64 = 5;

/// How a [`StrataBitmap`] stores chunks of 65,536 values.
///
/// Any two sets can be intersected, but it is fastest if they share a layout, so choose one for
/// an entire index.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Layout {
    /// The smallest form for each chunk, mostly transposed.
    #[default]
    Strata,
    /// Every 256 values as a list of bytes or a 256-bit map, as in
    /// [sliced sequences](https://arxiv.org/abs/1907.01032). Made for **clustered** values, such as
    /// posting lists over documents that are numbered so that similar ones are neighbours. On the
    /// repository's lists of that kind, intersections take 32% less time without AVX-512 and 15%
    /// less with it, in 5% more space. On lists without such an order this layout is larger by 18%
    /// and slower.
    Sliced,
}

/// Compressed immutable set of `u32` with SIMD intersection on the compressed form.
///
/// See the [module documentation](self) for the layout and for when to prefer something else.
///
/// Queries run on **AVX-512 VBMI2**, **AVX2 + BMI2**, or portable code, chosen at runtime; the
/// stored bytes are identical on all of them. `Clone` is $O(1)$ and shares storage.
#[derive(Clone)]
pub struct StrataBitmap {
    /// Span directory (2 words per span), then spans, then [`PAD_WORDS`] zeros.
    words: SharedSlice<u64>,
    len: u64,
    spans: usize,
    min: u32,
    max: u32,
    layout: Layout,
    backend: Backend,
}

impl fmt::Debug for StrataBitmap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StrataBitmap")
            .field("len", &self.len)
            .field("min", &self.min())
            .field("max", &self.max())
            .field("memory_bytes", &self.memory_bytes())
            .finish()
    }
}

impl PartialEq for StrataBitmap {
    /// Whether the values are equal, whatever the layouts. Equal sets of the same layout and
    /// version are equal bytes; otherwise the values are compared.
    fn eq(&self, other: &Self) -> bool {
        self.len == other.len && (self.words[..] == other.words[..] || self.iter().eq(other.iter()))
    }
}

impl Eq for StrataBitmap {}

impl Default for StrataBitmap {
    fn default() -> Self {
        Self::from_sorted(&[])
    }
}

impl FromIterator<u32> for StrataBitmap {
    /// Collect values in any order.
    fn from_iter<I: IntoIterator<Item = u32>>(iter: I) -> Self {
        let mut v: Vec<u32> = iter.into_iter().collect();
        if !v.is_sorted() {
            crate::ops::radix_sort_u32(&mut v);
        }
        Self::from_sorted(&v)
    }
}

impl<'a> IntoIterator for &'a StrataBitmap {
    type Item = u32;
    type IntoIter = Iter<'a>;
    fn into_iter(self) -> Iter<'a> {
        self.iter()
    }
}

impl Mappable for StrataBitmap {
    const KIND: [u8; 4] = *b"STRA";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.len);
        out.word(self.layout as u64 | (self.spans as u64) << 8);
        out.word(self.min as u64 | (self.max as u64) << 32);
        out.word(self.words.len() as u64);
        out.slice(&self.words);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let (len, shape, bounds, words) = (from.word()?, from.word()?, from.word()?, from.size()?);
        let layout = match shape & 0xFF {
            0 => Layout::Strata,
            1 => Layout::Sliced,
            _ => return Err(ImageError::BadHeader),
        };
        let spans = shape >> 8;
        if spans > 256 || words < spans as usize * 2 + PAD_WORDS || (len == 0) != (spans == 0) {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            words: from.slice(words)?,
            len,
            spans: spans as usize,
            min: bounds as u32,
            max: (bounds >> 32) as u32,
            layout,
            backend: Backend::detect(),
        })
    }
}

impl StrataBitmap {
    /// Compress a **non-decreasing** slice. Duplicates are stored once.
    ///
    /// # Panics
    /// Panics if `sorted` is not sorted.
    pub fn from_sorted(sorted: &[u32]) -> Self {
        Self::with_layout(sorted, Layout::default())
    }

    /// Compress a **non-decreasing** slice in the given [`Layout`]. Duplicates are stored once.
    ///
    /// # Panics
    /// Panics if `sorted` is not sorted.
    pub fn with_layout(sorted: &[u32], layout: Layout) -> Self {
        assert!(
            sorted.is_sorted(),
            "StrataBitmap input must be non-decreasing"
        );
        let (words, spans, len) = build::encode(sorted, layout);
        Self {
            words: words.into(),
            len,
            spans,
            min: sorted.first().copied().unwrap_or(0),
            max: sorted.last().copied().unwrap_or(0),
            layout,
            backend: Backend::detect(),
        }
    }

    /// The layout this set was built with. Set operations keep that of their left side.
    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Number of values.
    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Smallest value.
    pub fn min(&self) -> Option<u32> {
        (self.len != 0).then_some(self.min)
    }

    /// Largest value.
    pub fn max(&self) -> Option<u32> {
        (self.len != 0).then_some(self.max)
    }

    /// Size of the compressed representation in bytes (heap or mapped).
    pub fn memory_bytes(&self) -> usize {
        self.words.len() * 8
    }

    /// Bits stored per element, directories and padding included.
    pub fn bits_per_element(&self) -> f64 {
        if self.len == 0 {
            0.0
        } else {
            self.memory_bytes() as f64 * 8.0 / self.len as f64
        }
    }

    /// Membership test.
    pub fn contains(&self, value: u32) -> bool {
        struct Contains<'a>(&'a StrataBitmap, u32);
        impl Op for Contains<'_> {
            type Out = bool;
            #[inline(always)]
            unsafe fn run<K: Kernel>(self) -> bool {
                // SAFETY: `dispatch` checked the features `K` needs.
                unsafe {
                    let mut probe = Probe::<K>::new(self.0);
                    probe.load(self.1 >> 16);
                    probe.test(self.1)
                }
            }
        }
        if value < self.min || value > self.max {
            return false;
        }
        self.backend.dispatch(Contains(self, value))
    }

    /// Number of values present in both sets, without materializing them.
    pub fn intersection_len(&self, other: &Self) -> usize {
        self.intersect_with(other, Count(0)).0
    }

    /// Append the values present in both sets to `out`, in ascending order.
    pub fn intersect_into(&self, other: &Self, out: &mut Vec<u32>) {
        self.intersect_with(other, Collect { out });
    }

    /// The values present in both sets.
    pub fn intersection(&self, other: &Self) -> Self {
        let mut v = Vec::new();
        self.intersect_into(other, &mut v);
        Self::from_sorted(&v)
    }

    /// Append the values present in **every** set to `out`, in ascending order. The two smallest
    /// sets are intersected first and the survivors are tested against the rest, smallest first.
    /// With no sets, nothing is appended.
    pub fn intersect_many_into(sets: &[&Self], out: &mut Vec<u32>) {
        let mut order: Vec<&Self> = sets.to_vec();
        order.sort_by_key(|s| s.len);
        match order[..] {
            [] => {}
            [only] => out.extend(only),
            [a, b, ref rest @ ..] => {
                let mut v = Vec::new();
                a.intersect_into(b, &mut v);
                for s in rest {
                    s.retain_common(&mut v);
                }
                out.append(&mut v);
            }
        }
    }

    /// Remove from `sorted` every value that is not in this set. Cheapest when `sorted` is
    /// ascending, because consecutive values share a decoded container.
    pub fn retain_common(&self, sorted: &mut Vec<u32>) {
        struct Retain<'a>(&'a StrataBitmap, &'a mut Vec<u32>);
        impl Op for Retain<'_> {
            type Out = ();
            #[inline(always)]
            unsafe fn run<K: Kernel>(self) {
                let mut probe = Probe::<K>::new(self.0);
                let v = &mut self.1[..];
                let (mut start, mut kept) = (0, 0);
                while start < v.len() {
                    // One chunk's values, or as many as fit in a sieve.
                    let (key, most) = (v[start] >> 16, v.len().min(start + SIFT_MAX));
                    let mut end = start + 1;
                    while end < most && v[end] >> 16 == key {
                        end += 1;
                    }
                    // SAFETY: `dispatch` checked the features `K` needs.
                    unsafe {
                        probe.load(key);
                        if let Some(&next) = v.get(end) {
                            probe.prefetch(next >> 16);
                        }
                        kept = probe.retain(v, start..end, kept);
                    }
                    start = end;
                }
                self.1.truncate(kept);
            }
        }
        self.backend.dispatch(Retain(self, sorted));
    }

    /// The values present in either set.
    pub fn union(&self, other: &Self) -> Self {
        self.combine(other, true, |a, b| a | b)
    }

    /// The values present in `self` but not in `other`.
    pub fn difference(&self, other: &Self) -> Self {
        self.combine(other, false, |a, b| a & !b)
    }

    /// The values present in exactly one of the sets.
    pub fn symmetric_difference(&self, other: &Self) -> Self {
        self.combine(other, true, |a, b| a ^ b)
    }

    /// Chunkwise bitmap operation. `f(0, b)` must be zero unless `both` is set.
    fn combine(&self, other: &Self, both: bool, f: impl Fn(u64, u64) -> u64) -> Self {
        let mut keys = self.chunk_keys();
        if both {
            keys.extend(other.chunk_keys());
            keys.sort_unstable();
            keys.dedup();
        }
        let (mut out, mut vals) = (Vec::new(), Vec::new());
        let mut bits = [vec![0u64; 1024], vec![0u64; 1024]];
        for key in keys {
            for (set, bits) in [self, other].into_iter().zip(&mut bits) {
                vals.clear();
                set.decode_chunk(key, &mut vals);
                bits.fill(0);
                for &v in &vals {
                    bits[(v as u16 >> 6) as usize] |= 1 << (v & 63);
                }
            }
            for i in 0..1024 {
                let mut w = f(bits[0][i], bits[1][i]);
                while w != 0 {
                    out.push((key as u32) << 16 | (i as u32) << 6 | w.trailing_zeros());
                    w &= w - 1;
                }
            }
        }
        Self::with_layout(&out, self.layout)
    }

    /// Iterate over the values in ascending order.
    pub fn iter(&self) -> Iter<'_> {
        Iter {
            set: self,
            buf: Vec::new(),
            pos: 0,
            key: 0,
            left: self.len as usize,
        }
    }

    /// All values in ascending order.
    pub fn to_vec(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.len as usize + 80);
        let mut key = 0;
        while let Some(next) = self.decode_from(key, usize::MAX, &mut out) {
            key = next;
        }
        out
    }

    fn intersect_with<S: Sink>(&self, other: &Self, sink: S) -> S {
        struct Intersect<'a, S>(&'a StrataBitmap, &'a StrataBitmap, S);
        impl<S: Sink> Op for Intersect<'_, S> {
            type Out = S;
            #[inline(always)]
            unsafe fn run<K: Kernel>(mut self) -> S {
                // SAFETY: `dispatch` checked the features `K` needs.
                unsafe { intersect::<K, S>(self.0, self.1, &mut self.2) };
                self.2
            }
        }
        if self.len == 0 || other.len == 0 || self.min > other.max || other.min > self.max {
            return sink;
        }
        self.backend.dispatch(Intersect(self, other, sink))
    }

    #[inline(always)]
    fn ctx(&self) -> Ctx<'_> {
        Ctx { words: &self.words }
    }

    #[inline(always)]
    fn span(&self, i: usize) -> Option<Span<'_>> {
        self.ctx().span(self.words[2 * i], self.words[2 * i + 1])
    }

    /// Index of the span with this key.
    #[inline(always)]
    fn find_span(&self, key: u8) -> Option<usize> {
        (0..self.spans).find(|&i| self.words[2 * i] as u8 == key)
    }

    /// Keys (`value >> 16`) of the chunks that may hold values, ascending.
    fn chunk_keys(&self) -> Vec<u16> {
        struct Keys<'a>(&'a StrataBitmap);
        impl Op for Keys<'_> {
            type Out = Vec<u16>;
            #[inline(always)]
            unsafe fn run<K: Kernel>(self) -> Vec<u16> {
                let mut out = Vec::new();
                for i in 0..self.0.spans {
                    let Some(s) = self.0.span(i) else { continue };
                    // SAFETY: `dispatch` checked the features `K` needs.
                    let light = unsafe { s.light.open::<K>(s.ctx) };
                    for w in 0..4 {
                        let mut m = s.heavy[w];
                        if let Some(g) = &light {
                            // SAFETY: as above.
                            m |= unsafe { K::gt8(g.counts[w], 0) };
                        }
                        while m != 0 {
                            let c = (w as u32) << 6 | m.trailing_zeros();
                            out.push((s.key as u16) << 8 | c as u16);
                            m &= m - 1;
                        }
                    }
                }
                out
            }
        }
        self.backend.dispatch(Keys(self))
    }

    /// Append the values of one chunk.
    fn decode_chunk(&self, key: u16, out: &mut Vec<u32>) {
        struct One<'a>(&'a StrataBitmap, u16, &'a mut Vec<u32>);
        impl Op for One<'_> {
            type Out = ();
            #[inline(always)]
            unsafe fn run<K: Kernel>(self) {
                let key = (self.1 >> 8) as u8;
                let Some(s) = self.0.find_span(key).and_then(|i| self.0.span(i)) else {
                    return;
                };
                // SAFETY: `dispatch` checked the features `K` needs.
                unsafe {
                    let light = s.light.open::<K>(s.ctx);
                    s.decode_chunk::<K>(light.as_ref(), self.1 as u8 as usize, self.2);
                }
            }
        }
        self.backend.dispatch(One(self, key, out));
    }

    /// Append chunks starting at `key` until at least `want` values were added. Returns the next
    /// key to continue from, or `None` at the end.
    fn decode_from(&self, key: u32, want: usize, out: &mut Vec<u32>) -> Option<u32> {
        struct From<'a>(&'a StrataBitmap, u32, usize, &'a mut Vec<u32>);
        impl Op for From<'_> {
            type Out = Option<u32>;
            #[inline(always)]
            unsafe fn run<K: Kernel>(self) -> Option<u32> {
                let Self(set, key, want, out) = self;
                let start = out.len();
                for i in 0..set.spans {
                    let Some(s) = set.span(i) else { continue };
                    if (s.key as u32) < key >> 8 {
                        continue;
                    }
                    let first = if s.key as u32 == key >> 8 {
                        key as usize & 255
                    } else {
                        0
                    };
                    // SAFETY: `dispatch` checked the features `K` needs.
                    let light = unsafe { s.light.open::<K>(s.ctx) };
                    for c in first..LANES {
                        // SAFETY: as above.
                        unsafe { s.decode_chunk::<K>(light.as_ref(), c, out) };
                        if out.len() - start >= want {
                            return Some(((s.key as u32) << 8 | c as u32) + 1);
                        }
                    }
                }
                None
            }
        }
        self.backend.dispatch(From(self, key, want, out))
    }
}

/// Ascending iterator over a [`StrataBitmap`], decoding a few chunks at a time.
#[derive(Debug)]
pub struct Iter<'a> {
    set: &'a StrataBitmap,
    buf: Vec<u32>,
    pos: usize,
    key: u32,
    left: usize,
}

impl Iterator for Iter<'_> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        if self.pos == self.buf.len() {
            if self.key == u32::MAX {
                return None;
            }
            self.buf.clear();
            self.pos = 0;
            self.key = self
                .set
                .decode_from(self.key, 1024, &mut self.buf)
                .unwrap_or(u32::MAX);
            if self.buf.is_empty() {
                self.left = 0;
                return None;
            }
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        self.left = self.left.saturating_sub(1);
        Some(v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        // A lower bound of 0 stays correct even over a damaged image.
        (0, Some(self.left.max(self.buf.len() - self.pos)))
    }
}

// ============================================================================
// Parsing. Every offset that comes from the payload is checked here, once.
// ============================================================================

#[derive(Clone, Copy)]
struct Ctx<'a> {
    words: &'a [u64],
}

impl<'a> Ctx<'a> {
    #[inline(always)]
    fn ptr(self) -> *const u8 {
        self.words.as_ptr().cast()
    }

    /// Last byte offset at which a 64-byte load is in bounds.
    #[inline(always)]
    fn limit(self) -> usize {
        // Every constructor guarantees at least `PAD_WORDS` words.
        (self.words.len() - PAD_WORDS) * 8
    }

    #[inline(always)]
    fn span(self, dir: u64, offset: u64) -> Option<Span<'a>> {
        let at = usize::try_from(offset).ok()?;
        let count = (dir >> 8) as usize & 0x1FF;
        let head = self.words.get(at..)?.get(..4 + count)?;
        let heavy = [head[0], head[1], head[2], head[3]];
        // The directory is indexed by rank in this mask.
        if heavy.iter().map(|m| m.count_ones() as usize).sum::<usize>() != count {
            return None;
        }
        Some(Span {
            ctx: self,
            key: dir as u8,
            heavy,
            dir: &head[4..],
            at,
            light: Lanes {
                at: at + 4 + count,
                n: (dir >> 32) as usize,
                bits: ((dir >> 20) & 7) as u32,
                masked: dir >> 23 & 1 != 0,
                width: 2,
                depth: (dir >> 24) as usize & 0x3F,
            },
        })
    }
}

/// $2^{24}$ consecutive values.
#[derive(Clone, Copy)]
struct Span<'a> {
    ctx: Ctx<'a>,
    key: u8,
    /// Chunks with a container of their own. The others live in `light`.
    heavy: [u64; 4],
    dir: &'a [u64],
    at: usize,
    light: Lanes,
}

enum Container<'a> {
    Lanes(Ctx<'a>, Lanes),
    Narrow(Narrow<'a>),
    Blocks(Blocks<'a>),
    Slices(Slices<'a>),
    Raw(&'a [u64; 1024]),
    Runs(&'a [u64], usize),
}

#[inline(always)]
fn has(mask: &[u64; 4], i: usize) -> bool {
    mask[i >> 6] >> (i & 63) & 1 != 0
}

#[inline(always)]
fn rank(mask: &[u64; 4], i: usize) -> usize {
    let mut r = (mask[i >> 6] & ((1 << (i & 63)) - 1)).count_ones();
    for m in &mask[..i >> 6] {
        r += m.count_ones();
    }
    r as usize
}

impl<'a> Span<'a> {
    /// Container of heavy chunk `c`.
    #[inline(always)]
    fn container(&self, c: usize) -> Option<Container<'a>> {
        let d = *self.dir.get(rank(&self.heavy, c))?;
        let at = self.at + (d & 0xFFFF_FFFF) as usize;
        let n = (d >> 32 & 0xFFFF) as usize + 1;
        let aux = (d >> 48 & 0xFFF) as usize;
        let body = self.ctx.words.get(at..)?;
        Some(match d >> 60 {
            kind @ (KIND_LANES | KIND_NARROW) => {
                let (bits, masked) = (aux as u32 & 7, aux & 8 != 0);
                let node = Lanes {
                    at,
                    n,
                    bits,
                    masked,
                    width: 1,
                    depth: aux >> 4 & 0x3F,
                };
                if kind == KIND_LANES {
                    Container::Lanes(self.ctx, node)
                } else {
                    Container::Narrow(Narrow {
                        ctx: self.ctx,
                        node,
                    })
                }
            }
            KIND_BLOCKS => {
                let (&[m0, m1], rest) = body.split_first_chunk::<2>()?;
                let count = (m0.count_ones() + m1.count_ones()) as usize;
                let masks = rest.get(..count)?;
                let skip = rest[count..].get(..count.div_ceil(16))?;
                let payload = (at + 2 + count + skip.len()) * 8;
                Container::Blocks(Blocks {
                    ctx: self.ctx,
                    present: [m0, m1],
                    masks,
                    skip,
                    payload,
                })
            }
            KIND_SLICES => Container::Slices(Slices::new(self.ctx, at)?),
            KIND_RAW => Container::Raw(body.first_chunk()?),
            KIND_RUNS => Container::Runs(body.get(..aux.div_ceil(2))?, aux),
            _ => return None,
        })
    }

    /// Append the values of chunk `c`.
    #[inline(always)]
    unsafe fn decode_chunk<K: Kernel>(
        &self,
        light: Option<&Groups<K>>,
        c: usize,
        out: &mut Vec<u32>,
    ) {
        let base = (self.key as u32) << 24 | (c as u32) << 16;
        if !has(&self.heavy, c) {
            if let Some(g) = light {
                // SAFETY: `g` came from `open`, which checked the payload.
                unsafe { g.for_lane16(self.ctx, c, |v| out.push(base | v as u32)) };
            }
            return;
        }
        let Some(container) = self.container(c) else {
            return;
        };
        if let Container::Narrow(node) = container {
            let mut vals = [0; 256];
            // SAFETY: the caller runs with `K`'s features.
            let n = unsafe { node.values::<K>(&mut vals) };
            out.extend(vals[..n].iter().map(|&v| base | v as u32));
            return;
        }
        let mut buf = MaybeUninit::uninit();
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            let bits = container.bitmap::<K>(&mut buf, [!0; 4]);
            for (i, b) in bits.as_chunks::<8>().0.iter().enumerate() {
                emit_block::<K>(out, base + (i as u32) * 512, K::load(b.as_ptr().cast()));
            }
        }
    }
}

#[inline(always)]
unsafe fn emit_block<K: Kernel>(out: &mut Vec<u32>, base: u32, v: K::V) {
    // SAFETY: room for 512 values plus the slack `emit` needs is reserved, and `set_len` covers
    // only values that were written.
    unsafe {
        let n = K::popcount(v) as usize;
        if n == 0 {
            return;
        }
        out.reserve(n + 80);
        let b = K::store(v);
        let mut p = out.as_mut_ptr().add(out.len());
        for (i, w) in b.0.as_chunks::<8>().0.iter().enumerate() {
            p = p.add(K::emit(p, base + (i as u32) * 64, u64::from_ne_bytes(*w)));
        }
        out.set_len(out.len() + n);
    }
}

// ============================================================================
// Strata nodes
// ============================================================================

/// A strata node of 256 lanes, not yet decoded.
#[derive(Clone, Copy)]
struct Lanes {
    /// Word offset of the count table.
    at: usize,
    n: usize,
    /// Width of a packed count.
    bits: u32,
    /// Counts are stored minus one, for occupied lanes only, after a 256-bit occupancy mask.
    masked: bool,
    /// Suffix size in bytes.
    width: usize,
    /// Number of strata.
    depth: usize,
}

/// Decoded counts and validated payload offsets of a strata node, in groups of 64 lanes.
struct Groups<K: Kernel> {
    counts: [K::V; 4],
    /// Byte offset of each group's suffixes: stratum 0, then stratum 1, and so on.
    payload: [usize; 4],
    /// Strata in the node, at most 63.
    depth: usize,
}

impl Lanes {
    /// Decode the counts and find where the suffixes start, or `None` if the node is empty or
    /// damaged. The counts themselves are not validated.
    #[inline(always)]
    unsafe fn counts<K: Kernel>(self, ctx: Ctx<'_>) -> Option<([K::V; 4], usize)> {
        if self.n == 0 || self.bits > 6 {
            return None;
        }
        let limit = ctx.limit();
        let mut pos = self.at.checked_mul(8)?;
        // SAFETY: each 64-byte load is preceded by a check of its offset against `limit`.
        unsafe {
            let p = ctx.ptr();
            let mut counts = [K::zero(); 4];
            if self.masked {
                if pos > limit {
                    return None;
                }
                let m: [u64; 4] = core::array::from_fn(|w| read_u64(p.add(pos + 8 * w)));
                pos += 32;
                for w in 0..4 {
                    if pos > limit {
                        return None;
                    }
                    counts[w] = K::expand_inc(m[w], K::unpack(p.add(pos), self.bits));
                    pos += (m[w].count_ones() * self.bits).div_ceil(8) as usize;
                }
                pos = pos.next_multiple_of(8);
            } else {
                for c in &mut counts {
                    if pos > limit {
                        return None;
                    }
                    *c = K::unpack(p.add(pos), self.bits);
                    pos += 8 * self.bits as usize;
                }
            }
            Some((counts, pos))
        }
    }

    /// Decode the counts and locate every group. After `Some`, all suffixes that the counts imply
    /// lie at least 64 bytes before the end of the image.
    #[inline(always)]
    unsafe fn open<K: Kernel>(self, ctx: Ctx<'_>) -> Option<Groups<K>> {
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            let (counts, start) = self.counts::<K>(ctx)?;
            let mut payload = [0; 4];
            let mut pos = start;
            for w in 0..4 {
                payload[w] = pos;
                pos += K::sum8(counts[w]) * self.width;
            }
            if pos - start != self.n * self.width || pos > ctx.limit() {
                return None;
            }
            Some(Groups {
                counts,
                payload,
                depth: self.depth,
            })
        }
    }
}

impl<K: Kernel> Groups<K> {
    /// Visit the 16-bit suffixes of lane `l` in ascending order.
    #[inline(always)]
    unsafe fn for_lane16(&self, ctx: Ctx<'_>, l: usize, mut f: impl FnMut(u16)) {
        let (w, bit) = (l >> 6, l & 63);
        let mut p = self.payload[w];
        for j in 0..self.depth {
            // SAFETY: `open` checked that every counted suffix is in bounds.
            unsafe {
                let m = K::gt8(self.counts[w], j as u8);
                if m >> bit & 1 == 0 {
                    return;
                }
                let r = (m & ((1 << bit) - 1)).count_ones() as usize;
                f(ctx.ptr().add(p + 2 * r).cast::<u16>().read_unaligned());
                p += 2 * m.count_ones() as usize;
            }
        }
    }

    /// Masks and offsets of every 16-bit stratum of group `w`, for reading lanes out of order.
    #[inline(always)]
    unsafe fn index16(&self, w: usize) -> Index16 {
        let mut ix = Index16 {
            strata: [const { MaybeUninit::uninit() }; MAX_DEPTH],
            depth: self.depth,
        };
        let mut p = self.payload[w];
        for (j, s) in ix.strata[..self.depth].iter_mut().enumerate() {
            // SAFETY: the caller runs with `K`'s features.
            let m = unsafe { K::gt8(self.counts[w], j as u8) };
            s.write((m, p));
            p += 2 * m.count_ones() as usize;
        }
        ix
    }

    /// Expand every 8-bit stratum of group `w`, rounded up to an even number of vectors.
    ///
    /// An occupied lane with no suffix in a stratum repeats the one above it: a harmless
    /// duplicate that saves masking every comparison. Empty lanes stay zero, so callers mask with
    /// the occupied lanes once.
    #[inline(always)]
    unsafe fn expand8(&self, ctx: Ctx<'_>, w: usize, out: *mut K::V) {
        // SAFETY: `open` validated the payload; `out` has room for `MAX_DEPTH` vectors.
        unsafe {
            let mut p = ctx.ptr().add(self.payload[w]);
            let mut v = K::zero();
            for j in 0..self.depth {
                let m = K::gt8(self.counts[w], j as u8);
                v = K::expand8(v, m, p);
                out.add(j).write(v);
                p = p.add(m.count_ones() as usize);
            }
            out.add(self.depth).write(v);
        }
    }

    /// Visit the values of 8-bit group `w` as `(lane, suffix)`, stratum by stratum.
    #[inline(always)]
    unsafe fn for_group8(&self, ctx: Ctx<'_>, w: usize, mut f: impl FnMut(usize, u8)) {
        // SAFETY: `open` checked that every counted suffix is in bounds.
        unsafe {
            let mut p = ctx.ptr().add(self.payload[w]);
            for j in 0..self.depth {
                let mut m = K::gt8(self.counts[w], j as u8);
                while m != 0 {
                    f(m.trailing_zeros() as usize, *p);
                    p = p.add(1);
                    m &= m - 1;
                }
            }
        }
    }

    /// Whether lane `l` holds the suffix `x`. Suffixes ascend within a lane.
    #[inline(always)]
    unsafe fn has<const W: usize>(&self, ctx: Ctx<'_>, l: usize, x: u16) -> bool {
        let (w, bit) = (l >> 6, l & 63);
        let mut p = self.payload[w];
        for j in 0..self.depth {
            // SAFETY: `open` checked that every counted suffix is in bounds.
            unsafe {
                let m = K::gt8(self.counts[w], j as u8);
                if m >> bit & 1 == 0 {
                    return false;
                }
                let r = (m & ((1 << bit) - 1)).count_ones() as usize;
                let q = ctx.ptr().add(p + W * r);
                let v = if W == 1 {
                    *q as u16
                } else {
                    q.cast::<u16>().read_unaligned()
                };
                if v >= x {
                    return v == x;
                }
                p += W * m.count_ones() as usize;
            }
        }
        false
    }
}

/// See [`Groups::index16`].
struct Index16 {
    /// Lanes present and byte offset of the first suffix, for the first `depth` strata.
    strata: [MaybeUninit<(u64, usize)>; MAX_DEPTH],
    depth: usize,
}

impl Index16 {
    /// Copy out the ascending suffixes of lane `bit`. Returns how many there are.
    #[inline(always)]
    unsafe fn lane(&self, ctx: Ctx<'_>, bit: usize, out: &mut [u16; MAX_DEPTH]) -> usize {
        let mut n = 0;
        for (o, s) in out.iter_mut().zip(&self.strata[..self.depth]) {
            // SAFETY: `index16` wrote the first `depth`.
            let (m, p) = unsafe { s.assume_init() };
            if m >> bit & 1 == 0 {
                break;
            }
            let r = (m & ((1 << bit) - 1)).count_ones() as usize;
            // SAFETY: the offsets come from a node that `open` validated.
            *o = unsafe { ctx.ptr().add(p + 2 * r).cast::<u16>().read_unaligned() };
            n += 1;
        }
        n
    }
}

// ============================================================================
// Block containers
// ============================================================================

/// 512-bit blocks; only non-empty blocks are stored.
#[derive(Clone, Copy)]
struct Blocks<'a> {
    ctx: Ctx<'a>,
    present: [u64; 2],
    /// Occupied bytes of each stored block.
    masks: &'a [u64],
    /// `u16` payload offset of every fourth stored block.
    skip: &'a [u64],
    payload: usize,
}

/// Where the parts of one block lie.
#[derive(Clone, Copy)]
struct BlockParts {
    mask: u64,
    literal: u64,
    singles: usize,
    literals: usize,
    end: usize,
}

impl Blocks<'_> {
    /// Locate the parts of stored block `r`, whose payload starts at `pos`.
    #[inline(always)]
    unsafe fn parts<K: Kernel>(&self, r: usize, pos: usize) -> Option<BlockParts> {
        let limit = self.ctx.limit();
        let mask = *self.masks.get(r)?;
        if pos > limit {
            return None;
        }
        // SAFETY: `pos <= limit` leaves 64 readable bytes.
        unsafe {
            let occupied = mask.count_ones();
            // Stored blocks are never empty, but a damaged mask may be.
            let packed = read_u64(self.ctx.ptr().add(pos)) & (!0 >> (64 - occupied.max(1)));
            // Counted before `pdep`, so that the walk over the blocks does not wait for it.
            let n = packed.count_ones().min(occupied);
            let literal = K::pdep(packed, mask);
            let singles = pos + occupied.div_ceil(8) as usize;
            let literals = singles + (3 * (occupied - n)).div_ceil(8) as usize;
            let end = literals + n as usize;
            (literals <= limit).then_some(BlockParts {
                mask,
                literal,
                singles,
                literals,
                end,
            })
        }
    }

    #[inline(always)]
    unsafe fn decode<K: Kernel>(&self, b: BlockParts) -> K::V {
        // SAFETY: `parts` checked `literals`, the larger offset, against the limit.
        unsafe {
            let p = self.ctx.ptr();
            K::block(b.mask, b.literal, p.add(b.singles), p.add(b.literals))
        }
    }

    /// Membership test that touches one byte of payload, and none if the occupancy mask already
    /// rules `x` out.
    #[inline(always)]
    unsafe fn test<K: Kernel>(&self, x: u16) -> bool {
        let (b, byte, bit) = ((x >> 9) as usize, x >> 3 & 63, x as u8 & 7);
        let m = &self.present;
        if m[b >> 6] >> (b & 63) & 1 == 0 {
            return false;
        }
        let r = (m[b >> 6] & ((1 << (b & 63)) - 1)).count_ones() as usize
            + if b >= 64 {
                m[0].count_ones() as usize
            } else {
                0
            };
        if self.masks[r] >> byte & 1 == 0 {
            return false;
        }
        // SAFETY: the caller runs with `K`'s features, and `parts` checks every offset.
        unsafe {
            let mut pos =
                self.payload + (self.skip[r >> 4] >> (16 * (r >> 2 & 3)) & 0xFFFF) as usize;
            for q in r & !3..r {
                match self.parts::<K>(q, pos) {
                    Some(b) => pos = b.end,
                    None => return false,
                }
            }
            let Some(b) = self.parts::<K>(r, pos) else {
                return false;
            };
            self.byte(&b, byte as u32) >> bit & 1 != 0
        }
    }

    /// Byte `i < 64` of a block. It must be occupied.
    #[inline(always)]
    unsafe fn byte(&self, b: &BlockParts, i: u32) -> u8 {
        let below = (1u64 << i) - 1;
        let literals = (b.literal & below).count_ones() as usize;
        let p = self.ctx.ptr();
        // SAFETY: `parts` checked that 64 bytes can be read from either part.
        unsafe {
            if b.literal >> i & 1 != 0 {
                return *p.add(b.literals + literals);
            }
            let at = 3 * ((b.mask & below).count_ones() as usize - literals);
            let field = p.add(b.singles + at / 8).cast::<u16>().read_unaligned() >> (at % 8);
            1 << (field & 7)
        }
    }

    /// Decode the stored blocks selected by `wanted`.
    #[inline(always)]
    unsafe fn write<K: Kernel>(&self, wanted: [u64; 2], out: &mut Bitmap) {
        let (mut r, mut pos) = (0, self.payload);
        for h in 0..2 {
            let mut m = self.present[h];
            while m != 0 {
                // SAFETY: the caller runs with `K`'s features.
                unsafe {
                    let Some(b) = self.parts::<K>(r, pos) else {
                        return;
                    };
                    let i = m.trailing_zeros() as usize;
                    if wanted[h] >> i & 1 != 0 {
                        let block = out[(h << 6 | i) * 8..][..8].as_mut_ptr();
                        K::write(self.decode::<K>(b), block.cast());
                    }
                    pos = b.end;
                }
                r += 1;
                m &= m - 1;
            }
        }
    }
}

type Bitmap = [u64; 1024];

/// Set bits `start..=end`.
#[inline(always)]
fn fill(bits: &mut Bitmap, start: usize, end: usize) {
    let (a, b) = (start >> 6, end >> 6);
    let (lo, hi) = (!0u64 << (start & 63), !0u64 >> (63 - (end & 63)));
    if a == b {
        bits[a] |= lo & hi;
    } else {
        bits[a] |= lo;
        bits[a + 1..b].fill(!0);
        bits[b] |= hi;
    }
}

/// Run `i` as an inclusive range.
#[inline(always)]
fn run(words: &[u64], i: usize) -> (usize, usize) {
    let r = (words[i >> 1] >> (32 * (i & 1))) as usize;
    let start = r & 0xFFFF;
    (start, (start + (r >> 16 & 0xFFFF)).min(0xFFFF))
}

impl<'a> Container<'a> {
    /// The chunk as a plain bitmap, borrowed when it already is one. Every 256 values outside
    /// `wanted` may be left empty.
    #[inline(always)]
    unsafe fn bitmap<'b, K: Kernel>(
        &self,
        buf: &'b mut MaybeUninit<Bitmap>,
        wanted: [u64; 4],
    ) -> &'b Bitmap
    where
        'a: 'b,
    {
        if let Container::Raw(r) = self {
            return r;
        }
        // SAFETY: zeroed `u64`s are initialized; the caller runs with `K`'s features.
        unsafe {
            buf.as_mut_ptr().write_bytes(0, 1);
            let bits = buf.assume_init_mut();
            match self {
                Container::Raw(_) => {}
                Container::Runs(words, n) => {
                    for i in 0..*n {
                        let (s, e) = run(words, i);
                        fill(bits, s, e);
                    }
                }
                Container::Slices(slices) => slices.write(&wanted, bits),
                Container::Blocks(blocks) => {
                    let [a, b, c, d] = wanted.map(pair_mask);
                    blocks.write::<K>([a | b << 32, c | d << 32], bits);
                }
                Container::Narrow(node) => {
                    let mut vals = [0; 256];
                    let n = node.values::<K>(&mut vals);
                    for &v in &vals[..n] {
                        bits[(v >> 6) as usize] |= 1 << (v & 63);
                    }
                }
                Container::Lanes(ctx, l) => {
                    if let Some(g) = l.open::<K>(*ctx) {
                        for w in 0..4 {
                            g.for_group8(*ctx, w, |lane, x| {
                                bits[w << 8 | lane << 2 | (x >> 6) as usize] |= 1 << (x & 63);
                            });
                        }
                    }
                }
            }
            bits
        }
    }
}

// ============================================================================
// Point probes
// ============================================================================

/// Membership tester that keeps the last container decoded.
struct Probe<'a, K: Kernel> {
    set: &'a StrataBitmap,
    span: Option<(Span<'a>, Option<Groups<K>>)>,
    /// Key of the chunk in `chunk`; out of range when nothing is loaded.
    key: u32,
    chunk: ChunkProbe<'a, K>,
}

enum ChunkProbe<'a, K: Kernel> {
    /// Chunk without a container: look in the span's 16-bit strata.
    Light,
    Lanes(Ctx<'a>, Groups<K>),
    Narrow(Narrow<'a>),
    Blocks(Blocks<'a>),
    Slices(Slices<'a>),
    Raw(&'a Bitmap),
    Runs(&'a [u64], usize),
    Empty,
}

impl<'a, K: Kernel> ChunkProbe<'a, K> {
    #[inline(always)]
    unsafe fn new(c: Option<Container<'a>>) -> Self {
        match c {
            // SAFETY: the caller runs with `K`'s features.
            Some(Container::Lanes(ctx, l)) => match unsafe { l.open::<K>(ctx) } {
                Some(g) => Self::Lanes(ctx, g),
                None => Self::Empty,
            },
            Some(Container::Narrow(n)) => Self::Narrow(n),
            Some(Container::Blocks(b)) => Self::Blocks(b),
            Some(Container::Slices(s)) => Self::Slices(s),
            Some(Container::Raw(r)) => Self::Raw(r),
            Some(Container::Runs(w, n)) => Self::Runs(w, n),
            None => Self::Empty,
        }
    }

    #[inline(always)]
    unsafe fn test(&self, x: u16) -> bool {
        match self {
            // SAFETY: the caller runs with `K`'s features.
            Self::Lanes(ctx, g) => unsafe { g.has::<1>(*ctx, (x >> 8) as usize, x & 0xFF) },
            // SAFETY: as above.
            Self::Narrow(n) => unsafe { n.has::<K>(x) },
            // SAFETY: as above.
            Self::Blocks(b) => unsafe { b.test::<K>(x) },
            // SAFETY: as above.
            Self::Slices(s) => unsafe { s.test::<K>(x) },
            Self::Raw(r) => r[(x >> 6) as usize] >> (x & 63) & 1 != 0,
            Self::Runs(words, n) => {
                let (mut lo, mut hi) = (0, *n);
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if run(words, mid).1 < x as usize {
                        lo = mid + 1
                    } else {
                        hi = mid
                    }
                }
                lo < *n && run(words, lo).0 <= x as usize
            }
            Self::Light | Self::Empty => false,
        }
    }
}

impl<'a, K: Kernel> Probe<'a, K> {
    #[inline(always)]
    fn new(set: &'a StrataBitmap) -> Self {
        Self {
            set,
            span: None,
            key: u32::MAX,
            chunk: ChunkProbe::Empty,
        }
    }

    /// Open the chunk of the values with this `value >> 16`.
    #[inline(always)]
    unsafe fn load(&mut self, key: u32) {
        if self.key == key {
            return;
        }
        if self.key >> 8 != key >> 8 {
            self.span = self.set.find_span((key >> 8) as u8).and_then(|i| {
                let s = self.set.span(i)?;
                Some((s, None))
            });
        }
        self.key = key;
        let lane = key as usize & 0xFF;
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            self.chunk = match &mut self.span {
                None => ChunkProbe::Empty,
                Some((s, _)) if has(&s.heavy, lane) => ChunkProbe::new(s.container(lane)),
                Some((s, light)) => {
                    if light.is_none() {
                        *light = s.light.open::<K>(s.ctx);
                    }
                    ChunkProbe::Light
                }
            };
        }
    }

    /// Fetch the start of the container of a chunk in the open span, which will be loaded next.
    #[inline(always)]
    unsafe fn prefetch(&self, key: u32) {
        let lane = key as usize & 0xFF;
        if let Some((s, _)) = &self.span
            && key >> 8 == s.key as u32
            && has(&s.heavy, lane)
            && let Some(d) = s.dir.get(rank(&s.heavy, lane))
        {
            let at = s.at + (d & 0xFFFF_FFFF) as usize;
            // SAFETY: a prefetch may take any address.
            unsafe {
                let p = s.ctx.ptr().wrapping_add(at * 8);
                K::prefetch(p);
                K::prefetch(p.wrapping_add(64));
            }
        }
    }

    /// Whether the open chunk has the value `x`.
    #[inline(always)]
    unsafe fn test(&self, x: u32) -> bool {
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            match (&self.chunk, &self.span) {
                (ChunkProbe::Light, Some((s, Some(g)))) => {
                    g.has::<2>(s.ctx, (x >> 16 & 0xFF) as usize, x as u16)
                }
                (c, _) => c.test(x as u16),
            }
        }
    }

    /// Move those of `v[range]` that are in the open chunk, where they all belong, to `v[kept..]`.
    /// Returns the new `kept`.
    #[inline(always)]
    unsafe fn retain(&self, v: &mut [u32], range: Range<usize>, mut kept: usize) -> usize {
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            if Sieve::fits(range.len(), &self.chunk) {
                let base = self.key << 16;
                let mut sieve = Sieve::new();
                // Entries sort by position, which restores the order of the input.
                for (i, &x) in v[range].iter().enumerate() {
                    sieve.push((i as u32) << 16 | x & 0xFFFF);
                }
                sieve.sift(&self.chunk);
                for &x in sieve.finish() {
                    v[kept] = base | x & 0xFFFF;
                    kept += 1;
                }
                return kept;
            }
            for i in range {
                let x = v[i];
                v[kept] = x;
                kept += self.test(x) as usize;
            }
            kept
        }
    }
}

// ============================================================================
// Sifting
// ============================================================================

/// Longest list that is sifted at once.
const SIFT_MAX: usize = 256;
/// Where whole strata are cheap to compare, a list is still better once this many pairs of strata
/// would have to be.
const SIFT_DEEP: usize = 240;
/// Shorter lists are tested value by value.
const SIFT_MIN: usize = 4;

/// Up to [`SIFT_MAX`] values of one chunk, to be looked up together.
///
/// An entry is a 16-bit value under 16 bits of the caller's choice. Looking the list up in a
/// strata node goes stratum by stratum: rank each value's bucket in the stratum's bucket mask,
/// compare the suffix there, and keep only the values that are smaller than what they are looking
/// for *and* whose bucket goes on. Buckets are short and most of a node's strata serve a few long
/// ones, so the list empties long before the strata run out. That makes the cost follow the list,
/// where expanding the node makes it follow the node's depth.
struct Sieve {
    list: [MaybeUninit<u32>; SIFT_MAX],
    len: usize,
    found: [MaybeUninit<u32>; SIFT_MAX],
    hits: usize,
}

impl Sieve {
    #[inline(always)]
    fn new() -> Self {
        Self {
            list: [const { MaybeUninit::uninit() }; SIFT_MAX],
            len: 0,
            found: [const { MaybeUninit::uninit() }; SIFT_MAX],
            hits: 0,
        }
    }

    #[inline(always)]
    fn push(&mut self, entry: u32) {
        self.list[self.len].write(entry);
        self.len += 1;
    }

    /// Move the values that are in `chunk`, one of the forms that [`fits`](Self::fits), to `found`.
    #[inline(always)]
    unsafe fn sift<K: Kernel>(&mut self, chunk: &ChunkProbe<'_, K>) {
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            match chunk {
                ChunkProbe::Lanes(ctx, g) => self.lanes(*ctx, g),
                ChunkProbe::Narrow(node) => node.sift::<K>(self),
                ChunkProbe::Blocks(blocks) => self.blocks::<K>(blocks),
                ChunkProbe::Slices(slices) => slices.sift::<K>(self),
                _ => {}
            }
        }
    }

    /// Whether looking `n` values up together beats testing them one by one.
    #[inline(always)]
    fn fits<K: Kernel>(n: usize, chunk: &ChunkProbe<'_, K>) -> bool {
        n >= SIFT_MIN
            && matches!(
                chunk,
                ChunkProbe::Lanes(..)
                    | ChunkProbe::Narrow(_)
                    | ChunkProbe::Blocks(_)
                    | ChunkProbe::Slices(_)
            )
    }

    /// Look the whole list up in one stratum. `find` maps a value to the suffix it is after,
    /// the suffix stored where that one would be, and whether its bucket has one at all.
    #[inline(always)]
    fn pass(&mut self, find: impl Fn(u16) -> (u16, u16, bool)) {
        let mut kept = 0;
        for i in 0..self.len {
            // SAFETY: the first `len <= SIFT_MAX` entries were written, `kept <= i`, and every
            // entry is found at most once.
            unsafe {
                let entry = self.list.get_unchecked(i).assume_init();
                let (want, have, there) = find(entry as u16);
                self.found.get_unchecked_mut(self.hits).write(entry);
                self.hits += (there & (have == want)) as usize;
                self.list.get_unchecked_mut(kept).write(entry);
                kept += (there & (have < want)) as usize;
            }
        }
        self.len = kept;
    }

    /// Move the values that are in a 256-lane node to `found`.
    #[inline(always)]
    unsafe fn lanes<K: Kernel>(&mut self, ctx: Ctx<'_>, g: &Groups<K>) {
        let mut at = g.payload;
        for j in 0..g.depth {
            if self.len == 0 {
                return;
            }
            let mut masks = [0; 4];
            for (m, c) in masks.iter_mut().zip(g.counts) {
                // SAFETY: the caller runs with `K`'s features.
                *m = unsafe { K::gt8(c, j as u8) };
            }
            self.pass(|x| {
                let (w, lane) = ((x >> 14) as usize, x >> 8 & 63);
                let r = (masks[w] & ((1 << lane) - 1)).count_ones() as usize;
                // SAFETY: `open` checked that every counted suffix lies at least 64 bytes before
                // the end of the image, and `r < 64`.
                let have = unsafe { *ctx.ptr().add(at[w] + r) };
                (x & 0xFF, have as u16, masks[w] >> lane & 1 != 0)
            });
            for (p, m) in at.iter_mut().zip(masks) {
                *p += m.count_ones() as usize;
            }
        }
    }

    /// Move the values that are in a block container to `found`: first keep those whose byte is
    /// occupied, which reads no payload, then test the rest.
    #[inline(always)]
    unsafe fn blocks<K: Kernel>(&mut self, blocks: &Blocks<'_>) {
        if blocks.masks.is_empty() {
            return;
        }
        let mut before = [0; 2];
        before[1] = blocks.present[0].count_ones() as usize;
        let mut kept = 0;
        for i in 0..self.len {
            // SAFETY: the first `len` entries were written and `kept <= i`. Stored blocks are
            // never more than the bits in `present`, so `r <= masks.len()`, which `min` guards.
            unsafe {
                let entry = self.list.get_unchecked(i).assume_init();
                let x = entry as u16;
                let (h, b, byte) = ((x >> 15) as usize, x >> 9 & 63, x >> 3 & 63);
                let r = before[h] + (blocks.present[h] & ((1 << b) - 1)).count_ones() as usize;
                let stored = blocks.present[h] >> b & 1;
                let mask = *blocks.masks.get_unchecked(r.min(blocks.masks.len() - 1));
                self.list.get_unchecked_mut(kept).write(entry);
                kept += (stored & mask >> byte) as usize;
            }
        }
        for i in 0..kept {
            // SAFETY: as above; the caller runs with `K`'s features.
            unsafe {
                let entry = self.list.get_unchecked(i).assume_init();
                self.found.get_unchecked_mut(self.hits).write(entry);
                self.hits += blocks.test::<K>(entry as u16) as usize;
            }
        }
        self.len = 0;
    }

    /// The matches in ascending order of their entries. The list is empty afterwards.
    #[inline(always)]
    fn finish(&mut self) -> &[u32] {
        let found = &mut self.found[..self.hits];
        // SAFETY: `pass` and `blocks` wrote the first `hits` entries, and `MaybeUninit<u32>` has
        // the layout of `u32`.
        let found = unsafe {
            core::slice::from_raw_parts_mut(found.as_mut_ptr().cast::<u32>(), found.len())
        };
        self.hits = 0;
        self.len = 0;
        if found.len() > 1 {
            found.sort_unstable();
        }
        found
    }

    /// Report the matches of entries that are plain values.
    #[inline(always)]
    fn report<S: Sink>(&mut self, base: u32, sink: &mut S) {
        if S::COUNTS {
            sink.add(self.hits);
        } else if self.hits > 0
            && let Some(out) = sink.out()
        {
            out.extend(self.finish().iter().map(|&x| base | x & 0xFFFF));
        }
    }
}

// ============================================================================
// Intersection
// ============================================================================

/// Where matches go. Kernels ask for `out()` and fall back to counting, so counting compiles
/// without any of the materialization code.
trait Sink {
    /// Only the number of matches is wanted.
    const COUNTS: bool;
    fn add(&mut self, n: usize);
    fn out(&mut self) -> Option<&mut Vec<u32>>;
}

struct Count(usize);
impl Sink for Count {
    const COUNTS: bool = true;
    #[inline(always)]
    fn add(&mut self, n: usize) {
        self.0 += n;
    }
    #[inline(always)]
    fn out(&mut self) -> Option<&mut Vec<u32>> {
        None
    }
}

struct Collect<'a> {
    out: &'a mut Vec<u32>,
}
impl Sink for Collect<'_> {
    const COUNTS: bool = false;
    #[inline(always)]
    fn add(&mut self, _: usize) {}
    #[inline(always)]
    fn out(&mut self) -> Option<&mut Vec<u32>> {
        Some(self.out)
    }
}

#[inline(always)]
unsafe fn intersect<K: Kernel, S: Sink>(a: &StrataBitmap, b: &StrataBitmap, sink: &mut S) {
    let (mut i, mut j) = (0, 0);
    while i < a.spans && j < b.spans {
        let (ka, kb) = (a.words[2 * i] as u8, b.words[2 * j] as u8);
        if ka == kb
            && let (Some(x), Some(y)) = (a.span(i), b.span(j))
        {
            // SAFETY: the caller runs with `K`'s features.
            unsafe { intersect_spans::<K, S>(&x, &y, sink) };
        }
        i += (ka <= kb) as usize;
        j += (kb <= ka) as usize;
    }
}

#[inline(always)]
unsafe fn intersect_spans<K: Kernel, S: Sink>(a: &Span<'_>, b: &Span<'_>, sink: &mut S) {
    // SAFETY: the caller runs with `K`'s features.
    unsafe {
        let base = (a.key as u32) << 24;
        let (la, lb) = (a.light.open::<K>(a.ctx), b.light.open::<K>(b.ctx));
        let start = sink.out().map_or(0, |v| v.len());
        if let (Some(x), Some(y)) = (&la, &lb) {
            lanes16::<K, S>(a.ctx, x, b.ctx, y, base, sink);
        }
        let mid = sink.out().map_or(0, |v| v.len());
        for w in 0..4 {
            // Chunks that are light on one side and heavy on the other.
            let (mut oa, mut ob) = (0, 0);
            let (mut index_a, mut index_b) = (None, None);
            if let Some(g) = &la {
                oa = K::gt8(g.counts[w], 0) & b.heavy[w];
                if oa != 0 {
                    index_a = Some(g.index16(w));
                }
            }
            if let Some(g) = &lb {
                ob = K::gt8(g.counts[w], 0) & a.heavy[w];
                if ob != 0 {
                    index_b = Some(g.index16(w));
                }
            }
            let mut m = a.heavy[w] & b.heavy[w] | oa | ob;
            while m != 0 {
                let bit = m.trailing_zeros() as usize;
                m &= m - 1;
                let c = w << 6 | bit;
                let base = base | (c as u32) << 16;
                let (ctx, index, other) = if oa >> bit & 1 != 0 {
                    (a.ctx, &index_a, b)
                } else if ob >> bit & 1 != 0 {
                    (b.ctx, &index_b, a)
                } else {
                    if let (Some(x), Some(y)) = (a.container(c), b.container(c)) {
                        intersect_chunks::<K, S>(&x, &y, base, sink);
                    }
                    continue;
                };
                if let (Some(index), Some(other)) = (index, other.container(c)) {
                    let mut vals = [0u16; MAX_DEPTH];
                    let n = index.lane(ctx, bit, &mut vals);
                    probe_few::<K, S>(&vals, n, other, base, sink);
                }
            }
        }
        // Light and heavy matches are each ascending; interleave them.
        if let Some(out) = sink.out()
            && start < mid
            && mid < out.len()
        {
            let light = out[start..mid].to_vec();
            let (mut l, mut h, mut o) = (0, mid, start);
            while l < light.len() {
                if h < out.len() && out[h] < light[l] {
                    out[o] = out[h];
                    h += 1;
                } else {
                    out[o] = light[l];
                    l += 1;
                }
                o += 1;
            }
        }
    }
}

/// The first `n < 64` of these ascending values against one container.
#[inline(always)]
unsafe fn probe_few<K: Kernel, S: Sink>(
    vals: &[u16; MAX_DEPTH],
    n: usize,
    other: Container<'_>,
    base: u32,
    sink: &mut S,
) {
    let all = (1u64 << n) - 1;
    // SAFETY: the caller runs with `K`'s features.
    unsafe {
        let mut hits = match other {
            Container::Lanes(ctx, l) if K::PERMUTES => {
                // Read one stratum for every value at once. Reading them all is cheaper than
                // mispredicting where to stop.
                let Some(g) = l.open::<K>(ctx) else { return };
                let group = K::field::<14>(vals.as_ptr(), 3);
                let lane = K::field::<8>(vals.as_ptr(), 63);
                let low = K::field::<0>(vals.as_ptr(), 0xFF);
                let mut strata = MaybeUninit::<[K::V; MAX_DEPTH]>::uninit();
                let strata = strata.as_mut_ptr().cast::<K::V>();
                let mut hits = 0;
                for w in 0..4 {
                    let here = K::eq8(group, K::splat(w as u8)) & all;
                    if here == 0 {
                        continue;
                    }
                    g.expand8(ctx, w, strata);
                    let counts = K::pick(g.counts[w], lane);
                    let depth = g.depth.next_multiple_of(2);
                    for j in 0..depth {
                        strata.add(j).write(K::pick(*strata.add(j), lane));
                    }
                    hits |= K::hits8(low, strata, depth) & here & K::gt8(counts, 0);
                }
                hits
            }
            Container::Narrow(node) if K::PERMUTES => narrow::few_narrow::<K>(vals, &node) & all,
            other => {
                let probe = ChunkProbe::<K>::new(Some(other));
                if Sieve::fits(n, &probe) {
                    let mut sieve = Sieve::new();
                    for &x in &vals[..n] {
                        sieve.push(x as u32);
                    }
                    sieve.sift(&probe);
                    return sieve.report(base, sink);
                }
                let mut hits = 0;
                for (i, &v) in vals[..n].iter().enumerate() {
                    hits |= (probe.test(v) as u64) << i;
                }
                hits
            }
        };
        match sink.out() {
            None => sink.add(hits.count_ones() as usize),
            Some(out) => {
                while hits != 0 {
                    out.push(base | vals[hits.trailing_zeros() as usize & 63] as u32);
                    hits &= hits - 1;
                }
            }
        }
    }
}

#[inline(always)]
unsafe fn intersect_chunks<K: Kernel, S: Sink>(
    a: &Container<'_>,
    b: &Container<'_>,
    base: u32,
    sink: &mut S,
) {
    // SAFETY: the caller runs with `K`'s features.
    unsafe {
        match (a, b) {
            (Container::Narrow(x), Container::Lanes(c, y))
            | (Container::Lanes(c, y), Container::Narrow(x))
                if !K::PERMUTES || x.node.depth * y.depth >= SIFT_DEEP =>
            {
                let Some(g) = y.open::<K>(*c) else { return };
                let mut sieve = Sieve::new();
                x.list::<K>(&mut sieve);
                sieve.lanes(*c, &g);
                sieve.report(base, sink);
            }
            (Container::Narrow(x), Container::Blocks(y))
            | (Container::Blocks(y), Container::Narrow(x)) => {
                let mut sieve = Sieve::new();
                x.list::<K>(&mut sieve);
                sieve.blocks::<K>(y);
                sieve.report(base, sink);
            }
            (Container::Narrow(x), Container::Slices(y))
            | (Container::Slices(y), Container::Narrow(x)) => {
                let mut sieve = Sieve::new();
                x.list::<K>(&mut sieve);
                y.sift::<K>(&mut sieve);
                sieve.report(base, sink);
            }
            (Container::Lanes(ca, x), Container::Lanes(cb, y)) => {
                lanes8::<K, S>(*ca, x, *cb, y, base, sink);
            }
            (Container::Narrow(x), Container::Narrow(y)) => {
                narrow::narrow_narrow::<K, S>(x, y, base, sink);
            }
            (Container::Narrow(x), Container::Lanes(c, y))
            | (Container::Lanes(c, y), Container::Narrow(x)) => {
                narrow::narrow_lanes::<K, S>(x, *c, y, base, sink);
            }
            (Container::Narrow(x), y) | (y, Container::Narrow(x)) => {
                narrow::narrow_bits::<K, S>(x, y, base, sink);
            }
            (Container::Blocks(x), Container::Blocks(y)) => blocks::<K, S>(x, y, base, sink),
            (Container::Runs(x, n), Container::Runs(y, m)) => {
                runs::<S>((x, *n), (y, *m), base, sink)
            }
            (Container::Lanes(ctx, l), other) | (other, Container::Lanes(ctx, l)) => {
                let Some(g) = l.open::<K>(*ctx) else { return };
                let mut lanes = [0; 4];
                for (l, c) in lanes.iter_mut().zip(g.counts) {
                    *l = K::gt8(c, 0);
                }
                // Decode only what these lanes can hit.
                let mut buf = MaybeUninit::uninit();
                let bits = other.bitmap::<K>(&mut buf, lanes);
                let mut found = Found::<K>::new();
                for w in 0..4 {
                    let bits = bits[256 * w..][..256].as_ptr();
                    let mut p = ctx.ptr().add(g.payload[w]);
                    for j in 0..g.depth {
                        let m = K::gt8(g.counts[w], j as u8);
                        let hits = K::probe(bits, m, p);
                        if S::COUNTS {
                            sink.add(hits.count_ones() as usize);
                        } else {
                            found.extend(K::pdep(hits, m), K::expand8(K::zero(), m, p));
                        }
                        p = p.add(m.count_ones() as usize);
                    }
                    if let Some(out) = sink.out() {
                        found.flush(w, base, out);
                    }
                }
            }
            (Container::Slices(x), Container::Slices(y)) => {
                slices::slices_slices::<K, S>(x, y, base, sink);
            }
            (Container::Slices(x), y) | (y, Container::Slices(x)) => {
                slices::slices_bits::<K, S>(x, y, base, sink);
            }
            _ => {
                let (mut x, mut y) = (MaybeUninit::uninit(), MaybeUninit::uninit());
                let x = a.bitmap::<K>(&mut x, [!0; 4]);
                bitmaps::<K, S>(x, b.bitmap::<K>(&mut y, [!0; 4]), base, sink);
            }
        }
    }
}

/// Bit `i` of the result is set if bit `2i` or `2i + 1` is.
#[inline(always)]
fn pair_mask(m: u64) -> u64 {
    let mut x = (m | m >> 1) & 0x5555_5555_5555_5555;
    x = (x | x >> 1) & 0x3333_3333_3333_3333;
    x = (x | x >> 2) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | x >> 4) & 0x00FF_00FF_00FF_00FF;
    x = (x | x >> 8) & 0x0000_FFFF_0000_FFFF;
    (x | x >> 16) & 0xFFFF_FFFF
}

#[inline(always)]
unsafe fn emit_and<K: Kernel, S: Sink>(a: K::V, b: K::V, base: u32, sink: &mut S) {
    // SAFETY: the caller runs with `K`'s features.
    unsafe {
        let v = K::and(a, b);
        match sink.out() {
            Some(out) => emit_block::<K>(out, base, v),
            None => sink.add(K::popcount(v) as usize),
        }
    }
}

#[inline(always)]
unsafe fn bitmaps<K: Kernel, S: Sink>(a: &Bitmap, b: &Bitmap, base: u32, sink: &mut S) {
    for (i, (x, y)) in a
        .as_chunks::<8>()
        .0
        .iter()
        .zip(b.as_chunks::<8>().0)
        .enumerate()
    {
        // SAFETY: each chunk is 64 bytes; the caller runs with `K`'s features.
        unsafe {
            let (x, y) = (K::load(x.as_ptr().cast()), K::load(y.as_ptr().cast()));
            emit_and::<K, S>(x, y, base + i as u32 * 512, sink);
        }
    }
}

fn runs<S: Sink>(a: (&[u64], usize), b: (&[u64], usize), base: u32, sink: &mut S) {
    let (mut i, mut j) = (0, 0);
    while i < a.1 && j < b.1 {
        let ((s0, e0), (s1, e1)) = (run(a.0, i), run(b.0, j));
        let (s, e) = (s0.max(s1), e0.min(e1));
        if s <= e {
            match sink.out() {
                Some(out) => out.extend(base + s as u32..=base + e as u32),
                None => sink.add(e - s + 1),
            }
        }
        i += (e0 <= e1) as usize;
        j += (e1 <= e0) as usize;
    }
}

#[inline(always)]
unsafe fn blocks<K: Kernel, S: Sink>(a: &Blocks<'_>, b: &Blocks<'_>, base: u32, sink: &mut S) {
    let (mut ra, mut rb, mut pa, mut pb) = (0, 0, a.payload, b.payload);
    for h in 0..2 {
        let mut m = a.present[h] | b.present[h];
        while m != 0 {
            let i = m.trailing_zeros();
            m &= m - 1;
            let (ina, inb) = (a.present[h] >> i & 1 != 0, b.present[h] >> i & 1 != 0);
            // SAFETY: the caller runs with `K`'s features.
            unsafe {
                let (mut x, mut y) = (None, None);
                if ina {
                    let Some(p) = a.parts::<K>(ra, pa) else {
                        return;
                    };
                    (ra, pa, x) = (ra + 1, p.end, Some(p));
                }
                if inb {
                    let Some(p) = b.parts::<K>(rb, pb) else {
                        return;
                    };
                    (rb, pb, y) = (rb + 1, p.end, Some(p));
                }
                if let (Some(x), Some(y)) = (x, y) {
                    let base = base + ((h as u32) << 6 | i) * 512;
                    let mut common = x.mask & y.mask;
                    if common.count_ones() > if K::PERMUTES { 0 } else { FEW_BYTES } {
                        emit_and::<K, S>(a.decode::<K>(x), b.decode::<K>(y), base, sink);
                        continue;
                    }
                    while common != 0 {
                        let i = common.trailing_zeros();
                        common &= common - 1;
                        let mut both = a.byte(&x, i) & b.byte(&y, i);
                        let Some(out) = sink.out() else {
                            sink.add(both.count_ones() as usize);
                            continue;
                        };
                        while both != 0 {
                            out.push(base + 8 * i + both.trailing_zeros());
                            both &= both - 1;
                        }
                    }
                }
            }
        }
    }
}

/// Up to this many bytes that two blocks both occupy are compared one by one, where decoding a
/// block takes many instructions.
const FEW_BYTES: u32 = 8;

/// Matches of one 64-lane group, stratum by stratum.
///
/// Within a lane that is ascending order, across lanes it is not. A prefix sum over the lanes'
/// match counts gives every match its final position, so nothing needs sorting.
struct Found<K: Kernel> {
    strata: MaybeUninit<[(u64, K::V); MAX_DEPTH]>,
    used: usize,
    per_lane: K::V,
    total: usize,
}

impl<K: Kernel> Found<K> {
    #[inline(always)]
    unsafe fn new() -> Self {
        // SAFETY: the caller runs with `K`'s features.
        let per_lane = unsafe { K::zero() };
        Self {
            strata: MaybeUninit::uninit(),
            used: 0,
            per_lane,
            total: 0,
        }
    }

    /// Add byte `l` of `v` for every lane `l` in `hits`. At most `MAX_DEPTH` calls per group.
    #[inline(always)]
    unsafe fn extend(&mut self, hits: u64, v: K::V) {
        debug_assert!(self.used < MAX_DEPTH);
        // SAFETY: the callers make one call per stratum, and nodes have at most 63.
        unsafe {
            self.strata
                .as_mut_ptr()
                .cast::<(u64, K::V)>()
                .add(self.used)
                .write((hits, v));
            self.per_lane = K::increment(self.per_lane, hits);
        }
        self.used += (hits != 0) as usize;
        self.total += hits.count_ones() as usize;
    }

    /// Append the matches of group `w` in ascending order.
    #[inline(always)]
    unsafe fn flush(&mut self, w: usize, base: u32, out: &mut Vec<u32>) {
        if self.total == 0 {
            return;
        }
        // SAFETY: `strata[..used]` was written by `extend`, and exactly `total` distinct slots
        // of the reserved space are filled before `set_len`.
        unsafe {
            let base = base | (w as u32) << 14;
            out.reserve(self.total);
            let dst = out.as_mut_ptr().add(out.len());
            let strata = self.strata.as_ptr().cast::<(u64, K::V)>();
            let mut slot = [0u16; 64];
            // For a handful of matches sorting is cheaper than the prefix sum.
            let few = self.total <= 8;
            if !few {
                let per_lane = K::store(self.per_lane).0;
                let mut sum = 0;
                for (s, c) in slot.iter_mut().zip(per_lane) {
                    *s = sum;
                    sum += c as u16;
                }
            }
            let mut k = 0;
            for i in 0..self.used {
                let (mut hits, v) = *strata.add(i);
                let v = K::store(v).0;
                while hits != 0 {
                    let l = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    let at = if few { k } else { slot[l] as usize };
                    slot[l] += 1;
                    k += 1;
                    dst.add(at).write(base | (l as u32) << 8 | v[l] as u32);
                }
            }
            out.set_len(out.len() + self.total);
            if few && self.total > 1 {
                let start = out.len() - self.total;
                out[start..].sort_unstable();
            }
            self.used = 0;
            self.total = 0;
            self.per_lane = K::zero();
        }
    }
}

/// From this depth on it pays to track how many right-hand strata are still worth comparing.
/// Below it, a fixed amount of work with no unpredictable branch is faster.
const DEEP: usize = 12;
/// Two chunks of 8-bit strata: 64 buckets per comparison.
#[inline(always)]
unsafe fn lanes8<K: Kernel, S: Sink>(
    ca: Ctx<'_>,
    a: &Lanes,
    cb: Ctx<'_>,
    b: &Lanes,
    base: u32,
    sink: &mut S,
) {
    // SAFETY: every 64-byte load from a payload is preceded by a check of its offset; the caller
    // runs with `K`'s features.
    unsafe {
        let (Some((na, mut qa)), Some((nb, mut qb))) = (a.counts::<K>(ca), b.counts::<K>(cb))
        else {
            return;
        };
        let (limit_a, limit_b) = (ca.limit(), cb.limit());
        let mut strata = MaybeUninit::<[K::V; MAX_DEPTH]>::uninit();
        let strata = strata.as_mut_ptr().cast::<K::V>();
        let mut found = Found::<K>::new();
        // Groups are contiguous, so each one starts where the last ended.
        for w in 0..4 {
            let mut v = K::zero();
            for j in 0..b.depth {
                let m = K::gt8(nb[w], j as u8);
                if qb > limit_b {
                    return;
                }
                // As in `Groups::expand8`: fill gaps with the stratum above.
                v = K::expand8(v, m, cb.ptr().add(qb));
                strata.add(j).write(v);
                qb += m.count_ones() as usize;
            }
            strata.add(b.depth).write(v);
            let occupied = K::gt8(nb[w], 0);
            let mut depth = b.depth;
            for i in 0..a.depth {
                let m = K::gt8(na[w], i as u8);
                let active = m & occupied;
                // Lane sets are nested on both sides, so `depth` only ever shrinks. Tracking it
                // costs branches, so only do so when there is enough work to save.
                if a.depth.min(b.depth) >= DEEP {
                    while depth > 1 && K::gt8(nb[w], depth as u8 - 1) & active == 0 {
                        depth -= 1;
                    }
                }
                if qa > limit_a {
                    return;
                }
                let v = K::expand8(K::zero(), m, ca.ptr().add(qa));
                qa += m.count_ones() as usize;
                let hits = K::hits8(v, strata, depth.next_multiple_of(2)) & active;
                if S::COUNTS {
                    sink.add(hits.count_ones() as usize);
                } else {
                    found.extend(hits, v);
                }
            }
            if let Some(out) = sink.out() {
                found.flush(w, base, out);
            }
        }
    }
}

/// Expand 16-bit suffixes to 64 lanes. Those of the low 32 lanes precede those of the high 32.
#[inline(always)]
unsafe fn expand16x64<K: Kernel>(keep: [K::V; 2], m: u64, p: *const u8) -> [K::V; 2] {
    let low = m as u32;
    // SAFETY: the caller runs with `K`'s features, and `p` starts a validated stratum.
    unsafe {
        let high = p.add(2 * low.count_ones() as usize);
        [
            K::expand16(keep[0], low, p),
            K::expand16(keep[1], (m >> 32) as u32, high),
        ]
    }
}

/// Two spans' 16-bit strata: 32 chunks per comparison.
#[inline(always)]
unsafe fn lanes16<K: Kernel, S: Sink>(
    ca: Ctx<'_>,
    a: &Groups<K>,
    cb: Ctx<'_>,
    b: &Groups<K>,
    base: u32,
    sink: &mut S,
) {
    // SAFETY: `open` validated both payloads; the caller runs with `K`'s features.
    unsafe {
        let mut strata = MaybeUninit::<[[K::V; MAX_DEPTH]; 2]>::uninit();
        let strata = strata.as_mut_ptr().cast::<K::V>();
        for w in 0..4 {
            let occupied = K::gt8(b.counts[w], 0);
            if K::gt8(a.counts[w], 0) & occupied == 0 {
                continue;
            }
            let mut p = cb.ptr().add(b.payload[w]);
            let mut v = [K::zero(); 2];
            for j in 0..b.depth {
                let m = K::gt8(b.counts[w], j as u8);
                v = expand16x64::<K>(v, m, p);
                strata.add(j).write(v[0]);
                strata.add(MAX_DEPTH + j).write(v[1]);
                p = p.add(2 * m.count_ones() as usize);
            }
            strata.add(b.depth).write(v[0]);
            strata.add(MAX_DEPTH + b.depth).write(v[1]);
            let start = sink.out().map_or(0, |v| v.len());
            let mut depth = b.depth;
            let mut p = ca.ptr().add(a.payload[w]);
            for i in 0..a.depth {
                let m = K::gt8(a.counts[w], i as u8);
                let active = m & occupied;
                if active == 0 {
                    break;
                }
                if b.depth >= DEEP {
                    while K::gt8(b.counts[w], depth as u8 - 1) & active == 0 {
                        depth -= 1;
                    }
                }
                let v = expand16x64::<K>([K::zero(); 2], m, p);
                p = p.add(2 * m.count_ones() as usize);
                let n = depth.next_multiple_of(2);
                let low = K::hits16(v[0], strata, n) as u64;
                let high = K::hits16(v[1], strata.add(MAX_DEPTH), n) as u64;
                let mut hits = (high << 32 | low) & active;
                match sink.out() {
                    None => sink.add(hits.count_ones() as usize),
                    Some(_) if hits == 0 => {}
                    Some(out) => {
                        let v = [K::store(v[0]), K::store(v[1])];
                        while hits != 0 {
                            let l = hits.trailing_zeros() as usize;
                            hits &= hits - 1;
                            let (v, q) = (&v[l >> 5].0, 2 * (l & 31));
                            let x = u16::from_ne_bytes([v[q], v[q + 1]]) as u32;
                            out.push(base | ((w << 6 | l) as u32) << 16 | x);
                        }
                    }
                }
            }
            if let Some(out) = sink.out() {
                out[start..].sort_unstable();
            }
        }
    }
}
