//! Exact range counts and order statistics over an immutable integer column.
//!
//! # Where It Shines
//! [`WaveletMatrixU32`] stacks [`HybridBitVec`]s to search values in any
//! contiguous range of rows. [`TimeSeriesU32`] adds compressed timestamps to
//! answer the same questions in time windows. Both implement [`Mappable`].
//!
//! # Where to Use What
//! Use these indexes for repeated queries on snapshots. A plain slice
//! usually wins for short scans and random access. For approximate
//! quantiles of a stream, see [`crate::kll::KllSketch`].
//!
//! The design follows the [wavelet matrix of Claude, Navarro and Ordóñez](https://www.sciencedirect.com/science/article/pii/S0306437914000945).

mod series;

pub use series::TimeSeriesU32;

use crate::hybrid::HybridBitVec;
use crate::image::{ImageError, Load, Mappable, Store};
use core::ops::{Bound, Range, RangeBounds};

// Both axes use lower bounds. The successor of the largest integer is
// beyond the last row, even for an inclusive range ending at the maximum.
fn interval<T: Copy>(
    bounds: impl RangeBounds<T>,
    len: usize,
    lower: impl Fn(T) -> usize,
    successor: impl Fn(T) -> Option<T>,
) -> Range<usize> {
    let through = |x| successor(x).map_or(len, &lower);
    let start = match bounds.start_bound() {
        Bound::Unbounded => 0,
        Bound::Included(&x) => lower(x),
        Bound::Excluded(&x) => through(x),
    };
    let end = match bounds.end_bound() {
        Bound::Unbounded => len,
        Bound::Excluded(&x) => lower(x),
        Bound::Included(&x) => through(x),
    };
    start.min(end)..end
}

/// A compressed sequence of `u32` values in their original order.
///
/// Rows and occurrence numbers start at zero. Row ranges are half-open and
/// clipped to the column. Reversed ranges are empty. A value range may have
/// inclusive, exclusive or open ends.
///
/// With `d` bits in the difference between the largest and smallest values,
/// building takes O(n × (1 + d)) time and O(n) scratch space. Access, rank,
/// range counts and order statistics take at most 32 levels per descent.
/// Range counts can require two descents. Select also
/// performs one bit selection per level on the way back up.
///
/// ```
/// use mouklib::wavelet::WaveletMatrixU32;
///
/// let w = WaveletMatrixU32::new(&[7, 2, 9, 2, 5]);
/// assert_eq!(w.get(3), Some(2));
/// assert_eq!(w.rank(2, 4), 2);                // two 2s in the first four rows
/// assert_eq!(w.select(2, 1), Some(3));       // row of the second 2
/// assert_eq!(w.count(1..5, 2..=5), 3);
/// assert_eq!(w.kth_smallest(0..5, 2), Some(5)); // median
/// ```
#[derive(Clone, Debug, Default)]
pub struct WaveletMatrixU32 {
    len: usize,
    min: u32,
    max: u32,
    levels: Box<[HybridBitVec]>,
}

fn depth(min: u32, max: u32) -> usize {
    (u32::BITS - (max - min).leading_zeros()) as usize
}

impl WaveletMatrixU32 {
    /// Index a column without changing the input. Empty and constant columns
    /// are represented by the header alone.
    pub fn new(values: &[u32]) -> Self {
        let len = values.len();
        let Some(&min) = values.iter().min() else {
            return Self::default();
        };
        let max = *values.iter().max().unwrap();
        let bits = depth(min, max);
        if bits == 0 {
            return Self {
                len,
                min,
                max,
                levels: Box::default(),
            };
        }

        // Subtract the minimum so a narrow band near u32::MAX is cheap too.
        let mut codes: Vec<_> = values.iter().map(|&x| x - min).collect();
        let mut next = vec![0; len];
        let mut words = vec![0; len.div_ceil(64)];
        let mut levels = Vec::with_capacity(bits);
        for bit in (0..bits).rev() {
            for (word, chunk) in words.iter_mut().zip(codes.chunks(64)) {
                *word = chunk
                    .iter()
                    .enumerate()
                    .fold(0, |w, (i, &x)| w | (u64::from((x >> bit) & 1) << i));
            }
            let level = HybridBitVec::from_words(&words, len);
            if bit != 0 {
                // A stable partition of the entire level makes each child of
                // every contiguous interval contiguous at the next level.
                let mut cursor = [0, level.count_zeros()];
                for &code in &codes {
                    let dest = &mut cursor[((code >> bit) & 1) as usize];
                    next[*dest] = code;
                    *dest += 1;
                }
                core::mem::swap(&mut codes, &mut next);
            }
            levels.push(level);
        }
        Self {
            len,
            min,
            max,
            levels: levels.into_boxed_slice(),
        }
    }

    /// Number of rows, including duplicates.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the column contains no rows.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes in the level descriptors, bit streams and directories, excluding
    /// the top-level object, spare capacity and file padding.
    pub fn memory_bytes(&self) -> usize {
        size_of_val(&self.levels[..])
            + self
                .levels
                .iter()
                .map(HybridBitVec::memory_bytes)
                .sum::<usize>()
    }

    /// Value at the original row, or `None` if the row is out of bounds.
    pub fn get(&self, mut row: usize) -> Option<u32> {
        if row >= self.len {
            return None;
        }
        let mut code = 0;
        for level in &self.levels {
            let (one, rank) = level.bit_and_rank1(row);
            code = (code << 1) | u32::from(one);
            row = if one {
                level.count_zeros() + rank
            } else {
                row - rank
            };
        }
        Some(self.min + code)
    }

    fn clip(&self, rows: Range<usize>) -> Range<usize> {
        let end = rows.end.min(self.len);
        rows.start.min(end)..end
    }

    // Follow a code through the matrix. Return its final interval and the
    // number of strictly smaller values in the original interval. Final
    // positions alone do not give sorted ranks because each level partitions
    // globally, placing the leaves in bit-reversed code order.
    fn follow(&self, mut rows: Range<usize>, code: u32) -> (Range<usize>, usize) {
        let mut smaller = 0;
        for (level, bit) in self.levels.iter().zip((0..self.levels.len()).rev()) {
            if rows.is_empty() {
                break;
            }
            let (zeros, ones) = split(level, rows);
            if code >> bit & 1 == 0 {
                rows = zeros;
            } else {
                smaller += zeros.len();
                rows = ones;
            }
        }
        (rows, smaller)
    }

    /// Number of occurrences of `value` strictly before `end`. Clips at the length.
    pub fn rank(&self, value: u32, end: usize) -> usize {
        if value < self.min || value > self.max {
            return 0;
        }
        self.follow(0..end.min(self.len), value - self.min).0.len()
    }

    /// Original row of the zero-based `k`-th occurrence of `value`, if present.
    pub fn select(&self, value: u32, k: usize) -> Option<usize> {
        if k >= self.len || value < self.min || value > self.max {
            return None;
        }
        let code = value - self.min;
        let (matches, _) = self.follow(0..self.len, code);
        if k >= matches.len() {
            return None;
        }
        let mut row = matches.start + k;
        // Invert stable partitioning, starting with the least significant bit.
        for (bit, level) in self.levels.iter().rev().enumerate() {
            row = if code >> bit & 1 == 0 {
                level.select0(row)?
            } else {
                level.select1(row.checked_sub(level.count_zeros())?)?
            };
        }
        Some(row)
    }

    /// Count rows whose values fall within `values`. For example,
    /// `count(0..n, 500..)` counts values of at least 500 in the first n rows.
    pub fn count(&self, rows: Range<usize>, values: impl RangeBounds<u32>) -> usize {
        let rows = self.clip(rows);
        let lower = |x| {
            if x <= self.min {
                0
            } else if x > self.max {
                rows.len()
            } else {
                self.follow(rows.clone(), x - self.min).1
            }
        };
        interval(values, rows.len(), lower, |x| x.checked_add(1)).len()
    }

    /// Return the value at zero-based rank `k` in the sorted subrange,
    /// counting duplicates. Returns `None` if the range has at most `k` rows.
    pub fn kth_smallest(&self, rows: Range<usize>, mut k: usize) -> Option<u32> {
        let mut rows = self.clip(rows);
        if k >= rows.len() {
            return None;
        }
        let mut code = 0;
        for level in &self.levels {
            let (zeros, ones) = split(level, rows);
            code <<= 1;
            if k < zeros.len() {
                rows = zeros;
            } else {
                k -= zeros.len();
                code |= 1;
                rows = ones;
            }
        }
        Some(self.min + code)
    }
}

// Stable partition maps a prefix of length p to p - rank1(p) zeros and
// rank1(p) ones. All ones start after the global zero count at this level.
fn split(level: &HybridBitVec, rows: Range<usize>) -> (Range<usize>, Range<usize>) {
    let lo = level.rank1(rows.start);
    let hi = level.rank1(rows.end);
    let base = level.count_zeros();
    (rows.start - lo..rows.end - hi, base + lo..base + hi)
}

impl Mappable for WaveletMatrixU32 {
    const KIND: [u8; 4] = *b"WM32";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.len as u64);
        out.word(u64::from(self.min));
        out.word(u64::from(self.max));
        for level in &self.levels {
            out.nested(level);
        }
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = from.size()?;
        let min = u32::try_from(from.word()?).map_err(|_| ImageError::BadHeader)?;
        let max = u32::try_from(from.word()?).map_err(|_| ImageError::BadHeader)?;
        if min > max || (len == 0 && max != 0) || (len == 1 && min != max) {
            return Err(ImageError::BadHeader);
        }
        let bits = depth(min, max);
        let mut levels = Vec::with_capacity(bits);
        for _ in 0..bits {
            let level: HybridBitVec = from.nested()?;
            if level.len() != len {
                return Err(ImageError::BadHeader);
            }
            levels.push(level);
        }
        Ok(Self {
            len,
            min,
            max,
            levels: levels.into_boxed_slice(),
        })
    }
}
