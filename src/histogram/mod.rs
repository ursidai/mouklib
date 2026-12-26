//! Mergeable distributions of nonnegative integer values.
//!
//! Pick a unit once (for example, microseconds). Use [`Histogram::explicit`]
//! for exact counts at known boundaries or [`Histogram::geometric`] for
//! relative precision over many orders of magnitude. For just one yes/no
//! question use [`ThresholdCount`]. For counts over a sliding *time* window,
//! see [`ExponentialHistogram`](crate::exp_histogram::ExponentialHistogram).
//!
//! ```
//! use mouklib::analytics::{Histogram, HistogramError, ThresholdCount};
//!
//! let mut latency = Histogram::geometric(6, 60_000_000)?;
//! let mut worker = latency.empty_like();
//! let mut slow = ThresholdCount::default();
//! for us in [25, 52, 19, 500_000, 500_010] {
//!     worker.add(us)?;
//!     slow.add(us > 500_000)?;
//! }
//! latency.merge(&worker)?;
//! let tail = latency.percentile(99).unwrap();
//! assert!(tail.lower <= 500_010 && 500_010 <= tail.upper);
//! assert_eq!(slow.exceeds(1, 100), Some(true));
//! latency.subtract(&worker)?;
//! assert!(latency.is_empty());
//! # Ok::<(), HistogramError>(())
//! ```

mod edges;

use std::ops::RangeInclusive;
use std::sync::Arc;

/// A rejected operation leaves the histogram unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HistogramError {
    /// Explicit bounds must be nonempty and strictly increasing.
    InvalidBounds,
    /// Geometric scales range from 0 through 8.
    InvalidScale,
    /// The observation exceeds the last inclusive bound.
    OutOfRange,
    /// The two histograms have different bucket boundaries.
    IncompatibleBounds,
    /// A bucket or the total would exceed its counter width.
    Overflow,
    /// At least one bucket would become negative.
    Underflow,
}

impl std::fmt::Display for HistogramError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidBounds => "expected nonempty, strictly increasing upper bounds",
            Self::InvalidScale => "expected scale in 0..=8",
            Self::OutOfRange => "observation exceeds the histogram maximum",
            Self::IncompatibleBounds => "histogram bounds differ",
            Self::Overflow => "count overflow",
            Self::Underflow => "count underflow",
        })
    }
}

impl std::error::Error for HistogramError {}

/// Inclusive integer interval containing the exact order statistic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HistogramBin {
    /// Smallest integer in this bucket.
    pub lower: u64,
    /// Largest integer in this bucket.
    pub upper: u64,
}

impl HistogramBin {
    /// Harmonic mean of the endpoints, minimizing the worst relative error
    /// on a positive interval. Returns zero for a singleton zero bucket.
    /// An explicit bucket mixing zero and positive values has no estimate.
    /// Use the integer endpoints for decisions where float rounding matters.
    pub fn estimate(self) -> Option<f64> {
        if self.lower == self.upper {
            return Some(self.lower as f64);
        }
        if self.lower == 0 {
            return None;
        }
        let (a, b) = (self.lower as f64, self.upper as f64);
        Some(2.0 * a * b / (a + b))
    }
}

#[derive(Debug)]
struct Layout {
    upper: Box<[u64]>,
    // Starting offsets for (2^e, 2^(e+1)], plus a sentinel. At scale
    // eight even the full u64 range has at most 2 + 64 * 256 slots.
    starts: Option<[u16; 65]>,
}

impl Layout {
    fn geometric(scale: u8, maximum: u64, cuts: &[u64]) -> Result<Self, HistogramError> {
        if scale > 8 {
            return Err(HistogramError::InvalidScale);
        }
        let mut upper = vec![0];
        if maximum > 0 {
            upper.push(1)
        }
        for e in 0..64 {
            if upper.last() == Some(&maximum) {
                break;
            }
            // Downshifting an already floored mantissa is exact. At small
            // values several theoretical edges can cover the same integer.
            for j in (1..(1 << scale)).map(|i| i << (8 - scale)) {
                let edge = (edges::POWERS[j] >> (63 - e)).min(maximum);
                if upper.last() != Some(&edge) {
                    upper.push(edge)
                }
                if edge == maximum {
                    break;
                }
            }
            let end = 1u64.checked_shl(e + 1).unwrap_or(u64::MAX).min(maximum);
            if upper.last() != Some(&end) {
                upper.push(end)
            }
        }
        if !cuts.is_empty() {
            if cuts.iter().any(|&x| x > maximum) {
                return Err(HistogramError::OutOfRange);
            }
            upper.extend_from_slice(cuts);
            upper.sort_unstable();
            upper.dedup();
        }
        // A very large custom cut set can outgrow the compact directory.
        // Fall back to the same binary search as an explicit histogram.
        let starts = u16::try_from(upper.len()).ok().map(|len| {
            let mut starts = [len; 65];
            for (e, start) in starts[..64].iter_mut().enumerate() {
                *start = upper.partition_point(|&x| x <= 1u64 << e) as u16;
            }
            starts
        });
        Ok(Self {
            upper: upper.into_boxed_slice(),
            starts,
        })
    }

    #[inline]
    fn index(&self, x: u64) -> usize {
        let Some(starts) = &self.starts else {
            return self.upper.partition_point(|&b| b < x);
        };
        if x <= 1 {
            return x as usize;
        }
        // An exact power of two belongs to the previous octave.
        let e = (x - 1).ilog2() as usize;
        let lo = starts[e] as usize;
        let hi = starts[e + 1] as usize;
        lo + self.upper[lo..hi].partition_point(|&b| b < x)
    }
}

/// Counts with 64-bit buckets and a checked 64-bit total.
/// See [`BucketCounts`] for all constructors, updates and queries.
///
/// Clones share immutable bounds and copy the counts. Use
/// [`empty_like`](BucketCounts::empty_like) for a worker with zero counts.
pub type Histogram = BucketCounts<u64>;

/// The same operations as [`Histogram`] with half the bucket storage.
/// A single bucket can hold at most `u32::MAX` observations. The total
/// still uses a `u64`. Overflow is checked before mutating any counts.
/// See [`BucketCounts`] for the full API.
pub type Histogram32 = BucketCounts<u32>;

/// Storage shared by the [`Histogram`] and [`Histogram32`] APIs.
#[derive(Debug, Clone)]
pub struct BucketCounts<C> {
    layout: Arc<Layout>,
    bins: Box<[C]>,
    total: u64,
}

impl<C> BucketCounts<C>
where
    C: Copy + From<u8> + Into<u64> + TryFrom<u64> + std::ops::AddAssign + std::ops::SubAssign,
{
    fn new(layout: Arc<Layout>) -> Self {
        Self {
            bins: vec![C::from(0); layout.upper.len()].into_boxed_slice(),
            layout,
            total: 0,
        }
    }

    /// Create a histogram over `0..=maximum`. Zero has its own bucket.
    ///
    /// Scale `s` gives `2^s` intervals per doubling, skipping intervals
    /// containing no integers. For a positive observation the relative
    /// error of the harmonic estimate in real arithmetic is at most
    /// `(r-1)/(r+1)` where `r = 2^(1/2^s)`. Scale 5 gives about 1.083%,
    /// scale 6 about 0.542%. Merging identical layouts preserves this bound.
    /// Scales outside `0..=8` return [`HistogramError::InvalidScale`].
    pub fn geometric(scale: u8, maximum: u64) -> Result<Self, HistogramError> {
        Self::geometric_with_bounds(scale, maximum, &[])
    }

    /// Split a geometric grid at exact decision thresholds. Each new
    /// boundary adds one counter and can only narrow percentile intervals.
    /// Order and duplicates do not matter. Rejects thresholds above the maximum.
    /// All workers must use the same resulting edges to merge.
    ///
    /// ```
    /// use mouklib::analytics::{Histogram32, HistogramError};
    /// let mut h = Histogram32::geometric_with_bounds(6, 60_000_000, &[500_000])?;
    /// h.add(500_000)?;
    /// h.add(500_001)?;
    /// assert_eq!(h.count_above(500_000), 1..=1);
    /// # Ok::<(), HistogramError>(())
    /// ```
    pub fn geometric_with_bounds(
        scale: u8,
        maximum: u64,
        cuts: &[u64],
    ) -> Result<Self, HistogramError> {
        Ok(Self::new(Arc::new(Layout::geometric(
            scale, maximum, cuts,
        )?)))
    }

    /// Create buckets `[0, b0], (b0, b1], ...`. The last bound is the
    /// largest accepted value. Pass `u64::MAX` last for an overflow bucket.
    /// An empty or non-increasing slice returns [`HistogramError::InvalidBounds`].
    ///
    /// ```
    /// use mouklib::analytics::{Histogram, HistogramError};
    /// let mut h = Histogram::explicit(&[100, 500, u64::MAX])?;
    /// h.add_weighted(500, 100)?;
    /// h.add(501)?;
    /// assert_eq!(h.count_above(500), 1..=1);
    /// assert_eq!(h.count_above(499), 1..=101);
    /// # Ok::<(), HistogramError>(())
    /// ```
    pub fn explicit(upper: &[u64]) -> Result<Self, HistogramError> {
        if upper.is_empty() || upper.windows(2).any(|w| w[0] >= w[1]) {
            return Err(HistogramError::InvalidBounds);
        }
        Ok(Self::new(Arc::new(Layout {
            upper: upper.into(),
            starts: None,
        })))
    }

    /// Add an already bucketed population in the order of [`Self::upper_bounds`].
    /// The caller must verify that each source bucket has exactly those
    /// edges and the same unit. A length mismatch or any overflow rejects
    /// the whole update.
    pub fn add_counts(&mut self, counts: &[u64]) -> Result<(), HistogramError> {
        if counts.len() != self.bins.len() {
            return Err(HistogramError::IncompatibleBounds);
        }
        let mut total = self.total;
        for (&a, &b) in self.bins.iter().zip(counts) {
            total = total.checked_add(b).ok_or(HistogramError::Overflow)?;
            C::try_from(a.into() + b).map_err(|_| HistogramError::Overflow)?;
        }
        for (a, &b) in self.bins.iter_mut().zip(counts) {
            *a = C::try_from((*a).into() + b).unwrap_or_else(|_| unreachable!());
        }
        self.total = total;
        Ok(())
    }

    /// Allocate zeroed counters and share this histogram's immutable layout.
    pub fn empty_like(&self) -> Self {
        Self::new(self.layout.clone())
    }
    /// Inclusive upper edges, in the same order as [`Self::counts`].
    pub fn upper_bounds(&self) -> &[u64] {
        &self.layout.upper
    }
    /// Exact bucket counts, including empty buckets.
    pub fn counts(&self) -> &[C] {
        &self.bins
    }
    /// Total weight of all observations.
    pub fn count(&self) -> u64 {
        self.total
    }
    /// Whether the total weight is zero.
    pub fn is_empty(&self) -> bool {
        self.total == 0
    }
    /// Reset all counts in place.
    pub fn clear(&mut self) {
        self.bins.fill(C::from(0));
        self.total = 0;
    }

    /// Record one observation, checking range and counter capacity.
    #[inline]
    pub fn add(&mut self, x: u64) -> Result<(), HistogramError> {
        self.add_weighted(x, 1)
    }

    /// Add `weight` copies in one lookup. Out-of-range values are rejected
    /// even when the weight is zero.
    #[inline]
    pub fn add_weighted(&mut self, x: u64, weight: u64) -> Result<(), HistogramError> {
        if x > *self.layout.upper.last().unwrap() {
            return Err(HistogramError::OutOfRange);
        }
        let total = self
            .total
            .checked_add(weight)
            .ok_or(HistogramError::Overflow)?;
        let bin = &mut self.bins[self.layout.index(x)];
        // No bucket can exceed the checked total in a well-formed histogram.
        *bin = C::try_from((*bin).into() + weight).map_err(|_| HistogramError::Overflow)?;
        self.total = total;
        Ok(())
    }

    fn compatible(&self, other: &Self) -> Result<(), HistogramError> {
        if !Arc::ptr_eq(&self.layout, &other.layout) && self.upper_bounds() != other.upper_bounds()
        {
            return Err(HistogramError::IncompatibleBounds);
        }
        Ok(())
    }

    /// Sum counts with identical edges. All checks precede mutation.
    pub fn merge(&mut self, other: &Self) -> Result<(), HistogramError> {
        self.compatible(other)?;
        let total = self
            .total
            .checked_add(other.total)
            .ok_or(HistogramError::Overflow)?;
        // The total alone proves safety for wide counts, and for narrow
        // counts while it fits in a single bucket.
        if C::try_from(total).is_err()
            && self
                .bins
                .iter()
                .zip(&other.bins)
                .any(|(&a, &b)| C::try_from(a.into() + b.into()).is_err())
        {
            return Err(HistogramError::Overflow);
        }
        for (a, &b) in self.bins.iter_mut().zip(&other.bins) {
            *a += b
        }
        self.total = total;
        Ok(())
    }

    /// Retract a known contribution, for example an expired pane. Checks
    /// boundaries and bucket underflow. The caller tracks provenance.
    pub fn subtract(&mut self, other: &Self) -> Result<(), HistogramError> {
        self.compatible(other)?;
        if self
            .bins
            .iter()
            .zip(&other.bins)
            .any(|(&a, &b)| a.into() < b.into())
        {
            return Err(HistogramError::Underflow);
        }
        for (a, &b) in self.bins.iter_mut().zip(&other.bins) {
            *a -= b
        }
        self.total -= other.total;
        Ok(())
    }

    /// Tight lower and upper counts of observations strictly greater
    /// than `threshold`. They agree at every stored upper edge.
    pub fn count_above(&self, threshold: u64) -> RangeInclusive<u64> {
        if threshold >= *self.layout.upper.last().unwrap() {
            return 0..=0;
        }
        let i = self.layout.index(threshold);
        let sure = self.bins[i + 1..].iter().map(|&n| n.into()).sum::<u64>();
        let uncertain = if self.layout.upper[i] == threshold {
            0
        } else {
            self.bins[i].into()
        };
        sure..=sure + uncertain
    }

    /// Nearest-rank percentile, from 0 (minimum bucket) to 100 (maximum
    /// bucket). Returns `None` for an empty histogram or invalid percentile.
    pub fn percentile(&self, p: u8) -> Option<HistogramBin> {
        self.quantile_ratio(p as u64, 100)
    }

    /// Bucket containing order statistic `max(1, ceil(total * n / d))`.
    /// Invalid fractions and empty histograms return `None`. Integer
    /// arithmetic keeps the rank exact even above 2^53 observations.
    pub fn quantile_ratio(&self, n: u64, d: u64) -> Option<HistogramBin> {
        if d == 0 || n > d || self.total == 0 {
            return None;
        }
        let rank = ((self.total as u128 * n as u128).div_ceil(d as u128) as u64).max(1);
        let mut skip = if rank <= self.total / 2 {
            rank - 1
        } else {
            self.total - rank
        };
        let mut found = |&count: &C| {
            let count = count.into();
            if count > skip {
                true
            } else {
                skip -= count;
                false
            }
        };
        let i = if rank <= self.total / 2 {
            self.bins.iter().position(&mut found)
        } else {
            self.bins.iter().rposition(&mut found)
        }?;
        let upper = self.upper_bounds();
        Some(HistogramBin {
            lower: if i == 0 { 0 } else { upper[i - 1] + 1 },
            upper: upper[i],
        })
    }
}

/// Exact count for a fixed predicate using two `u64` counters. Use the
/// same predicate and unit for every update and every merged worker.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ThresholdCount {
    total: u64,
    above: u64,
}

impl ThresholdCount {
    /// Record a predicate such as `latency_us > 500_000`.
    #[inline]
    pub fn add(&mut self, exceeded: bool) -> Result<(), HistogramError> {
        self.merge(&Self {
            total: 1,
            above: exceeded as u64,
        })
    }
    /// Number of observations, including those equal to the threshold.
    pub fn count(&self) -> u64 {
        self.total
    }
    /// Number satisfying the predicate.
    pub fn above(&self) -> u64 {
        self.above
    }
    /// True when the observed fraction is strictly greater than `n/d`.
    /// For example, `exceeds(1, 100)` tests a nearest-rank p99 threshold.
    /// Returns `None` for an empty population or invalid fraction.
    pub fn exceeds(&self, n: u64, d: u64) -> Option<bool> {
        if d == 0 || n > d || self.total == 0 {
            return None;
        }
        Some(self.above as u128 * d as u128 > self.total as u128 * n as u128)
    }
    /// Sum two populations classified with the same predicate.
    #[inline]
    pub fn merge(&mut self, other: &Self) -> Result<(), HistogramError> {
        self.total = self
            .total
            .checked_add(other.total)
            .ok_or(HistogramError::Overflow)?;
        self.above += other.above;
        Ok(())
    }
    /// Remove a known population. Checks both true and false counts.
    pub fn subtract(&mut self, other: &Self) -> Result<(), HistogramError> {
        if other.above > self.above || other.total - other.above > self.total - self.above {
            return Err(HistogramError::Underflow);
        }
        self.above -= other.above;
        self.total -= other.total;
        Ok(())
    }
}
