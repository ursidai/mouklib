use super::{WaveletMatrixU32, interval};
use crate::elias_fano::EliasFano;
use crate::image::{ImageError, Load, Mappable, Store};
use core::ops::{Range, RangeBounds};

/// Immutable timestamped `u32` observations with exact time-window queries.
///
/// [`EliasFano`] stores the nondecreasing `u64` timestamps relative to the
/// first timestamp. A [`WaveletMatrixU32`] indexes values in the same row
/// order. Repeated timestamps are allowed and preserve input order.
///
/// ```
/// use mouklib::wavelet::TimeSeriesU32;
///
/// // Response times in milliseconds. Two requests finished at tick 11.
/// let latency = TimeSeriesU32::from_sorted(&[10, 11, 11, 12, 15], &[5, 80, 7, 60, 1]);
/// assert_eq!(latency.rows(11..=12), 1..4);
/// assert_eq!(latency.count(11..=12, 50..), 2);
/// assert_eq!(latency.kth_smallest(11..=12, 1), Some(60)); // exact median
/// assert_eq!(latency.kth_smallest(13..15, 0), None);
/// ```
#[derive(Clone, Debug)]
pub struct TimeSeriesU32 {
    base: u64,
    times: EliasFano,
    values: WaveletMatrixU32,
}

impl TimeSeriesU32 {
    /// Build from one value per timestamp. The timestamp unit is up to the caller.
    ///
    /// # Panics
    /// If lengths differ or the timestamps decrease.
    pub fn from_sorted(timestamps: &[u64], values: &[u32]) -> Self {
        assert_eq!(timestamps.len(), values.len(), "one value per timestamp");
        let base = timestamps.first().copied().unwrap_or(0);
        // Absolute timestamps (e.g. Unix nanoseconds) can dwarf the span
        // covered by a file. Compress the span and store the origin once.
        let times = {
            let offsets: Vec<_> = timestamps
                .iter()
                .map(|&t| t.checked_sub(base).expect("timestamps must be sorted"))
                .collect();
            EliasFano::from_sorted(&offsets)
        };
        Self {
            base,
            times,
            values: WaveletMatrixU32::new(values),
        }
    }

    /// Number of observations.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether the series has no observations.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Bytes used by the timestamp and value indexes, excluding file padding
    /// and the top-level object.
    pub fn memory_bytes(&self) -> usize {
        self.times.memory_bytes() + self.values.memory_bytes()
    }

    /// Timestamp and value at an original row, or `None` outside the series.
    pub fn get(&self, row: usize) -> Option<(u64, u32)> {
        Some((
            self.base.checked_add(self.times.get(row)?)?,
            self.values.get(row)?,
        ))
    }

    /// The value column, useful for repeated queries on a single [`Self::rows`] result.
    pub fn values(&self) -> &WaveletMatrixU32 {
        &self.values
    }

    /// Convert a time window to a half-open row interval. Each endpoint
    /// includes or excludes the entire group of tied timestamps. A reversed
    /// window gives an empty interval.
    pub fn rows(&self, times: impl RangeBounds<u64>) -> Range<usize> {
        let lower = |t: u64| {
            self.times
                .next_geq(t.saturating_sub(self.base))
                .map_or(self.len(), |(row, _)| row)
        };
        interval(times, self.len(), lower, |t| t.checked_add(1))
    }

    /// Count observations satisfying both the timestamp and value bounds.
    pub fn count(&self, times: impl RangeBounds<u64>, values: impl RangeBounds<u32>) -> usize {
        self.values.count(self.rows(times), values)
    }

    /// Value at zero-based rank `k` within a time window, or `None` if too short.
    pub fn kth_smallest(&self, times: impl RangeBounds<u64>, k: usize) -> Option<u32> {
        self.values.kth_smallest(self.rows(times), k)
    }
}

impl Mappable for TimeSeriesU32 {
    const KIND: [u8; 4] = *b"TS32";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.base);
        out.nested(&self.times);
        out.nested(&self.values);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let base = from.word()?;
        let times: EliasFano = from.nested()?;
        let values: WaveletMatrixU32 = from.nested()?;
        if times.len() != values.len() || (times.is_empty() && base != 0) {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            base,
            times,
            values,
        })
    }
}
