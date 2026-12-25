//! Query historical observations and summarize streams.
//!
//! Use [`TimeSeriesU32`] or [`WaveletMatrixU32`] for exact queries over
//! arbitrary windows of an immutable snapshot. For a live stream, the
//! sketches below estimate frequencies, quantiles, or distinct counts.
//!
//! ```
//! use mouklib::analytics::TimeSeriesU32;
//! use mouklib::search::LoudsDictionary;
//!
//! let (paths, ids) = LoudsDictionary::encode(&["api/a", "home", "api/b"]);
//! let traffic = TimeSeriesU32::from_sorted(&[1, 2, 2], &ids);
//! assert_eq!(traffic.count(1..=2, paths.prefix_range(b"api/")), 2);
//! ```

pub use crate::count_min::{AdaptiveCountMin, CountMinCu};
pub use crate::exp_histogram::ExponentialHistogram;
pub use crate::heavy_hitters::{HeavyHitter, WeightedHeavyHitters};
pub use crate::kll::KllSketch;
pub use crate::tdigest::TDigest;
pub use crate::uddsketch::UddSketch;
pub use crate::ultraloglog::UltraLogLog;
pub use crate::wavelet::{TimeSeriesU32, WaveletMatrixU32};
