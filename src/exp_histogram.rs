//! [`ExponentialHistogram`]: **Tiered Sliding-Window Exponential Histogram** (Datar, Gionis,
//! Indyk & Motwani, SODA 2002 / SIAM J. Comput.) tracking event counts and arbitrary positive
//! weighted sums over the last `W` ticks within provable $\varepsilon$ relative error in
//! $O(\frac{1}{\varepsilon} \log^2(\varepsilon W))$ space.
//!
//! The buckets summarize time, so a query returns a recent total. An OTLP
//! exponential histogram instead groups observations by measured value. For
//! percentiles of raw durations, see [`UddSketch`](crate::analytics::UddSketch).
//!
//! # Where It Shines
//! - **Real-Time Rate Limiting & Sliding-Window Telemetry:** Exact sliding-window counts over
//!   a 1-hour window at 100k events/sec require storing 360 million timestamps (> 2.8 GiB).
//!   `ExponentialHistogram` delivers **1% accuracy in a few KiB of RAM** with $O(1)$ amortized
//!   updates and queries!
//! - **Unit & Arbitrary Positive Weighted Streams:** `add_weighted(ts, w)` acts like `w` unit
//!   events at the same time, in $O(\log w)$ amortized. Every bucket is therefore at least as old as
//!   all smaller ones, so only the oldest can straddle the edge of the window, which keeps the
//!   $\varepsilon$ relative error bound for weights too.
//!
//! # Example
//! ```
//! use mouklib::exp_histogram::ExponentialHistogram;
//!
//! // Track sum over a 10,000-tick sliding window within 2% relative error:
//! let mut eh = ExponentialHistogram::new(10_000, 0.02);
//! for t in 0..50_000u64 {
//!     eh.add(t);
//! }
//! let est = eh.query(49_999);
//! assert!((est - 10_000.0).abs() <= 250.0);
//! assert!(eh.num_buckets() < 1_000);
//! ```

use std::collections::VecDeque;

/// `count` equal buckets that cover `start_ts..=end_ts`. There is more than one only if
/// `start_ts == end_ts`.
#[derive(Clone, Copy, Debug)]
struct Run {
    /// Earliest timestamp merged into each bucket.
    start_ts: u64,
    /// Latest timestamp merged into each bucket.
    end_ts: u64,
    count: u64,
}

/// Buckets of the same weight in chronological order (oldest at front, newest at back).
#[derive(Clone, Debug, Default)]
struct Tier {
    runs: VecDeque<Run>,
    /// Number of buckets in all runs.
    len: u64,
}

impl Tier {
    /// Append buckets that are at least as new as all others.
    #[inline]
    fn push(&mut self, run: Run) {
        self.len += run.count;
        if let Some(newest) = self.runs.back_mut()
            && newest.start_ts == run.end_ts
        {
            // `newest` ends no later than `run` starts, so all of them have this one timestamp.
            newest.count += run.count;
        } else {
            self.runs.push_back(run);
        }
    }

    /// Merge the `2 * pairs` oldest buckets into `pairs` buckets of the next tier.
    fn merge_oldest(&mut self, pairs: u64, next: &mut Tier) {
        let mut left = 2 * pairs;
        self.len -= left;
        // Start of a bucket that still needs a partner from the next run.
        let mut unpaired = None;
        while left > 0 {
            let Some(run) = self.runs.front_mut() else {
                unreachable!("a tier has fewer buckets than its length")
            };
            let Run {
                start_ts, end_ts, ..
            } = *run;
            let taken = run.count.min(left);
            run.count -= taken;
            if run.count == 0 {
                self.runs.pop_front();
            }
            left -= taken;

            let mut rest = taken;
            if let Some(start_ts) = unpaired.take() {
                next.push(Run {
                    start_ts,
                    end_ts,
                    count: 1,
                });
                rest -= 1;
            }
            if rest >= 2 {
                next.push(Run {
                    start_ts,
                    end_ts,
                    count: rest / 2,
                });
            }
            if rest % 2 == 1 {
                unpaired = Some(start_ts);
            }
        }
    }
}

/// Tiered sliding-window Exponential Histogram (DGIM) with provable $\varepsilon$ relative
/// error for both unit and arbitrary positive weighted event streams.
///
/// # Where It Shines
/// - **Exact-Window Rate Limiters, Telemetry & Traffic Accounting:** Tracks counts or positive
///   byte/cost sums over a sliding window $W$ in $O(\frac{1}{\varepsilon}\log^2(\varepsilon W))$
///   space, returning exact `[lo, hi]` straddle bounds without storing individual timestamps.
#[derive(Clone, Debug)]
pub struct ExponentialHistogram {
    window: u64,
    /// Maximum buckets allowed per power-of-2 tier (`k + 1` where `k = ceil(1 / eps)`).
    max_per_tier: u64,
    /// `tiers[p]` holds all live buckets of weight `2^p`. None of them is newer than any bucket of
    /// a lower tier. The last tier is not empty.
    tiers: Vec<Tier>,
    /// Running exact sum of all live buckets across all tiers.
    total: u64,
    /// Most recent timestamp observed.
    last_ts: u64,
}

impl ExponentialHistogram {
    /// Create a sliding-window `ExponentialHistogram` covering `[now - window + 1, now]`
    /// with worst-case relative error `epsilon` in `(0.0, 1.0)` (e.g., `0.01` for 1%).
    ///
    /// # Panics
    /// Panics if `window == 0` or `epsilon` is not in `(0.0, 1.0)`.
    pub fn new(window: u64, epsilon: f64) -> Self {
        assert!(window > 0, "window size must be > 0");
        assert!(
            epsilon > 0.0 && epsilon < 1.0 && epsilon.is_finite(),
            "epsilon must be in (0.0, 1.0)"
        );
        // A tier that overflows keeps at least `k` buckets. So if the oldest bucket, of size `2^p`,
        // straddles the edge of the window, each tier below `p` has at least `k` buckets inside.
        // They sum to `k * (2^p - 1)` or more, and the oldest has at least 1 inside, while the
        // estimate is off by at most `2^(p-1)`: a relative error `<= 1/k <= epsilon`.
        let k = (1.0 / epsilon).ceil() as u64;
        Self {
            window,
            max_per_tier: k.saturating_add(1),
            tiers: Vec::new(),
            total: 0,
            last_ts: 0,
        }
    }

    #[inline(always)]
    pub fn window(&self) -> u64 {
        self.window
    }

    /// Total number of live buckets across all power-of-2 tiers.
    ///
    /// Equal buckets are stored once with a count, so this can exceed the number stored.
    pub fn num_buckets(&self) -> usize {
        self.tiers.iter().map(|tier| tier.len as usize).sum()
    }

    /// Record a single unit event at monotonic timestamp `ts`.
    #[inline]
    pub fn add(&mut self, ts: u64) {
        self.add_weighted(ts, 1);
    }

    /// Record a positive integer `weight` at monotonic timestamp `ts`, like `weight` calls of
    /// [`ExponentialHistogram::add`].
    ///
    /// The live sum can't exceed `u64::MAX`: weight beyond that is dropped.
    pub fn add_weighted(&mut self, ts: u64, weight: u64) {
        debug_assert!(
            ts >= self.last_ts,
            "ExponentialHistogram requires non-decreasing timestamps"
        );
        // Without debug assertions, a late event counts as one at `last_ts`, to keep the order.
        self.advance(ts);
        // As the total fits in a `u64`, so does every count of buckets.
        let weight = weight.min(u64::MAX - self.total);
        if weight == 0 {
            return;
        }
        self.total += weight;
        if self.tiers.is_empty() {
            self.tiers.push(Tier::default());
        }
        self.tiers[0].push(Run {
            start_ts: self.last_ts,
            end_ts: self.last_ts,
            count: weight,
        });

        // Cascade merges upward while a tier has too many buckets.
        let mut p = 0;
        while self.tiers[p].len > self.max_per_tier {
            if self.tiers.len() == p + 1 {
                self.tiers.push(Tier::default());
            }
            let (lower, upper) = self.tiers.split_at_mut(p + 1);
            let pairs = (lower[p].len - self.max_per_tier).div_ceil(2);
            lower[p].merge_oldest(pairs, &mut upper[0]);
            p += 1;
        }
    }

    /// Query the estimated count/sum over `[now - window + 1, now]` in $O(1)$ amortized time.
    #[inline]
    pub fn query(&mut self, now: u64) -> f64 {
        self.advance(now);
        self.query_current()
    }

    /// Read-only query at the last observed timestamp without mutating state.
    #[inline]
    pub fn query_current(&self) -> f64 {
        (self.total as f64) - (self.straddling() as f64) * 0.5
    }

    /// Exact guaranteed `(lower_bound, upper_bound)` interval containing the true sliding-window sum.
    #[inline]
    pub fn query_bounds(&mut self, now: u64) -> (u64, u64) {
        self.advance(now);
        // A straddling bucket has at least `end_ts` inside the window (weight >= 1)!
        let uncertain = self.straddling().saturating_sub(1);
        (self.total - uncertain, self.total)
    }

    /// Weight of the bucket that straddles the edge of the window, or 0.
    ///
    /// Only the oldest bucket can: all others start no earlier than it ends.
    #[inline]
    fn straddling(&self) -> u64 {
        match self.tiers.last().and_then(|tier| tier.runs.front()) {
            Some(oldest) if self.last_ts - oldest.start_ts >= self.window => {
                1 << (self.tiers.len() - 1)
            }
            _ => 0,
        }
    }

    /// Move to time `now`, unless it is in the past, and drop the buckets that ended before the
    /// window. They are the oldest, so they are in the last tiers.
    #[inline]
    fn advance(&mut self, now: u64) {
        if now <= self.last_ts {
            return;
        }
        self.last_ts = now;
        while let Some(tier) = self.tiers.last_mut() {
            let Some(&oldest) = tier.runs.front() else {
                self.tiers.pop();
                continue;
            };
            if now - oldest.end_ts < self.window {
                break;
            }
            tier.runs.pop_front();
            tier.len -= oldest.count;
            self.total -= oldest.count << (self.tiers.len() - 1);
        }
    }
}
