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
//! - **Unit & Arbitrary Positive Weighted Streams:** Each power-of-2 tier $2^p$ maintains its
//!   own strictly chronological `VecDeque` so arbitrary integer weights (`add_weighted(ts, w)`)
//!   decompose into exact binary tiers while preserving both exact window expiration and the
//!   provable worst-case $\varepsilon$ relative error bound!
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

#[derive(Clone, Copy, Debug)]
struct Bucket {
    /// Earliest timestamp merged into this bucket.
    start_ts: u64,
    /// Latest timestamp merged into this bucket.
    end_ts: u64,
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
    max_per_tier: usize,
    /// `tiers[p]` holds all live buckets of weight `2^p` in strictly non-increasing `end_ts`
    /// order (newest at front, oldest at back).
    tiers: Vec<VecDeque<Bucket>>,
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
        // Keeping `max_per_tier = k + 1` guarantees that every merged straddling bucket of
        // size `2^p` has at least `k` witness buckets of size `2^{p-1}` strictly inside the
        // window in disjoint tier `p - 1`, proving total relative error `<= 1/k <= epsilon`
        // even for arbitrary mixed weighted streams!
        let k = (1.0 / epsilon).ceil() as usize;
        let max_per_tier = (k + 1).max(2);
        Self {
            window,
            max_per_tier,
            tiers: vec![VecDeque::with_capacity(max_per_tier + 2)],
            total: 0,
            last_ts: 0,
        }
    }

    #[inline(always)]
    pub fn window(&self) -> u64 {
        self.window
    }

    /// Total number of live buckets across all power-of-2 tiers.
    pub fn num_buckets(&self) -> usize {
        self.tiers.iter().map(VecDeque::len).sum()
    }

    /// Record a single unit event at monotonic timestamp `ts`.
    #[inline]
    pub fn add(&mut self, ts: u64) {
        self.add_weighted(ts, 1);
    }

    /// Record a positive integer `weight` at monotonic timestamp `ts`.
    pub fn add_weighted(&mut self, ts: u64, mut weight: u64) {
        debug_assert!(
            ts >= self.last_ts,
            "ExponentialHistogram requires non-decreasing timestamps"
        );
        if ts > self.last_ts {
            self.last_ts = ts;
            self.expire(ts);
        }
        if weight == 0 {
            return;
        }

        // Fast path for unit events (`weight == 1`).
        if weight == 1 {
            self.tiers[0].push_front(Bucket {
                start_ts: ts,
                end_ts: ts,
            });
            self.total = self.total.saturating_add(1);
            if self.tiers[0].len() > self.max_per_tier {
                self.cascade_from(0);
            }
            return;
        }

        // Decompose `weight` into binary powers `2^p` and push onto each tier's front.
        while weight != 0 {
            let p = weight.trailing_zeros() as usize;
            weight &= weight - 1;
            self.ensure_tier(p);
            self.tiers[p].push_front(Bucket {
                start_ts: ts,
                end_ts: ts,
            });
            self.total = self.total.saturating_add(1u64 << p);
            if self.tiers[p].len() > self.max_per_tier {
                self.cascade_from(p);
            }
        }
    }

    /// Query the estimated count/sum over `[now - window + 1, now]` in $O(\log W)$ time.
    #[inline]
    pub fn query(&mut self, now: u64) -> f64 {
        if now > self.last_ts {
            self.last_ts = now;
        }
        self.expire(now);
        self.query_current()
    }

    /// Read-only query at the last observed timestamp without mutating state.
    #[inline]
    pub fn query_current(&self) -> f64 {
        let mut uncertain = 0u64;
        for (p, tier) in self.tiers.iter().enumerate() {
            let size = 1u64 << p;
            // Check from oldest backward; only buckets with `start_ts` outside the window
            // and `end_ts` inside the window straddle the boundary!
            for b in tier.iter().rev() {
                if self.last_ts.saturating_sub(b.start_ts) >= self.window {
                    uncertain = uncertain.saturating_add(size);
                } else {
                    break;
                }
            }
        }
        (self.total as f64) - (uncertain as f64) * 0.5
    }

    /// Exact guaranteed `(lower_bound, upper_bound)` interval containing the true sliding-window sum.
    #[inline]
    pub fn query_bounds(&mut self, now: u64) -> (u64, u64) {
        if now > self.last_ts {
            self.last_ts = now;
        }
        self.expire(now);
        let mut uncertain = 0u64;
        let mut straddling_buckets = 0u64;
        for (p, tier) in self.tiers.iter().enumerate() {
            let size = 1u64 << p;
            for b in tier.iter().rev() {
                if self.last_ts.saturating_sub(b.start_ts) >= self.window {
                    uncertain = uncertain.saturating_add(size);
                    straddling_buckets += 1;
                } else {
                    break;
                }
            }
        }
        // Every straddling bucket has at least `end_ts` inside the window (weight >= 1)!
        let lo = self
            .total
            .saturating_sub(uncertain)
            .saturating_add(straddling_buckets);
        (lo, self.total)
    }

    #[inline]
    fn ensure_tier(&mut self, p: usize) {
        while self.tiers.len() <= p {
            self.tiers
                .push(VecDeque::with_capacity(self.max_per_tier + 2));
        }
    }

    #[inline]
    fn expire(&mut self, now: u64) {
        for (p, tier) in self.tiers.iter_mut().enumerate() {
            let size = 1u64 << p;
            while let Some(&oldest) = tier.back() {
                if now.saturating_sub(oldest.end_ts) >= self.window {
                    tier.pop_back();
                    self.total = self.total.saturating_sub(size);
                } else {
                    break;
                }
            }
        }
    }

    /// Cascade merges upward whenever tier `p` exceeds `self.max_per_tier`.
    fn cascade_from(&mut self, mut p: usize) {
        while self.tiers[p].len() > self.max_per_tier {
            let oldest = self.tiers[p].pop_back().unwrap();
            let second = self.tiers[p].pop_back().unwrap();
            let merged = Bucket {
                start_ts: oldest.start_ts.min(second.start_ts),
                end_ts: oldest.end_ts.max(second.end_ts),
            };
            p += 1;
            self.ensure_tier(p);
            // Insert `merged` into `tiers[p]` preserving non-increasing `end_ts` order!
            let next_tier = &mut self.tiers[p];
            if next_tier.is_empty() || merged.end_ts >= next_tier.front().unwrap().end_ts {
                next_tier.push_front(merged);
            } else if merged.end_ts <= next_tier.back().unwrap().end_ts {
                next_tier.push_back(merged);
            } else {
                // Rare out-of-order merge on mixed weighted streams: find chronological slot.
                let pos = next_tier.partition_point(|b| b.end_ts > merged.end_ts);
                next_tier.insert(pos, merged);
            }
        }
    }
}
