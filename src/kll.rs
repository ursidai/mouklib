//! [`KllSketch`]: **Karnin–Lang–Liberty Optimal Streaming Quantiles** (FOCS 2016) —
//! the theoretically space-optimal, distribution-free, mergeable quantile sketch for **any
//! `Ord + Clone` type** with provable rank-error guarantees.
//!
//! # Where It Shines
//! - **Provable Rank Accuracy on Any Distribution:** Unlike `TDigest` (which can degrade on
//!   adversarial bimodal/discrete distributions) and `UddSketch` (which targets numeric
//!   relative error), `KllSketch` guarantees `|true_rank(x) - est_rank(x)| <= eps * N`
//!   regardless of input skew, duplicates, or key magnitude.
//! - **Generic over Any `Ord` Type:** Works equally on `u64`, `i64`, `std::time::Duration`,
//!   timestamps, or custom ordered keys — not restricted to `f64`.
//! - **Asymptotically Optimal Space:** $O\left(\frac{1}{\varepsilon}\sqrt{\log \frac{1}{\varepsilon\delta}}\right)$
//!   via geometrically shrinking compactor levels ($c = 2/3$ capacity decay) and unbiased
//!   random even/odd halving.
//! - **Associative Distributed Merge:** Merge sketches from parallel shards cleanly via
//!   [`KllSketch::merge`].
//!
//! # Example
//! ```
//! use mouklib::kll::KllSketch;
//!
//! let mut kll = KllSketch::new(200); // ~1.3% rank error in a few KiB
//! for i in 0..50_000u64 {
//!     kll.add(i);
//! }
//! let median = *kll.quantile(0.5).unwrap();
//! assert!((median as i64 - 25_000).abs() < 1_000);
//! ```

/// Karnin–Lang–Liberty (FOCS 2016) optimal streaming quantile sketch for any `Ord + Clone` type.
///
/// # Where It Shines
/// - **Non-Numeric / Adversarial Distributions:** Works on arbitrary `Ord + Clone` keys
///   (timestamps, strings, composite structs) with asymptotically optimal, distribution-free
///   worst-case rank error and associative `merge`.
#[derive(Clone, Debug)]
pub struct KllSketch<T> {
    k: usize,
    levels: Vec<Vec<T>>,
    count: u64,
    min: Option<T>,
    max: Option<T>,
    rng_state: u64,
}

impl<T: Ord + Clone> KllSketch<T> {
    /// Create an empty `KllSketch` with accuracy parameter `k` (`k >= 8`, recommended `200`
    /// for ~1.3% normalized rank error at 99% confidence, `400` for ~0.65%).
    pub fn new(k: usize) -> Self {
        let k = k.max(8);
        Self {
            k,
            levels: vec![Vec::with_capacity(k + 1)],
            count: 0,
            min: None,
            max: None,
            rng_state: 0x9e37_79b9_7f4a_7c15,
        }
    }

    #[inline(always)]
    pub fn k(&self) -> usize {
        self.k
    }

    #[inline(always)]
    pub fn count(&self) -> u64 {
        self.count
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Total items currently retained across all compactor levels.
    pub fn retained_items(&self) -> usize {
        self.levels.iter().map(Vec::len).sum()
    }

    #[inline]
    pub fn min(&self) -> Option<&T> {
        self.min.as_ref()
    }

    #[inline]
    pub fn max(&self) -> Option<&T> {
        self.max.as_ref()
    }

    /// Insert an item in $O(1)$ amortized time.
    #[inline]
    pub fn add(&mut self, item: T) {
        match &self.min {
            None => {
                self.min = Some(item.clone());
                self.max = Some(item.clone());
            }
            Some(mn) => {
                if item < *mn {
                    self.min = Some(item.clone());
                }
                if let Some(mx) = &self.max
                    && item > *mx
                {
                    self.max = Some(item.clone());
                }
            }
        }
        self.count += 1;
        self.levels[0].push(item);
        if self.levels[0].len() >= self.level_capacity(0) {
            self.compress();
        }
    }

    /// Merge another `KllSketch` into `self` (associative for parallel map-reduce pipelines).
    pub fn merge(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other.clone();
            return;
        }
        if let Some(om) = &other.min
            && self.min.as_ref().is_none_or(|m| om < m)
        {
            self.min = Some(om.clone());
        }
        if let Some(ox) = &other.max
            && self.max.as_ref().is_none_or(|m| ox > m)
        {
            self.max = Some(ox.clone());
        }
        self.count += other.count;
        while self.levels.len() < other.levels.len() {
            self.levels.push(Vec::new());
        }
        for (h, o_lvl) in other.levels.iter().enumerate() {
            self.levels[h].extend(o_lvl.iter().cloned());
        }
        self.compress();
    }

    /// Estimate the item at normalized quantile `q` in `[0.0, 1.0]`.
    pub fn quantile(&self, q: f64) -> Option<&T> {
        if self.count == 0 {
            return None;
        }
        let q = q.clamp(0.0, 1.0);
        if q == 0.0 {
            return self.min.as_ref();
        }
        if q == 1.0 {
            return self.max.as_ref();
        }

        let mut weighted: Vec<(&T, u64)> = Vec::with_capacity(self.retained_items());
        for (h, lvl) in self.levels.iter().enumerate() {
            let w = 1u64 << h;
            for item in lvl {
                weighted.push((item, w));
            }
        }
        weighted.sort_unstable_by(|a, b| a.0.cmp(b.0));

        let total_w: u64 = weighted.iter().map(|&(_, w)| w).sum();
        let target = ((q * (total_w as f64)).ceil() as u64).clamp(1, total_w);
        let mut cum = 0u64;
        for (item, w) in weighted {
            cum += w;
            if cum >= target {
                return Some(item);
            }
        }
        self.max.as_ref()
    }

    /// Estimate the normalized rank `CDF(x) in [0.0, 1.0]` (fraction of stream `<= x`).
    pub fn cdf(&self, x: &T) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        let mut le_weight = 0u64;
        let mut total_weight = 0u64;
        for (h, lvl) in self.levels.iter().enumerate() {
            let w = 1u64 << h;
            total_weight += (lvl.len() as u64) * w;
            for item in lvl {
                if item <= x {
                    le_weight += w;
                }
            }
        }
        if total_weight == 0 {
            0.0
        } else {
            (le_weight as f64) / (total_weight as f64)
        }
    }

    /// Capacity of compactor level `h`: top level has capacity `k`, lower levels shrink
    /// geometrically by $(2/3)^{\text{height} - 1 - h}$ down to minimum 2 (FOCS '16 Theorem 2).
    #[inline]
    fn level_capacity(&self, h: usize) -> usize {
        let depth_from_top = self.levels.len().saturating_sub(1 + h);
        let scaled = (self.k as f64) * (2.0_f64 / 3.0_f64).powi(depth_from_top as i32);
        (scaled.ceil() as usize).max(2)
    }

    #[inline(always)]
    fn next_coin(&mut self) -> usize {
        self.rng_state = self
            .rng_state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.rng_state >> 63) & 1) as usize
    }

    fn compress(&mut self) {
        let mut h = 0usize;
        while h < self.levels.len() {
            let cap = self.level_capacity(h);
            if self.levels[h].len() >= cap {
                if h + 1 == self.levels.len() {
                    self.levels.push(Vec::with_capacity(self.k + 1));
                }
                let odd = self.next_coin();
                let mut lvl = core::mem::take(&mut self.levels[h]);
                lvl.sort_unstable();
                // Compact even-length prefix so exact weight conservation holds!
                let compact_len = lvl.len() & !1;
                let leftover = if lvl.len() > compact_len {
                    lvl.pop()
                } else {
                    None
                };
                let promoted: Vec<T> = lvl
                    .into_iter()
                    .enumerate()
                    .filter(|(i, _)| (i & 1) == odd)
                    .map(|(_, v)| v)
                    .collect();
                self.levels[h + 1].extend(promoted);
                if let Some(rem) = leftover {
                    self.levels[h].push(rem);
                }
            }
            h += 1;
        }
    }
}
