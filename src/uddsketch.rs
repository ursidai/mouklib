//! [`UddSketch`]: **Uniformly-Collapsing DDSketch** (Epicoco et al., IEEE Access 2020) —
//! streaming quantile estimation with a **provable worst-case relative value error $\alpha$**
//! and a **strictly bounded bucket budget $m$** across arbitrary positive and negative ranges.
//!
//! # Where It Shines
//! - **SLA / Latency & Financial Tail Monitoring with Guarantees:** Unlike `TDigest` (which
//!   provides strong empirical accuracy without worst-case guarantees) or classic `DDSketch`
//!   (which either grows unboundedly on wide dynamic ranges or sacrifices one tail when
//!   collapsing), `UddSketch` enforces a **hard memory ceiling** (`max_buckets`) while
//!   uniformly doubling bucket width ($\gamma \to \gamma^2$) on collapse so **every quantile**
//!   — from `p0.01` to `p99.99` — retains an exact, inspectable worst-case relative error
//!   bound [`UddSketch::current_alpha`].
//! - **Full Signed Domain:** Handles negative, zero, and positive values seamlessly via
//!   symmetric logarithmic stores.
//! - **Lossless Associative Merge:** Merge thread-local or distributed sketches cleanly even
//!   if they collapsed to different compaction levels.
//!
//! # Example
//! ```
//! use mouklib::uddsketch::UddSketch;
//!
//! let mut sketch = UddSketch::new(0.01, 256); // 1% initial relative error, <= 256 buckets
//! for i in 1..=10_000 {
//!     sketch.add(i as f64);
//! }
//! let p99 = sketch.quantile(0.99);
//! assert!((p99 - 9_900.0).abs() / 9_900.0 <= sketch.current_alpha() + 0.01);
//! ```

use core::cmp::Ordering;

/// Uniformly-Collapsing DDSketch (IEEE Access 2020) with strict bounded memory and
/// provable worst-case relative value accuracy.
///
/// # Where It Shines
/// - **Hard Memory Budgets & Signed Streams:** Unlike classic DDSketch (whose oldest-bucket
///   collapse breaks tail guarantees) or T-Digest (rank-focused), `UddSketch` enforces a hard
///   `max_buckets` cap via uniform $\gamma \to \gamma^2$ collapse with provable worst-case
///   relative value error across positive, zero, and negative numbers, plus exact `merge`.
#[derive(Clone, Debug)]
pub struct UddSketch {
    /// Current relative error guarantee $\alpha \in (0, 1)$.
    alpha: f64,
    /// Logarithmic bucket base $\gamma = (1 + \alpha) / (1 - \alpha)$.
    gamma: f64,
    /// Precomputed `1.0 / ln(gamma)` so bucket mapping is 1 `ln` + 1 multiply!
    inv_ln_gamma: f64,
    /// Strict maximum number of non-empty buckets across positive + negative stores.
    max_buckets: usize,
    /// Sorted `(bucket_key, count)` pairs for strictly positive values.
    pos: Vec<(i32, u64)>,
    /// Sorted `(bucket_key, count)` pairs for strictly negative values (mapped via `|x|`).
    neg: Vec<(i32, u64)>,
    /// Count of exact zero (and sub-threshold near-zero) values.
    zero_count: u64,
    /// Total observed sample count.
    count: u64,
    /// Minimum observed value.
    min: f64,
    /// Maximum observed value.
    max: f64,
    /// Number of uniform collapses performed so far.
    compactions: u32,
}

const MIN_VALUE: f64 = 1e-12;

impl UddSketch {
    /// Create an empty `UddSketch` with initial relative error `initial_alpha` (e.g. `0.005` or
    /// `0.01`) and strict maximum bucket budget `max_buckets` (e.g. `128`, `256`, or `512`).
    ///
    /// # Panics
    /// Panics if `initial_alpha` is not in `(0.0, 1.0)` or `max_buckets < 4`.
    pub fn new(initial_alpha: f64, max_buckets: usize) -> Self {
        assert!(
            initial_alpha > 0.0 && initial_alpha < 1.0 && initial_alpha.is_finite(),
            "UddSketch alpha must be in (0.0, 1.0)"
        );
        assert!(max_buckets >= 4, "UddSketch requires max_buckets >= 4");
        let gamma = (1.0 + initial_alpha) / (1.0 - initial_alpha);
        Self {
            alpha: initial_alpha,
            gamma,
            inv_ln_gamma: 1.0 / gamma.ln(),
            max_buckets,
            pos: Vec::with_capacity(max_buckets.min(256)),
            neg: Vec::new(),
            zero_count: 0,
            count: 0,
            min: f64::INFINITY,
            max: f64::NEG_INFINITY,
            compactions: 0,
        }
    }

    /// Current guaranteed worst-case relative error $\alpha$.
    #[inline(always)]
    pub fn current_alpha(&self) -> f64 {
        self.alpha
    }

    /// Number of uniform bucket collapses executed so far.
    #[inline(always)]
    pub fn compactions(&self) -> u32 {
        self.compactions
    }

    /// Total number of ingested finite samples.
    #[inline(always)]
    pub fn count(&self) -> u64 {
        self.count
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Current active bucket count (guaranteed `<= max_buckets`).
    #[inline(always)]
    pub fn num_buckets(&self) -> usize {
        self.pos.len() + self.neg.len()
    }

    #[inline(always)]
    pub fn min(&self) -> f64 {
        self.min
    }

    #[inline(always)]
    pub fn max(&self) -> f64 {
        self.max
    }

    /// Ingest a single observation (ignores `NaN` and infinities).
    #[inline]
    pub fn add(&mut self, value: f64) {
        self.add_weighted(value, 1);
    }

    /// Ingest `weight` occurrences of `value` in a single operation.
    #[inline]
    pub fn add_weighted(&mut self, value: f64, weight: u64) {
        if !value.is_finite() || weight == 0 {
            return;
        }
        if value < self.min {
            self.min = value;
        }
        if value > self.max {
            self.max = value;
        }
        self.count = self.count.saturating_add(weight);

        if value.abs() < MIN_VALUE {
            self.zero_count = self.zero_count.saturating_add(weight);
            return;
        }

        let key = self.key_for_positive(value.abs());
        if value > 0.0 {
            insert_bucket(&mut self.pos, key, weight);
        } else {
            insert_bucket(&mut self.neg, key, weight);
        }

        while self.pos.len() + self.neg.len() > self.max_buckets {
            self.uniform_collapse();
        }
    }

    /// High-throughput batch ingestion of a slice of `f64` samples.
    pub fn add_batch(&mut self, samples: &[f64]) {
        for &x in samples {
            self.add(x);
        }
    }

    /// Estimate the value at quantile `q` in `[0.0, 1.0]` within relative error `<= current_alpha()`.
    pub fn quantile(&self, q: f64) -> f64 {
        if self.count == 0 {
            return f64::NAN;
        }
        let q = q.clamp(0.0, 1.0);
        if q == 0.0 {
            return self.min;
        }
        if q == 1.0 {
            return self.max;
        }

        // Target 1-based rank in `1..=count`.
        let target_rank = ((q * (self.count as f64)).ceil() as u64).clamp(1, self.count);
        let mut cum = 0u64;

        // 1. Negative values: larger `|x|` (larger key) is MORE negative (smaller numeric value),
        //    so iterate `self.neg` in reverse order!
        for &(key, c) in self.neg.iter().rev() {
            cum += c;
            if cum >= target_rank {
                let est = -self.value_for_key(key);
                return est.clamp(self.min, self.max);
            }
        }

        // 2. Zero bucket.
        cum += self.zero_count;
        if cum >= target_rank {
            return 0.0;
        }

        // 3. Positive values: ascending order of `key`.
        for &(key, c) in &self.pos {
            cum += c;
            if cum >= target_rank {
                let est = self.value_for_key(key);
                return est.clamp(self.min, self.max);
            }
        }

        self.max
    }

    /// Merge another `UddSketch` (created with the same initial `alpha`) into `self`.
    ///
    /// If one sketch has compacted more times than the other, the finer sketch is automatically
    /// collapsed to align bucket boundaries before exact bucket-wise addition.
    pub fn merge(&mut self, other: &Self) {
        if other.is_empty() {
            return;
        }
        if self.is_empty() {
            *self = other.clone();
            return;
        }

        let mut rhs = other.clone();
        while self.compactions < rhs.compactions {
            self.uniform_collapse();
        }
        while rhs.compactions < self.compactions {
            rhs.uniform_collapse();
        }

        self.min = self.min.min(rhs.min);
        self.max = self.max.max(rhs.max);
        self.zero_count = self.zero_count.saturating_add(rhs.zero_count);
        self.count = self.count.saturating_add(rhs.count);
        self.pos = merge_sorted_buckets(&self.pos, &rhs.pos);
        self.neg = merge_sorted_buckets(&self.neg, &rhs.neg);

        while self.pos.len() + self.neg.len() > self.max_buckets {
            self.uniform_collapse();
        }
    }

    #[inline(always)]
    fn key_for_positive(&self, abs_val: f64) -> i32 {
        (abs_val.ln() * self.inv_ln_gamma).ceil() as i32
    }

    #[inline(always)]
    fn value_for_key(&self, key: i32) -> f64 {
        // Midpoint of bucket `(gamma^{k-1}, gamma^k]`: `2 * gamma^k / (1 + gamma)`.
        (2.0 * self.gamma.powi(key)) / (1.0 + self.gamma)
    }

    /// Uniform adjacent-pair collapse (Epicoco et al., Algorithm 2):
    /// Maps every bucket key `k -> k.div_euclid(2)` (grouping pairs `(2j, 2j+1)`) and updates:
    /// - $\gamma' = \gamma^2$
    /// - $\alpha' = \frac{2\alpha}{1 + \alpha^2}$
    fn uniform_collapse(&mut self) {
        collapse_store(&mut self.pos);
        collapse_store(&mut self.neg);
        self.alpha = (2.0 * self.alpha) / (1.0 + self.alpha * self.alpha);
        self.gamma *= self.gamma;
        self.inv_ln_gamma *= 0.5;
        self.compactions += 1;
    }
}

#[inline]
fn insert_bucket(store: &mut Vec<(i32, u64)>, key: i32, weight: u64) {
    match store.binary_search_by_key(&key, |&(k, _)| k) {
        Ok(idx) => store[idx].1 = store[idx].1.saturating_add(weight),
        Err(idx) => store.insert(idx, (key, weight)),
    }
}

fn collapse_store(store: &mut Vec<(i32, u64)>) {
    if store.is_empty() {
        return;
    }
    let mut write = 0usize;
    for read in 0..store.len() {
        let (k, c) = store[read];
        // Pair `(2j - 1, 2j) -> j` via `(k + 1).div_euclid(2)` so upper endpoint `gamma^{2j}`
        // aligns cleanly with `gamma'^j = (gamma^2)^j`!
        let new_k = (k + 1).div_euclid(2);
        if write > 0 && store[write - 1].0 == new_k {
            store[write - 1].1 = store[write - 1].1.saturating_add(c);
        } else {
            store[write] = (new_k, c);
            write += 1;
        }
    }
    store.truncate(write);
}

fn merge_sorted_buckets(a: &[(i32, u64)], b: &[(i32, u64)]) -> Vec<(i32, u64)> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].0.cmp(&b[j].0) {
            Ordering::Less => {
                out.push(a[i]);
                i += 1;
            }
            Ordering::Greater => {
                out.push(b[j]);
                j += 1;
            }
            Ordering::Equal => {
                out.push((a[i].0, a[i].1.saturating_add(b[j].1)));
                i += 1;
                j += 1;
            }
        }
    }
    out.extend_from_slice(&a[i..]);
    out.extend_from_slice(&b[j..]);
    out
}
