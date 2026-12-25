//! Predicts whether another item is worth waiting for.
//!
//! Time is measured in flush costs here. Gaps between arrivals of a key fall into bins, two per
//! doubling. The bin of a key's average gap so far is its *context*, and each context has a histogram
//! of the gaps that came next, over all keys. The average cost of an item in batches that passed through
//! a context tells what it is worth to add one to an open batch. With `n` items waiting, each further
//! step in time is worth it while `n * expected time < worth * chance that an item arrives`.
//!
//! Merging neighbouring steps until this ratio only falls gives the best waiting time directly, as the
//! number of steps whose ratio exceeds `n / worth`.

/// Bins for gaps of up to 3 flush costs. The first takes all below 2^-14.
const BINS: usize = 32;
/// Contexts: the bins, one for longer gaps, and one for unknown keys.
const CONTEXTS: usize = BINS + 2;
const UNKNOWN: usize = CONTEXTS - 1;
/// Exponent of the shortest gap in the second bin.
const LOWEST: i32 = -14;
/// Weight of the last gap in a key's average.
const NEWEST: f32 = 0.25;
/// Arrivals after which old ones lose half their weight in a context.
const MEMORY: f32 = 4_000.0;
/// Up to this many places for keys (1 MiB) are added as keys displace each other. More only if more keys
/// have batches at the same time.
const PLACES: usize = 1 << 16;
/// Fewer arrivals than this say nothing.
const ENOUGH: f32 = 8.0;

#[derive(Clone, Debug)]
struct Context {
    /// Gaps that followed, by bin. The last count is for those too long to wait for.
    gaps: [f32; BINS + 1],
    /// Arrivals per time spent waiting for each bin, made to fall, which `gaps` had when last updated.
    ratios: [f32; BINS],
    /// Average cost of an item.
    worth: f32,
    /// Arrivals until the next update of `ratios`.
    stale_in: u32,
    known: bool,
}

/// What is known of a key: when it was last seen and its average gap in ticks, negative for none.
/// Two keys may compete for a place. The loser counts as unknown.
#[derive(Clone, Copy, Debug)]
struct Seen {
    last: u64,
    tag: u32,
    gap: f32,
}

#[derive(Clone, Debug)]
pub(super) struct Learner {
    contexts: Box<[Context; CONTEXTS]>,
    seen: Vec<Seen>,
    /// Keys that lost their place since `seen` last grew.
    displaced: usize,
    cost: f32,
    per_cost: f32,
}

/// The bin of a gap in flush costs. All above the last bin are `BINS`.
#[inline]
fn bin(gap: f32) -> usize {
    // The exponent and the first bit of the mantissa.
    let half_octave = (gap.to_bits() >> 22) as i32;
    (half_octave - 2 * (127 + LOWEST) + 1).clamp(0, BINS as i32) as usize
}

/// Where a bin ends, in flush costs.
#[inline]
fn end_of(bin: usize) -> f32 {
    f32::from_bits(((2 * (127 + LOWEST)) as u32 + bin as u32) << 22)
}

impl Learner {
    pub(super) fn new(cost: u64) -> Self {
        let context = Context {
            gaps: [0.0; BINS + 1],
            ratios: [0.0; BINS],
            worth: 1.0,
            stale_in: ENOUGH as u32,
            known: false,
        };
        let mut new = Self {
            contexts: Box::new(core::array::from_fn(|_| context.clone())),
            seen: Vec::new(),
            displaced: 0,
            cost: 0.0,
            per_cost: 0.0,
        };
        new.set_cost(cost);
        new
    }

    pub(super) fn set_cost(&mut self, cost: u64) {
        self.cost = cost as f32;
        self.per_cost = 1.0 / self.cost;
    }

    /// Make room to remember twice as many keys.
    pub(super) fn reserve(&mut self, keys: usize) {
        if self.seen.is_empty() {
            self.seen.resize(
                64,
                Seen {
                    last: 0,
                    tag: 0,
                    gap: f32::NAN,
                },
            );
        }
        while self.seen.len() < 2 * keys {
            // Each key finds its place in one of the halves, and its tag tells them apart.
            self.seen.extend_from_within(..);
            self.displaced = 0;
        }
    }

    /// Record an arrival, and return its context.
    #[inline]
    pub(super) fn arrival(&mut self, hash: u64, now: u64) -> usize {
        let at = hash as usize & (self.seen.len() - 1);
        let seen = &mut self.seen[at];
        let tag = (hash >> 32) as u32;
        if seen.tag != tag || seen.gap.is_nan() {
            self.displaced += usize::from(!seen.gap.is_nan());
            *seen = Seen {
                last: now,
                tag,
                gap: -1.0,
            };
            if self.displaced > self.seen.len() / 4 && self.seen.len() < PLACES {
                self.reserve(self.seen.len());
            }
            return UNKNOWN;
        }
        let gap = now.saturating_sub(seen.last) as f32;
        let old = seen.gap;
        seen.last = now;
        seen.gap = if old < 0.0 {
            gap
        } else {
            old + NEWEST * (gap - old)
        };
        let new = bin(seen.gap * self.per_cost);
        let context = if old < 0.0 {
            UNKNOWN
        } else {
            bin(old * self.per_cost)
        };
        self.contexts[context].follow(bin(gap * self.per_cost), self.per_cost);
        new
    }

    /// How many ticks to wait for another item when `count` are waiting, `None` if unknown.
    #[inline]
    pub(super) fn wait(&self, context: usize, count: u64) -> Option<u64> {
        let c = &self.contexts[context];
        if !c.known {
            return None;
        }
        let least = count as f32 / c.worth;
        let steps = c.ratios.iter().map(|&r| u32::from(r > least)).sum::<u32>();
        if steps == 0 {
            return Some(0);
        }
        Some((end_of(steps as usize - 1) * self.cost).ceil() as u64)
    }

    /// Record what a batch cost in ticks. If only the last of its contexts learned from it, one that
    /// batches rarely end in would keep an old value, and with a high one batches would go on not to end
    /// there.
    #[inline]
    pub(super) fn gone(&mut self, contexts: (usize, usize), count: u64, cost: f64) {
        let count = count as f32;
        for context in &mut self.contexts[contexts.0..=contexts.1] {
            let change = cost as f32 * self.per_cost / count - context.worth;
            context.worth += count / (count + 100.0) * change;
        }
    }
}

impl Context {
    #[inline]
    fn follow(&mut self, bin: usize, tick: f32) {
        self.gaps[bin] += 1.0;
        self.stale_in -= 1;
        if self.stale_in == 0 {
            self.update(tick);
        }
    }

    #[cold]
    fn update(&mut self, tick: f32) {
        let mut total: f32 = self.gaps.iter().sum();
        if total > MEMORY {
            self.gaps.iter_mut().for_each(|g| *g *= 0.5);
            total *= 0.5;
        }
        self.known = true;
        self.stale_in = (total / 8.0).clamp(1.0, 64.0) as u32;

        // Steps as (arrivals, time spent, bins), merged until the ratio falls from each to the next.
        let mut steps = [(0.0f32, 0.0f32, 0usize); BINS];
        let (mut len, mut left, mut start) = (0, total, 0.0);
        for (bin, &arrivals) in self.gaps[..BINS].iter().enumerate() {
            // Waiting takes at least a tick.
            let end = end_of(bin).max(tick);
            left -= arrivals;
            // One arrival is assumed to come later than any seen so far. Without it, waiting would seem
            // to be free from there on.
            let mut step = (
                arrivals,
                (left.max(1.0) + 0.5 * arrivals) * (end - start),
                1,
            );
            start = end;
            while len > 0 && step.0 * steps[len - 1].1 >= steps[len - 1].0 * step.1 {
                len -= 1;
                step = (
                    step.0 + steps[len].0,
                    step.1 + steps[len].1,
                    step.2 + steps[len].2,
                );
            }
            steps[len] = step;
            len += 1;
        }
        let mut bin = 0;
        for &(arrivals, time, bins) in &steps[..len] {
            let ratio = if arrivals > 0.0 { arrivals / time } else { 0.0 };
            self.ratios[bin..bin + bins].fill(ratio);
            bin += bins;
        }
    }
}
