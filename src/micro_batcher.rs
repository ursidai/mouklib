//! [`MicroBatcher`]: groups items into batches per key and decides when each batch should go.
//!
//! Handling a batch has a fixed cost (a system call, an `fsync`, a request, a transaction), so it
//! pays to let items wait for company. The usual rule is a fixed delay, often called *linger*. It
//! suits one arrival rate: with fewer items they wait for nothing, with more they wait longer than
//! needed.
//!
//! This batcher has no delay to tune. It gets the cost of a flush in terms of waiting, and keeps the
//! total of flush costs and waiting low. It learns from past arrivals when waiting pays, and has a
//! guarantee for the case that the future is nothing like the past: the total is **at most 2.125
//! times that of the best schedule made with knowledge of all future arrivals**, plus four flushes
//! and about one tick per item, if batches are taken when they are due. No deterministic rule can promise less than twice.
//!
//! # How It Works
//! - **The classical rule** sends a batch when its items have together waited as much as a flush
//!   costs. It is the rule of Dooly, Goldman and Scott for acknowledging TCP packets (*On-line
//!   Analysis of the TCP Acknowledgment Delay Problem*, JACM 2001) and costs at most twice the
//!   optimum. Take the time from one flush to the next. If the best schedule flushes in it, it pays for
//!   a flush. If not, the items that arrived are still waiting at the end, which costs it as much as a
//!   flush, or else the batch went because of a limit of the [`Policy`], which would have forced the
//!   best schedule to flush as well. The rule pays for one flush, and for waiting worth at most another.
//! - **The prediction** is a histogram of the gaps that followed earlier arrivals with a similar average
//!   gap. While the chance of another item is worth more than the time that the waiting items lose, the
//!   batch stays. This is close to the best schedule for random arrivals, where the classical rule is
//!   weak: a rare item goes at once instead of waiting for company that will not come.
//! - **The bank** makes the prediction safe. The batcher tracks what the classical rule would have paid
//!   up to now, and follows a prediction only if what it has saved so far, plus 1/16 of the classical
//!   cost, covers the worst that can happen. Otherwise it does what the classical rule does. So wrong
//!   predictions can cost no more than was saved before.
//!
//! # No Clock, No Threads
//! The batcher never sleeps or reads a clock. The caller passes the current tick, in any unit, and
//! asks [`next_due`](MicroBatcher::next_due) how long to sleep. It fits any event loop, async
//! runtime, or simulation, and tests need no real time.
//!
//! # Where to Use What
//! | Structure | Best For | Avoid When |
//! |---|---|---|
//! | [`MicroBatcher`] | Group commit, writes per file, shard or connection, log and metric shipping, and requests to batched services, at rates that vary by key and over time | Every item must leave at a time known in advance (use [`TimingWheel`](crate::timing_wheel::TimingWheel)) |
//! | [`TimingWheel`](crate::timing_wheel::TimingWheel) | Events with fixed due ticks | Due times change after scheduling |

use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use std::collections::VecDeque;

use crate::f14::F14ValueMap;
use crate::hash::DefaultBuildHasher;

mod learn;
use learn::Learner;

#[cfg(test)]
mod tests;

/// Share of the classical rule's cost that may go into predictions on top of what they save.
const EXTRA: f64 = 1.0 / 16.0;
/// Flushes that may go into predictions before any have saved something.
const START: f64 = 4.0;
/// Flushes per open batch that can be saved up. More would allow longer losses when arrivals change.
const BANK: f64 = 4.0;

/// When a [`MicroBatcher`] sends a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// What a flush costs, as the ticks one item would have to wait for the same harm.
    ///
    /// If you only want to keep up, start with the time that a flush takes regardless of its size.
    /// Larger values favour large batches, smaller ones short waits. At a steady rate of `r` items per
    /// tick, batches grow to about `sqrt(2 * flush_cost * r)` items. `0` sends every item at once,
    /// `u64::MAX` leaves the decision to the limits.
    pub flush_cost: u64,
    /// No item waits longer than this many ticks. `u64::MAX` for no limit.
    pub max_wait: u64,
    /// A batch goes when its weight reaches this. Items weigh 1 unless pushed with
    /// [`MicroBatcher::push_weighted`]. `u64::MAX` for no limit.
    pub max_weight: u64,
    /// Learn from past arrivals. Without it, the batcher follows the classical rule: faster, at most
    /// twice the optimum, and usually worse.
    pub learn: bool,
}

impl Policy {
    /// A policy that learns and has no limits.
    #[must_use]
    pub const fn new(flush_cost: u64) -> Self {
        Self {
            flush_cost,
            max_wait: u64::MAX,
            max_weight: u64::MAX,
            learn: true,
        }
    }

    /// Limit how long an item may wait.
    #[must_use]
    pub const fn max_wait(self, ticks: u64) -> Self {
        Self {
            max_wait: ticks,
            ..self
        }
    }

    /// Limit how heavy a batch may get before it goes.
    #[must_use]
    pub const fn max_weight(self, weight: u64) -> Self {
        Self {
            max_weight: weight,
            ..self
        }
    }

    /// Set whether to learn from past arrivals.
    #[must_use]
    pub const fn learn(self, learn: bool) -> Self {
        Self { learn, ..self }
    }

    /// Whether predictions can make a difference.
    #[inline]
    const fn learns(&self) -> bool {
        self.learn && self.flush_cost != 0 && self.flush_cost != u64::MAX
    }
}

/// Items of one key, in the order they were pushed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch<K, T> {
    pub key: K,
    pub items: Vec<T>,
    /// Sum of the weights of the items.
    pub weight: u64,
    /// Tick at which the first item was pushed.
    pub opened: u64,
}

/// Arrivals of a batch in sum.
#[derive(Clone, Copy, Debug, Default)]
struct Waiting {
    count: u64,
    weight: u64,
    first: u64,
    /// Sum over all items of the ticks from the first item to this one.
    offsets: u64,
}

impl Waiting {
    #[inline]
    fn add(&mut self, now: u64, weight: u64) {
        if self.count == 0 {
            *self = Self {
                first: now,
                ..Self::default()
            };
        }
        self.count += 1;
        self.weight = self.weight.saturating_add(weight);
        self.offsets = self.offsets.saturating_add(now - self.first);
    }

    /// The first tick at which the classical rule sends the batch, `u64::MAX` for never. Another item
    /// never makes it later: it is the average of the times at which each item alone would have waited
    /// for its share, and the new item arrives before the old average.
    #[inline]
    fn due(&self, policy: &Policy) -> u64 {
        if self.weight >= policy.max_weight {
            return self.first;
        }
        let wait = match policy.flush_cost {
            u64::MAX => u64::MAX,
            cost => cost.saturating_add(self.offsets).div_ceil(self.count),
        };
        self.first.saturating_add(wait.min(policy.max_wait))
    }

    /// What the batch costs if it goes at tick `at`: the flush and the waiting.
    #[inline]
    fn cost(&self, policy: &Policy, at: u64) -> f64 {
        let ticks = self.count as f64 * at.saturating_sub(self.first) as f64;
        policy.flush_cost as f64 + ticks - self.offsets as f64
    }
}

/// What is going on with one key.
#[derive(Clone, Debug)]
struct Slot<K, T> {
    key: K,
    items: Vec<T>,
    /// The batch that is collecting. Empty if `items` is.
    open: Waiting,
    /// The batch that the classical rule would be collecting, empty if none. While there is one, the
    /// slot stays, even without items.
    classical: Waiting,
    classical_due: u64,
    /// Tells the classical batches of all slots apart.
    serial: u64,
    /// Whether the classical batch contains all items of the open one, and so will pay at least as much
    /// as the open one if they go together.
    covered: bool,
    /// Set aside for what the open batch will cost beyond what the classical batch will have paid by then.
    reserved: f64,
    /// Lowest and highest context of the items in the open batch for the prediction.
    contexts: (usize, usize),
}

impl<K, T> Slot<K, T> {
    /// What the bank gets when the classical batch goes.
    #[inline]
    fn income(&self, policy: &Policy) -> f64 {
        (1.0 + EXTRA) * self.classical.cost(policy, self.classical_due)
    }
}

/// Groups items into batches per key and says when each is due. See the [module docs](self).
///
/// Pushing an item takes constant time in practice, taking a batch $O(\log n)$ for `n` open ones.
///
/// # Example
/// ```
/// use mouklib::micro_batcher::{MicroBatcher, Policy};
///
/// // Ticks are microseconds here. A flush costs as much as one item waiting for 1 ms.
/// let mut batcher = MicroBatcher::new(Policy::new(1_000).max_wait(5_000).max_weight(64));
///
/// assert!(batcher.push(0, "disk-a", "x").is_none());
/// assert_eq!(batcher.next_due(), Some(1_000));
///
/// // More items bring the flush forward: 600 us + 400 us of waiting at tick 600.
/// assert!(batcher.push(200, "disk-a", "y").is_none());
/// assert_eq!(batcher.next_due(), Some(600));
///
/// // An event loop sleeps until `next_due` or the next item, then takes what is due.
/// let batch = batcher.pop_due(600).unwrap();
/// assert_eq!((batch.key, batch.items), ("disk-a", vec!["x", "y"]));
/// assert_eq!(batcher.pop_due(600), None);
/// assert_eq!(batcher.next_due(), None);
///
/// // Once it has seen that items of this kind come alone, it sends them at once.
/// let mut waited = 0;
/// for i in 1..=100 {
///     let now = i * 10_000;
///     if batcher.push(now, "disk-b", "z").is_none() {
///         let due = batcher.next_due().unwrap();
///         waited += due - now;
///         batcher.pop_due(due);
///     }
/// }
/// assert!(waited <= 10 * 1_000);
/// ```
#[derive(Clone, Debug)]
pub struct MicroBatcher<K, T> {
    policy: Policy,
    now: u64,
    items: usize,
    index: F14ValueMap<K, u32>,
    slots: Vec<Option<Slot<K, T>>>,
    free: Vec<u32>,
    due: DueQueue,
    /// Empty buffers for new batches.
    spare: Vec<Vec<T>>,

    learner: Learner,
    /// Ticks saved against the classical rule and not set aside.
    bank: f64,
    #[cfg(test)]
    lent: f64,
    /// When to settle each classical batch at the latest, with its slot and serial number, in order.
    settle: VecDeque<(u64, u32, u64)>,
    serial: u64,
}

impl<K: Hash + Eq + Clone, T> MicroBatcher<K, T> {
    /// Create an empty batcher.
    #[must_use]
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            now: 0,
            items: 0,
            index: F14ValueMap::new(),
            slots: Vec::new(),
            free: Vec::new(),
            due: DueQueue::default(),
            spare: Vec::new(),
            learner: Learner::new(policy.flush_cost),
            bank: START * policy.flush_cost as f64,
            #[cfg(test)]
            lent: 0.0,
            settle: VecDeque::new(),
            serial: 0,
        }
    }

    /// Add an item at tick `now`. Returns the batch of `key` if it is due with this item.
    ///
    /// Ticks should not decrease between calls. A smaller one counts as the largest seen so far.
    #[inline]
    pub fn push(&mut self, now: u64, key: K, item: T) -> Option<Batch<K, T>> {
        self.push_weighted(now, key, item, 1)
    }

    /// [`push`](Self::push) for an item with a weight other than 1, such as its size in bytes. The
    /// weight counts towards [`Policy::max_weight`] only.
    pub fn push_weighted(&mut self, now: u64, key: K, item: T, weight: u64) -> Option<Batch<K, T>> {
        self.advance(now);
        let now = self.now;
        let hash = if self.policy.learns() {
            DefaultBuildHasher::default().hash_one(&key)
        } else {
            0
        };
        let id = match self.index.get(&key) {
            Some(&id) => id,
            None => self.occupy(key),
        };
        self.items += 1;

        let slot = self.slots[id as usize]
            .as_mut()
            .expect("indexed slots are in use");
        slot.items.push(item);
        let due = if slot.items.len() > 1 && self.due.get(id) <= now {
            // The caller has not asked for it in time. It goes along.
            slot.open.weight = slot.open.weight.saturating_add(weight);
            if self.policy.learns() {
                self.learner.arrival(hash, now);
            }
            let at = self.due.get(id);
            return Some(self.take(id, at));
        } else if self.policy.learns() {
            self.schedule(id, hash, weight)
        } else {
            slot.open.add(now, weight);
            slot.open.due(&self.policy)
        };
        self.due.set(id, due);
        if due <= now {
            return Some(self.take(id, now));
        }
        None
    }

    /// Add an arrival to the open and the classical batch of a slot, and decide when to go.
    #[inline]
    fn schedule(&mut self, id: u32, hash: u64, weight: u64) -> u64 {
        let now = self.now;
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        if slot.classical.count > 0 && slot.classical_due <= now {
            self.settle(id, self.due.get(id));
        }
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        slot.covered |= slot.open.count == 0;
        if slot.classical.count == 0 {
            slot.covered = slot.open.count == 0;
            slot.serial = self.serial;
            self.serial += 1;
            let latest = self.policy.flush_cost.min(self.policy.max_wait);
            self.settle
                .push_back((now.saturating_add(latest), id, slot.serial));
        }
        slot.classical.add(now, weight);
        slot.classical_due = slot.classical.due(&self.policy).max(now);
        slot.open.add(now, weight);
        let context = self.learner.arrival(hash, now);
        slot.contexts = match (slot.open.count, slot.contexts) {
            (1, _) => (context, context),
            (_, (low, high)) => (low.min(context), high.max(context)),
        };

        // What was set aside is enough to go now, in any case.
        self.bank += core::mem::take(&mut slot.reserved);
        if slot.open.weight >= self.policy.max_weight {
            return now;
        }
        if let Some(wait) = self.learner.wait(context, slot.open.count) {
            let limit = slot.open.first.saturating_add(self.policy.max_wait);
            let mut at = now.saturating_add(wait).min(limit).max(now);
            let mut cost = slot.open.cost(&self.policy, at);
            let mut earliest = now;
            if slot.covered && at >= slot.classical_due {
                // The classical batch will have paid by then.
                cost -= slot.income(&self.policy);
                earliest = slot.classical_due;
            }
            if cost > self.bank {
                // Wait for as long as the bank allows. The next item probably comes sooner.
                let excess = ((cost - self.bank) / slot.open.count as f64).ceil();
                let shorter = at.saturating_sub(excess as u64);
                if shorter >= earliest {
                    at = shorter;
                    cost -= excess * slot.open.count as f64;
                }
            }
            if cost <= self.bank {
                slot.reserved = cost.max(0.0);
                self.bank -= slot.reserved;
                return at;
            }
        }
        if slot.covered {
            slot.classical_due
        } else {
            now
        }
    }

    /// The classical batch of a slot has gone. Bank what it cost. The open one goes at tick `at`.
    fn settle(&mut self, id: u32, at: u64) {
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        self.bank += slot.income(&self.policy);
        slot.classical = Waiting::default();
        if slot.open.count > 0 && slot.covered {
            // Now the open batch has to stand on its own.
            let cost = slot.open.cost(&self.policy, at);
            let more = cost - core::mem::replace(&mut slot.reserved, cost);
            self.pay(more);
        }
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        slot.covered = false;
        let limit = BANK * self.policy.flush_cost as f64 * (1 + self.index.len()) as f64;
        self.bank = self.bank.min(limit);
    }

    /// Take ticks out of the bank.
    #[inline]
    fn pay(&mut self, ticks: f64) {
        self.bank -= ticks;
        // The bank never lends. Only rounding and a new policy can bring it below zero.
        if self.bank < 0.0 {
            #[cfg(test)]
            {
                self.lent -= self.bank;
            }
            self.bank = 0.0;
        }
    }

    /// Set the time, and settle all classical batches that must have gone.
    #[inline]
    fn advance(&mut self, now: u64) {
        self.now = self.now.max(now);
        while let Some(&(latest, id, serial)) = self.settle.front()
            && latest <= self.now
        {
            self.settle.pop_front();
            let Some(slot) = &self.slots[id as usize] else {
                continue;
            };
            if slot.classical.count == 0 || slot.serial != serial {
                continue;
            }
            if slot.classical_due > self.now {
                // Only after a change of the policy.
                self.settle.push_back((slot.classical_due, id, serial));
                break;
            }
            self.settle(id, self.due.get(id));
            self.vacate(id);
        }
    }

    fn occupy(&mut self, key: K) -> u32 {
        let id = self.free.pop().unwrap_or_else(|| {
            self.slots.push(None);
            self.learner.reserve(self.slots.len());
            u32::try_from(self.slots.len() - 1).expect("fewer than 2^32 keys at a time")
        });
        self.index.insert(key.clone(), id);
        self.slots[id as usize] = Some(Slot {
            key,
            items: self.spare.pop().unwrap_or_default(),
            open: Waiting::default(),
            classical: Waiting::default(),
            classical_due: 0,
            serial: 0,
            covered: false,
            reserved: 0.0,
            contexts: (0, 0),
        });
        id
    }

    /// Free a slot if nothing is going on with its key.
    fn vacate(&mut self, id: u32) {
        let slot = &mut self.slots[id as usize];
        if let Some(slot) = slot.take_if(|s| s.items.is_empty() && s.classical.count == 0) {
            self.index.remove(&slot.key);
            self.free.push(id);
            self.recycle(slot.items);
        }
    }

    /// Take the open batch out of a slot as it goes at tick `at`.
    fn take(&mut self, id: u32, at: u64) -> Batch<K, T> {
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        self.items -= slot.items.len();
        if slot.classical.count > 0 && slot.classical_due <= at {
            self.settle(id, at);
        }
        self.due.remove(id);
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        let open = core::mem::take(&mut slot.open);
        if self.policy.learns() {
            let cost = open.cost(&self.policy, at);
            self.learner.gone(slot.contexts, open.count, cost);
            let more = cost - core::mem::take(&mut slot.reserved);
            self.pay(more);
        }
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        if slot.classical.count > 0 {
            let items = core::mem::replace(&mut slot.items, self.spare.pop().unwrap_or_default());
            return Batch {
                key: slot.key.clone(),
                items,
                weight: open.weight,
                opened: open.first,
            };
        }
        let slot = self.slots[id as usize].take().expect("slot is in use");
        self.index.remove(&slot.key);
        self.free.push(id);
        Batch {
            key: slot.key,
            items: slot.items,
            weight: open.weight,
            opened: open.first,
        }
    }

    /// The tick at which the next batch is due, or `None` if nothing is waiting for a time to come.
    /// Another item may change it.
    #[inline]
    #[must_use]
    pub fn next_due(&self) -> Option<u64> {
        self.due
            .first()
            .map(|(due, _)| due)
            .filter(|&due| due != u64::MAX)
    }

    /// Take the batch that has been due longest at tick `now`. Call it until it returns `None`.
    #[inline]
    pub fn pop_due(&mut self, now: u64) -> Option<Batch<K, T>> {
        self.advance(now);
        let (due, id) = self.due.first()?;
        (due <= self.now && due != u64::MAX).then(|| self.take(id, due))
    }

    /// Take the batch that is due next, however long that is. For a consumer that has nothing else to
    /// do, and to drain the batcher at the end.
    #[inline]
    pub fn pop_next(&mut self) -> Option<Batch<K, T>> {
        let (_, id) = self.due.first()?;
        Some(self.take_early(id))
    }

    /// Take the batch of `key`, however long it has waited.
    pub fn flush<Q>(&mut self, key: &Q) -> Option<Batch<K, T>>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &id = self.index.get(key)?;
        let waiting = self.slots[id as usize]
            .as_ref()
            .is_some_and(|slot| !slot.items.is_empty());
        waiting.then(|| self.take_early(id))
    }

    /// Take a batch at the caller's request, which every other schedule has to follow too.
    fn take_early(&mut self, id: u32) -> Batch<K, T> {
        let slot = self.slots[id as usize].as_mut().expect("slot is in use");
        slot.classical_due = slot.classical_due.min(self.now);
        self.take(id, self.due.get(id).min(self.now))
    }

    /// Hand back the buffer of a batch, so that a later one does not have to allocate.
    pub fn recycle(&mut self, mut items: Vec<T>) {
        items.clear();
        // No more than could ever be needed at the largest number of keys so far.
        if items.capacity() > 0 && self.spare.len() < self.slots.len() {
            self.spare.push(items);
        }
    }

    /// Change the policy, for example as measured flush costs change. Batches that are already open
    /// follow it from their next item on. The guarantee starts anew.
    pub fn set_policy(&mut self, policy: Policy) {
        if policy.flush_cost != self.policy.flush_cost {
            self.learner.set_cost(policy.flush_cost);
        }
        self.policy = policy;
    }

    /// The current policy.
    #[must_use]
    pub const fn policy(&self) -> Policy {
        self.policy
    }

    /// The items waiting under `key`.
    #[must_use]
    pub fn get<Q>(&self, key: &Q) -> Option<&[T]>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        let &id = self.index.get(key)?;
        let slot = self.slots[id as usize].as_ref()?;
        (!slot.items.is_empty()).then_some(&slot.items[..])
    }

    /// Number of waiting items.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.items
    }

    /// Whether no items are waiting.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.items == 0
    }

    /// Number of open batches, which is the number of keys with waiting items.
    #[must_use]
    pub const fn batches(&self) -> usize {
        self.due.heap.len()
    }
}

/// 4-ary min-heap of due ticks and slots that knows the place of each slot.
///
/// A new batch is due after nearly all others, so it stays near the end, and each further item moves
/// it by a small part of the depth. That is why pushing takes constant time in practice.
#[derive(Clone, Debug, Default)]
struct DueQueue {
    heap: Vec<(u64, u32)>,
    /// `NOWHERE` for slots that are not in the heap.
    places: Vec<u32>,
}

const NOWHERE: u32 = u32::MAX;

impl DueQueue {
    #[inline]
    fn first(&self) -> Option<(u64, u32)> {
        self.heap.first().copied()
    }

    /// When a slot is due, `u64::MAX` if it is not in the heap.
    #[inline]
    fn get(&self, id: u32) -> u64 {
        let place = self.places.get(id as usize).copied().unwrap_or(NOWHERE);
        self.heap
            .get(place as usize)
            .map_or(u64::MAX, |entry| entry.0)
    }

    #[inline]
    fn set(&mut self, id: u32, due: u64) {
        if self.places.len() <= id as usize {
            self.places.resize(id as usize + 1, NOWHERE);
        }
        let mut place = self.places[id as usize];
        if place == NOWHERE {
            place = self.heap.len() as u32;
            self.heap.push((due, id));
        }
        self.put(place as usize, (due, id));
    }

    fn remove(&mut self, id: u32) {
        let place = core::mem::replace(&mut self.places[id as usize], NOWHERE) as usize;
        let Some(last) = self.heap.pop() else { return };
        if place < self.heap.len() {
            self.put(place, last);
        }
    }

    /// Put `entry` into the heap in place of the one at `at`.
    #[inline]
    fn put(&mut self, mut at: usize, entry: (u64, u32)) {
        while at > 0 && entry < self.heap[(at - 1) / 4] {
            let parent = (at - 1) / 4;
            self.write(at, self.heap[parent]);
            at = parent;
        }
        while let Some(children) = self.heap.get(4 * at + 1..) {
            let children = &children[..children.len().min(4)];
            let Some((i, &child)) = children.iter().enumerate().min_by_key(|(_, c)| **c) else {
                break;
            };
            if entry <= child {
                break;
            }
            self.write(at, child);
            at = 4 * at + 1 + i;
        }
        self.write(at, entry);
    }

    #[inline]
    fn write(&mut self, at: usize, entry: (u64, u32)) {
        self.heap[at] = entry;
        self.places[entry.1 as usize] = at as u32;
    }
}
