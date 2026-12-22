//! `MicroBatcher`: how good its schedules are against fixed delays and the optimum, and how fast it
//! is against the usual ways to keep one timer per key.

use crate::Rng;
use hashbrown::HashMap;
use mouklib::micro_batcher::{Batch, MicroBatcher, Policy};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};
use tokio_util::time::{DelayQueue, delay_queue::Key};

/// Arrival ticks and keys.
type Trace = Vec<(u64, u64)>;

/// Cost of a flush in the quality comparison, in ticks of one item waiting.
const COST: u64 = 1_000;

/// Flush costs plus waiting when `policy` handles the trace.
fn cost(trace: &Trace, policy: Policy) -> f64 {
    let mut total = 0;
    let mut pay = |at: u64, batch: Batch<u64, u64>| {
        total += COST + batch.items.iter().map(|a| at - a).sum::<u64>();
    };
    let mut batcher = MicroBatcher::new(policy);
    for &(at, key) in trace {
        while let Some(due) = batcher.next_due().filter(|&due| due <= at) {
            pay(due, batcher.pop_due(due).unwrap());
        }
        if let Some(batch) = batcher.push(at, key, at) {
            pay(at, batch);
        }
    }
    while let Some(due) = batcher.next_due() {
        pay(due, batcher.pop_due(due).unwrap());
    }
    total as f64
}

/// Cost of the best schedule that knows the whole trace, by dynamic programming.
fn optimum(trace: &Trace) -> f64 {
    let mut keys: HashMap<u64, Vec<u64>> = HashMap::new();
    for &(at, key) in trace {
        keys.entry(key).or_default().push(at);
    }
    let of_key = |arrivals: Vec<u64>| {
        let mut best = vec![0u64];
        for end in 1..=arrivals.len() {
            let at = arrivals[end - 1];
            let (mut cost, mut waited) = (u64::MAX, 0);
            for start in (0..end).rev() {
                waited += at - arrivals[start];
                // It never pays to let items wait for longer than a flush of their own costs.
                if waited > COST && start + 1 < end {
                    break;
                }
                cost = cost.min(best[start] + COST + waited);
            }
            best.push(cost);
        }
        best[arrivals.len()]
    };
    keys.into_values().map(of_key).sum::<u64>() as f64
}

fn quality() {
    let mut rng = Rng(8);
    // Exponential gaps make a Poisson process.
    let mut gap = |mean: f64| {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        (-mean * (1.0 - u).ln()).round() as u64
    };
    let mut steady = |mean: f64| {
        let mut at = 0;
        let arrivals = (0..100_000).map(|_| {
            at += gap(mean);
            (at, 0)
        });
        arrivals.collect::<Trace>()
    };
    let steady = [10.0, 100.0, 1_000.0, 10_000.0].map(&mut steady);
    let mut at = 0;
    let bursts: Trace = (0..100_000)
        .map(|i| {
            at += if i % 50 == 0 { gap(5_000.0) } else { gap(5.0) };
            (at, 0)
        })
        .collect();
    let mut at = 0;
    let short: Trace = (0..100_000)
        .map(|_| {
            at += if gap(1.0e6) < 223_144 {
                gap(5_000.0)
            } else {
                gap(20.0)
            };
            (at, 0)
        })
        .collect();
    // The adversary of the classical rule: an item always comes just after the last one has gone.
    let after: Trace = (0..100_000).map(|i| (i * (COST + 1), 0)).collect();
    // Key `k` gets a share of the items proportional to 1/k.
    let mut at = 0;
    let keys: Trace = (0..300_000)
        .map(|_| {
            at += gap(2.0);
            (
                at,
                (gap(1.0e6) as f64 / 1.0e6 * 6.9).exp().min(1e9) as u64 % 1_000,
            )
        })
        .collect();

    println!("\n## batch: flush cost and waiting of all items, relative to the optimum\n");
    println!(
        "| arrivals | `MicroBatcher` | without learning | delay 100 | delay 500 | best fixed delay |"
    );
    println!("|---|---:|---:|---:|---:|---:|");
    let names = [
        "steady, every 10",
        "steady, every 100",
        "steady, every 1,000",
        "steady, every 10,000",
        "bursts of 50",
        "bursts of 5 on average",
        "every 1,001 exactly",
        "1,000 keys, skewed",
    ];
    for (name, trace) in names
        .into_iter()
        .zip(steady.iter().chain([&bursts, &short, &after, &keys]))
    {
        let best = optimum(trace);
        let fixed = |delay| cost(trace, Policy::new(u64::MAX).max_wait(delay)) / best;
        let (ratio, delay) = (0..32)
            .map(|i| (10.0 * 1.25f64.powi(i)) as u64)
            .chain([0])
            .map(|delay| (fixed(delay), delay))
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap();
        println!(
            "| {name} | {:.2} | {:.2} | {:.2} | {:.2} | {ratio:.2} (at {delay}) |",
            cost(trace, Policy::new(COST)) / best,
            cost(trace, Policy::new(COST).learn(false)) / best,
            fixed(100),
            fixed(500),
        );
    }
}

/// Keys, flush cost, and the keys of all items. 64 items arrive per tick.
struct Load {
    cost: u64,
    items: Vec<u64>,
}

const PER_TICK: usize = 64;

/// Number of batches, and a checksum of when each went with how many items.
#[derive(Default, Debug, PartialEq)]
struct Outcome(u64, u64);

impl Outcome {
    fn add(&mut self, tick: u64, items: &[u64]) {
        self.0 += 1;
        self.1 = self.1.wrapping_add((tick + 1) * items.iter().sum::<u64>());
    }
}

/// The state of a batch in the contestants, and its due tick by the same rule.
#[derive(Default)]
struct Open {
    items: Vec<u64>,
    first: u64,
    offsets: u64,
    due: u64,
}

impl Open {
    fn push(&mut self, tick: u64, item: u64, cost: u64) {
        if self.items.is_empty() {
            self.first = tick;
        }
        self.offsets += tick - self.first;
        self.items.push(item);
        self.due = self.first + (cost + self.offsets).div_ceil(self.items.len() as u64);
    }
}

fn ours(load: &Load, learn: bool) -> Outcome {
    let mut out = Outcome::default();
    let mut batcher = MicroBatcher::new(Policy::new(load.cost).learn(learn));
    for (tick, keys) in (0..).zip(load.items.chunks(PER_TICK)) {
        while let Some(batch) = batcher.pop_due(tick) {
            out.add(tick, &batch.items);
            batcher.recycle(batch.items);
        }
        for &key in keys {
            if let Some(batch) = batcher.push(tick, key, key) {
                out.add(tick, &batch.items);
                batcher.recycle(batch.items);
            }
        }
    }
    out
}

/// A map, and a sorted set of due ticks.
fn btree(load: &Load) -> Outcome {
    let mut out = Outcome::default();
    let mut map: HashMap<u64, Open> = HashMap::new();
    let mut due: BTreeSet<(u64, u64)> = BTreeSet::new();
    for (tick, keys) in (0..).zip(load.items.chunks(PER_TICK)) {
        while let Some(&(at, key)) = due.first()
            && at <= tick
        {
            due.pop_first();
            out.add(tick, &map.remove(&key).unwrap().items);
        }
        for &key in keys {
            let open = map.entry(key).or_default();
            let old = open.due;
            open.push(tick, key, load.cost);
            if open.due != old {
                due.remove(&(old, key));
                due.insert((open.due, key));
            }
            if open.due <= tick {
                due.remove(&(open.due, key));
                out.add(tick, &map.remove(&key).unwrap().items);
            }
        }
    }
    out
}

/// A map, and a heap that keeps outdated entries until they come up.
fn lazy_heap(load: &Load) -> Outcome {
    let mut out = Outcome::default();
    let mut map: HashMap<u64, Open> = HashMap::new();
    let mut due: BinaryHeap<Reverse<(u64, u64)>> = BinaryHeap::new();
    for (tick, keys) in (0..).zip(load.items.chunks(PER_TICK)) {
        while let Some(&Reverse((at, key))) = due.peek()
            && at <= tick
        {
            due.pop();
            if map.get(&key).is_some_and(|open| open.due == at) {
                out.add(tick, &map.remove(&key).unwrap().items);
            }
        }
        for &key in keys {
            let open = map.entry(key).or_default();
            let old = open.due;
            open.push(tick, key, load.cost);
            if open.due <= tick {
                out.add(tick, &map.remove(&key).unwrap().items);
            } else if open.due != old {
                due.push(Reverse((open.due, key)));
            }
        }
    }
    out
}

/// A map, and tokio's timing wheel with one resettable entry per key. A tick is 1 ms, its resolution.
fn delay_queue(load: &Load) -> Outcome {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .start_paused(true)
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut out = Outcome::default();
        let mut map: HashMap<u64, (Open, Option<Key>)> = HashMap::new();
        let mut queue: DelayQueue<u64> = DelayQueue::new();
        let start = tokio::time::Instant::now();
        let mut cx = Context::from_waker(Waker::noop());
        for (tick, keys) in (0..).zip(load.items.chunks(PER_TICK)) {
            if tick > 0 {
                tokio::time::advance(Duration::from_millis(1)).await;
            }
            while let Poll::Ready(Some(expired)) = queue.poll_expired(&mut cx) {
                out.add(tick, &map.remove(expired.get_ref()).unwrap().0.items);
            }
            for &key in keys {
                let (open, timer) = map.entry(key).or_default();
                let old = open.due;
                open.push(tick, key, load.cost);
                let at = start + Duration::from_millis(open.due);
                if open.due <= tick {
                    if let Some(timer) = timer {
                        queue.remove(timer);
                    }
                    out.add(tick, &map.remove(&key).unwrap().0.items);
                } else if let Some(timer) = timer {
                    if open.due != old {
                        queue.reset_at(timer, at);
                    }
                } else {
                    *timer = Some(queue.insert_at(key, at));
                }
            }
        }
        out
    })
}

fn speed() {
    const ITEMS: usize = 4_000_000;
    let mut rng = Rng(9);
    println!("\n## batch: time per item. All but the learning one make the same batches\n");
    println!(
        "| keys | items per batch | learning | `MicroBatcher` without learning | map + `BTreeSet` | map + lazy `BinaryHeap` | map + tokio `DelayQueue` |"
    );
    println!("|---:|---:|---:|---:|---:|---:|---:|");
    for (keys, cost) in [
        (100, 200),
        (10_000, 200),
        (10_000, 20_000),
        (1_000_000, 200_000),
    ] {
        let items = (0..ITEMS).map(|_| rng.below(keys)).collect();
        let load = Load { cost, items };
        let time = |f: fn(&Load) -> Outcome| {
            let runs = (0..3).map(|_| {
                let t = Instant::now();
                let out = f(&load);
                (t.elapsed().as_nanos() as f64 / ITEMS as f64, out)
            });
            runs.min_by(|a, b| a.0.total_cmp(&b.0)).unwrap()
        };
        let [a, b, c, d] = [
            |load: &Load| ours(load, false),
            btree,
            lazy_heap,
            delay_queue,
        ]
        .map(time);
        let learning = time(|load| ours(load, true));
        assert_eq!(a.1, b.1);
        assert_eq!(a.1, c.1);
        assert_eq!(a.1, d.1);
        println!(
            "| {keys} | {:.1} | {:.1} ns ({:.1} per batch) | {:.1} ns | {:.1} ns | {:.1} ns | {:.1} ns |",
            ITEMS as f64 / a.1.0 as f64,
            learning.0,
            ITEMS as f64 / learning.1.0 as f64,
            a.0,
            b.0,
            c.0,
            d.0
        );
    }
}

pub fn run() {
    quality();
    speed();
}
