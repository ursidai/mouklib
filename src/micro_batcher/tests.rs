use super::*;
use std::collections::BTreeMap;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        crate::hash::mix64(self.0) % n
    }
}

/// The cheapest schedule for one key that keeps the limits, by dynamic programming. An optimal
/// flush always coincides with an arrival.
fn optimum(arrivals: &[(u64, u64)], policy: &Policy) -> u64 {
    let mut best = vec![0u64];
    for end in 1..=arrivals.len() {
        let at = arrivals[end - 1].0;
        let (mut cost, mut waited, mut weight) = (u64::MAX, 0, 0);
        for start in (0..end).rev() {
            waited += at - arrivals[start].0;
            if start + 1 < end {
                weight += arrivals[start].1;
            }
            if at - arrivals[start].0 > policy.max_wait || weight >= policy.max_weight {
                break;
            }
            cost = cost.min(best[start] + policy.flush_cost + waited);
        }
        best.push(cost);
    }
    best[arrivals.len()]
}

/// Feed one key and return the total of flush costs and waiting.
fn run(arrivals: &[(u64, u64)], policy: Policy) -> u64 {
    let mut b = MicroBatcher::new(policy);
    let mut total = 0;
    let mut pay = |at: u64, batch: Batch<(), u64>| {
        assert!(at - batch.opened <= policy.max_wait);
        total += policy.flush_cost + batch.items.iter().map(|a| at - a).sum::<u64>();
    };
    for &(at, weight) in arrivals {
        while let Some(due) = b.next_due().filter(|&due| due <= at) {
            pay(due, b.pop_due(due).expect("next_due is exact"));
        }
        if let Some(batch) = b.push_weighted(at, (), at, weight) {
            pay(at, batch);
        }
    }
    if let Some(due) = b.next_due() {
        pay(due, b.pop_due(due).unwrap());
    }
    assert!(b.is_empty());
    total
}

/// Arrivals with gaps of changing size, and weights from 1 to 4.
fn arrivals(rng: &mut Rng, cost: u64, count: u64) -> Vec<(u64, u64)> {
    let gaps = [2, cost / 5 + 1, cost * 3, cost * 30];
    let (mut at, mut kind, mut stay) = (0, 0, 1);
    let mut next = || {
        if rng.below(stay) == 0 {
            (kind, stay) = (rng.below(4) as usize, 1 + rng.below(200));
        }
        at += rng.below(gaps[kind]);
        (at, 1 + rng.below(4))
    };
    (0..count).map(|_| next()).collect()
}

fn policy(rng: &mut Rng, cost: u64) -> Policy {
    let mut policy = Policy::new(cost);
    if rng.below(2) == 0 {
        policy = policy.max_wait(rng.below(cost.saturating_mul(2).max(1)));
    }
    if rng.below(2) == 0 {
        policy = policy.max_weight(1 + rng.below(30));
    }
    policy
}

#[test]
fn the_classical_rule_costs_at_most_twice_the_optimum() {
    let mut rng = Rng(1);
    let mut worst = 0.0f64;
    for round in 0..3_000 {
        let policy = policy(&mut rng, [10, 1_000, 100_000][round % 3]).learn(false);
        let count = 1 + rng.below(150);
        let arrivals = arrivals(&mut rng, policy.flush_cost, count);
        let (cost, best) = (run(&arrivals, policy), optimum(&arrivals, &policy));
        assert!(cost >= best);
        assert!(cost <= 2 * best + count, "{cost} {best} {policy:?}");
        worst = worst.max(cost as f64 / best as f64);
    }
    assert!(worst > 1.8, "the inputs are too easy: {worst}");

    // The bound is tight: the next item always comes just after the last one has gone.
    let arrivals: Vec<_> = (0..100).map(|i| (i * 1_001, 1)).collect();
    assert_eq!(run(&arrivals, Policy::new(1_000).learn(false)), 200_000);
}

#[test]
fn learning_keeps_the_guarantee() {
    let bound = |best: u64, cost: u64, items: u64| best * 17 / 8 + 4 * cost + 2 * items;
    let mut rng = Rng(3);
    for round in 0..3_000 {
        let policy = policy(&mut rng, [10, 1_000, 100_000][round % 3]);
        let count = 1 + rng.below(600);
        let arrivals = arrivals(&mut rng, policy.flush_cost, count);
        let (cost, best) = (run(&arrivals, policy), optimum(&arrivals, &policy));
        assert!(cost >= best);
        assert!(
            cost <= bound(best, policy.flush_cost, count),
            "{cost} {best} {policy:?}"
        );
    }

    // An opponent that sees every decision: if an item goes at once, more follow, if it waits, none
    // does. After a while in which it does the opposite, to build up trust and savings.
    for honest in [0, 50, 2_000] {
        let policy = Policy::new(1_000);
        let mut b = MicroBatcher::new(policy);
        let (mut now, mut arrivals, mut total) = (0, Vec::new(), 0);
        for i in 0..6_000 {
            arrivals.push((now, 1));
            let went = b.push(now, (), now);
            let fair = i < honest || i > 4_000;
            now += if went.is_some() != fair { 1 } else { 5_000 };
            let due = b.next_due();
            if let Some(due) = due.filter(|&due| due < now) {
                now = if fair { now } else { due + 1 };
            }
            let popped = b.pop_due(now).map(|batch| (due.unwrap(), batch));
            for (at, batch) in went
                .map(|batch| (arrivals[i].0, batch))
                .into_iter()
                .chain(popped)
            {
                total += 1_000 + batch.items.iter().map(|a| at - a).sum::<u64>();
            }
        }
        total += b.pop_next().map_or(0, |b| 2_000 * b.items.len() as u64);
        let best = optimum(&arrivals, &policy);
        assert!(
            total <= bound(best, 1_000, 6_000),
            "{honest}: {total} {best}"
        );
    }
}

/// Random arrivals of many keys at rates from hot to rare: far better than the classical rule, also
/// than the best fixed delay, and with the guarantee over all keys together.
#[test]
fn learning_pays() {
    let mut rng = Rng(4);
    let mut unit = move || (rng.below(1 << 53) as f64 + 1.0) / (1u64 << 53) as f64;
    let mut now = 0.0;
    let arrivals: Vec<(u64, u64)> = (0..200_000)
        .map(|_| {
            now -= 2.0 * unit().ln();
            (now as u64, (unit() * 1e4f64.ln()).exp() as u64)
        })
        .collect();
    let total = |policy: Policy| {
        let mut b = MicroBatcher::new(policy);
        let mut total = 0;
        let mut pay = |at: u64, batch: Batch<u64, u64>| {
            total += 1_000 + batch.items.iter().map(|a| at - a).sum::<u64>();
        };
        for &(at, key) in &arrivals {
            while let Some(due) = b.next_due().filter(|&due| due <= at) {
                pay(due, b.pop_due(due).unwrap());
            }
            if let Some(batch) = b.push(at, key, at) {
                pay(at, batch);
            }
        }
        while let Some(due) = b.next_due() {
            pay(due, b.pop_due(due).unwrap());
        }
        total as f64
    };
    let mut keys: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
    for &(at, key) in &arrivals {
        keys.entry(key).or_default().push((at, 1));
    }
    let policy = Policy::new(1_000);
    let best = keys.values().map(|a| optimum(a, &policy)).sum::<u64>() as f64;
    let (learned, classical) = (total(policy) / best, total(policy.learn(false)) / best);
    let delays = [0, 50, 100, 150, 200, 300].map(|d| total(Policy::new(u64::MAX).max_wait(d)));
    // Without a flush cost the policy only knows the delay, but `total` counts flushes as before.
    let fixed = delays.into_iter().fold(f64::MAX, f64::min) / best;
    assert!(learned < 1.2, "{learned}");
    assert!(classical > 1.6 && fixed > 1.2, "{classical} {fixed}");
}

#[test]
fn many_keys_match_a_model() {
    /// Arrival, number and weight of the items of a key, and when they are due.
    type Expected = (Vec<(u64, u64)>, u64, u128);
    let mut rng = Rng(2);
    for round in 0..60 {
        let mut policy = Policy::new([0, 50, 5_000, u64::MAX][round % 4]).learn(false);
        if round % 3 > 0 {
            policy = policy
                .max_wait(1 + rng.below(3_000))
                .max_weight(1 + rng.below(40));
        }
        let mut b = MicroBatcher::new(policy);
        let mut model: BTreeMap<String, Expected> = BTreeMap::new();
        let mut now = 0;
        for id in 0..4_000u64 {
            let gap = [1, 3, 200][rng.below(3) as usize];
            now += rng.below(gap);
            let due = model
                .values()
                .map(|m| m.2)
                .min()
                .filter(|&d| d < u64::MAX.into());
            assert_eq!(b.next_due().map(u128::from), due);
            let mut last = 0;
            while let Some(batch) = b.pop_due(now) {
                let (items, weight, due) = model.remove(&batch.key).unwrap();
                assert!(due <= now.into() && due >= last);
                last = due;
                assert_eq!((batch.opened, batch.weight), (items[0].0, weight));
                assert!(batch.items.iter().eq(items.iter().map(|i| &i.1)));
                if rng.below(2) == 0 {
                    b.recycle(batch.items);
                }
            }
            assert!(model.values().all(|m| m.2 > now.into()));

            let keys = 1 + rng.below(300);
            let key = rng.below(keys).to_string();
            if rng.below(20) == 0 {
                let taken = b.flush(&key[..]).map(|b| b.items.len());
                assert_eq!(taken, model.remove(&key).map(|m| m.0.len()));
            }
            let w = rng.below(3);
            let (items, weight, due) = model.entry(key.clone()).or_default();
            items.push((now, id));
            *weight += w;
            let first = items[0].0;
            let waited: u64 = items.iter().map(|i| i.0 - first).sum();
            let cost =
                (u128::from(policy.flush_cost) + u128::from(waited)).div_ceil(items.len() as u128);
            let wait = if policy.flush_cost == u64::MAX {
                u128::MAX
            } else {
                cost
            };
            *due = (wait.min(policy.max_wait.into()) + u128::from(first)).min(u64::MAX.into());
            if *weight >= policy.max_weight {
                *due = 0;
            }
            assert_eq!(
                b.push_weighted(now, key.clone(), id, w).is_some(),
                *due <= now.into()
            );
            if *due <= now.into() {
                model.remove(&key);
                assert_eq!(b.get(&key), None);
            }
            assert_eq!(b.batches(), model.len());
            assert_eq!(b.len(), model.values().map(|m| m.0.len()).sum::<usize>());
        }
        while let Some(batch) = b.pop_next() {
            assert_eq!(batch.items.len(), model.remove(&batch.key).unwrap().0.len());
        }
        assert!(model.is_empty() && b.is_empty() && b.batches() == 0);
    }
}

#[test]
fn extreme_ticks_and_policies() {
    // Time running backwards counts as standing still.
    let mut b = MicroBatcher::new(Policy::new(100));
    assert_eq!(b.push(1_000, 'a', 1), None);
    assert_eq!(b.push(10, 'a', 2), None);
    assert_eq!(b.next_due(), Some(1_050));

    // A batch that nobody collected in time goes with the next item.
    assert_eq!(b.push(9_000, 'a', 3).unwrap().items, [1, 2, 3]);

    // Nothing overflows at the end of time.
    let mut b = MicroBatcher::new(Policy::new(u64::MAX - 1).max_weight(3));
    assert_eq!(b.push_weighted(u64::MAX - 5, 'a', 1, 0), None);
    assert_eq!((b.next_due(), b.pop_due(u64::MAX - 1)), (None, None));
    assert_eq!(
        b.push_weighted(u64::MAX - 1, 'a', 1, u64::MAX)
            .unwrap()
            .weight,
        u64::MAX
    );

    // A new policy applies from the next item on, in both directions.
    let mut b = MicroBatcher::new(Policy::new(100).learn(false));
    for key in 0..50 {
        b.push(key, key, ());
    }
    b.set_policy(Policy::new(1_000).learn(false));
    assert_eq!(b.next_due(), Some(100));
    b.push(50, 0, ());
    assert_eq!(b.next_due(), Some(101));
    b.set_policy(Policy::new(0));
    assert_eq!(b.push(50, 0, ()).unwrap().items.len(), 3);
    assert_eq!(b.batches(), 49);
}

/// Whatever a learning batcher decides, no item is lost, reordered or late, and the counts are right.
#[test]
fn learning_keeps_the_books() {
    let mut rng = Rng(5);
    for round in 0..60u64 {
        let cost = [1, 50, 5_000][round as usize % 3];
        let mut policy = policy(&mut rng, cost);
        let mut b = MicroBatcher::new(policy);
        let mut model: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
        let mut now = 0;
        for id in 0..5_000 {
            let gap = [1, 3, cost][rng.below(3) as usize];
            now += rng.below(gap + 1);
            let mut taken = Vec::new();
            match rng.below(40) {
                0 => taken.extend(b.pop_next()),
                1 => taken.extend(b.flush(&rng.below(100))),
                2 if round % 2 == 0 => {
                    policy = self::policy(&mut rng, [0, 7, 900, u64::MAX / 4][id as usize % 4]);
                    policy = policy.learn(rng.below(3) > 0).max_wait(cost);
                    b.set_policy(policy);
                }
                // Not collected in time.
                3 => {}
                _ => taken.extend(core::iter::from_fn(|| b.pop_due(now))),
            }
            let keys = 1 + rng.below(100);
            let key = rng.below(keys);
            for batch in taken {
                let items = model.remove(&batch.key).unwrap();
                assert_eq!(
                    (batch.opened, batch.weight),
                    (items[0].0, items.len() as u64)
                );
                assert!(batch.items.iter().eq(items.iter().map(|i| &i.1)));
                b.recycle(batch.items);
            }
            model.entry(key).or_default().push((now, id));
            if let Some(batch) = b.push(now, key, id) {
                let items = model.remove(&key).unwrap();
                assert!(batch.items.iter().eq(items.iter().map(|i| &i.1)));
            }
            assert_eq!((b.batches(), b.is_empty()), (model.len(), model.is_empty()));
            assert_eq!(b.len(), model.values().map(Vec::len).sum::<usize>());
            assert_eq!(
                b.get(&key).map_or(0, <[u64]>::len),
                model.get(&key).map_or(0, Vec::len)
            );
            // Everything beyond the classical cost was paid for by savings.
            assert!(
                b.lent < 0.01 || round % 2 == 0,
                "{} at {id} of {round}",
                b.lent
            );
        }
        while b.pop_next().is_some() {}
        // Nothing stays behind for keys that are gone.
        b.pop_due(u64::MAX);
        assert_eq!(
            (b.index.len(), b.len(), b.batches(), b.settle.len()),
            (0, 0, 0, 0)
        );
    }
}
