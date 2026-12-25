//! Bucket placement. The builder's scratch arrays die before we allocate the records.

use super::{BuildError, MphfU64, bucket_count, extra_slots, position, reduce};
use crate::hash::mix64;

const EMPTY: u32 = u32::MAX;
const MAX_BUCKET: usize = 64;
const ATTEMPTS: u64 = 8;

impl MphfU64 {
    pub(super) fn build<T>(items: &[T], key: impl Fn(&T) -> u64) -> Result<Self, BuildError> {
        let n = items.len();
        if n == 0 {
            return Ok(Self::default());
        }
        // Offsets, bucket numbers and destinations of overflow slots are u32.
        if n > u32::MAX as usize {
            return Err(BuildError::TooManyKeys);
        }
        let mut hashes = Vec::with_capacity(n);
        for attempt in 1..=ATTEMPTS {
            let seed = mix64(attempt);
            hashes.clear();
            hashes.extend(items.iter().map(|item| mix64(key(item) ^ seed)));
            // Both XOR and mix64 are bijective. This single sort detects duplicates,
            // groups by bucket, and makes placement independent of the input order.
            hashes.sort_unstable();
            if attempt == 1 && hashes.windows(2).any(|w| w[0] == w[1]) {
                return Err(BuildError::DuplicateKey);
            }
            if let Some((pilots, remap)) = place(&hashes) {
                return Ok(Self {
                    len: n,
                    seed,
                    pilots: pilots.into(),
                    remap: remap.into(),
                });
            }
        }
        Err(BuildError::PlacementFailed)
    }
}

fn place(hashes: &[u64]) -> Option<(Vec<u8>, Vec<u32>)> {
    let n = hashes.len();
    let buckets = bucket_count(n);
    let mut offsets = Vec::with_capacity(buckets + 1);
    let mut by_size: [_; MAX_BUCKET + 1] = std::array::from_fn(|_| Vec::new());
    let mut end = 0;
    offsets.push(0u32);
    for b in 0..buckets {
        let start = end;
        while end < n && reduce(hashes[end], buckets) == b {
            end += 1;
        }
        offsets.push(end as u32);
        if end > start {
            // Retry with another seed on an exceptionally skewed partition.
            by_size.get_mut(end - start)?.push(b as u32);
        }
    }
    let members = |b: u32| {
        let i = b as usize;
        &hashes[offsets[i] as usize..offsets[i + 1] as usize]
    };
    let slots = n + extra_slots(n);
    let mut owners = vec![EMPTY; slots];
    let mut taken = vec![0u64; slots.div_ceil(64)];
    let mut pilots = vec![0; buckets];
    let mut pending = Vec::new();
    // Limit the total work per seed even on inputs that cause a cycle.
    let mut budget = buckets + 64;
    for next in by_size.into_iter().rev().flatten() {
        pending.push(next);
        let mut recent = [EMPTY; 4];
        while let Some(b) = pending.pop() {
            let keys = members(b);
            let pilot = choose(keys, &taken, &owners, &recent, &offsets)?;
            for &hash in keys {
                let target = position(hash, pilot, slots);
                let victim = owners[target];
                if victim != EMPTY {
                    // Clear the entire bucket at once. Even if it conflicts in
                    // several places, it will only be queued once.
                    budget = budget.checked_sub(1)?;
                    pending.push(victim);
                    let old = pilots[victim as usize];
                    for &other in members(victim) {
                        let i = position(other, old, slots);
                        owners[i] = EMPTY;
                        taken[i / 64] &= !(1 << (i % 64));
                    }
                }
                owners[target] = b;
                taken[target / 64] |= 1 << (target % 64);
            }
            pilots[b as usize] = pilot;
            recent.rotate_right(1);
            recent[0] = b;
        }
    }

    // Exactly n occupied slots. Each occupied overflow slot has one counterpart
    // among the unused slots in 0..n. Unoccupied overflow slots only see misses.
    let mut holes = (0..n).filter(|&i| owners[i] == EMPTY);
    let remap = owners[n..]
        .iter()
        .map(|&b| {
            if b == EMPTY {
                0
            } else {
                holes.next().unwrap() as u32
            }
        })
        .collect();
    debug_assert!(holes.next().is_none());
    Some((pilots, remap))
}

// The occupancy bitmap keeps the common case cache friendly. Only consult
// the much larger owner table when every pilot conflicts.
fn choose(
    keys: &[u64],
    taken: &[u64],
    owners: &[u32],
    recent: &[u32],
    offsets: &[u32],
) -> Option<u8> {
    let mut positions = [0usize; MAX_BUCKET];
    'free: for pilot in 0..=u8::MAX {
        for (i, &hash) in keys.iter().enumerate() {
            let slot = position(hash, pilot, owners.len());
            if taken[slot / 64] & (1 << (slot % 64)) != 0 || positions[..i].contains(&slot) {
                continue 'free;
            }
            positions[i] = slot;
        }
        return Some(pilot);
    }

    // Penalize hitting larger buckets, which are harder to reinsert. Protect
    // the last few placements so two buckets don't just evict each other.
    let mut best = None;
    let mut cost = u32::MAX;
    'pilot: for pilot in 0..=u8::MAX {
        let mut score = 0;
        for (i, &hash) in keys.iter().enumerate() {
            let slot = position(hash, pilot, owners.len());
            let owner = owners[slot];
            if owner != EMPTY {
                let j = owner as usize;
                let size = offsets[j + 1] - offsets[j];
                score += size * size;
                if score >= cost || recent.contains(&owner) {
                    continue 'pilot;
                }
            }
            if positions[..i].contains(&slot) {
                continue 'pilot;
            }
            positions[i] = slot;
        }
        cost = score;
        best = Some(pilot);
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retries_a_skewed_bucket_and_stops_on_repeat_failure() {
        // The first group overfills bucket zero on the first seed. Each
        // additional group defeats one more seed, with all keys distinct.
        let n = (MAX_BUCKET + 1) * ATTEMPTS as usize;
        let mut next = 0u64..;
        let mut keys = Vec::new();
        for attempt in 1..=ATTEMPTS {
            let seed = mix64(attempt);
            keys.extend(
                next.by_ref()
                    .filter(|&k| reduce(mix64(k ^ seed), bucket_count(n)) == 0)
                    .take(MAX_BUCKET + 1),
            );
            if attempt == 1 {
                let index = MphfU64::try_from_keys(&keys).unwrap();
                assert_ne!(index.seed, seed);
            }
        }
        assert_eq!(
            MphfU64::try_from_keys(&keys).unwrap_err(),
            BuildError::PlacementFailed
        );
    }

    #[test]
    fn v1_routing_and_damaged_remap() {
        use crate::image::{Image, ImageError, Mappable};
        // Fixed routing data, independent of future choices by the builder.
        // Slot ten maps to slot two for key six.
        let index = MphfU64 {
            len: 10,
            seed: 6_238_072_747_940_578_789,
            pilots: vec![0, 26, 11, 1].into(),
            remap: vec![2].into(),
        };
        let mut bytes = Vec::new();
        index.write_image(&mut bytes).unwrap();
        let reopened = MphfU64::from_image(&Image::copy_from(&bytes)).unwrap();
        let slots: Vec<_> = (0..10).map(|k| reopened.index(k).unwrap()).collect();
        assert_eq!(slots, [6, 3, 4, 9, 1, 8, 2, 5, 7, 0]);

        bytes[128..132].fill(0xff);
        let damaged = Image::copy_from(&bytes);
        assert_eq!(damaged.verify(), Err(ImageError::ChecksumMismatch));
        let loaded = MphfU64::from_image(&damaged).unwrap();
        assert_ne!(loaded.index(6), Some(2));
        assert!(loaded.index(6).unwrap() < loaded.len());
    }
}
