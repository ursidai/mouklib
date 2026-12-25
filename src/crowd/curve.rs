//! Order along a Hilbert curve, so that runs of consecutive points are compact.

/// Bits of each coordinate consumed by one table lookup.
const BITS: u32 = 4;

/// Per state (whether the curve is swapped, whether inverted) and 4 bits of x and z: 8 bits of
/// the place on the curve, and the state below them in bits 8 and 9.
static STEPS: [[u16; 256]; 4] = {
    let mut steps = [[0; 256]; 4];
    let mut state = 0;
    while state < 4 {
        let mut bits = 0;
        while bits < 256 {
            let (mut swap, mut invert) = (state & 1, state >> 1);
            let mut place = 0;
            let mut level = BITS;
            while level > 0 {
                level -= 1;
                let (mut x, mut z) = ((bits >> (level + 4)) & 1, (bits >> level) & 1);
                if swap == 1 {
                    (x, z) = (z, x);
                }
                (x, z) = (x ^ invert, z ^ invert);
                place = place << 2 | (3 * x) ^ z;
                if z == 0 {
                    invert ^= x;
                    swap ^= 1;
                }
            }
            steps[state][bits] = (place | (swap | invert << 1) << 8) as u16;
            bits += 1;
        }
        state += 1;
    }
    steps
};

/// Lookups that cover coordinates up to `most`.
pub(super) const fn steps(most: u32) -> u32 {
    (u32::BITS - most.leading_zeros()).div_ceil(BITS)
}

/// The place of cell `(x, z)` on the curve through all cells of `steps * 4` bits.
#[inline]
pub(super) fn place(x: u32, z: u32, steps: u32) -> u64 {
    let (mut place, mut state) = (0, 0);
    for step in (0..steps).rev() {
        let nibble = |c: u32| (c >> (step * BITS) & 15) as usize;
        let entry = STEPS[state][nibble(x) << 4 | nibble(z)];
        place = place << 8 | u64::from(entry & 0xff);
        state = usize::from(entry >> 8);
    }
    place
}

/// Sorts `items` by place, keeping the order of equal ones. `spare` is overwritten.
pub(super) fn sort(items: &mut Vec<(u64, u32)>, spare: &mut Vec<(u64, u32)>) {
    const DIGIT: u32 = 11;
    let used = items.iter().fold(0, |used, (place, _)| used | place);
    spare.resize(items.len(), (0, 0));
    for shift in (0..u64::BITS - used.leading_zeros()).step_by(DIGIT as usize) {
        let digit = |place: u64| (place >> shift) as usize & ((1 << DIGIT) - 1);
        let mut starts = [0u32; 1 << DIGIT];
        for (place, _) in items.iter() {
            starts[digit(*place)] += 1;
        }
        let mut sum = 0;
        for start in &mut starts {
            sum += core::mem::replace(start, sum);
        }
        for item in items.iter() {
            let start = &mut starts[digit(item.0)];
            spare[*start as usize] = *item;
            *start += 1;
        }
        core::mem::swap(items, spare);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_on_the_curve_are_neighbours_in_the_plane() {
        let mut cells: Vec<(u64, u32, u32)> = (0..64 * 64)
            .map(|i| (place(i / 64, i % 64, steps(63)), i / 64, i % 64))
            .collect();
        cells.sort_unstable();
        // Two lookups cover 256 cells a side; the curve through them stays in this quarter
        // for its first 64 * 64 places.
        assert!(cells.iter().enumerate().all(|(i, cell)| cell.0 == i as u64));
        assert!(
            cells
                .windows(2)
                .all(|w| w[0].1.abs_diff(w[1].1) + w[0].2.abs_diff(w[1].2) == 1)
        );
    }

    #[test]
    fn sort_is_stable_and_complete() {
        let mut items: Vec<(u64, u32)> = (0..5_000u64)
            .map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (i % 60), i as u32))
            .collect();
        let mut sorted = items.clone();
        sorted.sort();
        sort(&mut items, &mut Vec::new());
        assert_eq!(items, sorted);
    }
}
