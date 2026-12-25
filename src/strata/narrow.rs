//! Strata over 64 buckets of 1,024 values, for chunks too sparse to fill 256 lanes.
//!
//! Suffixes have 10 bits: a byte, stored and compared like any other stratum, and a 2-bit *crumb*,
//! packed after the bytes in the same order. One lane group replaces four mostly empty ones, which
//! saves both count bits and fixed work per chunk.

use core::mem::MaybeUninit;

use super::kernel::{B64, Kernel, read_u64};
use super::{Container, Ctx, Found, LANES, Lanes, MAX_DEPTH, Sieve, Sink};

/// Most values a node may hold. The encoder stops well before (see `build::MAX_NARROW`).
const MAX_LEN: usize = 256;

/// Crumb of a lane without a value on the left and right side of a comparison. Neither equals a
/// real crumb or the other, so absent lanes never match and need no mask.
const ABSENT_LEFT: B64 = B64([0xFF; 64]);
const ABSENT_RIGHT: B64 = B64([0xFE; 64]);
/// Crumb that selects each of the four 256-value buckets under a lane.
const CYCLE: B64 = {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = (i % 4) as u8;
        i += 1;
    }
    B64(t)
};

/// Where the parts of a 64-lane node lie.
#[derive(Clone, Copy)]
pub(super) struct Narrow<'a> {
    pub ctx: Ctx<'a>,
    pub node: Lanes,
}

/// Expanded strata: suffix bytes and crumbs, by lane.
pub(super) struct Strata<K: Kernel> {
    low: MaybeUninit<[K::V; MAX_DEPTH]>,
    crumb: MaybeUninit<[K::V; MAX_DEPTH]>,
}

impl<K: Kernel> Strata<K> {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            low: MaybeUninit::uninit(),
            crumb: MaybeUninit::uninit(),
        }
    }
    #[inline(always)]
    fn low(&mut self) -> *mut K::V {
        self.low.as_mut_ptr().cast()
    }
    #[inline(always)]
    fn crumb(&mut self) -> *mut K::V {
        self.crumb.as_mut_ptr().cast()
    }
}

/// Strata of a narrow node in order.
struct Walk<K: Kernel> {
    counts: K::V,
    low: *const u8,
    crumbs: *const u8,
    n: usize,
    depth: usize,
    j: usize,
    next: usize,
}

impl<K: Kernel> Walk<K> {
    /// Lanes of the next stratum and the index of its first suffix. Ends early, before a read out
    /// of bounds, if the counts promise more suffixes than the node has.
    #[inline(always)]
    unsafe fn next(&mut self) -> Option<(u64, usize)> {
        if self.j == self.depth || self.next > self.n {
            return None;
        }
        // SAFETY: the caller runs with `K`'s features.
        let m = unsafe { K::gt8(self.counts, self.j as u8) };
        let first = self.next;
        self.next += m.count_ones() as usize;
        self.j += 1;
        Some((m, first))
    }

    /// The stratum that [`next`](Self::next) returned, expanded over `keep`.
    #[inline(always)]
    unsafe fn expand(&self, keep: [K::V; 2], (m, first): (u64, usize)) -> [K::V; 2] {
        // SAFETY: `first <= n`, and `open` validated 64-byte reads from there.
        unsafe { K::expand10(keep, m, self.low.add(first), self.crumbs, first) }
    }
}

impl Narrow<'_> {
    /// Counts and byte offset of the suffixes, or `None` if the node is damaged. After `Some`,
    /// `n` suffix bytes and their crumbs can be read with 64-byte loads.
    #[inline(always)]
    unsafe fn open<K: Kernel>(&self) -> Option<(K::V, usize)> {
        let (l, limit) = (&self.node, self.ctx.limit());
        let mut pos = l.at.checked_mul(8)?;
        if l.n > MAX_LEN || l.bits > 6 || pos > limit {
            return None;
        }
        // SAFETY: `pos <= limit` leaves 64 readable bytes; the mask takes 8 of them, and the
        // second load is checked again.
        unsafe {
            let p = self.ctx.ptr();
            let counts = if l.masked {
                let m = read_u64(p.add(pos));
                pos += 8;
                if pos > limit {
                    return None;
                }
                let v = K::expand_inc(m, K::unpack(p.add(pos), l.bits));
                pos += (m.count_ones() * l.bits).div_ceil(64) as usize * 8;
                v
            } else {
                let v = K::unpack(p.add(pos), l.bits);
                pos += 8 * l.bits as usize;
                v
            };
            (pos + l.n + l.n / 4 <= limit).then_some((counts, pos))
        }
    }

    /// Walk the strata, or `None` if the node is damaged.
    #[inline(always)]
    unsafe fn walk<K: Kernel>(&self) -> Option<Walk<K>> {
        // SAFETY: `open` validated reads for up to `n` suffixes.
        unsafe {
            let (counts, start) = self.open::<K>()?;
            let low = self.ctx.ptr().add(start);
            let (n, depth) = (self.node.n, self.node.depth);
            Some(Walk {
                counts,
                low,
                crumbs: low.add(n),
                n,
                depth,
                j: 0,
                next: 0,
            })
        }
    }

    /// Expand for the left side of a comparison. Returns the number of strata.
    #[inline(always)]
    pub unsafe fn left<K: Kernel>(&self, out: &mut Strata<K>) -> usize {
        let (low, crumb) = (out.low(), out.crumb());
        // SAFETY: nodes have fewer than `MAX_DEPTH` strata.
        unsafe {
            let absent = [K::zero(), K::load(ABSENT_LEFT.0.as_ptr())];
            let Some(mut walk) = self.walk::<K>() else {
                return 0;
            };
            let mut j = 0;
            while let Some(stratum) = walk.next() {
                let [l, c] = walk.expand(absent, stratum);
                low.add(j).write(l);
                crumb.add(j).write(c);
                j += 1;
            }
            j
        }
    }

    /// Expand for the right side, rounded up to an even number of strata. As in
    /// [`super::Groups::expand8`], finished lanes repeat their last value.
    #[inline(always)]
    pub unsafe fn right<K: Kernel>(&self, out: &mut Strata<K>) -> usize {
        let (low, crumb) = (out.low(), out.crumb());
        // SAFETY: nodes have fewer than `MAX_DEPTH` strata, which leaves room for one more.
        unsafe {
            let mut v = [K::zero(), K::load(ABSENT_RIGHT.0.as_ptr())];
            let Some(mut walk) = self.walk::<K>() else {
                return 0;
            };
            let mut j = 0;
            while let Some(stratum) = walk.next() {
                v = walk.expand(v, stratum);
                low.add(j).write(v[0]);
                crumb.add(j).write(v[1]);
                j += 1;
            }
            low.add(j).write(v[0]);
            crumb.add(j).write(v[1]);
            j.next_multiple_of(2)
        }
    }

    /// Write the values in ascending order. Returns how many there are.
    #[inline(always)]
    pub unsafe fn values<K: Kernel>(&self, out: &mut [u16; MAX_LEN]) -> usize {
        // SAFETY: the caller runs with `K`'s features; `out` is indexed with checks.
        unsafe {
            let Some(mut walk) = self.walk::<K>() else {
                return 0;
            };
            let mut slot = [0u16; 64];
            let mut n = 0;
            for (s, c) in slot.iter_mut().zip(K::store(walk.counts).0) {
                *s = n;
                n += c as u16;
            }
            if n as usize != self.node.n {
                return 0;
            }
            while let Some((mut m, first)) = walk.next() {
                let crumbs = K::store(K::crumbs(walk.crumbs, first)).0;
                let mut r = 0;
                while m != 0 {
                    let lane = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let low = *walk.low.add(first + r) as u16;
                    let v = (lane as u16) << 10 | (crumbs[r & 63] as u16) << 8 | low;
                    if let Some(o) = out.get_mut(slot[lane] as usize) {
                        *o = v;
                    }
                    slot[lane] += 1;
                    r += 1;
                }
            }
            n as usize
        }
    }

    /// Put the values in an empty sieve, in no useful order.
    #[inline(always)]
    pub unsafe fn list<K: Kernel>(&self, sieve: &mut Sieve) {
        // SAFETY: as in `values`; `push` checks its bounds.
        unsafe {
            let Some(mut walk) = self.walk::<K>() else {
                return;
            };
            while let Some((mut m, first)) = walk.next() {
                if first + m.count_ones() as usize > self.node.n {
                    return;
                }
                let crumbs = K::store(K::crumbs(walk.crumbs, first)).0;
                let mut r = 0;
                while m != 0 {
                    let low = *walk.low.add(first + r) as u32;
                    sieve.push(m.trailing_zeros() << 10 | (crumbs[r & 63] as u32) << 8 | low);
                    m &= m - 1;
                    r += 1;
                }
            }
        }
    }

    /// Move the values that are in this node to `found`.
    #[inline(always)]
    pub unsafe fn sift<K: Kernel>(&self, sieve: &mut Sieve) {
        // SAFETY: the caller runs with `K`'s features.
        unsafe {
            let Some(mut walk) = self.walk::<K>() else {
                return;
            };
            while sieve.len > 0
                && let Some((m, first)) = walk.next()
            {
                let (low, crumbs) = (walk.low, walk.crumbs);
                sieve.pass(|x| {
                    let lane = x >> 10;
                    let r = first + (m & ((1 << lane) - 1)).count_ones() as usize;
                    // `r <= n + 63`, and `open` validated 64 bytes past both parts.
                    let crumb = *crumbs.add(r / 4) >> (2 * (r % 4)) & 3;
                    (
                        x & 0x3FF,
                        (crumb as u16) << 8 | *low.add(r) as u16,
                        m >> lane & 1 != 0,
                    )
                });
            }
        }
    }

    /// Membership test.
    #[inline(always)]
    pub unsafe fn has<K: Kernel>(&self, x: u16) -> bool {
        let (lane, low, crumb) = ((x >> 10) as u32, x as u8, (x >> 8 & 3) as u8);
        // SAFETY: `open` validated reads for up to `n` suffixes, and the rank is checked.
        unsafe {
            let Some((counts, start)) = self.open::<K>() else {
                return false;
            };
            let p = self.ctx.ptr().add(start);
            let mut before = 0;
            for j in 0..self.node.depth {
                let m = K::gt8(counts, j as u8);
                let r = before + (m & ((1 << lane) - 1)).count_ones() as usize;
                if m >> lane & 1 == 0 || r >= self.node.n {
                    return false;
                }
                let c = *p.add(self.node.n + r / 4) >> (2 * (r % 4)) & 3;
                if (c, *p.add(r)) >= (crumb, low) {
                    return (c, *p.add(r)) == (crumb, low);
                }
                before += m.count_ones() as usize;
            }
            false
        }
    }
}

/// Two 64-lane chunks.
#[inline(always)]
pub(super) unsafe fn narrow_narrow<K: Kernel, S: Sink>(
    a: &Narrow<'_>,
    b: &Narrow<'_>,
    base: u32,
    sink: &mut S,
) {
    // SAFETY: only strata that were written are read; the caller runs with `K`'s features.
    unsafe {
        let mut right = Strata::<K>::new();
        let nb = b.right(&mut right);
        let (low, crumb) = (right.low(), right.crumb());
        let absent = [K::zero(), K::load(ABSENT_LEFT.0.as_ptr())];
        let start = sink.out().map_or(0, |out| out.len());
        let Some(mut walk) = a.walk::<K>() else {
            return;
        };
        while let Some(stratum) = walk.next() {
            let [l, c] = walk.expand(absent, stratum);
            let mut hits = K::hits10(l, c, low, crumb, nb);
            let Some(out) = sink.out() else {
                sink.add(hits.count_ones() as usize);
                continue;
            };
            if hits != 0 {
                let (l, c) = (K::store(l).0, K::store(c).0);
                while hits != 0 {
                    let lane = hits.trailing_zeros() as usize;
                    hits &= hits - 1;
                    out.push(base | (lane as u32) << 10 | (c[lane] as u32) << 8 | l[lane] as u32);
                }
            }
        }
        // At most `MAX_LEN` matches, and usually a handful.
        if let Some(out) = sink.out() {
            out[start..].sort_unstable();
        }
    }
}

/// A 64-lane chunk against a 256-lane one. Each 1,024-value lane is replicated over the four
/// 256-value lanes beneath it, and its crumb picks the one that counts.
#[inline(always)]
pub(super) unsafe fn narrow_lanes<K: Kernel, S: Sink>(
    a: &Narrow<'_>,
    cb: Ctx<'_>,
    b: &Lanes,
    base: u32,
    sink: &mut S,
) {
    // SAFETY: as in `narrow_narrow`; `open` validated the 256-lane node.
    unsafe {
        let Some(g) = b.open::<K>(cb) else { return };
        let mut left = Strata::<K>::new();
        let na = a.left(&mut left);
        let (low, crumb) = (left.low(), left.crumb());
        let cycle = K::load(CYCLE.0.as_ptr());
        let mut strata = MaybeUninit::<[K::V; MAX_DEPTH]>::uninit();
        let strata = strata.as_mut_ptr().cast::<K::V>();
        let mut found = Found::<K>::new();
        for w in 0..LANES / 64 {
            g.expand8(cb, w, strata);
            let occupied = K::gt8(g.counts[w], 0);
            for i in 0..na {
                let chosen = K::eq8(K::quad(*crumb.add(i), w), cycle) & occupied;
                let v = K::quad(*low.add(i), w);
                let hits = K::hits8(v, strata, g.depth.next_multiple_of(2)) & chosen;
                if S::COUNTS {
                    sink.add(hits.count_ones() as usize);
                } else {
                    found.extend(hits, v);
                }
            }
            if let Some(out) = sink.out() {
                found.flush(w, base, out);
            }
        }
    }
}

/// A 64-lane chunk against a bitmap-like one.
#[inline(always)]
pub(super) unsafe fn narrow_bits<K: Kernel, S: Sink>(
    a: &Narrow<'_>,
    b: &Container<'_>,
    base: u32,
    sink: &mut S,
) {
    let mut vals = [0u16; MAX_LEN];
    // SAFETY: the caller runs with `K`'s features.
    unsafe {
        let n = a.values::<K>(&mut vals);
        let mut wanted = [0u64; 4];
        for v in &vals[..n] {
            wanted[(v >> 14) as usize] |= 1 << (v >> 8 & 63);
        }
        let mut buf = MaybeUninit::uninit();
        let bits = b.bitmap::<K>(&mut buf, wanted);
        let mut kept = 0;
        for i in 0..n {
            let v = vals[i];
            vals[kept] = v;
            kept += (bits[(v >> 6) as usize] >> (v & 63) & 1) as usize;
        }
        match sink.out() {
            Some(out) => out.extend(vals[..kept].iter().map(|&v| base | v as u32)),
            None => sink.add(kept),
        }
    }
}

/// Which of 64 values are in a 64-lane chunk.
#[inline(always)]
pub(super) unsafe fn few_narrow<K: Kernel>(vals: &[u16; 64], b: &Narrow<'_>) -> u64 {
    // SAFETY: only strata that were written are read; the caller runs with `K`'s features.
    unsafe {
        let mut right = Strata::<K>::new();
        let n = b.right(&mut right);
        let (low, crumb) = (right.low(), right.crumb());
        let lane = K::field::<10>(vals.as_ptr(), 63);
        for j in 0..n {
            low.add(j).write(K::pick(*low.add(j), lane));
            crumb.add(j).write(K::pick(*crumb.add(j), lane));
        }
        let (l, c) = (
            K::field::<0>(vals.as_ptr(), 0xFF),
            K::field::<8>(vals.as_ptr(), 3),
        );
        K::hits10(l, c, low, crumb, n)
    }
}
