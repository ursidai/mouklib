//! Sliced containers: every 256 values either a list of bytes or a 256-bit map, whichever is
//! smaller, after Pibiri's sliced sequences. Nothing has to be decoded to intersect them, which
//! suits chunks whose slices are full or empty, as in clustered lists.
//!
//! Layout in words: 256 presence bits; four `u16` payload offsets, one per 64 slices; a byte per
//! stored slice with its number of values, or [`MAP`]; the payload.

use core::mem::MaybeUninit;

use super::kernel::{B64, Kernel, read_u64};
use super::{Bitmap, Container, Ctx, Sieve, Sink, has};

/// Size in bytes of a slice stored as a map. Lists are shorter.
pub(super) const MAP: usize = 32;

/// `k` leading `0xFF` bytes at offset `64 - k`.
static LEADING: [B64; 2] = [B64([0xFF; 64]), B64([0; 64])];

/// See the [module documentation](self).
#[derive(Clone, Copy)]
pub(super) struct Slices<'a> {
    ctx: Ctx<'a>,
    present: &'a [u64; 4],
    offsets: u64,
    /// Byte offsets of the sizes and the payload.
    sizes: usize,
    payload: usize,
    /// Stored slices before each group of 64.
    before: [usize; 4],
}

/// Where a slice lies, and its size in bytes. 32 bytes can be read there.
#[derive(Clone, Copy)]
struct Slice {
    p: *const u8,
    size: usize,
}

impl Slice {
    #[inline(always)]
    unsafe fn map(self) -> [u64; 4] {
        // SAFETY: 32 readable bytes.
        unsafe { core::array::from_fn(|i| read_u64(self.p.add(8 * i))) }
    }

    #[inline(always)]
    unsafe fn has<K: Kernel>(self, x: u8) -> bool {
        // SAFETY: as above; the caller runs with `K`'s features.
        unsafe {
            if self.size == MAP {
                *self.p.add((x >> 3) as usize) >> (x & 7) & 1 != 0
            } else {
                K::find(self.p, self.size, x)
            }
        }
    }
}

impl<'a> Slices<'a> {
    #[inline(always)]
    pub fn new(ctx: Ctx<'a>, at: usize) -> Option<Self> {
        let (present, rest) = ctx.words.get(at..)?.split_first_chunk::<4>()?;
        let mut before = [0; 4];
        for g in 1..4 {
            before[g] = before[g - 1] + present[g - 1].count_ones() as usize;
        }
        let stored = before[3] + present[3].count_ones() as usize;
        let sizes = (at + 5) * 8;
        // The payload is no shorter than the sizes. This leaves 64 readable bytes at each of them.
        (sizes + stored <= ctx.limit()).then_some(Self {
            ctx,
            present,
            offsets: *rest.first()?,
            sizes,
            payload: sizes + stored.next_multiple_of(8),
            before,
        })
    }

    #[inline(always)]
    fn group(&self, g: usize) -> usize {
        self.payload + (self.offsets >> (16 * g) & 0xFFFF) as usize
    }

    #[inline(always)]
    fn at(&self, pos: usize, size: usize) -> Option<Slice> {
        // SAFETY: at most `limit`, which leaves 64 readable bytes.
        (pos <= self.ctx.limit()).then(|| Slice {
            p: unsafe { self.ctx.ptr().add(pos) },
            size: size.min(MAP),
        })
    }

    /// Slice `i < 256`, which must be present.
    #[inline(always)]
    unsafe fn locate<K: Kernel>(&self, i: usize) -> Option<Slice> {
        let g = i >> 6;
        let k = (self.present[g] & ((1 << (i & 63)) - 1)).count_ones() as usize;
        // SAFETY: `new` checked the sizes, and `k < 64`.
        unsafe {
            let sizes = self.ctx.ptr().add(self.sizes + self.before[g]);
            let first = K::load(LEADING.as_ptr().cast::<u8>().add(64 - k));
            let skip = K::sum8(K::and(K::load(sizes), first));
            self.at(self.group(g) + skip, *sizes.add(k) as usize)
        }
    }

    /// Positions and sizes of the slices of group `g`, by number. Those not present are not
    /// written.
    #[inline(always)]
    unsafe fn walk(&self, g: usize, out: &mut [MaybeUninit<(usize, usize)>; 64]) {
        let (mut m, mut pos) = (self.present[g], self.group(g));
        // SAFETY: `new` checked the sizes.
        unsafe {
            let mut sizes = self.ctx.ptr().add(self.sizes + self.before[g]);
            while m != 0 {
                let size = *sizes as usize;
                out[m.trailing_zeros() as usize & 63].write((pos, size));
                pos += size;
                sizes = sizes.add(1);
                m &= m - 1;
            }
        }
    }

    /// The next slice selected by `wanted`. A damaged offset ends the walk.
    #[inline(always)]
    unsafe fn next(&self, walk: &mut Walk, wanted: &[u64; 4]) -> Option<(usize, Slice)> {
        loop {
            while walk.left == 0 {
                walk.g += 1;
                if walk.g == 4 {
                    return None;
                }
                walk.left = self.present[walk.g];
                walk.r = self.before[walk.g];
                walk.pos = self.group(walk.g);
            }
            let i = walk.g << 6 | walk.left.trailing_zeros() as usize;
            walk.left &= walk.left - 1;
            // SAFETY: `new` checked the sizes.
            let size = unsafe { *self.ctx.ptr().add(self.sizes + walk.r) } as usize;
            let pos = walk.pos;
            walk.r += 1;
            walk.pos += size;
            if has(wanted, i) {
                return Some((i, self.at(pos, size)?));
            }
        }
    }

    /// Set the bits of the slices selected by `wanted`.
    #[inline(always)]
    pub unsafe fn write(&self, wanted: &[u64; 4], bits: &mut Bitmap) {
        let mut walk = Walk::new(self);
        // SAFETY: a slice has 32 readable bytes.
        unsafe {
            while let Some((i, s)) = self.next(&mut walk, wanted) {
                let out = &mut bits[4 * i..][..4];
                if s.size == MAP {
                    out.copy_from_slice(&s.map());
                } else {
                    for k in 0..s.size {
                        let v = *s.p.add(k);
                        out[(v >> 6) as usize] |= 1 << (v & 63);
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub unsafe fn test<K: Kernel>(&self, x: u16) -> bool {
        let i = (x >> 8) as usize;
        // SAFETY: the caller runs with `K`'s features.
        has(self.present, i) && unsafe { self.locate::<K>(i).is_some_and(|s| s.has::<K>(x as u8)) }
    }

    /// Move the values that are in this container to `found`.
    #[inline(always)]
    pub unsafe fn sift<K: Kernel>(&self, sieve: &mut Sieve) {
        // SAFETY: `len` entries were written, `kept <= i`, and each is found at most once.
        unsafe {
            let mut kept = 0;
            for i in 0..sieve.len {
                let entry = sieve.list.get_unchecked(i).assume_init();
                sieve.list.get_unchecked_mut(kept).write(entry);
                kept += has(self.present, (entry >> 8 & 0xFF) as usize) as usize;
            }
            // Neighbours often share a slice.
            let (mut last, mut slice) = (usize::MAX, None);
            for i in 0..kept {
                let entry = sieve.list.get_unchecked(i).assume_init();
                let at = (entry >> 8 & 0xFF) as usize;
                if at != last {
                    (last, slice) = (at, self.locate::<K>(at));
                }
                let Some(s) = slice else { continue };
                sieve.found.get_unchecked_mut(sieve.hits).write(entry);
                sieve.hits += s.has::<K>(entry as u8) as usize;
            }
        }
        sieve.len = 0;
    }
}

/// Position of [`Slices::next`].
struct Walk {
    g: usize,
    left: u64,
    r: usize,
    pos: usize,
}

impl Walk {
    #[inline(always)]
    fn new(s: &Slices<'_>) -> Self {
        Self {
            g: 0,
            left: s.present[0],
            r: 0,
            pos: s.group(0),
        }
    }
}

/// Report the set bits of a 256-bit map.
#[inline(always)]
unsafe fn emit_map<K: Kernel, S: Sink>(map: [u64; 4], base: u32, sink: &mut S) {
    let n = map.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let Some(out) = sink.out() else {
        return sink.add(n);
    };
    out.reserve(256 + 80);
    // SAFETY: there is room for every value and the slack that `emit` needs, and `set_len` covers
    // only what was written.
    unsafe {
        let mut p = out.as_mut_ptr().add(out.len());
        for (i, w) in map.into_iter().enumerate() {
            p = p.add(K::emit(p, base + 64 * i as u32, w));
        }
        out.set_len(out.len() + n);
    }
}

/// Report the values of the list `s` for which `keep` holds.
#[inline(always)]
unsafe fn emit_list<S: Sink>(s: Slice, base: u32, sink: &mut S, keep: impl Fn(u8) -> bool) {
    // SAFETY: a list has fewer than `MAP` readable bytes, and room for as many is reserved.
    unsafe {
        let Some(out) = sink.out() else {
            let mut n = 0;
            for k in 0..s.size {
                n += keep(*s.p.add(k)) as usize;
            }
            return sink.add(n);
        };
        out.reserve(MAP);
        let p = out.as_mut_ptr().add(out.len());
        let mut n = 0;
        for k in 0..s.size {
            let v = *s.p.add(k);
            p.add(n).write(base | v as u32);
            n += keep(v) as usize;
        }
        out.set_len(out.len() + n);
    }
}

#[inline(always)]
fn bit(map: &[u64; 4], x: u8) -> bool {
    map[(x >> 6) as usize] >> (x & 63) & 1 != 0
}

#[inline(always)]
pub(super) unsafe fn slices_slices<K: Kernel, S: Sink>(
    a: &Slices<'_>,
    b: &Slices<'_>,
    base: u32,
    sink: &mut S,
) {
    let mut at = [[const { MaybeUninit::uninit() }; 64]; 2];
    let [at_a, at_b] = &mut at;
    for g in 0..4 {
        let mut m = a.present[g] & b.present[g];
        if m == 0 {
            continue;
        }
        // SAFETY: `walk` writes every present slice; the caller runs with `K`'s features.
        unsafe {
            a.walk(g, at_a);
            b.walk(g, at_b);
            while m != 0 {
                let i = m.trailing_zeros() as usize;
                m &= m - 1;
                let (x, y) = (at_a[i].assume_init(), at_b[i].assume_init());
                let (Some(x), Some(y)) = (a.at(x.0, x.1), b.at(y.0, y.1)) else {
                    return;
                };
                let base = base | (g << 14 | i << 8) as u32;
                let (x, y) = if x.size <= y.size { (x, y) } else { (y, x) };
                if x.size == MAP {
                    let (x, y) = (x.map(), y.map());
                    emit_map::<K, S>(core::array::from_fn(|i| x[i] & y[i]), base, sink);
                } else if y.size == MAP {
                    let y = y.map();
                    emit_list(x, base, sink, |v| bit(&y, v));
                } else {
                    emit_list(x, base, sink, |v| K::find(y.p, y.size, v));
                }
            }
        }
    }
}

/// Slices against a container that is read as a bitmap.
#[inline(always)]
pub(super) unsafe fn slices_bits<K: Kernel, S: Sink>(
    a: &Slices<'_>,
    b: &Container<'_>,
    base: u32,
    sink: &mut S,
) {
    let mut buf = MaybeUninit::uninit();
    // SAFETY: a slice has 32 readable bytes; the caller runs with `K`'s features.
    unsafe {
        let bits = b.bitmap::<K>(&mut buf, *a.present);
        let mut walk = Walk::new(a);
        while let Some((i, s)) = a.next(&mut walk, &[!0; 4]) {
            let base = base | (i as u32) << 8;
            let y: &[u64; 4] = bits[4 * i..].first_chunk().expect("256 slices");
            if s.size == MAP {
                let x = s.map();
                emit_map::<K, S>(core::array::from_fn(|i| x[i] & y[i]), base, sink);
            } else {
                emit_list(s, base, sink, |v| bit(y, v));
            }
        }
    }
}

/// Append a sliced container.
pub(super) fn encode(vals: &[u16], words: &mut Vec<u64>) {
    let mut present = [0u64; 4];
    let (mut sizes, mut payload) = (Vec::new(), Vec::new());
    let mut offsets = [0u64; 4];
    let mut slices = vals.chunk_by(|a, b| a >> 8 == b >> 8).peekable();
    for (g, offset) in offsets.iter_mut().enumerate() {
        *offset = payload.len() as u64;
        while let Some(s) = slices.next_if(|s| (s[0] >> 14) as usize == g) {
            present[g] |= 1 << (s[0] >> 8 & 63);
            sizes.push(s.len().min(MAP) as u8);
            if s.len() < MAP {
                payload.extend(s.iter().map(|&v| v as u8));
            } else {
                let mut map = [0u8; MAP];
                for v in s {
                    map[(v >> 3 & 31) as usize] |= 1 << (v & 7);
                }
                payload.extend(map);
            }
        }
    }
    words.extend(present);
    words.push(offsets.iter().rev().fold(0, |w, o| w << 16 | o));
    super::build::push_bytes(words, &sizes);
    super::build::push_bytes(words, &payload);
}

/// Size in bits of what [`encode`] appends for these numbers of values per slice.
pub(super) fn bits(counts: &[usize; 256]) -> usize {
    let stored = counts.iter().filter(|&&c| c > 0).count();
    let payload = counts.iter().map(|&c| c.min(MAP)).sum::<usize>();
    320 + 64 * (stored.div_ceil(8) + payload.div_ceil(8))
}
