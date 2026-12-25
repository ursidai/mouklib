//! Encoder: choose the smallest form for every chunk and lay out the words.

use super::{
    KIND_BLOCKS, KIND_LANES, KIND_NARROW, KIND_RAW, KIND_RUNS, KIND_SLICES, LANES, Layout,
    PAD_WORDS, slices,
};

/// Chunks with more values than this always get their own container, which bounds the depth of
/// the span-level strata.
const MAX_LIGHT: usize = 28;
/// Deepest bucket an 8-bit strata node may have; deeper chunks are clustered, and the block and
/// run forms suit them better.
const MAX_BUCKET: usize = 40;
/// Chunks with more values than this spread over 256 lanes, where strata are shallower.
const MAX_NARROW: usize = 192;
/// A block chunk must be at most this fraction of a plain bitmap, which intersects faster.
const BLOCKS_MAX_BITS: usize = 1 << 15;
/// A sliced chunk larger than this, three quarters of a plain bitmap, becomes one.
const SLICES_MAX_BITS: usize = 3 << 14;

/// Encode ascending values. Returns `(words, spans, distinct values)`.
pub(super) fn encode(sorted: &[u32], layout: Layout) -> (Vec<u64>, usize, u64) {
    let spans: Vec<&[u32]> = sorted.chunk_by(|a, b| a >> 24 == b >> 24).collect();
    let mut words = vec![0u64; 2 * spans.len()];
    let mut len = 0u64;
    for (i, span) in spans.iter().enumerate() {
        words[2 * i + 1] = words.len() as u64;
        words[2 * i] = encode_span(span, layout, &mut words, &mut len);
    }
    let end = (words.len() + PAD_WORDS).next_multiple_of(8);
    words.resize(end, 0);
    words.shrink_to_fit();
    (words, spans.len(), len)
}

fn encode_span(span: &[u32], layout: Layout, words: &mut Vec<u64>, len: &mut u64) -> u64 {
    let mut heavy = [0u64; 4];
    let mut plans = Vec::new();
    let mut light: Vec<u32> = Vec::new();
    let mut vals: Vec<u16> = Vec::new();
    for chunk in span.chunk_by(|a, b| a >> 16 == b >> 16) {
        vals.clear();
        vals.extend(chunk.iter().map(|&v| v as u16));
        vals.dedup();
        *len += vals.len() as u64;
        let plan = Plan::new(&vals);
        // 16-bit suffix and about one bit of count, against the container and its directory word.
        // Close calls go to the shared strata: spans whose chunks agree on a form intersect faster.
        if vals.len() <= MAX_LIGHT && 15 * vals.len() <= 64 + plan.choose(layout).1 {
            light.extend(vals.iter().map(|&v| (chunk[0] & 0xFF_0000) | v as u32));
        } else {
            let c = (chunk[0] >> 16 & 0xFF) as usize;
            heavy[c >> 6] |= 1 << (c & 63);
            plans.push((core::mem::take(&mut vals), plan));
        }
    }

    let start = words.len();
    words.extend(heavy);
    let dir = words.len();
    words.resize(dir + plans.len(), 0);
    let shape = encode_lanes(&light, 16, words);
    for (i, (vals, plan)) in plans.iter().enumerate() {
        let at = (words.len() - start) as u64;
        let (kind, aux) = plan.encode(layout, vals, words);
        words[dir + i] = at | (vals.len() as u64 - 1) << 32 | aux << 48 | kind << 60;
    }
    (span[0] >> 24) as u64
        | (plans.len() as u64) << 8
        | shape.unwrap_or_default().code() << 20
        | (light.len() as u64) << 32
}

/// How the counts of a strata node are stored.
#[derive(Clone, Copy, Default)]
struct Shape {
    bits: u32,
    masked: bool,
    depth: u64,
}

impl Shape {
    fn code(self) -> u64 {
        self.bits as u64 | (self.masked as u64) << 3 | self.depth << 4
    }

    /// Smaller of the two count tables, with its size in bits.
    fn best(counts: &[u8]) -> (Self, usize) {
        let max = counts.iter().copied().max().unwrap_or(0) as u32;
        let width = |x: u32| 32 - x.leading_zeros();
        let (plain, packed) = (width(max), width(max.saturating_sub(1)));
        let occupied = counts.iter().filter(|&&c| c > 0).count();
        let (p, m) = (
            counts.len() * plain as usize,
            counts.len() + occupied * packed as usize + 32,
        );
        if plain <= 6 && p <= m {
            (
                Self {
                    bits: plain,
                    masked: false,
                    depth: max as u64,
                },
                p,
            )
        } else {
            (
                Self {
                    bits: packed,
                    masked: true,
                    depth: max as u64,
                },
                m,
            )
        }
    }
}

struct Plan {
    counts: [u8; LANES],
    runs: usize,
    lanes_bits: usize,
    narrow_bits: usize,
    blocks_bits: usize,
    slices_bits: usize,
}

impl Plan {
    fn new(vals: &[u16]) -> Self {
        let mut counts = [0usize; LANES];
        let mut runs = 0;
        let mut prev = None;
        for &v in vals {
            counts[(v >> 8) as usize] += 1;
            runs += (prev != Some(v.wrapping_sub(1)) || v == 0) as usize;
            prev = Some(v);
        }
        let lanes_bits = if counts.iter().all(|&c| c <= MAX_BUCKET) {
            Shape::best(&counts.map(|c| c as u8)).1 + 8 * vals.len()
        } else {
            usize::MAX
        };
        let narrow_bits = if vals.len() <= MAX_NARROW {
            let counts: [usize; 64] = core::array::from_fn(|l| counts[4 * l..][..4].iter().sum());
            if counts.iter().all(|&c| c <= MAX_BUCKET) {
                Shape::best(&counts.map(|c| c as u8)).1 + 10 * vals.len()
            } else {
                usize::MAX
            }
        } else {
            usize::MAX
        };
        let mut stored = 0;
        let mut payload = 0;
        for block in vals.chunk_by(|a, b| a >> 9 == b >> 9) {
            stored += 1;
            let (mut single, mut literal) = (0usize, 0usize);
            for byte in block.chunk_by(|a, b| a >> 3 == b >> 3) {
                if byte.len() == 1 {
                    single += 1
                } else {
                    literal += 1
                }
            }
            payload += (single + literal).div_ceil(8) + (3 * single).div_ceil(8) + literal;
        }
        let blocks_bits = 128 + 64 * (stored + usize::div_ceil(stored, 16)) + 8 * payload;
        Self {
            slices_bits: slices::bits(&counts),
            counts: counts.map(|c| c.min(255) as u8),
            runs,
            lanes_bits,
            narrow_bits,
            blocks_bits,
        }
    }

    fn choose(&self, layout: Layout) -> (u64, usize) {
        let runs = 32 * self.runs;
        if layout == Layout::Sliced {
            return if runs <= self.slices_bits {
                (KIND_RUNS, runs)
            } else if self.slices_bits <= SLICES_MAX_BITS {
                (KIND_SLICES, self.slices_bits)
            } else {
                (KIND_RAW, 1 << 16)
            };
        }
        let blocks = if self.blocks_bits <= BLOCKS_MAX_BITS {
            self.blocks_bits
        } else {
            usize::MAX
        };
        [
            (KIND_NARROW, self.narrow_bits),
            (KIND_LANES, self.lanes_bits),
            (KIND_BLOCKS, blocks),
            (KIND_RAW, 1 << 16),
            (KIND_RUNS, runs),
        ]
        .into_iter()
        .min_by_key(|&(_, bits)| bits)
        .expect("five candidates")
    }

    /// Append the container. Returns its kind and auxiliary directory field.
    fn encode(&self, layout: Layout, vals: &[u16], words: &mut Vec<u64>) -> (u64, u64) {
        let kind = self.choose(layout).0;
        let aux = match kind {
            KIND_LANES | KIND_NARROW => {
                let v: Vec<u32> = vals.iter().map(|&v| v as u32).collect();
                encode_lanes(&v, if kind == KIND_LANES { 8 } else { 10 }, words)
                    .unwrap_or_default()
                    .code()
            }
            KIND_BLOCKS => {
                encode_blocks(vals, words);
                0
            }
            KIND_SLICES => {
                slices::encode(vals, words);
                0
            }
            KIND_RAW => {
                let at = words.len();
                words.resize(at + 1024, 0);
                for &v in vals {
                    words[at + (v >> 6) as usize] |= 1 << (v & 63);
                }
                0
            }
            _ => {
                let at = words.len();
                words.resize(at + self.runs.div_ceil(2), 0);
                for (i, r) in vals
                    .chunk_by(|a, b| a.checked_add(1) == Some(*b))
                    .enumerate()
                {
                    let packed = r[0] as u64 | (r.len() as u64 - 1) << 16;
                    words[at + i / 2] |= packed << (32 * (i % 2));
                }
                self.runs as u64
            }
        };
        debug_assert!(kind != KIND_LANES || self.counts.iter().all(|&c| c as usize <= MAX_BUCKET));
        (kind, aux)
    }
}

pub(super) fn push_bytes(words: &mut Vec<u64>, bytes: &[u8]) {
    let (whole, tail) = bytes.as_chunks::<8>();
    words.extend(whole.iter().map(|c| u64::from_ne_bytes(*c)));
    if !tail.is_empty() {
        let mut last = [0u8; 8];
        last[..tail.len()].copy_from_slice(tail);
        words.push(u64::from_ne_bytes(last));
    }
}

/// Append a strata node for ascending values with suffixes of 8 or 16 bits and 256 lanes, or 10
/// bits and 64 lanes.
fn encode_lanes(vals: &[u32], suffix_bits: u32, words: &mut Vec<u64>) -> Option<Shape> {
    if vals.is_empty() {
        return None;
    }
    let lanes = if suffix_bits == 10 { 64 } else { LANES };
    let lane = |v: u32| (v >> suffix_bits) as usize & (lanes - 1);
    let mut counts = [0u8; LANES];
    for &v in vals {
        counts[lane(v)] += 1;
    }
    let counts = &counts[..lanes];
    let (shape, _) = Shape::best(counts);
    let mut table = Vec::with_capacity(256);
    if shape.masked {
        for group in counts.as_chunks::<64>().0 {
            let m = group
                .iter()
                .enumerate()
                .fold(0u64, |m, (i, &c)| m | ((c > 0) as u64) << i);
            table.extend(m.to_ne_bytes());
        }
    }
    for group in counts.as_chunks::<64>().0 {
        let mut acc = 0u64;
        let mut filled = 0;
        for &c in group {
            let c = match (shape.masked, c) {
                (true, 0) => continue,
                (true, c) => c - 1,
                (false, c) => c,
            };
            acc |= (c as u64) << filled;
            filled += shape.bits;
            while filled >= 8 {
                table.push(acc as u8);
                acc >>= 8;
                filled -= 8;
            }
        }
        if filled > 0 {
            table.push(acc as u8);
        }
    }
    push_bytes(words, &table);

    let mut payload = Vec::with_capacity(vals.len() * 2);
    let mut starts = [0usize; LANES + 1];
    for (i, &c) in counts.iter().enumerate() {
        starts[i + 1] = starts[i] + c as usize;
    }
    let mut crumbs = Vec::new();
    for g in 0..lanes / 64 {
        for depth in 0.. {
            let before = payload.len();
            for l in g * 64..(g + 1) * 64 {
                if counts[l] as usize > depth {
                    let v = vals[starts[l] + depth];
                    payload.push(v as u8);
                    match suffix_bits {
                        16 => payload.push((v >> 8) as u8),
                        10 => crumbs.push((v >> 8 & 3) as u8),
                        _ => {}
                    }
                }
            }
            if payload.len() == before {
                break;
            }
        }
    }
    payload.extend(crumbs.chunks(4).map(|c| {
        c.iter()
            .enumerate()
            .fold(0u8, |b, (i, &x)| b | x << (2 * i))
    }));
    push_bytes(words, &payload);
    Some(shape)
}

fn encode_blocks(vals: &[u16], words: &mut Vec<u64>) {
    let mut present = [0u64; 2];
    let mut masks = Vec::new();
    let mut skip: Vec<u16> = Vec::new();
    let mut payload: Vec<u8> = Vec::new();
    for (r, block) in vals.chunk_by(|a, b| a >> 9 == b >> 9).enumerate() {
        let b = (block[0] >> 9) as usize;
        present[b >> 6] |= 1 << (b & 63);
        if r % 4 == 0 {
            skip.push(payload.len() as u16);
        }
        let (mut mask, mut flags) = (0u64, 0u64);
        let mut singles = [0u8; 25];
        let (mut occupied, mut single) = (0usize, 0usize);
        let mut literals = Vec::new();
        for byte in block.chunk_by(|a, b| a >> 3 == b >> 3) {
            mask |= 1 << (byte[0] >> 3 & 63);
            if let [v] = byte {
                let (at, field) = (3 * single, (v & 7) << (3 * single % 8));
                singles[at / 8] |= field as u8;
                singles[at / 8 + 1] |= (field >> 8) as u8;
                single += 1;
            } else {
                flags |= 1 << occupied;
                literals.push(byte.iter().fold(0u8, |m, v| m | 1 << (v & 7)));
            }
            occupied += 1;
        }
        masks.push(mask);
        payload.extend(&flags.to_le_bytes()[..occupied.div_ceil(8)]);
        payload.extend(&singles[..(3 * single).div_ceil(8)]);
        payload.extend(&literals);
    }
    words.extend(present);
    words.extend(&masks);
    words.extend(skip.chunks(4).map(|c| {
        c.iter()
            .enumerate()
            .fold(0u64, |w, (i, &o)| w | (o as u64) << (16 * i))
    }));
    push_bytes(words, &payload);
}
