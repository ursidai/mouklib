//! Immutable bit vectors with rank and select on both zeros and ones.
//!
//! # Where It Shines
//! A live-row mask can have long deleted ranges, mostly full pages and dense,
//! irregular regions in the same file. [`HybridBitVec`] chooses the smallest
//! of three encodings for each 256 bits. Queries read a single encoded block,
//! including when opened directly from an [image](crate::image).
//!
//! [`WaveletMatrixU32`](crate::wavelet::WaveletMatrixU32) uses one such mask
//! per bit level to answer range queries on integer columns.
//!
//! # Where to Use What
//! Use [`crate::elias_fano::EliasFano`] for a globally sparse sorted list,
//! [`crate::strata::StrataBitmap`] for intersections, or plain words for
//! incompressible bits when you only need random access.
//!
//! Based on [Chiu and Kempa, SEA 2026](https://doi.org/10.4230/LIPIcs.SEA.2026.12).
//! This layout uses absolute superblock offsets and samples both bit values.

use crate::elias_fano::select_in_word_broadword;
use crate::image::{ImageError, Load, Mappable, SharedSlice, Store};

const BLOCK: usize = 256;
const GROUP: usize = 16;
const STRIDE: usize = GROUP * BLOCK;

/// A compressed bit vector with zero-based positions and occurrence numbers.
///
/// ```
/// use mouklib::hybrid::HybridBitVec;
/// let live = HybridBitVec::from_words(&[0b10110], 5);
/// assert_eq!(live.rank1(4), 2); // two live rows before row 4
/// assert_eq!(live.select1(2), Some(4)); // third live row
/// assert_eq!(live.select0(1), Some(3)); // second deleted row
/// assert_eq!(live.select1(3), None);
/// ```
#[derive(Clone, Debug, Default)]
pub struct HybridBitVec {
    len: usize,
    ones: usize,
    // One pair per 4096 input bits: number of preceding ones and payload bytes.
    groups: SharedSlice<[u64; 2]>,
    headers: SharedSlice<u16>,
    data: SharedSlice<u8>,
    // Superblock containing occurrence i * STRIDE of the corresponding bit.
    samples: [SharedSlice<u64>; 2],
}

// The header stores the one count (9 bits), byte count (6) and one flag.
// A plain block has 32 bytes. Minority lists win ties with run boundaries,
// so a shorter list than the minority count always describes runs.
fn ones(header: u16) -> usize {
    (header & 511) as usize
}

fn bytes(header: u16) -> usize {
    ((header >> 9) & 63) as usize
}

fn encode(words: [u64; 4], data: &mut Vec<u8>) -> u16 {
    let count = words.iter().map(|w| w.count_ones() as usize).sum::<usize>();
    let minority = count.min(BLOCK - count);
    // Mark the first bit of each new run. Carry bit 63 across word boundaries.
    let mut prior = words[0] & 1;
    let changes = words.map(|w| {
        let mask = w ^ ((w << 1) | prior);
        prior = w >> 63;
        mask
    });
    let transitions = changes
        .iter()
        .map(|w| w.count_ones() as usize)
        .sum::<usize>();
    let len = 32.min(minority).min(transitions);
    let flag;
    if len == 32 {
        for word in words {
            data.extend_from_slice(&word.to_le_bytes());
        }
        flag = false;
    } else {
        let masks = if len == minority {
            flag = count <= 128; // the bit whose positions we store
            if flag { words } else { words.map(|w| !w) }
        } else {
            flag = words[0] & 1 != 0; // initial bit
            changes
        };
        for (i, mut mask) in masks.into_iter().enumerate() {
            while mask != 0 {
                data.push((i * 64 + mask.trailing_zeros() as usize) as u8);
                mask &= mask - 1;
            }
        }
    }
    (count | (len << 9) | ((flag as usize) << 15)) as u16
}

enum Block<'a> {
    Plain(&'a [u8]),
    Minority(bool, &'a [u8]),
    Runs(bool, &'a [u8]),
}

fn word(data: &[u8], i: usize) -> u64 {
    u64::from_le_bytes(data[8 * i..][..8].try_into().unwrap())
}

impl Block<'_> {
    fn get(&self, i: usize) -> bool {
        match *self {
            Self::Plain(data) => data[i / 8] & (1 << (i % 8)) != 0,
            Self::Minority(bit, pos) => pos.contains(&(i as u8)) == bit,
            Self::Runs(first, pos) => first ^ (pos.partition_point(|&p| p as usize <= i) % 2 != 0),
        }
    }

    fn rank1(&self, end: usize) -> usize {
        match *self {
            Self::Plain(data) => {
                let whole = end / 64;
                let mut n = 0;
                for i in 0..whole {
                    n += word(data, i).count_ones();
                }
                let mask = (1u64 << (end % 64)) - 1;
                (n + (word(data, whole) & mask).count_ones()) as usize
            }
            Self::Minority(bit, pos) => {
                let n = pos.partition_point(|&p| (p as usize) < end);
                if bit { n } else { end - n }
            }
            Self::Runs(mut bit, pos) => {
                let (mut n, mut start) = (0, 0);
                for &p in pos {
                    let p = p as usize;
                    if p >= end {
                        break;
                    }
                    if bit {
                        n += p - start;
                    }
                    bit = !bit;
                    start = p;
                }
                n + if bit { end - start } else { 0 }
            }
        }
    }

    fn select(&self, bit: bool, mut k: usize) -> usize {
        match *self {
            Self::Plain(data) => {
                for i in 0..4 {
                    let w = word(data, i);
                    let w = if bit { w } else { !w };
                    let count = w.count_ones() as usize;
                    if k < count {
                        return i * 64 + select_in_word_broadword(w, k as u32) as usize;
                    }
                    k -= count;
                }
                unreachable!("invalid plain block count")
            }
            Self::Minority(rare, pos) => {
                if rare == bit {
                    return pos[k] as usize;
                }
                // Every exception up to the candidate shifts it one place right.
                for &p in pos {
                    if p as usize > k {
                        break;
                    }
                    k += 1;
                }
                k
            }
            Self::Runs(mut current, pos) => {
                let mut start = 0;
                for &p in pos {
                    let end = p as usize;
                    if bit == current {
                        if k < end - start {
                            return start + k;
                        }
                        k -= end - start;
                    }
                    start = end;
                    current = !current;
                }
                start + k
            }
        }
    }
}

impl HybridBitVec {
    /// Encode the first `len` bits, least significant bit first in each word.
    /// Extra words and unused high bits of the last word are ignored.
    ///
    /// # Panics
    /// If the slice has fewer than `len` bits.
    pub fn from_words(words: &[u64], len: usize) -> Self {
        let words = &words[..len.div_ceil(64)];
        let mut groups = Vec::with_capacity(len.div_ceil(STRIDE));
        let mut headers = Vec::with_capacity(len.div_ceil(BLOCK));
        let mut data = Vec::new();
        let mut samples = [Vec::new(), Vec::new()];
        let mut total = 0;
        for (g, group) in words.chunks(STRIDE / 64).enumerate() {
            groups.push([total as u64, data.len() as u64]);
            for chunk in group.chunks(4) {
                let mut block = [0; 4];
                block[..chunk.len()].copy_from_slice(chunk);
                let left = len - headers.len() * BLOCK;
                if left < BLOCK && !left.is_multiple_of(64) {
                    block[left / 64] &= (1 << (left % 64)) - 1;
                }
                let h = encode(block, &mut data);
                headers.push(h);
                total += ones(h);
            }
            // Exclude padding zeros from the final sample directory.
            let end = (g * STRIDE).saturating_add(STRIDE).min(len);
            samples[0].resize((end - total).div_ceil(STRIDE), g as u64);
            samples[1].resize(total.div_ceil(STRIDE), g as u64);
        }
        data.shrink_to_fit();
        Self {
            len,
            ones: total,
            groups: groups.into(),
            headers: headers.into(),
            data: data.into(),
            samples: samples.map(SharedSlice::from),
        }
    }

    /// Number of logical bits, excluding padding.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether there are no bits.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Total number of set bits.
    pub fn count_ones(&self) -> usize {
        self.ones
    }

    /// Total number of clear bits.
    pub fn count_zeros(&self) -> usize {
        self.len - self.ones
    }

    /// Bytes in the payload and directories, excluding image padding.
    pub fn memory_bytes(&self) -> usize {
        size_of_val(&self.groups[..])
            + size_of_val(&self.headers[..])
            + self.data.len()
            + self
                .samples
                .iter()
                .map(|s| size_of_val(&s[..]))
                .sum::<usize>()
    }

    fn decode(&self, header: u16, offset: usize) -> Block<'_> {
        let n = bytes(header);
        let data = &self.data[offset..offset + n];
        let flag = header >> 15 != 0;
        let count = ones(header);
        if n == 32 {
            Block::Plain(data)
        } else if n == count.min(BLOCK - count) {
            Block::Minority(flag, data)
        } else {
            Block::Runs(flag, data)
        }
    }

    // No more than 15 headers precede this block in its group.
    fn locate(&self, i: usize) -> (usize, Block<'_>) {
        let block = i / BLOCK;
        let [rank, offset] = self.groups[block / GROUP];
        let (mut rank, mut offset) = (rank as usize, offset as usize);
        for &h in &self.headers[block / GROUP * GROUP..block] {
            rank += ones(h);
            offset += bytes(h);
        }
        (rank, self.decode(self.headers[block], offset))
    }

    /// Read the bit at `i`, or `None` for an out-of-bounds position.
    pub fn get(&self, i: usize) -> Option<bool> {
        (i < self.len).then(|| self.locate(i).1.get(i % BLOCK))
    }

    // A wavelet descent needs both the branch and the position within it.
    // Locate the block once so both answers share the header walk.
    pub(crate) fn bit_and_rank1(&self, i: usize) -> (bool, usize) {
        let (before, block) = self.locate(i);
        let offset = i % BLOCK;
        (block.get(offset), before + block.rank1(offset))
    }

    /// Count ones strictly before `end`. Positions past the end are clamped.
    pub fn rank1(&self, end: usize) -> usize {
        if end >= self.len {
            return self.ones;
        }
        let (before, block) = self.locate(end);
        before + block.rank1(end % BLOCK)
    }

    /// Count zeros strictly before `end`. Positions past the end are clamped.
    pub fn rank0(&self, end: usize) -> usize {
        self.len.min(end) - self.rank1(end)
    }

    /// Position of the `k`-th one, counting from zero, or `None` if absent.
    pub fn select1(&self, k: usize) -> Option<usize> {
        self.select(true, k)
    }

    /// Position of the `k`-th zero, counting from zero, or `None` if absent.
    pub fn select0(&self, k: usize) -> Option<usize> {
        self.select(false, k)
    }

    fn select(&self, bit: bool, k: usize) -> Option<usize> {
        let total = if bit { self.ones } else { self.count_zeros() };
        if k >= total {
            return None;
        }
        let samples = &self.samples[bit as usize];
        let sample = k / STRIDE;
        let mut lo = samples[sample] as usize;
        let mut hi = samples
            .get(sample + 1)
            .map_or(self.groups.len(), |&g| g as usize + 1);
        let before = |g: usize| {
            let n = self.groups[g][0] as usize;
            if bit { n } else { g * STRIDE - n }
        };
        // Long regions without this bit create equal prefixes. Find the
        // rightmost prefix <= k, including the next sample's group.
        while hi.saturating_sub(lo) > 1 {
            let mid = lo.midpoint(hi);
            if before(mid) <= k {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let mut left = k - before(lo);
        let mut offset = self.groups[lo][1] as usize;
        let first = lo * GROUP;
        for (j, &h) in self.headers[first..].iter().take(GROUP).enumerate() {
            let count = if bit { ones(h) } else { BLOCK - ones(h) };
            if left < count {
                return Some((first + j) * BLOCK + self.decode(h, offset).select(bit, left));
            }
            left -= count;
            offset += bytes(h);
        }
        unreachable!("invalid select directory")
    }
}

impl Mappable for HybridBitVec {
    const KIND: [u8; 4] = *b"HBV1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.len as u64);
        out.word(self.ones as u64);
        out.word(self.data.len() as u64);
        out.slice(&self.groups);
        out.slice(&self.headers);
        out.slice(&self.data);
        for s in &self.samples {
            out.slice(s);
        }
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = from.size()?;
        let ones = from.size()?;
        let size = from.size()?;
        if ones > len || size > len.div_ceil(BLOCK) * 32 {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            len,
            ones,
            groups: from.slice(len.div_ceil(STRIDE))?,
            headers: from.slice(len.div_ceil(BLOCK))?,
            data: from.slice(size)?,
            samples: [
                from.slice((len - ones).div_ceil(STRIDE))?,
                from.slice(ones.div_ceil(STRIDE))?,
            ],
        })
    }
}
