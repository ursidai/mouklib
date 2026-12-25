//! Native Rust implementation of Meta's **F14** 14-way SIMD open-addressing hash tables.
//!
//! # Why F14 over SwissTable (`hashbrown` / `std::HashMap`)?
//!
//! 1. **Zero Tombstones:** SwissTable marks deleted slots with a `DELETED` tombstone byte when
//!    the group is full; under sustained insert/delete churn, tombstones accumulate, lengthen
//!    probe chains, and force full-table rehashes even when `len` never grows. F14 instead
//!    maintains a saturating 8-bit `overflow_count` per 14-slot chunk: deleting an overflowed
//!    key decrements `overflow_count` along its probe path and clears its slot cleanly to
//!    `EMPTY` (`0x00`), making slots immediately reusable with **zero tombstone buildup**.
//! 2. **14-way SIMD Parallel Filtering:** Each chunk starts with a 16-byte aligned header
//!    (`[tags: 14 bytes | occupied: 1 byte | overflow_count: 1 byte]`). On `x86_64`, matching
//!    all 14 slots against a 7-bit hash tag takes 3 SSE2 instructions (`movdqa` + `pcmpeqb` +
//!    `pmovmskb`).
//! 3. **Two Specialized Memory Layouts:**
//!    - [`F14ValueMap`] / [`F14Set`]: Flat inline `(K, V)` storage inside 14-slot chunks for
//!      maximum locality on small-to-medium values.
//!    - [`F14VectorMap`]: Separates a tiny 14-way SIMD `u32` index from a dense contiguous
//!      `Vec<(K, V)>`, providing $O(1)$ hash lookup, $O(1)$ swap-remove, sequential RAM-bandwidth
//!      iteration, and massive memory savings when `size_of::<(K, V)>()` is large.
//! 4. **Built-in AMAC Batch Probing:** Both maps expose `get_batch` / `get_batch_with` powered
//!    by [`crate::amac`], overlapping 16 independent DRAM lookups simultaneously.

pub mod ordered_map;
pub mod value_map;
pub mod vector_map;

pub use ordered_map::F14OrderedMap;
pub use value_map::{F14Set, F14ValueMap};
pub use vector_map::F14VectorMap;

/// Number of key slots per F14 chunk (matches Meta Folly's 14-way chunk geometry).
pub(crate) const CHUNK_CAPACITY: usize = 14;

/// Maximum load per chunk before growing (`9 / 14 = 64.3%`).
///
/// Keeping chunk load below ~65% prevents Poisson chunk saturation under sustained
/// random delete/insert churn, ensuring almost all lookups and inserts finish on the
/// single-chunk fast path without cascading overflow chains.
pub(crate) const MAX_LOAD_PER_CHUNK: usize = 9;

/// Bitmask covering the 14 valid tag positions (bits `0..14`).
#[cfg(target_arch = "x86_64")]
pub(crate) const FULL_SLOT_MASK: u32 = (1u32 << CHUNK_CAPACITY) - 1; // 0x3FFF

/// Saturating ceiling for per-chunk overflow counter. Once saturated at `255`, the counter
/// becomes sticky until the next table rehash so we can never undercount live overflows.
pub(crate) const OVERFLOW_SATURATED: u8 = u8::MAX;

/// Extract a non-zero 7-bit hash tag (`0x80..=0xFF`) from the top bits of a 64-bit hash.
#[inline(always)]
pub(crate) const fn make_tag(hash: u64) -> u8 {
    ((hash >> 57) as u8) | 0x80
}

/// Derive an odd double-hashing chunk stride from independent upper hash bits.
/// Because `stride` is always odd and `num_chunks` is always a power of 2, the probe sequence
/// `(home + k * stride) & mask` is mathematically guaranteed to visit every chunk in the table.
#[inline(always)]
pub(crate) const fn make_stride(hash: u64) -> usize {
    (((hash >> 40) as usize) << 1) | 1
}

/// 16-byte SIMD-aligned F14 chunk metadata header.
///
/// Layout:
/// - `tags[0..14]`: `0x00` = empty, `0x80..=0xFF` = occupied with 7-bit hash tag.
/// - `occupied`: count of occupied slots in this chunk (`0..=14`).
/// - `overflow_count`: saturating count of live entries whose probe sequence skipped this chunk.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub(crate) struct ChunkHeader {
    pub(crate) tags: [u8; CHUNK_CAPACITY],
    pub(crate) occupied: u8,
    pub(crate) overflow_count: u8,
}

const _: () = assert!(core::mem::size_of::<ChunkHeader>() == 16);
const _: () = assert!(core::mem::align_of::<ChunkHeader>() == 16);

impl ChunkHeader {
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            tags: [0u8; CHUNK_CAPACITY],
            occupied: 0,
            overflow_count: 0,
        }
    }

    /// Return a 14-bit mask where bit `i` is 1 iff `self.tags[i] == tag`.
    /// Uses SSE2 16-byte parallel compare on `x86_64`, NEON/SWAR fallback elsewhere.
    #[inline(always)]
    pub(crate) fn match_tag(&self, tag: u8) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `ChunkHeader` is `#[repr(C, align(16))]` with size 16 bytes,
            // and SSE2 is baseline on all `x86_64` targets.
            unsafe {
                use core::arch::x86_64::*;
                let ctrl = _mm_load_si128((self as *const Self).cast::<__m128i>());
                let needle = _mm_set1_epi8(tag as i8);
                let cmp = _mm_cmpeq_epi8(ctrl, needle);
                (_mm_movemask_epi8(cmp) as u32) & FULL_SLOT_MASK
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut mask = 0u32;
            let mut i = 0;
            while i < CHUNK_CAPACITY {
                if self.tags[i] == tag {
                    mask |= 1u32 << i;
                }
                i += 1;
            }
            mask
        }
    }

    /// Return a 14-bit mask of all empty slots (`tag == 0`).
    #[inline(always)]
    pub(crate) fn match_empty(&self) -> u32 {
        self.match_tag(0)
    }

    /// Return a 14-bit mask of all occupied slots (MSB set: `tag >= 0x80`).
    #[inline(always)]
    pub(crate) fn match_occupied(&self) -> u32 {
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `ChunkHeader` is 16-byte aligned and 16 bytes wide; SSE2 is baseline.
            unsafe {
                use core::arch::x86_64::*;
                let ctrl = _mm_load_si128((self as *const Self).cast::<__m128i>());
                (_mm_movemask_epi8(ctrl) as u32) & FULL_SLOT_MASK
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let mut mask = 0u32;
            let mut i = 0;
            while i < CHUNK_CAPACITY {
                if (self.tags[i] & 0x80) != 0 {
                    mask |= 1u32 << i;
                }
                i += 1;
            }
            mask
        }
    }

    /// Index of the first empty slot (`0..14`), or `None` if all 14 slots are full.
    #[inline(always)]
    pub(crate) fn first_empty_slot(&self) -> Option<usize> {
        if self.occupied as usize == CHUNK_CAPACITY {
            return None;
        }
        let mask = self.match_empty();
        debug_assert!(mask != 0);
        Some(mask.trailing_zeros() as usize)
    }

    #[inline(always)]
    pub(crate) fn inc_overflow(&mut self) {
        self.overflow_count = self.overflow_count.saturating_add(1);
    }

    #[inline(always)]
    pub(crate) fn dec_overflow(&mut self) {
        if self.overflow_count < OVERFLOW_SATURATED {
            debug_assert!(self.overflow_count > 0);
            self.overflow_count -= 1;
        }
    }

    #[inline(always)]
    pub(crate) const fn has_overflow(&self) -> bool {
        self.overflow_count != 0
    }
}

/// Compute the power-of-2 chunk count needed to hold `desired_items` at <= 64.3% load.
#[inline(always)]
pub(crate) fn chunks_for_capacity(desired_items: usize) -> usize {
    if desired_items == 0 {
        return 0;
    }
    let min_chunks = desired_items.div_ceil(MAX_LOAD_PER_CHUNK);
    min_chunks.next_power_of_two()
}
