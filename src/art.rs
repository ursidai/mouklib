//! [`ArtMap`]: High-performance Tagged-Pointer Optimistic Adaptive Radix Tree
//! (Leis et al., ICDE 2013) with 64-byte cache-line `Node4`, SSE2 SIMD `Node16`,
//! single-allocation trailing-key leaves, arbitrary prefix-key support, zero-allocation
//! range/prefix iterators, and AMAC batch lookup.
//!
//! # Micro-Architectural Design
//! - **8-Byte Strict-Provenance Tagged `NodePtr`:** Encodes node type (`Leaf = 0`, `N4 = 1`,
//!   `N16 = 2`, `N48 = 3`, `N256 = 4`) in the bottom 3 bits of 8/64-byte aligned pointers via
//!   strict-provenance `addr` / `map_addr` operations — halving child-pointer footprint vs
//!   16-byte `Option<Box<Enum>>` and removing tag masking on `Leaf` dereferences.
//! - **Cache-Line `Node4` (64 B) & Compact `Node16` (192 B):** Every inner node starts with a
//!   common 24-byte `InnerHeader` (`exact_leaf`, 8-byte inline `prefix`, `prefix_len`,
//!   `num_children`). `Node4` fits in a **single 64-byte cache line**; `Node16` packs its
//!   header, all 16 SSE2 key bytes, and its first 3 child pointers into Cache Line 0.
//! - **Single-Allocation Trailing-Key `Leaf`:** Key bytes are stored contiguously right after
//!   `LeafHeader<V>` in one allocation — eliminating the extra `Box<[u8]>` pointer chase on
//!   every lookup and reusing existing leaves in-place on splits.
//! - **Hybrid Optimistic Path Compression:** Prefixes `<= 8` bytes are verified branchlessly
//!   in a single masked `u64` XOR; longer prefixes skip directly to the child and verify the
//!   full key once at the leaf via inline SSE2 comparison (`fast_bytes_eq`), with zero heap
//!   allocations for inner-node prefixes.
//! - **Zero-Allocation MemTable Iterators:** [`ArtMap::iter`], [`ArtMap::range`], and
//!   [`ArtMap::prefix_iter`] use an inline 32-frame stack and yield `(&[u8], &V)` directly
//!   from each leaf with zero key copying.

use core::alloc::Layout;
use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::{Bound, RangeBounds};
use core::ptr::{self, NonNull};

use crate::amac::{AmacJob, DEFAULT_LANES, Step, run_amac_into, run_amac_vec};
use crate::prefetch::prefetch_read_l1;

// ============================================================================
// Tagged Strict-Provenance Node Pointer (8 bytes)
// ============================================================================

const TAG_MASK: usize = 0b111;
const TAG_LEAF: usize = 0;
const TAG_N4: usize = 1;
const TAG_N16: usize = 2;
const TAG_N48: usize = 3;
const TAG_N256: usize = 4;

const MAX_INLINE_PREFIX: usize = 8;
const EMPTY_IDX48: u8 = 0xFF;

#[repr(transparent)]
#[derive(Copy, Clone, PartialEq, Eq)]
struct NodePtr(*mut u8);

impl NodePtr {
    #[inline(always)]
    const fn null() -> Self {
        Self(ptr::null_mut())
    }

    #[inline(always)]
    fn is_null(self) -> bool {
        self.0.is_null()
    }

    #[inline(always)]
    fn tag(self) -> usize {
        debug_assert!(!self.0.is_null());
        self.0.addr() & TAG_MASK
    }

    #[inline(always)]
    fn untagged(self) -> *mut u8 {
        self.0.map_addr(|a| a & !TAG_MASK)
    }

    #[inline(always)]
    fn from_leaf<V>(ptr: *mut LeafHeader<V>) -> Self {
        debug_assert!(!ptr.is_null());
        debug_assert_eq!(ptr.addr() & TAG_MASK, TAG_LEAF);
        Self(ptr.cast::<u8>())
    }

    #[inline(always)]
    fn from_inner<T>(ptr: *mut T, tag: usize) -> Self {
        debug_assert!(!ptr.is_null());
        debug_assert_eq!(ptr.addr() & TAG_MASK, 0);
        debug_assert!(tag <= TAG_N256 && tag != TAG_LEAF);
        Self(ptr.cast::<u8>().map_addr(|a| a | tag))
    }

    /// SAFETY: `self` must be a valid non-null `TAG_LEAF` pointer for `V`.
    #[inline(always)]
    unsafe fn as_leaf<'a, V>(self) -> &'a LeafHeader<V> {
        debug_assert!(!self.is_null() && self.tag() == TAG_LEAF);
        unsafe { &*self.0.cast::<LeafHeader<V>>() }
    }

    /// SAFETY: `self` must be a valid non-null `TAG_LEAF` pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_leaf_mut<'a, V>(self) -> &'a mut LeafHeader<V> {
        debug_assert!(!self.is_null() && self.tag() == TAG_LEAF);
        unsafe { &mut *self.0.cast::<LeafHeader<V>>() }
    }

    /// SAFETY: `self` must be a valid non-null inner node pointer (`TAG_N4..=TAG_N256`).
    #[inline(always)]
    unsafe fn as_header<'a>(self) -> &'a InnerHeader {
        debug_assert!(!self.is_null() && self.tag() != TAG_LEAF);
        unsafe { &*self.untagged().cast::<InnerHeader>() }
    }

    /// SAFETY: `self` must be a valid non-null inner node pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_header_mut<'a>(self) -> &'a mut InnerHeader {
        debug_assert!(!self.is_null() && self.tag() != TAG_LEAF);
        unsafe { &mut *self.untagged().cast::<InnerHeader>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N4` pointer.
    #[inline(always)]
    unsafe fn as_n4<'a>(self) -> &'a Node4 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N4);
        unsafe { &*self.untagged().cast::<Node4>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N4` pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_n4_mut<'a>(self) -> &'a mut Node4 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N4);
        unsafe { &mut *self.untagged().cast::<Node4>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N16` pointer.
    #[inline(always)]
    unsafe fn as_n16<'a>(self) -> &'a Node16 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N16);
        unsafe { &*self.untagged().cast::<Node16>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N16` pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_n16_mut<'a>(self) -> &'a mut Node16 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N16);
        unsafe { &mut *self.untagged().cast::<Node16>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N48` pointer.
    #[inline(always)]
    unsafe fn as_n48<'a>(self) -> &'a Node48 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N48);
        unsafe { &*self.untagged().cast::<Node48>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N48` pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_n48_mut<'a>(self) -> &'a mut Node48 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N48);
        unsafe { &mut *self.untagged().cast::<Node48>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N256` pointer.
    #[inline(always)]
    unsafe fn as_n256<'a>(self) -> &'a Node256 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N256);
        unsafe { &*self.untagged().cast::<Node256>() }
    }

    /// SAFETY: `self` must be a valid `TAG_N256` pointer with exclusive access.
    #[inline(always)]
    unsafe fn as_n256_mut<'a>(self) -> &'a mut Node256 {
        debug_assert!(!self.is_null() && self.tag() == TAG_N256);
        unsafe { &mut *self.untagged().cast::<Node256>() }
    }
}

// ============================================================================
// Single-Allocation Trailing-Key Leaf
// ============================================================================

#[repr(C)]
struct LeafHeader<V> {
    key_len: u32,
    value: V,
    // Followed immediately at byte offset `size_of::<LeafHeader<V>>()` by `[u8; key_len]`.
}

#[inline(always)]
fn leaf_layout<V>(key_len: usize) -> Layout {
    let hdr_size = core::mem::size_of::<LeafHeader<V>>();
    let align = core::mem::align_of::<LeafHeader<V>>().max(8);
    let total = hdr_size
        .checked_add(key_len)
        .expect("ArtMap key exceeds maximum allocation size");
    Layout::from_size_align(total, align)
        .expect("ArtMap leaf layout overflow")
        .pad_to_align()
}

fn alloc_leaf<V>(key: &[u8], value: V) -> NodePtr {
    let key_len: u32 = key
        .len()
        .try_into()
        .expect("ArtMap key length exceeds u32::MAX");
    let layout = leaf_layout::<V>(key.len());
    // SAFETY: `layout.size() >= size_of::<LeafHeader<V>>() >= 4 > 0`.
    let raw = unsafe { std::alloc::alloc(layout) };
    let Some(nn) = NonNull::new(raw) else {
        std::alloc::handle_alloc_error(layout);
    };
    let hdr = nn.as_ptr().cast::<LeafHeader<V>>();
    // SAFETY: `hdr` is properly aligned to `align_of::<LeafHeader<V>>().max(8)`
    // and `raw + size_of::<LeafHeader<V>>()` has `key.len()` writable bytes.
    unsafe {
        ptr::write(hdr, LeafHeader { key_len, value });
        if !key.is_empty() {
            let dst = raw.add(core::mem::size_of::<LeafHeader<V>>());
            ptr::copy_nonoverlapping(key.as_ptr(), dst, key.len());
        }
    }
    NodePtr::from_leaf(hdr)
}

/// Deallocate a leaf and drop its stored `V` (unwind-safe even if `V::drop` panics).
///
/// SAFETY: `leaf_ptr` must be a live owned `TAG_LEAF` pointer for `V`.
unsafe fn drop_leaf<V>(leaf_ptr: NodePtr) {
    struct DeallocGuard(*mut u8, Layout);
    impl Drop for DeallocGuard {
        fn drop(&mut self) {
            unsafe { std::alloc::dealloc(self.0, self.1) };
        }
    }
    debug_assert!(!leaf_ptr.is_null() && leaf_ptr.tag() == TAG_LEAF);
    let hdr = leaf_ptr.0.cast::<LeafHeader<V>>();
    let key_len = unsafe { (*hdr).key_len as usize };
    let _guard = DeallocGuard(leaf_ptr.0, leaf_layout::<V>(key_len));
    unsafe { ptr::drop_in_place(ptr::addr_of_mut!((*hdr).value)) };
}

/// Move `V` out of a leaf and deallocate the leaf storage.
///
/// SAFETY: `leaf_ptr` must be a live owned `TAG_LEAF` pointer for `V`.
unsafe fn take_leaf_value<V>(leaf_ptr: NodePtr) -> V {
    debug_assert!(!leaf_ptr.is_null() && leaf_ptr.tag() == TAG_LEAF);
    let hdr = leaf_ptr.0.cast::<LeafHeader<V>>();
    let key_len = unsafe { (*hdr).key_len as usize };
    let val = unsafe { ptr::read(ptr::addr_of!((*hdr).value)) };
    unsafe { std::alloc::dealloc(leaf_ptr.0, leaf_layout::<V>(key_len)) };
    val
}

impl<V> LeafHeader<V> {
    #[inline(always)]
    fn key(&self) -> &[u8] {
        let len = self.key_len as usize;
        // SAFETY: `alloc_leaf` writes `key_len` initialized bytes immediately after `LeafHeader<V>`.
        unsafe {
            let base = (self as *const Self)
                .cast::<u8>()
                .add(core::mem::size_of::<Self>());
            core::slice::from_raw_parts(base, len)
        }
    }
}

// ============================================================================
// Fast Inline Byte Operations (Zero `memcmp` PLT Overhead)
// ============================================================================

#[inline(always)]
fn fast_bytes_eq(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let pa = a.as_ptr();
    let pb = b.as_ptr();
    // SAFETY: all reads are strictly within `0..n` of `a` and `b`.
    unsafe {
        if n < 8 {
            if n >= 4 {
                let a0 = pa.cast::<u32>().read_unaligned();
                let b0 = pb.cast::<u32>().read_unaligned();
                let a1 = pa.add(n - 4).cast::<u32>().read_unaligned();
                let b1 = pb.add(n - 4).cast::<u32>().read_unaligned();
                return (a0 == b0) & (a1 == b1);
            }
            if n >= 2 {
                let a0 = pa.cast::<u16>().read_unaligned();
                let b0 = pb.cast::<u16>().read_unaligned();
                let a1 = pa.add(n - 2).cast::<u16>().read_unaligned();
                let b1 = pb.add(n - 2).cast::<u16>().read_unaligned();
                return (a0 == b0) & (a1 == b1);
            }
            return n == 0 || *pa == *pb;
        }
        if n <= 16 {
            let a0 = pa.cast::<u64>().read_unaligned();
            let b0 = pb.cast::<u64>().read_unaligned();
            let a1 = pa.add(n - 8).cast::<u64>().read_unaligned();
            let b1 = pb.add(n - 8).cast::<u64>().read_unaligned();
            return (a0 == b0) & (a1 == b1);
        }
        #[cfg(target_arch = "x86_64")]
        {
            use core::arch::x86_64::*;
            let mut i = 0usize;
            while i + 16 <= n {
                let va = _mm_loadu_si128(pa.add(i).cast::<__m128i>());
                let vb = _mm_loadu_si128(pb.add(i).cast::<__m128i>());
                if _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) != 0xFFFF {
                    return false;
                }
                i += 16;
            }
            let va = _mm_loadu_si128(pa.add(n - 16).cast::<__m128i>());
            let vb = _mm_loadu_si128(pb.add(n - 16).cast::<__m128i>());
            _mm_movemask_epi8(_mm_cmpeq_epi8(va, vb)) == 0xFFFF
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            a == b
        }
    }
}

/// Fast check that `rem[..check] == hdr_prefix[..check]` where `1 <= check <= 8` and `rem.len() >= check`.
#[inline(always)]
fn fast_prefix_match(rem: &[u8], hdr_prefix: &[u8; MAX_INLINE_PREFIX], check: usize) -> bool {
    debug_assert!((1..=MAX_INLINE_PREFIX).contains(&check) && rem.len() >= check);
    if rem.len() >= 8 {
        // SAFETY: `rem.len() >= 8`, so unaligned 8-byte read is in-bounds.
        let a = unsafe { rem.as_ptr().cast::<u64>().read_unaligned() };
        let b = u64::from_ne_bytes(*hdr_prefix);
        #[cfg(target_endian = "little")]
        let mask = u64::MAX >> ((8 - check) * 8);
        #[cfg(target_endian = "big")]
        let mask = u64::MAX << ((8 - check) * 8);
        ((a ^ b) & mask) == 0
    } else {
        // SAFETY: `check <= rem.len() < 8`.
        unsafe {
            fast_bytes_eq(
                rem.get_unchecked(..check),
                hdr_prefix.get_unchecked(..check),
            )
        }
    }
}

#[inline(always)]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n <= a.len(), b.len()`.
        let wa = unsafe { a.as_ptr().add(i).cast::<u64>().read_unaligned() };
        let wb = unsafe { b.as_ptr().add(i).cast::<u64>().read_unaligned() };
        let diff = wa ^ wb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            return i + (diff.trailing_zeros() as usize >> 3);
            #[cfg(target_endian = "big")]
            return i + (diff.leading_zeros() as usize >> 3);
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

// ============================================================================
// Common 24-Byte Inner Header + 4 Cache-Aligned Adaptive Node Types
// ============================================================================

#[repr(C)]
#[derive(Copy, Clone)]
struct InnerHeader {
    exact_leaf: NodePtr, // 0..8: leaf for key terminating at this node (usually null)
    prefix: [u8; MAX_INLINE_PREFIX], // 8..16: first min(prefix_len, 8) bytes inline (8B aligned)
    prefix_len: u32,     // 16..20: total compressed prefix length
    num_children: u16,   // 20..22: 0..=256
    _pad: u16,           // 22..24
}

impl InnerHeader {
    #[inline(always)]
    fn new(prefix_bytes: &[u8], exact_leaf: NodePtr) -> Self {
        let mut prefix = [0u8; MAX_INLINE_PREFIX];
        let copy_len = prefix_bytes.len().min(MAX_INLINE_PREFIX);
        prefix[..copy_len].copy_from_slice(&prefix_bytes[..copy_len]);
        Self {
            exact_leaf,
            prefix,
            prefix_len: prefix_bytes
                .len()
                .try_into()
                .expect("ArtMap prefix length exceeds u32::MAX"),
            num_children: 0,
            _pad: 0,
        }
    }

    #[inline(always)]
    fn set_prefix_from(&mut self, prefix_len: usize, first_bytes: &[u8]) {
        let mut prefix = [0u8; MAX_INLINE_PREFIX];
        let copy_len = first_bytes.len().min(MAX_INLINE_PREFIX).min(prefix_len);
        prefix[..copy_len].copy_from_slice(&first_bytes[..copy_len]);
        self.prefix = prefix;
        self.prefix_len = prefix_len
            .try_into()
            .expect("ArtMap prefix length exceeds u32::MAX");
    }
}

/// Exact 64-byte single-cache-line inner node (up to 4 sorted children).
#[repr(C, align(64))]
struct Node4 {
    header: InnerHeader,    // 0..24
    keys: [u8; 4],          // 24..28
    _pad: [u8; 4],          // 28..32
    children: [NodePtr; 4], // 32..64
}

const _: () = assert!(core::mem::size_of::<Node4>() == 64);

impl Node4 {
    #[inline]
    fn alloc(header: InnerHeader) -> NodePtr {
        let b = Box::new(Self {
            header,
            keys: [0; 4],
            _pad: [0; 4],
            children: [NodePtr::null(); 4],
        });
        NodePtr::from_inner(Box::into_raw(b), TAG_N4)
    }

    #[inline(always)]
    fn find_slot(&self, byte: u8) -> Option<usize> {
        let n = self.header.num_children as usize;
        // SAFETY: `n <= 4`.
        (0..n).find(|&i| unsafe { *self.keys.get_unchecked(i) } == byte)
    }

    #[inline(always)]
    fn find_child(&self, byte: u8) -> NodePtr {
        let n = self.header.num_children as usize;
        for i in 0..n {
            // SAFETY: `i < n <= 4`.
            if unsafe { *self.keys.get_unchecked(i) } == byte {
                return unsafe { *self.children.get_unchecked(i) };
            }
        }
        NodePtr::null()
    }

    #[inline(always)]
    fn insert_child(&mut self, byte: u8, child: NodePtr) {
        let n = self.header.num_children as usize;
        debug_assert!(n < 4);
        let mut pos = 0;
        while pos < n && self.keys[pos] < byte {
            pos += 1;
        }
        for i in (pos..n).rev() {
            self.keys[i + 1] = self.keys[i];
            self.children[i + 1] = self.children[i];
        }
        self.keys[pos] = byte;
        self.children[pos] = child;
        self.header.num_children += 1;
    }

    #[inline(always)]
    fn remove_child(&mut self, byte: u8) -> NodePtr {
        let Some(pos) = self.find_slot(byte) else {
            return NodePtr::null();
        };
        let removed = self.children[pos];
        let n = self.header.num_children as usize;
        for i in pos..n - 1 {
            self.keys[i] = self.keys[i + 1];
            self.children[i] = self.children[i + 1];
        }
        self.children[n - 1] = NodePtr::null();
        self.header.num_children -= 1;
        removed
    }
}

/// Compact 192-byte SSE2 SIMD inner node (up to 16 sorted children).
/// Header + all 16 key bytes + first 3 child pointers live together in Cache Line 0!
#[repr(C, align(64))]
struct Node16 {
    header: InnerHeader,     // 0..24
    keys: [u8; 16],          // 24..40 (entirely within Cache Line 0)
    children: [NodePtr; 16], // 40..168 (children 0..3 inside Cache Line 0!)
}

const _: () = assert!(core::mem::size_of::<Node16>() == 192);

impl Node16 {
    #[inline]
    fn alloc(header: InnerHeader) -> NodePtr {
        let b = Box::new(Self {
            header,
            keys: [0; 16],
            children: [NodePtr::null(); 16],
        });
        NodePtr::from_inner(Box::into_raw(b), TAG_N16)
    }

    #[inline(always)]
    fn find_slot(&self, byte: u8) -> Option<usize> {
        let n = self.header.num_children as usize;
        if n == 0 {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `self.keys` is 16 contiguous bytes; SSE2 is baseline on x86_64.
            let mask = unsafe {
                use core::arch::x86_64::*;
                let v = _mm_loadu_si128(self.keys.as_ptr().cast::<__m128i>());
                let q = _mm_set1_epi8(byte as i8);
                let cmp = _mm_cmpeq_epi8(v, q);
                let valid = (1u32 << n) - 1;
                (_mm_movemask_epi8(cmp) as u32) & valid
            };
            if mask != 0 {
                Some(mask.trailing_zeros() as usize)
            } else {
                None
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.keys[..n].iter().position(|&k| k == byte)
        }
    }

    #[inline(always)]
    fn find_child(&self, byte: u8) -> NodePtr {
        match self.find_slot(byte) {
            // SAFETY: `find_slot` returns `i < n <= 16`.
            Some(i) => unsafe { *self.children.get_unchecked(i) },
            None => NodePtr::null(),
        }
    }

    #[inline(always)]
    fn insert_child(&mut self, byte: u8, child: NodePtr) {
        let n = self.header.num_children as usize;
        debug_assert!(n < 16);
        let mut pos = 0;
        while pos < n && self.keys[pos] < byte {
            pos += 1;
        }
        for i in (pos..n).rev() {
            self.keys[i + 1] = self.keys[i];
            self.children[i + 1] = self.children[i];
        }
        self.keys[pos] = byte;
        self.children[pos] = child;
        self.header.num_children += 1;
    }

    #[inline(always)]
    fn remove_child(&mut self, byte: u8) -> NodePtr {
        let Some(pos) = self.find_slot(byte) else {
            return NodePtr::null();
        };
        let removed = self.children[pos];
        let n = self.header.num_children as usize;
        for i in pos..n - 1 {
            self.keys[i] = self.keys[i + 1];
            self.children[i] = self.children[i + 1];
        }
        self.children[n - 1] = NodePtr::null();
        self.header.num_children -= 1;
        removed
    }
}

/// Compact 704-byte indexed inner node (up to 48 children, O(1) free-slot bitmask).
#[repr(C, align(64))]
struct Node48 {
    header: InnerHeader,     // 0..24
    occupied_mask: u64,      // 24..32 (low 48 bits track occupied child slots)
    child_index: [u8; 256],  // 32..288
    children: [NodePtr; 48], // 288..672
}

const _: () = assert!(core::mem::size_of::<Node48>() == 704);

impl Node48 {
    #[inline]
    fn alloc(header: InnerHeader) -> NodePtr {
        let b = Box::new(Self {
            header,
            occupied_mask: 0,
            child_index: [EMPTY_IDX48; 256],
            children: [NodePtr::null(); 48],
        });
        NodePtr::from_inner(Box::into_raw(b), TAG_N48)
    }

    #[inline(always)]
    fn find_child(&self, byte: u8) -> NodePtr {
        let idx = self.child_index[byte as usize];
        if idx == EMPTY_IDX48 {
            NodePtr::null()
        } else {
            // SAFETY: valid `child_index` entries are always `< 48`.
            unsafe { *self.children.get_unchecked(idx as usize) }
        }
    }

    #[inline(always)]
    fn insert_child(&mut self, byte: u8, child: NodePtr) {
        debug_assert!(self.header.num_children < 48);
        let slot = (!self.occupied_mask).trailing_zeros() as usize;
        debug_assert!(slot < 48);
        self.occupied_mask |= 1u64 << slot;
        self.child_index[byte as usize] = slot as u8;
        self.children[slot] = child;
        self.header.num_children += 1;
    }

    #[inline(always)]
    fn remove_child(&mut self, byte: u8) -> NodePtr {
        let idx = self.child_index[byte as usize];
        if idx == EMPTY_IDX48 {
            return NodePtr::null();
        }
        self.child_index[byte as usize] = EMPTY_IDX48;
        self.occupied_mask &= !(1u64 << idx);
        let removed = self.children[idx as usize];
        self.children[idx as usize] = NodePtr::null();
        self.header.num_children -= 1;
        removed
    }

    /// Find the smallest byte `>= start_byte` with a valid child using SSE2 16-byte skips.
    #[inline(always)]
    fn next_occupied_byte(&self, start_byte: usize) -> Option<(u8, NodePtr)> {
        if start_byte >= 256 {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `child_index` has 256 bytes; aligned chunk starts are multiples of 16.
            unsafe {
                use core::arch::x86_64::*;
                let empty = _mm_set1_epi8(EMPTY_IDX48 as i8);
                let mut base = start_byte & !15;
                let mut skip_mask = (!0u32) << (start_byte & 15);
                while base < 256 {
                    let v = _mm_loadu_si128(self.child_index.as_ptr().add(base).cast::<__m128i>());
                    let eq_empty = _mm_movemask_epi8(_mm_cmpeq_epi8(v, empty)) as u32;
                    let occupied = (!eq_empty) & 0xFFFF & skip_mask;
                    if occupied != 0 {
                        let b = base + occupied.trailing_zeros() as usize;
                        let idx = *self.child_index.get_unchecked(b) as usize;
                        return Some((b as u8, *self.children.get_unchecked(idx)));
                    }
                    base += 16;
                    skip_mask = 0xFFFF;
                }
            }
            None
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            for b in start_byte..256 {
                let idx = self.child_index[b];
                if idx != EMPTY_IDX48 {
                    return Some((b as u8, self.children[idx as usize]));
                }
            }
            None
        }
    }

    #[inline(always)]
    fn last_occupied_child(&self) -> NodePtr {
        for b in (0..256).rev() {
            let idx = self.child_index[b];
            if idx != EMPTY_IDX48 {
                return self.children[idx as usize];
            }
        }
        NodePtr::null()
    }
}

/// Direct-indexed 2,112-byte inner node (49..=256 children).
#[repr(C, align(64))]
struct Node256 {
    header: InnerHeader,      // 0..24
    children: [NodePtr; 256], // 24..2072
}

const _: () = assert!(core::mem::size_of::<Node256>() == 2112);

impl Node256 {
    #[inline]
    fn alloc(header: InnerHeader) -> NodePtr {
        let b = Box::new(Self {
            header,
            children: [NodePtr::null(); 256],
        });
        NodePtr::from_inner(Box::into_raw(b), TAG_N256)
    }

    #[inline(always)]
    fn find_child(&self, byte: u8) -> NodePtr {
        self.children[byte as usize]
    }

    #[inline(always)]
    fn next_occupied_byte(&self, start_byte: usize) -> Option<(u8, NodePtr)> {
        for (b, &c) in self.children.iter().enumerate().skip(start_byte) {
            if !c.is_null() {
                return Some((b as u8, c));
            }
        }
        None
    }

    #[inline(always)]
    fn last_occupied_child(&self) -> NodePtr {
        for b in (0..256).rev() {
            let c = self.children[b];
            if !c.is_null() {
                return c;
            }
        }
        NodePtr::null()
    }
}

// ============================================================================
// Inner Node Dispatch Helpers (Grow, Shrink, First/Last Leaf, Clone, Drop)
// ============================================================================

/// SAFETY: `ptr` must be a valid non-null inner node pointer.
#[inline(always)]
unsafe fn inner_find_child(ptr: NodePtr, byte: u8) -> NodePtr {
    match ptr.tag() {
        TAG_N4 => unsafe { ptr.as_n4().find_child(byte) },
        TAG_N16 => unsafe { ptr.as_n16().find_child(byte) },
        TAG_N48 => unsafe { ptr.as_n48().find_child(byte) },
        _ => unsafe { ptr.as_n256().find_child(byte) },
    }
}

/// Return a mutable pointer to the child slot for `byte`, or `None` if absent.
///
/// SAFETY: `ptr` must be a valid non-null inner node pointer with exclusive access.
#[inline(always)]
unsafe fn inner_find_child_slot_mut(ptr: NodePtr, byte: u8) -> Option<*mut NodePtr> {
    match ptr.tag() {
        TAG_N4 => unsafe {
            let n = ptr.as_n4_mut();
            n.find_slot(byte).map(|i| ptr::addr_of_mut!(n.children[i]))
        },
        TAG_N16 => unsafe {
            let n = ptr.as_n16_mut();
            n.find_slot(byte).map(|i| ptr::addr_of_mut!(n.children[i]))
        },
        TAG_N48 => unsafe {
            let n = ptr.as_n48_mut();
            let idx = n.child_index[byte as usize];
            if idx == EMPTY_IDX48 {
                None
            } else {
                Some(ptr::addr_of_mut!(n.children[idx as usize]))
            }
        },
        _ => unsafe {
            let n = ptr.as_n256_mut();
            if n.children[byte as usize].is_null() {
                None
            } else {
                Some(ptr::addr_of_mut!(n.children[byte as usize]))
            }
        },
    }
}

/// Insert `(byte, child)` into `*slot` (growing `N4→N16→N48→N256` if full).
///
/// SAFETY: `*slot` must be a valid non-null inner node pointer without an existing child at `byte`.
unsafe fn inner_insert_child(slot: &mut NodePtr, byte: u8, child: NodePtr) {
    let ptr = *slot;
    match ptr.tag() {
        TAG_N4 => unsafe {
            let n4 = ptr.as_n4_mut();
            if n4.header.num_children < 4 {
                n4.insert_child(byte, child);
            } else {
                let mut hdr = n4.header;
                hdr.num_children = 4;
                let new_ptr = Node16::alloc(hdr);
                let n16 = new_ptr.as_n16_mut();
                n16.keys[..4].copy_from_slice(&n4.keys);
                n16.children[..4].copy_from_slice(&n4.children);
                n16.insert_child(byte, child);
                drop(Box::from_raw(ptr.untagged().cast::<Node4>()));
                *slot = new_ptr;
            }
        },
        TAG_N16 => unsafe {
            let n16 = ptr.as_n16_mut();
            if n16.header.num_children < 16 {
                n16.insert_child(byte, child);
            } else {
                let mut hdr = n16.header;
                hdr.num_children = 16;
                let new_ptr = Node48::alloc(hdr);
                let n48 = new_ptr.as_n48_mut();
                for i in 0..16 {
                    n48.child_index[n16.keys[i] as usize] = i as u8;
                    n48.children[i] = n16.children[i];
                }
                n48.occupied_mask = (1u64 << 16) - 1;
                n48.insert_child(byte, child);
                drop(Box::from_raw(ptr.untagged().cast::<Node16>()));
                *slot = new_ptr;
            }
        },
        TAG_N48 => unsafe {
            let n48 = ptr.as_n48_mut();
            if n48.header.num_children < 48 {
                n48.insert_child(byte, child);
            } else {
                let mut hdr = n48.header;
                hdr.num_children = 48;
                let new_ptr = Node256::alloc(hdr);
                let n256 = new_ptr.as_n256_mut();
                for b in 0..256 {
                    let idx = n48.child_index[b];
                    if idx != EMPTY_IDX48 {
                        n256.children[b] = n48.children[idx as usize];
                    }
                }
                debug_assert!(n256.children[byte as usize].is_null());
                n256.children[byte as usize] = child;
                n256.header.num_children = 49;
                drop(Box::from_raw(ptr.untagged().cast::<Node48>()));
                *slot = new_ptr;
            }
        },
        _ => unsafe {
            let n256 = ptr.as_n256_mut();
            debug_assert!(n256.children[byte as usize].is_null());
            n256.children[byte as usize] = child;
            n256.header.num_children += 1;
        },
    }
}

/// Remove `byte` from `*slot` (shrinking `N256→N48→N16→N4` with hysteresis).
///
/// SAFETY: `*slot` must be a valid non-null inner node pointer.
unsafe fn inner_remove_child(slot: &mut NodePtr, byte: u8) -> NodePtr {
    let ptr = *slot;
    match ptr.tag() {
        TAG_N4 => unsafe { ptr.as_n4_mut().remove_child(byte) },
        TAG_N16 => unsafe {
            let n16 = ptr.as_n16_mut();
            let removed = n16.remove_child(byte);
            if !removed.is_null() && n16.header.num_children <= 3 {
                let n = n16.header.num_children as usize;
                let new_ptr = Node4::alloc(n16.header);
                let n4 = new_ptr.as_n4_mut();
                n4.keys[..n].copy_from_slice(&n16.keys[..n]);
                n4.children[..n].copy_from_slice(&n16.children[..n]);
                drop(Box::from_raw(ptr.untagged().cast::<Node16>()));
                *slot = new_ptr;
            }
            removed
        },
        TAG_N48 => unsafe {
            let n48 = ptr.as_n48_mut();
            let removed = n48.remove_child(byte);
            if !removed.is_null() && n48.header.num_children <= 12 {
                let mut hdr = n48.header;
                hdr.num_children = 0;
                let new_ptr = Node16::alloc(hdr);
                let n16 = new_ptr.as_n16_mut();
                for b in 0..256 {
                    let idx = n48.child_index[b];
                    if idx != EMPTY_IDX48 {
                        let pos = n16.header.num_children as usize;
                        n16.keys[pos] = b as u8;
                        n16.children[pos] = n48.children[idx as usize];
                        n16.header.num_children += 1;
                    }
                }
                drop(Box::from_raw(ptr.untagged().cast::<Node48>()));
                *slot = new_ptr;
            }
            removed
        },
        _ => unsafe {
            let n256 = ptr.as_n256_mut();
            let removed = n256.children[byte as usize];
            if !removed.is_null() {
                n256.children[byte as usize] = NodePtr::null();
                n256.header.num_children -= 1;
                if n256.header.num_children <= 37 {
                    let mut hdr = n256.header;
                    hdr.num_children = 0;
                    let new_ptr = Node48::alloc(hdr);
                    let n48 = new_ptr.as_n48_mut();
                    let mut s = 0usize;
                    for b in 0..256 {
                        let c = n256.children[b];
                        if !c.is_null() {
                            n48.child_index[b] = s as u8;
                            n48.children[s] = c;
                            n48.occupied_mask |= 1u64 << s;
                            s += 1;
                        }
                    }
                    n48.header.num_children = s as u16;
                    drop(Box::from_raw(ptr.untagged().cast::<Node256>()));
                    *slot = new_ptr;
                }
            }
            removed
        },
    }
}

/// Deallocate an inner node shell ONLY (does not drop its children or `exact_leaf`).
///
/// SAFETY: `ptr` must be an owned non-null inner node pointer.
unsafe fn free_inner_shell(ptr: NodePtr) {
    match ptr.tag() {
        TAG_N4 => unsafe { drop(Box::from_raw(ptr.untagged().cast::<Node4>())) },
        TAG_N16 => unsafe { drop(Box::from_raw(ptr.untagged().cast::<Node16>())) },
        TAG_N48 => unsafe { drop(Box::from_raw(ptr.untagged().cast::<Node48>())) },
        _ => unsafe { drop(Box::from_raw(ptr.untagged().cast::<Node256>())) },
    }
}

/// Extract the sole child of an inner node with `num_children == 1`.
///
/// SAFETY: `ptr` must be a valid inner node pointer with `num_children == 1`.
unsafe fn take_sole_child(ptr: NodePtr) -> NodePtr {
    match ptr.tag() {
        TAG_N4 => unsafe { ptr.as_n4().children[0] },
        TAG_N16 => unsafe { ptr.as_n16().children[0] },
        TAG_N48 => unsafe { ptr.as_n48().next_occupied_byte(0).unwrap().1 },
        _ => unsafe { ptr.as_n256().next_occupied_byte(0).unwrap().1 },
    }
}

/// Return the lexicographically smallest `Leaf` in `ptr`'s subtree.
///
/// SAFETY: `ptr` must be a valid non-null node pointer in a well-formed `ArtMap<V>`.
#[inline]
unsafe fn first_leaf<'a, V>(mut ptr: NodePtr) -> &'a LeafHeader<V> {
    loop {
        match ptr.tag() {
            TAG_LEAF => return unsafe { ptr.as_leaf::<V>() },
            TAG_N4 => {
                let n = unsafe { ptr.as_n4() };
                if !n.header.exact_leaf.is_null() {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.children[0];
            }
            TAG_N16 => {
                let n = unsafe { ptr.as_n16() };
                if !n.header.exact_leaf.is_null() {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.children[0];
            }
            TAG_N48 => {
                let n = unsafe { ptr.as_n48() };
                if !n.header.exact_leaf.is_null() {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.next_occupied_byte(0).unwrap().1;
            }
            _ => {
                let n = unsafe { ptr.as_n256() };
                if !n.header.exact_leaf.is_null() {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.next_occupied_byte(0).unwrap().1;
            }
        }
    }
}

/// Return the lexicographically largest `Leaf` in `ptr`'s subtree.
///
/// SAFETY: `ptr` must be a valid non-null node pointer in a well-formed `ArtMap<V>`.
#[inline]
unsafe fn last_leaf<'a, V>(mut ptr: NodePtr) -> &'a LeafHeader<V> {
    loop {
        match ptr.tag() {
            TAG_LEAF => return unsafe { ptr.as_leaf::<V>() },
            TAG_N4 => {
                let n = unsafe { ptr.as_n4() };
                if n.header.num_children == 0 {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.children[n.header.num_children as usize - 1];
            }
            TAG_N16 => {
                let n = unsafe { ptr.as_n16() };
                if n.header.num_children == 0 {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.children[n.header.num_children as usize - 1];
            }
            TAG_N48 => {
                let n = unsafe { ptr.as_n48() };
                if n.header.num_children == 0 {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.last_occupied_child();
            }
            _ => {
                let n = unsafe { ptr.as_n256() };
                if n.header.num_children == 0 {
                    return unsafe { n.header.exact_leaf.as_leaf::<V>() };
                }
                ptr = n.last_occupied_child();
            }
        }
    }
}

/// Return the exact full prefix slice of inner node `ptr` at `depth`.
///
/// SAFETY: `ptr` must be a valid non-null inner node pointer at byte depth `depth`.
#[inline(always)]
unsafe fn exact_node_prefix<'a, V: 'a>(ptr: NodePtr, depth: usize) -> &'a [u8] {
    let hdr = unsafe { ptr.as_header() };
    let plen = hdr.prefix_len as usize;
    if plen <= MAX_INLINE_PREFIX {
        unsafe { hdr.prefix.get_unchecked(..plen) }
    } else {
        let leaf = unsafe { first_leaf::<V>(ptr) };
        &leaf.key()[depth..depth + plen]
    }
}

/// Deep-clone an entire subtree.
///
/// SAFETY: `ptr` must be null or a valid subtree root for `V`.
unsafe fn clone_subtree<V: Clone>(ptr: NodePtr) -> NodePtr {
    if ptr.is_null() {
        return NodePtr::null();
    }
    match ptr.tag() {
        TAG_LEAF => {
            let leaf = unsafe { ptr.as_leaf::<V>() };
            alloc_leaf(leaf.key(), leaf.value.clone())
        }
        TAG_N4 => {
            let src = unsafe { ptr.as_n4() };
            let mut hdr = src.header;
            hdr.exact_leaf = unsafe { clone_subtree::<V>(src.header.exact_leaf) };
            let dst_ptr = Node4::alloc(hdr);
            let dst = unsafe { dst_ptr.as_n4_mut() };
            let n = src.header.num_children as usize;
            dst.keys[..n].copy_from_slice(&src.keys[..n]);
            for i in 0..n {
                dst.children[i] = unsafe { clone_subtree::<V>(src.children[i]) };
            }
            dst_ptr
        }
        TAG_N16 => {
            let src = unsafe { ptr.as_n16() };
            let mut hdr = src.header;
            hdr.exact_leaf = unsafe { clone_subtree::<V>(src.header.exact_leaf) };
            let dst_ptr = Node16::alloc(hdr);
            let dst = unsafe { dst_ptr.as_n16_mut() };
            let n = src.header.num_children as usize;
            dst.keys[..n].copy_from_slice(&src.keys[..n]);
            for i in 0..n {
                dst.children[i] = unsafe { clone_subtree::<V>(src.children[i]) };
            }
            dst_ptr
        }
        TAG_N48 => {
            let src = unsafe { ptr.as_n48() };
            let mut hdr = src.header;
            hdr.exact_leaf = unsafe { clone_subtree::<V>(src.header.exact_leaf) };
            let dst_ptr = Node48::alloc(hdr);
            let dst = unsafe { dst_ptr.as_n48_mut() };
            dst.occupied_mask = src.occupied_mask;
            dst.child_index = src.child_index;
            for i in 0..48 {
                if !src.children[i].is_null() {
                    dst.children[i] = unsafe { clone_subtree::<V>(src.children[i]) };
                }
            }
            dst_ptr
        }
        _ => {
            let src = unsafe { ptr.as_n256() };
            let mut hdr = src.header;
            hdr.exact_leaf = unsafe { clone_subtree::<V>(src.header.exact_leaf) };
            let dst_ptr = Node256::alloc(hdr);
            let dst = unsafe { dst_ptr.as_n256_mut() };
            for b in 0..256 {
                if !src.children[b].is_null() {
                    dst.children[b] = unsafe { clone_subtree::<V>(src.children[b]) };
                }
            }
            dst_ptr
        }
    }
}

/// Iteratively free an entire subtree without recursion (safe for arbitrarily deep keys).
///
/// SAFETY: `root` must be null or an owned valid subtree root for `V`.
unsafe fn drop_subtree<V>(root: NodePtr) {
    if root.is_null() {
        return;
    }
    let mut stack = Vec::with_capacity(64);
    stack.push(root);
    while let Some(ptr) = stack.pop() {
        match ptr.tag() {
            TAG_LEAF => unsafe { drop_leaf::<V>(ptr) },
            TAG_N4 => unsafe {
                let n = ptr.as_n4();
                if !n.header.exact_leaf.is_null() {
                    stack.push(n.header.exact_leaf);
                }
                for &child in &n.children[..(n.header.num_children as usize)] {
                    stack.push(child);
                }
                free_inner_shell(ptr);
            },
            TAG_N16 => unsafe {
                let n = ptr.as_n16();
                if !n.header.exact_leaf.is_null() {
                    stack.push(n.header.exact_leaf);
                }
                for &child in &n.children[..(n.header.num_children as usize)] {
                    stack.push(child);
                }
                free_inner_shell(ptr);
            },
            TAG_N48 => unsafe {
                let n = ptr.as_n48();
                if !n.header.exact_leaf.is_null() {
                    stack.push(n.header.exact_leaf);
                }
                for &child in &n.children {
                    if !child.is_null() {
                        stack.push(child);
                    }
                }
                free_inner_shell(ptr);
            },
            _ => unsafe {
                let n = ptr.as_n256();
                if !n.header.exact_leaf.is_null() {
                    stack.push(n.header.exact_leaf);
                }
                for &child in &n.children {
                    if !child.is_null() {
                        stack.push(child);
                    }
                }
                free_inner_shell(ptr);
            },
        }
    }
}

// ============================================================================
// Public ArtMap<V>
// ============================================================================

/// High-performance Adaptive Radix Tree (ART) mapping arbitrary `&[u8]` byte slices to `V`.
///
/// # Where It Shines
/// - **LSM MemTables, URL/Path Routers & Ordered Byte Indexes:** Combines 8-byte tagged
///   pointers, 64-byte single-cache-line `Node4`, SSE2 `Node16`, optimistic path compression
///   (zero heap allocations for inner prefixes), and single-allocation trailing-key leaves to
///   outperform `std::collections::BTreeMap` by **2×–4×** on shared-prefix byte keys.
/// - **Arbitrary Prefix & Binary Keys:** Natively supports empty keys `b""`, embedded NUL bytes,
///   and simultaneous prefix/extension keys (`b"a"`, `b"ab"`, `b"abc"`), with zero-allocation
///   lexicographic [`ArtMap::iter`], [`ArtMap::range`], [`ArtMap::prefix_iter`],
///   [`ArtMap::lower_bound`], and AMAC [`ArtMap::get_batch_into`].
///
/// # Example
/// ```
/// use mouklib::art::ArtMap;
///
/// let mut art = ArtMap::new();
/// art.insert(b"users/alice", 1);
/// art.insert(b"users/bob", 2);
/// art.insert(b"orders/001", 3);
/// assert_eq!(art.get(b"users/alice"), Some(&1));
/// assert_eq!(art.prefix_iter(b"users/").count(), 2);
/// let slice: Vec<(&[u8], u32)> = art
///     .range(b"orders/".as_slice()..b"users/b".as_slice())
///     .map(|(k, &v)| (k, v))
///     .collect();
/// assert_eq!(slice, vec![(b"orders/001".as_slice(), 3), (b"users/alice".as_slice(), 1)]);
/// ```
pub struct ArtMap<V> {
    root: NodePtr,
    len: usize,
    _marker: PhantomData<V>,
}

// SAFETY: `ArtMap<V>` exclusively owns all its nodes and stored `V` values.
unsafe impl<V: Send> Send for ArtMap<V> {}
unsafe impl<V: Sync> Sync for ArtMap<V> {}

impl<V> Drop for ArtMap<V> {
    fn drop(&mut self) {
        // SAFETY: `self.root` is exclusively owned by `self`.
        unsafe { drop_subtree::<V>(self.root) };
    }
}

impl<V: Clone> Clone for ArtMap<V> {
    fn clone(&self) -> Self {
        Self {
            // SAFETY: `self.root` is valid for the duration of `&self`.
            root: unsafe { clone_subtree::<V>(self.root) },
            len: self.len,
            _marker: PhantomData,
        }
    }
}

impl<V> Default for ArtMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: fmt::Debug> fmt::Debug for ArtMap<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}

impl<V> ArtMap<V> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            root: NodePtr::null(),
            len: 0,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn clear(&mut self) {
        let old = self.root;
        self.root = NodePtr::null();
        self.len = 0;
        // SAFETY: `old` is exclusively owned and detached from `self`.
        unsafe { drop_subtree::<V>(old) };
    }

    /// Look up `key` using tagged pointers, optimistic path compression, and SSE2 `Node16`.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&V> {
        let mut ptr = self.root;
        if ptr.is_null() {
            return None;
        }
        let key_len = key.len();
        let mut depth = 0usize;
        loop {
            let tag = ptr.tag();
            if tag == TAG_LEAF {
                // SAFETY: `ptr` is a live `TAG_LEAF` belonging to `&self`.
                let leaf = unsafe { ptr.as_leaf::<V>() };
                return if fast_bytes_eq(leaf.key(), key) {
                    Some(&leaf.value)
                } else {
                    None
                };
            }

            // SAFETY: `ptr` is a live inner node belonging to `&self`.
            let hdr = unsafe { ptr.as_header() };
            let plen = hdr.prefix_len as usize;
            if plen != 0 {
                if depth + plen > key_len {
                    return None;
                }
                let check = plen.min(MAX_INLINE_PREFIX);
                // SAFETY: `depth + check <= depth + plen <= key_len`.
                if !fast_prefix_match(unsafe { key.get_unchecked(depth..) }, &hdr.prefix, check) {
                    return None;
                }
                depth += plen;
            }

            if depth == key_len {
                let exact = hdr.exact_leaf;
                if exact.is_null() {
                    return None;
                }
                // SAFETY: `exact` is a live `TAG_LEAF` belonging to `&self`.
                let leaf = unsafe { exact.as_leaf::<V>() };
                return if fast_bytes_eq(leaf.key(), key) {
                    Some(&leaf.value)
                } else {
                    None
                };
            }

            // SAFETY: `depth < key_len`.
            let byte = unsafe { *key.get_unchecked(depth) };
            depth += 1;

            ptr = match tag {
                TAG_N4 => unsafe { ptr.as_n4().find_child(byte) },
                TAG_N16 => unsafe { ptr.as_n16().find_child(byte) },
                TAG_N48 => unsafe { ptr.as_n48().find_child(byte) },
                _ => unsafe { ptr.as_n256().find_child(byte) },
            };
            if ptr.is_null() {
                return None;
            }
        }
    }

    /// Mutable lookup for `key`.
    #[inline]
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut V> {
        let mut ptr = self.root;
        if ptr.is_null() {
            return None;
        }
        let key_len = key.len();
        let mut depth = 0usize;
        loop {
            let tag = ptr.tag();
            if tag == TAG_LEAF {
                // SAFETY: `&mut self` grants exclusive access to the leaf.
                let leaf = unsafe { ptr.as_leaf_mut::<V>() };
                return if fast_bytes_eq(leaf.key(), key) {
                    Some(&mut leaf.value)
                } else {
                    None
                };
            }

            // SAFETY: `ptr` is a live inner node belonging to `&mut self`.
            let hdr = unsafe { ptr.as_header() };
            let plen = hdr.prefix_len as usize;
            if plen != 0 {
                if depth + plen > key_len {
                    return None;
                }
                let check = plen.min(MAX_INLINE_PREFIX);
                if !fast_prefix_match(unsafe { key.get_unchecked(depth..) }, &hdr.prefix, check) {
                    return None;
                }
                depth += plen;
            }

            if depth == key_len {
                let exact = hdr.exact_leaf;
                if exact.is_null() {
                    return None;
                }
                let leaf = unsafe { exact.as_leaf_mut::<V>() };
                return if fast_bytes_eq(leaf.key(), key) {
                    Some(&mut leaf.value)
                } else {
                    None
                };
            }

            let byte = unsafe { *key.get_unchecked(depth) };
            depth += 1;

            ptr = unsafe { inner_find_child(ptr, byte) };
            if ptr.is_null() {
                return None;
            }
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &[u8]) -> bool {
        self.get(key).is_some()
    }

    /// Insert `key -> value`, returning the previous value if `key` already existed.
    ///
    /// Uses optimistic path descent (checking only inline 8-byte prefixes on the hot path
    /// and verifying once at the insertion point, falling back to exact pessimistic descent
    /// only when a `> 8`-byte compressed prefix diverges). Allocates at most one contiguous
    /// `Leaf` per new key and reuses existing leaves in-place on splits.
    pub fn insert(&mut self, key: &[u8], value: V) -> Option<V> {
        if self.root.is_null() {
            self.root = alloc_leaf(key, value);
            self.len = 1;
            return None;
        }

        let mut slot: *mut NodePtr = ptr::addr_of_mut!(self.root);
        let mut depth = 0usize;
        let mut skipped_optimistic = false;
        let key_len = key.len();

        loop {
            // SAFETY: `slot` always points to a valid owned non-null `NodePtr` inside `self`.
            let ptr = unsafe { *slot };
            if ptr.tag() == TAG_LEAF {
                let leaf = unsafe { ptr.as_leaf_mut::<V>() };
                let old_key = leaf.key();
                let split_depth = if skipped_optimistic {
                    common_prefix_len(old_key, key)
                } else {
                    depth + common_prefix_len(&old_key[depth..], &key[depth..])
                };

                if split_depth == key_len && split_depth == old_key.len() {
                    return Some(core::mem::replace(&mut leaf.value, value));
                }
                if split_depth < depth {
                    // An optimistically skipped `> 8`-byte ancestor prefix diverged; split it cleanly.
                    return self.insert_pessimistic(key, value);
                }

                let old_key_len = old_key.len();
                let old_branch_byte = if split_depth < old_key_len {
                    Some(old_key[split_depth])
                } else {
                    None
                };

                let new_n4 =
                    Node4::alloc(InnerHeader::new(&key[depth..split_depth], NodePtr::null()));
                let new_leaf = alloc_leaf(key, value);
                let n4 = unsafe { new_n4.as_n4_mut() };

                // Reuse existing `ptr` leaf in-place without reallocating!
                match old_branch_byte {
                    None => n4.header.exact_leaf = ptr,
                    Some(b) => n4.insert_child(b, ptr),
                }
                if split_depth == key_len {
                    n4.header.exact_leaf = new_leaf;
                } else {
                    n4.insert_child(key[split_depth], new_leaf);
                }

                unsafe { *slot = new_n4 };
                self.len += 1;
                return None;
            }

            let hdr = unsafe { ptr.as_header() };
            let plen = hdr.prefix_len as usize;
            if plen != 0 {
                if depth + plen > key_len {
                    return self.insert_pessimistic(key, value);
                }
                let check = plen.min(MAX_INLINE_PREFIX);
                if !fast_prefix_match(unsafe { key.get_unchecked(depth..) }, &hdr.prefix, check) {
                    return self.insert_pessimistic(key, value);
                }
                if plen > MAX_INLINE_PREFIX {
                    skipped_optimistic = true;
                }
                depth += plen;
            }

            if depth == key_len {
                let hdr_mut = unsafe { ptr.as_header_mut() };
                if !hdr_mut.exact_leaf.is_null() {
                    let leaf = unsafe { hdr_mut.exact_leaf.as_leaf_mut::<V>() };
                    if !skipped_optimistic || fast_bytes_eq(leaf.key(), key) {
                        return Some(core::mem::replace(&mut leaf.value, value));
                    }
                    return self.insert_pessimistic(key, value);
                }
                if skipped_optimistic {
                    let sample = unsafe { first_leaf::<V>(ptr) };
                    if !fast_bytes_eq(&sample.key()[..depth], key) {
                        return self.insert_pessimistic(key, value);
                    }
                }
                unsafe { ptr.as_header_mut().exact_leaf = alloc_leaf(key, value) };
                self.len += 1;
                return None;
            }

            let byte = unsafe { *key.get_unchecked(depth) };
            depth += 1;

            if let Some(child_slot) = unsafe { inner_find_child_slot_mut(ptr, byte) } {
                slot = child_slot;
            } else {
                if skipped_optimistic {
                    let sample = unsafe { first_leaf::<V>(ptr) };
                    if !fast_bytes_eq(&sample.key()[..depth - 1], &key[..depth - 1]) {
                        return self.insert_pessimistic(key, value);
                    }
                }
                let new_leaf = alloc_leaf(key, value);
                // SAFETY: `slot` points to the live owned `NodePtr` for `ptr`.
                unsafe { inner_insert_child(&mut *slot, byte, new_leaf) };
                self.len += 1;
                return None;
            }
        }
    }

    /// Cold fallback for splitting a compressed inner-node prefix (verified at every level).
    #[cold]
    fn insert_pessimistic(&mut self, key: &[u8], value: V) -> Option<V> {
        let mut slot: *mut NodePtr = ptr::addr_of_mut!(self.root);
        let mut depth = 0usize;

        loop {
            let ptr = unsafe { *slot };
            if ptr.tag() == TAG_LEAF {
                let leaf = unsafe { ptr.as_leaf_mut::<V>() };
                let old_key = leaf.key();
                debug_assert_eq!(&old_key[..depth], &key[..depth]);
                if fast_bytes_eq(&old_key[depth..], &key[depth..]) {
                    return Some(core::mem::replace(&mut leaf.value, value));
                }

                let lcp = common_prefix_len(&old_key[depth..], &key[depth..]);
                let split_depth = depth + lcp;
                let old_key_len = old_key.len();
                let old_branch_byte = if split_depth < old_key_len {
                    Some(old_key[split_depth])
                } else {
                    None
                };

                let new_n4 =
                    Node4::alloc(InnerHeader::new(&key[depth..split_depth], NodePtr::null()));
                let new_leaf = alloc_leaf(key, value);
                let n4 = unsafe { new_n4.as_n4_mut() };

                match old_branch_byte {
                    None => n4.header.exact_leaf = ptr,
                    Some(b) => n4.insert_child(b, ptr),
                }
                if split_depth == key.len() {
                    n4.header.exact_leaf = new_leaf;
                } else {
                    n4.insert_child(key[split_depth], new_leaf);
                }

                unsafe { *slot = new_n4 };
                self.len += 1;
                return None;
            }

            let plen = unsafe { ptr.as_header().prefix_len as usize };
            if plen != 0 {
                let node_prefix = unsafe { exact_node_prefix::<V>(ptr, depth) };
                let lcp = common_prefix_len(node_prefix, &key[depth..]);
                if lcp < plen {
                    let old_branch_byte = node_prefix[lcp];
                    let rem_plen = plen - lcp - 1;
                    let mut rem_inline = [0u8; MAX_INLINE_PREFIX];
                    let rem_copy = rem_plen.min(MAX_INLINE_PREFIX);
                    rem_inline[..rem_copy]
                        .copy_from_slice(&node_prefix[lcp + 1..lcp + 1 + rem_copy]);

                    let new_n4 =
                        Node4::alloc(InnerHeader::new(&key[depth..depth + lcp], NodePtr::null()));
                    let new_leaf = alloc_leaf(key, value);

                    unsafe {
                        ptr.as_header_mut()
                            .set_prefix_from(rem_plen, &rem_inline[..rem_copy]);
                    }

                    let n4 = unsafe { new_n4.as_n4_mut() };
                    n4.insert_child(old_branch_byte, ptr);
                    if depth + lcp == key.len() {
                        n4.header.exact_leaf = new_leaf;
                    } else {
                        n4.insert_child(key[depth + lcp], new_leaf);
                    }

                    unsafe { *slot = new_n4 };
                    self.len += 1;
                    return None;
                }
                depth += plen;
            }

            if depth == key.len() {
                let hdr = unsafe { ptr.as_header_mut() };
                if !hdr.exact_leaf.is_null() {
                    let leaf = unsafe { hdr.exact_leaf.as_leaf_mut::<V>() };
                    return Some(core::mem::replace(&mut leaf.value, value));
                }
                hdr.exact_leaf = alloc_leaf(key, value);
                self.len += 1;
                return None;
            }

            let byte = key[depth];
            depth += 1;

            if let Some(child_slot) = unsafe { inner_find_child_slot_mut(ptr, byte) } {
                slot = child_slot;
            } else {
                let new_leaf = alloc_leaf(key, value);
                unsafe { inner_insert_child(&mut *slot, byte, new_leaf) };
                self.len += 1;
                return None;
            }
        }
    }

    /// Remove `key` and return its value if present, maintaining full path compression
    /// and adaptive node shrinking (`N256→N48→N16→N4`).
    pub fn remove(&mut self, key: &[u8]) -> Option<V> {
        if self.root.is_null() {
            return None;
        }
        let mut root = self.root;
        let (removed, delete_root) = unsafe { remove_recursive::<V>(&mut root, key, 0) };
        self.root = if delete_root { NodePtr::null() } else { root };
        if removed.is_some() {
            self.len -= 1;
        }
        removed
    }

    #[inline]
    pub fn insert_u64(&mut self, key: u64, value: V) -> Option<V> {
        self.insert(&key.to_be_bytes(), value)
    }

    #[inline]
    pub fn get_u64(&self, key: u64) -> Option<&V> {
        self.get(&key.to_be_bytes())
    }

    #[inline]
    pub fn remove_u64(&mut self, key: u64) -> Option<V> {
        self.remove(&key.to_be_bytes())
    }

    /// Return the lexicographically smallest `(key, &value)` pair in $O(\text{height})$.
    #[inline]
    pub fn first(&self) -> Option<(&[u8], &V)> {
        if self.root.is_null() {
            return None;
        }
        let leaf = unsafe { first_leaf::<V>(self.root) };
        Some((leaf.key(), &leaf.value))
    }

    /// Return the lexicographically largest `(key, &value)` pair in $O(\text{height})$.
    #[inline]
    pub fn last(&self) -> Option<(&[u8], &V)> {
        if self.root.is_null() {
            return None;
        }
        let leaf = unsafe { last_leaf::<V>(self.root) };
        Some((leaf.key(), &leaf.value))
    }

    /// Return the smallest entry whose key is `>= key` (`seek_ge`), zero-allocation.
    #[inline]
    pub fn lower_bound(&self, key: &[u8]) -> Option<(&[u8], &V)> {
        self.range(key..).next()
    }

    /// Zero-allocation, zero-copy lazy iterator over all `(key, &value)` pairs in
    /// exact lexicographical order.
    #[inline]
    pub fn iter(&self) -> ArtIter<'_, 'static, V> {
        let mut iter = ArtIter::empty(Bound::Unbounded);
        if !self.root.is_null() {
            iter.stack.push(IterFrame {
                node: self.root,
                state: STATE_EXACT,
            });
        }
        iter
    }

    /// Zero-allocation, zero-copy lazy range iterator matching `BTreeMap::range` semantics
    /// for any `RangeBounds<&[u8]>` (`a..b`, `a..=b`, `a..`, `..b`, `..`, etc.).
    #[inline]
    pub fn range<'a, 'b, R>(&'a self, bounds: R) -> ArtIter<'a, 'b, V>
    where
        R: RangeBounds<&'b [u8]>,
    {
        let end_bound = match bounds.end_bound() {
            Bound::Included(k) => Bound::Included(*k),
            Bound::Excluded(k) => Bound::Excluded(*k),
            Bound::Unbounded => Bound::Unbounded,
        };
        let mut iter = ArtIter::empty(end_bound);
        if self.root.is_null() {
            return iter;
        }
        match bounds.start_bound() {
            Bound::Unbounded => {
                iter.stack.push(IterFrame {
                    node: self.root,
                    state: STATE_EXACT,
                });
            }
            Bound::Included(start) => {
                unsafe { seek_lower_bound::<V>(self.root, 0, start, true, &mut iter.stack) };
            }
            Bound::Excluded(start) => {
                unsafe { seek_lower_bound::<V>(self.root, 0, start, false, &mut iter.stack) };
            }
        }
        iter
    }

    /// Zero-allocation, zero-copy lazy iterator over all entries whose key starts with `prefix`.
    #[inline]
    pub fn prefix_iter<'a>(&'a self, prefix: &[u8]) -> ArtIter<'a, 'static, V> {
        let mut iter = ArtIter::empty(Bound::Unbounded);
        if self.root.is_null() {
            return iter;
        }
        if prefix.is_empty() {
            iter.stack.push(IterFrame {
                node: self.root,
                state: STATE_EXACT,
            });
            return iter;
        }

        let mut ptr = self.root;
        let mut depth = 0usize;
        loop {
            if ptr.tag() == TAG_LEAF {
                let leaf = unsafe { ptr.as_leaf::<V>() };
                if leaf.key().starts_with(prefix) {
                    iter.stack.push(IterFrame {
                        node: ptr,
                        state: STATE_EXACT,
                    });
                }
                return iter;
            }

            let plen = unsafe { ptr.as_header().prefix_len as usize };
            if plen != 0 {
                let node_prefix = unsafe { exact_node_prefix::<V>(ptr, depth) };
                let rem = &prefix[depth..];
                let lcp = common_prefix_len(node_prefix, rem);
                if lcp == rem.len() {
                    // Entire subtree matches `prefix`!
                    iter.stack.push(IterFrame {
                        node: ptr,
                        state: STATE_EXACT,
                    });
                    return iter;
                }
                if lcp < plen {
                    return iter;
                }
                depth += plen;
            }

            if depth == prefix.len() {
                iter.stack.push(IterFrame {
                    node: ptr,
                    state: STATE_EXACT,
                });
                return iter;
            }

            let byte = prefix[depth];
            depth += 1;
            ptr = unsafe { inner_find_child(ptr, byte) };
            if ptr.is_null() {
                return iter;
            }
        }
    }

    /// Visit all `(key, &value)` pairs in exact lexicographical order (zero heap allocation).
    pub fn for_each_ordered<'a, F: FnMut(&'a [u8], &'a V)>(&'a self, mut f: F) {
        for (k, v) in self.iter() {
            f(k, v);
        }
    }

    /// Visit all entries starting with `prefix` in exact lexicographical order.
    pub fn for_each_prefix<'a, F: FnMut(&'a [u8], &'a V)>(&'a self, prefix: &[u8], mut f: F) {
        for (k, v) in self.prefix_iter(prefix) {
            f(k, v);
        }
    }

    /// Visit all entries within `bounds` in exact lexicographical order.
    pub fn for_each_range<'a, 'b, R, F>(&'a self, bounds: R, mut f: F)
    where
        R: RangeBounds<&'b [u8]>,
        F: FnMut(&'a [u8], &'a V),
    {
        for (k, v) in self.range(bounds) {
            f(k, v);
        }
    }

    pub fn iter_vec(&self) -> Vec<(Vec<u8>, &V)> {
        let mut out = Vec::with_capacity(self.len);
        for (k, v) in self.iter() {
            out.push((k.to_vec(), v));
        }
        out
    }

    pub fn prefix_scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, &V)> {
        let mut out = Vec::new();
        for (k, v) in self.prefix_iter(prefix) {
            out.push((k.to_vec(), v));
        }
        out
    }

    /// Batched AMAC (16-lane prefetched) lookup overlapping memory latency across all queries.
    pub fn get_batch_into<'a, K: AsRef<[u8]>>(&'a self, keys: &[K], out: &mut [Option<&'a V>]) {
        if self.root.is_null() {
            out.fill(None);
            return;
        }
        let root = self.root;
        run_amac_into::<DEFAULT_LANES, _, _, _>(keys, out, |k| ArtProbeJob {
            ptr: root,
            key: k.as_ref(),
            depth: 0,
            _marker: PhantomData,
        });
    }

    /// Batched AMAC (16-lane prefetched) lookup returning a `Vec<Option<&V>>`.
    pub fn get_batch<'a, K: AsRef<[u8]>>(&'a self, keys: &[K]) -> Vec<Option<&'a V>> {
        if self.root.is_null() {
            return vec![None; keys.len()];
        }
        let root = self.root;
        run_amac_vec::<DEFAULT_LANES, _, _, _>(keys, |k| ArtProbeJob {
            ptr: root,
            key: k.as_ref(),
            depth: 0,
            _marker: PhantomData,
        })
    }
}

// ============================================================================
// AMAC Probe State Machine (16-Lane Prefetched Lookup)
// ============================================================================

struct ArtProbeJob<'a, 'k, V> {
    ptr: NodePtr,
    key: &'k [u8],
    depth: usize,
    _marker: PhantomData<&'a V>,
}

impl<'a, V> AmacJob for ArtProbeJob<'a, '_, V> {
    type Output = Option<&'a V>;

    #[inline(always)]
    fn step(&mut self) -> Step<Self::Output> {
        let ptr = self.ptr;
        let tag = ptr.tag();
        if tag == TAG_LEAF {
            let leaf = unsafe { ptr.as_leaf::<V>() };
            return if fast_bytes_eq(leaf.key(), self.key) {
                Step::Done(Some(&leaf.value))
            } else {
                Step::Done(None)
            };
        }

        let hdr = unsafe { ptr.as_header() };
        let plen = hdr.prefix_len as usize;
        let key_len = self.key.len();
        if plen != 0 {
            if self.depth + plen > key_len {
                return Step::Done(None);
            }
            let check = plen.min(MAX_INLINE_PREFIX);
            if !fast_prefix_match(
                unsafe { self.key.get_unchecked(self.depth..) },
                &hdr.prefix,
                check,
            ) {
                return Step::Done(None);
            }
            self.depth += plen;
        }

        if self.depth == key_len {
            let exact = hdr.exact_leaf;
            if exact.is_null() {
                return Step::Done(None);
            }
            let leaf = unsafe { exact.as_leaf::<V>() };
            return if fast_bytes_eq(leaf.key(), self.key) {
                Step::Done(Some(&leaf.value))
            } else {
                Step::Done(None)
            };
        }

        let byte = unsafe { *self.key.get_unchecked(self.depth) };
        self.depth += 1;

        let next = match tag {
            TAG_N4 => unsafe { ptr.as_n4().find_child(byte) },
            TAG_N16 => unsafe { ptr.as_n16().find_child(byte) },
            TAG_N48 => unsafe { ptr.as_n48().find_child(byte) },
            _ => unsafe { ptr.as_n256().find_child(byte) },
        };
        if next.is_null() {
            return Step::Done(None);
        }
        prefetch_read_l1(next.untagged());
        self.ptr = next;
        Step::Pending
    }
}

// ============================================================================
// Recursive Remove with Full Path Collapse & Shrink Hysteresis
// ============================================================================

/// SAFETY: `*slot` must be an owned non-null `NodePtr` at byte depth `depth`.
unsafe fn remove_recursive<V>(slot: &mut NodePtr, key: &[u8], depth: usize) -> (Option<V>, bool) {
    let ptr = *slot;
    if ptr.tag() == TAG_LEAF {
        let leaf = unsafe { ptr.as_leaf::<V>() };
        if !fast_bytes_eq(leaf.key(), key) {
            return (None, false);
        }
        let val = unsafe { take_leaf_value::<V>(ptr) };
        return (Some(val), true);
    }

    let hdr = unsafe { ptr.as_header() };
    let plen = hdr.prefix_len as usize;
    if plen != 0 {
        if depth + plen > key.len() {
            return (None, false);
        }
        let check = plen.min(MAX_INLINE_PREFIX);
        if !fast_prefix_match(unsafe { key.get_unchecked(depth..) }, &hdr.prefix, check) {
            return (None, false);
        }
    }

    let next_depth = depth + plen;
    let removed = if next_depth == key.len() {
        let exact = unsafe { ptr.as_header().exact_leaf };
        if exact.is_null() {
            return (None, false);
        }
        let leaf = unsafe { exact.as_leaf::<V>() };
        if !fast_bytes_eq(leaf.key(), key) {
            return (None, false);
        }
        unsafe { ptr.as_header_mut().exact_leaf = NodePtr::null() };
        Some(unsafe { take_leaf_value::<V>(exact) })
    } else {
        let byte = key[next_depth];
        let Some(child_slot) = (unsafe { inner_find_child_slot_mut(ptr, byte) }) else {
            return (None, false);
        };
        let mut child_ptr = unsafe { *child_slot };
        let (val, del_child) =
            unsafe { remove_recursive::<V>(&mut child_ptr, key, next_depth + 1) };
        if del_child {
            let _ = unsafe { inner_remove_child(slot, byte) };
        } else {
            unsafe { *child_slot = child_ptr };
        }
        val
    };

    if removed.is_none() {
        return (None, false);
    }

    // Re-read `*slot` since `inner_remove_child` may have shrunk it!
    let cur = *slot;
    let cur_hdr = unsafe { cur.as_header() };
    let num_children = cur_hdr.num_children;
    let exact_leaf = cur_hdr.exact_leaf;

    if num_children == 0 && exact_leaf.is_null() {
        unsafe { free_inner_shell(cur) };
        return (removed, true);
    }

    if num_children == 0 && !exact_leaf.is_null() {
        // Collapse inner node straight down to its `exact_leaf` (zero realloc!).
        unsafe { free_inner_shell(cur) };
        *slot = exact_leaf;
        return (removed, false);
    }

    if num_children == 1 && exact_leaf.is_null() {
        let sole = unsafe { take_sole_child(cur) };
        let cur_plen = cur_hdr.prefix_len as usize;
        unsafe { free_inner_shell(cur) };
        if sole.tag() != TAG_LEAF {
            // Merge `cur_plen + 1 + sole.prefix_len` using any descendant leaf's exact bytes.
            let sole_hdr = unsafe { sole.as_header() };
            let new_plen = cur_plen + 1 + sole_hdr.prefix_len as usize;
            let sample = unsafe { first_leaf::<V>(sole) };
            let copy_len = new_plen.min(MAX_INLINE_PREFIX);
            let mut buf = [0u8; MAX_INLINE_PREFIX];
            buf[..copy_len].copy_from_slice(&sample.key()[depth..depth + copy_len]);
            unsafe {
                sole.as_header_mut()
                    .set_prefix_from(new_plen, &buf[..copy_len])
            };
        }
        *slot = sole;
    }

    (removed, false)
}

// ============================================================================
// Zero-Allocation Stack-Based Ordered / Range / Prefix Iterator
// ============================================================================

const STATE_EXACT: u16 = 0;
const STATE_CHILDREN_START: u16 = 1;
const INLINE_STACK_CAP: usize = 16;

#[derive(Copy, Clone)]
struct IterFrame {
    node: NodePtr,
    state: u16,
}

/// Zero-init inline stack for up to 16 tree levels (zero `memset` and zero heap allocation
/// in normal use), spilling to a `Vec` only for extraordinarily deep keys.
struct FrameStack {
    inline: [MaybeUninit<IterFrame>; INLINE_STACK_CAP],
    len: usize,
    spill: Vec<IterFrame>,
}

impl FrameStack {
    #[inline(always)]
    fn new() -> Self {
        Self {
            inline: [const { MaybeUninit::uninit() }; INLINE_STACK_CAP],
            len: 0,
            spill: Vec::new(),
        }
    }

    #[inline(always)]
    fn push(&mut self, frame: IterFrame) {
        if self.len < INLINE_STACK_CAP {
            self.inline[self.len].write(frame);
            self.len += 1;
        } else {
            self.spill.push(frame);
        }
    }

    #[inline(always)]
    fn top_mut(&mut self) -> Option<&mut IterFrame> {
        if !self.spill.is_empty() {
            self.spill.last_mut()
        } else if self.len > 0 {
            // SAFETY: slots `0..self.len` are initialized by `push`.
            Some(unsafe {
                self.inline
                    .get_unchecked_mut(self.len - 1)
                    .assume_init_mut()
            })
        } else {
            None
        }
    }

    #[inline(always)]
    fn pop(&mut self) {
        if !self.spill.is_empty() {
            self.spill.pop();
        } else if self.len > 0 {
            self.len -= 1;
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.len = 0;
        self.spill.clear();
    }
}

/// Zero-allocation, zero-copy lazy iterator over [`ArtMap`] entries in lexicographical order.
pub struct ArtIter<'a, 'b, V> {
    stack: FrameStack,
    end_bound: Bound<&'b [u8]>,
    _marker: PhantomData<&'a V>,
}

impl<'a, 'b, V> ArtIter<'a, 'b, V> {
    #[inline(always)]
    fn empty(end_bound: Bound<&'b [u8]>) -> Self {
        Self {
            stack: FrameStack::new(),
            end_bound,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    fn within_end(&self, key: &[u8]) -> bool {
        match self.end_bound {
            Bound::Unbounded => true,
            Bound::Included(end) => key <= end,
            Bound::Excluded(end) => key < end,
        }
    }
}

impl<'a, V> Iterator for ArtIter<'a, '_, V> {
    type Item = (&'a [u8], &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let top = self.stack.top_mut()?;
            let node = top.node;
            let state = top.state;
            let tag = node.tag();

            if tag == TAG_LEAF {
                self.stack.pop();
                let leaf = unsafe { node.as_leaf::<V>() };
                let k = leaf.key();
                if !self.within_end(k) {
                    self.stack.clear();
                    return None;
                }
                return Some((k, &leaf.value));
            }

            if state == STATE_EXACT {
                top.state = STATE_CHILDREN_START;
                let exact = unsafe { node.as_header().exact_leaf };
                if !exact.is_null() {
                    let leaf = unsafe { exact.as_leaf::<V>() };
                    let k = leaf.key();
                    if !self.within_end(k) {
                        self.stack.clear();
                        return None;
                    }
                    return Some((k, &leaf.value));
                }
                continue;
            }

            let idx = (state - STATE_CHILDREN_START) as usize;
            let (child, exhausted): (NodePtr, bool) = match tag {
                TAG_N4 => unsafe {
                    let n = node.as_n4();
                    let count = n.header.num_children as usize;
                    if idx >= count {
                        self.stack.pop();
                        continue;
                    }
                    let c = *n.children.get_unchecked(idx);
                    if idx + 1 < count {
                        prefetch_read_l1(n.children.get_unchecked(idx + 1).untagged());
                        if idx + 2 < count {
                            prefetch_read_l1(n.children.get_unchecked(idx + 2).untagged());
                        }
                        top.state = state + 1;
                        (c, false)
                    } else {
                        (c, true)
                    }
                },
                TAG_N16 => unsafe {
                    let n = node.as_n16();
                    let count = n.header.num_children as usize;
                    if idx >= count {
                        self.stack.pop();
                        continue;
                    }
                    let c = *n.children.get_unchecked(idx);
                    if idx + 1 < count {
                        prefetch_read_l1(n.children.get_unchecked(idx + 1).untagged());
                        if idx + 2 < count {
                            prefetch_read_l1(n.children.get_unchecked(idx + 2).untagged());
                        }
                        top.state = state + 1;
                        (c, false)
                    } else {
                        (c, true)
                    }
                },
                TAG_N48 => unsafe {
                    match node.as_n48().next_occupied_byte(idx) {
                        Some((b, c)) => {
                            let next_byte = b as usize + 1;
                            if next_byte < 256 {
                                top.state = next_byte as u16 + STATE_CHILDREN_START;
                                (c, false)
                            } else {
                                (c, true)
                            }
                        }
                        None => {
                            self.stack.pop();
                            continue;
                        }
                    }
                },
                _ => unsafe {
                    match node.as_n256().next_occupied_byte(idx) {
                        Some((b, c)) => {
                            let next_byte = b as usize + 1;
                            if next_byte < 256 {
                                top.state = next_byte as u16 + STATE_CHILDREN_START;
                                (c, false)
                            } else {
                                (c, true)
                            }
                        }
                        None => {
                            self.stack.pop();
                            continue;
                        }
                    }
                },
            };

            if child.tag() == TAG_LEAF {
                if exhausted {
                    self.stack.pop();
                }
                let leaf = unsafe { child.as_leaf::<V>() };
                let k = leaf.key();
                if !self.within_end(k) {
                    self.stack.clear();
                    return None;
                }
                return Some((k, &leaf.value));
            }

            if exhausted {
                // Tail-frame replacement: reuse parent's frame directly!
                top.node = child;
                top.state = STATE_EXACT;
            } else {
                self.stack.push(IterFrame {
                    node: child,
                    state: STATE_EXACT,
                });
            }
        }
    }
}

/// Populate `stack` to position an [`ArtIter`] at the first key `>= start` (if `inclusive`)
/// or `> start` (if `!inclusive`).
///
/// SAFETY: `ptr` must be a valid non-null node pointer at byte depth `depth`.
unsafe fn seek_lower_bound<V>(
    mut ptr: NodePtr,
    mut depth: usize,
    start: &[u8],
    inclusive: bool,
    stack: &mut FrameStack,
) {
    loop {
        if ptr.tag() == TAG_LEAF {
            let leaf = unsafe { ptr.as_leaf::<V>() };
            let cmp = leaf.key().cmp(start);
            if cmp == Ordering::Greater || (inclusive && cmp == Ordering::Equal) {
                stack.push(IterFrame {
                    node: ptr,
                    state: STATE_EXACT,
                });
            }
            return;
        }

        let plen = unsafe { ptr.as_header().prefix_len as usize };
        if plen != 0 {
            let node_prefix = unsafe { exact_node_prefix::<V>(ptr, depth) };
            let rem = &start[depth..];
            let lcp = common_prefix_len(node_prefix, rem);
            if lcp < plen {
                if lcp == rem.len() || node_prefix[lcp] > rem[lcp] {
                    // Every key in `ptr`'s subtree is strictly `> start`.
                    stack.push(IterFrame {
                        node: ptr,
                        state: STATE_EXACT,
                    });
                }
                // Otherwise every key in `ptr`'s subtree is strictly `< start`.
                return;
            }
            depth += plen;
        }

        if depth == start.len() {
            stack.push(IterFrame {
                node: ptr,
                state: if inclusive {
                    STATE_EXACT
                } else {
                    STATE_CHILDREN_START
                },
            });
            return;
        }

        let byte = start[depth];
        depth += 1;

        match ptr.tag() {
            TAG_N4 => {
                let n = unsafe { ptr.as_n4() };
                let count = n.header.num_children as usize;
                let mut pos = 0;
                while pos < count && n.keys[pos] < byte {
                    pos += 1;
                }
                if pos >= count {
                    return;
                }
                if n.keys[pos] == byte {
                    if pos + 1 < count {
                        stack.push(IterFrame {
                            node: ptr,
                            state: (pos + 1) as u16 + STATE_CHILDREN_START,
                        });
                    }
                    ptr = n.children[pos];
                } else {
                    stack.push(IterFrame {
                        node: ptr,
                        state: pos as u16 + STATE_CHILDREN_START,
                    });
                    return;
                }
            }
            TAG_N16 => {
                let n = unsafe { ptr.as_n16() };
                let count = n.header.num_children as usize;
                let mut pos = 0;
                while pos < count && n.keys[pos] < byte {
                    pos += 1;
                }
                if pos >= count {
                    return;
                }
                if n.keys[pos] == byte {
                    if pos + 1 < count {
                        stack.push(IterFrame {
                            node: ptr,
                            state: (pos + 1) as u16 + STATE_CHILDREN_START,
                        });
                    }
                    ptr = n.children[pos];
                } else {
                    stack.push(IterFrame {
                        node: ptr,
                        state: pos as u16 + STATE_CHILDREN_START,
                    });
                    return;
                }
            }
            TAG_N48 => {
                let n = unsafe { ptr.as_n48() };
                let child = n.find_child(byte);
                if byte < 255 {
                    stack.push(IterFrame {
                        node: ptr,
                        state: (byte as u16 + 1) + STATE_CHILDREN_START,
                    });
                }
                if !child.is_null() {
                    ptr = child;
                } else {
                    return;
                }
            }
            _ => {
                let n = unsafe { ptr.as_n256() };
                let child = n.find_child(byte);
                if byte < 255 {
                    stack.push(IterFrame {
                        node: ptr,
                        state: (byte as u16 + 1) + STATE_CHILDREN_START,
                    });
                }
                if !child.is_null() {
                    ptr = child;
                } else {
                    return;
                }
            }
        }
    }
}
