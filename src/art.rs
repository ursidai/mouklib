//! [`ArtMap`]: Single-indirection Adaptive Radix Tree (Leis et al., ICDE 2013) with SSE2 SIMD
//! `Node16`, inline path compression, arbitrary prefix-key support, ordered/prefix scans,
//! and AMAC batch lookup.
//!
//! # Single-Indirection Compact Node Representation
//! Every node variant (`Leaf`, `Node4`, `Node16`, `Node48`, `Node256`) is stored behind a
//! **single** `Box` pointer inside a 16-byte `enum Node<V>` (zero double-indirection,
//! zero bloat on leaf nodes!). Leaves fit cleanly in a single cache line, and `Node16`
//! uses 3-instruction SSE2 parallel key matching.

use crate::amac::{AmacJob, DEFAULT_LANES, Step, run_amac_into, run_amac_vec};
use crate::prefetch::prefetch_read_l1;

/// Inline-first compressed path prefix (up to 16 bytes inline, heap spill only for longer paths).
#[derive(Clone, Debug, Default)]
enum Prefix {
    #[default]
    Empty,
    Inline {
        buf: [u8; 16],
        len: u8,
    },
    Heap(Box<[u8]>),
}

impl Prefix {
    #[inline]
    fn from_slice(s: &[u8]) -> Self {
        if s.is_empty() {
            Prefix::Empty
        } else if s.len() <= 16 {
            let mut buf = [0u8; 16];
            buf[..s.len()].copy_from_slice(s);
            Prefix::Inline {
                buf,
                len: s.len() as u8,
            }
        } else {
            Prefix::Heap(s.into())
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u8] {
        match self {
            Prefix::Empty => &[],
            Prefix::Inline { buf, len } => &buf[..(*len as usize)],
            Prefix::Heap(b) => b,
        }
    }
}

#[inline(always)]
fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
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

#[derive(Clone)]
struct LeafNode<V> {
    suffix: Prefix,
    value: V,
}

#[derive(Clone)]
struct InnerNode4<V> {
    prefix: Prefix,
    value: Option<V>,
    len: u8,
    keys: [u8; 4],
    children: [Option<Node<V>>; 4],
}

impl<V> InnerNode4<V> {
    fn new(prefix: Prefix, value: Option<V>) -> Self {
        Self {
            prefix,
            value,
            len: 0,
            keys: [0; 4],
            children: [const { None }; 4],
        }
    }

    #[inline(always)]
    fn find_slot(&self, byte: u8) -> Option<usize> {
        let n = self.len as usize;
        self.keys[..n].iter().position(|&k| k == byte)
    }

    fn insert_child(&mut self, byte: u8, child: Node<V>) {
        let n = self.len as usize;
        debug_assert!(n < 4);
        let mut pos = 0;
        while pos < n && self.keys[pos] < byte {
            pos += 1;
        }
        for i in (pos..n).rev() {
            self.keys[i + 1] = self.keys[i];
            self.children[i + 1] = self.children[i].take();
        }
        self.keys[pos] = byte;
        self.children[pos] = Some(child);
        self.len += 1;
    }

    fn remove_child(&mut self, byte: u8) -> Option<Node<V>> {
        let pos = self.find_slot(byte)?;
        let removed = self.children[pos].take();
        let n = self.len as usize;
        for i in pos..n - 1 {
            self.keys[i] = self.keys[i + 1];
            self.children[i] = self.children[i + 1].take();
        }
        self.len -= 1;
        removed
    }

    fn grow_to_16(mut self) -> Box<InnerNode16<V>> {
        let mut n16 = Box::new(InnerNode16::new(self.prefix, self.value));
        let n = self.len as usize;
        n16.len = self.len;
        for i in 0..n {
            n16.keys[i] = self.keys[i];
            n16.children[i] = self.children[i].take();
        }
        n16
    }
}

#[derive(Clone)]
#[repr(C, align(16))]
struct InnerNode16<V> {
    keys: [u8; 16],
    len: u8,
    prefix: Prefix,
    value: Option<V>,
    children: [Option<Node<V>>; 16],
}

impl<V> InnerNode16<V> {
    fn new(prefix: Prefix, value: Option<V>) -> Self {
        Self {
            keys: [0; 16],
            len: 0,
            prefix,
            value,
            children: [const { None }; 16],
        }
    }

    #[inline(always)]
    fn find_slot(&self, byte: u8) -> Option<usize> {
        let n = self.len as usize;
        if n == 0 {
            return None;
        }
        #[cfg(target_arch = "x86_64")]
        {
            // SAFETY: `keys` is first field of `#[repr(C, align(16))]`; SSE2 is baseline.
            let mask = unsafe {
                use core::arch::x86_64::*;
                let v = _mm_load_si128(self.keys.as_ptr().cast::<__m128i>());
                let q = _mm_set1_epi8(byte as i8);
                let cmp = _mm_cmpeq_epi8(v, q);
                let valid = (1u32 << n) - 1;
                (_mm_movemask_epi8(cmp) as u32) & valid
            };
            if mask != 0 {
                return Some(mask.trailing_zeros() as usize);
            }
            None
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.keys[..n].iter().position(|&k| k == byte)
        }
    }

    fn insert_child(&mut self, byte: u8, child: Node<V>) {
        let n = self.len as usize;
        debug_assert!(n < 16);
        let mut pos = 0;
        while pos < n && self.keys[pos] < byte {
            pos += 1;
        }
        for i in (pos..n).rev() {
            self.keys[i + 1] = self.keys[i];
            self.children[i + 1] = self.children[i].take();
        }
        self.keys[pos] = byte;
        self.children[pos] = Some(child);
        self.len += 1;
    }

    fn remove_child(&mut self, byte: u8) -> Option<Node<V>> {
        let pos = self.find_slot(byte)?;
        let removed = self.children[pos].take();
        let n = self.len as usize;
        for i in pos..n - 1 {
            self.keys[i] = self.keys[i + 1];
            self.children[i] = self.children[i + 1].take();
        }
        self.len -= 1;
        removed
    }

    fn grow_to_48(mut self) -> Box<InnerNode48<V>> {
        let mut n48 = Box::new(InnerNode48::new(self.prefix, self.value));
        let n = self.len as usize;
        for i in 0..n {
            n48.child_index[self.keys[i] as usize] = i as u8;
            n48.children[i] = self.children[i].take();
        }
        n48.len = self.len;
        n48
    }

    fn shrink_to_4(mut self) -> Box<InnerNode4<V>> {
        let mut n4 = Box::new(InnerNode4::new(self.prefix, self.value));
        let n = self.len as usize;
        n4.len = self.len;
        for i in 0..n {
            n4.keys[i] = self.keys[i];
            n4.children[i] = self.children[i].take();
        }
        n4
    }
}

const EMPTY_IDX48: u8 = 255;

#[derive(Clone)]
struct InnerNode48<V> {
    prefix: Prefix,
    value: Option<V>,
    len: u8,
    child_index: [u8; 256],
    children: [Option<Node<V>>; 48],
}

impl<V> InnerNode48<V> {
    fn new(prefix: Prefix, value: Option<V>) -> Self {
        Self {
            prefix,
            value,
            len: 0,
            child_index: [EMPTY_IDX48; 256],
            children: [const { None }; 48],
        }
    }

    #[inline(always)]
    fn find_slot(&self, byte: u8) -> Option<usize> {
        let idx = self.child_index[byte as usize];
        if idx == EMPTY_IDX48 {
            None
        } else {
            Some(idx as usize)
        }
    }

    fn insert_child(&mut self, byte: u8, child: Node<V>) {
        debug_assert!((self.len as usize) < 48);
        let slot = self
            .children
            .iter()
            .position(|c| c.is_none())
            .expect("Node48 has empty slot");
        self.child_index[byte as usize] = slot as u8;
        self.children[slot] = Some(child);
        self.len += 1;
    }

    fn remove_child(&mut self, byte: u8) -> Option<Node<V>> {
        let idx = self.child_index[byte as usize];
        if idx == EMPTY_IDX48 {
            return None;
        }
        self.child_index[byte as usize] = EMPTY_IDX48;
        self.len -= 1;
        self.children[idx as usize].take()
    }

    fn grow_to_256(mut self) -> Box<InnerNode256<V>> {
        let mut n256 = Box::new(InnerNode256::new(self.prefix, self.value));
        for byte in 0..256 {
            let idx = self.child_index[byte];
            if idx != EMPTY_IDX48 {
                n256.children[byte] = self.children[idx as usize].take();
            }
        }
        n256.len = self.len as u16;
        n256
    }

    fn shrink_to_16(mut self) -> Box<InnerNode16<V>> {
        let mut n16 = Box::new(InnerNode16::new(self.prefix, self.value));
        for byte in 0..256 {
            let idx = self.child_index[byte];
            if idx != EMPTY_IDX48 {
                let pos = n16.len as usize;
                n16.keys[pos] = byte as u8;
                n16.children[pos] = self.children[idx as usize].take();
                n16.len += 1;
            }
        }
        n16
    }
}

#[derive(Clone)]
struct InnerNode256<V> {
    prefix: Prefix,
    value: Option<V>,
    len: u16,
    children: [Option<Node<V>>; 256],
}

impl<V> InnerNode256<V> {
    fn new(prefix: Prefix, value: Option<V>) -> Self {
        Self {
            prefix,
            value,
            len: 0,
            children: [const { None }; 256],
        }
    }

    fn shrink_to_48(mut self) -> Box<InnerNode48<V>> {
        let mut n48 = Box::new(InnerNode48::new(self.prefix, self.value));
        let mut slot = 0usize;
        for byte in 0..256 {
            if let Some(child) = self.children[byte].take() {
                n48.child_index[byte] = slot as u8;
                n48.children[slot] = Some(child);
                slot += 1;
            }
        }
        n48.len = slot as u8;
        n48
    }
}

/// Compact 16-byte single-indirection node enum: every variant is a single heap allocation!
#[derive(Clone)]
enum Node<V> {
    Leaf(Box<LeafNode<V>>),
    N4(Box<InnerNode4<V>>),
    N16(Box<InnerNode16<V>>),
    N48(Box<InnerNode48<V>>),
    N256(Box<InnerNode256<V>>),
}

impl<V> Node<V> {
    #[inline(always)]
    fn heap_ptr(&self) -> *const u8 {
        match self {
            Node::Leaf(b) => (&**b as *const LeafNode<V>).cast::<u8>(),
            Node::N4(b) => (&**b as *const InnerNode4<V>).cast::<u8>(),
            Node::N16(b) => (&**b as *const InnerNode16<V>).cast::<u8>(),
            Node::N48(b) => (&**b as *const InnerNode48<V>).cast::<u8>(),
            Node::N256(b) => (&**b as *const InnerNode256<V>).cast::<u8>(),
        }
    }

    #[inline(always)]
    fn inner_parts(&self) -> Option<(&Prefix, Option<&V>)> {
        match self {
            Node::Leaf(_) => None,
            Node::N4(n) => Some((&n.prefix, n.value.as_ref())),
            Node::N16(n) => Some((&n.prefix, n.value.as_ref())),
            Node::N48(n) => Some((&n.prefix, n.value.as_ref())),
            Node::N256(n) => Some((&n.prefix, n.value.as_ref())),
        }
    }

    #[inline(always)]
    fn get_child(&self, byte: u8) -> Option<&Node<V>> {
        match self {
            Node::Leaf(_) => None,
            Node::N4(n) => n.find_slot(byte).and_then(|i| n.children[i].as_ref()),
            Node::N16(n) => n.find_slot(byte).and_then(|i| n.children[i].as_ref()),
            Node::N48(n) => n.find_slot(byte).and_then(|i| n.children[i].as_ref()),
            Node::N256(n) => n.children[byte as usize].as_ref(),
        }
    }

    #[inline(always)]
    fn get_child_mut(&mut self, byte: u8) -> Option<&mut Node<V>> {
        match self {
            Node::Leaf(_) => None,
            Node::N4(n) => n.find_slot(byte).and_then(|i| n.children[i].as_mut()),
            Node::N16(n) => n.find_slot(byte).and_then(|i| n.children[i].as_mut()),
            Node::N48(n) => n.find_slot(byte).and_then(|i| n.children[i].as_mut()),
            Node::N256(n) => n.children[byte as usize].as_mut(),
        }
    }

    fn set_prefix(&mut self, new_prefix: Prefix) {
        match self {
            Node::Leaf(l) => l.suffix = new_prefix,
            Node::N4(n) => n.prefix = new_prefix,
            Node::N16(n) => n.prefix = new_prefix,
            Node::N48(n) => n.prefix = new_prefix,
            Node::N256(n) => n.prefix = new_prefix,
        }
    }

    fn prefix_slice(&self) -> &[u8] {
        match self {
            Node::Leaf(l) => l.suffix.as_slice(),
            Node::N4(n) => n.prefix.as_slice(),
            Node::N16(n) => n.prefix.as_slice(),
            Node::N48(n) => n.prefix.as_slice(),
            Node::N256(n) => n.prefix.as_slice(),
        }
    }

    fn inner_value_mut(&mut self) -> Option<&mut Option<V>> {
        match self {
            Node::Leaf(_) => None,
            Node::N4(n) => Some(&mut n.value),
            Node::N16(n) => Some(&mut n.value),
            Node::N48(n) => Some(&mut n.value),
            Node::N256(n) => Some(&mut n.value),
        }
    }

    fn child_count(&self) -> usize {
        match self {
            Node::Leaf(_) => 0,
            Node::N4(n) => n.len as usize,
            Node::N16(n) => n.len as usize,
            Node::N48(n) => n.len as usize,
            Node::N256(n) => n.len as usize,
        }
    }

    fn insert_child(&mut self, byte: u8, child: Node<V>) {
        let needs_grow = match self {
            Node::N4(n) => n.len == 4,
            Node::N16(n) => n.len == 16,
            Node::N48(n) => n.len == 48,
            Node::N256(_) | Node::Leaf(_) => false,
        };
        if needs_grow {
            let old = core::mem::replace(
                self,
                Node::N4(Box::new(InnerNode4::new(Prefix::Empty, None))),
            );
            *self = match old {
                Node::N4(n) => Node::N16((*n).grow_to_16()),
                Node::N16(n) => Node::N48((*n).grow_to_48()),
                Node::N48(n) => Node::N256((*n).grow_to_256()),
                other => other,
            };
        }
        match self {
            Node::N4(n) => n.insert_child(byte, child),
            Node::N16(n) => n.insert_child(byte, child),
            Node::N48(n) => n.insert_child(byte, child),
            Node::N256(n) => {
                debug_assert!(n.children[byte as usize].is_none());
                n.children[byte as usize] = Some(child);
                n.len += 1;
            }
            Node::Leaf(_) => unreachable!(),
        }
    }

    fn remove_child(&mut self, byte: u8) -> Option<Node<V>> {
        let removed = match self {
            Node::N4(n) => n.remove_child(byte),
            Node::N16(n) => n.remove_child(byte),
            Node::N48(n) => n.remove_child(byte),
            Node::N256(n) => {
                let r = n.children[byte as usize].take();
                if r.is_some() {
                    n.len -= 1;
                }
                r
            }
            Node::Leaf(_) => None,
        };
        if removed.is_some() {
            let needs_shrink = match self {
                Node::N16(n) => n.len <= 3,
                Node::N48(n) => n.len <= 12,
                Node::N256(n) => n.len <= 37,
                Node::N4(_) | Node::Leaf(_) => false,
            };
            if needs_shrink {
                let old = core::mem::replace(
                    self,
                    Node::N4(Box::new(InnerNode4::new(Prefix::Empty, None))),
                );
                *self = match old {
                    Node::N16(n) => Node::N4((*n).shrink_to_4()),
                    Node::N48(n) => Node::N16((*n).shrink_to_16()),
                    Node::N256(n) => Node::N48((*n).shrink_to_48()),
                    other => other,
                };
            }
        }
        removed
    }

    fn take_sole_child(&mut self) -> Option<(u8, Node<V>)> {
        if self.child_count() != 1 {
            return None;
        }
        match self {
            Node::N4(n) => {
                let b = n.keys[0];
                let c = n.children[0].take()?;
                n.len = 0;
                Some((b, c))
            }
            Node::N16(n) => {
                let b = n.keys[0];
                let c = n.children[0].take()?;
                n.len = 0;
                Some((b, c))
            }
            Node::N48(n) => {
                for b in 0..256 {
                    let idx = n.child_index[b];
                    if idx != EMPTY_IDX48 {
                        n.child_index[b] = EMPTY_IDX48;
                        n.len = 0;
                        return Some((b as u8, n.children[idx as usize].take()?));
                    }
                }
                None
            }
            Node::N256(n) => {
                for (b, slot) in n.children.iter_mut().enumerate() {
                    if let Some(c) = slot.take() {
                        n.len = 0;
                        return Some((b as u8, c));
                    }
                }
                None
            }
            Node::Leaf(_) => None,
        }
    }

    fn collect_children_ordered<'a>(&'a self, out: &mut Vec<(u8, &'a Node<V>)>) {
        match self {
            Node::Leaf(_) => {}
            Node::N4(n) => {
                for i in 0..(n.len as usize) {
                    if let Some(c) = n.children[i].as_ref() {
                        out.push((n.keys[i], c));
                    }
                }
            }
            Node::N16(n) => {
                for i in 0..(n.len as usize) {
                    if let Some(c) = n.children[i].as_ref() {
                        out.push((n.keys[i], c));
                    }
                }
            }
            Node::N48(n) => {
                for b in 0..256 {
                    let idx = n.child_index[b];
                    if idx != EMPTY_IDX48
                        && let Some(c) = n.children[idx as usize].as_ref()
                    {
                        out.push((b as u8, c));
                    }
                }
            }
            Node::N256(n) => {
                for (b, slot) in n.children.iter().enumerate() {
                    if let Some(c) = slot.as_ref() {
                        out.push((b as u8, c));
                    }
                }
            }
        }
    }
}

/// Adaptive Radix Tree (ART) mapping arbitrary `&[u8]` byte slices to `V`.
///
/// # Where It Shines
/// - **Ordered Byte Keys with Prefix Scans & Arbitrary Prefixes:** Supports empty keys `b""`,
///   embedded NUL bytes, and simultaneous prefix/extension keys (`b"a"`, `b"ab"`, `b"abc"`),
///   with $O(k)$ lookup independent of map size, SSE2 SIMD `Node16`, and fast
///   [`ArtMap::prefix_scan`] / [`ArtMap::for_each_ordered`].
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
/// assert_eq!(art.prefix_scan(b"users/").len(), 2);
/// ```
#[derive(Clone)]
pub struct ArtMap<V> {
    root: Option<Node<V>>,
    len: usize,
}

impl<V> Default for ArtMap<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V> ArtMap<V> {
    #[inline]
    pub const fn new() -> Self {
        Self { root: None, len: 0 }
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
        self.root = None;
        self.len = 0;
    }

    /// Look up `key` with single-indirection adaptive nodes and SSE2 SIMD `Node16`.
    #[inline]
    pub fn get(&self, key: &[u8]) -> Option<&V> {
        let mut node = self.root.as_ref()?;
        let mut rem = key;
        loop {
            match node {
                Node::Leaf(l) => {
                    return if rem == l.suffix.as_slice() {
                        Some(&l.value)
                    } else {
                        None
                    };
                }
                Node::N4(n) => {
                    let p = n.prefix.as_slice();
                    if !rem.starts_with(p) {
                        return None;
                    }
                    rem = &rem[p.len()..];
                    if rem.is_empty() {
                        return n.value.as_ref();
                    }
                    let byte = rem[0];
                    rem = &rem[1..];
                    let s = n.find_slot(byte)?;
                    node = n.children[s].as_ref()?;
                }
                Node::N16(n) => {
                    let p = n.prefix.as_slice();
                    if !rem.starts_with(p) {
                        return None;
                    }
                    rem = &rem[p.len()..];
                    if rem.is_empty() {
                        return n.value.as_ref();
                    }
                    let byte = rem[0];
                    rem = &rem[1..];
                    let s = n.find_slot(byte)?;
                    node = n.children[s].as_ref()?;
                }
                Node::N48(n) => {
                    let p = n.prefix.as_slice();
                    if !rem.starts_with(p) {
                        return None;
                    }
                    rem = &rem[p.len()..];
                    if rem.is_empty() {
                        return n.value.as_ref();
                    }
                    let byte = rem[0];
                    rem = &rem[1..];
                    let s = n.find_slot(byte)?;
                    node = n.children[s].as_ref()?;
                }
                Node::N256(n) => {
                    let p = n.prefix.as_slice();
                    if !rem.starts_with(p) {
                        return None;
                    }
                    rem = &rem[p.len()..];
                    if rem.is_empty() {
                        return n.value.as_ref();
                    }
                    let byte = rem[0];
                    rem = &rem[1..];
                    node = n.children[byte as usize].as_ref()?;
                }
            }
        }
    }

    #[inline]
    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut V> {
        let mut node = self.root.as_mut()?;
        let mut rem = key;
        loop {
            match node {
                Node::Leaf(l) => {
                    return if rem == l.suffix.as_slice() {
                        Some(&mut l.value)
                    } else {
                        None
                    };
                }
                _ => {
                    let p_len = {
                        let p = node.prefix_slice();
                        if !rem.starts_with(p) {
                            return None;
                        }
                        p.len()
                    };
                    rem = &rem[p_len..];
                    if rem.is_empty() {
                        return node.inner_value_mut()?.as_mut();
                    }
                    let byte = rem[0];
                    rem = &rem[1..];
                    node = node.get_child_mut(byte)?;
                }
            }
        }
    }

    #[inline]
    pub fn contains_key(&self, key: &[u8]) -> bool {
        self.get(key).is_some()
    }

    pub fn insert(&mut self, key: &[u8], value: V) -> Option<V> {
        let Some(root) = self.root.as_mut() else {
            self.root = Some(Node::Leaf(Box::new(LeafNode {
                suffix: Prefix::from_slice(key),
                value,
            })));
            self.len = 1;
            return None;
        };
        let prev = insert_recursive(root, key, value);
        if prev.is_none() {
            self.len += 1;
        }
        prev
    }

    pub fn remove(&mut self, key: &[u8]) -> Option<V> {
        let (removed, empty_root) = remove_recursive(self.root.as_mut()?, key);
        if empty_root {
            self.root = None;
        }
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

    pub fn for_each_ordered<'a, F: FnMut(&[u8], &'a V)>(&'a self, mut f: F) {
        if let Some(root) = self.root.as_ref() {
            let mut key_buf = Vec::with_capacity(64);
            visit_ordered(root, &mut key_buf, &mut f);
        }
    }

    pub fn for_each_prefix<'a, F: FnMut(&[u8], &'a V)>(&'a self, prefix: &[u8], mut f: F) {
        let Some(mut node) = self.root.as_ref() else {
            return;
        };
        let mut key_buf = Vec::with_capacity(prefix.len() + 32);
        let mut rem = prefix;

        loop {
            match node {
                Node::Leaf(l) => {
                    let s = l.suffix.as_slice();
                    if s.starts_with(rem) {
                        key_buf.extend_from_slice(s);
                        f(&key_buf, &l.value);
                    }
                    return;
                }
                _ => {
                    let p = node.prefix_slice();
                    let lcp = common_prefix_len(p, rem);
                    if lcp < rem.len() && lcp < p.len() {
                        return;
                    }
                    if lcp == rem.len() {
                        visit_ordered(node, &mut key_buf, &mut f);
                        return;
                    }
                    key_buf.extend_from_slice(p);
                    let byte = rem[lcp];
                    key_buf.push(byte);
                    rem = &rem[lcp + 1..];
                    match node.get_child(byte) {
                        Some(child) => node = child,
                        None => return,
                    }
                }
            }
        }
    }

    pub fn iter_vec(&self) -> Vec<(Vec<u8>, &V)> {
        let mut out = Vec::with_capacity(self.len);
        self.for_each_ordered(|k, v| out.push((k.to_vec(), v)));
        out
    }

    pub fn prefix_scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, &V)> {
        let mut out = Vec::new();
        self.for_each_prefix(prefix, |k, v| out.push((k.to_vec(), v)));
        out
    }

    pub fn get_batch_into<'a, K: AsRef<[u8]>>(&'a self, keys: &[K], out: &mut [Option<&'a V>]) {
        let Some(root) = self.root.as_ref() else {
            out.fill(None);
            return;
        };
        run_amac_into::<DEFAULT_LANES, _, _, _>(keys, out, |k| ArtProbeJob {
            node: root,
            rem: k.as_ref(),
        });
    }

    pub fn get_batch<'a, K: AsRef<[u8]>>(&'a self, keys: &[K]) -> Vec<Option<&'a V>> {
        let Some(root) = self.root.as_ref() else {
            return vec![None; keys.len()];
        };
        run_amac_vec::<DEFAULT_LANES, _, _, _>(keys, |k| ArtProbeJob {
            node: root,
            rem: k.as_ref(),
        })
    }
}

struct ArtProbeJob<'a, 'k, V> {
    node: &'a Node<V>,
    rem: &'k [u8],
}

impl<'a, V> AmacJob for ArtProbeJob<'a, '_, V> {
    type Output = Option<&'a V>;

    #[inline(always)]
    fn step(&mut self) -> Step<Self::Output> {
        match self.node {
            Node::Leaf(l) => {
                if self.rem == l.suffix.as_slice() {
                    Step::Done(Some(&l.value))
                } else {
                    Step::Done(None)
                }
            }
            _ => {
                let (prefix, val) = self.node.inner_parts().unwrap();
                let p = prefix.as_slice();
                if !self.rem.starts_with(p) {
                    return Step::Done(None);
                }
                self.rem = &self.rem[p.len()..];
                if self.rem.is_empty() {
                    return Step::Done(val);
                }
                let byte = self.rem[0];
                self.rem = &self.rem[1..];
                match self.node.get_child(byte) {
                    Some(next) => {
                        prefetch_read_l1(next.heap_ptr());
                        self.node = next;
                        Step::Pending
                    }
                    None => Step::Done(None),
                }
            }
        }
    }
}

fn insert_recursive<V>(slot: &mut Node<V>, rem: &[u8], value: V) -> Option<V> {
    match slot {
        Node::Leaf(l) => {
            if rem == l.suffix.as_slice() {
                return Some(core::mem::replace(&mut l.value, value));
            }
            let lcp = common_prefix_len(l.suffix.as_slice(), rem);
            let old = core::mem::replace(
                slot,
                Node::N4(Box::new(InnerNode4::new(Prefix::from_slice(&rem[..lcp]), None))),
            );
            let Node::Leaf(old_leaf) = old else {
                unreachable!()
            };
            let old_s = old_leaf.suffix.as_slice();
            if lcp == old_s.len() {
                *slot.inner_value_mut().unwrap() = Some(old_leaf.value);
            } else {
                let old_byte = old_s[lcp];
                let old_child = Node::Leaf(Box::new(LeafNode {
                    suffix: Prefix::from_slice(&old_s[lcp + 1..]),
                    value: old_leaf.value,
                }));
                slot.insert_child(old_byte, old_child);
            }
            if lcp == rem.len() {
                *slot.inner_value_mut().unwrap() = Some(value);
            } else {
                let new_byte = rem[lcp];
                let new_child = Node::Leaf(Box::new(LeafNode {
                    suffix: Prefix::from_slice(&rem[lcp + 1..]),
                    value,
                }));
                slot.insert_child(new_byte, new_child);
            }
            None
        }
        _ => {
            let p_len = slot.prefix_slice().len();
            let lcp = common_prefix_len(slot.prefix_slice(), rem);
            if lcp < p_len {
                let old_p = slot.prefix_slice();
                let old_branch_byte = old_p[lcp];
                let old_tail = old_p[lcp + 1..].to_vec();
                let shared = Prefix::from_slice(&old_p[..lcp]);

                let mut old_inner = core::mem::replace(
                    slot,
                    Node::N4(Box::new(InnerNode4::new(shared, None))),
                );
                old_inner.set_prefix(Prefix::from_slice(&old_tail));
                slot.insert_child(old_branch_byte, old_inner);

                if lcp == rem.len() {
                    *slot.inner_value_mut().unwrap() = Some(value);
                } else {
                    let new_byte = rem[lcp];
                    let new_child = Node::Leaf(Box::new(LeafNode {
                        suffix: Prefix::from_slice(&rem[lcp + 1..]),
                        value,
                    }));
                    slot.insert_child(new_byte, new_child);
                }
                return None;
            }

            let tail = &rem[lcp..];
            if tail.is_empty() {
                return slot.inner_value_mut().unwrap().replace(value);
            }
            let byte = tail[0];
            let next_rem = &tail[1..];
            if let Some(child) = slot.get_child_mut(byte) {
                insert_recursive(child, next_rem, value)
            } else {
                slot.insert_child(
                    byte,
                    Node::Leaf(Box::new(LeafNode {
                        suffix: Prefix::from_slice(next_rem),
                        value,
                    })),
                );
                None
            }
        }
    }
}

fn remove_recursive<V>(slot: &mut Node<V>, rem: &[u8]) -> (Option<V>, bool) {
    match slot {
        Node::Leaf(l) => {
            if rem != l.suffix.as_slice() {
                return (None, false);
            }
            let old = core::mem::replace(
                slot,
                Node::N4(Box::new(InnerNode4::new(Prefix::Empty, None))),
            );
            let Node::Leaf(leaf) = old else {
                unreachable!()
            };
            (Some(leaf.value), true)
        }
        _ => {
            let p_len = {
                let p = slot.prefix_slice();
                if !rem.starts_with(p) {
                    return (None, false);
                }
                p.len()
            };
            let tail = &rem[p_len..];
            let removed = if tail.is_empty() {
                slot.inner_value_mut().unwrap().take()
            } else {
                let byte = tail[0];
                let next_rem = &tail[1..];
                let Some(child) = slot.get_child_mut(byte) else {
                    return (None, false);
                };
                let (val, del_child) = remove_recursive(child, next_rem);
                if del_child {
                    slot.remove_child(byte);
                }
                val
            };

            if removed.is_none() {
                return (None, false);
            }

            let count = slot.child_count();
            let has_val = slot.inner_value_mut().unwrap().is_some();
            if count == 0 && !has_val {
                return (removed, true);
            }

            if count == 0 && has_val {
                let p_bytes = slot.prefix_slice().to_vec();
                let val = slot.inner_value_mut().unwrap().take().unwrap();
                *slot = Node::Leaf(Box::new(LeafNode {
                    suffix: Prefix::from_slice(&p_bytes),
                    value: val,
                }));
            } else if count == 1 && !has_val {
                let mut merged = Vec::with_capacity(slot.prefix_slice().len() + 16);
                merged.extend_from_slice(slot.prefix_slice());
                let (byte, mut child) = slot.take_sole_child().unwrap();
                merged.push(byte);
                merged.extend_from_slice(child.prefix_slice());
                child.set_prefix(Prefix::from_slice(&merged));
                *slot = child;
            }

            (removed, false)
        }
    }
}

fn visit_ordered<'a, V, F: FnMut(&[u8], &'a V)>(node: &'a Node<V>, key_buf: &mut Vec<u8>, f: &mut F) {
    let saved_len = key_buf.len();
    match node {
        Node::Leaf(l) => {
            key_buf.extend_from_slice(l.suffix.as_slice());
            f(key_buf, &l.value);
        }
        _ => {
            let (prefix, val) = node.inner_parts().unwrap();
            key_buf.extend_from_slice(prefix.as_slice());
            if let Some(v) = val {
                f(key_buf, v);
            }
            let mut children = Vec::new();
            node.collect_children_ordered(&mut children);
            for (byte, child) in children {
                key_buf.push(byte);
                visit_ordered(child, key_buf, f);
                key_buf.pop();
            }
        }
    }
    key_buf.truncate(saved_len);
}
