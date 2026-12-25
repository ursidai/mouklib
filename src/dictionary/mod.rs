//! A succinct, immutable dictionary for arbitrary byte strings.
//!
//! # Where It Shines
//! [`LoudsDictionary`] maps names to dense, sorted `u32` IDs. Every prefix
//! corresponds to one interval of IDs, even if it ends inside a compressed
//! edge. Use that interval with a [`WaveletMatrixU32`](crate::wavelet::WaveletMatrixU32)
//! to count matching events, or index a parallel array of values by ID.
//!
//! # Where to Use What
//! Use [`crate::art::ArtMap`] for mutable keys or when lookups dominate.
//! The dictionary shares prefixes, stores no pointers per node and opens
//! directly from an [image](crate::image). Rebuilding with a different key
//! set can change IDs. Keep dependent columns in the same snapshot.

mod build;

use crate::elias_fano::EliasFano;
use crate::hybrid::HybridBitVec;
use crate::image::{ImageError, Load, Mappable, SharedSlice, Store};
use core::ops::Range;

/// A path-compressed trie with level-order unary degree sequence (LOUDS)
/// topology. IDs follow the ordering of `[u8]` slices. Empty keys, zero
/// bytes and non-UTF-8 bytes are valid. No normalization is performed.
///
/// ```
/// use mouklib::dictionary::LoudsDictionary;
///
/// let names = LoudsDictionary::from_keys(&["img/b", "doc", "img/a", "img/a"]);
/// assert_eq!(names.len(), 3);
/// assert_eq!(names.get(b"img/a"), Some(1));
/// assert_eq!(names.get(b"img"), None);
/// assert_eq!(names.prefix_range(b"im"), 1..3);
/// assert_eq!(names.key(2).as_deref(), Some(b"img/b".as_slice()));
/// ```
#[derive(Clone, Debug)]
pub struct LoudsDictionary {
    len: u32,
    degrees: HybridBitVec,
    terminals: HybridBitVec,
    // The incoming edge of node i > 0 starts with heads[i - 1].
    // The rest is tails[ends[i - 1]..ends[i]].
    heads: SharedSlice<u8>,
    tails: SharedSlice<u8>,
    ends: EliasFano,
    // For each run of consecutive subtree IDs, store ID minus node number.
    breaks: HybridBitVec,
    offsets: SharedSlice<u32>,
}

struct Match<'a> {
    node: usize,
    // First subtree after this one, or zero for the end of the dictionary.
    after: usize,
    // Part of the last edge beyond the query, empty at a node boundary.
    rest: &'a [u8],
}

impl LoudsDictionary {
    /// Number of distinct keys.
    pub fn len(&self) -> usize {
        self.len as usize
    }

    /// Whether there are no keys.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Bytes in the label and index arrays, excluding file padding, unused
    /// capacity and the fixed-size dictionary object.
    pub fn memory_bytes(&self) -> usize {
        self.heads.len()
            + self.tails.len()
            + self.ends.memory_bytes()
            + self.breaks.memory_bytes()
            + size_of_val(&self.offsets[..])
            + self.degrees.memory_bytes()
            + self.terminals.memory_bytes()
    }

    fn children(&self, node: usize) -> Range<usize> {
        // Each node emits one bit per child followed by a zero. Subtract
        // preceding zeros to get the count of edges through this node.
        // Edge k points to node k + 1 because only the root has no parent.
        let through = |i| self.degrees.select0(i).unwrap() - i + 1;
        let start = if node == 0 { 1 } else { through(node - 1) };
        let end = through(node);
        // A corrupted image must not send a traversal back to an ancestor.
        assert!(node < start && start <= end && end <= self.terminals.len());
        start..end
    }

    fn tail(&self, node: usize) -> &[u8] {
        if self.tails.is_empty() {
            return &[];
        }
        let end = |i| self.ends.get(i).unwrap() as usize;
        &self.tails[end(node - 1)..end(node)]
    }

    fn first(&self, node: usize) -> u32 {
        let run = self.breaks.rank1(node + 1) - 1;
        self.offsets[run].wrapping_add(node as u32)
    }

    fn boundary(&self, node: usize) -> u32 {
        if node == 0 {
            self.len
        } else {
            self.first(node)
        }
    }

    // On a miss return the next subtree. Exact lookup can then skip the
    // rank query needed to turn that subtree into an insertion position.
    fn find(&self, mut query: &[u8]) -> Result<Match<'_>, usize> {
        let (mut node, mut after) = (0, 0);
        while let Some((&head, remaining)) = query.split_first() {
            let children = self.children(node);
            let heads = &self.heads[children.start - 1..children.end - 1];
            let offset = heads.partition_point(|&x| x < head);
            let child = children.start + offset;
            if child == children.end {
                return Err(after);
            }
            if heads[offset] != head {
                return Err(child);
            }
            // The last sibling inherits its parent's upper boundary.
            if child + 1 < children.end {
                after = child + 1;
            }
            node = child;
            let tail = self.tail(node);
            if let Some(suffix) = remaining.strip_prefix(tail) {
                query = suffix;
            } else if let Some(rest) = tail.strip_prefix(remaining) {
                return Ok(Match { node, after, rest });
            } else {
                return Err(if remaining < tail { node } else { after });
            }
        }
        Ok(Match {
            node,
            after,
            rest: &[],
        })
    }

    /// Sorted ID of an exact key, with no allocation.
    pub fn get(&self, key: &[u8]) -> Option<u32> {
        let m = self.find(key).ok()?;
        (m.rest.is_empty() && self.terminals.get(m.node)?).then(|| self.first(m.node))
    }

    /// IDs of all keys starting with `prefix`, in bytewise order. An absent
    /// prefix gives an empty range at its sorted insertion position.
    pub fn prefix_range(&self, prefix: &[u8]) -> Range<u32> {
        match self.find(prefix) {
            Ok(m) => self.first(m.node)..self.boundary(m.after),
            Err(after) => {
                let position = self.boundary(after);
                position..position
            }
        }
    }

    /// ID of the first key greater than or equal to `key`, or the key count.
    pub fn lower_bound(&self, key: &[u8]) -> u32 {
        match self.find(key) {
            Ok(m) => self.first(m.node),
            Err(after) => self.boundary(after),
        }
    }

    /// Reconstruct a key by sorted ID, or return `None` for an invalid ID.
    pub fn key(&self, id: u32) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        self.key_into(id, &mut out).then_some(out)
    }

    /// Reconstruct a key, reusing the caller's buffer. An invalid ID clears
    /// the buffer and returns `false`.
    pub fn key_into(&self, id: u32, out: &mut Vec<u8>) -> bool {
        out.clear();
        if id >= self.len {
            return false;
        }
        let mut node = 0;
        loop {
            if self.terminals.get(node) == Some(true) && self.first(node) == id {
                return true;
            }
            // Find the last child whose subtree begins at or before id.
            let range = self.children(node);
            let (mut lo, mut hi) = (range.start, range.end);
            while lo < hi {
                let mid = lo.midpoint(hi);
                if self.first(mid) <= id {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            assert!(lo > range.start, "invalid subtree starts");
            node = lo - 1;
            out.push(self.heads[node - 1]);
            out.extend_from_slice(self.tail(node));
        }
    }

    /// Visit matching keys and IDs in sorted order. The callback borrows a
    /// single reused byte buffer. Pass an empty prefix to scan all keys.
    pub fn for_each_prefix(&self, prefix: &[u8], mut visit: impl FnMut(&[u8], u32)) {
        let Ok(m) = self.find(prefix) else { return };
        let mut key = prefix.to_vec();
        key.extend_from_slice(m.rest);
        let mut node = m.node;
        let mut id = self.first(node);
        let mut stack = Vec::new();
        // Also bound total work if a damaged topology reuses a subtree.
        let mut remaining = self.terminals.len();
        // Depth-first order emits a terminal before its descendants. Use
        // an explicit stack even when every prefix of a long key is stored.
        loop {
            assert!(remaining > 0, "invalid traversal");
            remaining -= 1;
            if self.terminals.get(node) == Some(true) {
                assert!(id < self.len, "invalid terminal count");
                visit(&key, id);
                id += 1;
            }
            let children = self.children(node);
            if !children.is_empty() {
                stack.push((children, key.len()));
            }
            loop {
                let Some((siblings, len)) = stack.last_mut() else {
                    return;
                };
                if let Some(child) = siblings.next() {
                    node = child;
                    key.truncate(*len);
                    key.push(self.heads[node - 1]);
                    key.extend_from_slice(self.tail(node));
                    break;
                }
                stack.pop();
            }
        }
    }
}

impl Mappable for LoudsDictionary {
    const KIND: [u8; 4] = *b"LCD1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(u64::from(self.len));
        out.word(self.tails.len() as u64);
        out.nested(&self.degrees);
        out.nested(&self.terminals);
        out.nested(&self.ends);
        out.nested(&self.breaks);
        out.slice(&self.offsets);
        out.slice(&self.heads);
        out.slice(&self.tails);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = u32::try_from(from.word()?).map_err(|_| ImageError::BadHeader)?;
        let bytes = from.size()?;
        let degrees: HybridBitVec = from.nested()?;
        let terminals: HybridBitVec = from.nested()?;
        let ends: EliasFano = from.nested()?;
        let breaks: HybridBitVec = from.nested()?;
        let nodes = terminals.len();
        if nodes == 0
            || degrees.count_zeros() != nodes
            || degrees.count_ones() != nodes - 1
            || terminals.count_ones() != len as usize
            || ends.len() != nodes
            || breaks.len() != nodes
            || breaks.count_ones() == 0
        {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            len,
            degrees,
            terminals,
            ends,
            offsets: from.slice(breaks.count_ones())?,
            breaks,
            heads: from.slice(nodes - 1)?,
            tails: from.slice(bytes)?,
        })
    }
}
