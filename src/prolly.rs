//! [`ProllyTree`]: History-independent cryptographic **Prolly B+ Tree** (Merkle Search Tree /
//! Prolly Tree hybrid) with built-in zero-dependency **BLAKE3-256** Merkle hashing,
//! $O(1)$ copy-on-write branching, $O(|\Delta| \log N)$ subtree-skipping `diff` &
//! `three_way_merge`, and cryptographic inclusion proofs.
//!
//! # History Independence (Unicity)
//! Unlike standard B-trees whose internal node layout depends on insertion order, every level
//! of [`ProllyTree`] chooses chunk boundaries deterministically from a content-defined
//! boundary predicate evaluated on each entry's key. Inserting or deleting the same set of
//! `(key, value)` pairs in **any permutation** produces the **exact same canonical tree
//! topology and identical 32-byte BLAKE3 root hash**.
//!
//! # Where It Shines
//! - **O(1) Copy-on-Write Worktrees & Snapshots:** [`ProllyTree::branch`] clones a single
//!   `Arc` root pointer in nanoseconds; mutations path-copy only $O(\log_B N)$ nodes.
//! - **O(|Δ| log N) Diff & 3-Way Merge across Million-Entry Trees:** [`ProllyTree::diff`] and
//!   [`ProllyTree::three_way_merge`] compare 32-byte BLAKE3 subtree hashes before descending,
//!   skipping arbitrarily large unchanged subtrees in $O(1)$.
//! - **Minimal WAN Metadata Sync & POSIX Dentries / Extents:** Ideal for syncing file trees,
//!   4 KiB–256 KiB extent maps, and snapshot deltas across edge/cloud replicas.
//! - **Versions on Disk:** [`ProllyStore`] keeps named versions in one file. Each node is stored
//!   once, under its hash, so a commit writes only the nodes that changed, and reopened versions
//!   read only the nodes a query touches.
//!
//! # Example
//! ```
//! use mouklib::prolly::{ProllyTree, ProllyDiff};
//!
//! let mut main = ProllyTree::new();
//! main.insert(b"dir/a.txt", b"hello".to_vec());
//! main.insert(b"dir/b.txt", b"world".to_vec());
//!
//! // O(1) CoW branch
//! let mut feature = main.branch();
//! feature.insert(b"dir/b.txt", b"turbo".to_vec());
//! feature.insert(b"dir/c.txt", b"new".to_vec());
//!
//! let diffs = main.diff(&feature);
//! assert_eq!(diffs.len(), 2);
//! assert!(matches!(&diffs[0], ProllyDiff::Modified { key, .. } if key == b"dir/b.txt"));
//! assert!(matches!(&diffs[1], ProllyDiff::Added { key, .. } if key == b"dir/c.txt"));
//! ```

use core::cmp::Ordering;
use core::ops::{Bound, RangeBounds};
use std::fmt;
use std::io;
use std::panic::{RefUnwindSafe, UnwindSafe};
use std::sync::{Arc, OnceLock};

use crate::hash::hash_bytes_seeded;

mod store;
pub use store::{Commit, ProllyStore, ProllyStored, Version};

// ============================================================================
// Spec-Exact Zero-Dependency BLAKE3-256 Implementation
// ============================================================================

const BLAKE3_IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A, 0x510E_527F, 0x9B05_688C, 0x1F83_D9AB,
    0x5BE0_CD19,
];

const MSG_PERMUTATION: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const CHUNK_LEN: usize = 1024;
const BLOCK_LEN: usize = 64;

#[inline(always)]
fn g(state: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(mx);
    state[d] = (state[d] ^ state[a]).rotate_right(16);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(12);
    state[a] = state[a].wrapping_add(state[b]).wrapping_add(my);
    state[d] = (state[d] ^ state[a]).rotate_right(8);
    state[c] = state[c].wrapping_add(state[d]);
    state[b] = (state[b] ^ state[c]).rotate_right(7);
}

#[inline(always)]
fn blake3_round(state: &mut [u32; 16], m: &[u32; 16]) {
    g(state, 0, 4, 8, 12, m[0], m[1]);
    g(state, 1, 5, 9, 13, m[2], m[3]);
    g(state, 2, 6, 10, 14, m[4], m[5]);
    g(state, 3, 7, 11, 15, m[6], m[7]);
    g(state, 0, 5, 10, 15, m[8], m[9]);
    g(state, 1, 6, 11, 12, m[10], m[11]);
    g(state, 2, 7, 8, 13, m[12], m[13]);
    g(state, 3, 4, 9, 14, m[14], m[15]);
}

#[inline(always)]
fn permute(m: &mut [u32; 16]) {
    let mut permuted = [0u32; 16];
    for i in 0..16 {
        permuted[i] = m[MSG_PERMUTATION[i]];
    }
    *m = permuted;
}

fn blake3_compress(
    cv: &[u32; 8],
    block_words: &[u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
) -> [u32; 16] {
    let mut state = [
        cv[0],
        cv[1],
        cv[2],
        cv[3],
        cv[4],
        cv[5],
        cv[6],
        cv[7],
        BLAKE3_IV[0],
        BLAKE3_IV[1],
        BLAKE3_IV[2],
        BLAKE3_IV[3],
        counter as u32,
        (counter >> 32) as u32,
        block_len,
        flags,
    ];
    let mut block = *block_words;
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);
    permute(&mut block);
    blake3_round(&mut state, &block);

    for i in 0..8 {
        state[i] ^= state[i + 8];
        state[i + 8] ^= cv[i];
    }
    state
}

#[inline(always)]
fn first_8_words(out: [u32; 16]) -> [u32; 8] {
    [
        out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
    ]
}

#[inline(always)]
fn words_from_le_bytes(block: &[u8; 64]) -> [u32; 16] {
    let mut words = [0u32; 16];
    let (chunks, _) = block.as_chunks::<4>();
    for (w, &chunk) in words.iter_mut().zip(chunks.iter()) {
        *w = u32::from_le_bytes(chunk);
    }
    words
}

#[inline(always)]
fn bytes_from_words(words: &[u32; 8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    let (chunks, _) = out.as_chunks_mut::<4>();
    for (chunk, &w) in chunks.iter_mut().zip(words.iter()) {
        *chunk = w.to_le_bytes();
    }
    out
}

#[derive(Clone)]
struct Blake3Output {
    input_cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Blake3Output {
    fn chaining_value(&self) -> [u32; 8] {
        first_8_words(blake3_compress(
            &self.input_cv,
            &self.block_words,
            self.counter,
            self.block_len,
            self.flags,
        ))
    }

    fn root_hash(&self) -> [u8; 32] {
        let words = first_8_words(blake3_compress(
            &self.input_cv,
            &self.block_words,
            0,
            self.block_len,
            self.flags | ROOT,
        ));
        bytes_from_words(&words)
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8]) -> Blake3Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Blake3Output {
        input_cv: BLAKE3_IV,
        block_words,
        counter: 0,
        block_len: BLOCK_LEN as u32,
        flags: PARENT,
    }
}

/// Incremental, specification-exact **BLAKE3-256** cryptographic hasher.
///
/// Uses the built-in zero-dependency portable implementation by default, or delegates to the
/// official AVX-512/AVX2 assembly `blake3` crate when compiled with `--features blake3`.
/// Both modes produce **100% bit-for-bit identical** digests.
#[derive(Clone)]
pub struct Blake3Hasher {
    #[cfg(feature = "blake3")]
    inner: ::blake3::Hasher,
    #[cfg(not(feature = "blake3"))]
    inner: PortableBlake3Hasher,
}

impl Default for Blake3Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Blake3Hasher {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "blake3")]
            inner: ::blake3::Hasher::new(),
            #[cfg(not(feature = "blake3"))]
            inner: PortableBlake3Hasher::new(),
        }
    }

    #[inline]
    pub fn update(&mut self, input: &[u8]) {
        self.inner.update(input);
    }

    #[inline]
    pub fn finalize(&self) -> [u8; 32] {
        #[cfg(feature = "blake3")]
        {
            *self.inner.finalize().as_bytes()
        }
        #[cfg(not(feature = "blake3"))]
        {
            self.inner.finalize()
        }
    }
}

/// Built-in zero-dependency pure-Rust BLAKE3-256 hasher (always available for testing &
/// deterministic portable builds).
#[derive(Clone)]
struct PortableBlake3Hasher {
    cv: [u32; 8],
    chunk_counter: u64,
    block: [u8; BLOCK_LEN],
    block_len: usize,
    blocks_compressed: u8,
    cv_stack: [[u32; 8]; 54],
    cv_stack_len: usize,
}

impl PortableBlake3Hasher {
    const fn new() -> Self {
        Self {
            cv: BLAKE3_IV,
            chunk_counter: 0,
            block: [0u8; BLOCK_LEN],
            block_len: 0,
            blocks_compressed: 0,
            cv_stack: [[0u32; 8]; 54],
            cv_stack_len: 0,
        }
    }

    fn chunk_len(&self) -> usize {
        BLOCK_LEN * (self.blocks_compressed as usize) + self.block_len
    }

    fn chunk_start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 {
            CHUNK_START
        } else {
            0
        }
    }

    fn current_chunk_output(&self) -> Blake3Output {
        let mut padded = [0u8; BLOCK_LEN];
        padded[..self.block_len].copy_from_slice(&self.block[..self.block_len]);
        Blake3Output {
            input_cv: self.cv,
            block_words: words_from_le_bytes(&padded),
            counter: self.chunk_counter,
            block_len: self.block_len as u32,
            flags: self.chunk_start_flag() | CHUNK_END,
        }
    }

    fn add_chunk_cv(&mut self, mut new_cv: [u32; 8], mut total_chunks: u64) {
        while total_chunks & 1 == 0 {
            self.cv_stack_len -= 1;
            let left = self.cv_stack[self.cv_stack_len];
            new_cv = parent_output(left, new_cv).chaining_value();
            total_chunks >>= 1;
        }
        self.cv_stack[self.cv_stack_len] = new_cv;
        self.cv_stack_len += 1;
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.chunk_len() == CHUNK_LEN {
                let cv = self.current_chunk_output().chaining_value();
                let total_chunks = self.chunk_counter + 1;
                self.add_chunk_cv(cv, total_chunks);
                self.cv = BLAKE3_IV;
                self.chunk_counter = total_chunks;
                self.block = [0u8; BLOCK_LEN];
                self.block_len = 0;
                self.blocks_compressed = 0;
            }

            if self.block_len == BLOCK_LEN {
                let words = words_from_le_bytes(&self.block);
                self.cv = first_8_words(blake3_compress(
                    &self.cv,
                    &words,
                    self.chunk_counter,
                    BLOCK_LEN as u32,
                    self.chunk_start_flag(),
                ));
                self.blocks_compressed += 1;
                self.block = [0u8; BLOCK_LEN];
                self.block_len = 0;
            }

            let want = (CHUNK_LEN - self.chunk_len()).min(BLOCK_LEN - self.block_len);
            let take = want.min(input.len());
            self.block[self.block_len..self.block_len + take].copy_from_slice(&input[..take]);
            self.block_len += take;
            input = &input[take..];
        }
    }

    fn finalize(&self) -> [u8; 32] {
        let mut output = self.current_chunk_output();
        let mut idx = self.cv_stack_len;
        while idx > 0 {
            idx -= 1;
            output = parent_output(self.cv_stack[idx], output.chaining_value());
        }
        output.root_hash()
    }
}

/// Compute the specification-exact 32-byte **BLAKE3-256** digest using the built-in
/// zero-dependency pure-Rust implementation (always portable regardless of feature flags).
#[inline]
pub fn blake3_hash_portable(data: &[u8]) -> [u8; 32] {
    let mut h = PortableBlake3Hasher::new();
    h.update(data);
    h.finalize()
}

/// Compute the specification-exact 32-byte **BLAKE3-256** digest of `data`.
///
/// Uses the official SIMD-accelerated `blake3` crate when `--features blake3` is enabled,
/// and falls back to [`blake3_hash_portable`] (zero dependencies) by default.
#[inline]
pub fn blake3_hash(data: &[u8]) -> [u8; 32] {
    #[cfg(feature = "blake3")]
    {
        *::blake3::hash(data).as_bytes()
    }
    #[cfg(not(feature = "blake3"))]
    {
        blake3_hash_portable(data)
    }
}

// ============================================================================
// ProllyValue Trait (Canonical Serialization for Merkle Hashing)
// ============================================================================

/// Trait for values stored inside [`ProllyTree`] so leaves can compute deterministic
/// BLAKE3-256 Merkle digests.
pub trait ProllyValue: Clone + PartialEq {
    /// Feed this value's canonical byte representation into `hasher`.
    fn hash_into(&self, hasher: &mut Blake3Hasher);
}

impl ProllyValue for Vec<u8> {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(&(self.len() as u64).to_le_bytes());
        hasher.update(self);
    }
}

impl ProllyValue for Box<[u8]> {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(&(self.len() as u64).to_le_bytes());
        hasher.update(self);
    }
}

impl ProllyValue for String {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(&(self.len() as u64).to_le_bytes());
        hasher.update(self.as_bytes());
    }
}

impl ProllyValue for u64 {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(&self.to_le_bytes());
    }
}

impl ProllyValue for u32 {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(&self.to_le_bytes());
    }
}

impl ProllyValue for [u8; 32] {
    #[inline]
    fn hash_into(&self, hasher: &mut Blake3Hasher) {
        hasher.update(self);
    }
}

impl ProllyValue for () {
    #[inline]
    fn hash_into(&self, _hasher: &mut Blake3Hasher) {}
}

// ============================================================================
// Canonical Content-Defined Boundary Predicate
// ============================================================================

/// Deterministic level-specific boundary predicate.
///
/// An entry with key `key` terminates a chunk at `level` iff the low `bits` of
/// `hash_bytes_seeded(key, LEVEL_SEED ^ level)` are all zero (probability `1 / 2^bits`).
/// Because this predicate depends **only** on `(level, key)` and never on insertion order,
/// the resulting B+ tree topology is 100% history-independent.
#[inline(always)]
fn is_chunk_boundary(key: &[u8], level: u32, fanout_mask: u64) -> bool {
    const LEVEL_SEED: u64 = 0x9E37_79B9_7F4A_7C15;
    let seed = LEVEL_SEED.wrapping_add((level as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    (hash_bytes_seeded(key, seed) & fanout_mask) == 0
}

// ============================================================================
// Prolly B+ Tree Nodes (Arc CoW Structural Sharing + BLAKE3 Merkle Hashes)
// ============================================================================

/// Key bytes, stored in place up to 22 of them, so that searching a node of short keys stays
/// within the node instead of following a pointer per comparison.
#[derive(Clone)]
enum Key {
    Short(u8, [u8; Key::SHORT]),
    Long(Box<[u8]>),
}

impl Key {
    /// Fills the 24 bytes that `Long` needs anyway.
    const SHORT: usize = 22;
}

const _: () = assert!(size_of::<Key>() == 24 || cfg!(not(target_pointer_width = "64")));

impl From<&[u8]> for Key {
    #[inline]
    fn from(key: &[u8]) -> Self {
        if key.len() > Self::SHORT {
            return Self::Long(key.into());
        }
        let mut bytes = [0; Self::SHORT];
        bytes[..key.len()].copy_from_slice(key);
        Self::Short(key.len() as u8, bytes)
    }
}

impl core::ops::Deref for Key {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            Self::Short(len, bytes) => &bytes[..*len as usize],
            Self::Long(bytes) => bytes,
        }
    }
}

impl AsRef<[u8]> for Key {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl fmt::Debug for Key {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

#[derive(Clone, Debug)]
struct LeafEntry<V> {
    key: Key,
    value: V,
}

#[derive(Clone, Debug)]
struct InternalEntry<V> {
    /// Maximum (inclusive) key in `child`'s subtree.
    max_key: Key,
    /// `child.hash`, repeated here so that `diff` can skip a shared subtree without touching it.
    hash: [u8; 32],
    child: Arc<ProllyNode<V>>,
}

impl<V> InternalEntry<V> {
    #[inline]
    fn new(child: Arc<ProllyNode<V>>) -> Self {
        Self { max_key: child.max_key().into(), hash: child.hash, child }
    }
}

#[derive(Clone, Debug)]
enum NodeKind<V> {
    Leaf(Vec<LeafEntry<V>>),
    Internal(Vec<InternalEntry<V>>),
}

struct ProllyNode<V> {
    hash: [u8; 32],
    level: u32,
    /// Total number of leaf key-value entries in this subtree (enables $O(1)$ len & rank stats).
    count: usize,
    /// The entries. Empty only for a stored node nobody has looked into yet, which has a `source`.
    body: OnceLock<NodeKind<V>>,
    /// Where a [`ProllyStore`] keeps this node.
    source: OnceLock<Source<V>>,
}

impl<V: fmt::Debug> fmt::Debug for ProllyNode<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ProllyNode")
            .field("hash", &format_args!("{:02x?}", &self.hash[..4]))
            .field("level", &self.level)
            .field("count", &self.count)
            .field("body", &self.body.get())
            .finish()
    }
}

/// Byte range of a node in a store file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Extent {
    offset: u64,
    len: u32,
}

struct Source<V> {
    file: Arc<dyn Load<V>>,
    extent: Extent,
}

/// Reads nodes back from storage.
trait Load<V>: Send + Sync + UnwindSafe + RefUnwindSafe {
    /// Takes the `Arc` so that it can be handed on to the node's children.
    fn load(self: Arc<Self>, node: &ProllyNode<V>, at: Extent) -> io::Result<NodeKind<V>>;
    /// Equal for sources that read the same open file.
    fn file_id(&self) -> usize;
}

impl<V: ProllyValue> ProllyNode<V> {
    fn new_leaf(entries: Vec<LeafEntry<V>>) -> Arc<Self> {
        debug_assert!(!entries.is_empty());
        let mut h = Blake3Hasher::new();
        h.update(&[0u8]); // domain separator: leaf
        h.update(&(entries.len() as u64).to_le_bytes());
        for e in &entries {
            h.update(&(e.key.len() as u64).to_le_bytes());
            h.update(&e.key);
            e.value.hash_into(&mut h);
        }
        let count = entries.len();
        Arc::new(Self {
            hash: h.finalize(),
            level: 0,
            count,
            body: OnceLock::from(NodeKind::Leaf(entries)),
            source: OnceLock::new(),
        })
    }

    fn new_internal(level: u32, children: Vec<InternalEntry<V>>) -> Arc<Self> {
        debug_assert!(!children.is_empty());
        let mut h = Blake3Hasher::new();
        h.update(&[1u8]); // domain separator: internal
        h.update(&level.to_le_bytes());
        h.update(&(children.len() as u64).to_le_bytes());
        let mut count = 0usize;
        for c in &children {
            h.update(&(c.max_key.len() as u64).to_le_bytes());
            h.update(&c.max_key);
            h.update(&c.hash);
            count += c.child.count;
        }
        Arc::new(Self {
            hash: h.finalize(),
            level,
            count,
            body: OnceLock::from(NodeKind::Internal(children)),
            source: OnceLock::new(),
        })
    }
}

impl<V> ProllyNode<V> {
    /// The entries, read from the store on first use.
    #[inline]
    fn kind(&self) -> &NodeKind<V> {
        match self.body.get() {
            Some(kind) => kind,
            None => self.fetch(),
        }
    }

    #[cold]
    fn fetch(&self) -> &NodeKind<V> {
        self.try_kind().unwrap_or_else(|e| panic!("reading a ProllyTree node from its store: {e}"))
    }

    fn try_kind(&self) -> io::Result<&NodeKind<V>> {
        if let Some(kind) = self.body.get() {
            return Ok(kind);
        }
        let source = self.source.get().expect("a node has a body or a source");
        // Racing readers may both load; they load the same bytes and one result is kept.
        let kind = source.file.clone().load(self, source.extent)?;
        Ok(self.body.get_or_init(|| kind))
    }

    #[inline]
    fn max_key(&self) -> &[u8] {
        match self.kind() {
            NodeKind::Leaf(es) => &es.last().unwrap().key,
            NodeKind::Internal(cs) => &cs.last().unwrap().max_key,
        }
    }

    #[inline]
    fn min_key(&self) -> &[u8] {
        let mut cur = self;
        loop {
            match cur.kind() {
                NodeKind::Leaf(es) => return &es[0].key,
                NodeKind::Internal(cs) => cur = &cs[0].child,
            }
        }
    }
}

/// Partition a flat sequence of leaf entries into canonical Prolly leaf chunks.
fn chunk_leaves<V: ProllyValue>(
    entries: Vec<LeafEntry<V>>,
    fanout_mask: u64,
) -> Vec<Arc<ProllyNode<V>>> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut nodes = Vec::new();
    let mut cur = Vec::new();
    for e in entries {
        let split = is_chunk_boundary(&e.key, 0, fanout_mask);
        cur.push(e);
        if split {
            nodes.push(ProllyNode::new_leaf(core::mem::take(&mut cur)));
        }
    }
    if !cur.is_empty() {
        nodes.push(ProllyNode::new_leaf(cur));
    }
    nodes
}

/// Partition a flat sequence of internal child entries at `level` into canonical Prolly internal nodes.
fn chunk_internals<V: ProllyValue>(
    entries: Vec<InternalEntry<V>>,
    level: u32,
    fanout_mask: u64,
) -> Vec<Arc<ProllyNode<V>>> {
    if entries.is_empty() {
        return Vec::new();
    }
    let mut nodes = Vec::new();
    let mut cur = Vec::new();
    for e in entries {
        let split = is_chunk_boundary(&e.max_key, level, fanout_mask);
        cur.push(e);
        if split {
            nodes.push(ProllyNode::new_internal(level, core::mem::take(&mut cur)));
        }
    }
    if !cur.is_empty() {
        nodes.push(ProllyNode::new_internal(level, cur));
    }
    nodes
}

/// Build the canonical Prolly tree bottom-up from an already-sorted list of `LeafEntry<V>`.
fn build_canonical_from_sorted<V: ProllyValue>(
    entries: Vec<LeafEntry<V>>,
    fanout_mask: u64,
) -> Option<Arc<ProllyNode<V>>> {
    if entries.is_empty() {
        return None;
    }
    let mut nodes = chunk_leaves(entries, fanout_mask);
    let mut level = 1u32;
    while nodes.len() > 1 {
        let internal_entries: Vec<InternalEntry<V>> = nodes
            .into_iter()
            .map(InternalEntry::new)
            .collect();
        nodes = chunk_internals(internal_entries, level, fanout_mask);
        level += 1;
    }
    nodes.into_iter().next()
}

// ============================================================================
// Diff, 3-Way Merge, and Cryptographic Inclusion Proof Types
// ============================================================================

/// A single key difference yielded by [`ProllyTree::diff`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProllyDiff<V> {
    Added { key: Vec<u8>, new: V },
    Removed { key: Vec<u8>, old: V },
    Modified { key: Vec<u8>, old: V, new: V },
}

/// A merge conflict encountered during [`ProllyTree::three_way_merge`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeConflict<V> {
    pub key: Vec<u8>,
    pub base: Option<V>,
    pub ours: Option<V>,
    pub theirs: Option<V>,
}

/// Result of [`ProllyTree::three_way_merge`].
#[derive(Clone, Debug)]
pub struct MergeResult<V> {
    /// Merged tree (with `ours` retained on conflicting keys so the tree stays valid).
    pub tree: ProllyTree<V>,
    /// Conflicting keys where both `ours` and `theirs` changed the key differently from `base`.
    pub conflicts: Vec<MergeConflict<V>>,
}

/// Cryptographic Merkle inclusion proof step (sibling node digests along root-to-leaf path).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProofStep {
    pub level: u32,
    pub entries: Vec<(Vec<u8>, [u8; 32])>,
    pub child_index: usize,
}

/// Cryptographic BLAKE3-256 Merkle inclusion proof for a key-value pair in [`ProllyTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MerkleProof<V> {
    pub leaf_entries: Vec<(Vec<u8>, V)>,
    pub target_index: usize,
    pub path: Vec<ProofStep>,
}

impl<V: ProllyValue> MerkleProof<V> {
    /// Independently verify this proof against an untrusted `expected_root_hash` and `(key, value)`.
    pub fn verify(&self, expected_root_hash: &[u8; 32], key: &[u8], value: &V) -> bool {
        let Some((k, v)) = self.leaf_entries.get(self.target_index) else {
            return false;
        };
        if k.as_slice() != key || v != value {
            return false;
        }
        let mut h = Blake3Hasher::new();
        h.update(&[0u8]);
        h.update(&(self.leaf_entries.len() as u64).to_le_bytes());
        for (ek, ev) in &self.leaf_entries {
            h.update(&(ek.len() as u64).to_le_bytes());
            h.update(ek);
            ev.hash_into(&mut h);
        }
        let mut cur_hash = h.finalize();

        for step in &self.path {
            let Some((_, expected_child_hash)) = step.entries.get(step.child_index) else {
                return false;
            };
            if expected_child_hash != &cur_hash {
                return false;
            }
            let mut ih = Blake3Hasher::new();
            ih.update(&[1u8]);
            ih.update(&step.level.to_le_bytes());
            ih.update(&(step.entries.len() as u64).to_le_bytes());
            for (mk, ch) in &step.entries {
                ih.update(&(mk.len() as u64).to_le_bytes());
                ih.update(mk);
                ih.update(ch);
            }
            cur_hash = ih.finalize();
        }
        &cur_hash == expected_root_hash
    }
}

// ============================================================================
// Public ProllyTree<V>
// ============================================================================

/// History-independent cryptographic **Prolly B+ Tree** with BLAKE3-256 Merkle hashing,
/// $O(1)$ CoW branching, and $O(|\Delta| \log N)$ subtree-skipping diff & merge.
///
/// # Where It Shines
/// - **Git-like $O(1)$ CoW Branches & Fast Diff/Merge:** [`ProllyTree::branch`] clones a
///   single `Arc`, while [`ProllyTree::diff`] and [`ProllyTree::three_way_merge`] skip
///   identical 32-byte BLAKE3 subtrees in $O(1)$.
/// - **Deterministic Cross-Replica Sync:** Canonical chunk boundaries guarantee identical
///   root digests regardless of insertion/deletion order. Enable `--features blake3` for
///   AVX-512/AVX2 assembly hashing with bit-identical roots.
///
/// # Example
/// ```
/// use mouklib::prolly::ProllyTree;
///
/// let mut a = ProllyTree::new();
/// a.insert(b"k1", 10u64);
/// a.insert(b"k2", 20u64);
/// let mut b = a.branch();
/// b.insert(b"k2", 99u64);
/// assert_eq!(a.diff(&b).len(), 1);
/// ```
#[derive(Clone, Debug)]
pub struct ProllyTree<V> {
    root: Option<Arc<ProllyNode<V>>>,
    /// Power-of-two minus one mask controlling average node fanout (`fanout_mask + 1`).
    fanout_mask: u64,
}

/// Start loading all cache lines of a node at once, instead of one per step of the search.
#[inline(always)]
fn prefetch_node<T>(entries: &[T]) {
    let base = entries.as_ptr().cast::<u8>();
    for at in (0..size_of_val(entries).min(2048)).step_by(64) {
        crate::prefetch::prefetch_read_l1(base.wrapping_add(at));
    }
}

impl<V: ProllyValue> Default for ProllyTree<V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<V: ProllyValue> ProllyTree<V> {
    /// Empty hash digest for an empty [`ProllyTree`].
    pub const EMPTY_HASH: [u8; 32] = [0u8; 32];

    /// Create an empty `ProllyTree` with default average fanout `16` (`fanout_bits = 4`).
    #[inline]
    pub const fn new() -> Self {
        Self::with_fanout_bits(4)
    }

    /// Create an empty `ProllyTree` with target average fanout `2^fanout_bits` (clamped to `2..=12`).
    #[inline]
    pub const fn with_fanout_bits(fanout_bits: u32) -> Self {
        let bits = if fanout_bits < 2 {
            2
        } else if fanout_bits > 12 {
            12
        } else {
            fanout_bits
        };
        Self {
            root: None,
            fanout_mask: (1u64 << bits) - 1,
        }
    }

    /// Bulk-build a canonical `ProllyTree` in $O(N)$ time from sorted `(key, value)` pairs.
    ///
    /// Duplicate keys keep the last value.
    pub fn from_sorted<K: AsRef<[u8]>>(
        iter: impl IntoIterator<Item = (K, V)>,
        fanout_bits: u32,
    ) -> Self {
        let tree = Self::with_fanout_bits(fanout_bits);
        let mut entries: Vec<LeafEntry<V>> = Vec::new();
        for (k, v) in iter {
            let k = k.as_ref();
            if let Some(last) = entries.last_mut()
                && *last.key == *k
            {
                last.value = v;
                continue;
            }
            entries.push(LeafEntry { key: k.into(), value: v });
        }
        Self {
            root: build_canonical_from_sorted(entries, tree.fanout_mask),
            fanout_mask: tree.fanout_mask,
        }
    }

    /// $O(1)$ Copy-on-Write branch/snapshot cloning only the root `Arc`.
    #[inline]
    pub fn branch(&self) -> Self {
        self.clone()
    }

    /// Cryptographic 32-byte BLAKE3-256 Merkle root digest (history-independent!).
    #[inline]
    pub fn root_hash(&self) -> [u8; 32] {
        self.root.as_ref().map_or(Self::EMPTY_HASH, |r| r.hash)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.root.as_ref().map_or(0, |r| r.count)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.root.is_none()
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.root.as_ref().map_or(0, |r| r.level + 1)
    }

    /// Point lookup in $O(\log_B N)$ binary search per level.
    pub fn get(&self, key: &[u8]) -> Option<&V> {
        let mut cur = self.root.as_deref()?;
        loop {
            match cur.kind() {
                NodeKind::Leaf(entries) => {
                    prefetch_node(entries);
                    let idx = entries
                        .binary_search_by(|e| e.key.as_ref().cmp(key))
                        .ok()?;
                    return Some(&entries[idx].value);
                }
                NodeKind::Internal(children) => {
                    prefetch_node(children);
                    let idx = children.partition_point(|c| c.max_key.as_ref() < key);
                    if idx >= children.len() {
                        return None;
                    }
                    cur = &children[idx].child;
                }
            }
        }
    }

    /// Insert or update `(key, value)` while strictly preserving history-independence.
    ///
    /// Returns the previous value if `key` existed. Path-copies only affected nodes so
    /// existing [`ProllyTree::branch`] snapshots remain immutable.
    pub fn insert(&mut self, key: &[u8], value: V) -> Option<V> {
        let Some(root) = self.root.clone() else {
            self.root = Some(ProllyNode::new_leaf(vec![LeafEntry {
                key: key.into(),
                value,
            }]));
            return None;
        };

        let (mut new_nodes, old_val) =
            insert_node(&root, key, value, self.fanout_mask);
        let mut cur_level = root.level;

        // If the root split into multiple canonical chunks, grow levels until 1 root remains.
        while new_nodes.len() > 1 {
            cur_level += 1;
            let entries: Vec<InternalEntry<V>> = new_nodes
                .into_iter()
                .map(InternalEntry::new)
                .collect();
            new_nodes = chunk_internals(entries, cur_level, self.fanout_mask);
        }
        self.root = new_nodes.into_iter().next();
        old_val
    }

    /// Remove `key`, returning its value if present, while strictly preserving canonical
    /// history-independent tree boundaries.
    pub fn remove(&mut self, key: &[u8]) -> Option<V> {
        let root = self.root.clone()?;
        let (mut new_nodes, removed) = remove_node(&root, key, self.fanout_mask);
        removed.as_ref()?;

        if new_nodes.is_empty() {
            self.root = None;
            return removed;
        }
        let mut cur_level = root.level;
        while new_nodes.len() > 1 {
            cur_level += 1;
            let entries: Vec<InternalEntry<V>> = new_nodes
                .into_iter()
                .map(InternalEntry::new)
                .collect();
            new_nodes = chunk_internals(entries, cur_level, self.fanout_mask);
        }
        let mut new_root = new_nodes.into_iter().next().unwrap();
        // Collapse single-child internal roots down to canonical minimal height.
        while let NodeKind::Internal(children) = new_root.kind() {
            if children.len() == 1 {
                new_root = children[0].child.clone();
            } else {
                break;
            }
        }
        self.root = Some(new_root);
        removed
    }

    /// Ordered iteration over all `(key, &value)` pairs.
    pub fn iter(&self) -> Vec<(&[u8], &V)> {
        let mut out = Vec::with_capacity(self.len());
        if let Some(root) = self.root.as_deref() {
            collect_all(root, &mut out);
        }
        out
    }

    /// Ordered range scan matching `RangeBounds<&[u8]>` by pruning disjoint subtrees in $O(\log N)$.
    pub fn range<'a, 'b, R>(&'a self, bounds: R) -> Vec<(&'a [u8], &'a V)>
    where
        R: RangeBounds<&'b [u8]>,
    {
        let mut out = Vec::new();
        let Some(root) = self.root.as_deref() else {
            return out;
        };
        let start = match bounds.start_bound() {
            Bound::Included(k) => Bound::Included(*k),
            Bound::Excluded(k) => Bound::Excluded(*k),
            Bound::Unbounded => Bound::Unbounded,
        };
        let end = match bounds.end_bound() {
            Bound::Included(k) => Bound::Included(*k),
            Bound::Excluded(k) => Bound::Excluded(*k),
            Bound::Unbounded => Bound::Unbounded,
        };
        collect_range(root, start, end, &mut out);
        out
    }

    /// Fast prefix scan pruning all subtrees outside `[prefix, next_prefix)`.
    pub fn prefix_scan(&self, prefix: &[u8]) -> Vec<(&[u8], &V)> {
        let mut out = Vec::new();
        if let Some(root) = self.root.as_deref() {
            collect_prefix(root, prefix, &mut out);
        }
        out
    }

    /// Compute the exact key-level diff from `self` (old) to `other` (new) in
    /// $O(|\Delta| \log N)$ time by skipping identical 32-byte BLAKE3 subtrees in $O(1)$!
    pub fn diff(&self, other: &Self) -> Vec<ProllyDiff<V>> {
        let mut out = Vec::new();
        match (self.root.as_deref(), other.root.as_deref()) {
            (None, None) => {}
            (Some(a), None) => emit_all_removed(a, &mut out),
            (None, Some(b)) => emit_all_added(b, &mut out),
            (Some(a), Some(b)) => {
                if a.hash == b.hash {
                    return out;
                }
                let mut ca = DiffCursor::new(a);
                let mut cb = DiffCursor::new(b);
                diff_cursors(&mut ca, &mut cb, &mut out);
            }
        }
        out
    }

    /// 3-way merge of `ours` and `theirs` against common ancestor `base`.
    ///
    /// Uses $O(|\Delta| \log N)$ subtree-skipping diffs on both sides and applies non-conflicting
    /// mutations onto an $O(1)$ CoW branch of `ours`.
    pub fn three_way_merge(base: &Self, ours: &Self, theirs: &Self) -> MergeResult<V> {
        if base.root_hash() == theirs.root_hash() {
            return MergeResult {
                tree: ours.branch(),
                conflicts: Vec::new(),
            };
        }
        if base.root_hash() == ours.root_hash() {
            return MergeResult {
                tree: theirs.branch(),
                conflicts: Vec::new(),
            };
        }

        let diff_ours = base.diff(ours);
        let diff_theirs = base.diff(theirs);

        let mut merged = ours.branch();
        let mut conflicts = Vec::new();

        // Merge sorted diff lists in linear time O(|Δ_ours| + |Δ_theirs|).
        let (mut i, mut j) = (0usize, 0usize);
        while j < diff_theirs.len() {
            let td = &diff_theirs[j];
            let tk = diff_key(td);
            while i < diff_ours.len() && diff_key(&diff_ours[i]) < tk {
                i += 1;
            }
            if i < diff_ours.len() && diff_key(&diff_ours[i]) == tk {
                let od = &diff_ours[i];
                // Both sides touched `tk` — check if they made the identical change.
                if od != td {
                    conflicts.push(MergeConflict {
                        key: tk.to_vec(),
                        base: base.get(tk).cloned(),
                        ours: ours.get(tk).cloned(),
                        theirs: theirs.get(tk).cloned(),
                    });
                }
                i += 1;
                j += 1;
            } else {
                // Only `theirs` changed `tk` — apply cleanly onto `merged`.
                match td {
                    ProllyDiff::Added { key, new } | ProllyDiff::Modified { key, new, .. } => {
                        merged.insert(key, new.clone());
                    }
                    ProllyDiff::Removed { key, .. } => {
                        merged.remove(key);
                    }
                }
                j += 1;
            }
        }

        MergeResult {
            tree: merged,
            conflicts,
        }
    }

    /// Generate a cryptographic BLAKE3-256 Merkle inclusion proof for `key`.
    pub fn prove_inclusion(&self, key: &[u8]) -> Option<MerkleProof<V>> {
        let mut cur = self.root.as_deref()?;
        let mut steps = Vec::new();
        loop {
            match cur.kind() {
                NodeKind::Leaf(entries) => {
                    let target_index = entries
                        .binary_search_by(|e| e.key.as_ref().cmp(key))
                        .ok()?;
                    steps.reverse();
                    return Some(MerkleProof {
                        leaf_entries: entries
                            .iter()
                            .map(|e| (e.key.to_vec(), e.value.clone()))
                            .collect(),
                        target_index,
                        path: steps,
                    });
                }
                NodeKind::Internal(children) => {
                    let idx = children.partition_point(|c| c.max_key.as_ref() < key);
                    if idx >= children.len() {
                        return None;
                    }
                    steps.push(ProofStep {
                        level: cur.level,
                        entries: children
                            .iter()
                            .map(|c| (c.max_key.to_vec(), c.hash))
                            .collect(),
                        child_index: idx,
                    });
                    cur = &children[idx].child;
                }
            }
        }
    }
}

// ============================================================================
// Canonical Mutation Helpers (Strict History Independence via Neighbor Coalescing)
// ============================================================================

/// Insert `(key, value)` into `node`, returning the canonical replacement chunk(s) at `node.level`.
///
/// Key invariant for strict history-independence:
/// When an entry is inserted at the *end* of a child chunk (changing its `max_key`) OR a split
/// occurs whose final piece does NOT terminate on a boundary, we coalesce with the immediate
/// right sibling at the parent level so boundaries are 100% identical to a fresh bottom-up build!
fn insert_node<V: ProllyValue>(
    node: &Arc<ProllyNode<V>>,
    key: &[u8],
    value: V,
    fanout_mask: u64,
) -> (Vec<Arc<ProllyNode<V>>>, Option<V>) {
    match node.kind() {
        NodeKind::Leaf(entries) => {
            let mut next = entries.clone();
            match next.binary_search_by(|e| e.key.as_ref().cmp(key)) {
                Ok(pos) => {
                    let old = core::mem::replace(&mut next[pos].value, value);
                    // Key set unchanged -> boundary pattern identical -> exact 1 replacement leaf.
                    (vec![ProllyNode::new_leaf(next)], Some(old))
                }
                Err(pos) => {
                    next.insert(
                        pos,
                        LeafEntry {
                            key: key.into(),
                            value,
                        },
                    );
                    (chunk_leaves(next, fanout_mask), None)
                }
            }
        }
        NodeKind::Internal(children) => {
            let idx = children
                .partition_point(|c| c.max_key.as_ref() < key)
                .min(children.len() - 1);
            let (mut replaced, old_val) =
                insert_node(&children[idx].child, key, value, fanout_mask);

            // Re-chunk at `child.level` if the last replaced child does NOT end on a canonical
            // boundary and has a right sibling (which can happen when inserting a new max key
            // into a non-rightmost chunk whose old max key was the chunk boundary!).
            let mut absorb_right = false;
            if idx + 1 < children.len()
                && let Some(last_child) = replaced.last()
                && !is_chunk_boundary(last_child.max_key(), last_child.level, fanout_mask)
            {
                absorb_right = true;
                let right = &children[idx + 1].child;
                let last = replaced.pop().unwrap();
                let merged_children = merge_adjacent_nodes(&last, right, fanout_mask);
                replaced.extend(merged_children);
            }

            // Assemble updated internal entry list and re-chunk at `node.level`.
            let mut new_entries = Vec::with_capacity(children.len() + replaced.len());
            new_entries.extend_from_slice(&children[..idx]);
            new_entries.extend(replaced.into_iter().map(InternalEntry::new));
            let skip = if absorb_right { idx + 2 } else { idx + 1 };
            new_entries.extend_from_slice(&children[skip..]);

            (chunk_internals(new_entries, node.level, fanout_mask), old_val)
        }
    }
}

/// Remove `key` from `node`, returning canonical replacement chunk(s) at `node.level`.
fn remove_node<V: ProllyValue>(
    node: &Arc<ProllyNode<V>>,
    key: &[u8],
    fanout_mask: u64,
) -> (Vec<Arc<ProllyNode<V>>>, Option<V>) {
    match node.kind() {
        NodeKind::Leaf(entries) => {
            let Ok(pos) = entries.binary_search_by(|e| e.key.as_ref().cmp(key)) else {
                return (vec![node.clone()], None);
            };
            let mut next = entries.clone();
            let removed = next.remove(pos).value;
            if next.is_empty() {
                (Vec::new(), Some(removed))
            } else {
                (vec![ProllyNode::new_leaf(next)], Some(removed))
            }
        }
        NodeKind::Internal(children) => {
            let idx = children.partition_point(|c| c.max_key.as_ref() < key);
            if idx >= children.len() {
                return (vec![node.clone()], None);
            }
            let (mut replaced, removed) = remove_node(&children[idx].child, key, fanout_mask);
            if removed.is_none() {
                return (vec![node.clone()], None);
            }

            // If we removed the boundary-triggering `max_key` of a non-rightmost child,
            // coalesce along its right edge with its right sibling to restore exact canonical
            // boundaries at every level `0..=child.level`!
            let mut skip = idx + 1;
            if idx + 1 < children.len()
                && let Some(last_child) = replaced.last()
                && has_broken_right_edge(last_child, fanout_mask)
            {
                let right = &children[idx + 1].child;
                let last = replaced.pop().unwrap();
                replaced.extend(merge_adjacent_nodes(&last, right, fanout_mask));
                skip = idx + 2;
            }

            let mut new_entries = Vec::with_capacity(children.len() + replaced.len());
            new_entries.extend_from_slice(&children[..idx]);
            new_entries.extend(replaced.into_iter().map(InternalEntry::new));
            new_entries.extend_from_slice(&children[skip..]);

            if new_entries.is_empty() {
                (Vec::new(), removed)
            } else {
                (chunk_internals(new_entries, node.level, fanout_mask), removed)
            }
        }
    }
}

/// Returns `true` if any node on the rightmost spine of `node` (levels `0..=node.level`)
/// does not terminate on a canonical chunk boundary at its level.
fn has_broken_right_edge<V>(mut node: &ProllyNode<V>, fanout_mask: u64) -> bool {
    loop {
        if !is_chunk_boundary(node.max_key(), node.level, fanout_mask) {
            return true;
        }
        match node.kind() {
            NodeKind::Leaf(_) => return false,
            NodeKind::Internal(children) => node = &children.last().unwrap().child,
        }
    }
}

/// Concatenate two adjacent sibling nodes of the same level and re-chunk canonically
/// across all levels `0..=left.level`.
fn merge_adjacent_nodes<V: ProllyValue>(
    left: &Arc<ProllyNode<V>>,
    right: &Arc<ProllyNode<V>>,
    fanout_mask: u64,
) -> Vec<Arc<ProllyNode<V>>> {
    debug_assert_eq!(left.level, right.level);
    match (left.kind(), right.kind()) {
        (NodeKind::Leaf(l), NodeKind::Leaf(r)) => {
            let mut merged = Vec::with_capacity(l.len() + r.len());
            merged.extend_from_slice(l);
            merged.extend_from_slice(r);
            chunk_leaves(merged, fanout_mask)
        }
        (NodeKind::Internal(l), NodeKind::Internal(r)) => {
            let mut merged = Vec::with_capacity(l.len() + r.len());
            if !l.is_empty()
                && !r.is_empty()
                && has_broken_right_edge(&l.last().unwrap().child, fanout_mask)
            {
                merged.extend_from_slice(&l[..l.len() - 1]);
                let coalesced =
                    merge_adjacent_nodes(&l.last().unwrap().child, &r[0].child, fanout_mask);
                merged.extend(coalesced.into_iter().map(InternalEntry::new));
                merged.extend_from_slice(&r[1..]);
            } else {
                merged.extend_from_slice(l);
                merged.extend_from_slice(r);
            }
            chunk_internals(merged, left.level, fanout_mask)
        }
        _ => unreachable!("sibling nodes always share level"),
    }
}

// ============================================================================
// Subtree-Skipping O(|Δ| log N) Merkle Diff Engine
// ============================================================================

struct DiffFrame<'a, V> {
    node: &'a ProllyNode<V>,
    /// `node.kind()`, resolved once on entry.
    kind: &'a NodeKind<V>,
    idx: usize,
}

impl<'a, V> DiffFrame<'a, V> {
    fn new(node: &'a ProllyNode<V>) -> Self {
        Self { node, kind: node.kind(), idx: 0 }
    }
}

/// Cursor walking a [`ProllyTree`] that can either inspect the current subtree node as a whole
/// (to skip identical 32-byte BLAKE3 hashes in $O(1)$!) or descend one level into its children.
struct DiffCursor<'a, V> {
    stack: Vec<DiffFrame<'a, V>>,
}

impl<'a, V> DiffCursor<'a, V> {
    fn new(root: &'a ProllyNode<V>) -> Self {
        Self {
            stack: vec![DiffFrame::new(root)],
        }
    }

    fn is_done(&self) -> bool {
        self.stack.is_empty()
    }

    /// Return the current whole subtree node if at index 0 of a frame, or current child/leaf.
    fn current_node(&self) -> Option<&'a ProllyNode<V>> {
        let top = self.stack.last()?;
        match top.kind {
            NodeKind::Internal(children) => Some(&children[top.idx].child),
            NodeKind::Leaf(_) => Some(top.node),
        }
    }

    /// Hash of [`current_node`](Self::current_node), read without visiting the node.
    fn current_hash(&self) -> Option<&'a [u8; 32]> {
        let top = self.stack.last()?;
        match top.kind {
            NodeKind::Internal(children) => Some(&children[top.idx].hash),
            NodeKind::Leaf(_) => Some(&top.node.hash),
        }
    }

    fn is_at_leaf_entry(&self) -> bool {
        matches!(self.stack.last().map(|f| f.kind), Some(NodeKind::Leaf(_)))
    }

    fn current_leaf_entry(&self) -> Option<&'a LeafEntry<V>> {
        let top = self.stack.last()?;
        match top.kind {
            NodeKind::Leaf(entries) => entries.get(top.idx),
            NodeKind::Internal(_) => None,
        }
    }

    /// Current minimum key remaining at the cursor head.
    fn current_min_key(&self) -> Option<&'a [u8]> {
        let top = self.stack.last()?;
        match top.kind {
            NodeKind::Leaf(entries) => Some(&entries[top.idx].key),
            NodeKind::Internal(children) => Some(children[top.idx].child.min_key()),
        }
    }

    /// Descend one level into the current internal child (or into the leaf entries).
    fn descend(&mut self) {
        if let Some(top) = self.stack.last()
            && let NodeKind::Internal(children) = top.kind
        {
            let child = &children[top.idx].child;
            self.stack.push(DiffFrame::new(child));
        }
    }

    /// Advance past the current element (either an entire skipped child subtree or a leaf entry).
    fn advance(&mut self) {
        while let Some(top) = self.stack.last_mut() {
            top.idx += 1;
            let len = match top.kind {
                NodeKind::Leaf(es) => es.len(),
                NodeKind::Internal(cs) => cs.len(),
            };
            if top.idx < len {
                return;
            }
            self.stack.pop();
        }
    }

    /// Skip the entire current leaf node (when two entire leaves have identical BLAKE3 hashes).
    fn skip_leaf_node(&mut self) {
        debug_assert!(self.is_at_leaf_entry());
        self.stack.pop();
        self.advance();
    }
}

fn diff_cursors<V: ProllyValue>(
    ca: &mut DiffCursor<'_, V>,
    cb: &mut DiffCursor<'_, V>,
    out: &mut Vec<ProllyDiff<V>>,
) {
    while !ca.is_done() && !cb.is_done() {
        // Fast O(1) subtree skip whenever both cursors sit at the start of identical-hash nodes!
        let a_at_node_start = !ca.is_at_leaf_entry() || ca.stack.last().unwrap().idx == 0;
        let b_at_node_start = !cb.is_at_leaf_entry() || cb.stack.last().unwrap().idx == 0;
        if a_at_node_start && b_at_node_start {
            if ca.current_hash() == cb.current_hash() {
                if ca.is_at_leaf_entry() {
                    ca.skip_leaf_node();
                } else {
                    ca.advance();
                }
                if cb.is_at_leaf_entry() {
                    cb.skip_leaf_node();
                } else {
                    cb.advance();
                }
                continue;
            }

            let na = ca.current_node().unwrap();
            let nb = cb.current_node().unwrap();

            // If one cursor is at an internal subtree strictly before the other cursor's min key,
            // emit the entire disjoint subtree directly without descending the other cursor!
            //
            // Smallest keys lie a whole descent away, so ask for one only if the largest keys, which
            // every node has at hand, leave room for a gap. Between versions they mostly coincide.
            let (max_a, max_b) = (na.max_key(), nb.max_key());
            let order = max_a.cmp(max_b);

            if order == Ordering::Less && max_a < nb.min_key() {
                emit_all_removed(na, out);
                if ca.is_at_leaf_entry() {
                    ca.skip_leaf_node();
                } else {
                    ca.advance();
                }
                continue;
            }
            if order == Ordering::Greater && max_b < na.min_key() {
                emit_all_added(nb, out);
                if cb.is_at_leaf_entry() {
                    cb.skip_leaf_node();
                } else {
                    cb.advance();
                }
                continue;
            }

            // Overlapping differing subtrees: descend whichever side is higher (or both).
            if !ca.is_at_leaf_entry() && (cb.is_at_leaf_entry() || na.level >= nb.level) {
                ca.descend();
                continue;
            }
            if !cb.is_at_leaf_entry() {
                cb.descend();
                continue;
            }
        } else {
            // Ensure both cursors are positioned at leaf entries before comparing keys.
            if !ca.is_at_leaf_entry() {
                let na = ca.current_node().unwrap();
                let kb = cb.current_min_key().unwrap();
                if na.max_key() < kb {
                    emit_all_removed(na, out);
                    ca.advance();
                } else {
                    ca.descend();
                }
                continue;
            }
            if !cb.is_at_leaf_entry() {
                let nb = cb.current_node().unwrap();
                let ka = ca.current_min_key().unwrap();
                if nb.max_key() < ka {
                    emit_all_added(nb, out);
                    cb.advance();
                } else {
                    cb.descend();
                }
                continue;
            }
        }

        // Both cursors are at leaf entries: compare keys directly.
        let ea = ca.current_leaf_entry().unwrap();
        let eb = cb.current_leaf_entry().unwrap();
        match (*ea.key).cmp(&*eb.key) {
            Ordering::Less => {
                out.push(ProllyDiff::Removed {
                    key: ea.key.to_vec(),
                    old: ea.value.clone(),
                });
                ca.advance();
            }
            Ordering::Greater => {
                out.push(ProllyDiff::Added {
                    key: eb.key.to_vec(),
                    new: eb.value.clone(),
                });
                cb.advance();
            }
            Ordering::Equal => {
                if ea.value != eb.value {
                    out.push(ProllyDiff::Modified {
                        key: ea.key.to_vec(),
                        old: ea.value.clone(),
                        new: eb.value.clone(),
                    });
                }
                ca.advance();
                cb.advance();
            }
        }
    }

    // Drain remaining entries on whichever side is non-empty.
    while !ca.is_done() {
        if !ca.is_at_leaf_entry() {
            emit_all_removed(ca.current_node().unwrap(), out);
            ca.advance();
        } else {
            let ea = ca.current_leaf_entry().unwrap();
            out.push(ProllyDiff::Removed {
                key: ea.key.to_vec(),
                old: ea.value.clone(),
            });
            ca.advance();
        }
    }
    while !cb.is_done() {
        if !cb.is_at_leaf_entry() {
            emit_all_added(cb.current_node().unwrap(), out);
            cb.advance();
        } else {
            let eb = cb.current_leaf_entry().unwrap();
            out.push(ProllyDiff::Added {
                key: eb.key.to_vec(),
                new: eb.value.clone(),
            });
            cb.advance();
        }
    }
}

fn emit_all_removed<V: Clone>(node: &ProllyNode<V>, out: &mut Vec<ProllyDiff<V>>) {
    match node.kind() {
        NodeKind::Leaf(entries) => {
            for e in entries {
                out.push(ProllyDiff::Removed {
                    key: e.key.to_vec(),
                    old: e.value.clone(),
                });
            }
        }
        NodeKind::Internal(children) => {
            for c in children {
                emit_all_removed(&c.child, out);
            }
        }
    }
}

fn emit_all_added<V: Clone>(node: &ProllyNode<V>, out: &mut Vec<ProllyDiff<V>>) {
    match node.kind() {
        NodeKind::Leaf(entries) => {
            for e in entries {
                out.push(ProllyDiff::Added {
                    key: e.key.to_vec(),
                    new: e.value.clone(),
                });
            }
        }
        NodeKind::Internal(children) => {
            for c in children {
                emit_all_added(&c.child, out);
            }
        }
    }
}

#[inline]
fn diff_key<V>(d: &ProllyDiff<V>) -> &[u8] {
    match d {
        ProllyDiff::Added { key, .. }
        | ProllyDiff::Removed { key, .. }
        | ProllyDiff::Modified { key, .. } => key,
    }
}

fn collect_all<'a, V>(node: &'a ProllyNode<V>, out: &mut Vec<(&'a [u8], &'a V)>) {
    match node.kind() {
        NodeKind::Leaf(entries) => {
            for e in entries {
                out.push((&e.key, &e.value));
            }
        }
        NodeKind::Internal(children) => {
            for c in children {
                collect_all(&c.child, out);
            }
        }
    }
}

fn collect_range<'a, V>(
    node: &'a ProllyNode<V>,
    start: Bound<&[u8]>,
    end: Bound<&[u8]>,
    out: &mut Vec<(&'a [u8], &'a V)>,
) {
    // Prune entire subtree if completely outside [start, end].
    let max_k = node.max_key();
    match start {
        Bound::Included(s) if max_k < s => return,
        Bound::Excluded(s) if max_k <= s => return,
        _ => {}
    }

    match node.kind() {
        NodeKind::Leaf(entries) => {
            for e in entries {
                let k = e.key.as_ref();
                let ge_start = match start {
                    Bound::Unbounded => true,
                    Bound::Included(s) => k >= s,
                    Bound::Excluded(s) => k > s,
                };
                if !ge_start {
                    continue;
                }
                let le_end = match end {
                    Bound::Unbounded => true,
                    Bound::Included(e) => k <= e,
                    Bound::Excluded(e) => k < e,
                };
                if !le_end {
                    break;
                }
                out.push((k, &e.value));
            }
        }
        NodeKind::Internal(children) => {
            let start_idx = match start {
                Bound::Unbounded => 0,
                Bound::Included(s) => children.partition_point(|c| c.max_key.as_ref() < s),
                Bound::Excluded(s) => children.partition_point(|c| c.max_key.as_ref() <= s),
            };
            for c in &children[start_idx..] {
                collect_range(&c.child, start, end, out);
                // Every later key is greater than this one. Deciding from it, and not from the next
                // child's smallest key, leaves that child unread.
                match end {
                    Bound::Included(e) | Bound::Excluded(e) if c.max_key.as_ref() >= e => break,
                    _ => {}
                }
            }
        }
    }
}

fn collect_prefix<'a, V>(node: &'a ProllyNode<V>, prefix: &[u8], out: &mut Vec<(&'a [u8], &'a V)>) {
    if prefix.is_empty() {
        collect_all(node, out);
        return;
    }
    match node.kind() {
        NodeKind::Leaf(entries) => {
            let idx = entries.partition_point(|e| e.key.as_ref() < prefix);
            for e in &entries[idx..] {
                if !e.key.starts_with(prefix) {
                    break;
                }
                out.push((&e.key, &e.value));
            }
        }
        NodeKind::Internal(children) => {
            let idx = children.partition_point(|c| c.max_key.as_ref() < prefix);
            for c in &children[idx..] {
                collect_prefix(&c.child, prefix, out);
                // As in `collect_range`: once a key past the prefix range is seen, stop.
                if !c.max_key.starts_with(prefix) {
                    break;
                }
            }
        }
    }
}
