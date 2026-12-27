//! [`RatelessEncoder`] & [`RatelessDecoder`]: **Rateless Invertible Bloom Lookup Tables**
//! (*Practical Rateless Set Reconciliation*, Yang, Gilad & Alizadeh, MIT, ACM SIGCOMM 2024).
//!
//! # Algorithm
//! Classic IBLTs require estimating the symmetric difference size $d = |A \Delta B|$ *before*
//! transmitting; underestimating fails completely and overestimating wastes bandwidth.
//! **Rateless IBLT** turns set reconciliation into an infinite fountain-code stream of
//! [`CodedSymbol`]s whose mapping probability decays as $p_k \approx \frac{1}{1 + k/2}$
//! ($\alpha = 0.5$ inverse-CDF skip schedule via `sqrt`). The sender streams symbols until
//! the receiver's cascading peeling decoder hits zero residual — succeeding in **1 RTT** with
//! only **$\approx 1.35 \cdot d$ coded symbols** for *any* unknown $d$ from $0$ to $10^6+$.
//!
//! # Where It Shines
//! - **1-RTT Edge/Cloud Chunk & Metadata Sync:** Reconciling dedup chunk sets (32-byte
//!   BLAKE3 digests), post-partition branch deltas, and replica divergence without knowing
//!   how far two peers drifted apart.
//! - **Zero Prior Estimation:** Works seamlessly whether $d = 0$ (decodes on symbol 1),
//!   $d = 10$, or $d = 50{,}000$ without extra round trips.
//!
//! # Example
//! ```
//! use mouklib::reconcile::{RatelessDecoder, RatelessEncoder};
//!
//! let local: Vec<u64> = (0..1_000).collect();
//! let mut remote: Vec<u64> = (50..1_050).collect(); // d = 100 symmetric differences
//!
//! let mut sender = RatelessEncoder::from_iter(remote.iter().copied());
//! let mut receiver = RatelessDecoder::from_iter(local.iter().copied());
//!
//! let mut sent = 0usize;
//! while !receiver.is_decoded() {
//!     receiver.add_remote_symbol(sender.next_symbol());
//!     sent += 1;
//! }
//! let (mut local_only, mut remote_only) = receiver.into_diff();
//! local_only.sort_unstable();
//! remote_only.sort_unstable();
//! assert_eq!(local_only, (0..50).collect::<Vec<_>>());
//! assert_eq!(remote_only, (1_000..1_050).collect::<Vec<_>>());
//! assert!(sent < 220, "expected ~1.35*d symbols, got {sent}");
//! ```
//!
//! # Untrusted Peers
//! A faulty or malicious peer can send symbols that belong to no set. The decoder stops when they
//! contradict each other, see [`RatelessDecoder::is_corrupt`], and never decodes after that. Other
//! made-up symbols just never decode, so also limit how many you accept.

use core::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use crate::hash::{hash_bytes_seeded, mix64};

// ============================================================================
// RatelessSymbol Trait (Fixed-Width XOR-able Identifiers)
// ============================================================================

/// Fixed-width XOR-able symbol supported by [`RatelessEncoder`] and [`RatelessDecoder`].
///
/// Built-in implementations cover `u64`, `u128`, `[u8; 16]`, and `[u8; 32]` (BLAKE3 digests).
pub trait RatelessSymbol: Copy + Eq + Default {
    /// Bitwise XOR `other` into `self` (`self ^= other`).
    fn xor_assign(&mut self, other: &Self);

    /// Deterministic high-avalanche 64-bit hash used both as peel-verification checksum
    /// and PRNG seed for the SIGCOMM '24 mapping schedule.
    fn hash64(&self) -> u64;
}

impl RatelessSymbol for u64 {
    #[inline(always)]
    fn xor_assign(&mut self, other: &Self) {
        *self ^= *other;
    }

    #[inline(always)]
    fn hash64(&self) -> u64 {
        mix64(*self ^ 0x9E37_79B9_7F4A_7C15)
    }
}

impl RatelessSymbol for u128 {
    #[inline(always)]
    fn xor_assign(&mut self, other: &Self) {
        *self ^= *other;
    }

    #[inline(always)]
    fn hash64(&self) -> u64 {
        let lo = *self as u64;
        let hi = (*self >> 64) as u64;
        mix64(lo ^ mix64(hi ^ 0xBF58_476D_1CE4_E5B9))
    }
}

impl RatelessSymbol for [u8; 16] {
    #[inline(always)]
    fn xor_assign(&mut self, other: &Self) {
        for (a, &b) in self.iter_mut().zip(other.iter()) {
            *a ^= b;
        }
    }

    #[inline(always)]
    fn hash64(&self) -> u64 {
        hash_bytes_seeded(self, 0x243F_6A88_85A3_08D3)
    }
}

impl RatelessSymbol for [u8; 32] {
    #[inline(always)]
    fn xor_assign(&mut self, other: &Self) {
        for (a, &b) in self.iter_mut().zip(other.iter()) {
            *a ^= b;
        }
    }

    #[inline(always)]
    fn hash64(&self) -> u64 {
        hash_bytes_seeded(self, 0x1319_8A2E_0370_7344)
    }
}

// ============================================================================
// SIGCOMM '24 Exact α = 0.5 Inverse-CDF Symbol Mapping Schedule
// ============================================================================

/// Deterministic infinite sequence of coded-symbol indices `0 = i_0 < i_1 < i_2 < ...`
/// following Yang et al. (SIGCOMM '24) with decay parameter $\alpha = 0.5$.
#[derive(Clone, Copy, Debug)]
struct SymbolMapping {
    prng: u64,
    last_idx: u64,
}

impl SymbolMapping {
    #[inline(always)]
    fn new(sym_hash: u64) -> Self {
        Self {
            prng: mix64(sym_hash ^ 0x517C_C1B7_2722_0A95),
            last_idx: 0,
        }
    }

    /// Return the current mapped index (`0` on the first call) and advance to the next index.
    #[inline(always)]
    fn current(&self) -> u64 {
        self.last_idx
    }

    /// Advance to the next coded symbol index using the exact $\alpha = 0.5$ inverse-CDF:
    /// $j = i + \lceil (i + 1.5)(u^{-1/2} - 1) \rceil$.
    #[inline(always)]
    fn advance(&mut self) -> u64 {
        self.prng = self.prng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let r = mix64(self.prng);
        // Uniform float strictly in (0, 1) with 53-bit precision.
        let u = ((r >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64));
        let delta = ((self.last_idx as f64 + 1.5) * (1.0 / u.sqrt() - 1.0)).ceil() as u64;
        self.last_idx = self.last_idx.saturating_add(delta.max(1));
        self.last_idx
    }
}

// ============================================================================
// CodedSymbol (Wire Format)
// ============================================================================

/// Single coded symbol emitted by [`RatelessEncoder::next_symbol`] and consumed by
/// [`RatelessDecoder::add_remote_symbol`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodedSymbol<S: RatelessSymbol> {
    pub count: i64,
    pub key_xor: S,
    pub hash_xor: u64,
}

impl<S: RatelessSymbol> Default for CodedSymbol<S> {
    #[inline]
    fn default() -> Self {
        Self {
            count: 0,
            key_xor: S::default(),
            hash_xor: 0,
        }
    }
}

impl<S: RatelessSymbol> CodedSymbol<S> {
    #[inline(always)]
    fn apply(&mut self, sym: &S, sym_hash: u64, dir: i64) {
        // Wraps, because a peer chooses the counts that it sends.
        self.count = self.count.wrapping_add(dir);
        self.key_xor.xor_assign(sym);
        self.hash_xor ^= sym_hash;
    }

    #[inline(always)]
    fn is_zero(&self) -> bool {
        self.count == 0 && self.hash_xor == 0 && self.key_xor == S::default()
    }

    /// A cell is pure (peelable) iff `|count| == 1` and its XOR checksum matches `key_xor.hash64()`.
    #[inline(always)]
    fn is_pure(&self) -> bool {
        (self.count == 1 || self.count == -1) && self.key_xor.hash64() == self.hash_xor
    }
}

// ============================================================================
// RatelessEncoder<S>
// ============================================================================

#[derive(Clone)]
struct EncodedSource<S: RatelessSymbol> {
    sym: S,
    hash: u64,
    mapping: SymbolMapping,
}

/// Streaming **Rateless IBLT Encoder** (MIT, SIGCOMM 2024) generating an unbounded stream
/// of [`CodedSymbol`]s from a local set in $O(1)$ amortized work per emitted symbol.
///
/// # Where It Shines
/// - **1-RTT Unknown-Delta Sync:** Stream symbols to a remote [`RatelessDecoder`] without
///   estimating difference size $d$ beforehand (~$1.35\cdot d$ total symbols for any $d$).
#[derive(Clone)]
pub struct RatelessEncoder<S: RatelessSymbol> {
    sources: Vec<EncodedSource<S>>,
    heap: BinaryHeap<Reverse<(u64, usize)>>,
    next_idx: u64,
}

impl<S: RatelessSymbol> Default for RatelessEncoder<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: RatelessSymbol> RatelessEncoder<S> {
    pub fn new() -> Self {
        Self {
            sources: Vec::new(),
            heap: BinaryHeap::new(),
            next_idx: 0,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            sources: Vec::with_capacity(cap),
            heap: BinaryHeap::with_capacity(cap),
            next_idx: 0,
        }
    }

    /// Add a source symbol to the encoder before streaming begins (`next_index() == 0`).
    ///
    /// Note: Symbols must be unique (duplicate additions cancel out via XOR).
    pub fn add_symbol(&mut self, sym: S) {
        debug_assert_eq!(
            self.next_idx, 0,
            "add all source symbols before calling next_symbol()"
        );
        let hash = sym.hash64();
        let mapping = SymbolMapping::new(hash);
        let id = self.sources.len();
        self.sources.push(EncodedSource { sym, hash, mapping });
        self.heap.push(Reverse((0, id)));
    }

    /// Number of source symbols loaded into this encoder.
    #[inline]
    pub fn source_count(&self) -> usize {
        self.sources.len()
    }

    /// Index of the next coded symbol that [`RatelessEncoder::next_symbol`] will produce.
    #[inline]
    pub fn next_index(&self) -> u64 {
        self.next_idx
    }

    /// Produce the next [`CodedSymbol`] in the infinite rateless stream.
    pub fn next_symbol(&mut self) -> CodedSymbol<S> {
        let cur = self.next_idx;
        self.next_idx += 1;
        let mut cell = CodedSymbol::default();

        while let Some(&Reverse((mapped_idx, id))) = self.heap.peek() {
            if mapped_idx != cur {
                break;
            }
            self.heap.pop();
            let src = &mut self.sources[id];
            cell.apply(&src.sym, src.hash, 1);
            let next = src.mapping.advance();
            self.heap.push(Reverse((next, id)));
        }
        cell
    }

    /// Convenience helper producing the next `count` coded symbols into a `Vec`.
    pub fn next_batch(&mut self, count: usize) -> Vec<CodedSymbol<S>> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(self.next_symbol());
        }
        out
    }
}

impl<S: RatelessSymbol> FromIterator<S> for RatelessEncoder<S> {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        let it = iter.into_iter();
        let (lb, _) = it.size_hint();
        let mut enc = Self::with_capacity(lb);
        for s in it {
            enc.add_symbol(s);
        }
        enc
    }
}

// ============================================================================
// RatelessDecoder<S>
// ============================================================================

#[derive(Clone)]
struct PeeledEntry<S: RatelessSymbol> {
    sym: S,
    hash: u64,
    dir: i64,
    mapping: SymbolMapping,
}

/// Streaming **Rateless IBLT Peeling Decoder** (MIT, SIGCOMM 2024).
///
/// Feed coded symbols from a remote peer via [`RatelessDecoder::add_remote_symbol`] until
/// [`RatelessDecoder::is_decoded`] returns `true`, then call [`RatelessDecoder::into_diff`]
/// to recover exact `(local_only, remote_only)` sets.
///
/// # Where It Shines
/// - **Chunk & Branch Reconciliation:** Recovers exact missing/extra `u64`, `u128`, or
///   32-byte BLAKE3 chunk IDs between peers in 1 RTT with minimal bandwidth overhead.
#[derive(Clone)]
pub struct RatelessDecoder<S: RatelessSymbol> {
    local: RatelessEncoder<S>,
    cells: Vec<CodedSymbol<S>>,
    nonzero_cells: usize,
    pure_queue: VecDeque<usize>,
    peeled: Vec<PeeledEntry<S>>,
    peeled_heap: BinaryHeap<Reverse<(u64, usize)>>,
    local_only: Vec<S>,
    remote_only: Vec<S>,
    corrupt: bool,
}

impl<S: RatelessSymbol> Default for RatelessDecoder<S> {
    fn default() -> Self {
        Self::new()
    }
}

impl<S: RatelessSymbol> RatelessDecoder<S> {
    pub fn new() -> Self {
        Self {
            local: RatelessEncoder::new(),
            cells: Vec::new(),
            nonzero_cells: 0,
            pure_queue: VecDeque::new(),
            peeled: Vec::new(),
            peeled_heap: BinaryHeap::new(),
            local_only: Vec::new(),
            remote_only: Vec::new(),
            corrupt: false,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            local: RatelessEncoder::with_capacity(cap),
            cells: Vec::new(),
            nonzero_cells: 0,
            pure_queue: VecDeque::new(),
            peeled: Vec::new(),
            peeled_heap: BinaryHeap::new(),
            local_only: Vec::new(),
            remote_only: Vec::new(),
            corrupt: false,
        }
    }

    /// Add a local symbol before receiving remote coded symbols.
    pub fn add_local_symbol(&mut self, sym: S) {
        self.local.add_symbol(sym);
    }

    /// Number of remote coded symbols processed so far.
    #[inline]
    pub fn received_symbols(&self) -> usize {
        self.cells.len()
    }

    /// Returns `true` once at least one coded symbol has been received and all residual cells
    /// have peeled cleanly to zero (meaning the full symmetric difference has been recovered).
    ///
    /// Always `false` if [`RatelessDecoder::is_corrupt`].
    #[inline]
    pub fn is_decoded(&self) -> bool {
        !self.corrupt && !self.cells.is_empty() && self.nonzero_cells == 0
    }

    /// Returns `true` once the remote symbols have contradicted each other, so that no set can have
    /// produced them. The peer is faulty or malicious.
    ///
    /// This is final: the decoder ignores all further symbols, and the differences recovered so far
    /// can't be trusted. Start over with a new decoder.
    #[inline]
    pub fn is_corrupt(&self) -> bool {
        self.corrupt
    }

    /// Inspect currently recovered local-only symbols (`local \ remote`).
    #[inline]
    pub fn local_only(&self) -> &[S] {
        &self.local_only
    }

    /// Inspect currently recovered remote-only symbols (`remote \ local`).
    #[inline]
    pub fn remote_only(&self) -> &[S] {
        &self.remote_only
    }

    /// Consume the decoder and return `(local_only, remote_only)`.
    #[inline]
    pub fn into_diff(self) -> (Vec<S>, Vec<S>) {
        (self.local_only, self.remote_only)
    }

    /// Ingest the next coded symbol from the remote peer and run cascading peeling.
    ///
    /// Returns `true` if the reconciliation is now completely decoded. If it returns `false`, check
    /// [`RatelessDecoder::is_corrupt`] before asking an untrusted peer for more.
    pub fn add_remote_symbol(&mut self, remote: CodedSymbol<S>) -> bool {
        if self.corrupt {
            return false;
        }
        let idx = self.cells.len();
        let cur = idx as u64;
        let local = self.local.next_symbol();

        // Difference cell: local - remote.
        let mut cell = CodedSymbol {
            count: local.count.wrapping_sub(remote.count),
            key_xor: local.key_xor,
            hash_xor: local.hash_xor ^ remote.hash_xor,
        };
        cell.key_xor.xor_assign(&remote.key_xor);

        // Strip any already-peeled symbols whose mapping lands on `cur`.
        while let Some(&Reverse((mapped_idx, pid))) = self.peeled_heap.peek() {
            if mapped_idx != cur {
                break;
            }
            self.peeled_heap.pop();
            let entry = &mut self.peeled[pid];
            cell.apply(&entry.sym, entry.hash, -entry.dir);
            let next = entry.mapping.advance();
            self.peeled_heap.push(Reverse((next, pid)));
        }

        if !cell.is_zero() {
            self.nonzero_cells += 1;
        }
        let pure = cell.is_pure();
        self.cells.push(cell);
        if pure {
            self.pure_queue.push_back(idx);
            self.peel_cascade();
        }
        self.is_decoded()
    }

    fn peel_cascade(&mut self) {
        let num_cells = self.cells.len() as u64;
        while let Some(idx) = self.pure_queue.pop_front() {
            let cell = self.cells[idx];
            if !cell.is_pure() {
                continue;
            }
            // Each element empties the cell it was found in for good, so there can't be more
            // elements than cells. Made-up cells could yield the same element forever.
            if self.peeled.len() >= self.cells.len() {
                self.corrupt = true;
                self.pure_queue.clear();
                return;
            }
            let sym = cell.key_xor;
            let hash = cell.hash_xor;
            let dir = cell.count; // +1 = local_only, -1 = remote_only

            if dir == 1 {
                self.local_only.push(sym);
            } else {
                self.remote_only.push(sym);
            }

            let mut mapping = SymbolMapping::new(hash);
            while mapping.current() < num_cells {
                let cidx = mapping.current() as usize;
                let was_zero = self.cells[cidx].is_zero();
                self.cells[cidx].apply(&sym, hash, -dir);
                let now_zero = self.cells[cidx].is_zero();
                if !was_zero && now_zero {
                    self.nonzero_cells -= 1;
                } else if was_zero && !now_zero {
                    self.nonzero_cells += 1;
                }
                if self.cells[cidx].is_pure() {
                    self.pure_queue.push_back(cidx);
                }
                mapping.advance();
            }

            // Park this peeled symbol at its next future coded index >= num_cells.
            let next_future = mapping.current();
            let pid = self.peeled.len();
            self.peeled.push(PeeledEntry {
                sym,
                hash,
                dir,
                mapping,
            });
            self.peeled_heap.push(Reverse((next_future, pid)));
        }
    }
}

impl<S: RatelessSymbol> FromIterator<S> for RatelessDecoder<S> {
    fn from_iter<I: IntoIterator<Item = S>>(iter: I) -> Self {
        let it = iter.into_iter();
        let (lb, _) = it.size_hint();
        let mut dec = Self::with_capacity(lb);
        for s in it {
            dec.add_local_symbol(s);
        }
        dec
    }
}
