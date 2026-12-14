//! [`LoserTree`] & [`PrefixLoserTree`]: **Branchless Tournament Tree of Losers** for
//! high-throughput $k$-way merging (Knuth TAOCP Vol. 3 / Sanders / TigerBeetle branchless
//! `cmov` + Graefe prefix-truncated byte keys).
//!
//! # Why a Branchless Loser Tree Beats `BinaryHeap` and `slice::sort`
//! Merging $k$ sorted runs is the inner loop of LSM-tree compaction, range scans, external
//! merge sort, and multi-shard streaming aggregations:
//! - **Half the comparisons of a binary min-heap:** A binary heap does 2 comparisons per level
//!   (pick smaller child, then compare with parent) and suffers data-dependent loads (`child`
//!   depends on the previous comparison). A loser tree does **1 comparison per level**, and the
//!   entire path from leaf `r` to root `1` (`(m + r) >> 1`, `>> 1`, ...) is statically known
//!   before the first comparison starts, allowing out-of-order L1 loads in parallel.
//! - **Zero branch mispredictions via `select_unpredictable` (`cmov`):** Comparisons along a
//!   balanced tournament path are ~50/50 unpredictable (`log2(k) / 2` branch misses per element
//!   in a naive branching loser tree). Using [`core::hint::select_unpredictable`] forces
//!   branchless conditional moves (`cmov`), driving branch misses near zero and IPC above 4.
//! - **Prefix-accelerated byte-key merging ([`PrefixLoserTree`]):** For variable-length keys
//!   (`&[u8]`, `Vec<u8>`, S3 object keys, LSM records), internal nodes hold only a 16-byte
//!   `(prefix: u64, run_tag: u32)` pair while full `(K, V)` payloads stay stationary in a flat
//!   leaf array. Distinct 8-byte big-endian prefixes resolve in a single `u64` comparison +
//!   `cmov` without chasing heap pointers or moving payloads.
//! - **Stable LSM priority:** Equal keys always break ties by ascending `run_idx` (`0` wins
//!   over `1`), matching newest-wins LSM compaction and scan semantics.
//!
//! # Example
//! ```
//! use mouklib::merge::{LoserTree, PrefixLoserTree, merge_slices};
//!
//! // Fast k-way merge of sorted slices:
//! let runs: [&[u64]; 3] = [&[1, 5, 9], &[2, 5, 8], &[0, 3, 10]];
//! assert_eq!(merge_slices(&runs), vec![0, 1, 2, 3, 5, 5, 8, 9, 10]);
//!
//! // Prefix-accelerated byte-key merge with newest-run-wins tie breaking:
//! let mut streams = [
//!     vec![(b"alpha".as_slice(), "memtable"), (b"gamma", "memtable")].into_iter(),
//!     vec![(b"alpha".as_slice(), "sst0"), (b"beta", "sst0")].into_iter(),
//! ];
//! let init: Vec<_> = streams.iter_mut().map(|it| it.next()).collect();
//! let mut tree = PrefixLoserTree::from_initial(init);
//! let mut merged = Vec::new();
//! while let Some((run, k, v)) = tree.pop_and_refill(|r| streams[r].next()) {
//!     merged.push((run, k, v));
//! }
//! assert_eq!(
//!     merged,
//!     vec![
//!         (0, b"alpha".as_slice(), "memtable"),
//!         (1, b"alpha".as_slice(), "sst0"),
//!         (1, b"beta".as_slice(), "sst0"),
//!         (0, b"gamma".as_slice(), "memtable"),
//!     ]
//! );
//! ```

use core::hint::select_unpredictable;

/// High bit of `run_tag` indicates an exhausted run or power-of-two padding slot.
const EMPTY_BIT: u32 = 1u32 << 31;
/// Lower 31 bits of `run_tag` store the zero-based run index.
const RUN_MASK: u32 = !EMPTY_BIT;

#[derive(Clone, Copy, Debug)]
struct Node<K: Copy> {
    key: K,
    run_tag: u32,
}

/// Branchless single-level tournament step when all `m` slots in the tree are active.
///
/// Uses bitwise boolean composition (no short-circuit branches) and
/// `core::hint::select_unpredictable` so LLVM emits conditional moves (`cmov`).
#[inline(always)]
fn step_full<K: Copy + Ord>(node: &mut Node<K>, winner_key: &mut K, winner_tag: &mut u32) {
    let nkey = node.key;
    let ntag = node.run_tag;
    let wkey = *winner_key;
    let wtag = *winner_tag;

    let key_lt = nkey < wkey;
    let key_eq = nkey == wkey;
    let tag_lt = ntag < wtag;
    let node_wins = key_lt | (key_eq & tag_lt);

    node.key = select_unpredictable(node_wins, wkey, nkey);
    node.run_tag = select_unpredictable(node_wins, wtag, ntag);
    *winner_key = select_unpredictable(node_wins, nkey, wkey);
    *winner_tag = select_unpredictable(node_wins, ntag, wtag);
}

/// Branchless single-level tournament step when one or more runs are exhausted (or `k` was
/// padded up to a power of two).
///
/// Ordering is `(is_empty, key, run_idx)`: active runs always beat empty slots, and two
/// active runs compare by `(key, run_idx)`.
#[inline(always)]
fn step_partial<K: Copy + Ord>(node: &mut Node<K>, winner_key: &mut K, winner_tag: &mut u32) {
    let nkey = node.key;
    let ntag = node.run_tag;
    let wkey = *winner_key;
    let wtag = *winner_tag;

    let diff_empty = ((ntag ^ wtag) as i32) < 0;
    let winner_empty = (wtag as i32) < 0;
    let key_lt = nkey < wkey;
    let key_eq = nkey == wkey;
    let tag_lt = ntag < wtag;
    let normal_lt = key_lt | (key_eq & tag_lt);
    let node_wins = select_unpredictable(diff_empty, winner_empty, normal_lt);

    node.key = select_unpredictable(node_wins, wkey, nkey);
    node.run_tag = select_unpredictable(node_wins, wtag, ntag);
    *winner_key = select_unpredictable(node_wins, nkey, wkey);
    *winner_tag = select_unpredictable(node_wins, ntag, wtag);
}

/// Compare two nodes during initial bottom-up construction (`a` strictly before `b`).
#[inline(always)]
fn node_less<K: Copy + Ord>(a: Node<K>, b: Node<K>) -> bool {
    let diff_empty = ((a.run_tag ^ b.run_tag) as i32) < 0;
    let b_empty = (b.run_tag as i32) < 0;
    let normal_lt = (a.key < b.key) | ((a.key == b.key) & (a.run_tag < b.run_tag));
    select_unpredictable(diff_empty, b_empty, normal_lt)
}

#[derive(Clone, Debug)]
struct LoserTreeInner<K: Copy> {
    /// Power-of-two array of length `m`. `nodes[1..m]` hold the `m - 1` internal losers.
    nodes: Box<[Node<K>]>,
    winner_key: K,
    winner_tag: u32,
    active_runs: usize,
    m: usize,
    depth: u32,
}

/// Replay `DEPTH` levels of a full power-of-two loser tree (`m = 1 << DEPTH`).
///
/// Masking `run` with `m - 1` proves `1 <= p < m` to LLVM at compile time in 100% safe Rust,
/// eliminating every bounds check inside the tournament chain so `cmp + sbb + cmovb` never
/// loses EFLAGS to an intermediate range check.
#[inline(always)]
fn replay_full_depth<K: Copy + Ord, const DEPTH: usize>(
    nodes: &mut [Node<K>],
    winner_key: &mut K,
    winner_tag: &mut u32,
) {
    let m = 1usize << DEPTH;
    if nodes.len() < m {
        unreachable!();
    }
    let mut wkey = *winner_key;
    let mut wtag = *winner_tag;
    let run = (wtag as usize) & (m - 1);
    let mut p = (m + run) >> 1;
    // Constant trip count `DEPTH`: LLVM fully unrolls this loop and proves `p < m <= nodes.len()`.
    for _ in 0..DEPTH {
        step_full(&mut nodes[p], &mut wkey, &mut wtag);
        p >>= 1;
    }
    *winner_key = wkey;
    *winner_tag = wtag;
}

/// Replay `DEPTH` levels of a partial (padded or partially exhausted) loser tree.
#[inline(always)]
fn replay_partial_depth<K: Copy + Ord, const DEPTH: usize>(
    nodes: &mut [Node<K>],
    winner_key: &mut K,
    winner_tag: &mut u32,
) {
    let m = 1usize << DEPTH;
    if nodes.len() < m {
        unreachable!();
    }
    let mut wkey = *winner_key;
    let mut wtag = *winner_tag;
    let run = (wtag as usize) & (m - 1);
    let mut p = (m + run) >> 1;
    for _ in 0..DEPTH {
        step_partial(&mut nodes[p], &mut wkey, &mut wtag);
        p >>= 1;
    }
    *winner_key = wkey;
    *winner_tag = wtag;
}

impl<K: Copy + Ord> LoserTreeInner<K> {
    /// Replay the tournament path from `winner_tag`'s leaf up to the root (`p = 1`).
    #[inline(always)]
    fn replay_full(&mut self) {
        let nodes = &mut *self.nodes;
        match self.depth {
            0 => {}
            1 => replay_full_depth::<K, 1>(nodes, &mut self.winner_key, &mut self.winner_tag),
            2 => replay_full_depth::<K, 2>(nodes, &mut self.winner_key, &mut self.winner_tag),
            3 => replay_full_depth::<K, 3>(nodes, &mut self.winner_key, &mut self.winner_tag),
            4 => replay_full_depth::<K, 4>(nodes, &mut self.winner_key, &mut self.winner_tag),
            5 => replay_full_depth::<K, 5>(nodes, &mut self.winner_key, &mut self.winner_tag),
            6 => replay_full_depth::<K, 6>(nodes, &mut self.winner_key, &mut self.winner_tag),
            7 => replay_full_depth::<K, 7>(nodes, &mut self.winner_key, &mut self.winner_tag),
            8 => replay_full_depth::<K, 8>(nodes, &mut self.winner_key, &mut self.winner_tag),
            _ => {
                let mut wkey = self.winner_key;
                let mut wtag = self.winner_tag;
                let run = (wtag & RUN_MASK) as usize;
                let mut idx = (self.m + run) >> 1;
                while idx > 0 {
                    step_full(&mut nodes[idx], &mut wkey, &mut wtag);
                    idx >>= 1;
                }
                self.winner_key = wkey;
                self.winner_tag = wtag;
            }
        }
    }

    #[inline(always)]
    fn replay_partial(&mut self) {
        let nodes = &mut *self.nodes;
        match self.depth {
            0 => {}
            1 => replay_partial_depth::<K, 1>(nodes, &mut self.winner_key, &mut self.winner_tag),
            2 => replay_partial_depth::<K, 2>(nodes, &mut self.winner_key, &mut self.winner_tag),
            3 => replay_partial_depth::<K, 3>(nodes, &mut self.winner_key, &mut self.winner_tag),
            4 => replay_partial_depth::<K, 4>(nodes, &mut self.winner_key, &mut self.winner_tag),
            5 => replay_partial_depth::<K, 5>(nodes, &mut self.winner_key, &mut self.winner_tag),
            6 => replay_partial_depth::<K, 6>(nodes, &mut self.winner_key, &mut self.winner_tag),
            7 => replay_partial_depth::<K, 7>(nodes, &mut self.winner_key, &mut self.winner_tag),
            8 => replay_partial_depth::<K, 8>(nodes, &mut self.winner_key, &mut self.winner_tag),
            _ => {
                let mut wkey = self.winner_key;
                let mut wtag = self.winner_tag;
                let run = (wtag & RUN_MASK) as usize;
                let mut idx = (self.m + run) >> 1;
                while idx > 0 {
                    step_partial(&mut nodes[idx], &mut wkey, &mut wtag);
                    idx >>= 1;
                }
                self.winner_key = wkey;
                self.winner_tag = wtag;
            }
        }
    }
}

/// Branchless $k$-way Tournament Tree of Losers for `Copy + Ord` keys.
///
/// # Where It Shines
/// - **LSM Compaction & External Merge Sort:** Replaces `BinaryHeap` (`2 * log2(k)` branchy
///   comparisons) with `log2(k)` branchless `cmov` comparisons and statically addressable
///   parent nodes that issue L1 loads in parallel.
/// - **Deterministic Stability:** Equal keys break ties by ascending `run_idx`, so run `0`
///   always emits before run `1`.
/// - **Zero-Dependency, Safe Rust:** Handles arbitrary $k$ (including $0$, $1$, and
///   non-power-of-two counts) without requiring `K: Default`.
#[derive(Clone, Debug)]
pub struct LoserTree<K: Copy> {
    inner: Option<LoserTreeInner<K>>,
    num_runs: usize,
}

impl<K: Copy + Ord> LoserTree<K> {
    /// Build a loser tree in $O(k)$ time from the initial element of each sorted run.
    ///
    /// Pass `None` for any run that starts empty.
    ///
    /// # Panics
    /// Panics if the number of runs exceeds `2^31 - 1`.
    pub fn from_initial(initial: impl IntoIterator<Item = Option<K>>) -> Self {
        let items: Vec<Option<K>> = initial.into_iter().collect();
        let num_runs = items.len();
        assert!(
            num_runs <= RUN_MASK as usize,
            "LoserTree supports at most {} runs",
            RUN_MASK
        );

        // Locate any active key to initialize padding/exhausted slots without needing `K: Default`.
        let mut seed_key: Option<K> = None;
        let mut active_runs = 0usize;
        for &opt in &items {
            if let Some(k) = opt {
                if seed_key.is_none() {
                    seed_key = Some(k);
                }
                active_runs += 1;
            }
        }

        let Some(seed) = seed_key else {
            return Self {
                inner: None,
                num_runs,
            };
        };

        let m = num_runs.next_power_of_two();
        let depth = m.trailing_zeros();

        if m == 1 {
            // Single non-empty run: no internal nodes needed.
            return Self {
                inner: Some(LoserTreeInner {
                    nodes: Box::new([]),
                    winner_key: seed,
                    winner_tag: 0,
                    active_runs: 1,
                    m: 1,
                    depth: 0,
                }),
                num_runs,
            };
        }

        let mut winners = Vec::with_capacity(m);
        for (idx, opt) in items.into_iter().enumerate() {
            match opt {
                Some(key) => winners.push(Node {
                    key,
                    run_tag: idx as u32,
                }),
                None => winners.push(Node {
                    key: seed,
                    run_tag: (idx as u32) | EMPTY_BIT,
                }),
            }
        }
        for idx in num_runs..m {
            winners.push(Node {
                key: seed,
                run_tag: (idx as u32) | EMPTY_BIT,
            });
        }

        let mut nodes = vec![
            Node {
                key: seed,
                run_tag: EMPTY_BIT,
            };
            m
        ]
        .into_boxed_slice();

        // Bottom-up O(m) tournament: at each level `base`, pair winners[2*i] vs winners[2*i+1],
        // advancing the smaller element into winners[i] and recording the larger in nodes[base+i].
        let mut base = m >> 1;
        while base > 0 {
            for i in 0..base {
                let a = winners[i * 2];
                let b = winners[i * 2 + 1];
                if node_less(a, b) {
                    winners[i] = a;
                    nodes[base + i] = b;
                } else {
                    winners[i] = b;
                    nodes[base + i] = a;
                }
            }
            base >>= 1;
        }

        let overall = winners[0];
        Self {
            inner: Some(LoserTreeInner {
                nodes,
                winner_key: overall.key,
                winner_tag: overall.run_tag,
                active_runs,
                m,
                depth,
            }),
            num_runs,
        }
    }

    /// Number of input runs configured when this tree was constructed.
    #[inline]
    pub fn num_runs(&self) -> usize {
        self.num_runs
    }

    /// Number of non-exhausted runs currently remaining in the tree.
    #[inline]
    pub fn active_runs(&self) -> usize {
        self.inner.as_ref().map_or(0, |i| i.active_runs)
    }

    /// Returns `true` when every run has been exhausted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_runs() == 0
    }

    /// Inspect the current minimum `(run_idx, key)` without advancing the tree.
    #[inline(always)]
    pub fn peek_winner(&self) -> Option<(usize, K)> {
        let inner = self.inner.as_ref()?;
        if inner.active_runs == 0 {
            return None;
        }
        Some(((inner.winner_tag & RUN_MASK) as usize, inner.winner_key))
    }

    /// Replace the current winner with the next key from that same run and replay the
    /// tournament in `log2(m)` branchless comparisons.
    ///
    /// Does nothing if the tree is already empty.
    #[inline(always)]
    pub fn replace_winner(&mut self, next_key: K) {
        let Some(inner) = self.inner.as_mut() else {
            return;
        };
        if inner.active_runs == 0 {
            return;
        }
        inner.winner_key = next_key;
        if inner.active_runs == inner.m {
            inner.replay_full();
        } else {
            inner.replay_partial();
        }
    }

    /// Mark the current winner's run as exhausted and promote the next smallest active run.
    ///
    /// Does nothing if the tree is already empty.
    #[inline(always)]
    pub fn exhaust_winner(&mut self) {
        let Some(inner) = self.inner.as_mut() else {
            return;
        };
        if inner.active_runs == 0 {
            return;
        }
        inner.active_runs -= 1;
        inner.winner_tag |= EMPTY_BIT;
        if inner.active_runs > 0 {
            inner.replay_partial();
        }
    }

    /// Replace the current winner with `Some(next_key)` or exhaust its run on `None`.
    #[inline(always)]
    pub fn advance_winner(&mut self, next_key: Option<K>) {
        match next_key {
            Some(k) => self.replace_winner(k),
            None => self.exhaust_winner(),
        }
    }

    /// Pop the current winning `(run_idx, key)` and immediately refill that run via `refill`.
    #[inline(always)]
    pub fn pop_and_refill<F>(&mut self, refill: F) -> Option<(usize, K)>
    where
        F: FnOnce(usize) -> Option<K>,
    {
        let (run, key) = self.peek_winner()?;
        self.advance_winner(refill(run));
        Some((run, key))
    }
}

#[inline(never)]
fn merge_full_loop<K: Copy + Ord, const DEPTH: usize>(
    inner: &mut LoserTreeInner<K>,
    tails: &mut [&[K]],
    out: &mut Vec<K>,
) {
    let m = 1usize << DEPTH;
    if inner.nodes.len() < m || tails.len() < m {
        unreachable!();
    }
    let nodes = &mut inner.nodes[..m];
    let tails = &mut tails[..m];
    let mut wkey = inner.winner_key;
    let mut wtag = inner.winner_tag;

    loop {
        out.push(wkey);
        let run = (wtag as usize) & (m - 1);
        let tail = &mut tails[run];
        if let Some((&next, rest)) = tail.split_first() {
            *tail = rest;
            wkey = next;
            let mut p = (m + run) >> 1;
            for _ in 0..DEPTH {
                step_full(&mut nodes[p], &mut wkey, &mut wtag);
                p >>= 1;
            }
        } else {
            inner.active_runs -= 1;
            inner.winner_key = wkey;
            inner.winner_tag = wtag | EMPTY_BIT;
            if inner.active_runs > 0 {
                inner.replay_partial();
            }
            break;
        }
    }
}

#[inline(never)]
fn merge_partial_loop<K: Copy + Ord, const DEPTH: usize>(
    inner: &mut LoserTreeInner<K>,
    tails: &mut [&[K]],
    out: &mut Vec<K>,
) {
    let m = 1usize << DEPTH;
    if inner.nodes.len() < m {
        unreachable!();
    }
    let nodes = &mut inner.nodes[..m];
    let mut wkey = inner.winner_key;
    let mut wtag = inner.winner_tag;

    while inner.active_runs > 1 {
        out.push(wkey);
        let run = (wtag as usize) & (m - 1);
        let tail = &mut tails[run];
        if let Some((&next, rest)) = tail.split_first() {
            *tail = rest;
            wkey = next;
            let mut p = (m + run) >> 1;
            for _ in 0..DEPTH {
                step_partial(&mut nodes[p], &mut wkey, &mut wtag);
                p >>= 1;
            }
        } else {
            inner.active_runs -= 1;
            wtag |= EMPTY_BIT;
            if inner.active_runs > 0 {
                let mut p = (m + run) >> 1;
                for _ in 0..DEPTH {
                    step_partial(&mut nodes[p], &mut wkey, &mut wtag);
                    p >>= 1;
                }
            }
        }
    }

    inner.winner_key = wkey;
    inner.winner_tag = wtag;
}

/// Merge $k$ pre-sorted slices into `out` using a branchless [`LoserTree`].
///
/// Appends all elements from `runs` in non-decreasing sorted order into `out`.
/// Hoists the tree depth dispatch outside the hot loop so the compiler unrolls the
/// branchless tournament path and eliminates bounds checks in 100% safe Rust.
pub fn merge_slices_into<K: Copy + Ord>(runs: &[&[K]], out: &mut Vec<K>) {
    let total: usize = runs.iter().map(|s| s.len()).sum();
    if total == 0 {
        return;
    }
    out.reserve(total);

    if runs.len() == 1 {
        out.extend_from_slice(runs[0]);
        return;
    }
    if runs.len() == 2 {
        merge_two_slices_into(runs[0], runs[1], out);
        return;
    }

    // Track remaining unread tails for each run (after seeding the initial element into the tree).
    let mut tails: Vec<&[K]> = Vec::with_capacity(runs.len());
    let mut initial: Vec<Option<K>> = Vec::with_capacity(runs.len());
    for &run in runs {
        if let Some((&first, rest)) = run.split_first() {
            initial.push(Some(first));
            tails.push(rest);
        } else {
            initial.push(None);
            tails.push(&[]);
        }
    }

    let mut tree = LoserTree::from_initial(initial);
    let Some(inner) = tree.inner.as_mut() else {
        return;
    };

    // Fast path while every slot in the power-of-two tree is active.
    if inner.active_runs == inner.m {
        if const { core::mem::size_of::<K>() <= 8 } {
            match inner.depth {
                1 => merge_full_loop::<K, 1>(inner, &mut tails, out),
                2 => merge_full_loop::<K, 2>(inner, &mut tails, out),
                3 => merge_full_loop::<K, 3>(inner, &mut tails, out),
                4 => merge_full_loop::<K, 4>(inner, &mut tails, out),
                5 => merge_full_loop::<K, 5>(inner, &mut tails, out),
                6 => merge_full_loop::<K, 6>(inner, &mut tails, out),
                7 => merge_full_loop::<K, 7>(inner, &mut tails, out),
                8 => merge_full_loop::<K, 8>(inner, &mut tails, out),
                _ => {
                    while inner.active_runs == inner.m {
                        let run = (inner.winner_tag & RUN_MASK) as usize;
                        out.push(inner.winner_key);
                        let tail = &mut tails[run];
                        if let Some((&next, rest)) = tail.split_first() {
                            *tail = rest;
                            inner.winner_key = next;
                            inner.replay_full();
                        } else {
                            inner.active_runs -= 1;
                            inner.winner_tag |= EMPTY_BIT;
                            if inner.active_runs > 0 {
                                inner.replay_partial();
                            }
                        }
                    }
                }
            }
        } else {
            while inner.active_runs == inner.m {
                let run = (inner.winner_tag & RUN_MASK) as usize;
                out.push(inner.winner_key);
                let tail = &mut tails[run];
                if let Some((&next, rest)) = tail.split_first() {
                    *tail = rest;
                    inner.winner_key = next;
                    inner.replay_full();
                } else {
                    inner.active_runs -= 1;
                    inner.winner_tag |= EMPTY_BIT;
                    if inner.active_runs > 0 {
                        inner.replay_partial();
                    }
                }
            }
        }
    }

    // Tail phase (or non-power-of-two `k`): still branchless inside the tournament tree.
    if inner.active_runs > 1 {
        if const { core::mem::size_of::<K>() <= 8 } {
            match inner.depth {
                1 => merge_partial_loop::<K, 1>(inner, &mut tails, out),
                2 => merge_partial_loop::<K, 2>(inner, &mut tails, out),
                3 => merge_partial_loop::<K, 3>(inner, &mut tails, out),
                4 => merge_partial_loop::<K, 4>(inner, &mut tails, out),
                5 => merge_partial_loop::<K, 5>(inner, &mut tails, out),
                6 => merge_partial_loop::<K, 6>(inner, &mut tails, out),
                7 => merge_partial_loop::<K, 7>(inner, &mut tails, out),
                8 => merge_partial_loop::<K, 8>(inner, &mut tails, out),
                _ => {
                    while inner.active_runs > 1 {
                        let run = (inner.winner_tag & RUN_MASK) as usize;
                        out.push(inner.winner_key);
                        let tail = &mut tails[run];
                        if let Some((&next, rest)) = tail.split_first() {
                            *tail = rest;
                            inner.winner_key = next;
                            inner.replay_partial();
                        } else {
                            inner.active_runs -= 1;
                            inner.winner_tag |= EMPTY_BIT;
                            if inner.active_runs > 0 {
                                inner.replay_partial();
                            }
                        }
                    }
                }
            }
        } else {
            while inner.active_runs > 1 {
                let run = (inner.winner_tag & RUN_MASK) as usize;
                out.push(inner.winner_key);
                let tail = &mut tails[run];
                if let Some((&next, rest)) = tail.split_first() {
                    *tail = rest;
                    inner.winner_key = next;
                    inner.replay_partial();
                } else {
                    inner.active_runs -= 1;
                    inner.winner_tag |= EMPTY_BIT;
                    if inner.active_runs > 0 {
                        inner.replay_partial();
                    }
                }
            }
        }
    }

    // Only one active run left: bulk-copy its winner and remaining tail via `memcpy`.
    if inner.active_runs == 1 {
        let run = (inner.winner_tag & RUN_MASK) as usize;
        out.push(inner.winner_key);
        out.extend_from_slice(tails[run]);
        inner.active_runs = 0;
    }
}

/// Fast branch-light 2-way merge specialization.
#[inline]
fn merge_two_slices_into<K: Copy + Ord>(a: &[K], b: &[K], out: &mut Vec<K>) {
    let mut i = 0;
    let mut j = 0;
    while i < a.len() && j < b.len() {
        let av = a[i];
        let bv = b[j];
        let take_a = av <= bv;
        out.push(select_unpredictable(take_a, av, bv));
        i += usize::from(take_a);
        j += usize::from(!take_a);
    }
    if i < a.len() {
        out.extend_from_slice(&a[i..]);
    }
    if j < b.len() {
        out.extend_from_slice(&b[j..]);
    }
}

/// Merge $k$ pre-sorted slices into a newly allocated sorted `Vec<K>`.
pub fn merge_slices<K: Copy + Ord>(runs: &[&[K]]) -> Vec<K> {
    let total: usize = runs.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(total);
    merge_slices_into(runs, &mut out);
    out
}

/// Merge $k$ pre-sorted slices into `out`, deduplicating adjacent equal keys.
pub fn merge_slices_dedup_into<K: Copy + Ord>(runs: &[&[K]], out: &mut Vec<K>) {
    let start_len = out.len();
    merge_slices_into(runs, out);
    if out.len() > start_len + 1 {
        let mut write = start_len + 1;
        for read in (start_len + 1)..out.len() {
            if out[read] != out[write - 1] {
                out[write] = out[read];
                write += 1;
            }
        }
        out.truncate(write);
    }
}

// ============================================================================
// Prefix-Accelerated Branchless Loser Tree for Variable-Length Byte Keys
// ============================================================================

/// Compute the longest common prefix length in bytes between two slices.
///
/// Useful when setting `prefix_offset` on [`PrefixLoserTree::with_prefix_offset`] for a
/// bounded range scan `[lower_bound, upper_bound)`: every key `k` with `lo <= k < hi`
/// mathematically shares `common_prefix_len(lo, hi)` leading bytes.
#[inline]
pub fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let limit = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= limit {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        let diff = wa ^ wb;
        if diff != 0 {
            #[cfg(target_endian = "little")]
            let byte_off = (diff.trailing_zeros() >> 3) as usize;
            #[cfg(target_endian = "big")]
            let byte_off = (diff.leading_zeros() >> 3) as usize;
            return i + byte_off;
        }
        i += 8;
    }
    while i < limit && a[i] == b[i] {
        i += 1;
    }
    i
}

/// Extract a big-endian 8-byte comparable prefix starting at `offset`, right-padded with `0`.
///
/// Order preservation property: for any two slices sharing the same `offset`-byte prefix,
/// `encode_key_prefix(a, offset) < encode_key_prefix(b, offset)` strictly implies `a < b`.
/// When the 8-byte prefixes are equal, the caller falls back to comparing the full slices.
#[inline(always)]
pub fn encode_key_prefix(key: &[u8], offset: usize) -> u64 {
    let tail = key.get(offset..).unwrap_or(&[]);
    if tail.len() >= 8 {
        u64::from_be_bytes([
            tail[0], tail[1], tail[2], tail[3], tail[4], tail[5], tail[6], tail[7],
        ])
    } else {
        let mut buf = [0u8; 8];
        buf[..tail.len()].copy_from_slice(tail);
        u64::from_be_bytes(buf)
    }
}

#[derive(Clone, Copy, Debug)]
struct PrefixNode {
    prefix: u64,
    run_tag: u32,
}

const _: () = assert!(core::mem::size_of::<PrefixNode>() == 16);

/// Out-of-line tie breaker invoked only when two active keys share the exact same 8-byte
/// prefix at `prefix_offset`.
#[inline(never)]
fn compare_prefix_tie<K: AsRef<[u8]>, V>(
    leaves: &[Option<(K, V)>],
    node_run: usize,
    winner_run: usize,
    prefix_offset: usize,
) -> bool {
    let a = leaves[node_run]
        .as_ref()
        .expect("active prefix loser node must have a leaf")
        .0
        .as_ref();
    let b = leaves[winner_run]
        .as_ref()
        .expect("active prefix loser winner must have a leaf")
        .0
        .as_ref();
    let a_tail = a.get(prefix_offset..).unwrap_or(&[]);
    let b_tail = b.get(prefix_offset..).unwrap_or(&[]);
    match a_tail.cmp(b_tail) {
        core::cmp::Ordering::Less => true,
        core::cmp::Ordering::Greater => false,
        core::cmp::Ordering::Equal => node_run < winner_run,
    }
}

#[inline(always)]
fn step_prefix_full<K: AsRef<[u8]>, V>(
    node: &mut PrefixNode,
    w_prefix: &mut u64,
    w_tag: &mut u32,
    leaves: &[Option<(K, V)>],
    prefix_offset: usize,
) {
    let np = node.prefix;
    let nt = node.run_tag;
    let wp = *w_prefix;
    let wt = *w_tag;

    let node_wins = if np != wp {
        np < wp
    } else {
        compare_prefix_tie(
            leaves,
            (nt & RUN_MASK) as usize,
            (wt & RUN_MASK) as usize,
            prefix_offset,
        )
    };

    node.prefix = select_unpredictable(node_wins, wp, np);
    node.run_tag = select_unpredictable(node_wins, wt, nt);
    *w_prefix = select_unpredictable(node_wins, np, wp);
    *w_tag = select_unpredictable(node_wins, nt, wt);
}

#[inline(always)]
fn step_prefix_partial<K: AsRef<[u8]>, V>(
    node: &mut PrefixNode,
    w_prefix: &mut u64,
    w_tag: &mut u32,
    leaves: &[Option<(K, V)>],
    prefix_offset: usize,
) {
    let np = node.prefix;
    let nt = node.run_tag;
    let wp = *w_prefix;
    let wt = *w_tag;

    let diff_empty = ((nt ^ wt) as i32) < 0;
    let node_wins = if diff_empty {
        (wt as i32) < 0
    } else if (wt as i32) < 0 {
        // Both empty: arbitrary deterministic tie-break without dereferencing `leaves`.
        nt < wt
    } else if np != wp {
        np < wp
    } else {
        compare_prefix_tie(
            leaves,
            (nt & RUN_MASK) as usize,
            (wt & RUN_MASK) as usize,
            prefix_offset,
        )
    };

    node.prefix = select_unpredictable(node_wins, wp, np);
    node.run_tag = select_unpredictable(node_wins, wt, nt);
    *w_prefix = select_unpredictable(node_wins, np, wp);
    *w_tag = select_unpredictable(node_wins, nt, wt);
}

#[inline(always)]
fn prefix_node_less<K: AsRef<[u8]>, V>(
    a: PrefixNode,
    b: PrefixNode,
    leaves: &[Option<(K, V)>],
    prefix_offset: usize,
) -> bool {
    let diff_empty = ((a.run_tag ^ b.run_tag) as i32) < 0;
    if diff_empty {
        (b.run_tag as i32) < 0
    } else if (b.run_tag as i32) < 0 {
        a.run_tag < b.run_tag
    } else if a.prefix != b.prefix {
        a.prefix < b.prefix
    } else {
        compare_prefix_tie(
            leaves,
            (a.run_tag & RUN_MASK) as usize,
            (b.run_tag & RUN_MASK) as usize,
            prefix_offset,
        )
    }
}

/// Prefix-accelerated branchless $k$-way loser tree for variable-length byte keys
/// (`K: AsRef<[u8]>`) paired with stationary values `V`.
///
/// # Where It Shines
/// - **LSM SSTable Compaction & `ListObjectsV2` Range Scans:** Internal tree nodes are
///   16 bytes (`(prefix: u64, run_tag: u32)`), fitting up to 32 runs inside 8 L1 cache lines.
///   Full `(K, V)` entries stay stationary in `leaves[run]` and are never swapped or copied
///   inside the tree.
/// - **Common-Prefix Skipping:** Passing `prefix_offset = common_prefix_len(lo, hi)` via
///   [`Self::with_prefix_offset`] skips shared bucket/tenant/folder prefixes so the 8-byte
///   `u64` prefix differentiates keys immediately without touching heap-allocated byte slices.
/// - **LSM Newest-Wins Priority:** Duplicate keys always emit in ascending `run_idx` order.
#[derive(Debug)]
pub struct PrefixLoserTree<K: AsRef<[u8]>, V> {
    nodes: Box<[PrefixNode]>,
    leaves: Box<[Option<(K, V)>]>,
    winner_prefix: u64,
    winner_tag: u32,
    active_runs: usize,
    m: usize,
    depth: u32,
    prefix_offset: usize,
    #[cfg(debug_assertions)]
    expected_prefix: Option<Vec<u8>>,
}

impl<K: AsRef<[u8]>, V> PrefixLoserTree<K, V> {
    /// Build a prefix-accelerated loser tree from the first `(key, value)` of each run.
    pub fn from_initial(initial: impl IntoIterator<Item = Option<(K, V)>>) -> Self {
        Self::with_prefix_offset(initial, 0)
    }

    /// Build a prefix-accelerated loser tree skipping a shared `prefix_offset`-byte prefix.
    ///
    /// # Invariant
    /// Every key inserted into this tree (initially and via refill) must have identical bytes
    /// in `0..prefix_offset` (guaranteed whenever keys come from a range `[lo, hi)` with
    /// `prefix_offset <= common_prefix_len(lo, hi)`). Checked with `debug_assert!` in debug
    /// builds.
    pub fn with_prefix_offset(
        initial: impl IntoIterator<Item = Option<(K, V)>>,
        prefix_offset: usize,
    ) -> Self {
        let leaves: Box<[Option<(K, V)>]> = initial.into_iter().collect();
        let num_runs = leaves.len();
        assert!(
            num_runs <= RUN_MASK as usize,
            "PrefixLoserTree supports at most {} runs",
            RUN_MASK
        );

        #[cfg(debug_assertions)]
        let mut expected_prefix: Option<Vec<u8>> = None;

        let mut active_runs = 0usize;
        for (_k, _) in leaves.iter().flatten() {
            active_runs += 1;
            #[cfg(debug_assertions)]
            if prefix_offset > 0 {
                let bytes = _k.as_ref();
                debug_assert!(
                    bytes.len() >= prefix_offset,
                    "key shorter than prefix_offset ({} < {})",
                    bytes.len(),
                    prefix_offset
                );
                let p = &bytes[..prefix_offset];
                if let Some(exp) = expected_prefix.as_deref() {
                    debug_assert_eq!(p, exp, "key violated shared prefix_offset invariant");
                } else {
                    expected_prefix = Some(p.to_vec());
                }
            }
        }

        if active_runs == 0 {
            return Self {
                nodes: Box::new([]),
                leaves,
                winner_prefix: 0,
                winner_tag: EMPTY_BIT,
                active_runs: 0,
                m: 0,
                depth: 0,
                prefix_offset,
                #[cfg(debug_assertions)]
                expected_prefix,
            };
        }

        let m = num_runs.next_power_of_two();
        let depth = m.trailing_zeros();

        if m == 1 {
            let prefix = encode_key_prefix(leaves[0].as_ref().unwrap().0.as_ref(), prefix_offset);
            return Self {
                nodes: Box::new([]),
                leaves,
                winner_prefix: prefix,
                winner_tag: 0,
                active_runs: 1,
                m: 1,
                depth: 0,
                prefix_offset,
                #[cfg(debug_assertions)]
                expected_prefix,
            };
        }

        let mut winners = Vec::with_capacity(m);
        for (idx, opt) in leaves.iter().enumerate() {
            match opt {
                Some((k, _)) => winners.push(PrefixNode {
                    prefix: encode_key_prefix(k.as_ref(), prefix_offset),
                    run_tag: idx as u32,
                }),
                None => winners.push(PrefixNode {
                    prefix: u64::MAX,
                    run_tag: (idx as u32) | EMPTY_BIT,
                }),
            }
        }
        for idx in num_runs..m {
            winners.push(PrefixNode {
                prefix: u64::MAX,
                run_tag: (idx as u32) | EMPTY_BIT,
            });
        }

        let mut nodes = vec![
            PrefixNode {
                prefix: u64::MAX,
                run_tag: EMPTY_BIT,
            };
            m
        ]
        .into_boxed_slice();

        let mut base = m >> 1;
        while base > 0 {
            for i in 0..base {
                let a = winners[i * 2];
                let b = winners[i * 2 + 1];
                if prefix_node_less(a, b, &leaves, prefix_offset) {
                    winners[i] = a;
                    nodes[base + i] = b;
                } else {
                    winners[i] = b;
                    nodes[base + i] = a;
                }
            }
            base >>= 1;
        }

        let overall = winners[0];
        Self {
            nodes,
            leaves,
            winner_prefix: overall.prefix,
            winner_tag: overall.run_tag,
            active_runs,
            m,
            depth,
            prefix_offset,
            #[cfg(debug_assertions)]
            expected_prefix,
        }
    }

    /// Number of input runs configured at construction.
    #[inline]
    pub fn num_runs(&self) -> usize {
        self.leaves.len()
    }

    /// Number of non-exhausted runs currently remaining.
    #[inline]
    pub fn active_runs(&self) -> usize {
        self.active_runs
    }

    /// Returns `true` when all runs are exhausted.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_runs == 0
    }

    /// Borrow the current winning `(run_idx, &key, &value)` without advancing.
    #[inline(always)]
    pub fn peek_winner(&self) -> Option<(usize, &K, &V)> {
        if self.active_runs == 0 {
            return None;
        }
        let run = (self.winner_tag & RUN_MASK) as usize;
        let (k, v) = self.leaves[run].as_ref()?;
        Some((run, k, v))
    }

    /// Pop the current winning `(run_idx, key, value)` and replace that run with `next`
    /// (`None` exhausts the run).
    #[inline(always)]
    pub fn pop_and_replace(&mut self, next: Option<(K, V)>) -> Option<(usize, K, V)> {
        if self.active_runs == 0 {
            return None;
        }
        let run = (self.winner_tag & RUN_MASK) as usize;

        #[cfg(debug_assertions)]
        if let Some((ref k, _)) = next
            && self.prefix_offset > 0
        {
            let bytes = k.as_ref();
            debug_assert!(
                bytes.len() >= self.prefix_offset,
                "refill key shorter than prefix_offset"
            );
            if let Some(exp) = self.expected_prefix.as_deref() {
                debug_assert_eq!(
                    &bytes[..self.prefix_offset],
                    exp,
                    "refill key violated shared prefix_offset invariant"
                );
            }
        }

        let new_prefix = next
            .as_ref()
            .map(|(k, _)| encode_key_prefix(k.as_ref(), self.prefix_offset));
        let popped = core::mem::replace(&mut self.leaves[run], next)?;

        match new_prefix {
            Some(prefix) => {
                self.winner_prefix = prefix;
                if self.active_runs == self.m {
                    self.replay_full();
                } else {
                    self.replay_partial();
                }
            }
            None => {
                self.active_runs -= 1;
                self.winner_prefix = u64::MAX;
                self.winner_tag |= EMPTY_BIT;
                if self.active_runs > 0 {
                    self.replay_partial();
                }
            }
        }

        Some((run, popped.0, popped.1))
    }

    /// Pop the current winner and invoke `refill(run_idx)` to obtain its run's next item.
    #[inline(always)]
    pub fn pop_and_refill<F>(&mut self, refill: F) -> Option<(usize, K, V)>
    where
        F: FnOnce(usize) -> Option<(K, V)>,
    {
        if self.active_runs == 0 {
            return None;
        }
        let run = (self.winner_tag & RUN_MASK) as usize;
        let next = refill(run);
        self.pop_and_replace(next)
    }

    /// Fallible variant of [`Self::pop_and_refill`], suited to disk-backed iterators such as
    /// SSTable block cursors.
    ///
    /// Calls `refill(run_idx)` before mutating the tree so an `Err` leaves the tree state
    /// intact.
    #[inline(always)]
    pub fn try_pop_and_refill<E, F>(&mut self, refill: F) -> Result<Option<(usize, K, V)>, E>
    where
        F: FnOnce(usize) -> Result<Option<(K, V)>, E>,
    {
        if self.active_runs == 0 {
            return Ok(None);
        }
        let run = (self.winner_tag & RUN_MASK) as usize;
        let next = refill(run)?;
        Ok(self.pop_and_replace(next))
    }

    #[inline(always)]
    fn replay_full(&mut self) {
        let nodes = &mut *self.nodes;
        let leaves = &*self.leaves;
        let off = self.prefix_offset;
        match self.depth {
            0 => {}
            1 => replay_prefix_full_depth::<K, V, 1>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            2 => replay_prefix_full_depth::<K, V, 2>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            3 => replay_prefix_full_depth::<K, V, 3>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            4 => replay_prefix_full_depth::<K, V, 4>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            5 => replay_prefix_full_depth::<K, V, 5>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            6 => replay_prefix_full_depth::<K, V, 6>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            _ => {
                let mut wp = self.winner_prefix;
                let mut wt = self.winner_tag;
                let run = (wt & RUN_MASK) as usize;
                let mut idx = (self.m + run) >> 1;
                while idx > 0 {
                    step_prefix_full(&mut nodes[idx], &mut wp, &mut wt, leaves, off);
                    idx >>= 1;
                }
                self.winner_prefix = wp;
                self.winner_tag = wt;
            }
        }
    }

    #[inline(always)]
    fn replay_partial(&mut self) {
        let nodes = &mut *self.nodes;
        let leaves = &*self.leaves;
        let off = self.prefix_offset;
        match self.depth {
            0 => {}
            1 => replay_prefix_partial_depth::<K, V, 1>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            2 => replay_prefix_partial_depth::<K, V, 2>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            3 => replay_prefix_partial_depth::<K, V, 3>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            4 => replay_prefix_partial_depth::<K, V, 4>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            5 => replay_prefix_partial_depth::<K, V, 5>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            6 => replay_prefix_partial_depth::<K, V, 6>(
                nodes,
                &mut self.winner_prefix,
                &mut self.winner_tag,
                leaves,
                off,
            ),
            _ => {
                let mut wp = self.winner_prefix;
                let mut wt = self.winner_tag;
                let run = (wt & RUN_MASK) as usize;
                let mut idx = (self.m + run) >> 1;
                while idx > 0 {
                    step_prefix_partial(&mut nodes[idx], &mut wp, &mut wt, leaves, off);
                    idx >>= 1;
                }
                self.winner_prefix = wp;
                self.winner_tag = wt;
            }
        }
    }
}

#[inline(always)]
fn replay_prefix_full_depth<K: AsRef<[u8]>, V, const DEPTH: usize>(
    nodes: &mut [PrefixNode],
    winner_prefix: &mut u64,
    winner_tag: &mut u32,
    leaves: &[Option<(K, V)>],
    prefix_offset: usize,
) {
    let m = 1usize << DEPTH;
    if nodes.len() < m {
        unreachable!();
    }
    let mut wp = *winner_prefix;
    let mut wt = *winner_tag;
    let run = (wt as usize) & (m - 1);
    let mut p = (m + run) >> 1;
    for _ in 0..DEPTH {
        step_prefix_full(&mut nodes[p], &mut wp, &mut wt, leaves, prefix_offset);
        p >>= 1;
    }
    *winner_prefix = wp;
    *winner_tag = wt;
}

#[inline(always)]
fn replay_prefix_partial_depth<K: AsRef<[u8]>, V, const DEPTH: usize>(
    nodes: &mut [PrefixNode],
    winner_prefix: &mut u64,
    winner_tag: &mut u32,
    leaves: &[Option<(K, V)>],
    prefix_offset: usize,
) {
    let m = 1usize << DEPTH;
    if nodes.len() < m {
        unreachable!();
    }
    let mut wp = *winner_prefix;
    let mut wt = *winner_tag;
    let run = (wt as usize) & (m - 1);
    let mut p = (m + run) >> 1;
    for _ in 0..DEPTH {
        step_prefix_partial(&mut nodes[p], &mut wp, &mut wt, leaves, prefix_offset);
        p >>= 1;
    }
    *winner_prefix = wp;
    *winner_tag = wt;
}

#[cfg(test)]
mod tests {
    use super::*;

    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    #[test]
    fn loser_tree_edge_cases() {
        // 0 runs
        let t0: LoserTree<u64> = LoserTree::from_initial([]);
        assert!(t0.is_empty());
        assert_eq!(t0.peek_winner(), None);

        // All empty runs
        let t_empty: LoserTree<u64> = LoserTree::from_initial([None, None, None]);
        assert!(t_empty.is_empty());
        assert_eq!(t_empty.num_runs(), 3);
        assert_eq!(t_empty.peek_winner(), None);

        // Single run
        let mut t1 = LoserTree::from_initial([Some(42u64)]);
        assert_eq!(t1.peek_winner(), Some((0, 42)));
        t1.replace_winner(99);
        assert_eq!(t1.peek_winner(), Some((0, 99)));
        t1.exhaust_winner();
        assert!(t1.is_empty());
        assert_eq!(t1.peek_winner(), None);

        // Single active run among many empties
        let mut t_sparse = LoserTree::from_initial([None, None, Some(7u64), None, None]);
        assert_eq!(t_sparse.active_runs(), 1);
        assert_eq!(t_sparse.peek_winner(), Some((2, 7)));
        t_sparse.exhaust_winner();
        assert!(t_sparse.is_empty());
    }

    #[test]
    fn loser_tree_exact_across_many_k() {
        let mut rng = SplitMix64(0xCAFE_BABE_1234_5678);
        for k in [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 100, 300,
        ] {
            let mut runs: Vec<Vec<u64>> = Vec::with_capacity(k);
            let mut expected = Vec::new();
            for r in 0..k {
                // Mix empty, tiny, and medium runs.
                let len = if r % 7 == 0 {
                    0
                } else {
                    (rng.next() as usize) % 45
                };
                let mut v: Vec<u64> = (0..len).map(|_| rng.next() % 500).collect();
                v.sort_unstable();
                expected.extend_from_slice(&v);
                runs.push(v);
            }
            expected.sort_unstable();

            let slices: Vec<&[u64]> = runs.iter().map(|v| v.as_slice()).collect();
            let merged = merge_slices(&slices);
            assert_eq!(merged, expected, "merge_slices mismatch for k={k}");

            // Also verify dedup merge
            let mut dedup_expected = expected.clone();
            dedup_expected.dedup();
            let mut dedup_out = Vec::new();
            merge_slices_dedup_into(&slices, &mut dedup_out);
            assert_eq!(dedup_out, dedup_expected, "dedup mismatch for k={k}");
        }
    }

    #[test]
    fn loser_tree_stable_tie_breaking() {
        let runs: Vec<Vec<u64>> = vec![
            vec![10, 20, 20, 40],
            vec![10, 20, 30],
            vec![10, 20, 40],
            vec![10, 30, 40],
        ];
        let mut iters: Vec<_> = runs.into_iter().map(|v| v.into_iter()).collect();
        let init: Vec<_> = iters.iter_mut().map(|it| it.next()).collect();
        let mut tree = LoserTree::from_initial(init);

        let mut out = Vec::new();
        while let Some((run, key)) = tree.pop_and_refill(|r| iters[r].next()) {
            out.push((key, run));
        }

        assert_eq!(
            out,
            vec![
                (10, 0),
                (10, 1),
                (10, 2),
                (10, 3),
                (20, 0),
                (20, 0),
                (20, 1),
                (20, 2),
                (30, 1),
                (30, 3),
                (40, 0),
                (40, 2),
                (40, 3),
            ]
        );
    }

    #[test]
    fn prefix_loser_tree_nul_bytes_and_short_keys() {
        let runs: Vec<Vec<(Vec<u8>, usize)>> = vec![
            vec![
                (b"".to_vec(), 1),
                (b"a".to_vec(), 2),
                (b"a\0\0".to_vec(), 3),
                (b"abcdefgh".to_vec(), 4),
                (b"abcdefgh\0".to_vec(), 5),
                (b"abcdefgh0".to_vec(), 6),
            ],
            vec![
                (b"\0".to_vec(), 10),
                (b"a\0".to_vec(), 11),
                (b"a\0\x01".to_vec(), 12),
                (b"abcdefgh".to_vec(), 13),
                (b"abcdefgh\0\0".to_vec(), 14),
            ],
            vec![
                (b"a".to_vec(), 20),
                (b"abcdefgh".to_vec(), 21),
                (b"abcdefgh1".to_vec(), 22),
            ],
        ];

        let mut expected = Vec::new();
        for (r, run) in runs.iter().enumerate() {
            for (k, v) in run {
                expected.push((k.clone(), r, *v));
            }
        }
        expected.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut iters: Vec<_> = runs.into_iter().map(|v| v.into_iter()).collect();
        let init: Vec<_> = iters.iter_mut().map(|it| it.next()).collect();
        let mut tree = PrefixLoserTree::from_initial(init);

        let mut actual = Vec::new();
        while let Some((run, k, v)) = tree.pop_and_refill(|r| iters[r].next()) {
            actual.push((k, run, v));
        }
        assert_eq!(actual, expected);
    }

    #[test]
    fn prefix_loser_tree_common_prefix_skip_and_fallible_refill() {
        let lo = b"tenant-42/bucket-logs/2026/12/14/0000";
        let hi = b"tenant-42/bucket-logs/2026/12/14/9999";
        let off = common_prefix_len(lo, hi);
        assert_eq!(off, b"tenant-42/bucket-logs/2026/12/14/".len());

        let mut rng = SplitMix64(0xDEAD_BEEF_4242);
        let k = 20usize;
        let mut runs: Vec<Vec<(Vec<u8>, u64)>> = Vec::with_capacity(k);
        let mut expected = Vec::new();
        for r in 0..k {
            let mut run = Vec::new();
            let count = (rng.next() % 30) as usize;
            for _ in 0..count {
                let suffix = format!("{:04}-{:012x}", rng.next() % 200, rng.next());
                let mut key = b"tenant-42/bucket-logs/2026/12/14/".to_vec();
                key.extend_from_slice(suffix.as_bytes());
                let val = rng.next();
                run.push((key, val));
            }
            run.sort_by(|a, b| a.0.cmp(&b.0));
            for (key, val) in &run {
                expected.push((key.clone(), r, *val));
            }
            runs.push(run);
        }
        expected.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut iters: Vec<_> = runs.into_iter().map(|v| v.into_iter()).collect();
        let init: Vec<_> = iters.iter_mut().map(|it| it.next()).collect();
        let mut tree = PrefixLoserTree::with_prefix_offset(init, off);

        let mut actual = Vec::new();
        while let Some((run, key, val)) = tree
            .try_pop_and_refill::<(), _>(|r| Ok(iters[r].next()))
            .unwrap()
        {
            actual.push((key, run, val));
        }
        assert_eq!(actual, expected);

        // Also verify error leaves tree untouched.
        let mut err_tree = PrefixLoserTree::from_initial([Some((b"a".to_vec(), 1u32))]);
        let res: Result<Option<_>, &str> = err_tree.try_pop_and_refill(|_| Err("io error"));
        assert_eq!(res, Err("io error"));
        assert_eq!(err_tree.peek_winner(), Some((0, &b"a".to_vec(), &1u32)));
    }
}
