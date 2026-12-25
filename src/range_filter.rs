//! Adversary-proof optimal range filters: static **Grafite** ([`GrafiteFilter`], SIGMOD '24)
//! built directly on [`crate::elias_fano::EliasFano`] and dynamic **Memento Filter**
//! ([`MementoFilter`], SIGMOD '25).
//!
//! # Why Range Filters?
//! Point Bloom/Binary-Fuse filters can only reject point lookups (`get(k)`). Range queries
//! (`ListObjectsV2`, POSIX `readdir`, LSM extent range scans `[lo, hi]`) bypass Bloom filters
//! completely and hit every SSTable or remote shard. Older heuristic range filters (SuRF,
//! Rosetta, SNARF) suffer catastrophic false-positive spikes under correlated or adversarial
//! workloads (querying empty ranges adjacent to real keys).
//!
//! - **[`GrafiteFilter`] (Costa, Ferragina & Vinciguerra, SIGMOD 2024):** Static, optimal,
//!   range-length-agnostic range filter backed by [`crate::elias_fano::EliasFano`]. Uses a
//!   block-local cyclic locality-preserving hash $h(x) = (\text{hash}(\lfloor x / M \rfloor) +
//!   (x \bmod M)) \bmod M$ with $M = 2^{\lceil \log_2 n \rceil + (B - 2)}$, guaranteeing
//!   **zero false negatives**, **zero correlated false positives** within distance $M$, and
//!   worst-case adversarial $\text{FPP} \le \min(1, \ell / 2^{B - 2})$ in $B$ bits/key and
//!   $O(1)$ BMI2-accelerated query time.
//! - **[`MementoFilter`] (Eslami & Dayan, SIGMOD 2025):** Dynamic adversary-proof range
//!   filter supporting `insert` and `remove` for MemTables, B-trees, and dirty CoW branch
//!   overlays. Partitions keys into `prefix = key >> r` and $r$-bit sorted `memento` suffixes
//!   stored in a compact dynamic bucket table backed by [`crate::f14::F14ValueMap`].
//!
//! # Example
//! ```
//! use mouklib::range_filter::{GrafiteFilter, MementoFilter};
//!
//! let keys: Vec<u64> = (0..10_000).map(|i| i * 1_000).collect();
//!
//! // Static optimal Grafite filter (~14 bits/key) for SSTables / snapshots
//! let grafite = GrafiteFilter::build(&keys, 14);
//! assert!(grafite.may_contain(5_000));
//! assert!(grafite.may_contain_range(4_900, 5_100));
//! assert!(!grafite.may_contain_range(5_100, 5_900));
//!
//! // Dynamic Memento filter (supports insert/remove) for MemTables & dirty overlays
//! let mut memento = MementoFilter::new(10_000, 8, 12);
//! for &k in &keys {
//!     memento.insert(k);
//! }
//! assert!(memento.may_contain_range(4_900, 5_100));
//! assert!(!memento.may_contain_range(5_100, 5_900));
//! memento.remove(5_000);
//! ```

use crate::elias_fano::EliasFano;
use crate::f14::F14ValueMap;
use crate::hash::mix64;
use crate::image::{ImageError, Load, Mappable, Store};

/// Pack the first up to 8 bytes of a byte slice into a big-endian order-preserving `u64`
/// for range-filtering string/path prefixes (`ListObjectsV2`, POSIX `readdir`).
#[inline]
pub fn bytes_prefix_to_u64(bytes: &[u8]) -> u64 {
    let mut buf = [0u8; 8];
    let n = bytes.len().min(8);
    buf[..n].copy_from_slice(&bytes[..n]);
    u64::from_be_bytes(buf)
}

/// Compute the inclusive `[lo, hi]` `u64` range covering all keys whose byte representation
/// starts with `prefix` (exact for prefixes `<= 8` bytes; conservative superset for `> 8` bytes).
///
/// *Note:* A prefix of `p < 8` bytes spans `2^(8 * (8 - p))` integer values in `u64` space;
/// for tight range filtering of short prefixes, either ensure `n * 2^(B - 2) > 2^(8*(8-p))`
/// or strip any fixed shared directory prefix before calling [`bytes_prefix_to_u64`].
#[inline]
pub fn bytes_prefix_range_u64(prefix: &[u8]) -> (u64, u64) {
    let lo = bytes_prefix_to_u64(prefix);
    if prefix.len() >= 8 {
        return (lo, lo);
    }
    let shift = (8 - prefix.len()) * 8;
    let hi = lo | ((1u64 << shift) - 1);
    (lo, hi)
}

// ============================================================================
// 1. GrafiteFilter (SIGMOD '24 — Optimal Static Adversary-Proof Range Filter)
// ============================================================================

/// Static adversary-proof optimal range filter (**Grafite**, SIGMOD '24) built directly on
/// [`crate::elias_fano::EliasFano`].
///
/// # Where It Shines
/// - **Immutable SSTables, Snapshots & Extent Indexes:** Answers range emptiness queries
///   `[lo, hi]` in $O(1)$ using 1–2 BMI2 `pdep`-accelerated Elias-Fano `next_geq` calls,
///   achieving provable worst-case $\text{FPP} \le \min(1, \ell / 2^{B-2})$ in $\approx B$
///   bits/key regardless of key distribution or adversarial correlated queries.
///
/// # Example
/// ```
/// use mouklib::range_filter::GrafiteFilter;
///
/// let gf = GrafiteFilter::build(&[100, 500, 1_000], 14);
/// assert!(gf.may_contain_range(450, 550));
/// assert!(!gf.may_contain_range(600, 900));
/// ```
#[derive(Clone, Debug)]
pub struct GrafiteFilter {
    ef: EliasFano,
    /// Number of hash universe bits `m` (`M = 2^m`, `1 <= m <= 63`, or `64` -> full identity).
    universe_bits: u32,
    /// `M - 1` bitmask (when `universe_bits < 64`).
    mask: u64,
    seed: u64,
    num_keys: usize,
    bits_per_key_target: u32,
}

impl Mappable for GrafiteFilter {
    const KIND: [u8; 4] = *b"GRAF";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.num_keys as u64);
        out.word(self.seed);
        out.word(self.universe_bits as u64 | (self.bits_per_key_target as u64) << 32);
        out.nested(&self.ef);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let (num_keys, seed, bits) = (from.size()?, from.word()?, from.word()?);
        let (universe_bits, bits_per_key_target) = (bits as u32, (bits >> 32) as u32);
        if universe_bits > 63 {
            return Err(ImageError::BadHeader);
        }
        let mask = (1 << universe_bits) - 1;
        Ok(Self {
            ef: from.nested()?,
            universe_bits,
            mask,
            seed,
            num_keys,
            bits_per_key_target,
        })
    }
}

impl GrafiteFilter {
    /// Build a static `GrafiteFilter` over `keys` (need not be sorted) with target budget
    /// `bits_per_key` (clamped to `4..=64`; typical values `10..=20`).
    ///
    /// Theoretical worst-case FPR for any range of length $\ell = \text{hi} - \text{lo} + 1$ is
    /// bounded by $\min(1, \ell / 2^{\text{bits\_per\_key} - 2})$.
    pub fn build(keys: &[u64], bits_per_key: u32) -> Self {
        Self::build_with_seed(keys, bits_per_key, 0x67AF_17E0_2024_516D)
    }

    /// Build a static `GrafiteFilter` with an explicit random hash seed.
    pub fn build_with_seed(keys: &[u64], bits_per_key: u32, seed: u64) -> Self {
        let bpk = bits_per_key.clamp(4, 64);
        if keys.is_empty() {
            return Self {
                ef: EliasFano::from_sorted(&[]),
                universe_bits: 0,
                mask: 0,
                seed,
                num_keys: 0,
                bits_per_key_target: bpk,
            };
        }

        let n = keys.len();
        let log_n = (usize::BITS - (n - 1).leading_zeros()).max(1);
        let extra = bpk.saturating_sub(2);
        let universe_bits = (log_n + extra).min(63);
        let mask = (1u64 << universe_bits) - 1;

        let mut hashed: Vec<u64> = Vec::with_capacity(n);
        for &k in keys {
            hashed.push(Self::lph(k, universe_bits, mask, seed));
        }
        hashed.sort_unstable();
        hashed.dedup();

        let ef = EliasFano::from_sorted(&hashed);
        Self {
            ef,
            universe_bits,
            mask,
            seed,
            num_keys: n,
            bits_per_key_target: bpk,
        }
    }

    /// Block-local cyclic locality-preserving hash:
    /// $h(x) = (\text{mix64}(\lfloor x / M \rfloor \oplus \text{seed}) + (x \bmod M)) \bmod M$.
    #[inline(always)]
    fn lph(x: u64, universe_bits: u32, mask: u64, seed: u64) -> u64 {
        let block = x >> universe_bits;
        let offset = x & mask;
        let shift = mix64(block ^ seed) & mask;
        shift.wrapping_add(offset) & mask
    }

    /// Check whether the cyclic interval `[ha, hb]` modulo `M` contains any stored hashed key.
    #[inline(always)]
    fn check_cyclic_interval(&self, ha: u64, hb: u64) -> bool {
        if ha <= hb {
            match self.ef.next_geq(ha) {
                Some((_, v)) => v <= hb,
                None => false,
            }
        } else {
            // Wraparound cyclic interval `[ha, M - 1] U [0, hb]`.
            let first = self.ef.get(0).unwrap();
            if first <= hb {
                return true;
            }
            let last = self.ef.get(self.ef.len() - 1).unwrap();
            last >= ha
        }
    }

    /// Point emptiness query (zero false negatives).
    #[inline]
    pub fn may_contain(&self, key: u64) -> bool {
        self.may_contain_range(key, key)
    }

    /// Inclusive range emptiness query `[lo, hi]` (zero false negatives).
    ///
    /// Returns `false` only when guaranteed that NO key $x \in [\text{lo}, \text{hi}]$ exists.
    #[inline]
    pub fn may_contain_range(&self, lo: u64, hi: u64) -> bool {
        if self.ef.is_empty() || lo > hi {
            return false;
        }
        let span = hi - lo; // inclusive length is `span + 1`
        if span >= self.mask {
            // Query spans at least the entire hash universe `M`.
            return true;
        }

        let block_lo = lo >> self.universe_bits;
        let block_hi = hi >> self.universe_bits;
        if block_lo == block_hi {
            let ha = Self::lph(lo, self.universe_bits, self.mask, self.seed);
            let hb = Self::lph(hi, self.universe_bits, self.mask, self.seed);
            self.check_cyclic_interval(ha, hb)
        } else {
            // Spans across at most one block boundary: `[lo, block_end]` and `[block_start, hi]`.
            let lo_end = (block_lo << self.universe_bits) | self.mask;
            let ha1 = Self::lph(lo, self.universe_bits, self.mask, self.seed);
            let hb1 = Self::lph(lo_end, self.universe_bits, self.mask, self.seed);
            if self.check_cyclic_interval(ha1, hb1) {
                return true;
            }
            let hi_start = block_hi << self.universe_bits;
            let ha2 = Self::lph(hi_start, self.universe_bits, self.mask, self.seed);
            let hb2 = Self::lph(hi, self.universe_bits, self.mask, self.seed);
            self.check_cyclic_interval(ha2, hb2)
        }
    }

    /// Convenience helper for `ListObjectsV2` / POSIX `readdir` prefix filtering when keys
    /// were inserted via [`bytes_prefix_to_u64`].
    #[inline]
    pub fn may_contain_prefix_bytes(&self, prefix: &[u8]) -> bool {
        let (lo, hi) = bytes_prefix_range_u64(prefix);
        self.may_contain_range(lo, hi)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.num_keys
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_keys == 0
    }

    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.ef.memory_bytes()
    }

    #[inline]
    pub fn bits_per_key(&self) -> f64 {
        if self.num_keys == 0 {
            0.0
        } else {
            (self.ef.memory_bytes() * 8) as f64 / (self.num_keys as f64)
        }
    }

    #[inline]
    pub fn target_bits_per_key(&self) -> u32 {
        self.bits_per_key_target
    }
}

// ============================================================================
// 2. MementoFilter (SIGMOD '25 — Dynamic Adversary-Proof Range Filter)
// ============================================================================

/// Compact inline-first sorted list of `u16` mementos (keepsakes) sharing a prefix fingerprint.
/// Avoids heap allocation completely for the overwhelmingly common case of 1–4 keys per bucket!
#[derive(Clone, Debug)]
enum MementoBucket {
    Inline { buf: [u16; 4], len: u8 },
    Heap(Vec<u16>),
}

impl MementoBucket {
    #[inline(always)]
    fn single(m: u16) -> Self {
        Self::Inline {
            buf: [m, 0, 0, 0],
            len: 1,
        }
    }

    #[inline(always)]
    fn as_slice(&self) -> &[u16] {
        match self {
            Self::Inline { buf, len } => &buf[..(*len as usize)],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn insert(&mut self, m: u16) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                let pos = buf[..n].partition_point(|&x| x < m);
                if n < 4 {
                    for i in (pos..n).rev() {
                        buf[i + 1] = buf[i];
                    }
                    buf[pos] = m;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(8);
                    v.extend_from_slice(&buf[..pos]);
                    v.push(m);
                    v.extend_from_slice(&buf[pos..4]);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => {
                let pos = v.partition_point(|&x| x < m);
                v.insert(pos, m);
            }
        }
    }

    /// Remove one occurrence of `m`. Returns `(removed, now_empty)`.
    #[inline]
    fn remove(&mut self, m: u16) -> (bool, bool) {
        match self {
            Self::Inline { buf, len } => {
                let n = *len as usize;
                let Ok(pos) = buf[..n].binary_search(&m) else {
                    return (false, n == 0);
                };
                for i in pos..n - 1 {
                    buf[i] = buf[i + 1];
                }
                *len -= 1;
                (true, *len == 0)
            }
            Self::Heap(v) => {
                let Ok(pos) = v.binary_search(&m) else {
                    return (false, v.is_empty());
                };
                v.remove(pos);
                (true, v.is_empty())
            }
        }
    }

    /// Check if any stored memento falls inside `[lo_m, hi_m]` (inclusive).
    #[inline(always)]
    fn contains_range(&self, lo_m: u16, hi_m: u16) -> bool {
        let s = self.as_slice();
        if s.len() <= 4 {
            for &x in s {
                if x >= lo_m && x <= hi_m {
                    return true;
                }
            }
            false
        } else {
            let pos = s.partition_point(|&x| x < lo_m);
            pos < s.len() && s[pos] <= hi_m
        }
    }
}

/// Dynamic adversary-proof range filter (**Memento Filter**, Eslami & Dayan, SIGMOD 2025).
///
/// Partitions each 64-bit key into a prefix `key >> memento_bits` (hashed to a compact
/// `fingerprint_bits` signature) and a sorted `memento_bits`-wide suffix (*memento*) stored
/// inside a dynamic zero-tombstone [`crate::f14::F14ValueMap`] bucket table.
///
/// # Where It Shines
/// - **Mutable MemTables, B-Trees & Dirty CoW Branch Overlays:** Supports dynamic
///   [`MementoFilter::insert`] and [`MementoFilter::remove`] without rebuilding the filter,
///   answering range emptiness queries `[lo, hi]` with **zero false negatives** and strong
///   adversarial/correlated query resistance in $O(1)$ for ranges $\le 2^{\text{memento\_bits}}$.
///
/// # Example
/// ```
/// use mouklib::range_filter::MementoFilter;
///
/// let mut mf = MementoFilter::new(1_000, 8, 12);
/// mf.insert(500);
/// assert!(mf.may_contain_range(450, 550));
/// assert!(!mf.may_contain_range(600, 700));
/// mf.remove(500);
/// assert!(!mf.may_contain_range(450, 550));
/// ```
#[derive(Clone, Debug)]
pub struct MementoFilter {
    /// Maps prefix fingerprint (`(mix64(prefix ^ seed)) & fp_mask`) -> sorted memento keepsakes.
    buckets: F14ValueMap<u64, MementoBucket>,
    memento_bits: u32,
    memento_mask: u64,
    fp_mask: u64,
    seed: u64,
    len: usize,
}

impl MementoFilter {
    /// Create a dynamic `MementoFilter` sized for `expected_keys`:
    /// - `memento_bits`: suffix width $r \in [1, 16]$ (queries of length $\le 2^r$ touch at most
    ///   2 prefix partitions in $O(1)$!).
    /// - `fingerprint_bits`: prefix fingerprint bits $f \in [8, 64]$ controlling false positive
    ///   rate across distinct prefixes ($\approx 2^{-f}$ per prefix collision).
    pub fn new(expected_keys: usize, memento_bits: u32, fingerprint_bits: u32) -> Self {
        Self::with_seed(
            expected_keys,
            memento_bits,
            fingerprint_bits,
            0xAEAE_070F_2025_516D,
        )
    }

    pub fn with_seed(
        expected_keys: usize,
        memento_bits: u32,
        fingerprint_bits: u32,
        seed: u64,
    ) -> Self {
        let mb = memento_bits.clamp(1, 16);
        let fb = fingerprint_bits.clamp(4, 64);
        let log_n = if expected_keys <= 1 {
            1
        } else {
            (usize::BITS - (expected_keys - 1).leading_zeros()).max(1)
        };
        // Like a Quotient Filter / RSQF (SIGMOD '25), prefix signatures combine `log_2(n)`
        // address bits + `fingerprint_bits` remainder bits so FPR scales as `2^-fingerprint_bits`
        // regardless of table size `n`!
        let total_fp_bits = (log_n + fb).min(64);
        let fp_mask = if total_fp_bits == 64 {
            u64::MAX
        } else {
            (1u64 << total_fp_bits) - 1
        };
        Self {
            buckets: F14ValueMap::with_capacity(expected_keys),
            memento_bits: mb,
            memento_mask: (1u64 << mb) - 1,
            fp_mask,
            seed,
            len: 0,
        }
    }

    #[inline(always)]
    fn prefix_fp(&self, prefix: u64) -> u64 {
        mix64(prefix ^ self.seed) & self.fp_mask
    }

    /// Dynamically insert `key` into the filter.
    #[inline]
    pub fn insert(&mut self, key: u64) {
        let prefix = key >> self.memento_bits;
        let memento = (key & self.memento_mask) as u16;
        let fp = self.prefix_fp(prefix);
        if let Some(bucket) = self.buckets.get_mut(&fp) {
            bucket.insert(memento);
        } else {
            self.buckets.insert(fp, MementoBucket::single(memento));
        }
        self.len += 1;
    }

    /// Dynamically remove one occurrence of `key` from the filter.
    ///
    /// Only call `remove(k)` for keys previously inserted (standard dynamic filter contract).
    #[inline]
    pub fn remove(&mut self, key: u64) -> bool {
        let prefix = key >> self.memento_bits;
        let memento = (key & self.memento_mask) as u16;
        let fp = self.prefix_fp(prefix);
        let (removed, empty) = match self.buckets.get_mut(&fp) {
            Some(bucket) => bucket.remove(memento),
            None => return false,
        };
        if empty {
            self.buckets.remove(&fp);
        }
        if removed {
            self.len -= 1;
        }
        removed
    }

    /// Point emptiness query (zero false negatives).
    #[inline]
    pub fn may_contain(&self, key: u64) -> bool {
        self.may_contain_range(key, key)
    }

    /// Dynamic inclusive range emptiness query `[lo, hi]` (zero false negatives).
    ///
    /// When `hi - lo < 2^memento_bits`, touches at most 2 prefix buckets ($O(1)$).
    /// For wider ranges spanning up to 64 prefix partitions, checks each touched partition;
    /// for gigantic ranges spanning `> 64` partitions, returns `true` conservatively in $O(1)$.
    #[inline]
    pub fn may_contain_range(&self, lo: u64, hi: u64) -> bool {
        if self.len == 0 || lo > hi {
            return false;
        }
        let p_lo = lo >> self.memento_bits;
        let p_hi = hi >> self.memento_bits;
        let m_lo = (lo & self.memento_mask) as u16;
        let m_hi = (hi & self.memento_mask) as u16;
        let m_max = self.memento_mask as u16;

        if p_lo == p_hi {
            let fp = self.prefix_fp(p_lo);
            return self
                .buckets
                .get(&fp)
                .is_some_and(|b| b.contains_range(m_lo, m_hi));
        }

        let spanned = p_hi - p_lo;
        if spanned > 64 {
            return true;
        }

        // First partial partition `[m_lo, m_max]`.
        let fp_lo = self.prefix_fp(p_lo);
        if self
            .buckets
            .get(&fp_lo)
            .is_some_and(|b| b.contains_range(m_lo, m_max))
        {
            return true;
        }
        // Any full intermediate partitions (non-empty bucket => hit).
        for p in (p_lo + 1)..p_hi {
            let fp = self.prefix_fp(p);
            if self.buckets.contains_key(&fp) {
                return true;
            }
        }
        // Last partial partition `[0, m_hi]`.
        let fp_hi = self.prefix_fp(p_hi);
        self.buckets
            .get(&fp_hi)
            .is_some_and(|b| b.contains_range(0, m_hi))
    }

    /// Convenience helper for `ListObjectsV2` / POSIX `readdir` prefix filtering when keys
    /// were inserted via [`bytes_prefix_to_u64`].
    #[inline]
    pub fn may_contain_prefix_bytes(&self, prefix: &[u8]) -> bool {
        let (lo, hi) = bytes_prefix_range_u64(prefix);
        self.may_contain_range(lo, hi)
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn num_buckets(&self) -> usize {
        self.buckets.len()
    }
}
