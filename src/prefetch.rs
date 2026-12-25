//! Cross-platform hardware software prefetching, cache-line alignment primitives, and
//! [`LeapPrefetcher`] (USENIX ATC 2020) Boyer-Moore majority-vote WAN/NVMe prefetching.
//!
//! Prefetch instructions are architectural hints and never fault even on invalid addresses,
//! though all call sites in `mouklib` only pass valid pointers within live allocations.

/// Hardware cache line size in bytes on modern x86_64 and Apple/Neoverse aarch64 CPUs.
pub const CACHE_LINE_SIZE: usize = 64;

/// Cache-line-aligned wrapper preventing false sharing and ensuring aligned SIMD loads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(64))]
pub struct CacheAligned<T>(pub T);

impl<T> CacheAligned<T> {
    #[inline(always)]
    pub const fn new(value: T) -> Self {
        Self(value)
    }
}

impl<T> core::ops::Deref for CacheAligned<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T> core::ops::DerefMut for CacheAligned<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

/// Prefetch memory at `ptr` into all cache levels (L1/L2/L3, temporal read — `PREFETCHT0`).
#[inline(always)]
pub fn prefetch_read_l1<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: `_mm_prefetch` is a pure hardware hint; it never dereferences memory
        // in the Rust abstract machine and cannot fault.
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T0);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Prefetch the cache lines `value` lies on into all cache levels: all of them, or the first 8 of
/// a larger value.
#[inline(always)]
pub fn prefetch_value<T: ?Sized>(value: &T) {
    let start = core::ptr::from_ref(value).cast::<u8>();
    // A value need not start at the start of a line, and then ends on one line more.
    let within = start.addr() % CACHE_LINE_SIZE;
    let lines = (within + size_of_val(value)).div_ceil(CACHE_LINE_SIZE);
    for line in 0..lines.min(8) {
        prefetch_read_l1(start.wrapping_add(line * CACHE_LINE_SIZE));
    }
}

/// Prefetch memory at `ptr` into L2/L3 cache (`PREFETCHT1`).
#[inline(always)]
pub fn prefetch_read_l2<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Hardware hint only.
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_T1);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Prefetch memory at `ptr` non-temporally (`PREFETCHNTA`), avoiding L1/L2 pollution
/// during one-shot streaming probes over massive tables.
#[inline(always)]
pub fn prefetch_read_nta<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Hardware hint only.
        unsafe {
            core::arch::x86_64::_mm_prefetch(ptr.cast::<i8>(), core::arch::x86_64::_MM_HINT_NTA);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

// ============================================================================
// LeapPrefetcher (Maruf & Chowdhury, USENIX ATC 2020 — Boyer-Moore Trend Prefetcher)
// ============================================================================

const LEAP_HISTORY_CAP: usize = 32;

/// $O(1)$-space Boyer-Moore majority-vote remote/WAN/NVMe prefetcher (**Leap**,
/// Maruf & Chowdhury, USENIX ATC 2020).
///
/// # Algorithm
/// Traditional sequential read-ahead breaks immediately under multi-threaded interleaved
/// accesses or strided scans. **Leap** maintains a fixed 32-entry ring buffer of recent
/// page/extent access deltas (`offset_t - offset_{t-1}`) and runs an expanding-window
/// **Boyer-Moore majority vote** (`w = 4, 8, 16, 32`) in $O(1)$ space to detect the
/// dominant stride $\Delta \ne 0$ even through multi-threaded noise.
///
/// An adaptive window controller (`c_prefetch`) doubles prefetch depth up to `max_window`
/// on prefetch hits, halves on trend shifts, and drops to `0` on pure random I/O to avoid
/// wasting WAN/NVMe bandwidth.
///
/// # Where It Shines
/// - **WAN / Disaggregated Storage & NVMe Extent Prefetching:** Predicts sequential,
///   reverse-sequential, and strided extent reads across interleaved multi-threaded streams
///   in nanoseconds with zero heap allocations.
///
/// # Example
/// ```
/// use mouklib::prefetch::LeapPrefetcher;
///
/// let mut leap = LeapPrefetcher::new(8);
/// let mut plan = [0i64; 8];
/// // Strided access pattern (+4 blocks):
/// for step in 0..10i64 {
///     let _ = leap.on_access(step * 4, &mut plan);
/// }
/// let n = leap.on_access(40, &mut plan);
/// assert!(n >= 2);
/// assert_eq!(plan[0], 44);
/// assert_eq!(plan[1], 48);
/// ```
#[derive(Clone, Debug)]
pub struct LeapPrefetcher {
    deltas: [i64; LEAP_HISTORY_CAP],
    head: usize,
    count: usize,
    last_offset: Option<i64>,
    last_stride: i64,
    last_predicted_start: i64,
    last_predicted_stride: i64,
    last_predicted_len: usize,
    c_prefetch: usize,
    max_window: usize,
}

impl LeapPrefetcher {
    /// Create a `LeapPrefetcher` capped at `max_window` ahead-of-time blocks (clamped `1..=64`).
    #[inline]
    pub const fn new(max_window: usize) -> Self {
        let mw = if max_window == 0 {
            1
        } else if max_window > 64 {
            64
        } else {
            max_window
        };
        Self {
            deltas: [0; LEAP_HISTORY_CAP],
            head: 0,
            count: 0,
            last_offset: None,
            last_stride: 0,
            last_predicted_start: 0,
            last_predicted_stride: 0,
            last_predicted_len: 0,
            c_prefetch: 1,
            max_window: mw,
        }
    }

    /// Reset all access history and adaptive window state.
    #[inline]
    pub fn reset(&mut self) {
        self.head = 0;
        self.count = 0;
        self.last_offset = None;
        self.last_stride = 0;
        self.last_predicted_len = 0;
        self.c_prefetch = 1;
    }

    /// Current adaptive prefetch window size (`0..=max_window`).
    #[inline]
    pub const fn current_window(&self) -> usize {
        self.c_prefetch
    }

    /// Most recently detected dominant stride (`0` if random / no majority trend).
    #[inline]
    pub const fn current_stride(&self) -> i64 {
        self.last_stride
    }

    #[inline]
    fn was_predicted(&self, offset: i64) -> bool {
        if self.last_predicted_len == 0 || self.last_predicted_stride == 0 {
            return false;
        }
        let diff = offset.wrapping_sub(self.last_predicted_start);
        if self.last_predicted_stride > 0 {
            if diff < 0 || diff % self.last_predicted_stride != 0 {
                return false;
            }
            ((diff / self.last_predicted_stride) as usize) < self.last_predicted_len
        } else {
            let s = -self.last_predicted_stride;
            let neg = -diff;
            if neg < 0 || neg % s != 0 {
                return false;
            }
            ((neg / s) as usize) < self.last_predicted_len
        }
    }

    /// Run Leap's expanding-window Boyer-Moore majority vote (`w = 4, 8, 16, 32`) to find a
    /// strict majority non-zero stride `> w / 2` in $O(1)$ space.
    fn find_trend(&self) -> Option<i64> {
        if self.count < 2 {
            return None;
        }
        for &w in &[4usize, 8, 16, LEAP_HISTORY_CAP] {
            let n = w.min(self.count);
            if n < 2 {
                continue;
            }
            let mut candidate = 0i64;
            let mut votes = 0usize;
            for k in 0..n {
                let idx = (self.head + LEAP_HISTORY_CAP - 1 - k) & (LEAP_HISTORY_CAP - 1);
                let d = self.deltas[idx];
                if votes == 0 {
                    candidate = d;
                    votes = 1;
                } else if d == candidate {
                    votes += 1;
                } else {
                    votes -= 1;
                }
            }
            if candidate == 0 {
                continue;
            }
            let mut freq = 0usize;
            for k in 0..n {
                let idx = (self.head + LEAP_HISTORY_CAP - 1 - k) & (LEAP_HISTORY_CAP - 1);
                if self.deltas[idx] == candidate {
                    freq += 1;
                }
            }
            if freq * 2 > n {
                return Some(candidate);
            }
            if n == self.count {
                break;
            }
        }
        None
    }

    /// Record an access to page/extent `offset` and write up to `out.len()` predicted future
    /// offsets to prefetch into `out`, returning the number of predictions written.
    #[inline]
    pub fn on_access(&mut self, offset: i64, out: &mut [i64]) -> usize {
        let hit = self.was_predicted(offset);

        if let Some(prev) = self.last_offset {
            let delta = offset.wrapping_sub(prev);
            self.deltas[self.head] = delta;
            self.head = (self.head + 1) & (LEAP_HISTORY_CAP - 1);
            if self.count < LEAP_HISTORY_CAP {
                self.count += 1;
            }
        }
        self.last_offset = Some(offset);

        let trend = self.find_trend();
        let Some(stride) = trend else {
            self.last_stride = 0;
            self.c_prefetch = 0;
            self.last_predicted_len = 0;
            return 0;
        };

        if hit && stride == self.last_stride {
            self.c_prefetch = (self.c_prefetch.max(1) * 2).min(self.max_window);
        } else if !hit && self.last_predicted_len > 0 {
            // Back off exponentially on prediction misses (ATC '20 Algorithm 2) so a regime
            // shift to random access stops wasting WAN/NVMe bandwidth within 3-4 misses.
            self.c_prefetch /= 2;
        } else if stride == self.last_stride {
            self.c_prefetch = self.c_prefetch.max(1).min(self.max_window);
        } else {
            self.c_prefetch = (self.c_prefetch / 2).max(1).min(self.max_window);
        }
        self.last_stride = stride;

        let emit = self.c_prefetch.min(out.len());
        let mut next = offset.wrapping_add(stride);
        self.last_predicted_start = next;
        self.last_predicted_stride = stride;
        self.last_predicted_len = emit;

        for slot in out.iter_mut().take(emit) {
            *slot = next;
            next = next.wrapping_add(stride);
        }
        emit
    }
}
