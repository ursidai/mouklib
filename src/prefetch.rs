//! Cross-platform hardware software prefetching and cache-line alignment primitives.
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
            core::arch::x86_64::_mm_prefetch(
                ptr.cast::<i8>(),
                core::arch::x86_64::_MM_HINT_T0,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}

/// Prefetch memory at `ptr` into L2/L3 cache (`PREFETCHT1`).
#[inline(always)]
pub fn prefetch_read_l2<T>(ptr: *const T) {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: Hardware hint only.
        unsafe {
            core::arch::x86_64::_mm_prefetch(
                ptr.cast::<i8>(),
                core::arch::x86_64::_MM_HINT_T1,
            );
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
            core::arch::x86_64::_mm_prefetch(
                ptr.cast::<i8>(),
                core::arch::x86_64::_MM_HINT_NTA,
            );
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ptr;
    }
}
