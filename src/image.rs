//! Zero-copy, memory-mappable **images** of static structures ([`Image`], [`ImageError`],
//! [`write_atomic`]).
//!
//! [`EliasFano`](crate::elias_fano::EliasFano), [`STreeU32`](crate::stree::STreeU32),
//! [`STreeU64`](crate::stree::STreeU64) and [`StrataBitmap`](crate::strata::StrataBitmap) can
//! be written as a position-independent image and opened again **in place**: opening reads one
//! 64-byte header, allocates nothing proportional to the data, and queries fault in only the
//! pages they touch. The opened value is the *same type* as the heap-built one and runs the same
//! query kernels.
//!
//! # Trust Model
//! - **Opening is $O(1)$.** The header is checksummed and every section size is re-derived from it
//!   and checked against the image, so truncated, foreign, or mislabelled files are rejected.
//! - **Payload corruption is memory-safe.** Offsets read from the payload are bounds-checked
//!   where they are used: a damaged payload can produce wrong answers or a panic, never an
//!   out-of-bounds access. Call `verify_image()` on the opened structure to check the whole
//!   payload checksum when you want certainty (this reads every page).
//! - **The checksum detects accidents, not attackers.** It is a fast 64-bit hash, not a MAC.
//!
//! # Where It Shines
//! - **Daemons over large static indexes:** cold start is independent of index size, resident
//!   memory follows the working set, the page cache is shared between processes, and clean pages
//!   can be dropped by the kernel under pressure.
//! - **Many structures in one file:** images are self-delimiting and 64-byte aligned, so
//!   concatenate thousands of posting lists and open each with [`Image::slice`].
//!
//! # Example
//! ```
//! use mouklib::{elias_fano::EliasFano, image::{Image, write_atomic}, stree::STreeU32};
//!
//! let path = std::env::temp_dir().join(format!("mouklib-doc-{}.img", std::process::id()));
//! let (ef, tree) = (EliasFano::from_sorted(&[5, 10, 42]), STreeU32::from_sorted(&[1, 7, 9]));
//! let mut split = 0;
//! write_atomic(&path, |w| {
//!     split = ef.write_image(w)?;
//!     tree.write_image(w).map(drop)
//! })?;
//!
//! // SAFETY: nothing truncates or rewrites the file in place (`write_atomic` replaces it).
//! let image = unsafe { Image::map(&path)? };
//! let ef2 = EliasFano::from_image(&image)?;
//! let tree2 = STreeU32::from_image(&image.slice(split as usize..).unwrap())?;
//! assert_eq!(ef2.next_geq(11), Some((2, 42)));
//! assert_eq!(tree2.lower_bound(8), 2);
//! # std::fs::remove_file(&path)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::any::Any;
use core::fmt;
use core::mem::{align_of, size_of};
use core::ops::{Bound, Deref, RangeBounds};
use core::ptr::NonNull;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::hash::hash_bytes_seeded;

/// Alignment of every image and of every section inside it.
pub const IMAGE_ALIGN: usize = 64;

const MAGIC: u32 = u32::from_le_bytes(*b"MKIM");
const VERSION: u16 = 1;
pub(crate) const HEADER_WORDS: usize = 8;
const HEADER_SEED: u64 = 0x6D6F_756B_6C69_6221;

/// Which structure an image holds (stored in the header, checked on open).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub(crate) enum ImageKind {
    EliasFano = 1,
    STreeU32 = 2,
    STreeU64 = 3,
    Strata = 4,
}

/// Why an image could not be opened or did not verify.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ImageError {
    /// Shorter than its header says, or too short to hold a header.
    Truncated,
    /// Not aligned to [`IMAGE_ALIGN`] bytes.
    Misaligned,
    /// Not a `mouklib` image, or its header is damaged.
    BadHeader,
    /// A `mouklib` image of a different structure.
    WrongKind,
    /// Written by an incompatible format version.
    UnsupportedVersion,
    /// The payload does not match its checksum.
    ChecksumMismatch,
    /// Images are little-endian and are not readable on this big-endian target.
    UnsupportedTarget,
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Truncated => "image is truncated",
            Self::Misaligned => "image is not 64-byte aligned",
            Self::BadHeader => "not a mouklib image, or its header is damaged",
            Self::WrongKind => "image holds a different structure",
            Self::UnsupportedVersion => "image uses an unsupported format version",
            Self::ChecksumMismatch => "image payload does not match its checksum",
            Self::UnsupportedTarget => "images are little-endian only",
        })
    }
}

impl std::error::Error for ImageError {}

impl From<ImageError> for io::Error {
    fn from(e: ImageError) -> Self {
        io::Error::new(io::ErrorKind::InvalidData, e)
    }
}

// ============================================================================
// SharedSlice: one read-only slice type for heap-built and mapped sections
// ============================================================================

/// Types for which every bit pattern is a valid value and which have no padding.
///
/// # Safety
/// Implementors must be inhabited by every bit pattern, padding-free, and `Send + Sync`.
pub(crate) unsafe trait Pod: Copy + Send + Sync + 'static {}
// SAFETY: plain integers.
unsafe impl Pod for u8 {}
// SAFETY: plain integers.
unsafe impl Pod for u64 {}

/// Immutable slice that is either an owned heap allocation or a window into an [`Image`].
/// Derefs with the cost of a `Box<[T]>`; cloning shares the backing storage.
pub(crate) struct SharedSlice<T: Pod> {
    ptr: NonNull<T>,
    len: usize,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: the data is immutable for the life of `owner`, and `T: Send + Sync`.
unsafe impl<T: Pod> Send for SharedSlice<T> {}
// SAFETY: as above.
unsafe impl<T: Pod> Sync for SharedSlice<T> {}

impl<T: Pod> SharedSlice<T> {
    pub(crate) const fn empty() -> Self {
        Self { ptr: NonNull::dangling(), len: 0, owner: None }
    }
}

impl<T: Pod> From<Vec<T>> for SharedSlice<T> {
    fn from(v: Vec<T>) -> Self {
        if v.is_empty() {
            return Self::empty();
        }
        let owner: Arc<Vec<T>> = Arc::new(v);
        // The vector's buffer never moves or mutates while `owner` is alive.
        Self { ptr: NonNull::from(owner.as_slice()).cast(), len: owner.len(), owner: Some(owner) }
    }
}

impl<T: Pod> Clone for SharedSlice<T> {
    fn clone(&self) -> Self {
        Self { ptr: self.ptr, len: self.len, owner: self.owner.clone() }
    }
}

impl<T: Pod> Deref for SharedSlice<T> {
    type Target = [T];
    #[inline(always)]
    fn deref(&self) -> &[T] {
        // SAFETY: `ptr` addresses `len` initialized, immutable `T`s kept alive by `owner`
        // (or is dangling with `len == 0`).
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: Pod> fmt::Debug for SharedSlice<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{} x {}B]", self.len, size_of::<T>())
    }
}

/// View a `Pod` slice as bytes.
#[inline]
pub(crate) fn bytes_of<T: Pod>(s: &[T]) -> &[u8] {
    // SAFETY: `Pod` types are padding-free, so every byte is initialized.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), core::mem::size_of_val(s)) }
}

// ============================================================================
// Image
// ============================================================================

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; IMAGE_ALIGN]);
// SAFETY: byte array; size equals alignment, so there is no padding.
unsafe impl Pod for Line {}

/// Read-only, 64-byte-aligned bytes, memory-mapped from a file or held on the heap.
///
/// Cloning and [slicing](Image::slice) share the backing storage, and structures opened from an
/// image keep it alive, so there are no lifetimes to manage.
#[derive(Clone, Debug)]
pub struct Image {
    data: SharedSlice<u8>,
    mapped: bool,
}

/// Access-pattern hint for [`Image::advise`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Advice {
    /// Point queries: disable read-ahead, so each fault brings in only the page it needs.
    /// This is what keeps resident memory proportional to the working set.
    Random,
    /// A front-to-back scan is coming: read ahead aggressively.
    Sequential,
    /// Start loading the whole image in the background.
    WillNeed,
}

impl Image {
    /// Memory-map the file at `path` read-only.
    ///
    /// On targets without a built-in mapping (non-Unix, or 32-bit) this reads the file onto the
    /// heap instead, which [`Image::is_mapped`] reports.
    ///
    /// # Safety
    /// The file must not be modified in place or truncated while the image, or anything opened
    /// from it, is alive: either is undefined behaviour, and touching a truncated page raises
    /// `SIGBUS`. *Replacing* the file by rename, as [`write_atomic`] does, is always safe.
    pub unsafe fn map(path: impl AsRef<Path>) -> io::Result<Self> {
        #[cfg(all(unix, target_pointer_width = "64"))]
        {
            let map = sys::Mmap::open(path.as_ref())?;
            let (ptr, len) = (map.ptr, map.len);
            let owner = (len != 0).then(|| Arc::new(map) as Arc<dyn Any + Send + Sync>);
            Ok(Self { data: SharedSlice { ptr, len, owner }, mapped: true })
        }
        #[cfg(not(all(unix, target_pointer_width = "64")))]
        Self::read(path)
    }

    /// Read the file at `path` into aligned heap memory. Safe, but costs $O(\text{size})$.
    pub fn read(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = File::open(path)?;
        let len = usize::try_from(file.metadata()?.len())
            .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
        let mut lines = vec![Line([0; IMAGE_ALIGN]); len.div_ceil(IMAGE_ALIGN)];
        // SAFETY: `lines` owns at least `len` initialized bytes.
        let buf = unsafe { core::slice::from_raw_parts_mut(lines.as_mut_ptr().cast::<u8>(), len) };
        file.read_exact(buf)?;
        Ok(Self::from_lines(lines, len))
    }

    /// Copy `bytes` into aligned heap memory.
    pub fn copy_from(bytes: &[u8]) -> Self {
        let mut lines = vec![Line([0; IMAGE_ALIGN]); bytes.len().div_ceil(IMAGE_ALIGN)];
        for (line, chunk) in lines.iter_mut().zip(bytes.chunks(IMAGE_ALIGN)) {
            line.0[..chunk.len()].copy_from_slice(chunk);
        }
        Self::from_lines(lines, bytes.len())
    }

    fn from_lines(lines: Vec<Line>, len: usize) -> Self {
        let s = SharedSlice::from(lines);
        Self { data: SharedSlice { ptr: s.ptr.cast(), len, owner: s.owner.clone() }, mapped: false }
    }

    /// The bytes of this image.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// `true` if the bytes come from a file mapping and not from the heap.
    pub fn is_mapped(&self) -> bool {
        self.mapped
    }

    /// Sub-range of this image sharing the same storage, or `None` if out of bounds.
    /// Structures can only be opened at offsets that are multiples of [`IMAGE_ALIGN`].
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Option<Self> {
        let start = match range.start_bound() {
            Bound::Included(&s) => s,
            Bound::Excluded(&s) => s.checked_add(1)?,
            Bound::Unbounded => 0,
        };
        let end = match range.end_bound() {
            Bound::Included(&e) => e.checked_add(1)?,
            Bound::Excluded(&e) => e,
            Bound::Unbounded => self.data.len,
        };
        let data = self.section::<u8>(start, end.checked_sub(start)?)?;
        Some(Self { data, mapped: self.mapped })
    }

    /// Tell the kernel how this image will be accessed. A no-op for heap images.
    pub fn advise(&self, advice: Advice) -> io::Result<()> {
        #[cfg(all(unix, target_pointer_width = "64"))]
        if self.mapped && self.data.len != 0 {
            return sys::advise(self.data.ptr.as_ptr(), self.data.len, advice);
        }
        let _ = advice;
        Ok(())
    }

    /// `count` values of `T` at byte offset `offset`, or `None` if out of bounds or misaligned.
    pub(crate) fn section<T: Pod>(&self, offset: usize, count: usize) -> Option<SharedSlice<T>> {
        let end = count.checked_mul(size_of::<T>())?.checked_add(offset)?;
        if end > self.data.len {
            return None;
        }
        // SAFETY: `offset <= len`, so the pointer stays within (or one past) the allocation.
        let ptr = unsafe { self.data.ptr.add(offset) }.cast::<T>();
        if !ptr.as_ptr().addr().is_multiple_of(align_of::<T>()) {
            return None;
        }
        Some(SharedSlice { ptr, len: count, owner: self.data.owner.clone() })
    }

    /// Check the header and return `(geometry, total image length)`.
    pub(crate) fn open_header(&self, kind: ImageKind) -> Result<([u64; 4], usize), ImageError> {
        if cfg!(target_endian = "big") {
            return Err(ImageError::UnsupportedTarget);
        }
        if !self.data.ptr.as_ptr().addr().is_multiple_of(IMAGE_ALIGN) {
            return Err(ImageError::Misaligned);
        }
        let h = self.section::<u64>(0, HEADER_WORDS).ok_or(ImageError::Truncated)?;
        if h[0] as u32 != MAGIC || h[7] != header_checksum(&h[..7]) {
            return Err(ImageError::BadHeader);
        }
        if (h[0] >> 32) as u16 != VERSION {
            return Err(ImageError::UnsupportedVersion);
        }
        if (h[0] >> 48) as u16 != kind as u16 {
            return Err(ImageError::WrongKind);
        }
        let total = usize::try_from(h[1]).map_err(|_| ImageError::Truncated)?;
        if total > self.data.len {
            return Err(ImageError::Truncated);
        }
        Ok(([h[3], h[4], h[5], h[6]], total))
    }
}

/// Sections of an image laid out back to back, each starting on a 64-byte boundary.
pub(crate) struct Sections<'a> {
    image: &'a Image,
    offset: usize,
    end: usize,
}

impl<'a> Sections<'a> {
    pub(crate) fn new(image: &'a Image, total: usize) -> Self {
        Self { image, offset: HEADER_WORDS * 8, end: total }
    }

    pub(crate) fn next<T: Pod>(&mut self, count: usize) -> Result<SharedSlice<T>, ImageError> {
        let s = self.image.section::<T>(self.offset, count).ok_or(ImageError::Truncated)?;
        self.offset = (self.offset + count * size_of::<T>()).next_multiple_of(IMAGE_ALIGN);
        if self.offset > self.end { Err(ImageError::Truncated) } else { Ok(s) }
    }

    /// Every byte must be accounted for.
    pub(crate) fn finish(self) -> Result<(), ImageError> {
        if self.offset == self.end { Ok(()) } else { Err(ImageError::BadHeader) }
    }
}

fn header_checksum(words: &[u64]) -> u64 {
    hash_bytes_seeded(bytes_of(words), HEADER_SEED)
}

fn payload_checksum(sections: &[&[u8]]) -> u64 {
    // Chained by section: the seed carries everything before it.
    sections.iter().fold(HEADER_SEED, |seed, s| hash_bytes_seeded(s, seed))
}

pub(crate) fn header(kind: ImageKind, geometry: [u64; 4], sections: &[&[u8]]) -> [u64; 8] {
    let total = image_len(sections);
    let mut h = [0u64; HEADER_WORDS];
    h[0] = MAGIC as u64 | (VERSION as u64) << 32 | (kind as u64) << 48;
    h[1] = total as u64;
    h[2] = payload_checksum(sections);
    h[3..7].copy_from_slice(&geometry);
    h[7] = header_checksum(&h[..7]);
    h
}

pub(crate) fn image_len(sections: &[&[u8]]) -> usize {
    HEADER_WORDS * 8 + sections.iter().map(|s| s.len().next_multiple_of(IMAGE_ALIGN)).sum::<usize>()
}

/// Write header and sections, zero-padding each section to [`IMAGE_ALIGN`]. Returns the length.
pub(crate) fn write_image(
    w: &mut dyn Write,
    kind: ImageKind,
    geometry: [u64; 4],
    sections: &[&[u8]],
) -> io::Result<u64> {
    if cfg!(target_endian = "big") {
        return Err(ImageError::UnsupportedTarget.into());
    }
    w.write_all(bytes_of(&header(kind, geometry, sections)))?;
    for s in sections {
        w.write_all(s)?;
        w.write_all(&[0u8; IMAGE_ALIGN][..s.len().next_multiple_of(IMAGE_ALIGN) - s.len()])?;
    }
    Ok(image_len(sections) as u64)
}

/// Compare the payload with the checksum the structure was opened with.
pub(crate) fn verify(expected: Option<u64>, sections: &[&[u8]]) -> Result<(), ImageError> {
    match expected {
        Some(sum) if sum != payload_checksum(sections) => Err(ImageError::ChecksumMismatch),
        _ => Ok(()),
    }
}

/// Payload checksum recorded in a header that [`Image::open_header`] already accepted.
pub(crate) fn recorded_checksum(image: &Image) -> Option<u64> {
    image.section::<u64>(0, HEADER_WORDS).map(|h| h[2])
}

/// Create or replace the file at `path` atomically and durably.
///
/// `write` fills a temporary file in the same directory, which is synced and then renamed over
/// `path`. Readers see the old file or the new one, never a mixture, and existing mappings of
/// the old file stay valid. If `write` fails, `path` is untouched.
pub fn write_atomic<R>(
    path: impl AsRef<Path>,
    write: impl FnOnce(&mut dyn Write) -> io::Result<R>,
) -> io::Result<R> {
    let path = path.as_ref();
    let (tmp, file) = create_temp(path)?;
    let run = || {
        let mut w = io::BufWriter::with_capacity(1 << 18, file);
        let r = write(&mut w)?;
        let file = w.into_inner().map_err(|e| e.into_error())?;
        file.sync_all()?;
        drop(file);
        std::fs::rename(&tmp, path)?;
        sync_parent(path)?;
        Ok(r)
    };
    let res = run();
    if res.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    res
}

/// Exclusively create a uniquely named sibling of `path`.
pub(crate) fn create_temp(path: &Path) -> io::Result<(std::path::PathBuf, File)> {
    use core::sync::atomic::{AtomicU64, Ordering};
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let name = path.file_name().ok_or(io::ErrorKind::InvalidInput)?;
    loop {
        let mut n = std::ffi::OsString::from(".");
        n.push(name);
        n.push(format!(".{}.{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
        let tmp = path.with_file_name(n);
        match File::options().read(true).write(true).create_new(true).open(&tmp) {
            Ok(f) => return Ok((tmp, f)),
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e),
        }
    }
}

/// Make a rename in `path`'s directory durable.
pub(crate) fn sync_parent(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        File::open(dir)?.sync_all()?;
    }
    let _ = path;
    Ok(())
}

// ============================================================================
// mmap(2) without a dependency
// ============================================================================

#[cfg(all(unix, target_pointer_width = "64"))]
mod sys {
    use super::{Advice, File, NonNull, Path, io};
    use core::ffi::{c_int, c_void};
    use std::os::fd::AsRawFd;

    // `std` already links the platform C library. These constants, and a 64-bit `off_t`, are
    // shared by every 64-bit Unix that Rust supports.
    const PROT_READ: c_int = 1;
    const MAP_PRIVATE: c_int = 2;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn madvise(addr: *mut c_void, len: usize, advice: c_int) -> c_int;
        fn getpagesize() -> c_int;
    }

    pub(super) struct Mmap {
        pub(super) ptr: NonNull<u8>,
        pub(super) len: usize,
    }

    // SAFETY: a private read-only mapping has no thread affinity.
    unsafe impl Send for Mmap {}
    // SAFETY: as above; the mapping is never written through.
    unsafe impl Sync for Mmap {}

    impl Mmap {
        pub(super) fn open(path: &Path) -> io::Result<Self> {
            let file = File::open(path)?;
            let len = usize::try_from(file.metadata()?.len())
                .map_err(|_| io::Error::from(io::ErrorKind::OutOfMemory))?;
            if len == 0 {
                return Ok(Self { ptr: NonNull::<super::Line>::dangling().cast(), len });
            }
            // SAFETY: asks for a fresh mapping of a descriptor we own; the kernel validates it.
            let p = unsafe {
                mmap(core::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0)
            };
            if p.addr() == usize::MAX {
                return Err(io::Error::last_os_error());
            }
            let ptr = NonNull::new(p.cast()).ok_or_else(io::Error::last_os_error)?;
            Ok(Self { ptr, len })
        }
    }

    impl Drop for Mmap {
        fn drop(&mut self) {
            if self.len != 0 {
                // SAFETY: unmaps exactly the region `open` mapped, once.
                unsafe { munmap(self.ptr.as_ptr().cast(), self.len) };
            }
        }
    }

    pub(super) fn advise(ptr: *const u8, len: usize, advice: Advice) -> io::Result<()> {
        // `madvise` wants a page-aligned start; rounding down stays inside the mapping because
        // mappings begin on a page boundary.
        // SAFETY: no preconditions.
        let page = unsafe { getpagesize() } as usize;
        let slack = ptr.addr() & (page - 1);
        let code = match advice {
            Advice::Random => 1,
            Advice::Sequential => 2,
            Advice::WillNeed => 3,
        };
        // SAFETY: the range lies within a live mapping and these hints never discard data.
        let rc = unsafe { madvise(ptr.wrapping_sub(slack).cast_mut().cast(), len + slack, code) };
        if rc == 0 { Ok(()) } else { Err(io::Error::last_os_error()) }
    }
}
