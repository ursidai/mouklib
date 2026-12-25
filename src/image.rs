//! Memory-mappable **images** of static structures, for `mouklib`'s types and your own
//! ([`Mappable`], [`Image`], [`Bundle`]).
//!
//! A [`Mappable`] structure can be written to a file and opened again **in place**: opening reads
//! a 64-byte header, allocates nothing proportional to the data, and queries fault in only the
//! pages they touch. The opened value is the *same type* as the heap-built one and runs the same
//! query kernels, because its arrays are [`SharedSlice`]s, which own a `Vec` or borrow a mapping.
//!
//! | Structure | Use |
//! |---|---|
//! | [`InvertedIndex`](crate::search::InvertedIndex) | exact term intersections and prefix unions with lazy access to posting lists |
//! | [`LoudsDictionary`](crate::dictionary::LoudsDictionary) | compressed byte strings with exact lookup and sorted prefix ranges |
//! | [`WaveletMatrixU32`](crate::wavelet::WaveletMatrixU32), [`TimeSeriesU32`](crate::wavelet::TimeSeriesU32) | exact counts and order statistics in row or time ranges |
//! | [`HybridBitVec`](crate::hybrid::HybridBitVec) | compressed masks with zero and one rank and select |
//! | [`EliasFano`](crate::elias_fano::EliasFano), [`StrataBitmap`](crate::strata::StrataBitmap) | compressed sorted lists and sets |
//! | [`STreeU32`](crate::stree::STreeU32), [`STreeU64`](crate::stree::STreeU64), [`PgmIndex`](crate::pgm::PgmIndex) | search in sorted keys |
//! | [`FrozenMapU64`](crate::frozen::FrozenMapU64), [`FrozenSetU64`](crate::frozen::FrozenSetU64), [`MphfU64`](crate::frozen::MphfU64) | exact point lookups and minimal perfect hashing |
//! | [`BinaryFuse8`](crate::filter::BinaryFuse8), [`BinaryFuse16`](crate::filter::BinaryFuse16), [`GrafiteFilter`](crate::range_filter::GrafiteFilter) | point and range filters |
//! | [`CsrGraph`](crate::graph::CsrGraph), [`AliasTable`](crate::alias_table::AliasTable) | graphs, weighted sampling |
//! | [`SharedSlice<T>`] | plain arrays, such as the keys a `PgmIndex` searches |
//! | [`Bundle`] | any number of the above in one file, found by key |
//!
//! # Trust Model
//! - **Opening is $O(1)$.** The header is checksummed and every section size is re-derived from it
//!   and checked against the image, so truncated, foreign, or mislabelled files are rejected.
//! - **Payload corruption is memory-safe.** Offsets read from the payload are bounds-checked
//!   where they are used: a damaged payload can produce wrong answers or a panic, never an
//!   out-of-bounds access. Call [`Image::verify`] to check the whole payload when you want
//!   certainty (this reads every page).
//! - **The checksum detects accidents, not attackers.** It is a fast 64-bit hash, not a MAC.
//!
//! # Example: an index over sorted keys in one file
//! ```
//! use mouklib::filter::BinaryFuse8;
//! use mouklib::image::{Bundle, BundleWriter, Image, Mappable, SharedSlice, write_atomic};
//! use mouklib::pgm::PgmIndex;
//!
//! let path = std::env::temp_dir().join(format!("mouklib-doc-{}.img", std::process::id()));
//! let keys: SharedSlice<u64> = (0..10_000u64).map(|i| i * 17).collect::<Vec<_>>().into();
//! write_atomic(&path, |w| {
//!     let mut bundle = BundleWriter::new(w);
//!     bundle.add("keys", &keys)?;
//!     bundle.add("pgm", &PgmIndex::build(&keys, 16))?;
//!     bundle.add("filter", &BinaryFuse8::from_keys(&keys))?;
//!     bundle.finish()
//! })?;
//!
//! // SAFETY: nothing truncates or rewrites the file in place (`write_atomic` replaces it).
//! let bundle = Bundle::open(&unsafe { Image::map(&path)? })?;
//! let keys: SharedSlice<u64> = bundle.get("keys")?.unwrap();
//! let pgm: PgmIndex = bundle.get("pgm")?.unwrap();
//! let filter: BinaryFuse8 = bundle.get("filter")?.unwrap();
//! assert!(filter.contains(&1700u64));
//! assert_eq!(pgm.lower_bound(&keys, 1700), 100);
//! # std::fs::remove_file(&path)?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Example: mapping your own structure
//! Name the small values and the arrays in the same order in both functions. Structures nest.
//! ```
//! use mouklib::elias_fano::EliasFano;
//! use mouklib::image::{Image, ImageError, Load, Mappable, SharedSlice, Store};
//!
//! /// Strings back to back, and where each ends.
//! struct Strings {
//!     ends: EliasFano,
//!     bytes: SharedSlice<u8>,
//! }
//!
//! impl Mappable for Strings {
//!     const KIND: [u8; 4] = *b"strs";
//!
//!     fn store<'a>(&'a self, out: &mut Store<'a>) {
//!         out.word(self.bytes.len() as u64);
//!         out.slice(&self.bytes);
//!         out.nested(&self.ends);
//!     }
//!
//!     fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
//!         let len = from.size()?;
//!         Ok(Self { bytes: from.slice(len)?, ends: from.nested()? })
//!     }
//! }
//!
//! let s = Strings { ends: EliasFano::from_sorted(&[3, 8]), bytes: b"cathorse".to_vec().into() };
//! let mut file = Vec::new();
//! s.write_image(&mut file)?;
//! let image = Image::copy_from(&file); // or `Image::map`
//! let s = Strings::from_image(&image)?;
//! let (start, end) = (s.ends.get(0).unwrap() as usize, s.ends.get(1).unwrap() as usize);
//! assert_eq!(&s.bytes[start..end], b"horse");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use core::any::Any;
use core::fmt;
use core::mem::{align_of, size_of, size_of_val};
use core::ops::{Bound, Deref, RangeBounds};
use core::ptr::NonNull;
use std::borrow::Cow;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::Arc;

use crate::hash::{hash_bytes_seeded, mum};

mod bundle;

pub use bundle::{Bundle, BundleWriter};

/// Alignment of every image and of every section inside it.
pub const IMAGE_ALIGN: usize = 64;

const MAGIC: u16 = u16::from_le_bytes(*b"MK");
const VERSION: u16 = 1;
const HEADER_WORDS: usize = 8;
const HEADER_BYTES: usize = HEADER_WORDS * 8;
/// Words of the header that belong to the structure.
const GEOMETRY_WORDS: usize = 4;
const HEADER_SEED: u64 = 0x6D6F_756B_6C69_6221;
const _: () = assert!(HEADER_BYTES == IMAGE_ALIGN);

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
    /// The keys of this filter were hashed differently from how this CPU or version of `mouklib`
    /// hashes them, so it would miss keys. Filters built from hashes that you computed are
    /// portable.
    HasherMismatch,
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
            Self::HasherMismatch => "filter was built with a different key hasher",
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

/// Plain data: types for which every bit pattern is a valid value and which have no padding.
///
/// Implemented for fixed-width integers, floats, and arrays of plain data.
///
/// # Safety
/// Every bit pattern of the type must be a valid value, and it must have no padding bytes. Give
/// structs `#[repr(C)]`, or their layout may change with the compiler.
pub unsafe trait Pod: Copy + Send + Sync + 'static {}

macro_rules! pod {
    ($($t:ty)*) => {$(
        // SAFETY: a fixed-width integer or float.
        unsafe impl Pod for $t {}
    )*};
}
pod!(u8 u16 u32 u64 u128 i8 i16 i32 i64 i128 f32 f64);
// SAFETY: arrays add no padding between or after their elements.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// Immutable slice that is either an owned `Vec` or a window into an [`Image`].
///
/// Reading costs the same as from a `Box<[T]>`. Cloning is $O(1)$ and shares the storage.
pub struct SharedSlice<T: Pod> {
    ptr: NonNull<T>,
    len: usize,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

// SAFETY: the data is immutable for the life of `owner`, and `T: Send + Sync`.
unsafe impl<T: Pod> Send for SharedSlice<T> {}
// SAFETY: as above.
unsafe impl<T: Pod> Sync for SharedSlice<T> {}

impl<T: Pod> SharedSlice<T> {
    /// A slice without elements.
    pub const fn empty() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            owner: None,
        }
    }
}

impl<T: Pod> Default for SharedSlice<T> {
    fn default() -> Self {
        Self::empty()
    }
}

impl<T: Pod + PartialEq> PartialEq for SharedSlice<T> {
    fn eq(&self, other: &Self) -> bool {
        self[..] == other[..]
    }
}

impl<T: Pod + Eq> Eq for SharedSlice<T> {}

impl<T: Pod> Mappable for SharedSlice<T> {
    const KIND: [u8; 4] = *b"LIST";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.len as u64);
        out.word(size_of::<T>() as u64);
        out.slice(self);
    }

    /// Fails with [`ImageError::WrongKind`] if the elements have a different size. Other
    /// differences between element types are not detected.
    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let len = from.size()?;
        if from.size()? != size_of::<T>() {
            return Err(ImageError::WrongKind);
        }
        from.slice(len)
    }
}

impl<T: Pod> From<Vec<T>> for SharedSlice<T> {
    fn from(v: Vec<T>) -> Self {
        if v.is_empty() {
            return Self::empty();
        }
        let owner: Arc<Vec<T>> = Arc::new(v);
        // The vector's buffer never moves or mutates while `owner` is alive.
        Self {
            ptr: NonNull::from(owner.as_slice()).cast(),
            len: owner.len(),
            owner: Some(owner),
        }
    }
}

impl<T: Pod> Clone for SharedSlice<T> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            owner: self.owner.clone(),
        }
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
fn bytes_of<T: Pod>(s: &[T]) -> &[u8] {
    // SAFETY: `Pod` types are padding-free, so every byte is initialized.
    unsafe { core::slice::from_raw_parts(s.as_ptr().cast(), size_of_val(s)) }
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
            Ok(Self {
                data: SharedSlice { ptr, len, owner },
                mapped: true,
            })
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
        Self {
            data: SharedSlice {
                ptr: s.ptr.cast(),
                len,
                owner: s.owner.clone(),
            },
            mapped: false,
        }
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
        Some(Self {
            data,
            mapped: self.mapped,
        })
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

    /// `count` values of `T` at byte offset `offset`, sharing the storage of this image, or `None`
    /// if they are out of bounds or misaligned. Use it to read files in formats other than
    /// `mouklib`'s in place.
    pub fn section<T: Pod>(&self, offset: usize, count: usize) -> Option<SharedSlice<T>> {
        let end = count.checked_mul(size_of::<T>())?.checked_add(offset)?;
        if end > self.data.len {
            return None;
        }
        // SAFETY: `offset <= len`, so the pointer stays within (or one past) the allocation.
        let ptr = unsafe { self.data.ptr.add(offset) }.cast::<T>();
        if !ptr.as_ptr().addr().is_multiple_of(align_of::<T>()) {
            return None;
        }
        Some(SharedSlice {
            ptr,
            len: count,
            owner: self.data.owner.clone(),
        })
    }

    /// Check the payload of the structure that starts this image against its checksum.
    ///
    /// This reads all of it, including nested structures. Opening a structure does not.
    pub fn verify(&self) -> Result<(), ImageError> {
        self.verify_first().map(drop)
    }

    /// The same, returning the length of the structure in bytes.
    fn verify_first(&self) -> Result<usize, ImageError> {
        let header = Header::read(self)?;
        let mut sum = Checksum::new();
        sum.update(&self.data[HEADER_BYTES..header.total]);
        if sum.finish() == header.checksum {
            Ok(header.total)
        } else {
            Err(ImageError::ChecksumMismatch)
        }
    }
}

// ============================================================================
// Mappable
// ============================================================================

/// A structure that can be written to a file and used there **in place**.
///
/// Implementations name the contents of the structure once in each direction; the header, checksum,
/// alignment and size checks are taken care of. See the [module documentation](self) for an example.
pub trait Mappable: Sized {
    /// Identifies the type in a file. Use at least one lower-case letter, since `mouklib` uses
    /// none, and change it when you change what [`Mappable::store`] writes.
    const KIND: [u8; 4];

    /// Add the contents: up to four words, and any number of arrays and nested structures.
    fn store<'a>(&'a self, out: &mut Store<'a>);

    /// Take the contents in the order in which [`Mappable::store`] added them. The words are
    /// covered by a checksum, but **what the arrays hold may be damaged**.
    fn load(from: &mut Load<'_>) -> Result<Self, ImageError>;

    /// Write this structure as an [image](self) and return its length in bytes, which is a multiple
    /// of [`IMAGE_ALIGN`].
    fn write_image(&self, w: &mut dyn Write) -> io::Result<u64> {
        if cfg!(target_endian = "big") {
            return Err(ImageError::UnsupportedTarget.into());
        }
        let (header, parts) = image_of(self);
        w.write_all(&header)?;
        for part in &parts {
            w.write_all(part)?;
            w.write_all(&[0; IMAGE_ALIGN][..padding(part)])?;
        }
        Ok(image_len(&parts) as u64)
    }

    /// Open the structure that starts `image` in place. Only the header is read, unless noted
    /// otherwise.
    fn from_image(image: &Image) -> Result<Self, ImageError> {
        open_first(image).map(|(value, _)| value)
    }
}

/// Collects the contents of a structure. See [`Mappable::store`].
pub struct Store<'a> {
    words: [u64; GEOMETRY_WORDS],
    used: usize,
    parts: Vec<Cow<'a, [u8]>>,
}

impl<'a> Store<'a> {
    /// Add a small value, kept in the header.
    ///
    /// # Panics
    /// Panics if it is the fifth.
    pub fn word(&mut self, word: u64) {
        assert!(
            self.used < GEOMETRY_WORDS,
            "the header has room for {GEOMETRY_WORDS} words"
        );
        self.words[self.used] = word;
        self.used += 1;
    }

    /// Add an array. Its length is not recorded: add it as a word unless it follows from others.
    pub fn slice<T: Pod>(&mut self, slice: &'a [T]) {
        self.parts.push(Cow::Borrowed(bytes_of(slice)));
    }

    /// Add another structure.
    pub fn nested<M: Mappable>(&mut self, value: &'a M) {
        let (header, parts) = image_of(value);
        self.parts.push(Cow::Owned(header));
        self.parts.extend(parts);
    }
}

/// Hands out the contents of a structure. See [`Mappable::load`].
pub struct Load<'a> {
    image: &'a Image,
    words: [u64; GEOMETRY_WORDS],
    used: usize,
    offset: usize,
    end: usize,
}

impl Load<'_> {
    /// The next word.
    ///
    /// # Panics
    /// Panics if it is the fifth.
    pub fn word(&mut self) -> Result<u64, ImageError> {
        self.used += 1;
        Ok(self.words[self.used - 1])
    }

    /// The next word, which must fit a `usize`.
    pub fn size(&mut self) -> Result<usize, ImageError> {
        usize::try_from(self.word()?).map_err(|_| ImageError::BadHeader)
    }

    /// The next array, which has `len` elements.
    pub fn slice<T: Pod>(&mut self, len: usize) -> Result<SharedSlice<T>, ImageError> {
        const { assert!(size_of::<T>() != 0 && align_of::<T>() <= IMAGE_ALIGN) };
        let s = self
            .image
            .section::<T>(self.offset, len)
            .ok_or(ImageError::Truncated)?;
        self.advance(size_of_val(&s[..]))?;
        Ok(s)
    }

    // An aligned byte region with its own directory of nested images.
    // Keep the original mapping alive and defer parsing to individual lookups.
    pub(crate) fn subimage(&mut self, len: usize) -> Result<Image, ImageError> {
        Ok(Image {
            data: self.slice(len)?,
            mapped: self.image.is_mapped(),
        })
    }

    /// The next structure.
    pub fn nested<M: Mappable>(&mut self) -> Result<M, ImageError> {
        let rest = self
            .image
            .slice(self.offset..self.end)
            .ok_or(ImageError::Truncated)?;
        let (value, len) = open_first(&rest)?;
        self.advance(len)?;
        Ok(value)
    }

    fn advance(&mut self, bytes: usize) -> Result<(), ImageError> {
        self.offset = (self.offset + bytes).next_multiple_of(IMAGE_ALIGN);
        if self.offset > self.end {
            Err(ImageError::Truncated)
        } else {
            Ok(())
        }
    }
}

/// Open the structure at the start of `image` and return it with its length in bytes.
fn open_first<M: Mappable>(image: &Image) -> Result<(M, usize), ImageError> {
    let h = Header::read(image)?;
    if h.kind != M::KIND {
        return Err(ImageError::WrongKind);
    }
    let mut from = Load {
        image,
        words: h.words,
        used: 0,
        offset: HEADER_BYTES,
        end: h.total,
    };
    let value = M::load(&mut from)?;
    // Everything must be accounted for.
    let done = from.offset == from.end && h.words[from.used..].iter().all(|&w| w == 0);
    if done {
        Ok((value, h.total))
    } else {
        Err(ImageError::BadHeader)
    }
}

struct Header {
    kind: [u8; 4],
    /// Length of the image, including the header.
    total: usize,
    checksum: u64,
    words: [u64; GEOMETRY_WORDS],
}

impl Header {
    fn read(image: &Image) -> Result<Self, ImageError> {
        if cfg!(target_endian = "big") {
            return Err(ImageError::UnsupportedTarget);
        }
        if !image.data.ptr.as_ptr().addr().is_multiple_of(IMAGE_ALIGN) {
            return Err(ImageError::Misaligned);
        }
        let h = image
            .section::<u64>(0, HEADER_WORDS)
            .ok_or(ImageError::Truncated)?;
        if h[0] as u16 != MAGIC || h[7] != hash_bytes_seeded(bytes_of(&h[..7]), HEADER_SEED) {
            return Err(ImageError::BadHeader);
        }
        if (h[0] >> 16) as u16 != VERSION {
            return Err(ImageError::UnsupportedVersion);
        }
        let total = usize::try_from(h[1]).map_err(|_| ImageError::Truncated)?;
        if total > image.data.len {
            return Err(ImageError::Truncated);
        }
        if total < HEADER_BYTES || !total.is_multiple_of(IMAGE_ALIGN) {
            return Err(ImageError::BadHeader);
        }
        let kind = ((h[0] >> 32) as u32).to_le_bytes();
        Ok(Self {
            kind,
            total,
            checksum: h[2],
            words: [h[3], h[4], h[5], h[6]],
        })
    }
}

/// The header of `value`, and the parts that follow it, each to be padded to [`IMAGE_ALIGN`].
fn image_of<M: Mappable>(value: &M) -> (Vec<u8>, Vec<Cow<'_, [u8]>>) {
    let mut out = Store {
        words: [0; GEOMETRY_WORDS],
        used: 0,
        parts: Vec::new(),
    };
    value.store(&mut out);
    let mut sum = Checksum::new();
    out.parts.iter().for_each(|p| sum.update(p));

    let mut h = [0u64; HEADER_WORDS];
    h[0] = MAGIC as u64 | (VERSION as u64) << 16 | (u32::from_le_bytes(M::KIND) as u64) << 32;
    h[1] = image_len(&out.parts) as u64;
    h[2] = sum.finish();
    h[3..7].copy_from_slice(&out.words);
    h[7] = hash_bytes_seeded(bytes_of(&h[..7]), HEADER_SEED);
    (bytes_of(&h).to_vec(), out.parts)
}

fn padding(part: &[u8]) -> usize {
    part.len().next_multiple_of(IMAGE_ALIGN) - part.len()
}

fn image_len(parts: &[Cow<'_, [u8]>]) -> usize {
    HEADER_BYTES + parts.iter().map(|p| p.len() + padding(p)).sum::<usize>()
}

/// Four lanes of multiply-and-fold, like [`hash_bytes_seeded`], but over any number of parts, each
/// padded with zeros to whole lines.
struct Checksum([u64; 4]);

impl Checksum {
    const LANES: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xD1B5_4A32_D192_ED03,
        0xABC9_8388_FB8F_AC03,
        0x8CB9_2BA7_2F3D_8DD7,
    ];

    fn new() -> Self {
        Self(Self::LANES)
    }

    fn update(&mut self, part: &[u8]) {
        let (lines, tail) = part.as_chunks::<IMAGE_ALIGN>();
        // A local copy keeps the lanes in registers.
        let mut lanes = self.0;
        lines.iter().for_each(|l| Self::line(&mut lanes, l));
        if !tail.is_empty() {
            let mut last = [0; IMAGE_ALIGN];
            last[..tail.len()].copy_from_slice(tail);
            Self::line(&mut lanes, &last);
        }
        self.0 = lanes;
    }

    #[inline(always)]
    fn line(lanes: &mut [u64; 4], line: &[u8; IMAGE_ALIGN]) {
        let words = line.as_chunks::<8>().0;
        for i in 0..4 {
            let (a, b) = (
                u64::from_le_bytes(words[2 * i]),
                u64::from_le_bytes(words[2 * i + 1]),
            );
            lanes[i] = mum(a ^ Self::LANES[i], b ^ lanes[i]);
        }
    }

    fn finish(self) -> u64 {
        self.0
            .iter()
            .fold(HEADER_SEED, |h, &lane| mum(h ^ lane, Self::LANES[1]))
    }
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
        n.push(format!(
            ".{}.{}.tmp",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let tmp = path.with_file_name(n);
        match File::options()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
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
        let dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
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
                return Ok(Self {
                    ptr: NonNull::<super::Line>::dangling().cast(),
                    len,
                });
            }
            // SAFETY: asks for a fresh mapping of a descriptor we own; the kernel validates it.
            let p = unsafe {
                mmap(
                    core::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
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
        if rc == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
}
