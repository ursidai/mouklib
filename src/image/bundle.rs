//! Many images in one file, found by key.

use std::io::{self, Write};

use super::{HEADER_BYTES, Image, ImageError, Load, Mappable, SharedSlice, Store};

/// Writes a [`Bundle`]: any number of structures in one file, each under a key.
///
/// Structures are written as they are added, so only their keys are kept in memory.
pub struct BundleWriter<'w> {
    w: &'w mut dyn Write,
    len: u64,
    entries: Vec<(Box<[u8]>, u64)>,
}

impl<'w> BundleWriter<'w> {
    /// Start a bundle at the current end of `w`.
    pub fn new(w: &'w mut dyn Write) -> Self {
        Self {
            w,
            len: 0,
            entries: Vec::new(),
        }
    }

    /// Write `value` under `key`, which can be any bytes.
    pub fn add<M: Mappable>(&mut self, key: impl AsRef<[u8]>, value: &M) -> io::Result<()> {
        self.entries.push((key.as_ref().into(), self.len));
        self.len += value.write_image(self.w)?;
        Ok(())
    }

    /// Write the directory and return the length of the bundle in bytes.
    ///
    /// Fails with [`io::ErrorKind::InvalidInput`] if a key was added twice.
    pub fn finish(mut self) -> io::Result<u64> {
        self.entries.sort_unstable();
        if self.entries.windows(2).any(|w| w[0].0 == w[1].0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "duplicate key in bundle",
            ));
        }
        let mut end = 0;
        let ends = self
            .entries
            .iter()
            .map(|(k, _)| (end += k.len() as u64, end).1)
            .collect::<Vec<_>>();
        let directory = Directory {
            ends: ends.into(),
            starts: self.entries.iter().map(|e| e.1).collect::<Vec<_>>().into(),
            keys: self
                .entries
                .iter()
                .flat_map(|e| e.0.iter().copied())
                .collect::<Vec<_>>()
                .into(),
        };
        let at = self.len;
        self.len += directory.write_image(self.w)?;
        self.len += Footer {
            directory: at,
            len: self.len,
        }
        .write_image(self.w)?;
        Ok(self.len)
    }
}

/// Many structures in one file, written by [`BundleWriter`] and found by key.
///
/// Opening a bundle reads only its last lines, and [`Bundle::get`] takes a binary search in a
/// sorted directory that stays in the file. Cloning is $O(1)$.
///
/// See the [module documentation](super) for an example.
#[derive(Clone, Debug)]
pub struct Bundle {
    image: Image,
    directory: Directory,
}

impl Bundle {
    /// Open the bundle that `image` ends with.
    pub fn open(image: &Image) -> Result<Self, ImageError> {
        let end = image.as_bytes().len();
        let at = end.checked_sub(HEADER_BYTES).ok_or(ImageError::Truncated)?;
        let footer = Footer::from_image(&image.slice(at..).ok_or(ImageError::Truncated)?)?;
        let start = usize::try_from(footer.len)
            .ok()
            .and_then(|len| at.checked_sub(len));
        let image = image
            .slice(start.ok_or(ImageError::Truncated)?..at)
            .ok_or(ImageError::Truncated)?;
        let directory = usize::try_from(footer.directory)
            .ok()
            .and_then(|d| image.slice(d..));
        let directory = Directory::from_image(&directory.ok_or(ImageError::BadHeader)?)?;
        Ok(Self { image, directory })
    }

    /// Number of structures.
    pub fn len(&self) -> usize {
        self.directory.ends.len()
    }

    /// `true` if there are no structures.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Open the structure stored under `key` in place, or return `None` if there is none.
    pub fn get<M: Mappable>(&self, key: impl AsRef<[u8]>) -> Result<Option<M>, ImageError> {
        self.image(key)
            .map(|image| M::from_image(&image))
            .transpose()
    }

    /// The image stored under `key`.
    pub fn image(&self, key: impl AsRef<[u8]>) -> Option<Image> {
        let (key, mut lo, mut hi) = (key.as_ref(), 0, self.len());
        while lo < hi {
            let mid = lo.midpoint(hi);
            match self.directory.key(mid)?.cmp(key) {
                core::cmp::Ordering::Less => lo = mid + 1,
                core::cmp::Ordering::Equal => return self.at(mid),
                core::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    /// All keys in ascending order, each with its image.
    pub fn iter(&self) -> impl Iterator<Item = (&[u8], Image)> {
        (0..self.len()).filter_map(|i| Some((self.directory.key(i)?, self.at(i)?)))
    }

    /// Check every structure and the directory against their checksums. Reads the whole file.
    pub fn verify(&self) -> Result<(), ImageError> {
        let mut at = 0;
        while at < self.image.as_bytes().len() {
            at += self
                .image
                .slice(at..)
                .ok_or(ImageError::Truncated)?
                .verify_first()?;
        }
        Ok(())
    }

    fn at(&self, i: usize) -> Option<Image> {
        self.image
            .slice(usize::try_from(self.directory.starts[i]).ok()?..)
    }
}

/// Keys in ascending order.
#[derive(Clone, Debug)]
struct Directory {
    /// Where each key ends in `keys`.
    ends: SharedSlice<u64>,
    /// Where the image of each key starts in the bundle.
    starts: SharedSlice<u64>,
    keys: SharedSlice<u8>,
}

impl Directory {
    /// `None` only if the directory is damaged.
    fn key(&self, i: usize) -> Option<&[u8]> {
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        self.keys
            .get(usize::try_from(start).ok()?..usize::try_from(self.ends[i]).ok()?)
    }
}

impl Mappable for Directory {
    const KIND: [u8; 4] = *b"KEYS";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.ends.len() as u64);
        out.word(self.keys.len() as u64);
        out.slice(&self.ends);
        out.slice(&self.starts);
        out.slice(&self.keys);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let (len, bytes) = (from.size()?, from.size()?);
        Ok(Self {
            ends: from.slice(len)?,
            starts: from.slice(len)?,
            keys: from.slice(bytes)?,
        })
    }
}

/// The last line of a bundle.
struct Footer {
    /// Where the directory starts.
    directory: u64,
    /// Bytes before the footer.
    len: u64,
}

impl Mappable for Footer {
    const KIND: [u8; 4] = *b"BNDL";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.directory);
        out.word(self.len);
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        Ok(Self {
            directory: from.word()?,
            len: from.word()?,
        })
    }
}
