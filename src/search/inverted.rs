use super::{Layout, LoudsDictionary, StrataBitmap};
use crate::image::{IMAGE_ALIGN, Image, ImageError, Load, Mappable, SharedSlice, Store};
use crate::ops::radix_sort_u32;

/// Immutable index from byte terms to sets of `u32` document IDs.
///
/// # Where It Shines
/// Index tags, facets, or tokens once, then intersect them in memory or
/// directly in a mapped [`Image`]. Supply your own tokenization and case
/// folding. Terms compare by their exact bytes, including empty strings.
/// A document can occur under any number of terms.
///
/// # Where to Use What
/// For one name per row and counts over time, combine [`LoudsDictionary`]
/// with [`TimeSeriesU32`](crate::analytics::TimeSeriesU32). Use this index
/// when a row has multiple names and queries need the matching IDs.
///
/// ```
/// use mouklib::search::{InvertedIndex, StrataBitmap};
///
/// let index = InvertedIndex::from_pairs(&[
///     ("lang:rust", 9), ("topic:db", 9), ("lang:rust", 2),
///     ("topic:db", 4), ("topic:io", 2), ("topic:io", 9),
/// ]);
/// assert_eq!(index.search_all(&["lang:rust", "topic:db"]), [9]);
/// let mut hits = index.search_prefix(b"topic:");
/// assert_eq!(hits, [2, 4, 9]);
/// let visible = StrataBitmap::from_sorted(&[2, 9]);
/// visible.retain_common(&mut hits);
/// assert_eq!(hits, [2, 9]);
/// ```
#[derive(Clone, Debug)]
pub struct InvertedIndex {
    terms: LoudsDictionary,
    // Each position is a byte offset *before* any alignment padding.
    // The low bit selects a complete STRA image instead of packed u32s.
    directory: SharedSlice<u64>,
    data: Image,
}

const BITMAP: u64 = 1;

/// Sorted, unique document IDs for a single term. Cloning a list shares
/// the underlying storage. A list can outlive the index or its file handle.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum PostingList {
    /// Sorted IDs for short lists and lists that do not compress well.
    Packed(SharedSlice<u32>),
    /// Compressed IDs with SIMD set operations.
    Bitmap(StrataBitmap),
}

impl PostingList {
    /// Number of distinct documents containing the term.
    pub fn len(&self) -> usize {
        match self {
            Self::Packed(ids) => ids.len(),
            Self::Bitmap(set) => set.len(),
        }
    }

    /// Whether the list contains no IDs.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Test membership without expanding the list.
    pub fn contains(&self, id: u32) -> bool {
        match self {
            Self::Packed(ids) => ids.binary_search(&id).is_ok(),
            Self::Bitmap(set) => set.contains(id),
        }
    }

    /// Visit document IDs in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u32> + '_ {
        let (plain, bitmap): (&[u32], _) = match self {
            Self::Packed(ids) => (ids, None),
            Self::Bitmap(set) => (&[], Some(set)),
        };
        plain.iter().copied().chain(bitmap.into_iter().flatten())
    }

    /// Count documents shared by two terms, without storing the results.
    pub fn intersection_len(&self, other: &Self) -> usize {
        match (self, other) {
            (Self::Bitmap(a), Self::Bitmap(b)) => a.intersection_len(b),
            (Self::Packed(a), Self::Packed(b)) => {
                let mut n = 0;
                common(a, b, |_| n += 1);
                n
            }
            (Self::Packed(ids), Self::Bitmap(b)) | (Self::Bitmap(b), Self::Packed(ids)) => {
                ids.iter().filter(|&&id| b.contains(id)).count()
            }
        }
    }

    /// Keep only the IDs in this list. The input must be sorted.
    pub fn retain_common(&self, sorted: &mut Vec<u32>) {
        match self {
            Self::Bitmap(set) => set.retain_common(sorted),
            Self::Packed(ids) => {
                let mut rest = &ids[..];
                sorted.retain(|&id| advance(&mut rest, id));
            }
        }
    }

    fn append(&self, out: &mut Vec<u32>) {
        match self {
            Self::Packed(ids) => out.extend_from_slice(ids),
            Self::Bitmap(set) => out.extend(set),
        }
    }

    fn intersect(&self, other: &Self, out: &mut Vec<u32>) {
        match (self, other) {
            (Self::Bitmap(a), Self::Bitmap(b)) => a.intersect_into(b, out),
            (Self::Packed(a), Self::Packed(b)) => common(a, b, |x| out.push(x)),
            (Self::Packed(ids), Self::Bitmap(b)) | (Self::Bitmap(b), Self::Packed(ids)) => {
                out.extend_from_slice(ids);
                b.retain_common(out);
            }
        }
    }
}

fn common(a: &[u32], b: &[u32], mut emit: impl FnMut(u32)) {
    let (short, mut rest) = if a.len() < b.len() { (a, b) } else { (b, a) };
    for &id in short {
        if advance(&mut rest, id) {
            emit(id);
        } else if rest.is_empty() {
            break;
        }
    }
}

// Probe monotonically. Skip a long gap by binary search, but handle
// adjacent IDs without a search through the whole remaining list.
fn advance(rest: &mut &[u32], id: u32) -> bool {
    if rest.get(15).is_some_and(|&x| x < id) {
        *rest = &rest[rest.partition_point(|&x| x < id)..];
    } else {
        while rest.first().is_some_and(|&x| x < id) {
            *rest = &rest[1..];
        }
    }
    rest.first() == Some(&id)
}

#[derive(Default)]
struct Builder<'a> {
    terms: Vec<&'a [u8]>,
    directory: Vec<u64>,
    data: Vec<u8>,
}

impl<'a> Builder<'a> {
    fn push(&mut self, term: &'a [u8], ids: &[u32], layout: Layout) {
        self.terms.push(term);
        let start = self.data.len();
        // A nonempty STRA image always has a header and at least one
        // line of padding. Avoid even constructing it for tiny lists.
        let aligned = start.next_multiple_of(IMAGE_ALIGN);
        let bytes = size_of_val(ids);
        if cfg!(target_endian = "little") && bytes > 2 * IMAGE_ALIGN {
            let bitmap = StrataBitmap::with_layout(ids, layout);
            if aligned - start + IMAGE_ALIGN + bitmap.memory_bytes() < bytes {
                self.directory.push(start as u64 | BITMAP);
                self.data.resize(aligned, 0);
                bitmap.write_image(&mut self.data).expect("writing to Vec");
                return;
            }
        }
        self.directory.push(start as u64);
        for &id in ids {
            self.data.extend_from_slice(&id.to_ne_bytes());
        }
    }

    fn finish(mut self) -> InvertedIndex {
        self.directory.push(self.data.len() as u64);
        InvertedIndex {
            terms: LoudsDictionary::from_keys(&self.terms),
            directory: self.directory.into(),
            data: Image::copy_from(&self.data),
        }
    }
}

impl InvertedIndex {
    /// Build from arbitrary (term, document ID) pairs. Repeated pairs are
    /// folded. Documents need no contiguous numbering or reserved ID.
    ///
    /// # Panics
    /// If there are more than `u32::MAX` distinct terms.
    pub fn from_pairs<K: AsRef<[u8]>>(pairs: &[(K, u32)]) -> Self {
        let mut entries: Vec<_> = pairs.iter().map(|(k, id)| (k.as_ref(), *id)).collect();
        entries.sort_unstable();
        entries.dedup();
        let mut builder = Builder::default();
        let mut ids = Vec::new();
        for group in entries.chunk_by(|a, b| a.0 == b.0) {
            ids.clear();
            ids.extend(group.iter().map(|x| x.1));
            builder.push(group[0].0, &ids, Layout::default());
        }
        drop(entries);
        builder.finish()
    }

    /// Build from strictly increasing terms, each with a nonempty list of
    /// strictly increasing document IDs. This avoids sorting all pairs.
    /// Choose [`Layout::Sliced`] for clustered document numbers.
    ///
    /// # Panics
    /// If the inputs violate these conditions or contain more than
    /// `u32::MAX` distinct terms.
    pub fn from_sorted<K: AsRef<[u8]>, D: AsRef<[u32]>>(lists: &[(K, D)], layout: Layout) -> Self {
        let mut builder = Builder::default();
        for (key, docs) in lists {
            let (term, ids) = (key.as_ref(), docs.as_ref());
            assert!(
                builder.terms.last().is_none_or(|&prev| prev < term),
                "terms must increase"
            );
            assert!(
                !ids.is_empty() && ids.windows(2).all(|p| p[0] < p[1]),
                "expected nonempty increasing IDs"
            );
            builder.push(term, ids, layout);
        }
        builder.finish()
    }

    /// The vocabulary, with term IDs assigned in bytewise order.
    pub fn dictionary(&self) -> &LoudsDictionary {
        &self.terms
    }

    /// Number of distinct terms.
    pub fn len(&self) -> usize {
        self.terms.len()
    }

    /// Whether the vocabulary is empty.
    pub fn is_empty(&self) -> bool {
        self.terms.is_empty()
    }

    /// Size of the vocabulary arrays, directory and encoded posting lists
    /// including embedded bitmap headers. Excludes the outer file header.
    pub fn memory_bytes(&self) -> usize {
        self.terms.memory_bytes() + size_of_val(&self.directory[..]) + self.data.as_bytes().len()
    }

    /// Look up an exact term, sharing its storage.
    pub fn get(&self, term: &[u8]) -> Option<PostingList> {
        self.postings(self.terms.get(term)?)
    }

    /// Look up a term ID from [`Self::dictionary`]. On mapped indexes only
    /// the requested list is opened. Invalid IDs return `None`.
    pub fn postings(&self, term_id: u32) -> Option<PostingList> {
        let i = term_id as usize;
        if i >= self.len() {
            return None;
        }
        let entry = self.directory[i];
        let start = usize::try_from(entry & !BITMAP).ok()?;
        let end = usize::try_from(self.directory[i + 1] & !BITMAP).ok()?;
        if entry & BITMAP == 0 {
            let bytes = end.checked_sub(start)?;
            if !bytes.is_multiple_of(4) {
                return None;
            }
            self.data.section(start, bytes / 4).map(PostingList::Packed)
        } else {
            let image = self
                .data
                .slice(start.checked_next_multiple_of(IMAGE_ALIGN)?..end)?;
            StrataBitmap::from_image(&image)
                .ok()
                .map(PostingList::Bitmap)
        }
    }

    /// Count documents containing both terms without collecting IDs.
    /// An absent term gives zero.
    pub fn intersection_len(&self, a: &[u8], b: &[u8]) -> usize {
        let Some(left) = self.get(a) else {
            return 0;
        };
        self.get(b).map_or(0, |right| left.intersection_len(&right))
    }

    /// Document IDs containing every requested term, sorted and unique.
    /// An empty query or any absent term returns no documents.
    pub fn search_all<K: AsRef<[u8]>>(&self, terms: &[K]) -> Vec<u32> {
        let mut out = Vec::new();
        self.search_all_into(terms, &mut out);
        out
    }

    /// Replace `out` with [`Self::search_all`] results, reusing its capacity.
    pub fn search_all_into<K: AsRef<[u8]>>(&self, terms: &[K], out: &mut Vec<u32>) {
        out.clear();
        let resolve = |k: &K| self.get(k.as_ref());
        match terms {
            [] => {}
            [key] => {
                if let Some(list) = resolve(key) {
                    list.append(out);
                }
            }
            [a, b] => {
                // No allocation for a query plan in the two-term case.
                if let Some(left) = resolve(a)
                    && let Some(right) = resolve(b)
                {
                    left.intersect(&right, out);
                }
            }
            _ => {
                // Constrain the intermediate result by the rarest terms.
                let Some(mut lists) = terms.iter().map(resolve).collect::<Option<Vec<_>>>() else {
                    return;
                };
                lists.sort_unstable_by_key(PostingList::len);
                lists[0].intersect(&lists[1], out);
                for list in &lists[2..] {
                    if out.is_empty() {
                        break;
                    }
                    list.retain_common(out);
                }
            }
        }
    }

    /// Sorted union of the documents containing any requested term.
    /// Absent terms are ignored. An empty query returns no documents.
    /// Temporary space scales with the sum of the selected list lengths.
    pub fn search_any<K: AsRef<[u8]>>(&self, terms: &[K]) -> Vec<u32> {
        let mut ids: Vec<_> = terms
            .iter()
            .filter_map(|k| self.terms.get(k.as_ref()))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        self.union(ids)
    }

    /// Sorted union of all documents under a byte prefix. An empty prefix
    /// covers all indexed documents. A document matching several terms is
    /// emitted once. Temporary space scales with the sum of the matching
    /// list lengths. For only the term IDs, use [`Self::dictionary`] and
    /// [`LoudsDictionary::prefix_range`].
    pub fn search_prefix(&self, prefix: &[u8]) -> Vec<u32> {
        self.union(self.terms.prefix_range(prefix))
    }

    fn union(&self, ids: impl IntoIterator<Item = u32>) -> Vec<u32> {
        // Resolve IDs directly. Even a wide prefix never reconstructs keys.
        let mut out = Vec::new();
        for i in ids {
            if let Some(list) = self.postings(i) {
                list.append(&mut out);
            }
        }
        if !out.is_sorted() {
            radix_sort_u32(&mut out);
        }
        out.dedup();
        out
    }
}

impl Mappable for InvertedIndex {
    const KIND: [u8; 4] = *b"INV1";

    fn store<'a>(&'a self, out: &mut Store<'a>) {
        out.word(self.data.as_bytes().len() as u64);
        out.nested(&self.terms);
        out.slice(&self.directory);
        out.slice(self.data.as_bytes());
    }

    fn load(from: &mut Load<'_>) -> Result<Self, ImageError> {
        let bytes = from.size()?;
        let terms: LoudsDictionary = from.nested()?;
        let n = terms.len().checked_add(1).ok_or(ImageError::BadHeader)?;
        let directory: SharedSlice<u64> = from.slice(n)?;
        let data = from.subimage(bytes)?;
        if directory[0] & !BITMAP != 0
            || directory[n - 1] != bytes as u64
            || !bytes.is_multiple_of(4)
        {
            return Err(ImageError::BadHeader);
        }
        Ok(Self {
            terms,
            directory,
            data,
        })
    }
}
