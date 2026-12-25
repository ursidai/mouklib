//! [`ProllyStore`]: named versions of [`ProllyTree`]s in one crash-safe, append-only file.
//!
//! # The Tree Is the Index
//! Content-addressed stores normally keep an index from hash to location, and pay for it on every
//! commit. A canonical tree does not need one: whether a node ends at key $k$ on level $\ell$
//! depends on the key set alone, so if an older version contains the same node, that node is the
//! one *it* has at $(\ell, k)$. Looking a node up is therefore an ordinary descent of an older
//! version followed by one hash comparison, and nothing but the nodes themselves is ever written.
//!
//! # File
//! ```text
//! 0      superblock A     two copies, written alternately
//! 4096   superblock B
//! 8192   nodes            children before parents, one after the other, no alignment
//! ```
//! A superblock points at the root of the *catalog*, itself a `ProllyTree` from version name to
//! root. A commit appends new nodes, then overwrites the older superblock. The superblock carries a
//! checksum of the bytes appended with it, so both can go to disk under a **single `fsync`**: after
//! a crash, a superblock whose bytes did not all arrive is recognized and its predecessor is used.

use std::collections::HashMap;
use std::fs::{File, TryLockError};
use std::io;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use super::{
    Extent, InternalEntry, LeafEntry, Load, NodeKind, ProllyNode, ProllyTree, ProllyValue, Source,
};
use crate::hash::hash_bytes_seeded;
use crate::image::{create_temp, sync_parent, write_atomic};

const MAGIC: [u8; 8] = *b"MKPROLLY";
const FORMAT: u32 = 1;
const SLOT: u64 = 4096;
const DATA_START: u64 = 2 * SLOT;
const SUPERBLOCK: usize = 176;
const SEED: u64 = 0x7072_6F6C_6C79_2131;
/// Bytes collected before they are written out during a commit.
const BUFFER: usize = 4 << 20;
/// Commits larger than this sync their nodes separately, so that opening never has to checksum
/// more than this.
const ONE_SYNC_MAX: u64 = 1 << 20;

/// A [`ProllyValue`] that a [`ProllyStore`] can write and read back.
///
/// `decode` must return a value equal to the encoded one, with the same
/// [`hash_into`](ProllyValue::hash_into) output.
pub trait ProllyStored: ProllyValue {
    /// Identifies the encoding. A store remembers it and refuses to open with another. Tags below
    /// 65,536 are reserved for `mouklib`.
    const TAG: u32;
    /// Append the encoded value to `out`.
    fn encode(&self, out: &mut Vec<u8>);
    /// Take one encoded value from the front of `input`, or return `None` if it is malformed.
    fn decode(input: &mut &[u8]) -> Option<Self>;
}

fn put_varint(out: &mut Vec<u8>, mut x: u64) {
    while x >= 0x80 {
        out.push(x as u8 | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

fn take_varint(input: &mut &[u8]) -> Option<u64> {
    let mut x = 0;
    for shift in (0..64).step_by(7) {
        let (&b, rest) = input.split_first()?;
        *input = rest;
        x |= ((b & 0x7F) as u64) << shift;
        if b < 0x80 {
            return Some(x);
        }
    }
    None
}

fn take<'a>(input: &mut &'a [u8], n: u64) -> Option<&'a [u8]> {
    let (head, rest) = input.split_at_checked(usize::try_from(n).ok()?)?;
    *input = rest;
    Some(head)
}

fn put_bytes(out: &mut Vec<u8>, bytes: &[u8]) {
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

fn take_bytes<'a>(input: &mut &'a [u8]) -> Option<&'a [u8]> {
    let n = take_varint(input)?;
    take(input, n)
}

macro_rules! stored {
    ($($ty:ty, $tag:literal, |$v:ident, $out:ident| $enc:expr, |$inp:ident| $dec:expr;)*) => {$(
        impl ProllyStored for $ty {
            const TAG: u32 = $tag;
            #[inline]
            fn encode(&self, $out: &mut Vec<u8>) {
                let $v = self;
                $enc
            }
            #[inline]
            fn decode($inp: &mut &[u8]) -> Option<Self> {
                $dec
            }
        }
    )*};
}
stored! {
    Vec<u8>, 1, |v, out| put_bytes(out, v), |input| take_bytes(input).map(Vec::from);
    Box<[u8]>, 1, |v, out| put_bytes(out, v), |input| take_bytes(input).map(Box::from);
    String, 2, |v, out| put_bytes(out, v.as_bytes()),
        |input| String::from_utf8(take_bytes(input)?.to_vec()).ok();
    u64, 3, |v, out| out.extend(v.to_le_bytes()),
        |input| Some(u64::from_le_bytes(take(input, 8)?.try_into().ok()?));
    u32, 4, |v, out| out.extend(v.to_le_bytes()),
        |input| Some(u32::from_le_bytes(take(input, 4)?.try_into().ok()?));
    [u8; 32], 5, |v, out| out.extend(v), |input| take(input, 32)?.try_into().ok();
    (), 6, |_v, _out| (), |_input| Some(());
}

// ============================================================================
// Node records
// ============================================================================

/// Everything needed to find a stored node and to recreate it without reading it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pointer {
    hash: [u8; 32],
    level: u32,
    count: u64,
    at: Extent,
}

/// Length of the pointer's fixed-width encoding.
const POINTER: usize = 56;

impl Pointer {
    fn to_bytes(self) -> [u8; POINTER] {
        let mut b = [0; POINTER];
        b[..32].copy_from_slice(&self.hash);
        b[32..40].copy_from_slice(&self.at.offset.to_le_bytes());
        b[40..44].copy_from_slice(&self.at.len.to_le_bytes());
        b[44..48].copy_from_slice(&self.level.to_le_bytes());
        b[48..].copy_from_slice(&self.count.to_le_bytes());
        b
    }

    /// `None` for the all-zero encoding that stands for "no root".
    fn from_bytes(b: &[u8; POINTER]) -> Option<Self> {
        let at = Extent {
            offset: u64_at(b, 32),
            len: u32_at(b, 40),
        };
        let hash = b[..32].try_into().expect("32 bytes");
        (at.len != 0).then(|| Self {
            hash,
            level: u32_at(b, 44),
            count: u64_at(b, 48),
            at,
        })
    }

    fn node<V>(self, file: Arc<dyn Load<V>>) -> Arc<ProllyNode<V>> {
        Arc::new(ProllyNode {
            hash: self.hash,
            level: self.level,
            count: self.count as usize,
            body: OnceLock::new(),
            source: OnceLock::from(Source {
                file,
                extent: self.at,
            }),
        })
    }
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}

/// Checksum of a record. Seeding it with the Merkle hash ties the record to its node, so a wrong
/// offset is caught as surely as a flipped bit.
fn record_checksum(payload: &[u8], hash: &[u8; 32]) -> u64 {
    hash_bytes_seeded(payload, u64_at(hash, 0) ^ SEED)
}

/// Append `key` as the length it shares with `prev`, and the rest.
fn put_key(out: &mut Vec<u8>, prev: &[u8], key: &[u8]) {
    let shared = prev.iter().zip(key).take_while(|(a, b)| a == b).count();
    put_varint(out, shared as u64);
    put_bytes(out, &key[shared..]);
}

/// Read a key over `key`, which holds the one before it.
fn take_key(input: &mut &[u8], key: &mut Vec<u8>) -> Option<()> {
    let shared = usize::try_from(take_varint(input)?).ok()?;
    if shared > key.len() {
        return None;
    }
    key.truncate(shared);
    key.extend(take_bytes(input)?);
    Some(())
}

/// Append the record of a node. `child` locates the children, which are already stored.
fn encode_node<V: ProllyStored>(
    out: &mut Vec<u8>,
    hash: &[u8; 32],
    kind: &NodeKind<V>,
    mut child: impl FnMut(&ProllyNode<V>) -> Pointer,
) -> io::Result<u32> {
    let start = out.len();
    let mut prev: &[u8] = &[];
    match kind {
        NodeKind::Leaf(entries) => {
            put_varint(out, entries.len() as u64);
            for e in entries {
                put_key(out, prev, &e.key);
                e.value.encode(out);
                prev = &e.key;
            }
        }
        NodeKind::Internal(children) => {
            put_varint(out, children.len() as u64);
            for c in children {
                let p = child(&c.child);
                put_key(out, prev, &c.max_key);
                out.extend(p.hash);
                put_varint(out, p.at.offset);
                put_varint(out, p.at.len as u64);
                put_varint(out, p.count);
                prev = &c.max_key;
            }
        }
    }
    let sum = record_checksum(&out[start..], hash);
    out.extend(sum.to_le_bytes());
    u32::try_from(out.len() - start)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "ProllyTree node exceeds 4 GiB"))
}

fn decode_node<V: ProllyStored>(
    mut input: &[u8],
    node: Pointer,
    file: &Arc<dyn Load<V>>,
) -> Option<NodeKind<V>> {
    let input = &mut input;
    let n = take_varint(input)?;
    // Every entry takes at least two bytes, so a damaged count cannot trigger a huge allocation.
    if n == 0 || n > input.len() as u64 / 2 {
        return None;
    }
    let mut key = Vec::new();
    let kind = if node.level == 0 {
        let mut entries = Vec::with_capacity(n as usize);
        for _ in 0..n {
            take_key(input, &mut key)?;
            entries.push(LeafEntry {
                key: key[..].into(),
                value: V::decode(input)?,
            });
        }
        NodeKind::Leaf(entries)
    } else {
        let mut children = Vec::with_capacity(n as usize);
        for _ in 0..n {
            take_key(input, &mut key)?;
            let hash = take(input, 32)?.try_into().ok()?;
            let offset = take_varint(input)?;
            let len = u32::try_from(take_varint(input)?).ok()?;
            let count = take_varint(input)?;
            // Children come first in the file, which also rules out cycles.
            if offset < DATA_START || offset.checked_add(len as u64)? > node.at.offset {
                return None;
            }
            let p = Pointer {
                hash,
                level: node.level - 1,
                count,
                at: Extent { offset, len },
            };
            children.push(InternalEntry {
                max_key: key[..].into(),
                hash,
                child: p.node(file.clone()),
            });
        }
        NodeKind::Internal(children)
    };
    input.is_empty().then_some(kind)
}

fn corrupt(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("ProllyStore: {what}"))
}

// ============================================================================
// The file
// ============================================================================

/// The open file, shared by the store and by every tree checked out of it.
struct Shared {
    file: File,
    /// Positioned I/O is emulated by seeking where the platform has none.
    #[cfg(not(unix))]
    seek: std::sync::Mutex<()>,
}

impl Shared {
    fn new(file: File) -> Arc<Self> {
        Arc::new(Self {
            file,
            #[cfg(not(unix))]
            seek: std::sync::Mutex::new(()),
        })
    }

    #[cfg(unix)]
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, buf, offset)
    }

    #[cfg(unix)]
    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        std::os::unix::fs::FileExt::write_all_at(&self.file, buf, offset)
    }

    #[cfg(not(unix))]
    fn read_at(&self, buf: &mut [u8], offset: u64) -> io::Result<()> {
        use std::io::{Read, Seek};
        let _guard = self.seek.lock().unwrap_or_else(|e| e.into_inner());
        (&self.file).seek(io::SeekFrom::Start(offset))?;
        (&self.file).read_exact(buf)
    }

    #[cfg(not(unix))]
    fn write_at(&self, buf: &[u8], offset: u64) -> io::Result<()> {
        use std::io::{Seek, Write};
        let _guard = self.seek.lock().unwrap_or_else(|e| e.into_inner());
        (&self.file).seek(io::SeekFrom::Start(offset))?;
        (&self.file).write_all(buf)
    }

    /// Checksum of `len` bytes, or an error if they are not all there.
    fn checksum(&self, offset: u64, len: u64) -> io::Result<u64> {
        let mut buf = vec![0; usize::try_from(len).map_err(|_| corrupt("bad commit length"))?];
        self.read_at(&mut buf, offset)?;
        Ok(hash_bytes_seeded(&buf, SEED))
    }

    /// Read and decode a node without caching it anywhere.
    fn read_node<V: ProllyStored>(self: &Arc<Self>, p: Pointer) -> io::Result<NodeKind<V>> {
        if p.at.len < 8 {
            return Err(corrupt("malformed node"));
        }
        let mut buf = vec![0; p.at.len as usize];
        self.read_at(&mut buf, p.at.offset)?;
        let (payload, sum) = buf.split_at(buf.len() - 8);
        if u64_at(sum, 0) != record_checksum(payload, &p.hash) {
            return Err(corrupt("node does not match its checksum"));
        }
        let file: Arc<dyn Load<V>> = self.clone();
        decode_node(payload, p, &file).ok_or_else(|| corrupt("malformed node"))
    }

    /// Where this file keeps `node`, if it is known to.
    fn stored<V>(&self, node: &ProllyNode<V>) -> Option<Pointer> {
        let source = node
            .source
            .get()
            .filter(|s| s.file.file_id() == self.id())?;
        let (hash, level, count) = (node.hash, node.level, node.count as u64);
        Some(Pointer {
            hash,
            level,
            count,
            at: source.extent,
        })
    }

    /// Unique among files that anything still refers to.
    fn id(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }
}

impl<V: ProllyStored> Load<V> for Shared {
    fn load(self: Arc<Self>, node: &ProllyNode<V>, at: Extent) -> io::Result<NodeKind<V>> {
        let (hash, level, count) = (node.hash, node.level, node.count as u64);
        self.read_node(Pointer {
            hash,
            level,
            count,
            at,
        })
    }
    fn file_id(&self) -> usize {
        self.id()
    }
}

/// What a superblock says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Superblock {
    tag: u32,
    txid: u64,
    /// End of the committed bytes. The next commit writes here.
    end: u64,
    /// Bytes that went to disk together with this superblock, and their checksum.
    tail: u64,
    tail_sum: u64,
    catalog: Option<Pointer>,
    /// Root of the tree committed last, the first place to look for nodes to share.
    latest: Option<Pointer>,
}

impl Superblock {
    fn to_bytes(self) -> [u8; SUPERBLOCK] {
        let mut b = [0; SUPERBLOCK];
        b[..8].copy_from_slice(&MAGIC);
        b[8..12].copy_from_slice(&FORMAT.to_le_bytes());
        b[12..16].copy_from_slice(&self.tag.to_le_bytes());
        for (i, x) in [self.txid, self.end, self.tail, self.tail_sum]
            .into_iter()
            .enumerate()
        {
            b[16 + 8 * i..][..8].copy_from_slice(&x.to_le_bytes());
        }
        for (i, p) in [self.catalog, self.latest].into_iter().enumerate() {
            let p = p.map_or([0; POINTER], Pointer::to_bytes);
            b[48 + POINTER * i..][..POINTER].copy_from_slice(&p);
        }
        let sum = hash_bytes_seeded(&b[..SUPERBLOCK - 8], SEED);
        b[SUPERBLOCK - 8..].copy_from_slice(&sum.to_le_bytes());
        b
    }

    fn from_bytes(b: &[u8; SUPERBLOCK]) -> Option<(u32, Self)> {
        if b[..8] != MAGIC
            || u64_at(b, SUPERBLOCK - 8) != hash_bytes_seeded(&b[..SUPERBLOCK - 8], SEED)
        {
            return None;
        }
        let pointer =
            |at: usize| Pointer::from_bytes(b[at..at + POINTER].try_into().expect("56 bytes"));
        let s = Self {
            tag: u32_at(b, 12),
            txid: u64_at(b, 16),
            end: u64_at(b, 24),
            tail: u64_at(b, 32),
            tail_sum: u64_at(b, 40),
            catalog: pointer(48),
            latest: pointer(48 + POINTER),
        };
        Some((u32_at(b, 8), s))
    }

    /// Whether the bytes written along with this superblock all reached the disk.
    fn is_complete(&self, shared: &Shared) -> bool {
        self.end.checked_sub(self.tail).is_some_and(|at| {
            at >= DATA_START
                && shared.file.metadata().is_ok_and(|m| m.len() >= self.end)
                && shared
                    .checksum(at, self.tail)
                    .is_ok_and(|sum| sum == self.tail_sum)
        })
    }
}

/// Nodes on their way to the file.
struct Appender<'a> {
    shared: &'a Arc<Shared>,
    start: u64,
    /// Bytes already written from `start` on.
    written: u64,
    buf: Vec<u8>,
    nodes: usize,
}

impl<'a> Appender<'a> {
    fn new(shared: &'a Arc<Shared>, start: u64) -> Self {
        Self {
            shared,
            start,
            written: 0,
            buf: Vec::new(),
            nodes: 0,
        }
    }

    fn end(&self) -> u64 {
        self.start + self.written + self.buf.len() as u64
    }

    fn push<V: ProllyStored>(
        &mut self,
        hash: &[u8; 32],
        kind: &NodeKind<V>,
        child: impl FnMut(&ProllyNode<V>) -> Pointer,
    ) -> io::Result<Extent> {
        let offset = self.end();
        let len = encode_node(&mut self.buf, hash, kind, child)?;
        self.nodes += 1;
        if self.buf.len() >= BUFFER {
            self.flush()?;
        }
        Ok(Extent { offset, len })
    }

    fn flush(&mut self) -> io::Result<()> {
        self.shared.write_at(&self.buf, self.start + self.written)?;
        self.written += self.buf.len() as u64;
        self.buf.clear();
        Ok(())
    }

    /// Write what is left. Returns the length and checksum of the bytes that the superblock has to
    /// vouch for. A large commit is synced here instead, and leaves none.
    fn finish(mut self) -> io::Result<(u64, u64)> {
        let tail = self.end() - self.start;
        if tail <= ONE_SYNC_MAX {
            let sum = (self.written == 0).then(|| hash_bytes_seeded(&self.buf, SEED));
            self.flush()?;
            return Ok((
                tail,
                sum.map_or_else(|| self.shared.checksum(self.start, tail), Ok)?,
            ));
        }
        self.flush()?;
        self.shared.file.sync_data()?;
        Ok((0, hash_bytes_seeded(&[], SEED)))
    }
}

// ============================================================================
// Public API
// ============================================================================

/// A version held by a [`ProllyStore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Version {
    pub name: String,
    /// [`ProllyTree::root_hash`] of the version.
    pub root_hash: [u8; 32],
    /// Number of keys.
    pub len: usize,
}

/// What a commit had to write. Nodes shared with earlier versions are not counted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Commit {
    /// Nodes appended, the catalog's own included.
    pub nodes: usize,
    /// Bytes appended.
    pub bytes: u64,
}

/// Named [`ProllyTree`] versions in one file, sharing every node they have in common.
///
/// - **[`commit`](ProllyStore::commit)** appends only nodes that are not stored yet, durably and
///   atomically, with one `fsync` (two for more than 1 MiB of new nodes). A process or machine
///   crash at any point leaves the last completed commit.
/// - **[`checkout`](ProllyStore::checkout)** is $O(\log \text{versions})$: the tree comes back
///   empty-handed and reads each node the first time something looks at it. Lookups, edits,
///   [`diff`](ProllyTree::diff), merges and proofs therefore read only the paths they need, and
///   `diff` skips shared subtrees without touching the disk.
/// - **[`compact`](ProllyStore::compact)** drops what deleted and replaced versions leave behind.
///
/// Nodes are shared with the previous version of the same name, with the last commit under any
/// name, and with whatever version the tree was checked out or branched from. Identical nodes
/// that none of these reaches are written again, and merged by the next `compact`.
///
/// The store holds on to the tree committed last, as much of it as is in memory, to compare the
/// next one with. A commit of more than 1 MiB is not held on to.
///
/// # Where It Shines
/// - **Snapshots and branches that outlive the process:** file-tree metadata, configuration
///   history, replicated state with cheap `diff`.
///
/// # Where to Use Something Else
/// - A single, always-current key-value map with many small writes: an embedded database such as
///   `redb` commits and reads faster, and reclaims space as it goes.
///
/// # Reading Can Fail Late
/// Queries on a checked-out tree return plain references, so an I/O error or a damaged node met
/// halfway through one **panics**. Every node is checksummed as it is read;
/// [`verify`](ProllyStore::verify) recomputes all Merkle hashes ahead of time and reports errors as
/// values. Nodes once read stay in memory until the tree is dropped; check it out again to start
/// fresh.
///
/// # Example
/// ```
/// use mouklib::prolly::{ProllyStore, ProllyTree};
///
/// let path = std::env::temp_dir().join(format!("mouklib-doc-{}.prolly", std::process::id()));
/// let mut store = ProllyStore::open(&path)?;
/// let mut tree = ProllyTree::from_sorted((0..10_000u32).map(|i| (i.to_be_bytes(), i as u64)), 4);
/// let first = store.commit("monday", &tree)?;
/// tree.insert(&77u32.to_be_bytes(), 0);
/// let second = store.commit("tuesday", &tree)?;
/// assert!(second.bytes * 20 < first.bytes);
/// drop(store);
///
/// let store = ProllyStore::<u64>::open(&path)?;
/// let (monday, tuesday) = (store.checkout("monday")?.unwrap(), store.checkout("tuesday")?.unwrap());
/// assert_eq!(monday.get(&77u32.to_be_bytes()), Some(&77));
/// assert_eq!(monday.diff(&tuesday).len(), 1);
/// # drop(store);
/// # std::fs::remove_file(&path)?;
/// # std::fs::remove_file(path.with_extension("prolly.lock"))?;
/// # Ok::<(), std::io::Error>(())
/// ```
pub struct ProllyStore<V> {
    path: PathBuf,
    shared: Arc<Shared>,
    /// Held for as long as the store is open. A file of its own, because `compact` replaces the
    /// data file.
    _lock: File,
    current: Superblock,
    /// The tree committed last, unless that was a bulk load. The next commit most likely edits it
    /// and can then compare in memory.
    last: Option<Arc<ProllyNode<V>>>,
    rolled_back: bool,
    /// A write failed, so what the file holds past the last commit is unknown.
    broken: bool,
    _values: PhantomData<fn() -> V>,
}

impl<V> std::fmt::Debug for ProllyStore<V> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProllyStore")
            .field("path", &self.path)
            .field("commits", &self.current.txid)
            .field("bytes", &self.current.end)
            .finish()
    }
}

/// The catalog maps a version name to its fanout mask and root.
type Catalog = ProllyTree<Vec<u8>>;

fn catalog_value<V: ProllyValue>(tree: &ProllyTree<V>, root: Option<Pointer>) -> Vec<u8> {
    let mut v = tree.fanout_mask.to_le_bytes().to_vec();
    v.extend(root.map_or([0; POINTER], Pointer::to_bytes));
    v
}

fn parse_catalog_value(v: &[u8]) -> io::Result<(u64, Option<Pointer>)> {
    let (mask, root) = v
        .split_first_chunk::<8>()
        .ok_or_else(|| corrupt("malformed catalog"))?;
    let root = root.try_into().map_err(|_| corrupt("malformed catalog"))?;
    Ok((u64::from_le_bytes(*mask), Pointer::from_bytes(root)))
}

/// Bind the lock and every later rename to the same absolute target. A new store
/// has no file to canonicalize yet, but its parent must already exist.
fn store_path(path: &Path) -> io::Result<PathBuf> {
    let path = std::path::absolute(path)?;
    match path.symlink_metadata() {
        Ok(_) => path.canonicalize(), // Also reject dangling links instead of replacing them.
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            let (Some(parent), Some(name)) = (path.parent(), path.file_name()) else {
                return Err(e);
            };
            Ok(parent.canonicalize()?.join(name))
        }
        Err(e) => Err(e),
    }
}

impl<V: ProllyStored> ProllyStore<V> {
    /// Open the store at `path`, creating it if there is no such file.
    ///
    /// A store has one writer. Opening it again fails with [`io::ErrorKind::WouldBlock`],
    /// even from another process. Symbolic links are resolved at open time and the lock
    /// file sits beside the resolved target with `.lock` appended. Dangling links are rejected.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let path = store_path(path.as_ref())?;
        let mut lock_path = path.clone().into_os_string();
        lock_path.push(".lock");
        let lock = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(lock_path)?;
        lock.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => {
                io::Error::new(io::ErrorKind::WouldBlock, "ProllyStore is already open")
            }
            TryLockError::Error(e) => e,
        })?;
        if !path.try_exists()? {
            let empty = Superblock {
                tag: V::TAG,
                txid: 0,
                end: DATA_START,
                tail: 0,
                tail_sum: hash_bytes_seeded(&[], SEED),
                catalog: None,
                latest: None,
            };
            write_atomic(&path, |w| {
                let mut head = [0; DATA_START as usize];
                head[..SUPERBLOCK].copy_from_slice(&empty.to_bytes());
                w.write_all(&head)
            })?;
        }
        let shared = Shared::new(File::options().read(true).write(true).open(&path)?);
        let (current, rolled_back) = Self::recover(&shared)?;
        if current.tag != V::TAG {
            return Err(corrupt("the file holds values of another type"));
        }
        let _values = PhantomData;
        Ok(Self {
            path,
            shared,
            _lock: lock,
            current,
            last: None,
            rolled_back,
            broken: false,
            _values,
        })
    }

    /// The newest superblock that is intact and complete, and whether a newer one was rejected.
    fn recover(shared: &Shared) -> io::Result<(Superblock, bool)> {
        let mut found = Vec::new();
        let mut damaged = false;
        for slot in 0..2 {
            let mut b = [0; SUPERBLOCK];
            shared
                .read_at(&mut b, slot * SLOT)
                .map_err(|_| corrupt("not a store"))?;
            match Superblock::from_bytes(&b) {
                Some((FORMAT, s)) => found.push(s),
                Some(_) => return Err(corrupt("unsupported format version")),
                // Slot B is blank until the first commit.
                None => damaged |= b != [0; SUPERBLOCK],
            }
        }
        found.sort_by_key(|s| core::cmp::Reverse(s.txid));
        let at = found.iter().position(|s| s.is_complete(shared));
        let at = at.ok_or_else(|| corrupt("not a store, or damaged beyond recovery"))?;
        Ok((found[at], damaged || at > 0))
    }

    /// `true` if opening found an unfinished or damaged commit and went back to the one before it.
    /// Expected after a crash during [`commit`](Self::commit), which then never returned `Ok`.
    pub fn rolled_back(&self) -> bool {
        self.rolled_back
    }

    /// Size of the file in bytes.
    pub fn file_len(&self) -> u64 {
        self.current.end
    }

    fn catalog(&self) -> Catalog {
        Catalog {
            root: self.current.catalog.map(|p| p.node(self.shared.clone())),
            ..Catalog::new()
        }
    }

    fn tree(&self, fanout_mask: u64, root: Option<Pointer>) -> ProllyTree<V> {
        let root = root.map(|p| p.node(self.shared.clone()));
        ProllyTree { root, fanout_mask }
    }

    /// Visit the entries of the catalog in name order, without panicking on damage.
    fn for_each_version(
        &self,
        mut f: impl FnMut(&[u8], &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        fn walk(
            node: &ProllyNode<Vec<u8>>,
            f: &mut impl FnMut(&[u8], &[u8]) -> io::Result<()>,
        ) -> io::Result<()> {
            match node.try_kind()? {
                NodeKind::Leaf(es) => es.iter().try_for_each(|e| f(&e.key, &e.value)),
                NodeKind::Internal(cs) => cs.iter().try_for_each(|c| walk(&c.child, f)),
            }
        }
        self.catalog()
            .root
            .map_or(Ok(()), |root| walk(&root, &mut f))
    }

    /// Reads the path to `name` first, so that errors surface here and not as a panic. That path
    /// is also all that inserting `name` looks at.
    fn lookup(&self, catalog: &Catalog, name: &str) -> io::Result<Option<(u64, Option<Pointer>)>> {
        let Some(root) = &catalog.root else {
            return Ok(None);
        };
        preload(root, name.as_bytes(), false)?;
        catalog
            .get(name.as_bytes())
            .map(|v| parse_catalog_value(v))
            .transpose()
    }

    /// Every version, in name order.
    pub fn versions(&self) -> io::Result<Vec<Version>> {
        let mut out = Vec::new();
        self.for_each_version(|name, v| {
            let name =
                String::from_utf8(name.to_vec()).map_err(|_| corrupt("malformed catalog"))?;
            let root = parse_catalog_value(v)?.1;
            out.push(Version {
                name,
                root_hash: root.map_or(ProllyTree::<V>::EMPTY_HASH, |p| p.hash),
                len: root.map_or(0, |p| p.count as usize),
            });
            Ok(())
        })?;
        Ok(out)
    }

    /// The version called `name`, or `None` if there is none. Nodes are read when first used.
    ///
    /// The tree is independent of the store: it stays valid after further commits, after
    /// [`compact`](Self::compact), and after the store is dropped.
    pub fn checkout(&self, name: &str) -> io::Result<Option<ProllyTree<V>>> {
        let found = self.lookup(&self.catalog(), name)?;
        Ok(found.map(|(mask, root)| self.tree(mask, root)))
    }

    /// Store `tree` as version `name`, replacing any version of that name. When this returns `Ok`,
    /// the version is on disk.
    ///
    /// On an error the store keeps its last committed state. If the error came from the final write or
    /// sync, further writes are refused until the store is opened again.
    pub fn commit(&mut self, name: &str, tree: &ProllyTree<V>) -> io::Result<Commit> {
        self.commit_all([(name, tree)])
    }

    /// Store several versions in one atomic commit, which costs no more `fsync`s than a single one.
    /// If a name repeats, the last tree wins.
    pub fn commit_all<'a>(
        &mut self,
        versions: impl IntoIterator<Item = (&'a str, &'a ProllyTree<V>)>,
    ) -> io::Result<Commit>
    where
        V: 'a,
    {
        self.writable()?;
        let shared = self.shared.clone();
        let mut catalog = self.catalog();
        let mut out = Appender::new(&shared, self.current.end);
        let mut latest = self.current.latest;
        let mut last = None;
        // Nodes written by this commit. They count as stored once it succeeds.
        let mut fresh = Fresh {
            at: HashMap::new(),
            nodes: Vec::new(),
        };
        for (name, tree) in versions {
            // The bases may be trees of this very commit, which are read back like any other.
            out.flush()?;
            let previous = self.lookup(&catalog, name)?.and_then(|v| v.1);
            let mut bases: Vec<_> = [previous, latest].into_iter().flatten().collect();
            bases.dedup();
            let bases: Vec<_> = bases
                .into_iter()
                .map(|p| Base {
                    memory: self.last.clone().filter(|last| last.hash == p.hash),
                    disk: p.node(shared.clone()),
                })
                .collect();
            let root = match &tree.root {
                Some(root) => {
                    root.try_kind()?;
                    Some(append(root, root.max_key(), &bases, &mut fresh, &mut out)?)
                }
                None => None,
            };
            catalog.insert(name.as_bytes(), catalog_value(tree, root));
            latest = root;
            last = tree.root.clone();
        }
        let commit = self.publish(&catalog, latest, out)?;
        for (node, extent) in fresh.nodes {
            let file = shared.clone();
            // Fails if the node also belongs to another store, whose copy then stays the known one.
            let _ = node.source.set(Source { file, extent });
        }
        self.last = last.filter(|_| commit.bytes <= ONE_SYNC_MAX);
        Ok(commit)
    }

    /// Forget version `name`. Returns whether it existed. Its space is reclaimed by
    /// [`compact`](Self::compact).
    pub fn delete(&mut self, name: &str) -> io::Result<bool> {
        self.writable()?;
        let mut catalog = self.catalog();
        if self.lookup(&catalog, name)?.is_none() {
            return Ok(false);
        }
        catalog
            .root
            .as_ref()
            .map_or(Ok(()), |root| preload(root, name.as_bytes(), true))?;
        catalog.remove(name.as_bytes());
        let shared = self.shared.clone();
        let out = Appender::new(&shared, self.current.end);
        self.publish(&catalog, self.current.latest, out)?;
        Ok(true)
    }

    fn writable(&self) -> io::Result<()> {
        if self.broken {
            return Err(io::Error::other(
                "ProllyStore: an earlier write failed; open it again",
            ));
        }
        Ok(())
    }

    /// Append the new catalog nodes, then switch to a superblock that points at them.
    fn publish(
        &mut self,
        catalog: &Catalog,
        latest: Option<Pointer>,
        mut out: Appender<'_>,
    ) -> io::Result<Commit> {
        // Until the end of this function the file may hold anything past the last commit. Failed
        // syncs in particular must not be retried: the kernel may have dropped the dirty pages.
        self.broken = true;
        let mut fresh = Fresh {
            at: HashMap::new(),
            nodes: Vec::new(),
        };
        let root = match &catalog.root {
            Some(root) => Some(append(root, root.max_key(), &[], &mut fresh, &mut out)?),
            None => None,
        };
        let (nodes, end) = (out.nodes, out.end());
        let bytes = end - self.current.end;
        // More than one flush happens when several versions are committed together.
        let (tail, tail_sum) = out.finish()?;
        let next = Superblock {
            tag: V::TAG,
            txid: self.current.txid + 1,
            end,
            tail,
            tail_sum,
            catalog: root,
            latest,
        };
        self.shared
            .write_at(&next.to_bytes(), next.txid % 2 * SLOT)?;
        self.shared.file.sync_data()?;
        self.current = next;
        self.broken = false;
        Ok(Commit { nodes, bytes })
    }

    /// Read every node of every version and recompute its Merkle hash. Returns the number of
    /// distinct nodes, or the first problem found.
    pub fn verify(&self) -> io::Result<usize> {
        let mut seen = HashMap::new();
        if let Some(p) = self.current.catalog {
            check::<Vec<u8>>(&self.shared, p, &mut seen)?;
        }
        let nodes = seen.len();
        let mut seen = HashMap::new();
        self.for_each_version(|_, v| match parse_catalog_value(v)?.1 {
            Some(p) => check::<V>(&self.shared, p, &mut seen),
            None => Ok(()),
        })?;
        Ok(nodes + seen.len())
    }

    /// Rewrite the file with only the nodes that some version uses, each stored once. Returns the
    /// number of bytes saved.
    ///
    /// The new file is written beside the old one and replaces it atomically, so a crash leaves one
    /// or the other. Trees checked out earlier keep reading the old file, whose space is freed when
    /// the last of them is dropped. Needs about 60 bytes of memory per live node.
    pub fn compact(&mut self) -> io::Result<u64> {
        self.writable()?;
        let (tmp, file) = create_temp(&self.path)?;
        let result = self
            .compact_into(Shared::new(file))
            .and_then(|(shared, next)| {
                std::fs::rename(&tmp, &self.path)?;
                // From here on the new file is the store, even if its name is not durable yet.
                let saved = self.current.end.saturating_sub(next.end);
                (self.shared, self.current) = (shared, next);
                // Its nodes refer to the old file, and would keep that from being freed.
                self.last = None;
                self.broken = true;
                sync_parent(&self.path)?;
                self.broken = false;
                Ok(saved)
            });
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        result
    }

    fn compact_into(&self, shared: Arc<Shared>) -> io::Result<(Arc<Shared>, Superblock)> {
        // Reserve both full slots even when there are no nodes to write after them.
        shared.file.set_len(DATA_START)?;
        let mut out = Appender::new(&shared, DATA_START);
        let mut moved = HashMap::new();
        let mut entries = Vec::new();
        self.for_each_version(|name, v| {
            let (mask, root) = parse_catalog_value(v)?;
            let root = root
                .map(|p| relocate::<V>(&self.shared, p, &mut moved, &mut out))
                .transpose()?;
            let tree = ProllyTree::<V> {
                root: None,
                fanout_mask: mask,
            };
            entries.push((name.to_vec(), catalog_value(&tree, root)));
            Ok(())
        })?;
        let catalog = Catalog::from_sorted(entries, 4);
        let mut fresh = Fresh {
            at: HashMap::new(),
            nodes: Vec::new(),
        };
        let root = match &catalog.root {
            Some(root) => Some(append(root, root.max_key(), &[], &mut fresh, &mut out)?),
            None => None,
        };
        let next = Superblock {
            end: out.end(),
            tail: 0,
            tail_sum: hash_bytes_seeded(&[], SEED),
            catalog: root,
            latest: self
                .current
                .latest
                .and_then(|p| moved.get(&p.hash).copied()),
            txid: self.current.txid + 1,
            tag: V::TAG,
        };
        out.flush()?;
        // Both slots, so that later damage to one is still recoverable.
        for slot in 0..2 {
            let txid = next.txid - (slot != next.txid % 2) as u64;
            shared.write_at(&Superblock { txid, ..next }.to_bytes(), slot * SLOT)?;
        }
        shared.file.sync_all()?;
        Ok((shared, next))
    }
}

/// Nodes appended by the current commit, by hash.
struct Fresh<V> {
    at: HashMap<[u8; 32], Pointer>,
    nodes: Vec<(Arc<ProllyNode<V>>, Extent)>,
}

/// A stored tree that may share nodes with the one being committed.
struct Base<V> {
    /// The same tree in memory. Not all of its nodes need to know where they are stored.
    memory: Option<Arc<ProllyNode<V>>>,
    disk: Arc<ProllyNode<V>>,
}

/// The node that covers `key` on `level` of the tree under `root`.
fn find<'a, V>(
    root: &'a Arc<ProllyNode<V>>,
    level: u32,
    key: &[u8],
) -> io::Result<Option<&'a Arc<ProllyNode<V>>>> {
    let mut node = root;
    while node.level > level {
        let NodeKind::Internal(children) = node.try_kind()? else {
            return Err(corrupt("malformed node"));
        };
        let i = children.partition_point(|c| c.max_key.as_ref() < key);
        match children.get(i) {
            Some(c) => node = &c.child,
            None => return Ok(None),
        }
    }
    Ok((node.level == level).then_some(node))
}

/// Store the subtree under `node`, whose largest key is `max_key`, except for what the file already
/// has.
fn append<V: ProllyStored>(
    node: &Arc<ProllyNode<V>>,
    max_key: &[u8],
    bases: &[Base<V>],
    fresh: &mut Fresh<V>,
    out: &mut Appender<'_>,
) -> io::Result<Pointer> {
    if let Some(p) = out
        .shared
        .stored(node)
        .or_else(|| fresh.at.get(&node.hash).copied())
    {
        return Ok(p);
    }
    // Chunk boundaries depend on keys alone, so an equal node can only be at the same place.
    for base in bases {
        for root in base.memory.iter().chain([&base.disk]) {
            match find(root, node.level, max_key)? {
                Some(old) if old.hash == node.hash => {
                    if let Some(p) = out.shared.stored(old) {
                        return Ok(p);
                    }
                }
                // The copy in memory and the one on disk are the same tree.
                _ => break,
            }
        }
    }
    let kind = node.try_kind()?;
    let mut children = Vec::new();
    if let NodeKind::Internal(cs) = kind {
        for c in cs {
            children.push(append(&c.child, &c.max_key, bases, fresh, out)?);
        }
    }
    let mut next = children.into_iter();
    let at = out.push(&node.hash, kind, |_| {
        next.next().expect("one pointer per child")
    })?;
    let p = Pointer {
        hash: node.hash,
        level: node.level,
        count: node.count as u64,
        at,
    };
    fresh.at.insert(node.hash, p);
    fresh.nodes.push((node.clone(), at));
    Ok(p)
}

/// Read the path to `key`. With `neighbors`, also read the facing edges of the subtrees on either
/// side of it, which [`ProllyTree::remove`] may join to the path.
fn preload<V>(root: &ProllyNode<V>, key: &[u8], neighbors: bool) -> io::Result<()> {
    fn edge<V>(mut node: &ProllyNode<V>, right: bool) -> io::Result<()> {
        while let NodeKind::Internal(cs) = node.try_kind()? {
            node = &cs[if right { cs.len() - 1 } else { 0 }].child;
        }
        Ok(())
    }
    let mut node = root;
    while let NodeKind::Internal(cs) = node.try_kind()? {
        let i = cs
            .partition_point(|c| c.max_key.as_ref() < key)
            .min(cs.len() - 1);
        if neighbors {
            if i > 0 {
                edge(&cs[i - 1].child, true)?;
            }
            cs.get(i + 1).map_or(Ok(()), |c| edge(&c.child, false))?;
        }
        node = &cs[i].child;
    }
    Ok(())
}

/// Copy a stored subtree into another file, each distinct node once.
fn relocate<V: ProllyStored>(
    from: &Arc<Shared>,
    p: Pointer,
    moved: &mut HashMap<[u8; 32], Pointer>,
    out: &mut Appender<'_>,
) -> io::Result<Pointer> {
    if let Some(&p) = moved.get(&p.hash) {
        return Ok(p);
    }
    let kind = from.read_node::<V>(p)?;
    if let NodeKind::Internal(cs) = &kind {
        for c in cs {
            let child = from
                .stored(&c.child)
                .ok_or_else(|| corrupt("malformed node"))?;
            relocate::<V>(from, child, moved, out)?;
        }
    }
    let at = out.push(&p.hash, &kind, |c| moved[&c.hash])?;
    let q = Pointer { at, ..p };
    moved.insert(p.hash, q);
    Ok(q)
}

/// Recompute the hashes of a stored subtree.
fn check<V: ProllyStored>(
    shared: &Arc<Shared>,
    p: Pointer,
    seen: &mut HashMap<[u8; 32], u64>,
) -> io::Result<()> {
    if let Some(&count) = seen.get(&p.hash) {
        return if count == p.count {
            Ok(())
        } else {
            Err(corrupt("wrong key count"))
        };
    }
    let node = match shared.read_node::<V>(p)? {
        NodeKind::Leaf(entries) => ProllyNode::new_leaf(entries),
        NodeKind::Internal(children) => {
            for c in &children {
                let child = shared
                    .stored(&c.child)
                    .ok_or_else(|| corrupt("malformed node"))?;
                check::<V>(shared, child, seen)?;
            }
            ProllyNode::new_internal(p.level, children)
        }
    };
    if node.hash != p.hash {
        return Err(corrupt("node does not match its Merkle hash"));
    }
    if node.count as u64 != p.count {
        return Err(corrupt("wrong key count"));
    }
    seen.insert(p.hash, p.count);
    Ok(())
}

#[cfg(test)]
mod tests;
