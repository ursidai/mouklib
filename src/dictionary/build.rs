use super::LoudsDictionary;
use crate::elias_fano::EliasFano;
use crate::hybrid::HybridBitVec;
use std::collections::VecDeque;

// A pending node owns a contiguous range of sorted keys. Skip the
// bytes consumed by its ancestors, even if some edges span many bytes.
struct Node {
    start: usize,
    end: usize,
    used: usize,
}

#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    len: usize,
}

impl Bits {
    fn push(&mut self, bit: bool) {
        if self.len.is_multiple_of(64) {
            self.words.push(0);
        }
        self.words[self.len / 64] |= u64::from(bit) << (self.len % 64);
        self.len += 1;
    }

    fn finish(self) -> HybridBitVec {
        HybridBitVec::from_words(&self.words, self.len)
    }
}

impl LoudsDictionary {
    /// Build from arbitrary byte strings. Equal keys share an ID. IDs start at
    /// zero in bytewise lexicographic order, independently of the input order.
    ///
    /// # Panics
    /// If there are more than `u32::MAX` distinct keys.
    pub fn from_keys<K: AsRef<[u8]>>(keys: &[K]) -> Self {
        let mut sorted: Vec<_> = keys.iter().map(AsRef::as_ref).collect();
        sorted.sort_unstable();
        sorted.dedup();
        Self::build(&sorted)
    }

    /// Build a dictionary and encode each input row as its sorted ID. Keeps
    /// duplicate rows and their original order. This avoids looking up each
    /// row in the finished trie.
    ///
    /// ```
    /// use mouklib::dictionary::LoudsDictionary;
    /// use mouklib::wavelet::TimeSeriesU32;
    ///
    /// let (paths, ids) = LoudsDictionary::encode(&["img/b", "doc", "img/a", "img/b"]);
    /// assert_eq!(ids, [2, 0, 1, 2]);
    /// let events = TimeSeriesU32::from_sorted(&[10, 11, 12, 12], &ids);
    /// assert_eq!(events.count(11..=12, paths.prefix_range(b"img/")), 2);
    /// ```
    ///
    /// # Panics
    /// If there are more than `u32::MAX` distinct keys.
    pub fn encode<K: AsRef<[u8]>>(keys: &[K]) -> (Self, Vec<u32>) {
        let mut order: Vec<_> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| (k.as_ref(), i))
            .collect();
        order.sort_unstable_by_key(|&(key, _)| key);
        let mut sorted = Vec::new();
        let mut ids = vec![0; keys.len()];
        for (key, row) in order {
            if sorted.last() != Some(&key) {
                sorted.push(key);
            }
            ids[row] = u32::try_from(sorted.len()).expect("too many distinct keys") - 1;
        }
        (Self::build(&sorted), ids)
    }

    fn build(sorted: &[&[u8]]) -> Self {
        let n = sorted.len();
        let len = u32::try_from(n).expect("too many distinct keys");
        let mut breaks = Bits::default();
        let mut offsets = Vec::new();
        let mut nodes = 0u32;
        let mut degrees = Bits::default();
        let mut terminals = Bits::default();
        let mut heads = Vec::with_capacity(n);
        let mut tails = Vec::new();
        let mut ends = vec![0u64];
        let mut queue = VecDeque::from([Node {
            start: 0,
            end: n,
            used: 0,
        }]);

        while let Some(Node { start, end, used }) = queue.pop_front() {
            // Sibling leaves have consecutive IDs. A single offset
            // describes the whole run, even across a wrapping subtraction.
            let offset = (start as u32).wrapping_sub(nodes);
            let changed = offsets.last() != Some(&offset);
            breaks.push(changed);
            if changed {
                offsets.push(offset);
            }
            nodes = nodes.wrapping_add(1);
            let terminal = start < end && sorted[start].len() == used;
            terminals.push(terminal);
            let mut i = start + usize::from(terminal);
            while i < end {
                let first = sorted[i];
                let head = first[used];
                let mut j = i + 1;
                while j < end && sorted[j][used] == head {
                    j += 1;
                }
                // The two extremes determine the entire group's common
                // prefix. Never compress through a key that ends here.
                let last = sorted[j - 1];
                let next = if j == i + 1 {
                    first.len()
                } else {
                    let mut next = used + 1;
                    while next < first.len().min(last.len()) && first[next] == last[next] {
                        next += 1;
                    }
                    next
                };
                degrees.push(true);
                heads.push(head);
                tails.extend_from_slice(&first[used + 1..next]);
                ends.push(tails.len() as u64);
                queue.push_back(Node {
                    start: i,
                    end: j,
                    used: next,
                });
                i = j;
            }
            degrees.push(false);
        }

        Self {
            len,
            degrees: degrees.finish(),
            terminals: terminals.finish(),
            heads: heads.into(),
            tails: tails.into(),
            ends: EliasFano::from_sorted(&ends),
            breaks: breaks.finish(),
            offsets: offsets.into(),
        }
    }
}
