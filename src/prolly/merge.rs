//! Three-way merge as one walk over all three trees.
//!
//! The cursors of base, ours and theirs always stand behind the same key. If two of them stand
//! before subtrees with equal hashes, the merged tree has whatever the third holds up to the end
//! of these subtrees, because at most one side changed anything there. Whole nodes are taken over
//! from it, without a look inside. Only where all three differ does the walk go down a level, and
//! only within a leaf that both sides changed does it compare keys. So the cost follows the overlap
//! of the changes and not their number.

use std::sync::Arc;

use super::{
    DiffCursor, InternalEntry, LeafEntry, MergeConflict, NodeKind, ProllyNode, ProllyTree,
    ProllyValue, is_chunk_boundary,
};

/// Builds the canonical tree from entries and whole subtrees in ascending key order.
struct Builder<V> {
    fanout_mask: u64,
    /// The unfinished last node of each level: a leaf, and above it the children at level `i`.
    leaf: Vec<LeafEntry<V>>,
    nodes: Vec<Vec<InternalEntry<V>>>,
}

impl<V: ProllyValue> Builder<V> {
    fn entry(&mut self, entry: LeafEntry<V>) {
        let ends = is_chunk_boundary(&entry.key, 0, self.fanout_mask);
        self.leaf.push(entry);
        if ends {
            let leaf = ProllyNode::new_leaf(core::mem::take(&mut self.leaf));
            self.subtree(InternalEntry::new(leaf));
        }
    }

    /// Whether a node of this level would start where the tree built so far ends.
    fn fits(&self, level: u32) -> bool {
        self.leaf.is_empty() && self.nodes.iter().take(level as usize).all(Vec::is_empty)
    }

    /// Add a subtree that [fits](Self::fits). All nodes on its right edge must end at a boundary,
    /// unless nothing follows.
    fn subtree(&mut self, mut entry: InternalEntry<V>) {
        loop {
            let level = entry.child.level as usize;
            if self.nodes.len() <= level {
                self.nodes.resize_with(level + 1, Vec::new);
            }
            let ends = is_chunk_boundary(&entry.max_key, level as u32 + 1, self.fanout_mask);
            self.nodes[level].push(entry);
            if !ends {
                return;
            }
            let children = core::mem::take(&mut self.nodes[level]);
            entry = InternalEntry::new(ProllyNode::new_internal(level as u32 + 1, children));
        }
    }

    fn finish(mut self) -> Option<Arc<ProllyNode<V>>> {
        let mut last = (!self.leaf.is_empty()).then(|| ProllyNode::new_leaf(self.leaf));
        for level in 0..self.nodes.len() {
            let mut children = core::mem::take(&mut self.nodes[level]);
            children.extend(last.map(InternalEntry::new));
            let top = self.nodes[level..].iter().all(Vec::is_empty);
            last = match children.len() {
                0 => None,
                1 if top => children.pop().map(|c| c.child),
                _ => Some(ProllyNode::new_internal(level as u32 + 1, children)),
            };
        }
        // The root is the lowest node that holds everything.
        let mut root = last?;
        while let NodeKind::Internal(children) = root.kind()
            && let [only] = &children[..]
        {
            root = only.child.clone();
        }
        Some(root)
    }
}

impl<'a, V: ProllyValue> DiffCursor<'a, V> {
    fn of(tree: &'a ProllyTree<V>) -> Self {
        tree.root
            .as_deref()
            .map_or(Self { stack: Vec::new() }, Self::new)
    }

    /// Whether nothing has been taken from the current subtree yet. True at the end.
    fn at_start(&self) -> bool {
        !self.is_at_leaf_entry() || self.stack.last().is_some_and(|top| top.idx == 0)
    }

    /// Skip the current subtree and return its largest key.
    fn skip(&mut self) -> Option<&'a [u8]> {
        let end = match self.stack.last()?.kind {
            NodeKind::Internal(children) => &children[self.stack.last()?.idx].max_key,
            NodeKind::Leaf(entries) => &entries.last()?.key,
        };
        if self.is_at_leaf_entry() {
            self.skip_leaf_node()
        } else {
            self.advance()
        }
        Some(end)
    }

    /// The current subtree as its parent refers to it.
    fn subtree(&self) -> Option<&'a InternalEntry<V>> {
        let frames = match self.stack.last()?.kind {
            NodeKind::Leaf(_) => self.stack.split_last()?.1,
            NodeKind::Internal(_) => &self.stack[..],
        };
        let parent = frames.last()?;
        let NodeKind::Internal(children) = parent.kind else {
            return None;
        };
        Some(&children[parent.idx])
    }

    /// Whether the current subtree is the last one in the tree.
    fn is_last(&self) -> bool {
        let mut frames = &self.stack[..];
        if self.is_at_leaf_entry() {
            frames = &frames[..frames.len() - 1];
        }
        frames.iter().all(|f| match f.kind {
            NodeKind::Internal(children) => f.idx + 1 == children.len(),
            NodeKind::Leaf(_) => true,
        })
    }

    /// Move everything up to and including the key `end` to `out`, or all if there is none.
    /// Without `share`, nodes are not taken over.
    fn copy_to(&mut self, end: Option<&[u8]>, share: bool, out: &mut Builder<V>) {
        while !self.is_done() {
            if share
                && self.at_start()
                && let Some(entry) = self.subtree()
                && out.fits(entry.child.level)
                && end.is_none_or(|end| *entry.max_key <= *end && !self.is_last())
            {
                out.subtree(entry.clone());
                let last = self.skip();
                if last == end {
                    return;
                }
            } else if let Some(entry) = self.current_leaf_entry() {
                if end.is_some_and(|end| *entry.key > *end) {
                    return;
                }
                out.entry(entry.clone());
                self.advance();
                if end.is_some_and(|end| *entry.key == *end) {
                    return;
                }
            } else {
                self.descend();
            }
        }
    }
}

/// Skip the current subtree of two cursors, which are equal or both missing. Returns up to which key
/// they agree, or `None` if they do to the end.
fn skip_both<'a, V: ProllyValue>(
    x: &mut DiffCursor<'a, V>,
    y: &mut DiffCursor<'a, V>,
) -> Option<&'a [u8]> {
    let end = x.skip();
    y.skip();
    end.filter(|_| !(x.is_done() && y.is_done()))
}

/// Merge `ours` and `theirs`. If both changed a key and differ, `resolve` decides.
pub(super) fn merge<V: ProllyValue>(
    base: &ProllyTree<V>,
    ours: &ProllyTree<V>,
    theirs: &ProllyTree<V>,
    mut resolve: impl FnMut(MergeConflict<V>) -> Option<V>,
) -> ProllyTree<V> {
    let fanout_mask = ours.fanout_mask;
    let share = theirs.fanout_mask == fanout_mask;
    let [b, o, t] = [base, ours, theirs].map(ProllyTree::root_hash);
    if b == t || o == t {
        return ours.branch();
    }
    if b == o && share {
        return theirs.branch();
    }

    let mut out = Builder {
        fanout_mask,
        leaf: Vec::new(),
        nodes: Vec::new(),
    };
    let [mut b, mut o, mut t] = [base, ours, theirs].map(DiffCursor::of);
    while !(o.is_done() && t.is_done()) {
        let same = |x: &DiffCursor<'_, V>, y: &DiffCursor<'_, V>| {
            x.at_start() && y.at_start() && x.current_hash() == y.current_hash()
        };
        if same(&b, &t) {
            let end = skip_both(&mut b, &mut t);
            o.copy_to(end, true, &mut out);
            continue;
        }
        if same(&b, &o) {
            let end = skip_both(&mut b, &mut o);
            t.copy_to(end, share, &mut out);
            continue;
        }

        // Bring the cursors to the same level, and all of them down one if they are.
        let level = |c: &DiffCursor<'_, V>| match c.stack.last()?.kind {
            NodeKind::Internal(_) => c.current_node().map(|n| n.level),
            NodeKind::Leaf(_) => None,
        };
        if let Some(top) = [&b, &o, &t].into_iter().filter_map(level).max() {
            for c in [&mut b, &mut o, &mut t] {
                if level(c) == Some(top) {
                    c.descend();
                }
            }
            continue;
        }

        // All stand before a key, or at the end.
        let next = [&b, &o, &t].map(DiffCursor::current_leaf_entry);
        let key = &next
            .iter()
            .flatten()
            .map(|e| &e.key)
            .min_by(|x, y| x[..].cmp(&y[..]));
        let key = key.expect("ours or theirs has a key");
        let [vb, vo, vt] = next.map(|e| e.filter(|e| *e.key == **key).map(|e| &e.value));
        for (c, v) in [(&mut b, vb), (&mut o, vo), (&mut t, vt)] {
            if v.is_some() {
                c.advance();
            }
        }
        let value = if vo == vt || vb == vt {
            vo.cloned()
        } else if vb == vo {
            vt.cloned()
        } else {
            let [base, ours, theirs] = [vb, vo, vt].map(|v| v.cloned());
            resolve(MergeConflict {
                key: key.to_vec(),
                base,
                ours,
                theirs,
            })
        };
        if let Some(value) = value {
            out.entry(LeafEntry {
                key: key.clone(),
                value,
            });
        }
    }
    ProllyTree {
        root: out.finish(),
        fanout_mask,
    }
}
