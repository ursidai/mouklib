//! **Who sees whom in a crowd ([`Crowd`])**: for each of thousands of viewers among thousands of
//! moving points, the visible set with hysteresis, who came and who went, and a rate level by
//! closeness rank.
//!
//! **Provisional:** this module may change or go in any release, without a major version.
//!
//! # One Operation
//! [`Crowd::look`] takes a viewer, a [`Rule`] and what the viewer saw before (a [`Sight`]), and
//! does everything in one pass over all slots:
//! 1. **Measure everyone, in slot order.** Coordinates are 16-bit, so one `vpmaddwd` squares and
//!    adds two of them and 16 distances take seven instructions; 10,000 slots are 80 KB. The
//!    comparisons with the radii *are* the new bitmap, 512 slots to a cache line: nothing is
//!    scattered, and there is no index to build.
//! 2. **Rank only the nearest.** The same pass writes out the few that are closer than a bound
//!    remembered from the last look. If they turn out too few, the visible ones are measured again,
//!    so the bound decides the time and never the result.
//! 3. **Compare bitmaps** for who entered and left.
//!
//! An index of 16-point blocks along a Hilbert curve, each with its bounding box, replaces step 1
//! where it is faster: with a limit on the number visible, and when most are out of reach.
//!
//! # Exact and Reproducible
//! Positions are rounded to a lattice of 1/64, which moves each coordinate by at most 1/128 and a
//! distance by at most √3/64 (0.027). From there on all arithmetic is on integers. Every
//! instruction set, either way of searching, any number of threads and any order of looks give the
//! same bits; ties go to the lower slot.
//!
//! # Where It Shines
//! - **Dense crowds**, in which nearly every pair is in range and a grid saves nothing.
//! - **Many viewers:** a [`Sight`] is one bitmap and a short list, and memory traffic, not
//!   arithmetic, is what limits large crowds.
//!
//! # Where to Use What
//! | Need | Reach For |
//! |---|---|
//! | Visible sets, changes and levels for many viewers | [`Crowd::look`] |
//! | The `k` lowest of some keys, in order | [`lowest_sorted`] |
//! | What changed between two bitmaps | [`changes`] |
//! | Few points among very many (`n` ≫ 10,000), or boxes | [`crate::spatial`] |
//!
//! # Example
//! ```
//! use mouklib::crowd::{Crowd, Rule, Scratch, Sight};
//!
//! // Others appear within 8 and disappear beyond 11.
//! let rule = Rule::new(8.0, 11.0);
//! let (mut crowd, mut scratch) = (Crowd::new(), Scratch::new());
//! let mut sight = Sight::new(); // one per viewer
//!
//! crowd.rebuild(&[[0.0, 64.0, 0.0], [5.0, 64.0, 0.0], [10.0, 64.0, 0.0]], &[]);
//! let seen = crowd.look(0, &rule, &mut sight, &mut scratch);
//! assert_eq!((seen.entered, seen.left), (&[1][..], &[][..]));
//!
//! // Slot 1 walks to 10.0 and stays visible, although slot 2 at 10.0 never was.
//! crowd.rebuild(&[[0.0, 64.0, 0.0], [10.0, 64.0, 0.0], [10.0, 64.0, 0.0]], &[]);
//! let seen = crowd.look(0, &rule, &mut sight, &mut scratch);
//! assert!(seen.entered.is_empty() && seen.left.is_empty());
//! assert_eq!(sight.near(), [1]);
//!
//! // Whose turn is it, if level 0 fires for all slots and the others for none?
//! let fires: [&[u64]; 6] = [&[!0], &[], &[], &[], &[], &[]];
//! assert_eq!(sight.due(&fires, &mut scratch)[0], 1 << 1);
//! ```

mod curve;
mod kernels;

#[doc(hidden)]
pub use kernels::Isa;
use kernels::{Bounds, Cpu, Eye, FEW, Flat};

/// Points per SIMD step.
const LANES: usize = 16;
/// Slots per [`Line`].
const LINE: usize = 512;

/// Steps of the position lattice per unit of length.
const STEPS: f64 = 64.0;
/// The largest radius of a [`Rule`].
pub const MAX_RADIUS: f64 = 256.0;
/// Longest side of a [`Block`]'s box in lattice steps.
const MAX_SIDE: u32 = 128 * 64;
/// Gaps between a viewer and a box are cut to this, so that their squares fit; it is beyond
/// every radius.
const FAR: u32 = 0x7fff;
/// Everyone lies within a box of this side: then a coordinate difference that wraps around in 16
/// bits comes out larger than any radius.
const MAX_FLAT: u32 = (1 << 16) - (MAX_RADIUS * STEPS) as u32;

const _: () = assert!(FAR as f64 > MAX_RADIUS * STEPS);
const _: () = assert!(MAX_RADIUS * STEPS + (MAX_SIDE as f64) < 32_768.0);

/// Most levels of a [`Rule`].
pub const MAX_LEVELS: u32 = 16;
/// Most slots of a [`Crowd`].
pub const MAX_SLOTS: usize = 1 << 16;
/// Ranks in level 0.
pub const FIRST_LEVEL: u32 = 8;

/// 512 slots, one bit each.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C, align(64))]
struct Line([u64; 8]);

fn words(lines: &[Line]) -> &[u64] {
    // SAFETY: a `Line` is `repr(C)` around eight `u64` and its alignment equals their size, so
    // `lines` is that many initialized `u64` without padding, borrowed for as long as the result.
    unsafe { core::slice::from_raw_parts(lines.as_ptr().cast(), lines.len() * 8) }
}

/// Coordinates of 16 points, modulo 2^16 lattice steps.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(64))]
struct Sixteen {
    xz: [[i16; 2]; LANES],
    /// `y`, and [`ABSENT`] for padding of a [`Block`], else 0.
    yw: [[i16; 2]; LANES],
}

/// A fourth coordinate that is beyond every radius.
const ABSENT: i16 = i16::MIN;

/// Up to 16 points that follow each other on the curve.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct Block {
    at: Sixteen,
    slot: [u32; LANES],
}

/// The bounding boxes of 16 blocks: per axis, lattice coordinates.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct Boxes {
    low: [[u32; LANES]; 3],
    high: [[u32; LANES]; 3],
}

impl Boxes {
    /// Farther than [`FAR`] from everywhere.
    const NOWHERE: Self = Self {
        low: [[u32::MAX; LANES]; 3],
        high: [[0; LANES]; 3],
    };
}

/// Whom a viewer sees, and how finely the nearest are told apart.
///
/// Someone else is visible if any of these holds:
/// - they are within `show`, and among the `nearest.0` nearest if there is a limit;
/// - they were visible after the last look, are within `keep`, and among the `nearest.1` nearest
///   if there is a limit;
/// - they are exempt (see [`Crowd::rebuild`]) and within `ordinary`.
///
/// Nearer means a smaller distance or, at equal distance, a lower slot. The limit counts everyone
/// else who is present, exempt or not. Radii are inclusive and cut to `0.0..=`[`MAX_RADIUS`]; NaN
/// counts as 0. A `keep` below `show`, or a `nearest.1` below `nearest.0`, counts as equal to it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    /// Radius in which others become visible.
    pub show: f64,
    /// Radius in which they stay visible.
    pub keep: f64,
    /// Radius in which exempt slots are visible.
    pub ordinary: f64,
    /// Ranks below which others become and stay visible, or `None` for no limit.
    pub nearest: Option<(u32, u32)>,
    /// Number of levels, `1..=`[`MAX_LEVELS`]. By rank among the visible, the nearest
    /// [`FIRST_LEVEL`] are at level 0, the next 8 at level 1, the next 16 at level 2 and so on;
    /// the last level takes all that are left.
    pub levels: u32,
}

impl Rule {
    /// No limit and six levels: 8, 8, 16, 32 and 64 others, and the rest. Exempt slots are visible
    /// within `keep`.
    #[must_use]
    pub const fn new(show: f64, keep: f64) -> Self {
        Self {
            show,
            keep,
            ordinary: keep,
            nearest: None,
            levels: 6,
        }
    }

    /// How many are told apart by rank: the size of all levels but the last.
    fn ranked(&self) -> usize {
        assert!(
            (1..=MAX_LEVELS).contains(&self.levels),
            "1 to {MAX_LEVELS} levels"
        );
        match self.levels {
            1 => 0,
            levels => (FIRST_LEVEL as usize) << (levels - 2),
        }
    }
}

/// The level of the visible slot of this rank, 0 being the nearest, if there are enough levels.
#[inline]
#[must_use]
pub const fn level_of_rank(rank: u32) -> u32 {
    u32::BITS - (rank / FIRST_LEVEL).leading_zeros()
}

/// The first squared lattice distance beyond `radius`.
fn beyond(radius: f64) -> u32 {
    let radius = if radius > 0.0 {
        radius.min(MAX_RADIUS)
    } else {
        0.0
    };
    ((radius * STEPS) * (radius * STEPS)) as u32 + 1
}

/// Everyone's positions at one moment, laid out for [`Crowd::look`]. See the [module docs](self).
///
/// Nothing in it depends on earlier contents, and looking does not change it: build it once and
/// share it between threads.
#[derive(Clone, Debug, Default)]
pub struct Crowd {
    slots: usize,
    /// Lattice coordinates by slot; unspecified for absent ones.
    at: Vec<[u32; 3]>,
    present: Vec<Line>,
    exempt: Vec<Line>,
    any_exempt: bool,
    /// Whether everyone lies within [`MAX_FLAT`], which `flat` needs.
    is_flat: bool,
    flat: Vec<[Sixteen; 32]>,
    blocks: Vec<Block>,
    boxes: Vec<Boxes>,
    places: Vec<(u64, u32)>,
    spare: Vec<(u64, u32)>,
}

/// `c` on the lattice, whose origin is at -2^25.
#[inline(always)]
fn lattice(c: f64) -> u32 {
    // The cast rounds down and saturates.
    (c * STEPS + (2_147_483_648.0 + 0.5)) as u32
}

impl Crowd {
    /// Nobody, without allocating.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of slots, present or not.
    #[inline]
    #[must_use]
    pub const fn slots(&self) -> usize {
        self.slots
    }

    /// Replaces everything: `positions[slot]` is where `slot` is, `x, y, z`.
    ///
    /// A slot with a coordinate that is not finite is absent: it sees nobody and nobody sees it.
    /// Coordinates are rounded to the nearest 1/64, and cut to ±2^25. The slots whose bit is set
    /// in `exempt` (bit `slot % 64` of word `slot / 64`; missing words are 0) are visible within
    /// [`Rule::ordinary`] whatever else holds.
    ///
    /// Allocates only when there are more slots, or more scattered ones, than ever before.
    ///
    /// # Panics
    /// If there are more than [`MAX_SLOTS`] positions.
    pub fn rebuild(&mut self, positions: &[[f64; 3]], exempt: &[u64]) {
        assert!(positions.len() <= MAX_SLOTS, "at most {MAX_SLOTS} slots");
        let lines = positions.len().div_ceil(LINE);
        self.slots = positions.len();
        self.present.clear();
        self.present.resize(lines, Line::default());
        self.exempt.clear();
        self.exempt.resize(lines, Line::default());
        self.flat.resize(lines, [Sixteen::default(); 32]);
        self.at.clear();
        self.at.extend(positions.iter().map(|p| p.map(lattice)));
        let (mut low, mut high) = ([u32::MAX; 3], [0; 3]);
        for (l, (positions, at)) in positions.chunks(LINE).zip(self.at.chunks(LINE)).enumerate() {
            for (s, (position, at)) in positions.iter().zip(at).enumerate() {
                let here = position.iter().all(|c| c.is_finite());
                self.present[l].0[s / 64] |= u64::from(here) << (s % 64);
                let sixteen = &mut self.flat[l][s / LANES];
                sixteen.xz[s % LANES] = [at[0] as i16, at[2] as i16];
                sixteen.yw[s % LANES] = [at[1] as i16, 0];
                if here {
                    for axis in 0..3 {
                        low[axis] = low[axis].min(at[axis]);
                        high[axis] = high[axis].max(at[axis]);
                    }
                }
            }
        }
        self.is_flat = (0..3).all(|axis| high[axis].saturating_sub(low[axis]) < MAX_FLAT);
        self.any_exempt = false;
        for (word, exempt) in exempt.iter().enumerate().take(lines * 8) {
            let exempt = exempt & self.present[word / 8].0[word % 8];
            self.exempt[word / 8].0[word % 8] = exempt;
            self.any_exempt |= exempt != 0;
        }
        self.lay_blocks(low, high);
    }

    /// Lays those present along a curve through the x-z plane and cuts it into blocks. `low` and
    /// `high` bound them.
    fn lay_blocks(&mut self, low: [u32; 3], high: [u32; 3]) {
        /// Points in one cell, a quarter of a unit wide, are not ordered.
        const CELL: u32 = 4;
        self.places.clear();
        self.blocks.clear();
        self.boxes.clear();
        let side = (high[0].saturating_sub(low[0])).max(high[2].saturating_sub(low[2]));
        let steps = curve::steps(side >> CELL);
        for (slot, at) in self.at.iter().enumerate() {
            if self.present[slot / LINE].0[slot % LINE / 64] >> (slot % 64) & 1 != 0 {
                let cell = |axis: usize| (at[axis] - low[axis]) >> CELL;
                let place = curve::place(cell(0), cell(2), steps);
                self.places.push((place, slot as u32));
            }
        }
        curve::sort(&mut self.places, &mut self.spare);
        let mut rest = &self.places[..];
        while let Some((_, first)) = rest.first() {
            let first = self.at[*first as usize];
            let (mut low, mut high) = (first, first);
            let mut block = Block {
                at: Sixteen {
                    xz: [[first[0] as i16, first[2] as i16]; LANES],
                    yw: [[first[1] as i16, ABSENT]; LANES],
                },
                slot: [u32::MAX; LANES],
            };
            let mut n = 0;
            for (_, slot) in rest.iter().take(LANES) {
                let at = self.at[*slot as usize];
                let l: [u32; 3] = core::array::from_fn(|i| low[i].min(at[i]));
                let h: [u32; 3] = core::array::from_fn(|i| high[i].max(at[i]));
                if (0..3).any(|i| h[i] - l[i] > MAX_SIDE) {
                    break;
                }
                (low, high) = (l, h);
                block.at.xz[n] = [at[0] as i16, at[2] as i16];
                block.at.yw[n] = [at[1] as i16, 0];
                block.slot[n] = *slot;
                n += 1;
            }
            rest = &rest[n..];
            let lane = self.blocks.len() % LANES;
            if lane == 0 {
                self.boxes.push(Boxes::NOWHERE);
            }
            let boxes = self.boxes.last_mut().expect("pushed for the first lane");
            for axis in 0..3 {
                boxes.low[axis][lane] = low[axis];
                boxes.high[axis][lane] = high[axis];
            }
            self.blocks.push(block);
        }
    }

    /// The viewer in `slot`, if present.
    fn eye(&self, slot: u32) -> Option<Eye> {
        let s = slot as usize;
        let present = self.present.get(s / LINE)?.0[s % LINE / 64] >> (s % 64) & 1 != 0;
        present.then(|| Eye {
            at: self.at[s],
            own: slot,
        })
    }

    /// Brings `sight` up to date for the viewer in `slot` and returns who came into it and who
    /// went out of it.
    ///
    /// The result depends on the arguments and on who was visible in `sight` before, not on
    /// `scratch`, the CPU or the order of looks. A viewer who is absent sees nobody.
    ///
    /// # Panics
    /// If [`Rule::levels`] is out of range.
    pub fn look<'a>(
        &self,
        slot: u32,
        rule: &Rule,
        sight: &mut Sight,
        scratch: &'a mut Scratch,
    ) -> Changes<'a> {
        let ranked = rule.ranked();
        let lines = self.present.len().max(sight.visible.len());
        sight.visible.resize(lines, Line::default());
        sight.near.clear();
        scratch.next.clear();
        scratch.next.resize(lines, Line::default());
        // Enough for everyone, so that no later look has to allocate.
        kernels::grow(&mut scratch.keys, lines * LINE + LANES);
        kernels::grow(&mut scratch.spill, lines * LINE + LANES);
        scratch.entered.clear();
        scratch.entered.reserve(lines * LINE);
        scratch.left.clear();
        scratch.left.reserve(lines * LINE);
        sight.near.reserve(ranked.min(self.slots));
        if let Some(eye) = self.eye(slot) {
            let n = self.find(eye, rule, ranked, sight, scratch);
            let keys = first_sorted(
                scratch.cpu,
                &mut scratch.keys[..n],
                ranked,
                &mut scratch.spill,
            );
            sight.near.extend(keys.iter().map(|key| *key as u16));
            if rule.nearest.is_none() {
                sight.hint = match keys.last() {
                    Some(last) if n > ranked => roomy((last >> 32) as u32),
                    _ => u32::MAX,
                };
            }
        }
        changes(
            words(&sight.visible),
            words(&scratch.next),
            &mut scratch.entered,
            &mut scratch.left,
        );
        sight.visible.copy_from_slice(&scratch.next);
        sight.count = sight.count + scratch.entered.len() as u32 - scratch.left.len() as u32;
        Changes {
            entered: &scratch.entered,
            left: &scratch.left,
        }
    }

    /// Sets the bits of the visible slots in `scratch.next`, and returns how many keys are in
    /// `scratch.keys`: those of all visible slots, or at least of the `ranked` nearest of them.
    fn find(
        &self,
        eye: Eye,
        rule: &Rule,
        ranked: usize,
        sight: &mut Sight,
        scratch: &mut Scratch,
    ) -> usize {
        let show = beyond(rule.show);
        let limits = Limits {
            show,
            keep: beyond(rule.keep).max(show),
            ordinary: if self.any_exempt {
                beyond(rule.ordinary)
            } else {
                0
            },
            nearest: rule
                .nearest
                .map(|(enter, leave)| (enter as usize, leave.max(enter) as usize)),
        };
        /// What a key out of a block costs, in slots of a scan.
        const PER_KEY: usize = 10;
        let Sight {
            visible,
            hint,
            count,
            ..
        } = sight;
        let blocks = match scratch.way {
            _ if !self.is_flat => true,
            Way::Blocks => true,
            Way::Scan => false,
            // A few blocks around the viewer hold everything that matters.
            Way::Best if limits.nearest.is_some() => limits.ordinary == 0,
            // As many as were visible will be again.
            Way::Best if *count as usize * PER_KEY >= self.slots => false,
            Way::Best => {
                let near = kernels::near_blocks(
                    scratch.cpu,
                    &self.boxes,
                    eye,
                    limits.keep.max(limits.ordinary),
                    &mut scratch.picked,
                );
                near * LANES * PER_KEY < self.slots
            }
        };
        match limits.nearest {
            _ if blocks => self.search_blocks(eye, limits, visible, hint, scratch),
            None => self.scan_all(eye, limits, ranked, visible, *hint, scratch),
            Some(_) => self.scan_nearest(eye, limits, visible, hint, scratch),
        }
    }

    fn flat(&self) -> Flat<'_> {
        Flat {
            at: &self.flat,
            present: &self.present,
            exempt: &self.exempt,
        }
    }

    /// Sets `next`, and returns how many keys of visible slots, the `ranked` nearest or all of
    /// them included, are in `keys`.
    fn scan_all(
        &self,
        eye: Eye,
        limits: Limits,
        ranked: usize,
        seen: &[Line],
        hint: u32,
        scratch: &mut Scratch,
    ) -> usize {
        let Limits {
            show,
            keep,
            ordinary,
            ..
        } = limits;
        let reach = keep.max(ordinary);
        let key = if ranked == 0 { 0 } else { reach.min(hint) };
        let bounds = Bounds {
            show,
            keep,
            ordinary,
            key,
            key_visible: true,
        };
        let Scratch {
            cpu, next, keys, ..
        } = scratch;
        let n = kernels::scan(*cpu, self.flat(), eye, bounds, seen, next, keys);
        if n >= ranked || key == reach {
            return n;
        }
        // The hint was too low.
        kernels::pick(*cpu, &self.flat, eye, next, keys)
    }

    /// Sets `next`, and returns how many keys are in `keys`: those of all visible slots.
    fn scan_nearest(
        &self,
        eye: Eye,
        limits: Limits,
        seen: &[Line],
        hint: &mut u32,
        scratch: &mut Scratch,
    ) -> usize {
        let Limits {
            keep,
            ordinary,
            nearest,
            ..
        } = limits;
        let most = nearest.expect("a limit").1;
        let mut key = keep.min(*hint);
        let n = loop {
            let bounds = Bounds {
                ordinary,
                key,
                ..Bounds::default()
            };
            let Scratch {
                cpu, next, keys, ..
            } = &mut *scratch;
            let n = kernels::scan(*cpu, self.flat(), eye, bounds, seen, next, keys);
            if n >= most || key == keep {
                break n;
            }
            key = keep;
        };
        let n = self.judge(limits, n, seen, hint, scratch);
        if ordinary == 0 {
            return n;
        }
        // Exempt slots that are visible but were not among the keys: take back what `judge` set.
        let mut extra = core::mem::take(&mut scratch.extra);
        extra.clear();
        extra.extend_from_slice(&scratch.next);
        for key in &scratch.keys[..n] {
            let slot = *key as u32 as usize;
            extra[slot / LINE].0[slot % LINE / 64] &= !(1 << (slot % 64));
        }
        let more = kernels::pick(scratch.cpu, &self.flat, eye, &extra, &mut scratch.spill);
        scratch.extra = extra;
        scratch.keys[n..n + more].copy_from_slice(&scratch.spill[..more]);
        n + more
    }

    /// As [`Crowd::scan_nearest`], and for rules without a limit too.
    fn search_blocks(
        &self,
        eye: Eye,
        limits: Limits,
        seen: &[Line],
        hint: &mut u32,
        scratch: &mut Scratch,
    ) -> usize {
        let reach = limits.keep.max(limits.ordinary);
        let mut bound = match limits.nearest {
            Some(_) if limits.ordinary == 0 => reach.min(*hint),
            _ => reach,
        };
        let n = loop {
            let Scratch {
                cpu, keys, picked, ..
            } = &mut *scratch;
            let near = kernels::near_blocks(*cpu, &self.boxes, eye, bound, picked);
            let n = kernels::gather(*cpu, &self.blocks, &picked[..near], eye, bound, keys);
            if bound == reach || limits.nearest.is_some_and(|(_, most)| n >= most) {
                break n;
            }
            bound = reach;
        };
        self.judge(limits, n, seen, hint, scratch)
    }

    /// Decides who of the first `n` of `keys` is visible, moves their keys to the front, sets
    /// their bits in `next` and returns their number. Slots without a key are not near enough to
    /// matter, but for exempt ones.
    fn judge(
        &self,
        limits: Limits,
        n: usize,
        seen: &[Line],
        hint: &mut u32,
        scratch: &mut Scratch,
    ) -> usize {
        let Scratch {
            cpu,
            next,
            keys,
            spill,
            ..
        } = scratch;
        let keys = &mut keys[..n];
        let high = |bound: u32| u64::from(bound) << 32;
        let (mut show, mut keep) = (high(limits.show), high(limits.keep));
        if let Some((enter, leave)) = limits.nearest {
            let mut near = n;
            if limits.ordinary > limits.keep {
                near = kernels::partition(*cpu, keys, keep, spill);
            }
            if near > leave {
                let top = above(*cpu, &keys[..near]);
                keep = split(*cpu, &mut keys[..near], leave, top, spill);
                near = leave;
                *hint = roomy((keep >> 32) as u32);
            } else {
                *hint = u32::MAX;
            }
            if near > enter {
                let top = above(*cpu, &keys[..near]);
                show = show.min(split(*cpu, &mut keys[..near], enter, top, spill));
            }
            show = show.min(keep);
        }
        let ordinary = high(limits.ordinary);
        let mut visible = kernels::partition(*cpu, keys, show, spill);
        kernels::mark(*cpu, &keys[..visible], next);
        // The rest needs a reason to stay.
        let nearest = visible;
        for i in nearest..n {
            let key = keys[i];
            let slot = key as u32 as usize;
            let (l, w, bit) = (slot / LINE, slot % LINE / 64, slot % 64);
            let is = |set: &[Line]| set[l].0[w] >> bit & 1 != 0;
            let sees = (key < keep) & is(seen) | (key < ordinary) & is(&self.exempt);
            next[l].0[w] |= u64::from(sees) << bit;
            keys[visible] = key;
            visible += usize::from(sees);
        }
        visible
    }
}

/// Moves the `most` lowest of the distinct `keys` to the front, ascending, and returns them.
fn first_sorted<'a>(cpu: Cpu, keys: &'a mut [u64], most: usize, spill: &mut Vec<u64>) -> &'a [u64] {
    let first = &mut keys[..];
    if most == 0 || first.is_empty() {
        return &[];
    }
    let mut top = above(cpu, first);
    let n = most.min(first.len());
    if n < first.len() {
        top = split(cpu, first, n, top, spill);
    }
    let first = &mut first[..n];
    sort(cpu, first, top, spill);
    first
}

/// Sorts the distinct `keys`, which are all below `top`.
fn sort(cpu: Cpu, keys: &mut [u64], top: u64, spill: &mut Vec<u64>) {
    if !cpu.has_compress() {
        keys.sort_unstable();
        return;
    }
    if keys.len() <= FEW {
        kernels::sort_few(cpu, keys);
        return;
    }
    // Both halves end up as whole groups of what `sort_few` takes, but for the last.
    let half = (keys.len() / 2).next_multiple_of(FEW);
    let middle = split(cpu, keys, half, top, spill);
    let (low, high) = keys.split_at_mut(half);
    sort(cpu, low, middle, spill);
    sort(cpu, high, top, spill);
}

/// Moves the `most` lowest of `keys` to the front, ascending, and returns them; the others are left
/// in no particular order. The keys must be distinct, for example `distance² << 32 | id`.
///
/// This is the ranking step of [`Crowd::look`]. With AVX-512 it partitions repeatedly around pivots
/// computed from the rank, which suits keys that are evenly spread, as squared distances in an
/// evenly crowded plane are; if that does not get there, and on other CPUs, it selects and sorts
/// with the standard library.
pub fn lowest_sorted<'a>(keys: &'a mut [u64], most: usize, scratch: &mut Scratch) -> &'a [u64] {
    first_sorted(scratch.cpu, keys, most, &mut scratch.spill)
}

/// Appends the bits that are set only in `new` to `entered` and those set only in `old` to `left`,
/// ascending. A bitmap that is shorter than the other ends in zeros.
pub fn changes(old: &[u64], new: &[u64], entered: &mut Vec<u32>, left: &mut Vec<u32>) {
    fn append(word: usize, mut bits: u64, out: &mut Vec<u32>) {
        while bits != 0 {
            out.push(word as u32 * 64 + bits.trailing_zeros());
            bits &= bits - 1;
        }
    }
    // Changes are few, so most lines are done after one comparison.
    let longest = old.len().max(new.len());
    for at in (0..longest).step_by(8) {
        let line = |set: &[u64]| match set.get(at..at + 8) {
            Some(line) => line.try_into().expect("8 long"),
            None => core::array::from_fn(|i| set.get(at + i).copied().unwrap_or(0)),
        };
        let (old, new): ([u64; 8], [u64; 8]) = (line(old), line(new));
        if old != new {
            for (i, (old, new)) in old.into_iter().zip(new).enumerate() {
                append(at + i, new & !old, entered);
                append(at + i, old & !new, left);
            }
        }
    }
}

/// What [`split`] and [`sort`] take as `top` for `keys`.
fn above(cpu: Cpu, keys: &[u64]) -> u64 {
    if cpu.has_compress() {
        kernels::farthest(cpu, keys).saturating_add(1)
    } else {
        // Without a vectorised partition there are no pivots to compute from it.
        u64::MAX
    }
}

/// A hint with room for a viewer who moves.
fn roomy(bound: u32) -> u32 {
    bound.saturating_add(bound / 2).saturating_add(256)
}

/// Moves the `k` lowest of the distinct `keys` to the front, for `k < keys.len()`. All keys
/// are below `top`. Returns a key that is above those `k` and not above the others.
fn split(cpu: Cpu, keys: &mut [u64], k: usize, top: u64, spill: &mut Vec<u64>) -> u64 {
    if !cpu.has_compress() {
        // Without a vectorised partition, this is the fastest.
        keys.select_nth_unstable(k);
        return keys[k];
    }
    // Squared distances in a plane that is evenly crowded are evenly spread, so the pivot of a
    // rank can be computed. Aim a little beside it, so that few keys are left on its side.
    let (mut from, mut to) = (0, keys.len());
    let (mut low, mut high) = (0u64, top);
    for _ in 0..6 {
        let (len, want) = (to - from, k - from);
        if len <= FEW {
            break;
        }
        let share = want as f64 / len as f64;
        let error = 1.5 * (want as f64 * (1.0 - share)).sqrt() + 2.0;
        let aim = if share > 0.5 {
            want as f64 - error
        } else {
            want as f64 + error
        };
        let pivot = low + ((high - low) as f64 * (aim / len as f64).clamp(0.0, 1.0)) as u64;
        let below = kernels::partition(cpu, &mut keys[from..to], pivot, spill);
        if below == want {
            return pivot;
        } else if below < want {
            from += below;
            low = pivot;
        } else {
            to = from + below;
            high = pivot;
        }
    }
    let rest = &mut keys[from..to];
    if rest.len() <= FEW {
        kernels::sort_few(cpu, rest);
    } else {
        rest.select_nth_unstable(k - from);
    }
    keys[k]
}

/// A [`Rule`] in squared lattice distances, each the first that is too far.
#[derive(Clone, Copy, Debug)]
struct Limits {
    show: u32,
    keep: u32,
    /// 0 if nobody is exempt.
    ordinary: u32,
    nearest: Option<(usize, usize)>,
}

/// What one viewer sees: a bitmap of the visible slots, and the ranked ones as a list.
///
/// At 10,000 slots and six levels that is 1,280 + 256 bytes. One bitmap per level would hold the
/// same in 7,680, and with thousands of viewers those come from memory instead of a cache.
#[derive(Clone, Debug)]
pub struct Sight {
    visible: Vec<Line>,
    /// Those of all levels but the last, nearest first.
    near: Vec<u16>,
    /// Number of visible slots.
    count: u32,
    /// A squared distance within which enough others were found the last time. Decides how much
    /// work a look is, not what it finds.
    hint: u32,
}

impl Default for Sight {
    fn default() -> Self {
        Self::new()
    }
}

impl Sight {
    /// Of a viewer who has not looked yet and sees nobody. Does not allocate.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            visible: Vec::new(),
            near: Vec::new(),
            count: 0,
            hint: u32::MAX,
        }
    }

    /// Number of visible slots.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.count as usize
    }

    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The visible slots: bit `slot % 64` of word `slot / 64`.
    #[inline]
    #[must_use]
    pub fn visible(&self) -> &[u64] {
        words(&self.visible)
    }

    /// The visible slots of all levels but the last, nearest first: [`level_of_rank`] of its place
    /// is a slot's level. Visible slots that are not in it are at the last level.
    #[inline]
    #[must_use]
    pub fn near(&self) -> &[u16] {
        &self.near
    }

    /// The slots of one of the levels before the last, nearest first. Empty beyond them.
    #[must_use]
    pub fn near_level(&self, level: u32) -> &[u16] {
        let end = |level: u32| {
            let end = (FIRST_LEVEL as usize)
                .checked_shl(level)
                .unwrap_or(usize::MAX);
            end.min(self.near.len())
        };
        &self.near[if level == 0 { 0 } else { end(level - 1) }..end(level)]
    }

    /// Writes one bitmap per level to `rows`, whose length is the [`Rule::levels`] of the last look.
    ///
    /// # Panics
    /// If `rows` is empty, or one of them has less than one bit per slot.
    pub fn levels_into(&self, rows: &mut [&mut [u64]]) {
        let (last, nearer) = rows.split_last_mut().expect("at least one level");
        let visible = self.visible();
        let words = last.len().min(visible.len());
        last.fill(0);
        last[..words].copy_from_slice(&visible[..words]);
        for (level, row) in (0..).zip(nearer) {
            row.fill(0);
            for slot in self.near_level(level) {
                let (word, bit) = (usize::from(slot / 64), slot % 64);
                row[word] |= 1 << bit;
                last[word] &= !(1 << bit);
            }
        }
    }

    /// Drops `slot` from sight. Call this for every viewer when a slot gets another occupant
    /// without a look in between; if that one is visible, the next look reports it as entered.
    pub fn forget(&mut self, slot: u32) {
        let s = slot as usize;
        if let Some(line) = self.visible.get_mut(s / LINE) {
            let word = &mut line.0[s % LINE / 64];
            self.count -= (*word >> (s % 64) & 1) as u32;
            *word &= !(1 << (s % 64));
            self.near.retain(|near| u32::from(*near) != slot);
        }
    }

    /// The visible slots that are set in the bitmap for their level: `fires[level]` holds the
    /// slots whose turn it is at `level`, and its length is the [`Rule::levels`] of the last look.
    /// Missing words of a bitmap are 0.
    ///
    /// # Panics
    /// If `fires` is empty.
    pub fn due<'a>(&self, fires: &[&[u64]], scratch: &'a mut Scratch) -> &'a [u64] {
        let (last, nearer) = fires.split_last().expect("at least one level");
        let due = &mut scratch.due;
        due.clear();
        due.extend(
            self.visible()
                .iter()
                .zip(*last)
                .map(|(seen, fires)| seen & fires),
        );
        due.resize(self.visible.len() * 8, 0);
        // So far as if everyone were at the last level.
        for (level, fires) in (0..).zip(nearer) {
            for slot in self.near_level(level) {
                let (w, bit) = (usize::from(slot / 64), slot % 64);
                let fires = fires.get(w).map_or(0, |word| word >> bit & 1);
                due[w] = due[w] & !(1 << bit) | fires << bit;
            }
        }
        due
    }
}

/// How [`Crowd::look`] finds who is near.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// The one that is likely faster.
    Best,
    /// Measure everyone, in slot order; unless they are too far apart for that.
    Scan,
    /// Measure those in blocks near the viewer.
    Blocks,
}

/// Buffers for [`Crowd::look`], to be kept from one look to the next: one per thread.
#[derive(Clone, Debug)]
pub struct Scratch {
    cpu: Cpu,
    way: Way,
    next: Vec<Line>,
    extra: Vec<Line>,
    keys: Vec<u64>,
    spill: Vec<u64>,
    picked: Vec<u32>,
    due: Vec<u64>,
    entered: Vec<u32>,
    left: Vec<u32>,
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

impl Scratch {
    /// Empty buffers.
    #[must_use]
    pub fn new() -> Self {
        Self::with(Isa::Avx512, Way::Best)
    }

    /// For tests and benchmarks: no better instruction set than `isa`, and `way`.
    #[doc(hidden)]
    #[must_use]
    pub fn with(isa: Isa, way: Way) -> Self {
        Self {
            cpu: Cpu::at_most(isa),
            way,
            next: Vec::new(),
            extra: Vec::new(),
            keys: Vec::new(),
            spill: Vec::new(),
            picked: Vec::new(),
            due: Vec::new(),
            entered: Vec::new(),
            left: Vec::new(),
        }
    }
}

/// Slots that a look brought into sight and out of it, both ascending.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Changes<'a> {
    pub entered: &'a [u32],
    pub left: &'a [u32],
}
