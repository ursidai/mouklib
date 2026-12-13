//! Generic Asynchronous Memory Access Chaining (AMAC) latency-hiding engine.
//!
//! Based on Kocberber et al. (*Asynchronous Memory Access Chaining*, VLDB 2015).
//!
//! # Why AMAC?
//! When random lookups exceed L3 cache capacity (tens of MiB to GiB), each pointer chase
//! or hash probe stalls the CPU pipeline for ~60–100 ns waiting on DRAM. Out-of-order
//! execution cannot look far enough ahead across loop iterations to hide dependent loads.
//!
//! AMAC converts multi-step lookups into tiny, stack-allocated state machines ([`AmacJob`])
//! multiplexed in a fixed-width ring (`LANES`, typically 16 — matching modern CPU Line Fill
//! Buffers). Before yielding [`Step::Pending`], each job issues a software prefetch
//! ([`crate::prefetch::prefetch_read_l1`]) for its next memory address. While the executor
//! advances the other `LANES - 1` jobs, the memory controller fetches up to `LANES` independent
//! cache lines in parallel (Memory-Level Parallelism), yielding **2×–5× higher throughput**
//! on DRAM-bound workloads with **zero heap allocation**.
//!
//! # Where It Shines
//! - **DRAM-Bound Random Accesses:** Tables, trees, graphs, or multi-stage indexes exceeding
//!   L3 cache capacity where random pointer chases stall for 60–100 ns each.
//! - **Heterogeneous Lookup Depths:** Unlike lockstep group prefetching, AMAC refills any
//!   finished lane immediately, eliminating head-of-line blocking across variable-length
//!   overflow chains or unbalanced tries.
//!
//! # Example
//! ```
//! use mouklib::amac::{AmacJob, Step, run_amac_vec};
//!
//! struct SquareJob { x: u64, primed: bool }
//! impl AmacJob for SquareJob {
//!     type Output = u64;
//!     fn step(&mut self) -> Step<u64> {
//!         if !self.primed {
//!             self.primed = true;
//!             Step::Pending // In real lookups, issue `prefetch_read_l1(...)` here
//!         } else {
//!             Step::Done(self.x * self.x)
//!         }
//!     }
//! }
//!
//! let res = run_amac_vec::<4, _, _, _>(&[2, 3, 4, 5], |&x| SquareJob { x, primed: false });
//! assert_eq!(res, vec![4, 9, 16, 25]);
//! ```

/// Result of advancing an [`AmacJob`] by one cache-miss boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step<Out> {
    /// The job issued a prefetch for its next address and yields to other lanes.
    Pending,
    /// The job completed and produced its final result.
    Done(Out),
}

/// A resumable, stack-allocated lookup state machine executed by the AMAC scheduler.
pub trait AmacJob {
    /// Output type produced when this lookup finishes.
    type Output;

    /// Advance the state machine until the next cache-miss boundary (issuing a prefetch
    /// and returning [`Step::Pending`]) or until completion ([`Step::Done`]).
    fn step(&mut self) -> Step<Self::Output>;
}

/// Default concurrency width matching L1 Line Fill Buffers on modern x86_64/ARM cores.
pub const DEFAULT_LANES: usize = 16;

/// Execute a batch of AMAC jobs with `LANES` concurrent in-flight memory chains, invoking
/// `on_done(original_index, output)` as soon as each job completes (out-of-order delivery,
/// zero heap allocation).
///
/// Works seamlessly when jobs have heterogeneous depths (e.g., variable-length hash probe
/// chains, adaptive radix trees, or unbalanced tries): as soon as any lane finishes, it is
/// immediately refilled from `inputs`, eliminating the head-of-line blocking of naive
/// lockstep group prefetching.
#[inline]
pub fn run_amac<const LANES: usize, In, J, Init, Done>(
    inputs: impl IntoIterator<Item = In>,
    mut init: Init,
    mut on_done: Done,
) where
    J: AmacJob,
    Init: FnMut(In) -> J,
    Done: FnMut(usize, J::Output),
{
    assert!(LANES > 0, "AMAC requires at least 1 lane");

    let mut iter = inputs.into_iter().enumerate();
    let mut slots: [Option<(usize, J)>; LANES] = core::array::from_fn(|_| None);
    let mut active = 0usize;

    // Prime all lanes and kick off each job's first step (typically hashing + first prefetch).
    for slot in &mut slots {
        for (idx, item) in iter.by_ref() {
            let mut job = init(item);
            match job.step() {
                Step::Done(out) => on_done(idx, out),
                Step::Pending => {
                    *slot = Some((idx, job));
                    active += 1;
                    break;
                }
            }
        }
    }

    // Round-robin advance until every input is consumed and every lane drains.
    while active > 0 {
        for slot in &mut slots {
            let Some((idx, job)) = slot.as_mut() else {
                continue;
            };
            if let Step::Done(out) = job.step() {
                let finished_idx = *idx;
                *slot = None;
                active -= 1;
                on_done(finished_idx, out);

                // Immediately refill the freed lane so MLP stays saturated.
                for (next_idx, next_item) in iter.by_ref() {
                    let mut next_job = init(next_item);
                    match next_job.step() {
                        Step::Done(next_out) => on_done(next_idx, next_out),
                        Step::Pending => {
                            *slot = Some((next_idx, next_job));
                            active += 1;
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Execute a batch of AMAC jobs over a slice, writing results into `out` at each input's
/// exact corresponding index (`out.len()` must equal `inputs.len()`).
#[inline]
pub fn run_amac_into<'a, const LANES: usize, In: 'a, J, Init>(
    inputs: &'a [In],
    out: &mut [J::Output],
    init: Init,
) where
    J: AmacJob,
    Init: FnMut(&'a In) -> J,
{
    assert_eq!(
        inputs.len(),
        out.len(),
        "output slice length must match input slice length"
    );
    run_amac::<LANES, _, _, _, _>(inputs.iter(), init, |idx, val| {
        out[idx] = val;
    });
}

/// Convenience wrapper allocating a `Vec<J::Output>` in input order.
pub fn run_amac_vec<'a, const LANES: usize, In: 'a, J, Init>(
    inputs: &'a [In],
    init: Init,
) -> Vec<J::Output>
where
    J: AmacJob,
    Init: FnMut(&'a In) -> J,
{
    let n = inputs.len();
    let mut buf: Vec<core::mem::MaybeUninit<J::Output>> = Vec::with_capacity(n);
    // SAFETY: `MaybeUninit` does not require initialization.
    unsafe {
        buf.set_len(n);
    }

    let mut written = 0usize;
    run_amac::<LANES, _, _, _, _>(inputs.iter(), init, |idx, val| {
        buf[idx].write(val);
        written += 1;
    });

    debug_assert_eq!(written, n);
    // SAFETY: `run_amac` invokes `on_done` exactly once for every index `0..n`.
    unsafe {
        let mut guard = core::mem::ManuallyDrop::new(buf);
        Vec::from_raw_parts(guard.as_mut_ptr().cast::<J::Output>(), n, guard.capacity())
    }
}
