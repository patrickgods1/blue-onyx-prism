//! The worker pools of an import, on scoped threads (`std::thread::scope`, nothing outlives the
//! call):
//!
//! - [`run_with_lines`]: the extraction, one helper process per video, `workers` at a time.
//!   The task's progress callback is not `Send`, so the workers send owned messages
//!   ([`Event`]: started, an output line, finished) over a channel and only the calling (job)
//!   thread reports them. Results come back by index, so the caller reassembles them in video
//!   order (the dedup that follows depends on the order). [`run_with_notes`] is the same with a
//!   progress tick beside the lines ([`Note::Tick`]): the full-resolution pass of the kept frames,
//!   one helper per video as well, counts its frames with it.
//! - [`map`] ([`crate::parallel::map`]): the analysis (decode, dHash, scene of every candidate),
//!   CPU-bound, work-stealing by index over `threads` threads below normal priority
//!   ([`crate::parallel::Spawned::Background`]: an import never competes with detections); the
//!   calling thread polls a counter for the progress.
//!
//! Both stop starting work once `cancel` is set (a running helper is killed by the command
//! runner, which watches the same flag); items never started come back as `None`.

pub use crate::parallel::map;

use anyhow::Result;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Most videos extracted at once by default.
pub const AUTO_EXTRACT_MAX: usize = 4;

/// Videos extracted at the same time: `requested`, or with 0 half the physical cores (each
/// helper decodes with FFmpeg's own threads), 1..=[`AUTO_EXTRACT_MAX`]; never more than
/// `videos`, at least 1. Pure.
pub fn extract_workers_for(requested: usize, physical: usize, videos: usize) -> usize {
    let w = if requested == 0 {
        (physical / 2).clamp(1, AUTO_EXTRACT_MAX)
    } else {
        requested
    };
    w.min(videos).max(1)
}

/// [`extract_workers_for`] on this machine.
pub fn extract_workers(requested: usize, videos: usize) -> usize {
    extract_workers_for(
        requested,
        crate::backend::cpu_threads::physical_cores(),
        videos,
    )
}

/// Threads of the analysis: all physical cores but one (at least 1), never more than one per
/// 8 items. Pure.
pub fn analyse_threads_for(physical: usize, items: usize) -> usize {
    physical
        .saturating_sub(1)
        .max(1)
        .min(items.div_ceil(8))
        .max(1)
}

/// [`analyse_threads_for`] on this machine.
pub fn analyse_threads(items: usize) -> usize {
    analyse_threads_for(crate::backend::cpu_threads::physical_cores(), items)
}

/// What a worker of [`run_with_lines`] tells the calling thread.
#[derive(Debug)]
pub enum Event<'a> {
    /// Item `i` started.
    Started(usize),
    /// A line of item `i`'s output.
    Line(usize, &'a str),
    /// Item `i` made one step of progress ([`Note::Tick`]).
    Tick(usize),
    /// Item `i` finished (its result is in the returned list).
    Finished(usize),
}

/// What the work of [`run_with_notes`] tells the calling thread while it runs.
#[derive(Debug, Clone, Copy)]
pub enum Note<'a> {
    /// A line of its output.
    Line(&'a str),
    /// One step of progress (a frame written).
    Tick,
}

/// The work of [`run_with_lines`]: item `i`, a sink for its output lines.
pub type LineWork<'a, T> = dyn Fn(usize, &mut dyn FnMut(&str)) -> Result<T> + Sync + 'a;

/// The work of [`run_with_notes`]: item `i`, a sink for its lines and progress ticks.
pub type NoteWork<'a, T> = dyn Fn(usize, &mut dyn FnMut(Note<'_>)) -> Result<T> + Sync + 'a;

enum Msg<T> {
    Started(usize),
    Line(usize, String),
    Tick(usize),
    Finished(usize, Result<T>),
}

/// Run `work(i, on_line)` for `i` in `0..n` on `workers` threads, in index order of starting.
/// `on_event` runs on the calling thread only, in the order the workers sent the events.
/// Returns each item's result by index (`None`: not started, `cancel` was set).
pub fn run_with_lines<T: Send>(
    n: usize,
    workers: usize,
    work: &LineWork<'_, T>,
    on_event: &mut dyn FnMut(Event<'_>),
    cancel: &AtomicBool,
) -> Vec<Option<Result<T>>> {
    run_with_notes(
        n,
        workers,
        &|i, note: &mut dyn FnMut(Note<'_>)| work(i, &mut |l| note(Note::Line(l))),
        on_event,
        cancel,
    )
}

/// [`run_with_lines`] whose work also reports progress ticks ([`Note::Tick`], delivered as
/// [`Event::Tick`] on the calling thread, in order with the item's lines).
pub fn run_with_notes<T: Send>(
    n: usize,
    workers: usize,
    work: &NoteWork<'_, T>,
    on_event: &mut dyn FnMut(Event<'_>),
    cancel: &AtomicBool,
) -> Vec<Option<Result<T>>> {
    let mut out: Vec<Option<Result<T>>> = (0..n).map(|_| None).collect();
    if n == 0 {
        return out;
    }
    let next = AtomicUsize::new(0);
    let (tx, rx) = crossbeam_channel::unbounded::<Msg<T>>();
    std::thread::scope(|s| {
        for _ in 0..workers.clamp(1, n) {
            let tx = tx.clone();
            let next = &next;
            s.spawn(move || {
                while !cancel.load(Ordering::Relaxed) {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let _ = tx.send(Msg::Started(i));
                    let r = work(i, &mut |note| {
                        let _ = tx.send(match note {
                            Note::Line(l) => Msg::Line(i, l.to_string()),
                            Note::Tick => Msg::Tick(i),
                        });
                    });
                    let _ = tx.send(Msg::Finished(i, r));
                }
            });
        }
        drop(tx);
        // Ends when every worker has dropped its sender.
        for m in &rx {
            match m {
                Msg::Started(i) => on_event(Event::Started(i)),
                Msg::Line(i, l) => on_event(Event::Line(i, &l)),
                Msg::Tick(i) => on_event(Event::Tick(i)),
                Msg::Finished(i, r) => {
                    if let Some(slot) = out.get_mut(i) {
                        *slot = Some(r);
                    }
                    on_event(Event::Finished(i));
                }
            }
        }
    });
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
