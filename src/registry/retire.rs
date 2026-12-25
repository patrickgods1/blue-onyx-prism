//! Stopping workers. One that left the registry stops on a `stop-{name}` helper thread, which waits
//! as its [`Stop`] says; the caller waits only when it needs the memory
//! ([`Served::retire_for_room`]). All of them stop in [`ModelRegistry::shutdown`]. Every wait has a
//! bound; a worker that does not end in time is left behind, logged ("Stopping is bounded" in
//! [`super`]).

use super::slots::WorkerSlot;
use super::{ModelRegistry, Served};
use crate::sync::LockExt;
use crate::worker::{LoadGate, WorkerHandle};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{error, info, warn};

/// Longest a reload holds up for a retired worker to free its device before it loads anyway.
pub const FREE_WAIT: Duration = Duration::from_secs(2);

/// Of [`FREE_WAIT`], how long the requests of a worker retired for its memory may finish.
const FREE_DRAIN: Duration = Duration::from_millis(1500);

/// Longest [`ModelRegistry::shutdown`] waits for its threads, all of them together (one deadline
/// shared by every worker and helper, after every worker's token is cancelled), and longest a
/// `stop-{name}` helper waits for its worker once it is cancelled and settled. A cancelled worker
/// sees its token within a quarter second (its poll), then frees its engine: ONNX Runtime waits
/// up to its `ABORT_TIMEOUT` (10 s) for an inference in flight, so this is that plus a margin. A worker still inside a compile (which cannot be interrupted) is left behind
/// at the deadline, logged with what it was doing: it holds only shared handles and a cancelled
/// token, and exits on its own once the compile returns. The whole process stop budgets this
/// (`runner`).
pub const RETIRE_JOIN: Duration = Duration::from_secs(15);

#[cfg(feature = "onnxruntime")]
const _: () = assert!(RETIRE_JOIN.as_secs() > crate::backend::ort::ABORT_TIMEOUT.as_secs());

/// How [`retire_worker`] stops a worker.
pub(super) struct Stop {
    /// How long its requests may finish before its token is cancelled.
    drain: Duration,
    /// How long after the cancel to wait for the worker to free its device.
    settle: Duration,
    /// Opened once it is free, or those waits ran out.
    freed: Option<LoadGate>,
    /// How long after that to wait for its thread before leaving it behind ([`RETIRE_JOIN`]).
    join: Duration,
}

impl Stop {
    /// How [`ModelRegistry::replace_at_once`] stops the worker it took out of the slot, whose
    /// replacement waits on `gate` (when there is one): a worker that `serves` (Ready, not
    /// stuck) finishes its requests and the replacement need not wait for it (`gate` opens now);
    /// a failed or stuck one stops first ([`Self::first`]).
    pub(super) fn replaced(old: &WorkerHandle, serves: bool, gate: Option<LoadGate>) -> Self {
        match gate {
            Some(gate) if !serves => Self::first(gate),
            Some(gate) => {
                gate.open();
                Self::draining(old)
            }
            None => Self::draining(old),
        }
    }

    /// A worker that served: its requests finish (the handle's sender goes away with the last
    /// HTTP handler that uses it, and the worker exits once its channel is empty), at most the
    /// request timeout plus a second.
    pub(super) fn draining(handle: &WorkerHandle) -> Self {
        Self {
            drain: handle
                .request_timeout()
                .saturating_add(Duration::from_secs(1)),
            settle: Duration::ZERO,
            freed: None,
            join: RETIRE_JOIN,
        }
    }

    /// A worker nothing waits for: never served, or failed.
    pub(super) fn at_once() -> Self {
        Self {
            drain: Duration::ZERO,
            settle: Duration::ZERO,
            freed: None,
            join: RETIRE_JOIN,
        }
    }

    /// A failed or stuck worker whose replacement waits on `freed`.
    fn first(freed: LoadGate) -> Self {
        Self {
            drain: Duration::ZERO,
            settle: FREE_WAIT,
            freed: Some(freed),
            join: RETIRE_JOIN,
        }
    }

    /// A serving worker whose memory is needed now.
    fn for_room(freed: LoadGate) -> Self {
        Self {
            drain: FREE_DRAIN,
            settle: FREE_WAIT.saturating_sub(FREE_DRAIN),
            freed: Some(freed),
            join: RETIRE_JOIN,
        }
    }
}

/// Opens its gate when dropped, so a reload cannot wait on it for ever whatever happens to the
/// thread that holds it.
pub(super) struct OpensGate(pub(super) Option<LoadGate>);

impl Drop for OpensGate {
    fn drop(&mut self) {
        if let Some(g) = &self.0 {
            g.open();
        }
    }
}

/// Wait until `join`'s thread ended, at most until `deadline`, looking every
/// [`crate::worker::JOIN_POLL`].
fn wait_finished(join: &JoinHandle<()>, deadline: Instant) {
    while !join.is_finished() && Instant::now() < deadline {
        std::thread::sleep(crate::worker::JOIN_POLL);
    }
}

/// What [`ModelRegistry::shutdown_by`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Stopped {
    /// Worker threads that ended and were joined.
    pub joined: usize,
    /// Workers left behind: still running at the deadline (a compile in progress) or stuck in
    /// an inference. Their threads end on their own.
    pub left: Vec<String>,
    /// `stop-{name}` / `swap-{name}` helper threads still running at the deadline.
    pub helpers_left: usize,
    /// See [`crate::worker::save::Flushed`].
    pub saves: Option<crate::worker::save::Flushed>,
}

/// Starts a helper thread (`Builder::spawn`; tests make it fail).
type SpawnHelper =
    fn(std::thread::Builder, Box<dyn FnOnce() + Send>) -> std::io::Result<JoinHandle<()>>;

/// Stop a worker that left the registry without blocking the caller, on a helper thread: as
/// `how` says, then cancel its token and join it (at most [`RETIRE_JOIN`] after the cancel and
/// settle). Returns the helper thread (None: the worker had no thread, or the helper could not
/// be spawned; its token is cancelled either way).
fn retire_worker(slot: WorkerSlot, how: Stop) -> Option<JoinHandle<()>> {
    retire_worker_with(slot, how, |b, f| b.spawn(f))
}

/// [`retire_worker`], starting its helper with `spawn`.
fn retire_worker_with(slot: WorkerSlot, how: Stop, spawn: SpawnHelper) -> Option<JoinHandle<()>> {
    let WorkerSlot { handle, stop, join } = slot;
    let Stop {
        drain,
        settle,
        freed,
        join: join_wait,
    } = how;
    let freed = OpensGate(freed);
    let name = handle.name.clone();
    let stuck = handle.stuck_flag();
    let state = handle.state.clone();
    drop(handle);
    let Some(join) = join else {
        stop.cancel();
        return None;
    };
    // The closure owns `stop`: a helper that cannot start drops it uncancelled.
    let cancel_on_fail = stop.clone();
    let builder = std::thread::Builder::new().name(format!("stop-{name}"));
    let spawned = spawn(
        builder,
        Box::new(move || {
            wait_finished(&join, Instant::now() + drain);
            stop.cancel();
            let settled = Instant::now() + settle;
            wait_finished(&join, settled);
            if freed.0.is_some() {
                // A stuck worker, or one whose warm-up ended with a slot still running, handed its
                // backend to a reaper instead of freeing it.
                crate::worker::wait_for_reapers(settled.saturating_duration_since(Instant::now()));
            }
            drop(freed);
            if stuck.load(std::sync::atomic::Ordering::Acquire) && !join.is_finished() {
                // Blocked in the runtime for good: joining would hang this thread and, through
                // `ModelRegistry::shutdown`, the next generation swap or the exit.
                warn!(
                    model = %name,
                    "previous worker is stuck in an inference; leaving its thread behind"
                );
                return;
            }
            // Cancelled: it leaves at its next check, unless a compile is in progress.
            wait_finished(&join, Instant::now() + join_wait);
            if !join.is_finished() {
                warn!(
                    model = %name,
                    "previous worker is still running ({}) {} s after it was stopped, probably \
                     inside a compile, which cannot be interrupted; leaving its thread behind, \
                     it exits once the compile returns",
                    state.describe(),
                    join_wait.as_secs()
                );
                return;
            }
            if join.join().is_err() {
                error!(model = %name, "worker thread panicked");
            } else {
                info!(model = %name, "previous worker stopped");
            }
            // Its engine, requests and buffers are freed now (a reload, a replacement taking
            // over, a retire for room, a disable): give that memory back (RA-102). Never
            // under the slots lock: this helper holds none.
            crate::backend::memory::trim_soon("previous worker stopped");
        }),
    );
    match spawned {
        Ok(helper) => Some(helper),
        Err(e) => {
            // The thread still stops (its token is cancelled); it is just not joined.
            cancel_on_fail.cancel();
            warn!(
                "could not spawn a thread to stop a worker ({e}); it was stopped at once and is \
                 not joined; the system is out of threads or memory"
            );
            None
        }
    }
}

impl Served {
    /// Keep a helper thread for [`ModelRegistry::shutdown`], dropping the finished ones.
    pub(super) fn keep_thread(&self, helper: Option<JoinHandle<()>>) {
        let mut retiring = self.retiring.lock_recover();
        retiring.retain(|h| !h.is_finished());
        retiring.extend(helper);
    }

    /// Stop a worker that left the registry without waiting for it ([`retire_worker`]).
    pub(super) fn retire(&self, slot: WorkerSlot, how: Stop) {
        self.keep_thread(retire_worker(slot, how));
    }

    /// Stop a serving worker because its memory is needed now, and wait until it is free or
    /// [`FREE_WAIT`] ran out.
    pub(super) fn retire_for_room(&self, slot: WorkerSlot) {
        let freed = LoadGate::new();
        self.retire(slot, Stop::for_room(freed.clone()));
        // Opens within `FREE_WAIT` (see `OpensGate`).
        freed.wait(&CancellationToken::new());
    }
}

impl ModelRegistry {
    /// Stop every worker and join the threads (the registry is left empty, so a straggling
    /// request of a retired generation gets "no model"), within [`RETIRE_JOIN`] in all: see
    /// [`Self::shutdown_by`].
    pub fn shutdown(&self) {
        self.shutdown_by(Instant::now() + RETIRE_JOIN);
    }

    /// Stop every worker, then join the threads until `deadline` and leave the rest behind.
    ///
    /// Every worker's token is cancelled before the first join, so they all stop at once and
    /// the whole stop takes about the slowest one, never their sum: a cancelled worker answers
    /// what it holds ("shutting down") and exits, a loading one at its next check (between
    /// candidates, waiting for the runtimes lock, after the compile, during the warm-up). One
    /// that is still running at `deadline` (inside a compile, which cannot be interrupted) or is
    /// stuck in an inference is logged with what it was doing and left behind: its thread holds
    /// only shared handles and ends on its own. Then the helper threads stopping retired workers
    /// get what is left of the same deadline, and the image saver writes its queue
    /// ([`crate::worker::save::flush`]). Cancel the generation's token first for a prompt exit
    /// (it also cuts short the drain of workers retired by a reload).
    pub fn shutdown_by(&self, deadline: Instant) -> Stopped {
        // Taken out of the registry (not consumed): a handler of a retired generation may still
        // hold an `Arc` of it while its connection winds down; it then sees no models.
        let mut slots = {
            let mut s = self.write();
            s.peers.clear();
            std::mem::take(&mut *s)
        };
        // Replacements served nothing yet.
        let replacements = std::mem::take(&mut slots.pending);
        slots
            .workers
            .extend(replacements.into_values().map(|r| r.slot));
        // Every token first: the workers stop in parallel.
        for slot in &slots.workers {
            slot.stop.cancel();
        }
        let mut report = Stopped::default();
        for WorkerSlot { handle, join, .. } in slots.workers {
            let name = handle.name.clone();
            let state = handle.state.clone();
            let stuck = handle.is_stuck();
            // The sender goes with the last handle (an HTTP handler may hold one a bit longer).
            drop(handle);
            let Some(j) = join else {
                continue;
            };
            if stuck && !j.is_finished() {
                // Its thread may never return from the runtime: do not wait for it.
                warn!(model = %name, "worker is stuck in an inference; not waiting for it");
                report.left.push(name);
                continue;
            }
            wait_finished(&j, deadline);
            if !j.is_finished() {
                warn!(
                    model = %name,
                    "worker did not stop in time ({}), probably inside a compile, which cannot \
                     be interrupted; leaving its thread behind, it exits once the compile returns",
                    state.describe()
                );
                report.left.push(name);
                continue;
            }
            if j.join().is_err() {
                error!(model = %name, "worker thread panicked");
            }
            report.joined += 1;
            info!(model = %name, "worker stopped");
        }
        // A `swap-{name}` thread that was finishing a swap may add a helper of its own.
        loop {
            let retiring = std::mem::take(&mut *self.served.retiring.lock_recover());
            if retiring.is_empty() {
                break;
            }
            for helper in retiring {
                wait_finished(&helper, deadline);
                if !helper.is_finished() {
                    report.helpers_left += 1;
                    continue;
                }
                if helper.join().is_err() {
                    error!("thread stopping a retired worker panicked");
                }
            }
        }
        if report.helpers_left > 0 {
            warn!(
                threads = report.helpers_left,
                "threads stopping retired workers did not end in time; leaving them behind"
            );
        }
        // The workers are gone, so their last saves are queued.
        report.saves = Some(crate::worker::save::flush(deadline));
        report
    }
}

#[cfg(test)]
mod tests;
