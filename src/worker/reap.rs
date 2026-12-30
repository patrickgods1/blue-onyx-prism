//! Dropping a backend that cannot be dropped here: a warm-up that never answered, or the engine
//! of a stuck model. Freeing either waits for the device (OpenVINO cancels and waits, ONNX
//! Runtime waits for its session threads), which may take as long as the device takes, and a
//! worker thread must never wait for that. A detached reaper thread does the waiting, so the
//! memory and, with ONNX Runtime, the session threads go as soon as the hang clears instead of
//! never. Reapers are bounded ([`MAX_REAPERS`]): a device that never answers holds its reapers
//! for good, and past the bound a backend is leaked with a warning.
//!
//! Each reaper records the device it waits on, since when the device has not answered and from when
//! on that counts as a hang. From then until the reaper finishes the device is not tried again
//! ([`hung_device`]): the worker's candidate walk skips it (to the next candidate, CPU last,
//! recording it as a better device that may come back), the supervisor holds its upgrade tries
//! (audit 2026-11, RA-082) and the benchmark refuses it. Without this a driver that never answers
//! got a new backend per upgrade try (hourly, for ever), every one past the bound leaked. While
//! every reaper is busy a new hang would leak, so then no device is tried that one of them frees a
//! backend of, a hang or not yet; and once they all wait on hangs, no device but a CPU.
//!
//! A reaper is not the only one a hang can hold: the worker stays blocked in a stuck inference or
//! in stopping one, and an ONNX Runtime backend's drop is bounded, so its reaper ends while the
//! session thread hangs on. Those leave a mark ([`crate::backend::hang`]), which takes no
//! reaper's place; [`Reapers::hung`] answers for both. Devices are compared as cards
//! ([`crate::backend::hang::same_card`]).

use crate::backend::detect;
use crate::backend::hang::{HANGS, Hangs, device_of, same_card};
use crate::backend::spec::Device;
use crate::sync::LockExt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tracing::{debug, warn};

/// Most reaper threads alive at once.
pub(crate) const MAX_REAPERS: usize = 4;

/// The reapers of the process.
static REAPERS: Reapers = Reapers::new(MAX_REAPERS, &HANGS);

/// The process's reapers (tests pass their own, see `TestFaults::reapers`, `Bench::reapers`).
pub(crate) fn reapers() -> &'static Reapers {
    &REAPERS
}

/// Wait until no reaper is dropping anything, at most `wait` (a device that never answers keeps
/// one busy for good). True when they all finished.
pub(crate) fn wait_for_reapers(wait: Duration) -> bool {
    REAPERS.wait_idle(wait)
}

/// Why `device` must not be tried now (None: it may be): it hangs, or no reaper is free for
/// it. See the module docs.
pub(crate) fn hung_device(device: &Device) -> Option<Hung> {
    REAPERS.hung(device, Instant::now())
}

/// A device not tried again while it hangs ([`hung_device`]). Its text says what happened, the
/// likely cause and what to do (it is the skipped candidate's load error, and contains the phrase
/// `LoadFailure::of` reads as a lost device, so the device stays a better one to try again once
/// it answers).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Hung {
    pub(crate) device: String,
    /// Calls into `device` that have not returned: the marks of [`Hangs`] and the reapers that
    /// wait on it.
    pub(crate) blocked: usize,
    /// How long the oldest of them has waited.
    pub(crate) longest: Duration,
    /// No reaper is free for a new hang of it.
    pub(crate) saturated: bool,
}

impl Hung {
    /// The device itself hangs; false when it is refused only because no reaper is free.
    pub(crate) fn hangs(&self) -> bool {
        self.blocked > 0
    }
}

impl std::fmt::Display for Hung {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.hangs() {
            return write!(
                f,
                "every thread that frees backends ({MAX_REAPERS}) is busy, perhaps with a device \
                 that does not answer (the device driver may have hung); not trying {} until one \
                 is free, so a new hang cannot leak a backend; if that lasts, restart the \
                 service, or the machine if that does not help",
                self.device
            );
        }
        let secs = self.longest.as_secs();
        let (what, until) = match self.blocked {
            1 => (
                format!("a call into it has not returned for {secs} s"),
                "that call returns",
            ),
            n => (
                format!("{n} calls into it have not returned, the oldest for {secs} s"),
                "those calls return",
            ),
        };
        write!(
            f,
            "{} still does not answer: {what} (the device driver may have hung); not trying it \
             again until {until}; restart the service, or the machine if that does not help",
            self.device
        )
    }
}

impl std::error::Error for Hung {}

/// What happened to a value handed to [`Reapers::hand_off`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Handed {
    /// A reaper thread drops it.
    Reaper,
    /// Every reaper is busy or none could start: leaked, never dropped.
    Leaked,
}

/// What one running reaper waits on.
#[derive(Debug)]
struct Job {
    id: u64,
    /// None: a text that names no device (never hung).
    device: Option<Device>,
    /// Since when the device has not answered (before the hand-off, when that is known).
    since: Instant,
    /// From when on that counts as a hang.
    counts_from: Instant,
}

/// A bounded set of detached threads that drop values.
#[derive(Debug)]
pub(crate) struct Reapers {
    running: Mutex<Vec<Job>>,
    idle: Condvar,
    limit: usize,
    next_id: AtomicU64,
    /// The calls that hang without a reaper.
    hangs: &'static Hangs,
}

/// Takes one reaper off the list when its thread ends, a panicking drop included: from then on
/// its device may be tried again.
struct Finished(&'static Reapers, u64);

impl Drop for Finished {
    fn drop(&mut self) {
        self.0.give_back(self.1);
    }
}

impl Reapers {
    pub(super) const fn new(limit: usize, hangs: &'static Hangs) -> Self {
        Self {
            running: Mutex::new(Vec::new()),
            idle: Condvar::new(),
            limit,
            next_id: AtomicU64::new(0),
            hangs,
        }
    }

    /// Reapers and hangs of their own for one test, with the process's limits.
    #[cfg(test)]
    pub(crate) fn leaked() -> &'static Self {
        let hangs = Box::leak(Box::new(Hangs::new()));
        Box::leak(Box::new(Self::new(MAX_REAPERS, hangs)))
    }

    /// Where the hangs these reapers do not see are marked.
    pub(crate) fn hangs(&self) -> &'static Hangs {
        self.hangs
    }

    /// A place for a reaper of `device`, by id; None when every place is taken.
    fn take_place(&self, device: &str, since: Instant, counts_from: Instant) -> Option<u64> {
        let mut jobs = self.running.lock_recover();
        if jobs.len() >= self.limit {
            return None;
        }
        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        jobs.push(Job {
            id,
            device: device_of(device),
            since,
            counts_from,
        });
        Some(id)
    }

    fn give_back(&self, id: u64) {
        let mut jobs = self.running.lock_recover();
        jobs.retain(|j| j.id != id);
        self.idle.notify_all();
    }

    /// See [`hung_device`]; `now` is the clock.
    pub(crate) fn hung(&self, device: &Device, now: Instant) -> Option<Hung> {
        // Not even while every reaper is busy: it is the last fallback.
        if device.is_cpu() {
            return None;
        }
        // Copied: the first look at the hardware may take a moment, not under the lock. Each: its
        // device, whether it counts as a hang, how long it has waited.
        let jobs: Vec<(Option<Device>, bool, Duration)> = {
            let jobs = self.running.lock_recover();
            let waited = |j: &Job| now.saturating_duration_since(j.since);
            jobs.iter()
                .map(|j| (j.device, j.counts_from <= now, waited(j)))
                .collect()
        };
        let on_card: Vec<(bool, Duration)> = jobs
            .iter()
            .filter(|(d, ..)| d.is_some_and(|d| same_card(detect::hardware(), &d, device)))
            .map(|&(_, hangs, waited)| (hangs, waited))
            .collect();
        let waits: Vec<Duration> = on_card.iter().filter(|j| j.0).map(|j| j.1).collect();
        // A busy reaper of this card may turn out to wait on a hang: another try there could leak.
        let saturated =
            jobs.len() >= self.limit && (!on_card.is_empty() || jobs.iter().all(|j| j.1));
        let calls = self.hangs.hung(device, now);
        if waits.is_empty() && calls.is_none() && !saturated {
            return None;
        }
        let longest = waits.iter().copied().chain(calls.map(|c| c.longest)).max();
        Some(Hung {
            device: device.to_string(),
            blocked: waits.len() + calls.map_or(0, |c| c.blocked),
            longest: longest.unwrap_or_default(),
            saturated,
        })
    }

    /// Err with why ([`Hung`]) when `device` must not be tried now.
    pub(crate) fn check(&self, device: &Device) -> anyhow::Result<()> {
        match self.hung(device, Instant::now()) {
            Some(hung) => Err(hung.into()),
            None => Ok(()),
        }
    }

    /// Free `what`, a backend on `device` (canonical spec), on a reaper thread; never blocks the
    /// caller. The device has not answered since `since`, which counts as a hang from
    /// `counts_from` on. See the module docs.
    pub(super) fn hand_off<T: Send + 'static>(
        &'static self,
        model: &str,
        device: &str,
        since: Instant,
        counts_from: Instant,
        what: T,
    ) -> Handed {
        let Some(id) = self.take_place(device, since, counts_from) else {
            warn!(
                model = %model,
                device = %device,
                reapers = self.limit,
                "every thread that frees backends is busy (a device may hang); leaking this \
                 one, so its memory stays in use; restart the service if GPU memory runs short"
            );
            std::mem::forget(what);
            return Handed::Leaked;
        };
        // Behind a shared cell: a thread that cannot start drops its closure right here, and
        // that drop is the wait this module exists to avoid.
        let cell = Arc::new(Mutex::new(Some(what)));
        let for_thread = cell.clone();
        let label = model.to_string();
        let spawned = std::thread::Builder::new()
            .name(format!("reap-{model}"))
            .spawn(move || {
                let done = Finished(self, id);
                let taken = for_thread.lock_recover().take();
                drop(taken);
                drop(done);
                debug!(model = %label, "abandoned backend freed");
                crate::backend::memory::trim_soon("abandoned backend freed");
            });
        match spawned {
            Ok(_detached) => Handed::Reaper,
            Err(e) => {
                self.give_back(id);
                warn!(
                    model = %model,
                    "could not start a thread to free a backend ({e}); leaking it, so its \
                     memory stays in use; restart the service if GPU memory runs short"
                );
                std::mem::forget(cell.lock_recover().take());
                Handed::Leaked
            }
        }
    }

    /// See [`wait_for_reapers`].
    pub(super) fn wait_idle(&self, wait: Duration) -> bool {
        let deadline = Instant::now() + wait;
        let mut jobs = self.running.lock_recover();
        while !jobs.is_empty() {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return false;
            }
            jobs = self
                .idle
                .wait_timeout(jobs, left)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        true
    }
}

#[cfg(test)]
mod tests;
