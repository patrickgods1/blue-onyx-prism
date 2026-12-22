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
//! every reaper is busy no device but a CPU is tried (a new hang there would leak).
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

/// Why `device` must not be tried now (None: it may be): it hangs, or every reaper is busy. See
/// the module docs.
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
    /// Every reaper is busy.
    pub(crate) saturated: bool,
}

impl Hung {
    /// The device itself hangs; false when it is refused only because every reaper is busy.
    pub(crate) fn hangs(&self) -> bool {
        self.blocked > 0
    }
}

impl std::fmt::Display for Hung {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if !self.hangs() {
            return write!(
                f,
                "every thread that frees backends ({MAX_REAPERS}) waits for a device that does \
                 not answer (the device driver may have hung); not trying {} until one is free, \
                 so a new hang cannot leak a backend; restart the service, or the machine if \
                 that does not help, to recover the devices",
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
        // Copied: the first look at the hardware may take a moment, not under the lock.
        let (blocked, saturated) = {
            let jobs = self.running.lock_recover();
            let blocked: Vec<(Device, Duration)> = jobs
                .iter()
                .filter(|j| j.counts_from <= now)
                .filter_map(|j| Some((j.device?, now.saturating_duration_since(j.since))))
                .collect();
            (blocked, jobs.len() >= self.limit)
        };
        let waits: Vec<Duration> = blocked
            .iter()
            .filter(|(d, _)| same_card(detect::hardware(), d, device))
            .map(|(_, waited)| *waited)
            .collect();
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
                "a hung device already holds every thread that frees backends; leaking this \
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
mod tests {
    use super::*;
    use crate::backend::hang::BLOCKED_AFTER;
    use crossbeam_channel::{Receiver, Sender, bounded};

    const SOON: Duration = Duration::from_secs(10);

    /// A value whose drop blocks until the test says so (a backend on a hung device).
    struct Blocking {
        release: Receiver<()>,
        dropped: Sender<()>,
    }

    impl Drop for Blocking {
        fn drop(&mut self) {
            let _ = self.release.recv_timeout(SOON * 3);
            let _ = self.dropped.send(());
        }
    }

    fn blocking() -> (Blocking, Sender<()>, Receiver<()>) {
        let (release_tx, release) = bounded(1);
        let (dropped, dropped_rx) = bounded(1);
        (Blocking { release, dropped }, release_tx, dropped_rx)
    }

    /// Hand `what` over on `openvino:gpu`, counting as a hang at once.
    fn hand_off<T: Send + 'static>(r: &'static Reapers, what: T) -> Handed {
        let now = Instant::now();
        r.hand_off("m", "openvino:gpu", now, now, what)
    }

    #[test]
    fn the_caller_does_not_wait_and_the_drop_happens_once_the_hang_clears() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(2, &H);
        let (value, release, dropped) = blocking();
        // Returning here at all shows the caller did not wait: the drop blocks until the
        // release below.
        assert_eq!(hand_off(&R, value), Handed::Reaper);
        assert!(dropped.try_recv().is_err());
        assert!(!R.wait_idle(Duration::from_millis(1)));
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).expect("dropped by the reaper");
        assert!(R.wait_idle(SOON));
    }

    #[test]
    fn past_the_bound_a_value_is_leaked_and_never_dropped() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(2, &H);
        let held: Vec<_> = (0..2).map(|_| blocking()).collect();
        let mut releases = Vec::new();
        let mut drops = Vec::new();
        for (value, release, dropped) in held {
            assert_eq!(hand_off(&R, value), Handed::Reaper);
            releases.push(release);
            drops.push(dropped);
        }
        let (extra, extra_release, extra_dropped) = blocking();
        assert_eq!(hand_off(&R, extra), Handed::Leaked);
        // Never dropped, not even once it could finish.
        extra_release.send(()).unwrap();
        for r in &releases {
            r.send(()).unwrap();
        }
        for d in &drops {
            d.recv_timeout(SOON).expect("dropped by a reaper");
        }
        assert!(R.wait_idle(SOON));
        assert!(extra_dropped.try_recv().is_err());
        // The places came back.
        let (again, release, dropped) = blocking();
        assert_eq!(hand_off(&R, again), Handed::Reaper);
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).unwrap();
        assert!(R.wait_idle(SOON));
    }

    #[test]
    fn a_panicking_drop_gives_its_place_back() {
        struct Panics;
        impl Drop for Panics {
            fn drop(&mut self) {
                panic!("expected: a drop panics");
            }
        }
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(1, &H);
        assert_eq!(hand_off(&R, Panics), Handed::Reaper);
        assert!(R.wait_idle(SOON));
        assert_eq!(hand_off(&R, 1u8), Handed::Reaper);
        assert!(R.wait_idle(SOON));
    }

    fn dev(spec: &str) -> Device {
        *crate::backend::spec::parse(spec).unwrap().device().unwrap()
    }

    /// RA-082: a reaper still waiting on a device keeps that device from being tried again,
    /// until it finishes; another device and the CPU stay retryable.
    #[test]
    fn a_blocked_reaper_holds_its_device_until_it_finishes() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(4, &H);
        let gpu = dev("openvino:gpu");
        let now = Instant::now;
        assert_eq!(R.hung(&gpu, now()), None);
        let (value, release, dropped) = blocking();
        assert_eq!(hand_off(&R, value), Handed::Reaper);
        let hung = R.hung(&gpu, now()).expect("held while its reaper waits");
        assert_eq!(hung.device, "openvino:gpu");
        assert_eq!(hung.blocked, 1);
        assert!(!hung.saturated);
        let text = hung.to_string();
        assert!(text.contains("still does not answer"), "{text}");
        assert!(text.contains("restart the service"), "{text}");
        // Read as a lost device: it stays a better device to try once the reaper is done.
        assert_eq!(
            crate::backend::plan::LoadFailure::of(&anyhow::Error::new(hung)),
            crate::backend::plan::LoadFailure::DeviceLost
        );
        assert_eq!(R.hung(&dev("openvino:gpu.1"), now()), None);
        assert_eq!(R.hung(&dev("ort:cuda"), now()), None);
        assert_eq!(R.hung(&dev("openvino:cpu"), now()), None);
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).expect("dropped by the reaper");
        assert!(R.wait_idle(SOON));
        assert_eq!(R.hung(&gpu, now()), None, "retryable again once freed");
    }

    /// A reaper counts as a hang from the instant its caller gave: a normal free (a stopped
    /// warm-up, an abort that returns) never keeps the device from the next load.
    #[test]
    fn a_reaper_counts_as_a_hang_from_the_given_instant() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(4, &H);
        let (value, release, dropped) = blocking();
        let since = Instant::now();
        let from = since + Duration::from_secs(180);
        assert_eq!(
            R.hand_off("m", "openvino:gpu", since, from, value),
            Handed::Reaper
        );
        // Every name of the device.
        for gpu in [dev("openvino:gpu"), dev("openvino:gpu.0")] {
            assert_eq!(R.hung(&gpu, from - Duration::from_secs(1)), None);
            let hung = R.hung(&gpu, from).expect("waited past the grace");
            assert_eq!(hung.blocked, 1);
            assert_eq!(hung.longest, Duration::from_secs(180));
        }
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).unwrap();
        assert!(R.wait_idle(SOON));
        assert_eq!(R.hung(&dev("openvino:gpu"), from), None);
    }

    /// Every reaper busy: no device but a CPU is tried, since a new hang there would leak.
    #[test]
    fn with_every_reaper_busy_only_a_cpu_is_tried() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(1, &H);
        let (value, release, dropped) = blocking();
        assert_eq!(hand_off(&R, value), Handed::Reaper);
        let other = R
            .hung(&dev("ort:cuda:1"), Instant::now())
            .expect("saturated");
        assert!(other.saturated);
        assert_eq!(other.blocked, 0);
        assert!(other.to_string().contains("every thread"), "{other}");
        assert_eq!(R.hung(&dev("openvino:cpu"), Instant::now()), None);
        assert_eq!(R.hung(&dev("ort:cpu"), Instant::now()), None);
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).unwrap();
        assert!(R.wait_idle(SOON));
        assert_eq!(R.hung(&dev("ort:cuda:1"), Instant::now()), None);
    }

    /// A bounded drop on a hung device, as ONNX Runtime's: it gives the session thread up (here
    /// the token the test keeps) and leaves a mark.
    struct GivesUp {
        hangs: &'static Hangs,
        since: Instant,
        session: std::sync::Weak<()>,
    }

    impl Drop for GivesUp {
        fn drop(&mut self) {
            self.hangs.mark(
                "ort:cuda:0",
                self.since,
                self.since + BLOCKED_AFTER,
                self.session.clone(),
            );
        }
    }

    /// The reaper of a backend whose drop gives up ends and gives its place back, and the
    /// device still counts as hung. Five models on one GPU take no place, so another GPU is not
    /// refused (four reapers kept waiting would refuse every GPU).
    #[test]
    fn hung_sessions_block_only_their_own_gpu() {
        static H: Hangs = Hangs::new();
        static R: Reapers = Reapers::new(MAX_REAPERS, &H);
        let since = Instant::now();
        let sessions: Vec<Arc<()>> = (0..5).map(|_| Arc::new(())).collect();
        for s in &sessions {
            let given_up = GivesUp {
                hangs: &H,
                since,
                session: Arc::downgrade(s),
            };
            assert_eq!(
                R.hand_off("m", "ort:cuda:0", since, since + BLOCKED_AFTER, given_up),
                Handed::Reaper
            );
            assert!(R.wait_idle(SOON));
        }
        let later = since + BLOCKED_AFTER * 2;
        let hung = R.hung(&dev("ort:cuda:0"), later).expect("they still hang");
        assert_eq!((hung.blocked, hung.saturated), (5, false));
        assert!(hung.hangs());
        assert_eq!(hung.longest, BLOCKED_AFTER * 2);
        // The other names of that GPU are refused, another GPU and a CPU are not.
        assert!(R.hung(&dev("ort:tensorrt"), later).is_some());
        assert_eq!(R.hung(&dev("ort:cuda:1"), later), None);
        assert_eq!(R.hung(&dev("ort:cpu"), later), None);
        drop(sessions);
        assert_eq!(R.hung(&dev("ort:cuda:0"), later), None, "they returned");
    }

    /// The text of a hang names the device, the one of busy reapers does not blame it, and both
    /// read as a lost device (never as lack of memory, which would retire a serving copy).
    #[test]
    fn the_texts_read_as_a_lost_device() {
        use crate::backend::plan::LoadFailure;
        let hung = |blocked, saturated| Hung {
            device: "ort:cuda:0".into(),
            blocked,
            longest: Duration::from_secs(95),
            saturated,
        };
        assert_eq!(
            hung(1, false).to_string(),
            "ort:cuda:0 still does not answer: a call into it has not returned for 95 s (the \
             device driver may have hung); not trying it again until that call returns; restart \
             the service, or the machine if that does not help"
        );
        let two = hung(2, true).to_string();
        assert!(
            two.contains("2 calls into it have not returned, the oldest for 95 s"),
            "{two}"
        );
        assert!(hung(0, true).to_string().contains("every thread"));
        assert!(!hung(0, true).hangs());
        for h in [hung(1, false), hung(2, true), hung(0, true)] {
            let e = anyhow::Error::new(h.clone()).context("loading m.onnx");
            assert_eq!(LoadFailure::of(&e), LoadFailure::DeviceLost, "{h}");
        }
    }
}
