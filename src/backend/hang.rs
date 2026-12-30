//! Which devices hang now: a mark per call into a device that does not return ([`Hangs`]).
//!
//! A driver that hangs keeps the thread that called it, so nobody is left to say so: the worker
//! stays blocked in `collect` (its watchdog marks it, `worker::watch::collect_watched`), and a
//! session thread `OrtBackend`'s `Drop` gives up on runs on by itself; a worker that stops can
//! block the same way in cancelling an inference (`WorkerCtx::run` marks it). Without a mark such a
//! device looks healthy, the model is loaded on it again, and every try leaves another session's
//! memory behind. `worker::reap` answers for both: these marks and the backends its reapers still
//! wait for.
//!
//! A mark holds no thread and needs no cleaning up: it lives as long as a token the blocked call
//! owns, so it ends when the call returns, whether with a result, an error or a panic (that of a
//! stopping worker: once its engine is freed). It counts from an instant its maker chose: at once
//! for a call already known to hang, [`BLOCKED_AFTER`] after its start for one that may only be
//! slow, and [`WARM_UP_LIMIT`] after it for a first one.
//!
//! Pure but for [`Hangs::hung`], which reads the detected hardware to know which device specs
//! are one card ([`same_card`]). No runtime calls, in every build.

use super::detect::{self, HardwareInfo};
use super::spec::{self, Device, Target};
use super::vram;
use crate::sync::LockExt;
use std::any::Any;
use std::sync::{Mutex, Weak};
use std::time::{Duration, Instant};

/// How long a call or a free may take before its device counts as hung. Longer than a normal
/// free: ONNX Runtime's abort waits at most `ABORT_TIMEOUT` (10 s), and an OpenVINO cancel of a
/// device that answers returns within a second; so what still waits after this waits for a device
/// that does not answer. Short enough that an upgrade try (at least `UPGRADE_FIRST_DELAY`,
/// 5 min, after the failure) sees it. The reload of a stuck model comes sooner (10 s), so the
/// watchdog's mark does not wait for this: it counts at once.
pub(crate) const BLOCKED_AFTER: Duration = Duration::from_secs(30);

/// Longest the first inferences of a model on a device (its warm-up) may take together. A device
/// that does not answer by then (a hung driver, a GPU that is not up yet after boot) is abandoned
/// and the next candidate tried, instead of the worker thread waiting forever with the model
/// "initializing". Generous: the first inference on a cold GPU can take many seconds. So the
/// device of a model stopped or dropped before it ever answered does not count as hung sooner
/// either.
pub(crate) const WARM_UP_LIMIT: Duration = Duration::from_secs(180);

/// The hangs of the process (tests make their own, so theirs never reach each other).
pub(crate) static HANGS: Hangs = Hangs::new();

/// One call into a device that has not returned.
#[derive(Debug, Clone)]
struct Mark {
    device: Device,
    /// When the call started.
    since: Instant,
    /// From when on it counts as a hang.
    counts_from: Instant,
    /// The blocked call owns the token: the mark ends with it.
    alive: Weak<dyn Any + Send + Sync>,
}

/// The calls of [`Hangs`] into one device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Calls {
    /// Blocked calls; the sessions of one backend count once.
    pub(crate) blocked: usize,
    /// How long the oldest has run.
    pub(crate) longest: Duration,
}

/// The marks of calls that do not return (see the module docs).
#[derive(Debug)]
pub(crate) struct Hangs(Mutex<Vec<Mark>>);

impl Hangs {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// A call into `device` (canonical spec) that started at `since` has not returned; it counts
    /// as a hang from `counts_from` on, for as long as `alive`'s token lives.
    pub(crate) fn mark(
        &self,
        device: &str,
        since: Instant,
        counts_from: Instant,
        alive: Weak<dyn Any + Send + Sync>,
    ) {
        let Some(device) = device_of(device) else {
            return;
        };
        let mut marks = self.0.lock_recover();
        marks.retain(is_alive);
        marks.push(Mark {
            device,
            since,
            counts_from,
            alive,
        });
    }

    /// The calls that hang on `device`'s card at `now`; None when there are none, and always for a
    /// CPU ([`same_card`]).
    pub(crate) fn hung(&self, device: &Device, now: Instant) -> Option<Calls> {
        // Copied: the first look at the hardware may take a moment, not under the lock.
        let marks = {
            let mut marks = self.0.lock_recover();
            marks.retain(is_alive);
            marks.clone()
        };
        let waits: Vec<Duration> = marks
            .iter()
            .filter(|m| m.counts_from <= now && same_card(detect::hardware(), &m.device, device))
            .map(|m| now.saturating_duration_since(m.since))
            .collect();
        waits.iter().max().map(|longest| Calls {
            blocked: waits.len(),
            longest: *longest,
        })
    }
}

/// Never by `upgrade`: the last owner of the token must not be this thread.
fn is_alive(m: &Mark) -> bool {
    m.alive.strong_count() > 0
}

/// The device a canonical spec names (None for `auto` and anything that is no device).
pub(crate) fn device_of(spec: &str) -> Option<Device> {
    spec::parse(spec).ok()?.device().copied()
}

/// Whether `a` and `b` are one device: the same graphics card when both name one that was
/// detected (CUDA, TensorRT, DirectML and OpenVINO on it are one GPU, whatever their numbers),
/// else the same runtime, kind and number (no number is 0). A CPU never is, not even with itself:
/// it is the last fallback, and a hang there must not take a model down that can serve.
///
/// Limit: [`vram::adapter_for`] counts Intel GPUs only for `openvino:gpu.N`, so where OpenVINO
/// lists another vendor's card as `GPU.0`, a hang on bare `openvino:gpu` is not seen from the
/// `openvino:gpu.1` it runs on.
pub(crate) fn same_card(hw: &HardwareInfo, a: &Device, b: &Device) -> bool {
    if a.is_cpu() || b.is_cpu() {
        return false;
    }
    if let (Some(a), Some(b)) = (vram::adapter_for(hw, a), vram::adapter_for(hw, b)) {
        return a == b;
    }
    // TensorRT runs on CUDA devices, by the same numbers.
    let kind = |d: &Device| match d.target {
        Target::TensorRt => Target::Cuda,
        t => t,
    };
    a.runtime == b.runtime && kind(a) == kind(b) && a.index.unwrap_or(0) == b.index.unwrap_or(0)
}

#[cfg(test)]
mod tests;
