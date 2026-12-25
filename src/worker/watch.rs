//! Watchdogs that run beside a blocking runtime call: [`collect_watched`] marks a model
//! `Failed` with [`stuck_message`] when the collect of an overdue inference outlasts a second
//! request timeout (and `Ready` again if it returns successfully later), marking the device as
//! hung while the call lasts ([`crate::backend::hang`]), and
//! [`watch_slow_compile`] warns about a compile that takes minutes. Each watcher is a scoped
//! thread that ends with the call it watches.

use super::{COMPILING_ON, millis_u64};
use crate::backend::hang::Hangs;
use crate::startup::{ModelState, StateHandle};
use anyhow::Result;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tracing::{error, info, warn};

/// The `Failed` text of a model whose inference is stuck (PL-06).
pub(crate) fn stuck_message(device: &str, waited: Duration) -> String {
    format!(
        "inference stuck on {device}: no result {} s after it started; the device driver may \
         have hung or the GPU reset; the model is reloaded automatically, and a GPU or NPU that \
         still does not answer is skipped until it does or the service is restarted; try another \
         `device` if it happens again",
        waited.as_secs()
    )
}

/// Prefix of [`stuck_message`] (what a caller can match on).
pub(crate) const STUCK_PREFIX: &str = "inference stuck on";

/// Prefix of the `Failed` text of a model whose inferences keep failing or returning nothing
/// (see [`StuckWatch::mark_broken`]).
pub(crate) const BROKEN_PREFIX: &str = "inference broken on";

/// Who to mark `Failed` when an inference is stuck (see [`collect_watched`]).
#[derive(Debug, Clone)]
pub(super) struct StuckWatch {
    pub(super) name: String,
    /// Canonical spec of the device ("openvino:gpu").
    pub(super) device: String,
    pub(super) state: StateHandle,
    pub(super) stuck: Arc<AtomicBool>,
    /// Where the device is marked as hung while the collect blocks.
    pub(super) hangs: &'static Hangs,
}

impl StuckWatch {
    /// Mark the model `Failed` with [`stuck_message`] (`waited`: since the inference started;
    /// `cause`: the backend error, when the session reported its death).
    pub(super) fn mark(&self, waited: Duration, cause: Option<&anyhow::Error>) {
        let mut msg = stuck_message(&self.device, waited);
        if let Some(e) = cause {
            msg = format!("{msg} (runtime error: {e:#})");
        }
        error!(model = %self.name, device = %self.device, "{msg}");
        self.stuck.store(true, Ordering::Release);
        self.state.set(ModelState::Failed(msg));
    }

    /// Mark the model `Failed` because its inferences keep failing or returning degenerate
    /// outputs (`reason`): the device was probably reset (a GPU timeout / TDR on Windows, a
    /// driver crash) and the session will not recover by itself. Takes the same path as a
    /// stuck inference: the worker parks the engine and the supervisor reloads the model.
    pub(super) fn mark_broken(&self, reason: &str) {
        let msg = format!(
            "{BROKEN_PREFIX} {}: {reason}; the device was probably reset (GPU timeout) or its \
             driver crashed; the model is reloaded automatically, and if this repeats try \
             another `device` or update the driver",
            self.device
        );
        error!(model = %self.name, device = %self.device, "{msg}");
        self.stuck.store(true, Ordering::Release);
        self.state.set(ModelState::Failed(msg));
    }

    /// The stuck inference finished after all: serve again. Only a stuck mark is undone; a
    /// model marked broken since keeps its flag and its `Failed` text.
    fn clear(&self, waited: Duration) {
        if !matches!(self.state.get(), ModelState::Failed(m) if m.starts_with(STUCK_PREFIX)) {
            return;
        }
        self.stuck.store(false, Ordering::Release);
        self.state.set(ModelState::Ready);
        info!(
            model = %self.name,
            device = %self.device,
            waited_ms = millis_u64(waited),
            "the stuck inference finished after all; the model is ready again"
        );
    }
}

/// Run `collect` (the blocking collect of an inference that is already a request timeout
/// late) under a watchdog: when it has not returned after `limit`, the model is marked `Failed`
/// (the worker thread stays blocked in `collect`; the server rejects requests at once from
/// then on). If `collect` does return later, a success makes the model `Ready` again and an
/// error leaves it `Failed` (the worker then stops using the engine).
///
/// Until then the device is marked as hung: nobody else knows (the worker thread is blocked, so
/// it hands nothing to a reaper), and the supervisor reloads the model within seconds. So the mark
/// counts at twice the request timeout, however short that is set: the reload must see it.
pub(super) fn collect_watched<T>(
    watch: &StuckWatch,
    limit: Duration,
    collect: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let started = Instant::now();
    // The inference started a request timeout before this wait (right after boot the clock
    // may not reach back that far).
    let since = started.checked_sub(limit).unwrap_or(started);
    // This call owns the token, so the mark ends with it, on a panic too.
    let call = Arc::new(());
    let alive = Arc::downgrade(&call);
    let (tx, rx) = crossbeam_channel::bounded::<()>(0);
    std::thread::scope(|s| {
        let watcher = std::thread::Builder::new()
            .name(format!("stuck-{}", watch.name))
            .spawn_scoped(s, || {
                let late =
                    rx.recv_timeout(limit) == Err(crossbeam_channel::RecvTimeoutError::Timeout);
                if late {
                    // Counts at once, and before the model is `Failed`: whoever reloads it then
                    // must find the device hung.
                    watch.hangs.mark(&watch.device, since, since, alive);
                    watch.mark(started.elapsed() + limit, None);
                }
                late
            });
        if let Err(e) = &watcher {
            warn!(model = %watch.name, "could not start the stuck-inference watchdog: {e}");
        }
        let r = collect();
        drop(tx);
        // Only this watchdog's own mark is undone (QA-118): a model marked broken or dead by
        // something else stays `Failed` and flagged, for the supervisor to reload.
        let marked = watcher.ok().and_then(|w| w.join().ok()).unwrap_or(false);
        // The device answered: before the model is `Ready` again.
        drop(call);
        if marked && r.is_ok() {
            watch.clear(started.elapsed() + limit);
        }
        r
    })
}

/// When a compile counts as slow and how often the watcher looks.
#[derive(Debug, Clone, Copy)]
pub(super) struct SlowCompile {
    /// Warn (and say "compiling for N min" in the state) after this long, and again every
    /// time this much has passed since the last warning.
    after: Duration,
    tick: Duration,
}

impl SlowCompile {
    pub(super) const DEFAULT: Self = Self {
        after: Duration::from_secs(5 * 60),
        tick: Duration::from_secs(30),
    };
}

/// "compiling on openvino:gpu for 7 min" (keeps the [`COMPILING_ON`] prefix the pages use).
fn compiling_for(device: &str, elapsed: Duration) -> String {
    format!("{COMPILING_ON} {device} for {} min", elapsed.as_secs() / 60)
}

/// Run `compile` (a model compile on `device`) and, from another thread, warn when it takes
/// longer than `slow.after` (again at most every `slow.after`) and show "compiling for N min"
/// in the model state. Returns the result and how many warnings were logged.
pub(super) fn watch_slow_compile<T>(
    name: &str,
    device: &str,
    state: &StateHandle,
    slow: SlowCompile,
    compile: impl FnOnce() -> T,
) -> (T, u32) {
    let started = Instant::now();
    let (tx, rx) = crossbeam_channel::bounded::<()>(0);
    std::thread::scope(|s| {
        let watcher = std::thread::Builder::new()
            .name(format!("compile-{name}"))
            .spawn_scoped(s, || {
                let mut warned = 0u32;
                let mut last_warn: Option<Duration> = None;
                while rx.recv_timeout(slow.tick)
                    == Err(crossbeam_channel::RecvTimeoutError::Timeout)
                {
                    let elapsed = started.elapsed();
                    if elapsed < slow.after {
                        continue;
                    }
                    state.set_initializing(compiling_for(device, elapsed));
                    if last_warn.is_none_or(|w| elapsed.saturating_sub(w) >= slow.after) {
                        warn!(
                            model = %name,
                            device = %device,
                            minutes = elapsed.as_secs() / 60,
                            "still compiling on {device} after {} min; a first GPU compile can \
                             take minutes, check the device and cache_dir if it never finishes",
                            elapsed.as_secs() / 60
                        );
                        last_warn = Some(elapsed);
                        warned += 1;
                    }
                }
                warned
            });
        let r = compile();
        drop(tx);
        let warned = watcher.ok().and_then(|w| w.join().ok()).unwrap_or(0);
        (r, warned)
    })
}

#[cfg(test)]
mod tests;
