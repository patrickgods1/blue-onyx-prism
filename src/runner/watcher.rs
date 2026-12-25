//! The resource watcher of one generation: a thread that hears of every download of the run
//! ([`spawn_watcher`]), reloads the models a new file was missing for, and asks for a restart when a
//! runtime the generation can use got installed. It waits on the downloads and on the generation's
//! cancel at once ([`CancelSignal`]).

use crate::resources::catalog::{self, Platform};
use crate::resources::manager::{Subscription, waits_for_next_start};
use crate::resources::provision::Provision;
use crate::server::{self, AppState};
use crate::sync::LockExt;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

/// A cancellation token a thread can wait on together with a crossbeam channel
/// ([`Self::recv`]): the token's cancel wakes the waiting thread through a waker that sends on a
/// channel of its own, so the wait needs no runtime and no timeout to notice the cancel (a
/// parent token's cancel counts too).
struct CancelSignal {
    cancelled: std::pin::Pin<Box<tokio_util::sync::WaitForCancellationFutureOwned>>,
    waker: std::task::Waker,
    woke: crossbeam_channel::Receiver<()>,
}

/// The waker of a [`CancelSignal`]: one pending wake is enough (a full channel already holds
/// one).
struct SendOnWake(crossbeam_channel::Sender<()>);

impl std::task::Wake for SendOnWake {
    fn wake(self: Arc<Self>) {
        let _ = self.0.try_send(());
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let _ = self.0.try_send(());
    }
}

impl CancelSignal {
    fn new(token: CancellationToken) -> Self {
        let (tx, woke) = crossbeam_channel::bounded(1);
        Self {
            cancelled: Box::pin(token.cancelled_owned()),
            waker: std::task::Waker::from(Arc::new(SendOnWake(tx))),
            woke,
        }
    }

    /// True once the token is cancelled; otherwise the next cancel wakes [`Self::recv`].
    fn is_cancelled(&mut self) -> bool {
        let mut cx = std::task::Context::from_waker(&self.waker);
        self.cancelled.as_mut().poll(&mut cx).is_ready()
    }

    /// The next message of `rx`; None once the token is cancelled or `rx` is disconnected.
    fn recv<T>(&mut self, rx: &crossbeam_channel::Receiver<T>) -> Option<T> {
        loop {
            if self.is_cancelled() {
                return None;
            }
            crossbeam_channel::select! {
                recv(rx) -> msg => return msg.ok(),
                // The waker fired: look at the token again.
                recv(self.woke) -> _ => {}
            }
        }
    }
}

/// Watch the run's downloads during one generation and log every outcome. When a model file
/// is installed, the models of this generation that failed for want of it reload on their own
/// (per-model reload, [`server::reload_models`]); models waiting for it load by themselves.
/// When a runtime that this generation can use is installed, the generation restarts
/// ([`AppState::restart_for_runtime`]): runtime libraries are loaded once per generation, when
/// its `Runtimes` is built. The plan of the latest per-model reload (if any) supersedes
/// `provision`. A large runtime that the plan only offers and a person fetched counts too, once all
/// that its model needs is there ([`Provision::restart_for`]).
///
/// It runs in every generation, also in one that needs nothing: a device change or a Download
/// button can start the first download at any time. It acts on `events` only (subscribed to
/// before `provision` was made), never on what it finds installed: one download, one restart at
/// most. A runtime that got installed before any model needed it is noted (`AppState::landed`) for
/// the config change that needs it ([`crate::resources::provision::runtime_to_load`]).
///
/// None when the thread could not be started (warned): then a finished download restarts nothing; a
/// restart by hand or a config change that needs the runtime loads it.
pub(super) fn spawn_watcher(
    events: Subscription,
    provision: Arc<Provision>,
    state: std::sync::Weak<AppState>,
    generation: CancellationToken,
) -> Option<std::thread::JoinHandle<()>> {
    std::thread::Builder::new()
        .name("resources".into())
        .spawn(move || {
            // Blocks on the next event or the generation's cancel: no wake-up in between.
            let mut stop = CancelSignal::new(generation.clone());
            loop {
                let Some(ev) = stop.recv(&events) else {
                    return;
                };
                let text = crate::resources::provision::describe_event(&ev);
                let crate::resources::manager::Event::Installed { id, target, .. } = ev else {
                    warn!("{text}");
                    continue;
                };
                info!("{text}");
                // The installed copy is in use, so no generation of this process could load the new
                // one: the next would need it again, hear at once that it is there, and restart too.
                let here = Platform::current();
                let known = catalog::find(id, here.os, here.arch);
                if known.is_some_and(|r| waits_for_next_start(r, &target)) {
                    info!(
                        resource = id,
                        "the old copy is still in place; {} to use the new one",
                        crate::resources::manager::next_start()
                    );
                    continue;
                }
                let Some(state) = state.upgrade() else {
                    return;
                };
                let registry = &state.registry;
                // A config change that queued this download may not have recorded its plan yet.
                let Some(applying) = wait_for_apply(&state, &generation) else {
                    return;
                };
                let plan = registry
                    .latest_provision()
                    .unwrap_or_else(|| provision.clone());
                // Before the next config change, which may be the one that needs it.
                state.landed.lock_recover().insert(id);
                drop(applying);
                let r = &plan.resolution;
                let listed = r.needs.iter().chain(&r.optional).map(|n| n.resource);
                let Some(res) = listed
                    .chain(known.filter(|r| r.kind.is_runtime()))
                    .find(|r| r.id == id)
                else {
                    continue;
                };
                if res.kind.is_model() {
                    // Failed models that wanted this file (e.g. fetched by hand with
                    // `auto_download` off): reload just them.
                    let failed: Vec<String> = registry
                        .workers()
                        .iter()
                        .filter(|w| matches!(w.state.get(), crate::startup::ModelState::Failed(_)))
                        .filter(|w| plan.blocks(&w.name).iter().any(|b| b.resource.id == id))
                        .map(|w| w.name.clone())
                        .collect();
                    if !failed.is_empty() {
                        info!(resource = id, models = ?failed, "model file installed; reloading");
                        server::reload_models(&state, &failed);
                    }
                    continue;
                }
                // Models not served on their planned device yet: waiting, failed, or loaded on
                // an interim device while their runtime downloaded.
                let not_ready: Vec<String> = registry
                    .workers()
                    .iter()
                    .filter(|w| !w.state.is_ready() || plan.is_blocked_on_runtime(&w.name))
                    .map(|w| w.name.clone())
                    .collect();
                let running = state.running();
                let root = running.data_root();
                let installed = crate::resources::resolve::detect_installed(&running, &root, None);
                let loaded = state.resources.as_ref().map(|ctx| ctx.loaded());
                let loaded = loaded.unwrap_or_default();
                match plan.restart_for(res, &not_ready, loaded, |id| installed.has(id)) {
                    Ok(()) => {
                        info!(
                            resource = id,
                            "runtime installed; the server restarts to load it"
                        );
                        state.restart_for_runtime();
                        return;
                    }
                    Err(why) => info!(resource = id, "not loaded now: {why}"),
                }
            }
        })
        .map_err(|e| warn!("could not spawn the resource watcher: {e}"))
        .ok()
}

/// `apply_lock` of `state`, or None as soon as `generation` is cancelled: whoever retires the
/// generation joins the watcher, and must not wait for a config change as well. Almost never
/// held; a change that holds it is done within seconds.
fn wait_for_apply<'a>(
    state: &'a AppState,
    generation: &CancellationToken,
) -> Option<std::sync::MutexGuard<'a, ()>> {
    loop {
        if generation.is_cancelled() {
            return None;
        }
        if let Some(held) = state.apply_lock.try_lock_recover() {
            return Some(held);
        }
        crate::sync::nap(Duration::from_millis(20), generation);
    }
}

#[cfg(test)]
mod tests;
