//! Loading a model on the worker thread: the wait for its downloads, the walk over the device
//! candidates (compile under the runtimes lock, then [`warm_up`]) and the state it ends in. A
//! backend whose warm-up is still running goes to a reaper, never dropped on this thread
//! ([`Abandoned`]). Also what tells a broken runtime from a working one ([`outputs_degenerate`],
//! [`session_dead`]).

use super::super::watch::{SlowCompile, watch_slow_compile};
use super::super::{COMPILING_ON, POLL, auto_queue_size, millis_u64};
use super::log::load_failure_message;
use super::{Abandoned, Engine, WorkerCtx};
use crate::backend::hang::WARM_UP_LIMIT;
use crate::backend::plan::{Better, LoadFailure, lesser_device};
use crate::backend::{Backend, Candidate, Runtimes};
use crate::model::PostParams;
use crate::prep::PrepSpec;
use crate::profile::DeviceTuning;
use crate::startup::ModelState;
use crate::sync::{LockExt, RwLockExt};
use anyhow::{Context, Result};
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info, warn};

/// A load given up because the worker was stopped (its token cancelled: the service stops, or
/// the model was reloaded, disabled or retired). Checked between candidates, before the retry
/// that asks for room, while waiting for the runtimes lock, after the compile and during the
/// warm-up. A compile in progress cannot be interrupted (neither OpenVINO nor ONNX Runtime has
/// a cancel for it): the stop is seen once it returns, and its result is dropped unused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LoadStopped;

impl std::fmt::Display for LoadStopped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(
            "the model stopped loading: the service is stopping, or the model was reloaded, \
             disabled or removed",
        )
    }
}

impl std::error::Error for LoadStopped {}

impl WorkerCtx {
    /// Block until the model's downloads are installed (true: load now). Keeps the state
    /// `Initializing` with the progress text; a failed download makes it `Failed`; a runtime
    /// that got installed keeps it waiting for the new generation (false on shutdown).
    pub(super) fn wait_for_downloads(&self, wait: &crate::resources::provision::Wait) -> bool {
        use crate::resources::provision::WaitStatus;
        let name = &self.cfg.name;
        let mut last = String::new();
        loop {
            if self.shutdown.is_cancelled() {
                return false;
            }
            match wait.poll() {
                WaitStatus::Ready => {
                    info!(model = %name, "downloads installed; loading");
                    return true;
                }
                WaitStatus::Failed(msg) => {
                    error!(model = %name, "{msg}");
                    self.state.set(ModelState::Failed(msg));
                    return false;
                }
                WaitStatus::Pending(msg) | WaitStatus::AwaitingRestart(msg) => {
                    if msg != last {
                        debug!(model = %name, "{msg}");
                        self.state.set_waiting_for_download(msg.clone());
                        last = msg;
                    }
                }
            }
            std::thread::sleep(POLL);
        }
    }

    /// Load + warm up, updating state/device/soft capacity. Returns None on failure.
    pub(super) fn try_load(&self) -> Option<Engine> {
        self.load_started.store(true, Ordering::Release);
        self.state.set(ModelState::Initializing);
        match self.load() {
            Ok(engine) => {
                self.state.set(ModelState::Ready);
                // The compile's transients (the read model, rewrites, throwaway sessions, the
                // copies of failed candidates) are free now (RA-077).
                crate::backend::memory::trim_soon("model loaded");
                Some(engine)
            }
            Err(e) if self.shutdown.is_cancelled() => {
                // A normal stop, not a broken model: no error line.
                info!(model = %self.cfg.name, "{LoadStopped} ({e:#})");
                self.state.set(ModelState::Failed(LoadStopped.to_string()));
                None
            }
            Err(e) => {
                let msg = load_failure_message(&e);
                error!(model = %self.cfg.name, "{msg}");
                self.state.set(ModelState::Failed(msg));
                None
            }
        }
    }

    /// `Err(LoadStopped)` once the worker's token is cancelled.
    fn check_stopped(&self) -> Result<()> {
        if self.shutdown.is_cancelled() {
            return Err(LoadStopped.into());
        }
        Ok(())
    }

    /// The runtimes lock, or `Err(LoadStopped)` when the worker is stopped while it waits for
    /// it (another model may hold it for a whole compile) or before it starts work under it.
    fn lock_runtimes(&self) -> Result<std::sync::MutexGuard<'_, Runtimes>> {
        let rt = super::super::lock_unless_cancelled(&self.runtimes, &self.shutdown)
            .ok_or(LoadStopped)?;
        self.check_stopped()?;
        Ok(rt)
    }

    fn load(&self) -> Result<Engine> {
        let name = &self.cfg.name;
        let candidates = self.candidates()?;
        info!(
            model = %name,
            path = %self.cfg.load.path.display(),
            device = %self.cfg.load.requested,
            candidates = %candidates.iter().map(|c| c.device.to_string()).collect::<Vec<_>>().join(", "),
            "loading model"
        );
        let label = format!("model {name}");
        let first = candidates.first().map(|c| c.device);
        let mut better: Option<Better> = None;
        let loaded = crate::backend::try_candidates(&label, &candidates, |cand| {
            // A stopped worker tries no further candidate, and never makes the previous
            // generation give up its serving copy for a load that is not wanted any more.
            self.check_stopped()?;
            // Another compile on a device that hangs only adds a backend that cannot be freed
            // (RA-082). Skipped as a lost device, so it stays the better one to try again once
            // it answers.
            if let Err(e) = self.reapers().check(&cand.device) {
                if better.is_none() {
                    better = Better::of(cand, &e);
                }
                return Err(e);
            }
            let mut attempt = self.load_on(cand);
            if Some(cand.device) == first
                && let Err(e) = &attempt
                && !self.shutdown.is_cancelled()
                && self.room_made(cand, e)
            {
                attempt = self.load_on(cand);
            }
            if better.is_none()
                && !self.shutdown.is_cancelled()
                && let Err(e) = &attempt
            {
                better = Better::of(cand, e);
            }
            attempt
        });
        *self.better.lock_recover() = better;
        let (engine, compile_ms, warmup_ms) =
            loaded.with_context(|| format!("loading {}", self.cfg.load.path.display()))?;

        let dev = engine.backend.info().device.clone();
        let (in_w, in_h) = engine.backend.info().input_size;
        let cap = if self.cfg.queue_size > 0 {
            self.cfg.queue_size
        } else {
            auto_queue_size(self.cfg.live.load().request_timeout, warmup_ms)
        };
        self.soft_capacity.store(cap, Ordering::Relaxed);
        *self.device.write_recover() = Some(dev.clone());
        self.metrics
            .set_loaded(dev.actual.clone(), engine.provider.clone());
        if let Some(before) = &self.cfg.recovering_from
            && lesser_device(&candidates, before, &dev.spec)
        {
            warn!(
                model = %name,
                before = %before,
                now = %dev.spec,
                "reloaded on a lesser device than before the fault: {before} did not come back; \
                 it is tried again later (if it hangs, only once it answers), and if the model \
                 stays on {} a service restart may be needed to recover the device",
                dev.spec
            );
        }
        let (hint, streams) = engine.backend.hint_and_streams();
        super::super::warn_unknown_filter(
            name,
            &self.cfg.live.load().object_filter,
            &self.cfg.classes,
        );
        info!(
            model = %name,
            family = %engine.family.kind(),
            device = %dev.actual,
            spec = %dev.spec,
            provider = %engine.provider,
            fell_back = dev.fell_back,
            input = %format!("{in_w}x{in_h}"),
            classes = self.cfg.classes.len(),
            compile_ms,
            warmup_ms,
            queue = cap,
            inflight = engine.backend.slots(),
            hint = hint.as_str(),
            streams = ?streams,
            "model ready"
        );
        Ok(engine)
    }

    /// The candidates to walk: the one [`super::super::WorkerConfig::only`] names, else the plan
    /// (`Err(LoadStopped)` when stopped while waiting for the runtimes lock).
    fn candidates(&self) -> Result<Vec<Candidate>> {
        if let Some(c) = &self.cfg.only {
            return Ok(vec![c.clone()]);
        }
        #[cfg(test)]
        if let Some(c) = &self.cfg.faults.candidates {
            return Ok(c.clone());
        }
        let rt = self.lock_runtimes()?;
        Ok(rt.plan(&self.cfg.device, &self.cfg.load.path))
    }

    /// The first candidate failed with `e`. When that is lack of memory and a copy of this
    /// model that serves can be freed, free it (bounded) and say so: true means try again.
    fn room_made(&self, cand: &Candidate, e: &anyhow::Error) -> bool {
        let Some(room) = &self.cfg.make_room else {
            return false;
        };
        if LoadFailure::of(e) != LoadFailure::Memory {
            return false;
        }
        warn!(
            model = %self.cfg.name,
            device = %cand.device,
            "no memory for the new copy of this model beside the one serving ({e:#}); retiring \
             the old copy and trying again, so requests are answered \"initializing\" until it \
             has loaded"
        );
        (room.0)()
    }

    /// The compile hint and in-flight count for `cand` (serial without a profile).
    fn tuning_for(&self, rt: &Runtimes, cand: &Candidate) -> DeviceTuning {
        super::super::device_tuning(self.cfg.concurrency.as_ref(), rt, &cand.device)
    }

    /// Compile (under the runtimes lock), create the requests and warm up on one candidate.
    /// Returns the engine with its compile and warm-up times (the warm-up is the inference
    /// only; decode and preprocess run on the prep pool).
    fn load_on(&self, cand: &Candidate) -> Result<(Engine, u64, u64)> {
        self.state
            .set_initializing(format!("{COMPILING_ON} {}", cand.device));
        #[cfg(test)]
        if let Some(fault) = &self.cfg.faults.load {
            fault(cand)?;
        }
        let compiled = {
            let mut rt = self.lock_runtimes()?;
            // Again: the wait for the lock can last another model's whole compile, and the device
            // may have hung meanwhile.
            self.reapers().check(&cand.device)?;
            let tuning = self.tuning_for(&rt, cand);
            let device = cand.device.to_string();
            let compiled = watch_slow_compile(
                &self.cfg.name,
                &device,
                &self.state,
                SlowCompile::DEFAULT,
                || rt.compile_tuned(cand, &self.cfg.load, &tuning),
            )
            .0?;
            #[cfg(test)]
            if let Some(hook) = &self.cfg.faults.compiled {
                hook();
            }
            compiled
        };
        // Stopped during the compile (which cannot be interrupted): nothing runs on the
        // compiled model yet, so it is dropped here, unused, instead of warmed up.
        self.check_stopped()?;
        let info = compiled.info();
        let provider = info.device.execution_provider();
        let device = info.device.spec.clone();
        let (in_w, in_h) = info.input_size;
        let compile_ms = info.compile_ms;
        let family = crate::model::make_family(
            self.cfg.model.family,
            &info.inputs,
            &info.outputs,
            self.cfg.classes.len(),
        )?;
        let spec = PrepSpec::for_family(in_w, in_h, family.as_ref());
        let mut backend = compiled.into_backend()?;

        // Warm-up on a mid-gray frame the size of the model input: slot 0 timed, then every
        // other slot at once (first runs allocate per request / session).
        let gray = vec![114u8; in_w as usize * in_h as usize * 3];
        let mut pre = spec.preprocessor();
        let (chw, ctx) = pre.run(&gray, in_w, in_h)?;
        let extra = family.extra_inputs(&ctx);
        #[cfg(not(test))]
        let warmup_timeout = WARM_UP_LIMIT;
        #[cfg(test)]
        let warmup_timeout = self.cfg.faults.warmup_timeout.unwrap_or(WARM_UP_LIMIT);
        let warm_up_started = Instant::now();
        let outs = match warm_up(&mut backend, chw, &extra, warmup_timeout, &self.shutdown) {
            Ok(outs) => outs,
            Err(e) => {
                if e.is::<WarmupTimeout>() || e.is::<LoadStopped>() {
                    // An inference is still running, perhaps on a device that does not answer.
                    // Dropping the backend here would wait for it (OpenVINO cancels and waits,
                    // ONNX Runtime waits `ABORT_TIMEOUT`): a reaper does, so this thread goes
                    // on, after a timeout to the next candidate (CPU last), and the model still
                    // serves. The device counts as hung once the warm-up has had its whole time
                    // to answer: at once after a timeout, later when it was only stopped.
                    if e.is::<WarmupTimeout>() {
                        error!(model = %self.cfg.name, "{e:#}; abandoning the device");
                    }
                    self.reapers().hand_off(
                        &self.cfg.name,
                        &device,
                        warm_up_started,
                        warm_up_started + warmup_timeout,
                        Abandoned(backend),
                    );
                }
                return Err(e);
            }
        };
        let warmup_ms = outs.1;
        let outs = outs.0;
        // A family or class-count mismatch fails here instead of on every request.
        let params = PostParams {
            confidence_threshold: 0.5,
            nms_iou: 0.45,
        };
        family.postprocess(&outs, &ctx, &params).with_context(|| {
            format!(
                "the model's outputs do not fit family `{}` with {} classes; `family` or the \
                 classes file does not match this model; set `family` (or `auto`) and point \
                 `classes` at the model's own label file",
                family.kind(),
                self.cfg.classes.len()
            )
        })?;
        Ok((
            Engine {
                backend,
                family,
                _tensors: self
                    .cfg
                    .prep
                    .as_ref()
                    .map(|p| p.tensors().hold_length(spec.tensor_len())),
                spec,
                provider,
                device,
            },
            compile_ms,
            warmup_ms,
        ))
    }
}

/// A warm-up inference that did not finish within [`WARM_UP_LIMIT`]; the backend it ran on
/// must not be dropped on the worker thread (see `load_on`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WarmupTimeout {
    pub device: String,
    pub waited: Duration,
}

impl std::fmt::Display for WarmupTimeout {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "warm-up inference on {} did not finish within {} s; the device driver may have \
             hung or the GPU is not available yet",
            self.device,
            self.waited.as_secs()
        )
    }
}

impl std::error::Error for WarmupTimeout {}

/// Warm every slot of `backend` up on one frame, within `timeout` in total: slot 0 first and
/// timed (its outputs are returned, with the inference time in ms), then every other slot at
/// once (first runs allocate per request / session). Waits on the backend's completion channel
/// so a hung device yields [`WarmupTimeout`] instead of blocking in `collect`, in slices of
/// [`POLL`] so a cancelled `stop` yields [`LoadStopped`] within one slice. Either way an
/// inference may still be in flight: the caller hands the backend to a reaper.
pub(crate) fn warm_up(
    backend: &mut Backend,
    chw: &[f32],
    extra: &[crate::model::ExtraInput],
    timeout: Duration,
    stop: &CancellationToken,
) -> Result<(Vec<crate::model::NamedOutput>, u64)> {
    let started = Instant::now();
    let deadline = started + timeout;
    let device = backend.info().device.spec.clone();
    let wait = |backend: &Backend| -> Result<()> {
        loop {
            if stop.is_cancelled() {
                return Err(LoadStopped.into());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            match backend.completions().recv_timeout(left.min(POLL)) {
                Ok(_) => return Ok(()),
                Err(crossbeam_channel::RecvTimeoutError::Timeout) if left > POLL => {}
                Err(crossbeam_channel::RecvTimeoutError::Timeout) => {
                    return Err(WarmupTimeout {
                        device: device.clone(),
                        waited: started.elapsed(),
                    }
                    .into());
                }
                Err(crossbeam_channel::RecvTimeoutError::Disconnected) => {
                    anyhow::bail!("the inference runtime stopped during the warm-up")
                }
            }
        }
    };
    // Completions of earlier synchronous calls (none expected) must not count.
    while backend.completions().try_recv().is_ok() {}
    let t = Instant::now();
    backend.submit(0, chw, extra).context("warm-up inference")?;
    wait(backend).context("warm-up inference")?;
    let outs = backend.collect(0).context("warm-up inference")?;
    let warmup_ms = millis_u64(t.elapsed());
    let others = 1..backend.slots();
    for s in others.clone() {
        backend.submit(s, chw, extra).context("warm-up inference")?;
    }
    for _ in others.clone() {
        wait(backend).context("warm-up inference")?;
    }
    for s in others {
        let o = backend.collect(s).context("warm-up inference")?;
        backend.recycle(s, o);
    }
    while backend.completions().try_recv().is_ok() {}
    Ok((outs, warmup_ms))
}

/// True when `outs` cannot come from a working inference: no output holds a single finite,
/// non-zero value (every value is zero, NaN or infinite). A reset GPU hands back unwritten
/// buffers (zeros) or garbage; a real frame always yields some finite non-zero coordinate or
/// score. Empty outputs (a `[1,0,6]` end-to-end result) are fine, and so is an occasional
/// overflowed (f16) logit among normal values.
pub(crate) fn outputs_degenerate(outs: &[crate::model::NamedOutput]) -> bool {
    use crate::model::OutputBuf;
    let mut any_values = false;
    for o in outs {
        let normal = match &o.data {
            OutputBuf::F32(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|x| x.is_finite() && *x != 0.0)
            }
            OutputBuf::I64(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|&x| x != 0)
            }
            OutputBuf::I32(v) => {
                any_values |= !v.is_empty();
                v.iter().any(|&x| x != 0)
            }
        };
        if normal {
            return false;
        }
    }
    any_values
}

/// True when a backend error means the runtime session is gone for good (no later inference
/// can succeed), so the model takes the same `Failed` path as a stuck inference.
pub(in crate::worker) fn session_dead(e: &anyhow::Error) -> bool {
    crate::backend::is_session_dead(e)
}

#[cfg(test)]
mod tests;
