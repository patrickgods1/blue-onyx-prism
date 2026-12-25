//! Scriptable in-process backend for tests (`cfg(test)` only): `Backend::Fake` /
//! `Compiled::Fake`, loaded through `Runtimes::fake` exactly like a real runtime, so
//! `worker::run` can be driven without OpenVINO or ONNX Runtime.
//!
//! Each `submit` takes the next [`Step`] of the shared [`FakeScript`] (a FIFO queue) and every
//! backend call is appended to the script's call log ([`Call`]). Completions are delivered on
//! the backend's channel like the real runtimes do (from another thread, after the step's delay).
//! The script counts the compiled models alive (compiled and not dropped yet, as a backend or
//! before it became one): [`FakeScript::alive`], [`FakeScript::max_alive`] and
//! [`FakeScript::dropped`] tell a test how many copies of the model were held at once.

use super::{Completion, DeviceInfo, LoadRequest, ModelInfo, SessionDead};
use crate::model::{ExtraInput, NamedOutput, OutputBuf, PortElem, PortSpec};
use crate::sync::LockExt;
use anyhow::Result;
use crossbeam_channel::{Receiver, Sender};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Longest a [`Step::Hang`] blocks `collect` when the test never releases it (keeps a broken
/// test from hanging the suite).
const HANG_LIMIT: Duration = Duration::from_secs(30);

/// What one submitted inference does.
#[derive(Debug, Clone)]
pub(crate) enum Step {
    /// Completes after the delay; `collect` returns these outputs.
    Ok(Vec<NamedOutput>, Duration),
    /// Completes at once; `collect` returns this error (a per-request runtime error).
    Fail(String),
    /// Never completes until [`FakeScript::release`]; `collect` blocks until then (at most
    /// [`HANG_LIMIT`]). `abort` drops it like a cancelled request.
    Hang,
    /// The runtime thread panicked during the inference (what the ONNX Runtime backend reports
    /// for a panicking session thread): completes at once, `collect` returns [`SessionDead`] and
    /// the slot stays dead (`is_healthy` false, later submits fail).
    Panic,
}

impl Step {
    /// A YOLO26 end-to-end output `[1, N, 6]` with rows `x1, y1, x2, y2, score, class` (model
    /// input pixels), completing after `delay`.
    pub(crate) fn detections(rows: &[[f32; 6]], delay: Duration) -> Self {
        Step::Ok(vec![yolo26_output(rows)], delay)
    }
}

impl super::Runtimes {
    /// The fake lists an OpenVINO CPU and GPU, so that a sweep plans both.
    pub(crate) fn with_openvino_cpu_and_gpu(mut self) -> Self {
        self.probe.openvino = super::select::OpenVinoProbe {
            error: None,
            devices: ["CPU", "GPU"].map(super::select::OvDevice::named).into(),
        };
        self
    }
}

/// The `[1, N, 6]` output tensor of a YOLO26 model holding `rows`.
pub(crate) fn yolo26_output(rows: &[[f32; 6]]) -> NamedOutput {
    NamedOutput {
        name: "output0".into(),
        shape: vec![1, rows.len(), 6],
        data: OutputBuf::F32(rows.iter().flatten().copied().collect()),
    }
}

/// One backend call, in the order it happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Call {
    /// Synchronous `infer` (the worker's timed warm-up on slot 0).
    Infer,
    /// `submit` of a warm-up of the other slots (does not consume a step).
    WarmupSubmit {
        slot: usize,
    },
    /// `submit` of a request: it took the next step.
    Submit {
        slot: usize,
        seq: u64,
    },
    Collect {
        slot: usize,
    },
    Abort,
}

#[derive(Debug, Default)]
struct ScriptState {
    steps: VecDeque<Step>,
    calls: Vec<Call>,
    /// The image tensor of every request `submit` (not the warm-ups), in order.
    inputs: Vec<Vec<f32>>,
    /// Set by [`FakeScript::release`]: what hung inferences return.
    released: Option<Result<Vec<NamedOutput>, String>>,
    /// Hung inferences waiting for a release: their completion channel, slot and sequence.
    hung: Vec<(Sender<Completion>, usize, u64)>,
    /// Every compile: the device spec and the tuning it was asked for, in order.
    compiles: Vec<(String, crate::profile::DeviceTuning)>,
}

#[derive(Debug, Default)]
struct Shared {
    state: Mutex<ScriptState>,
    cv: Condvar,
    /// Compiled models alive now, the most at once, and the ones dropped.
    alive: AtomicUsize,
    max_alive: AtomicUsize,
    dropped: AtomicUsize,
}

/// One compiled model alive ([`FakeScript::alive`]): made by a compile, moved from the
/// [`FakeCompiled`] into its [`FakeBackend`], counted out when it drops.
#[derive(Debug)]
struct Alive(Arc<Shared>);

impl Alive {
    fn new(shared: &Arc<Shared>) -> Self {
        let now = shared.alive.fetch_add(1, Ordering::SeqCst) + 1;
        shared.max_alive.fetch_max(now, Ordering::SeqCst);
        Self(shared.clone())
    }
}

impl Drop for Alive {
    fn drop(&mut self) {
        self.0.alive.fetch_sub(1, Ordering::SeqCst);
        self.0.dropped.fetch_add(1, Ordering::SeqCst);
    }
}

/// The test's handle on the fake: steps to play, the call log, hung inferences to release.
/// Cloning shares the script.
#[derive(Debug, Clone)]
pub(crate) struct FakeScript {
    shared: Arc<Shared>,
    /// Concurrent inferences ([`super::Backend::slots`]).
    pub(crate) slots: usize,
    /// (width, height) of the image input.
    pub(crate) input_size: (u32, u32),
    /// What the warm-up of single slots does instead of answering.
    pub(crate) warmup_faults: Vec<(usize, WarmupFault)>,
    /// `abort` blocks until [`Self::release`] (at most [`HANG_LIMIT`]), as OpenVINO's cancel does
    /// on a device that does not answer.
    pub(crate) abort_hangs: bool,
    /// What a synchronous `infer` returns for its image tensor (None: an empty YOLO26 output).
    /// The benchmark's pipeline infers synchronously; a function of the input makes its
    /// predictions depend on each frame's pixels.
    pub(crate) infer_fn: Option<InferFn>,
    /// Runs when the backend drops, before anything of it is freed.
    pub(crate) on_drop: Option<DropFn>,
}

/// See [`FakeScript::warmup_faults`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WarmupFault {
    /// Never completes.
    Hangs,
    /// `submit` fails for lack of memory.
    Refused,
    /// Completes at once; `collect` fails.
    Fails,
}

/// See [`FakeScript::on_drop`].
#[derive(Clone)]
pub(crate) struct DropFn(pub(crate) Arc<dyn Fn() + Send + Sync>);

impl std::fmt::Debug for DropFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DropFn")
    }
}

/// A synchronous inference's outputs as a function of its image tensor (CHW f32).
#[derive(Clone)]
pub(crate) struct InferFn(pub(crate) Arc<InferFnDyn>);

/// The function behind [`InferFn`].
pub(crate) type InferFnDyn = dyn Fn(&[f32]) -> Vec<NamedOutput> + Send + Sync;

impl std::fmt::Debug for InferFn {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InferFn")
    }
}

impl FakeScript {
    /// A YOLO26-shaped model (`images [1,3,h,w]` -> `output0 [1,300,6]`) with `slots` slots.
    pub(crate) fn new(slots: usize, input_size: (u32, u32)) -> Self {
        Self {
            shared: Arc::default(),
            slots: slots.max(1),
            input_size,
            warmup_faults: Vec::new(),
            abort_hangs: false,
            infer_fn: None,
            on_drop: None,
        }
    }

    /// Queue the behavior of the next submitted inferences, in order.
    pub(crate) fn push(&self, steps: impl IntoIterator<Item = Step>) {
        self.shared.state.lock_recover().steps.extend(steps);
    }

    /// Every backend call so far.
    pub(crate) fn calls(&self) -> Vec<Call> {
        self.shared.state.lock_recover().calls.clone()
    }

    /// The request submits so far (warm-up excluded).
    /// The image tensors the requests were submitted with, in order.
    pub(crate) fn inputs(&self) -> Vec<Vec<f32>> {
        self.shared.state.lock_recover().inputs.clone()
    }

    pub(crate) fn submits(&self) -> usize {
        self.calls()
            .iter()
            .filter(|c| matches!(c, Call::Submit { .. }))
            .count()
    }

    /// Every compile so far: (device spec, the tuning `compile_tuned` was given).
    pub(crate) fn compiles(&self) -> Vec<(String, crate::profile::DeviceTuning)> {
        self.shared.state.lock_recover().compiles.clone()
    }

    /// Compiled models alive now (compiled, not dropped).
    pub(crate) fn alive(&self) -> usize {
        self.shared.alive.load(Ordering::SeqCst)
    }

    /// The most compiled models alive at once so far.
    pub(crate) fn max_alive(&self) -> usize {
        self.shared.max_alive.load(Ordering::SeqCst)
    }

    /// Compiled models dropped so far.
    pub(crate) fn dropped(&self) -> usize {
        self.shared.dropped.load(Ordering::SeqCst)
    }

    /// Steps not taken yet.
    pub(crate) fn remaining(&self) -> usize {
        self.shared.state.lock_recover().steps.len()
    }

    /// Let every hung inference (now and later) finish with `outcome`: their completions are
    /// sent and a blocked `collect` returns.
    pub(crate) fn release(&self, outcome: Result<Vec<NamedOutput>, String>) {
        let mut st = self.shared.state.lock_recover();
        st.released = Some(outcome);
        for (tx, slot, seq) in st.hung.drain(..) {
            let _ = tx.send(Completion {
                slot,
                seq,
                at: Instant::now(),
            });
        }
        self.shared.cv.notify_all();
    }

    fn log(&self, call: Call) {
        self.shared.state.lock_recover().calls.push(call);
    }

    fn ports(&self) -> (Vec<PortSpec>, Vec<PortSpec>) {
        let (w, h) = self.input_size;
        let inputs = vec![PortSpec {
            name: "images".into(),
            shape: vec![1, 3, i64::from(h), i64::from(w)],
            elem: PortElem::F32,
        }];
        let outputs = vec![PortSpec {
            name: "output0".into(),
            shape: vec![1, 300, 6],
            elem: PortElem::F32,
        }];
        (inputs, outputs)
    }

    /// "Compile" for `req` on `device` with `tuning` (what `Runtimes::compile_tuned` returns in a
    /// fake runtime; the tuning is logged, [`Self::compiles`], and its hint reported back).
    pub(crate) fn compile(
        &self,
        req: &LoadRequest,
        device: &str,
        fell_back: bool,
        tuning: &crate::profile::DeviceTuning,
    ) -> FakeCompiled {
        self.shared
            .state
            .lock_recover()
            .compiles
            .push((device.to_string(), *tuning));
        let (inputs, outputs) = self.ports();
        FakeCompiled {
            info: ModelInfo {
                path: req.path.clone(),
                inputs,
                outputs,
                device: DeviceInfo {
                    requested: req.requested.clone(),
                    actual: "CPU".into(),
                    full_name: "Fake CPU".into(),
                    fell_back,
                    runtime: super::Runtime::OpenVino,
                    spec: device.to_string(),
                },
                image_input: "images".into(),
                input_size: self.input_size,
                compile_ms: 0,
            },
            script: self.clone(),
            hint: tuning.hint,
            alive: Alive::new(&self.shared),
        }
    }
}

/// A fake compiled model (`Send`, like the real ones).
#[derive(Debug)]
pub struct FakeCompiled {
    pub(crate) info: ModelInfo,
    script: FakeScript,
    hint: crate::profile::PerfHint,
    alive: Alive,
}

impl FakeCompiled {
    pub(crate) fn into_backend(self) -> FakeBackend {
        let (done_tx, done_rx) = crossbeam_channel::unbounded();
        let slots = self.script.slots;
        FakeBackend {
            info: self.info,
            hint: self.hint,
            slots: (0..slots).map(|_| Slot::Idle).collect(),
            // The worker warms every slot up through `submit` (slot 0 first, timed).
            warmup_left: slots,
            script: self.script,
            done_tx,
            done_rx,
            seq: 0,
            _alive: self.alive,
        }
    }
}

#[derive(Debug)]
enum Slot {
    Idle,
    Busy { step: Step, ready_at: Instant },
    Dead(String),
}

/// The per-worker fake inference state.
#[derive(Debug)]
pub struct FakeBackend {
    info: ModelInfo,
    /// The hint it was "compiled" with.
    hint: crate::profile::PerfHint,
    script: FakeScript,
    slots: Vec<Slot>,
    /// Submits still owed to the warm-up of slots 1.. (they do not consume steps).
    warmup_left: usize,
    done_tx: Sender<Completion>,
    done_rx: Receiver<Completion>,
    seq: u64,
    /// Counted alive until this backend drops.
    _alive: Alive,
}

impl Drop for FakeBackend {
    fn drop(&mut self) {
        if let Some(f) = &self.script.on_drop {
            (f.0)();
        }
    }
}

impl FakeBackend {
    pub(crate) fn info(&self) -> &ModelInfo {
        &self.info
    }

    pub(crate) fn slots(&self) -> usize {
        self.slots.len()
    }

    pub(crate) fn hint(&self) -> crate::profile::PerfHint {
        self.hint
    }

    pub(crate) fn completions(&self) -> &Receiver<Completion> {
        &self.done_rx
    }

    pub(crate) fn is_busy(&self, slot: usize) -> bool {
        matches!(self.slots.get(slot), Some(Slot::Busy { .. }))
    }

    pub(crate) fn is_healthy(&self) -> bool {
        !self.slots.iter().any(|s| matches!(s, Slot::Dead(_)))
    }

    pub(crate) fn submit(
        &mut self,
        slot: usize,
        chw: &[f32],
        _extra: &[ExtraInput],
    ) -> Result<u64> {
        match self.slots.get(slot) {
            None => anyhow::bail!("fake: no slot {slot}"),
            Some(Slot::Busy { .. }) => anyhow::bail!("fake: slot {slot} is busy"),
            Some(Slot::Dead(reason)) => {
                return Err(SessionDead {
                    slot,
                    reason: reason.clone(),
                }
                .into());
            }
            Some(Slot::Idle) => {}
        }
        self.seq += 1;
        let seq = self.seq;
        let step = if self.warmup_left > 0 {
            self.warmup_left -= 1;
            self.script.log(Call::WarmupSubmit { slot });
            let faults = &self.script.warmup_faults;
            match faults.iter().find(|(s, _)| *s == slot).map(|(_, f)| *f) {
                Some(WarmupFault::Refused) => {
                    anyhow::bail!("fake: slot {slot}: CL_OUT_OF_RESOURCES")
                }
                Some(WarmupFault::Fails) => Step::Fail(format!("fake: slot {slot} failed")),
                Some(WarmupFault::Hangs) => Step::Hang,
                None => Step::Ok(vec![yolo26_output(&[])], Duration::ZERO),
            }
        } else {
            let mut st = self.script.shared.state.lock_recover();
            st.calls.push(Call::Submit { slot, seq });
            st.inputs.push(chw.to_vec());
            let step = st
                .steps
                .pop_front()
                .unwrap_or_else(|| Step::Ok(vec![yolo26_output(&[])], Duration::ZERO));
            if matches!(step, Step::Hang) {
                if st.released.is_some() {
                    // Released before it was submitted: completes at once.
                    let _ = self.done_tx.send(Completion {
                        slot,
                        seq,
                        at: Instant::now(),
                    });
                } else {
                    st.hung.push((self.done_tx.clone(), slot, seq));
                }
            }
            step
        };
        let delay = match &step {
            Step::Ok(_, d) => *d,
            Step::Fail(_) | Step::Hang | Step::Panic => Duration::ZERO,
        };
        if !matches!(step, Step::Hang) {
            let tx = self.done_tx.clone();
            let send = move || {
                std::thread::sleep(delay);
                let _ = tx.send(Completion {
                    slot,
                    seq,
                    at: Instant::now(),
                });
            };
            if delay.is_zero() {
                send();
            } else {
                std::thread::spawn(send);
            }
        }
        if let Some(s) = self.slots.get_mut(slot) {
            *s = Slot::Busy {
                step,
                ready_at: Instant::now() + delay,
            };
        }
        Ok(seq)
    }

    pub(crate) fn collect(&mut self, slot: usize) -> Result<Vec<NamedOutput>> {
        self.script.log(Call::Collect { slot });
        let Some(cell) = self.slots.get_mut(slot) else {
            anyhow::bail!("fake: no slot {slot}");
        };
        let taken = std::mem::replace(cell, Slot::Idle);
        let (step, ready_at) = match taken {
            Slot::Busy { step, ready_at, .. } => (step, ready_at),
            Slot::Dead(reason) => {
                *cell = Slot::Dead(reason.clone());
                return Err(SessionDead { slot, reason }.into());
            }
            Slot::Idle => anyhow::bail!("fake: no inference in flight on slot {slot}"),
        };
        match step {
            Step::Ok(outs, _) => {
                std::thread::sleep(ready_at.saturating_duration_since(Instant::now()));
                Ok(outs)
            }
            Step::Fail(msg) => Err(anyhow::anyhow!(msg)),
            Step::Panic => {
                let reason = format!("session thread {slot} panicked during inference (fake)");
                *cell = Slot::Dead(reason.clone());
                Err(SessionDead { slot, reason }.into())
            }
            Step::Hang => {
                let deadline = Instant::now() + HANG_LIMIT;
                let mut st = self.script.shared.state.lock_recover();
                while st.released.is_none() {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        anyhow::bail!("fake: hung inference never released");
                    }
                    st = self
                        .script
                        .shared
                        .cv
                        .wait_timeout(st, left)
                        .unwrap_or_else(|e| e.into_inner())
                        .0;
                }
                st.released
                    .clone()
                    .unwrap_or_else(|| Ok(Vec::new()))
                    .map_err(|e| anyhow::anyhow!(e))
            }
        }
    }

    pub(crate) fn recycle(&mut self, _slot: usize, _outs: Vec<NamedOutput>) {}

    /// Cancel everything in flight (a hung inference is dropped, like a cancelled request).
    pub(crate) fn abort(&mut self) {
        self.script.log(Call::Abort);
        let mut st = self.script.shared.state.lock_recover();
        st.hung.clear();
        if self.script.abort_hangs {
            let waited = self
                .script
                .shared
                .cv
                .wait_timeout_while(st, HANG_LIMIT, |st| st.released.is_none());
            drop(waited);
        } else {
            drop(st);
        }
        for s in &mut self.slots {
            if matches!(s, Slot::Busy { .. }) {
                *s = Slot::Idle;
            }
        }
    }

    pub(crate) fn infer_into(
        &mut self,
        chw: &[f32],
        _extra: &[ExtraInput],
        outs: &mut Vec<NamedOutput>,
    ) -> Result<()> {
        self.script.log(Call::Infer);
        *outs = match &self.script.infer_fn {
            Some(f) => (f.0)(chw),
            None => vec![yolo26_output(&[])],
        };
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn backend(slots: usize) -> (FakeScript, FakeBackend) {
        let script = FakeScript::new(slots, (32, 32));
        let req = LoadRequest {
            path: PathBuf::from("fake.onnx"),
            requested: "auto".into(),
            gpu_precision: None,
            no_cache: false,
        };
        let b = script
            .compile(
                &req,
                "openvino:cpu",
                false,
                &crate::profile::DeviceTuning::SERIAL,
            )
            .into_backend();
        (script, b)
    }

    #[test]
    fn steps_play_in_order_with_completions() {
        let (script, mut b) = backend(2);
        // The warm-up submits (one per slot) do not consume a step.
        b.submit(0, &[], &[]).unwrap();
        b.collect(0).unwrap();
        b.submit(1, &[], &[]).unwrap();
        b.collect(1).unwrap();
        // The worker drops warm-up completions the same way.
        while b.completions().try_recv().is_ok() {}
        script.push([
            Step::detections(&[[1.0, 2.0, 3.0, 4.0, 0.9, 0.0]], Duration::from_millis(5)),
            Step::Fail("boom".into()),
            Step::Panic,
        ]);
        let s1 = b.submit(0, &[], &[]).unwrap();
        let c = b
            .completions()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert_eq!((c.slot, c.seq), (0, s1));
        let outs = b.collect(0).unwrap();
        assert_eq!(outs[0].shape, vec![1, 1, 6]);
        b.submit(0, &[], &[]).unwrap();
        assert_eq!(format!("{:#}", b.collect(0).unwrap_err()), "boom");
        b.submit(1, &[], &[]).unwrap();
        let e = b.collect(1).unwrap_err();
        assert!(super::super::is_session_dead(&e));
        assert!(!b.is_healthy());
        assert!(b.submit(1, &[], &[]).is_err());
        assert_eq!(script.submits(), 3);
        assert_eq!(script.remaining(), 0);
    }

    #[test]
    fn hang_blocks_until_released() {
        let (script, mut b) = backend(1);
        // Warm-up first (it answers unless `warmup_faults` says otherwise).
        b.submit(0, &[], &[]).unwrap();
        b.collect(0).unwrap();
        while b.completions().try_recv().is_ok() {}
        script.push([Step::Hang]);
        let seq = b.submit(0, &[], &[]).unwrap();
        assert!(b.completions().try_recv().is_err());
        let s2 = script.clone();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            s2.release(Err("device lost".into()));
        });
        let c = b
            .completions()
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert_eq!(c.seq, seq);
        assert_eq!(format!("{:#}", b.collect(0).unwrap_err()), "device lost");
        t.join().unwrap();
        b.abort();
        assert_eq!(script.calls().last(), Some(&Call::Abort));
    }
}
