//! In-process tests of the run loop (PL-12): a real worker thread, spawned like the registry
//! does (`spawn_worker`, bounded crossbeam channel, shared `PrepPool`), on the scripted
//! `backend::fake` runtime. They cover FIFO replies with several slots, a prep failure in the
//! middle, the timeout before submit, shutdown with a busy slot, and the stuck-inference path.

use super::watch::{BROKEN_PREFIX, STUCK_PREFIX};
use super::*;
use crate::backend::Candidate;
use crate::backend::fake::{Call, FakeScript, Step, WarmupFault, yolo26_output};
use crate::image::RgbImage;
use crate::metrics::{ModelMetrics, RouteFallback};
use crate::model::ModelFamilyKind;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use tokio::sync::oneshot;

mod lazy;

/// Model input (width, height) of the fake model.
const INPUT: (u32, u32) = (64, 64);
/// Generous bound for anything that should happen "at once": a limit for a test that would
/// otherwise hang, not a speed claim (CI runners stall for seconds).
const SOON: Duration = Duration::from_secs(30);
/// Worker queue length. Tests submit with `try_send` (as the server does) and send up to
/// `MAX_CONSECUTIVE_DEGENERATE + 1` requests before waiting, so the queue must hold a whole
/// burst: with 16, a slow runner whose worker had not drained 10 of 26 yet got `Full`.
const QUEUE: usize = 64;
const _: () = assert!(QUEUE > super::run::MAX_CONSECUTIVE_DEGENERATE as usize + 1);

fn classes() -> Vec<String> {
    (0..5).map(|i| format!("c{i}")).collect()
}

/// A 64x48 JPEG (letterboxed into the 64x64 input with 8 px of padding above and below).
fn jpeg() -> Vec<u8> {
    let (w, h) = (64u32, 48u32);
    let img = RgbImage {
        width: w,
        height: h,
        rgb: (0..w * h * 3).map(|i| (i % 251) as u8).collect(),
    };
    crate::image::encode_jpeg(&img, 90).unwrap()
}

/// One detection of class `class` (score 0.9) in model-input pixels.
fn det(class: usize, delay_ms: u64) -> Step {
    Step::detections(
        &[[10.0, 18.0, 30.0, 38.0, 0.9, class as f32]],
        Duration::from_millis(delay_ms),
    )
}

struct Harness {
    /// Shared so a [`Peers`] directory can point at it (weakly).
    handle: Arc<WorkerHandle>,
    script: FakeScript,
    shutdown: CancellationToken,
    /// The worker's prep pool.
    prep: Arc<PrepPool>,
}

impl Harness {
    /// Spawn a worker on the fake runtime and wait until its model is ready.
    fn start(slots: usize, request_timeout: Duration) -> Self {
        let live = LiveSettings {
            request_timeout,
            ..LiveSettings::default()
        };
        Self::start_named("fake", slots, live, Peers::new())
    }

    /// [`Self::start`] for model `name` with `live` settings and the worker directory `peers`.
    fn start_named(name: &str, slots: usize, live: LiveSettings, peers: Peers) -> Self {
        Self::start_faulty(name, slots, live, peers, TestFaults::default())
    }

    /// [`Self::start_named`] with injected `faults`.
    fn start_faulty(
        name: &str,
        slots: usize,
        live: LiveSettings,
        peers: Peers,
        faults: TestFaults,
    ) -> Self {
        Self::start_cfg(name, slots, live, peers, faults, None, None)
    }

    /// [`Self::start_faulty`] with the worker's `concurrency` (hardware profile + config
    /// overrides) and the one candidate `only` it loads on.
    fn start_cfg(
        name: &str,
        slots: usize,
        live: LiveSettings,
        peers: Peers,
        faults: TestFaults,
        concurrency: Option<Concurrency>,
        only: Option<Candidate>,
    ) -> Self {
        let script = FakeScript::new(slots, INPUT);
        let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
        let path = PathBuf::from("fake.onnx");
        let prep = PrepPool::new(2);
        let cfg = WorkerConfig {
            name: name.into(),
            model: ModelConfig {
                path: path.clone(),
                family: ModelFamilyKind::Yolo26,
                ..ModelConfig::default()
            },
            device: DeviceSpec::Auto,
            load: LoadRequest {
                path,
                requested: "auto".into(),
                gpu_precision: None,
                no_cache: false,
            },
            classes: classes(),
            live: live.shared(),
            queue_size: QUEUE,
            lazy: false,
            can_use_gpu: false,
            wait: None,
            concurrency,
            prep: Some(prep.clone()),
            peers,
            only,
            make_room: None,
            recovering_from: None,
            faults: isolated(faults),
        };
        let metrics = Arc::new(ModelMetrics::new(name, "auto", ""));
        let shutdown = CancellationToken::new();
        let handle = Arc::new(spawn_worker(runtimes, cfg, metrics, shutdown.clone()));
        let h = Self {
            handle,
            script,
            shutdown,
            prep,
        };
        h.wait_for("the model to load", || {
            h.handle.state.get() == ModelState::Ready
        });
        h
    }

    fn send_at(&self, image: Vec<u8>, name: &str, enqueued: Instant) -> Reply {
        let (tx, rx) = oneshot::channel();
        let req = VisionDetectionRequest {
            min_confidence: 0.0,
            image_data: image.into(),
            image_name: name.into(),
            ..VisionDetectionRequest::default()
        };
        self.handle
            .sender
            .try_send(WorkItem::Detect(req, tx, enqueued))
            .unwrap();
        Reply(rx)
    }

    fn send(&self, name: &str) -> Reply {
        self.send_at(jpeg(), name, Instant::now())
    }

    fn wait_for(&self, what: &str, cond: impl Fn() -> bool) {
        let t = Instant::now();
        while !cond() {
            assert!(t.elapsed() < SOON, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// Cancel and join; returns how long the worker took to exit after the cancel.
    fn stop(self) -> Duration {
        let t = Instant::now();
        self.shutdown.cancel();
        match Arc::try_unwrap(self.handle) {
            Ok(h) => h.join(),
            Err(_) => panic!("a test still holds the worker handle"),
        }
        t.elapsed()
    }
}

struct Reply(oneshot::Receiver<VisionDetectionResponse>);

impl Reply {
    /// The reply, or None when it has not arrived yet.
    fn poll(&mut self) -> Option<VisionDetectionResponse> {
        match self.0.try_recv() {
            Ok(r) => Some(r),
            Err(oneshot::error::TryRecvError::Empty) => None,
            Err(oneshot::error::TryRecvError::Closed) => panic!("the worker dropped the reply"),
        }
    }

    fn wait(mut self) -> VisionDetectionResponse {
        let t = Instant::now();
        loop {
            if let Some(r) = self.poll() {
                return r;
            }
            assert!(t.elapsed() < SOON, "no reply");
            std::thread::sleep(Duration::from_millis(1));
        }
    }
}

/// Poll every reply until all arrived; each with the instant it was first seen. The last one is asked
/// first and a round has one instant: asked in order, two replies that come between two questions
/// would look swapped.
fn wait_all(mut replies: Vec<Reply>) -> Vec<(VisionDetectionResponse, Instant)> {
    let mut got: Vec<Option<(VisionDetectionResponse, Instant)>> =
        replies.iter().map(|_| None).collect();
    let t = Instant::now();
    while got.iter().any(Option::is_none) {
        assert!(t.elapsed() < SOON, "missing replies");
        let mut round = Vec::new();
        for (i, r) in replies.iter_mut().enumerate().rev() {
            if got[i].is_none()
                && let Some(resp) = r.poll()
            {
                round.push((i, resp));
            }
        }
        let seen = Instant::now();
        for (i, resp) in round {
            got[i] = Some((resp, seen));
        }
        std::thread::sleep(Duration::from_millis(1));
    }
    got.into_iter().map(Option::unwrap).collect()
}

fn label(r: &VisionDetectionResponse) -> &str {
    assert!(r.success, "{}", r.message);
    assert_eq!(r.predictions.len(), 1, "{r:?}");
    &r.predictions[0].label
}

#[test]
fn replies_keep_request_order_across_slots() {
    let h = Harness::start(2, Duration::from_secs(30));
    // Later requests finish first (slot 1 at once, slot 0 after 150 ms): replies must still
    // come in request order, each with its own detections.
    h.script
        .push([det(0, 150), det(1, 0), det(2, 60), det(3, 0), det(4, 20)]);
    let started = Instant::now();
    let replies: Vec<Reply> = (0..5).map(|i| h.send(&format!("img{i}.jpg"))).collect();
    let got = wait_all(replies);
    for (i, (r, _)) in got.iter().enumerate() {
        assert_eq!(label(r), format!("c{i}"), "request {i}");
        assert_eq!(r.executionProvider, "OpenVINO CPU (Fake CPU)");
    }
    for w in got.windows(2) {
        assert!(w[0].1 <= w[1].1, "replies out of order");
    }
    // Request 1 finished at once but waited for request 0.
    assert!(got[1].1 - started >= Duration::from_millis(140));
    // Two slots were used, the request submits are in order and the warm-up covered slot 1.
    let calls = h.script.calls();
    assert_eq!(calls[0], Call::WarmupSubmit { slot: 0 });
    assert_eq!(calls[1], Call::Collect { slot: 0 });
    assert_eq!(calls[2], Call::WarmupSubmit { slot: 1 });
    let submits: Vec<(usize, u64)> = calls
        .iter()
        .filter_map(|c| match c {
            Call::Submit { slot, seq } => Some((*slot, *seq)),
            _ => None,
        })
        .collect();
    assert_eq!(submits.len(), 5);
    assert!(submits.windows(2).all(|w| w[0].1 < w[1].1));
    assert!(submits.iter().any(|s| s.0 == 0) && submits.iter().any(|s| s.0 == 1));
    assert!(h.stop() < SOON);
}

#[test]
fn prep_failure_in_the_middle_answers_only_that_request() {
    let h = Harness::start(1, Duration::from_secs(30));
    h.script.push([det(0, 0), det(1, 0), det(3, 0), det(4, 0)]);
    let replies: Vec<Reply> = (0..5)
        .map(|i| {
            let image = if i == 2 {
                b"definitely not an image".to_vec()
            } else {
                jpeg()
            };
            h.send_at(image, &format!("img{i}.jpg"), Instant::now())
        })
        .collect();
    let got = wait_all(replies);
    for (i, (r, _)) in got.iter().enumerate() {
        if i == 2 {
            assert!(!r.success);
            assert!(r.error.is_some(), "{r:?}");
            assert_eq!(r.executionProvider, "OpenVINO CPU (Fake CPU)");
        } else {
            assert_eq!(label(r), format!("c{i}"), "request {i}");
        }
    }
    for w in got.windows(2) {
        assert!(w[0].1 <= w[1].1, "replies out of order");
    }
    assert_eq!(h.script.submits(), 4, "the bad image is never submitted");
    assert_eq!(h.script.remaining(), 0);
    h.stop();
}

#[test]
fn request_timed_out_before_submit_is_never_submitted() {
    let h = Harness::start(1, Duration::from_secs(2));
    h.script.push([det(0, 0), det(2, 0)]);
    let old = Instant::now()
        .checked_sub(Duration::from_secs(5))
        .unwrap_or_else(Instant::now);
    let a = h.send("a.jpg");
    let b = h.send_at(jpeg(), "b.jpg", old);
    let c = h.send("c.jpg");
    let got = wait_all(vec![a, b, c]);
    assert_eq!(label(&got[0].0), "c0");
    let dropped = &got[1].0;
    assert!(!dropped.success);
    assert!(
        dropped.message.starts_with("Request dropped: waited"),
        "{}",
        dropped.message
    );
    assert!(
        dropped.message.contains("(timeout 2000 ms)"),
        "{}",
        dropped.message
    );
    assert_eq!(
        dropped.dropped,
        Some(crate::metrics::DropReason::Timeout),
        "the drop is typed, not only worded"
    );
    assert_eq!(got[0].0.dropped, None);
    assert_eq!(label(&got[2].0), "c2");
    assert_eq!(h.script.submits(), 2);
    h.stop();
}

#[test]
fn shutdown_with_a_busy_slot_answers_everything_and_exits() {
    let h = Harness::start(1, Duration::from_secs(30));
    h.script.push([Step::Hang]);
    let first = h.send("hung.jpg");
    h.wait_for("the hung inference to start", || h.script.submits() == 1);
    // Three wait in the pipeline (slots + prep threads), the rest stay in the channel.
    let queued: Vec<Reply> = (0..5).map(|i| h.send(&format!("q{i}.jpg"))).collect();
    std::thread::sleep(Duration::from_millis(50));
    let script = h.script.clone();
    let exit = h.stop();
    // The loop re-checks the token at least every POLL; nothing waits for the hung inference,
    // which would hold the worker for the whole request timeout.
    assert!(exit < SOON, "worker took {exit:?} to exit");
    let mut all = vec![first];
    all.extend(queued);
    for (r, _) in wait_all(all) {
        assert!(!r.success);
        assert_eq!(r.message, "Model 'fake' is shutting down");
    }
    let calls = script.calls();
    assert!(calls.contains(&Call::Abort), "{calls:?}");
    // The only collect of slot 0 is the warm-up's; the hung request was never collected.
    let after_request = calls
        .iter()
        .position(|c| matches!(c, Call::Submit { .. }))
        .unwrap();
    assert!(
        !calls[after_request..].contains(&Call::Collect { slot: 0 }),
        "{calls:?}"
    );
    assert_eq!(script.submits(), 1);
}

/// The model is marked stuck or broken. `StuckWatch` sets the flag, then the state, so a test that
/// waited for the flag alone could read the state between the two stores on a starved runner.
fn marked_failed(h: &Harness) -> bool {
    h.handle.is_stuck() && matches!(h.handle.state.get(), ModelState::Failed(_))
}

/// A hung inference outlasts the request timeout twice: the model turns `Failed` with the
/// stuck message while the worker is still blocked.
fn hang_until_stuck(h: &Harness) -> Reply {
    h.script.push([Step::Hang]);
    let a = h.send("hung.jpg");
    h.wait_for("the model to be marked stuck", || marked_failed(h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("expected Failed, got {:?}", h.handle.state.get());
    };
    assert!(msg.starts_with(STUCK_PREFIX), "{msg}");
    assert!(msg.contains("openvino:cpu"), "{msg}");
    a
}

#[test]
fn stuck_inference_fails_the_model_and_later_requests_fail_fast() {
    let h = Harness::start(1, Duration::from_millis(300));
    let a = hang_until_stuck(&h);
    let behind = h.send("behind.jpg");
    // The runtime finally gives up with an error: the model stays failed.
    h.script.release(Err("device lost".into()));
    let ra = a.wait();
    assert!(!ra.success);
    assert!(ra.message.contains("device lost"), "{}", ra.message);
    let rb = behind.wait();
    assert!(!rb.success);
    assert!(
        rb.message
            .starts_with("Model 'fake' is unavailable: inference stuck on"),
        "{}",
        rb.message
    );
    // Open routes get neither the runtime's error nor why the model is unavailable, whichever
    // way the request was answered.
    assert!(ra.public.is_some());
    assert!(!ra.for_open_route().message.contains("device lost"));
    let open = rb.for_open_route().message;
    assert!(open.starts_with("Model 'fake' is unavailable;"), "{open}");
    assert!(!open.contains("stuck"), "{open}");
    assert!(h.handle.is_stuck());
    // From now on the worker answers at once (the server answers 503 before even queuing): this
    // answer is no timeout's, and nothing reaches the engine.
    let submits = h.script.submits();
    let rc = h.send("later.jpg").wait();
    assert!(!rc.success);
    assert!(
        rc.message.contains("is unavailable: inference stuck"),
        "{}",
        rc.message
    );
    assert!(!rc.for_open_route().message.contains("stuck"));
    h.send("later2.jpg").wait();
    assert_eq!(h.script.submits(), submits, "the parked engine is not used");
    h.stop();
}

#[test]
fn stuck_inference_that_finishes_makes_the_model_ready_again() {
    let h = Harness::start(1, Duration::from_millis(300));
    let a = hang_until_stuck(&h);
    h.script.release(Ok(vec![yolo26_output(&[[
        10.0, 18.0, 30.0, 38.0, 0.9, 3.0,
    ]])]));
    assert_eq!(label(&a.wait()), "c3");
    h.wait_for("the model to be ready again", || {
        h.handle.state.get() == ModelState::Ready
    });
    assert!(!h.handle.is_stuck());
    h.script.push([det(1, 0)]);
    assert_eq!(label(&h.send("next.jpg").wait()), "c1");
    h.stop();
}

#[test]
fn dead_session_fails_the_model() {
    let h = Harness::start(1, Duration::from_secs(30));
    h.script
        .push([Step::Panic, Step::Fail("not reached".into())]);
    let r = h.send("a.jpg").wait();
    assert!(!r.success);
    assert!(r.message.contains("panicked"), "{}", r.message);
    h.wait_for("the model to fail", || marked_failed(&h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("expected Failed");
    };
    assert!(
        msg.starts_with(STUCK_PREFIX) && msg.contains("runtime error"),
        "{msg}"
    );
    let r = h.send("b.jpg").wait();
    assert!(r.message.contains("is unavailable"), "{}", r.message);
    assert_eq!(h.script.submits(), 1);
    h.stop();
}

/// A streak of inference errors (a reset GPU fails every `run`) marks the model broken, so
/// the supervisor can reload it instead of every request failing for good.
#[test]
fn repeated_inference_errors_fail_the_model() {
    use super::run::MAX_CONSECUTIVE_ERRORS;
    use super::watch::BROKEN_PREFIX;
    let h = Harness::start(1, Duration::from_secs(30));
    let n = MAX_CONSECUTIVE_ERRORS as usize;
    // One error short of the limit, then a success: still ready, streak reset.
    h.script
        .push(std::iter::repeat_n(Step::Fail("CUDA failure 700".into()), n - 1).chain([det(2, 0)]));
    let got = wait_all((0..n).map(|i| h.send(&format!("a{i}.jpg"))).collect());
    assert!(got[..n - 1].iter().all(|(r, _)| !r.success));
    assert_eq!(label(&got[n - 1].0), "c2");
    assert_eq!(h.handle.state.get(), ModelState::Ready);
    assert!(!h.handle.is_stuck());
    // The full streak: broken.
    h.script.push(std::iter::repeat_n(
        Step::Fail("CUDA failure 700".into()),
        n,
    ));
    let got = wait_all((0..n).map(|i| h.send(&format!("b{i}.jpg"))).collect());
    assert!(got.iter().all(|(r, _)| !r.success));
    h.wait_for("the model to be marked broken", || marked_failed(&h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("expected Failed, got {:?}", h.handle.state.get());
    };
    assert!(msg.starts_with(BROKEN_PREFIX), "{msg}");
    assert!(msg.contains("CUDA failure 700"), "{msg}");
    assert!(msg.contains("reloaded automatically"), "{msg}");
    let r = h.send("later.jpg").wait();
    assert!(
        r.message.contains("is unavailable: inference broken on"),
        "{}",
        r.message
    );
    assert_eq!(h.script.submits(), 2 * n, "the parked engine is not used");
    h.stop();
}

/// A reset device can answer every inference with unwritten (all-zero) buffers and no error:
/// enough of those in a row mark the model broken too.
/// A worker whose `submit` fails with what `error` makes while `on` is set.
fn failing_submits(
    slots: usize,
    error: impl Fn() -> anyhow::Error + Send + Sync + 'static,
) -> (Harness, Arc<AtomicBool>) {
    let on = Arc::new(AtomicBool::new(false));
    let flag = on.clone();
    let faults = TestFaults {
        submit: Some(Arc::new(move || {
            if flag.load(Ordering::SeqCst) {
                Err(error())
            } else {
                Ok(())
            }
        })),
        ..TestFaults::default()
    };
    let live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        ..LiveSettings::default()
    };
    let h = Harness::start_faulty("fake", slots, live, Peers::new(), faults);
    (h, on)
}

/// OpenVINO's `infer_async` after a GPU reset: every submit fails, no inference ever runs, and
/// nothing reaches `finish`. The model must still count as broken so the supervisor reloads it.
#[test]
fn repeated_submit_errors_fail_the_model() {
    let (h, on) = failing_submits(1, || anyhow::anyhow!("starting inference failed"));
    assert!(h.send("ok.jpg").wait().success);
    on.store(true, Ordering::SeqCst);
    for i in 0..run::MAX_CONSECUTIVE_ERRORS {
        assert_eq!(h.handle.state.get(), ModelState::Ready, "after {i} errors");
        let r = h.send(&format!("bad{i}.jpg")).wait();
        assert!(!r.success, "{r:?}");
    }
    h.wait_for("the model to be marked broken", || marked_failed(&h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("not failed");
    };
    assert!(msg.starts_with(BROKEN_PREFIX), "{msg}");
    assert!(msg.contains("starting inference failed"), "{msg}");
    // Fail-fast from here on, like a stuck inference.
    let r = h.send("after.jpg").wait();
    assert!(!r.success);
    assert!(r.message.contains("unavailable"), "{r:?}");
    h.stop();
}

/// One failed submit among good inferences is a per-request error, as on a completion.
#[test]
fn a_single_submit_error_keeps_the_model_ready() {
    let (h, on) = failing_submits(1, || anyhow::anyhow!("one bad start"));
    for i in 0..run::MAX_CONSECUTIVE_ERRORS * 2 {
        on.store(true, Ordering::SeqCst);
        assert!(!h.send(&format!("bad{i}.jpg")).wait().success);
        on.store(false, Ordering::SeqCst);
        assert!(h.send(&format!("good{i}.jpg")).wait().success);
    }
    assert_eq!(h.handle.state.get(), ModelState::Ready);
    assert!(!h.handle.is_stuck());
    h.stop();
}

/// ONNX Runtime's dead session answers `submit` with `SessionDead`: no later inference can
/// work, so the first one marks the model, as on a completion.
#[test]
fn dead_session_at_submit_fails_the_model_at_once() {
    let (h, on) = failing_submits(2, || {
        crate::backend::SessionDead {
            slot: 0,
            reason: "session thread exited".into(),
        }
        .into()
    });
    on.store(true, Ordering::SeqCst);
    let r = h.send("dead.jpg").wait();
    assert!(!r.success, "{r:?}");
    h.wait_for("the model to be marked stuck", || marked_failed(&h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("not failed");
    };
    assert!(msg.starts_with(STUCK_PREFIX), "{msg}");
    assert!(msg.contains("session thread exited"), "{msg}");
    h.stop();
}

/// A dead device is not held until the thread exits: the engine is given up as soon as the
/// model is marked, while its worker goes on answering.
#[test]
fn a_stuck_models_engine_is_freed_while_its_worker_lives() {
    let h = Harness::start(1, Duration::from_secs(30));
    h.script.push([Step::Panic]);
    assert!(!h.send("dead.jpg").wait().success);
    h.wait_for("the engine to be given up", || {
        h.script.calls().contains(&Call::Abort)
    });
    assert!(h.handle.is_stuck());
    let r = h.send("after.jpg").wait();
    assert!(r.message.contains("unavailable"), "{r:?}");
    assert!(h.stop() < SOON);
}

fn candidate(spec: &str, fell_back: bool) -> Candidate {
    let DeviceSpec::Device(device) = crate::backend::spec::parse(spec).unwrap() else {
        panic!("{spec} is no device");
    };
    Candidate {
        device,
        fell_back,
        note: None,
    }
}

/// A worker on the fake runtime, not waited for: `script` as given, `faults` on.
fn spawn_faulty(script: &FakeScript, faults: TestFaults) -> (WorkerHandle, CancellationToken) {
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let shutdown = CancellationToken::new();
    let handle = spawn_on(runtimes, faults, shutdown.clone());
    (handle, shutdown)
}

/// `faults` with reapers of its own, unless it brings some: a hang one test plays never keeps
/// another test's worker from its device.
fn isolated(mut faults: TestFaults) -> TestFaults {
    faults
        .reapers
        .get_or_insert_with(super::reap::Reapers::leaked);
    faults
}

/// [`spawn_faulty`] on the given `runtimes`, stopped by `shutdown`.
fn spawn_on(
    runtimes: Arc<Mutex<Runtimes>>,
    faults: TestFaults,
    shutdown: CancellationToken,
) -> WorkerHandle {
    let metrics = Arc::new(ModelMetrics::new("fake", "auto", ""));
    spawn_worker(runtimes, faulty_cfg(faults), metrics, shutdown)
}

/// The worker config of [`spawn_on`].
fn faulty_cfg(faults: TestFaults) -> WorkerConfig {
    let path = PathBuf::from("fake.onnx");
    WorkerConfig {
        name: "fake".into(),
        model: ModelConfig {
            path: path.clone(),
            family: ModelFamilyKind::Yolo26,
            ..ModelConfig::default()
        },
        device: DeviceSpec::Auto,
        load: LoadRequest {
            path,
            requested: "auto".into(),
            gpu_precision: None,
            no_cache: false,
        },
        classes: classes(),
        live: LiveSettings::default().shared(),
        queue_size: QUEUE,
        lazy: false,
        can_use_gpu: false,
        wait: None,
        concurrency: None,
        prep: Some(PrepPool::new(1)),
        peers: Peers::new(),
        only: None,
        make_room: None,
        recovering_from: None,
        faults: isolated(faults),
    }
}

/// A warm-up that never answers: the worker goes on to the next candidate at once, and the
/// backend is stopped and freed on another thread instead of being leaked for ever. Every
/// candidate hangs here (they share the script), so the abort of each is visible.
#[test]
fn an_abandoned_warm_up_is_freed_by_a_reaper_and_the_worker_goes_on() {
    let mut script = FakeScript::new(1, INPUT);
    script.warmup_faults = vec![(0, WarmupFault::Hangs)];
    script.abort_hangs = true;
    let faults = TestFaults {
        candidates: Some(vec![
            candidate("openvino:gpu", false),
            candidate("openvino:cpu", true),
        ]),
        warmup_timeout: Some(Duration::from_millis(50)),
        ..TestFaults::default()
    };
    let (handle, shutdown) = spawn_faulty(&script, faults);
    let t = Instant::now();
    while !matches!(handle.state.get(), ModelState::Failed(_)) {
        assert!(t.elapsed() < SOON, "no outcome");
        std::thread::sleep(Duration::from_millis(2));
    }
    let ModelState::Failed(msg) = handle.state.get() else {
        unreachable!();
    };
    assert!(msg.contains("did not finish"), "{msg}");
    while script.calls().iter().filter(|c| **c == Call::Abort).count() < 2 {
        assert!(t.elapsed() < SOON, "not stopped: {:?}", script.calls());
        std::thread::sleep(Duration::from_millis(2));
    }
    // This test's hang is its own: other tests load on such a device meanwhile.
    let gpu = candidate("openvino:gpu", false).device;
    assert_eq!(super::hung_device(&gpu), None);
    script.release(Ok(Vec::new()));
    wait_until("the backends to be freed", || script.alive() == 0);
    // A hang may pass: this candidate is worth another try.
    let better = handle.better().expect("a better device");
    assert_eq!(
        better.candidate.device,
        candidate("openvino:gpu", false).device
    );
    assert_eq!(
        better.failure,
        crate::backend::plan::LoadFailure::DeviceLost
    );
    shutdown.cancel();
    handle.join();
}

#[test]
fn all_zero_outputs_fail_the_model() {
    use super::run::MAX_CONSECUTIVE_DEGENERATE;
    use super::watch::BROKEN_PREFIX;
    let h = Harness::start(1, Duration::from_secs(30));
    let n = MAX_CONSECUTIVE_DEGENERATE as usize;
    let zeros = || Step::Ok(vec![yolo26_output(&[[0.0; 6]; 3])], Duration::ZERO);
    // Empty results are not degenerate; a real detection resets the streak.
    h.script
        .push(std::iter::repeat_with(zeros).take(n - 1).chain([
            Step::Ok(vec![yolo26_output(&[])], Duration::ZERO),
            det(1, 0),
        ]));
    let got = wait_all((0..=n).map(|i| h.send(&format!("a{i}.jpg"))).collect());
    assert!(got.iter().all(|(r, _)| r.success));
    assert_eq!(h.handle.state.get(), ModelState::Ready);
    h.script.push(std::iter::repeat_with(zeros).take(n));
    let got = wait_all((0..n).map(|i| h.send(&format!("b{i}.jpg"))).collect());
    assert!(got.iter().all(|(r, _)| r.success && r.count == 0));
    h.wait_for("the model to be marked broken", || marked_failed(&h));
    let ModelState::Failed(msg) = h.handle.state.get() else {
        panic!("expected Failed");
    };
    assert!(
        msg.starts_with(BROKEN_PREFIX) && msg.contains("only zeros"),
        "{msg}"
    );
    h.stop();
}

#[test]
fn per_request_failure_keeps_the_model_ready() {
    let h = Harness::start(1, Duration::from_secs(30));
    h.script
        .push([Step::Fail("inference failed".into()), det(4, 0)]);
    let a = h.send("a.jpg");
    let b = h.send("b.jpg");
    let got = wait_all(vec![a, b]);
    assert!(!got[0].0.success);
    assert!(
        got[0].0.message.contains("inference failed"),
        "{}",
        got[0].0.message
    );
    assert_eq!(label(&got[1].0), "c4");
    assert_eq!(h.handle.state.get(), ModelState::Ready);
    h.stop();
}

/// A 64x48 gray JPEG (an IR frame for [`crate::image_stats`]).
fn gray_jpeg() -> Vec<u8> {
    let (w, h) = (64u32, 48u32);
    let img = RgbImage {
        width: w,
        height: h,
        rgb: (0..w * h).flat_map(|i| [(i % 200) as u8 + 30; 3]).collect(),
    };
    crate::image::encode_jpeg(&img, 90).unwrap()
}

#[test]
fn night_rules_and_static_memory_apply_in_the_worker() {
    use crate::model::filters::{FilterRules, SuppressReason};
    let h = Harness::start(1, Duration::from_secs(30));
    let mut live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        ..LiveSettings::default()
    };
    live.filters = FilterRules {
        night_confidence_threshold: Some(0.95),
        label_thresholds: [("C1".to_string(), 0.95)].into_iter().collect(),
        ..FilterRules::default()
    };
    live.static_suppression = crate::static_memory::StaticSuppression {
        enabled: true,
        hits: 2,
        labels: vec!["c2".into()],
        ..Default::default()
    };
    assert!(h.handle.set_live(live));
    // Day frame: c0 (0.9) kept; c1 under its label threshold.
    h.script.push([det(0, 0), det(1, 0)]);
    assert_eq!(label(&h.send("a.jpg").wait()), "c0");
    let r = h.send("a.jpg").wait();
    assert!(r.success && r.predictions.is_empty(), "{r:?}");
    // IR frame: the night threshold removes c0.
    h.script.push([det(0, 0)]);
    let r = h.send_at(gray_jpeg(), "a.jpg", Instant::now()).wait();
    assert!(r.success && r.predictions.is_empty(), "{r:?}");
    // The same c2 box from one camera: reported twice, then static.
    h.script.push((0..4).map(|_| det(2, 0)));
    let counts: Vec<usize> = (0..4)
        .map(|_| {
            h.send("Driveway.20240101_1200.jpg")
                .wait()
                .predictions
                .len()
        })
        .collect();
    assert_eq!(counts, [1, 1, 0, 0]);
    let m = &h.handle.metrics;
    assert_eq!(m.suppressed(SuppressReason::LabelThreshold), 1);
    assert_eq!(m.suppressed(SuppressReason::NightThreshold), 1);
    assert_eq!(m.suppressed(SuppressReason::Static), 2);
    assert!(h.stop() < SOON);
}

#[test]
fn night_threshold_runs_the_same_model_with_another_threshold() {
    let h = Harness::start(1, Duration::from_secs(30));
    let live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        confidence_threshold: 0.95,
        night_threshold: Some(0.5),
        ..LiveSettings::default()
    };
    assert!(h.handle.set_live(live));
    // Day frame: the 0.9 box is under the day threshold.
    h.script.push([det(0, 0)]);
    let r = h.send("a.jpg").wait();
    assert!(r.success && r.predictions.is_empty(), "{r:?}");
    // IR frame: the lower night threshold keeps it, on this model.
    h.script.push([det(0, 0)]);
    let r = h.send_at(gray_jpeg(), "a.jpg", Instant::now()).wait();
    assert_eq!(label(&r), "c0");
    assert_eq!(h.script.submits(), 2);
    assert!(h.stop() < SOON);
}

/// Live settings of a test model: a long timeout and `night_model`.
fn live_with_night(night: Option<&str>) -> LiveSettings {
    LiveSettings {
        request_timeout: Duration::from_secs(30),
        night_model: night.map(str::to_string),
        ..LiveSettings::default()
    }
}

/// A primary model "day" with `night_model: night` and the model "night", both served
/// through one [`Peers`] directory (as the registry publishes it).
fn day_and_night(night_live: LiveSettings) -> (Harness, Harness, Peers) {
    let peers = Peers::new();
    let night = Harness::start_named("night", 1, night_live, peers.clone());
    let day = Harness::start_named("day", 1, live_with_night(Some("Night")), peers.clone());
    peers.publish([&day.handle, &night.handle]);
    (day, night, peers)
}

#[test]
fn ir_frame_is_answered_by_the_night_model_and_day_frame_by_the_primary() {
    let (day, night, _peers) = day_and_night(live_with_night(None));
    night.script.push([det(3, 0)]);
    day.script.push([det(1, 0)]);
    // An IR frame first, a day frame right behind it: neither waits for the other.
    let ir = day.send_at(gray_jpeg(), "ir.jpg", Instant::now());
    let colour = day.send("day.jpg");
    let got = wait_all(vec![ir, colour]);
    assert_eq!(label(&got[0].0), "c3", "answered by the night model");
    assert_eq!(label(&got[1].0), "c1", "answered by the primary");
    // Same response shape: the night model's provider and timings, the module id.
    let r = &got[0].0;
    assert_eq!(r.executionProvider, "OpenVINO CPU (Fake CPU)");
    assert_eq!(r.moduleId, crate::MODULE_ID);
    assert_eq!(r.command, "detect");
    assert_eq!(r.message, "Found 1 objects");
    assert_eq!(night.script.submits(), 1);
    assert_eq!(
        night.prep.jobs_done(),
        1,
        "the forwarded frame was prepared on the prep pool"
    );
    assert_eq!(
        day.script.submits(),
        1,
        "only the day frame ran on the primary"
    );
    assert_eq!(day.handle.metrics.night_routed(), 1);
    assert_eq!(night.handle.metrics.night_routed(), 0);
    assert_eq!(night.handle.metrics.inference_ms.count(), 1);
    for r in RouteFallback::ALL {
        assert_eq!(day.handle.metrics.night_fallback(r), 0, "{r:?}");
    }
    day.stop();
    night.stop();
}

#[test]
fn the_night_models_own_filters_apply_to_forwarded_frames() {
    use crate::model::filters::{FilterRules, SuppressReason};
    let mut live = live_with_night(None);
    live.filters = FilterRules {
        night_confidence_threshold: Some(0.95),
        ..FilterRules::default()
    };
    let (day, night, _peers) = day_and_night(live);
    night.script.push([det(0, 0)]);
    let r = day.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait();
    // The forwarded stats say IR: the night model's night threshold removed the 0.9 box.
    assert!(r.success && r.predictions.is_empty(), "{r:?}");
    assert_eq!(
        night
            .handle
            .metrics
            .suppressed(SuppressReason::NightThreshold),
        1
    );
    assert_eq!(
        day.handle
            .metrics
            .suppressed(SuppressReason::NightThreshold),
        0
    );
    day.stop();
    night.stop();
}

/// A forwarded frame is the original (not the primary's enhanced copy), preprocessed with
/// the night model's own modes for the scene the primary measured.
#[test]
fn forwarded_frames_use_the_night_models_own_preprocessing() {
    use crate::model::enhance::{Preprocess, PreprocessModes};
    let modes = |night| PreprocessModes {
        preprocess: Preprocess::None,
        night_preprocess: Some(night),
    };
    let mut night_live = live_with_night(None);
    night_live.preprocess = modes(Preprocess::Gamma(0.5));
    let peers = Peers::new();
    let night = Harness::start_named("night", 1, night_live, peers.clone());
    let mut day_live = live_with_night(Some("night"));
    // A strong darkening on the primary: visible in the tensor if it leaked into the frame.
    day_live.preprocess = modes(Preprocess::Gamma(3.0));
    let day = Harness::start_named("day", 1, day_live, peers.clone());
    peers.publish([&day.handle, &night.handle]);
    night.script.push([det(3, 0)]);
    let r = day.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait();
    assert_eq!(label(&r), "c3");
    let want = |m| {
        // The fake model is a YOLO26: letterbox, no normalization.
        let spec =
            crate::prep::PrepSpec::new(INPUT.0, INPUT.1, crate::model::ResizeMode::Letterbox, None);
        let mut pre = spec.preprocessor();
        let tensors = crate::prep::TensorPool::new();
        let p = crate::prep::PrepPool::prepare_now(
            &mut pre,
            &tensors,
            &gray_jpeg(),
            &spec,
            false,
            modes(m),
        )
        .unwrap();
        p.chw.to_vec()
    };
    let got = night.script.inputs();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0], want(Preprocess::Gamma(0.5)));
    assert_ne!(got[0], want(Preprocess::None), "the enhancement ran");
    assert_eq!(day.script.submits(), 0);
    day.stop();
    night.stop();
}

#[test]
fn unavailable_night_model_falls_back_to_the_primary() {
    use crossbeam_channel::bounded;
    use std::sync::atomic::AtomicUsize;
    let peers = Peers::new();
    let day = Harness::start_named("day", 1, live_with_night(Some("night")), peers.clone());
    let m = || Arc::new(ModelMetrics::new("night", "auto", ""));
    let ir = |h: &Harness| h.send_at(gray_jpeg(), "ir.jpg", Instant::now());
    // Unknown (nothing published yet).
    day.script.push([det(0, 0)]);
    assert_eq!(label(&ir(&day).wait()), "c0");
    assert_eq!(day.handle.metrics.night_fallback(RouteFallback::Unknown), 1);
    // Failed / loading.
    let failed = Arc::new(WorkerHandle::failed("night", "broken", m()));
    peers.publish([&day.handle, &failed]);
    day.script.push([det(1, 0)]);
    assert_eq!(label(&ir(&day).wait()), "c1");
    assert_eq!(
        day.handle.metrics.night_fallback(RouteFallback::NotReady),
        1
    );
    // Ready but its queue is full.
    let (tx, _keep_rx) = bounded(1);
    let mut full = WorkerHandle::failed("night", "unused", m());
    full.state.set(ModelState::Ready);
    full.sender = tx;
    full.soft_capacity = Arc::new(AtomicUsize::new(1));
    let (tx2, _r) = oneshot::channel();
    full.sender
        .try_send(WorkItem::Detect(
            VisionDetectionRequest::default(),
            tx2,
            Instant::now(),
        ))
        .unwrap();
    let full = Arc::new(full);
    peers.publish([&day.handle, &full]);
    day.script.push([det(2, 0)]);
    assert_eq!(label(&ir(&day).wait()), "c2");
    assert_eq!(
        day.handle.metrics.night_fallback(RouteFallback::QueueFull),
        1
    );
    // Ready, room, but its worker is gone (a reload in between).
    let (tx, rx) = bounded(4);
    drop(rx);
    let mut gone = WorkerHandle::failed("night", "unused", m());
    gone.state.set(ModelState::Ready);
    gone.sender = tx;
    gone.soft_capacity = Arc::new(AtomicUsize::new(4));
    let gone = Arc::new(gone);
    peers.publish([&day.handle, &gone]);
    day.script.push([det(3, 0)]);
    assert_eq!(label(&ir(&day).wait()), "c3");
    assert_eq!(day.handle.metrics.night_fallback(RouteFallback::Stopped), 1);
    // A dropped handle (retired worker) is not kept alive by the directory.
    drop(gone);
    day.script.push([det(4, 0)]);
    assert_eq!(label(&ir(&day).wait()), "c4");
    assert_eq!(day.handle.metrics.night_fallback(RouteFallback::Unknown), 2);
    assert_eq!(day.handle.metrics.night_routed(), 0);
    assert_eq!(day.script.submits(), 5);
    drop((failed, full));
    day.stop();
}

#[test]
fn forwarded_requests_are_never_forwarded_again() {
    // A cycle the config validation rejects; the workers must still not bounce frames.
    let (day, night, _peers) = day_and_night(live_with_night(Some("day")));
    night.script.push([det(2, 0)]);
    let r = day.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait();
    assert_eq!(label(&r), "c2");
    assert_eq!(day.script.submits(), 0);
    assert_eq!(night.script.submits(), 1);
    // The primary counts the frame after handing it over, so the night model's reply can come first.
    wait_until("the primary to count the routed frame", || {
        day.handle.metrics.night_routed() == 1
    });
    assert_eq!(night.handle.metrics.night_routed(), 0);
    for r in RouteFallback::ALL {
        assert_eq!(night.handle.metrics.night_fallback(r), 0, "{r:?}");
    }
    // Pointing at itself is ignored too.
    let peers = Peers::new();
    let me = Harness::start_named("me", 1, live_with_night(Some("ME")), peers.clone());
    peers.publish([&me.handle]);
    me.script.push([det(1, 0)]);
    assert_eq!(
        label(&me.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait()),
        "c1"
    );
    assert_eq!(me.handle.metrics.night_fallback(RouteFallback::Unknown), 1);
    me.stop();
    day.stop();
    night.stop();
}

/// The cascade API: another worker sends a decoded frame and gets the answer on a crossbeam
/// channel; a spent deadline is a drop.
#[test]
fn decoded_frames_can_be_answered_to_another_worker() {
    let h = Harness::start(1, Duration::from_secs(30));
    let img = crate::image::decode(&gray_jpeg()).unwrap();
    let stats = crate::image_stats::ImageStats::compute(&img);
    assert_ne!(stats.scene(), crate::image_stats::Scene::Day);
    let decoded = |deadline: Instant, reply: super::Reply| {
        WorkItem::DetectDecoded(Box::new(Decoded {
            img: super::frames::Kept::unaccounted(img.clone()),
            stats,
            image_name: "crop.jpg".into(),
            min_confidence: 0.0,
            request_id: "abcd1234".into(),
            enqueued: Instant::now(),
            deadline,
            decode: Duration::from_millis(3),
            reply,
            from: "primary".into(),
            purpose: super::Purpose::Verify,
            original: None,
            upload: None,
            peer: None,
        }))
    };
    h.script.push([det(4, 0)]);
    let (tx, rx) = crossbeam_channel::bounded(1);
    let prepared = h.prep.jobs_done();
    h.handle
        .sender
        .try_send(decoded(Instant::now() + SOON, super::Reply::Worker(tx)))
        .unwrap();
    let r = rx.recv_timeout(SOON).unwrap();
    assert_eq!(label(&r), "c4");
    // Prepared by the prep pool, not on the receiving model's inference thread.
    assert_eq!(h.prep.jobs_done(), prepared + 1);
    // Letterboxed for this model like a decoded upload: same box as from the JPEG.
    assert_eq!(
        (r.predictions[0].x_min, r.predictions[0].y_min),
        (10, 10),
        "{r:?}"
    );
    let (tx, rx) = crossbeam_channel::bounded(1);
    h.handle
        .sender
        .try_send(decoded(Instant::now(), super::Reply::Worker(tx)))
        .unwrap();
    let r = rx.recv_timeout(SOON).unwrap();
    assert!(!r.success);
    assert!(
        r.message.starts_with("Request dropped: waited"),
        "{}",
        r.message
    );
    assert_eq!(h.script.submits(), 1);
    h.stop();
}

// ---- Verifier cascade (`verify`) ----

use crate::verify::{Outcome, VerifyConfig, VerifyMode};

/// A box covering the whole model input: in a crop it is the whole crop, which overlaps the
/// centred candidate box with IoU 1 / (1 + 2 * 0.2)^2 = 0.51 (pad 0.2).
fn whole(class: usize, score: f32, delay_ms: u64) -> Step {
    Step::detections(
        &[[0.0, 0.0, 64.0, 64.0, score, class as f32]],
        Duration::from_millis(delay_ms),
    )
}

fn nothing() -> Step {
    Step::detections(&[], Duration::ZERO)
}

/// Live settings of a primary verified by `verifier` (labels `c1`, the other defaults).
fn live_verified(verifier: &str, tweak: impl FnOnce(&mut VerifyConfig)) -> LiveSettings {
    let mut v = VerifyConfig {
        labels: vec!["C1".into()],
        ..VerifyConfig::with_model(verifier)
    };
    tweak(&mut v);
    LiveSettings {
        request_timeout: Duration::from_secs(30),
        verify: Some(v),
        ..LiveSettings::default()
    }
}

/// "primary" verified by "checker" (`checker_live`), both in one [`Peers`] directory.
fn primary_and_checker(
    primary_live: LiveSettings,
    checker_live: LiveSettings,
) -> (Harness, Harness, Peers) {
    let peers = Peers::new();
    let checker = Harness::start_named("checker", 1, checker_live, peers.clone());
    let primary = Harness::start_named("primary", 1, primary_live, peers.clone());
    peers.publish([&primary.handle, &checker.handle]);
    (primary, checker, peers)
}

fn ir(h: &Harness, name: &str) -> Reply {
    h.send_at(gray_jpeg(), name, Instant::now())
}

fn labels(r: &VisionDetectionResponse) -> Vec<&str> {
    assert!(r.success, "{}", r.message);
    assert_eq!(r.count as usize, r.predictions.len());
    assert_eq!(r.message, format!("Found {} objects", r.predictions.len()));
    r.predictions.iter().map(|p| p.label.as_str()).collect()
}

#[test]
fn verifier_keeps_confirmed_and_drops_rejected_candidates() {
    use crate::model::filters::{FilterRules, SuppressReason};
    // The checker's own rules must not apply to checks: a night threshold above every score,
    // an object filter without c1, and a verifier of its own pointing back at the primary.
    let mut checker_live = live_verified("primary", |_| {});
    checker_live.filters = FilterRules {
        night_confidence_threshold: Some(0.99),
        ..FilterRules::default()
    };
    checker_live.object_filter = vec!["c4".into()];
    let (primary, checker, _peers) =
        primary_and_checker(live_verified("checker", |_| {}), checker_live);
    // Confirmed; answered with nothing; confirmed with another label; confirmed too unsure.
    checker.script.push([
        whole(1, 0.9, 0),
        nothing(),
        whole(2, 0.9, 0),
        whole(1, 0.3, 0),
    ]);
    primary.script.push((0..4).map(|_| det(1, 0)));
    let got: Vec<Vec<String>> = (0..4)
        .map(|i| {
            labels(&ir(&primary, &format!("ir{i}.jpg")).wait())
                .into_iter()
                .map(str::to_string)
                .collect()
        })
        .collect();
    assert_eq!(got, [vec!["c1".to_string()], vec![], vec![], vec![]]);
    // A non-candidate passes unchanged next to a rejected candidate.
    checker.script.push([nothing()]);
    primary.script.push([Step::detections(
        &[
            [10.0, 18.0, 30.0, 38.0, 0.9, 0.0],
            [40.0, 18.0, 60.0, 38.0, 0.8, 1.0],
        ],
        Duration::ZERO,
    )]);
    assert_eq!(labels(&ir(&primary, "two.jpg").wait()), ["c0"]);
    let m = &primary.handle.metrics;
    assert_eq!(m.verified(Outcome::Kept), 1);
    assert_eq!(m.verified(Outcome::Rejected), 4);
    assert_eq!(m.verified(Outcome::Unverified), 0);
    assert_eq!(m.suppressed(SuppressReason::Verify), 4);
    assert_eq!(checker.script.submits(), 5, "one crop per candidate");
    assert_eq!(
        primary.script.submits(),
        5,
        "checks are never verified again"
    );
    // The checker saw the padded crop: 20x20 box + 4 px on each side.
    let inputs = checker.script.inputs();
    assert_eq!(inputs.len(), 5);
    let frame = crate::image::decode(&gray_jpeg()).unwrap();
    let stats = crate::image_stats::ImageStats::compute(&frame);
    let rect = crate::verify::CropRect {
        x: 6,
        y: 6,
        w: 28,
        h: 28,
    };
    assert_eq!(
        crate::verify::crop_rect([10.0, 10.0, 30.0, 30.0], 0.2, 64, 48),
        rect
    );
    let spec =
        crate::prep::PrepSpec::new(INPUT.0, INPUT.1, crate::model::ResizeMode::Letterbox, None);
    let mut pre = spec.preprocessor();
    let want = crate::prep::PrepPool::prepare_image(
        &mut pre,
        &crate::prep::TensorPool::new(),
        crate::verify::crop(&frame, rect),
        stats,
        &spec,
        false,
        Default::default(),
    )
    .unwrap();
    assert_eq!(inputs[0], want.chw.to_vec());
    assert_eq!(
        checker
            .handle
            .metrics
            .suppressed(SuppressReason::NightThreshold),
        0
    );
    assert_eq!(checker.handle.metrics.verified(Outcome::Kept), 0);
    primary.stop();
    checker.stop();
}

#[test]
fn day_frames_are_not_verified_when_night_only() {
    let (primary, checker, _peers) =
        primary_and_checker(live_verified("checker", |_| {}), live_with_night(None));
    primary.script.push([det(1, 0)]);
    assert_eq!(labels(&primary.send("day.jpg").wait()), ["c1"]);
    assert_eq!(checker.script.submits(), 0);
    assert_eq!(primary.handle.metrics.verified(Outcome::Kept), 0);
    // With night_only off the day frame is checked too.
    assert!(
        primary
            .handle
            .set_live(live_verified("checker", |v| v.night_only = false))
    );
    checker.script.push([nothing()]);
    primary.script.push([det(1, 0)]);
    assert!(labels(&primary.send("day.jpg").wait()).is_empty());
    assert_eq!(checker.script.submits(), 1);
    primary.stop();
    checker.stop();
}

#[test]
fn unavailable_verifier_leaves_candidates_unverified() {
    let peers = Peers::new();
    let primary = Harness::start_named(
        "primary",
        1,
        live_verified("checker", |_| {}),
        peers.clone(),
    );
    // Not served.
    primary.script.push([det(1, 0)]);
    assert_eq!(labels(&ir(&primary, "a.jpg").wait()), ["c1"]);
    // Failed (not ready).
    let failed = Arc::new(WorkerHandle::failed(
        "checker",
        "broken",
        Arc::new(ModelMetrics::new("checker", "auto", "")),
    ));
    peers.publish([&primary.handle, &failed]);
    primary.script.push([det(1, 0)]);
    assert_eq!(labels(&ir(&primary, "b.jpg").wait()), ["c1"]);
    // The model itself is never its verifier.
    assert!(primary.handle.set_live(live_verified("PRIMARY", |_| {})));
    primary.script.push([det(1, 0)]);
    assert_eq!(labels(&ir(&primary, "c.jpg").wait()), ["c1"]);
    let m = &primary.handle.metrics;
    assert_eq!(m.verified(Outcome::Unverified), 3);
    assert_eq!(m.verified(Outcome::Rejected), 0);
    drop(failed);
    primary.stop();
}

#[test]
fn verifier_past_the_deadline_leaves_candidates_unverified() {
    let (primary, checker, _peers) =
        primary_and_checker(live_verified("checker", |_| {}), live_with_night(None));
    // The request arrived 28 s ago (timeout 30 s): 2 s are left, room for a slow machine to get
    // the frame to the checker, which never answers. The reply comes from the deadline alone.
    const LEFT: Duration = Duration::from_secs(2);
    checker.script.push([Step::Hang]);
    primary.script.push([det(1, 0)]);
    let t = Instant::now();
    let enqueued = t
        .checked_sub(Duration::from_secs(30) - LEFT)
        .expect("the machine has been up for 28 s");
    let reply = primary.send_at(gray_jpeg(), "late.jpg", enqueued);
    checker.wait_for("the check to start", || checker.script.submits() == 1);
    let until_deadline = (t + LEFT).saturating_duration_since(Instant::now());
    let r = reply.wait();
    let waited = t.elapsed();
    assert_eq!(labels(&r), ["c1"], "kept unverified");
    assert!(waited >= LEFT, "{waited:?}");
    assert_eq!(primary.handle.metrics.verified(Outcome::Unverified), 1);
    assert!(
        u128::try_from(r.processMs).unwrap() >= until_deadline.as_millis(),
        "verify time counts: {} of {until_deadline:?}",
        r.processMs
    );
    primary.stop();
    checker.stop();
}

#[test]
fn slow_verifier_does_not_delay_other_requests() {
    let (primary, checker, _peers) =
        primary_and_checker(live_verified("checker", |_| {}), live_with_night(None));
    // The check of A does not finish until this test lets it.
    checker.script.push([Step::Hang]);
    // A has a candidate (slow check), B and C have none, D is a day frame.
    primary
        .script
        .push([det(1, 0), det(0, 0), det(2, 0), det(1, 0)]);
    let mut a = ir(&primary, "a.jpg");
    let b = ir(&primary, "b.jpg");
    let c = ir(&primary, "c.jpg");
    let d = primary.send("d.jpg");
    // B, C and D are answered while A's check still runs.
    let got = wait_all(vec![b, c, d]);
    assert_eq!(labels(&got[0].0), ["c0"]);
    assert_eq!(labels(&got[1].0), ["c2"]);
    assert_eq!(labels(&got[2].0), ["c1"], "day frame, not verified");
    assert!(a.poll().is_none(), "A was answered without its check");
    checker.wait_for("the check to start", || checker.script.submits() == 1);
    std::thread::sleep(Duration::from_millis(200));
    checker
        .script
        .release(Ok(vec![yolo26_output(&[[0.0, 0.0, 64.0, 64.0, 0.9, 1.0]])]));
    let r = a.wait();
    assert_eq!(labels(&r), ["c1"], "confirmed");
    assert!(r.processMs >= 200, "verify time counts: {}", r.processMs);
    primary.stop();
    checker.stop();
}

#[test]
fn frame_mode_matches_candidates_by_iou_on_the_whole_frame() {
    let (primary, checker, _peers) = primary_and_checker(
        live_verified("checker", |v| v.mode = VerifyMode::Frame),
        live_with_night(None),
    );
    // The same place as the primary's c1 box (frame [10, 10, 30, 30]); then elsewhere.
    checker.script.push([
        det(1, 0),
        Step::detections(&[[40.0, 18.0, 60.0, 38.0, 0.9, 1.0]], Duration::ZERO),
    ]);
    primary.script.push([det(1, 0), det(1, 0)]);
    assert_eq!(labels(&ir(&primary, "a.jpg").wait()), ["c1"]);
    assert!(labels(&ir(&primary, "b.jpg").wait()).is_empty());
    // The whole frame went to the checker, letterboxed like an upload.
    let want = {
        let spec =
            crate::prep::PrepSpec::new(INPUT.0, INPUT.1, crate::model::ResizeMode::Letterbox, None);
        let mut pre = spec.preprocessor();
        let tensors = crate::prep::TensorPool::new();
        crate::prep::PrepPool::prepare_now(
            &mut pre,
            &tensors,
            &gray_jpeg(),
            &spec,
            false,
            Default::default(),
        )
        .unwrap()
        .chw
        .to_vec()
    };
    assert_eq!(checker.script.inputs()[0], want);
    primary.stop();
    checker.stop();
}

#[test]
fn routed_night_frames_use_the_night_models_verifier() {
    let peers = Peers::new();
    let checker = Harness::start_named("checker", 1, live_with_night(None), peers.clone());
    let night = Harness::start_named("night", 1, live_verified("checker", |_| {}), peers.clone());
    // The primary's own verify is not used for frames the night model answers.
    let mut day_live = live_verified("nobody", |_| {});
    day_live.night_model = Some("night".into());
    let day = Harness::start_named("day", 1, day_live, peers.clone());
    peers.publish([&day.handle, &night.handle, &checker.handle]);
    night.script.push([det(1, 0)]);
    checker.script.push([nothing()]);
    assert!(labels(&ir(&day, "ir.jpg").wait()).is_empty());
    assert_eq!(night.handle.metrics.verified(Outcome::Rejected), 1);
    assert_eq!(day.handle.metrics.verified(Outcome::Unverified), 0);
    assert_eq!(checker.script.submits(), 1);
    day.stop();
    night.stop();
    checker.stop();
}

/// Dataset collector end to end on the fake runtime: requests produce sidecars with the right
/// buckets (positive, suppressed, empty, near-threshold below the threshold, verifier
/// rejection), and a collector that cannot keep up (paused, its queue full) never delays a
/// reply. The only test that drives the process-wide collector.
#[test]
fn collected_frames_get_their_buckets_and_a_full_queue_never_delays_replies() {
    use crate::collect::metrics::{Dropped, METRICS};
    use crate::collect::{Bucket, CollectConfig, CollectSettings, Record};
    use crate::model::filters::FilterRules;
    let dir = crate::test_dirs::TempDir::unmade("collect-e2e");
    let collect = Arc::new(CollectSettings::from_config(
        &CollectConfig {
            enabled: true,
            dir: Some(dir.to_path_buf()),
            ..CollectConfig::default()
        },
        &dir,
    ));
    let mut live = live_verified("checker", |_| {});
    live.collect = collect.clone();
    live.filters = FilterRules {
        label_thresholds: [("c2".to_string(), 0.95)].into_iter().collect(),
        ..FilterRules::default()
    };
    let checker_live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        ..LiveSettings::default()
    };
    let (primary, checker, _peers) = primary_and_checker(live, checker_live);

    // 1. The collector is stuck: every reply still arrives at once, the overflow is counted.
    crate::collect::PAUSE.store(true, std::sync::atomic::Ordering::Relaxed);
    let full_before = METRICS.dropped(Dropped::QueueFull);
    let n = crate::collect::QUEUE + 12;
    primary.script.push((0..n).map(|_| nothing()));
    let t = Instant::now();
    let replies: Vec<Reply> = (0..n)
        .map(|i| primary.send(&format!("flood{i}.jpg")))
        .collect();
    for (r, _) in wait_all(replies) {
        assert!(r.success, "{}", r.message);
    }
    assert!(t.elapsed() < SOON);
    let dropped = METRICS.dropped(Dropped::QueueFull) - full_before;
    assert!(
        dropped >= (n - crate::collect::QUEUE - 1) as u64,
        "dropped {dropped}"
    );
    crate::collect::PAUSE.store(false, std::sync::atomic::Ordering::Relaxed);
    // The flood frames share the camera `flood` (trailing digits are not part of the camera):
    // one is saved (`empty`), the others are rate limited. Wait until the queue drained.
    primary.wait_for("the collector to drain", || {
        crate::collect::global().pending() == 0
    });

    // 2. A Test page upload is answered, and stays out of the dataset: its file name would make
    // a camera `dog` (checked by the frame count at the end).
    primary.script.push([det(0, 0)]);
    let (tx, rx) = oneshot::channel();
    let upload = VisionDetectionRequest {
        image_data: jpeg().into(),
        image_name: "dog.jpg".into(),
        no_collect: true,
        ..VisionDetectionRequest::default()
    };
    primary
        .handle
        .sender
        .try_send(WorkItem::Detect(upload, tx, Instant::now()))
        .unwrap();
    assert_eq!(label(&Reply(rx).wait()), "c0");

    // 3. One request per camera and outcome.
    primary.script.push([det(0, 0)]); // positive
    assert_eq!(label(&primary.send("front.jpg").wait()), "c0");
    primary.script.push([det(2, 0)]); // c2 under its label threshold: suppressed
    assert!(primary.send("side.jpg").wait().predictions.is_empty());
    primary.script.push([nothing()]); // empty
    assert!(primary.send("back.jpg").wait().predictions.is_empty());
    primary.script.push([whole(0, 0.45, 0)]); // below 0.5, within 0.1: empty + near
    assert!(primary.send("yard.jpg").wait().predictions.is_empty());
    // An IR c1 candidate the checker does not confirm: rejected by the verifier.
    primary.script.push([whole(1, 0.9, 0)]);
    checker.script.push([nothing()]);
    assert!(ir(&primary, "gate.jpg").wait().predictions.is_empty());

    let sidecar = |scene: &str, camera: &str| -> Record {
        let t = Instant::now();
        loop {
            let base = dir.join(scene).join(camera);
            let found = std::fs::read_dir(&base).ok().and_then(|days| {
                days.flatten().find_map(|d| {
                    std::fs::read_dir(d.path()).ok()?.flatten().find_map(|f| {
                        let p = f.path();
                        (p.extension()? == "json")
                            .then(|| std::fs::read(&p).ok())
                            .flatten()
                    })
                })
            });
            if let Some(bytes) = found {
                return serde_json::from_slice(&bytes).unwrap();
            }
            assert!(
                t.elapsed() < SOON,
                "no sidecar for {scene}/{camera}; drops {:?}; files {:?}",
                Dropped::ALL.map(|d| (d.as_str(), METRICS.dropped(d))),
                crate::collect::layout::day_dirs(&dir)
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let r = sidecar("day", "front");
    assert_eq!(r.buckets, vec![Bucket::Positive]);
    assert_eq!(r.model, "primary");
    assert_eq!(r.raw.len(), 1);
    assert_eq!(r.predictions[0].label, "c0");
    assert_eq!(r.camera_key, "primary|cam:front");
    assert!(r.image.original);
    let r = sidecar("day", "side");
    assert_eq!(r.buckets, vec![Bucket::Suppressed]);
    assert_eq!(r.suppressed[0].reason, "label_threshold");
    assert_eq!(r.suppressed[0].label, "c2");
    let r = sidecar("day", "back");
    assert_eq!(r.buckets, vec![Bucket::Empty]);
    let r = sidecar("day", "yard");
    assert_eq!(r.buckets, vec![Bucket::Empty, Bucket::NearThreshold]);
    assert!(r.raw.is_empty());
    assert_eq!(r.below_threshold.len(), 1);
    assert!((r.below_threshold[0].score - 0.45).abs() < 1e-4);
    let r = sidecar("ir", "gate");
    assert_eq!(
        r.buckets,
        vec![Bucket::VerifyRejected, Bucket::Disagreement]
    );
    let v = r.verify.as_ref().unwrap();
    assert_eq!(v.verifier, "checker");
    assert_eq!(v.candidates[0].outcome, "rejected");
    assert!(r.suppressed.iter().any(|s| s.reason == "verify"));
    let r = sidecar("day", "flood");
    assert_eq!(r.buckets, vec![Bucket::Empty]);
    // The index line comes after the sidecar, and a scan counts index lines.
    primary.wait_for("every frame in the index", || {
        crate::collect::Summary::scan(&dir).frames >= 6
    });
    let summary = crate::collect::Summary::scan(&dir);
    assert_eq!(summary.by_camera["flood"].frames, 1);
    assert!(!summary.by_camera.contains_key("dog"));
    assert_eq!(summary.frames, 6);
    primary.stop();
    checker.stop();
}

/// A panic in the verify lane does not end the verification: a new lane is started, at most one per
/// backoff however many requests come, and verifies again.
#[test]
fn a_verify_lane_that_panicked_is_started_again_once_per_backoff() {
    const BACKOFF: Duration = super::SPAWN_BACKOFF;
    let peers = Peers::new();
    let checker = Harness::start_named("checker", 1, live_with_night(None), peers.clone());
    // Every lane ends at its first request while `broken`: `lanes` counts them.
    let broken = Arc::new(AtomicBool::new(true));
    let lanes = Arc::new(AtomicUsize::new(0));
    let faults = TestFaults {
        verify: Some(Arc::new({
            let (broken, lanes) = (broken.clone(), lanes.clone());
            move || {
                if broken.load(Ordering::SeqCst) {
                    lanes.fetch_add(1, Ordering::SeqCst);
                    panic!("expected: the verify lane panics");
                }
            }
        })),
        ..TestFaults::default()
    };
    let live = live_verified("checker", |_| {});
    let primary = Harness::start_faulty("primary", 1, live, peers.clone(), faults);
    peers.publish([&primary.handle, &checker.handle]);
    let verified = |o| primary.handle.metrics.verified(o);
    // A request inside a lane when it panics gets no answer (its client an error at once), and so
    // may one sent before that lane is quite gone.
    let send = || {
        primary.script.push([det(1, 0)]);
        let mut reply = ir(&primary, "x.jpg");
        let t = Instant::now();
        loop {
            match reply.0.try_recv() {
                Ok(r) => {
                    assert_eq!(labels(&r), ["c1"], "kept, verified or not");
                    return;
                }
                Err(oneshot::error::TryRecvError::Closed) => return,
                Err(oneshot::error::TryRecvError::Empty) => {
                    assert!(t.elapsed() < SOON, "no reply");
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    };
    let started = Instant::now();
    for _ in 0..30 {
        send();
    }
    // One at the start, one per backoff, one for the rounding.
    let most = 2 + started.elapsed().as_millis() / BACKOFF.as_millis();
    let ended = lanes.load(Ordering::SeqCst);
    assert!(ended >= 1 && ended as u128 <= most, "{ended} of {most}");
    assert!(verified(Outcome::Unverified) >= 1);
    assert_eq!(verified(Outcome::Kept), 0);

    broken.store(false, Ordering::SeqCst);
    let t = Instant::now();
    while verified(Outcome::Kept) == 0 {
        assert!(t.elapsed() < SOON, "never verified again");
        checker.script.push([whole(1, 0.9, 0)]);
        send();
        std::thread::sleep(BACKOFF / 20);
    }
    primary.stop();
    checker.stop();
}

// ---- Saved images (`save_image_path`) ----

/// The save is queued after the reply went out (here nothing writes it until the test does),
/// and it writes the same annotated image as before the save moved off the worker; the
/// reference copy is the upload itself. A full queue drops saves, never replies.
#[test]
fn images_are_saved_after_the_reply() {
    let dir = crate::test_dirs::TempDir::unmade("save-run");
    let (saver, saves) = super::save::Saver::unstarted(1);
    let saver = Arc::new(saver);
    let live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        save_image_path: Some(dir.to_path_buf()),
        save_ref_image: true,
        ..LiveSettings::default()
    };
    let faults = TestFaults {
        saver: Some(saver.clone()),
        ..TestFaults::default()
    };
    let h = Harness::start_faulty("fake", 1, live, Peers::new(), faults);
    h.script.push([det(2, 0)]);
    let r = h.send("cam1.jpg").wait();
    assert_eq!(label(&r), "c2");
    // Answered, and the save is still waiting: nothing is written yet.
    let job = saves.recv_timeout(SOON).unwrap();
    assert!(!dir.exists(), "nothing written before the save runs");
    assert_eq!(job.image_name, "cam1.jpg");
    assert_eq!(job.predictions, r.predictions);
    super::save::write(job);
    let img = crate::image::decode(&jpeg()).unwrap();
    let annotated = crate::image::draw_predictions(&img, &r.predictions);
    assert_eq!(
        std::fs::read(dir.join("cam1_od.jpg")).unwrap(),
        crate::image::encode_jpeg(&annotated, 95).unwrap(),
        "the annotated image as it was written before"
    );
    assert_eq!(
        std::fs::read(dir.join("cam1.jpg")).unwrap(),
        jpeg(),
        "the reference copy is the upload"
    );
    // The queue holds one save: with nothing draining it the next save is dropped, the reply
    // is not held up.
    h.script.push([det(1, 0), det(3, 0)]);
    assert_eq!(label(&h.send("a.jpg").wait()), "c1");
    assert_eq!(label(&h.send("b.jpg").wait()), "c3");
    h.wait_for("the dropped save", || saver.dropped() == 1);
    assert_eq!(saves.try_recv().unwrap().image_name, "a.jpg");
    assert!(saves.try_recv().is_err());
    h.stop();
}

/// B4: the worker compiles with [`super::device_tuning`] for the device it loads on (the hardware
/// profile's tuning with the config's overrides), the one rule the benchmark compiles with too
/// (`benchmark::run_tests::the_benchmark_compiles_with_the_workers_tuning`): THROUGHPUT on a CPU
/// with 16 logical cores, `performance_hint: throughput` on an integrated GPU, LATENCY with 2 in
/// flight there by default.
#[test]
fn the_worker_compiles_with_the_shared_tuning() {
    use crate::backend::spec::{Device, Runtime, Target};
    use crate::profile::{Facts, PerfHint, PerformanceHint, classify};
    let hw = crate::backend::HardwareInfo::new("linux", "x86_64", vec![]);
    let profile = classify(&Facts::from_hardware(16, Some(32.0), &hw));
    let cpu = Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap();
    let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
    for (device, hint, expected) in [
        (cpu, None, PerfHint::Throughput),
        (gpu, None, PerfHint::Latency),
        (gpu, Some(PerformanceHint::Throughput), PerfHint::Throughput),
    ] {
        let m = ModelConfig {
            path: "fake.onnx".into(),
            performance_hint: hint,
            ..ModelConfig::default()
        };
        let config = Config {
            models: vec![m.clone()],
            ..Config::default()
        };
        let c = Concurrency::for_model(profile.clone(), &config, &m);
        let only = Candidate {
            device,
            fell_back: false,
            note: None,
        };
        let h = Harness::start_cfg(
            "fake",
            1,
            LiveSettings::default(),
            Peers::new(),
            TestFaults::default(),
            Some(c.clone()),
            Some(only),
        );
        let compiles = h.script.compiles();
        let rt = Runtimes::fake(FakeScript::new(1, INPUT));
        let want = super::device_tuning(Some(&c), &rt, &device);
        assert_eq!(want.hint, expected, "{device} {hint:?}");
        assert_eq!(
            compiles,
            vec![(device.to_string(), want)],
            "{device} {hint:?}"
        );
        h.stop();
    }
}

/// Wait for `handle`'s thread to end, at most [`SOON`]; returns how long that took.
fn joined_within_soon(handle: WorkerHandle) -> Duration {
    let t = Instant::now();
    assert_eq!(
        handle.join_within(t + SOON),
        Joined::Ended,
        "the worker did not exit"
    );
    t.elapsed()
}

fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < SOON, "timed out waiting for {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn stopped_loading(handle: &WorkerHandle) -> bool {
    matches!(handle.state.get(), ModelState::Failed(m) if m.contains("stopped loading"))
}

/// RA-015: a worker queued behind another model's compile (the runtimes lock is held for all
/// of it) leaves when it is stopped instead of waiting for the lock and compiling anyway.
#[test]
fn a_stopped_worker_waiting_for_the_runtimes_lock_leaves_without_compiling() {
    let script = FakeScript::new(1, INPUT);
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let held = runtimes.lock().unwrap();
    let shutdown = CancellationToken::new();
    let handle = spawn_on(runtimes.clone(), TestFaults::default(), shutdown.clone());
    std::thread::sleep(Duration::from_millis(100));
    shutdown.cancel();
    let t = Instant::now();
    while !handle.join.as_ref().unwrap().is_finished() {
        assert!(t.elapsed() < SOON, "still waiting for the lock");
        std::thread::sleep(Duration::from_millis(2));
    }
    assert!(stopped_loading(&handle), "{:?}", handle.state.get());
    drop(held);
    joined_within_soon(handle);
    assert!(
        script.compiles().is_empty(),
        "nothing compiled after the stop"
    );
}

/// RA-015: a stop while a candidate fails tries no further device and never asks the serving
/// copy for room (which would retire the previous generation's worker for nothing).
#[test]
fn a_stop_between_candidates_tries_no_further_device_and_makes_no_room() {
    let script = FakeScript::new(1, INPUT);
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let shutdown = CancellationToken::new();
    let tried: Arc<Mutex<Vec<String>>> = Arc::default();
    let rooms = Arc::new(AtomicUsize::new(0));
    let faults = TestFaults {
        candidates: Some(vec![
            candidate("openvino:gpu", false),
            candidate("openvino:cpu", true),
        ]),
        load: Some(Arc::new({
            let tried = tried.clone();
            let shutdown = shutdown.clone();
            move |c: &Candidate| {
                tried.lock().unwrap().push(c.device.to_string());
                // The stop arrives while this candidate runs out of memory.
                shutdown.cancel();
                anyhow::bail!("[GPU] clEnqueueMapBuffer, error code: -5 CL_OUT_OF_RESOURCES")
            }
        })),
        ..TestFaults::default()
    };
    let cfg = WorkerConfig {
        make_room: Some(MakeRoom::new({
            let rooms = rooms.clone();
            move || {
                rooms.fetch_add(1, Ordering::SeqCst);
                true
            }
        })),
        ..faulty_cfg(faults)
    };
    let metrics = Arc::new(ModelMetrics::new("fake", "auto", ""));
    let handle = spawn_worker(runtimes, cfg, metrics, shutdown);
    wait_until("the load to end", || {
        matches!(handle.state.get(), ModelState::Failed(_))
    });
    assert!(stopped_loading(&handle), "{:?}", handle.state.get());
    assert!(handle.better().is_none(), "a stop is no device failure");
    joined_within_soon(handle);
    assert_eq!(*tried.lock().unwrap(), ["openvino:gpu"]);
    assert_eq!(
        rooms.load(Ordering::SeqCst),
        0,
        "no room made for a stopped load"
    );
    assert!(script.compiles().is_empty());
}

/// RA-015: a stop that arrives during a compile (which cannot be interrupted) drops the
/// compiled model unused: no warm-up, nothing left alive.
#[test]
fn a_stop_during_the_compile_drops_the_model_without_warming_it_up() {
    let script = FakeScript::new(2, INPUT);
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let shutdown = CancellationToken::new();
    let faults = TestFaults {
        compiled: Some(Arc::new({
            let shutdown = shutdown.clone();
            move || shutdown.cancel()
        })),
        ..TestFaults::default()
    };
    let handle = spawn_on(runtimes, faults, shutdown);
    let took = joined_within_soon(handle);
    assert!(took < SOON, "{took:?}");
    assert_eq!(script.compiles().len(), 1);
    assert!(
        script.calls().is_empty(),
        "never warmed up: {:?}",
        script.calls()
    );
    assert_eq!(script.alive(), 0, "the compiled model was dropped");
}

/// RA-015: a stop during a warm-up that never answers ends the load within a poll slice (not
/// the 180 s warm-up timeout); the backend goes to a reaper, which stops and frees it.
#[test]
fn a_stop_during_a_hung_warm_up_frees_the_backend_and_exits() {
    let mut script = FakeScript::new(1, INPUT);
    script.warmup_faults = vec![(0, WarmupFault::Hangs)];
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let shutdown = CancellationToken::new();
    let handle = spawn_on(runtimes, TestFaults::default(), shutdown.clone());
    wait_until("the warm-up to start", || {
        script.calls().contains(&Call::WarmupSubmit { slot: 0 })
    });
    shutdown.cancel();
    let took = joined_within_soon(handle);
    assert!(took < Duration::from_secs(10), "{took:?}");
    wait_until("the reaper to stop the warm-up", || {
        script.calls().contains(&Call::Abort)
    });
    wait_until("the backend to be freed", || script.alive() == 0);
}

/// RA-050: a panic while loading fails the model (reloaded by the supervisor as a stuck one)
/// and opens its load gate, so the models after it in config order still load.
#[test]
fn a_panic_while_loading_fails_the_model_and_opens_its_gate() {
    let script = FakeScript::new(1, INPUT);
    let faults = TestFaults {
        load: Some(Arc::new(|_: &Candidate| panic!("boom in the loader"))),
        ..TestFaults::default()
    };
    let (handle, _shutdown) = spawn_faulty(&script, faults);
    let gate = handle.load_gate();
    wait_until("the gate to open", || gate.is_open());
    wait_until("the model to fail", || {
        matches!(handle.state.get(), ModelState::Failed(_))
    });
    let ModelState::Failed(msg) = handle.state.get() else {
        unreachable!();
    };
    assert!(
        msg.starts_with("worker thread panicked: boom in the loader"),
        "{msg}"
    );
    assert!(handle.is_stuck());
    assert_eq!(
        crate::supervisor::Status::of(&handle),
        crate::supervisor::Status::Stuck,
        "the supervisor reloads it"
    );
    joined_within_soon(handle);
}

/// RA-050: a panic while serving no longer leaves the model `Ready` with no thread behind its
/// channel: it is `Failed` (reloaded by the supervisor) and the request in hand gets an answer
/// at once (its reply is dropped, so its handler stops waiting).
#[test]
fn a_panic_while_serving_fails_the_model() {
    let on = Arc::new(AtomicBool::new(false));
    let faults = TestFaults {
        submit: Some(Arc::new({
            let on = on.clone();
            move || {
                if on.load(Ordering::SeqCst) {
                    panic!("boom in a request");
                }
                Ok(())
            }
        })),
        ..TestFaults::default()
    };
    let live = LiveSettings {
        request_timeout: Duration::from_secs(30),
        ..LiveSettings::default()
    };
    let h = Harness::start_faulty("fake", 1, live, Peers::new(), faults);
    on.store(true, Ordering::SeqCst);
    h.script.push([det(1, 0)]);
    let mut reply = h.send("a.jpg");
    let t = Instant::now();
    loop {
        match reply.0.try_recv() {
            Err(oneshot::error::TryRecvError::Empty) => {
                assert!(t.elapsed() < SOON, "no answer");
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(oneshot::error::TryRecvError::Closed) => break,
            Ok(r) => panic!("answered: {r:?}"),
        }
    }
    h.wait_for("the model to fail", || {
        matches!(h.handle.state.get(), ModelState::Failed(_))
    });
    let ModelState::Failed(msg) = h.handle.state.get() else {
        unreachable!();
    };
    assert!(msg.contains("boom in a request"), "{msg}");
    assert_eq!(
        crate::supervisor::Status::of(&h.handle),
        crate::supervisor::Status::Stuck
    );
    assert!(h.stop() < SOON);
}

/// RA-082: a device a reaper still waits on is not compiled on again. The walk skips it to the
/// next candidate, and keeps it as the better device (a lost one) to try once the reaper ends.
#[test]
fn a_device_a_reaper_still_waits_on_is_skipped_and_kept_as_better() {
    static H: crate::backend::hang::Hangs = crate::backend::hang::Hangs::new();
    static R: super::reap::Reapers = super::reap::Reapers::new(4, &H);
    /// A backend on a device that does not answer: its drop waits for the release.
    struct Blocked(crossbeam_channel::Receiver<()>);
    impl Drop for Blocked {
        fn drop(&mut self) {
            let _ = self.0.recv_timeout(SOON);
        }
    }
    let (release, wait) = crossbeam_channel::bounded(1);
    let now = Instant::now();
    assert_eq!(
        R.hand_off("earlier", "openvino:gpu", now, now, Blocked(wait)),
        super::reap::Handed::Reaper
    );
    let script = FakeScript::new(1, INPUT);
    let faults = TestFaults {
        candidates: Some(vec![
            candidate("openvino:gpu", false),
            candidate("openvino:cpu", true),
        ]),
        reapers: Some(&R),
        ..TestFaults::default()
    };
    let (handle, shutdown) = spawn_faulty(&script, faults);
    let t = Instant::now();
    while handle.state.get() != ModelState::Ready {
        assert!(
            !matches!(handle.state.get(), ModelState::Failed(_)),
            "{:?}",
            handle.state.get()
        );
        assert!(t.elapsed() < SOON, "never ready");
        std::thread::sleep(Duration::from_millis(2));
    }
    let compiled: Vec<String> = script.compiles().into_iter().map(|(d, _)| d).collect();
    assert_eq!(
        compiled,
        vec!["openvino:cpu".to_string()],
        "the hung GPU was compiled on"
    );
    let better = handle
        .better()
        .expect("the hung device stays the better one");
    assert_eq!(
        better.candidate.device,
        candidate("openvino:gpu", false).device
    );
    assert_eq!(
        better.failure,
        crate::backend::plan::LoadFailure::DeviceLost
    );
    assert!(
        better.reason.contains("still does not answer"),
        "{}",
        better.reason
    );
    release.send(()).unwrap();
    assert!(R.wait_idle(SOON));
    assert!(
        R.hung(&better.candidate.device, Instant::now()).is_none(),
        "tried again once the reaper is done"
    );
    shutdown.cancel();
    handle.join();
}

/// The devices compiled on so far, in order.
fn compiled_on(script: &FakeScript) -> Vec<String> {
    script.compiles().into_iter().map(|(d, _)| d).collect()
}

/// Send `handle` one frame to detect on.
fn send_to(handle: &WorkerHandle) -> Reply {
    let (tx, rx) = oneshot::channel();
    let req = VisionDetectionRequest {
        image_data: jpeg().into(),
        ..VisionDetectionRequest::default()
    };
    let item = WorkItem::Detect(req, tx, Instant::now());
    handle.sender.try_send(item).unwrap();
    Reply(rx)
}

/// Wait until `handle`'s model serves.
fn wait_ready(handle: &WorkerHandle) {
    wait_until("the model to be ready", || {
        assert!(
            !matches!(handle.state.get(), ModelState::Failed(_)),
            "{:?}",
            handle.state.get()
        );
        handle.state.get() == ModelState::Ready
    });
}

/// `handle` serves on the CPU, with `gpu` kept as the device to try again once it answers.
fn on_the_cpu_for_a_hung(handle: &WorkerHandle, gpu: &str) {
    wait_ready(handle);
    assert!(
        handle
            .loaded_device()
            .is_some_and(|d| d == "openvino:cpu" || d == "ort:cpu"),
        "{:?}",
        handle.loaded_device()
    );
    let better = handle.better().expect("the hung device stays the better");
    assert_eq!(better.candidate.device.to_string(), gpu);
    assert_eq!(
        better.failure,
        crate::backend::plan::LoadFailure::DeviceLost
    );
    assert!(
        better.reason.contains("still does not answer"),
        "{}",
        better.reason
    );
}

/// The worker of a stuck inference is still blocked in it, so no reaper waits on the device,
/// and yet a reload while it lasts goes to the CPU instead of the same GPU. Once the call
/// returns, the GPU may be tried again.
#[test]
fn a_reload_during_a_stuck_inference_leaves_the_gpu_alone() {
    let reapers = super::reap::Reapers::leaked();
    let gpu = candidate("ort:cuda:0", false);
    let faults = |candidates| TestFaults {
        candidates: Some(candidates),
        reapers: Some(reapers),
        ..TestFaults::default()
    };
    let live = LiveSettings {
        request_timeout: Duration::from_millis(300),
        ..LiveSettings::default()
    };
    let one = faults(vec![gpu.clone()]);
    let stuck = Harness::start_faulty("stuck", 1, live, Peers::new(), one);
    stuck.script.push([Step::Hang]);
    let reply = stuck.send("hung.jpg");
    stuck.wait_for("the model to be marked stuck", || marked_failed(&stuck));
    let hung = reapers.hung(&gpu.device, Instant::now()).expect("marked");
    assert_eq!(hung.blocked, 1, "{hung}");

    // The reload, on the pinned GPU's own candidates (`ort:cuda:0`, then a CPU).
    let script = FakeScript::new(1, INPUT);
    let both = faults(vec![gpu.clone(), candidate("openvino:cpu", true)]);
    let (reloaded, shutdown) = spawn_faulty(&script, both);
    on_the_cpu_for_a_hung(&reloaded, "ort:cuda:0");
    assert_eq!(compiled_on(&script), ["openvino:cpu"]);
    shutdown.cancel();
    reloaded.join();

    stuck.script.release(Ok(vec![yolo26_output(&[])]));
    assert!(reply.wait().success);
    stuck.wait_for("the model to be ready again", || {
        stuck.handle.state.get() == ModelState::Ready
    });
    assert_eq!(reapers.hung(&gpu.device, Instant::now()), None);
    stuck.stop();
}

/// The wait for the runtimes lock can last another model's compile: a device that hung meanwhile
/// is not compiled on.
#[test]
fn a_device_that_hangs_during_the_wait_for_the_runtimes_is_skipped() {
    let reapers = super::reap::Reapers::leaked();
    let script = FakeScript::new(1, INPUT);
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let trying = Arc::new(AtomicBool::new(false));
    let faults = TestFaults {
        candidates: Some(vec![
            candidate("openvino:gpu", false),
            candidate("openvino:cpu", true),
        ]),
        // Runs once the first look found the device fine.
        load: Some(Arc::new({
            let trying = trying.clone();
            move |_: &Candidate| {
                trying.store(true, Ordering::SeqCst);
                Ok(())
            }
        })),
        reapers: Some(reapers),
        ..TestFaults::default()
    };
    let held = runtimes.lock().unwrap();
    let shutdown = CancellationToken::new();
    let handle = spawn_on(runtimes.clone(), faults, shutdown.clone());
    wait_until("the try to start", || trying.load(Ordering::SeqCst));
    let call = Arc::new(());
    let now = Instant::now();
    let alive = Arc::downgrade(&call);
    reapers.hangs().mark("openvino:gpu", now, now, alive);
    drop(held);
    on_the_cpu_for_a_hung(&handle, "openvino:gpu");
    assert_eq!(compiled_on(&script), ["openvino:cpu"]);
    shutdown.cancel();
    handle.join();
}

/// Load on a GPU, then a CPU, with `warmup_faults` on both: the names of the threads the two
/// backends were freed on.
fn freed_on(warmup_faults: &[(usize, WarmupFault)]) -> Vec<String> {
    let freed = Arc::new(Mutex::new(Vec::new()));
    let mut script = FakeScript::new(3, INPUT);
    script.warmup_faults = warmup_faults.to_vec();
    script.on_drop = Some(crate::backend::fake::DropFn(Arc::new({
        let freed = freed.clone();
        move || {
            let thread = std::thread::current().name().unwrap_or("").to_string();
            freed.lock().unwrap().push(thread);
        }
    })));
    let candidates = vec![
        candidate("openvino:gpu", false),
        candidate("openvino:cpu", true),
    ];
    let faults = TestFaults {
        candidates: Some(candidates),
        ..TestFaults::default()
    };
    let (handle, shutdown) = spawn_faulty(&script, faults);
    wait_until("the load to end", || {
        matches!(handle.state.get(), ModelState::Failed(_))
    });
    assert_eq!(compiled_on(&script), ["openvino:gpu", "openvino:cpu"]);
    wait_until("the backends to be freed", || script.alive() == 0);
    shutdown.cancel();
    handle.join();
    freed.lock().unwrap().clone()
}

/// A slot that fails while another slot's warm-up never answers: the worker thread must not free
/// that backend itself (it would wait for the device for good), whatever the error. With nothing
/// left running it does, so that the memory is free when the load is tried again.
#[test]
fn a_failed_warm_up_with_another_slot_running_goes_to_a_reaper() {
    use WarmupFault::{Fails, Hangs, Refused};
    assert_eq!(freed_on(&[(1, Hangs), (2, Refused)]), ["reap-fake"; 2]);
    let on_the_worker = freed_on(&[(1, Refused)]);
    assert_eq!(on_the_worker.len(), 2);
    assert!(
        on_the_worker.iter().all(|t| !t.starts_with("reap-")),
        "{on_the_worker:?}"
    );
    // Slot 2 has finished too when slot 1's error is read.
    assert_eq!(freed_on(&[(1, Fails)]), on_the_worker);
}

/// The retry after "out of memory" waits until a reaper has freed the failed copy: it never
/// compiles beside it.
#[test]
fn a_retry_for_memory_waits_for_the_copy_a_reaper_frees() {
    let mut script = FakeScript::new(3, INPUT);
    script.warmup_faults = vec![(1, WarmupFault::Hangs), (2, WarmupFault::Refused)];
    script.on_drop = Some(crate::backend::fake::DropFn(Arc::new(|| {
        std::thread::sleep(Duration::from_millis(200));
    })));
    let faults = TestFaults {
        candidates: Some(vec![candidate("openvino:gpu", false)]),
        ..TestFaults::default()
    };
    let cfg = WorkerConfig {
        make_room: Some(MakeRoom::new(|| true)),
        ..faulty_cfg(faults)
    };
    let runtimes = Arc::new(Mutex::new(Runtimes::fake(script.clone())));
    let metrics = Arc::new(ModelMetrics::new("fake", "auto", ""));
    let shutdown = CancellationToken::new();
    let handle = spawn_worker(runtimes, cfg, metrics, shutdown.clone());
    wait_until("the load to end", || {
        matches!(handle.state.get(), ModelState::Failed(_))
    });
    assert_eq!(compiled_on(&script), ["openvino:gpu"; 2]);
    assert_eq!(script.max_alive(), 1, "compiled beside the failed copy");
    shutdown.cancel();
    handle.join();
}

/// A device that let a whole warm-up pass counts as hung at once: neither the next candidate on
/// that GPU nor another model tries it.
#[test]
fn a_warm_up_that_never_answers_keeps_its_gpu_from_the_next_candidate_and_model() {
    static H: crate::backend::hang::Hangs = crate::backend::hang::Hangs::new();
    const LIMIT: Duration = Duration::from_millis(100);
    static R: super::reap::Reapers = super::reap::Reapers::new(4, &H);
    let faults = |candidates| TestFaults {
        candidates: Some(candidates),
        warmup_timeout: Some(LIMIT),
        reapers: Some(&R),
        ..TestFaults::default()
    };
    // No CPU candidate: this script's warm-up hangs on every device.
    let mut hangs = FakeScript::new(1, INPUT);
    hangs.warmup_faults = vec![(0, WarmupFault::Hangs)];
    hangs.abort_hangs = true;
    let (first, stop_first) = spawn_faulty(
        &hangs,
        faults(vec![
            candidate("ort:tensorrt:0", false),
            candidate("ort:cuda:0", true),
        ]),
    );
    wait_until("the load to end", || {
        matches!(first.state.get(), ModelState::Failed(_))
    });
    assert_eq!(compiled_on(&hangs), ["ort:tensorrt:0"], "the same GPU");
    let ModelState::Failed(msg) = first.state.get() else {
        unreachable!();
    };
    assert!(msg.contains("ort:cuda:0 still does not answer"), "{msg}");

    let script = FakeScript::new(1, INPUT);
    let (second, stop_second) = spawn_faulty(
        &script,
        faults(vec![
            candidate("ort:cuda:0", false),
            candidate("ort:cpu", true),
        ]),
    );
    on_the_cpu_for_a_hung(&second, "ort:cuda:0");
    assert_eq!(compiled_on(&script), ["ort:cpu"]);

    hangs.release(Ok(Vec::new()));
    assert!(R.wait_idle(SOON));
    assert_eq!(
        R.hung(&candidate("ort:cuda:0", false).device, Instant::now()),
        None
    );
    for (handle, stop) in [(first, stop_first), (second, stop_second)] {
        stop.cancel();
        handle.join();
    }
}

/// A stop during a warm-up is no sign of a hang (a first inference can take long): the device
/// counts only once the whole time of a warm-up has passed.
#[test]
fn a_stopped_warm_up_does_not_count_as_a_hang_at_once() {
    let reapers = super::reap::Reapers::leaked();
    let mut script = FakeScript::new(1, INPUT);
    script.warmup_faults = vec![(0, WarmupFault::Hangs)];
    script.abort_hangs = true;
    let gpu = candidate("ort:cuda:0", false);
    let faults = TestFaults {
        candidates: Some(vec![gpu.clone()]),
        reapers: Some(reapers),
        ..TestFaults::default()
    };
    let limit = crate::backend::hang::WARM_UP_LIMIT;
    let before = Instant::now();
    let (handle, shutdown) = spawn_faulty(&script, faults);
    wait_until("the warm-up to start", || {
        script.calls().contains(&Call::WarmupSubmit { slot: 0 })
    });
    let later = Instant::now() + limit;
    shutdown.cancel();
    joined_within_soon(handle);
    let sooner = before + limit - Duration::from_secs(1);
    assert_eq!(reapers.hung(&gpu.device, sooner), None);
    assert!(
        reapers.hung(&gpu.device, later).is_some(),
        "it hangs after all"
    );
    script.release(Ok(Vec::new()));
    assert!(reapers.wait_idle(SOON));
}

/// Stopping a worker (*Restart server*, a make-room retirement) stops its inferences, which can
/// block for good on a device that does not answer, before any watchdog looked: the device is
/// marked for as long as that lasts, counting from the inference's start.
#[test]
fn stopping_an_inference_that_hangs_marks_its_device() {
    let reapers = super::reap::Reapers::leaked();
    let gpu = candidate("ort:cuda:0", false);
    let faults = TestFaults {
        candidates: Some(vec![gpu.clone()]),
        reapers: Some(reapers),
        ..TestFaults::default()
    };
    let mut script = FakeScript::new(1, INPUT);
    script.abort_hangs = true;
    let (handle, shutdown) = spawn_faulty(&script, faults);
    wait_ready(&handle);
    script.push([Step::Hang]);
    let before = Instant::now();
    let _hangs = send_to(&handle);
    wait_until("the inference to start", || script.submits() == 1);
    let started = Instant::now();
    let grace = crate::backend::hang::BLOCKED_AFTER;
    assert_eq!(reapers.hung(&gpu.device, started + grace), None);
    shutdown.cancel();
    wait_until("the worker to stop it", || {
        script.calls().contains(&Call::Abort)
    });
    let sooner = before + grace - Duration::from_secs(1);
    assert_eq!(reapers.hung(&gpu.device, sooner), None, "it may answer");
    let hung = reapers.hung(&gpu.device, started + grace);
    assert_eq!(hung.expect("since it started").blocked, 1);
    script.release(Ok(Vec::new()));
    joined_within_soon(handle);
    assert_eq!(reapers.hung(&gpu.device, started + grace), None);
}

/// The mark of a stopping worker lasts until its engine is freed, so there is no gap before an
/// ONNX Runtime backend that gives its session up marks the device itself. Nobody waits for that:
/// every request has its answer by then.
#[test]
fn the_mark_of_a_stopping_worker_lasts_until_its_engine_is_freed() {
    let reapers = super::reap::Reapers::leaked();
    let gpu = candidate("ort:cuda:0", false);
    let faults = TestFaults {
        candidates: Some(vec![gpu.clone()]),
        reapers: Some(reapers),
        ..TestFaults::default()
    };
    let waiting: Arc<Mutex<Vec<Reply>>> = Arc::default();
    // At the engine's drop: whether the device is marked, and how many requests have an answer.
    let at_drop: Arc<Mutex<Option<(bool, usize)>>> = Arc::default();
    let mut script = FakeScript::new(1, INPUT);
    script.on_drop = Some(crate::backend::fake::DropFn(Arc::new({
        let (waiting, at_drop, device) = (waiting.clone(), at_drop.clone(), gpu.device);
        move || {
            let later = Instant::now() + crate::backend::hang::BLOCKED_AFTER;
            let answered = waiting
                .lock()
                .unwrap()
                .iter_mut()
                .filter_map(|r| r.0.try_recv().ok())
                .count();
            *at_drop.lock().unwrap() = Some((reapers.hung(&device, later).is_some(), answered));
        }
    })));
    let (handle, shutdown) = spawn_faulty(&script, faults);
    wait_ready(&handle);
    script.push([Step::Hang]);
    waiting.lock().unwrap().push(send_to(&handle));
    wait_until("the inference to start", || script.submits() == 1);
    waiting.lock().unwrap().push(send_to(&handle));
    shutdown.cancel();
    joined_within_soon(handle);
    assert_eq!(*at_drop.lock().unwrap(), Some((true, 2)));
    let later = Instant::now() + crate::backend::hang::BLOCKED_AFTER;
    assert_eq!(reapers.hung(&gpu.device, later), None, "freed");
}

/// An engine given up on with an inference still in flight: the device has not answered since
/// that one started, not since the hand-over.
#[test]
fn an_engine_given_up_on_counts_from_its_oldest_running_inference() {
    let reapers = super::reap::Reapers::leaked();
    let gpu = candidate("ort:cuda:0", false);
    let dead = Arc::new(AtomicBool::new(false));
    let faults = TestFaults {
        candidates: Some(vec![gpu.clone()]),
        reapers: Some(reapers),
        // The other session is found dead by the next submit.
        submit: Some(Arc::new({
            let dead = dead.clone();
            move || match dead.load(Ordering::SeqCst) {
                false => Ok(()),
                true => Err(crate::backend::SessionDead {
                    slot: 1,
                    reason: "gone".into(),
                }
                .into()),
            }
        })),
        ..TestFaults::default()
    };
    let mut script = FakeScript::new(2, INPUT);
    script.abort_hangs = true;
    let (handle, shutdown) = spawn_faulty(&script, faults);
    wait_ready(&handle);
    script.push([Step::Hang]);
    let _hangs = send_to(&handle);
    wait_until("the inference to start", || script.submits() == 1);
    let running = Instant::now();
    dead.store(true, Ordering::SeqCst);
    let _finds_it_dead = send_to(&handle);
    wait_until("the engine to be given up", || {
        script.calls().contains(&Call::Abort)
    });
    let grace = crate::backend::hang::BLOCKED_AFTER;
    let hung = reapers.hung(&gpu.device, running + grace);
    assert_eq!(hung.expect("since it started").blocked, 1);
    script.release(Ok(Vec::new()));
    assert!(reapers.wait_idle(SOON));
    shutdown.cancel();
    handle.join();
}

/// S2b (a): a frame kept past its preprocessing is charged to the frame budget while it waits
/// (here in the save queue) and gives its bytes back when it drops. With a full budget the
/// frame is not kept: the request is still answered, here by the primary, without the night
/// model and without a saved image.
#[test]
fn kept_frames_are_charged_and_a_full_budget_answers_without_them() {
    use crate::server::body_budget::leaked;
    let dir = crate::test_dirs::TempDir::unmade("save-frames");
    for (budget, kept) in [(leaked(0), false), (leaked(1 << 30), true)] {
        let (saver, saves) = super::save::Saver::unstarted(4);
        let peers = Peers::new();
        let night = Harness::start_named("night", 1, live_with_night(None), peers.clone());
        let live = LiveSettings {
            save_image_path: Some(dir.to_path_buf()),
            ..live_with_night(Some("Night"))
        };
        let faults = TestFaults {
            saver: Some(Arc::new(saver)),
            frames: Some(budget),
            ..TestFaults::default()
        };
        let day = Harness::start_faulty("day", 1, live, peers.clone(), faults);
        peers.publish([&day.handle, &night.handle]);
        night.script.push([det(3, 0)]);
        day.script.push([det(1, 0), det(2, 0)]);
        let ir = day.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait();
        let colour = day.send("day.jpg").wait();
        if kept {
            assert_eq!(label(&ir), "c3", "the night model answered");
            assert_eq!(label(&colour), "c1");
            let job = saves.recv_timeout(SOON).unwrap();
            assert_eq!(job.image_name, "day.jpg");
            assert!(saves.try_recv().is_err());
            assert!(job.img.is_charged());
            assert_eq!(
                budget.used(),
                job.img.rgb.capacity(),
                "only the queued frame"
            );
            drop(job);
            assert_eq!(budget.used(), 0);
            assert_eq!(budget.rejected(), 0);
        } else {
            assert_eq!(label(&ir), "c1", "answered here, without the night model");
            assert_eq!(label(&colour), "c2");
            assert_eq!(night.script.submits(), 0);
            assert!(saves.try_recv().is_err(), "no saved image");
            assert_eq!(budget.used(), 0);
            assert_eq!(budget.rejected(), 2);
        }
        day.stop();
        night.stop();
    }
}

/// S2b review: a day frame kept only in case it was a night one is no refusal when the budget is
/// full (nothing needed it): not counted, not warned. A night / IR frame the night model needed is.
#[test]
fn a_day_frame_kept_for_routing_only_is_no_refusal() {
    use crate::server::body_budget::leaked;
    let budget = leaked(0);
    let peers = Peers::new();
    let night = Harness::start_named("night", 1, live_with_night(None), peers.clone());
    let faults = TestFaults {
        frames: Some(budget),
        ..TestFaults::default()
    };
    let day = Harness::start_faulty(
        "day",
        1,
        live_with_night(Some("Night")),
        peers.clone(),
        faults,
    );
    peers.publish([&day.handle, &night.handle]);
    day.script.push([det(1, 0), det(2, 0)]);
    let colour = day.send("day.jpg").wait();
    assert_eq!(label(&colour), "c1");
    assert_eq!(budget.rejected(), 0, "no work needed the day frame");
    let ir = day.send_at(gray_jpeg(), "ir.jpg", Instant::now()).wait();
    assert_eq!(label(&ir), "c2", "answered here, without the night model");
    assert_eq!(night.script.submits(), 0);
    assert_eq!(budget.rejected(), 1, "the night model needed this one");
    day.stop();
    night.stop();
}
