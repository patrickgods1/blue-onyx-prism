//! Tests of the worker's handle ([`super`]): the lazy load, handing a request to a peer, joining,
//! and the texts for a model that is loading or failed.

use super::*;
use crate::api::VisionDetectionRequest;
use crate::worker::{PeerMiss, Peers};
use crossbeam_channel::Receiver;

#[test]
fn unknown_filter_labels_are_found() {
    let classes = ["person".to_string(), "Car".to_string()];
    assert!(unknown_filter_labels(&[], &classes).is_empty());
    assert!(unknown_filter_labels(&["PERSON".into(), "car".into()], &classes).is_empty());
    assert_eq!(
        unknown_filter_labels(&["person".into(), "dog".into(), "cat".into()], &classes),
        ["dog", "cat"]
    );
    // Unknown classes: nothing to check against.
    assert!(unknown_filter_labels(&["dog".into()], &[]).is_empty());
}

#[test]
fn failed_handle() {
    let m = Arc::new(ModelMetrics::new("x", "CPU", ""));
    let h = WorkerHandle::failed("x", "missing file", m);
    assert_eq!(h.state.get(), ModelState::Failed("missing file".into()));
    assert!(h.is_full());
    assert!(!h.accepts_while_initializing());
    assert!(h.load_gate().is_open());
    h.join();
}

/// A lazy handle with no thread; the test reads its channel.
fn lazy_handle(cap: usize) -> (WorkerHandle, Receiver<WorkItem>) {
    let (sender, rx) = crossbeam_channel::bounded(cap);
    let mut h = WorkerHandle::failed(
        "lazy",
        "unused",
        Arc::new(ModelMetrics::new("lazy", "CPU", "")),
    );
    h.sender = sender;
    h.state = StateHandle::new();
    h.lazy = true;
    h.load_started = Arc::new(AtomicBool::new(false));
    (h, rx)
}

/// A lazy model nobody asked for yet loads on its first request (Home's and Stats' word);
/// once asked, it is loading.
#[test]
fn a_lazy_models_device_lines_say_it_loads_on_first_request() {
    let (h, _rx) = lazy_handle(4);
    assert_eq!(
        h.device_lines(),
        (
            "openvino:cpu".to_string(),
            "loads on first request".to_string()
        )
    );
    assert!(h.trigger_load());
    assert_eq!(h.device_lines().1, "loading");
    h.state.set(ModelState::Failed("broken".into()));
    assert_eq!(h.device_lines().1, "not loaded");
}

#[test]
fn trigger_load_is_idempotent() {
    let (h, rx) = lazy_handle(4);
    assert!(h.accepts_while_initializing());
    assert!(h.trigger_load());
    assert!(!h.accepts_while_initializing());
    assert!(!h.trigger_load());
    assert!(!h.trigger_load());
    assert_eq!(rx.len(), 1);
    assert!(matches!(rx.try_recv(), Ok(WorkItem::Load)));

    // Concurrent triggers send exactly one Load.
    let (h, rx) = lazy_handle(64);
    let h = Arc::new(h);
    let sent: usize = (0..8)
        .map(|_| {
            let h = h.clone();
            std::thread::spawn(move || h.trigger_load())
        })
        .collect::<Vec<_>>()
        .into_iter()
        .map(|t| usize::from(t.join().unwrap()))
        .sum();
    assert_eq!(sent, 1);
    assert_eq!(rx.len(), 1);

    // A full channel does not block and leaves the trigger armed for the next request.
    let (h, rx) = lazy_handle(1);
    let (tx, _r) = tokio::sync::oneshot::channel();
    h.sender
        .try_send(WorkItem::Detect(
            VisionDetectionRequest::default(),
            tx,
            Instant::now(),
        ))
        .unwrap();
    assert!(!h.trigger_load());
    assert!(h.accepts_while_initializing());
    drop(rx.try_recv());
    assert!(h.trigger_load());

    // Eager models and failed handles never send Load.
    let m = Arc::new(ModelMetrics::new("x", "CPU", ""));
    assert!(!WorkerHandle::failed("x", "boom", m).trigger_load());
}

/// QA-276: the rule the night switch and the verify lane share. Unknown names and the
/// asking worker itself miss as Unknown; a peer that is not Ready misses (a lazy one gets
/// its Load, a failed one nothing); a full queue misses; a Ready peer with room is found.
#[test]
fn peers_ready_finds_only_a_ready_peer_with_room() {
    let (h, rx) = lazy_handle(2);
    h.soft_capacity.store(2, Ordering::Relaxed);
    let h = Arc::new(h);
    let failed = Arc::new(WorkerHandle::failed(
        "Broken",
        "boom",
        Arc::new(ModelMetrics::new("Broken", "CPU", "")),
    ));
    let peers = Peers::new();
    peers.publish([&h, &failed]);

    assert_eq!(peers.ready("other", "me").err(), Some(PeerMiss::Unknown));
    // Never itself, whatever the spelling.
    assert_eq!(
        peers.ready("lazy", "Lazy.onnx").err(),
        Some(PeerMiss::Unknown)
    );

    // Lazy and not loaded: not ready, and asked to compile (once).
    assert_eq!(
        peers.ready("LAZY.xml", "me").err(),
        Some(PeerMiss::NotReady)
    );
    assert!(matches!(rx.try_recv(), Ok(WorkItem::Load)));
    assert_eq!(peers.ready("lazy", "me").err(), Some(PeerMiss::NotReady));
    assert!(rx.try_recv().is_err());
    // Failed: not ready, and no Load (it is not lazy).
    assert_eq!(peers.ready("broken", "me").err(), Some(PeerMiss::NotReady));

    h.state.set(ModelState::Ready);
    let found = peers.ready("lazy", "me").expect("ready with room");
    assert!(Arc::ptr_eq(&found, &h));
    // A queue at its soft capacity is full.
    for _ in 0..2 {
        let (tx, _r) = tokio::sync::oneshot::channel();
        h.sender
            .try_send(WorkItem::Detect(
                VisionDetectionRequest::default(),
                tx,
                Instant::now(),
            ))
            .unwrap();
    }
    assert_eq!(peers.ready("lazy", "me").err(), Some(PeerMiss::QueueFull));
    drop(rx.try_recv());
    assert!(peers.ready("lazy", "me").is_ok());
    // A dropped worker is no longer served.
    drop(found);
    drop(failed);
    assert_eq!(peers.ready("broken", "me").err(), Some(PeerMiss::Unknown));
}

/// A failed handle whose `join` is a thread that runs until `release` is set.
fn handle_with_thread() -> (WorkerHandle, Arc<AtomicBool>) {
    let release = Arc::new(AtomicBool::new(false));
    let r = release.clone();
    let mut h = WorkerHandle::failed("t", "x", Arc::new(ModelMetrics::new("t", "CPU", "")));
    h.join = Some(std::thread::spawn(move || {
        while !r.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(2));
        }
    }));
    (h, release)
}

/// QA-275: the three outcomes of `join_within`, and Stuck reported before the deadline.
#[test]
fn join_within_reports_ended_stuck_or_running() {
    // No thread.
    let m = Arc::new(ModelMetrics::new("x", "CPU", ""));
    let far = Instant::now() + Duration::from_secs(600);
    assert_eq!(
        WorkerHandle::failed("x", "boom", m).join_within(far),
        Joined::Ended
    );

    // A thread that ends while waited for.
    let (h, release) = handle_with_thread();
    let r = release.clone();
    let setter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        r.store(true, Ordering::Release);
    });
    assert_eq!(h.join_within(far), Joined::Ended);
    setter.join().unwrap();

    // Still running at the deadline: left behind.
    let (h, release) = handle_with_thread();
    assert_eq!(
        h.join_within(Instant::now() + Duration::from_millis(50)),
        Joined::Running
    );
    release.store(true, Ordering::Release);

    // Stuck while waited for: reported long before the (far) deadline.
    let (h, release) = handle_with_thread();
    let stuck = h.stuck_flag();
    let setter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(30));
        stuck.store(true, Ordering::Release);
    });
    assert_eq!(h.join_within(far), Joined::Stuck);
    setter.join().unwrap();
    release.store(true, Ordering::Release);

    // Stuck at the start wins over a deadline already passed.
    let (h, release) = handle_with_thread();
    h.stuck_flag().store(true, Ordering::Release);
    assert_eq!(h.join_within(Instant::now()), Joined::Stuck);
    release.store(true, Ordering::Release);
}

#[test]
fn handle_reports_stuck() {
    let m = Arc::new(ModelMetrics::new("x", "CPU", ""));
    let h = WorkerHandle::failed("x", "boom", m);
    assert!(!h.is_stuck());
    h.stuck_flag().store(true, Ordering::Release);
    assert!(h.is_stuck());
    h.join();
}

#[test]
fn initializing_text() {
    assert_eq!(
        initializing_message("m", Some("compiling on openvino:gpu")),
        "Model 'm' is initializing (compiling on openvino:gpu)"
    );
    assert_eq!(initializing_message("m", None), "Model 'm' is initializing");
}

#[test]
fn provider_text_before_load_names_the_planned_device() {
    use crate::backend::spec::parse;
    let m = Arc::new(ModelMetrics::new("x", "auto", ""));
    let mut h = WorkerHandle::failed("x", "boom", m);
    assert_eq!(h.execution_provider(), "not loaded");
    h.state.set(ModelState::Initializing);
    h.set_planned(parse("ort:coreml").unwrap(), None);
    assert_eq!(h.execution_provider(), "ONNX Runtime CoreML (loading)");
    h.set_planned(parse("openvino:gpu.1").unwrap(), None);
    assert_eq!(h.execution_provider(), "OpenVINO GPU.1 (loading)");
    h.set_planned(
        DeviceSpec::Auto,
        Some("ONNX Runtime CoreML (Apple M1)".into()),
    );
    assert_eq!(
        h.execution_provider(),
        "ONNX Runtime CoreML (Apple M1) (loading)"
    );
    h.state.set(ModelState::Failed("x".into()));
    assert_eq!(
        h.execution_provider(),
        "ONNX Runtime CoreML (Apple M1) (not loaded)"
    );
    h.join();
}
