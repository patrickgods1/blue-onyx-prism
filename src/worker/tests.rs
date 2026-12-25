//! Tests of the model worker's handle and settings ([`super`]): queue sizes, the gate, peers,
//! status texts and thresholds.

use super::*;
use crossbeam_channel::Receiver;

#[test]
fn queue_sizing() {
    let t = Duration::from_secs(15);
    assert_eq!(auto_queue_size(t, 100), 64);
    assert_eq!(auto_queue_size(t, 500), 30);
    assert_eq!(auto_queue_size(t, 0), 64);
    assert_eq!(auto_queue_size(Duration::from_secs(1), 5000), 1);
    assert_eq!(auto_queue_size(Duration::from_millis(1000), 300), 3);
}

#[test]
fn threshold_override() {
    assert_eq!(effective_threshold(0.0, 0.5), 0.5);
    assert_eq!(effective_threshold(0.3, 0.5), 0.3);
    assert_eq!(effective_threshold(-1.0, 0.5), 0.5);
    assert_eq!(effective_threshold(f32::NAN, 0.5), 0.5);
    // PL-01: never below the floor, whether from the request or the config.
    let floor = crate::model::nms::MIN_CONFIDENCE_FLOOR;
    assert_eq!(floor, 0.01);
    assert_eq!(effective_threshold(0.000_001, 0.5), floor);
    assert_eq!(effective_threshold(0.0, 0.0), floor);
    assert_eq!(effective_threshold(0.0, 0.005), floor);
    assert_eq!(effective_threshold(f32::INFINITY, f32::NAN), floor);
    assert_eq!(effective_threshold(0.01, 0.5), 0.01);
    assert_eq!(effective_threshold(0.0, 0.02), 0.02);
    // Percent from a client that does not send a fraction; nonsense above 100 ignored.
    assert_eq!(effective_threshold(1.0, 0.5), 1.0);
    assert_eq!(effective_threshold(40.0, 0.5), 0.4);
    assert_eq!(effective_threshold(100.0, 0.5), 1.0);
    assert_eq!(effective_threshold(101.0, 0.5), 0.5);
    assert_eq!(effective_threshold(1e9, 0.5), 0.5);
}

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
fn gate_and_cancel() {
    let g = LoadGate::new();
    assert!(!g.is_open());
    let token = CancellationToken::new();
    let g2 = g.clone();
    let t2 = token.clone();
    let h = std::thread::spawn(move || g2.wait(&t2));
    std::thread::sleep(Duration::from_millis(20));
    g.open();
    assert!(h.join().unwrap());

    let g = LoadGate::new();
    let t3 = token.clone();
    let g3 = g.clone();
    let h = std::thread::spawn(move || g3.wait(&t3));
    token.cancel();
    assert!(!h.join().unwrap());
}

/// `wait_timeout` ends on the gate, on a cancel of the token or a parent (within a second
/// of a long timeout), or at its timeout; an open gate or a cancelled token answer at once.
#[test]
fn gate_wait_timeout_ends_on_open_cancel_or_time() {
    let g = LoadGate::new();
    let token = CancellationToken::new();
    let t = Instant::now();
    assert_eq!(
        g.wait_timeout(&token, Duration::from_millis(60)),
        GateWait::TimedOut
    );
    assert!(t.elapsed() >= Duration::from_millis(60));

    for through_parent in [false, true] {
        let parent = CancellationToken::new();
        let child = parent.child_token();
        let canceller = if through_parent {
            parent.clone()
        } else {
            child.clone()
        };
        let g2 = g.clone();
        let h = std::thread::spawn(move || g2.wait_timeout(&child, Duration::from_secs(600)));
        std::thread::sleep(Duration::from_millis(30));
        let t = Instant::now();
        canceller.cancel();
        while !h.is_finished() {
            assert!(
                t.elapsed() < Duration::from_secs(1),
                "a cancel did not wake it"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(h.join().unwrap(), GateWait::Cancelled);
    }

    let token = CancellationToken::new();
    let g2 = g.clone();
    let t2 = token.clone();
    let h = std::thread::spawn(move || g2.wait_timeout(&t2, Duration::from_secs(600)));
    std::thread::sleep(Duration::from_millis(30));
    g.open();
    assert_eq!(h.join().unwrap(), GateWait::Open);
    assert_eq!(g.wait_timeout(&token, Duration::ZERO), GateWait::Open);
    token.cancel();
    assert_eq!(
        LoadGate::new().wait_timeout(&token, Duration::from_secs(600)),
        GateWait::Cancelled
    );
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
fn request_ids_are_short_and_distinct() {
    let a = new_request_id();
    let b = new_request_id();
    assert_eq!(a.len(), 8);
    assert!(a.chars().all(|c| c.is_ascii_hexdigit()), "{a}");
    assert_ne!(a, b);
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

#[test]
fn live_settings_resolve_night_rules_per_model() {
    use std::collections::BTreeMap;
    let mut c = Config {
        night_confidence_threshold: Some(0.6),
        label_thresholds: BTreeMap::from([("Person".to_string(), 0.5), ("car".to_string(), 0.7)]),
        person_aspect: Some([0.2, 0.9]),
        ..Config::default()
    };
    c.static_suppression.enabled = true;
    let plain = ModelConfig::default();
    let l = LiveSettings::for_model(&c, &plain);
    assert_eq!(l.filters.night_confidence_threshold, Some(0.6));
    assert_eq!(l.filters.person_aspect, Some([0.2, 0.9]));
    assert_eq!(l.filters.label_thresholds.len(), 2);
    assert!(l.static_suppression.enabled);
    let own = ModelConfig {
        night_confidence_threshold: Some(0.8),
        label_thresholds: Some(BTreeMap::from([("person".to_string(), 0.65)])),
        suppress_overlaps: Some(Vec::new()),
        static_suppression: Some(crate::static_memory::StaticSuppression::default()),
        ..ModelConfig::default()
    };
    let l = LiveSettings::for_model(&c, &own);
    assert_eq!(l.filters.night_confidence_threshold, Some(0.8));
    // Merged: the model's `person` replaces the global `Person`, `car` stays.
    assert_eq!(
        l.filters.label_thresholds,
        BTreeMap::from([("car".to_string(), 0.7), ("person".to_string(), 0.65)])
    );
    assert_eq!(l.filters.person_aspect, Some([0.2, 0.9]));
    assert!(!l.static_suppression.enabled);
    // Defaults: nothing to do.
    assert!(LiveSettings::default().filters.is_noop());
    assert!(!LiveSettings::default().static_suppression.enabled);
}

fn profiled(model: Option<f32>, profiles: &[(&str, f32)]) -> LiveSettings {
    let m = ModelConfig {
        confidence_threshold: model,
        device_thresholds: profiles.iter().map(|(k, v)| (k.to_string(), *v)).collect(),
        ..ModelConfig::default()
    };
    LiveSettings::for_model(&Config::default(), &m)
}

#[test]
fn night_threshold_replaces_the_threshold_on_night_and_ir_frames() {
    use crate::image_stats::Scene;
    let mut l = profiled(Some(0.5), &[("ort:coreml", 0.45)]);
    // Off: every scene uses the day value.
    assert_eq!(l.threshold_for_scene("ort:coreml", Scene::Ir).0, 0.45);
    l.night_threshold = Some(0.3);
    assert_eq!(
        l.threshold_for_scene("ort:coreml", Scene::Day),
        (0.45, ThresholdSource::Device("ort:coreml".into()))
    );
    // Lower than the profile and the model value at night and on IR frames.
    for s in [Scene::Night, Scene::Ir] {
        assert_eq!(
            l.threshold_for_scene("ort:coreml", s),
            (0.3, ThresholdSource::Night)
        );
        assert_eq!(l.threshold_for_scene("openvino:cpu", s).0, 0.3);
    }
    // A request's `min_confidence` still wins.
    assert_eq!(effective_threshold(0.6, 0.3), 0.6);
    let m = ModelConfig {
        night_threshold: Some(0.7),
        ..ModelConfig::default()
    };
    let l = LiveSettings::for_model(&Config::default(), &m);
    assert_eq!(l.threshold_for_scene("", Scene::Night).0, 0.7);
}

#[test]
fn threshold_for_picks_the_profile_of_the_device() {
    let dev = |s: &str| ThresholdSource::Device(s.into());
    let l = profiled(
        None,
        &[
            ("openvino:gpu", 0.25),
            ("ort:coreml", 0.3),
            ("ort:cuda:1", 0.2),
        ],
    );
    let global = Config::default().confidence_threshold;
    assert_eq!(l.confidence_threshold, global);
    assert_eq!(l.fallback_source, ThresholdSource::Global);
    assert_eq!(l.threshold_for("ort:coreml"), (0.3, dev("ort:coreml")));
    // No index = index 0, any spelling.
    for d in ["openvino:gpu", "openvino:gpu.0", "GPU", "GPU.0"] {
        assert_eq!(l.threshold_for(d), (0.25, dev("openvino:gpu")), "{d}");
    }
    assert_eq!(l.threshold_for("ort:cuda:1"), (0.2, dev("ort:cuda:1")));
    // Other devices and `auto`: the fallback.
    for d in ["openvino:gpu.1", "ort:cuda", "openvino:cpu", "auto", ""] {
        assert_eq!(l.threshold_for(d), (global, ThresholdSource::Global), "{d}");
    }
    let l = profiled(Some(0.4), &[("openvino:gpu.0", 0.25)]);
    assert_eq!(l.fallback_source, ThresholdSource::Model);
    assert_eq!(
        l.threshold_for("openvino:gpu"),
        (0.25, dev("openvino:gpu.0"))
    );
    assert_eq!(
        l.threshold_for("openvino:cpu"),
        (0.4, ThresholdSource::Model)
    );
    // A request's `min_confidence` still wins over the profile.
    let (t, _) = l.threshold_for("openvino:gpu");
    assert_eq!(effective_threshold(0.6, t), 0.6);
    assert_eq!(effective_threshold(0.0, t), 0.25);
}

#[test]
fn set_live_sees_a_profile_change_and_effective_threshold_follows_the_device() {
    let h = WorkerHandle::failed("m", "x", Arc::new(ModelMetrics::new("m", "CPU", "")));
    // Same as the defaults: no change.
    assert!(!h.set_live(profiled(None, &[])));
    assert!(h.set_live(profiled(None, &[("openvino:cpu", 0.3)])));
    assert!(!h.set_live(profiled(None, &[("openvino:cpu", 0.3)])));
    assert!(h.set_live(profiled(None, &[("openvino:cpu", 0.35)])));
    // Not loaded: the fallback.
    let global = Config::default().confidence_threshold;
    assert_eq!(h.effective_threshold(), (global, ThresholdSource::Global));
    *h.device.write().unwrap() = Some(DeviceInfo {
        requested: "auto".into(),
        spec: "openvino:cpu".into(),
        ..DeviceInfo::default()
    });
    assert_eq!(
        h.effective_threshold(),
        (0.35, ThresholdSource::Device("openvino:cpu".into()))
    );
    // A fallback to another device: its own value.
    *h.device.write().unwrap() = Some(DeviceInfo {
        requested: "openvino:cpu".into(),
        spec: "ort:cpu".into(),
        fell_back: true,
        ..DeviceInfo::default()
    });
    assert_eq!(h.effective_threshold(), (global, ThresholdSource::Global));
}
