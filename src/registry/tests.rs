//! Tests of the model registry ([`super`]): names and default models, live settings, and stopping
//! and retiring workers.

use super::*;

#[test]
fn bounded_lock_wait_gives_up_on_a_busy_lock() {
    let m = Arc::new(Mutex::new(1u32));
    assert_eq!(
        try_lock_within(&m, Duration::from_millis(10)).map(|g| *g),
        Some(1)
    );
    // Held for the whole wait (a compiling model): give up after about `wait`.
    let held = m.lock().unwrap();
    let t = Instant::now();
    assert!(try_lock_within(&m, Duration::from_millis(100)).is_none());
    let waited = t.elapsed();
    assert!(waited >= Duration::from_millis(100), "{waited:?}");
    assert!(waited < Duration::from_secs(2), "{waited:?}");
    drop(held);
    // Released during the wait: taken.
    let m2 = m.clone();
    let g = m.lock().unwrap();
    let h = std::thread::spawn(move || try_lock_within(&m2, Duration::from_secs(5)).map(|g| *g));
    std::thread::sleep(Duration::from_millis(50));
    drop(g);
    assert_eq!(h.join().unwrap(), Some(1));
    assert_eq!(RELOAD_LOCK_WAIT, Duration::from_secs(2));
}

/// The `swap-{name}` wait sleeps on the gate: a replacement that stays `Initializing` is
/// looked at about once per recheck (the old 50 ms poll looked ~10 times in 500 ms), a
/// cancel ends the wait at once, and a replacement that turns Ready ends it at once.
#[test]
fn swap_wait_sleeps_on_the_gate_and_ends_at_once() {
    use crate::startup::StateHandle;
    let wait = |state: StateHandle, gate: LoadGate, stop: CancellationToken| {
        std::thread::spawn(move || {
            await_replacement(
                &state,
                &gate,
                &stop,
                || true,
                Duration::from_secs(60),
                Duration::from_millis(250),
            )
        })
    };
    let until_done = |h: &std::thread::JoinHandle<(SwapEnd, u32)>, what: &str| {
        let t = Instant::now();
        while !h.is_finished() {
            assert!(t.elapsed() < Duration::from_secs(1), "{what}");
            std::thread::sleep(Duration::from_millis(5));
        }
    };

    // Stays Initializing: one look, then asleep until the cancel.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.child_token());
    std::thread::sleep(Duration::from_millis(500));
    assert!(!h.is_finished());
    stop.cancel();
    until_done(&h, "a cancel did not end the wait within 1 s");
    let (end, looks) = h.join().unwrap();
    assert_eq!(end, SwapEnd::Gone);
    assert!(looks <= 2, "{looks} looks in 500 ms while Initializing");

    // Turns Ready (the state is set before the gate opens): taken over at once.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.clone());
    std::thread::sleep(Duration::from_millis(50));
    state.set(ModelState::Ready);
    gate.open();
    until_done(&h, "a Ready replacement was not taken within 1 s");
    assert_eq!(h.join().unwrap().0, SwapEnd::Ready);

    // Failed works the same way.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    let h = wait(state.clone(), gate.clone(), stop.clone());
    state.set(ModelState::Failed("no device".into()));
    gate.open();
    until_done(&h, "a Failed replacement was not seen within 1 s");
    assert_eq!(h.join().unwrap().0, SwapEnd::Failed);

    // Waiting for a download (gate open, still Initializing): looks at the slower poll,
    // then takes over once it is Ready.
    let (state, gate, stop) = (
        StateHandle::new(),
        LoadGate::new(),
        CancellationToken::new(),
    );
    gate.open();
    state.set_waiting_for_download("downloading 42%");
    let h = wait(state.clone(), gate.clone(), stop.clone());
    std::thread::sleep(Duration::from_millis(600));
    state.set(ModelState::Ready);
    let t = Instant::now();
    while !h.is_finished() {
        assert!(
            t.elapsed() < Duration::from_secs(2),
            "not taken after the download"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let (end, looks) = h.join().unwrap();
    assert_eq!(end, SwapEnd::Ready);
    assert!(looks <= 5, "{looks} looks in ~600 ms of a download wait");

    // No longer pending (put in place by make_room): ends at the next recheck.
    let (state, gate) = (StateHandle::new(), LoadGate::new());
    let pending = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|sc| {
        let h = sc.spawn(|| {
            await_replacement(
                &state,
                &gate,
                &CancellationToken::new(),
                || pending.load(std::sync::atomic::Ordering::SeqCst),
                Duration::from_millis(100),
                Duration::from_millis(250),
            )
        });
        pending.store(false, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(h.join().unwrap().0, SwapEnd::Gone);
    });
}

/// A slot whose "worker" thread runs until its token is cancelled, or for `ignore` when it
/// ignores the token (a compile that cannot be interrupted).
fn slot_of(name: &str, ignore: Option<Duration>) -> WorkerSlot {
    let stop = CancellationToken::new();
    let seen = stop.clone();
    let join = std::thread::spawn(move || match ignore {
        Some(d) => std::thread::sleep(d),
        None => {
            while !seen.is_cancelled() {
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    });
    let metrics = Arc::new(crate::metrics::ModelMetrics::new(name, "auto", ""));
    WorkerSlot {
        handle: Arc::new(WorkerHandle::failed(name, "test", metrics)),
        stop,
        join: Some(join),
    }
}

/// RA-038: a helper that cannot be started still cancels the worker's token, as its comment
/// always claimed (before, the token was dropped uncancelled with the closure).
#[test]
fn a_retire_whose_helper_cannot_start_still_stops_the_worker() {
    let slot = slot_of("m", None);
    let stop = slot.stop.clone();
    let helper = retire_worker_with(slot, Stop::at_once(), |_, _| {
        Err(std::io::Error::other("no more threads"))
    });
    assert!(helper.is_none());
    assert!(stop.is_cancelled());
}

/// RA-016: the `stop-{name}` helper leaves a worker that does not end after its cancel
/// (inside a compile) behind after its join wait, instead of blocking in `join` (and with
/// it `ModelRegistry::shutdown`).
#[test]
fn a_retire_helper_leaves_a_worker_that_does_not_stop() {
    let slot = slot_of("m", Some(Duration::from_secs(5)));
    let how = Stop {
        join: Duration::from_millis(200),
        ..Stop::at_once()
    };
    let t = Instant::now();
    let helper = retire_worker(slot, how).unwrap();
    helper.join().unwrap();
    let took = t.elapsed();
    assert!(took >= Duration::from_millis(200), "{took:?}");
    assert!(took < Duration::from_secs(4), "{took:?}");
    // A worker that does stop is joined.
    let slot = slot_of("n", None);
    let helper = retire_worker(slot, Stop::at_once()).unwrap();
    let t = Instant::now();
    helper.join().unwrap();
    assert!(t.elapsed() < Duration::from_secs(4));
}

/// `shutdown_by` over hand-built slots: the ones that stop are joined, the others left
/// behind at the shared deadline, and an empty registry has nothing to wait for.
#[test]
fn shutdown_by_joins_what_stops_and_leaves_the_rest() {
    let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
    {
        let mut s = reg.write();
        s.workers = vec![
            slot_of("slow1", Some(Duration::from_secs(5))),
            slot_of("quick", None),
            slot_of("slow2", Some(Duration::from_secs(5))),
        ];
        s.rebuild_names();
    }
    let t = Instant::now();
    let stopped = reg.shutdown_by(Instant::now() + Duration::from_millis(300));
    let took = t.elapsed();
    assert_eq!(stopped.joined, 1, "{stopped:?}");
    assert_eq!(stopped.left, ["slow1", "slow2"], "{stopped:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert!(reg.names().is_empty());
    let again = reg.shutdown_by(Instant::now());
    assert_eq!(again.joined, 0);
    assert!(again.left.is_empty());
}

#[test]
fn name_normalization() {
    assert_eq!(normalize_name("IPcam-General"), "ipcam-general");
    assert_eq!(normalize_name("IPcam-general.onnx"), "ipcam-general");
    assert_eq!(normalize_name("yolo26s.XML"), "yolo26s");
    assert_eq!(normalize_name(".onnx"), ".onnx");
    assert_eq!(normalize_name(" a.b "), "a.b");
}

#[test]
fn load_request_fallback_rules() {
    use crate::backend::plan_candidates;
    let gpu = ["CPU".to_string(), "GPU".to_string()];
    let plan = |c: &Config, m: &ModelConfig| -> Vec<String> {
        plan_candidates(&c.device_spec_for(m).unwrap(), &gpu)
            .iter()
            .map(|c| c.device.to_string())
            .collect()
    };
    let mut c = Config {
        device: "GPU".into(),
        ..Config::default()
    };
    let m = ModelConfig::default();
    let r = load_request(&c, &m, "m.xml".into());
    assert_eq!(r.requested, "GPU");
    assert_eq!(plan(&c, &m), ["openvino:gpu", "openvino:cpu"]);
    c.force_cpu = true;
    let r = load_request(&c, &m, "m.xml".into());
    assert_eq!(r.requested, "CPU");
    assert_eq!(plan(&c, &m), ["openvino:cpu"]);
}

#[test]
fn empty_config_is_an_error() {
    let c = Config::default();
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("--model"));
}

#[test]
fn duplicate_names_rejected() {
    let mut c = Config::default();
    for p in ["a/x.onnx", "b/X.xml"] {
        c.models.push(ModelConfig {
            path: p.into(),
            ..Default::default()
        });
    }
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("duplicate"));
}

#[test]
fn default_model_resolution() {
    let mut c = Config::default();
    for p in ["models/yolo26s.xml", "models/IPcam-general.onnx"] {
        c.models.push(ModelConfig {
            path: p.into(),
            ..Default::default()
        });
    }
    assert_eq!(resolve_default(&c), Some(0));
    for name in ["IPcam-general", "ipcam-GENERAL.onnx", " ipcam-general "] {
        c.default_model = Some(name.into());
        assert_eq!(resolve_default(&c), Some(1), "{name}");
    }
    c.default_model = Some("yolo26s.XML".into());
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some("nope".into());
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some(String::new());
    assert_eq!(resolve_default(&c), Some(0));
    c.models.clear();
    assert_eq!(resolve_default(&c), None);
}

#[test]
fn default_model_resolution_over_enabled_models() {
    let mut c = Config::default();
    for (p, enabled) in [("a.onnx", false), ("b.onnx", true), ("c.onnx", true)] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled,
            ..Default::default()
        });
    }
    // Indices are into the enabled models (= the workers): b -> 0, c -> 1.
    assert_eq!(resolve_default(&c), Some(0));
    c.default_model = Some("c".into());
    assert_eq!(resolve_default(&c), Some(1));
    // Default names a disabled model: first enabled one.
    c.default_model = Some("a".into());
    assert_eq!(resolve_default(&c), Some(0));
    for m in &mut c.models {
        m.enabled = false;
    }
    assert_eq!(resolve_default(&c), None);
}

/// Startup's default (enabled models counted before it) equals the by-name one every later
/// change uses, with disabled entries before the default (QA-278).
#[test]
fn startup_and_by_name_defaults_agree_with_disabled_entries_first() {
    let mut c = Config::default();
    for (p, enabled) in [
        ("a.onnx", false),
        ("b.onnx", false),
        ("c.onnx", true),
        ("d.onnx", false),
        ("e.onnx", true),
    ] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled,
            ..Default::default()
        });
    }
    // The workers are the enabled models in config order, as `plan_models` makes them.
    let by_name: HashMap<String, usize> = c
        .enabled_models()
        .enumerate()
        .map(|(i, m)| (m.key(), i))
        .collect();
    for default in [
        None,
        Some("a"),
        Some("C"),
        Some("d"),
        Some("e.onnx"),
        Some("nope"),
    ] {
        c.default_model = default.map(str::to_string);
        assert_eq!(
            resolve_default(&c),
            default_by_name(&c, &by_name, by_name.len()),
            "{default:?}"
        );
    }
    c.default_model = Some("e".into());
    assert_eq!(resolve_default(&c), Some(1));
}

#[test]
fn all_disabled_still_validates_names() {
    let mut c = Config::default();
    for p in ["a/x.onnx", "b/X.xml"] {
        c.models.push(ModelConfig {
            path: p.into(),
            enabled: false,
            ..Default::default()
        });
    }
    let m = Arc::new(Metrics::new("0"));
    let err = ModelRegistry::start(&c, &m, CancellationToken::new()).expect_err("must fail");
    assert!(format!("{err:#}").contains("duplicate"));
}

#[test]
fn pool_size_from_profile_and_planned_devices() {
    use crate::backend::spec::{Device, Runtime, Target};
    use crate::backend::{GpuAdapter, GpuVendor, HardwareInfo};
    use crate::profile::{Facts, classify};
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![GpuAdapter {
            vendor: GpuVendor::Intel,
            name: "Intel(R) UHD Graphics 630".into(),
            vram_mb: 0,
            index: 0,
            discrete: false,
            cuda: None,
        }],
    );
    let profile = classify(&Facts::from_hardware(6, Some(16.0), &hw));
    let cpu = Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap();
    let ort_cpu = Device::new(Runtime::Ort, Target::Cpu, None).unwrap();
    let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
    let mut c = Config::default();
    assert_eq!(preprocess_threads(&c, &profile, &[]), 3);
    assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu), Some(cpu)]), 3);
    assert_eq!(
        preprocess_threads(&c, &profile, &[Some(cpu), Some(ort_cpu), None]),
        2,
        "every model on a CPU device"
    );
    assert_eq!(preprocess_threads(&c, &profile, &[None]), 3);
    c.preprocess_threads = 6;
    assert_eq!(preprocess_threads(&c, &profile, &[Some(cpu)]), 6);
    // QA-120: accepted up to 256, applied up to the cap (with a warning, once).
    c.preprocess_threads = 200;
    let cap = crate::profile::MAX_PREPROCESS_THREADS_SETTING;
    assert_eq!(preprocess_threads(&c, &profile, &[Some(gpu)]), cap);
    assert!(
        !crate::profile::warn_capped("", "preprocess_threads", 200, cap),
        "the call above warned"
    );
}

#[test]
fn apply_live_swaps_settings_and_default() {
    let metrics = Metrics::new("0");
    let workers = ["a", "b"]
        .iter()
        .map(|n| WorkerHandle::failed(*n, "test", metrics.model(n)))
        .collect();
    let reg = ModelRegistry::from_handles(workers, Some(0), RuntimeInfo::default());
    let mut c = Config::default();
    for n in ["a", "b", "off"] {
        c.models.push(ModelConfig {
            name: Some(n.into()),
            path: format!("{n}.onnx").into(),
            enabled: n != "off",
            ..Default::default()
        });
    }
    // Defaults everywhere: nothing changes.
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    c.confidence_threshold = 0.3;
    c.models[1].confidence_threshold = Some(0.8);
    c.models[1].object_filter = Some(vec!["person".into()]);
    c.request_timeout_secs = 3;
    c.default_model = Some("B".into());
    let applied = reg.apply_live(&c);
    assert_eq!(applied.models, ["a", "b"]);
    assert!(applied.default_changed);
    assert_eq!(reg.default_model().unwrap().name, "b");
    let a = reg.by_name("a").unwrap();
    assert_eq!(a.live().confidence_threshold, 0.3);
    assert_eq!(a.request_timeout(), Duration::from_secs(3));
    let b = reg.by_name("b").unwrap().live();
    assert_eq!(b.confidence_threshold, 0.8);
    assert_eq!(b.object_filter, ["person"]);
    // Idempotent.
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    // A device profile is live too: swapped in, no reload.
    c.models[0]
        .device_thresholds
        .insert("openvino:gpu".into(), 0.25);
    let applied = reg.apply_live(&c);
    assert_eq!(applied.models, ["a"]);
    assert!(!applied.default_changed);
    assert_eq!(reg.reloads("a"), 0);
    let a = reg.by_name("a").unwrap();
    assert_eq!(a.live().confidence_threshold, 0.3);
    assert_eq!(
        a.live().threshold_for("openvino:gpu.0"),
        (
            0.25,
            crate::config::ThresholdSource::Device("openvino:gpu".into())
        )
    );
    // Not loaded: the fallback.
    assert_eq!(
        a.effective_threshold(),
        (0.3, crate::config::ThresholdSource::Global)
    );
    *a.device.write().unwrap() = Some(crate::backend::DeviceInfo {
        spec: "openvino:gpu".into(),
        ..Default::default()
    });
    assert_eq!(a.effective_threshold().0, 0.25);
    c.models[0]
        .device_thresholds
        .insert("openvino:gpu".into(), 0.2);
    assert_eq!(reg.apply_live(&c).models, ["a"]);
    assert_eq!(a.effective_threshold().0, 0.2);
    assert_eq!(reg.apply_live(&c), LiveApplied::default());
    // A default that is not served falls back to the first served model.
    c.default_model = Some("off".into());
    assert!(reg.apply_live(&c).default_changed);
    assert_eq!(reg.default_model().unwrap().name, "a");
}

#[test]
fn registries_from_handles_cannot_reload() {
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(
        vec![WorkerHandle::failed("a", "test", metrics.model("a"))],
        Some(0),
        RuntimeInfo::default(),
    );
    assert!(!reg.can_reload());
    let c = Config::default();
    assert!(reg.reload_model("a", &c, None).is_err());
    assert_eq!(reg.reloads("a"), 0);
    assert_eq!(reg.names(), ["a"]);
}

#[test]
fn peers_follow_the_served_workers() {
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(
        vec![
            WorkerHandle::failed("Day", "test", metrics.model("Day")),
            WorkerHandle::failed("night", "test", metrics.model("night")),
        ],
        Some(0),
        RuntimeInfo::default(),
    );
    let peers = reg.peers();
    assert_eq!(peers.get("NIGHT.onnx").unwrap().name, "night");
    assert_eq!(peers.get("day").unwrap().name, "Day");
    assert!(peers.get("other").is_none());
    // A worker taken out of the registry drops out of the directory with its last handle.
    let night = {
        let mut s = reg.write();
        let i = s.by_name["night"];
        let slot = s.workers.remove(i);
        s.rebuild_names();
        slot
    };
    assert!(peers.get("night").is_none());
    drop(night);
    reg.shutdown();
    assert!(peers.get("day").is_none(), "cleared at shutdown");
}

#[test]
fn shutdown_joins_retired_workers() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let metrics = Metrics::new("0");
    let reg = ModelRegistry::from_handles(Vec::new(), None, RuntimeInfo::default());
    let generation = CancellationToken::new();
    let stopped = Arc::new(AtomicBool::new(false));
    // A worker that only exits once its token is cancelled (its sender is still held).
    let stop = generation.child_token();
    let (token, flag) = (stop.clone(), stopped.clone());
    let join = std::thread::spawn(move || {
        while !token.is_cancelled() {
            std::thread::sleep(Duration::from_millis(5));
        }
        std::thread::sleep(Duration::from_millis(50));
        flag.store(true, Ordering::SeqCst);
    });
    let slot = WorkerSlot {
        handle: Arc::new(WorkerHandle::failed("a", "test", metrics.model("a"))),
        stop,
        join: Some(join),
    };
    let how = Stop::draining(&slot.handle);
    reg.served.retire(slot, how);
    // A handle without a thread is cancelled in place; no helper is kept.
    let b_stop = generation.child_token();
    let slot = WorkerSlot {
        handle: Arc::new(WorkerHandle::failed("b", "test", metrics.model("b"))),
        stop: b_stop.clone(),
        join: None,
    };
    let how = Stop::draining(&slot.handle);
    reg.served.retire(slot, how);
    assert!(b_stop.is_cancelled());
    assert_eq!(reg.served.retiring.lock_recover().len(), 1);
    assert!(!stopped.load(Ordering::SeqCst));
    // Cancelling the generation token first (as the runner does) cuts the drain short; the
    // helper then joins the worker, and shutdown joins the helper.
    let t = Instant::now();
    generation.cancel();
    reg.shutdown();
    assert!(
        stopped.load(Ordering::SeqCst),
        "shutdown returned before the worker"
    );
    assert!(t.elapsed() < Duration::from_secs(5));
}

#[test]
fn reload_texts() {
    let r = Reload::Spawned {
        name: "m".into(),
        device: "OpenVINO CPU".into(),
        replaced: true,
    };
    assert_eq!(r.describe(), "reloading m on OpenVINO CPU");
    let r = Reload::Spawned {
        name: "m".into(),
        device: "auto".into(),
        replaced: false,
    };
    assert_eq!(r.describe(), "loading m on auto");
    assert_eq!(
        Reload::Stopped { name: "m".into() }.describe(),
        "stopping m"
    );
}
