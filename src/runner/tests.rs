//! Tests of the server run loop ([`super`]): bind retries, takeover between generations, stopping
//! the server and the watchdog's address.

use super::*;
use crate::config::ModelConfig;
use std::sync::atomic::AtomicBool;

/// The watchdog reaches an all-interfaces listener over loopback of the same family, and a
/// listener bound to one address at that address.
#[test]
fn watchdog_connects_to_loopback_for_an_unspecified_bind() {
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
    let v4 = |s: &str| s.parse::<IpAddr>().unwrap();
    assert_eq!(
        watchdog_ip(IpAddr::V4(Ipv4Addr::UNSPECIFIED)),
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    );
    assert_eq!(
        watchdog_ip(IpAddr::V6(Ipv6Addr::UNSPECIFIED)),
        IpAddr::V6(Ipv6Addr::LOCALHOST)
    );
    assert_eq!(watchdog_ip(v4("192.168.1.20")), v4("192.168.1.20"));
    assert_eq!(watchdog_ip(v4("fe80::1")), v4("fe80::1"));
    assert_eq!(watchdog_ip(v4("127.0.0.1")), v4("127.0.0.1"));
}

#[test]
fn takeover_waits_only_for_models_the_old_generation_serves() {
    let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert!(takeover_ready(&names(&["a", "b"]), &[]));
    assert!(!takeover_ready(&names(&["a", "b"]), &names(&["b"])));
    // New in this generation, or failed in the old one: nothing is served to protect.
    assert!(takeover_ready(&names(&["a"]), &names(&["b"])));
    assert!(takeover_ready(&[], &names(&["a"])));
}

/// *Restart server* builds a new generation, which leaves what only a process restart applies
/// as it was: each such setting ([`crate::config_merge::PROCESS_GLOBALS`]) stays pending. The
/// folder of a runtime does so only once the process is tied to it.
#[test]
fn a_server_restart_keeps_what_only_a_process_restart_applies() {
    use crate::config_merge::{PROCESS_GLOBALS, flatten_all, pending_when};
    let dir = crate::test_dirs::TempDir::new("runner-in-force");
    let start = Config {
        download_dir: Some(dir.to_path_buf()),
        ..Config::default()
    };
    let process = || {
        Process::new(
            &start,
            dir.join("config.json"),
            LogReloadHandle::detached(crate::config::LogLevel::Info),
            Arc::new(Provisioner::new()),
            Instant::now(),
            start.port,
        )
    };
    let edited = Config {
        port: start.port + 100,
        bind_address: std::net::Ipv4Addr::LOCALHOST.into(),
        https_port: start.https_port + 100,
        tls_cert_path: Some("cert.pem".into()),
        tls_key_path: Some("key.pem".into()),
        log_path: Some("logs-elsewhere".into()),
        log_format: crate::config::LogFormat::Json,
        openvino_dir: Some("openvino-elsewhere".into()),
        onnxruntime_dir: Some("onnxruntime-elsewhere".into()),
        ..start.clone()
    };
    let (was, now) = (flatten_all(&start), flatten_all(&edited));
    for k in PROCESS_GLOBALS {
        assert_ne!(was.get(*k), now.get(*k), "change {k} above");
    }
    // The keys whose old value still runs once `edited` was taken over by a restart.
    let kept = |running: &Config| {
        let p = pending_when(running, &edited, |_| true);
        assert!(p.global.is_empty() && p.models.is_empty(), "{p:?}");
        let runs = flatten_all(running);
        let kept: Vec<&str> = PROCESS_GLOBALS
            .iter()
            .copied()
            .filter(|k| runs.get(*k) == was.get(*k))
            .collect();
        assert_eq!(p.process.len(), kept.len(), "{p:?}");
        kept
    };
    let folders = ["openvino_dir", "onnxruntime_dir"];

    // Tied to both folders from the start: nothing of it is applied, at every restart.
    let p = process();
    assert_eq!(p.in_force(&start, true, true).log_path, None);
    for _ in 0..2 {
        assert_eq!(kept(&p.in_force(&edited, true, true)), PROCESS_GLOBALS);
    }
    // Also in a generation that uses neither runtime.
    assert_eq!(kept(&p.in_force(&edited, false, false)), PROCESS_GLOBALS);

    // Tied to none so far: the restart looks in the new folders.
    let p = process();
    p.in_force(&start, false, false);
    let mut others = PROCESS_GLOBALS.to_vec();
    others.retain(|k| !folders.contains(k));
    assert_eq!(kept(&p.in_force(&edited, false, false)), others);
    assert_eq!(kept(&p.in_force(&edited, true, true)), others);
    // And from then on those are the ones that stay.
    let back = p.in_force(&start, true, true);
    assert_eq!(back.openvino_dir, edited.openvino_dir);
    assert_eq!(back.onnxruntime_dir, edited.onnxruntime_dir);
}

/// A library that was loaded stays for the life of the process, also when no OpenVINO core
/// came of it (too old, say): a changed `openvino_dir` then waits for a process restart.
#[test]
fn a_library_without_a_core_keeps_its_folder() {
    if !crate::test_dirs::in_own_process("runner::tests::a_library_without_a_core_keeps_its_folder")
    {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("runner-openvino-kept");
    let start = Config {
        download_dir: Some(dir.to_path_buf()),
        auto_download: false,
        openvino_dir: Some("openvino-first".into()),
        ..Config::default()
    };
    let process = Process::new(
        &start,
        dir.join("config.json"),
        LogReloadHandle::detached(crate::config::LogLevel::Info),
        Arc::new(Provisioner::new()),
        Instant::now(),
        start.port,
    );
    let registry = Arc::new(registry_of(&[]));
    let runs = |config: &Config| {
        let provision = Arc::new(process.provisioner.prepare(config, None));
        let token = CancellationToken::new();
        let state = process.state_for(config, &registry, &provision, &token, &token, None);
        state.running().openvino_dir.clone()
    };
    let edited = Config {
        openvino_dir: Some("openvino-elsewhere".into()),
        ..start.clone()
    };
    let waits = || crate::config_merge::pending(&start, &edited);
    assert!(waits().process.is_empty() && waits().server_restart_helps());
    crate::test_dirs::hold_a_library();
    assert_eq!(runs(&start), start.openvino_dir);
    assert_eq!(runs(&edited), start.openvino_dir);
    assert_eq!(waits().process.len(), 1);
    assert!(!waits().server_restart_helps());
}

fn registry_of(models: &[(&str, crate::startup::ModelState)]) -> ModelRegistry {
    let metrics = Metrics::new("0");
    let workers = models
        .iter()
        .map(|(n, state)| {
            let h = crate::worker::WorkerHandle::failed(*n, "test", metrics.model(n));
            h.state.set(state.clone());
            h
        })
        .collect();
    ModelRegistry::from_handles(workers, Some(0), Default::default())
}

#[test]
fn takeover_waits_for_the_models_then_gives_up_at_its_limit() {
    use crate::startup::ModelState::{Initializing, Ready};
    let long = Duration::from_secs(600);
    let old = registry_of(&[("a", Ready)]);
    let new = registry_of(&[("a", Initializing)]);
    let token = CancellationToken::new();

    // Bounded: a model that never loads does not hold the swap.
    wait_for_takeover(&old, &new, &token, Duration::from_millis(50));

    // Ends once the model loaded.
    let (new_a, token2) = (new.by_name("a").unwrap(), token.clone());
    std::thread::scope(|s| {
        let waiting = s.spawn(|| wait_for_takeover(&old, &new, &token2, long));
        std::thread::sleep(TAKEOVER_POLL);
        assert!(!waiting.is_finished());
        new_a.state.set(Ready);
        waiting.join().unwrap();
    });

    // Ends on a cancel (a shutdown).
    new_a.state.set(Initializing);
    std::thread::scope(|s| {
        let waiting = s.spawn(|| wait_for_takeover(&old, &new, &token, long));
        token.cancel();
        waiting.join().unwrap();
    });
    // Nothing serves in the old generation: no wait at all.
    let dead = registry_of(&[("a", crate::startup::ModelState::Failed("x".into()))]);
    wait_for_takeover(&dead, &new, &CancellationToken::new(), long);
}

/// A port in use fails the start with a typed [`BindFailed`] that names the address and
/// what holds the port (this test process, where the OS tools can see it), and `on_bound`
/// is not called.
#[test]
fn a_port_in_use_is_a_typed_bind_failure() {
    let taken = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = taken.local_addr().unwrap().port();
    let config = Config {
        bind_address: [127, 0, 0, 1].into(),
        port,
        models: vec![ModelConfig {
            name: Some("m".into()),
            path: "models/m.onnx".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let rt = build_runtime().unwrap();
    let called = Arc::new(AtomicBool::new(false));
    let flag = called.clone();
    let err = run_server_notifying(
        &rt,
        config,
        PathBuf::from("/x/cfg.json"),
        crate::cli::LogReloadHandle::detached(crate::config::LogLevel::Info),
        CancellationToken::new(),
        Box::new(move |_| flag.store(true, Ordering::SeqCst)),
    )
    .unwrap_err();
    assert!(!called.load(Ordering::SeqCst));
    let bind = err
        .downcast_ref::<BindFailed>()
        .expect("typed bind failure");
    assert_eq!((bind.address, bind.port), ([127, 0, 0, 1].into(), port));
    let msg = format!("{err:#}");
    assert!(msg.contains(&format!("binding 127.0.0.1:{port}")), "{msg}");
    assert!(msg.contains(&format!("port {port}")), "{msg}");
    assert!(msg.contains("set another `port` in /x/cfg.json"), "{msg}");
    if msg.contains("is held by") {
        assert!(
            msg.contains(&format!("PID {}", std::process::id())),
            "{msg}"
        );
    }
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
}

#[test]
fn bind_retry_gives_up_after_its_limit_and_resets_on_a_bind() {
    let t0 = Instant::now();
    let s = |n| t0 + Duration::from_secs(n);
    let mut r = BindRetry::new(BIND_GIVE_UP);
    assert_eq!(r.failing_for(t0), Duration::ZERO);
    assert!(!r.failed(s(0)));
    assert!(!r.failed(s(30)));
    assert!(!r.failed(s(59)));
    assert_eq!(r.failing_for(s(59)), Duration::from_secs(59));
    assert!(r.failed(s(60)));
    // A successful bind (e.g. a restart in between) starts a new count.
    r.bound();
    assert!(!r.failed(s(100)));
    assert!(!r.failed(s(159)));
    assert!(r.failed(s(160)));
}

#[test]
fn stop_server_is_bounded() {
    let rt = build_runtime().unwrap();
    // A server task stuck on a slow client.
    let stuck = rt.spawn(async {
        std::future::pending::<()>().await;
        Ok(())
    });
    let t = Instant::now();
    assert!(stop_server(&rt, stuck, Duration::from_millis(100)).is_ok());
    assert!(t.elapsed() < Duration::from_secs(5));
    // A task that ends in time reports its result.
    let done = rt.spawn(async { Err(anyhow::anyhow!("bind failed")) });
    let err = stop_server(&rt, done, Duration::from_secs(5)).unwrap_err();
    assert!(err.to_string().contains("bind failed"));
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
}

/// The resources watcher's wait: an event arrives as soon as it is sent; a cancel (of the
/// token or a parent) ends a wait with no event within a second, with the channel still
/// open; a disconnected channel ends it too.
#[test]
fn cancel_signal_wakes_a_channel_wait() {
    let (tx, rx) = crossbeam_channel::unbounded::<u32>();
    let parent = CancellationToken::new();
    let mut stop = CancelSignal::new(parent.child_token());
    tx.send(7).unwrap();
    assert_eq!(stop.recv(&rx), Some(7));

    let h = std::thread::spawn(move || {
        let got = stop.recv(&rx);
        (got, rx)
    });
    std::thread::sleep(Duration::from_millis(50));
    assert!(!h.is_finished(), "returned with no event and no cancel");
    let t = Instant::now();
    parent.cancel();
    while !h.is_finished() {
        assert!(
            t.elapsed() < Duration::from_secs(1),
            "the cancel did not wake the wait"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    let (got, _rx) = h.join().unwrap();
    assert_eq!(got, None);
    drop(tx);

    let (tx, rx) = crossbeam_channel::unbounded::<u32>();
    drop(tx);
    assert_eq!(CancelSignal::new(CancellationToken::new()).recv(&rx), None);
}
