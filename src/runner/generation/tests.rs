//! Tests of a generation ([`super`]): the takeover from the one before, and which settings stay as the
//! process has them. Whole generations are in `runner/runtime_tests.rs`.

use super::*;
use crate::cli::LogReloadHandle;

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
            [false; 2],
            dir.join("config.json"),
            LogReloadHandle::detached(crate::config::LogLevel::Info).into(),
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

/// N39: a second run in the same OS process (the Windows service) binds the ports anew, but the log
/// file and the runtime folders are those of the first, so a change of them still waits for a new
/// process.
#[test]
fn a_second_run_keeps_what_the_os_process_opened() {
    use crate::config_merge::pending_when;
    let dir = crate::test_dirs::TempDir::new("runner-second-run");
    let start = Config {
        download_dir: Some(dir.to_path_buf()),
        ..Config::default()
    };
    let os = OsProcess::from(LogReloadHandle::detached(crate::config::LogLevel::Info));
    let waits = |config: &Config| {
        let run = Process::new(
            config,
            [false; 2],
            dir.join("config.json"),
            os.clone(),
            Arc::new(Provisioner::new()),
            Instant::now(),
            config.port,
        );
        pending_when(&run.in_force(config, true, true), config, |_| true).process
    };
    assert_eq!(waits(&start), [""; 0]);
    let edited = Config {
        port: start.port + 100,
        log_path: Some("logs-elsewhere".into()),
        log_format: crate::config::LogFormat::Json,
        openvino_dir: Some("openvino-elsewhere".into()),
        onnxruntime_dir: Some("onnxruntime-elsewhere".into()),
        ..start.clone()
    };
    let waiting = waits(&edited);
    assert_eq!(waiting.len(), 4, "all but the port: {waiting:?}");
}

/// A library that was loaded stays for the life of the process, also when no OpenVINO core
/// came of it (too old, say): a changed `openvino_dir` then waits for a process restart.
#[test]
fn a_library_without_a_core_keeps_its_folder() {
    if !crate::test_dirs::in_own_process(
        "runner::generation::tests::a_library_without_a_core_keeps_its_folder",
    ) {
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
        [false; 2],
        dir.join("config.json"),
        LogReloadHandle::detached(crate::config::LogLevel::Info).into(),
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
