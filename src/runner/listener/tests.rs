//! Tests of the run's listener ([`super`]): the watchdog's address, a port in use, the bind retries
//! and the bounded stop of the server.

use super::super::{RUNTIME_SHUTDOWN_GRACE, build_runtime, run_server_notifying};
use super::*;
use crate::config::ModelConfig;
use crate::sync::LockExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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

/// A port in use fails the start with a typed [`BindFailed`] that names the address and
/// what holds the port (this test process, where the OS tools can see it), and `on_bound`
/// is not called.
#[test]
fn a_port_in_use_is_a_typed_bind_failure() {
    // The run sets the zone of its config.
    let _zone = crate::clock::TEST_LOCK.lock_recover();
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
