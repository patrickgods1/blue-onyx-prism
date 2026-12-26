//! Tests of the diagnostics bundle ([`super`]): what the zip holds, that no secret, frame or label
//! gets in, and a config that does not load.

use super::*;
use crate::test_dirs::TempDir;
use std::io::Read;

#[cfg(unix)]
#[test]
fn the_zip_is_a_new_private_file() {
    use std::os::unix::fs::PermissionsExt;
    let d = TempDir::new("diag");
    let other = d.join("other");
    std::fs::write(&other, "keep me").unwrap();
    let zip = d.join("d.zip");
    std::os::unix::fs::symlink(&other, &zip).unwrap();
    write_zip(&zip, b"zip").unwrap();
    assert_eq!(std::fs::read(&other).unwrap(), b"keep me");
    let m = std::fs::symlink_metadata(&zip).unwrap();
    assert!(m.is_file());
    assert_eq!(m.permissions().mode() & 0o777, 0o600);
}

/// Every entry of a zip: (name, text).
pub(crate) fn entries(bytes: &[u8]) -> Vec<(String, String)> {
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).unwrap();
    (0..z.len())
        .map(|i| {
            let mut f = z.by_index(i).unwrap();
            let mut s = String::new();
            f.read_to_string(&mut s).unwrap();
            (f.name().unwrap().to_string(), s)
        })
        .collect()
}

pub(crate) const ADMIN: &str = "admintoken-PLANTED-4f1c9e";
pub(crate) const METRICS: &str = "metricstoken-PLANTED-9b3d20";
pub(crate) const HF: &str = "hf_PLANTEDtokenvalue123456";
/// An admin token where earlier versions kept it (the data root).
pub(crate) const OLD_ADMIN: &str = "oldadmintoken-PLANTED-77aa01";
pub(crate) const SETUP: &str = "PLANTEDSETUPCODEQRST";
pub(crate) const SETUP_GROUPED: &str = "PLAN-TEDS-ETUP-CODE-QRST";
pub(crate) const PHC: &str = "$argon2id$v=19$m=19456,t=2,p=1$UExBTlRFRHNhbHRzYWx0MTI$UExBTlRFRGhhc2hoYXNoaGFzaGhhc2hoYXNoaGFzaDE";
pub(crate) const PHC_SALT: &str = "UExBTlRFRHNhbHRzYWx0MTI";
pub(crate) const PHC_HASH: &str = "UExBTlRFRGhhc2hoYXNoaGFzaGhhc2hoYXNoaGFzaDE";
pub(crate) const SESSION: &str = "5e55105e55105e55105e55105e55105e55105e55105e55105e55105e55105e55";
pub(crate) const DEVICE: &str = "dec1ced0dec1ced0dec1ced0dec1ced0dec1ced0dec1ced0dec1ced0dec1ced0";
pub(crate) const KEY_LINE: &str =
    "MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgPLANTEDkeyPLANTED";

/// Every value [`planted`] hides, for the assertions.
pub(crate) fn planted_secrets() -> Vec<&'static str> {
    vec![
        ADMIN,
        METRICS,
        HF,
        OLD_ADMIN,
        SETUP,
        SETUP_GROUPED,
        PHC,
        PHC_SALT,
        PHC_HASH,
        SESSION,
        DEVICE,
        KEY_LINE,
    ]
}

/// A data root with every secret file planted (the token files, an old admin token, the
/// auth folder's accounts, sessions, devices, setup code and HTTPS key), a log dir with two
/// days of logs (one line of today's quoting each secret), a frame and a label file in a
/// dataset folder, and a config file naming it all.
pub(crate) fn planted(dir: &Path) -> (Config, PathBuf) {
    let config = Config {
        download_dir: Some(dir.to_path_buf()),
        log_path: Some(dir.join("logs")),
        ..Default::default()
    };
    let auth = crate::private_dir::ensure(dir).unwrap();
    std::fs::write(crate::admin_token::path(&config), format!("{ADMIN}\n")).unwrap();
    std::fs::write(crate::admin_token::old_path(&config), OLD_ADMIN).unwrap();
    std::fs::write(
        crate::admin_token::metrics_path(&config),
        format!("{METRICS}\n"),
    )
    .unwrap();
    std::fs::write(auth.join("setup-code"), format!("{SETUP}\n")).unwrap();
    std::fs::write(
        auth.join("users.json"),
        serde_json::json!({"format": 1, "users": [{"name": "alice", "hash": PHC,
            "created": 1, "password_changed": 1, "generation": 1}]})
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        auth.join("sessions.json"),
        serde_json::json!({"format": 1, "sessions": {SESSION: {"user": "alice"}}}).to_string(),
    )
    .unwrap();
    std::fs::write(
        auth.join("devices.json"),
        serde_json::json!({"format": 1, "devices": [{"id": DEVICE, "user": "alice"}]}).to_string(),
    )
    .unwrap();
    let tls = crate::private_dir::ensure_child(&auth, "tls").unwrap();
    std::fs::write(
        tls.join("key.pem"),
        format!("-----BEGIN PRIVATE KEY-----\n{KEY_LINE}\nAB==\n-----END PRIVATE KEY-----\n"),
    )
    .unwrap();
    let hf = crate::resources::hf_token::saved_token_path(dir);
    std::fs::create_dir_all(hf.parent().unwrap()).unwrap();
    std::fs::write(&hf, HF).unwrap();
    let logs = dir.join("logs");
    std::fs::create_dir_all(&logs).unwrap();
    std::fs::write(
        logs.join("blue_onyx_prism.log.2026-11-06"),
        "old day line\n",
    )
    .unwrap();
    std::fs::write(
        logs.join("blue_onyx_prism.log.2026-11-07"),
        format!(
            "INFO camera FrontDoor\nWARN leaked {ADMIN} and {HF}\nWARN more {}\n",
            planted_secrets().join(" ")
        ),
    )
    .unwrap();
    std::fs::write(logs.join("other.txt"), "not a log").unwrap();
    let ds = dir.join("dataset").join("day").join("FrontDoor");
    std::fs::create_dir_all(&ds).unwrap();
    std::fs::write(ds.join("frame.jpg"), b"JPEGFRAMEBYTES").unwrap();
    std::fs::write(ds.join("frame.labels.json"), "{\"LABELFILE\":1}").unwrap();
    let path = dir.join("cfg.json");
    config.save(&path).unwrap();
    (config, path)
}

#[test]
fn the_bundle_never_holds_the_tokens_frames_or_labels() {
    let dir = TempDir::new("diag");
    let (config, path) = planted(&dir);
    let live = Live {
        metrics: Some(format!("bop_up 1\n# {ADMIN}\n")),
        recent_logs: Some(format!("INFO x {HF}\n")),
        ..Default::default()
    };
    let bytes = build(&config, &path, live).unwrap();
    let all = entries(&bytes);
    let names: Vec<&str> = all.iter().map(|(n, _)| n.as_str()).collect();
    for want in [
        "README.txt",
        "system.json",
        "devices.json",
        "resources.json",
        "config.json",
        "config-file.json",
        "logs/blue_onyx_prism.log.2026-11-07",
        "logs/blue_onyx_prism.log.2026-11-06",
        "logs/recent.txt",
        "metrics.txt",
    ] {
        assert!(names.contains(&want), "{want} missing from {names:?}");
    }
    assert!(!names.iter().any(|n| n.contains("other.txt")), "{names:?}");
    let mut hidden = planted_secrets();
    hidden.extend(["JPEGFRAMEBYTES", "LABELFILE"]);
    for (name, text) in &all {
        for secret in &hidden {
            assert!(!text.contains(secret), "{name} holds {secret}");
        }
    }
    // The raw zip bytes too (names, comments).
    let raw = String::from_utf8_lossy(&bytes);
    for secret in planted_secrets() {
        assert!(!raw.contains(secret), "{secret}");
    }
    // No part is one of the auth folder's files.
    assert!(
        !names.iter().any(|n| [
            "users",
            "sessions",
            "setup-code",
            "key.pem",
            "admin-token",
            "metrics-token"
        ]
        .iter()
        .any(|f| n.contains(f))),
        "{names:?}"
    );
    let log = &all
        .iter()
        .find(|(n, _)| n == "logs/blue_onyx_prism.log.2026-11-07")
        .unwrap()
        .1;
    assert!(log.contains("camera FrontDoor"), "camera names stay");
    assert!(log.contains(&format!("leaked {REDACTED} and {REDACTED}")));
    let system: serde_json::Value =
        serde_json::from_str(&all.iter().find(|(n, _)| n == "system.json").unwrap().1).unwrap();
    assert_eq!(system["version"], crate::VERSION);
    assert_eq!(system["longVersion"], crate::long_version());
}

#[test]
fn log_tail_keeps_the_newest_bytes_from_a_line_start() {
    let dir = TempDir::new("diag");
    let d = &dir;
    std::fs::write(d.join("blue_onyx_prism.log.2026-11-05"), "aaaa\n").unwrap();
    std::fs::write(d.join("blue_onyx_prism.log.2026-11-06"), "b1\nb2\nb3\n").unwrap();
    std::fs::write(d.join("blue_onyx_prism.log.2026-11-07"), "c1\nc2\n").unwrap();
    let (all, problems) = log_tail(d, 1000);
    assert_eq!(problems, Vec::<String>::new());
    let names: Vec<&str> = all.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        [
            "blue_onyx_prism.log.2026-11-07",
            "blue_onyx_prism.log.2026-11-06",
            "blue_onyx_prism.log.2026-11-05"
        ]
    );
    // 6 bytes of today, then 4 of yesterday's 9: cut to the line after the cut.
    let (some, _) = log_tail(d, 10);
    assert_eq!(
        some,
        vec![
            (
                "blue_onyx_prism.log.2026-11-07".to_string(),
                "c1\nc2\n".to_string()
            ),
            (
                "blue_onyx_prism.log.2026-11-06".to_string(),
                "b3\n".to_string()
            ),
        ]
    );
    assert_eq!(log_tail(&d.join("missing"), 10), (Vec::new(), Vec::new()));
}

#[test]
fn scrub_replaces_every_occurrence() {
    let s = vec!["secretvalue1".to_string()];
    assert_eq!(
        scrub("a secretvalue1 b secretvalue1", &s),
        format!("a {REDACTED} b {REDACTED}")
    );
    assert_eq!(scrub("nothing", &[]), "nothing");
}

#[test]
fn benchmark_summary_drops_per_image_data() {
    let dir = TempDir::new("diag");
    let path = dir.join("cfg.json");
    assert!(benchmark_summary(&path).unwrap().is_none());
    std::fs::write(
        crate::benchmark::results_path(&path),
        serde_json::json!({
            "version": "1",
            "timestamp": "t",
            "models": [{
                "model": "m",
                "recommended": "ort:cpu",
                "recommendation": "use ort:cpu; P/R at the best confidence threshold 0.28 (F1): P -",
                "devices": [{"device": "ort:cpu", "label": "CPU", "error": "boom"}],
            }],
        })
        .to_string(),
    )
    .unwrap();
    let s = benchmark_summary(&path).unwrap().unwrap();
    assert_eq!(s["models"][0]["recommended"], "ort:cpu");
    // Without the threshold sentence of versions before 0.3.1.
    assert_eq!(s["models"][0]["recommendation"], "use ort:cpu");
    assert_eq!(s["models"][0]["devices"][0]["error"], "boom");
    assert!(s["models"][0]["devices"][0]["totalP50Ms"].is_null());
}

/// The labels a benchmark of Your cameras scored against (`benchmark-gt.json`, beside
/// `benchmark.json`) never reach the bundle: no part is the file, and no part holds a label
/// of it, also with results that score that set.
#[test]
fn the_cameras_ground_truth_stays_out() {
    let dir = TempDir::new("diag");
    let cfg = dir.join("cfg.json");
    let config = Config {
        download_dir: Some(dir.to_path_buf()),
        ..Default::default()
    };
    let marker = "zebra-label-7f3a";
    let results = crate::benchmark::results_path(&cfg);
    std::fs::write(
        &results,
        serde_json::json!({
            "version": "1",
            "models": [{"model": "m", "datasets": ["cameras"], "recommended": null}],
            "image_sets": [{
                "id": "cameras", "kind": "dir", "ground_truth": {"kind": "manifest"},
                "images": [{"file": "day.cam.2026-11-01.20261101T000000000Z_a.jpg",
                            "width": 10, "height": 10}],
            }],
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        crate::benchmark::cameras::snapshot::path_beside(&results),
        serde_json::json!({
            "version": 1, "set": "cameras", "dir": "/x", "created": "t",
            "frames": [{"file": "day.cam.2026-11-01.20261101T000000000Z_a.jpg",
                        "frame": "day/cam/2026-11-01/20261101T000000000Z_a.jpg",
                        "width": 10, "height": 10, "revision": "r",
                        "boxes": [{"label": marker, "bbox": [1.0, 1.0, 5.0, 5.0]}]}],
        })
        .to_string(),
    )
    .unwrap();
    // The results load with the snapshot's labels (what the summary is made from).
    let loaded = crate::benchmark::BenchmarkResults::load(&results)
        .unwrap()
        .unwrap();
    assert_eq!(
        loaded.image_sets[0].images[0].objects.as_ref().unwrap()[0].label,
        marker
    );
    let bytes = build(&config, &cfg, Live::default()).unwrap();
    let all = entries(&bytes);
    assert!(all.iter().any(|(n, _)| n == "benchmark-summary.json"));
    for (name, text) in &all {
        assert!(!name.contains("benchmark-gt"), "{name}");
        assert!(!text.contains(marker), "{name} holds a label");
    }
}

/// The CLI path writes a zip with a dated name into `--out`, for a config whose file does
/// not exist (problems.txt says so).
#[test]
fn command_writes_the_zip_into_out() {
    let dir = TempDir::new("diag");
    let out = dir.join("out");
    let cfg = dir.join("missing.json");
    let written = command(&cfg, Some(&out)).unwrap();
    let path = written.path;
    // The person reads them without opening the zip.
    let notes = written.notes.join("\n");
    assert!(notes.contains("there is no config file"), "{notes}");
    assert_eq!(path.parent(), Some(out.as_path()));
    let name = path.file_name().unwrap().to_string_lossy().to_string();
    assert!(name.starts_with("blue-onyx-prism-diagnostics-") && name.ends_with(".zip"));
    let all = entries(&std::fs::read(&path).unwrap());
    let problems = &all.iter().find(|(n, _)| n == "problems.txt").unwrap().1;
    assert!(problems.contains("there is no config file"), "{problems}");
}

/// QA-078: a config that parses but fails validation still names the service's log folder
/// and data root: the bundle has its logs, scrubs its tokens and says which config it used.
#[test]
fn an_invalid_config_still_gives_its_logs_and_scrubs_its_secrets() {
    let dir = TempDir::new("diag");
    let (_, path) = planted(&dir);
    let mut v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    v["worker_queue_size"] = serde_json::json!(1_000_000_000u64);
    std::fs::write(&path, v.to_string()).unwrap();
    assert!(
        Config::load(&path).is_err(),
        "the planted value is out of range"
    );
    let out = dir.join("out");
    let zip = command(&path, Some(&out)).unwrap().path;
    let bytes = std::fs::read(&zip).unwrap();
    let all = entries(&bytes);
    let names: Vec<&str> = all.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        names.contains(&"logs/blue_onyx_prism.log.2026-11-07"),
        "{names:?}"
    );
    let mut hidden = planted_secrets();
    hidden.extend(["JPEGFRAMEBYTES", "LABELFILE"]);
    for (name, text) in &all {
        for secret in &hidden {
            assert!(!text.contains(secret), "{name} holds {secret}");
        }
    }
    let problems = &all.iter().find(|(n, _)| n == "problems.txt").unwrap().1;
    assert!(problems.contains("worker_queue_size"), "{problems}");
    assert!(problems.contains("unchecked"), "{problems}");
}

/// Without the API token or the certificate the service is not asked, and the bundle says why (its
/// other parts are still built); nothing is sent over plain HTTP. With both, a service that does not
/// answer is named with its address.
#[tokio::test]
async fn the_command_says_why_it_has_not_the_zip_of_the_service() {
    let d = TempDir::new("diag");
    let config = Config {
        download_dir: Some(d.to_path_buf()),
        ..Default::default()
    };
    let note = ask_service(&config).await.unwrap_err();
    assert!(
        note.contains("not asked") && note.contains("API token"),
        "{note}"
    );
    // With the token but no certificate yet: the certificate is named.
    crate::admin_token::for_command(&config, false).unwrap();
    let answer = ask_service(&config).await;
    let note = answer.clone().unwrap_err();
    assert!(note.contains("HTTPS certificate"), "{note}");
    let bytes = command_bundle(&config, &d.join("cfg.json"), answer, Vec::new()).unwrap();
    let problems = part(&bytes, "problems.txt");
    assert!(problems.contains("HTTPS certificate"), "{problems}");
    // With both, the service is asked at the address it binds. This one is a multicast address: no
    // machine has it, and TCP does not connect to it.
    crate::tls::fingerprint_report(&config).unwrap();
    let bound = Config {
        bind_address: [224, 0, 0, 1].into(),
        https_port: 1,
        ..config.clone()
    };
    let note = ask_service(&bound).await.unwrap_err();
    assert!(note.contains("answered on https://224.0.0.1:1 "), "{note}");
}

/// "Start it" is said only where nothing listens: not of a service that does not answer in time, nor of
/// one with another certificate. The cause is in the text.
#[tokio::test]
async fn an_unanswered_question_names_its_cause() {
    let (own, other) = (TempDir::new("diag-own"), TempDir::new("diag-other"));
    let of = |d: &TempDir| Config {
        download_dir: Some(d.to_path_buf()),
        ..Default::default()
    };
    let (own, other) = (of(&own), of(&other));
    for c in [&own, &other] {
        crate::tls::fingerprint_report(c).unwrap();
    }
    let ask = async |addr: std::net::SocketAddr, limit: std::time::Duration| {
        let client = crate::tls::pinned_client(&crate::tls::cert_path(&own)).unwrap();
        let client = client.timeout(limit).build().unwrap();
        let base = format!("https://{addr}");
        let e = client.get(format!("{base}/")).send().await.unwrap_err();
        no_answer(&base, e)
    };
    let long = std::time::Duration::from_secs(60);
    let here = std::net::SocketAddr::from(([127, 0, 0, 1], 0));

    // Nothing is accepted from this one: the connection stands and the handshake never comes.
    let silent = std::net::TcpListener::bind(here).unwrap();
    let addr = silent.local_addr().unwrap();
    let note = ask(addr, std::time::Duration::from_millis(300)).await;
    assert!(
        note.contains("in time (") && !note.contains("start it"),
        "{note}"
    );
    drop(silent);
    let note = ask(addr, long).await;
    assert!(note.contains("start it"), "{note}");

    // A service with the certificate of another data folder.
    let resolver = crate::tls::Resolver::new(crate::tls::Source::of(&other), addr.ip()).unwrap();
    let acceptor = tokio_rustls::TlsAcceptor::from(crate::tls::server_config(&resolver).unwrap());
    let listener = tokio::net::TcpListener::bind(here).await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        acceptor.accept(stream).await.is_err()
    });
    let note = ask(addr, long).await;
    assert!(note.contains("does not have the certificate"), "{note}");
    assert!(note.contains("invalid peer certificate"), "{note}");
    assert!(!note.contains("start it"), "{note}");
    assert!(server.await.unwrap(), "the handshake was refused");
}

/// The text of the entry `name`.
fn part(bytes: &[u8], name: &str) -> String {
    let all = entries(bytes);
    let found = all.into_iter().find(|(n, _)| n == name);
    found.unwrap_or_else(|| panic!("no {name}")).1
}

/// N71, C8: an answer that is no zip is a reason of its own, and nothing then says that no service
/// answered.
#[test]
fn an_answer_that_is_no_zip_is_said() {
    use reqwest::StatusCode;
    let d = TempDir::new("diag");
    let (config, path) = planted(&d);
    let base = "https://127.0.0.1:1";
    for (status, body, want) in [
        (StatusCode::UNAUTHORIZED, "{}", "HTTP 401"),
        (StatusCode::OK, "<html>", "is no zip"),
    ] {
        let answer = zip_of_answer(base, status, body.into());
        assert!(answer.as_ref().unwrap_err().contains(want), "{answer:?}");
        let bytes = command_bundle(&config, &path, answer, Vec::new()).unwrap();
        for (name, text) in entries(&bytes) {
            assert!(!text.contains("no running service"), "{name}: {text}");
            assert!(!text.contains("no service answered"), "{name}: {text}");
        }
        assert!(part(&bytes, "problems.txt").contains(want));
    }
}

/// N71: the service's zip is saved as it is; what the command has to say about its config file goes in
/// beside it, scrubbed.
#[test]
fn the_zip_of_the_service_is_kept() {
    let d = TempDir::new("diag");
    let (config, path) = planted(&d);
    let live = Live {
        recent_logs: Some("INFO only the service has this\n".into()),
        notes: vec!["from the service".into()],
        ..Default::default()
    };
    let own = build(&config, &path, live).unwrap();
    let answer = || zip_of_answer("https://127.0.0.1:1", reqwest::StatusCode::OK, own.clone());
    let same = command_bundle(&config, &path, answer(), Vec::new()).unwrap();
    assert_eq!(same, own);
    let notes = vec![format!("config: a bad value, {ADMIN}")];
    let bytes = command_bundle(&config, &path, answer(), notes).unwrap();
    assert!(part(&bytes, "logs/recent.txt").contains("only the service has this"));
    assert!(part(&bytes, "problems.txt").contains("from the service"));
    assert_eq!(
        part(&bytes, "problems-command.txt"),
        format!("config: a bad value, {REDACTED}\n")
    );
    assert_eq!(entries(&bytes).len(), entries(&own).len() + 1);
}

/// N71: "the recent log is included" only when it is; else where the log is.
#[test]
fn a_zip_without_a_log_says_where_the_log_is() {
    let d = TempDir::new("diag");
    let config = Config {
        download_dir: Some(d.to_path_buf()),
        ..Default::default()
    };
    let problems = |recent: Option<&str>| {
        let live = Live {
            recent_logs: recent.map(str::to_string),
            ..Default::default()
        };
        part(
            &build(&config, &d.join("c.json"), live).unwrap(),
            "problems.txt",
        )
    };
    assert!(problems(Some("INFO x\n")).contains("recent log is included"));
    let without = problems(None);
    assert!(!without.contains("is included"), "{without}");
    assert!(without.contains("the log is not in this zip"), "{without}");

    assert!(log_place("linux", false).contains("journalctl -u blue-onyx-prism"));
    assert!(log_place("linux", true).contains("docker logs blue-onyx-prism"));
    assert!(!log_place("windows", false).contains("journalctl"));
}

/// C4: a log folder that cannot be read is not an empty one.
#[test]
fn logs_that_cannot_be_read_are_not_called_missing() {
    let d = TempDir::new("diag");
    let file = d.join("logs");
    std::fs::write(&file, "a file in the folder's place").unwrap();
    let config = Config {
        download_dir: Some(d.to_path_buf()),
        log_path: Some(file.clone()),
        ..Default::default()
    };
    let bytes = build(&config, &d.join("c.json"), Live::default()).unwrap();
    let problems = part(&bytes, "problems.txt");
    assert!(!problems.contains("no log files"), "{problems}");
    let want = format!("logs: {} cannot be read: ", file.display());
    assert!(problems.contains(&want), "{problems}");
}

/// C4: nor is a log file this account may not open.
#[cfg(unix)]
#[test]
fn a_closed_log_file_is_named() {
    use std::os::unix::fs::PermissionsExt;
    let d = TempDir::new("diag");
    let closed = d.join("blue_onyx_prism.log.2026-11-07");
    std::fs::write(&closed, "x\n").unwrap();
    std::fs::write(d.join("blue_onyx_prism.log.2026-11-06"), "y\n").unwrap();
    std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&closed).is_ok() {
        return; // root may
    }
    let (logs, problems) = log_tail(&d, 1000);
    assert_eq!(logs.len(), 1);
    assert!(
        problems[0].contains("log.2026-11-07 cannot be read"),
        "{problems:?}"
    );
}
