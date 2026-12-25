//! Tests of the native file dialog ([`super`]): its commands per system, the output, timeouts, the
//! remembered paths and who may open it.

use super::*;

const HOSTILE: &str = "\"; rm -rf / #";
const KINDS: [PickKind; 4] = [
    PickKind::Video,
    PickKind::Folder,
    PickKind::Model,
    PickKind::Classes,
];

fn all_commands(start: Option<&str>) -> Vec<PickCommand> {
    let mut v = Vec::new();
    for k in KINDS {
        v.push(macos_command(k, start, None));
        v.push(macos_command(k, start, Some(501)));
        v.push(windows_command(k, start, "powershell.exe"));
        v.push(zenity_command(k, start, "/usr/bin/zenity"));
        v.push(kdialog_command(k, start, "/usr/bin/kdialog"));
    }
    v
}

/// Only the PowerShell dialog drops `PSModulePath`; every command keeps its own variables.
#[test]
fn the_windows_dialog_runs_without_an_inherited_module_path() {
    for c in all_commands(Some("/tmp")) {
        let p = process(&c);
        assert_eq!(
            crate::system_info::tests::removes_ps_module_path(&p),
            c.tool == Tool::PowerShell,
            "{c:?}"
        );
        for (k, v) in &c.env {
            assert!(
                p.get_envs()
                    .any(|(pk, pv)| pk == k.as_str() && pv == Some(std::ffi::OsStr::new(v))),
                "{k} in {c:?}"
            );
        }
        assert_eq!(p.get_program(), c.program.as_str());
    }
}

#[test]
fn hostile_start_is_only_ever_its_own_argument() {
    let hostile = format!("/tmp/{HOSTILE}");
    for c in all_commands(Some(&hostile)) {
        let script_like: Vec<&String> = c
            .args
            .iter()
            .chain(c.env.iter().map(|(_, v)| v))
            .filter(|a| a.contains(HOSTILE))
            .collect();
        assert_eq!(script_like.len(), 1, "{c:?}");
        let only = script_like.first().unwrap();
        // The path itself (zenity adds the folder's trailing separator).
        assert!(
            **only == hostile || **only == format!("{hostile}/"),
            "{c:?}"
        );
        assert!(!c.program.contains(HOSTILE));
    }
    // Scripts are fixed text.
    assert!(!MAC_SCRIPT.contains(HOSTILE));
    assert!(!WINDOWS_SCRIPT.join("\n").contains('"'));
}

#[test]
fn option_like_start_is_dropped() {
    for c in all_commands(Some("--help")) {
        assert!(!c.args.iter().any(|a| a.contains("--help")), "{c:?}");
        assert!(!c.env.iter().any(|(_, v)| v.contains("--help")), "{c:?}");
    }
}

#[test]
fn macos_argv() {
    let c = macos_command(PickKind::Model, Some("/Users/a/models"), None);
    assert_eq!(c.program, "/usr/bin/osascript");
    assert_eq!(c.args[0], "-e");
    assert_eq!(c.args[1], MAC_SCRIPT);
    assert_eq!(
        &c.args[2..],
        [
            "model",
            PickKind::Model.prompt(),
            "/Users/a/models",
            "onnx",
            "xml"
        ]
    );
    let c = macos_command(PickKind::Folder, None, Some(501));
    assert_eq!(c.program, "/bin/launchctl");
    assert_eq!(
        &c.args[..8],
        [
            "asuser",
            "501",
            "/usr/bin/sudo",
            "-n",
            "-u",
            "#501",
            "--",
            "/usr/bin/osascript"
        ]
    );
    assert_eq!(&c.args[10..], ["folder", PickKind::Folder.prompt(), ""]);
    let c = macos_command(PickKind::Video, None, None);
    assert_eq!(&c.args[5..], crate::training::import::source::VIDEO_EXTS);
}

#[test]
fn windows_argv_and_env() {
    let c = windows_command(PickKind::Classes, Some(r"C:\data"), "ps.exe");
    assert_eq!(c.program, "ps.exe");
    assert_eq!(
        &c.args[..4],
        ["-NoProfile", "-NonInteractive", "-STA", "-Command"]
    );
    assert_eq!(c.args.len(), 5);
    let env = |k: &str| c.env.iter().find(|(n, _)| n == k).map(|(_, v)| v.as_str());
    assert_eq!(env("BOP_PICK_KIND"), Some("classes"));
    assert_eq!(env("BOP_PICK_START"), Some(r"C:\data"));
    assert_eq!(
        env("BOP_PICK_FILTER"),
        Some("Classes YAML (*.yaml;*.yml)|*.yaml;*.yml|All files (*.*)|*.*")
    );
    let c = windows_command(PickKind::Folder, None, "ps.exe");
    assert!(!c.env.iter().any(|(k, _)| k == "BOP_PICK_FILTER"));
    assert!(c.args[4].contains("FolderBrowserDialog"));
    assert!(c.args[4].contains("TopMost"));
}

#[test]
fn zenity_and_kdialog_argv() {
    let c = zenity_command(PickKind::Folder, Some("/srv"), "z");
    assert_eq!(
        c.args,
        [
            "--file-selection",
            "--title",
            "Choose a folder",
            "--directory",
            "--filename",
            "/srv/"
        ]
    );
    let c = zenity_command(PickKind::Model, None, "z");
    assert_eq!(
        c.args[3..5],
        ["--file-filter", "Model files | *.onnx *.ONNX *.xml *.XML"]
    );
    let c = kdialog_command(PickKind::Classes, None, "k");
    assert_eq!(
        c.args,
        [
            "--title",
            PickKind::Classes.prompt(),
            "--getopenfilename",
            ".",
            "Classes YAML (*.yaml *.YAML *.yml *.YML)"
        ]
    );
    let c = kdialog_command(PickKind::Folder, Some("/srv"), "k");
    assert_eq!(&c.args[2..], ["--getexistingdirectory", "/srv"]);
}

#[test]
fn output_parsing() {
    use Outcome::*;
    let p = |t, c, o: &str, e: &str| parse_output(t, c, o.as_bytes(), e.as_bytes());
    assert_eq!(
        p(Tool::Osascript, Some(0), "/Users/a/clip.mp4\n", ""),
        Picked("/Users/a/clip.mp4".into())
    );
    assert_eq!(
        p(Tool::Osascript, Some(0), "/Users/a/Clips/\n", ""),
        Picked("/Users/a/Clips".into())
    );
    assert_eq!(p(Tool::Osascript, Some(0), "/\n", ""), Picked("/".into()));
    assert_eq!(p(Tool::Osascript, Some(0), "\n", ""), Cancelled);
    assert_eq!(
        p(
            Tool::Osascript,
            Some(1),
            "",
            "execution error: User canceled. (-128)"
        ),
        Cancelled
    );
    assert!(matches!(
        p(Tool::Osascript, Some(1), "", "No user interaction allowed. (-1713)"),
        Failed(m) if m.contains("-1713")
    ));
    assert_eq!(
        p(
            Tool::PowerShell,
            Some(0),
            "\u{feff}C:\\Clips\\é.mp4\r\n",
            ""
        ),
        Picked("C:\\Clips\\é.mp4".into())
    );
    assert_eq!(p(Tool::PowerShell, Some(0), "", ""), Cancelled);
    assert!(matches!(p(Tool::PowerShell, Some(1), "", ""), Failed(_)));
    assert_eq!(p(Tool::Zenity, Some(1), "", "Gtk-WARNING"), Cancelled);
    assert_eq!(p(Tool::Kdialog, Some(1), "", ""), Cancelled);
    assert!(matches!(p(Tool::Zenity, Some(255), "", ""), Failed(_)));
    assert!(matches!(p(Tool::Zenity, None, "", ""), Failed(_)));
    // A path with spaces and a trailing space keeps them (only line ends are trimmed).
    assert_eq!(
        p(Tool::Zenity, Some(0), "/a b/c \n", ""),
        Picked("/a b/c ".into())
    );
}

#[test]
fn platform_decisions() {
    assert_eq!(
        mac_decision(Some(501), Some(501), true),
        Ok(Launcher::Mac { as_user: None })
    );
    assert_eq!(
        mac_decision(Some(0), Some(501), true),
        Ok(Launcher::Mac { as_user: Some(501) })
    );
    assert!(
        mac_decision(Some(0), Some(0), true)
            .unwrap_err()
            .contains("login window")
    );
    assert!(mac_decision(Some(502), Some(501), true).is_err());
    assert!(mac_decision(Some(501), Some(501), false).is_err());
    assert!(mac_decision(None, Some(501), true).is_err());
    assert!(
        windows_decision(None, "p".into())
            .unwrap_err()
            .contains("Windows service")
    );
    assert!(windows_decision(Some(""), "p".into()).is_err());
    assert_eq!(
        windows_decision(Some("Console"), "p".into()),
        Ok(Launcher::Windows {
            powershell: "p".into()
        })
    );
    assert!(unix_decision(false, Some("z".into()), None).is_err());
    assert_eq!(
        unix_decision(true, Some("z".into()), Some("k".into())),
        Ok(Launcher::Zenity("z".into()))
    );
    assert_eq!(
        unix_decision(true, None, Some("k".into())),
        Ok(Launcher::Kdialog("k".into()))
    );
    assert!(
        unix_decision(true, None, None)
            .unwrap_err()
            .contains("zenity")
    );
}

#[test]
fn find_in_path_and_start_folder() {
    let dir = std::env::temp_dir().join(format!("bo_pick_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("tool"), b"").unwrap();
    let pv = std::env::join_paths([dir.join("nope"), dir.clone()]).unwrap();
    assert!(find_in_path("tool", Some(&pv)).is_some());
    assert!(find_in_path("other", Some(&pv)).is_none());
    assert!(find_in_path("tool", None).is_none());

    let cfg = crate::config::Config {
        download_dir: Some(dir.clone()),
        ..Default::default()
    };
    let canon = |p: PathBuf| strip_verbatim(&p.canonicalize().unwrap().to_string_lossy());
    assert_eq!(
        start_folder(&cfg, Some("sub")),
        Some(canon(dir.join("sub")))
    );
    // A file or a missing path starts in the nearest existing folder.
    assert_eq!(start_folder(&cfg, Some("tool")), Some(canon(dir.clone())));
    assert_eq!(
        start_folder(&cfg, Some("\"sub/missing/x.onnx\"")),
        Some(canon(dir.join("sub")))
    );
    assert_eq!(start_folder(&cfg, Some("  ")), None);
    assert_eq!(start_folder(&cfg, None), None);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn picked_paths_cover_children_until_expiry() {
    let mut picks = PickedPaths::new();
    let t0 = Instant::now();
    let base = std::env::temp_dir().join("bop-pick-cover");
    let other = base.join("Volume");
    assert!(!picks.covers_at(&other, t0), "nothing picked yet");
    picks.record_at(&other, &other, t0);
    assert!(picks.covers_at(&other, t0));
    assert!(picks.covers_at(&other.join("clips/a.mp4"), t0), "a child");
    assert!(!picks.covers_at(&base, t0), "the parent");
    assert!(
        !picks.covers_at(&base.join("Volume2"), t0),
        "a sibling sharing a prefix"
    );
    let late = t0 + PICK_TTL - Duration::from_secs(1);
    assert!(picks.covers_at(&other.join("x"), late));
    assert!(!picks.covers_at(&other, t0 + PICK_TTL), "expired");
    assert_eq!(picks.len(), 0, "pruned on lookup");
}

#[test]
fn picked_paths_match_the_dialog_spelling_and_refresh() {
    let mut picks = PickedPaths::new();
    let t0 = Instant::now();
    let dialog = std::env::temp_dir().join("bop-pick-link");
    let canon = std::env::temp_dir().join("bop-pick-real");
    picks.record_at(&dialog, &canon, t0);
    assert!(picks.covers_at(&dialog.join("m.onnx"), t0));
    assert!(picks.covers_at(&canon.join("m.onnx"), t0));
    // Picked again later: one entry, its clock restarted.
    let t1 = t0 + Duration::from_secs(1800);
    picks.record_at(&dialog, &canon, t1);
    assert_eq!(picks.len(), 1);
    assert!(picks.covers_at(&canon, t0 + PICK_TTL + Duration::from_secs(1)));
}

#[test]
fn picked_paths_evict_the_oldest_past_the_cap() {
    let mut picks = PickedPaths::new();
    let t0 = Instant::now();
    let dir = |i: usize| std::env::temp_dir().join(format!("bop-pick-cap-{i}"));
    for i in 0..=PICK_CAP {
        let d = dir(i);
        picks.record_at(&d, &d, t0 + Duration::from_millis(i as u64));
    }
    assert_eq!(picks.len(), PICK_CAP);
    let now = t0 + Duration::from_secs(1);
    assert!(!picks.covers_at(&dir(0), now), "the oldest was dropped");
    assert!(picks.covers_at(&dir(1), now));
    assert!(picks.covers_at(&dir(PICK_CAP), now));
    // Insert prunes the expired first, so a late pick never evicts a live one.
    let late = t0 + PICK_TTL + Duration::from_secs(5);
    picks.record_at(&dir(999), &dir(999), late);
    assert_eq!(picks.len(), 1);
}

#[cfg(windows)]
#[test]
fn picked_paths_ignore_the_verbatim_prefix() {
    let mut picks = PickedPaths::new();
    let t0 = Instant::now();
    picks.record_at(
        Path::new(r"\\nas\clips"),
        Path::new(r"\\?\UNC\nas\clips"),
        t0,
    );
    picks.record_at(Path::new(r"E:\footage"), Path::new(r"\\?\E:\footage"), t0);
    assert!(picks.covers_at(Path::new(r"\\nas\clips\a.mp4"), t0));
    assert!(picks.covers_at(Path::new(r"\\?\UNC\nas\clips\a"), t0));
    assert!(picks.covers_at(Path::new(r"\\?\E:\footage\x"), t0));
    assert!(picks.covers_at(Path::new(r"E:\footage\x"), t0));
    assert!(!picks.covers_at(Path::new(r"E:\footage2"), t0));
}

#[test]
fn record_pick_needs_an_existing_absolute_path() {
    let dir = std::env::temp_dir().join(format!("bo_pick_rec_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    assert!(!picked_covers(&dir));
    record_pick(&dir.join("missing").to_string_lossy());
    record_pick("relative/dir");
    assert!(!picked_covers(&dir.join("missing")));
    record_pick(&dir.to_string_lossy());
    assert!(picked_covers(&dir.join("child")));
    assert!(picked_covers(&dir.canonicalize().unwrap().join("child")));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn run_reads_output_and_stops_on_timeout_or_abandon() {
    let sh = |script: &str| PickCommand {
        tool: Tool::Zenity,
        program: "/bin/sh".into(),
        args: vec!["-c".into(), script.into(), "sh".into(), "/x y/é".into()],
        env: vec![("BOP_T".into(), "v".into())],
    };
    let never = AtomicBool::new(false);
    let out = run(
        &sh("printf '%s|%s\\n' \"$1\" \"$BOP_T\""),
        Duration::from_secs(10),
        &never,
        None,
    )
    .unwrap();
    assert_eq!(out.ended, Ended::Exited);
    assert_eq!(
        parse_output(Tool::Zenity, out.code, &out.stdout, &out.stderr),
        Outcome::Picked("/x y/é|v".into())
    );
    let t = Instant::now();
    let out = run(&sh("sleep 30"), Duration::from_millis(300), &never, None).unwrap();
    assert_eq!(out.ended, Ended::TimedOut);
    assert!(t.elapsed() < Duration::from_secs(10));
    let gone = AtomicBool::new(true);
    let out = run(&sh("sleep 30"), Duration::from_secs(60), &gone, None).unwrap();
    assert_eq!(out.ended, Ended::Abandoned);
}

/// RA server-handlers-4: a dialog is listed in the data root's child registry while it is
/// open (the next start ends one a crash left behind) and forgotten once it is reaped.
#[cfg(unix)]
#[test]
fn an_open_dialog_is_recorded_until_it_is_reaped() {
    let root = std::env::temp_dir().join(format!("bop-pick-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let reg = crate::children::Registry::new(&root);
    let cmd = PickCommand {
        tool: Tool::Zenity,
        program: "/bin/sh".into(),
        args: vec!["-c".into(), "sleep 30".into()],
        env: vec![],
    };
    let stop = Arc::new(AtomicBool::new(false));
    let worker = {
        let (stop, root) = (stop.clone(), root.clone());
        std::thread::spawn(move || run(&cmd, Duration::from_secs(60), &stop, Some(&root)))
    };
    let until = Instant::now() + Duration::from_secs(20);
    let entry = loop {
        if let Some(e) = reg.entries().unwrap().into_iter().next() {
            break e;
        }
        assert!(Instant::now() < until, "the dialog was never recorded");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(entry.kind, "file-dialog");
    assert_eq!(entry.owner_pid, std::process::id());
    stop.store(true, Ordering::Relaxed);
    let out = worker.join().unwrap().unwrap();
    assert_eq!(out.ended, Ended::Abandoned);
    assert!(
        reg.entries().unwrap().is_empty(),
        "still listed after the reap"
    );
    let _ = std::fs::remove_dir_all(&root);
}

/// Loopback peers reached through a proxy or under a foreign host name are refused.
#[test]
fn indirect_local_requests_are_refused() {
    use super::super::test_util::*;
    use axum::body::Body;
    use axum::http::Request;
    let req = |pairs: &[(&str, &str)]| {
        let mut b = Request::get("/v1/fs/pick");
        for (k, v) in pairs {
            b = b.header(*k, *v);
        }
        from_peer(b.body(Body::empty()).unwrap(), LOCAL)
    };
    for host in [
        "localhost:32168",
        "127.0.0.1:32168",
        "[::1]:32168",
        "localhost",
        "::1",
    ] {
        assert_eq!(refusal(&req(&[("host", host)])), None, "{host}");
    }
    // The test helper's default Host is local too.
    assert_eq!(refusal(&req(&[])), None);
    for (k, v) in [
        ("x-forwarded-for", "10.0.0.5"),
        ("forwarded", "for=10.0.0.5"),
        ("x-real-ip", "10.0.0.5"),
    ] {
        let why = refusal(&req(&[(k, v)])).unwrap();
        assert!(why.contains(&format!("proxy ({k} header)")), "{k}: {why}");
    }
    for host in [
        "evil.example:32168",
        "rebind.attacker.test",
        "192.168.1.10:32168",
        "localhost.evil.example",
        "127.0.0.2:32168",
    ] {
        let why = refusal(&req(&[("host", host)])).unwrap();
        assert!(why.contains("opened as"), "{host}: {why}");
    }
    // No Host at all (and no authority in the URI).
    let mut r = req(&[]);
    r.headers_mut().remove("host");
    assert!(refusal(&r).unwrap().contains("no Host header"));
    // HTTP/2: the authority of the URI stands in for Host.
    let mut r = from_peer(
        Request::get("http://localhost:32168/v1/fs/pick")
            .body(Body::empty())
            .unwrap(),
        LOCAL,
    );
    r.headers_mut().remove("host");
    assert_eq!(refusal(&r), None);
    // The remote peer keeps its own message.
    let r = from_peer(
        Request::get("/v1/fs/pick").body(Body::empty()).unwrap(),
        REMOTE,
    );
    assert!(refusal(&r).unwrap().contains("another machine"));
}

/// Remote peers (even signed in, with the API token) never open a dialog; a held flag answers
/// busy before anything is started; bad bodies are 400.
#[tokio::test]
async fn handler_refusals() {
    use super::super::test_util::*;
    use axum::body::Body;
    use axum::http::{Request, header};
    const TOKEN: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let state = test_state();
    let post = |peer: &str, body: &str| {
        from_peer(
            Request::post("/v1/fs/pick")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
            peer,
        )
    };
    std::fs::write(
        crate::admin_token::prepare(&state.config_read()).unwrap(),
        TOKEN,
    )
    .unwrap();
    let signed_in = |mut r: axum::http::Request<Body>| {
        r.headers_mut().insert(
            header::AUTHORIZATION,
            format!("Bearer {TOKEN}").parse().unwrap(),
        );
        r
    };
    let (s, _, b) = call(&state, signed_in(post(REMOTE, r#"{"kind":"folder"}"#))).await;
    assert_eq!(s, StatusCode::CONFLICT);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["available"], false);
    assert_eq!(j["success"], false, "every refusal carries `success`");
    assert!(j["message"].as_str().unwrap().contains("another machine"));

    let get = from_peer(
        Request::get("/v1/fs/pick").body(Body::empty()).unwrap(),
        REMOTE,
    );
    let (s, _, b) = call(&state, signed_in(get)).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["available"], false);

    for bad in [r#"{"kind":"photo"}"#, "kind=folder"] {
        let (s, _, b) = call(&state, post(LOCAL, bad)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(j["success"], false, "{j}");
        assert!(
            j["message"].as_str().unwrap().starts_with("Expected JSON"),
            "{j}"
        );
    }

    // Local GET answers a shape (the value depends on the host's desktop).
    let get = Request::get("/v1/fs/pick").body(Body::empty()).unwrap();
    let (s, _, b) = call(&state, get).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(
        j["available"].is_boolean() && j["reason"].is_string(),
        "{j}"
    );

    // Busy: no dialog is started while the flag is held.
    let g = BusyGuard::acquire();
    if g.is_some() {
        assert!(BusyGuard::acquire().is_none());
        let (s, _, b) = call(&state, post(LOCAL, r#"{"kind":"folder"}"#)).await;
        assert_eq!(s, StatusCode::CONFLICT);
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(j["busy"], true);
        assert_eq!(j["success"], false);
        assert_eq!(j["message"], BUSY_MESSAGE);
    }
    drop(g);
    assert!(BusyGuard::acquire().is_some(), "released by the guard");

    // Local peers behind a proxy or under a foreign Host: unavailable, nothing opened, also
    // signed in.
    let mut req = post(LOCAL, r#"{"kind":"folder"}"#);
    req.headers_mut()
        .insert("x-forwarded-for", "10.0.0.5".parse().unwrap());
    let (s, _, b) = call(&state, signed_in(req)).await;
    assert_eq!(s, StatusCode::CONFLICT);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["available"], false);
    assert!(j["message"].as_str().unwrap().contains("proxy"), "{j}");
    // The admin guard passes an IP address; the dialog still needs a loopback name.
    let mut req = post(LOCAL, r#"{"kind":"folder"}"#);
    req.headers_mut()
        .insert(header::HOST, "192.168.1.10:32168".parse().unwrap());
    let (s, _, b) = call(&state, req).await;
    assert_eq!(s, StatusCode::CONFLICT);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j["message"].as_str().unwrap().contains("opened as"), "{j}");
    // So does a name the config allows.
    let named = test_state_with(|c| c.allowed_hosts = vec!["nas.home.arpa".into()]);
    let mut req = post(LOCAL, r#"{"kind":"folder"}"#);
    req.headers_mut()
        .insert(header::HOST, "nas.home.arpa:32168".parse().unwrap());
    let (s, _, b) = call(&named, req).await;
    assert_eq!(s, StatusCode::CONFLICT);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(j["message"].as_str().unwrap().contains("opened as"), "{j}");
    // A rebound name does not get that far.
    let mut req = post(LOCAL, r#"{"kind":"folder"}"#);
    req.headers_mut()
        .insert(header::HOST, "rebind.attacker.test:32168".parse().unwrap());
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let get = from_peer(
        Request::get("/v1/fs/pick")
            .header("forwarded", "for=10.0.0.5")
            .body(Body::empty())
            .unwrap(),
        LOCAL,
    );
    let (s, _, b) = call(&state, signed_in(get)).await;
    assert_eq!(s, StatusCode::OK);
    let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(j["available"], false);
    assert!(j["reason"].as_str().unwrap().contains("proxy"), "{j}");

    // Cross-site POSTs are refused by the CSRF guard before the handler.
    let mut req = post(LOCAL, r#"{"kind":"folder"}"#);
    req.headers_mut()
        .insert("sec-fetch-site", "cross-site".parse().unwrap());
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}
