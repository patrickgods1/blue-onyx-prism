//! Tests of the Hugging Face token ([`super`]): the lookup order, saving and removing it, the
//! folder's protection, the probe's answers and `hf-login`.

use super::*;
use std::collections::HashMap;

const TOKEN: &str = "hf_NotARealTokenOnlyForTests123";

fn tmp() -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-hf-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn env_of(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
    let m: HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    move |k: &str| m.get(k).cloned()
}

fn write(path: &Path, text: &str) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, text).unwrap();
}

fn found(l: &Lookup) -> (&str, TokenSource) {
    let t = l.token().unwrap_or_else(|| panic!("{l:?}"));
    (t.secret(), t.source())
}

#[test]
fn lookup_order_and_source_labels() {
    let root = tmp();
    let cli = root.join("hf-home");
    write(&cli.join("token"), "from-hf-home\n");
    let path_file = root.join("elsewhere/my-token");
    write(&path_file, "from-token-path");
    let home = root.join("home");
    write(&home.join(".cache/huggingface/token"), "from-home");
    let xdg = root.join("xdg");
    write(&xdg.join("huggingface/token"), "from-xdg");
    let home_var = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
    let home_s = home.to_str().unwrap();
    let xdg_s = xdg.to_str().unwrap();
    let cli_s = cli.to_str().unwrap();
    let path_s = path_file.to_str().unwrap();

    // Every source set: each one wins until it is taken away.
    let all = [
        ("HF_TOKEN", "from-env"),
        ("HF_TOKEN_PATH", path_s),
        ("HF_HOME", cli_s),
        ("XDG_CACHE_HOME", xdg_s),
        (home_var, home_s),
    ];
    write(&saved_token_path(&root), "from-saved");
    let l = lookup_with(&env_of(&all), &root);
    assert_eq!(found(&l), ("from-env", TokenSource::Env));
    let l = lookup_with(&env_of(&all[1..]), &root);
    assert_eq!(found(&l), ("from-saved", TokenSource::Saved));
    remove_saved(&root).unwrap();
    let l = lookup_with(&env_of(&all[1..]), &root);
    assert_eq!(found(&l), ("from-token-path", TokenSource::HfCli));
    let l = lookup_with(&env_of(&all[2..]), &root);
    assert_eq!(found(&l), ("from-hf-home", TokenSource::HfCli));
    let l = lookup_with(&env_of(&all[3..]), &root);
    assert_eq!(found(&l), ("from-xdg", TokenSource::HfCli));
    let l = lookup_with(&env_of(&all[4..]), &root);
    assert_eq!(found(&l), ("from-home", TokenSource::HfCli));
    assert_eq!(lookup_with(&env_of(&[]), &root), Lookup::Missing);

    assert!(TokenSource::Env.label().contains("HF_TOKEN"));
    assert!(TokenSource::Saved.label().contains("hf-login"));
    assert!(TokenSource::HfCli.label().contains("hf CLI"));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn blank_sources_are_skipped_and_whitespace_trimmed() {
    let root = tmp();
    write(&saved_token_path(&root), "  \n");
    let hf = root.join("hf");
    write(&hf.join("token"), "  real-token\r\n");
    let env = env_of(&[("HF_TOKEN", "   "), ("HF_HOME", hf.to_str().unwrap())]);
    let l = lookup_with(&env, &root);
    assert_eq!(found(&l), ("real-token", TokenSource::HfCli));
    std::fs::remove_dir_all(&root).ok();
}

/// A file that exists but cannot be read is not "no file", and it stops the lookup. A
/// directory in its place fails to read on every OS without changing permissions.
#[test]
fn unreadable_file_is_told_apart_from_no_file() {
    let root = tmp();
    assert_eq!(lookup_with(&env_of(&[]), &root), Lookup::Missing);
    std::fs::create_dir_all(saved_token_path(&root)).unwrap();
    let hf = root.join("hf");
    write(&hf.join("token"), "would-work");
    let env = env_of(&[("HF_HOME", hf.to_str().unwrap())]);
    let l = lookup_with(&env, &root);
    match &l {
        Lookup::Unreadable { source, path, .. } => {
            assert_eq!(*source, TokenSource::Saved);
            assert_eq!(path.as_deref(), Some(&*saved_token_path(&root)));
        }
        other => panic!("{other:?}"),
    }
    assert!(l.problem().unwrap().contains("cannot be read"));
    assert!(l.token().is_none());
    std::fs::remove_dir_all(&root).ok();

    // Not text, or not a token: unreadable too, and the content is not quoted.
    let root = tmp();
    let p = saved_token_path(&root);
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(&p, [0xff, 0xfe, 0x00]).unwrap();
    let l = lookup_with(&env_of(&[]), &root);
    assert!(matches!(l, Lookup::Unreadable { .. }), "{l:?}");
    std::fs::write(&p, "two words secret-bit").unwrap();
    let l = lookup_with(&env_of(&[]), &root);
    assert!(!format!("{l:?}{}", l.problem().unwrap()).contains("secret-bit"));
    std::fs::remove_dir_all(&root).ok();
    let l = lookup_with(&env_of(&[("HF_TOKEN", "bad token")]), &root);
    assert!(matches!(
        l,
        Lookup::Unreadable {
            source: TokenSource::Env,
            path: None,
            ..
        }
    ));
}

#[test]
fn debug_never_shows_the_value() {
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    let shown = format!("{t:?} {:?}", Lookup::Found(t.clone()));
    assert!(!shown.contains(TOKEN), "{shown}");
    assert!(shown.contains("Saved"), "{shown}");
    assert_ne!(t.fingerprint(), TOKEN);
    assert!(!t.fingerprint().contains(TOKEN));
}

#[test]
fn save_and_remove_round_trip() {
    let root = tmp();
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    let path = save(&root, &t).unwrap().path;
    assert_eq!(path, root.join("tools/hf/token"));
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TOKEN);
    save(&root, &HfToken::new("second", TokenSource::Saved).unwrap()).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "second");
    let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(names, ["token"], "no temp file left");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    assert!(remove_saved(&root).unwrap());
    assert!(!remove_saved(&root).unwrap());
    std::fs::remove_dir_all(&root).ok();
}

/// A login that is on disk already (an earlier `hf-login`, or written by hand) is replaced
/// in place: one file, the new value, no `.token.*.tmp` beside it.
#[test]
fn save_replaces_an_existing_token_and_leaves_no_temp_file() {
    let root = tmp();
    let path = saved_token_path(&root);
    write(&path, "old-token");
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    assert_eq!(save(&root, &t).unwrap().path, path);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), TOKEN);
    let names: Vec<_> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(names, ["token"], "no temp file left");
    std::fs::remove_dir_all(&root).ok();
}

/// A save that cannot finish keeps the old login and leaves no copy of the new token behind.
#[test]
fn a_failed_save_keeps_the_old_login_and_leaves_no_temp_file() {
    let root = tmp();
    let target = saved_token_path(&root);
    // A folder with something in it where the file goes: the rename cannot replace it.
    write(&target.join("in-the-way"), "old");
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    assert!(save(&root, &t).is_err());
    assert_eq!(
        std::fs::read_to_string(target.join("in-the-way")).unwrap(),
        "old"
    );
    let names: Vec<_> = std::fs::read_dir(target.parent().unwrap())
        .unwrap()
        .flatten()
        .map(|e| e.file_name())
        .collect();
    assert_eq!(names, ["token"], "no temp file left");
    std::fs::remove_dir_all(&root).ok();
}

/// The folder is protected before the token exists in it.
#[test]
fn the_folder_is_protected_before_the_token_is_written() {
    let root = tmp();
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    let seen = std::cell::Cell::new(false);
    let saved = save_with(&root, &t, &|dir| {
        assert_eq!(dir, root.join("tools/hf"));
        assert!(dir.is_dir());
        assert_eq!(std::fs::read_dir(dir).unwrap().count(), 0);
        seen.set(true);
        None
    })
    .unwrap();
    assert!(seen.get());
    assert_eq!(saved.warning, None);
    assert_eq!(std::fs::read_to_string(saved.path).unwrap(), TOKEN);
    std::fs::remove_dir_all(&root).ok();
}

/// An ACL that cannot be set does not lose the login, and the user is told.
#[test]
fn a_failed_acl_is_a_visible_warning_and_the_token_is_still_saved() {
    let root = tmp();
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    let saved = save_with(&root, &t, &|dir| {
        let refused: acl::Run<'_> = &|_, _| Err("Access is denied".to_string());
        protect_or_warn(dir, Ok(None), refused)
    })
    .unwrap();
    let warning = saved.warning.clone().unwrap();
    assert!(warning.contains("Access is denied"), "{warning}");
    assert!(warning.contains("Run as administrator"), "{warning}");
    assert!(!warning.contains(TOKEN), "{warning}");
    assert_eq!(std::fs::read_to_string(&saved.path).unwrap(), TOKEN);
    let report = LoginReport {
        name: "someone".to_string(),
        path: saved.path,
        access: Ok(Access::Granted),
        warning: saved.warning,
    };
    assert!(
        report.text(None).contains(&warning),
        "{}",
        report.text(None)
    );
    std::fs::remove_dir_all(&root).ok();
}

/// The token's folder as `protect_token_folder` protects it on Windows, with `run` as the
/// system tools.
fn protect_or_warn(
    dir: &Path,
    service: Result<Option<String>, String>,
    run: acl::Run<'_>,
) -> Option<String> {
    acl::protect(dir, service, run, acl::ServiceAccess::Read)
        .err()
        .map(|why| unprotected_warning(dir, &why))
}

fn strings(args: &[std::ffi::OsString]) -> Vec<String> {
    args.iter()
        .map(|a| a.to_string_lossy().into_owned())
        .collect()
}

type Calls = std::cell::RefCell<Vec<(String, Vec<String>)>>;

/// A fake of the tools: `whoami` and `sc` answer, the rest succeed; the calls are kept.
fn recording(calls: &Calls) -> impl Fn(&str, &[std::ffi::OsString]) -> Result<String, String> {
    move |tool, args| {
        calls.borrow_mut().push((tool.to_string(), strings(args)));
        Ok(if tool == "whoami.exe" {
            "\"pc\\me\",\"S-1-5-21-9-1001\"\r\n".to_string()
        } else if tool == "sc.exe" {
            // A service without its own SID: the case that grants LocalService.
            "SERVICE_SID_TYPE:  NONE\r\n".to_string()
        } else {
            String::new()
        })
    }
}

#[test]
fn protect_runs_whoami_then_both_icacls_steps_and_no_argument_is_the_token() {
    let root = tmp();
    let calls = Calls::default();
    let run = recording(&calls);
    let t = HfToken::new(TOKEN, TokenSource::Saved).unwrap();
    let saved = save_with(&root, &t, &|dir| {
        let service = Ok(Some("NT AUTHORITY\\LocalService".to_string()));
        protect_or_warn(dir, service, &run)
    })
    .unwrap();
    assert_eq!(saved.warning, None);
    let calls = calls.borrow();
    let tools: Vec<_> = calls.iter().map(|(tool, _)| tool.as_str()).collect();
    // `sc qsidtype` answered nothing the fake knows: LocalService.
    assert_eq!(tools, ["whoami.exe", "sc.exe", "icacls.exe", "icacls.exe"]);
    assert_eq!(calls[0].1, ["/user", "/fo", "csv", "/nh"]);
    assert!(calls[3].1.contains(&"*S-1-5-19:(OI)(CI)RX".to_string()));
    assert!(
        calls[3]
            .1
            .contains(&"*S-1-5-21-9-1001:(OI)(CI)F".to_string())
    );
    for (_, args) in calls.iter() {
        assert!(!args.iter().any(|a| a.contains(TOKEN)), "{args:?}");
    }
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn env_override_is_reported_only_over_a_login_on_disk() {
    let root = tmp();
    let env = env_of(&[("HF_TOKEN", "from-env")]);
    assert!(!env_overrides_login_with(&env, &root));
    write(&saved_token_path(&root), "from-saved");
    assert!(env_overrides_login_with(&env, &root));
    assert!(!env_overrides_login_with(&env_of(&[]), &root));
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn refusals_follow_the_measured_answers() {
    // Host only, gated header only, both.
    assert_eq!(refusal(401, false, true), Some(Refusal::NeedsLogin));
    assert_eq!(refusal(403, false, true), Some(Refusal::NeedsAccess));
    assert_eq!(refusal(401, true, false), Some(Refusal::NeedsLogin));
    assert_eq!(refusal(403, true, false), Some(Refusal::NeedsAccess));
    assert_eq!(refusal(403, true, true), Some(Refusal::NeedsAccess));
    // The CDN's own 403 (expired signature) is an ordinary failure.
    assert_eq!(refusal(403, false, false), None);
    assert_eq!(refusal(401, false, false), None);
    for ok in [200, 206, 404, 429, 500] {
        assert_eq!(refusal(ok, true, true), None, "{ok}");
    }
}

#[test]
fn hosts_match_exactly() {
    assert!(url_on_host("https://huggingface.co/x/y", HF_HOST));
    assert!(url_on_host("https://HuggingFace.co/x", HF_HOST));
    for other in [
        "https://us.aws.cdn.hf.co/x",
        "https://huggingface.co.evil.example/x",
        "https://evil.example/huggingface.co",
        "https://cdn.huggingface.co/x",
        "not a url",
    ] {
        assert!(!url_on_host(other, HF_HOST), "{other}");
    }
}

#[test]
fn messages_say_what_to_do_and_never_hold_the_token() {
    let g = catalog::gated(catalog::SAM3_ID).unwrap();
    let none = refusal_message(Refusal::NeedsLogin, g, None);
    assert!(
        none.contains("hf-login") && none.contains(g.repo_url),
        "{none}"
    );
    assert!(none.contains("SAM License"), "{none}");
    let bad = refusal_message(Refusal::NeedsLogin, g, Some(TokenSource::Env));
    assert!(bad.contains("HF_TOKEN") && bad.contains("refused"), "{bad}");
    for text in [&none, &bad] {
        assert!(!text.contains("blue-onyx-prism hf-login"), "{text}");
    }
    let wait = refusal_message(Refusal::NeedsAccess, g, Some(TokenSource::Saved));
    assert!(
        wait.contains(g.repo_url) && wait.contains("no access"),
        "{wait}"
    );
    assert!(wait.contains("fine-grained"), "{wait}");
}

#[test]
fn parts_present_needs_every_file_at_its_pinned_size() {
    let res = sam3_resource().unwrap();
    let dir = tmp();
    assert!(!parts_present(res, &dir));
    // Sparse files: the sizes count, not the bytes.
    for p in res.parts {
        let f = std::fs::File::create(dir.join(p.file_name)).unwrap();
        f.set_len(p.size).unwrap();
    }
    assert!(parts_present(res, &dir));
    let f = std::fs::OpenOptions::new()
        .write(true)
        .open(dir.join("config.json"))
        .unwrap();
    f.set_len(1).unwrap();
    drop(f);
    assert!(!parts_present(res, &dir));
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn sam3_is_not_ready_until_its_manifest_says_so() {
    let root = tmp();
    let paths = TrainPaths::new(&root, root.join("models"));
    assert!(!sam3_ready(&paths));
    assert!(!sam3_parts_present(&paths));
    std::fs::remove_dir_all(&root).ok();
}

/// The login's note is the shared one plus what the command asks for.
#[test]
fn the_login_command_says_what_it_asks_for() {
    let place = CommandPlace {
        os: "linux",
        exe_dir: "/opt/x",
        config: "/opt/x/c.json",
        account: Some("blueonyx"),
        container: false,
    };
    let (c, plain) = (login_command(&place), shown::shown(&place, "hf-login"));
    assert_eq!(c.command, plain.command);
    assert!(c.command.ends_with(" --config '/opt/x/c.json' hf-login"));
    assert!(c.note.starts_with(&plain.note) && c.note.contains("read-only"));
}

#[test]
fn login_report_words() {
    let g = catalog::gated(catalog::SAM3_ID);
    let report = |access| LoginReport {
        name: "someone".into(),
        path: PathBuf::from("t"),
        access,
        warning: None,
    };
    let yes = report(Ok(Access::Granted)).text(g);
    assert!(
        yes.contains("Logged in as someone, SAM 3 access: yes"),
        "{yes}"
    );
    assert!(yes.contains("read-only"), "{yes}");
    let no = report(Ok(Access::Refused(Refusal::NeedsAccess))).text(g);
    assert!(no.contains("SAM 3 access: not yet"), "{no}");
    assert!(no.contains("huggingface.co/facebook/sam3"), "{no}");
    let unknown = report(Err("offline".into())).text(g);
    assert!(
        unknown.contains("SAM 3 access: unknown (offline)"),
        "{unknown}"
    );
}

/// One-shot answers: `(path prefix, status line + headers, body)`. Returns the base URL and
/// the request heads seen.
fn fake(
    answers: Vec<(&'static str, &'static str, &'static str)>,
) -> (String, std::sync::Arc<std::sync::Mutex<Vec<String>>>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let heads = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = heads.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                if s.read(&mut b).map_or(true, |n| n == 0) {
                    break;
                }
                buf.push(b[0]);
            }
            let head = String::from_utf8_lossy(&buf).to_string();
            seen.lock().unwrap().push(head.clone());
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            let (status, body) = answers
                .iter()
                .find(|(p, ..)| path.starts_with(p))
                .map_or(("404 Not Found", ""), |(_, st, body)| (*st, *body));
            let _ = write!(
                s,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    (base, heads)
}

fn rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn token() -> HfToken {
    HfToken::new(TOKEN, TokenSource::Saved).unwrap()
}

/// The answers of the measured table, through [`probe`].
#[test]
fn probe_reads_each_answer() {
    const GATED_401: &str = "401 Unauthorized\r\nX-Error-Code: GatedRepo";
    const GATED_403: &str = "403 Forbidden\r\nX-Error-Code: GatedRepo";
    let (base, heads) = fake(vec![
        ("/anon", GATED_401, ""),
        ("/refused", GATED_403, ""),
        ("/ok", "206 Partial Content", "{"),
        ("/down", "503 Service Unavailable", ""),
    ]);
    let client = manager::http_client().unwrap();
    let t = token();
    let ask = |path: &str, tok: Option<&HfToken>| {
        rt().block_on(probe(&client, &format!("{base}{path}"), tok, "127.0.0.1"))
    };
    assert_eq!(
        ask("/anon", None).unwrap(),
        Access::Refused(Refusal::NeedsLogin)
    );
    assert_eq!(
        ask("/refused", Some(&t)).unwrap(),
        Access::Refused(Refusal::NeedsAccess)
    );
    assert_eq!(ask("/ok", Some(&t)).unwrap(), Access::Granted);
    let e = ask("/down", Some(&t)).unwrap_err();
    assert!(!format!("{e:#}").contains(TOKEN));
    let h = heads.lock().unwrap();
    assert!(!h[0].to_ascii_lowercase().contains("authorization"));
    assert!(h[1].contains(&format!("Bearer {TOKEN}")) || h[1].contains(TOKEN));
}

#[test]
fn probe_sends_the_token_to_the_hugging_face_host_only() {
    let (base, heads) = fake(vec![("/", "200 OK", "{}")]);
    let client = manager::http_client().unwrap();
    let t = token();
    let got = rt()
        .block_on(probe(&client, &format!("{base}/x"), Some(&t), HF_HOST))
        .unwrap();
    assert_eq!(got, Access::Granted);
    assert!(!heads.lock().unwrap()[0].contains(TOKEN));
}

#[test]
fn login_validates_then_saves_then_reports() {
    let (base, _) = fake(vec![
        ("/whoami", "200 OK", r#"{"name":"someone","type":"user"}"#),
        ("/config", "403 Forbidden\r\nX-Error-Code: GatedRepo", ""),
    ]);
    let root = tmp();
    let client = manager::http_client().unwrap();
    let (whoami, probe) = (format!("{base}/whoami"), format!("{base}/config"));
    let at = Endpoints {
        whoami: &whoami,
        probe: &probe,
        host: "127.0.0.1",
    };
    let r = rt()
        .block_on(sign_in(&client, at, &root, &token()))
        .unwrap();
    assert_eq!(r.name, "someone");
    assert_eq!(r.access, Ok(Access::Refused(Refusal::NeedsAccess)));
    assert_eq!(
        std::fs::read_to_string(saved_token_path(&root)).unwrap(),
        TOKEN
    );
    std::fs::remove_dir_all(&root).ok();
}

/// A bad token is refused before anything is written, and the message does not repeat it.
#[test]
fn a_refused_login_saves_nothing() {
    let (base, _) = fake(vec![("/whoami", "401 Unauthorized", "{}")]);
    let root = tmp();
    let client = manager::http_client().unwrap();
    let (whoami, probe) = (format!("{base}/whoami"), format!("{base}/config"));
    let at = Endpoints {
        whoami: &whoami,
        probe: &probe,
        host: "127.0.0.1",
    };
    let e = rt()
        .block_on(sign_in(&client, at, &root, &token()))
        .unwrap_err();
    let text = format!("{e:#}");
    assert!(text.contains("nothing was saved"), "{text}");
    assert!(!text.contains(TOKEN), "{text}");
    assert!(!saved_token_path(&root).exists());
    std::fs::remove_dir_all(&root).ok();
}

/// `tools/hf` that is a link: the login is refused, the target keeps its mode and gets no file.
#[cfg(unix)]
#[test]
fn a_login_never_goes_through_a_linked_folder() {
    use std::os::unix::fs::PermissionsExt;
    let d = crate::test_dirs::TempDir::new("hf-link");
    let target = d.join("theirs");
    std::fs::create_dir(&target).unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::create_dir(d.join("tools")).unwrap();
    std::os::unix::fs::symlink(&target, d.join("tools/hf")).unwrap();
    let token = HfToken::new("hf_x", TokenSource::Saved).unwrap();
    let e = format!("{:#}", save(&d, &token).unwrap_err());
    assert!(e.contains("is a link"), "{e}");
    let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o755);
    assert!(std::fs::read_dir(&target).unwrap().next().is_none());
}

/// Run as root, a linked `tools` is refused before anything is made behind it; the service's own
/// account may keep `tools` on another disk.
#[cfg(unix)]
#[test]
fn root_does_not_log_in_through_a_linked_tools_folder() {
    use crate::backend::load_guard::{Class, Elevation, with_test_policy};
    let d = crate::test_dirs::TempDir::new("hf-tools-link");
    let other = d.join("other-disk");
    std::fs::create_dir(&other).unwrap();
    std::os::unix::fs::symlink(&other, d.join("tools")).unwrap();
    let token = HfToken::new("hf_x", TokenSource::Saved).unwrap();
    let root = Elevation::Root;
    let e = with_test_policy("blue-onyx-prism hf-login", Class::NoRuntime, root, || {
        save(&d, &token).unwrap_err()
    });
    assert!(format!("{e:#}").contains("is a link"), "{e:#}");
    assert!(!other.join("hf").exists());
    save(&d, &token).unwrap();
    assert!(other.join("hf/token").is_file());
}

/// `tools\hf` is held while an elevated login sets its permissions, up to the last write.
#[cfg(windows)]
#[test]
fn an_elevated_login_holds_its_folder() {
    use crate::backend::acl::assert_held;
    use crate::backend::load_guard::{Class, Elevation, with_test_policy};
    let d = crate::test_dirs::TempDir::new("hf-hold");
    let target = d.join("target");
    std::fs::create_dir(&target).unwrap();
    let token = HfToken::new("hf_x", TokenSource::Saved).unwrap();
    let asked = std::cell::Cell::new(false);
    let protect = |dir: &Path| {
        let run = |tool: &str, _: &[std::ffi::OsString]| -> Result<String, String> {
            if tool == "whoami.exe" {
                asked.set(true);
                assert_held(dir, &target);
                assert_held(dir.parent().unwrap(), &target);
                return Ok("\"pc\\me\",\"S-1-5-21-9-1001\"\r\n".to_string());
            }
            Ok(String::new())
        };
        acl::protect(dir, Ok(None), &run, acl::ServiceAccess::Read).err()
    };
    let admin = Elevation::Administrator;
    let saved = with_test_policy("blue-onyx-prism hf-login", Class::NoRuntime, admin, || {
        save_with(&d, &token, &protect).unwrap()
    });
    assert!(asked.get());
    assert!(saved.path.is_file());
    assert_eq!(
        std::fs::read_dir(saved.path.parent().unwrap())
            .unwrap()
            .count(),
        1
    );
}

/// A junction inside `tools\hf` does not pass the folder's new permissions on to its target.
#[cfg(windows)]
#[test]
fn new_permissions_stay_out_of_a_junction_in_the_folder() {
    use crate::backend::acl::{junction_in_place, read_dacl};
    let d = crate::test_dirs::TempDir::new("hf-inner");
    let target = d.join("target");
    std::fs::create_dir(&target).unwrap();
    std::fs::write(target.join("file"), b"x").unwrap();
    let inner = d.join("tools").join("hf").join("inner");
    std::fs::create_dir_all(&inner).unwrap();
    junction_in_place(&inner, &target).unwrap();
    let before = (
        read_dacl(&target).unwrap(),
        read_dacl(&target.join("file")).unwrap(),
    );
    let token = HfToken::new("hf_x", TokenSource::Saved).unwrap();
    save(&d, &token).unwrap();
    let after = (
        read_dacl(&target).unwrap(),
        read_dacl(&target.join("file")).unwrap(),
    );
    assert_eq!(after, before);
    std::fs::remove_dir(&inner).unwrap();
}
