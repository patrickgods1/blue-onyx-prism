//! Tests of the download worker ([`super`]) on a loopback server: retries, resume, hashes,
//! redirects, the gated token, installs, cancel and planted links.

use super::*;
use crate::model::ModelFamilyKind;
use crate::resources::catalog::{Part, Platform, Provides};
use std::net::TcpListener;
use std::sync::atomic::AtomicUsize;

/// A scratch folder `bop-mgr-<tag>-<uuid>`, removed on drop (also when the test fails).
fn tmp(tag: &str) -> crate::test_dirs::TempDir {
    crate::test_dirs::TempDir::new(&format!("mgr-{tag}"))
}

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

fn sha_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(data)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// How the fixture server misbehaves.
#[derive(Default, Clone)]
struct Mode {
    /// Cut the first full response off after half the body (to exercise resume).
    cut_first: bool,
    /// Answer the first request with a 302 to this location.
    redirect_first: Option<String>,
    /// Serve a ranged request from this body instead (a file that changed upstream).
    ranged_body: Option<Vec<u8>>,
    /// Send this many extra bytes after the body, announced in `Content-Length`.
    extra_announced: usize,
    /// Send this many extra bytes after the body, not announced.
    extra_silent: usize,
    /// No `Content-Length` at all (body until the connection closes), so only the running
    /// byte count can catch an oversize body.
    no_length: bool,
    /// Answer every request with this status line and headers, no body.
    refuse: Option<&'static str>,
    /// Answer every request with a 302 to this location.
    redirect_always: Option<String>,
    /// Send the body in 4 KiB pieces with this pause between them (a slow link).
    drip: Option<Duration>,
}

/// Minimal HTTP/1.1 file server: honors `Range: bytes=N-`, misbehaves per [`Mode`].
/// Counts requests and ranged requests.
struct Server {
    url: String,
    requests: Arc<AtomicUsize>,
    ranged: Arc<AtomicUsize>,
    /// The head of every request, as sent.
    heads: Arc<Mutex<Vec<String>>>,
}

fn serve(body: Vec<u8>, cut_first: bool) -> Server {
    serve_with(
        body,
        Mode {
            cut_first,
            ..Mode::default()
        },
    )
}

fn serve_with(body: Vec<u8>, mode: Mode) -> Server {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file.bin", listener.local_addr().unwrap());
    let requests = Arc::new(AtomicUsize::new(0));
    let ranged = Arc::new(AtomicUsize::new(0));
    let heads = Arc::new(Mutex::new(Vec::new()));
    let (rq, rg, hd) = (
        Arc::clone(&requests),
        Arc::clone(&ranged),
        Arc::clone(&heads),
    );
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            let mut buf = Vec::new();
            let mut byte = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                if s.read(&mut byte).map_or(true, |n| n == 0) {
                    break;
                }
                buf.push(byte[0]);
            }
            hd.lock_recover()
                .push(String::from_utf8_lossy(&buf).into_owned());
            let head = String::from_utf8_lossy(&buf).to_ascii_lowercase();
            let n = rq.fetch_add(1, Ordering::SeqCst);
            if let Some(line) = mode.refuse {
                let _ = write!(
                    s,
                    "HTTP/1.1 {line}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = s.flush();
                continue;
            }
            if let Some(loc) = &mode.redirect_always {
                let _ = write!(
                    s,
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = s.flush();
                continue;
            }
            if n == 0
                && let Some(loc) = &mode.redirect_first
            {
                let _ = write!(
                    s,
                    "HTTP/1.1 302 Found\r\nLocation: {loc}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                );
                let _ = s.flush();
                continue;
            }
            let start = head
                .lines()
                .find_map(|l| l.strip_prefix("range: bytes="))
                .and_then(|r| r.trim().trim_end_matches('-').parse::<usize>().ok());
            let (status, slice, extra) = match start {
                Some(st) => {
                    rg.fetch_add(1, Ordering::SeqCst);
                    let src = mode.ranged_body.as_deref().unwrap_or(&body);
                    (
                        "206 Partial Content",
                        &src[st.min(src.len())..],
                        format!(
                            "Content-Range: bytes {st}-{}/{}\r\n",
                            src.len().saturating_sub(1),
                            src.len()
                        ),
                    )
                }
                None => ("200 OK", &body[..], String::new()),
            };
            let length = if mode.no_length {
                String::new()
            } else {
                format!("Content-Length: {}\r\n", slice.len() + mode.extra_announced)
            };
            let _ = write!(
                s,
                "HTTP/1.1 {status}\r\n{length}{extra}Connection: close\r\n\r\n"
            );
            let send = if mode.cut_first && n == 0 {
                &slice[..slice.len() / 2]
            } else {
                slice
            };
            match mode.drip {
                Some(pause) => {
                    for piece in send.chunks(4096) {
                        if s.write_all(piece).and_then(|()| s.flush()).is_err() {
                            break;
                        }
                        std::thread::sleep(pause);
                    }
                }
                None => {
                    let _ = s.write_all(send);
                }
            }
            let pad = vec![0u8; mode.extra_announced + mode.extra_silent];
            let _ = s.write_all(&pad);
            let _ = s.flush();
        }
    });
    Server {
        url,
        requests,
        ranged,
        heads,
    }
}

fn model_resource(url: &str, data: &[u8], sha: Option<String>) -> &'static Resource {
    let part = Part {
        url: leak(url.to_string()),
        sha256: leak(sha.unwrap_or_else(|| sha_hex(data))),
        size: data.len() as u64,
        file_name: "test-model.onnx",
        archive: None,
        layout: Layout::File,
    };
    Box::leak(Box::new(Resource {
        id: "model:test-model",
        kind: ResourceKind::Model,
        version: "1",
        platform: None,
        parts: Box::leak(vec![part].into_boxed_slice()),
        dest: "models",
        provides: Provides::Model {
            name: "test-model",
            family: ModelFamilyKind::Yolo5,
        },
        title: "Model test-model",
        description: "test",
        license: "MIT",
    }))
}

fn body() -> Vec<u8> {
    (0..300_000u32).map(|i| (i % 251) as u8).collect()
}

#[test]
fn download_resumes_after_an_interrupted_transfer() {
    let data = body();
    let server = serve(data.clone(), true);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("resume");
    let opts = ManagerOptions {
        backoff: |_| Duration::from_millis(10),
        retry: true,
        ..ManagerOptions::new(root.to_path_buf())
    };
    let m = Manager::start(opts);
    let events = m.subscribe();
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    // First attempt fails half way (retry scheduled), the second resumes with Range.
    let first = events.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(
        matches!(
            first,
            Event::Failed {
                retry_at: Some(_),
                ..
            }
        ),
        "{first:?}"
    );
    let second = events.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(matches!(second, Event::Installed { .. }), "{second:?}");
    assert_eq!(m.status(&key).unwrap().state, State::Installed);
    assert_eq!(
        server.ranged.load(Ordering::SeqCst),
        1,
        "resumed with Range"
    );
    assert_eq!(
        std::fs::read(root.join("models/test-model.onnx")).unwrap(),
        data
    );
    assert!(!root.join("models/test-model.onnx.partial").exists());
    assert!(is_installed(res, &root.join("models")));
    // Manifest round trip.
    let man = read_manifest(&manifest_path(res, &root.join("models"))).unwrap();
    assert_eq!(man.id, "model:test-model");
    assert_eq!(man.files, ["test-model.onnx"]);
    assert_eq!(man.sha256, [res.parts[0].sha256]);
    // Installed: queueing again does nothing.
    let before = server.requests.load(Ordering::SeqCst);
    m.enqueue(Job::into_dir(res, root.join("models")));
    m.shutdown();
    assert_eq!(server.requests.load(Ordering::SeqCst), before);
}

#[test]
fn hash_mismatch_deletes_the_file_and_is_not_retried() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, Some("0".repeat(64)));
    let root = tmp("hash");
    let opts = ManagerOptions {
        retry: true,
        ..ManagerOptions::new(root.to_path_buf())
    };
    let m = Manager::start(opts);
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
    match &st[0].state {
        State::Failed {
            error, retry_at, ..
        } => {
            assert!(error.contains("hash mismatch"), "{error}");
            assert_eq!(*retry_at, None, "no automatic retry");
        }
        other => panic!("{other:?}"),
    }
    let models = root.join("models");
    assert!(!models.join("test-model.onnx").exists());
    assert!(!models.join("test-model.onnx.partial").exists());
    assert!(!is_installed(res, &models));
}

#[test]
fn lock_contention_and_install_all() {
    let root = tmp("lock");
    let held = DownloadLock::try_acquire(&root)
        .unwrap()
        .expect("free lock");
    assert!(
        DownloadLock::try_acquire(&root).unwrap().is_none(),
        "a second handle must not get the lock"
    );
    let stop = AtomicBool::new(false);
    let err = DownloadLock::acquire(&root, Some(Duration::from_millis(300)), &stop).unwrap_err();
    assert!(err.downcast_ref::<LockBusy>().is_some());

    // A job waits for the lock and fails the attempt when it stays busy.
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let opts = ManagerOptions {
        lock_wait: Some(Duration::from_millis(300)),
        ..ManagerOptions::new(root.to_path_buf())
    };
    let err = install_all(opts.clone(), vec![Job::into_dir(res, root.join("m"))]).unwrap_err();
    assert!(format!("{err:#}").contains("download lock"), "{err:#}");
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    drop(held);
    let st = install_all(opts, vec![Job::into_dir(res, root.join("m"))]).unwrap();
    assert_eq!(st[0].state, State::Installed);
}

/// Run one job without retries; the final state.
fn run_once(res: &'static Resource, root: &Path) -> State {
    let m = Manager::start(ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(10),
        ..ManagerOptions::new(root)
    });
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
    m.shutdown();
    st[0].state.clone()
}

fn failed_permanently(state: &State, text: &str) {
    match state {
        State::Failed {
            error, retry_at, ..
        } => {
            assert!(error.contains(text), "expected {text:?} in: {error}");
            assert_eq!(*retry_at, None, "must not be retried: {error}");
        }
        other => panic!("{other:?}"),
    }
}

fn nothing_left(root: &Path) {
    let models = root.join("models");
    assert!(!models.join("test-model.onnx").exists());
    assert!(!models.join("test-model.onnx.partial").exists());
}

/// The ONNX Runtime CUDA flavor comes from an Azure DevOps feed that answers 303 with a
/// signed blob URL on another host. The redirect is followed (any https host: there is no
/// host list), an interrupted transfer resumes by asking the pinned URL again (the `Range`
/// header crosses the redirect), the whole file is hashed, and the signed URL reaches
/// neither the failure text nor the published status.
#[test]
fn a_cross_host_signed_redirect_resumes_and_stays_out_of_the_status() {
    let data = body();
    let blob = serve(data.clone(), true);
    let feed = serve_with(
        Vec::new(),
        Mode {
            redirect_always: Some(format!("{}?sv=2019-07-07&{SIGNATURE}", blob.url)),
            ..Mode::default()
        },
    );
    // `localhost` plays the feed, `127.0.0.1` the blob store.
    let feed_url = feed.url.replace("127.0.0.1", "localhost");
    let res = model_resource(&feed_url, &data, None);
    let root = tmp("signed-redirect");
    let opts = ManagerOptions {
        backoff: |_| Duration::from_millis(10),
        retry: true,
        ..ManagerOptions::new(root.to_path_buf())
    };
    let m = Manager::start(opts);
    let events = m.subscribe();
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    match events.recv_timeout(Duration::from_secs(20)).unwrap() {
        Event::Failed {
            error,
            retry_at: Some(_),
            ..
        } => {
            assert!(!error.contains(SIGNATURE), "{error}");
            assert!(!error.contains("sv="), "{error}");
        }
        other => panic!("the cut transfer must fail and retry: {other:?}"),
    }
    let second = events.recv_timeout(Duration::from_secs(20)).unwrap();
    assert!(matches!(second, Event::Installed { .. }), "{second:?}");
    assert_eq!(m.status(&key).unwrap().state, State::Installed);
    assert_eq!(
        feed.requests.load(Ordering::SeqCst),
        2,
        "the resume asks the pinned URL again"
    );
    assert_eq!(blob.ranged.load(Ordering::SeqCst), 1, "resumed with Range");
    assert_eq!(
        std::fs::read(root.join("models/test-model.onnx")).unwrap(),
        data
    );
    let published = serde_json::to_string(&m.statuses()).unwrap();
    assert!(!published.contains(SIGNATURE), "{published}");
    assert!(!published.contains("sv="), "{published}");
}

/// The blob host refusing the signed URL (an expired signature answers 403) fails with the
/// pinned feed URL in the error, never the signed one reqwest's status error would carry.
#[test]
fn a_refused_signed_redirect_names_only_the_pinned_url() {
    let data = body();
    let blob = serve_with(
        Vec::new(),
        Mode {
            refuse: Some("403 Forbidden"),
            ..Mode::default()
        },
    );
    let feed = serve_with(
        Vec::new(),
        Mode {
            redirect_always: Some(format!("{}?sv=2019-07-07&{SIGNATURE}", blob.url)),
            ..Mode::default()
        },
    );
    let feed_url = feed.url.replace("127.0.0.1", "localhost");
    let res = model_resource(&feed_url, &data, None);
    let root = tmp("signed-refused");
    let opts = ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(10),
        max_attempts: Some(3),
        ..ManagerOptions::new(root.to_path_buf())
    };
    let state = run_with(opts, res, &root);
    let State::Failed {
        error, retry_at, ..
    } = &state
    else {
        panic!("a 403 must fail: {state:?}");
    };
    assert_eq!(*retry_at, None, "gave up: {error}");
    assert!(error.contains("403"), "{error}");
    assert!(error.contains(&feed_url), "{error}");
    assert!(!error.contains(SIGNATURE), "{error}");
    assert!(!error.contains("sv="), "{error}");
    assert_eq!(
        blob.requests.load(Ordering::SeqCst),
        3,
        "retried, as on a CDN"
    );
    nothing_left(&root);
}

/// RS-01: a redirect to a non-https host is refused (permanently); one to the loopback
/// test server is followed (test build only).
#[test]
fn redirects_off_https_are_refused() {
    let data = body();
    let server = serve_with(
        data.clone(),
        Mode {
            redirect_first: Some("http://example.com/file.bin".into()),
            ..Mode::default()
        },
    );
    let res = model_resource(&server.url, &data, None);
    let root = tmp("redirect-http");
    failed_permanently(&run_once(res, &root), "redirect");
    nothing_left(&root);
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);

    // Loopback http is allowed in this build; the final URL is checked too.
    let target = serve(data.clone(), false);
    let front = serve_with(
        Vec::new(),
        Mode {
            redirect_first: Some(target.url.clone()),
            ..Mode::default()
        },
    );
    let res = model_resource(&front.url, &data, None);
    let root = tmp("redirect-ok");
    assert_eq!(run_once(res, &root), State::Installed);
    assert_eq!(target.requests.load(Ordering::SeqCst), 1);
    assert!(url_allowed("https://x/y") && !url_allowed("http://x/y"));
    assert!(!url_allowed("ftp://127.0.0.1:1/x"));
}

/// RS-05: a `Content-Length` larger than the pin fails before streaming; a body without
/// a length that keeps coming past the pin fails during; neither is retried, nothing
/// stays on disk.
#[test]
fn oversize_bodies_fail_permanently() {
    let data = body();
    for mode in [
        Mode {
            extra_announced: 100,
            ..Mode::default()
        },
        Mode {
            extra_silent: 100,
            no_length: true,
            ..Mode::default()
        },
    ] {
        let server = serve_with(data.clone(), mode);
        let res = model_resource(&server.url, &data, None);
        let root = tmp("oversize");
        failed_permanently(&run_once(res, &root), "size mismatch");
        nothing_left(&root);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1, "no retry");
    }
    // A pin smaller than the file: Content-Length catches it before any byte is read.
    let server = serve(data.clone(), false);
    let mut part = *model_resource(&server.url, &data, None)
        .parts
        .first()
        .unwrap();
    part.size = 10;
    let res: &'static Resource = Box::leak(Box::new(Resource {
        parts: Box::leak(vec![part].into_boxed_slice()),
        ..*model_resource(&server.url, &data, None)
    }));
    let root = tmp("oversize-pin");
    failed_permanently(&run_once(res, &root), "size mismatch");
    nothing_left(&root);
}

/// RS-15: a resumed download is hashed as a whole; when the upstream file changed between
/// the two halves the stitched file is rejected and deleted (a 206 with another total is
/// a size mismatch; the same size with other bytes is a hash mismatch).
#[test]
fn resumed_download_is_hashed_as_a_whole() {
    let data = body();
    let mut other = data.clone();
    for b in other.iter_mut().skip(data.len() / 2 + 7).take(64) {
        *b ^= 0xff;
    }
    let server = serve_with(
        data.clone(),
        Mode {
            cut_first: true,
            ranged_body: Some(other),
            ..Mode::default()
        },
    );
    let res = model_resource(&server.url, &data, None);
    let root = tmp("resume-hash");
    failed_permanently(&run_once(res, &root), "hash mismatch");
    nothing_left(&root);
    assert_eq!(server.ranged.load(Ordering::SeqCst), 1);

    // Another total in the Content-Range: refused before streaming, partial removed.
    let mut longer = data.clone();
    longer.extend_from_slice(&[1u8; 1000]);
    let server = serve_with(
        data.clone(),
        Mode {
            cut_first: true,
            ranged_body: Some(longer),
            ..Mode::default()
        },
    );
    let res = model_resource(&server.url, &data, None);
    let root = tmp("resume-size");
    failed_permanently(&run_once(res, &root), "size mismatch");
    nothing_left(&root);
}

/// RS-04: a worker that dies (here: panics on a job) fails every job it will never run,
/// later enqueues fail at once, and `wait(None)` returns instead of hanging.
#[test]
fn dead_worker_fails_jobs_instead_of_leaving_them_queued() {
    let data = body();
    let root = tmp("dead");
    let panicking: &'static Resource = Box::leak(Box::new(Resource {
        id: TEST_PANIC_ID,
        ..*model_resource("http://127.0.0.1:9/x", &data, None)
    }));
    let other = model_resource("http://127.0.0.1:9/y", &data, None);
    let m = Manager::start(ManagerOptions {
        retry: true,
        ..ManagerOptions::new(root.to_path_buf())
    });
    let events = m.subscribe();
    let k1 = m.enqueue(Job::into_dir(panicking, root.join("a")));
    let k2 = m.enqueue(Job::into_dir(other, root.join("b")));
    let st = m.wait(&[k1.clone(), k2.clone()], None);
    assert_eq!(st.len(), 2);
    for s in &st {
        match &s.state {
            State::Failed {
                error, retry_at, ..
            } => {
                assert!(error.contains("download worker stopped"), "{error}");
                assert!(error.contains("panicked"), "{error}");
                assert_eq!(*retry_at, None);
            }
            other => panic!("{other:?}"),
        }
    }
    assert!(!m.is_alive());
    let ev = events.recv_timeout(Duration::from_secs(5)).unwrap();
    assert!(matches!(ev, Event::Failed { retry_at: None, .. }), "{ev:?}");
    // A later job fails at once.
    let k3 = m.enqueue(Job::into_dir(other, root.join("c")));
    assert!(matches!(
        m.status(&k3).unwrap().state,
        State::Failed { retry_at: None, .. }
    ));
    m.shutdown();
}

/// RS-06: with `max_attempts` the service stops retrying an unreachable URL and names the
/// manual command.
#[test]
fn retries_are_bounded_by_max_attempts() {
    // Held for the whole test and every connection closed unanswered. A port bound and
    // dropped can be handed to a parallel test's `serve`, which answers any path with the
    // same `body()`: the download then installs and that server counts a stray request.
    let dead = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = dead.local_addr().unwrap().port();
    std::thread::spawn(move || {
        for stream in dead.incoming() {
            drop(stream);
        }
    });
    let data = body();
    // A catalog id: the manual command only exists for what `fetch` can resolve.
    let res: &'static Resource = Box::leak(Box::new(Resource {
        id: "model:IPcam-general",
        ..*model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None)
    }));
    let root = tmp("bounded");
    let m = Manager::start(ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(10),
        max_attempts: Some(3),
        ..ManagerOptions::new(root.to_path_buf())
    });
    let events = m.subscribe();
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(30)));
    match &st[0].state {
        State::Failed {
            error,
            retry_at,
            attempts,
        } => {
            assert_eq!(*retry_at, None);
            assert_eq!(*attempts, 3);
            assert!(error.contains("gave up after 3 attempts"), "{error}");
            assert!(
                error.contains("blue-onyx-prism fetch --resource model:IPcam-general"),
                "{error}"
            );
        }
        other => panic!("{other:?}"),
    }
    // `set` runs before `emit`, so `wait` can return before the last event is delivered:
    // receive the three attempts with a deadline instead of draining what is there now.
    let mut retried = Vec::new();
    while retried.len() < 3 {
        match events.recv_timeout(Duration::from_secs(10)) {
            Ok(ev) => retried.push(ev),
            Err(e) => panic!("{e}: {retried:?}"),
        }
    }
    assert!(
        events.recv_timeout(Duration::from_millis(200)).is_err(),
        "more than 3 attempts were reported"
    );
    // Queuing it again (the Download button) starts a new series.
    m.enqueue(Job::into_dir(res, root.join("models")));
    assert!(!m.status(&key).unwrap().state.is_final());
    m.shutdown();
}

const TOKEN: &str = "hf_NotARealTokenOnlyForManagerTests";
/// A credential in the signed URL of the CDN.
const SIGNATURE: &str = "X-Amz-Signature=abc123";
const GATED_401: &str = "401 Unauthorized\r\nX-Error-Code: GatedRepo";
const GATED_403: &str = "403 Forbidden\r\nX-Error-Code: GatedRepo";

fn token() -> Option<HfToken> {
    HfToken::new(TOKEN, hf_token::TokenSource::Saved).ok()
}

/// `model_resource` under the id that marks a job gated.
fn gated_resource(url: &str, data: &[u8]) -> &'static Resource {
    Box::leak(Box::new(Resource {
        id: crate::resources::catalog::SAM3_ID,
        kind: ResourceKind::ExportModel,
        ..*model_resource(url, data, None)
    }))
}

/// Options of a retrying service, with `host` as the Hugging Face host.
fn gated_opts(root: &Path, host: &str) -> ManagerOptions {
    ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(10),
        max_attempts: Some(3),
        hf: HfAuth {
            host: host.to_string(),
            token: Arc::new(token),
        },
        ..ManagerOptions::new(root)
    }
}

fn run_with(opts: ManagerOptions, res: &'static Resource, root: &Path) -> State {
    let m = Manager::start(opts);
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
    m.shutdown();
    st[0].state.clone()
}

/// The measured refusals (401 no or bad token, 403 not approved) stop after one attempt, say
/// what to do, and hold no token.
#[test]
fn gated_refusals_stop_after_one_attempt() {
    // Each answer points at the next step: a new token, or the repo page.
    for (line, words, next) in [
        (GATED_401, "hf-login", "huggingface.co/settings/tokens"),
        (GATED_403, "no access", "huggingface.co/facebook/sam3"),
    ] {
        let data = body();
        let server = serve_with(
            data.clone(),
            Mode {
                refuse: Some(line),
                ..Mode::default()
            },
        );
        let res = gated_resource(&server.url, &data);
        let root = tmp("gated");
        let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
        failed_permanently(&state, words);
        assert_eq!(server.requests.load(Ordering::SeqCst), 1, "one attempt");
        let State::Failed {
            error, attempts, ..
        } = &state
        else {
            panic!("{state:?}")
        };
        assert_eq!(*attempts, 1);
        assert!(error.contains(next), "{error}");
        assert!(!error.contains(TOKEN), "{error}");
    }
}

/// No token at all: the 401 sends the user to the repo page first, then to `hf-login`.
#[test]
fn a_refusal_without_a_token_names_the_repo_and_the_login() {
    let data = body();
    let server = serve_with(
        data.clone(),
        Mode {
            refuse: Some(GATED_401),
            ..Mode::default()
        },
    );
    let res = gated_resource(&server.url, &data);
    let root = tmp("gated-anon");
    let mut opts = gated_opts(&root, "127.0.0.1");
    opts.hf.token = Arc::new(|| None);
    let state = run_with(opts, res, &root);
    failed_permanently(&state, "huggingface.co/facebook/sam3");
    failed_permanently(&state, "hf-login");
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    let heads = server.heads.lock_recover();
    assert!(!heads[0].to_ascii_lowercase().contains("authorization"));
}

/// The same statuses from a host that is not Hugging Face count only with the header.
#[test]
fn a_gated_header_is_a_refusal_from_any_host() {
    let data = body();
    let server = serve_with(
        data.clone(),
        Mode {
            refuse: Some(GATED_403),
            ..Mode::default()
        },
    );
    let res = gated_resource(&server.url, &data);
    let root = tmp("gated-any-host");
    let state = run_with(gated_opts(&root, "huggingface.co"), res, &root);
    failed_permanently(&state, "no access");
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
}

/// An expired signed URL: the CDN's plain 403 is an ordinary failure, retried up to the limit,
/// and the signature reaches neither the state nor the error.
#[test]
fn a_cdn_403_stays_retryable_and_hides_the_signed_url() {
    let data = body();
    let cdn = serve_with(
        data.clone(),
        Mode {
            refuse: Some("403 Forbidden"),
            ..Mode::default()
        },
    );
    let signed = format!("{}?{SIGNATURE}", cdn.url);
    let front = serve_with(
        Vec::new(),
        Mode {
            redirect_always: Some(signed),
            ..Mode::default()
        },
    );
    // `localhost` plays huggingface.co, `127.0.0.1` the CDN.
    let front_url = front.url.replace("127.0.0.1", "localhost");
    let res = gated_resource(&front_url, &data);
    let root = tmp("cdn-403");
    let state = run_with(gated_opts(&root, "localhost"), res, &root);
    match &state {
        State::Failed {
            error,
            retry_at,
            attempts,
        } => {
            assert_eq!(*retry_at, None, "gave up");
            assert_eq!(*attempts, 3, "ordinary failure: retried");
            assert!(error.contains("gave up after 3 attempts"), "{error}");
            assert!(error.contains("403"), "{error}");
            assert!(!error.contains("X-Amz"), "{error}");
            assert!(!error.contains(TOKEN), "{error}");
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(cdn.requests.load(Ordering::SeqCst), 3);
}

/// The token goes to the Hugging Face host and stops at the redirect to the CDN.
#[test]
fn the_token_does_not_cross_hosts() {
    let data = body();
    let cdn = serve(data.clone(), false);
    let front = serve_with(
        Vec::new(),
        Mode {
            redirect_always: Some(format!("{}?{SIGNATURE}", cdn.url)),
            ..Mode::default()
        },
    );
    let front_url = front.url.replace("127.0.0.1", "localhost");
    let res = gated_resource(&front_url, &data);
    let root = tmp("cross-host");
    assert_eq!(
        run_with(gated_opts(&root, "localhost"), res, &root),
        State::Installed
    );
    let sent = front.heads.lock_recover();
    assert!(sent[0].contains(&format!("Bearer {TOKEN}")), "{}", sent[0]);
    let got = cdn.heads.lock_recover();
    assert_eq!(got.len(), 1);
    assert!(!got[0].contains(TOKEN), "{}", got[0]);
    assert!(
        !got[0].to_ascii_lowercase().contains("authorization"),
        "{}",
        got[0]
    );
}

/// Same host name, other port: reqwest counts that as another host too.
#[test]
fn the_token_does_not_cross_ports() {
    let data = body();
    let cdn = serve(data.clone(), false);
    let front = serve_with(
        Vec::new(),
        Mode {
            redirect_always: Some(cdn.url.clone()),
            ..Mode::default()
        },
    );
    let res = gated_resource(&front.url, &data);
    let root = tmp("cross-port");
    assert_eq!(
        run_with(gated_opts(&root, "127.0.0.1"), res, &root),
        State::Installed
    );
    assert!(front.heads.lock_recover()[0].contains(TOKEN));
    assert!(!cdn.heads.lock_recover()[0].contains(TOKEN));
}

#[test]
fn only_gated_resources_on_the_hugging_face_host_send_a_token() {
    // An ordinary resource, on that very host.
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("plain");
    assert_eq!(
        run_with(gated_opts(&root, "127.0.0.1"), res, &root),
        State::Installed
    );
    assert!(!server.heads.lock_recover()[0].contains(TOKEN));

    // A gated resource on another host.
    let server = serve(data.clone(), false);
    let res = gated_resource(&server.url, &data);
    let root = tmp("other-host");
    assert_eq!(
        run_with(gated_opts(&root, "huggingface.co"), res, &root),
        State::Installed
    );
    assert!(!server.heads.lock_recover()[0].contains(TOKEN));
}

/// A login made between two attempts counts on the second.
#[test]
fn the_token_is_read_again_for_every_attempt() {
    let data = body();
    let server = serve(data.clone(), true);
    let res = gated_resource(&server.url, &data);
    let root = tmp("reread");
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let mut opts = gated_opts(&root, "127.0.0.1");
    opts.hf.token = Arc::new(move || {
        let n = seen.fetch_add(1, Ordering::SeqCst);
        HfToken::new(&format!("token-{n}"), hf_token::TokenSource::Saved).ok()
    });
    assert_eq!(run_with(opts, res, &root), State::Installed);
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let heads = server.heads.lock_recover();
    assert!(heads[0].contains("Bearer token-0"), "{}", heads[0]);
    assert!(heads[1].contains("Bearer token-1"), "{}", heads[1]);
}

/// A folder already holding the files is adopted by hash: no request and no token read, and
/// the wait shows as verifying.
#[test]
fn a_folder_on_disk_is_adopted_by_hash_with_no_request() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = gated_resource(&server.url, &data);
    let root = tmp("adopt");
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("test-model.onnx"), &data).unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&calls);
    let verifying = Arc::new(AtomicUsize::new(0));
    let hits = Arc::clone(&verifying);
    let mut opts = gated_opts(&root, "127.0.0.1");
    opts.hf.token = Arc::new(move || {
        seen.fetch_add(1, Ordering::SeqCst);
        None
    });
    opts.on_progress = Some(Arc::new(move |s: &Status| {
        if s.state == State::Verifying {
            hits.fetch_add(1, Ordering::SeqCst);
        }
    }));
    assert_eq!(run_with(opts, res, &root), State::Installed);
    assert_eq!(server.requests.load(Ordering::SeqCst), 0, "no request");
    assert_eq!(calls.load(Ordering::SeqCst), 0, "no token needed");
    assert_eq!(verifying.load(Ordering::SeqCst), 1);
    assert!(is_installed(res, &models));
}

/// A wrong file at the pinned size is not adopted: it goes to the download, here refused.
#[test]
fn a_wrong_file_is_not_adopted() {
    let data = body();
    let server = serve_with(
        data.clone(),
        Mode {
            refuse: Some(GATED_401),
            ..Mode::default()
        },
    );
    let res = gated_resource(&server.url, &data);
    let root = tmp("adopt-wrong");
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    std::fs::write(models.join("test-model.onnx"), vec![0u8; data.len()]).unwrap();
    let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
    failed_permanently(&state, "hf-login");
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    assert!(!is_installed(res, &models));
}

/// A redirect off https to a signed URL is refused without repeating the signature.
#[test]
fn a_refused_redirect_hides_the_signature() {
    let data = body();
    let server = serve_with(
        data.clone(),
        Mode {
            redirect_first: Some(format!("http://example.com/f?{SIGNATURE}")),
            ..Mode::default()
        },
    );
    let res = gated_resource(&server.url, &data);
    let root = tmp("redirect-signed");
    let state = run_with(gated_opts(&root, "127.0.0.1"), res, &root);
    failed_permanently(&state, "redirect");
    let State::Failed { error, .. } = &state else {
        panic!("{state:?}")
    };
    assert!(!error.contains("X-Amz"), "{error}");
}

/// The give-up text never offers a command that would answer "unknown resource".
#[test]
fn the_give_up_text_only_names_what_fetch_can_resolve() {
    let sam3 = crate::resources::catalog::autolabel_weights("sam3").unwrap();
    let here = Platform::current();
    assert!(crate::resources::catalog::find(sam3.id, here.os, here.arch).is_none());
    let advice = retry_advice(sam3);
    assert!(!advice.contains("fetch"), "{advice}");
    assert!(!advice.contains("Config page"), "{advice}");
    assert!(!advice.contains("autolabel:sam3"), "{advice}");

    let model = crate::resources::catalog::model("IPcam-general").unwrap();
    assert!(retry_advice(model).contains("fetch --resource model:IPcam-general"));

    // The weights and tools of an export have no Download button either.
    let all = crate::resources::catalog::for_platform(here.os, here.arch);
    for r in all.filter(|r| matches!(r.kind, ResourceKind::ExportModel | ResourceKind::Tool)) {
        assert_eq!(retry_advice(r), advice, "{}", r.id);
    }
}

/// RS-10: hashing stops as soon as the stop flag is set.
#[test]
fn hashing_stops_on_the_stop_flag() {
    let root = tmp("hash-stop");
    let f = root.join("big.bin");
    std::fs::write(&f, vec![7u8; 3 << 20]).unwrap();
    let stop = AtomicBool::new(false);
    assert_eq!(
        sha256_file_until(&f, &stop).unwrap(),
        sha256_file(&f).unwrap()
    );
    stop.store(true, Ordering::SeqCst);
    let e = sha256_file_until(&f, &stop).unwrap_err();
    assert!(format!("{e:#}").contains("cancelled"), "{e:#}");
}

#[test]
fn fetch_command_adds_allow_large_for_large_resources() {
    let data = body();
    let small = model_resource("https://x/y", &data, None);
    assert_eq!(
        fetch_command(small),
        "blue-onyx-prism fetch --resource model:test-model"
    );
    let mut part = small.parts[0];
    part.size = crate::resources::catalog::LARGE_DOWNLOAD_BYTES + 1;
    let large: &'static Resource = Box::leak(Box::new(Resource {
        parts: Box::leak(vec![part].into_boxed_slice()),
        ..*small
    }));
    assert!(fetch_command(large).ends_with(" --allow-large"));
}

/// A served ONNX Runtime archive (a catalog entry with its one part pointed at `url`).
fn runtime_resource(url: &str, archive: &[u8]) -> &'static Resource {
    let base =
        crate::resources::catalog::onnxruntime("linux", "x86_64", crate::resources::Flavor::Cpu)
            .unwrap();
    let part = Part {
        url: leak(url.to_string()),
        sha256: leak(sha_hex(archive)),
        size: archive.len() as u64,
        ..base.parts[0]
    };
    Box::leak(Box::new(Resource {
        parts: Box::leak(vec![part].into_boxed_slice()),
        ..*base
    }))
}

/// A package shaped like the catalog's (the `Microsoft.ML.OnnxRuntime` NuGet) holding one
/// Linux x64 ONNX Runtime library of `content`.
fn runtime_archive(content: &[u8]) -> Vec<u8> {
    use std::io::Write;
    let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    z.start_file(
        "runtimes/linux-x64/native/libonnxruntime.so",
        zip::write::SimpleFileOptions::default(),
    )
    .unwrap();
    z.write_all(content).unwrap();
    z.finish().unwrap().into_inner()
}

/// R6: a runtime library gone or cut short while `.installed.json` stays is no install: the
/// same Download fetches it again, also on a manager that remembers it as Installed.
#[test]
fn a_runtime_that_lost_a_file_is_downloaded_again() {
    const LIBRARY: &[u8] = b"the runtime library";
    let archive = runtime_archive(LIBRARY);
    let server = serve(archive.clone(), false);
    let res = runtime_resource(&server.url, &archive);
    let root = tmp("repair");
    let dir = root.join("onnxruntime/cpu");
    let library = dir.join("libonnxruntime.so");
    let m = Manager::start(ManagerOptions::new(root.to_path_buf()));
    let install = || {
        let key = m.enqueue(Job::new(res, &root));
        let done = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(20)));
        assert_eq!(done[0].state, State::Installed, "{done:?}");
    };
    install();
    assert!(is_installed(res, &dir));
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    install();
    assert_eq!(server.requests.load(Ordering::SeqCst), 1, "nothing to do");

    std::fs::remove_file(&library).unwrap();
    assert!(!is_installed(res, &dir), "a listed file is gone");
    assert_eq!(
        install_damage(&dir.join(MANIFEST_FILE), &dir).as_deref(),
        Some("libonnxruntime.so is missing")
    );
    install();
    assert_eq!(std::fs::read(&library).unwrap(), LIBRARY);
    assert_eq!(server.requests.load(Ordering::SeqCst), 2);

    std::fs::write(&library, b"cut").unwrap();
    assert!(!is_installed(res, &dir), "a listed file has another size");
    let damage = install_damage(&dir.join(MANIFEST_FILE), &dir).unwrap();
    assert!(
        damage.contains("3 bytes") && damage.contains(&format!("{} bytes", LIBRARY.len())),
        "{damage}"
    );
    install();
    assert_eq!(std::fs::read(&library).unwrap(), LIBRARY);
    assert_eq!(server.requests.load(Ordering::SeqCst), 3);

    // What an install does not list does not matter.
    std::fs::write(dir.join("notes.txt"), b"mine").unwrap();
    assert!(is_installed(res, &dir));
    m.shutdown();
}

/// RA resources-11: an update staged beside an install that is gone (deleted by hand) is no
/// install: the download runs, installs, and the stale staged copy goes. `keep_downloads`
/// marks the archive it keeps.
#[test]
fn a_staged_update_without_its_install_is_downloaded_again() {
    const LIBRARY: &[u8] = b"the runtime library";
    let archive = runtime_archive(LIBRARY);
    let server = serve(archive.clone(), false);
    let res = runtime_resource(&server.url, &archive);
    let root = tmp("pending-alone");
    let dir = root.join(res.dest);
    let pending = super::super::in_use::pending_dir(&dir).unwrap();
    std::fs::create_dir_all(&pending).unwrap();
    std::fs::write(pending.join("lib.bin"), b"x").unwrap();
    let m = Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: vec!["lib.bin".into()],
    };
    write_manifest(&pending.join(MANIFEST_FILE), &m, &pending).unwrap();
    let mut job = Job::new(res, &root);
    job.keep_downloads = true;
    let st = install_all(ManagerOptions::new(root.to_path_buf()), vec![job]).unwrap();
    assert_eq!(st[0].state, State::Installed);
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    assert_eq!(
        std::fs::read(dir.join("libonnxruntime.so")).unwrap(),
        LIBRARY
    );
    assert!(!pending.exists());
    let kept = root.join(DOWNLOADS_DIR).join(res.parts[0].file_name);
    assert!(kept.is_file());
    assert!(super::super::leftovers::keep_marker(&kept).is_file());
}

/// Manifests from before the sizes: every listed file must exist, any size goes; one that
/// lists no files stays as trusted as it always was.
#[test]
fn older_manifests_check_what_they_can() {
    let res =
        crate::resources::catalog::onnxruntime("linux", "x86_64", crate::resources::Flavor::Cpu)
            .unwrap();
    let dir = tmp("old-manifest");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(MANIFEST_FILE);
    let manifest = |files: Vec<&str>| {
        serde_json::to_vec(&Manifest {
            id: res.id.to_string(),
            version: res.version.to_string(),
            sha256: Vec::new(),
            files: files.into_iter().map(str::to_string).collect(),
        })
        .unwrap()
    };
    std::fs::write(&path, manifest(vec![])).unwrap();
    assert!(is_installed(res, &dir), "no files listed");
    std::fs::write(&path, manifest(vec!["lib.so", "sub/x.txt"])).unwrap();
    assert!(!is_installed(res, &dir));
    std::fs::write(dir.join("lib.so"), b"any").unwrap();
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    std::fs::write(dir.join("sub/x.txt"), b"size").unwrap();
    assert!(is_installed(res, &dir));
    assert_eq!(install_damage(&path, &dir), None);
    assert_eq!(install_damage(&dir.join("absent.json"), &dir), None);
}

/// The sizes are extra data in the file: [`read_manifest`] and the older struct read it, an
/// entry for a file a model install does not hold is skipped when written, and a model file
/// is checked like a runtime's.
#[test]
fn manifests_record_the_sizes_of_their_files() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("sizes");
    let models = root.join("models");
    install_all(
        ManagerOptions::new(root.to_path_buf()),
        vec![Job::into_dir(res, models.clone())],
    )
    .unwrap();
    let path = manifest_path(res, &models);
    let stored: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(stored["sizes"]["test-model.onnx"], data.len());
    assert_eq!(
        stored["id"], res.id,
        "the manifest's fields stay at the top"
    );
    assert_eq!(read_manifest(&path).unwrap().files, ["test-model.onnx"]);
    std::fs::write(models.join("test-model.onnx"), b"short").unwrap();
    assert!(!is_installed(res, &models));
}

/// An ONNX Runtime archive from local files: extracted into staging, swapped into place,
/// manifest + flavor.txt written, marked active; a second install replaces the first.
#[test]
fn local_archive_install_and_swap() {
    let root = tmp("swap");
    // The catalog's Linux CPU package is the multi-platform `Microsoft.ML.OnnxRuntime` NuGet.
    let archive = root.join("ort.nupkg");
    let make = |content: &[u8]| {
        use std::io::Write;
        let f = std::fs::File::create(&archive).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default();
        for (name, data) in [
            ("runtimes/linux-x64/native/libonnxruntime.so", content),
            ("runtimes/win-x64/native/onnxruntime.dll", b"other platform"),
        ] {
            z.start_file(name, opts).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap();
    };
    let res =
        crate::resources::catalog::onnxruntime("linux", "x86_64", crate::resources::Flavor::Cpu)
            .unwrap();
    assert_eq!(res.platform, Some(Platform::LINUX_X64));
    let job = || Job {
        local_archives: Some(vec![archive.clone()]),
        activate_ort: true,
        ..Job::new(res, &root)
    };
    make(b"v1");
    install_all(ManagerOptions::new(root.to_path_buf()), vec![job()]).unwrap();
    let dir = root.join("onnxruntime/cpu");
    assert_eq!(std::fs::read(dir.join("libonnxruntime.so")).unwrap(), b"v1");
    assert_eq!(
        std::fs::read_to_string(dir.join("flavor.txt"))
            .unwrap()
            .trim(),
        "cpu"
    );
    let man = read_manifest(&dir.join(MANIFEST_FILE)).unwrap();
    assert_eq!(man.id, "onnxruntime-cpu");
    assert!(man.files.contains(&"libonnxruntime.so".to_string()));
    assert!(
        !dir.join("onnxruntime.dll").exists(),
        "only linux-x64 is taken"
    );
    assert_eq!(
        crate::backend::libs::read_active_flavor(&root.join("onnxruntime")).as_deref(),
        Some("cpu")
    );
    assert!(
        super::super::exclusively_ours(&dir, res.id),
        "a fresh install is ours alone, so the next one swaps it"
    );
    assert!(!is_merged(&dir.join(MANIFEST_FILE)));
    make(b"v2");
    install_all(ManagerOptions::new(root.to_path_buf()), vec![job()]).unwrap();
    assert_eq!(std::fs::read(dir.join("libonnxruntime.so")).unwrap(), b"v2");
    assert!(!is_merged(&dir.join(MANIFEST_FILE)), "swapped, not merged");
    let leftovers: Vec<_> = std::fs::read_dir(root.join("onnxruntime"))
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        // The in-use lock stays (see `in_use`); nothing else.
        .filter(|n| n.starts_with('.') && n != ".cpu.in-use")
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");
}

/// QA-025: an ONNX Runtime installed twice (a pin bump) into a user `--dir` that holds other
/// files is merged both times: the user's files stay, the library is updated, and the
/// manifest says the install was merged.
#[test]
fn a_second_install_into_a_user_dir_keeps_its_files() {
    let root = crate::test_dirs::TempDir::new("mgr-user-dir");
    let user = root.join("shared");
    std::fs::create_dir_all(user.join("mine")).unwrap();
    std::fs::write(user.join("keep.txt"), b"mine").unwrap();
    std::fs::write(user.join("mine").join("notes.txt"), b"mine too").unwrap();
    let install = |content: &[u8], version: &'static str| {
        let archive = runtime_archive(content);
        let server = serve(archive.clone(), false);
        let res: &'static Resource = Box::leak(Box::new(Resource {
            version,
            ..*runtime_resource(&server.url, &archive)
        }));
        install_all(
            ManagerOptions::new(&*root),
            vec![Job::into_dir(res, user.clone())],
        )
        .unwrap();
        res
    };
    install(b"v1", "1");
    assert_eq!(
        std::fs::read(user.join("libonnxruntime.so")).unwrap(),
        b"v1"
    );
    assert!(is_merged(&user.join(MANIFEST_FILE)));
    let res = install(b"v2", "2");
    assert_eq!(
        std::fs::read(user.join("libonnxruntime.so")).unwrap(),
        b"v2"
    );
    assert_eq!(std::fs::read(user.join("keep.txt")).unwrap(), b"mine");
    assert!(user.join("mine").join("notes.txt").is_file());
    assert!(is_installed(res, &user));
    assert!(!super::super::exclusively_ours(&user, res.id));
}

/// QA-145 (resources-20): an ONNX Runtime merged into a shared folder that holds another
/// flavor's install: the old flavor's libraries and markers go first (flavors never mix),
/// everything else in the folder stays, and the manifest lists the new files. A second
/// install merges again (the user's files survive; a swap would have dropped them, and
/// leaves an `.<name>.old-<pid>` folder on the way).
#[test]
fn merge_into_a_shared_dir_keeps_foreign_files_and_drops_old_ort_libs() {
    let root = crate::test_dirs::TempDir::new("mgr-shared-ort");
    let shared = root.join("shared");
    std::fs::create_dir_all(shared.join("mine")).unwrap();
    let foreign = [
        "keep.txt",
        "libfoo.so",
        "onnxruntime.txt",
        "mine/libonnxruntime.so.1.20",
    ];
    for f in foreign {
        std::fs::write(shared.join(f), b"mine").unwrap();
    }
    let old_ort = [
        "libonnxruntime.so.1.20",
        "libonnxruntime_providers_cuda.so",
        "flavor.txt",
        "VERSION",
    ];
    for f in old_ort {
        std::fs::write(shared.join(f), b"old cuda install").unwrap();
    }
    let install = |content: &[u8], version: &'static str| {
        let archive = runtime_archive(content);
        let server = serve(archive.clone(), false);
        let res: &'static Resource = Box::leak(Box::new(Resource {
            version,
            ..*runtime_resource(&server.url, &archive)
        }));
        install_all(
            ManagerOptions::new(&*root),
            vec![Job::into_dir(res, shared.clone())],
        )
        .unwrap();
        res
    };
    let res = install(b"v1", "1");
    for f in old_ort.iter().filter(|f| f.starts_with("lib")) {
        assert!(!shared.join(f).exists(), "{f} of the old flavor is gone");
    }
    for f in foreign {
        assert_eq!(std::fs::read(shared.join(f)).unwrap(), b"mine", "{f}");
    }
    assert_eq!(
        std::fs::read_to_string(shared.join("flavor.txt"))
            .unwrap()
            .trim(),
        "cpu"
    );
    let manifest = shared.join(MANIFEST_FILE);
    assert!(is_merged(&manifest));
    let files = read_manifest(&manifest).unwrap().files;
    for f in ["libonnxruntime.so", "flavor.txt", "VERSION"] {
        assert!(files.iter().any(|x| x == f), "{f} in {files:?}");
    }
    assert!(
        !files.iter().any(|x| foreign.contains(&x.as_str())),
        "{files:?}"
    );
    assert!(is_installed(res, &shared));

    let res = install(b"v2", "2");
    assert_eq!(
        std::fs::read(shared.join("libonnxruntime.so")).unwrap(),
        b"v2"
    );
    for f in foreign {
        assert_eq!(std::fs::read(shared.join(f)).unwrap(), b"mine", "{f}");
    }
    assert!(is_merged(&manifest), "merged again, never swapped");
    assert!(is_installed(res, &shared));
    let aside: Vec<String> = std::fs::read_dir(&*root)
        .unwrap()
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        // The in-use lock stays (see `in_use`); nothing else.
        .filter(|n| n.starts_with(".shared.") && n != ".shared.in-use")
        .collect();
    assert!(aside.is_empty(), "no swap left a folder aside: {aside:?}");
}

/// QA-025: the merge flag alone keeps a directory from being replaced as a whole: an install
/// into a folder that was there before (empty) is merged, and stays "not ours alone" although
/// it holds only our files; without the flag the same content is ours.
#[test]
fn an_install_into_an_existing_folder_is_never_ours_alone() {
    let root = crate::test_dirs::TempDir::new("mgr-merged-flag");
    let archive = runtime_archive(b"lib");
    let server = serve(archive.clone(), false);
    let res = runtime_resource(&server.url, &archive);
    let user = root.join("existing");
    std::fs::create_dir_all(&user).unwrap();
    install_all(
        ManagerOptions::new(&*root),
        vec![Job::into_dir(res, user.clone())],
    )
    .unwrap();
    let path = user.join(MANIFEST_FILE);
    assert!(is_merged(&path));
    assert!(!super::super::exclusively_ours(&user, res.id));
    let stored: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
    assert_eq!(stored["merged"], true);
    assert_eq!(read_manifest(&path).unwrap().id, res.id, "still readable");
    // The same files under a manifest without the flag (an older one) are ours alone.
    let m = read_manifest(&path).unwrap();
    write_manifest(&path, &m, &user).unwrap();
    assert!(super::super::exclusively_ours(&user, res.id));
    // Folder litter does not make it anyone else's; another file does.
    std::fs::write(user.join(".DS_Store"), b"x").unwrap();
    std::fs::write(user.join("libonnxruntime.so.partial"), b"x").unwrap();
    assert!(super::super::exclusively_ours(&user, res.id));
    assert!(!super::super::exclusively_ours(&user, "onnxruntime-cuda"));
    std::fs::write(user.join("keep.txt"), b"mine").unwrap();
    assert!(!super::super::exclusively_ours(&user, res.id));
}

/// QA-025: `setup-openvino --dest <dir> --archive` reinstalls every time (a local archive
/// skips the "installed" check); into a folder holding other files both runs merge.
#[test]
fn a_local_openvino_archive_twice_into_a_user_dir_keeps_its_files() {
    let root = crate::test_dirs::TempDir::new("mgr-ov-dest");
    let archive = root.join("openvino.tgz");
    let make = |content: &[u8]| {
        let f = std::fs::File::create(&archive).unwrap();
        let gz = flate2::write::GzEncoder::new(f, flate2::Compression::fast());
        let mut tar = tar::Builder::new(gz);
        let mut h = tar::Header::new_gnu();
        h.set_size(content.len() as u64);
        h.set_mode(0o644);
        h.set_cksum();
        tar.append_data(
            &mut h,
            "openvino_toolkit/runtime/lib/intel64/libopenvino_c.so.2026.4.0",
            content,
        )
        .unwrap();
        tar.into_inner().unwrap().finish().unwrap();
    };
    let res = crate::resources::catalog::openvino_runtime("linux", "x86_64").unwrap();
    let dest = root.join("dest");
    std::fs::create_dir_all(&dest).unwrap();
    std::fs::write(dest.join("keep.txt"), b"mine").unwrap();
    let lib = dest
        .join("runtime")
        .join("lib")
        .join("intel64")
        .join("libopenvino_c.so.2026.4.0");
    for content in [b"v1", b"v2"] {
        make(content);
        let job = Job {
            local_archives: Some(vec![archive.clone()]),
            ..Job::into_dir(res, dest.clone())
        };
        install_all(ManagerOptions::new(&*root), vec![job]).unwrap();
        assert_eq!(std::fs::read(&lib).unwrap(), content);
        assert_eq!(std::fs::read(dest.join("keep.txt")).unwrap(), b"mine");
    }
    assert!(is_merged(&dest.join(MANIFEST_FILE)));
}

/// Wait until `key`'s state passes `pred` (or fail after 30 s).
fn wait_state(m: &Manager, key: &str, what: &str, pred: impl Fn(&State) -> bool) -> State {
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        if let Some(st) = m.status(key)
            && pred(&st.state)
        {
            return st.state;
        }
        assert!(Instant::now() < until, "{what}: {:?}", m.status(key));
        std::thread::sleep(Duration::from_millis(10));
    }
}

fn is_cancelled(state: &State) -> bool {
    matches!(state, State::Failed { error, retry_at: None, .. } if error == CANCELLED)
}

/// RA resources-4: cancelling the running download stops it at the next chunk (long before
/// the slow link would finish), keeps the `.partial`, and a later enqueue resumes it.
#[test]
fn cancel_stops_the_running_download_and_keeps_the_partial() {
    let data = body();
    // 74 pieces of 4 KiB, 100 ms apart: ~7 s for the whole file.
    let server = serve_with(
        data.clone(),
        Mode {
            drip: Some(Duration::from_millis(100)),
            ..Mode::default()
        },
    );
    let res = model_resource(&server.url, &data, None);
    let root = tmp("cancel-running");
    let m = Manager::start(ManagerOptions {
        retry: true,
        ..ManagerOptions::new(root.to_path_buf())
    });
    let dir = root.join("models");
    let key = m.enqueue(Job::into_dir(res, dir.clone()));
    wait_state(
        &m,
        &key,
        "downloading",
        |s| matches!(s, State::Downloading { bytes, .. } if *bytes > 0),
    );
    let t = Instant::now();
    assert!(m.cancel(&key));
    let st = wait_state(&m, &key, "cancelled", |s| s.is_final());
    assert!(is_cancelled(&st), "{st:?}");
    assert!(t.elapsed() < Duration::from_secs(3), "{:?}", t.elapsed());
    let partial = dir.join("test-model.onnx.partial");
    let kept = std::fs::metadata(&partial).map(|m| m.len()).unwrap_or(0);
    assert!(kept > 0 && kept < data.len() as u64, "{kept}");
    // Nothing to cancel any more, and nothing retries it.
    assert!(!m.cancel(&key));
    std::thread::sleep(Duration::from_millis(300));
    assert!(is_cancelled(&m.status(&key).unwrap().state));
    // Queued again it resumes and installs.
    m.enqueue(Job::into_dir(res, dir.clone()));
    let st = m.wait(std::slice::from_ref(&key), Some(Duration::from_secs(60)));
    assert_eq!(st[0].state, State::Installed, "{st:?}");
    assert!(server.ranged.load(Ordering::SeqCst) >= 1);
    assert_eq!(std::fs::read(dir.join("test-model.onnx")).unwrap(), data);
    m.shutdown();
}

/// R5: a cancelled download that is asked for again while it still stops runs again, and nobody hears
/// that it was cancelled. Cancelled once more by then, it stays so.
#[test]
fn a_download_asked_for_again_while_it_stops_runs_again() {
    let limit = Duration::from_secs(20);
    for cancelled_again in [false, true] {
        let data = body();
        let server = serve(data.clone(), false);
        let res = model_resource(&server.url, &data, None);
        let root = tmp("cancel-again");
        let (seen, downloading) = crossbeam_channel::unbounded();
        let (go, gate) = crossbeam_channel::bounded::<()>(0);
        let mut opts = ManagerOptions::new(root.to_path_buf());
        opts.on_progress = Some(Arc::new(move |s: &Status| {
            if matches!(s.state, State::Downloading { .. }) {
                let _ = seen.send(());
                // Until `go` is dropped.
                let _ = gate.recv();
            }
        }));
        let m = Manager::start(opts);
        let events = m.subscribe();
        let job = || Job::into_dir(res, root.join("models"));
        let key = m.enqueue(job());
        downloading.recv_timeout(limit).unwrap();
        assert!(m.cancel(&key));
        m.enqueue(job());
        if cancelled_again {
            assert!(m.cancel(&key));
        }
        drop(go);
        let first = events.recv_timeout(limit).unwrap();
        let installed = matches!(first, Event::Installed { .. });
        assert_eq!(installed, !cancelled_again, "{first:?}");
        let state = m.status(&key).unwrap().state;
        assert_eq!(is_cancelled(&state), cancelled_again, "{state:?}");
        m.shutdown();
    }
}

/// A dead port: every attempt fails, retried after `backoff`. Returns the port and the
/// number of connections it saw.
fn dead_port() -> (u16, Arc<AtomicUsize>) {
    let dead = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = dead.local_addr().unwrap().port();
    let seen = Arc::new(AtomicUsize::new(0));
    let n = seen.clone();
    std::thread::spawn(move || {
        for stream in dead.incoming() {
            n.fetch_add(1, Ordering::SeqCst);
            drop(stream);
        }
    });
    (port, seen)
}

/// RA resources-4: a cancelled retry is never attempted again.
#[test]
fn cancel_stops_the_retries() {
    let (port, seen) = dead_port();
    let data = body();
    let res = model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None);
    let root = tmp("cancel-retry");
    let m = Manager::start(ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(300),
        ..ManagerOptions::new(root.to_path_buf())
    });
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    wait_state(&m, &key, "retrying", |s| {
        matches!(
            s,
            State::Failed {
                retry_at: Some(_),
                ..
            }
        )
    });
    assert!(m.cancel(&key));
    assert!(is_cancelled(&m.status(&key).unwrap().state));
    let tried = seen.load(Ordering::SeqCst);
    std::thread::sleep(Duration::from_millis(1200));
    assert_eq!(
        seen.load(Ordering::SeqCst),
        tried,
        "retried after the cancel"
    );
    assert!(is_cancelled(&m.status(&key).unwrap().state));
    m.shutdown();
}

/// A cancel at the moment a retry comes due: the download ends as cancelled, not as queued, which it would
/// stay for ever.
#[test]
fn a_cancel_while_a_retry_comes_due_is_kept() {
    let limit = Duration::from_secs(20);
    let (port, _) = dead_port();
    let data = body();
    let res = model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None);
    let root = tmp("cancel-due");
    let manager: Arc<std::sync::OnceLock<Arc<Manager>>> = Arc::default();
    let (to_cancel, queued) = (manager.clone(), AtomicUsize::new(0));
    let m = Arc::new(Manager::start(ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_millis(20),
        // Called before the state is there for others to read.
        on_progress: Some(Arc::new(move |s: &Status| {
            if s.state != State::Queued || queued.fetch_add(1, Ordering::SeqCst) != 1 {
                return;
            }
            let m = to_cancel.get().unwrap().clone();
            let key = s.key.clone();
            let cancel = std::thread::spawn(move || m.cancel(&key));
            // Time for a cancel that nothing holds up.
            let t = Instant::now();
            while !cancel.is_finished() && t.elapsed() < Duration::from_millis(500) {
                std::thread::sleep(Duration::from_millis(5));
            }
        })),
        ..ManagerOptions::new(root.to_path_buf())
    }));
    assert!(manager.set(m.clone()).is_ok());
    let events = m.subscribe();
    let key = m.enqueue(Job::into_dir(res, root.join("models")));
    loop {
        // The first try fails, then the retry is cancelled.
        if let Event::Failed { retry_at: None, .. } = events.recv_timeout(limit).unwrap() {
            break;
        }
    }
    // Waits for the worker, which may still store the state it was at.
    m.shutdown();
    let state = m.status(&key).unwrap().state;
    assert!(is_cancelled(&state), "{state:?}");
}

/// A waiter's give-up cancels only a job nobody else wants: not while another waiter or a
/// plain enqueue (a Download button) wants it, and dropping a waiter cancels nothing.
#[test]
fn a_waiter_gives_up_only_its_own_job() {
    let (port, _) = dead_port();
    let data = body();
    let res = model_resource(&format!("http://127.0.0.1:{port}/gone"), &data, None);
    let root = tmp("waiters");
    let m = Manager::start(ManagerOptions {
        retry: true,
        backoff: |_| Duration::from_secs(60),
        ..ManagerOptions::new(root.to_path_buf())
    });
    let job = || Job::into_dir(res, root.join("models"));
    let live = |key: &str| !m.status(key).unwrap().state.is_final();
    // Two waiters: the first give-up leaves it to the second.
    let a = m.enqueue_waiting(job());
    let b = m.enqueue_waiting(job());
    let key = a.key().to_string();
    assert!(!a.give_up());
    assert!(live(&key));
    assert!(b.give_up());
    assert!(is_cancelled(&m.status(&key).unwrap().state));
    // A plain enqueue pins it: a waiter's give-up does not cancel it.
    let w = m.enqueue_waiting(job());
    m.enqueue(job());
    assert!(!w.give_up());
    assert!(live(&key));
    assert!(m.cancel(&key));
    // Dropped without a give-up: nothing is cancelled.
    let w = m.enqueue_waiting(job());
    drop(w);
    assert!(live(&key));
    m.shutdown();
}

/// Links planted at the names a download writes: the lock refuses, the manifest's temporary
/// file and the keep marker replace the link; what a link names stays as it was.
#[cfg(unix)]
#[test]
fn a_download_never_writes_through_a_planted_link() {
    let d = tmp("links");
    let target = d.join("theirs");
    let plant = |name: &str| {
        let at = d.join(name);
        std::os::unix::fs::symlink(&target, &at).unwrap();
        at
    };
    let unchanged = |what: &str| {
        assert_eq!(std::fs::read(&target).unwrap(), b"keep me", "{what}");
    };
    std::fs::write(&target, b"keep me").unwrap();

    plant(LOCK_FILE);
    let e = format!("{:#}", DownloadLock::try_acquire(&d).unwrap_err());
    assert!(e.contains("is a link"), "{e}");
    unchanged("the lock");

    let manifest = d.join(MANIFEST_FILE);
    plant(&format!("{MANIFEST_FILE}.tmp"));
    let m = Manifest {
        id: "x".into(),
        version: "1".into(),
        sha256: Vec::new(),
        files: Vec::new(),
    };
    write_manifest(&manifest, &m, &d).unwrap();
    unchanged("the manifest");
    assert!(std::fs::symlink_metadata(&manifest).unwrap().is_file());

    let keep = plant("a.zip.keep");
    super::super::leftovers::write_keep_marker(&keep).unwrap();
    unchanged("the keep marker");
}

/// A planted `.partial` link is replaced by a file of our own; its target is neither resumed
/// nor overwritten.
#[cfg(unix)]
#[test]
fn a_partial_that_is_a_link_is_downloaded_afresh() {
    let d = tmp("partial-link");
    let target = d.join("theirs");
    std::fs::write(&target, b"keep me").unwrap();
    let partial = d.join("m.onnx.partial");
    std::os::unix::fs::symlink(&target, &partial).unwrap();
    let (mut f, have) = open_partial(&partial, false).unwrap();
    f.write_all(b"model").unwrap();
    assert_eq!(have, 0);
    assert_eq!(std::fs::read(&target).unwrap(), b"keep me");
    assert_eq!(std::fs::read(&partial).unwrap(), b"model");
}

/// A model resource of two files on one server: `pair.onnx` and `pair.yaml`.
fn pair_resource(url: &str, onnx: &[u8], yaml: &[u8]) -> &'static Resource {
    let part = |data: &[u8], file_name| Part {
        url: leak(url.to_string()),
        sha256: leak(sha_hex(data)),
        size: data.len() as u64,
        file_name,
        archive: None,
        layout: Layout::File,
    };
    Box::leak(Box::new(Resource {
        id: "model:pair",
        parts: Box::leak(Box::new([part(onnx, "pair.onnx"), part(yaml, "pair.yaml")])),
        provides: Provides::Model {
            name: "pair",
            family: ModelFamilyKind::Yolo5,
        },
        ..*model_resource("", b"", None)
    }))
}

/// Our manifest in `dir` for the files of `res` with these contents, an older version.
fn older_install(res: &Resource, dir: &Path, contents: &[&[u8]]) {
    for (p, bytes) in res.parts.iter().zip(contents) {
        std::fs::write(dir.join(p.file_name), bytes).unwrap();
    }
    let m = Manifest {
        id: res.id.into(),
        version: "0".into(),
        sha256: contents.iter().map(|b| sha_hex(b)).collect(),
        files: res.parts.iter().map(|p| p.file_name.into()).collect(),
    };
    write_manifest(&manifest_path(res, dir), &m, dir).unwrap();
}

/// Every file in `dir` with its bytes.
fn contents(dir: &Path) -> BTreeMap<String, Vec<u8>> {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            (name, std::fs::read(e.path()).unwrap_or_default())
        })
        .collect()
}

const OWN: &[u8] = b"a model somebody trained";
const OWN_YAML: &[u8] = b"names: [heron]\n";
const YAML: &[u8] = b"names: [person, cat]\n";

/// N113: a model download never touches a file that is not ours. It fails before the first request,
/// once, and names the file and those that belong to it.
#[test]
fn a_file_that_is_not_ours_stops_a_model_download() {
    let data = body();
    let server = serve(data.clone(), false);
    let single = model_resource(&server.url, &data, None);
    let pair = pair_resource(&server.url, &data, YAML);
    // What is there, the file that is named, the files to rename.
    type Case<'a> = (&'static Resource, &'a [&'a str], &'a str, &'a str);
    let cases: [Case<'_>; 9] = [
        (single, &["onnx"], "onnx", "test-model.onnx."),
        (
            single,
            &["onnx", "yaml", "provenance.json"],
            "onnx",
            "test-model.onnx, test-model.yaml, test-model.provenance.json.",
        ),
        (
            single,
            &["provenance.json"],
            "provenance.json",
            " Rename or delete test-model.provenance.json, then download again.",
        ),
        (
            single,
            &["yaml", "provenance.json"],
            "provenance.json",
            " Rename or delete test-model.yaml and test-model.provenance.json, then download again. To",
        ),
        (
            single,
            &["onnx", "yaml", "xml"],
            "onnx",
            "test-model.onnx. Copy test-model.yaml to that name",
        ),
        (pair, &["onnx"], "onnx", "pair.onnx."),
        (
            pair,
            &["yaml"],
            "yaml",
            " Rename or delete pair.yaml, then download again. To go on using your class file, enter",
        ),
        (
            pair,
            &["onnx", "yaml", "provenance.json"],
            "onnx",
            "pair.onnx, pair.yaml, pair.provenance.json.",
        ),
        (
            pair,
            &["xml", "bin", "yaml"],
            "yaml",
            "pair.xml, pair.bin, pair.yaml.",
        ),
    ];
    for (res, there, named, renamed) in cases {
        let root = tmp("not-ours");
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let stem = res.model_name().unwrap();
        for ext in there {
            let bytes = if *ext == "yaml" { OWN_YAML } else { OWN };
            std::fs::write(dir.join(format!("{stem}.{ext}")), bytes).unwrap();
        }
        let before = contents(&dir);
        let mut opts = gated_opts(&root, "127.0.0.1");
        let events = opts.subscribers.subscribe();
        opts.max_attempts = None;
        let state = run_with(opts, res, &root);
        let file = dir.join(format!("{stem}.{named}"));
        failed_permanently(&state, &format!("{} is not the cat", file.display()));
        failed_permanently(&state, renamed);
        assert_eq!(contents(&dir), before);
        // Once: no retry, so no loop.
        assert!(matches!(events.try_recv(), Ok(Event::Failed { .. })));
        assert!(events.try_recv().is_err());
    }
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
}

/// N113: a folder or a link to nothing at the model's place is not ours either.
#[cfg(unix)]
#[test]
fn a_folder_or_a_dead_link_stops_a_model_download() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    for folder in [true, false] {
        let root = tmp("not-a-file");
        let file = root.join("models/test-model.onnx");
        std::fs::create_dir_all(file.parent().unwrap()).unwrap();
        if folder {
            std::fs::create_dir(&file).unwrap();
        } else {
            std::os::unix::fs::symlink("unplugged/best.onnx", &file).unwrap();
        }
        failed_permanently(&run_once(res, &root), "is not the catalog's file");
        assert_eq!(file.is_dir(), folder);
        assert_eq!(file.is_symlink(), !folder);
    }
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
}

/// N113: an update replaces what an older pin put there; with a class file somebody edited (of the
/// same size here) it stops, and the old model stays whole.
#[test]
fn an_update_stops_at_an_edited_class_file() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = pair_resource(&server.url, &data, YAML);
    let old: [&[u8]; 2] = [b"our older model", b"names: [person, dog]\n"];
    for edited in [false, true] {
        let root = tmp("not-ours-update");
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        older_install(res, &dir, &old);
        // Complete, so that the update needs no request.
        std::fs::write(dir.join("pair.onnx.partial"), &data).unwrap();
        std::fs::write(dir.join("pair.yaml.partial"), YAML).unwrap();
        if edited {
            std::fs::write(dir.join("pair.yaml"), b"names: [person, fox]\n").unwrap();
        }
        let before = contents(&dir);
        let state = run_once(res, &root);
        if edited {
            failed_permanently(&state, "pair.yaml is not the catalog's file");
            assert_eq!(contents(&dir), before);
        } else {
            assert_eq!(state, State::Installed);
            assert_eq!(std::fs::read(dir.join("pair.onnx")).unwrap(), data);
            assert_eq!(std::fs::read(dir.join("pair.yaml")).unwrap(), YAML);
        }
    }
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
}

/// N113: a file that came during the download stops it too, before anything is in place.
#[test]
fn a_file_that_comes_during_the_download_is_not_replaced() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = pair_resource(&server.url, &data, YAML);
    let root = tmp("not-ours-late");
    let dir = root.join("models");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("pair.yaml.partial"), YAML).unwrap();
    let late = dir.join("pair.yaml");
    let mut opts = ManagerOptions::new(root.to_path_buf());
    let put = late.clone();
    opts.on_progress = Some(Arc::new(move |s: &Status| {
        if s.state == State::Verifying {
            std::fs::write(&put, OWN_YAML).unwrap();
        }
    }));
    let state = run_with(opts, res, &root);
    failed_permanently(&state, "pair.yaml is not the catalog's file");
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    assert_eq!(std::fs::read(&late).unwrap(), OWN_YAML);
    assert!(!dir.join("pair.onnx").exists());
}

/// N113: one refusal does not stop the other downloads of a command (`fetch`, `download-models`),
/// and its error still tells of it.
#[test]
fn a_refused_model_does_not_stop_the_others() {
    let data = body();
    let server = serve(data.clone(), false);
    let refused = pair_resource(&server.url, &data, YAML);
    let other = model_resource(&server.url, &data, None);
    let root = tmp("not-ours-others");
    let dir = root.join("models");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("pair.onnx"), OWN).unwrap();
    let jobs = [refused, other].map(|r| Job::into_dir(r, dir.clone()));
    let opts = ManagerOptions::new(root.to_path_buf());
    let (statuses, end) = install_each(opts, jobs.to_vec());
    let of = |id: &str| &statuses.iter().find(|s| s.id == id).unwrap().state;
    assert_eq!(of(other.id), &State::Installed);
    failed_permanently(of(refused.id), "pair.onnx is not the catalog's file");
    let e = end.unwrap_err().to_string();
    assert!(e.starts_with("model:pair: "), "{e}");
    assert!(e.contains("pair.onnx is not the catalog's file"), "{e}");
    assert!(!e.contains(other.id), "{e}");
    assert!(is_installed(other, &dir));
    assert_eq!(std::fs::read(dir.join("pair.onnx")).unwrap(), OWN);
}

/// An empty file (a power cut) is nobody's model, and a damaged benchmark image is no model, nor are the
/// weights of an export, which lie in a folder of ours: all are replaced.
#[test]
fn an_empty_model_and_a_damaged_image_are_replaced() {
    let data = body();
    let server = serve(data.clone(), false);
    let model = model_resource(&server.url, &data, None);
    let image: &'static Resource = Box::leak(Box::new(Resource {
        kind: ResourceKind::BenchImages,
        provides: Provides::BenchImages { set: "test" },
        ..*model
    }));
    let weights: &'static Resource = Box::leak(Box::new(Resource {
        kind: ResourceKind::ExportModel,
        ..*model
    }));
    for (res, bytes) in [
        (model, &b""[..]),
        (image, &b"damaged"[..]),
        (weights, &b"damaged"[..]),
    ] {
        let root = tmp("replaced");
        let dir = root.join("models");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("test-model.onnx");
        std::fs::write(&file, bytes).unwrap();
        assert_eq!(is_own_model(model, &dir, &file), !bytes.is_empty());
        assert_eq!(run_once(res, &root), State::Installed);
        assert_eq!(std::fs::read(&file).unwrap(), data);
    }
}

/// M5: a downloaded file is on the disk before it gets its name, the names before the manifest, which
/// comes last.
#[test]
fn a_download_is_on_the_disk_before_its_manifest() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = pair_resource(&server.url, &data, YAML);
    let root = tmp("durable");
    let dir = root.join("models");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("pair.yaml.partial"), YAML).unwrap();
    assert_eq!(run_once(res, &root), State::Installed);
    assert_eq!(
        crate::fsx::watch::under(&dir),
        [
            "sync pair.onnx.partial",
            "sync pair.yaml.partial",
            "rename pair.onnx",
            "rename pair.yaml",
            "folder ",
            "sync .pair.installed.json.tmp",
            "rename .pair.installed.json",
            "folder ",
        ]
    );
}

/// M5: a file that cannot be written out is deleted: the next try could take the bytes in the memory for
/// written ones.
#[test]
fn a_download_that_does_not_reach_the_disk_is_deleted() {
    let data = body();
    let server = serve(data.clone(), false);
    let one = model_resource(&server.url, &data, None);
    let part = Part {
        file_name: crate::fsx::watch::DISK_FULL,
        ..one.parts[0]
    };
    let res: &'static Resource = Box::leak(Box::new(Resource {
        parts: Box::leak(Box::new([part])),
        ..*one
    }));
    let root = tmp("not-written");
    let job = Job::into_dir(res, root.join("models"));
    let state = &install_each(ManagerOptions::new(root.to_path_buf()), vec![job]).0[0].state;
    assert!(
        matches!(state, State::Failed { error, .. } if error.contains("to the disk")),
        "{state:?}"
    );
    assert_eq!(root.join("models").read_dir().unwrap().count(), 0);
}

/// M5: a cancel is heard before the next file is written out.
#[test]
fn a_cancel_stops_the_writing_out_of_a_folder() {
    let root = tmp("sync-cancel");
    std::fs::write(root.join("lib.bin"), b"x").unwrap();
    let stop = AtomicBool::new(true);
    let e = sync_tree(&root, &stop).unwrap_err();
    assert!(e.to_string().contains("cancelled"), "{e:#}");
    assert!(crate::fsx::watch::under(&root).is_empty());
    stop.store(false, Ordering::Relaxed);
    sync_tree(&root, &stop).unwrap();
    assert_eq!(crate::fsx::watch::under(&root), ["sync lib.bin", "folder "]);
}

/// M5: an unpacked file that a scanner took is no trouble with the network, and the message says what to
/// do.
#[cfg(unix)]
#[test]
fn an_unpacked_file_a_scanner_took_names_the_folders_to_exclude() {
    use std::os::unix::fs::PermissionsExt;
    let root = tmp("sync-taken");
    let staging = root.join(".cpu.staging");
    std::fs::create_dir(&staging).unwrap();
    let file = staging.join("lib.bin");
    std::fs::write(&file, b"x").unwrap();
    std::fs::set_permissions(&file, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&file).is_ok() {
        return; // root reads everything
    }
    let e = sync_staging(&staging, &root.join("cpu"), &AtomicBool::new(false)).unwrap_err();
    let said = format!("{e:#}");
    assert!(
        said.starts_with("an antivirus program may have removed a file"),
        "{said}"
    );
    assert!(said.contains(&format!(
        "{} and {}",
        staging.display(),
        root.join("cpu").display()
    )));
    assert!(said.contains("lib.bin"), "{said}");
    assert_eq!(network_advice(&e), "");
    assert!(network_advice(&anyhow!("HTTP 500")).contains("proxy"));
}

/// M5: an unpacked runtime is on the disk, with its manifest, before it takes its place; merged into a
/// folder with other files, the manifest comes last.
#[test]
fn an_unpacked_runtime_is_on_the_disk_before_it_takes_its_place() {
    let archive = runtime_archive(b"lib");
    let server = serve(archive.clone(), false);
    let res = runtime_resource(&server.url, &archive);
    for merged in [false, true] {
        let root = tmp("durable-archive");
        let target = root.join("runtime");
        if merged {
            std::fs::create_dir_all(&target).unwrap();
            std::fs::write(target.join("own.txt"), b"own").unwrap();
        }
        install_all(
            ManagerOptions::new(root.to_path_buf()),
            vec![Job::into_dir(res, target.clone())],
        )
        .unwrap();
        let files = read_manifest(&target.join(MANIFEST_FILE)).unwrap().files;
        let seen = crate::fsx::watch::under(&root);
        let at = |what: &str| {
            let at = seen.iter().position(|s| s == what);
            at.unwrap_or_else(|| panic!("no {what}: {seen:?}"))
        };
        let last = |what: &str| seen.iter().rposition(|s| s == what).unwrap();
        let written = at("rename .runtime.staging/.installed.json");
        let placed = if merged {
            at("rename runtime/.installed.json")
        } else {
            at("rename runtime")
        };
        assert!(!files.is_empty());
        for f in &files {
            assert!(at(&format!("sync .runtime.staging/{f}")) < written);
            if merged {
                assert!(at(&format!("rename runtime/{f}")) < at("folder runtime"));
            }
        }
        assert!(written < placed);
        if merged {
            assert!(at("folder runtime") < placed && placed < last("folder runtime"));
        } else {
            assert!(placed < last("folder "));
        }
    }
}

/// Bytes of [`body`], for the `free_space` functions, which cannot capture.
const BODY: u64 = 300_000;

/// M4: a download that would leave less than 1 GB free is refused before its first request, for good;
/// started again with exactly enough room, it runs.
#[test]
fn a_download_that_would_fill_the_disk_does_not_start() {
    let data = body();
    assert_eq!(data.len() as u64, BODY);
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("no-space");
    let opts = |free_space: fn(&Path) -> Option<u64>| ManagerOptions {
        retry: true,
        free_space,
        ..ManagerOptions::new(root.to_path_buf())
    };
    let state = run_with(opts(|_| Some(MIN_FREE + BODY - 1)), res, &root);
    failed_permanently(&state, "not enough disk space in ");
    failed_permanently(&state, &root.join("models").display().to_string());
    failed_permanently(&state, "(300 kB to write, 1 GB to spare) and 1.1 GB is");
    failed_permanently(&state, "Free at least 1 B there, then start again");
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    assert!(!root.join("models").exists(), "nothing written");

    let state = run_with(opts(|_| Some(MIN_FREE + BODY)), res, &root);
    assert_eq!(state, State::Installed);
}

/// M4: what a `.partial` holds is not asked for again.
#[test]
fn a_partial_download_needs_only_the_rest() {
    const HAVE: u64 = 100_000;
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("no-space-partial");
    let dir = root.join("models");
    std::fs::create_dir_all(&dir).unwrap();
    let partial = dir.join("test-model.onnx.partial");
    std::fs::write(&partial, &data[..HAVE as usize]).unwrap();
    let opts = |free_space: fn(&Path) -> Option<u64>| ManagerOptions {
        free_space,
        ..ManagerOptions::new(root.to_path_buf())
    };
    let state = run_with(opts(|_| Some(MIN_FREE + BODY - HAVE - 1)), res, &root);
    failed_permanently(&state, "not enough disk space");
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
    assert_eq!(std::fs::metadata(&partial).unwrap().len(), HAVE, "kept");

    let state = run_with(opts(|_| Some(MIN_FREE + BODY - HAVE)), res, &root);
    assert_eq!(state, State::Installed);
    assert_eq!(server.ranged.load(Ordering::SeqCst), 1);
}

/// M4: files that are there already need no space, however full the disk is.
#[test]
fn a_full_disk_does_not_stop_the_adoption_of_a_folder() {
    let data = body();
    let server = serve(data.clone(), false);
    let res = model_resource(&server.url, &data, None);
    let root = tmp("no-space-adopt");
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/test-model.onnx"), &data).unwrap();
    let opts = ManagerOptions {
        free_space: |_| Some(0),
        ..ManagerOptions::new(root.to_path_buf())
    };
    assert_eq!(run_with(opts, res, &root), State::Installed);
    assert_eq!(server.requests.load(Ordering::SeqCst), 0);
}

/// `one` with its archive twice, under two names.
fn in_two_archives(one: &'static Resource) -> &'static Resource {
    let second = Part {
        file_name: "second.nupkg",
        ..one.parts[0]
    };
    Box::leak(Box::new(Resource {
        parts: Box::leak(Box::new([one.parts[0], second])),
        ..*one
    }))
}

/// M4: the files of one download count together, plain files and archives alike: room for the
/// first one only starts nothing.
#[test]
fn all_files_of_a_download_are_counted_before_the_first() {
    static ROOM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let data = body();
    let archive = runtime_archive(b"library");
    let files = serve(data.clone(), false);
    let archives = serve(archive.clone(), false);
    let two = in_two_archives(runtime_resource(&archives.url, &archive));
    let root = tmp("no-space-two");
    for (res, server, first) in [
        (pair_resource(&files.url, &data, YAML), &files, BODY),
        (two, &archives, archive.len() as u64),
    ] {
        ROOM.store(MIN_FREE + first, Ordering::SeqCst);
        let opts = ManagerOptions {
            free_space: |_| Some(ROOM.load(Ordering::SeqCst)),
            ..ManagerOptions::new(root.to_path_buf())
        };
        let state = run_with(opts, res, &root);
        failed_permanently(&state, "not enough disk space");
        assert_eq!(server.requests.load(Ordering::SeqCst), 0, "{}", res.id);
    }
    assert!(!root.join(DOWNLOADS_DIR).exists());
}

/// Unpacked size of the library in the archives below; packed it is far smaller.
const UNPACKED: u64 = 1_000_000;

/// M4: room for the download but not for its unpacking: the old version stays whole, no staging
/// folder is made, and the archive waits for the next try, which needs no request and shows that the
/// archive is being checked.
#[test]
fn an_archive_is_not_unpacked_onto_a_full_disk() {
    let old = runtime_archive(b"the old library");
    let new = runtime_archive(&vec![7u8; UNPACKED as usize]);
    assert!((new.len() as u64) < UNPACKED / 10);
    let server = serve(new.clone(), false);
    let res = runtime_resource(&server.url, &new);
    let before: &'static Resource = Box::leak(Box::new(Resource {
        version: "0",
        ..*runtime_resource(&serve(old.clone(), false).url, &old)
    }));
    let root = tmp("no-space-unpack");
    let dir = root.join(res.dest);
    install_all(
        ManagerOptions::new(root.to_path_buf()),
        vec![Job::new(before, &root)],
    )
    .unwrap();

    let verifying = Arc::new(AtomicUsize::new(0));
    let install = |free_space: fn(&Path) -> Option<u64>| {
        let seen = Arc::clone(&verifying);
        let opts = ManagerOptions {
            free_space,
            on_progress: Some(Arc::new(move |s: &Status| {
                if s.state == State::Verifying {
                    seen.fetch_add(1, Ordering::SeqCst);
                }
            })),
            ..ManagerOptions::new(root.to_path_buf())
        };
        install_each(opts, vec![Job::new(res, &root)]).0[0]
            .state
            .clone()
    };
    let state = install(|d| {
        Some(if d.ends_with(DOWNLOADS_DIR) {
            u64::MAX
        } else {
            MIN_FREE + UNPACKED - 1
        })
    });
    failed_permanently(&state, "not enough disk space");
    failed_permanently(&state, &format!("in {}: ", dir.display()));
    failed_permanently(&state, "there, then run the command again");
    assert_eq!(verifying.swap(0, Ordering::SeqCst), 1, "the download");
    assert!(is_installed(before, &dir));
    let library = dir.join("libonnxruntime.so");
    assert_eq!(std::fs::read(&library).unwrap(), b"the old library");
    assert!(!dir.with_file_name(".cpu.staging").exists());
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);

    // No room is needed for the archive that is there.
    let state = install(|d| {
        Some(if d.ends_with(DOWNLOADS_DIR) {
            0
        } else {
            MIN_FREE + UNPACKED
        })
    });
    assert_eq!(state, State::Installed);
    assert_eq!(server.requests.load(Ordering::SeqCst), 1);
    assert_eq!(verifying.load(Ordering::SeqCst), 1, "the archive there");
    assert_eq!(std::fs::metadata(&library).unwrap().len(), UNPACKED);
}

/// M4: local archives (`--file`) need no room in `.downloads`, but room to be unpacked, all of them
/// together.
#[test]
fn local_archives_need_room_to_be_unpacked_only() {
    const SMALL: u64 = 1000;
    let root = tmp("no-space-local");
    let archives = [("a.nupkg", UNPACKED), ("b.nupkg", SMALL)].map(|(name, size)| {
        let file = root.join(name);
        std::fs::write(&file, runtime_archive(&vec![7u8; size as usize])).unwrap();
        file
    });
    let res = in_two_archives(runtime_resource("http://127.0.0.1:9/none", b""));
    let install = |free_space: fn(&Path) -> Option<u64>| {
        let opts = ManagerOptions {
            free_space,
            ..ManagerOptions::new(root.to_path_buf())
        };
        let job = Job {
            local_archives: Some(archives.to_vec()),
            ..Job::new(res, &root)
        };
        install_each(opts, vec![job]).0[0].state.clone()
    };
    let state = install(|_| Some(MIN_FREE + UNPACKED + SMALL - 1));
    failed_permanently(&state, "there, then run the command again");
    assert!(!root.join(res.dest).exists());
    let state = install(|d| {
        Some(if d.ends_with(DOWNLOADS_DIR) {
            0
        } else {
            MIN_FREE + UNPACKED + SMALL
        })
    });
    assert_eq!(state, State::Installed);
}

/// M4: with the free space unknown, or nothing to write, nothing is refused.
#[test]
fn space_is_only_refused_when_it_is_known_and_needed() {
    let check = |needed, free| check_space(Path::new("d"), needed, free, "try again").is_ok();
    assert!(check(u64::MAX, None));
    assert!(check(0, Some(0)));
    assert!(!check(1, Some(MIN_FREE)));
    assert!(check(1, Some(MIN_FREE + 1)));
    assert!(!check(u64::MAX, Some(u64::MAX - 1)));
}
