//! Tests of SAM 3's gated download ([`super`]): its states, tokens, disk space, and when it can be
//! removed.

use super::*;
use crate::resources::catalog::{Layout, Provides, ResourceKind};
use crate::server::test_util::*;
use axum::body::Body;
use axum::http::Request;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

const TOKEN: &str = "hf_NotARealTokenOnlyForRouteTests";
const GATED_401: &str = "401 Unauthorized\r\nX-Error-Code: GatedRepo";
const GATED_403: &str = "403 Forbidden\r\nX-Error-Code: GatedRepo";

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Answers every request with `status` and the file named by the path; counts requests.
fn server(status: &'static str, files: Vec<(&'static str, Vec<u8>)>) -> (String, Arc<AtomicUsize>) {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            let mut head = Vec::new();
            let mut b = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                if s.read(&mut b).map_or(true, |n| n == 0) {
                    break;
                }
                head.push(b[0]);
            }
            seen.fetch_add(1, Ordering::SeqCst);
            let head = String::from_utf8_lossy(&head).to_string();
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            let body = files
                .iter()
                .find(|(n, _)| path == format!("/{n}"))
                .map_or(&[][..], |(_, b)| b.as_slice());
            let _ = write!(
                s,
                "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            let _ = s.write_all(body);
        }
    });
    (base, hits)
}

const CONFIG: &[u8] = b"{\"model_type\":\"sam3\"}";
const WEIGHTS: &[u8] = b"not really weights";

/// The SAM 3 id (it is what marks a job gated) over files at `base`.
fn fixture(base: &str) -> &'static Resource {
    let part = |name: &'static str, data: &[u8]| Part {
        url: leak(format!("{base}/{name}")),
        sha256: leak(manager::sha256_hex(data)),
        size: data.len() as u64,
        file_name: name,
        archive: None,
        layout: Layout::File,
    };
    let parts = vec![
        part("config.json", CONFIG),
        part("model.safetensors", WEIGHTS),
    ];
    Box::leak(Box::new(Resource {
        id: catalog::SAM3_ID,
        kind: ResourceKind::ExportModel,
        version: "hf-test",
        platform: None,
        parts: Box::leak(parts.into_boxed_slice()),
        dest: catalog::TRAIN_WEIGHTS_DEST,
        provides: Provides::Tool {
            name: "autolabel-sam3",
        },
        title: "SAM 3",
        description: "fixture",
        license: catalog::SAM_LICENSE,
    }))
}

fn target(res: &'static Resource, lookup: Lookup) -> Arc<Target> {
    Arc::new(Target {
        res,
        gated: catalog::gated(catalog::SAM3_ID).unwrap(),
        host: "127.0.0.1".to_string(),
        lookup: Box::new(move || lookup.clone()),
        free_space: |_| None,
    })
}

fn found() -> Lookup {
    Lookup::Found(HfToken::new(TOKEN, hf_token::TokenSource::Saved).unwrap())
}

fn put_files(state: &AppState, res: &Resource) -> PathBuf {
    let dir = folder_of(&state.config_read(), res);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("model.safetensors"), WEIGHTS).unwrap();
    dir
}

async fn body_of(resp: Response) -> (StatusCode, String, serde_json::Value) {
    let code = resp.status();
    let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let text = String::from_utf8(bytes.to_vec()).unwrap();
    let json = serde_json::from_str(&text).unwrap();
    (code, text, json)
}

/// Wait for the job of `res` to end and answer the view.
async fn settled(state: &Arc<AppState>, t: &Arc<Target>) -> serde_json::Value {
    let dir = folder_of(&state.config_read(), t.res);
    let key = Job::into_dir(t.res, dir).key();
    let manager = state
        .resources
        .as_ref()
        .unwrap()
        .provisioner
        .manager()
        .unwrap();
    let keys = [key];
    tokio::task::spawn_blocking(move || manager.wait(&keys, Some(Duration::from_secs(20))))
        .await
        .unwrap();
    serde_json::to_value(view_now(state, t).await).unwrap()
}

#[test]
fn state_follows_the_facts() {
    let g = catalog::gated(catalog::SAM3_ID).unwrap();
    let none = Lookup::Missing;
    let token = found();
    let bad = Lookup::Unreadable {
        source: hf_token::TokenSource::Saved,
        path: Some(PathBuf::from("t")),
        reason: "denied".into(),
    };
    let base = Facts {
        installed: false,
        parts_on_disk: false,
        job: None,
        lookup: &none,
        refused: None,
    };
    let of = |f: Facts<'_>| state_of(&f, g).0;
    let facts = || Facts { ..base_copy(&base) };
    assert_eq!(of(facts()), Sam3State::NotRequested);
    assert_eq!(
        of(Facts {
            lookup: &bad,
            ..facts()
        }),
        Sam3State::TokenUnreadable
    );
    assert_eq!(
        of(Facts {
            refused: Some(Refusal::NeedsLogin),
            ..facts()
        }),
        Sam3State::NeedsLogin
    );
    assert_eq!(
        of(Facts {
            refused: Some(Refusal::NeedsAccess),
            lookup: &token,
            ..facts()
        }),
        Sam3State::NeedsAccess
    );
    assert_eq!(
        of(Facts {
            job: Some(&JobState::Downloading { bytes: 1, total: 2 }),
            ..facts()
        }),
        Sam3State::Downloading
    );
    assert_eq!(
        of(Facts {
            job: Some(&JobState::Queued),
            ..facts()
        }),
        Sam3State::Downloading
    );
    // Hashing, whether the job has started on the file or still waits to.
    assert_eq!(
        of(Facts {
            job: Some(&JobState::Verifying),
            ..facts()
        }),
        Sam3State::Checking
    );
    assert_eq!(
        of(Facts {
            job: Some(&JobState::Queued),
            parts_on_disk: true,
            ..facts()
        }),
        Sam3State::Checking
    );
    let failed = JobState::Failed {
        error: "x".into(),
        retry_at: None,
        attempts: 1,
    };
    assert_eq!(
        of(Facts {
            job: Some(&failed),
            ..facts()
        }),
        Sam3State::Failed
    );
    // A retry is scheduled: still on its way.
    let retrying = JobState::Failed {
        error: "x".into(),
        retry_at: Some(u64::MAX),
        attempts: 1,
    };
    assert_eq!(
        of(Facts {
            job: Some(&retrying),
            ..facts()
        }),
        Sam3State::Downloading
    );
    // A folder on disk needs no login, whatever the token says.
    assert_eq!(
        of(Facts {
            parts_on_disk: true,
            lookup: &bad,
            refused: Some(Refusal::NeedsLogin),
            ..facts()
        }),
        Sam3State::NotRequested
    );
    assert_eq!(
        of(Facts {
            installed: true,
            job: Some(&failed),
            ..facts()
        }),
        Sam3State::Installed
    );
}

fn base_copy<'a>(f: &Facts<'a>) -> Facts<'a> {
    Facts {
        installed: f.installed,
        parts_on_disk: f.parts_on_disk,
        job: f.job,
        lookup: f.lookup,
        refused: f.refused,
    }
}

#[test]
fn only_a_busy_autolabel_run_with_sam3_blocks_remove() {
    let res = fixture("http://127.0.0.1:9");
    let record = |kind: &str, state: &str, uses: &[&str]| -> TaskRecord {
        serde_json::from_value(serde_json::json!({
            "id": "t", "kind": kind, "title": "t", "created": "now", "state": state,
            "step": 0, "steps": 1, "percent": 0, "uses": uses,
        }))
        .unwrap()
    };
    let sam3 = [res.id];
    assert!(!run_uses_folder(&[], res));
    for state in ["queued", "running", "paused"] {
        assert!(
            run_uses_folder(&[record("autolabel", state, &sam3)], res),
            "{state}"
        );
        assert!(
            !run_uses_folder(&[record("autolabel", state, &[])], res),
            "a run with MM-Grounding-DINO: {state}"
        );
    }
    for state in ["done", "failed", "cancelled"] {
        assert!(
            !run_uses_folder(&[record("autolabel", state, &sam3)], res),
            "{state}"
        );
    }
    assert!(!run_uses_folder(
        &[
            record("import", "running", &[]),
            record("overlaps", "running", &[])
        ],
        res
    ));
}

#[test]
fn files_there_and_partials_need_no_space() {
    let dir = std::env::temp_dir().join(format!("bop-sam3-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let res = fixture("https://example.invalid");
    let all = CONFIG.len() as u64 + WEIGHTS.len() as u64;
    assert_eq!(missing_bytes(res, &dir), all);
    std::fs::write(dir.join("config.json"), CONFIG).unwrap();
    std::fs::write(dir.join("model.safetensors.partial"), &WEIGHTS[..4]).unwrap();
    assert_eq!(missing_bytes(res, &dir), WEIGHTS.len() as u64 - 4);
    std::fs::remove_dir_all(&dir).ok();
}

/// Too little space is answered at once (507) and nothing is queued: with room for the files but
/// not for the 1 GB that stays free.
#[tokio::test]
async fn too_little_space_answers_before_anything_is_queued() {
    let (state, root) = resources_state();
    let (base, hits) = server("200 OK", vec![("config.json", CONFIG.to_vec())]);
    let mut t = target(fixture(&base), found());
    Arc::get_mut(&mut t).unwrap().free_space = |_| Some(manager::MIN_FREE);
    let (code, _, v) = body_of(download_with(state.clone(), t).await).await;
    assert_eq!(code, StatusCode::INSUFFICIENT_STORAGE, "{v}");
    assert_eq!(v["state"], "failed", "{v}");
    let message = v["message"].as_str().unwrap();
    assert!(message.starts_with("not enough disk space in "), "{v}");
    assert!(message.ends_with(", then try again"), "{v}");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "the access check only");
    let manager = state.resources.as_ref().unwrap().provisioner.manager();
    assert!(manager.unwrap().statuses().is_empty());
    std::fs::remove_dir_all(&root).ok();
}

/// The folder on this machine: adopted by hash, with no token and not one request (neither
/// the probe nor a file).
#[tokio::test]
async fn a_folder_on_disk_is_adopted_with_no_network() {
    let (state, root) = resources_state();
    let (base, hits) = server("200 OK", vec![]);
    let res = fixture(&base);
    let dir = put_files(&state, res);
    let t = target(res, Lookup::Missing);
    let (code, text, _) = body_of(download_with(state.clone(), t.clone()).await).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    let v = settled(&state, &t).await;
    assert_eq!(v["state"], "installed", "{v}");
    assert_eq!(hits.load(Ordering::SeqCst), 0, "no request at all");
    assert!(manager::is_installed(res, &dir));
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn no_token_answers_needs_login_at_once_and_a_reload_keeps_it() {
    let (state, root) = resources_state();
    let (base, hits) = server(GATED_401, vec![]);
    let res = fixture(&base);
    let t = target(res, Lookup::Missing);
    let (code, _, v) = body_of(download_with(state.clone(), t.clone()).await).await;
    assert_eq!(code, StatusCode::CONFLICT);
    assert_eq!(v["state"], "needs_login", "{v}");
    assert_eq!(v["success"], false);
    assert!(v["message"].as_str().unwrap().contains("hf-login"), "{v}");
    assert!(v["command"].as_str().unwrap().contains("hf-login"), "{v}");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "the probe only");
    // Nothing was queued.
    let m = state
        .resources
        .as_ref()
        .unwrap()
        .provisioner
        .manager()
        .unwrap();
    assert!(m.statuses().is_empty());
    let again = serde_json::to_value(view_now(&state, &t).await).unwrap();
    assert_eq!(again["state"], "needs_login");
    // A login clears it, with no request.
    let signed_in = target(res, found());
    let after = serde_json::to_value(view_now(&state, &signed_in).await).unwrap();
    assert_eq!(after["state"], "not_requested", "{after}");
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    std::fs::remove_dir_all(&root).ok();
}

/// A token not approved: the state, and the value nowhere in the answer.
#[tokio::test]
async fn not_approved_answers_needs_access_and_never_shows_the_token() {
    let (state, root) = resources_state();
    let (base, _) = server(GATED_403, vec![]);
    let res = fixture(&base);
    let t = target(res, found());
    let (code, text, v) = body_of(download_with(state.clone(), t.clone()).await).await;
    assert_eq!(code, StatusCode::CONFLICT);
    assert_eq!(v["state"], "needs_access", "{v}");
    assert!(
        v["token_source"].as_str().unwrap().contains("hf-login"),
        "{v}"
    );
    assert!(v["message"].as_str().unwrap().contains(t.gated.repo_url));
    assert!(!text.contains(TOKEN), "{text}");
    let later = serde_json::to_string(&view_now(&state, &t).await).unwrap();
    assert!(!later.contains(TOKEN), "{later}");
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn an_unreadable_token_is_said_before_any_request() {
    let (state, root) = resources_state();
    let (base, hits) = server("200 OK", vec![]);
    let t = target(
        fixture(&base),
        Lookup::Unreadable {
            source: hf_token::TokenSource::Saved,
            path: Some(PathBuf::from("/x/token")),
            reason: "permission denied".into(),
        },
    );
    let (code, _, v) = body_of(download_with(state, t).await).await;
    assert_eq!(code, StatusCode::CONFLICT);
    assert_eq!(v["state"], "token_unreadable", "{v}");
    assert!(v["message"].as_str().unwrap().contains("permission denied"));
    assert_eq!(hits.load(Ordering::SeqCst), 0);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn access_starts_the_download() {
    let (state, root) = resources_state();
    let (base, _) = server(
        "200 OK",
        vec![
            ("config.json", CONFIG.to_vec()),
            ("model.safetensors", WEIGHTS.to_vec()),
        ],
    );
    let res = fixture(&base);
    let t = target(res, found());
    let (code, text, _) = body_of(download_with(state.clone(), t.clone()).await).await;
    assert_eq!(code, StatusCode::OK, "{text}");
    let v = settled(&state, &t).await;
    assert_eq!(v["state"], "installed", "{v}");
    assert_eq!(v["parts_on_disk"], true);
    let dir = folder_of(&state.config_read(), res);
    assert_eq!(dir, root.join("tools/train-weights/sam3"));
    assert_eq!(std::fs::read(dir.join("config.json")).unwrap(), CONFIG);
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn an_unreachable_host_is_a_plain_failure() {
    let (state, root) = resources_state();
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let t = target(fixture(&format!("http://127.0.0.1:{port}")), found());
    let (code, text, v) = body_of(download_with(state, t).await).await;
    assert_eq!(code, StatusCode::BAD_GATEWAY);
    assert_eq!(v["state"], "failed", "{v}");
    assert!(!text.contains(TOKEN), "{text}");
    std::fs::remove_dir_all(&root).ok();
}

#[tokio::test]
async fn without_a_manager_the_download_is_refused() {
    let state = test_state();
    let t = target(fixture("http://127.0.0.1:9"), Lookup::Missing);
    let (code, _, v) = body_of(download_with(state, t).await).await;
    assert_eq!(code, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(v["success"], false);
}

#[tokio::test]
async fn remove_refuses_a_run_then_clears_folder_and_status() {
    let (state, root) = resources_state();
    let (base, _) = server("200 OK", vec![]);
    let res = fixture(&base);
    let dir = put_files(&state, res);
    let t = target(res, Lookup::Missing);
    body_of(download_with(state.clone(), t.clone()).await).await;
    assert_eq!(settled(&state, &t).await["state"], "installed");
    let key = Job::into_dir(res, dir.clone()).key();

    let busy: TaskRecord = serde_json::from_value(serde_json::json!({
        "id": "t", "kind": "autolabel", "title": "t", "created": "now", "state": "running",
        "step": 0, "steps": 1, "percent": 0, "uses": [res.id],
    }))
    .unwrap();
    let (code, _, v) = body_of(remove_with(&state, &t, None, &[busy])).await;
    assert_eq!(code, StatusCode::CONFLICT);
    assert_eq!(v["in_use"], true);
    assert!(dir.join("model.safetensors").exists());

    let (code, _, v) = body_of(remove_with(&state, &t, None, &[])).await;
    assert_eq!(code, StatusCode::OK, "{v}");
    assert_eq!(v["state"], "not_requested", "{v}");
    assert!(!dir.exists());
    let m = state
        .resources
        .as_ref()
        .unwrap()
        .provisioner
        .manager()
        .unwrap();
    assert!(m.status(&key).is_none(), "forgotten, so it can come back");
    std::fs::remove_dir_all(&root).ok();
}

/// The real routes: admin only, the real pin described, nothing fetched by a GET.
#[tokio::test]
async fn the_status_route_describes_the_pin() {
    let (state, root) = resources_state();
    let (code, text) = get_text(&state, "/v1/autolabel/sam3").await;
    assert_eq!(code, StatusCode::OK, "{text}");
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(v["state"], "not_requested", "{v}");
    assert_eq!(v["license"], "SAM License");
    assert_eq!(v["repo_url"], "https://huggingface.co/facebook/sam3");
    assert!(v["size"].as_u64().unwrap() > 3_000_000_000);
    assert!(v["command"].as_str().unwrap().ends_with("hf-login"), "{v}");
    assert!(
        v["command"].as_str().unwrap().contains("cfg.json"),
        "the service's config: {v}"
    );

    let (code, _, _) = call(
        &state,
        anonymous(from_peer(
            Request::get("/v1/autolabel/sam3")
                .body(Body::empty())
                .unwrap(),
            REMOTE,
        )),
    )
    .await;
    assert_eq!(code, StatusCode::UNAUTHORIZED);
    std::fs::remove_dir_all(&root).ok();
}

/// A task that runs until cancelled.
struct Holds;

impl crate::training::task::Task for Holds {
    fn id(&self) -> &str {
        "holds"
    }
    fn kind(&self) -> TaskKind {
        TaskKind::Autolabel
    }
    fn title(&self) -> String {
        "holds".into()
    }
    fn steps(&self) -> usize {
        1
    }
    fn run(
        &self,
        _ctx: crate::training::task::TaskContext<'_>,
        _report: &mut dyn FnMut(crate::training::task::TaskReport<'_>),
        cancel: &std::sync::atomic::AtomicBool,
    ) -> anyhow::Result<crate::training::task::TaskOutcome> {
        while !cancel.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
        Err(anyhow::anyhow!(crate::resources::export::Cancelled))
    }
}

fn queue() -> Arc<TrainingService> {
    let fake = Arc::new(crate::resources::export::fake::Fake::new());
    TrainingService::start(
        fake.clone(),
        fake,
        Arc::new(crate::training::job::NoHooks),
        None,
    )
}

/// Audit 2026-11 (QA-021): the decision reads the queue as it is when the removal runs, not
/// the list the route read before: a job queued after that snapshot refuses the removal and
/// the folder stays.
#[tokio::test]
async fn remove_decides_on_the_queue_of_the_moment() {
    let (state, root) = resources_state();
    let res = fixture("http://127.0.0.1:9");
    let dir = put_files(&state, res);
    let t = target(res, Lookup::Missing);
    let q = queue();
    let stale = q.tasks();
    q.enqueue_task(Box::new(Holds)).unwrap();
    let (code, _, v) = body_of(remove_with(&state, &t, Some(&q), &stale)).await;
    assert_eq!(code, StatusCode::CONFLICT, "{v}");
    assert!(dir.join("model.safetensors").exists());
    q.cancel("holds");
    q.shutdown();
    // Idle: removed.
    let q = queue();
    let (code, _, v) = body_of(remove_with(&state, &t, Some(&q), &[])).await;
    assert_eq!(code, StatusCode::OK, "{v}");
    assert!(!dir.exists());
    q.shutdown();
    std::fs::remove_dir_all(&root).ok();
}

/// A training, import or auto-label of another process holds the training lock: 409, and the
/// folder stays.
#[tokio::test]
async fn remove_refuses_while_the_training_lock_is_held() {
    let (state, root) = resources_state();
    let res = fixture("http://127.0.0.1:9");
    let dir = put_files(&state, res);
    let t = target(res, Lookup::Missing);
    let lock = TrainPaths::for_config(&state.config_read()).train_lock_file();
    let held = TrainLock::try_acquire(&lock).unwrap();
    let (code, _, v) = body_of(remove_with(&state, &t, None, &[])).await;
    assert_eq!(code, StatusCode::CONFLICT, "{v}");
    assert!(
        v["message"].as_str().unwrap().contains("another process"),
        "{v}"
    );
    assert!(dir.join("model.safetensors").exists());
    drop(held);
    let (code, _, v) = body_of(remove_with(&state, &t, None, &[])).await;
    assert_eq!(code, StatusCode::OK, "{v}");
    assert!(!dir.exists());
    assert!(lock.is_file(), "the lock file stays");
    std::fs::remove_dir_all(&root).ok();
}
