//! Shared helpers of the `server` tests.

use super::*;
use crate::config::ModelConfig;
use crate::metrics::ModelMetrics;
use crate::registry::RuntimeInfo;
use axum::body::Body;
use axum::http::Request;
use tower::ServiceExt;

/// State with two models that failed to load (no OpenVINO needed); the second name contains
/// markup to check escaping.
pub(super) fn test_state() -> Arc<AppState> {
    test_state_with(|_| {})
}

/// [`test_state`] with `edit` applied to its config.
pub(super) fn test_state_with(edit: impl FnOnce(&mut Config)) -> Arc<AppState> {
    Arc::new(test_state_value(edit))
}

/// No model enabled: both config entries off and no worker (Home's and Test's "No model is
/// enabled").
pub(super) fn test_state_no_models() -> Arc<AppState> {
    let mut state = test_state_value(|c| c.models.iter_mut().for_each(|m| m.enabled = false));
    state.registry = Arc::new(ModelRegistry::from_handles(
        Vec::new(),
        None,
        RuntimeInfo::default(),
    ));
    Arc::new(state)
}

/// [`test_state_with`] on the network table `lan` instead of `network::Lan::for_tests`.
pub(super) fn test_state_on(lan: network::Lan, edit: impl FnOnce(&mut Config)) -> Arc<AppState> {
    test_state_networked(network::lan::NetworkState::fixed(lan), edit)
}

/// [`test_state_with`] reading its network table through `network`.
pub(super) fn test_state_networked(
    network: Arc<network::lan::NetworkState>,
    edit: impl FnOnce(&mut Config),
) -> Arc<AppState> {
    let mut state = test_state_value(edit);
    state.network = network;
    Arc::new(state)
}

fn test_state_value(edit: impl FnOnce(&mut Config)) -> AppState {
    let dir = std::env::temp_dir().join(format!("bo_srv_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let names = ["ipcam-general", "<b>evil</b>"];
    let metrics = Metrics::new("0.0.0");
    let workers = names
        .iter()
        .map(|n| {
            let mm = Arc::new(ModelMetrics::new(*n, "CPU", ""));
            metrics.models.write().unwrap().push(mm.clone());
            WorkerHandle::failed(*n, "model file not found: x.onnx", mm)
        })
        .collect();
    let info = RuntimeInfo {
        openvino_version: "2026.0.0-test".into(),
        available_devices: vec!["CPU".into()],
        has_gpu: false,
    };
    let registry = ModelRegistry::from_handles(workers, Some(0), info);
    let mut config = Config {
        models: names
            .iter()
            .map(|n| ModelConfig {
                name: Some(n.to_string()),
                path: format!("models/{n}.onnx").into(),
                ..Default::default()
            })
            .collect(),
        // Never the exe dir: these tests make files in the data root (`admin-token`).
        download_dir: Some(dir.clone()),
        // The detection API from every peer of the test LAN (`network::Lan::for_tests`); tests
        // of `detection_clients` set their own.
        detection_clients: Some(crate::config::DetectionClients::Lan),
        ..Default::default()
    };
    edit(&mut config);
    AppState::new(
        Arc::new(registry),
        Arc::new(metrics),
        config,
        dir.join("cfg.json"),
    )
}

pub(super) async fn call(
    state: &Arc<AppState>,
    req: Request<Body>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = router(state.clone())
        .oneshot(from_peer(req, LOCAL))
        .await
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec();
    (status, headers, body)
}

pub(super) const LOCAL: &str = "127.0.0.1:50000";
/// Another machine on the local network (RFC 1918), so inside the network rule.
pub(super) const REMOTE: &str = "10.0.0.5:50000";
/// A machine on the internet (TEST-NET-3), outside the network rule.
pub(super) const PUBLIC: &str = "203.0.113.5:50000";

/// The `Host` every real HTTP/1.1 client sends; added by [`from_peer`] when a test did not.
pub(super) const TEST_HOST: &str = "localhost:32168";

/// The account every [`test_state`] has ([`seed_tester`]).
pub(crate) const TEST_USER: &str = "tester";
/// Its password.
pub(crate) const TEST_PASSWORD: &str = "a long test passphrase";
/// The id of its live session, which [`from_peer`] puts in the cookie of every request unless
/// the request says otherwise.
pub(crate) const TEST_SESSION: &str =
    "7e57c0de7e57c0de7e57c0de7e57c0de7e57c0de7e57c0de7e57c0de7e57c0de";

/// A request extension: [`from_peer`] adds no session cookie.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Anonymous;

/// Under `cfg(test)`, `AppState::new` calls this: when `data_root` is a test's temp folder, it
/// gets `users.json` with [`TEST_USER`] (a cheap test hash of [`TEST_PASSWORD`], through the real
/// store; generation 1) and `auth` a live session [`TEST_SESSION`], so the real session check runs on every
/// signed-in test request. Any other data root (a state made with `Config::default()`) is left
/// alone: tests never write outside the temp folder.
pub(crate) fn seed_tester(data_root: &std::path::Path, auth: &crate::accounts::Auth) {
    static HASH: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    if !data_root.starts_with(std::env::temp_dir()) {
        return;
    }
    let hash = HASH.get_or_init(|| {
        let permit = crate::accounts::password::acquire(std::time::Duration::from_secs(60))
            .expect("a hashing permit");
        crate::accounts::password::hash(TEST_PASSWORD, &permit).unwrap()
    });
    let now = crate::accounts::now();
    // Made here, so the store finds it existing: on Windows a new `auth` folder gets its ACL from
    // `icacls`, a process per test state (`private_dir`'s own tests cover that).
    let _ = std::fs::create_dir_all(crate::private_dir::path(data_root));
    let store = crate::accounts::Store::open(data_root);
    if store.load().ok().flatten().is_none() {
        store.add_hashed(TEST_USER, hash.clone(), now).unwrap();
        // A new account's generation is random (`accounts::User::new`); the seeded one's is
        // pinned to 1, so tests can plant sessions of it by hand.
        store
            .locked(|_, cur| {
                let mut users = cur.unwrap();
                for u in users.users.iter_mut().filter(|u| u.name == TEST_USER) {
                    u.generation = 1;
                }
                Ok((Some(users), ()))
            })
            .unwrap();
    }
    auth.sessions.insert_known(TEST_SESSION, TEST_USER, 1, now);
}

/// `req` as if it came from `peer` (what `serve_on` adds), unless it already names one, over
/// [`Transport::Tls`] unless it is already marked, with a `Host` header when it has none
/// (hyper's requests always carry one), and signed in as [`TEST_USER`] (the
/// [`TEST_SESSION`] cookie) unless it carries a `Cookie` or `Authorization` header already, is
/// marked [`Anonymous`] or arrives on the plain port.
pub(crate) fn from_peer(mut req: Request<Body>, peer: &str) -> Request<Body> {
    let ext = req.extensions_mut();
    if ext.get::<Transport>().is_none() {
        ext.insert(Transport::Tls);
    }
    if ext
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .is_none()
    {
        ext.insert(axum::extract::ConnectInfo::<std::net::SocketAddr>(
            peer.parse().unwrap(),
        ));
    }
    let anonymous =
        ext.get::<Anonymous>().is_some() || ext.get::<Transport>() == Some(&Transport::Plain);
    if !req.headers().contains_key(header::HOST) {
        req.headers_mut()
            .insert(header::HOST, header::HeaderValue::from_static(TEST_HOST));
    }
    let shows = req.headers().contains_key(header::COOKIE)
        || req.headers().contains_key(header::AUTHORIZATION);
    if !anonymous && !shows {
        req.headers_mut().insert(
            header::COOKIE,
            format!("{}={TEST_SESSION}", crate::accounts::cookies::SESSION)
                .parse()
                .unwrap(),
        );
    }
    req
}

/// `req` with no credential: the seeded cookie (and any other) removed, and kept off.
pub(crate) fn anonymous(mut req: Request<Body>) -> Request<Body> {
    req.headers_mut().remove(header::COOKIE);
    req.extensions_mut().insert(Anonymous);
    req
}

/// `req` on the plain HTTP port, with no cookie.
pub(crate) fn plain(mut req: Request<Body>) -> Request<Body> {
    req.extensions_mut().insert(Transport::Plain);
    anonymous(req)
}

/// `req` from `peer` (replacing what it named); [`PUBLIC`] is also [`anonymous`].
pub(crate) fn as_peer(mut req: Request<Body>, peer: &str) -> Request<Body> {
    req.extensions_mut()
        .insert(axum::extract::ConnectInfo::<std::net::SocketAddr>(
            peer.parse().unwrap(),
        ));
    if peer == PUBLIC { anonymous(req) } else { req }
}

/// `req` with the session cookie `id` instead of the seeded one.
pub(crate) fn with_session(mut req: Request<Body>, id: &str) -> Request<Body> {
    req.headers_mut().insert(
        header::COOKIE,
        format!("{}={id}", crate::accounts::cookies::SESSION)
            .parse()
            .unwrap(),
    );
    req
}

/// `req` with `Authorization: Bearer <token>` and no cookie.
pub(crate) fn bearer(mut req: Request<Body>, token: &str) -> Request<Body> {
    req.headers_mut().remove(header::COOKIE);
    req.extensions_mut().insert(Anonymous);
    req.headers_mut().insert(
        header::AUTHORIZATION,
        format!("Bearer {token}").parse().unwrap(),
    );
    req
}

/// A router over `state` whose HTTPS listener counts as up on `port` (the plain port's redirect
/// needs it).
pub(super) fn router_with_https(state: &Arc<AppState>, port: Option<u16>) -> Router {
    let shared = Shared::new(state.clone());
    shared.https_port().set(port);
    router(shared)
}

/// `req` through [`router_with_https`].
pub(super) async fn call_with_https(
    state: &Arc<AppState>,
    port: Option<u16>,
    req: Request<Body>,
) -> (StatusCode, HeaderMap, Vec<u8>) {
    let resp = router_with_https(state, port)
        .oneshot(from_peer(req, LOCAL))
        .await
        .unwrap();
    let status = resp.status();
    let headers = resp.headers().clone();
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap()
        .to_vec();
    (status, headers, body)
}

/// `/v1/vision/custom/list` names through `app`.
pub(super) async fn listed(app: &Router) -> Vec<String> {
    let req = Request::get("/v1/vision/custom/list")
        .body(Body::empty())
        .unwrap();
    let resp = app.clone().oneshot(from_peer(req, LOCAL)).await.unwrap();
    let b = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    serde_json::from_value(v["models"].clone()).unwrap()
}

pub(super) async fn get_text(state: &Arc<AppState>, uri: &str) -> (StatusCode, String) {
    let (s, _, b) = call(state, Request::get(uri).body(Body::empty()).unwrap()).await;
    (s, String::from_utf8(b).unwrap())
}

pub(super) fn post_form(uri: &str, body: &str, accept_html: bool) -> Request<Body> {
    let mut b =
        Request::post(uri).header(header::CONTENT_TYPE, "application/x-www-form-urlencoded");
    if accept_html {
        b = b.header(header::ACCEPT, "text/html");
    }
    b.body(Body::from(body.to_string())).unwrap()
}

pub(super) fn urlencode(s: &str) -> String {
    s.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

pub(super) fn multipart(fields: &[(&str, &[u8])]) -> Request<Body> {
    let boundary = "XBOUNDARYX";
    let mut body = Vec::new();
    for (name, value) in fields {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        if *name == "image" {
            body.extend_from_slice(
                b"Content-Disposition: form-data; name=\"image\"; filename=\"t.jpg\"\r\n\
                  Content-Type: image/jpeg\r\n\r\n",
            );
        } else {
            body.extend_from_slice(
                format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
            );
        }
        body.extend_from_slice(value);
        body.extend_from_slice(b"\r\n");
    }
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    Request::post("/test")
        .header(
            header::CONTENT_TYPE,
            format!("multipart/form-data; boundary={boundary}"),
        )
        .body(Body::from(body))
        .unwrap()
}

use crate::resources::catalog::{Layout, Part, Provides, Resource, ResourceKind};
use crate::resources::provision::{Provision, ProvisionOptions, Provisioner};
use crate::resources::status::ResourcesCtx;

fn leak(s: String) -> &'static str {
    Box::leak(s.into_boxed_str())
}

/// Serve `files` (name -> bytes) on 127.0.0.1; returns the base URL.
fn serve_files(files: Vec<(&'static str, Vec<u8>)>) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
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
            let head = String::from_utf8_lossy(&head).to_string();
            let path = head.split_whitespace().nth(1).unwrap_or("/").to_string();
            match files.iter().find(|(n, _)| path == format!("/{n}")) {
                Some((_, body)) => {
                    let _ = write!(
                        s,
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = s.write_all(body);
                }
                None => {
                    let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
        }
    });
    base
}

fn model_res(
    id: &'static str,
    name: &'static str,
    base: &str,
    files: &[(&str, &[u8])],
    size: Option<u64>,
) -> &'static Resource {
    let parts: Vec<Part> = files
        .iter()
        .map(|(f, data)| Part {
            url: leak(format!("{base}/{f}")),
            sha256: leak(crate::resources::manager::sha256_hex(data)),
            size: size.unwrap_or(data.len() as u64),
            file_name: leak(f.to_string()),
            archive: None,
            layout: Layout::File,
        })
        .collect();
    Box::leak(Box::new(Resource {
        id,
        kind: ResourceKind::Model,
        version: "1",
        platform: None,
        parts: Box::leak(parts.into_boxed_slice()),
        dest: "models",
        provides: Provides::Model {
            name,
            family: crate::model::ModelFamilyKind::Yolo5,
        },
        title: leak(format!("Model {name}")),
        description: "fixture",
        license: "MIT",
    }))
}

/// State with a download manager over a temp data root, a fixture model served locally and
/// a fake large model that is never fetched; OpenVINO counts as loaded.
pub(super) fn resources_state() -> (Arc<AppState>, PathBuf) {
    let root = std::env::temp_dir().join(format!("bo_res_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let base = serve_files(vec![
        ("fixture-model.onnx", b"onnx bytes".to_vec()),
        ("fixture-model.yaml", b"NAMES:\n- person\n".to_vec()),
    ]);
    let fixture = model_res(
        "model:fixture-model",
        "fixture-model",
        &base,
        &[
            ("fixture-model.onnx", b"onnx bytes"),
            ("fixture-model.yaml", b"NAMES:\n- person\n"),
        ],
        None,
    );
    let big = model_res(
        "model:big-model",
        "big-model",
        "http://127.0.0.1:9",
        &[("big-model.onnx", b"x")],
        Some(600 * 1024 * 1024),
    );
    let config = Config {
        download_dir: Some(root.clone()),
        models: vec![ModelConfig {
            path: "models/other.onnx".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let provisioner = Arc::new(Provisioner::with_options(ProvisionOptions {
        extra_models: vec![fixture, big],
        ..ProvisionOptions::default()
    }));
    let registry = ModelRegistry::from_handles(
        vec![],
        None,
        RuntimeInfo {
            openvino_version: "2026.0.0-test".into(),
            available_devices: vec!["CPU".into()],
            has_gpu: false,
        },
    );
    let mut state = AppState::new(
        Arc::new(registry),
        Arc::new(Metrics::new("0.0.0")),
        config.clone(),
        root.join("cfg.json"),
    );
    state.resources = Some(ResourcesCtx {
        provisioner,
        provision: Arc::new(Provision::none(&config)),
        openvino_loaded: true,
        ort_loaded: None,
    });
    (Arc::new(state), root)
}

pub(super) async fn resources(state: &Arc<AppState>) -> serde_json::Value {
    let (s, body) = get_text(state, "/v1/resources").await;
    assert_eq!(s, StatusCode::OK);
    serde_json::from_str(&body).unwrap()
}

pub(super) fn row<'a>(j: &'a serde_json::Value, id: &str) -> &'a serde_json::Value {
    j["resources"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["id"] == id)
        .unwrap_or_else(|| panic!("{id} not listed"))
}

pub(super) async fn post_action(
    state: &Arc<AppState>,
    uri: &str,
    body: &str,
) -> (StatusCode, serde_json::Value) {
    let (s, _, b) = call(state, post_form(uri, body, false)).await;
    (s, serde_json::from_slice(&b).unwrap())
}
