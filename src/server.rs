//! axum HTTP server: CodeProject.AI compatible detection endpoints plus the web UI
//! (welcome, stats, test, config and logs pages rendered with askama templates from `templates/`).
//! Handler flow and page set modeled on blue-onyx `server.rs` and its templates (MIT).
//!
//! Only the local network is answered ([`network`]): the accept loop closes a connection from
//! outside it before reading anything, and the router's outermost middleware
//! ([`guard::network_rule`]) refuses such a request, or one whose forwarding headers name such a
//! client, with 403 on every route.
//!
//! The listeners ([`listen`]): plain HTTP on `port` and HTTPS on `https_port` serve this same
//! router; HTTP never depends on HTTPS. The plain port answers the open routes only (Blue Iris,
//! status, static files; [`plain_gate`] sends browsers to HTTPS); everything else is HTTPS with a
//! signed-in session or the API token ([`admin_only`], [`auth`]), from every address alike.

use crate::cli::LogReloadHandle;
use crate::config::Config;
use crate::metrics::Metrics;
use crate::registry::ModelRegistry;
use crate::startup::ModelState;
use crate::sync::RwLockExt;
use crate::worker::WorkerHandle;
use askama::Template;
use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{Html, IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use tokio_util::sync::CancellationToken;
use tracing::error;

mod accounts;
mod answer;
mod apply;
mod auth;
mod benchmark;
pub(crate) mod body_budget;
mod browse;
#[cfg(test)]
mod browser_tests;
mod config_page;
mod deadline;
mod detect;
mod devices;
mod diagnostics;
mod form;
#[cfg(test)]
mod gate_tests;
mod guard;
mod home;
mod listen;
mod live;
mod network;
mod page;
mod pages;
mod pick;
mod refine;
mod resources;
mod review;
mod save;
pub(crate) mod side_jobs;
mod status;
mod storage;
#[cfg(test)]
mod test_util;
mod train;
mod walk_cache;

pub(crate) use apply::{apply_config, reload_models, sync_config};
pub(crate) use auth::{FailureLimit, Logins};
use config_page::{
    ConfigView, MessageTemplate, config_loglevel, config_models, config_models_remove, config_page,
    config_restart, config_submit, global_device_label,
};
pub(crate) use detect::{BODY_LIMIT, dispatch};
use detect::{custom_list, detection_custom, detection_default};
use devices::model_selection;
use devices::{DevicesSnapshot, devices_json, devices_snapshot};
use form::encode_uri_component;
#[cfg(test)]
use listen::HEADER_READ_TIMEOUT;
pub use listen::{HttpsPlan, HttpsPort, Listeners, SERVER_STOP_BOUND, bind, serve_on};
use pages::{
    apple_touch_icon, favicon, live_js, logs_json, logs_page, prometheus, static_asset, stats_json,
    stats_page, style_css, test_page, test_submit, update_available, welcome,
};
use resources::{
    models_add, resources_add_to_config, resources_download, resources_export,
    resources_export_cancel, resources_json, resources_remove,
};
use save::{Saved, save_config, save_config_parts, schedule_restart};
// `stop_training_for_exit` is step 1 of the runner's stop timeline (`runner::stop`).
pub(crate) use train::runs::{begin as begin_training, stop_for_exit as stop_training_for_exit};

pub struct AppState {
    pub(crate) registry: Arc<ModelRegistry>,
    pub(crate) metrics: Arc<Metrics>,
    /// The live config (revision, change log, file sync). Every change goes through
    /// [`save_config`] / [`crate::config_store::ConfigStore::update`]. Shared by every
    /// generation of the process.
    pub(crate) config: Arc<crate::config_store::ConfigStore>,
    /// What this generation runs: the config its registry was started with, updated as
    /// changes apply without a restart (live settings, per-model reloads; see
    /// [`apply_config`]). The pages compare it with `config` to show what a restart would
    /// apply. Read it with [`AppState::running`].
    pub(crate) running: arc_swap::ArcSwap<Config>,
    /// One [`apply_config`] at a time.
    pub(crate) apply_lock: std::sync::Mutex<()>,
    /// Config revision [`apply_config`] last applied (0: none yet).
    pub(crate) applied_revision: std::sync::atomic::AtomicU64,
    /// Process start (survives in-process restarts).
    pub(crate) started: Instant,
    pub(crate) config_path: PathBuf,
    /// Runtime log level control; `None` when logging was not initialized by this process.
    pub(crate) log_reload: Option<LogReloadHandle>,
    /// This generation's token, cancelled by `POST /config/restart`: the run loop
    /// (`runner`) then builds the next generation and swaps it in ([`Shared::swap`]).
    pub(crate) restart: CancellationToken,
    /// The restart is for a runtime that got installed ([`AppState::restart_for_runtime`]).
    pub(crate) runtime_restart: std::sync::atomic::AtomicBool,
    /// What a download put in place since this generation started, written by its watcher under
    /// `apply_lock`. Not an update that waits for the next process.
    pub(crate) landed: std::sync::Mutex<std::collections::BTreeSet<&'static str>>,
    /// The run's stop request (Ctrl-C, SIGTERM, the service's Stop): cancelled once when the
    /// process is going away, never by a generation restart. Long jobs that a restart must not
    /// cut off (a dataset export, an X-AnyLabeling import) stop on this one.
    pub(crate) shutdown: CancellationToken,
    /// Download manager and this generation's provisioning plan (None in tests that do not
    /// exercise resources).
    pub(crate) resources: Option<crate::resources::status::ResourcesCtx>,
    /// Benchmark runner (one per process, shared by every generation).
    pub(crate) benchmark: Arc<crate::benchmark::service::BenchmarkService>,
    /// Running exports and imports of the Dataset tab, for the Jobs tab (one per process, shared
    /// by every generation: [`side_jobs`]).
    pub(crate) side_jobs: Arc<side_jobs::SideJobs>,
    /// Wrong API tokens per peer (one list for the process, like the config).
    pub(crate) admin_failures: Arc<std::sync::Mutex<FailureLimit>>,
    /// Wrong passwords and setup codes per peer, the hashing permits (one for the process).
    pub(crate) login: Arc<Logins>,
    /// Accounts, sessions and device cookies (one for the process, like `admin_failures`, so a
    /// restart signs nobody out).
    pub(crate) auth: Arc<crate::accounts::Auth>,
    /// This machine's networks for the network rule and the detection API's refused peers (one
    /// for the process: [`network::lan`]).
    pub(crate) network: Arc<network::lan::NetworkState>,
}

impl std::fmt::Debug for AppState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AppState")
            .field("registry", &self.registry)
            .field("config_path", &self.config_path)
            .field("started", &self.started)
            .field("restart", &self.restart)
            .field("sessions", &self.auth.sessions.len())
            .finish_non_exhaustive()
    }
}

/// The process's view of this machine's networks once its first read landed (waits up to
/// `network::lan::FIRST_READ_WAIT` from [`start_network`]), for `runner`'s [`ProcessParts`].
pub(crate) fn network_state() -> Arc<network::lan::NetworkState> {
    network::lan::NetworkState::system_ready()
}

/// Start reading this machine's network adapters (first thing in a run, so the first read
/// overlaps the rest of the start; [`network_state`] waits for it).
pub(crate) fn start_network() {
    network::lan::NetworkState::system();
}

/// The parts of [`AppState`] one run shares across its generations (each a handle the next
/// generation's state gets too): what [`AppState::assemble`] takes besides a generation's own.
pub(crate) struct ProcessParts {
    pub(crate) metrics: Arc<Metrics>,
    pub(crate) config: Arc<crate::config_store::ConfigStore>,
    pub(crate) config_path: PathBuf,
    pub(crate) started: Instant,
    pub(crate) log_reload: Option<LogReloadHandle>,
    pub(crate) benchmark: Arc<crate::benchmark::service::BenchmarkService>,
    pub(crate) side_jobs: Arc<side_jobs::SideJobs>,
    pub(crate) admin_failures: Arc<std::sync::Mutex<FailureLimit>>,
    pub(crate) login: Arc<Logins>,
    pub(crate) auth: Arc<crate::accounts::Auth>,
    pub(crate) network: Arc<network::lan::NetworkState>,
}

impl AppState {
    /// A generation's state: `parts` shared with the run's other generations, its `registry`,
    /// what it runs (`running`, normalized by the caller), its restart token, the run's stop
    /// token and its resources (None in tests that do not exercise them). The one place an
    /// [`AppState`] is made.
    pub(crate) fn assemble(
        parts: &ProcessParts,
        registry: Arc<ModelRegistry>,
        running: Config,
        restart: CancellationToken,
        shutdown: CancellationToken,
        resources: Option<crate::resources::status::ResourcesCtx>,
    ) -> Self {
        Self {
            registry,
            metrics: parts.metrics.clone(),
            config: parts.config.clone(),
            running: arc_swap::ArcSwap::from_pointee(running),
            apply_lock: std::sync::Mutex::new(()),
            applied_revision: std::sync::atomic::AtomicU64::new(0),
            started: parts.started,
            config_path: parts.config_path.clone(),
            log_reload: parts.log_reload.clone(),
            restart,
            runtime_restart: std::sync::atomic::AtomicBool::new(false),
            landed: std::sync::Mutex::default(),
            shutdown,
            resources,
            benchmark: parts.benchmark.clone(),
            side_jobs: parts.side_jobs.clone(),
            admin_failures: parts.admin_failures.clone(),
            login: parts.login.clone(),
            auth: parts.auth.clone(),
            network: parts.network.clone(),
        }
    }

    /// For tests and the integration tests (`tests/common`): a state of its own, as if a run
    /// had just started with `config` (fresh per-process parts, accounts loaded from its data
    /// root), with no log reload handle, no resources and fresh restart and stop tokens.
    #[doc(hidden)]
    pub fn new(
        registry: Arc<ModelRegistry>,
        metrics: Arc<Metrics>,
        config: Config,
        config_path: PathBuf,
    ) -> Self {
        let mut running = config.clone();
        running.normalize();
        let auth = crate::accounts::Auth::load(&running.data_root(), crate::accounts::now());
        // Unit tests: an account and a session every test request carries unless it says
        // otherwise (`test_util::from_peer`).
        #[cfg(test)]
        test_util::seed_tester(&running.data_root(), &auth);
        let parts = ProcessParts {
            metrics,
            config: Arc::new(crate::config_store::ConfigStore::new(
                config,
                config_path.clone(),
            )),
            config_path,
            started: Instant::now(),
            log_reload: None,
            benchmark: crate::benchmark::service::BenchmarkService::new(),
            side_jobs: Arc::default(),
            admin_failures: Arc::new(std::sync::Mutex::new(FailureLimit::per_address())),
            login: Arc::default(),
            auth: Arc::new(auth),
            // A fixed table, never this machine's: tests decide who is local.
            network: network::lan::NetworkState::fixed(network::Lan::for_tests()),
        };
        Self::assemble(
            &parts,
            registry,
            running,
            CancellationToken::new(),
            CancellationToken::new(),
            None,
        )
    }

    /// What this generation runs now (see [`AppState::running`](field@AppState::running)).
    pub(crate) fn running(&self) -> Arc<Config> {
        self.running.load_full()
    }

    /// End this generation for one that loads a runtime installed since it started. Like `POST
    /// /config/restart`, but the next one starts from the live config, not from the file: nobody
    /// asked for the file to be read again. The flag comes first, because the runner reads it as
    /// soon as the token is cancelled.
    pub(crate) fn restart_for_runtime(&self) {
        self.runtime_restart
            .store(true, std::sync::atomic::Ordering::SeqCst);
        self.restart.cancel();
    }

    /// The current config: one atomic load that never waits, also not while a save writes the
    /// file (see [`crate::config_store`]).
    fn config_read(&self) -> crate::config_store::ConfigRef {
        self.config.read()
    }

    /// Recent log events for the Logs page (kept by the logging setup's reload handle).
    fn log_buffer(&self) -> Option<&crate::logbuf::LogBuffer> {
        self.log_reload.as_ref().map(LogReloadHandle::buffer)
    }
}

/// The open routes: Blue Iris (often on another machine), the readiness probe, static files and
/// the minimal `/v1/config` the pages' restart poller uses. No sign-in, on both ports, for every
/// peer of the local network (the network rule, [`network`], comes first on every route);
/// `router_classification` in the tests checks the list against the expected set, and
/// [`plain_gate`] serves exactly these on the plain port.
fn open_routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/v1/vision/detection", post(detection_default)),
        ("/v1/vision/custom/list", get(custom_list).post(custom_list)),
        ("/v1/vision/custom/{model}", post(detection_custom)),
        ("/v1/status", get(status::readiness)),
        ("/v1/status/updateavailable", get(update_available)),
        ("/v1/config", get(live::config_json)),
        ("/static/style.css", get(style_css)),
        ("/static/live.js", get(live_js)),
        ("/static/{file}", get(static_asset)),
        ("/favicon.ico", get(favicon)),
        ("/apple-touch-icon.png", get(apple_touch_icon)),
        ("/apple-touch-icon-precomposed.png", get(apple_touch_icon)),
    ]
}

/// `m` with the review routes' small body limit ([`review::SMALL_BODY_LIMIT`]): the bulk and
/// settings posts of the Review tab, whose bodies are a few fields. Without a layer a route
/// falls back to the router's [`BODY_LIMIT`] (an upload's).
fn small(m: MethodRouter<Shared>) -> MethodRouter<Shared> {
    m.layer(DefaultBodyLimit::max(review::SMALL_BODY_LIMIT))
}

/// `m` with the sign-in forms' body limit ([`auth::LOGIN_BODY_LIMIT`]): `/login`, `/setup` and
/// the Accounts card, whose bodies are a name and passwords.
fn login_sized(m: MethodRouter<Shared>) -> MethodRouter<Shared> {
    m.layer(DefaultBodyLimit::max(auth::LOGIN_BODY_LIMIT))
}

/// Signing in, out and the first account: nobody is signed in yet, so they take no credential,
/// but they are HTTPS only ([`plain_gate`]) and pass the admin routes' `Host` check
/// ([`login_only`]) and the CSRF guard.
fn login_routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        (
            "/login",
            login_sized(get(auth::login_page).post(auth::login_submit)),
        ),
        ("/logout", post(auth::logout)),
        (
            "/setup",
            login_sized(get(auth::setup_page).post(auth::setup_submit)),
        ),
    ]
}

/// The routes behind sign-in: HTTPS only ([`plain_gate`]), a session or the API token
/// ([`admin_only`]), under an IP address, `localhost` or an `allowed_hosts` name, and no
/// cross-site state changes ([`guard::csrf`]).
fn admin_routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    let mut core = vec![
        ("/", get(welcome)),
        ("/v1/stats", get(stats_json)),
        (auth::METRICS_PATH, get(prometheus)),
        ("/v1/devices", get(devices_json)),
        ("/v1/resources", get(resources_json)),
        ("/v1/resources/download", post(resources_download)),
        ("/v1/resources/remove", post(resources_remove)),
        ("/v1/resources/add-to-config", post(resources_add_to_config)),
        ("/v1/models/add", post(models_add)),
        ("/v1/fs/browse", get(browse::browse)),
        ("/v1/fs/pick", get(pick::status).post(pick::pick)),
        ("/v1/resources/export", post(resources_export)),
        ("/v1/resources/export/cancel", post(resources_export_cancel)),
        ("/v1/storage", get(storage::status)),
        ("/v1/storage/clear", post(storage::clear)),
        ("/v1/storage/exports/remove", post(storage::remove_export)),
        ("/v1/diagnostics", get(diagnostics::download)),
        ("/stats", get(stats_page)),
        ("/test", get(test_page).post(test_submit)),
        ("/v1/test/detect", post(network::clients::test_detect)),
        ("/config", get(config_page).post(config_submit)),
        ("/config/models", post(config_models)),
        ("/v1/models/remove", post(config_models_remove)),
        ("/config/restart", post(config_restart)),
        ("/v1/logs/level", post(config_loglevel)),
        ("/v1/admin-token/rotate", post(auth::rotate)),
        ("/v1/accounts/add", login_sized(post(accounts::add))),
        ("/v1/accounts/remove", login_sized(post(accounts::remove))),
        ("/v1/accounts/unlock", login_sized(post(accounts::unlock))),
        (
            "/v1/accounts/password",
            login_sized(post(accounts::change_password)),
        ),
        (
            "/v1/accounts/sign-out-everywhere",
            login_sized(post(accounts::sign_out_everywhere)),
        ),
        ("/logs", get(logs_page)),
        ("/v1/logs", get(logs_json)),
    ];
    core.extend(train::routes());
    core.extend(review::routes());
    core.extend(refine::routes());
    core.extend(benchmark::routes());
    core
}

/// How a connection reached the server, a request extension the accept loop adds next to
/// `ConnectInfo`: the HTTP port (`Plain`) or the HTTPS port (`Tls`, [`listen`]). The plain port
/// serves the open routes only ([`plain_gate`]); a request without the marker (none outside
/// tests) counts as plain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Transport {
    Plain,
    Tls,
}

/// The router. Every handler reads the generation that is current when its request arrives
/// (see [`Shared`]); a plain `Arc<AppState>` works for tests and makes a fixed one.
pub(crate) fn router(state: impl Into<Shared>) -> Router {
    let shared: Shared = state.into();
    // The pages' `?v=` tag, fixed from the start ([`pages::asset_tag`]).
    pages::asset_tag();
    let mut open = Router::new();
    for (path, method) in open_routes() {
        // The detection API answers `detection_clients` only ([`network::clients`]).
        let method = if path.starts_with("/v1/vision/") {
            method.route_layer(axum::middleware::from_fn_with_state(
                shared.clone(),
                network::clients::gate,
            ))
        } else {
            method
        };
        open = open.route(path, method);
    }
    // A browser's cross-site POST to the detection API, or one under a name that is not this
    // server's, is refused; Blue Iris sends no such headers.
    let open = open.route_layer(axum::middleware::from_fn_with_state(
        shared.clone(),
        guard::open_post,
    ));
    let mut admin = Router::new();
    for (path, method) in admin_routes() {
        admin = admin.route(path, method);
    }
    // RA-032: a request body that stops arriving ends after `deadline::BODY_IDLE_TIMEOUT` (the
    // detection routes, open ones, and the sign-in routes have a total read deadline instead).
    let admin = admin
        .route_layer(axum::middleware::map_request(deadline::idle_body))
        .route_layer(axum::middleware::from_fn(guard::csrf))
        .route_layer(axum::middleware::from_fn_with_state(
            shared.clone(),
            admin_only,
        ));
    let mut login = Router::new();
    for (path, method) in login_routes() {
        login = login.route(path, method);
    }
    let login = login
        .route_layer(axum::middleware::from_fn(deadline::total_body))
        .route_layer(axum::middleware::from_fn(guard::csrf))
        .route_layer(axum::middleware::from_fn_with_state(
            shared.clone(),
            login_only,
        ));
    #[cfg(test)]
    let open = open
        .route("/__test/panic", get(test_panic))
        .route("/__test/blocking-panic", get(test_blocking_panic))
        .route("/__test/transport", get(test_transport));
    open.merge(admin)
        .merge(login)
        .fallback(fallback)
        .layer(DefaultBodyLimit::max(BODY_LIMIT))
        .layer(axum::middleware::from_fn_with_state(
            shared.clone(),
            plain_gate,
        ))
        .layer(axum::middleware::from_fn_with_state(
            shared.clone(),
            guard::network_rule,
        ))
        .layer(axum::middleware::from_fn(guard::legacy_cookie))
        .layer(axum::middleware::from_fn(catch_panic))
        .layer(axum::middleware::map_response(auth::fill_zone))
        .layer(axum::middleware::map_response(guard::security_headers))
        .with_state(shared)
}

/// The browsers' 404 page (`templates/not_found.html`): the rail only when signed in.
#[derive(Template)]
#[template(path = "not_found.html")]
struct NotFoundTemplate {
    page: page::Page,
}

/// 404 for an unknown path: JSON for API clients, a short page on the app's look for browsers
/// ([`wants_html`]). The page has the rail only for a session on HTTPS under an allowed host (the
/// checks `admin_only` makes; an API token is not tried here, so nothing is counted); anyone
/// else gets it signed out, which shows nothing. The path is never echoed (not even escaped),
/// so nothing a client sends appears in the answer.
async fn fallback(
    State(state): State<Arc<AppState>>,
    peer: Result<
        axum::extract::ConnectInfo<std::net::SocketAddr>,
        axum::extract::rejection::ExtensionRejection,
    >,
    transport: Option<axum::Extension<Transport>>,
    headers: HeaderMap,
    uri: axum::http::Uri,
) -> Response {
    if !wants_html(&headers) {
        return answer::json_error(StatusCode::NOT_FOUND, "Not found");
    }
    let user = if transport.is_some_and(|t| t.0 == Transport::Tls)
        && !headers.contains_key(header::AUTHORIZATION)
        && guard::foreign_host(&headers, &uri, &state.config_read().allowed_hosts).is_none()
    {
        match auth::authenticate(&state, peer.ok().map(|c| c.0), &headers, auth::Scope::Admin).await
        {
            auth::Outcome::SignedIn(s) => Some(s.user),
            _ => None,
        }
    } else {
        None
    };
    let page = if user.is_some() {
        page::Page::UNLISTED
    } else {
        page::Page::SIGNED_OUT
    };
    let mut resp = render(&NotFoundTemplate { page });
    *resp.status_mut() = StatusCode::NOT_FOUND;
    auth::no_store(auth::personalize(resp, user.as_deref()).await)
}

/// Test-only route: a handler that panics.
#[cfg(test)]
#[allow(clippy::unused_async, reason = "axum handlers are async")]
async fn test_panic() -> &'static str {
    std::panic::panic_any("test handler panic")
}

/// Test-only route: the request's [`Transport`] marker, as `Debug` (`None` without one).
#[cfg(test)]
#[allow(clippy::unused_async, reason = "axum handlers are async")]
async fn test_transport(t: Option<axum::Extension<Transport>>) -> String {
    format!("{:?}", t.map(|t| t.0))
}

/// Test-only route: a handler whose [`blocking`] closure panics.
#[cfg(test)]
async fn test_blocking_panic() -> &'static str {
    blocking(|| std::panic::panic_any("test blocking panic")).await
}

/// Middleware around every route and every gate (only the time zone and the security headers are
/// outside it): a panic in a handler (or in its [`blocking`] work) becomes a 500 answer instead of a
/// dropped connection. The panic message is logged with the method and
/// path (never the request body). API clients get [`answer::json_error`] `internal error`,
/// browsers a short HTML page.
async fn catch_panic(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    use futures_util::FutureExt;
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let html = wants_html(req.headers());
    match std::panic::AssertUnwindSafe(next.run(req))
        .catch_unwind()
        .await
    {
        Ok(resp) => resp,
        Err(p) => {
            error!(
                %method,
                %path,
                panic = crate::panic::payload_message(p.as_ref()),
                "request handler panicked; answering 500"
            );
            if html {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    Html(
                        "<!doctype html><title>Internal error</title>\
                         <h1>Internal error</h1><p>The server hit an internal error while \
                         handling this page. Details are in the log.</p>",
                    ),
                )
                    .into_response()
            } else {
                answer::json_error(StatusCode::INTERNAL_SERVER_ERROR, "internal error")
            }
        }
    }
}

/// Whether the peer is this machine. A request without a peer address (not from [`serve_on`])
/// is not.
pub(super) fn loopback_peer(peer: Option<std::net::SocketAddr>) -> bool {
    peer.is_some_and(|a| match a.ip() {
        std::net::IpAddr::V4(ip) => ip.is_loopback(),
        // `::1`, or an IPv4 loopback client on a dual-stack socket (`::ffff:127.0.0.1`).
        std::net::IpAddr::V6(ip) => {
            ip.is_loopback() || ip.to_ipv4_mapped().is_some_and(|v4| v4.is_loopback())
        }
    })
}

/// Whether the client is a person on this machine: a loopback peer with no forwarding header.
/// Never a way in (every admin route needs a sign-in); an extra condition of what only makes
/// sense on the server's own screen or must not be done remotely: the native file dialog
/// (`pick`) and the API token's rotation (`auth::rotate`). A proxy that adds no forwarding
/// header cannot be told apart.
pub(super) fn direct_local(peer: Option<std::net::SocketAddr>, headers: &HeaderMap) -> bool {
    loopback_peer(peer) && guard::proxy_header(headers).is_none()
}

/// The peer of a request (what [`serve_on`] adds).
fn peer_of(req: &axum::extract::Request) -> Option<std::net::SocketAddr> {
    req.extensions()
        .get::<axum::extract::ConnectInfo<std::net::SocketAddr>>()
        .map(|c| c.0)
}

/// The request's [`Transport`]; none counts as plain.
fn transport_of(req: &axum::extract::Request) -> Transport {
    req.extensions()
        .get::<Transport>()
        .copied()
        .unwrap_or(Transport::Plain)
}

/// The `Host` check of the admin and login routes: 403 (an HTML page for browsers, else JSON)
/// under a host name that could be a DNS rebinding ([`guard::foreign_host`]). `None` passes.
/// `allowed_hosts` is read per request, so a change applies at once.
fn host_refusal(state: &AppState, req: &axum::extract::Request) -> Option<Response> {
    let foreign = {
        let c = state.config_read();
        guard::foreign_host(req.headers(), req.uri(), &c.allowed_hosts)
    };
    let host = foreign?;
    Some(auth::no_store(guard::host_refused(
        req.headers(),
        req.uri().path(),
        &host,
    )))
}

/// Middleware of the admin routes, every method (inside [`plain_gate`], so HTTPS only):
/// [`host_refusal`], then a session cookie or the API token ([`auth::authenticate`]); a browser
/// without either goes to `/login` (or `/setup` before the first account), other clients get a
/// JSON 401, too many wrong tokens 429. No address passes without one. A signed-in request
/// carries [`auth::SignedIn`], and its HTML pages show the account's name.
pub(super) async fn admin_only(
    State(state): State<Arc<AppState>>,
    mut req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    if let Some(refusal) = host_refusal(&state, &req) {
        return refusal;
    }
    let peer = peer_of(&req);
    // The metrics token opens the route that serves the metrics and nothing else. This layer
    // runs on matched routes only and axum routes the path exactly as sent (no decoding, no
    // `..` or slash folding), so the path equal to the metrics route's is that route and any
    // other spelling is another route or none: refused there, never let through.
    let metrics = req.uri().path() == auth::METRICS_PATH
        && matches!(*req.method(), Method::GET | Method::HEAD);
    let scope = if metrics {
        auth::Scope::Metrics
    } else {
        auth::Scope::Admin
    };
    match auth::authenticate(&state, peer, req.headers(), scope).await {
        auth::Outcome::SignedIn(signed) => {
            let user = (signed.via == auth::Via::Session).then(|| signed.user.clone());
            let poll_load = auth::cookie(req.headers(), auth::POLL_COOKIE).is_some();
            req.extensions_mut().insert(signed);
            let resp = next.run(req).await;
            // Nothing behind the sign-in stays in the browser's cache unless the answer says so
            // (the frames' `private, max-age`).
            let resp = auth::no_store_unless_set(resp);
            let mut resp = auth::personalize(resp, user.as_deref()).await;
            if poll_load {
                auth::clear_poll_cookie(&mut resp);
            }
            resp
        }
        other => auth::refused(&other, req.method(), req.uri(), req.headers(), peer),
    }
}

/// Middleware of `/login`, `/logout` and `/setup`: [`host_refusal`], with no credential.
pub(super) async fn login_only(
    State(state): State<Arc<AppState>>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    match host_refusal(&state, &req) {
        Some(refusal) => refusal,
        None => next.run(req).await,
    }
}

/// The paths of the open routes, `{param}` segments as wildcards (built once).
fn open_paths() -> &'static [&'static str] {
    static PATHS: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    PATHS.get_or_init(|| {
        let mut paths: Vec<&'static str> = open_routes().into_iter().map(|(p, _)| p).collect();
        if cfg!(test) {
            paths.extend([
                "/__test/panic",
                "/__test/blocking-panic",
                "/__test/transport",
            ]);
        }
        paths
    })
}

/// Whether `path` is one of the open routes ([`open_paths`]; a `{param}` segment matches any one
/// non-empty segment).
fn is_open_path(path: &str) -> bool {
    open_paths().iter().any(|pattern| {
        let (mut want, mut got) = (pattern.split('/'), path.split('/'));
        loop {
            match (want.next(), got.next()) {
                (None, None) => return true,
                (Some(w), Some(g)) if w.starts_with('{') && w.ends_with('}') => {
                    if g.is_empty() {
                        return false;
                    }
                }
                (Some(w), Some(g)) if w == g => {}
                _ => return false,
            }
        }
    })
}

/// The HTTPS address of what a plain-port request asked for: `https://<its host>:<port><path>`
/// under the request's own `Host` (when it may be answered under it, [`guard::host_allowed`]),
/// without the client's port, the path and query through [`auth::safe_next`] (else `/`). None:
/// no usable host.
fn https_location(req: &axum::extract::Request, port: u16, allowed: &[String]) -> Option<String> {
    let host = guard::request_host(req.headers(), req.uri())?;
    if !guard::host_allowed(&host, allowed) {
        return None;
    }
    let name = guard::host_part(&host)?;
    let name = if name.contains(':') {
        format!("[{name}]")
    } else {
        name
    };
    let path = req
        .uri()
        .path_and_query()
        .map(|p| p.as_str())
        .and_then(auth::safe_next)
        .unwrap_or("/");
    Some(format!("https://{name}:{port}{path}"))
}

/// The transport gate (inside the network rule, outside everything else): the plain HTTP port
/// serves the open routes only. Anything else there: a browser's GET or HEAD is redirected (308)
/// to the same page over HTTPS ([`https_location`]; a foreign host name gets 403, a down HTTPS
/// listener 503); any other method or client gets a 403 JSON answer naming the HTTPS address. A
/// request with `Authorization` is refused (403) on every path, the open routes included, before
/// anything is compared or counted: the API token is for HTTPS only (Blue Iris sends none). No
/// HSTS: with a self-signed certificate it would make the browser's warning impossible to click
/// through.
pub(super) async fn plain_gate(
    State(state): State<Arc<AppState>>,
    State(https): State<HttpsPort>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let credential = req.headers().contains_key(header::AUTHORIZATION);
    if transport_of(&req) == Transport::Tls || (!credential && is_open_path(req.uri().path())) {
        return next.run(req).await;
    }
    let (allowed, configured) = {
        let c = state.config_read();
        (c.allowed_hosts.clone(), c.https_port)
    };
    let port = https.get();
    let shown_port = port.unwrap_or(configured);
    let location = https_location(&req, shown_port, &allowed);
    let url = location
        .clone()
        .unwrap_or_else(|| format!("https://<this server's address>:{shown_port}/"));
    if credential {
        let resp = auth::no_store(guard::refused(
            StatusCode::FORBIDDEN,
            &HeaderMap::new(),
            "Forbidden",
            format!(
                "This port is plain HTTP, where no credential is accepted (it would travel \
                 unencrypted). Send the API token to {url} instead; it may have been seen on \
                 the network, so consider rotating it (`blue-onyx-prism admin-token --rotate` \
                 on the server)."
            ),
        ));
        // An upload to the detection API is drained as one refused by `detection_clients` is, so
        // the client reads the 403 rather than a reset connection.
        if is_open_path(req.uri().path()) {
            detect::drain_refused(&state.metrics, req).await;
        }
        return resp;
    }
    let headers = req.headers();
    let get = matches!(*req.method(), Method::GET | Method::HEAD);
    let browser_get = get && wants_html(headers);
    if get && !browser_get && req.uri().path() == "/" {
        return blue_iris_root(&url);
    }
    if !browser_get {
        return auth::no_store(guard::refused(
            StatusCode::FORBIDDEN,
            &HeaderMap::new(),
            "Forbidden",
            format!(
                "This port (plain HTTP) serves Blue Iris and the detection API only. The web UI \
                 and the admin API are at {url}, with a sign-in or `Authorization: Bearer <API \
                 token>`."
            ),
        ));
    }
    let Some(location) = location else {
        let host = guard::foreign_host(headers, req.uri(), &allowed).unwrap_or_default();
        return auth::no_store(guard::host_refused(headers, req.uri().path(), &host));
    };
    if port.is_none() {
        return auth::no_store(guard::refused(
            StatusCode::SERVICE_UNAVAILABLE,
            headers,
            "Web UI not available",
            format!(
                "The web UI is served over HTTPS on port {configured}, and that listener is not \
                 running right now: its port may be taken by another program or its \
                 certificate may not load. The server's log says which; it keeps trying. Blue \
                 Iris on this port is not affected."
            ),
        ));
    }
    let value = HeaderValue::from_str(&location).unwrap_or(HeaderValue::from_static("/"));
    auth::no_store(
        (
            StatusCode::PERMANENT_REDIRECT,
            [(header::LOCATION, value)],
            Html(
                "<!doctype html><title>Moved to HTTPS</title><h1>Moved to HTTPS</h1>\
                 <p>The web UI is served over HTTPS. Your browser warns once about the \
                 server's self-signed certificate.</p>",
            ),
        )
            .into_response(),
    )
}

/// `GET` / `HEAD /` on the plain port from anything but a browser: Blue Iris's online check
/// (`Accept: */*`; 0.2.0 answered it with its welcome page). Any answer but an HTTP error keeps
/// Blue Iris's AI online, so this is a 200 that says where the web UI is, never a page of it;
/// browsers still go to HTTPS. Readiness is `/v1/status`.
fn blue_iris_root(https_url: &str) -> Response {
    auth::no_store(
        axum::Json(serde_json::json!({
            "success": true,
            "message": format!(
                "Blue Onyx Prism {}: this port (plain HTTP) serves Blue Iris and the detection \
                 API. The web UI is at {https_url}.",
                crate::VERSION
            ),
        }))
        .into_response(),
    )
}

/// See [`train::runs::queue_busy`]: for the supervisor, which holds back GPU retries meanwhile.
pub(crate) fn training_queue_busy() -> bool {
    train::runs::queue_busy()
}

/// The process-wide router state: the generation (`AppState`) that is current. A generation
/// restart swaps it (`Shared::swap`); the listener stays up. Handlers extract
/// `State<Arc<AppState>>` as before ([`axum::extract::FromRef`]), one `Arc` clone per request,
/// so an in-flight request keeps its generation (and its workers) alive until it finishes.
#[derive(Clone, Debug)]
pub struct Shared {
    current: Arc<std::sync::RwLock<Arc<AppState>>>,
    /// The bound HTTPS port of the process ([`listen`]): one for every generation.
    https: HttpsPort,
}

impl Shared {
    pub(crate) fn new(state: Arc<AppState>) -> Self {
        Self {
            current: Arc::new(std::sync::RwLock::new(state)),
            https: HttpsPort::default(),
        }
    }

    /// The bound HTTPS port of this process (`None` while the HTTPS listener is down).
    pub fn https_port(&self) -> HttpsPort {
        self.https.clone()
    }

    /// The generation new requests are served by.
    pub(crate) fn current(&self) -> Arc<AppState> {
        self.current.read_recover().clone()
    }

    /// Make `state` current; returns the previous generation.
    pub(crate) fn swap(&self, state: Arc<AppState>) -> Arc<AppState> {
        let mut g = self.current.write_recover();
        std::mem::replace(&mut *g, state)
    }
}

impl From<Arc<AppState>> for Shared {
    fn from(state: Arc<AppState>) -> Self {
        Self::new(state)
    }
}

impl axum::extract::FromRef<Shared> for Arc<AppState> {
    fn from_ref(shared: &Shared) -> Self {
        shared.current()
    }
}

/// A handler can take `State<HttpsPort>` next to its `State<Arc<AppState>>`.
impl axum::extract::FromRef<Shared> for HttpsPort {
    fn from_ref(shared: &Shared) -> Self {
        shared.https_port()
    }
}

/// Run blocking handler work (file reads and walks, runtime library probes, page rendering) on
/// tokio's blocking pool so a slow page never holds up the detection routes. A panic in `f`
/// (or a task cancelled by runtime shutdown) unwinds into the handler, and the router's
/// [`catch_panic`] middleware turns it into a 500 answer; the connection stays usable.
pub(crate) async fn blocking<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    match tokio::task::spawn_blocking(f).await {
        Ok(v) => v,
        Err(e) => match e.try_into_panic() {
            Ok(p) => std::panic::resume_unwind(p),
            Err(e) => std::panic::resume_unwind(Box::new(format!(
                "blocking handler task did not finish: {e}"
            ))),
        },
    }
}

/// Whether an `Accept` header of `headers` names `mime` itself: every `Accept` header, every
/// media range, case-insensitive, parameters (`q=`) ignored. A wildcard (`*/*`, `text/*`) names
/// nothing: `fetch` sends `*/*` by default, and scripts must keep their JSON.
fn accepts(headers: &HeaderMap, mime: &str) -> bool {
    headers
        .get_all(header::ACCEPT)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .any(|range| {
            range
                .split(';')
                .next()
                .is_some_and(|t| t.trim().eq_ignore_ascii_case(mime))
        })
}

/// Whether the client asks for HTML ([`accepts`] `text/html`): browsers; everything else, a
/// request without `Accept` included, gets JSON.
pub(super) fn wants_html(headers: &HeaderMap) -> bool {
    accepts(headers, "text/html")
}

/// Whether the client asks for JSON ([`accepts`] `application/json`): scripts and `data-ajax`
/// forms; everything else, a request without `Accept` included, gets the HTML page.
pub(super) fn wants_json(headers: &HeaderMap) -> bool {
    accepts(headers, "application/json")
}

pub(super) fn render<T: Template>(t: &T) -> Response {
    html(t.render())
}

/// A rendered page, or a 500 naming the template error.
pub(super) fn html(page: askama::Result<String>) -> Response {
    match page {
        Ok(html) => Html(html).into_response(),
        Err(e) => {
            error!("template rendering failed: {e}");
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("template error: {e}"),
            )
                .into_response()
        }
    }
}

/// Short state, badge class and detail of a worker for the pages. Ready stays exactly
/// "Ready" and a failure starts with "Failed:" (the HTTP integration tests poll for both). A model
/// that serves away from a hung GPU is Ready and says so in its detail.
pub(super) fn state_view(w: &WorkerHandle) -> (String, &'static str, Option<String>) {
    state_view_with(w, home::gpu_hung(w, crate::worker::hung_device))
}

/// [`state_view`] for a page that already asked [`home::gpu_hung`] (`gpu_hung`: its answer).
pub(super) fn state_view_with(
    w: &WorkerHandle,
    gpu_hung: Option<String>,
) -> (String, &'static str, Option<String>) {
    match w.state.get() {
        ModelState::Ready => ("Ready".into(), "ok", gpu_hung),
        ModelState::Failed(m) => ("Failed:".into(), "fail", Some(m)),
        ModelState::Initializing if w.accepts_while_initializing() => {
            ("Lazy".into(), "lazy", Some("loads on first request".into()))
        }
        // Only a download wait's detail is tagged one; a compile, a hand-over or any other
        // detail is "Loading" (QA-121).
        ModelState::Initializing => match w.state.detail_kind() {
            Some((d, true)) => ("Waiting for download".into(), "wait", Some(d)),
            Some((d, false)) => ("Loading".into(), "loading", Some(d)),
            None => ("Loading".into(), "loading", None),
        },
    }
}

pub(super) fn default_name(reg: &ModelRegistry) -> String {
    reg.default_model()
        .map(|w| w.name.clone())
        .unwrap_or_default()
}

#[cfg(test)]
mod tests;
