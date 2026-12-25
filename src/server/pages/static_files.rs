//! The files served under `/static/` and the root icons: their tables ([`STATIC_FILES`],
//! [`STATIC_BINARY`]), handlers and cache times, and the `?v=` tag on the pages' URLs
//! ([`asset_tag`]). A release build embeds the scripts and the stylesheet, a debug build reads
//! them from `assets/` ([`static_body`]).

use crate::server::answer::json_error;
use axum::extract::Path;
use axum::extract::rejection::PathRejection;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::borrow::Cow;

const CSS: &str = "text/css; charset=utf-8";

const JS: &str = "text/javascript; charset=utf-8";

/// The text of `assets/<file>` in a release build. A debug build embeds nothing: `include_str!`
/// alone makes cargo recompile the crate when the file changes, however the body is used, so the
/// embedded copy has to go for a page edit to need no rebuild ([`static_body`] reads the file).
#[cfg(not(debug_assertions))]
macro_rules! embedded {
    ($file:literal) => {
        include_str!(concat!("../../../assets/", $file))
    };
}

#[cfg(debug_assertions)]
macro_rules! embedded {
    ($file:literal) => {
        ""
    };
}

macro_rules! asset {
    ($file:literal, $content_type:expr) => {
        ($file, $content_type, embedded!($file))
    };
}

/// Files served under `/static/<name>`: name, Content-Type, embedded body (empty in a debug
/// build, use [`static_body`]). Every page script lives here (the CSP allows `script-src 'self'`
/// only: no inline scripts, handlers or style attributes); pages pass server values through
/// `data-*` attributes.
pub(in crate::server) static STATIC_FILES: &[(&str, &str, &str)] = &[
    asset!("style.css", CSS),
    asset!("theme.js", JS),
    asset!("live.js", JS),
    asset!("dom.js", JS),
    asset!("glossary.js", JS),
    asset!("shell.js", JS),
    asset!("time.js", JS),
    asset!("sort.js", JS),
    asset!("bench-core.js", JS),
    asset!("bench-charts.js", JS),
    asset!("bench-shell.js", JS),
    asset!("bench-frames.js", JS),
    asset!("bench-run.js", JS),
    asset!("bench-compare.js", JS),
    asset!("bench-tune.js", JS),
    asset!("bench-history.js", JS),
    asset!("bench-images.js", JS),
    asset!("config.js", JS),
    asset!("logs.js", JS),
    asset!("stats.js", JS),
    asset!("test.js", JS),
    asset!("train-area.js", JS),
    asset!("train-import.js", JS),
    asset!("train-autolabel.js", JS),
    asset!("train-train.js", JS),
    asset!("train-models.js", JS),
    asset!("train-jobs.js", JS),
    asset!("train-dataset.js", JS),
    asset!("train-refine.js", JS),
    asset!("train-metrics.js", JS),
    asset!("browse.js", JS),
    asset!("class-picker.js", JS),
    asset!("model-picker.js", JS),
    asset!("review-rules.js", JS),
    asset!("review-touch.js", JS),
    asset!("review-need.js", JS),
    asset!("review-draft.js", JS),
    asset!("review-pace.js", JS),
    asset!("review-keys.js", JS),
    asset!("review-bulk.js", JS),
    asset!("review-view.js", JS),
    asset!("review-spots.js", JS),
    asset!("review-panel-width.js", JS),
    asset!("review-filters.js", JS),
    asset!("review-rescan.js", JS),
    asset!("review-lock.js", JS),
    asset!("review.js", JS),
    asset!("welcome.js", JS),
    asset!("manifest.webmanifest", "application/manifest+json"),
];

/// `Cache-Control` of a static file. A debug build must show an edit on the next reload.
const STATIC_CACHE: &str = if cfg!(debug_assertions) {
    "no-cache"
} else {
    "public, max-age=3600"
};

/// The body of the static file `name`: the embedded copy.
#[cfg(not(debug_assertions))]
fn static_body(_name: &str, embedded: &'static str) -> std::io::Result<Cow<'static, str>> {
    Ok(Cow::Borrowed(embedded))
}

/// The body of the static file `name`, read from the source tree on every request, so a JS or CSS
/// edit needs a reload and no rebuild. There is no embedded copy to fall back on ([`embedded`]): a
/// debug binary moved off its source tree fails here, and says so.
#[cfg(debug_assertions)]
fn static_body(name: &str, _embedded: &'static str) -> std::io::Result<Cow<'static, str>> {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("assets")
        .join(name);
    std::fs::read_to_string(&path)
        .map(Cow::Owned)
        .map_err(|e| std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

/// Body of the static file `name` (`"bench-shell.js"`), for tests that check page code.
#[cfg(test)]
pub(in crate::server) fn static_file(name: &str) -> Option<&'static str> {
    let (_, _, embedded) = STATIC_FILES.iter().find(|(n, _, _)| *n == name)?;
    let body = static_body(name, embedded).ok()?;
    Some(Box::leak(body.into_owned().into_boxed_str()))
}

static FAVICON_ICO: &[u8] = include_bytes!("../../../assets/favicon.ico");

const PNG: &str = "image/png";

/// `Cache-Control` of the icons: they change with a release at most, and a stale one only looks old.
const ICON_CACHE: &str = "public, max-age=86400";

/// Binary files served under `/static/<name>` (flat names, `{file}` matches no `/`): name,
/// Content-Type, body. Always embedded, in a debug build too: they are made by
/// `scripts/gen_icons.py` (`--check` in CI), never edited by hand. The manifest
/// (`manifest.webmanifest`) lists the `icon-*` ones; `/apple-touch-icon.png` serves the first.
static STATIC_BINARY: &[(&str, &str, &[u8])] = &[
    (
        "apple-touch-icon.png",
        PNG,
        include_bytes!("../../../assets/icons/apple-touch-icon.png"),
    ),
    (
        "icon-192.png",
        PNG,
        include_bytes!("../../../assets/icons/icon-192.png"),
    ),
    (
        "icon-512.png",
        PNG,
        include_bytes!("../../../assets/icons/icon-512.png"),
    ),
    (
        "icon-maskable-512.png",
        PNG,
        include_bytes!("../../../assets/icons/icon-maskable-512.png"),
    ),
];

/// The `?v=` tag on every `/static/` URL a page names (`/static/live.js?v=<tag>`), so a browser
/// that keeps a file for [`STATIC_CACHE`] fetches it again once it changed. A release build
/// hashes what it embeds ([`STATIC_FILES`] and [`STATIC_BINARY`], [`content_tag`]): the tag
/// changes with any asset, and only then, so a release that changes none keeps the browsers'
/// copies. A debug build has no embedded copy to hash (it reads the files per request,
/// [`static_body`], and sends `no-cache`), so its tag is the process's start time. Computed once:
/// [`crate::server::router`] asks for it at start, every page after.
pub(crate) fn asset_tag() -> &'static str {
    static TAG: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    TAG.get_or_init(|| {
        if cfg!(debug_assertions) {
            let start = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            format!("{:x}", start.as_millis())
        } else {
            content_tag(
                STATIC_FILES
                    .iter()
                    .map(|(name, _, body)| (*name, body.as_bytes()))
                    .chain(STATIC_BINARY.iter().map(|(name, _, body)| (*name, *body))),
            )
        }
    })
}

/// 12 hex digits of the SHA-256 of `files` (name, body), each part length-prefixed so moving a
/// byte from one file or name to the next changes the tag too.
fn content_tag<'a>(files: impl IntoIterator<Item = (&'a str, &'a [u8])>) -> String {
    use sha2::{Digest as _, Sha256};
    let mut hash = Sha256::new();
    for (name, body) in files {
        for part in [name.as_bytes(), body] {
            hash.update((part.len() as u64).to_le_bytes());
            hash.update(part);
        }
    }
    let digest: Vec<u8> = hash.finalize().iter().take(6).copied().collect();
    crate::secret::hex(&digest)
}

/// One entry of [`STATIC_FILES`] or [`STATIC_BINARY`]; 404 (JSON, like the router's fallback) for
/// any other name.
fn serve_static(name: &str) -> Response {
    if let Some((_, content_type, body)) = STATIC_BINARY.iter().find(|(n, _, _)| *n == name) {
        return (
            [
                (header::CONTENT_TYPE, *content_type),
                (header::CACHE_CONTROL, ICON_CACHE),
            ],
            *body,
        )
            .into_response();
    }
    let Some((_, content_type, embedded)) = STATIC_FILES.iter().find(|(n, _, _)| *n == name) else {
        return json_error(StatusCode::NOT_FOUND, format!("Not found: /static/{name}"));
    };
    match static_body(name, embedded) {
        Ok(body) => (
            [
                (header::CONTENT_TYPE, *content_type),
                (header::CACHE_CONTROL, STATIC_CACHE),
            ],
            body,
        )
            .into_response(),
        Err(e) => json_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "A debug build reads its pages from the source tree and could not read one \
                 ({e}). Run it where it was built, or use a release build."
            ),
        ),
    }
}

/// `GET /static/{file}`: the page scripts, the stylesheet, the web app manifest and its icons. A
/// name that is not valid UTF-8 names none of them: 404 as well.
pub(in crate::server) async fn static_asset(file: Result<Path<String>, PathRejection>) -> Response {
    match file {
        Ok(Path(file)) => serve_static(&file),
        Err(_) => json_error(
            StatusCode::NOT_FOUND,
            "Not found: the file name under /static/ is not valid UTF-8 text",
        ),
    }
}

pub(in crate::server) async fn style_css() -> Response {
    serve_static("style.css")
}

/// Shared page script: polls `GET /v1/config` and keeps the header's pending-restart indicator
/// (and the pages that listen) up to date.
pub(in crate::server) async fn live_js() -> Response {
    serve_static("live.js")
}

/// `GET /apple-touch-icon.png` (and `-precomposed`): iOS asks the site's root for it when a page is
/// added to the Home Screen without a `<link rel="apple-touch-icon">` it could read, so it is open.
pub(in crate::server) async fn apple_touch_icon() -> Response {
    serve_static("apple-touch-icon.png")
}

pub(in crate::server) async fn favicon() -> Response {
    (
        [
            (header::CONTENT_TYPE, "image/x-icon"),
            (header::CACHE_CONTROL, ICON_CACHE),
        ],
        FAVICON_ICO,
    )
        .into_response()
}

#[cfg(test)]
mod tests;
