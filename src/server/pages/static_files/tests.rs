//! Tests of the served files ([`super`]): the tables, the `?v=` tag, the icons and the manifest, and
//! the list `scripts/ci/check_move.py` compares.

use super::*;

use crate::server::AppState;
use crate::server::test_util::*;

use axum::body::Body;
use axum::http::Request;

use std::sync::Arc;

#[test]
fn a_debug_build_embeds_no_page_so_a_page_edit_needs_no_rebuild() {
    for (name, _, embedded) in STATIC_FILES {
        assert_eq!(embedded.is_empty(), cfg!(debug_assertions), "{name}");
    }
    assert_eq!(
        STATIC_CACHE == "no-cache",
        cfg!(debug_assertions),
        "a debug build must show an edit on the next reload"
    );
}

/// The `?v=` tag follows the content: one changed byte, a renamed file, a byte moved from
/// one file to the next or an added file each give another tag; the same files the same tag.
#[test]
fn the_asset_tag_changes_when_the_content_does() {
    let base: [(&str, &[u8]); 2] = [("a.js", &b"let x = 1;"[..]), ("b.css", &b"p{}"[..])];
    let tag = content_tag(base);
    assert_eq!(tag.len(), 12);
    assert!(tag.bytes().all(|b| b.is_ascii_hexdigit()), "{tag}");
    assert_eq!(content_tag(base), tag, "the same files");
    let changed: [&[(&str, &[u8])]; 4] = [
        &[("a.js", &b"let x = 2;"[..]), ("b.css", &b"p{}"[..])],
        &[("c.js", &b"let x = 1;"[..]), ("b.css", &b"p{}"[..])],
        &[("a.js", &b"let x = 1"[..]), ("b.css", &b";p{}"[..])],
        &[
            ("a.js", &b"let x = 1;"[..]),
            ("b.css", &b"p{}"[..]),
            ("d.png", &b""[..]),
        ],
    ];
    for files in changed {
        assert_ne!(content_tag(files.iter().copied()), tag, "{files:?}");
    }
    // Every page names its assets with the one tag of this process, fixed at the start.
    assert_eq!(asset_tag(), asset_tag());
    assert!(!asset_tag().is_empty());
}

#[cfg(debug_assertions)]
#[test]
fn a_debug_build_names_the_page_it_cannot_read() {
    let e = static_body("no-such-page.js", "").unwrap_err().to_string();
    assert!(e.contains("no-such-page.js"), "{e}");
}

#[tokio::test]
async fn static_assets() {
    let state = test_state();
    let (s, h, b) = call(
        &state,
        Request::get("/favicon.ico").body(Body::empty()).unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h[header::CONTENT_TYPE], "image/x-icon");
    assert_eq!(&b[..4], &[0, 0, 1, 0]);
    let (s, h, b) = call(
        &state,
        Request::get("/static/style.css")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        h[header::CONTENT_TYPE]
            .to_str()
            .unwrap()
            .starts_with("text/css")
    );
    assert!(
        String::from_utf8(b)
            .unwrap()
            .contains(":root[data-theme=\"dark\"] {")
    );
    let (s, _) = get_text(&state, "/nope").await;
    assert_eq!(s, StatusCode::NOT_FOUND);

    // Every page script and the stylesheet, with its Content-Type and cache policy.
    for (name, content_type, _) in STATIC_FILES {
        let body = static_file(name).unwrap();
        assert!(!body.is_empty(), "{name}");
        let (s, h, b) = call(
            &state,
            Request::get(format!("/static/{name}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{name}");
        assert_eq!(h[header::CONTENT_TYPE], *content_type, "{name}");
        assert_eq!(h[header::CACHE_CONTROL], STATIC_CACHE, "{name}");
        assert_eq!(b, body.as_bytes(), "{name}");
        if name.ends_with(".js") {
            assert!(content_type.starts_with("text/javascript"), "{name}");
            // Server values come from data-* attributes, never template tags.
            assert!(!body.contains("{{") && !body.contains("{%"), "{name}");
        }
    }
    for name in [
        "theme.js",
        "shell.js",
        "glossary.js",
        "live.js",
        "sort.js",
        "bench-core.js",
        "bench-shell.js",
        "class-picker.js",
        "model-picker.js",
        "config.js",
        "logs.js",
        "stats.js",
        "test.js",
        "welcome.js",
    ] {
        assert!(static_file(name).is_some(), "{name}");
    }
    for uri in ["/static/nope.js", "/static/..%2Fsrc%2Fmain.rs"] {
        let (s, _) = get_text(&state, uri).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{uri}");
    }
}

/// Every file served under `/static/` and the root icons, with its type and SHA-256, one line each
/// (`scripts/ci/check_move.py`, part `served`, which sets `BOP_SERVED_SNAPSHOT` to keep the list).
/// The router must answer every name in the tables and the icons. It is also asked for the name of
/// every file below `assets/`, which may be no served file: so a lost table entry shows in the list.
#[tokio::test]
async fn served_files_snapshot() {
    use sha2::{Digest as _, Sha256};
    let state = test_state();
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut uris = std::collections::BTreeSet::from(
        [
            "/favicon.ico",
            "/apple-touch-icon.png",
            "/apple-touch-icon-precomposed.png",
        ]
        .map(String::from),
    );
    let tables = STATIC_FILES.iter().map(|(name, _, _)| *name);
    let tables = tables.chain(STATIC_BINARY.iter().map(|(name, _, _)| *name));
    uris.extend(tables.map(|name| format!("/static/{name}")));
    let must_answer = uris.clone();
    let mut folders = vec![root.join("assets")];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                folders.push(path);
            } else {
                let name = path.file_name().unwrap().to_str().unwrap();
                uris.insert(format!("/static/{name}"));
            }
        }
    }
    let mut lines = String::new();
    for uri in uris {
        let (s, h, b) = call(&state, Request::get(&uri).body(Body::empty()).unwrap()).await;
        assert!(
            s == StatusCode::OK || !must_answer.contains(&uri),
            "{uri}: {s}"
        );
        if s == StatusCode::OK {
            let content_type = h[header::CONTENT_TYPE].to_str().unwrap();
            let hash = crate::secret::hex(&Sha256::digest(&b));
            lines.push_str(&format!("{uri}\t{content_type} {hash}\n"));
        }
    }
    if let Some(out) = std::env::var_os("BOP_SERVED_SNAPSHOT").filter(|v| !v.is_empty()) {
        let out = root.join(out);
        std::fs::create_dir_all(out.parent().unwrap()).unwrap();
        std::fs::write(out, lines).unwrap();
    }
}

/// `uri` with no credential: over HTTPS from another machine, or on the plain port.
async fn fetch_anonymous(
    state: &Arc<AppState>,
    uri: &str,
    on_plain_port: bool,
) -> (StatusCode, axum::http::HeaderMap, Vec<u8>) {
    let req = from_peer(Request::get(uri).body(Body::empty()).unwrap(), REMOTE);
    let req = if on_plain_port {
        plain(req)
    } else {
        anonymous(req)
    };
    call(state, req).await
}

/// The PNG at `uri`, answered to nobody signed in on both ports: its width and height and
/// whether every pixel is opaque.
async fn served_png(state: &Arc<AppState>, uri: &str) -> (u32, u32, bool) {
    let mut seen = None;
    for on_plain_port in [false, true] {
        let (s, h, b) = fetch_anonymous(state, uri, on_plain_port).await;
        assert_eq!(s, StatusCode::OK, "{uri} plain={on_plain_port}");
        assert_eq!(h[header::CONTENT_TYPE], "image/png", "{uri}");
        assert_eq!(h[header::CACHE_CONTROL], ICON_CACHE, "{uri}");
        // No session for nobody (the plain port only ever clears the legacy cookie).
        if !on_plain_port {
            assert!(!h.contains_key(header::SET_COOKIE), "{uri}");
        }
        if let Some(first) = &seen {
            assert_eq!(&b, first, "{uri}: the same bytes on both ports");
        }
        seen = Some(b);
    }
    let png = seen.unwrap();
    let img = image::load_from_memory_with_format(&png, image::ImageFormat::Png)
        .unwrap_or_else(|e| panic!("{uri}: {e}"))
        .to_rgba8();
    let opaque = img.pixels().all(|p| p.0[3] == 255);
    (img.width(), img.height(), opaque)
}

/// A Home Screen app: the icons iOS asks the root for, the manifest Chrome reads and every
/// icon it lists, all without a sign-in (browsers fetch them without cookies) and on the
/// plain port too.
#[tokio::test]
async fn the_home_screen_icons_and_manifest_are_open() {
    let state = test_state();
    for uri in ["/apple-touch-icon.png", "/apple-touch-icon-precomposed.png"] {
        // Opaque: iOS shows black where an icon is transparent.
        assert_eq!(served_png(&state, uri).await, (180, 180, true), "{uri}");
    }
    assert_eq!(
        served_png(&state, "/static/apple-touch-icon.png").await,
        (180, 180, true)
    );

    let (s, h, b) = fetch_anonymous(&state, "/static/manifest.webmanifest", true).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(h[header::CONTENT_TYPE], "application/manifest+json");
    let m: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(m["id"], "/");
    assert_eq!(m["name"], "Blue Onyx Prism");
    assert_eq!(m["short_name"], "Prism");
    assert_eq!(m["start_url"], "/");
    assert_eq!(m["scope"], "/");
    assert_eq!(m["display"], "standalone");
    assert_eq!(m["background_color"], "#0f2747");
    assert_eq!(m["theme_color"], "#0f2747");
    let icons = m["icons"].as_array().unwrap();
    let mut purposes = Vec::new();
    for icon in icons {
        let src = icon["src"].as_str().unwrap();
        assert_eq!(icon["type"], "image/png", "{src}");
        let (w, h, opaque) = served_png(&state, src).await;
        assert_eq!(icon["sizes"], format!("{w}x{h}"), "{src}");
        let purpose = icon["purpose"].as_str().unwrap();
        // A maskable icon is cropped by the launcher: it must have no transparent edge.
        if purpose == "maskable" {
            assert!(opaque, "{src}");
        }
        purposes.push((purpose.to_string(), w));
    }
    for want in [("any", 192), ("any", 512), ("maskable", 512)] {
        assert!(
            purposes.contains(&(want.0.to_string(), want.1)),
            "{want:?}: {purposes:?}"
        );
    }
    // Every binary file is served, and listed or the root icon.
    for (name, _, _) in STATIC_BINARY {
        let listed = icons.iter().any(|i| i["src"] == format!("/static/{name}"));
        assert!(listed || *name == "apple-touch-icon.png", "{name}");
    }
}

/// The committed icons are what `scripts/gen_icons.py` draws (CI also runs `--check` in
/// `scripts/ci/python_self_tests.sh`); skipped without a Python 3 unless
/// `BOP_REQUIRE_PYTHON` is set.
#[test]
fn the_committed_icons_are_what_gen_icons_draws() {
    use crate::training::progress::test_python;
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("scripts/gen_icons.py");
    let Some(py) = test_python::python3("gen_icons.py --check") else {
        return;
    };
    let out = test_python::run(py, &["-I", script.to_str().unwrap(), "--check"], "");
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("icons ok"), "{text}");
}
