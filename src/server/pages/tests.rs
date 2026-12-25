//! Tests of the read-only pages and the assets ([`super`]): what the pages say, the served files,
//! the shell on every page, and the rules of the style sheet.

use super::*;

use crate::server::test_util::*;

use crate::cli::LogReloadHandle;
use crate::config::{Config, LogLevel};

use axum::http::{StatusCode, header};

use std::sync::Arc;
use std::time::Duration;

#[tokio::test]
async fn the_update_check_can_be_turned_off_and_then_asks_nobody() {
    let state = test_state_with(|c| c.check_updates = false);
    let r = update_available(State(state)).await.into_response();
    assert_eq!(r.status(), StatusCode::OK);
    let b = axum::body::to_bytes(r.into_body(), 1 << 20).await.unwrap();
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(
        (v["success"].as_bool(), v["updateAvailable"].as_bool()),
        (Some(false), Some(false))
    );
    assert!(
        v["message"].as_str().unwrap().contains("check_updates"),
        "{v}"
    );
}

use axum::body::Body;
use axum::http::Request;

/// Ours counts as ours in every spelling of its path, also when its file is gone.
#[test]
fn a_damaged_openvino_of_ours_is_not_another_one() {
    let dir = crate::test_dirs::TempDir::new("home-openvino");
    let (root, elsewhere) = (dir.join("data"), dir.join("elsewhere"));
    for folder in [root.join("openvino"), elsewhere.clone()] {
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("lib"), b"").unwrap();
    }
    let linked = dir.join("linked");
    crate::test_dirs::link_dir(&root, &linked);
    let cpu = ["CPU".to_string()];
    let runs = |lib: &std::path::Path| another_openvino_runs(&cpu, Some(lib), &root);
    assert!(!runs(&root.join("openvino/lib")));
    assert!(!runs(&linked.join("openvino/lib")), "the same folder");
    assert!(!runs(&root.join("openvino/gone")));
    assert!(runs(&elsewhere.join("lib")));
    assert!(another_openvino_runs(&cpu, None, &root));
    assert!(!another_openvino_runs(&[], Some(&elsewhere), &root));
}

#[test]
fn uptime_format() {
    assert_eq!(format_uptime(Duration::from_secs(5)), "5s");
    assert_eq!(format_uptime(Duration::from_secs(65)), "1m 5s");
    assert_eq!(format_uptime(Duration::from_secs(3 * 3600 + 5)), "3h 0m 5s");
    assert_eq!(format_uptime(Duration::from_secs(90_061)), "1d 1h 1m 1s");
}

/// Home and Stats rank their rows by the benchmark (`data-best` = the model's place in the
/// cross-model ranking; `/v1/stats` `best`), unbenchmarked models without one (after the
/// ranked ones, in config order).
/// Home suggests collecting while it is off; on a machine that cannot train it says so there.
#[tokio::test]
async fn home_says_that_this_machine_cannot_train_before_you_collect() {
    use crate::backend::detect::HardwareInfo;
    use crate::training::capability::{capability, host_for_tests};
    let none = capability(&HardwareInfo::new("windows", "x86_64", vec![]), None);
    let home = async |state: &Arc<AppState>, cap| {
        let b = welcome_page(state, cap).into_body();
        let b = axum::body::to_bytes(b, usize::MAX).await.unwrap();
        String::from_utf8(b.to_vec()).unwrap()
    };
    let off = test_state_with(|c| c.collect.enabled = false);
    let html = home(&off, &none).await;
    assert!(html.contains("Turn on collecting"), "{html}");
    assert_eq!(html.matches("cannot train a model").count(), 1, "{html}");
    let trains = host_for_tests();
    assert!(!home(&off, &trains).await.contains("cannot train"));
    let on = test_state_with(|c| c.collect.enabled = true);
    assert!(!home(&on, &none).await.contains("cannot train"));
}

#[tokio::test]
async fn home_and_stats_carry_the_benchmark_rank() {
    use crate::benchmark::report::test_support::{graded, model};
    use crate::benchmark::report::{BenchmarkResults, HardwareSummary, RuntimeVersions};
    let state = test_state();
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("data-sort=\"models\" data-sort-default=\"best\""));
    assert!(!home.contains("data-best="), "no results, no ranks");
    let mut a = model(vec![graded("openvino:cpu", 10.0, Some(0.9))], None);
    a.model = "<b>evil</b>".into();
    let mut b = model(vec![graded("openvino:cpu", 10.0, Some(0.2))], None);
    b.model = "other".into();
    BenchmarkResults::new(
        HardwareSummary::default(),
        RuntimeVersions::default(),
        vec![b, a],
    )
    .save(&crate::benchmark::results_path(&state.config_path))
    .unwrap();
    let (_, home) = get_text(&state, "/").await;
    assert!(
        home.contains("data-model=\"&#60;b&#62;evil&#60;/b&#62;\" data-best=\"1\">"),
        "{home}"
    );
    assert!(home.contains("<tr class=\"st-fail\" data-model=\"ipcam-general\">"));
    let (_, stats) = get_text(&state, "/stats").await;
    assert!(stats.contains("data-sort=\"models\" data-sort-default=\"best\""));
    assert!(stats.contains("data-best=\"1\">"), "{stats}");
    let (_, json) = get_text(&state, "/v1/stats").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(v["models"][0]["best"].is_null(), "{v}");
    assert_eq!(v["models"][1]["best"], 1);
    assert!(static_file("stats.js").is_some_and(|js| js.contains("\"data-best\"")));
}

/// One written form for a device: Home and Stats name a loaded model's device by its spec with
/// the index (`openvino:gpu.0`, from a spec stored without it), the adapter's name under it;
/// never the runtime's `GPU` nor the provider string (which stays the API's
/// `executionProvider`). Before it loads: where it is headed and "not loaded".
#[tokio::test]
async fn home_and_stats_write_a_device_as_its_spec() {
    let state = test_state();
    let (_, json) = get_text(&state, "/v1/stats").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["models"][0]["deviceDetail"], "not loaded", "{v}");
    assert!(
        v["models"][0]["deviceSpec"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "{v}"
    );
    let w = state.registry.workers()[0].clone();
    *w.device.write().unwrap() = Some(crate::backend::DeviceInfo {
        requested: "auto".into(),
        actual: "GPU".into(),
        full_name: "Intel(R) UHD Graphics 630 (iGPU)".into(),
        fell_back: false,
        runtime: crate::backend::Runtime::OpenVino,
        spec: "openvino:gpu".into(),
    });
    w.state.set(crate::startup::ModelState::Ready);
    let cell = "<td class=\"dev\" data-label=\"Device\">openvino:gpu.0<span class=\"sub\">\
                    Intel(R) UHD Graphics 630 (iGPU)</span></td>";
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains(cell), "{home}");
    assert!(
        home.contains("<span class=\"v\">openvino:gpu.0"),
        "Running on: {home}"
    );
    let (_, stats) = get_text(&state, "/stats").await;
    assert!(stats.contains(cell), "{stats}");
    assert!(!stats.contains("OpenVINO GPU ("), "{stats}");
    let (_, json) = get_text(&state, "/v1/stats").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    let m = &v["models"][0];
    assert_eq!(m["deviceSpec"], "openvino:gpu.0");
    assert_eq!(m["deviceDetail"], "Intel(R) UHD Graphics 630 (iGPU)");
    assert_eq!(m["device"], "GPU", "`device` keeps its meaning");
    assert_eq!(
        m["executionProvider"],
        "OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))"
    );
    let js = static_file("stats.js").unwrap();
    assert!(js.contains("m.deviceSpec") && js.contains("m.deviceDetail"));
}

/// Home's first line follows the default model (built in test states, never the machine's
/// devices): Ready with no banner while it serves, even beside a failed model; a lazy
/// default serves too; a loading default is not ready, with the info banner.
#[tokio::test]
async fn home_ready_follows_the_default_model() {
    use crate::startup::ModelState;
    let state = test_state();
    let workers = state.registry.workers();
    workers[0].state.set(ModelState::Ready);
    let (_, home) = get_text(&state, "/").await;
    assert!(
        home.contains(
            "<p class=\"home-status is-ready\" id=\"home-status\">Ready (1 other model did \
                 not load; see Models below).</p>"
        ),
        "{home}"
    );
    assert!(!home.contains("id=\"home-banner\""), "{home}");
    assert!(
        home.contains("<td>Ready</td>"),
        "the HTTP tests poll for it"
    );
    workers[0].state.set_initializing("compiling on CPU");
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("Not ready: the default model ipcam-general is still loading."));
    assert!(
        home.contains("<div class=\"note-info home-banner\" id=\"home-banner\" role=\"status\">")
    );
    assert!(home.contains("nothing yet: 1 model loading"), "{home}");

    // No model enabled: a sentence instead of a table of bare headers.
    let none = crate::server::test_util::test_state_no_models();
    let (_, home) = get_text(&none, "/").await;
    assert!(
        home.contains(
            "<p class=\"muted\" id=\"home-models-empty\">No model is enabled: enable one \
                 on <a href=\"/config#tab-models\">Config &gt; Models</a>.</p>"
        ),
        "{home}"
    );
    assert!(!home.contains("<table class=\"models rcards\""), "{home}");
}

#[tokio::test]
async fn pages_render_and_escape() {
    let state = test_state();
    let (s, home) = get_text(&state, "/").await;
    assert_eq!(s, StatusCode::OK);
    assert!(home.contains("2026.0.0-test"), "{home}");
    // The footer names the build: version, git commit and build date.
    assert!(
        home.contains(&format!(
            "Blue Onyx Prism {} &middot;",
            crate::long_version()
        )),
        "{home}"
    );
    assert!(home.contains("<td>ipcam-general</td>"));
    // The HTTP integration tests poll for `<td>Ready</td>` / `Failed:` in this page. A
    // failed row is one line plus More: the reason, then the message and its fix.
    assert!(
        home.contains(
            "<td><details class=\"more-line home-fail\"><summary>Failed: it did not load \
                 <span class=\"more-word\" aria-hidden=\"true\">More</span></summary>\
                 <p class=\"detail\">model file not found: x.onnx</p><p class=\"home-fix\">\
                 <a href=\"/logs\">See the log</a>"
        ),
        "{home}"
    );
    // The default failed: not ready, and the banner says Blue Iris gets nothing.
    assert!(home.contains(
        "<p class=\"home-status not-ready\" id=\"home-status\">Not ready: the default \
             model ipcam-general failed to load.</p>"
    ));
    assert!(home.contains("<div class=\"error home-banner\" id=\"home-banner\" role=\"alert\">"));
    assert!(home.contains("href=\"/config#mrow-ipcam-general\""));
    assert!(home.contains("<tr class=\"st-fail\" data-model=\"ipcam-general\">"));
    // A restart badge's reasons open on a tap (live.js PrismTip), not only as a title.
    assert!(
        home.contains("<button type=\"button\" class=\"term tag restart pending-badge\" data-model=\"ipcam-general\" data-key=\"ipcam-general\" data-tip=\""), // QA-116
        "{home}"
    );
    assert!(home.contains("Running on") && home.contains("nothing: no enabled model loaded"));
    // Who the detection API answers (the test state's `lan`), under the status line and
    // again in Usage, with the refused-peer list (none here) beside the first.
    let clients = "Answers Blue Iris from the local network (detection_clients &#34;lan&#34;).";
    assert!(home.contains(&format!(
        "<p class=\"muted\" id=\"home-clients\">{clients}</p>"
    )));
    assert_eq!(home.matches(clients).count(), 2, "{home}");
    // The hardware's More links the Storage card (what uses the disk).
    assert!(home.contains(
        "<div id=\"home-disk\"><span class=\"k\">Disk use</span> <span class=\"v\"><a href=\"/config#storage\">Config &gt; Resources &gt; Storage</a>"
    ));
    // The specs are one line plus More.
    assert!(home.contains("<details class=\"more-line\" id=\"home-hardware\">"));
    assert!(home.contains("OpenVINO devices"));
    // The dataset counts carry the Train area's terms; the review counts fill in from the
    // summary poll (welcome.js).
    for key in ["frames_collected", "frames_to_review", "frames_reviewed"] {
        assert!(home.contains(&format!("data-term=\"{key}\"")), "{key}");
    }
    assert!(home.contains("<span data-home=\"to-review\">&hellip;</span> to review"));
    assert!(!home.contains("Force CPU is on"));
    // Prometheus moved to the footer, Logs is in the rail.
    assert!(home.contains("<a href=\"/logs\"><svg"));
    assert!(home.contains("<a href=\"/prometheus\">Prometheus metrics</a>"));
    assert!(!home.contains("<b>evil</b>") && home.contains("&#60;b&#62;evil"));
    let tag = asset_tag();
    assert!(home.contains(&format!("href=\"/static/style.css?v={tag}\"")));

    let (s, stats) = get_text(&state, "/stats").await;
    assert_eq!(s, StatusCode::OK);
    assert!(!stats.contains("http-equiv=\"refresh\""));
    assert!(stats.contains("<script src=\"/static/stats.js?v="));
    assert!(static_file("stats.js").is_some_and(|js| js.contains("fetch(\"/v1/stats\"")));
    assert!(stats.contains("class=\"stats sticky-first rcards rgrid\""));
    // The device is its spec (a model not loaded: the configured one, legacy `CPU` written
    // as its spec) with the line under it visible (a title a finger cannot open).
    assert!(
        stats.contains("ipcam-general")
            && stats.contains(
                "<td class=\"dev\" data-label=\"Device\">openvino:cpu<span class=\"sub\">not loaded</span></td>"
            ),
        "{stats}"
    );
    assert!(!stats.contains("<b>evil</b>"));
    // One line: the short state, the reason behind a tap-to-pin "?", the way to its fix.
    assert!(
        stats.contains(
            "<td class=\"state\">Failed <button type=\"button\" class=\"term term-q\" \
                 data-tip=\"model file not found: x.onnx\" data-tip-id=\"state-ipcam-general\" \
                 aria-label=\"About ipcam-general's \
                 state\">?</button> <a href=\"/\">fix on Home</a></td>"
        ),
        "{stats}"
    );
    for key in ["fell_back", "dropped", "queue"] {
        assert!(stats.contains(&format!("data-term=\"{key}\"")), "{key}");
    }
    assert!(stats.contains("<p class=\"muted\" id=\"stats-empty\" hidden>"));

    let (s, json) = get_text(&state, "/v1/stats").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["models"][0]["name"], "ipcam-general");
    assert_eq!(v["models"][0]["default"], true);
    assert!(v["residentMemoryBytes"].as_u64().is_some_and(|b| b > 0));
    assert_eq!(
        v["memoryFootprintBytes"].as_u64().is_some(),
        cfg!(target_os = "macos")
    );
    assert_eq!(v["models"][0]["stateClass"], "fail");
    assert_eq!(v["models"][0]["stateShort"], "Failed:");
    assert!(
        v["models"][0]["stateDetail"]
            .as_str()
            .is_some_and(|d| !d.is_empty())
    );
    assert!(static_file("stats.js").is_some_and(|js| js.contains("m.stateShort")));
    assert_eq!(v["models"][0]["runtime"], "-");
    assert_eq!(v["models"][0]["executionProvider"], "not loaded");

    let (s, test) = get_text(&state, "/test").await;
    assert_eq!(s, StatusCode::OK);
    // A failed model is marked in the select, and the page warns before Detect.
    assert!(
        test.contains(
            "<option value=\"ipcam-general\" selected data-warn=\"ipcam-general is not loaded: it \
             failed, so Detect is refused. Home says why and how to fix it.\">ipcam-general \
             (default) &mdash; not loaded</option>"
        ),
        "{test}"
    );
    assert!(test.contains(
        "<p class=\"warn\" id=\"model-warn\" role=\"status\">ipcam-general is not loaded"
    ));
    assert!(test.contains("enctype=\"multipart/form-data\""));
    assert!(test.contains("<p class=\"warn\" id=\"test-no-model\" hidden>"));
    // No model enabled: the page says so, and test.js turns Detect off with an empty select.
    let none = crate::server::test_util::test_state_no_models();
    let (_, test) = get_text(&none, "/test").await;
    assert!(
        test.contains(
            "<p class=\"warn\" id=\"test-no-model\">No model is enabled: enable one on \
                 <a href=\"/config#tab-models\">Config &gt; Models</a>.</p>"
        ),
        "{test}"
    );
    assert!(static_file("test.js").is_some_and(|js| js.contains(
        "if (!modelSel.options.length) document.getElementById(\"detect\").disabled = true;"
    )));

    let (s, cfg) = get_text(&state, "/config").await;
    assert_eq!(s, StatusCode::OK);
    assert!(cfg.contains("name=\"models_json\""));
    assert!(cfg.contains("&#34;ipcam-general&#34;"), "{cfg}");
    assert!(cfg.contains("<option value=\"info\" selected>"));
    // One log level control on this page (the Server form); the JSON is under Advanced.
    assert_eq!(cfg.matches("name=\"log_level\"").count(), 1);
    assert!(!cfg.contains("action=\"/v1/logs/level\""));
    assert!(cfg.contains("<summary>Advanced: Models (JSON)</summary>"));
    assert!(cfg.contains("nav class=\"toc tabs\" role=\"tablist\""));
    assert!(cfg.contains("Local models (not in config)"));
    // Tab panels and the deep-link anchors other pages and the README use.
    for id in [
        "tab-models",
        "tab-resources",
        "tab-server",
        "at-models",
        "at-server",
        "at-restart",
        "inference",
        "logging",
        "resources",
        "local-models",
        "custom-model",
        "models-json",
        "pending-box",
        "downloads",
        "tab-accounts",
        "accounts",
        "admin-token",
    ] {
        assert!(cfg.contains(&format!("id=\"{id}\"")), "missing #{id}");
    }
    // Four tabs; the Accounts and API token cards are on the Accounts tab, after the Server
    // form (whose Save bar then covers everything on the Server tab).
    assert!(cfg.contains("<a role=\"tab\" href=\"#tab-accounts\">Accounts</a>"));
    let at = |needle: &str| cfg.find(needle).unwrap_or_else(|| panic!("{needle}"));
    assert!(at("<section class=\"panel\" id=\"tab-server\">") < at("id=\"server\""));
    assert!(at("id=\"server\"") < at("<section class=\"panel\" id=\"tab-accounts\">"));
    assert!(at("<section class=\"panel\" id=\"tab-accounts\">") < at("id=\"accounts\""));
    assert!(at("id=\"accounts\"") < at("id=\"admin-token\""));
    // Server fields with a glossary term keep the term out of their <label>.
    for (input, term) in [
        ("cfg-bind-address", "bind_address"),
        ("cfg-nms-iou", "nms_iou"),
    ] {
        let field = &cfg[at(&format!("<label for=\"{input}\">"))..at(&format!("id=\"{input}\""))];
        assert!(
            field.contains("</label> ") && field.contains(&format!("data-term=\"{term}\"")),
            "{field}"
        );
    }
    assert!(cfg.contains("data-term=\"dns_rebinding\""));
    assert!(cfg.contains("Static-box suppression, day and night</label> <button type=\"button\" class=\"term term-q\" data-term=\"static_suppression\""));
    // The models JSON has its own form; the Server form carries the checkbox markers.
    assert!(cfg.contains("id=\"models-json-form\""));
    assert!(cfg.contains("name=\"inference_settings\""));
    assert!(cfg.contains("name=\"image_settings\""));
}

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

/// Every page links the manifest, the touch icon and a header colour per scheme; signed in,
/// the nav and the JSON links are there.
#[tokio::test]
async fn pages_link_the_manifest_icon_and_theme_colours() {
    let state = test_state();
    let (s, home) = get_text(&state, "/").await;
    assert_eq!(s, StatusCode::OK);
    for want in [
        "<link rel=\"manifest\" href=\"/static/manifest.webmanifest?v=",
        "<link rel=\"apple-touch-icon\" href=\"/apple-touch-icon.png\">",
        "<meta name=\"apple-mobile-web-app-title\" content=\"Prism\">",
        "<meta name=\"theme-color\" content=\"#0f2747\" media=\"(prefers-color-scheme: light)\">",
        "<meta name=\"theme-color\" content=\"#0a0d12\" media=\"(prefers-color-scheme: dark)\">",
        "<nav aria-label=\"Main\"",
        "<div class=\"endpoints\">",
        "id=\"pending-restart\"",
    ] {
        assert!(home.contains(want), "{want}");
    }
    // The theme colours are the header's (`--head`), light then dark: theme.js sets both
    // metas to the page's theme, so the browser's bar matches the page.
    let css = static_file("style.css").unwrap();
    let (light, dark) = css.split_once(":root[data-theme=\"dark\"] {").unwrap();
    let dark = &dark[..dark.find('}').unwrap()];
    assert!(light.contains("--head: #0f2747;"));
    assert!(dark.contains("--head: #0a0d12;"));
    // One dark block, the only theme switch in the sheet; the Review box colours are drawn
    // over a photo and stay the same in both themes.
    assert!(!css.contains("prefers-color-scheme") && !css.contains("light-dark("));
    assert_eq!(css.matches("[data-theme").count(), 1);
    assert!(!dark.contains("--rv-"), "{dark}");
    // theme.js runs blocking before the stylesheet: the first paint is in the theme.
    let theme = home.find("<script src=\"/static/theme.js?v=").unwrap();
    assert!(theme < home.find("<link rel=\"stylesheet\"").unwrap());
    assert!(home.contains("data-theme-switch hidden"));
    // A Home Screen app has no address bar to come back from raw JSON.
    assert!(css.contains(
        "@media (display-mode: standalone) {\n  footer .endpoints { display: none; }\n}"
    ));
}

/// A page for nobody signed in (login, setup, a refusal) has nothing that leads to a
/// sign-in: no nav links, no JSON links, no restart indicator, no sign-out.
#[tokio::test]
async fn a_page_without_nav_links_nowhere_it_cannot_open() {
    let mut headers = axum::http::HeaderMap::new();
    headers.insert(header::ACCEPT, "text/html".parse().unwrap());
    let page =
        super::super::guard::refused(StatusCode::FORBIDDEN, &headers, "Forbidden", "no".into());
    let body = axum::body::to_bytes(page.into_body(), usize::MAX)
        .await
        .unwrap();
    let html = String::from_utf8(body.to_vec()).unwrap();
    assert!(html.contains("<a class=\"brand\" href=\"/\">"), "{html}");
    assert!(html.contains("rel=\"manifest\""), "{html}");
    for absent in [
        "<nav",
        "href=\"/stats",
        "href=\"/config",
        "class=\"endpoints\"",
        "href=\"/v1/",
        "pending-restart",
        "action=\"/logout\"",
    ] {
        assert!(!html.contains(absent), "{absent}: {html}");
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

/// Attribute names of every tag in `html` (quoted values skipped), with the tag text.
fn tags(html: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    let mut rest = html;
    while let Some(start) = rest.find('<') {
        let after = &rest[start + 1..];
        let mut end = after.len();
        let mut quote: Option<char> = None;
        for (i, c) in after.char_indices() {
            match (quote, c) {
                (Some(q), c) if c == q => quote = None,
                (Some(_), _) => {}
                (None, '"' | '\'') => quote = Some(c),
                (None, '>') => {
                    end = i;
                    break;
                }
                _ => {}
            }
        }
        let tag = &after[..end];
        rest = after.get(end + 1..).unwrap_or("");
        // End tags, comments and the doctype carry no attributes.
        if tag.starts_with(['/', '!']) {
            continue;
        }
        let mut names = Vec::new();
        let mut quote: Option<char> = None;
        let mut word = String::new();
        for c in tag.chars() {
            match (quote, c) {
                (Some(q), c) if c == q => quote = None,
                (Some(_), _) => {}
                (None, '"' | '\'') => quote = Some(c),
                (None, '=') => {
                    names.push(std::mem::take(&mut word).to_ascii_lowercase());
                }
                (None, c) if c.is_whitespace() || c == '/' => {
                    if !word.is_empty() {
                        names.push(std::mem::take(&mut word).to_ascii_lowercase());
                    }
                }
                (None, c) => word.push(c),
            }
        }
        if !word.is_empty() {
            names.push(word.to_ascii_lowercase());
        }
        out.push((tag.to_string(), names));
    }
    out
}

/// The page works under `script-src 'self'; style-src 'self'`: every `<script>` loads a
/// file or is a JSON data block, and no tag carries an `on*=` handler or a `style=`.
fn assert_csp_clean(page: &str, html: &str) {
    for (tag, attrs) in tags(html) {
        // The first word is the element name; the rest are attributes.
        let (name, attrs) = attrs
            .split_first()
            .map_or(("", &[][..]), |(n, a)| (n.as_str(), a));
        if name == "script" {
            assert!(
                attrs.iter().any(|a| a == "src") || tag.contains("type=\"application/json\""),
                "{page}: inline <{tag}>"
            );
        }
        for a in attrs {
            assert!(
                !(a.starts_with("on")
                    && a.len() > 2
                    && a[2..].bytes().all(|b| b.is_ascii_lowercase())),
                "{page}: handler attribute in <{tag}>"
            );
            assert!(a != "style", "{page}: style attribute in <{tag}>");
        }
    }
    // Belt and braces on the raw text.
    assert!(!html.contains("<script>"), "{page}: inline script");
    assert!(!html.contains(" style=\""), "{page}: style attribute");
}

#[tokio::test]
async fn pages_need_no_inline_script_or_style() {
    let state = test_state();
    for page in [
        "/",
        "/stats",
        "/test",
        "/config",
        "/logs",
        "/benchmark/run",
        "/benchmark/compare",
        "/benchmark/tune",
        "/benchmark/history",
        "/benchmark/images",
        "/train/collect",
        "/train/import",
        "/train/autolabel",
        "/train/review",
        "/train/dataset",
        "/train/train",
        "/train/models",
        "/train/jobs",
    ] {
        let (s, html) = get_text(&state, page).await;
        assert_eq!(s, StatusCode::OK, "{page}");
        assert!(html.contains("<script src=\"/static/live.js?v="), "{page}");
        assert_csp_clean(page, &html);
    }
    // A test result page (data: image, JSON in <pre>) and the logs page with capture.
    let img = crate::image::RgbImage {
        width: 8,
        height: 8,
        rgb: vec![100; 8 * 8 * 3],
    };
    let jpeg = crate::image::encode_jpeg(&img, 90).unwrap();
    let mut req = multipart(&[("image", &jpeg), ("model", b"ipcam-general")]);
    req.headers_mut()
        .insert(header::HOST, header::HeaderValue::from_static("127.0.0.1"));
    let (s, _, b) = call(&state, req).await;
    let html = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK, "{html}");
    assert!(html.contains("id=\"server-result\""), "{html}");
    assert_csp_clean("/test (POST)", &html);
    let (_, html) = get_text(&logs_state(), "/logs").await;
    assert!(html.contains("data-capacity=\"2000\""), "{html}");
    // logs.js says there when the Show filter hides every event.
    assert!(html.contains("<p class=\"muted\" id=\"log-empty\" role=\"status\" hidden></p>"));
    assert_csp_clean("/logs", &html);

    // The restart page passes its values as data attributes, HTML-escaped (SV-16).
    let html = super::super::config_page::MessageTemplate {
        page: Page::new("config"),
        heading: "Restarting".into(),
        message: "m".into(),
        refresh_secs: 5,
        refresh_url: "/config\"></p><script>alert(1)</script>".into(),
        restarting: true,
        generation: 7,
        epoch: 42,
    }
    .render()
    .unwrap();
    assert_csp_clean("message", &html);
    assert!(html.contains("data-generation=\"7\""), "{html}");
    assert!(html.contains("data-epoch=\"42\""), "{html}"); // QA-113
    assert!(
        html.contains(
            "data-target=\"/config&#34;&#62;&#60;/p&#62;&#60;script&#62;alert(1)&#60;/script&#62;\""
        ),
        "{html}"
    );
}

/// Every signed-in page draws the one rail (`page::RAIL`) with exactly its own item marked
/// current, and names itself on <body> (Review's narrow rail and full width key on it).
#[tokio::test]
async fn every_page_draws_the_rail_with_its_own_item_current() {
    use crate::server::page::{Page, RAIL, assert_rail};
    let state = test_state();
    let mut pages: Vec<(String, &str)> = [
        ("/", "home"),
        ("/stats", "stats"),
        ("/test", "test"),
        ("/config", "config"),
        ("/logs", "logs"),
    ]
    .map(|(u, k)| (u.to_string(), k))
    .into();
    for b in ["run", "compare", "tune", "history", "images"] {
        pages.push((format!("/benchmark/{b}"), "benchmark"));
    }
    for g in RAIL {
        for i in g.items.iter().filter(|i| i.href.starts_with("/train/")) {
            pages.push((i.href.to_string(), i.key));
        }
    }
    assert_eq!(pages.len(), 19);
    for (uri, key) in pages {
        let (s, html) = get_text(&state, &uri).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        assert_rail(&html, key, &uri);
    }
    // The Config page's restart answer (a POST that would restart this state's server); a
    // job action's answer of the Refine tab: `runs::view`'s `each_tab_renders_only_its_own_cards`.
    let restart = crate::server::config_page::MessageTemplate {
        page: Page::new("config"),
        heading: "Restarting".into(),
        message: "m".into(),
        refresh_secs: 5,
        refresh_url: "/config".into(),
        restarting: true,
        generation: 1,
        epoch: 1,
    };
    assert_rail(&restart.render().unwrap(), "config", "restart");
}

/// The phone drawer: style.css hides the rail and shows the Menu button under one media query,
/// and shell.js closes an open drawer when the window leaves it; both name the same query.
#[test]
fn the_drawer_and_the_rail_switch_at_one_query() {
    let js = static_file("shell.js").unwrap();
    let q = js.split("var NARROW = \"").nth(1).unwrap();
    let q = &q[..q.find('"').unwrap()];
    let css = static_file("style.css").unwrap();
    let at = format!("@media {q}");
    let rules = css_selectors(css);
    for sel in [".rail-slot", ".rail-menu"] {
        assert!(
            rules
                .iter()
                .any(|(within, s)| s == sel && within == std::slice::from_ref(&at)),
            "{sel} under {at}"
        );
    }
}

/// The keyboard focus ring: buttons, links, summaries and fields share the one rule that
/// draws it, and no other rule was pasted into that selector list (a `::placeholder` rule
/// once was, which took the ring off buttons, links and summaries).
#[test]
fn the_focus_ring_rule_keeps_its_whole_selector_list() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let (within, list) = rules
        .iter()
        .find(|(_, s)| s.split(", ").any(|p| p == "button:focus-visible"))
        .expect("the focus ring rule");
    assert!(within.is_empty(), "{within:?}");
    let parts: Vec<&str> = list.split(", ").collect();
    for want in [
        "button:focus-visible",
        "a:focus-visible",
        "summary:focus-visible",
        "input:focus-visible",
        "select:focus-visible",
        "textarea:focus-visible",
    ] {
        assert!(parts.contains(&want), "{want} in {list}");
    }
    assert!(
        parts.iter().all(|p| p.ends_with(":focus-visible")),
        "{list}"
    );
    let at = css.find("button:focus-visible,").unwrap();
    let body = &css[at..];
    let body = &body[body.find('{').unwrap()..body.find('}').unwrap()];
    assert!(body.contains("outline: 2px solid var(--accent)"), "{body}");
    // Example text has its own rule.
    assert!(
        rules
            .iter()
            .filter(|(_, s)| s.contains("::placeholder"))
            .all(|(_, s)| s == "::placeholder"),
        "::placeholder joined to another selector"
    );
}

/// The Models tab's table (`table.tr-results`): a fixed table from a 40rem card, one card per
/// run below that, chosen by the card's width (a container query on its box), never a table
/// that scrolls sideways. The set columns leave the Model column at least 6.5rem.
#[test]
fn the_models_table_is_cards_below_the_width_its_columns_need() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let wide = ["@container tr-results (width >= 40rem)".to_string()];
    let narrow = ["@container tr-results (width < 40rem)".to_string()];
    assert!(css.contains(
        ".scroll:has(> table.tr-results) { container: tr-results / inline-size; overflow-x: \
             visible; }"
    ));
    let under = |within: &[String], sel: &str| rules.iter().any(|(w, s)| w == within && s == sel);
    assert!(under(&wide, "table.tr-results"), "the fixed table");
    assert!(under(&narrow, "table.tr-results"), "the cards");
    assert!(under(
        &narrow,
        "table.tr-results > tbody > tr > td[data-label]::before"
    ));
    // The set columns, three figures, Speed and the buttons, leave Model 6.5rem of 40.
    let width = |sel: &str| -> f64 {
        let at = css
            .find(&format!("{sel} {{ width: "))
            .unwrap_or_else(|| panic!("{sel}"));
        let rest = &css[at + sel.len() + " { width: ".len()..];
        rest[..rest.find("rem").unwrap()].parse().unwrap()
    };
    let set = 3.0 * width("table.tr-results th.tr-c-num")
        + width("table.tr-results th.tr-c-speed")
        + width("table.tr-results th.tr-c-use");
    assert!(set + 6.5 <= 40.0, "{set}rem of set columns");
    // Nothing of it sticks to an edge: it never scrolls.
    let models = &css[css.find("/* The Models tab. Six columns").unwrap()..];
    let models = &models[..models.find("table.tr-results tr[id^=").unwrap()];
    assert!(!models.contains("sticky"), "{models}");
}

/// The Test page marks every model that would not answer Detect now, and says what Detect
/// gets; a ready model has neither.
#[test]
fn the_test_page_warns_for_every_model_that_does_not_answer() {
    use crate::server::status::Kind;
    assert_eq!(model_warning("m", Kind::Ready), ("", String::new()));
    for (kind, note, says) in [
        (
            Kind::Lazy,
            "not loaded yet",
            "the first Detect starts loading it",
        ),
        (
            Kind::Initializing,
            "still loading",
            "gets no detections until it is loaded",
        ),
        (Kind::Failed, "not loaded", "Detect is refused"),
    ] {
        let (n, w) = model_warning("m", kind);
        assert_eq!(n, note);
        assert!(w.starts_with("m is ") && w.contains(says), "{w}");
    }
}

#[tokio::test]
async fn test_page_uses_dispatch_path() {
    let state = test_state();
    let img = crate::image::RgbImage {
        width: 8,
        height: 8,
        rgb: vec![100; 8 * 8 * 3],
    };
    let jpeg = crate::image::encode_jpeg(&img, 90).unwrap();
    let (s, _, b) = call(
        &state,
        multipart(&[
            ("image", &jpeg),
            ("model", b"IPCAM-General.onnx"),
            ("min_confidence", b"0.3"),
        ]),
    )
    .await;
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("Detection failed: Model &#39;ipcam-general&#39; failed to load"));
    assert!(
        page.contains("&#34;command&#34;: &#34;custom&#34;"),
        "{page}"
    );
    assert!(page.contains("value=\"0.3\""));
    // Counted like an API request.
    let w = state.registry.by_name("ipcam-general").unwrap();
    assert_eq!(w.metrics.requests.load(Ordering::Relaxed), 1);

    let (_, _, b) = call(&state, multipart(&[("model", b"ipcam-general")])).await;
    assert!(String::from_utf8(b).unwrap().contains("No image provided"));
    let (_, _, b) = call(&state, multipart(&[("image", &jpeg), ("model", b"zzz")])).await;
    assert!(
        String::from_utf8(b)
            .unwrap()
            .contains("Unknown model &#39;zzz&#39;")
    );
}

#[test]
fn no_objects_line_names_the_threshold_that_ran() {
    // The model's own threshold, its night one when it differs.
    assert_eq!(
        super::no_objects_line("", 0.5, None),
        ("No objects at or above 0.50.".into(), super::LOWER_HINT)
    );
    assert_eq!(
        super::no_objects_line(" ", 0.375, Some(0.3)).0,
        "No objects at or above 0.375 (0.30 on night and IR frames)."
    );
    assert_eq!(
        super::no_objects_line("", 0.4, Some(0.4)).0,
        "No objects at or above 0.40."
    );
    // The form's value wins over both, read like the worker reads it.
    assert_eq!(
        super::no_objects_line("0.3", 0.5, Some(0.2)).0,
        "No objects at or above 0.30."
    );
    assert_eq!(
        super::no_objects_line("45", 0.5, None).0,
        "No objects at or above 0.45."
    );
    assert_eq!(
        super::no_objects_line("500", 0.5, None).0,
        "No objects at or above 0.50."
    );
    assert_eq!(
        super::no_objects_line("abc", 0.6, None).0,
        "No objects at or above 0.60."
    );
    // At the floor there is nothing lower to try.
    assert_eq!(
        super::no_objects_line("0.001", 0.5, None),
        ("No objects at or above 0.01.".into(), "")
    );
}

/// QA-114: `assets/test.js` `PrismTestPage.noneLine` / `effective` print what
/// `no_objects_line` / `worker::effective_threshold` do, over a grid of Threshold field texts,
/// model thresholds and night thresholds. Needs `node` (skipped without it, unless
/// `BOP_REQUIRE_NODE=1`).
#[test]
fn test_js_none_line_matches_the_rust_sentence() {
    let have_node = std::process::Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !have_node {
        assert!(
            std::env::var("BOP_REQUIRE_NODE").as_deref() != Ok("1"),
            "BOP_REQUIRE_NODE=1 but `node` does not run"
        );
        return;
    }
    let mut cases = Vec::new();
    for text in [
        "", " ", "abc", "0", "-1", "0.005", "0.01", "0.3", "0.5", "1", "45", "50", "100", "101",
        "150",
    ] {
        for model in [0.5_f32, 0.375, 0.01] {
            for night in [None, Some(0.3_f32), Some(0.5), Some(0.01)] {
                let (line, hint) = super::no_objects_line(text, model, night);
                cases.push(serde_json::json!({
                    "text": text, "model": model, "night": night,
                    "line": line, "hint": hint,
                    "effective": crate::worker::effective_threshold(
                        text.trim().parse::<f32>().unwrap_or(0.0), model),
                }));
            }
        }
    }
    let dir = crate::test_dirs::TempDir::new("test-js");
    let driver = dir.join("driver.js");
    std::fs::write(
        &driver,
        r#"
const assert = require('assert'), fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const P = vm.runInContext('PrismTestPage', ctx);
for (const c of JSON.parse(process.argv[3])) {
  const m = {t: c.model, night: c.night};
  const [line, hint] = P.noneLine(c.text, m);
  assert.strictEqual(line, c.line, JSON.stringify(c));
  assert.strictEqual(hint, c.hint, JSON.stringify(c));
  const asked = parseFloat(c.text);
  assert.ok(Math.abs(P.effective(asked, c.model) - c.effective) < 1e-6, JSON.stringify(c));
}
assert.strictEqual(P.noneLine('', undefined)[0], 'No objects found.');
console.log('ok');
"#,
    )
    .unwrap();
    let out = std::process::Command::new("node")
        .arg(&driver)
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/assets/test.js"))
        .arg(serde_json::to_string(&cases).unwrap())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "node failed ({}): {}{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn test_page_says_when_nothing_was_found() {
    let state = test_state();
    let result = |none_found: &str, none_hint: &'static str| super::TestResult {
        summary: "0 object(s) from model 'ipcam-general'".into(),
        none_found: none_found.into(),
        none_hint,
        image_data_uri: String::new(),
        json: "{}".into(),
    };
    let (line, hint) = super::no_objects_line("", 0.5, None);
    let html = super::test_template(&state, "", String::new(), None, Some(result(&line, hint)))
        .render()
        .unwrap();
    assert!(
        html.contains(
            "<p class=\"zero-state\">No objects at or above 0.50. <span class=\"muted\">Lower the threshold to see weaker detections.</span></p>"
        ),
        "{html}"
    );
    assert_csp_clean("/test (no objects)", &html);
    // test.js reads each model's threshold from the select.
    assert!(html.contains("data-thresholds=\"{"), "{html}");
    assert!(html.contains("ipcam-general"), "{html}");
    // An answer with boxes has no such line.
    let html = super::test_template(&state, "", String::new(), None, Some(result("", "")))
        .render()
        .unwrap();
    assert!(!html.contains("zero-state"), "{html}");
}

fn logs_state() -> Arc<AppState> {
    let base = test_state();
    let mut state = AppState::new(
        base.registry.clone(),
        base.metrics.clone(),
        base.config_read().clone(),
        base.config_path.clone(),
    );
    state.log_reload = Some(LogReloadHandle::detached(LogLevel::Info));
    Arc::new(state)
}

#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the test lock serializes the tests that set the process-wide zone"
)]
async fn logs_page_and_endpoint() {
    use crate::sync::LockExt;
    let _zone = crate::clock::TEST_LOCK.lock_recover();
    let state = logs_state();
    let buf = state.log_buffer().unwrap().clone();
    buf.push(
        tracing::Level::INFO,
        "blue_onyx_prism::registry",
        "model ready".into(),
    );
    buf.push(
        tracing::Level::WARN,
        "blue_onyx_prism::server",
        "queue <full>".into(),
    );
    buf.push(tracing::Level::DEBUG, "x", "detail".into());

    let (s, page) = get_text(&state, "/logs").await;
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("id=\"logview\""));
    // The server's log level (it writes the config) is a form of its own; the view's
    // controls say they act on this page only.
    assert!(page.contains("<form method=\"post\" action=\"/v1/logs/level\" class=\"inline log-level\" id=\"level-form\">"));
    assert!(page.contains("aria-label=\"View (this page only)\""));
    let view = &page[page.find("log-view").unwrap()..];
    assert!(view.contains("id=\"show-level\"") && !view.contains("level-apply"));
    // No log file in tests, so never capped; the notice shows only when it is.
    assert!(!page.contains("reached its size cap"), "{page}");
    let capped = render(&LogsTemplate {
        page: Page::new("logs"),
        log_levels: level_choices("info"),
        available: true,
        capacity: 10,
        file_capped: true,
    });
    let capped = axum::body::to_bytes(capped.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(String::from_utf8_lossy(&capped).contains("reached its size cap"));
    assert!(page.contains("<option value=\"info\" selected>info</option>"));
    assert!(page.contains("<a href=\"/logs\" aria-current=\"page\">"));

    let (s, body) = get_text(&state, "/v1/logs").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(v["last"], 3);
    assert_eq!(v["entries"].as_array().unwrap().len(), 3);
    assert_eq!(v["entries"][1]["message"], "queue <full>");
    assert_eq!(v["entries"][1]["level"], "WARN");
    assert_eq!(v["level"], "info");

    let (_, body) = get_text(&state, "/v1/logs?after=1&level=warn").await;
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    let e = v["entries"].as_array().unwrap();
    assert_eq!(e.len(), 1);
    assert_eq!(e[0]["seq"], 2);

    let (_, body) = get_text(&state, "/v1/logs?after=3").await;
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert!(v["entries"].as_array().unwrap().is_empty());
    assert_eq!(v["last"], 3);

    let (s, _) = get_text(&state, "/v1/logs?level=loud").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _) = get_text(&state, "/v1/logs?after=x").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);

    // The level control applies through the handle and is saved.
    let (s, _, b) = call(&state, post_form("/v1/logs/level", "level=debug", false)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    assert_eq!(
        Config::load(&state.config_path).unwrap().log_level,
        LogLevel::Debug
    );

    // Without a handle the endpoint says so.
    let plain = test_state();
    let (s, body) = get_text(&plain, "/v1/logs").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["success"], false);
    // Its callers read `error` (answer.rs), logs.js reads `message`.
    assert_eq!(v["error"], NO_LOG_CAPTURE);
    assert_eq!(v["message"], NO_LOG_CAPTURE);
}

/// review-bulk.js reads its followed task through `TrainArea.jobs`: the Review tab must load
/// train-area.js (`train/head.html`, every tab's head) before it.
#[tokio::test]
async fn the_review_tab_loads_the_train_area_before_its_bulk_script() {
    let state = test_state();
    let (s, html) = get_text(&state, "/train/review").await;
    assert_eq!(s, StatusCode::OK);
    let area = html.find("/static/train-area.js?v=");
    let bulk = html.find("/static/review-bulk.js?v=");
    assert!(area.is_some() && bulk.is_some(), "both scripts load");
    assert!(area < bulk, "train-area.js before review-bulk.js");
}

#[tokio::test]
async fn train_tabs_load_the_class_picker() {
    let state = test_state();
    for (uri, own_js) in [
        ("/train/review", "/static/review.js?v="),
        ("/train/dataset", "/static/train-dataset.js?v="),
        ("/train/import", "/static/train-import.js?v="),
        ("/train/autolabel", "/static/train-autolabel.js?v="),
        ("/train/train", "/static/train-train.js?v="),
        ("/config", "/static/config.js?v="),
    ] {
        let (s, html) = get_text(&state, uri).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        if uri == "/train/autolabel" {
            let mp = html.find("/static/model-picker.js?v=");
            assert!(mp.is_some() && mp < html.find(own_js), "{uri}");
        }
        let picker = html.find("/static/class-picker.js?v=");
        let own = html.find(own_js);
        assert!(picker.is_some() && own.is_some(), "{uri}");
        // The picker defines ClassPicker before the page script uses it.
        assert!(picker < own, "{uri}");
    }
    let (_, review) = get_text(&state, "/train/review").await;
    // The date range: two day inputs, a preset select the filters never send (no name), and the
    // two date orders.
    for needle in [
        "<input type=\"date\" name=\"date_from\"",
        "<input type=\"date\" name=\"date_to\"",
        "<input type=\"time\" name=\"time_from\"",
        "<input type=\"time\" name=\"time_to\"",
        "<select id=\"rv-date-preset\"",
        "<option value=\"newest\">Newest first</option>",
        "<option value=\"oldest\">Oldest first</option>",
    ] {
        assert!(review.contains(needle), "{needle}");
    }
    assert!(!review.contains("name=\"rv-date-preset\""));
    // The overview's places, the layout switch, the side panel's width handle (it replaced
    // "Wider panel"), View's Brightness and Contrast (they replaced Brighter / Darker), and no
    // close-up.
    for needle in [
        "id=\"rv-side-top\"",
        "id=\"rv-ov-slot\"",
        "id=\"rv-ov-layout\"",
        "data-view=\"ov-layout\"",
        "id=\"rv-side-resize\"",
        "id=\"rv-bright\"",
        "id=\"rv-contrast\"",
        "id=\"rv-tag-size\"",
    ] {
        assert!(review.contains(needle), "{needle}");
    }
    for gone in [
        "rv-crop",
        "rv-side-wide",
        "data-view=\"brighter\"",
        "data-view=\"darker\"",
    ] {
        assert!(!review.contains(gone), "{gone}");
    }
    // Top to bottom (and in the tab order): the HUD, the frame box, the view buttons under it.
    let at = |needle: &str| review.find(needle).unwrap_or_else(|| panic!("{needle}"));
    assert!(
        at("class=\"rv-hud\"") < at("class=\"rv-frame-box\"")
            && at("class=\"rv-frame-box\"") < at("rv-tools\""),
        "HUD, then the frame box, then the tools"
    );
    // The finger rules (pinch, two-tap box, one finger's drag) come before the page script
    // that reads them.
    let touch = review.find("/static/review-touch.js?v=");
    assert!(
        touch.is_some() && touch < review.find("/static/review.js?v="),
        "review-touch.js before review.js"
    );
    assert!(static_file("review-touch.js").is_some_and(|js| js.contains("ReviewTouch")));
    // The need sentences too.
    let need = review.find("/static/review-need.js?v=");
    assert!(
        need.is_some() && need < review.find("/static/review.js?v="),
        "review-need.js before review.js"
    );
    assert!(static_file("review-need.js").is_some_and(|js| js.contains("ReviewNeed")));
    // The parts split out of review.js (QA-139): each before it, each defining its global.
    for (file, global) in [
        ("review-draft.js", "ReviewDraft"),
        ("review-pace.js", "ReviewPace"),
        ("review-keys.js", "ReviewKeys"),
        ("review-bulk.js", "ReviewBulk"),
        ("review-view.js", "ReviewView"),
        ("review-spots.js", "ReviewSpots"),
        ("review-panel-width.js", "ReviewPanelWidth"),
        ("review-filters.js", "ReviewFilters"),
        ("review-rescan.js", "ReviewRescan"),
        ("review-lock.js", "ReviewLock"),
    ] {
        let part = review.find(&format!("/static/{file}?v="));
        assert!(
            part.is_some() && part < review.find("/static/review.js?v="),
            "{file} before review.js"
        );
        assert!(
            static_file(file).is_some_and(|js| js.contains(&format!("globalThis.{global} ="))),
            "{file}"
        );
    }
    for id in ["rv-draw", "rv-redraw", "rv-view-menu"] {
        assert!(review.contains(&format!("id=\"{id}\"")), "missing #{id}");
    }
    assert!(review.contains("id=\"rv-label-picker\""));
    assert!(review.contains("id=\"rv-show-picker\""));
    assert!(review.contains("<option value=\"both\">found by 2+ labelers</option>"));
    // The dataset check's suggestions (auto=refine; the Refine tab links here with a kind).
    assert!(review.contains("<option value=\"refine\">dataset check suggestions</option>"));
    assert!(review.contains("<select name=\"refine_kind\">"));
    let (_, dataset) = get_text(&state, "/train/dataset").await;
    assert!(dataset.contains("id=\"rv-classes-picker\""));
    let (_, import) = get_text(&state, "/train/import").await;
    assert!(import.contains("id=\"import-al-picker\""));
    let (_, training) = get_text(&state, "/train/autolabel").await;
    assert!(training.contains("id=\"al-picker\""));
    assert!(training.contains("name=\"mode\" value=\"labelers\""));
    assert!(training.contains("name=\"mode\" value=\"model\""));
    assert!(training.contains("id=\"al-hide-unticked\""));
    assert!(training.contains("id=\"al-preset\""));
    assert!(training.contains("id=\"al-model-picker\""));
    assert!(training.contains("name=\"sam3_threshold\""));
    assert!(training.contains("<option value=\"both\">found by 2+ labelers</option>"));
}

/// Phones: the page may use the whole screen (notch insets reach the CSS only with
/// `viewport-fit=cover`), follows the system's light / dark choice from the first paint, and
/// can always be zoomed (WCAG 1.4.4: never `maximum-scale` or `user-scalable`).
#[tokio::test]
async fn the_base_page_covers_the_screen_and_stays_zoomable() {
    let state = test_state();
    for uri in [
        "/",
        "/config",
        "/train/review",
        "/benchmark/compare",
        "/logs",
    ] {
        let (s, html) = get_text(&state, uri).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        assert!(
            html.contains("<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">"),
            "{uri}"
        );
        assert!(
            html.contains("<meta name=\"color-scheme\" content=\"light dark\">"),
            "{uri}"
        );
        assert!(
            !html.contains("user-scalable") && !html.contains("maximum-scale"),
            "{uri}: the page must stay zoomable"
        );
    }
    let css = static_file("style.css").unwrap();
    // The insets are 0 without `viewport-fit=cover`: every use of them depends on it.
    assert!(css.contains("env(safe-area-inset-bottom)"));
    assert!(css.contains("env(safe-area-inset-left)"));
}

/// The declarations of each rule of `css` as (property, value), comments left out. Nested
/// blocks (`@media`) give their inner rules; a rule is what follows the last `{` before a `}`.
fn css_rules(css: &str) -> Vec<Vec<(String, String)>> {
    let mut text = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(start) = rest.find("/*") {
        text.push_str(&rest[..start]);
        rest = rest[start..]
            .find("*/")
            .map_or("", |end| &rest[start + end + 2..]);
    }
    text.push_str(rest);
    text.split('}')
        .filter_map(|chunk| chunk.rsplit_once('{').map(|(_, body)| body))
        .map(|body| {
            body.split(';')
                .filter_map(|d| d.split_once(':'))
                .map(|(p, v)| (p.trim().to_ascii_lowercase(), v.trim().to_string()))
                .collect()
        })
        .collect()
}

/// Each style rule's selector in `css` with the at-rule preludes around it (outermost
/// first), comments and quoted strings skipped.
fn css_selectors(css: &str) -> Vec<(Vec<String>, String)> {
    let (mut out, mut stack, mut prelude) = (Vec::new(), Vec::<String>::new(), String::new());
    let mut chars = css.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut last = ' ';
                for d in chars.by_ref() {
                    if last == '*' && d == '/' {
                        break;
                    }
                    last = d;
                }
            }
            '"' | '\'' => {
                prelude.push(c);
                for d in chars.by_ref() {
                    prelude.push(d);
                    if d == c {
                        break;
                    }
                }
            }
            '{' => {
                let p = prelude.split_whitespace().collect::<Vec<_>>().join(" ");
                if !p.starts_with('@') {
                    out.push((stack.clone(), p.clone()));
                }
                stack.push(p);
                prelude.clear();
            }
            '}' => {
                stack.pop();
                prelude.clear();
            }
            ';' => prelude.clear(),
            _ => prelude.push(c),
        }
    }
    out
}

#[test]
fn css_selectors_know_their_media_blocks() {
    let got = css_selectors(
        "a:hover { x: \"}\" } /* b:hover { } */\n@media (hover: hover) { b:hover { y: 1; } }\nc { }",
    );
    assert_eq!(got.len(), 3, "{got:?}");
    assert_eq!(got[0], (vec![], "a:hover".to_string()));
    assert_eq!(got[1].0, vec!["@media (hover: hover)".to_string()]);
    assert_eq!(got[2], (vec![], "c".to_string()));
}

/// The shell's small fixes: a finger gets a 44 px hit box on the term chips, the table heads'
/// sort buttons (not beside a "?", whose box would overlap) and the brand links; Review's
/// narrow rail puts a badge right of its icon and fits a short window; a card that starts with
/// an h3 opens without a blank band.
#[test]
fn shell_hit_boxes_narrow_rail_and_card_heads() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let within = |media: &str, sel: &str| {
        rules.iter().any(|(w, s)| {
            w.iter().any(|m| m.contains(media)) && s.split(',').any(|x| x.trim() == sel)
        })
    };
    for sel in [
        "button.term.chip::before",
        "th:not(:has(.term-q)) .th-sort::before",
        ".topbar .brand::before",
        ".rail .brand::before",
    ] {
        assert!(within("pointer: coarse", sel), "{sel}");
    }
    assert!(
        !rules
            .iter()
            .any(|(_, s)| s.split(',').any(|x| x.trim() == "th .th-sort::before")),
        "a sort button beside a ? gets no hit box"
    );
    // Room for "132" or "9.5k" (cut to "1…" once): from just past the icon's middle out to
    // the rail's own right padding, 3 px sides.
    assert!(css.contains(
        ".shell[data-page=\"review\"] .rail-slot .rail-badge { position: absolute; top: -2px; \
             left: calc(50% + 0.5rem); max-width: calc(50% - 0.5rem + var(--sp-1));"
    ));
    assert!(css.contains(".rail-slot .rail { padding-left: max(var(--sp-1), env(safe-area-inset-left)); padding-right: var(--sp-1); }"));
    assert!(css.contains(
        ".shell[data-page=\"review\"] .rail-slot .theme-switch legend { position: absolute; \
             width: 1px; height: 1px;"
    ));
    assert!(within(
        "pointer: fine",
        ".shell[data-page=\"review\"] .rail-slot nav a"
    ));
    assert!(
        rules
            .iter()
            .any(|(w, s)| w.is_empty() && s.starts_with(".card > :is(h2, h3):nth-child(1 of "))
    );
}

/// Nothing inside a sideways scroller widens the page: `.scroll` is the containing block of a
/// header's absolute `.sr-only` text (it landed past the window's edge and scrolled the whole
/// Config page), and the Config Models table turns into cards by its box's width (container
/// `mc`), never by the window's, so it never needs a sideways scroll of its own.
#[test]
fn scrollers_hold_what_is_inside_them() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let body = |sel: &str| {
        let i = css
            .find(&format!("\n{sel} {{"))
            .unwrap_or_else(|| panic!("{sel}"));
        let rest = &css[i..];
        rest[..rest.find('}').unwrap()].to_string()
    };
    assert!(body(".scroll").contains("position: relative"));
    assert!(body(".scroll:has(> table.model-card)").contains("container: mc / inline-size"));
    let cards: Vec<&Vec<String>> = rules
        .iter()
        .filter(|(_, sel)| sel == "table.model-card > thead")
        .map(|(within, _)| within)
        .collect();
    assert!(
        cards
            .iter()
            .any(|w| w.iter().any(|p| p.starts_with("@container mc (width <"))),
        "{cards:?}"
    );
    assert!(
        !cards
            .iter()
            .any(|w| w.iter().any(|p| p.contains("max-width: 900px"))),
        "the window no longer decides: {cards:?}"
    );
    // An in-place row menu's items are as wide as their words: a narrow last column once
    // squeezed them to one letter per line.
    assert!(body("details.row-menu.in-place .row-menu-items").contains("min-width: max-content"));
    assert!(!css.contains(".row-menu-items { min-width: 0; }"));
    assert!(css.contains("table.model-card > tbody > tr > td:empty { display: none; }"));
    // Home's Models and Stats: cards while their box is narrower than the table needs, the
    // phones' Sort by with them; the device wraps instead of being cut.
    assert!(body(".cq-cards").contains("container: cq-cards / inline-size"));
    assert!(body(".cq-cards.cq-wide").contains("container-name: cq-cards-wide"));
    for name in ["cq-cards", "cq-cards-wide"] {
        let within = |sel: &str| {
            rules.iter().any(|(w, s)| {
                s == sel
                    && w.iter()
                        .any(|p| p.starts_with(&format!("@container {name} (width <")))
            })
        };
        for sel in [
            "table.rcards > thead",
            ".sort-tools .sort-by",
            ".scroll:has(> table.rcards)",
            "table.stats.rcards td:first-child",
        ] {
            assert!(within(sel), "{name}: {sel}");
        }
    }
    let home = include_str!("../../../templates/welcome.html");
    let stats = include_str!("../../../templates/stats.html");
    assert!(home.contains(
        "<div class=\"cq-cards\"><div class=\"scroll\">\n<table class=\"models rcards\""
    ));
    assert!(stats.contains("<div class=\"cq-cards cq-wide\"><div class=\"scroll\""));
    assert!(css.contains("table.models td.dev, table.stats td.dev { white-space: normal;"));
    assert!(!css.contains("td.trunc"));
    assert!(!home.contains("class=\"trunc\"") && !stats.contains("class=\"trunc\""));
}

/// Phones and tablets: a tap leaves `:hover` set (iOS until the next tap elsewhere), so a
/// hover fill such as `button.danger:hover` stayed red after a tap and a cancelled confirm.
/// Every `:hover` rule is inside an `@media` whose condition has `hover: hover`; the
/// `:focus-visible` and `[aria-expanded]` twins that shared a rule with one stay outside.
#[test]
fn hover_styles_apply_only_where_a_pointer_hovers() {
    let css = static_file("style.css").unwrap();
    let rules = css_selectors(css);
    let bare: Vec<&String> = rules
        .iter()
        .filter(|(within, sel)| {
            sel.contains(":hover")
                && !within
                    .iter()
                    .any(|w| w.starts_with("@media") && w.contains("hover: hover"))
        })
        .map(|(_, sel)| sel)
        .collect();
    assert!(
        bare.is_empty(),
        ":hover outside @media (hover: hover): {bare:?}"
    );
    assert!(
        rules.iter().filter(|(_, s)| s.contains(":hover")).count() >= 20,
        "the parser finds the hover rules"
    );
    for twin in [
        ".rail nav a[aria-current=\"page\"]",
        "button.browse-item:focus-visible",
        "button.term[aria-expanded=\"true\"]",
        "button.term.chip[aria-expanded=\"true\"]",
    ] {
        assert!(
            rules
                .iter()
                .any(|(within, s)| s == twin && within.is_empty()),
            "{twin} applies without hover"
        );
    }
    // A line chart scrolls up and down and pinch-zooms under a finger and scrubs sideways
    // (on the svg: Chrome ignores touch-action on its shapes).
    assert!(css.contains(
        "svg.thr-chart:not(.pb-scatter), .thr-chart .thr-hit { touch-action: pan-y pinch-zoom; }"
    ));
}

/// Whether `value` holds a plain `vh` length (`65vh`, `100vh`; not `dvh` / `svh` / `lvh`).
fn plain_vh(value: &str) -> bool {
    let b = value.as_bytes();
    value
        .match_indices("vh")
        .any(|(i, _)| i > 0 && b.get(i - 1).is_some_and(u8::is_ascii_digit))
}

#[test]
fn css_rules_reads_declarations_inside_media_blocks() {
    let rules = css_rules(
        "a { height: 1vh; /* x: 2vh; */ }\n@media (max-width: 1px) { b { max-height: 3vh; max-height: 3dvh } }",
    );
    assert_eq!(
        rules[0],
        vec![("height".to_string(), "1vh".to_string())],
        "comments are no declarations"
    );
    assert_eq!(rules[1].len(), 2);
    assert!(plain_vh("calc(100vh - 1rem)") && !plain_vh("90dvh") && !plain_vh("80svh"));
}

/// The Review legend's swatches and chips use `--rv-*`, the canvas draws with review.js
/// `COLORS`: each `--rv-<name>` token is the colour of the same name there (`sug-drop` =
/// `sugDrop`), so the legend shows what the frame shows.
#[test]
fn the_review_box_tokens_are_the_canvas_colours() {
    let css = static_file("style.css").unwrap();
    let js = static_file("review.js").unwrap();
    let colors = &js[js.find("var COLORS = {").unwrap()..];
    let colors = &colors[..colors.find("};").unwrap()];
    let mut seen = 0;
    for line in css.lines() {
        let Some((name, value)) = line
            .trim()
            .strip_prefix("--rv-")
            .and_then(|l| l.strip_suffix(';'))
            .and_then(|l| l.split_once(": "))
        else {
            continue;
        };
        if !value.starts_with('#') {
            continue;
        }
        let key = match name.split_once('-') {
            Some((a, b)) => format!("{a}{}{}", b[..1].to_uppercase(), &b[1..]),
            None => name.to_string(),
        };
        assert!(
            colors.contains(&format!("{key}: '{value}'")),
            "--rv-{name}: {value} is not COLORS.{key}"
        );
        seen += 1;
    }
    assert!(seen >= 10, "the tokens are found: {seen}");
}

/// One chip class (`.chip` + a tone) replaced the per-page ones, which style.css no longer
/// styles: no template, script or Rust string names them (scripts build class names too).
#[test]
fn no_page_names_a_removed_chip_class() {
    const REMOVED: [&str; 6] = [
        "rv-chip",
        "bn-chip",
        "cp-badge",
        "rv-hud-chip",
        "chip-nc",
        "chip-same",
    ];
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p
                .extension()
                .is_some_and(|x| x == "html" || x == "js" || x == "css" || x == "rs")
            {
                out.push(p);
            }
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for dir in ["templates", "assets", "src"] {
        walk(&root.join(dir), &mut files);
    }
    assert!(files.len() > 100, "{}", files.len());
    for f in files
        .iter()
        .filter(|f| !f.ends_with("server/pages/tests.rs"))
    {
        let text = std::fs::read_to_string(f).unwrap();
        for name in REMOVED {
            assert!(!text.contains(name), "{} names .{name}", f.display());
        }
    }
}

/// `button.term` resets colour, fill and border (0,1,1 beats `.chip`), so a chip that is also
/// a term (Compare's `same`, Tune's reasons) lost its look: a tone sets only `--chip-*`
/// tokens and the one rule that paints them also names `button.term.chip`, after the
/// `button.term` rules it must win against at equal specificity.
#[test]
fn a_term_chip_keeps_its_tone() {
    let css = static_file("style.css").unwrap();
    let rule = |selector: &str| -> (usize, &str) {
        let at = css
            .find(&format!("\n{selector} {{"))
            .unwrap_or_else(|| panic!("{selector}"));
        let body = &css[at..];
        (
            at,
            &body[body.find('{').unwrap() + 1..body.find('}').unwrap()],
        )
    };
    let (paint_at, paint) = rule(".chip, button.term.chip");
    for d in [
        "background: var(--chip-bg)",
        "color: var(--chip-fg)",
        "border: 1px solid var(--chip-bd)",
    ] {
        assert!(paint.contains(d), "{d}");
    }
    for before in ["button.term", "button.term[aria-expanded=\"true\"]"] {
        assert!(rule(before).0 < paint_at, "{before} comes first");
    }
    for tone in [
        ".chip",
        ".chip.ok",
        ".chip.warn",
        ".chip.bad",
        ".chip.info",
        ".chip.likely",
        ".chip.drawn",
        ".chip.refine",
    ] {
        let decls: Vec<_> = rule(tone)
            .1
            .split(';')
            .filter_map(|d| d.split_once(':'))
            .collect();
        assert_eq!(decls.len(), 3, "{tone}");
        for (prop, value) in decls {
            assert!(prop.trim().starts_with("--chip-"), "{tone} sets {prop}");
            assert!(
                value.trim().starts_with("var(--"),
                "{tone}: {value} is a token"
            );
        }
    }
}

/// Phones: `vh` is the tallest viewport (toolbars hidden), so a panel or dialog sized by it
/// runs under the browser's toolbars. Each such height is followed by a `dvh` / `svh` one in
/// the same rule (the `vh` stays first as the fallback). iOS inflates text in landscape
/// unless told not to.
#[test]
fn heights_follow_the_visible_screen_and_text_keeps_its_size() {
    let css = static_file("style.css").unwrap();
    let mut missing = Vec::new();
    for rule in css_rules(css) {
        for (i, (prop, value)) in rule.iter().enumerate() {
            if !matches!(prop.as_str(), "height" | "max-height" | "min-height") || !plain_vh(value)
            {
                continue;
            }
            let followed = rule
                .iter()
                .skip(i + 1)
                .any(|(p, v)| p == prop && (v.contains("dvh") || v.contains("svh")));
            if !followed {
                missing.push(format!("{prop}: {value}"));
            }
        }
    }
    assert!(
        missing.is_empty(),
        "vh without a dvh/svh after it: {missing:?}"
    );
    // The ones the phone pass is about, by name (the parser above could miss a rule).
    for needle in [
        "height: calc(100vh - 1rem); height: calc(100dvh - 1rem);",
        "height: 65vh;\n  height: 65dvh;",
        "max-height: calc(100vh - 24px); max-height: calc(100dvh - 24px);",
        ".browse-list { max-height: 60vh; max-height: 60dvh;",
    ] {
        assert!(css.contains(needle), "{needle}");
    }
    let html_rule = css_rules(css)
        .into_iter()
        .find(|r| r.iter().any(|(p, _)| p == "-webkit-text-size-adjust"))
        .expect("-webkit-text-size-adjust is set");
    assert!(
        html_rule
            .iter()
            .any(|(p, v)| p == "text-size-adjust" && v == "100%")
    );
    // The on-screen keyboard lets the sticky bars scroll away (live.js sets the class).
    assert!(css.contains("html.kb-open .action-bar { position: static; }"));
    assert!(
        static_file("live.js").is_some_and(|js| js.contains("PrismViewport")
            && js.contains("\"kb-open\"")
            && js.contains("\"--toc-h\""))
    );
}

/// The server-side file browser is one include on every page that has it: Close at the top,
/// Use / Cancel at the bottom, and browse.js loaded once.
#[tokio::test]
async fn every_browse_dialog_has_a_close_button_and_one_script() {
    let state = test_state();
    for uri in [
        "/config",
        "/benchmark/run",
        "/benchmark/compare",
        "/train/review",
        "/train/dataset",
        "/train/collect",
    ] {
        let (s, html) = get_text(&state, uri).await;
        assert_eq!(s, StatusCode::OK, "{uri}");
        assert_eq!(
            html.matches("<dialog id=\"browse-dialog\">").count(),
            1,
            "{uri}"
        );
        assert!(
            html.contains("id=\"browse-close\" class=\"small secondary\" aria-label=\"Close\""),
            "{uri}"
        );
        assert!(html.contains("id=\"browse-cancel\""), "{uri}");
        assert_eq!(html.matches("/static/browse.js?v=").count(), 1, "{uri}");
    }
    let js = static_file("browse.js").unwrap();
    assert!(js.contains("(pointer: fine)") && js.contains("browse-close"));
}

/// The "Start anyway" box beside a memory commit refusal: in each page with a preview that
/// shows one, a hidden, disabled checkbox row (named `ignore_memory_check` where a native form or
/// the page posts it), shown only by `PrismMemory.sync` with the preview's `memory`; and a
/// hidden check row stays hidden (`form label` sets display).
#[test]
fn the_start_anyway_box_is_hidden_until_a_preview_has_a_memory_refusal() {
    for (page, id, named) in [
        (
            include_str!("../../../templates/train/autolabel.html"),
            "al-memory-anyway",
            true,
        ),
        (
            include_str!("../../../templates/train/refine.html"),
            "refine-memory-anyway",
            true,
        ),
        (
            include_str!("../../../templates/train/train.html"),
            "train-memory-anyway",
            true,
        ),
        (
            include_str!("../../../templates/train/review.html"),
            "rv-suggest-anyway",
            false,
        ),
    ] {
        let at = page
            .find(&format!("id=\"{id}\""))
            .unwrap_or_else(|| panic!("{id} missing"));
        let start = page[..at].rfind("<label").unwrap();
        let end = at + page[at..].find("</label>").unwrap();
        let row = &page[start..end];
        assert!(row.contains(" hidden>"), "{id} is not hidden: {row}");
        assert!(
            row.contains("type=\"checkbox\"") && row.contains(" disabled>"),
            "{row}"
        );
        assert!(row.contains("data-memory-label"), "{row}");
        assert_eq!(row.contains("name=\"ignore_memory_check\""), named, "{row}");
        assert!(!row.contains(" checked"), "it starts unticked: {row}");
    }
    for (js, id) in [
        ("train-autolabel.js", "al-memory-anyway"),
        ("train-train.js", "train-memory-anyway"),
        ("train-refine.js", "refine-memory-anyway"),
        ("review-bulk.js", "rv-suggest-anyway"),
    ] {
        let text = static_file(js).unwrap();
        assert!(
            text.contains(id) && text.contains("PrismMemory.sync"),
            "{js}: {id}"
        );
    }
    assert!(
        static_file("live.js")
            .unwrap()
            .contains("root.PrismMemory = {")
    );
    assert!(
        static_file("style.css")
            .unwrap()
            .contains("label.check[hidden] { display: none; }")
    );
    // The JSON pages send the field by name.
    assert!(
        static_file("train-refine.js")
            .unwrap()
            .contains("o.ignore_memory_check = true")
    );
    assert!(
        static_file("review-bulk.js")
            .unwrap()
            .contains("body.ignore_memory_check = true")
    );
}
