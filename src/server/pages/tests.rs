//! Tests of the read-only pages ([`super`]): what the pages say and the shell on every page. The rules
//! of the style sheet are in `style`; what needs a part's private items is in that part's `tests.rs`.

use super::*;

use crate::server::page::Page;
use crate::server::test_util::*;

use crate::cli::LogReloadHandle;
use crate::config::LogLevel;

use askama::Template;
use axum::http::{StatusCode, header};

use std::sync::Arc;
use std::time::Duration;

mod style;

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
pub(super) fn assert_csp_clean(page: &str, html: &str) {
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

pub(super) fn logs_state() -> Arc<AppState> {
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
