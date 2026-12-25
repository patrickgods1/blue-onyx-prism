//! Tests of the Test page ([`super`]): its warnings, the "nothing found" sentence with its twin in
//! `assets/test.js`, and the path a detection takes.

use super::*;

use crate::server::pages::tests::assert_csp_clean;
use crate::server::test_util::*;

use axum::http::StatusCode;

use std::sync::atomic::Ordering;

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
