//! Tests of the Logs page and `/v1/logs` ([`super`]).

use super::*;

use crate::server::pages::tests::logs_state;
use crate::server::test_util::*;

use crate::config::Config;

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
