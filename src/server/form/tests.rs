//! Tests of reading form fields ([`super`]): decoding, repeated keys, on / off values and refusals,
//! and what the routes answer to a query string or a name in the URL that cannot be read.

use super::*;
use crate::api::VisionDetectionResponse;
use crate::server::test_util::*;
use axum::body::Body;
use axum::http::{HeaderMap, Request, header};
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Poll;

#[test]
fn form_parsing_keeps_repeated_keys_and_decodes() {
    let f = parse(b"frame=ir%2Fa%2F2026-10-22%2Fx.jpg&frame=b+c&enabled=on&bad=%zz&k");
    assert_eq!(f[0], ("frame".into(), "ir/a/2026-10-22/x.jpg".into()));
    assert_eq!(f[1].1, "b c");
    assert_eq!(f[3].1, "%zz");
    assert_eq!(f[4], ("k".into(), String::new()));
}

/// q-extras [17]: `%` takes two hex digits only; `from_str_radix` alone read `%+5` as 0x05.
#[test]
fn a_percent_without_two_hex_digits_is_kept_literally() {
    let f = parse(b"a=%+5&b=%-1x&c=%41%4");
    assert_eq!(f[0].1, "% 5");
    assert_eq!(f[1].1, "%-1x");
    assert_eq!(f[2].1, "A%4");
}

/// What the hand-written decoder this replaced gave, case by case (QA-133).
#[test]
fn parsing_matches_the_old_decoder() {
    let pairs = |b: &[u8]| -> Vec<(String, String)> { parse(b) };
    let p = |k: &str, v: &str| (k.to_string(), v.to_string());
    assert_eq!(pairs(b""), vec![]);
    assert_eq!(pairs(b"&&a=1&&"), vec![p("a", "1")]);
    assert_eq!(pairs(b"a=b=c"), vec![p("a", "b=c")]);
    assert_eq!(pairs(b"a="), vec![p("a", "")]);
    assert_eq!(pairs(b"=v"), vec![p("", "v")]);
    assert_eq!(pairs(b"a+b%3D=x%26y"), vec![p("a b=", "x&y")]);
    assert_eq!(pairs(b"n=%C3%A9t%C3%A9"), vec![p("n", "\u{e9}t\u{e9}")]);
    assert_eq!(pairs("n=\u{e9}".as_bytes()), vec![p("n", "\u{e9}")]);
    assert_eq!(pairs(b"n=%FF"), vec![p("n", "\u{fffd}")]);
    assert_eq!(pairs(b"n=%2b%2B"), vec![p("n", "++")]);
    assert_eq!(pairs(b"a=1;b=2"), vec![p("a", "1;b=2")]);
}

#[test]
fn value_field_all_and_num_differ_only_on_empty() {
    let f = parse(b"a=+x+&a=y&e=&e=z&n=+7+&bad=seven");
    assert_eq!(value(&f, "a"), Some("x"));
    assert_eq!(field(&f, "a"), Some("x"));
    // The first `e` is present and empty: `value` keeps it, `field` reads it as absent.
    assert_eq!(value(&f, "e"), Some(""));
    assert_eq!(field(&f, "e"), None);
    assert_eq!(value(&f, "missing"), None);
    assert_eq!(all(&f, "a"), vec!["x", "y"]);
    assert_eq!(all(&f, "e"), vec!["z"]);
    assert_eq!(num::<u32>(&f, "n", "count").unwrap(), Some(7));
    assert_eq!(num::<u32>(&f, "e", "count").unwrap(), None);
    assert_eq!(num::<u32>(&f, "missing", "count").unwrap(), None);
    let e = num::<u32>(&f, "bad", "count").unwrap_err();
    assert_eq!(e.to_string(), "count: 'seven' is not a number");
}

#[test]
fn truthy_table() {
    for (v, on) in [
        ("", false),
        ("  ", false),
        ("0", false),
        (" 0 ", false),
        ("false", false),
        ("False", false),
        ("off", false),
        ("OFF", false),
        ("no", false),
        ("No", false),
        ("1", true),
        ("on", true),
        ("ON", true),
        ("true", true),
        ("yes", true),
        ("2", true),
        ("00", true),
        ("nope", true),
        ("x", true),
    ] {
        assert_eq!(truthy(v), on, "{v:?}");
    }
}

#[test]
fn false_like_values_are_off_everywhere_else_on() {
    for v in FALSE_LIKE {
        assert!(!truthy(v), "{v:?}");
    }
    for v in ["1", "on", "true", "yes", "YES", "x"] {
        assert!(truthy(v), "{v:?}");
    }
}

#[test]
fn checked_needs_the_field_present_and_truthy() {
    let f = |k: &str, v: &str| vec![(k.to_string(), v.to_string())];
    assert!(checked(&f("a", "on"), "a"));
    assert!(!checked(&f("a", "no"), "a"));
    assert!(!checked(&f("b", "on"), "a"));
    let mut m = HashMap::new();
    assert!(!checked_in(&m, "a"));
    m.insert("a".to_string(), "0".to_string());
    assert!(!checked_in(&m, "a"));
    m.insert("a".to_string(), "1".to_string());
    assert!(checked_in(&m, "a"));
}

#[test]
fn field_in_trims_and_drops_empty() {
    let m: HashMap<String, String> = [("a", " x "), ("e", "  "), ("z", "")]
        .iter()
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect();
    assert_eq!(field_in(&m, "a"), Some("x"));
    assert_eq!(field_in(&m, "e"), None);
    assert_eq!(field_in(&m, "z"), None);
    assert_eq!(field_in(&m, "missing"), None);
}

#[test]
fn refusals_are_400_with_one_wording() {
    let (s, m) = rejected("Expected request with `Content-Type: x`").into_parts();
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        m,
        "the request could not be read (Expected request with `Content-Type: x`); the page is \
             probably out of date, so reload it and try again"
    );
    let (s, m) = missing("id").into_parts();
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert_eq!(
        m,
        "the request has no `id`; the page is probably out of date, so reload it and try again"
    );
}

/// Text of the client's that no refusal may repeat.
const MARK: &str = "never-repeated-in-an-answer-however-long-the-text-of-the-client-is";

/// `path` with the field `k` given twice (what no single value can hold) beside an unknown field.
fn twice(path: &str, k: &str) -> String {
    format!("{path}?{MARK}=1&{k}={MARK}&{k}={MARK}")
}

/// The refusal of `req`: JSON (not the plain text of axum's own rejections), and nothing in it
/// repeats [`MARK`].
async fn refusal(req: Request<Body>) -> (StatusCode, HeaderMap, Value) {
    let uri = req.uri().to_string();
    let (status, headers, body) = call(&test_state(), req).await;
    let text = String::from_utf8(body).unwrap();
    assert_eq!(headers[header::CONTENT_TYPE], "application/json", "{text}");
    assert!(!text.contains(MARK), "{uri}: {text}");
    (status, headers, serde_json::from_str(&text).unwrap())
}

async fn refused_get(uri: &str) -> (StatusCode, Value) {
    let req = Request::get(uri).body(Body::empty()).unwrap();
    let (status, _, v) = refusal(req).await;
    (status, v)
}

/// The text of `v`, which must be [`rejected`]'s, naming the field `k`.
fn names_the_field<'a>(v: &'a Value, k: &str) -> &'a str {
    let m = v["message"].as_str().unwrap();
    assert!(m.starts_with("the request could not be read ("), "{m}");
    assert!(m.contains(&format!("`{k}`")), "{m}");
    m
}

/// `GET <path>` with `k` given twice: 400 as [`json_fail`](crate::server::answer::json_fail).
async fn refuses_twice(path: &str, k: &str) {
    let (status, v) = refused_get(&twice(path, k)).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    let message = names_the_field(&v, k);
    assert_eq!(v, json!({"success": false, "message": message}));
}

/// A required field that is absent is worded as one given twice.
#[tokio::test]
async fn params_without_a_required_field() {
    #[derive(Debug, serde::Deserialize)]
    struct Needs {
        #[allow(dead_code)]
        id: String,
    }
    let read = async |uri: &str| {
        let (mut parts, ()) = Request::get(uri).body(()).unwrap().into_parts();
        Params::<Needs>::from_request_parts(&mut parts, &()).await
    };
    let (status, message) = read("/x?other=1").await.unwrap_err().into_parts();
    assert_eq!(status, StatusCode::BAD_REQUEST);
    names_the_field(&json!({"message": message}), "id");
    assert!(read("/x?id=1").await.is_ok());
}

#[tokio::test]
async fn unread_query_of_browse() {
    refuses_twice("/v1/fs/browse", "path").await;
}

#[tokio::test]
async fn unread_query_of_refine_preview() {
    refuses_twice("/v1/refine/preview", "folds").await;
}

#[tokio::test]
async fn unread_query_of_train_jobs() {
    refuses_twice("/v1/train/jobs", "task").await;
}

#[tokio::test]
async fn unread_query_of_the_runs() {
    refuses_twice("/v1/train", "poll").await;
}

/// The Models tab reads `error` of this route's refusals.
#[tokio::test]
async fn unread_query_of_switch_preview() {
    let path = "/v1/train/switch-preview";
    let (status, v) = refused_get(&twice(path, "id")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    let message = names_the_field(&v, "id");
    assert_eq!(
        v,
        json!({"success": false, "message": message, "error": message})
    );
}

#[tokio::test]
async fn switch_preview_without_an_id() {
    let (status, v) = refused_get("/v1/train/switch-preview").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    let missing = missing("id");
    let message = missing.message();
    assert_eq!(
        v,
        json!({"success": false, "message": message, "error": message})
    );
}

/// A detection request whose model name cannot be read: 400 in the shape of every detection
/// answer, with a request id. Its upload is read first, or the client could get a reset instead.
async fn refused_detection(uri: &str) -> Value {
    let read = Arc::new(AtomicBool::new(false));
    let seen = read.clone();
    let upload = futures_util::stream::poll_fn(move |_| {
        seen.store(true, Ordering::Relaxed);
        Poll::Ready(None::<Result<bytes::Bytes, std::io::Error>>)
    });
    let req = Request::post(uri)
        .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X")
        .body(Body::from_stream(upload))
        .unwrap();
    let (status, headers, v) = refusal(req).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{v}");
    assert!(headers.contains_key(crate::server::detect::REQUEST_ID_HEADER));
    assert!(read.load(Ordering::Relaxed), "the upload was left unread");
    let mut want = VisionDetectionResponse::error(v["message"].as_str().unwrap());
    want.command = "custom".into();
    assert_eq!(v, serde_json::to_value(want).unwrap());
    v
}

#[tokio::test]
async fn unread_query_of_the_test_route() {
    let v = refused_detection(&twice("/v1/test/detect", "model")).await;
    names_the_field(&v, "model");
}

#[tokio::test]
async fn unread_name_of_a_custom_model() {
    let v = refused_detection(&format!("/v1/vision/custom/{MARK}%FF")).await;
    assert!(v["message"].as_str().unwrap().contains("model name"), "{v}");
}

/// 404 like any other name no file has.
#[tokio::test]
async fn unread_name_of_a_static_file() {
    let (status, v) = refused_get(&format!("/static/{MARK}%FF")).await;
    assert_eq!(status, StatusCode::NOT_FOUND, "{v}");
    let message = v["message"].as_str().unwrap();
    assert_eq!(
        v,
        json!({"success": false, "message": message, "error": message})
    );
}
