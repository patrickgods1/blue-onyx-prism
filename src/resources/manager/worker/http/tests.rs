//! Tests of the download client's pure parts ([`super`]): the URL rule, URLs in messages and the
//! `Content-Range` header.

use super::*;

#[test]
fn https_only() {
    assert!(check_url("https://example.com/x").is_ok());
    assert!(check_url("http://127.0.0.1:8080/x").is_ok());
    let e = check_url("http://example.com/x").unwrap_err();
    assert!(!retryable(&e));
    assert!(retryable(&anyhow!("connection reset")));
}

#[test]
fn signed_urls_lose_their_query_in_messages() {
    assert_eq!(without_query("http://x/y?sig=1&b=2"), "http://x/y");
    assert_eq!(without_query("http://x/y#f"), "http://x/y");
    assert_eq!(without_query("http://x/y"), "http://x/y");
}

#[test]
fn content_range_parsing() {
    let r = |v: &str| {
        let resp = axum::http::Response::builder()
            .header("Content-Range", v)
            .body("")
            .unwrap();
        content_range(&reqwest::Response::from(resp))
    };
    assert_eq!(r("bytes 100-299/300"), Some((100, 300)));
    assert_eq!(r("bytes 0-0/*"), None);
    assert_eq!(r("items 1-2/3"), None);
    assert_eq!(r("bytes x-2/3"), None);
}
