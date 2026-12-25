//! Tests of the request guards ([`super`]): same-origin posts, the hosts admin routes answer under,
//! and what is logged.

use super::*;

/// [`cross_site`] as on the plain port (the scheme is not checked).
fn cross_site_plain(h: &HeaderMap) -> Result<(), CrossSite> {
    cross_site(h, false)
}

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.append(
            header::HeaderName::from_bytes(k.as_bytes()).unwrap(),
            HeaderValue::from_str(v).unwrap(),
        );
    }
    h
}

#[test]
fn same_origin_and_headerless_requests_pass() {
    let host = ("host", "localhost:32168");
    assert_eq!(cross_site_plain(&headers(&[host])), Ok(()));
    assert_eq!(
        cross_site_plain(&headers(&[host, ("origin", "http://localhost:32168")])),
        Ok(())
    );
    assert_eq!(
        cross_site_plain(&headers(&[host, ("origin", "HTTP://LocalHost:32168")])),
        Ok(())
    );
    assert_eq!(
        cross_site_plain(&headers(&[
            host,
            ("referer", "http://localhost:32168/config#models")
        ])),
        Ok(())
    );
    assert_eq!(
        cross_site_plain(&headers(&[host, ("sec-fetch-site", "same-origin")])),
        Ok(())
    );
    // A form POST from a page served with `Referrer-Policy: no-referrer` (an old page):
    // `Origin: null`, but the browser vouches that it is same-origin.
    assert_eq!(
        cross_site_plain(&headers(&[
            host,
            ("origin", "null"),
            ("sec-fetch-site", "same-origin")
        ])),
        Ok(())
    );
    // Default ports: `http://host` is `host:80`; TLS behind a proxy that keeps Host.
    assert_eq!(
        cross_site_plain(&headers(&[
            ("host", "cam.local"),
            ("origin", "http://cam.local:80")
        ])),
        Ok(())
    );
    assert_eq!(
        cross_site_plain(&headers(&[
            ("host", "cam.local"),
            ("origin", "https://cam.local:443")
        ])),
        Ok(())
    );
    assert_eq!(
        cross_site_plain(&headers(&[
            ("host", "[::1]:32168"),
            ("origin", "http://[::1]:32168")
        ])),
        Ok(())
    );
    // Origin wins over Referer.
    assert_eq!(
        cross_site_plain(&headers(&[
            host,
            ("origin", "http://localhost:32168"),
            ("referer", "http://evil.example/")
        ])),
        Ok(())
    );
}

#[test]
fn foreign_requests_are_refused() {
    let host = ("host", "localhost:32168");
    assert_eq!(
        cross_site_plain(&headers(&[host, ("sec-fetch-site", "cross-site")])),
        Err(CrossSite::FetchSite)
    );
    assert_eq!(
        cross_site_plain(&headers(&[
            host,
            ("origin", "http://localhost:32168"),
            ("sec-fetch-site", "Cross-Site")
        ])),
        Err(CrossSite::FetchSite)
    );
    assert_eq!(
        cross_site_plain(&headers(&[host, ("origin", "http://evil.example")])),
        Err(CrossSite::Mismatch(
            "evil.example".into(),
            "localhost:32168".into()
        ))
    );
    // Another port of the same host is another origin; so is `null`; so is another name
    // than the Host. (A DNS-rebound page is not caught here: its Origin equals its Host,
    // see the module doc. `foreign_host` stops it.)
    assert!(cross_site_plain(&headers(&[host, ("origin", "http://localhost:8080")])).is_err());
    assert!(cross_site_plain(&headers(&[host, ("origin", "null")])).is_err());
    assert!(
        cross_site_plain(&headers(&[
            host,
            ("origin", "null"),
            ("sec-fetch-site", "same-site")
        ]))
        .is_err()
    );
    assert!(cross_site_plain(&headers(&[host, ("referer", "http://attacker.test/x")])).is_err());
    assert!(cross_site_plain(&headers(&[host, ("origin", "file://x")])).is_err());
    assert_eq!(
        cross_site_plain(&headers(&[("origin", "http://localhost:32168")])),
        Err(CrossSite::NoHost)
    );
    assert_eq!(cross_site_plain(&headers(&[])), Err(CrossSite::NoHost));
}

/// Over HTTPS the page must be HTTPS too, and a same-site page (plain HTTP on this host,
/// which anyone on the LAN can inject into) is refused; header-less clients still pass.
#[test]
fn over_https_the_origin_must_be_https_and_same_site_is_refused() {
    let host = ("host", "192.168.1.5:32169");
    let tls = |pairs: &[(&str, &str)]| cross_site(&headers(pairs), true);
    assert_eq!(
        tls(&[host, ("origin", "https://192.168.1.5:32169")]),
        Ok(())
    );
    assert_eq!(
        tls(&[host, ("origin", "HTTPS://192.168.1.5:32169")]),
        Ok(())
    );
    assert_eq!(
        tls(&[host, ("referer", "https://192.168.1.5:32169/config#x")]),
        Ok(())
    );
    assert_eq!(tls(&[host, ("sec-fetch-site", "same-origin")]), Ok(()));
    assert_eq!(
        tls(&[host, ("origin", "null"), ("sec-fetch-site", "same-origin")]),
        Ok(())
    );
    assert_eq!(tls(&[host]), Ok(()));
    assert_eq!(
        cross_site(
            &headers(&[("host", "cam.local"), ("origin", "https://cam.local:443")]),
            true
        ),
        Ok(())
    );
    // The same address over plain HTTP, its plain port, or a same-site page: refused.
    assert_eq!(
        tls(&[host, ("origin", "http://192.168.1.5:32169")]),
        Err(CrossSite::Scheme("http://192.168.1.5:32169".into()))
    );
    assert!(matches!(
        tls(&[host, ("referer", "http://192.168.1.5:32168/x")]),
        Err(CrossSite::Scheme(_))
    ));
    assert_eq!(
        tls(&[host, ("sec-fetch-site", "same-site")]),
        Err(CrossSite::SameSite)
    );
    assert_eq!(
        tls(&[
            host,
            ("origin", "https://192.168.1.5:32169"),
            ("sec-fetch-site", "Same-Site")
        ]),
        Err(CrossSite::SameSite)
    );
    // Another HTTPS origin is still a mismatch.
    assert!(matches!(
        tls(&[host, ("origin", "https://192.168.1.5:8443")]),
        Err(CrossSite::Mismatch(..))
    ));
    // The plain port keeps the old rule (it never reaches a state-changing route anyway).
    assert_eq!(
        cross_site(
            &headers(&[
                ("host", "192.168.1.5:32168"),
                ("origin", "http://192.168.1.5:32168"),
                ("sec-fetch-site", "same-site")
            ]),
            false
        ),
        Ok(())
    );
}

#[test]
fn host_parts() {
    for (h, want) in [
        ("localhost:32168", Some("localhost")),
        ("LocalHost", Some("localhost")),
        ("LOCALHOST.:32168", Some("localhost.")),
        ("127.0.0.1:80", Some("127.0.0.1")),
        ("[::1]:32168", Some("::1")),
        ("[::1]", Some("::1")),
        ("::1", Some("::1")),
        ("evil.example:32168", Some("evil.example")),
        ("localhost.evil.example", Some("localhost.evil.example")),
        ("[::1]x", None),
        ("[::1]:x", None),
        ("localhost:x", None),
        ("localhost:80@evil.test", None),
        ("", None),
        (":80", None),
    ] {
        assert_eq!(host_part(h).as_deref(), want, "{h}");
    }
}

#[test]
fn hosts_the_admin_routes_answer_under() {
    let allowed = ["nas.home.arpa".to_string(), "Prism_1".to_string()];
    for h in [
        "localhost",
        "localhost:32168",
        "LOCALHOST.:32168",
        "127.0.0.1",
        "127.0.0.1:32168",
        "192.168.1.10:32168",
        "[::1]",
        "[::1]:32168",
        "[fe80::1]:32168",
        "[::ffff:127.0.0.1]:32168",
        "nas.home.arpa",
        "NAS.HOME.ARPA.:80",
        "prism_1:32168",
    ] {
        assert!(host_allowed(h, &allowed), "{h}");
    }
    for h in [
        "",
        ":32168",
        "rebind.attacker.test:32168",
        "localhost.evil.test",
        "localhost.evil.test:32168",
        "evil-localhost",
        "x.nas.home.arpa",
        "nas.home.arpa.evil.test",
        // Not IP literals: a name made of digits resolves through DNS like any other. A
        // browser normalizes the numeric forms before it sends them.
        "127.0.0.1.evil.test",
        "127.0.0.1.",
        "127.1",
        "2130706433",
        "0x7f.0.0.1",
        // Brackets hold an IPv6 address and nothing else; an address needs its brackets.
        "[localhost]:32168",
        "[nas.home.arpa]",
        "[evil.test]",
        "::1",
        "localhost:80@evil.test",
        "localhost:evil.test",
        "localhost..",
    ] {
        assert!(!host_allowed(h, &allowed), "{h}");
    }
    assert!(!host_allowed("nas.home.arpa", &[]));
}

#[test]
fn foreign_host_reads_the_header_then_the_authority() {
    let uri = |s: &str| s.parse::<Uri>().unwrap();
    let allowed: &[String] = &[];
    let host = |v: &str| headers(&[("host", v)]);
    assert_eq!(foreign_host(&host("localhost"), &uri("/x"), allowed), None);
    assert_eq!(
        foreign_host(&host("evil.test:1"), &uri("/x"), allowed).as_deref(),
        Some("evil.test:1")
    );
    // The header wins over an absolute request target.
    assert!(foreign_host(&host("evil.test"), &uri("http://localhost/x"), allowed).is_some());
    // No header: the authority, else nothing to judge.
    let none = HeaderMap::new();
    assert_eq!(
        foreign_host(&none, &uri("http://localhost/x"), allowed),
        None
    );
    assert!(foreign_host(&none, &uri("http://evil.test/x"), allowed).is_some());
    assert_eq!(foreign_host(&none, &uri("/x"), allowed), None);
    // A header that is present but not text is refused, not taken for a missing one.
    let mut bytes = HeaderMap::new();
    bytes.insert(
        header::HOST,
        HeaderValue::from_bytes(b"evil\xff.test").unwrap(),
    );
    assert!(foreign_host(&bytes, &uri("/x"), allowed).is_some());
    // Empty is present, and no name.
    assert!(foreign_host(&host(""), &uri("/x"), allowed).is_some());
    // Short and without control characters, whatever the client sent.
    let shown = foreign_host(&host(&"a".repeat(300)), &uri("/x"), allowed).unwrap();
    assert_eq!(shown.chars().count(), MAX_HOST_SHOWN);
}

#[test]
fn logged_paths_are_cut() {
    assert_eq!(path_for_log("/v1/status"), "/v1/status");
    let long = format!("/{}", "a".repeat(64 << 10));
    let shown = path_for_log(&long);
    assert_eq!(shown.chars().count(), MAX_PATH_LOGGED + 3);
    assert!(shown.ends_with("..."));
    assert_eq!(path_for_log("/a\nb"), "/ab");
    let exact = "b".repeat(MAX_PATH_LOGGED);
    assert_eq!(path_for_log(&exact), exact);
}

#[test]
fn repeated_warnings_are_throttled() {
    // Start the process clock first: an `Instant` before its start reads as its start.
    crate::logthrottle::process_ms();
    let t0 = std::time::Instant::now();
    let every = NETWORK_WARN_EVERY;
    let w = Throttle::new(every);
    assert_eq!(w.allow_at(t0), Some(0));
    for s in 0..59 {
        assert_eq!(w.allow_at(t0 + Duration::from_secs(s)), None);
    }
    assert_eq!(w.allow_at(t0 + every), Some(59));
    assert_eq!(w.allow_at(t0 + every), None);
    assert_eq!(w.allow_at(t0 + every * 2), Some(1));
}

/// RA-106: a flood of cross-site refusals logs one line per interval, with the path cut and
/// the count dropped.
#[test]
fn cross_site_refusals_log_once_per_interval() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let w = Throttle::new(NETWORK_WARN_EVERY);
    let every = u64::try_from(NETWORK_WARN_EVERY.as_millis()).unwrap();
    let why = CrossSite::FetchSite;
    let long = format!("/login{}", "a".repeat(64 << 10));
    let buf = crate::logbuf::LogBuffer::new(100);
    let sub = tracing_subscriber::registry().with(buf.clone());
    let got: Vec<Option<u64>> = tracing::subscriber::with_default(sub, || {
        // With a second subscriber no other test's thread decides that the line is unwanted.
        let _second = tracing::Dispatch::new(tracing_subscriber::registry());
        let mut got: Vec<_> = (0..30)
            .map(|i| note_cross_site(&w, 5 + i, &long, &why))
            .collect();
        got.push(note_cross_site(&w, 5 + every, "/login", &why));
        got
    });
    assert_eq!(got.first(), Some(&Some(0)));
    assert_eq!(got.last(), Some(&Some(29)));
    assert_eq!(got.iter().flatten().count(), 2, "{got:?}");
    let lines: Vec<String> = buf
        .since(0, None, 100)
        .entries
        .into_iter()
        .map(|e| e.message)
        .filter(|m| m.contains("cross-site"))
        .collect();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert!(
        lines[0].len() < 1000,
        "the path is cut: {} bytes",
        lines[0].len()
    );
    assert!(lines[1].contains("dropped=29"), "{}", lines[1]);
}

/// RA-106: a huge `Origin` is compared in full but shown cut, in the reason and so in the
/// 403 answer.
#[tokio::test]
async fn a_huge_origin_is_cut_in_the_answer() {
    let host = ("host", "192.168.1.5:32169");
    let huge = format!("https://{}.example", "o".repeat(10 << 10));
    let why = cross_site(&headers(&[host, ("origin", &huge)]), true).unwrap_err();
    let CrossSite::Mismatch(origin, shown_host) = &why else {
        panic!("{why:?}");
    };
    assert_eq!(origin.chars().count(), MAX_HOST_SHOWN);
    assert_eq!(shown_host, "192.168.1.5:32169");
    let plain = format!("http://{}", "p".repeat(10 << 10));
    let scheme = cross_site(&headers(&[host, ("origin", &plain)]), true).unwrap_err();
    let CrossSite::Scheme(s) = &scheme else {
        panic!("{scheme:?}");
    };
    assert_eq!(s.chars().count(), MAX_HOST_SHOWN);
    // The comparison uses the full value: the same long name in Host and Origin passes,
    // and two long names that differ only after the shown part do not.
    let name = "n".repeat(10 << 10);
    let same = cross_site(
        &headers(&[("host", &name), ("origin", &format!("https://{name}"))]),
        true,
    );
    assert_eq!(same, Ok(()));
    let other = cross_site(
        &headers(&[("host", &name), ("origin", &format!("https://{name}x"))]),
        true,
    );
    assert!(matches!(other, Err(CrossSite::Mismatch(..))), "{other:?}");
    // The answer repeats the cut text only.
    let req = axum::http::Request::post("/login")
        .header("host", "192.168.1.5:32169")
        .header("origin", &huge)
        .extension(super::super::Transport::Tls)
        .body(axum::body::Body::empty())
        .unwrap();
    let app = axum::Router::new()
        .route("/login", axum::routing::post(|| async { "ok" }))
        .layer(axum::middleware::from_fn(csrf));
    let resp = tower::ServiceExt::oneshot(app, req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::FORBIDDEN);
    let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
        .await
        .unwrap();
    assert!(body.len() < 2000, "{} bytes", body.len());
}

#[test]
fn authority_parsing() {
    assert_eq!(
        authority("http://A.b:1/x?y"),
        Some(("http", "a.b:1".to_string()))
    );
    assert_eq!(
        authority("https://u:p@h.i/"),
        Some(("https", "h.i".to_string()))
    );
    assert_eq!(authority("null"), None);
    assert_eq!(authority("ftp://x"), None);
    assert_eq!(authority("http:///x"), None);
    assert_eq!(normalize_authority("H:80", "http"), "h");
    assert_eq!(normalize_authority("h:80", "https"), "h:80");
    assert_eq!(normalize_authority(":80", "http"), ":80");
}
