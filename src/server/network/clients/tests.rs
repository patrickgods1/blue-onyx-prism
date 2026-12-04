//! `detection_clients`: the pure decision, the Home banner, and through the router: the default,
//! `lan`, a list, this machine's own LAN address, a refused LAN peer, a local proxy, the
//! signed-in Test route and a damaged account file.

use super::*;
use crate::server::test_util::*;
use axum::body::Body;
use axum::http::{Request, header};

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

fn list(entries: &[&str]) -> DetectionClients {
    DetectionClients::List(entries.iter().map(|s| s.to_string()).collect()).normalized()
}

/// `Lan::for_tests`: this machine is 10.0.0.1, 172.16.0.1, 192.168.1.10 and fd00::10.
fn lan() -> Lan {
    Lan::for_tests()
}

#[test]
fn this_machine_is_loopback_and_its_own_addresses() {
    let lan = lan();
    let me = DetectionClients::ThisMachine;
    for a in [
        "127.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "192.168.1.10",
        "fd00::10",
    ] {
        assert!(permits(&me, ip(a), &lan), "{a}");
    }
    // Peers of the LAN are not this machine.
    for a in ["192.168.1.20", "10.0.0.5", "fd00::5", "fe80::5"] {
        assert!(!permits(&me, ip(a), &lan), "{a}");
    }
    for a in ["192.168.1.20", "10.0.0.5", "127.0.0.1"] {
        assert!(permits(&DetectionClients::Lan, ip(a), &lan), "{a}");
    }
}

#[test]
fn a_list_allows_its_entries_and_this_machine_only_when_named() {
    let lan = lan();
    let only = list(&["192.168.1.20", "10.9.0.0/16"]);
    assert!(permits(&only, ip("192.168.1.20"), &lan));
    assert!(permits(&only, ip("::ffff:192.168.1.20"), &lan));
    assert!(permits(&only, ip("10.9.200.1"), &lan));
    assert!(!permits(&only, ip("192.168.1.21"), &lan));
    assert!(!permits(&only, ip("127.0.0.1"), &lan));
    let both = list(&["this machine", "192.168.1.20"]);
    assert!(permits(&both, ip("127.0.0.1"), &lan));
    assert!(permits(&both, ip("192.168.1.10"), &lan));
    assert!(permits(&both, ip("192.168.1.20"), &lan));
    assert!(!permits(&both, ip("192.168.1.21"), &lan));
}

/// Forwarding headers are deny-only here too: a reverse proxy on this machine does not pass its
/// LAN clients as "this machine". The refusal names the proxy; the forwarded address is client
/// text and never reaches the answer.
#[test]
fn every_forwarded_address_must_be_allowed() {
    let lan = lan();
    let me = DetectionClients::ThisMachine;
    let proxy = ip("127.0.0.1");
    let mut h = HeaderMap::new();
    assert_eq!(refusal(Some(proxy), &h, &me, &lan), None);
    h.insert("x-forwarded-for", "192.168.1.50".parse().unwrap());
    let why = refusal(Some(proxy), &h, &me, &lan).unwrap();
    assert_eq!(
        why,
        Refusal::Forwarded {
            peer: proxy,
            named: ip("192.168.1.50")
        }
    );
    assert_eq!(why.peer(), proxy);
    let m = refusal_message(why, &me);
    assert!(
        m.contains("from 127.0.0.1") && m.contains("forwarding header"),
        "{m}"
    );
    assert!(!m.contains("192.168.1.50"), "{m}");
    let mut h = HeaderMap::new();
    h.insert("cf-connecting-ip", "10.0.0.9".parse().unwrap());
    assert_eq!(
        refusal(Some(proxy), &h, &me, &lan),
        Some(Refusal::Forwarded {
            peer: proxy,
            named: ip("10.0.0.9")
        })
    );
    assert_eq!(refusal(Some(proxy), &h, &DetectionClients::Lan, &lan), None);
    // A refused peer is named with its own entry.
    let why = refusal(Some(ip("10.0.0.5")), &HeaderMap::new(), &me, &lan).unwrap();
    assert_eq!(why, Refusal::Peer(ip("10.0.0.5")));
    assert!(refusal_message(why, &me).contains("\"10.0.0.5/32\""));
    assert_eq!(
        refusal(None, &HeaderMap::new(), &DetectionClients::Lan, &lan),
        Some(Refusal::Peer(ip("::")))
    );
}

#[test]
fn the_banner_names_each_peer_with_its_own_line_until_it_is_set() {
    let lan = lan();
    let now = Utc::now();
    let utc = crate::clock::Zone::Utc;
    let r = Refusals::default();
    let peer = |a: &str| Refusal::Peer(ip(a));
    r.note(peer("192.168.1.20"), now - chrono::TimeDelta::minutes(5));
    r.note(peer("192.168.1.20"), now);
    r.note(peer("10.0.0.8"), now);
    r.note(peer("10.0.0.7"), now - chrono::TimeDelta::hours(25));
    let refused = r.list();
    let twice = refused.iter().find(|x| x.ip == ip("192.168.1.20")).unwrap();
    assert_eq!(twice.count, 2);
    assert_eq!(refused[0].ip, ip("10.0.0.7"), "newest first");
    let me = DetectionClients::ThisMachine;
    let lines = banner(&refused, &me, &lan, now, utc);
    assert_eq!(lines.len(), 2, "{lines:?}");
    let line_of = |a: &str| lines.iter().find(|l| l.starts_with(a)).cloned().unwrap();
    let l = line_of("192.168.1.20 (2 refused");
    assert!(
        l.ends_with("\"detection_clients\": [\"this machine\",\"192.168.1.20/32\"]"),
        "{l}"
    );
    // Each peer gets its own line: no line lets another refused peer in.
    assert!(!l.contains("10.0.0.8"), "{l}");
    assert!(line_of("10.0.0.8").ends_with("[\"this machine\",\"10.0.0.8/32\"]"));
    // Older than a day: not shown.
    assert!(lines.iter().all(|l| !l.contains("10.0.0.7")), "{lines:?}");
    // A peer the config now allows drops out; all allowed, nothing is shown.
    let set = list(&["this machine", "192.168.1.20"]);
    let lines = banner(&refused, &set, &lan, now, utc);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("10.0.0.8"), "{lines:?}");
    assert!(banner(&refused, &DetectionClients::Lan, &lan, now, utc).is_empty());
    // Through a proxy: the proxy is named, never the forwarded address, and no line is offered.
    let r = Refusals::default();
    r.note(
        Refusal::Forwarded {
            peer: ip("127.0.0.1"),
            named: ip("192.168.1.66"),
        },
        now,
    );
    let lines = banner(&r.list(), &me, &lan, now, utc);
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("127.0.0.1 (1 refused"), "{lines:?}");
    assert!(!lines[0].contains("192.168.1.66"), "{lines:?}");
    assert!(!lines[0].contains("detection_clients\":"), "{lines:?}");
    assert!(
        banner(
            &r.list(),
            &list(&["this machine", "192.168.1.66"]),
            &lan,
            now,
            utc
        )
        .is_empty()
    );
    // Bounded: the newest peers only.
    let r = Refusals::default();
    for i in 0..20u8 {
        r.note(Refusal::Peer(IpAddr::from([10, 1, 0, i])), now);
    }
    assert_eq!(r.list().len(), MAX_REMEMBERED);
    assert_eq!(r.list()[0].ip, ip("10.1.0.19"));
}

fn request(method: &str, uri: &str, peer: &str) -> Request<Body> {
    from_peer(
        Request::builder()
            .method(method)
            .uri(uri)
            .body(Body::empty())
            .unwrap(),
        peer,
    )
}

/// The default state: `detection_clients` unset (this machine, not a container).
fn default_state() -> Arc<AppState> {
    test_state_with(|c| c.detection_clients = None)
}

const VISION: [(&str, &str, &str); 3] = [
    ("POST", "/v1/vision/detection", "detect"),
    ("POST", "/v1/vision/custom/ipcam-general", "custom"),
    ("GET", "/v1/vision/custom/list", "list"),
];

/// Default: this machine (loopback and its own LAN address) is served, on both ports and
/// without a session; another LAN peer gets 403 in the CodeProject.AI error shape, naming the
/// entry to add, and its refusal reaches the signed-in Home page, never `/v1/status`.
#[tokio::test]
async fn by_default_only_this_machine_calls_the_detection_api() {
    let state = default_state();
    for peer in [LOCAL, "[::1]:1", "192.168.1.10:1", "[fd00::10]:1"] {
        for (method, uri, _) in VISION {
            for req in [
                anonymous(request(method, uri, peer)),
                plain(request(method, uri, peer)),
            ] {
                let (s, _, b) = call(&state, req).await;
                assert_ne!(
                    s,
                    StatusCode::FORBIDDEN,
                    "{method} {uri} from {peer}: {}",
                    String::from_utf8_lossy(&b)
                );
            }
        }
    }
    for peer in [REMOTE, "192.168.1.20:1", "[fd00::5]:1"] {
        for (method, uri, command) in VISION {
            let (s, h, b) = call(&state, anonymous(request(method, uri, peer))).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{method} {uri} from {peer}");
            assert!(
                h[header::CONTENT_TYPE]
                    .to_str()
                    .unwrap()
                    .starts_with("application/json")
            );
            let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
            assert_eq!(j["success"], false);
            assert_eq!(j["command"], command);
            assert_eq!(j["moduleId"], crate::MODULE_ID);
            assert_eq!(j["count"], 0);
            assert!(j["predictions"].as_array().unwrap().is_empty());
            let msg = j["message"].as_str().unwrap();
            assert_eq!(j["error"].as_str(), Some(msg));
            let shown = peer.rsplit_once(':').unwrap().0.trim_matches(['[', ']']);
            assert!(msg.contains("detection_clients"), "{msg}");
            assert!(msg.contains(&format!("from {shown}.")), "{msg}");
            assert!(msg.contains("Test page"), "{msg}");
        }
    }
    let msg = {
        let (_, _, b) = call(&state, request("GET", "/v1/vision/custom/list", REMOTE)).await;
        serde_json::from_slice::<serde_json::Value>(&b).unwrap()["message"]
            .as_str()
            .unwrap()
            .to_string()
    };
    assert!(msg.contains("\"10.0.0.5/32\""), "{msg}");
    // Home names the peer and the line; the open status route does not.
    let (_, _, home) = call(&state, request("GET", "/", REMOTE)).await;
    let home = String::from_utf8(home).unwrap();
    assert!(home.contains("id=\"detection-refused\""), "{home}");
    assert!(home.contains("10.0.0.5 ("), "{home}");
    assert!(
        home.contains(
            "&#34;detection_clients&#34;: [&#34;this machine&#34;,&#34;10.0.0.5/32&#34;]"
        ),
        "{home}"
    );
    let (_, _, status) = call(&state, anonymous(request("GET", "/v1/status", LOCAL))).await;
    let status = String::from_utf8(status).unwrap();
    assert!(!status.contains("10.0.0.5"), "{status}");
    assert!(!status.contains("detection_clients"), "{status}");
}

/// `lan` serves every peer the network rule lets in; a list serves exactly its entries; a
/// change applies to the next request, and the Home banner goes away with it.
#[tokio::test]
async fn lan_and_lists_apply_at_once() {
    let state = default_state();
    let list_req = |peer: &str| anonymous(request("GET", "/v1/vision/custom/list", peer));
    assert_eq!(
        call(&state, list_req(REMOTE)).await.0,
        StatusCode::FORBIDDEN
    );
    state
        .config
        .update("test", |c| {
            c.detection_clients = Some(DetectionClients::Lan);
            Ok(())
        })
        .unwrap();
    for peer in [REMOTE, "192.168.1.20:1", "[fe80::5]:1", LOCAL] {
        assert_eq!(
            call(&state, list_req(peer)).await.0,
            StatusCode::OK,
            "{peer}"
        );
    }
    let (_, _, home) = call(&state, request("GET", "/", REMOTE)).await;
    assert!(
        !String::from_utf8(home)
            .unwrap()
            .contains("detection-refused")
    );
    state
        .config
        .update("test", |c| {
            c.detection_clients = Some(list(&["10.0.0.5"]));
            Ok(())
        })
        .unwrap();
    assert_eq!(call(&state, list_req(REMOTE)).await.0, StatusCode::OK);
    for peer in ["10.0.0.6:1", LOCAL] {
        assert_eq!(
            call(&state, list_req(peer)).await.0,
            StatusCode::FORBIDDEN,
            "{peer}"
        );
    }
    // A local reverse proxy forwarding a LAN client: refused under the default.
    state
        .config
        .update("test", |c| {
            c.detection_clients = None;
            Ok(())
        })
        .unwrap();
    let mut r = list_req(LOCAL);
    r.headers_mut()
        .insert("x-forwarded-for", "192.168.1.50".parse().unwrap());
    let (s, _, b) = call(&state, r).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let msg = String::from_utf8(b).unwrap();
    assert!(msg.contains("forwarding header"), "{msg}");
    // The header's value is client text: not in the answer, nor on Home, which names the proxy.
    assert!(!msg.contains("192.168.1.50"), "{msg}");
    let (_, _, home) = call(&state, request("GET", "/", LOCAL)).await;
    let home = String::from_utf8(home).unwrap();
    assert!(home.contains("127.0.0.1 ("), "{home}");
    assert!(home.contains("a proxy there forwards"), "{home}");
    assert!(!home.contains("192.168.1.50"), "{home}");
}

/// The Test page's route: signed in (HTTPS) from any LAN peer the allowlist refuses, the same
/// handlers (a failed model answers as on the API); anonymous it wants a sign-in, and the plain
/// port does not serve it.
#[tokio::test]
async fn the_test_route_is_signed_in_and_not_allowlisted() {
    let state = default_state();
    let upload = |uri: &str, peer: &str| {
        let mut r = multipart(&[("image", b"not a jpeg")]);
        *r.uri_mut() = uri.parse().unwrap();
        *r.method_mut() = axum::http::Method::POST;
        r.headers_mut().insert(
            crate::server::detect::NO_COLLECT_HEADER,
            "1".parse().unwrap(),
        );
        from_peer(r, peer)
    };
    for (uri, command) in [
        ("/v1/test/detect", "detect"),
        ("/v1/test/detect?model=", "detect"),
        ("/v1/test/detect?model=ipcam-general", "custom"),
    ] {
        let (s, _, b) = call(&state, upload(uri, REMOTE)).await;
        assert_eq!(s, StatusCode::OK, "{uri}: {}", String::from_utf8_lossy(&b));
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(j["command"], command, "{uri}");
        assert!(
            j["message"].as_str().unwrap().contains("ipcam-general"),
            "{j}"
        );
    }
    let (s, _, b) = call(&state, upload("/v1/test/detect?model=nope", REMOTE)).await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8_lossy(&b).contains("Unknown model"));
    let (s, _, _) = call(&state, anonymous(upload("/v1/test/detect", REMOTE))).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let (s, _, _) = call(&state, plain(upload("/v1/test/detect", LOCAL))).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
}

/// Detection reads no account: a damaged `users.json` (sign-in answers 503) leaves it alone.
#[tokio::test]
async fn a_damaged_account_file_never_touches_detection() {
    let state = default_state();
    let root = state.running().data_root();
    std::fs::write(
        crate::private_dir::path(&root).join("users.json"),
        b"{ not json",
    )
    .unwrap();
    let (s, _, _) = call(&state, request("GET", "/config", LOCAL)).await;
    assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE);
    for (method, uri, _) in VISION {
        let (s, _, _) = call(&state, anonymous(request(method, uri, LOCAL))).await;
        assert_ne!(s, StatusCode::FORBIDDEN, "{uri}");
        assert_ne!(s, StatusCode::SERVICE_UNAVAILABLE, "{uri}");
    }
}

/// A peer refused often stays remembered while new ones come and go (IPv6 privacy addresses,
/// a scan), so the real Blue Iris is never pushed off the Home page; `note` says when a peer is
/// new.
#[test]
fn a_busy_peer_is_never_pushed_out_by_new_ones() {
    let refusals = Refusals::default();
    let now = Utc::now();
    let blue_iris = ip("192.168.1.66");
    assert!(refusals.note(Refusal::Peer(blue_iris), now));
    for _ in 0..4 {
        assert!(!refusals.note(Refusal::Peer(blue_iris), now));
    }
    for n in 0..40u16 {
        let rotating = IpAddr::V6(std::net::Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, n + 1));
        assert!(refusals.note(Refusal::Peer(rotating), now));
    }
    let list = refusals.list();
    assert!(list.len() <= MAX_REMEMBERED, "{list:?}");
    assert!(
        list.iter().any(|r| r.ip == blue_iris && r.count == 5),
        "{list:?}"
    );
}

/// No page links to the detection API: a signed-in admin's browser on another machine would be
/// refused under the default and raise a false alarm (log, Event Log, Home banner).
#[tokio::test]
async fn no_page_links_to_the_detection_api() {
    let state = default_state();
    for page in ["/", "/config", "/test"] {
        let (s, _, b) = call(&state, request("GET", page, REMOTE)).await;
        assert_eq!(s, StatusCode::OK, "{page}");
        let html = String::from_utf8(b).unwrap();
        assert!(!html.contains("href=\"/v1/vision"), "{page}");
    }
    assert!(state.network.detection.list().is_empty());
}

/// A refused Blue Iris upload is read to its end before the 403 (S2b's `drain_refused`), so the
/// client reads the answer on a usable connection rather than a reset mid-upload; one declaring
/// more than `DISCARD_LIMIT` is answered without being read.
#[tokio::test]
async fn a_refused_upload_is_read_to_its_end() {
    use futures_util::StreamExt as _;
    use std::sync::atomic::{AtomicBool, Ordering};
    let state = default_state();
    let upload = |length: Option<u64>| {
        let read = Arc::new(AtomicBool::new(false));
        let flag = read.clone();
        let chunks = futures_util::stream::iter(
            [&b"--X\r\n"[..], &[b'z'; 4096][..], &b"\r\n--X--\r\n"[..]]
                .map(|c| Ok::<_, std::io::Error>(bytes::Bytes::copy_from_slice(c))),
        )
        .chain(futures_util::stream::poll_fn(move |_| {
            flag.store(true, Ordering::SeqCst);
            std::task::Poll::Ready(None)
        }));
        let mut b = Request::post("/v1/vision/detection")
            .header(header::CONTENT_TYPE, "multipart/form-data; boundary=X");
        if let Some(n) = length {
            b = b.header(header::CONTENT_LENGTH, n);
        }
        let req = plain(anonymous(from_peer(
            b.body(Body::from_stream(chunks)).unwrap(),
            REMOTE,
        )));
        (req, read)
    };
    let (req, read) = upload(None);
    let (s, _, b) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let answer: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(answer["command"], "detect", "refused by detection_clients");
    assert!(
        read.load(Ordering::SeqCst),
        "the upload was read to its end"
    );
    let past = crate::server::detect::DISCARD_LIMIT as u64 + 1;
    let (req, read) = upload(Some(past));
    let (s, _, _) = call(&state, req).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert!(
        !read.load(Ordering::SeqCst),
        "a declared length past the limit is not read"
    );
}
