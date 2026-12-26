//! Tests of the URL checks ([`super`]): refused and internal addresses (also by
//! `scripts/import_footage.py`), names that resolve to them, and how a URL is shown.

use super::super::{ImportSource, camera_of};
use super::*;
use std::path::Path;

/// QA-107: credentials, a port, `www.`, capitals and an IPv6 literal never name the camera.
#[test]
fn a_url_imports_camera_is_named_after_its_host() {
    assert_eq!(
        site_of("https://user:pw@www.Example.com:8443/v.mp4"),
        "example.com"
    );
    assert_eq!(site_of("HTTPS://example.com/v.mp4?x=1"), "example.com");
    assert_eq!(site_of("https://[2001:db8::1]:443/v.mp4"), "2001:db8::1");
    assert_eq!(site_of("ftp://example.com/v.mp4"), "web");
    let clip = Path::new("video.mp4");
    assert_eq!(
        camera_of(
            clip,
            Some(&site_of("https://user:pw@www.Example.com:8443/v.mp4"))
        ),
        camera_of(clip, Some("example.com"))
    );
}

/// Every spelling of an internal address is refused without touching the network.
#[test]
fn internal_hosts_are_refused() {
    for bad in [
        // Loopback, private, link-local, CGNAT, unspecified.
        "http://127.0.0.1/v.mp4",
        "http://127.1.2.3:8080/v.mp4",
        "http://10.1.2.3/v.mp4",
        "http://172.16.0.1/v.mp4",
        "http://172.31.255.255/v.mp4",
        "http://192.168.1.10/v.mp4",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/v.mp4",
        "http://100.127.255.255/v.mp4",
        "http://0.0.0.0/v.mp4",
        "http://0.1.2.3/v.mp4",
        "http://224.0.0.1/v.mp4",
        "http://255.255.255.255/v.mp4",
        "http://240.0.0.1/v.mp4",
        // Userinfo tricks: the host is what follows the last '@'.
        "http://example.com@127.0.0.1/",
        "http://user:pw@192.168.0.1:8080/x",
        "http://a@b@10.0.0.1/",
        "http://example.com:80@127.0.0.1/",
        // Number forms `inet_aton` accepts.
        "http://2130706433/",
        "http://017700000001/",
        "http://0x7f000001/",
        "http://0X7F000001/",
        "http://0x7f.0.0.1/",
        "http://0177.0.0.1/",
        "http://0177.0.0.0x1/",
        "http://127.1/",
        "http://127.0.1/",
        "http://0x7f.1/",
        "http://10.0xffffff/",
        "http://192.168.257/",
        "http://0/",
        "http://0x/",
        "http://2852039166/",
        // A trailing dot changes nothing.
        "http://127.0.0.1./",
        "http://2130706433./",
        // IPv6: loopback, unspecified, link-local, unique-local, site-local, multicast.
        "http://[::1]/v.mp4",
        "http://[::1]:8080/v.mp4",
        "http://[0:0:0:0:0:0:0:1]/",
        "http://[::]/",
        "http://[fe80::1]/",
        "http://[febf::1]/",
        "http://[fc00::1]/",
        "http://[fd12:3456::1]/",
        "http://[fec0::1]/",
        "http://[ff02::1]/",
        // IPv4 inside IPv6: mapped, compatible, NAT64, 6to4.
        "http://[::ffff:127.0.0.1]/",
        "http://[::ffff:7f00:1]/",
        "http://[::ffff:192.168.1.1]/",
        "http://[::ffff:0:a00:1]/",
        "http://[::127.0.0.1]/",
        "http://[64:ff9b::7f00:1]/",
        "http://[2002:7f00:1::]/",
        "http://[2002:c0a8:101::1]/",
        // Names.
        "http://localhost/",
        "http://LOCALHOST:8080/",
        "http://localhost./",
        "http://foo.localhost/",
        "http://nas.local/",
        "http://NAS.LOCAL./",
        "http://metadata.google.internal/computeMetadata/v1/",
    ] {
        let e = check_url(bad).unwrap_err().to_string();
        assert!(
            e.contains("private or local"),
            "{bad}: the wrong refusal: {e}"
        );
        assert!(e.contains("import the file"), "{bad}: {e}");
    }
}

/// Hosts no resolver should see: a parser that reads them differently from this one could
/// reach a host this check never saw.
#[test]
fn hosts_that_parsers_disagree_on_are_refused() {
    for bad in [
        // A backslash ends the authority for urllib3, not for `urlsplit`.
        "http://127.0.0.1\\@example.com/",
        "http://example.com\\@127.0.0.1/",
        "http://example.com\\.127.0.0.1/",
        // Numbers out of range: not an address, and no real name ends in a number.
        "http://127.0.0.256/",
        "http://1.2.3.4.5/",
        "http://4294967296/",
        "http://6442450945/",
        "http://0x17f000001/",
        "http://0189.0.0.1/",
        "http://256.1.1.1/",
        "http://127..0.1/",
        "http://example.123/",
        // Percent escapes, zone ids and bad brackets.
        "http://%31%32%37.0.0.1/",
        "http://[fe80::1%25eth0]/",
        "http://[not-an-address]/",
        "http://[::1/",
        // Unicode a resolver folds to ASCII: ideographic dots, full-width digits, circled
        // letters.
        "http://127\u{3002}0\u{3002}0\u{3002}1/",
        "http://\u{ff11}\u{ff12}\u{ff17}.0.0.1/",
        "http://\u{24db}\u{24de}\u{24d2}\u{24d0}\u{24db}\u{24d7}\u{24de}\u{24e2}\u{24e3}/",
        "http://b\u{fc}cher.example/",
        // A space in the host.
        "http://exa mple.com/",
    ] {
        assert!(check_url(bad).is_err(), "{bad}");
    }
}

/// Public hosts keep working: a public address, and names that merely look internal.
#[test]
fn public_hosts_pass_the_internal_check() {
    for ok in [
        "https://www.youtube.com/watch?v=abc",
        "http://8.8.8.8/v.mp4",
        "http://[2001:4860:4860::8888]/v.mp4",
        "http://[::ffff:8.8.8.8]/v.mp4",
        "http://[2002:808:808::1]/v.mp4",
        "http://172.15.255.255/",
        "http://172.32.0.1/",
        "http://100.63.255.255/",
        "http://100.128.0.1/",
        "http://192.167.1.1/",
        "http://169.253.1.1/",
        "http://134744072/",
        "http://0x08080808/",
        "https://mylocalhost.com/v",
        "https://localhost.example.com/v",
        "https://local.example.com/v",
        "https://example.internal.com/v",
        "https://notlocal/v",
        "https://cdn-1.example.com/v.mp4",
        "https://1.example.com/v.mp4",
        "https://xn--bcher-kva.example/v.mp4",
        "https://example.com:8443/v.mp4",
        "https://example.com/@user:pw/v.mp4",
        "https://example.com/127.0.0.1/\\x",
        "https://example.com/?u=http://127.0.0.1/",
    ] {
        assert!(check_url(ok).is_ok(), "{ok}: {:?}", check_url(ok));
    }
}

/// A user name or password in the URL is refused, in words that do not repeat it.
#[test]
fn user_info_is_refused_and_never_repeated() {
    for bad in [
        "https://alice:hunter2@example.com/v.mp4",
        "https://hunter2@example.com/v.mp4",
        "https://@example.com/v.mp4",
        "https://alice:hunter2@example.com:8443/v.mp4?x=1",
        "https://alice:hunter2@8.8.8.8/",
    ] {
        let e = check_url(bad).unwrap_err().to_string();
        assert!(e.contains("user name or password"), "{bad}: {e}");
        assert!(!e.contains("hunter2") && !e.contains("alice"), "{e}");
    }
    // Neither does any other refusal.
    for bad in [
        "alice:hunter2@example.com/v.mp4",
        "hunter2@example.com/v.mp4",
        "example.com/v.mp4?sig=hunter2",
        "ftp://alice:hunter2@example.com/v.mp4",
        "https://alice:hunter2@192.168.1.1/",
        "https://alice:hunter2@insecam.org/",
        "https://alice:hunter2@bad host/",
    ] {
        let e = check_url(bad).unwrap_err().to_string();
        assert!(!e.contains("hunter2") && !e.contains("alice"), "{e}");
    }
    let e = check_url("rtsp://192.168.1.10/stream").unwrap_err();
    assert!(e.to_string().contains("got rtsp"), "{e}");
}

/// Titles and records name the video without what the URL may keep secret.
#[test]
fn a_shown_url_has_no_query_but_a_known_sites_video_id() {
    for (url, shown) in [
        (
            "https://cdn.example.com/a/v.mp4?X-Amz-Signature=abc&v=1#t=3",
            "https://cdn.example.com/a/v.mp4",
        ),
        ("https://example.com?sig=abc", "https://example.com"),
        ("https://example.com#tok", "https://example.com"),
        ("https://u:p@Example.com/@me/v", "https://Example.com/@me/v"),
        (
            "https://www.youtube.com/watch?list=PL1&v=dQw4w9WgXcQ&si=tok#x",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ),
        (
            "https://YouTube.com./watch?v=dQw4w9WgXcQ",
            "https://YouTube.com./watch?v=dQw4w9WgXcQ",
        ),
        (
            "https://youtu.be/dQw4w9WgXcQ?si=tok",
            "https://youtu.be/dQw4w9WgXcQ",
        ),
        (
            "https://www.facebook.com/watch/?v=123&tok=x",
            "https://www.facebook.com/watch/?v=123",
        ),
        // Not that site, and not an ID.
        (
            "https://youtube.com.example.org/watch?v=abc",
            "https://youtube.com.example.org/watch",
        ),
        (
            "https://www.youtube.com/watch?v=a%20b",
            "https://www.youtube.com/watch",
        ),
        (
            "https://www.youtube.com/watch?v=",
            "https://www.youtube.com/watch",
        ),
    ] {
        assert_eq!(redact_url(url), shown);
        assert_eq!(ImportSource::Url(url.into()).describe(), shown);
    }
}

/// `is_internal_ip` and its twin in `scripts/import_footage.py`, which checks every connection
/// of the download, agree: on the shared table, and on both sides of every bit boundary around
/// its addresses.
#[test]
fn the_connect_time_check_has_the_same_rules() {
    #[derive(serde::Deserialize)]
    struct Table {
        internal: Vec<IpAddr>,
        public: Vec<IpAddr>,
    }
    let t: Table = serde_json::from_str(include_str!(
        "../../../../../tests/data/import_internal_ips.json"
    ))
    .unwrap();
    let mut ips = Vec::new();
    for (list, want) in [(&t.internal, true), (&t.public, false)] {
        assert!(list.len() > 20);
        for ip in list {
            assert_eq!(is_internal_ip(*ip), want, "{ip}");
            ips.push(*ip);
            match ip {
                IpAddr::V4(v) => {
                    ips.extend((0..32).map(|b| IpAddr::V4((u32::from(*v) ^ (1 << b)).into())))
                }
                IpAddr::V6(v) => {
                    ips.extend((0..128).map(|b| IpAddr::V6((u128::from(*v) ^ (1 << b)).into())))
                }
            }
        }
    }
    let Some(python) = crate::training::progress::test_python::python3("internal addresses") else {
        return;
    };
    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts/import_footage.py");
    let code = "import importlib.util, sys\n\
                    s = importlib.util.spec_from_file_location('m', sys.argv[1])\n\
                    m = importlib.util.module_from_spec(s)\n\
                    s.loader.exec_module(m)\n\
                    for l in sys.stdin.read().split():\n    print(int(m.is_internal_ip(l)))\n";
    let input: String = ips.iter().map(|ip| format!("{ip}\n")).collect();
    let out = crate::training::progress::test_python::run(
        python,
        &["-I", "-B", "-c", code, script],
        &input,
    );
    let said = String::from_utf8(out.stdout).unwrap();
    let said: Vec<bool> = said.lines().map(|l| l.trim() == "1").collect();
    assert_eq!(said.len(), ips.len());
    let differ: Vec<_> = ips
        .iter()
        .zip(&said)
        .filter(|(ip, py)| is_internal_ip(**ip) != **py)
        .collect();
    assert!(differ.is_empty(), "Python answers otherwise for {differ:?}");
}

/// The number forms read as `inet_aton` reads them.
#[test]
fn ipv4_number_forms() {
    let v4 = |a, b, c, d| Some(std::net::Ipv4Addr::new(a, b, c, d));
    assert_eq!(parse_ipv4("127.0.0.1"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("0177.0.0.01"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("0x7f.0x0.0x0.0x1"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("127.1"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("127.0.1"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("1.2.772"), v4(1, 2, 3, 4));
    assert_eq!(parse_ipv4("1.131844"), v4(1, 2, 3, 4));
    assert_eq!(parse_ipv4("2130706433"), v4(127, 0, 0, 1));
    assert_eq!(parse_ipv4("037777777777"), v4(255, 255, 255, 255));
    assert_eq!(parse_ipv4("0xffffffff"), v4(255, 255, 255, 255));
    assert_eq!(parse_ipv4("0"), v4(0, 0, 0, 0));
    assert_eq!(
        parse_ipv4("00000000000000000000000000177.1"),
        v4(127, 0, 0, 1)
    );
    for bad in [
        "",
        ".",
        "1.2.3.256",
        "1.2.65536",
        "1.16777216",
        "4294967296",
        "256.1",
        "1.2.3.4.5",
        "08",
        "0x1g",
        "+1",
        "1.+2",
        "a.b",
    ] {
        assert_eq!(parse_ipv4(bad), None, "{bad}");
    }
}

/// A fake resolver with fixed answers.
fn answers(ips: &'static [&'static str]) -> impl Fn(&str) -> std::io::Result<Vec<IpAddr>> {
    move |_| Ok(ips.iter().map(|s| s.parse().unwrap()).collect())
}

/// One private answer among public ones is enough to refuse; the fake sees the bare host.
#[test]
fn a_name_resolving_to_a_private_address_is_refused() {
    let url = "https://user@Sneaky.Example.com.:8443/v.mp4";
    for ips in [
        &["192.168.1.1"][..],
        &["8.8.8.8", "127.0.0.1"],
        &["2001:4860:4860::8888", "::1"],
        &["::ffff:10.0.0.1"],
    ] {
        let seen = std::cell::RefCell::new(Vec::new());
        let fake = |h: &str| -> std::io::Result<Vec<IpAddr>> {
            seen.borrow_mut().push(h.to_string());
            Ok(ips.iter().map(|s| s.parse().unwrap()).collect())
        };
        let e = check_resolved(url, &fake).unwrap_err().to_string();
        assert!(e.contains("sneaky.example.com"), "{e}");
        assert!(e.contains("private or local"), "{e}");
        assert!(e.contains("import the file"), "{e}");
        assert_eq!(*seen.borrow(), ["sneaky.example.com"], "resolved once");
    }
}

/// Public answers pass; a resolver failure or no answer carries on (yt-dlp reports it).
#[test]
fn public_answers_and_resolver_failures_carry_on() {
    let url = "https://example.com/v.mp4";
    check_resolved(url, &answers(&["93.184.216.34", "2606:2800:220:1::1"])).unwrap();
    check_resolved(url, &answers(&[])).unwrap();
    let broken = |_: &str| -> std::io::Result<Vec<IpAddr>> { Err(std::io::Error::other("no DNS")) };
    check_resolved(url, &broken).unwrap();
}

/// The real resolver, on the one name that needs no network.
#[test]
fn the_system_resolver_answers_for_localhost() {
    let ips = system_resolve("localhost").unwrap();
    assert!(!ips.is_empty());
    assert!(ips.iter().all(|ip| ip.is_loopback()), "{ips:?}");
    let e = check_resolved("http://localhost/", &system_resolve).unwrap_err();
    assert!(e.to_string().contains("resolves to"), "{e}");
}

/// An address literal needs no lookup: `check_url` has read it already.
#[test]
fn address_literals_are_not_resolved() {
    let never = |h: &str| -> std::io::Result<Vec<IpAddr>> { panic!("resolved {h}") };
    check_resolved("http://8.8.8.8/v.mp4", &never).unwrap();
    check_resolved("http://134744072/v.mp4", &never).unwrap();
    check_resolved("http://[2001:4860:4860::8888]/v.mp4", &never).unwrap();
}

#[test]
fn denylisted_hosts_and_other_schemes_are_refused() {
    for bad in [
        "http://www.insecam.org/en/view/123/",
        "https://INSECAM.com/cam",
        "https://images.shodan.io/x.jpg",
        "http://user:pw@opentopia.com:8080/webcam",
        "https://insecam.org./x",
    ] {
        let e = check_url(bad).unwrap_err().to_string();
        assert!(e.contains("is refused"), "{bad}: {e}");
        assert!(e.contains("unsecured"), "{bad}: {e}");
    }
    for bad in [
        "rtsp://192.168.1.10/stream",
        "file:///etc/passwd",
        "ftp://x/y.mp4",
        "",
        "https://",
    ] {
        assert!(check_url(bad).is_err(), "{bad}");
    }
    assert_eq!(
        check_url(" https://www.youtube.com/watch?v=abc ").unwrap(),
        "https://www.youtube.com/watch?v=abc"
    );
    // A host that only contains a denied name is fine.
    assert!(check_url("https://notinsecam.org.example.com/v.mp4").is_ok());
    assert!(check_url("https://example.com/insecam.org.mp4").is_ok());
    assert_eq!(
        host_of("https://[::1]:8080/x").as_deref(),
        Some("::1"),
        "IPv6 literal"
    );
}
