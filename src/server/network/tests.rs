//! Tests of the network rule ([`super`]): the subnets, gateways, containers, `allowed_networks` and
//! forwarded addresses. The router's use of it is tested in `router_tests.rs`.

use super::*;
use axum::http::HeaderValue;

fn ip(s: &str) -> IpAddr {
    s.parse().unwrap()
}

fn nets(list: &[&str]) -> Vec<IpNet> {
    list.iter().map(|n| n.parse().unwrap()).collect()
}

fn iface(addrs: &[&str], gateways: &[&str]) -> Interface {
    Interface {
        addrs: nets(addrs),
        gateways: gateways.iter().map(|g| ip(g)).collect(),
    }
}

/// A container with no interface known: the built-in private ranges.
fn container() -> Lan {
    Lan {
        container: true,
        ..Lan::default()
    }
}

/// A box with a wired LAN (IPv4 + IPv6, both gateways), Wi-Fi on another subnet, a Hyper-V /
/// WSL switch and loopback.
fn home() -> Lan {
    Lan::from_interfaces(
        &[
            iface(
                &["192.168.1.10/24", "fe80::10/64", "2a02:1234:5678:1::10/64"],
                &["192.168.1.1", "fe80::1"],
            ),
            iface(&["10.20.0.5/16"], &["10.20.0.1"]),
            iface(&["172.29.160.1/20"], &[]),
            iface(&["127.0.0.1/8", "::1/128"], &[]),
        ],
        false,
    )
}

#[test]
fn the_lan_is_this_machines_subnets_and_nothing_else() {
    let lan = home();
    for a in [
        "127.0.0.1",
        "::1",
        "::ffff:127.0.0.1",
        "192.168.1.10",
        "192.168.1.20",
        "192.168.1.255",
        "::ffff:192.168.1.20",
        "10.20.5.5",
        "172.29.170.3",
        "2a02:1234:5678:1::10",
        "169.254.3.4",
        "fe80::5",
    ] {
        assert_eq!(verdict(ip(a), &[], &lan), Verdict::Allowed, "{a}");
    }
    for a in [
        // Another private subnet behind a router, unique-local without an adapter there.
        "192.168.2.5",
        "10.21.0.1",
        "172.16.0.5",
        "fd00::5",
        // A public subnet of an adapter needs `allowed_networks`.
        "2a02:1234:5678:1::99",
        "2a02:1234:5678:2::1",
        "8.8.8.8",
        "100.64.0.1",
        "0.0.0.0",
        "255.255.255.255",
        "224.0.0.1",
        "::",
        "ff02::1",
        "64:ff9b::c0a8:114",
    ] {
        assert_eq!(verdict(ip(a), &[], &lan), Verdict::Outside, "{a}");
    }
    // Every gateway, an fe80 one and one inside an on-link subnet included.
    for a in ["192.168.1.1", "::ffff:192.168.1.1", "fe80::1", "10.20.0.1"] {
        assert_eq!(verdict(ip(a), &[], &lan), Verdict::Gateway, "{a}");
    }
}

/// A bridge-mode modem, a VPS on a shared public subnet, a VPN overlay in a public or CGNAT
/// range: the adapter's subnet is not local (strangers share it), only this machine's own
/// address on it is, until `allowed_networks` lists it. The skipped subnets are named.
#[test]
fn a_public_subnet_needs_allowed_networks() {
    let lan = Lan::from_interfaces(
        &[
            iface(
                &["203.0.113.10/24", "2a02:1234:5678:1::10/64"],
                &["203.0.113.1"],
            ),
            iface(&["100.100.1.2/10"], &[]),
            iface(&["10.8.0.2/24", "fd12:3456::2/64"], &[]),
            iface(&["169.254.7.7/16", "fe80::7/64", "127.0.0.1/8"], &[]),
        ],
        false,
    );
    for a in ["203.0.113.20", "2a02:1234:5678:1::20", "100.64.0.5"] {
        assert_eq!(verdict(ip(a), &[], &lan), Verdict::Outside, "{a}");
    }
    for a in [
        "203.0.113.10",
        "2a02:1234:5678:1::10",
        "100.100.1.2",
        "10.8.0.7",
        "fd12:3456::9",
    ] {
        assert_eq!(verdict(ip(a), &[], &lan), Verdict::Allowed, "{a}");
    }
    assert_eq!(
        lan.skipped,
        nets(&["100.64.0.0/10", "203.0.113.0/24", "2a02:1234:5678:1::/64"])
    );
    let listed = nets(&["203.0.113.0/24"]);
    assert!(allowed(ip("203.0.113.20"), &listed, &lan));
    // The gateway is still refused.
    assert_eq!(verdict(ip("203.0.113.1"), &listed, &lan), Verdict::Gateway);
}

/// Whatever the adapters, the rule answers nothing the built-in private ranges (the rule
/// before adapter subnets) and `allowed_networks` would not, except this machine's own
/// addresses (a connection from one is this machine).
#[test]
fn the_rule_is_never_wider_than_the_private_ranges_and_the_list() {
    let tables = [
        home(),
        Lan::for_tests(),
        Lan::from_interfaces(
            &[
                iface(&["203.0.113.10/24", "2a02:1234:5678:1::10/64"], &[]),
                iface(&["100.100.1.2/10", "198.18.0.1/15"], &[]),
                iface(&["11.1.1.1/8", "172.32.0.1/11", "192.169.0.1/16"], &[]),
                iface(&["2001:0:4136:e378::1/32", "2002:c000:204::1/16"], &[]),
                iface(&["fc00::1/6", "fec0::1/10", "1.2.3.4/1", "::2/0"], &[]),
            ],
            false,
        ),
    ];
    let probes = [
        "8.8.8.8",
        "1.2.3.5",
        "11.2.2.2",
        "100.64.0.5",
        "100.127.255.1",
        "198.18.5.5",
        "203.0.113.20",
        "172.32.5.5",
        "172.15.0.1",
        "192.169.5.5",
        "2a02:1234:5678:1::20",
        "2a00::2",
        "2001:0:4136:e378::2",
        "2002:c000:205::1",
        "64:ff9b::c0a8:114",
        "fec0::2",
        "fe00::1",
        "f800::1",
        "192.168.1.20",
        "10.1.2.3",
        "172.20.0.1",
        "fd00::5",
        "169.254.1.1",
        "fe80::5",
        "127.0.0.2",
    ];
    for lan in &tables {
        for extra in [Vec::new(), nets(&["198.51.100.0/24"])] {
            for p in probes {
                let a = ip(p).to_canonical();
                if allowed(a, &extra, lan) && !lan.own.contains(&a) {
                    assert!(
                        local(a) || extra.iter().any(|n| n.contains(&a)),
                        "{p} answered beyond the private ranges: {lan:?}"
                    );
                }
            }
        }
    }
}

/// This machine counts before its gateways: a PPP / RAS adapter on Windows can name its own
/// address as its gateway.
#[test]
fn this_machine_counts_before_its_gateways() {
    let lan = Lan::from_interfaces(
        &[
            iface(&["10.9.0.5/32"], &["10.9.0.5"]),
            iface(&["127.0.0.1/8"], &["127.0.0.1"]),
        ],
        false,
    );
    assert_eq!(verdict(ip("10.9.0.5"), &[], &lan), Verdict::Allowed);
    assert_eq!(verdict(ip("127.0.0.1"), &[], &lan), Verdict::Allowed);
}

#[test]
fn only_an_exact_entry_lets_a_gateway_in() {
    let lan = home();
    for wide in [
        nets(&["192.168.1.0/24"]),
        nets(&["192.168.0.0/16", "fe80::/10"]),
        nets(&["0.0.0.0/1", "128.0.0.0/1", "::/1", "8000::/1"]),
    ] {
        assert!(!allowed(ip("192.168.1.1"), &wide, &lan), "{wide:?}");
        assert!(!allowed(ip("fe80::1"), &wide, &lan), "{wide:?}");
    }
    let exact = nets(&["192.168.1.1/32", "fe80::1/128"]);
    assert!(allowed(ip("192.168.1.1"), &exact, &lan));
    assert!(allowed(ip("::ffff:192.168.1.1"), &exact, &lan));
    assert!(allowed(ip("fe80::1"), &exact, &lan));
    // The entry lets that gateway in, not the other one.
    assert!(!allowed(ip("10.20.0.1"), &exact, &lan));
}

#[test]
fn an_interface_that_appears_later_counts_from_the_next_snapshot() {
    let before = home();
    assert!(!allowed(ip("10.50.0.7"), &[], &before));
    let mut table = vec![iface(&["192.168.1.10/24"], &["192.168.1.1"])];
    table.push(iface(&["10.50.0.2/24"], &[]));
    let after = Lan::from_interfaces(&table, false);
    assert!(allowed(ip("10.50.0.7"), &[], &after));
    assert!(allowed(ip("192.168.1.20"), &[], &after));
    // A new IPv6 (temporary) address on a known adapter is this machine at once.
    let temp = Lan::from_interfaces(&[iface(&["2a02:1234:5678:1::beef/128"], &[])], false);
    assert!(allowed(ip("2a02:1234:5678:1::beef"), &[], &temp));
}

#[test]
fn the_same_adapters_in_another_order_are_the_same_table() {
    let a = iface(&["192.168.1.10/24", "fd00::10/64"], &["192.168.1.1"]);
    let b = iface(
        &["10.50.0.2/24", "192.168.1.11/24"],
        &["fe80::1", "192.168.1.1"],
    );
    let one = Lan::from_interfaces(&[a.clone(), b.clone()], false);
    let other = Lan::from_interfaces(&[b, a], false);
    assert_eq!(one, other);
    assert_eq!(one.gateways.len(), 2, "{:?}", one.gateways);
    assert_eq!(one.subnets.len(), 3, "{:?}", one.subnets);
}

#[test]
fn tunnels_and_short_prefixes_are_no_subnet() {
    let lan = Lan::from_interfaces(
        &[iface(
            &[
                "2001:0:4136:e378:8000:63bf:3fff:fdd2/32",
                "2002:c000:204::1/16",
                "2002:c000:204::1/48",
                "64:ff9b::1/96",
                "1.2.3.4/4",
                "2a00::1/16",
                "0.0.0.0/0",
            ],
            &[],
        )],
        false,
    );
    assert!(lan.subnets.is_empty(), "{:?}", lan.subnets);
    for a in [
        "2001:0:4136:e378::1",
        "2002:c000:205::1",
        "1.2.3.5",
        "2a00::2",
    ] {
        assert!(!allowed(ip(a), &[], &lan), "{a}");
    }
    // Their own addresses still are this machine.
    assert!(allowed(ip("1.2.3.4"), &[], &lan));
    assert!(allowed(ip("2002:c000:204::1"), &[], &lan));
}

/// In a container (`BOP_IN_CONTAINER`) every client arrives from the bridge network: the
/// built-in private ranges, no gateway refusal, so a LAN client behind Docker's proxy and
/// the bridge gateway itself are served.
#[test]
fn a_container_keeps_the_private_ranges() {
    let mut lan = container();
    lan.gateways = vec![ip("172.17.0.1")];
    assert!(allowed(ip("172.17.0.1"), &[], &lan));
    assert!(allowed(ip("192.168.1.50"), &[], &lan));
    assert!(!allowed(ip("8.8.8.8"), &[], &lan));
}

#[test]
fn the_container_ranges_are_allowed_and_nothing_else() {
    let lan = container();
    for a in [
        "127.0.0.1",
        "127.255.255.254",
        "10.0.0.0",
        "10.255.255.255",
        "172.16.0.0",
        "172.20.1.2",
        "172.31.255.255",
        "192.168.0.0",
        "192.168.1.2",
        "192.168.255.255",
        "169.254.0.1",
        "169.254.255.254",
        "::1",
        "fe80::1",
        "febf:ffff::1",
        "fc00::1",
        "fd00::1",
        "fdff:ffff::1",
        "::ffff:192.168.1.2",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.5",
    ] {
        assert!(allowed(ip(a), &[], &lan), "{a} should be allowed");
    }
    for a in [
        "8.8.8.8",
        "1.1.1.1",
        "203.0.113.5",
        "9.255.255.255",
        "11.0.0.0",
        "172.15.255.255",
        "172.32.0.0",
        "192.167.255.255",
        "192.169.0.0",
        "169.253.255.255",
        "169.255.0.0",
        "100.64.0.1",
        "100.127.255.254",
        "0.0.0.0",
        "255.255.255.255",
        "224.0.0.1",
        "239.255.255.250",
        "::",
        "::ffff:8.8.8.8",
        "::ffff:0.0.0.0",
        // IPv4-compatible (deprecated), not mapped: not taken for 127.0.0.1.
        "::127.0.0.1",
        "64:ff9b::808:808",
        "64:ff9b::c0a8:102",
        "2001:db8::1",
        "2606:4700::1111",
        "fec0::1",
        "fe7f:ffff::1",
        "fec0:ffff::1",
        "fbff:ffff::1",
        "fe00::1",
        "ff02::1",
        "ff05::1:3",
    ] {
        assert!(!allowed(ip(a), &[], &lan), "{a} should be refused");
    }
}

#[test]
fn listed_networks_add_to_the_rule() {
    let lan = Lan::default();
    let tailscale = nets(&["100.64.0.0/10", "fd7a:115c:a1e0::/48"]);
    assert!(!allowed(ip("100.64.0.1"), &[], &lan));
    assert!(allowed(ip("100.64.0.1"), &tailscale, &lan));
    assert!(allowed(ip("::ffff:100.100.1.2"), &tailscale, &lan));
    assert!(allowed(ip("100.127.255.255"), &tailscale, &lan));
    assert!(!allowed(ip("100.128.0.0"), &tailscale, &lan));
    assert!(!allowed(ip("8.8.8.8"), &tailscale, &lan));
    // A single address (`/32`) and an IPv6 one.
    assert!(allowed(ip("203.0.113.5"), &nets(&["203.0.113.5/32"]), &lan));
    assert!(!allowed(
        ip("203.0.113.6"),
        &nets(&["203.0.113.5/32"]),
        &lan
    ));
    assert!(allowed(ip("2001:db8::1"), &nets(&["2001:db8::/32"]), &lan));
    // A listed network never opens the unspecified, multicast or broadcast addresses.
    let wide = nets(&["0.0.0.0/1", "128.0.0.0/1", "::/1", "8000::/1"]);
    assert!(allowed(ip("8.8.8.8"), &wide, &lan));
    for a in ["0.0.0.0", "255.255.255.255", "224.0.0.1", "::", "ff02::1"] {
        assert!(!allowed(ip(a), &wide, &lan), "{a}");
    }
}

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.append(
            axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
            HeaderValue::from_str(v).unwrap(),
        );
    }
    h
}

fn check(pairs: &[(&str, &str)]) -> Option<(&'static str, Problem)> {
    forwarding_problem(&headers(pairs), &[], &Lan::for_tests())
}

#[test]
fn private_forwarded_addresses_pass() {
    assert_eq!(check(&[]), None);
    for (name, value) in [
        ("x-forwarded-for", "192.168.1.9"),
        ("X-Forwarded-For", "192.168.1.9, 10.0.0.1 ,127.0.0.1"),
        ("x-forwarded-for", "192.168.1.9:51234"),
        ("x-forwarded-for", "fd00::1"),
        ("x-forwarded-for", "[fd00::1]:443"),
        ("x-forwarded-for", "[fe80::1%eth0]"),
        ("x-forwarded-for", "fe80::1%25"),
        ("x-forwarded-for", "::ffff:192.168.1.9"),
        ("x-real-ip", "10.1.2.3"),
        ("forwarded", "for=192.168.1.9"),
        ("Forwarded", "For=192.168.1.9;proto=https;by=10.0.0.1"),
        ("forwarded", "for=\"[fd00::1]:4711\""),
        ("forwarded", "for=\"192.168.1.9:80\", for=10.0.0.2"),
        ("forwarded", "FOR=\"10.0.0.2\";host=\"a,b;c\""),
        ("forwarded", "proto=https;host=example.test"),
        ("forwarded", "for=10.0.0.2, , for=10.0.0.3"),
        ("forwarded", "for=\"\\1\\0.0.0.4\""),
    ] {
        assert_eq!(check(&[(name, value)]), None, "{name}: {value}");
    }
    // A listed network passes in a header too.
    let h = headers(&[("x-forwarded-for", "100.64.0.9")]);
    let lan = Lan::for_tests();
    assert_eq!(
        forwarding_problem(&h, &nets(&["100.64.0.0/10"]), &lan),
        None
    );
    assert!(forwarding_problem(&h, &[], &lan).is_some());
}

#[test]
fn public_or_unreadable_forwarded_addresses_refuse() {
    let outside = |a: &str| Problem::Outside(ip(a));
    for (pairs, want) in [
        (
            vec![("x-forwarded-for", "8.8.8.8")],
            ("x-forwarded-for", outside("8.8.8.8")),
        ),
        (
            vec![("x-forwarded-for", "192.168.1.9, 8.8.8.8")],
            ("x-forwarded-for", outside("8.8.8.8")),
        ),
        (
            vec![("x-forwarded-for", "8.8.8.8:443")],
            ("x-forwarded-for", outside("8.8.8.8")),
        ),
        // The second occurrence of a header counts as much as the first.
        (
            vec![
                ("x-forwarded-for", "192.168.1.9"),
                ("x-forwarded-for", "203.0.113.5"),
            ],
            ("x-forwarded-for", outside("203.0.113.5")),
        ),
        (
            vec![("x-forwarded-for", "[2001:db8::1]:80")],
            ("x-forwarded-for", outside("2001:db8::1")),
        ),
        (
            vec![("x-forwarded-for", "::ffff:8.8.8.8")],
            ("x-forwarded-for", outside("8.8.8.8")),
        ),
        (
            vec![("x-forwarded-for", "64:ff9b::808:808")],
            ("x-forwarded-for", outside("64:ff9b::808:808")),
        ),
        (
            vec![("x-forwarded-for", "unknown")],
            ("x-forwarded-for", Problem::Unknown),
        ),
        (
            vec![("x-forwarded-for", "10.0.0.1,")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "localhost")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "10.0.0.1:port")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "[fd00::1]x")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "[fd00::1")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "fe80::1%")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-forwarded-for", "10.0.0.1:123456")],
            ("x-forwarded-for", Problem::Unreadable),
        ),
        (
            vec![("x-real-ip", "8.8.4.4")],
            ("x-real-ip", outside("8.8.4.4")),
        ),
        (
            vec![("x-real-ip", "garbage")],
            ("x-real-ip", Problem::Unreadable),
        ),
        (
            vec![("CF-Connecting-IP", "8.8.8.8")],
            ("cf-connecting-ip", outside("8.8.8.8")),
        ),
        (
            vec![("True-Client-IP", "2001:db8::5")],
            ("true-client-ip", outside("2001:db8::5")),
        ),
        (
            vec![("X-Client-IP", "unknown")],
            ("x-client-ip", Problem::Unknown),
        ),
        (
            vec![("X-Cluster-Client-IP", "203.0.113.9:80")],
            ("x-cluster-client-ip", outside("203.0.113.9")),
        ),
        (
            vec![("Fastly-Client-IP", "nope")],
            ("fastly-client-ip", Problem::Unreadable),
        ),
        // A default gateway in a header is refused like the peer would be.
        (
            vec![("x-forwarded-for", "192.168.1.254")],
            ("x-forwarded-for", outside("192.168.1.254")),
        ),
        (
            vec![("forwarded", "for=8.8.8.8")],
            ("forwarded", outside("8.8.8.8")),
        ),
        (
            vec![("Forwarded", "FoR=\"[2001:db8:cafe::17]:4711\"")],
            ("forwarded", outside("2001:db8:cafe::17")),
        ),
        (
            vec![("forwarded", "for=192.168.1.9;proto=http, for=198.51.100.17")],
            ("forwarded", outside("198.51.100.17")),
        ),
        (
            vec![("forwarded", "proto=https;for=10.0.0.1;for=8.8.8.8")],
            ("forwarded", outside("8.8.8.8")),
        ),
        (
            vec![("forwarded", "for=unknown")],
            ("forwarded", Problem::Unknown),
        ),
        (
            vec![("forwarded", "for=\"UNKNOWN\"")],
            ("forwarded", Problem::Unknown),
        ),
        (
            vec![("forwarded", "for=_hidden")],
            ("forwarded", Problem::Obfuscated),
        ),
        (
            vec![("forwarded", "for=\"_SEVKISEK\"")],
            ("forwarded", Problem::Obfuscated),
        ),
        (
            vec![("forwarded", "for=\"[fd00::1]:_obfport\"")],
            ("forwarded", Problem::Unreadable),
        ),
        (
            vec![("forwarded", "for=")],
            ("forwarded", Problem::Unreadable),
        ),
        (
            vec![("forwarded", "for=\"10.0.0.1")],
            ("forwarded", Problem::Unreadable),
        ),
        (
            vec![("forwarded", "for=10.0.0.1\"x\"")],
            ("forwarded", Problem::Unreadable),
        ),
        (
            vec![("forwarded", "garbage")],
            ("forwarded", Problem::Unreadable),
        ),
        (
            vec![("forwarded", "for=10.0.0.1"), ("forwarded", "for=8.8.8.8")],
            ("forwarded", outside("8.8.8.8")),
        ),
        // A private header does not cover a public one of another name.
        (
            vec![("x-real-ip", "10.0.0.1"), ("forwarded", "for=8.8.8.8")],
            ("forwarded", outside("8.8.8.8")),
        ),
    ] {
        assert_eq!(check(&pairs), Some(want), "{pairs:?}");
    }
    // A value that is not text.
    let mut h = HeaderMap::new();
    h.insert(
        "x-forwarded-for",
        HeaderValue::from_bytes(b"10.0.0.1\xff").unwrap(),
    );
    assert_eq!(
        forwarding_problem(&h, &[], &Lan::for_tests()),
        Some(("x-forwarded-for", Problem::Unreadable))
    );
}

#[test]
fn a_request_needs_a_peer_inside_and_headers_that_agree() {
    let lan = Lan::for_tests();
    let none = HeaderMap::new();
    assert_eq!(refusal(None, &none, &[], &lan), Some(Refusal::NoPeer));
    assert_eq!(refusal(Some(ip("192.168.1.2")), &none, &[], &lan), None);
    assert_eq!(
        refusal(Some(ip("::ffff:203.0.113.5")), &none, &[], &lan),
        Some(Refusal::Peer(ip("203.0.113.5")))
    );
    let h = headers(&[("x-forwarded-for", "8.8.8.8")]);
    assert_eq!(
        refusal(Some(ip("127.0.0.1")), &h, &[], &lan),
        Some(Refusal::Header {
            peer: ip("127.0.0.1"),
            header: "x-forwarded-for",
            problem: Problem::Outside(ip("8.8.8.8")),
        })
    );
    // A private header never lets an outside peer in.
    let h = headers(&[("x-forwarded-for", "192.168.1.9")]);
    assert_eq!(
        refusal(Some(ip("203.0.113.5")), &h, &[], &lan),
        Some(Refusal::Peer(ip("203.0.113.5")))
    );
    assert_eq!(refusal(Some(ip("127.0.0.1")), &h, &[], &lan), None);
}

#[test]
fn refusals_name_the_peer_and_the_fix_but_no_header_value() {
    for r in [
        Refusal::NoPeer,
        Refusal::Peer(ip("203.0.113.5")),
        Refusal::Gateway(ip("192.168.1.1")),
        Refusal::Header {
            peer: ip("127.0.0.1"),
            header: "forwarded",
            problem: Problem::Outside(ip("8.8.8.8")),
        },
    ] {
        let m = refusal_message(r);
        assert!(
            m.contains("allowed_networks") && m.contains("local network"),
            "{m}"
        );
        assert!(!m.contains("8.8.8.8"), "{m}");
    }
    assert!(refusal_message(Refusal::Peer(ip("203.0.113.5"))).contains("203.0.113.5"));
    // The exact entry to add: the peer alone, and for a gateway that only an exact one works.
    let m = refusal_message(Refusal::Peer(ip("192.168.7.9")));
    assert!(
        m.contains("\"allowed_networks\": [\"192.168.7.9/32\"]"),
        "{m}"
    );
    let m = refusal_message(Refusal::Peer(ip("2001:db8::7")));
    assert!(m.contains("[\"2001:db8::7/128\"]"), "{m}");
    let m = refusal_message(Refusal::Gateway(ip("192.168.1.1")));
    assert!(
        m.contains("gateway") && m.contains("\"allowed_networks\": [\"192.168.1.1/32\"]"),
        "{m}"
    );
    let m = refusal_message(Refusal::Header {
        peer: ip("127.0.0.1"),
        header: "forwarded",
        problem: Problem::Unknown,
    });
    assert!(
        m.contains("127.0.0.1") && m.contains("forwarded header"),
        "{m}"
    );
}

#[test]
fn problems_never_repeat_the_value() {
    for p in [
        Problem::Outside(ip("8.8.8.8")),
        Problem::Unknown,
        Problem::Obfuscated,
        Problem::Unreadable,
    ] {
        assert!(!p.to_string().contains("8.8"), "{p}");
    }
}
