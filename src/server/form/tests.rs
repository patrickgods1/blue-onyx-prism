//! Tests of reading form fields ([`super`]): decoding, repeated keys, on / off values and refusals.

use super::*;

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
