//! Tests of the time zone ([`super`]): its forms, the stamps in logs and file names, midnight and
//! folds and gaps of the wall time.

use super::*;

fn z(s: &str) -> Zone {
    s.parse().unwrap()
}

fn at(s: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(s).unwrap().to_utc()
}

fn wall(y: i32, mo: u32, d: u32, h: u32, mi: u32) -> NaiveDateTime {
    NaiveDate::from_ymd_opt(y, mo, d)
        .unwrap()
        .and_hms_opt(h, mi, 0)
        .unwrap()
}

#[test]
fn parses_every_form() {
    assert_eq!(z(" UTC "), Zone::Utc);
    assert_eq!(z("Local"), Zone::Local);
    let la = z("America/Los_Angeles");
    assert!(matches!(la, Zone::Named(_)));
    assert_eq!(la.to_string(), "America/Los_Angeles");
    for (s, shown) in [
        ("+08:00", "+08:00"),
        ("-05:30", "-05:30"),
        ("+00:00", "+00:00"),
    ] {
        assert_eq!(z(s).to_string(), shown);
    }
    for bad in [
        "",
        "mars",
        "+8",
        "+25:00",
        "+08:60",
        "08:00",
        "+0800",
        "Nowhere/City",
    ] {
        let e = bad.parse::<Zone>().unwrap_err().to_string();
        assert!(e.contains("timezone") && e.contains("IANA"), "{bad}: {e}");
        assert!(!e.contains("log_timezone"), "{e}");
    }
    assert_eq!(Zone::default(), Zone::Local);
}

#[test]
fn serde_round_trips_the_config_form() {
    for s in ["utc", "local", "Europe/Berlin", "-05:30"] {
        let json = serde_json::to_string(&z(s)).unwrap();
        assert_eq!(json, format!("\"{s}\""));
        assert_eq!(serde_json::from_str::<Zone>(&json).unwrap(), z(s));
    }
    let e = serde_json::from_str::<Zone>("\"mars\"")
        .unwrap_err()
        .to_string();
    assert!(e.contains("timezone") && e.contains("mars"), "{e}");
}

#[test]
fn log_stamp_of_a_fixed_instant() {
    let t = at("2026-10-16T00:54:59.580Z");
    let f = |s: &str| z(s).log_stamp(t);
    assert_eq!(f("utc"), "2026-10-16T00:54:59.580Z");
    assert_eq!(f("+08:00"), "2026-10-16T08:54:59.580+08:00");
    assert_eq!(f("-05:30"), "2026-10-15T19:24:59.580-05:30");
    // DST: PDT (-07:00) in October, PST (-08:00) in January.
    assert_eq!(f("America/Los_Angeles"), "2026-10-15T17:54:59.580-07:00");
    let winter = at("2026-01-16T00:00:00Z");
    assert_eq!(
        z("America/Los_Angeles").log_stamp(winter),
        "2026-01-15T16:00:00.000-08:00"
    );
    assert!(DateTime::parse_from_rfc3339(&f("local")).is_ok());
    // A SystemTime works as well.
    let sys = std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_millis(1500);
    assert_eq!(Zone::Utc.log_stamp(sys), "1970-01-01T00:00:01.500Z");
}

#[test]
fn display_names_the_zone() {
    let t = at("2026-11-16T22:02:11.583Z");
    assert_eq!(z("America/Los_Angeles").display(t), "2026-11-16 14:02 PST");
    let summer = at("2026-07-16T22:02:11Z");
    assert_eq!(
        z("America/Los_Angeles").display(summer),
        "2026-07-16 15:02 PDT"
    );
    assert_eq!(z("Europe/Berlin").display(summer), "2026-07-17 00:02 CEST");
    assert_eq!(z("Asia/Kolkata").display(t), "2026-11-17 03:32 IST");
    assert_eq!(Zone::Utc.display(t), "2026-11-16 22:02 UTC");
    assert_eq!(z("+08:00").display(t), "2026-11-17 06:02 +08:00");
    assert_eq!(z("-05:30").display(t), "2026-11-16 16:32 -05:30");
    // A zone whose abbreviation is only a number shows the offset in the usual form.
    assert_eq!(z("America/Sao_Paulo").display(t), "2026-11-16 19:02 -03:00");
    // Local: wall time plus an abbreviation of letters or an offset.
    let local = Zone::Local.display(t);
    let (_, abbr) = local.rsplit_once(' ').unwrap();
    assert!(
        abbr.chars().all(|c| c.is_ascii_alphanumeric())
            || (abbr.len() == 6 && abbr.starts_with(['+', '-'])),
        "{local}"
    );
    assert_eq!(z("Europe/Berlin").display_date(t), "2026-11-16");
    assert_eq!(z("Asia/Tokyo").display_date(t), "2026-11-17");
}

#[test]
fn day_at_the_midnight_edges() {
    let la = z("America/Los_Angeles");
    let d = |y, m, d| NaiveDate::from_ymd_opt(y, m, d).unwrap();
    // 00:00 PST = 08:00 UTC.
    assert_eq!(la.day(at("2026-11-17T07:59:59.999Z")), d(2026, 11, 16));
    assert_eq!(la.day(at("2026-11-17T08:00:00Z")), d(2026, 11, 17));
    // 00:00 IST = 18:30 UTC the day before.
    let ist = z("Asia/Kolkata");
    assert_eq!(ist.day(at("2026-11-16T18:29:59Z")), d(2026, 11, 16));
    assert_eq!(ist.day(at("2026-11-16T18:30:00Z")), d(2026, 11, 17));
    assert_eq!(Zone::Utc.day(at("2026-11-16T23:59:59Z")), d(2026, 11, 16));
    assert_eq!(z("+14:00").day(at("2026-11-16T10:00:00Z")), d(2026, 11, 17));
    assert_eq!(z("-12:00").day(at("2026-11-16T11:59:59Z")), d(2026, 11, 15));
}

#[test]
fn name_stamp_is_wall_time() {
    let t = at("2026-11-16T22:02:11.583Z");
    assert_eq!(z("America/Los_Angeles").name_stamp(t), "20261116-140211");
    assert_eq!(Zone::Utc.name_stamp(t), "20261116-220211");
    assert_eq!(z("+05:30").name_stamp(t), "20261117-033211");
}

#[test]
fn frame_stamps_round_trip() {
    let t = at("2026-11-16T22:02:11.583Z");
    // UTC: exactly the form collector stems had before the zone setting (`...123Z`).
    assert_eq!(Zone::Utc.frame_stamp(t), "20261116T220211583Z");
    assert_eq!(
        Zone::Utc.frame_stamp(t),
        t.format("%Y%m%dT%H%M%S%3fZ").to_string()
    );
    assert_eq!(
        z("America/Los_Angeles").frame_stamp(t),
        "20261116T140211583-0800"
    );
    assert_eq!(z("+05:30").frame_stamp(t), "20261117T033211583p0530");
    assert_eq!(
        z("Asia/Kathmandu").frame_stamp(t),
        "20261117T034711583p0545"
    );
    // Offset 0 is written `Z` (London in winter).
    assert_eq!(z("Europe/London").frame_stamp(t), "20261116T220211583Z");
    let zones = [
        "utc",
        "local",
        "America/Los_Angeles",
        "+05:30",
        "-05:30",
        "-00:30",
        "Asia/Kathmandu",
        "Pacific/Chatham",
        "Europe/London",
        "+14:00",
        "-12:00",
    ];
    let instants = [
        "2026-11-16T22:02:11.583Z",
        "2026-01-01T00:00:00.000Z",
        "2026-12-31T23:59:59.999Z",
        // Los Angeles: the fold (01:00-02:00 twice) and the gap night.
        "2026-11-01T08:30:00.001Z",
        "2026-11-01T09:30:00.002Z",
        "2026-03-08T09:59:59.999Z",
        "2026-03-08T10:00:00.000Z",
        "1999-02-28T12:00:00.500Z",
    ];
    for zone in zones {
        for i in instants {
            let t = at(i);
            let s = z(zone).frame_stamp(t);
            // Allowed in a stem (`collect::layout::names::stem_ok`) and safe in a URL.
            assert!(
                s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_')),
                "{zone} {i}: {s}"
            );
            assert_eq!(parse_frame_stamp(&s), Some(t), "{zone} {i}: {s}");
            assert_eq!(
                parse_frame_stamp(&format!("{s}_a1b2c3")),
                Some(t),
                "{zone} {i}"
            );
        }
    }
    // The two 01:30s of the fold night have different stamps.
    let first = z("America/Los_Angeles").frame_stamp(at("2026-11-01T08:30:00Z"));
    let second = z("America/Los_Angeles").frame_stamp(at("2026-11-01T09:30:00Z"));
    assert_eq!(first, "20261101T013000000-0700");
    assert_eq!(second, "20261101T013000000-0800");
}

#[test]
fn parse_frame_stamp_reads_old_stems_and_refuses_the_rest() {
    let old = parse_frame_stamp("20261022T123456789Z_cam1-abc").unwrap();
    assert_eq!(old, at("2026-10-22T12:34:56.789Z"));
    assert_eq!(parse_frame_stamp("20261022T123456789Z"), Some(old));
    assert_eq!(parse_frame_stamp("20261022T183456789+0600"), Some(old));
    assert_eq!(parse_frame_stamp("20261022T063456789-0600"), Some(old));
    for bad in [
        "",
        "2026",
        "20261022T123456789",
        "20261022 123456789Z",
        "20261022T12345678Z",
        "20261022T123456789X",
        "20261022T123456789-08",
        "20261022T123456789-0860",
        "20261022T123456789-2500",
        "20261022T123456789Z1",
        "20261022T123456789-08001",
        "20261322T123456789Z",
        "20260230T123456789Z",
        "20261022T243456789Z",
        "2026102xT123456789Z",
        "-2026102T123456789Z",
        "frame_20261022T123456789Z",
        "20261022T123456789Zé",
    ] {
        let got = parse_frame_stamp(bad);
        // A non-ASCII character after the stamp ends it like `_`.
        if bad.ends_with('é') {
            assert_eq!(got, Some(old), "{bad}");
        } else {
            assert_eq!(got, None, "{bad}");
        }
    }
}

#[test]
fn parse_wall_at_folds_and_gaps() {
    let la = z("America/Los_Angeles");
    // Fold: 01:30 happens at -07:00 then at -08:00; the earlier is chosen.
    assert_eq!(
        la.parse_wall(wall(2026, 11, 1, 1, 30)),
        Some(at("2026-11-01T08:30:00Z"))
    );
    // Gap: 02:30 does not exist; read with -08:00 it is 10:30 UTC = 03:30 PDT.
    let gap = la.parse_wall(wall(2026, 3, 8, 2, 30)).unwrap();
    assert_eq!(gap, at("2026-03-08T10:30:00Z"));
    assert_eq!(la.wall(gap), wall(2026, 3, 8, 3, 30));
    // Ordinary times, every kind of zone.
    assert_eq!(
        la.parse_wall(wall(2026, 11, 16, 14, 2)),
        Some(at("2026-11-16T22:02:00Z"))
    );
    assert_eq!(
        Zone::Utc.parse_wall(wall(2026, 11, 16, 14, 2)),
        Some(at("2026-11-16T14:02:00Z"))
    );
    assert_eq!(
        z("+05:30").parse_wall(wall(2026, 11, 16, 14, 2)),
        Some(at("2026-11-16T08:32:00Z"))
    );
    // Berlin: gap 02:00-03:00 on 2026-03-29, fold 02:00-03:00 on 2026-10-25.
    let berlin = z("Europe/Berlin");
    assert_eq!(
        berlin.parse_wall(wall(2026, 3, 29, 2, 15)),
        Some(at("2026-03-29T01:15:00Z"))
    );
    assert_eq!(
        berlin.parse_wall(wall(2026, 10, 25, 2, 15)),
        Some(at("2026-10-25T00:15:00Z"))
    );
    // Local: wall -> instant -> wall is the identity on an ordinary day.
    let w = wall(2026, 6, 15, 12, 0);
    assert_eq!(Zone::Local.wall(Zone::Local.parse_wall(w).unwrap()), w);
}

#[test]
fn browser_names_are_safe() {
    assert_eq!(
        z("America/Los_Angeles").browser_name(),
        "America/Los_Angeles"
    );
    assert_eq!(
        z("America/Port-au-Prince").browser_name(),
        "America/Port-au-Prince"
    );
    assert_eq!(z("Etc/GMT+5").browser_name(), "Etc/GMT+5");
    assert_eq!(Zone::Utc.browser_name(), "UTC");
    assert_eq!(z("+08:00").browser_name(), "+08:00");
    assert_eq!(z("-05:30").browser_name(), "-05:30");
    let local = Zone::Local.browser_name();
    assert!(!local.is_empty());
    assert!(local.chars().all(browser_safe), "{local}");
    // An IANA name, or the offset when the computer's zone is not known.
    assert!(
        local.parse::<chrono_tz::Tz>().is_ok()
            || (local.len() == 6 && local.starts_with(['+', '-'])),
        "{local}"
    );
}

#[test]
fn the_process_wide_zone_is_set_and_changed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let before = zone();
    let t = at("2026-11-16T22:02:11.583Z");
    set(z("+08:00"));
    assert_eq!(zone(), z("+08:00"));
    assert_eq!(log_stamp(t), "2026-11-17T06:02:11.583+08:00");
    assert_eq!(display(t), "2026-11-17 06:02 +08:00");
    assert_eq!(display_date(t), "2026-11-17");
    assert_eq!(day(t), NaiveDate::from_ymd_opt(2026, 11, 17).unwrap());
    assert_eq!(name_stamp(t), "20261117-060211");
    assert_eq!(frame_stamp(t), "20261117T060211583p0800");
    assert_eq!(browser_name(), "+08:00");
    assert_eq!(
        parse_wall(wall(2026, 11, 17, 6, 2)),
        Some(at("2026-11-16T22:02:00Z"))
    );
    assert!(!change(z("+08:00")), "the same zone is no change");
    assert!(change(Zone::Utc));
    assert_eq!(zone(), Zone::Utc);
    assert_eq!(set(before), Zone::Utc);
}
