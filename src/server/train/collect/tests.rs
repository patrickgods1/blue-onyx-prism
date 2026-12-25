//! Tests of the Collect tab ([`super`]): the page and its JSON, the settings form, the pictures and
//! sending frames to Review.

use super::*;
use crate::server::test_util::{call, get_text, test_state_with};
use axum::body::Body;
use axum::http::Request;

#[test]
fn the_disk_line_says_how_much_is_protected() {
    // Sizes by the one byte rule (SI); the cap is binary GiB, written as itself and in SI.
    let cap = CollectConfig {
        max_gb: 5.0,
        ..CollectConfig::default()
    };
    let mut s = Status::default();
    s.summary.bytes = 3_000_000;
    assert_eq!(disk_line(&s, &cap), "3.0 MB of the 5 GiB limit (5.4 GB)");
    s.summary.bytes = 7_600_000_000;
    assert_eq!(
        disk_line(&s, &cap),
        "7.6 GB of the 5 GiB limit (5.4 GB)",
        "large sizes in GB"
    );
    s.summary.bytes = 3_000_000;
    s.usage = crate::retention::DatasetUsage {
        prunable_bytes: 1_000_000,
        protected_bytes: 2_000_000,
        protected_frames: 7,
        ..Default::default()
    };
    let l = disk_line(&s, &cap);
    assert!(
        l.starts_with("3.0 MB in all: 1.0 MB toward the 5 GiB limit (5.4 GB)"),
        "{l}"
    );
    // The parts add up to the total as read (388.0 MB beside 241 + 148 would not), in one
    // unit, after rounding.
    s.usage.prunable_bytes = 240_500_000;
    s.usage.protected_bytes = 147_500_000;
    let m = disk_line(&s, &cap);
    assert!(m.starts_with("389 MB in all: 241 MB toward"), "{m}");
    assert!(m.contains("plus 148 MB in 7 frames"), "{m}");
    s.usage.prunable_bytes = 640_000_000;
    s.usage.protected_bytes = 440_000_000;
    let g = disk_line(&s, &cap);
    assert!(
        g.starts_with("1.0 GB in all: 0.6 GB toward the 5 GiB limit (5.4 GB), plus 0.4 GB"),
        "{g}"
    );
    // A small part beside a GB total keeps its own unit, never "0.0 GB".
    assert_eq!(
        sizes_adding_up([5_000_000_000, 12_000_000]),
        ("5.0 GB".into(), ["5.0 GB".into(), "12 MB".into()])
    );
    assert_eq!(
        sizes_adding_up([5_000_000_000, 1024]),
        ("5.0 GB".into(), ["5.0 GB".into(), "1 kB".into()])
    );
    // Each part rounds as the byte rule does: 9,950,000 B is "9.9 MB" there (the float is
    // just under the tie), never "10.0 MB" by a rounding of its own.
    assert_eq!(
        sizes_adding_up([9_950_000, 0]),
        (
            "9.9 MB".into(),
            [crate::text::bytes(9_950_000), "0.0 MB".into()]
        )
    );
    // The total's unit is the byte rule's: just under 1 GB reads 1000 MB, as on the page.
    assert_eq!(
        sizes_adding_up([999_960_000, 0]),
        ("1000 MB".into(), ["1000 MB".into(), "0 MB".into()])
    );
    assert!(
        l.contains(
            "plus 2.0 MB in 7 frames that are never deleted (reviewed, or with boxes \
                 waiting for a decision)"
        ),
        "{l}"
    );
    // Images someone put into the folder explain the rest of a folder over its limit.
    s.usage.prunable_bytes = 1_000_000;
    s.usage.protected_bytes = 2_000_000;
    s.usage.hand_placed_bytes = 4_000_000;
    s.usage.hand_placed_frames = 1;
    let o = disk_line(&s, &cap);
    assert!(o.starts_with("7.0 MB in all: 1.0 MB toward"), "{o}");
    assert!(o.contains("plus 2.0 MB in 7 frames"), "{o}");
    assert!(
        o.ends_with(
            ", plus 4.0 MB in 1 image not saved by the collector or an import (put into the \
                 folder by hand), never deleted either"
        ),
        "{o}"
    );
    s.usage.protected_bytes = 0;
    s.usage.protected_frames = 0;
    s.usage.hand_placed_frames = 3;
    let o = disk_line(&s, &cap);
    assert!(o.starts_with("5.0 MB in all: 1.0 MB toward"), "{o}");
    assert!(!o.contains("reviewed"), "{o}");
    assert!(
        o.contains("limit (5.4 GB), plus 4.0 MB in 3 images not saved"),
        "{o}"
    );
}

#[tokio::test]
async fn the_page_and_the_json_report_how_collection_is_doing() {
    let (state, dir) = collecting_state(None);
    let (_, body) = get_text(&state, "/train/collect").await;
    for want in ["Requests seen", "Frames saved", "Last frame", "Last error"] {
        assert!(body.contains(want), "{want}");
    }
    // The privacy note: the info tone, what a frame keeps and when frames go, from the
    // settings; Save under Advanced, whose fields it saves; Send to review says what it does.
    assert!(
        body.contains("<details class=\"more-line note-info\" id=\"collect-privacy\">"),
        "{body}"
    );
    assert!(body.contains("a picture fingerprint that spots near duplicates"));
    assert!(
        body.contains("frames that can be deleted pass")
            || body.contains("days old")
            || body.contains("No size or age limit is set"),
        "{body}"
    );
    assert!(body.contains("docs/reference/file-formats.md of the documentation"));
    assert!(body.contains("<h2>Settings <span class=\"tag now\">applies on save</span></h2>"));
    let advanced = body.find("id=\"collect-advanced\"").unwrap();
    let save = body.find("<button type=\"submit\">Save</button>").unwrap();
    assert!(
        advanced < save,
        "Save under the Advanced settings it also saves"
    );
    let (_, _, bytes) = call(
        &state,
        Request::get("/v1/dataset").body(Body::empty()).unwrap(),
    )
    .await;
    let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    let h = &v["collection"];
    assert!(h["requests_seen"].is_u64() && h["frames_saved"].is_u64());
    assert_eq!(h["dropped"].as_array().unwrap().len(), 5);
    assert!(h["dropped"][0]["plain"].is_string());
    assert!(h.get("last_frame_at").is_some() && h.get("last_error_at").is_some());
    assert_eq!(v["usage"]["protected_frames"], 0);
    assert_eq!(v["usage"]["hand_placed_frames"], 0);
    assert_eq!(v["usage"]["hand_placed_bytes"], 0);
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn the_settings_form_sets_the_dedup_rule() {
    use crate::collect::config::DedupMode;
    let mut c = CollectConfig::default();
    apply_form(&mut c, &parse(b"dedup_mode=dhash")).unwrap();
    assert_eq!(c.dedup_mode, DedupMode::Dhash);
    apply_form(&mut c, &parse(b"dedup_mode=")).unwrap();
    assert_eq!(
        c.dedup_mode,
        DedupMode::Dhash,
        "an empty field keeps the value"
    );
    apply_form(&mut c, &parse(b"dedup_mode=both")).unwrap();
    assert_eq!(c.dedup_mode, DedupMode::Both);
    let e = apply_form(&mut c, &parse(b"dedup_mode=blocks")).unwrap_err();
    assert!(e.to_string().contains("dedup rule"), "{e}");
    assert_eq!(c.dedup_mode, DedupMode::Both);
}

#[tokio::test]
async fn the_page_selects_the_configured_dedup_rule() {
    use crate::collect::config::DedupMode;
    for mode in [DedupMode::Both, DedupMode::Dhash] {
        let dir = std::env::temp_dir().join(format!("bop-ds-{}", uuid::Uuid::new_v4()));
        let d = dir.clone();
        let state = test_state_with(move |c| {
            c.collect.dir = Some(d);
            c.collect.dedup_mode = mode;
        });
        let (_, page) = get_text(&state, "/train/collect").await;
        let other = if mode == DedupMode::Both {
            "dhash"
        } else {
            "both"
        };
        assert!(
            page.contains(&format!("<option value=\"{}\" selected>", mode.as_str())),
            "{mode:?}"
        );
        assert!(
            page.contains(&format!("<option value=\"{other}\">")),
            "{mode:?}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
}

#[tokio::test]
async fn home_says_whether_it_collects_and_links_the_dataset() {
    let (state, dir) = dataset_state();
    put_frame(&dir, "ir/cam/2026-10-22", "20261022T010203004Z_a");
    let (_, body) = get_text(&state, "/").await;
    assert!(
        body.contains("not collecting &middot; 1 collected"),
        "{body}"
    );
    assert!(body.contains("href=\"/train/collect\""));
    assert!(
        body.contains("Turn on collecting"),
        "the one-line suggestion"
    );
    let (state, _) = collecting_state(Some(dir.clone()));
    let (_, body) = get_text(&state, "/").await;
    assert!(body.contains(">collecting &middot; 1 collected"), "{body}");
    assert!(!body.contains("Turn on collecting"), "{body}");
    let _ = std::fs::remove_dir_all(dir);
}

/// P1: with the dataset folder's drive gone, Home, the Collect tab and `/v1/dataset` say so,
/// name the folder and show no count; nothing makes it.
#[tokio::test]
async fn a_missing_dataset_folder_is_said_and_never_counted_as_empty() {
    let (_, root) = dataset_state();
    std::fs::create_dir_all(&root).unwrap();
    let dir = root.join("drive/dataset");
    let (state, _) = collecting_state(Some(dir.clone()));
    let path = html(&dir.display().to_string());
    let (_, home) = get_text(&state, "/").await;
    assert!(
        home.contains(">stopped &middot; folder not available"),
        "{home}"
    );
    assert!(
        home.contains("Dataset collection stopped. The dataset folder is not"),
        "{home}"
    );
    assert!(home.contains(&path) && home.contains("connect the drive, "));
    assert!(!home.contains("0 collected"), "{home}");
    assert!(
        !home.contains("once space is free"),
        "not the disk stop: {home}"
    );
    let (_, page) = get_text(&state, "/train/collect").await;
    assert!(
        page.contains("Collection stopped. The dataset folder is not"),
        "{page}"
    );
    assert!(page.contains(&path));
    for wrong in [
        "No frames yet",
        "No imports yet",
        "/train/collect/resume",
        " of the 5 GiB",
    ] {
        assert!(!page.contains(wrong), "{wrong}: {page}");
    }
    assert!(page.contains("not known while the folder is not available"));
    let (_, json) = get_text(&state, "/v1/dataset").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["success"], true);
    assert!(
        v["folder_problem"]
            .as_str()
            .unwrap()
            .contains("not available"),
        "{v}"
    );
    assert_eq!(v["disabled"], v["folder_problem"]);
    assert_eq!(v["summary"]["frames"], 0, "the shape stays");
    let (_, _, body) = call(
        &state,
        post("/train/collect/review", "frame=ir/cam/2026-10-22/a.jpg"),
    )
    .await;
    let body = String::from_utf8_lossy(&body);
    assert!(
        body.contains("Nothing queued: The dataset folder is not"),
        "{body}"
    );
    assert!(!root.join("drive").exists());
    // The drive's folder alone is not the drive; with the dataset folder it is an empty dataset.
    std::fs::create_dir(root.join("drive")).unwrap();
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains("folder not available"), "{home}");
    std::fs::create_dir(&dir).unwrap();
    let (_, home) = get_text(&state, "/").await;
    assert!(home.contains(">collecting &middot; 0 collected"), "{home}");
    let (_, json) = get_text(&state, "/v1/dataset").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(
        v["folder_problem"].is_null() && v["disabled"].is_null(),
        "{v}"
    );
    let _ = std::fs::remove_dir_all(root);
}

/// `s` as askama writes it (a Windows path has no character it escapes but `'` and `&`).
fn html(s: &str) -> String {
    s.replace('&', "&#38;").replace('\'', "&#39;")
}

/// N84: frames deleted since the page was loaded are named, and the others queued.
#[tokio::test]
async fn sending_frames_to_review_names_the_ones_that_are_gone() {
    let (state, dir) = dataset_state();
    let day = "ir/cam/2026-10-22";
    let there = put_frame(&dir, day, "20261022T010203004Z_a");
    let gone = put_frame(&dir, day, "20261022T010203004Z_b");
    std::fs::remove_file(dir.join(&gone)).unwrap();
    let send = async |frames: &[&String]| {
        let form: Vec<String> = frames.iter().map(|f| format!("frame={f}")).collect();
        let (_, _, body) = call(&state, post("/train/collect/review", &form.join("&"))).await;
        String::from_utf8_lossy(&body).into_owned()
    };
    let body = send(&[&gone, &there]).await;
    assert!(
        body.contains("Queued 1 frame(s) for review (0 already queued)"),
        "{body}"
    );
    assert!(body.contains("1 frame(s) are gone") && body.contains(&format!("not queued: {gone}.")));
    let body = send(&[&gone]).await;
    assert!(
        body.contains("Nothing queued: 1 frame(s) are gone"),
        "{body}"
    );
    let queued = layout::read_review(&dir.join(REVIEW_QUEUE_FILE));
    assert_eq!(queued.len(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn an_unavailable_folder_under_review_is_said_never_counted() {
    let (_, dir) = dataset_state();
    let gone = dir.join("unplugged");
    let (d, g) = (dir.clone(), gone.clone());
    let state = test_state_with(move |c| {
        c.collect.dir = Some(d);
        c.collect.review_dir = Some(g);
    });
    let (_, body) = get_text(&state, "/train/collect").await;
    assert!(
        body.contains("The folder under review is not available"),
        "{body}"
    );
    assert!(!body.contains("in the Review list"), "{body}");
    assert!(!body.contains("counting&hellip;"), "{body}");
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn settings_form_toggles_and_numbers() {
    let mut c = CollectConfig::default();
    let f = parse(
        b"enabled=on&positive.enabled=on&positive.rate=0.5&positive.interval=60&empty.rate=&max_gb=2&near_threshold.enabled=on&near_threshold.margin=0.05&dir=",
    );
    apply_form(&mut c, &f).unwrap();
    assert!(c.enabled);
    assert!(c.buckets.positive.enabled && !c.buckets.empty.enabled);
    assert_eq!(c.buckets.positive.rate, 0.5);
    assert_eq!(c.buckets.positive.per_camera_min_interval_s, 60);
    assert_eq!(c.buckets.empty.rate, 1.0, "an empty field keeps the value");
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
    assert_eq!(
        c.buckets.empty.night_interval_s, None,
        "a missing field keeps it"
    );
    apply_form(&mut c, &parse(b"empty.night_interval=30")).unwrap();
    assert_eq!(c.buckets.empty.night_interval_s, Some(30));
    apply_form(&mut c, &parse(b"empty.night_interval=")).unwrap();
    assert_eq!(c.buckets.empty.night_interval_s, None, "empty = unset");
    apply_form(&mut c, &parse(b"empty.night_interval=0")).unwrap();
    assert_eq!(c.buckets.empty.night_interval_s, Some(0));
    assert!(apply_form(&mut c, &parse(b"empty.night_interval=soon")).is_err());
    assert_eq!(c.buckets.positive.night_interval_s, None);
    assert_eq!(c.max_gb, 2.0);
    assert_eq!(c.buckets.near_margin(), 0.05);
    assert_eq!(c.dir, None);
    let e = apply_form(&mut c, &parse(b"positive.rate=lots")).unwrap_err();
    assert!(e.to_string().contains("positive rate"), "{e}");
}

fn dataset_state() -> (Arc<AppState>, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("bop-ds-{}", uuid::Uuid::new_v4()));
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.collect.dir = Some(d);
    });
    (state, dir)
}

/// [`dataset_state`] with collection on, on `dir` or a new folder.
fn collecting_state(dir: Option<std::path::PathBuf>) -> (Arc<AppState>, std::path::PathBuf) {
    let dir = dir
        .unwrap_or_else(|| std::env::temp_dir().join(format!("bop-ds-{}", uuid::Uuid::new_v4())));
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.collect.enabled = true;
        c.collect.dir = Some(d);
    });
    (state, dir)
}

/// One frame (image + sidecar + index line) at `rel_day/stem`.
fn put_frame(dir: &std::path::Path, rel_day: &str, stem: &str) -> String {
    put_frame_with(dir, rel_day, stem, &[])
}

/// [`put_frame`] whose reply had predictions labelled `labels`.
fn put_frame_with(dir: &std::path::Path, rel_day: &str, stem: &str, labels: &[&str]) -> String {
    let day = dir.join(rel_day);
    std::fs::create_dir_all(&day).unwrap();
    std::fs::write(day.join(format!("{stem}.jpg")), b"\xFF\xD8jpeg").unwrap();
    let mut r = crate::collect::record::empty_record();
    r.id = stem.into();
    r.buckets = vec![Bucket::Suppressed];
    r.camera = "cam".into();
    r.timestamp = "2026-10-22T01:02:03.004Z".into();
    r.scene = rel_day.split('/').next().unwrap_or("ir").into();
    r.predictions = labels
        .iter()
        .map(|l| crate::collect::record::Det {
            label: (*l).into(),
            score: 0.9,
            bbox: [1.0, 1.0, 5.0, 5.0],
        })
        .collect();
    std::fs::write(
        day.join(format!("{stem}.json")),
        serde_json::to_vec(&r).unwrap(),
    )
    .unwrap();
    let line = crate::collect::record::IndexLine::of(&r, 10);
    layout::append_line(
        &day.join(layout::INDEX_FILE),
        &serde_json::to_string(&line).unwrap(),
    )
    .unwrap();
    format!("{rel_day}/{stem}.jpg")
}

fn post(uri: &str, body: &str) -> Request<Body> {
    Request::post(uri)
        .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
        .body(Body::from(body.to_string()))
        .unwrap()
}

/// Beside the switch, once: this machine cannot train. Nothing of it where it can.
#[test]
fn the_switch_says_that_this_machine_cannot_train() {
    use crate::backend::detect::HardwareInfo;
    use crate::training::capability::{capability, host_for_tests};
    let (state, _dir) = dataset_state();
    let page = |cap| view_on(&state, cap, None, None).render().unwrap();
    let none = capability(&HardwareInfo::new("windows", "x86_64", vec![]), None);
    let html = page(&none);
    assert_eq!(html.matches("cannot train a model").count(), 1, "{html}");
    let (switch, note) = (
        html.find("name=\"enabled\""),
        html.find("cannot train a model"),
    );
    let advanced = html.find("id=\"collect-advanced\"");
    assert!(
        switch < note && note < advanced,
        "{switch:?} {note:?} {advanced:?}"
    );
    assert!(!page(&host_for_tests()).contains("cannot train a model"));
}

#[tokio::test]
async fn page_shows_counts_and_thumbnails_and_serves_only_dataset_frames() {
    let (state, dir) = dataset_state();
    let rel = put_frame(&dir, "ir/cam/2026-10-22", "20261022T010203004Z_abcd");
    std::fs::write(dir.join("secret.jpg"), b"outside the layout").unwrap();
    let (s, page) = get_text(&state, "/train/collect").await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        page.contains("<a href=\"/train/collect\" aria-current=\"page\">"),
        "nav"
    );
    assert!(
        page.contains("Collected frames show whatever your cameras see; they stay on this machine"),
        "privacy note"
    );
    assert!(
        page.contains(&format!("value=\"{rel}\"")),
        "thumbnail checkbox"
    );
    assert!(
        page.contains(
            "/v1/dataset/image?path=ir%2Fcam%2F2026-10-22%2F20261022T010203004Z_abcd.jpg"
        )
    );
    let (s, _, body) = call(
        &state,
        Request::get(format!(
            "/v1/dataset/image?path={}",
            encode_uri_component(&rel)
        ))
        .body(Body::empty())
        .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(body, b"\xFF\xD8jpeg");
    let (s, _, body) = call(
        &state,
        Request::get(format!(
            "/v1/dataset/sidecar?path={}",
            encode_uri_component(&rel)
        ))
        .body(Body::empty())
        .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8_lossy(&body).contains("\"version\":1"));
    for bad in [
        "secret.jpg",
        "..%2Fsecret.jpg",
        "ir%2Fcam%2F2026-10-22%2F..%2F..%2F..%2Fsecret.jpg",
        "ir%2Fcam%2F2026-10-22%2F20261022T010203004Z_abcd.json",
        "%2Fetc%2Fpasswd",
        "ir%2Fcam%2F2026-10-22%2Fmissing.jpg",
    ] {
        let (s, _, _) = call(
            &state,
            Request::get(format!("/v1/dataset/image?path={bad}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{bad}");
    }
    // No path, or a blank one (a 404 before): the request lacks it.
    for uri in [
        "/v1/dataset/image",
        "/v1/dataset/image?path=",
        "/v1/dataset/sidecar?path=+",
    ] {
        let (s, _, b) = call(&state, Request::get(uri).body(Body::empty()).unwrap()).await;
        let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(s, StatusCode::BAD_REQUEST, "{uri}: {v}");
        assert!(v["message"].as_str().unwrap().contains("no `path`"), "{v}");
    }
    let (s, json) = get_text(&state, "/v1/dataset").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["summary"]["frames"], 1);
    assert_eq!(v["summary"]["by_scene"]["ir"]["suppressed"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn label_rows_sort_by_total_with_no_detection_last() {
    let mut s = crate::collect::Summary::default();
    let set = |s: &mut crate::collect::Summary, l: &str, scene: &str, n: u64| {
        s.by_label
            .entry(l.into())
            .or_default()
            .insert(scene.into(), n);
    };
    set(&mut s, layout::NO_DETECTION, "day", 50);
    set(&mut s, "car", "day", 2);
    set(&mut s, "person", "night", 3);
    set(&mut s, "person", "ir", 4);
    set(&mut s, "dog", "ir", 2);
    let rows = label_rows(&s);
    let order: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
    assert_eq!(order, ["person", "car", "dog", layout::NO_DETECTION]);
    assert_eq!(
        rows[0],
        LabelRow {
            label: "person".into(),
            day: 0,
            night: 3,
            ir: 4,
            total: 7
        }
    );
    // Two spellings of one class are one row under the COCO name.
    set(&mut s, "motorbike", "night", 2);
    set(&mut s, "motorcycle", "day", 1);
    set(&mut s, "Motorcycle", "ir", 1);
    let rows = label_rows(&s);
    let order: Vec<&str> = rows.iter().map(|r| r.label.as_str()).collect();
    assert_eq!(
        order,
        ["person", "motorcycle", "car", "dog", layout::NO_DETECTION]
    );
    assert_eq!(
        rows[1],
        LabelRow {
            label: "motorcycle".into(),
            day: 1,
            night: 2,
            ir: 1,
            total: 4
        }
    );
}

#[tokio::test]
async fn page_shows_frames_by_detected_class_and_the_browse_button() {
    let (state, dir) = dataset_state();
    put_frame_with(
        &dir,
        "night/cam/2026-10-22",
        "20261022T010203004Z_a",
        &["person", "person"],
    );
    put_frame_with(
        &dir,
        "ir/cam/2026-10-22",
        "20261022T010203005Z_b",
        &["person", "car"],
    );
    put_frame(&dir, "day/cam/2026-10-22", "20261022T010203006Z_c");
    let (s, page) = get_text(&state, "/train/collect").await;
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("Frames by detected class"), "card");
    assert!(page.contains("Reviewed labels are counted on the"), "note");
    let person = page.find("<tr><td>person</td><td class=\"num\">0</td><td class=\"num\">1</td><td class=\"num\">1</td><td class=\"num\">2</td></tr>");
    let car = page.find("<tr><td>car</td>");
    let none = page.find("<tr><td>(none)</td><td class=\"num\">1</td>");
    assert!(
        person.is_some() && car.is_some() && none.is_some(),
        "{page}"
    );
    assert!(person < car && car < none, "most frames first, (none) last");
    let scene_card = page.find("Frames by scene and bucket").unwrap();
    let class_card = page.find("Frames by detected class").unwrap();
    let camera_card = page.find("<h2>Cameras</h2>").unwrap();
    assert!(scene_card < class_card && class_card < camera_card);
    assert!(
        page.contains("data-browse=\"folder\" data-target=\"dir\""),
        "browse button"
    );
    assert!(page.contains("<dialog id=\"browse-dialog\">"));
    assert!(page.contains("/static/browse.js?v="));
    let (_, json) = get_text(&state, "/v1/dataset").await;
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["summary"]["by_label"]["person"]["night"], 1);
    assert_eq!(v["summary"]["by_label"]["(none)"]["day"], 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn send_to_review_appends_once_and_refuses_bad_paths() {
    let (state, dir) = dataset_state();
    let rel = put_frame(&dir, "ir/cam/2026-10-22", "20261022T010203004Z_abcd");
    let body = format!("frame={}", encode_uri_component(&rel));
    let (s, _, page) = call(&state, post("/train/collect/review", &body)).await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8_lossy(&page).contains("Queued 1 frame(s)"));
    let (_, _, page) = call(&state, post("/train/collect/review", &body)).await;
    assert!(
        String::from_utf8_lossy(&page).contains("Queued 0 frame(s) for review (1 already queued)")
    );
    let q = layout::read_review(&dir.join(REVIEW_QUEUE_FILE));
    assert_eq!(q.len(), 1);
    assert_eq!(q[0].frame, rel);
    assert_eq!(q[0].buckets, vec![Bucket::Suppressed]);
    let (_, _, page) = call(
        &state,
        post("/train/collect/review", "frame=..%2F..%2Fcfg.json"),
    )
    .await;
    assert!(String::from_utf8_lossy(&page).contains("Nothing queued"));
    assert_eq!(layout::read_review(&dir.join(REVIEW_QUEUE_FILE)).len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

/// The Status card's counts are the Train area's: frames collected (the index), frames to
/// review (the Review list) and the unreviewed frames never sent to it, linking to them.
#[tokio::test]
async fn the_status_card_counts_to_review_as_the_strip_does() {
    let (state, dir) = dataset_state();
    let sent = put_frame(&dir, "ir/cam/2026-10-22", "20261022T010203004Z_abcd");
    put_frame(&dir, "ir/cam/2026-10-22", "20261022T010203005Z_abce");
    put_frame(&dir, "day/cam/2026-10-22", "20261022T010203006Z_abcf");
    let body = format!("frame={}", encode_uri_component(&sent));
    call(&state, post("/train/collect/review", &body)).await;
    super::super::forget_tally(&dir);
    let mut page = String::new();
    for _ in 0..200 {
        page = get_text(&state, "/train/collect").await.1;
        if !page.contains("counting&hellip;") {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(
        page.contains("<a href=\"/train/review\">1 in the Review list</a>"),
        "{page}"
    );
    assert!(
        page.contains("<a href=\"/train/review?source=all\">2 not sent to review</a>"),
        "{page}"
    );
    assert!(page.contains("data-term=\"frames_to_review\""));
    assert!(page.contains("data-term=\"frames_collected\""));
    assert!(!page.contains("Review queue"), "the raw line count is gone");
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn settings_form_saves_the_collect_section() {
    let (state, dir) = dataset_state();
    let (s, _, page) = call(
        &state,
        post(
            "/train/collect/settings",
            "enabled=on&positive.enabled=on&empty.enabled=on&empty.interval=120&max_gb=1",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let page = String::from_utf8_lossy(&page);
    assert!(page.contains("Saved to"), "{page}");
    let c = state.config_read().collect.clone();
    assert!(c.enabled && c.buckets.positive.enabled && !c.buckets.suppressed.enabled);
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 120);
    assert_eq!(
        c.buckets.empty.night_interval_s, None,
        "unset: 120 s anyway"
    );
    assert_eq!(c.max_gb, 1.0);
    // Set, then cleared, through the real save path.
    let save = |extra: &str| {
        post(
            "/train/collect/settings",
            &format!("enabled=on&positive.enabled=on&empty.enabled=on&max_gb=1{extra}"),
        )
    };
    let (s, _, _) = call(&state, save("&empty.night_interval=45")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        state.config_read().collect.buckets.empty.night_interval_s,
        Some(45)
    );
    let (_, page) = get_text(&state, "/train/collect").await;
    assert!(page.contains("name=\"empty.night_interval\""), "{page}");
    assert!(page.contains("value=\"45\""));
    let (s, _, _) = call(&state, save("&empty.night_interval=")).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        state.config_read().collect.buckets.empty.night_interval_s,
        None
    );
    let (_, page) = get_text(&state, "/train/collect").await;
    assert!(page.contains("name=\"empty.night_interval\""), "{page}");
    assert!(
        page.contains("placeholder=\"120\""),
        "effective value shown"
    );
    let (_, _, page) = call(
        &state,
        post("/train/collect/settings", "enabled=on&max_gb=0"),
    )
    .await;
    assert!(String::from_utf8_lossy(&page).contains("collect.max_gb"));
    assert_eq!(
        state.config_read().collect.max_gb,
        1.0,
        "an invalid form changes nothing"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// S1: the dataset folder goes through the folder rules: not the data root (it holds `auth`),
/// not `auth` itself; a new folder inside the data root is fine.
#[tokio::test]
async fn settings_form_checks_the_dataset_folder() {
    let (state, dir) = dataset_state();
    let root = state.config_read().data_root();
    std::fs::create_dir_all(root.join("auth")).unwrap();
    let form = |d: &std::path::Path| {
        format!(
            "enabled=on&max_gb=1&dir={}",
            encode_uri_component(&d.display().to_string())
        )
    };
    for bad in [root.clone(), root.join("auth")] {
        let (s, _, page) = call(&state, post("/train/collect/settings", &form(&bad))).await;
        assert_eq!(s, StatusCode::OK);
        let page = String::from_utf8_lossy(&page);
        assert!(page.contains("Not saved: dataset folder: "), "{page}");
        assert_eq!(state.config_read().collect.dir.as_deref(), Some(&*dir));
    }
    let new = root.join("frames-new");
    let (_, _, page) = call(&state, post("/train/collect/settings", &form(&new))).await;
    assert!(String::from_utf8_lossy(&page).contains("Saved to"));
    assert_eq!(state.config_read().collect.dir.as_deref(), Some(&*new));
    // S1 review: a folder outside the browsable roots is fine too (a headless Linux server
    // moving the dataset to `/srv/x`): only the folder rules apply, not the browser's roots.
    let outside = std::env::temp_dir().join(format!("bop-ds-out-{}", uuid::Uuid::new_v4()));
    let (_, _, page) = call(&state, post("/train/collect/settings", &form(&outside))).await;
    let page = String::from_utf8_lossy(&page);
    assert!(page.contains("Saved to"), "{page}");
    assert_eq!(state.config_read().collect.dir.as_deref(), Some(&*outside));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&outside);
}
