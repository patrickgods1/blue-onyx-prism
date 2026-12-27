//! Tests of the Import and Auto-label forms ([`super`]): their fields, the answers, follow-ups and
//! folders that are refused.

use super::*;
use axum::http::header;

fn form(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
    pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect()
}

/// "Start anyway" posts `ignore_memory_check` (a checkbox: present and truthy = on); absent = refused as
/// usual.
#[test]
fn the_forms_carry_start_anyway() {
    let src = [
        ("source", "path"),
        ("path", "clips"),
        ("confirm_license", "on"),
    ];
    assert!(!import_from_form(&form(&src)).unwrap().ignore_memory_check);
    let mut on = src.to_vec();
    on.push(("ignore_memory_check", "1"));
    assert!(import_from_form(&form(&on)).unwrap().ignore_memory_check);
    let al = [("mode", "labelers"), ("rfdetr", "on")];
    assert!(!autolabel_from_form(&form(&al)).unwrap().ignore_memory_check);
    let mut on = al.to_vec();
    on.push(("ignore_memory_check", "1"));
    assert!(autolabel_from_form(&form(&on)).unwrap().ignore_memory_check);
}

/// QA-094: the import and auto-label forms read a false-like confirmation as unticked
/// (`confirm_large=0` allowed a multi-GB download before).
#[test]
fn false_like_confirmations_are_unticked() {
    for v in crate::server::form::FALSE_LIKE {
        let import = form(&[
            ("path", "clips"),
            ("confirm_large", v),
            ("confirm_license", v),
            ("ignore_memory_check", v),
            ("no_balance", v),
        ]);
        let r = import_from_form(&import).unwrap();
        assert!(!r.allow_large && !r.license_confirmed, "{v:?}");
        assert!(!r.ignore_memory_check && r.balance, "{v:?}");
        let al = form(&[
            ("mode", "labelers"),
            ("confirm_large", v),
            ("confirm_license", v),
            ("ignore_memory_check", v),
            ("mdv6", v),
        ]);
        let r = autolabel_from_form(&al).unwrap();
        assert!(!r.allow_large && !r.confirm_license, "{v:?}");
        assert!(!r.ignore_memory_check && !r.mdv6, "{v:?}");
    }
    let r = import_from_form(&form(&[("path", "clips"), ("confirm_large", "on")])).unwrap();
    assert!(r.allow_large);
}

#[test]
fn import_forms_parse_and_name_the_field() {
    let r = import_from_form(&form(&[
        ("source", "url"),
        ("url", "https://example.org/v.mp4"),
        ("license", "CC BY 4.0"),
        ("confirm_license", "on"),
        ("frames", "50"),
        ("select", "dhash"),
    ]))
    .unwrap();
    assert_eq!(
        r.source,
        ImportSource::Url("https://example.org/v.mp4".into())
    );
    assert!(r.license_confirmed && !r.allow_large);
    assert_eq!((r.frames, r.selection), (50, Selection::Dhash));
    assert_eq!(
        r.max_candidates,
        crate::training::import::DEFAULT_MAX_CANDIDATES
    );
    let r = import_from_form(&form(&[("path", "clips"), ("max_candidates", "300")])).unwrap();
    assert_eq!((r.max_candidates, r.out_dir), (300, None));
    let r = import_from_form(&form(&[("path", "clips"), ("out_dir", "/data/frames")])).unwrap();
    assert_eq!(r.out_dir, Some(PathBuf::from("/data/frames")));
    let e = import_from_form(&form(&[("path", "x"), ("max_candidates", "0")])).unwrap_err();
    assert!(e.to_string().contains("max candidates"), "{e}");
    let e = import_from_form(&form(&[("path", "x"), ("max_candidates", "x")])).unwrap_err();
    assert!(e.to_string().contains("max candidates per video"), "{e}");
    let e = import_from_form(&form(&[("source", "path")])).unwrap_err();
    assert!(e.to_string().contains("give a path"), "{e}");
    let e = import_from_form(&form(&[("path", "x"), ("frames", "many")])).unwrap_err();
    assert!(e.to_string().contains("frames"), "{e}");
    let e = import_from_form(&form(&[("source", "ftp")])).unwrap_err();
    assert!(e.to_string().contains("source"), "{e}");
}

#[test]
fn autolabel_forms_parse() {
    let r = autolabel_from_form(&form(&[
        ("frames", "scene=ir,limit=10"),
        ("gdino", "base"),
        ("vlm", "off"),
        ("rfdetr", "on"),
    ]))
    .unwrap();
    assert_eq!(r.frames.limit, 10);
    assert_eq!(r.gdino, Some(GdinoSize::Base));
    assert_eq!(r.vlm, None);
    assert!(r.rfdetr && !r.siglip);
    let m = autolabel_from_form(&form(&[("with_model", "night-x")])).unwrap();
    assert_eq!(
        m.frames.query["status"], "unreviewed",
        "first-pass labelling; self-training posts status=any"
    );
    assert_eq!((m.device.as_deref(), m.model_accept_score), (None, None));
    assert!(!m.confirm_license);
    // A model run's own fields.
    let m = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "resource:model:rfdetr-large"),
        ("device", "openvino:cpu"),
        ("model_accept_score", "0.8"),
        ("threshold", "0.4"),
        ("confirm_license", "on"),
        ("status", "any"),
    ]))
    .unwrap();
    assert_eq!(m.with_model.as_deref(), Some("resource:model:rfdetr-large"));
    assert_eq!(m.device.as_deref(), Some("openvino:cpu"));
    assert_eq!(m.model_accept_score, Some(0.8));
    assert!(m.confirm_license);
    assert_eq!(m.frames.query["status"], "any");
    // Empty fields are off; the labelers ignore them.
    let m = autolabel_from_form(&form(&[
        ("with_model", "x"),
        ("device", ""),
        ("model_accept_score", ""),
    ]))
    .unwrap();
    assert_eq!((m.device, m.model_accept_score), (None, None));
    let l = autolabel_from_form(&form(&[
        ("mode", "labelers"),
        ("with_model", "x"),
        ("device", "openvino:cpu"),
        ("model_accept_score", "0.9"),
        ("rfdetr", "on"),
    ]))
    .unwrap();
    assert_eq!((l.device, l.model_accept_score), (None, None));
    // Find missing labels: a model run's field, ignored by the labelers.
    let f = form(&[("with_model", "x"), ("missing_only", "on")]);
    assert!(autolabel_from_form(&f).unwrap().missing_only);
    let f = form(&[("with_model", "x")]);
    assert!(!autolabel_from_form(&f).unwrap().missing_only);
    let f = form(&[
        ("mode", "labelers"),
        ("rfdetr", "on"),
        ("missing_only", "on"),
    ]);
    assert!(!autolabel_from_form(&f).unwrap().missing_only);
    let f = form(&[
        ("with_model", "x"),
        ("missing_only", "on"),
        ("model_accept_score", "0.8"),
    ]);
    let e = autolabel_from_form(&f).unwrap_err().to_string();
    assert!(e.contains("pre-accepts nothing"), "{e}");
    let page = include_str!("../../../../templates/train/autolabel.html");
    assert!(page.contains("name=\"missing_only\""));
    assert!(page.contains("eaves exports until you save it again"));
    for (k, v) in [
        ("model_accept_score", "0.1"),
        ("model_accept_score", "1.5"),
        ("model_accept_score", "high"),
        ("device", "tpu"),
    ] {
        let e = autolabel_from_form(&form(&[("with_model", "x"), (k, v)])).unwrap_err();
        assert!(
            e.to_string().contains("accept score") || e.to_string().contains("device"),
            "{k}={v}: {e:#}"
        );
    }
    // The labelers' GPU; a model run ignores it (it has its device).
    let g = autolabel_from_form(&form(&[
        ("mode", "labelers"),
        ("rfdetr", "on"),
        ("gpu", "cuda:1"),
    ]))
    .unwrap();
    assert_eq!(g.gpu.as_deref(), Some("cuda:1"));
    let g = autolabel_from_form(&form(&[("rfdetr", "on"), ("gpu", "")])).unwrap();
    assert_eq!(g.gpu, None);
    let m = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "x"),
        ("gpu", "cuda:1"),
    ]))
    .unwrap();
    assert_eq!(m.gpu, None);
    let e = autolabel_from_form(&form(&[("rfdetr", "on"), ("gpu", "second")])).unwrap_err();
    assert!(e.to_string().contains("is not cuda:N"), "{e:#}");
    assert!(autolabel_from_form(&form(&[("frames", "colour=red")])).is_err());
    assert!(autolabel_from_form(&form(&[("gdino", "off"), ("vlm", "off")])).is_err());
}

#[test]
fn autolabel_night_options_parse() {
    use crate::training::autolabel::night;
    // Without the card's run options: the request's defaults (the enhanced copy on, every
    // unreviewed frame of a missing-labels run in), MegaDetector off.
    let r = autolabel_from_form(&form(&[("rfdetr", "on"), ("siglip", "on")])).unwrap();
    assert_eq!(r.night_enhance, Some(night::DEFAULT_NIGHT_ENHANCE));
    assert!(r.missing_unreviewed && !r.mdv6);
    // The card: unticked = off.
    let r = autolabel_from_form(&form(&[("rfdetr", "on"), ("run_options", "1")])).unwrap();
    assert_eq!(r.night_enhance, None);
    assert!(!r.missing_unreviewed);
    let r = autolabel_from_form(&form(&[
        ("rfdetr", "on"),
        ("siglip", "on"),
        ("run_options", "1"),
        ("night_enhance", "on"),
        ("missing_unreviewed", "on"),
        ("mdv6", "on"),
        ("mdv6_threshold", "0.35"),
    ]))
    .unwrap();
    assert_eq!(r.night_enhance, Some(night::DEFAULT_NIGHT_ENHANCE));
    assert!(r.missing_unreviewed && r.mdv6);
    assert!((r.mdv6_threshold - 0.35).abs() < 1e-6);
    // The threshold field counts only with MegaDetector ticked; MegaDetector needs SigLIP 2.
    let r = autolabel_from_form(&form(&[("rfdetr", "on"), ("mdv6_threshold", "0.9")])).unwrap();
    assert!((r.mdv6_threshold - night::MDV6_THRESHOLD).abs() < 1e-6);
    let e = autolabel_from_form(&form(&[("rfdetr", "on"), ("mdv6", "on")])).unwrap_err();
    assert!(e.to_string().contains("SigLIP 2"), "{e:#}");
    // A run with a model ignores it.
    let m = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "x"),
        ("mdv6", "on"),
    ]))
    .unwrap();
    assert!(!m.mdv6);
}

#[test]
fn autolabel_run_options_parse_ticked_and_unticked() {
    // The Review tab and older forms post no run options: the defaults.
    let r = autolabel_from_form(&form(&[("rfdetr", "on")])).unwrap();
    assert!(r.keep_on_cancel && r.vlm_batch && r.prefetch);
    assert_eq!(
        r.vlm_min_score,
        Some(crate::training::autolabel::SUGGESTED_VLM_MIN_SCORE)
    );
    // The Train tab with every box unticked (absent); the score alone is ignored.
    let r = autolabel_from_form(&form(&[
        ("rfdetr", "on"),
        ("run_options", "1"),
        ("vlm_min_score", "0.3"),
    ]))
    .unwrap();
    assert!(!r.keep_on_cancel && !r.vlm_batch && !r.prefetch);
    assert_eq!(r.vlm_min_score, None);
    // Every box ticked.
    let r = autolabel_from_form(&form(&[
        ("rfdetr", "on"),
        ("run_options", "1"),
        ("keep_on_cancel", "on"),
        ("vlm_batch", "on"),
        ("prefetch", "on"),
        ("vlm_min_on", "on"),
        ("vlm_min_score", "0.25"),
    ]))
    .unwrap();
    assert!(r.keep_on_cancel && r.vlm_batch && r.prefetch);
    assert_eq!(r.vlm_min_score, Some(0.25));
    // Ticked with an empty score: the suggested 0.2; a bad one names the field.
    let r = autolabel_from_form(&form(&[
        ("rfdetr", "on"),
        ("run_options", "1"),
        ("vlm_min_on", "on"),
        ("vlm_min_score", ""),
    ]))
    .unwrap();
    assert_eq!(
        r.vlm_min_score,
        Some(crate::training::autolabel::SUGGESTED_VLM_MIN_SCORE)
    );
    for bad in ["0", "1.5", "low"] {
        let e = autolabel_from_form(&form(&[
            ("rfdetr", "on"),
            ("run_options", "1"),
            ("vlm_min_on", "on"),
            ("vlm_min_score", bad),
        ]))
        .unwrap_err();
        assert!(e.to_string().contains("VLM minimum score"), "{bad}: {e:#}");
    }
    // The keep box is shared by both modes (an unticked one is off in model mode too).
    let m = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "x"),
        ("run_options", "1"),
    ]))
    .unwrap();
    assert!(!m.keep_on_cancel);
}

#[test]
fn the_frame_fields_compose_the_filter() {
    // The structured fields, in their order; empty ones are left out.
    let t = frame_filter_text(&form(&[
        ("status", "reviewed"),
        ("scene", "night"),
        ("camera", ""),
        ("label", "person"),
        ("auto", "none"),
        ("limit", "40"),
        ("again", "1"),
        ("frames", ""),
    ]))
    .unwrap();
    assert_eq!(
        t,
        "status=reviewed,scene=night,label=person,auto=none,limit=40,again=1"
    );
    let r = autolabel_from_form(&form(&[
        ("scene", "ir"),
        ("limit", "7"),
        ("frames", "bucket=empty, import=any"),
    ]))
    .unwrap();
    assert_eq!(r.frames.limit, 7);
    assert_eq!(r.frames.query["scene"], "ir");
    assert_eq!(r.frames.query["bucket"], "empty");
    assert_eq!(r.frames.import(), Some("any"));
    assert_eq!(r.frames.query["status"], "unreviewed");
    assert!(!r.frames.again());
    // A key of the raw text wins over its field (the Review tab sends both `limit`s).
    let t = frame_filter_text(&form(&[
        ("frames", "scene=day,limit=50,again=1"),
        ("limit", "200"),
        ("scene", "night"),
        ("again", "1"),
    ]))
    .unwrap();
    assert_eq!(t, "scene=day,limit=50,again=1");
    // Nothing given: the defaults.
    assert_eq!(frame_filter_text(&form(&[("limit", "")])).unwrap(), "");
    let e = frame_filter_text(&form(&[("camera", "a,b")])).unwrap_err();
    assert!(e.to_string().contains("camera"), "{e}");
    // A class picker's comma list becomes the filter's any-of and reaches the job.
    let t = frame_filter_text(&form(&[("label", "person, car,")])).unwrap();
    assert_eq!(t, "label=person|car");
    let r = autolabel_from_form(&form(&[("label", "person,car"), ("limit", "5")])).unwrap();
    assert_eq!(r.frames.limit, 5, "not split into key=value pairs");
    assert_eq!(
        r.frames.query.get("label").map(String::as_str),
        Some("person|car")
    );
    let want: std::collections::BTreeSet<String> = ["person".to_string(), "car".to_string()].into();
    assert_eq!(r.frames.filters().unwrap().label, want, "any of them");
    assert_eq!(frame_filter_text(&form(&[("label", " , ")])).unwrap(), "");
    assert!(autolabel_from_form(&form(&[("label", "ok,a\u{7}b")])).is_err());
    // A bad value is refused by the filter with its key.
    let e = autolabel_from_form(&form(&[("auto", "maybe")])).unwrap_err();
    assert!(e.to_string().contains("auto"), "{e}");
}

#[test]
fn the_mode_decides_between_labelers_and_a_model() {
    // Labelers: a chosen model in the hidden select is ignored.
    let r = autolabel_from_form(&form(&[
        ("mode", "labelers"),
        ("with_model", "night-x"),
        ("gdino", "tiny"),
        ("rfdetr", "on"),
    ]))
    .unwrap();
    assert_eq!(r.with_model, None);
    assert_eq!(r.frames.query["status"], "unreviewed");
    // Model: the labeler fields are posted too and ignored, as with `with_model` alone.
    let m = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "night-x"),
        ("gdino", "off"),
        ("vlm", "off"),
    ]))
    .unwrap();
    assert_eq!(m.with_model.as_deref(), Some("night-x"));
    assert_eq!(m.frames.query["status"], "unreviewed");
    assert!(m.resources().is_empty());
    let e = autolabel_from_form(&form(&[("mode", "model")])).unwrap_err();
    assert!(e.to_string().contains("choose a trained model"), "{e}");
    assert!(autolabel_from_form(&form(&[("mode", "both")])).is_err());
}

#[tokio::test]
async fn the_forms_answer_with_the_page() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    use axum::http::StatusCode;
    let root = crate::test_dirs::TempDir::new("train-tasks");
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    let mut rgb = Vec::new();
    for i in 0..(32 * 24) {
        let v = u8::try_from(i % 250).unwrap();
        rgb.extend([v, v / 2, 255 - v]);
    }
    let img = crate::image::RgbImage {
        width: 32,
        height: 24,
        rgb,
    };
    std::fs::write(
        root.join("snaps/Gate.20240101_120000.jpg"),
        crate::image::encode_jpeg(&img, 90).unwrap(),
    )
    .unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let (s, page) = get_text(&state, "/train/import").await;
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("Import footage"), "the import card");
    let (s, label) = get_text(&state, "/train/autolabel").await;
    assert_eq!(s, StatusCode::OK);
    assert!(
        label.contains("id=\"autolabel-form\""),
        "the auto-label card"
    );
    assert!(page.contains("meva-sample"));
    assert!(page.contains("/static/browse.js"));
    assert!(page.contains("import-preview"), "the preview line");
    // The preview of the folder: counts, the per-video budget and the summary line.
    std::fs::write(root.join("snaps/Drive.20240101_120000.mp4"), b"v").unwrap();
    let q = crate::server::encode_uri_component(&root.join("snaps").display().to_string());
    let (s, json) = get_text(
        &state,
        &format!("/v1/import/preview?path={q}&max_candidates=300"),
    )
    .await;
    assert_eq!(s, StatusCode::OK, "{json}");
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(
        (v["videos"].as_u64(), v["images"].as_u64()),
        (Some(1), Some(1))
    );
    assert_eq!(v["cameras"][0]["camera"], "drive");
    assert_eq!(v["per_video"], 300);
    assert!(
        v["summary"]
            .as_str()
            .unwrap()
            .starts_with("1 video from 1 camera, 1 image ("),
        "{v}"
    );
    // The video is in the folder the form saves the frames to: the import would skip it.
    let other = root.join("other");
    let rel = "day/drive/2024-01-01/20240101T120000000Z_imp-ab12-00000.jpg";
    std::fs::create_dir_all(other.join(rel).parent().unwrap()).unwrap();
    std::fs::write(other.join(rel), b"x").unwrap();
    std::fs::write(other.join(rel).with_extension("json"), b"{}").unwrap();
    let print = crate::training::import::repeats::print_of(
        &root.join("snaps/Drive.20240101_120000.mp4"),
        &|| false,
    );
    let line = serde_json::json!({"id": "20261220-120000-ab12", "created": "2026-12-20T12:00:00Z",
        "source": "clip.mp4", "kind": "path", "license": "l", "frames": 1, "cameras": ["drive"],
        "scenes": {"day": 1},
        "videos": [{"name": "clip.mp4", "camera": "drive", "print": print, "frames": [rel]}]});
    std::fs::write(other.join("imports.jsonl"), format!("{line}\n")).unwrap();
    let out = crate::server::encode_uri_component(&other.display().to_string());
    for (query, copies) in [(String::new(), 0), (format!("&out_dir={out}"), 1)] {
        let (_, json) = get_text(&state, &format!("/v1/import/preview?path={q}{query}")).await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(
            (v["copies"].as_u64(), v["videos"].as_u64()),
            (Some(copies), Some(1 - copies)),
            "{v}"
        );
    }
    std::fs::remove_file(root.join("snaps/Drive.20240101_120000.mp4")).unwrap();
    // Outside the browsable folders, no path, a bad number: refused with a message.
    let (s, json) = get_text(&state, "/v1/import/preview?path=%2Fetc").await;
    assert_eq!(s, StatusCode::OK, "{json}");
    assert!(json.contains("\"success\":false"), "{json}");
    let (s, json) = get_text(&state, "/v1/import/preview").await;
    assert_eq!(s, StatusCode::OK);
    assert!(json.contains("give a file or folder path"), "{json}");
    // A cross-site GET is refused before anything is walked; same-origin passes.
    for (site, want) in [
        ("cross-site", StatusCode::FORBIDDEN),
        ("same-origin", StatusCode::OK),
        ("none", StatusCode::OK),
    ] {
        let req = axum::http::Request::get(format!("/v1/import/preview?path={q}"))
            .header("sec-fetch-site", site)
            .body(axum::body::Body::empty())
            .unwrap();
        let (s, _, b) = call(&state, req).await;
        assert_eq!(s, want, "{site}: {}", String::from_utf8_lossy(&b));
    }
    let (s, json) = get_text(
        &state,
        &format!("/v1/import/preview?path={q}&max_candidates=x"),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(json.contains("\"success\":false"), "{json}");
    // A denylisted URL is refused with the reason.
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/import/start",
            "source=url&url=http%3A%2F%2Fwww.insecam.org%2Fen%2F&license=x&confirm_license=on",
            true,
        ),
    )
    .await;
    let html = String::from_utf8(b).unwrap();
    assert!(
        html.contains("Not imported") && html.contains("unsecured"),
        "{html}"
    );
    // A path outside the browsable folders is refused.
    let (_, _, b) = call(
        &state,
        post_form(
            "/train/import/start",
            "source=path&path=%2Fetc&confirm_license=on&select=dhash",
            true,
        ),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("Not imported"));
    // An image folder with the dHash selection imports without a GPU.
    let body = format!(
        "source=path&path={}&confirm_license=on&select=dhash&frames=5",
        crate::server::encode_uri_component(&root.join("snaps").display().to_string())
    );
    let (_, _, b) = call(&state, post_form("/train/import/start", &body, true)).await;
    let html = String::from_utf8(b).unwrap();
    assert!(html.contains("Queued: import of snaps"), "{html}");
    // Wait for it (the queue is the process's), then the frame is in the dataset.
    let mut done = false;
    for _ in 0..200 {
        let (_, json) = get_text(&state, "/v1/train").await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        let mine = v["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| {
                t["title"]
                    .as_str()
                    .is_some_and(|x| x.contains("import of snaps"))
            })
            .cloned();
        if let Some(t) = mine
            && t["state"] != "queued"
            && t["state"] != "running"
        {
            assert_eq!(t["state"], "done", "{t}");
            done = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(done, "the import finished");
    let s = crate::collect::Summary::scan(&root.join("dataset"));
    assert_eq!(s.frames, 1);
}

#[tokio::test]
async fn the_models_route_lists_config_local_and_catalog_models() {
    use crate::server::test_util::{get_text, test_state_with};
    let root = crate::test_dirs::TempDir::new("al-models");
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/mine.onnx"), b"x").unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let (s, json) = get_text(&state, "/v1/autolabel/models").await;
    assert_eq!(s, StatusCode::OK, "{json}");
    let v: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(v["default_threshold"], serde_json::json!(0.3));
    let models = v["models"].as_array().unwrap();
    assert_eq!(models[0]["source"], "config", "{v}");
    assert!(
        models
            .iter()
            .any(|m| m["id"] == "local:mine.onnx" && m["source"] == "local"),
        "{v}"
    );
    let rf = models
        .iter()
        .find(|m| m["id"] == "resource:model:rfdetr-base")
        .unwrap();
    for k in [
        "name",
        "installed",
        "in_config",
        "enabled",
        "family",
        "classes",
        "coco",
        "size_bytes",
        "needs_export",
        "large",
        "license",
        "note",
        "device",
    ] {
        assert!(rf.get(k).is_some(), "{k}: {rf}");
    }
    let devices = v["devices"].as_array().unwrap();
    assert_eq!(devices[0]["value"], "auto");
    assert!(
        devices[0]["label"].as_str().unwrap().starts_with("auto ("),
        "{v}"
    );
}

#[tokio::test]
async fn the_server_writer_adds_disabled_entries_through_save_config() {
    use crate::server::test_util::test_state_with;
    let root = crate::test_dirs::TempDir::new("al-writer");
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/mine.onnx"), b"x").unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let st = state.clone();
    let (cfg, msg) = blocking(move || {
        let w = ServerConfigWriter { shared: st.into() };
        let c = w.update(&mut |_| Ok(())).unwrap().0;
        let plan = al_models::resolve(&c, "local:mine.onnx", None).unwrap();
        let mut msg = String::new();
        let out = w
            .update(&mut |c| {
                msg = al_models::add_disabled(c, &plan)?;
                Ok(())
            })
            .unwrap();
        (out.0, format!("{msg} {}", out.1))
    })
    .await;
    assert!(msg.contains("disabled") && msg.contains("Saved"), "{msg}");
    let m = cfg
        .models
        .iter()
        .find(|m| m.effective_name() == "mine")
        .unwrap();
    assert!(!m.enabled);
    // In the live config and on disk.
    assert!(
        state
            .config_read()
            .models
            .iter()
            .any(|m| m.effective_name() == "mine")
    );
    let disk = Config::load(&state.config_path).unwrap();
    assert!(
        disk.models
            .iter()
            .any(|m| m.effective_name() == "mine" && !m.enabled)
    );
}

#[test]
fn device_choices_are_auto_then_the_runnable_options() {
    use crate::backend::select::{RuntimeProbe, select};
    let hw = crate::backend::detect::HardwareInfo::new("linux", "x86_64", vec![]);
    let probe = RuntimeProbe::openvino_only(&["CPU".to_string()]);
    let sel = select(&hw, &probe, true);
    let c = device_choices(&sel);
    assert_eq!(c[0].value, "auto");
    assert_eq!(c[0].label, "auto (openvino:cpu)");
    assert!(c.iter().any(|d| d.value == "openvino:cpu"), "{c:?}");
    assert!(
        c.iter().skip(1).all(|d| sel
            .options
            .iter()
            .any(|o| o.runnable && o.spec.to_string() == d.value)),
        "{c:?}"
    );
}

#[tokio::test]
async fn the_autolabel_form_answers_json_when_asked() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    use crate::server::test_util::{call, test_state_with};
    use axum::body::Body;
    use axum::http::Request;
    let root = crate::test_dirs::TempDir::new("train-al");
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let post = |body: &str, accept: &str| {
        Request::post("/train/autolabel/start")
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .header(header::ACCEPT, accept)
            .body(Body::from(body.to_string()))
            .unwrap()
    };
    // A bad filter: 400 with the reason.
    let (s, _, b) = call(&state, post("frames=colour%3Dred", "application/json")).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["success"], false);
    assert!(
        v["message"]
            .as_str()
            .unwrap()
            .contains("unknown frame filter 'colour'"),
        "{v}"
    );
    // A re-label with a configured model needs no GPU: queued, with the task id.
    let (s, _, b) = call(
        &state,
        post(
            "with_model=ipcam-general&frames=limit%3D5",
            "application/json, text/plain, */*",
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(v["success"], true, "{v}");
    assert!(
        v["message"].as_str().unwrap().starts_with("Queued: "),
        "{v}"
    );
    let id = v["id"].as_str().unwrap().to_string();
    assert!(!id.is_empty());
    let (_, json) = crate::server::test_util::get_text(&state, "/v1/train").await;
    let t: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(
        t["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|x| x["id"] == id.as_str()),
        "{t}"
    );
    // A browser form post still gets the page.
    let (s, _, b) = call(&state, post("frames=colour%3Dred", "text/html")).await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8(b).unwrap().contains("Not queued"));
    // The queue is the process's: the job must not run on in a folder that is gone.
    let svc = crate::server::train::runs::started_queue().unwrap();
    svc.cancel(&id);
    let ended = svc.wait_task(&id, std::time::Duration::from_secs(60));
    assert!(!ended.unwrap().state.is_busy());
}
#[test]
fn the_form_takes_sam3_in_the_gdino_seat() {
    let r = autolabel_from_form(&form(&[("gdino", "sam3"), ("rfdetr", "on")])).unwrap();
    assert!(r.sam3);
    assert_eq!(r.gdino, None);
    // Enough on its own.
    let r = autolabel_from_form(&form(&[("gdino", "sam3"), ("vlm", "off")])).unwrap();
    assert!(r.sam3 && !r.rfdetr);
    let r = autolabel_from_form(&form(&[("gdino", "tiny"), ("rfdetr", "on")])).unwrap();
    assert!(!r.sam3);
    assert_eq!(r.gdino, Some(GdinoSize::Tiny));
    // A model run ignores the labelers' select, as it does their other fields.
    let r = autolabel_from_form(&form(&[
        ("mode", "model"),
        ("with_model", "x"),
        ("gdino", "sam3"),
    ]))
    .unwrap();
    assert!(!r.sam3);
    assert_eq!(r.with_model.as_deref(), Some("x"));
    // Through an import's `al.` fields.
    let f = form(&[
        ("autolabel", "on"),
        ("al.mode", "labelers"),
        ("al.gdino", "sam3"),
        ("al.rfdetr", "on"),
    ]);
    let r = autolabel_from_form(&chained_autolabel_fields(&f)).unwrap();
    assert!(r.sam3 && r.rfdetr);
    assert_eq!(r.gdino, None);
}

#[test]
fn the_form_takes_the_sam3_threshold_only_for_sam3() {
    use crate::training::autolabel::SAM3_THRESHOLD;
    let near = |a: f32, b: f32| (a - b).abs() < f32::EPSILON;
    let sam3 = |t: &str| {
        autolabel_from_form(&form(&[
            ("gdino", "sam3"),
            ("rfdetr", "on"),
            ("sam3_threshold", t),
        ]))
    };
    assert!(near(sam3("0.45").unwrap().sam3_threshold, 0.45));
    assert!(
        near(sam3("").unwrap().sam3_threshold, SAM3_THRESHOLD),
        "empty"
    );
    let r = autolabel_from_form(&form(&[("gdino", "sam3"), ("rfdetr", "on")])).unwrap();
    assert!(near(r.sam3_threshold, SAM3_THRESHOLD), "not posted");
    // Out of range: `validate` refuses it; not a number: the field is named.
    for bad in ["0", "1.5", "-1", "NaN"] {
        let e = sam3(bad).unwrap_err().to_string();
        assert!(e.contains("sam3 threshold"), "{bad}: {e}");
    }
    let e = sam3("high").unwrap_err().to_string();
    assert!(e.contains("SAM 3 threshold"), "{e}");
    // Any other labeler, and a model run, ignore it, so a stale field refuses nothing.
    let other = [
        vec![("gdino", "tiny"), ("rfdetr", "on")],
        vec![("mode", "model"), ("with_model", "x"), ("gdino", "sam3")],
    ];
    for mut fields in other {
        fields.push(("sam3_threshold", "9"));
        let r = autolabel_from_form(&form(&fields)).unwrap();
        assert!(near(r.sam3_threshold, SAM3_THRESHOLD), "{fields:?}");
    }
    // Through an import's `al.` fields, a bad value too: the import is planned on it.
    let chained = |t: &str| {
        let f = form(&[
            ("autolabel", "on"),
            ("al.mode", "labelers"),
            ("al.gdino", "sam3"),
            ("al.rfdetr", "on"),
            ("al.sam3_threshold", t),
        ]);
        autolabel_from_form(&chained_autolabel_fields(&f))
    };
    assert!(near(chained("0.45").unwrap().sam3_threshold, 0.45));
    assert!(chained("1.5").is_err());
}

#[test]
fn chained_fields_and_follow_ups_parse() {
    let f = form(&[
        ("al.mode", "model"),
        ("al.with_model", "x"),
        ("al.status", "reviewed"),
        ("al.limit", "5"),
        ("al.frames", "import=other"),
        ("al.again", "1"),
        ("al.missing_only", "on"),
        ("al.classes", "person"),
        ("frames", "40"),
    ]);
    let al = chained_autolabel_fields(&f);
    assert_eq!(
        al,
        form(&[
            ("mode", "model"),
            ("with_model", "x"),
            ("classes", "person")
        ]),
        "the frame fields are dropped, the import's own fields are not the run's"
    );
    let d = std::path::Path::new("/data/out");
    assert!(
        finish_from_form(&form(&[]), true, None, d)
            .unwrap()
            .is_none()
    );
    let fin = finish_from_form(
        &form(&[
            ("after_reject", "on"),
            ("after_accept", "on"),
            ("after_review_folder", "on"),
        ]),
        true,
        Some(d),
        d,
    )
    .unwrap()
    .unwrap();
    assert_eq!(fin.reject_below, Some(0.3), "the default score");
    assert!(fin.accept_auto);
    assert_eq!(fin.review_folder.as_deref(), Some(d));
    let fin = finish_from_form(
        &form(&[("after_reject", "on"), ("after_reject_score", "0.45")]),
        true,
        None,
        d,
    )
    .unwrap()
    .unwrap();
    assert_eq!(fin.reject_below, Some(0.45));
    // The score alone (box unticked) is no step.
    assert!(
        finish_from_form(&form(&[("after_reject_score", "0.5")]), false, None, d)
            .unwrap()
            .is_none()
    );
    // The folder switch alone, without auto-label.
    let fin = finish_from_form(&form(&[("after_review_folder", "on")]), false, Some(d), d)
        .unwrap()
        .unwrap();
    assert_eq!((fin.reject_below, fin.accept_auto), (None, false));
    for (f, chained, out, want) in [
        (
            form(&[("after_reject", "on")]),
            false,
            None,
            "needs Auto-label after import",
        ),
        (
            form(&[("after_accept", "on")]),
            false,
            None,
            "needs Auto-label after import",
        ),
        (
            form(&[("after_reject", "on"), ("after_reject_score", "0")]),
            true,
            None,
            "reject auto boxes scoring below: must be between 0.01 and 1",
        ),
        (
            form(&[("after_reject", "on"), ("after_reject_score", "1.5")]),
            true,
            None,
            "reject auto boxes scoring below",
        ),
        (
            form(&[("after_reject", "on"), ("after_reject_score", "low")]),
            true,
            None,
            "reject auto boxes scoring below: 'low' is not a number",
        ),
        (
            form(&[("after_review_folder", "on")]),
            true,
            None,
            "Save frames to",
        ),
    ] {
        let e = finish_from_form(&f, chained, out, d)
            .unwrap_err()
            .to_string();
        assert!(e.contains(want), "{f:?}: {e}");
    }
}

#[test]
fn a_job_after_an_import_says_so() {
    let rec = |id: &str, kind, state, after: Option<&str>| TaskRecord {
        id: id.into(),
        kind,
        title: String::new(),
        created: String::new(),
        state,
        stage: None,
        step: 0,
        steps: 1,
        percent: 0,
        detail: String::new(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: after.map(str::to_string),
        uses: Vec::new(),
    };
    let tasks = vec![
        rec("imp", TaskKind::Import, RunState::Running, None),
        rec("al", TaskKind::Autolabel, RunState::Queued, Some("imp")),
        rec("al2", TaskKind::Autolabel, RunState::Queued, Some("al")),
        rec("al3", TaskKind::Autolabel, RunState::Queued, Some("gone")),
        rec("al4", TaskKind::Autolabel, RunState::Done, Some("imp")),
    ];
    let by = |id: &str| task_row(tasks.iter().find(|t| t.id == id).unwrap(), &tasks).describe;
    assert_eq!(by("al"), "queued (after import imp)");
    assert_eq!(by("al2"), "queued (after al)");
    assert_eq!(by("al3"), "queued (after gone)");
    assert!(by("al4").starts_with("done"), "{}", by("al4"));
}

/// *Save frames to* takes no folder inside the data root's protected folders, also through a
/// link; the folder holding the data root passes (a later step refuses these posts, so
/// nothing is queued).
#[tokio::test]
async fn import_into_a_protected_folder_is_refused() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    use crate::server::test_util::{call, post_form, test_state_with};
    let outer = crate::test_dirs::TempDir::new("import-protected");
    let root = outer.join("data");
    for d in ["clips", "tools/x", "openvino"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    std::fs::write(root.join("clips/Gate.20240101_120000.jpg"), b"x").unwrap();
    crate::test_dirs::link_dir(&root.join("tools"), &root.join("link"));
    crate::server::pick::record_pick(&outer.display().to_string());
    let r = root.clone();
    let state = test_state_with(move |c| c.download_dir = Some(r));
    let post = |out: PathBuf| {
        let state = state.clone();
        let enc =
            |p: &std::path::Path| crate::server::encode_uri_component(&p.display().to_string());
        let body = format!(
            "source=path&path={}&out_dir={}&confirm_license=on&select=dhash&frames=5\
                 &after_reject=on",
            enc(&root.join("clips")),
            enc(&out)
        );
        async move {
            let (_, _, b) = call(&state, post_form("/train/import/start", &body, true)).await;
            String::from_utf8(b).unwrap()
        }
    };
    for bad in ["tools", "tools/x", "openvino", "link", "link/x"] {
        let html = post(root.join(bad)).await;
        assert!(
            html.contains("Not imported: save frames to: ")
                && html.contains("the programs it runs"),
            "{bad}: {html}"
        );
    }
    let html = post(outer.to_path_buf()).await;
    assert!(html.contains("needs Auto-label after import"), "{html}");
}

#[tokio::test]
async fn an_import_can_queue_an_auto_label_of_its_frames() {
    let _queue = crate::server::train::runs::QUEUE_TEST_LOCK.lock().await;
    use crate::server::test_util::{call, get_text, post_form, test_state_with};
    let root = crate::test_dirs::TempDir::new("train-chain");
    std::fs::create_dir_all(root.join("chainsnaps")).unwrap();
    let img = crate::image::RgbImage {
        width: 32,
        height: 24,
        rgb: vec![90; 32 * 24 * 3],
    };
    std::fs::write(
        root.join("chainsnaps/Gate.20240101_120000.jpg"),
        crate::image::encode_jpeg(&img, 90).unwrap(),
    )
    .unwrap();
    let r2 = root.to_path_buf();
    let state = test_state_with(move |c| c.download_dir = Some(r2));
    let (_, page) = get_text(&state, "/train/import").await;
    assert!(page.contains("import-autolabel"), "the import card's box");
    assert!(page.contains("import-after"), "its follow-up options");
    let tasks = |state: Arc<crate::server::AppState>| async move {
        let (_, json) = get_text(&state, "/v1/train").await;
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        v["tasks"].as_array().unwrap().clone()
    };
    let post = |state: Arc<crate::server::AppState>, body: String| async move {
        let (_, _, b) = call(&state, post_form("/train/import/start", &body, true)).await;
        String::from_utf8(b).unwrap()
    };
    let src = format!(
        "source=path&path={}&confirm_license=on&select=dhash&frames=5",
        crate::server::encode_uri_component(&root.join("chainsnaps").display().to_string())
    );

    // Bad auto-label settings, a follow-up without its option: nothing is queued.
    let before = tasks(state.clone()).await.len();
    for (extra, want) in [
        (
            "&autolabel=on&al.mode=labelers&al.gdino=off&al.vlm=off",
            "Not imported: auto-label",
        ),
        ("&autolabel=on&al.mode=model", "Not imported: auto-label"),
        ("&after_review_folder=on", "Save frames to"),
        ("&after_reject=on", "needs Auto-label after import"),
        (
            "&autolabel=on&al.mode=model&al.with_model=ipcam-general&after_reject=on\
                 &after_reject_score=2",
            "reject auto boxes scoring below",
        ),
    ] {
        let html = post(state.clone(), format!("{src}{extra}")).await;
        assert!(
            html.contains("Not imported") && html.contains(want),
            "{extra}: {html}"
        );
    }
    assert_eq!(tasks(state.clone()).await.len(), before, "nothing queued");

    // A model run needs no GPU: the import, then the auto-label of its frames.
    let html = post(
        state.clone(),
        format!(
            "{src}&autolabel=on&al.mode=model&al.with_model=ipcam-general&al.status=reviewed\
                 &al.limit=7&al.run_options=1&after_reject=on"
        ),
    )
    .await;
    assert!(
        html.contains("Queued: import of chainsnaps") && html.contains(", then label with"),
        "{html}"
    );
    let all = tasks(state.clone()).await;
    let imp = all
        .iter()
        .find(|t| {
            t["kind"] == "import"
                && t["title"]
                    .as_str()
                    .is_some_and(|x| x.contains("import of chainsnaps"))
        })
        .unwrap()
        .clone();
    let imp_id = imp["id"].as_str().unwrap().to_string();
    let al = all
        .iter()
        .find(|t| t["after"] == imp_id.as_str())
        .unwrap()
        .clone();
    let al_id = al["id"].as_str().unwrap().to_string();
    assert_eq!(al["kind"], "autolabel");
    assert!(
        al["title"]
            .as_str()
            .unwrap()
            .contains(&format!("import {imp_id}")),
        "{al}"
    );
    // Cancel the chain (the import's cancel takes the auto-label with it while it waits);
    // the model run itself is not this test's business.
    for id in [&imp_id, &al_id] {
        let _ = call(
            &state,
            post_form("/train/jobs/cancel", &format!("id={id}"), true),
        )
        .await;
    }
    let mut settled = false;
    for _ in 0..400 {
        let all = tasks(state.clone()).await;
        let busy = all.iter().any(|t| {
            (t["id"] == imp_id.as_str() || t["id"] == al_id.as_str())
                && ["queued", "running", "paused"].contains(&t["state"].as_str().unwrap_or(""))
        });
        if !busy {
            settled = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    assert!(settled, "the chain ended");
}
