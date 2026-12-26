//! Tests of the auto-label request ([`super`]): its options and older saved ones, the frame
//! filters, the classes, SAM 3 in the seat of MM-Grounding-DINO, and the frames a model trained on.
//! The job and its parts have theirs beside them.

use super::*;

use std::path::Path;

struct Tmp(std::path::PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("bop-autolabel-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

#[test]
fn frame_filters_parse_with_defaults() {
    let f = FrameFilter::parse("", "unreviewed").unwrap();
    assert_eq!(f, FrameFilter::default());
    let f = FrameFilter::parse("scene=ir, bucket=empty,limit=20,import=any", "any").unwrap();
    assert_eq!(f.limit, 20);
    assert_eq!(f.import(), Some("any"));
    assert_eq!(f.query["status"], "any");
    let q = f.filters().unwrap();
    assert_eq!(q.scene.as_deref(), Some("ir"));
    assert!(f.accepts_source(Some("import:x")) && !f.accepts_source(None));
    let one = FrameFilter::parse("import=20261022-1", "unreviewed").unwrap();
    assert!(one.accepts_source(Some("import:20261022-1")));
    assert!(!one.accepts_source(Some("import:other")));
    for bad in ["scene", "scene=dusk", "colour=red", "limit=0", "limit=x"] {
        assert!(FrameFilter::parse(bad, "any").is_err(), "{bad}");
    }
    // The Review tab's time range passes through to the queue's filters (its "Auto-label
    // these frames" link carries it), checked as the queue checks it, in the zone read.
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    let days = FrameFilter::parse("date_from=2026-10-21,date_to=2026-10-22", "any").unwrap();
    let range = days.filters_in(la).unwrap().range;
    // 10-21 00:00 PDT is 07:00Z; 10-23 00:00 PDT is 10-23 07:00Z.
    assert!(range.keeps("2026-10-21T07:00:00.000Z") && range.keeps("2026-10-23T06:59:59.999Z"));
    assert!(!range.keeps("2026-10-21T06:59:59.999Z") && !range.keeps("2026-10-23T07:00:00Z"));
    let hours = FrameFilter::parse(
        "date_from=2026-10-21, time_from=16:00, date_to=2026-10-21, time_to=18:00",
        "any",
    )
    .unwrap();
    assert_eq!(hours.query["time_from"], "16:00");
    let range = hours.filters_in(la).unwrap().range;
    // 16:00 PDT = 23:00Z; the 18:00 minute is in, 18:01 is not.
    assert!(range.keeps("2026-10-21T23:00:00Z") && range.keeps("2026-10-22T01:00:59.999Z"));
    assert!(!range.keeps("2026-10-21T22:59:59Z") && !range.keeps("2026-10-22T01:01:00Z"));
    for bad in [
        "date_from=21-10-2026",
        "date_to=2026-02-30",
        "date_from=2026-10-22,date_to=2026-10-21",
        "time_from=16:00",
        "date_from=2026-10-21,time_to=18:00",
        "date_from=2026-10-21,time_from=4pm",
        "date_from=2026-10-21,time_from=24:00",
    ] {
        let e = FrameFilter::parse(bad, "any").unwrap_err().to_string();
        assert!(
            e.starts_with("date_") || e.starts_with("time_"),
            "{bad}: {e}"
        );
    }
    let e = FrameFilter::parse("time_from=16:00", "any")
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("time_from: needs date_from"), "{e}");
    // The zone is recorded with a range (a route pins the service's), kept through the
    // stored record and read by `filters`; none without a range, nor in a record from before.
    assert_eq!(FrameFilter::parse("scene=ir", "any").unwrap().zone, None);
    assert!(days.zone.is_some(), "the process's zone when parsed");
    let mut pinned = hours.clone();
    pinned.pin_zone(la);
    assert_eq!(pinned.zone, Some(la));
    let stored: FrameFilter =
        serde_json::from_str(&serde_json::to_string(&pinned).unwrap()).unwrap();
    assert_eq!(stored, pinned);
    assert_eq!(
        stored.filters().unwrap().range,
        hours.filters_in(la).unwrap().range
    );
    let utc = crate::clock::Zone::Utc;
    let mut in_utc = hours.clone();
    in_utc.pin_zone(utc);
    assert_ne!(
        in_utc.filters().unwrap().range,
        stored.filters().unwrap().range,
        "the recorded zone, not the process's"
    );
    let old: FrameFilter = serde_json::from_str(
        r#"{"query": {"date_from": "2026-10-21", "source": "all", "status": "any"}, "limit": 5}"#,
    )
    .unwrap();
    assert_eq!(old.zone, None);
    assert!(old.filters().is_ok(), "read in the configured zone now");
    let mut none = FrameFilter::parse("scene=ir", "any").unwrap();
    none.pin_zone(la);
    assert_eq!(none.zone, None, "nothing to read in a zone");
    assert!(!serde_json::to_string(&none).unwrap().contains("zone"));
    let l = FrameFilter::parse("label=person", "unreviewed").unwrap();
    assert_eq!(l.filters().unwrap().label, ["person".to_string()].into());
    let any = FrameFilter::parse("label=person| car |,status=any", "unreviewed").unwrap();
    assert_eq!(
        any.filters().unwrap().label,
        ["person".to_string(), "car".into()].into()
    );
    assert!(FrameFilter::parse("label=ok|a\u{7}b", "any").is_err());
    assert!(!l.again());
    let a = FrameFilter::parse("auto=none,again=Yes", "unreviewed").unwrap();
    assert!(a.again());
    assert_eq!(a.query["again"], "1");
    assert_eq!(
        a.filters().unwrap().auto,
        Some(crate::collect::labels::queue::AutoFilter::Never)
    );
    for bad in ["again=0", "again=", "auto=maybe"] {
        assert!(FrameFilter::parse(bad, "any").is_err(), "{bad}");
    }
    assert!(f.describe().contains("scene=ir"));
}

#[test]
fn run_options_default_on_validate_and_parse_from_old_requests() {
    let r = AutolabelRequest::new(FrameFilter::default());
    assert!(r.keep_on_cancel && r.vlm_batch && r.prefetch);
    assert_eq!(r.vlm_min_score, Some(SUGGESTED_VLM_MIN_SCORE));
    // A request saved before the options existed (tasks.json) parses with the defaults.
    let mut old = serde_json::to_value(&r).unwrap();
    let obj = old.as_object_mut().unwrap();
    for k in ["keep_on_cancel", "vlm_batch", "vlm_min_score", "prefetch"] {
        assert!(obj.remove(k).is_some(), "{k}");
    }
    let mut back: AutolabelRequest = serde_json::from_value(old).unwrap();
    // Queued before the cutoff was the default: it keeps checking every box.
    assert_eq!(back.vlm_min_score, None);
    back.vlm_min_score = r.vlm_min_score;
    assert_eq!(back, r);
    let mut off = r.clone();
    (off.keep_on_cancel, off.vlm_batch, off.prefetch) = (false, false, false);
    off.vlm_min_score = Some(0.2);
    let back: AutolabelRequest =
        serde_json::from_str(&serde_json::to_string(&off).unwrap()).unwrap();
    assert_eq!(back, off);
    for ok in [0.01, 0.2, 1.0] {
        let mut m = r.clone();
        m.vlm_min_score = Some(ok);
        assert!(m.validate().is_ok(), "{ok}");
    }
    for bad in [0.0, -0.1, 1.01, f32::NAN, f32::INFINITY] {
        let mut m = r.clone();
        m.vlm_min_score = Some(bad);
        let e = m.validate().unwrap_err().to_string();
        assert!(e.contains("VLM minimum score"), "{bad}: {e}");
    }
}

#[test]
fn night_options_validate_and_parse_from_old_requests() {
    use crate::model::enhance::Preprocess;
    let r = AutolabelRequest::new(FrameFilter::default());
    let mut old = serde_json::to_value(&r).unwrap();
    let obj = old.as_object_mut().unwrap();
    for k in [
        "night_enhance",
        "mdv6",
        "mdv6_threshold",
        "missing_unreviewed",
        "missing_unreviewed_limit",
    ] {
        assert!(obj.remove(k).is_some(), "{k}");
    }
    // A request stored without them: the enhancement as a new request, the opt-ins off.
    let back: AutolabelRequest = serde_json::from_value(old).unwrap();
    assert_eq!(back.night_enhance, Some(night::DEFAULT_NIGHT_ENHANCE));
    assert_eq!(back.missing_unreviewed_limit, MISSING_UNREVIEWED_LIMIT);
    // An explicit off stays off.
    let mut off = r.clone();
    off.night_enhance = None;
    let back_off: AutolabelRequest =
        serde_json::from_str(&serde_json::to_string(&off).unwrap()).unwrap();
    assert_eq!(back_off.night_enhance, None);
    let mut cap = r.clone();
    cap.missing_unreviewed_limit = 0;
    assert!(cap.validate().is_err());
    assert!(!back.mdv6 && !back.missing_unreviewed);
    assert!((back.mdv6_threshold - night::MDV6_THRESHOLD).abs() < f32::EPSILON);
    let mut on = r.clone();
    on.mdv6 = true;
    on.night_enhance = Some(Preprocess::Gamma(0.6));
    let back: AutolabelRequest =
        serde_json::from_str(&serde_json::to_string(&on).unwrap()).unwrap();
    assert_eq!(back, on);
    assert!(on.validate().is_ok());
    let md = |x: &AutolabelRequest| {
        x.resources()
            .iter()
            .any(|res| res.model_name() == Some(night::MDV6_MODEL))
    };
    assert!(md(&on) && !md(&r));
    let mut no_siglip = on.clone();
    no_siglip.siglip = false;
    let e = no_siglip.validate().unwrap_err().to_string();
    assert!(e.contains("SigLIP 2"), "{e}");
    let mut model = on.clone();
    model.with_model = Some("yolo".into());
    let e = model.validate().unwrap_err().to_string();
    assert!(e.contains("MegaDetector"), "{e}");
    for bad in [0.0, 1.5, f32::NAN] {
        let mut t = on.clone();
        t.mdv6_threshold = bad;
        assert!(t.validate().is_err(), "{bad}");
    }
    // A run with a model keeps the default enhancement in its request, and ignores it.
    let mut m = r.clone();
    m.with_model = Some("yolo".into());
    assert!(m.validate().is_ok());
    assert_eq!(night::enhancement(&m), None);
}

#[test]
fn missing_only_needs_a_model_and_refuses_a_pre_accept() {
    let mut r = AutolabelRequest::new(FrameFilter::default());
    assert!(!r.missing_only);
    // Saved before the option existed (tasks.json).
    let mut old = serde_json::to_value(&r).unwrap();
    assert!(
        old.as_object_mut()
            .unwrap()
            .remove("missing_only")
            .is_some()
    );
    assert_eq!(serde_json::from_value::<AutolabelRequest>(old).unwrap(), r);
    r.missing_only = true;
    let e = r.validate().unwrap_err().to_string();
    assert!(e.contains("--with-model"), "{e}");
    r.with_model = Some("m".into());
    assert!(r.validate().is_ok());
    r.model_accept_score = Some(0.8);
    let e = r.validate().unwrap_err().to_string();
    assert!(e.contains("--accept-score-model"), "{e}");
}

#[test]
fn train_lines_map_to_frames() {
    assert_eq!(
        trained_frame("./images/s0-day.back.2026-10-25.20261026T003155612Z_2e444695.jpg\n")
            .as_deref(),
        Some("day/back/2026-10-25/20261026T003155612Z_2e444695.jpg")
    );
    assert_eq!(
        trained_frame("./images/s12-ir.a-b_c.2026-01-02.x-1.jpg").as_deref(),
        Some("ir/a-b_c/2026-01-02/x-1.jpg")
    );
    for other in [
        "./images/s0-img_001.jpg",
        "./images/sx-day.back.2026-10-25.a.jpg",
        "./images/s-day.back.2026-10-25.a.jpg",
        "./images/day.back.2026-10-25.a.jpg",
        "./images/s0-day.back.2026-10-25.a",
        "",
    ] {
        assert_eq!(trained_frame(other), None, "{other}");
    }
}

/// `Config` with a model `night` under `root` and its provenance, whose run is `run_id`.
fn trained_setup(root: &Path, run_id: &str) -> (Config, crate::config::ModelConfig) {
    let config = Config {
        download_dir: Some(root.to_path_buf()),
        ..Config::default()
    };
    let entry = crate::config::ModelConfig {
        name: Some("night".into()),
        path: "models/night.onnx".into(),
        ..crate::config::ModelConfig::default()
    };
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    // Only `run_id` is read: a record of another version still works.
    std::fs::write(
        models.join("night.provenance.json"),
        serde_json::json!({"version": 9, "run_id": run_id}).to_string(),
    )
    .unwrap();
    (config, entry)
}

#[test]
fn trained_frames_come_from_the_runs_list_each_once() {
    let t = tmp("trained");
    let (config, entry) = trained_setup(&t.0, "20261031-1");
    let data = crate::training::training_dir(&config)
        .join("20261031-1")
        .join("data");
    std::fs::create_dir_all(&data).unwrap();
    // Repeats from balancing, two sources, a public image.
    std::fs::write(
        data.join("train.txt"),
        "./images/s0-day.back.2026-10-25.a.jpg\n\
             ./images/s0-day.back.2026-10-25.a.jpg\n\
             ./images/s1-ir.gate.2026-10-26.b.jpg\n\
             ./images/s1-ir.gate.2026-10-26.b.jpg\n\
             ./images/s2-coco_0001.jpg\n",
    )
    .unwrap();
    // valid.txt is not read: those frames stay eligible.
    std::fs::write(
        data.join("valid.txt"),
        "./images/s0-day.back.2026-10-25.v.jpg\n",
    )
    .unwrap();
    let mut warnings = Vec::new();
    let got = trained_frames(&config, &entry, &mut warnings).unwrap();
    let want: BTreeSet<String> = [
        "day/back/2026-10-25/a.jpg".to_string(),
        "ir/gate/2026-10-26/b.jpg".to_string(),
    ]
    .into();
    assert_eq!(got, want);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].starts_with("1 of the 5 lines"), "{warnings:?}");
}

/// QA-104: a name the dataset cut (and numbered) still names its frame through the run's
/// `image_sources.json`, for the training and the validation list alike.
#[test]
fn a_cut_image_name_is_its_source_frame_by_the_runs_record() {
    use crate::training::dataset::names;
    let t = tmp("trained-cut");
    let (config, entry) = trained_setup(&t.0, "20261031-2");
    let data = crate::training::training_dir(&config)
        .join("20261031-2")
        .join("data");
    std::fs::create_dir_all(&data).unwrap();
    // A 60-byte camera and stem (both under the dataset's 64): 143 bytes with the prefix.
    let camera = format!("back-yard-{}", "c".repeat(50));
    let long = format!("day.{camera}.2026-10-25.{}.jpg", "x".repeat(60));
    let mut used = std::collections::BTreeSet::new();
    let first = names::image_name(0, &long, &mut used).image;
    let second = names::image_name(0, &long, &mut used).image;
    assert!(second.contains("-2."), "{second}");
    let valid_src = format!("night.{camera}.2026-10-26.{}.jpg", "v".repeat(60));
    let valid_name = names::image_name(1, &valid_src, &mut used).image;
    std::fs::write(
        data.join("train.txt"),
        format!("./images/{first}\n./images/{second}\n"),
    )
    .unwrap();
    std::fs::write(data.join("valid.txt"), format!("./images/{valid_name}\n")).unwrap();
    let other = long.replace("x.jpg", "y.jpg");
    std::fs::write(
        data.join(crate::training::dataset::IMAGE_SOURCES_FILE),
        serde_json::json!({
            first.clone(): format!("/exports/a/images/train/{long}"),
            second.clone(): format!("/exports/b/images/train/{other}"),
            valid_name.clone(): format!("/exports/a/images/train/{valid_src}"),
        })
        .to_string(),
    )
    .unwrap();
    let mut warnings = Vec::new();
    let seen = seen_frames(&config, &entry, &mut warnings).unwrap();
    let stem = |f: &str| {
        crate::collect::labels::export::parse_flat_name(f)
            .unwrap()
            .jpg()
    };
    assert_eq!(
        seen.train,
        [stem(&long), stem(&other)]
            .into_iter()
            .collect::<BTreeSet<_>>()
    );
    assert_eq!(seen.valid, [stem(&valid_src)].into_iter().collect());
    assert!(warnings.is_empty(), "{warnings:?}");
    // Without the record a cut name is read as it is: its stem is cut, so it is not the
    // frame (the old datasets' whole-name cut reads as no frame at all, with a warning).
    std::fs::remove_file(data.join(crate::training::dataset::IMAGE_SOURCES_FILE)).unwrap();
    let seen = seen_frames(&config, &entry, &mut warnings).unwrap();
    assert!(!seen.train.contains(&stem(&long)), "{:?}", seen.train);
}

#[test]
fn no_record_warns_and_a_lost_list_or_a_bad_record_refuses() {
    let t = tmp("trained-gone");
    let (config, entry) = trained_setup(&t.0, "20261031-1");
    // Provenance, no train.txt.
    let mut warnings = Vec::new();
    let e = trained_frames(&config, &entry, &mut warnings)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("20261031-1") && e.contains("train.txt") && e.contains("restore"),
        "{e}"
    );
    assert!(warnings.is_empty());
    // A run id that leaves the training folder, or no run id.
    for bad in [
        serde_json::json!({"run_id": "../../secrets"}).to_string(),
        serde_json::json!({"run_id": ""}).to_string(),
        serde_json::json!({"name": "x"}).to_string(),
        "not json".to_string(),
    ] {
        std::fs::write(t.0.join("models/night.provenance.json"), &bad).unwrap();
        let e = trained_frames(&config, &entry, &mut warnings)
            .unwrap_err()
            .to_string();
        assert!(e.contains("names no training run"), "{bad}: {e}");
    }
    // No record at all.
    std::fs::remove_file(t.0.join("models/night.provenance.json")).unwrap();
    let got = trained_frames(&config, &entry, &mut warnings).unwrap();
    assert!(got.is_empty());
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("no training record"), "{warnings:?}");
}

#[test]
fn run_classes_are_listed_classes_in_list_order() {
    let list: Vec<String> = ["person", "car", "Raccoon"].map(String::from).to_vec();
    assert_eq!(run_classes(&list, None).unwrap(), list);
    assert_eq!(run_classes(&list, Some(&[])).unwrap(), list);
    assert_eq!(run_classes(&list, Some(&[" ".into()])).unwrap(), list);
    let req: Vec<String> = ["raccoon", " CAR ", "car"].map(String::from).to_vec();
    assert_eq!(run_classes(&list, Some(&req)).unwrap(), ["car", "Raccoon"]);
    let e = run_classes(&list, Some(&["dog".into(), "car".into()]))
        .unwrap_err()
        .to_string();
    assert!(e.contains("dog") && e.contains("collect.classes"), "{e}");
    assert!(run_classes(&[], None).is_err());
}

#[test]
fn runs_leave_out_hidden_classes() {
    let list: Vec<String> = ["person", "car", "Raccoon"].map(String::from).to_vec();
    let hidden = vec!["raccoon".to_string()];
    assert_eq!(
        without_hidden(list.clone(), &hidden).unwrap(),
        ["person", "car"]
    );
    assert_eq!(without_hidden(list.clone(), &[]).unwrap(), list);
    let e = without_hidden(vec!["Raccoon".into()], &hidden)
        .unwrap_err()
        .to_string();
    assert!(e.contains("Raccoon") && e.contains("hidden_classes"), "{e}");
}

#[test]
fn synonyms_categories_and_resources() {
    let classes = vec!["person".to_string(), "raccoon".into(), "package".into()];
    let over: BTreeMap<String, Vec<String>> = [(
        "raccoon".to_string(),
        vec!["raccoon".to_string(), "trash panda".into()],
    )]
    .into();
    let s = synonyms(&classes, &over);
    assert_eq!(s["person"], ["person", "pedestrian"]);
    assert_eq!(s["raccoon"], ["raccoon", "trash panda"]);
    assert_eq!(s["package"], ["package"]);
    assert_eq!(Category::of("Person"), Category::Person);
    assert_eq!(Category::of("truck"), Category::Vehicle);
    assert_eq!(Category::of("opossum"), Category::Animal);
    assert_eq!(Category::of("package"), Category::Object);
    let r = AutolabelRequest::new(FrameFilter::default());
    let ids: Vec<&str> = r.resources().iter().map(|r| r.id).collect();
    assert_eq!(
        ids,
        [
            "autolabel:mm-gdino-tiny",
            "train-base:rfdetr-large",
            "autolabel:qwen3-vl-2b",
            "autolabel:siglip2-base"
        ]
    );
    let mut m = r.clone();
    m.with_model = Some("x".into());
    assert!(m.resources().is_empty());
    let mut none = r;
    none.gdino = None;
    none.rfdetr = false;
    assert!(none.validate().is_err());
    assert_eq!(GdinoSize::parse("Swin-B"), Some(GdinoSize::Base));
    assert_eq!(VlmSize::parse("8b"), Some(VlmSize::Qwen8b));
}

#[test]
fn requests_saved_before_sam3_still_parse() {
    // The fields a request had before SAM 3.
    let old = serde_json::json!({
        "frames": FrameFilter::default(), "gdino": "tiny", "rfdetr": true, "vlm": "qwen3-vl-2b",
        "siglip": true, "threshold": 0.3, "gdino_threshold": 0.2, "rfdetr_threshold": 0.3,
        "accept_score": 0.6,
    });
    let r: AutolabelRequest = serde_json::from_value(old).unwrap();
    assert!(!r.sam3);
    assert_eq!(r.gdino, Some(GdinoSize::Tiny));
    assert!(
        (r.sam3_threshold - 0.3).abs() < f32::EPSILON,
        "not serde's 0.0"
    );
    r.validate().unwrap();
}

#[test]
fn sam3_takes_the_gdino_seat_and_only_that() {
    let sam3 = || {
        let mut r = AutolabelRequest::new(FrameFilter::default());
        r.gdino = None;
        r.sam3 = true;
        r
    };
    sam3().validate().unwrap();
    // Enough on its own.
    let mut alone = sam3();
    alone.rfdetr = false;
    alone.validate().unwrap();
    let ids: Vec<&str> = sam3().resources().iter().map(|r| r.id).collect();
    assert_eq!(
        ids,
        [
            res_catalog::SAM3_ID,
            "train-base:rfdetr-large",
            "autolabel:qwen3-vl-2b",
            "autolabel:siglip2-base"
        ]
    );
    let ids: Vec<&'static str> = AutolabelRequest::new(FrameFilter::default())
        .resources()
        .iter()
        .map(|r| r.id)
        .collect();
    assert!(!ids.contains(&res_catalog::SAM3_ID), "{ids:?}");

    let mut both = sam3();
    both.gdino = Some(GdinoSize::Tiny);
    let e = both.validate().unwrap_err().to_string();
    assert!(e.contains("choose one"), "{e}");

    let mut model = sam3();
    model.with_model = Some("x".into());
    let e = model.validate().unwrap_err().to_string();
    assert!(e.contains("--sam3") && e.contains("--with-model"), "{e}");
    assert!(model.resources().is_empty());

    for bad in [0.0, 1.5, f32::NAN] {
        let mut t = sam3();
        t.sam3_threshold = bad;
        let e = t.validate().unwrap_err().to_string();
        assert!(e.contains("sam3 threshold"), "{e}");
    }
}

#[test]
fn sam3_with_no_way_to_get_it_names_the_login() {
    let login = ShownCommand {
        command: "bop --config c.json hf-login".into(),
        note: "Run it in PowerShell.".into(),
    };
    let found =
        Lookup::Found(hf_token::HfToken::new("hf_x", hf_token::TokenSource::Saved).unwrap());
    // Files on disk are adopted, a token is worth a try.
    assert_eq!(sam3_problem(true, &Lookup::Missing, &login), None);
    assert_eq!(sam3_problem(false, &found, &login), None);

    let e = sam3_problem(false, &Lookup::Missing, &login).unwrap();
    for want in [
        "No Hugging Face token",
        "https://huggingface.co/facebook/sam3",
        "SAM License",
        "bop --config c.json hf-login",
        "Run it in PowerShell.",
        "--allow-large",
    ] {
        assert!(e.contains(want), "{want}: {e}");
    }
    // A login that exists but cannot be read says that instead.
    let unreadable = Lookup::Unreadable {
        source: hf_token::TokenSource::Saved,
        path: Some(Path::new("t").to_path_buf()),
        reason: "access denied".into(),
    };
    let e = sam3_problem(false, &unreadable, &login).unwrap();
    assert!(
        e.contains("access denied") && !e.contains("No Hugging Face"),
        "{e}"
    );
    assert!(e.contains("hf-login"), "{e}");
}
