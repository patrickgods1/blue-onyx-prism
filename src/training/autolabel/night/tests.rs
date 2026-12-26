//! Tests of the night extras ([`super`]): what the frames' marker says, MegaDetector's weights, and
//! that `scripts/autolabel.py` enhances a frame exactly like the service.

use super::*;
use crate::image::RgbImage;
use crate::model::enhance;

#[test]
fn the_marker_names_the_night_extras_on_night_frames_only() {
    let mut r = AutolabelRequest::new(super::super::FrameFilter::default());
    let base = "mm-gdino-tiny + rfdetr-large";
    assert_eq!(
        r.night_enhance,
        Some(DEFAULT_NIGHT_ENHANCE),
        "on by default"
    );
    assert!(!r.mdv6, "MegaDetector is opt-in");
    assert_eq!(frame_labeler(base, &r, "day"), base);
    assert_eq!(
        frame_labeler(base, &r, "ir"),
        "mm-gdino-tiny + rfdetr-large + night-clahe"
    );
    r.mdv6 = true;
    r.night_enhance = Some(Preprocess::Gamma(0.6));
    assert_eq!(
        frame_labeler(base, &r, "night"),
        "mm-gdino-tiny + rfdetr-large + mdv6-yolov9-c + night-gamma:0.6"
    );
    r.night_enhance = Some(Preprocess::None);
    assert_eq!(
        frame_labeler(base, &r, "night"),
        "mm-gdino-tiny + rfdetr-large + mdv6-yolov9-c"
    );
    r.night_enhance = None;
    r.mdv6 = false;
    assert_eq!(frame_labeler(base, &r, "night"), base);
    // A run with a model has its own marker and no extras.
    let mut m = AutolabelRequest::new(super::super::FrameFilter::default());
    m.with_model = Some("yolo".into());
    assert_eq!(enhancement(&m), None);
    assert_eq!(
        frame_labeler("model:yolo@auto", &m, "ir"),
        "model:yolo@auto"
    );
}

#[test]
fn the_written_marker_follows_what_the_script_did() {
    let mut r = AutolabelRequest::new(super::super::FrameFilter::default());
    r.mdv6 = true;
    let base = "mm-gdino-tiny + rfdetr-large";
    let all = "mm-gdino-tiny + rfdetr-large + mdv6-yolov9-c + night-clahe";
    assert_eq!(done_labeler(base, &r, "ir", Some(true), true), all);
    // The enhancement failed on this frame, MegaDetector was not loaded: neither is named.
    assert_eq!(
        done_labeler(base, &r, "ir", Some(false), true),
        "mm-gdino-tiny + rfdetr-large + mdv6-yolov9-c"
    );
    assert_eq!(done_labeler(base, &r, "night", Some(false), false), base);
    // A day frame never names them; an older script's line falls back to the request.
    assert_eq!(done_labeler(base, &r, "day", Some(true), true), base);
    assert_eq!(done_labeler(base, &r, "ir", None, false), all);
}

#[test]
fn a_marker_with_more_extras_covers_a_run_with_fewer() {
    let base = "mm-gdino-tiny + rfdetr-large";
    let enh = "mm-gdino-tiny + rfdetr-large + night-clahe";
    let all = "mm-gdino-tiny + rfdetr-large + mdv6-yolov9-c + night-clahe";
    assert!(marker_covers(all, enh) && marker_covers(all, base) && marker_covers(enh, enh));
    assert!(!marker_covers(enh, all), "MegaDetector never ran there");
    assert!(!marker_covers(base, enh), "the copy was never looked at");
    assert!(!marker_covers(
        "mm-gdino-tiny + rfdetr-large + night-gamma:0.6",
        enh
    ));
    assert!(!marker_covers("mm-gdino-base + rfdetr-large", base));
    assert!(!marker_covers(
        base,
        "mm-gdino-tiny + rfdetr-large + qwen3-vl-2b"
    ));
    assert!(marker_covers("model:yolo@auto", "model:yolo@auto"));
    assert!(!marker_covers("model:yolo@auto", "model:yolo@openvino:cpu"));
}

#[test]
fn megadetector_runs_from_the_pinned_export_weights() {
    let r = mdv6_weights().unwrap();
    assert_eq!(r.model_name(), Some(MDV6_MODEL));
    assert_eq!(r.parts.len(), 1);
    assert!(r.parts[0].file_name.ends_with(".pt"));
    assert!(!r.is_large(), "{} bytes", r.size());
    assert_eq!(r.license, "AGPL-3.0");
}

/// Deterministic pixels: a small LCG, scaled into `lo..lo + span`.
fn image(w: u32, h: u32, seed: u32, lo: u8, span: u8, mono: bool) -> RgbImage {
    let mut s = seed;
    let mut next = || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        lo.saturating_add(u8::try_from((s >> 24) % u32::from(span.max(1))).unwrap())
    };
    let mut rgb = Vec::new();
    for _ in 0..w * h {
        if mono {
            let v = next();
            rgb.extend([v, v, v]);
        } else {
            rgb.extend([next(), next(), next()]);
        }
    }
    RgbImage {
        width: w,
        height: h,
        rgb,
    }
}

/// `scripts/autolabel.py`'s `enhance_array` gives the same bytes as [`enhance::apply`] for every
/// mode, on colour and monochrome frames, dark and low-contrast ones, black pixels, frames
/// smaller than the tile grid and odd sizes. Skipped without a Python with numpy unless
/// `BOP_REQUIRE_PYTHON` is set.
#[test]
fn the_script_enhances_exactly_like_the_service() {
    use crate::training::progress::test_python;
    use base64::Engine as _;
    let b64 = base64::engine::general_purpose::STANDARD;
    let mut dark = image(41, 29, 7, 0, 40, false);
    // Black pixels in a colour frame take the new gray.
    for px in dark.rgb.chunks_mut(3).step_by(5) {
        px.copy_from_slice(&[0, 0, 0]);
    }
    let images = [
        dark,
        image(64, 48, 3, 90, 30, false),
        image(37, 23, 11, 10, 60, true),
        image(5, 3, 5, 0, 255, false),
        image(1, 1, 9, 20, 10, false),
        image(200, 120, 13, 0, 255, false),
        image(97, 61, 17, 30, 20, true),
    ];
    let modes = [
        "clahe",
        "clahe:3,4",
        "clahe:1.5,2",
        "clahe:0.5,64",
        "grayscale",
        "gamma:0.6",
        "gamma:2.2",
        "none",
    ];
    let mut cases = Vec::new();
    let mut want = Vec::new();
    for img in &images {
        for m in modes {
            let mode: Preprocess = m.parse().unwrap();
            let mut out = img.clone();
            enhance::apply(&mut out, mode);
            cases.push(serde_json::json!({
                "mode": mode.to_string(), "width": img.width, "height": img.height,
                "rgb": b64.encode(&img.rgb),
            }));
            want.push((m, img.width, img.height, out.rgb));
        }
    }
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = root.join("scripts/autolabel.py");
    let Some(py) = test_python::python3_with_numpy("autolabel.py enhancement twin") else {
        return;
    };
    let input = serde_json::json!({ "cases": cases }).to_string();
    let out = test_python::run(
        py,
        &["-I", script.to_str().unwrap(), "--enhance-parity"],
        &input,
    );
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let got = v["out"].as_array().unwrap();
    assert_eq!(got.len(), want.len());
    for (g, (m, w, h, bytes)) in got.iter().zip(&want) {
        let g = b64.decode(g.as_str().unwrap()).unwrap();
        let diff = g.iter().zip(bytes).filter(|(a, b)| a != b).count();
        assert!(
            g.len() == bytes.len() && diff == 0,
            "{m} on {w}x{h}: {diff} of {} bytes differ",
            bytes.len()
        );
    }
}
