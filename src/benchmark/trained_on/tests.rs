//! Tests of the share of trained frames ([`super`]): frames by identity, the run's list, and
//! missing or broken provenance.

use super::*;
use std::path::{Path, PathBuf};

const A: &str = "s0-day.back.2026-10-25.20261025T010203004Z_aa.jpg";
const B: &str = "s1-night.back.2026-10-25.20261025T010203005Z_bb.jpg";
const C: &str = "day.front.2026-10-26.20261026T010203006Z_cc.jpg";

fn trained(names: &[&str]) -> BTreeSet<String> {
    names.iter().filter_map(|n| frame_of_file(n)).collect()
}

#[test]
fn share_counts_frames_by_identity() {
    // None, some, all; a held-out copy and an export's flat name of one frame are one frame.
    let t = trained(&[A]);
    assert_eq!(share([B, C], &t), Some(0.0));
    assert_eq!(share([A, B, C, "coco/000001.jpg"], &t), Some(0.25));
    assert_eq!(
        share(["day.back.2026-10-25.20261025T010203004Z_aa.jpg"], &t),
        Some(1.0)
    );
    assert_eq!(share([A], &t), Some(1.0));
    assert_eq!(
        share(["x/day/back/2026-10-25/20261025T010203004Z_aa.jpg"], &t),
        Some(1.0),
        "a path inside a dataset folder"
    );
    assert_eq!(share([], &t), None);
}

/// A model with a provenance record of a run listing `frames`.
struct Fixture {
    root: PathBuf,
    config: Config,
    model: ModelConfig,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

fn fixture(run: Option<&str>, frames: &[&str]) -> Fixture {
    let root = std::env::temp_dir().join(format!("bop-trained-on-{}", uuid::Uuid::new_v4()));
    let models = root.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let config = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let model = ModelConfig {
        name: Some("custom".into()),
        path: models.join("custom.onnx"),
        ..Default::default()
    };
    if let Some(run) = run {
        std::fs::write(
            models.join("custom.provenance.json"),
            format!(r#"{{"run_id":"{run}"}}"#),
        )
        .unwrap();
    }
    if !frames.is_empty() {
        let dir = crate::training::training_dir(&config)
            .join(run.unwrap())
            .join("data");
        std::fs::create_dir_all(&dir).unwrap();
        let lines: Vec<String> = frames.iter().map(|f| format!("./images/{f}")).collect();
        write(&dir.join("train.txt"), &lines.join("\n"));
    }
    Fixture {
        root,
        config,
        model,
    }
}

fn write(p: &Path, text: &str) {
    std::fs::write(p, text).unwrap();
}

#[test]
fn a_model_shares_what_its_run_listed() {
    let f = fixture(Some("run-1"), &[A, B]);
    let of = |files: &[&'static str]| of_model(&f.config, &f.model, files.iter().copied());
    assert_eq!(of(&[C]), (Some(0.0), None));
    assert_eq!(of(&[A, C]), (Some(0.5), None));
    assert_eq!(of(&[A, B]), (Some(1.0), None));
}

/// QA-171: a frame the run listed under another name (renamed or cut) counts through the
/// run's record of image sources, as it does on "Your cameras" (`cameras::seen`).
#[test]
fn a_frame_named_only_by_image_sources_counts() {
    let f = fixture(Some("run-1"), &[A]);
    let models = f.root.join("models");
    // A record `quick::seen_of` can locate: model file, input size, classes.
    write(&models.join("custom.onnx"), "");
    write(
        &models.join("custom.provenance.json"),
        r#"{"run_id":"run-1","recipe":{"imgsz":640},"classes":["person"]}"#,
    );
    let data = crate::training::training_dir(&f.config)
        .join("run-1")
        .join("data");
    // The run listed C as `s0-renamed-2.jpg`: no frame name in the list.
    let renamed = "s0-renamed-2.jpg";
    write(
        &data.join("train.txt"),
        &format!("./images/{A}\n./images/{renamed}\n"),
    );
    write(&data.join("valid.txt"), "");
    let export = f.root.join("export").join("images").join("train");
    let flat_a = A.strip_prefix("s0-").unwrap();
    let sources: std::collections::BTreeMap<&str, PathBuf> =
        [(A, export.join(flat_a)), (renamed, export.join(C))].into();
    write(
        &data.join(crate::training::dataset::IMAGE_SOURCES_FILE),
        &serde_json::to_string(&sources).unwrap(),
    );
    let of = |files: &[&'static str]| of_model(&f.config, &f.model, files.iter().copied());
    assert_eq!(of(&[C]), (Some(1.0), None));
    assert_eq!(of(&[A, B, C]), (Some(2.0 / 3.0), None));
    // Without the record only the list's names count.
    std::fs::remove_file(data.join(crate::training::dataset::IMAGE_SOURCES_FILE)).unwrap();
    assert_eq!(of(&[C]), (Some(0.0), None));
}

#[test]
fn missing_provenance_is_unknown_and_a_broken_one_warns() {
    // A catalog model: no record, nothing to say.
    let f = fixture(None, &[]);
    assert_eq!(of_model(&f.config, &f.model, [A]), (None, None));
    // A record whose run folder is gone: unknown, and the benchmark says so.
    let f = fixture(Some("gone"), &[]);
    let (share, warning) = of_model(&f.config, &f.model, [A]);
    assert_eq!(share, None);
    let w = warning.unwrap();
    assert!(w.contains("custom") && w.contains("gone"), "{w}");
}

#[test]
fn saved_results_of_older_versions_are_backfilled() {
    use crate::benchmark::report::test_support::model;
    use crate::benchmark::report::{ImageInfo, ImageSetInfo};
    let mut f = fixture(Some("run-1"), &[A]);
    f.config.models = vec![f.model.clone()];
    let info = |file: &str| ImageInfo {
        file: file.into(),
        width: 1,
        height: 1,
        tags: vec![],
        objects: None,
        scene: None,
        group: None,
    };
    let mut m = model(vec![], None);
    m.model = "custom".into();
    m.datasets = vec!["export".into()];
    let mut other = m.clone();
    other.model = "not-configured".into();
    let mut r = BenchmarkResults::new(Default::default(), Default::default(), vec![m, other]);
    r.image_sets = vec![ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: "export".into(),
        title: String::new(),
        kind: crate::benchmark::images::SetKind::Dir,
        dir: None,
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: crate::benchmark::images::GroundTruth::None,
        scored_labels: None,
        images: vec![info(A), info(C)],
    }];
    backfill(&mut r, &f.config);
    assert_eq!(r.models[0].trained_on_share, Some(0.5));
    assert_eq!(r.models[1].trained_on_share, None);
    assert_eq!(r.image_sets.len(), 1, "the sets stay");
}
