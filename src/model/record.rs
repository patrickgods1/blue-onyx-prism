//! Whether a model file is an RF-DETR trained by this program. Its outputs look like D-FINE's, so
//! only a record beside the file tells: `family` in `<stem>.yaml` (the class file, written by
//! `scripts/train_model.py`), else `service_family` in `<stem>.provenance.json` (all that models
//! trained by 0.3.0 and earlier have). It decides the family of an `auto` model
//! ([`super::make_family`]) and that OpenVINO runs it in f32 (`backend/device/compile.rs`).

use super::ModelFamilyKind;
use super::classes::parse_yaml;
use crate::resources::actions::MAX_CLASSES_FILE_BYTES;
use anyhow::{Context, Result, bail};
use serde_yaml_ng::Value;
use std::path::{Path, PathBuf};

/// The training record of the model file `path`: `<stem>.provenance.json` beside it.
pub fn provenance_of(path: &Path) -> PathBuf {
    path.with_extension("provenance.json")
}

/// Whether a record beside the model file `path` says a trained RF-DETR: the first record that
/// names a family counts. Also what is wrong with each record passed over before it (a text names
/// the file, never what it holds).
pub fn trained_rfdetr(path: &Path) -> (bool, Vec<String>) {
    let mut problems = Vec::new();
    for (extension, key) in [("yaml", "family"), ("provenance.json", "service_family")] {
        let file = path.with_extension(extension);
        match family_in(&file, key) {
            Ok(None) => {}
            Ok(Some(f)) => return (f == ModelFamilyKind::RfDetr, problems),
            Err(e) => problems.push(format!("{}: {e:#}", file.display())),
        }
    }
    (false, problems)
}

/// [`trained_rfdetr`] while the model loads: what is wrong with a record is logged, never an error.
/// Ask only for a model with DETR outputs ([`super::detr::is_detr`]): a record left behind by
/// another model says nothing about one with other outputs.
pub fn trained_rfdetr_at_load(path: &Path) -> bool {
    let (trained, problems) = trained_rfdetr(path);
    for p in problems {
        tracing::warn!(
            "model {}: passing over a record of its family: {p}",
            path.display()
        );
    }
    trained
}

/// The family `key` of `file` names; None without the file or the key.
fn family_in(file: &Path, key: &str) -> Result<Option<ModelFamilyKind>> {
    match std::fs::metadata(file) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        // Pages read it too.
        Ok(m) if m.len() > MAX_CLASSES_FILE_BYTES => {
            bail!("larger than the {MAX_CLASSES_FILE_BYTES} bytes allowed")
        }
        _ => {}
    }
    let text = std::fs::read_to_string(file).context("it cannot be read")?;
    let root = if file.extension().is_some_and(|e| e == "json") {
        // The parser's message can quote the text: only its place is kept.
        serde_json::from_str::<Value>(&text)
            .map_err(|e| anyhow::anyhow!("invalid JSON at line {}", e.line()))?
    } else {
        parse_yaml(&text)?
    };
    let Some(v) = root.get(key) else {
        return Ok(None);
    };
    v.as_str()
        .and_then(|s| s.parse().ok())
        .filter(|f| *f != ModelFamilyKind::Auto)
        .map(Some)
        .with_context(|| format!("its `{key}` is not a model family"))
}

#[cfg(test)]
mod tests {
    use super::super::{Normalization, PortElem, PortSpec, make_family};
    use super::*;
    use crate::test_dirs::TempDir;

    const YAML: &str = "NAMES:\n  - cat\nfamily: rfdetr\nsize: nano\n";
    const PROVENANCE: &str = r#"{"family":"rfdetr","size":"nano","service_family":"rfdetr"}"#;

    /// `night.onnx` in a fresh folder with these records beside it (empty = no file).
    fn model(yaml: &str, provenance: &str) -> (TempDir, std::path::PathBuf) {
        let dir = TempDir::new("model-record");
        for (name, text) in [("night.yaml", yaml), ("night.provenance.json", provenance)] {
            if !text.is_empty() {
                std::fs::write(dir.join(name), text).unwrap();
            }
        }
        let path = dir.join("night.onnx");
        (dir, path)
    }

    fn port(name: &str, shape: &[i64]) -> PortSpec {
        PortSpec {
            name: name.into(),
            shape: shape.to_vec(),
            elem: PortElem::F32,
        }
    }

    /// N75: which family a model with the outputs of a trained RF-DETR loads as.
    #[test]
    fn auto_knows_a_trained_rfdetr_by_its_record() {
        use ModelFamilyKind::{Auto, Detr, RfDetr};
        let names = "NAMES: [cat]\n";
        for (kind, yaml, provenance, want) in [
            (Auto, YAML, "", RfDetr),
            (Auto, names, PROVENANCE, RfDetr),
            (Auto, names, "", Detr),
            (Auto, "", "", Detr),
            // The class file first, and the config before both.
            (Auto, "NAMES: [cat]\nfamily: detr\n", PROVENANCE, Detr),
            (Detr, YAML, PROVENANCE, Detr),
            (RfDetr, names, "", RfDetr),
        ] {
            let (_dir, path) = model(yaml, provenance);
            let inputs = [port("pixel_values", &[1, 3, 384, 384])];
            let outputs = [
                port("logits", &[1, 300, 1]),
                port("pred_boxes", &[1, 300, 4]),
            ];
            let f = make_family(&path, kind, &inputs, &outputs, 1).unwrap();
            assert_eq!(f.kind(), want, "{kind} {yaml} {provenance}");
            let imagenet = (want == RfDetr).then_some(Normalization::IMAGENET);
            assert_eq!(f.normalization(), imagenet);
        }
    }

    #[test]
    fn a_record_never_overrides_other_outputs() {
        let (_dir, path) = model(YAML, PROVENANCE);
        let inputs = [port("images", &[1, 3, 640, 640])];
        let outputs = [port("output0", &[1, 300, 6])];
        let f = make_family(&path, ModelFamilyKind::Auto, &inputs, &outputs, 1).unwrap();
        assert_eq!(f.kind(), ModelFamilyKind::Yolo26);
    }

    #[test]
    fn a_damaged_or_unknown_record_is_passed_over_and_named() {
        let huge = format!(
            "{YAML}#{}",
            "x".repeat(usize::try_from(MAX_CLASSES_FILE_BYTES).unwrap())
        );
        for (yaml, provenance, trained, wrong) in [
            ("NAMES: [a\nfamily: hunter2", PROVENANCE, true, 1),
            ("family: hunter2\n", PROVENANCE, true, 1),
            (huge.as_str(), "", false, 1),
            ("family: auto\n", "{\"hunter2", false, 2),
            // Records without a family (a class list, a partial provenance).
            ("- a\n- b\n", r#"{"run_id":"r"}"#, false, 0),
        ] {
            let (_dir, path) = model(yaml, provenance);
            let (got, problems) = trained_rfdetr(&path);
            assert_eq!((got, problems.len()), (trained, wrong), "{problems:?}");
            for p in &problems {
                assert!(p.contains("night.") && !p.contains("hunter2"), "{p}");
            }
        }
    }
}
