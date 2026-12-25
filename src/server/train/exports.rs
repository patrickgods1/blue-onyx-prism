//! One review export folder as the Dataset tab, the Train tab's list and the summary show it
//! ([`ExportRow`]), read from its `export.json`.

use crate::collect::labels::export::export_when;
use crate::server::encode_uri_component;
use std::path::Path;

/// One review export folder, for the Dataset tab, the Train tab's list and the summary.
pub(in crate::server) struct ExportRow {
    pub(super) path: String,
    /// "2026-11-06 06:47 PST" (the zone's time), or the folder's name.
    pub(super) when: String,
    /// `frames` of its `export.json`; None without one, and with [`Self::report_unread`].
    pub(super) frames: Option<u64>,
    /// Its `export.json` is there but cannot be read, is damaged or does not count its frames: how
    /// many it holds is not known.
    pub(super) report_unread: bool,
    /// "17 train, 9 held out".
    pub(super) split: String,
    /// "person 27, bicycle 1".
    pub(super) classes: String,
    pub(super) formats: String,
    /// The Train tab with this folder ticked.
    pub(super) train_link: String,
    /// Saved on the Train tab (`training.datasets`), not found under the exports folder.
    pub(super) saved: bool,
    /// A saved folder that is not there any more.
    pub(super) missing: bool,
}

/// The Train tab with dataset folder `path` ticked (`?dataset=`, the form's value).
pub(super) fn train_link(path: &Path) -> String {
    format!(
        "/train/train?dataset={}",
        encode_uri_component(&path.display().to_string())
    )
}

/// The row of export folder `dir`, its report read when it has one.
pub(in crate::server) fn export_row(dir: &Path) -> ExportRow {
    let (report, there): (Option<serde_json::Value>, bool) =
        match std::fs::read(dir.join("export.json")) {
            Ok(b) => (serde_json::from_slice(&b).ok(), true),
            Err(e) => (None, e.kind() != std::io::ErrorKind::NotFound),
        };
    let num = |k: &str| report.as_ref().and_then(|r| r.get(k)?.as_u64());
    let mut per: Vec<(String, u64)> = report
        .as_ref()
        .and_then(|r| r.get("per_class")?.as_object())
        .map(|m| {
            m.iter()
                .map(|(k, v)| (k.clone(), v.as_u64().unwrap_or(0)))
                .collect()
        })
        .unwrap_or_default();
    per.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let frames = num("frames");
    ExportRow {
        saved: false,
        missing: false,
        train_link: train_link(dir),
        path: dir.display().to_string(),
        when: export_when(
            &dir.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        ),
        frames,
        report_unread: there && frames.is_none(),
        split: match (num("train"), num("val")) {
            (Some(t), Some(v)) => format!("{t} train, {v} held out"),
            _ => String::new(),
        },
        classes: per
            .iter()
            .map(|(k, v)| format!("{k} {v}"))
            .collect::<Vec<_>>()
            .join(", "),
        formats: report
            .as_ref()
            .and_then(|r| r.get("formats")?.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|f| f.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default(),
    }
}
