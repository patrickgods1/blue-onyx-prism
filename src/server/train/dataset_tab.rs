//! The Dataset tab (`GET /train/dataset`): the export form with the saved size floor, the export
//! folders, and what the reviewed boxes cover by class, scene and camera.

use super::exports::train_link;
use super::{DATASET, ExportRow, export_row, tab_title, tally_of};
use crate::collect::labels::queue::{ClassCoverage, Tally};
use crate::collect::layout::SCENES;
use crate::server::page::Page;
use crate::server::{AppState, blocking, render, review};
use askama::Template;
use axum::extract::State;
use axum::response::Response;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

/// Most camera columns of the coverage table; the rest add up in "Other cameras".
pub(super) const COVERAGE_CAMERAS: usize = 8;

/// A class in the coverage table.
pub(super) struct CoverageRow {
    pub(super) class: String,
    total: u64,
    /// In the order of [`SCENES`].
    pub(super) scenes: Vec<u64>,
    /// In the order of `coverage_cameras`.
    cameras: Vec<u64>,
    pub(super) other: u64,
}

/// The boxes reviewed of `t` by wanted class: each label in the class list's spelling (aliases
/// merged), unwanted and hidden classes left out, as an export trains on them (before the size
/// floor) and as the Refine tab's Coverage card counts them.
pub(super) fn wanted_coverage(
    t: &Tally,
    wanted: &crate::collect::labels::bulk::Wanted<'_>,
) -> BTreeMap<String, ClassCoverage> {
    let mut out: BTreeMap<String, ClassCoverage> = BTreeMap::new();
    for (label, row) in &t.coverage {
        let Some(class) = wanted.class_of(label) else {
            continue;
        };
        let to = out.entry(class.to_string()).or_default();
        to.boxes += row.boxes;
        for (k, n) in &row.by_scene {
            *to.by_scene.entry(k.clone()).or_default() += n;
        }
        for (k, n) in &row.by_camera {
            *to.by_camera.entry(k.clone()).or_default() += n;
        }
    }
    out
}

/// The coverage table of `coverage` (per class, [`wanted_coverage`]): classes with the most boxes
/// first, the cameras with the most boxes as columns.
pub(super) fn coverage(
    coverage: &BTreeMap<String, ClassCoverage>,
) -> (Vec<CoverageRow>, Vec<String>, bool) {
    let mut per_camera: BTreeMap<&str, u64> = BTreeMap::new();
    for row in coverage.values() {
        for (c, n) in &row.by_camera {
            *per_camera.entry(c).or_default() += n;
        }
    }
    let mut cameras: Vec<(&str, u64)> = per_camera.into_iter().collect();
    cameras.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let shown: Vec<String> = cameras
        .iter()
        .take(COVERAGE_CAMERAS)
        .map(|c| c.0.to_string())
        .collect();
    let mut rows: Vec<CoverageRow> = coverage
        .iter()
        .map(|(class, row)| {
            let cams: Vec<u64> = shown
                .iter()
                .map(|c| row.by_camera.get(c).copied().unwrap_or(0))
                .collect();
            let sum: u64 = cams.iter().sum();
            CoverageRow {
                class: class.clone(),
                total: row.boxes,
                scenes: SCENES
                    .iter()
                    .map(|s| row.by_scene.get(*s).copied().unwrap_or(0))
                    .collect(),
                other: row.boxes - sum,
                cameras: cams,
            }
        })
        .collect();
    rows.sort_by(|a, b| b.total.cmp(&a.total).then_with(|| a.class.cmp(&b.class)));
    let other = cameras.len() > COVERAGE_CAMERAS;
    (rows, shown, other)
}

#[derive(Template)]
#[template(path = "train/dataset.html")]
struct DatasetTabTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    classes_json: String,
    classes_text: String,
    exports_dir: String,
    /// Why the training folder is not available ([`crate::training::folder_problem`]): the exports in it
    /// are then not known.
    training_missing: Option<String>,
    /// [`crate::training::offered_exports`].
    exports: Vec<ExportRow>,
    /// Export folders under `exports_dir`, and how many of them are past the newest
    /// [`crate::training::EXPORTS_LISTED`] (not listed).
    exports_found: usize,
    more_exports: usize,
    /// The folder the coverage counts describe.
    dir: String,
    /// The folder under review is not available: nothing is known of its boxes.
    folder_missing: bool,
    /// Still counted: the coverage table says so instead of waiting.
    counting: bool,
    reviewed: u64,
    /// What the walk could not read ([`unread_line`]).
    unread_line: Option<String>,
    coverage: Vec<CoverageRow>,
    coverage_cameras: Vec<String>,
    coverage_other: bool,
    coverage_scenes: [&'static str; 3],
    /// "Size floor: ..." when `collect.size_floor` is saved: the export leaves such objects out.
    size_floor_line: Option<String>,
}

/// The export card's line about the saved size floor (`collect.size_floor`): an export writes the
/// objects under it as ignore regions (X-AnyLabeling keeps them as boxes). None for no floor or
/// one that is off. The pixels print as the Refine tab prints them (`RefineFloor.phrase`): two
/// decimals at most, the f32's tail dropped.
pub(super) fn size_floor_line(floor: Option<crate::collect::labels::SizeFloor>) -> Option<String> {
    let f = floor.filter(crate::collect::labels::SizeFloor::is_on)?;
    let px = format!("{:.2}", f.px);
    let px = px.trim_end_matches('0').trim_end_matches('.');
    Some(format!(
        "Size floor: objects under {px} px at {} are exported as ignore regions (out of the YOLO \
         labels, listed in ignore.json, marked difficult in COCO), while the X-AnyLabeling format \
         keeps them as boxes.",
        f.input
    ))
}

/// The coverage card's line about the `n` files and folders the walk could not read
/// ([`Tally::unreadable`]); None for none. The Refine cards say the same (`RefineFloor.unreadLine`).
pub(super) fn unread_line(n: u64) -> Option<String> {
    let what = if n == 1 {
        "file or folder"
    } else {
        "files or folders"
    };
    (n > 0).then(|| format!("{n} {what} could not be read, so the counts here may be too low."))
}

/// `GET /train/dataset`.
pub(super) async fn dataset_page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let config = state.config_read().clone();
        let dir = config.collect.resolved_review_dir(&config.data_root());
        let folder_missing = config.collect.review_folder_problem(&dir).is_some();
        let tally = (!folder_missing)
            .then(|| tally_of(&dir, Duration::from_millis(1000)))
            .flatten();
        let exports: Vec<ExportRow> = crate::training::offered_exports(&config)
            .iter()
            .map(|o| {
                let missing = o.saved && !o.dir.is_dir();
                ExportRow {
                    saved: o.saved,
                    missing,
                    // The folder as saved (a relative one stays relative), so the Train tab
                    // ticks its saved row instead of adding it again; none for a missing one.
                    train_link: if missing {
                        String::new()
                    } else {
                        train_link(&o.path)
                    },
                    ..export_row(&o.dir)
                }
            })
            .collect();
        let found = crate::training::exports_found(&config);
        let hidden =
            review::in_list_spelling(&config.collect.hidden_classes, &config.collect.classes);
        let wanted = crate::collect::labels::bulk::Wanted {
            classes: &config.collect.classes,
            hidden: &hidden,
        };
        let (rows, cameras, other) = tally.as_deref().map_or_else(
            || (Vec::new(), Vec::new(), false),
            |t| coverage(&wanted_coverage(t, &wanted)),
        );
        let classes = config.collect.classes.clone();
        render(&DatasetTabTemplate {
            page: Page::new("dataset"),
            tab: DATASET,
            tab_title: tab_title(DATASET),
            classes_json: serde_json::to_string(&classes).unwrap_or_else(|_| "[]".into()),
            classes_text: classes.join(", "),
            exports_dir: crate::training::training_dir(&state.config_read())
                .join("exports")
                .display()
                .to_string(),
            training_missing: crate::training::folder_problem(&config),
            more_exports: found.saturating_sub(crate::training::EXPORTS_LISTED),
            exports_found: found,
            exports,
            dir: dir.display().to_string(),
            folder_missing,
            counting: tally.is_none(),
            reviewed: tally.as_ref().map_or(0, |t| t.reviewed),
            unread_line: tally.as_ref().and_then(|t| unread_line(t.unreadable)),
            coverage: rows,
            coverage_cameras: cameras,
            coverage_other: other,
            coverage_scenes: SCENES,
            size_floor_line: size_floor_line(config.collect.size_floor),
        })
    })
    .await
}
