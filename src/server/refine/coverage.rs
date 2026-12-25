//! The "Where the data is thin" table of the Refine tab's Coverage card (admin only;
//! `assets/train-refine.js`): one row per camera x scene of the folder under review with what the
//! reviewer has put in (reviewed frames, person and vehicle boxes, frames with nothing in them), how well
//! the last check's models found those boxes there (the report's recall, joined here), and how many
//! unreviewed frames hold a person proposal that a review would turn into training boxes. One route:
//!
//! - `GET /v1/refine/coverage`: one walk over every label file of the folder
//!   ([`queue::labelled_map_checked`], status any) and one build of the Review queue for the unreviewed
//!   person frames ([`queue::build`]), off the async workers, kept 60 s per folder and class list
//!   and dropped when a check starts or ends or a write of the tab changes boxes (a Review save
//!   shows within the minute). The recall is joined on every request (a small read) from the full
//!   check's `refine/report.json`, else the quick check's `refine/report-quick.json`, so a new
//!   report shows at once. Boxes of classes that are not wanted (`collect.classes` without the
//!   hidden ones) count nowhere.
//!
//! Counting rules: `reviewed` / `persons` / `vehicles` / `vehicle_frames` / `empty` are over
//! frames with status reviewed (training boxes, ignore regions left out, as an export keeps them;
//! `vehicle_frames` = those with at least one vehicle box); `empty` = reviewed frames with no
//! training box and no ignore region (the training plan's negatives; `empty_confirmed` is how many
//! of them the reviewer ticked); `unreviewed_person_frames` is what the Review queue lists under
//! the link the page builds (`status=unreviewed&source=all&scene=..&camera=..&label=person`),
//! counted by the queue itself: frames of the review queue and the index files, unreviewed (a
//! frame with no label file yet is), whose classes ([`queue::frame_labels`]: boxes not rejected,
//! else the sidecar's predictions) include `person`; a frame whose sidecar does not read is not
//! listed, so not counted. Rows are by the scene and camera the queue filters on. The vehicle
//! classes are [`VEHICLE_CLASSES`]. A frame of an unknown scene or camera name (not a path the
//! walkers accept) is in no row.
//!
//! `unreadable` is how many files and folders could not be read. Both walks meet the same label files and
//! folders, so it is the larger of their two numbers, never the sum: at least that many. The counts may be
//! too low by their frames, and need not be: a reviewed frame whose sidecar does not read is in its row and
//! in this number.

use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::queue::{self, Filters};
use crate::collect::labels::repeats::VEHICLES;
use crate::collect::labels::{LabelFile, Status};
use crate::collect::layout::{self, SCENES};
use crate::server::refine::{queue_stamp, recall_report};
use crate::server::review::review_ctx;
use crate::server::walk_cache::{WalkCache, wanted_key};
use crate::server::{AppState, blocking, train::runs};
#[cfg(test)]
use crate::sync::LockExt;
use crate::training::refine::report::{self, RECALL_DECIMALS, RefineReport};
use axum::Json;
use axum::extract::State;
use axum::response::{IntoResponse, Response};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// How long a walk's answer is kept.
const KEEP_FOR: Duration = Duration::from_secs(60);
/// Most answers kept at once (folders under review x class lists).
const KEEP: usize = 4;
/// The class the table is about.
const PERSON: &str = "person";
/// The classes summed as "vehicles": the vehicle classes the Review page and the static spots
/// share ([`VEHICLES`]) and the two-wheelers.
const VEHICLE_CLASSES: [&str; 6] = [
    VEHICLES[0],
    VEHICLES[1],
    VEHICLES[2],
    VEHICLES[3],
    "motorcycle",
    "bicycle",
];

/// What one label file adds to its row.
struct Tally {
    camera: String,
    scene: String,
    reviewed: bool,
    persons: usize,
    vehicles: usize,
    empty: bool,
    empty_confirmed: bool,
}

/// One camera x scene, counted over its frames.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(in crate::server) struct Row {
    pub(in crate::server) camera: String,
    pub(in crate::server) scene: String,
    pub(in crate::server) reviewed: usize,
    pub(in crate::server) persons: usize,
    pub(in crate::server) vehicles: usize,
    /// Reviewed frames with at least one vehicle training box.
    pub(in crate::server) vehicle_frames: usize,
    pub(in crate::server) empty: usize,
    pub(in crate::server) empty_confirmed: usize,
    pub(in crate::server) unreviewed_person_frames: usize,
}

/// What one walk of the folder knows.
pub(in crate::server) struct Computed {
    rows: Vec<Row>,
    /// Files and folders that could not be read (see the module docs).
    unreadable: u64,
}

/// What `file` (frame `rel`) adds to its row; None for a path no walker accepts.
fn tally_of(rel: &str, file: &LabelFile, wanted: &Wanted<'_>) -> Option<Tally> {
    let r = layout::parse_rel(rel)?;
    let reviewed = file.status == Status::Reviewed;
    // Empty for training: reviewed, no training box and no ignore region (an unsure or
    // too-small object is no negative), whether or not the reviewer ticked "empty".
    let empty = reviewed && !file.boxes.iter().any(|b| b.is_training() || b.is_ignore());
    let (mut persons, mut vehicles) = (0, 0);
    if reviewed {
        for b in file.training().filter(|b| !b.is_ignore()) {
            match wanted.class_of(&b.label) {
                Some(PERSON) => persons += 1,
                Some(c) if VEHICLE_CLASSES.contains(&c) => vehicles += 1,
                _ => {}
            }
        }
    }
    Some(Tally {
        camera: r.camera,
        scene: r.scene,
        reviewed,
        persons,
        vehicles,
        empty,
        empty_confirmed: reviewed && file.empty_confirmed && empty,
    })
}

/// The Review queue's filters of the table's link without its scene and camera
/// (`RefineFloor.coverageUrl`: `status=unreviewed&source=all&label=person`), parsed by the queue
/// itself, so the count and the link cannot drift apart.
fn unreviewed_person_filters() -> Filters {
    let q: BTreeMap<String, String> = [
        ("status", "unreviewed"),
        ("source", "all"),
        ("label", PERSON),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    Filters::from_query(&q).unwrap_or_default()
}

/// The position of a scene in [`SCENES`] (day, night, ir); unknown ones last.
fn scene_rank(scene: &str) -> usize {
    SCENES
        .iter()
        .position(|s| *s == scene)
        .unwrap_or(SCENES.len())
}

/// A fresh walk of `dir`: the rows, by camera then scene (day, night, ir). Two walks: the label
/// files for the reviewed counts, and the Review queue itself ([`queue::build`] under
/// [`unreviewed_person_filters`]) for the unreviewed frames with a person, which include frames
/// with no label file yet (classes from their sidecar's predictions).
fn compute(dir: &Path, classes: &[String], hidden: &[String]) -> Computed {
    let wanted = Wanted { classes, hidden };
    let (tallies, mut unreadable) =
        queue::labelled_map_checked(dir, &Filters::default(), &|_| true, &|rel, file| {
            tally_of(rel, &file, &wanted)
        });
    let mut rows: BTreeMap<(String, usize), Row> = BTreeMap::new();
    fn row_of<'a>(
        rows: &'a mut BTreeMap<(String, usize), Row>,
        camera: &str,
        scene: &str,
    ) -> &'a mut Row {
        rows.entry((camera.to_string(), scene_rank(scene)))
            .or_insert_with(|| Row {
                camera: camera.to_string(),
                scene: scene.to_string(),
                ..Row::default()
            })
    }
    for t in tallies {
        let row = row_of(&mut rows, &t.camera, &t.scene);
        row.reviewed += usize::from(t.reviewed);
        row.persons += t.persons;
        row.vehicles += t.vehicles;
        row.vehicle_frames += usize::from(t.vehicles > 0);
        row.empty += usize::from(t.empty);
        row.empty_confirmed += usize::from(t.empty_confirmed);
    }
    // A hidden or unlisted person class counts nowhere.
    if wanted.class_of(PERSON) == Some(PERSON) {
        let queue = queue::build(dir, &unreviewed_person_filters());
        unreadable = unreadable.max(queue.unreadable);
        for item in queue.items {
            // The link names the scene, which the queue takes as day, night or ir only.
            if SCENES.contains(&item.scene.as_str()) {
                row_of(&mut rows, &item.camera, &item.scene).unreviewed_person_frames += 1;
            }
        }
    }
    Computed {
        rows: rows.into_values().collect(),
        unreadable,
    }
}

/// The walks' answers of the process per folder and class list; a test makes its own, so other
/// tests clearing the process's cannot touch it. Dropped by [`crate::server::refine::label_files_changed`].
pub(in crate::server) static CACHE: WalkCache<Arc<Computed>> =
    WalkCache::new(KEEP, KEEP_FOR, KEEP_FOR);

/// [`compute`], kept in `cache` [`KEEP_FOR`]; `stamp` names the checks on the queue: when one
/// starts, ends or is cancelled the kept answer is dropped.
fn computed(
    cache: &WalkCache<Arc<Computed>>,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Arc<Computed> {
    cache.get_or_walk(wanted_key(dir, classes, hidden), stamp, || {
        Arc::new(compute(dir, classes, hidden))
    })
}

// ---------------------------------------------------------------------------------------------
// The report's recall

/// A recall as the page reads it.
#[derive(Debug, Clone, PartialEq, Serialize)]
struct RecallJson {
    boxes: u64,
    found: u64,
    recall: Option<f64>,
    low: f64,
    high: f64,
}

fn round(x: f64) -> f64 {
    let p = 10f64.powi(RECALL_DECIMALS);
    (x * p).round() / p
}

/// The check's recall of `camera` x `scene` for the classes `pick` keeps, summed over them (the
/// interval recomputed from the sums, [`report::wilson`]); None when the report has no row there.
fn recall_of(
    r: &RefineReport,
    camera: &str,
    scene: &str,
    pick: impl Fn(&str) -> bool,
) -> Option<RecallJson> {
    let (mut boxes, mut found, mut any) = (0u64, 0u64, false);
    for g in &r.recall_by_group {
        if g.camera == camera && g.scene == scene && pick(&g.class) {
            boxes += g.recall.boxes;
            found += g.recall.found;
            any = true;
        }
    }
    if !any {
        return None;
    }
    let (low, high) = report::wilson(found, boxes);
    #[allow(clippy::cast_precision_loss, reason = "counts of boxes")]
    let recall = (boxes > 0).then(|| round(found as f64 / boxes as f64));
    Some(RecallJson {
        boxes,
        found,
        recall,
        low: round(low),
        high: round(high),
    })
}

// ---------------------------------------------------------------------------------------------
// GET /v1/refine/coverage

/// The answer of `GET /v1/refine/coverage` for `state`.
fn coverage_of(state: &AppState) -> serde_json::Value {
    let ctx = review_ctx(state);
    // An unplugged drive is never an empty dataset: nothing is read from it.
    if let Some(why) = ctx.folder_problem() {
        return serde_json::json!({
            "success": true,
            "folder_missing": true,
            "message": why,
            "rows": [],
            "totals": totals(&[]),
            "unreadable": 0,
        });
    }
    let stamp = queue_stamp(&runs::tasks(state));
    let all = computed(&CACHE, &ctx.dir, &ctx.classes, &ctx.hidden, &stamp);
    answer(&all, recall_report(&ctx.dir).as_ref())
}

/// The sums over `rows`.
fn totals(rows: &[Row]) -> serde_json::Value {
    serde_json::json!({
        "rows": rows.len(),
        "reviewed": rows.iter().map(|r| r.reviewed).sum::<usize>(),
        "persons": rows.iter().map(|r| r.persons).sum::<usize>(),
        "vehicles": rows.iter().map(|r| r.vehicles).sum::<usize>(),
        "vehicle_frames": rows.iter().map(|r| r.vehicle_frames).sum::<usize>(),
        "empty": rows.iter().map(|r| r.empty).sum::<usize>(),
        "empty_confirmed": rows.iter().map(|r| r.empty_confirmed).sum::<usize>(),
        "unreviewed_person_frames": rows.iter().map(|r| r.unreviewed_person_frames).sum::<usize>(),
    })
}

/// The rows of `all` with the recall of `report` joined on.
fn answer(all: &Computed, report: Option<&RefineReport>) -> serde_json::Value {
    let json_rows: Vec<serde_json::Value> = all
        .rows
        .iter()
        .map(|r| {
            let person = report.and_then(|x| recall_of(x, &r.camera, &r.scene, |c| c == PERSON));
            let vehicle = report
                .and_then(|x| recall_of(x, &r.camera, &r.scene, |c| VEHICLE_CLASSES.contains(&c)));
            serde_json::json!({
                "camera": r.camera,
                "scene": r.scene,
                "reviewed": r.reviewed,
                "persons": r.persons,
                "vehicles": r.vehicles,
                "vehicle_frames": r.vehicle_frames,
                "empty": r.empty,
                "empty_confirmed": r.empty_confirmed,
                "unreviewed_person_frames": r.unreviewed_person_frames,
                "person": person,
                "vehicle": vehicle,
            })
        })
        .collect();
    serde_json::json!({
        "success": true,
        "folder_missing": false,
        "rows": json_rows,
        "totals": totals(&all.rows),
        "unreadable": all.unreadable,
    })
}

/// `GET /v1/refine/coverage`: see the module docs.
pub(in crate::server) async fn coverage(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || Json(coverage_of(&state)).into_response()).await
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
