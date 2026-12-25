//! The Train area's Collect tab (`/train/collect`, admin only) of the dataset collector ([`crate::collect`]):
//! the collection and per-bucket toggles and limits (saved with [`save_config`], applied
//! live), counts by scene x bucket, by detected class and per camera, disk use, the newest frames per bucket and
//! "Send to review" (appends to `<dir>/review-queue.jsonl`). Frames and sidecars are served
//! by `/v1/dataset/image` and `/v1/dataset/sidecar` only for paths that pass
//! [`crate::collect::layout::resolve`] (no traversal, no symlinks). `GET /v1/dataset` is the
//! same summary as JSON. Plain HTML forms: the page needs no script (`browse.js` only adds the
//! folder field's Browse... button).

use crate::collect::health::{Counts, DropCount, Health};
use crate::collect::layout::{self, REVIEW_QUEUE_FILE, SCENES};
use crate::collect::{Bucket, CollectConfig, CollectSettings, Status};
use crate::server::answer::json_fail;
use crate::server::form::{self, field, parse, value};
use crate::server::page::Page;
use crate::server::{AppState, blocking, encode_uri_component, render, save_config};
use askama::Template;
use axum::Json;
use axum::extract::rejection::QueryRejection;
use axum::extract::{Query, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;

/// Apply the page's settings form to `c`: checkboxes are on when present; a number field that
/// is missing or empty keeps its value ([`field`]); the night interval and the folder read
/// present-and-empty as unset ([`value`]). Errors name the field.
pub(in crate::server) fn apply_form(
    c: &mut CollectConfig,
    fields: &[(String, String)],
) -> anyhow::Result<()> {
    use anyhow::Context;
    c.enabled = value(fields, "enabled").is_some();
    for b in Bucket::ALL {
        let key = b.as_str();
        let bc = c.buckets.get_mut(b);
        bc.enabled = value(fields, &format!("{key}.enabled")).is_some();
        if let Some(v) = field(fields, &format!("{key}.rate")) {
            bc.rate = v
                .parse()
                .with_context(|| format!("{key} rate: '{v}' is not a number between 0 and 1"))?;
        }
        if let Some(v) = field(fields, &format!("{key}.interval")) {
            bc.per_camera_min_interval_s = v.parse().with_context(|| {
                format!("{key} interval: '{v}' is not a whole number of seconds")
            })?;
        }
        // Present and empty = unset (the default, never stricter than the day interval); a
        // number sets it; a missing field keeps the value.
        if b == Bucket::Empty
            && let Some(v) = value(fields, &format!("{key}.night_interval"))
        {
            bc.night_interval_s = if v.is_empty() {
                None
            } else {
                Some(v.parse().with_context(|| {
                    format!("{key} night interval: '{v}' is not a whole number of seconds")
                })?)
            };
        }
    }
    if let Some(v) = field(fields, "near_threshold.margin") {
        c.buckets.near_threshold.margin = Some(
            v.parse()
                .with_context(|| format!("near-threshold margin: '{v}' is not a number"))?,
        );
    }
    if let Some(v) = field(fields, "max_gb") {
        c.max_gb = v
            .parse()
            .with_context(|| format!("max size: '{v}' is not a number of GiB"))?;
    }
    if let Some(v) = field(fields, "max_age_days") {
        c.max_age_days = v
            .parse()
            .with_context(|| format!("max age: '{v}' is not a whole number of days"))?;
    }
    if let Some(v) = field(fields, "dedup_hamming") {
        c.dedup_hamming = v
            .parse()
            .with_context(|| format!("dedup distance: '{v}' is not a whole number"))?;
    }
    if let Some(v) = field(fields, "dedup_mode") {
        c.dedup_mode = crate::collect::config::DedupMode::parse(v)
            .with_context(|| format!("dedup rule: '{v}' is not one of both, dhash"))?;
    }
    if let Some(v) = value(fields, "dir") {
        c.dir = (!v.is_empty()).then(|| v.into());
    }
    Ok(())
}

struct NightRow {
    /// The explicit value, empty when unset.
    value: String,
    /// What applies now.
    effective: u32,
}

struct BucketRow {
    key: &'static str,
    describe: &'static str,
    enabled: bool,
    rate: String,
    interval: u32,
    /// `empty` only: the explicit interval for night / IR frames (None = unset) and the effective
    /// one, shown as the placeholder.
    night_interval: Option<NightRow>,
    saved: u64,
}

struct SceneRow {
    scene: &'static str,
    counts: Vec<u64>,
}

/// One row of "Frames by detected class".
#[derive(Debug, PartialEq)]
struct LabelRow {
    label: String,
    day: u64,
    night: u64,
    ir: u64,
    total: u64,
}

/// Rows of "Frames by detected class": most frames first (ties by name), frames without a
/// detection ([`layout::NO_DETECTION`]) last. Two spellings of one class are one row
/// ([`crate::model::coco::same_class`]: a VOC-spelled model's `motorbike` is `motorcycle`), named
/// by its COCO name, else its first spelling; their counts add up (one model reports one
/// spelling, so a frame is rarely counted under both).
fn label_rows(summary: &crate::collect::Summary) -> Vec<LabelRow> {
    let mut rows: Vec<LabelRow> = Vec::new();
    for (label, by_scene) in &summary.by_label {
        let n = |s: &str| by_scene.get(s).copied().unwrap_or(0);
        let total: u64 = by_scene.values().sum();
        let same = |r: &LabelRow| {
            r.label != layout::NO_DETECTION
                && label != layout::NO_DETECTION
                && crate::model::coco::same_class(&r.label, label)
        };
        if let Some(r) = rows.iter_mut().find(|r| same(r)) {
            r.day += n("day");
            r.night += n("night");
            r.ir += n("ir");
            r.total += total;
            continue;
        }
        let name = crate::model::coco::coco_class(label)
            .filter(|_| label != layout::NO_DETECTION)
            .map_or_else(|| label.clone(), str::to_string);
        rows.push(LabelRow {
            label: name,
            day: n("day"),
            night: n("night"),
            ir: n("ir"),
            total,
        });
    }
    rows.sort_by(|a, b| {
        (a.label == layout::NO_DETECTION)
            .cmp(&(b.label == layout::NO_DETECTION))
            .then(b.total.cmp(&a.total))
            .then_with(|| a.label.cmp(&b.label))
    });
    rows
}

struct CameraRow {
    name: String,
    frames: u64,
    size: String,
    newest: String,
}

struct Thumb {
    rel: String,
    image_url: String,
    sidecar_url: String,
    caption: String,
}

struct ThumbGroup {
    key: &'static str,
    describe: &'static str,
    thumbs: Vec<Thumb>,
}

#[derive(Template)]
#[template(path = "train/collect.html")]
struct DatasetTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    message: Option<String>,
    error: Option<String>,
    enabled: bool,
    /// This machine cannot train ([`crate::training::capability::Capability::no_training_note`]).
    no_training: Option<&'static str>,
    dir: String,
    dir_setting: String,
    frames: u64,
    max_gb: String,
    max_age_days: u32,
    dedup_hamming: u32,
    dedup_mode: &'static str,
    near_margin: String,
    disabled: Option<String>,
    /// Why the dataset folder is not available: everything counted in it is then unknown.
    folder_problem: Option<String>,
    /// The folder's size and what the cap covers, in one sentence.
    disk_line: String,
    health: Health,
    /// Reasons frames were not saved, those that happened.
    drops: Vec<DropCount>,
    /// Frames to review and not sent to review; None while counting or when the folder under
    /// review is not available.
    review: Option<ReviewCounts>,
    /// Why the folder under review cannot be counted (`review_folder_problem`).
    review_problem: Option<String>,
    bucket_names: Vec<&'static str>,
    buckets: Vec<BucketRow>,
    scenes: Vec<SceneRow>,
    labels: Vec<LabelRow>,
    cameras: Vec<CameraRow>,
    groups: Vec<ThumbGroup>,
    /// Footage imports into this folder, newest first (`imports.jsonl`).
    imports: Vec<crate::training::import::write::ImportLine>,
}

fn clean(x: f32) -> String {
    crate::config::clean_f32(x).to_string()
}

/// A size as the Collect tab shows it: the one byte rule ([`crate::text::bytes`], SI units).
fn size(bytes: u64) -> String {
    crate::text::bytes(bytes)
}

/// Sizes (bytes) and their total for the disk line, in the one unit the byte rule
/// ([`crate::text::bytes_unit`]) gives the total, each part rounded as the byte rule rounds
/// ([`crate::text::shown_steps`]: a part in the total's unit reads as [`crate::text::bytes`]
/// writes it). The total is the sum of the rounded parts, so the line adds up as read. A part
/// above zero that would read zero in that unit is written by the byte rule on its own ("12 MB"
/// beside GB, never "0.0 GB" beside a real size). Returns the total and the parts.
fn sizes_adding_up<const N: usize>(parts: [u64; N]) -> (String, [String; N]) {
    use crate::text::{shown_steps, steps_text};
    let all = parts.iter().copied().fold(0, u64::saturating_add);
    let (div, decimals, unit) = crate::text::bytes_unit(all);
    let part = |x: u64| {
        let t = shown_steps(x, div, decimals);
        if t > 0 || x == 0 {
            steps_text(t, decimals, unit)
        } else {
            crate::text::bytes(x)
        }
    };
    let total = parts
        .iter()
        .map(|x| shown_steps(*x, div, decimals))
        .fold(0, u64::saturating_add);
    (steps_text(total, decimals, unit), parts.map(part))
}

/// The Status card's disk line: the total, what counts toward the cap, and the frames retention
/// never deletes (`labels::is_protected`: reviewed, or with boxes waiting for a decision; not the
/// Train area's "frames to review"), then the images someone put into the folder, which it does not
/// delete either. With frames or images of these kinds the total is the parts' sum (the
/// store's figures of one moment, [`sizes_adding_up`]), not the last walk's folder size.
fn disk_line(s: &Status, c: &CollectConfig) -> String {
    // The cap is binary (GiB, as retention counts it: [`CollectConfig::max_bytes`]); every size
    // is written by the byte rule.
    let cap = format!(
        "the {} GiB limit ({})",
        clean(c.max_gb),
        size(c.max_bytes())
    );
    let u = &s.usage;
    let (kept, own) = (u.protected_frames, u.hand_placed_frames);
    if kept == 0 && own == 0 {
        return format!("{} of {cap}", size(s.summary.bytes));
    }
    let (used, [prunable, protected, placed]) =
        sizes_adding_up([u.prunable_bytes, u.protected_bytes, u.hand_placed_bytes]);
    let mut line = format!("{used} in all: {prunable} toward {cap}");
    if kept > 0 {
        let unit = if kept == 1 { "frame" } else { "frames" };
        line.push_str(&format!(
            ", plus {protected} in {kept} {unit} that are never deleted (reviewed, or with boxes \
             waiting for a decision)"
        ));
    }
    if own > 0 {
        let unit = if own == 1 { "image" } else { "images" };
        line.push_str(&format!(
            ", plus {placed} in {own} {unit} not saved by the collector or an import (put into \
             the folder by hand), never deleted either"
        ));
    }
    line
}

/// The folder under review's counts, as the Train area's strip words them ([`Tally`]); None while
/// its first count runs.
struct ReviewCounts {
    /// Frames to review: unreviewed frames in the Review list.
    to_review: u64,
    /// Unreviewed frames never sent to the Review list.
    not_sent: u64,
    /// The folder under review, when it is not the dataset folder.
    other_folder: Option<String>,
}

/// The page for the config as it is now (call off the async runtime: it may scan the folder).
fn view(state: &AppState, message: Option<String>, error: Option<String>) -> DatasetTemplate {
    let cap = crate::training::capability_now();
    view_on(state, &cap, message, error)
}

/// [`view`] on a machine that can train `cap`.
fn view_on(
    state: &AppState,
    cap: &crate::training::capability::Capability,
    message: Option<String>,
    error: Option<String>,
) -> DatasetTemplate {
    let (c, settings) = {
        let cfg = state.config_read();
        (cfg.collect.clone(), CollectSettings::for_config(&cfg))
    };
    let status = crate::collect::global().status_for(&settings);
    let review_dir = {
        let cfg = state.config_read();
        cfg.collect.resolved_review_dir(&cfg.data_root())
    };
    // An unplugged folder under review is said as such, never counted as "0 in the Review list".
    let review_problem = c.review_folder_problem(&review_dir);
    let review = if review_problem.is_some() {
        None
    } else {
        super::tally_of(&review_dir, std::time::Duration::from_millis(400)).map(|t| ReviewCounts {
            to_review: t.queued_to_review,
            not_sent: t.to_review.saturating_sub(t.queued_to_review),
            other_folder: (review_dir != settings.dir).then(|| review_dir.display().to_string()),
        })
    };
    let health = Health::of(c.enabled, &status, Counts::now());
    let disk_line = disk_line(&status, &c);
    let Status {
        summary,
        disabled,
        folder_problem,
        ..
    } = status;
    let buckets = Bucket::ALL
        .into_iter()
        .map(|b| {
            let bc = c.buckets.get(b);
            BucketRow {
                key: b.as_str(),
                describe: b.describe(),
                enabled: bc.enabled,
                rate: clean(bc.rate),
                interval: bc.per_camera_min_interval_s,
                night_interval: (b == Bucket::Empty).then(|| NightRow {
                    value: bc
                        .night_interval_s
                        .map(|n| n.to_string())
                        .unwrap_or_default(),
                    effective: bc.night_interval(b),
                }),
                saved: SCENES.iter().map(|s| summary.count(s, b)).sum(),
            }
        })
        .collect();
    let zone = crate::clock::zone();
    let scenes = SCENES
        .into_iter()
        .map(|s| SceneRow {
            scene: s,
            counts: Bucket::ALL.iter().map(|b| summary.count(s, *b)).collect(),
        })
        .collect();
    let cameras = summary
        .by_camera
        .iter()
        .map(|(name, t)| CameraRow {
            name: name.clone(),
            frames: t.frames,
            size: size(t.bytes),
            newest: zone.display_stored(&t.newest),
        })
        .collect();
    let groups = Bucket::ALL
        .into_iter()
        .filter_map(|b| {
            let list = summary.newest.get(&b)?;
            let thumbs: Vec<Thumb> = list
                .iter()
                .map(|f| {
                    let q = encode_uri_component(&f.rel);
                    let labels = if f.labels.is_empty() {
                        "no detections".to_string()
                    } else {
                        f.labels.join(", ")
                    };
                    Thumb {
                        rel: f.rel.clone(),
                        image_url: format!("/v1/dataset/image?path={q}"),
                        sidecar_url: format!("/v1/dataset/sidecar?path={q}"),
                        caption: format!(
                            "{} \u{b7} {} \u{b7} {} \u{b7} {labels}",
                            zone.display_stored(&f.timestamp),
                            f.camera,
                            f.scene
                        ),
                    }
                })
                .collect();
            (!thumbs.is_empty()).then(|| ThumbGroup {
                key: b.as_str(),
                describe: b.describe(),
                thumbs,
            })
        })
        .collect();
    DatasetTemplate {
        page: Page::new("collect"),
        tab: crate::server::train::COLLECT,
        tab_title: crate::server::train::tab_title(crate::server::train::COLLECT),
        message,
        error,
        enabled: c.enabled,
        no_training: cap.no_training_note(),
        dir: settings.dir.display().to_string(),
        dir_setting: c
            .dir
            .as_ref()
            .map(|d| d.display().to_string())
            .unwrap_or_default(),
        frames: summary.frames,
        max_gb: clean(c.max_gb),
        max_age_days: c.max_age_days,
        dedup_hamming: c.dedup_hamming,
        dedup_mode: c.dedup_mode.as_str(),
        near_margin: clean(c.buckets.near_margin()),
        disabled,
        folder_problem,
        disk_line,
        drops: health
            .counts
            .dropped
            .iter()
            .filter(|d| d.count > 0)
            .cloned()
            .collect(),
        health,
        review,
        review_problem,
        imports: {
            let mut v = crate::training::import::write::read_imports(&settings.dir);
            v.reverse();
            v.truncate(20);
            v
        },
        bucket_names: Bucket::ALL.iter().map(|b| b.as_str()).collect(),
        buckets,
        scenes,
        labels: label_rows(&summary),
        cameras,
        groups,
    }
}

/// `GET /train/collect`.
pub(in crate::server) async fn page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || render(&view(&state, None, None))).await
}

/// `POST /train/collect/settings`: the toggles and limits.
pub(in crate::server) async fn settings(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let fields = parse(&body);
        if let Err(e) = check_changed_dir(&state, &fields) {
            return render(&view(&state, None, Some(format!("Not saved: {e}"))));
        }
        let result = save_config(&state, "dataset page", |c| {
            apply_form(&mut c.collect, &fields)?;
            c.collect.validate(&c.data_root())
        });
        match result {
            Ok(msg) => render(&view(&state, Some(msg), None)),
            Err(e) => render(&view(&state, None, Some(format!("Not saved: {e:#}")))),
        }
    })
    .await
}

/// The folder rules of web edits ([`crate::config::check_folder_edit`]) for the dataset folder of
/// the settings form (`dir`) when it changes; [`apply_form`] stores it and
/// [`CollectSettings::validate`] checks its syntax, as before. Any folder the rules allow is
/// fine, also one outside the file browser's roots (a headless server's `/srv/x`). Absent, empty
/// (back to the default) or the saved value: nothing to check.
fn check_changed_dir(state: &AppState, fields: &[(String, String)]) -> Result<(), String> {
    const KEY: &str = "dataset folder";
    let Some(raw) = value(fields, "dir").filter(|v| !v.is_empty()) else {
        return Ok(());
    };
    let config = state.config_read().clone();
    if config
        .collect
        .dir
        .as_ref()
        .is_some_and(|d| d.as_os_str() == raw)
    {
        return Ok(());
    }
    let root = config.data_root();
    let p = if crate::config::is_absolute_path_text(raw) {
        std::path::PathBuf::from(raw)
    } else {
        root.join(raw)
    };
    crate::config::check_folder_edit(KEY, &p, &root).map_err(|e| format!("{e:#}"))
}

/// `POST /train/collect/review`: queue the checked frames (`frame=<rel>`, repeated) for review.
pub(in crate::server) async fn review(
    State(state): State<Arc<AppState>>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let rels: Vec<String> = parse(&body)
            .into_iter()
            .filter(|(k, _)| k == "frame")
            .map(|(_, v)| v)
            .collect();
        let settings = CollectSettings::for_config(&state.config_read());
        if rels.is_empty() {
            return render(&view(
                &state,
                None,
                Some("No frame selected: tick the frames to send to review first.".into()),
            ));
        }
        if let Some(p) = settings.folder_problem() {
            return render(&view(&state, None, Some(format!("Nothing queued: {p}"))));
        }
        let dir = settings.dir;
        match layout::append_review(&dir, &rels) {
            Ok(q) => {
                let gone = q.gone_text();
                if let Some(gone) = gone.as_ref().filter(|_| q.queued() == 0) {
                    return render(&view(
                        &state,
                        None,
                        Some(format!("Nothing queued: {gone}.")),
                    ));
                }
                render(&view(
                    &state,
                    Some(format!(
                        "Queued {} frame(s) for review ({} already queued) in {}.{}",
                        q.added,
                        q.already,
                        dir.join(REVIEW_QUEUE_FILE).display(),
                        gone.map(|g| format!(" {g}.")).unwrap_or_default()
                    )),
                    None,
                ))
            }
            Err(e) => render(&view(&state, None, Some(format!("Nothing queued: {e:#}")))),
        }
    })
    .await
}

/// `POST /train/collect/resume`: re-arm the collector after a disk stop.
pub(in crate::server) async fn resume(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        if crate::collect::global().resume() {
            render(&view(
                &state,
                Some("Collection resumed; it stops again if free space is still low.".into()),
                None,
            ))
        } else {
            render(&view(
                &state,
                None,
                Some("Not resumed: the collector is busy. Press Resume again in a moment.".into()),
            ))
        }
    })
    .await
}

fn not_found() -> Response {
    json_fail(StatusCode::NOT_FOUND, "not a frame of the dataset")
}

/// A frame's file `ext` for `?path=<scene>/<camera>/<date>/<stem>.jpg`.
async fn serve(
    state: Arc<AppState>,
    q: Option<HashMap<String, String>>,
    ext: &'static str,
) -> Response {
    let Some(rel) = q
        .as_ref()
        .and_then(|q| form::field_in(q, "path"))
        .map(str::to_string)
    else {
        return form::missing("path").into_response();
    };
    blocking(move || {
        let (collect, settings, root) = {
            let cfg = state.config_read();
            let root = cfg.data_root();
            (cfg.collect.clone(), CollectSettings::for_config(&cfg), root)
        };
        let dirs = [collect.resolved_review_dir(&root), settings.dir.clone()];
        let Some(r) = layout::parse_rel(&rel).filter(|_| rel.ends_with(".jpg")) else {
            return not_found();
        };
        let wanted = if ext == "jpg" { r.jpg() } else { r.json() };
        // The Review tab's folder first (an import saved elsewhere), then the dataset folder.
        let Some(path) = dirs.iter().find_map(|d| layout::resolve(d, &wanted, ext)) else {
            return collect
                .review_folder_problem(&dirs[0])
                .or_else(|| settings.folder_problem())
                .map_or_else(not_found, crate::server::review::folder_unavailable);
        };
        match std::fs::read(&path) {
            Ok(bytes) => {
                let ctype = if ext == "jpg" {
                    "image/jpeg"
                } else {
                    "application/json"
                };
                (
                    [
                        (header::CONTENT_TYPE, ctype),
                        (header::CACHE_CONTROL, "private, max-age=600"),
                    ],
                    bytes,
                )
                    .into_response()
            }
            Err(_) => not_found(),
        }
    })
    .await
}

/// `GET /v1/dataset/image?path=...`.
pub(in crate::server) async fn image(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    serve(state, query.ok().map(|Query(q)| q), "jpg").await
}

/// `GET /v1/dataset/sidecar?path=...` (the frame's `.jpg` path; answers its `.json`).
pub(in crate::server) async fn sidecar(
    State(state): State<Arc<AppState>>,
    query: Result<Query<HashMap<String, String>>, QueryRejection>,
) -> Response {
    serve(state, query.ok().map(|Query(q)| q), "json").await
}

/// `GET /v1/dataset`: the settings, the summary, why collection stopped on its own (`disabled`),
/// why the folder is not available (`folder_problem`: the counts are then unknown, not 0), how much is protected
/// (`usage`) and whether collection works (`collection`, [`Health`]).
pub(in crate::server) async fn json(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let (c, settings) = {
            let cfg = state.config_read();
            (cfg.collect.clone(), CollectSettings::for_config(&cfg))
        };
        let s = crate::collect::global().status_for(&settings);
        let queued = layout::read_review(&settings.dir.join(REVIEW_QUEUE_FILE)).len();
        let health = Health::of(c.enabled, &s, Counts::now());
        Json(serde_json::json!({
            "success": true,
            "enabled": c.enabled,
            "dir": settings.dir,
            "settings": c,
            "disabled": s.disabled.or_else(|| s.folder_problem.clone().filter(|_| c.enabled)),
            "folder_problem": s.folder_problem,
            "review_queue": queued,
            "summary": s.summary,
            "usage": s.usage,
            "collection": health,
        }))
        .into_response()
    })
    .await
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
