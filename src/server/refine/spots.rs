//! The Static objects card of the Refine tab (admin only; `assets/train-refine.js`): the places
//! where one parked object sits across a camera's frames ([`statics`]), the missing boxes the
//! dataset check found there, and the training cap for them. Three routes:
//!
//! - `GET /v1/refine/spots`: the review folder's spots ([`statics::overview`] over its reviewed
//!   frames, off the async workers, kept 60 s per folder and class list and dropped when a check
//!   starts or ends or a bulk accept writes) with, per spot, its newest labelled frame (`sample`,
//!   `sample_size`, served by `/v1/dataset/image`) and a padded `crop` of it around the box, so the page
//!   can show the place. `open_frames` is left out (the accept route finds the frames itself).
//!   `unreadable` counts the files and folders the walk could not read.
//! - `POST /v1/refine/accept-spot`: every live `add` suggestion lying at one spot (by geometry,
//!   [`statics::Table::spot_of_add`]: the spot id a check stored names a spot of that check's own
//!   table and is not used) scoring `min_score` or more, accepted frame by frame through
//!   [`suggestions::accept`] under the label write lock ([`labels::update`], which also tells the
//!   Review index and the repeats cache). Never a shortcut around `accept`: it replaces unjudged
//!   rejects, refuses a stale suggestion and keeps the frame reviewed; a frame that is no longer
//!   reviewed gets nothing, and a frame a reviewer confirmed empty is left for one-by-one review
//!   (`left_empty`: `accept` would clear the reviewer's "empty"). A dry run runs the same code on
//!   the frames as read and writes nothing, so on an unchanged folder its count is the applied
//!   count; at most `limit` frames (500) are written per call.
//! - `POST /v1/refine/static-cap` `{cap}`: `training.static_cap`, the most frames per spot a
//!   training run keeps of those showing nothing else (0 = off), saved through the one config
//!   writer like the other settings routes.

use crate::collect::labels::bulk::{LISTED, Wanted};
use crate::collect::labels::export::{self, ClassFilter, ExportFrame, SplitConfig};
use crate::collect::labels::refine as suggestions;
use crate::collect::labels::statics::{self, SPOT_IOU, SpotSummary};
use crate::collect::labels::{self, Frame, LabelFile, Status};
use crate::server::answer::{json_body, json_fail};
use crate::server::refine::floor::save_setting;
use crate::server::refine::{label_files_changed, queue_stamp};
use crate::server::review::{folder_unavailable, push_failed, push_past_limit, review_ctx};
use crate::server::walk_cache::{WalkCache, wanted_key};
use crate::server::{AppState, blocking, train::runs};
use crate::training::config::{DEFAULT_STATIC_CAP, MAX_STATIC_CAP};
use axum::Json;
use axum::body::Bytes;
use axum::extract::State;
use axum::extract::rejection::BytesRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// How long a walk's answer is kept.
const KEEP_FOR: Duration = Duration::from_secs(60);
/// Most answers kept at once (folders under review x class lists).
const KEEP: usize = 4;
/// Most spots the listing answers (the busiest first); `totals` always counts all of them.
const MAX_SPOTS: usize = 200;
/// Frames a bulk accept writes at most per call (also its default).
pub(in crate::server) const ACCEPT_LIMIT: usize = 500;
/// Frames the answer names to look at afterwards.
const SAMPLE: usize = 10;
/// The suggestion score from which a bulk accept takes an `add` by default.
const DEFAULT_MIN_SCORE: f32 = 0.5;
/// The crop around a spot's box: this share of the box's size on every side (at least
/// [`CROP_MIN_PAD`] of the frame).
const CROP_PAD: f32 = 0.6;
const CROP_MIN_PAD: f32 = 0.04;

// ---------------------------------------------------------------------------------------------
// The spots of the folder

/// A frame labelled at a spot, to show the place.
#[derive(Debug, Clone, PartialEq)]
struct Sample {
    rel: String,
    width: u32,
    height: u32,
}

/// What one walk of the folder knows.
pub(in crate::server) struct Computed {
    /// The spots of the reviewed frames (what `spots` summarises).
    table: statics::Table,
    spots: Vec<SpotSummary>,
    samples: HashMap<String, Sample>,
    /// Label files, sidecars of reviewed frames and folders that could not be read, and frames that could
    /// not be looked at: they are in no spot.
    unreadable: usize,
}

/// The newest frame (by day, then name) with a training box at each spot of `spots`.
fn newest_samples(
    frames: &[ExportFrame],
    spots: &[SpotSummary],
    wanted: &Wanted<'_>,
) -> HashMap<String, Sample> {
    let mut by_camera: HashMap<&str, Vec<&statics::Spot>> = HashMap::new();
    for s in spots {
        by_camera.entry(&s.spot.camera).or_default().push(&s.spot);
    }
    // spot id -> (day, stem, index of the frame)
    let mut best: HashMap<&str, (&str, &str, usize)> = HashMap::new();
    for (i, f) in frames.iter().enumerate() {
        let Some(list) = by_camera.get(f.rel.camera.as_str()) else {
            continue;
        };
        for b in f.labels.training().filter(|b| !b.is_ignore()) {
            let (Some(class), Some(nb)) = (
                wanted.class_of(&b.label),
                statics::normalised(&b.bbox, f.width, f.height),
            ) else {
                continue;
            };
            for spot in list {
                if spot.iou_with(class, &nb, SPOT_IOU).is_none() {
                    continue;
                }
                let key = (f.rel.date.as_str(), f.rel.stem.as_str());
                let entry = best.entry(spot.id.as_str()).or_insert((key.0, key.1, i));
                if key > (entry.0, entry.1) {
                    *entry = (key.0, key.1, i);
                }
            }
        }
    }
    best.into_iter()
        .filter_map(|(id, (_, _, i))| {
            let f = frames.get(i)?;
            Some((
                id.to_string(),
                Sample {
                    rel: f.rel.jpg(),
                    width: f.width,
                    height: f.height,
                },
            ))
        })
        .collect()
}

/// A fresh walk of the reviewed frames of `dir`.
fn compute(dir: &Path, classes: &[String], hidden: &[String]) -> Computed {
    let wanted = Wanted { classes, hidden };
    let sel = export::reviewed_frames_filtered(
        dir,
        classes,
        &SplitConfig::default(),
        &ClassFilter::default(),
    );
    let (table, spots) = statics::overview_table(&sel.frames, &wanted);
    let samples = newest_samples(&sel.frames, &spots, &wanted);
    Computed {
        table,
        spots,
        samples,
        unreadable: sel.unreadable_frames + sel.unseen_frames + sel.unreadable_folders,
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

/// The box `b` (normalised) with a margin, clamped to the frame: what the page shows of the place.
fn crop_of(b: &[f32; 4]) -> [f32; 4] {
    let pad = |size: f32| (size * CROP_PAD).max(CROP_MIN_PAD);
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    [
        (b[0] - pad(w)).max(0.0),
        (b[1] - pad(h)).max(0.0),
        (b[2] + pad(w)).min(1.0),
        (b[3] + pad(h)).min(1.0),
    ]
}

fn spot_json(s: &SpotSummary, sample: Option<&Sample>) -> serde_json::Value {
    let mut v = serde_json::to_value(s).unwrap_or_default();
    if let Some(o) = v.as_object_mut() {
        o.remove("open_frames");
        o.insert("crop".into(), serde_json::json!(crop_of(&s.spot.bbox)));
        o.insert(
            "sample".into(),
            sample
                .map(|x| x.rel.clone())
                .map_or(serde_json::Value::Null, Into::into),
        );
        o.insert(
            "sample_size".into(),
            sample.map_or(serde_json::Value::Null, |x| {
                serde_json::json!([x.width, x.height])
            }),
        );
    }
    v
}

/// `training.static_cap` and its bounds, for the card's setting.
fn cap_bits(state: &AppState) -> serde_json::Value {
    serde_json::json!({
        "static_cap": state.config_read().training.static_cap,
        "static_cap_default": DEFAULT_STATIC_CAP,
        "static_cap_max": MAX_STATIC_CAP,
    })
}

/// The answer of `GET /v1/refine/spots` for `state`.
fn spots_of(state: &AppState) -> serde_json::Value {
    let ctx = review_ctx(state);
    let mut v = serde_json::json!({
        "success": true,
        "folder_missing": false,
        "spots": [],
        "truncated": false,
        "totals": { "spots": 0, "labelled_boxes": 0, "open_adds": 0 },
        "unreadable": 0,
    });
    if let (Some(o), Some(c)) = (v.as_object_mut(), cap_bits(state).as_object()) {
        o.extend(c.clone());
    }
    let Some(o) = v.as_object_mut() else {
        return v;
    };
    // An unplugged drive is never an empty dataset: nothing is read from it.
    if let Some(why) = ctx.folder_problem() {
        o.insert("folder_missing".into(), true.into());
        o.insert("message".into(), why.into());
        return v;
    }
    let stamp = queue_stamp(&runs::tasks(state));
    let all = computed(&CACHE, &ctx.dir, &ctx.classes, &ctx.hidden, &stamp);
    let mut order: Vec<&SpotSummary> = all.spots.iter().collect();
    // Where boxes are missing first, then the biggest places.
    order.sort_by(|a, b| {
        b.open_adds
            .cmp(&a.open_adds)
            .then(b.spot.frames.cmp(&a.spot.frames))
            .then(a.spot.id.cmp(&b.spot.id))
    });
    o.insert(
        "totals".into(),
        serde_json::json!({
            "spots": all.spots.len(),
            "labelled_boxes": all.spots.iter().map(|s| s.labelled).sum::<usize>(),
            "open_adds": all.spots.iter().map(|s| s.open_adds).sum::<usize>(),
        }),
    );
    o.insert("truncated".into(), (order.len() > MAX_SPOTS).into());
    o.insert("unreadable".into(), all.unreadable.into());
    o.insert(
        "spots".into(),
        order
            .into_iter()
            .take(MAX_SPOTS)
            .map(|s| spot_json(s, all.samples.get(&s.spot.id)))
            .collect::<Vec<_>>()
            .into(),
    );
    v
}

/// `GET /v1/refine/spots`: see the module docs.
pub(in crate::server) async fn spots(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || Json(spots_of(&state)).into_response()).await
}

// ---------------------------------------------------------------------------------------------
// POST /v1/refine/accept-spot

/// Body of `POST /v1/refine/accept-spot`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AcceptBody {
    spot: String,
    #[serde(default)]
    min_score: Option<f32>,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    limit: Option<usize>,
}

/// What an accept did (or, in a dry run, would do).
#[derive(Debug, Default, PartialEq, Eq)]
struct Outcome {
    /// Boxes added (the frames' first `limit` with something to add).
    accepted: usize,
    /// Frames written (a dry run: that would be).
    frames: usize,
    /// Frames with something to add, also past the limit.
    eligible: usize,
    /// Live `add`s of the spot under the minimum score, left for one-by-one review.
    below_score: usize,
    /// Reviewed frames a reviewer confirmed empty with a live `add` at the spot: left for
    /// one-by-one review (an accept would end their "empty").
    left_empty: usize,
    /// Frames that changed between the look and the write (nothing left to add): passed over.
    stale: usize,
    /// The first frames not changed, `<frame>: <why>`.
    failed: Vec<String>,
    failed_count: usize,
    /// The frames written (a dry run: that would be), in the order of the walk.
    written: Vec<String>,
}

/// What [`accept_at_spot`] did to one frame.
#[derive(Debug, Default, PartialEq, Eq)]
struct AtSpot {
    /// Boxes added.
    added: usize,
    /// Live `add`s at the spot left: under `min`, or no longer fitting once the others were added.
    left: usize,
    /// Live `add`s at the spot on a frame confirmed empty, all left (nothing added there).
    on_empty: usize,
}

/// The spot of a bulk accept: its id in `table` (the folder's spots now), and the frame's place.
#[derive(Clone, Copy)]
struct Place<'a> {
    table: &'a statics::Table,
    id: &'a str,
}

/// Accept the live `add`s at spot `p` of `f` (a frame at `at`) that score `min` or more, through
/// [`suggestions::accept`]; only on a reviewed frame, never on one a reviewer confirmed empty
/// ([`AtSpot::on_empty`]: one by one, a reviewer looks at the frame; in bulk about 1 in 10 such
/// suggestions would put a wrong box on a frame somebody said was empty).
fn accept_at_spot(
    f: &mut LabelFile,
    p: Place<'_>,
    at: statics::FrameAt<'_>,
    wanted: &Wanted<'_>,
    min: f32,
) -> AtSpot {
    if f.status != Status::Reviewed {
        return AtSpot::default();
    }
    let live = |f: &LabelFile| statics::live_adds_at(f, p.table, at, p.id, wanted);
    if f.empty_confirmed {
        return AtSpot {
            on_empty: live(f).len(),
            ..AtSpot::default()
        };
    }
    let mut added = 0;
    // Highest index first: an accept removes its suggestion, so the lower ones stay valid.
    for i in live(f) {
        let strong = f
            .refine
            .get(i)
            .and_then(|s| s.score)
            .is_some_and(|s| s >= min);
        if strong && suggestions::accept(f, i, Some(wanted)) {
            added += 1;
        }
    }
    AtSpot {
        added,
        left: live(f).len(),
        on_empty: 0,
    }
}

/// [`accept_at_spot`] over the frames `spot` lists as open in a fresh walk of `dir`: see the
/// module docs. `limit` frames are written at most. None when the walk finds no such spot.
fn accept_spot(
    dir: &Path,
    wanted: &Wanted<'_>,
    spot: &str,
    min: f32,
    limit: usize,
    dry_run: bool,
) -> Option<Outcome> {
    let all = compute(dir, wanted.classes, wanted.hidden);
    let found = all.spots.iter().find(|s| s.spot.id == spot)?;
    let place = Place {
        table: &all.table,
        id: spot,
    };
    let camera = found.spot.camera.as_str();
    let mut out = Outcome::default();
    let mut todo: Vec<(&statics::OpenFrame, usize)> = Vec::new();
    for open in &found.open_frames {
        let rel = &open.rel;
        let at = statics::FrameAt {
            camera,
            width: open.width,
            height: open.height,
        };
        let read = Frame::resolve(dir, rel)
            .ok_or_else(|| "the frame is gone".to_string())
            .and_then(|fr| {
                labels::read(&fr.labels)
                    .map_err(|e| format!("{e:#}"))?
                    .ok_or_else(|| "the label file is gone".to_string())
            });
        let mut f = match read {
            Ok(f) => f,
            Err(why) => {
                out.failed_count += 1;
                if out.failed.len() < LISTED {
                    out.failed.push(format!("{rel}: {why}"));
                }
                continue;
            }
        };
        // On the file as read: the dry run's answer, and the frames worth a write.
        let did = accept_at_spot(&mut f, place, at, wanted, min);
        out.below_score += did.left;
        out.left_empty += usize::from(did.on_empty > 0);
        if did.added > 0 {
            todo.push((open, did.added));
        }
    }
    out.eligible = todo.len();
    todo.truncate(limit);
    if dry_run {
        out.accepted = todo.iter().map(|(_, n)| n).sum();
        out.frames = todo.len();
        out.written = todo.iter().map(|(o, _)| o.rel.clone()).collect();
        return Some(out);
    }
    for (open, _) in todo {
        let rel = open.rel.as_str();
        let at = statics::FrameAt {
            camera,
            width: open.width,
            height: open.height,
        };
        let Some(fr) = Frame::resolve(dir, rel) else {
            out.failed_count += 1;
            if out.failed.len() < LISTED {
                out.failed.push(format!("{rel}: the frame is gone"));
            }
            continue;
        };
        let mut added = 0;
        // Judged again under the write lock: the file may have changed since it was read above.
        let r = labels::update(&fr.labels, |cur| {
            let Some(mut f) = cur else {
                return Ok(None);
            };
            added = accept_at_spot(&mut f, place, at, wanted, min).added;
            Ok((added > 0).then_some(f))
        });
        match r {
            Ok(true) => {
                out.accepted += added;
                out.frames += 1;
                out.written.push(rel.to_string());
            }
            Ok(false) => out.stale += 1,
            Err(e) => {
                out.failed_count += 1;
                if out.failed.len() < LISTED {
                    out.failed.push(format!("{rel}: {e:#}"));
                }
            }
        }
    }
    Some(out)
}

/// Up to `n` of `list` spread over it (the walk lists frames by day, so over the days).
fn spread(list: &[String], n: usize) -> Vec<String> {
    if list.len() <= n {
        return list.to_vec();
    }
    (0..n)
        .filter_map(|i| list.get(i * list.len() / n).cloned())
        .collect()
}

fn score_text(min: f32) -> String {
    let t = format!("{min:.2}");
    t.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// `POST /v1/refine/accept-spot` with `{spot, min_score?, dry_run?, limit?}`: see the module docs.
/// 200 `{success, dry_run, spot, min_score, accepted, frames, eligible, below_score, left_empty,
/// stale, failed, failed_count, sample, message}`; 400 for a bad field, 404 for a spot the reviewed frames
/// do not have (it may have moved with a label change: the card reloads), 503 for an unplugged
/// review folder.
pub(in crate::server) async fn accept_spot_route(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: AcceptBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    let min = b.min_score.unwrap_or(DEFAULT_MIN_SCORE);
    if !(0.0..=1.0).contains(&min) {
        return json_fail(
            StatusCode::BAD_REQUEST,
            format!("min_score: must be between 0 and 1, got {min}"),
        );
    }
    let limit = b.limit.unwrap_or(ACCEPT_LIMIT);
    if !(1..=ACCEPT_LIMIT).contains(&limit) {
        return json_fail(
            StatusCode::BAD_REQUEST,
            format!("limit: must be between 1 and {ACCEPT_LIMIT}, got {limit}"),
        );
    }
    if b.spot.trim().is_empty() || b.spot.len() > suggestions::MAX_SPOT_LEN {
        return json_fail(
            StatusCode::BAD_REQUEST,
            "spot: name a spot of the list (its id)",
        );
    }
    let dry_run = b.dry_run;
    blocking(move || {
        let ctx = review_ctx(&state);
        if let Some(why) = ctx.folder_problem() {
            return folder_unavailable(why);
        }
        let Some(o) = accept_spot(&ctx.dir, &ctx.wanted(), &b.spot, min, limit, dry_run) else {
            return json_fail(
                StatusCode::NOT_FOUND,
                "No static spot with this id on the reviewed frames: a label change can move or \
                 drop a spot. Reload the card and choose again.",
            );
        };
        if !dry_run {
            // Label writes tell the Review index and the repeats cache themselves; the Refine
            // caches are dropped here, all of them (QA-091).
            label_files_changed();
        }
        let weak = score_text(min);
        let mut message = if dry_run {
            format!(
                "Would add {} box(es) on {} frame(s) at this spot (score {weak} or more).",
                o.accepted, o.frames
            )
        } else {
            format!(
                "Added {} box(es) on {} frame(s) at this spot (score {weak} or more; the frames \
                 stay reviewed).",
                o.accepted, o.frames
            )
        };
        if o.below_score > 0 {
            message.push_str(&format!(
                " {} weaker suggestion(s) stay for one-by-one review.",
                o.below_score
            ));
        }
        if o.left_empty > 0 {
            message.push_str(&format!(
                " {} frame(s) confirmed empty are left for one-by-one review.",
                o.left_empty
            ));
        }
        if o.stale > 0 {
            message.push_str(&format!(
                " {} frame(s) changed meanwhile and were passed over.",
                o.stale
            ));
        }
        push_failed(
            &mut message,
            o.failed_count,
            "frame(s) not changed",
            "review",
        );
        push_past_limit(&mut message, o.eligible, limit, "more frame(s)");
        if !dry_run {
            tracing::info!(
                spot = %b.spot,
                accepted = o.accepted,
                frames = o.frames,
                failed = o.failed_count,
                below = o.below_score,
                "refine: static spot suggestions accepted"
            );
        }
        Json(serde_json::json!({
            "success": true,
            "dry_run": dry_run,
            "spot": b.spot,
            "min_score": min,
            "accepted": o.accepted,
            "frames": o.frames,
            "eligible": o.eligible,
            "below_score": o.below_score,
            "left_empty": o.left_empty,
            "stale": o.stale,
            "failed": o.failed,
            "failed_count": o.failed_count,
            "sample": spread(&o.written, SAMPLE),
            "message": message,
        }))
        .into_response()
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// POST /v1/refine/static-cap

/// Body of `POST /v1/refine/static-cap`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct CapBody {
    cap: i64,
}

/// `POST /v1/refine/static-cap` with `{cap}` (0 = off, at most [`MAX_STATIC_CAP`]): saves
/// `training.static_cap` through [`save_setting`]; the next training run reads it. 200 `{success,
/// message, cap}`, 400 for a number out of bounds.
pub(in crate::server) async fn static_cap(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: CapBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    let Some(cap) = usize::try_from(b.cap).ok().filter(|c| *c <= MAX_STATIC_CAP) else {
        return json_fail(
            StatusCode::BAD_REQUEST,
            format!(
                "Not saved: the cap must be a whole number from 0 (off) to {MAX_STATIC_CAP}, got {}",
                b.cap
            ),
        );
    };
    save_setting(
        state,
        move |c| {
            c.training.static_cap = cap;
            c.training.validate()
        },
        move || ("cap", cap.into()),
    )
    .await
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
