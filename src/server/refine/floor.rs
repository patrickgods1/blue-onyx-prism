//! The Too small card of the Refine tab (admin only; `assets/train-refine.js`): what the size floor
//! (`collect.size_floor`, [`SizeFloor`]) does to the reviewed frames, the floor's and the ignore
//! mode's settings, and the one rule that writes boxes. Four routes:
//!
//! - `GET /v1/refine/floor?px=&input=`: what a floor would do, for the saved floor with no query or
//!   for the values in the query (a preview before saving; both are needed and checked with
//!   [`SizeFloor::validate`], 400 otherwise). `counts` ([`export::floor_counts`] over the reviewed
//!   frames: per class the training boxes, those under the floor and what is left) and `pending`
//!   ([`bulk::bulk_resolve_small`] as a dry run: the pending proposals the rule would hide) are
//!   null / zero when no floor is shown; `restorable` ([`bulk::bulk_restore_small`] as a dry run
//!   with the **saved** floor, or none when off) counts the size floor dismissals a restore gives
//!   back. The walks run off the async workers and are kept 60 s per folder, class list, shown and
//!   saved floor, at most [`KEEP`] answers; a floor save and the rule's apply drop them.
//!   `suggested` is the input size of the last dataset check's recipe, else the newest finished
//!   training run's, else 384, with 10 px (the measured knee: under 8 px such objects were found 6%
//!   of the time at 384).
//! - `POST /v1/refine/size-floor` `{px, input}` or `{off: true}`: saves `collect.size_floor`
//!   through [`save_setting`], like the static cap. Accepted and added labels never change for it:
//!   it applies at the next export and in the dataset check; only the rule below writes.
//! - `POST /v1/refine/ignore-mode` `{mode: "background" | "drop-frame"}`: saves `training.ignore`
//!   (what a training frame with ignore regions becomes), read by the next training run.
//! - `POST /v1/refine/resolve-small` `{dry_run?, limit?, restore?}`: [`bulk::bulk_resolve_small`]
//!   with the **saved** floor over the unreviewed frames of the folder under review (the queue and
//!   the index files): pending model and auto-labeler boxes under it are dismissed (`reason:
//!   size_floor`, [`bulk::SIZE_FLOOR_REASON`]: hidden, no ignore region, no person's decision).
//!   Human, moved, unsure and audit boxes, reviewed and skipped frames are never touched, and a frame
//!   keeps its status. With `restore: true` it runs [`bulk::bulk_restore_small`] instead (no saved
//!   floor needed): the dismissals the saved floor (or none, when off) no longer covers go back to
//!   pending. A dry run counts what an apply on the unchanged folder does; at most `limit` frames
//!   (500) are written per call.

use crate::collect::labels::SizeFloor;
use crate::collect::labels::bulk;
use crate::collect::labels::export::{self, FloorCounts};
use crate::collect::labels::queue::{Filters, QueueSource};
use crate::collect::labels::{MAX_FLOOR_INPUT, MAX_FLOOR_PX, MIN_FLOOR_INPUT, MIN_FLOOR_PX};
use crate::config::Config;
use crate::server::answer::{json_body, json_fail};
use crate::server::refine::{label_files_changed, recall_report};
use crate::server::review::{folder_unavailable, push_failed, push_past_limit, review_ctx};
use crate::server::walk_cache::{WalkCache, wanted_key};
use crate::server::{AppState, blocking, save_config, train::runs};
#[cfg(test)]
use crate::sync::LockExt;
use crate::training::dataset::IgnoreMode;
use crate::training::service::RunState;
use axum::Json;
use axum::body::Bytes;
use axum::extract::rejection::BytesRejection;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

/// Frames the rule writes at most per call (also its default).
pub(in crate::server) const RESOLVE_LIMIT: usize = 500;
/// How long a walk's answer is kept.
const KEEP_FOR: Duration = Duration::from_secs(60);
/// Most answers kept at once (folders x class lists x floors).
const KEEP: usize = 8;
/// The suggested floor's `px`: under about 10 px at the model's input no model finds an object
/// reliably (`SizeFloor` docs).
const SUGGESTED_PX: f32 = 10.0;
/// The suggested `input` when no check or training run says one.
const SUGGESTED_INPUT: u32 = 384;

/// `floor` as the page reads it: `px` rounded to two decimals (an f32 widened to f64 would print
/// as 7.300000190734863).
fn floor_json(f: SizeFloor) -> serde_json::Value {
    serde_json::json!({
        "px": (f64::from(f.px) * 100.0).round() / 100.0,
        "input": f.input,
    })
}

fn floor_opt(f: Option<SizeFloor>) -> serde_json::Value {
    f.map_or(serde_json::Value::Null, floor_json)
}

// ---------------------------------------------------------------------------------------------
// The walk and its cache

/// What one walk knows about a floor.
pub(in crate::server) struct Computed {
    /// None with no floor shown.
    counts: Option<FloorCounts>,
    /// Pending proposals the rule would dismiss under the shown floor, and the unreviewed frames
    /// they are on.
    pending_boxes: usize,
    pending_frames: usize,
    /// Size floor dismissals the saved floor (or none) no longer covers: what a restore gives back.
    restorable_boxes: usize,
    restorable_frames: usize,
}

/// The filters of the rule: every unreviewed frame of the folder (the queue and the index files),
/// the wanted classes for a frame never opened (its pre-fill).
fn rule_filters(classes: &[String], hidden: &[String]) -> Filters {
    Filters {
        source: QueueSource::All,
        wanted: Some((classes.to_vec(), hidden.to_vec())),
        ..Filters::default()
    }
}

/// The walks of one answer: `shown` (the floor asked for or saved; None = none) and `saved` (what a
/// restore compares with; None = off).
fn compute(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    shown: Option<SizeFloor>,
    saved: Option<SizeFloor>,
) -> Computed {
    let filters = rule_filters(classes, hidden);
    let (counts, pending) = match shown {
        Some(floor) => (
            Some(export::floor_counts(dir, classes, floor)),
            bulk::bulk_resolve_small(dir, &filters, floor, true, 1),
        ),
        None => (None, bulk::BulkOutcome::default()),
    };
    let back = bulk::bulk_restore_small(dir, &filters, saved, true, 1);
    Computed {
        counts,
        pending_boxes: pending.boxes,
        pending_frames: pending.eligible,
        restorable_boxes: back.boxes,
        restorable_frames: back.eligible,
    }
}

/// A floor as part of a cache key (`-` for none).
fn key_of(f: Option<SizeFloor>) -> String {
    f.map_or_else(|| "-".into(), |f| format!("{}@{}", f.px.to_bits(), f.input))
}

/// The walks' answers of the process per folder, class list and floor; a test makes its own, so
/// other tests clearing the process's cannot touch it. No stamp: nothing outside the files and the
/// key changes a floor's answer. Dropped by a floor save and by
/// [`crate::server::refine::label_files_changed`].
pub(in crate::server) static CACHE: WalkCache<Arc<Computed>> =
    WalkCache::new(KEEP, KEEP_FOR, KEEP_FOR);

/// [`compute`], kept in `cache` [`KEEP_FOR`].
fn computed(
    cache: &WalkCache<Arc<Computed>>,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    shown: Option<SizeFloor>,
    saved: Option<SizeFloor>,
) -> Arc<Computed> {
    let key = format!(
        "{}\u{1f}{}\u{1f}{}",
        wanted_key(dir, classes, hidden),
        key_of(shown),
        key_of(saved)
    );
    cache.get_or_walk(key, "", || {
        Arc::new(compute(dir, classes, hidden, shown, saved))
    })
}

// ---------------------------------------------------------------------------------------------
// GET /v1/refine/floor

/// The input size and where it came from: the recipe of the check whose recall the cards show
/// (the full check's, else the quick check's, [`recall_report`]), else the newest finished training
/// run's, else [`SUGGESTED_INPUT`].
fn suggested_input(state: &AppState, dir: &Path) -> (u32, &'static str) {
    let ok = |n: u32| (MIN_FLOOR_INPUT..=MAX_FLOOR_INPUT).contains(&n);
    if let Some(r) = recall_report(dir)
        && ok(r.recipe.imgsz)
    {
        return (r.recipe.imgsz, "last_check");
    }
    let run = runs::records(state)
        .into_iter()
        .filter(|r| r.state == RunState::Done && ok(r.request.recipe.imgsz))
        .max_by(|a, b| a.created.cmp(&b.created));
    match run {
        Some(r) => (r.request.recipe.imgsz, "last_run"),
        None => (SUGGESTED_INPUT, "default"),
    }
}

/// The floor the query names (None = no query: the saved one), or why it is refused.
fn floor_from_query(q: &BTreeMap<String, String>) -> Result<Option<SizeFloor>, String> {
    let get = |k: &str| q.get(k).map(|v| v.trim()).filter(|v| !v.is_empty());
    let (px, input) = (get("px"), get("input"));
    if px.is_none() && input.is_none() {
        return Ok(None);
    }
    let (Some(px), Some(input)) = (px, input) else {
        return Err("give both px and input, or neither (the saved floor)".into());
    };
    let floor = SizeFloor {
        px: px
            .parse::<f32>()
            .map_err(|_| format!("px: '{px}' is not a number"))?,
        input: input
            .parse::<u32>()
            .map_err(|_| format!("input: '{input}' is not a whole number"))?,
    };
    floor.validate("size floor").map_err(|e| format!("{e:#}"))?;
    Ok(Some(floor))
}

/// The answer of `GET /v1/refine/floor` for `state` and the floor asked for (None = the saved).
fn floor_of(state: &AppState, asked: Option<SizeFloor>) -> serde_json::Value {
    let ctx = review_ctx(state);
    let saved = ctx.size_floor();
    let shown = asked.or(saved);
    let mut v = serde_json::json!({
        "success": true,
        "folder_missing": false,
        "saved": floor_opt(saved),
        "shown": floor_opt(shown),
        "suggested": { "px": SUGGESTED_PX, "input": SUGGESTED_INPUT, "from": "default" },
        "bounds": {
            "px_min": MIN_FLOOR_PX,
            "px_max": MAX_FLOOR_PX,
            "input_min": MIN_FLOOR_INPUT,
            "input_max": MAX_FLOOR_INPUT,
        },
        "counts": null,
        "pending": { "boxes": 0, "frames": 0 },
        "restorable": { "boxes": 0, "frames": 0 },
        "ignore_mode": ctx.config.training.ignore.as_str(),
    });
    let Some(o) = v.as_object_mut() else {
        return v;
    };
    // An unplugged drive is never an empty dataset: nothing is read from it.
    if let Some(why) = ctx.folder_problem() {
        o.insert("folder_missing".into(), true.into());
        o.insert("message".into(), why.into());
        return v;
    }
    let (input, from) = suggested_input(state, &ctx.dir);
    o.insert(
        "suggested".into(),
        serde_json::json!({ "px": SUGGESTED_PX, "input": input, "from": from }),
    );
    let all = computed(&CACHE, &ctx.dir, &ctx.classes, &ctx.hidden, shown, saved);
    o.insert(
        "restorable".into(),
        serde_json::json!({ "boxes": all.restorable_boxes, "frames": all.restorable_frames }),
    );
    let Some(counts) = &all.counts else {
        return v;
    };
    let per_class: Vec<serde_json::Value> = counts
        .boxes
        .iter()
        .map(|(class, boxes)| {
            let under = counts.under.get(class).copied().unwrap_or(0);
            serde_json::json!({
                "class": class,
                "boxes": boxes,
                "under": under,
                "left": boxes.saturating_sub(under),
            })
        })
        .collect();
    o.insert(
        "counts".into(),
        serde_json::json!({
            "frames": counts.frames,
            "frames_with": counts.frames_with,
            "frames_only": counts.frames_only,
            "per_class": per_class,
            "warnings": counts.warnings,
        }),
    );
    o.insert(
        "pending".into(),
        serde_json::json!({ "boxes": all.pending_boxes, "frames": all.pending_frames }),
    );
    v
}

/// `GET /v1/refine/floor`: see the module docs. 400 for a floor out of bounds.
pub(in crate::server) async fn floor(
    State(state): State<Arc<AppState>>,
    Query(q): Query<BTreeMap<String, String>>,
) -> Response {
    let asked = match floor_from_query(&q) {
        Ok(f) => f,
        Err(m) => return json_fail(StatusCode::BAD_REQUEST, format!("Not previewed: {m}")),
    };
    blocking(move || Json(floor_of(&state, asked)).into_response()).await
}

// ---------------------------------------------------------------------------------------------
// The settings routes' save (this card's and the Static objects card's)

/// Save a setting of a card (the size floor, the ignore mode, the static cap) through
/// [`save_config`] with `edit` (which also validates), off the async workers: 200 `{success: true,
/// message, <key>: <value>}` with the key and value `saved` gives (run only once the save went
/// through), or 400 `{success: false, message: "Not saved: <why>"}`.
pub(in crate::server) async fn save_setting(
    state: Arc<AppState>,
    edit: impl FnOnce(&mut Config) -> anyhow::Result<()> + Send + 'static,
    saved: impl FnOnce() -> (&'static str, serde_json::Value) + Send + 'static,
) -> Response {
    blocking(move || match save_config(&state, "refine page", edit) {
        Ok(message) => {
            let (key, value) = saved();
            Json(serde_json::json!({ "success": true, "message": message, key: value }))
                .into_response()
        }
        Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("Not saved: {e:#}")),
    })
    .await
}

// ---------------------------------------------------------------------------------------------
// POST /v1/refine/size-floor and /v1/refine/ignore-mode

/// Body of `POST /v1/refine/size-floor`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FloorBody {
    #[serde(default)]
    px: Option<f32>,
    #[serde(default)]
    input: Option<u32>,
    #[serde(default)]
    off: bool,
}

/// `POST /v1/refine/size-floor` with `{px, input}` or `{off: true}`: see the module docs. 200
/// `{success, message, size_floor}` (`size_floor` null when off), 400 for a floor out of bounds or
/// a body that names both or neither.
pub(in crate::server) async fn size_floor(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: FloorBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    let new = match (b.off, b.px, b.input) {
        (true, None, None) => None,
        (false, Some(px), Some(input)) => {
            let f = SizeFloor { px, input };
            if let Err(e) = f.validate("collect.size_floor") {
                return json_fail(StatusCode::BAD_REQUEST, format!("Not saved: {e:#}"));
            }
            Some(f)
        }
        _ => {
            return json_fail(
                StatusCode::BAD_REQUEST,
                "Not saved: send {\"px\": .., \"input\": ..} to set a floor or {\"off\": true} to \
                 turn it off, not both and not neither.",
            );
        }
    };
    save_setting(
        state,
        move |c| {
            c.collect.size_floor = new;
            c.collect.validate(&c.data_root())
        },
        move || {
            CACHE.forget();
            ("size_floor", floor_opt(new))
        },
    )
    .await
}

/// Body of `POST /v1/refine/ignore-mode`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ModeBody {
    mode: IgnoreMode,
}

/// `POST /v1/refine/ignore-mode` with `{mode}`: saves `training.ignore`. 200 `{success, message,
/// mode}`, 400 for another word.
pub(in crate::server) async fn ignore_mode(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: ModeBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    let mode = b.mode;
    save_setting(
        state,
        move |c| {
            c.training.ignore = mode;
            c.training.validate()
        },
        move || ("mode", mode.as_str().into()),
    )
    .await
}

// ---------------------------------------------------------------------------------------------
// POST /v1/refine/resolve-small

/// Body of `POST /v1/refine/resolve-small`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ResolveBody {
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    limit: Option<usize>,
    /// Give back the size floor dismissals the saved floor (or none) no longer covers, instead.
    #[serde(default)]
    restore: bool,
}

/// `POST /v1/refine/resolve-small` with `{dry_run?, limit?, restore?}`: see the module docs. 200
/// `{success, dry_run, restore, boxes, frames, eligible, failed, failed_count, message}` (`boxes` and
/// `frames`: what a dry run would change over every eligible frame, what an apply changed), 400 for
/// no saved floor (not with `restore`) or a bad field, 503 for an unplugged review folder.
pub(in crate::server) async fn resolve_small(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Response {
    let b: ResolveBody = match json_body(&headers, body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    let limit = b.limit.unwrap_or(RESOLVE_LIMIT);
    if !(1..=RESOLVE_LIMIT).contains(&limit) {
        return json_fail(
            StatusCode::BAD_REQUEST,
            format!("limit: must be between 1 and {RESOLVE_LIMIT}, got {limit}"),
        );
    }
    let (dry_run, restore) = (b.dry_run, b.restore);
    blocking(move || {
        let ctx = review_ctx(&state);
        let saved = ctx.size_floor();
        if saved.is_none() && !restore {
            return json_fail(
                StatusCode::BAD_REQUEST,
                "Not run: no size floor is saved. Set one in the Too small card and save it first.",
            );
        }
        if let Some(why) = ctx.folder_problem() {
            return folder_unavailable(why);
        }
        let dir = &ctx.dir;
        let filters = rule_filters(&ctx.classes, &ctx.hidden);
        let o = match saved {
            Some(floor) if !restore => {
                bulk::bulk_resolve_small(dir, &filters, floor, dry_run, limit)
            }
            _ => bulk::bulk_restore_small(dir, &filters, saved, dry_run, limit),
        };
        let frames = if dry_run { o.eligible } else { o.done_count };
        if !dry_run {
            // Label writes tell the Review index and the repeats cache themselves; the Refine
            // caches are dropped here, all of them (QA-091).
            label_files_changed();
        }
        let mut message = match (restore, o.boxes == 0, dry_run) {
            (false, true, _) => {
                "No pending proposals under the size floor on the unreviewed frames.".to_string()
            }
            (false, false, true) => format!(
                "Would hide {} pending proposal(s) under the size floor on {} unreviewed \
                 frame(s) (the frames stay unreviewed).",
                o.boxes, o.eligible
            ),
            (false, false, false) => format!(
                "Hid {} pending proposal(s) under the size floor on {} unreviewed frame(s): set \
                 aside unseen, not counted as your decisions (i shows them on the Review tab); \
                 the frames stay unreviewed.",
                o.boxes, o.done_count
            ),
            (true, true, _) => {
                "No hidden proposal is waiting for a lower size floor on the unreviewed frames."
                    .to_string()
            }
            (true, false, true) => format!(
                "Would restore {} proposal(s) the size floor no longer covers on {} unreviewed \
                 frame(s) (back to pending).",
                o.boxes, o.eligible
            ),
            (true, false, false) => format!(
                "Restored {} proposal(s) the size floor no longer covers on {} unreviewed \
                 frame(s): pending again, for you to decide on the Review tab.",
                o.boxes, o.done_count
            ),
        };
        push_failed(
            &mut message,
            o.failed_count,
            "frame(s) not changed",
            "review",
        );
        push_past_limit(&mut message, o.eligible, limit, "more frame(s)");
        if !dry_run {
            tracing::info!(
                boxes = o.boxes,
                frames = o.done_count,
                failed = o.failed_count,
                eligible = o.eligible,
                restore,
                "refine: pending proposals under the size floor {}",
                if restore { "restored" } else { "hidden" }
            );
        }
        ctx.bulk_answer(
            &o,
            serde_json::json!({
                "dry_run": dry_run,
                "restore": restore,
                "boxes": o.boxes,
                "frames": frames,
                "eligible": o.eligible,
                "failed": o.failed,
                "failed_count": o.failed_count,
                "message": message,
            }),
        )
    })
    .await
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
