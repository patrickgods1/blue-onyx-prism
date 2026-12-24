//! The Review tab (`/train/review`, admin only) and its JSON API over the dataset collector's
//! frames ([`crate::collect::labels`]): `GET /v1/review/next` (the uncertainty-sorted queue
//! with filters and counts), `GET`/`POST /v1/review/labels?frame=` (a frame's label file, or
//! its pre-fill from the sidecar, with its revision; a save naming a stale revision is refused
//! with 409), `POST /v1/review/accept-auto` (bulk accept of frames the auto-labeler's triage
//! settles), `POST /v1/review/reject-low` (bulk reject of the pending auto boxes scoring
//! below a minimum, `reason: low_score`), `POST /v1/review/reject-other-class` (bulk reject of
//! the pending model and auto boxes of unwanted classes, outside `collect.classes` or in
//! `collect.hidden_classes`, `reason: other_class`; aliases renamed to the list's spelling),
//! `POST /v1/review/reject-unwanted-reviewed` (the accepted boxes of unwanted classes on
//! reviewed frames, on request), `POST /v1/review/reject-stacked` (the duplicates of stacked
//! boxes on reviewed and unreviewed frames, `reason: duplicate`; overlapping boxes are left to a
//! reviewer, `auto=overlaps`), `POST /v1/review/restore-reopened` (frames a re-label reopened, back
//! to reviewed once nothing is pending), `POST /v1/review/export` (YOLO / COCO / X-AnyLabeling /
//! benchmark set), `POST /v1/review/import` (X-AnyLabeling files), `POST /v1/review/classes`
//! (`collect.classes` and `collect.hidden_classes`; classes that become unwanted have their
//! pending boxes rejected right away), `GET /v1/review/class-catalog` (the class picker's
//! catalog, [`crate::training::autolabel::catalog`]), `POST /v1/review/rescan` (the folder under
//! review read again, and the images no frame of its layout names) and the spot memory
//! ([`labels::spots`]): `GET /v1/review/spots`, `POST /v1/review/spots/parked`, `.../retire` and
//! `.../moved`.
//! Every frame reference goes through
//! [`Frame::resolve`] (404 otherwise); POST bodies are JSON (415 otherwise) with per-route size
//! caps (413); the admin guard and the cross-site check of the router apply. A folder under review
//! that is not there (an unplugged drive) is its own state, `folder_missing: true` with a message
//! ([`ReviewCtx::folder_problem`]: 200 from `/v1/review/next`, 503 where the folder is needed),
//! not an empty dataset.
//!
//! This file holds what the routes share (filter checks, the context of the current config; the
//! JSON answers and body reader are [`super::answer`]'s), the page, the queue (`next`) and a
//! frame's labels; the other routes are split by concern: [`bulk_routes`] (the bulk tools and the
//! overlap check), [`spots`] (the reviewer's history and the spot memory) and [`files`] (export,
//! import, the folder under review, classes);
//! [`steer`] caches what steers the queue from outside its rows (measured recall, parked spots).

mod bulk_routes;
mod files;
#[cfg(test)]
mod order_eval;
mod spots;
mod steer;

pub(super) use bulk_routes::{
    accept_auto, accept_repeats, reject_low, reject_other_class, reject_stacked,
    reject_unwanted_reviewed, restore_reopened, suggest_overlaps,
};
pub(super) use files::{allowed_folder, class_catalog, classes, export, folder, import, rescan};
pub(super) use spots::{
    accept_spot, history, reject_spot, spots, spots_moved, spots_parked, spots_retire,
};

use super::answer::{Answer, Problem, json_body, json_fail};
use super::{AppState, blocking, encode_uri_component, render};
use crate::collect::CollectSettings;
#[cfg(test)]
use crate::collect::labels::bulk::accept_one;
use crate::collect::labels::queue::{Filters, Order};
use crate::collect::labels::{self, Frame, LabelFile, bulk};
use crate::collect::{Bucket, layout};
use crate::server::Shared;
use crate::server::page::Page;
use askama::Template;
use axum::Json;
use axum::body::Bytes;
use axum::extract::DefaultBodyLimit;
use axum::extract::rejection::{BytesRejection, QueryRejection};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{MethodRouter, get, post};
use files::known_dirs;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
#[cfg(test)]
use {super::save_config, files::exports_dir};

/// Largest `POST /v1/review/labels` body.
pub(super) const LABELS_BODY_LIMIT: usize = 256 * 1024;
/// Largest `POST /v1/review/import` body: "Import anyway" names every file it means with its
/// revision, in one request, and an old export can list them all. An entry is under 180 bytes with
/// the longest camera name and stem.
pub(super) const IMPORT_BODY_LIMIT: usize = labels::xany::MAX_IMPORT_FILES * 200;
/// Largest body of the other review POST routes.
pub(super) const SMALL_BODY_LIMIT: usize = 16 * 1024;

fn not_found() -> Response {
    json_fail(StatusCode::NOT_FOUND, "not a frame of the dataset")
}

/// `{"success": true}` with `fields` (an object), as JSON.
fn success(fields: serde_json::Value) -> Response {
    let mut v = fields;
    if let Some(o) = v.as_object_mut() {
        o.insert("success".into(), true.into());
    }
    Json(v).into_response()
}

/// The answer of a route that needs the folder under review while it is unavailable.
pub(super) fn folder_unavailable(message: String) -> Response {
    (
        StatusCode::SERVICE_UNAVAILABLE,
        Json(serde_json::json!({ "success": false, "folder_missing": true, "message": message })),
    )
        .into_response()
}

fn query_map(
    q: Result<Query<BTreeMap<String, String>>, QueryRejection>,
) -> BTreeMap<String, String> {
    q.map(|Query(m)| m).unwrap_or_default()
}

/// The zone the review routes read `date_from` / `time_from` / `date_to` / `time_to` and `dates`
/// in: the configured `timezone`, from the service's config rather than the process-wide copy
/// ([`crate::clock::zone`], the same zone: set from the config at start and on every change), so
/// an answer and the walk a test compares it with read one zone whatever another test sets.
fn review_zone(state: &AppState) -> crate::clock::Zone {
    state.config_read().timezone
}

/// The queue filters of `q` ([`Filters::from_query_in`], the times in `zone`), or 400.
fn filters(q: &BTreeMap<String, String>, zone: crate::clock::Zone) -> Result<Filters, Problem> {
    Filters::from_query_in(q, zone).map_err(|e| (StatusCode::BAD_REQUEST, e))
}

/// The filters of a bulk route's body, `[bucket, scene, camera, label, source, date_from,
/// time_from, date_to, time_to]` (None = any; the times in `zone`), with the `fixed` ones the
/// route sets itself (`status`, `auto`), or 400.
fn bulk_filters(
    zone: crate::clock::Zone,
    given: [Option<String>; 9],
    fixed: &[(&str, &str)],
) -> Result<Filters, Problem> {
    let keys = [
        "bucket",
        "scene",
        "camera",
        "label",
        "source",
        "date_from",
        "time_from",
        "date_to",
        "time_to",
    ];
    let mut q: BTreeMap<String, String> = keys
        .into_iter()
        .zip(given)
        .filter_map(|(k, v)| v.map(|v| (k.to_string(), v)))
        .collect();
    for (k, v) in fixed {
        q.insert((*k).to_string(), (*v).to_string());
    }
    filters(&q, zone)
}

/// The most frames a bulk route changes: `given`, else `default`, within
/// 1..=[`ACCEPT_AUTO_MAX_LIMIT`], or 400.
fn bulk_limit(given: Option<usize>, default: usize) -> Result<usize, Problem> {
    let limit = given.unwrap_or(default);
    if (1..=ACCEPT_AUTO_MAX_LIMIT).contains(&limit) {
        Ok(limit)
    } else {
        Err((
            StatusCode::BAD_REQUEST,
            format!("limit: must be between 1 and {ACCEPT_AUTO_MAX_LIMIT}, got {limit}"),
        ))
    }
}

/// Ends a bulk route's `message` with the `failed` frames it could not change, when there are any:
/// `" {failed} {not_done} (listed); {fix} them by hand."`. The words are the route's own
/// (`"frame(s) not changed"`, `"review"`, ...): every message is pinned as it reads.
pub(super) fn push_failed(message: &mut String, failed: usize, not_done: &str, fix: &str) {
    if failed > 0 {
        message.push_str(&format!(
            " {failed} {not_done} (listed); {fix} them by hand."
        ));
    }
}

/// Ends a bulk route's `message` with the `eligible` frames past its `limit`, when there are any:
/// `" {n} {more} beyond the limit of {limit}; run it again."`, `more` in the route's words
/// (`"more frame(s)"`, `"more eligible"`, `"more"`).
pub(super) fn push_past_limit(message: &mut String, eligible: usize, limit: usize, more: &str) {
    if eligible > limit {
        message.push_str(&format!(
            " {} {more} beyond the limit of {limit}; run it again.",
            eligible - limit
        ));
    }
}

/// What a review route reads of the config, from one snapshot ([`review_ctx`]): the class list,
/// the hidden classes, the size floor and the folder of one request never come from two
/// revisions (a `/v1/review/classes` save landing between two reads, QA-238). The Refine tab's
/// routes read the same.
pub(super) struct ReviewCtx {
    /// The config all of it was read from.
    pub(super) config: crate::config_store::ConfigRef,
    /// The folder under review (`collect.review_dir`, else the dataset folder).
    pub(super) dir: PathBuf,
    /// `collect.classes`.
    pub(super) classes: Vec<String>,
    /// `collect.hidden_classes` in the class list's spelling ([`in_list_spelling`]): with
    /// `classes`, what the reviewer wants ([`Self::wanted`]).
    pub(super) hidden: Vec<String>,
    /// The data root.
    root: PathBuf,
}

impl ReviewCtx {
    /// The classes the reviewer wants ([`bulk::Wanted`]).
    pub(super) fn wanted(&self) -> bulk::Wanted<'_> {
        bulk::Wanted {
            classes: &self.classes,
            hidden: &self.hidden,
        }
    }

    /// `collect.size_floor`.
    pub(super) fn size_floor(&self) -> Option<labels::SizeFloor> {
        self.config.collect.size_floor
    }

    /// Why the folder under review cannot be used, as the page words it; None when it can
    /// ([`crate::collect::CollectConfig::review_folder_problem`]: an absent folder is not an
    /// empty dataset).
    pub(super) fn folder_problem(&self) -> Option<String> {
        self.config.collect.review_folder_problem(&self.dir)
    }

    /// The answer of a route that works on the folder under review while it is unavailable
    /// ([`folder_unavailable`]); None when it is there (or still to be made: nothing collected yet).
    /// Every such route asks this before it counts, queues or changes anything, so a missing drive
    /// never reads as "nothing found".
    pub(super) fn require_folder(&self) -> Option<Response> {
        self.folder_problem().map(folder_unavailable)
    }

    /// The answer `fields` of a bulk tool that did (or, dry, counted) `o`. Unless every matching frame
    /// was done, the folder is asked for once more: a drive that went meanwhile reads as frames that
    /// are gone, or that have nothing to change.
    pub(super) fn bulk_answer(&self, o: &bulk::BulkOutcome, fields: serde_json::Value) -> Response {
        let all_done = o.done_count > 0 && o.done_count >= o.eligible;
        match (!all_done).then(|| self.folder_problem()).flatten() {
            None => success(fields),
            Some(why) if o.done_count > 0 => folder_unavailable(format!(
                "{why} {} frame(s) were changed before it went.",
                o.done_count
            )),
            Some(why) => folder_unavailable(why),
        }
    }

    /// [`not_found`], or [`folder_unavailable`] when that is why the folder has no such frame.
    fn no_frame(&self) -> Response {
        self.require_folder().unwrap_or_else(not_found)
    }
}

/// The [`ReviewCtx`] of the current config.
pub(super) fn review_ctx(state: &AppState) -> ReviewCtx {
    let config = state.config_read();
    let root = config.data_root();
    ReviewCtx {
        dir: config.collect.resolved_review_dir(&root),
        classes: config.collect.classes.clone(),
        hidden: in_list_spelling(&config.collect.hidden_classes, &config.collect.classes),
        root,
        config,
    }
}

/// `hidden` with each name in the spelling of the class of `classes` it names (compared as
/// `validate_hidden` does, ASCII case aside), a name of none as it is: a hand-edited config's
/// `BIRD` against class `bird` is served as `bird`, so a page comparing names exactly hides the
/// class from its pickers as it hides its boxes (QA-112).
pub(super) fn in_list_spelling(hidden: &[String], classes: &[String]) -> Vec<String> {
    hidden
        .iter()
        .map(|h| {
            classes
                .iter()
                .find(|c| c.eq_ignore_ascii_case(h.trim()))
                .unwrap_or(h)
                .clone()
        })
        .collect()
}

fn now() -> String {
    crate::collect::utc_rfc3339(std::time::SystemTime::now())
}

#[derive(Template)]
#[template(path = "train/review.html")]
struct ReviewTemplate {
    page: Page,
    tab: &'static str,
    tab_title: &'static str,
    dir: String,
    classes: Vec<String>,
    classes_json: String,
    buckets: Vec<&'static str>,
    scenes: Vec<&'static str>,
    /// The dataset folder (the collector's; the default of the folder under review).
    dataset_dir: String,
    /// `dir` is another folder than the dataset folder.
    custom_dir: bool,
    /// Folders the picker suggests: the dataset folder and where finished imports wrote.
    known_dirs: Vec<String>,
}

/// `GET /train/review`.
pub(super) async fn page(State(state): State<Arc<AppState>>) -> Response {
    blocking(move || {
        let ReviewCtx {
            config,
            dir,
            classes,
            ..
        } = review_ctx(&state);
        let dataset = CollectSettings::for_config(&config).dir;
        render(&ReviewTemplate {
            page: Page::new("review"),
            tab: crate::server::train::REVIEW,
            tab_title: crate::server::train::tab_title(crate::server::train::REVIEW),
            dir: dir.display().to_string(),
            custom_dir: dir != dataset,
            known_dirs: known_dirs(&state, &dataset),
            dataset_dir: dataset.display().to_string(),
            classes_json: serde_json::to_string(&classes).unwrap_or_else(|_| "[]".into()),
            classes,
            buckets: Bucket::ALL.iter().map(|b| b.as_str()).collect(),
            scenes: layout::SCENES.to_vec(),
        })
    })
    .await
}

/// `GET /v1/review/next?bucket=&scene=&camera=&date_from=&time_from=&date_to=&time_to=&label=&status=&source=&auto=&refine_kind=&balance=&order=&after=&then=`
/// (`refine_kind` only with `auto=refine`; `balance` = `class,scene,camera` or some of them puts the
/// least reviewed first; `date_from` / `date_to` = `YYYY-MM-DD` with the optional `time_from` /
/// `time_to` = `HH:MM`, 24-hour, each time only with its date: the frames whose own time, in the
/// configured zone, is from the From minute to the end of the To minute (a To day alone to its
/// end), either end alone unbounded on the other side, [`labels::queue::TimeRange`];
/// [`Filters::from_query`]): the first frame matching the filters in the
/// queue's order (after `after`, the frame shown now, when given; past the last one the first
/// again with `wrapped`). When `after` is not listed (a save just took it out of the filters),
/// `then`, the frame that was next after it, is the answer itself when it is listed, so the
/// position stays where the reviewer was; `then` alone gives the place of the frame on screen
/// ([`labels::queue::next_after`]). With the frame: its position, the counts and the cameras and
/// classes for the filter lists, and `dates: {first, last}` (null without a frame), the first and
/// last frame day in the configured zone of the frames the source, bucket, scene and camera
/// filters keep (before the class, time, status and auto filters), for the date inputs' bounds. The
/// order ([`next_order`]): Recommended by default (the recall
/// need divided by the event rank, in bands, then the most uncertain, [`labels::recommend`],
/// [`labels::need`], steered by [`steer::snapshot`]); `order=uncertain` = the most uncertain
/// first; an `auto=` or `balance=` filter keeps its own order for those two;
/// `order=newest|oldest` sorts by the sidecar time alone (then the path) whatever `auto=` says,
/// and is a 400 with `balance=`.
/// Only this route reads `order`: bulk actions and auto-label runs keep the uncertainty order. A big
/// folder answers from [`labels::index`], with `indexing: {done, total}` while its rows are still
/// coming in; a small one is walked.
pub(super) async fn next(
    State(state): State<Arc<AppState>>,
    query: Result<Query<BTreeMap<String, String>>, QueryRejection>,
) -> Answer {
    let q = query_map(query);
    let mut filters = filters(&q, review_zone(&state))?;
    filters.order = next_order(&q, &filters)?;
    Ok(blocking(move || {
        let ctx = review_ctx(&state);
        let dir = &ctx.dir;
        if filters.order == Order::Recommended {
            // One snapshot for the index and the walk alike.
            filters.steer = Some(steer::snapshot(&state, dir, &ctx.classes, &ctx.hidden));
        }
        filters.wanted = Some((ctx.classes.clone(), ctx.hidden.clone()));
        let after = q.get("after").map(String::as_str).filter(|a| !a.is_empty());
        let then = q.get("then").map(String::as_str).filter(|t| !t.is_empty());
        let found = labels::index::answer(dir, &filters, after, then)
            .unwrap_or_else(|| labels::index::Answer::walk(dir, &filters, after, then));
        let mut answer = serde_json::json!(found);
        if let Some(fields) = answer.as_object_mut() {
            fields.insert("success".into(), true.into());
        }
        if let (Some(message), Some(fields)) = (ctx.folder_problem(), answer.as_object_mut()) {
            fields.insert("folder_missing".into(), true.into());
            fields.insert("message".into(), message.into());
        }
        Json(answer).into_response()
    })
    .await)
}

/// The order `GET /v1/review/next` sorts by: `order` absent, empty or `recommended` is
/// [`Order::Recommended`] unless `f` has an `auto=` or `balance=` filter (those keep their own
/// order, which is the uncertainty order's); `uncertain` is [`Order::Uncertain`]; `newest` /
/// `oldest` are [`Order::Newest`] / [`Order::Oldest`], with an `auto=` filter too (it still
/// narrows the list) but never with `balance=` (two orders: 400); anything else is 400.
fn next_order(q: &BTreeMap<String, String>, f: &Filters) -> Result<Order, Problem> {
    match q.get("order").map(|o| o.trim()).filter(|o| !o.is_empty()) {
        None | Some("recommended") if f.auto.is_none() && f.balance.is_none() => {
            Ok(Order::Recommended)
        }
        None | Some("recommended" | "uncertain") => Ok(Order::Uncertain),
        Some(o @ ("newest" | "oldest")) if f.balance.is_some() => Err((
            StatusCode::BAD_REQUEST,
            format!("order: {o} and balance= are two orders; pick one"),
        )),
        Some("newest") => Ok(Order::Newest),
        Some("oldest") => Ok(Order::Oldest),
        Some(o) => Err((
            StatusCode::BAD_REQUEST,
            format!(
                "order: '{}' is not recommended, uncertain, newest or oldest",
                o.escape_debug()
            ),
        )),
    }
}

fn frame_param(q: &BTreeMap<String, String>) -> Result<String, Problem> {
    q.get("frame")
        .filter(|f| !f.is_empty())
        .cloned()
        .ok_or_else(|| {
            (
                StatusCode::BAD_REQUEST,
                "give `frame` (<scene>/<camera>/<date>/<stem>.jpg)".into(),
            )
        })
}

/// The labels of `classes` and of `file`'s boxes that "Real, parked" may mark
/// ([`labels::statics::may_be_static`]: vehicles and other known inanimate classes; never a
/// person, an animal or a class this build cannot place), each once, as spelled. The page offers
/// the answer for these only; `POST /v1/review/spots/parked` refuses the others.
fn parkable(classes: &[String], file: &LabelFile) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for l in classes.iter().chain(file.boxes.iter().map(|b| &b.label)) {
        if labels::statics::may_be_static(l) && !out.contains(l) {
            out.push(l.clone());
        }
    }
    out
}

/// The labels answer for `frame` (saved, else pre-filled), with the label file's revision
/// (`""` = not saved yet) to send back with a save.
fn labels_answer(
    frame: &Frame,
    classes: &[String],
    hidden: &[String],
    size_floor: Option<labels::SizeFloor>,
    message: Option<String>,
) -> Response {
    let rec = match frame.record() {
        Ok(r) => r,
        Err(e) => return json_fail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    let (saved, revision) = match labels::read_with_revision(&frame.labels) {
        Ok(l) => l,
        Err(e) => return json_fail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    let is_saved = saved.is_some();
    let file = saved.unwrap_or_else(|| labels::prefill(&rec, classes, hidden));
    let version = labels::classes_version(classes);
    let wanted = bulk::Wanted { classes, hidden };
    let live = labels::overlaps::live(&file, Some(&wanted));
    let overlap_live: Vec<usize> = live.iter().map(|l| l.index).collect();
    // The boxes of each live suggestion, indices into `labels.boxes` as served: where two boxes
    // share a position, the page must take the one `live` chose (RR-T9). `overlap_live` stays for
    // an older page.
    let overlap_live_boxes: Vec<serde_json::Value> = live
        .iter()
        .map(|l| serde_json::json!({"index": l.index, "a": l.a, "b": l.b}))
        .collect();
    let refine_live = refine_live(&file, &wanted);
    let parkable = parkable(classes, &file);
    let q = encode_uri_component(&frame.rel.jpg());
    Json(serde_json::json!({
        "success": true,
        "message": message,
        "frame": frame.rel.jpg(),
        "image_url": format!("/v1/dataset/image?path={q}"),
        "sidecar_url": format!("/v1/dataset/sidecar?path={q}"),
        "width": rec.width,
        "height": rec.height,
        "saved": is_saved,
        "revision": revision,
        "stale_classes": is_saved && !file.classes_version.is_empty() && file.classes_version != version,
        "overlap_live": overlap_live,
        "overlap_live_boxes": overlap_live_boxes,
        "refine_live": refine_live,
        "labels": file,
        "classes": classes,
        "hidden": hidden,
        "parkable": parkable,
        "size_floor": size_floor,
        "classes_version": version,
        "record": {
            "id": rec.id,
            "timestamp": rec.timestamp,
            "scene": rec.scene,
            "camera": rec.camera,
            "model": rec.model,
            "device": rec.device,
            "image_name": rec.image_name,
            "threshold": rec.threshold,
            "buckets": rec.buckets,
            "routed_from": rec.routed_from,
            "source": rec.source,
            "provenance": rec.provenance,
        },
    }))
    .into_response()
}

/// The suggestions of the dataset check on `file` a reviewer can act on, as `refine_live` of the
/// labels answer ([`labels::refine::live_json`], which the page's twin is tested against).
fn refine_live(file: &LabelFile, wanted: &bulk::Wanted<'_>) -> Vec<serde_json::Value> {
    labels::refine::live_json(file, Some(wanted))
}

/// `GET /v1/review/labels?frame=<scene>/<camera>/<date>/<stem>.jpg`.
pub(super) async fn labels_get(
    State(state): State<Arc<AppState>>,
    query: Result<Query<BTreeMap<String, String>>, QueryRejection>,
) -> Answer {
    let rel = frame_param(&query_map(query))?;
    Ok(blocking(move || {
        let ctx = review_ctx(&state);
        match Frame::resolve(&ctx.dir, &rel) {
            Some(f) => labels_answer(&f, &ctx.classes, &ctx.hidden, ctx.size_floor(), None),
            None => ctx.no_frame(),
        }
    })
    .await)
}

/// Message of a save refused because the frame changed since the client read it.
pub(super) const CONFLICT_MESSAGE: &str = "This frame changed since you opened it (an auto-label \
     run or another tab saved it). Reload it to see the new boxes; your changes to it were not \
     saved.";

/// Which of the lists the jobs write, and whether `review_pick`, a save's body named at all. A
/// key left out (a script or another client that rebuilds the file from the boxes) keeps the
/// stored value; a key present, even `[]`, is the client's list (the page always sends both), and
/// a `review_pick` present, even `null`, is the client's (the page sends the frame's own).
#[derive(Debug, Default, Deserialize)]
struct SentLists {
    #[serde(default)]
    refine: Option<serde::de::IgnoredAny>,
    #[serde(default)]
    overlap_suggestions: Option<serde::de::IgnoredAny>,
    #[serde(default, deserialize_with = "key_present")]
    review_pick: bool,
}

/// True for a key that is there, whatever its value (`null` too).
fn key_present<'de, D: serde::Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    serde::de::IgnoredAny::deserialize(d).map(|_| true)
}

/// `file` without a `review_pick: random` the frame `rel` cannot have: only a pool frame
/// ([`labels::recommend::in_pool`]) is ever served as a random pick, so a forged or mistaken mark
/// on another frame would put a chosen frame among the random ones. Any other value stays.
fn drop_foreign_pick(file: &mut LabelFile, rel: &str) {
    if file.review_pick == Some(labels::ReviewPick::Random) && !labels::recommend::in_pool(rel) {
        tracing::debug!(frame = %rel, "review save: review_pick random dropped, the frame is not in the random-pick pool");
        file.review_pick = None;
    }
}

impl SentLists {
    /// The keys of `body` (a body that is no JSON object names none: it is refused anyway).
    fn of(body: &[u8]) -> Self {
        serde_json::from_slice(body).unwrap_or_default()
    }

    /// `file` with the `stored` file's lists and `review_pick` in place of those the body left
    /// out (None: there is no stored file, or it did not read).
    fn keep_from(&self, stored: Option<&LabelFile>, file: &mut LabelFile) {
        let Some(stored) = stored else {
            return;
        };
        if self.refine.is_none() {
            file.refine.clone_from(&stored.refine);
        }
        if self.overlap_suggestions.is_none() {
            file.overlap_suggestions
                .clone_from(&stored.overlap_suggestions);
        }
        if !self.review_pick {
            file.review_pick.clone_from(&stored.review_pick);
        }
    }
}

/// What [`save`] wrote.
#[derive(Debug)]
struct Saved {
    file: LabelFile,
    /// Whether the save can change the open count ([`super::refine::save_changes_open`]).
    open_changes: bool,
    /// The copy of the damaged file it replaced ([`labels::Checked::aside`]).
    aside: Option<std::path::PathBuf>,
}

/// A review save of the frame whose label file is `path` (`rel` its image): `file` as sent,
/// completed from the stored file ([`SentLists::keep_from`], [`drop_foreign_pick`]) and checked
/// ([`labels::normalize()`] for a `width` x `height` frame at `now`), all under the write lock
/// ([`labels::write_checked`]): a job's suggestions written since the client read the frame are
/// kept, never replaced by an older copy (QA-090). With `expected` (the revision the client read)
/// it is written only when the stored file is still at that revision. `before_write` runs just
/// before the write lock is taken (tests: a job writing meanwhile).
#[allow(
    clippy::too_many_arguments,
    reason = "one save's inputs, called from one route"
)]
fn save(
    path: &std::path::Path,
    rel: &str,
    mut file: LabelFile,
    sent: &SentLists,
    expected: Option<&str>,
    classes: &[String],
    (width, height): (u32, u32),
    now: &str,
    before_write: impl FnOnce(),
) -> Result<Saved, labels::NotWritten> {
    before_write();
    let mut open_changes = false;
    let done = labels::write_checked(path, expected, |stored| {
        sent.keep_from(stored, &mut file);
        drop_foreign_pick(&mut file, rel);
        let f = labels::normalize(file, classes, width, height, now)?;
        open_changes = super::refine::save_changes_open(stored, &f);
        Ok(f)
    })?;
    Ok(Saved {
        file: done.file,
        open_changes,
        aside: done.aside,
    })
}

/// The answer to a save that was not made; the stored file is as it was. Only a conflict is a
/// 409: the page offers to reload the frame on any 409, which helps with none of the others.
fn not_saved(rel: &str, why: labels::NotWritten) -> Response {
    use labels::NotWritten;
    let (status, message) = match why {
        NotWritten::Conflict(current) => {
            tracing::debug!(frame = %rel, current = %current, "review save refused: stale revision");
            return (
                StatusCode::CONFLICT,
                Json(serde_json::json!({
                    "success": false,
                    "conflict": true,
                    "message": CONFLICT_MESSAGE,
                })),
            )
                .into_response();
        }
        NotWritten::Invalid(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Not saved: {e:#}"),
        ),
        NotWritten::Newer(e) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            format!("Not saved: {e:#}. The file was left as it is; update Blue Onyx Prism."),
        ),
        NotWritten::Unreadable(e) => (
            StatusCode::SERVICE_UNAVAILABLE,
            format!(
                "Not saved: this frame's stored labels could not be read ({e:#}), so they were \
                 left as they are. Another program may be using the file: try again in a moment. \
                 If it keeps failing, check the file and its permissions."
            ),
        ),
        NotWritten::NotSetAside(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!(
                "Not saved: this frame's stored label file is damaged and no copy of it could be \
                 kept, so it was left as it is ({e:#}). Check the free space and the folder's \
                 permissions, then save again."
            ),
        ),
        NotWritten::Failed(e) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Not saved: {e:#}"),
        ),
    };
    if status != StatusCode::UNPROCESSABLE_ENTITY {
        tracing::warn!(frame = %rel, "review save: {message}");
    }
    json_fail(status, message)
}

/// `POST /v1/review/labels?frame=...[&revision=<rev>]` with a label file as JSON: checked
/// ([`labels::normalize()`]) and saved atomically; answers like the GET. With `revision` (the one
/// the GET answered; empty = not saved then) the save is refused with 409 and `conflict: true`
/// when the file changed meanwhile; without it, it overwrites whatever was saved meanwhile
/// (scripts and other clients). Neither replaces a stored file that cannot be read or is of
/// a newer version, and a damaged one is kept beside the new one ([`labels::write_checked`],
/// [`not_saved`]). A body without a `refine` or `overlap_suggestions` key keeps the stored file's list
/// ([`SentLists`], read under the write lock: [`save`]): the suggestions and their answers are the jobs' and the reviewer's, not the
/// client's to drop by leaving them out. So does one without `review_pick`; `random` on a frame
/// out of the random-pick pool is dropped ([`drop_foreign_pick`]). A save around an unanswered
/// suggestion drops the kept open counts ([`super::refine::save_changes_open`]).
pub(super) async fn labels_post(
    State(state): State<Arc<AppState>>,
    query: Result<Query<BTreeMap<String, String>>, QueryRejection>,
    headers: HeaderMap,
    body: Result<Bytes, BytesRejection>,
) -> Answer {
    let q = query_map(query);
    let rel = frame_param(&q)?;
    let expected = q.get("revision").map(|r| r.trim().to_string());
    let sent = body
        .as_ref()
        .map_or_else(|_| SentLists::default(), |b| SentLists::of(b));
    let file: LabelFile = json_body(&headers, body)?;
    Ok(blocking(move || {
        let ctx = review_ctx(&state);
        let Some(frame) = Frame::resolve(&ctx.dir, &rel) else {
            return ctx.no_frame();
        };
        let rec = match frame.record() {
            Ok(r) => r,
            Err(e) => return json_fail(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        };
        let status = file.status;
        let saved = save(
            &frame.labels,
            &frame.rel.jpg(),
            file,
            &sent,
            expected.as_deref(),
            &ctx.classes,
            (rec.width, rec.height),
            &now(),
            || {},
        );
        let saved = match saved {
            Ok(saved) => saved,
            Err(why) => {
                // The folder went meanwhile: no other tab saved the frame.
                let gone = matches!(
                    why,
                    labels::NotWritten::Conflict(_) | labels::NotWritten::Failed(_)
                );
                let missing = gone.then(|| ctx.require_folder()).flatten();
                return missing.unwrap_or_else(|| not_saved(&rel, why));
            }
        };
        // The dataset check's open count may have changed (an answer, a box moved under a
        // suggestion): the Train strip shows none until the next walk.
        if saved.open_changes {
            super::refine::forget_counts();
        }
        tracing::debug!(frame = %rel, status = status.as_str(), boxes = saved.file.boxes.len(), "review labels saved");
        let mut message = format!("Saved as {}.", status.as_str());
        if let Some(name) = saved.aside.as_deref().and_then(std::path::Path::file_name) {
            message.push_str(&format!(
                " The old label file was damaged; it is kept beside the new one as {}.",
                name.to_string_lossy()
            ));
        }
        labels_answer(
            &frame,
            &ctx.classes,
            &ctx.hidden,
            ctx.size_floor(),
            Some(message),
        )
    })
    .await)
}

/// Default most frames of one bulk accept.
pub(super) const ACCEPT_AUTO_DEFAULT_LIMIT: usize = 500;
/// Most frames of one bulk accept.
pub(super) const ACCEPT_AUTO_MAX_LIMIT: usize = 20_000;

/// The Review tab's routes (admin, [`crate::server::admin_routes`]), with their body limits.
pub(super) fn routes() -> Vec<(&'static str, MethodRouter<Shared>)> {
    vec![
        ("/train/review", get(page)),
        ("/v1/review/next", get(next)),
        (
            "/v1/review/labels",
            get(labels_get)
                .post(labels_post)
                .layer(DefaultBodyLimit::max(LABELS_BODY_LIMIT)),
        ),
        ("/v1/review/accept-auto", super::small(post(accept_auto))),
        ("/v1/review/reject-low", super::small(post(reject_low))),
        (
            "/v1/review/reject-other-class",
            super::small(post(reject_other_class)),
        ),
        (
            "/v1/review/reject-unwanted-reviewed",
            super::small(post(reject_unwanted_reviewed)),
        ),
        (
            "/v1/review/reject-stacked",
            super::small(post(reject_stacked)),
        ),
        (
            "/v1/review/restore-reopened",
            super::small(post(restore_reopened)),
        ),
        (
            "/v1/review/suggest-overlaps",
            super::small(post(suggest_overlaps)),
        ),
        ("/v1/review/export", super::small(post(export))),
        (
            "/v1/review/import",
            post(import).layer(DefaultBodyLimit::max(IMPORT_BODY_LIMIT)),
        ),
        ("/v1/review/classes", super::small(post(classes))),
        ("/v1/review/class-catalog", get(class_catalog)),
        ("/v1/review/history", get(history)),
        ("/v1/review/reject-spot", super::small(post(reject_spot))),
        ("/v1/review/accept-spot", super::small(post(accept_spot))),
        (
            "/v1/review/accept-repeats",
            super::small(post(accept_repeats)),
        ),
        ("/v1/review/spots", get(spots)),
        ("/v1/review/spots/parked", super::small(post(spots_parked))),
        ("/v1/review/spots/retire", super::small(post(spots_retire))),
        ("/v1/review/spots/moved", super::small(post(spots_moved))),
        ("/v1/review/folder", super::small(post(folder))),
        ("/v1/review/rescan", super::small(post(rescan))),
    ]
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::super::test_util::{call, get_text, test_state_with};
    use super::*;
    use crate::collect::record::{Det, Suppressed, empty_record};
    use axum::body::Body;
    use axum::http::Request;
    use axum::http::header;

    struct Ds {
        state: Arc<AppState>,
        dir: PathBuf,
        root: PathBuf,
        /// The dataset folder takes the review index ([`Way::Index`]).
        _indexed: Option<Indexed>,
    }

    /// How `GET /v1/review/next` answers in a test: the walk over the files, or the review index,
    /// which a folder this small takes only when a test asks ([`labels::index::tests::force`]).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Way {
        Walk,
        Index,
    }

    impl Way {
        fn ds(self) -> Ds {
            self.ds_with(|_| {})
        }

        fn ds_with(self, edit: impl FnOnce(&mut crate::config::Config)) -> Ds {
            let mut d = ds_with(edit);
            d._indexed = self.index(&d.dir);
            d
        }

        /// `dir` takes the index too, until the guard goes (another folder under review).
        fn index(self, dir: &std::path::Path) -> Option<Indexed> {
            (self == Self::Index).then(|| Indexed::new(dir))
        }
    }

    /// A folder the review index serves whatever its size, until this goes.
    struct Indexed(PathBuf);

    impl Indexed {
        fn new(dir: &std::path::Path) -> Self {
            labels::index::tests::force(dir);
            Self(dir.to_path_buf())
        }
    }

    impl Drop for Indexed {
        fn drop(&mut self) {
            let served = labels::index::tests::served(&self.0);
            labels::index::tests::unforce(&self.0);
            // An indexed variant that the walk answered would prove nothing about the index. A
            // folder that does not exist has no index to answer from.
            if !std::thread::panicking() && self.0.is_dir() {
                assert!(
                    served,
                    "the last /v1/review/next of {} was not answered by the index",
                    self.0.display()
                );
            }
        }
    }

    /// One test on a walked folder and, as `$indexed`, on one the review index serves: the same
    /// assertions hold either way.
    macro_rules! both_ways {
        ($walked:ident, $indexed:ident, $test:ident) => {
            #[tokio::test]
            async fn $walked() {
                $test(Way::Walk).await;
            }

            #[tokio::test]
            async fn $indexed() {
                $test(Way::Index).await;
            }
        };
    }

    impl Drop for Ds {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn ds() -> Ds {
        ds_with(|_| {})
    }

    /// [`ds`] with `edit` applied to the config.
    fn ds_with(edit: impl FnOnce(&mut crate::config::Config)) -> Ds {
        let root = std::env::temp_dir().join(format!("bop-review-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let (d, r) = (root.join("dataset"), root.clone());
        let state = test_state_with(move |c| {
            c.download_dir = Some(r);
            c.collect.dir = Some(d);
            edit(c);
        });
        Ds {
            state,
            dir: root.join("dataset"),
            root,
            _indexed: None,
        }
    }

    /// A frame with a real 64x48 JPEG, a sidecar with one prediction and one suppressed box,
    /// queued for review.
    fn put_frame(
        dir: &std::path::Path,
        camera: &str,
        date: &str,
        stem: &str,
        margin_score: f32,
    ) -> String {
        put_frame_at(
            dir,
            camera,
            date,
            stem,
            margin_score,
            &format!("{date}T01:02:03.004Z"),
        )
    }

    /// [`put_frame`] with the sidecar time `timestamp`.
    fn put_frame_at(
        dir: &std::path::Path,
        camera: &str,
        date: &str,
        stem: &str,
        margin_score: f32,
        timestamp: &str,
    ) -> String {
        let day = dir.join("ir").join(camera).join(date);
        std::fs::create_dir_all(&day).unwrap();
        let img = image::RgbImage::from_pixel(64, 48, image::Rgb([90, 90, 90]));
        img.save(day.join(format!("{stem}.jpg"))).unwrap();
        let mut r = empty_record();
        r.id = stem.into();
        r.scene = "ir".into();
        r.camera = camera.into();
        r.timestamp = timestamp.into();
        r.width = 64;
        r.height = 48;
        r.threshold = 0.5;
        r.buckets = vec![Bucket::Suppressed];
        let person = Det {
            label: "person".into(),
            score: margin_score,
            bbox: [4.0, 4.0, 20.0, 40.0],
        };
        r.raw = vec![person.clone()];
        r.predictions = vec![person];
        r.suppressed = vec![Suppressed {
            label: "dog".into(),
            score: 0.6,
            bbox: [30.0, 30.0, 60.0, 46.0],
            reason: "static".into(),
        }];
        std::fs::write(
            day.join(format!("{stem}.json")),
            serde_json::to_vec(&r).unwrap(),
        )
        .unwrap();
        let rel = format!("ir/{camera}/{date}/{stem}.jpg");
        layout::append_review(dir, std::slice::from_ref(&rel)).unwrap();
        rel
    }

    both_ways!(
        the_folder_under_review_can_be_another_folder,
        the_folder_under_review_can_be_another_folder_indexed,
        the_folder_under_review_can_be_another_folder_in
    );

    async fn the_folder_under_review_can_be_another_folder_in(way: Way) {
        let d = way.ds();
        let imported = d.root.join("imported");
        let _imported = way.index(&imported);
        let rel = put_frame(
            &imported,
            "drive",
            "2026-10-21",
            "20261021T010203004Z_a",
            0.9,
        );
        let total = |state: Arc<AppState>| async move {
            let (_, v) = json(
                &state,
                Request::get("/v1/review/next").body(Body::empty()).unwrap(),
            )
            .await;
            v["total"].clone()
        };
        assert_eq!(total(d.state.clone()).await, 0);
        let body = serde_json::json!({ "dir": imported.display().to_string() }).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/folder", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            d.state.config_read().collect.review_dir,
            Some(super::super::browse::plain(
                &imported.canonicalize().unwrap()
            ))
        );
        assert_eq!(total(d.state.clone()).await, 1);
        // Its images are served too.
        let (s, _, _) = call(
            &d.state,
            Request::get(format!(
                "/v1/dataset/image?path={}",
                encode_uri_component(&rel)
            ))
            .body(Body::empty())
            .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        // The page offers the dataset folder to go back to.
        let (_, page) = get_text(&d.state, "/train/review").await;
        assert!(page.contains("Back to the dataset folder"), "{page}");
        // A file, a missing folder, a folder outside the browsable ones: refused, unchanged.
        let outside = std::env::temp_dir().join(format!("bop-review-out-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&outside).unwrap();
        let file = imported.join("ir/drive/2026-10-21/20261021T010203004Z_a.jpg");
        // (A folder outside the roots only on Unix: on Windows every drive is a root.)
        let mut refused = vec![file, d.root.join("nope")];
        // S1: nor the data root (it holds `auth`) or `auth` itself.
        std::fs::create_dir_all(d.root.join("auth")).unwrap();
        refused.extend([d.root.clone(), d.root.join("auth")]);
        if cfg!(unix) {
            refused.push(outside.clone());
        }
        for p in refused {
            let body = serde_json::json!({ "dir": p.display().to_string() }).to_string();
            let (s, v) = json(&d.state, post_json("/v1/review/folder", &body)).await;
            assert_ne!(s, StatusCode::OK, "{} {v}", p.display());
            assert!(d.state.config_read().collect.review_dir.is_some());
        }
        // The folder already under review stays accepted outside the roots (it passed the check
        // when chosen, often as a native pick, which expires after an hour).
        if cfg!(unix) {
            save_config(&d.state, "test", |c| {
                crate::collect::config::set_review_dir(c, Some(outside.clone()))
            })
            .unwrap();
            let body = serde_json::json!({ "dir": outside.display().to_string() }).to_string();
            let (s, v) = json(&d.state, post_json("/v1/review/folder", &body)).await;
            assert_eq!(s, StatusCode::OK, "{v}");
        }
        let _ = std::fs::remove_dir_all(&outside);
        // S1 review: a value saved before the folder rules (here the data root, which holds
        // `auth`) re-saved unchanged is not refused; only a change is checked.
        save_config(&d.state, "test", |c| {
            crate::collect::config::set_review_dir(c, Some(d.root.clone()))
        })
        .unwrap();
        let body = serde_json::json!({ "dir": d.root.display().to_string() }).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/folder", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        // Empty = back to the dataset folder.
        let (s, _) = json(&d.state, post_json("/v1/review/folder", r#"{"dir": ""}"#)).await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(d.state.config_read().collect.review_dir, None);
        assert_eq!(total(d.state.clone()).await, 0);
    }

    /// One frame saved as reviewed, so an export has something to write.
    async fn reviewed_frame(d: &Ds) {
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let q = encode_uri_component(&rel);
        let (_, l) = json(
            &d.state,
            Request::get(format!("/v1/review/labels?frame={q}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let mut f = l["labels"].clone();
        f["status"] = "reviewed".into();
        let uri = format!("/v1/review/labels?frame={q}");
        let (s, v) = json(&d.state, post_json(&uri, &f.to_string())).await;
        assert_eq!(s, StatusCode::OK, "{v}");
    }

    /// `out_dir` of an export and `dir` of an import reach the disk, so they obey the same rule
    /// as the other folder routes: refused outside the browsable folders until the folder is
    /// picked in the native dialog. (On Windows every drive is a root, so Unix only.)
    #[cfg(unix)]
    #[tokio::test]
    async fn export_and_import_folders_must_be_browsable_or_picked() {
        let d = ds();
        reviewed_frame(&d).await;
        let outside =
            std::env::temp_dir().join(format!("bop-review-fold-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&outside).unwrap();
        let text = outside.display().to_string();
        let export = serde_json::json!({"format": "coco", "out_dir": text}).to_string();
        let import = serde_json::json!({ "dir": text }).to_string();

        for (uri, body) in [
            ("/v1/review/export", &export),
            ("/v1/review/import", &import),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{uri}: {v}");
            let m = v["message"].as_str().unwrap();
            assert!(m.contains("outside the browsable folders"), "{m}");
        }
        // Nothing was written, and a child that does not exist yet is no way around it.
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
        let body =
            serde_json::json!({"format": "coco", "out_dir": outside.join("new")}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{v}");
        assert!(!outside.join("new").exists());

        // A symlink inside a root that leads out of the roots is refused too.
        let link = d.root.join("link-out");
        std::os::unix::fs::symlink(&outside, &link).unwrap();
        for target in [link.clone(), link.join("new")] {
            let body = serde_json::json!({"format": "coco", "out_dir": target}).to_string();
            let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{v}");
        }
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);

        // A native pick lets both through, for the folder and for a new folder inside it.
        super::super::pick::record_pick(&text);
        let (s, v) = json(&d.state, post_json("/v1/review/export", &export)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let (s, v) = json(&d.state, post_json("/v1/review/import", &import)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let body =
            serde_json::json!({"format": "coco", "out_dir": outside.join("new")}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(outside.join("new/export.json").is_file(), "{v}");
        let _ = std::fs::remove_dir_all(&outside);
    }

    /// An export never goes inside the data root's protected folders, also through a link or as
    /// a folder the server already works on; the folder holding the data root stays fine.
    #[tokio::test]
    async fn export_into_a_protected_folder_is_refused() {
        let outer = crate::test_dirs::TempDir::new("review-protected");
        let root = outer.join("data");
        // `tools` on another disk, under review there: outside the browsable folders, trusted as
        // the folder under review.
        let disk = outer.join("disk");
        for d in [root.join("dataset"), root.join("openvino"), disk.join("x")] {
            std::fs::create_dir_all(d).unwrap();
        }
        crate::test_dirs::link_dir(&disk, &root.join("tools"));
        crate::test_dirs::link_dir(&root.join("tools"), &root.join("link"));
        crate::test_dirs::link_dir(&root.join("openvino"), &root.join("link-ov"));
        let (r, d) = (root.clone(), root.join("dataset"));
        let state = test_state_with(move |c| {
            c.download_dir = Some(r);
            c.collect.dir = Some(d);
        });
        let mut d = Ds {
            state,
            dir: root.join("dataset"),
            root: root.clone(),
            _indexed: None,
        };
        reviewed_frame(&d).await;
        let export = |state: Arc<AppState>, out: PathBuf| async move {
            let body = serde_json::json!({"format": "coco", "out_dir": out}).to_string();
            json(&state, post_json("/v1/review/export", &body)).await
        };
        for bad in [
            root.join("tools"),
            root.join("tools/x"),
            root.join("tools/new/deep"),
            root.join("link/x"),
            root.join("link/new"),
            root.join("openvino/new"),
            root.join("link-ov"),
            root.join("link-ov/new"),
            root.join("onnxruntime"),
            PathBuf::from("tools/x"),
        ] {
            let (s, v) = export(d.state.clone(), bad.clone()).await;
            assert_eq!(s, StatusCode::FORBIDDEN, "{}: {v}", bad.display());
            let m = v["message"].as_str().unwrap();
            assert!(m.contains("out_dir: "), "{m}");
        }
        let (r, dir, x) = (root.clone(), root.join("dataset"), disk.join("x"));
        d.state = test_state_with(move |c| {
            c.download_dir = Some(r);
            c.collect.dir = Some(dir);
            c.collect.review_dir = Some(x);
        });
        let (s, v) = export(d.state.clone(), disk.join("x")).await;
        assert_eq!(s, StatusCode::FORBIDDEN, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains("the programs it runs"), "{m}");
        assert_eq!(std::fs::read_dir(disk.join("x")).unwrap().count(), 0);
        assert_eq!(std::fs::read_dir(&disk).unwrap().count(), 1);

        // The folder holding the data root, picked at the server's screen.
        super::super::pick::record_pick(&outer.display().to_string());
        let (r, dir) = (root.clone(), root.join("dataset"));
        d.state = test_state_with(move |c| {
            c.download_dir = Some(r);
            c.collect.dir = Some(dir);
        });
        let (s, v) = export(d.state.clone(), outer.to_path_buf()).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let out = PathBuf::from(v["report"]["out_dir"].as_str().unwrap());
        assert!(out.join("export.json").is_file(), "{v}");
    }

    /// Exports still work where they worked: the default location, a folder in a root, a new
    /// folder in a root (the form's text field), and the data root's relative paths.
    #[tokio::test]
    async fn export_locations_inside_the_roots_keep_working() {
        let d = ds();
        reviewed_frame(&d).await;
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"format": "coco"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let default = PathBuf::from(v["report"]["out_dir"].as_str().unwrap());
        assert!(
            default.starts_with(exports_dir(&d.state.config_read())),
            "{v}"
        );

        let new = d.root.join("exports-here/deep");
        let body = serde_json::json!({"format": "coco", "out_dir": new}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(new.join("export.json").is_file(), "{v}");

        let body = r#"{"format": "coco", "out_dir": "relative-exports"}"#;
        let (s, v) = json(&d.state, post_json("/v1/review/export", body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(d.root.join("relative-exports/export.json").is_file(), "{v}");

        // Bad syntax and system folders stay a 400.
        for bad in ["/etc/x", "a\0b"] {
            let body = serde_json::json!({"format": "coco", "out_dir": bad}).to_string();
            let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{bad}: {v}");
        }
        // An import needs a folder that exists.
        let body = serde_json::json!({ "dir": d.root.join("nope") }).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/import", &body)).await;
        assert_eq!(s, StatusCode::NOT_FOUND, "{v}");
    }

    /// An export and an import are side jobs while they work (the Jobs tab lists them with their
    /// steps) and nothing is left listed once they answered; the answer is what it always was.
    #[tokio::test]
    async fn an_export_and_an_import_are_listed_while_they_work_and_gone_after() {
        use crate::server::side_jobs::SideKind;
        let d = ds();
        reviewed_frame(&d).await;
        let body = r#"{"format": ["yolo", "xanylabeling"]}"#;
        let (s, v) = json(&d.state, post_json("/v1/review/export", body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["report"]["frames"], 1, "{v}");
        let seen = d.state.side_jobs.seen();
        assert!(seen.iter().all(|(k, _)| *k == SideKind::DatasetExport));
        let mut stages: Vec<&str> = seen.iter().map(|(_, r)| r.stage).collect();
        stages.dedup();
        assert_eq!(stages, ["selecting frames", "writing files", "publishing"]);
        // One frame: its YOLO image and label file, its X-AnyLabeling image and JSON.
        let last_write = seen
            .iter()
            .rev()
            .find(|(_, r)| r.stage == "writing files")
            .unwrap();
        assert_eq!(last_write.1.detail, "4 of 4 files written");
        let percents: Vec<u8> = seen.iter().map(|(_, r)| r.percent).collect();
        assert!(percents.windows(2).all(|w| w[0] <= w[1]), "{percents:?}");
        assert!(
            d.state
                .side_jobs
                .views(std::time::Instant::now())
                .is_empty()
        );

        let xdir = v["report"]["paths"]["xanylabeling"].as_str().unwrap();
        let body = serde_json::json!({ "dir": xdir }).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/import", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["report"]["same"], 1, "{v}");
        let imports: Vec<_> = d
            .state
            .side_jobs
            .seen()
            .into_iter()
            .filter(|(k, _)| *k == SideKind::XanyImport)
            .map(|(_, r)| r.detail)
            .collect();
        assert_eq!(imports, ["0 of 1 files", "1 of 1 files"]);
        assert!(
            d.state
                .side_jobs
                .views(std::time::Instant::now())
                .is_empty()
        );
    }

    /// D1: a frame changed in Review and in X-AnyLabeling is listed, not imported, until the page
    /// names it with its revision. That request may name thousands of files, far more than
    /// [`SMALL_BODY_LIMIT`] holds.
    #[tokio::test]
    async fn import_anyway_takes_a_list_longer_than_the_small_body_limit() {
        let d = ds();
        reviewed_frame(&d).await;
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"format": "xanylabeling"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let xdir = PathBuf::from(v["report"]["paths"]["xanylabeling"].as_str().unwrap());
        let (rel, path) = labels::label_files(&d.dir).remove(0);
        labels::update(&path, |f| {
            let mut f = f.unwrap();
            f.boxes[0].difficult = true;
            Ok(Some(f))
        })
        .unwrap();
        let name = labels::export::flat_name(&crate::collect::layout::parse_rel(&rel).unwrap());
        let file = name.replace(".jpg", ".json");
        let mut x: serde_json::Value =
            serde_json::from_slice(&std::fs::read(xdir.join(&file)).unwrap()).unwrap();
        x["shapes"][0]["label"] = "raccoon".into();
        std::fs::write(xdir.join(&file), x.to_string()).unwrap();

        let import = |anyway: Option<&BTreeMap<String, String>>| {
            let mut body = serde_json::json!({ "dir": xdir });
            if let Some(a) = anyway {
                body["anyway"] = serde_json::json!(a);
            }
            post_json("/v1/review/import", &body.to_string())
        };
        let (s, v) = json(&d.state, import(None)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r = &v["report"];
        assert_eq!(r["imported"], 0, "{v}");
        let revision = labels::revision(&path).unwrap();
        assert_eq!(
            r["clashes"],
            serde_json::json!([{
                "file": file, "frame": rel, "revision": revision, "why": "changed_since_export"
            }])
        );

        // Every name is looked at: the ones not in the folder are errors of their own.
        let mut anyway: BTreeMap<String, String> = (0..400)
            .map(|i| {
                (
                    file.replace(".json", &format!("{i}.json")),
                    revision.clone(),
                )
            })
            .collect();
        anyway.insert(file.clone(), revision);
        assert!(serde_json::to_vec(&anyway).unwrap().len() > SMALL_BODY_LIMIT);
        let (s, v) = json(&d.state, import(Some(&anyway))).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r = &v["report"];
        assert_eq!(r["errors"].as_array().unwrap().len(), 400);
        assert_eq!(
            (&r["imported"], &r["clashes"]),
            (&1.into(), &serde_json::json!([]))
        );
        let l = labels::read(&path).unwrap().unwrap();
        assert_eq!(l.boxes[0].label, "raccoon");

        // More names than one import takes files is refused.
        let anyway = (0..=labels::xany::MAX_IMPORT_FILES)
            .map(|i| (i.to_string(), String::new()))
            .collect();
        let (s, v) = json(&d.state, import(Some(&anyway))).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(v["message"].as_str().unwrap().contains("at most"), "{v}");
    }

    fn post_json(uri: &str, body: &str) -> Request<Body> {
        Request::post(uri)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Body::from(body.to_string()))
            .unwrap()
    }

    async fn json(state: &Arc<AppState>, req: Request<Body>) -> (StatusCode, serde_json::Value) {
        let (s, _, b) = call(state, req).await;
        (
            s,
            serde_json::from_slice(&b).unwrap_or(serde_json::Value::Null),
        )
    }

    both_ways!(
        page_and_queue_and_labels_round_trip,
        page_and_queue_and_labels_round_trip_indexed,
        page_and_queue_and_labels_round_trip_in
    );

    async fn page_and_queue_and_labels_round_trip_in(way: Way) {
        let d = way.ds();
        let far = put_frame(
            &d.dir,
            "drive",
            "2026-10-21",
            "20261021T010203004Z_far",
            0.95,
        );
        let near = put_frame(
            &d.dir,
            "yard",
            "2026-10-22",
            "20261022T010203004Z_near",
            0.52,
        );
        let (s, page) = get_text(&d.state, "/train/review").await;
        assert_eq!(s, StatusCode::OK);
        assert!(
            page.contains("<a href=\"/train/review\" aria-current=\"page\">"),
            "nav"
        );
        assert!(page.contains("/static/review.js"));
        // Browse... on the folder under review (native picker, else the in-page browser of this
        // dialog); the export and X-AnyLabeling folders are on the Dataset tab.
        assert!(page.contains("data-browse=\"folder\" data-target=\"dir\""));
        let (_, data) = get_text(&d.state, "/train/dataset").await;
        assert!(data.contains("data-browse=\"folder\" data-target=\"out_dir\""));
        assert!(data.contains("data-browse=\"folder\" data-target=\"dir\""));
        assert!(page.contains("<dialog id=\"browse-dialog\">"));
        assert!(page.contains("/static/browse.js?v="));
        assert!(page.contains("raccoon"));
        assert!(
            page.contains("name=\"label\" id=\"rv-label\""),
            "class filter"
        );
        assert!(
            data.contains("Only frames with these classes"),
            "export class filter"
        );
        assert!(
            data.contains("name=\"include_empty\" checked"),
            "include empty by default"
        );

        let (s, v) = json(
            &d.state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        // The higher need first: `near`, on a day the export's hash split holds out
        // (yard/2026-10-22) while its cell has no held-out box, weighs double; without that the
        // surer person of `far` would lead (both missed a suppressed dog alike).
        assert_eq!(v["item"]["frame"], near, "the higher need first");
        assert_eq!(v["item"]["need"]["heldout_gain"], true, "{v}");
        assert_eq!(v["total"], 2);
        assert_eq!(v["counts"]["remaining"], 2);
        let (_, v2) = json(
            &d.state,
            Request::get(format!(
                "/v1/review/next?after={}",
                encode_uri_component(&near)
            ))
            .body(Body::empty())
            .unwrap(),
        )
        .await;
        assert_eq!(v2["item"]["frame"], far);
        assert_eq!(v2["position"], 2);
        // The uncertainty order: the nearer the threshold, the first.
        let (_, u) = json(
            &d.state,
            Request::get("/v1/review/next?order=uncertain")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(u["item"]["frame"], near, "most uncertain first");
        let (_, v3) = json(
            &d.state,
            Request::get("/v1/review/next?camera=drive")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(v3["total"], 1);
        assert_eq!(
            v3["labels"],
            serde_json::json!(["person"]),
            "unreviewed frames: the reply's labels"
        );
        let (_, v4) = json(
            &d.state,
            Request::get("/v1/review/next?label=person")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(v4["total"], 2, "both frames predicted a person");
        let (_, v4) = json(
            &d.state,
            Request::get("/v1/review/next?label=deer")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(v4["total"], 0);
        let (s, v4) = json(
            &d.state,
            Request::get("/v1/review/next?label=a%07b")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v4}");
        let (s, _) = json(
            &d.state,
            Request::get("/v1/review/next?bucket=nope")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        let q = encode_uri_component(&near);
        let (s, l) = json(
            &d.state,
            Request::get(format!("/v1/review/labels?frame={q}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert_eq!(l["saved"], false);
        assert_eq!(l["width"], 64);
        assert_eq!(l["labels"]["boxes"].as_array().unwrap().len(), 2);
        assert_eq!(l["labels"]["boxes"][1]["reason"], "static");
        // Restore the suppressed dog, keep the person (pending -> accepted), save as reviewed.
        let mut file = l["labels"].clone();
        file["status"] = "reviewed".into();
        file["boxes"][1]["state"] = "accepted".into();
        let (s, saved) = json(
            &d.state,
            post_json(&format!("/v1/review/labels?frame={q}"), &file.to_string()),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{saved}");
        assert_eq!(saved["saved"], true);
        assert_eq!(saved["labels"]["boxes"][0]["state"], "accepted");
        let on_disk = std::fs::read_to_string(
            d.dir
                .join("ir/yard/2026-10-22/20261022T010203004Z_near.labels.json"),
        )
        .unwrap();
        assert!(on_disk.contains("\"reviewed_at\""), "{on_disk}");
        let (_, v) = json(
            &d.state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(
            v["item"]["frame"], far,
            "reviewed frames leave the default queue"
        );
        assert_eq!(v["counts"]["reviewed"], 1);
        assert_eq!(v["counts"]["per_class"]["dog"], 1);

        // An invalid save changes nothing.
        file["boxes"][0]["label"] = "unicorn".into();
        let (s, e) = json(
            &d.state,
            post_json(&format!("/v1/review/labels?frame={q}"), &file.to_string()),
        )
        .await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(e["message"].as_str().unwrap().contains("unicorn"));
    }

    #[tokio::test]
    async fn bad_paths_cross_site_wrong_type_and_oversize() {
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        std::fs::write(d.dir.join("secret.jpg"), b"x").unwrap();
        for bad in [
            "secret.jpg",
            "..%2Fsecret.jpg",
            "ir%2Fdrive%2F2026-10-21%2F..%2F..%2F..%2Fsecret.jpg",
            "ir%2Fdrive%2F2026-10-21%2F20261021T010203004Z_a.json",
            "ir%2Fdrive%2F2026-10-21%2F20261021T010203004Z_a.labels.json",
            "ir%2Fdrive%2F2026-10-21%2Fmissing.jpg",
            "%2Fetc%2Fpasswd",
        ] {
            let (s, _) = json(
                &d.state,
                Request::get(format!("/v1/review/labels?frame={bad}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            assert_eq!(s, StatusCode::NOT_FOUND, "GET {bad}");
            let (s, _) = json(
                &d.state,
                post_json(&format!("/v1/review/labels?frame={bad}"), "{}"),
            )
            .await;
            assert_eq!(s, StatusCode::NOT_FOUND, "POST {bad}");
        }
        let (s, _) = json(
            &d.state,
            Request::get("/v1/review/labels")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let uri = format!("/v1/review/labels?frame={}", encode_uri_component(&rel));
        // Cross-site.
        let mut req = post_json(&uri, r#"{"status": "reviewed"}"#);
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let mut req = post_json("/v1/review/export", "{}");
        req.headers_mut()
            .insert("sec-fetch-site", "cross-site".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        // A form post (no JSON) is refused.
        let req = Request::post(&uri)
            .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
            .body(Body::from("status=reviewed"))
            .unwrap();
        let (s, _) = json(&d.state, req).await;
        assert_eq!(s, StatusCode::UNSUPPORTED_MEDIA_TYPE);
        // Oversize.
        let big = format!(
            r#"{{"status": "unreviewed", "pad": "{}"}}"#,
            "x".repeat(LABELS_BODY_LIMIT)
        );
        let (s, v) = json(&d.state, post_json(&uri, &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE, "{v}");
        let big = format!(r#"{{"dir": "{}"}}"#, "x".repeat(IMPORT_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json("/v1/review/import", &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
        // A request that is not signed in never reaches the admin routes.
        let req = super::super::test_util::anonymous(super::super::test_util::from_peer(
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
            super::super::test_util::REMOTE,
        ));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        assert!(
            !d.dir
                .join("ir/drive/2026-10-21/20261021T010203004Z_a.labels.json")
                .exists()
        );
    }

    #[tokio::test]
    async fn export_import_and_classes() {
        let d = ds();
        let a = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let b = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_b", 0.9);
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"format": "yolo"}"#),
        )
        .await;
        assert_eq!(
            s,
            StatusCode::UNPROCESSABLE_ENTITY,
            "nothing reviewed yet: {v}"
        );
        for (rel, empty) in [(&a, false), (&b, true)] {
            let q = encode_uri_component(rel);
            let (_, l) = json(
                &d.state,
                Request::get(format!("/v1/review/labels?frame={q}"))
                    .body(Body::empty())
                    .unwrap(),
            )
            .await;
            let mut f = l["labels"].clone();
            f["status"] = "reviewed".into();
            if empty {
                f["empty_confirmed"] = true.into();
                f["boxes"][0]["state"] = "rejected".into();
            }
            let (s, v) = json(
                &d.state,
                post_json(&format!("/v1/review/labels?frame={q}"), &f.to_string()),
            )
            .await;
            assert_eq!(s, StatusCode::OK, "{v}");
        }
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"formats": ["yolo", "coco", "benchmark", "xanylabeling"], "holdout_cameras": ["yard"], "benchmark_split": "all"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let r = &v["report"];
        assert_eq!(r["frames"], 2);
        assert_eq!((r["train"].as_u64(), r["val"].as_u64()), (Some(1), Some(1)));
        // A named camera: the camera days held out for good are read, never added to.
        let held = d.dir.join(crate::collect::labels::heldout::FILE);
        assert_eq!(r["heldout"]["custom_split"], true, "{r}");
        assert_eq!(r["heldout"]["listed"], 0);
        assert!(!held.exists());
        assert_eq!(r["empty_confirmed"], 1);
        assert_eq!(
            r["hard_negative_boxes"], 3,
            "the empty frame's person + both dogs"
        );
        let out = PathBuf::from(r["out_dir"].as_str().unwrap());
        assert!(out.starts_with(d.root.join("training").join("exports")));
        let na = "ir.drive.2026-10-21.20261021T010203004Z_a";
        let txt = std::fs::read_to_string(out.join(format!("labels/train/{na}.txt"))).unwrap();
        assert_eq!(txt, "0 0.187500 0.458333 0.250000 0.750000\n");
        let nb = "ir.yard.2026-10-22.20261022T010203004Z_b";
        assert_eq!(
            std::fs::read_to_string(out.join(format!("labels/val/{nb}.txt"))).unwrap(),
            ""
        );
        assert!(out.join(format!("images/val/{nb}.jpg")).is_file());
        assert!(
            std::fs::read_to_string(out.join("data.yaml"))
                .unwrap()
                .contains("  7: \"raccoon\"")
        );
        let coco: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(out.join("annotations/instances_train.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(coco["annotations"][0]["category_id"], 1);
        assert!(out.join("export.json").is_file());
        // The benchmark set loads through the benchmark's own loader.
        let bench = out.join("benchmark");
        assert_eq!(r["benchmark_dataset"], format!("dir:{}", bench.display()));
        let (set, warnings) = crate::benchmark::images::load_dir(&bench, None, None).unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        assert_eq!(
            set.ground_truth,
            crate::benchmark::images::GroundTruth::Manifest
        );
        assert_eq!(set.images.len(), 2);
        let neg = set
            .images
            .iter()
            .find(|i| i.tags.contains(&"hard-negative".to_string()))
            .unwrap();
        assert!(neg.gt.as_ref().unwrap().is_empty());
        assert!(neg.tags.contains(&"camera:yard".to_string()));

        // X-AnyLabeling: relabel a's person to raccoon in the exported file and import it back.
        let xdir = out.join("xanylabeling");
        let xp = xdir.join(format!("{na}.json"));
        let mut x: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&xp).unwrap()).unwrap();
        assert_eq!(x["checked"], true);
        x["shapes"][0]["label"] = "raccoon".into();
        std::fs::write(&xp, x.to_string()).unwrap();
        let body = serde_json::json!({"dir": xdir}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/import", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        // The file nobody touched is already what its frame is.
        assert_eq!(v["report"]["imported"], 1, "{v}");
        assert_eq!(v["report"]["same"], 1, "{v}");
        let qa = encode_uri_component(&a);
        let (_, l) = json(
            &d.state,
            Request::get(format!("/v1/review/labels?frame={qa}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(l["labels"]["boxes"][0]["label"], "raccoon");
        assert_eq!(l["labels"]["boxes"][0]["model_label"], "person");
        assert_eq!(l["labels"]["status"], "reviewed");

        // A second export into the same, now non-empty folder goes into a new folder inside it.
        let body = serde_json::json!({"format": "coco", "out_dir": out}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let inner = PathBuf::from(v["report"]["out_dir"].as_str().unwrap());
        // (An existing folder comes back canonical, as from the other folder routes.)
        let canon = super::super::browse::plain(&out.canonicalize().unwrap());
        assert_eq!(inner.parent(), Some(canon.as_path()));
        assert!(inner.join("export.json").is_file());
        // The default split lists what it held out: one of the two camera days (each camera has
        // one, so neither can be topped up: both are short).
        let h = &v["report"]["heldout"];
        assert_eq!(h["listed"], 1, "{h}");
        assert_eq!(h["added"].as_array().unwrap().len(), 1);
        assert_eq!(h["short"].as_array().unwrap().len(), 2, "{h}");
        let listed = crate::collect::labels::heldout::load(&d.dir).unwrap();
        assert_eq!(listed.days.len(), 1);
        assert!(held.is_file());
        // The dataset folder itself is refused.
        let body = serde_json::json!({"format": "coco", "out_dir": d.dir}).to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body)).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(
            v["message"].as_str().unwrap().contains("dataset folder"),
            "{v}"
        );
        let (s, _) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"format": "parquet"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, _) = json(
            &d.state,
            post_json("/v1/review/export", r#"{"out_dir": "/etc/x"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        // Class filter: only frames with a raccoon (a, relabelled above), without the
        // confirmed-empty frame (b).
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/export",
                r#"{"format": "yolo", "labels": [" raccoon ", "raccoon", ""], "include_empty": false}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["report"]["frames"], 1);
        assert_eq!(v["report"]["filtered_out"], 1);
        assert_eq!(
            v["report"]["class_filter"],
            serde_json::json!({"labels": ["raccoon"], "include_empty": false})
        );
        let out2 = PathBuf::from(v["report"]["out_dir"].as_str().unwrap());
        let written: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(out2.join("export.json")).unwrap())
                .unwrap();
        assert_eq!(written["class_filter"]["labels"][0], "raccoon");
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/export",
                r#"{"format": "yolo", "labels": ["unicorn"]}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let m = v["message"].as_str().unwrap();
        assert!(
            m.contains("'unicorn' is not in the class list") && m.contains("add 'unicorn'"),
            "{m}"
        );

        // Classes.
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/classes", r#"{"classes": ["person", " fox "]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(d.state.config_read().collect.classes, ["person", "fox"]);
        let (s, _) = json(
            &d.state,
            post_json("/v1/review/classes", r#"{"classes": ["a", "a"]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert_eq!(d.state.config_read().collect.classes, ["person", "fox"]);
        // Hidden classes: saved when given, refused when not listed, pruned with the list.
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/classes",
                r#"{"classes": ["person", "fox", "bird"], "hidden": [" bird ", "fox"]}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["hidden"], serde_json::json!(["bird", "fox"]));
        assert_eq!(
            d.state.config_read().collect.hidden_classes,
            ["bird", "fox"]
        );
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/classes",
                r#"{"classes": ["person"], "hidden": ["fox"]}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["message"].as_str().unwrap().contains("hidden_classes"),
            "{v}"
        );
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/classes", r#"{"classes": ["person", "Bird"]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            v["hidden"],
            serde_json::json!(["Bird"]),
            "absent = kept, pruned"
        );
        assert_eq!(d.state.config_read().collect.hidden_classes, ["Bird"]);
        // The catalog.
        let (s, v) = json(&d.state, get("/v1/review/class-catalog")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["classes"], serde_json::json!(["person", "Bird"]));
        assert_eq!(v["hidden"], serde_json::json!(["Bird"]));
        assert!(v["relevant"].is_array() && v["global_object_filter"].is_array());
        assert!(v["models"].is_array());
        let entries = v["entries"].as_array().unwrap();
        assert_eq!(entries[0]["name"], "person");
        assert_eq!(entries[1]["name"], "Bird");
        assert_eq!(entries[1]["hidden"], true);
        assert_eq!(entries[1]["category"], "animal");
        assert!(
            entries
                .iter()
                .any(|e| e["name"] == "raccoon" && e["in_list"] == false)
        );
    }

    fn get(uri: &str) -> Request<Body> {
        Request::get(uri).body(Body::empty()).unwrap()
    }

    #[tokio::test]
    async fn overlap_suggestions_round_trip_the_page_and_the_route_counts_every_status() {
        use crate::collect::labels::overlaps::{Suggestion, Verdict};
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let q = encode_uri_component(&rel);
        let path = d
            .dir
            .join("ir/drive/2026-10-21/20261021T010203004Z_a.labels.json");
        let car = |bbox: [f32; 4]| labels::LabelBox {
            label: "car".into(),
            bbox,
            source: labels::Source::Auto,
            score: Some(0.5),
            state: labels::BoxState::Accepted,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: labels::AutoInfo::default(),
        };
        let (big, small) = ([0.0, 0.0, 40.0, 40.0], [5.0, 5.0, 25.0, 25.0]);
        let s = Suggestion {
            a: big,
            b: small,
            verdict: Verdict::DropB,
            why: "A closer look found only the kept box".into(),
            kept_score: Some(0.9),
            other_score: Some(0.0),
            low_confidence: false,
            weak: false,
        };
        let f = LabelFile {
            status: labels::Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes: vec![car(big), car(small)],
            overlap_suggestions: vec![s.clone()],
            ..LabelFile::default()
        };
        labels::write(&path, &f).unwrap();
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(l["overlap_live"], serde_json::json!([0]));
        assert_eq!(l["labels"]["overlap_suggestions"][0]["verdict"], "drop_b");
        // The page's save posts the file back as it read it.
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &l["labels"].to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["overlap_live"], serde_json::json!([0]));
        let back = labels::read(&path).unwrap().unwrap();
        assert_eq!(back.overlap_suggestions, [s]);

        // Dry run: reviewed frames count; a pair with an answer does not, unless asked.
        let body = r#"{"dry_run":true}"#;
        let (st, v) = json(&d.state, post_json("/v1/review/suggest-overlaps", body)).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(
            (v["pairs"].as_u64(), v["answered"].as_u64()),
            (Some(0), Some(1))
        );
        assert!(v["message"].as_str().unwrap().contains("tick Ask again"));
        let body = r#"{"dry_run":true,"again":true}"#;
        let (_, v) = json(&d.state, post_json("/v1/review/suggest-overlaps", body)).await;
        assert_eq!(
            (v["frames"].as_u64(), v["pairs"].as_u64()),
            (Some(1), Some(1))
        );
        assert_eq!(v["crops"], 1);
        // No memory reading in unit tests (`commit::now`): nothing would be refused.
        assert_eq!(v["memory"], serde_json::Value::Null, "{v}");
        // A skipped frame is passed over.
        let mut skipped = labels::read(&path).unwrap().unwrap();
        skipped.status = labels::Status::Skipped;
        labels::write(&path, &skipped).unwrap();
        let (_, v) = json(&d.state, post_json("/v1/review/suggest-overlaps", body)).await;
        assert_eq!(
            (v["pairs"].as_u64(), v["passed_over"].as_u64()),
            (Some(0), Some(1))
        );
        // A bad filter and an unknown field are refused.
        let bad = r#"{"dry_run":true,"scene":"dusk"}"#;
        let (st, _) = json(&d.state, post_json("/v1/review/suggest-overlaps", bad)).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        let bad = r#"{"status":"reviewed"}"#;
        let (st, _) = json(&d.state, post_json("/v1/review/suggest-overlaps", bad)).await;
        assert_ne!(st, StatusCode::OK);
    }

    /// A reviewed frame with one suggestion of the dataset check of every kind (and a dismissed
    /// one), classes person, car and dog: its labels path and file.
    fn refine_frame(d: &Ds) -> (String, PathBuf, LabelFile) {
        use crate::collect::labels::refine::{Answer, Kind, Suggestion};
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let path = d
            .dir
            .join("ir/drive/2026-10-21/20261021T010203004Z_a.labels.json");
        let at = |label: &str, bbox: [f32; 4], state: labels::BoxState| labels::LabelBox {
            label: label.into(),
            bbox,
            source: labels::Source::Auto,
            score: Some(0.5),
            state,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: labels::AutoInfo::default(),
        };
        let low = labels::LabelBox {
            reason: Some(labels::bulk::LOW_SCORE_REASON.into()),
            ..at("car", [30.0, 30.0, 50.0, 44.0], labels::BoxState::Rejected)
        };
        let s = |kind: Kind| Suggestion {
            kind,
            target: None,
            target_label: None,
            bbox: None,
            label: None,
            score: Some(0.875),
            why: "a fold model that never saw the frame found it at 0.88".into(),
            spot: None,
            answer: None,
            run: "refine-1".into(),
        };
        let f = LabelFile {
            status: labels::Status::Reviewed,
            reviewed_at: Some("2026-10-22T00:00:00Z".into()),
            boxes: vec![
                low,
                at("person", [4.0, 4.0, 20.0, 40.0], labels::BoxState::Accepted),
                at("car", [40.0, 2.0, 60.0, 20.0], labels::BoxState::Accepted),
            ],
            refine: vec![
                Suggestion {
                    bbox: Some([31.0, 30.0, 50.0, 44.0]),
                    label: Some("Car".into()),
                    ..s(Kind::Add)
                },
                Suggestion {
                    target: Some([40.0, 2.0, 60.0, 20.0]),
                    bbox: Some([41.0, 3.0, 59.0, 19.0]),
                    ..s(Kind::Tighten)
                },
                Suggestion {
                    target: Some([4.0, 4.0, 20.0, 40.0]),
                    target_label: Some("person".into()),
                    score: None,
                    ..s(Kind::Verify)
                },
                Suggestion {
                    target: Some([4.0, 4.0, 20.0, 40.0]),
                    label: Some("dog".into()),
                    spot: Some("drive:gate".into()),
                    ..s(Kind::Relabel)
                },
                Suggestion {
                    bbox: Some([2.0, 30.0, 12.0, 46.0]),
                    label: Some("dog".into()),
                    answer: Some(Answer::Dismissed),
                    ..s(Kind::Add)
                },
            ],
            ..LabelFile::default()
        };
        labels::write(&path, &f).unwrap();
        (rel, path, f)
    }

    fn refine_classes(c: &mut crate::config::Config) {
        c.collect.classes = vec!["person".into(), "car".into(), "dog".into()];
    }

    /// `refine_open` of `rel` in `auto=refine` (any status, every frame), None when not listed.
    async fn refine_open_of(d: &Ds, rel: &str) -> Option<u64> {
        let (s, v) = json(
            &d.state,
            get("/v1/review/next?auto=refine&status=any&source=all"),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        (v["item"]["frame"] == rel).then(|| v["item"]["refine_open"].as_u64().unwrap_or(0))
    }

    /// A save that answers a dataset-check suggestion drops the kept open count, so the Train
    /// strip shows none rather than one that counts the answered suggestion.
    #[tokio::test]
    async fn a_save_answering_a_suggestion_drops_the_kept_open_count() {
        let d = ds_with(refine_classes);
        let (rel, _, _) = refine_frame(&d);
        let q = encode_uri_component(&rel);
        let classes = d.state.config_read().collect.classes.clone();
        let hidden = d.state.config_read().collect.hidden_classes.clone();
        let (st, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(st, StatusCode::OK, "{l}");
        // Other tests drop every kept count now and then: keep one until it stays.
        let kept = (0..50).any(|_| super::super::refine::keep_open_now(&d.dir, &classes, &hidden));
        assert!(kept, "no count kept");
        assert_eq!(
            super::super::refine::kept_open(&d.dir, &classes, &hidden).map(|o| o.relabel),
            Some(1)
        );
        let mut page = l["labels"].clone();
        page["refine"][3]["answer"] = "dismissed".into();
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &page.to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(
            super::super::refine::kept_open(&d.dir, &classes, &hidden),
            None
        );
    }

    /// "Real, parked" is offered for the labels that park: the classes and the frame's own box
    /// labels, each once, never a person, an animal or a class this build cannot place.
    #[test]
    fn parkable_lists_the_classes_and_box_labels_that_park() {
        let file: LabelFile = serde_json::from_value(serde_json::json!({
            "boxes": [
                {"label": "truck", "bbox": [0, 0, 9, 9], "source": "model", "state": "pending"},
                {"label": "fox", "bbox": [0, 0, 9, 9], "source": "model", "state": "pending"},
                {"label": "car", "bbox": [0, 0, 9, 9], "source": "model", "state": "pending"},
            ]
        }))
        .unwrap();
        let classes = ["person", "car", "bench", "dog", "groundhog"].map(String::from);
        assert_eq!(parkable(&classes, &file), ["car", "bench", "truck"]);
    }

    /// QA-090: each key a body leaves out takes the stored value; one present, `[]` included (and
    /// `null` for `review_pick`), is the client's.
    #[test]
    fn keep_from_takes_the_stored_value_of_each_key_left_out() {
        use crate::collect::labels::overlaps::{Suggestion as Overlap, Verdict};
        use crate::collect::labels::refine::{Kind, Suggestion};
        let stored = LabelFile {
            refine: vec![Suggestion {
                kind: Kind::Add,
                target: None,
                target_label: None,
                bbox: Some([1.0, 1.0, 9.0, 9.0]),
                label: Some("car".into()),
                score: Some(0.5),
                why: "w".into(),
                spot: None,
                answer: None,
                run: "refine-1".into(),
            }],
            overlap_suggestions: vec![Overlap {
                a: [0.0, 0.0, 40.0, 40.0],
                b: [5.0, 5.0, 25.0, 25.0],
                verdict: Verdict::Unclear,
                why: String::new(),
                kept_score: None,
                other_score: None,
                low_confidence: false,
                weak: false,
            }],
            review_pick: Some(labels::ReviewPick::Random),
            ..LabelFile::default()
        };
        let client = LabelFile::default();
        let kept = |body: &str| {
            let mut f = client.clone();
            SentLists::of(body.as_bytes()).keep_from(Some(&stored), &mut f);
            (
                f.refine == stored.refine,
                f.overlap_suggestions == stored.overlap_suggestions,
                f.review_pick == stored.review_pick,
            )
        };
        assert_eq!(kept("{}"), (true, true, true));
        assert_eq!(kept(r#"{"refine": []}"#), (false, true, true));
        assert_eq!(kept(r#"{"overlap_suggestions": []}"#), (true, false, true));
        assert_eq!(kept(r#"{"review_pick": null}"#), (true, true, false));
        assert_eq!(
            kept(r#"{"refine": [], "overlap_suggestions": [], "review_pick": null}"#),
            (false, false, false)
        );
        // No stored file (or one that does not read): nothing to keep.
        let mut f = client.clone();
        SentLists::of(b"{}").keep_from(None, &mut f);
        assert_eq!(f, client);
    }

    /// QA-090: a save without a revision and without a `refine` key keeps the suggestions a job
    /// wrote after the client read the frame: the stored lists are read under the write lock.
    #[test]
    fn a_save_without_a_revision_keeps_suggestions_written_meanwhile() {
        use crate::collect::labels::refine::Answer;
        let d = ds_with(refine_classes);
        let (rel, path, f) = refine_frame(&d);
        let frame = Frame::resolve(&d.dir, &rel).unwrap();
        let rec = frame.record().unwrap();
        let classes = d.state.config_read().collect.classes.clone();
        // The client's copy: the boxes, no lists (a script).
        let body = LabelFile {
            refine: Vec::new(),
            ..f.clone()
        };
        let sent = SentLists::of(br#"{"status": "reviewed", "boxes": []}"#);
        // Meanwhile a dataset check answers one suggestion of the stored file.
        let mut meanwhile = f.refine.clone();
        meanwhile[3].answer = Some(Answer::Dismissed);
        let job = meanwhile.clone();
        let saved = save(
            &path,
            &rel,
            body,
            &sent,
            None,
            &classes,
            (rec.width, rec.height),
            "2026-10-23T00:00:00Z",
            || {
                labels::update(&path, |cur| {
                    let mut c = cur.unwrap();
                    c.refine = job;
                    Ok(Some(c))
                })
                .unwrap();
            },
        );
        assert!(saved.is_ok(), "{saved:?}");
        assert_eq!(labels::read(&path).unwrap().unwrap().refine, meanwhile);
    }

    /// D1: a stored label file that cannot be read, or is of a newer version, answers a save with
    /// its own status and stays as it is; a damaged one is kept beside the new file, and no export
    /// ships it. A save the check refuses changes nothing in any of these cases.
    #[tokio::test]
    async fn a_save_never_loses_a_stored_file_it_could_not_read() {
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let q = encode_uri_component(&rel);
        let path = Frame::resolve(&d.dir, &rel).unwrap().labels;
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        let mut good = l["labels"].clone();
        good["status"] = "reviewed".into();
        let mut bad = good.clone();
        bad["boxes"][0]["label"] = "".into();
        let names = || {
            let mut v: Vec<String> = std::fs::read_dir(path.parent().unwrap())
                .unwrap()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect();
            v.sort();
            v
        };
        let too_big = vec![b' '; usize::try_from(labels::MAX_LABEL_FILE_BYTES).unwrap() + 1];
        let newer = br#"{"version": 2, "boxes": {"0": "car"}}"#.to_vec();
        let damaged = b"{\"version\": 1, \"boxes\": [{".to_vec();
        for (stored, answer, says) in [
            (
                &too_big,
                StatusCode::SERVICE_UNAVAILABLE,
                "could not be read",
            ),
            (
                &newer,
                StatusCode::UNPROCESSABLE_ENTITY,
                "update Blue Onyx Prism",
            ),
            (&damaged, StatusCode::OK, "The old label file was damaged"),
        ] {
            std::fs::write(&path, stored).unwrap();
            let before = names();
            let uri = format!("/v1/review/labels?frame={q}");
            let (s, v) = json(&d.state, post_json(&uri, &bad.to_string())).await;
            assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
            assert!(v["message"].as_str().unwrap().contains("box 1"), "{v}");
            // The revision the page read before: a conflict while the file can be read.
            let (s, v) = json(
                &d.state,
                post_json(&format!("{uri}&revision="), &good.to_string()),
            )
            .await;
            if answer == StatusCode::SERVICE_UNAVAILABLE {
                assert_eq!((s, &v["conflict"]), (answer, &serde_json::Value::Null));
            } else {
                assert_eq!((s, &v["conflict"]), (StatusCode::CONFLICT, &true.into()));
            }
            assert_eq!(&std::fs::read(&path).unwrap(), stored);
            assert_eq!(names(), before);
            let (s, v) = json(&d.state, post_json(&uri, &good.to_string())).await;
            assert_eq!(s, answer, "{v}");
            assert!(v["message"].as_str().unwrap().contains(says), "{v}");
            if answer != StatusCode::OK {
                assert_eq!(&std::fs::read(&path).unwrap(), stored);
                assert_eq!(names(), before);
            }
        }
        let aside = names()
            .into_iter()
            .find(|n| n.contains(".labels.json.corrupt-"))
            .expect("set aside");
        assert_eq!(std::fs::read(path.with_file_name(&aside)).unwrap(), damaged);
        assert_eq!(
            labels::read(&path).unwrap().unwrap().status,
            labels::Status::Reviewed
        );
        // Exported as a reviewed frame, without the aside.
        let out = d.root.join("out");
        let body = serde_json::json!({
            "formats": ["yolo", "coco", "xanylabeling"], "out_dir": out
        });
        let (s, v) = json(&d.state, post_json("/v1/review/export", &body.to_string())).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let (mut dirs, mut files) = (vec![out], Vec::new());
        while let Some(dir) = dirs.pop() {
            for e in std::fs::read_dir(dir).unwrap().flatten() {
                if e.file_type().unwrap().is_dir() {
                    dirs.push(e.path());
                } else {
                    files.push(e.file_name().to_string_lossy().into_owned());
                }
            }
        }
        assert!(files.iter().any(|f| f.ends_with(".jpg")), "{files:?}");
        assert!(!files.iter().any(|f| f.contains("corrupt")), "{files:?}");
    }

    /// D2: the page sends a frame's overlap suggestions back as served, so one stored with too
    /// long a reason is served within the bound and saves; a client's own long one is refused.
    #[tokio::test]
    async fn a_frame_with_a_long_stored_suggestion_saves_as_the_page_sends_it() {
        use crate::collect::labels::overlaps::{MAX_WHY_LEN, Suggestion, Verdict};
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let path = Frame::resolve(&d.dir, &rel).unwrap().labels;
        let f = LabelFile {
            overlap_suggestions: vec![Suggestion {
                a: [0.0, 0.0, 40.0, 40.0],
                b: [5.0, 5.0, 25.0, 25.0],
                verdict: Verdict::Unclear,
                why: "detector ".repeat(60),
                kept_score: None,
                other_score: None,
                low_confidence: false,
                weak: false,
            }],
            ..LabelFile::default()
        };
        labels::write(&path, &f).unwrap();
        let uri = format!("/v1/review/labels?frame={}", encode_uri_component(&rel));
        let (_, l) = json(&d.state, get(&uri)).await;
        let with_rev = format!("{uri}&revision={}", l["revision"].as_str().unwrap());
        let mut body = l["labels"].clone();
        body["status"] = "skipped".into();
        let mut own = body.clone();
        own["overlap_suggestions"][0]["why"] = "x".repeat(MAX_WHY_LEN + 1).into();
        let (s, v) = json(&d.state, post_json(&with_rev, &own.to_string())).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
        // Left out of the body (a script), the stored one is kept, shortened too.
        let mut without = body.clone();
        without
            .as_object_mut()
            .unwrap()
            .remove("overlap_suggestions");
        for (uri, body) in [(&with_rev, &body), (&uri, &without)] {
            labels::write(&path, &f).unwrap();
            let (s, v) = json(&d.state, post_json(uri, &body.to_string())).await;
            assert_eq!(s, StatusCode::OK, "{v}");
            let kept = labels::read(&path).unwrap().unwrap().overlap_suggestions;
            assert_eq!(kept.len(), 1);
            assert!(kept[0].why.chars().count() <= MAX_WHY_LEN);
        }
    }

    /// QA-091: a bulk write that changed a frame drops the Refine tab's kept counts, as a review
    /// save answering a suggestion does.
    #[tokio::test]
    async fn a_bulk_write_drops_the_kept_open_count() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame_at};
        use labels::{BoxState, Status, Triage};
        let d = ds_with(refine_classes);
        refine_frame(&d);
        let car = |bbox: [f32; 4], score: f32| labels::LabelBox {
            bbox,
            state: BoxState::Accepted,
            ..auto_box("car", score, Triage::Accept)
        };
        let rel = put_frame_at(
            &d.dir,
            "yard",
            "o",
            (64, 48),
            None,
            vec![
                car([0.0, 0.0, 40.0, 40.0], 0.9),
                car([0.0, 0.0, 40.0, 38.0], 0.4),
            ],
        );
        let mut f = labels_of(&d.dir, &rel);
        f.status = Status::Reviewed;
        f.reviewed_at = Some("2026-10-01T00:00:00Z".into());
        labels::write(&Frame::resolve(&d.dir, &rel).unwrap().labels, &f).unwrap();
        let classes = d.state.config_read().collect.classes.clone();
        let hidden = d.state.config_read().collect.hidden_classes.clone();
        let uri = "/v1/review/reject-stacked";
        // A dry run writes nothing and keeps the count.
        let kept = (0..50).any(|_| super::super::refine::keep_open_now(&d.dir, &classes, &hidden));
        assert!(kept, "no count kept");
        let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let (s, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(
            (s, v["rejected"].as_u64()),
            (StatusCode::OK, Some(1)),
            "{v}"
        );
        assert_eq!(
            super::super::refine::kept_open(&d.dir, &classes, &hidden),
            None
        );
    }

    /// QA-112: an explicit hidden list is checked as sent and stored and answered in the class
    /// list's spelling; a hand-edited one is served in it too.
    #[tokio::test]
    async fn a_hidden_list_is_stored_in_the_class_lists_spelling() {
        let d = ds();
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/classes",
                r#"{"classes": ["person", "bird"], "hidden": ["BIRD"]}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["hidden"], serde_json::json!(["bird"]));
        assert_eq!(d.state.config_read().collect.hidden_classes, ["bird"]);
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/classes",
                r#"{"classes": ["person", "bird"], "hidden": ["bird", "Bird"]}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "listed twice: {v}");
        assert_eq!(
            in_list_spelling(&["BIRD".into(), "fox".into()], &["bird".into()]),
            ["bird", "fox"]
        );
    }

    both_ways!(
        refine_suggestions_are_served_live_and_a_page_answer_saves_as_rust_answers,
        refine_suggestions_are_served_live_and_a_page_answer_saves_as_rust_answers_indexed,
        refine_suggestions_are_served_live_and_a_page_answer_saves_as_rust_answers_in
    );

    async fn refine_suggestions_are_served_live_and_a_page_answer_saves_as_rust_answers_in(
        way: Way,
    ) {
        use crate::collect::labels::refine::{self, Answer};
        let d = way.ds_with(refine_classes);
        let (rel, path, f) = refine_frame(&d);
        let q = encode_uri_component(&rel);
        let classes = d.state.config_read().collect.classes.clone();
        let none: Vec<String> = Vec::new();
        let w = bulk::Wanted {
            classes: &classes,
            hidden: &none,
        };
        // (a) Served live: the four open ones, as `refine_live` builds them.
        let (st, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(st, StatusCode::OK, "{l}");
        assert_eq!(l["refine_live"], serde_json::json!(refine_live(&f, &w)));
        let live = l["refine_live"].as_array().unwrap();
        let brief: Vec<(u64, &str, serde_json::Value, serde_json::Value)> = live
            .iter()
            .map(|x| {
                (
                    x["index"].as_u64().unwrap(),
                    x["kind"].as_str().unwrap(),
                    x["target_box"].clone(),
                    x["replaces"].clone(),
                )
            })
            .collect();
        assert_eq!(
            brief,
            [
                (0, "add", serde_json::Value::Null, serde_json::json!([0])),
                (1, "tighten", serde_json::json!(2), serde_json::json!([])),
                (2, "verify", serde_json::json!(1), serde_json::json!([])),
                (3, "relabel", serde_json::json!(1), serde_json::json!([])),
            ]
        );
        assert_eq!(live[0]["label"], "Car");
        assert_eq!(live[2]["score"], serde_json::Value::Null);
        assert_eq!(live[2]["target_label"], "person");
        assert_eq!(live[3]["spot"], "drive:gate");
        assert_eq!(live[3]["run"], "refine-1");
        assert_eq!(live[1]["why"], f.refine[1].why.as_str());
        assert_eq!(refine_open_of(&d, &rel).await, Some(4));

        // (b) The page accepts the add as `acceptRefine` does: an accepted auto box with reason
        // `refine` in the place of the low-score reject, the class in the list's spelling, the
        // suggestion gone.
        let mut page = l["labels"].clone();
        page["boxes"][0] = serde_json::json!({
            "label": "car",
            "bbox": page["refine"][0]["bbox"].clone(),
            "source": "auto",
            "score": page["refine"][0]["score"].clone(),
            "state": "accepted",
            "reason": "refine",
        });
        page["refine"].as_array_mut().unwrap().remove(0);
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &page.to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let back = labels::read(&path).unwrap().unwrap();
        let mut want = f.clone();
        assert!(refine::accept(&mut want, 0, Some(&w)));
        let mut want = labels::normalize(want, &classes, 64, 48, "t").unwrap();
        want.reviewed_at.clone_from(&back.reviewed_at);
        assert_eq!(back, want);
        assert_eq!(back.boxes[0].reason.as_deref(), Some(refine::REFINE_REASON));
        // Served again: the indices after the removed one moved down by one.
        let kinds: Vec<(u64, &str)> = v["refine_live"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| (x["index"].as_u64().unwrap(), x["kind"].as_str().unwrap()))
            .collect();
        assert_eq!(kinds, [(0, "tighten"), (1, "verify"), (2, "relabel")]);
        assert_eq!(refine_open_of(&d, &rel).await, Some(3));

        // (c) A dismissal is the answer on the suggestion, kept through the save.
        let mut page = v["labels"].clone();
        page["refine"][1]["answer"] = "dismissed".into();
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            v["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &page.to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let back = labels::read(&path).unwrap().unwrap();
        assert_eq!(back.refine[1].answer, Some(Answer::Dismissed));
        let mut want = labels::read(&path).unwrap().unwrap();
        want.refine[1].answer = None;
        assert!(refine::dismiss(&mut want, 1));
        assert_eq!(back, want);
        assert_eq!(v["labels"]["refine"][1]["answer"], "dismissed");
        let kinds: Vec<u64> = v["refine_live"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x["index"].as_u64().unwrap())
            .collect();
        assert_eq!(kinds, [0, 2]);
        assert_eq!(refine_open_of(&d, &rel).await, Some(2));
        // One kind only: the tighten is there, the dismissed verify is not.
        let (_, n) = json(
            &d.state,
            get("/v1/review/next?auto=refine&refine_kind=verify&status=any&source=all"),
        )
        .await;
        assert_eq!(n["total"], 0, "{n}");
        let (_, n) = json(
            &d.state,
            get("/v1/review/next?auto=refine&refine_kind=tighten&status=any&source=all"),
        )
        .await;
        assert_eq!(
            (n["total"].as_u64(), n["item"]["refine_open"].as_u64()),
            (Some(1), Some(1)),
            "{n}"
        );
        // A kind without auto=refine is refused.
        let (st, n) = json(&d.state, get("/v1/review/next?refine_kind=add")).await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{n}");
        assert!(refine_open_of(&d, &rel).await.is_some());
    }

    both_ways!(
        a_check_that_wrote_under_an_open_page_makes_its_save_a_conflict,
        a_check_that_wrote_under_an_open_page_makes_its_save_a_conflict_indexed,
        a_check_that_wrote_under_an_open_page_makes_its_save_a_conflict_in
    );

    async fn a_check_that_wrote_under_an_open_page_makes_its_save_a_conflict_in(way: Way) {
        use crate::collect::labels::refine::{self, Kind, Suggestion};
        let d = way.ds_with(refine_classes);
        let (rel, path, _) = refine_frame(&d);
        let q = encode_uri_component(&rel);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(refine_open_of(&d, &rel).await, Some(4));
        // The check writes under the label write lock while the page is open: suggestions only.
        let found = Suggestion {
            kind: Kind::Add,
            target: None,
            target_label: None,
            bbox: Some([44.0, 26.0, 60.0, 46.0]),
            label: Some("person".into()),
            score: Some(0.7),
            why: "found".into(),
            spot: None,
            answer: None,
            run: "refine-2".into(),
        };
        let before = labels::read(&path).unwrap().unwrap();
        let wrote = labels::update(&path, |old| {
            let mut f = old.unwrap();
            assert!(refine::apply(&mut f, vec![found.clone()], &[Kind::Add]).changed());
            Ok(Some(f))
        })
        .unwrap();
        assert!(wrote);
        let after = labels::read(&path).unwrap().unwrap();
        assert_eq!(after.boxes, before.boxes, "a check writes suggestions only");
        // The page saves what it read: refused, and the check's write stays.
        let mut page = l["labels"].clone();
        page["refine"][2]["answer"] = "kept".into();
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &page.to_string())).await;
        assert_eq!(st, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["conflict"], true);
        assert_eq!(labels::read(&path).unwrap().unwrap(), after);
        // The new add is live; the old unanswered add, not found again, went.
        assert!(after.refine.contains(&found));
        assert_eq!(refine_open_of(&d, &rel).await, Some(4));
    }

    both_ways!(
        a_save_without_the_suggestion_lists_keeps_them_and_a_sent_list_is_the_clients,
        a_save_without_the_suggestion_lists_keeps_them_and_a_sent_list_is_the_clients_indexed,
        a_save_without_the_suggestion_lists_keeps_them_and_a_sent_list_is_the_clients_in
    );

    async fn a_save_without_the_suggestion_lists_keeps_them_and_a_sent_list_is_the_clients_in(
        way: Way,
    ) {
        use crate::collect::labels::overlaps::{Suggestion, Verdict};
        let d = way.ds_with(refine_classes);
        let (rel, path, mut stored) = refine_frame(&d);
        stored.overlap_suggestions = vec![Suggestion {
            a: [4.0, 4.0, 20.0, 40.0],
            b: [5.0, 5.0, 20.0, 40.0],
            verdict: Verdict::Unclear,
            why: "looked at, no answer".into(),
            kept_score: None,
            other_score: None,
            low_confidence: false,
            weak: false,
        }];
        labels::write(&path, &stored).unwrap();
        let q = encode_uri_component(&rel);
        let without_lists = |v: &serde_json::Value| {
            let mut body = v["labels"].clone();
            let o = body.as_object_mut().unwrap();
            assert!(o.remove("refine").is_some() && o.remove("overlap_suggestions").is_some());
            body
        };
        // (a) A client that rebuilds the file from the boxes, no revision (a script):
        // the suggestions, the dismissed one's answer and the overlap answer stay.
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        let uri = format!("/v1/review/labels?frame={q}");
        let (st, v) = json(&d.state, post_json(&uri, &without_lists(&l).to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let back = labels::read(&path).unwrap().unwrap();
        assert_eq!(back.refine, stored.refine);
        assert_eq!(back.overlap_suggestions, stored.overlap_suggestions);
        assert_eq!(refine_open_of(&d, &rel).await, Some(4));
        // (b) The same with a revision.
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            v["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &without_lists(&v).to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let back = labels::read(&path).unwrap().unwrap();
        assert_eq!(back.refine, stored.refine);
        assert_eq!(back.overlap_suggestions, stored.overlap_suggestions);
        // (c) A key that is there is the client's list, even an empty one.
        let mut body = v["labels"].clone();
        body["refine"] = serde_json::json!([]);
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            v["revision"].as_str().unwrap()
        );
        let (st, v) = json(&d.state, post_json(&uri, &body.to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
        let back = labels::read(&path).unwrap().unwrap();
        assert!(back.refine.is_empty());
        assert_eq!(back.overlap_suggestions, stored.overlap_suggestions);
        let mut body = v["labels"].clone();
        body["overlap_suggestions"] = serde_json::json!([]);
        let (st, _) = json(
            &d.state,
            post_json(&format!("/v1/review/labels?frame={q}"), &body.to_string()),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert!(
            labels::read(&path)
                .unwrap()
                .unwrap()
                .overlap_suggestions
                .is_empty()
        );
        // A null list is no list: refused, the file unchanged.
        let before = labels::read(&path).unwrap().unwrap();
        let mut body = v["labels"].clone();
        body["refine"] = serde_json::Value::Null;
        let (st, _) = json(
            &d.state,
            post_json(&format!("/v1/review/labels?frame={q}"), &body.to_string()),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(labels::read(&path).unwrap().unwrap(), before);
        assert_eq!(refine_open_of(&d, &rel).await, None);
    }

    /// The message ends the bulk routes share, in each route's words, byte for byte.
    #[test]
    fn the_bulk_message_ends_keep_each_routes_words() {
        let end = |failed: usize, not_done: &str, fix: &str, eligible: usize, more: &str| {
            let mut m = String::from("Done.");
            push_failed(&mut m, failed, not_done, fix);
            push_past_limit(&mut m, eligible, 10, more);
            m
        };
        assert_eq!(end(0, "not saved", "review", 10, "more"), "Done.");
        assert_eq!(
            end(2, "not accepted", "review", 13, "more eligible"),
            "Done. 2 not accepted (listed); review them by hand. 3 more eligible beyond the \
             limit of 10; run it again."
        );
        assert_eq!(
            end(1, "frame(s) not changed", "fix", 11, "more frame(s)"),
            "Done. 1 frame(s) not changed (listed); fix them by hand. 1 more frame(s) beyond \
             the limit of 10; run it again."
        );
        assert_eq!(
            end(4, "not saved", "review", 20, "more"),
            "Done. 4 not saved (listed); review them by hand. 10 more beyond the limit of 10; \
             run it again."
        );
        let refused = |l: Option<usize>| bulk_limit(l, ACCEPT_AUTO_DEFAULT_LIMIT);
        assert_eq!(refused(None), Ok(ACCEPT_AUTO_DEFAULT_LIMIT));
        assert_eq!(
            refused(Some(ACCEPT_AUTO_MAX_LIMIT)),
            Ok(ACCEPT_AUTO_MAX_LIMIT)
        );
        assert_eq!(
            refused(Some(0)),
            Err((
                StatusCode::BAD_REQUEST,
                "limit: must be between 1 and 20000, got 0".to_string()
            ))
        );
        let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
        let query = |q: &[(&str, &str)]| {
            Filters::from_query_in(
                &q.iter()
                    .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                    .collect(),
                la,
            )
        };
        let f = bulk_filters(
            la,
            [
                None,
                Some("ir".into()),
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            ],
            &[("status", "unreviewed")],
        )
        .unwrap();
        assert_eq!(
            f,
            query(&[("scene", "ir"), ("status", "unreviewed")]).unwrap()
        );
        // The dates and times go where the query has them, read in the zone given.
        let timed = bulk_filters(
            la,
            [
                None,
                None,
                None,
                None,
                None,
                Some("2026-11-24".into()),
                Some("16:00".into()),
                Some("2026-11-24".into()),
                Some("18:00".into()),
            ],
            &[],
        )
        .unwrap();
        assert_eq!(
            timed,
            query(&[
                ("date_from", "2026-11-24"),
                ("time_from", "16:00"),
                ("date_to", "2026-11-24"),
                ("time_to", "18:00"),
            ])
            .unwrap()
        );
        assert_eq!(timed.range.zone(), la);
        assert_eq!(
            bulk_filters(
                la,
                [
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    Some("16:00".into()),
                    None,
                    None
                ],
                &[]
            )
            .map(|_| ())
            .unwrap_err()
            .1,
            "time_from: needs date_from (a time is of a day; pick a From day)"
        );
        assert_eq!(
            bulk_filters(
                la,
                [
                    None,
                    Some("dusk".into()),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None
                ],
                &[]
            )
            .map(|_| ()),
            Err((
                StatusCode::BAD_REQUEST,
                Filters::from_query(&BTreeMap::from([("scene".to_string(), "dusk".to_string())]))
                    .unwrap_err()
            ))
        );
    }

    /// RR-T9: two boxes at one position, the first relabelled by a reviewer, and a drop keyed to
    /// that position. `overlap_live` names only the suggestion; `overlap_live_boxes` names the boxes
    /// the server chose (the second, never the relabelled one), in the file as served.
    #[tokio::test]
    async fn a_live_suggestion_names_its_boxes_so_a_relabelled_twin_is_not_dropped() {
        use crate::collect::labels::overlaps::{Suggestion, Verdict};
        let d = ds_with(|c| c.collect.classes = vec!["car".into(), "truck".into()]);
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let q = encode_uri_component(&rel);
        let path = d
            .dir
            .join("ir/drive/2026-10-21/20261021T010203004Z_a.labels.json");
        let car = |bbox: [f32; 4]| labels::LabelBox {
            label: "car".into(),
            bbox,
            source: labels::Source::Auto,
            score: Some(0.5),
            state: labels::BoxState::Pending,
            origin: None,
            reason: None,
            model_label: None,
            orig_bbox: None,
            difficult: false,
            reject_reason: None,
            auto: labels::AutoInfo::default(),
        };
        let (keep, inner) = ([0.0, 0.0, 100.0, 100.0], [10.0, 10.0, 60.0, 60.0]);
        let mut relabelled = car(inner);
        relabelled.model_label = Some("truck".into());
        let mut hit = car(inner);
        hit.state = labels::BoxState::Accepted;
        let f = LabelFile {
            boxes: vec![relabelled, hit, car(keep)],
            overlap_suggestions: vec![Suggestion {
                a: keep,
                b: inner,
                verdict: Verdict::DropB,
                why: String::new(),
                kept_score: Some(0.8),
                other_score: Some(0.0),
                low_confidence: false,
                weak: false,
            }],
            ..LabelFile::default()
        };
        labels::write(&path, &f).unwrap();
        let (st, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(st, StatusCode::OK, "{l}");
        // The old field, for an old page, is unchanged.
        assert_eq!(l["overlap_live"], serde_json::json!([0]));
        assert_eq!(
            l["overlap_live_boxes"],
            serde_json::json!([{"index": 0, "a": 2, "b": 1}])
        );
    }

    #[tokio::test]
    async fn the_autolabel_preview_counts_what_the_page_lists_and_queues_nothing() {
        let d = ds_with(|c| {
            c.collect.classes = vec!["car".into(), "dog".into()];
            c.collect.hidden_classes = vec!["dog".into()];
        });
        let frame = |stem: &str, label: &str| {
            put_frame(&d.dir, "drive", "2026-10-21", stem, 0.9);
            let path = d
                .dir
                .join(format!("ir/drive/2026-10-21/{stem}.labels.json"));
            let at = |bbox: [f32; 4]| labels::LabelBox {
                label: label.into(),
                bbox,
                source: labels::Source::Auto,
                score: Some(0.5),
                state: labels::BoxState::Accepted,
                origin: None,
                reason: None,
                model_label: None,
                orig_bbox: None,
                difficult: false,
                reject_reason: None,
                auto: Default::default(),
            };
            let file = LabelFile {
                status: labels::Status::Reviewed,
                reviewed_at: Some("2026-10-22T00:00:00Z".into()),
                boxes: vec![at([1.0, 1.0, 30.0, 20.0]), at([2.0, 1.0, 30.0, 20.0])],
                ..LabelFile::default()
            };
            labels::write(&path, &file).unwrap();
        };
        frame("20261021T010203004Z_a", "car");
        frame("20261021T010204004Z_b", "dog");
        let post = |body: &str| {
            Request::post("/v1/autolabel/preview")
                .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                .body(Body::from(body.to_string()))
                .unwrap()
        };
        let (_, next) = json(
            &d.state,
            get("/v1/review/next?status=reviewed&auto=overlaps&source=all"),
        )
        .await;
        assert_eq!(next["total"], 1, "{next}");

        // The real form's fields; no GPU, download or login is asked for.
        let (st, v) = json(
            &d.state,
            post("mode=labelers&gdino=sam3&rfdetr=on&vlm=2b&status=reviewed&auto=overlaps&limit=1"),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(v["success"], true, "{v}");
        assert_eq!(v["matched"], next["total"], "{v}");
        assert_eq!(v["taken"], 1, "{v}");
        assert_eq!(v["taken_by_status"]["reviewed"], 1, "{v}");
        assert_eq!(v["over_limit"], 0, "{v}");
        assert_eq!(v["limit"], 1, "{v}");
        assert!(v.get("frames").is_none(), "{v}");
        assert!(
            v["estimate"]["text"]
                .as_str()
                .unwrap()
                .contains("GTX 1070 Ti"),
            "{v}"
        );
        assert!(
            v["summary"].as_str().unwrap().contains("This run takes 1"),
            "{v}"
        );
        assert!(
            v["warnings"][0].as_str().unwrap().contains("may reopen"),
            "{v}"
        );

        // The raw filter text of the Review tab's form.
        let (st, v) = json(
            &d.state,
            post("frames=status%3Dreviewed%2Csource%3Dall%2Climit%3D5&limit=9&rfdetr=on"),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{v}");
        assert_eq!(
            (v["matched"].as_u64(), v["limit"].as_u64()),
            (Some(2), Some(5))
        );

        // A threshold out of range is refused before anything is counted.
        let (st, v) = json(
            &d.state,
            post("mode=labelers&gdino=sam3&rfdetr=on&sam3_threshold=1.5"),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{v}");
        assert!(
            v["message"].as_str().unwrap().contains("sam3 threshold"),
            "{v}"
        );

        // The parser's errors are the real form's.
        let (st, v) = json(&d.state, post("frames=colour%3Dred")).await;
        assert_eq!(st, StatusCode::BAD_REQUEST);
        assert_eq!(v["success"], false, "{v}");
        assert!(
            v["message"]
                .as_str()
                .unwrap()
                .contains("unknown frame filter"),
            "{v}"
        );

        // Nothing was queued (the queue is shared with other tests).
        let (_, t) = json(&d.state, get("/v1/train")).await;
        let queued = t["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["title"].as_str().unwrap().contains("status=reviewed"));
        assert!(!queued, "{}", t["tasks"]);
    }

    #[tokio::test]
    async fn saves_name_their_revision_and_stale_ones_are_refused() {
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let q = encode_uri_component(&rel);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(l["revision"], "", "not saved yet");
        let file = l["labels"].to_string();
        let uri = |rev: &str| format!("/v1/review/labels?frame={q}&revision={rev}");
        let (s, saved) = json(&d.state, post_json(&uri(""), &file)).await;
        assert_eq!(s, StatusCode::OK, "{saved}");
        let r1 = saved["revision"].as_str().unwrap().to_string();
        assert_eq!(r1.len(), 16);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(l["revision"], r1.as_str());
        // A tab that opened the frame before that save.
        let (s, v) = json(&d.state, post_json(&uri(""), &file)).await;
        assert_eq!(s, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["conflict"], true);
        assert_eq!(v["success"], false);
        assert_eq!(v["message"], CONFLICT_MESSAGE);
        // An auto-label run merges boxes meanwhile: the old revision is stale.
        let path = d
            .dir
            .join("ir/drive/2026-10-21/20261021T010203004Z_a.labels.json");
        labels::update(&path, |f| {
            let mut f = f.unwrap();
            f.auto_run = Some(labels::AutoRun {
                at: "t".into(),
                labeler: "x".into(),
                classes: vec!["person".into()],
            });
            Ok(Some(f))
        })
        .unwrap();
        let (s, _) = json(&d.state, post_json(&uri(&r1), &file)).await;
        assert_eq!(s, StatusCode::CONFLICT);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(l["labels"]["auto_run"]["labeler"], "x", "not overwritten");
        let r2 = l["revision"].as_str().unwrap().to_string();
        let mut file = l["labels"].clone();
        file["status"] = "skipped".into();
        let (s, v) = json(&d.state, post_json(&uri(&r2), &file.to_string())).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["labels"]["auto_run"]["labeler"], "x", "round-tripped");
        assert_eq!(
            v["labels"]["auto_run"]["classes"],
            serde_json::json!(["person"]),
            "the run's classes round-trip (the page says what it found nothing of)"
        );
        // Without a revision a save always overwrites (other clients).
        let (s, _) = json(
            &d.state,
            post_json(&format!("/v1/review/labels?frame={q}"), &file.to_string()),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }

    both_ways!(
        next_wraps_past_the_last_frame,
        next_wraps_past_the_last_frame_indexed,
        next_wraps_past_the_last_frame_in
    );

    async fn next_wraps_past_the_last_frame_in(way: Way) {
        let d = way.ds();
        let a = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.52);
        let b = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_b", 0.95);
        // The surer person of b has the higher need: b, then a.
        let next = |after: &str| format!("/v1/review/next?after={}", encode_uri_component(after));
        let (_, v) = json(&d.state, get(&next(&b))).await;
        assert_eq!(
            (v["item"]["frame"].as_str(), v["wrapped"].as_bool()),
            (Some(a.as_str()), Some(false))
        );
        let (_, v) = json(&d.state, get(&next(&a))).await;
        assert_eq!(v["item"]["frame"], b.as_str());
        assert_eq!(v["position"], 1);
        assert_eq!(v["wrapped"], true);
        let (_, v) = json(&d.state, get("/v1/review/next?camera=yard")).await;
        assert_eq!(v["wrapped"], false);
        let (_, v) = json(
            &d.state,
            get(&format!(
                "/v1/review/next?camera=yard&after={}",
                encode_uri_component(&b)
            )),
        )
        .await;
        assert_eq!(
            (v["item"]["frame"].as_str(), v["wrapped"].as_bool()),
            (Some(b.as_str()), Some(true)),
            "one frame: itself again"
        );
        let (s, v) = json(&d.state, get("/v1/review/next?auto=maybe")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(v["message"].as_str().unwrap().starts_with("auto:"), "{v}");
    }

    /// Write `rel`'s pre-fill with its person prediction triaged `accept` by the labelers (or
    /// left without evidence).
    fn put_auto_labels(dir: &std::path::Path, rel: &str, accept: bool) {
        let frame = Frame::resolve(dir, rel).unwrap();
        let mut f = labels::prefill(
            &frame.record().unwrap(),
            &crate::collect::config::default_classes(),
            &[],
        );
        if accept {
            f.boxes[0].auto.triage = Some(labels::Triage::Accept);
            f.boxes[0].auto.agree = Some(true);
        }
        f.auto_run = Some(labels::AutoRun {
            at: "2026-10-22T00:00:00Z".into(),
            labeler: "mm-gdino-tiny + rfdetr-large".into(),
            classes: vec![],
        });
        labels::write(&frame.labels, &f).unwrap();
    }

    /// A frame with nothing to accept, ahead of two that can be accepted: it takes no place of the
    /// limit, is one count and no error, and "run it again" stands only while that helps.
    #[tokio::test]
    async fn accept_auto_passes_a_frame_it_cannot_accept_and_says_when_to_run_again() {
        let d = ds();
        for (day, wanted) in [
            ("2026-10-20", true),
            ("2026-10-21", true),
            ("2026-10-22", false),
        ] {
            let stem = format!("{}T010203004Z_a", day.replace('-', ""));
            let rel = put_frame(&d.dir, "drive", day, &stem, 0.9);
            put_auto_labels(&d.dir, &rel, true);
            if !wanted {
                let frame = Frame::resolve(&d.dir, &rel).unwrap();
                let mut f = frame.labels().unwrap().unwrap();
                f.boxes[0].label = "clock".into();
                labels::write(&frame.labels, &f).unwrap();
            }
        }
        let left = "1 frame(s) cannot be accepted in bulk and are left for you to review.";
        for (accepted, more, end) in [
            (
                1,
                1,
                " 1 more eligible beyond the limit of 1; run it again.",
            ),
            (1, 0, ""),
            (0, 0, ""),
        ] {
            for dry_run in [true, false] {
                let body = format!(r#"{{"dry_run": {dry_run}, "limit": 1}}"#);
                let (s, v) = json(&d.state, post_json("/v1/review/accept-auto", &body)).await;
                assert_eq!(s, StatusCode::OK, "{v}");
                let done = if dry_run { "would_accept" } else { "accepted" };
                assert_eq!(
                    [&v[done], &v["cannot_accept"], &v["more"]],
                    [accepted, 1, more],
                    "{v}"
                );
                if !dry_run {
                    let message = format!(
                        "Accepted {accepted} frame(s) the auto-labelers settled (saved as \
                         reviewed). {left}{end}"
                    );
                    assert_eq!(v["message"], message, "{v}");
                    assert_eq!(v["failed"], serde_json::json!([]));
                }
            }
        }
    }

    both_ways!(
        bulk_accept_saves_only_the_frames_the_triage_settles,
        bulk_accept_saves_only_the_frames_the_triage_settles_indexed,
        bulk_accept_saves_only_the_frames_the_triage_settles_in
    );

    async fn bulk_accept_saves_only_the_frames_the_triage_settles_in(way: Way) {
        // The frames' days as their folders say: UTC (the range is read in the configured zone).
        let d = way.ds_with(|c| c.timezone = crate::clock::Zone::Utc);
        let a = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let b = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_b", 0.9);
        let c = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_c", 0.9);
        let _never = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_n", 0.9);
        put_auto_labels(&d.dir, &a, true);
        // The model's person has no auto evidence: accepting unseen would trust the model.
        put_auto_labels(&d.dir, &b, false);
        put_auto_labels(&d.dir, &c, true);
        let (_, v) = json(&d.state, get("/v1/review/next")).await;
        assert_eq!(v["counts"]["auto_accept"], 2, "{v}");
        assert_eq!(v["counts"]["auto_review"], 0);
        for (auto, n) in [("accept", 2), ("nothing", 1), ("none", 1), ("review", 0)] {
            let (_, v) = json(&d.state, get(&format!("/v1/review/next?auto={auto}"))).await;
            assert_eq!(v["total"], n, "auto={auto}: {v}");
        }

        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/accept-auto",
                r#"{"dry_run": true, "scene": ""}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["eligible"].as_u64(), v["accepted"].as_u64()),
            (Some(2), Some(0))
        );
        assert_eq!(
            [&v["would_accept"], &v["boxes"], &v["boxes_rejected"]],
            [2, 2, 2],
            "{v}"
        );
        assert_eq!(v["frames"].as_array().unwrap().len(), 2);
        let fa = Frame::resolve(&d.dir, &a)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap();
        assert_eq!(
            fa.status,
            labels::Status::Unreviewed,
            "a dry run writes nothing"
        );
        let (_, v) = json(
            &d.state,
            post_json(
                "/v1/review/accept-auto",
                r#"{"dry_run": true, "camera": "yard"}"#,
            ),
        )
        .await;
        assert_eq!(v["frames"], serde_json::json!([c]), "the filters apply");
        // The time range too: only the frames on screen, as Next lists them (`a` and `c` are
        // at 01:02:03.004 on their days).
        for (body, query, want) in [
            (
                r#"{"dry_run": true, "date_from": "2026-10-21", "time_from": "01:02",
                    "date_to": "2026-10-21", "time_to": "01:02"}"#,
                "date_from=2026-10-21&time_from=01:02&date_to=2026-10-21&time_to=01:02",
                serde_json::json!([a]),
            ),
            (
                r#"{"dry_run": true, "date_from": "2026-10-21", "time_from": "01:03"}"#,
                "date_from=2026-10-21&time_from=01:03",
                serde_json::json!([c]),
            ),
            (
                r#"{"dry_run": true, "date_to": "2026-10-22", "time_to": "01:01", "time_from": ""}"#,
                "date_to=2026-10-22&time_to=01:01",
                serde_json::json!([a]),
            ),
            (
                r#"{"dry_run": true, "date_from": "2026-10-22"}"#,
                "date_from=2026-10-22",
                serde_json::json!([c]),
            ),
            (
                r#"{"dry_run": true, "date_to": "2026-10-21", "date_from": ""}"#,
                "date_to=2026-10-21",
                serde_json::json!([a]),
            ),
            (
                r#"{"dry_run": true, "date_from": "2026-10-21", "date_to": "2026-10-22"}"#,
                "date_from=2026-10-21&date_to=2026-10-22",
                serde_json::json!([a, c]),
            ),
            (
                r#"{"dry_run": true, "date_from": "2026-10-23"}"#,
                "date_from=2026-10-23",
                serde_json::json!([]),
            ),
        ] {
            let (s, v) = json(&d.state, post_json("/v1/review/accept-auto", body)).await;
            assert_eq!(s, StatusCode::OK, "{body}: {v}");
            let mut got: Vec<String> = v["frames"]
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_str().unwrap().to_string())
                .collect();
            got.sort();
            assert_eq!(serde_json::json!(got), want, "{body}");
            assert_eq!(v["eligible"], want.as_array().unwrap().len(), "{body}: {v}");
            let (_, n) = json(
                &d.state,
                get(&format!("/v1/review/next?auto=accept&{query}")),
            )
            .await;
            assert_eq!(n["total"], v["eligible"], "{query}: the view's count");
        }
        // The other bodies of the queue's filters take the range too.
        for (uri, body) in [
            (
                "/v1/review/reject-low",
                r#"{"dry_run": true, "min_score": 0.5, "date_from": "2026-10-22"}"#,
            ),
            (
                "/v1/review/accept-repeats",
                r#"{"dry_run": true, "date_to": "2026-10-21"}"#,
            ),
            (
                "/v1/review/suggest-overlaps",
                r#"{"dry_run": true, "date_from": "2026-10-21", "date_to": "2026-10-21"}"#,
            ),
            (
                "/v1/review/reject-low",
                r#"{"dry_run": true, "min_score": 0.5, "date_from": "2026-10-22",
                    "time_from": "00:00", "time_to": "23:00", "date_to": "2026-10-22"}"#,
            ),
            (
                "/v1/review/accept-repeats",
                r#"{"dry_run": true, "date_to": "2026-10-21", "time_to": "12:00"}"#,
            ),
            (
                "/v1/review/suggest-overlaps",
                r#"{"dry_run": true, "date_from": "2026-10-21", "time_from": "01:00",
                    "date_to": "2026-10-21", "time_to": "02:00"}"#,
            ),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::OK, "{uri}: {v}");
        }
        for (uri, body, field) in [
            (
                "/v1/review/accept-auto",
                r#"{"dry_run": true, "date_from": "2026-10-32"}"#,
                "date_from",
            ),
            (
                "/v1/review/reject-low",
                r#"{"dry_run": true, "min_score": 0.5, "date_to": "yesterday"}"#,
                "date_to",
            ),
            (
                "/v1/review/suggest-overlaps",
                r#"{"dry_run": true, "date_from": "2026-10-22", "date_to": "2026-10-21"}"#,
                "date_from",
            ),
            (
                "/v1/review/accept-auto",
                r#"{"dry_run": true, "time_from": "01:00"}"#,
                "time_from: needs date_from",
            ),
            (
                "/v1/review/reject-low",
                r#"{"dry_run": true, "min_score": 0.5, "date_to": "2026-10-21", "time_to": "1:00"}"#,
                "time_to",
            ),
            (
                "/v1/review/suggest-overlaps",
                r#"{"dry_run": true, "time_to": "01:00"}"#,
                "time_to: needs date_to",
            ),
            (
                "/v1/review/accept-repeats",
                r#"{"dry_run": true, "date_from": "2026-10-21", "time_from": "02:00",
                    "date_to": "2026-10-21", "time_to": "01:00"}"#,
                "date_from: 2026-10-21 02:00 is after",
            ),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{uri} {body}: {v}");
            let m = v["message"].as_str().unwrap();
            assert!(m.contains(field), "{uri} {body}: {m}");
        }

        // At most `limit`.
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/accept-auto",
                r#"{"dry_run": false, "limit": 1}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["eligible"].as_u64(), v["accepted"].as_u64()),
            (Some(2), Some(1))
        );
        assert!(
            v["message"].as_str().unwrap().contains("1 more eligible"),
            "{v}"
        );
        let (_, v) = json(&d.state, post_json("/v1/review/accept-auto", "{}")).await;
        assert_eq!(
            (v["eligible"].as_u64(), v["accepted"].as_u64()),
            (Some(1), Some(1)),
            "{v}"
        );
        assert_eq!(v["failed"], serde_json::json!([]));
        for rel in [&a, &c] {
            let f = Frame::resolve(&d.dir, rel)
                .unwrap()
                .labels()
                .unwrap()
                .unwrap();
            assert_eq!(f.status, labels::Status::Reviewed, "{rel}");
            assert!(f.bulk_accepted);
            assert!(f.reviewed_at.is_some());
            let states: Vec<labels::BoxState> = f.boxes.iter().map(|b| b.state).collect();
            assert_eq!(
                states,
                [labels::BoxState::Accepted, labels::BoxState::Rejected],
                "the person accepted, the suppressed dog a hard negative"
            );
        }
        let fb = Frame::resolve(&d.dir, &b)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap();
        assert_eq!(fb.status, labels::Status::Unreviewed);
        let (_, v) = json(&d.state, post_json("/v1/review/accept-auto", "{}")).await;
        assert_eq!(
            (v["eligible"].as_u64(), v["accepted"].as_u64()),
            (Some(0), Some(0))
        );

        // The re-check under the lock: a frame that changed is left alone.
        let ReviewCtx { dir, classes, .. } = review_ctx(&d.state);
        assert!(!accept_one(&dir, &b, &classes, "t").unwrap());
        assert!(accept_one(&dir, "ir/x/2026-10-22/nope.jpg", &classes, "t").is_err());

        // Bad requests.
        for (body, field) in [
            (r#"{"dry_run": true, "colour": "red"}"#, "unknown field"),
            (r#"{"limit": 0}"#, "limit"),
            (r#"{"limit": 20001}"#, "limit"),
            (r#"{"scene": "dusk"}"#, "scene"),
        ] {
            let (s, v) = json(&d.state, post_json("/v1/review/accept-auto", body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert!(
                v["message"].as_str().unwrap().contains(field),
                "{body}: {v}"
            );
        }
        let mut req = post_json("/v1/review/accept-auto", "{}");
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let big = format!(r#"{{"camera": "{}"}}"#, "x".repeat(SMALL_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json("/v1/review/accept-auto", &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    }
    #[tokio::test]
    async fn parked_and_rejected_spots_round_trip_and_a_camera_move_forgets_them() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Triage};
        let d = ds();
        let today = crate::clock::display_date(chrono::Utc::now());
        // Decisions dated today: put_frame's fixed date would fall out of the window.
        let dated = |stem: &str| {
            let rel = put_frame(
                &d.dir,
                stem,
                None,
                vec![auto_box("car", 0.4, Triage::Review)],
            );
            let old = d.dir.join("ir/cam/2026-10-21");
            let new = d.dir.join(format!("ir/cam/{today}"));
            std::fs::create_dir_all(&new).unwrap();
            for ext in ["jpg", "json", "labels.json"] {
                std::fs::rename(
                    old.join(format!("{stem}.{ext}")),
                    new.join(format!("{stem}.{ext}")),
                )
                .unwrap();
            }
            rel.replace("2026-10-21", &today)
        };
        for stem in ["00000000T000000000Z_a", "00000000T000000000Z_b"] {
            let rel = dated(stem);
            let mut f = labels_of(&d.dir, &rel);
            f.status = labels::Status::Reviewed;
            f.boxes[0].state = BoxState::Rejected;
            labels::write(&Frame::resolve(&d.dir, &rel).unwrap().labels, &f).unwrap();
        }
        let (s, v) = json(&d.state, get("/v1/review/spots?camera=cam")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["rejected"][0]["rejections"], 2, "{v}");
        assert_eq!(v["live"], 1);
        let (s, _) = json(&d.state, get("/v1/review/spots?camera=..%2Fx")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        // The page's "Real, parked": clamped to the frame, dated by the frame.
        let frame = put_frame(&d.dir, "20261021T010000000Z_c", None, vec![]);
        let body = serde_json::json!({
            "frame": frame, "label": "car", "bbox": [40.0, 4.0, 900.0, 40.0]
        })
        .to_string();
        let (s, v) = json(&d.state, post_json("/v1/review/spots/parked", &body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["new"].as_bool(), v["spot"]["from"].as_str()),
            (Some(true), Some("2026-10-21"))
        );
        assert_eq!(v["spot"]["bbox"][2], 64.0);
        let (_, v) = json(&d.state, post_json("/v1/review/spots/parked", &body)).await;
        assert_eq!(v["new"], false, "the same spot again");
        assert!(d.dir.join("spots/cam.json").is_file());
        let (_, v) = json(&d.state, get("/v1/review/spots?camera=cam")).await;
        assert_eq!(v["parked"]["64x48"].as_array().unwrap().len(), 1, "{v}");
        assert_eq!(v["live"], 2);

        // Refused: a frame that is not one, a bad box, a bad class, an unknown field.
        for (body, status) in [
            (
                r#"{"frame":"../x.jpg","label":"car","bbox":[1,1,9,9]}"#,
                StatusCode::NOT_FOUND,
            ),
            (
                &serde_json::json!({"frame": frame, "label": "car", "bbox": [70, 1, 90, 9]})
                    .to_string(),
                StatusCode::BAD_REQUEST,
            ),
            (
                &serde_json::json!({"frame": frame, "label": "", "bbox": [1, 1, 9, 9]}).to_string(),
                StatusCode::BAD_REQUEST,
            ),
            (
                &serde_json::json!({"frame": frame, "label": "car", "bbox": [1, 1, 9, 9], "x": 1})
                    .to_string(),
                StatusCode::BAD_REQUEST,
            ),
        ] {
            let (s, v) = json(&d.state, post_json("/v1/review/spots/parked", body)).await;
            assert_eq!(s, status, "{body}: {v}");
        }
        // Refused: what never parks (a person, an animal, a class this build cannot place), so
        // a page that offered it anyway writes nothing; nothing was added to the store.
        for label in ["person", "dog", "groundhog"] {
            let body = serde_json::json!({"frame": frame, "label": label, "bbox": [1, 1, 20, 20]})
                .to_string();
            let (s, v) = json(&d.state, post_json("/v1/review/spots/parked", &body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{label}: {v}");
            assert!(
                v["message"]
                    .as_str()
                    .unwrap()
                    .contains("not a class that parks"),
                "{v}"
            );
        }
        let (_, v) = json(&d.state, get("/v1/review/spots?camera=cam")).await;
        assert_eq!(v["parked"]["64x48"].as_array().unwrap().len(), 1, "{v}");

        // Retire one; again it is gone.
        let body = r#"{"camera":"cam","width":64,"height":48,"label":"car","bbox":[40,4,64,40]}"#;
        let (s, v) = json(&d.state, post_json("/v1/review/spots/retire", body)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        let (s, _) = json(&d.state, post_json("/v1/review/spots/retire", body)).await;
        assert_eq!(s, StatusCode::NOT_FOUND);

        // The camera moved: the rejected spot stops counting, a parked one retires.
        let body = serde_json::json!({
            "frame": frame, "label": "bus", "bbox": [1.0, 1.0, 20.0, 20.0]
        })
        .to_string();
        json(&d.state, post_json("/v1/review/spots/parked", &body)).await;
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/spots/moved", r#"{"camera":"cam"}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["retired"], 1);
        let (_, v) = json(&d.state, get("/v1/review/spots?camera=cam")).await;
        assert_eq!(v["live"], 0, "{v}");
        assert!(v["moved_at"].is_string());
        assert!(v["rejected"].as_array().unwrap().is_empty());
    }

    both_ways!(
        repeats_history_spot_edits_and_repeat_only_frames,
        repeats_history_spot_edits_and_repeat_only_frames_indexed,
        repeats_history_spot_edits_and_repeat_only_frames_in
    );

    async fn repeats_history_spot_edits_and_repeat_only_frames_in(way: Way) {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Triage};
        let d = way.ds();
        let car = || auto_box("car", 0.4, Triage::Review); // [2, 2, 30, 40] of 64 x 48
        // A frame the reviewer looked at: the car there was rejected as a reflection.
        let seen = put_frame(&d.dir, "20261021T000000000Z_seen", None, vec![car()]);
        let frame = Frame::resolve(&d.dir, &seen).unwrap();
        let mut f = labels_of(&d.dir, &seen);
        f.status = labels::Status::Reviewed;
        f.boxes[0].state = BoxState::Rejected;
        f.boxes[0].reject_reason = Some(labels::RejectReason::Reflection);
        labels::write(&frame.labels, &f).unwrap();
        let a = put_frame(&d.dir, "20261021T010000000Z_a", None, vec![car()]);
        let b = put_frame(
            &d.dir,
            "20261021T020000000Z_b",
            None,
            vec![car(), auto_box("dog", 0.4, Triage::Review)],
        );

        // History: the camera's decisions; a bad camera name is refused.
        let (s, v) = json(&d.state, get("/v1/review/history?camera=cam")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["decisions"].as_array().unwrap().len(), 1, "{v}");
        assert_eq!(v["decisions"][0]["reject_reason"], "reflection");
        assert_eq!(v["decisions"][0]["frame"], seen.as_str());
        let (_, v) = json(&d.state, get("/v1/review/history?camera=other")).await;
        assert_eq!(v["decisions"], serde_json::json!([]));
        let (s, _) = json(&d.state, get("/v1/review/history?camera=..%2Fx")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);

        // Reject the spot everywhere: dry run first, then for real.
        let body = |extra: &str| {
            format!(
                r#"{{"camera": "cam", "label": "car", "bbox": [2, 2, 30, 40], "width": 64,
                    "height": 48{extra}}}"#
            )
        };
        let skip = format!(r#", "dry_run": true, "skip_frame": "{b}""#);
        let (_, v) = json(&d.state, post_json("/v1/review/reject-spot", &body(&skip))).await;
        assert_eq!(
            v["eligible"].as_u64(),
            Some(1),
            "the frame on screen is left out: {v}"
        );
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/reject-spot", &body(r#", "dry_run": true"#)),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["changed"].as_u64()
            ),
            (Some(2), Some(2), Some(0))
        );
        assert_eq!(labels_of(&d.dir, &a).boxes[0].state, BoxState::Pending);
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/reject-spot",
                &body(r#", "reject_reason": "static_object""#),
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["changed"].as_u64(), Some(2), "{v}");
        let la = labels_of(&d.dir, &a);
        assert_eq!(la.boxes[0].state, BoxState::Rejected);
        assert_eq!(
            la.boxes[0].reject_reason,
            Some(labels::RejectReason::StaticObject)
        );
        // The bulk rule's rejections do not count as a look; the cache was dropped by the writes.
        let (_, v) = json(&d.state, get("/v1/review/history?camera=cam")).await;
        assert_eq!(v["decisions"].as_array().unwrap().len(), 1, "{v}");

        // Repeat-only: a (nothing pending) sorts last in the queue and is saved; b (the dog) not.
        let (_, v) = json(&d.state, get("/v1/review/next?auto=repeats")).await;
        assert_eq!(v["item"]["frame"], a.as_str(), "{v}");
        assert_eq!(v["counts"]["repeats_only"].as_u64(), Some(1), "{v}");
        let (_, v) = json(&d.state, get("/v1/review/next")).await;
        assert_eq!(
            v["item"]["frame"],
            b.as_str(),
            "repeat-only frames come last: {v}"
        );
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/accept-repeats", r#"{"dry_run": true}"#),
        )
        .await;
        assert_eq!(
            (s, v["eligible"].as_u64()),
            (StatusCode::OK, Some(1)),
            "{v}"
        );
        let (s, v) = json(&d.state, post_json("/v1/review/accept-repeats", "{}")).await;
        assert_eq!(
            (s, v["accepted"].as_u64()),
            (StatusCode::OK, Some(1)),
            "{v}"
        );
        assert_eq!(labels_of(&d.dir, &a).status, labels::Status::Reviewed);
        assert_eq!(labels_of(&d.dir, &b).status, labels::Status::Unreviewed);

        // Accept-spot needs 0.8 and no reason; bad input is refused.
        for (uri, extra) in [
            ("/v1/review/accept-spot", r#", "min_iou": 0.7"#),
            (
                "/v1/review/accept-spot",
                r#", "reject_reason": "rain_snow""#,
            ),
            ("/v1/review/reject-spot", r#", "reject_reason": "aliens""#),
            ("/v1/review/reject-spot", r#", "min_iou": 0.1"#),
        ] {
            let (s, v) = json(&d.state, post_json(uri, &body(extra))).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{uri} {extra}: {v}");
        }
        let (s, _) = json(
            &d.state,
            post_json(
                "/v1/review/reject-spot",
                r#"{"camera": "cam", "label": "car", "bbox": [5, 5, 1, 1], "width": 64, "height": 48}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, _) = json(
            &d.state,
            post_json("/v1/review/reject-spot", &body(r#", "nope": 1"#)),
        )
        .await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "unknown fields are refused");
    }

    #[tokio::test]
    async fn restore_reopened_asks_first_and_leaves_frames_with_pending_boxes_alone() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Triage};
        let d = ds();
        let reopen = |stem: &str, boxes: Vec<labels::LabelBox>| {
            let rel = put_frame(&d.dir, stem, None, boxes);
            let frame = Frame::resolve(&d.dir, &rel).unwrap();
            let mut f = labels_of(&d.dir, &rel);
            f.reviewed_at = Some("2026-10-01T00:00:00Z".into());
            f.disagreement = Some("re-label by sam3: 1 new box".into());
            labels::write(&frame.labels, &f).unwrap();
            rel
        };
        let mut no = auto_box("car", 0.7, Triage::Review);
        no.state = BoxState::Rejected;
        let done = reopen("a", vec![no]);
        let waiting = reopen("b", vec![auto_box("car", 0.7, Triage::Review)]);
        let never = put_frame(&d.dir, "c", None, Vec::new());

        let uri = "/v1/review/restore-reopened";
        let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["eligible"].as_u64(), v["restored"].as_u64()),
            (Some(1), Some(0))
        );
        assert_eq!(v["frames"], serde_json::json!([done]));
        assert_eq!(labels_of(&d.dir, &done).status, labels::Status::Unreviewed);

        let (s, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["eligible"].as_u64(), v["restored"].as_u64()),
            (Some(1), Some(1))
        );
        assert!(v["message"].as_str().unwrap().contains("Restored 1"), "{v}");
        let f = labels_of(&d.dir, &done);
        assert_eq!(f.status, labels::Status::Reviewed);
        assert_eq!(f.disagreement, None);
        assert_eq!(f.boxes[0].state, BoxState::Rejected);
        assert_eq!(
            labels_of(&d.dir, &waiting).status,
            labels::Status::Unreviewed
        );
        assert!(labels_of(&d.dir, &waiting).disagreement.is_some());
        assert_eq!(labels_of(&d.dir, &never).status, labels::Status::Unreviewed);

        // The filters narrow it, bad input is refused.
        let (s, v) = json(&d.state, post_json(uri, r#"{"camera": "other"}"#)).await;
        assert_eq!(
            (s, v["eligible"].as_u64()),
            (StatusCode::OK, Some(0)),
            "{v}"
        );
        let (s, _) = json(&d.state, post_json(uri, r#"{"limit": 0}"#)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST);
        let (s, _) = json(&d.state, post_json(uri, r#"{"nope": 1}"#)).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "unknown fields are refused");
    }

    #[tokio::test]
    async fn reject_low_rejects_only_pending_auto_boxes_below_the_score() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Triage};
        let d = ds();
        let a = put_frame(
            &d.dir,
            "a",
            None,
            vec![
                auto_box("person", 0.9, Triage::Accept),
                auto_box("person", 0.2, Triage::Review),
                auto_box("car", 0.1, Triage::Review),
            ],
        );
        let b = put_frame(
            &d.dir,
            "b",
            None,
            vec![auto_box("dog", 0.25, Triage::Review)],
        );
        let high = put_frame(
            &d.dir,
            "c",
            None,
            vec![auto_box("dog", 0.8, Triage::Accept)],
        );
        let reviewed = put_frame(
            &d.dir,
            "r",
            None,
            vec![auto_box("dog", 0.1, Triage::Review)],
        );
        let frame = Frame::resolve(&d.dir, &reviewed).unwrap();
        let mut f = labels_of(&d.dir, &reviewed);
        f.status = labels::Status::Reviewed;
        labels::write(&frame.labels, &f).unwrap();

        let uri = "/v1/review/reject-low";
        let (s, v) = json(
            &d.state,
            post_json(uri, r#"{"dry_run": true, "min_score": 0.3}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(2), Some(3), Some(0)),
            "{v}"
        );
        assert_eq!(
            labels_of(&d.dir, &a).boxes[1].state,
            BoxState::Pending,
            "a dry run writes nothing"
        );

        let (s, v) = json(&d.state, post_json(uri, r#"{"min_score": 0.3}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(2), Some(3), Some(2)),
            "{v}"
        );
        assert_eq!(v["failed"], serde_json::json!([]));
        let fa = labels_of(&d.dir, &a);
        assert_eq!(fa.status, labels::Status::Unreviewed);
        let states: Vec<BoxState> = fa.boxes.iter().map(|b| b.state).collect();
        assert_eq!(
            states,
            [BoxState::Pending, BoxState::Rejected, BoxState::Rejected]
        );
        assert_eq!(fa.boxes[1].reason.as_deref(), Some(bulk::LOW_SCORE_REASON));
        assert_eq!(labels_of(&d.dir, &b).boxes[0].state, BoxState::Rejected);
        assert_eq!(labels_of(&d.dir, &high).boxes[0].state, BoxState::Pending);
        let fr = labels_of(&d.dir, &reviewed);
        assert_eq!(
            (fr.status, fr.boxes[0].state),
            (labels::Status::Reviewed, BoxState::Pending),
            "a reviewed frame is left alone"
        );
        let (_, v) = json(&d.state, post_json(uri, r#"{"min_score": 0.3}"#)).await;
        assert_eq!(
            (v["eligible"].as_u64(), v["rejected"].as_u64()),
            (Some(0), Some(0))
        );

        // Bad requests.
        for (body, field) in [
            (r#"{"dry_run": true}"#, "min_score"),
            (r#"{"min_score": 0}"#, "min_score"),
            (r#"{"min_score": 1.5}"#, "min_score"),
            (r#"{"min_score": "high"}"#, "invalid JSON body"),
            (r#"{"min_score": 0.3, "colour": "red"}"#, "unknown field"),
            (r#"{"min_score": 0.3, "limit": 0}"#, "limit"),
            (r#"{"min_score": 0.3, "scene": "dusk"}"#, "scene"),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert!(
                v["message"].as_str().unwrap().contains(field),
                "{body}: {v}"
            );
        }
        let mut req = post_json(uri, r#"{"min_score": 0.9}"#);
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let req = super::super::test_util::anonymous(super::super::test_util::from_peer(
            post_json(uri, r#"{"min_score": 0.9}"#),
            super::super::test_util::REMOTE,
        ));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        assert_eq!(labels_of(&d.dir, &high).boxes[0].state, BoxState::Pending);
        let big = format!(
            r#"{{"min_score": 0.3, "camera": "{}"}}"#,
            "x".repeat(SMALL_BODY_LIMIT)
        );
        let (s, _) = json(&d.state, post_json(uri, &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    }

    both_ways!(
        reject_stacked_spans_reviewed_frames_and_counts_what_is_left,
        reject_stacked_spans_reviewed_frames_and_counts_what_is_left_indexed,
        reject_stacked_spans_reviewed_frames_and_counts_what_is_left_in
    );

    async fn reject_stacked_spans_reviewed_frames_and_counts_what_is_left_in(way: Way) {
        use crate::collect::labels::bulk::test_support::{
            auto_box, labels_of, put_frame, put_frame_at,
        };
        use labels::{BoxState, RejectReason, Status, Triage};
        let car = |bbox: [f32; 4], score: f32| labels::LabelBox {
            bbox,
            state: BoxState::Accepted,
            ..auto_box("car", score, Triage::Accept)
        };
        let (a, near, small) = (
            [0.0, 0.0, 40.0, 40.0],
            [0.0, 0.0, 40.0, 38.0],
            [5.0, 5.0, 25.0, 25.0],
        );
        let d = way.ds_with(|c| {
            c.collect.classes = ["person", "car"].map(String::from).to_vec();
        });
        let reviewed = put_frame(
            &d.dir,
            "r",
            None,
            vec![car(a, 0.9), car(near, 0.4), car(small, 0.3)],
        );
        let other = put_frame_at(
            &d.dir,
            "drive",
            "o",
            (64, 48),
            None,
            vec![car(a, 0.9), car(near, 0.4)],
        );
        for rel in [&reviewed, &other] {
            let frame = Frame::resolve(&d.dir, rel).unwrap();
            let mut f = labels_of(&d.dir, rel);
            f.status = Status::Reviewed;
            f.reviewed_at = Some("2026-10-01T00:00:00Z".into());
            labels::write(&frame.labels, &f).unwrap();
        }

        let uri = "/v1/review/reject-stacked";
        let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64(),
                v["overlaps_left"].as_u64()
            ),
            (Some(2), Some(2), Some(0), Some(1)),
            "{v}"
        );
        assert!(
            v["message"].as_str().unwrap().contains("Would reject 2"),
            "{v}"
        );
        assert_eq!(
            labels_of(&d.dir, &reviewed).boxes[1].state,
            BoxState::Accepted,
            "a dry run writes nothing"
        );

        // One camera first; the page's Frames filter does not narrow it.
        let one = r#"{"camera": "drive", "source": "queue"}"#;
        let (s, v) = json(&d.state, post_json(uri, one)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["rejected"], 1, "{v}");
        assert_eq!(v["overlaps_left"], 0, "{v}");
        assert_eq!(
            labels_of(&d.dir, &reviewed).boxes[1].state,
            BoxState::Accepted,
            "another camera"
        );

        let (s, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64(),
                v["overlaps_left"].as_u64()
            ),
            (Some(1), Some(1), Some(1), Some(1)),
            "{v}"
        );
        assert_eq!(v["failed"], serde_json::json!([]));
        assert_eq!(v["frames"], serde_json::json!([reviewed.clone()]));
        let m = v["message"].as_str().unwrap();
        assert!(
            m.contains("Rejected 1 stacked") && m.contains("overlapping boxes"),
            "{m}"
        );
        let f = labels_of(&d.dir, &reviewed);
        assert_eq!(f.status, Status::Reviewed);
        assert_eq!(f.reviewed_at.as_deref(), Some("2026-10-01T00:00:00Z"));
        assert_eq!(f.boxes[1].state, BoxState::Rejected);
        assert_eq!(f.boxes[1].reject_reason, Some(RejectReason::Duplicate));
        assert_eq!(f.boxes[2].state, BoxState::Accepted, "nested: a reviewer's");

        // Run again: nothing to do, the overlap still waits. The queue's filter finds it.
        let (_, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["rejected"].as_u64(),
                v["overlaps_left"].as_u64()
            ),
            (Some(0), Some(0), Some(1)),
            "{v}"
        );
        let next = "/v1/review/next?auto=overlaps&status=reviewed";
        let (s, v) = json(
            &d.state,
            Request::builder().uri(next).body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["item"]["frame"], serde_json::json!(reviewed), "{v}");
        assert_eq!(v["total"], 1, "{v}");

        // Bad requests.
        for (body, field) in [
            (r#"{"min_score": 0.3}"#, "unknown field"),
            (r#"{"limit": 0}"#, "limit"),
            (r#"{"limit": 20001}"#, "limit"),
            (r#"{"scene": "dusk"}"#, "scene"),
            (r#"{"source": "nope"}"#, "source"),
            (r#"{"dry_run": "yes"}"#, "invalid JSON body"),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert!(
                v["message"].as_str().unwrap().contains(field),
                "{body}: {v}"
            );
        }
        let mut req = post_json(uri, "{}");
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let req = super::super::test_util::anonymous(super::super::test_util::from_peer(
            post_json(uri, "{}"),
            super::super::test_util::REMOTE,
        ));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let big = format!(r#"{{"camera": "{}"}}"#, "x".repeat(SMALL_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json(uri, &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn reject_other_class_rejects_only_pending_proposals_off_the_list() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Origin, Source, Triage};
        let model = |label: &str| labels::LabelBox {
            source: Source::Model,
            origin: Some(Origin::Prediction),
            auto: Default::default(),
            ..auto_box(label, 0.7, Triage::Review)
        };
        let d = ds_with(|c| {
            c.collect.classes = ["person", "car", "potted plant"].map(String::from).to_vec();
        });
        let a = put_frame(
            &d.dir,
            "a",
            None,
            vec![
                model("person"),
                model("clock"),
                model("pottedplant"),
                auto_box("clock", 0.9, Triage::Review),
            ],
        );
        let b = put_frame(&d.dir, "b", None, vec![model("parking meter")]);
        let on_list = put_frame(&d.dir, "c", None, vec![model("car")]);
        let reviewed = put_frame(&d.dir, "r", None, vec![model("clock")]);
        let frame = Frame::resolve(&d.dir, &reviewed).unwrap();
        let mut f = labels_of(&d.dir, &reviewed);
        f.status = labels::Status::Reviewed;
        f.boxes[0].state = BoxState::Accepted;
        labels::write(&frame.labels, &f).unwrap();

        let uri = "/v1/review/reject-other-class";
        let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["relabelled"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(2), Some(4), Some(1), Some(0)),
            "{v}"
        );
        assert_eq!(
            v["reviewed_with_unwanted"],
            serde_json::json!({"frames": 1, "boxes": 1, "drawn": 0, "classes": ["clock"]})
        );
        assert_eq!(
            labels_of(&d.dir, &a).boxes[1].state,
            BoxState::Pending,
            "a dry run writes nothing"
        );

        let (s, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["relabelled"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(2), Some(4), Some(1), Some(2)),
            "{v}"
        );
        assert_eq!(v["reviewed_with_unwanted"]["frames"], 1, "{v}");
        assert_eq!(v["failed"], serde_json::json!([]));
        assert!(
            v["message"].as_str().unwrap().contains("Renamed 1 box"),
            "{v}"
        );
        let fa = labels_of(&d.dir, &a);
        assert_eq!(fa.status, labels::Status::Unreviewed);
        let got: Vec<(&str, BoxState)> = fa
            .boxes
            .iter()
            .map(|b| (b.label.as_str(), b.state))
            .collect();
        assert_eq!(
            got,
            [
                ("person", BoxState::Pending),
                ("clock", BoxState::Rejected),
                ("potted plant", BoxState::Pending),
                ("clock", BoxState::Rejected),
            ]
        );
        assert_eq!(
            fa.boxes[1].reason.as_deref(),
            Some(bulk::OTHER_CLASS_REASON)
        );
        assert_eq!(fa.boxes[2].model_label.as_deref(), Some("pottedplant"));
        assert_eq!(labels_of(&d.dir, &b).boxes[0].state, BoxState::Rejected);
        assert_eq!(
            labels_of(&d.dir, &on_list).boxes[0].state,
            BoxState::Pending
        );
        let fr = labels_of(&d.dir, &reviewed);
        assert_eq!(
            (fr.status, fr.boxes[0].state),
            (labels::Status::Reviewed, BoxState::Accepted),
            "a reviewed frame is left alone"
        );
        let (_, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(
            (v["eligible"].as_u64(), v["rejected"].as_u64()),
            (Some(0), Some(0))
        );

        // Bad requests.
        for (body, field) in [
            (r#"{"min_score": 0.3}"#, "unknown field"),
            (r#"{"limit": 0}"#, "limit"),
            (r#"{"scene": "dusk"}"#, "scene"),
            (r#"{"dry_run": "yes"}"#, "invalid JSON body"),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert!(
                v["message"].as_str().unwrap().contains(field),
                "{body}: {v}"
            );
        }
        let mut req = post_json(uri, "{}");
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let req = super::super::test_util::anonymous(super::super::test_util::from_peer(
            post_json(uri, "{}"),
            super::super::test_util::REMOTE,
        ));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let big = format!(r#"{{"camera": "{}"}}"#, "x".repeat(SMALL_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json(uri, &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    }

    #[tokio::test]
    async fn hiding_a_class_rejects_its_pending_boxes_and_asks_about_reviewed_ones() {
        use crate::collect::labels::bulk::test_support::{auto_box, labels_of, put_frame};
        use labels::{BoxState, Origin, Source, Status, Triage};
        let model = |label: &str| labels::LabelBox {
            source: Source::Model,
            origin: Some(Origin::Prediction),
            auto: Default::default(),
            ..auto_box(label, 0.7, Triage::Review)
        };
        let d = ds_with(|c| {
            c.collect.classes = ["person", "car", "dog"].map(String::from).to_vec();
        });
        let mut human = auto_box("car", 0.9, Triage::Review);
        human.source = Source::Human;
        human.score = None;
        let u = put_frame(
            &d.dir,
            "u",
            None,
            vec![
                model("person"),
                model("car"),
                auto_box("car", 0.9, Triage::Accept),
                auto_box("dog", 0.8, Triage::Review),
                human.clone(),
            ],
        );
        let r = put_frame(&d.dir, "r", None, vec![model("person"), model("car")]);
        let frame = Frame::resolve(&d.dir, &r).unwrap();
        let mut f = labels_of(&d.dir, &r);
        f.status = Status::Reviewed;
        for b in &mut f.boxes {
            b.state = BoxState::Accepted;
        }
        // One more, drawn by hand.
        let mut drawn = human.clone();
        drawn.state = BoxState::Added;
        f.boxes.push(drawn);
        labels::write(&frame.labels, &f).unwrap();

        // An unchanged save rejects nothing.
        let uri = "/v1/review/classes";
        let (s, v) = json(
            &d.state,
            post_json(uri, r#"{"classes": ["person", "car", "dog"]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["auto_rejected"]["boxes"], 0, "{v}");
        assert_eq!(v["reviewed_with_unwanted"]["frames"], 0, "{v}");
        assert_eq!(labels_of(&d.dir, &u).boxes[1].state, BoxState::Pending);

        // `car` hidden, `dog` dropped from the list.
        let (s, v) = json(
            &d.state,
            post_json(uri, r#"{"classes": ["person", "car"], "hidden": ["car"]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["hidden"], serde_json::json!(["car"]));
        assert_eq!(v["newly_unwanted"], serde_json::json!(["car", "dog"]));
        assert_eq!(
            v["auto_rejected"],
            serde_json::json!({"frames": 1, "boxes": 3, "relabelled": 0, "failed": []}),
            "{v}"
        );
        assert_eq!(
            v["reviewed_with_unwanted"],
            serde_json::json!({"frames": 1, "boxes": 2, "drawn": 1, "classes": ["car"]})
        );
        let fu = labels_of(&d.dir, &u);
        assert_eq!(fu.status, Status::Unreviewed);
        let got: Vec<(&str, BoxState)> = fu
            .boxes
            .iter()
            .map(|b| (b.label.as_str(), b.state))
            .collect();
        assert_eq!(
            got,
            [
                ("person", BoxState::Pending),
                ("car", BoxState::Rejected),
                ("car", BoxState::Rejected),
                ("dog", BoxState::Rejected),
                ("car", BoxState::Pending),
            ],
            "a human box is left to the reviewer"
        );
        assert!(
            fu.boxes[1..4]
                .iter()
                .all(|b| b.reason.as_deref() == Some(bulk::OTHER_CLASS_REASON))
        );
        assert_eq!(
            labels_of(&d.dir, &r).boxes[1].state,
            BoxState::Accepted,
            "reviewed frames wait for the question"
        );
        // A frame without a label file is pre-filled without the hidden class.
        let fresh = put_frame_with_record(&d, "fresh", &["person", "car"]);
        let q = encode_uri_component(&fresh);
        let (_, v) = json(
            &d.state,
            Request::get(format!("/v1/review/labels?frame={q}"))
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        let labels: Vec<&str> = v["labels"]["boxes"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["label"].as_str().unwrap())
            .collect();
        assert_eq!(labels, ["person"], "{v}");
        assert_eq!(v["hidden"], serde_json::json!(["car"]));

        // The reviewed frames, on request.
        let uri = "/v1/review/reject-unwanted-reviewed";
        let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(1), Some(2), Some(0)),
            "{v}"
        );
        assert_eq!(v["drawn"], 1, "{v}");
        assert_eq!(v["classes"], serde_json::json!(["car"]));
        assert_eq!(labels_of(&d.dir, &r).boxes[1].state, BoxState::Accepted);
        let (s, v) = json(&d.state, post_json(uri, "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (
                v["eligible"].as_u64(),
                v["boxes"].as_u64(),
                v["rejected"].as_u64()
            ),
            (Some(1), Some(2), Some(1)),
            "{v}"
        );
        assert_eq!(v["drawn"], 1, "{v}");
        let said = v["message"].as_str().unwrap();
        assert!(said.contains("1 of these boxes was drawn by hand"), "{v}");
        assert_eq!(v["frames"], serde_json::json!([r.clone()]));
        let fr = labels_of(&d.dir, &r);
        assert_eq!(
            (fr.status, fr.boxes[0].state, fr.boxes[1].state),
            (Status::Reviewed, BoxState::Accepted, BoxState::Rejected)
        );
        let (_, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
        assert_eq!(v["eligible"], 0, "{v}");

        // Bad requests and the guards.
        for (body, field) in [
            (r#"{"scene": "day"}"#, "unknown field"),
            (r#"{"limit": 0}"#, "limit"),
            (r#"{"dry_run": "yes"}"#, "invalid JSON body"),
        ] {
            let (s, v) = json(&d.state, post_json(uri, body)).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{body}: {v}");
            assert!(
                v["message"].as_str().unwrap().contains(field),
                "{body}: {v}"
            );
        }
        let mut req = post_json(uri, "{}");
        req.headers_mut()
            .insert("origin", "http://evil.example".parse().unwrap());
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
        let req = super::super::test_util::anonymous(super::super::test_util::from_peer(
            post_json(uri, "{}"),
            super::super::test_util::REMOTE,
        ));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let big = format!(r#"{{"limit": 1{}}}"#, " ".repeat(SMALL_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json(uri, &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
    }

    /// QA-242: every bulk route that changes frames drops the Refine tab's caches
    /// ([`bulk_routes::wrote`]) once, a dry run never. Counted per folder
    /// ([`bulk_routes::wrote_count`]): other tests drop the process's caches too, so a cache gone
    /// after the call alone would prove nothing; a route that skipped the drop leaves its count at
    /// 0. The kept open count, held right before the call, is gone after it as well.
    #[tokio::test]
    async fn every_bulk_route_that_writes_drops_the_refine_caches() {
        use crate::collect::labels::bulk::test_support::{auto_box, put_frame as put_boxes};
        use labels::{BoxState, Origin, RejectReason, Source, Triage};
        fn model(label: &str) -> labels::LabelBox {
            labels::LabelBox {
                source: Source::Model,
                origin: Some(Origin::Prediction),
                auto: Default::default(),
                ..auto_box(label, 0.7, Triage::Review)
            }
        }
        fn with(state: BoxState, b: labels::LabelBox) -> labels::LabelBox {
            labels::LabelBox { state, ..b }
        }
        fn edit(dir: &std::path::Path, rel: &str, change: impl FnOnce(&mut LabelFile)) {
            let frame = Frame::resolve(dir, rel).unwrap();
            let mut f = frame.labels().unwrap().unwrap();
            change(&mut f);
            labels::write(&frame.labels, &f).unwrap();
        }
        let spot =
            r#""camera": "cam", "label": "car", "bbox": [2, 2, 30, 40], "width": 64, "height": 48"#;
        /// Route, body fields, what the folder holds first.
        type Case = (&'static str, String, fn(&std::path::Path));
        let cases: [Case; 9] = [
            ("/v1/review/accept-auto", String::new(), |dir| {
                let a = put_frame(dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
                put_auto_labels(dir, &a, true);
            }),
            (
                "/v1/review/reject-low",
                r#""min_score": 0.3"#.into(),
                |dir| {
                    put_boxes(dir, "a", None, vec![auto_box("dog", 0.1, Triage::Review)]);
                },
            ),
            ("/v1/review/accept-repeats", String::new(), |dir| {
                let mut car = with(BoxState::Rejected, auto_box("car", 0.4, Triage::Review));
                car.reject_reason = Some(RejectReason::StaticObject);
                let rel = put_boxes(dir, "a", None, vec![car]);
                edit(dir, &rel, |f| f.repeat_spot = true);
            }),
            ("/v1/review/reject-stacked", String::new(), |dir| {
                let car = |bbox, score| labels::LabelBox {
                    bbox,
                    ..with(BoxState::Accepted, auto_box("car", score, Triage::Accept))
                };
                put_boxes(
                    dir,
                    "a",
                    None,
                    vec![
                        car([0.0, 0.0, 40.0, 40.0], 0.9),
                        car([0.0, 0.0, 40.0, 38.0], 0.4),
                    ],
                );
            }),
            ("/v1/review/restore-reopened", String::new(), |dir| {
                let car = with(BoxState::Rejected, auto_box("car", 0.7, Triage::Review));
                let rel = put_boxes(dir, "a", None, vec![car]);
                edit(dir, &rel, |f| {
                    f.reviewed_at = Some("2026-10-01T00:00:00Z".into());
                    f.disagreement = Some("re-label by sam3: 1 new box".into());
                });
            }),
            ("/v1/review/reject-other-class", String::new(), |dir| {
                put_boxes(dir, "a", None, vec![model("clock")]);
            }),
            (
                "/v1/review/reject-unwanted-reviewed",
                String::new(),
                |dir| {
                    let rel = put_boxes(
                        dir,
                        "a",
                        None,
                        vec![with(BoxState::Accepted, model("clock"))],
                    );
                    edit(dir, &rel, |f| f.status = labels::Status::Reviewed);
                },
            ),
            (
                "/v1/review/reject-spot",
                format!(r#"{spot}, "reject_reason": "static_object""#),
                |dir| {
                    put_boxes(dir, "a", None, vec![auto_box("car", 0.4, Triage::Review)]);
                },
            ),
            ("/v1/review/accept-spot", spot.to_string(), |dir| {
                put_boxes(dir, "a", None, vec![auto_box("car", 0.4, Triage::Review)]);
            }),
        ];
        for (uri, fields, setup) in cases {
            let d = ds_with(|c| {
                c.collect.classes = ["person", "car", "dog"].map(String::from).to_vec();
            });
            setup(&d.dir);
            let ctx = review_ctx(&d.state);
            let sep = if fields.is_empty() { "" } else { ", " };
            let dry = format!(r#"{{{fields}{sep}"dry_run": true}}"#);
            let (s, v) = json(&d.state, post_json(uri, &dry)).await;
            assert_eq!(s, StatusCode::OK, "{uri} dry run: {v}");
            assert_eq!(
                bulk_routes::wrote_count(&d.dir),
                0,
                "{uri}: a dry run drops nothing"
            );
            // Held right before the call (a drop by another test meanwhile: once more).
            let open = super::super::refine::keep_open_now;
            let kept =
                open(&d.dir, &ctx.classes, &ctx.hidden) || open(&d.dir, &ctx.classes, &ctx.hidden);
            let (s, v) = json(&d.state, post_json(uri, &format!("{{{fields}}}"))).await;
            assert_eq!(s, StatusCode::OK, "{uri}: {v}");
            assert_eq!(
                bulk_routes::wrote_count(&d.dir),
                1,
                "{uri} changed a frame and drops the Refine caches once: {v}"
            );
            if kept {
                assert!(
                    super::super::refine::kept_open(&d.dir, &ctx.classes, &ctx.hidden).is_none(),
                    "{uri}: the kept open count is gone"
                );
            }
        }
    }

    /// A queued frame `<stem>` of `d` whose sidecar predicts `labels`, without a label file.
    fn put_frame_with_record(d: &Ds, stem: &str, labels: &[&str]) -> String {
        let rel = crate::collect::labels::bulk::test_support::put_frame(&d.dir, stem, None, vec![]);
        let frame = Frame::resolve(&d.dir, &rel).unwrap();
        std::fs::remove_file(&frame.labels).unwrap();
        let mut rec = frame.record().unwrap();
        rec.predictions = labels
            .iter()
            .zip([1.0_f32, 21.0, 41.0])
            .map(|(l, x)| Det {
                label: (*l).into(),
                score: 0.9,
                bbox: [x, 1.0, x + 14.0, 30.0],
            })
            .collect();
        std::fs::write(&frame.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
        rel
    }

    #[tokio::test]
    async fn a_new_dataset_folder_is_not_an_unplugged_drive() {
        let d = ds();
        let new = d.root.join("not-yet");
        d.state
            .config
            .update("test", |c| {
                c.collect.dir = Some(new.clone());
                Ok(())
            })
            .unwrap();
        let ctx = review_ctx(&d.state);
        assert_eq!(ctx.dir, new);
        assert_eq!(ctx.folder_problem(), None);
        // Its parent gone too is a drive that is not there.
        let gone = d.root.join("drive").join("frames");
        assert!(
            d.state
                .config_read()
                .collect
                .review_folder_problem(&gone)
                .is_some()
        );
    }

    both_ways!(
        a_missing_folder_under_review_is_named_not_taken_for_an_empty_dataset,
        a_missing_folder_under_review_is_named_not_taken_for_an_empty_dataset_indexed,
        a_missing_folder_under_review_is_named_not_taken_for_an_empty_dataset_in
    );

    async fn a_missing_folder_under_review_is_named_not_taken_for_an_empty_dataset_in(way: Way) {
        let d = way.ds();
        let rel = put_frame(&d.dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(d.dir.clone());
                Ok(())
            })
            .unwrap();
        // The drive is unplugged.
        let moved = d.root.join("unplugged");
        std::fs::rename(&d.dir, &moved).unwrap();
        let (s, v) = json(
            &d.state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["folder_missing"], true, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains("not available"), "{m}");
        assert!(m.contains(&d.dir.display().to_string()), "{m}");
        assert!(m.contains("connect the drive"), "{m}");
        // A save says so too, rather than "not a frame of the dataset".
        let (s, v) = json(
            &d.state,
            Request::post(format!("/v1/review/labels?frame={rel}"))
                .header("content-type", "application/json")
                .body(Body::from(
                    serde_json::to_vec(&LabelFile::default()).unwrap(),
                ))
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v["folder_missing"], true, "{v}");
        assert!(
            v["message"].as_str().unwrap().contains("not available"),
            "{v}"
        );
        let (s, v) = json(
            &d.state,
            Request::post("/v1/review/export")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v["folder_missing"], true, "{v}");
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v["folder_missing"], true, "{v}");
        // Back again: the frame is there, nothing happened to it.
        std::fs::rename(&moved, &d.dir).unwrap();
        let (s, v) = json(
            &d.state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK);
        assert!(v.get("folder_missing").is_none(), "{v}");
        assert_eq!(v["total"], 1, "{v}");
    }

    /// P1: every route that works on the folder under review says it is missing (503,
    /// `folder_missing`), dry runs too, and none makes it.
    #[tokio::test]
    async fn every_route_on_the_folder_under_review_names_a_missing_folder() {
        let d = ds();
        let rel = put_frame(&d.dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        let q = encode_uri_component(&rel);
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(d.dir.clone());
                c.collect.dir = Some(d.root.join("collected"));
                Ok(())
            })
            .unwrap();
        std::fs::rename(&d.dir, d.root.join("unplugged")).unwrap();
        // The page has asked once (its next question may come with the parent made again).
        assert!(review_ctx(&d.state).folder_problem().is_some());
        let src = d.root.join("labels");
        std::fs::create_dir(&src).unwrap();
        let spot = r#""camera": "cam", "label": "car", "bbox": [2, 2, 30, 40]"#;
        let sized = format!(r#"{spot}, "width": 64, "height": 48"#);
        let mut posts: Vec<(&str, String)> = Vec::new();
        for (uri, fields) in [
            ("/v1/review/accept-auto", ""),
            ("/v1/review/accept-repeats", ""),
            ("/v1/review/reject-low", r#""min_score": 0.3"#),
            ("/v1/review/reject-stacked", ""),
            ("/v1/review/restore-reopened", ""),
            ("/v1/review/suggest-overlaps", ""),
            ("/v1/review/reject-other-class", ""),
            ("/v1/review/reject-unwanted-reviewed", ""),
            ("/v1/review/reject-spot", sized.as_str()),
            ("/v1/review/accept-spot", sized.as_str()),
        ] {
            for dry in [true, false] {
                let sep = if fields.is_empty() { "" } else { ", " };
                posts.push((uri, format!(r#"{{{fields}{sep}"dry_run": {dry}}}"#)));
            }
        }
        posts.push((
            "/v1/review/spots/parked",
            format!(r#"{{"frame": "{rel}", "label": "car", "bbox": [2, 2, 30, 40]}}"#),
        ));
        posts.push(("/v1/review/spots/retire", format!("{{{sized}}}")));
        posts.push(("/v1/review/spots/moved", r#"{"camera": "cam"}"#.into()));
        posts.push(("/v1/review/export", "{}".into()));
        posts.push(("/v1/review/rescan", "{}".into()));
        posts.push(("/v1/review/rescan", r#"{"repair_index": true}"#.into()));
        posts.push((
            "/v1/review/import",
            serde_json::json!({ "dir": src }).to_string(),
        ));
        let save = format!("/v1/review/labels?frame={q}");
        posts.push((&save, serde_json::to_string(&LabelFile::default()).unwrap()));
        let mut requests: Vec<(String, Request<Body>)> = posts
            .iter()
            .map(|(uri, body)| (format!("{uri} {body}"), post_json(uri, body)))
            .collect();
        for uri in [
            "/v1/review/history?camera=cam".to_string(),
            "/v1/review/spots?camera=cam".into(),
            format!("/v1/review/labels?frame={q}"),
            format!("/v1/dataset/image?path={q}"),
            format!("/v1/dataset/sidecar?path={q}"),
        ] {
            requests.push((uri.clone(), get(&uri)));
        }
        let mut wrong = Vec::new();
        // A new route is added above, or here when it does not need the folder.
        let not_needed = [
            "/train/review",
            "/v1/review/next",
            "/v1/review/classes",
            "/v1/review/class-catalog",
            "/v1/review/folder",
        ];
        for (route, _) in super::routes() {
            let asked = requests.iter().any(|(what, _)| {
                what.strip_prefix(route)
                    .is_some_and(|rest| rest.is_empty() || rest.starts_with([' ', '?']))
            });
            if !asked && !not_needed.contains(&route) {
                wrong.push(format!("{route} is not asked here"));
            }
        }
        for (what, req) in requests {
            let (s, v) = json(&d.state, req).await;
            let said = v["message"].as_str().unwrap_or_default();
            if s != StatusCode::SERVICE_UNAVAILABLE
                || v["folder_missing"] != true
                || !said.contains(&d.dir.display().to_string())
            {
                wrong.push(format!("{what}: {s} {v}"));
            }
            if d.dir.exists() {
                wrong.push(format!("{what}: made the folder"));
                std::fs::remove_dir_all(&d.dir).unwrap();
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    /// A frame whose label file is gone when its turn comes is neither done nor failed, so a bulk
    /// answer asks for the folder whenever not every matching frame was done.
    #[tokio::test]
    async fn a_bulk_answer_names_the_folder_unless_every_frame_was_done() {
        let d = ds();
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(d.dir.clone());
                Ok(())
            })
            .unwrap();
        std::fs::create_dir_all(&d.dir).unwrap();
        let ctx = review_ctx(&d.state);
        assert!(ctx.folder_problem().is_none());
        std::fs::rename(&d.dir, d.root.join("unplugged")).unwrap();
        for (eligible, done_count, answer) in [
            (2, 2, StatusCode::OK),
            (2, 1, StatusCode::SERVICE_UNAVAILABLE),
            (0, 0, StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let o = bulk::BulkOutcome {
                eligible,
                done_count,
                ..Default::default()
            };
            let r = ctx.bulk_answer(&o, serde_json::json!({}));
            assert_eq!(r.status(), answer, "{done_count} of {eligible}");
            if done_count == 1 {
                let b = axum::body::to_bytes(r.into_body(), 4096).await.unwrap();
                let said = String::from_utf8_lossy(&b).into_owned();
                assert!(
                    said.contains("1 frame(s) were changed before it went"),
                    "{said}"
                );
            }
        }
    }

    /// Review round 2: the drive goes while a save or a bulk run waits for the folder's lock. That is
    /// what the answer says, not that someone else saved the frame, nor "the frame is gone". (Windows
    /// does not rename a folder with an open file in it, so the test cannot take the drive away there.)
    #[cfg(unix)]
    #[tokio::test]
    async fn a_folder_that_goes_during_a_write_is_named_too() {
        let d = ds();
        let rel = put_frame(&d.dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        put_auto_labels(&d.dir, &rel, true);
        let file = Frame::resolve(&d.dir, &rel).unwrap().labels;
        let mut auto = labels::read(&file).unwrap().unwrap();
        auto.boxes[0].source = labels::Source::Auto;
        labels::write(&file, &auto).unwrap();
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(d.dir.clone());
                Ok(())
            })
            .unwrap();
        let save = format!("/v1/review/labels?frame={}", encode_uri_component(&rel));
        let (_, l) = json(&d.state, get(&save)).await;
        let with_revision = format!("{save}&revision={}", l["revision"].as_str().unwrap());
        let labels = l["labels"].to_string();
        let before = std::fs::read(&file).unwrap();
        let away = d.root.join("unplugged");
        for (uri, body) in [
            (with_revision.as_str(), labels.as_str()),
            (&save, &labels),
            ("/v1/review/accept-auto", "{}"),
            ("/v1/review/reject-low", r#"{"min_score": 0.95}"#),
        ] {
            let held = std::fs::File::create(d.dir.join(".labels.lock")).unwrap();
            fs4::FileExt::lock(&held).unwrap();
            let (state, req) = (d.state.clone(), post_json(uri, body));
            let answer = tokio::spawn(async move { json(&state, req).await });
            tokio::time::sleep(std::time::Duration::from_millis(400)).await;
            assert!(!answer.is_finished(), "{uri} waits for the lock");
            std::fs::rename(&d.dir, &away).unwrap();
            drop(held);
            let (s, v) = answer.await.unwrap();
            assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {v}");
            assert_eq!(v["folder_missing"], true, "{uri}: {v}");
            let said = v["message"].as_str().unwrap();
            assert!(said.contains(&d.dir.display().to_string()), "{said}");
            assert!(!d.dir.exists(), "{uri} made the folder");
            std::fs::rename(&away, &d.dir).unwrap();
            assert_eq!(std::fs::read(&file).unwrap(), before, "{uri}");
        }
        // Back again: the same save goes through at the revision the page holds.
        let (s, v) = json(&d.state, post_json(&with_revision, &labels)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
    }

    /// Review round 1 of P1: with the dataset folder itself under review and its drive's folder made
    /// again by something else, a route still says the folder is missing and makes nothing there.
    #[tokio::test]
    async fn a_drive_folder_made_again_does_not_make_the_dataset_folder_new() {
        let d = ds();
        let drive = d.root.join("drive");
        let dir = drive.join("dataset");
        std::fs::create_dir(&drive).unwrap();
        d.state
            .config
            .update("test", |c| {
                c.collect.dir = Some(dir.clone());
                Ok(())
            })
            .unwrap();
        put_frame(&dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        let total = async || {
            let (s, v) = json(&d.state, get("/v1/review/next")).await;
            assert_eq!(s, StatusCode::OK, "{v}");
            (v["total"].as_u64(), v["folder_missing"] == true)
        };
        assert_eq!(total().await, (Some(1), false));
        let away = d.root.join("away");
        std::fs::rename(&drive, &away).unwrap();
        std::fs::create_dir(&drive).unwrap();
        assert!(total().await.1);
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/accept-auto", r#"{"dry_run": true}"#),
        )
        .await;
        assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert!(!dir.exists());
        std::fs::remove_dir(&drive).unwrap();
        std::fs::rename(&away, &drive).unwrap();
        assert_eq!(total().await, (Some(1), false));
    }

    /// Review round 1 of P1: the auto-label preview and start refuse a missing folder like Review's
    /// own routes, not with "0 frames".
    #[tokio::test]
    async fn the_autolabel_routes_name_a_missing_folder() {
        let d = ds();
        let gone = d.root.join("unplugged");
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(gone.clone());
                Ok(())
            })
            .unwrap();
        for uri in ["/v1/autolabel/preview", "/train/autolabel/start"] {
            let req = Request::post(uri)
                .header(header::CONTENT_TYPE, "application/x-www-form-urlencoded")
                .header(header::ACCEPT, "application/json")
                .body(Body::from("mode=labelers&gdino=tiny"))
                .unwrap();
            let (s, v) = json(&d.state, req).await;
            assert_eq!(s, StatusCode::SERVICE_UNAVAILABLE, "{uri}: {v}");
            assert_eq!(v["folder_missing"], true, "{uri}: {v}");
            let m = v["message"].as_str().unwrap();
            assert!(m.contains(&gone.display().to_string()), "{uri}: {m}");
        }
        assert!(!gone.exists());
    }

    /// P1: a class save is saved whether or not the folder is there; with it missing the answer says
    /// that the pending boxes were not rejected, and how to have it done later.
    #[tokio::test]
    async fn a_class_save_says_that_a_missing_folder_was_not_changed() {
        let d = ds_with(|c| {
            c.collect.classes = ["person", "car", "dog"].map(String::from).to_vec();
        });
        d.state
            .config
            .update("test", |c| {
                c.collect.review_dir = Some(d.dir.clone());
                Ok(())
            })
            .unwrap();
        assert!(!d.dir.exists());
        let uri = "/v1/review/classes";
        let (s, v) = json(
            &d.state,
            post_json(uri, r#"{"classes": ["person", "car"], "hidden": ["car"]}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["success"], true, "{v}");
        assert_eq!(v["folder_missing"], true, "{v}");
        assert_eq!(v["reviewed_with_unwanted"]["frames"], 0, "{v}");
        let note = v["note"].as_str().unwrap();
        assert!(note.contains(&d.dir.display().to_string()), "{note}");
        assert!(note.contains("not rejected"), "{note}");
        assert!(note.contains("Reject boxes of unwanted classes"), "{note}");
        assert!(!d.dir.exists());
        let c = d.state.config_read();
        assert_eq!(c.collect.classes, ["person", "car"]);
        assert_eq!(c.collect.hidden_classes, ["car"]);
        drop(c);
        // Nothing newly unwanted: nothing was left undone.
        let (_, v) = json(
            &d.state,
            post_json(
                uri,
                r#"{"classes": ["person", "car", "cat"], "hidden": ["car"]}"#,
            ),
        )
        .await;
        assert_eq!(v["success"], true, "{v}");
        assert!(
            v.get("note").is_none() && v.get("folder_missing").is_none(),
            "{v}"
        );
        // A dataset folder nothing was collected into yet is empty, not missing.
        let new = d.root.join("new");
        d.state
            .config
            .update("test", |c| {
                c.collect.dir = Some(new.clone());
                c.collect.review_dir = None;
                Ok(())
            })
            .unwrap();
        let (s, v) = json(&d.state, post_json(uri, r#"{"classes": ["person"]}"#)).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(
            v.get("note").is_none() && v.get("folder_missing").is_none(),
            "{v}"
        );
        for uri in ["/v1/review/accept-auto", "/v1/review/reject-other-class"] {
            let (s, v) = json(&d.state, post_json(uri, r#"{"dry_run": true}"#)).await;
            assert_eq!((s, &v["eligible"]), (StatusCode::OK, &0.into()), "{v}");
        }
        let (s, v) = json(&d.state, get("/v1/review/spots?camera=cam")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(!d.dir.exists() && !new.exists());
    }

    both_ways!(
        a_damaged_queue_line_shows_as_unreadable_and_costs_only_that_line,
        a_damaged_queue_line_shows_as_unreadable_and_costs_only_that_line_indexed,
        a_damaged_queue_line_shows_as_unreadable_and_costs_only_that_line_in
    );

    async fn a_damaged_queue_line_shows_as_unreadable_and_costs_only_that_line_in(way: Way) {
        let d = way.ds();
        put_frame(&d.dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        let queue = d.dir.join(layout::REVIEW_QUEUE_FILE);
        let mut bytes = std::fs::read(&queue).unwrap();
        bytes.extend_from_slice(b"\xff\xfe\n");
        std::fs::write(&queue, &bytes).unwrap();
        let (s, v) = json(
            &d.state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            (v["total"].as_u64(), v["unreadable"].as_u64()),
            (Some(1), Some(1))
        );
    }

    #[tokio::test]
    async fn a_bulk_accept_through_the_route_honours_the_hidden_classes() {
        let d = ds_with(|c| c.collect.hidden_classes = vec!["dog".into()]);
        let rel = put_frame(&d.dir, "cam", "2026-10-22", "20261022T010203004Z_abcd", 0.9);
        let frame = Frame::resolve(&d.dir, &rel).unwrap();
        let pick = |label: &str, x: f32| {
            let mut b = crate::collect::labels::bulk::test_support::auto_box(
                label,
                0.9,
                crate::collect::labels::Triage::Accept,
            );
            b.bbox = [x, 2.0, x + 10.0, 40.0];
            b
        };
        let file = LabelFile {
            boxes: vec![pick("person", 1.0), pick("dog", 30.0)],
            ..LabelFile::default()
        };
        labels::write(&frame.labels, &file).unwrap();
        let (s, v) = json(
            &d.state,
            Request::post("/v1/review/accept-auto")
                .header("content-type", "application/json")
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["accepted"], 1, "{v}");
        let l = frame.labels().unwrap().unwrap();
        assert_eq!(
            l.training().map(|b| b.label.as_str()).collect::<Vec<_>>(),
            ["person"]
        );
        assert_eq!(l.boxes[1].reason.as_deref(), Some(bulk::OTHER_CLASS_REASON));
    }

    #[tokio::test]
    async fn a_dataset_folder_nothing_was_collected_into_yet_is_just_empty() {
        // A fresh install: the default dataset folder does not exist yet.
        let root = std::env::temp_dir().join(format!("bop-review-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let r = root.clone();
        let state = test_state_with(move |c| c.download_dir = Some(r));
        let (s, v) = json(
            &state,
            Request::get("/v1/review/next").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(v.get("folder_missing").is_none(), "{v}");
        let _ = std::fs::remove_dir_all(&root);
    }
    /// The frames `GET /v1/review/next` with `params` goes through, Next after Next until it
    /// wraps, each with its `event_rank`.
    async fn order_of(d: &Ds, params: &[(&str, &str)]) -> Vec<(String, Option<u64>)> {
        let mut out = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let mut p: Vec<(&str, &str)> = params.to_vec();
            if let Some(a) = &after {
                p.push(("after", a));
            }
            let v = next_of(d, &p).await;
            if v["wrapped"] == true || v["item"].is_null() {
                return out;
            }
            let frame = v["item"]["frame"].as_str().unwrap().to_string();
            out.push((frame.clone(), v["item"]["event_rank"].as_u64()));
            assert!(out.len() < 50, "{params:?} never wraps");
            after = Some(frame);
        }
    }

    both_ways!(
        next_is_recommended_unless_asked_otherwise,
        next_is_recommended_unless_asked_otherwise_indexed,
        next_is_recommended_unless_asked_otherwise_in
    );

    /// Recommended by default: a and b are one event (one camera, the same time), so the second of
    /// them has its need halved and c, of about the same need, comes before it.
    /// `order=uncertain`, `balance=` and `auto=` keep the uncertainty order; another `order` is
    /// refused.
    async fn next_is_recommended_unless_asked_otherwise_in(way: Way) {
        let d = way.ds();
        let a = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.5);
        let b = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_b", 0.51);
        let c = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_c", 0.6);
        let (s, v) = json(&d.state, get("/v1/review/next?order=nearest")).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{v}");
        let m = v["message"].as_str().unwrap();
        assert!(m.contains("order") && m.contains("nearest"), "{m}");

        // Their needs: a weak person and the weak dog the static rule suppressed on each (too weak
        // for the missed doubling). c's is the highest; a and b share a band, so the more uncertain
        // a leads their event and b is its second. b is also a random pick (its path's hash is in
        // the pool): it takes a random slot, here the last, the rest having run out.
        assert!(labels::recommend::in_pool(&b) && !labels::recommend::in_pool(&a));
        let ranked = vec![
            (c.clone(), Some(0)),
            (a.clone(), Some(0)),
            (b.clone(), Some(1)),
        ];
        assert_eq!(order_of(&d, &[]).await, ranked);
        assert_eq!(order_of(&d, &[("order", "recommended")]).await, ranked);
        // The need it weighs by is in the answer, for the page's note; no balance.
        let v = next_of(&d, &[]).await;
        assert!(v["need"]["boxes"].is_object(), "{v}");
        assert_eq!(v["need"]["floor"], 20, "{v}");
        assert!(v["item"]["need"]["score"].as_u64() > Some(0), "{v}");
        assert!(v["item"]["need"]["class"].is_string(), "{v}");
        assert!(
            v["balance"].is_null() && v["item"]["balance"].is_null(),
            "{v}"
        );

        let plain = vec![(a.clone(), None), (b.clone(), None), (c.clone(), None)];
        assert_eq!(order_of(&d, &[("order", "uncertain")]).await, plain);
        assert!(next_of(&d, &[("order", "uncertain")]).await["balance"].is_null());
        for params in [
            &[("balance", "class")][..],
            &[("balance", "class"), ("order", "recommended")],
        ] {
            assert_eq!(order_of(&d, params).await, plain, "{params:?}");
            assert!(next_of(&d, params).await["balance"].is_object());
        }
        // Not auto-labelled: every frame, in the auto filter's order.
        assert_eq!(order_of(&d, &[("auto", "none")]).await, plain);
        assert_eq!(
            order_of(&d, &[("auto", "none"), ("order", "recommended")]).await,
            plain
        );
    }

    both_ways!(
        next_keeps_a_date_range_and_sorts_by_time,
        next_keeps_a_date_range_and_sorts_by_time_indexed,
        next_keeps_a_date_range_and_sorts_by_time_in
    );

    /// `date_from` / `date_to` with the optional `time_from` / `time_to` keep the frames whose own
    /// time, in the configured zone, is from the From minute to the end of the To minute (a To day
    /// alone to its end), whatever day folder holds them: the folders here are named by UTC day,
    /// as a collector whose zone was UTC names them, and the zone is Los Angeles. `dates` gives
    /// the first and last frame day there whatever the range; `order=newest|oldest` sorts by time,
    /// an `auto=` filter still narrowing, never with `balance=`; a bad date or time, a time without
    /// its date and a From after the To are 400s naming the field.
    async fn next_keeps_a_date_range_and_sorts_by_time_in(way: Way) {
        let d = way.ds_with(|c| c.timezone = "America/Los_Angeles".parse().unwrap());
        // An empty folder: no span.
        let (s, v) = json(&d.state, get("/v1/review/next")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(v["dates"].is_null(), "{v}");
        // In late November Los Angeles is UTC-8: `u` sits in the 25th's folder but was taken on
        // the 24th at 17:00 there, `c` in the 27th's on the 26th at 19:00.
        let (day, at) = ("20261124T180000000Z_a", "2026-11-24T18:00:00.000Z");
        let a = put_frame_at(&d.dir, "drive", "2026-11-24", day, 0.9, at);
        let (day, at) = ("20261125T010000000Z_u", "2026-11-25T01:00:00.000Z");
        let u = put_frame_at(&d.dir, "drive", "2026-11-25", day, 0.52, at);
        let (day, at) = ("20261125T200000000Z_b", "2026-11-25T20:00:00.000Z");
        let b = put_frame_at(&d.dir, "yard", "2026-11-25", day, 0.7, at);
        let (day, at) = ("20261127T030000000Z_c", "2026-11-27T03:00:00.000Z");
        let c = put_frame_at(&d.dir, "yard", "2026-11-27", day, 0.6, at);
        let span = serde_json::json!({"first": "2026-11-24", "last": "2026-11-26"});
        let frames = |rows: Vec<(String, Option<u64>)>| -> Vec<String> {
            rows.into_iter().map(|(f, _)| f).collect()
        };
        let v = next_of(&d, &[]).await;
        assert_eq!(v["total"], 4, "{v}");
        assert_eq!(
            v["dates"], span,
            "the frames' days in the zone, not the folders': {v}"
        );
        // From alone, to alone, one day, hours, one minute, a range no frame is in.
        for (params, want) in [
            (&[("date_from", "2026-11-25")][..], vec![&b, &c]),
            (&[("date_to", "2026-11-24")], vec![&a, &u]),
            (
                &[("date_from", "2026-11-24"), ("date_to", "2026-11-24")],
                vec![&a, &u],
            ),
            // The 25th's folder holds `u`, which is the 24th's.
            (
                &[("date_from", "2026-11-25"), ("date_to", "2026-11-25")],
                vec![&b],
            ),
            (
                &[
                    ("date_from", "2026-11-24"),
                    ("time_from", "16:00"),
                    ("date_to", "2026-11-24"),
                    ("time_to", "18:00"),
                ],
                vec![&u],
            ),
            (
                &[
                    ("date_from", "2026-11-24"),
                    ("time_from", "17:00"),
                    ("date_to", "2026-11-24"),
                    ("time_to", "17:00"),
                ],
                vec![&u],
            ),
            (
                &[
                    ("date_from", "2026-11-24"),
                    ("time_from", "17:01"),
                    ("date_to", "2026-11-24"),
                    ("time_to", "18:00"),
                ],
                vec![],
            ),
            (
                &[("date_from", "2026-11-26"), ("time_from", "19:00")],
                vec![&c],
            ),
            (&[("date_to", "2026-11-24"), ("time_to", "16:59")], vec![&a]),
            (&[("date_from", "2027-01-01")], vec![]),
        ] {
            let v = next_of(&d, params).await;
            assert_eq!(v["total"], want.len(), "{params:?}: {v}");
            assert_eq!(v["counts"]["total"], want.len(), "{params:?}: {v}");
            assert_eq!(v["dates"], span, "the span is before the range: {v}");
            let uncertain: Vec<(&str, &str)> = params
                .iter()
                .copied()
                .chain([("order", "uncertain")])
                .collect();
            let mut got = frames(order_of(&d, &uncertain).await);
            got.sort();
            let mut want: Vec<String> = want.into_iter().cloned().collect();
            want.sort();
            assert_eq!(got, want, "{params:?}");
        }
        // The time orders, with a range too.
        assert_eq!(
            frames(order_of(&d, &[("order", "newest")]).await),
            [c.clone(), b.clone(), u.clone(), a.clone()]
        );
        assert_eq!(
            frames(order_of(&d, &[("order", "oldest")]).await),
            [a.clone(), u.clone(), b.clone(), c.clone()]
        );
        assert_eq!(
            frames(order_of(&d, &[("order", "oldest"), ("date_from", "2026-11-25")]).await),
            [b.clone(), c.clone()]
        );
        let v = next_of(&d, &[("order", "newest")]).await;
        assert_eq!(v["item"]["frame"], c.as_str(), "{v}");
        assert_eq!(v["upcoming"], serde_json::json!([b, u, a]), "{v}");
        assert!(
            v["item"]["event_rank"].is_null() && v["need"].is_null(),
            "{v}"
        );
        // An auto filter narrows a time order and leaves it the time order.
        assert_eq!(
            frames(order_of(&d, &[("order", "oldest"), ("auto", "none")]).await),
            [a.clone(), u.clone(), b.clone(), c.clone()]
        );
        // Two orders, a bad date or time, a time without its date, a From after the To: 400s
        // that say which.
        for (query, says) in [
            ("order=newest&balance=class", "two orders"),
            ("order=oldest&balance=scene", "two orders"),
            ("date_from=2026-13-01", "date_from"),
            ("date_to=21-10-2026", "date_to"),
            ("date_from=2026-10-22&date_to=2026-10-21", "date_from"),
            ("time_from=16:00", "time_from: needs date_from"),
            (
                "date_from=2026-11-24&time_to=18:00",
                "time_to: needs date_to",
            ),
            ("date_from=2026-11-24&time_from=4pm", "time_from"),
            ("date_to=2026-11-24&time_to=24:00", "time_to"),
            (
                "date_from=2026-11-24&time_from=18:00&date_to=2026-11-24&time_to=16:00",
                "date_from: 2026-11-24 18:00 is after date_to 2026-11-24 16:00",
            ),
        ] {
            let (s, v) = json(&d.state, get(&format!("/v1/review/next?{query}"))).await;
            assert_eq!(s, StatusCode::BAD_REQUEST, "{query}: {v}");
            let m = v["message"].as_str().unwrap();
            assert!(m.contains(says), "{query}: {m}");
        }
    }

    both_ways!(
        an_unchanged_folder_steers_by_one_spot_table,
        an_unchanged_folder_steers_by_one_spot_table_indexed,
        an_unchanged_folder_steers_by_one_spot_table_in
    );

    /// The steer's spot table comes through the service's path ([`steer::spots`]); while nothing
    /// changes, every Next steers by the same table (one `Arc`), so the index's per-shard need
    /// parts are served again rather than counted anew.
    async fn an_unchanged_folder_steers_by_one_spot_table_in(way: Way) {
        let d = way.ds();
        put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.5);
        put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_c", 0.6);
        let first = order_of(&d, &[]).await;
        let ReviewCtx {
            classes, hidden, ..
        } = review_ctx(&d.state);
        let a = steer::spots(&d.dir, &classes, &hidden);
        let b = steer::spots(&d.dir, &classes, &hidden);
        assert!(Arc::ptr_eq(&a, &b));
        let (made, hits) = labels::index::tests::need_parts(&d.dir);
        assert_eq!(order_of(&d, &[]).await, first);
        assert!(Arc::ptr_eq(&a, &steer::spots(&d.dir, &classes, &hidden)));
        if way == Way::Index {
            let (made2, hits2) = labels::index::tests::need_parts(&d.dir);
            assert!(made > 0, "the index made need parts");
            assert_eq!(made2, made, "an unchanged folder made a part again");
            assert!(hits2 > hits);
        }
    }

    both_ways!(
        a_damaged_runs_json_still_answers_next,
        a_damaged_runs_json_still_answers_next_indexed,
        a_damaged_runs_json_still_answers_next_in
    );

    both_ways!(
        held_out_days_steer_next_and_a_broken_list_still_answers,
        held_out_days_steer_next_and_a_broken_list_still_answers_indexed,
        held_out_days_steer_next_and_a_broken_list_still_answers_in
    );

    /// Each served frame's need, by frame, in the default order.
    async fn needs_of(d: &Ds) -> BTreeMap<String, serde_json::Value> {
        let mut out = BTreeMap::new();
        let mut after: Option<String> = None;
        loop {
            let p: Vec<(&str, &str)> = after.iter().map(|a| ("after", a.as_str())).collect();
            let v = next_of(d, &p).await;
            if v["wrapped"] == true || v["item"].is_null() {
                return out;
            }
            let frame = v["item"]["frame"].as_str().unwrap().to_string();
            out.insert(frame.clone(), v["item"]["need"].clone());
            assert!(out.len() < 50, "never wraps");
            after = Some(frame);
        }
    }

    /// The days `heldout-days.json` lists are held out (`need.heldout_day`), beside the hash
    /// split's (`yard/2026-10-22`); a damaged or newer list answers 200 with the hash split's days
    /// alone, and is only read: byte for byte, nothing moved aside or written beside it.
    async fn held_out_days_steer_next_and_a_broken_list_still_answers_in(way: Way) {
        use crate::collect::labels::heldout::FILE;
        let d = way.ds();
        let train = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.7);
        let hashed = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_b", 0.6);
        let listed = put_frame(&d.dir, "drive", "2026-10-20", "20261020T010203004Z_c", 0.65);
        let held = |n: &BTreeMap<String, serde_json::Value>, rel: &str| {
            n.get(rel)
                .unwrap_or_else(|| panic!("{rel} not served: {n:?}"))["heldout_day"]
                == true
        };
        let n = needs_of(&d).await;
        assert_eq!(n.len(), 3, "{n:?}");
        assert!(
            held(&n, &hashed) && !held(&n, &train) && !held(&n, &listed),
            "{n:?}"
        );
        // Each frame's cell is short of held-out boxes: the held-out one is raised.
        assert_eq!(n[&hashed]["heldout_gain"], true, "{n:?}");
        assert_eq!(n[&hashed]["heldout_floor"], 20, "{n:?}");
        let path = d.dir.join(FILE);
        let list = serde_json::json!({"version": 1, "days": [{"camera": "drive",
            "date": "2026-10-20", "added": "2026-10-23T00:00:00Z", "reason": "hash"}]});
        std::fs::write(&path, serde_json::to_vec_pretty(&list).unwrap()).unwrap();
        let n = needs_of(&d).await;
        assert!(
            held(&n, &hashed) && held(&n, &listed) && !held(&n, &train),
            "{n:?}"
        );
        for broken in [&b"{ not json"[..], br#"{"version": 99, "days": []}"#] {
            std::fs::write(&path, broken).unwrap();
            // `next_of` checks the 200.
            let n = needs_of(&d).await;
            assert!(held(&n, &hashed) && !held(&n, &listed), "{n:?}");
            assert_eq!(std::fs::read(&path).unwrap(), broken);
        }
        let beside: Vec<String> = std::fs::read_dir(&d.dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter(|n| n.contains("heldout"))
            .collect();
        assert_eq!(beside, [FILE.to_string()]);
    }

    /// The need's recall comes from `runs.json` (`steer::recall`): a damaged one measures nothing,
    /// so the queue answers as it does without one: 200, the same order, no recall named. And the
    /// queue only reads: the file stays where it is, byte for byte, with nothing moved aside.
    async fn a_damaged_runs_json_still_answers_next_in(way: Way) {
        let d = way.ds();
        let a = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.7);
        let b = put_frame(&d.dir, "yard", "2026-10-22", "20261022T010203004Z_b", 0.6);
        let plain = order_of(&d, &[]).await;
        assert_eq!(plain.len(), 2, "{plain:?}");
        let runs = crate::training::runs_file(&d.state.config_read());
        std::fs::create_dir_all(runs.parent().unwrap()).unwrap();
        std::fs::write(&runs, b"{ not json").unwrap();
        // `next_of` checks the 200.
        let v = next_of(&d, &[]).await;
        assert!(v["item"]["need"]["score"].as_u64() > Some(0), "{v}");
        assert!(v["item"]["need"]["recall"].is_null(), "{v}");
        assert_eq!(order_of(&d, &[]).await, plain);
        assert!(plain.iter().any(|(f, _)| *f == a) && plain.iter().any(|(f, _)| *f == b));
        assert_eq!(std::fs::read(&runs).unwrap(), b"{ not json");
        let siblings: Vec<String> = std::fs::read_dir(runs.parent().unwrap())
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .collect();
        assert!(
            !siblings.iter().any(|n| n.contains(".corrupt-")),
            "{siblings:?}"
        );
    }

    both_ways!(
        a_limited_bulk_accept_keeps_the_uncertainty_order,
        a_limited_bulk_accept_keeps_the_uncertainty_order_indexed,
        a_limited_bulk_accept_keeps_the_uncertainty_order_in
    );

    /// A bulk action with a limit takes the first frames of the uncertainty order, never the
    /// Recommended one: the four frames the triage settles are two per camera, all at one time,
    /// so the Recommended order puts one of each camera first (the surer car of each, its need the
    /// higher; the other's halved as its event's second), the uncertainty order both of drive.
    async fn a_limited_bulk_accept_keeps_the_uncertainty_order_in(way: Way) {
        let d = way.ds();
        let rels = put_auto_frames(&d.dir);
        let settled = |i: usize| rels[i].clone();
        let uncertain: Vec<String> = order_of(&d, &[("auto", "accept"), ("order", "uncertain")])
            .await
            .into_iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(uncertain, [settled(0), settled(6), settled(3), settled(9)]);
        let mut f = Filters {
            auto: Some(labels::queue::AutoFilter::Accept),
            order: Order::Recommended,
            ..Filters::default()
        };
        let ctx = review_ctx(&d.state);
        f.wanted = Some((ctx.classes, ctx.hidden));
        let recommended: Vec<String> = labels::queue::build(&d.dir, &f)
            .items
            .into_iter()
            .map(|i| i.frame)
            .collect();
        assert_eq!(
            recommended,
            [settled(9), settled(6), settled(3), settled(0)]
        );
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/accept-auto",
                r#"{"dry_run": false, "limit": 2}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["accepted"], 2, "{v}");
        let reviewed: Vec<String> = rels
            .iter()
            .filter(|r| {
                Frame::resolve(&d.dir, r)
                    .unwrap()
                    .labels()
                    .unwrap()
                    .is_some_and(|l| l.status == labels::Status::Reviewed)
            })
            .cloned()
            .collect();
        assert_eq!(reviewed, [settled(0), settled(6)]);
        // The default Next of the indexed folder answers from the index.
        next_of(&d, &[]).await;
    }

    /// Frames of one camera, each on its own day (an event of its own, all equally uncertain):
    /// `rest` out of the random-pick pool and `pool` in it, by the path's hash alone.
    fn put_pool_frames(d: &Ds, rest: usize, pool: usize) -> (Vec<String>, Vec<String>) {
        let (mut out, mut inside) = (Vec::new(), Vec::new());
        for k in 0..336 {
            if out.len() == rest && inside.len() == pool {
                break;
            }
            let date = format!("2026-{:02}-{:02}", 1 + k / 28, 1 + k % 28);
            let stem = format!("{}T010203004Z_p{k}", date.replace('-', ""));
            let rel = format!("ir/yard/{date}/{stem}.jpg");
            let (side, want) = if labels::recommend::in_pool(&rel) {
                (&mut inside, pool)
            } else {
                (&mut out, rest)
            };
            if side.len() < want {
                assert_eq!(put_frame(&d.dir, "yard", &date, &stem, 0.6), rel);
                side.push(rel);
            }
        }
        assert_eq!((out.len(), inside.len()), (rest, pool));
        (out, inside)
    }

    /// The default Next, Next after Next until it wraps: each frame with its `random_pick`.
    async fn served_picks(d: &Ds) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let mut p: Vec<(&str, &str)> = Vec::new();
            if let Some(a) = &after {
                p.push(("after", a));
            }
            let v = next_of(d, &p).await;
            if v["wrapped"] == true || v["item"].is_null() {
                return out;
            }
            let frame = v["item"]["frame"].as_str().unwrap().to_string();
            out.push((frame.clone(), v["item"]["random_pick"] == true));
            assert!(out.len() < 50, "never wraps");
            after = Some(frame);
        }
    }

    /// Save `rel` as `status` from its served labels, `edit`ed.
    async fn save_frame(
        d: &Ds,
        rel: &str,
        status: &str,
        edit: impl FnOnce(&mut serde_json::Map<String, serde_json::Value>),
    ) {
        let q = encode_uri_component(rel);
        let (_, v) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        let mut body = v["labels"].clone();
        let o = body.as_object_mut().unwrap();
        o.insert("status".into(), status.into());
        edit(o);
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            v["revision"].as_str().unwrap_or("")
        );
        let (st, v) = json(&d.state, post_json(&uri, &body.to_string())).await;
        assert_eq!(st, StatusCode::OK, "{v}");
    }

    both_ways!(
        the_default_next_serves_one_random_pick_in_five,
        the_default_next_serves_one_random_pick_in_five_indexed,
        the_default_next_serves_one_random_pick_in_five_in
    );

    /// Every fifth slot of the default view is a pool frame, marked `random_pick`; the frames
    /// ahead keep their slots across a save and a skip; a filtered view has none.
    async fn the_default_next_serves_one_random_pick_in_five_in(way: Way) {
        let d = way.ds();
        let (rest, pool) = put_pool_frames(&d, 9, 3);
        let before = served_picks(&d).await;
        assert_eq!(before.len(), 12);
        let flags: Vec<bool> = before.iter().map(|x| x.1).collect();
        // Nothing decided: slots 4 and 9 (0-based), then the last pool frame fills slot 11.
        let mut want = vec![false; 12];
        for i in [4, 9, 11] {
            want[i] = true;
        }
        assert_eq!(flags, want, "{before:?}");
        for (frame, random) in &before {
            assert_eq!(*random, pool.contains(frame), "{frame}");
            assert_eq!(!*random, rest.contains(frame), "{frame}");
        }
        // Slot 0 is no pick: the key is left out.
        let v = next_of(&d, &[]).await;
        assert!(v["item"].get("random_pick").is_none(), "{v}");
        assert_eq!(v["upcoming"].as_array().unwrap().len(), 5);

        // A save of the first frame: what follows is unchanged, flags included.
        save_frame(&d, &before[0].0, "reviewed", |_| {}).await;
        let after_save = served_picks(&d).await;
        assert_eq!(after_save, before[1..], "after a save");
        let v = next_of(&d, &[("after", &before[0].0)]).await;
        assert_eq!(v["item"]["frame"], before[1].0.as_str(), "{v}");
        assert_eq!(v["position"], 1);
        // A skip too.
        save_frame(&d, &before[1].0, "skipped", |_| {}).await;
        assert_eq!(served_picks(&d).await, before[2..], "after a skip");

        // A filtered view, or another status, has no random slot.
        for params in [
            &[("camera", "yard")][..],
            &[("status", "any")],
            &[("order", "uncertain")],
        ] {
            let v = next_of(&d, params).await;
            assert!(v["item"].is_object(), "{params:?}: {v}");
            let mut after = String::new();
            for _ in 0..12 {
                let mut p = params.to_vec();
                p.push(("after", &after));
                let v = next_of(&d, &p).await;
                assert!(v["item"].get("random_pick").is_none(), "{params:?}: {v}");
                after = v["item"]["frame"].as_str().unwrap().to_string();
            }
        }
    }

    both_ways!(
        a_save_keeps_a_random_pick_only_on_a_pool_frame,
        a_save_keeps_a_random_pick_only_on_a_pool_frame_indexed,
        a_save_keeps_a_random_pick_only_on_a_pool_frame_in
    );

    /// `review_pick: random` is kept on a pool frame and dropped on any other (a forged or
    /// mistaken mark); a body without the key keeps the stored value, `null` clears it, and a
    /// newer build's value is kept as written.
    async fn a_save_keeps_a_random_pick_only_on_a_pool_frame_in(way: Way) {
        let d = way.ds();
        let (rest, pool) = put_pool_frames(&d, 1, 1);
        let stored = |rel: &str| {
            Frame::resolve(&d.dir, rel)
                .unwrap()
                .labels()
                .unwrap()
                .unwrap()
                .review_pick
        };
        let random = |o: &mut serde_json::Map<String, serde_json::Value>| {
            o.insert("review_pick".into(), "random".into());
        };
        save_frame(&d, &rest[0], "reviewed", random).await;
        assert_eq!(stored(&rest[0]), None, "forged");
        save_frame(&d, &pool[0], "reviewed", random).await;
        assert_eq!(stored(&pool[0]), Some(labels::ReviewPick::Random));
        // The served labels carry it, so the page's next save sends it back.
        let q = encode_uri_component(&pool[0]);
        let (_, v) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        assert_eq!(v["labels"]["review_pick"], "random", "{v}");
        // A client that leaves the key out keeps it.
        save_frame(&d, &pool[0], "reviewed", |o| {
            o.remove("review_pick");
        })
        .await;
        assert_eq!(stored(&pool[0]), Some(labels::ReviewPick::Random));
        // A key present is the client's: null clears it.
        save_frame(&d, &pool[0], "reviewed", |o| {
            o.insert("review_pick".into(), serde_json::Value::Null);
        })
        .await;
        assert_eq!(stored(&pool[0]), None);
        save_frame(&d, &rest[0], "reviewed", |o| {
            o.insert("review_pick".into(), "stratified".into());
        })
        .await;
        assert_eq!(
            stored(&rest[0]),
            Some(labels::ReviewPick::Other("stratified".into())),
            "kept as written"
        );
    }

    // ---- the review index behind `GET /v1/review/next` ----------------------------------------

    /// `GET /v1/review/next` with `params`.
    async fn next_of(d: &Ds, params: &[(&str, &str)]) -> serde_json::Value {
        let query = params
            .iter()
            .map(|(k, v)| format!("{k}={}", encode_uri_component(v)))
            .collect::<Vec<_>>()
            .join("&");
        let (s, v) = json(&d.state, get(&format!("/v1/review/next?{query}"))).await;
        assert_eq!(s, StatusCode::OK, "{query}: {v}");
        v
    }

    /// What [`next`] answers for `params` from a walk of the files, never the index.
    fn walked(d: &Ds, params: &[(&str, &str)]) -> serde_json::Value {
        let q: BTreeMap<String, String> = params
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        let mut f = Filters::from_query_in(&q, review_zone(&d.state)).unwrap();
        f.order = next_order(&q, &f).unwrap();
        let ReviewCtx {
            dir,
            classes,
            hidden,
            ..
        } = review_ctx(&d.state);
        if f.order == Order::Recommended {
            // The route's steer (held-out steering, spots, recall).
            f.steer = Some(steer::snapshot(&d.state, &dir, &classes, &hidden));
        }
        f.wanted = Some((classes, hidden));
        let after = q.get("after").map(String::as_str).filter(|a| !a.is_empty());
        let then = q.get("then").map(String::as_str).filter(|t| !t.is_empty());
        let mut v = serde_json::json!(labels::index::Answer::walk(&dir, &f, after, then));
        v["success"] = true.into();
        v
    }

    /// The keys and value types of `v`, not its values (an array by its first element).
    fn shape(v: &serde_json::Value) -> serde_json::Value {
        use serde_json::Value;
        match v {
            Value::Object(m) => {
                Value::Object(m.iter().map(|(k, v)| (k.clone(), shape(v))).collect())
            }
            Value::Array(a) => Value::Array(a.first().map(shape).into_iter().collect()),
            Value::Null => "null".into(),
            Value::Bool(_) => "bool".into(),
            Value::Number(_) => "number".into(),
            Value::String(_) => "string".into(),
        }
    }

    /// Filters a Next is asked with, for answers compared whole with the walk's.
    const VIEWS: [&[(&str, &str)]; 9] = [
        &[],
        &[("status", "any")],
        &[("status", "reviewed")],
        &[("status", "skipped")],
        &[("auto", "accept")],
        &[("auto", "review")],
        &[("camera", "yard"), ("status", "any")],
        &[("order", "uncertain")],
        &[("balance", "class"), ("order", "recommended")],
    ];

    /// Every view of [`VIEWS`], after its first frame, and on its second frame (`then`, after a
    /// frame not listed), answered as the walk answers it.
    async fn same_as_the_walk(d: &Ds, when: &str) {
        for view in VIEWS {
            let got = next_of(d, view).await;
            assert_eq!(got, walked(d, view), "{when}, {view:?}");
            if let Some(first) = got["item"]["frame"].as_str() {
                let after = [view, &[("after", first)]].concat();
                assert_eq!(
                    next_of(d, &after).await,
                    walked(d, &after),
                    "{when}, {after:?}"
                );
            }
            if let Some(second) = got["upcoming"][0].as_str() {
                let then = [
                    view,
                    &[("after", "ir/gone/2026-01-01/x.jpg"), ("then", second)],
                ]
                .concat();
                let v = next_of(d, &then).await;
                assert_eq!(v["item"]["frame"], second, "{when}, {then:?}");
                assert_eq!(v, walked(d, &then), "{when}, {then:?}");
            }
        }
    }

    both_ways!(
        then_keeps_the_place_after_a_save,
        then_keeps_the_place_after_a_save_indexed,
        then_keeps_the_place_after_a_save_in
    );

    /// The frame shown is saved out of the list: `after=<saved>&then=<the frame that was next>`
    /// lands on that frame at the saved frame's place, one fewer in total (without `then`, the
    /// first frame again); `then` gone too gives the first; `then` alone gives the place of the
    /// frame on screen; where the saved frame is still listed (`status=any`), `after` wins.
    async fn then_keeps_the_place_after_a_save_in(way: Way) {
        let d = way.ds();
        let (frames, _) = put_pool_frames(&d, 10, 0);
        let frame = |v: &serde_json::Value| v["item"]["frame"].as_str().unwrap().to_string();
        let views: [&[(&str, &str)]; 2] = [&[], &[("order", "uncertain")]];
        for view in views {
            let first = asked(&d, view, &[]).await;
            let total = first["total"].as_u64().unwrap();
            assert!(total >= 6, "{first}");
            // Next three times: the fourth frame.
            let mut shown = first.clone();
            for _ in 0..3 {
                shown = asked(&d, view, &[("after", &frame(&shown))]).await;
            }
            assert_eq!(shown["position"], 4, "{shown}");
            let saved = frame(&shown);
            let ahead = shown["upcoming"].as_array().unwrap().clone();
            let then = ahead[0].as_str().unwrap().to_string();
            // `then` alone: where the frame on screen stands.
            let v = asked(&d, view, &[("then", &saved)]).await;
            assert_eq!(frame(&v), saved, "{v}");
            assert_eq!(v["position"], 4, "{v}");
            assert_eq!(v["upcoming"], shown["upcoming"], "{v}");

            save_frame(&d, &saved, "reviewed", |_| {}).await;
            let v = asked(&d, view, &[("after", &saved), ("then", &then)]).await;
            assert_eq!(frame(&v), then, "{v}");
            assert_eq!(v["position"], 4, "the saved frame's place: {v}");
            assert_eq!(v["total"], total - 1, "{v}");
            assert_eq!(v["wrapped"], false, "{v}");
            let upcoming = v["upcoming"].as_array().unwrap();
            assert_eq!(upcoming[..ahead.len() - 1], ahead[1..], "{v}");
            // Without `then` (the old answer), or with `then` gone too: the first frame.
            let gone = "ir/yard/2026-12-31/20261231T010203004Z_gone.jpg";
            for more in [
                &[("after", saved.as_str())][..],
                &[("after", saved.as_str()), ("then", gone)],
            ] {
                let v = asked(&d, view, more).await;
                assert_eq!(frame(&v), frame(&first), "{more:?}: {v}");
                assert_eq!(v["position"], 1, "{more:?}: {v}");
                assert_eq!(v["wrapped"], false, "{more:?}: {v}");
            }
            // `status=any` still lists the saved frame: `after` wins over a listed `then`.
            let any = [view, &[("status", "any"), ("after", saved.as_str())]].concat();
            let plain = asked(&d, &any, &[]).await;
            let other = frames.iter().find(|f| **f != frame(&plain)).unwrap();
            let v = asked(&d, &any, &[("then", other)]).await;
            assert_eq!(v, plain, "then {other} ignored");
        }
    }

    /// [`next_of`] for `view` and `more`, checked against [`walked`] (through text, as the
    /// route's answer comes: serde_json's default float parse can land an f32 margin one ulp off).
    async fn asked(d: &Ds, view: &[(&str, &str)], more: &[(&str, &str)]) -> serde_json::Value {
        let params = [view, more].concat();
        let got = next_of(d, &params).await;
        let want: serde_json::Value =
            serde_json::from_str(&walked(d, &params).to_string()).unwrap();
        assert_eq!(got, want, "{params:?}");
        got
    }

    /// Twelve queued frames of cameras drive and yard, each with one pending auto car scoring
    /// 0.2..0.75, every third triaged accept.
    fn put_auto_frames(dir: &std::path::Path) -> Vec<String> {
        use crate::collect::labels::bulk::test_support::{auto_box, put_frame_at};
        (0..12u8)
            .map(|i| {
                let triage = if i % 3 == 0 {
                    labels::Triage::Accept
                } else {
                    labels::Triage::Review
                };
                put_frame_at(
                    dir,
                    if i % 2 == 0 { "drive" } else { "yard" },
                    &format!("20261021T0102{i:02}004Z_f{i}"),
                    (64, 48),
                    None,
                    vec![auto_box("car", 0.2 + 0.05 * f32::from(i), triage)],
                )
            })
            .collect()
    }

    /// A save or a bulk action, then a Next: the index answers with what was just written,
    /// exactly as a walk of the files would, and it is the index answering.
    #[tokio::test]
    async fn the_index_answers_a_next_with_what_a_save_or_a_bulk_action_just_wrote() {
        let d = Way::Index.ds();
        let rels = put_auto_frames(&d.dir);
        same_as_the_walk(&d, "built").await;

        // A save through the page's route.
        let shown = next_of(&d, &[]).await;
        let frame = shown["item"]["frame"].as_str().unwrap().to_string();
        let q = encode_uri_component(&frame);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        let mut file = l["labels"].clone();
        file["status"] = "reviewed".into();
        file["boxes"][0]["state"] = "accepted".into();
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (s, saved) = json(&d.state, post_json(&uri, &file.to_string())).await;
        assert_eq!(s, StatusCode::OK, "{saved}");
        let v = next_of(&d, &[]).await;
        assert_ne!(
            v["item"]["frame"],
            frame.as_str(),
            "the saved frame left the queue at once"
        );
        assert_eq!(v["counts"]["reviewed"], 1, "{v}");
        same_as_the_walk(&d, "after a save").await;

        // A save as skipped.
        let frame = v["item"]["frame"].as_str().unwrap().to_string();
        let q = encode_uri_component(&frame);
        let (_, l) = json(&d.state, get(&format!("/v1/review/labels?frame={q}"))).await;
        let mut file = l["labels"].clone();
        file["status"] = "skipped".into();
        let uri = format!(
            "/v1/review/labels?frame={q}&revision={}",
            l["revision"].as_str().unwrap()
        );
        let (s, saved) = json(&d.state, post_json(&uri, &file.to_string())).await;
        assert_eq!(s, StatusCode::OK, "{saved}");
        assert_eq!(next_of(&d, &[("status", "skipped")]).await["total"], 1);
        same_as_the_walk(&d, "after a skip").await;

        // Bulk actions: reject the low ones, accept what the triage settles.
        let (s, v) = json(
            &d.state,
            post_json(
                "/v1/review/reject-low",
                r#"{"dry_run": false, "min_score": 0.4}"#,
            ),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        same_as_the_walk(&d, "after reject-low").await;
        let (s, v) = json(
            &d.state,
            post_json("/v1/review/accept-auto", r#"{"dry_run": false}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert!(v["accepted"].as_u64().unwrap() > 0, "{v}");
        same_as_the_walk(&d, "after accept-auto").await;

        // The index answered all along: an edit no writer of this process made waits for the
        // minute's scan, so it is in the walk and not yet in the answer.
        let before = next_of(&d, &[("status", "any")]).await;
        let untouched = rels
            .iter()
            .find(|r| {
                crate::collect::labels::bulk::test_support::labels_of(&d.dir, r).status
                    == labels::Status::Unreviewed
            })
            .expect("a frame still unreviewed");
        let target = Frame::resolve(&d.dir, untouched).unwrap();
        let mut f = target.labels().unwrap().unwrap();
        f.status = labels::Status::Reviewed;
        std::fs::write(&target.labels, serde_json::to_vec(&f).unwrap()).unwrap();
        let after = next_of(&d, &[("status", "any")]).await;
        assert_eq!(after["counts"], before["counts"], "served by the index");
        assert_ne!(
            walked(&d, &[("status", "any")])["counts"],
            before["counts"],
            "the walk sees the direct edit"
        );

        // Rescan folder: the index reads everything again, the answers say `indexing` until that
        // walk is in, then they are the walk's.
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["indexed"], true, "{v}");
        let until = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let mut got = next_of(&d, &[("status", "any")]).await;
        while got.get("indexing").is_some() && std::time::Instant::now() < until {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            got = next_of(&d, &[("status", "any")]).await;
        }
        assert_eq!(got, walked(&d, &[("status", "any")]), "after a rescan");
        same_as_the_walk(&d, "after a rescan").await;
    }

    both_ways!(
        a_rescan_says_whether_an_index_took_it,
        a_rescan_says_whether_an_index_took_it_indexed,
        a_rescan_says_whether_an_index_took_it_in
    );

    /// `POST /v1/review/rescan` with `{}` or no body: `indexed` when the folder has an index (the
    /// walked folder has none), the folder it read and no strays in a folder of frames only; the
    /// answers after it are the walk's. A body that is not JSON is refused.
    async fn a_rescan_says_whether_an_index_took_it_in(way: Way) {
        let d = way.ds();
        put_auto_frames(&d.dir);
        same_as_the_walk(&d, "before a rescan").await;
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["success"], true, "{v}");
        assert_eq!(v["indexed"], way == Way::Index, "{v}");
        assert_eq!(v["dir"], d.dir.display().to_string(), "{v}");
        assert_eq!(
            v["strays"],
            serde_json::json!({"count": 0, "sample": [], "unlisted": 0, "unlisted_sample": [], "unreadable": 0}),
            "{v}"
        );
        let (s, v) = json(
            &d.state,
            Request::post("/v1/review/rescan")
                .body(Body::empty())
                .unwrap(),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "no body: {v}");
        // One at a time per folder: a second while one runs is 409, and it ran nothing.
        let running = files::Rescanning::start(&d.dir).unwrap();
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::CONFLICT, "{v}");
        assert!(
            v["message"].as_str().unwrap().contains("already running"),
            "{v}"
        );
        drop(running);
        let req = Request::post("/v1/review/rescan")
            .header(header::CONTENT_TYPE, "text/plain")
            .body(Body::from("go"))
            .unwrap();
        assert_eq!(
            json(&d.state, req).await.0,
            StatusCode::UNSUPPORTED_MEDIA_TYPE
        );
        let big = format!(r#"{{"pad": "{}"}}"#, "x".repeat(SMALL_BODY_LIMIT));
        let (s, _) = json(&d.state, post_json("/v1/review/rescan", &big)).await;
        assert_eq!(s, StatusCode::PAYLOAD_TOO_LARGE);
        same_as_the_walk(&d, "after a rescan").await;
    }

    /// Every path under `dir`, sorted, with each file's bytes.
    fn tree(dir: &std::path::Path) -> Vec<(PathBuf, Vec<u8>)> {
        let mut out = Vec::new();
        let mut todo = vec![dir.to_path_buf()];
        while let Some(d) = todo.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let p = e.path();
                if e.file_type().unwrap().is_dir() {
                    todo.push(p.clone());
                    out.push((p, Vec::new()));
                } else {
                    let bytes = std::fs::read(&p).unwrap();
                    out.push((p, bytes));
                }
            }
        }
        out.sort();
        out
    }

    /// The images no frame of the layout names: one copied into a day folder and one at the
    /// folder's root, not the frame itself nor an export's images; nothing in the folder changes.
    #[tokio::test]
    async fn a_rescan_names_the_images_no_frame_names_and_writes_nothing() {
        let d = ds();
        put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        std::fs::write(d.dir.join("ir/drive/2026-10-21/copied.jpg"), b"x").unwrap();
        std::fs::write(d.dir.join("top.jpg"), b"x").unwrap();
        std::fs::create_dir_all(d.dir.join("export/images")).unwrap();
        std::fs::write(d.dir.join("export/images/x.jpg"), b"x").unwrap();
        let before = tree(&d.dir);
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(
            v["strays"],
            serde_json::json!({
                "count": 2,
                "sample": ["ir/drive/2026-10-21/copied.jpg", "top.jpg"],
                "unlisted": 0,
                "unlisted_sample": [],
                "unreadable": 0,
            }),
            "{v}"
        );
        assert_eq!(tree(&d.dir), before, "nothing written");
    }

    /// A frame with its sidecar and no line (a copy that missed `index.jsonl`) is named apart from
    /// the strays, and `repair_index` writes its line from the sidecar: the answer says how many,
    /// the next rescan finds none, and no image or sidecar changed.
    #[tokio::test]
    async fn a_rescan_repairs_the_index_lines_a_copy_left_out_only_when_asked() {
        let d = ds();
        let rel = put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        // Not queued, not indexed: the frame as a copy of the folder leaves it.
        std::fs::remove_file(d.dir.join("review-queue.jsonl")).unwrap();
        let before = tree(&d.dir);
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["strays"]["count"], 0, "{v}");
        assert_eq!(v["strays"]["unlisted"], 1, "{v}");
        assert_eq!(
            v["strays"]["unlisted_sample"],
            serde_json::json!([rel]),
            "{v}"
        );
        assert!(v.get("repaired").is_none(), "{v}");
        assert_eq!(tree(&d.dir), before, "a plain rescan writes nothing");

        let (s, v) = json(
            &d.state,
            post_json("/v1/review/rescan", r#"{"repair_index": true}"#),
        )
        .await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["repaired"]["added"], 1, "{v}");
        assert_eq!(v["repaired"]["days"], 1, "{v}");
        assert_eq!(v["repaired"]["skipped"], 0, "{v}");
        assert_eq!(v["strays"]["unlisted"], 0, "{v}");
        let day = d.dir.join("ir/drive/2026-10-21");
        let lines = layout::read_index(&day.join(layout::INDEX_FILE));
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].id, "20261021T010203004Z_a");
        assert_eq!(lines[0].camera, "drive");
        let (s, v) = json(&d.state, post_json("/v1/review/rescan", "{}")).await;
        assert_eq!(s, StatusCode::OK, "{v}");
        assert_eq!(v["strays"]["unlisted"], 0, "{v}");
    }

    /// Sign-in and HTTPS come from the router's layers, as for every review POST.
    #[tokio::test]
    async fn a_rescan_needs_a_signed_in_https_request() {
        use super::super::test_util::{REMOTE, anonymous, from_peer, plain};
        let d = ds();
        put_frame(&d.dir, "drive", "2026-10-21", "20261021T010203004Z_a", 0.9);
        let req = anonymous(from_peer(post_json("/v1/review/rescan", "{}"), REMOTE));
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::UNAUTHORIZED);
        let req = from_peer(plain(post_json("/v1/review/rescan", "{}")), REMOTE);
        let (s, _, _) = call(&d.state, req).await;
        assert_eq!(s, StatusCode::FORBIDDEN);
    }

    /// While the index is built, the answer says how far it is (`indexing: {done, total}`) and
    /// does not wait for it; once built, `indexing` is gone and the answer is the walk's.
    #[tokio::test]
    async fn indexing_is_in_the_answer_while_the_index_builds_and_gone_after() {
        let d = Way::Index.ds();
        put_auto_frames(&d.dir);
        let hold = labels::index::tests::hold(&d.dir);
        let v = next_of(&d, &[]).await;
        let progress = |v: &serde_json::Value| {
            let ix = v["indexing"]
                .as_object()
                .unwrap_or_else(|| panic!("indexing: {v}"));
            assert_eq!(ix.len(), 2, "{v}");
            (ix["done"].as_u64().unwrap(), ix["total"].as_u64().unwrap())
        };
        let (done, total) = progress(&v);
        assert!(done <= total, "{v}");
        assert!(hold.reached(), "the build stops at the hold");
        let v = next_of(&d, &[("status", "any")]).await;
        let (done, total) = progress(&v);
        assert!(done < 12 && total <= 12, "{v}");
        // A Next during the build moves on, past a frame it does not have yet too.
        let v = next_of(&d, &[("after", "ir/drive/2026-10-21/nothing.jpg")]).await;
        progress(&v);
        hold.release();
        let v = next_of(&d, &[]).await;
        assert!(v.get("indexing").is_none(), "{v}");
        assert_eq!(v, walked(&d, &[]));
        same_as_the_walk(&d, "built after a hold").await;
    }

    /// The answer has the same keys and value types whether the index or the walk gives it, and
    /// `indexing` only while the index is still filling in.
    #[tokio::test]
    async fn the_answer_has_one_shape_with_and_without_the_index() {
        let (walk, index) = (Way::Walk.ds(), Way::Index.ds());
        for d in [&walk, &index] {
            put_auto_frames(&d.dir);
            put_frame(
                &d.dir,
                "yard",
                "2026-10-22",
                "20261022T010203004Z_plain",
                0.52,
            );
        }
        for view in VIEWS {
            let (a, b) = (next_of(&walk, view).await, next_of(&index, view).await);
            assert_eq!(shape(&a), shape(&b), "{view:?}");
            assert!(
                a.get("indexing").is_none() && b.get("indexing").is_none(),
                "{b}"
            );
        }
        // During a build: the same keys, and `indexing` with two numbers.
        let held = Way::Index.ds();
        put_auto_frames(&held.dir);
        let hold = labels::index::tests::hold(&held.dir);
        let v = next_of(&held, &[]).await;
        let mut keys: Vec<_> = v.as_object().unwrap().keys().cloned().collect();
        keys.retain(|k| k != "indexing");
        let walked_keys: Vec<_> = next_of(&walk, &[])
            .await
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(keys, walked_keys);
        assert_eq!(
            shape(&v["indexing"]),
            serde_json::json!({"done": "number", "total": "number"})
        );
        drop(hold);
    }

    /// A frame retention (or anyone) deleted behind the index's back is never the frame shown
    /// nor one of the frames the page loads ahead.
    #[tokio::test]
    async fn a_frame_deleted_from_disk_is_never_shown_or_loaded_ahead() {
        let d = Way::Index.ds();
        for i in 0..8u8 {
            put_frame(
                &d.dir,
                if i % 2 == 0 { "drive" } else { "yard" },
                "2026-10-22",
                &format!("20261022T0102{i:02}004Z_g{i}"),
                0.5 + 0.05 * f32::from(i),
            );
        }
        let v = next_of(&d, &[]).await;
        let first = v["item"]["frame"].as_str().unwrap().to_string();
        let ahead = v["upcoming"][1].as_str().unwrap().to_string();
        // Gone as retention takes a frame: image and sidecar, no label file to tell the index.
        for rel in [&first, &ahead] {
            let jpg = d.dir.join(rel);
            std::fs::remove_file(&jpg).unwrap();
            std::fs::remove_file(jpg.with_extension("json")).unwrap();
        }
        for after in [None, Some(first.as_str()), Some(ahead.as_str())] {
            let params: Vec<(&str, &str)> = after.map(|a| ("after", a)).into_iter().collect();
            let v = next_of(&d, &params).await;
            let shown: Vec<&str> = std::iter::once(&v["item"]["frame"])
                .chain(v["upcoming"].as_array().unwrap())
                .filter_map(serde_json::Value::as_str)
                .collect();
            assert!(!shown.is_empty(), "{v}");
            for rel in shown {
                assert!(rel != first && rel != ahead, "{rel} is gone: {v}");
                assert!(Frame::resolve(&d.dir, rel).is_some(), "{rel}: {v}");
            }
            assert_eq!(v, walked(&d, &params), "{after:?}");
        }
    }
}
