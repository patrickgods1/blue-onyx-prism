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
mod tests;
