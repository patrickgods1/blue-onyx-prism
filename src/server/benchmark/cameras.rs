//! "Your cameras" on the Benchmark pages ([`crate::benchmark::cameras`]): its row on the Run step
//! (first; the line of frames, cameras, days, sizes and scenes, or why it cannot be ticked),
//! `labelsChanged` of `GET /v1/benchmark` (frames whose labels changed since the snapshot a run
//! scored against), and `POST /v1/benchmark/rescore`. The counts come from the background walk of
//! [`crate::benchmark::cameras::live`]: a poll never walks the review folder.

use super::pages::DatasetRow;
use super::{AppState, json_fail, raw};
use crate::benchmark::cameras::live::{self, Found};
use crate::benchmark::cameras::snapshot::{self, GtSnapshot};
use crate::benchmark::cameras::{ID, Source, TITLE};
use crate::benchmark::results_path;
use crate::config::Config;
use crate::sync::LockExt;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::value::RawValue;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The row's state while the first walk of the folder runs: the Run page then links "reload for
/// the numbers" (no route answers the count alone, and asking for the whole page again is heavy).
pub(super) const COUNTING: &str = "counting";

/// How long the page waits for the first walk of the folder before it shows "counting".
const PAGE_WAIT: Duration = Duration::from_millis(1500);

/// The Run step's row of the set: the line of frames, cameras, days, sizes and scenes, or why it
/// cannot be ticked ("review frames first", a missing folder).
pub(super) fn dataset_row(c: &Config, checked: bool) -> DatasetRow {
    let src = Source::of(c);
    let mut current = live::peek(&src);
    let deadline = Instant::now() + PAGE_WAIT;
    while current.is_none() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(50));
        current = live::peek(&src);
    }
    let base = DatasetRow {
        value: ID.to_string(),
        title: TITLE.to_string(),
        tests: String::new(),
        size: String::new(),
        images: 0,
        state_text: String::new(),
        chip: "same",
        checked,
        download_id: None,
        folder: false,
        selectable: true,
    };
    match current.as_deref().map(|c| &c.found) {
        Some(Found::Ready { survey, .. }) => DatasetRow {
            tests: survey.line(),
            size: format!("{} labelled objects", survey.objects),
            images: survey.frames,
            state_text: if survey.low_confidence() {
                "low confidence".into()
            } else {
                "recommended".into()
            },
            chip: if survey.low_confidence() {
                "warn"
            } else {
                "ok"
            },
            ..base
        },
        Some(Found::Missing(why)) => DatasetRow {
            tests: why.clone(),
            state_text: "folder missing".into(),
            chip: "bad",
            checked: false,
            selectable: false,
            ..base
        },
        Some(Found::Empty) => DatasetRow {
            tests: "No reviewed frame yet: review frames on the Train area's Review step to \
                    benchmark on your own cameras"
                .into(),
            state_text: "no reviewed frame".into(),
            checked: false,
            selectable: false,
            ..base
        },
        None => DatasetRow {
            tests: format!("Counting the reviewed frames of {}", src.dir.display()),
            state_text: COUNTING.into(),
            ..base
        },
    }
}

/// The last `labelsChanged` and what it was computed from (the snapshot's stamp, the walk's time,
/// the source): the snapshot (MBs of labels) is parsed only when one of them changes.
static LAST: Mutex<Option<(String, Arc<RawValue>)>> = Mutex::new(None);

/// The snapshot identity the saved results recorded for Your cameras and its frame count, read
/// without loading the results (None: no such set).
fn recorded_snapshot(results: &std::path::Path) -> Option<(Option<snapshot::SnapshotId>, usize)> {
    #[derive(serde::Deserialize)]
    struct Set {
        id: String,
        #[serde(default)]
        snapshot: Option<snapshot::SnapshotId>,
        #[serde(default)]
        images: Vec<serde::de::IgnoredAny>,
    }
    #[derive(serde::Deserialize)]
    struct Head {
        #[serde(default)]
        image_sets: Vec<Set>,
    }
    let bytes = std::fs::read(results).ok()?;
    let head: Head = serde_json::from_slice(&bytes).ok()?;
    head.image_sets
        .into_iter()
        .find(|s| s.id == ID)
        .map(|s| (s.snapshot, s.images.len()))
}

/// `labelsChanged` of `GET /v1/benchmark`: `null` without a snapshot; else `{frames, changed,
/// left, joined, unknown}` ([`snapshot::Changes`]) from the last walk, `{frames: null, computing:
/// true}` before the first one, `{frames: null, folderMissing: true, message}` when the folder
/// cannot be read. When the snapshot is not the one the results were saved with
/// ([`snapshot::mismatch`]): `stale: true` and the `message`, `frames` at least the set's frames,
/// so the page offers a Re-score. Never waits for a walk.
pub(super) fn labels_changed(state: &AppState, c: &Config) -> Arc<RawValue> {
    let results = results_path(&state.config_path);
    let gt = snapshot::path_beside(&results);
    let stamp = crate::benchmark::search::file_stamp(&gt);
    if stamp.is_none() {
        return RawValue::NULL.to_owned().into();
    }
    let src = Source::of(c);
    let current = live::peek(&src);
    let key = format!(
        "{}|{stamp:?}|{:?}|{}|{:?}",
        gt.display(),
        crate::benchmark::search::file_stamp(&results),
        src.key(),
        current.as_ref().map(|c| c.at)
    );
    if let Some((k, v)) = LAST.lock_recover().as_ref()
        && *k == key
    {
        return v.clone();
    }
    let value = match current.as_deref().map(|c| &c.found) {
        None => serde_json::json!({ "frames": null, "computing": true }),
        Some(Found::Missing(why)) => {
            serde_json::json!({ "frames": null, "folderMissing": true, "message": why })
        }
        Some(found) => match GtSnapshot::load_with_id(&gt) {
            Ok(Some((snap, id))) => {
                let empty = std::collections::BTreeMap::new();
                let now = match found {
                    Found::Ready { reviewed, .. } => reviewed,
                    _ => &empty,
                };
                let mut changes = snapshot::changes(&snap, now);
                let stale = recorded_snapshot(&results).and_then(|(recorded, frames)| {
                    snapshot::mismatch(recorded.as_ref(), &id).map(|why| (why, frames))
                });
                if let Some((_, frames)) = &stale {
                    changes.frames = changes.frames.max(*frames);
                }
                let mut v = serde_json::to_value(changes).unwrap_or_default();
                if let (Some((why, _)), Some(o)) = (stale, v.as_object_mut()) {
                    o.insert("stale".into(), true.into());
                    o.insert("message".into(), why.into());
                }
                v
            }
            Ok(None) => serde_json::Value::Null,
            Err(e) => serde_json::json!({ "frames": null, "message": format!("{e:#}") }),
        },
    };
    let value: Arc<RawValue> = raw(&value).into();
    *LAST.lock_recover() = Some((key, value.clone()));
    value
}

/// `POST /v1/benchmark/rescore`: the stored predictions of Your cameras scored against the
/// labels now, no inference ([`crate::benchmark::cameras::rescore`]); the snapshot is replaced.
/// Under the results lock as a Re-score (a run's start answers 409 meanwhile). 409 while a
/// benchmark runs (checked under the lock) and when the snapshot is of another folder or class
/// list (run the benchmark again); 503 `folder_missing` when the review folder cannot be read.
pub(in crate::server) async fn rescore(State(state): State<Arc<AppState>>) -> Response {
    crate::server::blocking(move || {
        let path = results_path(&state.config_path);
        let held = match crate::benchmark::results_io::lock(
            &path,
            crate::benchmark::results_io::Holder::Rescore,
        ) {
            Ok(h) => h,
            Err(e) => {
                return json_fail(StatusCode::CONFLICT, format!("Not re-scored: {e:#}"));
            }
        };
        if state.benchmark.is_running() {
            return json_fail(
                StatusCode::CONFLICT,
                "a benchmark is running; re-score once it has finished",
            );
        }
        let cfg = state.config_read().clone();
        let src = Source::of(&cfg);
        if let Some(why) = src.problem {
            return crate::server::review::folder_unavailable(why);
        }
        let preds = crate::benchmark::search::preds_path(&state.config_path);
        let done = crate::benchmark::cameras::rescore::rescore_locked(&held, &cfg, &path, &preds);
        drop(held);
        match done {
            Ok(r) => {
                tracing::info!(
                    runs = r.runs,
                    frames = r.frames,
                    changed = r.changes.changed,
                    left = r.changes.left,
                    unknown = r.unknown.len(),
                    need_run = r.need_run,
                    "benchmark: {TITLE} re-scored against the current labels"
                );
                // The page's next poll walks again for the new counts.
                live::walk(&src);
                Json(serde_json::json!({ "success": true, "rescored": r })).into_response()
            }
            Err(e) => json_fail(
                if e.downcast_ref::<crate::benchmark::cameras::rescore::SourceChanged>()
                    .is_some()
                {
                    StatusCode::CONFLICT
                } else {
                    StatusCode::UNPROCESSABLE_ENTITY
                },
                format!("Not re-scored: {e:#}"),
            ),
        }
    })
    .await
}

#[cfg(test)]
mod tests;
