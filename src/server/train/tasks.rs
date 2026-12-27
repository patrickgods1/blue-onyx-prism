//! The Import and Auto-label tabs' forms (`POST /train/import/start`,
//! `POST /train/autolabel/start`, also posted by the Review tab), the import preview
//! (`GET /v1/import/preview`, the line under the path field), the auto-label preview
//! (`POST /v1/autolabel/preview`, both pages' Preview button), the models an auto-label
//! run can use (`GET /v1/autolabel/models`) and the rows of their jobs.
//! Both are planned like the CLI does ([`crate::training::import::plan_import`],
//! [`crate::training::autolabel::plan_autolabel`]) and queued on the page's training queue
//! (one GPU job at a time with the training runs). Admin only, like every training route. The
//! auto-label form answers JSON (`{success, message, id}`) to a client that accepts
//! `application/json`, else the Auto-label tab.

use crate::config::Config;
use crate::resources::catalog;
use crate::server::answer::json_fail;
use crate::server::form::{all, checked, field, num};
use crate::server::train::runs::{Outcome, flash, outcome, service};
use crate::server::train::{AUTOLABEL, IMPORT};
use crate::server::{Shared, blocking};
use crate::training::autolabel::models::{self as al_models, ConfigWriter};
use crate::training::autolabel::{
    AutolabelJob, AutolabelRequest, FrameFilter, GdinoSize, VlmSize, default_status,
};
use crate::training::finish::Finish;
use crate::training::import::{ImportRequest, ImportSource, Selection};
use crate::training::service::RunState;
use crate::training::task::{TaskKind, TaskRecord};
use axum::Json;
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use std::path::PathBuf;
use std::sync::Arc;

/// A job of the queue as the page lists it.
pub(in crate::server) struct TaskRow {
    pub id: String,
    pub title: String,
    pub state: &'static str,
    pub busy: bool,
    pub percent: u8,
    pub describe: String,
    /// A finished job's line and More (empty while busy).
    pub outcome: Outcome,
    pub log_tail: String,
}

/// Pinned footage offered by the import form.
pub(in crate::server) struct FootageRow {
    pub key: &'static str,
    pub title: &'static str,
    pub license: &'static str,
    pub size: String,
}

pub(in crate::server) fn footage() -> Vec<FootageRow> {
    catalog::IMPORT_DATASETS
        .iter()
        .map(|r| FootageRow {
            key: catalog::install_key(r),
            title: r.title,
            license: r.license,
            size: catalog::format_size(r.size()),
        })
        .collect()
}

/// What a row says about `r`: [`TaskRecord::describe`], a queued job that follows an import
/// as "queued (after import <id>)".
fn describe_row(r: &TaskRecord, tasks: &[TaskRecord]) -> String {
    match (&r.after, r.state) {
        (Some(a), RunState::Queued)
            if tasks
                .iter()
                .any(|t| &t.id == a && t.kind == TaskKind::Import) =>
        {
            format!("queued (after import {a})")
        }
        _ => r.describe(),
    }
}

/// The Jobs tab's row of task `r` of `tasks` (`runs::history`).
pub(in crate::server) fn task_row(r: &TaskRecord, tasks: &[TaskRecord]) -> TaskRow {
    TaskRow {
        id: r.id.clone(),
        title: r.title.clone(),
        state: r.state.as_str(),
        busy: r.state.is_busy(),
        percent: r.percent,
        describe: describe_row(r, tasks),
        outcome: match r.state {
            s if s.is_busy() => Outcome::default(),
            RunState::Failed => outcome(
                RunState::Failed,
                r.stage.as_deref(),
                r.error.as_deref().unwrap_or("unknown error"),
            ),
            s => outcome(s, None, &r.describe()),
        },
        log_tail: r
            .log
            .iter()
            .rev()
            .take(4)
            .rev()
            .cloned()
            .collect::<Vec<_>>()
            .join("\n"),
    }
}

/// The import of a form: `source` = `path | url | dataset` and its field, the options and the
/// confirmations (`confirm_license`, `confirm_large`). Errors name the field.
pub(crate) fn import_from_form(f: &[(String, String)]) -> anyhow::Result<ImportRequest> {
    let src = field(f, "source").unwrap_or("path");
    let source = match src {
        "path" => ImportSource::Path(PathBuf::from(
            field(f, "path").ok_or_else(|| anyhow::anyhow!("file or folder: give a path"))?,
        )),
        "url" => ImportSource::Url(
            field(f, "url")
                .ok_or_else(|| anyhow::anyhow!("URL: give the video's URL"))?
                .to_string(),
        ),
        "dataset" => ImportSource::Dataset(
            field(f, "dataset")
                .ok_or_else(|| anyhow::anyhow!("dataset: choose one"))?
                .to_string(),
        ),
        other => anyhow::bail!("source: '{other}' is not path, url or dataset"),
    };
    let mut r = ImportRequest::new(source);
    r.camera = field(f, "camera").map(str::to_string);
    if let Some(n) = num(f, "frames", "frames")? {
        r.frames = n;
    }
    if let Some(v) = num(f, "scene", "scene-change threshold")? {
        r.scene_threshold = v;
    }
    if let Some(v) = num(f, "max_fps", "max fps")? {
        r.max_fps = v;
    }
    if let Some(v) = num(f, "every", "periodic frame")? {
        r.every_s = v;
    }
    if let Some(v) = num(f, "dedup_window", "dedup window")? {
        r.dedup_window_s = v;
    }
    if let Some(s) = field(f, "select") {
        r.selection = Selection::parse(s)
            .ok_or_else(|| anyhow::anyhow!("selection: '{s}' is not siglip or dhash"))?;
    }
    if let Some(n) = num(f, "max_candidates", "max candidates per video")? {
        r.max_candidates = n;
    }
    r.balance = !checked(f, "no_balance");
    r.license = field(f, "license").map(str::to_string);
    r.license_confirmed = checked(f, "confirm_license");
    r.allow_large = checked(f, "confirm_large");
    r.out_dir = field(f, "out_dir").map(PathBuf::from);
    r.ignore_memory_check = checked(f, "ignore_memory_check");
    r.validate()?;
    Ok(r)
}

/// The frame-filter fields of the auto-label form, each a key of [`FrameFilter`].
const FILTER_FIELDS: [&str; 6] = ["status", "scene", "camera", "label", "auto", "limit"];

/// The frame filter text of an auto-label form: the raw `frames` text (the Train tab's
/// "Other filters", the Review tab's and older forms' whole filter) followed by the structured
/// fields `status`, `scene`, `camera`, `label`, `auto`, `limit` and `again` (ticked = `again=1`)
/// whose key the raw text does not already name. `label` is a comma list of classes (any of
/// them), written `label=a|b`; a comma in another field's value is refused (it would split the
/// filter).
pub(crate) fn frame_filter_text(f: &[(String, String)]) -> anyhow::Result<String> {
    let raw = field(f, "frames").unwrap_or("");
    let named: Vec<String> = raw
        .split(',')
        .filter_map(|p| p.split_once('='))
        .map(|(k, _)| k.trim().to_ascii_lowercase())
        .collect();
    let mut parts: Vec<String> = Vec::new();
    if !raw.is_empty() {
        parts.push(raw.to_string());
    }
    for k in FILTER_FIELDS {
        if let Some(v) = field(f, k)
            && !named.iter().any(|n| n == k)
        {
            // Class pickers post `label` as a comma list; the frame filter's any-of is `|`.
            let v = if k == "label" {
                v.split(',')
                    .map(str::trim)
                    .filter(|c| !c.is_empty())
                    .collect::<Vec<_>>()
                    .join("|")
            } else if v.contains(',') {
                anyhow::bail!("{k}: '{v}' has a comma, which the frame filter cannot hold");
            } else {
                v.to_string()
            };
            if !v.is_empty() {
                parts.push(format!("{k}={v}"));
            }
        }
    }
    if checked(f, "again") && !named.iter().any(|n| n == "again") {
        parts.push("again=1".into());
    }
    Ok(parts.join(","))
}

/// The auto-label run of a form: the frame filter ([`frame_filter_text`]), `mode` (`labelers`
/// ignores `with_model`, `model` needs it; absent = `with_model` decides, as the Review tab and
/// older forms post), `gdino` (a size, or `sam3` for SAM 3 in its seat), `vlm` (`off` = none),
/// `rfdetr` / `siglip` (ticked = on; the Review tab's form sends them), `with_model` (any id of
/// `GET /v1/autolabel/models`),
/// `threshold`, for the labelers `gpu` (`cuda:N`; empty or `auto` = the automatic pick) and, when
/// `gdino` is `sam3`, `sam3_threshold` (empty = the default; ignored otherwise, so a stale value of
/// a hidden field refuses nothing), and for a run with a model `device` (empty = the model's), `model_accept_score` (empty = off),
/// `missing_only` (ticked = on); for the labelers `mdv6` (ticked = on) and `mdv6_threshold` (empty =
/// the default); `confirm_large`, `confirm_license` (ticked = confirmed). The run options `keep_on_cancel`,
/// `vlm_batch`, `prefetch`, `night_enhance`, `missing_unreviewed` and `vlm_min_on` (ticked = on; then
/// `vlm_min_score` applies) count only when the form posts `run_options` (the Train tab's card);
/// without it (the Review page, older forms) they keep the request's defaults. "Ticked" is
/// [`crate::server::form::checked`]: present and not `0`, `no`, `false`, `off` or empty, on every form here.
pub(crate) fn autolabel_from_form(f: &[(String, String)]) -> anyhow::Result<AutolabelRequest> {
    let with_model = match field(f, "mode") {
        Some("labelers") => None,
        Some("model") => Some(
            field(f, "with_model")
                .ok_or_else(|| anyhow::anyhow!("re-label: choose a trained model"))?
                .to_string(),
        ),
        Some(m) => anyhow::bail!("mode: '{m}' is not labelers or model"),
        None => field(f, "with_model").map(str::to_string),
    };
    let frames = FrameFilter::parse(&frame_filter_text(f)?, default_status(with_model.is_some()))?;
    let mut r = AutolabelRequest::new(frames);
    r.gdino = match field(f, "gdino").unwrap_or("tiny") {
        "off" => None,
        // A model run ignores the labelers' fields, and a page's select may still say SAM 3.
        "sam3" => {
            r.sam3 = with_model.is_none();
            None
        }
        g => Some(
            GdinoSize::parse(g)
                .ok_or_else(|| anyhow::anyhow!("MM-Grounding-DINO: '{g}' is not a size"))?,
        ),
    };
    r.vlm = match field(f, "vlm").unwrap_or("2b") {
        "off" => None,
        v => Some(VlmSize::parse(v).ok_or_else(|| anyhow::anyhow!("VLM: '{v}' is not a size"))?),
    };
    r.rfdetr = checked(f, "rfdetr");
    r.siglip = checked(f, "siglip");
    if field(f, "run_options").is_some() {
        r.keep_on_cancel = checked(f, "keep_on_cancel");
        r.vlm_batch = checked(f, "vlm_batch");
        r.prefetch = checked(f, "prefetch");
        r.night_enhance = checked(f, "night_enhance")
            .then_some(crate::training::autolabel::night::DEFAULT_NIGHT_ENHANCE);
        r.missing_unreviewed = checked(f, "missing_unreviewed");
        r.vlm_min_score = if checked(f, "vlm_min_on") {
            Some(
                num(f, "vlm_min_score", "VLM minimum score")?
                    .unwrap_or(crate::training::autolabel::SUGGESTED_VLM_MIN_SCORE),
            )
        } else {
            None
        };
    }
    if with_model.is_some() {
        // A model run's fields; the labelers' are ignored.
        r.device = field(f, "device").map(str::to_string);
        r.model_accept_score = num(f, "model_accept_score", "model accept score")?;
        r.missing_only = checked(f, "missing_only");
    } else {
        r.gpu = field(f, "gpu").map(str::to_string);
        r.mdv6 = checked(f, "mdv6");
        if r.mdv6
            && let Some(t) = num(f, "mdv6_threshold", "MegaDetector threshold")?
        {
            r.mdv6_threshold = t;
        }
        if r.sam3
            && let Some(t) = num(f, "sam3_threshold", "SAM 3 threshold")?
        {
            r.sam3_threshold = t;
        }
    }
    r.with_model = with_model;
    if let Some(t) = num(f, "threshold", "threshold")? {
        r.threshold = t;
    }
    r.allow_large = checked(f, "confirm_large");
    r.confirm_license = checked(f, "confirm_license");
    // The preview's "Start anyway" checkbox (shown only with a memory refusal).
    r.ignore_memory_check = checked(f, "ignore_memory_check");
    let classes: Vec<String> = all(f, "classes")
        .iter()
        .flat_map(|c| c.split(','))
        .map(|c| c.trim().to_string())
        .filter(|c| !c.is_empty())
        .collect();
    r.classes = (!classes.is_empty()).then_some(classes);
    r.validate()?;
    Ok(r)
}

/// The auto-label form's fields an import posts with `al.` (prefix stripped), without its frame
/// fields ([`FILTER_FIELDS`], `frames`, `again`): the run labels the import's frames
/// ([`crate::training::autolabel::plan_after_import`]). `missing_only` is left out too: new frames
/// are not reviewed, so it would select none.
fn chained_autolabel_fields(f: &[(String, String)]) -> Vec<(String, String)> {
    f.iter()
        .filter_map(|(k, v)| Some((k.strip_prefix("al.")?.to_string(), v.clone())))
        .filter(|(k, _)| {
            !FILTER_FIELDS.contains(&k.as_str())
                && !matches!(k.as_str(), "frames" | "again" | "missing_only")
        })
        .collect()
}

/// Default of `after_reject_score`.
const AFTER_REJECT_DEFAULT: f32 = 0.3;

/// The steps after an import of a form ([`Finish`]): `after_reject` (ticked; then
/// `after_reject_score`, 0.01..=1, default 0.3) and `after_accept` need `autolabel`,
/// `after_review_folder` needs `out_dir` (the import's folder `dataset_dir`). None when no step
/// is ticked. Errors name the option.
fn finish_from_form(
    f: &[(String, String)],
    chained: bool,
    out_dir: Option<&std::path::Path>,
    dataset_dir: &std::path::Path,
) -> anyhow::Result<Option<Finish>> {
    let reject = checked(f, "after_reject");
    let accept = checked(f, "after_accept");
    let folder = checked(f, "after_review_folder");
    if !chained && reject {
        anyhow::bail!(
            "reject auto boxes scoring below: needs Auto-label after import; tick \"Auto-label the \
             imported frames\" or untick it"
        );
    }
    if !chained && accept {
        anyhow::bail!(
            "accept frames whose boxes are all auto: accept: needs Auto-label after import; tick \
             \"Auto-label the imported frames\" or untick it"
        );
    }
    let reject_below = if reject {
        let v = num::<f32>(f, "after_reject_score", "reject auto boxes scoring below")?
            .unwrap_or(AFTER_REJECT_DEFAULT);
        if !(v.is_finite() && (0.01..=1.0).contains(&v)) {
            anyhow::bail!("reject auto boxes scoring below: must be between 0.01 and 1, got {v}");
        }
        Some(v)
    } else {
        None
    };
    if folder && out_dir.is_none() {
        anyhow::bail!(
            "show this folder on the Review tab: give a folder in Save frames to (the default \
             folder is the dataset folder the Review tab shows already)"
        );
    }
    let fin = Finish {
        reject_below,
        accept_auto: accept,
        review_folder: folder.then(|| dataset_dir.to_path_buf()),
        config_writer: None,
    };
    Ok((!fin.is_empty()).then_some(fin))
}

/// `POST /train/import/start`. With `autolabel` ticked, the auto-label card's fields (posted with
/// an `al.` prefix) queue an auto-label of the import's frames right after it
/// ([`chained_autolabel_fields`], [`crate::training::task::Task::after`]); the follow-up steps
/// ([`finish_from_form`]) run after the last task. Everything is planned before anything is
/// queued: a bad auto-label setting imports nothing.
pub(in crate::server) async fn import(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let result = (|| -> anyhow::Result<String> {
            let mut req = import_from_form(&f)?;
            if let ImportSource::Path(p) = &req.source {
                // Only what the page's file browser may show.
                let allowed = crate::server::browse::allowed_path(&config, &p.to_string_lossy())
                    .map_err(|e| anyhow::anyhow!("{}", e.into_parts().1))?;
                req.source = ImportSource::Path(allowed);
            }
            if let Some(d) = &req.out_dir {
                // The same check (a browsable folder or one picked in the native dialog), or a
                // folder an earlier import wrote to / under review.
                let allowed =
                    crate::server::review::allowed_folder(&state, &config, &d.to_string_lossy())
                        .map_err(|(_, m)| anyhow::anyhow!("save frames to: {m}"))?;
                crate::config::check_output_folder(
                    "save frames to",
                    &allowed,
                    &config.data_root(),
                )?;
                req.out_dir = Some(allowed);
            }
            let chained = checked(&f, "autolabel");
            let has_out_dir = req.out_dir.is_some();
            let cap = crate::training::capability_now();
            let mut job = crate::training::import::plan_import(&config, req, &cap)?;
            let mut finish = finish_from_form(
                &f,
                chained,
                has_out_dir.then_some(job.dataset_dir.as_path()),
                &job.dataset_dir,
            )?;
            if let Some(fin) = &mut finish {
                fin.config_writer = Some(Arc::new(ServerConfigWriter {
                    shared: shared.clone(),
                }));
            }
            let switches = finish.as_ref().is_some_and(|f| f.review_folder.is_some());
            let autolabel = if chained {
                let mut plan = || -> anyhow::Result<AutolabelJob> {
                    let mut req = autolabel_from_form(&chained_autolabel_fields(&f))?;
                    // The dates and times as the page picked them: the service's zone now.
                    req.frames.pin_zone(config.timezone);
                    let mut al = crate::training::autolabel::plan_after_import(
                        &config,
                        &state.config_path,
                        req,
                        &cap,
                        &job,
                    )?;
                    attach_seams(&shared, &config, &mut al);
                    al.finish = finish.take();
                    Ok(al)
                };
                Some(plan().map_err(|e| anyhow::anyhow!("auto-label: {e:#}"))?)
            } else {
                job.finish = finish.take();
                None
            };
            let title = crate::training::task::Task::title(&job);
            let shown = job.dataset_dir == crate::collect::CollectSettings::for_config(&config).dir;
            let out = job.dataset_dir.display().to_string();
            let svc = service(&shared);
            let import_id = svc
                .enqueue_task(Box::new(job))
                .map_err(anyhow::Error::msg)?;
            let mut msg = match autolabel {
                Some(al) => {
                    let al_title = crate::training::task::Task::title(&al);
                    if let Err(e) = svc.enqueue_task(Box::new(al)) {
                        svc.cancel(&import_id);
                        anyhow::bail!("auto-label: {e} (the import was cancelled too)");
                    }
                    format!(
                        "Queued: {title}, then {al_title}. The auto-label runs only when the \
                         import finishes with new frames; its boxes appear on the Review tab as \
                         pending auto boxes."
                    )
                }
                None => format!("Queued: {title}."),
            };
            if switches {
                msg.push_str(&format!(
                    " The Review tab switches to {out} when it is done."
                ));
            } else if shown {
                msg.push_str(" The frames appear on the Collect and Review tabs when it is done.");
            } else {
                msg.push_str(&format!(
                    " The frames are written to {out}; to review them, choose that folder on the \
                     Review tab."
                ));
            }
            Ok(msg)
        })();
        flash(
            &state,
            IMPORT,
            result.map_err(|e| format!("Not imported: {e:#}")),
        )
    })
    .await
}

/// `GET /v1/import/preview?path=<p>[&camera=<c>][&max_candidates=<n>][&out_dir=<d>]`: what an import
/// of `path` would read ([`crate::training::import::preview::Preview`] plus `success` and the
/// resolved `path`); a missing path, one outside the browsable (or natively picked) folders or
/// nothing importable there is also 200, `{success: false, message}` (the page previews while the
/// path is typed, so these are not request errors). The path
/// goes through the same check as the import itself ([`crate::server::browse::allowed_path`]).
///
/// The walk has a budget and runs one at a time ([`crate::training::import::preview`]): a large
/// folder answers `truncated: true` with a "large folder: ..." summary, and a request replaced
/// by a newer one while it waits or walks answers `{success: false, busy: true, message}` (the
/// page drops answers to stale requests anyway). A browser request marked `Sec-Fetch-Site:
/// cross-site` is 403: another site must not make the admin's browser walk the disks.
pub(in crate::server) async fn import_preview(
    State(shared): State<Shared>,
    headers: HeaderMap,
    Query(q): Query<Vec<(String, String)>>,
) -> Response {
    if crate::server::guard::fetch_site_cross(&headers) {
        return json_fail(
            StatusCode::FORBIDDEN,
            "Cross-site request refused: the import preview answers this server's own pages only.",
        );
    }
    blocking(move || {
        let state = shared.current();
        let config = state.config_read().clone();
        // A path being typed is not an error: 200 with success false and the reason.
        let fail = |message: String| json_fail(StatusCode::OK, message);
        let Some(raw) = field(&q, "path") else {
            return fail("give a file or folder path".into());
        };
        let path = match crate::server::browse::allowed_path(&config, raw) {
            Ok(p) => p,
            Err(e) => {
                return fail(e.into_parts().1);
            }
        };
        let per_video = match num::<usize>(&q, "max_candidates", "max candidates per video") {
            Ok(n) => n.unwrap_or(0),
            Err(e) => return fail(e.to_string()),
        };
        use crate::training::import::preview;
        // The folder the frames go to, whose videos are skipped. One the import would refuse is asked
        // nothing.
        let usual = crate::collect::CollectSettings::for_config(&config).dir;
        let dataset = match field(&q, "out_dir") {
            Some(d) => crate::server::review::allowed_folder(&state, &config, d).ok(),
            None => Some(usual.clone()),
        };
        let own =
            crate::training::import::own_folders(&config, dataset.as_deref().unwrap_or(&usual));
        match preview::preview_latest(
            &path,
            field(&q, "camera"),
            per_video,
            &own,
            dataset.as_deref(),
        ) {
            Ok(p) => {
                let mut v = serde_json::to_value(&p).unwrap_or_default();
                if let Some(o) = v.as_object_mut() {
                    o.insert("success".into(), true.into());
                    o.insert("path".into(), path.display().to_string().into());
                }
                Json(v).into_response()
            }
            Err(e) if e.downcast_ref::<preview::Busy>().is_some() => Json(serde_json::json!({
                "success": false, "busy": true, "message": e.to_string()
            }))
            .into_response(),
            Err(e) => fail(format!("{e:#}")),
        }
    })
    .await
}

/// `POST /train/autolabel/start`: the Auto-label tab, or with `Accept: application/json` 200
/// `{success: true, message, id}` (the task id, polled in `GET /v1/train` `tasks[]`) / 400
/// `{success: false, message}` / 503 `folder_missing` ([`review_folder_missing`]).
pub(in crate::server) async fn autolabel(
    State(shared): State<Shared>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    let json = crate::server::wants_json(&headers);
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        if json && let Some(missing) = review_folder_missing(&config) {
            return missing;
        }
        let result = (|| -> anyhow::Result<(String, String)> {
            let mut req = autolabel_from_form(&f)?;
            // The dates and times as the page picked them: the service's zone now, kept in the
            // queued record whatever the zone is when the run starts.
            req.frames.pin_zone(config.timezone);
            let cap = crate::training::capability_now();
            let mut job =
                crate::training::autolabel::plan_autolabel(&config, &state.config_path, req, &cap)?;
            attach_seams(&shared, &config, &mut job);
            let title = crate::training::task::Task::title(&job);
            let missing = job.request.missing_only;
            let id = service(&shared)
                .enqueue_task(Box::new(job))
                .map_err(anyhow::Error::msg)?;
            let mut msg = format!(
                "Queued: {title}. The boxes appear on the Review tab as pending auto boxes when \
                 it is done."
            );
            if missing {
                msg.push_str(
                    " A frame that gains a box leaves exports until you save it again on the \
                     Review tab.",
                );
            }
            Ok((msg, id))
        })();
        match (result, json) {
            (Ok((m, id)), true) => {
                Json(serde_json::json!({"success": true, "message": m, "id": id})).into_response()
            }
            (Err(e), true) => json_fail(StatusCode::BAD_REQUEST, format!("Not queued: {e:#}")),
            (r, false) => flash(
                &state,
                AUTOLABEL,
                r.map(|(m, _)| m).map_err(|e| format!("Not queued: {e:#}")),
            ),
        }
    })
    .await
}

/// The answer of a route that works on the folder under review while that is missing, as the Review
/// routes give it (503, `folder_missing`); None when it is there or still to be made.
fn review_folder_missing(config: &Config) -> Option<Response> {
    let dir = config.collect.resolved_review_dir(&config.data_root());
    config
        .collect
        .review_folder_problem(&dir)
        .map(crate::server::review::folder_unavailable)
}

/// `POST /v1/autolabel/preview` with the fields of the auto-label form
/// ([`autolabel_from_form`]): 200 `{success: true, ...}`
/// ([`crate::training::autolabel::preview::AutolabelPreview`]), 400 `{success: false, message}` or 503
/// `folder_missing` ([`review_folder_missing`]).
/// It reads every sidecar of the folder, so the pages call it on a click, never while typing.
/// Nothing is queued or written, and no gate of a real run applies: an answer here does not mean
/// this machine can run it.
pub(in crate::server) async fn autolabel_preview(
    State(shared): State<Shared>,
    body: axum::body::Bytes,
) -> Response {
    blocking(move || {
        let state = shared.current();
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        if let Some(missing) = review_folder_missing(&config) {
            return missing;
        }
        let preview = autolabel_from_form(&f)
            .and_then(|r| crate::training::autolabel::preview_autolabel(&config, r))
            .and_then(|p| serde_json::to_value(&p).map_err(anyhow::Error::from));
        match preview {
            Ok(mut v) => {
                if let Some(o) = v.as_object_mut() {
                    o.insert("success".into(), true.into());
                }
                Json(v).into_response()
            }
            Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
        }
    })
    .await
}

/// The server's seams of a run with a model: the runtimes of the generation current at each
/// detection (no second OpenVINO / ONNX Runtime instance, and a queued job pins no retired
/// generation's runtimes, audit RA-100) and the config writer of the model entry it adds.
fn attach_seams(shared: &Shared, config: &Config, job: &mut AutolabelJob) {
    if job.request.with_model.is_some() {
        let s = shared.clone();
        job.detector = Some(Arc::new(
            crate::training::autolabel::relabel::CurrentDetector {
                config: config.clone(),
                resolve: Arc::new(move || s.current().registry.runtimes().cloned()),
                no_cache: false,
            },
        ));
        job.config_writer = Some(Arc::new(ServerConfigWriter {
            shared: shared.clone(),
        }));
    }
}

/// Saves the config entry a run with a local or catalog model adds (disabled) through
/// [`crate::server::save_config`], on the generation current at that moment.
struct ServerConfigWriter {
    shared: Shared,
}

impl ConfigWriter for ServerConfigWriter {
    fn update(
        &self,
        edit: &mut dyn FnMut(&mut Config) -> anyhow::Result<()>,
    ) -> anyhow::Result<(Config, String)> {
        let state = self.shared.current();
        let saved = crate::server::save_config(&state, "autolabel", |c| edit(c))?;
        let c = state.config_read().clone();
        Ok((c, saved))
    }
}

/// One device choice of `GET /v1/autolabel/models`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(in crate::server) struct DeviceChoice {
    pub value: String,
    pub label: String,
}

/// `auto` (with what it picks now), then every runnable device option.
fn device_choices(sel: &crate::backend::select::Selection) -> Vec<DeviceChoice> {
    let pick = sel
        .auto_pick()
        .map_or_else(|| "nothing runnable".to_string(), |o| o.spec.to_string());
    std::iter::once(DeviceChoice {
        value: "auto".into(),
        label: format!("auto ({pick})"),
    })
    .chain(
        sel.options
            .iter()
            .filter(|o| o.runnable)
            .map(|o| DeviceChoice {
                value: o.spec.to_string(),
                label: format!("{} \u{2014} {}", o.spec, o.label),
            }),
    )
    .collect()
}

/// `GET /v1/autolabel/models`: `{success, models, devices, default_threshold}`: every model a
/// run with a model can use ([`al_models::model_options`]: config, local files, catalog), the
/// runnable devices (`auto` first) and the default score threshold.
pub(in crate::server) async fn autolabel_models(State(shared): State<Shared>) -> Response {
    blocking(move || {
        let state = shared.current();
        let config = state.config_read().clone();
        let models = al_models::model_options(&config);
        let snap = crate::server::devices::devices_snapshot(&state);
        Json(serde_json::json!({
            "success": true,
            "models": models,
            "devices": device_choices(&snap.selection),
            // As the f64 0.3, not the f32's 0.30000001192092896 the forms would show.
            "default_threshold": (f64::from(al_models::DEFAULT_THRESHOLD) * 100.0).round() / 100.0,
        }))
        .into_response()
    })
    .await
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
