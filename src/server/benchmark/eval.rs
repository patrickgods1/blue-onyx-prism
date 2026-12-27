//! The evaluation core's endpoints ([`crate::benchmark::eval`]), JSON in camelCase, signed in
//! (admin routes), computed off the runtime threads ([`crate::server::blocking`]):
//!
//! - `GET /v1/benchmark/compare?set=&scene=&goal=&tune_for=&classes=&budget=`: every combo on
//!   one image set judged for the goal ([`crate::benchmark::eval::compare`]); `goal=` etc. try a
//!   goal without saving it; `picks=1` adds `picks`, per row its Tune view's suggestion on that set
//!   for that goal ([`tune::Pick`]: the Tune page's table), and `picksNote`, a sentence, when the
//!   results are of other hardware;
//! - `GET /v1/benchmark/tune?model=&device=&set=&goal=&tune_for=&classes=`: one combo's 0.01
//!   grid, suggested pick, interval, targets and the saved value
//!   ([`crate::benchmark::eval::tune`]);
//! - `GET /v1/benchmark/tune/images?model=&device=&set=&threshold=&kind=miss|fa|all&camera=
//!   &scene=&offset=&limit=`: the frames for the Tune strips and the Images page, worst first;
//! - `POST /v1/benchmark/goal` (form: `optimize_for` (or `goal`), `tune_for`, `classes`,
//!   `speed_budget_ms` (or `budget`); absent = unchanged, `classes=all` / `budget=none` clear;
//!   `accuracy_weight`, the grade's): validates and saves `benchmark.goal` and the weight in one
//!   `save_config`, answers the new ranking. A weight also re-grades the saved results
//!   ([`super::run::rescore_saved`]).
//!
//! Answers are cached in memory ([`VIEWS`], at most [`CACHE_ENTRIES`], each dropped after
//! [`crate::benchmark::search::CACHE_IDLE`] unread) per (results, stored predictions and labels
//! snapshot file stamps, config revision, goal, set, scene, ...), so a page switching tabs does
//! not recompute.

use crate::benchmark::combos::{Inputs, Parts};
use crate::benchmark::current::ModelNow;
use crate::benchmark::eval::{Goal, Optimize, compare, tune};
use crate::benchmark::report::HardwareSummary;
use crate::benchmark::search::file_stamp;
use crate::benchmark::search::{CACHE_IDLE, IdleCache, StoredPreds, preds_path};
use crate::benchmark::service::{RunRequest, parse_accuracy_weight};
use crate::benchmark::{BenchmarkResults, results_path};
use crate::config::Config;
use crate::server::answer::{Answer, Refused, json_fail};
use crate::server::form::{self, field_in};
use crate::server::{AppState, save_config};
use axum::Json;
use axum::extract::rejection::{FormRejection, QueryRejection};
use axum::extract::{Form, Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::HashMap;
use std::sync::Arc;

/// Answers kept at most (the least recently read goes first).
pub(super) const CACHE_ENTRIES: usize = 16;
/// Example frames per answer by default, and at most.
const IMAGES_DEFAULT: usize = 24;
const IMAGES_MAX: usize = 200;

/// The computed answers (see the module docs): at most [`CACHE_ENTRIES`], each dropped by the
/// cache's own thread after [`CACHE_IDLE`] unread, so a closed page leaves nothing behind
/// (RA-098).
type ViewCache = IdleCache<String, Arc<serde_json::Value>>;
static VIEWS: ViewCache = IdleCache::with_capacity(CACHE_IDLE, CACHE_ENTRIES);

/// The saved results seen through the config now, the stored predictions and what the combos
/// reads of the config.
pub(super) struct Loaded {
    pub(super) results: BenchmarkResults,
    pub(super) preds: Arc<StoredPreds>,
    pub(super) cfg: Config,
    pub(super) now: HashMap<String, ModelNow>,
    pub(super) parts: Parts,
}

/// What the config and the registry say about each model now ([`super::models_now`]: the
/// threshold each loaded worker runs with, the device the config resolves to).
fn now_of(state: &AppState, cfg: &Config) -> HashMap<String, ModelNow> {
    let snap = crate::server::devices_snapshot(state);
    super::models_now(state, cfg, &snap)
}

/// The file stamps, the config revision and the models' state now (sorted: a reload, a
/// fallback to another device or a new running threshold changes it, as for `saved_view`)
/// the answers depend on.
fn stamp_of(state: &AppState, revision: u64, now: &HashMap<String, ModelNow>) -> String {
    let path = results_path(&state.config_path);
    let preds = preds_path(&state.config_path);
    let gt = crate::benchmark::cameras::snapshot::path_beside(&path);
    let mut sorted: Vec<_> = now.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    format!(
        "{:?}|{:?}|{:?}|{revision}|{sorted:?}",
        file_stamp(&path),
        file_stamp(&preds),
        file_stamp(&gt)
    )
}

/// Load what the views read, seen through `cfg` and the models' state `now` (the snapshot the
/// caller keyed its answer by, [`stamp_of`]: the key and the value come from one state); 404
/// without results or stored predictions, 500 with the reason when they do not load.
pub(super) fn load(
    state: &AppState,
    cfg: Config,
    now: HashMap<String, ModelNow>,
) -> Result<Loaded, Refused> {
    let (mut results, preds) = super::load_saved(state)
        .map_err(|(what, e)| super::not_loaded(what, &e))?
        .ok_or_else(|| Refused::new(StatusCode::NOT_FOUND, "no benchmark results yet"))?;
    let preds = preds.filter(|p| !p.runs.is_empty()).ok_or_else(|| {
        Refused::new(
            StatusCode::NOT_FOUND,
            "no stored predictions: run a benchmark first",
        )
    })?;
    crate::benchmark::current::rebase(&mut results, Some(&preds), &now);
    crate::benchmark::trained_on::backfill(&mut results, &cfg);
    let parts = Parts::of(&results, &cfg);
    Ok(Loaded {
        results,
        preds,
        cfg,
        now,
        parts,
    })
}

impl Loaded {
    /// The compare view of `goal` on `set` / `scene`.
    pub(super) fn compare(
        &self,
        goal: &Goal,
        set: Option<&str>,
        scene: Option<&str>,
    ) -> compare::CompareView {
        let default_model = crate::training::switch::current_default(&self.cfg);
        let inputs = Inputs {
            results: &self.results,
            preds: Some(&self.preds),
            now: &self.now,
            default_model: default_model.as_deref(),
            configured: &self.parts.configured,
            trained: &self.parts.trained,
            seen: &self.parts.seen,
            reachable: &|s| s.dir.as_deref().is_some_and(std::path::Path::is_dir),
        };
        compare::build(
            &inputs,
            compare::Request {
                goal,
                weights: self.cfg.benchmark.weights,
                set,
                scene,
            },
        )
    }

    /// The Tune view of `model` on `device` (None: the one the view chooses), with what the config
    /// says of it: the saved confidence, and whether a threshold can be saved under its name.
    fn tune(
        &self,
        goal: &Goal,
        model: &str,
        device: Option<&str>,
        set: Option<&str>,
    ) -> anyhow::Result<tune::TuneView> {
        let mut view = tune::build_for(
            &self.results,
            &self.preds,
            tune::Request {
                model,
                device,
                set,
                goal,
                weights: self.cfg.benchmark.weights,
                saved: None,
            },
            &self.parts,
        )?;
        view.saved = saved_of(&self.cfg, &view.model, &view.device).map(|(t, s)| tune::Saved {
            threshold: t,
            source: s,
        });
        if let Some(why) = no_model_of(&self.cfg, &view.model) {
            view.savable = false;
            view.not_savable = Some(format!("not savable: {why}"));
        }
        Ok(view)
    }

    /// The suggestion of every row of `view`, from its Tune view on the same set and goal. A goal
    /// that only ranks (AP50, the grade, ...) is asked with its tuning objective alone: the picks are
    /// the same, without the intervals of the ranking, which no pick holds.
    fn picks(&self, view: &compare::CompareView, goal: &Goal) -> Vec<tune::Pick> {
        let set = view.set.as_ref().map(|s| s.id.as_str());
        let goal = &Goal {
            optimize_for: Optimize::Threshold(goal.tuning()),
            ..goal.clone()
        };
        view.rows
            .iter()
            .map(|r| match self.tune(goal, &r.model, Some(&r.device), set) {
                Ok(v) => tune::Pick::of(&v),
                Err(e) => tune::Pick::failed(&r.model, &r.device, &format!("{e:#}")),
            })
            .collect()
    }
}

/// Why no threshold can be saved under the result name `result`: it is another model's As served or
/// variant result, or no model of the config. None: it is a configured model.
fn no_model_of(cfg: &Config, result: &str) -> Option<String> {
    if cfg.model(result).is_some() {
        return None;
    }
    use crate::benchmark::variant;
    Some(match variant::owner(cfg, result) {
        Some(m) => {
            let (name, kind) = (m.effective_name(), variant::is_served(result));
            let kind = if kind { "As served" } else { "variant" };
            format!("this is a result of {name} ({kind}); save the threshold on {name} itself")
        }
        None => "this model is no longer in the config".to_string(),
    })
}

/// The saved goal with what the query tries.
fn goal_of(cfg: &Config, m: &HashMap<String, String>) -> Result<Goal, Refused> {
    cfg.benchmark
        .goal
        .try_with(
            field_in(m, "goal").or_else(|| field_in(m, "optimize_for")),
            field_in(m, "tune_for"),
            field_in(m, "classes"),
            field_in(m, "budget").or_else(|| field_in(m, "speed_budget_ms")),
        )
        .map_err(|e| Refused::new(StatusCode::BAD_REQUEST, e))
}

/// The cached answer under `key`, else `make()`'s (cached when it succeeded).
fn cached(
    key: String,
    make: impl FnOnce() -> Result<serde_json::Value, Refused>,
) -> Result<Arc<serde_json::Value>, Refused> {
    cached_in(&VIEWS, key, make)
}

/// [`cached`] in `cache` (tests).
fn cached_in(
    cache: &'static ViewCache,
    key: String,
    make: impl FnOnce() -> Result<serde_json::Value, Refused>,
) -> Result<Arc<serde_json::Value>, Refused> {
    if let Some(v) = cache.get(&key) {
        return Ok(v);
    }
    let v = Arc::new(make()?);
    cache.put(key, v.clone());
    Ok(v)
}

fn answer(r: Result<Arc<serde_json::Value>, Refused>) -> Response {
    match r {
        Ok(v) => Json((*v).clone()).into_response(),
        Err(e) => e.into_response(),
    }
}

type QueryMap = Result<Query<HashMap<String, String>>, QueryRejection>;

/// `GET /v1/benchmark/compare` (see the module docs).
pub(in crate::server) async fn compare_route(
    State(state): State<Arc<AppState>>,
    query: QueryMap,
) -> Answer {
    let Query(m) = query.map_err(form::rejected)?;
    Ok(crate::server::blocking(move || answer(compare_blocking(&state, &m))).await)
}

fn compare_blocking(
    state: &AppState,
    m: &HashMap<String, String>,
) -> Result<Arc<serde_json::Value>, Refused> {
    let (revision, cfg) = state.config.snapshot();
    let goal = goal_of(&cfg, m)?;
    let set = field_in(m, "set").map(str::to_string);
    let scene = field_in(m, "scene")
        .filter(|s| *s != "all")
        .map(str::to_string);
    if let Some(s) = &scene
        && !compare::SCENES.contains(&s.as_str())
    {
        return Err(Refused::new(
            StatusCode::BAD_REQUEST,
            format!("scene '{s}': use all, day, night or ir"),
        ));
    }
    let picks = field_in(m, "picks") == Some("1");
    let now = now_of(state, &cfg);
    let key = format!(
        "compare|{}|{}|{set:?}|{scene:?}|{picks}",
        stamp_of(state, revision, &now),
        goal.key()
    );
    cached(key, || {
        let l = load(state, cfg, now)?;
        let view = l.compare(&goal, set.as_deref(), scene.as_deref());
        let mut answer = serde_json::json!({ "success": true, "compare": view });
        if picks && let Some(o) = answer.as_object_mut() {
            o.insert("picks".into(), serde_json::json!(l.picks(&view, &goal)));
            let here = HardwareSummary::current();
            if let Some(d) = l.results.hardware.difference(&here) {
                let note = format!("Note: {}.", HardwareSummary::picked_elsewhere(&d));
                o.insert("picksNote".into(), note.into());
            }
        }
        Ok(answer)
    })
}

/// The saved confidence of `model` on `device` and its source.
fn saved_of(cfg: &Config, model: &str, device: &str) -> Option<(f32, String)> {
    let m = crate::benchmark::variant::owner(cfg, model)?;
    let (t, src) = m.threshold_on(Some(device), cfg.confidence_threshold);
    Some((t, src.label()))
}

/// `GET /v1/benchmark/tune` (see the module docs).
pub(in crate::server) async fn tune_route(
    State(state): State<Arc<AppState>>,
    query: QueryMap,
) -> Answer {
    let Query(m) = query.map_err(form::rejected)?;
    Ok(crate::server::blocking(move || answer(tune_blocking(&state, &m))).await)
}

fn tune_blocking(
    state: &AppState,
    m: &HashMap<String, String>,
) -> Result<Arc<serde_json::Value>, Refused> {
    let (revision, cfg) = state.config.snapshot();
    let model = field_in(m, "model")
        .ok_or_else(|| form::missing("model"))?
        .to_string();
    let device = field_in(m, "device").map(str::to_string);
    let set = field_in(m, "set").map(str::to_string);
    let goal = goal_of(&cfg, m)?;
    let now = now_of(state, &cfg);
    let key = format!(
        "tune|{}|{}|{}|{device:?}|{set:?}",
        stamp_of(state, revision, &now),
        goal.key(),
        tune::key_of(&model)
    );
    cached(key, || {
        let l = load(state, cfg, now)?;
        let view = l
            .tune(&goal, &model, device.as_deref(), set.as_deref())
            .map_err(|e| Refused::new(StatusCode::NOT_FOUND, format!("{e:#}")))?;
        Ok(serde_json::json!({ "success": true, "tune": view }))
    })
}

/// `GET /v1/benchmark/tune/images` (see the module docs).
pub(in crate::server) async fn tune_images_route(
    State(state): State<Arc<AppState>>,
    query: QueryMap,
) -> Answer {
    let Query(m) = query.map_err(form::rejected)?;
    Ok(crate::server::blocking(move || answer(tune_images_blocking(&state, &m))).await)
}

fn tune_images_blocking(
    state: &AppState,
    m: &HashMap<String, String>,
) -> Result<Arc<serde_json::Value>, Refused> {
    let bad = |s: String| Refused::new(StatusCode::BAD_REQUEST, s);
    let (revision, cfg) = state.config.snapshot();
    let model = field_in(m, "model")
        .ok_or_else(|| form::missing("model"))?
        .to_string();
    let device = field_in(m, "device").map(str::to_string);
    let set = field_in(m, "set").map(str::to_string);
    let threshold: f32 = field_in(m, "threshold")
        .ok_or_else(|| bad("give `threshold` (0..1)".into()))?
        .parse()
        .map_err(|_| bad("threshold: not a number".into()))?;
    if !(threshold.is_finite() && (0.0..=1.0).contains(&threshold)) {
        return Err(bad("threshold: must be in 0..1".into()));
    }
    let kind: tune::Kind = field_in(m, "kind").unwrap_or("miss").parse().map_err(bad)?;
    let limit = match field_in(m, "limit") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| bad("limit: not a whole number".into()))?
            .clamp(1, IMAGES_MAX),
        None => IMAGES_DEFAULT,
    };
    let offset = match field_in(m, "offset") {
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| bad("offset: not a whole number".into()))?,
        None => 0,
    };
    let camera = field_in(m, "camera")
        .filter(|c| *c != "all")
        .map(str::to_string);
    let scene = field_in(m, "scene")
        .filter(|s| *s != "all")
        .map(str::to_string);
    if let Some(s) = &scene
        && !compare::SCENES.contains(&s.as_str())
    {
        return Err(bad(format!("scene '{s}': use all, day, night or ir")));
    }
    let goal = goal_of(&cfg, m)?;
    let now = now_of(state, &cfg);
    let key = format!(
        "images|{}|{}|{}|{device:?}|{set:?}|{threshold}|{kind:?}|{limit}|{offset}|{camera:?}|{scene:?}",
        stamp_of(state, revision, &now),
        goal.key(),
        tune::key_of(&model)
    );
    cached(key, || {
        let l = load(state, cfg, now)?;
        let ex = tune::images(
            &l.results,
            &l.preds,
            tune::ImagesRequest {
                model: &model,
                device: device.as_deref(),
                set: set.as_deref(),
                goal: &goal,
                threshold,
                kind,
                camera: camera.as_deref(),
                scene: scene.as_deref(),
                offset,
                limit,
            },
        )
        .map_err(|e| Refused::new(StatusCode::NOT_FOUND, format!("{e:#}")))?;
        Ok(serde_json::json!({ "success": true, "images": ex }))
    })
}

/// A row of the ranking summary of `POST /v1/benchmark/goal`.
fn ranking_summary(view: &compare::CompareView) -> serde_json::Value {
    let rows: Vec<serde_json::Value> = view
        .rows
        .iter()
        .map(|r| {
            serde_json::json!({
                "model": r.model,
                "device": r.device,
                "rank": r.rank,
                "position": r.position,
                "block": r.block,
                "metric": r.metric,
                "confidence": r.confidence,
            })
        })
        .collect();
    serde_json::json!({
        "set": view.set.as_ref().map(|s| s.id.clone()),
        "headline": view.headline,
        "rows": rows,
    })
}

/// `POST /v1/benchmark/goal` (see the module docs).
pub(in crate::server) async fn goal_route(
    State(state): State<Arc<AppState>>,
    form: Result<Form<Vec<(String, String)>>, FormRejection>,
) -> Response {
    let form = match form {
        Ok(Form(f)) => f,
        Err(e) => return form::rejected(e).into_response(),
    };
    crate::server::blocking(move || goal_blocking(&state, &form)).await
}

fn goal_blocking(state: &AppState, form: &[(String, String)]) -> Response {
    let m: HashMap<String, String> = form.iter().cloned().collect();
    let cfg = state.config_read().clone();
    let goal = match goal_of(&cfg, &m) {
        Ok(g) => g,
        Err(e) => return e.into_response(),
    };
    let weight = field_in(&m, "accuracy_weight").map(parse_accuracy_weight);
    let weights = match weight.transpose() {
        Ok(w) => w,
        Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    let saved = goal.clone();
    let mut message = match save_config(state, "benchmark goal", move |c| {
        c.benchmark.set_goal(saved);
        c.benchmark.weights = weights.unwrap_or(c.benchmark.weights);
        Ok(())
    }) {
        Ok(msg) => msg,
        Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
    };
    // The config the save just published.
    let (_, cfg) = state.config.snapshot();
    if weights.is_some() {
        let req = RunRequest::defaults(&cfg.benchmark);
        message.push_str(&super::run::rescore_saved(state, &req).1);
    }
    let now = now_of(state, &cfg);
    let ranking = load(state, cfg, now)
        .ok()
        .map(|l| ranking_summary(&l.compare(&goal, None, None)));
    Json(serde_json::json!({
        "success": true,
        "message": message,
        "goal": compare::GoalView::of(&goal),
        "ranking": ranking,
    }))
    .into_response()
}

#[cfg(test)]
mod tests;
