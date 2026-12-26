//! What the Train form asks while it is filled in, nothing written: the classes of the ticked
//! folders (`GET /v1/train/dataset-classes`, [`dataset_classes`]) and what each run would train on
//! (`POST /v1/train/balance-preview`, [`balance_preview`]).

use super::super::fields::{allow_in, checked_datasets, data_fields, offered_datasets, rename_of};
use super::super::records;
use super::super::view::SCENE_CHOICES;
use crate::resources::catalog;
use crate::resources::export::train::TrainPaths;
use crate::server::answer::{body_bytes, json_fail};
use crate::server::form::{all, field, num};
use crate::server::{AppState, blocking};
use crate::training::job::TrainRequest;
use crate::training::preflight;
use crate::training::recipe::{self, Augment, TrainRecipe};
use crate::training::service::RunRecord;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

/// The class inventory of `datasets` (query values: offered folders as they are, others through
/// `allow`; see [`checked_datasets`]): every class with its boxes per scene
/// ([`crate::training::dataset::inventory()`]), the classes in list order (`classes.txt` of each
/// folder, then the rest), frames per scene, and one error per folder that could not be used.
pub(crate) fn dataset_inventory(
    datasets: &[&str],
    offered: &[PathBuf],
    data_path: &dyn Fn(&std::path::Path) -> PathBuf,
    allow: &dyn Fn(&str) -> Result<PathBuf, String>,
    rename: &BTreeMap<String, String>,
) -> serde_json::Value {
    use crate::training::dataset;
    let mut sources = Vec::new();
    let mut errors = Vec::new();
    for d in datasets {
        let p = PathBuf::from(d);
        let dir = if offered.contains(&p) {
            Ok(data_path(&p))
        } else {
            allow(d)
        };
        match dir.and_then(|dir| dataset::read_export(&dir).map_err(|e| format!("{e:#}"))) {
            Ok(s) => sources.push(s),
            Err(e) => errors.push(serde_json::json!({ "dataset": d, "message": e })),
        }
    }
    let classes = dataset::inventory(&sources, rename);
    // The merged names, as `plan` lists them: each class renamed, a dropped one skipped.
    let mut order: Vec<String> = Vec::new();
    for c in sources
        .iter()
        .flat_map(|s| s.classes.iter())
        .map(|c| rename.get(c).unwrap_or(c))
        .chain(classes.iter().map(|c| &c.name))
    {
        if !c.is_empty() && !order.contains(c) {
            order.push(c.clone());
        }
    }
    // The names as the exports have them, with their boxes: the page's "from" choices.
    let mut source_classes: Vec<(String, u64)> = Vec::new();
    for c in sources.iter().flat_map(|s| s.classes.iter()) {
        if !source_classes.iter().any(|(n, _)| n == c) {
            source_classes.push((c.clone(), 0));
        }
    }
    for b in sources
        .iter()
        .flat_map(|s| s.frames.iter())
        .flat_map(|f| f.boxes.iter())
    {
        match source_classes.iter_mut().find(|(n, _)| *n == b.class) {
            Some(e) => e.1 += 1,
            None => source_classes.push((b.class.clone(), 1)),
        }
    }
    let source_classes: Vec<serde_json::Value> = source_classes
        .into_iter()
        .map(|(name, boxes)| serde_json::json!({ "name": name, "boxes": boxes }))
        .collect();
    let mut frames = dataset::SceneCounts::default();
    for f in sources.iter().flat_map(|s| s.frames.iter()) {
        *frames.slot_mut(f.scene.as_deref()) += 1;
    }
    serde_json::json!({
        "success": true,
        "classes": classes,
        "order": order,
        "source_classes": source_classes,
        "frames": frames,
        "errors": errors,
    })
}

/// `GET /v1/train/dataset-classes?dataset=<path>&dataset=...`: the class picker's classes
/// with their box counts per scene ([`dataset_inventory`]). A folder that cannot be used is
/// listed in `errors` (200: the page asks while folders are ticked or typed). A browser request
/// marked `Sec-Fetch-Site: cross-site` is 403.
pub(in crate::server) async fn dataset_classes(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    axum::extract::Query(q): axum::extract::Query<Vec<(String, String)>>,
) -> Response {
    if crate::server::guard::fetch_site_cross(&headers) {
        return json_fail(
            StatusCode::FORBIDDEN,
            "Cross-site request refused: the class list answers this server's own pages only.",
        );
    }
    blocking(move || {
        let config = state.config_read().clone();
        let datasets = all(&q, "dataset");
        let rename = match rename_of(&q) {
            Ok(r) => r,
            Err(e) => return json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
        };
        Json(dataset_inventory(
            &datasets,
            &offered_datasets(&config),
            &|p| config.data_path(p),
            &allow_in(&config),
            &rename,
        ))
        .into_response()
    })
    .await
}

/// How long the form's preview waits for a first count of the folder under review.
const UNREVIEWED_WAIT: std::time::Duration = std::time::Duration::from_millis(200);

/// Frames of the folder under review not reviewed yet, for the pre-flight report: the Train strip's
/// count ([`crate::server::train::tally_of`], kept, walked on its own thread, so the form never waits
/// for a walk). Its `to_review` is [`crate::training::unreviewed_frames`] but for a frame whose
/// sidecar does not read: that walk reads no sidecar, so such a frame counts here. None = not known:
/// no such folder, or nothing counted yet.
pub(in crate::server::train::runs) fn unreviewed_now(
    config: &crate::config::Config,
) -> Option<u64> {
    let dir = config.collect.resolved_review_dir(&config.data_root());
    if !dir.is_dir() {
        return None;
    }
    crate::server::train::tally_of(&dir, UNREVIEWED_WAIT).map(|t| t.to_review)
}

/// The models the form ticks, a small one when none is yet: the disk estimate needs one.
fn preview_recipes(f: &[(String, String)]) -> anyhow::Result<Vec<TrainRecipe>> {
    let mut out = Vec::new();
    for m in all(f, "model") {
        if let Some((family, size)) = recipe::parse_label(m) {
            out.push(TrainRecipe::new(family, size)?);
        }
    }
    if out.is_empty() {
        out.push(TrainRecipe::new(catalog::TrainFamily::Yolo26, "n")?);
    }
    Ok(out)
}

/// The preview of a queue form ([`data_fields`]; models, `seeds` and `install_dir` only size the
/// disk estimate): one run per scene filter, each [`crate::training::preview_parts`] (the job's
/// sources and options, nothing written) as `{scene, title, report, warnings, classes,
/// train_frames, train_images, valid_frames, heldout_frames, dropped, preflight, error}` (`report`
/// null when balancing is off; `preflight`: [`preflight::Report`]; `error` set when that run cannot
/// be planned), `disk` `{lines, refusal}`, what every ticked run needs together, `memory`
/// `{refusal, override_label}` when the memory commit check would refuse a run started now (null
/// otherwise; [`preflight::memory`]), and `workers`: per ticked model the data loader workers it
/// would get now ([`preflight::workers_line`], learned from `past`, the queue's records). The
/// folders are checked like the queue's ([`checked_datasets`]); a bad field or folder is an error
/// naming it.
pub(crate) fn balance_preview_json(
    f: &[(String, String)],
    config: &crate::config::Config,
    past: &[RunRecord],
) -> anyhow::Result<serde_json::Value> {
    let data = data_fields(f, &config.training)?;
    let datasets = checked_datasets(f, &offered_datasets(config), &allow_in(config))?;
    if datasets.is_empty() && config.training.datasets.is_empty() {
        anyhow::bail!("no dataset: tick a review export folder or type one under Another folder");
    }
    // The plan depends on the data fields only, the disk estimate on the models too.
    let recipes = preview_recipes(f)?;
    let recipe = recipes
        .first()
        .cloned()
        .unwrap_or(TrainRecipe::new(catalog::TrainFamily::Yolo26, "n")?);
    let seeds = num::<usize>(f, "seeds", "seeds")?.unwrap_or(1).clamp(1, 3);
    let run_dir = crate::training::training_dir(config).join("preview");
    let models_dir = match field(f, "install_dir") {
        Some(d) => config.data_path(std::path::Path::new(d)),
        None => TrainPaths::for_config(config).export.models,
    };
    let unreviewed = unreviewed_now(config);
    // Free GPU memory against each ticked model, as the job checks it at its start.
    let accelerator = crate::training::capability_now().accelerator;
    let gpu: Vec<String> = accelerator
        .as_ref()
        .map(|a| {
            recipes
                .iter()
                .filter_map(|r| preflight::gpu_warning(r, a))
                .collect()
        })
        .unwrap_or_default();
    let workers = accelerator
        .as_ref()
        .map(|a| worker_lines(f, config, a, past))
        .unwrap_or_default();
    let mut needs: Vec<preflight::VolumeNeed> = Vec::new();
    let runs: Vec<serde_json::Value> = data
        .scenes
        .iter()
        .map(|&scene| {
            let title = SCENE_CHOICES
                .iter()
                .find(|(s, _, _)| *s == scene)
                .map_or_else(
                    || scene.describe().to_string(),
                    |(_, t, _)| (*t).to_string(),
                );
            let request = TrainRequest {
                recipe: recipe.clone(),
                datasets: datasets.clone(),
                include_public: data.include_public,
                scene,
                classes: (!data.classes.is_empty()).then(|| data.classes.clone()),
                rename: data.rename.clone(),
                benchmark_sets: Vec::new(),
                benchmark_devices: Vec::new(),
                allow_large: false,
                install_dir: None,
                gpu: None,
                excluded: data.excluded,
                balance: data.balance.clone(),
                compare_group: None,
                train_seed: None,
                ignore_memory_check: false,
            };
            match crate::training::preview_parts(config, &request) {
                Ok(parts) => {
                    let p = &parts.plan;
                    for r in &recipes {
                        for _ in 0..seeds {
                            if let Ok(n) = preflight::run_needs(
                                p,
                                &parts.sources,
                                r,
                                &run_dir,
                                &models_dir,
                            ) {
                                needs.extend(n);
                            }
                        }
                    }
                    serde_json::json!({
                        "scene": scene.as_str(),
                        "title": title,
                        "report": p.balance,
                        "warnings": p.warnings.iter().chain(&gpu).collect::<Vec<_>>(),
                        "classes": p.classes,
                        "train_frames": p.train.len(),
                        "train_images": p.train.iter().map(|(_, n)| *n as usize).sum::<usize>(),
                        "valid_frames": p.valid.len(),
                        "heldout_frames": p.heldout.len(),
                        "dropped": p.stats.balance_dropped,
                        "preflight": preflight::report(p, &parts.sources, &parts.options, unreviewed),
                        "error": null,
                    })
                }
                Err(e) => serde_json::json!({
                    "scene": scene.as_str(),
                    "title": title,
                    "report": null,
                    "warnings": [],
                    "error": format!("{e:#}"),
                }),
            }
        })
        .collect();
    let lane = crate::training::capability_now()
        .accelerator
        .as_ref()
        .map(crate::training::Accelerator::lane);
    needs.extend(crate::training::tools_needs(config, &recipes, lane));
    let volumes: Vec<(
        preflight::VolumeNeed,
        Option<crate::training::import::disk::Space>,
    )> = preflight::combine(needs)
        .into_iter()
        .map(|n| {
            let s = crate::training::import::disk::space(&n.dir);
            (n, s)
        })
        .collect();
    // The memory commit check each run meets at its start (Windows), with the checkbox's words.
    let memory = preflight::memory(
        &recipes,
        config.training.workers.map_or(
            crate::training::job::Workers::Auto,
            crate::training::job::Workers::Fixed,
        ),
        crate::training::commit::now().as_ref(),
    );
    Ok(serde_json::json!({
        "success": true,
        "balance": data.balance,
        "runs": runs,
        "memory": memory,
        "disk": {
            "lines": volumes.iter().map(|(n, s)| preflight::disk_line(n, *s)).collect::<Vec<_>>(),
            "refusal": preflight::refusal(&volumes),
        },
        "workers": workers,
    }))
}

/// One [`preflight::workers_line`] per model the form ticks (none ticked: none), each recipe built
/// like the queue builds it ([`recipe::build_recipe`]: the typed batch and input size, else the
/// GPU's suggestion), prefixed with the model when there are several. A model whose recipe does
/// not build gets no line (the queue names the error).
fn worker_lines(
    f: &[(String, String)],
    config: &crate::config::Config,
    accel: &crate::training::Accelerator,
    past: &[RunRecord],
) -> Vec<String> {
    let models = all(f, "model");
    if models.is_empty() {
        return Vec::new();
    }
    let typed = recipe::RecipeInputs {
        epochs: None,
        patience: None,
        imgsz: num(f, "imgsz", "input size").ok().flatten(),
        batch: num(f, "batch", "batch").ok().flatten(),
        lr: None,
        lr_schedule: None,
        lr_min_factor: None,
        select_metric: None,
        augment: Augment::default(),
        multi_scale: recipe::MultiScale::Auto,
    };
    let cap = crate::training::capability_with_runs(past);
    let several = models.len() > 1;
    models
        .iter()
        .filter_map(|m| {
            let (family, size) = recipe::parse_label(m)?;
            let r = recipe::build_recipe(family, size, &typed, &config.training, &cap).ok()?;
            let line = preflight::workers_line(&r, accel, config.training.workers, past);
            Some(if several {
                format!("{}: {line}", r.label())
            } else {
                line
            })
        })
        .collect()
}

/// `POST /v1/train/balance-preview` with the queue form's fields (urlencoded): what
/// balancing would do to each run's training frames ([`balance_preview_json`]). 400 with
/// `{success: false, message}` for a bad field or folder, 413 over
/// [`crate::server::train::runs::BALANCE_PREVIEW_LIMIT`]; a
/// browser request marked `Sec-Fetch-Site: cross-site` is 403.
pub(in crate::server) async fn balance_preview(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    body: Result<axum::body::Bytes, axum::extract::rejection::BytesRejection>,
) -> Response {
    if crate::server::guard::fetch_site_cross(&headers) {
        return json_fail(
            StatusCode::FORBIDDEN,
            "Cross-site request refused: the balance preview answers this server's own pages \
             only.",
        );
    }
    let body = match body_bytes(body) {
        Ok(b) => b,
        Err((status, message)) => return json_fail(status, message),
    };
    blocking(move || {
        let f = crate::server::form::parse(&body);
        let config = state.config_read().clone();
        let past = records(&state);
        match balance_preview_json(&f, &config, &past) {
            Ok(v) => Json(v).into_response(),
            Err(e) => json_fail(StatusCode::BAD_REQUEST, format!("{e:#}")),
        }
    })
    .await
}
