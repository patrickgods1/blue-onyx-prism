//! The Storage card's numbers (Config page, Resources tab): what is safe to clear and what is
//! the user's data, each with its size.
//!
//! - Safe to clear: each cache folder ([`super::caches`]; an OpenVINO or TensorRT one lists its
//!   compiled models as parts, [`caches::compiled_entries`], superseded ones named), the uv
//!   package cache a failed setup left (`tools/uv-cache`), leftover staging folders (training
//!   runs' in the models folder and in every install folder a run record names, the scratch
//!   folders of review exports that crashed, and model exports' staging and work folders,
//!   [`export_leftovers`]), the work folders of crashed jobs, old log files. Each has a Clear
//!   ([`super::sweep::clear()`]).
//! - Your data: the dataset and review folders, each review export (with Remove), unfinished
//!   review exports no sweep removes (no busy marker: an older version's, or a finished export
//!   whose final move failed), training runs, the checkpoints failed runs keep for a retry, run
//!   folders no record names, models, work folders kept on purpose, the model export toolchain
//!   and the training environment under `tools/` (their Remove is on the Resources card and the
//!   Train tab), and ONNX Runtime installs this config does not load (another build's folder,
//!   `cuda-libs` beside a build other than CUDA, the old flat layout; the user may switch back,
//!   so they are never superseded). Sizes only: nothing here is deleted automatically, and only
//!   exports have a Remove on this card.
//!
//! Parts (`Item::parts`) are listed under their row and already counted in its size; so are
//! the checkpoints row (in Training runs) and a row whose folders lie inside another row's (noted
//! "included in ..."). The one rule for what counts where, files with a name in several rows
//! included, is [`count`]'s: `data_bytes` counts each byte once, the dataset's row holds an exported
//! image, the export's row says what removing it frees. A dataset, review, training or models folder
//! that is not available (its drive is gone) has no size ([`Item::bytes`] is None), and is in no total.
//!
//! A safe row's size is what clearing it frees ([`crate::training::retry::disk_use`]), and is in no
//! data row. Measuring walks every file, so [`measure`] runs off the request thread and its result is
//! kept for [`FRESH`].

use super::sweep::{self, Settings};
use super::{caches, size_of};
use crate::collect::config::{Absent, CollectSettings, folder_problem};
use crate::collect::labels::export::export_when;
use crate::resources::catalog::format_size;
use crate::sync::LockExt;
use crate::training::service::{self, RunRecord};
use count::{Disk, Kind, Used};
use serde::Serialize;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

mod count;

/// How long a measurement is served before it is taken again.
pub const FRESH: Duration = Duration::from_secs(60);

/// One row of the card.
#[derive(Debug, Clone, Serialize)]
pub struct Item {
    /// What Clear / Remove name (`cache:coreml`, `staging`, `work`, `logs`, `export:<name>`), or
    /// a plain key for rows without an action.
    pub id: String,
    pub title: String,
    pub path: String,
    /// None: not known, the folder is not available.
    pub bytes: Option<u64>,
    pub size: String,
    pub note: String,
    /// `clear`, `remove` or None.
    pub action: Option<&'static str>,
    /// What the row holds, listed under it (report only, already counted in [`Item::bytes`]): a
    /// cache folder's compiled models, a tools row's folders, the run folders no record names.
    pub parts: Vec<Part>,
    /// A "your data" row the service builds or downloads again when it needs it (the export
    /// toolchain, the training environment, runtimes this config does not load:
    /// [`rebuilt_item`]); counted in [`Report::rebuilt_bytes`]. Never in the JSON when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub rebuilt: bool,
    /// The folders a "your data" row counts that are there, as [`count::real`] writes them
    /// ([`note_nested`]). One that is gone holds nothing, and could not be compared with the others:
    /// its path cannot be resolved.
    #[serde(skip)]
    dirs: Vec<PathBuf>,
}

/// A "your data" row of what is rebuilt or downloaded again when needed ([`Item::rebuilt`]), with
/// what `dirs` hold.
fn rebuilt_item(
    disk: &mut Disk,
    (id, title): (String, String),
    path: &Path,
    dirs: &[PathBuf],
) -> (Item, Used) {
    let used = disk.read(dirs, Kind::Rebuilt);
    let mut item = Item::new(id, title, path, used.held).dirs(dirs);
    item.rebuilt = true;
    (item, used)
}

/// One entry listed under a row ([`Item::parts`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Part {
    pub title: String,
    pub path: String,
    pub bytes: u64,
    pub size: String,
    pub note: String,
}

/// A path as the card writes it: without Windows' verbatim prefix (`\\?\`, which
/// `canonicalize` adds) and, on Windows, with backslashes only (a configured `D:/data` joined
/// with `cache` would read `D:/data\cache`).
fn path_text(p: &Path) -> String {
    let s = crate::config::strip_verbatim(&p.display().to_string());
    if cfg!(windows) {
        s.replace('/', "\\")
    } else {
        s
    }
}

impl Part {
    fn new(title: impl Into<String>, path: &Path, bytes: u64) -> Self {
        Self {
            title: title.into(),
            path: path_text(path),
            bytes,
            size: format_size(bytes),
            note: String::new(),
        }
    }
}

impl Item {
    fn new(id: impl Into<String>, title: impl Into<String>, path: &Path, bytes: u64) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            path: path_text(path),
            bytes: Some(bytes),
            size: format_size(bytes),
            note: String::new(),
            action: None,
            parts: Vec::new(),
            rebuilt: false,
            dirs: Vec::new(),
        }
    }

    /// A row whose folder is not available, with why.
    fn unknown(id: &str, title: &str, path: &Path, why: &str) -> Self {
        Self {
            bytes: None,
            size: "unknown".into(),
            note: format!("{why} Its size is not in the total."),
            ..Self::new(id, title, path, 0)
        }
    }

    fn dirs(mut self, dirs: &[PathBuf]) -> Self {
        self.dirs = dirs
            .iter()
            .filter(|d| d.exists())
            .map(|d| count::real(d))
            .collect();
        self
    }

    fn note(mut self, n: impl Into<String>) -> Self {
        self.note = n.into();
        self
    }

    fn action(mut self, a: &'static str) -> Self {
        self.action = Some(a);
        self
    }

    fn parts(mut self, p: Vec<Part>) -> Self {
        self.parts = p;
        self
    }
}

/// The card.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub safe: Vec<Item>,
    pub data: Vec<Item>,
    pub safe_bytes: u64,
    /// Every byte of the "your data" rows once ([`count`]), the rebuilt ones included. Not their
    /// sum: a file with a name in two rows can be in both or, freed by neither alone, in none.
    pub data_bytes: u64,
    /// Of [`Self::data_bytes`], the rows rebuilt or downloaded again when needed
    /// ([`Item::rebuilt`]): the card's total says the rest is data and this much is not.
    pub rebuilt_bytes: u64,
    /// Free space under the data root.
    pub free_bytes: Option<u64>,
    /// Unix seconds of the measurement.
    pub measured_at: u64,
    /// Seconds the measurement took.
    pub seconds: f64,
}

/// "today", "yesterday", "12 days ago".
fn days_ago(secs: u64, now: SystemTime) -> String {
    let at = UNIX_EPOCH + Duration::from_secs(secs);
    let days = now.duration_since(at).unwrap_or_default().as_secs() / 86_400;
    match days {
        0 => "today".into(),
        1 => "yesterday".into(),
        d => format!("{d} days ago"),
    }
}

/// A cache folder's title: `openvino-gpu-f16` -> "OpenVINO cache (GPU, f16)".
pub fn cache_title(name: &str) -> String {
    match name {
        "coreml" => "CoreML cache (compiled models and graph rewrites)".into(),
        "tensorrt" => "TensorRT engine cache".into(),
        n => match n.strip_prefix("openvino-").and_then(|r| r.split_once('-')) {
            Some((dev, prec)) => format!("OpenVINO cache ({}, {prec})", dev.to_uppercase()),
            None => "OpenVINO cache".into(),
        },
    }
}

/// What a row made from the dataset shares with others ([`Used`]), for its note; empty when nothing.
fn shared_note(u: &Used) -> String {
    let mut out = String::new();
    if u.in_dataset > 0 {
        out.push_str(&format!(
            "; {} more is images it shares with the dataset (hard links), counted there",
            format_size(u.in_dataset)
        ));
    }
    if u.elsewhere > 0 {
        out.push_str(&format!(
            "; {} more also has a name in another export, run or folder (hard links): the total \
             counts it once, and it is freed with the last of them",
            format_size(u.elsewhere)
        ));
    }
    out
}

/// Training run folders and failed runs' checkpoints, from the run records.
fn run_items(runs: &[RunRecord], disk: &mut Disk, out: &mut Vec<Item>, training_dir: &Path) {
    let ended: Vec<&RunRecord> = runs.iter().filter(|r| !r.state.is_busy()).collect();
    let dirs: Vec<PathBuf> = ended.iter().map(|r| r.run_dir.clone()).collect();
    let used = disk.read(&dirs, Kind::Data);
    let counted = used.dirs.iter().filter(|d| d.held > 0).count();
    out.push(
        Item::new("runs", "Training runs", training_dir, used.freed)
            .note(format!(
                "{counted} finished run folder(s) (datasets, logs, checkpoints); remove a run on \
                 the Train area's Trained models tab{}",
                shared_note(&used)
            ))
            .dirs(&dirs),
    );
    let failed: Vec<u64> = ended
        .iter()
        .filter(|r| r.state == crate::training::service::RunState::Failed)
        .map(|r| crate::training::retry::disk_use(&crate::training::retry::work_dir(&r.run_dir)))
        .filter(|w| *w > 0)
        .collect();
    if !failed.is_empty() {
        out.push(
            Item::new(
                "checkpoints",
                "Checkpoints of failed runs",
                training_dir,
                failed.iter().sum(),
            )
            .note(format!(
                "{} failed run(s) keep their work folder so Retry export can make the model \
                 without training again; never deleted automatically (included in Training runs)",
                failed.len()
            )),
        );
    }
}

/// Every review export under `<training dir>/exports`: folders with `classes.txt` or `data.yaml`.
pub fn exports(training_dir: &Path) -> Vec<PathBuf> {
    let root = training_dir.join("exports");
    let Ok(rd) = std::fs::read_dir(&root) else {
        return Vec::new();
    };
    let mut v: Vec<PathBuf> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .map(|e| e.path())
        .filter(|p| p.join("classes.txt").is_file() || p.join("data.yaml").is_file())
        .collect();
    v.sort();
    v
}

/// The "Leftover staging" row (Clear `staging`): training runs' staging folders, the scratch
/// folders of review exports that crashed, and model exports' leftovers ([`export_leftovers`]).
/// None when there is none of them.
fn staging_item(
    staging: &[PathBuf],
    crashed_exports: &[sweep::ExportScratch],
    model_exports: &[PathBuf],
    models: &Path,
    training: &Path,
) -> Option<Item> {
    if staging.is_empty() && crashed_exports.is_empty() && model_exports.is_empty() {
        return None;
    }
    let bytes: u64 = staging
        .iter()
        .chain(model_exports)
        .map(|p| size_of(p))
        .chain(crashed_exports.iter().map(|x| size_of(&x.path)))
        .sum();
    let mut notes = Vec::new();
    if !staging.is_empty() {
        let elsewhere: Vec<String> = staging
            .iter()
            .filter(|p| p.parent() != Some(models))
            .map(|p| path_text(p))
            .collect();
        let mut n = format!(
            "{} folder(s) of training runs that stopped before installing their model",
            staging.len()
        );
        if !elsewhere.is_empty() {
            n.push_str(&format!(
                " (outside the models folder: {})",
                elsewhere.join(", ")
            ));
        }
        notes.push(n);
    }
    if !crashed_exports.is_empty() {
        notes.push(format!(
            "{} unfinished review export(s) a crash or stop cut off: {}",
            crashed_exports.len(),
            crashed_exports
                .iter()
                .take(5)
                .map(|x| path_text(&x.path))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !model_exports.is_empty() {
        notes.push(format!(
            "{} staging or work folder(s) of model exports a crash or kill interrupted: {}",
            model_exports.len(),
            model_exports
                .iter()
                .take(5)
                .map(|p| path_text(p))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let kinds = [
        !staging.is_empty(),
        !crashed_exports.is_empty(),
        !model_exports.is_empty(),
    ];
    let (title, path) = match kinds {
        [true, false, false] => ("Leftover training staging", models),
        [false, true, false] => ("Unfinished review exports", training),
        [false, false, true] => (
            "Leftover model export folders",
            // The models folder for a staging folder, else `tools/export-work`.
            model_exports
                .iter()
                .find(|p| p.parent() == Some(models))
                .or(model_exports.first())
                .and_then(|p| p.parent())
                .unwrap_or(models),
        ),
        [_, false, _] => ("Leftover staging (training runs, model exports)", models),
        [false, _, _] => ("Leftover staging (review exports, model exports)", training),
        [_, _, false] => ("Leftover staging (training runs, review exports)", training),
        _ => (
            "Leftover staging (training runs, review exports, model exports)",
            training,
        ),
    };
    Some(
        Item::new("staging", title, path, bytes)
            .note(notes.join("; "))
            .action("clear"),
    )
}

/// The report-only row of review exports' scratch folders no sweep removes (no busy marker: an
/// older version's, or a complete export whose final move failed), except those inside a folder
/// `listed` as an export (counted in its row). None when there are none.
fn unfinished_item(
    unfinished: &[sweep::ExportScratch],
    listed: &[PathBuf],
    disk: &mut Disk,
    training: &Path,
) -> Option<Item> {
    let shown: Vec<PathBuf> = unfinished
        .iter()
        .map(|x| x.path.clone())
        .filter(|p| !listed.iter().any(|e| p.parent() == Some(e.as_path())))
        .collect();
    if shown.is_empty() {
        return None;
    }
    let used = disk.read(&shown, Kind::Data);
    Some(
        Item::new(
            "unfinished-exports",
            "Unfinished review exports (kept)",
            training,
            used.freed,
        )
        .dirs(&shown)
        .note(format!(
            "{} hidden folder(s) of exports that never got into place: left by an older version, \
             or complete but not moved (the export said where); never deleted automatically. Move \
             one into place or delete it by hand: their frames are hard links to the dataset's, so \
             they keep the bytes of frames the dataset has since deleted. {}{}",
            shown.len(),
            shown
                .iter()
                .take(5)
                .map(|p| path_text(p))
                .collect::<Vec<_>>()
                .join(", "),
            shared_note(&used)
        )),
    )
}

/// Whether the cache folder `name` holds per-model compiled entries
/// ([`caches::compiled_entries`]): the OpenVINO and TensorRT caches.
fn has_compiled_entries(name: &str) -> bool {
    name.starts_with("openvino-") || name == "tensorrt"
}

/// The parts of an OpenVINO or TensorRT cache row: one per compiled model, superseded ones
/// first (the next sweep removes them), then by size.
fn compiled_parts(entries: &[caches::CompiledUse]) -> Vec<Part> {
    let mut sorted: Vec<&caches::CompiledUse> = entries.iter().collect();
    sorted.sort_by(|a, b| {
        b.superseded
            .cmp(&a.superseded)
            .then(b.bytes.cmp(&a.bytes))
            .then_with(|| a.path.cmp(&b.path))
    });
    sorted
        .into_iter()
        .map(|e| {
            let title = e.model.as_deref().and_then(Path::file_name).map_or_else(
                || "compiled model (its model file is not recorded)".to_string(),
                |n| n.to_string_lossy().into_owned(),
            );
            let mut part = Part::new(title, &e.path, e.bytes);
            part.note = if e.superseded {
                "superseded: its model file is gone or was compiled again; the next sweep \
                 removes it"
                    .into()
            } else {
                e.model
                    .as_ref()
                    .map(|m| format!("compiled from {}", path_text(m)))
                    .unwrap_or_default()
            };
            part
        })
        .collect()
}

/// "; 2 superseded compiled model(s) (1.2 GB) go at the next sweep", or nothing.
fn superseded_note(entries: &[caches::CompiledUse]) -> String {
    let gone: Vec<&caches::CompiledUse> = entries.iter().filter(|e| e.superseded).collect();
    if gone.is_empty() {
        return String::new();
    }
    format!(
        "; {} superseded compiled model(s) ({}) go at the next sweep",
        gone.len(),
        format_size(gone.iter().map(|e| e.bytes).sum())
    )
}

/// `.<stem>.export-staging` (non-empty stem): a model export's staging folder in the models
/// folder (the shape [`crate::resources::export::sweep_leftovers`] matches).
fn is_export_staging(name: &str) -> bool {
    crate::resources::export::export_staging_stem(name).is_some()
}

/// What Clear `staging` (and the daily sweep) removes of model exports
/// ([`crate::resources::export::sweep_leftovers`]): the staging folders of `models` whose export
/// crashed (busy marker unlocked), or that have no marker while the export lock is free, and
/// the folders of `tools/export-work` while the export lock is free. Looked at without waiting:
/// the export lock is looked at once, only when something needs it.
pub(super) fn export_leftovers(paths: &crate::resources::export::Paths) -> Vec<PathBuf> {
    let dirs_in = |dir: &Path, keep: &dyn Fn(&str) -> bool| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
            .filter(|e| e.file_name().to_str().is_some_and(keep))
            .map(|e| e.path())
            .collect();
        v.sort();
        v
    };
    let mut out = Vec::new();
    let mut unmarked = Vec::new();
    for p in dirs_in(&paths.models, &is_export_staging) {
        match super::busy::probe(&p) {
            super::busy::State::Live => {}
            super::busy::State::Ended => unmarked.push(p),
            // The claim is dropped unfinished: the marker stays for the sweep.
            super::busy::State::Crashed(_) => out.push(p),
        }
    }
    let work = dirs_in(&paths.work, &|_| true);
    if (!unmarked.is_empty() || !work.is_empty())
        && paths.tools.is_dir()
        && matches!(
            crate::resources::export::lock_held_now(&paths.lock_file()),
            Ok(false)
        )
    {
        out.extend(unmarked);
        out.extend(work);
    }
    out
}

/// The "your data" rows of `tools/`: the model export toolchain and the training environment,
/// with their folders as parts. Their Remove is elsewhere (the Resources card's model exports,
/// the Train tab); the uv cache is a "safe to clear" row of its own and the export work folders
/// are counted with the leftover staging.
fn tools_items(config: &crate::config::Config, disk: &mut Disk, out: &mut Vec<Item>) {
    let train = crate::resources::export::train::TrainPaths::for_config(config);
    let e = crate::resources::export::Paths::for_config(config);
    let mut export_parts: Vec<(&str, PathBuf)> = vec![
        ("uv", e.uv_dir.clone()),
        ("Python", e.python_installs.clone()),
        ("Export environment (Python packages)", e.env.clone()),
        (
            "Export weights (also the YOLO training bases)",
            e.weights.clone(),
        ),
        ("Export settings and caches", e.yolo_config.clone()),
        ("DEIMv2 source", e.deimv2_src.clone()),
        ("Visual C++ runtime", e.vc_runtime.clone()),
    ];
    export_parts.extend(
        e.legacy_dirs()
            .into_iter()
            .map(|p| ("Files of an earlier YOLO26 export", p)),
    );
    let train_parts: Vec<(&str, PathBuf)> = vec![
        (
            "Training environment (Python packages)",
            train.export.env.clone(),
        ),
        (
            "Base weights and auto-label checkpoints",
            train.weights.clone(),
        ),
        ("Training settings and caches", train.config.clone()),
        ("Training scripts", train.scripts.clone()),
    ];
    let mut row = |id: &str, title: &str, parts: Vec<(&str, PathBuf)>, note: &str| {
        let (titles, dirs): (Vec<&str>, Vec<PathBuf>) = parts
            .into_iter()
            .filter(|(_, p)| std::fs::symlink_metadata(p).is_ok())
            .unzip();
        if dirs.is_empty() {
            return None;
        }
        let (item, used) = rebuilt_item(disk, (id.into(), title.into()), &e.tools, &dirs);
        let parts = titles
            .into_iter()
            .zip(&dirs)
            .zip(&used.dirs)
            .map(|((t, p), bytes)| Part::new(t, p, bytes.held))
            .collect();
        Some(item.note(note).parts(parts))
    };
    out.extend(row(
        "tools-export",
        "Model export toolchain",
        export_parts,
        "downloaded again when an export needs it; Remove export toolchain on the Resources \
         card (model exports group) deletes it, refused while an export, a training setup or a \
         training runs; the training environment then rebuilds on its next use",
    ));
    out.extend(row(
        "tools-train",
        "Training environment",
        train_parts,
        "built again when a training or an auto-label needs it; Remove training environment on \
         the Train area's Train tab deletes it (the auto-label checkpoints too), refused while a \
         job runs",
    ));
}

/// The report-only row of folders under `training` with a run's files that no record of `runs`
/// names ([`service::unlisted_runs`], also listed by `train list`). It says that they can go only when
/// every record of `runs.json` is known.
fn unlisted_runs_item(training: &Path, runs: &[RunRecord], disk: &mut Disk) -> Option<Item> {
    let known = crate::training::task::read_known(&training.join(service::RUNS_FILE));
    let service::Unlisted { dirs, unknown } = service::unlisted_runs(training, runs, &known);
    if dirs.is_empty() {
        return None;
    }
    let used = disk.read(&dirs, Kind::Data);
    let parts: Vec<Part> = dirs
        .iter()
        .zip(&used.dirs)
        .map(|(d, bytes)| {
            let name = d
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            Part::new(name, d, bytes.freed)
        })
        .collect();
    let (title, what) = match unknown {
        Some(why) => (
            "Run folders without a known record",
            format!(
                "that the Train area does not show: {why}. Nothing deletes them. Keep them until that \
                 is solved, they may be finished runs, with their checkpoints"
            ),
        ),
        None => (
            "Run folders no record names",
            "with no record in runs.json: a finished run whose record was not saved, a run you \
             removed from the list, or one an earlier version lost. Look at the Jobs tab first. \
             Nothing deletes them: delete by hand only what you do not need"
                .to_string(),
        ),
    };
    Some(
        Item::new("unlisted-runs", title, training, used.freed)
            .note(format!(
                "{} folder(s) with a run's log or history {what} (`blue-onyx-prism train list` lists \
                 them too){}",
                dirs.len(),
                shared_note(&used)
            ))
            .parts(parts)
            .dirs(&dirs),
    )
}

/// Notes on each row whose folders all lie inside another row's that they are "included in" it. Of
/// two rows of one folder the later one is the inner.
fn note_nested(rows: &mut [Item]) {
    let inside = |inner: (usize, &Item), outer: (usize, &Item)| {
        inner.0 != outer.0
            && !inner.1.dirs.is_empty()
            && inner.1.dirs.iter().all(|d| {
                outer
                    .1
                    .dirs
                    .iter()
                    .any(|o| d.starts_with(o) && (d != o || outer.0 < inner.0))
            })
    };
    let notes: Vec<Option<String>> = rows
        .iter()
        .enumerate()
        .map(|row| {
            let outer = rows.iter().enumerate().find(|o| inside(row, *o))?.1;
            Some(format!("included in {}", outer.title))
        })
        .collect();
    for (row, note) in rows.iter_mut().zip(notes) {
        let Some(note) = note else { continue };
        if row.note.is_empty() {
            row.note = note;
        } else {
            row.note = format!("{note}; {}", row.note);
        }
    }
}

/// Whether `a` and `b` name the same folder (as written, or once resolved).
fn same_dir(a: &Path, b: &Path) -> bool {
    a == b
        || a.canonicalize()
            .ok()
            .zip(b.canonicalize().ok())
            .is_some_and(|(x, y)| x == y)
}

/// The report-only rows of ONNX Runtime installs under `ort_root` that this config does not load
/// (`library`: what the lookup finds, [`crate::backend::libs::find_onnxruntime_with`]): a flavor
/// folder other than the loaded one, `cuda-libs` while a build other than CUDA loads, and the
/// files of the old flat layout. Never deleted automatically (the user may switch back); the
/// flavors and `cuda-libs` have a Remove on the Resources card.
fn runtime_items(ort_root: &Path, library: Option<&Path>, disk: &mut Disk) -> Vec<Item> {
    use crate::backend::libs;
    let in_use = library.and_then(Path::parent);
    let loads = in_use.map_or_else(
        || "no ONNX Runtime library is found to load".to_string(),
        |d| format!("it loads the one in {}", path_text(d)),
    );
    let remove = "kept so switching back needs no download; Remove it on the Resources card \
                  (runtimes), refused while a running process has it loaded";
    let mut held = |id: String, title: String, at: &Path, dirs: &[PathBuf]| {
        rebuilt_item(disk, (id, title), at, dirs).0
    };
    let mut out = Vec::new();
    for flavor in libs::ORT_FLAVOR_DIRS {
        let dir = ort_root.join(flavor);
        if !dir.is_dir() || in_use.is_some_and(|u| same_dir(u, &dir)) {
            continue;
        }
        out.push(
            held(
                format!("runtime:onnxruntime-{flavor}"),
                format!("ONNX Runtime ({flavor} build), not loaded by this config"),
                &dir,
                std::slice::from_ref(&dir),
            )
            .note(format!("{loads}; {remove}")),
        );
    }
    // The CUDA libraries serve only the CUDA build: unused while a build known to be another
    // loads (one of our other flavor folders, or a folder whose flavor.txt names another).
    let cuda_libs = ort_root.join(libs::CUDA_LIBS_DIR_NAME);
    let other_build = in_use.is_some_and(|u| {
        libs::ORT_FLAVOR_DIRS
            .iter()
            .filter(|f| **f != "cuda")
            .any(|f| same_dir(u, &ort_root.join(f)))
            || libs::read_ort_flavor(u).is_some_and(|f| f != "cuda")
    });
    if cuda_libs.is_dir() && other_build {
        out.push(
            held(
                "runtime:cuda-libs".into(),
                "NVIDIA CUDA libraries, not used by this config".into(),
                &cuda_libs,
                std::slice::from_ref(&cuda_libs),
            )
            .note(format!(
                "only the CUDA build of ONNX Runtime uses them, and {loads}; {remove}"
            )),
        );
    }
    // The flat layout of versions before the flavor folders: the libraries in the root itself.
    let flat: Vec<PathBuf> = std::fs::read_dir(ort_root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| crate::resources::extract::is_ort_file(n, cfg!(windows)))
        })
        .map(|e| e.path())
        .collect();
    let flat_lib = libs::find_ort_library_in(ort_root).is_some();
    if flat_lib && !in_use.is_some_and(|u| same_dir(u, ort_root)) {
        let mut names: Vec<String> = flat
            .iter()
            .filter_map(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
            .collect();
        names.sort();
        out.push(
            held(
                "runtime:onnxruntime-flat".into(),
                "ONNX Runtime files of the old flat layout, not loaded by this config".into(),
                ort_root,
                &flat,
            )
            .note(format!(
                "left by a version before the per-build folders; {loads}. No Remove: delete \
                 these files in that folder by hand (never its subfolders): {}",
                names.join(", ")
            )),
        );
    }
    out
}

/// The rows of the dataset folder and of the folder under review ([`Settings::dataset_dirs`]). One
/// that is not available ([`folder_problem`]) is not measured: 0 B would say
/// that the frames are gone.
fn dataset_items(s: &Settings, disk: &mut Disk) -> Vec<Item> {
    let config = s.config();
    let mut out = Vec::new();
    for (i, dir) in s.dataset_dirs().iter().enumerate() {
        let (id, title, problem) = if i == 0 {
            (
                "dataset",
                "Dataset folder (frames, their details files, labels, indexes, review files)",
                CollectSettings::for_config(config).folder_problem(),
            )
        } else {
            (
                "review-folder",
                "Folder under review",
                config.collect.review_folder_problem(dir),
            )
        };
        out.push(match problem {
            Some(why) => Item::unknown(id, title, dir, &why),
            None => {
                let dirs = std::slice::from_ref(dir);
                Item::new(id, title, dir, disk.read(dirs, Kind::Dataset).held).dirs(dirs)
            }
        });
    }
    out
}

/// [`folder_problem`] of the models folder `dir`: in the data folder it is not made yet
/// when it is not there; anywhere else it may be on a drive that is gone. How the setting is written
/// does not tell: the Config page saves a full path for a folder in the data folder too.
fn chosen_folder_problem(config: &crate::config::Config, what: &str, dir: &Path) -> Option<String> {
    let in_root = config.relative_to_data_root(dir);
    let leads_out = in_root.components().any(|c| c == Component::ParentDir);
    let absent = if in_root.is_absolute() || leads_out {
        Absent::MakeInParent
    } else {
        Absent::Make
    };
    folder_problem(what, dir, absent)
}

/// Measure the card for `s`, with the training runs `runs` (their folders are skipped while
/// busy).
pub fn measure(s: &Settings, runs: &[RunRecord]) -> Report {
    let started = Instant::now();
    let now = SystemTime::now();
    let mut safe = Vec::new();
    // The folders of the safe rows, in no data row ([`Disk::without`]).
    let mut safe_dirs: Vec<PathBuf> = Vec::new();
    if let Some(root) = s.cache_root() {
        for c in caches::infos(&root) {
            safe_dirs.push(c.path.clone());
            let mut note = match c.last_used {
                Some(t) => format!("last used {}", days_ago(t, now)),
                None => "not used since this version started recording".into(),
            };
            if c.in_use {
                note.push_str("; in use: loaded models keep running, the next load compiles again");
            } else {
                note.push_str(&format!(
                    "; deleted automatically after {} days unused",
                    caches::UNUSED_DAYS
                ));
            }
            let entries = if has_compiled_entries(&c.name) {
                caches::compiled_entries(&c.path)
            } else {
                Vec::new()
            };
            note.push_str(&superseded_note(&entries));
            safe.push(
                Item::new(
                    format!("cache:{}", c.name),
                    cache_title(&c.name),
                    &c.path,
                    c.bytes,
                )
                .note(note)
                .action("clear")
                .parts(compiled_parts(&entries)),
            );
        }
    }
    let config = s.config();
    let export_paths = crate::resources::export::Paths::for_config(config);
    if std::fs::symlink_metadata(&export_paths.uv_cache).is_ok_and(|m| m.is_dir()) {
        safe_dirs.push(export_paths.uv_cache.clone());
        safe.push(
            Item::new(
                "uv-cache",
                "uv package cache",
                &export_paths.uv_cache,
                size_of(&export_paths.uv_cache),
            )
            // "a day": sweep::UV_CACHE_MIN_AGE.
            .note(
                "Python packages a failed, timed-out or cancelled export or training setup \
                 downloaded (a finished setup deletes it); deleted automatically once a day old \
                 while no export or training setup runs, and cleared only then",
            )
            .action("clear"),
        );
    }
    let models = s.models_dir();
    let training = s.training_dir();
    let staging = sweep::leftover_staging_all(s);
    let model_exports = export_leftovers(&export_paths);
    let (crashed_exports, unfinished_exports): (Vec<_>, Vec<_>) = sweep::export_scratch(s)
        .into_iter()
        .partition(|x| x.crashed);
    if let Some(item) = staging_item(
        &staging,
        &crashed_exports,
        &model_exports,
        &models,
        &training,
    ) {
        safe.push(item);
    }
    let crashed = sweep::crashed_all(s);
    if !crashed.is_empty() {
        let bytes: u64 = crashed.iter().map(|w| size_of(&w.dir)).sum();
        let autolabel = crashed
            .iter()
            .filter(|w| w.kind == sweep::WorkKind::Autolabel)
            .count();
        let mut note = format!("{} folder(s) of jobs that crashed", crashed.len());
        if autolabel > 0 {
            note.push_str(&format!(
                "; {autolabel} auto-label folder(s): their finished frames are written to the \
                 label files first"
            ));
        }
        safe.push(
            Item::new("work", "Work folders of crashed jobs", &training, bytes)
                .note(note)
                .action("clear"),
        );
    }
    let mut old_logs = Vec::new();
    if let Some(dir) = s.log_dir() {
        old_logs = sweep::old_logs(&dir, now);
        let old = &old_logs;
        if !old.is_empty() {
            let bytes: u64 = old.iter().map(|p| size_of(p)).sum();
            safe.push(
                Item::new("logs", "Old log files", &dir, bytes)
                    .note(format!(
                        "{} file(s) before today; the newest file is kept",
                        old.len()
                    ))
                    .action("clear"),
            );
        }
    }

    let mut disk = Disk::without(
        safe_dirs
            .iter()
            .chain(&staging)
            .chain(&model_exports)
            .chain(&old_logs)
            .chain(crashed_exports.iter().map(|x| &x.path))
            .chain(crashed.iter().map(|w| &w.dir))
            .map(PathBuf::as_path),
    );
    // The dataset's rows first: the others say what they share with it ([`Disk::read`]).
    let mut data = dataset_items(s, &mut disk);
    let listed = exports(&training);
    if let Some(item) = unfinished_item(&unfinished_exports, &listed, &mut disk, &training) {
        data.push(item);
    }
    for e in listed {
        let name = e
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let dirs = [e];
        let used = disk.read(&dirs, Kind::Data);
        let [e] = &dirs;
        data.push(
            Item::new(
                format!("export:{name}"),
                // A frame-stamp name (a time) is shown as one, in the configured zone.
                format!("Export {}", export_when(&name)),
                e,
                used.freed,
            )
            .note(format!(
                "the size is what removing it frees{}",
                shared_note(&used)
            ))
            .dirs(&dirs)
            .action("remove"),
        );
    }
    match crate::training::folder_problem(config) {
        Some(why) => data.push(Item::unknown("runs", "Training runs", &training, &why)),
        None => {
            run_items(runs, &mut disk, &mut data, &training);
            data.extend(unlisted_runs_item(&training, runs, &mut disk));
        }
    }
    data.push(
        match chosen_folder_problem(config, "The models folder", &models) {
            Some(why) => Item::unknown("models", "Models", &models, &why),
            None => {
                let dirs = std::slice::from_ref(&models);
                Item::new(
                    "models",
                    "Models",
                    &models,
                    disk.read(dirs, Kind::Data).held,
                )
                .dirs(dirs)
            }
        },
    );
    tools_items(config, &mut disk, &mut data);
    let ort_root = config.data_root().join(crate::backend::libs::ORT_DIR_NAME);
    // The one in use, whatever the config names since.
    let library = config.ort_options().lookup().library;
    data.extend(runtime_items(&ort_root, library.as_deref(), &mut disk));
    let kept = sweep::kept_all(s);
    if !kept.is_empty() {
        let dirs: Vec<PathBuf> = kept.into_iter().map(|w| w.dir).collect();
        let used = disk.read(&dirs, Kind::Data);
        data.push(
            Item::new("kept-work", "Kept job work folders", &training, used.freed)
                .note(format!(
                    "{} folder(s) kept on purpose (an import's keep work, auto-label proposals \
                     that could not be saved) or left by an older version: {}{}",
                    dirs.len(),
                    dirs.iter()
                        .take(5)
                        .map(|d| path_text(d))
                        .collect::<Vec<_>>()
                        .join(", "),
                    shared_note(&used)
                ))
                .dirs(&dirs),
        );
    }
    note_nested(&mut data);
    Report {
        safe_bytes: safe.iter().filter_map(|i| i.bytes).sum(),
        data_bytes: disk.total(),
        rebuilt_bytes: disk.rebuilt(),
        safe,
        data,
        free_bytes: crate::retention::free_bytes(&s.config().data_root()),
        measured_at: now.duration_since(UNIX_EPOCH).unwrap_or_default().as_secs(),
        seconds: (started.elapsed().as_secs_f64() * 10.0).round() / 10.0,
    }
}

/// One finished measurement: when, of which folders ([`key_of`]), and the report.
struct Measured {
    at: Instant,
    key: Key,
    report: Arc<Report>,
}

/// The folders a measurement reads ([`key_of`]).
#[derive(Debug, Clone, PartialEq, Eq)]
struct Key {
    data_root: PathBuf,
    models_dir: PathBuf,
    training_dir: PathBuf,
    cache_root: Option<PathBuf>,
    dataset_dirs: Vec<PathBuf>,
    log_dir: Option<PathBuf>,
}

/// The last measurement of each set of folders (newest first, at most [`KEPT`]) and whether one
/// is running. One slot per set: with a single slot shared by all, two callers of different
/// folders (tests with their own data roots; a generation restart that moved `download_dir`)
/// overwrite each other's report before the other looks, and each measures again, round after
/// round, until its wait runs out (seen on Linux CI, where measuring an empty folder takes less
/// than one 25 ms look).
///
/// `epoch` counts [`invalidate`] calls: a measurement stores its report only when no Clear or
/// Remove happened since it started (QA-076: one that walked a cache before its Clear would
/// otherwise show the cleared sizes again, as fresh, for [`FRESH`]).
#[derive(Default)]
struct Cache {
    last: Vec<Measured>,
    running: bool,
    epoch: u64,
}

/// How many sets of folders [`Cache`] keeps a report of (the service has one; tests have more).
const KEPT: usize = 8;

static CACHE: Mutex<Cache> = Mutex::new(Cache {
    last: Vec::new(),
    running: false,
    epoch: 0,
});

/// Clears [`Cache::running`] when the measuring thread ends, also by a panic in [`measure`] (which
/// would otherwise leave every later look waiting on a measurement that never ends).
struct Measuring;

impl Drop for Measuring {
    fn drop(&mut self) {
        if std::thread::panicking() {
            tracing::warn!(
                "storage: measuring the folders panicked; the Storage card measures again on the \
                 next look (please report this with the log)"
            );
        }
        CACHE.lock_recover().running = false;
    }
}

/// Tests: [`measure`] panics for settings of this data root (and says it did).
#[cfg(test)]
static PANIC_FOR: Mutex<Option<PathBuf>> = Mutex::new(None);
#[cfg(test)]
static PANICKED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Tests: the measuring thread for settings of this data root says it started, waits to be
/// released before it measures, and says when it has stored (or dropped) its report.
#[cfg(test)]
struct Hold {
    root: PathBuf,
    entered: std::sync::mpsc::Sender<()>,
    release: std::sync::mpsc::Receiver<()>,
    done: std::sync::mpsc::Sender<()>,
}

#[cfg(test)]
static HOLD_FOR: Mutex<Option<Hold>> = Mutex::new(None);

/// The measurement to show: a fresh one of the same folders ([`key_of`]) is returned at once;
/// otherwise one is started on its own thread (after a measurement of other folders has ended,
/// and again when a Clear forgot it before it was read) and awaited for at most `wait`. Returns the report of these folders (None before the first
/// one ends) and whether a measurement is still running.
pub fn current(s: Settings, runs: Vec<RunRecord>, wait: Duration) -> (Option<Arc<Report>>, bool) {
    let key = key_of(&s);
    let until = Instant::now() + wait;
    loop {
        {
            let mut c = CACHE.lock_recover();
            let last = c
                .last
                .iter()
                .find(|l| l.key == key)
                .map(|l| (l.at, l.report.clone()));
            if let Some((at, r)) = &last
                && at.elapsed() < FRESH
            {
                return (Some(r.clone()), false);
            }
            // Nothing fresh of these folders and nothing running (none yet, another folder's
            // ended, or a Clear forgot ours): measure them.
            if !c.running {
                let (s, runs) = (s.clone(), runs.clone());
                c.running = true;
                let k = key.clone();
                let epoch = c.epoch;
                let spawned = std::thread::Builder::new()
                    .name("storage-usage".into())
                    .spawn(move || {
                        let _measuring = Measuring;
                        crate::backend::priority::lower_this_thread(
                            crate::backend::priority::ThreadRole::Background,
                        );
                        #[cfg(test)]
                        if PANIC_FOR.lock_recover().as_deref() == Some(&s.config().data_root()) {
                            PANICKED.store(true, std::sync::atomic::Ordering::SeqCst);
                            panic!("test: measuring panics");
                        }
                        #[cfg(test)]
                        let hold = {
                            let mut h = HOLD_FOR.lock_recover();
                            if h.as_ref().map(|h| &h.root) == Some(&s.config().data_root()) {
                                h.take()
                            } else {
                                None
                            }
                        };
                        #[cfg(test)]
                        if let Some(h) = &hold {
                            let _ = h.entered.send(());
                            let _ = h.release.recv_timeout(Duration::from_secs(60));
                        }
                        let report = Arc::new(measure(&s, &runs));
                        let mut c = CACHE.lock_recover();
                        // A Clear or Remove since the start: what was measured may be gone.
                        if c.epoch == epoch {
                            c.last.retain(|l| l.key != k);
                            c.last.insert(
                                0,
                                Measured {
                                    at: Instant::now(),
                                    key: k,
                                    report,
                                },
                            );
                            c.last.truncate(KEPT);
                        }
                        drop(c);
                        #[cfg(test)]
                        if let Some(h) = hold {
                            let _ = h.done.send(());
                        }
                    });
                if let Err(e) = spawned {
                    c.running = false;
                    tracing::warn!("storage: could not start measuring ({e})");
                    return (last.map(|(_, r)| r), false);
                }
            }
            if Instant::now() >= until {
                return (last.map(|(_, r)| r), c.running);
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}

/// The folders a measurement covers: a report counts only for the same ones (a generation
/// restart that moves `download_dir`, or tests with their own data roots, measure others).
/// The key holds every folder [`measure`] reads, so a change of any of them (`collect.dir`,
/// `collect.review_dir`, `log_path` included) measures again.
fn key_of(s: &Settings) -> Key {
    Key {
        data_root: s.config().data_root(),
        models_dir: s.models_dir(),
        training_dir: s.training_dir(),
        cache_root: s.cache_root(),
        dataset_dirs: s.dataset_dirs(),
        log_dir: s.log_dir(),
    }
}

/// Forget the last measurement (after a Clear or Remove), so the next look measures again; a
/// measurement running now stores nothing (`Cache::epoch`).
pub fn invalidate() {
    let mut c = CACHE.lock_recover();
    c.last.clear();
    c.epoch = c.epoch.wrapping_add(1);
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
