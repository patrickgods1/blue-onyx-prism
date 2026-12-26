//! What a quick check's model saw: its training run, found from the model's records ([`locate`]),
//! the images that run trained and validated on ([`seen_of`], [`Seen::saw`]), and whether the model
//! file is still the one the run produced ([`check_weights`]). Which frames count as seen, and what
//! is refused, is in the module docs of [`super`].

use crate::collect::labels::export::{self, ExportFrame};
use crate::config::{Config, ModelConfig};
use crate::training::dataset::names;
use crate::training::recipe::TrainRecipe;
use anyhow::{Context as _, Result, anyhow, bail};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The model of a quick check and its training run, as its records say ([`locate`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Located {
    /// The configured model's name.
    pub name: String,
    /// `<stem>.provenance.json`.
    pub record: PathBuf,
    /// Its training run's id.
    pub run: String,
    /// The run's folder; `data/` in it holds the lists.
    pub run_dir: PathBuf,
    /// `rfdetr-nano`, ... (`unknown` when the recipe does not read).
    pub recipe: String,
    pub recipe_full: Option<TrainRecipe>,
    pub imgsz: u32,
    /// The run's classes (the record's spelling).
    pub classes: Vec<String>,
    /// The model file ([`Config::data_path`] of the entry's `path`); it exists when located.
    pub model_file: PathBuf,
    /// The SHA-256 of the ONNX its run installed (the record's `onnx_sha256`); None when the record
    /// has none.
    pub onnx_sha256: Option<String>,
    /// When the run made it (the record's `created`), for the newest-first order.
    pub created: String,
}

/// What a model's training run shows it saw ([`seen_of`]).
#[derive(Debug, Clone, Default)]
pub struct Seen {
    /// The model and its run; None only in [`Seen::default`].
    pub located: Option<Located>,
    /// Image names of `train.txt` / `valid.txt` as the dataset wrote them (`s<N>-<name>`).
    pub(super) train: BTreeSet<String>,
    pub(super) valid: BTreeSet<String>,
    /// The source indexes (`s0-`, `s1-`, ...) those names use.
    prefixes: BTreeSet<usize>,
    /// The file names of the sources of those images ([`crate::training::dataset::IMAGE_SOURCES_FILE`]).
    train_sources: BTreeSet<String>,
    valid_sources: BTreeSet<String>,
    /// The run recorded its images' sources: frames are matched by source too.
    pub by_source: bool,
    /// Training boxes per class of the run (`dataset.json` `stats.train_boxes`, the run's class
    /// names); None when it does not read.
    pub train_boxes: Option<BTreeMap<String, usize>>,
    /// Camera days (camera, `YYYY-MM-DD`) of the listed images that name a dataset frame.
    days: BTreeSet<(String, String)>,
    /// Listed images (`train.txt` and `valid.txt`, each name once) that carry no frame name of
    /// this program ([`odd_name`]): a dataset made by hand or by another tool, or renamed copies.
    /// Images of the run's public sets (its `dataset.json` sources) are not counted.
    pub odd_names: usize,
}

/// How a model saw a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Saw {
    /// In its run's `train.txt`.
    Trained,
    /// In its run's `valid.txt`.
    Validated,
}

impl Seen {
    /// How the model saw `f`, if at all (see the module docs).
    pub fn saw(&self, f: &ExportFrame) -> Option<Saw> {
        let hit = |listed: &BTreeSet<String>, sources: &BTreeSet<String>| {
            sources.contains(&f.name)
                || self.prefixes.iter().any(|&p| {
                    listed.contains(&names::spelling(p, &f.name))
                        || listed.contains(&names::legacy_spelling(p, &f.name))
                })
        };
        if hit(&self.train, &self.train_sources) {
            Some(Saw::Trained)
        } else if hit(&self.valid, &self.valid_sources) {
            Some(Saw::Validated)
        } else {
            None
        }
    }

    /// Whether the run trained or validated on any frame of `camera` on `date`.
    pub fn saw_day(&self, camera: &str, date: &str) -> bool {
        self.days.contains(&(camera.to_string(), date.to_string()))
    }

    /// Image names in the run's lists (`train.txt` and `valid.txt`, each name once per list).
    pub fn listed(&self) -> usize {
        self.train.len() + self.valid.len()
    }
}

/// Whether the dataset image `name` (of a list, with its `s<N>-` prefix) carries no frame name of
/// this program: no source prefix, or after it no flat frame name ([`export::parse_flat_name`])
/// unless the dataset's 120-byte cut ([`names`]) took its end; `source` is the file name the
/// run's record of image sources gives it, when there is one (a frame name there counts).
fn odd_name(name: &str, source: Option<&str>) -> bool {
    if source.is_some_and(|s| export::parse_flat_name(s).is_some()) {
        return false;
    }
    match names::split_source(name) {
        Some((_, rest)) => {
            export::parse_flat_name(rest).is_none() && name.len() < names::MAX_NAME_BYTES
        }
        None => true,
    }
}

/// The training record beside `m`'s model file.
pub fn record_path(config: &Config, m: &ModelConfig) -> PathBuf {
    crate::model::record::provenance_of(&config.data_path(&m.path))
}

/// Why a quick check refuses: what is missing and why it matters.
pub(super) fn refusal(name: &str, what: String) -> anyhow::Error {
    anyhow!(
        "{what}, so the frames {name} trained and validated on cannot be left out; a model judging \
         frames it trained on finds every label right, so the quick check refuses. Run the full \
         check (fold models), or choose a model trained on the Train tab whose run folder is still \
         there"
    )
}

/// A plain folder name (a run id), no path.
fn plain(id: &str) -> bool {
    !id.is_empty()
        && id != "."
        && id != ".."
        && !id.contains(['/', '\\'])
        && Path::new(id).file_name().and_then(|n| n.to_str()) == Some(id)
}

/// The `run_dir` of every run in `runs.json` of the training folder (read only, once per caller):
/// run id -> folder, and why others may be missing ([`crate::training::task::Known::unknown`]).
#[derive(Debug, Clone, Default)]
pub struct RunDirs(BTreeMap<String, PathBuf>, Option<String>);

impl RunDirs {
    /// `runs.json` of `config`'s training folder ([`super::super::read_runs`]).
    pub fn read(config: &Config) -> Self {
        let known = super::super::read_runs(config);
        let mut out = BTreeMap::new();
        // The first record of an id counts.
        for r in known.records {
            out.entry(r.id).or_insert(r.run_dir);
        }
        Self(out, known.unknown)
    }
}

/// The folder of run `run`: its `run_dir` in `runs.json` (`dirs`), else `<training dir>/<run>`;
/// the first that holds `data/`.
fn run_folder(config: &Config, dirs: &RunDirs, run: &str) -> Option<PathBuf> {
    dirs.0
        .get(run)
        .cloned()
        .into_iter()
        .chain(std::iter::once(
            super::super::super::training_dir(config).join(run),
        ))
        .find(|d| d.join("data").is_dir())
}

/// The model `m` and its training run, from its records (no list read): refused ([`refusal`]) when
/// it has no record, the record does not read or names no run, or the run folder is gone; an
/// error when its model file is missing.
pub fn locate(config: &Config, m: &ModelConfig) -> Result<Located> {
    locate_in(config, m, &RunDirs::read(config))
}

/// [`locate`] with `runs.json` read already (`dirs`).
pub fn locate_in(config: &Config, m: &ModelConfig, dirs: &RunDirs) -> Result<Located> {
    #[derive(Deserialize)]
    struct Record {
        #[serde(default)]
        run_id: String,
        #[serde(default)]
        recipe: Option<serde_json::Value>,
        #[serde(default)]
        classes: Vec<String>,
        #[serde(default)]
        created: String,
        #[serde(default)]
        onnx_sha256: String,
    }
    let name = m.effective_name();
    let record = record_path(config, m);
    let text = match std::fs::read(&record) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(refusal(
                &name,
                format!(
                    "{name} has no training record ({} is missing): it is not a model trained here \
                     (a stock or downloaded model), and what it trained on is unknown",
                    record.display()
                ),
            ));
        }
        Err(e) => {
            return Err(refusal(
                &name,
                format!("{} could not be read ({e})", record.display()),
            ));
        }
    };
    let r: Record = serde_json::from_slice(&text)
        .map_err(|e| refusal(&name, format!("{} does not read ({e})", record.display())))?;
    if !plain(&r.run_id) {
        return Err(refusal(
            &name,
            format!("{} names no training run", record.display()),
        ));
    }
    let model_file = config.data_path(&m.path);
    if !model_file.is_file() {
        bail!(
            "{name}'s model file {} is missing (moved or deleted?), so there is nothing to run; \
             put it back or choose another model",
            model_file.display()
        );
    }
    let run_dir = run_folder(config, dirs, &r.run_id).ok_or_else(|| {
        let default = super::super::super::training_dir(config).join(&r.run_id);
        let what = match dirs.1.as_ref().filter(|_| !dirs.0.contains_key(&r.run_id)) {
            // It has a record that was not read, maybe, and that may name another folder.
            Some(why) => format!(
                "{name} was trained in run {}, whose folder is not known: {} does not hold its data \
                 folder, and {why}",
                r.run_id,
                default.display()
            ),
            None => format!(
                "{name} was trained in run {}, whose folder is gone (neither the runs list's \
                 run_dir nor {} holds its data folder)",
                r.run_id,
                default.display()
            ),
        };
        refusal(&name, what)
    })?;
    let recipe_full = r
        .recipe
        .clone()
        .and_then(|v| serde_json::from_value::<TrainRecipe>(v).ok());
    let imgsz = r
        .recipe
        .as_ref()
        .and_then(|v| v.get("imgsz")?.as_u64())
        .and_then(|v| u32::try_from(v).ok())
        .filter(|v| *v > 0)
        .ok_or_else(|| {
            anyhow!(
                "{} names no input size (recipe.imgsz), which the check measures box sizes at; \
                 choose another model",
                record.display()
            )
        })?;
    let mut classes = r.classes;
    if classes.is_empty() {
        classes = std::fs::read_to_string(run_dir.join("data").join("classes.txt"))
            .unwrap_or_default()
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(str::to_string)
            .collect();
    }
    if classes.is_empty() {
        return Err(anyhow!(
            "neither {} nor its run's data/classes.txt names the classes {name} detects; choose \
             another model",
            record.display()
        ));
    }
    Ok(Located {
        recipe: recipe_full
            .as_ref()
            .map_or_else(|| "unknown".to_string(), TrainRecipe::label),
        recipe_full,
        name,
        record,
        run: r.run_id,
        run_dir,
        imgsz,
        classes,
        model_file,
        onnx_sha256: Some(r.onnx_sha256.trim().to_ascii_lowercase()).filter(|h| !h.is_empty()),
        created: r.created,
    })
}

/// Whether the model file of `l` is the one its training run produced: its SHA-256 against the
/// record's `onnx_sha256` (a hash of the whole file: run at plan and preview time only, never per
/// `GET /v1/refine`). `Ok(None)`: the same file; `Ok(Some(warning))`: it could not be checked (the
/// record has no hash, or the entry names no `.onnx`, which the hash is of); `Err`: another file,
/// or it does not read.
pub fn check_weights(l: &Located) -> Result<Option<String>> {
    let Some(want) = &l.onnx_sha256 else {
        return Ok(Some(format!(
            "{} names no hash of the model file, so the check cannot tell that {} is the file \
             training run {} produced",
            l.record.display(),
            l.model_file.display(),
            l.run
        )));
    };
    let is_onnx = l
        .model_file
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
    if !is_onnx {
        return Ok(Some(format!(
            "{} is no .onnx file, and the record's hash is of the ONNX training run {} \
             installed, so the check cannot tell that it is that model",
            l.model_file.display(),
            l.run
        )));
    }
    let got = crate::resources::manager::sha256_file(&l.model_file)
        .with_context(|| format!("reading {} to check it", l.model_file.display()))?;
    if got.eq_ignore_ascii_case(want) {
        Ok(None)
    } else {
        bail!(
            "{} is not the file training run {} produced (replaced since?): the frames it \
             trained on are unknown, so the quick check refuses. Run the full check (fold \
             models), or train the model again",
            l.model_file.display(),
            l.run
        )
    }
}

/// The image names of a list file (`./images/<name>` lines, each once).
fn list_names(path: &Path) -> Result<BTreeSet<String>> {
    let text = std::fs::read_to_string(path).map_err(|e| anyhow!("{} ({e})", path.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.rsplit(['/', '\\']).next().unwrap_or(l).to_string())
        .collect())
}

/// What model `m` trained and validated on ([`locate`], then the run's lists, its record of image
/// sources when it has one, and its training box counts). Refused as [`locate`] is, and when a list
/// does not read or the source record misses a listed image.
pub fn seen_of(config: &Config, m: &ModelConfig) -> Result<Seen> {
    let located = locate(config, m)?;
    let name = located.name.clone();
    let data = located.run_dir.join("data");
    let train = list_names(&data.join("train.txt")).map_err(|e| {
        refusal(
            &name,
            format!("its run's training list does not read: {e:#}"),
        )
    })?;
    let valid = list_names(&data.join("valid.txt")).map_err(|e| {
        refusal(
            &name,
            format!("its run's validation list does not read: {e:#}"),
        )
    })?;
    let mut out = Seen {
        by_source: false,
        ..Seen::default()
    };
    let sources_file = data.join(crate::training::dataset::IMAGE_SOURCES_FILE);
    let mut source_names: BTreeMap<String, String> = BTreeMap::new();
    if sources_file.is_file() {
        let sources = crate::training::dataset::read_image_sources(&data)
            .map_err(|e| refusal(&name, format!("{e:#}")))?;
        for (n, src) in &sources {
            if let Some(f) = src.file_name() {
                source_names.insert(n.clone(), f.to_string_lossy().into_owned());
            }
        }
        for (names, into) in [
            (&train, &mut out.train_sources),
            (&valid, &mut out.valid_sources),
        ] {
            for n in names {
                let Some(src) = sources.get(n) else {
                    return Err(refusal(
                        &name,
                        format!(
                            "{n} of its run's lists is not in {}: the check cannot tell which \
                             frame it is",
                            sources_file.display()
                        ),
                    ));
                };
                if let Some(f) = src.file_name() {
                    into.insert(f.to_string_lossy().into_owned());
                }
            }
        }
        out.by_source = true;
    }
    for n in train.iter().chain(&valid) {
        if let Some((p, rest)) = names::split_source(n) {
            out.prefixes.insert(p);
            if let Some(r) = export::parse_flat_name(rest) {
                out.days.insert((r.camera, r.date));
            }
        }
    }
    for s in out.train_sources.iter().chain(&out.valid_sources) {
        if let Some(r) = export::parse_flat_name(s) {
            out.days.insert((r.camera, r.date));
        }
    }
    // The run's public sets (`s<i>-` is its i-th source in dataset.json) carry their own names.
    let public: BTreeSet<usize> = crate::training::dataset::read_summary_sources(&data)
        .iter()
        .enumerate()
        .filter(|(_, s)| s.kind != "review")
        .map(|(i, _)| i)
        .collect();
    out.odd_names = train
        .iter()
        .chain(&valid)
        .filter(|n| !names::split_source(n).is_some_and(|(p, _)| public.contains(&p)))
        .filter(|n| odd_name(n, source_names.get(*n).map(String::as_str)))
        .count();
    out.train = train;
    out.valid = valid;
    out.train_boxes = read_train_boxes(&data);
    out.located = Some(located);
    Ok(out)
}

/// `stats.train_boxes` of the run's `dataset.json`; None when it does not read.
fn read_train_boxes(data: &Path) -> Option<BTreeMap<String, usize>> {
    #[derive(Deserialize)]
    struct Stats {
        train_boxes: BTreeMap<String, usize>,
    }
    #[derive(Deserialize)]
    struct Summary {
        stats: Stats,
    }
    let b = std::fs::read(data.join("dataset.json")).ok()?;
    serde_json::from_slice::<Summary>(&b)
        .ok()
        .map(|s| s.stats.train_boxes)
}
