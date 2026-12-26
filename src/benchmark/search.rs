//! Confidence-threshold search over stored predictions: no inference.
//!
//! Every benchmark run keeps, per model and device, the predictions it made at the evaluation
//! threshold ([`super::EVAL_CONFIDENCE`]) in a scored class, per image, in post-processing
//! order. They are persisted in `PREDS_FILE` beside `benchmark.json` (kept out of the main
//! file so polling stays light) as `[class index, confidence, x_min, y_min, x_max, y_max]`
//! (integer pixel boxes, exactly what was scored). The ground truth (or pseudo ground truth) is
//! the one recorded in `benchmark.json`'s `image_sets`.
//!
//! [`search`] re-runs the exact sorted sweep ([`super::metrics::Breakpoints`],
//! [`super::threshold::exact_pick`]) over any subset: datasets, images carrying given tags
//! (e.g. `night`), scored classes, IoU and objective. Filtering the stored predictions at a
//! higher threshold is exact for every family (see [`super::metrics`]), so the search equals a
//! benchmark run at that threshold, without running one.
//!
//! The same stored predictions give the frame-level ROC ([`super::roc`]): a frame's score for a
//! class is its most confident stored prediction of that class, so the search reports frame ROC
//! AUC (overall, per dataset, per class) and can optimize the frame objectives (`youden`,
//! `fpr:<x>`) without inference.

use super::images::GroundTruth;
use super::metrics::{
    Breakpoints, ClassMap, EvalImage, PredBox, SWEEP_THRESHOLDS, SweepImage, SweepScope,
    ThresholdPoint,
};
use super::report::{BenchmarkResults, ImageInfo, ImageSetInfo, ModelResult};
use super::roc::{FrameRoc, ROC_POINTS};
use super::threshold::{GroupPick, Objective, Pick, exact_pick};
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

// The benchmark, its routes and the Train area name them by this path.
pub(crate) use crate::idle_cache::{CACHE_IDLE, FileStamp, IdleCache, file_stamp};

/// File name of the stored predictions, beside `benchmark.json`.
pub(crate) const PREDS_FILE: &str = "benchmark-preds.json";
/// Points of the exact curve a search returns.
pub(crate) const SEARCH_EXACT_POINTS: usize = 200;
/// Stored predictions per image of one run at most, the most confident ones (BQ-04: high-recall
/// models at the evaluation threshold can make hundreds of boxes per image). A search at a
/// threshold above an image's most confident dropped prediction sees exactly what was scored.
pub(crate) const MAX_STORED_PREDS_PER_IMAGE: usize = 100;

/// How many images of `eval_preds` (a run's scored predictions per image) have more than
/// [`MAX_STORED_PREDS_PER_IMAGE`]: [`super::RunResult::preds_capped_images`] (B12).
pub(crate) fn capped_images(eval_preds: &[Vec<PredBox>]) -> usize {
    eval_preds
        .iter()
        .filter(|p| p.len() > MAX_STORED_PREDS_PER_IMAGE)
        .count()
}

/// `benchmark-preds.json` beside `config_path`.
pub fn preds_path(config_path: &Path) -> PathBuf {
    config_path
        .parent()
        .map(|d| d.join(PREDS_FILE))
        .unwrap_or_else(|| PathBuf::from(PREDS_FILE))
}

/// One stored prediction: `[class index, confidence, x_min, y_min, x_max, y_max]`, the box in
/// integer pixels (the scored predictions are integer pixel boxes, so this is lossless). A
/// prediction of a run with serving rules adds its window ([`PredBox::window`]):
/// `[..., after, until]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "StoredRepr", into = "StoredRepr")]
pub struct StoredPred {
    pub class: u32,
    pub confidence: f32,
    pub bbox: [f32; 4],
    pub window: Option<super::metrics::Window>,
}

/// The JSON array of a [`StoredPred`]: 6 numbers, or 8 with a window.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum StoredRepr {
    Plain(u32, f32, u32, u32, u32, u32),
    Windowed(u32, f32, u32, u32, u32, u32, f32, f32),
}

impl From<StoredRepr> for StoredPred {
    fn from(r: StoredRepr) -> Self {
        let (t, window) = match r {
            StoredRepr::Plain(a, b, c, d, e, f) => ((a, b, c, d, e, f), None),
            StoredRepr::Windowed(a, b, c, d, e, f, after, until) => (
                (a, b, c, d, e, f),
                Some(super::metrics::Window { after, until }),
            ),
        };
        Self {
            class: t.0,
            confidence: t.1,
            bbox: [t.2 as f32, t.3 as f32, t.4 as f32, t.5 as f32],
            window,
        }
    }
}

impl From<StoredPred> for StoredRepr {
    fn from(p: StoredPred) -> Self {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to >= 0 (NaN -> 0 via f32::max); `as` saturates large values"
        )]
        let c = |v: f32| v.max(0.0).round() as u32;
        let [x1, y1, x2, y2] = p.bbox.map(c);
        match p.window {
            None => StoredRepr::Plain(p.class, p.confidence, x1, y1, x2, y2),
            Some(w) => {
                StoredRepr::Windowed(p.class, p.confidence, x1, y1, x2, y2, w.after, w.until)
            }
        }
    }
}

/// The stored predictions of one image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredImage {
    /// Dataset id.
    pub set: String,
    pub file: String,
    #[serde(default)]
    pub preds: Vec<StoredPred>,
    /// Its cross-validation group ([`super::report::ImageInfo::group`]: the camera day on "Your
    /// cameras"); None elsewhere.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group: Option<String>,
}

/// The stored predictions of one model on one device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StoredRun {
    pub model: String,
    /// Device spec ("ort:coreml").
    pub device: String,
    #[serde(default)]
    pub timestamp: String,
    /// Scored classes in the model's label space; predictions refer to them by index.
    #[serde(default)]
    pub classes: Vec<String>,
    /// The run's configured confidence threshold.
    pub configured: f32,
    /// Lowest stored confidence (the evaluation threshold of the run).
    pub eval_confidence: f32,
    #[serde(default)]
    pub images: Vec<StoredImage>,
}

impl StoredRun {
    /// The stored form of a device run (None without accuracy or stored predictions).
    pub fn of(m: &ModelResult, device: &str, run: &super::RunResult) -> Option<Self> {
        let acc = run.accuracy.as_ref()?;
        if run.eval_preds.len() != run.per_image.len() || run.per_image.is_empty() {
            return None;
        }
        let index: HashMap<&str, u32> = acc
            .classes
            .iter()
            .enumerate()
            .filter_map(|(i, c)| Some((c.as_str(), u32::try_from(i).ok()?)))
            .collect();
        Some(Self {
            model: m.model.clone(),
            device: device.to_string(),
            timestamp: m.timestamp.clone(),
            classes: acc.classes.clone(),
            configured: acc.threshold,
            eval_confidence: super::EVAL_CONFIDENCE.min(acc.threshold),
            images: run
                .per_image
                .iter()
                .zip(&run.eval_preds)
                .map(|(img, preds)| StoredImage {
                    set: img.set.clone(),
                    file: img.file.clone(),
                    preds: most_confident(
                        preds
                            .iter()
                            .filter_map(|p| {
                                Some(StoredPred {
                                    class: *index.get(p.label.as_str())?,
                                    confidence: p.confidence,
                                    bbox: p.bbox,
                                    window: p.window,
                                })
                            })
                            .collect(),
                        MAX_STORED_PREDS_PER_IMAGE,
                    ),
                    group: None,
                })
                .collect(),
        })
    }

    /// The predictions of image `k` as scored boxes.
    pub(crate) fn preds(&self, k: usize) -> Vec<PredBox> {
        let Some(img) = self.images.get(k) else {
            return Vec::new();
        };
        img.preds
            .iter()
            .filter_map(|p| {
                Some(PredBox {
                    label: self.classes.get(p.class as usize)?.clone(),
                    confidence: p.confidence,
                    bbox: p.bbox,
                    window: p.window,
                })
            })
            .collect()
    }
}

/// The `max` most confident of `preds` (ties: the earlier first), kept in their order
/// (post-processing order, which the scoring follows).
fn most_confident(preds: Vec<StoredPred>, max: usize) -> Vec<StoredPred> {
    if preds.len() <= max {
        return preds;
    }
    let mut order: Vec<usize> = (0..preds.len()).collect();
    // Stable: equal confidences keep their order. NaN sorts last (`total_cmp` on the negation
    // would put it first).
    order.sort_by(|&a, &b| {
        let (ca, cb) = (
            preds.get(a).map_or(f32::NAN, |p| p.confidence),
            preds.get(b).map_or(f32::NAN, |p| p.confidence),
        );
        match (ca.is_nan(), cb.is_nan()) {
            (false, false) => cb.total_cmp(&ca),
            (a_nan, b_nan) => a_nan.cmp(&b_nan),
        }
    });
    order.truncate(max);
    order.sort_unstable();
    order
        .into_iter()
        .filter_map(|i| preds.get(i).copied())
        .collect()
}

/// The stored-predictions file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct StoredPreds {
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub runs: Vec<StoredRun>,
}

impl StoredPreds {
    /// The file at `path`; None when it does not exist. Run entries that do not load are
    /// dropped (logged).
    pub fn load(path: &Path) -> Result<Option<Self>> {
        let (r, warnings) = Self::load_with_warnings(path)?;
        for w in warnings {
            tracing::warn!("{w}");
        }
        Ok(r)
    }

    /// [`Self::load`] through a one-entry, process-wide cache keyed by the file's path,
    /// modification time and length (BQ-04): repeated searches and options requests parse the
    /// file (tens of MB) once until it changes. Load errors are not cached. The parsed file goes
    /// after [`CACHE_IDLE`] without a reader (M10).
    pub fn load_cached(path: &Path) -> Result<Option<Arc<Self>>> {
        Self::load_cached_in(&PREDS_CACHE, path)
    }

    /// [`Self::load_cached`] with the cache given (tests).
    fn load_cached_in(cache: &'static PredsCache, path: &Path) -> Result<Option<Arc<Self>>> {
        let stamp = file_stamp(path);
        let key = (path.to_path_buf(), stamp);
        if let Some(v) = cache.get(&key) {
            return Ok(v);
        }
        // Parsed outside the lock (seconds for a large file): a concurrent request parses too.
        let loaded = Self::load(path)?.map(Arc::new);
        // The stamp taken before reading: a file replaced while it was read is parsed again
        // next time instead of being cached under the new stamp.
        cache.put(key, loaded.clone());
        Ok(loaded)
    }

    /// [`Self::load`] returning the warnings: `runs` is deserialized entry by entry, so one bad
    /// entry drops only that run (the rule of [`super::report::parse_lenient`]). Streamed from
    /// the file: one run entry is held as JSON at a time, never the whole text or its tree.
    pub fn load_with_warnings(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        Self::load_counted(path).map(|l| (l.value, l.warnings))
    }

    /// [`Self::load_with_warnings`] with the count of runs dropped. The open is retried
    /// ([`crate::json_aside::open_retrying`]); a file that cannot be opened, or whose read fails
    /// part-way (a serde error that is an I/O error), is unreadable
    /// ([`super::report::Unreadable`]: never set aside), not damaged (QA-032).
    fn load_counted(path: &Path) -> Result<super::report::Load<Self>> {
        let file = match crate::json_aside::open_retrying(path) {
            Ok(Some(f)) => f,
            Ok(None) => {
                return Ok(super::report::Load {
                    value: None,
                    warnings: Vec::new(),
                    dropped: 0,
                });
            }
            Err(e) => return Err(super::report::unreadable(path, e)),
        };
        let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
        let parsed = match serde::de::Deserializer::deserialize_map(&mut de, lenient::FileVisitor)
            .and_then(|v| de.end().map(|()| v))
        {
            Ok(p) => p,
            Err(e) if e.is_io() => {
                return Err(super::report::unreadable(path, std::io::Error::from(e)));
            }
            Err(e) => return Err(e).with_context(|| format!("parsing {}", path.display())),
        };
        let lenient::Parsed {
            version,
            runs,
            dropped,
        } = parsed;
        let count = dropped.len();
        let warnings = dropped
            .into_iter()
            .map(|(name, err)| {
                format!(
                    "{}: dropped `runs` entry {name}, which does not load: {err}",
                    path.display()
                )
            })
            .collect();
        Ok(super::report::Load {
            value: Some(Self { version, runs }),
            warnings,
            dropped: count,
        })
    }

    /// Compact JSON through a temporary file of its own and a rename
    /// ([`super::results_io::write_atomic`]).
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string(self)?;
        super::results_io::write_atomic(path, text.as_bytes())
    }

    /// The previous runs of models still in `merged` and not re-run in `new`, plus the runs of
    /// `new` (like [`BenchmarkResults::merge`]).
    pub fn merge(previous: Option<Self>, merged: &BenchmarkResults, new: &[ModelResult]) -> Self {
        let key = crate::registry::normalize_name;
        let mut runs: Vec<StoredRun> = previous
            .map(|p| p.runs)
            .unwrap_or_default()
            .into_iter()
            .filter(|r| {
                !new.iter().any(|m| key(&m.model) == key(&r.model))
                    && merged.find(&r.model).is_some()
            })
            .map(|mut r| {
                // Files written before the cap shrink on the next save.
                for img in &mut r.images {
                    img.preds =
                        most_confident(std::mem::take(&mut img.preds), MAX_STORED_PREDS_PER_IMAGE);
                }
                r
            })
            .collect();
        // The groups of the images (Your cameras' camera days), from the merged results.
        let groups: HashMap<(&str, &str), &str> = merged
            .image_sets
            .iter()
            .flat_map(|s| {
                s.images.iter().filter_map(move |i| {
                    Some(((s.id.as_str(), i.file.as_str()), i.group.as_deref()?))
                })
            })
            .collect();
        for m in new {
            for d in &m.devices {
                if let Some(run) = d.run.as_ref().filter(|_| d.ok())
                    && let Some(mut s) = StoredRun::of(m, &d.device, run)
                {
                    for img in &mut s.images {
                        img.group = groups
                            .get(&(img.set.as_str(), img.file.as_str()))
                            .map(|g| (*g).to_string());
                    }
                    runs.push(s);
                }
            }
        }
        Self {
            version: crate::VERSION.to_string(),
            runs,
        }
    }

    /// The stored runs of `model` (normalized match).
    pub fn runs_of(&self, model: &str) -> Vec<&StoredRun> {
        let key = crate::registry::normalize_name(model);
        self.runs
            .iter()
            .filter(|r| crate::registry::normalize_name(&r.model) == key)
            .collect()
    }

    /// The stored run of `model` that Search and Tune open: on `device` when one is given (its
    /// canonical spec, or the same device spelled otherwise, [`crate::config::same_device`]:
    /// `openvino:gpu` finds an `openvino:gpu.0` run), else on the `recommended` device, else on
    /// a CPU reference device ([`super::REFERENCE_DEVICES`]), else the first stored run.
    pub(crate) fn run_for(
        &self,
        model: &str,
        device: Option<&str>,
        recommended: Option<&str>,
    ) -> std::result::Result<&StoredRun, NoRun> {
        let runs = self.runs_of(model);
        if let Some(d) = device {
            let want = crate::backend::spec::parse(d)
                .map(|s| s.to_string())
                .unwrap_or_else(|_| d.to_string());
            return runs
                .iter()
                .find(|r| r.device == want || crate::config::same_device(&r.device, &want))
                .copied()
                .ok_or_else(|| NoRun::NotOn {
                    stored: runs
                        .iter()
                        .map(|r| r.device.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                    want,
                });
        }
        let reference = super::REFERENCE_DEVICES.map(|d| d.to_string());
        recommended
            .into_iter()
            .chain(reference.iter().map(String::as_str))
            .find_map(|d| runs.iter().find(|r| r.device == d).copied())
            .or_else(|| runs.first().copied())
            .ok_or(NoRun::Empty)
    }
}

/// Why [`StoredPreds::run_for`] found no run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NoRun {
    /// The model has no stored run.
    Empty,
    /// None on the device asked for (`want`, canonical); `stored`: the devices it has.
    NotOn { want: String, stored: String },
}

impl std::fmt::Display for NoRun {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => f.write_str("no stored predictions"),
            Self::NotOn { want, stored } => {
                write!(f, "no stored predictions on {want} (stored: {stored})")
            }
        }
    }
}

/// The last parsed stored-predictions file: (path, stamp) -> contents (None = no file).
type PredsCache = IdleCache<(PathBuf, FileStamp), Option<Arc<StoredPreds>>>;
static PREDS_CACHE: PredsCache = IdleCache::new(CACHE_IDLE);

/// The streaming, lenient reader of the stored-predictions file: the object's `version` and its
/// `runs`, each run parsed from its own JSON value so a bad one is dropped with its name, as
/// [`super::report::parse_lenient`] does for a text read whole. Other keys are skipped.
mod lenient {
    use super::StoredRun;
    use serde::de::{self, DeserializeSeed, IgnoredAny, MapAccess, SeqAccess, Visitor};
    use std::fmt;

    pub(super) struct Parsed {
        pub(super) version: String,
        pub(super) runs: Vec<StoredRun>,
        /// (entry name, error) of runs that did not load.
        pub(super) dropped: Vec<(String, String)>,
    }

    pub(super) struct FileVisitor;

    impl<'de> Visitor<'de> for FileVisitor {
        type Value = Parsed;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a JSON object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Parsed, A::Error> {
            let mut out = Parsed {
                version: String::new(),
                runs: Vec::new(),
                dropped: Vec::new(),
            };
            while let Some(key) = map.next_key::<String>()? {
                match key.as_str() {
                    "version" => {
                        out.version = map.next_value::<Option<String>>()?.unwrap_or_default();
                    }
                    "runs" => {
                        let (runs, dropped) = map.next_value_seed(RunsSeed)?;
                        out.runs = runs;
                        out.dropped = dropped;
                    }
                    _ => {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
            }
            Ok(out)
        }
    }

    type Runs = (Vec<StoredRun>, Vec<(String, String)>);

    /// `runs`: null or a list.
    struct RunsSeed;

    impl<'de> DeserializeSeed<'de> for RunsSeed {
        type Value = Runs;

        fn deserialize<D: de::Deserializer<'de>>(self, d: D) -> Result<Runs, D::Error> {
            d.deserialize_any(RunsVisitor)
        }
    }

    struct RunsVisitor;

    impl<'de> Visitor<'de> for RunsVisitor {
        type Value = Runs;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("`runs` as a list")
        }

        fn visit_unit<E: de::Error>(self) -> Result<Runs, E> {
            Ok((Vec::new(), Vec::new()))
        }

        fn visit_none<E: de::Error>(self) -> Result<Runs, E> {
            Ok((Vec::new(), Vec::new()))
        }

        fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Runs, A::Error> {
            let mut runs = Vec::new();
            let mut dropped = Vec::new();
            let mut i = 0usize;
            while let Some(e) = seq.next_element::<serde_json::Value>()? {
                i += 1;
                let name = crate::benchmark::report::entry_name(i, &e);
                match serde_json::from_value::<StoredRun>(e) {
                    Ok(r) => runs.push(r),
                    Err(err) => dropped.push((name, err.to_string())),
                }
            }
            Ok((runs, dropped))
        }
    }
}

/// Merge the predictions of `new` into the file beside `results_file`. Does not fail the
/// benchmark: returns the warnings (also logged). Through [`super::report::load_or_move_aside`]:
/// a file that does not load is set aside (`<name>.bad-<timestamp>`) rather than overwritten, one
/// whose runs were dropped is first copied aside whole, and one that cannot be read is left
/// alone; in those failures nothing is saved.
pub(crate) fn save_beside(
    results_file: &Path,
    merged: &BenchmarkResults,
    new: &[ModelResult],
) -> Vec<String> {
    let path = results_file
        .parent()
        .map(|d| d.join(PREDS_FILE))
        .unwrap_or_else(|| PathBuf::from(PREDS_FILE));
    let (prev, mut warnings) =
        match super::report::load_or_move_aside(&path, StoredPreds::load_counted) {
            Ok(x) => x,
            Err(e) => {
                let w = format!("stored predictions not saved: {e:#}");
                tracing::warn!("{w}");
                return vec![w];
            }
        };
    if let Err(e) = StoredPreds::merge(prev, merged, new).save(&path) {
        let w = format!("saving the stored predictions: {e:#}");
        tracing::warn!("{w}");
        warnings.push(w);
    }
    warnings
}

/// What to search.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchRequest {
    /// Model names; empty = every model with stored predictions.
    pub models: Vec<String>,
    /// Device spec; None = each model's recommended device.
    pub device: Option<String>,
    /// Dataset ids; empty = all.
    pub datasets: Vec<String>,
    /// Only images carrying every one of these tags (e.g. `night`).
    pub tags: Vec<String>,
    /// Scored classes to count (model label space, e.g. `person`); empty = all.
    pub classes: Vec<String>,
    pub objective: Objective,
    /// Matching IoU.
    pub iou: f32,
}

impl Default for SearchRequest {
    fn default() -> Self {
        Self {
            models: Vec::new(),
            device: None,
            datasets: Vec::new(),
            tags: Vec::new(),
            classes: Vec::new(),
            objective: Objective::F1,
            iou: 0.5,
        }
    }
}

impl SearchRequest {
    /// Form fields: `model` (repeated, or `all`), `device` ("" = recommended), `dataset`, `tag`,
    /// `class` (repeated), `objective` (`f1`, `f2`, `precision:<p>`, `recall:<r>`), `iou`.
    pub fn from_form(form: &[(String, String)], default_objective: Objective) -> Result<Self> {
        let all = |k: &str| -> Vec<String> {
            form.iter()
                .filter(|(key, _)| key == k)
                .flat_map(|(_, v)| v.split(','))
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
                .collect()
        };
        let one = |k: &str| {
            form.iter()
                .find(|(key, _)| key == k)
                .map(|(_, v)| v.trim())
                .filter(|v| !v.is_empty())
        };
        let mut models = all("model");
        if models.iter().any(|m| m.eq_ignore_ascii_case("all")) {
            models.clear();
        }
        let req = Self {
            models,
            device: one("device")
                .filter(|d| !d.eq_ignore_ascii_case("recommended"))
                .map(str::to_string),
            datasets: all("dataset"),
            tags: all("tag"),
            classes: all("class"),
            objective: match one("objective") {
                Some(o) => Objective::parse_target(o).map_err(|e: String| anyhow::anyhow!(e))?,
                None => default_objective,
            },
            iou: match one("iou") {
                Some(v) => v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("iou: '{v}' is not a number"))?,
                None => 0.5,
            },
        };
        req.validate()?;
        Ok(req)
    }

    pub fn validate(&self) -> Result<()> {
        if !(self.iou.is_finite() && self.iou > 0.0 && self.iou < 1.0) {
            bail!("iou: must be between 0 and 1 (e.g. 0.5)");
        }
        if let Some(d) = &self.device {
            crate::backend::spec::parse(d).map_err(|e| anyhow::anyhow!("device: {e}"))?;
        }
        Ok(())
    }
}

/// The search result of one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchResult {
    pub model: String,
    pub device: String,
    pub objective: String,
    pub iou: f32,
    /// "ground truth" or "relative to `<reference>`, not ground truth".
    pub ground_truth: String,
    pub relative: bool,
    pub images: usize,
    /// Scored ground-truth objects.
    pub gt: usize,
    /// Classes counted.
    pub classes: Vec<String>,
    /// At the threshold the run was configured with.
    pub configured: ThresholdPoint,
    /// At the threshold configured now on the run's device (the model's confidence profile for
    /// that device, else its threshold in the config, else the run's): what the summary's
    /// "configured" columns and the gain compare against.
    pub now: ThresholdPoint,
    /// At the model's threshold in the config now on the run's device (when it differs from the
    /// run's).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub current: Option<ThresholdPoint>,
    pub best: Option<Pick>,
    /// The best for each standard objective (comparison).
    pub alternatives: Vec<Pick>,
    /// At [`SWEEP_THRESHOLDS`].
    pub grid: Vec<ThresholdPoint>,
    /// The exact curve, thinned to `SEARCH_EXACT_POINTS`.
    pub exact: Vec<ThresholdPoint>,
    pub by_dataset: Vec<GroupPick>,
    pub per_class: Vec<GroupPick>,
    /// Frame-level ROC of the searched images (macro / micro / per class AUC and the curve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
    /// Images of the searched device run with more scored predictions than were stored
    /// ([`MAX_STORED_PREDS_PER_IMAGE`], [`super::RunResult::preds_capped_images`]): below their
    /// least confident stored prediction this search can differ from the run (B12).
    #[serde(default)]
    pub preds_capped_images: usize,
}

/// A search over several models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOutput {
    pub results: Vec<SearchResult>,
    /// Models that could not be searched, and why.
    pub errors: Vec<String>,
    pub elapsed_ms: f64,
}

/// What can be searched (the page's controls).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchOptions {
    /// (model, devices with stored predictions, recommended device).
    pub models: Vec<SearchModel>,
    pub datasets: Vec<String>,
    pub tags: Vec<String>,
    pub classes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchModel {
    pub model: String,
    pub devices: Vec<String>,
    pub recommended: Option<String>,
}

/// The controls of the search page from the stored predictions and results.
pub fn options(results: &BenchmarkResults, preds: &StoredPreds) -> SearchOptions {
    let mut models: Vec<SearchModel> = Vec::new();
    let mut datasets: Vec<String> = Vec::new();
    let mut classes: Vec<String> = Vec::new();
    for r in &preds.runs {
        match models.iter_mut().find(|m| m.model == r.model) {
            Some(m) => m.devices.push(r.device.clone()),
            None => models.push(SearchModel {
                model: r.model.clone(),
                devices: vec![r.device.clone()],
                recommended: results.find(&r.model).and_then(|m| m.recommended.clone()),
            }),
        }
        for i in &r.images {
            if !datasets.contains(&i.set) {
                datasets.push(i.set.clone());
            }
        }
        for c in &r.classes {
            if !classes.contains(c) {
                classes.push(c.clone());
            }
        }
    }
    let mut tags: Vec<String> = results
        .image_sets
        .iter()
        .filter(|s| datasets.contains(&s.id))
        .flat_map(|s| s.images.iter().flat_map(|i| i.tags.iter().cloned()))
        // The held-out set's per-camera tags only feed a training run's recall cells; the
        // `camera:` tags offer each camera already.
        .filter(|t| !crate::training::dataset::is_cell_tag(t))
        .collect();
    tags.sort();
    tags.dedup();
    SearchOptions {
        models,
        datasets,
        tags,
        classes,
    }
}

/// [`super::RunResult::preds_capped_images`] of the device run `run` was stored from (0 when the
/// results no longer have it).
fn capped_of(results: &BenchmarkResults, run: &StoredRun) -> usize {
    results
        .find(&run.model)
        .and_then(|m| m.devices.iter().find(|d| d.device == run.device))
        .and_then(|d| d.run.as_ref())
        .map_or(0, |r| r.preds_capped_images)
}

/// The threshold the config gives the result `model` on `device` now (QA-029): the owning
/// model's ([`super::variant::owner`]) confidence profile for that device, else its own
/// threshold, else the global one ([`crate::config::ModelConfig::threshold_on`], the rule the
/// workers serve with). None: no configured model owns the result.
pub fn configured_threshold(
    config: &crate::config::Config,
    model: &str,
    device: &str,
) -> Option<f32> {
    super::variant::owner(config, model)
        .map(|m| m.threshold_on(Some(device), config.confidence_threshold).0)
}

/// Search the stored predictions (see the module docs). `current` gives a model's threshold in
/// the config now on a device (model, device spec; usually [`configured_threshold`]). Errors
/// when there are no stored predictions at all.
pub fn search(
    results: &BenchmarkResults,
    preds: &StoredPreds,
    req: &SearchRequest,
    current: &dyn Fn(&str, &str) -> Option<f32>,
) -> Result<SearchOutput> {
    let started = Instant::now();
    if preds.runs.is_empty() {
        bail!("no stored predictions; run a benchmark first");
    }
    req.validate()?;
    let mut names: Vec<String> = if req.models.is_empty() {
        let mut v: Vec<String> = Vec::new();
        for r in &preds.runs {
            if !v.contains(&r.model) {
                v.push(r.model.clone());
            }
        }
        v
    } else {
        req.models.clone()
    };
    // One search per model: `a,b,a` and `YOLO` + `yolo` are the same model (first spelling wins).
    let mut seen = std::collections::HashSet::new();
    names.retain(|n| seen.insert(crate::registry::normalize_name(n)));
    let sets: HashMap<&str, &ImageSetInfo> = results
        .image_sets
        .iter()
        .map(|s| (s.id.as_str(), s))
        .collect();
    let mut out = SearchOutput {
        results: Vec::new(),
        errors: Vec::new(),
        elapsed_ms: 0.0,
    };
    for name in &names {
        if preds.runs_of(name).is_empty() {
            out.errors.push(format!(
                "{name}: no stored predictions; run a benchmark of this model first"
            ));
            continue;
        }
        let recommended = results.find(name).and_then(|m| m.recommended.as_deref());
        let run = match preds.run_for(name, req.device.as_deref(), recommended) {
            Ok(r) => r,
            Err(e) => {
                out.errors.push(format!("{name}: {e}"));
                continue;
            }
        };
        match search_run(run, &sets, req, current(&run.model, &run.device)) {
            Ok(mut r) => {
                r.preds_capped_images = capped_of(results, run);
                out.results.push(r);
            }
            Err(e) => out.errors.push(format!("{name}: {e:#}")),
        }
    }
    out.elapsed_ms = started.elapsed().as_secs_f64() * 1e3;
    Ok(out)
}

/// The pseudo ground truth of `set` is the detections of `model` (B10): never scored on it.
fn own_labels(set: &ImageSetInfo, model: &str) -> bool {
    matches!(&set.ground_truth, GroundTruth::Pseudo(r) if super::is_reference(r, model))
}

/// (set, image info, eval input, scored classes the set annotates) of one stored image.
type Input<'a> = (&'a ImageSetInfo, &'a ImageInfo, EvalImage, Vec<String>);

/// The scored images of a stored run matching the request's datasets and tags, restricted to
/// the `wanted` classes.
fn scored_inputs<'a>(
    run: &StoredRun,
    sets: &HashMap<&str, &'a ImageSetInfo>,
    map: &ClassMap,
    req: &SearchRequest,
    wanted: &[String],
) -> Vec<Input<'a>> {
    let mut inputs: Vec<Input<'a>> = Vec::new();
    for (k, img) in run.images.iter().enumerate() {
        if !req.datasets.is_empty() && !req.datasets.contains(&img.set) {
            continue;
        }
        let Some(set) = sets.get(img.set.as_str()).copied() else {
            continue;
        };
        if own_labels(set, &run.model) {
            continue;
        }
        let Some(info) = set.images.iter().find(|i| i.file == img.file) else {
            continue;
        };
        if !req.tags.iter().all(|t| info.tags.iter().any(|x| x == t)) {
            continue;
        }
        let Some(gt) = &info.objects else { continue };
        let (_, mut eval, allowed) =
            super::eval_input(map, set.scored_labels.as_deref(), gt, &run.preds(k));
        eval.gt.retain(|g| wanted.contains(&g.label));
        eval.preds.retain(|p| wanted.contains(&p.label));
        if let Some(a) = &mut eval.annotated {
            a.retain(|c| wanted.contains(c));
        }
        let mut fc = super::frame_classes(map, allowed.as_deref());
        fc.retain(|c| wanted.contains(c));
        inputs.push((set, info, eval, fc));
    }
    inputs
}

/// The inputs of the overall score: those with real ground truth, else every input; `true`
/// when that is pseudo ground truth (relative). The run's own advice chooses its images the
/// same way, which `points_at`'s `at_run` relies on.
fn chosen_inputs(inputs: &[Input<'_>]) -> (Vec<usize>, bool) {
    let real: Vec<usize> = inputs
        .iter()
        .enumerate()
        .filter(|(_, i)| i.0.ground_truth.is_real())
        .map(|(k, _)| k)
        .collect();
    if real.is_empty() {
        ((0..inputs.len()).collect(), true)
    } else {
        (real, false)
    }
}

/// The indexes of `inputs` per dataset, the datasets in the order they first appear.
fn by_set<'a>(inputs: &[Input<'a>]) -> Vec<(&'a ImageSetInfo, Vec<usize>)> {
    let mut out: Vec<(&'a ImageSetInfo, Vec<usize>)> = Vec::new();
    for (k, (set, _, _, _)) in inputs.iter().enumerate() {
        match out.iter_mut().find(|(s, _)| s.id == set.id) {
            Some((_, ks)) => ks.push(k),
            None => out.push((set, vec![k])),
        }
    }
    out
}

/// A stored run evaluated at one threshold, grouped like the run's own threshold sweep (see
/// [`super::threshold::ThresholdAdvice`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PointsAt {
    /// Over the images of the overall score (real ground truth, else all).
    pub overall: ThresholdPoint,
    /// Overall at the run's configured threshold: equal to the advice's `configured` when the
    /// stored predictions and ground truth are the ones the run scored.
    pub at_run: ThresholdPoint,
    /// Per dataset id, per tag ([`super::threshold::SWEEP_TAGS`] and
    /// [`super::threshold::SMALL_KEY`]) and per class.
    pub by_dataset: HashMap<String, ThresholdPoint>,
    pub by_tag: HashMap<String, ThresholdPoint>,
    pub per_class: HashMap<String, ThresholdPoint>,
}

/// The exact counts of a stored run at `t` (every class, every dataset, IoU 0.5; ground truth
/// from `image_sets` of the results), overall and per group. None when nothing of the run is
/// scored.
pub fn points_at(image_sets: &[ImageSetInfo], run: &StoredRun, t: f32) -> Option<PointsAt> {
    use super::threshold::{SMALL_KEY, SWEEP_TAGS};
    let sets: HashMap<&str, &ImageSetInfo> =
        image_sets.iter().map(|s| (s.id.as_str(), s)).collect();
    let map = ClassMap::for_model(&run.classes);
    let wanted = map.classes.clone();
    let inputs = scored_inputs(run, &sets, &map, &SearchRequest::default(), &wanted);
    if inputs.is_empty() {
        return None;
    }
    let matched: Vec<SweepImage> = inputs
        .iter()
        .map(|(_, _, e, fc)| SweepImage::of(e).with_frames(e, fc))
        .collect();
    let (chosen, _) = chosen_inputs(&inputs);
    let refs =
        |ks: &[usize]| -> Vec<&SweepImage> { ks.iter().filter_map(|&k| matched.get(k)).collect() };
    let overall = Breakpoints::new(&refs(&chosen), SweepScope::All);
    let mut by_dataset = HashMap::new();
    for (s, ks) in by_set(&inputs) {
        let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
        by_dataset.insert(s.id.clone(), bp.point_at(t));
    }
    let mut by_tag = HashMap::new();
    for tag in SWEEP_TAGS {
        let ks: Vec<usize> = chosen
            .iter()
            .copied()
            .filter(|&k| {
                inputs
                    .get(k)
                    .is_some_and(|i| super::images::in_split(&i.1.tags, i.1.scene, tag))
            })
            .collect();
        if !ks.is_empty() {
            let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
            by_tag.insert(tag.to_string(), bp.point_at(t));
        }
    }
    let small = Breakpoints::new(&refs(&chosen), SweepScope::Small);
    if small.npos > 0 {
        by_tag.insert(SMALL_KEY.to_string(), small.point_at(t));
    }
    let per_class = wanted
        .iter()
        .map(|c| (c, Breakpoints::new(&refs(&chosen), SweepScope::Class(c))))
        .filter(|(_, bp)| bp.npos > 0)
        .map(|(c, bp)| (c.clone(), bp.point_at(t)))
        .collect();
    Some(PointsAt {
        overall: overall.point_at(t),
        at_run: overall.point_at(run.configured),
        by_dataset,
        by_tag,
        per_class,
    })
}

/// The exact best threshold for `objective` over every scored image of a stored run (the
/// run's own overall curve, IoU 0.5): what a run with that objective would have picked. None
/// when nothing of the run is scored or the objective has no pick.
pub(crate) fn exact_overall_pick(
    image_sets: &[ImageSetInfo],
    run: &StoredRun,
    objective: Objective,
) -> Option<Pick> {
    let sets: HashMap<&str, &ImageSetInfo> =
        image_sets.iter().map(|s| (s.id.as_str(), s)).collect();
    let req = SearchRequest {
        objective,
        ..SearchRequest::default()
    };
    search_run(run, &sets, &req, None).ok()?.best
}

/// Search one stored run.
fn search_run(
    run: &StoredRun,
    sets: &HashMap<&str, &ImageSetInfo>,
    req: &SearchRequest,
    current: Option<f32>,
) -> Result<SearchResult> {
    let map = ClassMap::for_model(&run.classes);
    let wanted = wanted_classes(&map, &req.classes)?;
    let inputs = scored_inputs(run, sets, &map, req, &wanted);
    if inputs.is_empty() {
        let own = run.images.iter().any(|i| {
            (req.datasets.is_empty() || req.datasets.contains(&i.set))
                && sets
                    .get(i.set.as_str())
                    .is_some_and(|s| own_labels(s, &run.model))
        });
        if own {
            bail!(
                "the labels of these images are its own detections (the pseudo-ground-truth \
                 reference): it is not scored against itself"
            );
        }
        bail!("no scored images match these filters");
    }
    let (chosen, relative) = chosen_inputs(&inputs);
    let matched: Vec<SweepImage> = inputs
        .iter()
        .map(|(_, _, e, fc)| SweepImage::with_iou(e, req.iou).with_frames(e, fc))
        .collect();
    let roc_of = |ks: &[usize], classes: &[String], points: usize| {
        FrameRoc::of(
            ks.iter()
                .filter_map(|&k| matched.get(k))
                .flat_map(|m| m.frames.iter()),
            classes,
            points,
        )
    };
    let refs =
        |ks: &[usize]| -> Vec<&SweepImage> { ks.iter().filter_map(|&k| matched.get(k)).collect() };
    let overall = Breakpoints::new(&refs(&chosen), SweepScope::All);
    if overall.npos == 0 {
        bail!("no ground-truth objects of these classes in the matching images");
    }
    // The threshold configured now (the run's when the config has none for the model).
    let now = current.unwrap_or(run.configured);
    // A pick on pseudo ground truth is marked so it is never applied (B10).
    let fit = |bp: &Breakpoints, o: Objective, relative: bool| {
        exact_pick(bp, o).map(|p| Pick { relative, ..p })
    };
    let group = |key: &str, bp: &Breakpoints, relative: bool, roc_auc: Option<f64>| GroupPick {
        key: key.to_string(),
        images: bp.images,
        gt: bp.npos,
        relative,
        configured: bp.point_at(run.configured),
        best: fit(bp, req.objective, relative),
        roc_auc,
        now: Some(bp.point_at(now)),
    };
    let mut by_dataset = Vec::new();
    for (s, ks) in by_set(&inputs) {
        let bp = Breakpoints::new(&refs(&ks), SweepScope::All);
        if bp.npos > 0 {
            let auc = roc_of(&ks, &wanted, 0).auc;
            by_dataset.push(group(&s.id, &bp, !s.ground_truth.is_real(), auc));
        }
    }
    let roc = roc_of(&chosen, &wanted, ROC_POINTS);
    let per_class = wanted
        .iter()
        .map(|c| (c, Breakpoints::new(&refs(&chosen), SweepScope::Class(c))))
        .filter(|(_, bp)| bp.npos > 0)
        .map(|(c, bp)| group(c, &bp, relative, roc.class_auc(c)))
        .collect();
    let ground_truth = ground_truth_desc(&inputs, &chosen, relative);
    Ok(SearchResult {
        model: run.model.clone(),
        device: run.device.clone(),
        objective: req.objective.to_string(),
        iou: req.iou,
        ground_truth,
        relative,
        images: overall.images,
        gt: overall.npos,
        classes: wanted.clone(),
        configured: overall.point_at(run.configured),
        now: overall.point_at(now),
        current: current
            .filter(|c| (c - run.configured).abs() > 1e-6)
            .map(|c| overall.point_at(c)),
        best: fit(&overall, req.objective, relative),
        alternatives: Objective::STANDARD
            .iter()
            .filter_map(|o| fit(&overall, *o, relative))
            .collect(),
        grid: SWEEP_THRESHOLDS
            .iter()
            .map(|&t| overall.point_at(t))
            .collect(),
        exact: overall.decimated(SEARCH_EXACT_POINTS),
        by_dataset,
        per_class,
        roc: (roc.positives + roc.negatives > 0).then_some(roc),
        preds_capped_images: 0,
    })
}

/// The scored classes of `map` a search is limited to: `requested` (any label naming a scored
/// class, deduplicated), else every scored class.
fn wanted_classes(map: &ClassMap, requested: &[String]) -> Result<Vec<String>> {
    if requested.is_empty() {
        return Ok(map.classes.clone());
    }
    let mut v = Vec::new();
    for c in requested {
        let class = map.scored_class(c).with_context(|| {
            format!(
                "class '{c}' is not scored for this model (scored: {})",
                map.classes.join(", ")
            )
        })?;
        if !v.contains(class) {
            v.push(class.clone());
        }
    }
    Ok(v)
}

/// [`SearchResult::ground_truth`] of the `chosen` inputs.
fn ground_truth_desc(inputs: &[Input], chosen: &[usize], relative: bool) -> String {
    if relative {
        super::images::relative_desc(chosen.iter().filter_map(|&k| {
            match &inputs.get(k)?.0.ground_truth {
                GroundTruth::Pseudo(r) => Some(r.clone()),
                _ => None,
            }
        }))
    } else {
        "ground truth".to_string()
    }
}

/// CSV of the search summary (the `configured` columns at the threshold configured now) and
/// each model's 0.05 grid.
pub fn to_csv(out: &SearchOutput) -> String {
    let f = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.4}"));
    let ft = |p: Option<&ThresholdPoint>| p.and_then(|p| p.frame).and_then(|f| f.tpr);
    let ff = |p: Option<&ThresholdPoint>| p.and_then(|p| p.frame).and_then(|f| f.fpr);
    let mut s = String::from(
        "model,device,objective,configured,configured_precision,configured_recall,configured_f1,best,best_precision,best_recall,best_f1,f1_gain,roc_auc,roc_auc_micro,configured_frame_tpr,configured_frame_fpr,best_frame_tpr,best_frame_fpr\n",
    );
    for r in &out.results {
        let b = r.best.as_ref();
        let roc = r.roc.as_ref();
        s.push_str(&format!(
            "{},{},{},{:.2},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
            csv_field(&r.model),
            csv_field(&r.device),
            csv_field(&r.objective),
            r.now.threshold,
            f(r.now.precision),
            f(r.now.recall),
            f(r.now.f1),
            b.map_or(String::new(), |b| format!("{:.2}", b.threshold)),
            f(b.and_then(|b| b.point.precision)),
            f(b.and_then(|b| b.point.recall)),
            f(b.and_then(|b| b.point.f1)),
            f(b.and_then(|b| Some(b.point.f1? - r.now.f1?))),
            f(roc.and_then(|x| x.auc)),
            f(roc.and_then(|x| x.micro_auc)),
            f(ft(Some(&r.now))),
            f(ff(Some(&r.now))),
            f(ft(b.map(|b| &b.point))),
            f(ff(b.map(|b| &b.point))),
        ));
    }
    s.push_str(
        "\nmodel,threshold,tp,fp,fn,precision,recall,f1,f2,fp_per_image,frame_tpr,frame_fpr\n",
    );
    for r in &out.results {
        for p in &r.grid {
            s.push_str(&format!(
                "{},{:.2},{},{},{},{},{},{},{},{:.4},{},{}\n",
                csv_field(&r.model),
                p.threshold,
                p.counts.tp,
                p.counts.fp,
                p.counts.fn_,
                f(p.precision),
                f(p.recall),
                f(p.f1),
                f(p.f2),
                p.fp_per_image,
                f(ft(Some(p))),
                f(ff(Some(p))),
            ));
        }
    }
    s.push_str("\nmodel,class,positive_frames,negative_frames,roc_auc\n");
    for r in &out.results {
        for c in r.roc.iter().flat_map(|x| &x.per_class) {
            s.push_str(&format!(
                "{},{},{},{},{}\n",
                csv_field(&r.model),
                csv_field(&c.class),
                c.positives,
                c.negatives,
                f(c.auc)
            ));
        }
    }
    s
}

/// One CSV text field: quoted when it holds a separator or quote, and prefixed with `'` when a
/// spreadsheet would read it as a formula (`=`, `+`, `-`, `@`, tab or CR first).
fn csv_field(s: &str) -> String {
    let guarded;
    let s = if s.starts_with(['=', '+', '-', '@', '\t', '\r']) {
        guarded = format!("'{s}");
        guarded.as_str()
    } else {
        s
    };
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

#[cfg(test)]
pub(crate) mod tests;
