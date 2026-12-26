//! The stored predictions of the benchmark's runs ([`StoredPreds`], [`PREDS_FILE`] beside
//! `benchmark.json`): the file's format, its lenient streamed read and its cache, the merge and
//! save after a run ([`save_beside`]), and which stored run of a model is opened
//! ([`StoredPreds::run_for`]).

use super::{CACHE_IDLE, FileStamp, IdleCache, file_stamp};
use crate::benchmark::metrics::PredBox;
use crate::benchmark::report::{BenchmarkResults, ModelResult};
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// File name of the stored predictions, beside `benchmark.json`.
pub(crate) const PREDS_FILE: &str = "benchmark-preds.json";

/// Stored predictions per image of one run at most, the most confident ones (BQ-04: high-recall
/// models at the evaluation threshold can make hundreds of boxes per image). A search at a
/// threshold above an image's most confident dropped prediction sees exactly what was scored.
pub(crate) const MAX_STORED_PREDS_PER_IMAGE: usize = 100;

/// How many images of `eval_preds` (a run's scored predictions per image) have more than
/// [`MAX_STORED_PREDS_PER_IMAGE`]: [`super::super::RunResult::preds_capped_images`] (B12).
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
    pub window: Option<super::super::metrics::Window>,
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
                Some(super::super::metrics::Window { after, until }),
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
    /// Its cross-validation group ([`super::super::report::ImageInfo::group`]: the camera day on "Your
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
    pub fn of(m: &ModelResult, device: &str, run: &super::super::RunResult) -> Option<Self> {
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
            eval_confidence: super::super::EVAL_CONFIDENCE.min(acc.threshold),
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
    /// entry drops only that run (the rule of [`super::super::report::parse_lenient`]). Streamed from
    /// the file: one run entry is held as JSON at a time, never the whole text or its tree.
    pub fn load_with_warnings(path: &Path) -> Result<(Option<Self>, Vec<String>)> {
        Self::load_counted(path).map(|l| (l.value, l.warnings))
    }

    /// [`Self::load_with_warnings`] with the count of runs dropped. The open is retried
    /// ([`crate::json_aside::open_retrying`]); a file that cannot be opened, or whose read fails
    /// part-way (a serde error that is an I/O error), is unreadable
    /// (`report::load::Unreadable`: never set aside), not damaged (QA-032).
    pub(in crate::benchmark) fn load_counted(
        path: &Path,
    ) -> Result<super::super::report::Load<Self>> {
        let file = match crate::json_aside::open_retrying(path) {
            Ok(Some(f)) => f,
            Ok(None) => {
                return Ok(super::super::report::Load {
                    value: None,
                    warnings: Vec::new(),
                    dropped: 0,
                });
            }
            Err(e) => return Err(super::super::report::unreadable(path, e)),
        };
        let mut de = serde_json::Deserializer::from_reader(std::io::BufReader::new(file));
        let parsed = match serde::de::Deserializer::deserialize_map(&mut de, lenient::FileVisitor)
            .and_then(|v| de.end().map(|()| v))
        {
            Ok(p) => p,
            Err(e) if e.is_io() => {
                return Err(super::super::report::unreadable(
                    path,
                    std::io::Error::from(e),
                ));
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
        Ok(super::super::report::Load {
            value: Some(Self { version, runs }),
            warnings,
            dropped: count,
        })
    }

    /// Compact JSON through a temporary file of its own and a rename
    /// ([`super::super::results_io::write_atomic`]).
    pub fn save(&self, path: &Path) -> Result<()> {
        let text = serde_json::to_string(self)?;
        super::super::results_io::write_atomic(path, text.as_bytes())
    }

    /// The previous runs of models still in `merged` and not re-run in `new`, plus the runs of
    /// `new` (like [`BenchmarkResults::merge`]).
    pub fn merge(previous: Option<Self>, merged: &BenchmarkResults, new: &[ModelResult]) -> Self {
        Self::merge_refs(previous, merged, &new.iter().collect::<Vec<_>>())
    }

    /// [`Self::merge`] of results that stay where they are (a run's, inside `merged`).
    fn merge_refs(previous: Option<Self>, merged: &BenchmarkResults, new: &[&ModelResult]) -> Self {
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
    /// a CPU reference device ([`super::super::REFERENCE_DEVICES`]), else the first stored run.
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
        let reference = super::super::REFERENCE_DEVICES.map(|d| d.to_string());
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
/// [`super::super::report::parse_lenient`] does for a text read whole. Other keys are skipped.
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

/// What [`save_beside`] did.
#[derive(Debug, Default)]
pub(crate) struct Beside {
    /// The predictions of this run are in the file.
    pub saved: bool,
    /// Also logged.
    pub warnings: Vec<String>,
}

/// Merge the predictions of `new` into the file beside `results_file`. Does not fail the
/// benchmark: what went wrong is in the warnings. Through [`super::super::report::load_or_move_aside`]:
/// a file that does not load is set aside (`<name>.bad-<timestamp>`) rather than overwritten, one
/// whose runs were dropped is first copied aside whole, and one that cannot be read is left
/// alone; in those failures nothing is saved.
pub(crate) fn save_beside(
    results_file: &Path,
    merged: &BenchmarkResults,
    new: &[&ModelResult],
) -> Beside {
    let path = results_file
        .parent()
        .map(|d| d.join(PREDS_FILE))
        .unwrap_or_else(|| PathBuf::from(PREDS_FILE));
    let (prev, mut warnings) =
        match super::super::report::load_or_move_aside(&path, StoredPreds::load_counted) {
            Ok(x) => x,
            Err(e) => {
                let w = format!("stored predictions not saved: {e:#}");
                tracing::warn!("{w}");
                return Beside {
                    saved: false,
                    warnings: vec![w],
                };
            }
        };
    let end = StoredPreds::merge_refs(prev, merged, new).save(&path);
    if let Err(e) = &end {
        let w = format!("saving the stored predictions: {e:#}");
        tracing::warn!("{w}");
        warnings.push(w);
    }
    Beside {
        saved: end.is_ok(),
        warnings,
    }
}

#[cfg(test)]
mod tests;
