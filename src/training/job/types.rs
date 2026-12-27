//! What a run is asked, reports and answers: [`TrainRequest`] and the [`TrainJob`] made of it, the
//! stages ([`TrainStage`]) and what each says on the way ([`TrainReport`]), the installed model
//! ([`TrainOutput`]) with its scores ([`BenchSummary`], [`Baseline`]), the end of a run ([`RunOutcome`],
//! [`TrainError`]), and [`Hooks`], what the caller does for it. Several of these are stored (`runs.json`):
//! the order of their fields is the order in the file.

use super::*;

/// Stages of a run, in order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainStage {
    Setup,
    SelfCheck,
    Weights,
    Dataset,
    Train,
    Install,
    Register,
    Benchmark,
}

impl TrainStage {
    pub const ALL: [TrainStage; 8] = [
        TrainStage::Setup,
        TrainStage::SelfCheck,
        TrainStage::Weights,
        TrainStage::Dataset,
        TrainStage::Train,
        TrainStage::Install,
        TrainStage::Register,
        TrainStage::Benchmark,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            TrainStage::Setup => "setting up the training environment",
            TrainStage::SelfCheck => "checking PyTorch and the GPU",
            TrainStage::Weights => "downloading the base weights",
            TrainStage::Dataset => "assembling the dataset",
            TrainStage::Train => "training",
            TrainStage::Install => "installing the model files",
            TrainStage::Register => "adding the model to the config",
            TrainStage::Benchmark => "benchmarking on the held-out frames",
        }
    }

    /// 1-based position.
    pub fn number(self) -> usize {
        TrainStage::ALL.iter().position(|s| *s == self).unwrap_or(0) + 1
    }

    /// `[start, end)` of the overall percent.
    const fn span(self) -> (u8, u8) {
        match self {
            TrainStage::Setup => (0, 12),
            TrainStage::SelfCheck => (12, 14),
            TrainStage::Weights => (14, 18),
            TrainStage::Dataset => (18, 20),
            TrainStage::Train => (20, 92),
            TrainStage::Install => (92, 93),
            TrainStage::Register => (93, 94),
            TrainStage::Benchmark => (94, 100),
        }
    }

    /// Overall percent when this stage is `pct` percent done.
    pub fn overall(self, pct: u8) -> u8 {
        let (a, b) = self.span();
        let p = u32::from(pct.min(100));
        a + u8::try_from(u32::from(b - a) * p / 100).unwrap_or(b - a)
    }
}

/// What to train on what.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainRequest {
    pub recipe: TrainRecipe,
    /// Review export folders.
    pub datasets: Vec<PathBuf>,
    /// Mix in the pinned public night subset (`train-data:lila-night`).
    #[serde(default)]
    pub include_public: bool,
    #[serde(default)]
    pub scene: SceneFilter,
    /// The model's classes in head order; None = every class of the datasets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub classes: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rename: BTreeMap<String, String>,
    /// Built-in benchmark sets to run besides the held-out frames (`nir-night`, `exdark-ir`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub benchmark_sets: Vec<String>,
    /// Devices the benchmark at the end runs on, one after the other (canonical specs); empty =
    /// the one device the model would load on (its device, `auto` resolved).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub benchmark_devices: Vec<String>,
    /// Downloads over the large-download limit are allowed (`--allow-large`, the page's
    /// confirmation, or `allow_large_downloads`; [`super::super::plan_job`] folds the config in). Gates
    /// the public night subset ([`super::super::check_public_download`]).
    #[serde(default)]
    pub allow_large: bool,
    /// Folder the finished model is installed in; None = the models folder. [`super::super::plan_job`]
    /// resolves a relative one against the data root (absolute in a queued job).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub install_dir: Option<PathBuf>,
    /// The GPU to train on (`cuda:N`; None = the automatic pick, [`super::super::Capability::for_gpu`]).
    /// [`super::super::plan_job`] stores the canonical device of the chosen GPU.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// What a train / valid frame with a box of an untrained label becomes.
    #[serde(default)]
    pub excluded: dataset::Excluded,
    /// Balance the training frames (step 7 of [`dataset::plan()`]); off by default.
    #[serde(default, skip_serializing_if = "dataset::Balance::is_off")]
    pub balance: dataset::Balance,
    /// Runs queued together to be compared (one per scene filter x model): the first run's id
    /// stamp ([`super::super::compare`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compare_group: Option<String>,
    /// The trainer's seed of a repeat ("Repeat with N seeds"); None = the options' seed. The
    /// dataset assembly keeps `options.seed`, so every repeat trains on the same frames.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub train_seed: Option<u64>,
    /// Start even when the memory commit check would refuse ([`crate::training::commit::gate`]):
    /// "Start anyway" / `--ignore-memory-check`. Kept with the queued job, never in the config.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore_memory_check: bool,
}

impl TrainRequest {
    /// The seed handed to the trainer: the repeat's own, else `assembly_seed`.
    pub fn trainer_seed(&self, assembly_seed: u64) -> u64 {
        self.train_seed.unwrap_or(assembly_seed)
    }
}

/// Data loader workers of a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Workers {
    /// [`super::super::workers_now`] when training starts (the free commit then, not when queued).
    Auto,
    /// This many (`training.workers`).
    Fixed(u32),
}

/// One queued run.
#[derive(Debug, Clone)]
pub struct TrainJob {
    pub id: String,
    pub request: TrainRequest,
    /// The trained model's name (`<install dir>/<name>.onnx`, `/v1/vision/custom/<name>`).
    pub name: String,
    pub paths: TrainPaths,
    /// `<training dir>/<id>`: the prepared dataset, the log, the held-out set.
    pub run_dir: PathBuf,
    pub platform: Platform,
    pub accelerator: Accelerator,
    pub options: dataset::Options,
    /// Data root (the public subset installs under it).
    pub root: PathBuf,
    pub timeout: Duration,
    /// Data loader workers (`--workers`): sized when training starts, or forced by
    /// `training.workers`.
    pub workers: Workers,
    /// Earlier runs [`Workers::Auto`] learns from ([`super::super::workers::learned`]): filled by the
    /// queue when the run starts (the records of `runs.json` with resources), empty = the limit.
    pub past_runs: Vec<super::super::service::RunRecord>,
    /// Keep the checkpoints (`<run>/work`) after the run.
    pub keep_work: bool,
    /// Export this failed run's checkpoint instead of training ([`super::super::retry::plan_retry`]).
    pub export_only: Option<ExportRetry>,
    /// The memory commit a run can take now ([`super::super::commit::now`]; tests fake it), checked
    /// before the run's first Python process ([`super::super::trainer_commit_need`]). A dataset check's
    /// fold runs get [`super::super::commit::checked_already`]: the check judged that need before its
    /// first fold. An export retry is not checked (it trains nothing).
    pub headroom: fn() -> Option<super::super::commit::Headroom>,
    /// Dataset folders (`<run>/data`) of the other runs of this run's comparison group that
    /// started before it ([`super::super::service::group_data_dirs`], filled by the queue when it starts
    /// the run): the first whose plan is the same lends its images as hard links
    /// ([`dataset::write_reusing`]). Empty = every image is written from its source.
    pub reuse_from: Vec<PathBuf>,
}

/// A failed run to export again: what the run itself no longer tells.
#[derive(Debug, Clone, PartialEq)]
pub struct ExportRetry {
    /// `train_model.py --export-only` ([`super::super::retry::best_checkpoint`]).
    pub checkpoint: PathBuf,
    /// What the ledger says that checkpoint is ([`super::super::ledger`]), compared again just before the
    /// script loads it. Filled by the queue ([`super::super::service::TrainingService::enqueue_retry`]);
    /// None is refused.
    pub kept: Option<super::super::ledger::Checkpoint>,
    /// Time the training took, for the provenance (the script reports the export's).
    pub train_seconds: Option<f64>,
    /// What it trained on, for the provenance (the export runs on the CPU).
    pub device: String,
}

impl TrainJob {
    /// Where the model is installed: the request's `install_dir`, else the models folder.
    pub fn install_dir(&self) -> &Path {
        self.request
            .install_dir
            .as_deref()
            .unwrap_or(&self.paths.export.models)
    }
}

/// What a run reports.
#[derive(Debug)]
pub enum TrainReport<'a> {
    Stage {
        stage: TrainStage,
        percent: u8,
        detail: &'a str,
    },
    Line(&'a str),
    Progress(&'a TrainProgress),
    Prepared(&'a Prepared),
    /// The trainer ran out of GPU memory early and the run restarts at this batch
    /// ([`OOM_RETRIES`]); the run record keeps the batch it finishes with.
    Batch(u32),
    /// The model is in the install folder: the record names it before anything else can fail.
    Installed(&'a TrainOutput),
    /// [`Hooks::register`] added it to the config; its message.
    Registered(&'a str),
    /// What the training stage used (sent once it ends, also when it failed).
    Resources(&'a super::super::workers::RunResources),
}

/// The installed model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainOutput {
    pub name: String,
    pub onnx: PathBuf,
    pub yaml: PathBuf,
    pub provenance: PathBuf,
    pub family: ModelFamilyKind,
    pub classes: Vec<String>,
    pub license: String,
    /// The held-out benchmark set (`dir:<path>`).
    pub heldout: Option<PathBuf>,
    pub device: String,
    pub train_seconds: f64,
}

/// A benchmark of a trained model (from `benchmark.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct BenchSummary {
    pub datasets: Vec<String>,
    pub device: Option<String>,
    /// Total time per image (p50), ms.
    pub ms_p50: Option<f64>,
    /// AP50 over every class of the model when the sets annotate others (the benchmark's
    /// `all_classes`), else over the scored CCTV classes ([`super::super::bench::summarize`]).
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub images: usize,
    /// The confidence threshold the alerting figures below were measured at (the benchmark's
    /// configured threshold for the model).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f32>,
    /// Recall of `person` at `threshold`, IoU 0.5 (`benchmark::metrics::AlertStats`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_recall: Option<f64>,
    /// Recall of vehicles at `threshold`, car/truck/bus/vehicle merged into one class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vehicle_recall: Option<f64>,
    /// Benchmarked frames without any scored object.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frames: Option<usize>,
    /// Of `empty_frames`, those with a detection at or above `threshold` (false alerts).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub empty_frame_alerts: Option<usize>,
    /// AP on the held-out frames per scene: `day`, `night`, `ir`, and `all` (every held-out
    /// frame) ([`super::super::bench::summarize`]).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_scene: BTreeMap<String, SceneAp>,
    /// AP on the held-out frames of the scenes the run trained on (its headline).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub in_scope: Option<SceneAp>,
    /// [`dataset::Plan::heldout_fingerprint`] of the held-out set benchmarked; None for runs of
    /// older versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_fingerprint: Option<String>,
    /// The fingerprint of the held-out images scored, with their labels at the benchmark
    /// ([`crate::benchmark::report::ModelResult::label_prints`]). `heldout_fingerprint` names the
    /// whole set: this one differs too where an image limit scored fewer of it. None for runs of
    /// versions before 0.3.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heldout_labels: Option<String>,
    /// [`crate::benchmark::report::ModelResult::trained_on_share`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trained_on_share: Option<f64>,
    /// The score on the held-out frames the Review queue picked at random
    /// ([`dataset::HELDOUT_RANDOM`]): nobody chose them, so it is the least biased score. None
    /// without such frames (and for runs of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub random: Option<SubsetScore>,
    /// The classes `ap50` / `ap50_95` average (`benchmark::metrics::ApBasis`: those with at
    /// least `MIN_CLASS_GT` objects, else every class with objects); None for runs of older
    /// versions, whose AP averaged every class with objects.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap_basis: Option<ApBasis>,
    /// Benchmarked frames without a person (a parked car does not make a frame "with an
    /// object" here) and, of those, the frames with a person detection at `threshold`: false
    /// person alerts (`benchmark::metrics::ClassAlerts`). None for runs of older versions and
    /// models without a `person` class.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_free_frames: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub person_false_alerts: Option<usize>,
    /// Recall per class on the held-out frames per scene, per camera and per camera in a scene
    /// ([`super::super::bench::summarize`], from the held-out manifest's own tags only). Empty for runs
    /// of older versions and without held-out frames.
    #[serde(default, skip_serializing_if = "RecallCells::is_empty")]
    pub recall_cells: RecallCells,
}

/// Recall per class of a trained model on its held-out frames, at the benchmark's threshold
/// ([`BenchSummary::threshold`], IoU 0.5), each cell with its integer counts (`gt` objects,
/// `missed` of them). Over every class of the model the held-out set scores (custom animals
/// included), classes with objects only. JSON:
///
/// ```json
/// {"by_scene": {"night": [{"class": "raccoon", "gt": 12, "missed": 5}],
///               "all": [...]},
///  "by_camera": {"back": [...]},
///  "by_camera_scene": [{"camera": "back", "scene": "night", "classes": [...]}]}
/// ```
///
/// `by_scene` is keyed `day` / `night` / `ir` / `all` (every held-out frame, `heldout:all`),
/// `by_camera` by camera over every scene; `by_camera_scene` is a list because a camera name may
/// hold any character (no joined key is unambiguous).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct RecallCells {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_scene: BTreeMap<String, Vec<ClassRecall>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub by_camera: BTreeMap<String, Vec<ClassRecall>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub by_camera_scene: Vec<CameraSceneRecall>,
}

impl RecallCells {
    pub fn is_empty(&self) -> bool {
        self.by_scene.is_empty() && self.by_camera.is_empty() && self.by_camera_scene.is_empty()
    }
}

/// The recall cells of one camera in one scene ([`RecallCells::by_camera_scene`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct CameraSceneRecall {
    pub camera: String,
    pub scene: String,
    pub classes: Vec<ClassRecall>,
}

/// The score on a tagged subset of the held-out frames ([`BenchSummary::random`]), from the
/// benchmark's per-tag breakdown: AP over the scored classes, recall at the benchmark's threshold
/// ([`BenchSummary::threshold`], IoU 0.5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SubsetScore {
    pub images: usize,
    /// Scored ground-truth objects.
    pub gt: usize,
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub recall: Option<f64>,
    /// The classes its AP averages (None for runs of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap_basis: Option<ApBasis>,
}

/// The current default model on the frames of a run's benchmark ([`Hooks::baseline`]): what the
/// new model's result is compared with on the Train tab.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Baseline {
    /// The default model; empty when the comparison failed before it was known.
    pub model: String,
    /// Its result; None = not compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<BenchSummary>,
    /// Why it was not compared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// [`super::super::bench::baseline_key`] of what was measured (model file, held-out set, devices,
    /// settings); None when it could not be told (and for runs of older versions): such a result
    /// is never reused.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key: Option<String>,
    /// The run of the same comparison group whose measurement this is, taken over because its
    /// key is equal ([`super::super::bench::reusable_baseline`]); None when measured for this run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reused_from: Option<String>,
}

/// AP of a subset of the held-out frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SceneAp {
    pub ap50: Option<f64>,
    pub ap50_95: Option<f64>,
    pub images: usize,
    /// The classes its AP averages (None for runs of older versions).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ap_basis: Option<ApBasis>,
}

/// What the caller does for a run.
pub trait Hooks: Send + Sync {
    /// Add the installed model to the config (the `add-model` code); returns a message.
    fn register(&self, out: &TrainOutput) -> Result<String>;
    /// Benchmark the model on its held-out set and `extra` built-in sets, on `devices` one after
    /// the other (empty = the device the model would load on).
    fn benchmark(
        &self,
        out: &TrainOutput,
        extra: &[String],
        devices: &[String],
        cancel: &AtomicBool,
    ) -> Result<Option<BenchSummary>>;
    /// Benchmark the current default model on the same sets and devices, its results kept under
    /// `run_dir` (never in `benchmark.json`). None = this caller does not compare (the CLI: no
    /// model is loaded there); a model that cannot be compared answers with a [`Baseline::note`].
    fn baseline(
        &self,
        _out: &TrainOutput,
        _extra: &[String],
        _devices: &[String],
        _run_dir: &Path,
        _cancel: &AtomicBool,
    ) -> Result<Option<Baseline>> {
        Ok(None)
    }
    /// Whether the config now has a model named `name` ([`crate::model::name::same_model_name`]).
    /// Checked when a run starts, before any GPU time (QA-101): the config can gain the name
    /// between the enqueue check and the start, and registration would then refuse the trained
    /// model. The default (tests, fold runs) knows no config.
    fn config_has_model(&self, _name: &str) -> bool {
        false
    }
}

/// Hooks that do nothing (tests, `--no-register`).
#[derive(Debug, Default, Clone, Copy)]
pub struct NoHooks;

impl Hooks for NoHooks {
    fn register(&self, out: &TrainOutput) -> Result<String> {
        Ok(format!("{} installed (not added to the config)", out.name))
    }
    fn benchmark(
        &self,
        _: &TrainOutput,
        _: &[String],
        _: &[String],
        _: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        Ok(None)
    }
}

/// A successful run.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RunOutcome {
    pub output: TrainOutput,
    pub prepared: Prepared,
    pub registered: String,
    pub benchmark: Option<BenchSummary>,
    pub benchmark_error: Option<String>,
    pub baseline: Option<Baseline>,
}

/// Why a run failed, and in which stage.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message}")]
pub struct TrainError {
    pub stage: Option<TrainStage>,
    pub message: String,
    pub cancelled: bool,
    /// The process's exit stopped it ([`super::run_training_or_exit`]): neither a failure of its own nor a
    /// cancel.
    pub interrupted: bool,
}
