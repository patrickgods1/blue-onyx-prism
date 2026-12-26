//! `blue-onyx-prism train ...`: what this machine can train (`capability`), estimates
//! (`estimate`), a dry run of the dataset assembly (`prepare`), one or several training runs in a
//! row (`run`), past runs (`list`), removing the training environment (`remove-env`), footage
//! import (`import`) and auto-labelling (`autolabel`, also the self-training re-label). One
//! `cmd_*` function per subcommand; the ones that queue jobs follow them through
//! [`follow::follow`] and print their own outcome.

mod follow;

#[cfg(test)]
use super::capability;
use super::capability::Capability;
use super::compare::{self, CompareRun};
use super::dataset::{self, Excluded, IgnoreMode, SceneFilter};
use super::estimate;
use super::job::{BenchSummary, Hooks, TrainJob, TrainOutput, TrainRequest};
use super::preflight;
use super::recipe::{self, Augment, TrainRecipe};
use super::service::{self, RunState, TrainingService};
use crate::config::Config;
use crate::resources::catalog;
use crate::resources::export::train::{self as env, TrainPaths};
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

#[derive(Debug, Clone, clap::Args)]
pub struct TrainArgs {
    #[command(subcommand)]
    pub command: TrainCommand,
}

#[derive(Debug, Clone, clap::Subcommand)]
pub enum TrainCommand {
    /// Show whether this machine can train, on which GPU, and which families and sizes fit.
    Capability {
        /// Print JSON.
        #[arg(long)]
        json: bool,
    },
    /// Estimate GPU memory and time of a run (rough constants, see docs/training/train.md "Estimates").
    Estimate {
        /// Model label: yolo26n, yolo11s, yolov8m, rfdetr-nano, rt-detrv2-s, dfine-s, ...
        #[arg(long)]
        model: String,
        /// Training images.
        #[arg(long, default_value_t = 1000)]
        images: usize,
        /// Epochs (default: the family's, config `training.epochs`).
        #[arg(long)]
        epochs: Option<u32>,
        /// Images per batch (default: 8).
        #[arg(long)]
        batch: Option<u32>,
        /// Square input size (default: the size's own, 640 for YOLO).
        #[arg(long)]
        imgsz: Option<u32>,
    },
    /// Assemble the dataset of a run without training (prints the counts and warnings).
    Prepare {
        #[command(flatten)]
        data: DataArgs,
        /// Output folder (must not exist or be empty).
        #[arg(long, required_unless_present = "dry_run")]
        out: Option<PathBuf>,
        /// Plan only: print the split and the balance report (images per epoch, boxes and frames
        /// per class, frames per scene, top cameras) and write nothing.
        #[arg(long)]
        dry_run: bool,
        /// With --public: allow downloading the public night subset (about 926 MB, over the
        /// 500 MB limit). Also config `allow_large_downloads`.
        #[arg(long)]
        allow_large: bool,
    },
    /// The classes of the datasets with their box counts per scene (day / night / ir).
    Classes(ClassesArgs),
    /// Train one model or several in a row, export, install, add to the config and benchmark.
    ///
    /// Several --scene values (or several --model x --scene) queue one run per scene, share a
    /// comparison group and are benchmarked on the same held-out frames; a table of AP per scene
    /// is printed at the end. With early stopping on (the default) --epochs is a cap: a run
    /// stops once the validation mAP (or --select-metric) has not improved for --patience epochs
    /// and exports its best checkpoint. To finish a run early while it trains, with a model of its
    /// best epoch, create the file `<run dir>/work/stop-request` (the run dir is under the
    /// training folder, see `train list`). Ctrl-C cancels all runs of the command instead: the one
    /// in training makes no model. With --keep-work its checkpoints stay, but Retry export takes
    /// only a failed run, not a cancelled one.
    Run(RunArgs),
    /// Import frames from a video, an image folder (Blue Iris clips / alerts), a video URL or
    /// pinned open footage into the dataset folder, queued for review.
    Import(ImportArgs),
    /// Propose boxes for dataset frames (MM-Grounding-DINO + RF-DETR L, checked by Qwen3-VL and
    /// SigLIP 2), or re-label them with a trained model (--with-model).
    Autolabel(AutolabelArgs),
    /// Check the overlapping boxes of the folder under review with RF-DETR L on a crop of each pair
    /// and write suggestions for you to confirm on the Review tab. It changes no box, status or
    /// reviewed time.
    Overlaps(OverlapsArgs),
    /// Check the reviewed frames of the folder under review with short throwaway fold models,
    /// each trained without whole camera days and run on them, and write suggestions for you to
    /// confirm on the Review tab (missing boxes, labels to verify, other classes) plus a report
    /// (<folder under review>/refine/report.json). It changes no box, status, config, model or
    /// training run. With --with-model, a quick check: a model trained here judges the reviewed
    /// frames it never trained or validated on, and nothing trains.
    Refine(RefineArgs),
    /// List the runs recorded in the training folder.
    List,
    /// Export a failed run's best checkpoint without training again, then install, add to the
    /// config and benchmark it. `train list` shows the run ids.
    RetryExport {
        /// The run's id.
        run: String,
        /// Install the model but do not add it to the config (and do not benchmark it).
        #[arg(long)]
        no_register: bool,
        /// Add the model to the config but do not benchmark it.
        #[arg(long)]
        no_benchmark: bool,
    },
    /// Delete the training environment (tools/train-env, its base weights and settings).
    RemoveEnv,
}

#[derive(Debug, Clone, clap::Args)]
pub struct RunArgs {
    /// Model label, repeatable (runs one after the other): yolo26n, yolo11s, yolov8m,
    /// rfdetr-nano, rt-detrv2-s, dfine-s, ...
    #[arg(long = "model", required = true)]
    pub models: Vec<String>,
    #[command(flatten)]
    pub data: Box<DataArgs>,
    /// Most epochs (default: the family's recommendation: YOLO 100, RF-DETR 100,
    /// RT-DETRv2 / D-FINE 80; config `training.epochs`).
    #[arg(long)]
    pub epochs: Option<u32>,
    /// Epochs without an improvement of the selected metric (--select-metric, mAP by
    /// default) before the run stops and keeps its best checkpoint; 0 = off (default: the
    /// family's recommendation: YOLO 15, others 10; config `training.patience`). At most
    /// --epochs.
    #[arg(long)]
    pub patience: Option<u32>,
    /// Images per batch (default: the largest the GPU fits by the estimate, at most 16).
    #[arg(long)]
    pub batch: Option<u32>,
    /// Square input size (default: the size's own, 640 for YOLO).
    #[arg(long)]
    pub imgsz: Option<u32>,
    /// Learning rate (default: config `training.lr`, else the family's: YOLO auto (the
    /// optimizer picks), RF-DETR 1e-4 (5e-5 under 1000 unique training frames), RT-DETRv2 /
    /// D-FINE 1e-4).
    #[arg(long)]
    pub lr: Option<f32>,
    /// Learning-rate schedule: cosine, linear or step (default: config
    /// `training.lr_schedule`, else the family's: YOLO linear (or cosine), RF-DETR cosine
    /// (or step), RT-DETRv2 / D-FINE cosine (or linear)).
    #[arg(long, value_parser = ["cosine", "linear", "step"])]
    pub lr_schedule: Option<String>,
    /// Final learning rate as a share of the starting one, 0-1 (default: config
    /// `training.lr_min_factor`, else the family's: YOLO 0.01, RF-DETR 0.1 (also its
    /// anneal's), RT-DETRv2 / D-FINE 0).
    #[arg(long)]
    pub lr_min_factor: Option<f32>,
    /// The metric the run optimizes: it picks the exported epoch and drives the convergence
    /// rule (default: config `training.select_metric`, else map). With a small validation
    /// split any choice but mAP is noisy; the held-out benchmark stays the number to trust.
    #[arg(long, value_parser = select_metric_arg())]
    pub select_metric: Option<recipe::SelectMetric>,
    /// RF-DETR multi-scale training: auto (on when the estimate fits batch 4 with it), on
    /// (rfdetr's default: batches up to ~1.4x the input size, about twice the memory) or off.
    #[arg(long, default_value = "auto", value_parser = ["auto", "on", "off"])]
    pub multi_scale: String,
    /// Night augmentation preset: darkness 0.5, noise 0.3, grayscale 0.5.
    #[arg(long)]
    pub night_aug: bool,
    /// Probability, 0-1, of the synthetic darkness augmentation per image (default: 0, or the
    /// --night-aug preset's).
    #[arg(long)]
    pub aug_dark: Option<f32>,
    /// Probability, 0-1, of the sensor noise augmentation per image (default: 0, or the
    /// --night-aug preset's).
    #[arg(long)]
    pub aug_noise: Option<f32>,
    /// Probability, 0-1, of the grayscale (IR-like) augmentation per image (default: 0, or the
    /// --night-aug preset's).
    #[arg(long)]
    pub aug_gray: Option<f32>,
    /// Repeat every run with N (1-3) different training seeds on the same frames; the
    /// runs form one comparison group and the Comparison card shows the spread. Differences
    /// of 2-3 mAP between seeds are noise.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u64).range(1..=3))]
    pub seeds: u64,
    /// Model name (only with one --model and one --scene; repeats get -s1, -s2; default <scene>-<model>-<stamp>:
    /// custom-, day-, night-, ...).
    #[arg(long)]
    pub name: Option<String>,
    /// Allow downloads over 500 MB: the training environment and, with --public, the public
    /// night subset (about 926 MB). Also config `allow_large_downloads`.
    #[arg(long)]
    pub allow_large: bool,
    /// Folder the model is installed in (default: the models folder; relative = under the
    /// data root). The config entry points at the file there.
    #[arg(long)]
    pub install_dir: Option<PathBuf>,
    /// GPU to train on, cuda:N (`train capability` lists the usable ones; default the one
    /// with the most memory). A GPU on another PyTorch build (cu126 / cu130) sets up that
    /// build's environment.
    #[arg(long)]
    pub gpu: Option<String>,
    /// Install the model but do not add it to the config (and do not benchmark it).
    #[arg(long)]
    pub no_register: bool,
    /// Do not benchmark the trained model.
    #[arg(long)]
    pub no_benchmark: bool,
    /// Built-in benchmark set to run besides the held-out frames, repeatable (nir-night,
    /// exdark-ir, ...).
    #[arg(long = "benchmark-set")]
    pub benchmark_sets: Vec<String>,
    /// Device to benchmark the trained model on, repeatable, run one after the other
    /// (ort:cuda:0, openvino:gpu.0, ...); default training.benchmark_devices, else the
    /// device the model would load on.
    #[arg(long = "benchmark-device")]
    pub benchmark_devices: Vec<String>,
    /// Keep the checkpoints in <run>/work.
    #[arg(long)]
    pub keep_work: bool,
    /// Start even when the memory commit check (Windows) would refuse a run: it may grow the
    /// paging file into the last 16 GB of its drive. It logs a warning, in train.log too.
    #[arg(long)]
    pub ignore_memory_check: bool,
    /// Print the trainer's output.
    #[arg(long)]
    pub verbose: bool,
}

/// `train import`.
#[derive(Debug, Clone, clap::Args)]
#[command(group(clap::ArgGroup::new("from").required(true).args(["path", "url", "dataset", "list_datasets"])))]
pub struct ImportArgs {
    /// Start even when the memory commit check (Windows) would refuse: the job may grow the
    /// paging file into the last 16 GB of its drive. It logs a warning and its summary says so.
    #[arg(long)]
    pub ignore_memory_check: bool,
    /// A video (.mp4 .mkv .avi .mov), an image, or a folder of them (Blue Iris clip and alert
    /// folders; .bvr clips must be exported to MP4 first).
    #[arg(long)]
    pub path: Option<PathBuf>,
    /// A video page or file URL (downloaded with yt-dlp; needs --license and --confirm-license).
    #[arg(long)]
    pub url: Option<String>,
    /// Pinned open footage (`meva-sample`: MEVA, CC BY 4.0).
    #[arg(long)]
    pub dataset: Option<String>,
    /// List the pinned footage and the imports so far.
    #[arg(long)]
    pub list_datasets: bool,
    /// Camera folder of the frames (default: from the file names, else `import`).
    #[arg(long)]
    pub camera: Option<String>,
    /// Frames to keep.
    #[arg(long, default_value_t = super::import::DEFAULT_FRAMES)]
    pub frames: usize,
    /// FFmpeg scene-change threshold (0..1; 0.01 = motion in a fixed camera, 0.3 = cuts).
    #[arg(long, default_value_t = super::import::DEFAULT_SCENE)]
    pub scene: f32,
    /// Most frames per second kept from scene changes (0 = no limit).
    #[arg(long, default_value_t = super::import::DEFAULT_MAX_FPS)]
    pub max_fps: f32,
    /// Keep one frame every this many seconds anyway (0 = off).
    #[arg(long, default_value_t = super::import::DEFAULT_EVERY_S)]
    pub every: f32,
    /// dHash bits at or below which two frames are duplicates.
    #[arg(long, default_value_t = crate::collect::config::DEFAULT_DEDUP_HAMMING)]
    pub dedup: u32,
    /// Seconds within which two frames of a camera can be duplicates (0 = any time).
    #[arg(long, default_value_t = super::import::DEFAULT_DEDUP_WINDOW_S)]
    pub dedup_window: f32,
    /// siglip (SigLIP 2 embeddings + k-center) or dhash (k-center on the dHashes, no Python for
    /// image folders).
    #[arg(long, default_value = "siglip", value_parser = parse_selection)]
    pub select: super::import::Selection,
    /// Do not share the frames out equally by scene (day / night / IR).
    #[arg(long)]
    pub no_balance: bool,
    /// The footage's licence (default for files: "own footage").
    #[arg(long, alias = "licence")]
    pub license: Option<String>,
    /// Confirm that you may use the footage for training under that licence.
    #[arg(long, alias = "confirm-licence")]
    pub confirm_license: bool,
    /// Most frames extracted from one video before the selection (the 20,000 candidate frames
    /// of an import are shared fairly by the cameras, their videos and the images; this caps one
    /// video's share).
    #[arg(long, default_value_t = super::import::DEFAULT_MAX_CANDIDATES)]
    pub max_candidates: usize,
    /// Videos extracted at the same time (0 = half the physical cores, 1 to 4).
    #[arg(long, default_value_t = 0)]
    pub workers: usize,
    /// Hardware video decoding: auto (D3D11VA on Windows, CUDA then VAAPI on Linux when PyAV's
    /// FFmpeg has it; software when not or when it fails; macOS decodes in software, where
    /// VideoToolbox measured slower) or off.
    #[arg(long, default_value = "auto", value_parser = parse_hwaccel)]
    pub hwaccel: super::import::HwAccel,
    /// Allow downloads over 500 MB (the training environment, SigLIP 2).
    #[arg(long)]
    pub allow_large: bool,
    /// Keep the extracted candidates (<training dir>/imports/<id>).
    #[arg(long)]
    pub keep_work: bool,
    /// Dataset folder the frames are written to (default collect.dir, the folder the Dataset and
    /// Review tabs show; relative = under the data root).
    #[arg(long)]
    pub out_dir: Option<PathBuf>,
    /// Auto-label the imported frames when the import finished (the labelers with their
    /// defaults; they need an NVIDIA GPU or Apple silicon). Not run when the import fails or
    /// writes no new frame.
    #[arg(long)]
    pub autolabel: bool,
    /// Auto-label the imported frames with this model instead (implies --autolabel): a
    /// configured model's name, local:<file> or a catalog model (see `train autolabel
    /// --with-model`).
    #[arg(long)]
    pub autolabel_with_model: Option<String>,
    /// After the auto-label: reject its pending boxes scoring below this (0.01..1) on the
    /// imported frames (kept as hard negatives, reason low_score).
    #[arg(long)]
    pub reject_below: Option<f32>,
    /// After the auto-label (and --reject-below): save the imported frames whose boxes are all
    /// `auto: accept` as reviewed.
    #[arg(long)]
    pub accept_auto: bool,
    /// When done: point the Review tab at --out-dir (collect.review_dir).
    #[arg(long)]
    pub review_folder: bool,
    /// Print the helper's output.
    #[arg(long)]
    pub verbose: bool,
}

/// What `train import` runs after the import ([`import_chain`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ImportChain {
    /// The auto-label run of the imported frames (its frames are set by
    /// [`super::autolabel::plan_after_import`]).
    pub autolabel: Option<super::autolabel::AutolabelRequest>,
    pub reject_below: Option<f32>,
    pub accept_auto: bool,
    pub review_folder: bool,
}

/// The follow-up options of `a`, checked: --reject-below and --accept-auto need the
/// auto-label, --review-folder needs --out-dir.
pub fn import_chain(a: &ImportArgs) -> Result<ImportChain> {
    use super::autolabel::{AutolabelRequest, FrameFilter};
    let autolabel = a.autolabel || a.autolabel_with_model.is_some();
    if !autolabel && a.reject_below.is_some() {
        bail!("--reject-below applies to the auto-label of the import; add --autolabel");
    }
    if !autolabel && a.accept_auto {
        bail!("--accept-auto applies to the auto-label of the import; add --autolabel");
    }
    if let Some(v) = a.reject_below
        && !(v.is_finite() && (0.01..=1.0).contains(&v))
    {
        bail!("--reject-below must be between 0.01 and 1, got {v}");
    }
    if a.review_folder && a.out_dir.is_none() {
        bail!(
            "--review-folder points the Review tab at the import's folder; give it with \
             --out-dir (the default folder is the dataset folder the page shows already)"
        );
    }
    let request = autolabel
        .then(|| {
            let mut r = AutolabelRequest::new(FrameFilter::default());
            r.with_model = a.autolabel_with_model.clone();
            r.allow_large = a.allow_large;
            r.ignore_memory_check = a.ignore_memory_check;
            r.validate().map(|()| r)
        })
        .transpose()?;
    Ok(ImportChain {
        autolabel: request,
        reject_below: a.reject_below,
        accept_auto: a.accept_auto,
        review_folder: a.review_folder,
    })
}

/// `train autolabel`.
#[derive(Debug, Clone, clap::Args)]
pub struct AutolabelArgs {
    /// Start even when the memory commit check (Windows) would refuse: the job may grow the
    /// paging file into the last 16 GB of its drive. It logs a warning and its summary says so.
    #[arg(long)]
    pub ignore_memory_check: bool,
    /// Which frames: key=value pairs, comma-separated: bucket, scene, camera, label, status
    /// (unreviewed | reviewed | skipped | any), source (queue | all), auto (review | accept |
    /// nothing | none | repeats | overlaps | both: frames in that auto-label state; overlaps =
    /// overlapping boxes a reviewer has not checked; both = a pending box two or more labelers
    /// found, most such boxes first), import (<id> | any), again=1 (also frames these labelers
    /// already looked at), limit (most frames, in queue order; default 200, at most 20000).
    /// --dry-run shows what a filter selects.
    #[arg(long, default_value = "")]
    pub frames: String,
    /// Only count the frames: how many match, how many this run takes after the limit, how many it
    /// leaves out, and a rough time. Needs no GPU, login or download, and writes nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// MM-Grounding-DINO size: tiny, base, large, or off.
    #[arg(long, default_value = "tiny")]
    pub gdino: String,
    /// SAM 3 in MM-Grounding-DINO's place (gated: request access and sign in first, see the
    /// Auto-label tab's SAM 3 panel). Its boxes always go to review. Not with --gdino or
    /// --with-model.
    #[arg(long, conflicts_with = "gdino")]
    pub sam3: bool,
    /// SAM 3's own score threshold before fusion, 0.01 to 1 (default 0.3). Higher means fewer
    /// boxes and missed faint objects. The frames' marker names the labelers, not this value, so
    /// a rerun at another threshold needs again=1 in --frames. Needs --sam3.
    #[arg(long, requires = "sam3")]
    pub sam3_threshold: Option<f32>,
    /// Do not run RF-DETR L.
    #[arg(long)]
    pub no_rfdetr: bool,
    /// Qwen3-VL crop check: 2b, 4b, 8b, or off.
    #[arg(long, default_value = "2b")]
    pub vlm: String,
    /// Do not rank species with SigLIP 2.
    #[arg(long)]
    pub no_siglip: bool,
    /// Ask Qwen3-VL about one box per call instead of up to 8 of a frame's boxes at once.
    #[arg(long)]
    pub no_vlm_batch: bool,
    /// Check only boxes with a fused score of at least this (0..1] with Qwen3-VL (default: 0.15;
    /// most of the check time goes to boxes below it, which are almost never real).
    #[arg(long)]
    pub vlm_min_score: Option<f32>,
    /// Check every box with Qwen3-VL, whatever its score.
    #[arg(long, conflicts_with = "vlm_min_score")]
    pub vlm_all_boxes: bool,
    /// Do not load the next frame on a background thread while the GPU labels this one.
    #[arg(long)]
    pub no_prefetch: bool,
    /// Night and IR frames: the labelers also look at a copy enhanced by this mode and keep the
    /// boxes of both (none to turn it off, grayscale, gamma:<g>, clahe[:<clip>[,<tiles>]]; default
    /// clahe). Not used by --with-model.
    #[arg(long)]
    pub night_enhance: Option<String>,
    /// MegaDetector v6 (YOLOv9 compact, AGPL-3.0 weights from Microsoft's Zenodo record, 52 MB) as
    /// an extra labeler on night and IR frames; SigLIP 2 names its animals. Its boxes are never
    /// accepted without you. Not with --with-model or --no-siglip.
    #[arg(long)]
    pub mdv6: bool,
    /// MegaDetector's own score threshold, 0.01 to 1 (default 0.2). Needs --mdv6.
    #[arg(long, requires = "mdv6")]
    pub mdv6_threshold: Option<f32>,
    /// On Ctrl-C while labelling, discard the frames already labelled (default: they are
    /// written for review, and a rerun skips them).
    #[arg(long)]
    pub discard_on_cancel: bool,
    /// Label with this model instead of the labelers: a configured model's name, local:<file>
    /// (a model file in the models folder) or resource:<catalog id> / a catalog model's name
    /// (downloaded or exported first, then added to the config disabled). Labels unreviewed
    /// frames unless --frames names a status; with status=any it is the self-training loop
    /// (frames whose reviewed labels it disagrees with go back to review first).
    #[arg(long)]
    pub with_model: Option<String>,
    /// Score threshold of --with-model.
    #[arg(long, default_value_t = 0.3)]
    pub threshold: f32,
    /// Device of --with-model for this run (auto, openvino:gpu, ort:cuda, openvino:cpu, ...;
    /// default the model's configured device). Not saved.
    #[arg(long)]
    pub device: Option<String>,
    /// Pre-accept --with-model's boxes at this score or more (at least --threshold): triaged
    /// accept, so `POST /v1/review/accept-auto` and the Review tab's bulk accept take them;
    /// night / IR person and animal boxes stay in review. Default off (every box reviewed).
    #[arg(long)]
    pub accept_score_model: Option<f32>,
    /// With --with-model: only propose real objects that have no label on reviewed frames, for you
    /// to check. Frames the model trained on are left out; a frame goes back to review only when
    /// it gains a box, and leaves exports until you save it again. Looks at every frame (--frames
    /// status and source are ignored); a --threshold of 0.3 means 0.5 and a limit of 200 means
    /// 20000. Run it once per model. It also proposes on the unreviewed frames the model never
    /// trained or validated on, as one more labeler (pending boxes and votes, nothing reopened),
    /// unless --missing-reviewed-only.
    #[arg(long)]
    pub missing_only: bool,
    /// With --missing-only: look at reviewed frames only, not at the unreviewed ones.
    #[arg(long, requires = "missing_only")]
    pub missing_reviewed_only: bool,
    /// With --missing-only: most unreviewed frames it looks at (default 2000), after the reviewed
    /// and sent-back frames, which keep the --frames limit to themselves.
    #[arg(
        long,
        requires = "missing_only",
        conflicts_with = "missing_reviewed_only"
    )]
    pub missing_unreviewed_limit: Option<usize>,
    /// Confirm the licence of a non-commercial / personal-use catalog model --with-model
    /// installs or adds.
    #[arg(long)]
    pub confirm_license: bool,
    /// The class list (default collect.classes), comma-separated.
    #[arg(long, value_delimiter = ',')]
    pub classes: Vec<String>,
    /// GPU of the labelers, cuda:N (`train capability` lists the usable ones; default the one
    /// with the most memory). Not with --with-model (use --device).
    #[arg(long)]
    pub gpu: Option<String>,
    /// Allow downloads over 500 MB (the environment and the labelers).
    #[arg(long)]
    pub allow_large: bool,
    /// Print the labeler's output.
    #[arg(long)]
    pub verbose: bool,
}

/// `train overlaps`.
#[derive(Debug, Clone, clap::Args)]
pub struct OverlapsArgs {
    /// Start even when the memory commit check (Windows) would refuse: the job may grow the
    /// paging file into the last 16 GB of its drive. It logs a warning and its summary says so.
    #[arg(long)]
    pub ignore_memory_check: bool,
    /// Which frames: key=value pairs, comma-separated: bucket, scene, camera, label, import, limit,
    /// again=1 (also pairs with an answer). Every label file of the folder under review but
    /// skipped frames and frames a reviewer checked; status and source do not narrow it.
    #[arg(long, default_value = "")]
    pub frames: String,
    /// GPU, cuda:N (`train capability` lists the usable ones; default the one with the most
    /// memory).
    #[arg(long)]
    pub gpu: Option<String>,
    /// Allow downloads over 500 MB (the environment, RF-DETR L's weights).
    #[arg(long)]
    pub allow_large: bool,
    /// Only count the frames, pairs and crops of the run.
    #[arg(long)]
    pub dry_run: bool,
    /// Print the script's output.
    #[arg(long)]
    pub verbose: bool,
}

/// `train refine`.
#[derive(Debug, Clone, clap::Args)]
pub struct RefineArgs {
    /// Start even when the memory commit check (Windows) would refuse: the job may grow the
    /// paging file into the last 16 GB of its drive. It logs a warning and its summary says so.
    #[arg(long)]
    pub ignore_memory_check: bool,
    /// Only show what the check would do: frames, what the export leaves out and why, camera
    /// days, fold sizes, the model and a rough time. Needs no GPU or download and writes nothing.
    #[arg(long)]
    pub dry_run: bool,
    /// Folds (2 to 8; fewer when there are fewer camera days). Each fold model trains on the
    /// other folds' camera days and is asked about its own.
    #[arg(long, default_value_t = super::refine::DEFAULT_FOLDS)]
    pub folds: usize,
    /// Epochs of each fold model (1 to 50); every epoch runs.
    #[arg(long, default_value_t = super::refine::DEFAULT_EPOCHS)]
    pub epochs: u32,
    /// Which reviewed frames: scene=<day|night|ir> and camera=<name> pairs, comma-separated (a
    /// key may repeat). Default every reviewed frame of the folder under review; a filter
    /// narrows the training of the fold models too.
    #[arg(long, default_value = "")]
    pub frames: String,
    /// GPU, cuda:N (`train capability` lists the usable ones; default the one with the most
    /// memory).
    #[arg(long)]
    pub gpu: Option<String>,
    /// Allow downloads over 500 MB (the training environment, the base weights).
    #[arg(long)]
    pub allow_large: bool,
    /// After the last fold, look closer at the loose labels (RF-DETR L on a crop of each, the
    /// overlap check's model; its weights, 0.14 GB, are downloaded when missing) and propose
    /// better-fitting boxes. Default: on when those weights are downloaded.
    #[arg(long, conflicts_with = "no_tighten")]
    pub tighten: bool,
    /// Count the loose labels only: no closer look, no better-fitting box proposed.
    #[arg(long)]
    pub no_tighten: bool,
    /// A quick check instead of fold models: this configured model, trained here, judges the
    /// reviewed frames it never trained or validated on (its training record names them). Nothing
    /// trains; refused for a model without a training record or whose run folder is gone.
    #[arg(long, value_name = "NAME", conflicts_with_all = ["folds", "epochs"])]
    pub with_model: Option<String>,
    /// Print the trainer's output.
    #[arg(long)]
    pub verbose: bool,
}

/// The request of `train refine` `a`.
pub fn refine_request(a: &RefineArgs) -> Result<super::refine::RefineRequest> {
    let r = super::refine::RefineRequest {
        folds: a.folds,
        epochs: a.epochs,
        frames: super::refine::RefineFrames::parse(&a.frames)?,
        gpu: a.gpu.clone(),
        allow_large: a.allow_large,
        tighten: match (a.tighten, a.no_tighten) {
            (true, _) => Some(true),
            (_, true) => Some(false),
            _ => None,
        },
        model: a.with_model.clone(),
        ignore_memory_check: a.ignore_memory_check,
    };
    r.validate()?;
    Ok(r)
}

fn parse_hwaccel(s: &str) -> Result<super::import::HwAccel, String> {
    super::import::HwAccel::parse(s).ok_or_else(|| format!("'{s}' is not auto or off"))
}

fn parse_selection(s: &str) -> Result<super::import::Selection, String> {
    super::import::Selection::parse(s).ok_or_else(|| format!("'{s}' is not siglip or dhash"))
}

/// The import request of `a` (None for `--list-datasets`).
pub fn import_request(a: &ImportArgs) -> Result<Option<super::import::ImportRequest>> {
    use super::import::{ImportRequest, ImportSource};
    let source = match (&a.path, &a.url, &a.dataset) {
        (Some(p), None, None) => ImportSource::Path(p.clone()),
        (None, Some(u), None) => ImportSource::Url(u.clone()),
        (None, None, Some(d)) => ImportSource::Dataset(d.clone()),
        (None, None, None) => return Ok(None),
        _ => bail!("give one of --path, --url or --dataset"),
    };
    let mut r = ImportRequest::new(source);
    r.camera = a.camera.clone();
    r.frames = a.frames;
    r.scene_threshold = a.scene;
    r.max_fps = a.max_fps;
    r.every_s = a.every;
    r.dedup_hamming = a.dedup;
    r.dedup_window_s = a.dedup_window;
    r.selection = a.select;
    r.balance = !a.no_balance;
    r.license = a.license.clone();
    r.license_confirmed = a.confirm_license;
    r.max_candidates = a.max_candidates;
    r.workers = a.workers;
    r.hwaccel = a.hwaccel;
    r.allow_large = a.allow_large;
    r.keep_work = a.keep_work;
    r.out_dir = a.out_dir.clone();
    r.ignore_memory_check = a.ignore_memory_check;
    r.validate()?;
    Ok(Some(r))
}

/// The auto-label request of `a`.
pub fn autolabel_request(a: &AutolabelArgs) -> Result<super::autolabel::AutolabelRequest> {
    use super::autolabel::{AutolabelRequest, FrameFilter, GdinoSize, VlmSize, default_status};
    let mut r = AutolabelRequest::new(FrameFilter::parse(
        &a.frames,
        default_status(a.with_model.is_some()),
    )?);
    r.gdino = match a.gdino.trim() {
        "off" | "none" | "" => None,
        g => Some(
            GdinoSize::parse(g)
                .with_context(|| format!("--gdino: '{g}' is not tiny, base, large or off"))?,
        ),
    };
    if a.sam3 {
        // `--gdino` itself is refused when parsing; this is its default.
        r.gdino = None;
        r.sam3 = true;
    }
    if let Some(t) = a.sam3_threshold {
        r.sam3_threshold = t;
    }
    r.vlm = match a.vlm.trim() {
        "off" | "none" | "" => None,
        v => Some(
            VlmSize::parse(v).with_context(|| format!("--vlm: '{v}' is not 2b, 4b, 8b or off"))?,
        ),
    };
    r.rfdetr = !a.no_rfdetr;
    r.siglip = !a.no_siglip;
    r.vlm_batch = !a.no_vlm_batch;
    r.vlm_min_score = if a.vlm_all_boxes {
        None
    } else {
        a.vlm_min_score.or(r.vlm_min_score)
    };
    r.prefetch = !a.no_prefetch;
    r.keep_on_cancel = !a.discard_on_cancel;
    if let Some(m) = &a.night_enhance {
        r.night_enhance = Some(
            m.parse::<crate::model::enhance::Preprocess>()
                .map_err(|e| anyhow::anyhow!("--night-enhance: {e}"))?,
        );
    }
    r.mdv6 = a.mdv6;
    if let Some(t) = a.mdv6_threshold {
        r.mdv6_threshold = t;
    }
    r.missing_unreviewed = !a.missing_reviewed_only;
    if let Some(n) = a.missing_unreviewed_limit {
        r.missing_unreviewed_limit = n;
    }
    r.with_model = a.with_model.clone();
    r.threshold = a.threshold;
    r.device = a.device.clone();
    r.gpu = a.gpu.clone();
    r.model_accept_score = a.accept_score_model;
    r.missing_only = a.missing_only;
    r.confirm_license = a.confirm_license;
    r.classes = (!a.classes.is_empty()).then(|| a.classes.clone());
    r.allow_large = a.allow_large;
    r.ignore_memory_check = a.ignore_memory_check;
    r.validate()?;
    Ok(r)
}

/// Run one import or auto-label task on a queue of this process, printing its progress; true
/// when it finished.
fn run_task_cli(config: &Config, task: Box<dyn super::task::Task>, verbose: bool) -> Result<bool> {
    let recs = run_tasks_cli(config, vec![task], verbose)?;
    Ok(recs
        .first()
        .and_then(Option::as_ref)
        .is_some_and(|r| r.state == RunState::Done))
}

/// Run `tasks` in order on a queue of this process (a task that follows another is skipped
/// there when that one failed), printing their progress; their final records (None when one
/// vanished). Ctrl-C cancels the running one and the ones that follow it.
fn run_tasks_cli(
    config: &Config,
    tasks: Vec<Box<dyn super::task::Task>>,
    verbose: bool,
) -> Result<Vec<Option<super::task::TaskRecord>>> {
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    // Refused, before anything is written, while the service's queue owns the training folder.
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        Arc::new(super::job::NoHooks),
        super::runs_file(config),
        super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the job");
    let mut ids = Vec::new();
    for t in tasks {
        match svc.enqueue_task(t) {
            Ok(id) => ids.push(id),
            Err(e) => {
                for id in &ids {
                    svc.cancel(id);
                }
                svc.shutdown();
                bail!(e);
            }
        }
    }
    let mut out = Vec::new();
    for id in &ids {
        out.push(watch_task(&svc, id, &cancel, verbose));
    }
    svc.shutdown();
    Ok(out)
}

/// How a task reads to [`follow::follow`]: "<percent>% <describe>", a new line at once on a new
/// step (from `usize::MAX`, before any).
fn task_shown(r: &super::task::TaskRecord) -> follow::Shown<'_, usize> {
    follow::Shown {
        busy: r.state.is_busy(),
        running: r.state == RunState::Running,
        line: format!("{:>3}% {}", r.percent, r.describe()),
        key: r.step,
        log: &r.log,
    }
}

/// Follow task `id` until it is no longer busy, printing its progress and outcome.
fn watch_task(
    svc: &TrainingService,
    id: &str,
    cancel: &AtomicBool,
    verbose: bool,
) -> Option<super::task::TaskRecord> {
    // One line per stage, else at most every 10 s.
    let r = follow::follow(
        || svc.wait_task_logged(id, Duration::from_secs(1)),
        task_shown,
        usize::MAX,
        cancel,
        &|| {
            svc.cancel(id);
        },
        verbose,
        &mut |_| {},
        &mut |l| eprintln!("{l}"),
    )?;
    println!("{}: {}", r.title, r.describe());
    if let Some(res) = &r.result {
        if let Some(w) = res["warnings"].as_array() {
            for x in w {
                println!("  warning: {}", x.as_str().unwrap_or_default());
            }
        }
        if let Some(s) = res["sample"].as_array().filter(|s| !s.is_empty()) {
            println!("  frames, for example:");
            for x in s.iter().take(5) {
                println!("    {}", x.as_str().unwrap_or_default());
            }
        }
    }
    Some(r)
}

/// Whether task `i` of an import chain ended well: Done, or (the auto-label) not run because
/// the import wrote no new frame.
fn chain_ok(i: usize, r: Option<&super::task::TaskRecord>) -> bool {
    r.is_some_and(|r| {
        r.state == RunState::Done
            || (i > 0
                && r.state == RunState::Cancelled
                && r.summary.as_deref() == Some(super::autolabel::NO_NEW_FRAMES))
    })
}

/// What a run trains on.
#[derive(Debug, Clone, clap::Args)]
pub struct DataArgs {
    /// Review export folder (YOLO layout), repeatable. Default: `training.datasets`.
    #[arg(long = "dataset")]
    pub datasets: Vec<PathBuf>,
    /// Scenes of the training frames: all, or scenes joined by `+`: day, night, ir (default all).
    /// Behaviour change: `night` alone is night frames only and `ir` IR frames only; use
    /// `night+ir` for both (the old `night`). The held-out frames always keep every scene.
    /// Repeat the flag (`run --scene day --scene night+ir --scene all`) for one run per scene
    /// that are compared on the same held-out frames; `prepare` takes one.
    #[arg(long, value_parser = parse_scene)]
    pub scene: Vec<SceneFilter>,
    /// The model's classes in head order, comma-separated and/or repeated (default: every class
    /// of the datasets; `train classes` lists them).
    #[arg(long, value_delimiter = ',')]
    pub classes: Vec<String>,
    /// What happens to an object of a label that is not in --classes: `background` (the frame
    /// stays, the object is background) or `drop-frame` (frames holding one are left out of
    /// training, so a look-alike is never taught as background; warns above 30 % dropped).
    #[arg(long, default_value = "background", value_parser = parse_excluded)]
    pub excluded: Excluded,
    /// Rename a label, `from=to` (empty `to` drops it), repeatable.
    #[arg(long, value_parser = dataset::parse_rename)]
    pub rename: Vec<(String, String)>,
    /// Mix in the pinned public night subset (train-data:lila-night).
    #[arg(long)]
    pub public: bool,
    /// Balance the training frames over these axes, comma-separated and/or repeated: `class`,
    /// `scene`, `camera`, `camera-day` (the days within each camera), or `off`. Rare groups get
    /// their existing frames repeated (oversampling, no new information): `class` in the style
    /// of LVIS repeat-factor sampling (a frame takes the largest factor of its classes), `scene`
    /// evens out day / night / IR, `camera` and `camera-day` even out cameras and the days of
    /// each. A group g repeats (largest / g)^strength times. The share of empty frames is kept.
    /// Held-out and validation frames are never balanced. Default: `training.balance`, else off.
    #[arg(long, value_delimiter = ',')]
    pub balance: Vec<String>,
    /// How hard --balance equalises, 0..1: 0.5 (default) is the square root of the ratio, 1 full
    /// equalisation.
    #[arg(long)]
    pub balance_strength: Option<f32>,
    /// Most times balancing repeats one frame, 1..10 (default 4).
    #[arg(long)]
    pub balance_max_repeat: Option<u32>,
    /// Also cap dominant groups: a group keeps at most this many times the median group size
    /// (at least 1; 3 is a good start). The cap DROPS frames of the larger groups, never
    /// reviewer-confirmed hard negatives and never the last box of a class.
    #[arg(long)]
    pub balance_cap: Option<f32>,
    /// Most training frames kept per static spot of those showing nothing but objects parked at
    /// static spots (the same car at the same place frame after frame); 0 keeps them all.
    /// Default: `training.static_cap` (20).
    #[arg(long, value_parser = clap::value_parser!(u64).range(0..=super::config::MAX_STATIC_CAP as u64))]
    pub static_cap: Option<u64>,
    /// What a training frame with an unsure or too-small object (an ignore region, also a box under
    /// collect.size_floor) becomes: `background` (it trains with the object unlabelled; a frame of
    /// nothing else is left out, and validation never holds one) or `drop-frame` (every such frame
    /// is left out). Held-out frames keep the regions either way. Default: `training.ignore`
    /// (background).
    #[arg(long, value_parser = parse_ignore)]
    pub ignore: Option<IgnoreMode>,
}

impl DataArgs {
    /// `config` with `--static-cap` over `training.static_cap` (never saved: only the plan reads
    /// it).
    pub fn with_static_cap(&self, config: &Config) -> Config {
        let mut c = config.clone();
        if let Some(n) = self.static_cap {
            c.training.static_cap = usize::try_from(n).unwrap_or(super::config::MAX_STATIC_CAP);
        }
        c
    }

    /// `config` with the plan's flags over the `training` section: `--static-cap`
    /// ([`Self::with_static_cap`]) and `--ignore` over `training.ignore`. In memory only.
    pub fn with_plan_flags(&self, config: &Config) -> Config {
        let mut c = self.with_static_cap(config);
        if let Some(m) = self.ignore {
            c.training.ignore = m;
        }
        c
    }

    /// The balancing of the run: the flags over `training.balance` (the default when no
    /// `--balance` is given), else off. Validated.
    pub fn balance(&self, config: &Config) -> Result<dataset::Balance> {
        let mut b = config.training.balance.clone().unwrap_or_default();
        if !self.balance.is_empty() {
            b.axes = dataset::Balance::parse_axes(&self.balance.join(","))?;
        }
        if let Some(s) = self.balance_strength {
            b.strength = s;
        }
        if let Some(m) = self.balance_max_repeat {
            b.max_repeat = m;
        }
        if let Some(c) = self.balance_cap {
            b.cap_dominant = Some(c);
        }
        b.validate()?;
        Ok(b)
    }

    /// The distinct scene filters in the order given; `all` when none was.
    pub fn scenes(&self) -> Vec<SceneFilter> {
        let mut v: Vec<SceneFilter> = Vec::new();
        for s in &self.scene {
            if !v.contains(s) {
                v.push(*s);
            }
        }
        if v.is_empty() {
            v.push(SceneFilter::ALL_SCENES);
        }
        v
    }

    /// The classes, trimmed, without empty entries.
    pub fn class_list(&self) -> Option<Vec<String>> {
        let v: Vec<String> = self
            .classes
            .iter()
            .map(|c| c.trim().to_string())
            .filter(|c| !c.is_empty())
            .collect();
        (!v.is_empty()).then_some(v)
    }
}

/// `train classes`.
#[derive(Debug, Clone, clap::Args)]
pub struct ClassesArgs {
    /// Review export folder (YOLO layout), repeatable. Default: `training.datasets`.
    #[arg(long = "dataset")]
    pub datasets: Vec<PathBuf>,
    /// Add an "in scope" column: the boxes of these scenes (all, or day, night, ir joined by `+`).
    #[arg(long, value_parser = parse_scene)]
    pub scene: Option<SceneFilter>,
    /// Rename a label, `from=to` (empty `to` drops it), repeatable.
    #[arg(long, value_parser = dataset::parse_rename)]
    pub rename: Vec<(String, String)>,
    /// Print JSON.
    #[arg(long)]
    pub json: bool,
}

fn parse_excluded(s: &str) -> Result<Excluded, String> {
    Excluded::parse(s).ok_or_else(|| format!("'{s}' is not background or drop-frame"))
}

fn parse_ignore(s: &str) -> Result<IgnoreMode, String> {
    IgnoreMode::parse(s).ok_or_else(|| format!("'{s}' is not background or drop-frame"))
}

fn parse_scene(s: &str) -> Result<SceneFilter, String> {
    SceneFilter::parse(s)
        .ok_or_else(|| format!("'{s}' is not all or scenes joined by + (day, night, ir)"))
}

/// Run a `train` subcommand.
pub fn main(args: TrainArgs, config_path: Option<PathBuf>) -> ExitCode {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new("warn"))
        .with_writer(std::io::stderr)
        .try_init();
    match run(args, config_path) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn load_config(path: &Path) -> Result<Config> {
    Config::load_or_default(path)
}

pub(super) fn run(args: TrainArgs, config_path: Option<PathBuf>) -> Result<bool> {
    let path = config_path.unwrap_or_else(Config::default_config_path);
    let config = load_config(&path)?;
    match args.command {
        TrainCommand::Capability { json } => cmd_capability(json),
        TrainCommand::Estimate {
            model,
            images,
            epochs,
            batch,
            imgsz,
        } => cmd_estimate(&config, &model, images, epochs, batch, imgsz),
        TrainCommand::Prepare {
            data,
            out,
            dry_run,
            allow_large,
        } => cmd_prepare(&config, &data, out, dry_run, allow_large),
        TrainCommand::Run(a) => cmd_run(&config, &path, a),
        TrainCommand::Classes(a) => cmd_classes(&config, &a),
        TrainCommand::Import(a) => cmd_import(&config, &path, &a),
        TrainCommand::Autolabel(a) => cmd_autolabel(&config, &path, &a),
        TrainCommand::Overlaps(a) => cmd_overlaps(&config, &a),
        TrainCommand::Refine(a) => cmd_refine(&config, &a),
        TrainCommand::List => cmd_list(&config),
        TrainCommand::RetryExport {
            run,
            no_register,
            no_benchmark,
        } => cmd_retry_export(&config, &path, &run, no_register, no_benchmark),
        TrainCommand::RemoveEnv => cmd_remove_env(&config),
    }
}

/// `train capability`.
fn cmd_capability(json: bool) -> Result<bool> {
    let cap = super::capability_now();
    if json {
        println!("{}", serde_json::to_string_pretty(&cap)?);
    } else {
        print!("{}", capability_text(&cap));
    }
    Ok(cap.available)
}

/// `train estimate`.
fn cmd_estimate(
    config: &Config,
    model: &str,
    images: usize,
    epochs: Option<u32>,
    batch: Option<u32>,
    imgsz: Option<u32>,
) -> Result<bool> {
    let (family, size) =
        recipe::parse_label(model).with_context(|| format!("unknown model label '{model}'"))?;
    let cap = super::capability_now();
    let target = cap.accelerator.as_ref().map_or(
        estimate::Target::Cuda(crate::backend::detect::ComputeCapability::new(6, 1)),
        |a| a.target(),
    );
    let imgsz = imgsz.unwrap_or_else(|| family.default_imgsz(size));
    let batch = batch.unwrap_or(8);
    let epochs = epochs.unwrap_or(config.training.epochs_for(family));
    match estimate::estimate(family, size, imgsz, batch, images, epochs, target) {
        Some(e) => println!(
            "{} {size} at {imgsz} px, batch {batch}, {images} images x {epochs} epochs: about {} MB of GPU memory, {} per epoch, {} in total ({}; rough estimate)",
            family.title(),
            e.vram_mb,
            estimate::format_duration(e.epoch_s),
            estimate::format_duration(e.total_s),
            cap.accelerator
                .as_ref()
                .map_or_else(|| "a GTX 1080 class GPU".to_string(), |a| a.describe())
        ),
        None => println!("{} {size} does not train on this device", family.title()),
    }
    Ok(true)
}

/// `train prepare`.
fn cmd_prepare(
    config: &Config,
    data: &DataArgs,
    out: Option<PathBuf>,
    dry_run: bool,
    allow_large: bool,
) -> Result<bool> {
    // A folder in the training folder would be made in the place of its drive.
    if let Some(out) = out.as_deref().filter(|_| !dry_run)
        && std::path::absolute(out)?.starts_with(super::training_dir(config))
        && let Some(why) = super::folder_problem(config)
    {
        bail!("not prepared: {why}");
    }
    if data.public && !dry_run {
        fetch_public(config, allow_large || config.allow_large_downloads)?;
    }
    let [scene] = data.scenes()[..] else {
        bail!("prepare takes one --scene (train run compares several)");
    };
    // `--static-cap` and `--ignore` over the config's (in memory only).
    let config = data.with_plan_flags(config);
    if dry_run {
        let request = preview_request(&config, data, scene)?;
        // No model: the run's input size is not known (its placeholder recipe's is not).
        let options = dataset::Options {
            imgsz: None,
            ..super::options_for(&config, &request)?
        };
        let p = super::preview_with(&config, &request, options)?;
        println!("{}", dry_run_text(&p.plan, &request.balance));
        let unreviewed = super::unreviewed_frames(&config);
        let mut report = preflight::report(&p.plan, &p.sources, &p.options, unreviewed);
        report.memory = preflight::memory(
            std::slice::from_ref(&request.recipe),
            config
                .training
                .workers
                .map_or(super::job::Workers::Auto, super::job::Workers::Fixed),
            super::commit::now().as_ref(),
        );
        print!("{}", preflight::text(&report));
        let needs = preflight::run_needs(
            &p.plan,
            &p.sources,
            &request.recipe,
            &super::training_dir(&config).join("preview"),
            &TrainPaths::for_config(&config).export.models,
        )?;
        for n in preflight::combine(needs) {
            let s = super::import::disk::space(&n.dir);
            println!("disk: {}", preflight::disk_line(&n, s).text);
        }
        return Ok(true);
    }
    let Some(out) = out else {
        bail!("--out <folder> is required (or --dry-run)");
    };
    let (sources, opts) = read_sources(&config, data, scene)?;
    let plan = preflight::planned(&sources, &opts)?;
    let prepared = dataset::write(&sources, &plan, &opts, &out)?;
    if let Some(note) = dataset::static_cap_note(&plan.stats, opts.static_cap) {
        println!("{note}");
    }
    if let Some(note) = dataset::static_cap_idle_note(&plan.classes, opts.static_cap) {
        println!("{note}");
    }
    println!(
        "{}: {} training, {} validation, {} held-out images; classes: {}",
        out.display(),
        prepared.train_images,
        prepared.valid_images,
        prepared.heldout_images,
        prepared.classes.join(", ")
    );
    if let Some(t) = dataset::valid_groups_text(&prepared.valid_groups) {
        println!("{t}");
    }
    if let Some(b) = &prepared.balance_summary {
        println!("balanced: {b}");
    }
    if let Some(h) = &prepared.heldout_dir {
        println!("held-out benchmark set: dir:{}", h.display());
    }
    for w in &prepared.warnings {
        println!("warning: {w}");
    }
    Ok(true)
}

/// `train run`: one or several training runs in a row, followed until they end.
fn cmd_run(config: &Config, path: &Path, a: RunArgs) -> Result<bool> {
    let RunArgs {
        models,
        data,
        epochs,
        patience,
        batch,
        imgsz,
        lr,
        lr_schedule,
        lr_min_factor,
        select_metric,
        multi_scale,
        night_aug,
        aug_dark,
        aug_noise,
        aug_gray,
        seeds,
        name,
        allow_large,
        install_dir,
        gpu,
        no_register,
        no_benchmark,
        benchmark_sets,
        benchmark_devices,
        keep_work,
        ignore_memory_check,
        verbose,
    } = a;
    let scenes = data.scenes();
    if name.is_some() && (models.len() > 1 || scenes.len() > 1) {
        bail!("--name needs exactly one --model and one --scene");
    }
    // `--static-cap` and `--ignore` over the config's (in memory only; the hooks read the
    // file again).
    let config = data.with_plan_flags(config);
    // Several runs of different scenes or seeds are compared on the same held-out frames.
    let group = (scenes.len() as u64 * seeds > 1).then(|| {
        format!(
            "cmp-{}",
            crate::clock::name_stamp(std::time::SystemTime::now())
        )
    });
    // A chosen GPU: its lane, memory and suggested batches.
    let cap = super::capability_now().for_gpu(gpu.as_deref())?;
    eprintln!("{}", cap.summary());
    let Some(accel) = cap.accelerator.clone() else {
        for r in &cap.reasons {
            eprintln!("  {r}");
        }
        return Ok(false);
    };
    let paths = TrainPaths::for_config(&config);
    let platform = catalog::Platform::current();
    if !env::train_env_ready(&paths, platform, accel.lane())
        && !(allow_large || config.allow_large_downloads)
    {
        let (dl, disk) = accel.lane().estimate();
        bail!(
            "the training environment (PyTorch {} and the trainers) is a large download \
             (about {} GB, {} GB on disk under {}); rerun with --allow-large",
            accel.lane().as_str(),
            dl / 1_000_000_000,
            disk / 1_000_000_000,
            paths.export.tools.display()
        );
    }
    let mut base = Augment::default();
    if night_aug {
        base = Augment::NIGHT;
    }
    let augment = Augment {
        dark: aug_dark.unwrap_or(base.dark),
        noise: aug_noise.unwrap_or(base.noise),
        gray: aug_gray.unwrap_or(base.gray),
    };
    let benchmark_devices = super::config::benchmark_devices(if benchmark_devices.is_empty() {
        &config.training.benchmark_devices
    } else {
        &benchmark_devices
    })?;
    let balance = data.balance(&config)?;
    if !balance.is_off() {
        eprintln!("balance: {}", balance.describe());
    }
    let mut jobs = Vec::new();
    for m in &models {
        let (family, size) = recipe::parse_label(m).with_context(|| {
            format!("unknown model label '{m}' (e.g. yolo26n, rfdetr-nano, rt-detrv2-s, dfine-s)")
        })?;
        let r = recipe::build_recipe(
            family,
            size,
            &recipe::RecipeInputs {
                epochs,
                patience,
                imgsz,
                batch,
                lr,
                lr_schedule: lr_schedule.as_deref().and_then(recipe::LrSchedule::parse),
                lr_min_factor,
                select_metric,
                augment,
                multi_scale: recipe::MultiScale::parse(&multi_scale).unwrap_or_default(),
            },
            &config.training,
            &cap,
        )?;
        for (scene, i) in scenes.iter().flat_map(|s| (0..seeds).map(move |i| (s, i))) {
            let req = TrainRequest {
                recipe: r.clone(),
                datasets: data.datasets.clone(),
                include_public: data.public,
                scene: *scene,
                classes: data.class_list(),
                rename: data.rename.iter().cloned().collect::<BTreeMap<_, _>>(),
                benchmark_sets: benchmark_sets.clone(),
                benchmark_devices: benchmark_devices.clone(),
                allow_large,
                install_dir: install_dir.clone(),
                gpu: gpu.clone(),
                excluded: data.excluded,
                balance: balance.clone(),
                compare_group: group.clone(),
                train_seed: (seeds > 1).then_some(i),
                ignore_memory_check,
            };
            let run_name = seed_run_name(name.as_deref(), &req.recipe, req.scene, i);
            let mut job = super::plan_job(&config, req, &cap, run_name)?;
            job.keep_work = keep_work;
            jobs.push(job);
        }
    }
    super::check_jobs(&config, &jobs)?;
    let hooks: Arc<dyn Hooks> = Arc::new(CliHooks {
        config_path: path.to_path_buf(),
        register: !no_register,
        benchmark: !no_register && !no_benchmark,
    });
    if !no_register && !no_benchmark {
        eprintln!("{BASELINE_NOTE}");
    }
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        hooks,
        super::runs_file(&config),
        super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the training");
    let ids = queue_runs(&svc, jobs)?;
    let mut ok = true;
    let mut finished: Vec<service::RunRecord> = Vec::new();
    for id in &ids {
        let mut balance_shown = false;
        // One line per stage or percent change, else at most every 10 s.
        let end = follow::follow(
            || svc.wait_logged(id, Duration::from_secs(1)),
            |r: &service::RunRecord| follow::Shown {
                busy: r.state.is_busy(),
                running: r.state == RunState::Running,
                line: run_line(r),
                key: (r.stage, r.percent),
                log: &r.log,
            },
            (None, 0),
            &cancel,
            &|| {
                for i in &ids {
                    svc.cancel(i);
                }
            },
            verbose,
            &mut |r: &service::RunRecord| {
                if let Some(b) = balance_note(r.dataset.as_ref(), &mut balance_shown) {
                    eprintln!("[{}] balanced: {b}", r.name);
                }
            },
            &mut |l| eprintln!("{l}"),
        );
        if let Some(r) = end {
            report_run(&r);
            ok &= r.state == RunState::Done;
            finished.push(r);
        }
    }
    svc.shutdown();
    if group.is_some() {
        println!();
        println!("{}", compare_text(&finished));
    }
    Ok(ok)
}

/// Queue the runs of one `train run`, all or none ([`TrainingService::enqueue_all`]), and list them
/// when there are several; returns their ids.
fn queue_runs(svc: &TrainingService, jobs: Vec<TrainJob>) -> Result<Vec<String>> {
    let listed: Vec<String> = jobs
        .iter()
        .map(|j| format!("  {} ({})", j.name, j.request.scene.as_str()))
        .collect();
    let ids = svc.enqueue_all(jobs).map_err(anyhow::Error::msg)?;
    if listed.len() > 1 {
        eprintln!("queued {} runs:\n{}", listed.len(), listed.join("\n"));
    }
    Ok(ids)
}

/// `train classes`.
fn cmd_classes(config: &Config, a: &ClassesArgs) -> Result<bool> {
    let dirs = if a.datasets.is_empty() {
        config.training.datasets.clone()
    } else {
        a.datasets.clone()
    };
    if dirs.is_empty() {
        bail!("no dataset: pass --dataset <review export folder> or set training.datasets");
    }
    let mut sources = Vec::new();
    for d in dirs {
        sources.push(dataset::read_export(&config.data_path(&d))?);
    }
    let rename: BTreeMap<String, String> = a.rename.iter().cloned().collect();
    let inv = dataset::inventory(&sources, &rename);
    if a.json {
        println!("{}", classes_json(&inv, a.scene)?);
    } else {
        print!("{}", classes_text(&inv, a.scene));
    }
    Ok(true)
}

/// The import `train import` runs ([`super::import::plan_import`]). While a folder chosen as
/// `collect.dir` or `collect.review_dir` is not there, it goes only into a folder that is: only the
/// service remembers that it saw the chosen one, and a new folder could be that one in the place of a
/// drive that is gone (paths do not tell). The service would go on collecting there, and a training run
/// would read an empty list of held-out days.
fn plan_import(
    config: &Config,
    req: super::import::ImportRequest,
    cap: &Capability,
) -> Result<super::import::ImportJob> {
    let job = super::import::plan_import(config, req, cap)?;
    let dir = &job.dataset_dir;
    let c = &config.collect;
    for (key, chosen) in [
        ("collect.dir", &c.dir),
        ("collect.review_dir", &c.review_dir),
    ] {
        let Some(chosen) = chosen.as_deref().filter(|d| !d.as_os_str().is_empty()) else {
            continue;
        };
        let chosen = config.data_path(chosen);
        if dir.is_dir() || chosen.is_dir() {
            continue;
        }
        let why = if chosen == *dir {
            format!("({key}) is not there; its drive may be gone")
        } else {
            format!(
                "is not there, and neither is {} ({key}); this could be the same folder on a drive that \
                 is gone",
                chosen.display()
            )
        };
        bail!(
            "the import's folder {} {why}. Connect the drive, or create the import's folder yourself if \
             it is new.",
            dir.display()
        );
    }
    Ok(job)
}

/// `train import` (and the auto-label it chains).
fn cmd_import(config: &Config, path: &Path, a: &ImportArgs) -> Result<bool> {
    let Some(req) = import_request(a)? else {
        println!("Pinned footage (--dataset):");
        for r in crate::resources::catalog::IMPORT_DATASETS {
            println!(
                "  {:<14} {} ({}, {}): {}",
                crate::resources::catalog::install_key(r),
                r.title,
                r.license,
                crate::resources::catalog::format_size(r.size()),
                r.description
            );
        }
        let settings = crate::collect::CollectSettings::for_config(config);
        let dir = &settings.dir;
        if let Some(p) = settings.folder_problem() {
            println!("Imports: not known. {p}");
            return Ok(true);
        }
        let imports = super::import::write::read_imports(dir);
        println!("Imports in {}: {}", dir.display(), imports.len());
        for i in imports.iter().rev().take(20) {
            println!(
                "  {}  {} frames  {}  ({})",
                i.id, i.frames, i.source, i.license
            );
        }
        return Ok(true);
    };
    let chain = import_chain(a)?;
    let cap = super::capability_now();
    let mut job = plan_import(config, req, &cap)?;
    // The folder switch and a model the auto-label adds go to the config file.
    let writer: Arc<dyn super::autolabel::models::ConfigWriter> =
        Arc::new(super::autolabel::models::FileConfigWriter {
            path: path.to_path_buf(),
        });
    let finish = super::finish::Finish {
        reject_below: chain.reject_below,
        accept_auto: chain.accept_auto,
        review_folder: chain.review_folder.then(|| job.dataset_dir.clone()),
        config_writer: Some(writer.clone()),
    };
    let finish = (!finish.is_empty()).then_some(finish);
    // Planned before anything runs: a bad auto-label setting imports nothing.
    let autolabel = match chain.autolabel {
        Some(r) => {
            let mut al = super::autolabel::plan_after_import(config, path, r, &cap, &job)
                .context("auto-label of the import (nothing was imported)")?;
            al.config_writer = Some(writer);
            al.finish = finish;
            Some(al)
        }
        None => {
            job.finish = finish;
            None
        }
    };
    eprintln!(
        "importing {} into {} (licence: {}){}",
        job.request.source.describe(),
        job.dataset_dir.display(),
        if job.license.is_empty() {
            "the dataset's"
        } else {
            &job.license
        },
        if autolabel.is_some() {
            ", then auto-labelling its frames"
        } else {
            ""
        }
    );
    let mut tasks: Vec<Box<dyn super::task::Task>> = vec![Box::new(job)];
    if let Some(al) = autolabel {
        tasks.push(Box::new(al));
    }
    let n = tasks.len();
    let recs = run_tasks_cli(config, tasks, a.verbose)?;
    Ok(recs.len() == n
        && recs
            .iter()
            .enumerate()
            .all(|(i, r)| chain_ok(i, r.as_ref())))
}

/// `train autolabel`.
fn cmd_autolabel(config: &Config, path: &Path, a: &AutolabelArgs) -> Result<bool> {
    let req = autolabel_request(a)?;
    if a.dry_run {
        println!(
            "{}",
            autolabel_dry_run_text(&super::autolabel::preview_autolabel(config, req)?)
        );
        return Ok(true);
    }
    let cap = super::capability_now();
    let mut job = super::autolabel::plan_autolabel(config, path, req, &cap)?;
    // A local or catalog model is added to the config file (disabled).
    job.config_writer = Some(Arc::new(super::autolabel::models::FileConfigWriter {
        path: path.to_path_buf(),
    }));
    eprintln!(
        "{} in {}",
        super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    run_task_cli(config, Box::new(job), a.verbose)
}

/// `train overlaps`.
fn cmd_overlaps(config: &Config, a: &OverlapsArgs) -> Result<bool> {
    let mut req = super::overlaps::OverlapsRequest::parse(&a.frames)?;
    req.gpu.clone_from(&a.gpu);
    req.allow_large = a.allow_large;
    req.ignore_memory_check = a.ignore_memory_check;
    let cap = super::capability_now();
    let job = super::overlaps::plan_overlaps(config, req, &cap)?;
    eprintln!(
        "{} in {}",
        super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    if a.dry_run {
        let s = job.select()?;
        println!(
            "{} frames, {} pairs to check ({} of classes RF-DETR cannot see), {} crops; {} \
             pairs answered before, {} frames skipped or checked by a reviewer",
            s.frame_count, s.pairs, s.no_zoom, s.crops, s.answered, s.passed_over
        );
        if s.crops > 0
            && let Some(why) = super::overlaps::job::commit_problem((job.headroom)().as_ref())
        {
            println!("warning: it would be refused if it started now: {why}");
        }
        return Ok(true);
    }
    run_task_cli(config, Box::new(job), a.verbose)
}

/// `train refine`.
fn cmd_refine(config: &Config, a: &RefineArgs) -> Result<bool> {
    let req = refine_request(a)?;
    let cap = super::capability_now();
    if a.dry_run {
        let p = super::refine::preview(config, &req, &cap)?;
        print!("{}", super::refine::preview_text(&p));
        return Ok(p.refused.is_none());
    }
    // An explicit command asks nothing, but says what a rerun replaces before it starts
    // (the page asks; `refine::start_warnings`).
    let p = super::refine::preview(config, &req, &cap)?;
    let job = super::refine::plan_refine(config, req, &cap)?;
    let family = job.train.as_ref().map(|t| t.request.recipe.family);
    for w in super::refine::start_warnings(&p, family) {
        eprintln!("warning: {w}");
    }
    eprintln!(
        "{} in {}",
        super::task::Task::title(&job),
        job.dataset_dir.display()
    );
    run_task_cli(config, Box::new(job), a.verbose)
}

/// What `train list` says when it found no run.
fn no_runs_text(config: &Config) -> String {
    super::folder_problem(config).unwrap_or_else(|| {
        format!(
            "no training runs in {}",
            super::training_dir(config).display()
        )
    })
}

/// `train list`.
fn cmd_list(config: &Config) -> Result<bool> {
    // A reader: never writes runs.json, and a run another process trains shows running.
    let runs = service::load_records(&super::runs_file(config));
    let dir = super::training_dir(config);
    if runs.is_empty() {
        println!("{}", no_runs_text(config));
    }
    for r in &runs {
        println!(
            "{}  {}  {}  {}",
            r.id,
            r.name,
            r.request.recipe.label(),
            r.describe()
        );
    }
    let unlisted = service::unlisted_run_dirs(&dir, &runs);
    if !unlisted.is_empty() {
        println!(
            "run folders no record names (their record was lost by an earlier version; \
             delete them by hand if you do not need them):"
        );
        for p in unlisted {
            println!(
                "  {}  {}",
                p.display(),
                crate::resources::catalog::format_size(super::retry::disk_use(&p))
            );
        }
    }
    Ok(true)
}

/// `train retry-export`.
fn cmd_retry_export(
    config: &Config,
    path: &Path,
    run: &str,
    no_register: bool,
    no_benchmark: bool,
) -> Result<bool> {
    let hooks: Arc<dyn Hooks> = Arc::new(CliHooks {
        config_path: path.to_path_buf(),
        register: !no_register,
        benchmark: !no_register && !no_benchmark,
    });
    if !no_register && !no_benchmark {
        eprintln!("{BASELINE_NOTE}");
    }
    let fetcher = Arc::new(crate::resources::export::cli_fetcher(&config.data_root()));
    let svc = TrainingService::start_owner(
        Arc::new(crate::resources::export::SystemRunner),
        fetcher,
        hooks,
        super::runs_file(config),
        super::ledger::Ledger::in_root(&config.data_root()),
    )
    .map_err(anyhow::Error::msg)?;
    let rec = svc
        .get(run)
        .with_context(|| format!("no run {run} (train list shows the runs)"))?;
    // The record is a file of the training folder: as root, the install folder it names is asked too.
    if let Some(d) = &rec.request.install_dir {
        crate::cli::check_root_folder("blue-onyx-prism train retry-export", &config.data_path(d))?;
    }
    let job = super::retry::plan_retry(config, &rec, &super::capability_now())?;
    // A run that stopped with its process is hashed as this queue starts: wait for it, since a
    // second command would start over.
    svc.wait_settled(&rec.id);
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the export");
    let id = svc.enqueue_retry(job).map_err(anyhow::Error::msg)?;
    // Every change of the line is printed (keyed by the line itself); no log lines.
    let end = follow::follow(
        || svc.wait(&id, Duration::from_secs(1)).map(|r| (r, 0)),
        |r: &service::RunRecord| {
            let line = run_line(r);
            follow::Shown {
                busy: r.state.is_busy(),
                running: r.state == RunState::Running,
                key: line.clone(),
                line,
                log: &[],
            }
        },
        String::new(),
        &cancel,
        &|| {
            svc.cancel(&id);
        },
        false,
        &mut |_| {},
        &mut |l| eprintln!("{l}"),
    );
    let mut ok = false;
    if let Some(r) = end {
        report_run(&r);
        ok = r.state == RunState::Done;
    }
    svc.shutdown();
    Ok(ok)
}

/// `train remove-env`.
fn cmd_remove_env(config: &Config) -> Result<bool> {
    let paths = TrainPaths::for_config(config);
    env::remove_train_env(&paths)?;
    println!(
        "removed the training environment under {}",
        paths.export.tools.display()
    );
    Ok(true)
}

/// `--select-metric`: an id of [`recipe::SELECT_METRICS`], each shown in `--help` with its hint.
fn select_metric_arg() -> impl clap::builder::TypedValueParser<Value = recipe::SelectMetric> {
    use clap::builder::{PossibleValue, PossibleValuesParser, TypedValueParser};
    PossibleValuesParser::new(
        recipe::SELECT_METRICS
            .iter()
            .map(|o| PossibleValue::new(o.metric.id()).help(o.hint)),
    )
    .map(|s| recipe::SelectMetric::parse(&s).unwrap_or_default())
}

/// The comparison table of the finished runs of a `--scene` group.
fn compare_text(runs: &[service::RunRecord]) -> String {
    let runs: Vec<CompareRun> = runs
        .iter()
        .map(|r| CompareRun {
            name: r.name.clone(),
            model: r.request.recipe.label(),
            scene: r.request.scene,
            classes: r.dataset.as_ref().map_or_else(
                || r.request.classes.clone().unwrap_or_default(),
                |d| d.classes.clone(),
            ),
            rename: r.request.rename.clone(),
            excluded: r.request.excluded,
            ignore: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .map(super::progress::RunSettings::ignore_mode),
            negative_share: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.negative_share),
            static_cap: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.static_cap),
            workers: r
                .progress
                .as_ref()
                .and_then(|p| p.settings.as_ref())
                .and_then(|s| s.workers),
            balance: r.request.balance.clone(),
            best_epoch: r
                .progress
                .as_ref()
                .and_then(|p| p.best.as_ref())
                .map(|b| b.epoch),
            stopped_epoch: r
                .progress
                .as_ref()
                .and_then(|p| p.stopped.as_ref())
                .map(|s| s.epoch),
            seed: r.request.train_seed,
            select_metric: r.select_metric(),
            select_classes: super::progress::selected_classes(r.progress.as_ref()),
            bench: r.benchmark.clone(),
        })
        .collect();
    compare::compare(&runs).render_text()
}

/// Boxes of `c` in the scenes of `f` (unknown-scene boxes only for `all`).
fn boxes_in_scope(c: &dataset::ClassCount, f: SceneFilter) -> usize {
    let s = &c.by_scene;
    if f.is_all() {
        return c.boxes;
    }
    [(f.day, s.day), (f.night, s.night), (f.ir, s.ir)]
        .iter()
        .filter(|(on, _)| *on)
        .map(|(_, n)| n)
        .sum()
}

/// `train classes` as a table; `scene` adds the "in scope" column.
fn classes_text(inv: &[dataset::ClassCount], scene: Option<SceneFilter>) -> String {
    if inv.is_empty() {
        return "no classes in these datasets\n".to_string();
    }
    let w = inv.iter().map(|c| c.name.len()).max().unwrap_or(5).max(5);
    let mut s = format!(
        "{:<w$}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}",
        "class", "boxes", "frames", "day", "night", "ir", "unknown"
    );
    if let Some(f) = scene {
        s.push_str(&format!("  {:>8}", format!("in {}", f.as_str())));
    }
    s.push('\n');
    for c in inv {
        s.push_str(&format!(
            "{:<w$}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}",
            c.name,
            c.boxes,
            c.frames,
            c.by_scene.day,
            c.by_scene.night,
            c.by_scene.ir,
            c.by_scene.unknown
        ));
        if let Some(f) = scene {
            s.push_str(&format!("  {:>8}", boxes_in_scope(c, f)));
        }
        s.push('\n');
    }
    s
}

fn classes_json(inv: &[dataset::ClassCount], scene: Option<SceneFilter>) -> Result<String> {
    #[derive(serde::Serialize)]
    struct Row<'a> {
        #[serde(flatten)]
        class: &'a dataset::ClassCount,
        #[serde(skip_serializing_if = "Option::is_none")]
        in_scope: Option<usize>,
    }
    let rows: Vec<Row> = inv
        .iter()
        .map(|c| Row {
            class: c,
            in_scope: scene.map(|f| boxes_in_scope(c, f)),
        })
        .collect();
    Ok(serde_json::to_string_pretty(&rows)?)
}

/// The balance result a run's record carries, the first time it does (`shown` remembers it).
/// QA-100: read from [`service::DatasetCounts::balance_summary`], never parsed out of log text
/// (the job writes its `dataset: balanced:` line to train.log only).
fn balance_note<'a>(d: Option<&'a service::DatasetCounts>, shown: &mut bool) -> Option<&'a str> {
    if *shown {
        return None;
    }
    let b = d?.balance_summary.as_deref()?;
    *shown = true;
    Some(b)
}

/// A run's progress line: "[<name>]  40% <describe>".
fn run_line(r: &service::RunRecord) -> String {
    format!("[{}] {:>3}% {}", r.name, r.percent, r.describe())
}

fn report_run(r: &service::RunRecord) {
    println!("{}: {}", r.name, r.describe());
    if let Some(d) = &r.dataset {
        println!(
            "  dataset: {} training, {} validation, {} held-out images; classes {}",
            d.train_images,
            d.valid_images,
            d.heldout_images,
            d.classes.join(", ")
        );
        for w in &d.warnings {
            println!("  warning: {w}");
        }
    }
    if let Some(o) = &r.output {
        println!(
            "  model: {} (family {}, licence {}), provenance {}",
            o.onnx.display(),
            o.family,
            o.license,
            o.provenance.display()
        );
    }
    if let Some(m) = &r.registered {
        println!("  {m}");
    }
    if let Some(b) = &r.benchmark {
        println!(
            "  benchmark on {}: {} images, {} on {}, AP50 {}",
            b.datasets.join(", "),
            b.images,
            b.ms_p50
                .map_or_else(|| "?".into(), |m| format!("{m:.1} ms")),
            b.device.as_deref().unwrap_or("?"),
            b.ap50.map_or_else(|| "n/a".into(), |a| format!("{a:.3}"))
        );
    }
    if let Some(e) = &r.benchmark_error {
        println!("  benchmark failed: {e}");
    }
}

/// The capability as text (`train capability`).
pub fn capability_text(cap: &Capability) -> String {
    let mut s = format!("{}\n", cap.summary());
    if cap.has_gpu_choice() {
        s.push_str("GPUs to choose from (--gpu; the first is the default):\n");
        for a in &cap.cuda_options {
            s.push_str(&format!("  {}\n", a.choice_label()));
        }
    }
    for r in &cap.reasons {
        s.push_str(&format!("  {r}\n"));
    }
    for f in &cap.families {
        let state = if f.available {
            String::new()
        } else {
            format!(" (not here: {})", f.why.as_deref().unwrap_or("unavailable"))
        };
        s.push_str(&format!("{} [{}]{state}\n", f.title, f.license));
        if !f.available {
            continue;
        }
        for z in &f.sizes {
            let est = match (z.vram_mb, z.epoch_s_per_100) {
                (Some(v), Some(t)) => format!(
                    "~{} MB at batch {}, ~{} per epoch per 100 images",
                    v,
                    z.suggested_batch.unwrap_or(1),
                    estimate::format_duration(t)
                ),
                _ => "no estimate".into(),
            };
            let fit = if z.fits {
                String::new()
            } else {
                format!(" -- does not fit: {}", z.why.as_deref().unwrap_or("?"))
            };
            s.push_str(&format!("  {:<7} {est}; {}{fit}\n", z.size, z.latency));
        }
    }
    s
}

/// `train prepare --public`: download the public night subset when it is missing, behind the
/// large-download gate ([`super::check_public_download`]).
fn fetch_public(config: &Config, allowed: bool) -> Result<()> {
    use crate::resources::export::Fetcher;
    let root = config.data_root();
    super::check_public_download(&root, allowed)?;
    if super::public_subset_installed(&root) {
        return Ok(());
    }
    let r = catalog::lila_night().context("the public night subset is not pinned in this build")?;
    eprintln!(
        "downloading {} ({})",
        r.title,
        catalog::format_size(r.size())
    );
    let cancel = Arc::new(AtomicBool::new(false));
    let _ctrl_c = crate::resources::export::CtrlC::cancels_named(cancel.clone(), "the download");
    crate::resources::export::cli_fetcher(&root).fetch(
        r,
        &super::public_subset_dir(&root),
        &mut |_, _| {},
        &cancel,
    )
}

/// The request `train prepare --dry-run` plans: the data flags and the config's training
/// defaults (the recipe does not matter for the plan).
fn preview_request(config: &Config, data: &DataArgs, scene: SceneFilter) -> Result<TrainRequest> {
    Ok(TrainRequest {
        recipe: TrainRecipe::new(catalog::TrainFamily::Yolo26, "n")?,
        datasets: data.datasets.clone(),
        include_public: data.public,
        scene,
        classes: data.class_list(),
        rename: data.rename.iter().cloned().collect(),
        benchmark_sets: Vec::new(),
        benchmark_devices: Vec::new(),
        allow_large: false,
        install_dir: None,
        gpu: None,
        excluded: data.excluded,
        balance: data.balance(config)?,
        compare_group: None,
        train_seed: None,
        ignore_memory_check: false,
    })
}

/// The name of repeat `i` of a run: none (the default name) or the typed one for the first;
/// `-s<i>` after it for the others (default names of repeats are made here: they share the
/// stamp's minute).
fn seed_run_name(
    name: Option<&str>,
    recipe: &TrainRecipe,
    scene: SceneFilter,
    i: u64,
) -> Option<String> {
    if i == 0 {
        return name.map(str::to_string);
    }
    let base = name.map(str::to_string).unwrap_or_else(|| {
        let stamp = crate::clock::zone()
            .wall(std::time::SystemTime::now())
            .format("%Y%m%d-%H%M")
            .to_string();
        recipe.default_name(scene.label(), &stamp)
    });
    Some(format!("{base}-s{i}"))
}

/// Rows of a before / after table: `name  before -> after`, widest name first column.
fn before_after<'a>(
    out: &mut String,
    title: &str,
    unit: &str,
    rows: impl IntoIterator<Item = (&'a str, usize, usize)>,
) {
    let rows: Vec<_> = rows.into_iter().collect();
    if rows.is_empty() {
        return;
    }
    let w = rows.iter().map(|r| r.0.chars().count()).max().unwrap_or(0);
    out.push_str(&format!("{title} ({unit}, before -> after):\n"));
    for (name, b, a) in rows {
        out.push_str(&format!("  {name:<w$}  {b:>7} -> {a:<7}\n"));
    }
}

/// How many cameras / camera-days the dry run lists.
const DRY_RUN_TOP: usize = 10;

/// `train autolabel --dry-run`: the preview's folder, sentences and warnings. Pure.
fn autolabel_dry_run_text(p: &super::autolabel::preview::AutolabelPreview) -> String {
    let mut t = format!("{}: {}\n{}", p.dir, p.filter, p.summary);
    for w in &p.warnings {
        t.push_str(&format!("\nwarning: {w}"));
    }
    t
}

/// `train prepare --dry-run`: the split and, when balancing, what it does. Pure.
pub fn dry_run_text(plan: &dataset::Plan, balance: &dataset::Balance) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "plan: {} training frames, {} validation, {} held-out; classes: {}\n",
        plan.train.len(),
        plan.valid.len(),
        plan.heldout.len(),
        plan.classes.join(", ")
    ));
    if let Some(t) = dataset::valid_groups_text(&plan.stats.valid_groups) {
        out.push_str(&format!("{t}\n"));
    }
    let Some(r) = &plan.balance else {
        if !plan.stats.train_boxes.is_empty() {
            out.push_str("training boxes per class:\n");
            for (c, n) in &plan.stats.train_boxes {
                out.push_str(&format!("  {c}: {n}\n"));
            }
        }
        out.push_str("balance: off\n");
        for w in &plan.warnings {
            out.push_str(&format!("warning: {w}\n"));
        }
        return out;
    };
    out.push_str(&format!("balance: {}\n", balance.describe()));
    out.push_str(&format!(
        "images per epoch: {} -> {} ({} -> {} unique frames, {} capped, most repeats of a frame {})\n",
        r.before.images, r.after.images, r.frames_before, r.frames_after, r.dropped, r.max_repeat
    ));
    out.push_str(&format!(
        "empty frames: {:.1}% -> {:.1}% of the images\n",
        r.before.negative_share * 100.0,
        r.after.negative_share * 100.0
    ));
    let get = |m: &BTreeMap<String, usize>, k: &str| m.get(k).copied().unwrap_or(0);
    let mut classes = String::new();
    for c in r.before.boxes_per_class.keys() {
        classes.push_str(&format!(
            "  {c}: boxes {} -> {}, frames {} -> {}\n",
            get(&r.before.boxes_per_class, c),
            get(&r.after.boxes_per_class, c),
            get(&r.before.frames_per_class, c),
            get(&r.after.frames_per_class, c)
        ));
    }
    if !classes.is_empty() {
        out.push_str("per class:\n");
        out.push_str(&classes);
    }
    before_after(
        &mut out,
        "frames per scene",
        "images",
        r.before
            .frames_per_scene
            .iter()
            .map(|(k, b)| (k.as_str(), *b, get(&r.after.frames_per_scene, k))),
    );
    let mut cams: Vec<(&str, usize, usize)> = r
        .before
        .frames_per_camera
        .iter()
        .map(|(k, b)| (k.as_str(), *b, get(&r.after.frames_per_camera, k)))
        .collect();
    cams.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
    let more = cams.len().saturating_sub(DRY_RUN_TOP);
    cams.truncate(DRY_RUN_TOP);
    before_after(&mut out, "top cameras", "images", cams);
    if more > 0 {
        out.push_str(&format!("  ... and {more} more camera(s)\n"));
    }
    if balance.axes.contains(&dataset::BalanceAxis::CameraDay) {
        let after: BTreeMap<&str, usize> = r
            .after
            .camera_days
            .iter()
            .map(|(k, n)| (k.as_str(), *n))
            .collect();
        before_after(
            &mut out,
            "top camera-days",
            "images",
            r.before
                .camera_days
                .iter()
                .take(DRY_RUN_TOP)
                .map(|(k, b)| (k.as_str(), *b, after.get(k.as_str()).copied().unwrap_or(0))),
        );
    }
    for w in &plan.warnings {
        out.push_str(&format!("warning: {w}\n"));
    }
    out
}

fn read_sources(
    config: &Config,
    data: &DataArgs,
    scene: SceneFilter,
) -> Result<(Vec<dataset::Source>, dataset::Options)> {
    let dirs: Vec<PathBuf> = if data.datasets.is_empty() {
        config.training.datasets.clone()
    } else {
        data.datasets.clone()
    };
    if dirs.is_empty() {
        bail!("no dataset: pass --dataset <review export folder> or set training.datasets");
    }
    let mut sources = Vec::new();
    for d in dirs {
        sources.push(dataset::read_export(&config.data_path(&d))?);
    }
    if data.public {
        let m =
            catalog::lila_night_manifest().context("the public subset manifest does not parse")?;
        if catalog::lila_night().is_none() {
            bail!("the public night subset is not pinned in this build");
        }
        sources.push(dataset::read_public_set(
            &super::public_subset_dir(&config.data_root()),
            m,
        )?);
    }
    let t = &config.training;
    let opts = dataset::Options {
        classes: data.class_list(),
        rename: data.rename.iter().cloned().collect(),
        scene,
        excluded: data.excluded,
        negative_share: t.negative_share,
        heldout_share: t.heldout_share,
        oversample: t.oversample,
        balance: data.balance(config)?,
        static_cap: data.with_static_cap(config).training.static_cap_option(),
        ignore: data.with_plan_flags(config).training.ignore,
        size_floor: config.collect.size_floor,
        frozen_heldout: super::frozen_heldout(config)?,
        // `train prepare` names no model: the input size is not known.
        imgsz: None,
        ..dataset::Options::default()
    };
    Ok((sources, opts))
}

/// Printed before a run that benchmarks: `CliHooks` has no `baseline`, so the comparison with the
/// current default model happens on the Train tab only.
const BASELINE_NOTE: &str = "note: the comparison with the current default model is on the Train tab only; this command benchmarks the new model alone";

/// The CLI's [`Hooks`]: the config file is edited like `add-model` does; the benchmark runs in
/// this process with its own runtimes.
struct CliHooks {
    config_path: PathBuf,
    register: bool,
    benchmark: bool,
}

impl Hooks for CliHooks {
    fn register(&self, out: &TrainOutput) -> Result<String> {
        if !self.register {
            return Ok(format!(
                "{} installed (--no-register: not added to the config)",
                out.name
            ));
        }
        // Under the config lock (QA-016): a page save of a running service is never undone.
        let edited = crate::config_file::edit_file(
            &self.config_path,
            crate::config_file::Missing::Default,
            |cfg| add_trained_model(cfg, out),
        )?;
        Ok(format!("{} ({})", edited.value, self.config_path.display()))
    }

    fn config_has_model(&self, name: &str) -> bool {
        // A config that does not load is left to `register`, which names the problem.
        load_config(&self.config_path).is_ok_and(|c| {
            c.models
                .iter()
                .any(|m| crate::model::name::same_model_name(&m.effective_name(), name))
        })
    }

    fn benchmark(
        &self,
        out: &TrainOutput,
        extra: &[String],
        devices: &[String],
        cancel: &AtomicBool,
    ) -> Result<Option<BenchSummary>> {
        if !self.benchmark {
            return Ok(None);
        }
        let svc = crate::benchmark::service::BenchmarkService::new();
        let path = self.config_path.clone();
        let ctx = move || crate::benchmark::service::RunContext {
            config: load_config(&path).unwrap_or_default(),
            results_path: crate::benchmark::results_path(&path),
            runtimes: None,
            loaded: Default::default(),
            resources: None,
            profile: None,
            metrics: None,
        };
        super::bench::run(
            &svc,
            &ctx,
            &out.name,
            super::bench::datasets(&out.name, out.heldout.as_deref(), extra),
            devices,
            cancel,
        )
    }
}

/// Add the trained model to `cfg` the way `add-model` does (path, name, family, classes).
pub fn add_trained_model(cfg: &mut Config, out: &TrainOutput) -> Result<String> {
    let req = crate::resources::actions::CustomModel {
        path: out.onnx.to_string_lossy().into_owned(),
        name: Some(out.name.clone()),
        family: out.family,
        classes: Some(out.yaml.to_string_lossy().into_owned()),
    };
    crate::resources::actions::add_custom_model(cfg, &req)
        .map_err(|e| anyhow::anyhow!("{}", e.message()))
}

#[cfg(test)]
mod tests;
