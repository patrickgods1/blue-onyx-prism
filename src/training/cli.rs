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
mod tests {
    use super::*;
    use crate::backend::detect::{HardwareInfo, apple_gpu};

    #[test]
    fn capability_text_lists_families_and_fits() {
        let cap = capability::capability(
            &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
            Some(8.0),
        );
        let t = capability_text(&cap);
        assert!(t.contains("YOLO26 [AGPL-3.0]"), "{t}");
        assert!(t.contains("RF-DETR [Apache-2.0]"), "{t}");
        assert!(t.contains("D-FINE [Apache-2.0] (not here:"), "{t}");
        assert!(!t.contains("--gpu"), "one GPU: nothing to choose: {t}");
        let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
        assert!(capability_text(&none).contains("train_model.py"));
    }

    /// QA-100: a balanced run's summary is printed once, from the record, when it first appears.
    #[test]
    fn the_balance_summary_is_printed_once_from_the_record() {
        let mut d = service::DatasetCounts::default();
        let mut shown = false;
        assert_eq!(balance_note(None, &mut shown), None, "nothing prepared yet");
        assert_eq!(balance_note(Some(&d), &mut shown), None, "not balanced");
        assert!(!shown);
        d.balance_summary = Some("209 -> 412 images/epoch".into());
        assert_eq!(
            balance_note(Some(&d), &mut shown),
            Some("209 -> 412 images/epoch")
        );
        assert_eq!(balance_note(Some(&d), &mut shown), None, "once only");
    }

    #[derive(clap::Parser)]
    struct T {
        #[command(subcommand)]
        c: TrainCommand,
    }

    fn parse(args: &[&str]) -> Result<TrainCommand, clap::Error> {
        use clap::Parser;
        T::try_parse_from(std::iter::once("train").chain(args.iter().copied())).map(|t| t.c)
    }

    /// A task that prints `n` lines, each once the follower has printed the one before (so no
    /// line is evicted from the tail between two polls), then finishes.
    struct Printing {
        n: usize,
        printed: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl super::super::task::Task for Printing {
        fn id(&self) -> &str {
            "printing"
        }
        fn kind(&self) -> super::super::task::TaskKind {
            super::super::task::TaskKind::Import
        }
        fn title(&self) -> String {
            "print lines".into()
        }
        fn steps(&self) -> usize {
            1
        }
        fn run(
            &self,
            _ctx: super::super::task::TaskContext<'_>,
            report: &mut dyn FnMut(super::super::task::TaskReport<'_>),
            _cancel: &AtomicBool,
        ) -> Result<super::super::task::TaskOutcome> {
            use std::sync::atomic::Ordering;
            for i in 0..self.n {
                report(super::super::task::TaskReport::Stage {
                    stage: "printing",
                    step: 1,
                    steps: 1,
                    percent: 50,
                    step_percent: 50,
                    detail: "",
                });
                report(super::super::task::TaskReport::Line(&format!("line {i}")));
                let deadline = std::time::Instant::now() + Duration::from_secs(60);
                while self.printed.load(Ordering::SeqCst) <= i {
                    if std::time::Instant::now() > deadline {
                        bail!("the follower never printed line {i}");
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            Ok(super::super::task::TaskOutcome {
                summary: "printed".into(),
                result: serde_json::Value::Null,
            })
        }
    }

    /// QA-249: the task commands' follower over a real queue: a task printing 200 lines (more
    /// than the record's tail of 60) has every line printed once, in order, with `--verbose`,
    /// and its final record returned.
    #[test]
    fn a_task_printing_200_lines_is_followed_line_by_line() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let dir = crate::test_dirs::TempDir::new("cli-follow");
        let fake = Arc::new(crate::resources::export::fake::Fake::default());
        let svc = TrainingService::start(
            fake.clone(),
            fake,
            Arc::new(super::super::job::NoHooks),
            Some(dir.join("runs.json")),
        );
        let printed = Arc::new(AtomicUsize::new(0));
        let id = svc
            .enqueue_task(Box::new(Printing {
                n: 200,
                printed: printed.clone(),
            }))
            .unwrap();
        let mut lines = Vec::new();
        let end = follow::follow(
            || svc.wait_task_logged(&id, Duration::from_millis(5)),
            task_shown,
            usize::MAX,
            &AtomicBool::new(false),
            &|| {},
            true,
            &mut |_| {},
            &mut |l| {
                if let Some(l) = l.strip_prefix("    ") {
                    lines.push(l.to_string());
                    printed.fetch_add(1, Ordering::SeqCst);
                }
            },
        )
        .expect("the task's record");
        svc.shutdown();
        assert_eq!(end.state, RunState::Done, "{:?}", end.error);
        let want: Vec<String> = (0..200).map(|i| format!("line {i}")).collect();
        assert_eq!(lines, want);
    }

    /// `--ignore-memory-check` on every command that starts a checked job reaches its request;
    /// without it, false.
    #[test]
    fn ignore_memory_check_reaches_every_checked_request() {
        let flag = "--ignore-memory-check";
        for on in [false, true] {
            let with = |args: &[&'static str]| {
                let mut v = args.to_vec();
                if on {
                    v.push(flag);
                }
                parse(&v).unwrap()
            };
            let TrainCommand::Autolabel(a) = with(&["autolabel"]) else {
                panic!()
            };
            assert_eq!(autolabel_request(&a).unwrap().ignore_memory_check, on);
            let TrainCommand::Refine(a) = with(&["refine"]) else {
                panic!()
            };
            assert_eq!(refine_request(&a).unwrap().ignore_memory_check, on);
            let TrainCommand::Import(a) = with(&["import", "--path", "clips", "--autolabel"])
            else {
                panic!()
            };
            assert_eq!(import_request(&a).unwrap().unwrap().ignore_memory_check, on);
            let chained = import_chain(&a).unwrap().autolabel.unwrap();
            assert_eq!(
                chained.ignore_memory_check, on,
                "the chained auto-label too"
            );
            let TrainCommand::Overlaps(a) = with(&["overlaps"]) else {
                panic!()
            };
            assert_eq!(a.ignore_memory_check, on);
            let TrainCommand::Run(a) = with(&["run", "--model", "yolo26n"]) else {
                panic!()
            };
            assert_eq!(a.ignore_memory_check, on);
        }
    }

    #[test]
    fn autolabel_dry_run_parses_and_prints_the_warnings() {
        let TrainCommand::Autolabel(a) = parse(&[
            "autolabel",
            "--dry-run",
            "--frames",
            "status=reviewed,auto=overlaps,again=1,limit=500",
        ])
        .unwrap() else {
            panic!("autolabel");
        };
        assert!(a.dry_run);
        let r = autolabel_request(&a).unwrap();
        assert_eq!(r.frames.query["auto"], "overlaps");
        assert!(r.frames.again());
        assert_eq!(r.frames.limit, 500);
        let p = super::super::autolabel::preview::AutolabelPreview::new(
            &r,
            "D:/dataset".into(),
            "labelers".into(),
            3,
            &super::super::autolabel::preview::Counts::default(),
            vec![],
            vec!["a note".into()],
        );
        let t = autolabel_dry_run_text(&p);
        assert!(t.starts_with("D:/dataset: "), "{t}");
        assert!(t.contains("No frame matches"), "{t}");
        assert!(t.ends_with("warning: a note"), "{t}");
    }

    #[test]
    fn overlaps_flags_parse() {
        let TrainCommand::Overlaps(a) = parse(&[
            "overlaps",
            "--frames",
            "scene=ir,limit=20,again=1",
            "--gpu",
            "cuda:1",
            "--allow-large",
            "--dry-run",
        ])
        .unwrap() else {
            panic!()
        };
        assert_eq!(a.gpu.as_deref(), Some("cuda:1"));
        assert!(a.allow_large && a.dry_run && !a.verbose);
        let r = super::super::overlaps::OverlapsRequest::parse(&a.frames).unwrap();
        assert_eq!(r.frames.limit, 20);
        assert!(r.frames.again());
        let TrainCommand::Overlaps(d) = parse(&["overlaps"]).unwrap() else {
            panic!()
        };
        assert_eq!(d.frames, "");
    }

    #[test]
    fn refine_flags_parse() {
        let TrainCommand::Refine(a) = parse(&[
            "refine",
            "--dry-run",
            "--folds",
            "3",
            "--epochs",
            "5",
            "--frames",
            "scene=ir,camera=patio",
            "--gpu",
            "cuda:1",
            "--allow-large",
            "--verbose",
        ])
        .unwrap() else {
            panic!()
        };
        assert!(a.dry_run && a.allow_large && a.verbose);
        let r = refine_request(&a).unwrap();
        assert_eq!((r.folds, r.epochs), (3, 5));
        assert_eq!(r.frames.scenes, ["ir"]);
        assert_eq!(r.frames.cameras, ["patio"]);
        assert_eq!(r.gpu.as_deref(), Some("cuda:1"));
        let TrainCommand::Refine(d) = parse(&["refine"]).unwrap() else {
            panic!()
        };
        let r = refine_request(&d).unwrap();
        assert_eq!(r, super::super::refine::RefineRequest::default());
        assert_eq!(r.tighten, None, "the default follows the weights on disk");
        assert!(!d.dry_run);
        // --tighten / --no-tighten say it, and not both.
        for (flag, want) in [("--tighten", Some(true)), ("--no-tighten", Some(false))] {
            let TrainCommand::Refine(t) = parse(&["refine", flag]).unwrap() else {
                panic!()
            };
            assert_eq!(refine_request(&t).unwrap().tighten, want, "{flag}");
        }
        assert!(parse(&["refine", "--tighten", "--no-tighten"]).is_err());
        assert_eq!(r.model, None);
        // --with-model: a quick check; the frame filter, GPU, closer look and dry run as for the
        // full check, folds and epochs not at all (it trains nothing).
        let TrainCommand::Refine(q) = parse(&[
            "refine",
            "--with-model",
            "custom-rf-detr-nano-3",
            "--frames",
            "camera=patio",
            "--gpu",
            "cuda:0",
            "--no-tighten",
            "--dry-run",
        ])
        .unwrap() else {
            panic!()
        };
        let r = refine_request(&q).unwrap();
        assert_eq!(r.model.as_deref(), Some("custom-rf-detr-nano-3"));
        assert_eq!(r.quick_model(), Some("custom-rf-detr-nano-3"));
        assert_eq!(r.frames.cameras, ["patio"]);
        assert_eq!((r.tighten, r.gpu.as_deref()), (Some(false), Some("cuda:0")));
        assert!(q.dry_run);
        for flags in [
            vec!["refine", "--with-model", "m", "--folds", "3"],
            vec!["refine", "--with-model", "m", "--epochs", "3"],
            vec!["refine", "--folds", "3", "--with-model", "m"],
        ] {
            let e = parse(&flags).unwrap_err().to_string();
            assert!(e.contains("cannot be used with"), "{flags:?}: {e}");
        }
        let TrainCommand::Refine(empty) = parse(&["refine", "--with-model", " "]).unwrap() else {
            panic!()
        };
        assert!(refine_request(&empty).is_err(), "an empty name");
        for bad in [
            vec!["refine", "--folds", "1"],
            vec!["refine", "--epochs", "0"],
            vec!["refine", "--frames", "limit=3"],
        ] {
            let TrainCommand::Refine(b) = parse(&bad).unwrap() else {
                panic!()
            };
            assert!(refine_request(&b).is_err(), "{bad:?}");
        }
    }

    /// P1: this process does not know that the service saw a chosen folder. While one is not there, the
    /// folder an import would make could be that one, whatever the paths say: in the place of a drive
    /// that is gone the service would go on collecting, and a run would read an empty list of held-out
    /// days.
    #[test]
    fn the_import_command_does_not_make_a_chosen_dataset_folder() {
        for key in ["collect.dir", "collect.review_dir"] {
            the_import_command_with_a_missing(key);
        }
    }

    fn the_import_command_with_a_missing(key: &str) {
        let root = std::env::temp_dir().join(format!("bop-cli-import-{}", uuid::Uuid::new_v4()));
        let footage = root.join("footage");
        std::fs::create_dir_all(&footage).unwrap();
        image::RgbImage::new(64, 48)
            .save(footage.join("Yard.20260101_120000.jpg"))
            .unwrap();
        let mut config = Config {
            download_dir: Some(root.clone()),
            ..Config::default()
        };
        let cap = capability::capability(
            &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
            Some(8.0),
        );
        let plan = |config: &Config, out_dir: Option<PathBuf>| {
            let mut req = super::super::import::ImportRequest::new(
                super::super::import::ImportSource::Path(footage.clone()),
            );
            req.license_confirmed = true;
            req.allow_large = true;
            req.out_dir = out_dir;
            plan_import(config, req, &cap).map(|j| j.dataset_dir)
        };
        let own = root.join("own");
        let default = root.join("dataset");
        // Nothing chosen: the default folder, and one of the command's own.
        assert_eq!(plan(&config, None).unwrap(), default);
        assert_eq!(plan(&config, Some(own.clone())).unwrap(), own);
        std::fs::create_dir(root.join("drive")).unwrap();
        let chosen = root.join("drive").join("frames");
        let set = |config: &mut Config, dir: &Path| {
            config.collect.dir = (key == "collect.dir").then(|| dir.into());
            config.collect.review_dir = (key == "collect.review_dir").then(|| dir.into());
        };
        set(&mut config, &chosen);
        let usual = plan(&config, None).unwrap_err().to_string();
        assert_eq!(usual.contains("neither"), key == "collect.review_dir");
        let e = plan(&config, Some(chosen.clone())).unwrap_err().to_string();
        assert!(e.contains(&format!("({key})")), "{e}");
        assert_eq!(e.matches(&chosen.display().to_string()).count(), 1, "{e}");
        let e = plan(&config, Some(own.clone())).unwrap_err().to_string();
        for part in [
            &own.display().to_string(),
            &chosen.display().to_string(),
            key,
        ] {
            assert!(e.contains(part), "{part}: {e}");
        }
        // Made by hand.
        std::fs::create_dir(&own).unwrap();
        assert_eq!(plan(&config, Some(own.clone())).unwrap(), own);
        // Links that end where the folder would be made.
        #[cfg(unix)]
        {
            let (first, second) = (root.join("first"), root.join("second"));
            std::os::unix::fs::symlink(&chosen, &first).unwrap();
            std::os::unix::fs::symlink(&first, &second).unwrap();
            for link in [second.clone(), root.join("second/")] {
                set(&mut config, &link);
                plan(&config, Some(chosen.clone())).unwrap_err();
                set(&mut config, &chosen);
                plan(&config, Some(link)).unwrap_err();
            }
        }
        // The chosen one there: new folders are made as ever.
        std::fs::create_dir(&chosen).unwrap();
        let new = root.join("new");
        assert_eq!(plan(&config, Some(new.clone())).unwrap(), new);
        assert!(plan(&config, None).is_ok());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn import_and_autolabel_flags_parse() {
        let TrainCommand::Import(a) = parse(&[
            "import",
            "--path",
            "clips",
            "--frames",
            "50",
            "--select",
            "dhash",
            "--confirm-licence",
            "--licence",
            "CC BY 4.0",
        ])
        .unwrap() else {
            panic!("not import")
        };
        let r = import_request(&a).unwrap().unwrap();
        assert_eq!(r.frames, 50);
        assert_eq!(r.selection, super::super::import::Selection::Dhash);
        assert!(r.license_confirmed);
        assert_eq!(r.license.as_deref(), Some("CC BY 4.0"));
        assert_eq!(
            (r.workers, r.hwaccel),
            (0, super::super::import::HwAccel::Auto)
        );
        let TrainCommand::Import(w) = parse(&[
            "import",
            "--path",
            "clips",
            "--workers",
            "2",
            "--hwaccel",
            "off",
        ])
        .unwrap() else {
            panic!("not import")
        };
        let w = import_request(&w).unwrap().unwrap();
        assert_eq!(
            (w.workers, w.hwaccel),
            (2, super::super::import::HwAccel::Off)
        );
        assert!(parse(&["import", "--path", "a", "--hwaccel", "cuda"]).is_err());
        let TrainCommand::Import(many) =
            parse(&["import", "--path", "a", "--workers", "99"]).unwrap()
        else {
            panic!("not import")
        };
        assert!(import_request(&many).is_err(), "at most 16 workers");
        assert!(parse(&["import"]).is_err(), "a source is required");
        assert!(
            parse(&["import", "--path", "a", "--url", "https://x/y"]).is_err(),
            "one source only"
        );
        let TrainCommand::Import(l) = parse(&["import", "--list-datasets"]).unwrap() else {
            panic!()
        };
        assert!(import_request(&l).unwrap().is_none());
        assert!(parse(&["import", "--path", "a", "--select", "x"]).is_err());

        let TrainCommand::Autolabel(a) = parse(&[
            "autolabel",
            "--frames",
            "scene=ir,limit=20",
            "--gdino",
            "base",
            "--vlm",
            "off",
            "--no-siglip",
        ])
        .unwrap() else {
            panic!()
        };
        let r = autolabel_request(&a).unwrap();
        assert_eq!(r.frames.limit, 20);
        assert_eq!(r.frames.query["status"], "unreviewed");
        assert_eq!(r.gdino, Some(super::super::autolabel::GdinoSize::Base));
        assert_eq!(r.vlm, None);
        assert!(!r.siglip && r.rfdetr);
        assert!(r.vlm_batch && r.prefetch && r.keep_on_cancel);
        assert_eq!(
            r.vlm_min_score,
            Some(crate::training::autolabel::SUGGESTED_VLM_MIN_SCORE)
        );
        let TrainCommand::Autolabel(o) = parse(&["autolabel", "--vlm-all-boxes"]).unwrap() else {
            panic!()
        };
        assert_eq!(autolabel_request(&o).unwrap().vlm_min_score, None);
        let TrainCommand::Autolabel(o) = parse(&[
            "autolabel",
            "--no-vlm-batch",
            "--vlm-min-score",
            "0.2",
            "--no-prefetch",
            "--discard-on-cancel",
        ])
        .unwrap() else {
            panic!()
        };
        let o = autolabel_request(&o).unwrap();
        assert!(!o.vlm_batch && !o.prefetch && !o.keep_on_cancel);
        assert_eq!(o.vlm_min_score, Some(0.2));
        let TrainCommand::Autolabel(z) = parse(&["autolabel", "--vlm-min-score", "0"]).unwrap()
        else {
            panic!()
        };
        assert!(autolabel_request(&z).is_err(), "0 is not a minimum score");
        let TrainCommand::Autolabel(m) =
            parse(&["autolabel", "--with-model", "night-yolo26n-1"]).unwrap()
        else {
            panic!()
        };
        let r = autolabel_request(&m).unwrap();
        assert_eq!(r.with_model.as_deref(), Some("night-yolo26n-1"));
        assert_eq!(
            r.frames.query["status"], "unreviewed",
            "first-pass labelling by default; self-training is status=any"
        );
        assert_eq!((r.device, r.model_accept_score), (None, None));
        let TrainCommand::Autolabel(m) = parse(&[
            "autolabel",
            "--with-model",
            "resource:model:rfdetr-large",
            "--device",
            "CPU",
            "--accept-score-model",
            "0.8",
            "--confirm-license",
            "--frames",
            "status=any",
        ])
        .unwrap() else {
            panic!()
        };
        let r = autolabel_request(&m).unwrap();
        assert_eq!(r.device.as_deref(), Some("CPU"));
        assert_eq!(r.model_accept_score, Some(0.8));
        assert!(r.confirm_license);
        assert_eq!(r.frames.query["status"], "any");
        assert!(!r.missing_only);
        let TrainCommand::Autolabel(m) =
            parse(&["autolabel", "--with-model", "m", "--missing-only"]).unwrap()
        else {
            panic!()
        };
        assert!(autolabel_request(&m).unwrap().missing_only);
        for bad in [
            &[
                "autolabel",
                "--with-model",
                "m",
                "--accept-score-model",
                "0.1",
            ][..],
            &["autolabel", "--with-model", "m", "--device", "tpu"],
            &["autolabel", "--accept-score-model", "0.8"],
            &["autolabel", "--device", "openvino:cpu"],
            &["autolabel", "--missing-only"],
            &[
                "autolabel",
                "--with-model",
                "m",
                "--missing-only",
                "--accept-score-model",
                "0.8",
            ],
        ] {
            let TrainCommand::Autolabel(b) = parse(bad).unwrap() else {
                panic!()
            };
            assert!(autolabel_request(&b).is_err(), "{bad:?}");
        }
        let TrainCommand::Autolabel(bad) = parse(&["autolabel", "--gdino", "huge"]).unwrap() else {
            panic!()
        };
        assert!(autolabel_request(&bad).is_err());
    }

    #[test]
    fn the_sam3_threshold_needs_sam3_and_a_value_in_range() {
        let args = |rest: &[&str]| -> AutolabelArgs {
            let mut v = vec!["autolabel"];
            v.extend_from_slice(rest);
            let TrainCommand::Autolabel(a) = parse(&v).unwrap() else {
                panic!("not autolabel")
            };
            a
        };
        let near = |a: f32, b: f32| (a - b).abs() < f32::EPSILON;
        let r = autolabel_request(&args(&["--sam3"])).unwrap();
        assert!(near(r.sam3_threshold, 0.3), "the default");
        let r = autolabel_request(&args(&["--sam3", "--sam3-threshold", "0.45"])).unwrap();
        assert!(near(r.sam3_threshold, 0.45));
        for edge in ["0.01", "1"] {
            let a = args(&["--sam3", "--sam3-threshold", edge]);
            assert!(autolabel_request(&a).is_ok(), "{edge}");
        }
        for bad in ["0", "1.5", "NaN", "inf"] {
            let a = args(&["--sam3", "--sam3-threshold", bad]);
            let e = autolabel_request(&a).unwrap_err().to_string();
            assert!(e.contains("sam3 threshold"), "{bad}: {e}");
        }
        assert!(parse(&["autolabel", "--sam3", "--sam3-threshold", "high"]).is_err());
        let e = parse(&["autolabel", "--sam3-threshold", "0.45"])
            .err()
            .unwrap()
            .to_string();
        assert!(e.contains("--sam3"), "{e}");
    }

    #[test]
    fn night_options_parse() {
        use crate::model::enhance::Preprocess;
        let req = |rest: &[&str]| {
            let mut v = vec!["autolabel"];
            v.extend_from_slice(rest);
            let TrainCommand::Autolabel(a) = parse(&v).unwrap() else {
                panic!("not autolabel")
            };
            autolabel_request(&a)
        };
        let r = req(&[]).unwrap();
        assert_eq!(r.night_enhance, Some(Preprocess::CLAHE));
        assert!(!r.mdv6 && r.missing_unreviewed);
        assert_eq!(
            req(&["--night-enhance", "none"]).unwrap().night_enhance,
            Some(Preprocess::None)
        );
        assert_eq!(
            req(&["--night-enhance", "gamma:0.6"])
                .unwrap()
                .night_enhance,
            Some(Preprocess::Gamma(0.6))
        );
        let e = req(&["--night-enhance", "sharpen"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("--night-enhance"), "{e}");
        let r = req(&["--mdv6", "--mdv6-threshold", "0.3"]).unwrap();
        assert!(r.mdv6 && (r.mdv6_threshold - 0.3).abs() < f32::EPSILON);
        let e = req(&["--mdv6", "--no-siglip"]).unwrap_err().to_string();
        assert!(e.contains("SigLIP 2"), "{e}");
        assert!(
            parse(&["autolabel", "--mdv6-threshold", "0.3"]).is_err(),
            "needs --mdv6"
        );
        let r = req(&[
            "--with-model",
            "x",
            "--missing-only",
            "--missing-reviewed-only",
        ])
        .unwrap();
        assert!(r.missing_only && !r.missing_unreviewed);
        assert!(
            parse(&["autolabel", "--missing-reviewed-only"]).is_err(),
            "needs --missing-only"
        );
        let unrev = |rest: &[&str]| {
            let mut v = vec!["--with-model", "x", "--missing-only"];
            v.extend_from_slice(rest);
            req(&v)
        };
        assert_eq!(
            unrev(&["--missing-unreviewed-limit", "50"])
                .unwrap()
                .missing_unreviewed_limit,
            50
        );
        assert!(unrev(&["--missing-unreviewed-limit", "0"]).is_err());
        assert_eq!(
            unrev(&[]).unwrap().missing_unreviewed_limit,
            crate::training::autolabel::MISSING_UNREVIEWED_LIMIT
        );
    }

    #[test]
    fn sam3_clears_the_gdino_default_and_refuses_an_explicit_one() {
        let TrainCommand::Autolabel(a) = parse(&["autolabel", "--sam3"]).unwrap() else {
            panic!()
        };
        let r = autolabel_request(&a).unwrap();
        assert!(r.sam3);
        assert_eq!(r.gdino, None);
        assert!(r.rfdetr, "only the seat changes");
        let TrainCommand::Autolabel(a) = parse(&["autolabel"]).unwrap() else {
            panic!()
        };
        let r = autolabel_request(&a).unwrap();
        assert!(!r.sam3);
        assert_eq!(r.gdino, Some(super::super::autolabel::GdinoSize::Tiny));
        let e = parse(&["autolabel", "--sam3", "--gdino", "base"])
            .unwrap_err()
            .to_string();
        assert!(e.contains("--sam3") && e.contains("--gdino"), "{e}");
        let TrainCommand::Autolabel(a) =
            parse(&["autolabel", "--sam3", "--with-model", "x"]).unwrap()
        else {
            panic!()
        };
        let e = autolabel_request(&a).unwrap_err().to_string();
        assert!(e.contains("--with-model"), "{e}");
    }

    #[test]
    fn import_follow_up_flags_parse_and_are_checked() {
        let chain = |args: &[&str]| {
            let mut v = vec!["import", "--path", "clips"];
            v.extend_from_slice(args);
            let TrainCommand::Import(a) = parse(&v).unwrap() else {
                panic!("not import")
            };
            import_chain(&a)
        };
        let none = chain(&[]).unwrap();
        assert_eq!(none.autolabel, None);
        assert!(!none.accept_auto && !none.review_folder && none.reject_below.is_none());
        let c = chain(&[
            "--autolabel",
            "--reject-below",
            "0.3",
            "--accept-auto",
            "--allow-large",
        ])
        .unwrap();
        let r = c.autolabel.unwrap();
        assert_eq!(r.with_model, None);
        assert!(r.allow_large && r.rfdetr);
        assert_eq!((c.reject_below, c.accept_auto), (Some(0.3), true));
        let m = chain(&["--autolabel-with-model", "ipcam-general"]).unwrap();
        assert_eq!(
            m.autolabel.unwrap().with_model.as_deref(),
            Some("ipcam-general"),
            "implies --autolabel"
        );
        let f = chain(&["--review-folder", "--out-dir", "picked"]).unwrap();
        assert!(f.review_folder && f.autolabel.is_none());
        for (bad, what) in [
            (&["--review-folder"][..], "--out-dir"),
            (&["--reject-below", "0.3"][..], "--autolabel"),
            (&["--accept-auto"][..], "--autolabel"),
            (
                &["--autolabel", "--reject-below", "0"][..],
                "between 0.01 and 1",
            ),
            (
                &["--autolabel", "--reject-below", "1.5"][..],
                "between 0.01 and 1",
            ),
        ] {
            let e = chain(bad).unwrap_err().to_string();
            assert!(e.contains(what), "{bad:?}: {e}");
        }
        assert!(parse(&["import", "--path", "a", "--reject-below", "x"]).is_err());
        let ok = |i, st, summary: Option<&str>| {
            let mut r = super::super::task::TaskRecord {
                id: "x".into(),
                kind: super::super::task::TaskKind::Autolabel,
                title: String::new(),
                created: String::new(),
                state: st,
                stage: None,
                step: 0,
                steps: 1,
                percent: 0,
                detail: String::new(),
                log: vec![],
                summary: None,
                result: None,
                error: None,
                finished: None,
                after: None,
                uses: Vec::new(),
            };
            r.summary = summary.map(str::to_string);
            chain_ok(i, Some(&r))
        };
        let nothing_new = Some(super::super::autolabel::NO_NEW_FRAMES);
        assert!(ok(0, RunState::Done, None));
        assert!(ok(1, RunState::Cancelled, nothing_new));
        assert!(!ok(0, RunState::Cancelled, nothing_new));
        assert!(!ok(
            1,
            RunState::Cancelled,
            Some("not run: the import it follows failed")
        ));
        assert!(!ok(1, RunState::Failed, None));
        assert!(!chain_ok(0, None));
    }

    #[test]
    fn the_gpu_flag_reaches_the_requests() {
        let TrainCommand::Run(RunArgs { gpu, .. }) =
            parse(&["run", "--model", "yolo26n", "--gpu", "cuda:1"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(gpu.as_deref(), Some("cuda:1"));
        let TrainCommand::Run(RunArgs { gpu, .. }) = parse(&["run", "--model", "yolo26n"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(gpu, None);
        let TrainCommand::Autolabel(a) = parse(&["autolabel", "--gpu", "cuda:1"]).unwrap() else {
            panic!("not autolabel")
        };
        assert_eq!(
            autolabel_request(&a).unwrap().gpu.as_deref(),
            Some("cuda:1")
        );
        for bad in [
            &["autolabel", "--gpu", "fast"][..],
            &["autolabel", "--with-model", "m", "--gpu", "cuda:0"],
        ] {
            let TrainCommand::Autolabel(b) = parse(bad).unwrap() else {
                panic!()
            };
            assert!(autolabel_request(&b).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn run_takes_an_install_folder() {
        let TrainCommand::Run(RunArgs { install_dir, .. }) =
            parse(&["run", "--model", "yolo26n", "--install-dir", "/srv/models"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(install_dir, Some(PathBuf::from("/srv/models")));
        let TrainCommand::Run(RunArgs { install_dir, .. }) =
            parse(&["run", "--model", "yolo26n"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(install_dir, None);
    }

    #[test]
    fn flags_parse() {
        assert_eq!(
            dataset::parse_rename("motorbike=motorcycle").unwrap(),
            ("motorbike".into(), "motorcycle".into())
        );
        assert_eq!(
            dataset::parse_rename("tree=").unwrap(),
            ("tree".into(), String::new())
        );
        assert!(dataset::parse_rename("=x").is_err());
        assert_eq!(parse_scene("night+ir").unwrap(), SceneFilter::NIGHT_IR);
        assert_eq!(
            parse_scene("night").unwrap(),
            SceneFilter::new(false, true, false)
        );
        assert!(parse_scene("dusk").is_err());
    }

    #[test]
    fn seeds_parse_and_name_the_repeats() {
        let TrainCommand::Run(RunArgs { seeds, name, .. }) =
            parse(&["run", "--model", "yolo26n", "--seeds", "3", "--name", "cam"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!((seeds, name.as_deref()), (3, Some("cam")));
        let TrainCommand::Run(RunArgs { seeds, .. }) =
            parse(&["run", "--model", "yolo26n"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(seeds, 1);
        assert!(parse(&["run", "--model", "a", "--seeds", "4"]).is_err());
        // --select-metric: the ids of the one list; unset = None (config, else map).
        let metric = |args: &[&str]| match parse(args) {
            Ok(TrainCommand::Run(RunArgs { select_metric, .. })) => Ok(select_metric),
            Ok(_) => panic!("not run"),
            Err(e) => Err(e.to_string()),
        };
        assert_eq!(metric(&["run", "--model", "a"]), Ok(None));
        assert_eq!(
            metric(&["run", "--model", "a", "--select-metric", "f0_5"]),
            Ok(Some(recipe::SelectMetric::F05))
        );
        let e = metric(&["run", "--model", "a", "--select-metric", "f3"]).unwrap_err();
        assert!(
            e.contains("f3") && e.contains("map50") && e.contains("iou"),
            "{e}"
        );
        assert!(parse(&["run", "--model", "a", "--seeds", "0"]).is_err());
        let req = TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap();
        let all = SceneFilter::ALL_SCENES;
        assert_eq!(
            seed_run_name(Some("cam"), &req, all, 0).as_deref(),
            Some("cam")
        );
        assert_eq!(
            seed_run_name(Some("cam"), &req, all, 2).as_deref(),
            Some("cam-s2")
        );
        assert_eq!(seed_run_name(None, &req, all, 0), None);
        assert!(seed_run_name(None, &req, all, 1).unwrap().ends_with("-s1"));
    }

    /// P2: `train run` with the same model twice gives two runs of one name: nothing is queued, not
    /// the first one alone.
    #[test]
    fn a_train_run_that_cannot_queue_all_its_runs_queues_none() {
        use crate::resources::export::fake::Fake;
        let tmp = crate::test_dirs::TempDir::new("cli-twice");
        let config = Config {
            download_dir: Some(tmp.to_path_buf()),
            ..Config::default()
        };
        let cap = capability::capability(
            &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
            Some(16.0),
        );
        let request: TrainRequest = serde_json::from_value(serde_json::json!({
            "recipe": TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap(),
            "datasets": [tmp.join("export")],
        }))
        .unwrap();
        let job = |name: &str| {
            crate::training::plan_job(&config, request.clone(), &cap, Some(name.into())).unwrap()
        };
        let fake = Arc::new(Fake::new());
        let store = crate::training::runs_file(&config);
        let svc = TrainingService::start(
            fake.clone(),
            fake,
            Arc::new(crate::training::job::NoHooks),
            Some(store.clone()),
        );
        let e = queue_runs(&svc, vec![job("day"), job("cam"), job("cam")])
            .unwrap_err()
            .to_string();
        assert!(e.contains("give each model only once"), "{e}");
        assert!(svc.records().is_empty());
        assert!(!store.exists());
        svc.shutdown();
    }

    #[test]
    fn scenes_excluded_classes_and_patience_parse() {
        let TrainCommand::Run(RunArgs {
            data,
            patience,
            epochs,
            ..
        }) = parse(&[
            "run",
            "--model",
            "yolo26n",
            "--scene",
            "day",
            "--scene",
            "night+ir",
            "--scene",
            "day",
            "--excluded",
            "drop-frame",
            "--classes",
            "person,car",
            "--classes",
            "dog",
        ])
        .unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(patience, None);
        assert_eq!(epochs, None);
        assert_eq!(
            data.scenes(),
            vec![SceneFilter::DAY, SceneFilter::NIGHT_IR],
            "repeated, deduplicated, in order"
        );
        assert_eq!(data.excluded, Excluded::DropFrame);
        assert_eq!(data.class_list().unwrap(), ["person", "car", "dog"]);

        let TrainCommand::Run(RunArgs { data, patience, .. }) =
            parse(&["run", "--model", "yolo26n", "--patience", "0"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(patience, Some(0), "0 = early stopping off");
        assert_eq!(data.scenes(), vec![SceneFilter::ALL_SCENES]);
        assert_eq!(data.excluded, Excluded::Background);
        assert_eq!(data.class_list(), None);
        assert!(parse(&["run", "--model", "a", "--scene", "dusk"]).is_err());
        assert!(parse(&["run", "--model", "a", "--excluded", "x"]).is_err());
    }

    #[test]
    fn help_states_the_recommended_starting_points() {
        // The `--epochs` / `--patience` help text is static; keep it in sync with the table.
        use crate::resources::catalog::TrainFamily;
        use recipe::recommended;
        let y = recommended(TrainFamily::Yolo26);
        let r = recommended(TrainFamily::Rfdetr);
        let t = recommended(TrainFamily::Rtdetrv2);
        assert_eq!(recommended(TrainFamily::Dfine).epochs, t.epochs);
        assert_eq!((y.epochs, r.epochs, t.epochs), (100, 100, 80));
        assert_eq!((y.patience, r.patience, t.patience), (15, 10, 10));
    }

    #[test]
    fn classes_command_parses_and_tabulates() {
        let TrainCommand::Classes(a) = parse(&[
            "classes",
            "--dataset",
            "a",
            "--dataset",
            "b",
            "--scene",
            "night+ir",
            "--rename",
            "x=y",
            "--json",
        ])
        .unwrap() else {
            panic!("not classes")
        };
        assert_eq!(a.datasets.len(), 2);
        assert_eq!(a.scene, Some(SceneFilter::NIGHT_IR));
        assert!(a.json);

        let dir = std::env::temp_dir().join(format!("bop-cli-classes-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("images")).unwrap();
        std::fs::create_dir_all(dir.join("labels")).unwrap();
        std::fs::write(dir.join("classes.txt"), "person\ncar").unwrap();
        let mut images = Vec::new();
        for (name, label, scene) in [
            ("a.jpg", "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", "day"),
            ("b.jpg", "0 0.5 0.5 0.2 0.2\n", "night"),
            ("c.jpg", "0 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n", "ir"),
        ] {
            image::RgbImage::new(64, 48)
                .save(dir.join("images").join(name))
                .unwrap();
            let stem = name.trim_end_matches(".jpg");
            std::fs::write(dir.join("labels").join(format!("{stem}.txt")), label).unwrap();
            images.push(
                serde_json::json!({"file": name, "width": 64, "height": 48, "tags": [scene]}),
            );
        }
        std::fs::write(
            dir.join("manifest.json"),
            serde_json::to_vec(&serde_json::json!({"images": images})).unwrap(),
        )
        .unwrap();
        let sources = vec![dataset::read_export(&dir).unwrap()];
        let inv = dataset::inventory(&sources, &BTreeMap::new());
        let _ = std::fs::remove_dir_all(&dir);

        let t = classes_text(&inv, None);
        let person = t.lines().find(|l| l.starts_with("person")).unwrap();
        assert_eq!(
            person.split_whitespace().collect::<Vec<_>>(),
            ["person", "4", "3", "1", "1", "2", "0"]
        );
        assert!(
            !t.contains("in "),
            "no in-scope column without --scene: {t}"
        );
        let t = classes_text(&inv, Some(SceneFilter::NIGHT_IR));
        assert!(t.lines().next().unwrap().ends_with("in night+ir"));
        let person = t.lines().find(|l| l.starts_with("person")).unwrap();
        assert!(person.ends_with(" 3"), "{person}");
        let car = t.lines().find(|l| l.starts_with("car")).unwrap();
        assert!(car.ends_with(" 0"), "{car}");
        let j: serde_json::Value =
            serde_json::from_str(&classes_json(&inv, Some(SceneFilter::DAY)).unwrap()).unwrap();
        assert_eq!(j[0]["name"], "person");
        assert_eq!(j[0]["in_scope"], 1);
        assert_eq!(j[0]["by_scene"]["ir"], 2);
    }

    fn prepare_data(args: &[&str]) -> DataArgs {
        let mut v = vec!["prepare", "--out", "o"];
        v.extend_from_slice(args);
        let TrainCommand::Prepare { data, .. } = parse(&v).unwrap() else {
            panic!("not prepare")
        };
        data
    }

    #[test]
    fn the_static_cap_flag_overrides_the_config_in_memory() {
        let mut cfg = Config::default();
        cfg.training.static_cap = 7;
        let none = prepare_data(&[]);
        assert_eq!(none.static_cap, None);
        assert_eq!(none.with_static_cap(&cfg).training.static_cap, 7);
        let off = prepare_data(&["--static-cap", "0"]);
        let c = off.with_static_cap(&cfg);
        assert_eq!(c.training.static_cap_option(), None);
        assert_eq!(cfg.training.static_cap, 7, "the config itself is unchanged");
        let five = prepare_data(&["--static-cap", "5"]);
        assert_eq!(
            five.with_static_cap(&cfg).training.static_cap_option(),
            Some(5)
        );
        assert!(parse(&["prepare", "--out", "o", "--static-cap", "-1"]).is_err());
        assert!(parse(&["prepare", "--out", "o", "--static-cap", "100001"]).is_err());
        // `train run` takes it too.
        let TrainCommand::Run(RunArgs { data, .. }) =
            parse(&["run", "--model", "yolo26n", "--static-cap", "3"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(data.static_cap, Some(3));
    }

    #[test]
    fn the_ignore_flag_overrides_the_config_in_memory() {
        let mut cfg = Config::default();
        assert_eq!(cfg.training.ignore, IgnoreMode::Background);
        let none = prepare_data(&[]);
        assert_eq!(none.ignore, None);
        assert_eq!(
            none.with_plan_flags(&cfg).training.ignore,
            IgnoreMode::Background
        );
        let drop = prepare_data(&["--ignore", "drop-frame"]);
        assert_eq!(
            drop.with_plan_flags(&cfg).training.ignore,
            IgnoreMode::DropFrame
        );
        assert_eq!(cfg.training.ignore, IgnoreMode::Background, "unchanged");
        cfg.training.ignore = IgnoreMode::DropFrame;
        assert_eq!(
            none.with_plan_flags(&cfg).training.ignore,
            IgnoreMode::DropFrame,
            "no flag: the config's"
        );
        let back = prepare_data(&["--ignore", "background", "--static-cap", "4"]);
        let c = back.with_plan_flags(&cfg);
        assert_eq!(c.training.ignore, IgnoreMode::Background);
        assert_eq!(c.training.static_cap_option(), Some(4), "both flags apply");
        assert!(parse(&["prepare", "--out", "o", "--ignore", "skip"]).is_err());
        assert!(
            parse(&["prepare", "--out", "o", "--ignore", ""]).is_err(),
            "an empty value is refused, not read as the default"
        );
        let TrainCommand::Run(RunArgs { data, .. }) =
            parse(&["run", "--model", "yolo26n", "--ignore", "drop-frame"]).unwrap()
        else {
            panic!("not run")
        };
        assert_eq!(data.ignore, Some(IgnoreMode::DropFrame));
    }

    #[test]
    fn balance_flags_parse() {
        use dataset::BalanceAxis::*;
        let cfg = Config::default();
        let d = prepare_data(&["--balance", "class,scene", "--balance", "camera-day"]);
        let b = d.balance(&cfg).unwrap();
        assert_eq!(
            b.axes.iter().copied().collect::<Vec<_>>(),
            [Class, Scene, CameraDay]
        );
        assert_eq!((b.strength, b.max_repeat, b.cap_dominant), (0.5, 4, None));
        let d = prepare_data(&[
            "--balance",
            "camera",
            "--balance-strength",
            "1",
            "--balance-max-repeat",
            "8",
            "--balance-cap",
            "2.5",
        ]);
        let b = d.balance(&cfg).unwrap();
        assert_eq!(
            (b.strength, b.max_repeat, b.cap_dominant),
            (1.0, 8, Some(2.5))
        );
        assert!(
            prepare_data(&["--balance", "off"])
                .balance(&cfg)
                .unwrap()
                .is_off()
        );
        assert!(prepare_data(&[]).balance(&cfg).unwrap().is_off());
    }

    #[test]
    fn balance_flags_reject_bad_values() {
        let cfg = Config::default();
        let e = prepare_data(&["--balance", "class,weather"])
            .balance(&cfg)
            .unwrap_err();
        assert!(e.to_string().contains("'weather'"), "{e}");
        assert!(
            prepare_data(&["--balance", "class", "--balance-strength", "1.5"])
                .balance(&cfg)
                .is_err()
        );
        assert!(
            prepare_data(&["--balance", "class", "--balance-max-repeat", "11"])
                .balance(&cfg)
                .is_err()
        );
        assert!(
            prepare_data(&["--balance", "class", "--balance-cap", "0.5"])
                .balance(&cfg)
                .is_err()
        );
    }

    #[test]
    fn balance_defaults_to_the_config() {
        let mut cfg = Config::default();
        cfg.training.balance = Some(dataset::Balance {
            axes: [dataset::BalanceAxis::Scene].into(),
            max_repeat: 6,
            ..Default::default()
        });
        let b = prepare_data(&[]).balance(&cfg).unwrap();
        assert_eq!(b.axes.len(), 1);
        assert_eq!(b.max_repeat, 6);
        // A flag wins; `off` switches the config default off.
        let b = prepare_data(&["--balance", "class", "--balance-strength", "1"])
            .balance(&cfg)
            .unwrap();
        assert!(b.axes.contains(&dataset::BalanceAxis::Class) && b.axes.len() == 1);
        assert_eq!((b.strength, b.max_repeat), (1.0, 6));
        assert!(
            prepare_data(&["--balance", "off"])
                .balance(&cfg)
                .unwrap()
                .is_off()
        );
    }

    /// With the training folder's drive away, `prepare` makes nothing in its place, and `list` does
    /// not say that there are no runs.
    #[test]
    fn prepare_and_list_say_that_the_training_folder_is_away() {
        let tmp = crate::test_dirs::TempDir::new("cli-away");
        let drive = tmp.join("drive");
        let mut cfg = Config {
            download_dir: Some(tmp.to_path_buf()),
            ..Config::default()
        };
        cfg.training.dir = Some(drive.join("training"));
        let out = drive.join("training").join("mine");
        let e = cmd_prepare(&cfg, &prepare_data(&[]), Some(out), false, false).unwrap_err();
        assert!(
            e.to_string()
                .starts_with("not prepared: The training folder is not available: "),
            "{e}"
        );
        assert!(!drive.exists());
        // Elsewhere it is no hindrance: the next step is what is missing.
        let e = cmd_prepare(
            &cfg,
            &prepare_data(&[]),
            Some(tmp.join("mine")),
            false,
            false,
        )
        .unwrap_err();
        assert!(e.to_string().starts_with("no dataset: "), "{e}");

        assert_eq!(
            Some(no_runs_text(&cfg)),
            crate::training::folder_problem(&cfg)
        );
        std::fs::create_dir_all(drive.join("training")).unwrap();
        assert!(no_runs_text(&cfg).starts_with("no training runs in "));
    }

    #[test]
    fn prepare_dry_run_needs_no_out() {
        assert!(parse(&["prepare", "--dry-run"]).is_ok());
        assert!(parse(&["prepare"]).is_err());
    }

    fn map(v: &[(&str, usize)]) -> BTreeMap<String, usize> {
        v.iter().map(|(k, n)| (k.to_string(), *n)).collect()
    }

    #[test]
    fn dry_run_text_shows_before_and_after() {
        let balance = dataset::Balance {
            axes: [dataset::BalanceAxis::Class, dataset::BalanceAxis::CameraDay].into(),
            cap_dominant: Some(3.0),
            ..Default::default()
        };
        let report = dataset::BalanceReport {
            balance: balance.clone(),
            before: dataset::BalanceCounts {
                images: 209,
                boxes_per_class: map(&[("person", 443), ("raccoon", 32)]),
                frames_per_class: map(&[("person", 150), ("raccoon", 20)]),
                frames_per_scene: map(&[("day", 180), ("ir", 29)]),
                frames_per_camera: map(&[("front", 150), ("yard", 59)]),
                camera_days: vec![("front/2026-01-02".into(), 100)],
                negative_share: 0.15,
            },
            after: dataset::BalanceCounts {
                images: 412,
                boxes_per_class: map(&[("person", 443), ("raccoon", 118)]),
                frames_per_class: map(&[("person", 150), ("raccoon", 70)]),
                frames_per_scene: map(&[("day", 250), ("ir", 162)]),
                frames_per_camera: map(&[("front", 250), ("yard", 162)]),
                camera_days: vec![("front/2026-01-02".into(), 130)],
                negative_share: 0.14,
            },
            frames_before: 209,
            frames_after: 200,
            dropped: 9,
            max_repeat: 4,
        };
        let plan = dataset::Plan {
            classes: vec!["person".into(), "raccoon".into()],
            train: vec![((0, 0), 1); 200],
            valid: vec![(0, 1); 20],
            heldout: vec![(0, 2); 40],
            warnings: vec!["few unique frames".into()],
            balance: Some(report),
            stats: dataset::Stats {
                valid_groups: vec!["yard/2026-10-01".into()],
                ..Default::default()
            },
            ..Default::default()
        };
        let t = dry_run_text(&plan, &balance);
        assert!(t.contains("validation on 1 camera day(s) kept out of training: yard/2026-10-01"));
        assert!(
            t.contains("200 training frames, 20 validation, 40 held-out"),
            "{t}"
        );
        assert!(t.contains("images per epoch: 209 -> 412"), "{t}");
        assert!(t.contains("9 capped"), "{t}");
        assert!(
            t.contains("raccoon: boxes 32 -> 118, frames 20 -> 70"),
            "{t}"
        );
        assert!(t.contains("person: boxes 443 -> 443"), "{t}");
        assert!(t.contains("frames per scene"), "{t}");
        assert!(t.contains("ir") && t.contains("29 -> 162"), "{t}");
        assert!(t.contains("top cameras") && t.contains("front"), "{t}");
        assert!(
            t.contains("top camera-days") && t.contains("front/2026-01-02"),
            "{t}"
        );
        assert!(t.contains("warning: few unique frames"), "{t}");
        assert!(t.contains("15.0% -> 14.0%"), "{t}");
        // Without balancing: the split and the boxes per class.
        let mut plain = plan.clone();
        plain.balance = None;
        plain.stats.train_boxes = map(&[("person", 443)]);
        let t = dry_run_text(&plain, &dataset::Balance::default());
        assert!(
            t.contains("person: 443") && t.contains("balance: off"),
            "{t}"
        );
        assert!(!t.contains("images per epoch"), "{t}");
    }
}
