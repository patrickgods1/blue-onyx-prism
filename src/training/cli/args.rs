//! The arguments of `train ...`: every subcommand with its options, and how one value is read. Their doc
//! comments are the `--help` text and `docs/reference/cli.md`.

use crate::config::Config;
use crate::training::dataset::{self, Excluded, IgnoreMode, SceneFilter};
use crate::training::recipe;
use anyhow::Result;
use std::path::PathBuf;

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
    #[arg(long, default_value_t = super::super::import::DEFAULT_FRAMES)]
    pub frames: usize,
    /// FFmpeg scene-change threshold (0..1; 0.01 = motion in a fixed camera, 0.3 = cuts).
    #[arg(long, default_value_t = super::super::import::DEFAULT_SCENE)]
    pub scene: f32,
    /// Most frames per second kept from scene changes (0 = no limit).
    #[arg(long, default_value_t = super::super::import::DEFAULT_MAX_FPS)]
    pub max_fps: f32,
    /// Keep one frame every this many seconds anyway (0 = off).
    #[arg(long, default_value_t = super::super::import::DEFAULT_EVERY_S)]
    pub every: f32,
    /// dHash bits at or below which two frames are duplicates.
    #[arg(long, default_value_t = crate::collect::config::DEFAULT_DEDUP_HAMMING)]
    pub dedup: u32,
    /// Seconds within which two frames of a camera can be duplicates (0 = any time).
    #[arg(long, default_value_t = super::super::import::DEFAULT_DEDUP_WINDOW_S)]
    pub dedup_window: f32,
    /// siglip (SigLIP 2 embeddings + k-center) or dhash (k-center on the dHashes, no Python for
    /// image folders).
    #[arg(long, default_value = "siglip", value_parser = parse_selection)]
    pub select: super::super::import::Selection,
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
    #[arg(long, default_value_t = super::super::import::DEFAULT_MAX_CANDIDATES)]
    pub max_candidates: usize,
    /// Videos extracted at the same time (0 = half the physical cores, 1 to 4).
    #[arg(long, default_value_t = 0)]
    pub workers: usize,
    /// Hardware video decoding: auto (D3D11VA on Windows, CUDA then VAAPI on Linux when PyAV's
    /// FFmpeg has it; software when not or when it fails; macOS decodes in software, where
    /// VideoToolbox measured slower) or off.
    #[arg(long, default_value = "auto", value_parser = parse_hwaccel)]
    pub hwaccel: super::super::import::HwAccel,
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
    #[arg(long, default_value_t = super::super::refine::DEFAULT_FOLDS)]
    pub folds: usize,
    /// Epochs of each fold model (1 to 50); every epoch runs.
    #[arg(long, default_value_t = super::super::refine::DEFAULT_EPOCHS)]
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

fn parse_hwaccel(s: &str) -> Result<super::super::import::HwAccel, String> {
    super::super::import::HwAccel::parse(s).ok_or_else(|| format!("'{s}' is not auto or off"))
}

fn parse_selection(s: &str) -> Result<super::super::import::Selection, String> {
    super::super::import::Selection::parse(s).ok_or_else(|| format!("'{s}' is not siglip or dhash"))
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
    #[arg(long, value_parser = clap::value_parser!(u64).range(0..=super::super::config::MAX_STATIC_CAP as u64))]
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
            c.training.static_cap =
                usize::try_from(n).unwrap_or(super::super::config::MAX_STATIC_CAP);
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

pub(super) fn parse_scene(s: &str) -> Result<SceneFilter, String> {
    SceneFilter::parse(s)
        .ok_or_else(|| format!("'{s}' is not all or scenes joined by + (day, night, ir)"))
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
