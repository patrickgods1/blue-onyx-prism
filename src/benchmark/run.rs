//! The benchmark run itself: `Bench` compiles a model on a device, warms it up and times the
//! per-image pipeline (decode -> preprocess -> infer -> postprocess) at the threshold the service
//! uses on that device, and post-processes the same outputs again (untimed) at the evaluation
//! confidence. Progress and cancellation are reported through `Progress`/`Cancelled`. One
//! inference at a time; the runtimes mutex is held only while compiling.
//!
//! What serving does, measured the same way:
//! - Compile: the worker's tuning ([`crate::worker::device_tuning`]: hint, in-flight requests,
//!   ONNX Runtime sessions; recorded as [`RunResult::tuning`]), so the run times and caches the
//!   compiled model that serves (B4). Timing stays one request at a time.
//! - Threshold: [`crate::worker::served_threshold`] for the device the model loaded on (B5).
//! - A variant (`--variants`, As served; [`super::variant`] has the order of operations): its
//!   enhancement in preprocess, the threshold of the frame's scene, filter rules, object filter
//!   and verifier in postprocess ([`super::served::returned_at`]), a night / IR frame of an As
//!   served model with a night model answered by the night model ([`Pipeline::serve`]). The
//!   untimed evaluation stores what is returned at every threshold of the sweep
//!   ([`super::served::windows`], B2), asking the verifier about each crop once
//!   ([`SWEEP_VERIFY_CAP`] more per image at most).
//! - Decode: the service's decode stage, the frame's statistics and its [`Scene`] included
//!   (`prep.rs`); the set's transform (a NIR proxy's grayscale) is applied between them, untimed,
//!   so the scene is the one of the frame the set sends.
//! - Throughput ([`RunResult::throughput_fps`]): the loop timer covers the frame's decode (the
//!   wait for it with read ahead) and the served stages only; the evaluation post-process and
//!   the verifier's copy of the frame, which the service never does per request, are outside it
//!   (B6), and so are the file read and the set's transform of the serial loop (the service gets
//!   the bytes with the request). With read ahead an iteration lasts at least its frame's decode
//!   ([`iteration_time`]), so the time taken out does not hand the reader free decode time.
//! - Warm-up: [`WarmupRule`] (several images, a minimum time), recorded as
//!   [`RunResult::warmup_runs`] / [`RunResult::warmup_ms`].
//! - What else ran: the live detection requests the service answered during the timed phase
//!   ([`Bench::live_requests`]) and, on Windows, the GPU video-decode load
//!   ([`crate::backend::video_decode`]).
//!
//! Read ahead: during the timed runs a helper thread (`bench-read`) reads and decodes the next
//! frame while the current one infers, as the service's prep pool does. The hand-over is a
//! rendezvous channel ([`READ_AHEAD`] = 1 frame decoded ahead), so at most two decoded frames
//! are in flight (a 2688x1520 RGB frame is about 12 MB). The stage times stay per image and mean
//! what they meant serially (`decode` is measured on the helper for that frame; preprocess,
//! infer and postprocess on the inference thread); only the wall-clock throughput
//! ([`RunResult::throughput_fps`], marked [`RunResult::pipelined`]) gains from the overlap.
//! Results, their order and the `on_image` order are those of the serial loop
//! ([`ReadAhead::Off`], kept for the parity test and as the fallback when the thread cannot
//! start). The helper is a scoped thread: it ends on cancel, on an error of either side and with
//! the run, never outliving it. Warm-up stays serial.
//!
//! A benchmark does not read ahead on a CPU device ([`ReadAhead::ExceptCpu`], the default): the
//! decode would take cores from the CPU inference and inflate the CPU's latency figures (on the
//! dev box, IPcam-general on `openvino:cpu`, 2688x1520 frames: infer p50 +27%, decode p50 +7%;
//! `docs/PRODUCTION_REVIEW.md`, "Benchmark read ahead and CPU-only priority"), which grade the
//! device. Detections over frames, where the time per frame counts and the stage times are not
//! kept (the quick check, refine fold prediction, relabelling, pseudo ground truth), read ahead
//! on every device ([`ReadAhead::Always`]).
//!
//! Its parts:
//! - `cache`: whether a compile came from the runtime's compile cache ([`RunResult::cache`]);
//! - `load`: the compile of the model on its device candidates, with its verifier and its night
//!   model ([`Companions`]);
//! - `pipeline`: one compiled model with the per-request stages ([`Pipeline`]), how a run builds
//!   it, its verifier, and the untimed evaluation;
//! - `timed_loop`: the warm-up and the timed runs, serially or with read ahead;
//! - `frames`: reading and decoding the images, serially or ahead ([`Source`]);
//! - `timings`: what the timed loop collects ([`Timings`]) and one image's record.
//!
//! This file has the run itself ([`Bench`]: from the loaded model to the result), its progress and
//! settings, and what the parts share.
//!
//! [`Pipeline`]: pipeline::Pipeline
//! [`Pipeline::serve`]: pipeline::Pipeline::serve
//! [`READ_AHEAD`]: frames::READ_AHEAD
//! [`Timings`]: timings::Timings
//! [`iteration_time`]: frames::iteration_time
//! [`Scene`]: crate::image_stats::Scene

use super::scoring::score;
use super::*;
use crate::config::ThresholdSource;

mod cache;
mod frames;
mod load;
mod pipeline;
mod timed_loop;
mod timings;

use frames::{Source, serial_frames};
#[cfg(test)]
pub(super) use frames::{decode_scene, iteration_time};
use load::Companions;
pub use pipeline::SWEEP_VERIFY_CAP;
use pipeline::{PipelineThresholds, loaded_spec};
pub(super) use timings::per_minute;
#[cfg(test)]
pub(super) use timings::{Sample, image_run};

/// What a benchmark is doing right now (for progress reporting).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Phase {
    /// Compiling the model and creating the inference request.
    Loading,
    /// Untimed warm-up iterations.
    Warmup,
    /// Timed iterations over the images.
    Timing,
    /// The burst test after the timed runs ([`super::burst`]; done / total = requests answered
    /// of those it sends).
    Burst,
}

/// Progress of one device run, reported through [`Bench::progress`].
#[derive(Debug, Clone, Copy)]
pub struct Progress<'a> {
    pub model: &'a str,
    pub device: &'a str,
    pub phase: Phase,
    /// Iterations finished in this phase.
    pub done: usize,
    /// Iterations of this phase.
    pub total: usize,
    /// Image being processed (timing phase).
    pub image: &'a str,
    /// The process priority of this device's run (None = no [`Bench::priority`]).
    pub priority: Option<crate::backend::priority::Applied>,
}

/// Error returned when the cancel flag is set during a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("benchmark cancelled")]
pub struct Cancelled;

/// Whether `e` (or its cause chain) is a [`Cancelled`].
pub fn is_cancelled(e: &anyhow::Error) -> bool {
    e.chain().any(|c| c.downcast_ref::<Cancelled>().is_some())
}

/// Timing settings shared by every run of a benchmark.
pub struct Bench<'a> {
    /// Images to run (at least one image in total).
    pub sets: &'a [ImageSet],
    pub warmup: usize,
    /// Timed runs per image.
    pub repeat: usize,
    pub params: PostParams,
    pub object_filter: &'a [String],
    pub cache_dir: Option<&'a Path>,
    /// Checked before every iteration; a set flag ends the run with [`Cancelled`].
    pub cancel: Option<&'a AtomicBool>,
    /// Called at every phase change and after every iteration.
    pub progress: Option<&'a (dyn Fn(&Progress) + Sync)>,
    /// Called with each image's result as soon as its timed runs end (a cancelled run's
    /// finished images stay usable: the auto-labeler keeps them).
    pub on_image: Option<&'a (dyn Fn(&ImageRun) + Sync)>,
    pub weights: Weights,
    /// What the best confidence threshold optimizes (exact picks are computed per run).
    pub threshold_objective: threshold::Objective,
    /// What the accuracy grade is computed from.
    pub accuracy_metric: grade::AccuracyMetric,
    /// Stored predictions per image (most confident first; `MAX_STORED_PREDS`). The pseudo
    /// ground truth run keeps all of them (BM-10).
    pub max_stored_preds: usize,
    /// Compile the model without the OpenVINO model cache
    /// ([`crate::backend::LoadRequest::no_cache`]: a throwaway fold model of the dataset check);
    /// false for everything else.
    pub no_cache: bool,
    /// The run's process priority, switched per device (`benchmark.low_priority`: below normal
    /// for CPU devices only); None leaves the priority alone.
    pub priority: Option<&'a crate::backend::priority::DevicePriority>,
    /// When to read and decode the next frame on a helper thread while the current one infers
    /// (see the module docs).
    pub read_ahead: ReadAhead,
    /// When the warm-up ends ([`WarmupRule::DEFAULT`]).
    pub warmup_rule: WarmupRule,
    /// The detection requests the process has answered so far, over every model (the
    /// service's metrics), read around each device's timed phase ([`RunResult::live_requests`]);
    /// None outside the service.
    pub live_requests: Option<&'a (dyn Fn() -> u64 + Sync)>,
    /// Sample the GPU video-decode load during each timed phase
    /// ([`RunResult::video_decode_pct`]; Windows only, a no-op elsewhere). Off for detections
    /// over frames.
    pub video_decode: bool,
    /// The burst test after each device's timed run ([`super::burst`]); None = off.
    pub burst: Option<&'a super::burst::Burst<'a>>,
    /// Test only: a pause in every evaluation post-process (the untimed work of B6).
    #[cfg(test)]
    pub(super) slow_eval: Option<Duration>,
    /// Test only: a pause in every file read of the serial frame source (a slow disk).
    #[cfg(test)]
    pub(super) slow_read: Option<Duration>,
    /// Which devices hang: the process's reapers and marks (a test's own).
    pub(super) reapers: &'static crate::worker::Reapers,
}

/// Warm-up images: the first this many of the run, in turn (frames of several sizes and formats
/// warm their decode and resize paths, not one frame repeated).
pub const WARMUP_IMAGES: usize = 5;
/// The warm-up lasts at least this long once it has made `warmup` runs: a count alone can be
/// over in milliseconds (a 3-run warm-up of a 5 ms model is 15 ms), before a GPU has left its
/// idle clocks.
pub const WARMUP_MIN_TIME: Duration = Duration::from_secs(2);
/// ...and at most this long, whatever the count (a slow model on a CPU)...
pub const WARMUP_MAX_TIME: Duration = Duration::from_secs(20);
/// ...or this many runs (or `warmup`, when larger), whichever comes first.
pub const WARMUP_MAX_RUNS: usize = 200;

/// When the warm-up ends: with `warmup` > 0, runs cycle over the first [`Self::images`] images
/// until at least `warmup` runs and [`Self::min_time`] have passed, capped at
/// [`Self::max_time`] or max(`warmup`, [`Self::max_runs`]) runs, whichever comes first;
/// `warmup` = 0 means no warm-up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupRule {
    pub images: usize,
    pub min_time: Duration,
    pub max_time: Duration,
    pub max_runs: usize,
}

impl WarmupRule {
    pub const DEFAULT: WarmupRule = WarmupRule {
        images: WARMUP_IMAGES,
        min_time: WARMUP_MIN_TIME,
        max_time: WARMUP_MAX_TIME,
        max_runs: WARMUP_MAX_RUNS,
    };

    /// The count only: `warmup` runs, no minimum time (tests and quick runs).
    pub const COUNT_ONLY: WarmupRule = WarmupRule {
        min_time: Duration::ZERO,
        ..Self::DEFAULT
    };

    /// Whether a warm-up asked for `warmup` runs is over after `runs` runs and `elapsed`.
    pub fn done(&self, warmup: usize, runs: usize, elapsed: Duration) -> bool {
        if warmup == 0 {
            return true;
        }
        if runs >= warmup.max(self.max_runs) || elapsed >= self.max_time {
            return true;
        }
        runs >= warmup && elapsed >= self.min_time
    }
}

/// When the timed loop reads ahead (see the module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReadAhead {
    /// Never: read and decode on the inference thread.
    Off,
    /// Unless the device the model loaded on is a CPU (the benchmark's default: the CPU's stage
    /// times stay free of the decode's competition for cores).
    ExceptCpu,
    /// On every device (detections over frames: only the time per frame counts).
    Always,
}

impl ReadAhead {
    /// Whether a run on the device spec `device` (the one the model loaded on) reads ahead.
    pub fn applies(self, device: &str) -> bool {
        match self {
            ReadAhead::Off => false,
            ReadAhead::ExceptCpu => !spec::parse(device).is_ok_and(|s| s.is_cpu()),
            ReadAhead::Always => true,
        }
    }
}

impl std::fmt::Debug for Bench<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Bench")
            .field("sets", &self.sets.len())
            .field("warmup", &self.warmup)
            .field("repeat", &self.repeat)
            .field("params", &self.params)
            .field("object_filter", &self.object_filter)
            .field("cache_dir", &self.cache_dir)
            .field("cancel", &self.cancel)
            .field("progress", &self.progress.is_some())
            .field("on_image", &self.on_image.is_some())
            .field("weights", &self.weights)
            .field("threshold_objective", &self.threshold_objective)
            .field("accuracy_metric", &self.accuracy_metric)
            .field("max_stored_preds", &self.max_stored_preds)
            .field("no_cache", &self.no_cache)
            .field("priority", &self.priority)
            .field("read_ahead", &self.read_ahead)
            .field("warmup_rule", &self.warmup_rule)
            .field("live_requests", &self.live_requests.is_some())
            .field("video_decode", &self.video_decode)
            .field("burst", &self.burst)
            .finish()
    }
}

pub(super) fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Lock the shared runtimes, ignoring poisoning (a panicked compile leaves them usable).
pub(super) fn lock(rt: &Mutex<Runtimes>) -> std::sync::MutexGuard<'_, Runtimes> {
    rt.lock_recover()
}

pub(super) fn to_pred(p: &Prediction) -> PredBox {
    PredBox {
        label: p.label.clone(),
        confidence: p.confidence,
        bbox: [
            p.x_min as f32,
            p.y_min as f32,
            p.x_max as f32,
            p.y_max as f32,
        ],
        window: None,
    }
}

impl<'a> Bench<'a> {
    /// Settings over `sets` with no cache dir, filter, cancel flag or progress callback.
    pub fn new(sets: &'a [ImageSet], warmup: usize, repeat: usize, params: PostParams) -> Self {
        Self {
            sets,
            warmup,
            repeat,
            params,
            object_filter: &[],
            cache_dir: None,
            cancel: None,
            progress: None,
            on_image: None,
            weights: Weights::default(),
            threshold_objective: threshold::Objective::default(),
            accuracy_metric: grade::AccuracyMetric::default(),
            max_stored_preds: MAX_STORED_PREDS,
            no_cache: false,
            priority: None,
            read_ahead: ReadAhead::ExceptCpu,
            warmup_rule: WarmupRule::DEFAULT,
            live_requests: None,
            video_decode: false,
            burst: None,
            #[cfg(test)]
            slow_eval: None,
            #[cfg(test)]
            slow_read: None,
            reapers: crate::worker::reapers(),
        }
    }

    pub fn image_count(&self) -> usize {
        self.sets.iter().map(|s| s.images.len()).sum()
    }

    /// Dataset ids, comma separated.
    pub fn describe_sets(&self) -> String {
        self.sets
            .iter()
            .map(|s| s.id.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(super) fn check_cancel(&self) -> Result<()> {
        if self.cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(Cancelled.into());
        }
        Ok(())
    }

    /// The test pause of the serial frame source's file reads (none outside tests).
    fn read_pause(&self) -> Duration {
        #[cfg(test)]
        {
            self.slow_read.unwrap_or_default()
        }
        #[cfg(not(test))]
        {
            Duration::ZERO
        }
    }

    pub(super) fn report(
        &self,
        job: &Job,
        device: &str,
        phase: Phase,
        done: usize,
        total: usize,
        image: &str,
    ) {
        if let Some(cb) = self.progress {
            cb(&Progress {
                model: &job.name,
                device,
                phase,
                done,
                total,
                image,
                priority: self.priority.and_then(|p| p.current()),
            });
        }
    }

    /// Compile `job` on the device spec `device` and time it. The spec's candidates mirror the
    /// server: a GPU request may fall back to CPU (see [`RunResult::fell_back`]).
    pub fn run(&self, runtimes: &Mutex<Runtimes>, job: &Job, device: &str) -> Result<RunResult> {
        let spec = spec::parse(device)?;
        let candidates = lock(runtimes).plan(&spec, &job.path);
        self.run_candidates(runtimes, job, device, &candidates)
    }

    /// Compile `job` on exactly `device` (no fallback) and time it.
    pub fn run_exact(
        &self,
        runtimes: &Mutex<Runtimes>,
        job: &Job,
        device: Device,
    ) -> Result<RunResult> {
        let cand = Candidate {
            device,
            fell_back: false,
            note: None,
        };
        self.run_candidates(runtimes, job, &device.to_string(), &[cand])
    }

    /// Warm up and time `backend` over every image, then score its detections.
    #[allow(
        clippy::too_many_arguments,
        reason = "the loaded backend and what its load measured, passed once"
    )]
    fn time(
        &self,
        job: &Job,
        requested: &str,
        backend: Backend,
        companions: Companions,
        compile_ms: f64,
        cache: String,
        tuning: RunTuning,
    ) -> Result<RunResult> {
        let Companions {
            verifier,
            night,
            mut record,
        } = companions;
        let info = backend.info();
        let dev = info.device.clone();
        let (in_w, in_h) = info.input_size;
        let family = crate::model::make_family(
            &info.path,
            job.family,
            &info.inputs,
            &info.outputs,
            job.classes.len(),
        )?;
        let loaded_on = loaded_spec(&dev).to_string();
        let (threshold, threshold_source) = self.served_threshold(job, &loaded_on);
        let night_threshold = job
            .variant
            .as_ref()
            .and_then(|v| v.served.as_ref())
            .and_then(|s| s.night_threshold);
        let night = match night {
            Some(n) => Some(Box::new(self.night_pipeline(n)?)),
            None => None,
        };
        let mut pipe = self.base_pipeline(
            job,
            backend,
            family,
            job.variant.as_ref(),
            verifier,
            PipelineThresholds {
                served: threshold,
                eval: EVAL_CONFIDENCE
                    .min(threshold)
                    .min(night_threshold.unwrap_or(EVAL_CONFIDENCE)),
            },
        )?;
        pipe.night_threshold = night_threshold;
        pipe.night = night;
        #[cfg(test)]
        {
            pipe.slow_eval = self.slow_eval;
        }

        let all: Vec<(&ImageSet, &images::SetImage)> = self
            .sets
            .iter()
            .flat_map(|s| s.images.iter().map(move |i| (s, i)))
            .collect();
        let (warmup_runs, warmup_ms) = self.warm_up(job, requested, &all, &mut pipe)?;
        let repeat = self.repeat.max(1);
        // What else the machine served during the timed phase (the service's live requests,
        // Windows' GPU video decode).
        let live_before = self.live_requests.map(|f| f());
        let decode_load = if self.video_decode {
            crate::backend::video_decode::Sampler::start()
        } else {
            None
        };
        let timed_from = Instant::now();
        let timed = if self.read_ahead.applies(&loaded_on) {
            self.timed_runs_ahead(job, requested, &all, &mut pipe, repeat)
        } else {
            self.timed_runs(
                job,
                requested,
                &all,
                &mut pipe,
                repeat,
                Source::Serial,
                &mut serial_frames(&all, self.read_pause()),
            )
        };
        let timed_wall = timed_from.elapsed();
        let video_decode_pct = decode_load.and_then(|s| s.finish());
        let mut timed = timed?;
        let live_requests = live_before
            .zip(self.live_requests.map(|f| f()))
            .map(|(a, b)| b.saturating_sub(a));
        let live_requests_per_min = live_requests.map(|n| per_minute(n, timed_wall));
        let loop_s = timed.loop_time.as_secs_f64();
        if let Some(r) = record.as_mut() {
            r.night_routed = timed.routed;
            r.verify_capped_images =
                pipe.verify_capped + pipe.night.as_ref().map_or(0, |n| n.verify_capped);
        }

        let stages_ms = timed.stage_stats();
        let (accuracy, accuracy_note) = score(
            job,
            &all,
            &mut timed.per_image,
            &timed.eval_preds,
            threshold,
            self.threshold_objective,
        );
        // No accuracy (no CCTV class): the held-out tags' per-class recall all the same.
        let tag_recall = if accuracy.is_none() {
            super::scoring::tag_recall_only(job, &all, &timed.eval_preds, threshold)
        } else {
            Vec::new()
        };
        let accuracy_score = accuracy
            .as_ref()
            .and_then(|a| a.score(self.accuracy_metric));
        let relative = accuracy.as_ref().is_some_and(|a| a.relative);
        let grades = Grades::with_metric(
            self.accuracy_metric,
            accuracy_score,
            stages_ms.total.p50,
            self.weights,
            relative,
        );
        let first_dets = timed
            .per_image
            .first()
            .map(|r| r.preds.iter().map(Detection::from).collect())
            .unwrap_or_default();
        let eval_preds: Vec<Vec<PredBox>> = {
            let map = ClassMap::for_model(&job.classes);
            timed.eval_preds.iter().map(|v| map.map_preds(v)).collect()
        };
        Ok(RunResult {
            model: job.name.clone(),
            path: job.path.display().to_string(),
            family: pipe.family.kind().to_string(),
            requested_device: requested.to_string(),
            device: dev.actual.clone(),
            device_name: dev.full_name.clone(),
            spec: dev.spec.clone(),
            fell_back: dev.fell_back,
            input: format!("{in_w}x{in_h}"),
            image: self.describe_sets(),
            image_size: match all.as_slice() {
                [(_, one)] => format!("{}x{}", one.width, one.height),
                _ => format!("{} images", all.len()),
            },
            images: all.len(),
            compile_ms,
            cache,
            warmup_iterations: self.warmup,
            warmup_ms,
            warmup_runs,
            tuning: Some(tuning),
            served_threshold: Some(threshold),
            served_threshold_source: Some(threshold_source.label()),
            live_requests,
            live_requests_per_min,
            video_decode_pct,
            repeat,
            stages_ms,
            throughput_fps: if loop_s > 0.0 {
                timed.total_iters as f64 / loop_s
            } else {
                0.0
            },
            pipelined: timed.pipelined,
            detections: first_dets,
            by_resolution: timed.by_resolution(),
            accuracy,
            accuracy_note,
            reference_for: super::scoring::reference_sets(&job.name, &all),
            preds_capped_images: super::search::capped_images(&eval_preds),
            tag_recall,
            grades: Some(grades),
            agreement: None,
            served: record,
            burst: None,
            eval_preds,
            per_image: timed.per_image,
        })
    }

    /// The threshold the service uses for `job` on `device` (the spec it loaded on) and where it
    /// comes from ([`crate::worker::served_threshold`]: the device's profile, else the model's
    /// own threshold, else the run's global one).
    fn served_threshold(&self, job: &Job, device: &str) -> (f32, ThresholdSource) {
        let fallback = match job.confidence_threshold {
            Some(t) => (t, ThresholdSource::Model),
            None => (self.params.confidence_threshold, ThresholdSource::Global),
        };
        crate::worker::served_threshold(&job.device_thresholds, fallback, device)
    }
}

#[cfg(test)]
mod tests;
