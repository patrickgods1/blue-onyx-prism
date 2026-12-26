//! Detection with a model of the config in this process (labelling with a model, the
//! self-training loop): the frames go through the benchmark's per-image pipeline
//! ([`crate::benchmark::Bench`]: decode, preprocess, infer, postprocess, the code the workers
//! run), at a given confidence, on the device the model is configured for or the run's device.
//! [`Detector`] is the seam the job uses (tests fake it). A frame that cannot be read gets no result
//! and does not fail the others ([`skipping_unreadable`], for the dataset check too). A job the
//! service queues holds a [`CurrentDetector`], which asks for the current registry generation's
//! runtimes only when it detects ([`RuntimesResolver`]).

use super::triage::Det;
use crate::backend::{CoreOptions, Runtimes};
use crate::benchmark::images::{GroundTruth, ImageSet, SetImage, SetKind};
use crate::benchmark::{ImagePred, ImageRun};
use crate::config::{Config, ModelConfig};
use crate::model::PostParams;
use crate::sync::LockExt;
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// A frame to detect on.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    /// `<scene>/<camera>/<date>/<stem>.jpg`.
    pub frame: String,
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
}

/// What a [`Detector`] found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Detections {
    /// Detections per frame (`<scene>/<camera>/<date>/<stem>.jpg`).
    pub frames: BTreeMap<String, Vec<Det>>,
    /// Canonical spec of the device that ran (`openvino:cpu`, `ort:coreml`; empty if unknown).
    pub device: String,
    /// The cancel flag stopped the run: `frames` holds the frames finished before it.
    pub cancelled: bool,
    /// Seconds before the first frame: the runtime, and the model's read, compile and warm-up
    /// (the benchmark's `compile_ms` + `warmup_ms`). None when not measured (a cancelled run, a
    /// fake).
    pub load_s: Option<f64>,
}

/// Runs a model of the config over frames.
pub trait Detector: Send + Sync {
    /// Detections of `model` (an entry of `config`, enabled or not) at `threshold` on each of
    /// `images`, on `device` (a device spec; None = the model's configured device). A cancel
    /// ends it with the frames finished so far and [`Detections::cancelled`] set.
    fn detect(
        &self,
        config: &Config,
        model: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<Detections>;
}

/// Where a queued job finds the runtimes when it runs (the service: the current registry
/// generation's, read through its `Shared`), so a job queued before a generation restart neither
/// keeps the retired generation's OpenVINO Core and ONNX Runtime alive while it waits nor
/// compiles on them (audit 2026-11, RA-100). Called once per detection or prediction; the answer
/// is dropped when that returns. None: no runtimes to share (the detector makes its own).
pub type RuntimesResolver = Arc<dyn Fn() -> Option<Arc<Mutex<Runtimes>>> + Send + Sync>;

/// The real [`Detector`]: the registry's runtimes when given (the service), else its own from
/// the config (the CLI). A queued job uses [`CurrentDetector`] instead, which asks for the
/// runtimes only when it runs.
pub struct LocalDetector {
    pub config: Config,
    pub runtimes: Option<Arc<Mutex<Runtimes>>>,
    /// Compile the model without the OpenVINO model cache: a throwaway model (the dataset
    /// check's fold models, [`crate::training::refine::predict`]); false for everything else.
    pub no_cache: bool,
}

impl std::fmt::Debug for LocalDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalDetector")
            .field("shared_runtimes", &self.runtimes.is_some())
            .finish_non_exhaustive()
    }
}

impl LocalDetector {
    fn runtimes(&self) -> Result<Arc<Mutex<Runtimes>>> {
        if let Some(rt) = &self.runtimes {
            return Ok(rt.clone());
        }
        own_runtimes(&self.config)
    }
}

/// Runtimes of this process's own, from `c` (the CLI, or nothing to share).
pub(crate) fn own_runtimes(c: &Config) -> Result<Arc<Mutex<Runtimes>>> {
    crate::backend::libs::prepare_environment(c.openvino_dir_effective().as_deref())
        .map_err(anyhow::Error::msg)?;
    let rt = Runtimes::new_with(
        &CoreOptions {
            cache_dir: c.cache_dir_path(),
            intra_threads: c.intra_threads,
            openvino_dir: c.openvino_dir_effective(),
        },
        &c.ort_options(),
    );
    rt.require_any()?;
    Ok(Arc::new(Mutex::new(rt)))
}

/// A [`LocalDetector`] whose runtimes are resolved when it detects ([`RuntimesResolver`]), not
/// when its job is queued: what a queued job of the service holds.
pub struct CurrentDetector {
    pub config: Config,
    pub resolve: RuntimesResolver,
    /// [`LocalDetector::no_cache`].
    pub no_cache: bool,
}

impl std::fmt::Debug for CurrentDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CurrentDetector").finish_non_exhaustive()
    }
}

impl Detector for CurrentDetector {
    fn detect(
        &self,
        config: &Config,
        m: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<Detections> {
        // Held for this detection only (the detector below is dropped with it).
        let local = LocalDetector {
            config: self.config.clone(),
            runtimes: (self.resolve)(),
            no_cache: self.no_cache,
        };
        local.detect(config, m, device, images, threshold, cancel)
    }
}

impl Detector for LocalDetector {
    fn detect(
        &self,
        config: &Config,
        m: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<Detections> {
        if images.is_empty() {
            return Ok(Detections::default());
        }
        let t0 = std::time::Instant::now();
        let model = m.effective_name();
        let job = crate::benchmark::job_for_config(config, m, device)?;
        let set = ImageSet {
            id: "autolabel".into(),
            title: "frames to re-label".into(),
            kind: SetKind::Dir,
            dir: None,
            license: String::new(),
            attribution: String::new(),
            source: String::new(),
            ground_truth: GroundTruth::None,
            scored_labels: None,
            transform: None,
            images: images
                .iter()
                .map(|i| SetImage {
                    file: i.frame.clone(),
                    path: Some(i.path.clone()),
                    width: i.width,
                    height: i.height,
                    tags: Vec::new(),
                    gt: None,
                })
                .collect(),
        };
        let sets = [set];
        let mut bench = crate::benchmark::Bench::new(
            &sets,
            0,
            1,
            PostParams {
                confidence_threshold: threshold,
                nms_iou: config.nms_iou,
            },
        );
        bench.cancel = Some(cancel);
        bench.max_stored_preds = 300;
        bench.no_cache = self.no_cache;
        // Only the detections are kept: read the next frame ahead on every device, CPU too.
        bench.read_ahead = crate::benchmark::ReadAhead::Always;
        // Each frame as it finishes, for a cancelled run.
        let finished: Mutex<BTreeMap<String, Vec<Det>>> = Mutex::default();
        let sink = |r: &ImageRun| {
            finished
                .lock_recover()
                .insert(r.file.clone(), dets_of(&r.preds, threshold));
        };
        bench.on_image = Some(&sink);
        let rt = self.runtimes()?;
        let before_run = t0.elapsed().as_secs_f64();
        let run = match bench.run(&rt, &job, &job.device) {
            Err(e) if crate::benchmark::is_cancelled(&e) => {
                return Ok(Detections {
                    frames: finished.into_inner().unwrap_or_else(|p| p.into_inner()),
                    device: String::new(),
                    cancelled: true,
                    load_s: None,
                });
            }
            r => r.with_context(|| format!("running {model} on the frames"))?,
        };
        if run.per_image.len() != images.len() {
            bail!(
                "{model} returned results for {} of {} frames",
                run.per_image.len(),
                images.len()
            );
        }
        // Everything before the first frame: the runtime above, then the benchmark's own
        // measure of the model's load (read, compile, request) and warm-up.
        let load_s = before_run + (run.compile_ms + run.warmup_ms) / 1000.0;
        let device = if run.spec.is_empty() {
            run.device.clone()
        } else {
            run.spec.clone()
        };
        let frames = run
            .per_image
            .into_iter()
            .map(|r| {
                let dets = dets_of(&r.preds, threshold);
                (r.file, dets)
            })
            .collect();
        Ok(Detections {
            frames,
            device,
            cancelled: false,
            load_s: Some(load_s),
        })
    }
}

/// The detections of an image's predictions at `threshold` or more.
fn dets_of(preds: &[ImagePred], threshold: f32) -> Vec<Det> {
    preds
        .iter()
        .filter(|p| p.confidence >= threshold)
        .map(|p| Det {
            label: p.label.clone(),
            score: p.confidence,
            bbox: p.bbox,
        })
        .collect()
}

/// Whether the detection pipeline can read `img`: its bytes as the benchmark reads them
/// ([`SetImage::bytes`]: gone, unreadable or too large fails) through the decoder the workers use
/// ([`crate::image::decode`]: a damaged JPEG fails).
pub fn readable(img: &Image) -> Result<()> {
    let set = SetImage {
        file: img.frame.clone(),
        path: Some(img.path.clone()),
        width: img.width,
        height: img.height,
        tags: Vec::new(),
        gt: None,
    };
    let bytes = set.bytes()?;
    crate::image::decode(&bytes).map(|_| ())
}

/// Most unreadable frames named in the log line of [`skipping_unreadable`].
const NAMED: usize = 5;

/// `detect` over `images`, surviving frames the pipeline cannot read: the detector runs every
/// image in one pass and fails it whole on one bad image, so after a failure (not a cancel) every
/// image is checked with `readable`, those that fail are left out of the answer (the caller counts
/// a frame without a result, never judging it as "nothing found") and the rest run once more. A
/// failure with every image readable, or a second failure, is the error; a cancel during the check
/// answers no frame, [`Detections::cancelled`]. The good case costs nothing extra. `who` starts the
/// log line.
pub fn skipping_unreadable(
    who: &str,
    images: &[Image],
    detect: &mut dyn FnMut(&[Image]) -> Result<Detections>,
    readable: &dyn Fn(&Image) -> Result<()>,
    cancel: &AtomicBool,
) -> Result<Detections> {
    let first = match detect(images) {
        Err(e) if !crate::training::pyenv::is_cancel(&e) => e,
        r => return r,
    };
    let mut bad: Vec<String> = Vec::new();
    let mut good: Vec<Image> = Vec::new();
    for i in images {
        if cancel.load(Ordering::Relaxed) {
            return Ok(Detections {
                cancelled: true,
                ..Detections::default()
            });
        }
        match readable(i) {
            Ok(()) => good.push(i.clone()),
            Err(e) => bad.push(format!("{}: {e:#}", i.frame)),
        }
    }
    if bad.is_empty() {
        return Err(first);
    }
    tracing::warn!(
        "{who}: {} of {} frames cannot be read and get no result ({}{})",
        bad.len(),
        images.len(),
        bad.iter()
            .take(NAMED)
            .cloned()
            .collect::<Vec<_>>()
            .join("; "),
        if bad.len() > NAMED { "; ..." } else { "" }
    );
    if good.is_empty() {
        return Ok(Detections::default());
    }
    detect(&good).with_context(|| {
        format!(
            "running again without the {} frame(s) that cannot be read (first failure: {first:#})",
            bad.len()
        )
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A queued job's detector asks for the runtimes when it detects, once per detection, and
    /// keeps none of them afterwards (audit 2026-11, RA-100).
    #[test]
    fn the_current_detector_resolves_its_runtimes_per_detection() {
        let rt = Arc::new(Mutex::new(Runtimes::fake(
            crate::backend::fake::FakeScript::new(1, (64, 64)),
        )));
        let asked = Arc::new(AtomicUsize::new(0));
        let (r, n) = (rt.clone(), asked.clone());
        let d = CurrentDetector {
            config: Config::default(),
            resolve: Arc::new(move || {
                n.fetch_add(1, Ordering::Relaxed);
                Some(r.clone())
            }),
            no_cache: false,
        };
        assert_eq!(asked.load(Ordering::Relaxed), 0);
        let m = ModelConfig {
            path: PathBuf::from("/nonexistent/bop-model.onnx"),
            ..ModelConfig::default()
        };
        let image = Image {
            frame: "day/cam/2026-11-23/1.jpg".into(),
            path: PathBuf::from("/nonexistent/1.jpg"),
            width: 8,
            height: 8,
        };
        let cancel = AtomicBool::new(false);
        let config = Config::default();
        for i in 1..=2 {
            let e = d
                .detect(
                    &config,
                    &m,
                    None,
                    std::slice::from_ref(&image),
                    0.5,
                    &cancel,
                )
                .unwrap_err();
            assert!(format!("{e:#}").contains("model file not found"), "{e:#}");
            assert_eq!(asked.load(Ordering::Relaxed), i);
            // The resolver's clone and the test's: the detection kept none.
            assert_eq!(Arc::strong_count(&rt), 2);
        }
    }

    fn image(frame: &str, path: PathBuf) -> Image {
        Image {
            frame: frame.into(),
            path,
            width: 8,
            height: 8,
        }
    }

    #[test]
    fn an_unreadable_frame_is_left_out_and_the_others_are_answered() {
        let dir = crate::test_dirs::TempDir::new("relabel-unreadable");
        let good = dir.join("good.jpg");
        ::image::RgbImage::new(8, 8).save(&good).unwrap();
        let broken = dir.join("broken.jpg");
        std::fs::write(&broken, [0xFF, 0xD8, 0xFF, 0x00, 1, 2, 3]).unwrap();
        let images = [
            image("ir/a/2026-10-21/1.jpg", good.clone()),
            image("ir/a/2026-10-21/2.jpg", broken.clone()),
            image("ir/a/2026-10-21/3.jpg", dir.join("gone.jpg")),
            image("ir/a/2026-10-21/4.jpg", good.clone()),
        ];
        readable(&images[0]).unwrap();
        assert!(readable(&images[1]).is_err(), "a damaged JPEG");
        assert!(
            readable(&images[2]).is_err(),
            "a frame deleted since the selection"
        );
        let cancel = AtomicBool::new(false);
        // A detector like the real one: one pass, failed whole by one image it cannot read.
        let calls = std::cell::RefCell::new(Vec::new());
        let mut detect = |imgs: &[Image]| -> Result<Detections> {
            calls
                .borrow_mut()
                .push(imgs.iter().map(|i| i.frame.clone()).collect::<Vec<_>>());
            for i in imgs {
                readable(i).with_context(|| format!("image {}", i.frame))?;
            }
            Ok(Detections {
                frames: imgs.iter().map(|i| (i.frame.clone(), Vec::new())).collect(),
                device: "ort:cpu".into(),
                cancelled: false,
                load_s: None,
            })
        };
        let d = skipping_unreadable("test", &images, &mut detect, &readable, &cancel).unwrap();
        let answered: Vec<&str> = d.frames.keys().map(String::as_str).collect();
        assert_eq!(answered, ["ir/a/2026-10-21/1.jpg", "ir/a/2026-10-21/4.jpg"]);
        assert!(!d.cancelled);
        assert_eq!(
            calls.borrow().len(),
            2,
            "the batch, then the readable frames once"
        );
        // All readable: one pass. A failure with every frame readable is the error.
        calls.borrow_mut().clear();
        let ok = [images[0].clone(), images[3].clone()];
        assert_eq!(
            skipping_unreadable("test", &ok, &mut detect, &readable, &cancel)
                .unwrap()
                .frames
                .len(),
            2
        );
        assert_eq!(calls.borrow().len(), 1);
        let mut broken_model = |_: &[Image]| -> Result<Detections> { bail!("no device") };
        let e =
            skipping_unreadable("test", &ok, &mut broken_model, &readable, &cancel).unwrap_err();
        assert_eq!(e.to_string(), "no device");
        // Nothing readable: no answer, no error (the caller says so of every frame).
        let none = [images[1].clone(), images[2].clone()];
        assert!(
            skipping_unreadable("test", &none, &mut detect, &readable, &cancel)
                .unwrap()
                .frames
                .is_empty()
        );
    }

    /// A cancel neither starts the look at every image nor waits for its end.
    #[test]
    fn a_cancel_does_not_look_at_every_image() {
        let images = [
            image("ir/a/2026-10-21/1.jpg", PathBuf::from("1.jpg")),
            image("ir/a/2026-10-21/2.jpg", PathBuf::from("2.jpg")),
        ];
        let cancel = AtomicBool::new(false);
        let looked = AtomicUsize::new(0);
        let look = |_: &Image| -> Result<()> {
            looked.fetch_add(1, Ordering::Relaxed);
            // Cancel pressed during the look.
            cancel.store(true, Ordering::Relaxed);
            Ok(())
        };
        let mut stopped =
            |_: &[Image]| -> Result<Detections> { Err(crate::benchmark::Cancelled.into()) };
        let e = skipping_unreadable("test", &images, &mut stopped, &look, &cancel).unwrap_err();
        assert!(crate::benchmark::is_cancelled(&e), "{e:#}");
        assert_eq!(looked.load(Ordering::Relaxed), 0);
        let mut failing = |_: &[Image]| -> Result<Detections> { bail!("a bad image") };
        let d = skipping_unreadable("test", &images, &mut failing, &look, &cancel).unwrap();
        assert!(d.cancelled && d.frames.is_empty(), "{d:?}");
        assert_eq!(looked.load(Ordering::Relaxed), 1);
    }
}
