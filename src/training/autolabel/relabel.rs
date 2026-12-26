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
use anyhow::{Result, bail};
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

/// The context of a [`Detector`]'s error of the pass itself (loading the model, an image, an
/// inference; not a cancel): the frames finished before it ([`skipping_unreadable`] keeps them). An
/// error without it came before the pass (no runtime, no model file).
#[derive(Debug)]
pub struct PassFailed {
    pub model: String,
    /// The device asked for: which one ran is known only at the end of a pass.
    pub device: String,
    pub finished: BTreeMap<String, Vec<Det>>,
}

impl std::fmt::Display for PassFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "running {} on the frames", self.model)
    }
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
        // Each frame as it finishes, for a cancelled or failed run.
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
            Ok(r) => r,
            Err(e) => {
                let finished = finished.into_inner().unwrap_or_else(|p| p.into_inner());
                if crate::benchmark::is_cancelled(&e) {
                    return Ok(Detections {
                        frames: finished,
                        device: String::new(),
                        cancelled: true,
                        load_s: None,
                    });
                }
                return Err(e.context(PassFailed {
                    model,
                    device: job.device.clone(),
                    finished,
                }));
            }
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

/// Most unreadable frames a log line of [`skipping_unreadable`] names.
const NAMED: usize = 5;

/// Most passes of [`skipping_unreadable`]: each loads the model again.
const MAX_PASSES: usize = 10;

/// `detect` over `images`, surviving frames the pipeline cannot read. The detector takes the images in
/// order and fails the whole pass at one it cannot read, so that is the first without a result
/// ([`PassFailed`]). When that one can be read, the model itself failed, and its failure is the error
/// (no other image is read). Else the frames finished are kept, every image left is checked with
/// `readable`, those that fail are left out of the answer (the caller counts a frame without a result,
/// never judging it as "nothing found") and the rest run again (retention deletes frames during a
/// run). After [`MAX_PASSES`] the answer is what finished. A cancel during a look answers that too,
/// [`Detections::cancelled`]. The good case costs nothing extra. `log` gets what happened.
pub fn skipping_unreadable(
    images: &[Image],
    detect: &mut dyn FnMut(&[Image]) -> Result<Detections>,
    readable: &dyn Fn(&Image) -> Result<()>,
    log: &mut dyn FnMut(&str),
    cancel: &AtomicBool,
) -> Result<Detections> {
    let mut done: BTreeMap<String, Vec<Det>> = BTreeMap::new();
    let mut device = String::new();
    let mut left = images.to_vec();
    let mut bad: Vec<String> = Vec::new();
    for pass in 1.. {
        let e = match detect(&left) {
            Ok(mut d) => {
                d.frames.append(&mut done);
                return Ok(d);
            }
            Err(e) if crate::training::pyenv::is_cancel(&e) => return Err(e),
            Err(e) => e,
        };
        let Some(f) = e.downcast_ref::<PassFailed>() else {
            return Err(e);
        };
        done.extend(f.finished.clone());
        device.clone_from(&f.device);
        left.retain(|i| !done.contains_key(&i.frame));
        let known = bad.len();
        let mut rest = left.into_iter();
        let first = rest
            .next()
            .and_then(|i| Some(format!("{}: {:#}", i.frame, readable(&i).err()?)));
        let Some(first) = first else {
            return Err(if known == 0 {
                e
            } else {
                e.context(format!(
                    "running again without the {known} frame(s) that cannot be read"
                ))
            });
        };
        log(&format!(
            "the pass over the frames failed ({e:#}); looking for images that cannot be read"
        ));
        bad.push(first);
        let mut good = Vec::new();
        for i in rest {
            if cancel.load(Ordering::Relaxed) {
                return Ok(Detections {
                    frames: done,
                    cancelled: true,
                    ..Detections::default()
                });
            }
            match readable(&i) {
                Ok(()) => good.push(i),
                Err(why) => bad.push(format!("{}: {why:#}", i.frame)),
            }
        }
        left = good;
        let found = bad.len() - known;
        let named: Vec<&str> = bad
            .iter()
            .skip(known)
            .take(NAMED)
            .map(String::as_str)
            .collect();
        log(&format!(
            "{found} of {} frames cannot be read and get no result ({}{})",
            images.len(),
            named.join("; "),
            if found > NAMED { "; ..." } else { "" }
        ));
        if left.is_empty() {
            break;
        }
        if pass == MAX_PASSES {
            log(&format!(
                "images went during each of {MAX_PASSES} passes: the {} frames left get no result",
                left.len()
            ));
            break;
        }
    }
    Ok(Detections {
        frames: done,
        device,
        ..Detections::default()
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
            let mut finished = BTreeMap::new();
            for i in imgs {
                if let Err(e) = readable(i) {
                    return Err(pass_failed(e, finished));
                }
                finished.insert(i.frame.clone(), Vec::new());
            }
            Ok(Detections {
                frames: finished,
                device: "ort:cpu".into(),
                cancelled: false,
                load_s: None,
            })
        };
        let d = skipping_unreadable(&images, &mut detect, &readable, &mut |_| {}, &cancel).unwrap();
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
            skipping_unreadable(&ok, &mut detect, &readable, &mut |_| {}, &cancel)
                .unwrap()
                .frames
                .len(),
            2
        );
        assert_eq!(calls.borrow().len(), 1);
        let mut broken_model = |_: &[Image]| -> Result<Detections> { bail!("no device") };
        let e = skipping_unreadable(&ok, &mut broken_model, &readable, &mut |_| {}, &cancel)
            .unwrap_err();
        assert_eq!(e.to_string(), "no device");
        // The model's own failure during the pass costs one look: the image it stopped at.
        let looked = std::cell::Cell::new(0);
        let look = |i: &Image| {
            looked.set(looked.get() + 1);
            readable(i)
        };
        let mut fails = |_: &[Image]| -> Result<Detections> {
            Err(pass_failed(anyhow::anyhow!("no device"), BTreeMap::new()))
        };
        let e = skipping_unreadable(&ok, &mut fails, &look, &mut |_| {}, &cancel).unwrap_err();
        assert_eq!(format!("{e:#}"), "running m on the frames: no device");
        assert_eq!(looked.get(), 1);
        // Nothing readable: no answer, no error (the caller says so of every frame).
        let none = [images[1].clone(), images[2].clone()];
        assert!(
            skipping_unreadable(&none, &mut detect, &readable, &mut |_| {}, &cancel)
                .unwrap()
                .frames
                .is_empty()
        );
    }

    fn pass_failed(e: anyhow::Error, finished: BTreeMap<String, Vec<Det>>) -> anyhow::Error {
        e.context(PassFailed {
            model: "m".into(),
            device: "auto".into(),
            finished,
        })
    }

    /// The real detector hands back the frames it finished before an image it cannot read.
    #[test]
    fn the_local_detector_keeps_the_frames_it_finished() {
        let dir = crate::test_dirs::TempDir::new("relabel-local");
        let images = on_disk(&dir, 4);
        std::fs::remove_file(&images[2].path).unwrap();
        let model = dir.join("fake.onnx");
        std::fs::write(&model, b"").unwrap();
        let script = crate::backend::fake::FakeScript::new(1, (64, 64));
        let detector = LocalDetector {
            config: Config::default(),
            runtimes: Some(Arc::new(Mutex::new(Runtimes::fake(script)))),
            no_cache: true,
        };
        let entry = ModelConfig {
            path: model,
            family: crate::model::ModelFamilyKind::Yolo26,
            device: Some("openvino:cpu".into()),
            ..ModelConfig::default()
        };
        let cancel = AtomicBool::new(false);
        let mut detect =
            |i: &[Image]| detector.detect(&Config::default(), &entry, None, i, 0.5, &cancel);
        let e = detect(&images).unwrap_err();
        let f = e.downcast_ref::<PassFailed>().unwrap();
        let finished: Vec<&String> = f.finished.keys().collect();
        assert_eq!(finished, [&images[0].frame, &images[1].frame], "{e:#}");
        assert_eq!(f.device, "openvino:cpu");
        let d = skipping_unreadable(&images, &mut detect, &readable, &mut |_| {}, &cancel).unwrap();
        assert_eq!(d.frames.len(), 3);
    }

    /// A detector that finishes its frames up to the first whose image is gone, and loses one more
    /// image (of `goes`, in order) as each pass starts.
    fn losing<'a>(
        goes: &'a [PathBuf],
        asked: &'a std::cell::RefCell<Vec<usize>>,
    ) -> impl FnMut(&[Image]) -> Result<Detections> + 'a {
        move |imgs: &[Image]| {
            let pass = asked.borrow().len();
            asked.borrow_mut().push(imgs.len());
            if let Some(p) = goes.get(pass) {
                std::fs::remove_file(p).unwrap();
            }
            let mut finished = BTreeMap::new();
            for i in imgs {
                if let Err(e) = readable(i) {
                    return Err(pass_failed(e, finished));
                }
                finished.insert(i.frame.clone(), Vec::new());
            }
            Ok(Detections {
                frames: finished,
                device: "ort:cpu".into(),
                ..Detections::default()
            })
        }
    }

    /// `n` frames with an image each in `dir`.
    fn on_disk(dir: &std::path::Path, n: usize) -> Vec<Image> {
        (0..n)
            .map(|i| {
                let path = dir.join(format!("{i:02}.jpg"));
                ::image::RgbImage::new(8, 8).save(&path).unwrap();
                image(&format!("ir/a/2026-10-21/{i:02}.jpg"), path)
            })
            .collect()
    }

    /// Images that go one after another while the model runs (retention) cost the run those frames
    /// alone, and no pass runs a finished frame again.
    #[test]
    fn an_image_that_goes_in_every_pass_costs_only_its_frame() {
        let dir = crate::test_dirs::TempDir::new("relabel-goes");
        let images = on_disk(&dir, 6);
        let goes = [images[1].path.clone(), images[4].path.clone()];
        let asked = std::cell::RefCell::new(Vec::new());
        let mut log = Vec::new();
        let d = skipping_unreadable(
            &images,
            &mut losing(&goes, &asked),
            &readable,
            &mut |l| log.push(l.to_string()),
            &AtomicBool::new(false),
        )
        .unwrap();
        let answered: Vec<&str> = d.frames.keys().map(|k| &k[16..18]).collect();
        assert_eq!(answered, ["00", "02", "03", "05"]);
        assert_eq!(d.device, "ort:cpu");
        // Frame 0 finished in the first pass, 2 and 3 in the second.
        assert_eq!(*asked.borrow(), [6, 4, 1]);
        assert!(
            log.iter().any(|l| l.contains("01.jpg")) && log.iter().any(|l| l.contains("04.jpg")),
            "{log:?}"
        );
        // Said before the images are looked at, with the reason of the model.
        assert!(log[0].starts_with("the pass over the frames failed (running m on the frames: "));
    }

    /// Nothing is left to run when the last image is the one that went: the finished frames are the
    /// answer, with the device.
    #[test]
    fn an_image_that_goes_last_needs_no_other_pass() {
        let dir = crate::test_dirs::TempDir::new("relabel-goes-last");
        let images = on_disk(&dir, 3);
        let goes = [images[2].path.clone()];
        let asked = std::cell::RefCell::new(Vec::new());
        let d = skipping_unreadable(
            &images,
            &mut losing(&goes, &asked),
            &readable,
            &mut |_| {},
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!((d.frames.len(), d.device.as_str()), (2, "auto"));
        assert!(!d.cancelled);
        assert_eq!(*asked.borrow(), [3]);
    }

    /// Passes without an end are not tried (each loads the model again); what finished is kept.
    #[test]
    fn the_passes_are_bounded() {
        let dir = crate::test_dirs::TempDir::new("relabel-bounded");
        // Every second image goes, one per pass, and two pairs are left.
        let images = on_disk(&dir, 2 * MAX_PASSES + 4);
        let goes: Vec<PathBuf> = images
            .iter()
            .skip(1)
            .step_by(2)
            .map(|i| i.path.clone())
            .collect();
        let asked = std::cell::RefCell::new(Vec::new());
        let mut log = Vec::new();
        let d = skipping_unreadable(
            &images,
            &mut losing(&goes, &asked),
            &readable,
            &mut |l| log.push(l.to_string()),
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(asked.borrow().len(), MAX_PASSES);
        assert_eq!((d.frames.len(), d.device.as_str()), (MAX_PASSES, "auto"));
        assert!(!d.cancelled);
        assert!(
            log.last()
                .unwrap()
                .contains("the 4 frames left get no result")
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
            bail!("gone")
        };
        let mut stopped =
            |_: &[Image]| -> Result<Detections> { Err(crate::benchmark::Cancelled.into()) };
        let e =
            skipping_unreadable(&images, &mut stopped, &look, &mut |_| {}, &cancel).unwrap_err();
        assert!(crate::benchmark::is_cancelled(&e), "{e:#}");
        assert_eq!(looked.load(Ordering::Relaxed), 0);
        let mut failing = |_: &[Image]| -> Result<Detections> {
            Err(pass_failed(anyhow::anyhow!("a bad image"), BTreeMap::new()))
        };
        let d = skipping_unreadable(&images, &mut failing, &look, &mut |_| {}, &cancel).unwrap();
        assert!(d.cancelled && d.frames.is_empty(), "{d:?}");
        assert_eq!(looked.load(Ordering::Relaxed), 1);
    }
}
