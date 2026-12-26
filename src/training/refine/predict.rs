//! Running a fold model over its held-out frames, in this process ([`FoldPredictor`], the seam the
//! job's tests fake). The real one ([`LocalPredictor`]) goes through the auto-label's
//! [`LocalDetector`] (the benchmark's per-image pipeline: the code the workers run) with a model
//! entry built for the fold's ONNX and class file ([`model_entry`]) on a copy of the config that is
//! never saved: a fold model never appears in the config, the Config page or `/v1/vision/custom`.
//! A frame the pipeline cannot read (deleted since the selection, a damaged JPEG) is left out of
//! the answer instead of failing the fold ([`skipping_unreadable`]); the benchmark and auto-label
//! paths are unchanged. A quick check ([`super::quick`]) runs its configured model the same way,
//! with that model's own entry ([`FoldModel::entry`]) instead of a built one.

use crate::backend::Runtimes;
use crate::benchmark::images::SetImage;
use crate::config::{Config, ModelConfig};
use crate::model::ModelFamilyKind;
use crate::sync::LockExt;
use crate::training::autolabel::relabel::{
    Detections, Detector, Image, LocalDetector, RuntimesResolver, own_runtimes,
};
use anyhow::{Context as _, Result};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

/// A trained fold model (from [`crate::training::job::TrainOutput`]), or the model of a quick
/// check ([`super::quick`]).
#[derive(Debug, Clone, PartialEq)]
pub struct FoldModel {
    /// `refine-fold-<k>`; a quick check's model's configured name.
    pub name: String,
    pub onnx: PathBuf,
    /// Its class file (`<name>.yaml` beside the ONNX).
    pub yaml: PathBuf,
    pub family: ModelFamilyKind,
    pub classes: Vec<String>,
    /// A quick check: the model's config entry as it is configured (its own family, class file and
    /// device; [`super::quick::predict_entry`] took off what would hide detections), used instead
    /// of [`model_entry`]'s. None for a fold model.
    pub entry: Option<ModelConfig>,
}

/// Runs a fold model over frames.
pub trait FoldPredictor: Send + Sync {
    /// Detections of `model` at `threshold` or more on each of `images` (keyed by
    /// [`Image::frame`]). A cancel ends it with the frames finished so far and
    /// [`Detections::cancelled`] set.
    fn predict(
        &self,
        model: &FoldModel,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<Detections>;
}

/// The config entry of `m`: disabled, its own class file, the default device (a quick check's
/// model: [`FoldModel::entry`]). Used on a copy of the config only, never saved.
pub fn model_entry(m: &FoldModel) -> ModelConfig {
    if let Some(e) = &m.entry {
        return e.clone();
    }
    ModelConfig {
        name: Some(m.name.clone()),
        path: m.onnx.clone(),
        family: m.family,
        classes: Some(m.yaml.clone()),
        enabled: false,
        ..ModelConfig::default()
    }
}

/// The real [`FoldPredictor`]: the current registry generation's runtimes when it has a resolver
/// (the service: asked at each prediction, never kept past it, so a check queued before a
/// generation restart uses the new generation's; audit 2026-11, RA-100), else the runtimes given,
/// else its own, made once for the whole check (the CLI).
pub struct LocalPredictor {
    config: Config,
    resolve: Option<RuntimesResolver>,
    runtimes: Mutex<Option<Arc<Mutex<Runtimes>>>>,
}

impl std::fmt::Debug for LocalPredictor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalPredictor").finish_non_exhaustive()
    }
}

impl FoldModel {
    /// A throwaway fold model (no config entry of its own), not a quick check's configured one.
    pub fn is_fold_model(&self) -> bool {
        self.entry.is_none()
    }
}

impl LocalPredictor {
    /// A predictor on `config` (a copy: nothing is saved), sharing `runtimes` when given.
    pub fn new(config: Config, runtimes: Option<Arc<Mutex<Runtimes>>>) -> Self {
        Self {
            config,
            resolve: None,
            runtimes: Mutex::new(runtimes),
        }
    }

    /// A predictor on `config` that asks `resolve` for the runtimes at each prediction (a queued
    /// job of the service); when it answers none, its own are made once.
    pub fn resolving(config: Config, resolve: RuntimesResolver) -> Self {
        Self {
            config,
            resolve: Some(resolve),
            runtimes: Mutex::new(None),
        }
    }

    fn runtimes(&self) -> Result<Arc<Mutex<Runtimes>>> {
        if let Some(rt) = self.resolve.as_ref().and_then(|r| r()) {
            return Ok(rt);
        }
        let mut slot = self.runtimes.lock_recover();
        if let Some(rt) = slot.as_ref() {
            return Ok(rt.clone());
        }
        let rt = own_runtimes(&self.config)?;
        *slot = Some(rt.clone());
        Ok(rt)
    }
}

impl FoldPredictor for LocalPredictor {
    fn predict(
        &self,
        model: &FoldModel,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<Detections> {
        // The runtimes (made on the first call of a CLI check) count toward the model's load.
        let t0 = std::time::Instant::now();
        let detector = LocalDetector {
            config: self.config.clone(),
            runtimes: Some(self.runtimes()?),
            // A fold model is compiled once and thrown away: its blob would only fill the
            // OpenVINO cache (about 60 MB each). A quick check's configured model keeps it.
            no_cache: model.is_fold_model(),
        };
        let runtimes_s = t0.elapsed().as_secs_f64();
        let entry = model_entry(model);
        let mut d = skipping_unreadable(
            images,
            &mut |imgs| detector.detect(&self.config, &entry, None, imgs, threshold, cancel),
            &readable,
        )?;
        d.load_s = d.load_s.map(|l| l + runtimes_s);
        Ok(d)
    }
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
/// image is checked with `readable`, those that fail are left out of the answer (the job's writer
/// passes over a frame without a result, with a warning, never judging it as "nothing found") and
/// the rest run once more. A failure with every image readable, or a second failure, is the
/// error. The good case costs nothing extra.
pub fn skipping_unreadable(
    images: &[Image],
    detect: &mut dyn FnMut(&[Image]) -> Result<Detections>,
    readable: &dyn Fn(&Image) -> Result<()>,
) -> Result<Detections> {
    let first = match detect(images) {
        Ok(d) => return Ok(d),
        Err(e) => e,
    };
    let mut bad: Vec<String> = Vec::new();
    let good: Vec<Image> = images
        .iter()
        .filter(|i| match readable(i) {
            Ok(()) => true,
            Err(e) => {
                bad.push(format!("{}: {e:#}", i.frame));
                false
            }
        })
        .cloned()
        .collect();
    if bad.is_empty() {
        return Err(first);
    }
    tracing::warn!(
        "refine check: {} of {} frames cannot be read and are not checked ({}{})",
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
mod tests;
