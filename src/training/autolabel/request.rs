//! What to label how ([`AutolabelRequest`], stored with a queued job): the labelers' sizes, the
//! options with their defaults (also those a request stored without them gets), what is refused
//! ([`AutolabelRequest::validate`]) and the weights a run needs ([`AutolabelRequest::resources`]).

use super::{FrameFilter, MAX_LIMIT, MISSING_UNREVIEWED_LIMIT, models, night, triage};
use crate::resources::catalog::{self as res_catalog, Resource};
use crate::resources::hf_token;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// MM-Grounding-DINO checkpoint size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GdinoSize {
    Tiny,
    Base,
    Large,
}

impl GdinoSize {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "tiny" | "t" | "swin-t" => Some(GdinoSize::Tiny),
            "base" | "b" | "swin-b" => Some(GdinoSize::Base),
            "large" | "l" | "swin-l" => Some(GdinoSize::Large),
            _ => None,
        }
    }
    pub const fn key(self) -> &'static str {
        match self {
            GdinoSize::Tiny => "mm-gdino-tiny",
            GdinoSize::Base => "mm-gdino-base",
            GdinoSize::Large => "mm-gdino-large",
        }
    }
}

/// Qwen3-VL checkpoint size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VlmSize {
    #[serde(rename = "qwen3-vl-2b")]
    Qwen2b,
    #[serde(rename = "qwen3-vl-4b")]
    Qwen4b,
    #[serde(rename = "qwen3-vl-8b")]
    Qwen8b,
}

impl VlmSize {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "2b" | "qwen3-vl-2b" => Some(VlmSize::Qwen2b),
            "4b" | "qwen3-vl-4b" => Some(VlmSize::Qwen4b),
            "8b" | "qwen3-vl-8b" => Some(VlmSize::Qwen8b),
            _ => None,
        }
    }
    pub const fn key(self) -> &'static str {
        match self {
            VlmSize::Qwen2b => "qwen3-vl-2b",
            VlmSize::Qwen4b => "qwen3-vl-4b",
            VlmSize::Qwen8b => "qwen3-vl-8b",
        }
    }
}

/// What to label how.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutolabelRequest {
    pub frames: FrameFilter,
    /// MM-Grounding-DINO (None = off).
    pub gdino: Option<GdinoSize>,
    /// SAM 3 in MM-Grounding-DINO's seat (`gdino` is None then). Its boxes never triage `accept`.
    #[serde(default)]
    pub sam3: bool,
    /// RF-DETR L for the COCO classes.
    pub rfdetr: bool,
    /// Qwen3-VL crop check (None = off).
    pub vlm: Option<VlmSize>,
    /// SigLIP 2 species ranking.
    pub siglip: bool,
    /// Label with this model instead of the labelers: a configured model's name, `local:<file>`
    /// or `resource:<catalog id>` ([`models::resolve`]).
    #[serde(default)]
    pub with_model: Option<String>,
    /// Score threshold of `with_model`'s boxes.
    pub threshold: f32,
    /// Device of `with_model` for this run only (a device spec; None = the model's device).
    #[serde(default)]
    pub device: Option<String>,
    /// GPU of the labelers (`cuda:N` of
    /// [`Capability::cuda_options`](crate::training::capability::Capability::cuda_options); None =
    /// the automatic pick). [`plan_autolabel`](super::plan_autolabel) stores the device it resolved
    /// to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu: Option<String>,
    /// Pre-accept `with_model`'s boxes at this score or more (None = every box `review`).
    #[serde(default)]
    pub model_accept_score: Option<f32>,
    /// Only look for real objects with no label on reviewed frames, with `with_model`
    /// ([`triage::apply_missing`], [`plan_autolabel`](super::plan_autolabel) sets the frames it
    /// needs).
    #[serde(default)]
    pub missing_only: bool,
    /// The user confirmed a restrictive (non-commercial / personal use) licence of a catalog
    /// model the run installs or adds.
    #[serde(default)]
    pub confirm_license: bool,
    pub gdino_threshold: f32,
    /// SAM 3's own score threshold, before fusion: higher means fewer boxes and missed faint
    /// objects. Not part of the frames' marker, so a rerun at another value needs `again=1`.
    #[serde(default = "default_sam3_threshold")]
    pub sam3_threshold: f32,
    pub rfdetr_threshold: f32,
    /// Triage: both labelers agree at this fused score or more to `accept`.
    pub accept_score: f32,
    /// The class list (default `collect.classes`).
    #[serde(default)]
    pub classes: Option<Vec<String>>,
    #[serde(default)]
    pub allow_large: bool,
    /// A cancel while the frames are labelled keeps the finished ones: they are triaged and
    /// written like a finished run's (with the `auto_run` marker, so a rerun of the same
    /// labelers resumes after them) and the run ends with a "stopped by Cancel" summary. Off: a
    /// cancel discards everything.
    #[serde(default = "yes")]
    pub keep_on_cancel: bool,
    /// Ask Qwen3-VL about a frame's boxes in batches ([`VLM_BATCH`] per call) instead of one
    /// by one.
    #[serde(default = "yes")]
    pub vlm_batch: bool,
    /// Check only the boxes with a fused score of at least this with Qwen3-VL (None = every box;
    /// a request stored before this default keeps None). [`VLM_SAMPLE`] of the boxes below it are
    /// asked anyway, so the cutoff can be audited.
    #[serde(default)]
    pub vlm_min_score: Option<f32>,
    /// Load and decode the next frame on a background thread while the GPU labels this one.
    #[serde(default = "yes")]
    pub prefetch: bool,
    /// Start even when the memory commit check would refuse ([`crate::training::commit::gate`]):
    /// "Start anyway" / `--ignore-memory-check`. Kept with the queued job, never in the config.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub ignore_memory_check: bool,
    /// Night and IR frames of a labelers run: the labelers also look at a copy enhanced by this mode
    /// ([`night`]; None or `none` = off; a run with a model ignores it). [`Self::new`] sets
    /// [`night::DEFAULT_NIGHT_ENHANCE`], and so does a request stored without the key (an import's
    /// chained run, a queued job), so every run without an explicit choice gets the default; an
    /// explicit off is stored as `null` and stays off.
    #[serde(default = "default_night_enhance")]
    pub night_enhance: Option<crate::model::enhance::Preprocess>,
    /// MegaDetector v6 as an extra labeler on night and IR frames ([`night`]; its animals named by
    /// SigLIP 2, which it needs). Its boxes never triage `accept`.
    #[serde(default)]
    pub mdv6: bool,
    /// MegaDetector's own score threshold.
    #[serde(default = "default_mdv6_threshold")]
    pub mdv6_threshold: f32,
    /// A `missing_only` run also proposes on the unreviewed frames the model never trained or
    /// validated on ([`triage::unreviewed_scope`]): its boxes join them as pending `auto` boxes with
    /// the model as their labeler, and its votes go on the boxes it finds again. Reviewed frames are
    /// treated as before. [`Self::new`] sets it; a request stored before it reads as off.
    #[serde(default)]
    pub missing_unreviewed: bool,
    /// Most unreviewed frames of such a run ([`MISSING_UNREVIEWED_LIMIT`]).
    #[serde(default = "default_missing_unreviewed_limit")]
    pub missing_unreviewed_limit: usize,
}

/// Boxes per Qwen3-VL call when [`AutolabelRequest::vlm_batch`] is on.
pub const VLM_BATCH: usize = 8;

/// Default of [`AutolabelRequest::vlm_min_score`]: below it boxes were 5% real on public sets and
/// none on a fixed camera (docs/training/autolabel.md, "Measuring auto-label").
pub const SUGGESTED_VLM_MIN_SCORE: f32 = 0.15;

/// Share of the boxes below [`AutolabelRequest::vlm_min_score`] the VLM is asked about anyway.
pub const VLM_SAMPLE: f32 = 0.02;

/// Default of [`AutolabelRequest::sam3_threshold`].
pub const SAM3_THRESHOLD: f32 = 0.3;

const fn yes() -> bool {
    true
}

const fn default_sam3_threshold() -> f32 {
    SAM3_THRESHOLD
}

#[allow(
    clippy::unnecessary_wraps,
    reason = "serde's default takes the field's type"
)]
const fn default_night_enhance() -> Option<crate::model::enhance::Preprocess> {
    Some(night::DEFAULT_NIGHT_ENHANCE)
}

const fn default_missing_unreviewed_limit() -> usize {
    MISSING_UNREVIEWED_LIMIT
}

const fn default_mdv6_threshold() -> f32 {
    night::MDV6_THRESHOLD
}

impl AutolabelRequest {
    /// The defaults: MM-Grounding-DINO tiny, RF-DETR L, Qwen3-VL 2B, SigLIP 2.
    pub fn new(frames: FrameFilter) -> Self {
        Self {
            frames,
            gdino: Some(GdinoSize::Tiny),
            sam3: false,
            rfdetr: true,
            vlm: Some(VlmSize::Qwen2b),
            siglip: true,
            with_model: None,
            threshold: models::DEFAULT_THRESHOLD,
            device: None,
            gpu: None,
            model_accept_score: None,
            missing_only: false,
            confirm_license: false,
            gdino_threshold: 0.2,
            sam3_threshold: SAM3_THRESHOLD,
            ignore_memory_check: false,
            rfdetr_threshold: 0.3,
            accept_score: triage::ACCEPT_SCORE,
            classes: None,
            allow_large: false,
            keep_on_cancel: true,
            vlm_batch: true,
            vlm_min_score: Some(SUGGESTED_VLM_MIN_SCORE),
            prefetch: true,
            night_enhance: Some(night::DEFAULT_NIGHT_ENHANCE),
            mdv6: false,
            mdv6_threshold: night::MDV6_THRESHOLD,
            missing_unreviewed: true,
            missing_unreviewed_limit: MISSING_UNREVIEWED_LIMIT,
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (k, v) in [
            ("threshold", self.threshold),
            ("gdino threshold", self.gdino_threshold),
            ("sam3 threshold", self.sam3_threshold),
            ("rfdetr threshold", self.rfdetr_threshold),
            ("accept score", self.accept_score),
            ("MegaDetector threshold", self.mdv6_threshold),
        ] {
            if !(v.is_finite() && (0.01..=1.0).contains(&v)) {
                bail!("{k} must be between 0.01 and 1, got {v}");
            }
        }
        if self.with_model.is_none() && self.gdino.is_none() && !self.sam3 && !self.rfdetr {
            bail!("no labeler: enable MM-Grounding-DINO, SAM 3 or RF-DETR, or pass --with-model");
        }
        if self.sam3 && self.with_model.is_some() {
            bail!(
                "SAM 3 is one of the labelers, and a run with a model (--with-model) uses that \
                 model alone: remove --sam3 or --with-model"
            );
        }
        if self.sam3 && self.gdino.is_some() {
            bail!("SAM 3 takes MM-Grounding-DINO's place: choose one of them");
        }
        if self.mdv6 && self.with_model.is_some() {
            bail!(
                "MegaDetector is one of the labelers, and a run with a model (--with-model) uses \
                 that model alone: remove --mdv6 or --with-model"
            );
        }
        if !(1..=MAX_LIMIT).contains(&self.missing_unreviewed_limit) {
            bail!("the unreviewed frames' limit must be between 1 and {MAX_LIMIT}");
        }
        if self.mdv6 && !self.siglip {
            bail!(
                "MegaDetector names its animal boxes with SigLIP 2's species ranking: turn SigLIP 2 \
                 on, or MegaDetector off"
            );
        }
        if self.missing_only && self.with_model.is_none() {
            bail!(
                "finding missing labels needs a trained model to look with: add --with-model \
                 <name> (Auto-label tab, Advanced: Label with a model)"
            );
        }
        if self.missing_only && self.model_accept_score.is_some() {
            bail!(
                "finding missing labels pre-accepts nothing, you check every box it proposes: \
                 remove --accept-score-model (on the pages: leave Pre-accept empty)"
            );
        }
        if let Some(v) = self.model_accept_score {
            if self.with_model.is_none() {
                bail!("the model accept score applies to a run with a model (--with-model)");
            }
            if !(v.is_finite() && (0.01..=1.0).contains(&v)) {
                bail!("model accept score must be between 0.01 and 1, got {v}");
            }
            if v < self.threshold {
                bail!(
                    "model accept score {v} is below the threshold {}: raise it to the threshold \
                     or more (boxes under the threshold are never proposed)",
                    self.threshold
                );
            }
        }
        if let Some(d) = &self.device {
            if self.with_model.is_none() {
                bail!(
                    "a device applies to a run with a model (--with-model); the labelers run on \
                     the training GPU"
                );
            }
            models::canonical_device(d)?;
        }
        if let Some(g) = super::super::capability::gpu_arg(self.gpu.as_deref())?
            && self.with_model.is_some()
        {
            bail!(
                "a GPU ({g}) applies to the labelers; a run with a model (--with-model) takes a \
                 device instead (--device ort:cuda:N, openvino:gpu.N, ...)"
            );
        }
        if let Some(v) = self.vlm_min_score
            && !(v.is_finite() && v > 0.0 && v <= 1.0)
        {
            bail!("VLM minimum score must be above 0 and at most 1, got {v}");
        }
        Ok(())
    }

    /// The checkpoints the labelers need (none for `with_model`).
    pub fn resources(&self) -> Vec<&'static Resource> {
        if self.with_model.is_some() {
            return Vec::new();
        }
        let mut v = Vec::new();
        if let Some(g) = self
            .gdino
            .and_then(|g| res_catalog::autolabel_weights(g.key()))
        {
            v.push(g);
        }
        if self.sam3
            && let Some(s) = hf_token::sam3_resource()
        {
            v.push(s);
        }
        if self.rfdetr
            && let Some(r) = res_catalog::base_weights(res_catalog::TrainFamily::Rfdetr, "large")
        {
            v.push(r);
        }
        if let Some(q) = self
            .vlm
            .and_then(|q| res_catalog::autolabel_weights(q.key()))
        {
            v.push(q);
        }
        if self.siglip
            && let Some(s) = res_catalog::autolabel_weights("siglip2-base")
        {
            v.push(s);
        }
        if self.mdv6
            && let Some(m) = night::mdv6_weights()
        {
            v.push(m);
        }
        v
    }
}
