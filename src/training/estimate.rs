//! Rough VRAM and time estimates per family and size ([`estimate`]), and the largest batch that
//! fits a GPU ([`suggest_batch`]). **Estimates, not measurements**: the constants below are round
//! numbers from public reports (Ultralytics and Roboflow issue threads, transformers fine-tuning
//! notes) and the 1-epoch smoke runs on an Apple M1 (docs/research/training-m1-2026-10.md); they are good to a factor
//! of about 1.5 and only meant to hide choices that cannot fit and to set expectations. On CUDA the
//! memory of RF-DETR nano and D-FINE S follows full runs on a GTX 1070 Ti instead
//! ([`cuda_memory`]).
//!
//! Model: `vram = base + per_image x batch x (side / default)^2` MB, and
//! `seconds per epoch = images / (images per second x gpu factor) x (imgsz / default)^2`, where
//! images per second are a GTX 1080 class (Pascal) GPU's at the default size and the GPU factor
//! scales them by generation ([`gpu_factor`]). On Apple MPS the per-second numbers are the M1's.
//! `side` is the input size, except for RF-DETR trained multi-scale: rfdetr resizes every sample
//! of a batch to its largest scale ([`rfdetr_max_side`], 544 px for a 384 px nano), so memory
//! follows that side (time follows the input size: the per-second numbers were measured with
//! multi-scale on).

use crate::backend::detect::ComputeCapability;
use crate::resources::catalog::TrainFamily;
use serde::Serialize;

/// Cost constants of one family and size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cost {
    /// Fixed VRAM (weights, optimizer state, CUDA context), MB.
    pub base_mb: u32,
    /// VRAM per image of a batch at the default input size, MB.
    pub per_image_mb: u32,
    /// Training images per second at the default size on a GTX 1080 class GPU.
    pub pascal_img_s: f32,
    /// The same on an Apple M1 (MPS); 0 = not trainable there.
    pub m1_img_s: f32,
}

const fn c(base_mb: u32, per_image_mb: u32, pascal_img_s: f32, m1_img_s: f32) -> Cost {
    Cost {
        base_mb,
        per_image_mb,
        pascal_img_s,
        m1_img_s,
    }
}

/// The cost table. M1 numbers of yolo26n, rfdetr-nano, rfdetr-base and rt-detrv2-s were measured
/// (1 epoch, 31-38 images, docs/research/training-m1-2026-10.md; RF-DETR trains multi-scale above its input size), the
/// other sizes scaled by their compute.
pub fn cost(family: TrainFamily, size: &str) -> Option<Cost> {
    use TrainFamily::*;
    Some(match (family, size) {
        (Yolo26 | Yolo11 | Yolov8, "n") => c(700, 150, 90.0, 5.0),
        (Yolo26 | Yolo11 | Yolov8, "s") => c(900, 260, 60.0, 2.5),
        (Yolo26 | Yolo11 | Yolov8, "m") => c(1200, 450, 30.0, 1.2),
        (Yolo26 | Yolo11 | Yolov8, "l") => c(1400, 560, 22.0, 0.9),
        (Yolo26 | Yolo11 | Yolov8, "x") => c(1800, 800, 13.0, 0.5),
        // Calibrated on an M1 16 GB run (batch 16 at 384 px, multi-scale up to 544 px: over
        // 20.4 GB when it ran out of memory, 1500 + 16 x 650 x (544/384)^2 = 22.4 GB).
        (Rfdetr, "nano") => c(1500, 650, 25.0, 1.0),
        (Rfdetr, "small") => c(1800, 650, 18.0, 0.7),
        (Rfdetr, "medium") => c(2000, 800, 14.0, 0.55),
        (Rfdetr, "base") => c(2000, 850, 12.0, 0.05),
        (Rfdetr, "large") => c(2500, 1100, 8.0, 0.05),
        (Rtdetrv2, "s") => c(1200, 500, 30.0, 1.1),
        (Rtdetrv2, "m") => c(1500, 650, 22.0, 0.8),
        (Rtdetrv2, "l") => c(1800, 850, 16.0, 0.6),
        (Rtdetrv2, "x") => c(2500, 1200, 9.0, 0.35),
        (Dfine, "s") => c(1100, 450, 32.0, 0.0),
        (Dfine, "m") => c(1400, 600, 22.0, 0.0),
        (Dfine, "l") => c(1800, 800, 15.0, 0.0),
        (Dfine, "x") => c(2400, 1100, 9.0, 0.0),
        _ => return None,
    })
}

/// Speed of a CUDA GPU relative to a GTX 1080 (Pascal), by compute capability: Volta 2.0, Turing
/// 1.6, A100 4.0, Ampere consumer 2.2, Ada 3.2, Hopper 6.0, Blackwell 4.5.
pub fn gpu_factor(cc: ComputeCapability) -> f32 {
    match (cc.major, cc.minor) {
        (..=6, _) => 1.0,
        (7, 0..=4) => 2.0,
        (7, _) => 1.6,
        (8, 0) => 4.0,
        (8, 9..) => 3.2,
        (8, _) => 2.2,
        (9, _) => 6.0,
        _ => 4.5,
    }
}

/// Where the estimate is for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Target {
    Cuda(ComputeCapability),
    Mps,
}

/// One estimate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Estimate {
    /// GPU memory the run needs, MB.
    pub vram_mb: u64,
    /// Seconds per epoch over `images` training images.
    pub epoch_s: f64,
    /// The whole run (`epochs` epochs), seconds.
    pub total_s: f64,
}

/// CUDA memory constants `(base_mb, per_image_mb)` where full runs measured them, else None (the
/// [`cost`] table's, which the M1 runs calibrated). From the peak `mem_gb` (PyTorch's
/// `max_memory_reserved`, GiB) of 14 runs on a GTX 1070 Ti (Pascal, AMP fp16) in 2026-10/11, plus
/// [`CUDA_CONTEXT_MB`] (not in that peak):
/// - RF-DETR nano 384 multi-scale (544 px batches): 3.09 GiB at batch 4 (1 run), 5.57-5.62 GiB at
///   batch 8 (10 runs): 648 MiB per image at 544 px, so 323 at 384 (`(384 / 544)^2`), and 568 MiB
///   fixed; rounded up to 325 and 1000 with the context. Its 640 px runs without multi-scale
///   (6.08 GiB at batch 8, 2 runs) come out 24% high: per-image memory grows slower than the area.
/// - D-FINE S 640 at batch 8: 3.38-3.39 GiB (2 runs), split as 400 MiB fixed (a guess: one size
///   cannot separate the two) and 384 per image; 800 with the context.
///
/// The old shared constants said 11.7 GB for RF-DETR nano at batch 8 (2.1x the measured peak), so
/// `multi_scale_on`'s `auto` and the start-of-run warning were wrong on 8 GB cards.
pub fn cuda_memory(family: TrainFamily, size: &str) -> Option<(u32, u32)> {
    match (family, size) {
        (TrainFamily::Rfdetr, "nano") => Some((1000, 325)),
        (TrainFamily::Dfine, "s") => Some((800, 385)),
        _ => None,
    }
}

/// The CUDA context and cuDNN / cuBLAS workspaces PyTorch holds beside its allocator's pool (the
/// measured peaks leave them out), MB.
pub const CUDA_CONTEXT_MB: u32 = 400;

/// `(base_mb, per_image_mb)` on `target`: [`cuda_memory`] on CUDA where measured, else [`cost`]'s.
pub fn memory_cost(family: TrainFamily, size: &str, target: Target) -> Option<(u32, u32)> {
    let c = cost(family, size)?;
    Some(match target {
        Target::Cuda(_) => cuda_memory(family, size).unwrap_or((c.base_mb, c.per_image_mb)),
        Target::Mps => (c.base_mb, c.per_image_mb),
    })
}

/// RF-DETR's patch size and window count per size (rfdetr's `RFDETR*Config`: base uses the
/// DINOv2 14 px patches with 4 windows, every other size 16 px with 2).
pub fn rfdetr_patch_windows(size: &str) -> (u32, u32) {
    if size == "base" { (14, 4) } else { (16, 2) }
}

/// The largest side rfdetr trains an `imgsz` RF-DETR at with its default multi-scale
/// (`expanded_scales`): `(imgsz / (patch x windows) + 5) x patch x windows`
/// (`rfdetr.datasets.coco.compute_multi_scale_scales`; nano 384 -> 544).
pub fn rfdetr_max_side(size: &str, imgsz: u32) -> u32 {
    let (patch, windows) = rfdetr_patch_windows(size);
    let block = patch * windows;
    (imgsz / block + 5) * block
}

/// Estimate a run (see the module docs), RF-DETR with its default multi-scale training. None
/// when the size is unknown or the family does not train on `target`.
pub fn estimate(
    family: TrainFamily,
    size: &str,
    imgsz: u32,
    batch: u32,
    images: usize,
    epochs: u32,
    target: Target,
) -> Option<Estimate> {
    estimate_with(family, size, imgsz, batch, images, epochs, target, true)
}

/// [`estimate`] with RF-DETR's multi-scale training on or off (ignored by the other families).
#[allow(clippy::too_many_arguments)]
pub fn estimate_with(
    family: TrainFamily,
    size: &str,
    imgsz: u32,
    batch: u32,
    images: usize,
    epochs: u32,
    target: Target,
    multi_scale: bool,
) -> Option<Estimate> {
    let cost = cost(family, size)?;
    let vram_mb = memory_estimate(family, size, imgsz, batch, target, multi_scale)?;
    let r = f64::from(imgsz) / f64::from(family.default_imgsz(size));
    let scale = r * r;
    let speed = match target {
        Target::Cuda(cc) => f64::from(cost.pascal_img_s) * f64::from(gpu_factor(cc)),
        Target::Mps => f64::from(cost.m1_img_s),
    };
    if speed <= 0.0 {
        return None;
    }
    let epoch_s = images as f64 / speed * scale;
    Some(Estimate {
        vram_mb,
        epoch_s,
        total_s: epoch_s * f64::from(epochs),
    })
}

/// The largest batch of 1, 2, 4, ..., 64 whose estimate on `target` fits `vram_mb` (90% of it,
/// for the allocator's slack); None when even batch 1 does not. RF-DETR with multi-scale on.
pub fn suggest_batch(
    family: TrainFamily,
    size: &str,
    imgsz: u32,
    vram_mb: u64,
    target: Target,
) -> Option<u32> {
    suggest_batch_with(family, size, imgsz, vram_mb, true, target)
}

/// [`suggest_batch`] with RF-DETR's multi-scale training on or off. Only the memory of `target`
/// counts (its speed does not).
pub fn suggest_batch_with(
    family: TrainFamily,
    size: &str,
    imgsz: u32,
    vram_mb: u64,
    multi_scale: bool,
    target: Target,
) -> Option<u32> {
    let usable = vram_mb.saturating_mul(9) / 10;
    [64u32, 32, 16, 8, 4, 2, 1].into_iter().find(|b| {
        memory_estimate(family, size, imgsz, *b, target, multi_scale).is_some_and(|mb| mb <= usable)
    })
}

/// The VRAM part of [`estimate_with`] alone, MB (no speed needed, so also for a family that does
/// not train on MPS, as [`suggest_batch_with`] always answered).
fn memory_estimate(
    family: TrainFamily,
    size: &str,
    imgsz: u32,
    batch: u32,
    target: Target,
    multi_scale: bool,
) -> Option<u64> {
    let (base_mb, per_image_mb) = memory_cost(family, size, target)?;
    let mem_side = if family == TrainFamily::Rfdetr && multi_scale {
        rfdetr_max_side(size, imgsz)
    } else {
        imgsz
    };
    let r = f64::from(mem_side) / f64::from(family.default_imgsz(size));
    Some(to_u64(
        f64::from(base_mb) + f64::from(per_image_mb) * f64::from(batch) * r * r,
    ))
}

/// The largest batch of 1, 2, 4, ..., 64 that fits `vram_mb` (90% of it) by a measured peak:
/// an earlier run of the same model, input size and multi-scale setting on this GPU peaked at
/// `peak_mb` with `batch` images. Linear in the batch over the fixed part `base_mb` (at most half
/// the peak, so a small run still leaves a per-image cost). None when even batch 1 does not fit.
pub fn batch_from_peak(base_mb: u32, batch: u32, peak_mb: f64, vram_mb: u64) -> Option<u32> {
    if batch == 0 || !peak_mb.is_finite() || peak_mb <= 0.0 {
        return None;
    }
    let base = f64::from(base_mb).min(peak_mb * 0.5);
    let per_image = (peak_mb - base) / f64::from(batch);
    let usable = vram_mb.saturating_mul(9) / 10;
    [64u32, 32, 16, 8, 4, 2, 1]
        .into_iter()
        .find(|b| to_u64(base + per_image * f64::from(*b)) <= usable)
}

/// Inference speed to expect from a size on the service's devices (shown next to the choice).
pub fn latency_hint(family: TrainFamily, size: &str) -> &'static str {
    match (family, size) {
        (_, "n" | "nano" | "s" | "small") => {
            "light: runs on a CPU or an Intel iGPU (UHD 630) at camera rates"
        }
        (_, "m" | "medium" | "base") => {
            "medium: about 2-3x the small model's time; a discrete GPU is best"
        }
        _ => "heavy: needs a discrete GPU for camera streams",
    }
}

/// `f.round()` as `u64`, clamped at 0 and `u64::MAX`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "clamped to the u64 range before the cast"
)]
pub(crate) fn to_u64(f: f64) -> u64 {
    if f.is_nan() || f <= 0.0 {
        0
    } else if f >= u64::MAX as f64 {
        u64::MAX
    } else {
        f.round() as u64
    }
}

/// The median of `v` (the mean of the middle two for an even count); None when empty.
pub(crate) fn median(mut v: Vec<f64>) -> Option<f64> {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    match n {
        0 => None,
        _ if n % 2 == 1 => v.get(n / 2).copied(),
        _ => Some((v.get(n / 2 - 1)? + v.get(n / 2)?) / 2.0),
    }
}

/// "45 s", "12 min", "3.5 h".
pub fn format_duration(s: f64) -> String {
    if s < 90.0 {
        format!("{} s", to_u64(s))
    } else if s < 5400.0 {
        format!("{} min", to_u64(s / 60.0))
    } else {
        format!("{:.1} h", s / 3600.0)
    }
}

#[cfg(test)]
mod tests;
