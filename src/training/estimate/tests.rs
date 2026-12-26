//! Tests of the VRAM and time estimates ([`super`]): every family and size, the suggested batch and
//! the durations' text.

use super::*;

#[test]
fn every_family_and_size_has_a_cost() {
    for f in TrainFamily::ALL {
        for s in f.sizes() {
            let c = cost(f, s).unwrap_or_else(|| panic!("{f} {s}"));
            assert!(c.base_mb > 0 && c.per_image_mb > 0 && c.pascal_img_s > 0.0);
            assert_eq!(c.m1_img_s > 0.0, f.mps_ok(), "{f} {s}");
        }
    }
    assert!(cost(TrainFamily::Yolo26, "nano").is_none());
}

#[test]
fn larger_sizes_cost_more() {
    for f in TrainFamily::ALL {
        let sizes = f.sizes();
        for w in sizes.windows(2) {
            let (a, b) = (cost(f, w[0]).unwrap(), cost(f, w[1]).unwrap());
            assert!(b.per_image_mb >= a.per_image_mb, "{f} {w:?}");
            assert!(b.pascal_img_s <= a.pascal_img_s, "{f} {w:?}");
        }
    }
}

#[test]
fn estimate_scales_with_batch_size_and_resolution() {
    let cc = Target::Cuda(ComputeCapability::new(6, 1));
    let e = estimate(TrainFamily::Yolo26, "n", 640, 16, 900, 10, cc).unwrap();
    assert_eq!(e.vram_mb, 700 + 150 * 16);
    assert!((e.epoch_s - 10.0).abs() < 1e-9, "{e:?}");
    assert!((e.total_s - 100.0).abs() < 1e-9);
    // Twice the side: four times the per-image memory and time.
    let big = estimate(TrainFamily::Yolo26, "n", 1280, 16, 900, 10, cc).unwrap();
    assert_eq!(big.vram_mb, 700 + 150 * 16 * 4);
    assert!((big.epoch_s - 40.0).abs() < 1e-9);
    // Ada is 3.2x a Pascal card.
    let ada = estimate(
        TrainFamily::Yolo26,
        "n",
        640,
        16,
        900,
        10,
        Target::Cuda(ComputeCapability::new(8, 9)),
    )
    .unwrap();
    assert!((ada.epoch_s - 10.0 / f64::from(3.2f32)).abs() < 1e-9);
    // M1, measured constants.
    let m1 = estimate(TrainFamily::Rfdetr, "nano", 384, 4, 38, 1, Target::Mps).unwrap();
    assert!((m1.epoch_s - 38.0).abs() < 1e-9);
    assert!(estimate(TrainFamily::Dfine, "s", 640, 4, 10, 1, Target::Mps).is_none());
}

const PASCAL: Target = Target::Cuda(ComputeCapability { major: 6, minor: 1 });

#[test]
fn batch_suggestion_fits_the_card() {
    // 8 GB: YOLO26 s at 640 fits batch 16 (900 + 260 x 16 = 5060 MB), not 32.
    assert_eq!(
        suggest_batch(TrainFamily::Yolo26, "s", 640, 8192, PASCAL),
        Some(16)
    );
    // 4 GB GTX 1650 class: RF-DETR large does not fit at all.
    assert_eq!(
        suggest_batch(TrainFamily::Rfdetr, "large", 704, 3000, PASCAL),
        None
    );
    // RF-DETR nano 384 trains at up to 544 px: on CUDA 1000 + 325 x 4 x 2.007 = 3609 MB of
    // 3686 usable (measured 3.1 GiB + the context at batch 4); 1500 + 650 x 2 x 2.007 =
    // 4109 MB > 3686 by the M1's constants.
    assert_eq!(
        suggest_batch(TrainFamily::Rfdetr, "nano", 384, 4096, PASCAL),
        Some(4)
    );
    assert_eq!(
        suggest_batch(TrainFamily::Rfdetr, "nano", 384, 4096, Target::Mps),
        Some(1)
    );
    assert_eq!(
        suggest_batch_with(TrainFamily::Rfdetr, "nano", 384, 4096, false, PASCAL),
        Some(8)
    );
    assert_eq!(
        suggest_batch_with(TrainFamily::Rfdetr, "nano", 384, 4096, false, Target::Mps),
        Some(2)
    );
    // The GTX 1070 Ti (8 GB) these were measured on trains batch 8 with multi-scale.
    assert_eq!(
        suggest_batch(TrainFamily::Rfdetr, "nano", 384, 8192, PASCAL),
        Some(8)
    );
    assert_eq!(
        suggest_batch(TrainFamily::Yolo26, "n", 640, 100_000, PASCAL),
        Some(64)
    );
}

/// The CUDA memory estimate against the peaks measured on a GTX 1070 Ti (`mem_gb`, GiB, plus
/// [`CUDA_CONTEXT_MB`]): never under, at most 30% over; and the start-of-run figure for
/// RF-DETR nano at batch 8 is 6.2 GB, no longer 11.7 GB. MPS keeps the M1's constants.
#[test]
fn the_cuda_memory_follows_the_measured_runs() {
    // (family, size, imgsz, batch, multi-scale, peak GiB: the largest of the runs)
    let runs = [
        (TrainFamily::Rfdetr, "nano", 384, 4, true, 3.086),
        (TrainFamily::Rfdetr, "nano", 384, 8, true, 5.617),
        (TrainFamily::Rfdetr, "nano", 640, 8, false, 6.080),
        (TrainFamily::Dfine, "s", 640, 8, false, 3.391),
    ];
    for (f, size, imgsz, batch, ms, gib) in runs {
        let e = estimate_with(f, size, imgsz, batch, 1, 1, PASCAL, ms).unwrap();
        let measured = gib * 1024.0 + f64::from(CUDA_CONTEXT_MB);
        let ratio = e.vram_mb as f64 / measured;
        assert!(
            (1.0..=1.3).contains(&ratio),
            "{f} {size} {imgsz} b{batch}: {} MB for {measured:.0} ({ratio:.2})",
            e.vram_mb
        );
    }
    let e = estimate(TrainFamily::Rfdetr, "nano", 384, 8, 1, 1, PASCAL).unwrap();
    assert_eq!(e.vram_mb, 6218);
    let m1 = estimate(TrainFamily::Rfdetr, "nano", 384, 8, 1, 1, Target::Mps).unwrap();
    assert_eq!(
        m1.vram_mb,
        1500 + to_u64(650.0 * 8.0 * (544.0f64 / 384.0).powi(2))
    );
    // Unmeasured ones keep the shared table on CUDA too.
    assert_eq!(
        memory_cost(TrainFamily::Rfdetr, "small", PASCAL),
        Some((1800, 650))
    );
    assert_eq!(
        memory_cost(TrainFamily::Dfine, "s", Target::Mps),
        Some((1100, 450))
    );
}

/// Run 20261027-071956-7f1c: RF-DETR nano 384 at batch 16 on a 16 GB M1 (the page suggested
/// 16) needed over 20 GB and ran out of memory; the share of a 16 GB Mac now suggests 4.
#[test]
fn rfdetr_nano_on_a_16_gb_mac_suggests_a_batch_that_fits() {
    let mem = crate::training::estimate::to_u64(
        16.0 * 1024.0 * crate::training::capability::MPS_MEMORY_SHARE,
    );
    let b = suggest_batch(TrainFamily::Rfdetr, "nano", 384, mem, Target::Mps).unwrap();
    assert!(b <= 4, "{b}");
    assert_eq!(b, 4);
    let e = estimate(TrainFamily::Rfdetr, "nano", 384, 16, 1, 1, Target::Mps).unwrap();
    assert!(e.vram_mb > 20_000, "{e:?}");
    // Multi-scale off: memory at the input size.
    assert_eq!(
        suggest_batch_with(TrainFamily::Rfdetr, "nano", 384, mem, false, Target::Mps),
        Some(8)
    );
    let off = estimate_with(
        TrainFamily::Rfdetr,
        "nano",
        384,
        4,
        1,
        1,
        Target::Mps,
        false,
    );
    assert_eq!(off.unwrap().vram_mb, 1500 + 650 * 4);
    // Time follows the input size either way.
    let on = estimate(TrainFamily::Rfdetr, "nano", 384, 4, 38, 1, Target::Mps).unwrap();
    assert!((on.epoch_s - 38.0).abs() < 1e-9);
}

#[test]
fn rfdetr_multi_scale_sides_follow_rfdetr() {
    // compute_multi_scale_scales(resolution, expanded_scales=True, patch, windows)[-1]
    assert_eq!(rfdetr_max_side("nano", 384), 544);
    assert_eq!(rfdetr_max_side("small", 512), 672);
    assert_eq!(rfdetr_max_side("medium", 576), 736);
    assert_eq!(rfdetr_max_side("base", 560), 840);
    assert_eq!(rfdetr_max_side("large", 704), 864);
    // Other families ignore multi-scale.
    let cc = Target::Cuda(ComputeCapability::new(8, 6));
    assert_eq!(
        estimate_with(TrainFamily::Yolo26, "n", 640, 8, 1, 1, cc, true),
        estimate_with(TrainFamily::Yolo26, "n", 640, 8, 1, 1, cc, false)
    );
}

#[test]
fn a_measured_peak_sets_the_batch() {
    // 4 images peaked at 7 GB of a 16 GB share (9830 MB, 8847 usable): per image
    // (7168 - 1500) / 4 = 1417 MB; batch 4 fits, 8 (12836 MB) does not.
    assert_eq!(batch_from_peak(1500, 4, 7168.0, 9830), Some(4));
    // Lower measured peak than the estimate: a larger batch.
    assert_eq!(batch_from_peak(1500, 4, 3000.0, 9830), Some(16));
    // Base at most half the peak: 1 image at 2000 MB costs 1000 MB per image.
    assert_eq!(batch_from_peak(1500, 1, 2000.0, 4000), Some(2));
    assert_eq!(batch_from_peak(1500, 4, 50_000.0, 9830), None);
    assert_eq!(batch_from_peak(1500, 0, 1000.0, 9830), None);
    assert_eq!(batch_from_peak(1500, 4, f64::NAN, 9830), None);
}

#[test]
fn gpu_generations_order() {
    let f = |a, b| gpu_factor(ComputeCapability::new(a, b));
    assert_eq!(f(6, 1), 1.0);
    assert_eq!(f(7, 5), 1.6);
    assert_eq!(f(8, 6), 2.2);
    assert_eq!(f(8, 9), 3.2);
    assert_eq!(f(12, 0), 4.5);
}

#[test]
fn durations_read_well() {
    assert_eq!(format_duration(42.4), "42 s");
    assert_eq!(format_duration(600.0), "10 min");
    assert_eq!(format_duration(4.0 * 3600.0), "4.0 h");
    assert_eq!(to_u64(-3.0), 0);
    assert_eq!(to_u64(f64::NAN), 0);
}

#[test]
fn the_median_is_the_middle_value_or_the_mean_of_the_middle_two() {
    assert_eq!(median(vec![]), None);
    assert_eq!(median(vec![7.0, 1.0, 3.0]), Some(3.0));
    assert_eq!(median(vec![9.0, 1.0, 4.0, 2.0]), Some(3.0));
}
