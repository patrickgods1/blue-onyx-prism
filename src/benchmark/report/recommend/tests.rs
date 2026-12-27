//! Tests of the recommended device ([`super`]): agreement, failures, the noise margin, grades, and
//! the measured `auto` order.

use super::super::test_support::*;
use super::*;
use crate::benchmark::grade::Grade;

#[test]
fn recommends_fastest_agreeing_device() {
    let m = model(
        vec![
            dev("ort:coreml", 105.0, scene()),
            dev("openvino:cpu", 37.0, scene()),
            dev("ort:cpu", 60.0, scene()),
        ],
        Some("ort:coreml"),
    );
    assert_eq!(m.reference.as_deref(), Some("openvino:cpu"));
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation.contains("1.62x faster than ort:cpu"),
        "{}",
        m.recommendation
    );
    let cpu = &m.devices[1];
    assert_eq!(cpu.agreement().unwrap().verdict, Verdict::Reference);
    assert_eq!(m.devices[0].agreement().unwrap().verdict, Verdict::Agrees);
    assert_eq!(m.fastest().unwrap().device, "openvino:cpu");
}

#[test]
fn disagreeing_device_is_never_recommended() {
    let m = model(
        vec![
            dev("ort:coreml", 20.0, vec![]),
            dev("openvino:cpu", 89.0, scene()),
            dev("ort:cpu", 70.0, scene()),
        ],
        None,
    );
    assert_eq!(
        m.devices[0].agreement().unwrap().verdict,
        Verdict::Disagrees
    );
    assert!(!m.devices[0].eligible(&m.devices));
    assert_eq!(m.recommended.as_deref(), Some("ort:cpu"));
    assert!(
        m.recommendation.contains("excluded"),
        "{}",
        m.recommendation
    );
    // ...even though it is the fastest row.
    assert_eq!(m.fastest().unwrap().device, "ort:coreml");
}

#[test]
fn failed_and_fallback_runs_are_excluded() {
    let mut fb = dev("openvino:gpu", 5.0, scene());
    fb.run.as_mut().unwrap().fell_back = true;
    let m = model(
        vec![failed("ort:coreml"), fb, dev("openvino:cpu", 40.0, scene())],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    let m = model(vec![failed("ort:coreml"), failed("openvino:cpu")], None);
    assert_eq!(m.recommended, None);
    assert_eq!(m.reference, None);
    assert!(m.recommendation.contains("no device could run"));
}

#[test]
fn noise_margin_keeps_the_configured_device() {
    // Configured ort:coreml is 4% slower than the fastest: kept.
    let devices = || {
        vec![
            dev("ort:coreml", 41.6, scene()),
            dev("openvino:cpu", 40.0, scene()),
        ]
    };
    let m = model(devices(), Some("ort:coreml"));
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    assert!(
        m.recommendation.contains("within 5%"),
        "{}",
        m.recommendation
    );
    // Without a configured device (or configured elsewhere) the fastest wins.
    assert_eq!(
        model(devices(), None).recommended.as_deref(),
        Some("openvino:cpu")
    );
    // 6% slower: switch.
    let m = model(
        vec![
            dev("ort:coreml", 42.4, scene()),
            dev("openvino:cpu", 40.0, scene()),
        ],
        Some("ort:coreml"),
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    // A configured device that disagrees is not kept even when within the margin.
    let m = model(
        vec![
            dev("ort:coreml", 40.5, vec![]),
            dev("openvino:cpu", 40.0, scene()),
        ],
        Some("ort:coreml"),
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
}

#[test]
fn ort_cpu_is_the_reference_without_openvino() {
    let m = model(
        vec![
            dev("ort:coreml", 44.0, scene()),
            dev("ort:cpu", 89.0, scene()),
        ],
        None,
    );
    assert_eq!(m.reference.as_deref(), Some("ort:cpu"));
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    // No CPU device at all: unchecked, still recommended, with a note.
    let m = model(vec![dev("ort:coreml", 44.0, scene())], None);
    assert_eq!(m.reference, None);
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    assert!(
        m.recommendation.contains("not checked"),
        "{}",
        m.recommendation
    );
}

#[test]
fn grades_drive_recommendation_and_ranking() {
    // ort:coreml is faster (A speed) but less accurate (C): 0.6*2 + 0.4*4 = 2.8;
    // openvino:cpu: accuracy A, speed B: 0.6*4 + 0.4*3 = 3.6 -> wins.
    let m = model(
        vec![
            graded("ort:coreml", 40.0, Some(0.55)),
            graded("openvino:cpu", 60.0, Some(0.75)),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation.starts_with("overall A"),
        "{}",
        m.recommendation
    );
    assert_eq!(m.recommended_grades().unwrap().overall, Grade::A);
    // Configured device kept only when as accurate.
    let m = model(
        vec![
            graded("ort:coreml", 61.0, Some(0.745)),
            graded("openvino:cpu", 60.0, Some(0.75)),
        ],
        Some("ort:coreml"),
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));

    // Same letter grades and accuracy within noise (yolo26n: OpenVINO f16 on ARM is ~1 AP
    // off): the clearly faster device wins, and the reason reads as a speedup.
    let m = model(
        vec![
            graded("ort:coreml", 14.4, Some(0.481)),
            graded("openvino:cpu", 35.0, Some(0.490)),
            graded("ort:cpu", 33.7, Some(0.481)),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    assert!(
        m.recommendation.contains("2.34x faster than ort:cpu"),
        "{}",
        m.recommendation
    );
    // A faster but clearly less accurate device loses, and the reason says so.
    let m = model(
        vec![
            graded("ort:coreml", 40.0, Some(0.55)),
            graded("openvino:cpu", 60.0, Some(0.75)),
        ],
        None,
    );
    assert!(
        m.recommendation
            .contains("ort:coreml is 1.50x faster (40.0 ms) but less accurate"),
        "{}",
        m.recommendation
    );

    let mut a = model(vec![graded("openvino:cpu", 30.0, Some(0.5))], None);
    a.model = "small".into();
    let mut b = model(vec![graded("ort:coreml", 45.0, Some(0.8))], None);
    b.model = "big".into();
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![a, b]);
    let rank = r.ranking();
    assert_eq!(rank.len(), 2);
    assert_eq!((rank[0].rank, rank[0].model.as_str()), (1, "big"));
    assert_eq!(rank[0].overall, Grade::A);
    assert_eq!(rank[1].device, "openvino:cpu");
}

#[test]
fn roc_auc_metric_drives_tie_ranking_and_text() {
    // AUC within 0.01 of the best counts as equal (the AUC scale): the faster device wins.
    let m = model(
        vec![
            graded_auc("ort:coreml", 14.0, Some(0.952)),
            graded_auc("openvino:cpu", 35.0, Some(0.960)),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:coreml"));
    assert!(
        m.recommendation.contains("accuracy A by ROC AUC"),
        "{}",
        m.recommendation
    );
    // 0.015 apart is a real difference on the AUC scale (it would tie for AP50).
    let m = model(
        vec![
            graded_auc("ort:coreml", 14.0, Some(0.945)),
            graded_auc("openvino:cpu", 35.0, Some(0.960)),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    let ap = model(
        vec![
            graded("ort:coreml", 14.0, Some(0.745)),
            graded("openvino:cpu", 35.0, Some(0.760)),
        ],
        None,
    );
    assert_eq!(ap.recommended.as_deref(), Some("ort:coreml"));
    // Ranking rows say which metric graded them.
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m.clone()]);
    let rows = r.ranking();
    assert_eq!(rows[0].metric, AccuracyMetric::RocAuc);
    assert_eq!(rows[0].accuracy_score, Some(0.960));
    assert_eq!(r.accuracy_metric(), AccuracyMetric::RocAuc);
}

#[test]
fn speed_order_is_fastest_first_among_the_recommendable() {
    // Faster first; the CPU reference is in it too (the plan keeps the CPU last).
    let m = model(
        vec![
            dev("openvino:gpu.0", 41.6, scene()),
            dev("openvino:cpu", 80.0, scene()),
            dev("ort:directml:0", 10.5, scene()),
            dev("ort:directml:1", 109.2, scene()),
        ],
        None,
    );
    assert_eq!(
        speed_order(&m.devices),
        [
            "ort:directml:0",
            "openvino:gpu.0",
            "openvino:cpu",
            "ort:directml:1"
        ]
    );
    assert_eq!(m.recommended.as_deref(), Some(speed_order(&m.devices)[0]));

    // Failed runs, fallback runs and devices that disagree with the reference are out.
    let mut fb = dev("openvino:gpu.0", 5.0, scene());
    fb.run.as_mut().unwrap().fell_back = true;
    let m = model(
        vec![
            failed("ort:directml:0"),
            fb,
            dev("ort:directml:1", 3.0, vec![]),
            dev("openvino:cpu", 80.0, scene()),
        ],
        None,
    );
    assert!(!m.devices[2].eligible(&m.devices));
    assert_eq!(speed_order(&m.devices), ["openvino:cpu"]);

    // Accuracy: within the tie of the best counts as equal (speed decides); clearly less
    // accurate devices are out, however fast.
    let m = model(
        vec![
            graded("ort:directml:0", 10.0, Some(0.480)),
            graded("openvino:gpu.0", 40.0, Some(0.490)),
            graded("ort:directml:1", 5.0, Some(0.40)),
            graded("openvino:cpu", 90.0, Some(0.488)),
        ],
        None,
    );
    assert_eq!(m.reference.as_deref(), Some("openvino:cpu"));
    assert_eq!(
        speed_order(&m.devices),
        ["ort:directml:0", "openvino:gpu.0", "openvino:cpu"]
    );
    // B7: the same devices without a CPU reference are not checked, and an unchecked device
    // is never put in the measured order beside another one.
    let m = model(
        vec![
            graded("ort:directml:0", 10.0, Some(0.480)),
            graded("openvino:gpu.0", 40.0, Some(0.490)),
        ],
        None,
    );
    assert_eq!(m.reference, None);
    assert!(speed_order(&m.devices).is_empty());

    // Nothing ran: empty (the static ranking stays).
    let m = model(vec![failed("ort:directml:0")], None);
    assert!(speed_order(&m.devices).is_empty());
}

#[test]
fn auto_order_needs_the_same_gpus() {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    let gtx = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "NVIDIA GeForce GTX 1070 Ti".into(),
        vram_mb: 8060,
        index: 0,
        discrete: true,
        cuda: None,
    };
    let uhd = GpuAdapter {
        vendor: GpuVendor::Intel,
        name: "Intel(R) UHD Graphics 630".into(),
        vram_mb: 128,
        index: 1,
        discrete: false,
        cuda: None,
    };
    let hw = HardwareInfo::new("windows", "x86_64", vec![gtx.clone(), uhd.clone()]);
    // Recorded by an older version without the CUDA facts: still the same GPUs.
    let recorded = HardwareSummary {
        os: "windows".into(),
        arch: "x86_64".into(),
        cpu: "Intel(R) Core(TM) i5-8600K CPU @ 3.60GHz".into(),
        gpus: vec![
            "#0 NVIDIA GeForce GTX 1070 Ti (NVIDIA, discrete, 8060 MB VRAM)".into(),
            "#1 Intel(R) UHD Graphics 630 (Intel, integrated, 128 MB VRAM)".into(),
        ],
    };
    assert!(recorded.same_gpus(&hw));
    let mut m = model(
        vec![
            dev("openvino:gpu.0", 41.6, scene()),
            dev("ort:directml:0", 10.5, scene()),
            dev("openvino:cpu", 90.0, scene()),
        ],
        None,
    );
    m.model = "IPcam-general".into();
    let mut failed_only = model(vec![failed("openvino:gpu.0")], None);
    failed_only.model = "yolo26n".into();
    let results = BenchmarkResults::new(recorded.clone(), Default::default(), vec![m, failed_only]);
    let d = |s: &str| *crate::backend::spec::parse(s).unwrap().device().unwrap();
    assert_eq!(
        results.auto_order("ipcam-general.onnx", &hw),
        Some(vec![
            d("ort:directml:0"),
            d("openvino:gpu.0"),
            d("openvino:cpu")
        ])
    );
    assert_eq!(results.auto_order("yolo26n", &hw), None);
    assert_eq!(results.auto_order("other", &hw), None);

    // Keyed by the resolved model path, for the models asked about only.
    let mut cfg = Config::default();
    let entry = |name: &str, path: &str| ModelConfig {
        name: Some(name.into()),
        path: path.into(),
        ..ModelConfig::default()
    };
    cfg.models = vec![
        entry("IPcam-general", "models/IPcam-general.onnx"),
        entry("yolo26n", "models/yolo26n.xml"),
    ];
    let orders = auto_orders(Some(&results), &cfg, &cfg.models, &hw);
    assert_eq!(orders.len(), 1);
    assert_eq!(
        orders[&cfg.data_path(Path::new("models/IPcam-general.onnx"))][0],
        d("ort:directml:0")
    );
    assert!(auto_orders(None, &cfg, &cfg.models, &hw).is_empty());

    // Another GPU set (a card added, swapped or reordered): results are stale.
    for gpus in [
        vec![uhd.clone()],
        vec![
            GpuAdapter {
                index: 0,
                ..uhd.clone()
            },
            GpuAdapter {
                index: 1,
                ..gtx.clone()
            },
        ],
        vec![
            GpuAdapter {
                name: "NVIDIA GeForce RTX 3060".into(),
                ..gtx.clone()
            },
            uhd.clone(),
        ],
    ] {
        let other = HardwareInfo::new("windows", "x86_64", gpus);
        assert!(!recorded.same_gpus(&other));
        assert_eq!(results.auto_order("IPcam-general", &other), None);
    }
    assert!(!recorded.same_gpus(&HardwareInfo::new("linux", "x86_64", hw.gpus.clone())));
}

/// `d` with a burst test of `requests` requests, `refused` of them without an answer.
fn bursted(mut d: DeviceResult, requests: usize, refused: usize) -> DeviceResult {
    d.run.as_mut().unwrap().burst = Some(crate::benchmark::burst::BurstResult {
        requests,
        answered: requests - refused,
        ..Default::default()
    });
    d
}

/// N60: the fastest as accurate device is not recommended while it refuses over 5% of the burst
/// requests and another as accurate one does not; a device that sent none was not tested.
#[test]
fn a_device_that_refuses_a_burst_is_not_recommended() {
    let sweep = |gpu: (usize, usize), cpu: (usize, usize)| {
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), gpu.0, gpu.1),
            bursted(graded("openvino:cpu", 20.0, Some(0.9)), cpu.0, cpu.1),
        ]
    };
    let m = model(sweep((144, 126), (144, 7)), None);
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    // The faster one is as accurate: the text says what it did.
    assert!(
        m.recommendation.ends_with(
            "full request p50 20.0 ms; passed over: ort:directml:0 (10.0 ms) refused 126 of 144 \
             burst requests"
        ),
        "{}",
        m.recommendation
    );
    // None answered is a refusal too.
    let m = model(sweep((96, 96), (96, 0)), None);
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    // No burst requests on either, or exactly 5%: as without a burst test.
    for gpu in [(0, 0), (100, 5)] {
        let m = model(sweep(gpu, (0, 0)), None);
        assert_eq!(m.recommended.as_deref(), Some("ort:directml:0"), "{gpu:?}");
        assert!(
            !m.recommendation.contains("refused"),
            "{}",
            m.recommendation
        );
    }
    // A slower one that refuses lost by its speed: the text compares with it as ever.
    let m = model(sweep((144, 0), (144, 126)), None);
    assert_eq!(m.recommended.as_deref(), Some("ort:directml:0"));
    assert!(
        m.recommendation.contains("2.00x faster than openvino:cpu")
            && !m.recommendation.contains("refused"),
        "{}",
        m.recommendation
    );
    // The other one keeps up but finds less: still the accurate one, with its refusals.
    let m = model(
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), 144, 126),
            bursted(graded("openvino:cpu", 20.0, Some(0.5)), 144, 0),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("ort:directml:0"));
    assert!(
        m.recommendation.ends_with(
            "; ort:directml:0 refused 126 of 144 burst requests, and no other device is as accurate"
        ),
        "{}",
        m.recommendation
    );
}

/// N60: when every device as accurate refuses too many, the lowest refused share wins (the shares,
/// not the counts), speed only between equal ones, and the text gives each one's count.
#[test]
fn the_lowest_refused_share_wins_when_every_device_refuses() {
    let sweep = |gpu: (usize, usize), cpu: (usize, usize)| {
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), gpu.0, gpu.1),
            bursted(graded("openvino:cpu", 20.0, Some(0.9)), cpu.0, cpu.1),
        ]
    };
    let m = model(sweep((144, 126), (144, 20)), None);
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation.ends_with(
            "; openvino:cpu refused 20 of 144 burst requests, and no other device as accurate \
             refused a smaller share: ort:directml:0 (10.0 ms) refused 126 of 144 burst requests"
        ),
        "{}",
        m.recommendation
    );
    // 30 of 100 is less than 20 of 50.
    let m = model(sweep((50, 20), (100, 30)), None);
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    // Equal shares: the fastest.
    let m = model(sweep((144, 72), (100, 50)), None);
    assert_eq!(m.recommended.as_deref(), Some("ort:directml:0"));
    assert!(
        m.recommendation.ends_with(
            "; ort:directml:0 refused 72 of 144 burst requests, and no other device as accurate \
             refused a smaller share: openvino:cpu (20.0 ms) refused 50 of 100 burst requests"
        ),
        "{}",
        m.recommendation
    );
}

/// The text compares with other devices only when there were some: neither for a device alone nor
/// where the others were left out because they do not agree with the reference.
#[test]
fn a_refusal_is_compared_only_with_devices_that_were_compared() {
    let own = "; openvino:cpu refused 126 of 144 burst requests";
    let cpu = || bursted(graded("openvino:cpu", 20.0, Some(0.9)), 144, 126);
    let alone = model(vec![cpu()], None);
    assert_eq!(alone.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        alone.recommendation.ends_with(own),
        "{}",
        alone.recommendation
    );
    let mut odd = graded("ort:directml:0", 10.0, Some(0.9));
    odd.run.as_mut().unwrap().detections.clear();
    let m = model(vec![odd, cpu()], None);
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation.contains(&format!("{own}; excluded (")),
        "{}",
        m.recommendation
    );
}

/// Every device as accurate that lost for its refusals is named, not only the fastest.
#[test]
fn every_device_passed_over_for_a_burst_is_named() {
    let m = model(
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), 144, 126),
            bursted(graded("openvino:gpu.0", 15.0, Some(0.9)), 144, 90),
            bursted(graded("openvino:cpu", 20.0, Some(0.9)), 144, 0),
        ],
        None,
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"));
    assert!(
        m.recommendation.ends_with(
            "; passed over: ort:directml:0 (10.0 ms) refused 126 of 144 burst requests, \
             openvino:gpu.0 (15.0 ms) refused 90 of 144 burst requests"
        ),
        "{}",
        m.recommendation
    );
}

/// N60: the configured device within the noise margin is not kept when it refuses a burst the
/// best device answers, and the text names it; it is kept when that one refuses as much.
#[test]
fn a_configured_device_that_refuses_a_burst_is_not_kept() {
    let sweep = |refused: usize| {
        vec![
            bursted(graded("ort:directml:0", 41.0, Some(0.9)), 144, 126),
            bursted(graded("openvino:cpu", 40.0, Some(0.9)), 144, refused),
        ]
    };
    for refused in [0, 20] {
        let m = model(sweep(refused), Some("ort:directml:0"));
        assert_eq!(m.recommended.as_deref(), Some("openvino:cpu"), "{refused}");
        assert!(
            m.recommendation
                .ends_with("ort:directml:0 (41.0 ms) refused 126 of 144 burst requests"),
            "{}",
            m.recommendation
        );
    }
    let m = model(sweep(126), Some("ort:directml:0"));
    assert_eq!(m.recommended.as_deref(), Some("ort:directml:0"));
    assert!(
        m.recommendation.contains("the configured device")
            && m.recommendation.ends_with(
                "; ort:directml:0 refused 126 of 144 burst requests, and no other device as \
                 accurate refused a smaller share: openvino:cpu (40.0 ms) refused 126 of 144 burst \
                 requests"
            ),
        "{}",
        m.recommendation
    );
}

/// A configured device that is kept as within the noise margin says too which faster one was
/// passed over.
#[test]
fn a_kept_configured_device_names_the_one_passed_over() {
    let m = model(
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), 144, 126),
            bursted(graded("openvino:cpu", 40.0, Some(0.9)), 144, 0),
            bursted(graded("openvino:gpu.0", 41.0, Some(0.9)), 144, 0),
        ],
        Some("openvino:gpu.0"),
    );
    assert_eq!(m.recommended.as_deref(), Some("openvino:gpu.0"));
    assert!(
        m.recommendation.ends_with(
            "within 5% of the best, openvino:cpu (40.0 ms); passed over: ort:directml:0 (10.0 ms) \
             refused 126 of 144 burst requests"
        ),
        "{}",
        m.recommendation
    );
}

/// N60: in the measured `auto` order a device that refused too many burst requests comes after the
/// ones as accurate that kept up, and stays in it. Without a refusal, or with nothing but refusals,
/// the order is by speed.
#[test]
fn a_device_that_refuses_a_burst_comes_later_in_the_auto_order() {
    let specs = [
        "ort:directml:0",
        "openvino:gpu.0",
        "ort:directml:1",
        "openvino:cpu",
    ];
    // Each device's sent and refused burst requests, the fastest device first.
    let sweep = |bursts: [(usize, usize); 4]| {
        let devices = specs.iter().zip(bursts).zip([10.0, 20.0, 30.0, 40.0]);
        let devices = devices
            .map(|((spec, (sent, refused)), p50)| {
                bursted(graded(spec, p50, Some(0.9)), sent, refused)
            })
            .collect();
        model(devices, None)
    };
    // Both groups by speed, not by the refused share (the second refused more than the first).
    let m = sweep([(144, 20), (144, 126), (144, 0), (144, 7)]);
    let order = speed_order(&m.devices);
    assert_eq!(
        order,
        [
            "ort:directml:1",
            "openvino:cpu",
            "ort:directml:0",
            "openvino:gpu.0"
        ]
    );
    assert_eq!(m.recommended.as_deref(), Some(order[0]));
    // One that sent no burst request was not tested: it counts as one that kept up.
    let m = sweep([(144, 126), (0, 0), (144, 0), (144, 0)]);
    let order = speed_order(&m.devices);
    assert_eq!(
        order,
        [
            "openvino:gpu.0",
            "ort:directml:1",
            "openvino:cpu",
            "ort:directml:0"
        ]
    );
    assert_eq!(m.recommended.as_deref(), Some(order[0]));
    // Nobody tested, everybody kept up (exactly 5% passes), everybody refused: by speed.
    for bursts in [
        [(0, 0); 4],
        [(100, 5), (100, 0), (100, 0), (100, 0)],
        [(144, 126), (144, 90), (144, 40), (144, 20)],
    ] {
        assert_eq!(speed_order(&sweep(bursts).devices), specs, "{bursts:?}");
    }
    // A less accurate device that kept up does not join the order for it.
    let m = model(
        vec![
            bursted(graded("ort:directml:0", 10.0, Some(0.9)), 144, 126),
            bursted(graded("openvino:cpu", 20.0, Some(0.5)), 144, 0),
        ],
        None,
    );
    assert_eq!(speed_order(&m.devices), ["ort:directml:0"]);
}
