//! Tests of the counters ([`super`]): the reasons, the histogram, the models' entries and the
//! warnings' throttle.

use super::*;

#[test]
fn log_throttle_once_per_interval() {
    let t = LogThrottle::default();
    let iv = u64::try_from(LOG_THROTTLE_INTERVAL.as_millis()).unwrap();
    assert_eq!(t.allow(5), Some(0));
    assert_eq!(t.allow(6), None);
    assert_eq!(t.allow(5 + iv - 1), None);
    assert_eq!(t.allow(5 + iv), Some(2));
    assert_eq!(t.allow(5 + iv + 1), None);
    assert_eq!(t.allow(5 + 3 * iv), Some(1));
}

/// The counters are indexed by `reason as usize`: [`RejectReason::ALL`] lists the reasons in
/// declaration order (likewise the per-model label enums).
#[test]
fn reason_lists_follow_declaration_order() {
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
    for (i, r) in DropReason::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
    for (i, r) in RouteFallback::ALL.into_iter().enumerate() {
        assert_eq!(r as usize, i, "{r:?}");
    }
}

#[test]
fn rejected_counts_each_reason_apart() {
    let m = Metrics::new("0");
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        for _ in 0..=i {
            m.record_rejected(r);
        }
    }
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        let want = if r == RejectReason::DecodeError {
            0
        } else {
            u64::try_from(i).unwrap() + 1
        };
        assert_eq!(m.rejected(r), want, "{r:?}");
    }
}

#[test]
fn histogram_basics() {
    let s = Histogram::new();
    assert_eq!((s.count(), s.min(), s.max()), (0, 0, 0));
    assert_eq!(s.avg(), 0.0);
    s.record(10);
    s.record(30);
    s.record(20);
    assert_eq!(s.count(), 3);
    assert_eq!(s.min(), 10);
    assert_eq!(s.max(), 30);
    assert!((s.avg() - 20.0).abs() < 1e-9);
}

#[test]
fn device_and_provider_update_after_load() {
    let mm = ModelMetrics::new("m", "GPU", "");
    assert_eq!(mm.requested_device(), "GPU");
    assert_eq!(mm.device(), "GPU");
    assert_eq!(mm.execution_provider(), "");
    mm.set_loaded("CPU", "OpenVINO CPU (Apple M2, fallback)");
    assert_eq!(mm.requested_device(), "GPU");
    assert_eq!(mm.device(), "CPU");
    assert_eq!(mm.execution_provider(), "OpenVINO CPU (Apple M2, fallback)");
}

#[test]
fn histogram_bucket_boundaries() {
    let h = Histogram::new();
    for ms in [0, 1, 2, 3, 5000, 5001] {
        h.record(ms);
    }
    let c = h.bucket_counts();
    assert_eq!(c[0], 2, "0 and 1 ms land in le=1");
    assert_eq!(c[1], 1, "2 ms lands in le=2");
    assert_eq!(c[2], 1, "3 ms lands in le=5");
    assert_eq!(c[11], 1, "5000 ms lands in le=5000");
    assert_eq!(c[12], 1, "5001 ms lands in +Inf");
    assert_eq!(c.iter().sum::<u64>(), 6);
    assert_eq!((h.count(), h.sum()), (6, 10_007));
}

#[test]
fn model_entry_is_shared_by_normalized_name() {
    let m = Metrics::new("0");
    let a = m.model("IPcam-General");
    let b = m.model("ipcam-general.onnx");
    assert!(Arc::ptr_eq(&a, &b));
    assert_eq!(m.models.read().unwrap().len(), 1);
    assert!(!Arc::ptr_eq(&a, &m.model("other")));
}
