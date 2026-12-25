//! Tests of the Prometheus text ([`super`]) and of the process readings in it.

use super::*;
use crate::metrics::InflightPermit;
use crate::model::filters::SuppressCounts;

#[test]
fn prometheus_verify_outcomes() {
    use crate::verify::{Counts, Outcome};
    let m = Metrics::new("0");
    let mm = m.model("a");
    mm.record_verify(&Counts {
        kept: 2,
        rejected: 1,
        unverified: 0,
    });
    mm.record_verify(&Counts {
        kept: 0,
        rejected: 1,
        unverified: 3,
    });
    assert_eq!(mm.verified(Outcome::Kept), 2);
    assert_eq!(mm.verified(Outcome::Rejected), 2);
    assert_eq!(mm.verified(Outcome::Unverified), 3);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_verify_total counter"));
    assert!(text.contains("blue_onyx_prism_verify_total{model=\"a\",outcome=\"rejected\"} 2"));
    assert!(text.contains("blue_onyx_prism_verify_total{model=\"a\",outcome=\"unverified\"} 3"));
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"verify\"} 0"
        )
    );
}

#[test]
fn prometheus_suppressed_by_reason() {
    let m = Metrics::new("0");
    let mm = m.model("a");
    let mut c = SuppressCounts::default();
    c.add(SuppressReason::Static, 2);
    c.add(SuppressReason::NightThreshold, 1);
    mm.record_suppressed(&c);
    mm.record_suppressed(&c);
    assert_eq!(mm.suppressed(SuppressReason::Static), 4);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_detections_suppressed_total counter"));
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"static\"} 4"
        )
    );
    assert!(
        text.contains(
            "blue_onyx_prism_detections_suppressed_total{model=\"a\",reason=\"aspect\"} 0"
        )
    );
}

#[test]
fn prometheus_night_model_routing() {
    let m = Metrics::new("0");
    let mm = m.model("a");
    mm.record_night_routed();
    mm.record_night_routed();
    mm.record_night_fallback(RouteFallback::NotReady);
    assert_eq!(mm.night_routed(), 2);
    assert_eq!(mm.night_fallback(RouteFallback::NotReady), 1);
    assert_eq!(mm.night_fallback(RouteFallback::QueueFull), 0);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("# TYPE blue_onyx_prism_night_model_routed_total counter"));
    assert!(text.contains("blue_onyx_prism_night_model_routed_total{model=\"a\"} 2"));
    assert!(text.contains(
        "blue_onyx_prism_night_model_fallback_total{model=\"a\",reason=\"not_ready\"} 1"
    ));
    assert!(
        text.contains(
            "blue_onyx_prism_night_model_fallback_total{model=\"a\",reason=\"unknown\"} 0"
        )
    );
}

#[test]
fn prometheus_rejected_and_inflight() {
    let m = Arc::new(Metrics::new("0"));
    for _ in 0..3 {
        m.record_rejected(RejectReason::Overloaded);
    }
    let _p = m.try_begin_detection(5).unwrap();
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 3"));
    assert!(text.contains("# TYPE blue_onyx_prism_requests_rejected_total counter"));
    assert!(text.contains("blue_onyx_prism_inflight_requests 1"));
}

/// The rejection counter's HELP text explains every reason it is exported with (extra [9]:
/// it once missed `upload_budget`).
#[test]
fn the_rejected_help_names_every_reason() {
    let text = render_prometheus(&Arc::new(Metrics::new("0")), &[]);
    let help = text
        .lines()
        .find(|l| l.starts_with("# HELP blue_onyx_prism_requests_rejected_total "))
        .unwrap();
    for r in RejectReason::ALL {
        assert!(help.contains(&format!("{}: ", r.as_str())), "{help}");
    }
}

#[test]
fn prometheus_reject_reasons_build_info_and_downloads() {
    let m = Arc::new(Metrics::new("9.8.7"));
    m.record_rejected(RejectReason::BodyTooLarge);
    m.record_rejected(RejectReason::BadRequest);
    m.record_rejected(RejectReason::BadRequest);
    m.record_rejected(RejectReason::DecodeError); // per model: no-op here
    m.record_rejected(RejectReason::PeerBodyReads);
    m.record_rejected(RejectReason::BodyTimeout);
    m.record_rejected(RejectReason::BodyTimeout);
    m.record_rejected(RejectReason::UnknownModel);
    m.model("a").record_decode_error();
    m.model("b").record_decode_error();
    m.model("b").record_decode_error();
    assert_eq!(m.rejected(RejectReason::DecodeError), 3);
    let text = render_prometheus(&m, &[]);
    let has = |line: &str| {
        assert!(
            text.lines().any(|l| l == line),
            "missing line {line:?} in:\n{text}"
        )
    };
    has("blue_onyx_prism_requests_rejected_total{reason=\"overloaded\"} 0");
    has("blue_onyx_prism_requests_rejected_total{reason=\"body_too_large\"} 1");
    has("blue_onyx_prism_requests_rejected_total{reason=\"decode_error\"} 3");
    has("blue_onyx_prism_requests_rejected_total{reason=\"peer_body_reads\"} 1");
    has("blue_onyx_prism_requests_rejected_total{reason=\"body_timeout\"} 2");
    has("blue_onyx_prism_requests_rejected_total{reason=\"bad_request\"} 2");
    has("blue_onyx_prism_requests_rejected_total{reason=\"unknown_model\"} 1");
    has("blue_onyx_prism_info{version=\"9.8.7\"} 1");
    has("# TYPE blue_onyx_prism_build_info gauge");
    has(&format!(
        "blue_onyx_prism_build_info{{version=\"9.8.7\",git_sha=\"{}\",build_date=\"{}\"}} 1",
        crate::GIT_SHA,
        crate::BUILD_DATE
    ));
    // Process-wide counters (other tests may add to them): present and numeric.
    has("# TYPE blue_onyx_prism_download_bytes_total counter");
    has("# TYPE blue_onyx_prism_download_failures_total counter");
    for name in ["download_bytes_total", "download_failures_total"] {
        let prefix = format!("blue_onyx_prism_{name} ");
        let line = text.lines().find(|l| l.starts_with(&prefix)).unwrap();
        assert!(line[prefix.len()..].parse::<u64>().is_ok(), "{line}");
    }
    assert!(text.contains("blue_onyx_prism_process_resident_memory_bytes "));
    assert!(text.contains("# TYPE blue_onyx_prism_process_private_bytes gauge"));
    assert!(text.contains("blue_onyx_prism_process_private_bytes "));
    assert_eq!(
        text.contains("blue_onyx_prism_process_memory_footprint_bytes "),
        cfg!(target_os = "macos")
    );
    assert_eq!(
        text.contains("blue_onyx_prism_process_open_fds "),
        cfg!(target_os = "linux")
    );
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let v = l.rsplit(' ').next().unwrap();
        assert!(v.parse::<f64>().is_ok(), "bad sample line {l:?}");
    }
}

/// A [`Metrics`] with every series it renders holding a distinct, non-zero value where it
/// can (two models, one with a label to escape), and gauges in every state.
fn populated() -> (Arc<Metrics>, Vec<ModelGauges>, InflightPermit) {
    let m = Arc::new(Metrics::new("1.2.\"3\""));
    m.restarts.store(2, Ordering::Relaxed);
    for (i, r) in RejectReason::ALL.into_iter().enumerate() {
        for _ in 0..=i {
            m.record_rejected(r);
        }
    }
    let permit = m.try_begin_detection(4).unwrap();
    for (ku, name) in ["a", "b\"q"].into_iter().enumerate() {
        let k = u32::try_from(ku).unwrap();
        let mm = m.model(name);
        mm.requests.store(10 + u64::from(k), Ordering::Relaxed);
        for (i, r) in DropReason::ALL.into_iter().enumerate() {
            for _ in 0..=(i + ku) {
                mm.record_drop(r);
            }
        }
        for _ in 0..=k {
            mm.record_decode_error();
        }
        let mut c = SuppressCounts::default();
        for (i, r) in SuppressReason::ALL.into_iter().enumerate() {
            c.add(r, u32::try_from(i).unwrap() + k + 1);
        }
        mm.record_suppressed(&c);
        for _ in 0..=k {
            mm.record_night_routed();
        }
        for (i, r) in RouteFallback::ALL.into_iter().enumerate() {
            for _ in 0..=(i + ku) {
                mm.record_night_fallback(r);
            }
        }
        mm.record_verify(&crate::verify::Counts {
            kept: 1 + k,
            rejected: 2 + k,
            unverified: 3 + k,
        });
        for ms in [0, 3, 15, 700, 9000] {
            mm.inference_ms.record(ms + u64::from(k));
            mm.process_ms.record(ms * 2 + 1);
            mm.round_trip_ms.record(ms * 3 + 2);
        }
    }
    let g = |name: &str, state, queue_length, queue_capacity| ModelGauges {
        name: name.into(),
        device: "GPU.\"1\"".into(),
        provider: "OpenVINO GPU (x)".into(),
        state,
        queue_length,
        queue_capacity,
    };
    let gauges = vec![
        g("a", ModelStateLabel::Ready, 2, 30),
        g("b\"q", ModelStateLabel::Initializing, 0, 64),
        g("c", ModelStateLabel::Failed, 0, 0),
        g("d", ModelStateLabel::Lazy, 1, 8),
    ];
    (m, gauges, permit)
}

/// The family a line of the exposition belongs to (`# HELP`/`# TYPE` name, else the sample
/// name before its labels).
fn family_of(line: &str) -> &str {
    if let Some(rest) = line
        .strip_prefix("# HELP ")
        .or_else(|| line.strip_prefix("# TYPE "))
    {
        return rest.split(' ').next().unwrap();
    }
    line.split(['{', ' ']).next().unwrap()
}

/// The exposition without what depends on the host or on other tests: the process and GPU
/// families are dropped (they vary by platform and machine), and the values of the uptime,
/// download and dataset samples (process-wide counters) are masked.
fn stable(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let fam = family_of(line);
        if fam.starts_with("blue_onyx_prism_process_")
            || fam.starts_with("blue_onyx_prism_gpu_memory_")
        {
            continue;
        }
        let masked = !line.starts_with('#')
            && (fam == "blue_onyx_prism_uptime_seconds"
                || fam.starts_with("blue_onyx_prism_download_")
                || fam.starts_with("blue_onyx_prism_dataset_"));
        if masked {
            let (sample, _) = line.rsplit_once(' ').unwrap();
            out.push_str(sample);
            out.push_str(" <v>\n");
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Exposition-format structure: every family has one `# HELP` then one `# TYPE` before its
/// samples, and a family's lines are contiguous (a histogram's `_bucket`/`_sum`/`_count`
/// belong to it).
fn assert_well_formed(text: &str) {
    let mut seen = std::collections::HashSet::new();
    let mut current: Option<(String, String)> = None; // (family, type)
    let mut lines = text.lines().peekable();
    while let Some(line) = lines.next() {
        if let Some(rest) = line.strip_prefix("# HELP ") {
            let name = rest.split(' ').next().unwrap().to_string();
            assert!(seen.insert(name.clone()), "family {name} twice");
            let ty = lines.next().unwrap();
            let kind = ty
                .strip_prefix(&format!("# TYPE {name} "))
                .unwrap_or_else(|| panic!("HELP of {name} not followed by its TYPE: {ty}"));
            assert!(["counter", "gauge", "histogram"].contains(&kind), "{kind}");
            current = Some((name, kind.to_string()));
            continue;
        }
        assert!(!line.starts_with('#'), "TYPE without HELP: {line}");
        let (fam, kind) = current.as_ref().expect("sample before any HELP");
        let name = family_of(line);
        let ok = name == fam
            || (kind == "histogram"
                && ["_bucket", "_sum", "_count"]
                    .iter()
                    .any(|s| name.strip_suffix(s) == Some(fam.as_str())));
        assert!(ok, "sample {line:?} outside its family {fam}");
    }
}

/// Golden: the whole exposition of a fully populated [`Metrics`] plus gauges (audit 2026-11,
/// QA-217: pinned before the renderer was split into helpers).
#[test]
fn prometheus_golden_text() {
    let (m, gauges, _permit) = populated();
    let text = render_prometheus(&m, &gauges);
    assert_well_formed(&text);
    let got = stable(&text);
    let want = GOLDEN
        .replace("@SHA@", crate::GIT_SHA)
        .replace("@DATE@", crate::BUILD_DATE);
    assert_eq!(got, want);
}

/// [`prometheus_golden_text`]'s expected text (`@SHA@` / `@DATE@`: the build's
/// [`crate::GIT_SHA`] / [`crate::BUILD_DATE`]).
const GOLDEN: &str = r#"# HELP blue_onyx_prism_info Build information.
# TYPE blue_onyx_prism_info gauge
blue_onyx_prism_info{version="1.2.\"3\""} 1
# HELP blue_onyx_prism_build_info Build information: version, git commit and build date; value is always 1.
# TYPE blue_onyx_prism_build_info gauge
blue_onyx_prism_build_info{version="1.2.\"3\"",git_sha="@SHA@",build_date="@DATE@"} 1
# HELP blue_onyx_prism_uptime_seconds Seconds since the service started.
# TYPE blue_onyx_prism_uptime_seconds gauge
blue_onyx_prism_uptime_seconds <v>
# HELP blue_onyx_prism_restarts_total Registry restarts since the process started.
# TYPE blue_onyx_prism_restarts_total counter
blue_onyx_prism_restarts_total 2
# HELP blue_onyx_prism_requests_rejected_total Detection requests rejected before inference, by reason (overloaded: the server-wide in-flight cap was reached; body_too_large: the upload exceeded the body limit; decode_error: the image could not be decoded; bad_request: no usable multipart image upload; peer_body_reads: one client had too many uploads still being read, a stalled or very slow sender; body_timeout: the upload was not received in time; upload_budget: the uploads in flight held the most memory allowed; unknown_model: the request named no enabled model; fair_share: several clients contended for the slots and this one already held its share).
# TYPE blue_onyx_prism_requests_rejected_total counter
blue_onyx_prism_requests_rejected_total{reason="overloaded"} 1
blue_onyx_prism_requests_rejected_total{reason="body_too_large"} 2
blue_onyx_prism_requests_rejected_total{reason="decode_error"} 3
blue_onyx_prism_requests_rejected_total{reason="bad_request"} 4
blue_onyx_prism_requests_rejected_total{reason="peer_body_reads"} 5
blue_onyx_prism_requests_rejected_total{reason="body_timeout"} 6
blue_onyx_prism_requests_rejected_total{reason="upload_budget"} 7
blue_onyx_prism_requests_rejected_total{reason="unknown_model"} 8
blue_onyx_prism_requests_rejected_total{reason="fair_share"} 9
# HELP blue_onyx_prism_download_bytes_total Bytes received by on-demand resource downloads.
# TYPE blue_onyx_prism_download_bytes_total counter
blue_onyx_prism_download_bytes_total <v>
# HELP blue_onyx_prism_download_failures_total On-demand resource download jobs that failed.
# TYPE blue_onyx_prism_download_failures_total counter
blue_onyx_prism_download_failures_total <v>
# HELP blue_onyx_prism_dataset_requests_total Detection requests received since the service started (test page uploads excluded).
# TYPE blue_onyx_prism_dataset_requests_total counter
blue_onyx_prism_dataset_requests_total <v>
# HELP blue_onyx_prism_dataset_offered_total Answered requests handed to the dataset collector.
# TYPE blue_onyx_prism_dataset_offered_total counter
blue_onyx_prism_dataset_offered_total <v>
# HELP blue_onyx_prism_dataset_saved_total Frames the dataset collector saved.
# TYPE blue_onyx_prism_dataset_saved_total counter
blue_onyx_prism_dataset_saved_total <v>
# HELP blue_onyx_prism_dataset_no_bucket_total Frames the dataset collector skipped because they matched no enabled bucket.
# TYPE blue_onyx_prism_dataset_no_bucket_total counter
blue_onyx_prism_dataset_no_bucket_total <v>
# HELP blue_onyx_prism_dataset_frames_total Frames saved by the dataset collector, by bucket (a frame counts once in each bucket it was kept for).
# TYPE blue_onyx_prism_dataset_frames_total counter
blue_onyx_prism_dataset_frames_total{bucket="positive"} <v>
blue_onyx_prism_dataset_frames_total{bucket="empty"} <v>
blue_onyx_prism_dataset_frames_total{bucket="suppressed"} <v>
blue_onyx_prism_dataset_frames_total{bucket="verify_rejected"} <v>
blue_onyx_prism_dataset_frames_total{bucket="verify_kept"} <v>
blue_onyx_prism_dataset_frames_total{bucket="near_threshold"} <v>
blue_onyx_prism_dataset_frames_total{bucket="disagreement"} <v>
# HELP blue_onyx_prism_dataset_dropped_total Frames the dataset collector did not save, by reason (queue_full|rate|dup|disk|error).
# TYPE blue_onyx_prism_dataset_dropped_total counter
blue_onyx_prism_dataset_dropped_total{reason="queue_full"} <v>
blue_onyx_prism_dataset_dropped_total{reason="rate"} <v>
blue_onyx_prism_dataset_dropped_total{reason="dup"} <v>
blue_onyx_prism_dataset_dropped_total{reason="disk"} <v>
blue_onyx_prism_dataset_dropped_total{reason="error"} <v>
# HELP blue_onyx_prism_dataset_bytes Bytes of the frames and sidecars in the dataset folder.
# TYPE blue_onyx_prism_dataset_bytes gauge
blue_onyx_prism_dataset_bytes <v>
# HELP blue_onyx_prism_dataset_collect_disabled 1 while the collector is stopped for low disk space, a full disk or a missing dataset folder.
# TYPE blue_onyx_prism_dataset_collect_disabled gauge
blue_onyx_prism_dataset_collect_disabled <v>
# HELP blue_onyx_prism_inflight_requests Detection requests being handled now (body read, queue wait, inference).
# TYPE blue_onyx_prism_inflight_requests gauge
blue_onyx_prism_inflight_requests 1
# HELP blue_onyx_prism_requests_total Detection requests received.
# TYPE blue_onyx_prism_requests_total counter
blue_onyx_prism_requests_total{model="a"} 10
blue_onyx_prism_requests_total{model="b\"q"} 11
# HELP blue_onyx_prism_dropped_total Requests not served by inference, by reason (queue_full|timeout|initializing|failed|worker_gone).
# TYPE blue_onyx_prism_dropped_total counter
blue_onyx_prism_dropped_total{model="a",reason="queue_full"} 1
blue_onyx_prism_dropped_total{model="a",reason="timeout"} 2
blue_onyx_prism_dropped_total{model="a",reason="initializing"} 3
blue_onyx_prism_dropped_total{model="a",reason="failed"} 4
blue_onyx_prism_dropped_total{model="a",reason="worker_gone"} 5
blue_onyx_prism_dropped_total{model="b\"q",reason="queue_full"} 2
blue_onyx_prism_dropped_total{model="b\"q",reason="timeout"} 3
blue_onyx_prism_dropped_total{model="b\"q",reason="initializing"} 4
blue_onyx_prism_dropped_total{model="b\"q",reason="failed"} 5
blue_onyx_prism_dropped_total{model="b\"q",reason="worker_gone"} 6
# HELP blue_onyx_prism_detections_suppressed_total Detections removed by the night / IR rules and the verifier, by reason (night_threshold|label_threshold|aspect|min_area|overlap|static|verify).
# TYPE blue_onyx_prism_detections_suppressed_total counter
blue_onyx_prism_detections_suppressed_total{model="a",reason="night_threshold"} 1
blue_onyx_prism_detections_suppressed_total{model="a",reason="label_threshold"} 2
blue_onyx_prism_detections_suppressed_total{model="a",reason="aspect"} 3
blue_onyx_prism_detections_suppressed_total{model="a",reason="min_area"} 4
blue_onyx_prism_detections_suppressed_total{model="a",reason="overlap"} 5
blue_onyx_prism_detections_suppressed_total{model="a",reason="static"} 6
blue_onyx_prism_detections_suppressed_total{model="a",reason="verify"} 7
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="night_threshold"} 2
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="label_threshold"} 3
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="aspect"} 4
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="min_area"} 5
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="overlap"} 6
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="static"} 7
blue_onyx_prism_detections_suppressed_total{model="b\"q",reason="verify"} 8
# HELP blue_onyx_prism_night_model_routed_total Night / IR frames forwarded to the model's night_model.
# TYPE blue_onyx_prism_night_model_routed_total counter
blue_onyx_prism_night_model_routed_total{model="a"} 1
blue_onyx_prism_night_model_routed_total{model="b\"q"} 2
# HELP blue_onyx_prism_night_model_fallback_total Night / IR frames that ran on the model itself because its night_model was unavailable, by reason (unknown|not_ready|queue_full|stopped).
# TYPE blue_onyx_prism_night_model_fallback_total counter
blue_onyx_prism_night_model_fallback_total{model="a",reason="unknown"} 1
blue_onyx_prism_night_model_fallback_total{model="a",reason="not_ready"} 2
blue_onyx_prism_night_model_fallback_total{model="a",reason="queue_full"} 3
blue_onyx_prism_night_model_fallback_total{model="a",reason="stopped"} 4
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="unknown"} 2
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="not_ready"} 3
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="queue_full"} 4
blue_onyx_prism_night_model_fallback_total{model="b\"q",reason="stopped"} 5
# HELP blue_onyx_prism_verify_total Candidate boxes checked by the model's verifier (verify), by outcome (kept|rejected|unverified; unverified = the verifier was unavailable, busy, late or failed, or over max_crops, and the box was kept).
# TYPE blue_onyx_prism_verify_total counter
blue_onyx_prism_verify_total{model="a",outcome="kept"} 1
blue_onyx_prism_verify_total{model="a",outcome="rejected"} 2
blue_onyx_prism_verify_total{model="a",outcome="unverified"} 3
blue_onyx_prism_verify_total{model="b\"q",outcome="kept"} 2
blue_onyx_prism_verify_total{model="b\"q",outcome="rejected"} 3
blue_onyx_prism_verify_total{model="b\"q",outcome="unverified"} 4
# HELP blue_onyx_prism_inference_ms Model inference time in ms (histogram).
# TYPE blue_onyx_prism_inference_ms histogram
blue_onyx_prism_inference_ms_bucket{model="a",le="1"} 1
blue_onyx_prism_inference_ms_bucket{model="a",le="2"} 1
blue_onyx_prism_inference_ms_bucket{model="a",le="5"} 2
blue_onyx_prism_inference_ms_bucket{model="a",le="10"} 2
blue_onyx_prism_inference_ms_bucket{model="a",le="20"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="50"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="100"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="200"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="500"} 3
blue_onyx_prism_inference_ms_bucket{model="a",le="1000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="2000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="5000"} 4
blue_onyx_prism_inference_ms_bucket{model="a",le="+Inf"} 5
blue_onyx_prism_inference_ms_sum{model="a"} 9718
blue_onyx_prism_inference_ms_count{model="a"} 5
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="1"} 1
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="2"} 1
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="5"} 2
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="10"} 2
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="20"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="50"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="100"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="200"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="500"} 3
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="1000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="2000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="5000"} 4
blue_onyx_prism_inference_ms_bucket{model="b\"q",le="+Inf"} 5
blue_onyx_prism_inference_ms_sum{model="b\"q"} 9723
blue_onyx_prism_inference_ms_count{model="b\"q"} 5
# HELP blue_onyx_prism_inference_ms_avg Model inference time in ms (avg).
# TYPE blue_onyx_prism_inference_ms_avg gauge
blue_onyx_prism_inference_ms_avg{model="a"} 1943.600
blue_onyx_prism_inference_ms_avg{model="b\"q"} 1944.600
# HELP blue_onyx_prism_inference_ms_min Model inference time in ms (min).
# TYPE blue_onyx_prism_inference_ms_min gauge
blue_onyx_prism_inference_ms_min{model="a"} 0
blue_onyx_prism_inference_ms_min{model="b\"q"} 1
# HELP blue_onyx_prism_inference_ms_max Model inference time in ms (max).
# TYPE blue_onyx_prism_inference_ms_max gauge
blue_onyx_prism_inference_ms_max{model="a"} 9000
blue_onyx_prism_inference_ms_max{model="b\"q"} 9001
# HELP blue_onyx_prism_round_trip_ms Request round trip time in ms (histogram).
# TYPE blue_onyx_prism_round_trip_ms histogram
blue_onyx_prism_round_trip_ms_bucket{model="a",le="1"} 0
blue_onyx_prism_round_trip_ms_bucket{model="a",le="2"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="5"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="10"} 1
blue_onyx_prism_round_trip_ms_bucket{model="a",le="20"} 2
blue_onyx_prism_round_trip_ms_bucket{model="a",le="50"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="100"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="200"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="500"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="1000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="2000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="a",le="5000"} 4
blue_onyx_prism_round_trip_ms_bucket{model="a",le="+Inf"} 5
blue_onyx_prism_round_trip_ms_sum{model="a"} 29164
blue_onyx_prism_round_trip_ms_count{model="a"} 5
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="1"} 0
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="2"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="5"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="10"} 1
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="20"} 2
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="50"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="100"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="200"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="500"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="1000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="2000"} 3
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="5000"} 4
blue_onyx_prism_round_trip_ms_bucket{model="b\"q",le="+Inf"} 5
blue_onyx_prism_round_trip_ms_sum{model="b\"q"} 29164
blue_onyx_prism_round_trip_ms_count{model="b\"q"} 5
# HELP blue_onyx_prism_round_trip_ms_avg Request round trip time in ms (avg).
# TYPE blue_onyx_prism_round_trip_ms_avg gauge
blue_onyx_prism_round_trip_ms_avg{model="a"} 5832.800
blue_onyx_prism_round_trip_ms_avg{model="b\"q"} 5832.800
# HELP blue_onyx_prism_round_trip_ms_min Request round trip time in ms (min).
# TYPE blue_onyx_prism_round_trip_ms_min gauge
blue_onyx_prism_round_trip_ms_min{model="a"} 2
blue_onyx_prism_round_trip_ms_min{model="b\"q"} 2
# HELP blue_onyx_prism_round_trip_ms_max Request round trip time in ms (max).
# TYPE blue_onyx_prism_round_trip_ms_max gauge
blue_onyx_prism_round_trip_ms_max{model="a"} 27002
blue_onyx_prism_round_trip_ms_max{model="b\"q"} 27002
# HELP blue_onyx_prism_model_info Model device, execution provider and state (initializing|ready|failed|lazy); value is always 1.
# TYPE blue_onyx_prism_model_info gauge
blue_onyx_prism_model_info{model="a",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="ready"} 1
blue_onyx_prism_model_info{model="b\"q",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="initializing"} 1
blue_onyx_prism_model_info{model="c",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="failed"} 1
blue_onyx_prism_model_info{model="d",device="GPU.\"1\"",provider="OpenVINO GPU (x)",state="lazy"} 1
# HELP blue_onyx_prism_model_ready 1 when the model is compiled and serving requests, else 0.
# TYPE blue_onyx_prism_model_ready gauge
blue_onyx_prism_model_ready{model="a"} 1
blue_onyx_prism_model_ready{model="b\"q"} 0
blue_onyx_prism_model_ready{model="c"} 0
blue_onyx_prism_model_ready{model="d"} 0
# HELP blue_onyx_prism_queue_length Requests waiting in the worker queue.
# TYPE blue_onyx_prism_queue_length gauge
blue_onyx_prism_queue_length{model="a"} 2
blue_onyx_prism_queue_length{model="b\"q"} 0
blue_onyx_prism_queue_length{model="c"} 0
blue_onyx_prism_queue_length{model="d"} 1
# HELP blue_onyx_prism_queue_capacity Effective worker queue depth limit (sized after warm-up).
# TYPE blue_onyx_prism_queue_capacity gauge
blue_onyx_prism_queue_capacity{model="a"} 30
blue_onyx_prism_queue_capacity{model="b\"q"} 64
blue_onyx_prism_queue_capacity{model="c"} 0
blue_onyx_prism_queue_capacity{model="d"} 8
"#;

#[test]
fn family_and_per_model_helpers() {
    let mut out = String::new();
    family(&mut out, "x_total", Kind::Counter, "Some help.");
    sample(&mut out, "x_total", 7);
    let models = vec![
        Arc::new(ModelMetrics::new("a", "", "")),
        Arc::new(ModelMetrics::new("b\"c", "", "")),
    ];
    models[1].record_drop(DropReason::Timeout);
    per_model(&mut out, "y", &models, |mm| mm.name.len());
    per_model_labeled(
        &mut out,
        "z",
        "reason",
        &models,
        &[DropReason::QueueFull, DropReason::Timeout],
        DropReason::as_str,
        ModelMetrics::dropped,
    );
    assert_eq!(
        out,
        r#"# HELP blue_onyx_prism_x_total Some help.
# TYPE blue_onyx_prism_x_total counter
blue_onyx_prism_x_total 7
blue_onyx_prism_y{model="a"} 1
blue_onyx_prism_y{model="b\"c"} 3
blue_onyx_prism_z{model="a",reason="queue_full"} 0
blue_onyx_prism_z{model="a",reason="timeout"} 0
blue_onyx_prism_z{model="b\"c",reason="queue_full"} 0
blue_onyx_prism_z{model="b\"c",reason="timeout"} 1
"#
    );
}

#[test]
fn vm_rss_parsing() {
    let status = "Name:\tblue\nVmPeak:\t  9999 kB\nVmRSS:\t   12345 kB\nThreads:\t4\n";
    assert_eq!(parse_vm_rss(status), Some(12345 * 1024));
    assert_eq!(parse_vm_rss("Name: x\n"), None);
    assert_eq!(parse_vm_rss("VmRSS: lots kB\n"), None);
    assert_eq!(parse_vm_rss("VmRSS: 5 MB\n"), None);
    let status = "VmRSS:\t   12345 kB\nRssAnon:\t    4321 kB\nRssFile:\t 8000 kB\n";
    assert_eq!(parse_rss_anon(status), Some(4321 * 1024));
    assert_eq!(parse_rss_anon("VmRSS:\t1 kB\n"), None);
}

#[cfg(target_os = "linux")]
#[test]
fn process_stats_on_linux() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.open_fds.is_some_and(|n| n >= 3));
    assert_eq!(p.memory_footprint_bytes, None);
    // Anonymous memory is part of the resident set.
    let private = p.private_memory_bytes.unwrap();
    assert!(private > 0, "{p:?}");
    assert!(private <= p.resident_memory_bytes.unwrap(), "{p:?}");
}

#[cfg(target_os = "macos")]
#[test]
fn process_stats_on_macos() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.memory_footprint_bytes.is_some_and(|b| b > 0));
    assert!(p.private_memory_bytes.is_some_and(|b| b > 0));
    assert_eq!(p.open_fds, None);
}

#[cfg(windows)]
#[test]
fn process_stats_on_windows() {
    let p = ProcessStats::read();
    assert!(p.resident_memory_bytes.is_some_and(|b| b > 0));
    assert!(p.private_memory_bytes.is_some_and(|b| b > 0));
    assert_eq!((p.memory_footprint_bytes, p.open_fds), (None, None));
}

#[test]
fn prometheus_rendering() {
    let m = Metrics::new("1.2.3");
    let mm = Arc::new(ModelMetrics::new("ipcam\"x", "CPU", "OpenVINO CPU"));
    mm.requests.fetch_add(5, Ordering::Relaxed);
    mm.record_drop(DropReason::QueueFull);
    mm.record_drop(DropReason::Initializing);
    mm.record_drop(DropReason::Initializing);
    m.restarts.fetch_add(1, Ordering::Relaxed);
    mm.inference_ms.record(12);
    mm.inference_ms.record(8);
    m.models.write().unwrap().push(mm);
    let text = render_prometheus(&m, &[]);
    assert!(text.contains("blue_onyx_prism_requests_total{model=\"ipcam\\\"x\"} 5"));
    assert!(
        text.contains(
            "blue_onyx_prism_dropped_total{model=\"ipcam\\\"x\",reason=\"queue_full\"} 1"
        )
    );
    assert!(
        text.contains(
            "blue_onyx_prism_dropped_total{model=\"ipcam\\\"x\",reason=\"initializing\"} 2"
        )
    );
    assert!(text.contains("blue_onyx_prism_restarts_total 1"));
    assert!(text.contains("# TYPE blue_onyx_prism_inference_ms histogram"));
    assert!(text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"10\"} 1"));
    assert!(text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"20\"} 2"));
    assert!(
        text.contains("blue_onyx_prism_inference_ms_bucket{model=\"ipcam\\\"x\",le=\"+Inf\"} 2")
    );
    assert!(text.contains("blue_onyx_prism_inference_ms_sum{model=\"ipcam\\\"x\"} 20"));
    assert!(text.contains("blue_onyx_prism_inference_ms_count{model=\"ipcam\\\"x\"} 2"));
    assert!(text.contains("blue_onyx_prism_inference_ms_avg{model=\"ipcam\\\"x\"} 10.000"));
    assert!(text.contains("blue_onyx_prism_inference_ms_min{model=\"ipcam\\\"x\"} 8"));
    assert!(text.contains("blue_onyx_prism_inference_ms_max{model=\"ipcam\\\"x\"} 12"));
    assert!(text.contains("blue_onyx_prism_uptime_seconds "));
    assert!(text.contains("# TYPE blue_onyx_prism_round_trip_ms_avg gauge"));
    assert!(text.contains("# TYPE blue_onyx_prism_model_info gauge"));
    assert!(!text.contains("blue_onyx_prism_model_info{"));
}

#[test]
fn prometheus_model_gauges() {
    let m = Metrics::new("0.1.0");
    let gauges = vec![
        ModelGauges {
            name: "yolo26s".into(),
            device: "GPU".into(),
            provider: "OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))".into(),
            state: ModelStateLabel::Ready,
            queue_length: 2,
            queue_capacity: 30,
        },
        ModelGauges {
            name: "ipcam-general".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Initializing,
            queue_length: 0,
            queue_capacity: 64,
        },
        ModelGauges {
            name: "rt\"detr".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Lazy,
            queue_length: 0,
            queue_capacity: 64,
        },
        ModelGauges {
            name: "broken".into(),
            device: "CPU".into(),
            provider: String::new(),
            state: ModelStateLabel::Failed,
            queue_length: 0,
            queue_capacity: 0,
        },
    ];
    let text = render_prometheus(&m, &gauges);
    let has = |line: &str| {
        assert!(
            text.lines().any(|l| l == line),
            "missing line {line:?} in:\n{text}"
        )
    };
    has("# TYPE blue_onyx_prism_model_info gauge");
    has(
        "blue_onyx_prism_model_info{model=\"yolo26s\",device=\"GPU\",provider=\"OpenVINO GPU (Intel(R) UHD Graphics 630 (iGPU))\",state=\"ready\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"ipcam-general\",device=\"CPU\",provider=\"\",state=\"initializing\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"rt\\\"detr\",device=\"CPU\",provider=\"\",state=\"lazy\"} 1",
    );
    has(
        "blue_onyx_prism_model_info{model=\"broken\",device=\"CPU\",provider=\"\",state=\"failed\"} 1",
    );
    has("blue_onyx_prism_model_ready{model=\"yolo26s\"} 1");
    has("blue_onyx_prism_model_ready{model=\"ipcam-general\"} 0");
    has("blue_onyx_prism_model_ready{model=\"broken\"} 0");
    has("blue_onyx_prism_queue_length{model=\"yolo26s\"} 2");
    has("blue_onyx_prism_queue_capacity{model=\"yolo26s\"} 30");
    has("blue_onyx_prism_queue_capacity{model=\"broken\"} 0");
    has("# TYPE blue_onyx_prism_queue_length gauge");
    has("# TYPE blue_onyx_prism_queue_capacity gauge");
    has("# TYPE blue_onyx_prism_model_ready gauge");
    // Every sample line is `name{labels} value` with a numeric value.
    for l in text.lines().filter(|l| !l.starts_with('#')) {
        let v = l.rsplit(' ').next().unwrap();
        assert!(v.parse::<f64>().is_ok(), "bad sample line {l:?}");
    }
}

#[test]
fn gpu_memory_gauges_per_adapter() {
    use crate::backend::vram::{MemoryKind, Source, VramReading};
    let mut out = String::new();
    render_gpu_memory(&mut out, &[]);
    assert!(out.is_empty(), "no reading, no series");
    let r = |index, name: &str, kind, total_mb, free_mb, source| VramReading {
        index,
        name: name.into(),
        vendor: crate::backend::detect::GpuVendor::Nvidia,
        kind,
        total_mb,
        free_mb,
        source,
    };
    render_gpu_memory(
        &mut out,
        &[
            r(
                0,
                "Intel(R) UHD Graphics 630",
                MemoryKind::Shared,
                8000,
                7000,
                Source::Dxgi,
            ),
            r(
                1,
                "GTX \"1070\" Ti",
                MemoryKind::Dedicated,
                8192,
                2048,
                Source::Nvml,
            ),
        ],
    );
    assert!(
        out.contains("# TYPE blue_onyx_prism_gpu_memory_total_bytes gauge"),
        "{out}"
    );
    assert!(
        out.contains(
            "blue_onyx_prism_gpu_memory_total_bytes{adapter=\"0\",name=\"Intel(R) UHD Graphics 630\",kind=\"shared\",source=\"dxgi\"} 8388608000"
        ),
        "{out}"
    );
    assert!(
        out.contains(
            "blue_onyx_prism_gpu_memory_free_bytes{adapter=\"1\",name=\"GTX \\\"1070\\\" Ti\",kind=\"dedicated\",source=\"nvml\"} 2147483648"
        ),
        "{out}"
    );
}
