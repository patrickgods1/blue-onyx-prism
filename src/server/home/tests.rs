//! Tests of Home's first lines ([`super`]): when Blue Iris gets detections, and the banner that
//! says why not.

use super::*;

fn facts(name: &str, kind: Kind) -> Facts {
    Facts {
        name: name.into(),
        key: name.into(),
        kind,
        why: (kind == Kind::Failed).then_some(Why::Load),
        gpu_hung: None,
    }
}

/// A Ready model on `on` whose better device `left` failed as `failure`.
fn fell_back(left: &str, on: &str, failure: LoadFailure) -> WorkerHandle {
    use crate::backend::spec::parse;
    let metrics = std::sync::Arc::new(crate::metrics::ModelMetrics::new("m", "auto", ""));
    let w = WorkerHandle::placeholder("m", "", metrics);
    w.state.set(crate::startup::ModelState::Ready);
    let on = parse(on).unwrap();
    *w.device.write_recover() = Some(crate::backend::DeviceInfo {
        requested: "auto".into(),
        actual: String::new(),
        full_name: String::new(),
        fell_back: true,
        runtime: on.runtime().unwrap(),
        spec: on.to_string(),
    });
    w.set_better(Some(crate::backend::plan::Better {
        candidate: crate::backend::Candidate {
            device: *parse(left).unwrap().device().unwrap(),
            fell_back: false,
            note: None,
        },
        failure,
        reason: "x".into(),
    }));
    w
}

/// `left` as [`crate::worker::hung_device`] describes it, with `blocked` calls.
fn hangs(left: &'static str, blocked: usize) -> impl Fn(&Device) -> Option<Hung> {
    move |d| {
        assert_eq!(d.to_string(), left, "the better device is asked for");
        Some(Hung {
            device: d.to_string(),
            blocked,
            longest: std::time::Duration::from_secs(40),
            saturated: true,
        })
    }
}

const CUDA: &str = "ort:cuda:0";
const ON_THE_CPU: &str = "The GPU ort:cuda:0 stopped answering; running on the CPU until that \
                              GPU answers or the service is restarted";

#[test]
fn a_model_off_a_hung_gpu_says_so_while_it_hangs() {
    let w = fell_back(CUDA, "openvino:cpu", LoadFailure::DeviceLost);
    assert_eq!(gpu_hung(&w, hangs(CUDA, 1)).as_deref(), Some(ON_THE_CPU));
    // It answers again, or it is refused only because no reaper is free.
    assert_eq!(gpu_hung(&w, |_| None), None);
    assert_eq!(gpu_hung(&w, hangs(CUDA, 0)), None, "saturated only");
    // Another GPU serves: named. An NPU hangs: not called a GPU.
    let other = fell_back(CUDA, "openvino:gpu", LoadFailure::DeviceLost);
    assert_eq!(
        gpu_hung(&other, hangs(CUDA, 1)).as_deref(),
        Some(
            "The GPU ort:cuda:0 stopped answering; running on openvino:gpu.0 until that GPU \
                 answers or the service is restarted"
        )
    );
    let npu = fell_back("openvino:npu", "openvino:cpu", LoadFailure::DeviceLost);
    assert_eq!(
        gpu_hung(&npu, hangs("openvino:npu", 1)).as_deref(),
        Some(
            "The NPU openvino:npu stopped answering; running on the CPU until that NPU \
                 answers or the service is restarted"
        )
    );
    // It left the GPU for another reason, or does not serve.
    let memory = fell_back(CUDA, "openvino:cpu", LoadFailure::Memory);
    assert_eq!(gpu_hung(&memory, hangs(CUDA, 1)), None);
    w.state.set(crate::startup::ModelState::Initializing);
    assert_eq!(gpu_hung(&w, hangs(CUDA, 1)), None);
    w.state.set(crate::startup::ModelState::Ready);
    w.set_better(None);
    assert_eq!(gpu_hung(&w, hangs(CUDA, 1)), None, "on its best device");
}

#[test]
fn a_ready_default_off_a_hung_gpu_shows_an_info_banner() {
    let mut d = facts("a", Kind::Ready);
    d.gpu_hung = Some(ON_THE_CPU.into());
    let v = view(&[d.clone()], Some(0), &["openvino:cpu".into()]);
    assert!(v.ready);
    assert_eq!(v.line, "Ready");
    let b = v.banner.expect("a banner although ready");
    assert_eq!(b.tone, "note-info");
    assert_eq!(
        b.text,
        format!(
            "Blue Iris still gets detections. {ON_THE_CPU}. Restart server on the Config \
                 page is not enough."
        )
    );
    assert_eq!(b.links, [link("/logs", "See the log")]);
    // Another model's hung GPU is said in its row only.
    let v = view(&[d, facts("b", Kind::Ready)], Some(1), &[]);
    assert!(v.ready && v.banner.is_none());
}

#[test]
fn the_clients_line_follows_detection_clients() {
    use crate::config::DetectionClients;
    assert_eq!(
        clients_line(&DetectionClients::ThisMachine),
        "Answers Blue Iris on this machine only: for a Blue Iris on another machine, set \
             detection_clients to \"lan\" in the config file (docs/guides/network-and-accounts.md \"Detection clients\")."
    );
    assert_eq!(
        clients_line(&DetectionClients::Lan),
        "Answers Blue Iris from the local network (detection_clients \"lan\")."
    );
    assert_eq!(
        clients_line(&DetectionClients::List(vec![
            "this machine".into(),
            "192.168.1.20/32".into(),
            "192.168.5.0/24".into()
        ])),
        "Answers Blue Iris from this machine, 192.168.1.20/32 and 192.168.5.0/24 only \
             (detection_clients in the config file)."
    );
    assert_eq!(
        clients_line(&DetectionClients::List(vec!["10.0.0.9/32".into()])),
        "Answers Blue Iris from 10.0.0.9/32 only (detection_clients in the config file)."
    );
}

#[test]
fn a_download_installed_since_is_no_reason() {
    let w = |id: &str, installed| Waiting {
        id: id.into(),
        title: id.to_uppercase(),
        installed,
    };
    // Blocked at the generation's start, installed since, then the load failed: a load.
    assert_eq!(why_failed(false, vec![w("m", true)], true), Why::Load);
    // Still missing: the download, only the missing ones listed.
    assert_eq!(
        why_failed(false, vec![w("m", true), w("r", false)], true),
        Why::Download {
            resources: vec![("r".into(), "R".into())],
            auto_download_off: true
        }
    );
    assert_eq!(why_failed(false, vec![], false), Why::Load);
    assert_eq!(why_failed(true, vec![w("r", false)], true), Why::Stuck);
}

#[test]
fn ready_follows_the_default_model_alone() {
    let ok = [facts("a", Kind::Ready), facts("b", Kind::Failed)];
    let v = view(&ok, Some(0), &["openvino:cpu".into()]);
    assert!(v.ready && v.banner.is_none());
    assert_eq!(
        v.line,
        "Ready (1 other model did not load; see Models below)."
    );
    // `/v1/status` says degraded (ready) here; Home says not ready: the default failed.
    let v = view(&ok, Some(1), &["openvino:cpu".into()]);
    assert!(!v.ready);
    assert_eq!(v.line, "Not ready: the default model b failed to load.");
    let b = v.banner.unwrap();
    assert_eq!(b.tone, "error");
    assert!(
        b.text.contains("/v1/vision/detection is answered by b"),
        "{}",
        b.text
    );
    let hrefs: Vec<&str> = b.links.iter().map(|l| l.href.as_str()).collect();
    assert_eq!(hrefs, ["/logs", "/config#mrow-b", "/config#tab-models"]);
}

#[test]
fn a_lazy_default_serves_and_shows_no_banner() {
    let v = view(&[facts("a", Kind::Lazy)], Some(0), &[]);
    assert!(v.ready && v.banner.is_none());
    assert_eq!(v.line, "Ready");
    assert_eq!(v.running, "nothing yet: 1 model loads on the first request");
}

#[test]
fn a_loading_default_is_not_ready_with_an_info_banner() {
    let v = view(&[facts("a", Kind::Initializing)], Some(0), &[]);
    assert!(!v.ready);
    assert_eq!(v.line, "Not ready: the default model a is still loading.");
    let b = v.banner.unwrap();
    assert_eq!(b.tone, "note-info");
    assert!(b.links.is_empty());
    assert_eq!(v.running, "nothing yet: 1 model loading");
}

#[test]
fn a_download_failure_links_the_resource_and_auto_download() {
    let mut d = facts("a", Kind::Failed);
    d.why = Some(Why::Download {
        resources: vec![("ort-cuda".into(), "ONNX Runtime CUDA".into())],
        auto_download_off: true,
    });
    let v = view(&[d.clone()], Some(0), &[]);
    let b = v.banner.unwrap();
    assert!(b.text.contains("auto download is off"), "{}", b.text);
    assert_eq!(
        b.links,
        [
            link(
                "/config#resource-ort-cuda",
                "Download ONNX Runtime CUDA (Config > Resources)"
            ),
            link(
                "/config#downloads",
                "Turn on auto download (Config > Server)"
            ),
        ]
    );
    assert_eq!(v.running, "nothing: no enabled model loaded");
    let f = failure(&d.key, d.why.as_ref().unwrap());
    assert_eq!(f.short, "a download it needs is missing");
    // With auto download on, nothing to turn on.
    let f = failure(
        "a",
        &Why::Download {
            resources: vec![],
            auto_download_off: false,
        },
    );
    assert!(f.links.is_empty());
}

#[test]
fn a_stuck_default_says_so() {
    let mut d = facts("a", Kind::Failed);
    d.why = Some(Why::Stuck);
    let v = view(
        &[d, facts("b", Kind::Ready)],
        Some(0),
        &["openvino:cpu".into()],
    );
    assert_eq!(v.line, "Not ready: the default model a stopped answering.");
    assert_eq!(v.running, "openvino:cpu (1 of 2 models loaded)");
    let b = v.banner.unwrap();
    assert!(
        b.text
            .contains("it stopped answering; it is reloaded by itself")
    );
    assert_eq!(b.links.last().unwrap().href, "/config#tab-models");
}

#[test]
fn no_model_or_no_default() {
    let v = view(&[], None, &[]);
    assert_eq!(v.line, "Not ready: no model is enabled.");
    assert_eq!(v.running, "nothing: no model is enabled");
    assert_eq!(v.banner.unwrap().links[0].href, "/config#tab-models");
    let v = view(&[facts("a", Kind::Ready)], None, &["openvino:cpu".into()]);
    assert_eq!(v.line, "Not ready: there is no default model.");
    assert_eq!(v.running, "openvino:cpu");
}
