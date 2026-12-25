//! Home's first lines, pure: whether Blue Iris gets detections now ([`view`]), the banner that
//! says why not and where to fix it, the "Running on" line, and the one-line state of a failed
//! model with its fix ([`failure`]).
//!
//! - **Ready follows the default model**: `POST /v1/vision/detection` is answered by the default
//!   model alone, so Home says "Not ready" whenever that model cannot serve (Failed, or still
//!   loading), even when `GET /v1/status` answers ready because another model serves (its
//!   `degraded`). A lazy default ([`Kind::Lazy`]) serves: it loads on its first request.
//! - **The fix comes from what the model waits for**, never from its message text: a failed model
//!   that this generation's provision lists resources for ([`crate::resources::provision::
//!   Provision::blocks`]) and the manager has not installed since waits for a download, with
//!   auto download off ([`Why::Download`], [`why_failed`]). Our OpenVINO does not count where another
//!   one runs (`pages::home_facts`). A worker whose inference never returned is [`Why::Stuck`]; anything else did not load
//!   ([`Why::Load`]).
//! - **A GPU that stopped answering is said although the model is Ready** ([`gpu_hung`]): it
//!   serves on another device until the driver answers or the service is restarted. Only
//!   while the GPU hangs: a model on a fallback for another reason says nothing.
//!
//! The handler (`pages::welcome`) reads the workers and the provision; [`gpu_hung`] reads one
//! worker, everything else here is a function of those facts. Both are unit-tested below.

use super::status::Kind;
use crate::backend::plan::LoadFailure;
use crate::backend::spec::{Device, Target};
use crate::sync::RwLockExt;
use crate::worker::{Hung, WorkerHandle};

/// Why a failed model failed, as far as a fix is concerned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Why {
    /// It waits for downloads it may not fetch: `(resource id, title)` of each, and whether
    /// auto download is off (then turning it on fetches them at the next start).
    Download {
        resources: Vec<(String, String)>,
        auto_download_off: bool,
    },
    /// Its inference never returned; the supervisor reloads it.
    Stuck,
    /// Its load (file, compile, device) failed.
    Load,
}

/// A resource this generation's provision listed a model waiting for, and whether the download
/// manager has installed it since (the list is made once per generation).
#[derive(Debug, Clone)]
pub(super) struct Waiting {
    pub(super) id: String,
    pub(super) title: String,
    pub(super) installed: bool,
}

/// Why a failed model failed: stuck inference, else the downloads it still waits for (those
/// installed since the generation started no longer count: a file downloaded at startup and a
/// compile that failed after it is a failed load), else a failed load.
pub(super) fn why_failed(stuck: bool, waits: Vec<Waiting>, auto_download_off: bool) -> Why {
    let open: Vec<(String, String)> = waits
        .into_iter()
        .filter(|w| !w.installed)
        .map(|w| (w.id, w.title))
        .collect();
    if stuck {
        Why::Stuck
    } else if open.is_empty() {
        Why::Load
    } else {
        Why::Download {
            resources: open,
            auto_download_off,
        }
    }
}

/// What Home knows of one served model.
#[derive(Debug, Clone)]
pub(super) struct Facts {
    pub(super) name: String,
    /// `normalize_name(name)`: its Config > Models row is `#mrow-<key>`.
    pub(super) key: String,
    pub(super) kind: Kind,
    /// Set when `kind` is [`Kind::Failed`].
    pub(super) why: Option<Why>,
    /// Set when it is Ready away from a GPU that hangs ([`gpu_hung`]).
    pub(super) gpu_hung: Option<String>,
}

/// What a model says that is Ready on another device because its GPU (or NPU) stopped answering and
/// still does not (`hung`: [`crate::worker::hung_device`]); None for every other model. A GPU
/// refused only because no reaper is free is not known to hang.
pub(super) fn gpu_hung(w: &WorkerHandle, hung: impl Fn(&Device) -> Option<Hung>) -> Option<String> {
    let better = w.better().filter(|_| w.state.is_ready())?;
    let left = better.candidate.device;
    if better.failure != LoadFailure::DeviceLost || !hung(&left).is_some_and(|h| h.hangs()) {
        return None;
    }
    let kind = match left.target {
        Target::Npu => "NPU",
        _ => "GPU",
    };
    let device = w.device.read_recover();
    let on = device.as_ref()?;
    let cpu = crate::backend::spec::parse(&on.spec).is_ok_and(|s| s.is_cpu());
    let on = if cpu {
        "the CPU".to_string()
    } else {
        on.shown_spec()
    };
    Some(format!(
        "The {kind} {left} stopped answering; running on {on} until that {kind} answers or the \
         service is restarted"
    ))
}

/// A link of the banner or of a failed row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Link {
    pub(super) href: String,
    pub(super) label: String,
}

fn link(href: impl Into<String>, label: impl Into<String>) -> Link {
    Link {
        href: href.into(),
        label: label.into(),
    }
}

/// The banner under the first line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Banner {
    /// `error` (Blue Iris gets nothing and something must be done) or `note-info` (it is
    /// loading, or serves away from a hung GPU), the page's tone classes.
    pub(super) tone: &'static str,
    pub(super) text: String,
    pub(super) links: Vec<Link>,
}

/// Home's first lines.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct View {
    /// The default model serves (ready or lazy).
    pub(super) ready: bool,
    /// "Ready", "Not ready: ...".
    pub(super) line: String,
    pub(super) banner: Option<Banner>,
    /// The "Running on" value.
    pub(super) running: String,
}

/// A failed row on Home: one line (after "Failed:") and its fix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Failure {
    pub(super) short: &'static str,
    pub(super) links: Vec<Link>,
}

fn plural(n: usize, one: &str, many: &str) -> String {
    format!("{n} {}", if n == 1 { one } else { many })
}

/// The one-line reason of a failed model and the links that fix it.
pub(super) fn failure(key: &str, why: &Why) -> Failure {
    match why {
        Why::Download {
            resources,
            auto_download_off,
        } => {
            let mut links: Vec<Link> = resources
                .iter()
                .map(|(id, title)| {
                    link(
                        format!("/config#resource-{id}"),
                        format!("Download {title} (Config > Resources)"),
                    )
                })
                .collect();
            if *auto_download_off {
                links.push(link(
                    "/config#downloads",
                    "Turn on auto download (Config > Server)",
                ));
            }
            Failure {
                short: "a download it needs is missing",
                links,
            }
        }
        Why::Stuck => Failure {
            short: "it stopped answering",
            links: vec![link("/logs", "See the log")],
        },
        Why::Load => Failure {
            short: "it did not load",
            links: vec![
                link("/logs", "See the log"),
                link(
                    format!("/config#mrow-{key}"),
                    "Its device and settings (Config > Models)",
                ),
            ],
        },
    }
}

/// Who the detection API answers, from `detection_clients` in effect
/// ([`crate::config::DetectionClients::effective`]): Home's line under its status and in its
/// Usage text. The default (`this machine`) refuses a Blue Iris on another computer, so it says
/// how to open it.
pub(super) fn clients_line(clients: &crate::config::DetectionClients) -> String {
    use crate::config::DetectionClients;
    match clients {
        DetectionClients::ThisMachine => "Answers Blue Iris on this machine only: for a Blue Iris \
             on another machine, set detection_clients to \"lan\" in the config file \
             (docs/guides/network-and-accounts.md \"Detection clients\")."
            .to_string(),
        DetectionClients::Lan => "Answers Blue Iris from the local network \
             (detection_clients \"lan\")."
            .to_string(),
        DetectionClients::List(entries) => {
            // Entries as stored: the word "this machine" or a network.
            let mut names: Vec<&str> = entries.iter().map(String::as_str).collect();
            let last = names.pop().unwrap_or("nobody");
            let who = if names.is_empty() {
                last.to_string()
            } else {
                format!("{} and {last}", names.join(", "))
            };
            format!("Answers Blue Iris from {who} only (detection_clients in the config file).")
        }
    }
}

/// Home's first lines from the served models (config order), the default's index among them
/// and the distinct devices of the loaded ones, as the pages write them (`openvino:gpu.0`).
pub(super) fn view(models: &[Facts], default: Option<usize>, devices: &[String]) -> View {
    let usable = |k: Kind| matches!(k, Kind::Ready | Kind::Lazy);
    let running = running_line(models, devices);
    let Some(d) = default.and_then(|i| models.get(i)) else {
        let (line, text) = if models.is_empty() {
            (
                "Not ready: no model is enabled.",
                "Blue Iris gets no detections: no model is enabled, so /v1/vision/detection has \
                 nothing to answer with.",
            )
        } else {
            (
                "Not ready: there is no default model.",
                "Blue Iris gets no detections: /v1/vision/detection needs a default model.",
            )
        };
        return View {
            ready: false,
            line: line.to_string(),
            banner: Some(Banner {
                tone: "error",
                text: text.to_string(),
                links: vec![link("/config#tab-models", "Choose one (Config > Models)")],
            }),
            running,
        };
    };
    if usable(d.kind) {
        let failed = models.iter().filter(|m| m.kind == Kind::Failed).count();
        let line = if failed > 0 {
            format!(
                "Ready ({} did not load; see Models below).",
                plural(failed, "other model", "other models")
            )
        } else {
            "Ready".to_string()
        };
        return View {
            ready: true,
            line,
            banner: d.gpu_hung.as_ref().map(|text| Banner {
                tone: "note-info",
                text: format!(
                    "Blue Iris still gets detections. {text}. Restart server on the Config page \
                     is not enough."
                ),
                links: vec![link("/logs", "See the log")],
            }),
            running,
        };
    }
    let another = models
        .iter()
        .any(|m| m.name != d.name && usable(m.kind))
        .then(|| {
            link(
                "/config#tab-models",
                "Use another default for now (Config > Models)",
            )
        });
    let (line, banner) = if d.kind == Kind::Initializing {
        (
            format!("Not ready: the default model {} is still loading.", d.name),
            Banner {
                tone: "note-info",
                text: format!(
                    "Blue Iris gets no detections until {} is loaded: /v1/vision/detection \
                     answers that it is loading meanwhile.",
                    d.name
                ),
                links: Vec::new(),
            },
        )
    } else {
        let why = d.why.clone().unwrap_or(Why::Load);
        let fix = failure(&d.key, &why);
        let cause = match &why {
            Why::Download {
                auto_download_off: true,
                ..
            } => "a file it needs is not downloaded and auto download is off",
            Why::Download { .. } => "a file it needs is not downloaded",
            Why::Stuck => "it stopped answering; it is reloaded by itself",
            Why::Load => "it failed to load",
        };
        let verb = if why == Why::Stuck {
            "stopped answering"
        } else {
            "failed to load"
        };
        (
            format!("Not ready: the default model {} {verb}.", d.name),
            Banner {
                tone: "error",
                text: format!(
                    "Blue Iris gets no detections: /v1/vision/detection is answered by {}, \
                     which is not loaded: {cause}.",
                    d.name
                ),
                links: fix.links.into_iter().chain(another).collect(),
            },
        )
    };
    View {
        ready: false,
        line,
        banner: Some(banner),
        running,
    }
}

/// "openvino:gpu.0 (1 of 4 models loaded)", or what is going on while nothing is loaded.
fn running_line(models: &[Facts], devices: &[String]) -> String {
    let count = |k: Kind| models.iter().filter(|m| m.kind == k).count();
    let (ready, total) = (count(Kind::Ready), models.len());
    if !devices.is_empty() {
        let all = devices.join(", ");
        return if ready == total {
            all
        } else {
            format!("{all} ({ready} of {total} models loaded)")
        };
    }
    if total == 0 {
        return "nothing: no model is enabled".to_string();
    }
    let (loading, lazy) = (count(Kind::Initializing), count(Kind::Lazy));
    let mut parts = Vec::new();
    if loading > 0 {
        parts.push(format!("{} loading", plural(loading, "model", "models")));
    }
    if lazy > 0 {
        parts.push(format!(
            "{} on the first request",
            plural(lazy, "model loads", "models load")
        ));
    }
    if parts.is_empty() {
        "nothing: no enabled model loaded".to_string()
    } else {
        format!("nothing yet: {}", parts.join(", "))
    }
}

#[cfg(test)]
mod tests {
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
}
