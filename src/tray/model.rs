//! Pure display model of the tray app: combines the service manager's state, the `/v1/status`
//! probe and an action in progress into one [`Display`] (menu status line, tooltip, icon color
//! and which menu actions are enabled). No GUI and no I/O, so it is unit-tested everywhere.

use crate::api::VersionInfo;
use crate::service_ctl::{Action, ServiceState};
use crate::tray::probe::{HttpStatus, StatusReport, label};
use std::net::SocketAddr;

/// Product name used in every text.
pub const PRODUCT: &str = "Blue Onyx Prism";
/// Longest status detail (e.g. a download progress line) shown in the menu.
const MAX_DETAIL_CHARS: usize = 70;
/// Windows truncates tray tooltips at 127 UTF-16 units; keep a margin on every OS.
const MAX_TOOLTIP_CHARS: usize = 120;
/// Tooltip line while the service runs but gives no status answer: the tray may ask the wrong port, its
/// own guess or a `--port` that was typed (docs/guides/install.md "Tray / menu bar icon"). At 40
/// characters it fits below "starting, nothing answers yet at" any IPv4 address.
const PORT_HINT: &str = "Wrong port? Start the tray with --port N";

/// Overall state as the tray shows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Health {
    NotInstalled,
    Stopped,
    /// Service starting, or running but HTTP not answering yet / models initializing.
    Starting,
    Ready,
    /// Serving, but some model failed.
    Degraded,
    Failed,
    Stopping,
    /// A start/stop/restart started from the tray is in progress.
    Busy(Action),
    Unknown,
}

/// Status dot color of the icon.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IconColor {
    Green,
    Amber,
    Red,
    Grey,
}

/// Everything the menu and the icon show for one state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Display {
    pub health: Health,
    /// First (disabled) menu line.
    pub status_line: String,
    pub tooltip: String,
    pub color: IconColor,
    pub can_start: bool,
    pub can_stop: bool,
    pub can_restart: bool,
    pub can_open_ui: bool,
}

/// Inputs of [`display`]: the latest poll plus the tray's own state.
#[derive(Clone, Debug, Default)]
pub struct Inputs<'a> {
    /// `service_ctl::query()`; `None` when it failed (treated as unknown).
    pub service: Option<ServiceState>,
    pub http: Option<&'a HttpStatus>,
    /// Action running right now.
    pub busy: Option<Action>,
    /// Error of the last action, still within its display time.
    pub error: Option<&'a str>,
    /// The address the tray asks, once the service has run or been starting for
    /// [`super::schedule::SILENT_FOR`] without a status answer.
    pub silent_at: Option<SocketAddr>,
}

/// Text of a busy state ("Starting…").
pub fn busy_text(action: Action) -> &'static str {
    match action {
        Action::Start => "Starting\u{2026}",
        Action::Stop => "Stopping\u{2026}",
        Action::Restart => "Restarting\u{2026}",
    }
}

/// Combine the inputs into what the tray shows.
pub fn display(inp: &Inputs<'_>) -> Display {
    let report = match inp.http {
        Some(HttpStatus::Answer(r)) => Some(r),
        _ => None,
    };
    let answers = report.is_some();
    let service = inp.service.unwrap_or(ServiceState::Unknown);

    let (health, text) = if let Some(a) = inp.busy {
        (Health::Busy(a), busy_text(a).to_string())
    } else if inp.service.is_none() && inp.http.is_none() {
        // Before the first poll.
        (Health::Unknown, "checking\u{2026}".to_string())
    } else {
        match service {
            ServiceState::NotInstalled => (Health::NotInstalled, String::new()),
            ServiceState::Stopped => (Health::Stopped, "stopped".to_string()),
            ServiceState::Stopping => (Health::Stopping, "stopping".to_string()),
            ServiceState::Starting => match (inp.http, inp.silent_at) {
                (Some(HttpStatus::Answer(r)), _) => from_report(r),
                (Some(HttpStatus::Invalid(e)), at @ Some(_)) => (
                    Health::Starting,
                    format!("starting ({})", unreadable(e, at)),
                ),
                (_, Some(at)) => (
                    Health::Starting,
                    format!("starting, nothing answers yet at http://{at}"),
                ),
                _ => (Health::Starting, "starting".to_string()),
            },
            ServiceState::Running => match (inp.http, inp.silent_at) {
                (Some(HttpStatus::Answer(r)), _) => from_report(r),
                (Some(HttpStatus::Invalid(e)), at) => {
                    (Health::Unknown, format!("running ({})", unreadable(e, at)))
                }
                (_, Some(at)) => (
                    Health::Starting,
                    format!("running, but nothing answers at http://{at}"),
                ),
                _ => (
                    Health::Starting,
                    "starting (waiting for the web server)".to_string(),
                ),
            },
            ServiceState::Unknown => match report {
                Some(r) => from_report(r),
                None => (Health::Unknown, "status unknown".to_string()),
            },
        }
    };

    let status_line = if health == Health::NotInstalled {
        format!("{PRODUCT} is not installed")
    } else {
        format!("{PRODUCT}: {text}")
    };
    let color = match health {
        Health::Ready => IconColor::Green,
        Health::Starting | Health::Degraded | Health::Busy(_) | Health::Stopping => {
            IconColor::Amber
        }
        Health::Failed => IconColor::Red,
        Health::Stopped | Health::Unknown | Health::NotInstalled => IconColor::Grey,
    };

    let idle = inp.busy.is_none();
    // Controls follow the service manager. With an unknown service state the HTTP probe
    // decides: a server that answers can be stopped / restarted, a silent one started.
    let (can_start, can_stop) = match service {
        ServiceState::Stopped => (true, false),
        ServiceState::Running | ServiceState::Starting => (false, true),
        ServiceState::Unknown if inp.http.is_none() => (false, false),
        ServiceState::Unknown => (!answers, answers),
        _ => (false, false),
    };
    let tooltip = match (&health, inp.error) {
        (_, Some(e)) => format!("{status_line}\nLast action failed: {e}"),
        (Health::Starting | Health::Unknown, None) if inp.silent_at.is_some() => {
            with_line(&status_line, PORT_HINT)
        }
        (Health::Ready | Health::Degraded | Health::Starting | Health::Failed, None) => {
            match report.and_then(other_version) {
                Some(line) => with_line(&status_line, &line),
                None => format!("{status_line}\nQuitting the tray keeps the service running"),
            }
        }
        _ => status_line.clone(),
    };
    Display {
        status_line,
        tooltip: clip(&tooltip, MAX_TOOLTIP_CHARS),
        color,
        can_start: idle && can_start,
        can_stop: idle && can_stop,
        can_restart: idle && can_stop,
        can_open_ui: idle && answers,
        health,
    }
}

/// `status_line` with `line` below it, whole: when both do not fit, the status is cut, which the menu
/// shows too.
fn with_line(status_line: &str, line: &str) -> String {
    let room = MAX_TOOLTIP_CHARS.saturating_sub(line.chars().count() + 1);
    format!("{}\n{line}", clip(status_line, room))
}

/// The tooltip line when the server is of another version than this app; `None` when it is the same
/// or does not say. The advice comes only when the server is the newer one: the app was open while both
/// were updated. "The new one" and not "it again": an upgrade from an archive leaves the old program
/// folder in place, with the old app in it. An app newer than the server gains nothing from it.
fn other_version(r: &StatusReport) -> Option<String> {
    let service = r.version.as_deref().filter(|v| *v != crate::VERSION)?;
    let both = format!("Service {service}, this app {}", crate::VERSION);
    let newer = matches!(
        (VersionInfo::parse(service, None), VersionInfo::parse(crate::VERSION, None)),
        (Ok(service), Ok(app)) if service > app
    );
    Some(if newer {
        format!("{both}: quit it and open the new one")
    } else {
        both
    })
}

/// Why an answer is no status report, with the address it came from once that lasts
/// ([`Inputs::silent_at`]).
fn unreadable(e: &str, at: Option<SocketAddr>) -> String {
    let at = at.map(|a| format!(" at http://{a}")).unwrap_or_default();
    format!("status unreadable{at}: {}", clip(e, MAX_DETAIL_CHARS))
}

/// Health and text from a `/v1/status` answer.
fn from_report(r: &StatusReport) -> (Health, String) {
    let usable = r
        .models
        .iter()
        .filter(|m| m.state == label::READY || m.state == label::LAZY)
        .count();
    let failed: Vec<_> = r
        .models
        .iter()
        .filter(|m| m.state == label::FAILED)
        .collect();
    let total = r.models.len();
    match r.status.as_str() {
        label::READY => (
            Health::Ready,
            format!("running \u{2014} {}", models_ready(usable)),
        ),
        // Degraded is also "one serves while another still loads" (QA-069): name what it is.
        label::DEGRADED => {
            let loading = r
                .models
                .iter()
                .filter(|m| m.state == label::INITIALIZING)
                .count();
            let (n, what) = if failed.is_empty() && loading > 0 {
                (loading, "loading")
            } else {
                (failed.len(), "failed")
            };
            (
                Health::Degraded,
                format!(
                    "running \u{2014} {n} of {total} model{} {what}",
                    if total == 1 { "" } else { "s" }
                ),
            )
        }
        label::INITIALIZING => {
            let detail = r
                .models
                .iter()
                .filter(|m| m.state == label::INITIALIZING)
                .find_map(|m| m.detail.as_deref().filter(|d| !d.trim().is_empty()));
            let text = match detail {
                Some(d) => format!("starting ({})", clip(d.trim(), MAX_DETAIL_CHARS)),
                None => "starting".to_string(),
            };
            (Health::Starting, text)
        }
        label::FAILED => {
            let text = match failed.first() {
                Some(m) => match m.detail.as_deref().filter(|d| !d.trim().is_empty()) {
                    Some(d) => format!("failed ({}: {})", m.name, clip(d.trim(), MAX_DETAIL_CHARS)),
                    None => format!("failed ({})", m.name),
                },
                None if total == 0 => "failed (no models configured)".to_string(),
                None => "failed".to_string(),
            };
            (Health::Failed, text)
        }
        // Unknown labels from a newer server: trust the `ready` flag.
        other if r.ready => (
            Health::Ready,
            format!("running ({other}) \u{2014} {}", models_ready(usable)),
        ),
        other => (Health::Starting, format!("starting ({other})")),
    }
}

fn models_ready(n: usize) -> String {
    format!("{n} model{} ready", if n == 1 { "" } else { "s" })
}

/// At most `max` characters of `s` (on a char boundary), with an ellipsis when cut.
pub fn clip(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let mut out: String = s.chars().take(max.saturating_sub(1)).collect();
    out.push('\u{2026}');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tray::probe::ModelStatus;

    fn model(name: &str, state: &str, detail: Option<&str>) -> ModelStatus {
        ModelStatus {
            name: name.into(),
            state: state.into(),
            device: Some("GPU".into()),
            detail: detail.map(Into::into),
        }
    }

    /// An answer of a server of this app's own version.
    fn answer(code: u16, status: &str, models: Vec<ModelStatus>) -> HttpStatus {
        HttpStatus::Answer(StatusReport {
            http_code: code,
            ready: code == 200,
            status: status.into(),
            models,
            version: Some(crate::VERSION.into()),
        })
    }

    fn show(service: Option<ServiceState>, http: &HttpStatus) -> Display {
        display(&Inputs {
            service,
            http: Some(http),
            ..Inputs::default()
        })
    }

    #[test]
    fn running_and_ready() {
        let http = answer(
            200,
            "ready",
            vec![model("a", "ready", None), model("b", "lazy", None)],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(d.health, Health::Ready);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running \u{2014} 2 models ready"
        );
        assert_eq!(d.color, IconColor::Green);
        assert!(!d.can_start && d.can_stop && d.can_restart && d.can_open_ui);
        assert!(d.tooltip.contains("keeps the service running"));
    }

    #[test]
    fn one_model_ready_is_singular() {
        let http = answer(200, "ready", vec![model("a", "ready", None)]);
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running \u{2014} 1 model ready"
        );
    }

    #[test]
    fn starting_shows_the_download_progress() {
        let http = answer(
            503,
            "initializing",
            vec![model(
                "IPcam-general",
                "initializing",
                Some("downloading OpenVINO runtime 42%"),
            )],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(d.health, Health::Starting);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: starting (downloading OpenVINO runtime 42%)"
        );
        assert_eq!(d.color, IconColor::Amber);
        assert!(d.can_stop && d.can_restart && !d.can_start && d.can_open_ui);
    }

    #[test]
    fn running_without_http_is_starting() {
        let d = show(Some(ServiceState::Running), &HttpStatus::Unreachable);
        assert_eq!(d.health, Health::Starting);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: starting (waiting for the web server)"
        );
        assert!(!d.can_open_ui && d.can_stop);
    }

    #[test]
    fn service_starting_without_http() {
        let d = show(Some(ServiceState::Starting), &HttpStatus::Unreachable);
        assert_eq!(d.health, Health::Starting);
        assert_eq!(d.status_line, "Blue Onyx Prism: starting");
        assert!(d.can_stop && !d.can_start);
    }

    fn silent(service: ServiceState, http: &HttpStatus, at: &str) -> Display {
        display(&Inputs {
            service: Some(service),
            http: Some(http),
            silent_at: Some(at.parse().unwrap()),
            ..Inputs::default()
        })
    }

    #[test]
    fn a_service_silent_for_long_names_the_address() {
        let http = HttpStatus::Unreachable;
        let d = silent(ServiceState::Running, &http, "127.0.0.1:4000");
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running, but nothing answers at http://127.0.0.1:4000"
        );
        assert_eq!(d.color, IconColor::Amber);
        assert!(!d.can_open_ui && d.can_stop && d.can_restart && !d.can_start);
        assert_eq!(d.tooltip, format!("{}\n{PORT_HINT}", d.status_line));

        let d = silent(ServiceState::Starting, &http, "127.0.0.1:4000");
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: starting, nothing answers yet at http://127.0.0.1:4000"
        );
        assert!(d.tooltip.ends_with(PORT_HINT), "{}", d.tooltip);

        // The longest IPv4 address fits too.
        let d = silent(ServiceState::Starting, &http, "192.168.100.200:32168");
        assert_eq!(d.tooltip, format!("{}\n{PORT_HINT}", d.status_line));

        // A long address: the hint stays whole.
        let at = "[2001:db8:1111:2222:3333:4444:5555:6666]:32168";
        let d = silent(ServiceState::Running, &http, at);
        assert!(d.status_line.ends_with(at));
        assert_eq!(d.tooltip.chars().count(), MAX_TOOLTIP_CHARS);
        assert!(d.tooltip.ends_with(PORT_HINT), "{}", d.tooltip);
    }

    /// Another program on the port does answer, so "nothing answers" would be wrong.
    #[test]
    fn another_programs_answer_is_not_nothing() {
        let http = HttpStatus::Invalid("HTTP 404".into());
        for (service, text) in [
            (ServiceState::Running, "running"),
            (ServiceState::Starting, "starting"),
        ] {
            let d = silent(service, &http, "127.0.0.1:32168");
            assert_eq!(
                d.status_line,
                format!(
                    "Blue Onyx Prism: {text} (status unreadable at http://127.0.0.1:32168: HTTP 404)"
                )
            );
            assert!(d.tooltip.ends_with(PORT_HINT), "{}", d.tooltip);
        }
        // Before the time is up: no address, no hint.
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running (status unreadable: HTTP 404)"
        );
        assert!(!d.tooltip.contains(PORT_HINT), "{}", d.tooltip);
        let d = show(Some(ServiceState::Starting), &http);
        assert_eq!(d.status_line, "Blue Onyx Prism: starting");
    }

    #[test]
    fn a_server_of_another_version_is_named() {
        let tooltip = |version: Option<&str>| {
            let http = HttpStatus::Answer(StatusReport {
                http_code: 200,
                ready: true,
                status: "ready".into(),
                models: vec![model("a", "ready", None)],
                version: version.map(Into::into),
            });
            show(Some(ServiceState::Running), &http).tooltip
        };
        let app = crate::VERSION;
        let newer = tooltip(Some("99.0.0"));
        assert!(
            newer.ends_with(&format!(
                "\nService 99.0.0, this app {app}: quit it and open the new one"
            )),
            "{newer}"
        );
        // Another app does not help against an older server, or an unknown version.
        for other in ["0.0.1", "nightly"] {
            let t = tooltip(Some(other));
            assert!(
                t.ends_with(&format!("\nService {other}, this app {app}")),
                "{t}"
            );
        }
        for same in [Some(app), None] {
            let t = tooltip(same);
            assert!(!t.contains("this app"), "{t}");
            assert!(t.contains("keeps the service running"), "{t}");
        }
    }

    /// A long download line is cut, never the version line.
    #[test]
    fn the_version_line_stays_whole_below_a_long_status() {
        let detail = "d".repeat(200);
        let http = HttpStatus::Answer(StatusReport {
            http_code: 503,
            ready: false,
            status: "initializing".into(),
            models: vec![model("a", "initializing", Some(&detail))],
            version: Some("99.0.0".into()),
        });
        let t = show(Some(ServiceState::Running), &http).tooltip;
        assert_eq!(t.chars().count(), MAX_TOOLTIP_CHARS);
        assert!(t.ends_with("quit it and open the new one"), "{t}");
    }

    #[test]
    fn degraded_and_failed() {
        let http = answer(
            200,
            "degraded",
            vec![
                model("a", "ready", None),
                model("b", "failed", Some("boom")),
            ],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(d.health, Health::Degraded);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running \u{2014} 1 of 2 models failed"
        );
        assert_eq!(d.color, IconColor::Amber);

        let http = answer(
            503,
            "failed",
            vec![model("b", "failed", Some("no GPU found"))],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(d.health, Health::Failed);
        assert_eq!(d.status_line, "Blue Onyx Prism: failed (b: no GPU found)");
        assert_eq!(d.color, IconColor::Red);
        assert!(d.can_stop && d.can_restart && d.can_open_ui && !d.can_start);
    }

    #[test]
    fn degraded_while_a_model_loads_says_loading() {
        // QA-069: /v1/status is 200 "degraded" while one model serves and another loads.
        let http = answer(
            200,
            "degraded",
            vec![
                model("a", "ready", None),
                model("b", "initializing", Some("compiling on GPU")),
            ],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert_eq!(d.health, Health::Degraded);
        assert_eq!(
            d.status_line,
            "Blue Onyx Prism: running \u{2014} 1 of 2 models loading"
        );
    }

    #[test]
    fn stopped_and_not_installed() {
        let d = show(Some(ServiceState::Stopped), &HttpStatus::Unreachable);
        assert_eq!(d.health, Health::Stopped);
        assert_eq!(d.status_line, "Blue Onyx Prism: stopped");
        assert_eq!(d.color, IconColor::Grey);
        assert!(d.can_start && !d.can_stop && !d.can_restart && !d.can_open_ui);

        let d = show(Some(ServiceState::NotInstalled), &HttpStatus::Unreachable);
        assert_eq!(d.health, Health::NotInstalled);
        assert_eq!(d.status_line, "Blue Onyx Prism is not installed");
        assert_eq!(d.color, IconColor::Grey);
        assert!(!d.can_start && !d.can_stop && !d.can_restart && !d.can_open_ui);
    }

    #[test]
    fn stopping_allows_nothing_but_the_ui() {
        let http = answer(200, "ready", vec![model("a", "ready", None)]);
        let d = show(Some(ServiceState::Stopping), &http);
        assert_eq!(d.health, Health::Stopping);
        assert_eq!(d.status_line, "Blue Onyx Prism: stopping");
        assert!(!d.can_start && !d.can_stop && !d.can_restart && d.can_open_ui);
    }

    #[test]
    fn busy_disables_everything() {
        let http = answer(200, "ready", vec![model("a", "ready", None)]);
        let d = display(&Inputs {
            service: Some(ServiceState::Running),
            http: Some(&http),
            busy: Some(Action::Restart),
            ..Inputs::default()
        });
        assert_eq!(d.health, Health::Busy(Action::Restart));
        assert_eq!(d.status_line, "Blue Onyx Prism: Restarting\u{2026}");
        assert_eq!(d.color, IconColor::Amber);
        assert!(!d.can_start && !d.can_stop && !d.can_restart && !d.can_open_ui);
    }

    #[test]
    fn unknown_service_follows_http() {
        let http = answer(200, "ready", vec![model("a", "ready", None)]);
        let d = show(None, &http);
        assert_eq!(d.health, Health::Ready);
        assert!(d.can_stop && d.can_restart && !d.can_start);

        let d = show(None, &HttpStatus::Unreachable);
        assert_eq!(d.health, Health::Unknown);
        assert_eq!(d.status_line, "Blue Onyx Prism: status unknown");
        assert!(d.can_start && !d.can_stop);
    }

    #[test]
    fn before_the_first_poll() {
        let d = display(&Inputs::default());
        assert_eq!(d.health, Health::Unknown);
        assert_eq!(d.status_line, "Blue Onyx Prism: checking\u{2026}");
        assert!(!d.can_open_ui && !d.can_stop && !d.can_start);
    }

    #[test]
    fn error_goes_into_the_tooltip_clipped() {
        let long = "x".repeat(500);
        let d = display(&Inputs {
            service: Some(ServiceState::Stopped),
            http: Some(&HttpStatus::Unreachable),
            error: Some(&long),
            ..Inputs::default()
        });
        assert!(d.tooltip.contains("Last action failed: x"));
        assert_eq!(d.tooltip.chars().count(), MAX_TOOLTIP_CHARS);
        assert!(d.tooltip.ends_with('\u{2026}'));
    }

    #[test]
    fn long_detail_is_clipped() {
        let detail = "d".repeat(200);
        let http = answer(
            503,
            "initializing",
            vec![model("a", "initializing", Some(&detail))],
        );
        let d = show(Some(ServiceState::Running), &http);
        assert!(d.status_line.chars().count() < 100);
        assert!(d.status_line.ends_with("\u{2026})"));
    }

    #[test]
    fn clip_respects_char_boundaries() {
        assert_eq!(clip("h\u{e9}llo", 10), "h\u{e9}llo");
        assert_eq!(clip("h\u{e9}llo", 3), "h\u{e9}\u{2026}");
    }
}
