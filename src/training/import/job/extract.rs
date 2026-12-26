//! The extraction of one video's candidate frames (`import_footage.py extract`,
//! `ImportJob::extract_one`): the script's events, what they add up to ([`Extracted`]) and the
//! warning for the videos that stopped at their share ([`capped_warning`]).

use super::super::MAX_CANDIDATES_TOTAL;
use super::super::disk::{self, Guard};
use super::ImportJob;
use crate::resources::export::CommandRunner;
use crate::training::pyenv;
use crate::training::task::TaskReport;
use anyhow::Result;
use std::ffi::OsString;
use std::path::Path;

/// One `frame` event of `import_footage.py extract`.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Found {
    pub(super) file: String,
    pub(super) t: f64,
    pub(super) pts: Option<f64>,
    pub(super) n: Option<u64>,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) full: bool,
}

impl Found {
    /// The event's fields; `None` without a file name or time. Without the source size the
    /// stored size is the source's (`full`).
    fn parse(ev: &serde_json::Value) -> Option<Found> {
        let file = ev.get("file")?.as_str()?.to_string();
        let t = ev.get("t")?.as_f64()?;
        let dim = |k: &str| {
            ev.get(k)
                .and_then(serde_json::Value::as_u64)
                .and_then(|v| u32::try_from(v).ok())
        };
        let (w, h) = (dim("w").unwrap_or(0), dim("h").unwrap_or(0));
        let (width, height) = (dim("sw").unwrap_or(w), dim("sh").unwrap_or(h));
        let full = ev
            .get("full")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or((width, height) == (w, h));
        Some(Found {
            file,
            t,
            pts: ev.get("pts").and_then(serde_json::Value::as_f64),
            n: ev.get("n").and_then(serde_json::Value::as_u64),
            width,
            height,
            full,
        })
    }
}

/// What one extraction found.
#[derive(Debug, Default)]
pub(super) struct Extracted {
    /// Frame files (in the video's output folder), their time and where they are in the video.
    pub(super) found: Vec<Found>,
    /// Stopped at its `--max-frames`.
    pub(super) capped: bool,
    /// `hw:<type>` or `sw` (the helper's `start` event; `sw` after a hardware fallback).
    pub(super) decoder: Option<String>,
    /// The video's length in seconds (`start` / `done` events), when its header has one.
    pub(super) duration: Option<f64>,
}

/// Frames between two free-space checks of a running helper.
const GUARD_EVERY: usize = 20;

/// One warning for the videos that stopped at their share of the candidate budget (`quotas`,
/// one per such video, of `read` videos extracted), instead of a line per video: "3 of 12 videos
/// stopped at their share (1,500 frames each)".
pub(in crate::training::import) fn capped_warning(
    quotas: &[usize],
    read: usize,
    per_video_max: usize,
) -> Option<String> {
    let lo = quotas.iter().copied().min()?;
    let hi = quotas.iter().copied().max().unwrap_or(lo);
    let t = crate::training::text::thousands;
    let share = if lo == hi {
        format!("{} frames each", t(lo))
    } else {
        format!("{}-{} frames", t(lo), t(hi))
    };
    Some(format!(
        "{} of {} {} stopped at their share ({share}); the rest of {} was not read (the import \
         reads at most {} candidate frames, at most {} per video)",
        t(quotas.len()),
        t(read.max(quotas.len())),
        if read.max(quotas.len()) == 1 {
            "video"
        } else {
            "videos"
        },
        if quotas.len() == 1 {
            "that video"
        } else {
            "those videos"
        },
        t(MAX_CANDIDATES_TOTAL),
        t(per_video_max)
    ))
}

impl ImportJob {
    /// Extract the frames of `video` into `out` (`import_footage.py extract`), at most `quota`,
    /// downscaled to [`disk::CANDIDATE_MAX_SIDE`]. The work folder's space is checked every
    /// [`GUARD_EVERY`] frames (a trip stops the helper).
    #[allow(
        clippy::too_many_arguments,
        reason = "the per-video inputs of one helper run"
    )]
    pub(super) fn extract_one(
        &self,
        runner: &dyn CommandRunner,
        script: &OsString,
        expr: &str,
        video: &Path,
        out: &Path,
        quota: usize,
        line: &mut dyn FnMut(&str),
        guard: &Guard,
    ) -> Result<Extracted> {
        let cancel = &guard.stop;
        let mut ex = Extracted::default();
        let text = |ev: &serde_json::Value, k: &str| {
            ev.get(k)
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        };
        pyenv::run_script(
            runner,
            &self.paths,
            self.platform,
            &self.work,
            self.timeout,
            vec![
                script.clone(),
                "extract".into(),
                "--video".into(),
                video.as_os_str().to_owned(),
                "--out".into(),
                out.as_os_str().to_owned(),
                "--select".into(),
                expr.into(),
                "--max-frames".into(),
                quota.to_string().into(),
                "--hwaccel".into(),
                self.request.hwaccel.as_str().into(),
                "--max-side".into(),
                disk::CANDIDATE_MAX_SIDE.to_string().into(),
            ],
            "import",
            &mut |ev, _| match ev.get("event").and_then(serde_json::Value::as_str) {
                Some("frame") => {
                    if let Some(f) = Found::parse(ev) {
                        ex.found.push(f);
                        if ex.found.len() % GUARD_EVERY == 0 {
                            guard.check_work();
                        }
                    }
                }
                Some("start" | "decoder") => {
                    if let Some(d) = text(ev, "decoder") {
                        ex.decoder = Some(d);
                    }
                    if let Some(d) = ev.get("duration").and_then(serde_json::Value::as_f64) {
                        ex.duration = Some(d);
                    }
                }
                Some("done") => {
                    ex.capped = ev.get("capped").and_then(serde_json::Value::as_bool) == Some(true);
                    if let Some(d) = ev.get("duration").and_then(serde_json::Value::as_f64) {
                        ex.duration = Some(d);
                    }
                }
                _ => {}
            },
            &mut |rep| {
                if let TaskReport::Line(l) = rep {
                    line(l);
                }
            },
            cancel,
        )?;
        Ok(ex)
    }
}

#[cfg(test)]
mod tests;
