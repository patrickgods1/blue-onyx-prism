//! What the Dataset and Home pages and `GET /v1/dataset` say about the collector, so an
//! unwritable folder never looks like a quiet camera: counts since this process started, the last
//! frame and the last error in [`Health`], and the sentence of [`note`] and Home's [`state_word`]. Pure
//! but for [`Counts::now`], which reads [`METRICS`].

use super::Status;
use super::metrics::{Dropped, METRICS};
use serde::Serialize;

/// An error of the collector, with when it happened.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LastError {
    pub message: String,
    /// UTC, RFC 3339.
    pub at: String,
}

/// Frames not saved for one reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DropCount {
    /// `dataset_dropped_total{reason}`.
    pub reason: &'static str,
    /// The reason in plain words.
    pub plain: &'static str,
    pub count: u64,
}

/// The collector's counts since this process started.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct Counts {
    /// Detection requests received, collection on or off (no Test page uploads).
    pub requests_seen: u64,
    /// Answered requests handed to the collector while it was on.
    pub frames_offered: u64,
    pub frames_saved: u64,
    /// Frames that matched no enabled bucket.
    pub no_bucket: u64,
    /// Every reason, zeros included.
    pub dropped: Vec<DropCount>,
}

impl Counts {
    pub fn now() -> Self {
        Self {
            requests_seen: METRICS.requests(),
            frames_offered: METRICS.offered(),
            frames_saved: METRICS.saved(),
            no_bucket: METRICS.no_bucket(),
            dropped: Dropped::ALL
                .into_iter()
                .map(|d| DropCount {
                    reason: d.as_str(),
                    plain: d.plain(),
                    count: METRICS.dropped(d),
                })
                .collect(),
        }
    }

    /// The most frequent reason a frame was not saved.
    fn top_drop(&self) -> Option<&DropCount> {
        self.dropped
            .iter()
            .filter(|d| d.count > 0)
            .max_by_key(|d| d.count)
    }
}

fn images(n: u64) -> String {
    if n == 1 {
        "1 image has".to_string()
    } else {
        format!("{n} images have")
    }
}

/// The one sentence that explains an empty dataset, None when there is nothing to explain:
/// collection is off, stopped for disk space or a missing folder (the stop is shown on its own), or
/// saving frames.
pub fn note(
    enabled: bool,
    stopped: bool,
    c: &Counts,
    last_error: Option<&LastError>,
) -> Option<String> {
    if !enabled || stopped || c.frames_saved > 0 {
        return None;
    }
    if c.requests_seen == 0 {
        return Some("Blue Iris has not sent any images since this service started.".to_string());
    }
    if c.frames_offered == 0 {
        return Some(format!(
            "{} come in since this service started, but none has reached the collector since it \
             was turned on. If this stays, check on the Home page that a model is ready.",
            images(c.requests_seen)
        ));
    }
    let why = if let Some(e) = last_error {
        format!("The last error: {}", e.message)
    } else if let Some(d) = c.top_drop() {
        format!("The main reason: {} ({}).", d.plain, d.count)
    } else if c.no_bucket > 0 {
        "None of them matched a bucket that is turned on.".to_string()
    } else {
        "They may still be waiting to be saved.".to_string()
    };
    Some(format!(
        "{} reached the collector since this service started, and no frame was saved. {why}",
        images(c.frames_offered)
    ))
}

/// Home's word for the collector: `collecting`, `stopped` (by itself: the disk guard, a missing folder) or
/// `not collecting`.
pub fn state_word(enabled: bool, stopped: bool) -> &'static str {
    match (enabled, stopped) {
        (true, true) => "stopped",
        (true, false) => "collecting",
        (false, _) => "not collecting",
    }
}

/// The newest frame's time: the last one saved by this process, else the newest in the folder.
fn last_frame_at(s: &Status) -> Option<String> {
    s.last_saved_at.clone().or_else(|| {
        s.summary
            .by_camera
            .values()
            .map(|c| c.newest.as_str())
            .max()
            .filter(|t| !t.is_empty())
            .map(str::to_string)
    })
}

/// The `collection` object of `GET /v1/dataset` and the Collect tab's Status card.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Health {
    #[serde(flatten)]
    pub counts: Counts,
    /// UTC, RFC 3339.
    pub last_frame_at: Option<String>,
    /// [`Self::last_frame_at`] in the configured time zone, for pages.
    pub last_frame_when: Option<String>,
    /// The last error, else why the clean-up waits ([`Status::busy`]).
    pub last_error: Option<String>,
    /// UTC, RFC 3339.
    pub last_error_at: Option<String>,
    /// [`Self::last_error_at`] in the configured time zone, for pages.
    pub last_error_when: Option<String>,
    /// [`note`].
    pub note: Option<String>,
}

impl Health {
    pub fn of(enabled: bool, s: &Status, counts: Counts) -> Self {
        let zone = crate::clock::zone();
        let last_frame_at = last_frame_at(s);
        let shown = s.last_error.as_ref().or(s.busy.as_ref());
        let last_error_at = shown.map(|e| e.at.clone());
        Self {
            last_frame_when: last_frame_at.as_deref().map(|t| zone.display_stored(t)),
            last_error_when: last_error_at.as_deref().map(|t| zone.display_stored(t)),
            note: note(
                enabled,
                s.disabled.is_some() || s.folder_problem.is_some(),
                &counts,
                s.last_error.as_ref(),
            ),
            last_frame_at,
            last_error: shown.map(|e| e.message.clone()),
            last_error_at,
            counts,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
