//! What the passes of a check add up ([`Acc`]): the report, the recall tally, the sample of frames
//! written, the write failures named and counted, and the models' measured pace.

use super::super::report::{RecallTally, RefineReport};
use super::super::write;
use std::collections::BTreeSet;

/// Most frames of a check's sample (the first frames written).
const SAMPLE: usize = 20;

/// Count what writing a fold did (`w`) into the report and the sample.
pub(super) fn count_written(acc: &mut Acc, w: &write::Written) {
    let rep = &mut acc.rep;
    rep.frames_checked += w.checked;
    rep.loose += w.loose;
    rep.found.add += w.found.add;
    rep.found.verify += w.found.verify;
    rep.found.relabel += w.found.relabel;
    rep.adds_at_spots += w.add_at_spots;
    rep.written.add += w.written.add;
    rep.written.verify += w.written.verify;
    rep.written.relabel += w.written.relabel;
    acc.changed.extend(w.changed.iter().cloned());
    acc.rep.frames_written = acc.changed.len();
    let room = SAMPLE.saturating_sub(acc.sample.len());
    acc.sample.extend(w.sample.iter().take(room).cloned());
}

/// What the folds of a check add up: the report, the recall tally, the sample, and how many
/// per-frame write failures the report names ([`write::MAX_FAILURES`] over the whole check; the
/// rest are counted in one line, so `report.json` and the task record stay small).
#[derive(Debug)]
pub struct Acc {
    pub rep: RefineReport,
    pub tally: RecallTally,
    pub sample: Vec<String>,
    /// Write failures named in `rep.warnings`.
    pub failures_shown: usize,
    /// Write failures not named.
    pub failures_more: usize,
    /// Frames whose label file changed (a fold's write and the closer look's count once).
    pub changed: BTreeSet<String>,
    /// IoU(`L`, `Z`) and `Z`'s area over `L`'s of the `tighten` suggestions the closer look
    /// left open (the replay prints their distribution).
    pub shapes: Vec<(f32, f32)>,
    /// The answered candidates that got no proposal, with why ([`write::Tightened::reasons`]; the
    /// replay prints them).
    pub tighten_reasons: Vec<(
        String,
        super::super::judge::Loose,
        super::super::judge::NoTighten,
    )>,
    /// Frames the models answered and the seconds they took ([`Acc::note_predict`]).
    pub predicted: (usize, f64),
    /// Seconds the models took to load, and how many passes reported it.
    pub loads: (f64, usize),
}

impl Acc {
    pub fn new(rep: RefineReport) -> Self {
        Self {
            rep,
            tally: RecallTally::default(),
            sample: Vec::new(),
            failures_shown: 0,
            failures_more: 0,
            changed: BTreeSet::new(),
            shapes: Vec::new(),
            tighten_reasons: Vec::new(),
            predicted: (0, 0.0),
            loads: (0.0, 0),
        }
    }

    /// Note that a model answered `frames` frames in `seconds`, of which `load` (when the
    /// predictor measured it, [`crate::training::autolabel::relabel::Detections::load_s`]) went to
    /// loading it: the report's [`RefineReport::predict_s_per_frame`] (the load taken off) and
    /// [`RefineReport::predict_load_s`] (the mean load) over every pass so far.
    pub fn note_predict(&mut self, frames: usize, seconds: f64, load: Option<f64>) {
        let load = load.filter(|l| l.is_finite() && *l >= 0.0);
        self.predicted.0 += frames;
        self.predicted.1 += (seconds - load.unwrap_or(0.0)).max(0.0);
        if let Some(l) = load {
            self.loads.0 += l.min(seconds.max(0.0));
            self.loads.1 += 1;
        }
        let four = |x: f64| (x * 10_000.0).round() / 10_000.0;
        let (n, s) = self.predicted;
        #[allow(clippy::cast_precision_loss, reason = "a count of frames")]
        let per = (n > 0 && s.is_finite()).then(|| s / n as f64);
        self.rep.predict_s_per_frame = per.map(four);
        #[allow(clippy::cast_precision_loss, reason = "a count of passes")]
        let mean = (self.loads.1 > 0).then(|| self.loads.0 / self.loads.1 as f64);
        self.rep.predict_load_s = mean.map(four);
    }

    /// Count what the closer look's writes did (`w`).
    pub fn note_tighten(&mut self, w: &write::Tightened) {
        self.rep.found.tighten += w.found;
        self.rep.written.tighten += w.written;
        self.shapes.extend(w.shapes.iter().copied());
        self.tighten_reasons.extend(w.reasons.iter().cloned());
        let room = SAMPLE.saturating_sub(self.sample.len());
        self.sample.extend(
            w.changed
                .iter()
                .filter(|r| !self.changed.contains(*r))
                .take(room)
                .cloned()
                .collect::<Vec<_>>(),
        );
        self.changed.extend(w.changed.iter().cloned());
        self.rep.frames_written = self.changed.len();
        self.push_failures(&w.failures, w.failed);
    }

    /// Name the write failures of `w` in the report while fewer than [`write::MAX_FAILURES`] are,
    /// count the others.
    pub fn note_failures(&mut self, w: &write::Written) {
        self.push_failures(&w.failures, w.failed);
    }

    /// Name the failures `shown` (of `failed` in all) in the report while fewer than
    /// [`write::MAX_FAILURES`] are, count the others.
    fn push_failures(&mut self, shown: &[String], failed: usize) {
        for f in shown {
            if self.failures_shown < write::MAX_FAILURES {
                self.rep.warnings.push(f.clone());
                self.failures_shown += 1;
            } else {
                self.failures_more += 1;
            }
        }
        self.failures_more += failed.saturating_sub(shown.len());
    }

    /// The one line for the failures not named, when there are any (at the end of a check).
    pub fn close_failures(&mut self) {
        if self.failures_more > 0 {
            self.rep.warnings.push(format!(
                "... and {} more frames whose suggestions could not be written",
                self.failures_more
            ));
            self.failures_more = 0;
        }
    }
}
