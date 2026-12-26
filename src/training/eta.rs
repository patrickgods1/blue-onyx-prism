//! How long the job on the queue has run and how long its current step should still take, for the
//! Jobs tab of the Train area. The clock lives in the service's memory only: a job that
//! survives no restart needs no record.
//!
//! The rate is measured from the first percent a step gains, not from its start: what comes before
//! it (loading a model, opening a video) does not repeat, and counting it would overstate every
//! early estimate. Time spent paused counts as nothing. A step's percent going back (a stage that
//! starts over) measures again from there.

use std::time::{Duration, Instant};

/// Percent a step must gain from where it is measured before it gives an estimate.
const MIN_GAIN: u8 = 2;
/// Seconds of measured progress before a step gives an estimate.
const MIN_MEASURED_S: f64 = 5.0;

/// What the clock says at one moment.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JobTiming {
    /// Time the job ran, pauses left out.
    pub elapsed_s: f64,
    /// Time it spent paused in the current step (a pause before it is no part of that step's
    /// own elapsed time).
    pub paused_s: f64,
    /// Estimated rest of the current step; None until it can be measured.
    pub step_left_s: Option<f64>,
}

/// The clock of the running job.
#[derive(Debug, Clone)]
pub struct JobClock {
    started: Instant,
    paused: Duration,
    paused_since: Option<Instant>,
    /// Paused time when the current step began.
    paused_before_step: Duration,
    step: usize,
    percent: u8,
    /// Running seconds and percent the current step is measured from.
    from: Option<(f64, u8)>,
}

impl JobClock {
    pub fn new(now: Instant) -> Self {
        Self {
            started: now,
            paused: Duration::ZERO,
            paused_since: None,
            paused_before_step: Duration::ZERO,
            step: 0,
            percent: 0,
            from: None,
        }
    }

    fn paused_at(&self, now: Instant) -> Duration {
        self.paused
            + self
                .paused_since
                .map_or(Duration::ZERO, |s| now.saturating_duration_since(s))
    }

    fn running_at(&self, now: Instant) -> f64 {
        now.saturating_duration_since(self.started)
            .saturating_sub(self.paused_at(now))
            .as_secs_f64()
    }

    /// Step `step` stands at `percent` percent of itself.
    pub fn report(&mut self, now: Instant, step: usize, percent: u8) {
        if step != self.step {
            self.paused_before_step = self.paused_at(now);
        }
        if step != self.step || percent < self.percent {
            self.step = step;
            self.from = None;
        } else if percent > self.percent && self.from.is_none() {
            self.from = Some((self.running_at(now), percent));
        }
        self.percent = percent;
    }

    pub fn pause(&mut self, now: Instant) {
        self.paused_since.get_or_insert(now);
    }

    pub fn resume(&mut self, now: Instant) {
        if let Some(s) = self.paused_since.take() {
            self.paused += now.saturating_duration_since(s);
        }
    }

    pub fn timing(&self, now: Instant) -> JobTiming {
        let running = self.running_at(now);
        let step_left_s = self.from.and_then(|(at, from)| {
            let gained = self.percent.saturating_sub(from);
            let measured = running - at;
            (gained >= MIN_GAIN && measured >= MIN_MEASURED_S && self.percent < 100)
                .then(|| f64::from(100 - self.percent) * measured / f64::from(gained))
        });
        JobTiming {
            elapsed_s: running,
            paused_s: self
                .paused_at(now)
                .saturating_sub(self.paused_before_step)
                .as_secs_f64(),
            step_left_s,
        }
    }
}

#[cfg(test)]
mod tests;
