//! The training script's progress events (`@train {json}` lines on its stdout, see
//! `scripts/train_model.py`) and the run's progress derived from them ([`TrainProgress`]:
//! percent of the training stage, epoch, ETA, every scalar metric per epoch in
//! [`TrainProgress::history`], the best epoch and the convergence stop, whose rule
//! [`convergence_run`] mirrors the script's `Convergence`, with its smoothing window and the
//! extensions while the smoothed validation value still rises ([`metric_rising`], [`ConvergePoint`]; the page's
//! Stop now / Continue notice is [`TrainProgress::extension`]) and the anneal before the stop
//! ([`Anneal`]: a lowered learning rate for a few epochs, then the stop). The rule and the best epoch
//! follow [`TrainProgress::rule_key`]: the selected metric averaged over the classes with at least
//! `MIN_CLASS_GT` validation boxes (`<id>_sup`, the script's [`Support`] event), the trainer's own
//! all-class value when no class has that many, mAP over all classes after a [`SelectFallback`].
//! Raw metric keys of the trainers (rfdetr, Ultralytics, transformers) map to stable ids
//! ([`canonical`], described by [`METRICS`]); unknown keys (`class/<name>/ap50`) are kept under
//! their raw name. Pure.
//!
//! The parts, their items re-exported here for the callers outside:
//! - `events`: the script's events ([`TrainEvent`]) and reading one from a line ([`parse_line`]);
//! - `metrics`: the metric ids, their names and formats, and the raw keys mapped onto them;
//! - `rule`: the best epoch and the convergence rule;
//! - `text`: the progress in words.
//!
//! This file has the progress itself ([`TrainProgress`]), the run's settings and the revision of its
//! history.

use super::recipe::SelectMetric;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

mod events;
mod metrics;
mod rule;
mod text;

pub use events::{
    Anneal, ConvergePoint, SelectFallback, Stop, Support, TAG, TrainEvent, parse_line,
};
pub use metrics::{
    MAX_HISTORY, MAX_METRIC_KEY, MAX_METRICS_PER_EPOCH, METRICS, MetricFormat, MetricInfo,
    canonical, metric,
};
use rule::Tracker;
pub use rule::{
    Best, ConvergenceRun, EpochPoint, MAX_EXTENSIONS, Rule, best_by, best_of, convergence_decision,
    convergence_run, halves, metric_rising, rule_values, rule_values_by,
};
pub use text::sci;

/// The classes a run's best epoch was picked over: its `support` event's classes when it
/// selected on them; None = every class (no class had enough validation boxes, the selection
/// fell back, or a run from before the rule).
pub fn selected_classes(p: Option<&TrainProgress>) -> Option<Vec<String>> {
    let p = p?;
    if p.select_fallback.is_some() {
        return None;
    }
    p.support
        .as_ref()
        .filter(|s| !s.fell_back && !s.classes.is_empty())
        .map(|s| s.classes.clone())
}

/// The page's notice while a run is in an extension ([`TrainProgress::extension`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct ExtensionNotice {
    /// "Early stop reached at epoch 15 (best epoch 5, mAP 0.835); validation still improving
    /// (mAP 0.790 -> 0.812). Continuing to epoch 25."
    pub text: String,
    /// The epoch a stop now keeps.
    pub keep_epoch: u32,
    /// The point's extension number (the page's Continue dismisses one point).
    pub extension: u32,
}

/// The settings a run trains with, set by the job when the trainer starts (the page's run
/// settings line; `GET /v1/train` `runs[].progress.settings`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunSettings {
    /// Learning rate (`--lr`); None = the trainer's own (YOLO: the optimizer picks).
    pub lr: Option<f32>,
    /// RF-DETR's backbone learning rate (`--lr-encoder`); None = none or the trainer's own.
    pub lr_encoder: Option<f32>,
    /// The schedule in effect (the family's default when none is set).
    pub lr_schedule: super::recipe::LrSchedule,
    /// The final learning rate factor in effect (the family's default when none is set).
    pub lr_min_factor: f32,
    /// What picks the exported epoch and drives the convergence rule (a record from before the
    /// setting: `map`).
    #[serde(default)]
    pub select_metric: SelectMetric,
    /// Epochs (a cap while early stopping is on).
    pub epochs: u32,
    /// Patience in effect (0 = off), after a small validation split doubled it.
    pub patience: u32,
    /// The recommended patience was doubled for a small validation split.
    pub patience_doubled: bool,
    /// The batch size asked for (the progress' `batch_size` is the one training).
    pub batch: u32,
    /// Data loader workers of this attempt.
    pub workers: Option<u32>,
    /// Loaders keeping workers alive at once (`training::worker_loaders`: 2 for RF-DETR and
    /// transformers, 3 for Ultralytics); None = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loaders: Option<u32>,
    /// The trainer's seed of a "Repeat with N seeds" run; None = the options' seed.
    pub seed: Option<u64>,
    /// The scene filter (`all`, `day`, `night`, `day+night`, ... `SceneFilter::as_str`).
    pub scene: Option<String>,
    /// The GPU's name.
    pub gpu: Option<String>,
    /// What its train / valid frames with ignore regions became (`training.ignore`). None in
    /// records from before the setting, whose runs left every such frame out (`drop-frame`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ignore: Option<super::dataset::IgnoreMode>,
    /// The share of empty training frames the plan kept (`training.negative_share`, 0..1). None
    /// = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub negative_share: Option<f32>,
    /// The most frames kept per static spot (`training.static_cap`); `Some(0)` = the cap was
    /// off. None = a record from before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub static_cap: Option<u32>,
}

impl RunSettings {
    /// [`Self::ignore`], earlier versions' `drop-frame` for a record without it.
    pub fn ignore_mode(&self) -> super::dataset::IgnoreMode {
        self.ignore.unwrap_or(super::dataset::IgnoreMode::DropFrame)
    }
}

/// What the run reports while the script trains.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct TrainProgress {
    pub device: Option<String>,
    pub epoch: u32,
    pub epochs: u32,
    pub batch: u32,
    pub batches: u32,
    pub loss: Option<f64>,
    pub val_loss: Option<f64>,
    pub map50: Option<f64>,
    /// Seconds since the first batch event.
    pub elapsed_s: f64,
    /// Estimated seconds left (None until one batch is done).
    pub eta_s: Option<f64>,
    /// `export` once the script exports.
    pub phase: Option<String>,
    /// Loss per finished epoch. Like `history`, kept out of the stored record
    /// ([`Self::without_history`]); a reader's copy is rebuilt from the history's `loss`.
    pub losses: Vec<f64>,
    /// Every metric per epoch, merged by epoch (an `eval` event fills its epoch's row), at most
    /// [`MAX_HISTORY`] points. Full in the running job's copy and in what readers get
    /// (`TrainingService::runs`, `service::load_records`); a stored run record holds none, its
    /// epochs are in `<run dir>/history.jsonl` (`crate::training::service::history`). A record
    /// of an older `runs.json` holds them here until the queue moves them to that file.
    pub history: Vec<EpochPoint>,
    /// The best epoch so far ([`best_of`]).
    pub best: Option<Best>,
    /// Why this attempt restarted ("out of GPU memory at batch 16, retrying with batch 8").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// The run's patience (0 = off), set from the recipe when it starts.
    pub patience: u32,
    /// The run's min_delta (the convergence rule's), set with `patience`.
    #[serde(skip_serializing_if = "is_zero")]
    pub min_delta: f64,
    /// The run's minimum epochs (the rule never stops before), set with `patience`.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub min_epochs: u32,
    /// The rule's smoothing window (mean of the last N values; 0 = 1), set with `patience`.
    #[serde(skip_serializing_if = "is_zero_u32")]
    pub smooth: u32,
    /// Epochs since the last improvement of the rule's metric ([`Self::select_metric`]; mAP 50-95,
    /// else mAP 50, by default), or since the last extension: the run reaches a stop point when
    /// this reaches `patience` (past the minimum epochs).
    pub since_best: u32,
    /// The last stop point the run went past because the validation still improved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub converge_point: Option<ConvergePoint>,
    /// The anneal the run is in (or ended with): a lowered learning rate until `until`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub anneal: Option<Anneal>,
    /// The page's Stop now / Continue notice while the run trains past `converge_point` or
    /// anneals.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extension: Option<ExtensionNotice>,
    /// Training ended early (converged or finished on request).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stopped: Option<Stop>,
    /// The current learning rate: the latest batch event's, else the latest epoch's `lr`.
    pub lr: Option<f64>,
    /// The epoch the convergence rule stops after when nothing improves from now on
    /// ([`Self::stop_epoch`]); None while early stopping is off and once the run stopped.
    pub stop_epoch: Option<u32>,
    /// The batch size training (the start event's; the job sets the attempt's beforehand).
    pub batch_size: Option<u32>,
    /// The input size training (the start event's).
    pub imgsz: Option<u32>,
    /// The run's settings (None for a run recorded before they were kept).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub settings: Option<RunSettings>,
    /// The selected metric's source failed: the run went on by mAP.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub select_fallback: Option<SelectFallback>,
    /// The classes the run's class averages are taken over (the script's `support` event; None
    /// before the first validation and in records from before it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support: Option<Support>,
    /// Changes with every change of [`Self::history`] (never saved, equal in every comparison):
    /// the history file's writer skips a report whose history it has seen.
    #[serde(skip)]
    pub history_rev: HistoryRev,
}

/// A process-wide unique stamp of a [`TrainProgress::history`] state: two progresses with the
/// same non-zero stamp hold the same history (a clone keeps it). 0 = never changed. Compares
/// equal to any other, so it never makes two progresses differ.
#[derive(Debug, Clone, Copy, Default)]
pub struct HistoryRev(pub u64);

impl PartialEq for HistoryRev {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl HistoryRev {
    fn next() -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self(NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
    }
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl TrainProgress {
    /// A copy without the per-epoch lists ([`Self::history`], [`Self::losses`]), which a run
    /// keeps in its history file (`crate::training::service::history`): what the run record
    /// holds and `runs.json` saves. Every other field is copied (an added field fails to compile
    /// here until it is listed).
    pub fn without_history(&self) -> Self {
        let Self {
            device,
            epoch,
            epochs,
            batch,
            batches,
            loss,
            val_loss,
            map50,
            elapsed_s,
            eta_s,
            phase,
            losses: _,
            history: _,
            best,
            note,
            patience,
            min_delta,
            min_epochs,
            smooth,
            since_best,
            converge_point,
            anneal,
            extension,
            stopped,
            lr,
            stop_epoch,
            batch_size,
            imgsz,
            settings,
            select_fallback,
            support,
            history_rev: _,
        } = self;
        Self {
            device: device.clone(),
            epoch: *epoch,
            epochs: *epochs,
            batch: *batch,
            batches: *batches,
            loss: *loss,
            val_loss: *val_loss,
            map50: *map50,
            elapsed_s: *elapsed_s,
            eta_s: *eta_s,
            phase: phase.clone(),
            losses: Vec::new(),
            history: Vec::new(),
            best: best.clone(),
            note: note.clone(),
            patience: *patience,
            min_delta: *min_delta,
            min_epochs: *min_epochs,
            smooth: *smooth,
            since_best: *since_best,
            converge_point: converge_point.clone(),
            anneal: anneal.clone(),
            extension: extension.clone(),
            stopped: stopped.clone(),
            lr: *lr,
            stop_epoch: *stop_epoch,
            batch_size: *batch_size,
            imgsz: *imgsz,
            settings: settings.clone(),
            select_fallback: select_fallback.clone(),
            support: support.clone(),
            history_rev: HistoryRev::default(),
        }
    }

    /// Recompute [`Self::best`] and [`Self::since_best`] from [`Self::history`], as the events
    /// set them: for a stored record whose progress was saved before its last epochs (an
    /// interrupted run; its history file is current).
    pub fn recompute_best(&mut self) {
        if self.history.is_empty() {
            return;
        }
        self.best = best_by(self.rule_history(), self.rule_key());
        self.since_best = self.since_improvement();
    }

    /// Fold `ev` in; `elapsed_s` is the wall time since training started.
    pub fn apply(&mut self, ev: &TrainEvent, elapsed_s: f64) {
        self.elapsed_s = elapsed_s;
        match ev {
            TrainEvent::Start {
                device,
                epochs,
                imgsz,
                batch,
                ..
            } => {
                self.device = Some(device.clone());
                self.epochs = *epochs;
                if imgsz.is_some() {
                    self.imgsz = *imgsz;
                }
                if batch.is_some() {
                    self.batch_size = *batch;
                }
            }
            TrainEvent::Batch {
                epoch,
                epochs,
                batch,
                batches,
                lr,
            } => {
                self.epoch = *epoch;
                self.epochs = *epochs;
                self.batch = *batch;
                self.batches = *batches;
                if let Some(lr) = lr.filter(|v| v.is_finite()) {
                    self.lr = Some(lr);
                }
            }
            TrainEvent::Epoch {
                epoch,
                epochs,
                loss,
                map50,
                map,
                elapsed_s: at,
                metrics,
            } => {
                self.epoch = *epoch;
                self.epochs = *epochs;
                self.batch = self.batches;
                if let Some(l) = loss {
                    self.loss = Some(*l);
                    self.losses.push(*l);
                }
                if map50.is_some() {
                    self.map50 = *map50;
                }
                let named = [("loss", *loss), ("map50", *map50), ("map", *map)];
                self.merge(*epoch, at.unwrap_or(elapsed_s), metrics, &named);
                if let Some(&lr) = self
                    .history
                    .iter()
                    .find(|p| p.epoch == *epoch)
                    .and_then(|p| p.metrics.get("lr"))
                {
                    self.lr = Some(lr);
                }
            }
            TrainEvent::Eval {
                epoch,
                val_loss,
                metrics,
            } => {
                if val_loss.is_some() {
                    self.val_loss = *val_loss;
                }
                let e = if *epoch == 0 { self.epoch } else { *epoch };
                self.merge(e, elapsed_s, metrics, &[("val_loss", *val_loss)]);
            }
            TrainEvent::Phase { phase, .. } => self.phase = Some(phase.clone()),
            TrainEvent::Stop {
                reason,
                epoch,
                best_epoch,
                ..
            } => {
                self.stopped = Some(Stop {
                    reason: reason.clone(),
                    epoch: *epoch,
                    best_epoch: *best_epoch,
                });
            }
            TrainEvent::ConvergePoint(p) => {
                self.converge_point = Some(p.clone());
                self.since_best = self.since_improvement();
            }
            TrainEvent::Anneal(a) => self.anneal = Some(a.clone()),
            TrainEvent::SelectFallback(f) => {
                self.select_fallback = Some(f.clone());
                self.best = best_by(self.rule_history(), self.rule_key());
                self.since_best = self.since_improvement();
            }
            TrainEvent::Support(s) => {
                self.support = Some(s.clone());
                self.best = best_by(self.rule_history(), self.rule_key());
                self.since_best = self.since_improvement();
            }
            TrainEvent::SelfCheck { .. } | TrainEvent::Done { .. } => {}
        }
        self.extension = self.extension_notice();
        let early_stop = self.patience > 0 && (self.epochs == 0 || self.patience < self.epochs);
        self.stop_epoch = (early_stop && self.stopped.is_none()).then(|| self.stop_epoch());
        let f = self.fraction();
        self.eta_s = (f > 0.0 && f < 1.0).then(|| elapsed_s * (1.0 - f) / f);
        if self.phase.is_some() {
            self.eta_s = None;
        }
    }

    /// Fold one event's metrics into `epoch`'s row of the history (created when new): raw keys
    /// under their [`canonical`] id (the first key of an id wins), the event's named fields
    /// (`loss`, `map50`, `map`, `val_loss`) over them.
    fn merge(
        &mut self,
        epoch: u32,
        elapsed_s: f64,
        raw: &BTreeMap<String, f64>,
        named: &[(&str, Option<f64>)],
    ) {
        if epoch == 0 {
            return;
        }
        let mut known: BTreeMap<String, f64> = BTreeMap::new();
        let mut other: Vec<(String, f64)> = Vec::new();
        for (k, &v) in raw {
            if !v.is_finite() || k.is_empty() || k.chars().count() > MAX_METRIC_KEY {
                continue;
            }
            match canonical(k) {
                // A key that is the id itself (the script's explicit `lr` beside Ultralytics'
                // `lr/pg0`, its bias group on older versions) wins over the trainer's raw keys.
                Some(id) if id == k => {
                    known.insert(id.to_string(), v);
                }
                Some(id) => {
                    known.entry(id.to_string()).or_insert(v);
                }
                None => other.push((k.clone(), v)),
            }
        }
        // The event's own fields are the script's choice among the trainer's keys: they win.
        for (id, v) in named {
            if let Some(v) = v.filter(|v| v.is_finite()) {
                known.insert((*id).to_string(), v);
            }
        }
        if known.is_empty() && other.is_empty() {
            return;
        }
        let at = match self.history.iter().position(|p| p.epoch >= epoch) {
            Some(i) if self.history.get(i).is_some_and(|p| p.epoch == epoch) => i,
            Some(i) => {
                self.history.insert(i, EpochPoint::default());
                i
            }
            None => {
                self.history.push(EpochPoint::default());
                self.history.len() - 1
            }
        };
        let newest = at + 1 == self.history.len();
        self.history_rev = HistoryRev::next();
        let Some(p) = self.history.get_mut(at) else {
            return;
        };
        p.epoch = epoch;
        p.elapsed_s = p.elapsed_s.max(elapsed_s);
        for (k, v) in known.into_iter().chain(other) {
            if p.metrics.len() < MAX_METRICS_PER_EPOCH || p.metrics.contains_key(&k) {
                p.metrics.insert(k, v);
            }
        }
        // The newest epoch's values are the run's current ones.
        if newest {
            if let Some(&v) = p.metrics.get("map50") {
                self.map50 = Some(v);
            }
            if let Some(&v) = p.metrics.get("val_loss") {
                self.val_loss = Some(v);
            }
        }
        while self.history.len() > MAX_HISTORY {
            self.history.remove(0);
        }
        self.best = best_by(self.rule_history(), self.rule_key());
        self.since_best = self.since_improvement();
    }

    /// The metric the run selects by: its setting, `map` from a [`SelectFallback`] on (and for a
    /// record from before the setting).
    pub fn select_metric(&self) -> SelectMetric {
        match &self.settings {
            Some(s) if self.select_fallback.is_none() => s.select_metric,
            _ => SelectMetric::Map,
        }
    }

    /// The metric id the best epoch and the rule follow, as the script's `Selection.key`: after a
    /// [`SelectFallback`] `map` (mAP over all classes, else mAP 50); while [`Self::support`] found
    /// classes with enough validation boxes its `key` (`f2_sup`: the average over them; `iou` has
    /// no such twin); else the selected metric's id (its all-class value).
    pub fn rule_key(&self) -> &str {
        let id = self.select_metric().id();
        if self.select_fallback.is_some() {
            return id;
        }
        match &self.support {
            Some(s)
                if !s.fell_back
                    && s.key.strip_suffix("_sup") == Some(id)
                    && metric(&s.key).is_some() =>
            {
                &s.key
            }
            _ => id,
        }
    }

    /// The history the best epoch and the rule see: all of it, or from a [`SelectFallback`] on
    /// (the script forgets the earlier values there).
    fn rule_history(&self) -> &[EpochPoint] {
        let from = self.select_fallback.as_ref().map_or(0, |f| f.epoch);
        let at = self.history.partition_point(|p| p.epoch < from);
        self.history.get(at..).unwrap_or_default()
    }

    /// The rule's state over the history ([`rule_values`] of the selected metric).
    fn rule_state(&self) -> Tracker {
        let mut t = Tracker::new(self.min_delta, self.smooth);
        for (epoch, v) in rule_values_by(self.rule_history(), self.rule_key()) {
            t.update(epoch, v);
        }
        t
    }

    /// Epochs since the rule's last improvement over the history, or since the last extension
    /// ([`Self::converge_point`]); 0 without a value.
    fn since_improvement(&self) -> u32 {
        let t = self.rule_state();
        if t.best.is_none() {
            return 0;
        }
        let restart = self.converge_point.as_ref().map_or(0, |p| p.epoch);
        t.last.saturating_sub(t.best_epoch.max(restart))
    }

    /// The epoch the rule stops after when nothing improves from now on:
    /// `max(min_epochs, last improvement + patience)`, at most the run's epochs.
    pub fn stop_epoch(&self) -> u32 {
        if let Some(a) = &self.anneal {
            return a.until;
        }
        let last = self.history.last().map_or(self.epoch, |p| p.epoch);
        let improved = last.saturating_sub(self.since_best);
        let n = self.min_epochs.max(improved.saturating_add(self.patience));
        if self.epochs > 0 {
            n.min(self.epochs)
        } else {
            n
        }
    }

    /// Seconds of training left, least to most: the run stopping at [`Self::stop_epoch`] (nothing
    /// improves from now on) and the run reaching the epoch cap. `paused_s` of the elapsed time
    /// did no work, so it is the training stage's pauses only. None before the first batch and once the epochs are over.
    pub fn time_left(&self, paused_s: f64) -> Option<(f64, f64)> {
        let f = self.fraction();
        if self.phase.is_some() || f <= 0.0 || f >= 1.0 {
            return None;
        }
        let epochs = f64::from(self.epochs);
        let done = f * epochs;
        let per_epoch = (self.elapsed_s - paused_s).max(0.0) / done;
        let cap = (epochs - done) * per_epoch;
        let stop = self
            .stop_epoch
            .map_or(cap, |e| (f64::from(e) - done).max(0.0) * per_epoch);
        Some((stop.min(cap), cap))
    }

    /// Share of the training done, 0..1: finished epochs plus the share of the current one.
    pub fn fraction(&self) -> f64 {
        if self.stopped.is_some() {
            return 1.0;
        }
        if self.epochs == 0 {
            return 0.0;
        }
        let in_epoch = if self.batches > 0 {
            f64::from(self.batch.min(self.batches)) / f64::from(self.batches)
        } else {
            0.0
        };
        let done = f64::from(self.epoch.saturating_sub(1)) + in_epoch;
        (done / f64::from(self.epochs)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
pub(crate) mod test_python;

#[cfg(test)]
mod tests;
