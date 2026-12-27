//! A model's threshold advice ([`advise`], [`ThresholdAdvice`]): the best threshold of its
//! recommended device's curves ([`ThresholdSweep`]) overall and per group, beside the threshold
//! configured now, what of it may be written into the config, and its words and table rows. Stored
//! in `benchmark.json`: the order of the fields is the order in the file.

use super::super::metrics::ThresholdPoint;
use super::super::report::DeviceResult;
use super::super::roc::FrameRoc;
use super::{Curve, NOT_ON_LABELS, Objective, Pick};
use serde::{Deserialize, Serialize};

/// The objectives a run computes exact picks for: `objective` and [`Objective::STANDARD`].
pub fn objectives(objective: Objective) -> Vec<Objective> {
    let mut v = vec![objective];
    for o in Objective::STANDARD {
        if !v.contains(&o) {
            v.push(o);
        }
    }
    v
}

/// Threshold curves of one device run (in its [`super::super::AccuracyReport`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdSweep {
    /// The run's configured confidence threshold.
    pub configured: f32,
    pub overall: Curve,
    #[serde(default)]
    pub by_dataset: Vec<Curve>,
    /// Day / night / small-objects tags and `size:small` (objects under 32x32 px).
    #[serde(default)]
    pub by_tag: Vec<Curve>,
    #[serde(default)]
    pub per_class: Vec<Curve>,
    /// Frame-level ROC of the overall images, with its thinned curve.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
}

/// Tags that get their own curve (when present).
pub const SWEEP_TAGS: [&str; 5] = ["day", "night", "ir", "hard-negative", "small-objects"];
/// Key of the small-object curve.
pub const SMALL_KEY: &str = "size:small";

/// The best threshold of one group.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GroupPick {
    pub key: String,
    pub images: usize,
    pub gt: usize,
    #[serde(default)]
    pub relative: bool,
    pub configured: ThresholdPoint,
    pub best: Option<Pick>,
    /// Frame ROC AUC of the group.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc_auc: Option<f64>,
    /// At the threshold in the config now ([`ThresholdAdvice::now`]); filled when results are
    /// served or exported ([`super::super::current`]), never stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<ThresholdPoint>,
}

impl GroupPick {
    fn of(c: &Curve, objective: Objective) -> Self {
        Self {
            key: c.key.clone(),
            images: c.images,
            gt: c.gt,
            relative: c.relative,
            configured: c.configured,
            best: c.best(objective),
            roc_auc: c.roc_auc,
            now: None,
        }
    }
}

/// The best threshold on one device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DevicePick {
    pub device: String,
    pub best: Option<Pick>,
}

/// A model's threshold advice (on [`super::super::ModelResult`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThresholdAdvice {
    /// Objective of [`ThresholdAdvice::best`].
    pub objective: String,
    /// Device whose curves were used (the recommended one when it has them).
    pub device: String,
    /// Scored against pseudo ground truth.
    #[serde(default)]
    pub relative: bool,
    /// The configured threshold of the run, and its overall counts.
    pub configured: ThresholdPoint,
    pub best: Option<Pick>,
    /// The best threshold for each of [`Objective::STANDARD`] (comparison).
    #[serde(default)]
    pub alternatives: Vec<Pick>,
    /// Overall curve on [`ThresholdAdvice::device`] at [`SWEEP_THRESHOLDS`] (tables, chart).
    pub curve: Vec<ThresholdPoint>,
    /// The exact overall curve, thinned (chart).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exact: Vec<ThresholdPoint>,
    #[serde(default)]
    pub by_dataset: Vec<GroupPick>,
    #[serde(default)]
    pub by_tag: Vec<GroupPick>,
    #[serde(default)]
    pub per_class: Vec<GroupPick>,
    /// Best threshold per device that ran.
    #[serde(default)]
    pub by_device: Vec<DevicePick>,
    /// Frame-level ROC on [`ThresholdAdvice::device`] (AUCs and the curve).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roc: Option<FrameRoc>,
    /// The threshold in the config now and the counts there; filled when results are served or
    /// exported ([`super::super::current`]), never stored. [`ThresholdAdvice::configured`] stays
    /// the threshold of the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub now: Option<NowThreshold>,
}

/// How [`NowThreshold::point`] was evaluated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum NowSource {
    /// The run's own configured threshold (unchanged since the run).
    Run,
    /// The stored predictions (`benchmark-preds.json`): exact at any threshold.
    Preds,
    /// A point the results store at exactly this threshold (0.05 grid, best, alternatives).
    Curve,
    /// Not evaluated (no stored predictions; P/R unknown).
    None,
}

/// A model's threshold advice at the confidence threshold in the config now.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NowThreshold {
    /// Effective confidence threshold in the config (the model's own, else the global one).
    pub threshold: f32,
    /// What the loaded model runs with, when that differs (a restart is pending).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub running: Option<f32>,
    /// Overall counts at [`NowThreshold::threshold`]; None when they could not be evaluated
    /// exactly.
    pub point: Option<ThresholdPoint>,
    pub source: NowSource,
}

#[cfg(test)]
fn pct(v: Option<f64>) -> String {
    v.map_or("-".into(), |v| format!("{:.1}%", v * 100.0))
}

/// "P 82.1% R 74.0% F1 78.0%" (tests).
#[cfg(test)]
fn prf(p: &ThresholdPoint) -> String {
    format!(
        "P {} R {} F1 {}",
        pct(p.precision),
        pct(p.recall),
        pct(p.f1)
    )
}

/// "frame TPR 91.0% FPR 6.2%" (empty without frame rates), one sample per frame
/// ([`ThresholdPoint::alert_rates`]; tests).
#[cfg(test)]
pub(crate) fn frame_rates(p: &ThresholdPoint) -> String {
    p.alert_rates().map_or(String::new(), |f| {
        format!("frame TPR {} FPR {}", pct(f.tpr), pct(f.fpr))
    })
}

/// [`prf`] followed by [`frame_rates`] when there are frame rates (tests).
#[cfg(test)]
fn prf_frame(p: &ThresholdPoint) -> String {
    match frame_rates(p) {
        f if f.is_empty() => prf(p),
        f => format!("{}, {f}", prf(p)),
    }
}

impl ThresholdAdvice {
    /// The objective, parsed.
    pub fn objective(&self) -> Objective {
        self.objective.parse().unwrap_or_default()
    }

    /// The threshold configured now: [`ThresholdAdvice::now`] when filled, else the run's.
    pub fn now_threshold(&self) -> f32 {
        self.now
            .as_ref()
            .map_or(self.configured.threshold, |n| n.threshold)
    }

    /// The overall counts at [`ThresholdAdvice::now_threshold`] (None: not evaluated).
    pub fn now_point(&self) -> Option<&ThresholdPoint> {
        match &self.now {
            Some(n) => n.point.as_ref(),
            None => Some(&self.configured),
        }
    }

    /// A group's counts at [`ThresholdAdvice::now_threshold`] (None: not evaluated).
    pub fn group_now<'a>(&self, g: &'a GroupPick) -> Option<&'a ThresholdPoint> {
        match &self.now {
            Some(_) => g.now.as_ref(),
            None => Some(&g.configured),
        }
    }

    /// A stored overall point at exactly `t` (the run's configured threshold, the best and the
    /// alternative picks, the 0.05 grid); exact, as every stored point is.
    pub fn known_point_at(&self, t: f32) -> Option<ThresholdPoint> {
        let near = |p: &ThresholdPoint| (p.threshold - t).abs() < 1e-6;
        std::iter::once(&self.configured)
            .chain(self.best.iter().map(|b| &b.point))
            .chain(self.alternatives.iter().map(|b| &b.point))
            .chain(&self.curve)
            .find(|p| near(p))
            .map(|p| ThresholdPoint { threshold: t, ..*p })
    }

    /// The curve's best in a sentence, as versions before 0.3.1 wrote it at the end of a
    /// recommendation (`ModelResult::recommendation_text` leaves it out): "P/R at the best confidence
    /// threshold 0.35 (F1): P 82.1% R 74.0% F1 78.0% vs P .. at the configured 0.50", compared with
    /// the threshold configured now ([`ThresholdAdvice::now`]) when filled (tests).
    #[cfg(test)]
    pub fn summary(&self) -> Option<String> {
        let b = self.best.as_ref()?;
        let mut s = format!(
            "P/R at the best confidence threshold {:.2} ({}): {}",
            b.threshold,
            self.objective().describe(),
            prf_frame(&b.point)
        );
        let now = self.now_threshold();
        let running = self
            .now
            .as_ref()
            .and_then(|n| n.running)
            .filter(|r| (r - now).abs() > 1e-6);
        if (b.threshold - now).abs() > 1e-6 {
            match self.now_point() {
                Some(p) => s.push_str(&format!(" vs {} at the configured {now:.2}", prf_frame(p))),
                None => s.push_str(&format!(" (configured {now:.2}, not evaluated)")),
            }
        } else {
            s.push_str(" (the configured threshold)");
        }
        if let Some(r) = running {
            s.push_str(&format!(" (running {r:.2} until a restart)"));
        }
        if let Some(n) = &b.note {
            s.push_str(&format!(" ({n})"));
        }
        Some(s)
    }

    /// The threshold to write into the config: the best one, when the objective was met, it
    /// finds objects and it was fitted on real labels (an unreachable precision target, a
    /// model that finds nothing or a pick on pseudo ground truth changes nothing).
    pub fn apply_value(&self) -> Option<f32> {
        if self.relative {
            return None;
        }
        applicable(self.best.as_ref())
    }

    /// Why the best threshold is not applied when it was fitted on pseudo ground truth
    /// ([`NOT_ON_LABELS`]); None otherwise.
    pub fn not_on_labels(&self) -> Option<&'static str> {
        (self.relative || self.best.as_ref().is_some_and(|b| b.relative)).then_some(NOT_ON_LABELS)
    }

    /// The threshold to write into `device`'s confidence profile
    /// ([`crate::config::ModelConfig::device_thresholds`]): that device's best
    /// ([`ThresholdAdvice::by_device`]) under the rule of [`ThresholdAdvice::apply_value`].
    /// `device` matches a row exactly, else as the same device ([`crate::config::same_device`]). None when the device did not run or its pick does not
    /// apply.
    pub fn apply_value_on(&self, device: &str) -> Option<f32> {
        let pick = self
            .by_device
            .iter()
            .find(|p| p.device == device)
            .or_else(|| {
                self.by_device
                    .iter()
                    .find(|p| crate::config::same_device(&p.device, device))
            })?;
        applicable(pick.best.as_ref())
    }
}

/// A pick's threshold when it may be written into the config: the objective was met, the
/// model finds objects there and the pick was fitted on real labels (not [`Pick::relative`]).
fn applicable(pick: Option<&Pick>) -> Option<f32> {
    pick.filter(|b| b.met && !b.relative && b.point.counts.tp > 0)
        .map(|b| b.threshold)
}

/// The sweep of a device row, when it ran and was scored.
fn sweep_of(d: &DeviceResult) -> Option<&ThresholdSweep> {
    d.run
        .as_ref()
        .filter(|_| d.ok())
        .and_then(|r| r.accuracy.as_ref())
        .and_then(|a| a.sweep.as_ref())
}

/// The threshold advice of a model from its device rows: curves of `recommended` when it has
/// them, else of the CPU reference device, else of the first scored device.
pub fn advise(
    devices: &[DeviceResult],
    recommended: Option<&str>,
    objective: Objective,
) -> Option<ThresholdAdvice> {
    let reference = super::super::REFERENCE_DEVICES.map(|d| d.to_string());
    let chosen = recommended
        .and_then(|r| {
            devices
                .iter()
                .find(|d| d.device == r && sweep_of(d).is_some())
        })
        .or_else(|| {
            reference.iter().find_map(|r| {
                devices
                    .iter()
                    .find(|d| d.device == *r && sweep_of(d).is_some())
            })
        })
        .or_else(|| devices.iter().find(|d| sweep_of(d).is_some()))?;
    let sweep = sweep_of(chosen)?;
    let groups = |cs: &[Curve]| -> Vec<GroupPick> {
        cs.iter().map(|c| GroupPick::of(c, objective)).collect()
    };
    Some(ThresholdAdvice {
        objective: objective.to_string(),
        device: chosen.device.clone(),
        relative: sweep.overall.relative,
        configured: sweep.overall.configured,
        best: sweep.overall.best(objective),
        alternatives: Objective::STANDARD
            .iter()
            .filter_map(|o| sweep.overall.best(*o))
            .collect(),
        curve: sweep.overall.points.clone(),
        exact: sweep.overall.exact.clone(),
        by_dataset: groups(&sweep.by_dataset),
        by_tag: groups(&sweep.by_tag),
        per_class: groups(&sweep.per_class),
        by_device: devices
            .iter()
            .filter_map(|d| {
                let s = sweep_of(d)?;
                Some(DevicePick {
                    device: d.device.clone(),
                    best: s.overall.best(objective),
                })
            })
            .collect(),
        roc: sweep.roc.clone(),
        now: None,
    })
}

/// Rows of the compact threshold table: 0.20 .. 0.80, plus the configured and best thresholds
/// when outside that range or off the grid.
pub fn table_points(curve: &[ThresholdPoint], extra: &[ThresholdPoint]) -> Vec<ThresholdPoint> {
    let mut v: Vec<ThresholdPoint> = curve
        .iter()
        .filter(|p| p.threshold >= 0.2 - 1e-6 && p.threshold <= 0.8 + 1e-6)
        .copied()
        .collect();
    for e in extra {
        if !v.iter().any(|p| (p.threshold - e.threshold).abs() < 1e-6) {
            v.push(*e);
        }
    }
    v.sort_by(|a, b| a.threshold.total_cmp(&b.threshold));
    v
}

/// Advice whose best threshold is `t` (tests of the apply paths).
#[cfg(test)]
pub(crate) fn test_advice(t: f32) -> ThresholdAdvice {
    use super::super::metrics::Counts;
    let p = |t: f32| {
        ThresholdPoint::new(
            t,
            Counts {
                tp: 3,
                fp: 1,
                fn_: 1,
            },
            2,
        )
    };
    ThresholdAdvice {
        objective: "f1".into(),
        device: "openvino:cpu".into(),
        relative: false,
        configured: p(0.5),
        best: Some(Pick {
            objective: "f1".into(),
            threshold: t,
            point: p(t),
            met: true,
            note: None,
            exact_threshold: Some(t),
            exact_score: p(t).f1,
            plateau: Some([t, t]),
            relative: false,
        }),
        alternatives: vec![],
        curve: super::super::metrics::SWEEP_THRESHOLDS
            .iter()
            .map(|&t| p(t))
            .collect(),
        exact: vec![],
        by_dataset: vec![],
        by_tag: vec![],
        per_class: vec![],
        by_device: vec![],
        roc: None,
        now: None,
    }
}
