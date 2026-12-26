//! The saved results seen through the config now.
//!
//! `benchmark.json` records each model's threshold advice at the confidence threshold the run
//! was configured with ([`ThresholdAdvice::configured`]) and the device the config resolved to
//! then ([`ModelResult::configured`]). After "Apply threshold" or a device change those are
//! history: the Benchmark page, `/v1/benchmark` and the exported reports compare the best
//! threshold with the one configured *now*. [`rebase`] fills [`ThresholdAdvice::now`] (and each
//! group's `now`) at the model's current effective threshold, rewrites the threshold part of
//! the recommendation text, and sets [`ModelResult::configured`] to the device the config
//! resolves to now. Nothing rebased is saved.
//!
//! The counts at the new threshold are exact: from the stored predictions
//! ([`super::search::points_at`], checked against the run's own counts at its threshold, so
//! predictions of another run are never mixed in), else from a point the results store at
//! exactly that threshold (0.05 grid, picks), else left unknown ([`NowSource::None`]).

use super::report::{BenchmarkResults, ImageSetInfo, ModelResult};
use super::search::{StoredPreds, points_at};
use super::threshold::{NowSource, NowThreshold, ThresholdAdvice};
use crate::config::{Config, ModelConfig};
use crate::registry::normalize_name;
use std::collections::{BTreeMap, HashMap};

/// What the config says about a model now.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelNow {
    /// Confidence threshold of a device without a profile (the model's own, else the global
    /// one).
    pub threshold: f32,
    /// What the loaded model runs with, when known (differs while a restart is pending).
    pub running: Option<f32>,
    /// Canonical spec of the device the config resolves to ([`super::configured_device`]).
    pub device: Option<String>,
    /// The model's confidence profiles ([`ModelConfig::device_thresholds`]): an advice is
    /// compared with the profile of its own device ([`ModelNow::threshold_for`]).
    pub device_thresholds: BTreeMap<String, f32>,
    /// The fingerprint of its serving settings now ([`super::variant::served_fingerprint`]):
    /// an As served result with another one is stale ([`ModelResult::stale_rules`]).
    pub served: Option<String>,
}

impl ModelNow {
    /// No profiles: every device uses `threshold`.
    pub fn new(threshold: f32, running: Option<f32>, device: Option<String>) -> Self {
        Self {
            threshold,
            running,
            device,
            device_thresholds: BTreeMap::new(),
            served: None,
        }
    }

    /// With the confidence profiles `map` ([`ModelConfig::device_thresholds`]).
    #[must_use]
    pub fn with_profiles(mut self, map: BTreeMap<String, f32>) -> Self {
        self.device_thresholds = map;
        self
    }

    /// The threshold the config gives the model on `device` (a spec): its profile for that
    /// device ([`crate::config::lookup_device_threshold`]), else [`ModelNow::threshold`].
    pub fn threshold_for(&self, device: &str) -> f32 {
        crate::config::lookup_device_threshold(&self.device_thresholds, device)
            .unwrap_or(self.threshold)
    }
}

/// Normalized model name -> [`ModelNow`] of every configured model. `device` resolves a model's
/// configured device (usually [`super::configured_device`] with the model's [`crate::backend::Selection`]);
/// `running` gives the threshold a loaded model runs with.
pub fn from_config(
    cfg: &Config,
    device: &dyn Fn(&ModelConfig) -> Option<String>,
    running: &dyn Fn(&str) -> Option<f32>,
) -> HashMap<String, ModelNow> {
    cfg.models
        .iter()
        .map(|m| {
            let name = m.effective_name();
            (
                m.key(),
                ModelNow {
                    threshold: m.confidence_threshold.unwrap_or(cfg.confidence_threshold),
                    running: running(&name),
                    device: device(m),
                    device_thresholds: m.device_thresholds.clone(),
                    served: Some(super::variant::served_fingerprint(cfg, m)),
                },
            )
        })
        .collect()
}

/// Rebase every model of `results` that the config has (see the module docs); an As served
/// result (`<model>+served`) is rebased on its model and marked [`ModelResult::stale_rules`]
/// when the model's serving settings changed since its run.
pub fn rebase(
    results: &mut BenchmarkResults,
    preds: Option<&StoredPreds>,
    now: &HashMap<String, ModelNow>,
) {
    let BenchmarkResults {
        models, image_sets, ..
    } = results;
    for m in models {
        let served = super::variant::is_served(&m.model);
        let key = normalize_name(super::variant::base_name(&m.model));
        if let Some(n) = now.get(&key) {
            if served {
                m.stale_rules = Some(
                    m.served.as_ref().map(|s| &s.fingerprint) != n.served.as_ref()
                        || m.served.is_none(),
                );
            }
            rebase_model(m, image_sets, preds, n);
        }
    }
}

/// Rebase one model: `sets` (the results' image sets, with ground truth) and `preds` give the
/// exact counts at a threshold the run did not use.
pub fn rebase_model(
    m: &mut ModelResult,
    sets: &[ImageSetInfo],
    preds: Option<&StoredPreds>,
    n: &ModelNow,
) {
    if let Some(d) = &n.device {
        m.configured = Some(d.clone());
    }
    if let Some(a) = m.threshold.as_mut() {
        m.recommendation = rebase_advice(a, &m.model, &m.recommendation, sets, preds, n);
    }
}

/// Fill [`ThresholdAdvice::now`] of `model`'s advice for `n`, at the threshold the config gives
/// the advice's device ([`ModelNow::threshold_for`] of [`ThresholdAdvice::device`]: its
/// confidence profile, else the model's / global threshold), since the curves are that
/// device's; returns `recommendation` with the advice's summary rewritten where it ends with one
/// (results of versions before 0.3.1).
pub fn rebase_advice(
    a: &mut ThresholdAdvice,
    model: &str,
    recommendation: &str,
    sets: &[ImageSetInfo],
    preds: Option<&StoredPreds>,
    n: &ModelNow,
) -> String {
    let old = a.summary();
    let t = n.threshold_for(&a.device);
    let running = n.running.filter(|r| (r - t).abs() > 1e-6);
    a.now = None;
    if (t - a.configured.threshold).abs() < 1e-6 {
        a.now = Some(NowThreshold {
            threshold: t,
            running,
            point: Some(a.configured),
            source: NowSource::Run,
        });
        for g in a
            .by_dataset
            .iter_mut()
            .chain(&mut a.by_tag)
            .chain(&mut a.per_class)
        {
            g.now = Some(g.configured);
        }
    } else {
        let exact = preds
            .and_then(|p| p.runs_of(model).into_iter().find(|r| r.device == a.device))
            .and_then(|r| points_at(sets, r, t))
            .filter(|p| {
                p.at_run.counts == a.configured.counts
                    && (p.at_run.threshold - a.configured.threshold).abs() < 1e-6
            });
        let (point, source) = match &exact {
            Some(p) => (Some(p.overall), NowSource::Preds),
            None => match a.known_point_at(t) {
                Some(p) => (Some(p), NowSource::Curve),
                None => (None, NowSource::None),
            },
        };
        for (groups, found) in [
            (&mut a.by_dataset, exact.as_ref().map(|p| &p.by_dataset)),
            (&mut a.by_tag, exact.as_ref().map(|p| &p.by_tag)),
            (&mut a.per_class, exact.as_ref().map(|p| &p.per_class)),
        ] {
            for g in groups {
                g.now = found.and_then(|f| f.get(&g.key)).copied();
            }
        }
        a.now = Some(NowThreshold {
            threshold: t,
            running,
            point,
            source,
        });
    }
    match (old, a.summary()) {
        (Some(old), Some(new)) => match recommendation.strip_suffix(&old) {
            Some(head) => format!("{head}{new}"),
            None => recommendation.to_string(),
        },
        _ => recommendation.to_string(),
    }
}

#[cfg(test)]
pub(crate) mod tests;

#[cfg(test)]
mod served_tests;
