//! Device recommendation: rank a model's device results (accuracy tie, then speed), pick the
//! recommended device, and build the measured `auto` device orders from stored results.
//! Pure functions over `DeviceResult`; nothing here reads or writes `benchmark.json`.

use super::*;

/// Measured `auto` orders of `models` (keyed by `config.data_path(&m.path)`, what the registry
/// plans with) from `results` on `hw`; see [`BenchmarkResults::auto_order`]. Models are matched
/// by name, like `--apply`.
pub fn auto_orders<'a>(
    results: Option<&BenchmarkResults>,
    config: &Config,
    models: impl IntoIterator<Item = &'a ModelConfig>,
    hw: &HardwareInfo,
) -> HashMap<PathBuf, Vec<Device>> {
    let Some(results) = results else {
        return HashMap::new();
    };
    models
        .into_iter()
        .filter_map(|m| {
            let order = results.auto_order(&m.effective_name(), hw)?;
            Some((config.data_path(&m.path), order))
        })
        .collect()
}

/// AP50 accuracy scores (0..1) this close to a model's best count as equally accurate when
/// picking its device. Each metric has its own tie on its own scale
/// ([`AccuracyMetric::tie`]); this is the AP50 one.
pub const ACCURACY_TIE: f64 = 0.015;

/// The recommended device of a model and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recommendation {
    pub device: Option<String>,
    pub reason: String,
}

/// The eligible devices of a sweep with their grades, and which of them are as accurate as the
/// best: shared by [`recommend`] (the first of [`Ranked::fastest_accurate`] that keeps up with a
/// burst) and [`speed_order`] (all of them, the measured `auto` order).
struct Ranked<'a> {
    /// Eligible devices ([`DeviceResult::eligible`]) that have grades or a p50, in sweep order.
    eligible: Vec<(&'a DeviceResult, Grades)>,
    /// The grading metric of the sweep (its tie decides "as accurate").
    metric: AccuracyMetric,
    /// Best accuracy score among `eligible`; None when nothing was scored.
    top_acc: Option<f64>,
}

impl<'a> Ranked<'a> {
    fn of(devices: &'a [DeviceResult]) -> Self {
        let eligible: Vec<(&DeviceResult, Grades)> = devices
            .iter()
            .filter(|d| d.eligible(devices))
            .filter_map(|d| {
                let g = d.grades().copied().or_else(|| {
                    d.total_p50()
                        .map(|p| Grades::new(None, p, Default::default(), false))
                })?;
                Some((d, g))
            })
            .collect();
        // Devices of one model whose detections agree differ in accuracy only by numeric noise
        // (OpenVINO's f16 CPU inference on ARM moves AP by ~1 point), so accuracy within
        // ACCURACY_TIE of the best counts as equal and the fastest of those wins. Letter grades
        // are too coarse here: 14 ms and 35 ms are both speed A.
        // Every run of one sweep is graded on one metric; the tie is on its scale.
        let metric = eligible
            .iter()
            .find(|(_, g)| g.accuracy_score.is_some())
            .map_or(AccuracyMetric::Ap50, |(_, g)| g.metric);
        let top_acc = eligible
            .iter()
            .filter_map(|(_, g)| g.accuracy_score)
            .max_by(f64::total_cmp);
        Self {
            eligible,
            metric,
            top_acc,
        }
    }

    fn as_accurate(&self, g: &Grades) -> bool {
        match (self.top_acc, g.accuracy_score) {
            (Some(top), Some(a)) => a >= top - self.metric.tie(),
            (Some(_), None) => false,
            (None, _) => true,
        }
    }

    /// The eligible devices as accurate as the best, fastest full-request p50 first (ties:
    /// [`Grades::rank_cmp`], then sweep order).
    fn fastest_accurate(&self) -> impl Iterator<Item = (&'a DeviceResult, Grades)> {
        let mut v: Vec<(&'a DeviceResult, Grades)> = self
            .eligible
            .iter()
            .filter(|(_, g)| self.as_accurate(g))
            .copied()
            .collect();
        v.sort_by(|a, b| {
            a.1.p50_ms
                .total_cmp(&b.1.p50_ms)
                .then_with(|| Grades::rank_cmp(&a.1, &b.1))
        });
        v.into_iter()
    }
}

/// The measured `auto` order of one sweep: the devices [`recommend`] chooses among (ran on the
/// device itself, detections agree with the CPU reference or no reference ran, as accurate as
/// the best), fastest full-request p50 first. Burst refusals do not count here, so the first is
/// not always the recommended device (nor is it when the configured device is kept as noise).
/// Specs as recorded ("ort:directml:0").
pub fn speed_order(devices: &[DeviceResult]) -> Vec<&str> {
    Ranked::of(devices)
        .fastest_accurate()
        .map(|(d, _)| d.device.as_str())
        .collect()
}

/// The best device among those that ran and whose detections agree with the CPU reference:
/// the fastest full-request p50 among those as accurate as the best (within the grading
/// metric's tie, [`AccuracyMetric::tie`]: [`ACCURACY_TIE`] for AP50, 0.01 for ROC AUC). One that
/// refused too many requests of its burst test ([`DeviceResult::burst_refusal`]) is passed over
/// while another as accurate one did not, and the text says so either way. When the `configured`
/// device is eligible, as accurate ([`AccuracyMetric::keep_tie`]), no worse in the burst test and
/// within `margin` (fraction, e.g. `NOISE_MARGIN`) of the best p50, it is kept: the difference is
/// noise.
pub fn recommend(
    devices: &[DeviceResult],
    configured: Option<&str>,
    margin: f64,
) -> Recommendation {
    let ranked = Ranked::of(devices);
    let (eligible, metric) = (&ranked.eligible, ranked.metric);
    let accurate: Vec<(&DeviceResult, Grades)> = ranked.fastest_accurate().collect();
    let keeps_up = accurate.iter().find(|(d, _)| d.burst_refusal().is_none());
    let Some(&(best, bg)) = keeps_up.or(accurate.first()) else {
        let unchecked = devices.iter().filter(|d| d.ok()).all(|d| {
            d.agreement()
                .is_none_or(|a| a.verdict == Verdict::NotChecked)
        });
        let reason = if !devices.iter().any(DeviceResult::ok) {
            "no device could run this model".to_string()
        } else if unchecked {
            "no CPU reference ran, so these devices' detections were not checked against CPU \
             (an unchecked device is recommended only when it is the only one that ran); add \
             openvino:cpu or ort:cpu to the run"
                .to_string()
        } else {
            "no device's detections agree with the CPU reference".to_string()
        };
        return Recommendation {
            device: None,
            reason,
        };
    };
    let excluded: Vec<String> = devices
        .iter()
        .filter(|d| d.ok() && !d.eligible(devices))
        .map(|d| match d.agreement().map(|a| a.verdict) {
            Some(Verdict::Minor) => format!("{} (minor differences)", d.device),
            Some(Verdict::NotChecked) | None => format!("{} (not checked)", d.device),
            _ => d.device.clone(),
        })
        .collect();
    let excluded = if excluded.is_empty() {
        String::new()
    } else {
        format!(
            "; excluded (detections do not agree with the reference): {}",
            excluded.join(", ")
        )
    };
    // Said of the device named: it refuses, as every other one that is as accurate.
    let overloaded = |d: &DeviceResult| match d.burst_refusal() {
        Some(refused) if accurate.iter().any(|(o, _)| o.device != d.device) => format!(
            "; {} {refused}, and every other device as accurate refused over 5% of them too",
            d.device
        ),
        Some(refused) => format!(
            "; {} {refused}, and no other device is as accurate",
            d.device
        ),
        None => String::new(),
    };
    let grade_text = |g: &Grades| match g.accuracy {
        Some(a) => format!(
            "overall {} (accuracy {a} by {}, speed {})",
            g.overall,
            g.metric.label(),
            g.speed
        ),
        None => format!("speed {}", g.speed),
    };
    if let Some(cur) = configured
        && cur != best.device
        && let Some((d, g)) = eligible.iter().find(|(d, _)| d.device == cur)
        && g.p50_ms <= bg.p50_ms * (1.0 + margin)
        && (d.burst_refusal().is_none() || keeps_up.is_none())
        && match (g.accuracy_score, bg.accuracy_score) {
            (Some(a), Some(b)) => a >= b - metric.keep_tie(),
            (None, None) => true,
            _ => false,
        }
    {
        return Recommendation {
            device: Some(d.device.clone()),
            reason: format!(
                "the configured device {} ({:.1} ms) is within {:.0}% of the best, {} ({:.1} ms){}{excluded}",
                d.device,
                g.p50_ms,
                margin * 100.0,
                best.device,
                bg.p50_ms,
                overloaded(d)
            ),
        };
    }
    // Compared with the fastest other eligible device.
    let runner_up = eligible
        .iter()
        .filter(|(d, _)| d.device != best.device)
        .min_by(|a, b| a.1.p50_ms.total_cmp(&b.1.p50_ms));
    let vs = match runner_up {
        Some((d, g)) if g.p50_ms >= bg.p50_ms => format!(
            ", {:.2}x faster than {} ({:.1} ms)",
            g.p50_ms / bg.p50_ms.max(1e-9),
            d.device,
            g.p50_ms
        ),
        Some((d, g)) => format!(
            "; {} is {:.2}x faster ({:.1} ms) but {}",
            d.device,
            bg.p50_ms / g.p50_ms.max(1e-9),
            g.p50_ms,
            d.burst_refusal()
                .filter(|_| ranked.as_accurate(g))
                .unwrap_or_else(|| "less accurate".to_string())
        ),
        None => String::new(),
    };
    Recommendation {
        device: Some(best.device.clone()),
        reason: format!(
            "{}; full request p50 {:.1} ms{vs}{}{excluded}",
            grade_text(&bg),
            bg.p50_ms,
            overloaded(best)
        ),
    }
}

#[cfg(test)]
mod tests;
