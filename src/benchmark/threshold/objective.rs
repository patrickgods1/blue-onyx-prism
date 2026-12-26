//! What the best threshold optimizes ([`Objective`]): the value each maximizes at a point, its
//! target, the spelling in the config, the goal and the flags, and its words.

use super::super::metrics::ThresholdPoint;
use super::super::roc::FrameRates;
use super::TIE;
use serde::{Deserialize, Serialize};
use std::fmt;
use std::str::FromStr;

/// What the best threshold optimizes.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub enum Objective {
    /// Highest F1.
    #[default]
    F1,
    /// Highest F2 (recall-weighted).
    F2,
    /// Highest F0.5 (precision-weighted: precision counts twice as much as recall in beta).
    F05,
    /// Highest recall with precision at or above the target (0..1].
    Precision(f64),
    /// Highest precision with recall at or above the target (0..1].
    Recall(f64),
    /// Highest frame-level Youden's J (TPR - FPR over frames, classes pooled).
    Youden,
    /// Highest frame TPR with frame FPR at or below the target [0..1).
    Fpr(f64),
    /// Highest box recall with at most this many false alerts per 100 empty frames (0..100].
    RecallAtFa(f64),
}

impl Objective {
    /// The objectives every report shows for comparison.
    pub const STANDARD: [Objective; 4] = [
        Objective::F1,
        Objective::F2,
        Objective::Precision(0.9),
        Objective::Youden,
    ];

    /// Scored on frame-level rates ([`super::super::roc`]) rather than box counts.
    pub fn is_frame(&self) -> bool {
        matches!(self, Objective::Youden | Objective::Fpr(_))
    }

    /// Scored on false alerts per 100 empty frames ([`ThresholdPoint::false_alerts`]).
    pub fn is_alerts(&self) -> bool {
        matches!(self, Objective::RecallAtFa(_))
    }

    /// The value maximized at `p`: F1, F2, F0.5, or recall when the precision target is met.
    pub fn score(&self, p: &ThresholdPoint) -> Option<f64> {
        match self {
            Objective::F1 => p.f1,
            Objective::F2 => p.f2,
            Objective::F05 => p.counts.f_beta(0.5),
            Objective::Precision(target) => {
                p.precision.filter(|&v| v >= target - TIE).and(p.recall)
            }
            Objective::Recall(target) => p.recall.filter(|&v| v >= target - TIE).and(p.precision),
            Objective::Youden => p.alert_rates().and_then(FrameRates::youden),
            Objective::Fpr(target) => {
                let f = p.alert_rates()?;
                f.fpr.filter(|&v| v <= target + TIE).and(f.tpr)
            }
            Objective::RecallAtFa(n) => {
                let fa = p.false_alerts?.per_100()?;
                p.recall.filter(|_| fa <= n + TIE)
            }
        }
    }

    /// Whether `p` meets the objective's target (precision, recall, frame FPR, false alerts
    /// per 100 empty frames), None without one.
    pub(super) fn target_met(&self, p: &ThresholdPoint) -> Option<bool> {
        match self {
            Objective::Precision(t) => Some(p.precision.is_some_and(|v| v >= t - TIE)),
            Objective::Recall(t) => Some(p.recall.is_some_and(|v| v >= t - TIE)),
            Objective::Fpr(t) => Some(
                p.alert_rates()
                    .and_then(|f| f.fpr)
                    .is_some_and(|v| v <= t + TIE),
            ),
            Objective::RecallAtFa(n) => Some(
                p.false_alerts
                    .and_then(|f| f.per_100())
                    .is_some_and(|v| v <= n + TIE),
            ),
            _ => None,
        }
    }

    /// Human-readable: "F1", "F2 (favor recall)", "recall at precision >= 90%".
    pub fn describe(&self) -> String {
        match self {
            Objective::F1 => "F1".into(),
            Objective::F2 => "F2 (favor recall)".into(),
            Objective::F05 => "F0.5 (favor precision)".into(),
            Objective::Precision(p) => format!("recall at precision \u{2265} {}%", pct0(*p)),
            Objective::Recall(r) => format!("precision at recall \u{2265} {}%", pct0(*r)),
            Objective::Youden => "Youden's J (frame TPR \u{2212} FPR)".into(),
            Objective::Fpr(x) => format!("frame TPR at frame FPR \u{2264} {}%", pct0(*x)),
            Objective::RecallAtFa(n) => format!(
                "recall at \u{2264} {} false alerts per 100 empty frames",
                num0(*n)
            ),
        }
    }
}

/// `5`, `2.5`: a count per 100 frames without a trailing `.0`.
pub(super) fn num0(v: f64) -> String {
    let s = format!("{v:.1}");
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

pub(super) fn pct0(v: f64) -> String {
    let s = format!("{:.1}", v * 100.0);
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

impl fmt::Display for Objective {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Objective::F1 => f.write_str("f1"),
            Objective::F2 => f.write_str("f2"),
            Objective::F05 => f.write_str("f05"),
            Objective::Precision(p) => write!(f, "precision:{p}"),
            Objective::Recall(r) => write!(f, "recall:{r}"),
            Objective::Youden => f.write_str("youden"),
            Objective::Fpr(x) => write!(f, "fpr:{x}"),
            Objective::RecallAtFa(n) => write!(f, "recall_at_fa:{n}"),
        }
    }
}

impl FromStr for Objective {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        let t = s.trim().to_ascii_lowercase();
        match t.as_str() {
            "f1" | "" => Ok(Objective::F1),
            "f2" => Ok(Objective::F2),
            "f05" | "f0.5" => Ok(Objective::F05),
            "youden" | "youden_j" | "j" => Ok(Objective::Youden),
            _ => {
                if let Some(x) = t
                    .strip_prefix("recall_at_fa:")
                    .or_else(|| t.strip_prefix("recall_at_fa="))
                {
                    let v: f64 = x.trim().parse().map_err(|_| {
                        format!(
                            "threshold objective '{s}': '{x}' is not a number (e.g. recall_at_fa:5)"
                        )
                    })?;
                    if !(v > 0.0 && v <= 100.0) {
                        return Err(format!(
                            "threshold objective '{s}': the false alerts per 100 empty frames \
                             must be in (0, 100]"
                        ));
                    }
                    return Ok(Objective::RecallAtFa(v));
                }
                if let Some(x) = t.strip_prefix("fpr:").or_else(|| t.strip_prefix("fpr=")) {
                    let v: f64 = x.trim().parse().map_err(|_| {
                        format!("threshold objective '{s}': '{x}' is not a number (e.g. fpr:0.05)")
                    })?;
                    if !(0.0..1.0).contains(&v) {
                        return Err(format!(
                            "threshold objective '{s}': the fpr target must be in [0, 1)"
                        ));
                    }
                    return Ok(Objective::Fpr(v));
                }
                let (kind, p) = if let Some(p) = t
                    .strip_prefix("precision:")
                    .or_else(|| t.strip_prefix("precision="))
                {
                    ("precision", p)
                } else if let Some(p) = t
                    .strip_prefix("recall:")
                    .or_else(|| t.strip_prefix("recall="))
                {
                    ("recall", p)
                } else {
                    return Err(format!(
                        "threshold objective '{s}': use f1, f2, f05, precision:<0..1>, \
                         recall:<0..1>, recall_at_fa:<N per 100 empty frames>, youden or \
                         fpr:<0..1>"
                    ));
                };
                let v: f64 = p.trim().parse().map_err(|_| {
                    format!("threshold objective '{s}': '{p}' is not a number (e.g. {kind}:0.9)")
                })?;
                if !(v > 0.0 && v <= 1.0) {
                    return Err(format!(
                        "threshold objective '{s}': the {kind} target must be in (0, 1]"
                    ));
                }
                Ok(if kind == "precision" {
                    Objective::Precision(v)
                } else {
                    Objective::Recall(v)
                })
            }
        }
    }
}

impl Objective {
    /// Why a target no finite set can show is refused where a user sets one (a goal, a flag, a
    /// form): precision or recall 1, or a false positive rate of 0, is met only when the 95%
    /// Wilson bound reaches it, which it never does on a finite count. Stored objectives (older
    /// results, older configs) still parse ([`FromStr`] accepts them).
    pub fn reachable(&self) -> Result<(), String> {
        let unreachable = match *self {
            Objective::Precision(v) | Objective::Recall(v) => v >= 1.0,
            Objective::Fpr(v) => v <= 0.0,
            _ => false,
        };
        if unreachable {
            return Err(format!(
                "threshold objective '{self}': a 100% target can never be shown on a finite set \
                 (its 95% bound never reaches it); use 0.99 or lower (for fpr, 0.01 or higher)"
            ));
        }
        Ok(())
    }

    /// The nearest objective release 0.2.0 parses (it knows `f1`, `f2`, `precision:<p>`,
    /// `recall:<r>`, `youden` and `fpr:<x>`): `f05` and `recall_at_fa:<N>` become `f1`. What the
    /// config's legacy `threshold_objective` is written as, so an older binary still loads the
    /// file (the goal, which it ignores, stays authoritative for this one).
    pub fn for_previous_release(self) -> Self {
        match self {
            Objective::F05 | Objective::RecallAtFa(_) => Objective::F1,
            o => o,
        }
    }

    /// `s` parsed and [`Self::reachable`]: an objective a user sets.
    pub fn parse_target(s: &str) -> Result<Self, String> {
        let o: Self = s.parse()?;
        o.reachable()?;
        Ok(o)
    }
}

impl TryFrom<String> for Objective {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<Objective> for String {
    fn from(o: Objective) -> String {
        o.to_string()
    }
}
