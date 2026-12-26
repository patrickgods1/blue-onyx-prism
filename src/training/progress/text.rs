//! A run's progress in words: the Stop now / Continue notice, the Jobs tab's line, the stop and
//! the status line.

use super::rule::best_label;
use super::{ExtensionNotice, MAX_EXTENSIONS, TrainProgress, metric};

impl TrainProgress {
    /// The Stop now / Continue notice: while training past the last `converge_point` or in the
    /// anneal, not stopped or exporting. The kept epoch is the highest raw value so far (the
    /// exported checkpoint).
    pub(super) fn extension_notice(&self) -> Option<ExtensionNotice> {
        if self.stopped.is_some() || self.phase.is_some() {
            return None;
        }
        let t = self.rule_state();
        let key = self.rule_key();
        let label = metric(key).map_or(key, |m| m.short);
        let kept = |epoch: u32, value: Option<f64>| {
            let (keep, best) = match t.top {
                Some(v) if t.top_epoch > 0 => (t.top_epoch, Some(v)),
                _ => (epoch, value),
            };
            (
                keep,
                best.map_or_else(String::new, |b| format!(", {label} {b:.3}")),
            )
        };
        if let Some(a) = &self.anneal {
            let (keep, best) = kept(a.best_epoch, a.best);
            return Some(ExtensionNotice {
                text: format!(
                    "Early stop reached at epoch {} (best epoch {keep}{best}). Lowering the \
                     learning rate until epoch {}, then stopping.",
                    a.epoch, a.until
                ),
                keep_epoch: keep,
                // Its own number: a Continue on an earlier extension does not hide it.
                extension: MAX_EXTENSIONS + 1,
            });
        }
        let p = self.converge_point.as_ref()?;
        let (keep, best) = kept(p.best_epoch, p.best);
        let trend = match (p.value_from, p.value_to) {
            (Some(a), Some(b)) => format!(" ({label} {a:.3} \u{2192} {b:.3})"),
            _ => String::new(),
        };
        Some(ExtensionNotice {
            text: format!(
                "Early stop reached at epoch {} (best epoch {keep}{best}); validation still \
                 improving{trend}. Continuing to epoch {}.",
                p.epoch,
                self.stop_epoch()
            ),
            keep_epoch: keep,
            extension: p.extension,
        })
    }

    /// One short line for the Jobs tab: `epoch 12 of 50, best mAP50-95 0.402 at epoch 9`. None
    /// before the epochs are known.
    pub fn brief(&self) -> Option<String> {
        if self.phase.is_some() {
            return Some("exporting the trained model".to_string());
        }
        if let Some(t) = self.stop_text() {
            return Some(t);
        }
        if self.epochs == 0 {
            return None;
        }
        let mut s = format!("epoch {} of {}", self.epoch.max(1), self.epochs);
        if let Some(b) = &self.best {
            let label = best_label(&b.metric);
            s.push_str(&format!(
                ", best {label} {:.3} at epoch {}",
                b.value, b.epoch
            ));
        }
        Some(s)
    }

    /// "converged at epoch 24 (best 12)" / "finished on request at epoch 7 (best 6)".
    pub fn stop_text(&self) -> Option<String> {
        let s = self.stopped.as_ref()?;
        Some(if s.reason == "finish" {
            format!(
                "finished on request at epoch {} (best {})",
                s.epoch, s.best_epoch
            )
        } else {
            format!("converged at epoch {} (best {})", s.epoch, s.best_epoch)
        })
    }

    /// "epoch 3/50, batch 12/40, loss 2.31, about 40 min left".
    pub fn describe(&self) -> String {
        if let Some(p) = &self.phase {
            let stop = self
                .stop_text()
                .map_or_else(String::new, |t| format!(" ({t})"));
            return format!("{p}: exporting the trained model to ONNX and checking it{stop}");
        }
        if let Some(t) = self.stop_text() {
            return t;
        }
        let note = self
            .note
            .as_ref()
            .map_or_else(String::new, |n| format!(" ({n})"));
        if self.epochs == 0 {
            return format!("starting{note}");
        }
        let mut s = format!("epoch {}/{}", self.epoch.max(1), self.epochs);
        if self.batches > 0 && self.batch < self.batches {
            s.push_str(&format!(", batch {}/{}", self.batch, self.batches));
        }
        if let Some(l) = self.loss {
            s.push_str(&format!(", loss {l:.3}"));
        }
        if let Some(m) = self.map50 {
            s.push_str(&format!(", val mAP50 {m:.3}"));
        }
        if let Some(b) = &self.best {
            let label = best_label(&b.metric);
            s.push_str(&format!(
                ", best {label} {:.3} @ epoch {}",
                b.value, b.epoch
            ));
        }
        if let Some(a) = &self.anneal {
            s.push_str(&format!(
                ", lowering the learning rate until epoch {}, then stopping",
                a.until
            ));
        } else if self.patience > 0 && self.patience < self.epochs && self.since_best > 0 {
            s.push_str(&format!(
                ", {} without improvement (stops after epoch {} if no gain)",
                plural(self.since_best, "epoch"),
                self.stop_epoch()
            ));
        }
        if let Some(p) = self
            .converge_point
            .as_ref()
            .filter(|_| self.anneal.is_none())
        {
            s.push_str(&format!(
                ", extended past epoch {} (validation still improving, {} of {MAX_EXTENSIONS})",
                p.epoch, p.extension
            ));
        }
        if let Some(lr) = self.lr {
            s.push_str(&format!(", lr {}", sci(lr)));
        }
        if let Some(e) = self.eta_s {
            s.push_str(&format!(
                ", about {} left",
                super::super::estimate::format_duration(e)
            ));
        }
        s.push_str(&note);
        s
    }
}

/// `2.3e-4`: two significant digits (`1e-4` when the second is 0).
pub fn sci(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let s = format!("{v:.1e}");
    match s.split_once('e') {
        Some((m, e)) => format!("{}e{e}", m.strip_suffix(".0").unwrap_or(m)),
        None => s,
    }
}

fn plural(n: u32, word: &str) -> String {
    format!("{n} {word}{}", if n == 1 { "" } else { "s" })
}
