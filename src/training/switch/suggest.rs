//! The threshold a trained model's held-out benchmark suggests ([`suggest()`]), in words and with its
//! warnings ([`Suggestion`]).

use crate::benchmark::report::ModelResult;
use serde::Serialize;

/// A threshold from a held-out benchmark, in words.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Suggestion {
    #[serde(serialize_with = "crate::config::thr::ser")]
    pub threshold: f32,
    /// The device whose confidence profile takes it; None = the model's own threshold, for a
    /// device the benchmark did not run on.
    pub device: Option<String>,
    /// What the number means.
    pub words: String,
    /// What to keep in mind (other sets mixed in, its own training frames, another device).
    pub notes: Vec<String>,
    /// Too little data to rely on the pick (the Tune view's low-confidence reason): it
    /// is saved only when the owner confirms (`confirm=1`), as on the Tune step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub low_confidence: Option<String>,
    /// Saving it needs the confirmation (`low_confidence` is set).
    pub confirm: bool,
}

fn pct(v: f64) -> String {
    format!("{:.0}%", v * 100.0)
}

/// The threshold to save for `model` running on `device`, from `picks`: the Tune view's
/// cross-validated suggestions of that model on each device it ran on
/// ([`crate::benchmark::eval::tune::suggestions`]; the Benchmark's saves of several take
/// [`crate::benchmark::eval::tune::to_save`], which leaves out a pick on trained images). The device's own suggestion becomes its confidence profile; without one
/// (the benchmark did not run there) the recommended device's (else the first) becomes the
/// model's own threshold, and a note says so. `r` (the model's saved result) must cover its
/// held-out frames. Err says why there is none: no held-out frames, no pick, or a pick that must
/// not be saved (pseudo labels, a target not met on its 95% bound, a flat curve). A
/// low-confidence pick is returned with [`Suggestion::confirm`].
pub fn suggest(
    r: &ModelResult,
    model: &str,
    device: Option<&str>,
    picks: &[crate::benchmark::eval::tune::Suggested],
) -> std::result::Result<Suggestion, String> {
    let held = format!("heldout-{model}");
    if !r.datasets.iter().any(|d| d == &held) {
        return Err(format!(
            "the latest benchmark of {model} did not use its held-out frames ({}), so no \
             threshold can be suggested from it",
            r.datasets.join(", ")
        ));
    }
    let on_device = device.and_then(|d| {
        let p = picks.iter().find(|p| p.device == d).or_else(|| {
            picks
                .iter()
                .find(|p| crate::config::same_device(&p.device, d))
        })?;
        Some((p, crate::config::device_threshold_key(d).ok()?))
    });
    let (pick, profile) = match on_device {
        Some((p, key)) => (p, Some(key)),
        None => (
            picks
                .iter()
                .find(|p| p.recommended)
                .or_else(|| picks.first())
                .ok_or_else(|| {
                    format!(
                        "the benchmark of {model} has no stored predictions to pick a threshold \
                         from; run it again"
                    )
                })?,
            None,
        ),
    };
    if let Some(why) = &pick.refusal {
        return Err(format!(
            "the benchmark of {model} on {} has no threshold to save for the goal: {why}; \
             change the goal on the Benchmark page, or keep the threshold",
            pick.device
        ));
    }
    let threshold = pick.threshold.ok_or_else(|| {
        format!(
            "the benchmark of {model} on {} found no threshold for the goal; change the goal on \
             the Benchmark page, or keep the threshold",
            pick.device
        )
    })?;
    let figures = pick.figures.as_ref();
    let (Some(recall), Some(precision)) = (
        figures.and_then(|f| f.recall),
        figures.and_then(|f| f.precision),
    ) else {
        return Err(format!(
            "the benchmark of {model} has no finds or correct figures at its suggested threshold"
        ));
    };
    let mut notes = Vec::new();
    if let (None, Some(d)) = (&profile, device) {
        notes.push(format!(
            "Measured on {}, not on {d}, where this model will run: saved as the model's own \
             threshold.",
            pick.device
        ));
    }
    let set = figures.map(|f| f.set.as_str()).unwrap_or_default();
    if r.datasets.len() > 1 {
        notes.push(format!(
            "Picked on {set}; the benchmark also covered {}.",
            r.datasets
                .iter()
                .filter(|d| *d != set)
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if let Some(chip) = r
        .trained_on_share
        .and_then(crate::training::bench::trained_chip)
    {
        notes.push(format!("{chip}: the real result will be lower."));
    }
    if let Some(l) = &pick.low_confidence {
        notes.push(format!("{l} Saving it asks for a confirmation."));
    }
    let frames = figures.map_or(0, |f| f.frames);
    Ok(Suggestion {
        threshold,
        device: profile,
        words: format!(
            "At {threshold:.2} this model found {} of the labelled objects on {frames} frames it \
             did not train on, and {} of what it reported was right. A higher number means \
             fewer false alerts and more missed objects; a lower number, the opposite.",
            pct(recall),
            pct(precision),
        ),
        notes,
        low_confidence: pick.low_confidence.clone(),
        confirm: pick.low_confidence.is_some(),
    })
}
