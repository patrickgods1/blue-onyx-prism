//! How much of a benchmark set a model trained on: a score on its own training frames says
//! little about the frames it will see next. Frames are compared by identity
//! (`<scene>/<camera>/<date>/<stem>.jpg`, [`frame_of_file`]) with the list of the run named by
//! the model's `<model>.provenance.json` ([`trained_frames`]), plus the frames its run's record
//! of image sources names behind a renamed or cut list name (the step "Your cameras" uses,
//! [`super::cameras::seen::by_source`]). Results of older versions get the share when they are
//! served ([`backfill`]), from the image names they stored.

use super::report::BenchmarkResults;
use crate::config::{Config, ModelConfig};
use crate::training::autolabel::{frame_of_file, trained_frames};
use std::collections::BTreeSet;

/// The share of `files` (benchmark image names) that are in `trained`, 0..=1; None for no files.
/// An image that is no frame of a dataset folder (a public image) counts as not trained on.
pub fn share<'a>(
    files: impl IntoIterator<Item = &'a str>,
    trained: &BTreeSet<String>,
) -> Option<f64> {
    let (mut total, mut hits) = (0usize, 0usize);
    for f in files {
        total += 1;
        if frame_of_file(f).is_some_and(|k| trained.contains(&k)) {
            hits += 1;
        }
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "frame counts of a benchmark set, far below 2^52"
    )]
    (total > 0).then(|| hits as f64 / total as f64)
}

/// [`share`] for model `m`, plus a warning when its record exists but cannot be read. None and no
/// warning for a model without a training record (a catalog or plain local model): nothing here
/// says what it trained on.
pub fn of_model<'a>(
    config: &Config,
    m: &ModelConfig,
    files: impl IntoIterator<Item = &'a str>,
) -> (Option<f64>, Option<String>) {
    let mut unused = Vec::new();
    match trained_frames(config, m, &mut unused) {
        // No record gives an empty list and a warning; a run with no frames does not exist.
        Ok(trained) if trained.is_empty() => (None, None),
        Ok(mut trained) => {
            let files: Vec<&str> = files.into_iter().collect();
            // Only the trained frames count; validated ones are no unfairness here.
            super::cameras::seen::by_source(
                config,
                m,
                files.iter().copied(),
                &mut trained,
                &mut BTreeSet::new(),
            );
            (share(files, &trained), None)
        }
        Err(e) => (
            None,
            Some(format!(
                "could not tell whether {} trained on these frames: {e:#}",
                m.effective_name()
            )),
        ),
    }
}

/// Fill `trained_on_share` of the saved models that lack it, from the image names of their sets
/// in `results`. The file is not written: the next run of a model stores its own.
pub fn backfill(results: &mut BenchmarkResults, config: &Config) {
    let sets = std::mem::take(&mut results.image_sets);
    for r in &mut results.models {
        if r.trained_on_share.is_some() {
            continue;
        }
        // An As served or variant result trained on what its model did.
        let Some(m) = super::variant::owner(config, &r.model) else {
            continue;
        };
        let files = sets
            .iter()
            .filter(|s| r.datasets.contains(&s.id))
            .flat_map(|s| s.images.iter())
            .map(|i| i.file.as_str());
        r.trained_on_share = of_model(config, m, files).0;
    }
    results.image_sets = sets;
}

#[cfg(test)]
mod tests;
