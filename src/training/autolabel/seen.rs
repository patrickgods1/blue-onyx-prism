//! The frames a model's training run saw ([`seen_frames`]): from the record beside the model file
//! to the run's lists, each line read as the dataset frame it was made from ([`frame_of_file`] does
//! the same for a benchmark image).

use super::models;
use crate::config::Config;
use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use std::collections::BTreeSet;

/// The frame of a `train.txt` line (`./images/s0-day.back.2026-10-25.<stem>.jpg`): the file name
/// [`crate::training::dataset`] gives it without its `s<N>-` source prefix, as an export's flat
/// name. None: not a frame of a dataset folder (a public image).
pub(crate) fn trained_frame(line: &str) -> Option<String> {
    let name = line.trim().rsplit('/').next()?;
    let (_, flat) = crate::training::dataset::names::split_source(name)?;
    Some(crate::collect::labels::export::parse_flat_name(flat)?.jpg())
}

/// The dataset frame a benchmark image is (`<scene>/<camera>/<date>/<stem>.jpg`, the identity of
/// [`trained_frames`]), from its name in the set: a held-out copy (`s0-day.back.<date>.<stem>.jpg`),
/// an export's flat name, or a path inside a dataset folder. None: not a frame of a dataset
/// folder (a public image).
pub fn frame_of_file(file: &str) -> Option<String> {
    let file = file.trim().replace('\\', "/");
    if let Some(f) = trained_frame(&file) {
        return Some(f);
    }
    let name = file.rsplit('/').next()?;
    if let Some(r) = crate::collect::labels::export::parse_flat_name(name) {
        return Some(r.jpg());
    }
    let parts: Vec<&str> = file.rsplit('/').take(4).collect();
    let rel = parts.into_iter().rev().collect::<Vec<_>>().join("/");
    crate::collect::layout::parse_rel(&rel).map(|r| r.jpg())
}

/// The frames `model` trained on (`<scene>/<camera>/<date>/<stem>.jpg`, each once, however often
/// balancing repeated it): its `<stem>.provenance.json` beside the model file names the run, whose
/// `<training dir>/<run_id>/data/train.txt` lists them, each read as the frame it was made from
/// ([`crate::training::dataset::seen_sources`]). Validation and held-out frames are not in
/// that list. A model without the record (a catalog or plain local model) trained on nothing of
/// here as far as anyone can tell: a warning, no frames. A record that does not read, or a run
/// whose list is gone, is an error: the frames cannot be left out, and the model would be asked
/// about what it memorised.
pub fn trained_frames(
    config: &Config,
    model: &crate::config::ModelConfig,
    warnings: &mut Vec<String>,
) -> Result<BTreeSet<String>> {
    seen_frames(config, model, warnings).map(|s| s.train)
}

/// The frames a model's training run saw ([`seen_frames`]).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Seen {
    /// [`trained_frames`].
    pub train: BTreeSet<String>,
    /// The run's validation frames (`data/valid.txt`; a run folder without the list has none).
    pub valid: BTreeSet<String>,
}

/// [`trained_frames`] and the run's validation frames: a `missing_only` run leaves both out of the
/// unreviewed frames it labels
/// ([`AutolabelRequest::missing_unreviewed`](super::AutolabelRequest::missing_unreviewed)), since a
/// model's boxes there would repeat what it saw, while reviewed frames keep only the trained ones
/// out. The same record rules; `valid.txt` that is missing counts as no frames, one that does not
/// read is an error.
pub fn seen_frames(
    config: &Config,
    model: &crate::config::ModelConfig,
    warnings: &mut Vec<String>,
) -> Result<Seen> {
    #[derive(Deserialize)]
    struct Record {
        run_id: String,
    }
    let name = model.effective_name();
    let record = crate::model::record::provenance_of(&config.data_path(&model.path));
    let text = match std::fs::read_to_string(&record) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            warnings.push(no_training_record(&name));
            return Ok(Seen::default());
        }
        t => t.with_context(|| format!("reading {}", record.display()))?,
    };
    let run = serde_json::from_str::<Record>(&text)
        .ok()
        .map(|r| r.run_id)
        .filter(|id| models::plain_file(id))
        .ok_or_else(|| {
            anyhow!(
                "{} names no training run, so the frames {name} trained on cannot be left out; \
                 restore the file, or choose another model",
                record.display()
            )
        })?;
    let data = super::super::training_dir(config).join(&run).join("data");
    // QA-104: each listed image as the frame it was made from (`image_sources.json`), so a name
    // the dataset cut or numbered still names its frame.
    let seen = crate::training::dataset::seen_sources(&data).map_err(|e| {
        anyhow!(
            "{name} was trained in run {run}, but its frame lists in {} do not read ({e:#}), so \
             the frames it trained on cannot be left out; restore that run folder, or choose a \
             model whose run folder still exists",
            data.display()
        )
    })?;
    let frame = |s: &String| crate::collect::labels::export::parse_flat_name(s).map(|r| r.jpg());
    let frames: BTreeSet<String> = seen.train.iter().filter_map(frame).collect();
    let other = seen.train.iter().filter(|s| frame(s).is_none()).count();
    if other > 0 {
        warnings.push(format!(
            "{other} of the {} lines of {} name no frame of a dataset folder (public images, or a \
             name cut short); a frame among them is not left out",
            seen.train.len(),
            data.join("train.txt").display()
        ));
    }
    warnings.extend(seen.notes);
    let valid = seen.valid.iter().filter_map(frame).collect();
    Ok(Seen {
        train: frames,
        valid,
    })
}

/// The warning of a model without a training record ([`trained_frames`]).
pub(crate) fn no_training_record(name: &str) -> String {
    format!(
        "{name} has no training record (<model>.provenance.json), so no frame is left out as \
         trained on; if it did train on these frames, expect few real finds"
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
