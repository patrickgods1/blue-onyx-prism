//! The check that a fold model never saw a frame of its fold ([`check_unseen`]): the frames against
//! the lists the model trained and validated on, by name, then by the dataset's record of where
//! each image came from.

use crate::collect::labels::export::ExportFrame;
use crate::training::dataset;
use anyhow::{Context as _, Result, bail};
use std::collections::BTreeSet;
use std::path::Path;

/// The image lines of `<data>/train.txt` and `valid.txt` (`./images/s<source>-<flat name>`, a
/// line per repeat), each once.
fn trained_lines(data: &Path) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    for list in ["train.txt", "valid.txt"] {
        let path = data.join(list);
        let text = std::fs::read_to_string(&path).with_context(|| {
            format!(
                "reading {} to check the fold model never saw its frames",
                path.display()
            )
        })?;
        out.extend(
            text.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(str::to_string),
        );
    }
    Ok(out)
}

/// The images trained `lines` name, as the dataset named them ([`dataset::names`]).
#[derive(Debug, Default)]
pub(super) struct Listed {
    /// Their file names.
    names: BTreeSet<String>,
    /// The same without the `s<N>-` source prefix (a name without one as it is).
    flat: BTreeSet<String>,
    /// The source indexes the names carry.
    sources: BTreeSet<usize>,
}

impl Listed {
    pub(super) fn of(lines: &BTreeSet<String>) -> Self {
        let mut out = Self::default();
        for line in lines {
            let name = line.rsplit(['/', '\\']).next().unwrap_or(line);
            match dataset::names::split_source(name) {
                Some((i, rest)) => {
                    out.sources.insert(i);
                    out.flat.insert(rest.to_string());
                }
                None => {
                    out.flat.insert(name.to_string());
                }
            }
            out.names.insert(name.to_string());
        }
        out
    }

    /// Whether the export frame `flat` is listed by name: as the dataset spells it with any
    /// source prefix the lists use (the current 120-byte cut, or the whole-name cut of a dataset
    /// written before it), or as it is.
    pub(super) fn has(&self, flat: &str) -> bool {
        self.flat.contains(flat)
            || self.sources.iter().any(|&i| {
                self.names.contains(&dataset::names::spelling(i, flat))
                    || self
                        .names
                        .contains(&dataset::names::legacy_spelling(i, flat))
            })
    }
}

/// The fold frames among the sources of the images the lists `lines` name, by the dataset's own
/// record of where each image came from ([`dataset::IMAGE_SOURCES_FILE`] in `data`): a source is
/// an image of the fold's export, whose file name is the frame's flat name. Exact whatever the
/// dataset named the image (its 120-byte cut, a `-2` for a name taken twice). A listed image the
/// record does not name, or no record, is an error: the check cannot be made.
fn by_provenance<'f>(
    data: &Path,
    lines: &BTreeSet<String>,
    fold: &[&'f ExportFrame],
) -> Result<Vec<&'f ExportFrame>> {
    let sources = dataset::read_image_sources(data)
        .context("reading where the fold model's training images came from")?;
    let mut trained: BTreeSet<String> = BTreeSet::new();
    for line in lines {
        let name = line.rsplit(['/', '\\']).next().unwrap_or(line);
        let Some(src) = sources.get(name) else {
            bail!(
                "{name} in the fold model's training lists is not in {}: the check cannot tell \
                 which frame it is",
                data.join(dataset::IMAGE_SOURCES_FILE).display()
            );
        };
        if let Some(n) = src.file_name() {
            trained.insert(n.to_string_lossy().into_owned());
        }
    }
    Ok(fold
        .iter()
        .filter(|f| trained.contains(&f.name))
        .copied()
        .collect())
}

/// The hard check before predicting: no frame of the fold is in the fold model's training or
/// validation lists (`<data>/train.txt`, `valid.txt`): by name, then by the source the dataset
/// recorded for every image they list ([`by_provenance`]: the dataset's own names can differ from
/// the export's). One that is would make the check meaningless, so the job fails loudly.
pub fn check_unseen(data: &Path, fold: &[&ExportFrame]) -> Result<()> {
    let lines = trained_lines(data)?;
    let trained = Listed::of(&lines);
    let mut leaked: Vec<&str> = fold
        .iter()
        .filter(|f| trained.has(&f.name))
        .map(|f| f.name.as_str())
        .collect();
    if leaked.is_empty() {
        leaked = by_provenance(data, &lines, fold)?
            .iter()
            .map(|f| f.name.as_str())
            .collect();
    }
    if !leaked.is_empty() {
        bail!(
            "{} frame(s) of the held-out fold are in the fold model's training or validation \
             lists ({}{}): the check would judge frames the model trained on, so it stops here. \
             This is a bug in the dataset assembly; report it with this message",
            leaked.len(),
            leaked
                .iter()
                .take(5)
                .copied()
                .collect::<Vec<_>>()
                .join(", "),
            if leaked.len() > 5 { ", ..." } else { "" }
        );
    }
    Ok(())
}
