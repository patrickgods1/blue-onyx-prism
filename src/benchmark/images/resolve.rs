//! Dataset references of the config or a request to loaded sets ([`resolve_with`]): built-in sets,
//! user directories, "Your cameras" and the sample, with what was skipped and why; and the check of
//! the references alone ([`validate`]).

use super::{
    ImageSet, KNOWN_SET_IDS, SAMPLE_ID, builtin_dir, builtin_manifest, builtin_manifests, load_dir,
};
use crate::config::DatasetRef;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};

/// Datasets resolved for a run.
#[derive(Debug, Clone, Default)]
pub struct Resolved {
    pub sets: Vec<ImageSet>,
    /// Problems that did not stop the run (sets skipped, files missing).
    pub warnings: Vec<String>,
    /// Built-in sets with no image on disk (download `bench:<id>`).
    pub not_downloaded: Vec<String>,
    /// "Your cameras" as loaded (its source and every reviewed frame's revision), for the run's
    /// ground-truth snapshot ([`super::super::cameras::snapshot`]); None when the run has no such set.
    pub cameras: Option<CamerasLoaded>,
}

/// What a run keeps of "Your cameras" for its snapshot.
#[derive(Debug, Clone)]
pub struct CamerasLoaded {
    pub source: super::super::cameras::Source,
    /// File name -> label revision of every reviewed frame (before the run's image limit).
    pub reviewed: std::collections::BTreeMap<String, String>,
}

/// Every dataset id accepted besides `dir:<path>`: `sample`, `cameras` and the built-in sets.
pub fn valid_ids() -> Vec<String> {
    let mut v = vec![SAMPLE_ID.to_string(), super::super::cameras::ID.to_string()];
    for id in KNOWN_SET_IDS {
        v.push(id.to_string());
    }
    for m in builtin_manifests() {
        if !v.contains(&m.id) {
            v.push(m.id.clone());
        }
    }
    v
}

fn dir_of(d: &DatasetRef, data_root: &Path) -> Option<(PathBuf, Option<PathBuf>, Option<String>)> {
    let abs = |p: PathBuf| {
        if p.is_absolute() {
            p
        } else {
            data_root.join(p)
        }
    };
    d.dir().map(|(dir, gt, name)| (abs(dir), gt.map(abs), name))
}

/// Check dataset references without loading them: ids must be known, directories must exist
/// (relative ones are under `data_root`).
pub fn validate(refs: &[DatasetRef], data_root: &Path) -> Result<()> {
    let valid = valid_ids();
    for d in refs {
        match dir_of(d, data_root) {
            Some((dir, gt, _)) => {
                if !dir.is_dir() {
                    bail!(
                        "dataset {}: directory {} does not exist",
                        d.label(),
                        dir.display()
                    );
                }
                if let Some(g) = gt
                    && !g.exists()
                {
                    bail!(
                        "dataset {}: ground truth {} does not exist",
                        d.label(),
                        g.display()
                    );
                }
            }
            None => {
                let id = d.label();
                if !valid.iter().any(|v| v.eq_ignore_ascii_case(&id)) {
                    bail!(
                        "unknown dataset '{id}'; valid ids: {}, or dir:<path> for a folder of images",
                        valid.join(", ")
                    );
                }
            }
        }
    }
    Ok(())
}

/// Load the referenced datasets, each limited to `max_images` (0 = all). Built-in sets use the
/// files present under `<data_root>/bench/<id>/`; a set with none is listed in
/// [`Resolved::not_downloaded`]. A folder that can not be loaded (no images, ground truth
/// that does not parse or matches none of its images) is skipped with a warning like a
/// missing built-in set, unless that leaves no dataset at all: then its error fails the run
/// (benchmarking the sample instead of the user's own folder would mislead; BQ-10). A set
/// whose id repeats an earlier one is skipped with a warning. When nothing is left otherwise,
/// the embedded sample is used (with a warning), so a run always has an image.
pub fn resolve(refs: &[DatasetRef], data_root: &Path, max_images: usize) -> Result<Resolved> {
    resolve_with(refs, data_root, max_images, None)
}

/// [`resolve`], with "Your cameras" ([`super::super::cameras::ID`]) read from `cameras` (the config's
/// review folder, [`super::super::cameras::Source::of`]). A folder that cannot be read, or one without
/// a reviewed frame, skips the set with a note (never an error); few frames add a
/// low-confidence warning. Without a source the set is skipped with a note.
pub fn resolve_with(
    refs: &[DatasetRef],
    data_root: &Path,
    max_images: usize,
    cameras: Option<&super::super::cameras::Source>,
) -> Result<Resolved> {
    validate(refs, data_root)?;
    let mut out = Resolved::default();
    let mut dir_error: Option<anyhow::Error> = None;
    for d in refs {
        let mut set = match dir_of(d, data_root) {
            Some((dir, gt, name)) => {
                // The id stays as configured (`dir:<path>` or the name).
                let id = name.unwrap_or_else(|| d.label());
                match load_dir(&dir, gt.as_deref(), Some(&id)) {
                    Ok((set, warnings)) => {
                        out.warnings
                            .extend(warnings.into_iter().map(|w| format!("dataset {id}: {w}")));
                        set
                    }
                    Err(e) => {
                        let e = e.context(format!("dataset {}", d.label()));
                        out.warnings.push(format!(
                            "{}. The folder was skipped; fix it or remove it from the \
                             benchmark datasets.",
                            format!("{e:#}").trim_end_matches('.')
                        ));
                        dir_error.get_or_insert(e);
                        continue;
                    }
                }
            }
            None => {
                let id = d.label();
                if id.eq_ignore_ascii_case(super::super::cameras::ID) {
                    let Some(src) = cameras else {
                        out.warnings.push(format!(
                            "{} was skipped: it needs the service's config (run with --config)",
                            super::super::cameras::TITLE
                        ));
                        continue;
                    };
                    match super::super::cameras::load(src) {
                        super::super::cameras::Load::Ready(l) => {
                            let l = *l;
                            out.warnings.extend(
                                l.warnings
                                    .iter()
                                    .map(|w| format!("{}: {w}", super::super::cameras::TITLE)),
                            );
                            out.warnings.extend(l.survey.warning());
                            out.cameras = Some(CamerasLoaded {
                                source: src.clone(),
                                reviewed: l.reviewed,
                            });
                            l.set
                        }
                        skipped => {
                            out.warnings.extend(skipped.skip_note());
                            continue;
                        }
                    }
                } else if id.eq_ignore_ascii_case(SAMPLE_ID) {
                    ImageSet::sample()
                } else if let Some(m) = builtin_manifest(&id) {
                    let (set, missing) = ImageSet::from_manifest(m, &builtin_dir(data_root, &m.id));
                    if set.images.is_empty() {
                        // A set borrowing another's images is fetched as that set.
                        let dl = m.images_set_id().to_string();
                        out.warnings.push(format!(
                            "dataset {} is not downloaded (resource bench:{dl})",
                            m.id
                        ));
                        if !out.not_downloaded.contains(&dl) {
                            out.not_downloaded.push(dl);
                        }
                        continue;
                    }
                    if missing > 0 {
                        out.warnings.push(format!(
                            "dataset {}: {missing} of {} images are not downloaded; using the {} present",
                            m.id,
                            m.images.len(),
                            set.images.len()
                        ));
                    }
                    set
                } else {
                    out.warnings.push(format!(
                        "dataset {id} is not available in this build (its manifest is not embedded)"
                    ));
                    continue;
                }
            }
        };
        if out.sets.iter().any(|s| s.id == set.id) {
            out.warnings.push(format!(
                "dataset {} is listed more than once (or two folders share the name {}); only \
                 the first was used. Give each folder dataset a distinct name.",
                set.id, set.id
            ));
            continue;
        }
        set.limit(max_images);
        out.sets.push(set);
    }
    if out.sets.is_empty()
        && let Some(e) = dir_error
    {
        return Err(e);
    }
    if out.sets.is_empty() {
        out.warnings
            .push("no dataset images available; using the embedded sample image".to_string());
        out.sets.push(ImageSet::sample());
    }
    Ok(out)
}
