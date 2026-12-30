//! The work folders of the training queue's jobs: where they are ([`WORK_DIRS`], and
//! [`NEAR_WORK_DIRS`] beside the dataset), which ones crashed or were kept, and the removal of the
//! crashed ones, an auto-label's finished proposals written to their frames first.

use super::super::busy::{self, State};
use super::super::remove_counted;
use super::{Report, Settings, not_deleted};
use crate::config::Config;
use std::path::{Path, PathBuf};

/// The work folders of the training queue's jobs: `<training dir>/<sub>/<task id>`.
pub const WORK_DIRS: [(&str, WorkKind); 4] = [
    ("autolabel", WorkKind::Autolabel),
    ("imports", WorkKind::Import),
    ("overlaps", WorkKind::Overlaps),
    ("refine", WorkKind::Refine),
];

/// The work that may live on the dataset's volume instead, in [`NEAR_DATASET_DIR`]
/// ([`near_dataset_base`]): the dataset check's fold folders, so their exports hard-link the
/// frames ([`crate::training::refine::job`]).
pub const NEAR_WORK_DIRS: [(&str, WorkKind); 1] = [("refine", WorkKind::Refine)];

/// The folder beside the folder under review that holds [`NEAR_WORK_DIRS`]:
/// `<parent>/.blue-onyx-prism-work/<sub>/<task id>`, held busy like any work folder.
pub const NEAR_DATASET_DIR: &str = ".blue-onyx-prism-work";

/// The file in a work folder naming its part elsewhere (one absolute path): written before that
/// part is made, so a sweep that removes a crashed job's work folder removes that part too
/// ([`elsewhere_of`]), wherever the configured folders point by then.
pub const ELSEWHERE_FILE: &str = "elsewhere.txt";

/// `<parent of review_dir>/.blue-onyx-prism-work`; None when `review_dir` has no parent, or that
/// folder would lie inside one of `dataset_dirs` (the dataset's walkers and exports never see work
/// folders).
pub fn near_dataset_base(review_dir: &Path, dataset_dirs: &[PathBuf]) -> Option<PathBuf> {
    let abs = |p: &Path| std::path::absolute(p).unwrap_or_else(|_| p.to_path_buf());
    let review = abs(review_dir);
    let parent = review.parent().filter(|p| !p.as_os_str().is_empty())?;
    let base = parent.join(NEAR_DATASET_DIR);
    let inside = |d: &Path| {
        let d = abs(d);
        base.starts_with(&d)
            || d.canonicalize()
                .ok()
                .zip(parent.canonicalize().ok())
                .is_some_and(|(d, p)| p.join(NEAR_DATASET_DIR).starts_with(d))
    };
    (!dataset_dirs.iter().any(|d| inside(d))).then_some(base)
}

/// Whose work folder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkKind {
    Autolabel,
    Import,
    Overlaps,
    /// A dataset check: its fold exports and fold models, all rebuildable.
    Refine,
}

impl WorkKind {
    pub fn as_str(self) -> &'static str {
        match self {
            WorkKind::Autolabel => "auto-label",
            WorkKind::Import => "import",
            WorkKind::Overlaps => "overlap check",
            WorkKind::Refine => "refine check",
        }
    }
}

/// A work folder of a job that crashed.
#[derive(Debug, Clone, PartialEq)]
pub struct CrashedWork {
    pub kind: WorkKind,
    pub dir: PathBuf,
}

/// Work folders that are neither running nor crashed: kept on purpose (an import's keep work, an
/// auto-label's proposals it could not write) or left by a version without busy markers.
pub fn kept_work(training_dir: &Path) -> Vec<CrashedWork> {
    kept_in(training_dir, &WORK_DIRS)
}

/// [`kept_work`] of the training folder and of [`Settings::near_dataset_bases`].
pub fn kept_all(s: &Settings) -> Vec<CrashedWork> {
    let mut out = kept_work(&s.training_dir());
    for base in s.near_dataset_bases() {
        out.extend(kept_in(&base, &NEAR_WORK_DIRS));
    }
    out
}

fn kept_in(root: &Path, dirs: &[(&str, WorkKind)]) -> Vec<CrashedWork> {
    let mut out = Vec::new();
    for &(sub, kind) in dirs {
        let Ok(rd) = std::fs::read_dir(root.join(sub)) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if e.file_type().is_ok_and(|t| t.is_dir()) && !busy::marker_of(&p).exists() {
                out.push(CrashedWork { kind, dir: p });
            }
        }
    }
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    out
}

/// The markers of crashed jobs under `training_dir` (their folders may be gone already).
pub fn crashed_work(training_dir: &Path) -> Vec<CrashedWork> {
    crashed_in(training_dir, &WORK_DIRS)
}

/// [`crashed_work`] of the training folder, then of [`Settings::near_dataset_bases`] (the
/// dataset check's fold folders on the dataset's volume).
pub fn crashed_all(s: &Settings) -> Vec<CrashedWork> {
    let mut out = crashed_work(&s.training_dir());
    for base in s.near_dataset_bases() {
        out.extend(crashed_in(&base, &NEAR_WORK_DIRS));
    }
    out
}

fn crashed_in(root: &Path, dirs: &[(&str, WorkKind)]) -> Vec<CrashedWork> {
    let mut out = Vec::new();
    for &(sub, kind) in dirs {
        let Ok(rd) = std::fs::read_dir(root.join(sub)) else {
            continue;
        };
        for e in rd.flatten() {
            let Some(t) = busy::target_of(&e.path()) else {
                continue;
            };
            if !e.file_type().is_ok_and(|t| t.is_file()) {
                continue;
            }
            // Probed without keeping the claim: the sweep claims it again.
            if matches!(busy::probe(&t), State::Crashed(_)) {
                out.push(CrashedWork { kind, dir: t });
            }
        }
    }
    out.sort_by(|a, b| a.dir.cmp(&b.dir));
    out
}

/// Deal with the crashed work folders: an auto-label's proposals are written first; then the
/// folder goes. A folder whose proposals could not all be written stays (with its marker, so the
/// next sweep tries again) and the reason goes to `rep.kept`.
pub fn sweep_work(s: &Settings, rep: &mut Report) {
    work_until(s, rep, &|| false);
}

/// [`sweep_work`], asking `stop` before each folder (one not reached keeps its marker).
pub(super) fn work_until(s: &Settings, rep: &mut Report, stop: &dyn Fn() -> bool) {
    for w in crashed_all(s) {
        if stop() {
            return;
        }
        let State::Crashed(claim) = busy::probe(&w.dir) else {
            continue;
        };
        if !w.dir.exists() {
            claim.finish();
            continue;
        }
        if w.kind == WorkKind::Autolabel
            && let Err(why) = recover_autolabel(&w.dir, s.config())
        {
            tracing::warn!("storage: kept {}: {why}", w.dir.display());
            rep.kept.push(format!("{}: {why}", w.dir.display()));
            continue;
        }
        let article = if w.kind == WorkKind::Refine {
            "a"
        } else {
            "an"
        };
        let why = format!("work folder of {article} {} that crashed", w.kind.as_str());
        // Its part on another volume first (the folder names it, [`ELSEWHERE_FILE`]).
        if let Some(far) = elsewhere_of(&w)
            && !sweep_elsewhere(&far, &why, rep)
        {
            continue;
        }
        if remove_or_keep(&w.dir, &why, rep) {
            claim.finish();
            remove_empty_near(&w.dir);
        }
    }
}

/// [`remove_counted`], a folder that could not be deleted named in `rep.kept`.
fn remove_or_keep(dir: &Path, why: &str, rep: &mut Report) -> bool {
    let gone = remove_counted(dir, why, &mut rep.removed);
    if !gone {
        rep.kept.extend(not_deleted(&[dir.to_path_buf()]));
    }
    gone
}

/// After a fold folder near the dataset (`<..>/.blue-onyx-prism-work/<sub>/<id>`) is removed, its
/// `<sub>/` and the [`NEAR_DATASET_DIR`] above it when they are empty now, as the check's own end
/// does: they sit in the user's folder. Nothing for any other path (a work folder in the training
/// folder); a folder that is not empty stays (`remove_dir` refuses it).
fn remove_empty_near(removed: &Path) {
    let Some(sub) = removed.parent() else { return };
    let Some(base) = sub.parent() else { return };
    if base.file_name().is_some_and(|n| n == NEAR_DATASET_DIR) {
        let _ = std::fs::remove_dir(sub);
        let _ = std::fs::remove_dir(base);
    }
}

/// The part elsewhere of the work folder `w` ([`ELSEWHERE_FILE`]), when it names one that can only
/// be this job's: `<..>/.blue-onyx-prism-work/<w's sub>/<w's name>` (an absolute path; anything
/// else in the file is ignored, so the sweep never removes a folder a stray file names).
pub fn elsewhere_of(w: &CrashedWork) -> Option<PathBuf> {
    let text = std::fs::read_to_string(w.dir.join(ELSEWHERE_FILE)).ok()?;
    let far = PathBuf::from(text.trim());
    let sub = NEAR_WORK_DIRS.iter().find(|(_, k)| *k == w.kind)?.0;
    let name = far.file_name()?;
    let in_sub = far.parent()?;
    let base = in_sub.parent()?;
    let ok = far.is_absolute()
        && Some(name) == w.dir.file_name()
        && in_sub.file_name().is_some_and(|n| n == sub)
        && base.file_name().is_some_and(|n| n == NEAR_DATASET_DIR);
    ok.then_some(far)
}

/// Remove `far`, the part elsewhere of a crashed job's work folder, unless a running job holds
/// it. Whether it is gone (the work folder may go too).
fn sweep_elsewhere(far: &Path, why: &str, rep: &mut Report) -> bool {
    match busy::probe(far) {
        State::Live => {
            rep.kept
                .push(format!("{}: a running job holds it", far.display()));
            false
        }
        State::Crashed(claim) => {
            let gone = !far.exists() || remove_or_keep(far, why, rep);
            if gone {
                claim.finish();
                remove_empty_near(far);
            }
            gone
        }
        State::Ended => {
            let gone = !far.exists() || remove_or_keep(far, why, rep);
            if gone {
                remove_empty_near(far);
            }
            gone
        }
    }
}

/// Write the finished proposals of the crashed auto-label in `work` to their frames. Err (why the
/// folder must stay) when some could not be written.
fn recover_autolabel(work: &Path, config: &Config) -> Result<(), String> {
    if !work
        .join(crate::training::autolabel::job::PROPOSALS_FILE)
        .is_file()
    {
        return Ok(());
    }
    match crate::training::autolabel::job::recover_crashed(work, config) {
        Ok(r) if r.frames_failed == 0 => {
            tracing::info!(
                "storage: {}: wrote the {} finished frame(s) of a crashed auto-label to their \
                 label files ({} queued for review, {} gone since)",
                work.display(),
                r.frames_saved,
                r.queued,
                r.gone
            );
            Ok(())
        }
        Ok(r) => Err(format!(
            "{} of {} label files of a crashed auto-label could not be written (first: {}); \
             their proposals are kept. If the cause can be put right (disk space, the dataset \
             folder's permissions, a damaged file), the next sweep writes them; if not, delete the \
             folder by hand to drop them",
            r.frames_failed,
            r.frames_failed + r.frames_saved,
            r.first_error.as_deref().unwrap_or("unknown")
        )),
        Err(e) => Err(format!(
            "the finished frames of a crashed auto-label could not be written ({e:#}); they \
             are kept. If that can be put right, the next sweep writes them; if not, delete the \
             folder by hand to drop them"
        )),
    }
}
