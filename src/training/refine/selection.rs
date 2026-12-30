//! The frames of a check ([`select`]): one label snapshot of the reviewed frames, their folds, the
//! training boxes per class, the open suggestions the check replaces and the static spots
//! ([`Selected`]).

use super::report::LeftOut;
use super::request::RefineFrames;
use super::{folds, judge, write};
use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::export::{self, ClassFilter, ExportFrame, Selection, SplitConfig};
use crate::collect::labels::statics;
use std::collections::BTreeMap;
use std::path::Path;

/// Fewest selected frames a check runs on: each fold model trains on the others, and fewer frames
/// teach it too little for its misses to say anything about the labels.
pub const MIN_FRAMES: usize = 40;
/// Seed of the fold assignment: fixed, so a rerun over the same frames uses the same folds.
pub const FOLD_SEED: u64 = 0;

/// What a check selects: one label snapshot for every fold.
#[derive(Debug, Default)]
pub struct Selected {
    /// The frames to check, in the export's order.
    pub frames: Vec<ExportFrame>,
    pub left_out: LeftOut,
    /// Frames per (camera, day).
    pub groups: BTreeMap<folds::Group, usize>,
    /// The fold (0-based) of each group; empty when refused.
    pub folds: BTreeMap<folds::Group, usize>,
    /// Folds after lowering to the groups.
    pub k: usize,
    /// Training boxes per wanted class (the list's spelling), ignore regions left out.
    pub class_boxes: BTreeMap<String, usize>,
    /// What the selection could not look at, beyond the per-frame counts of `left_out`.
    pub warnings: Vec<String>,
    /// Why a check would not run on this; None = it can.
    pub refused: Option<String>,
    /// Open suggestions of the folds' kinds a check of these frames replaces, the open `tighten`
    /// a check with the closer look may replace, and the frames holding them ([`open_to_replace`]).
    pub open: OpenCounts,
    /// The static spots of `frames` ([`spot_table`]): made once from this label snapshot, every
    /// fold's judge uses it ([`judge::Context::spots`]).
    pub spots: statics::Table,
}

/// The static spots of a check's `frames`, per camera ([`statics::observations`]: the training
/// boxes of wanted classes that are no ignore region, normalised; [`statics::Table::build`]).
pub fn spot_table(frames: &[ExportFrame], wanted: &Wanted<'_>) -> statics::Table {
    statics::Table::build(statics::observations(frames, wanted))
}

/// The open suggestions on a check's frames that it replaces ([`open_to_replace`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct OpenCounts {
    /// Of the kinds the folds write ([`write::KINDS`]): every one is replaced.
    pub folds: usize,
    /// Frames holding them.
    pub fold_frames: usize,
    /// Open `tighten`: a check with the closer look replaces those of the labels it answers, at
    /// most all of them (which, only the look knows).
    pub tightens: usize,
    /// Frames holding either.
    pub any_frames: usize,
}

impl OpenCounts {
    /// (open suggestions of the folds' kinds, open `tighten` the check may replace, frames holding
    /// them) of a check with the closer look (`look`) or without (no `tighten` is touched).
    pub fn for_check(&self, look: bool) -> (usize, usize, usize) {
        if look {
            (self.folds, self.tightens, self.any_frames)
        } else {
            (self.folds, 0, self.fold_frames)
        }
    }
}

/// The open suggestions a check of `frames` replaces, and the frames holding them: unanswered
/// ones that a reviewer would see now ([`crate::collect::labels::refine::live`] with `wanted`, as
/// the check and the Review tab judge them) of the kinds the folds write ([`write::KINDS`]), and the open `tighten` a check
/// with the closer look may replace. Stale ones are replaced too but nobody sees them, so they are
/// not counted.
pub fn open_to_replace(frames: &[ExportFrame], wanted: &Wanted<'_>) -> OpenCounts {
    let mut out = OpenCounts::default();
    for f in frames {
        let live = crate::collect::labels::refine::live(&f.labels, Some(wanted));
        let folds = live
            .iter()
            .filter(|l| write::KINDS.contains(&l.suggestion.kind))
            .count();
        let tightens = live
            .iter()
            .filter(|l| write::TIGHTEN_KINDS.contains(&l.suggestion.kind))
            .count();
        out.folds += folds;
        out.fold_frames += usize::from(folds > 0);
        out.tightens += tightens;
        out.any_frames += usize::from(folds + tightens > 0);
    }
    out
}

/// Most selection warnings kept in a report.
const MAX_WARNINGS: usize = 20;

/// The export selection's counts of what it left out into `left_out` (with the first
/// [`MAX_WARNINGS`] sentences of the unreadable frames), and the first [`MAX_WARNINGS`] of its
/// warnings but those of the frames counted as pending, off the class list or unreadable
/// ([`Selection::other_warnings`]).
fn sort_warnings(sel: &Selection, left_out: &mut LeftOut) -> Vec<String> {
    left_out.pending = sel.pending;
    left_out.off_class_list = sel.off_class_list;
    left_out.unreadable = sel.unreadable_frames;
    left_out.unreadable_files = sel.unreadable.iter().take(MAX_WARNINGS).cloned().collect();
    left_out.lost = sel.lost_frames;
    left_out.unreadable_folders = sel.unreadable_folders;
    sel.other_warnings
        .iter()
        .take(MAX_WARNINGS)
        .cloned()
        .collect()
}

/// Training boxes per wanted class (the list's spelling) of `frames`, ignore regions left out: with
/// the frames a fold model trains on, what [`judge::Context::class_boxes`] holds for it. The boxes
/// under the size floor count: the fold exports apply no floor, so the fold models train on them.
pub fn class_boxes<'a>(
    frames: impl IntoIterator<Item = &'a ExportFrame>,
    wanted: &Wanted<'_>,
) -> BTreeMap<String, usize> {
    let mut out = BTreeMap::new();
    for f in frames {
        for b in f.labels.training().filter(|b| !b.is_ignore()) {
            if let Some(c) = wanted.class_of(&b.label) {
                *out.entry(c.to_string()).or_default() += 1;
            }
        }
    }
    out
}

impl Selected {
    /// The frames of fold `i` (0-based): (held out, trained on), in the selection's order.
    pub fn fold_frames(&self, i: usize) -> (Vec<&ExportFrame>, Vec<&ExportFrame>) {
        self.frames.iter().partition(|f| {
            self.folds
                .get(&(f.rel.camera.clone(), f.rel.date.clone()))
                .is_some_and(|&k| k == i)
        })
    }

    /// What the selection's folds warn about (the preview and the report say it before any fold
    /// runs):
    ///
    /// - a fold whose model trains on clearly fewer frames than the fold holds out (under 90% of
    ///   them; two even folds differ by a frame and are no warning): a camera day that large
    ///   dominates the check, its fold model learns from less than it is asked about, so its
    ///   misses say more about the model than about the labels;
    /// - a class with [`judge::MIN_CLASS_BOXES`] training boxes or more in the selection but fewer
    ///   in what a fold model trains on: that fold's labels of it get no `verify`.
    pub fn fold_warnings(&self, classes: &[String], hidden: &[String]) -> Vec<String> {
        let wanted = Wanted { classes, hidden };
        let mut out = Vec::new();
        for i in 0..self.k {
            let n = i + 1;
            let (held, train) = self.fold_frames(i);
            if train.len() * 10 < held.len() * 9 {
                out.push(format!(
                    "fold {n} of {k} holds out {h} frames and its model trains on only {t}: a \
                     camera day this large dominates the check, and what its model misses says \
                     more about the model than about the labels; review frames of other camera \
                     days to balance it",
                    k = self.k,
                    h = held.len(),
                    t = train.len(),
                ));
            }
            let fold = class_boxes(train, &wanted);
            let rare: Vec<String> = self
                .class_boxes
                .iter()
                .filter(|(_, all)| **all >= judge::MIN_CLASS_BOXES)
                .filter_map(|(c, _)| {
                    let k = fold.get(c).copied().unwrap_or(0);
                    (k < judge::MIN_CLASS_BOXES).then(|| format!("{c} ({k})"))
                })
                .collect();
            if !rare.is_empty() {
                out.push(format!(
                    "fold {n} of {k} trains on fewer than {min} boxes of {list}: its frames' \
                     labels of these classes get no verify suggestion",
                    k = self.k,
                    min = judge::MIN_CLASS_BOXES,
                    list = rare.join(", "),
                ));
            }
        }
        out
    }
}

/// Select the frames of a check of `dataset_dir` (read only) and fold them. No size floor goes on
/// the frames ([`ExportFrame::floor`]): the fold exports apply none, so the fold models train on
/// every label; only the judge treats boxes under the floor as ignore regions.
pub fn select(
    dataset_dir: &Path,
    classes: &[String],
    hidden: &[String],
    filter: &RefineFrames,
    k: usize,
    min_frames: usize,
) -> Selected {
    select_parts(dataset_dir, classes, hidden, filter, k, min_frames).0
}

/// [`select`], and the exportable reviewed frames its frame filter left out (a quick check asks
/// whether its model's lists name any frame of the folder at all, filter or not).
pub(crate) fn select_parts(
    dataset_dir: &Path,
    classes: &[String],
    hidden: &[String],
    filter: &RefineFrames,
    k: usize,
    min_frames: usize,
) -> (Selected, Vec<ExportFrame>) {
    let sel = export::reviewed_frames_filtered(
        dataset_dir,
        classes,
        &SplitConfig::default(),
        &ClassFilter::default(),
    );
    let mut out = Selected::default();
    out.warnings = sort_warnings(&sel, &mut out.left_out);
    let (frames, filtered): (Vec<ExportFrame>, Vec<ExportFrame>) =
        sel.frames.into_iter().partition(|f| filter.keeps(f));
    out.left_out.filtered = filtered.len();
    out.frames = frames;
    let wanted = Wanted { classes, hidden };
    for f in &out.frames {
        *out.groups
            .entry((f.rel.camera.clone(), f.rel.date.clone()))
            .or_default() += 1;
    }
    out.class_boxes = class_boxes(&out.frames, &wanted);
    out.open = open_to_replace(&out.frames, &wanted);
    out.spots = spot_table(&out.frames, &wanted);
    // Folded even when refused below, so a preview shows what a check would do.
    match folds::assign(&out.groups, k, FOLD_SEED) {
        Ok(f) => {
            out.k = folds::effective_folds(k, out.groups.len());
            out.folds = f;
        }
        Err(e) => out.refused = Some(format!("{e:#}")),
    }
    if out.frames.len() < min_frames {
        out.refused = Some(format!(
            "the refine check needs at least {min_frames} reviewed frames that can be exported, \
             and {} has {} ({} left out: {} with pending boxes, {} with labels off the class list, \
             {} by the frame filter); review more frames on the Review tab first",
            dataset_dir.display(),
            out.frames.len(),
            out.left_out.frames(),
            out.left_out.pending,
            out.left_out.off_class_list,
            out.left_out.filtered,
        ));
    }
    (out, filtered)
}
