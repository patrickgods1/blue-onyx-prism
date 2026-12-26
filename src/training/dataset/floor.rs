//! The exports' size floors at the run's input: the regions a run can learn there are boxes again
//! ([`restore_floor`], [`at_run_input`]), and what the plan says about the floors
//! ([`floor_warnings`], [`restored_note`]).

use super::{FrameRef, Options, Plan, Source, Stats, YoloBox};
use crate::collect::labels::SizeFloor;
use std::collections::{BTreeMap, BTreeSet};

/// A YOLO box's short side at a model input of `input` pixels: `min(w, h) * input` on its numbers
/// normalised to the image, the size floor's measure ([`crate::collect::labels::under_floor`]).
fn short_at(b: &YoloBox, input: u32) -> f32 {
    b.w.min(b.h) * input as f32
}

/// The sources as a run at its input size trains on them ([`restore_floor`]), and the labels given
/// back per frame.
pub(super) struct AtInput {
    pub(super) sources: Vec<Source>,
    pub(super) restored: BTreeMap<FrameRef, Vec<String>>,
}

/// Every size floor region ([`Frame::floor_regions`]) of a frame not in `heldout`, judged again at
/// the run's input ([`Options::imgsz`]) when that is larger than the input its export's floor was
/// applied at ([`Source::size_floor`]): a region that is not under the floor's `px` there is given
/// back as an ordinary box of its label (mapped through the run's classes later, like any box). The
/// held-out frames keep theirs, so the held-out set and its fingerprint do not change. None when
/// nothing is given back (no input size, no floor, no larger input, nothing over the floor there).
///
/// [`Frame::floor_regions`]: super::Frame::floor_regions
pub(super) fn restore_floor(
    sources: &[Source],
    heldout: &BTreeSet<FrameRef>,
    opts: &Options,
) -> Option<AtInput> {
    let imgsz = opts.imgsz?;
    let mut copy: Option<Vec<Source>> = None;
    let mut restored: BTreeMap<FrameRef, Vec<String>> = BTreeMap::new();
    for (si, s) in sources.iter().enumerate() {
        let Some(floor) = s
            .size_floor
            .filter(|f| s.public.is_none() && f.is_on() && imgsz > f.input)
        else {
            continue;
        };
        for (fi, f) in s.frames.iter().enumerate() {
            if f.floor_regions.is_empty() || heldout.contains(&(si, fi)) {
                continue;
            }
            let back: BTreeSet<usize> = f
                .floor_regions
                .iter()
                .copied()
                .filter(|&i| {
                    f.ignore
                        .get(i)
                        .is_some_and(|b| short_at(b, imgsz) >= floor.px)
                })
                .collect();
            if back.is_empty() {
                continue;
            }
            let mut g = f.clone();
            g.ignore.clear();
            g.floor_regions.clear();
            let mut labels = Vec::new();
            for (i, b) in f.ignore.iter().enumerate() {
                if back.contains(&i) {
                    labels.push(b.class.clone());
                    g.boxes.push(b.clone());
                } else {
                    if f.floor_regions.contains(&i) {
                        g.floor_regions.push(g.ignore.len());
                    }
                    g.ignore.push(b.clone());
                }
            }
            let all = copy.get_or_insert_with(|| sources.to_vec());
            if let Some(slot) = all.get_mut(si).and_then(|s| s.frames.get_mut(fi)) {
                *slot = g;
                restored.insert((si, fi), labels);
            }
        }
    }
    copy.map(|sources| AtInput { sources, restored })
}

/// `sources` as a run of `plan` trains on them: [`restore_floor`] for the plan's held-out set, as
/// [`plan`] itself did. What [`write`] and the pre-flight report read.
///
/// [`plan`]: super::plan()
/// [`write`]: super::write()
pub fn at_run_input<'a>(
    sources: &'a [Source],
    plan: &Plan,
    opts: &Options,
) -> std::borrow::Cow<'a, [Source]> {
    let held: BTreeSet<FrameRef> = plan.heldout.iter().copied().collect();
    match restore_floor(sources, &held, opts) {
        Some(a) => std::borrow::Cow::Owned(a.sources),
        None => std::borrow::Cow::Borrowed(sources),
    }
}

/// A size floor in words: `10 px at 384`, or `no size floor`.
fn floor_words(f: Option<SizeFloor>) -> String {
    f.map_or_else(
        || "no size floor".to_string(),
        |f| format!("{} px at {}", f.px, f.input),
    )
}

/// What the plan says about the size floors of the exports ([`Source::size_floor`]): exports made
/// with different floors (an object one leaves out, another trains on), an export whose floor is
/// not the current one ([`Options::size_floor`]; made before it was set, or with another), and an
/// export floor applied at another input than the run's ([`Options::imgsz`]): unknown, or smaller,
/// where the boxes the run cannot learn are still labels (a larger one is [`restore_floor`]'s).
/// `heldout`: the held-out frames, whose labels are not counted.
pub(super) fn floor_warnings(
    sources: &[Source],
    heldout: &BTreeSet<FrameRef>,
    opts: &Options,
) -> Vec<String> {
    let mut out = Vec::new();
    let own: Vec<(usize, &Source)> = sources
        .iter()
        .enumerate()
        .filter(|(_, s)| s.public.is_none())
        .collect();
    let floors: Vec<Option<SizeFloor>> = own.iter().map(|(_, s)| s.size_floor).collect();
    if floors.iter().any(|f| Some(f) != floors.first()) {
        let list: Vec<String> = own
            .iter()
            .map(|(_, s)| format!("{} ({})", s.dir.display(), floor_words(s.size_floor)))
            .collect();
        out.push(format!(
            "the exports were made with different size floors: {}. An object one of them leaves \
             out as too small trains as a label from another (and a frame in two exports keeps \
             the first one's copy); export them again with the current floor",
            list.join(", ")
        ));
    }
    if let Some(now) = opts.size_floor.filter(SizeFloor::is_on) {
        for (_, s) in &own {
            match s.size_floor {
                None => out.push(format!(
                    "{} was exported without a size floor (before it was set, or by an older \
                     version), so its objects under {} still train as labels; export again to \
                     apply the floor",
                    s.dir.display(),
                    floor_words(Some(now))
                )),
                Some(f) if f != now => out.push(format!(
                    "{} was exported with a size floor of {}, and the current floor is {}; export \
                     again to apply the current one",
                    s.dir.display(),
                    floor_words(Some(f)),
                    floor_words(Some(now))
                )),
                Some(_) => {}
            }
        }
    }
    for (si, s) in &own {
        let Some(floor) = s.size_floor.filter(SizeFloor::is_on) else {
            continue;
        };
        match opts.imgsz {
            None => {
                let regions: usize = s.frames.iter().map(|f| f.floor_regions.len()).sum();
                if regions > 0 {
                    out.push(format!(
                        "{} left out {regions} object(s) under its size floor ({}), and this plan \
                         does not know the size the run trains at: at a larger input some of them \
                         could be learned, at a smaller one some labels are too small for it. A \
                         run of a model judges them at its own input",
                        s.dir.display(),
                        floor_words(Some(floor))
                    ));
                }
            }
            Some(n) if n < floor.input => {
                let small = s
                    .frames
                    .iter()
                    .enumerate()
                    .filter(|(fi, _)| !heldout.contains(&(*si, *fi)))
                    .flat_map(|(_, f)| &f.boxes)
                    .filter(|b| short_at(b, n) < floor.px)
                    .count();
                out.push(format!(
                    "this run trains at {n} px, but the size floor of {} was applied at {}: \
                     objects of {:.1} to {} px at this run's input are still labels ({small} on \
                     its training frames), though it cannot learn them; export again with the \
                     floor's input set to {n}",
                    s.dir.display(),
                    floor.input,
                    floor.px * n as f32 / floor.input as f32,
                    floor.px,
                ));
            }
            Some(_) => {}
        }
    }
    out
}

/// The plan's sentence on the size floor regions given back at the run's input
/// ([`Stats::floor_restored`]); None when there are none.
pub(super) fn restored_note(s: &Stats, sources: &[Source], opts: &Options) -> Option<String> {
    let n: usize = s.floor_restored.values().sum();
    if n == 0 {
        return None;
    }
    let floors: BTreeSet<String> = sources
        .iter()
        .filter_map(|x| x.size_floor)
        .map(|f| floor_words(Some(f)))
        .collect();
    let per: Vec<String> = s
        .floor_restored
        .iter()
        .map(|(c, k)| format!("{c} {k}"))
        .collect();
    Some(format!(
        "{n} object(s) the export's size floor ({}) left out are not under it at this run's {} px \
         input, so they train as labels again ({}); the held-out frames keep them as ignore \
         regions, so the benchmark is the export's",
        floors.into_iter().collect::<Vec<_>>().join(", "),
        opts.imgsz.unwrap_or_default(),
        per.join(", ")
    ))
}
