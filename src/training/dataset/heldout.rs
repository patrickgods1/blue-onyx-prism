//! Which frames are held out, by whole camera days ([`split_heldout`]): the copies of a frame that
//! several exports hold ([`without_duplicates`]), the days the exports disagree about
//! ([`disputed_days`]) and the held-out set's fingerprint ([`fingerprint`]).

use super::{
    DisputedDay, Frame, FrameRef, Frames, Options, Plan, SCENES, Source, SplitHint, UNKNOWN,
    file_name, group_key, seeded_rank, share_of, stem,
};
use crate::collect::labels::export::export_when;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Most camera days the plan's warnings on frozen and on disputed held-out days name.
const FROZEN_LISTED: usize = 10;

/// What identifies a frame across review exports: its flat name (`<scene>.<camera>.<date>.<stem>`,
/// [`crate::collect::labels::export::flat_name`]), the one thing of the frame's path that survives
/// into every export; the stem holds the capture time and an id. Any other name says nothing (two
/// folders may well both hold `0001.jpg`): None, never a duplicate.
fn frame_identity(f: &Frame) -> Option<String> {
    let stem = stem(&f.image);
    let parts: Vec<&str> = stem.split('.').collect();
    match parts.as_slice() {
        [scene, _, _, _] if SCENES.contains(scene) => Some(file_name(&f.image)),
        _ => None,
    }
}

/// `review` without the copies of a frame several sources hold, and how many went. A held-out copy
/// wins (else the frame would train and be measured on); among equals the first source does.
pub(super) fn without_duplicates(
    sources: &[Source],
    review: Vec<FrameRef>,
) -> (Vec<FrameRef>, usize) {
    let frame = |r: FrameRef| sources.get(r.0).and_then(|s| s.frames.get(r.1));
    let mut keep: BTreeMap<String, FrameRef> = BTreeMap::new();
    for &r in &review {
        let Some(id) = frame(r).and_then(frame_identity) else {
            continue;
        };
        let held = |r: FrameRef| frame(r).is_some_and(|f| f.split == SplitHint::Heldout);
        match keep.get_mut(&id) {
            Some(kept) => {
                if held(r) && !held(*kept) {
                    *kept = r;
                }
            }
            None => {
                keep.insert(id, r);
            }
        }
    }
    let before = review.len();
    let out: Vec<FrameRef> = review
        .into_iter()
        .filter(|&r| match frame(r).and_then(frame_identity) {
            Some(id) => keep.get(&id) == Some(&r),
            None => true,
        })
        .collect();
    let dropped = before - out.len();
    (out, dropped)
}

/// A held-out frame's part of [`Plan::heldout_fingerprint`]: `key`, then its ignore regions as
/// written (sorted, not mapped to the run's classes), so no regions = `key` alone.
fn heldout_key(key: String, f: &Frame) -> String {
    let mut regions: Vec<String> = f
        .ignore
        .iter()
        .map(|b| format!("{} {:.6} {:.6} {:.6} {:.6}", b.class, b.cx, b.cy, b.w, b.h))
        .collect();
    regions.sort_unstable();
    regions.iter().fold(key, |k, r| format!("{k}\t{r}"))
}

/// Hex SHA-256 of `keys` sorted, one per line (the held-out set's identity; empty set = the hash
/// of nothing).
pub(super) fn fingerprint(keys: impl Iterator<Item = String>) -> String {
    use sha2::Digest;
    let mut keys: Vec<String> = keys.collect();
    keys.sort_unstable();
    let mut h = sha2::Sha256::new();
    for k in &keys {
        h.update(k.as_bytes());
        h.update(b"\n");
    }
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

/// The camera days the review exports disagree about: a frame held out in one export and a frame
/// that is not held out in another, with no export that has both that way (how one export splits a
/// day is that export's business). Asked of the frames left without duplicates (`review`), but a
/// copy that went still counts for its export, so the answer does not depend on the exports' order.
/// A folder ticked twice is one export. Frames of an [`UNKNOWN`] camera or day are never disputed.
fn disputed_days(frames: Frames<'_>, review: &[FrameRef]) -> Vec<DisputedDay> {
    let held = |f: &Frame| f.split == SplitHint::Heldout;
    let known = |f: &Frame| f.camera != UNKNOWN && f.day != UNKNOWN;
    // The usual run ends here: no day with frames on both sides and in several exports.
    #[derive(Default)]
    struct Sides {
        sources: BTreeSet<usize>,
        held: bool,
        open: bool,
    }
    let mut sides: BTreeMap<String, Sides> = BTreeMap::new();
    for &r in review {
        if let Some(f) = frames.frame(r).filter(|f| known(f)) {
            let s = sides.entry(group_key(f)).or_default();
            s.sources.insert(r.0);
            s.held |= held(f);
            s.open |= !held(f);
        }
    }
    sides.retain(|_, s| s.held && s.open && s.sources.len() > 1);
    if sides.is_empty() {
        return Vec::new();
    }
    // The exports with a copy of each frame of those days, by side.
    let own = |si: usize| -> usize {
        let dir = frames.sources.get(si).map(|s| &s.dir);
        frames
            .sources
            .iter()
            .position(|s| s.public.is_none() && Some(&s.dir) == dir)
            .unwrap_or(si)
    };
    let mut copies: BTreeMap<(String, bool), BTreeSet<usize>> = BTreeMap::new();
    for (si, s) in frames.sources.iter().enumerate() {
        if s.public.is_some() {
            continue;
        }
        for f in &s.frames {
            if let Some(id) = frame_identity(f).filter(|_| sides.contains_key(&group_key(f))) {
                copies.entry((id, held(f))).or_default().insert(own(si));
            }
        }
    }
    // Per day, the distinct sets of exports its held-out and its other frames are in.
    type Homes = BTreeSet<BTreeSet<usize>>;
    let mut homes: BTreeMap<String, (Homes, Homes)> = BTreeMap::new();
    for &r in review {
        let Some(f) = frames.frame(r).filter(|f| known(f)) else {
            continue;
        };
        let day = group_key(f);
        if !sides.contains_key(&day) {
            continue;
        }
        let at = frame_identity(f)
            .and_then(|id| copies.get(&(id, held(f))).cloned())
            .unwrap_or_else(|| [own(r.0)].into());
        let (testing, training) = homes.entry(day).or_default();
        if held(f) {
            testing.insert(at);
        } else {
            training.insert(at);
        }
    }
    homes
        .into_iter()
        .filter_map(|(day, (testing, training))| {
            let disputed = testing
                .iter()
                .any(|a| training.iter().any(|b| a.is_disjoint(b)));
            // Every export on a side, so that the frames that move are all accounted for.
            let exports = |side: Homes| -> Vec<usize> {
                side.into_iter()
                    .flatten()
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect()
            };
            disputed.then(|| DisputedDay {
                day,
                testing_in: exports(testing),
                training_in: exports(training),
            })
        })
        .collect()
}

/// An export as the pages name it ([`export_when`]: the time its folder is named by), with the
/// folder's name beside it: `2026-12-21 10:15 UTC [20261221T101500000Z]`; the path of a folder with
/// another name.
pub(super) fn export_name(dir: &Path) -> String {
    let name = file_name(dir);
    let when = export_when(&name);
    if when == name {
        dir.display().to_string()
    } else {
        format!("{when} [{name}]")
    }
}

/// `days` in words, those with the same exports together: `gate/2026-10-05, gate/2026-10-06 (for
/// testing in <export>, for training in <export>)`; at most [`FROZEN_LISTED`] days by name.
pub(super) fn disputed_words(sources: &[Source], days: &[DisputedDay]) -> String {
    let names = |v: &[usize]| -> String {
        v.iter()
            .filter_map(|&i| sources.get(i))
            .map(|s| export_name(&s.dir))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut groups: BTreeMap<(&[usize], &[usize]), Vec<&str>> = BTreeMap::new();
    for d in days {
        groups
            .entry((&d.testing_in, &d.training_in))
            .or_default()
            .push(&d.day);
    }
    let mut room = FROZEN_LISTED;
    let parts: Vec<String> = groups
        .into_iter()
        .map(|((testing, training), days)| {
            let shown = days.len().min(room);
            room -= shown;
            let more = days.len() - shown;
            let list = match (shown, more) {
                (_, 0) => days.join(", "),
                (0, _) => format!("{more} day(s)"),
                _ => format!(
                    "{} and {more} more",
                    days.iter()
                        .take(shown)
                        .copied()
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            };
            format!(
                "{list} (for testing in {}, for training in {})",
                names(testing),
                names(training)
            )
        })
        .collect();
    parts.join("; ")
}

/// Step 3: the held-out frames, from every review frame before the scene filter, so that runs
/// with other scene filters are benchmarked on the same frames (every scene). The sources' split
/// when it leaves both sides; else the same held-out share as a folder without a split: an export
/// of one camera day has nothing to split, and its one group goes all to train or (by its hash)
/// all to val. All held out stays as it is when public frames train. A camera day held out for
/// good (`heldout-days.json`) is held out whatever split its export gave it: an export older than
/// the day's listing has it in train. So is a day the exports disagree about ([`disputed_days`]).
///
/// Sets `p.heldout`, its fingerprint, `frozen_moved`, `disputed_moved`, `disputed_days` and
/// `heldout_groups`, and adds the step's warnings. Returns the review frames left for training and
/// validation, and whether the sources' split was used.
pub(super) fn split_heldout(
    frames: Frames<'_>,
    review: &[FrameRef],
    public: &[FrameRef],
    opts: &Options,
    p: &mut Plan,
) -> (Vec<FrameRef>, bool) {
    let frame = |r: FrameRef| frames.frame(r);
    let frozen = |r: FrameRef| {
        !opts.frozen_heldout.is_empty()
            && frame(r).is_some_and(|f| opts.frozen_heldout.contains(&group_key(f)))
    };
    let mut disputed = disputed_days(frames, review);
    let any_dispute = !disputed.is_empty();
    // A day that is both is reported as frozen.
    disputed.retain(|d| !opts.frozen_heldout.contains(&d.day));
    let disputed_keys: BTreeSet<String> = disputed.iter().map(|d| d.day.clone()).collect();
    p.stats.disputed_days = disputed;
    p.stats.disputed_moved = review
        .iter()
        .filter(|&&r| frame(r).is_some_and(|f| p.stats.moved_by_dispute(f)))
        .count();
    let closed = |r: FrameRef| {
        frozen(r)
            || (!disputed_keys.is_empty()
                && frame(r).is_some_and(|f| disputed_keys.contains(&group_key(f))))
    };
    let is_held =
        |r: FrameRef| frame(r).is_some_and(|f| f.split == SplitHint::Heldout) || closed(r);
    let hinted = review.iter().any(|&r| is_held(r))
        && (review.iter().any(|&r| !is_held(r)) || !public.is_empty());
    // Frames of a frozen or disputed day are held out on every path: also when the export's split
    // is not used (every review frame held out, or no held-out share), the share split below only
    // sees the other frames.
    let (closed_frames, open): (Vec<FrameRef>, Vec<FrameRef>) =
        review.iter().partition(|&&r| closed(r));
    let (pool, mut heldout): (Vec<FrameRef>, Vec<FrameRef>) = if hinted {
        review.iter().partition(|&&r| !is_held(r))
    } else if opts.heldout_share <= 0.0 || open.is_empty() {
        (open.clone(), Vec::new())
    } else {
        let mut groups: BTreeMap<String, Vec<FrameRef>> = BTreeMap::new();
        for &r in &open {
            if let Some(f) = frame(r) {
                groups.entry(group_key(f)).or_default().push(r);
            }
        }
        if groups.len() >= 2 {
            let mut keys: Vec<&String> = groups.keys().collect();
            keys.sort_by_key(|k| (seeded_rank(opts.seed, k), (*k).clone()));
            let want = share_of(open.len(), opts.heldout_share).max(1);
            let mut held = Vec::new();
            let mut held_groups = Vec::new();
            // Never hold out every group.
            for k in keys.iter().take(keys.len() - 1) {
                if held.len() >= want {
                    break;
                }
                held.extend(groups.get(*k).into_iter().flatten().copied());
                held_groups.push((*k).clone());
            }
            p.stats.heldout_groups = held_groups;
            let held_set: BTreeSet<FrameRef> = held.iter().copied().collect();
            let rest = open
                .iter()
                .copied()
                .filter(|r| !held_set.contains(r))
                .collect();
            (rest, held)
        } else if any_dispute {
            // The disputed days are the held-out set: the one day left is used whole for training
            // and validation, rather than on both sides.
            (open.clone(), Vec::new())
        } else {
            p.warnings.push(
                "every frame is from one camera on one day: the held-out frames are a share of \
                 that day, and frames of one day are similar, so the benchmark of this run reads \
                 better than the model is; review and export frames from more cameras or days \
                 for a fair measurement"
                    .into(),
            );
            let mut v = open.clone();
            v.sort_by_key(|r| seeded_rank(opts.seed, &frames.key(*r)));
            let n = share_of(v.len(), opts.heldout_share)
                .max(1)
                .min(v.len().saturating_sub(1));
            let held = v.split_off(v.len() - n);
            (v, held)
        }
    };
    if !hinted {
        heldout.extend(closed_frames.iter().copied());
    }
    // What a dispute did to the other days, also when every disputed day is held out for good. Runs
    // with days held out for good and no dispute say nothing here.
    let after = if !any_dispute {
        ""
    } else if !hinted && p.stats.heldout_groups.is_empty() {
        ". With these days held out, the exports' own split leaves nothing to train on, so every \
         other day is used for training and validation, also one an export held out (but none held \
         out for good)"
    } else if !hinted {
        ". With these days held out, the exports' own split leaves nothing to train on, so the \
         other days are split again, also those an export held out (but none held out for good)"
    } else if pool.is_empty() {
        ". With these days held out, no frame of your own is left to train on, only the public ones"
    } else {
        ""
    };
    if hinted || any_dispute {
        let moved: Vec<FrameRef> = review
            .iter()
            .copied()
            .filter(|&r| frozen(r) && frame(r).is_some_and(|f| f.split != SplitHint::Heldout))
            .collect();
        if !moved.is_empty() {
            let days: BTreeSet<String> = moved
                .iter()
                .filter_map(|&r| frame(r).map(group_key))
                .collect();
            p.stats.frozen_moved = moved.len();
            let more = days.len().saturating_sub(FROZEN_LISTED);
            let more = if more > 0 {
                format!(" and {more} more")
            } else {
                String::new()
            };
            p.warnings.push(format!(
                "{} frame(s) of {} camera day(s) held out for good ({}{more}) are in the train \
                 split of an older export: they are held out here, never trained on; export again \
                 so the export agrees{}",
                moved.len(),
                days.len(),
                days.iter()
                    .take(FROZEN_LISTED)
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", "),
                // Said once: with the disputed days, where there are any.
                if p.stats.disputed_moved > 0 {
                    ""
                } else {
                    after
                }
            ));
        }
    }
    if p.stats.disputed_moved > 0 {
        p.warnings.push(format!(
            "{} frame(s) of {} camera day(s) are used for testing only, because the exports \
             disagree about them: {}. Frames of one day are near copies, so training on some of \
             them would make the scores read too high. To train on these days, export again with \
             one split that has them in training, and leave out the exports it replaces{after}",
            p.stats.disputed_moved,
            p.stats.disputed_days.len(),
            disputed_words(frames.sources, &p.stats.disputed_days)
        ));
    }
    p.heldout = heldout;
    p.heldout.sort_unstable();
    p.heldout_fingerprint = fingerprint(p.heldout.iter().map(|&r| match frame(r) {
        Some(f) => heldout_key(frames.key(r), f),
        None => frames.key(r),
    }));
    if p.heldout.is_empty() {
        p.warnings.push(
            "no frame is held out: the trained model is not benchmarked on your own frames".into(),
        );
    }
    (pool, hinted)
}
