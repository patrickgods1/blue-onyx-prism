//! The caps on frames that show the same place again and again: those with nothing but parked-spot
//! boxes ([`over_parked_cap`]) and those showing nothing but objects at static spots
//! ([`cap_static`]), with the sentences on the latter.

use super::{
    Frame, FrameRef, Frames, Options, PARKED_CAP, Stats, UNKNOWN, mapped_boxes, seeded_rank,
};
use crate::collect::labels::statics;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// The frames of `frames` to leave out so that at most [`PARKED_CAP`] of them stand for each parked
/// spot, seeded. A frame with several spots stays while one of them has room, and counts for each.
pub(super) fn over_parked_cap(frames: Vec<(u64, FrameRef, &[String])>) -> BTreeSet<FrameRef> {
    let mut frames = frames;
    frames.sort_by_key(|(rank, r, _)| (*rank, *r));
    let mut kept: BTreeMap<&str, usize> = BTreeMap::new();
    let mut over = BTreeSet::new();
    for (_, r, spots) in frames {
        let room = spots
            .iter()
            .any(|s| kept.get(s.as_str()).copied().unwrap_or(0) < PARKED_CAP);
        if room {
            for s in spots {
                *kept.entry(s).or_default() += 1;
            }
        } else {
            over.insert(r);
        }
    }
    over
}

/// One quota of the static cap: a static spot of a plan's train / valid pool and one class of the
/// boxes at it, with frames showing nothing but static objects ([`Stats::static_caps`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StaticCap {
    /// [`statics::Spot::id`]: one spot has one entry per class of the boxes at it.
    pub id: String,
    pub camera: String,
    /// The class (the run's) of this quota: frames whose box at the spot is of it.
    pub label: String,
    /// Frames of the pool showing nothing but static objects with a box of `label` at the spot.
    pub frames: usize,
    /// Of those, frames kept (more than the cap when frames kept for another quota count here
    /// too; never fewer than the cap or `frames`, whichever is smaller).
    pub kept: usize,
}

/// A quota of the static cap: (spot id, class).
type CapKey = (String, String);

/// A pool frame showing nothing but objects at static spots.
struct StaticFrame<'a> {
    r: FrameRef,
    /// [`frame_key`].
    ///
    /// [`frame_key`]: super::frame_key
    key: String,
    scene: &'a str,
    day: &'a str,
    /// The (spot, class of its box there) quotas its boxes count toward, sorted, each once.
    spots: Vec<CapKey>,
}

/// The key that orders a frame of a quota for the static cap: (round within its (scene, day)
/// group, the day's place among the scene's days, the scene's place, the frame's rank, its key).
type StaticKey = (usize, usize, usize, u64, String);

/// The frames of `frames` to leave out so that at most `cap` of them stand for each (static spot,
/// class) quota, and per quota (frames, kept). Each class at a place has a quota of its own, so a
/// pickup labelled `truck` on two days at a car's place keeps its frames whatever the car's
/// number. Chosen for variety: per quota, round-robin over its (scene, day) groups (the first
/// frame of every group before the second of any), the scenes alternating (seeded order of scenes,
/// then of each scene's days, then of each group's frames). A frame with several quotas is placed
/// by its best key over them and kept while any of them is under the cap; it then counts toward
/// all of them, so a quota whose frames also show a fuller one can end over the cap. Every quota
/// keeps at least `min(cap, its frames)`: each of its frames is looked at while it is under the
/// cap, and kept then.
fn over_static_cap(
    frames: &[StaticFrame<'_>],
    cap: usize,
    seed: u64,
) -> (BTreeSet<FrameRef>, BTreeMap<CapKey, (usize, usize)>) {
    let mut by_spot: BTreeMap<&CapKey, Vec<usize>> = BTreeMap::new();
    for (i, f) in frames.iter().enumerate() {
        for s in &f.spots {
            by_spot.entry(s).or_default().push(i);
        }
    }
    let at = |i: usize| frames.get(i);
    let mut best: BTreeMap<usize, StaticKey> = BTreeMap::new();
    for (key, idx) in &by_spot {
        let spot = format!("{}#{}", key.0, key.1);
        let mut scenes: Vec<&str> = idx.iter().filter_map(|&i| at(i)).map(|f| f.scene).collect();
        scenes.sort_unstable();
        scenes.dedup();
        scenes.sort_by_key(|s| (seeded_rank(seed, &format!("static-scene:{s}")), *s));
        let mut groups: BTreeMap<(&str, &str), Vec<usize>> = BTreeMap::new();
        for &i in idx {
            if let Some(f) = at(i) {
                groups.entry((f.scene, f.day)).or_default().push(i);
            }
        }
        let mut day_round: BTreeMap<(&str, &str), usize> = BTreeMap::new();
        for scene in &scenes {
            let mut days: Vec<&str> = groups
                .keys()
                .filter(|(s, _)| s == scene)
                .map(|(_, d)| *d)
                .collect();
            days.sort_by_key(|d| {
                (
                    seeded_rank(seed, &format!("static-day:{spot}/{scene}/{d}")),
                    *d,
                )
            });
            for (n, d) in days.into_iter().enumerate() {
                day_round.insert((scene, d), n);
            }
        }
        for (g, mut list) in groups {
            let frame_rank = |i: &usize| at(*i).map_or(0, |f| seeded_rank(seed, &f.key));
            list.sort_by_key(|i| (frame_rank(i), at(*i).map(|f| f.key.clone())));
            let scene_pos = scenes.iter().position(|s| *s == g.0).unwrap_or(0);
            let day_pos = day_round.get(&g).copied().unwrap_or(0);
            for (round, i) in list.into_iter().enumerate() {
                let Some(f) = at(i) else { continue };
                let k: StaticKey = (
                    round,
                    day_pos,
                    scene_pos,
                    seeded_rank(seed, &f.key),
                    f.key.clone(),
                );
                match best.get(&i) {
                    Some(b) if *b <= k => {}
                    _ => {
                        best.insert(i, k);
                    }
                }
            }
        }
    }
    let mut order: Vec<(StaticKey, FrameRef, usize)> = best
        .into_iter()
        .filter_map(|(i, k)| at(i).map(|f| (k, f.r, i)))
        .collect();
    order.sort();
    let mut counts: BTreeMap<CapKey, (usize, usize)> = by_spot
        .iter()
        .map(|(s, idx)| ((*s).clone(), (idx.len(), 0)))
        .collect();
    let mut over = BTreeSet::new();
    for (_, r, i) in order {
        let Some(f) = at(i) else { continue };
        let room = f
            .spots
            .iter()
            .any(|s| counts.get(s).is_some_and(|(_, kept)| *kept < cap));
        if room {
            for s in &f.spots {
                if let Some((_, kept)) = counts.get_mut(s) {
                    *kept += 1;
                }
            }
        } else {
            over.insert(r);
        }
    }
    (over, counts)
}

/// The boxes of `f` in the run's classes as `(class, normalised [x0, y0, x1, y1])`.
fn static_boxes<'a>(
    f: &'a Frame,
    opts: &'a Options,
    classes: &'a [String],
) -> impl Iterator<Item = (&'a str, [f32; 4])> + 'a {
    mapped_boxes(f, opts, classes).filter_map(move |(i, b)| {
        let c = classes.get(i)?;
        let (hw, hh) = (b.w / 2.0, b.h / 2.0);
        Some((c.as_str(), [b.cx - hw, b.cy - hh, b.cx + hw, b.cy + hh]))
    })
}

/// The scene of a frame for the static cap's groups.
fn scene_name(f: &Frame) -> &str {
    f.scene.as_deref().unwrap_or(UNKNOWN)
}

/// The static cap's sentence for a pre-flight and `train prepare`: how many frames showing nothing
/// but static objects were left out, of how many spots, and the largest; None when none were.
pub fn static_cap_note(stats: &Stats, cap: Option<usize>) -> Option<String> {
    if stats.static_capped == 0 {
        return None;
    }
    let capped: Vec<&StaticCap> = stats
        .static_caps
        .iter()
        .filter(|s| s.frames > s.kept)
        .collect();
    let spots: BTreeSet<&str> = capped.iter().map(|s| s.id.as_str()).collect();
    let largest: Vec<String> = capped
        .iter()
        .take(3)
        .map(|s| {
            format!(
                "a {} on camera {} ({} frames, {} kept)",
                s.label, s.camera, s.frames, s.kept
            )
        })
        .collect();
    Some(format!(
        "{} frame(s) showing nothing but objects parked at {} static spot(s) were left out (at \
         most {} kept per spot and class, across scenes and days); the largest: {}. Set \
         training.static_cap to 0 (or --static-cap 0) to keep them all",
        stats.static_capped,
        spots.len(),
        cap.unwrap_or(PARKED_CAP),
        largest.join("; ")
    ))
}

/// What the warnings of class `class` (few or no training boxes) add when the static cap left out
/// frames with its boxes ([`Stats::static_capped_boxes`]); None when it took none.
pub fn static_cap_clause(stats: &Stats, class: &str) -> Option<String> {
    let n = stats
        .static_capped_boxes
        .get(class)
        .copied()
        .filter(|n| *n > 0)?;
    Some(format!(
        "the static cap left out {n} box(es) of it on frames showing nothing but parked objects \
         (set training.static_cap to 0, or --static-cap 0, to keep them)"
    ))
}

/// The pre-flight's note of a run with the static cap on whose classes can form no static spot
/// ([`statics::may_be_static`]: a class renamed into a custom merged name such as `vehicle` is
/// none), so the cap leaves nothing out; None otherwise.
pub fn static_cap_idle_note(classes: &[String], cap: Option<usize>) -> Option<String> {
    if cap.is_none_or(|c| c == 0) || classes.iter().any(|c| statics::may_be_static(c)) {
        return None;
    }
    Some(format!(
        "The static cap is on, but no class of this run ({}) is one parked objects are found for: \
         only vehicle classes (car, truck, bus, ...) and other inanimate COCO classes form static \
         spots, so a class renamed into a name of its own (such as 'vehicle') is never capped. \
         Keep the COCO names to cap frames of parked objects",
        classes.join(", ")
    ))
}

/// Step 5's static cap at `cap`, on the positive frames `pos` the parked cap left. The spots are
/// found by geometry over the whole train / valid `pool`'s own review frames (exports of any
/// version are capped): also the frames the parked cap took out, which are looks at the place
/// like any other, and the frames with only untrained labels (their boxes are not the run's, so
/// they give no observation). Only frames whose every box of the run's classes lies at a spot are
/// capped, per (spot, class of the box there).
///
/// Returns the frames of `pos` over the cap and sets the static counts of `stats`.
pub(super) fn cap_static(
    frames: Frames<'_>,
    pool: &[FrameRef],
    pos: &[FrameRef],
    cap: usize,
    opts: &Options,
    classes: &[String],
    stats: &mut Stats,
) -> BTreeSet<FrameRef> {
    let own = |r: &FrameRef| -> Option<&Frame> {
        frames
            .sources
            .get(r.0)
            .filter(|s| s.public.is_none())
            .and_then(|s| s.frames.get(r.1))
            .filter(|f| f.camera != UNKNOWN)
    };
    let table = statics::Table::build(pool.iter().flat_map(|r| {
        let key = frames.key(*r);
        own(r).into_iter().flat_map(move |f| {
            let key = key.clone();
            static_boxes(f, opts, classes).map(move |(c, bbox)| statics::Obs {
                camera: f.camera.clone(),
                frame: key.clone(),
                day: f.day.clone(),
                scene: scene_name(f).to_string(),
                label: c.to_string(),
                bbox,
            })
        })
    }));
    let candidates: Vec<StaticFrame<'_>> = pos
        .iter()
        .filter_map(|r| {
            let f = own(r)?;
            let mut keys: BTreeSet<CapKey> = BTreeSet::new();
            for (class, b) in static_boxes(f, opts, classes) {
                let s = table.spot_at(&f.camera, class, &b)?;
                keys.insert((s.id.clone(), class.to_string()));
            }
            (!keys.is_empty()).then(|| StaticFrame {
                r: *r,
                key: frames.key(*r),
                scene: scene_name(f),
                day: &f.day,
                spots: keys.into_iter().collect(),
            })
        })
        .collect();
    let (over, counts) = over_static_cap(&candidates, cap, opts.seed);
    stats.static_capped = over.len();
    stats.static_spots = table.len();
    for r in &over {
        if let Some(f) = frames.frame(*r) {
            for (i, _) in mapped_boxes(f, opts, classes) {
                if let Some(c) = classes.get(i) {
                    *stats.static_capped_boxes.entry(c.clone()).or_default() += 1;
                }
            }
        }
    }
    let mut caps: Vec<StaticCap> = counts
        .into_iter()
        .filter_map(|((id, class), (n, kept))| {
            let s = table.get(&id)?;
            Some(StaticCap {
                camera: s.camera.clone(),
                label: class,
                id,
                frames: n,
                kept,
            })
        })
        .collect();
    caps.sort_by(|a, b| {
        b.frames
            .cmp(&a.frames)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.label.cmp(&b.label))
    });
    stats.static_caps = caps;
    over
}
