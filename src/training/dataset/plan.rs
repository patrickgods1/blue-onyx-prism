//! Step 2, plan ([`plan`]): which frames train, validate and are held out, and why. Its larger
//! steps are in `heldout`, `floor`, `caps`, `valid` and `balance`; the negatives and the warnings
//! per class are here.

use super::caps::{cap_static, over_parked_cap};
use super::floor::{floor_warnings, restore_floor, restored_note};
use super::heldout::{disputed_words, export_name, split_heldout, without_duplicates};
use super::{
    DisputedDay, Excluded, Frame, FrameRef, Frames, IgnoreMode, Options, PARKED_CAP, Plan, Source,
    Stats, UNKNOWN, YoloBox, balance, class_boxes, mapped_boxes, seeded_rank, static_cap_clause,
    valid,
};
use anyhow::{Result, bail};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The plan's sentence on the frames with ignore regions in [`IgnoreMode::Background`]: how many
/// train with an unlabelled object, and how many were left out and why; None when there were none.
pub fn background_warning(s: &Stats) -> Option<String> {
    if s.ignore_kept + s.ignore_only + s.ignore_valid_day == 0 {
        return None;
    }
    let mut parts = vec![format!(
        "{} training frame(s) show an unsure or too-small object and train with it unlabelled, as \
         background (no trainer can leave a region out of its loss; the other objects of the \
         frame still teach)",
        s.ignore_kept
    )];
    if s.ignore_only > 0 {
        parts.push(format!(
            "{} frame(s) with nothing else were left out: an image whose only object is unlabelled \
             would teach \"nothing here\" exactly where something is",
            s.ignore_only
        ));
    }
    if s.ignore_valid_day > 0 {
        parts.push(format!(
            "{} frame(s) of camera days used for validation were left out of both (validation \
             cannot ignore a region, and the day is validation's)",
            s.ignore_valid_day
        ));
    }
    Some(format!(
        "{}. Held-out frames keep them as ignore regions: detections there do not count. To leave \
         every such frame out instead, set training.ignore to drop-frame (--ignore drop-frame)",
        parts.join("; ")
    ))
}

/// What to do when the disputed days leave nothing to train on, in words. Each piece of advice was
/// tried by planning a run of it: the export to leave out, else the only one to use, for a run that
/// trains, and is measured unless no share is held out, on the most frames (the first on a tie);
/// else no export is named.
fn dispute_advice(sources: &[Source], opts: &Options, days: &[DisputedDay]) -> String {
    let exports: BTreeSet<usize> = days
        .iter()
        .flat_map(|d| d.testing_in.iter().chain(&d.training_in))
        .copied()
        .collect();
    // The involved export whose run trains most, of the runs that use the exports of
    // `uses(export, dir of the involved one)`, public sets always.
    let best = |uses: fn(&Path, &Path) -> bool| -> Option<&Path> {
        let mut best: Option<(usize, &Path)> = None;
        for dir in exports
            .iter()
            .filter_map(|&i| sources.get(i))
            .map(|s| s.dir.as_path())
        {
            let used: Vec<Source> = sources
                .iter()
                .filter(|s| s.public.is_some() || uses(&s.dir, dir))
                .cloned()
                .collect();
            let frames = plan_with(&used, opts, false)
                .ok()
                .filter(|p| !p.heldout.is_empty() || opts.heldout_share <= 0.0)
                .map_or(0, |p| p.train.len());
            if frames > best.map_or(0, |(n, _)| n) {
                best = Some((frames, dir));
            }
        }
        best.map(|(_, dir)| dir)
    };
    let again = "export again with one split that has these days in training, and leave out the \
                 exports it replaces";
    if let Some(dir) = best(|export, dir| export != dir) {
        format!(
            "Leave out {}: the run then trains on the other export(s). Or {again}",
            export_name(dir)
        )
    } else if let Some(dir) = best(|export, dir| export == dir) {
        format!(
            "Use only {}: the run then trains on its frames. Or {again}",
            export_name(dir)
        )
    } else {
        format!("Review frames of these classes from other camera days, or {again}")
    }
}

/// The negatives wanted for `positives` training frames at `negative_share` (clamped to 0..0.9):
/// about that share of the training pool.
pub(super) fn negatives_for(positives: usize, negative_share: f32) -> usize {
    let share = f64::from(negative_share.clamp(0.0, 0.9));
    let n = super::super::estimate::to_u64(positives as f64 * share / (1.0 - share));
    usize::try_from(n).unwrap_or(usize::MAX)
}

/// The order negatives are kept in: frames a reviewer confirmed empty or rejected a box on first,
/// then by their seeded rank.
fn negative_order(frames: Frames<'_>, r: FrameRef, seed: u64) -> (bool, u64) {
    let f = frames.frame(r);
    (
        !f.is_some_and(|f| f.hard_negative || f.human_rejected),
        seeded_rank(seed, &frames.key(r)),
    )
}

/// Step 5's negatives: `neg` cut to [`negatives_for`] the `positives` ([`negative_order`]), the
/// cut counted in `stats.negatives_dropped`; too few for a share above 0 is a warning.
pub(super) fn pick_negatives(
    frames: Frames<'_>,
    neg: &mut Vec<FrameRef>,
    positives: usize,
    opts: &Options,
    stats: &mut Stats,
    warnings: &mut Vec<String>,
) {
    let want_neg = negatives_for(positives, opts.negative_share);
    if neg.len() > want_neg {
        neg.sort_by_key(|r| negative_order(frames, *r, opts.seed));
        stats.negatives_dropped = neg.len() - want_neg;
        neg.truncate(want_neg);
    } else if opts.negative_share > 0.0 && neg.len() < want_neg {
        let share = f64::from(opts.negative_share.clamp(0.0, 0.9));
        warnings.push(format!(
            "only {} frame(s) without objects for {} with objects ({:.0}%, target {:.0}%): add \
             empty frames (hard negatives) to cut false positives",
            neg.len(),
            positives,
            100.0 * neg.len() as f64 / (positives + neg.len()) as f64,
            share * 100.0
        ));
    }
}

/// The warning for each class of `p` without a training box: where its boxes are (only held
/// out, by the sources' split when `hinted` or for a disputed day, or nowhere), with the static
/// cap's clause.
pub(super) fn class_warnings(
    frames: Frames<'_>,
    p: &Plan,
    opts: &Options,
    hinted: bool,
) -> Vec<String> {
    let mut heldout_boxes: BTreeMap<&str, usize> = BTreeMap::new();
    let mut disputed_boxes: BTreeMap<&str, usize> = BTreeMap::new();
    for &r in &p.heldout {
        if let Some(f) = frames.frame(r) {
            let disputed = p.stats.on_disputed_day(f);
            for (i, _) in mapped_boxes(f, opts, &p.classes) {
                if let Some(c) = p.classes.get(i) {
                    *heldout_boxes.entry(c.as_str()).or_default() += 1;
                    if disputed {
                        *disputed_boxes.entry(c.as_str()).or_default() += 1;
                    }
                }
            }
        }
    }
    let mut warnings = Vec::new();
    for c in &p.classes {
        if p.stats.train_boxes.contains_key(c) {
            continue;
        }
        // Each (spot, class) keeps min(cap, its frames), so the cap alone never takes a class's
        // last frame; the validation split can take what it kept. Said all the same.
        let capped = static_cap_clause(&p.stats, c)
            .map(|clause| format!("; {clause}"))
            .unwrap_or_default();
        let disputed = disputed_boxes.get(c.as_str()).copied().unwrap_or(0);
        warnings.push(match heldout_boxes.get(c.as_str()) {
            Some(n) if disputed > 0 => {
                let place = if disputed == *n {
                    "on camera days the exports disagree about, which are used for testing only"
                        .to_string()
                } else {
                    format!(
                        "in held-out frames: {disputed} on camera days the exports disagree about \
                         (used for testing only), {} on others",
                        n - disputed
                    )
                };
                format!(
                    "class '{c}' has no training box: its {n} box(es) are only {place}, so the \
                     model cannot learn it; review frames with it from other camera days, or \
                     export again with one split that has these boxes in training, and leave out \
                     the exports it replaces{capped}"
                )
            }
            Some(n) if hinted => format!(
                "class '{c}' has no training box: its {n} box(es) are only in the held-out split \
                 (the export's val split: camera days held out for the benchmark), so the model \
                 cannot learn it; export again and hold out other cameras or days (Dataset tab \
                 export: holdout cameras / days), or review frames with it from the camera days \
                 that train{capped}"
            ),
            Some(n) => format!(
                "class '{c}' has no training box: its {n} box(es) are only in the held-out \
                 frames{}, so the model cannot learn it; review frames with it from other \
                 cameras or days, or hold out fewer frames (training.heldout_share){capped}",
                if p.stats.heldout_groups.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", p.stats.heldout_groups.join(", "))
                }
            ),
            None => format!(
                "class '{c}' has no training box: no frame has a box of it (after the scene \
                 filter, the frames left out for unsure or too-small boxes and the caps on parked \
                 and static frames), so the model cannot learn it; review frames with it or drop \
                 the class{capped}"
            ),
        });
    }
    warnings
}

/// Decide the splits (see the docs of [`super`]). Pure and deterministic for a given `seed`.
pub fn plan(sources: &[Source], opts: &Options) -> Result<Plan> {
    plan_with(sources, opts, true)
}

/// [`plan`]; `advise`: an error for disputed days says what to do, which plans with fewer exports
/// ([`dispute_advice`], which passes false).
fn plan_with(sources: &[Source], opts: &Options, advise: bool) -> Result<Plan> {
    // 1. Classes.
    let classes = match &opts.classes {
        Some(c) => c.clone(),
        None => {
            let mut v: Vec<String> = Vec::new();
            for s in sources {
                for c in &s.classes {
                    let name = opts.rename.get(c).unwrap_or(c);
                    if !name.is_empty() && !v.contains(name) {
                        v.push(name.clone());
                    }
                }
            }
            v
        }
    };
    let mut p = Plan {
        classes,
        ..Plan::default()
    };
    if p.classes.is_empty() {
        bail!("no class to train: the class list is empty");
    }
    let unique: BTreeSet<&String> = p.classes.iter().collect();
    if unique.len() != p.classes.len() || p.classes.iter().any(|c| c.trim().is_empty()) {
        bail!(
            "the class list has duplicate or empty names: {:?}",
            p.classes
        );
    }
    // 2. Every frame, review and public apart.
    let mut review: Vec<FrameRef> = Vec::new();
    let mut public: Vec<FrameRef> = Vec::new();
    for (si, s) in sources.iter().enumerate() {
        for fi in 0..s.frames.len() {
            p.stats.frames_read += 1;
            if s.public.is_some() {
                public.push((si, fi));
            } else {
                review.push((si, fi));
            }
        }
    }
    let (review, duplicates) = without_duplicates(sources, review);
    p.stats.duplicates_dropped = duplicates;
    if duplicates > 0 {
        p.warnings.push(format!(
            "{duplicates} frame(s) are in more than one of the ticked exports: one copy of each \
             stays (the held-out copy when there is one, so no frame both trains and is measured \
             on). Tick one export per set of frames to avoid this"
        ));
    }
    // 3. Held out.
    let (pool, hinted) = split_heldout(Frames { sources }, &review, &public, opts, &mut p);
    // The train / valid pool at the run's input size: size floor regions it can learn are given
    // back as boxes (held-out frames keep theirs), and the exports' floors are compared. From here
    // on the plan reads these sources; `write` and the pre-flight make the same (`at_run_input`).
    let held_set: BTreeSet<FrameRef> = p.heldout.iter().copied().collect();
    p.warnings.extend(floor_warnings(sources, &held_set, opts));
    let at_input = restore_floor(sources, &held_set, opts);
    let restored_labels: BTreeMap<FrameRef, Vec<String>> = at_input
        .as_ref()
        .map(|a| a.restored.clone())
        .unwrap_or_default();
    let sources: &[Source] = at_input.as_ref().map_or(sources, |a| a.sources.as_slice());
    let frames = Frames { sources };
    let frame = |r: FrameRef| frames.frame(r);
    let positive = |r: FrameRef| -> bool {
        frame(r).is_some_and(|f| mapped_boxes(f, opts, &p.classes).next().is_some())
    };
    // 4. Train / valid pool: the rest of the review frames plus the public ones, by scene, then
    // without frames with ignore regions (every one with `IgnoreMode::DropFrame`, else those with
    // no box of the run's classes), and without frames of untrained labels when the run drops
    // them.
    let mut in_scope: Vec<FrameRef> = Vec::new();
    let mut unknown_left_out = 0usize;
    for r in pool.into_iter().chain(public.iter().copied()) {
        let scene = frame(r).and_then(|f| f.scene.as_deref());
        if opts.scene.keeps(scene) {
            in_scope.push(r);
        } else {
            p.stats.scene_filtered += 1;
            unknown_left_out += usize::from(scene.is_none());
        }
    }
    if unknown_left_out > 0 {
        p.warnings.push(format!(
            "{unknown_left_out} training frame(s) have no scene tag and were left out by the {} \
             filter",
            opts.scene
        ));
    }
    let untrained = |b: &YoloBox| -> bool {
        let name = opts.rename.get(&b.class).unwrap_or(&b.class);
        !name.is_empty() && !p.classes.contains(name)
    };
    let scoped = in_scope.len();
    let mut pool: Vec<FrameRef> = Vec::with_capacity(scoped);
    for r in in_scope {
        let Some(f) = frame(r) else { continue };
        if !f.ignore.is_empty() {
            match opts.ignore {
                IgnoreMode::DropFrame => {
                    p.stats.ignore_frames += 1;
                    continue;
                }
                IgnoreMode::Background if mapped_boxes(f, opts, &p.classes).next().is_none() => {
                    p.stats.ignore_only += 1;
                    continue;
                }
                IgnoreMode::Background => {}
            }
        }
        if opts.excluded == Excluded::DropFrame && f.boxes.iter().any(untrained) {
            p.stats.excluded_frames += 1;
            continue;
        }
        pool.push(r);
    }
    if p.stats.ignore_frames > 0 {
        p.warnings.push(format!(
            "{} of {scoped} training frame(s) were left out for unsure or too-small boxes: no \
             trainer can skip such a box, so the object would train as background. Held-out \
             frames keep them, and detections on those boxes do not count; to train on a frame \
             again, give its box a class or reject it with another reason on the Review tab, or \
             train such frames with the object as background (training.ignore background, \
             --ignore background)",
            p.stats.ignore_frames
        ));
    }
    if p.stats.excluded_frames * 10 > scoped * 3 {
        p.warnings.push(format!(
            "{} of {scoped} training frame(s) ({:.0}%) were left out for boxes of classes this \
             run does not train; add those classes, or treat their objects as background",
            p.stats.excluded_frames,
            100.0 * p.stats.excluded_frames as f64 / scoped.max(1) as f64
        ));
    }
    // Labels the run does not train, over the frames it uses.
    for &r in pool.iter().chain(&p.heldout) {
        for b in frame(r).map(|f| f.boxes.as_slice()).unwrap_or_default() {
            let name = opts.rename.get(&b.class).unwrap_or(&b.class);
            if !p.classes.contains(name) {
                *p.stats.boxes_dropped.entry(name.clone()).or_default() += 1;
            }
        }
    }
    // 5. Negatives: about `negative_share` of the training pool (a frame whose only boxes are
    // of untrained labels is one, in the background mode).
    let (mut pos, mut neg): (Vec<FrameRef>, Vec<FrameRef>) =
        pool.iter().partition(|&&r| positive(r));
    // Before the negatives' target, which follows the positive frames. Held-out frames stay.
    let over = over_parked_cap(
        pos.iter()
            .filter_map(|&r| {
                let f = frame(r).filter(|f| !f.parked.is_empty())?;
                Some((
                    seeded_rank(opts.seed, &frames.key(r)),
                    r,
                    f.parked.as_slice(),
                ))
            })
            .collect(),
    );
    pos.retain(|r| !over.contains(r));
    p.stats.parked_capped = over.len();
    if !over.is_empty() {
        p.warnings.push(format!(
            "{} training frame(s) with nothing but parked-spot boxes were left out, over the cap \
             of {PARKED_CAP} per spot: the same crop again and again would dominate training",
            over.len()
        ));
    }
    // The static cap, on the positive frames the parked cap left.
    if let Some(cap) = opts.static_cap.filter(|&c| c > 0) {
        let over = cap_static(frames, &pool, &pos, cap, opts, &p.classes, &mut p.stats);
        pos.retain(|r| !over.contains(r));
    }
    if pos.is_empty() {
        // Said when a frame held out for its disputed day would have trained: in the run's scenes,
        // with a box of its classes, and not left out by the rules of step 4.
        let would_train = |f: &Frame| {
            opts.scene.keeps(f.scene.as_deref())
                && mapped_boxes(f, opts, &p.classes).next().is_some()
                && (f.ignore.is_empty() || opts.ignore == IgnoreMode::Background)
                && !(opts.excluded == Excluded::DropFrame && f.boxes.iter().any(untrained))
        };
        if advise
            && p.heldout
                .iter()
                .filter_map(|&r| frame(r))
                .any(|f| p.stats.moved_by_dispute(f) && would_train(f))
        {
            let days = &p.stats.disputed_days;
            bail!(
                "no training frame has a box of the classes {:?}, because the exports disagree \
                 about {} camera day(s), which are then used for testing only: {}. {}",
                p.classes,
                days.len(),
                disputed_words(sources, days),
                dispute_advice(sources, opts, days)
            );
        }
        bail!(
            "no training frame has a box of the classes {:?} (after the held-out split, the \
             scene filter, the frames with unsure or too-small boxes and the excluded-class \
             rule); review more frames with objects",
            p.classes
        );
    }
    let positives = pos.len();
    pick_negatives(
        frames,
        &mut neg,
        positives,
        opts,
        &mut p.stats,
        &mut p.warnings,
    );
    let mut pool: Vec<FrameRef> = pos.into_iter().chain(neg.iter().copied()).collect();
    pool.sort_unstable();
    // 6. Validation (the trainer's checkpoint choice).
    let split = valid::pick_valid_groups(sources, &pool, opts, &p.classes);
    let valid = split.frames;
    // Frames with ignore regions of the camera days validated on: out of both.
    let valid_day: BTreeSet<FrameRef> = split.dropped.iter().copied().collect();
    p.stats.ignore_valid_day = valid_day.len();
    p.stats.valid_groups = split.groups;
    p.warnings.extend(split.warning);
    p.warnings.extend(split.notes);
    for &r in &valid {
        let Some(f) = frame(r) else { continue };
        for (c, n) in p.classes.iter().zip(class_boxes(f, opts, &p.classes)) {
            if n > 0 {
                *p.stats.valid_boxes.entry(c.clone()).or_default() += n;
            }
        }
    }
    if valid.is_empty() {
        p.warnings.push(
            "too few frames for a validation split: the trainer validates on its training frames"
                .into(),
        );
    }
    let val_set: BTreeSet<FrameRef> = valid.iter().copied().collect();
    // The positives that left with their validation day do not train, so the negative target
    // counts the others: the excess training negatives go, the least wanted first (validation's
    // stay). Only frames with ignore regions leave this way, so a plan without any (every
    // drop-frame plan) is the same as before. The caps above are not run again: a capped spot may
    // keep a frame fewer.
    let leaving = valid_day.iter().filter(|r| positive(**r)).count();
    let want_now = negatives_for(positives.saturating_sub(leaving), opts.negative_share);
    let mut trimmed: BTreeSet<FrameRef> = BTreeSet::new();
    if leaving > 0 && neg.len() > want_now {
        let mut spare: Vec<FrameRef> = neg
            .iter()
            .copied()
            .filter(|r| !val_set.contains(r))
            .collect();
        spare.sort_by_key(|r| negative_order(frames, *r, opts.seed));
        let excess = neg.len() - want_now;
        trimmed.extend(spare.iter().rev().take(excess).copied());
        p.stats.negatives_trimmed = trimmed.len();
        p.stats.negatives_dropped += trimmed.len();
    }
    let mixed = !public.is_empty();
    let base = |r: FrameRef| -> u32 {
        let is_public = sources.get(r.0).is_some_and(|s| s.public.is_some());
        if mixed && !is_public {
            opts.oversample.max(1)
        } else {
            1
        }
    };
    let train: Vec<FrameRef> = pool
        .into_iter()
        .filter(|r| !val_set.contains(r) && !valid_day.contains(r) && !trimmed.contains(r))
        .collect();
    // 7. Balance (opt-in): repeats per training frame, after the cap.
    let mut repeats: Vec<u32> = train.iter().map(|&r| base(r)).collect();
    let mut keep = vec![true; train.len()];
    if !opts.balance.is_off() {
        let items: Vec<balance::Item> = train
            .iter()
            .map(|&r| {
                let f = frame(r);
                balance::Item {
                    key: frames.key(r),
                    base: base(r),
                    scene: f
                        .and_then(|f| f.scene.clone())
                        .unwrap_or_else(|| UNKNOWN.into()),
                    camera: f.map(|f| f.camera.clone()).unwrap_or_default(),
                    day: f.map(|f| f.day.clone()).unwrap_or_default(),
                    boxes: f.map_or_else(
                        || vec![0; p.classes.len()],
                        |f| class_boxes(f, opts, &p.classes),
                    ),
                    hard_negative: f.is_some_and(|f| {
                        f.hard_negative
                            || (f.human_rejected
                                && mapped_boxes(f, opts, &p.classes).next().is_none())
                    }),
                }
            })
            .collect();
        let out = balance::apply(&items, &p.classes, &opts.balance, opts.seed);
        repeats = out.repeats;
        keep = out.keep;
        p.stats.balance_dropped = out.report.dropped;
        p.warnings.extend(out.warnings);
        p.balance = Some(out.report);
    }
    for ((r, repeats), _) in train.into_iter().zip(repeats).zip(keep).filter(|(_, k)| *k) {
        let is_public = sources.get(r.0).is_some_and(|s| s.public.is_some());
        if let Some(f) = frame(r) {
            let mut any = false;
            for (i, _) in mapped_boxes(f, opts, &p.classes) {
                if let Some(c) = p.classes.get(i) {
                    *p.stats.train_boxes.entry(c.clone()).or_default() += 1;
                }
                any = true;
            }
            if any {
                p.stats.train_positives += 1;
            } else {
                p.stats.train_negatives += 1;
                p.stats.hard_negatives += usize::from(f.hard_negative || f.human_rejected);
            }
            if !f.ignore.is_empty() {
                p.stats.ignore_kept += 1;
                for b in &f.ignore {
                    let name = opts
                        .rename
                        .get(&b.class)
                        .filter(|n| !n.is_empty())
                        .unwrap_or(&b.class);
                    *p.stats
                        .ignore_boxes_background
                        .entry(name.clone())
                        .or_default() += 1;
                }
            }
        }
        p.stats.public_frames += usize::from(is_public);
        p.train.push((r, repeats));
    }
    // Without a split of its own the trainer validates on its training frames, those with ignore
    // regions left out (validation cannot ignore a region) unless nothing else is left.
    p.valid = if valid.is_empty() {
        let all: Vec<FrameRef> = p.train.iter().map(|(r, _)| *r).collect();
        let plain: Vec<FrameRef> = all
            .iter()
            .copied()
            .filter(|r| frame(*r).is_none_or(|f| f.ignore.is_empty()))
            .collect();
        if plain.is_empty() { all } else { plain }
    } else {
        valid
    };
    if opts.ignore == IgnoreMode::Background {
        p.stats.ignore_frames = p.stats.ignore_only + p.stats.ignore_valid_day;
        if let Some(w) = background_warning(&p.stats) {
            p.warnings.push(w);
        }
    }
    // Size floor regions given back at the run's input, on the frames it trains or validates on.
    let used: BTreeSet<FrameRef> = p
        .train
        .iter()
        .map(|(r, _)| *r)
        .chain(p.valid.iter().copied())
        .collect();
    for label in used.iter().filter_map(|r| restored_labels.get(r)).flatten() {
        let name = opts
            .rename
            .get(label)
            .filter(|n| !n.is_empty())
            .unwrap_or(label);
        *p.stats.floor_restored.entry(name.clone()).or_default() += 1;
    }
    if let Some(w) = restored_note(&p.stats, sources, opts) {
        p.warnings.push(w);
    }
    let warnings = class_warnings(frames, &p, opts, hinted);
    p.warnings.extend(warnings);
    Ok(p)
}
