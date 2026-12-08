//! How the Review tab offers the dataset check's suggestions (`assets/review-rules.js`, the page
//! decisions after the twins: `refineCurrent`, `refineLater`, `suggestionKey`, `refineCard`,
//! `refineFocus`, `answerRefine`, `sendsFilter`, `refineForSave`). `assets/review.js` applies these
//! answers to its canvas, card and keys, so they are checked here in Node: which suggestion is
//! current, what the yes and no keys (`suggest-yes`, `suggest-no`) act on and what no does to an
//! overlap suggestion, what the card says per kind, what an answer does to the file
//! and the page flags, and that the reviewer's own edits end a suggestion by themselves. Also the
//! session line's other page decision without a twin, `boxDecisions` (effort counted in boxes),
//! which frames a save marks as random picks (`servedPicks`, `servedAsPick`), and when the Details
//! line may say the last auto-label run found nothing (`autoRunFoundNothing`).
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI), which
//! makes a missing `node` a failure: a skip must not read as a pass there.
#![allow(clippy::unwrap_used, clippy::indexing_slicing)]

use crate::js_harness::{asset, have_node, run_node_json};
use serde_json::{Value, json};

/// Runs each request through `ReviewRules` and prints the answers as one JSON array.
/// `process.argv`: this script, the rules file, the keys file (`ReviewKeys.fill` names the keys
/// in the card's note), the request file.
const DRIVER: &str = r#"
const fs = require('fs');
require(process.argv[2]);
require(process.argv[3]);
const R = globalThis.ReviewRules;
const K = globalThis.ReviewKeys;
const req = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));
const clone = (v) => JSON.parse(JSON.stringify(v));
// What a save strips (assets/review.js `save`).
const saved = (labels) => {
  labels.boxes.forEach((b) => { delete b._checked; delete b._relabelled; delete b._adjusting; delete b._n; });
  return R.refineForSave(labels);
};
const brief = (c) => (c ? { index: c.l.index, k: c.k, n: c.n } : null);
// The page's own edits of a box (assets/review.js `rejectWith`, `tooSmall`, `toggleUnsure`,
// `markEdited` + a move, `relabel`).
const edit = (labels, e) => {
  const b = labels.boxes[e.box];
  if (e.op === 'reject') R.markRejected(b);
  else if (e.op === 'too_small') R.markRejected(b, 'too_small');
  else if (e.op === 'unsure') { b.difficult = true; delete b.reject_reason; b.state = 'accepted'; b._checked = true; }
  else if (e.op === 'sure') delete b.difficult;
  else if (e.op === 'move') { if (!b.orig_bbox) b.orig_bbox = b.bbox.slice(); b.state = 'accepted'; b.bbox = b.bbox.map((v) => v + 5); }
  else if (e.op === 'relabel') { if (!b.model_label) b.model_label = b.label; b.label = e.label; b._relabelled = true; b.state = 'accepted'; }
  else throw new Error('unknown edit ' + e.op);
};
console.log(JSON.stringify(req.map((r) => {
  if (r.op === 'current') {
    // `later_of`: the indices put off with Later, as their keys.
    const later = (r.later_of || []).map((i) => R.refineKey(r.live.find((l) => l.index === i)));
    return brief(R.refineCurrent(r.live, r.overlap, later));
  }
  if (r.op === 'later') {
    // Later pressed `steps` times: the current suggestion's index after each press.
    let later = [];
    const out = [R.refineCurrent(r.live, false, later).l.index];
    for (let i = 0; i < r.steps; i++) {
      later = R.refineLater(r.live, false, later);
      out.push(R.refineCurrent(r.live, false, later).l.index);
    }
    return out;
  }
  if (r.op === 'key') return R.suggestionKey(r.key, r.overlap, r.refine ? {} : null, !!r.repeat);
  if (r.op === 'ignore_overlap') {
    // The no key on the overlap suggestion on screen (assets/review.js `ignoreOverlap`): what the
    // page shows and what the keys act on, before and after, and what a save would send.
    const labels = clone(r.labels);
    R.markServed(labels);
    // Yes on the same suggestion, on a copy taken before anything: what a change looks like.
    const other = clone(labels);
    const cur = { labels: labels, overlap_live_boxes: r.overlap_live_boxes };
    const live = () => R.liveSuggestions(cur, R.dupGroups(labels.boxes, r.classes, r.hidden));
    let ignored = [];
    const shown = () => R.shownOverlaps(live(), ignored);
    const current = () => R.refineCurrent(R.liveRefine(labels, r.classes, r.hidden), shown().length > 0, []);
    const look = () => ({
      overlaps: shown().length, current: brief(current()),
      yes: R.suggestionKey('suggest-yes', shown().length > 0, current()),
      no: R.suggestionKey('suggest-no', shown().length > 0, current())
    });
    // A save's body is built from the frame's labels alone (assets/review.js `save`: a copy of
    // `cur.labels`, `saved` here, and overlaps_checked from its boxes); the ignored list is page
    // state no save reads.
    const body = () => JSON.stringify(saved(clone(labels)));
    const checked = () => R.overlapsCheckedOnSave(saved(clone(labels)).boxes, r.classes, r.hidden);
    const file = JSON.stringify(labels), sent = body(), wasChecked = checked();
    const before = look();
    ignored = R.ignoreOverlap(ignored, shown()[0]);
    ignored = R.ignoreOverlap(ignored, live()[0]);   // again: no second entry
    const after = look();
    // Yes on the same suggestion does change what a save sends: the comparison can tell.
    const ocur = { labels: other, overlap_live_boxes: r.overlap_live_boxes };
    R.acceptOverlap(other, R.liveSuggestions(ocur, R.dupGroups(other.boxes, r.classes, r.hidden))[0]);
    return {
      before: before, after: after, ignored: ignored, live_in_file: live().length,
      same_file: JSON.stringify(labels) === file, same_body: body() === sent, same_checked: checked() === wasChecked,
      checked: wasChecked, yes_changes_body: JSON.stringify(saved(clone(other))) !== sent
    };
  }
  if (r.op === 'pair_on_save') {
    // A pair made on this visit: by a yes to dataset check suggestion `answer`, by the page's own
    // edits (`edits`) or by a box drawn by hand (`draw`). What the page shows of it and what a
    // reviewed save records (assets/review.js `save`).
    const labels = clone(r.labels);
    if (r.answer != null) {
      const l = R.liveRefine(labels, r.classes, r.hidden).find((x) => x.index === r.answer);
      if (!R.answerRefine(labels, l, true, r.classes, r.hidden).ok) throw new Error('not answered');
    }
    (r.edits || []).forEach((e) => edit(labels, e));
    if (r.draw) labels.boxes.push(Object.assign({ source: 'human', state: 'added', _checked: true }, r.draw));
    const dups = R.dupGroups(labels.boxes, r.classes, r.hidden);
    const toCheck = [];
    labels.boxes.forEach((b, i) => { if (b.state !== 'pending' && !b._checked) toCheck.push(i); });
    return {
      file_flag: !!labels.overlaps_checked,
      overlaps: dups.overlaps,
      near: dups.near,
      to_check: toCheck,
      on_save: R.overlapsCheckedOnSave(saved(clone(labels)).boxes, r.classes, r.hidden),
    };
  }
  if (r.op === 'live') {
    const labels = clone(r.labels);
    (r.edits || []).forEach((e) => edit(labels, e));
    return R.liveRefine(labels, r.classes, r.hidden).map((l) => ({ index: l.index, kind: l.kind, target_box: l.target_box, replaces: l.replaces }));
  }
  if (r.op === 'cards') {
    return R.liveRefine(r.labels, r.classes, r.hidden).map((l) => R.refineCard(l, r.labels.boxes, r.touch, K.fill));
  }
  if (r.op === 'focus') {
    return R.liveRefine(r.labels, r.classes, r.hidden).map((l) => R.refineFocus(l, r.labels.boxes));
  }
  if (r.op === 'answer') {
    const labels = clone(r.labels);
    const before = JSON.stringify(labels);   // the page's undo snapshot
    const l = R.liveRefine(labels, r.classes, r.hidden).find((x) => x.index === r.index);
    const res = R.answerRefine(labels, l, r.yes, r.classes, r.hidden);
    // The twin alone, for comparison (what reaches the file must be the same).
    const plain = clone(r.labels);
    if (r.yes) R.acceptRefine(plain, r.index, r.classes, r.hidden); else R.dismissRefine(plain, r.index);
    const flags = labels.boxes.map((b) => ({ checked: !!b._checked, relabelled: !!b._relabelled }));
    return {
      ok: res.ok,
      box: res.box,
      selected: labels.boxes[res.box] || null,
      flags: flags,
      live: R.liveRefine(labels, r.classes, r.hidden).map((x) => x.index),
      undone: R.liveRefine(JSON.parse(before), r.classes, r.hidden).length,
      same_as_twin: JSON.stringify(saved(clone(labels))) === JSON.stringify(plain),
      body: saved(clone(labels)),
    };
  }
  if (r.op === 'answer_any') {
    // acceptRefine of an index whether it is live or not: refused = the file unchanged.
    const labels = clone(r.labels);
    const ok = R.acceptRefine(labels, r.index, r.classes, r.hidden);
    return { ok: ok, same: JSON.stringify(labels) === JSON.stringify(r.labels) };
  }
  if (r.op === 'overlap_first') {
    // An overlap suggestion on screen holds the dataset check's back until it is answered.
    const labels = clone(r.labels);
    R.markServed(labels);
    const cur = { labels: labels, overlap_live_boxes: r.overlap_live_boxes };
    const sugs = () => R.liveSuggestions(cur, R.dupGroups(labels.boxes, r.classes, r.hidden));
    const live = () => R.liveRefine(labels, r.classes, r.hidden);
    const before = { overlaps: sugs().length, current: brief(R.refineCurrent(live(), sugs().length > 0, [])), y: R.suggestionKey('suggest-yes', sugs().length > 0, R.refineCurrent(live(), sugs().length > 0, [])) };
    R.acceptOverlap(labels, sugs()[0]);
    const after = { overlaps: sugs().length, current: brief(R.refineCurrent(live(), sugs().length > 0, [])), y: R.suggestionKey('suggest-yes', sugs().length > 0, R.refineCurrent(live(), sugs().length > 0, [])) };
    return { before: before, after: after };
  }
  if (r.op === 'relabel_ends_overlap') {
    const labels = clone(r.labels);
    R.markServed(labels);
    const cur = { labels: labels, overlap_live_boxes: r.overlap_live_boxes };
    const sugs = () => R.liveSuggestions(cur, R.dupGroups(labels.boxes, r.classes, r.hidden)).length;
    const before = sugs();
    const l = R.liveRefine(labels, r.classes, r.hidden).find((x) => x.kind === 'relabel');
    R.answerRefine(labels, l, true, r.classes, r.hidden);
    return [before, sugs()];
  }
  if (r.op === 'adjust') {
    // A yes to the add, then what the page does while its box is fitted (assets/review.js
    // `answerRefine`, a move, undo, save, `finishAdjust`).
    const labels = clone(r.labels);
    const live = (ls) => R.liveRefine(ls, r.classes, r.hidden);
    const before = JSON.stringify(labels);   // the undo snapshot of the accept
    const res = R.answerRefine(labels, live(labels).find((x) => x.kind === 'add'), true, r.classes, r.hidden);
    const out = { box: res.box, adjusting: R.adjustingBox(labels.boxes), next: brief(R.refineCurrent(live(labels), false, [])) };
    out.keys = [
      R.suggestionKey('suggest-yes', false, out.next ? {} : null, false, true),
      R.suggestionKey('suggest-no', false, out.next ? {} : null, false, true),
      R.suggestionKey('suggest-yes', false, out.next ? {} : null, true, true),
      R.suggestionKey('suggest-yes', true, null, false, true),
    ];
    const accepted = JSON.stringify(labels);   // the snapshot of a move
    labels.boxes[res.box].bbox = labels.boxes[res.box].bbox.map((v) => v + 3);
    out.after_move = R.adjustingBox(labels.boxes);
    out.undo_move = R.adjustingBox(JSON.parse(accepted).boxes);
    const undone = JSON.parse(before);
    out.undo_accept = { adjusting: R.adjustingBox(undone.boxes), add_live: live(undone).some((x) => x.kind === 'add') };
    const body = saved(clone(labels));
    out.saved_mark = body.boxes.some((b) => '_adjusting' in b);
    out.saved_bbox = body.boxes[res.box].bbox;
    const rejected = clone(labels);
    R.markRejected(rejected.boxes[res.box]);
    out.rejected = R.adjustingBox(rejected.boxes);
    R.endAdjust(labels.boxes);
    out.done = R.adjustingBox(labels.boxes);
    out.done_key = R.suggestionKey('suggest-yes', false, {}, false, false);
    // Any other yes marks nothing to fit.
    const other = clone(r.labels);
    const t = live(other).find((x) => x.kind === 'tighten');
    R.answerRefine(other, t, true, r.classes, r.hidden);
    out.tighten = R.adjustingBox(other.boxes);
    return out;
  }
  if (r.op === 'box_decisions') {
    // What the page does: mark the served boxes, keep a copy, apply the visit's edits, then count
    // on the save's copy (assets/review.js `loadFrame`, `save`).
    const labels = clone(r.labels);
    R.markServed(labels);
    const served = clone(labels.boxes);
    (r.edits || []).forEach((e) => edit(labels, e));
    (r.accept || []).forEach((i) => { labels.boxes[i].state = 'accepted'; });
    if (r.answer != null) {
      const l = R.liveRefine(labels, r.classes, r.hidden).find((x) => x.index === r.answer);
      if (!R.answerRefine(labels, l, true, r.classes, r.hidden).ok) throw new Error('not answered');
    }
    (r.draw || []).forEach((d) => labels.boxes.push(Object.assign({ source: 'human', state: 'added', _checked: true }, d)));
    (r.duplicate || []).forEach((i) => R.markDuplicate(labels.boxes[i]));
    // A pending box of a "don't want" class, as the save rejects it.
    (r.hide || []).forEach((i) => { labels.boxes[i].state = 'rejected'; labels.boxes[i].reason = 'other_class'; });
    return R.boxDecisions(served, labels.boxes);
  }
  if (r.op === 'served_picks') {
    // The queue serves `items` in turn (assets/review.js `runNext`: `noteRandomPick`), then the
    // page loads `loads` (Back, a reload, a link): the `review_pick` each save sends.
    let picks = R.servedPicks(r.stored, null, r.max);
    (r.items || []).forEach((it) => { picks = R.servedPicks(picks, it, r.max); });
    return {
      picks: picks,
      saves: (r.loads || []).map((l) => (R.servedAsPick(picks, l.frame) ? 'random' : (l.own === undefined ? null : l.own))),
    };
  }
  if (r.op === 'found_nothing') return R.autoRunFoundNothing(r.labels);
  if (r.op === 'sends') return R.sendsFilter(r.name, r.value, r.auto);
  if (r.op === 'for_save') return R.refineForSave(clone(r.labels));
  throw new Error('unknown op ' + r.op);
})));
"#;

/// Run [`DRIVER`] on `requests`, in a folder of its own, and read its answers.
fn node(requests: &Value) -> Vec<Value> {
    run_node_json(
        DRIVER,
        &[
            asset("review-rules.js").as_os_str(),
            asset("review-keys.js").as_os_str(),
        ],
        &[("request.json", &serde_json::to_vec(requests).unwrap())],
    )
    .as_array()
    .unwrap()
    .clone()
}

fn classes() -> Value {
    json!(["person", "car", "truck", "dog", "cat"])
}

/// A reviewed frame with one suggestion of each kind (file order: verify, add, relabel, tighten;
/// strength order: relabel 4849, add 3899, verify 2000, tighten 1699).
///
/// Boxes: 0 person (relabel target), 1 person rejected low_score near the add, 2 car (verify
/// target), 3 person rejected low_score exactly at the add, 4 person (tighten target).
fn frame() -> Value {
    json!({
        "version": 1,
        "status": "reviewed",
        "boxes": [
            {"label": "person", "bbox": [300, 300, 400, 500], "source": "model", "state": "accepted", "score": 0.8},
            {"label": "person", "bbox": [10, 10, 110, 210], "source": "auto", "state": "rejected", "reason": "low_score", "score": 0.1},
            {"label": "car", "bbox": [500, 0, 700, 100], "source": "model", "state": "accepted", "score": 0.6},
            {"label": "person", "bbox": [11, 11, 111, 211], "source": "auto", "state": "rejected", "reason": "low_score", "score": 0.12},
            {"label": "person", "bbox": [600, 300, 700, 500], "source": "model", "state": "accepted", "score": 0.7}
        ],
        "refine": [
            {"kind": "verify", "target": [500, 0, 700, 100], "target_label": "car", "score": 0.2, "why": "No fold model found this car."},
            {"kind": "add", "bbox": [11, 11, 111, 211], "label": "person", "score": 0.9, "why": "Two fold models found a person here."},
            {"kind": "relabel", "target": [300, 300, 400, 500], "target_label": "person", "label": "dog", "score": 0.85, "why": "The fold model sees a dog."},
            {"kind": "tighten", "target": [600, 300, 700, 500], "target_label": "person", "bbox": [610, 310, 690, 490], "score": 0.7, "why": "A closer box."}
        ]
    })
}

/// A live entry as `liveRefine` gives it (only what the page decisions read).
fn live(index: u64, kind: &str, score: f64) -> Value {
    json!({"index": index, "kind": kind, "score": score, "target": null, "target_label": null, "bbox": [index as f64, 0, 10, 10], "label": "person", "target_box": null, "replaces": []})
}

#[test]
fn the_current_suggestion_is_the_strongest_after_any_overlap() {
    if !have_node() {
        return;
    }
    let list = json!([
        live(0, "verify", 0.9),
        live(1, "add", 0.5),
        live(2, "relabel", 0.95),
        live(3, "add", 0.5),
        live(4, "tighten", 0.99),
    ]);
    let got = node(&json!([
        {"op": "current", "live": list, "overlap": false},
        // An overlap suggestion on screen comes first: none is current.
        {"op": "current", "live": list, "overlap": true},
        {"op": "current", "live": [], "overlap": false},
        // The relabel and the first of two equal adds put off (Later): the second add, place 3.
        {"op": "current", "live": list, "overlap": false, "later_of": [2, 1]},
        // All put off: the strongest again.
        {"op": "current", "live": list, "overlap": false, "later_of": [0, 1, 2, 3, 4]},
    ]));
    // The relabel first (band 4), then the adds (band 3, equal scores by index), verify, tighten:
    // what costs a model most per error first, whatever the score.
    assert_eq!(got[0], json!({"index": 2, "k": 1, "n": 5}));
    assert_eq!(got[1], Value::Null);
    assert_eq!(got[2], Value::Null);
    assert_eq!(got[3], json!({"index": 3, "k": 3, "n": 5}));
    assert_eq!(got[4], json!({"index": 2, "k": 1, "n": 5}));
    // Later walks the strength order and wraps after the last one.
    let walk = node(&json!([{"op": "later", "live": list, "steps": 6}]));
    assert_eq!(walk[0], json!([2, 1, 3, 0, 4, 2, 1]));
}

/// The suggestion keys (assets/review-keys.js actions `suggest-yes` and `suggest-no`; changed on
/// purpose with the home-row keymap, which made the no key ignore an overlap suggestion): yes stays
/// with an overlap suggestion, no ignores it there, and only then answers the dataset check.
#[test]
fn yes_stays_with_an_overlap_and_no_ignores_it_before_the_check() {
    if !have_node() {
        return;
    }
    let cases = [
        ("suggest-yes", true, true, "overlap"),
        ("suggest-yes", true, false, "overlap"),
        ("suggest-yes", false, true, "accept"),
        // Nothing at all: the overlap handler says there is no suggestion, as it always did.
        ("suggest-yes", false, false, "overlap"),
        ("suggest-no", true, true, "ignore"),
        ("suggest-no", true, false, "ignore"),
        ("suggest-no", false, true, "dismiss"),
        // No suggestion: no does nothing (the page leaves the key alone).
        ("suggest-no", false, false, "none"),
        // An old letter or another action is no suggestion key.
        ("y", true, true, "none"),
        ("w", false, true, "none"),
        ("accept", false, true, "none"),
    ];
    let req: Vec<Value> = cases
        .iter()
        .map(|(k, o, r, _)| json!({"op": "key", "key": k, "overlap": o, "refine": r}))
        .collect();
    let got = node(&Value::Array(req));
    for (c, g) in cases.iter().zip(&got) {
        assert_eq!(g, c.3, "{c:?}");
    }
}

/// A held yes or no key (the keydown's auto-repeat) answers nothing more: each answer is
/// remembered, so holding no must not dismiss every suggestion of the frame. The first press is
/// unchanged.
#[test]
fn a_held_yes_or_no_answers_once() {
    if !have_node() {
        return;
    }
    let cases = [
        ("suggest-yes", false, true, false, "accept"),
        ("suggest-yes", false, true, true, "held"),
        ("suggest-no", false, true, false, "dismiss"),
        ("suggest-no", false, true, true, "held"),
        // The overlap suggestion's yes and no too, and yes with nothing on screen.
        ("suggest-yes", true, false, false, "overlap"),
        ("suggest-yes", true, false, true, "held"),
        ("suggest-no", true, false, true, "held"),
        ("suggest-yes", false, false, true, "held"),
        // A key that does nothing stays nothing.
        ("suggest-no", false, false, true, "none"),
        ("accept", false, true, true, "none"),
    ];
    let req: Vec<Value> = cases
        .iter()
        .map(|(k, o, r, rep, _)| json!({"op": "key", "key": k, "overlap": o, "refine": r, "repeat": rep}))
        .collect();
    let got = node(&Value::Array(req));
    for (c, g) in cases.iter().zip(&got) {
        assert_eq!(g, c.4, "{c:?}");
    }
}

/// A yes to an add holds the next suggestion back while the new box is fitted: the box is marked,
/// `e` is Accept box (`r` nothing, a held `e` nothing, an overlap on screen keeps its `e`), a move
/// and its undo keep the mark, undoing the accept takes the box and the mark and the add is live
/// again, the mark never reaches a save (the moved box does), rejecting the box or Accept box ends
/// it, and the next suggestion is the current one again. Another kind's yes marks nothing.
#[test]
fn an_accepted_add_is_fitted_before_the_next_suggestion() {
    if !have_node() {
        return;
    }
    let got =
        node(&json!([{"op": "adjust", "labels": frame(), "classes": classes(), "hidden": []}]));
    let a = &got[0];
    // Box 3 (the unjudged reject exactly at the add) takes the new box and box 1 goes: box 2.
    assert_eq!(a["box"], 2);
    assert_eq!(a["adjusting"], 2);
    assert_eq!(a["keys"], json!(["done", "none", "held", "overlap"]));
    assert_eq!((&a["after_move"], &a["undo_move"]), (&json!(2), &json!(2)));
    assert_eq!(a["undo_accept"], json!({"adjusting": -1, "add_live": true}));
    assert_eq!(a["saved_mark"], false);
    assert_eq!(a["saved_bbox"], json!([14, 14, 114, 214]));
    assert_eq!(a["rejected"], -1);
    assert_eq!(a["done"], -1);
    assert_eq!(
        a["done_key"], "accept",
        "the next suggestion answers to e again"
    );
    // The relabel (strength band 4) is what Accept box brings up.
    assert_eq!(a["next"], json!({"index": 1, "k": 1, "n": 3}));
    assert_eq!(a["tighten"], -1);
}

/// A pair made on this visit by a yes to a dataset check suggestion is treated as one made by
/// hand: the page shows it (both boxes carry the overlap mark, the box not looked at yet is in
/// the check pass) and a reviewed save records `overlaps_checked` as it does after a relabel by
/// hand or a drawn box. The accept alone ends the flag on the file, as the Rust twin does; the
/// save decides.
#[test]
fn a_pair_made_by_an_accepted_suggestion_reaches_the_save_as_one_made_by_hand() {
    if !have_node() {
        return;
    }
    // Box 1 (a dog) sits inside box 0 (a person): one object once it is a person (an open pair,
    // IoU 0.625, wholly inside), two objects now. The frame was saved with a pair looked at.
    let labels = json!({
        "version": 1, "status": "reviewed", "overlaps_checked": true,
        "boxes": [
            {"label": "person", "bbox": [10, 10, 50, 90], "source": "model", "state": "accepted", "score": 0.9},
            {"label": "dog", "bbox": [10, 10, 50, 60], "source": "model", "state": "accepted", "score": 0.6}
        ],
        "refine": [{"kind": "relabel", "target": [10, 10, 50, 60], "target_label": "dog", "label": "person", "score": 0.9}]
    });
    let mut plain = labels.clone();
    plain.as_object_mut().unwrap().remove("refine");
    let req = |extra: Value| {
        let mut r =
            json!({"op": "pair_on_save", "labels": labels, "classes": classes(), "hidden": []});
        for (k, v) in extra.as_object().unwrap() {
            r[k] = v.clone();
        }
        r
    };
    let got = node(&json!([
        req(json!({"answer": 0})),
        req(json!({"edits": [{"op": "relabel", "box": 1, "label": "person"}]})),
        req(json!({"labels": plain, "draw": {"label": "person", "bbox": [10, 10, 50, 60]}})),
        req(json!({})),
    ]));
    let (accepted, by_hand, drawn, untouched) = (&got[0], &got[1], &got[2], &got[3]);
    for g in [accepted, by_hand] {
        assert_eq!(g["overlaps"], json!([[0, 1]]), "{g}");
        assert_eq!(g["near"], json!({"0": 1, "1": 0}), "{g}");
        assert_eq!(g["on_save"], true, "{g}");
    }
    // The accepted box was looked at; its partner is in the check pass.
    assert_eq!(accepted["to_check"], json!([0]));
    assert_eq!(accepted["file_flag"], false, "the twin ends the flag");
    assert_eq!(by_hand["file_flag"], true);
    assert_eq!(drawn["overlaps"], json!([[0, 2]]), "{drawn}");
    assert_eq!(drawn["on_save"], true);
    assert_eq!(drawn["to_check"], json!([0, 1]));
    // No pair: nothing to record.
    assert_eq!(untouched["overlaps"], json!([]));
    assert_eq!(untouched["on_save"], false);
}

#[test]
fn an_overlap_on_screen_holds_the_check_back_until_answered() {
    if !have_node() {
        return;
    }
    // Two dogs overlapping at IoU 0.6 (an open pair, no stack), the suggestion drops box 1; a
    // verify on box 0.
    let labels = json!({
        "version": 1, "status": "reviewed",
        "boxes": [
            {"label": "dog", "bbox": [0, 0, 100, 100], "source": "model", "state": "accepted"},
            {"label": "dog", "bbox": [0, 0, 60, 100], "source": "model", "state": "accepted"}
        ],
        "overlap_suggestions": [{"a": [0, 0, 100, 100], "b": [0, 0, 60, 100], "verdict": "drop_b"}],
        "refine": [{"kind": "verify", "target": [0, 0, 100, 100], "target_label": "dog", "score": 0.3}]
    });
    let got = node(&json!([{
        "op": "overlap_first", "labels": labels, "classes": classes(), "hidden": [],
        "overlap_live_boxes": [{"index": 0, "a": 0, "b": 1}]
    }]));
    assert_eq!(
        got[0]["before"],
        json!({"overlaps": 1, "current": null, "y": "overlap"})
    );
    assert_eq!(
        got[0]["after"],
        json!({"overlaps": 0, "current": {"index": 0, "k": 1, "n": 1}, "y": "accept"})
    );
}

/// No on an overlap suggestion hides it on this visit (the dataset check's suggestion comes up
/// and the keys answer that), and the rule functions leave the label file as it was:
/// `R.ignoreOverlap` / `R.shownOverlaps` touch only their own list, so the labels, the save body
/// built from them and the `overlaps_checked` decision compare equal before and after; yes on the
/// same suggestion shows the comparison can tell. That the page keeps that list out of the labels
/// is `the_page_keeps_ignored_overlaps_out_of_the_labels`.
#[test]
fn no_on_an_overlap_hides_it_and_the_rules_leave_the_file_as_it_was() {
    if !have_node() {
        return;
    }
    let labels = json!({
        "version": 1, "status": "reviewed",
        "boxes": [
            {"label": "dog", "bbox": [0, 0, 100, 100], "source": "model", "state": "accepted"},
            {"label": "dog", "bbox": [0, 0, 60, 100], "source": "model", "state": "accepted"}
        ],
        "overlap_suggestions": [{"a": [0, 0, 100, 100], "b": [0, 0, 60, 100], "verdict": "drop_b"}],
        "refine": [{"kind": "verify", "target": [0, 0, 100, 100], "target_label": "dog", "score": 0.3}]
    });
    let got = node(&json!([{
        "op": "ignore_overlap", "labels": labels, "classes": classes(), "hidden": [],
        "overlap_live_boxes": [{"index": 0, "a": 0, "b": 1}]
    }]));
    let g = &got[0];
    assert_eq!(
        g["before"],
        json!({"overlaps": 1, "current": null, "yes": "overlap", "no": "ignore"})
    );
    assert_eq!(
        g["after"],
        json!({"overlaps": 0, "current": {"index": 0, "k": 1, "n": 1}, "yes": "accept", "no": "dismiss"})
    );
    assert_eq!(g["ignored"], json!([0]), "once, however often");
    assert_eq!(g["live_in_file"], 1, "the file still holds it, unanswered");
    assert_eq!(g["same_file"], true, "{g}");
    assert_eq!(g["same_body"], true, "{g}");
    assert_eq!(g["same_checked"], true, "{g}");
    assert_eq!(
        g["checked"], true,
        "the pair is still there: the save is the look"
    );
    assert_eq!(
        g["yes_changes_body"], true,
        "the comparison can see a change"
    );
}

/// The page side of an ignored overlap (assets/review.js, read as text): `overlapsIgnored`, the
/// list of overlaps ignored on this visit, appears only at its declaration, in
/// `liveSuggestions` (what shows), in `ignoreOverlap` (the one writer) and at `loadFrame`'s reset,
/// so it never reaches the labels or a save; and `ignoreOverlap` takes no undo snapshot and marks
/// nothing unsaved.
#[test]
fn the_page_keeps_ignored_overlaps_out_of_the_labels() {
    let src = std::fs::read_to_string(asset("review.js")).unwrap();
    // Where the two-space-indented `function <name>(` starts, and its text up to its `  }`.
    let body = |name: &str| -> (usize, &str) {
        let start = src
            .find(&format!("\n  function {name}("))
            .unwrap_or_else(|| panic!("no function {name} in review.js"));
        let len = src[start + 1..].find("\n  }\n").unwrap() + 4;
        (start, &src[start..start + 1 + len])
    };
    // Every use: where its line starts, and the line.
    let uses: Vec<(usize, &str)> = src
        .match_indices("overlapsIgnored")
        .map(|(at, _)| {
            let line_start = src[..at].rfind('\n').map_or(0, |i| i + 1);
            let line_end = at + src[at..].find('\n').unwrap();
            (line_start, src[line_start..line_end].trim())
        })
        .collect();
    let mut lines: Vec<&str> = uses.iter().map(|(_, l)| *l).collect();
    lines.dedup();
    assert_eq!(lines.len(), 4, "{lines:#?}");
    assert!(
        lines[0].starts_with("var overlapsIgnored = [];"),
        "{}",
        lines[0]
    );
    assert_eq!(
        lines[1],
        "function liveSuggestions() { return R.shownOverlaps(R.liveSuggestions(cur, dups), overlapsIgnored); }"
    );
    assert_eq!(
        lines[2],
        "overlapsIgnored = R.ignoreOverlap(overlapsIgnored, g);"
    );
    assert_eq!(lines[3], "overlapsIgnored = [];");
    let (ignore_at, ignore) = body("ignoreOverlap");
    let (load_at, load) = body("loadFrame");
    for (at, line) in &uses {
        if *line == lines[2] {
            assert!(
                *at > ignore_at && *at < ignore_at + ignore.len(),
                "the writer is ignoreOverlap"
            );
        }
        if *line == lines[3] {
            assert!(
                *at > load_at && *at < load_at + load.len(),
                "the reset is in loadFrame"
            );
        }
    }
    assert!(!ignore.contains("snapshot("), "no undo step: {ignore}");
    assert!(!ignore.contains("dirty"), "nothing unsaved: {ignore}");
}

#[test]
fn the_card_says_what_each_kind_suggests() {
    if !have_node() {
        return;
    }
    let req = |touch: bool| json!({"op": "cards", "labels": frame(), "classes": classes(), "hidden": [], "touch": touch});
    let got = node(&json!([req(false), req(true)]));
    let keys = got[0].as_array().unwrap();
    let touch = got[1].as_array().unwrap();
    // liveRefine is in file order: verify, add, relabel, tighten.
    assert_eq!(keys.len(), 4);
    let verify = &keys[0];
    assert_eq!(
        verify["head"],
        "No model found box 3 (car): is the label right?"
    );
    assert_eq!(verify["yes"], "Keep the label");
    assert_eq!(verify["no"], "Dismiss");
    assert_eq!(verify["no_bad"], false);
    assert_eq!(verify["short"], "Box 3: no model found it");
    assert_eq!(verify["score"], "score 0.20");
    let note = verify["note"].as_str().unwrap();
    assert!(
        note.contains("d rejects box 3")
            && note.contains("Too small or t (unsure) marks it")
            && note.contains("ends the suggestion")
            && note.contains("r dismisses")
            && !note.contains('{'),
        "{note}"
    );
    // An unsure box ends the suggestion by itself: no "then e" after t.
    assert!(
        !note.contains("then e") && !note.contains("t keeps"),
        "{note}"
    );
    // On a touch screen the note names the buttons, no key.
    let tnote = touch[0]["note"].as_str().unwrap();
    assert!(
        tnote.contains("No, reject")
            && tnote.contains("Too small or Unsure marks it")
            && tnote.contains("ends the suggestion")
            && !tnote.contains("then Keep the label")
            && !tnote.contains(" d ")
            && !tnote.contains('{'),
        "{tnote}"
    );

    let add = &keys[1];
    assert_eq!(add["head"], "Missing box: is the dashed box a person?");
    assert_eq!(add["yes"], "Accept: add this box");
    assert_eq!(add["no"], "Not an object");
    assert_eq!(add["no_bad"], true);
    assert_eq!(add["short"], "Missing person?");
    assert_eq!(add["score"], "score 0.90");
    // It takes the place of the two rejects nobody judged there.
    assert_eq!(
        add["note"],
        "Accepting puts it in the place of 2 rejected boxes here that nobody judged."
    );

    let relabel = &keys[2];
    assert_eq!(relabel["head"], "Box 1 is labelled person: is it a dog?");
    assert_eq!(relabel["yes"], "Accept: it is a dog");
    assert_eq!(relabel["no"], "Keep person");
    assert_eq!(relabel["note"], "");

    let tighten = &keys[3];
    assert_eq!(
        tighten["head"],
        "Box 5 (person): take the tighter box (dashed)?"
    );
    assert_eq!(tighten["yes"], "Accept the tighter box");
    assert_eq!(tighten["no"], "Keep my box");
    assert_eq!(tighten["short"], "Box 5: tighter box?");
    assert_eq!(tighten["said_yes"], "Box 5 takes the tighter box");
}

/// The closer look's box of a `tighten` can be larger than the label or shifted: "tighter" only
/// when it lies (almost) inside the label box, else "better-fitting"; the buttons stay accept /
/// keep my box.
#[test]
fn a_tighten_is_tighter_only_inside_the_label_and_else_better_fitting() {
    if !have_node() {
        return;
    }
    // Box 4 is [600, 300, 700, 500] (100 x 200).
    let with = |bbox: Value| {
        let mut f = frame();
        f["refine"][3]["bbox"] = bbox;
        json!({"op": "cards", "labels": f, "classes": classes(), "hidden": []})
    };
    let got = node(&json!([
        // Inside: tighter.
        with(json!([610, 310, 690, 490])),
        // 2 px past the right edge on an 82 x 180 box: 2.4% outside, still tighter.
        with(json!([620, 310, 702, 490])),
        // Larger than the label.
        with(json!([590, 290, 710, 510])),
        // Shifted: a fifth of it outside.
        with(json!([620, 300, 720, 500])),
    ]));
    let words: Vec<(&str, &str, &str, &str)> = got
        .iter()
        .map(|cards| {
            let t = &cards.as_array().unwrap()[3];
            (
                t["head"].as_str().unwrap(),
                t["short"].as_str().unwrap(),
                t["yes"].as_str().unwrap(),
                t["no"].as_str().unwrap(),
            )
        })
        .collect();
    let tighter = (
        "Box 5 (person): take the tighter box (dashed)?",
        "Box 5: tighter box?",
        "Accept the tighter box",
        "Keep my box",
    );
    let better = (
        "Box 5 (person): take the better-fitting box (dashed)?",
        "Box 5: better-fitting box?",
        "Accept the better-fitting box",
        "Keep my box",
    );
    assert_eq!(words, [tighter, tighter, better, better]);
}

#[test]
fn the_frame_shows_a_proposed_box_or_marks_the_box() {
    if !have_node() {
        return;
    }
    let got =
        node(&json!([{"op": "focus", "labels": frame(), "classes": classes(), "hidden": []}]));
    let f = got[0].as_array().unwrap();
    // verify: box 2 marked, no ghost, framed alone.
    assert_eq!(
        f[0],
        json!({"ghost": null, "mark": 2, "focus": [500, 0, 700, 100]})
    );
    // add: a ghost, no box selected, framed on the ghost.
    assert_eq!(
        f[1],
        json!({"ghost": [11, 11, 111, 211], "mark": -1, "focus": [11, 11, 111, 211]})
    );
    // relabel: box 0 marked.
    assert_eq!(
        f[2],
        json!({"ghost": null, "mark": 0, "focus": [300, 300, 400, 500]})
    );
    // tighten: box 4 marked, its ghost, both framed together.
    assert_eq!(
        f[3],
        json!({"ghost": [610, 310, 690, 490], "mark": 4, "focus": [600, 300, 700, 500]})
    );
}

fn answer(index: u64, yes: bool) -> Value {
    json!({"op": "answer", "labels": frame(), "classes": classes(), "hidden": [], "index": index, "yes": yes})
}

#[test]
fn an_answer_changes_the_file_as_the_twins_do_and_sets_the_page_flags() {
    if !have_node() {
        return;
    }
    let got = node(&json!([
        answer(1, true),
        answer(2, true),
        answer(3, true),
        answer(0, true),
        answer(1, false),
        answer(2, false),
        answer(0, false),
    ]));
    for (i, g) in got.iter().enumerate() {
        assert_eq!(g["ok"], true, "{i}: {g}");
        // The same file as acceptRefine / dismissRefine alone, once the page flags are off.
        assert_eq!(g["same_as_twin"], true, "{i}: {g}");
        // The undo snapshot (JSON) brings every suggestion back.
        assert_eq!(g["undone"], 4, "{i}");
        // Nothing private reaches the save body.
        let body = serde_json::to_string(&g["body"]).unwrap();
        assert!(!body.contains("\"_"), "{i}: {body}");
    }
    // add yes: the new box replaces the closest reject (box 3), the other (box 1) goes, so it is
    // now box 2 (0-based), selected, an accepted auto box marked looked at; the add leaves the
    // list (relabel, tighten, verify stay).
    let add = &got[0];
    assert_eq!(add["box"], 2);
    assert_eq!(add["selected"]["reason"], "refine");
    assert_eq!(add["selected"]["state"], "accepted");
    assert_eq!(add["selected"]["source"], "auto");
    assert_eq!(add["selected"]["label"], "person");
    assert_eq!(add["selected"]["bbox"], json!([11, 11, 111, 211]));
    assert_eq!(
        add["flags"][2],
        json!({"checked": true, "relabelled": false})
    );
    assert_eq!(add["body"]["boxes"].as_array().unwrap().len(), 4);
    assert_eq!(add["body"]["refine"].as_array().unwrap().len(), 3);
    // relabel yes: box 0 is a dog, the old class kept, flagged as relabelled like a relabel by
    // hand (an overlap suggestion that would drop it ends).
    let relabel = &got[1];
    assert_eq!(relabel["box"], 0);
    assert_eq!(relabel["selected"]["label"], "dog");
    assert_eq!(relabel["selected"]["model_label"], "person");
    assert_eq!(
        relabel["flags"][0],
        json!({"checked": true, "relabelled": true})
    );
    // tighten yes: box 4 takes the proposal, keeping its original.
    let tighten = &got[2];
    assert_eq!(tighten["box"], 4);
    assert_eq!(tighten["selected"]["bbox"], json!([610, 310, 690, 490]));
    assert_eq!(
        tighten["selected"]["orig_bbox"],
        json!([600, 300, 700, 500])
    );
    assert_eq!(
        tighten["flags"][4],
        json!({"checked": true, "relabelled": false})
    );
    // verify yes: answered kept, the box looked at, nothing else changes.
    let verify = &got[3];
    assert_eq!(verify["box"], 2);
    assert_eq!(verify["body"]["refine"][0]["answer"], "kept");
    assert_eq!(
        verify["flags"][2],
        json!({"checked": true, "relabelled": false})
    );
    assert_eq!(verify["live"], json!([1, 2, 3]));
    // No: answered dismissed, no box and no flag changes.
    for (g, idx) in [(&got[4], 1), (&got[5], 2), (&got[6], 0)] {
        assert_eq!(g["body"]["refine"][idx]["answer"], "dismissed");
        assert_eq!(g["body"]["boxes"], frame()["boxes"]);
        assert!(
            g["flags"]
                .as_array()
                .unwrap()
                .iter()
                .all(|f| f == &json!({"checked": false, "relabelled": false})),
            "{g}"
        );
        assert!(!g["live"].as_array().unwrap().contains(&json!(idx)));
    }
    // A no to the add leaves the boxes where they are: the selection goes nowhere.
    assert_eq!(got[4]["box"], -1);
}

#[test]
fn the_reviewers_own_edits_end_a_suggestion_by_themselves() {
    if !have_node() {
        return;
    }
    let live = |edits: Value| json!({"op": "live", "labels": frame(), "classes": classes(), "hidden": [], "edits": edits});
    let kinds = |v: &Value| -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|l| l["kind"].as_str().unwrap().to_string())
            .collect()
    };
    let got = node(&json!([
        live(json!([])),
        // verify on box 2: rejected, or rejected as too small, ends it.
        live(json!([{"op": "reject", "box": 2}])),
        live(json!([{"op": "too_small", "box": 2}])),
        // Unsure makes the box an ignore region, which the check never judges: it ends the
        // verify too (no y needed after d).
        live(json!([{"op": "unsure", "box": 2}])),
        // relabel on box 0: a relabel by hand ends it; tighten on box 4: a move ends it.
        live(json!([{"op": "relabel", "box": 0, "label": "cat"}])),
        live(json!([{"op": "move", "box": 4}])),
        // Unsure ends a relabel and a tighten of its box the same way.
        live(json!([{"op": "unsure", "box": 0}])),
        live(json!([{"op": "unsure", "box": 4}])),
        // Too small on the relabel's box: rejected, so it ends as well.
        live(json!([{"op": "too_small", "box": 0}])),
    ]));
    assert_eq!(kinds(&got[0]), ["verify", "add", "relabel", "tighten"]);
    assert_eq!(kinds(&got[1]), ["add", "relabel", "tighten"]);
    assert_eq!(kinds(&got[2]), ["add", "relabel", "tighten"]);
    assert_eq!(kinds(&got[3]), ["add", "relabel", "tighten"]);
    assert_eq!(kinds(&got[4]), ["verify", "add", "tighten"]);
    assert_eq!(kinds(&got[5]), ["verify", "add", "relabel"]);
    assert_eq!(kinds(&got[6]), ["verify", "add", "tighten"]);
    assert_eq!(kinds(&got[7]), ["verify", "add", "relabel"]);
    assert_eq!(kinds(&got[8]), ["verify", "add", "tighten"]);
}

#[test]
fn an_unsure_box_cannot_be_answered_and_taking_it_back_reopens_the_suggestion() {
    if !have_node() {
        return;
    }
    // The page holds a verify on box 2 as current; the reviewer presses t: an e now finds no live
    // suggestion of that index (acceptRefine refuses, the file stays as it is), and taking the
    // mark back makes it live again (nothing was answered).
    let mut labels = frame();
    labels["boxes"][2]["difficult"] = json!(true);
    let got = node(&json!([
        {"op": "answer_any", "labels": labels, "classes": classes(), "hidden": [], "index": 0},
        {"op": "live", "labels": frame(), "classes": classes(), "hidden": [],
         "edits": [{"op": "unsure", "box": 2}, {"op": "sure", "box": 2}]},
    ]));
    assert_eq!(got[0], json!({"ok": false, "same": true}));
    assert_eq!(
        got[1].as_array().unwrap()[0]["kind"],
        "verify",
        "{}",
        got[1]
    );
}

#[test]
fn a_relabel_accepted_ends_the_overlap_suggestion_on_that_box() {
    if !have_node() {
        return;
    }
    let labels = json!({
        "version": 1, "status": "reviewed",
        "boxes": [
            {"label": "dog", "bbox": [0, 0, 100, 100], "source": "model", "state": "accepted"},
            {"label": "dog", "bbox": [0, 0, 60, 100], "source": "model", "state": "accepted"}
        ],
        "overlap_suggestions": [{"a": [0, 0, 100, 100], "b": [0, 0, 60, 100], "verdict": "drop_b"}],
        "refine": [{"kind": "relabel", "target": [0, 0, 60, 100], "target_label": "dog", "label": "cat", "score": 0.9}]
    });
    let got = node(&json!([{
        "op": "relabel_ends_overlap", "labels": labels, "classes": classes(), "hidden": [],
        "overlap_live_boxes": [{"index": 0, "a": 0, "b": 1}]
    }]));
    assert_eq!(got[0], json!([1, 0]));
}

#[test]
fn refine_kind_goes_to_the_queue_only_with_auto_refine() {
    if !have_node() {
        return;
    }
    let cases = [
        ("refine_kind", "add", "refine", true),
        ("refine_kind", "add", "overlaps", false),
        ("refine_kind", "add", "", false),
        ("refine_kind", "", "refine", false),
        ("auto", "refine", "refine", true),
        ("status", "any", "refine", true),
        ("camera", "", "", false),
    ];
    let req: Vec<Value> = cases
        .iter()
        .map(|(n, v, a, _)| json!({"op": "sends", "name": n, "value": v, "auto": a}))
        .collect();
    let got = node(&Value::Array(req));
    for (c, g) in cases.iter().zip(&got) {
        assert_eq!(g, &json!(c.3), "{c:?}");
    }
}

#[test]
fn a_save_keeps_answers_and_drops_page_fields_of_suggestions() {
    if !have_node() {
        return;
    }
    let labels = json!({
        "version": 1, "status": "reviewed", "boxes": [],
        "refine": [
            {"kind": "verify", "target": [0, 0, 10, 10], "answer": "kept", "_seen": true, "why": "x"},
            {"kind": "add", "bbox": [0, 0, 10, 10], "label": "person", "answer": "dismissed", "_k": 1}
        ]
    });
    let got = node(&json!([
        {"op": "for_save", "labels": labels},
        {"op": "for_save", "labels": {"version": 1, "boxes": []}},
    ]));
    assert_eq!(
        got[0]["refine"],
        json!([
            {"kind": "verify", "target": [0, 0, 10, 10], "answer": "kept", "why": "x"},
            {"kind": "add", "bbox": [0, 0, 10, 10], "label": "person", "answer": "dismissed"}
        ])
    );
    // A file without suggestions goes as it was.
    assert_eq!(got[1], json!({"version": 1, "boxes": []}));
}

/// The session line counts effort in boxes (`boxDecisions`): boxes pending when served that the
/// save decides, a box made by accepting a suggestion, and boxes drawn by hand. A box decided
/// before the visit, a duplicate, a too-small box, a dismissal and a box of a "don't want" class
/// the save rejected unseen are no decision of the reviewer's.
#[test]
fn the_session_counts_the_boxes_decided_and_drawn_on_this_visit() {
    if !have_node() {
        return;
    }
    let pending = |label: &str, extra: Value| {
        let mut b = json!({"label": label, "bbox": [0, 0, 50, 50], "source": "auto", "state": "pending", "score": 0.6});
        for (k, v) in extra.as_object().unwrap() {
            b[k] = v.clone();
        }
        b
    };
    let labels = json!({
        "version": 1,
        "status": "unreviewed",
        "boxes": [
            // 0: left pending, a prediction: the save accepts it.
            pending("person", json!({"source": "model", "origin": "prediction"})),
            // 1: rejected by the reviewer.
            pending("car", json!({})),
            // 2: a stacked duplicate the save rejects.
            pending("dog", json!({})),
            // 3: accepted before this visit.
            pending("person", json!({"state": "accepted"})),
            // 4: dismissed by a run, never judged.
            pending("person", json!({"state": "rejected", "reason": "auto_dismissed"})),
            // 5: a hidden class the save rejects unseen.
            pending("cat", json!({})),
            // 6: a human box from an earlier visit.
            pending("person", json!({"source": "human", "state": "added"})),
            // 7: rejected as too small.
            pending("truck", json!({})),
            // 8: accepted by the reviewer.
            pending("car", json!({})),
        ]
    });
    let edits = json!([{"box": 1, "op": "reject"}, {"box": 7, "op": "too_small"}]);
    let got = node(&json!([
        {"op": "box_decisions", "labels": labels, "edits": edits, "accept": [8], "duplicate": [2], "hide": [5],
         "draw": [{"label": "person", "bbox": [1, 1, 9, 9]}, {"label": "car", "bbox": [2, 2, 8, 8]}]},
        // A frame seen again (Back): nothing is pending any more, nothing counts.
        {"op": "box_decisions", "labels": frame()},
        // A yes to the dataset check's add: a new box, accepted.
        {"op": "box_decisions", "labels": frame(), "answer": 1, "classes": classes(), "hidden": []},
        // Nothing to count.
        {"op": "box_decisions", "labels": {"version": 1, "boxes": []}},
    ]));
    assert_eq!(
        got[0],
        json!({"decided": 3, "accepted": 2, "rejected": 1, "drawn": 2}),
        "0 and 8 accepted, 1 rejected; 2, 3, 4, 5, 6 and 7 are no decision of this visit"
    );
    assert_eq!(
        got[1],
        json!({"decided": 0, "accepted": 0, "rejected": 0, "drawn": 0})
    );
    assert_eq!(
        got[2],
        json!({"decided": 1, "accepted": 1, "rejected": 0, "drawn": 0})
    );
    assert_eq!(
        got[3],
        json!({"decided": 0, "accepted": 0, "rejected": 0, "drawn": 0})
    );
}

/// A frame the queue served as a random pick keeps its mark however the reviewer comes back to it
/// (passed with Next, saved after Back or a reload), and a frame never served as one is never
/// marked: its own value goes back as loaded.
#[test]
fn a_served_random_pick_is_marked_on_every_save_of_the_session() {
    if !have_node() {
        return;
    }
    let item = |frame: &str, random: bool| json!({"frame": frame, "random_pick": random});
    let got = node(&json!([
        {"op": "served_picks", "max": 10,
         "items": [item("a", true), item("b", false), item("c", true), item("a", true), {"frame": "d"}],
         "loads": [{"frame": "a"}, {"frame": "b"}, {"frame": "c", "own": "random"},
                   {"frame": "d", "own": "stratified"}, {"frame": "e"}]},
        // A reload: the list kept in sessionStorage (junk dropped), nothing served since.
        {"op": "served_picks", "max": 10, "stored": ["a", 7, null, "c"],
         "loads": [{"frame": "a"}, {"frame": "x", "own": "random"}]},
        // Nothing stored or a damaged value: an empty list.
        {"op": "served_picks", "max": 10, "stored": {"a": true}, "loads": [{"frame": "a"}]},
        // At most `max`, the oldest go.
        {"op": "served_picks", "max": 2,
         "items": [item("a", true), item("b", true), item("c", true)],
         "loads": [{"frame": "a"}, {"frame": "c"}]},
    ]));
    assert_eq!(got[0]["picks"], json!(["a", "c"]));
    assert_eq!(
        got[0]["saves"],
        json!(["random", null, "random", "stratified", null]),
        "a after Back is still a pick; b, d and e were never served as one"
    );
    assert_eq!(got[1]["picks"], json!(["a", "c"]));
    assert_eq!(got[1]["saves"], json!(["random", "random"]));
    assert_eq!(got[2], json!({"picks": [], "saves": [null]}));
    assert_eq!(got[3]["picks"], json!(["b", "c"]));
    assert_eq!(got[3]["saves"], json!([null, "random"]));
}

/// "auto-label found nothing of: ..." only when the last run neither proposed a box nor voted on
/// one: a re-label (`model:<name>@<device>`) or a labelers run that found an object somebody had
/// boxed already annotates that box (`labelers`), and saying it found nothing was false there.
#[test]
fn auto_run_found_nothing_counts_the_boxes_it_voted_on() {
    if !have_node() {
        return;
    }
    let model_run =
        json!({"at": "t", "labeler": "model:mine-4@ort:cuda:0", "classes": ["person", "car"]});
    let labelers_run =
        json!({"at": "t", "labeler": "mm-gdino-tiny + rfdetr-large", "classes": ["car"]});
    let model_box = |labelers: Value| json!({"label": "car", "bbox": [0.0, 0.0, 10.0, 10.0], "source": "model", "state": "pending", "labelers": labelers});
    let got = node(&json!([
        // A re-label that voted on the model's box: it found it.
        {"op": "found_nothing", "labels": {"auto_run": model_run, "boxes": [model_box(json!({"mine-4": 0.9}))]}},
        // A vote of another model (an earlier run) is not this run's.
        {"op": "found_nothing", "labels": {"auto_run": model_run, "boxes": [model_box(json!({"other": 0.9}))]}},
        // A labelers run's votes are keyed by labeler (`gdino`, `rfdetr`).
        {"op": "found_nothing", "labels": {"auto_run": labelers_run, "boxes": [model_box(json!({"rfdetr": 0.7}))]}},
        // A box the run proposed.
        {"op": "found_nothing", "labels": {"auto_run": labelers_run, "boxes": [
            {"label": "car", "bbox": [0.0, 0.0, 10.0, 10.0], "source": "auto", "state": "pending"}]}},
        // Nothing at all, and boxes without votes.
        {"op": "found_nothing", "labels": {"auto_run": labelers_run, "boxes": []}},
        {"op": "found_nothing", "labels": {"auto_run": model_run, "boxes": [model_box(json!({}))]}},
        // No run, a run of the time before class lists: nothing said. An empty key is no vote.
        {"op": "found_nothing", "labels": {"boxes": []}},
        {"op": "found_nothing", "labels": {"auto_run": {"at": "t", "labeler": "x"}, "boxes": []}},
        {"op": "found_nothing", "labels": {"auto_run": model_run, "boxes": [model_box(json!({"": 0.5}))]}},
    ]));
    assert_eq!(
        got,
        vec![
            json!(false),
            json!(true),
            json!(false),
            json!(false),
            json!(true),
            json!(true),
            json!(false),
            json!(false),
            json!(true)
        ]
    );
}
