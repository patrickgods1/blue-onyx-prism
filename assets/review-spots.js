// Review tab, what the reviewer and the labelers runs remember of a camera (/train/review; loaded
// before review.js): the repeats (the reviewer's earlier decisions at the same spot, from
// GET /v1/review/history, kept up to date after each reviewed save) and the spots (GET
// /v1/review/spots: parked spots; Forget this spot, Camera moved). Each is fetched once per
// camera. `init` takes from review.js `api`, `postJson`, `say`, `refresh` (draw the frame and the
// panel again once an answer comes) and `current` (the labels answer on screen); it returns the
// constants (src/collect/labels/repeats/tests.rs checks them) and what the card and the edits use.
// The spot actions that edit boxes stay in review.js beside the other edits: Shift+T
// (parkSelected), the repeats' Reject button (repeatRejects, rejectRepeats) and "Reject / accept
// this spot on all <camera> frames" (spotEverywhere).
(function () {
  'use strict';

  function init(c) {
    var api = c.api, postJson = c.postJson, say = c.say, refresh = c.refresh, current = c.current;
    var R = globalThis.ReviewRules;
    var iou = R.iou, sameObject = R.sameObject, isDismissal = R.isDismissal;

    // ---- repeats: the reviewer's earlier decisions at the same spot of this camera -------------

    // A spot counts as decided when at least REPEAT_MIN earlier decisions there (IoU >= REPEAT_IOU,
    // the same object class) agree REPEAT_SHARE of the time. Only a suggestion: nothing is decided
    // on load.
    var REPEAT_IOU = 0.6, REPEAT_MIN = 2, REPEAT_SHARE = 0.8;
    var ACCEPT_SPOT_IOU = 0.8;           // "accept this spot everywhere" (server: ACCEPT_SPOT_IOU)
    var histories = {};                  // camera -> {decisions} (GET /v1/review/history)

    function camOf(frame) { return String(frame || '').split('/')[1] || ''; }

    // The camera's history, once per camera and folder (kept up to date by noteHistory).
    function loadHistory(cam) {
      if (!cam || histories[cam]) return;
      histories[cam] = { decisions: [] };
      api('/v1/review/history?camera=' + encodeURIComponent(cam)).then(function (j) {
        histories[cam] = { decisions: j.decisions || [] };
        var cur = current();
        if (cur && camOf(cur.frame) === cam) refresh();
      }).catch(function () { /* no hint: the review works without it */ });
    }

    // A decision of the reviewer's own (the server's rule, repeats.rs `counts`). A duplicate is no
    // verdict on the spot: another box stays on the object there. Too small neither: a real object,
    // only too small to label.
    function lookedAt(b) {
      return b.source !== 'human' && (b.state === 'accepted' || b.state === 'rejected') &&
        b.reject_reason !== 'duplicate' && b.reject_reason !== 'too_small' &&
        !isDismissal(b.reason) &&
        ['low_score', 'other_class', 'repeat_spot', 'parked_spot'].indexOf(b.reason) < 0;
    }

    // After a reviewed save: the frame's decisions replace its earlier ones in the history.
    function noteHistory(frame, body, w, h) {
      var hist = histories[camOf(frame)];
      if (!hist) return;
      hist.decisions = hist.decisions.filter(function (d) { return d.frame !== frame; });
      body.boxes.filter(lookedAt).forEach(function (b) {
        hist.decisions.unshift({ frame: frame, label: b.label, bbox: b.bbox, state: b.state,
          reject_reason: b.reject_reason, width: w, height: h });
      });
    }

    // What the reviewer decided at box b's spot on the camera's other frames: null (fewer than
    // REPEAT_MIN decisions), else {verdict: 'accepted' | 'rejected' | null (mixed), n (of the
    // verdict), acc, rej, total, reason (the commonest reject reason)}.
    function repeatOf(b) {
      var cur = current();
      if (!cur || !b || b.source === 'human') return null;
      var hist = histories[camOf(cur.frame)];
      if (!hist) return null;
      var acc = 0, rej = 0, why = {};
      hist.decisions.forEach(function (d) {
        if (d.frame === cur.frame || d.width !== cur.width || d.height !== cur.height ||
          !sameObject(d.label, b.label) || iou(d.bbox, b.bbox) < REPEAT_IOU) return;
        if (d.state === 'accepted') acc++;
        else { rej++; if (d.reject_reason) why[d.reject_reason] = (why[d.reject_reason] || 0) + 1; }
      });
      var total = acc + rej;
      var top = Object.keys(why).sort(function (x, y) { return why[y] - why[x]; })[0] || null;
      if (total < REPEAT_MIN) return null;
      var r = { verdict: null, n: 0, acc: acc, rej: rej, total: total, reason: top };
      if (rej >= REPEAT_MIN && rej / total >= REPEAT_SHARE) { r.verdict = 'rejected'; r.n = rej; }
      else if (acc >= REPEAT_MIN && acc / total >= REPEAT_SHARE) { r.verdict = 'accepted'; r.n = acc; r.reason = null; }
      return r;
    }

    // ---- spots: what labelers runs remember of this camera (collect/labels/spots.rs) -----------

    var spots = {};                      // camera -> GET /v1/review/spots

    // The camera's spots, once per camera and folder.
    function loadSpots(cam) {
      if (!cam || spots[cam]) return;
      spots[cam] = { parked: {} };
      api('/v1/review/spots?camera=' + encodeURIComponent(cam)).then(function (j) {
        spots[cam] = j;
        var cur = current();
        if (cur && camOf(cur.frame) === cam) refresh();
      }).catch(function () { /* no line on the card: the review works without it */ });
    }

    function reloadSpots(cam) { delete spots[cam]; loadSpots(cam); }

    // The live parked spot that takes box b: the exact label at the accept IoU (spots::parked_at).
    function parkedSpot(b) {
      var cur = current();
      var s = cur && spots[camOf(cur.frame)];
      var list = s && s.parked ? s.parked[cur.width + 'x' + cur.height] || [] : [];
      return list.filter(function (p) {
        return !p.retired && p.label === b.label && iou(p.bbox, b.bbox) >= ACCEPT_SPOT_IOU;
      })[0] || null;
    }

    // The date of the parked spot behind box b: the run's mark, else a live spot it sits on.
    function parkedSince(b) {
      if (b.parked && b.parked.since) return b.parked.since;
      var p = parkedSpot(b);
      return p ? p.from : null;
    }

    function forgetSpot(p) {
      var cur = current();
      if (!cur) return;
      var cam = camOf(cur.frame);
      postJson('/v1/review/spots/retire', { camera: cam, width: cur.width, height: cur.height, label: p.label, bbox: p.bbox }).then(function () {
        reloadSpots(cam);
        say('Spot forgotten: auto-label runs no longer accept boxes there.');
      }).catch(function (e) { say(e.message, true); });
    }

    // Panel options: the view changed, so what was learned about its places is wrong. Counts first.
    function cameraMoved() {
      var cur = current();
      var cam = cur ? camOf(cur.frame) : '';
      if (!cam) { say('Open a frame of the camera first.', true); return; }
      api('/v1/review/spots?camera=' + encodeURIComponent(cam)).then(function (j) {
        if (!window.confirm('Camera ' + cam + ' moved? This forgets ' + (j.live || 0) + ' spot(s): parked spots retire, and your rejections from before now stop hiding boxes. Reviewed frames stay as they are.')) return null;
        return postJson('/v1/review/spots/moved', { camera: cam }).then(function () {
          reloadSpots(cam);
          say('Spots of ' + cam + ' forgotten (' + (j.live || 0) + ').');
        });
      }).catch(function (e) { say(e.message, true); });
    }

    // Bulk tools: a bulk change decided boxes of these cameras (loaded again when next needed).
    function forgetHistories() { histories = {}; }

    return {
      REPEAT_IOU: REPEAT_IOU, REPEAT_MIN: REPEAT_MIN, ACCEPT_SPOT_IOU: ACCEPT_SPOT_IOU,
      camOf: camOf, loadHistory: loadHistory, noteHistory: noteHistory, repeatOf: repeatOf,
      forgetHistories: forgetHistories, loadSpots: loadSpots, reloadSpots: reloadSpots,
      parkedSpot: parkedSpot, parkedSince: parkedSince, forgetSpot: forgetSpot, cameraMoved: cameraMoved
    };
  }

  globalThis.ReviewSpots = { init: init };
})();
