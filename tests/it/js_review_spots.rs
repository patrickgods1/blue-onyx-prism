//! The Review tab's repeats (`assets/review-spots.js` `repeatOf`): what the reviewer decided at a
//! box's spot on the camera's other frames (a verdict from `REPEAT_MIN` agreeing decisions at
//! `REPEAT_SHARE`, mixed otherwise; the frame itself, another frame size, another object class or a
//! spot under `REPEAT_IOU` do not count), a reviewed save replacing its frame's decisions
//! (`noteHistory`, which skips what is no verdict on the spot) and the Bulk tools' reset
//! (`forgetHistories`).
//!
//! [`DRIVER`] was first run against the repeats code of `assets/review.js` before it moved to its
//! own file (68c68cf, in the same `init` shell): the same answers.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI), which
//! makes a missing `node` a failure: a skip must not read as a pass there.
#![allow(clippy::unwrap_used)]

use crate::js_harness::{asset, have_node, run_node_ok};

/// `process.argv[2]`: the module; review-rules.js is read beside it, first, as the page loads it.
const DRIVER: &str = r#"
const assert = require('assert');
const path = require('path');
globalThis.window = globalThis;
require(path.join(path.dirname(process.argv[2]), 'review-rules.js'));
require(process.argv[2]);

(async () => {
  const flush = () => new Promise((r) => setImmediate(r));
  const F = (n) => 'day/gate/2026-11-26/f' + n + '.jpg';
  const d = (n, state, extra) => Object.assign({ frame: F(n), label: 'person', bbox: [10, 10, 50, 90], state, width: 640, height: 360 }, extra || {});
  let cur = { frame: F(0), width: 640, height: 360 };
  let answer = { decisions: [] }, refreshed = 0;
  const S = globalThis.ReviewSpots.init({
    api: () => Promise.resolve(answer), postJson: () => Promise.resolve({}), say: () => {},
    refresh: () => refreshed++, current: () => cur
  });
  const box = { source: 'auto', label: 'person', bbox: [12, 10, 52, 90] };
  async function history(list) {
    S.forgetHistories();
    answer = { decisions: list };
    S.loadHistory('gate');
    await flush();
  }

  assert.strictEqual(S.camOf(F(0)), 'gate');
  assert.strictEqual(S.repeatOf(box), null, 'no history loaded');
  // Two rejections agree: rejected, with the commonest reason.
  await history([d(1, 'rejected', { reject_reason: 'ir_glare' }), d(2, 'rejected', { reject_reason: 'ir_glare' }), d(3, 'rejected')]);
  assert.strictEqual(refreshed, 1, 'the frame on screen is drawn again once the history comes');
  assert.deepStrictEqual(S.repeatOf(box), { verdict: 'rejected', n: 3, acc: 0, rej: 3, total: 3, reason: 'ir_glare' });
  // One is under REPEAT_MIN.
  await history([d(1, 'rejected')]);
  assert.strictEqual(S.repeatOf(box), null);
  // Accepted: no reason.
  await history([d(1, 'accepted'), d(2, 'accepted'), d(3, 'rejected', { reject_reason: 'other_object' }), d(4, 'accepted'), d(5, 'accepted')]);
  assert.deepStrictEqual(S.repeatOf(box), { verdict: 'accepted', n: 4, acc: 4, rej: 1, total: 5, reason: null });
  // Mixed: no verdict.
  await history([d(1, 'accepted'), d(2, 'accepted'), d(3, 'rejected'), d(4, 'rejected')]);
  assert.deepStrictEqual(S.repeatOf(box), { verdict: null, n: 0, acc: 2, rej: 2, total: 4, reason: null });
  // What does not count: this frame, another size, another object, another spot.
  await history([d(0, 'rejected'), d(1, 'rejected', { width: 1280 }), d(2, 'rejected', { label: 'car' }),
    d(3, 'rejected', { bbox: [300, 10, 340, 90] }), d(4, 'rejected')]);
  assert.strictEqual(S.repeatOf(box), null);
  // Drawn boxes have no repeats.
  await history([d(1, 'rejected'), d(2, 'rejected')]);
  assert.strictEqual(S.repeatOf(Object.assign({}, box, { source: 'human' })), null);
  assert.strictEqual(S.repeatOf(box).verdict, 'rejected');
  // A reviewed save replaces the frame's decisions; a duplicate, too small or dismissed box is no verdict.
  S.noteHistory(F(1), { boxes: [
    { source: 'auto', label: 'person', bbox: [10, 10, 50, 90], state: 'accepted' },
    { source: 'auto', label: 'person', bbox: [10, 10, 50, 90], state: 'rejected', reject_reason: 'duplicate' },
    { source: 'auto', label: 'person', bbox: [10, 10, 50, 90], state: 'rejected', reason: 'auto_dismissed' },
    { source: 'human', label: 'person', bbox: [10, 10, 50, 90], state: 'added' }
  ] }, 640, 360);
  assert.deepStrictEqual(S.repeatOf(box), { verdict: null, n: 0, acc: 1, rej: 1, total: 2, reason: null });
  // Nothing on screen: the history loads, nothing is drawn.
  cur = null;
  const n = refreshed;
  await history([d(1, 'rejected')]);
  assert.strictEqual(refreshed, n);
  assert.strictEqual(S.repeatOf(box), null);
  assert.deepStrictEqual([S.REPEAT_MIN, S.REPEAT_IOU, S.ACCEPT_SPOT_IOU], [2, 0.6, 0.8]);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#;

#[test]
fn repeats_suggest_from_agreeing_decisions_at_the_same_spot() {
    if !have_node() {
        return;
    }
    run_node_ok(DRIVER, &[asset("review-spots.js").as_os_str()]);
}
