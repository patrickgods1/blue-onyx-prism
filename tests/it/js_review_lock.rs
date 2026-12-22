//! The lock of a save on the Review tab: the rule (`ReviewRules.lockRule`, `assets/review-rules.js`:
//! what is stopped while a save and the next frame's load are on their way) and the part that applies
//! it (`assets/review-lock.js`: keys and presses held across the lock, the time limit, what waits for
//! the lock's end, when it shows).
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI), which
//! makes a missing `node` a failure: a skip must not read as a pass there.
#![allow(clippy::unwrap_used)]

use crate::js_harness::{asset, have_node, run_node_ok};

/// `process.argv[2]`: review-rules.js.
const RULE: &str = r#"
const assert = require('assert');
require(process.argv[2]);
const rule = globalThis.ReviewRules.lockRule;
const key = (k, o) => Object.assign({ type: 'keydown', place: 'page', key: k, ctrl: false, alt: false }, o);
const at = (type, place) => ({ type: type, place: place || 'page' });
const STOPS = ['pointerdown', 'mousedown', 'click', 'dblclick', 'beforeinput', 'input', 'change', 'submit'];
assert.deepStrictEqual(globalThis.ReviewRules.LOCK_STOPS, ['keydown'].concat(STOPS));
const ENDS = ['keyup', 'pointerup', 'pointercancel', 'lostpointercapture'];

// No lock, nothing stale: everything passes.
STOPS.concat(ENDS).forEach((t) => assert.strictEqual(rule(false, false, at(t)), 'pass', t));
['s', 'ArrowRight', 'Enter'].forEach((k) => assert.strictEqual(rule(false, false, key(k)), 'pass', k));

// Locked, or begun under a lock: the same answers.
[[true, false], [false, true], [true, true]].forEach(([on, stale]) => {
  const r = (ev) => rule(on, stale, ev);
  // What edits is stopped wherever it is on the page; a press loses its default with the mousedown
  // (the focus stays, no select opens), so the pointerdown keeps its own.
  STOPS.forEach((t) => assert.strictEqual(r(at(t)), t === 'pointerdown' ? 'browser' : 'block', t));
  // What ends a gesture always passes; moves and the wheel edit nothing.
  ENDS.concat(['pointermove', 'wheel', 'touchmove', 'scroll']).forEach((t) => assert.strictEqual(r(at(t)), 'pass', t));
  // Keys that act or type; Ctrl / Cmd + S would open the browser's own save.
  ['s', 'S', 'g', 'z', '3', '?', ' ', 'Enter', 'ArrowRight', 'ArrowUp', 'Delete', 'Backspace'].forEach(
    (k) => assert.strictEqual(r(key(k)), 'block', k));
  assert.strictEqual(r(key('s', { ctrl: true })), 'block');
  assert.strictEqual(r(key('Z', { ctrl: true })), 'block');
  // Scrolling, the focus and the browser's shortcuts stay possible.
  ['PageDown', 'PageUp', 'Home', 'End', 'Tab', 'F5', 'Shift', 'Escape'].forEach(
    (k) => assert.strictEqual(r(key(k)), 'browser', k));
  assert.strictEqual(r(key('r', { ctrl: true })), 'browser');
  assert.strictEqual(r(key('ArrowLeft', { alt: true })), 'browser', 'history back');
  // A slider changes the view only: a finger still moves it, End too, and the page hears of both.
  STOPS.forEach((t) => assert.strictEqual(r(at(t, 'slider')), 'pass', t));
  assert.strictEqual(r(key('End', { place: 'slider' })), 'browser');
  assert.strictEqual(r(key('s', { place: 'slider' })), 'block');
  // A select takes these keys as another choice (Windows); its box's class is an edit.
  ['Home', 'End', 'PageUp', 'PageDown', 'Enter', ' ', 'ArrowDown', 'c'].forEach(
    (k) => assert.strictEqual(r(key(k, { place: 'field' })), 'block', k));
  assert.strictEqual(r(key('Tab', { place: 'field' })), 'browser');
  // ... and open with these.
  assert.strictEqual(r(key('F4', { place: 'field' })), 'block');
  assert.strictEqual(r(key('ArrowDown', { place: 'field', alt: true })), 'block');
  assert.strictEqual(r(key('F4', { alt: true })), 'browser', 'closes the window');
  STOPS.forEach((t) => assert.strictEqual(r(at(t, 'field')), t === 'pointerdown' ? 'browser' : 'block', t));
  // Keys that only set a held state reach the page (Space may still be down on the next frame, where
  // a drag then pans); the browser does nothing with them. An open dialog's stay its own.
  assert.strictEqual(r(key(' ', { hold: true })), 'page');
  assert.strictEqual(r(key(' ', { hold: true, place: 'dialog' })), 'pass');
  // Leaving through a link, and the shell's own controls.
  STOPS.forEach((t) => assert.strictEqual(r(at(t, 'link')), 'pass', t));
  ['link', 'shell'].forEach((place) => {
    assert.strictEqual(r(key('Enter', { place: place })), 'browser');
    assert.strictEqual(r(key('s', { place: place })), 'block', 'a shortcut wherever the focus is');
  });
  // An open dialog (sign in again) has every key.
  ['s', 'Enter', ' ', 'Backspace'].forEach((k) => assert.strictEqual(r(key(k, { place: 'dialog' })), 'pass', k));
});
console.log('ok');
"#;

/// `process.argv[2]`: review-rules.js, `[3]`: review-lock.js. The clock is the test's own.
const LOCK: &str = r#"
const assert = require('assert');
let now = 0, id = 0, timers = [];
globalThis.setTimeout = (fn, ms) => { timers.push({ id: ++id, at: now + ms, fn: fn }); return id; };
globalThis.clearTimeout = (x) => { timers = timers.filter((t) => t.id !== x); };
const tick = (ms) => {
  const end = now + ms;
  for (;;) {
    const t = timers.filter((x) => x.at <= end).sort((a, b) => a.at - b.at)[0];
    if (!t) break;
    timers = timers.filter((x) => x !== t); now = t.at; t.fn();
  }
  now = end;
};
require(process.argv[2]);
require(process.argv[3]);
const L = globalThis.ReviewLock;

const target = () => { const on = []; return { on: on, addEventListener: (t, f, capture) => { assert.strictEqual(capture, true, t); on.push([t, f]); } }; };
const page = () => {
  const root = target(), doc = target(), shown = [];
  const none = () => null;
  doc.dialog = false; doc.body = { closest: none, out: true }; doc.documentElement = { closest: none, out: true };
  doc.querySelector = (q) => { assert.strictEqual(q, 'dialog[open]'); return doc.dialog ? {} : null; };
  const lock = L.init({ root: root, doc: doc, holds: (ev) => ev.key === 'h', show: (t) => shown.push(t) });
  // An element of kind `sel` (what `closest` finds), in the Review root or not.
  const el = (sel, out) => ({ closest: (q) => (q === sel ? {} : null), out: out });
  root.contains = (t) => !t.out;
  // Fires one event, at the document's listeners and, inside the root, at the root's: whether the
  // page's own handlers get it, and whether its default stays.
  const fire = (type, o) => {
    const ev = Object.assign({ type: type, target: { closest: none }, detail: /click|mousedown/.test(type) ? 1 : 0 }, o);
    let page = true, dflt = true;
    ev.stopImmediatePropagation = () => { page = false; };
    ev.preventDefault = () => { dflt = false; };
    doc.on.concat(ev.target.out ? [] : root.on).forEach(([t, f]) => { if (t === type && page) f(ev); });
    return page ? (dflt ? 'pass' : 'no default') : (dflt ? 'browser' : 'block');
  };
  const down = (k, o) => fire('keydown', Object.assign({ key: k, code: 'Key' + k }, o));
  const up = (k) => fire('keyup', { key: k, code: 'Key' + k });
  return { lock, doc, shown, fire, down, up, el };
};

(async () => {
  // Every type the rule stops is listened to; without a lock all pass.
  let q = page();
  const types = globalThis.ReviewRules.LOCK_STOPS;
  types.forEach((t) => assert.strictEqual(q.fire(t, { key: 's', detail: 0 }), 'pass', t));
  let mine = q.lock.start('Saving', () => {});
  types.forEach((t) => assert.strictEqual(q.fire(t, { key: 's', detail: 0 }), t === 'pointerdown' ? 'browser' : 'block', t));
  // Where: a link leaves, a slider moves, a select's keys and the shell's Enter.
  const range = 'input[type="range"]', field = 'select, input';
  assert.strictEqual(q.fire('click', { target: q.el('a[href]') }), 'pass');
  assert.strictEqual(q.fire('input', { target: q.el(range) }), 'pass');
  assert.strictEqual(q.fire('change', { target: q.el(field) }), 'block');
  assert.strictEqual(q.down('End', { target: q.el(field) }), 'block');
  assert.strictEqual(q.down('End', { target: q.el(range) }), 'browser');
  assert.strictEqual(q.down('End'), 'browser', 'the page scrolls');
  assert.strictEqual(q.down('Enter', { target: q.el('a[href]', true) }), 'browser');
  assert.strictEqual(q.down('Enter', { target: q.el('button', true) }), 'browser', 'the shell');
  assert.strictEqual(q.down('Enter', { target: q.el('button') }), 'block');
  // No focus: keys land on the body, or on html, outside the root.
  [q.doc.body, q.doc.documentElement].forEach((t) => {
    assert.strictEqual(q.down('Enter', { target: t }), 'block');
    assert.strictEqual(q.down('s', { target: t }), 'block');
  });
  // Outside Review the pointer does what it does.
  ['pointerdown', 'mousedown', 'click'].forEach((t) => assert.strictEqual(q.fire(t, { target: q.el('button', true) }), 'pass', t));
  // Cmd counts as Ctrl, Alt is seen; a key that sets a held state reaches the page.
  assert.strictEqual(q.down('s', { metaKey: true }), 'block');
  assert.strictEqual(q.down('r', { metaKey: true }), 'browser');
  assert.strictEqual(q.down('r', { ctrlKey: true }), 'browser');
  assert.strictEqual(q.down('ArrowLeft', { altKey: true }), 'browser');
  assert.strictEqual(q.down('h'), 'no default');
  // One the browser had under the lock: its repeats after it are not the page's either.
  assert.strictEqual(q.down('Escape'), 'browser');
  q.lock.end(mine);
  assert.strictEqual(q.down('Escape', { repeat: true }), 'browser');
  assert.strictEqual(q.down('Escape'), 'pass');

  // A key held into the lock, and one pressed in it: stopped after it too, until pressed again.
  let p = page();
  assert.strictEqual(p.down('ArrowRight'), 'pass');
  assert.strictEqual(p.down('ArrowRight', { repeat: true }), 'pass', 'an ordinary repeat');
  let me = p.lock.start('Saving', () => {});
  assert.strictEqual(p.lock.on(), true);
  assert.strictEqual(p.down('ArrowRight', { repeat: true }), 'block');
  assert.strictEqual(p.down('d'), 'block');
  p.lock.end(me);
  assert.strictEqual(p.lock.on(), false);
  assert.strictEqual(p.down('ArrowRight', { repeat: true }), 'block', 'held since before the save');
  assert.strictEqual(p.down('d', { repeat: true }), 'block', 'held since the save');
  // No keyup needed (macOS sends none for S while Cmd is down): the next press counts.
  assert.strictEqual(p.down('d'), 'pass');
  assert.strictEqual(p.down('d', { repeat: true }), 'pass');
  assert.strictEqual(p.up('ArrowRight'), 'pass');
  // Held with no repeat seen during the lock (a short one).
  p.down('a'); me = p.lock.start('Saving', () => {}); p.lock.end(me);
  assert.strictEqual(p.down('a', { repeat: true }), 'block');
  // Space held on a button since before the lock does not click it when let go; else it does.
  p.down(' '); me = p.lock.start('Saving', () => {}); p.lock.end(me);
  assert.strictEqual(p.up(' '), 'no default');
  p.down(' ');
  assert.strictEqual(p.up(' '), 'pass');
  // Pressed and let go in the lock: neither.
  me = p.lock.start('Saving', () => {});
  assert.strictEqual(p.down(' '), 'block');
  assert.strictEqual(p.up(' '), 'no default');
  p.lock.end(me);

  // A press across the end of the lock, or its start, clicks nothing; the next one does.
  p = page();
  me = p.lock.start('Saving', () => {});
  assert.strictEqual(p.fire('pointerdown'), 'browser');
  assert.strictEqual(p.fire('mousedown'), 'block');
  p.lock.end(me);
  assert.strictEqual(p.fire('pointerup'), 'pass');
  assert.strictEqual(p.fire('mousedown'), 'block', 'a finger: the mouse events come at the lift');
  assert.strictEqual(p.fire('click'), 'block');
  assert.strictEqual(p.fire('click', { detail: 0 }), 'pass', 'a click by key or script is no press');
  assert.strictEqual(p.fire('pointerdown'), 'pass');
  me = p.lock.start('Saving', () => {}); p.lock.end(me);
  p.fire('pointerup');
  assert.strictEqual(p.fire('click'), 'block', 'down since before the save');
  assert.strictEqual(p.fire('dblclick', { detail: 2 }), 'block');
  // ... let go during it, the click only after it (a finger's mouse events come later).
  p.fire('pointerdown'); me = p.lock.start('Saving', () => {}); p.fire('pointerup'); p.lock.end(me);
  assert.strictEqual(p.fire('click'), 'block');
  p.fire('pointerdown'); p.fire('pointerup');
  assert.strictEqual(p.fire('click'), 'pass');
  assert.strictEqual(p.fire('dblclick', { detail: 2 }), 'pass');
  // The click that saves: its pointer is up by then, so the next click is free.
  me = p.lock.start('Saving', () => {}); p.lock.end(me);
  assert.strictEqual(p.fire('click'), 'pass');
  // A press that ended before the save is over: by a cancel (a finger that scrolled), or outside Review.
  [['pointercancel'], ['pointerup', { target: p.el('button', true) }]].forEach(([t, o]) => {
    p.fire('pointerdown'); p.fire(t, o);
    me = p.lock.start('Saving', () => {}); p.lock.end(me);
    assert.strictEqual(p.fire('click'), 'pass', t);
  });

  // It shows after SHOW_MS only, follows `say`, and goes with the lock.
  p = page();
  me = p.lock.start('Saving', () => {});
  tick(L.SHOW_MS - 1); p.lock.say(me, 'Loading'); p.lock.end(me); tick(L.SHOW_MS);
  assert.deepStrictEqual(p.shown, [], 'a fast save shows nothing');
  me = p.lock.start('Saving', () => {});
  tick(L.SHOW_MS); p.lock.say(me, 'Loading'); p.lock.end(me);
  assert.deepStrictEqual(p.shown, ['Saving', 'Loading', '']);
  p.lock.say(me, 'late');
  assert.deepStrictEqual(p.shown, ['Saving', 'Loading', ''], 'over: nothing more is said');

  // Work that is no event waits for the end, in order.
  const ran = [];
  await p.lock.whenFree(() => ran.push('at once'));
  me = p.lock.start('Saving', () => {});
  const last = p.lock.whenFree(() => ran.push('first')).then(() => p.lock.whenFree(() => { ran.push('second'); return 7; }));
  assert.deepStrictEqual(ran, ['at once']);
  p.lock.end(me);
  assert.strictEqual(await last, 7);
  assert.deepStrictEqual(ran, ['at once', 'first', 'second']);
  // Several wait: in order, each told whether the save landed; one that throws stops no other.
  for (const landed of [false, true]) {
    ran.length = 0;
    me = p.lock.start('Saving', () => {});
    const jobs = [1, 2, 3].map((n) => p.lock.whenFree((ok) => { ran.push([n, ok]); if (n === 1) throw new Error('mine'); }));
    me.landed = landed;
    p.lock.end(me);
    assert.deepStrictEqual(ran, [[1, landed], [2, landed], [3, landed]]);
    await assert.rejects(jobs[0], /mine/);
    await Promise.all(jobs.slice(1));
  }
  await p.lock.whenFree((ok) => assert.strictEqual(ok, true, 'no save: as if it landed'));

  // The time limit: the requests are aborted, `late` runs while the page is still locked, then it
  // is free. The save it was no longer holds anything: its own `end` does not end the next one.
  let late = 0;
  const old = p.lock.start('Saving', () => { late++; assert.strictEqual(p.lock.on(), true); assert.strictEqual(old.live, false); });
  tick(L.MAX_MS - 1);
  assert.strictEqual(old.live, true);
  tick(1);
  assert.deepStrictEqual([late, old.live, old.signal.aborted, p.lock.on()], [1, false, true, false]);
  me = p.lock.start('Saving', () => {});
  p.lock.end(old); p.lock.say(old, 'late');
  assert.strictEqual(p.lock.on(), true);
  assert.strictEqual(me.signal.aborted, false);
  p.lock.end(me);
  tick(10 * L.MAX_MS);
  assert.strictEqual(late, 1, 'an ended lock has no limit left');
  // Whatever `late` does, the page is free after it.
  me = p.lock.start('Saving', () => { throw new Error('late failed'); });
  assert.throws(() => tick(L.MAX_MS), /late failed/);
  assert.strictEqual(p.lock.on(), false);

  // The sign-in dialog holds the request: no limit meanwhile, its keys are its own; the time
  // counts from when it closes.
  p = page();
  late = 0;
  me = p.lock.start('Saving', () => { late++; });
  p.doc.dialog = true;
  assert.strictEqual(p.down('s'), 'pass');
  tick(3 * L.MAX_MS);
  assert.deepStrictEqual([late, me.live], [0, true]);
  p.doc.dialog = false;
  p.fire('close');
  tick(L.MAX_MS - 1);
  assert.strictEqual(late, 0);
  tick(1);
  assert.strictEqual(late, 1);
  // Open for a moment only: the whole time again too.
  me = p.lock.start('Saving', () => { late++; });
  tick(L.MAX_MS - 10); p.fire('close'); tick(L.MAX_MS - 1);
  assert.deepStrictEqual([late, me.live], [1, true]);
  tick(1);
  assert.strictEqual(late, 2);
  p.fire('close');
  tick(3 * L.MAX_MS);
  assert.strictEqual(late, 2, 'no lock, no limit');
  console.log('ok');
})();
"#;

#[test]
fn the_rule_says_what_a_save_stops() {
    if have_node() {
        run_node_ok(RULE, &[asset("review-rules.js").as_os_str()]);
    }
}

#[test]
fn the_lock_covers_held_keys_presses_and_its_time_limit() {
    if have_node() {
        run_node_ok(
            LOCK,
            &[
                asset("review-rules.js").as_os_str(),
                asset("review-lock.js").as_os_str(),
            ],
        );
    }
}
