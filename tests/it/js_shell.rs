//! The page shell (`assets/shell.js`) in `node`. Its pure part (`PrismShell`): which rail badges a
//! `GET /v1/train/summary` answer shows (Review: frames to review once counted; Refine: dataset
//! check suggestions to answer; Jobs: running, else paused, else queued jobs), with the short text
//! a badge shows and the exact count it says to a screen reader. On a stub page: the rail's own
//! poll (`?rail=1`, sooner while counting), the row menus and the settings file's notice.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{asset, have_node, run_node_ok};

const DRIVER: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);   // no `document`: the pure part only
const S = vm.runInContext('PrismShell', ctx);
const plain = v => JSON.parse(JSON.stringify(v));

for (const [n, text] of [[0, '0'], [7, '7'], [999, '999'], [1000, '1k'], [1099, '1k'], [1100, '1.1k'],
    [9999, '9.9k'], [10000, '10k'], [16420, '16k'], [250000, '250k']]) {
  assert.strictEqual(S.short(n), text, String(n));
}

const none = {review: null, refine: null, jobs: null};
assert.deepStrictEqual(plain(S.badges(null)), none);
const idle = {running: 0, paused: 0, queued: 0};
assert.deepStrictEqual(plain(S.badges({counted: true, frames_queued: 0, open_relabel_add: null, jobs: idle})), none);
// Still counting: no Review badge (a 0 or a stale number would mislead), the others still show.
assert.deepStrictEqual(plain(S.badges({counted: false, frames_queued: 0, open_relabel_add: [0, 2],
  jobs: {running: 0, paused: 1, queued: 2}})), {
  review: null,
  refine: {text: '2', label: '2 suggestions to answer'},
  jobs: {text: 'paused', label: '1 job paused, 2 queued'},
});
assert.deepStrictEqual(plain(S.badges({counted: true, frames_queued: 1, frames_to_review: 9, open_relabel_add: [1, 0],
  jobs: {running: 2, paused: 0, queued: 1}})), {
  review: {text: '1', label: '1 frame to review'},
  refine: {text: '1', label: '1 suggestion to answer'},
  jobs: {text: 'running', label: '2 jobs running, 1 queued'},
});
// A queued job alone says so (it read "running").
assert.deepStrictEqual(plain(S.badges({counted: true, frames_queued: 0, jobs: {running: 0, paused: 0, queued: 1}})).jobs,
  {text: 'queued', label: '1 job queued'});
assert.deepStrictEqual(plain(S.badges({counted: true, frames_queued: 16420, open_relabel_add: [0, 0]})), {
  review: {text: '16k', label: '16420 frames to review'}, refine: null, jobs: null,
});
// Frames outside the Review list are no badge: the badge is the Review list's count.
assert.deepStrictEqual(plain(S.badges({counted: true, frames_queued: 0, frames_to_review: 40})).review, null);
assert.strictEqual(S.show, undefined, 'nothing that needs a page');
console.log('ok');
"#;

/// shell.js on a stub page (no rail, no drawer): the PrismPoll it makes, the requests it sends,
/// the timers it sets and the document's listeners.
const PAGE: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const on = {}, timers = [], sent = [];
const fire = (type, ev) => (on[type] || []).forEach(f => f(ev || {}));
const menu = name => ({name, open: false, summary: {focused: 0, focus() { this.focused++; }},
  querySelector(sel) { return sel === 'summary' ? this.summary : null; }});
const a = menu('a'), b = menu('b');
const openMenus = () => [a, b].filter(d => d.open);
let made = null, started = 0, kicks = 0, answer = null;
const poll = {start() { started++; }, kick() { kicks++; }};
const ctx = vm.createContext({
  window: {addEventListener() {}},
  document: {
    addEventListener(type, f) { (on[type] = on[type] || []).push(f); },
    getElementById: () => null,
    querySelectorAll(sel) { assert.strictEqual(sel, 'details.row-menu[open]'); return openMenus(); },
    querySelector(sel) { return sel === 'details.row-menu[open]' ? openMenus()[0] || null : null; }
  },
  PrismPoll: {create(o) { made = o; return poll; }},
  PrismFetch: {send(url) { sent.push(url); return Promise.resolve({ok: true, status: 200, body: {success: true, summary: answer}}); }},
  PrismDom: {clear() {}, el() { return {setAttribute() {}}; }},
  PrismLive: {onConfig() {}},
  setTimeout(f, ms) { timers.push({f, ms}); }
});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const inside = d => ({target: {closest: sel => (sel === 'details.row-menu' ? d : null)}});
"#;

/// Off the Train tabs the rail polls on its own, asking `?rail=1` (the server spaces its walks);
/// while the review folder is first counted it asks again 5 s later, six times at most, and
/// again after a counted answer. `onSummary` listeners share that one poll.
#[test]
fn the_rail_poll_asks_sooner_only_while_counting() {
    if !have_node() {
        return;
    }
    let driver = format!(
        "{PAGE}{}",
        r#"
(async () => {
  fire('DOMContentLoaded');
  assert.strictEqual(started, 1, 'no #train-strip: the rail polls itself');
  assert.strictEqual(made.period, 60000);
  answer = {counted: false};
  for (let i = 0; i < 8; i++) await made.run();
  assert.ok(sent.every(u => u === '/v1/train/summary?rail=1'), sent.join());
  assert.deepStrictEqual(timers.map(t => t.ms), [5000, 5000, 5000, 5000, 5000, 5000], 'six sooner asks');
  timers[0].f();
  assert.strictEqual(kicks, 1, 'a sooner ask is a kick of the one poll');
  answer = {counted: true};
  await made.run();
  answer = {counted: false};
  await made.run();
  assert.strictEqual(timers.length, 7, 'a counted answer resets the sooner asks');
  // A listener (Home's counts) gets the last summary at once, then every new one.
  const got = [];
  ctx.PrismShell.onSummary(s => got.push(s.counted));
  answer = {counted: true};
  await made.run();
  assert.deepStrictEqual(got, [false, true]);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"#
    );
    run_node_ok(&driver, &[asset("shell.js").as_os_str()]);
}

/// A row's "..." menu (`details.row-menu`) closes on a click outside it and when another opens;
/// Esc closes it and puts the focus back on its summary.
#[test]
fn a_row_menu_closes_outside_and_on_esc() {
    if !have_node() {
        return;
    }
    let driver = format!(
        "{PAGE}{}",
        r#"
a.open = true;
fire('click', inside(a));
assert.ok(a.open, 'a click inside keeps it open');
b.open = true;
fire('click', inside(b));
assert.ok(!a.open && b.open, 'another one opening closes it');
fire('click', {target: {closest: () => null}});
assert.ok(!b.open, 'a click outside closes it');
a.open = true;
fire('keydown', {key: 'Enter'});
assert.ok(a.open, 'only Esc');
fire('keydown', {key: 'Escape'});
assert.ok(!a.open, 'Esc closes it');
assert.strictEqual(a.summary.focused, 1, 'the focus goes back to its summary');
console.log('ok');
"#
    );
    run_node_ok(&driver, &[asset("shell.js").as_os_str()]);
}

/// U1: the notice that the settings file cannot be used, on a stub page: it comes and goes with the
/// `GET /v1/config` answers, holds the server's words as text, and is left alone while they stay
/// the same (a screen reader would say an alert that is written again). Its pure part, with the
/// question the Config page asks only where a save replaces the file.
const NOTICE: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
let writes = 0;
class El {
  constructor(tag) { this.tag = tag; this.children = []; this.attrs = {}; this.own = ''; this.hid = false; this.open = false; }
  get firstChild() { return this.children[0] || null; }
  appendChild(c) { writes++; this.children.push(c); return c; }
  removeChild(c) { writes++; this.children = this.children.filter(x => x !== c); return c; }
  setAttribute(k, v) { this.attrs[k] = v; }
  set textContent(t) { writes++; this.own = t; this.children = []; }
  get textContent() { return this.own + this.children.map(c => c.textContent).join(''); }
  set hidden(v) { writes++; this.hid = v; }
  get hidden() { return this.hid; }
  set innerHTML(v) { throw new Error('markup: ' + v); }
}
const box = new El('div'); box.hid = true;
let onConfig = null;
const ctx = vm.createContext({
  window: {addEventListener() {}},
  document: {addEventListener() {}, createElement: t => new El(t), getElementById: id => (id === 'file-notice' ? box : null),
    querySelectorAll: () => [], querySelector: () => null},
  PrismPoll: {create: () => ({start() {}, kick() {}})},
  PrismLive: {onConfig(f) { onConfig = f; }},
});
vm.runInContext(fs.readFileSync(process.argv[3], 'utf8'), ctx);   // dom.js
vm.runInContext(src, ctx);
const S = ctx.PrismShell;
const refused = why => ({revision: 7, fileNotice: {line: 'The service cannot use it.', more: ['What is wrong: ' + why, 'File: /x'], saveReplaces: true}});
const later = {fileNotice: {line: 'From a later version.', more: ['Install it.'], saveReplaces: false}};
const fine = {revision: 7, fileError: null, fileNotice: null};

for (const none of [null, undefined, {}, fine]) {
  assert.strictEqual(S.fileNotice(none), null);
  assert.strictEqual(S.saveQuestion(none), null);
}
assert.strictEqual(S.fileNotice(later).line, 'From a later version.');
assert.strictEqual(S.saveQuestion(later), null, 'that save is refused: nothing to ask');
assert.ok(/copy of the file is kept/.test(S.saveQuestion(refused('x'))));

const said = f => { writes = 0; f(); return writes; };
assert.strictEqual(said(() => onConfig(fine)), 0, 'nothing to show, nothing touched');
assert.ok(box.hidden);
const bad = '<img src=x onerror=alert(1)>';
assert.ok(said(() => onConfig(refused(bad))) > 0);
assert.ok(!box.hidden);
const d = box.children[0];
assert.strictEqual(d.tag, 'details');
assert.strictEqual(d.className, 'more-line');
assert.strictEqual(d.children[0].tag, 'summary');
assert.strictEqual(d.children[0].textContent, 'The service cannot use it. More');
assert.deepStrictEqual(d.children.slice(1).map(c => [c.tag, c.textContent]),
  [['p', 'What is wrong: ' + bad], ['p', 'File: /x']]);
d.open = true;                                                    // the reader pressed More
assert.strictEqual(said(() => onConfig(refused(bad))), 0, 'the same words are not said again');
assert.ok(box.children[0] === d && d.open, 'More stays open');
onConfig(refused('another reason'));
assert.ok(/another reason/.test(box.textContent));
onConfig(fine);
assert.ok(box.hidden && box.children.length === 0, 'gone without a reload');
onConfig(later);
assert.ok(!box.hidden && /later version/.test(box.textContent));
console.log('ok');
"#;

#[test]
fn the_settings_file_notice_comes_and_goes_and_is_said_once() {
    if !have_node() {
        return;
    }
    run_node_ok(
        NOTICE,
        &[asset("shell.js").as_os_str(), asset("dom.js").as_os_str()],
    );
}

#[test]
fn the_rail_badges_show_what_waits_and_say_the_exact_count() {
    if !have_node() {
        return;
    }
    run_node_ok(DRIVER, &[asset("shell.js").as_os_str()]);
}
