//! The Review tab's keys (`assets/review-keys.js`): the one table (`KEYS`) behind the resolver,
//! the table under Panel options, the `?` overlay, the hints and sentences review.js builds and
//! the "Keys changed" notice; the resolver (`resolve`: which key acts, which stays the browser's,
//! which repeats); the zoom / fit key's choice; which fields take a key themselves (`typing`).
//!
//! Rewritten on purpose with the home-row keymap (P5a): the expected keymap below is the user's
//! decision, so a change to it is a change of that decision, never a fixture to refresh.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI), which
//! makes a missing `node` a failure: a skip must not read as a pass there.
#![allow(clippy::unwrap_used)]

use crate::js_harness::{asset, have_node, run_node_ok};
use std::path::PathBuf;

/// The keymap and the resolver. `process.argv[2]`: the module.
const RESOLVE: &str = r#"
const assert = require('assert');
require(process.argv[2]);
const K = globalThis.ReviewKeys;

// The keymap the user decided (every action's keys, in order; the first is what hints show).
const MAP = {
  'class': '1-9, 0', reason: 'Shift+1-9',
  'prev-box': 'q', 'next-box': 'w', 'suggest-yes': 'e', 'suggest-no': 'r', unsure: 't',
  accept: 'a', save: 's, Enter, Ctrl/Cmd+S', reject: 'd', 'zoom-fit': 'f', 'next-frame': 'g',
  undo: 'z, Ctrl/Cmd+Z', duplicate: 'x', 'accept-likely': 'c', image: 'v', spotlight: 'b',
  'accept-proposals': 'Shift+A', 'reject-rest': 'Shift+D', 'keep-best': 'Shift+X',
  'prev-frame': 'Shift+G', empty: 'Shift+E', park: 'Shift+T', quarter: 'Shift+Q', 'image-reset': 'Shift+0',
  'delete': 'Delete, Backspace', escape: 'Esc', nudge: 'left, right, up, down', keys: '?', hide: 'h',
  labels: 'l', hidden: 'i', overview: 'o', darker: '[', brighter: ']', flatter: '{', steeper: '}', pan: 'Space'
};
const actions = [...new Set(K.KEYS.filter((r) => r.action).map((r) => r.action))];
assert.deepStrictEqual(actions.slice().sort(), Object.keys(MAP).sort(), 'one action per decided key');
for (const a of actions) assert.strictEqual(K.labels(a), MAP[a], a);
assert.strictEqual(K.label('save'), 's');
assert.strictEqual(K.label('undo'), 'z');
assert.strictEqual(K.label('nope'), '');
assert.strictEqual(K.hint('class'), '1-9', 'the card button keeps its short hint');
assert.strictEqual(K.hint('reject'), 'd');

// Every action that decides acts once per press; so do o, Shift+Q, h (held) and the zoom / fit
// toggle. The arrows, brackets, box steps and undo repeat, as before.
const DECIDES = ['accept', 'reject', 'park', 'class', 'duplicate', 'keep-best', 'suggest-yes', 'suggest-no',
  'unsure', 'reason', 'accept-likely', 'accept-proposals', 'reject-rest', 'empty', 'delete', 'save',
  'next-frame', 'prev-frame'];
for (const a of DECIDES) assert.ok(actions.includes(a), a);
for (const r of K.KEYS) {
  if (r.action && DECIDES.includes(r.action)) assert.ok(r.once, 'a decision acts once: ' + r.action);
}
assert.deepStrictEqual(actions.filter(K.once).sort(), DECIDES.concat(['overview', 'quarter', 'hide', 'zoom-fit']).sort());
for (const a of ['nudge', 'darker', 'brighter', 'flatter', 'steeper', 'next-box', 'prev-box', 'undo']) assert.ok(!K.once(a), a);

// Events. `on`: the frame (no field). Every state flag on unless a test says otherwise.
const on = { tagName: 'CANVAS' };
const ev = (key, o) => Object.assign({ key, code: '', shiftKey: false, ctrlKey: false, metaKey: false, altKey: false, repeat: false, target: on }, o || {});
const ALL = { reason: true, quarter: true, selected: true, route: () => 'overlap' };
const res = (e, s) => K.resolve(e, s === undefined ? ALL : s);

// Every binding resolves to its action (the event a keyboard sends for it).
const eventOf = (r) => {
  if (r.code) {
    const code = r.action === 'reason' ? 'Digit4' : (r.action === 'image-reset' ? 'Digit0' : 'Digit7');
    return ev(r.shift === true ? '$' : '7', { code, shiftKey: r.shift === true });
  }
  if (r.char != null) return ev(r.char, { shiftKey: r.char === '?' || r.char === '{' || r.char === '}' });
  const letter = r.key.length === 1 && r.key !== ' ';
  return ev(letter && r.shift === true ? r.key.toUpperCase() : r.key,
    { shiftKey: r.shift === true, ctrlKey: !!r.ctrl });
};
let bound = 0;
for (const r of K.KEYS) {
  if (!r.action) { assert.ok(r.key == null && r.char == null && !r.code, 'a shown row has no key'); continue; }
  assert.strictEqual(res(eventOf(r)), r.action, JSON.stringify(r));
  bound++;
}
assert.strictEqual(bound, 45);

// Nothing unlisted acts: every letter with and without Shift, with Ctrl / Cmd, and other keys.
const letterActs = {};
K.KEYS.forEach((r) => { if (r.action && r.key && r.key.length === 1 && r.key !== ' ') letterActs[(r.ctrl ? 'c' : (r.shift ? 'S' : '')) + r.key] = r.action; });
for (const c of 'abcdefghijklmnopqrstuvwxyz') {
  assert.strictEqual(res(ev(c)), letterActs[c] || null, c);
  assert.strictEqual(res(ev(c.toUpperCase(), { shiftKey: true })), letterActs['S' + c] || null, 'Shift+' + c);
  assert.strictEqual(res(ev(c, { ctrlKey: true })), letterActs['c' + c] || null, 'Ctrl+' + c);
  assert.strictEqual(res(ev(c, { metaKey: true })), letterActs['c' + c] || null, 'Cmd+' + c);
}
// The old keys that moved are no keys now: no aliases.
for (const c of 'jknpuy') assert.strictEqual(res(ev(c)), null, c);
for (const k of ['Tab', 'F5', 'Home', 'End', 'PageDown', '/', ';', ',', '.', '-', '=', 'Shift', 'Control', 'CapsLock']) {
  assert.strictEqual(res(ev(k)), null, k);
}
assert.strictEqual(res(ev('1', { code: 'Digit1', ctrlKey: true })), null, 'Ctrl+1 switches tabs');
assert.strictEqual(res(ev('ArrowLeft', { ctrlKey: true })), null);

// Caps Lock: the letter arrives uppercase without Shift, lowercase with it.
assert.strictEqual(res(ev('D')), 'reject');
assert.strictEqual(res(ev('d', { shiftKey: true })), 'reject-rest');
assert.strictEqual(res(ev('G')), 'next-frame');
assert.strictEqual(res(ev('g', { shiftKey: true })), 'prev-frame');
// Characters carry their Shift.
assert.strictEqual(res(ev('?', { shiftKey: true })), 'keys');
assert.strictEqual(res(ev('?')), 'keys');
assert.strictEqual(res(ev('{', { shiftKey: true })), 'flatter');
assert.strictEqual(res(ev('}', { shiftKey: true })), 'steeper');
assert.strictEqual(res(ev('[')), 'darker');
// Digits by code: AZERTY's unshifted digit row sends symbols, its shifted one digits.
assert.strictEqual(res(ev('&', { code: 'Digit1' })), 'class');
assert.strictEqual(res(ev('5', { code: 'Numpad5' })), 'class');
assert.strictEqual(res(ev('7', { code: 'Numpad7' })), 'class');
// The pad without a digit (NumLock off; Shift on Windows, which sends no shiftKey) is no class.
assert.strictEqual(res(ev('ArrowUp', { code: 'Numpad8' })), 'nudge');
assert.strictEqual(res(ev('ArrowUp', { code: 'Numpad8' }), Object.assign({}, ALL, { selected: false })), null);
for (const [key, code] of [['Insert', 'Numpad0'], ['End', 'Numpad1'], ['Clear', 'Numpad5'], ['PageUp', 'Numpad9'], ['Delete', 'NumpadDecimal']]) {
  const want = key === 'Delete' ? 'delete' : null;
  assert.strictEqual(res(ev(key, { code })), want, key + '/' + code);
}
// A Digit code counts whatever the key says: US-International's Shift+6 is a dead key.
assert.strictEqual(res(ev('Dead', { code: 'Digit6', shiftKey: true })), 'reason');
assert.strictEqual(res(ev('Dead', { code: 'Digit6' })), 'class');
assert.strictEqual(res(ev('1', { code: 'Digit1', shiftKey: true })), 'reason');
assert.strictEqual(res(ev('!', { code: 'Digit1', shiftKey: true })), 'reason');
assert.strictEqual(res(ev(')', { code: 'Digit0', shiftKey: true })), 'image-reset');
assert.strictEqual(res(ev(')', { code: 'Digit0', shiftKey: true }), Object.assign({}, ALL, { reason: false })), 'image-reset');
// Shift+1-9 only with a box to give the reason to.
assert.strictEqual(res(ev('!', { code: 'Digit1', shiftKey: true }), Object.assign({}, ALL, { reason: false })), null);

// Ctrl / Cmd: S saves, Z undoes; never with Alt (AltGr is Ctrl+Alt) or Shift.
assert.strictEqual(res(ev('s', { ctrlKey: true })), 'save');
assert.strictEqual(res(ev('s', { metaKey: true })), 'save');
assert.strictEqual(res(ev('S', { ctrlKey: true })), 'save', 'Caps Lock');
assert.strictEqual(res(ev('z', { ctrlKey: true })), 'undo');
assert.strictEqual(res(ev('z', { metaKey: true })), 'undo');
assert.strictEqual(res(ev('s', { ctrlKey: true, altKey: true })), null, 'AltGr+S');
assert.strictEqual(res(ev('z', { ctrlKey: true, altKey: true })), null, 'AltGr+Z');
assert.strictEqual(res(ev('s', { altKey: true })), null, 'Alt+S');
assert.strictEqual(res(ev('d', { altKey: true })), null, 'Alt+D');
assert.strictEqual(res(ev('Z', { ctrlKey: true, shiftKey: true })), null, 'Ctrl+Shift+Z is the browser\'s redo');
assert.strictEqual(res(ev('S', { ctrlKey: true, shiftKey: true })), null);
assert.strictEqual(res(ev('y', { ctrlKey: true })), null, 'Ctrl+Y');
// Held: Ctrl+S is swallowed (no save dialog, one save); Ctrl+Z steps back like z.
assert.strictEqual(res(ev('s', { ctrlKey: true, repeat: true })), 'held');
assert.strictEqual(res(ev('z', { ctrlKey: true, repeat: true })), 'undo');

// A held key: a once action is 'held' (swallowed, nothing done), the others repeat.
for (const r of K.KEYS) {
  if (!r.action) continue;
  const e = Object.assign(eventOf(r), { repeat: true });
  assert.strictEqual(res(e), K.once(r.action) ? 'held' : r.action, 'held ' + JSON.stringify(r));
}
assert.strictEqual(res(ev('d', { repeat: true })), 'held');
assert.strictEqual(res(ev('w', { repeat: true })), 'next-box');
assert.strictEqual(res(ev('ArrowUp', { repeat: true })), 'nudge');

// A field that takes the key: everything is the field's, Ctrl / Cmd+S and +Z too.
const input = { tagName: 'INPUT', type: 'text' };
const area = { tagName: 'TEXTAREA' };
assert.strictEqual(res(ev('d', { target: input })), null);
assert.strictEqual(res(ev('s', { ctrlKey: true, target: input })), null);
assert.strictEqual(res(ev('z', { ctrlKey: true, target: area })), null);
assert.strictEqual(res(ev('z', { metaKey: true, target: area })), null);
const box = { tagName: 'INPUT', type: 'checkbox' };
assert.strictEqual(res(ev('d', { target: box })), 'reject', 'a checkbox takes no letter');
assert.strictEqual(res(ev('s', { ctrlKey: true, target: box })), 'save');
// A box's class select: its navigation keys are its own, a letter is a shortcut.
const sel = { tagName: 'SELECT', classList: { contains: (c) => c === 'bx-label' } };
assert.strictEqual(res(ev('ArrowDown', { target: sel })), null);
assert.strictEqual(res(ev('a', { target: sel })), 'accept');
// An open dialog keeps every key, Ctrl+S and Esc too.
const open = Object.assign({}, ALL, { dialog: true });
for (const e of [ev('d'), ev('s', { ctrlKey: true }), ev('Escape'), ev('?')]) assert.strictEqual(res(e, open), null);
assert.strictEqual(res(ev('d'), Object.assign({}, ALL, { dialog: () => true })), null, 'a function is asked');

// Enter and Space on a button, a summary or a checkbox are the element's; a held Enter on a
// button is swallowed (each repeat would click again: a second Save is "save anyway").
const btn = { tagName: 'BUTTON' };
assert.strictEqual(res(ev('Enter', { target: btn })), null);
assert.strictEqual(res(ev('Enter', { target: btn, repeat: true })), 'held');
assert.strictEqual(res(ev(' ', { target: btn })), null);
assert.strictEqual(res(ev(' ', { target: { tagName: 'SUMMARY' } })), null);
assert.strictEqual(res(ev('Enter', { target: box })), null);
assert.strictEqual(res(ev('Enter')), 'save');
assert.strictEqual(res(ev('Enter', { shiftKey: true })), 'save');
assert.strictEqual(res(ev('d', { target: btn })), 'reject', 'letters still act on a focused button');

// The suggestion keys: 'none' (nothing to answer) leaves the key to the browser, the route is
// asked only for them, and a held one answers nothing.
let asked = [];
const routed = (r) => Object.assign({}, ALL, { route: (a) => { asked.push(a); return r[a]; } });
const yesNo = (r, rep) => [res(ev('e', { repeat: !!rep }), routed(r)), res(ev('r', { repeat: !!rep }), routed(r))];
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'overlap', 'suggest-no': 'ignore' }), ['suggest-yes', 'suggest-no']);
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'accept', 'suggest-no': 'dismiss' }), ['suggest-yes', 'suggest-no']);
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'overlap', 'suggest-no': 'none' }), ['suggest-yes', null]);
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'done', 'suggest-no': 'none' }), ['suggest-yes', null]);
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'accept', 'suggest-no': 'dismiss' }, true), ['held', 'held']);
assert.deepStrictEqual(yesNo({ 'suggest-yes': 'overlap', 'suggest-no': 'none' }, true), ['held', null]);
assert.deepStrictEqual(asked, Array(6).fill(['suggest-yes', 'suggest-no']).flat());
asked = [];
res(ev('d'), routed({}));
res(ev('E', { shiftKey: true }), routed({}));
assert.deepStrictEqual(asked, [], 'other keys never work out the suggestions');
assert.strictEqual(res(ev('E', { shiftKey: true })), 'empty');

// Shift+Q: only while "Anything missing?" asks; q is the previous box either way.
const noQuarter = Object.assign({}, ALL, { quarter: false });
assert.strictEqual(res(ev('Q', { shiftKey: true })), 'quarter');
assert.strictEqual(res(ev('Q', { shiftKey: true }), noQuarter), null);
assert.strictEqual(res(ev('q'), noQuarter), 'prev-box');
assert.strictEqual(res(ev('q')), 'prev-box');
// Arrows with no box selected stay the browser's (scrolling). Space is pan anywhere: off the
// frame the page lets it scroll and still marks it held (review.js's keydown).
const none = Object.assign({}, ALL, { selected: false });
assert.strictEqual(res(ev('ArrowDown'), none), null);
assert.strictEqual(res(ev(' '), none), 'pan');
assert.strictEqual(res(ev('ArrowDown', { shiftKey: true })), 'nudge');
assert.strictEqual(res(ev(' ')), 'pan');
assert.strictEqual(K.resolve(ev('d')), 'reject', 'no state');

// The zoom / fit key (F): in fit mode it zooms to the box and follows; following, after a zoom or
// pan by hand, or in the quarter look, it fits.
assert.strictEqual(res(ev('f')), 'zoom-fit');
assert.strictEqual(K.zoomOrFit({ follow: false, custom: false, quarter: false }), 'zoom', 'fit -> F');
assert.strictEqual(K.zoomOrFit({ follow: true, custom: false, quarter: false }), 'fit', 'follow -> F');
assert.strictEqual(K.zoomOrFit({ follow: false, custom: true, quarter: false }), 'fit', 'hand zoom -> F');
assert.strictEqual(K.zoomOrFit({ follow: false, custom: false, quarter: true }), 'fit', 'quarter look -> F');
assert.strictEqual(K.zoomOrFit(null), 'zoom');

// keyup: the held keys let go whatever Shift does.
assert.ok(K.lifts({ key: 'h' }, 'hide') && K.lifts({ key: 'H' }, 'hide') && K.lifts({ key: ' ' }, 'pan'));
assert.ok(!K.lifts({ key: 'x' }, 'hide') && !K.lifts({ key: 'Enter' }, 'pan'));

// Sentences name keys through the table.
assert.strictEqual(K.fill('{save} saves, {undo} undoes, {keep-best} stacks; {nope} stays'), 's saves, z undoes, Shift+X stacks; {nope} stays');

// "Keys changed": every moved action, old -> new, the five that now change labels differently
// first.
const moved = K.moved();
assert.deepStrictEqual(moved.slice(0, 5).map((m) => m.old), ['d', 'r', 't', 'e', 'x / f']);
assert.deepStrictEqual(moved.slice(0, 5).map((m) => [m.now, m.then]),
  [['t', 'd now: reject'], ['d', 'r now: suggestion no'], ['Shift+T', 't now: unsure'], ['Shift+E', 'e now: suggestion yes'], ['f', 'x now: duplicate']]);
assert.deepStrictEqual(moved.map((m) => m.old + '>' + m.now), ['d>t', 'r>d', 't>Shift+T', 'e>Shift+E', 'x / f>f',
  'j / k>w / q', 'n>g', 'p>Shift+G', 'Shift+R>Shift+D', 'u>x', 'Shift+U>Shift+X', 'y>e', 'w>r', 'q>Shift+Q',
  'b>v', 'v>b']);
for (const m of moved) assert.ok(m.now && m.what, JSON.stringify(m));
// The "now" column is written by hand: it must agree with the table. An old letter it names acts,
// and does something else than before; one it leaves out does nothing, or what it did before.
for (const m of K.MOVED) {
  const said = m[3] ? m[3].split(' now: ')[0] : null;
  const olds = m[0].split(' / ');
  if (said) assert.ok(olds.includes(said), JSON.stringify(m));
  for (const k of olds.filter((o) => /^[a-z]$/.test(o))) {
    const now = res(ev(k));
    if (k === said) assert.ok(now && !m[2].includes(now), k + ' now: ' + now);
    else assert.ok(now === null || m[2].includes(now), k + ' still does ' + now);
  }
}
assert.strictEqual(K.noticeDue(false, true, false), true, 'a mouse or trackpad: at load');
assert.strictEqual(K.noticeDue(false, false, false), false, 'touch only: never at load');
assert.strictEqual(K.noticeDue(false, false, true), true, 'touch with a keyboard: at the first key');
assert.strictEqual(K.noticeDue(true, true, true), false, 'seen');
console.log('ok');
"#;

/// The tables and the notice on a fake page. `process.argv[2]`: the module.
const DRAW: &str = r#"
const assert = require('assert');
// A fake page: elements keep their children, setting the text drops them.
const node = (tag) => ({
  tag, children: [], className: '', id: '', text: '', listeners: {},
  appendChild(c) { this.children.push(c); },
  get textContent() { return this.text; }, set textContent(t) { this.text = t; this.children = []; },
  addEventListener(type, f) { (this.listeners[type] = this.listeners[type] || []).push(f); },
  fire(type, ev) { (this.listeners[type] || []).forEach((f) => f(ev || {})); }
});
const el = (tag, cls, text) => { const e = node(tag); if (cls) e.className = cls; if (text != null) e.text = text; return e; };
const button = (text, fn, cls) => ({ tag: 'button', text, fn, cls });
let pageBody = node('tbody');
globalThis.document = {
  querySelector(q) { assert.strictEqual(q, '.review-keys tbody'); return pageBody; },
  createTextNode(t) { return { tag: '#text', text: t }; }
};
require(process.argv[2]);
const K = globalThis.ReviewKeys;

// The rows: three groups in order, one class row, one note, keys named from the bindings.
const rows = K.rows();
const groups = rows.map((r) => r.group);
assert.deepStrictEqual([...new Set(groups)], ['Decide', 'Navigate', 'View']);
assert.deepStrictEqual(groups.slice().sort((a, b) => K.GROUPS.indexOf(a) - K.GROUPS.indexOf(b)), groups, 'grouped');
const count = (g) => groups.filter((x) => x === g).length;
assert.deepStrictEqual([count('Decide'), count('Navigate'), count('View')], [21, 9, 10]);
assert.deepStrictEqual(rows.filter((r) => r.text == null).map((r) => r.key), ['1-9, 0']);
assert.strictEqual(rows.filter((r) => !r.key).length, 1);
assert.strictEqual(rows[0].key, 'a');
assert.strictEqual(rows[rows.length - 1].key, '?');
const keyOf = (t) => rows.find((r) => r.text && r.text.indexOf(t) === 0).key;
assert.strictEqual(keyOf('select the next / previous box'), 'w / q');
assert.strictEqual(keyOf('save & next'), 's, Enter, Ctrl/Cmd+S');
assert.strictEqual(keyOf('undo'), 'z, Ctrl/Cmd+Z');
assert.strictEqual(keyOf('move the selected box'), 'arrows');
assert.strictEqual(keyOf('hide the boxes'), 'h (hold)');
assert.strictEqual(keyOf('image brightness'), '[ / ]');
assert.strictEqual(keyOf('image contrast'), '{ / }');
assert.strictEqual(keyOf('once no overlap suggestion'), 'e (dataset check)');
assert.strictEqual(keyOf('no box selected'), 'Esc');
assert.strictEqual(keyOf('pan'), 'right / middle drag, Space + drag');
// No placeholder is left in a row.
for (const r of rows) assert.ok(!/\{[a-z-]+\}/.test(r.key + ' ' + r.text), JSON.stringify(r));

// The page's table and the overlay.
let modal = 0, focus = [];
const dialog = node('dialog');
dialog.open = false;
dialog.showModal = function () { modal++; this.open = true; };
dialog.close = function () { this.open = false; this.fire('close'); };
const canvas = { focus(o) { focus.push(o); } };
const keysBtn = node('button');
const t = K.init({ el, button, dialog, canvas, keysBtn });
assert.strictEqual(t.notice.due(true), false, 'no notice dialog, no notice');

// Table: a group row (th over two columns), then its keys.
const trs = pageBody.children;
assert.strictEqual(trs.length, 3 + rows.length);
assert.strictEqual(trs[0].className, 'rv-keys-group');
assert.strictEqual(trs[0].children[0].tag, 'th');
assert.strictEqual(trs[0].children[0].text, 'Decide');
assert.strictEqual(trs[0].children[0].colSpan, 2);
assert.deepStrictEqual(trs.filter((r) => r.className === 'rv-keys-group').map((r) => r.children[0].text), ['Decide', 'Navigate', 'View']);
assert.strictEqual(trs[22].children[0].text, 'Navigate', 'after the 21 Decide rows');
assert.deepStrictEqual([trs[1].children[0].text, trs[1].children[1].text], ['a', 'accept the selected box (keep a drawn one) and go to the next']);
assert.deepStrictEqual([trs[2].children[0].text, trs[2].children[1].text], ['d', 'reject the selected box (delete a drawn one) and go to the next']);
// The class row: text, the span review.js fills (with its id on the page's table), text.
const classRow = trs.find((r) => r.children[0] && r.children[0].text === '1-9, 0');
const cells = classRow.children[1].children;
assert.deepStrictEqual(cells.map((c) => c.tag), ['#text', 'span', '#text']);
assert.strictEqual(cells[0].text, 'class 1-10');
assert.strictEqual(cells[1].className, 'rv-key-classes');
assert.strictEqual(cells[1].id, 'rv-key-classes');
assert.strictEqual(cells[2].text, ": relabel the selected box (accepting it) and go to the next, else the class of new boxes; the bar's It's a… lists them all");
// The note: no key, muted.
const note = trs.find((r) => r.children[0] && r.children[0].text === '' && r.children.length === 2);
assert.strictEqual(note.children[1].className, 'muted');
assert.ok(note.children[1].text.indexOf('The next box is the next likely') === 0);

// Overlay: a head (title, Close), then a column per group, each a table of its keys.
const [head, cols] = dialog.children;
assert.strictEqual(dialog.children.length, 2);
assert.strictEqual(head.className, 'rv-keys-head');
assert.deepStrictEqual(head.children.map((c) => [c.tag, c.text]), [['h3', 'Keyboard'], ['button', 'Close']]);
assert.strictEqual(head.children[1].cls, 'secondary');
assert.strictEqual(cols.className, 'rv-keys-cols');
assert.deepStrictEqual(cols.children.map((s) => [s.tag, s.children[0].text, s.children[1].className, s.children[1].children[0].children.length]),
  [['section', 'Decide', 'review-keys', 21], ['section', 'Navigate', 'review-keys', 9], ['section', 'View', 'review-keys', 10]]);
const overlaySpan = cols.children[0].children[1].children[0].children.find((r) => r.children[0].text === '1-9, 0').children[1].children[1];
assert.strictEqual(overlaySpan.className, 'rv-key-classes');
assert.strictEqual(overlaySpan.id, '', 'one id on the page');

// Opening: once (open again while open does nothing), from `?` or the Keys button.
t.open();
t.open();
assert.strictEqual(modal, 1);
// A click inside leaves it open; one on the backdrop (the dialog itself) closes it, and the frame
// takes the focus back without scrolling.
dialog.fire('click', { target: head });
assert.strictEqual(dialog.open, true);
dialog.fire('click', { target: dialog });
assert.strictEqual(dialog.open, false);
assert.deepStrictEqual(focus, [{ preventScroll: true }]);
keysBtn.fire('click');
assert.strictEqual(modal, 2);
head.children[1].fn();
assert.strictEqual(dialog.open, false, 'Close closes');
// Without showModal (an old browser): the open attribute.
const bare = node('dialog');
bare.open = false;
bare.setAttribute = function (k, v) { this.attr = [k, v]; };
pageBody = null;
K.init({ el, button, dialog: bare, canvas, keysBtn: null }).open();
assert.deepStrictEqual(bare.attr, ['open', '']);
assert.strictEqual(bare.children.length, 2, 'the overlay without a page table');

// The notice: due at load with a mouse, drawn on show, remembered when it closes (any way).
// `flag`: the page's pref (review.js keeps it as `bop.review.keys-v2`).
const flag = (on) => {
  const f = { on: !!on, set: 0 };
  f.seen = () => f.on;
  f.remember = () => { f.on = true; f.set++; };
  return f;
};
const noticeOf = (f, pointer) => {
  const d = node('dialog');
  d.open = false;
  d.showModal = function () { this.open = true; this.shown = (this.shown || 0) + 1; };
  d.close = function () { this.open = false; this.fire('close'); };
  const n = K.init({ el, button, dialog: node('dialog'), canvas, keysBtn: null, noticeDialog: d,
    seen: f && f.seen, remember: f && f.remember, pointer }).notice;
  return { d, n };
};
const f1 = flag(false);
let { d, n } = noticeOf(f1, () => true);
assert.strictEqual(n.due(false), true);
n.show();
assert.strictEqual(d.open, true);
assert.strictEqual(d.children[0].children[0].text, 'Review keys changed');
assert.strictEqual(d.children[0].children[1].text, 'Got it');
assert.strictEqual(d.children[1].text, 'The keys moved to the home row. The first five now make a different change to your labels.');
const table = d.children.find((c) => c.tag === 'table');
assert.strictEqual(table.className, 'review-keys');
const lines = table.children[0].children.map((r) => r.children.map((c) => c.text));
assert.strictEqual(lines.length, K.MOVED.length + 1);
assert.deepStrictEqual(lines[0], ['d → t', 'unsure (d now: reject)']);
assert.deepStrictEqual(lines[4], ['x / f → f', 'zoom to box / fit (x now: duplicate)']);
assert.deepStrictEqual(lines[5], ['j / k → w / q', 'next / previous box']);
assert.deepStrictEqual(lines[lines.length - 1], ['new', 'Ctrl/Cmd+S saves & next, Ctrl/Cmd+Z undoes']);
assert.strictEqual(d.children[d.children.length - 1].text, '? lists every key.');
assert.strictEqual(n.due(true), false, 'shown: not again on this page');
assert.strictEqual(f1.set, 0, 'not dismissed yet');
d.children[0].children[1].fn();
assert.strictEqual(d.open, false);
assert.deepStrictEqual([f1.on, f1.set], [true, 1], 'dismissed: remembered');
// The next page load: seen.
({ d, n } = noticeOf(f1, () => true));
assert.strictEqual(n.due(true), false);
// Touch only: never at load, at the first key that acts.
({ d, n } = noticeOf(flag(false), () => false));
assert.strictEqual(n.due(false), false);
assert.strictEqual(n.due(true), true);
// Esc or the backdrop close it too (the close event).
const f2 = flag(false);
({ d, n } = noticeOf(f2, true));
n.show();
d.fire('click', { target: d.children[0] });
assert.strictEqual(d.open, true, 'a click inside keeps it');
d.fire('click', { target: d });
assert.strictEqual(d.open, false, 'the backdrop closes it');
assert.strictEqual(f2.set, 1);
// Nothing kept (no `seen` / `remember`, or a pref that never sticks): once per page load.
({ d, n } = noticeOf(null, true));
assert.strictEqual(n.due(false), true);
n.show();
d.close();
assert.strictEqual(n.due(true), false);

// typing: text fields take every key, a checkbox none, a box's class select its navigation keys.
const field = (tagName, type, extra) => Object.assign({ tagName, type, classList: { contains: (c) => !!(extra && extra.cls === c) } }, extra || {});
assert.strictEqual(K.typing(field('INPUT', 'text'), 'a'), true);
assert.strictEqual(K.typing(field('INPUT', 'number'), 'a'), true);
for (const ty of ['checkbox', 'radio', 'button', 'submit', 'reset']) assert.strictEqual(K.typing(field('INPUT', ty), 'a'), false, ty);
assert.strictEqual(K.typing(field('TEXTAREA'), 'a'), true);
assert.strictEqual(K.typing(field('SELECT'), 'a'), true);
const boxSelect = field('SELECT', undefined, { cls: 'bx-label' });
assert.strictEqual(K.typing(boxSelect, 'a'), false);
assert.strictEqual(K.typing(boxSelect, '4'), false);
for (const k of ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Enter', ' ', 'Home', 'End', 'PageUp', 'PageDown', 'Tab']) assert.strictEqual(K.typing(boxSelect, k), true, k);
assert.strictEqual(K.typing(boxSelect, 'Escape'), false);
assert.strictEqual(K.typing(field('DIV', undefined, { isContentEditable: true }), 'a'), true);
assert.strictEqual(K.typing(field('DIV'), 'a'), false);
assert.strictEqual(K.typing(field('BUTTON'), 'Enter'), false);
assert.strictEqual(K.typing(null, 'a'), false);
console.log('ok');
"#;

/// Every key the page names exists in the table. `process.argv`: the module, review.js,
/// review-rules.js, templates/train/review.html.
const NAMED: &str = r#"
const assert = require('assert');
const fs = require('fs');
require(process.argv[2]);
const K = globalThis.ReviewKeys;
const page = fs.readFileSync(process.argv[3], 'utf8');
const rules = fs.readFileSync(process.argv[4], 'utf8');
const html = fs.readFileSync(process.argv[5], 'utf8');
const actions = new Set(K.KEYS.filter((r) => r.action).map((r) => r.action));
// `{action}` placeholders in sentences (strings only: a comment's braces are prose).
const strings = (src) => (src.match(/'(?:[^'\\\n]|\\.)*'/g) || []).join('\n');
const named = new Set();
for (const src of [strings(page), strings(rules), strings(fs.readFileSync(process.argv[2], 'utf8'))]) {
  for (const m of src.matchAll(/\{([a-z][a-z-]*)\}/g)) named.add(m[1]);
}
for (const a of named) assert.ok(actions.has(a), 'a sentence names {' + a + '}, which is no action');
assert.ok(named.size >= 25, 'the sentences name keys through the table: ' + named.size);
// Hints: decideButton(text, 'action', ...) and K.label('action').
for (const m of page.matchAll(/decideButton\([^;]*?,\s*'([^']*)',\s*'/g)) assert.ok(actions.has(m[1]), 'decideButton ' + m[1]);
for (const m of page.matchAll(/K\.label\('([^']*)'\)/g)) assert.ok(actions.has(m[1]), 'K.label ' + m[1]);
// What review.js does per action: every action of the table, nothing else.
const block = page.slice(page.indexOf('var KEY_ACTIONS = {'), page.indexOf('function suggestionAnswer'));
const done = new Set([...block.matchAll(/^    '?([a-z-]+)'?: /gm)].map((m) => m[1]));
assert.deepStrictEqual([...done].sort(), [...actions].sort(), 'KEY_ACTIONS covers the table');
// No old letter in a hint: decideButton's second argument is an action id, never a key.
assert.ok(!/decideButton\([^;]*?,\s*'(?:[a-z]|Shift\+[A-Z]|1-9)',/.test(page), 'a letter passed as a hint');
// The page's help names keys the table binds (Shift+<kbd>X</kbd> as Shift+X).
const kbds = [...html.matchAll(/(<kbd>Shift<\/kbd>\+)?<kbd>([^<]+)<\/kbd>/g)]
  .filter((m) => m[2] !== 'Shift')
  .map((m) => (m[1] ? 'Shift+' : '') + m[2]);
const labels = new Set();
K.KEYS.forEach((r) => { if (r.action) K.labels(r.action).split(', ').forEach((l) => labels.add(l)); });
const ok = (k) => labels.has(k) || /^[0-9]$/.test(k) || k === 'Shift+1';
for (const k of kbds) assert.ok(ok(k), 'review.html names <kbd>' + k + '</kbd>, which no action binds');
// The help line and the Bulk tools name a few (the old help prose went to the glossary and the docs, P5b).
assert.ok(kbds.length >= 3, 'kbds found: ' + kbds.length);
console.log('ok');
"#;

fn template(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("templates")
        .join(name)
}

#[test]
fn one_table_resolves_every_key() {
    if !have_node() {
        return;
    }
    run_node_ok(RESOLVE, &[asset("review-keys.js").as_os_str()]);
}

#[test]
fn one_table_fills_the_tables_the_overlay_and_the_notice() {
    if !have_node() {
        return;
    }
    run_node_ok(DRAW, &[asset("review-keys.js").as_os_str()]);
}

#[test]
fn every_key_the_page_names_is_in_the_table() {
    if !have_node() {
        return;
    }
    run_node_ok(
        NAMED,
        &[
            asset("review-keys.js").as_os_str(),
            asset("review.js").as_os_str(),
            asset("review-rules.js").as_os_str(),
            template("train/review.html").as_os_str(),
        ],
    );
}

/// The card's note and the save sentences name keys filled in (review.js `missingText`,
/// `saveSays`, the card's `rv-q-note`): a raw `{quarter}` once reached the side panel because the
/// card, unlike `say`, does not fill. And the save sentence says what the next save does: the last
/// look ("Anything missing?") first when it will be asked, else that it saves.
/// `process.argv[2]`: review-keys.js, `[3]`: review.js.
const NOTES: &str = r#"
const assert = require('assert');
const fs = require('fs');
require(process.argv[2]);
const K = globalThis.ReviewKeys;
const page = fs.readFileSync(process.argv[3], 'utf8');
const fn = (name) => {
  const at = page.indexOf('\n  function ' + name + '(');
  assert.ok(at >= 0, 'no function ' + name);
  return page.slice(at, page.indexOf('\n  }\n', at) + 4);
};
const names = page.match(/\n  var QUARTER_NAMES = [^\n]*/);
assert.ok(names, 'QUARTER_NAMES');
const make = new Function('K', 'S',
  'var dismissedOn, quarter, cur, askMissing, missingAsked;' +
  'function dismissedCount() { return S.hidden; }' +
  'function isRandomPick() { return S.pick; }' +
  'var noHover = { get matches() { return S.touch; } };' +
  names[0] + ['missingText', 'willAskMissing', 'saveSays'].map(fn).join('\n') +
  '\nreturn { missingText: missingText, saveSays: saveSays, set: function (o) {' +
  ' S = o; dismissedOn = o.dismissedOn; quarter = o.quarter; cur = o.cur; askMissing = o.askMissing; missingAsked = o.missingAsked; } };');
const f = make(K, {});
const placeholder = /\{[a-z-]+\}/;
let seen = 0;
for (const touch of [false, true]) for (const q of [-1, 0, 3]) for (const hidden of [0, 2]) for (const pick of [false, true]) {
  f.set({ touch: touch, quarter: q, hidden: hidden, pick: pick, dismissedOn: false, cur: { frame: 'a', labels: {} }, askMissing: true, missingAsked: 'a' });
  const t = f.missingText();
  assert.ok(!placeholder.test(t) && t.indexOf('Anything missing?') >= 0, t);
  if (!touch) assert.ok(t.indexOf('Shift+Q looks in four zoomed quarters') >= 0 && t.indexOf('; s saves.') >= 0, t);
  seen++;
}
assert.strictEqual(seen, 24);
// say() fills again: filling is idempotent.
f.set({ touch: false, quarter: 1, hidden: 2, pick: true, dismissedOn: false, cur: { frame: 'a', labels: {} }, missingAsked: 'a' });
assert.strictEqual(K.fill(f.missingText()), f.missingText());

const ask = (o) => { f.set(Object.assign({ touch: false, quarter: -1, hidden: 0, pick: false, cur: { frame: 'a', labels: {} }, askMissing: true, missingAsked: null }, o)); return f.saveSays(o.touch); };
assert.strictEqual(ask({}), 's first asks for a last look for missed objects; s again saves.');
assert.strictEqual(ask({ touch: true }), 'Save & next first asks for a last look for missed objects; Save & next again saves.');
assert.strictEqual(ask({ missingAsked: 'a' }), 's saves.', 'asked already on this frame');
assert.strictEqual(ask({ missingAsked: 'a', touch: true }), 'Save & next saves.');
assert.strictEqual(ask({ askMissing: false }), 's saves.', 'the question is off');
assert.strictEqual(ask({ askMissing: false, pick: true }), 's first asks for a last look for missed objects; s again saves.', 'always on a random pick');
assert.strictEqual(ask({ cur: { frame: 'a', labels: { empty_confirmed: true } } }), 's saves.', 'confirmed empty');
// save() asks under the same rule.
assert.ok(/\n      if \(willAskMissing\(\)\) \{\n        missingAsked = cur\.frame;/.test(page), 'save asks by willAskMissing');

// The card's note: every literal naming a key sits inside K.fill(...) or comes from the two
// filled helpers.
const start = page.indexOf("body.appendChild(el('div', 'rv-q-note',");
assert.ok(start >= 0, 'the card note');
const note = page.slice(start, page.indexOf(');\n', start));
assert.ok(note.indexOf('missingText()') >= 0 && note.indexOf('saveSays(tap)') >= 0, note);
// Drop each K.fill( ... ) call (parentheses balanced outside strings); no placeholder is left.
let rest = '', i = 0;
while (i < note.length) {
  if (note.startsWith('K.fill(', i)) {
    let depth = 0, quote = null, j = i + 6;
    for (; j < note.length; j++) {
      const c = note[j];
      if (quote) { if (c === '\\') j++; else if (c === quote) quote = null; continue; }
      if (c === "'" || c === '"') quote = c;
      else if (c === '(') depth++;
      else if (c === ')' && --depth === 0) break;
    }
    i = j + 1;
  } else rest += note[i++];
}
assert.ok(!placeholder.test(rest), 'a key placeholder outside K.fill in the card note: ' + rest);

// One sentence in one place: what the card's note says goes to the message line through sayNote
// only (said there while the note is out of sight), never through say.
assert.ok(!/say\(missingText\(\)\)/.test(page.replace(/sayNote\(missingText\(\)\)/g, '')), 'missingText through say');
assert.strictEqual((page.match(/sayNote\(missingText\(\)\)/g) || []).length, 3, 'the question, a quarter, back to the whole frame');
assert.ok(fn('sayProgress').indexOf("sayNote('Every box decided and checked: ' + saveSays(") >= 0, fn('sayProgress'));
// Silent only when the note on screen says the same (another note, a dataset check's, never hides it).
assert.ok(fn('sayNote').indexOf('text.indexOf(note.textContent) >= 0') >= 0, fn('sayNote'));

// What found a model's box: "model prediction 0.67", the score dropped when the card's line shows it.
const ev = new Function('fmtScore', 'isDismissed', 'hiddenWhy', fn('evidence') + '\nreturn evidence;')(
  (s) => (typeof s === 'number' ? s.toFixed(2) : ''), () => false, () => '');
assert.strictEqual(ev({ source: 'model', origin: 'prediction', score: 0.67 }), 'model prediction 0.67');
assert.strictEqual(ev({ source: 'model', origin: 'prediction', score: 0.67 }, '0.67'), 'model prediction');
assert.strictEqual(ev({ source: 'model', origin: 'prediction', score: 0.67, labelers: { 'rf-detr': 0.67 } }, '0.67'), 'rf-detr · model prediction');
assert.strictEqual(ev({ source: 'model', origin: 'prediction', score: 0.9, labelers: { a: 0.9, b: 0.5 } }, '0.90'), 'a 0.90, b 0.50 · model prediction', 'several labelers keep their scores');
console.log('ok');
"#;

#[test]
fn the_card_and_the_save_sentences_fill_their_keys() {
    if !have_node() {
        return;
    }
    run_node_ok(
        NOTES,
        &[
            asset("review-keys.js").as_os_str(),
            asset("review.js").as_os_str(),
        ],
    );
}
