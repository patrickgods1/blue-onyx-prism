//! The colour theme (`assets/theme.js`, `PrismTheme`) in `node`: what a stored choice means and
//! which theme it shows (the pure part), then the script as a page's <head> runs it, over a stub
//! document: the theme is on `<html>` before anything paints, both theme-color metas and the
//! color-scheme meta follow it, Auto follows the system while the page is open, a choice is kept
//! in localStorage, once the page is up the rail's switch shows with the choice checked and its
//! radios choose, and a page without storage still works (Auto).
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{asset, have_node, run_node_ok};

const PURE: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);   // no `document`: the pure part only
const T = vm.runInContext('PrismTheme', ctx);
for (const [stored, want] of [['light', 'light'], ['dark', 'dark'], ['auto', 'auto'], [null, 'auto'],
    [undefined, 'auto'], ['', 'auto'], ['Dark', 'auto'], ['blue', 'auto'], [1, 'auto']]) {
  assert.strictEqual(T.choice(stored), want, String(stored));
}
assert.strictEqual(T.resolve('auto', true), 'dark');
assert.strictEqual(T.resolve('auto', false), 'light');
assert.strictEqual(T.resolve('light', true), 'light', 'a choice wins over the system');
assert.strictEqual(T.resolve('dark', false), 'dark');
assert.strictEqual(T.resolve('nonsense', true), 'dark', 'an unknown choice is Auto');
assert.strictEqual(T.set, undefined, 'nothing that needs a page');
console.log('ok');
"#;

const PAGE: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
// A page's <head> as base.html writes it, and the storage of the browser.
function page(stored, systemDark, storageThrows) {
  const attrs = {}, store = {}, mqListeners = [], winListeners = {}, docListeners = {};
  if (stored !== undefined) store['prism.theme'] = stored;
  const metas = [{media: '(prefers-color-scheme: light)', content: '#light'},
                 {media: '(prefers-color-scheme: dark)', content: '#dark'}];
  const scheme = {content: 'light dark'};
  // The rail's switch: hidden until the page is up (no script, no switch).
  const box = {hidden: true};
  const radios = ['auto', 'light', 'dark'].map(value => {
    const r = {value, checked: false, on: {}, closest: sel => (sel === '[data-theme-switch]' ? box : null),
      addEventListener(t, f) { this.on[t] = f; }};
    r.pick = () => { radios.forEach(x => { x.checked = x === r; }); r.on.change(); };
    return r;
  });
  const mq = {matches: systemDark, addEventListener: (t, f) => mqListeners.push(f)};
  const localStorage = {
    getItem: k => { if (storageThrows) throw new Error('denied'); return k in store ? store[k] : null; },
    setItem: (k, v) => { if (storageThrows) throw new Error('denied'); store[k] = String(v); }
  };
  const document = {
    documentElement: {setAttribute: (k, v) => { attrs[k] = v; }},
    querySelector: s => s === 'meta[name="color-scheme"]' ? scheme : null,
    querySelectorAll: s => s === 'meta[name="theme-color"]' ? metas : s === 'input[name="theme"]' ? radios : [],
    addEventListener: (t, f) => { docListeners[t] = f; }
  };
  const win = {document, localStorage, matchMedia: () => mq,
               addEventListener: (t, f) => { winListeners[t] = f; }};
  win.globalThis = win;
  const ctx = vm.createContext(win);
  vm.runInContext(src, ctx);
  return {attrs, store, metas, scheme, mq, mqListeners, winListeners, docListeners, box, radios,
    checked: () => radios.filter(r => r.checked).map(r => r.value), T: vm.runInContext('PrismTheme', ctx)};
}
const shows = (p, t) => {
  assert.strictEqual(p.attrs['data-theme'], t);
  assert.strictEqual(p.scheme.content, t);
  assert.deepStrictEqual(p.metas.map(m => m.content), ['#' + t, '#' + t]);
};
// Auto: the system's theme, set while the <head> runs (before the stylesheet paints anything).
let p = page(undefined, true);
shows(p, 'dark');
p = page('auto', false);
shows(p, 'light');
// The system changes while the page is open: Auto follows.
p.mq.matches = true; p.mqListeners.forEach(f => f());
shows(p, 'dark');
// A choice wins over the system and is kept.
p = page('light', true);
shows(p, 'light');
p.mq.matches = false; p.mqListeners.forEach(f => f());
shows(p, 'light');
p.T.set('dark');
shows(p, 'dark');
assert.strictEqual(p.store['prism.theme'], 'dark');
p.T.set('bogus');
assert.strictEqual(p.store['prism.theme'], 'auto', 'stored as the choice it means');
shows(p, 'light');
// Another tab chose: this one follows.
p.store['prism.theme'] = 'dark';
p.winListeners.storage({key: 'prism.theme'});
shows(p, 'dark');
// The page is up: the switch shows with the stored choice checked; a radio chooses.
p = page('dark', false);
assert.ok(p.box.hidden, 'hidden before the page is up');
p.docListeners.DOMContentLoaded();
assert.ok(!p.box.hidden, 'shown');
assert.deepStrictEqual(p.checked(), ['dark']);
p.radios[1].pick();
shows(p, 'light');
assert.strictEqual(p.store['prism.theme'], 'light');
p.radios[0].pick();
assert.strictEqual(p.store['prism.theme'], 'auto');
shows(p, 'light');
// No storage (a locked-down browser): whatever was stored, Auto (here a light system); a choice
// lasts the page.
p = page('dark', false, true);
shows(p, 'light');
p.docListeners.DOMContentLoaded();
assert.deepStrictEqual(p.checked(), ['auto']);
p.T.set('dark');
shows(p, 'dark');
console.log('ok');
"#;

#[test]
fn a_stored_choice_means_auto_light_or_dark_and_auto_follows_the_system() {
    if !have_node() {
        return;
    }
    run_node_ok(PURE, &[asset("theme.js").as_os_str()]);
}

#[test]
fn the_head_sets_the_theme_and_the_browser_colours_and_keeps_the_choice() {
    if !have_node() {
        return;
    }
    run_node_ok(PAGE, &[asset("theme.js").as_os_str()]);
}
