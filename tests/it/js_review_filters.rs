//! The Review tab's filters (`assets/review-filters.js`) on a fake form: the query the form sends
//! (`filterParams`: the Order select as `order` / `balance`, no Recommended, a disabled time never
//! sent, `refine_kind` only with `auto=refine`), what the order balances by (`balanceBy`), a
//! link's filters (`filtersFromUrl`: `order` / `balance` back to the Order select, unknown values
//! left at the default, a camera the list lacks added, `auto=overlaps` / `auto=refine` opening
//! every status and frame, the Date preset and the time fields following the days) and the
//! address and summary line (`filtersShown`).
//!
//! [`DRIVER`] was first run against the filters code of `assets/review.js` before it moved to its
//! own file (`filterParams`, `orderParam`, `orderOf`, `balanceBy` and the filters section of
//! 68c68cf, in the same `init` shell): the same answers.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI), which
//! makes a missing `node` a failure: a skip must not read as a pass there.
#![allow(clippy::unwrap_used)]

use crate::js_harness::{asset, have_node, run_node_ok};

/// `process.argv[2]`: the module; dom.js and review-rules.js are read beside it, first, as the
/// page loads them.
const DRIVER: &str = r#"
const assert = require('assert');
const path = require('path');
const dir = path.dirname(process.argv[2]);
globalThis.window = globalThis;
// dom.js's `el` makes elements through `document` when called.
globalThis.document = { createElement: (tag) => ({ tagName: tag.toUpperCase() }) };
require(path.join(dir, 'dom.js'));
require(path.join(dir, 'review-rules.js'));
require(process.argv[2]);
const F = globalThis.ReviewFilters;

const TODAY = '2026-11-26';
globalThis.PrismTime = { date: () => TODAY };
const replaced = [];
globalThis.history = { replaceState: (s, t, url) => replaced.push(url) };
globalThis.location = { search: '', pathname: '/train/review', hash: '' };

// A select keeps only the values of its options (another value leaves it at '', as a browser's
// does); an input takes any value.
function select(name, opts, value) {
  return {
    name, tagName: 'SELECT', disabled: false,
    options: opts.map((o) => ({ value: o[0], text: o[1] })),
    _v: value == null ? opts[0][0] : value,
    get value() { return this._v; },
    set value(v) { this._v = this.options.some((o) => o.value === v) ? v : ''; },
    get selectedIndex() { return this.options.findIndex((o) => o.value === this._v); },
    appendChild(o) { this.options.push(o); }
  };
}
const input = (name, disabled) => ({ name, tagName: 'INPUT', value: '', disabled: !!disabled });

// The page's form (templates/train/review.html), in its order; the Date preset and the Order's `?`
// button are elements without a name.
function page() {
  const ids = {};
  const list = [
    select('bucket', [['', 'any'], ['b1', 'b1']]),
    select('scene', [['', 'any'], ['day', 'day'], ['night', 'night'], ['ir', 'ir']]),
    select('camera', [['', 'any'], ['porch', 'porch']]),
    input('label'),
    select('auto', [['', 'any'], ['review', 'flagged for review'], ['overlaps', 'overlapping boxes'], ['refine', 'dataset check suggestions']]),
    select('refine_kind', [['', 'all'], ['add', 'missing boxes'], ['tighten', 'tighter box']]),
    select('status', [['unreviewed', 'unreviewed'], ['reviewed', 'reviewed'], ['any', 'any']]),
    ids['rv-date-preset'] = select('', [['any', 'Any date'], ['last7', 'Last 7 days'], ['last30', 'Last 30 days'], ['older30', 'Older than 30 days'], ['custom', 'Custom']]),
    input('date_from'), input('time_from', true), input('date_to'), input('time_to', true),
    select('source', [['queue', 'sent to review'], ['all', 'all collected']]),
    select('order', [['', 'Recommended'], ['uncertain', 'Most uncertain first'], ['newest', 'Newest first'], ['oldest', 'Oldest first'],
      ['balance:class,scene,camera', 'balance classes, scenes, cameras'], ['balance:class', 'balance classes'], ['balance:camera', 'balance cameras']]),
    { name: '', tagName: 'BUTTON', value: '', disabled: false }
  ];
  const elements = list.slice();
  list.forEach((e) => { if (e.name) elements[e.name] = e; });
  const form = { elements, listeners: {}, addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); } };
  ids['rv-refine-kind'] = { hidden: true };
  ids['rv-autolabel-link'] = { href: '' };
  ids['rv-filter-summary'] = { textContent: '' };
  const said = [];
  const api = F.init({
    $: (id) => ids[id] || null, el: PrismDom.el, filtersForm: form, leaveOk: () => true, loadNext: () => {},
    current: () => null, say: (t) => said.push(t)
  });
  return { api, f: elements, ids, form, said };
}
const q = (p) => p.api.filterParams().toString();

// ---- filterParams / orderParam: the query ----
let p = page();
assert.strictEqual(q(p), 'status=unreviewed&source=queue', 'Recommended and empty fields send nothing');
p.f.order.value = 'uncertain';
assert.strictEqual(q(p), 'status=unreviewed&source=queue&order=uncertain');
p.f.order.value = 'newest';
assert.strictEqual(q(p), 'status=unreviewed&source=queue&order=newest');
p.f.order.value = 'balance:class';
assert.strictEqual(q(p), 'status=unreviewed&source=queue&balance=class');
p.f.order.value = '';
p.f.bucket.value = 'b1'; p.f.camera.value = 'porch'; p.f.label.value = 'cat,dog';
assert.strictEqual(q(p), 'bucket=b1&camera=porch&label=cat%2Cdog&status=unreviewed&source=queue');
// refine_kind only with auto=refine.
p = page();
p.f.refine_kind.value = 'add';
assert.strictEqual(q(p), 'status=unreviewed&source=queue');
p.f.auto.value = 'review';
assert.strictEqual(q(p), 'auto=review&status=unreviewed&source=queue');
p.f.auto.value = 'refine';
assert.strictEqual(q(p), 'auto=refine&refine_kind=add&status=unreviewed&source=queue');
// A disabled time keeps its value but is not sent; enabled, it is.
p = page();
p.f.time_from.value = '08:00';
assert.strictEqual(q(p), 'status=unreviewed&source=queue');
p.f.date_from.value = '2026-11-20'; p.f.time_from.disabled = false;
assert.strictEqual(q(p), 'status=unreviewed&date_from=2026-11-20&time_from=08%3A00&source=queue');

// ---- balanceBy ----
p = page();
assert.strictEqual(p.api.balanceBy(), 'class,scene,camera', 'Recommended without an Auto filter balances every dimension');
p.f.auto.value = 'review';
assert.strictEqual(p.api.balanceBy(), '', "an Auto filter's own order");
p.f.order.value = 'balance:camera';
assert.strictEqual(p.api.balanceBy(), 'camera');
p.f.order.value = 'uncertain';
assert.strictEqual(p.api.balanceBy(), '');

// ---- filtersFromUrl / orderOf: a link's filters ----
function fromUrl(search, before) {
  const pg = page();
  if (before) before(pg);
  location.search = search;
  pg.api.filtersFromUrl();
  return pg;
}
p = fromUrl('?order=newest&camera=gate&scene=night&auto=refine&refine_kind=add&date_from=2026-11-20&date_to=2026-11-26&time_from=08:00');
assert.strictEqual(p.f.order.value, 'newest');
assert.strictEqual(p.f.camera.value, 'gate', 'a camera the list lacks is added');
assert.deepStrictEqual(p.f.camera.options.map((o) => o.value), ['', 'porch', 'gate']);
assert.strictEqual(p.f.scene.value, 'night');
assert.strictEqual(p.f.auto.value, 'refine');
assert.strictEqual(p.f.status.value, 'any', 'auto=refine alone opens every status');
assert.strictEqual(p.f.source.value, 'all');
assert.strictEqual(p.ids['rv-refine-kind'].hidden, false);
assert.strictEqual(p.f.time_from.disabled, false);
assert.strictEqual(p.f.time_to.disabled, false);
assert.strictEqual(p.ids['rv-date-preset'].value, 'custom', 'a time makes the range custom');
assert.strictEqual(q(p), 'scene=night&camera=gate&auto=refine&refine_kind=add&status=any&date_from=2026-11-20&time_from=08%3A00&date_to=2026-11-26&source=all&order=newest');
// The balance orders, and unknown values left at the default.
assert.strictEqual(fromUrl('?balance=camera').f.order.value, 'balance:camera');
assert.strictEqual(fromUrl('?balance=class,scene,camera').f.order.value, 'balance:class,scene,camera');
assert.strictEqual(fromUrl('?balance=nonsense').f.order.value, '');
assert.strictEqual(fromUrl('?order=bogus').f.order.value, '');
assert.strictEqual(fromUrl('?order=oldest&balance=class').f.order.value, 'balance:class', 'balance wins over order');
p = fromUrl('?status=nonsense&scene=moon', (pg) => { pg.f.status.value = 'reviewed'; });
assert.strictEqual(p.f.status.value, 'reviewed', 'an unknown status keeps the one before');
assert.strictEqual(p.f.scene.value, '');
// auto=overlaps alone opens every status and frame; with a status or frames given, they stay.
p = fromUrl('?auto=overlaps');
assert.deepStrictEqual([p.f.auto.value, p.f.status.value, p.f.source.value], ['overlaps', 'any', 'all']);
assert.strictEqual(p.ids['rv-refine-kind'].hidden, true);
p = fromUrl('?auto=overlaps&status=reviewed');
assert.deepStrictEqual([p.f.auto.value, p.f.status.value, p.f.source.value], ['overlaps', 'reviewed', 'queue']);
p = fromUrl('?auto=refine&source=queue');
assert.deepStrictEqual([p.f.auto.value, p.f.status.value, p.f.source.value], ['refine', 'unreviewed', 'queue']);
// The Date preset follows the days; a time without its day is disabled (kept, never sent).
p = fromUrl('?date_from=2026-11-20&date_to=2026-11-26');
assert.strictEqual(p.ids['rv-date-preset'].value, 'last7');
p = fromUrl('?time_from=08:00');
assert.strictEqual(p.f.time_from.value, '08:00');
assert.strictEqual(p.f.time_from.disabled, true);
assert.strictEqual(p.ids['rv-date-preset'].value, 'any', 'a time without its day does not count');
assert.strictEqual(q(p), 'status=unreviewed&source=queue');
p = fromUrl('');
assert.strictEqual(p.ids['rv-date-preset'].value, 'any');

// ---- filtersShown: the address (defaults left out), the Auto-label link and the summary ----
replaced.length = 0;
p = fromUrl('?camera=gate&order=uncertain&date_from=2026-11-20&date_to=2026-11-26');
p.api.filtersShown();
assert.deepStrictEqual(replaced, ['/train/review?camera=gate&date_from=2026-11-20&date_to=2026-11-26&order=uncertain']);
assert.strictEqual(p.ids['rv-autolabel-link'].href, '/train/autolabel?camera=gate&status=unreviewed&date_from=2026-11-20&date_to=2026-11-26&source=queue&order=uncertain');
assert.strictEqual(p.ids['rv-filter-summary'].textContent, 'unreviewed, sent to review, camera gate, 2026-11-20 – 2026-11-26, most uncertain first');
console.log('ok');
"#;

#[test]
fn the_filters_send_read_and_show_the_form() {
    if !have_node() {
        return;
    }
    run_node_ok(DRIVER, &[asset("review-filters.js").as_os_str()]);
}
