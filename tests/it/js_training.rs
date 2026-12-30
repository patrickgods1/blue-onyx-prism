//! The Train area tabs' scripts on a stub DOM, run in `node` with a fake clock and a fake `fetch`:
//! the Jobs tab's history (`TrainArea.follow` in `assets/train-area.js`: a busy run's state, step
//! text and settings line kept current from `GET /v1/train?poll=1`, Finish now and the early-stop
//! notice, the page moving on once the run ends, charts drawn when their `<details>` opens), the
//! "Last <kind>" line of Import, Auto-label and Train, the Train tab's runs line
//! (`assets/train-train.js`) and the shared `TrainArea` helpers (`jobs(query)`, the auto-label
//! options kept for an import, the form toggles).
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{have_node, run_node_ok};

/// A stub DOM with the selectors the tab scripts use (`tag`, `#id`, `.cls`, `[attr]`,
/// `[attr="v"]`, `:checked`, `:not(:disabled)`, the descendant combinator and `,`), a fake clock behind `setTimeout`
/// and a fake `fetch` the driver answers. `process.argv[2]` is the assets folder.
const KIT: &str = r##"
const assert = require('assert'), fs = require('fs'), path = require('path'), vm = require('vm');
const ASSETS = process.argv[2];
const tick = () => new Promise(r => setImmediate(r));
const flush = async () => { for (let i = 0; i < 8; i++) await tick(); };

// One compound selector ("tr[data-run=\"a\"]", ".tr-settings", "input:checked") as a test.
function compound(s) {
  const tests = [];
  const re = /^([a-z][a-z0-9]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\]|:(checked)|:(not\(:disabled\))/gi;
  let m, at = 0;
  while ((m = re.exec(s)) && m.index === at) {
    at = re.lastIndex;
    if (m[1]) { const t = m[1].toUpperCase(); tests.push(e => e.tagName === t); }
    else if (m[2]) { const id = m[2]; tests.push(e => e.id === id); }
    else if (m[3]) { const c = m[3]; tests.push(e => e.classList.contains(c)); }
    else if (m[4]) { const k = m[4], v = m[5]; tests.push(e => e.hasAttribute(k) && (v === undefined || e.getAttribute(k) === v)); }
    else if (m[6]) tests.push(e => !!e.checked);
    else if (m[7]) tests.push(e => !e.disabled);
  }
  if (at !== s.length) throw new Error('the stub DOM cannot match ' + JSON.stringify(s));
  return e => tests.every(t => t(e));
}
function matcher(sel) {
  if (sel.indexOf(',') >= 0) { const any = sel.split(',').map(matcher); return e => any.some(m => m(e)); }
  const parts = sel.trim().split(/\s+(?=(?:[^"]*"[^"]*")*[^"]*$)/).map(compound);
  return e => {
    if (!parts[parts.length - 1](e)) return false;
    let i = parts.length - 2, p = e.parentNode;
    for (; i >= 0 && p; p = p.parentNode) if (parts[i](p)) i--;
    return i < 0;
  };
}
const camel = k => k.replace(/-([a-z])/g, (_, c) => c.toUpperCase());
const kebab = k => k.replace(/[A-Z]/g, c => '-' + c.toLowerCase());
class El {
  constructor(tag, attrs, kids) {
    this.tagName = String(tag).toUpperCase(); this.attrs = {}; this.children = []; this.parentNode = null;
    this.listeners = {}; this._text = ''; this.hidden = false; this.value = ''; this.checked = false; this.disabled = false;
    this.open = false; this.style = {};
    const cls = () => (this.attrs['class'] || '').split(/\s+/).filter(Boolean);
    this.classList = {contains: c => cls().indexOf(c) >= 0,
      add: (...c) => { this.className = cls().concat(c.filter(x => cls().indexOf(x) < 0)).join(' '); },
      remove: (...c) => { this.className = cls().filter(x => c.indexOf(x) < 0).join(' '); },
      toggle: (c, on) => { if (on === undefined ? !cls().includes(c) : on) this.classList.add(c); else this.classList.remove(c); }};
    const self = this;
    this.dataset = new Proxy({}, {
      get: (_, k) => self.attrs['data-' + kebab(String(k))],
      set: (_, k, v) => { self.attrs['data-' + kebab(String(k))] = String(v); return true; },
      has: (_, k) => ('data-' + kebab(String(k))) in self.attrs,
    });
    Object.keys(attrs || {}).forEach(k => {
      const v = attrs[k];
      if (k === 'hidden') this.hidden = !!v; else if (k === 'checked') this.checked = !!v;
      else if (k === 'value') this.value = String(v); else if (k === 'disabled') this.disabled = !!v;
      else this.attrs[k] = String(v);
    });
    (kids || []).forEach(c => this.appendChild(typeof c === 'string' ? new El('#text', {}).setText(c) : c));
  }
  setText(t) { this._text = t; return this; }
  get id() { return this.attrs.id || ''; }
  set id(v) { this.attrs.id = String(v); }
  get className() { return this.attrs['class'] || ''; }
  set className(v) { this.attrs['class'] = String(v); }
  get name() { return this.attrs.name || ''; }
  set name(v) { this.attrs.name = String(v); }
  get type() { return this.attrs.type || ''; }
  set type(v) { this.attrs.type = String(v); }
  get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
  set textContent(v) { this._text = String(v == null ? '' : v); this.children.forEach(c => { c.parentNode = null; }); this.children = []; }
  get innerHTML() { return this.textContent; }
  set innerHTML(v) { this.textContent = v; }
  get nextSibling() { const p = this.parentNode; if (!p) return null; return p.children[p.children.indexOf(this) + 1] || null; }
  get childElementCount() { return this.children.length; }
  get firstChild() { return this.children[0] || null; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
  hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(c) { if (c.parentNode) c.remove(); this.children.push(c); c.parentNode = this; return c; }
  insertBefore(c, ref) { if (c.parentNode) c.remove(); const i = ref ? this.children.indexOf(ref) : -1; this.children.splice(i < 0 ? this.children.length : i, 0, c); c.parentNode = this; return c; }
  replaceChildren(...cs) { this.textContent = ''; cs.forEach(c => this.appendChild(c)); }
  remove() { if (this.parentNode) { this.parentNode.children = this.parentNode.children.filter(x => x !== this); this.parentNode = null; } }
  addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
  dispatch(t) { const ev = {type: t, target: this, preventDefault() {}}; (this.listeners[t] || []).slice().forEach(f => f(ev)); return ev; }
  all() { const out = []; const walk = e => e.children.forEach(c => { out.push(c); walk(c); }); walk(this); return out; }
  querySelectorAll(sel) { const m = matcher(sel); return this.all().filter(m); }
  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
  closest(sel) { const m = matcher(sel); for (let e = this; e; e = e.parentNode) if (m(e)) return e; return null; }
}
const h = (tag, attrs, kids) => new El(tag, attrs, kids);

// A page: `body` (an El), the scripts (assets file names) and `route(req)` -> {json, status} or
// nothing (held; req.respond(json, status) answers it later).
function page(o) {
  const W = {now: 0, seq: 0, timers: [], reqs: [], assigned: []};
  const body = o.body || h('body');
  const doc = {
    hidden: false, readyState: 'complete', cookie: '', body,
    getElementById: id => body.querySelector('#' + id) || (body.id === id ? body : null),
    querySelector: s => body.querySelector(s), querySelectorAll: s => body.querySelectorAll(s),
    createElement: t => h(t), createTextNode: t => new El('#text').setText(String(t)),
    addEventListener() {}, removeEventListener() {},
  };
  const store = () => { const m = {}; return {getItem: k => (k in m ? m[k] : null), setItem: (k, v) => { m[k] = String(v); }, removeItem: k => { delete m[k]; }}; };
  const ctx = vm.createContext({console, URL, URLSearchParams, AbortController});
  ctx.setTimeout = (f, ms) => { const t = {id: ++W.seq, at: W.now + (ms || 0), f}; W.timers.push(t); return t.id; };
  ctx.clearTimeout = id => { W.timers = W.timers.filter(t => t.id !== id); };
  ctx.setInterval = () => 0;
  W.load = name => vm.runInContext(fs.readFileSync(path.join(ASSETS, name), 'utf8'), ctx, {filename: name});
  W.load('live.js');   // before `document`: PrismPoll only
  W.load('dom.js');    // PrismDom, PrismFetch, PrismFmt (base.html loads it next)
  const p = o.path || '/train/train';
  Object.assign(ctx, {
    PrismSort: {attach() {}, apply() {}},   // sort.js, the page's table sorter
    window: ctx, document: doc, history: {replaceState() {}},
    location: {hash: '', search: o.search || '', pathname: p, origin: 'https://h',
      assign: u => W.assigned.push(u), replace: u => W.assigned.push(u), reload() {}},
    sessionStorage: store(), localStorage: store(), matchMedia: () => ({matches: false}),
    addEventListener() {}, CSS: {escape: s => String(s)}, confirm: () => true,
  });
  ctx.fetch = (url, init) => {
    init = init || {};
    const req = {url: String(url), method: init.method || 'GET', body: init.body ? String(init.body) : '', init, done: false};
    W.reqs.push(req);
    return new Promise((res, rej) => {
      req.respond = (json, status) => {
        if (req.done) return;
        req.done = true; status = status || 200;
        res({ok: status < 400, status, json: () => json === undefined ? Promise.reject(new SyntaxError('not JSON')) : Promise.resolve(JSON.parse(JSON.stringify(json)))});
      };
      if (init.signal) init.signal.addEventListener('abort', () => { if (req.done) return; req.done = true; req.aborted = true; const e = new Error('aborted'); e.name = 'AbortError'; rej(e); });
      const r = o.route ? o.route(req, W) : null;
      if (r) req.respond(r.json, r.status);
    });
  };
  W.advance = async ms => {
    const end = W.now + ms;
    for (let guard = 0; guard < 10000; guard++) {
      const next = W.timers.filter(t => t.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
      if (!next) break;
      W.timers = W.timers.filter(t => t !== next); W.now = next.at; next.f(); await flush();
    }
    W.now = end; await flush();
  };
  W.ctx = ctx; W.doc = doc; W.body = body;
  (o.scripts || []).forEach(W.load);
  return W;
}
"##;

/// The Train tab's scripts, in the order `templates/train/training.html` loads them (no runs with
/// a history on these pages, so no train-metrics.js).
const TRAIN_TAB: &str = "['train-area.js', 'train-train.js']";

/// The Jobs tab's scripts (`templates/train/training.html`, without the chart scripts).
const JOBS_TAB: &str = "['train-area.js', 'train-jobs.js']";

/// Run `KIT` + `driver` (it asserts and prints `ok` at the end).
fn run(driver: &str) {
    let assets = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
    let driver = driver
        .replace("TRAIN_TAB", TRAIN_TAB)
        .replace("JOBS_TAB", JOBS_TAB);
    run_node_ok(&format!("{KIT}\n{driver}\n"), &[assets.as_os_str()]);
}

/// The Jobs tab's history: a busy run's row follows the 3 s poll (state, the step text, the
/// settings line under it, Pause / Resume, Finish now, the early-stop notice), and once the run
/// has ended the page goes to its own address (not a reload, which would post the form again).
#[test]
fn a_busy_run_is_followed_until_it_ends_and_the_page_moves_on() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const row = h('tr', {'data-run': 'r1'}, [
    h('td', {'data-field': 'state'}, ['running']),
    h('td', {}, [h('progress', {'data-field': 'percent', value: '5'}), h('span', {'data-field': 'describe'}, ['starting']),
      h('ul', {'data-field': 'warnings', hidden: true}),
      h('div', {'data-field': 'extend', 'data-run': 'r1', 'data-ext': '0', hidden: true}, [
        h('span', {'data-field': 'extend-text'}), h('button', {'data-field': 'extend-stop'}),
        h('button', {'data-action': 'extend-continue'})]),
      h('details', {'class': 'tr-logbox', 'data-run': 'r1', hidden: true}, [h('pre', {'data-field': 'log'})])]),
    h('td', {}, [h('form', {'data-field': 'pause'}), h('form', {'data-field': 'resume', hidden: true}),
      h('form', {'data-field': 'finish', hidden: true})])]);
  const body = h('body', {}, [h('table', {id: 'training-history'}, [row])]);
  let answer = null;
  const run1 = (state, extra) => Object.assign({id: 'r1', state, percent: 40, stage: 'train', step: 3, steps: 6, detail: 'epoch 12/50',
    device: 'cuda:0', progress: {batch_size: 8, imgsz: 640, settings: {batch: 16, lr: 0.001, lr_schedule: 'cosine', lr_min_factor: 0.01,
      epochs: 50, patience: 10, seed: 0, scene: 'night', workers: 4},
      extension: {extension: 2, text: 'Validation still improves.', keep_epoch: 11}},
    dataset: {warnings: ['few night frames']}, log: ['a', 'b']}, extra || {});
  answer = {runs: [run1('running')], tasks: []};
  const W = page({path: '/train/jobs', body, scripts: JOBS_TAB, route: req => /^\/v1\/train\?poll=1/.test(req.url) && answer ? {json: answer} : null});
  await W.advance(0);
  const polls = () => W.reqs.filter(r => /^\/v1\/train\?poll=1/.test(r.url)).length;
  assert.strictEqual(polls(), 1, 'asks at once: ' + W.reqs.map(r => r.url).join(' '));
  const f = n => row.querySelector('[data-field="' + n + '"]');
  assert.strictEqual(f('describe').textContent, 'train (3/6): epoch 12/50');
  assert.strictEqual(f('percent').value, 40);
  assert.strictEqual(row.querySelector('.tr-settings').textContent,
    'cuda:0 · batch 8 (OOM retry from 16) · 640 px · lr 1e-3 cosine → 0.01× · cap 50 ep · patience 10 · seed 0 · night · workers 4');
  assert.deepStrictEqual(f('warnings').children.map(c => c.textContent), ['few night frames']);
  assert.strictEqual(f('warnings').hidden, false);
  assert.strictEqual(f('finish').hidden, false, 'Finish now while it trains');
  assert.strictEqual(f('pause').hidden, false);
  assert.strictEqual(f('resume').hidden, true);
  assert.strictEqual(f('extend').hidden, false, 'the early-stop notice');
  assert.strictEqual(f('extend').dataset.ext, '2');
  assert.strictEqual(f('extend-stop').textContent, 'Stop now and keep epoch 11');
  assert.strictEqual(row.querySelector('details').hidden, false, 'the log box shows');
  assert.strictEqual(f('log').textContent, 'a\nb');
  // Paused: Resume, the stage named; the poll comes 3 s after the answer.
  answer = {runs: [run1('paused')], tasks: []};
  await W.advance(2999);
  assert.strictEqual(polls(), 1, 'not before 3 s');
  await W.advance(1);
  assert.strictEqual(polls(), 2);
  assert.strictEqual(f('describe').textContent, 'paused (train 3/6): epoch 12/50');
  assert.strictEqual(f('pause').hidden, true);
  assert.strictEqual(f('resume').hidden, false);
  // Continue hides that notice for this early-stop point.
  row.querySelector('[data-action="extend-continue"]').dispatch('click');
  assert.strictEqual(f('extend').hidden, true);
  await W.advance(3000);
  assert.strictEqual(f('extend').hidden, true, 'stays hidden on the next poll');
  assert.deepStrictEqual(W.assigned, [], 'nothing ended yet');
  // It ended: the page goes to its own address, and the loop stops.
  answer = {runs: [run1('done', {stage: null, progress: {}})], tasks: []};
  await W.advance(3000);
  assert.deepStrictEqual(W.assigned, ['/train/jobs']);
  const n = polls();
  await W.advance(30000);
  assert.strictEqual(polls(), n, 'no poll after the page moved on');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// A finished row beside a busy one: every 3 s poll names it too, and its settings line goes
/// inside its More (the `details.tr-done` outcome), after the facts line, never beside it: the
/// closed row stays one line. A second poll writes the same line again, never a second one.
#[test]
fn a_finished_rows_settings_stay_inside_its_more() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const busyRow = h('tr', {'data-run': 'r1'}, [h('td', {'data-field': 'state'}, ['running']),
    h('td', {}, [h('progress', {'data-field': 'percent'}), h('span', {'data-field': 'describe'}, ['starting'])])]);
  const facts = h('p', {'class': 'muted small tr-done-facts'}, ['yolo26s']);
  const outcome = h('details', {'class': 'more-line tr-done', 'data-field': 'outcome'}, [
    h('summary', {}, ['Done: mAP 0.61']), h('p', {'class': 'tr-outcome-more'}, ['42 epochs']), facts,
    h('ul', {'data-field': 'warnings', hidden: true}),
    h('details', {'class': 'tr-logbox', 'data-run': 'r2', hidden: true}, [h('pre', {'data-field': 'log'})])]);
  const cell = h('td', {'class': 'rc-block'}, [outcome]);
  const doneRow = h('tr', {'data-run': 'r2'}, [h('td', {'data-field': 'state'}, ['done']), cell]);
  const body = h('body', {}, [h('table', {id: 'training-history'}, [busyRow, doneRow])]);
  const settings = {batch: 16, lr: 0.001, epochs: 50, patience: 10, seed: 0};
  const answer = {runs: [
    {id: 'r1', state: 'running', percent: 10, stage: 'train', step: 1, steps: 6, progress: {settings}},
    {id: 'r2', state: 'done', percent: 100, progress: {settings}}], tasks: []};
  const W = page({path: '/train/jobs', body, scripts: JOBS_TAB, route: req => /^\/v1\/train\?poll=1/.test(req.url) ? {json: answer} : null});
  await W.advance(0);
  await W.advance(3000);
  assert.ok(W.reqs.filter(r => /^\/v1\/train\?poll=1/.test(r.url)).length >= 2, 'polled twice');
  // The cell holds the outcome only; the line is inside it, right after the facts.
  assert.deepStrictEqual(cell.children, [outcome], 'nothing beside the closed outcome');
  const lines = doneRow.querySelectorAll('.tr-settings');
  assert.strictEqual(lines.length, 1, 'one line after two polls');
  assert.strictEqual(lines[0].parentNode, outcome);
  assert.strictEqual(facts.nextSibling, lines[0]);
  assert.ok(lines[0].textContent.indexOf('cap 50 ep') >= 0, lines[0].textContent);
  // The busy row keeps its line after its progress.
  assert.strictEqual(busyRow.querySelector('[data-field="describe"]').nextSibling, busyRow.querySelector('.tr-settings'));
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// Nothing busy on the page: no poll at all, and Remove with files asks first.
#[test]
fn an_idle_jobs_card_does_not_poll_and_remove_asks_first() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const del = h('form', {'data-confirm': 'Delete the files of run x (1 GB) from this machine?'});
  const body = h('body', {}, [h('table', {id: 'training-history'}, [
    h('tr', {'data-run': 'r1'}, [h('td', {'data-field': 'state'}, ['done']), h('td', {}, [del])])])]);
  const W = page({path: '/train/models', body, scripts: TRAIN_TAB});
  const asked = [];
  W.ctx.confirm = q => { asked.push(q); return false; };
  await W.advance(10000);
  assert.deepStrictEqual(W.reqs.map(r => r.url), [], 'nothing busy: nothing asked');
  let prevented = false;
  (del.listeners.submit || []).forEach(fn => fn({preventDefault() { prevented = true; }}));
  assert.deepStrictEqual(asked, ['Delete the files of run x (1 GB) from this machine?']);
  assert.ok(prevented, 'Cancel keeps the files');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The Jobs history's Kind and Failed filters apply on change (the form is submitted); the Show
/// button, the fallback without scripts, is hidden.
#[test]
fn the_jobs_filters_apply_on_change() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const show = h('button', {type: 'submit', 'data-no-js-only': ''}, ['Show']);
  const form = h('form', {'class': 'inline-row tr-history-filter'}, [h('select', {name: 'kind'}), show]);
  let submitted = 0;
  form.requestSubmit = () => { submitted++; };
  const body = h('body', {}, [h('div', {id: 'history', 'data-query': ''}, [form, h('table', {id: 'training-history'})])]);
  const W = page({path: '/train/jobs', body, scripts: JOBS_TAB});
  await W.advance(0);
  assert.strictEqual(show.hidden, true, 'Show is for a page without scripts');
  assert.strictEqual(submitted, 0);
  form.dispatch('change');
  assert.strictEqual(submitted, 1, 'a change applies the filter');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The "Last <kind>" line of Import, Auto-label and Train naming a busy job: the cheap job list
/// is asked every 3 s, and once the job has left it the page goes to its own address (the tab's
/// results show); nothing is asked after that.
#[test]
fn a_last_line_naming_a_busy_job_moves_on_once_it_ends() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const line = h('p', {'class': 'muted tr-last', id: 'jobs', 'data-job': 't1'}, [h('a', {href: '/train/jobs?kind=import#job-t1'}, ['Import running: step 2 of 5.'])]);
  let listed = true;
  const W = page({path: '/train/import', body: h('body', {}, [line]), scripts: JOBS_TAB,
    route: req => /^\/v1\/train\/jobs/.test(req.url) ? {json: {jobs: {active: listed ? [{id: 't1'}] : [{id: 'other'}], queued: []}}} : null});
  await W.advance(0);
  const asks = () => W.reqs.filter(r => /^\/v1\/train\/jobs/.test(r.url)).length;
  assert.strictEqual(asks(), 1, W.reqs.map(r => r.url).join(' '));
  await W.advance(3000);
  assert.strictEqual(asks(), 2);
  assert.deepStrictEqual(W.assigned, [], 'still listed');
  listed = false;
  await W.advance(3000);
  assert.deepStrictEqual(W.assigned, ['/train/import']);
  const n = asks();
  await W.advance(30000);
  assert.strictEqual(asks(), n, 'no ask after the page moved on');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The Jobs tab while its history follows a busy job: the live list rides that 3 s chain (one
/// chain on the page, each tick asking both), a queued run's hidden charts row shows once it runs,
/// and when the job ends the page goes to its own address with the history's filter kept.
#[test]
fn the_jobs_tab_runs_one_chain_and_keeps_its_filter() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const strip = h('div', {id: 'train-strip', 'data-tab': 'jobs', hidden: true}, [h('ul', {id: 'train-counts'}),
    h('p', {'class': 'train-next'}, [h('span', {id: 'train-next-text'}), h('a', {id: 'train-next-link'})])]);
  const row = h('tr', {'data-run': 'r1'}, [h('td', {'data-field': 'state'}, ['queued'])]);
  const charts = h('tr', {'class': 'tr-metrics-row', hidden: true}, [h('td', {}, [h('details', {'class': 'tr-charts', 'data-run': 'r1'})])]);
  const body = h('body', {}, [strip, h('p', {id: 'train-jobs-empty'}), h('div', {id: 'train-jobs', hidden: true}),
    h('div', {id: 'history', 'data-query': '?kind=training'}, [h('table', {id: 'training-history'}, [row, charts])])]);
  let state = 'queued', hold = false, held = null;
  const W = page({path: '/train/jobs', search: '?kind=training', body, route: req => {
    if (/^\/v1\/train\?poll=1/.test(req.url) && hold) { held = req; return null; }
    if (/^\/v1\/train\?poll=1/.test(req.url)) return {json: {runs: [{id: 'r1', state, percent: 0, progress: {}}], tasks: []}};
    if (/^\/v1\/train\/jobs/.test(req.url)) return {json: {jobs: {active: [], queued: []}}};
    if (/^\/v1\/train\/summary/.test(req.url)) return {json: {summary: {counted: true}, next: {text: '', label: '', link: '/train/jobs', tab: 'jobs', key: 'job'}}};
    return null;
  }});
  // tr.nextElementSibling, which the stub DOM spells nextSibling.
  Object.defineProperty(row, 'nextElementSibling', {get: () => row.nextSibling});
  const loaded = [];
  W.doc.addEventListener = (t, f) => { if (t === 'DOMContentLoaded') loaded.push(f); };
  JOBS_TAB.forEach(W.load);
  loaded.forEach(f => f());
  await W.advance(0);
  const count = re => W.reqs.filter(r => re.test(r.url)).length;
  const polls = () => count(/^\/v1\/train\?poll=1/), lists = () => count(/^\/v1\/train\/jobs/);
  assert.ok(lists() >= 1, 'the live list is asked at once: ' + W.reqs.map(r => r.url).join(' '));
  for (let i = 0; i < 3; i++) {
    const [p, l] = [polls(), lists()];
    await W.advance(3000);
    assert.deepStrictEqual([polls() - p, lists() - l], [1, 1], 'one tick asks both, once: ' + W.reqs.map(r => r.url).join(' '));
  }
  // One chain: while the history's answer is out, the list is not asked either.
  hold = true;
  await W.advance(3000);
  const l0 = lists();
  await W.advance(9000);
  assert.strictEqual(lists(), l0, 'no second chain asks the list meanwhile');
  hold = false;
  held.respond({runs: [{id: 'r1', state, percent: 0, progress: {}}], tasks: []});
  await W.advance(0);
  await W.advance(3000);
  assert.strictEqual(lists(), l0 + 1, 'the chain goes on once answered');
  assert.strictEqual(charts.hidden, true, 'queued: nothing to draw');
  state = 'running';
  await W.advance(3000);
  assert.strictEqual(charts.hidden, false, 'running: its charts row shows');
  assert.strictEqual(charts.querySelector('details').open, true);
  state = 'done';
  await W.advance(3000);
  assert.deepStrictEqual(W.assigned, ['/train/jobs?kind=training'], 'the filter is kept');
  const [p, l] = [polls(), lists()];
  await W.advance(30000);
  assert.deepStrictEqual([polls(), lists()], [p, l], 'nothing asked after the page moved on');
  // here(): a tab keeps its query, a form's POST address never does.
  const T = W.ctx.TrainArea;
  assert.strictEqual(T.here({pathname: '/train/jobs', search: '?failed=1', hash: '#job-a'}), '/train/jobs?failed=1#job-a');
  assert.strictEqual(T.here({pathname: '/train/jobs/cancel', search: '?x=1', hash: ''}), '/train/jobs/cancel');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// A finished run's charts in the history wait in a closed `<details class="tr-charts">`:
/// nothing is asked or drawn until it opens; opening it asks once and draws, and opening it again
/// draws from that answer.
#[test]
fn closed_charts_are_drawn_when_they_first_open() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const host = h('div', {'class': 'tr-metrics', 'data-run': 'r1'});
  const det = h('details', {'class': 'tr-charts', 'data-run': 'r1'}, [h('summary', {}, ['Training charts']), host]);
  const charts = h('tr', {'class': 'tr-metrics-row', 'data-sort-follow': ''}, [h('td', {}, [det])]);
  const row = h('tr', {'data-run': 'r1'}, [h('td', {'data-field': 'state'}, ['done'])]);
  const body = h('body', {}, [h('table', {id: 'training-history'}, [row, charts])]);
  const W = page({path: '/train/jobs', body, route: req => /^\/v1\/train\?poll=1/.test(req.url)
    ? {json: {runs: [{id: 'r1', state: 'done', progress: {history: [{epoch: 1}]}}], tasks: [], metrics: []}} : null});
  const drawn = [];
  W.ctx.TrainMetrics = {keysOf: () => [], signature: () => 'same', refresh() {},
    render: el => { drawn.push(el.dataset.run); el.appendChild(h('svg')); }};
  JOBS_TAB.forEach(W.load);
  await W.advance(0);
  assert.deepStrictEqual(W.reqs.map(r => r.url), [], 'closed: nothing asked');
  det.open = true; det.dispatch('toggle');
  await W.advance(0);
  assert.deepStrictEqual(W.reqs.map(r => r.url), ['/v1/train?poll=1']);
  assert.deepStrictEqual(drawn, ['r1']);
  assert.strictEqual(charts.hidden, false);
  det.open = false; det.dispatch('toggle'); det.open = true; det.dispatch('toggle');
  await W.advance(0);
  assert.strictEqual(W.reqs.length, 1, 'drawn from the last answer');
  assert.deepStrictEqual(drawn, ['r1'], 'the same history is not drawn again');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The Train tab's runs, in the sticky bar's line: one run per ticked scene per ticked model, named before queuing;
/// several runs turn the model name field off.
#[test]
fn the_runs_line_names_each_run() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const m1 = h('input', {type: 'checkbox', name: 'model', value: 'yolo11s', checked: true});
  const m2 = h('input', {type: 'checkbox', name: 'model', value: 'rfdetr-s'});
  const day = h('input', {type: 'checkbox', name: 'scene', value: 'day', 'data-prefix': 'day'});
  const night = h('input', {type: 'checkbox', name: 'scene', value: 'night', 'data-prefix': 'night'});
  const bal = h('input', {type: 'checkbox', name: 'balance', value: 'camera-day'});
  const name = h('input', {type: 'text', id: 'train-name'});
  const bar = h('span', {id: 'train-summary'});
  const ds = h('input', {type: 'checkbox', name: 'dataset', value: '/exports/a', checked: true});
  const queue = h('button', {type: 'submit', id: 'train-queue'});
  const form = h('form', {id: 'train'}, [ds, m1, m2, day, night, bal, name, h('span', {id: 'train-name-hint'}, ['one name']), bar, queue]);
  const W = page({path: '/train/train', body: h('body', {}, [form]), scripts: TRAIN_TAB});
  await W.advance(0);
  assert.strictEqual(bar.textContent, 'Queues 1 run: custom-yolo11s.', 'the sticky bar says it');
  assert.strictEqual(queue.disabled, false);
  // No dataset ticked: the bar says so and Queue training waits.
  ds.checked = false; ds.dispatch('change');
  assert.strictEqual(bar.textContent, 'Tick a dataset to train on.');
  assert.strictEqual(queue.disabled, true);
  ds.checked = true; ds.dispatch('change');
  assert.strictEqual(queue.disabled, false);
  // No model ticked: the bar says so and Queue training waits for one too.
  m1.checked = false; m1.dispatch('change');
  assert.strictEqual(bar.textContent, 'Tick a model to train.');
  assert.strictEqual(queue.disabled, true);
  m1.checked = true; m1.dispatch('change');
  assert.strictEqual(queue.disabled, false);
  // Every listed export missing (their boxes disabled): the bar says so, not "No dataset yet".
  ds.disabled = true; ds.dispatch('change');
  assert.strictEqual(bar.textContent, 'The listed exports are missing: export again, or give another folder.');
  assert.strictEqual(queue.disabled, true);
  ds.disabled = false; ds.dispatch('change');
  assert.strictEqual(queue.disabled, false);
  assert.strictEqual(name.disabled, false);
  day.checked = true; night.checked = true; m2.checked = true; bal.checked = true; bal.dispatch('change');
  assert.strictEqual(bar.textContent,
    'Queues 4 runs: day-yolo11s, night-yolo11s, day-rfdetr-s, … (compared on the same held-out frames); training frames balanced by camera + day.');
  assert.strictEqual(name.disabled, true, 'several runs: each gets its own name');
  assert.strictEqual(form.querySelector('#train-name-hint').textContent, '4 runs: each gets its own name (<scene>-<model>-<date>).');
  m1.checked = false; m2.checked = false; m1.dispatch('change');
  assert.strictEqual(bar.textContent, 'Tick a model to train.', 'no model ticked');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The pre-flight report's line on camera days the exports disagree about: frames and days, each
/// with its own singular, the same words as `train prepare --dry-run` (`preflight::text`).
#[test]
fn the_preflight_counts_frames_and_days_the_exports_disagree_about() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const show = async (moved, days, repeats) => {
    const ds = h('input', {type: 'checkbox', name: 'dataset', value: '/exports/a', checked: true});
    const form = h('form', {id: 'train'}, [ds, h('div', {id: 'train-balance'}), h('div', {id: 'train-balance-preview'})]);
    form.elements = {};
    const pre = h('div', {id: 'train-preflight'});
    const report = {train_frames: 9, disputed_moved: moved, disputed_days: days, duplicates_dropped: repeats};
    const W = page({path: '/train/train', body: h('body', {}, [form, pre]), scripts: TRAIN_TAB,
      route: req => req.url === '/v1/train/balance-preview' ? {json: {success: true, runs: [{scene: 'all', preflight: report}]}} : null});
    await W.advance(1000);
    return pre.textContent;
  };
  const words = ' the exports disagree about (used for testing only)';
  const many = await show(24, 2, 3);
  assert.ok(many.includes('Left out of training: 3 that repeat a frame of another export; 24 frames of 2 camera days' + words + '.'), many);
  const one = await show(1, 1, 0);
  assert.ok(one.includes('Left out of training: 1 frame of 1 camera day' + words + '.'), one);
  const none = await show(0, 0, 0);
  assert.ok(!none.includes('disagree') && none.includes('9 training frames'), none);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// `TrainArea.jobs(query)`, the one reader of `GET /v1/train/jobs` behind the Jobs tab, the Dataset
/// tab's export lines and the Refine tab's check: the list (active, then queued) and the task
/// records; an answer that is not the list (an HTTP error, a proxy's HTML, JSON without `jobs`)
/// rejects, so the poll built on it backs off.
#[test]
fn the_jobs_list_reader_resolves_the_list_and_rejects_anything_else() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const answers = [
    [200, {jobs: {active: [{id: 'a'}], queued: [{id: 'q'}]}, tasks: [{id: 't'}], task: null}],
    [502, undefined],
    [200, undefined],
    [500, {success: false, message: 'x'}],
    [200, {success: true}],
    [200, {jobs: {active: []}}],
  ];
  const W = page({path: '/train/jobs', scripts: ['train-area.js'], route: () => { const a = answers.shift(); return {json: a[1], status: a[0]}; }});
  const TA = W.ctx.TrainArea;
  const ok = await TA.jobs('tasks=busy');
  assert.strictEqual(W.reqs[0].url, '/v1/train/jobs?tasks=busy');
  assert.strictEqual(W.reqs[0].init.cache, 'no-store');
  assert.deepStrictEqual(JSON.parse(JSON.stringify(ok)),
    {active: [{id: 'a'}], queued: [{id: 'q'}], all: [{id: 'a'}, {id: 'q'}], task: null, tasks: [{id: 't'}]});
  const why = [];
  for (let i = 0; i < 5; i++) why.push(await TA.jobs().then(() => 'resolved', e => e.message));
  assert.strictEqual(W.reqs[1].url, '/v1/train/jobs');
  assert.deepStrictEqual(why, ['HTTP 502', 'not JSON', 'HTTP 500', 'no job list in the answer', 'no job list in the answer']);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The shared form helpers: `toggle` shows the blocks the checked radio names and disables the
/// fields of the others; the auto-label settings a run posted are kept for the run an import chains
/// (without the frames, classes and confirmations), and the defaults stand in before any run.
#[test]
fn the_form_helpers_toggle_and_keep_the_auto_label_settings() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const folder = h('input', {type: 'radio', name: 'source', value: 'folder', checked: true});
  const video = h('input', {type: 'radio', name: 'source', value: 'video'});
  const a = h('div', {'data-source': 'folder'}, [h('input', {name: 'path'})]);
  const b = h('div', {'data-source': 'video both'}, [h('select', {name: 'camera'})]);
  const form = h('form', {id: 'f'}, [folder, video, a, b]);
  const W = page({path: '/train/import', body: h('body', {}, [form]), scripts: ['train-area.js']});
  const TA = W.ctx.TrainArea;
  TA.toggle(form, 'source', 'data-source');
  assert.deepStrictEqual([a.hidden, a.children[0].disabled, b.hidden, b.children[0].disabled], [false, false, true, true]);
  folder.checked = false; video.checked = true; video.dispatch('change');
  assert.deepStrictEqual([a.hidden, a.children[0].disabled, b.hidden, b.children[0].disabled], [true, true, false, false]);
  assert.strictEqual(TA.checked(form, 'source'), 'video');
  // Before any auto-label run: the form's defaults.
  assert.deepStrictEqual(JSON.parse(JSON.stringify(TA.alOptions()))[0], ['mode', 'labelers']);
  const al = h('form', {id: 'autolabel-form'});
  TA.keepAlOptions(al);
  al.listeners.formdata[0]({formData: new Map([['gdino', 'base'], ['classes', 'person'], ['limit', '50'], ['vlm', 'off'], ['confirm_large', '1']])});
  assert.deepStrictEqual(JSON.parse(JSON.stringify(TA.alOptions())), [['gdino', 'base'], ['vlm', 'off']]);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// The strip's "Suggested next" line (`TrainArea.nextShown`) shows only where it leads somewhere:
/// not on the tab it links to (unless it asks for a list or a card the page is not on), not on
/// Jobs for a job, never on Review.
#[test]
fn the_suggested_next_line_shows_only_where_it_leads_somewhere() {
    if !have_node() {
        return;
    }
    run(r##"
const W = page({path: '/train/collect', body: h('body', {}, []), scripts: ['train-area.js']});
const shown = W.ctx.TrainArea.nextShown;
const n = (tab, link, key) => ({tab, link, key: key || 'review', text: 't', label: 'l'});
assert.strictEqual(shown(n('review', '/train/review'), 'collect', ''), true, 'another tab');
assert.strictEqual(shown(n('collect', '/train/collect'), 'collect', ''), false, 'its own tab');
assert.strictEqual(shown(n('refine', '/train/refine#quick-check'), 'refine', ''), true, 'a card the page is not on');
assert.strictEqual(shown(n('refine', '/train/refine#quick-check'), 'refine', '#quick-check'), false, 'the card it is on');
assert.strictEqual(shown(n('train', '/train/train', 'job'), 'jobs', ''), false, 'Jobs shows the job');
assert.strictEqual(shown(n('train', '/train/train', 'job'), 'models', ''), true);
assert.strictEqual(shown(n('autolabel', '/train/autolabel'), 'review', ''), false, 'never on Review');
assert.strictEqual(shown(n('review', '/train/review?auto=refine'), 'review', ''), false);
// A model decision shows on the model tabs only, never on the data tabs.
for (const key of ['benchmark_model', 'use_model']) {
  for (const tab of ['collect', 'import', 'autolabel', 'refine']) {
    assert.strictEqual(shown(n('models', '/train/models#run-r1', key), tab, ''), false, key + ' on ' + tab);
  }
  for (const tab of ['dataset', 'train', 'jobs']) {
    assert.strictEqual(shown(n('models', '/train/models#run-r1', key), tab, ''), true, key + ' on ' + tab);
  }
}
assert.strictEqual(shown(n('benchmark', '/benchmark/run', 'benchmark_model'), 'models', ''), true);
assert.strictEqual(shown(n('dataset', '/train/dataset', 'export'), 'collect', ''), true, 'a data step still shows');
console.log('ok');
"##);
}

/// The sticky bars' lines (`TrainArea.importLine`, `refineLine`, `trainLine`, `ticksLine`): what
/// the tab's main button does with what its form holds, in one sentence, or what it still needs
/// (`importMissing`: the page disables Import until nothing is missing).
#[test]
fn the_sticky_bar_lines_say_what_the_button_does() {
    if !have_node() {
        return;
    }
    run(r##"
const T = page({path: '/train/collect', body: h('body', {}, []), scripts: ['train-area.js']}).ctx.TrainArea;
assert.strictEqual(T.importLine({source: 'path', path: 'D:\\Clips', licensed: true, frames: '200'}), 'Up to 200 frames from D:\\Clips.');
assert.strictEqual(T.importLine({source: 'path', path: 'D:\\Clips', licensed: true, frames: '200', autolabel: true}),
  'Up to 200 frames from D:\\Clips, then auto-label them.');
assert.strictEqual(T.importLine({source: 'url', url: 'https://x.test/v', license: 'CC BY 4.0', licensed: true, frames: ''}), 'Frames from the video at https://x.test/v.');
assert.strictEqual(T.importLine({source: 'dataset', dataset: 'mot17: MOT17', frames: '50'}), 'Up to 50 frames from mot17: MOT17.');
// What is missing, by name; pinned footage needs no licence confirmation.
assert.strictEqual(T.importLine({source: 'path', path: '', frames: '200'}), 'Choose a file or folder and confirm the licence.');
assert.strictEqual(T.importLine({source: 'path', path: 'D:\\Clips', frames: '200'}), 'Confirm the licence.');
assert.strictEqual(T.importLine({source: 'url', url: '', license: 'own footage', licensed: true}), "Give the video's URL.");
// A video needs its licence stated as well as confirmed (the server refuses an empty one); a file
// or folder defaults to "own footage".
assert.strictEqual(T.importLine({source: 'url', url: 'https://x.test/v', licensed: true}), "State the video's licence.");
assert.strictEqual(T.importLine({source: 'url', url: ''}),
  "Give the video's URL, state the video's licence and confirm the licence.");
// Pinned footage needs no confirmation, but something to pick.
assert.strictEqual(T.importMissing({source: 'dataset', dataset: 'mot17: MOT17'}).length, 0);
assert.strictEqual(T.importLine({source: 'dataset', dataset: ''}), 'No pinned footage is listed here.');
assert.strictEqual(T.importMissing({source: 'path', path: 'x', licensed: true}).length, 0);
assert.strictEqual(T.importMissing({source: 'path', path: 'x'}).length, 1);
assert.strictEqual(T.refineLine({quick: false, folds: 5, epochs: 30, scenes: [], cameras: []}),
  'Full check: trains 5 fold models of 30 epochs each; about 5 hours, changes no box.');
assert.strictEqual(T.refineLine({quick: false, folds: 4, epochs: 8, scenes: [], cameras: []}),
  'Full check: trains 4 fold models of 8 epochs each; about an hour, changes no box.');
assert.strictEqual(T.refineLine({quick: false, folds: 3, epochs: 1, scenes: ['night'], cameras: ['front', 'yard']}),
  'Full check: trains 3 fold models of 1 epoch each on night frames of cameras front, yard; under an hour, changes no box.');
assert.strictEqual(T.refineLine({quick: false, folds: null, epochs: null, scenes: [], cameras: []}),
  'Full check: trains fold models; changes no box.');
assert.strictEqual(T.refineLine({quick: true, model: 'custom-a', scenes: [], cameras: ['front']}),
  'Quick check with custom-a on camera front; trains nothing and changes no box.');
assert.strictEqual(T.refineLine({quick: true, model: '', scenes: [], cameras: []}), 'Quick check: pick a model first.');
assert.strictEqual(T.trainLine([]), 'Tick a model to train.');
assert.strictEqual(T.trainLine(['day-a', 'night-a']), 'Queues 2 runs: day-a, night-a.');
assert.strictEqual(T.trainLine(['day-a', 'night-a'], {compared: true, balance: ['camera']}),
  'Queues 2 runs: day-a, night-a (compared on the same held-out frames); training frames balanced by camera.');
// The dataset comes first: none on the page, or none ticked.
assert.strictEqual(T.trainLine(['day-a'], {datasets: 'none'}), 'No dataset yet: export your reviewed frames first.');
assert.strictEqual(T.trainLine([], {datasets: 'unticked'}), 'Tick a dataset to train on.');
assert.strictEqual(T.trainLine(['day-a'], {datasets: 'given'}), 'Queues 1 run: day-a.');
assert.strictEqual(T.ticksLine(0), 'Tick frames to add them to the Review list.');
assert.strictEqual(T.ticksLine(1), 'Adds 1 ticked frame to the Review list.');
assert.strictEqual(T.ticksLine(3), 'Adds 3 ticked frames to the Review list.');
console.log('ok');
"##);
}

/// The strip's counts (`TrainArea.stripItems`): one definition per word, each with its glossary
/// term; "to review" is the Review list (`frames_queued`), the frames never
/// sent to it show apart as "not sent to review" (linking to them), and nothing review-related
/// shows a number while the first count runs.
#[test]
fn the_strip_counts_use_one_definition_per_word() {
    if !have_node() {
        return;
    }
    run(r##"
const W = page({path: '/train/collect', body: h('body', {}, []), scripts: ['train-area.js']});
const items = W.ctx.TrainArea.stripItems;
const s = {counted: true, frames_collected: 17491, frames_to_review: 10987, frames_queued: 6834,
  frames_not_sent: 4153, boxes_to_review: 30000, boxes_queued: 21000, frames_reviewed: 6576,
  exports: 1, runs: 16, models: 16};
const got = JSON.parse(JSON.stringify(items(s)));
assert.deepStrictEqual(got.map(i => [i.n, i.word, i.term || '']), [
  [17491, 'collected', 'frames_collected'],
  [6834, 'to review', 'frames_to_review'],
  [4153, 'not sent to review', 'frames_not_sent'],
  [6576, 'reviewed', 'frames_reviewed'],
  [1, 'export', 'exports'],
  [16, 'runs', ''],
  [16, 'models', ''],
]);
assert.strictEqual(got[1].note, '(21000 boxes)', 'the boxes of the same frames');
assert.strictEqual(got[1].href, undefined, 'the Review tab itself: its default list');
assert.strictEqual(got[2].href, '/train/review?source=all');
// Every term is in the glossary.
const G = page({path: '/train/collect', body: h('body', {}, []), scripts: ['glossary.js']}).ctx.PrismGlossary;
got.filter(i => i.term).forEach(i => assert.ok(G.text(i.term), i.term));
// Nothing outside the list: no "not sent" item. Still counting: dots, no list item either.
assert.strictEqual(items(Object.assign({}, s, {frames_not_sent: 0})).length, 6);
const counting = JSON.parse(JSON.stringify(items(Object.assign({}, s, {counted: false}))));
assert.deepStrictEqual(counting.map(i => i.n), [17491, '…', '…', 1, 16, 16]);
assert.strictEqual(counting[1].note, '');
// N134: what the count could not read stands right after the reviewed frames, before the exports (Review
// cuts the line off at its end), and leads to the Dataset tab's sentence; nothing about it while the
// first count runs.
const next = o => {
  const l = JSON.parse(JSON.stringify(items(Object.assign({}, s, o))));
  return l[l.findIndex(i => i.word === 'reviewed') + 1];
};
assert.deepStrictEqual(next({unreadable: 3}),
  {tab: 'dataset', href: '/train/dataset#coverage', n: 3, word: 'files or folders not read'});
assert.strictEqual(next({unreadable: 1}).word, 'file or folder not read');
assert.strictEqual(next({unreadable: 0}).word, 'export');
assert.strictEqual(next({unreadable: 3, counted: false}).word, 'export');
console.log('ok');
"##);
}

/// N134: the Findings, Static objects and Coverage cards of the Refine tab say how many files and folders
/// their walk could not read, over the numbers and also when there are none; then "none yet" is not
/// claimed. With everything read, no card says a word of it.
#[test]
fn the_refine_cards_say_what_could_not_be_read() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const src = fs.readFileSync(path.join(ASSETS, 'train-refine.js'), 'utf8');
  const spot = {id: 's1', camera: 'yard', label: 'car', labelled: 12, days: 2, open_adds: 0};
  const row = {camera: 'yard', scene: 'day', reviewed: 3, persons: 1, vehicles: 0, vehicle_frames: 0, empty: 0,
    empty_confirmed: 0, unreviewed_person_frames: 0, person: null, vehicle: null};
  const cards = async (n, some) => {
    // Every element the script looks up by its id, empty.
    const ids = Array.from(new Set(Array.from(src.matchAll(/\$\('([\w-]+)'\)/g), m => m[1])));
    const root = h('div', {id: 'refine-tab'}, ids.map(id => h('div', {id})));
    const el = id => root.querySelector('#' + id);
    el('refine-form').elements = {folds: {value: '4'}, epochs: {value: '8'}, scene: {value: ''}, camera: {value: ''},
      allow_large: {checked: false}, model: {value: ''}};
    el('refine-ignore-form').elements = {mode: []};
    const W = page({path: '/train/refine', body: h('body', {}, [root]), scripts: [], route: req => ({json: {
      '/v1/refine': {success: true, folder_missing: false, report: null, quick_report: null, job: null, last: null,
        capability: {models: []}, open: {add: some, verify: 0, relabel: 0, tighten: 0, frames: some, unreadable: n}},
      '/v1/refine/spots': {success: true, folder_missing: false, static_cap: 20, static_cap_max: 100000, truncated: false,
        spots: some ? [spot] : [], totals: {spots: some, labelled_boxes: 12, open_adds: 0}, unreadable: n},
      '/v1/refine/coverage': {success: true, folder_missing: false, rows: some ? [row] : [], unreadable: n},
      '/v1/refine/floor': {success: true, folder_missing: false, saved: null, shown: null, counts: null,
        suggested: {px: 10, input: 384, from: 'default'}, ignore_mode: 'background'},
    }[req.url] || {}})});
    W.ctx.PrismMemory = {ticked: () => false};
    W.load('train-area.js');
    W.load('train-refine.js');
    await flush();
    return ['refine-findings-body', 'refine-statics-body', 'refine-thin-body'].map(id => el(id).textContent);
  };
  const line = '3 files or folders could not be read, so the counts here may be too low.';
  for (const some of [1, 0]) {
    const [findings, statics, thin] = await cards(3, some);
    assert.ok(findings.includes(line), findings);
    assert.ok(statics.includes(line), statics);
    assert.ok(thin.includes('At least ' + line), thin);
    assert.ok(!/ yet\. A spot|review yet/.test(statics + thin), statics + thin);
    assert.strictEqual(statics.includes('No static spots in what could be read.'), !some);
    assert.strictEqual(thin.includes('No frames in what could be read'), !some);
  }
  const whole = await cards(0, 0);
  assert.ok(!whole.join().includes('could not be read'), whole.join());
  assert.ok(whole[1].includes('No static spots yet. A spot'), whole[1]);
  assert.ok(whole[2].includes('No frames in the folder under review yet.'), whole[2]);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}

/// Why the Auto-label form was not sent stands at its top, a screen above the button: every error
/// of the submit brings the message into view, and a plain one does not move the page. Here a run
/// with *Hide the classes left unticked* whose class save answers that the folder under review is
/// missing: the server's note, and nothing sent. Pressed again it is sent.
#[test]
fn why_the_auto_label_form_was_not_sent_is_brought_into_view() {
    if !have_node() {
        return;
    }
    run(r##"
(async () => {
  const note = 'The folder under review is not available: D:\\cctv; connect the drive or choose another folder.';
  const msg = h('p', {id: 'al-classes-msg'});
  const seen = [];
  msg.scrollIntoView = o => seen.push([msg.textContent, o && o.block]);
  const hide = h('input', {type: 'checkbox', id: 'al-hide-unticked', checked: true});
  const form = h('form', {id: 'autolabel-form'}, [h('div', {id: 'al-picker'}), msg, hide, h('button', {type: 'submit'})]);
  form.elements = {};
  let sent = 0, picked = ['car'], answer = {success: true, classes: ['car', 'cat'], hidden: ['cat'], folder_missing: true, note};
  // As in a browser: a submit asked for while the submit event is still on its way does nothing.
  let firing = false;
  const press = () => { firing = true; form.dispatch('submit'); setImmediate(() => { firing = false; }); };
  form.requestSubmit = () => { if (!firing) { sent++; press(); } };
  const W = page({path: '/train/autolabel', body: h('body', {}, [form]), scripts: [],
    route: req => req.url === '/v1/review/classes' ? {json: answer} : null});
  W.load('class-picker.js');
  W.ctx.ClassPicker.fetchCatalog = () => Promise.resolve({classes: ['car', 'cat'], hidden: [], entries: []});
  W.ctx.ClassPicker.create = () => ({getSelected: () => picked});
  W.load('train-area.js');
  W.load('train-autolabel.js');
  await flush();
  press();
  await flush();
  const said = 'The classes are hidden, but the run is not queued. ' + note;
  assert.strictEqual(msg.textContent, said);
  assert.deepStrictEqual(JSON.parse(JSON.stringify(seen)), [[said, 'center']], 'brought into view');
  assert.strictEqual(sent, 0, 'nothing sent');
  // The same for the form's own refusal.
  picked = [];
  press();
  await flush();
  assert.strictEqual(seen.length, 2);
  assert.strictEqual(seen[1][0], 'Choose at least one class to look for.');
  // The folder there and pressed again: nothing is left to hide, so it is sent at once, the page not
  // moved.
  picked = ['car']; answer = {success: true, classes: ['car', 'cat'], hidden: ['cat']};
  hide.checked = true;
  press();
  await flush();
  await W.advance(0);
  assert.strictEqual(sent, 1, 'sent');
  assert.strictEqual(seen.length, 2);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##);
}
