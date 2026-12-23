//! Node tests of `assets/dom.js` (`PrismDom`, `PrismFetch`, `PrismFmt`; QA-141): `PrismFetch.send`,
//! `json` and `postJson` against fake `fetch` answers (200 JSON, 200 `success:false`, 409, 500 HTML,
//! 200 that is not JSON, a rejected fetch, an abort; the Error's message, `status`, `body`,
//! `conflict`; what a request sends), `PrismDom.el` / `clear` / `report` / `say` on a tiny fake
//! document, and the `PrismFmt` formats against the page copies they replaced.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).
use crate::js_harness::{asset, have_node, run_node_ok};

/// Load `assets/dom.js` in a context with a fake `document` and a scriptable `fetch`, then run
/// `body`; it asserts and exits non-zero on a failure.
fn run(body: &str) {
    let driver_js = format!(
        r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
class N {{
  constructor(tag) {{ this.tagName = tag; this.className = ''; this.children = []; this._text = ''; }}
  set textContent(t) {{ this._text = String(t); this.children = []; }}
  get textContent() {{ return this.children.length ? this.children.map(c => c.textContent).join('|') : this._text; }}
  get firstChild() {{ return this.children[0] || null; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  removeChild(c) {{ this.children.splice(this.children.indexOf(c), 1); return c; }}
}}
const sent = [];
let answer = null;   // set by each case: {{status, text, statusText}}, {{reject: msg}}, {{abort}} or {{abortBody}}
const abortError = () => {{ const e = new Error('The operation was aborted.'); e.name = 'AbortError'; return e; }};
const fetchStub = (url, init) => {{
  sent.push({{url, init}});
  if (answer.reject) return Promise.reject(new Error(answer.reject));
  if (answer.abort) return Promise.reject(abortError());
  return Promise.resolve({{
    ok: answer.status >= 200 && answer.status < 300,
    status: answer.status,
    statusText: answer.statusText,
    json: () => new Promise((res, rej) => {{
      if (answer.abortBody) {{ rej(abortError()); return; }}
      try {{ res(JSON.parse(answer.text)); }} catch (e) {{ rej(e); }}
    }})
  }});
}};
const ctx = vm.createContext({{document: {{createElement: (t) => new N(t)}}, fetch: fetchStub, Headers}});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
const D = vm.runInContext('PrismDom', ctx), F = vm.runInContext('PrismFetch', ctx), M = vm.runInContext('PrismFmt', ctx);
const failure = (p) => p.then(() => assert.fail('resolved'), (e) => e);
{body}
"#
    );
    run_node_ok(&driver_js, &[asset("dom.js").as_os_str()]);
}

#[test]
fn json_resolves_with_the_parsed_answer() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {status: 200, text: '{"success":true,"n":3}'};
  const j = await F.json('/v1/x', {headers: {Accept: 'application/json'}});
  assert.strictEqual(j.n, 3);
  assert.strictEqual(sent[0].url, '/v1/x');
  assert.strictEqual(sent[0].init.headers.Accept, 'application/json');
  // An answer without `success` is a success.
  answer = {status: 200, text: '{"items":[]}'};
  assert.deepStrictEqual(Array.from((await F.json('/v1/y')).items), []);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn json_rejects_with_message_status_body_and_conflict() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  // success:false on a 200: the server's message; the body is kept.
  answer = {status: 200, text: '{"success":false,"message":"no such frame"}'};
  let e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'no such frame');
  assert.strictEqual(e.status, 200);
  assert.strictEqual(e.body.success, false);
  assert.strictEqual(e.conflict, false);
  // 409 is a conflict, with or without a body message.
  answer = {status: 409, text: '{"success":false,"message":"changed meanwhile"}'};
  e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.status, 409);
  assert.strictEqual(e.conflict, true);
  assert.strictEqual(e.message, 'changed meanwhile');
  // `conflict` in the body counts on any status.
  answer = {status: 400, text: '{"success":false,"conflict":true}'};
  e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.conflict, true);
  assert.strictEqual(e.message, 'HTTP 400');
  // A not-ok answer with an ok-looking body still rejects.
  answer = {status: 503, text: '{"success":true}'};
  e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'HTTP 503');
  assert.strictEqual(e.status, 503);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn json_names_the_status_when_the_answer_is_not_json() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {status: 500, text: '<html>Internal Server Error</html>'};
  let e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'HTTP 500');
  assert.strictEqual(e.status, 500);
  assert.strictEqual(e.body, null);
  assert.strictEqual(e.conflict, false);
  // A 200 that is not JSON (a proxy's page) is no success either.
  answer = {status: 200, text: '<html>login</html>'};
  e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'HTTP 200');
  assert.strictEqual(e.body, null);
  // So is a JSON `null`.
  answer = {status: 200, text: 'null'};
  e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'HTTP 200');
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn json_passes_a_rejected_fetch_through_untouched() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {reject: 'Failed to fetch'};
  const e = await failure(F.json('/v1/x'));
  assert.strictEqual(e.message, 'Failed to fetch');
  assert.strictEqual(e.status, undefined);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn post_json_sends_the_body_as_json() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {status: 200, text: '{"success":true,"count":2}'};
  const j = await F.postJson('/v1/review/accept-auto', {dry_run: true, camera: 'front'});
  assert.strictEqual(j.count, 2);
  const s = sent[0];
  assert.strictEqual(s.url, '/v1/review/accept-auto');
  assert.strictEqual(s.init.method, 'POST');
  assert.strictEqual(s.init.headers['Content-Type'], 'application/json');
  assert.strictEqual(s.init.headers.Accept, 'application/json');
  assert.strictEqual(s.init.body, '{"dry_run":true,"camera":"front"}');
  answer = {status: 409, text: '{"success":false,"message":"busy"}'};
  const e = await failure(F.postJson('/v1/x', {}));
  assert.strictEqual(e.conflict, true);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn el_sets_class_and_text_only_when_given() {
    if !have_node() {
        return;
    }
    run(r#"
let e = D.el('div');
assert.strictEqual(e.tagName, 'div');
assert.strictEqual(e.className, '');
assert.strictEqual(e.textContent, '');
e = D.el('p', 'note', 'hello');
assert.strictEqual(e.className, 'note');
assert.strictEqual(e.textContent, 'hello');
// null and undefined text set nothing; "" and 0 are text.
assert.strictEqual(D.el('p', null, null).textContent, '');
assert.strictEqual(D.el('p', null, undefined).textContent, '');
assert.strictEqual(D.el('p', null, 0).textContent, '0');
assert.strictEqual(D.el('p', '', '').textContent, '');
console.log('ok');
"#);
}

#[test]
fn clear_removes_every_child() {
    if !have_node() {
        return;
    }
    run(r#"
const box = D.el('div');
box.appendChild(D.el('i', null, 'a'));
box.appendChild(D.el('i', null, 'b'));
D.clear(box);
assert.strictEqual(box.children.length, 0);
D.clear(box);
assert.strictEqual(box.children.length, 0);
console.log('ok');
"#);
}

#[test]
fn report_prints_lines_then_a_capped_warning_list() {
    if !have_node() {
        return;
    }
    run(r#"
const box = D.el('div', null, 'old text');
D.report(box, ['one', 'two']);
assert.deepStrictEqual(box.children.map(c => c.tagName + ':' + c.textContent), ['div:one', 'div:two']);
// Warnings follow in a `warn-list`; an empty list adds nothing.
D.report(box, ['x'], []);
assert.strictEqual(box.children.length, 1);
D.report(box, ['x'], ['w1', 'w2']);
const ul = box.children[1];
assert.strictEqual(ul.tagName, 'ul');
assert.strictEqual(ul.className, 'warn-list');
assert.deepStrictEqual(ul.children.map(c => c.textContent), ['w1', 'w2']);
// More than 50 (the default cap): 50 shown and "... n more".
const many = Array.from({length: 53}, (_, i) => 'w' + i);
D.report(box, [], many);
const items = box.children[0].children.map(c => c.textContent);
assert.strictEqual(items.length, 51);
assert.strictEqual(items[49], 'w49');
assert.strictEqual(items[50], '... 3 more');
// Own cap.
D.report(box, [], many, 2);
assert.deepStrictEqual(box.children[0].children.map(c => c.textContent), ['w0', 'w1', '... 51 more']);
console.log('ok');
"#);
}

#[test]
fn send_resolves_the_status_and_body_whatever_the_status() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {status: 200, text: '{"success":true,"n":3}'};
  let a = await F.send('/v1/x');
  assert.deepStrictEqual(JSON.parse(JSON.stringify(a)), {status: 200, ok: true, statusText: '', body: {success: true, n: 3}});
  // A refusal resolves with its JSON: the caller branches on the status.
  answer = {status: 409, text: '{"success":false,"message":"busy"}', statusText: 'Conflict'};
  a = await F.send('/v1/x', {method: 'POST', body: 'a=1'});
  assert.strictEqual(a.status, 409);
  assert.strictEqual(a.ok, false);
  assert.strictEqual(a.statusText, 'Conflict');
  assert.strictEqual(a.body.message, 'busy');
  // A proxy's HTML 502 keeps its status; the body is null, never the parser's error.
  answer = {status: 502, text: '<html>Bad Gateway</html>'};
  a = await F.send('/v1/x');
  assert.strictEqual(a.status, 502);
  assert.strictEqual(a.body, null);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn send_passes_the_request_through_with_json_accepted() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {status: 200, text: '{}'};
  const body = {form: true}, signal = {aborted: false};
  await F.send('/v1/a', {method: 'POST', body, signal, cache: 'no-store', headers: {'x-prism-no-collect': '1'}});
  let s = sent[0];
  assert.strictEqual(s.url, '/v1/a');
  assert.strictEqual(s.init.method, 'POST');
  assert.strictEqual(s.init.body, body, 'the body is sent as given (FormData, URLSearchParams, a string)');
  assert.strictEqual(s.init.signal, signal);
  assert.strictEqual(s.init.cache, 'no-store');
  assert.deepStrictEqual(JSON.parse(JSON.stringify(s.init.headers)), {'x-prism-no-collect': '1', Accept: 'application/json'});
  // A caller's own Accept (any case) is the only one.
  await F.send('/v1/b', {headers: {accept: 'text/html'}});
  assert.deepStrictEqual(JSON.parse(JSON.stringify(sent[1].init.headers)), {accept: 'text/html'});
  // No options: a GET with Accept only.
  await F.send('/v1/c');
  assert.deepStrictEqual(JSON.parse(JSON.stringify(sent[2].init)), {headers: {Accept: 'application/json'}});
  // Every HeadersInit: a Headers and a list of pairs keep their names and gain Accept unless they
  // name one.
  await F.send('/v1/d', {headers: new Headers({'Content-Type': 'text/plain'})});
  assert.ok(sent[3].init.headers instanceof Headers);
  assert.deepStrictEqual([...sent[3].init.headers], [['accept', 'application/json'], ['content-type', 'text/plain']]);
  await F.send('/v1/e', {headers: [['X-A', '1'], ['ACCEPT', 'text/html']]});
  assert.deepStrictEqual([...sent[4].init.headers], [['accept', 'text/html'], ['x-a', '1']]);
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

#[test]
fn send_rejects_only_without_an_answer() {
    if !have_node() {
        return;
    }
    run(r#"
(async () => {
  answer = {reject: 'Failed to fetch'};
  let e = await failure(F.send('/v1/x'));
  assert.strictEqual(e.message, 'Failed to fetch');
  // An abort before the headers and one while the body is read both reject as aborts.
  answer = {abort: true};
  e = await failure(F.send('/v1/x'));
  assert.strictEqual(e.name, 'AbortError');
  answer = {status: 200, abortBody: true};
  e = await failure(F.send('/v1/x'));
  assert.strictEqual(e.name, 'AbortError');
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"#);
}

/// `PrismDom.say` gives every status line the classes its page's own helper gave it: the slot's
/// classes (as the template ships them) and the tone's.
#[test]
fn say_keeps_the_slots_classes_and_swaps_the_tone() {
    if !have_node() {
        return;
    }
    run(r#"
const cases = [
  // [the slot's classes, tone, the classes the page's own copy set]
  ['form-msg', '', 'form-msg'], ['form-msg', 'muted', 'form-msg muted'], ['form-msg', 'ok', 'form-msg ok-text'],
  ['form-msg', 'error', 'form-msg error-text'], ['form-msg', 'alert', 'form-msg error'],
  ['action-msg', 'muted', 'action-msg muted'], ['action-msg', 'ok', 'action-msg ok-text'], ['action-msg', 'error', 'action-msg error-text'],
  ['cp-msg form-msg', '', 'cp-msg form-msg'], ['cp-msg form-msg', 'error', 'cp-msg form-msg error-text'],
  ['mp-msg form-msg', 'error', 'mp-msg form-msg error-text'],
  ['bn-msg small', '', 'bn-msg small'], ['bn-msg small', 'ok', 'bn-msg small notice'], ['bn-msg small', 'error', 'bn-msg small bn-error'],
  ['bn-msg', undefined, 'bn-msg'], ['bn-msg', 'ok', 'bn-msg notice'], ['bn-msg', 'error', 'bn-msg bn-error'],
  ['muted', 'muted', 'muted'], ['muted', 'error', 'error-text'],
];
const tones = ['', 'muted', 'ok', 'error', 'alert'];
for (const [base, tone, want] of cases) {
  // From the template's state and after every other tone: the result is the same.
  for (const before of tones) {
    const m = D.el('p', base);
    if (before) D.say(m, before, 'x');
    D.say(m, tone, 'text');
    assert.strictEqual(m.className, want, JSON.stringify([base, before, tone]));
    assert.strictEqual(m.textContent, 'text');
  }
}
const m = D.el('p', 'form-msg', 'old');
D.say(m, 'error');
assert.strictEqual(m.textContent, '', 'no text clears the line');
D.say(m, 'ok', null);
assert.strictEqual(m.textContent, '');
console.log('ok');
"#);
}

/// The formats against the copies they replaced (config.js's Storage sizes, the Train tab's
/// durations, train-refine.js's numbers and plurals, bench-core.js's capitals).
#[test]
fn the_formats_match_the_page_copies_they_replaced() {
    if !have_node() {
        return;
    }
    run(r#"
const old = {
  bytes(b) {
    if (b >= 1e9) return (b / 1e9).toFixed(1) + ' GB';
    if (b >= 1e7) return Math.round(b / 1e6) + ' MB';
    if (b >= 1e6) return (b / 1e6).toFixed(1) + ' MB';
    if (b >= 1e3) return Math.round(b / 1e3) + ' kB';
    return b + ' B';
  },
  gb(mb) { return (mb / 1024).toFixed(1) + ' GB'; },
  duration(s) {
    const has = (v) => v !== null && v !== undefined && !(typeof v === 'number' && isNaN(v));
    if (!has(s) || s < 0) return '-';
    s = Math.round(s);
    if (s < 90) return s + ' s';
    const m = Math.round(s / 60);
    if (m < 90) return m + ' min';
    return (m / 60).toFixed(1) + ' h';
  },
  num(x) { const v = x == null ? NaN : Number(x); return isFinite(v) ? String(Number(v.toFixed(2))) : '?'; },
  num4(t) { return String(Number(Number(t).toFixed(4))); },
  plural(n, one, many) { return n + ' ' + (n === 1 ? one : many); },
  plural2(n, w) { return n + ' ' + w + (n === 1 ? '' : 's'); },
  cap(t) { t = String(t || ''); return t.charAt(0).toUpperCase() + t.slice(1); },
};
for (const b of [0, 1, 999, 1000, 1499, 1500, 999999, 1e6, 1234567, 9999999, 1e7, 45300000, 135800000, 999999999, 1e9, 1.25e9, 7.9e12]) {
  assert.strictEqual(M.bytes(b), old.bytes(b), String(b));
}
assert.strictEqual(M.bytes(1234567), '1.2 MB');
assert.strictEqual(M.bytes(45300000), '45 MB');
for (const mb of [0, 512, 8192, 11264, 24576]) assert.strictEqual(M.gib(mb), old.gb(mb), String(mb));
assert.strictEqual(M.gib(8192), '8.0 GB');
for (const s of [null, undefined, NaN, -1, -0.4, 0, 0.4, 0.5, 1, 42, 89.4, 89.6, 90, 600, 5369, 5370, 5399, 5400, 9000, 86400]) {
  assert.strictEqual(M.duration(s), old.duration(s), String(s));
}
for (const x of [null, undefined, NaN, 'x', 0, 0.3, 0.30000001192092896, 0.155, 7.300000190734863, 12, -1.005, '2.50']) {
  assert.strictEqual(M.num(x), old.num(x), String(x));
}
for (const t of [0.9, 5, 2.5, 0.123456, 1e-5, 100]) assert.strictEqual(M.num(t, 4), old.num4(t), String(t));
for (const n of [0, 1, 2, 12]) {
  assert.strictEqual(M.plural(n, 'frame', 'frames'), old.plural(n, 'frame', 'frames'));
  assert.strictEqual(M.plural(n, 'box', 'boxes'), old.plural(n, 'box', 'boxes'));
  assert.strictEqual(M.plural(n, 'camera'), old.plural2(n, 'camera'));
}
for (const t of ['', null, undefined, 'a', 'labels changed', 'Ok', 3]) assert.strictEqual(M.cap(t), old.cap(t), String(t));
console.log('ok');
"#);
}

/// One byte rule: `PrismFmt.bytes` and the Rust twin `text::bytes` (Collect, Storage rows,
/// downloads, logs) write the same text for the same count, ties (half up) and unit edges included.
#[test]
fn the_byte_format_is_the_same_in_rust_and_on_the_page() {
    if !have_node() {
        return;
    }
    let counts: [u64; 30] = [
        0,
        1,
        52,
        999,
        1_000,
        1_499,
        1_500,
        999_499,
        999_500,
        999_999,
        1_000_000,
        1_049_999,
        1_050_000,
        1_234_567,
        9_949_999,
        9_950_000,
        9_999_999,
        10_000_000,
        10_499_999,
        10_500_000,
        45_300_000,
        406_738_534,
        408_000_000,
        999_499_999,
        999_999_999,
        1_000_000_000,
        1_250_000_000,
        1_249_999_999,
        5_368_709_120,
        7_900_000_000_000,
    ];
    let cases: Vec<String> = counts
        .iter()
        .map(|&n| format!("[{n}, {:?}]", blue_onyx_prism::text::bytes(n)))
        .collect();
    run(&format!(
        r#"
const cases = [{}];
for (const [n, rust] of cases) assert.strictEqual(M.bytes(n), rust, String(n));
console.log('ok');
"#,
        cases.join(", ")
    ));
}

/// `PrismDom.copy` and the `data-copy` buttons: the clipboard first, the old copy command where
/// the browser refuses it, and where that fails too the text is selected and the line says which key
/// copies it. The focus goes back to where it was.
#[test]
fn copy_says_what_it_did_and_never_claims_more() {
    if !have_node() {
        return;
    }
    run(r##"
const doc = ctx.document, log = [];
const button = {dataset: {copy: 'cmd'}, hidden: true, handlers: {}, focus() { log.push('focus'); },
  addEventListener(t, f) { this.handlers[t] = f; }, nextElementSibling: null};
const slot = {textContent: '', getAttribute: (n) => n === 'role' ? 'status' : null};
button.nextElementSibling = slot;
const code = {textContent: ' docker exec x '};
doc.activeElement = button;
doc.body = {appendChild() { log.push('added'); }};
doc.createElement = () => ({setAttribute() {}, select() { log.push('select ' + this.value); }, remove() { log.push('removed'); }});
doc.getElementById = (id) => id === 'cmd' ? code : null;
doc.querySelectorAll = (q) => { assert.strictEqual(q, 'button[data-copy]'); return [button]; };
doc.createRange = () => ({selectNodeContents(n) { log.push(n === code ? 'range' : 'other'); }});
ctx.getSelection = () => ({removeAllRanges() {}, addRange() { log.push('selected'); }});
const later = () => new Promise((r) => setTimeout(r, 5));
(async () => {
  D.copyButtons();
  assert.strictEqual(button.hidden, false, 'shown only once it works');
  // The clipboard.
  ctx.navigator = {clipboard: {writeText: (t) => { log.push('clip ' + t); return Promise.resolve(); }}};
  button.handlers.click(); await later();
  assert.deepStrictEqual(log, ['clip docker exec x']);
  assert.strictEqual(slot.textContent, 'Copied');
  // Refused, or not there (plain HTTP): the old command.
  for (const nav of [{clipboard: {writeText: () => Promise.reject(new Error('no'))}}, {}]) {
    log.length = 0; slot.textContent = '';
    ctx.navigator = nav;
    doc.execCommand = (c) => c === 'copy';
    button.handlers.click(); await later();
    assert.deepStrictEqual(log, ['added', 'select docker exec x', 'removed', 'focus']);
    assert.strictEqual(slot.textContent, 'Copied');
  }
  // Neither: selected for the keyboard. A thrown error is the same as false.
  for (const exec of [() => false, () => { throw new Error('no'); }]) {
    log.length = 0; slot.textContent = '';
    doc.execCommand = exec;
    button.handlers.click(); await later();
    assert.deepStrictEqual(log.slice(-2), ['range', 'selected']);
    assert.ok(/press Ctrl\+C/.test(slot.textContent), slot.textContent);
  }
  // Nothing to select: it does not claim to have copied.
  let said = '';
  D.copy('lines', (t) => { said = t; }); await later();
  assert.ok(/not/.test(said) && !/Copied/.test(said), said);
  D.copy('lines', (t) => { said = t; }, null, 'Copied 3 lines'); doc.execCommand = () => true; await later();
  D.copy('lines', (t) => { said = t; }, null, 'Copied 3 lines'); await later();
  assert.strictEqual(said, 'Copied 3 lines');
  console.log('ok');
})().catch((e) => { console.error(e); process.exit(1); });
"##);
}
