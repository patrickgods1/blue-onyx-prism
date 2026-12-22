//! Home's pure rules (`assets/welcome.js`, `PrismHome`) in `node`:
//!
//! - the dataset counts, "to review" and "reviewed" from a `GET /v1/train/summary` answer, with the
//!   Train area's definitions (the Review list's `frames_queued`, `frames_reviewed`), "…" while the
//!   first count runs and the folder's problem instead of numbers when it cannot be read;
//! - when the page follows the models' state, and what makes it load again.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{asset, have_node, run_node_ok};

/// Loads the pure part of the script as `H`.
const LOAD: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);   // no `document`: the pure part only
const H = vm.runInContext('PrismHome', ctx);
const plain = v => JSON.parse(JSON.stringify(v));
"#;

const COUNTS: &str = r#"
assert.deepStrictEqual(plain(H.counts(null)), {toReview: '…', reviewed: '…'});
assert.deepStrictEqual(plain(H.counts({counted: false, frames_queued: 0, frames_reviewed: 0})), {toReview: '…', reviewed: '…'});
// The Review list's count, never every unreviewed frame (`frames_to_review`).
assert.deepStrictEqual(plain(H.counts({counted: true, frames_queued: 12, frames_to_review: 40, frames_reviewed: 7})),
  {toReview: '12', reviewed: '7'});
assert.deepStrictEqual(plain(H.counts({counted: true, frames_queued: 0, frames_reviewed: 0, folder_problem: 'D:\\dataset is not there'})),
  {problem: 'D:\\dataset is not there'});
console.log('ok');
"#;

#[test]
fn home_counts_use_the_train_area_definitions() {
    if !have_node() {
        return;
    }
    run_node_ok(
        &format!("{LOAD}{COUNTS}"),
        &[asset("welcome.js").as_os_str()],
    );
}

const FOLLOW: &str = r#"
const GPU = 'The GPU ort:cuda:0 stopped answering; running on the CPU';
const row = (state, detail) => ({state, detail: detail || ''});
const model = (stateClass, stateDetail) => ({stateClass, stateDetail: stateDetail === undefined ? null : stateDetail});
// Nothing to wait for: the page asks nothing.
assert.strictEqual(H.followEvery([]), 0);
assert.strictEqual(H.followEvery([row('st-ok'), row('st-fail', 'no such file'), row('st-lazy', 'loads on first request')]), 0);
// A Ready model that left a hung GPU is followed, more slowly than a load.
const slow = H.followEvery([row('st-ok'), row('st-ok', GPU)]), fast = H.followEvery([row('st-ok', GPU), row('st-loading', 'compiling')]);
assert.ok(slow > fast && fast > 0, slow + ' ' + fast);
assert.strictEqual(H.followEvery([row('st-wait')]), fast);
// What a Ready model says appears, changes and goes; the same text is no change.
assert.strictEqual(H.changed(row('st-ok'), model('ok', GPU)), true);
assert.strictEqual(H.changed(row('st-ok', GPU), model('ok', GPU + ' again')), true);
assert.strictEqual(H.changed(row('st-ok', GPU), model('ok')), true);
assert.strictEqual(H.changed(row('st-ok', GPU), model('ok', GPU)), false);
assert.strictEqual(H.changed(row('st-ok'), model('ok')), false);
// A model that is gone (disabled, removed): the page still lists it.
assert.strictEqual(H.changed(row('st-ok', GPU), undefined), true);
const named = (name, r) => Object.assign({}, r, {model: name}), stats = (name, m) => Object.assign({}, m, {name});
const page = [named('a', row('st-ok', GPU)), named('b', row('st-ok'))];
assert.strictEqual(H.anyChanged(page, [stats('b', model('ok')), stats('a', model('ok', GPU))]), false);
assert.strictEqual(H.anyChanged(page, [stats('a', model('ok', GPU))]), true);
assert.strictEqual(H.anyChanged(page, [stats('a', model('ok', GPU)), stats('b', model('fail', 'x'))]), true);
// Another state always; the progress of a load never.
assert.strictEqual(H.changed(row('st-loading', 'compiling'), model('ok')), true);
assert.strictEqual(H.changed(row('st-ok', GPU), model('fail', 'x')), true);
assert.strictEqual(H.changed(row('st-loading', '10 %'), model('loading', '20 %')), false);
console.log('ok');
"#;

#[test]
fn home_follows_a_model_that_left_a_hung_gpu() {
    if !have_node() {
        return;
    }
    run_node_ok(
        &format!("{LOAD}{FOLLOW}"),
        &[asset("welcome.js").as_os_str()],
    );
}
