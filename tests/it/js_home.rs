//! Home's dataset counts (`assets/welcome.js`, `PrismHome`) in `node`: "to review" and
//! "reviewed" from a `GET /v1/train/summary` answer, with the Train area's definitions (the
//! Review list's `frames_queued`, `frames_reviewed`), "…" while the first count runs and the
//! folder's problem instead of numbers when it cannot be read.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).

use crate::js_harness::{asset, have_node, run_node_ok};

const DRIVER: &str = r#"
const assert = require('assert');
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);   // no `document`: the pure part only
const H = vm.runInContext('PrismHome', ctx);
const plain = v => JSON.parse(JSON.stringify(v));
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
    run_node_ok(DRIVER, &[asset("welcome.js").as_os_str()]);
}
