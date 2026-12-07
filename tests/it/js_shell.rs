//! The page shell's pure part (`assets/shell.js`, `PrismShell`) in `node`: which rail badges a
//! `GET /v1/train/summary` answer shows (Review: frames to review once counted; Refine: dataset
//! check suggestions to answer; Jobs: a job running or paused), with the short text a badge shows
//! and the exact count it says to a screen reader.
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
assert.deepStrictEqual(plain(S.badges({counted: true, frames_to_review: 0, open_relabel_add: null, job: null})), none);
// Still counting: no Review badge (a 0 or a stale number would mislead), the others still show.
assert.deepStrictEqual(plain(S.badges({counted: false, frames_to_review: 0, open_relabel_add: [0, 2],
  job: {what: 'Import', tab: 'import', paused: true}})), {
  review: null,
  refine: {text: '2', label: '2 suggestions to answer'},
  jobs: {text: 'paused', label: 'Import is paused'},
});
assert.deepStrictEqual(plain(S.badges({counted: true, frames_to_review: 1, open_relabel_add: [1, 0],
  job: {what: 'Training', tab: 'train', paused: false}})), {
  review: {text: '1', label: '1 frame to review'},
  refine: {text: '1', label: '1 suggestion to answer'},
  jobs: {text: 'running', label: 'Training is running'},
});
assert.deepStrictEqual(plain(S.badges({counted: true, frames_to_review: 16420, open_relabel_add: [0, 0]})), {
  review: {text: '16k', label: '16420 frames to review'}, refine: null, jobs: null,
});
assert.strictEqual(S.show, undefined, 'nothing that needs a page');
console.log('ok');
"#;

#[test]
fn the_rail_badges_show_what_waits_and_say_the_exact_count() {
    if !have_node() {
        return;
    }
    run_node_ok(DRIVER, &[asset("shell.js").as_os_str()]);
}
