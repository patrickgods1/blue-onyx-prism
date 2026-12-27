//! The Benchmark pages' pure rules, `assets/bench-core.js` (`BenchCore`), run in `node` without a
//! DOM: number formats, the goal catalog and its query (`?goal=f2&budget=500`, what the views and
//! `POST /v1/benchmark/goal` read), the row chips, the Compare columns' stored choice, the run's
//! per-combo states from the run poll, the CPU reference rule of the Run step, the run-time
//! estimate, old `/benchmark#...` addresses, the Images page's "disagrees with", the CSV, the
//! first-load text (twin of `report::first_load_text`), the frame dialog's label size and "latest
//! request wins".
//!
//! Then the pages themselves (bench-shell.js and the step scripts) on a stub DOM with a fake
//! clock and a fake `fetch` (`PAGE`): the run poll's period, out-of-order and aborted answers on
//! Compare, Tune, Images and History, History's delete question, and what a failed load leaves.
//!
//! Needs `node`. Without it these tests say so and pass, unless `BOP_REQUIRE_NODE=1` (CI).
#![allow(clippy::unwrap_used)]

use crate::js_harness::{asset, have_node, run_node_json, run_node_ok};
use serde_json::{Value, json};

/// `expr` evaluated in a context that loaded live.js (no `document`: its pure part, `PrismPoll`),
/// dom.js (`PrismFmt`) and bench-core.js (`BC` = BenchCore), as every page loads them, as JSON.
fn eval(expr: &str) -> Value {
    let driver = r#"
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({});
vm.runInContext(fs.readFileSync(process.argv[2], 'utf8'), ctx);
vm.runInContext(fs.readFileSync(process.argv[3], 'utf8'), ctx);
vm.runInContext(fs.readFileSync(process.argv[4], 'utf8'), ctx);
vm.runInContext('var BC = BenchCore;', ctx);
const out = vm.runInContext('(' + fs.readFileSync(process.argv[5], 'utf8') + ')', ctx);
process.stdout.write(JSON.stringify(out === undefined ? null : out));
"#;
    run_node_json(
        driver,
        &[
            asset("live.js").as_os_str(),
            asset("dom.js").as_os_str(),
            asset("bench-core.js").as_os_str(),
        ],
        &[("expr.js", expr.as_bytes())],
    )
}

#[test]
fn formats() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"[BC.fmt.n2(0.8149), BC.fmt.n2(null), BC.fmt.n1(3.14), BC.fmt.ms(420.4), BC.fmt.ms(1400), BC.fmt.ms(12.34),
            BC.fmt.ms(4.56), BC.fmt.ms(undefined), BC.fmt.pct(0.873), BC.fmt.ci({value: 0.81, low: 0.79, high: 0.84}),
            BC.fmt.ci({value: 0.81, low: null, high: null}), BC.fmt.signed(0.031), BC.fmt.signed(-0.5, 1), BC.fmt.signed(0.0001),
            BC.fmt.duration(42), BC.fmt.duration(600), BC.fmt.duration(9000), BC.fmt.int(1234567)]"#,
    );
    assert_eq!(
        v,
        json!([
            "0.81",
            "-",
            "3.1",
            "420 ms",
            "1.4 s",
            "12 ms",
            "4.6 ms",
            "-",
            "87%",
            "±0.03",
            "",
            "+0.03",
            "−0.5",
            "±0.00",
            "42 s",
            "10 min",
            "2.5 h",
            "1,234,567"
        ])
    );
}

#[test]
fn goals_and_the_tried_goal_query() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"({
          parsed: ["f2", "precision:0.85", "recall_at_fa:2.5", "fpr", "grade", "nope", "precision:x"].map(BC.parseGoal),
          specs: [BC.goalSpec("recall_at_fa", 5), BC.goalSpec("precision", 0.900000001), BC.goalSpec("f1", 3), BC.goalSpec("recall", NaN), BC.goalSpec("x", 1)],
          problems: [BC.targetProblem("precision", 1.2), BC.targetProblem("precision", 0.9), BC.targetProblem("f1", null), BC.targetProblem("recall_at_fa", NaN)],
          kinds: BC.GOALS.map(function (g) { return g.kind + (g.more ? "+" : "") + (g.rankOnly ? "!" : ""); }),
          pairs: BC.goalPairs({optimizeFor: "f2", tuneFor: "f1", classes: ["person", "car"], budget: 500}),
          pairsAll: BC.goalPairs({optimizeFor: "ap50", tuneFor: "f05", classes: [], budget: null}),
          tried: BC.tryParams("?set=cameras&goal=recall_at_fa%3A5&budget=500&scene=day&classes=person%2Ccar&tune_for="),
          none: BC.tryParams(""),
          withTry: BC.withTry("/benchmark/tune?model=a&goal=f1#x", [["goal", "f2"], ["budget", "500"]]),
          withTryBare: BC.withTry("/benchmark/run", [["goal", "f2"]]),
          withNothing: BC.withTry("/benchmark/run", []),
          without: BC.withoutTry("/benchmark/compare?set=cameras&goal=f2&budget=none&scene=day#top"),
          withoutAll: BC.withoutTry("/benchmark/compare?goal=f2")
        })"#,
    );
    assert_eq!(
        v["parsed"],
        json!([
            {"kind": "f2", "target": null},
            {"kind": "precision", "target": 0.85},
            {"kind": "recall_at_fa", "target": 2.5},
            {"kind": "fpr", "target": 0.05},
            {"kind": "grade", "target": null},
            null,
            {"kind": "precision", "target": 0.9}
        ])
    );
    assert_eq!(
        v["specs"],
        json!(["recall_at_fa:5", "precision:0.9", "f1", "recall:0.9", null])
    );
    assert_eq!(v["problems"][1], Value::Null);
    assert_eq!(v["problems"][2], Value::Null);
    assert!(v["problems"][0].as_str().unwrap().contains("0.01 to 0.99"));
    assert!(
        v["problems"][3]
            .as_str()
            .unwrap()
            .contains("enter a number")
    );
    // Every goal the server knows, the rank-only ones under More.
    assert_eq!(
        v["kinds"],
        json!([
            "f1",
            "f2",
            "f05",
            "recall_at_fa",
            "precision",
            "recall",
            "youden+",
            "fpr+",
            "ap50+!",
            "ap50_95+!",
            "roc_auc+!",
            "grade+!"
        ])
    );
    for k in v["kinds"].as_array().unwrap() {
        let k = k.as_str().unwrap().trim_end_matches(['+', '!']);
        let spec = match k {
            "recall_at_fa" => "recall_at_fa:5".to_string(),
            "precision" | "recall" => format!("{k}:0.9"),
            "fpr" => "fpr:0.05".to_string(),
            _ => k.to_string(),
        };
        assert!(
            spec.parse::<blue_onyx_prism::benchmark::eval::Optimize>()
                .is_ok(),
            "{spec}: the server parses what the dialog sends"
        );
    }
    assert_eq!(
        v["pairs"],
        json!([
            ["goal", "f2"],
            ["tune_for", "f1"],
            ["classes", "person,car"],
            ["budget", "500"]
        ])
    );
    assert_eq!(
        v["pairsAll"],
        json!([
            ["goal", "ap50"],
            ["tune_for", "f05"],
            ["classes", "all"],
            ["budget", "none"]
        ])
    );
    assert_eq!(
        v["tried"],
        json!([
            ["goal", "recall_at_fa:5"],
            ["budget", "500"],
            ["classes", "person,car"]
        ])
    );
    assert_eq!(v["none"], json!([]));
    assert_eq!(v["withTry"], "/benchmark/tune?model=a&goal=f2&budget=500#x");
    assert_eq!(v["withTryBare"], "/benchmark/run?goal=f2");
    assert_eq!(v["withNothing"], "/benchmark/run");
    assert_eq!(v["without"], "/benchmark/compare?set=cameras&scene=day#top");
    assert_eq!(v["withoutAll"], "/benchmark/compare");
}

#[test]
fn row_chips_columns_and_texts() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"({
          chips: BC.rowChips({isDefault: true, flags: {trainedHere: true, trainedOnShare: 0.25, tooSlow: true, unmet: true, served: true, staleRules: true, lowConfidence: "only 3 camera days", relative: true, flat: true}}).map(function (c) { return [c.cls, c.text]; }),
          tip: BC.rowChips({flags: {trainedHere: true, trainedOnShare: 0.25}})[0].tip,
          lowTip: BC.rowChips({flags: {lowConfidence: "only 3 camera days"}})[0].tip,
          slowTip: BC.rowChips({flags: {tooSlow: true, tooSlowWhy: "refused 12 of 96 burst requests (over 5%)"}})[0].tip,
          none: BC.rowChips({flags: {}}),
          cols: [BC.columnsOf('["p99","f1","bogus"]'), BC.columnsOf("not json"), BC.columnsOf(["burst", "cpu"]), BC.columnsOf(null)],
          values: ["f1", "ap50_95", "roc_auc", "p50", "p99", "burst", "first_load", "cpu"].map(function (k) {
            return BC.columnValue({f1: 0.7, ap5095: 0.41, rocAuc: 0.93, agreement: "match", speed: {p50Ms: 150, p99Ms: 1260, firstLoad: {compileMs: 2100, warmupMs: 500, cache: "hit"}}}, k);
          }),
          agreements: ["minor", "not_checked", null, "some_new_verdict"].map(BC.agreementText),
          loads: [[2100, "hit"], [24400, "miss"], [800, ""], [3000, "disabled"], [3000, "unknown"], [-5, "hit"]].map(function (a) { return BC.loadText(a[0], a[1]); }),
          firstLoad: [BC.firstLoadText(null), BC.firstLoadText({compileMs: 0, warmupMs: 0, cache: ""}), BC.firstLoadText({compileMs: 900, warmupMs: 100, cache: "miss"})]
        })"#,
    );
    // Why a row is too slow is the server's text (`Flags::too_slow_why`).
    assert_eq!(
        v["slowTip"],
        "Too slow: refused 12 of 96 burst requests (over 5%)."
    );
    assert_eq!(
        v["chips"],
        json!([
            ["tag", "default"],
            ["chip warn", "trained here"],
            ["chip bad", "too slow"],
            ["chip bad", "target not met"],
            ["chip same", "served"],
            ["chip warn", "stale rules"],
            ["chip warn", "low confidence"],
            ["chip same", "relative"],
            ["chip same", "flat curve"]
        ])
    );
    assert!(v["tip"].as_str().unwrap().contains("25% of these frames"));
    assert_eq!(v["lowTip"], "only 3 camera days");
    assert_eq!(v["none"], json!([]));
    assert_eq!(
        v["cols"],
        json!([["f1", "p99"], [], ["burst", "cpu"], []]),
        "known keys, in the table's order"
    );
    assert_eq!(
        v["values"],
        json!([
            "0.70",
            "0.41",
            "0.93",
            "150 ms",
            "1.3 s",
            "not run",
            "2.1 s, cached",
            "agrees with CPU"
        ])
    );
    assert_eq!(
        v["agreements"],
        json!([
            "minor differences",
            "not checked against CPU",
            "not checked against CPU",
            "some new verdict"
        ])
    );
    // Twin of the report's text.
    let loads = v["loads"].as_array().unwrap();
    for (i, (ms, cache)) in [
        (2100.0, "hit"),
        (24400.0, "miss"),
        (800.0, ""),
        (3000.0, "disabled"),
        (3000.0, "unknown"),
        (-5.0, "hit"),
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            loads[i],
            blue_onyx_prism::benchmark::report::first_load_text(*ms, cache),
            "{ms} {cache}"
        );
    }
    assert_eq!(v["firstLoad"], json!(["-", "-", "0.9 s, compiled"]));
}

#[test]
fn the_runs_combos_from_the_poll() {
    if !have_node() {
        return;
    }
    let run = json!({
        "running": true, "state": "running",
        "request": {"models": ["A", "b"], "devices": ["openvino:cpu", "openvino:gpu"]},
        "progress": {"stage": "benchmark", "model": "b", "device": "openvino:cpu", "phase": "timing", "done": 812, "total": 1420},
        "models": [{"model": "a", "devices": [
            {"device": "openvino:cpu", "run": {}},
            {"device": "openvino:gpu.0", "error": "compile failed"}
        ]}]
    });
    let v = eval(&format!(
        "BC.comboStates({run}).map(function (c) {{ return [c.model, c.device, c.state, c.text, c.now]; }})"
    ));
    assert_eq!(
        v,
        json!([
            ["a", "openvino:cpu", "done", "done", false],
            [
                "a",
                "openvino:gpu",
                "failed",
                "failed: compile failed",
                false
            ],
            [
                "b",
                "openvino:cpu",
                "timing",
                "scoring 812 of 1,420 images",
                true
            ],
            ["b", "openvino:gpu", "queued", "queued", false]
        ])
    );
    // Each model on its own device (no devices asked), compiling; a cancelled run's rest.
    let own = json!({
        "running": true, "request": {"models": ["m"], "devices": []},
        "progress": {"stage": "benchmark", "model": "m", "device": "ort:coreml", "phase": "loading", "done": 0, "total": 0},
        "models": []
    });
    let cancelled = json!({
        "running": false, "state": "cancelled", "request": {"models": ["m", "n"], "devices": ["ort:cpu"]},
        "progress": null, "models": [{"model": "m", "devices": [{"device": "ort:cpu", "run": {}}]}]
    });
    let v = eval(&format!(
        "[BC.comboStates({own}), BC.comboStates({cancelled}), BC.comboStates(null), BC.comboStates({{}})].map(function (l) {{ return l.map(function (c) {{ return [c.model, c.device, c.state, c.text]; }}); }})"
    ));
    assert_eq!(
        v,
        json!([
            [["m", "ort:coreml", "loading", "compiling"]],
            [
                ["m", "ort:cpu", "done", "done"],
                ["n", "ort:cpu", "skipped", "not run (cancelled)"]
            ],
            [],
            []
        ])
    );
}

#[test]
fn the_cpu_reference_and_the_estimate() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var d = function (spec, checked, cpu, runnable) { return {spec: spec, checked: checked, cpu: cpu, runnable: runnable !== false}; };
          return {
            two: BC.cpuReference([d("openvino:gpu", true, false), d("ort:coreml", true, false), d("ort:cpu", false, true), d("openvino:cpu", false, true)], null),
            dismissed: BC.cpuReference([d("openvino:gpu", true, false), d("ort:coreml", true, false), d("openvino:cpu", false, true)], "openvino:cpu"),
            ortOnly: BC.cpuReference([d("ort:coreml", true, false), d("ort:directml", true, false), d("ort:cpu", false, true)], null),
            hasCpu: BC.cpuReference([d("openvino:gpu", true, false), d("openvino:cpu", true, true)], null),
            one: BC.cpuReference([d("openvino:gpu", true, false), d("openvino:cpu", false, true)], null),
            notRunnable: BC.cpuReference([d("a", true, false), d("b", true, false), d("openvino:cpu", false, true, false)], null),
            est: BC.estimate({models: ["m", "n"], devices: ["openvino:gpu", "openvino:cpu"], timing: {m: {"openvino:gpu.0": 100, "openvino:cpu": 400}, n: {}}, images: 50, repeat: 2, warmup: 3}),
            noTime: BC.estimate({models: ["m"], devices: ["ort:cpu"], timing: {m: {}}, images: 10, repeat: 1, warmup: 0}),
            noImages: BC.estimate({models: ["m"], devices: ["openvino:cpu"], timing: {m: {"openvino:cpu": 100}}, images: 0, repeat: 1, warmup: 0})
          };
        })()"#,
    );
    assert_eq!(v["two"], "openvino:cpu", "OpenVINO's CPU first");
    assert_eq!(
        v["dismissed"],
        Value::Null,
        "unticked by the user: never again"
    );
    assert_eq!(v["ortOnly"], "ort:cpu");
    assert_eq!(v["hasCpu"], Value::Null);
    assert_eq!(v["one"], Value::Null, "one device needs no reference");
    assert_eq!(v["notRunnable"], Value::Null);
    // m: gpu 2 s warm-up (3 x 0.1 s, at least 2) + 2 x 50 x 0.1 = 12 s; cpu min(20, 3 x 0.4 = 1.2
    // -> 2) + 2 x 50 x 0.4 = 42 s; n: unknown.
    assert_eq!(v["est"], json!({"seconds": 54, "known": 2, "pairs": 4}));
    assert_eq!(
        v["noTime"],
        json!({"seconds": null, "known": 0, "pairs": 1})
    );
    assert_eq!(v["noImages"]["seconds"], Value::Null);
}

/// The burst test's time per combo (`burstSeconds`, the twin of `src/benchmark/burst.rs`'s
/// schedule: 3 bursts, the next one K x I + 2 s after the one before and 2 s after its last
/// answer, the worker's load 3 s) and the Run estimate with it.
/// The Run bar names only what is missing before a run can start.
#[test]
fn the_run_bar_names_what_is_missing() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"[BC.pickMissing(0, 14, 1), BC.pickMissing(120, 0, 1), BC.pickMissing(120, 2, 0),
            BC.pickMissing(0, 0, 0), BC.pickMissing(0, 3, 0), BC.pickMissing(120, 2, 1),
            BC.imagesText([1200, 50]), BC.imagesText([0]), BC.imagesText([50, 0, 0])]"#,
    );
    assert_eq!(
        v,
        json!([
            "Tick at least one image set",
            "Tick at least one model",
            "Tick at least one device",
            "Tick at least one image set, one model and one device",
            "Tick at least one image set and one device",
            null,
            "1,250 images",
            "a set whose number of images is not known",
            "50 images and 2 sets whose number of images is not known"
        ])
    );
}

/// The Run bar with a folder of your own ticked or typed, whose number of images the page does not
/// know: Start works, so the bar asks for no image set, and says neither "0 images" nor that the
/// models never ran.
#[test]
fn the_run_bar_counts_a_set_of_unknown_size() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const W = benchPage({path: '/benchmark/run', step: 'run', route: () => ({json: {success: true}})}, []);
  const box = (name, value, data) => { const b = new W.El('input'); b.name = name; b.value = value; b.checked = true; Object.assign(b.dataset, data); return b; };
  const boxes = {model: [box('model', 'm', {timing: '{"ort:cpu": 100}'})], device: [box('device', 'ort:cpu', {cpu: '1'})],
    dataset: [box('dataset', 'dir:/own', {images: '0'}), box('dataset', 'coco', {images: '120'})]};
  const form = W.$('run-form');
  form.querySelectorAll = sel => boxes[(/name=(\w+)/.exec(sel) || [])[1]] || [];
  W.load('bench-run.js');
  const bar = () => { form.dispatch('input'); return W.$('est').textContent + ' | ' + W.$('est-detail').textContent; };
  const [own, coco] = boxes.dataset;
  assert.strictEqual(bar(), 'About 12 s | for 1 model × 1 device × 120 images and a set whose number of images is not known. Downloads, the images not counted and the reference model add to it.');
  coco.checked = false;
  assert.strictEqual(bar(), 'Time unknown | for 1 model × 1 device × a set whose number of images is not known');
  own.checked = false;
  assert.strictEqual(bar(), 'Tick at least one image set | ');
  W.$('add-folder').value = '/typed';
  assert.strictEqual(bar(), 'Time unknown | for 1 model × 1 device × a set whose number of images is not known');
  W.$('o-max').value = '50';
  assert.strictEqual(bar(), 'About 5 s | for 1 model × 1 device × 50 images. Downloads and the reference model add to it.');
  W.$('add-folder').value = ''; coco.checked = true; W.$('o-max').value = '0'; boxes.model[0].dataset.timing = '{}';
  assert.strictEqual(bar(), 'Time unknown | for 1 model × 1 device × 120 images (no earlier run of these models on these devices)');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Compare without a result of some models: the note on the default model and the list say that no
/// result is here and why (a run may have kept none), never that it "was not run". A phone card
/// names how its figure was validated, and a scene of the Grade goal the AP50 it shows. The Images
/// page opens the false alerts for the old `?kind=fp`.
#[test]
fn compare_says_what_its_figures_are() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const row = (model, position, folds, partlyInSample) => ({model, device: 'ort:cpu', block: 'ok', rank: position, position, metric: {value: 0.8, low: null, high: null}, speed: {p95Ms: 40}, flags: {}, folds, partlyInSample,
    scenes: [{scene: 'day', frames: 60, objects: 80, metric: 0.71, fa100: 1}]});
  const view = {goal: {metric: 'F1', optimizeFor: 'f1', summary: 'F1'}, headline: 'v', notes: [],
    missing: [{model: 'Def', device: 'ort:cpu', why: 'its last run kept no predictions to score on these images', blocked: null}, {model: 'gone', device: null, why: 'no saved result yet', blocked: 'its file is missing'}],
    sets: [{id: 'a', title: 'A', frames: 10}], set: {id: 'a', scenes: []}, rows: [row('v', 1, 5, false), row('p', 2, 5, true), row('i', 3, 0, false)]};
  let tab = null;
  const tabs = (sel, w) => { if (sel !== '#c-tabs [role=tab]') return []; if (!tab) { tab = new w.El('button'); tab.dataset.bt = 'scenes'; } return [tab]; };
  const W = benchPage({path: '/benchmark/compare', step: 'compare', qsa: tabs, route: () => ({json: {success: true, compare: view}})}, ['bench-compare.js']);
  await flush();
  W.config({models: [{name: 'def', key: 'def', enabled: true, default: true}, {name: 'v', key: 'v', enabled: true}]});
  assert.strictEqual(W.$('c-default').textContent, 'def (default) has no result on these images (its last run kept no predictions to score on these images): Run it');
  const list = W.$('c-missing');
  assert.strictEqual(list.all().filter(e => e.tagName === 'SUMMARY')[0].textContent, 'No result on these images (2)');
  assert.ok(list.textContent.indexOf('no saved result yet; its file is missing') >= 0, list.textContent);
  const labels = () => W.$('c-table').all().filter(e => e.tagName === 'TD').map(e => e.getAttribute('data-label') || '').filter(l => /^F1|^Grade/.test(l));
  same(labels(), ['F1 (cross-validated)', 'F1 (partly in-sample)', 'F1 (in-sample)']);
  const heads = () => W.$('c-breakdown').all().filter(e => e.tagName === 'TH').map(e => e.textContent);
  tab.click();
  assert.strictEqual(heads()[1], 'Day F1');
  view.goal = {metric: 'Grade', optimizeFor: 'grade', rankOnly: true, summary: 'Grade'};
  W.$('c-scene').choose('day'); await flush();
  same(heads(), ['Model · device', 'Day AP50', 'Day FA/100', 'Night AP50', 'Night FA/100', 'IR AP50', 'IR FA/100']);
  same(W.$('c-breakdown').all().filter(e => /AP50$/.test(e.getAttribute('data-label') || '')).slice(0, 3).map(e => e.textContent), ['0.71', '-', '-']);

  const I = benchPage({path: '/benchmark/images', search: '?kind=fp', step: 'images', route: () => ({hold: true})}, ['bench-frames.js', 'bench-images.js']);
  await flush();
  assert.strictEqual(I.$('i-kind').value, 'fa');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

#[test]
fn the_burst_test_estimate() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var b = {cameras: 8, images: 4, interval_ms: 500};
          return {
            fast: BC.burstSeconds(b, 100),
            unknown: BC.burstSeconds(b, null),
            off: BC.burstSeconds(null, 100),
            one: BC.burstSeconds({cameras: 1, images: 1, interval_ms: 50}, 20),
            est: BC.estimate({models: ["m", "n"], devices: ["openvino:gpu", "openvino:cpu"], timing: {m: {"openvino:gpu.0": 100, "openvino:cpu": 400}, n: {}}, images: 50, repeat: 2, warmup: 3, burst: b}),
            noBurst: BC.estimate({models: ["m"], devices: ["openvino:cpu"], timing: {m: {"openvino:cpu": 400}}, images: 50, repeat: 2, warmup: 3})
          };
        })()"#,
    );
    let f = |k: &str| v[k].as_f64().unwrap();
    // 100 ms: a burst lasts max(1.5 s of sends + 0.1, 32 x 0.1 s queued) = 3.2 s; the next starts
    // max(4 s, 3.2 + 2 s) later: 3 + 5.2 + 5.2 + 3.2.
    assert!((f("fast") - 16.6).abs() < 1e-9, "{v}");
    // Unknown speed: the sends alone, 3 + 4 + 4 + 1.5.
    assert!((f("unknown") - 12.5).abs() < 1e-9, "{v}");
    assert_eq!(f("off"), 0.0);
    // One request of 20 ms: a burst lasts 0.02 s, the next starts max(0.05 + 2, 0.02 + 2) s
    // later: 3 + 2.05 + 2.05 + 0.02.
    assert!((f("one") - 7.12).abs() < 1e-9, "{v}");
    // The run estimate: m on the GPU 12 s + 16.6 s, on the CPU 42 s + (3 + 14.8 + 14.8 +
    // 12.8) s; n unknown.
    let est = &v["est"];
    assert!(
        (est["seconds"].as_f64().unwrap() - (12.0 + 16.6 + 42.0 + 45.4)).abs() < 1e-9,
        "{est}"
    );
    assert!(
        (est["burst"].as_f64().unwrap() - (16.6 + 45.4)).abs() < 1e-9,
        "{est}"
    );
    assert_eq!(
        (est["known"].clone(), est["pairs"].clone()),
        (json!(2), json!(4))
    );
    assert_eq!(
        v["noBurst"]["burst"],
        Value::Null,
        "no burst asked: no share"
    );
    assert_eq!(v["noBurst"]["seconds"], json!(42));
}

/// A Compare row's burst texts (`burstFacts`) and its columns; the run poll's burst phase.
#[test]
fn the_burst_texts_and_the_burst_phase() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var b = {cameras: 8, images: 4, intervalMs: 500, bursts: 3, requests: 96, answered: 94, p50Ms: 120, p95Ms: 480, p99Ms: 610,
            lastAnswerP50Ms: 900, lastAnswerP95Ms: 1600, refused: 2, refusedBy: "queue_full 2", maxQueueDepth: 12, queueCapacity: 15, inflight: 2, notes: []};
          var row = {speed: {burstP95Ms: 480, burst: b}}, none = {speed: {}}, failed = {speed: {burstP95Ms: null, burst: {cameras: 8, images: 4, intervalMs: 500, error: "its worker did not load", notes: []}}};
          var run = {running: true, request: {models: ["m"], devices: ["openvino:cpu"]}, models: [],
            progress: {stage: "benchmark", model: "m", device: "openvino:cpu", phase: "burst", done: 40, total: 96}};
          return {
            facts: BC.burstFacts(b), silent: BC.burstFacts(Object.assign({}, b, {answered: 0, p50Ms: null, p95Ms: null, p99Ms: null, lastAnswerP50Ms: null, lastAnswerP95Ms: null, refused: 96, refusedBy: "queue_full 96"})), failed: BC.burstFacts(failed.speed.burst), none: BC.burstFacts(undefined),
            cols: [BC.columnValue(row, "burst"), BC.columnValue(row, "last_answer"), BC.columnValue(none, "burst"), BC.columnValue(none, "last_answer"), BC.columnValue(failed, "burst")],
            hasCol: BC.COLUMNS.some(function (c) { return c.key === "last_answer"; }),
            combo: BC.comboStates(run).map(function (c) { return [c.state, c.text]; })
          };
        })()"#,
    );
    assert_eq!(
        v["facts"],
        json!({
            "load": "8 cameras × 4 images, 500 ms apart",
            "short": "8 × 4 × 500 ms",
            "error": null,
            "latency": "120 ms · 480 ms · 610 ms",
            "lastAnswer": "900 ms · 1.6 s",
            "refused": "2 of 96 (queue_full 2)",
            "queue": "up to 12 waiting (queue 15, 2 in flight)"
        })
    );
    assert_eq!(v["silent"]["latency"], "no answer");
    assert_eq!(v["silent"]["lastAnswer"], "-");
    assert_eq!(v["silent"]["refused"], "96 of 96 (queue_full 96)");
    assert_eq!(v["failed"]["error"], "its worker did not load");
    assert_eq!(v["failed"]["latency"], "-");
    assert_eq!(v["none"], Value::Null);
    assert_eq!(
        v["cols"],
        json!(["480 ms", "1.6 s", "not run", "not run", "not measured"])
    );
    assert_eq!(v["hasCol"], true);
    assert_eq!(
        v["combo"],
        json!([["burst", "burst test: 40 of 96 answered"]])
    );
}

/// The p95 a row is judged on (twin of `Speed::judged_p95_ms`): the burst's once burst requests
/// were sent, none when nobody was answered (never the idle time), else the one-at-a-time one.
#[test]
fn the_judged_p95() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"[
          {speed: {p95Ms: 40}},
          {speed: {p95Ms: 40, burstP95Ms: 480, burst: {requests: 96, answered: 96}}},
          {speed: {p95Ms: 40, burstP95Ms: null, burst: {requests: 96, answered: 0}}},
          {speed: {p95Ms: 40, burstP95Ms: null, burst: {requests: 0, error: "its worker did not load"}}},
          {speed: {}},
          {}
        ].map(function (r) { return [BC.burstTested(r), BC.speedOf(r), BC.p95Text(r), BC.columnValue(r, "burst")]; })"#,
    );
    assert_eq!(
        v,
        json!([
            [false, 40, "40 ms", "not run"],
            [true, 480, "480 ms", "480 ms"],
            [true, null, "no answer", "no answer"],
            [false, 40, "40 ms", "not measured"],
            [false, null, "-", "not run"],
            [false, null, "-", "not run"]
        ])
    );
}

/// The Compare page with a burst nobody answered: its p95 cell says "no answer" and sorts as
/// empty, its idle p95 is on neither the table nor the scatter, and the Speed tab says the same.
#[test]
fn compare_never_shows_the_idle_time_of_a_burst_nobody_answered() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const burst = (requests, answered) => ({cameras: 8, images: 4, intervalMs: 500, bursts: 3, requests, answered, refused: requests - answered, refusedBy: 'queue_full ' + (requests - answered), maxQueueDepth: 15, queueCapacity: 15, inflight: 2, notes: []});
  const row = (model, position, speed) => ({model, device: 'ort:cpu', block: 'ok', rank: position, position, metric: {value: 0.8, low: null, high: null}, speed, flags: {}});
  const view = {goal: {metric: 'F1', optimizeFor: 'f1', summary: 'F1'}, headline: 'v', notes: [], missing: [],
    sets: [{id: 'a', title: 'A', frames: 10}], set: {id: 'a', scenes: []},
    rows: [row('idle', 1, {p95Ms: 41}), row('refuses', 2, {p95Ms: 42, burstP95Ms: null, burst: burst(96, 0)}), row('broken', 3, {p95Ms: 43, burst: Object.assign(burst(0, 0), {error: 'its worker did not load'})})]};
  let tab = null;
  const tabs = (sel, w) => { if (sel !== '#c-tabs [role=tab]') return []; if (!tab) { tab = new w.El('button'); tab.dataset.bt = 'speed'; } return [tab]; };
  const W = benchPage({path: '/benchmark/compare', step: 'compare', qsa: tabs, route: () => ({json: {success: true, compare: view}})}, []);
  let points = null;
  W.ctx.PrismBench.charts.scatter = pts => { points = pts; return new W.El('svg'); };
  W.load('bench-compare.js');
  await flush();
  const cells = (rows, label) => rows.map(tr => tr.children.filter(td => (td.getAttribute('data-label') || '').indexOf(label) === 0)[0]);
  const trs = W.$('c-table').all().filter(e => e.tagName === 'TR' && e.getAttribute('data-key'));
  same(cells(trs, 'p95').map(c => [c.getAttribute('data-label'), c.textContent, c.getAttribute('data-v')]),
    [['p95', '41 ms', '41'], ['p95', 'no answer (burst)', ''], ['p95', '43 ms', '43']], 'the cell says which time it is');
  assert.ok(/one image at a time; p95 \(burst\) = /.test(W.$('c-foot').textContent), W.$('c-foot').textContent);
  const heads = W.$('c-table').all().filter(e => e.tagName === 'TH').map(e => e.textContent);
  assert.ok(heads.indexOf('p95 (burst when run)') >= 0, 'the head names the burst: ' + heads);
  same(points.map(p => p.x), [41, 43], 'no point for a burst without an answer');
  assert.strictEqual(W.$('sc-title').textContent, 'F1 against p95 (burst when run)', 'one burst among three rows');
  assert.ok(!/±|NaN|undefined/.test(cells(trs, 'F1').map(c => c.textContent).join(' ')), 'no interval, no ±');
  // The details: the burst's own times too, and the others say how they were timed.
  trs[1].all().filter(e => e.className === 'bn-expand')[0].click();
  const facts = {};
  W.$('c-table').all().filter(e => e.className === 'k').forEach(k => { facts[k.textContent] = k.parentNode.children[1].textContent; });
  same([facts['Burst p95'], facts['Burst p50 · p95 · p99']], ['no answer', 'no answer']);
  assert.ok(/42 ms/.test(facts['p50 · p95 · p99, one image at a time']), JSON.stringify(facts));
  tab.click();
  const speed = W.$('c-breakdown').all().filter(e => e.tagName === 'TR');
  same(speed.map(tr => tr.children.filter(td => td.getAttribute('data-label') === 'Burst p95')[0]).filter(Boolean).map(c => c.textContent), ['not run', 'no answer', 'not measured']);
  const load = speed.map(tr => tr.children).filter(tds => tds.some(td => td.getAttribute('data-label') === 'Most waiting'))[0];
  same(load.filter(td => /^p\d\d$/.test(td.getAttribute('data-label'))).map(td => td.textContent), ['no answer', 'no answer', 'no answer']);
  // Every row burst-tested: the head, the chart and the footnote speak of the burst only, and p50
  // and p99 beside it are named as the idle times.
  view.rows = [view.rows[1]];
  const names = () => W.$('c-table').all().filter(e => e.tagName === 'TH').map(e => e.textContent);
  W.$('c-cols-list').all().filter(e => /^p(50|99)$/.test(e.getAttribute('value'))).forEach(e => { e.checked = true; e.dispatch('change'); });
  W.$('c-scene').choose('day'); await flush();
  assert.strictEqual(W.$('sc-title').textContent, 'F1 against burst p95');
  assert.ok(names().indexOf('p95 (burst)') >= 0 && names().indexOf('p50 (idle)') >= 0 && names().indexOf('p99 (idle)') >= 0, names().join());
  same(cells(W.$('c-table').all().filter(e => e.getAttribute('data-key')), 'p95').map(c => [c.getAttribute('data-label'), c.textContent]), [['p95 (burst)', 'no answer']]);
  assert.strictEqual(W.$('c-foot').textContent.trim(), "p95 (burst) = the burst test's answered requests, queue wait included.");
  // None: no word of a burst.
  view.rows = [row('idle', 1, {p95Ms: 41})];
  W.$('c-scene').choose('night'); await flush();
  assert.ok(names().indexOf('p95') >= 0 && names().indexOf('p50') >= 0, names().join());
  assert.strictEqual(W.$('sc-title').textContent, 'F1 against p95 latency');
  assert.strictEqual(W.$('c-foot').textContent.trim(), 'p95 = the whole request, one image at a time.');
  // The head's tip holds for both times.
  assert.ok(/burst/.test(W.ctx.PrismGlossary.text('p95')), W.ctx.PrismGlossary.text('p95'));
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

#[test]
fn old_addresses_map_to_the_new_pages() {
    if !have_node() {
        return;
    }
    let v = eval(
        r##"["#tab-compare", "#tab-run", "#tab-tune", "#tab-history", "#tab-details", "#tab-overview", "#tab-results",
            "#tab-profiles", "#tab-apply", "#tab-advanced", "#tab-confidence", "#tab-models", "#m-IPcam-general",
            "#m-a%20b", "#d-yolo26s", "#m-%E0%A4%A", "#nothing", "", null, "tab-run"].map(BC.mapHash)"##,
    );
    assert_eq!(
        v,
        json!([
            "/benchmark/compare",
            "/benchmark/run",
            "/benchmark/tune",
            "/benchmark/history",
            "/benchmark/compare",
            "/benchmark/tune",
            "/benchmark/tune",
            "/benchmark/tune",
            "/benchmark/tune",
            "/benchmark/compare",
            "/benchmark/tune",
            "/benchmark/compare",
            "/benchmark/tune?model=IPcam-general",
            "/benchmark/tune?model=a%20b",
            "/benchmark/compare?model=yolo26s",
            null,
            null,
            null,
            null,
            "/benchmark/run"
        ])
    );
}

#[test]
fn disagreements_and_csv() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var f = function (file, missed, fp) { return {set: "s", file: file, missed: missed, falsePositives: fp}; };
          var a = [f("1", 1, 0), f("2", 0, 0), f("3", 0, 2), f("4", 1, 1), f("only-a", 1, 0)];
          var b = [f("1", 0, 0), f("2", 0, 0), f("3", 0, 1), f("4", 2, 0), f("only-b", 0, 1)];
          var view = {goal: {metric: "F2"}, rows: [
            {block: "ok", rank: 1, model: "m", device: "ort:cpu", metric: {value: 0.81, low: 0.79, high: 0.84}, recall: 0.9, precision: 0.7, f1: 0.79, f2: 0.85, f05: 0.73, fa100: 3.1, confidence: 0.34, ap50: 0.7, ap5095: 0.45, rocAuc: 0.93, speed: {p50Ms: 100, p95Ms: 150, p99Ms: 200}, flags: {lowConfidence: "few"}},
            {block: "too_slow", rank: 2, model: 'say "x", y', device: "openvino:cpu", metric: null, flags: {tooSlow: true, tooSlowWhy: "refused 6 of 96 burst requests (over 5%)"}, speed: {p95Ms: 40, burstP95Ms: 480, burst: {requests: 96, answered: 90, refused: 6}}}
          ]};
          return {
            dis: BC.disagree(a, b).map(function (x) { return [x.file, x.other.missed]; }),
            empty: BC.disagree([], b).length,
            csv: BC.compareCsv(view),
            cell: ["heldout:cam:back", "heldout:camscene:ir:a", "camera:back", "heldout:all"].map(BC.cellTag)
          };
        })()"#,
    );
    assert_eq!(
        v["dis"],
        json!([["1", 0], ["4", 2]]),
        "1: only a misses; 2: both fine; 3: both alert; 4: both miss, only a alerts"
    );
    assert_eq!(
        v["dis"].as_array().unwrap().len(),
        2,
        "frames only one combo has are left out"
    );
    assert_eq!(v["empty"], 0);
    let csv = v["csv"].as_str().unwrap();
    let lines: Vec<&str> = csv.split("\r\n").collect();
    assert_eq!(
        lines[0],
        "rank,model,device,F2,low,high,recall,precision,f1,f2,f05,fa_per_100_empty,confidence,ap50,ap50_95,roc_auc,p50_ms,p95_ms,p99_ms,flags,burst_p95_ms,burst_requests,burst_refused"
    );
    assert_eq!(
        lines[1],
        "1,m,ort:cpu,0.81,0.79,0.84,0.9,0.7,0.79,0.85,0.73,3.1,0.34,0.7,0.45,0.93,100,150,200,low confidence,,,"
    );
    assert_eq!(
        lines[2], r#","say ""x"", y",openvino:cpu,,,,,,,,,,,,,,,40,,too slow,480,96,6"#,
        "quoted, no rank outside the ranked block"
    );
    assert_eq!(lines[3], "", "ends with a line break");
    assert_eq!(v["cell"], json!([true, true, false, false]));
}

/// The Compare CSV's text cells are formula-safe like their Rust twin
/// `benchmark::search::csv_field`: a leading `= + - @ \t \r` gets a `'` (a spreadsheet would
/// otherwise run a model or device name as a formula), then the usual quoting. Numbers are values,
/// never formulas, and stay as they are (Rust passes only text through `csv_field` too).
#[test]
fn csv_cells_are_formula_safe() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var names = ["=cmd|' /C calc'!A0", "+1", "-1", "@SUM(A1)", "\tx", "\rx", "=a,b", "plain", "a=b"];
          var view = {goal: {metric: "F2"}, rows: names.map(function (n) {
            return {block: "too_slow", model: n, device: "ort:cpu", metric: {value: -0.5}, speed: {}};
          })};
          var csv = BC.compareCsv(view);
          // The model cell of each row: quoted (it may hold a comma or a CR) or up to the next comma.
          var out = [], at = csv.indexOf("\r\n") + 2;
          names.forEach(function () {
            var rest = csv.slice(at + 1), cell;
            if (rest[0] === '"') { cell = rest.slice(0, rest.indexOf('",', 1) + 1); } else { cell = rest.slice(0, rest.indexOf(",")); }
            var end = csv.indexOf("\r\n", at + 1 + cell.length);
            out.push([cell, csv.slice(at, end)]);
            at = end + 2;
          });
          return out;
        })()"#,
    );
    let cells: Vec<&str> = v
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p[0].as_str().unwrap())
        .collect();
    assert_eq!(
        cells,
        [
            "'=cmd|' /C calc'!A0",
            "'+1",
            "'-1",
            "'@SUM(A1)",
            "'\tx",
            "\"'\rx\"",
            "\"'=a,b\"",
            "plain",
            "a=b"
        ]
    );
    let first = v[0][1].as_str().unwrap();
    assert!(
        first.contains(",-0.5,"),
        "a negative number stays a number: {first}"
    );
}

/// `BenchCore.cellTag` says what its Rust twin `training::dataset::is_cell_tag` says, on tags built
/// from the Rust constants: renaming `HELDOUT_CAM` or `HELDOUT_CAMSCENE` without the page would
/// list the per-camera rows in the Benchmark tag tables.
#[test]
fn the_cell_tags_follow_the_rust_constants() {
    use blue_onyx_prism::training::dataset::{HELDOUT_CAM, HELDOUT_CAMSCENE, is_cell_tag};
    if !have_node() {
        return;
    }
    let tags = [
        format!("{HELDOUT_CAM}back"),
        format!("{HELDOUT_CAMSCENE}ir:a"),
        "camera:back".to_string(),
        "heldout:all".to_string(),
    ];
    let v = eval(&format!(
        "{}.map(BC.cellTag)",
        serde_json::to_string(&tags).unwrap()
    ));
    let rust: Vec<bool> = tags.iter().map(|t| is_cell_tag(t)).collect();
    assert_eq!(v, json!(rust), "{tags:?}");
    assert_eq!(
        rust,
        [true, true, false, false],
        "both kinds of cell tag, and two that are not"
    );
}

/// The scatter's numbers sit clear of each other and of every point, however close the points;
/// a one-value range is no range; a model whose training lists do not read says so.
#[test]
fn labels_ranges_and_unknown_training() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var pts = [{x: 100, y: 100, text: "1"}, {x: 104, y: 101, text: "2"}, {x: 98, y: 96, text: "3"}, {x: 300, y: 50, text: "4"}];
          var spots = BC.placeLabels(pts);
          var boxes = spots.map(function (s, i) {
            var w = pts[i].text.length * 7, x1 = s.anchor === "middle" ? s.x - w / 2 : s.anchor === "start" ? s.x : s.x - w;
            return {x1: x1, x2: x1 + w, y1: s.y - 11, y2: s.y};
          });
          var clash = 0;
          boxes.forEach(function (b, i) {
            boxes.forEach(function (c, j) { if (i < j && b.x1 < c.x2 && b.x2 > c.x1 && b.y1 < c.y2 && b.y2 > c.y1) clash++; });
            pts.forEach(function (p) { if (b.x1 < p.x + 7 && b.x2 > p.x - 7 && b.y1 < p.y + 7 && b.y2 > p.y - 7) clash++; });
          });
          return {clash: clash, alone: spots[3], ranges: [BC.rangeText([0.2, 0.2]), BC.rangeText([0.2, 0.24]), BC.rangeText(null), BC.rangeText([0.201, 0.204])],
            unknown: BC.rowChips({flags: {trainedHere: true, unknownSeen: "its lists do not read"}}).map(function (c) { return c.text + ": " + c.tip; })};
        })()"#,
    );
    assert_eq!(v["clash"], 0, "{v}");
    assert_eq!(
        v["alone"],
        json!({"x": 300, "y": 40, "anchor": "middle"}),
        "a lone point's number goes right above it"
    );
    assert_eq!(v["ranges"], json!([null, "0.20–0.24", null, null]));
    let unknown = v["unknown"][0].as_str().unwrap();
    assert!(
        unknown.starts_with("training unknown: ") && unknown.contains("its lists do not read"),
        "{unknown}"
    );
}

/// The page harness of the tests below: a stub DOM (elements keep their children, attributes,
/// listeners), a fake clock behind `setTimeout`, and a fake `fetch` whose requests a test answers,
/// holds, aborts, or answers with headers first. live.js loads before `document` exists (only
/// PrismPoll); the charts are stubbed. `process.argv[2]` is the assets folder.
const PAGE: &str = r##"
const assert = require('assert'), fs = require('fs'), path = require('path'), vm = require('vm');
const ASSETS = process.argv[2];
const tick = () => new Promise(r => setImmediate(r));
const flush = async () => { for (let i = 0; i < 8; i++) await tick(); };

// A page of the Benchmark area on a stub DOM, a fake clock and a fake `fetch`. o: {path, search,
// step, hasResults, route(req) -> {json, status, delay} | {hold: true}}.
function page(o) {
  o = o || {};
  const W = {now: 0, seq: 0, timers: [], reqs: [], created: [], byId: {}, posted: []};
  class El {
    constructor(tag, id) {
      this.tagName = String(tag).toUpperCase(); this.id = id || ''; this.attrs = {}; this.children = [];
      this.listeners = {}; this.dataset = {}; this.style = {setProperty(k, v) { this[k] = v; }}; this._text = ''; this.hidden = false;
      this.className = ''; this.value = ''; this.checked = false; this.disabled = false; this.open = false;
      this.parentNode = null; this.isConnected = true; this.selected = false;
      const cls = new Set();
      this.classList = {add: (...c) => c.forEach(x => cls.add(x)), remove: (...c) => c.forEach(x => cls.delete(x)),
        contains: c => cls.has(c), toggle: (c, on) => { if (on === undefined ? !cls.has(c) : on) cls.add(c); else cls.delete(c); }};
      W.created.push(this);
    }
    get textContent() { return this._text + this.children.map(c => c.textContent).join(''); }
    set textContent(v) { this._text = String(v === null || v === undefined ? '' : v); this.children = []; }
    get firstChild() { return this.children[0] || null; }
    get clientWidth() { return 800; }
    get clientHeight() { return 450; }
    setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'hidden') this.hidden = true; if (k === 'id') this.id = String(v); if (k === 'class') this.className = String(v); }
    getAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k) ? this.attrs[k] : null; }
    hasAttribute(k) { return Object.prototype.hasOwnProperty.call(this.attrs, k); }
    removeAttribute(k) { delete this.attrs[k]; if (k === 'hidden') this.hidden = false; }
    appendChild(c) { if (c && c.parentNode) c.remove(); this.children.push(c); c.parentNode = this; return c; }
    append(...cs) { cs.forEach(c => this.appendChild(typeof c === 'object' ? c : W.text(c))); }
    replaceChildren(...cs) { this.children.forEach(c => { c.parentNode = null; }); this.children = []; this._text = ''; cs.forEach(c => this.appendChild(typeof c === 'object' ? c : W.text(c))); }
    remove() { if (this.parentNode) { this.parentNode.children = this.parentNode.children.filter(x => x !== this); this.parentNode = null; } }
    addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); }
    removeEventListener(t, f) { this.listeners[t] = (this.listeners[t] || []).filter(x => x !== f); }
    dispatch(t, extra) {
      let stop = false;
      const ev = Object.assign({type: t, target: this, currentTarget: this, defaultPrevented: false,
        preventDefault() { ev.defaultPrevented = true; }, stopPropagation() {}, stopImmediatePropagation() { stop = true; }}, extra || {});
      for (const f of (this.listeners[t] || []).slice()) { if (stop) break; f(ev); }
      if (!stop && typeof this['on' + t] === 'function') this['on' + t](ev);
      return ev;
    }
    // A form's submit: the fields it would post (hidden inputs and ticked boxes) unless a
    // listener prevents it; kept in W.posted.
    requestSubmit(by) { const ev = this.dispatch('submit', {submitter: by || null}); if (!ev.defaultPrevented) W.posted.push(this.fields()); }
    submit() { W.posted.push(this.fields()); }
    fields() { return this.all().filter(e => e.tagName === 'INPUT' && e.name && (e.type !== 'checkbox' || e.checked)).map(e => [e.name, e.value]); }
    insertBefore(c, ref) { if (c.parentNode) c.remove(); const i = this.children.indexOf(ref); this.children.splice(i < 0 ? this.children.length : i, 0, c); c.parentNode = this; return c; }
    click() { if (!this.disabled) this.dispatch('click'); }
    // A select (or input) changed by the user.
    choose(v) { this.value = v; this.dispatch('change'); this.dispatch('input'); }
    focus() {} blur() {} scrollIntoView() {} contains() { return false; }
    showModal() { this.open = true; } close() { this.open = false; this.dispatch('close'); }
    // Simple selectors only (`tag`, `.cls`, `tag.cls`); anything else finds nothing.
    querySelectorAll(sel) {
      const m = /^([a-z]*)(?:\.([\w-]+))?$/i.exec(String(sel));
      if (!m || (!m[1] && !m[2])) return [];
      return this.all().filter(e => (!m[1] || e.tagName === m[1].toUpperCase()) && (!m[2] || (' ' + (e.getAttribute('class') || e.className) + ' ').indexOf(' ' + m[2] + ' ') >= 0));
    }
    querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    closest() { return null; }
    getBoundingClientRect() { return {left: 0, top: 0, width: 800, height: 450, right: 800, bottom: 450}; }
    // Every element under this one (depth first); whether one has class `cls`.
    all() { const out = []; const walk = e => { e.children.forEach(c => { out.push(c); walk(c); }); }; walk(this); return out; }
    has(cls) { return this.all().some(e => (' ' + e.className + ' ').indexOf(' ' + cls + ' ') >= 0); }
  }
  W.El = El;
  W.text = t => { const n = new El('#text'); n._text = String(t); return n; };
  W.$ = id => { if (!W.byId[id]) W.byId[id] = new El('div', id); return W.byId[id]; };
  // o.strict: only the elements a test made (W.$) exist, as on a page without the others.
  const byId = id => o.strict ? (W.byId[id] || null) : W.$(id);
  // Skeletons the templates ship (a test sets the ones its page has).
  W.skel = (id, tall) => { const s = new El('span'); s.className = 'bn-skel' + (tall ? ' tall' : ''); W.$(id).replaceChildren(s); };
  const bench = W.$('bench'); bench.dataset.step = o.step || 'compare'; bench.dataset.hasResults = o.hasResults === false ? 'false' : 'true';
  const doc = {
    hidden: false, readyState: 'complete', cookie: '', body: new El('body'),
    getElementById: byId, querySelector: s => (o.qs ? o.qs(s, W) : null), querySelectorAll: s => (o.qsa ? o.qsa(s, W) : []),
    createElement: t => new El(t), createElementNS: (ns, t) => new El(t), createTextNode: W.text,
    createDocumentFragment: () => new El('#fragment'), addEventListener() {}, removeEventListener() {}
  };
  W.at = (ms, f) => { const t = {id: ++W.seq, at: W.now + (ms || 0), f}; W.timers.push(t); return t.id; };
  W.configFns = [];
  W.config = p => W.configFns.forEach(f => f(p));
  const ctx = vm.createContext({console, URL, URLSearchParams, AbortController});
  ctx.setTimeout = (f, ms) => W.at(ms, f);
  ctx.clearTimeout = id => { W.timers = W.timers.filter(t => t.id !== id); };
  W.load = name => vm.runInContext(fs.readFileSync(path.join(ASSETS, name), 'utf8'), ctx, {filename: name});
  W.load('live.js'); // before `document`: PrismPoll only
  W.load('dom.js');  // PrismDom, PrismFetch, PrismFmt (base.html loads it next)
  W.load('glossary.js');  // PrismGlossary (then, as base.html does)
  const p = o.path || '/benchmark/compare';
  Object.assign(ctx, {
    window: ctx, document: doc, history: {replaceState() {}},
    location: {hash: '', search: o.search || '', pathname: p, href: 'https://h' + p + (o.search || ''), origin: 'https://h', replace() {}, assign() {}, reload() {}},
    localStorage: {getItem: () => null, setItem() {}}, matchMedia: () => ({matches: false}),
    addEventListener() {}, scrollTo() {}, CSS: {escape: s => String(s)}, Blob: function () {},
    PrismSort: {attach() {}, apply() {}},  // sort.js, the page's table sorter
    // live.js's page part (loaded here before `document`): W.config(p) answers GET /v1/config.
    PrismLive: {onConfig(f) { W.configFns.push(f); }, poll() { W.polls = (W.polls || 0) + 1; return Promise.resolve(null); }}
  });
  // fetch: each request is kept in W.reqs; `route` answers it (now or after `delay` ms of the fake
  // clock) or leaves it held: req.respond(json, status) answers it, req.headers(status) sends
  // only the headers (then req.bad() is a body that is not JSON). An abort rejects with an
  // AbortError, the body's json() too once the headers are in.
  ctx.fetch = (url, init) => {
    init = init || {};
    const req = {url: String(url), method: init.method || 'GET', sent: init.body ? String(init.body) : '', at: W.now, done: false, aborted: false};
    W.reqs.push(req);
    return new Promise((res, rej) => {
      let inBody = null;
      const abortError = () => { const e = new Error('The operation was aborted.'); e.name = 'AbortError'; return e; };
      const abort = () => {
        if (req.done) return;
        req.done = true; req.aborted = true;
        if (inBody) inBody.rej(abortError()); else rej(abortError());
      };
      if (init.signal) { if (init.signal.aborted) { abort(); return; } init.signal.addEventListener('abort', abort); }
      const reply = status => ({ok: status < 400, status, json: () => new Promise((a, b) => { inBody = {res: a, rej: b}; if (req.json !== undefined) a(JSON.parse(JSON.stringify(req.json))); })});
      req.respond = (json, status) => { if (req.done) return; req.done = true; req.json = json; res(reply(status || 200)); };
      req.headers = status => { if (req.done) return; res(reply(status || 200)); };
      req.bad = () => { if (req.done) return; req.done = true; const e = new SyntaxError('Unexpected token < in JSON'); if (inBody) inBody.rej(e); else req.json = undefined; };
      const r = o.route ? o.route(req, W) : null;
      if (!r || r.hold) return;
      const go = () => req.respond(r.json, r.status);
      if (r.delay) W.at(r.delay, go); else go();
    });
  };
  W.ctx = ctx;
  W.advance = async ms => {
    const end = W.now + ms;
    for (let guard = 0; guard < 100000; guard++) {
      const next = W.timers.filter(t => t.at <= end).sort((a, b) => a.at - b.at || a.id - b.id)[0];
      if (!next) break;
      W.timers = W.timers.filter(t => t !== next); W.now = next.at; next.f(); await flush();
    }
    W.now = end; await flush();
  };
  return W;
}
// The run poll's answer.
function runAnswer(running) {
  return {success: true, viewTag: 'v1', modelsTag: 'm1', running, state: running ? 'running' : 'done', run: {models: [], progress: running ? {stage: 'benchmark', percent: 10} : null}};
}
// deepStrictEqual across the vm's realm (its objects have the vm's prototypes).
const same = (a, b, msg) => assert.deepStrictEqual(JSON.parse(JSON.stringify(a === undefined ? null : a)), b, msg);
// A Benchmark page: bench-core.js, a stub of the charts (bench-charts.js draws SVG; its own tests
// are js_charts.rs), bench-shell.js, then `scripts`. The run poll answers "no run".
function benchPage(o, scripts) {
  const route = o.route;
  const W = page(Object.assign({}, o, {route: (req, w) => /only=run/.test(req.url) ? {json: runAnswer(false)} : route(req, w)}));
  W.load('bench-core.js');
  const chart = () => { const s = new W.El('svg'); s.setCursor = () => {}; return s; };
  W.ctx.PrismBench.charts = {lineChart: chart, scatter: chart, niceTicks: () => [0, 1], niceMax: v => v};
  W.load('bench-shell.js');
  scripts.forEach(W.load);
  return W;
}
const q = (req, k) => new URL(req.url, 'https://h').searchParams.get(k);
"##;

/// Run `PAGE` + `driver` in node (it asserts, exits non-zero on a failure and prints `ok` at the
/// end).
fn run_page(driver: &str) {
    let assets = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
    run_node_ok(&format!("{PAGE}\n{driver}\n"), &[assets.as_os_str()]);
}

/// F1: while a run goes the shell polls `?only=run` once per 1.5 s period (it kicked the fast loop
/// from inside its own poll, so polls went back to back: 61 in 3 s here), every 20 s once it
/// ended, and the fast loop takes over a period after the slow one sees a run start.
#[test]
fn the_run_poll_keeps_its_period() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  // A run goes: the run poll asks once per 1.5 s period (each answer takes 50 ms), never back to back.
  const S = {running: true};
  const W = page({path: '/benchmark/run', step: 'run', route: req => /only=run/.test(req.url) ? {json: runAnswer(S.running), delay: 50} : {json: {success: false}, status: 404}});
  W.load('bench-core.js'); W.load('bench-shell.js');
  await flush();
  await W.advance(3000);
  let at = W.reqs.filter(r => /only=run/.test(r.url)).map(r => r.at);
  assert.ok(at.length >= 2 && at.length <= 3, 'polls in 3 s of a run: ' + JSON.stringify(at));
  for (let i = 1; i < at.length; i++) assert.ok(at[i] - at[i - 1] >= 1500, 'a period between polls: ' + JSON.stringify(at));
  // The run ends: the fast loop parks, the slow one asks every 20 s.
  S.running = false;
  await W.advance(2000);
  const ended = W.reqs.length;
  await W.advance(19000);
  at = W.reqs.slice(ended).map(r => r.at);
  assert.strictEqual(at.length, 1, 'one poll per 20 s once the run ended: ' + JSON.stringify(at));
  // A run starts while the slow loop polls: the fast loop takes over at its period.
  S.running = true;
  const before = W.reqs.length;
  await W.advance(25000);
  at = W.reqs.slice(before).map(r => r.at);
  for (let i = 1; i < at.length; i++) assert.ok(at[i] - at[i - 1] >= 1500, 'a period between polls after a start: ' + JSON.stringify(at));
  assert.ok(at.length >= 2, 'the fast loop runs: ' + JSON.stringify(at));
  // BenchShell.kick() (a run started from the page) asks at once, then at the period.
  const k0 = W.reqs.length;
  W.ctx.BenchShell.kick(); await flush();
  assert.strictEqual(W.reqs.length, k0 + 1, 'kick asks at once');
  await W.advance(1400);
  assert.ok(W.reqs.length <= k0 + 2, 'then waits: ' + JSON.stringify(W.reqs.slice(k0).map(r => r.at)));
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// The Run step lists what a run could not do as asked (images left out, no entry in the History,
/// a kept copy): while it goes, after it ended, and on a page opened later; as text, never markup.
#[test]
fn the_run_step_lists_the_runs_warnings() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const LEFT = '2 of 20 images were left out: <b>x.jpg</b>', LOST = 'This run is missing from History.';
  const S = {running: true, warnings: [LEFT], models: [{model: 'm1', devices: [{device: 'ort:cpu', run: {}}]}]};
  const answer = () => { const a = runAnswer(S.running); a.run.warnings = S.warnings; a.run.models = S.models; return a; };
  const open = async () => {
    const W = page({path: '/benchmark/run', step: 'run', route: req => /only=run/.test(req.url) ? {json: answer()} : {json: {success: false}, status: 404}});
    W.load('bench-core.js'); W.load('bench-shell.js'); W.load('bench-run.js'); await flush();
    W.warned = () => W.$('run-warnings').hidden ? null : W.$('run-warnings').children.map(e => [e.tagName, e.textContent]);
    return W;
  };
  const W = await open();
  assert.ok(!W.$('run-live').hidden);
  same(W.warned(), [['LI', LEFT]], 'while it goes');
  S.running = false; S.warnings = [LEFT, LOST];
  await W.advance(2000);
  same(W.warned(), [['LI', LEFT], ['LI', LOST]], 'after its end');
  const L = await open();
  assert.ok(!L.$('run-live').hidden);
  same(L.warned(), [['LI', LEFT], ['LI', LOST]], 'on a page opened later');
  S.models = [];
  const N = await open();
  assert.ok(!N.$('run-live').hidden, 'warnings alone show the card');
  S.warnings = [];
  await N.advance(21000);
  assert.strictEqual(N.warned(), null);
  assert.ok(N.$('run-live').hidden);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// F4: `PrismBench.getJSON` answers `{aborted: true}` for an abort while the body is read too (it
/// was a fake "The server answered HTTP 200." error), and a body that is not JSON is an error.
#[test]
fn an_abort_while_the_body_reads_is_an_abort() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  // PB.getJSON: an abort while the body is read is an abort, like one before the headers.
  const W = page({route: () => ({hold: true})});
  W.load('bench-core.js');
  const PB = W.ctx.PrismBench, out = {};
  const c1 = new AbortController();
  PB.getJSON('/v1/a', {signal: c1.signal}).then(j => { out.body = j; });
  await flush(); W.reqs[0].headers(200); await flush();
  c1.abort(); await flush();
  const c2 = new AbortController();
  PB.getJSON('/v1/b', {signal: c2.signal}).then(j => { out.head = j; });
  await flush(); c2.abort(); await flush();
  PB.getJSON('/v1/c').then(j => { out.bad = j; });
  await flush(); W.reqs[2].headers(502); await flush(); W.reqs[2].bad(); await flush();
  assert.strictEqual(out.body && out.body.aborted, true, 'aborted while reading the body: ' + JSON.stringify(out.body));
  assert.strictEqual(out.head && out.head.aborted, true, 'aborted before the headers: ' + JSON.stringify(out.head));
  same(out.bad, {success: false, _status: 502, message: 'The server answered HTTP 502 (see the Logs page).'}, 'a body that is not JSON');
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// F4, F5, F7 on Compare: a failed first load replaces the skeletons with an error state; the set
/// before, aborted while its body reads, is no error; the latest set shows and clears the error.
#[test]
fn compare_latest_set_wins_and_a_failed_load_says_so() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const view = (set, extra) => Object.assign({goal: {metric: 'F1', optimizeFor: 'f1', summary: 'F1'}, headline: 'view ' + set, headlineParts: {best: {model: 'm', device: 'd'}, ties: [], metric: 'F1', among: ''}, notes: [], missing: [],
    sets: ['a', 'b', 'c'].map(id => ({id, title: id.toUpperCase(), frames: 10})), set: {id: set, scenes: []},
    rows: [{model: 'm1', device: 'ort:cpu', block: 'ok', rank: 1, position: 1, metric: {value: 0.8, low: 0.7, high: 0.9}, speed: {p95Ms: 100}, flags: {}}]}, extra || {});
  const W = benchPage({path: '/benchmark/compare', step: 'compare', route: () => ({hold: true})}, []);
  W.skel('c-headline'); W.skel('c-table', true);
  W.load('bench-compare.js');
  await flush();
  const loads = () => W.reqs.filter(r => /\/v1\/benchmark\/compare/.test(r.url));
  // F7: the first load fails: an error state, no skeletons left.
  loads()[0].respond({success: false, message: 'The results file is damaged.'}, 500); await flush();
  assert.ok(/damaged/.test(W.$('c-msg').textContent), 'the error shows: ' + W.$('c-msg').textContent);
  assert.ok(!W.$('c-headline').has('bn-skel') && !W.$('c-table').has('bn-skel'), 'no skeleton after a failed load');
  assert.ok(/not load/i.test(W.$('c-headline').textContent), 'the headline says it did not load: ' + W.$('c-headline').textContent);
  // F4 + F5: set b (its body still being read), then set c: b's abort is no error, c's answer shows.
  W.$('c-set').choose('b'); await flush();
  const b = loads()[1]; assert.strictEqual(q(b, 'set'), 'b');
  b.headers(200); await flush();
  W.$('c-set').choose('c'); await flush();
  const c = loads()[2]; assert.strictEqual(q(c, 'set'), 'c');
  assert.ok(b.aborted, 'the set before is aborted');
  assert.ok(!/HTTP 200/.test(W.$('c-msg').textContent), 'an abort is no error: ' + W.$('c-msg').textContent);
  assert.strictEqual(W.$('cmp-body').getAttribute('aria-busy'), 'true', 'still busy with c');
  c.respond({success: true, compare: view('c')}); await flush();
  assert.strictEqual(W.$('c-msg').textContent, '', 'a later success clears the load error');
  assert.ok(/view c/.test(W.$('c-headline').textContent), 'c shows');
  assert.strictEqual(W.$('cmp-body').getAttribute('aria-busy'), null);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Compare without a best combo (no `headlineParts`: none scores above 0): the server's sentence
/// shows, no row is marked as the top one, and the first row's model is not called worth enabling.
#[test]
fn compare_marks_no_row_when_no_combo_is_the_best() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const row = (model, value, position) => ({model, device: 'ort:cpu', block: 'ok', rank: 1, position, metric: {value, low: value, high: value}, speed: {p95Ms: 100}, flags: {}});
  const view = (value, parts) => ({goal: {metric: 'F1', optimizeFor: 'f1', summary: 'F1'}, headline: 'the server says', headlineParts: parts, notes: [], missing: [],
    sets: [{id: 'a', title: 'A', frames: 10}], set: {id: 'a', scenes: []}, rows: [row('m1', value, 1), row('m2', value, 2)]});
  const page = async v => {
    const W = benchPage({path: '/benchmark/compare', step: 'compare', route: () => ({json: {success: true, compare: v}})}, []);
    W.load('bench-compare.js');
    await flush();
    W.configFns.forEach(f => f({models: [{name: 'm1', key: 'm1', enabled: false}, {name: 'm2', key: 'm2', enabled: true}]}));
    await flush();
    return {top: W.$('c-table').all().filter(e => e.tagName === 'TR' && /\btop\b/.test(e.className)).length, off: !W.$('c-off').hidden, says: W.$('c-headline').textContent};
  };
  same(await page(view(0, null)), {top: 0, off: false, says: 'the server says'});
  const best = {best: {model: 'm1', device: 'ort:cpu'}, ties: [], metric: 'F1', among: ''};
  same(await page(view(0.8, best)), {top: 2, off: true, says: 'the server says'});
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Compare's column heads name glossary keys (`PB.term`, which shows any other text as itself):
/// with every optional column on, each head's term is a glossary entry, so a misspelt key cannot
/// pass as its own one-word tooltip.
#[test]
fn every_compare_head_term_is_in_the_glossary() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const view = {goal: {metric: 'F1', optimizeFor: 'f1', summary: 'F1'}, headline: 'v', notes: [], missing: [],
    sets: [{id: 'a', title: 'A', frames: 10}], set: {id: 'a', scenes: []},
    rows: [{model: 'm1', device: 'ort:cpu', block: 'ok', rank: 1, position: 1, metric: {value: 0.8, low: 0.7, high: 0.9}, speed: {p95Ms: 100}, flags: {}}]};
  const W = benchPage({path: '/benchmark/compare', step: 'compare', route: () => ({json: {success: true, compare: view}})}, []);
  const all = W.ctx.BenchCore.COLUMNS.map(c => c.key);
  W.ctx.localStorage = {getItem: k => (k === 'prism.bench.columns' ? JSON.stringify(all) : null), setItem() {}};
  W.load('bench-compare.js');
  await flush();
  const heads = W.$('c-table').all().filter(e => e.tagName === 'TH');
  assert.ok(heads.length >= 7 + all.length, 'every column shows: ' + heads.length);
  const terms = heads.map(h => h.children.find(c => c.tagName === 'BUTTON')).filter(Boolean);
  assert.ok(terms.length >= 16, 'the heads have terms (all but Model, Device, p50, p99): ' + terms.length);
  for (const b of terms) {
    const key = b.getAttribute('data-term');
    assert.ok(key && W.ctx.PrismGlossary.text(key), b.textContent + ': data-term ' + key + ', data-tip ' + b.getAttribute('data-tip'));
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// History's A / B: a burst nobody answered shows "no answer" as its value, on whichever side it
/// is; a run without a burst shows "-".
#[test]
fn history_shows_no_answer_for_a_burst_nobody_answered() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  // The change names the device without the index 0 the run has it with: one device all the same.
  const run = (id, ts, burst) => ({run_id: id, timestamp: ts, devices: [Object.assign({device: 'openvino:gpu.0', total_p95_ms: 100}, burst)], settings: {datasets: ['coco'], images: 10}});
  const hist = {success: true, comparability: {}, models: {A: [
    run('r3', '2026-11-03T10:00:00Z', {burst_load: '8 x 4 x 500 ms', burst_requests: 96, burst_refused: 96}),
    run('r2', '2026-11-02T10:00:00Z', {burst_load: '8 x 4 x 500 ms', burst_requests: 96, burst_refused: 0, burst_p95_ms: 400}),
    run('r1', '2026-11-01T10:00:00Z', {})]}};
  const W = benchPage({path: '/benchmark/history', search: '?model=A', step: 'history', route: req => {
    if (!/history\/compare/.test(req.url)) return {json: hist};
    const p95 = id => ({r3: null, r2: 400, r1: null})[id];
    return {json: {success: true, changes: {summary: 's', comparable: true, metrics: [{metric: 'burst_p95_ms', device: 'openvino:gpu', before: p95(q(req, 'a')), after: p95(q(req, 'b')), verdict: 'worse', why: 'w'}]}}};
  }}, ['bench-history.js']);
  await flush();
  const shown = async (a, b) => {
    W.$('h-a').choose(a); W.$('h-b').choose(b); await flush();
    const tds = W.$('h-ab').all().filter(e => e.tagName === 'TD');
    return ['Earlier', 'Later'].map(l => tds.filter(td => td.getAttribute('data-label').startsWith(l))[0].textContent);
  };
  // The earlier run always stands first, whichever select names it.
  same(await shown('r3', 'r2'), ['400 ms', 'no answer']);
  same(await shown('r2', 'r3'), ['400 ms', 'no answer']);
  same(await shown('r3', 'r1'), ['-', 'no answer']);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// P5, P14, N58 on History: a run without the shown device has no figure of it (not another
/// device's); a goal metric of another goal is named, not sorted with the others and hollow in the
/// trend; the A / B table reads from the earlier to the later run whichever is A, its verdict the
/// server's as sent, and says none where a run has no value or for the live load; every metric the
/// server names has words.
#[test]
fn history_shows_one_device_one_goal_and_reads_forward() {
    if !have_node() {
        return;
    }
    let metrics: Vec<String> = {
        let src = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("src/benchmark/history/compare.rs"),
        )
        .unwrap();
        let names = src.split("fn metric_name").nth(1).unwrap();
        let names = names.split("\n}").next().unwrap();
        names
            .lines()
            .filter_map(|l| {
                l.trim()
                    .strip_prefix('"')?
                    .split_once("\" =>")
                    .map(|(n, _)| n)
            })
            .map(str::to_string)
            .collect()
    };
    assert!(metrics.iter().any(|m| m == "live_requests_per_min"));
    let names = serde_json::to_string(&metrics).unwrap();
    run_page(&format!("const METRICS = {names};\n{HISTORY}"));
}

/// The driver of [`history_shows_one_device_one_goal_and_reads_forward`].
const HISTORY: &str = r##"
(async () => {
  const goal = (value, optimize_for) => ({optimize_for: optimize_for || 'f1', value, low: value - 0.02, high: value + 0.02});
  const run = (day, devices, conf = ['', 0.5]) => ({threshold: {device: conf[0], configured: conf[1]}, run_id: 'r' + day, timestamp: '2026-11-0' + day + 'T10:00:00Z', devices, settings: {datasets: ['coco'], images: 10}});
  const cpu = (value, g) => ({device: 'openvino:cpu', total_p95_ms: 100 + value, goal: goal(value, g)}), gpu = {device: 'openvino:gpu.0', total_p95_ms: 7, goal: goal(0.99)};
  const hist = {success: true, models: {A: [run(4, [cpu(0.8)], ['openvino:cpu', 0.41]), run(3, [gpu], ['openvino:cpu', 0.42]), run(2, [cpu(0.95, 'recall:0.9'), gpu], ['openvino:gpu.0', 0.77]), run(1, [cpu(0.7)], ['', 0.66])]},
    comparability: {A: [{run_id: 'r4', comparable: true, reasons: [], otherGoal: {}}, {run_id: 'r3', comparable: true, reasons: [], otherGoal: {}}, {run_id: 'r2', comparable: true, reasons: [], otherGoal: {'openvino:cpu': 'Precision @ R≥90%'}}, {run_id: 'r1', comparable: true, reasons: [], otherGoal: {}}]}};
  let metrics = [], asked = null, charts = [];
  const W = benchPage({path: '/benchmark/history', search: '?model=A&device=openvino:cpu', step: 'history', route: req => {
    if (!/history\/compare/.test(req.url)) return {json: hist};
    asked = [q(req, 'a'), q(req, 'b')];
    return {json: {success: true, changes: {summary: 's', comparable: true, metrics}}};
  }}, []);
  W.$('h-metric').value = 'goal';
  W.ctx.PrismBench.charts.lineChart = (series, o) => { charts.push({series, o}); return new W.El('svg'); };
  W.load('bench-history.js');
  await flush();
  const cells = (id, label) => W.$(id).all().filter(e => e.tagName === 'TD' && e.getAttribute('data-label').startsWith(label));
  const goals = cells('h-runs', 'Goal'), p95 = cells('h-runs', 'p95');
  same(goals.map(td => td.textContent), ['0.80±0.02', '-', '0.95±0.02 for Precision @ R≥90%', '0.70±0.02']);
  same(goals.map(td => td.getAttribute('data-v')), ['0.8', '', '', '0.7'], 'another goal is not sorted with these');
  same(p95.map(td => td.textContent)[1], '-', 'no figure of the other device');
  const c = charts[charts.length - 1];
  same(c.series.map(s => s.points.filter(p => p.y !== null).map(p => p.y)), [[0.7, 0.8], [0.95]], 'hollow: another goal');
  assert.ok(/another goal: Precision @ R≥90%/.test(c.series[1].points[0].label), c.series[1].points[0].label);
  assert.ok(/another goal/.test(W.$('h-trend-table').textContent), W.$('h-trend-table').textContent);
  // The saved threshold is the one of the device it was recorded for: a run that recorded it for
  // another device, or does not say for which, has none here.
  W.$('h-metric').choose('conf'); await flush();
  same(charts[charts.length - 1].series.map(s => s.points.map(p => p.y)).slice(0, 1), [[null, null, 0.42, 0.41]]);
  assert.ok(!/0\.77|0\.66/.test(W.$('h-trend-table').textContent), W.$('h-trend-table').textContent);
  W.$('h-metric').choose('goal'); await flush();
  // A / B: the earlier run first, Change = later - earlier, the verdict as the server sent it.
  const ab = async (a, b, m) => {
    metrics = m; W.$('h-a').choose(a); W.$('h-b').choose(b); await flush();
    const heads = W.$('h-ab').all().filter(e => e.tagName === 'TH').map(e => e.textContent);
    const rows = W.$('h-ab').all().filter(e => e.tagName === 'TR').slice(1).map(tr => tr.children.map(td => td.textContent));
    return {heads, rows};
  };
  const speed = [{metric: 'p50_ms', device: 'openvino:cpu', before: 100, after: 80, verdict: 'better', why: 'w'}];
  let t = await ab('r4', 'r1', speed);
  same(t.heads.slice(2, 5), ['Earlier (B)', 'Later (A)', 'Change']);
  same(t.rows[0].slice(2, 5), ['100 ms', '80 ms', '−20 ms clearly better']);
  t = await ab('r1', 'r4', speed);
  same(asked, ['r1', 'r4']);
  same(t.heads.slice(2, 4), ['Earlier (A)', 'Later (B)']);
  same(t.rows[0].slice(2, 5), ['100 ms', '80 ms', '−20 ms clearly better'], 'the same change, whichever run is A');
  const m = (metric, before, after, verdict) => ({metric, device: 'openvino:cpu', before, after, verdict, why: 'w'});
  t = await ab('r4', 'r1', [m('ap50', null, 0.8, 'same'), m('live_requests_per_min', 2, 40, 'same'), m('burst_p95_ms', 400, null, 'worse'), m('goal', 0.7, null, 'not_comparable'), m('f1', 0.7, 0.7, 'same')]);
  same(t.rows.map(r => r[4]), ['-', '+38.00', '- worse', '- not comparable', '±0.00 within noise']);
  // Every metric the server compares has a name here.
  t = await ab('r4', 'r1', METRICS.map(n => m(n, 1, 1, 'same')));
  const unnamed = t.rows.map((r, i) => r[0] === METRICS[i] ? r[0] : null).filter(Boolean);
  same(unnamed, []);
  same(t.rows[METRICS.indexOf('threshold')][0], 'Suggested threshold');
  // Many runs: only as many dates as fit, the newest always.
  hist.models.A = []; for (let i = 0; i < 40; i++) hist.models.A.push(Object.assign(run(1, [cpu(0.5)]), {run_id: 'x' + i, timestamp: '2026-10-' + String(28 - (i % 28)).padStart(2, '0') + 'T10:00:00Z'}));
  hist.comparability.A = [];
  W.$('h-device').value = 'openvino:cpu'; W.ctx.BenchShell.viewChanged('run'); await flush();
  const x = charts[charts.length - 1].o.xTicks;
  assert.ok(x.length <= 17 && x.length >= 8 && x[x.length - 1] === 39, JSON.stringify(x));
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##;

/// A run scored on other labels than the newest: its goal metric is hollow on the trend, with the
/// reason, its p95 and saved threshold are not, and the runs list and the A / B table say why.
#[test]
fn history_marks_accuracy_on_other_labels() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const why = 'the images or their labels changed';
  const run = (i, value) => ({threshold: {device: 'openvino:cpu', configured: i / 4}, run_id: 'r' + i, timestamp: '2026-11-0' + i + 'T10:00:00Z', settings: {datasets: ['cameras'], images: 10},
    devices: [{device: 'openvino:cpu', total_p95_ms: 100 + i, goal: {optimize_for: 'f1', value, low: value - 0.02, high: value + 0.02}}]});
  const runs = [run(3, 0.9), run(2, 0.7), run(1, 0.6)];
  const comp = runs.map((r, k) => ({run_id: r.run_id, comparable: k !== 2, reasons: k === 2 ? ['OpenVINO changed'] : [], otherGoal: {}, otherLabels: k ? why : null}));
  const metrics = [{metric: 'p50_ms', device: 'openvino:cpu', before: 100, after: 80, verdict: 'better', why: 'w'}, {metric: 'recall', device: 'openvino:cpu', before: 0.7, after: 0.9, delta: 0.2, verdict: 'not_comparable', why: why + ' between the runs: not judged'}];
  const charts = [];
  const W = benchPage({path: '/benchmark/history', search: '?model=A&device=openvino:cpu', step: 'history', route: req => /history\/compare/.test(req.url)
    ? {json: {success: true, changes: {summary: '20% faster; accuracy not judged: ' + why, comparable: true, metrics}}}
    : {json: {success: true, models: {A: runs}, comparability: {A: comp}}}}, []);
  W.$('h-metric').value = 'goal';
  W.ctx.PrismBench.charts.lineChart = (series, o) => { charts.push(series); return new W.El('svg'); };
  W.load('bench-history.js');
  await flush();
  const drawn = () => charts[charts.length - 1].map(s => s.points.map(p => p.y));
  same(drawn(), [[0.9], [0.6, 0.7]], 'filled: the newest only');
  const hollow = charts[charts.length - 1][1].points;
  assert.ok(hollow[1].label.endsWith('0.70 (' + why + ')'), hollow[1].label);
  assert.ok(hollow[0].label.endsWith('(not comparable)'), 'the reason that covers the speed too: ' + hollow[0].label);
  assert.ok(W.$('h-trend-table').textContent.includes('no (' + why + ')'), W.$('h-trend-table').textContent);
  W.$('h-metric').choose('p95'); await flush();
  same(drawn(), [[102, 103], [101]], 'the speed compares');
  W.$('h-metric').choose('conf'); await flush();
  same(drawn(), [[0.5, 0.75], [0.25]], 'the saved threshold is a setting of the run');
  const chips = W.$('h-runs').all().filter(e => /chip/.test(e.className || e.getAttribute('class') || '')).map(e => e.textContent);
  same(chips, ['newest', 'other labels', 'not comparable']);
  const chip = W.$('h-runs').all().filter(e => e.textContent === 'other labels' && e.tagName === 'BUTTON')[0];
  assert.ok(chip.getAttribute('data-tip').includes(why) && /Speed still compares/.test(chip.getAttribute('data-tip')));
  assert.ok(W.$('h-ab-summary').textContent.includes('accuracy not judged: ' + why));
  const rows = W.$('h-ab').all().filter(e => e.tagName === 'TR').slice(1).map(tr => tr.children.map(td => td.textContent));
  assert.ok(/clearly better/.test(rows[0][4]) && /not comparable/.test(rows[1][4]), JSON.stringify(rows));
  same(rows[1].slice(2, 4), ['0.70', '0.90'], 'the values stay');
  assert.ok(rows[1][5].startsWith(why), rows[1][5]);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// The History trend's axis holds every point and interval: a Grade runs from 0 to 4 points, also
/// beside a point of another goal, and Youden's J can be below 0. The other figures end at 1.
#[test]
fn the_history_trend_holds_every_point() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const run = (i, optimize_for, value) => ({threshold: {device: 'openvino:cpu', configured: 0.98}, run_id: 'r' + i, timestamp: '2026-11-0' + (9 - i) + 'T10:00:00Z', settings: {datasets: ['coco'], images: 10},
    devices: [{device: 'openvino:cpu', total_p95_ms: 900, goal: {optimize_for, value, low: value - 0.1, high: Math.min(optimize_for === 'grade' ? 4 : 1, value + 0.1)}}]});
  let last = null;
  const trend = async (kind, goals) => {
    const runs = goals.map((g, i) => run(i, g[0], g[1]));
    const W = benchPage({path: '/benchmark/history', search: '?model=A&device=openvino:cpu', step: 'history', route: req => /history\/compare/.test(req.url) ? {json: {success: true, changes: {summary: 's', comparable: true, metrics: []}}}
      : {json: {success: true, models: {A: runs}, comparability: {A: runs.map(r => ({run_id: r.run_id, comparable: true, reasons: [], otherGoal: {}}))}}}}, []);
    W.$('h-metric').value = kind;
    W.ctx.PrismBench.charts.lineChart = (series, o) => { last = {series, o}; return new W.El('svg'); };
    W.load('bench-history.js');
    await flush();
    const ys = last.series.flatMap(s => s.points).flatMap(p => [p.y, p.low, p.high]).filter(v => v !== null);
    assert.ok(ys.length >= goals.length, kind);
    assert.ok(ys.every(v => v >= last.o.yMin && v <= last.o.yMax), kind + ' ' + JSON.stringify([goals, last.o.yMin, last.o.yMax]));
    return last.o;
  };
  assert.ok((await trend('goal', [['grade', 2.8], ['grade', 3.2]])).yMax < 4);
  same((await trend('goal', [['grade', 4], ['grade', 3.2]])).yMax, 4);
  await trend('goal', [['f1', 0.8], ['grade', 2.4]]);
  same((await trend('goal', [['f1', 0.95], ['f1', 0.9]])).yMax, 1);
  assert.ok((await trend('goal', [['youden', -0.05], ['youden', 0.1]])).yMin >= -1);
  same((await trend('conf', [['grade', 2.8]])).yMax, 1, 'a threshold ends at 1');
  assert.ok((await trend('p95', [['grade', 2.8]])).yMax > 900);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Tune's chart: the left axis is 0 to 1, and goes below 0 where Youden's J does.
#[test]
fn the_tune_chart_holds_a_negative_youden() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const goal = {metric: "Youden's J", optimizeFor: 'youden', summary: 'J'};
  let o = null, series = null;
  const draw = async (objective, fpr) => {
    const grid = [0.1, 0.33, 0.5].map(t => ({threshold: t, f1: 0.5, recall: 0.5, precision: 0.5, tpr: 0.4, fpr: fpr * (1 - t), fa100: 1, tp: 1, fp: 1, fn: 1}));
    const W = benchPage({path: '/benchmark/tune', step: 'tune', route: req => {
      if (/tune\/images/.test(req.url)) return {json: {success: true, images: {total: 0, frames: []}}};
      if (/benchmark\/tune\?/.test(req.url)) return {json: {success: true, tune: {model: 'm1', device: 'ort:cpu', set: 'a', sets: ['a'], devices: ['ort:cpu'], grid, suggested: {threshold: 0.5}, saved: null, savable: true, objective, objectiveName: 'J', goal}}};
      if (/benchmark\/compare/.test(req.url)) return {json: {success: true, compare: {goal, sets: [{id: 'a', title: 'a', frames: 5}], set: {id: 'a'}, rows: [{model: 'm1', device: 'ort:cpu', block: 'ok', position: 1, confidence: 0.5, flags: {}}]}, picks: []}};
      return {json: {success: true}};
    }}, ['bench-frames.js']);
    W.ctx.PrismBench.charts.lineChart = (s, opts) => { series = s; o = opts; const e = new W.El('svg'); e.setCursor = () => {}; return e; };
    W.load('bench-tune.js');
    await flush();
    return o;
  };
  await draw('youden', 0.9);
  const low = Math.min(...series[0].points.map(p => p.y));
  assert.ok(low < -0.4 && low >= o.yMin, low + ' ' + o.yMin);
  same([o.yMin, o.yTicks[0], o.yTicks.length], [-0.5, -0.5, 7]);
  await draw('youden', 0.1);
  same([o.yMin, o.yTicks], [0, [0, 0.25, 0.5, 0.75, 1]]);
  await draw('f1', 0.9);
  same([o.yMin, o.yTicks.length], [0, 5]);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// F5, F7 on Tune & save: a slower Compare answer of the set before never replaces the table, so
/// Save all posts the shown set's values; Save all waits while a set's table loads; a tune answer
/// of the set before does not pull the page back; a failed load leaves no skeleton.
#[test]
fn tune_saves_only_the_set_it_shows() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const goal = {metric: 'F1', optimizeFor: 'f1', summary: 'F1'};
  const cmp = (set, conf) => ({success: true, compare: {goal, sets: ['a', 'b', 'c', 'd', 'e'].map(id => ({id, title: id, frames: 5})), set: {id: set},
    rows: [{model: 'm1', device: 'ort:cpu', block: 'ok', position: 1, confidence: 0.77, flags: {}}]},
    picks: [{model: 'm1', device: 'ort:cpu', threshold: conf, plateau: [conf, conf], notSavable: null, lowConfidence: null, saved: 0.5, atSaved: null, atSuggested: null}]});
  const grid = [0.1, 0.11, 0.33, 0.5].map(t => ({threshold: t, f1: 0.5, recall: 0.5, precision: 0.5, fa100: 1, tp: 1, fp: 1, fn: 1}));
  const tune = set => ({success: true, tune: {model: 'm1', device: 'ort:cpu', set, sets: ['a', 'b', 'c', 'd', 'e'], devices: ['ort:cpu'], grid, suggested: {threshold: 0.5}, saved: null, savable: true, objective: 'f1', objectiveName: 'F1', goal}});
  const W = benchPage({path: '/benchmark/tune', step: 'tune', route: req => {
    if (/tune\/images/.test(req.url)) return {json: {success: true, images: {total: 0, frames: []}}};
    if (/apply-profiles/.test(req.url)) return {json: {success: true, message: 'Saved.'}};
    return {hold: true};
  }}, ['bench-frames.js', 'bench-tune.js']);
  W.skel('t-chart', true); W.skel('t-side'); W.skel('t-examples', true); W.skel('t-all');
  await flush();
  const cmps = () => W.reqs.filter(r => /\/v1\/benchmark\/compare/.test(r.url));
  const tunes = () => W.reqs.filter(r => /\/v1\/benchmark\/tune\?/.test(r.url));
  const posts = () => W.reqs.filter(r => /apply-profiles/.test(r.url));
  cmps()[0].respond(cmp('a', 0.5)); await flush();
  tunes()[0].respond(tune('a')); await flush();
  // Set b, then c; c answers first, then b (slower): the table and Save all are c's.
  W.$('t-set').choose('b'); await flush(); const b = cmps()[1];
  W.$('t-set').choose('c'); await flush(); const c = cmps()[2];
  c.respond(cmp('c', 0.33)); await flush();
  b.respond(cmp('b', 0.11)); await flush();
  tunes().filter(r => !r.done).forEach(r => r.respond(tune(q(r, 'set')))); await flush();
  assert.strictEqual(q(tunes()[tunes().length - 1], 'set'), 'c', 'the tune view is c');
  W.$('t-save-all').click(); await flush();
  assert.strictEqual(posts().length, 1);
  assert.ok(/0\.33/.test(posts()[0].sent) && !/0\.11/.test(posts()[0].sent), 'Save all posts c\'s values: ' + posts()[0].sent);
  W.reqs.filter(r => !r.done && /compare|tune\?/.test(r.url)).forEach(r => r.respond(/compare/.test(r.url) ? cmp(q(r, 'set') || 'c', 0.33) : tune(q(r, 'set') || 'c'))); await flush();
  // Set d while its table loads: Save all refuses (the table is still c's).
  W.$('t-set').choose('d'); await flush();
  const nPosts = posts().length;
  W.$('t-save-all').click(); await flush();
  assert.strictEqual(posts().length, nPosts, 'nothing posted while the set\'s table loads');
  assert.ok(/load/i.test(W.$('t-result').textContent), 'says why: ' + W.$('t-result').textContent);
  cmps()[cmps().length - 1].respond(cmp('d', 0.44)); await flush();
  tunes().filter(r => !r.done).forEach(r => r.respond(tune(q(r, 'set')))); await flush();
  // A model change in flight, then set e: the old tune answer (set d) does not pull the page back.
  W.$('t-model').choose('m1'); await flush(); const oldTune = tunes()[tunes().length - 1];
  W.$('t-set').choose('e'); await flush();
  oldTune.respond(tune('d')); await flush();
  cmps()[cmps().length - 1].respond(cmp('e', 0.55)); await flush();
  assert.strictEqual(q(tunes()[tunes().length - 1], 'set'), 'e', 'the tune after set e asks for e');
  { // A model the config has but does not enable: its note, and neither "in use" nor "runs on"
    // beside it (it runs nowhere); enabled, both come back.
    const T = benchPage({path: '/benchmark/tune', step: 'tune', route: req => /tune\/images/.test(req.url) ? {json: {success: true, images: {total: 0, frames: []}}} : {hold: true}}, ['bench-frames.js', 'bench-tune.js']);
    await flush();
    T.reqs.filter(r => /\/v1\/benchmark\/compare/.test(r.url))[0].respond(cmp('a', 0.5)); await flush();
    T.reqs.filter(r => /\/v1\/benchmark\/tune\?/.test(r.url))[0].respond(tune('a')); await flush();
    T.config({models: [{name: 'm1', key: 'm1', enabled: false, resolvedDevice: 'ort:cpu'}]}); await flush();
    assert.ok(!T.$('t-off').hidden && /not enabled/.test(T.$('t-off').textContent), T.$('t-off').textContent);
    assert.ok(!/in use/.test(T.$('t-save').textContent), T.$('t-save').textContent);
    assert.ok(!/runs on/.test(T.$('t-save-line').textContent), T.$('t-save-line').textContent);
    const U = benchPage({path: '/benchmark/tune', step: 'tune', route: req => /tune\/images/.test(req.url) ? {json: {success: true, images: {total: 0, frames: []}}} : {hold: true}}, ['bench-frames.js', 'bench-tune.js']);
    await flush();
    U.reqs.filter(r => /\/v1\/benchmark\/compare/.test(r.url))[0].respond(cmp('a', 0.5)); await flush();
    U.reqs.filter(r => /\/v1\/benchmark\/tune\?/.test(r.url))[0].respond(tune('a')); await flush();
    U.config({models: [{name: 'm1', key: 'm1', enabled: true, resolvedDevice: 'ort:cpu', running: {device: 'ort:cpu'}}]}); await flush();
    assert.ok(U.$('t-off').hidden);
    assert.ok(/in use/.test(U.$('t-save').textContent), U.$('t-save').textContent);
    assert.ok(/m1 runs on ort:cpu/.test(U.$('t-save-line').textContent), U.$('t-save-line').textContent);
  }
  { // F7: the first load fails: the error, and no skeleton left.
    const V = benchPage({path: '/benchmark/tune', step: 'tune', route: req => /\/v1\/benchmark\/compare/.test(req.url) ? {json: {success: false, message: 'The results file is damaged.'}, status: 500} : {hold: true}}, ['bench-frames.js', 'bench-tune.js']);
    V.skel('t-chart', true); V.skel('t-side'); V.skel('t-examples', true); V.skel('t-all');
    await flush();
    assert.ok(/damaged/.test(V.$('t-error').textContent) && !V.$('t-error').hidden, 'the error shows');
    ['t-chart', 't-side', 't-examples', 't-all'].forEach(id => assert.ok(!V.$(id).has('bn-skel'), id + ': no skeleton after a failed load'));
    assert.ok(/not loaded/i.test(V.$('t-side').textContent));
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// P1, P2, P3, P10, P16 on Tune & save: the table and Save all hold each row's own suggestion
/// (`picks`), never Compare's; a device is posted only when it was chosen here and is another than
/// the model's; a result that is no configured model is named and never posted; what is chosen
/// but not saved is not said to run; a goal that is only tried is named in the answer.
#[test]
fn tune_posts_only_chosen_devices_and_its_own_suggestions() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
const goal = {metric: 'F1', optimizeFor: 'f1', summary: 'Balanced (F1)', classes: []};
const NO = "not savable: this is a result of m1 (As served); save the threshold on m1 itself";
const GONE = 'not savable: this model is no longer in the config';
const TRAINED = 'the model was trained on images this threshold was picked on, so it may not fit new ones';
// Compare's own `confidence` is 0.77 everywhere: nothing on this page may show or save it.
const row = (model, device, flags) => ({model, device, block: 'ok', position: 1, confidence: 0.77, plateau: [0.7, 0.8], servedThreshold: 0.66, flags: flags || {}, atSaved: {value: 0.11, fa100: 99}, atSuggested: {value: 0.12, fa100: 98}});
const pick = (model, device, threshold, more) => Object.assign({model, device, threshold, plateau: [threshold - 0.02, threshold + 0.02], notSavable: null, lowConfidence: null, saved: 0.5, atSaved: {value: 0.6, fa100: 4}, atSuggested: {value: 0.7, fa100: 3}}, more || {});
const ROWS = [row('m1+served', 'ort:cpu'), row('m1', 'openvino:gpu'), row('m1', 'ort:cpu'), row('gone', 'ort:cpu'), row('m2', 'ort:cpu', {trainedHere: true, trainedOnShare: 0.4}), row('m3', 'ort:cpu'), row('m4', 'ort:cpu')];
const PICKS = [pick('m1+served', 'ort:cpu', 0.41, {notSavable: NO}), pick('m1', 'openvino:gpu', 0.42), pick('m1', 'ort:cpu', 0.43), pick('gone', 'ort:cpu', 0.44, {notSavable: GONE, saved: null, atSaved: null}), pick('m2', 'ort:cpu', 0.45, {trainedOn: TRAINED}), pick('m3', 'ort:cpu', 0.46, {lowConfidence: 'only 12 objects'})];
const compare = (set, rows, picks) => ({success: true, compare: {goal, sets: [{id: 'a', title: 'A', frames: 5}, {id: 'b', title: 'B', frames: 5}], set: {id: set}, rows}, picks});
const cmp = compare('a', ROWS, PICKS);
// Two models on two sets; b has no result of m1 on ort:cpu, and one suggestion per set is low.
const two = {a: compare('a', [row('m1', 'openvino:gpu'), row('m1', 'ort:cpu'), row('m2', 'ort:cpu')], [pick('m1', 'openvino:gpu', 0.42), pick('m1', 'ort:cpu', 0.43), pick('m2', 'ort:cpu', 0.44, {lowConfidence: 'few'})]),
  b: compare('b', [row('m1', 'openvino:gpu'), row('m2', 'ort:cpu')], [pick('m1', 'openvino:gpu', 0.52, {lowConfidence: 'few'}), pick('m2', 'ort:cpu', 0.54)])};
const grid = [0.1, 0.42, 0.43, 0.5].map(t => ({threshold: t, f1: 0.5, recall: 0.5, precision: 0.5, fa100: 1, tp: 1, fp: 1, fn: 1}));
const tune = (model, device, more) => ({success: true, tune: Object.assign({model, device, set: 'a', sets: ['a', 'b'], devices: ['openvino:gpu', 'ort:cpu'], grid, suggested: {threshold: 0.42}, saved: {threshold: 0.5, source: 'global'}, savable: true, notSavable: null, objective: 'f1', objectiveName: 'F1', goal, classes: ['person', 'car']}, more || {})});
const config = device => ({models: [{name: 'm1', key: 'm1', enabled: true, resolvedDevice: device, running: {device: 'openvino:gpu'}}, {name: 'm2', key: 'm2', enabled: true, resolvedDevice: 'ort:cpu', running: {device: 'ort:cpu'}}, {name: 'm3', key: 'm3', enabled: true, resolvedDevice: 'ort:cpu', running: {device: 'ort:cpu'}}, {name: 'm4', key: 'm4', enabled: true, resolvedDevice: 'ort:cpu', running: {device: 'ort:cpu'}}]});
// What the page would find of its ticked radios (`#t-all input[type=radio][name="use-m1"]:checked`).
const ticked = (s, W) => { const m = /name="(use-[^"]+)"\]:checked/.exec(s); return m ? W.$('t-all').all().filter(e => e.tagName === 'INPUT' && e.attrs.name === m[1] && e.checked)[0] || null : null; };
async function open(o) {
  const W = benchPage({path: '/benchmark/tune', step: 'tune', qs: ticked, search: (o && o.search) || '', route: req => {
    if (/tune\/images/.test(req.url)) return {json: {success: true, images: {total: 0, frames: []}}};
    if (/apply-profiles/.test(req.url)) return o && o.hold ? {hold: true} : {json: (o && o.answer) || {success: true, message: 'Saved.', undo: []}};
    if (/\/compare/.test(req.url)) return {json: o && o.two ? two[q(req, 'set') || 'a'] : Object.assign({picksNote: o && o.picksNote}, cmp)};
    if (/\/tune\?/.test(req.url)) return {json: tune(q(req, 'model') || 'm1', q(req, 'device') || 'openvino:gpu', Object.assign({set: q(req, 'set') || 'a'}, o && o.tune))};
    return {hold: true};
  }}, ['bench-frames.js', 'bench-tune.js']);
  if (!o || !o.noConfig) W.config(config('openvino:gpu'));
  await flush();
  W.posts = () => W.reqs.filter(r => /apply-profiles/.test(r.url)).map(r => new URLSearchParams(r.sent));
  W.last = () => W.posts()[W.posts().length - 1];
  W.rows = () => W.$('t-all').all().filter(e => e.tagName === 'TR').slice(1).map(tr => ({text: tr.textContent, why: (tr.all().filter(e => e.textContent === 'not savable')[0] || {attrs: {}}).attrs['data-tip'], radio: tr.all().filter(e => e.tagName === 'INPUT')[0] || null}));
  W.pick = (box, value, name) => { const r = W.$(box).all().filter(e => e.tagName === 'INPUT' && e.attrs.value === value && (!name || e.attrs.name === name))[0]; r.checked = true; r.dispatch('change'); };
  return W;
}
(async () => {
  { // The table holds the picks; Save all without a touched radio posts no device.
    const W = await open();
    assert.strictEqual(q(W.reqs.filter(r => /\/compare/.test(r.url))[0], 'picks'), '1', 'asks for the picks');
    const rows = W.rows();
    assert.ok(!W.$('t-all').textContent.includes('0.77') && !W.$('t-all').textContent.includes('0.66'), W.$('t-all').textContent);
    assert.ok(/0\.42 \(0\.40–0\.44\)/.test(rows[1].text) && /0\.60 → 0\.70/.test(rows[1].text) && /4\.0 → 3\.0/.test(rows[1].text), rows[1].text);
    // Why a row is not saved is behind its label: as text in the cell it pushed the other columns out of view.
    same(rows.map(r => r.why), ['This is a result of m1 (As served); save the threshold on m1 itself', null, null, 'This model is no longer in the config', null, null, 'No suggestion']);
    // m2 can be saved, but not by Save all: its label says that, not "not savable".
    same(rows.map(r => r.text.includes('not in Save all')), [false, false, false, false, true, false, false]);
    assert.ok(/trained here/.test(rows[4].text), rows[4].text);
    assert.ok(!rows[0].text.includes('this is a result of') && rows[6].text.includes('not savable'), rows[0].text + rows[6].text);
    // No Run on for a result that is no configured model; else the device the model is set to.
    same(rows.map(r => r.radio && r.radio.checked), [null, true, false, null, true, true, true]);
    W.$('t-save-all').click(); await flush();
    assert.ok(/m3 on ort:cpu/.test(W.$('t-all-confirm-text').textContent), 'the low one is asked about');
    W.$('t-all-yes').click(); await flush();
    same([...W.last()], [['profile', 'openvino:gpu|0.42|m1'], ['profile', 'ort:cpu|0.43|m1'], ['profile', 'ort:cpu|0.46|m3']]);
    const said = W.$('t-result').textContent;
    ['m1+served on ort:cpu', 'gone on ort:cpu', 'm2 on ort:cpu (' + TRAINED + ')', 'm4 on ort:cpu'].forEach(t => assert.ok(said.includes(t), t + ' in: ' + said));
    assert.ok(!/trying/.test(said), said);
    assert.strictEqual(W.polls, 1, 'the config is read again');
  }
  { // Without the config the page cannot know a model's device: no radio is set, nothing posted.
    const W = await open({noConfig: true});
    assert.ok(W.rows().every(r => !r.radio || !r.radio.checked), 'no preset');
    W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush();
    same(W.last().getAll('use'), []);
  }
  { // A device chosen here: said to be a choice, posted by both saves, and gone once saved.
    const W = await open({answer: {success: true, message: 'Saved.', undo: [['use', 'openvino:gpu|m1']]}});
    W.pick('t-all', 'ort:cpu', 'use-m1'); await flush();
    let line = W.$('t-save-line').textContent;
    assert.ok(/m1 runs on openvino:gpu/.test(line) && /saving moves it to ort:cpu/.test(line), line);
    assert.ok(!/runs on ort:cpu[;.]/.test(line), line);
    assert.ok(/openvino:gpu in use/.test(W.$('t-save').textContent), W.$('t-save').textContent);
    W.$('t-save-conf').click(); await flush(); W.$('t-all-skip').click(); await flush();
    same(W.last().getAll('use'), [], 'Save thresholds only leaves the devices alone');
    W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush();
    same(W.last().getAll('use'), ['ort:cpu|m1']);
    // Saved: the choice is gone; until the reload ends the model still runs on the old device, and
    // the new one is what the config says.
    W.config(config('ort:cpu')); await flush();
    line = W.$('t-save-line').textContent;
    assert.ok(/m1 runs on openvino:gpu/.test(line) && !/saving moves/.test(line), line);
    same(W.rows().slice(1, 3).map(r => r.radio.checked), [false, true]);
    W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush();
    same(W.last().getAll('use'), [], 'nothing more to change');
    // A choice for one model stays while another is saved.
    W.pick('t-all', 'openvino:gpu', 'use-m1'); await flush();
    W.$('t-save-btns').firstChild.click(); await flush();
    same([...W.last()], [['profile', 'openvino:gpu|0.42|m1'], ['use', 'openvino:gpu|m1']]);
  }
  { // The card of a result that is no configured model: no Run on.
    const W = await open({search: '?model=m1%2Bserved&device=ort:cpu', tune: {savable: false, notSavable: NO}});
    assert.ok(!/Run m1/.test(W.$('t-save').textContent), W.$('t-save').textContent);
    assert.ok(W.$('t-save-btns').firstChild.disabled);
    assert.ok(W.$('t-save-line').textContent.includes(NO));
  }
  { // The device the model is set to, picked again, is no change; Undo ends a choice too.
    const W = await open({answer: {success: true, message: 'Saved.', undo: [['use', 'openvino:gpu|m1']]}});
    const all = async () => { W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush(); return W.last().getAll('use'); };
    W.pick('t-all', 'openvino:gpu', 'use-m1'); await flush();
    same(await all(), [], 'it is set to it already');
    W.pick('t-all', 'ort:cpu', 'use-m1'); await flush();
    same(await all(), ['ort:cpu|m1']);
    W.config(config('ort:cpu')); await flush();
    W.pick('t-all', 'openvino:gpu', 'use-m1'); await flush();
    const polls = W.polls, undo = W.$('t-result').all().filter(e => e.tagName === 'BUTTON' && e.textContent === 'Undo')[0];
    undo.click(); await flush();
    same([...W.last()], [['use', 'openvino:gpu|m1']]);
    assert.strictEqual(W.polls, polls + 1, 'the config is read again after Undo');
    W.config(config('openvino:gpu')); await flush();
    same(await all(), [], 'the choice before Undo is not saved again');
    W.config(config('ort:cpu')); await flush(); // set elsewhere: the page has no wish of its own
    same(await all(), []);
  }
  { // One Save all at a time: the answer of a second would take the Undo of the first away. An Undo
    // that failed can be pressed again.
    const W = await open({hold: true});
    const sent = () => W.reqs.filter(r => /apply-profiles/.test(r.url)), undo = () => W.$('t-result').all().filter(e => e.tagName === 'BUTTON' && e.textContent === 'Undo')[0];
    W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush();
    assert.ok(sent().length === 1 && W.$('t-save-all').disabled && W.$('t-save-conf').disabled, 'both rest');
    sent()[0].respond({success: true, message: 'Saved.', undo: [['use', 'openvino:gpu|m1']]}); await flush();
    assert.ok(!W.$('t-save-all').disabled && !W.$('t-save-conf').disabled);
    undo().click(); await flush();
    assert.ok(W.$('t-save-all').disabled && W.$('t-save-conf').disabled, 'both rest while the Undo runs');
    sent()[1].respond({success: false, message: 'Busy.'}); await flush();
    assert.ok(/Busy\. Try again\./.test(W.$('t-result').textContent) && !undo().disabled, W.$('t-result').textContent);
    undo().click(); await flush();
    sent()[2].respond({success: true, undo: []}); await flush();
    assert.ok(/Undone/.test(W.$('t-result').textContent) && !undo() && !W.$('t-save-all').disabled, W.$('t-result').textContent);
  }
  { // Chosen again while the save was under way: that one is still a choice.
    const W = await open({hold: true, two: true});
    W.pick('t-all', 'ort:cpu', 'use-m1'); await flush();
    W.$('t-save-all').click(); await flush(); W.$('t-all-skip').click(); await flush();
    W.pick('t-all', 'openvino:gpu', 'use-m1'); await flush();
    W.reqs.filter(r => /apply-profiles/.test(r.url))[0].respond({success: true, message: 'Saved.', undo: []}); await flush();
    W.config(config('ort:cpu')); await flush();
    same(W.rows().slice(0, 2).map(r => r.radio.checked), [true, false]);
  }
  { // A chosen device that the table of these images does not show is named, never posted.
    const W = await open({two: true});
    W.pick('t-all', 'ort:cpu', 'use-m1'); await flush();
    W.$('t-set').choose('b'); await flush();
    assert.strictEqual(W.rows().length, 2, 'the table of b');
    W.$('t-save-all').click(); await flush(); W.$('t-all-yes').click(); await flush();
    same([...W.last()], [['profile', 'openvino:gpu|0.52|m1'], ['profile', 'ort:cpu|0.54|m2']]);
    assert.ok(/Not saved: ort:cpu as the device of m1 \(not measured on these images\)\./.test(W.$('t-result').textContent), W.$('t-result').textContent);
    // The same for one chosen on the card.
    const V = await open({two: true, search: '?set=b'});
    V.pick('t-save', 'ort:cpu', 't-runon'); await flush();
    V.$('t-save-all').click(); await flush(); V.$('t-all-skip').click(); await flush();
    same([...V.last()], [['profile', 'ort:cpu|0.54|m2']]);
    assert.ok(/ort:cpu as the device of m1/.test(V.$('t-result').textContent), V.$('t-result').textContent);
  }
  { // A model removed while the page is open is left out; the others are saved.
    const W = await open({two: true});
    W.pick('t-all', 'ort:cpu', 'use-m1'); await flush();
    const left = config('openvino:gpu'); left.models = left.models.filter(m => m.name === 'm2');
    W.config(left); await flush();
    W.$('t-save-all').click(); await flush(); W.$('t-all-yes').click(); await flush();
    same([...W.last()], [['profile', 'ort:cpu|0.44|m2']]);
    assert.ok(/m1 on openvino:gpu \(not savable: this model is no longer in the config\)/.test(W.$('t-result').textContent), W.$('t-result').textContent);
  }
  { // "Save them too?" is about the table it was asked from: another set, device or table ends it,
    // and its answer saves what it asked about.
    const W = await open({two: true}), box = W.$('t-all-confirm');
    const ask = async () => { W.$('t-save-all').click(); await flush(); assert.ok(!box.hidden && /m2 on ort:cpu/.test(W.$('t-all-confirm-text').textContent)); };
    await ask(); W.pick('t-all', 'ort:cpu', 'use-m1'); assert.ok(box.hidden, 'a device in the table');
    await ask(); W.pick('t-save', 'openvino:gpu', 't-runon'); assert.ok(box.hidden, 'a device on the card');
    await ask(); W.config(config('ort:cpu')); assert.ok(box.hidden, 'the table drawn again');
    W.config(config('openvino:gpu')); await flush();
    await ask(); const yes = W.$('t-all-yes').onclick;
    W.$('t-set').choose('b'); assert.ok(box.hidden, 'at once, not when the table is in');
    await flush();
    yes(); await flush(); // the last question's own plan, whatever the page shows now
    same([...W.last()], [['profile', 'openvino:gpu|0.42|m1'], ['profile', 'ort:cpu|0.43|m1'], ['profile', 'ort:cpu|0.44|m2']]);
  }
  { // The card's question stays while the page learns something new, and the card follows after it.
    const W = await open({two: true, tune: {confirm: true, lowConfidence: 'few objects'}}), conf = W.$('t-save-confirm');
    const button = t => conf.all().filter(e => e.tagName === 'BUTTON' && e.textContent === t)[0];
    assert.ok(conf.hidden);
    W.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(!conf.hidden && /Save 0\.42 anyway\?/.test(conf.textContent), conf.textContent);
    W.config(config('ort:cpu')); await flush();
    assert.ok(!conf.hidden && button('Save anyway'), 'still open');
    const set = () => W.$('t-save').all().filter(e => e.tagName === 'INPUT' && e.checked).map(e => e.attrs.value);
    same(set(), ['openvino:gpu'], 'the card waits');
    button('Cancel').click(); await flush();
    assert.ok(conf.hidden);
    same(set(), ['ort:cpu'], 'then shows it');
    W.$('t-save-btns').firstChild.click(); await flush(); button('Save anyway').click(); await flush();
    same([...W.last()], [['profile', 'openvino:gpu|0.42|m1']]);
  }
  { // P17: a suggestion on images the model trained on asks first; a value of the slider does not,
    // and with too little data beside it one question gives both reasons.
    const W = await open({tune: {trainedOn: TRAINED}}), conf = W.$('t-save-confirm');
    const save = async () => { W.$('t-save-btns').firstChild.click(); await flush(); };
    const answer = async t => { conf.all().filter(e => e.tagName === 'BUTTON' && e.textContent === t)[0].click(); await flush(); };
    assert.ok(/The model was trained on images/.test(W.$('t-side').textContent), W.$('t-side').textContent);
    assert.ok(!/ow confidence/.test(W.$('t-save').textContent), W.$('t-save').textContent);
    await save();
    assert.ok(!conf.hidden, 'asks');
    assert.strictEqual(conf.all().filter(e => e.tagName === 'P')[0].textContent, 'The model was trained on images this threshold was picked on, so it may not fit new ones. Save 0.42 anyway?');
    assert.strictEqual(W.posts().length, 0, 'nothing posted yet');
    await answer('Cancel');
    assert.ok(conf.hidden && W.posts().length === 0);
    await save(); await answer('Save anyway');
    same([...W.last()], [['profile', 'openvino:gpu|0.42|m1']]);
    W.$('t-slider').value = '10'; W.$('t-slider').dispatch('input'); await flush();
    await save();
    assert.ok(conf.hidden, 'a value of my own');
    same([...W.last()], [['profile', 'openvino:gpu|0.10|m1']]);
    // A question left open is over once another value is saved: its button would save the old one.
    const O = await open({tune: {trainedOn: TRAINED}});
    O.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(!O.$('t-save-confirm').hidden, 'asks');
    O.$('t-slider').value = '10'; O.$('t-slider').dispatch('input'); await flush();
    O.$('t-save-btns').firstChild.click(); await flush();
    same([...O.last()], [['profile', 'openvino:gpu|0.10|m1']]);
    assert.ok(O.$('t-save-confirm').hidden, 'the old question is gone');
    // The answer of an earlier save does not close a question it was not about.
    const H = await open({hold: true, tune: {trainedOn: TRAINED}});
    const sent = () => H.reqs.filter(r => /apply-profiles/.test(r.url)), press = async () => { H.$('t-save-btns').firstChild.click(); await flush(); };
    H.$('t-slider').value = '10'; H.$('t-slider').dispatch('input'); await press();
    H.config(config('ort:cpu')); await flush();
    H.$('t-slider').value = '42'; H.$('t-slider').dispatch('input'); await press();
    H.config(config('openvino:gpu')); await flush();
    assert.ok(!H.$('t-save-confirm').hidden && sent().length === 1, 'asks while the first save is under way');
    sent()[0].respond({success: true, message: 'Saved.', undo: []}); await flush();
    assert.ok(!H.$('t-save-confirm').hidden, 'still asks');
    const L = await open({tune: {trainedOn: TRAINED, confirm: true, lowConfidence: 'low confidence: few objects.'}});
    L.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(/^Low confidence: few objects\. The model was trained on .* new ones\. Save 0\.42 anyway\?/.test(L.$('t-save-confirm').textContent), L.$('t-save-confirm').textContent);
  }
  { // A tried goal: every request is for it; the answer names it only for a suggestion that
    // changed something.
    const changes = {profiles: [{model: 'm1', device: 'openvino:gpu', from: 0.5, to: 0.42}], devices: []};
    const W = await open({search: '?goal=f2', answer: {success: true, message: 'Saved.', undo: [], changes}});
    const asked = W.reqs.filter(r => /\/(compare|tune)(\/images)?\?/.test(r.url));
    assert.ok(asked.length >= 3, 'compare, tune and the strips');
    asked.forEach(r => assert.strictEqual(q(r, 'goal'), 'f2', r.url));
    W.$('t-save-conf').click(); await flush(); W.$('t-all-skip').click(); await flush();
    assert.ok(/Picked for the goal you are trying \(Balanced \(F1\)\), which is not saved/.test(W.$('t-result').textContent), W.$('t-result').textContent);
    W.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(/Picked for the goal you are trying/.test(W.$('t-save-bar').textContent), W.$('t-save-bar').textContent);
    W.$('t-slider').value = '10'; W.$('t-slider').dispatch('input'); await flush();
    W.$('t-save-btns').firstChild.click(); await flush();
    same([...W.last()], [['profile', 'openvino:gpu|0.10|m1']]);
    assert.ok(/Saved\./.test(W.$('t-save-bar').textContent) && !/trying/.test(W.$('t-save-bar').textContent), 'a value of my own: ' + W.$('t-save-bar').textContent);
    const N = await open({search: '?goal=f2', answer: {success: true, message: 'Nothing changed.', undo: [], changes: {profiles: [], devices: []}}});
    N.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(/Nothing changed\./.test(N.$('t-save-bar').textContent) && !/trying/.test(N.$('t-save-bar').textContent), N.$('t-save-bar').textContent);
  }
  { // Suggestions of results of another machine: the save says so, that of a value of my own does not.
    const changes = {profiles: [{model: 'm1', device: 'openvino:gpu', from: 0.5, to: 0.42}], devices: []};
    const NOTE = 'Note: the stored results were measured on other hardware (x).';
    const W = await open({picksNote: NOTE, answer: {success: true, message: 'Saved.', undo: [], changes}});
    W.$('t-save-conf').click(); await flush(); W.$('t-all-skip').click(); await flush();
    assert.ok(W.$('t-result').textContent.includes('Saved. ' + NOTE), W.$('t-result').textContent);
    W.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(W.$('t-save-bar').textContent.includes(NOTE), W.$('t-save-bar').textContent);
    W.$('t-slider').value = '10'; W.$('t-slider').dispatch('input'); await flush();
    W.$('t-save-btns').firstChild.click(); await flush();
    assert.ok(/Saved\./.test(W.$('t-save-bar').textContent) && !W.$('t-save-bar').textContent.includes(NOTE), W.$('t-save-bar').textContent);
  }
  { // W4: the classes the pick counts, and a saved value the grid does not hold is still saved.
    const W = await open({tune: {saved: {threshold: 0.03, source: 'model'}, classesNote: "Counted: person, car: this model's own classes."}});
    const side = W.$('t-side').textContent;
    assert.ok(side.includes("Counted: person, car: this model's own classes."), side);
    assert.ok(!/nothing saved/.test(side) && /no figure at the saved 0\.03/.test(side), side);
    const N = await open({tune: {saved: null}});
    assert.ok(/nothing saved for this device/.test(N.$('t-side').textContent));
  }
  { // A target met on the frames of the pick itself is not said to be met on others.
    const target = {met: true, text: 'met (95% bound 0.91)'};
    for (const [folds, end] of [[0, 'on the frames it was picked on.'], [5, 'on frames the pick never saw.']]) {
      const side = (await open({tune: {target, folds}})).$('t-side').textContent;
      assert.ok(side.includes('Target met (95% bound 0.91) ' + end), side);
    }
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// P4: the Goal dialog saves the goal and the grade's accuracy weight in one request: "Nothing
/// changed" on a refusal is true, and a goal is never saved without its weight.
#[test]
fn the_goal_dialog_saves_the_goal_and_its_weight_at_once() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  let answer = {json: {success: false, message: 'accuracy_weight: must be between 0 and 1.'}, status: 400};
  const W = page({path: '/benchmark/compare', step: 'compare', route: req => /only=run/.test(req.url) ? {json: runAnswer(false)} : /\/goal$/.test(req.url) ? answer : {json: {success: true}}});
  const D = W.$('goal-dlg').dataset; D.optimize = 'grade'; D.weight = '0.60'; D.classes = 'person';
  const gone = [];
  W.load('bench-core.js'); W.load('bench-shell.js');
  W.ctx.PrismPoll.navigate = u => gone.push(u);
  await flush();
  const posts = () => W.reqs.filter(r => r.method === 'POST');
  W.$('goal-chip').click(); await flush();
  W.$('goal-weight').value = '0.8';
  W.$('goal-save').click(); await flush();
  same(posts().map(r => r.url), ['/v1/benchmark/goal']);
  const sent = new URLSearchParams(posts()[0].sent);
  assert.strictEqual(sent.get('optimize_for'), 'grade');
  assert.strictEqual(sent.get('accuracy_weight'), '0.8');
  assert.ok(/must be between 0 and 1\. Nothing changed\./.test(W.$('goal-err').textContent), W.$('goal-err').textContent);
  assert.strictEqual(gone.length, 0);
  answer = {json: {success: true}};
  W.$('goal-save').click(); await flush();
  same(posts().map(r => r.url), ['/v1/benchmark/goal', '/v1/benchmark/goal']);
  assert.strictEqual(gone.length, 1, 'the page opens again on the saved goal');
  assert.strictEqual(W.$('bn-shell-msg').textContent, 'Goal saved.');
  // What the server adds is said, also by the page that opens then, once.
  const store = {}, text = 'Goal saved. The saved results were not re-ranked.';
  const opened = () => {
    const P = page({path: '/benchmark/compare', step: 'compare', route: req => /only=run/.test(req.url) ? {json: runAnswer(false)} : {json: {success: true, message: text}}});
    P.ctx.sessionStorage = {getItem: k => k in store ? store[k] : null, setItem(k, v) { store[k] = String(v); }, removeItem(k) { delete store[k]; }};
    P.load('bench-core.js'); P.load('bench-shell.js'); P.ctx.PrismPoll.navigate = () => {};
    return P;
  };
  const A = opened(); await flush();
  assert.strictEqual(A.$('bn-shell-msg').textContent, '');
  A.$('goal-chip').click(); await flush(); A.$('goal-save').click(); await flush();
  assert.strictEqual(A.$('bn-shell-msg').textContent, text);
  assert.strictEqual(opened().$('bn-shell-msg').textContent, text);
  assert.strictEqual(opened().$('bn-shell-msg').textContent, '', 'once');
  // The weight as it was: not sent.
  W.$('goal-weight').value = '0.6';
  W.$('goal-save').disabled = false;
  W.$('goal-save').click(); await flush();
  assert.strictEqual(new URLSearchParams(posts()[2].sent).get('accuracy_weight'), null);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// F4, F5, F7 on Images: frames of the set before never show after a set change; an abort is no
/// error; a later success clears the error; a failed "disagrees with" leaves no skeleton.
#[test]
fn images_latest_choice_wins() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const goal = {metric: 'F1', optimizeFor: 'f1', summary: 'F1'};
  const cmp = set => ({success: true, compare: {goal, sets: ['a', 'b'].map(id => ({id, title: id, frames: 5})), set: {id: set},
    rows: [{model: 'm1', device: 'ort:cpu', confidence: 0.5}, {model: 'm2', device: 'ort:cpu', confidence: 0.4}]}});
  const frames = (set, names) => ({success: true, images: {total: names.length, cameras: [], frames: names.map(n => ({set, file: n + '.jpg', width: 100, height: 50, gt: [], preds: []}))}});
  const imgs = W => W.reqs.filter(r => /tune\/images/.test(r.url));
  const cmps = W => W.reqs.filter(r => /\/v1\/benchmark\/compare/.test(r.url));
  const shown = W => W.$('i-grid').all().filter(e => e.tagName === 'BUTTON').map(e => e.textContent);
  {
    const W = benchPage({path: '/benchmark/images', step: 'images', route: () => ({hold: true})}, ['bench-frames.js', 'bench-images.js']);
    await flush();
    cmps(W)[0].respond(cmp('a')); await flush();
    const a = imgs(W)[0]; assert.strictEqual(q(a, 'set'), 'a');
    // Set b while a's frames load: a's answer never shows.
    W.$('i-set').choose('b'); await flush();
    a.respond(frames('a', ['a1'])); await flush();
    assert.ok(shown(W).indexOf('a1.jpg') < 0, 'set a\'s late frames never show under set b: ' + JSON.stringify(shown(W)));
    cmps(W)[1].respond(cmp('b')); await flush();
    const b = imgs(W)[imgs(W).length - 1]; assert.strictEqual(q(b, 'set'), 'b');
    b.respond(frames('b', ['b1', 'b2'])); await flush();
    same(shown(W), ['b1.jpg', 'b2.jpg'], 'b\'s frames only');
    // A kind whose body is still read, replaced by another: no error; a failure, then a success: the error goes.
    W.$('i-kind').choose('fa'); await flush(); const fa = imgs(W)[imgs(W).length - 1]; fa.headers(200); await flush();
    W.$('i-kind').choose('all'); await flush(); const all = imgs(W)[imgs(W).length - 1];
    assert.ok(W.$('i-error').hidden, 'an abort is no error: ' + W.$('i-error').textContent);
    all.respond({success: false, message: 'Disk error.'}, 500); await flush();
    assert.ok(!W.$('i-error').hidden && /Disk error/.test(W.$('i-error').textContent));
    W.$('i-scene').choose('day'); await flush();
    imgs(W)[imgs(W).length - 1].respond(frames('b', ['b3'])); await flush();
    assert.ok(W.$('i-error').hidden, 'a later success clears the error');
    same(shown(W), ['b3.jpg']);
  }
  { // F7: "disagrees with" fails on the first load: the error, no skeleton.
    const W = benchPage({path: '/benchmark/images', search: '?kind=dis', step: 'images', route: req => /tune\/images/.test(req.url) ? {json: {success: false, message: 'Disk error.'}, status: 500} : {hold: true}}, ['bench-frames.js', 'bench-images.js']);
    W.$('i-kind').value = 'dis';
    await flush();
    cmps(W)[0].respond(cmp('a')); await flush();
    assert.ok(/Disk error/.test(W.$('i-error').textContent), 'the error shows');
    assert.ok(!W.$('i-grid').has('bn-skel'), 'no skeleton after a failed load');
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// F2, F5, F7 on History: the delete question goes when the model or A / B changes and its yes
/// deletes the run it asked about (never another model's run of the same id); the latest A / B
/// choice's comparison shows; a failed load leaves no skeleton and a later success clears it.
#[test]
fn history_delete_asks_about_one_run() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const run = (id, ts) => ({run_id: id, timestamp: ts, devices: [{device: 'ort:cpu', total_p95_ms: 100}], settings: {datasets: ['coco'], images: 10}});
  const hist = {success: true, models: {A: [run('r2', '2026-11-02T10:00:00Z'), run('r1', '2026-11-01T10:00:00Z')], B: [run('r2', '2026-11-03T10:00:00Z'), run('r0', '2026-10-01T10:00:00Z')]}, comparability: {}};
  const changes = s => ({success: true, changes: {summary: s, comparable: true, metrics: [{metric: 'f1', device: 'ort:cpu', before: 0.5, after: 0.6, verdict: 'better', why: s}]}});
  const W = benchPage({path: '/benchmark/history', search: '?model=A', step: 'history', route: req => {
    if (/history\/compare/.test(req.url)) return {hold: true};
    if (/history\/delete/.test(req.url)) return {json: {success: true, message: 'Deleted.'}};
    if (/\/v1\/benchmark\/history/.test(req.url)) return {json: hist};
    return {hold: true};
  }}, ['bench-history.js']);
  await flush();
  const deletes = () => W.reqs.filter(r => /history\/delete/.test(r.url));
  // Delete sits in the row's menu (the summary names the run).
  const delButton = ts => { const s = W.created.filter(e => e.tagName === 'SUMMARY' && (e.getAttribute('aria-label') || '').indexOf(ts) >= 0).pop(); return s.parentNode.querySelector('button'); };
  assert.strictEqual(delButton('2026-11-02').textContent, 'Delete run…');
  assert.ok(delButton('2026-11-02').parentNode.parentNode.className.indexOf('in-place') >= 0, 'the menu opens in place');
  // No run has a goal value: that column is left out; p95 stays.
  const heads = W.created.filter(e => e.tagName === 'TH' && e.isConnected && e.parentNode && e.parentNode.parentNode && e.parentNode.parentNode.parentNode === W.$('h-runs')).map(e => e.textContent);
  assert.ok(!heads.some(h => /Goal/.test(h)) && heads.indexOf('p95 (ort:cpu)') >= 0, 'columns: ' + JSON.stringify(heads));
  // The A / B options name the devices first, then the images.
  assert.ok(W.$('h-a').children.some(o => /^ort:cpu · .* · coco \(10 images\)$/.test(o.textContent)), 'A options: ' + W.$('h-a').children.map(o => o.textContent).join(' | '));
  // F2: Delete A's r2, then switch to model B before answering: the box goes, and its yes still
  // means A's r2 (never B's run with the same id).
  delButton('2026-11-02').click();
  assert.strictEqual(W.$('h-confirm').hidden, false, 'asked');
  W.$('h-model').choose('B'); await flush();
  assert.strictEqual(W.$('h-confirm').hidden, true, 'the question goes when the model changes');
  W.$('h-confirm-yes').onclick && W.$('h-confirm-yes').onclick(); await flush();
  assert.ok(deletes().every(r => /model=A/.test(r.sent) && /run_id=r2/.test(r.sent)), 'only ever A\'s r2: ' + JSON.stringify(deletes().map(r => r.sent)));
  // The A / B change hides it too.
  W.$('h-model').choose('A'); await flush();
  delButton('2026-11-02').click();
  W.$('h-a').choose('r1'); await flush();
  assert.strictEqual(W.$('h-confirm').hidden, true, 'the question goes when A changes');
  // F5: two A / B choices in a row; the first answers last: the table is the second's.
  const cmpReqs = () => W.reqs.filter(r => /history\/compare/.test(r.url));
  W.$('h-a').choose('r2'); await flush(); const first = cmpReqs()[cmpReqs().length - 1];
  W.$('h-b').choose('r2'); W.$('h-b').choose('r1'); await flush(); const second = cmpReqs()[cmpReqs().length - 1];
  assert.notStrictEqual(first, second);
  second.respond(changes('second')); await flush();
  first.respond(changes('first')); await flush();
  assert.ok(/second/.test(W.$('h-ab-summary').textContent), 'the latest choice\'s answer: ' + W.$('h-ab-summary').textContent);
  { // F7: a failed load: the error, no skeleton; a later success hides the error.
    let fail = true;
    const V = benchPage({path: '/benchmark/history', step: 'history', route: req => /\/v1\/benchmark\/history$/.test(req.url) ? (fail ? {json: {success: false, message: 'Damaged history.'}, status: 500} : {json: hist}) : {hold: true}}, []);
    V.skel('h-runs');
    V.load('bench-history.js'); await flush();
    assert.ok(!V.$('h-error').hidden && /Damaged/.test(V.$('h-error').textContent), 'the error shows');
    assert.ok(!V.$('h-runs').has('bn-skel'), 'no skeleton after a failed load');
    fail = false; V.ctx.BenchShell.viewChanged('run'); await flush();
    assert.ok(V.$('h-error').hidden, 'a later success hides the error');
    // No `?model=` and no default with runs: the model with the newest run (B's 2026-11-03).
    assert.strictEqual(V.$('h-model').children.filter(o => o.selected).map(o => o.textContent).join(), 'B');
  }
  { // The default model when the answer names one, over the newest run.
    const D = benchPage({path: '/benchmark/history', step: 'history', route: req => /\/v1\/benchmark\/history$/.test(req.url) ? {json: Object.assign({defaultModel: 'A'}, hist)} : {hold: true}}, ['bench-history.js']);
    await flush();
    assert.strictEqual(D.$('h-model').children.filter(o => o.selected).map(o => o.textContent).join(), 'A');
  }
  { // A / B open on the server's pair (the newest that compares), not the two newest runs; two
    // runs that do not compare say why with no empty table under it.
    const C = Object.assign({}, hist, {models: {C: [run('r3', '2026-11-03T10:00:00Z'), run('r2', '2026-11-02T10:00:00Z'), run('r1', '2026-11-01T10:00:00Z')]}, pairs: {C: {a: 'r2', b: 'r1'}}});
    const P = benchPage({path: '/benchmark/history', search: '?model=C', step: 'history', route: req => /history\/compare/.test(req.url) ? {hold: true} : /\/v1\/benchmark\/history$/.test(req.url) ? {json: C} : {hold: true}}, ['bench-history.js']);
    await flush();
    const picked = id => P.$(id).children.filter(o => o.selected).map(o => o.textContent).join();
    assert.ok(/2026-11-02/.test(picked('h-a')) && /2026-11-01/.test(picked('h-b')), 'A / B: ' + picked('h-a') + ' / ' + picked('h-b'));
    const asks = P.reqs.filter(r => /history\/compare/.test(r.url));
    assert.ok(/a=r1&b=r2/.test(asks[asks.length - 1].url), asks[asks.length - 1].url);
    asks[asks.length - 1].respond({success: true, changes: {comparable: false, reasons: ['different datasets: coco -> bmd'], metrics: []}}); await flush();
    assert.ok(/Not comparable with the earlier run: different datasets/.test(P.$('h-ab-summary').textContent), P.$('h-ab-summary').textContent);
    assert.strictEqual(P.$('h-ab').children.length, 0, 'no empty table');
    assert.strictEqual(P.$('h-ab').hidden, true, 'nor its frame');
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// "Latest request wins": a newer begin() aborts the one before, whose answer (and any aborted
/// one, or a list with one) never wins; the winner ends the ticket; no AbortController still goes
/// by the order; stop() aborts the one in flight. `PrismPoll.latest` (live.js), the one the
/// Benchmark pages, the Train tabs (through `TrainArea.latest`) and the Browse dialog use.
#[test]
fn the_latest_request_wins() {
    if !have_node() {
        return;
    }
    let name = "PrismPoll.latest";
    let expr = r#"(function () {
          var made = [];
          var mk = function () { var c = {aborted: false, signal: {n: made.length}, abort: function () { c.aborted = true; }}; made.push(c); return c; };
          var L = PrismPoll.latest(mk), a = L.begin(), b = L.begin(), out = {};
          out.replaced = [made[0].aborted, made[1].aborted, a.current(), b.current(), b.init.signal === made[1].signal];
          out.wins = [a.wins({success: true}), L.busy(), b.wins({success: true}), L.busy(), b.wins({success: true})];
          var c = L.begin(); out.aborted = [c.wins({success: false, aborted: true}), L.busy()];
          var d = L.begin(); out.lists = [d.wins([{success: true}, {aborted: true}])];
          var e = L.begin(); out.lists.push(e.wins([{success: true}, {success: false}]));
          var z = L.begin(); L.stop(); out.stopped = [made[made.length - 1].aborted, z.wins({success: true}), L.busy()];
          var N = PrismPoll.latest(function () { return null; }), x = N.begin(), y = N.begin();
          out.plain = [JSON.stringify(x.init), x.wins({success: true}), y.wins({success: true})];
          out.noController = JSON.stringify(PrismPoll.latest().begin().init);
          var s = L.begin(), s2 = L.begin(); out.current = [s.current(), s2.current()];
          L.stop(); out.current.push(s2.current());
          return out;
        })()"#;
    let v = eval(expr);
    assert_eq!(
        v["current"],
        json!([false, true, false]),
        "{name}: current()"
    );
    assert_eq!(v["replaced"], json!([true, false, false, true, true]));
    assert_eq!(
        v["wins"],
        json!([false, true, true, false, false]),
        "the replaced one never wins; the winner ends its ticket"
    );
    assert_eq!(
        v["aborted"],
        json!([false, false]),
        "an aborted answer ends it, unshown"
    );
    assert_eq!(
        v["lists"],
        json!([false, true]),
        "a list wins only with no abort in it"
    );
    assert_eq!(v["stopped"], json!([true, false, false]));
    assert_eq!(
        v["plain"],
        json!(["{}", false, true]),
        "without a controller the order decides"
    );
    assert_eq!(
        v["noController"], "{}",
        "no AbortController here (node's vm context)"
    );
}

/// The frame dialog's labels render at 13 CSS px whatever the frame's size and the screen's:
/// the size is in image pixels for the fitted scale ("meet"), the halo 3 px and the gap 4 px;
/// unmeasured, about 1/32 of the shorter side (at least 12).
#[test]
fn the_frame_labels_keep_their_size_on_screen() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"[[1920, 1080, 990, 556.875], [1920, 1080, 342, 192.375], [1000, 1000, 800, 450], [1920, 1080, 0, 0], [640, 360, 0, 0], [1920, 1080, 342, 192.375, 16]].map(function (a) {
          var z = BC.labelSize(a[0], a[1], a[2], a[3], a[4]);
          var r = function (x) { return Math.round(x * 1000) / 1000; };
          return z.scale ? [r(z.size * z.scale), r(z.halo * z.scale), r(z.gap * z.scale), r(z.scale)] : [z.size, r(z.halo), z.scale];
        })"#,
    );
    assert_eq!(
        v[0],
        json!([13, 3, 4, 0.516]),
        "1920 x 1080 at 1440 px wide"
    );
    assert_eq!(
        v[1],
        json!([13, 3, 4, 0.178]),
        "1920 x 1080 on a 390 px phone"
    );
    assert_eq!(
        v[2],
        json!([13, 3, 4, 0.45]),
        "a square frame letterboxed: the height fits"
    );
    assert_eq!(v[3], json!([34, 7.846, 0]), "unmeasured: 1080 / 32");
    assert_eq!(v[4], json!([12, 2.769, 0]), "at least 12");
    assert_eq!(v[5], json!([16, 3.692, 4.923, 0.178]), "another size");
}

/// Train -> Models landed on `#run-<id>` (the strip's "Make it the default"): that run's Details
/// open and its Use as default button is scrolled into the middle; another hash or none leaves
/// the page alone.
#[test]
fn a_link_to_a_run_opens_its_details_and_shows_its_button() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  const run = (hash) => {
    const scrolled = [];
    let details = null, button = null;
    const W = page({path: '/train/models', strict: true,
      qs: (sel) => /details\.tr-charts\[data-run="run1"\]/.test(sel) ? details : null,
      route: () => ({hold: true})});
    details = new W.El('details');
    const row = W.$('run-run1');
    button = new W.El('button');
    row.querySelector = (sel) => sel === 'form[data-switch] button' ? button : null;
    button.scrollIntoView = (o) => scrolled.push(['button', o && o.block]);
    row.scrollIntoView = (o) => scrolled.push(['row', o && o.block]);
    W.ctx.location.hash = hash;
    W.load('train-area.js'); W.load('train-models.js');
    return {details, scrolled};
  };
  let r = run('#run-run1');
  assert.ok(r.details.open, 'its Details open');
  same(r.scrolled, [['button', 'center']], 'its button in view');
  r = run('#run-other');
  assert.ok(!r.details.open); same(r.scrolled, []);
  r = run('');
  assert.ok(!r.details.open); same(r.scrolled, []);
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Train -> Models, "Use as default" (assets/train-models.js on the stub page): a low-confidence
/// suggestion (`suggestion.confirm`) asks in the page before the form saves its threshold (the
/// box ticked, or always when the model is the default already), then posts `confirm=1` with
/// `use_threshold=1`; Cancel posts nothing; with enough data nothing is asked.
#[test]
fn the_use_form_confirms_a_low_confidence_threshold() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  // Train -> Models, "Use as default" with a low-confidence suggestion: the form asks in the page
  // and then posts confirm=1 with use_threshold=1; without the tick nothing is asked.
  const preview = (already, confirm) => ({already_default: already, current: 'old', new: 'new', compare: null, trained_on: null,
    classes: {lost: [], unknown: null, gained: [], gained_with_copy: [], current: 'person', new: 'person'},
    rows: [{key: 'confidence_threshold', label: 'Confidence', current: '0.50', new: '0.50', with_copy: '0.50'}],
    copy: {copied: [], not_copied: []},
    suggestion: {threshold: 0.31, device: null, words: 'At 0.31 ...', notes: [], confirm, low_confidence: confirm ? 'low confidence: 3 camera days; 4 are needed.' : undefined}});
  const run = async (already, confirm) => {
    let form, host, row;
    const W = page({path: '/train/models', strict: true,
      qsa: (sel) => sel === 'form[data-switch]' ? [form] : [],
      qs: (sel) => /tr-switch/.test(sel) ? host : null,
      route: req => /switch-preview/.test(req.url) ? {json: preview(already, confirm)} : {hold: true}});
    form = new W.El('form'); form.dataset['switch'] = 'run1';
    host = new W.El('td'); row = new W.El('tr'); row.hidden = true; row.appendChild(host); host.closest = () => row;
    W.load('train-area.js'); W.load('train-models.js'); await flush();
    form.dispatch('submit'); await flush();
    const drawn = host.all().filter(e => e.tagName === 'FORM')[0];
    assert.ok(drawn, 'the preview drew its form');
    return {W, drawn, ask: drawn.all().filter(e => e.getAttribute && e.getAttribute('role') === 'alertdialog')[0],
      button: t => drawn.all().filter(e => e.tagName === 'BUTTON' && e.textContent === t)[0],
      tick: drawn.all().filter(e => e.tagName === 'INPUT' && e.name === 'use_threshold' && e.type === 'checkbox')[0]};
  };
  const has = (fields, k, v) => fields.some(f => f[0] === k && (v === undefined || f[1] === v));
  { // Not the default yet: ticked, the submit asks first; Save anyway posts confirm=1.
    const P = await run(false, true);
    assert.ok(P.ask && P.ask.hidden, 'a hidden question');
    P.drawn.requestSubmit(); assert.strictEqual(P.W.posted.length, 1, 'unticked: no question, no threshold');
    assert.ok(!has(P.W.posted[0], 'use_threshold') && !has(P.W.posted[0], 'confirm'));
    P.tick.checked = true; P.tick.dispatch('change');
    P.drawn.requestSubmit();
    assert.strictEqual(P.W.posted.length, 1, 'ticked: held for the question');
    assert.ok(!P.ask.hidden && /is low confidence: 3 camera days; 4 are needed\. Save it anyway\?/.test(P.ask.textContent) && /3 camera days/.test(P.ask.textContent), 'asks, naming why: ' + P.ask.textContent);
    P.button('Cancel').click(); assert.ok(P.ask.hidden); assert.strictEqual(P.W.posted.length, 1);
    P.drawn.requestSubmit(); P.button('Save anyway').click();
    assert.strictEqual(P.W.posted.length, 2);
    const f = P.W.posted[1];
    assert.ok(has(f, 'use_threshold', '1') && has(f, 'confirm', '1') && has(f, 'id', 'run1'), JSON.stringify(f));
  }
  { // Already the default: the form always saves the threshold, so it always asks.
    const P = await run(true, true);
    P.drawn.requestSubmit(); assert.strictEqual(P.W.posted.length, 0); assert.ok(!P.ask.hidden);
    P.button('Save anyway').click();
    assert.ok(has(P.W.posted[0], 'use_threshold', '1') && has(P.W.posted[0], 'confirm', '1'), JSON.stringify(P.W.posted));
  }
  { // Enough data: no question, no confirm.
    const P = await run(true, false);
    assert.ok(!P.ask, 'no question drawn');
    P.drawn.requestSubmit();
    assert.ok(has(P.W.posted[0], 'use_threshold', '1') && !has(P.W.posted[0], 'confirm'), JSON.stringify(P.W.posted));
  }
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// Compare's headline with ties, from the server's parts: one tie named, several on one device
/// (models listed) or on several (combos listed), the range of the goal metric over them, whom the
/// best is the best of, low confidence. Without ties or parts it is null: the page shows the
/// server's sentence (`eval::tests::the_headline_in_all_its_forms`).
#[test]
fn compare_headline_from_its_parts() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var b = {model: "m", device: "openvino:gpu.0", value: 0.87};
          var t = function (model, device, value) { return {model: model, device: device, value: value}; };
          return [
            BC.headlineText({best: b, ties: [t("n", "ort:cpu", 0.85)], metric: "F2", withinBudget: true, among: "", range: [0.85, 0.87], sameDevice: null}),
            BC.headlineText({best: b, ties: [t("n", "openvino:gpu.0", 0.85), t("o", "openvino:gpu.0", 0.83)], metric: "F2", among: "", range: [0.83, 0.87], sameDevice: "openvino:gpu.0", lowConfidence: true}),
            BC.headlineText({best: b, ties: [t("n", "ort:cpu", 0.85), t("o", "openvino:gpu.0", null)], metric: "F2", among: "", range: [0.85, 0.87], sameDevice: null}),
            BC.headlineText({best: b, ties: [t("n", "openvino:gpu.0", 0.85)], metric: "F2", withinBudget: true, among: "", range: [0.85, 0.87], sameDevice: "openvino:gpu.0", notBurstTested: " 1 of 3 combos was not burst-tested (timed one image at a time only): the best one."}),
            BC.headlineText({best: b, ties: [t("n", "openvino:gpu.0", 0.85), t("o", "openvino:gpu.0", 0.83)], metric: "F2", withinBudget: true, among: " of the combos that are within budget and meet the target", range: [0.83, 0.87], sameDevice: "openvino:gpu.0"}),
            BC.headlineText({best: b, ties: [t("n", "openvino:gpu.0", 0.85)], metric: "F2", among: " of the combos that are not too slow", range: [0.85, 0.87], sameDevice: "openvino:gpu.0"}),
            BC.headlineText({best: b, ties: [t("n", "ort:cpu", 0.9288)], metric: "F2", among: "", range: [0.9288, 0.9312], sameDevice: null}),
            BC.headlineText({best: b, ties: [], metric: "F2", withinBudget: true, among: "", othersWorse: true, range: [0.87, 0.87], sameDevice: "openvino:gpu.0"}),
            BC.headlineText(null)
          ];
        })()"#,
    );
    assert_eq!(
        v,
        json!([
            {"text": "m on openvino:gpu.0 has the best F2 within budget; n on ort:cpu is not clearly different (0.85 to 0.87).", "list": []},
            {"text": "m has the best F2 on openvino:gpu.0; 2 other models there are not clearly different (0.83 to 0.87); low confidence.", "list": ["n 0.85", "o 0.83"]},
            {"text": "m on openvino:gpu.0 has the best F2; 2 other combos are not clearly different (0.85 to 0.87).", "list": ["n on ort:cpu 0.85", "o on openvino:gpu.0"]},
            {"text": "m has the best F2 within budget on openvino:gpu.0; n is not clearly different (0.85 to 0.87). 1 of 3 combos was not burst-tested (timed one image at a time only): the best one.", "list": []},
            {"text": "m on openvino:gpu.0 has the best F2 of the combos that are within budget and meet the target; 2 other models on openvino:gpu.0 are not clearly different (0.83 to 0.87).", "list": ["n 0.85", "o 0.83"]},
            {"text": "m on openvino:gpu.0 has the best F2 of the combos that are not too slow; n on openvino:gpu.0 is not clearly different (0.85 to 0.87).", "list": []},
            {"text": "m on openvino:gpu.0 has the best F2; n on ort:cpu is not clearly different (0.93).", "list": []},
            null,
            null
        ])
    );
}

/// History: the model it opens on (`?model=`, the default model, the newest run), a column with
/// no value, why the trend is empty (and what to do) and the A / B option text (devices first, a
/// phone cuts the end of a long option).
#[test]
fn history_model_columns_and_empty_trend() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var run = function (ts, devs, extra) { var e = {timestamp: ts, devices: devs.map(function (d) { return {device: d}; })}; for (var k in extra || {}) e[k] = extra[k]; return e; };
          var by = {A: [run("2026-11-02T10:00:00Z", ["ort:cpu"])], B: [run("2026-11-03T10:00:00Z", ["openvino:gpu.0"])]};
          var models = ["A", "B"];
          return [
            BC.historyModel(models, by, "a", "B"),
            BC.historyModel(models, by, "gone", "A"),
            BC.historyModel(models, by, "", null),
            BC.historyModel(models, by, "", "notinhistory"),
            BC.historyModel([], {}, "x", "y"),
            BC.blankColumn([null, undefined, NaN]),
            BC.blankColumn([null, 0]),
            BC.blankColumn([]),
            BC.trendEmpty("goal", by.A, "openvino:gpu.0", "A"),
            BC.trendEmpty("goal", by.A, "", "A"),
            BC.trendEmpty("goal", by.A, "ort:cpu", "A"),
            BC.trendEmpty("conf", by.A, "ort:cpu", "A"),
            BC.trendEmpty("p95", by.A, "ort:cpu", "A"),
            BC.runLabel(run("x", ["ort:cpu", "openvino:gpu.0"], {settings: {datasets: ["coco-cctv"], images: 1200}, pinned: true}), "Dec 1 10:00"),
            BC.runLabel(run("x", [], {}), "Dec 1 10:00")
          ];
        })()"#,
    );
    assert_eq!(
        v,
        json!([
            "A", "A", "B", "B", "", true, false, true,
            {"text": "No run of A on openvino:gpu.0 yet.", "action": "run"},
            {"text": "No run of A on any device yet.", "action": "run"},
            {"text": "Its runs on ort:cpu had no labelled images, so there is no goal metric to draw.", "action": "p95"},
            {"text": "Its runs recorded no saved threshold for ort:cpu.", "action": "p95"},
            {"text": "Its runs on ort:cpu recorded no p95.", "action": null},
            "ort:cpu, openvino:gpu.0 · Dec 1 10:00 (pinned) · coco-cctv (1,200 images)",
            "Dec 1 10:00"
        ])
    );
}

/// Tune's counts line (objects and boxes with the frames they are in, the empty frames alerting),
/// its Save bar line (what Save replaces, where the model runs and whether the value applies
/// there) and a model's config entry for the "not enabled" notes (`+served` names its model).
#[test]
fn tune_counts_save_line_and_config_state() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"({
          counts: [BC.countsLine({tp: 120, fn: 23, fp: 77, missFrames: 19, fpFrames: 57, emptyAlerts: 19}, 629),
            BC.countsLine({tp: 5, fn: 1, fp: 1, missFrames: 1, fpFrames: 1, emptyAlerts: 1}, 1),
            BC.countsLine({tp: 4, fn: 0, fp: 0, missFrames: 0, fpFrames: 0, emptyAlerts: 0}, 0),
            BC.countsLine(null, 10)],
          save: [BC.saveLine({savable: false, notSavable: "target not met"}, null),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: {threshold: 0.3, source: "profile"}}, "ort:cpu"),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, "openvino:gpu.0"),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, null),
            BC.saveLine({savable: true, model: "m", device: "openvino:gpu.0", saved: {threshold: 0.25, source: "profile for openvino:gpu.0"}}, "openvino:gpu.0", 0.25),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: {threshold: 0.3, source: "profile"}}, "ort:cpu", 0.35),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, "openvino:gpu", 0.35, "ort:cpu"),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, "ort:cpu", 0.35, "openvino:gpu"),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, null, 0.35, "ort:cpu"),
            BC.saveLine({savable: true, model: "m", device: "ort:cpu", saved: null}, "ort:cpu", 0.35, "ort:cpu")],
          cfg: [BC.configState([{name: "IPcam-general", key: "ipcam-general", enabled: false}], "ipcam-general+served"),
            BC.configState([{name: "a", key: "a", enabled: true}], "A"), BC.configState([{name: "a"}], "b"), BC.configState(null, "a")]
        })"#,
    );
    assert_eq!(
        v["counts"],
        json!([
            "Misses: 23 objects in 19 frames · False alerts: 77 boxes in 57 frames (19 of the 629 empty frames).",
            "Misses: 1 object in 1 frame · False alerts: 1 box in 1 frame (1 of the 1 empty frame).",
            "Misses: none of 4 objects · False alerts: none.",
            ""
        ])
    );
    assert_eq!(
        v["save"],
        json!([
            "target not met",
            "Replaces 0.30 (profile); m runs on ort:cpu.",
            "Nothing saved for ort:cpu yet; m runs on openvino:gpu.0, so it applies only once it runs on ort:cpu.",
            "Nothing saved for ort:cpu yet.",
            "0.25 is already saved (profile for openvino:gpu.0); m runs on openvino:gpu.0.",
            "Replaces 0.30 (profile); m runs on ort:cpu.",
            "Nothing saved for ort:cpu yet; m runs on openvino:gpu, saving moves it to ort:cpu.",
            "Nothing saved for ort:cpu yet; m runs on ort:cpu, saving moves it to openvino:gpu, so it applies only once it runs on ort:cpu.",
            "Nothing saved for ort:cpu yet; saving moves m to ort:cpu.",
            "Nothing saved for ort:cpu yet; m runs on ort:cpu, saving keeps it there."
        ])
    );
    assert_eq!(
        v["cfg"],
        json!([
            {"name": "IPcam-general", "key": "ipcam-general", "enabled": false},
            {"name": "a", "key": "a", "enabled": true},
            null,
            null
        ])
    );
}

/// Compare's note for the default model with no row: named when the table has rows and none is
/// the default (a `+served` row counts as the model, case ignored); nothing without a config, a
/// default or rows.
#[test]
fn compare_names_the_default_model_it_did_not_run() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var models = [{name: "yolo26s", default: false}, {name: "IPcam-general", default: true}];
          return [BC.defaultNotRun(models, [{model: "yolo26s"}]),
            BC.defaultNotRun(models, [{model: "yolo26s"}, {model: "ipcam-general"}]),
            BC.defaultNotRun(models, [{model: "IPcam-general+served"}]),
            BC.defaultNotRun(models, []),
            BC.defaultNotRun([{name: "a"}], [{model: "b"}]),
            BC.defaultNotRun(null, [{model: "b"}])];
        })()"#,
    );
    assert_eq!(v, json!(["IPcam-general", null, null, null, null, null]));
}

/// The texts of the server's newer fields: the shell's "labels changed" banner (frames that
/// differ, the frames it could not read, the server's message when results and labels were saved
/// apart; hidden when nothing differs or it is not known yet), the Re-score result (unreadable
/// files keep their figures), a Compare row against the best, and how a pick was validated
/// (partly in-sample when a fold borrowed the pick on every frame).
#[test]
fn texts_of_labels_rescore_best_and_validation() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"({
          labels: [null, {frames: 0, changed: 0, left: 0, joined: 0}, {frames: 3, changed: 2, left: 1, joined: 0, unknown: 2},
            {frames: 50, stale: true, message: "the labels of Your cameras are not the ones these results were saved with: re-score them"},
            {frames: null, computing: true}, {frames: null, folderMissing: true, message: "gone"}, {frames: 0, unknown: 1}, {frames: 1, joined: 1}].map(BC.labelsText),
          rescored: [BC.rescoredText({frames: 50, runs: 2, needRun: 3, unknown: ["a.jpg", "b.jpg", "c.jpg", "d.jpg"], notRescored: ["m on ort:cpu"]}), BC.rescoredText({frames: 1, runs: 1, unknown: []})],
          best: [null, {value: -0.05, low: -0.08, high: -0.02}, {value: -0.01, low: -0.04, high: 0.02}, {value: -0.03, low: null, high: null}].map(BC.vsBestText),
          cv: [{folds: 0, lowConfidence: "too little"}, {folds: 5, groups: 20, groupUnit: "camera days", set: "cameras", lowConfidence: "low confidence: a fold borrowed", partlyInSample: true, objectiveName: "F1", suggested: {metric: {value: 0.44, low: 0.35, high: 0.5}}},
            {folds: 5, groups: 20, groupUnit: "images", frames: 20, set: "coco", objectiveName: "F1", suggested: {metric: {value: 0.44, low: 0.35, high: 0.5}}}, {folds: 5, groups: 20, frames: 60, set: "own", suggested: {}},
            {folds: 5, groups: 6, groupUnit: "camera days and single images", frames: 9, set: "heldout-n", suggested: {}},
            {folds: 5, groups: 25, groupUnit: "camera days", frames: 25, set: "heldout-m", lowConfidence: "low confidence: one day", objectiveName: "F1", suggested: {metric: {value: 0.44, low: null, high: null}}}].map(BC.cvText),
          facts: [BC.cvFact(0, null), BC.cvFact(5, true), BC.cvFact(5, false)],
          met: [{folds: 0}, {folds: 5, partlyInSample: true}, {folds: 5}].map(BC.targetMetOn)
        })"#,
    );
    assert_eq!(
        v["labels"],
        json!([
            null,
            null,
            "Labels of 3 frames of Your cameras differ from this run's: 2 changed, 1 no longer reviewed. 2 frames could not be read this time; a re-score keeps their figures.",
            "The labels of Your cameras are not the ones these results were saved with: re-score them.",
            null,
            null,
            null,
            "Labels of 1 frame of Your cameras differ from this run's: 1 newly reviewed (a run scores those)."
        ])
    );
    assert_eq!(
        v["met"],
        json!([
            " on the frames it was picked on.",
            ", partly on frames the pick saw.",
            " on frames the pick never saw."
        ])
    );
    assert_eq!(
        v["rescored"],
        json!([
            "Re-scored 50 frames of 2 runs against the current labels. Frames reviewed since the run need a new run. 4 frames could not be read (a.jpg, b.jpg, c.jpg, and 1 more) and keep their old figures; re-score again once they read. Not re-scored (no stored detections): m on ort:cpu.",
            "Re-scored 1 frame of 1 run against the current labels."
        ])
    );
    assert_eq!(
        v["best"],
        json!([
            null,
            "clearly below the best by 0.050 (95% interval of the difference −0.080 to −0.020)",
            "not clearly different from the best: −0.010 (95% interval of the difference −0.040 to +0.020)",
            "−0.030 against the best (no interval: the labelled objects, or the empty frames this goal needs, are on too few camera days or images)"
        ])
    );
    assert_eq!(
        v["cv"],
        json!([
            "In-sample pick: counted on the frames it was picked on.",
            "Checked partly on frames the pick saw (5 rounds over 20 camera days): F1 0.44 ±0.09.",
            "Checked on frames the pick never saw (5 rounds over 20 images): F1 0.44 ±0.09.",
            "Checked on frames the pick never saw (5 rounds over 20 groups of frames).",
            "Checked on frames the pick never saw (5 rounds over 6 camera days and single images).",
            "Checked on frames the pick never saw (5 rounds over 25 camera days): F1 0.44."
        ])
    );
    assert_eq!(
        v["facts"],
        json!([
            "in-sample (too little data)",
            "5 folds, partly in-sample",
            "5 folds"
        ])
    );
}

/// The frame dialog (bench-frames.js on the stub page) places its labels inside the image, clear
/// of each other and each by its box, for boxes at the top edge, side by side and at the right
/// edge (they were all at the top edge, over each other, and past the right edge).
#[test]
fn the_frame_labels_stay_inside_and_apart() {
    if !have_node() {
        return;
    }
    run_page(
        r##"
(async () => {
  // The frame dialog's labels on a 2688 x 1520 frame shown 800 x 450: boxes at the top edge, side
  // by side, and at the right edge. Every label inside the image, none over another, each by its box.
  const W = page({path: '/benchmark/images', step: 'images', route: () => ({hold: true})});
  W.load('bench-core.js'); W.load('bench-frames.js');
  const boxes = [[10, 5, 300, 200, 'person'], [150, 8, 600, 250, 'vehicle'], [2500, 10, 2680, 300, 'truck'], [2600, 600, 2688, 700, 'dog'], [1000, 800, 1200, 1100, 'cat'], [1010, 790, 1190, 1000, 'bird']];
  const f = {set: 's', file: 'a.jpg', width: 2688, height: 1520, gt: boxes.map(b => ({label: b[4], bbox: b.slice(0, 4), ok: false})), preds: []};
  W.ctx.BenchFrames.open(f, {threshold: 0.3}); await flush();
  const texts = W.$('img-big').querySelectorAll('text');
  assert.strictEqual(texts.length, boxes.length, 'one label per box');
  const rects = texts.map((t, i) => {
    const size = parseFloat(t.getAttribute('font-size')), x = parseFloat(t.getAttribute('x')), y = parseFloat(t.getAttribute('y'));
    const w = t.textContent.length * size * 0.6;
    const hh = parseFloat(t.getAttribute('stroke-width')) / 2; return {i, x1: x - hh, x2: x + w + hh, y1: y - size * 0.95 - hh, y2: y + size * 0.25 + hh, size, text: t.textContent};
  });
  rects.forEach(r => {
    assert.ok(r.x1 >= 0 && r.x2 <= 2688 && r.y1 >= 0 && r.y2 <= 1520, 'inside the image: ' + JSON.stringify(r));
    const b = boxes[r.i];
    assert.ok(r.x2 > b[0] && r.x1 < b[2] && r.y2 > b[1] - 2 * r.size && r.y1 < b[3] + 2 * r.size, 'by its box: ' + JSON.stringify([r, b]));
  });
  rects.forEach(a => rects.forEach(b => {
    if (a.i < b.i) assert.ok(!(a.x1 < b.x2 && a.x2 > b.x1 && a.y1 < b.y2 && a.y2 > b.y1), 'labels overlap: ' + JSON.stringify([a, b]));
  }));
  console.log('ok');
})().catch(e => { console.error(e); process.exit(1); });
"##,
    );
}

/// `placeBoxLabels`: above a box with room, inside its top edge at the image's top, shifted left
/// at the right edge (halo included), a line lower inside the box when the spot is taken, below the box when the
/// box is too short, and the first spot inside the image when nothing is free.
#[test]
fn box_labels_clamp_and_avoid_each_other() {
    if !have_node() {
        return;
    }
    let v = eval(
        r#"(function () {
          var o = {w: 1000, h: 500, size: 20, gap: 6};
          var r = function (p) { return [Math.round(p.x1), Math.round(p.y1), Math.round(p.x2), Math.round(p.y2)]; };
          return {
            above: r(BC.placeBoxLabels([{x1: 100, y1: 200, x2: 300, y2: 400, text: "dog", width: 60}], o)[0]),
            top: r(BC.placeBoxLabels([{x1: 100, y1: 2, x2: 300, y2: 400, text: "dog", width: 60}], o)[0]),
            right: r(BC.placeBoxLabels([{x1: 950, y1: 200, x2: 1000, y2: 300, text: "vehicle missed", width: 200}], o)[0]),
            halo: r(BC.placeBoxLabels([{x1: 950, y1: 200, x2: 1000, y2: 300, text: "v", width: 200}], {w: 1000, h: 500, size: 20, gap: 6, halo: 4})[0]),
            estimate: r(BC.placeBoxLabels([{x1: 0, y1: 200, x2: 100, y2: 300, text: "abcde"}], o)[0]),
            pair: BC.placeBoxLabels([{x1: 10, y1: 0, x2: 300, y2: 200, text: "a", width: 150}, {x1: 100, y1: 0, x2: 400, y2: 200, text: "b", width: 150}], o).map(r),
            short: BC.placeBoxLabels([{x1: 10, y1: 0, x2: 300, y2: 30, text: "a", width: 150}, {x1: 20, y1: 0, x2: 300, y2: 30, text: "b", width: 150}], o).map(r),
            full: BC.placeBoxLabels([0, 1, 2, 3, 4].map(function () { return {x1: 0, y1: 0, x2: 200, y2: 26, text: "x", width: 150}; }), {w: 200, h: 52, size: 20, gap: 6}).map(r)
          };
        })()"#,
    );
    assert_eq!(
        v["above"],
        json!([103, 170, 163, 194]),
        "above, a gap over the box"
    );
    assert_eq!(
        v["top"],
        json!([103, 5, 163, 29]),
        "no room above: inside the top edge"
    );
    assert_eq!(
        v["right"],
        json!([800, 170, 1000, 194]),
        "shifted left to end at the right edge"
    );
    assert_eq!(
        v["halo"],
        json!([796, 166, 1000, 194]),
        "the halo stays inside the image and clear of the box"
    );
    assert_eq!(
        v["estimate"],
        json!([3, 170, 63, 194]),
        "unmeasured: 0.6 x size a character"
    );
    assert_eq!(
        v["pair"],
        json!([[13, 3, 163, 27], [103, 30, 253, 54]]),
        "the second a line lower inside its box"
    );
    assert_eq!(
        v["short"],
        json!([[13, 3, 163, 27], [23, 36, 173, 60]]),
        "a short box: below it"
    );
    assert_eq!(
        v["full"][4],
        json!([3, 3, 153, 27]),
        "nothing free: the first spot inside the image"
    );
}
