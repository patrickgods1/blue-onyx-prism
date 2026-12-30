//! Tests of the training poll ([`super`]): what is sent again, what is left out, and that the
//! page's script merges it back to the full history (node).

use super::*;
use crate::training::dataset::SceneFilter;
use crate::training::progress::TrainProgress;
use crate::training::service::RunState;

fn row(epoch: u32, map: f64) -> EpochPoint {
    EpochPoint {
        epoch,
        elapsed_s: f64::from(epoch) * 10.0,
        metrics: [("map".to_string(), map), ("loss".to_string(), 1.0 / map)]
            .into_iter()
            .collect(),
    }
}

fn run_with(id: &str, rows: Vec<EpochPoint>) -> RunRecord {
    let mut r = crate::server::train::runs::tests::record(
        id,
        SceneFilter::default(),
        None,
        RunState::Running,
        None,
    );
    r.log = (0..60).map(|i| format!("line {i}")).collect();
    r.progress = Some(TrainProgress {
        epoch: rows.last().map_or(0, |r| r.epoch),
        losses: vec![1.0; rows.len()],
        history: rows,
        ..TrainProgress::default()
    });
    r
}

/// `runs` (each holding its epochs) as the service shares them: the epochs moved out.
fn shared(runs: Vec<RunRecord>) -> Vec<crate::training::service::Shown> {
    runs.into_iter()
        .map(|mut r| {
            let h = crate::training::service::history::share(&mut r, None);
            (r, h)
        })
        .collect()
}

fn poll(runs: Vec<RunRecord>, have: &str) -> Value {
    answer(
        shared(runs),
        &[],
        true,
        Value::Null,
        Value::from("catalog"),
        Some(&parse_have(have)),
    )
}

/// `have` for what the page holds after `v` (the first run of an answer).
fn have_of(id: &str, v: &Value) -> String {
    let p = &v["runs"][0]["progress"];
    let keys = p["history_keys"].as_array().unwrap();
    let last = p["history"].as_array().unwrap().last().unwrap()["epoch"].clone();
    format!(
        "{id}:{last}:{}:{}",
        keys[0].as_str().unwrap(),
        keys[1].as_str().unwrap()
    )
}

fn epochs(v: &Value) -> Vec<u64> {
    v["runs"][0]["progress"]["history"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["epoch"].as_u64().unwrap())
        .collect()
}

#[test]
fn have_parses_ids_epochs_and_keys_and_skips_what_does_not() {
    let h = parse_have("a-1:3:00000000000000ff:10,,bad,x:y:1:2,b:c:7:a:b");
    assert_eq!(h.len(), 2, "{h:?}");
    assert_eq!(
        h["a-1"],
        Have {
            last_epoch: 3,
            prefix: 255,
            full: 16
        }
    );
    // An id may itself hold a colon: the three fields are taken from the right.
    assert_eq!(h["b:c"].last_epoch, 7);
}

#[test]
fn a_page_with_no_history_gets_all_of_it_and_the_keys() {
    let v = poll(vec![run_with("r", vec![row(1, 0.1), row(2, 0.2)])], "");
    assert_eq!(epochs(&v), [1, 2]);
    let p = &v["runs"][0]["progress"];
    assert!(p.get("history_since").is_none());
    assert!(p.get("losses").is_none());
    assert_eq!(p["history_keys"].as_array().unwrap().len(), 2);
}

#[test]
fn an_unchanged_run_carries_no_rows_and_a_new_epoch_only_itself() {
    let rows = vec![row(1, 0.1), row(2, 0.2), row(3, 0.3)];
    let first = poll(vec![run_with("r", rows.clone())], "");
    let have = have_of("r", &first);
    let same = poll(vec![run_with("r", rows.clone())], &have);
    assert!(epochs(&same).is_empty());
    assert_eq!(same["runs"][0]["progress"]["history_since"], 4);
    assert_eq!(
        same["runs"][0]["progress"]["history_keys"],
        first["runs"][0]["progress"]["history_keys"]
    );
    let mut more = rows.clone();
    more.push(row(4, 0.4));
    let next = poll(vec![run_with("r", more)], &have);
    assert_eq!(epochs(&next), [4]);
    assert_eq!(next["runs"][0]["progress"]["history_since"], 4);
}

#[test]
fn a_changed_last_row_is_sent_again_from_its_epoch() {
    let rows = vec![row(1, 0.1), row(2, 0.2)];
    let have = have_of("r", &poll(vec![run_with("r", rows.clone())], ""));
    let mut changed = rows;
    changed[1].metrics.insert("map50".into(), 0.5);
    changed.push(row(3, 0.3));
    let v = poll(vec![run_with("r", changed)], &have);
    assert_eq!(epochs(&v), [2, 3]);
    assert_eq!(v["runs"][0]["progress"]["history_since"], 2);
}

#[test]
fn a_restart_a_trimmed_start_or_disorder_sends_everything() {
    let rows = vec![row(1, 0.1), row(2, 0.2), row(3, 0.3)];
    let have = have_of("r", &poll(vec![run_with("r", rows.clone())], ""));
    // A new attempt from epoch 1 that reached epoch 3 again with other values.
    let again = vec![row(1, 0.15), row(2, 0.25), row(3, 0.35)];
    let v = poll(vec![run_with("r", again)], &have);
    assert_eq!(epochs(&v), [1, 2, 3]);
    assert!(v["runs"][0]["progress"].get("history_since").is_none());
    // The oldest row dropped: the prefix no longer matches.
    let trimmed = vec![row(2, 0.2), row(3, 0.3), row(4, 0.4)];
    assert_eq!(
        epochs(&poll(vec![run_with("r", trimmed)], &have)),
        [2, 3, 4]
    );
    // Shorter than the page's (no row of its last epoch).
    let shorter = vec![row(1, 0.1)];
    assert_eq!(epochs(&poll(vec![run_with("r", shorter)], &have)), [1]);
    // Rows out of epoch order are never resumed.
    let odd = vec![row(1, 0.1), row(3, 0.3), row(2, 0.2), row(4, 0.4)];
    assert_eq!(epochs(&poll(vec![run_with("r", odd)], &have)).len(), 4);
}

#[test]
fn a_task_keeps_its_log_tail_while_busy_and_never_its_result() {
    use crate::training::task::TaskKind;
    let mut t = TaskRecord {
        id: "t".into(),
        kind: TaskKind::Autolabel,
        title: "Label".into(),
        created: String::new(),
        state: RunState::Running,
        stage: None,
        step: 1,
        steps: 2,
        percent: 50,
        detail: String::new(),
        log: (0..50).map(|i| format!("l{i}")).collect(),
        summary: None,
        result: Some(serde_json::json!({ "frames": 3 })),
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    };
    let v = task_value(&t);
    assert_eq!(v["log"].as_array().unwrap().len(), POLL_LOG_LINES);
    assert_eq!(v["log"][0], "l10");
    assert!(v.get("result").is_none());
    t.state = RunState::Done;
    assert!(task_value(&t).get("log").is_none());
}

/// The answer of a task before the projection (`to_value`, then `result` and `log` taken out):
/// what [`task_value`] must still answer, byte for byte.
fn task_value_before(t: &TaskRecord) -> Value {
    let mut v = serde_json::to_value(t).unwrap();
    let obj = v.as_object_mut().unwrap();
    obj.remove("result");
    if t.state.is_busy() {
        let skip = t.log.len().saturating_sub(POLL_LOG_LINES);
        obj.insert("log".into(), Value::from(t.log[skip..].to_vec()));
    } else {
        obj.remove("log");
    }
    v
}

#[test]
fn the_task_projection_answers_what_the_full_record_did() {
    use crate::training::task::TaskKind;
    for (state, after, uses, opt) in [
        (RunState::Running, None, vec![], None),
        (
            RunState::Paused,
            Some("t0"),
            vec!["gpu".to_string()],
            Some("x"),
        ),
        (RunState::Queued, Some("t0"), vec![], None),
        (
            RunState::Done,
            None,
            vec!["gpu".into(), "dataset".into()],
            Some("y"),
        ),
        (RunState::Failed, None, vec![], Some("z")),
    ] {
        let t = TaskRecord {
            id: "t".into(),
            kind: TaskKind::Refine,
            title: "Check \"x\"".into(),
            created: "2026-11-23T10:00:00Z".into(),
            state,
            stage: opt.map(str::to_string),
            step: 3,
            steps: 7,
            percent: 42,
            detail: "d".into(),
            log: (0..55).map(|i| format!("l{i}")).collect(),
            summary: opt.map(|o| format!("s {o}")),
            result: Some(serde_json::json!({ "frames": [1, 2, 3] })),
            error: opt.map(|o| format!("e {o}")),
            finished: opt.map(str::to_string),
            after: after.map(str::to_string),
            uses,
        };
        let (now, before) = (task_value(&t), task_value_before(&t));
        assert_eq!(now, before, "{state:?}");
        assert_eq!(now.to_string(), before.to_string(), "byte for byte");
    }
}

/// The answer of a run before its epochs were shared: taken out of the record it held them,
/// what [`run_value`] must still answer, byte for byte.
fn run_value_before(mut r: RunRecord, have: Option<&Have>) -> Value {
    let rows = r
        .progress
        .as_mut()
        .map(|p| {
            p.losses.clear();
            std::mem::take(&mut p.history)
        })
        .unwrap_or_default();
    let busy = r.state.is_busy();
    if busy {
        let skip = r.log.len().saturating_sub(POLL_LOG_LINES);
        r.log.drain(..skip);
    }
    let mut v = serde_json::to_value(&r).unwrap();
    let obj = v.as_object_mut().unwrap();
    if !busy {
        obj.remove("log");
    }
    for k in UNREAD_RUN_FIELDS {
        obj.remove(*k);
    }
    if let Some(d) = obj.get_mut("dataset").and_then(Value::as_object_mut) {
        d.retain(|k, _| k == "warnings");
    }
    if let Some(p) = obj.get_mut("progress").and_then(Value::as_object_mut) {
        p.remove("losses");
        let d = digests(&rows);
        let (from, since) = match resume_at(&rows, &d, have) {
            Some((i, since)) => (i, Some(since)),
            None => (0, None),
        };
        p.insert(
            "history".into(),
            serde_json::to_value(&rows[from..]).unwrap(),
        );
        if let Some(s) = since {
            p.insert("history_since".into(), Value::from(s));
        }
        if let [.., prefix, full] = d.as_slice()
            && !rows.is_empty()
        {
            p.insert(
                "history_keys".into(),
                Value::from(vec![hex(*prefix), hex(*full)]),
            );
        }
    }
    v
}

#[test]
fn a_shared_history_answers_what_the_copied_one_did() {
    let rows = vec![row(1, 0.1), row(2, 0.2), row(3, 0.3)];
    let first = poll(vec![run_with("r", rows.clone())], "");
    let held = parse_have(&have_of("r", &first));
    let mut done = run_with("d", rows.clone());
    done.state = RunState::Done;
    // Fields the poll leaves out, cleared rather than serialized: the same answer.
    done.registered = Some("night-yolo26n".into());
    done.benchmark_error = Some("the benchmark failed".into());
    for have in [None, held.get("r")] {
        for r in [
            run_with("r", rows.clone()),
            run_with("r", vec![]),
            done.clone(),
        ] {
            let before = run_value_before(r.clone(), have);
            // From the record's own epochs (an older runs.json) and from a shared copy.
            let mut own = r.clone();
            let h = crate::training::service::history::share(&mut own, None);
            let now = run_value(own, &h, have, &Digests::new());
            assert_eq!(now.to_string(), before.to_string());
            let mut bare = r.clone();
            let rows = bare
                .progress
                .as_mut()
                .map(|p| std::sync::Arc::new(std::mem::take(&mut p.history)))
                .unwrap_or_default();
            assert_eq!(
                run_value(bare, &rows, have, &Digests::new()).to_string(),
                before.to_string()
            );
        }
    }
}

/// Audit 2026-11 (RA-125): a poll of runs whose histories did not change hashes none of
/// them (the digests are kept per run and history `Arc`); a changed history (a new `Arc`)
/// is hashed again and answers with its new keys; a removed run's digests go.
#[test]
fn unchanged_histories_are_not_hashed_again() {
    let digests = Digests::new();
    let hashed = || digests.hashed.load(std::sync::atomic::Ordering::Relaxed);
    let rows = vec![row(1, 0.1), row(2, 0.2), row(3, 0.3)];
    let mut done = run_with("d", rows.clone());
    done.state = RunState::Done;
    let runs = shared(vec![run_with("r", rows.clone()), done]);
    let ask = |runs: Vec<crate::training::service::Shown>, have: &str| {
        answer_with(
            &digests,
            runs,
            &[],
            true,
            Value::Null,
            Value::Null,
            Some(&parse_have(have)),
        )
    };
    let first = ask(runs.clone(), "");
    assert_eq!(hashed(), 2);
    let have = have_of("r", &first);
    for _ in 0..5 {
        let again = ask(runs.clone(), &have);
        assert_eq!(again["runs"][0]["progress"]["history_since"], 4);
        assert_eq!(epochs(&again), Vec::<u64>::new());
    }
    assert_eq!(hashed(), 2, "nothing changed: nothing hashed");
    // A new epoch: a new `Arc`, hashed once, answered from the page's last epoch on.
    let mut more = rows.clone();
    more.push(row(4, 0.4));
    let changed = vec![
        (runs[0].0.clone(), std::sync::Arc::new(more)),
        runs[1].clone(),
    ];
    let next = ask(changed.clone(), &have);
    assert_eq!(epochs(&next), [4]);
    assert_ne!(have_of("r", &next), have);
    assert_eq!(hashed(), 3);
    // Run `d` removed: its digests go with it.
    ask(changed[..1].to_vec(), &have);
    let kept: Vec<String> = digests
        .by_run
        .lock()
        .unwrap()
        .as_ref()
        .unwrap()
        .keys()
        .cloned()
        .collect();
    assert_eq!(kept, ["r"]);
}

/// Whether `node` runs here; missing, a skip, or with `BOP_REQUIRE_NODE=1` (CI) a failure.
fn have_node() -> bool {
    let ok = std::process::Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !ok {
        assert!(
            std::env::var("BOP_REQUIRE_NODE").as_deref() != Ok("1"),
            "BOP_REQUIRE_NODE=1 but `node` does not run: install Node or unset the variable"
        );
        println!("skipped: no node");
    }
    ok
}

/// `TrainMetrics.poll` of `assets/train-metrics.js`: merges `answer` into `store`, answers the
/// new store, its `have` and the merged runs.
const MERGE_DRIVER: &str = r#"
const fs = require('fs'), vm = require('vm');
const ctx = vm.createContext({ window: {}, console });
// dom.js (PrismDom, PrismFetch) sits next to the asset and is loaded first, as base.html does.
const domJs = require('path').join(require('path').dirname(process.env.BOP_TRAIN_METRICS), 'dom.js');
vm.runInContext(fs.readFileSync(domJs, 'utf8'), ctx);
vm.runInContext(fs.readFileSync(process.env.BOP_TRAIN_METRICS, 'utf8'), ctx);
const P = ctx.window.TrainMetrics.poll;
const input = JSON.parse(fs.readFileSync(0, 'utf8'));
const runs = P.merge(input.store, input.answer.runs);
process.stdout.write(JSON.stringify({ store: input.store, have: P.have(input.store), runs }));
"#;

fn node_merge(store: &Value, answer: &Value) -> Value {
    use std::io::Write;
    let js = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/train-metrics.js");
    let mut child = std::process::Command::new("node")
        .args(["-e", MERGE_DRIVER])
        .env("BOP_TRAIN_METRICS", js)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let input = serde_json::json!({ "store": store, "answer": answer });
    child
        .stdin
        .take()
        .unwrap()
        .write_all(input.to_string().as_bytes())
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "node: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout).unwrap()
}

#[test]
fn the_page_merges_every_poll_back_to_the_full_history() {
    if !have_node() {
        return;
    }
    let mut changed_last = vec![row(1, 0.1), row(2, 0.2)];
    if let Some(last) = changed_last.last_mut() {
        last.metrics.insert("map50".into(), 0.4);
    }
    // Each step: the histories of runs "a" and "b" on the server (None = no such run).
    type History = Option<Vec<EpochPoint>>;
    let steps: Vec<(History, History)> = vec![
        (Some(vec![row(1, 0.1)]), None),
        (Some(vec![row(1, 0.1), row(2, 0.2)]), Some(vec![])),
        (Some(changed_last.clone()), Some(vec![row(1, 0.5)])),
        (Some(changed_last.clone()), Some(vec![row(1, 0.5)])),
        (
            Some({
                let mut v = changed_last.clone();
                v.push(row(3, 0.3));
                v
            }),
            None,
        ),
        // A new attempt from epoch 1, and "b" back after it left the answer.
        (
            Some(vec![row(1, 0.9)]),
            Some(vec![row(1, 0.5), row(2, 0.6)]),
        ),
        (
            Some(vec![row(1, 0.9)]),
            Some(vec![row(1, 0.5), row(2, 0.6)]),
        ),
    ];
    let mut store = serde_json::json!({});
    let mut have = String::new();
    for (n, (a, b)) in steps.into_iter().enumerate() {
        let runs: Vec<RunRecord> = [("a", a), ("b", b)]
            .into_iter()
            .filter_map(|(id, h)| h.map(|h| run_with(id, h)))
            .collect();
        let full: Vec<(String, Vec<EpochPoint>)> = runs
            .iter()
            .map(|r| (r.id.clone(), r.progress.as_ref().unwrap().history.clone()))
            .collect();
        let ans = answer(
            shared(runs),
            &[],
            true,
            Value::Null,
            Value::Null,
            Some(&parse_have(&have)),
        );
        if n == 3 || n == 6 {
            // Nothing changed: no row is sent again.
            for r in ans["runs"].as_array().unwrap() {
                assert_eq!(r["progress"]["history"], serde_json::json!([]), "step {n}");
            }
        }
        let out = node_merge(&store, &ans);
        let merged = out["runs"].as_array().unwrap();
        assert_eq!(merged.len(), full.len(), "step {n}");
        for (m, (id, h)) in merged.iter().zip(&full) {
            assert_eq!(&m["id"], id, "step {n}");
            // As rows: JSON from node writes 10.0 as 10.
            let got: Vec<EpochPoint> =
                serde_json::from_value(m["progress"]["history"].clone()).unwrap();
            assert_eq!(&got, h, "step {n}, run {id}");
            assert!(m["progress"].get("history_since").is_none());
        }
        store = out["store"].clone();
        have = out["have"].as_str().unwrap().to_string();
    }
    assert!(have.starts_with("a:1:"), "{have}");
}

#[test]
fn logs_and_results_only_where_the_page_reads_them() {
    let mut done = run_with("d", vec![]);
    done.state = RunState::Done;
    let v = poll(vec![run_with("r", vec![]), done], "");
    assert_eq!(
        v["runs"][0]["log"].as_array().unwrap().len(),
        POLL_LOG_LINES
    );
    assert_eq!(v["runs"][0]["log"][0], "line 20");
    assert!(v["runs"][1].get("log").is_none());
    assert!(v["runs"][0]["progress"].get("history_keys").is_none());
    assert!(v.get("capability").is_none());
    assert!(v["runs"][0].get("run_dir").is_none() && v["runs"][0].get("output").is_none());
    // The catalog comes with a poll that names no history only.
    assert!(v.get("metrics").is_none());
    let first = answer(
        vec![],
        &[],
        false,
        Value::Null,
        Value::from("catalog"),
        None,
    );
    assert_eq!(first["metrics"], "catalog");
}

/// `TrainMetrics.constantOf` of `assets/train-metrics.js`: a learning rate that never changed
/// is one line of text instead of a flat chart; any change, or fewer than 2 epochs, keeps it.
#[test]
fn a_constant_learning_rate_is_named_not_charted() {
    if !have_node() {
        return;
    }
    const DRIVER: &str = r#"
const fs = require('fs'), vm = require('vm'), assert = require('assert');
const ctx = vm.createContext({ window: {}, console });
// dom.js (PrismDom, PrismFetch) sits next to the asset and is loaded first, as base.html does.
const domJs = require('path').join(require('path').dirname(process.env.BOP_TRAIN_METRICS), 'dom.js');
vm.runInContext(fs.readFileSync(domJs, 'utf8'), ctx);
vm.runInContext(fs.readFileSync(process.env.BOP_TRAIN_METRICS, 'utf8'), ctx);
const C = ctx.window.TrainMetrics.constantOf, F = ctx.window.TrainMetrics.format;
const h = (lrs) => lrs.map((lr, i) => ({ epoch: i + 1, metrics: lr === null ? { map: 0.1 } : { lr, map: 0.1 } }));
// An f32 1e-4 widened to f64 is the same rate.
assert.strictEqual(C(h([1e-4, 0.0000999999974737875, 1e-4]), 'lr'), 1e-4);
assert.strictEqual(F('sci', C(h([1e-4, 1e-4]), 'lr')), '1.00e-4');
// Epochs without the key are left out; a gap is no change.
assert.strictEqual(C(h([5e-5, null, 5e-5]), 'lr'), 5e-5);
assert.strictEqual(C(h([1e-4, 9e-5]), 'lr'), null);
assert.strictEqual(C(h([1e-4]), 'lr'), null);
assert.strictEqual(C(h([1e-4, 1e-4]), 'missing'), null);
assert.strictEqual(C([], 'lr'), null);
"#;
    let js = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/train-metrics.js");
    let out = std::process::Command::new("node")
        .args(["-e", DRIVER])
        .env("BOP_TRAIN_METRICS", js)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "node: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
