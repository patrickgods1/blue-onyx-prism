//! Tests of the training tabs' views ([`super`]): the rows of runs and results, and which cards
//! each tab draws.

use super::models_tab::result_items;
use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::training::capability::capability;
use crate::training::dataset::SceneFilter;
use crate::training::service::RunState;
use std::collections::BTreeMap;

#[test]
fn a_shown_folder_has_one_separator() {
    let p = std::path::Path::new("D:/x/training").join("exports");
    let s = one_separator(&p);
    if cfg!(windows) {
        assert_eq!(s, r"D:\x\training\exports");
    } else {
        assert_eq!(s, "D:/x/training/exports");
    }
}

pub(super) fn mac() -> Capability {
    capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    )
}

#[test]
fn run_rows_and_result_items_read_the_records() {
    use crate::server::train::runs::tests::record;
    let mut done = record(
        "d1",
        SceneFilter::DAY,
        None,
        RunState::Done,
        Some((0.5, 0.4, 0.3)),
    );
    done.output = Some(crate::training::job::TrainOutput {
        name: "Mine".into(),
        onnx: "Mine.onnx".into(),
        yaml: "Mine.yaml".into(),
        provenance: "Mine.provenance.json".into(),
        family: crate::model::ModelFamilyKind::Yolo26,
        classes: vec!["person".into(), "car".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    });
    let no_model = record("d2", SceneFilter::DAY, None, RunState::Done, None);
    let mut failed = record("f1", SceneFilter::NIGHT_IR, None, RunState::Failed, None);
    failed.log = (1..=8).map(|i| format!("line {i}")).collect();
    let queued = record("q1", SceneFilter::DAY, None, RunState::Queued, None);
    let all = vec![done, failed, no_model, queued];
    let run_row = |r: &RunRecord| super::run_row(r, &Offers::default());
    let (q, f) = (run_row(&all[3]), run_row(&all[1]));
    assert_eq!(f.log_tail, "line 3\nline 4\nline 5\nline 6\nline 7\nline 8");
    assert!(q.busy && !f.busy);
    // A running run shows its charts' row, a queued one not yet (nothing to draw), a finished
    // one only with a history file.
    assert!(!q.charts && !f.charts);
    let mut running = all[3].clone();
    running.state = RunState::Running;
    assert!(run_row(&running).charts);
    // Only a run that made a model links its Models row.
    assert!(run_row(&all[0]).done && !run_row(&all[2]).done && !f.done);
    // Disk use is measured for a failed or cancelled run only (Remove and delete files).
    let dir = std::env::temp_dir().join(format!("bop-run-files-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("weights.bin"), vec![0u8; 4096]).unwrap();
    for (st, measured) in [
        (RunState::Failed, true),
        (RunState::Cancelled, true),
        (RunState::Done, false),
    ] {
        let mut r = all[1].clone();
        r.state = st;
        r.run_dir = dir.clone();
        assert_eq!(!run_row(&r).files.size.is_empty(), measured, "{st:?}");
    }
    let _ = std::fs::remove_dir_all(&dir);
    let names = vec!["mine".to_string(), "other".to_string()];
    let mut roles = BTreeMap::new();
    roles.insert("mine".to_string(), vec!["night model of other".to_string()]);
    let items = result_items(&all, &names, "MINE", "", &roles);
    assert_eq!(
        items.len(),
        1,
        "a finished run without a model is no result"
    );
    let row = &items[0].row;
    assert_eq!(row.id, "d1");
    assert_eq!(row.classes, "person, car");
    assert!(row.in_config && row.is_default);
    // AP50-95 on every held-out frame (the `all` scene: (0.5 + 0.4 + 0.3) / 3).
    assert_eq!(row.ap, "0.400");
    assert_eq!(row.roles, ["night model of other"]);
    assert!(items[0].benchmarked);
    let not_default = result_items(&all, &names, "other", "", &BTreeMap::new());
    assert!(not_default[0].row.in_config && !not_default[0].row.is_default);
    assert!(!not_default[0].row.default_disabled);
    // The configured default's entry is disabled: its row says so, and is not the default.
    let disabled = result_items(&all, &names, "", "mine", &BTreeMap::new());
    assert!(disabled[0].row.default_disabled && !disabled[0].row.is_default);
    assert!(
        !result_items(&all, &[], "Mine", "", &BTreeMap::new())[0]
            .row
            .in_config
    );
}

/// A finished run `id` of comparison group `group` that installed a model.
fn installed(id: &str, group: Option<&str>) -> RunRecord {
    let mut r = crate::server::train::runs::tests::record(
        id,
        SceneFilter::DAY,
        group,
        RunState::Done,
        Some((0.5, 0.4, 0.3)),
    );
    r.output = Some(crate::training::job::TrainOutput {
        name: format!("model-{id}"),
        onnx: format!("model-{id}.onnx").into(),
        yaml: format!("model-{id}.yaml").into(),
        provenance: format!("model-{id}.provenance.json").into(),
        family: crate::model::ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "mps".into(),
        train_seconds: 1.0,
    });
    r
}

/// The page of `tab` over `all` on a test state (`TempDir` kept alive by the caller), and
/// whether the capability was asked for.
fn page_of(root: &std::path::Path, tab: &'static str, all: Vec<RunRecord>) -> (String, bool) {
    let dir = root.to_path_buf();
    let state = crate::server::test_util::test_state_with(move |c| c.download_dir = Some(dir));
    let probed = std::cell::Cell::new(false);
    let page = tab_view(
        &state,
        tab,
        Some("done".into()),
        None,
        all,
        HistoryFilter::default(),
        |_| {
            probed.set(true);
            mac()
        },
    )
    .unwrap();
    (page, probed.get())
}

/// Each tab renders its own cards on the shared page (its tab marked, the message, its own
/// script) and no other tab's, and only Import, Auto-label and Train ask for the capability;
/// those three show the line of their jobs (`id="jobs"`), whose rows are on the Jobs tab. A job
/// action of the Refine tab gets the message alone, with the Models script.
#[test]
fn each_tab_renders_only_its_own_cards() {
    use crate::server::train::REFINE;
    let root = crate::test_dirs::TempDir::new("train-view-tabs");
    // A comparison group of two installed models: the Models tab's results and Comparison.
    let all = || vec![installed("a", Some("g")), installed("b", Some("g"))];
    let cards: [(&str, &[&str], &str); 6] = [
        (
            IMPORT,
            &["id=\"import\"", "id=\"import-form\""],
            "train-import.js",
        ),
        (
            AUTOLABEL,
            &["id=\"autolabel\"", "id=\"autolabel-form\""],
            "train-autolabel.js",
        ),
        (
            TRAIN,
            &[
                "id=\"machine\"",
                "id=\"train\"",
                "id=\"datasets\"",
                "id=\"options\"",
            ],
            "train-train.js",
        ),
        (MODELS, &["id=\"use\"", "id=\"compare\""], "train-models.js"),
        (
            JOBS,
            &[
                "id=\"train-jobs\"",
                "id=\"history\"",
                "id=\"training-history\"",
            ],
            "train-jobs.js",
        ),
        (REFINE, &[], "train-models.js"),
    ];
    for (tab, own, script) in cards {
        let (page, probed) = page_of(&root, tab, all());
        assert_eq!(probed, [IMPORT, AUTOLABEL, TRAIN].contains(&tab), "{tab}");
        crate::server::page::assert_rail(&page, tab, tab);
        assert!(page.contains("<p class=\"notice\">done</p>"), "{tab}");
        assert_eq!(
            page.matches(" id=\"jobs\"").count(),
            usize::from([IMPORT, AUTOLABEL, TRAIN].contains(&tab)),
            "{tab}"
        );
        if tab == TRAIN {
            // Two installed runs and nothing busy: the newest one's end.
            assert!(
                page.contains("<p class=\"muted tr-last\" id=\"jobs\">Last training run: queued "),
                "{page}"
            );
            assert!(
                page.contains(
                    "<a href=\"/train/jobs?kind=training\">All training jobs &rsaquo;</a></p>"
                ),
                "{page}"
            );
        }
        assert!(page.contains(&format!("/static/{script}?v=")), "{tab}");
        for id in own {
            assert!(page.contains(id), "{tab} lacks {id}");
        }
        for (_, other, other_script) in cards {
            for id in other.iter().filter(|id| !own.contains(id)) {
                assert!(!page.contains(id), "{tab} shows {id}");
            }
            if other_script != script {
                assert!(!page.contains(other_script), "{tab} loads {other_script}");
            }
        }
    }
}

/// The Jobs history: a finished run is one line (kind, name, when, outcome) whose More holds
/// the rest (model, queued time, warnings, files, log); a busy run keeps its lines and
/// controls; the filters apply on change, Show is the no-script fallback.
#[test]
fn a_finished_job_is_one_line_until_its_more_opens() {
    let root = crate::test_dirs::TempDir::new("train-view-jobs-line");
    let mut busy = installed("busy", None);
    busy.state = RunState::Running;
    busy.output = None;
    let (page, _) = page_of(&root, JOBS, vec![installed("a", Some("g")), busy]);
    let row = |id: &str| -> String {
        let at = page.find(&format!("id=\"job-{id}\"")).expect(id);
        let end = page[at..].find("</tr>").unwrap() + at;
        page[at..end].to_string()
    };
    let done = row("a");
    let job = &done[done.find("tr-job").unwrap()..];
    let job = &job[..job.find("</td>").unwrap()];
    assert!(!job.contains("<br>"), "one line: {job}");
    assert!(job.contains("tr-when"), "{job}");
    assert_eq!(
        done.matches("<details class=\"more-line tr-done\"").count(),
        1,
        "{done}"
    );
    let more = &done[done.find("tr-done").unwrap()..];
    assert!(more.contains("tr-done-facts"), "{more}");
    assert!(
        more.contains("class=\"tr-logbox\""),
        "the log is inside More: {more}"
    );
    let busy = row("busy");
    assert!(!busy.contains("tr-done"), "{busy}");
    assert!(busy.contains("<progress"), "{busy}");
    assert!(busy.contains("/train/jobs/pause"), "{busy}");
    assert!(
        page.contains("data-no-js-only>Show</button>"),
        "the no-script Show stays"
    );
}

/// The training charts' scripts load on the Jobs tab with any run (its history's rows) and on
/// the Models tab with a run that installed a model (its results), never on the other tabs,
/// which show no run.
#[test]
fn chart_scripts_load_only_with_a_run_to_chart() {
    use crate::server::train::REFINE;
    let root = crate::test_dirs::TempDir::new("train-view-charts");
    let charts = |tab, all| {
        page_of(&root, tab, all)
            .0
            .contains("/static/bench-core.js?v=")
    };
    let busy = || {
        vec![crate::server::train::runs::tests::record(
            "q",
            SceneFilter::DAY,
            None,
            RunState::Running,
            None,
        )]
    };
    let no_model = crate::server::train::runs::tests::record(
        "n",
        SceneFilter::DAY,
        None,
        RunState::Done,
        None,
    );
    assert!(charts(MODELS, vec![installed("a", None)]));
    assert!(!charts(MODELS, vec![no_model.clone()]));
    assert!(!charts(MODELS, busy()));
    assert!(charts(JOBS, busy()) && charts(JOBS, vec![no_model]));
    for tab in [IMPORT, AUTOLABEL, TRAIN, MODELS, REFINE, JOBS] {
        assert!(!charts(tab, Vec::new()), "{tab}");
    }
    for tab in [IMPORT, AUTOLABEL, TRAIN, REFINE] {
        assert!(!charts(tab, busy()), "{tab}");
    }
}
