//! Tests of the Train area ([`super`]): the next step it advises, the kept walks, the tabs and what
//! each holds. Each tab's own routes are tested beside them.

use super::super::test_util::{call, get_text, post_form, test_state_with};
use super::counts::{
    AutoGap, KEPT, KEPT_MAX, Kept, RAIL_GAP, SpawnWalk, auto_gap, keep_for, prune_kept, spawn_walk,
    walked_with,
};
use super::dataset_tab::{
    COVERAGE_CAMERAS, coverage, size_floor_line, unread_line, wanted_coverage,
};
use super::next_step::{
    ENOUGH_NEW_TO_AUTOLABEL, ENOUGH_NIGHT_TO_AUTOLABEL, ENOUGH_TO_AUTOLABEL, ENOUGH_TO_EXPORT, Job,
    JobCounts, JobState, Summary,
};
use super::summary::{
    BENCHMARK_READS, BenchmarkedCache, HISTORY_READS, HistoryRunsCache, benchmarked,
    benchmarked_in, current_job, history_runs_in, job_counts, last_autolabel, with_article,
};
use super::*;
use crate::collect::labels::queue::{self, Tally};
use crate::collect::layout::SCENES;
use crate::server::train::runs::{QUEUE_TEST_LOCK, own_queue};
use crate::sync::LockExt;
use crate::training::service::RunState;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn counted() -> Summary {
    Summary {
        counted: true,
        can_train: true,
        can_autolabel: true,
        ..Summary::default()
    }
}

fn key(s: &Summary) -> &'static str {
    next_step(s).key
}

/// Before anyone collects for weeks: the step that leads to it says that this machine cannot
/// train, once, and says nothing of it where it can.
#[test]
fn turning_on_collecting_says_that_this_machine_cannot_train() {
    const NOTE: &str = "This machine cannot train, says the capability.";
    let no = Summary {
        can_train: false,
        no_training: Some(NOTE),
        ..counted()
    };
    let caught_up = Summary {
        frames_collected: 80,
        frames_reviewed: 80,
        exported_frames: 80,
        exports: 1,
        runs: 1,
        ..no.clone()
    };
    for s in [no.clone(), caught_up.clone()] {
        let n = next_step(&s);
        assert_eq!((n.label.as_str(), n.tab), ("Turn on collecting", COLLECT));
        assert_eq!(n.text.matches(NOTE).count(), 1, "{}", n.text);
        let yes = Summary {
            can_train: true,
            no_training: None,
            ..s
        };
        assert!(
            !next_step(&yes).text.contains("train"),
            "{:?}",
            next_step(&yes)
        );
    }
    // The export's own step uses the same words.
    let exported = Summary {
        runs: 0,
        ..caught_up
    };
    let n = next_step(&exported);
    assert_eq!(n.key, "cannot_train");
    assert!(n.text.contains(NOTE), "{}", n.text);
}

#[test]
fn with_nothing_it_points_at_collecting_or_importing() {
    let n = next_step(&counted());
    assert_eq!(
        (n.key, n.tab, n.link.as_str()),
        ("start_collecting", COLLECT, "/train/collect")
    );
    let s = Summary {
        collecting: true,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("wait_frames", IMPORT));
}

/// N132: with the training folder away the runs, models and exports are not known, so no advice comes
/// from their counts.
#[test]
fn a_missing_training_folder_is_said_before_any_advice_on_runs_and_exports() {
    let why = "The training folder is not available: /v/t; connect the drive".to_string();
    let s = Summary {
        training_missing: Some(why.clone()),
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("training_folder_missing", TRAIN));
    assert_eq!(n.text, why);
    let both = Summary {
        folder_problem: Some("gone".into()),
        ..s
    };
    assert_eq!(next_step(&both).key, "folder_missing");
}

/// N132: the Dataset tab does not call the exports of a training folder that is away "none yet", and
/// the strip is told.
#[tokio::test]
async fn the_dataset_tab_says_that_the_training_folder_is_away() {
    let dir = crate::test_dirs::TempDir::new("train-away");
    let training = dir.join("drive").join("training");
    let state = {
        let (dir, training) = (dir.to_path_buf(), training.clone());
        test_state_with(move |c| {
            c.download_dir = Some(dir.clone());
            c.collect.dir = Some(dir.join("dataset"));
            c.training.dir = Some(training);
        })
    };
    let missing = || {
        let (s, _) = summary_of(&state, Duration::ZERO, Duration::ZERO);
        s.training_missing
    };
    assert!(missing().unwrap().contains("The training folder"));
    let (s, html) = get_text(&state, "/train/dataset").await;
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains("The training folder is not available: "));
    assert!(!html.contains("No export in"), "not known, not none");
    std::fs::create_dir_all(&training).unwrap();
    assert_eq!(missing(), None);
    let (_, html) = get_text(&state, "/train/dataset").await;
    assert!(!html.contains("The training folder is not available"));
    assert!(html.contains("No export in"));
}

/// An unplugged drive is not an empty dataset: never advice to collect or import.
#[test]
fn a_missing_review_folder_is_said_before_any_advice_on_frames() {
    let why = "The folder under review is not available: /v/x; connect the drive".to_string();
    let s = Summary {
        folder_problem: Some(why.clone()),
        ..Summary::default()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("folder_missing", REVIEW));
    assert_eq!(n.text, why);
    // A running job still comes first: it is what the user can act on.
    let busy = Summary {
        job: Some(Job {
            id: "t1".to_string(),
            tab: IMPORT,
            what: "An import".to_string(),
            state: JobState::Running,
        }),
        ..s
    };
    assert_eq!(next_step(&busy).key, "job");
}

#[test]
fn frames_nobody_labelled_go_to_auto_label_when_this_machine_can() {
    let s = Summary {
        frames_collected: 188,
        frames_to_review: 188,
        never_auto_labelled: 188,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("autolabel", AUTOLABEL));
    assert!(n.text.starts_with("188 frames have"), "{}", n.text);
    // Without a GPU, or for a few new frames, Review is the answer.
    let no_gpu = Summary {
        can_autolabel: false,
        ..s.clone()
    };
    assert_eq!(key(&no_gpu), "review");
    let few = Summary {
        never_auto_labelled: ENOUGH_TO_AUTOLABEL - 1,
        ..s
    };
    assert_eq!(key(&few), "review");
}

#[test]
fn night_frames_nobody_auto_labelled_come_before_an_export() {
    let s = Summary {
        frames_collected: 900,
        frames_to_review: 600,
        never_auto_labelled: 600,
        night_never_auto_labelled: 50,
        ir_never_auto_labelled: 150,
        frames_reviewed: 300,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("autolabel_night", AUTOLABEL));
    assert_eq!(n.link, "/train/autolabel?scene=ir");
    assert!(
        n.text
            .starts_with("200 night and IR frames have no proposed boxes yet (50 night, 150 IR)"),
        "{}",
        n.text
    );
    // The scene with more of them is the link's.
    let night = Summary {
        night_never_auto_labelled: 151,
        ..s.clone()
    };
    assert_eq!(next_step(&night).link, "/train/autolabel?scene=night");
    // Under the floor: the export of the reviewed frames comes first.
    let few = Summary {
        ir_never_auto_labelled: ENOUGH_NIGHT_TO_AUTOLABEL - 51,
        ..s.clone()
    };
    assert_eq!(key(&few), "export");
    // Not on a machine that cannot run the labelers, and never before the dataset check's fixes.
    let no_gpu = Summary {
        can_autolabel: false,
        ..s.clone()
    };
    assert_eq!(key(&no_gpu), "export");
    let fixes = Summary {
        open_relabel_add: Some((2, 1)),
        ..s.clone()
    };
    assert_ne!(key(&fixes), "autolabel_night");
    // Nothing to review: no suggestion, whatever the counts say.
    let done = Summary {
        frames_to_review: 0,
        ..s
    };
    assert_ne!(key(&done), "autolabel_night");
}

#[test]
fn frames_new_since_the_last_run_come_before_an_export() {
    let s = Summary {
        frames_collected: 900,
        frames_to_review: 600,
        never_auto_labelled: 600,
        new_never_auto_labelled: ENOUGH_NEW_TO_AUTOLABEL,
        frames_reviewed: 300,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("autolabel_new", AUTOLABEL));
    assert_eq!(n.link, "/train/autolabel");
    assert!(n.text.starts_with("200 frames arrived since"), "{}", n.text);
    let few = Summary {
        new_never_auto_labelled: ENOUGH_NEW_TO_AUTOLABEL - 1,
        ..s
    };
    assert_eq!(key(&few), "export");
}

#[test]
fn the_gap_counts_frames_newer_than_the_last_run() {
    let g = AutoGap {
        night: 0,
        ir: 0,
        arrived: vec![10, 20, 20, 30],
        undated: 2,
    };
    assert_eq!(g.newer_than(None), 6, "no run yet: every one, dated or not");
    assert_eq!(g.newer_than(Some(20)), 1);
    assert_eq!(g.newer_than(Some(5)), 4);
    assert_eq!(g.newer_than(Some(30)), 0);
    let rec = |kind: TaskKind, state: RunState, created: &str| {
        serde_json::from_value::<crate::training::task::TaskRecord>(serde_json::json!({
            "id": "t", "kind": kind, "title": "t", "created": created, "state": state,
            "step": 0, "steps": 0, "percent": 0,
        }))
        .unwrap()
    };
    let tasks = [
        rec(TaskKind::Autolabel, RunState::Done, "2026-11-01T00:00:10Z"),
        rec(
            TaskKind::Autolabel,
            RunState::Failed,
            "2026-11-03T00:00:00Z",
        ),
        rec(TaskKind::Import, RunState::Done, "2026-11-04T00:00:00Z"),
        rec(TaskKind::Autolabel, RunState::Done, "2026-11-02T00:00:00Z"),
    ];
    let want = chrono::DateTime::parse_from_rfc3339("2026-11-02T00:00:00Z")
        .unwrap()
        .timestamp();
    assert_eq!(last_autolabel(&tasks), Some(want));
    assert_eq!(last_autolabel(&tasks[1..3]), None);
}

#[test]
fn the_gap_walk_counts_open_frames_no_run_has_seen() {
    use crate::collect::labels::bulk::test_support::{auto_box, put_frame};
    use crate::collect::labels::{AutoRun, Frame, Status, Triage};
    let dir = scratch();
    // Named by their time (UTC, then the zone's form), and one without a stamp.
    put_frame(&dir, "20261020T010203004Z_a", None, Vec::new());
    put_frame(&dir, "20261022T010203004-0700_b", None, Vec::new());
    put_frame(&dir, "plain", None, Vec::new());
    // The labelers' marker or a review: not in the gap.
    let ran = put_frame(&dir, "c", None, Vec::new());
    let reviewed = put_frame(&dir, "e", None, Vec::new());
    // A model's marker, or auto evidence a model run left: still in it, no labelers looked.
    let model = put_frame(&dir, "f", None, Vec::new());
    put_frame(&dir, "d", None, vec![auto_box("cat", 0.4, Triage::Review)]);
    for (rel, edit) in [
        (
            &ran,
            Box::new(|f: &mut crate::collect::labels::LabelFile| {
                f.auto_run = Some(AutoRun {
                    at: "2026-11-01T00:00:00Z".into(),
                    labeler: "mm-gdino-tiny".into(),
                    classes: Vec::new(),
                });
            }) as Box<dyn Fn(&mut crate::collect::labels::LabelFile)>,
        ),
        (
            &reviewed,
            Box::new(|f: &mut crate::collect::labels::LabelFile| {
                f.status = Status::Reviewed;
                f.empty_confirmed = true;
            }),
        ),
        (
            &model,
            Box::new(|f: &mut crate::collect::labels::LabelFile| {
                f.auto_run = Some(AutoRun {
                    at: "2026-11-01T00:00:00Z".into(),
                    labeler: "model:mine@auto".into(),
                    classes: Vec::new(),
                });
            }),
        ),
    ] {
        let frame = Frame::resolve(&dir, rel).unwrap();
        let mut f = frame.labels().unwrap().unwrap();
        edit(&mut f);
        crate::collect::labels::write(&frame.labels, &f).unwrap();
    }
    let g = auto_gap(&dir);
    assert_eq!((g.night, g.ir), (0, 5), "{g:?}");
    assert_eq!(g.newer_than(None), 5);
    // The arrival is the name's time: 2026-10-22 08:02:03 UTC for the second frame.
    let day_21 = chrono::DateTime::parse_from_rfc3339("2026-10-21T00:00:00Z")
        .unwrap()
        .timestamp();
    assert_eq!(g.newer_than(Some(day_21)), 1);
    assert_eq!(g.newer_than(Some(i64::MAX)), 0);
}

#[test]
fn frames_to_review_say_how_many_and_open_the_list_that_holds_them() {
    // 12 frames in the Review list, 20 more never sent to it: the list's count is said.
    let s = Summary {
        frames_collected: 40,
        frames_to_review: 32,
        frames_queued: 12,
        frames_not_sent: 20,
        boxes_to_review: 50,
        boxes_queued: 30,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.link.as_str()), ("review", "/train/review"));
    // Every frame to review has a label file: the box count is whole, and effort is boxes.
    assert_eq!(n.text, "30 boxes on 12 frames to review.");
    let one = Summary {
        frames_queued: 1,
        boxes_queued: 1,
        ..s.clone()
    };
    assert_eq!(next_step(&one).text, "1 box on 1 frame to review.");
    // Frames with only sidecar predictions: their boxes are not counted, so frames lead.
    let unfiled = Summary {
        unfiled_queued: 2,
        ..s.clone()
    };
    assert_eq!(next_step(&unfiled).text, "12 frames (30 boxes) to review.");
    // Unfiled frames outside the list do not touch the list's count.
    let outside = Summary {
        unfiled_to_review: 2,
        ..s.clone()
    };
    assert_eq!(next_step(&outside).text, n.text);
    let no_boxes = Summary {
        boxes_queued: 0,
        ..s.clone()
    };
    assert_eq!(next_step(&no_boxes).text, "12 frames to review.");
    // Collected but never sent to review: the default list would be empty, so the link opens
    // every frame and the sentence says why.
    let n = next_step(&Summary {
        frames_queued: 0,
        boxes_queued: 0,
        frames_not_sent: 32,
        ..s
    });
    assert_eq!(n.link, "/train/review?source=all");
    assert_eq!(
        n.text,
        "32 unreviewed frames were never sent to the Review list."
    );
}

/// Reviewed frames, nothing left to review, few enough unexported that no export is due: what a
/// dataset check is suggested on.
fn checkable() -> Summary {
    Summary {
        frames_collected: 60,
        frames_reviewed: 60,
        exported_frames: 30,
        exports: 1,
        reviewed_camera_days: 2,
        ..counted()
    }
}

#[test]
fn the_checks_likely_fixes_come_before_any_export_and_say_what_they_are() {
    // Enough new reviewed frames for an export and frames to review: the fixes come first.
    let s = Summary {
        frames_collected: 300,
        frames_to_review: 100,
        frames_reviewed: 60,
        open_relabel_add: Some((2, 3)),
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("answer_check", REVIEW));
    assert_eq!(
        n.text,
        "The refine check found 5 likely fixes (2 wrong classes, 3 missing boxes). Answer them \
             before you export: wrong classes hurt a model most."
    );
    assert_eq!(
        (n.link.as_str(), n.label.as_str()),
        ("/train/review?auto=refine", "Answer them")
    );
    // A zero part is left out, one is singular.
    let one = Summary {
        open_relabel_add: Some((1, 0)),
        ..s.clone()
    };
    assert_eq!(
        next_step(&one).text,
        "The refine check found 1 likely fix (1 wrong class). Answer them before you export: \
             wrong classes hurt a model most."
    );
    let adds = Summary {
        open_relabel_add: Some((0, 1)),
        ..s.clone()
    };
    let t = next_step(&adds).text;
    assert!(
        t.starts_with("The refine check found 1 likely fix (1 missing box)."),
        "{t}"
    );
    assert!(!t.contains("wrong class"), "{t}");
    // Nothing open, or not counted yet: the export as before.
    for open in [Some((0, 0)), None] {
        let s = Summary {
            open_relabel_add: open,
            ..s.clone()
        };
        assert_eq!(key(&s), "export", "{open:?}");
    }
    // Nothing to export and nothing to review: still the fixes.
    let done = Summary {
        open_relabel_add: Some((0, 2)),
        ..checkable()
    };
    assert_eq!(key(&done), "answer_check");
    // A job, a missing folder and a finished model still come first.
    let model = Summary {
        unused_model: Some("m".into()),
        ..s.clone()
    };
    assert_eq!(key(&model), "benchmark_model");
    let gone = Summary {
        folder_problem: Some("gone".into()),
        ..s
    };
    assert_eq!(key(&gone), "folder_missing");
}

#[test]
fn a_dataset_check_is_suggested_once_the_review_is_done_and_the_last_one_is_old() {
    let n = next_step(&checkable());
    assert_eq!((n.key, n.tab), ("run_check", REFINE));
    assert_eq!(
        n.text,
        "60 reviewed frames and no refine check yet. A check finds some wrong labels before \
             you train."
    );
    assert_eq!(
        (n.link.as_str(), n.label.as_str()),
        ("/train/refine#refine-check", "Run the check")
    );
    // A check that judged under three quarters of the reviewed frames is old: 44 of 60.
    let old = Summary {
        check_covered: Some(44),
        ..checkable()
    };
    let n = next_step(&old);
    assert_eq!(n.key, "run_check");
    assert!(
        n.text
            .starts_with("16 reviewed frames the last refine check did not judge. A check"),
        "{}",
        n.text
    );
    // 45 of 60 is three quarters: no check; the export comes next.
    let recent = Summary {
        check_covered: Some(45),
        ..checkable()
    };
    assert_eq!(key(&recent), "export");
    // Too few frames, one camera day, no GPU to train on: no check.
    for s in [
        Summary {
            frames_reviewed: crate::training::refine::MIN_FRAMES as u64 - 1,
            exported_frames: 0,
            ..checkable()
        },
        Summary {
            reviewed_camera_days: 1,
            ..checkable()
        },
        Summary {
            can_train: false,
            ..checkable()
        },
    ] {
        assert_eq!(key(&s), "export", "{s:?}");
    }
    assert_eq!(
        key(&Summary {
            frames_reviewed: crate::training::refine::MIN_FRAMES as u64,
            exported_frames: crate::training::refine::MIN_FRAMES as u64 - 1,
            ..checkable()
        }),
        "run_check"
    );
    // Frames to review come first; enough new reviewed frames for an export too.
    let review = Summary {
        frames_to_review: 5,
        ..checkable()
    };
    assert_eq!(key(&review), "review");
    let export = Summary {
        frames_reviewed: 200,
        exported_frames: 100,
        ..checkable()
    };
    assert_eq!(key(&export), "export");
    // Everything exported: the check before training.
    let exported = Summary {
        exported_frames: 60,
        ..checkable()
    };
    assert_eq!(key(&exported), "run_check");
    let checked = Summary {
        check_covered: Some(60),
        ..exported
    };
    assert_eq!(key(&checked), "train");
    // With a model trained here, the quick check.
    let quick = Summary {
        quick_model: true,
        ..checkable()
    };
    let n = next_step(&quick);
    assert_eq!(
        (n.key, n.link.as_str(), n.label.as_str()),
        ("run_check", "/train/refine#quick-check", "Quick check")
    );
    assert!(
        n.text
            .ends_with(" A quick check with a model you trained takes minutes."),
        "{}",
        n.text
    );
}

#[test]
fn enough_new_reviewed_frames_come_before_more_review() {
    let s = Summary {
        frames_collected: 300,
        frames_to_review: 100,
        frames_reviewed: 60,
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.tab), ("export", DATASET));
    assert_eq!(n.link, "/train/dataset#export");
    // Under the bar, reviewing goes on.
    let s = Summary {
        frames_reviewed: ENOUGH_TO_EXPORT - 1,
        ..s
    };
    assert_eq!(key(&s), "review");
    // Already exported: only what is new counts.
    let s = Summary {
        frames_reviewed: 60,
        exported_frames: 55,
        exports: 1,
        ..s
    };
    assert_eq!(key(&s), "review");
}

#[test]
fn nothing_left_to_review_exports_the_few_reviewed_frames() {
    let s = Summary {
        frames_collected: 8,
        frames_reviewed: 8,
        ..counted()
    };
    assert_eq!(key(&s), "export");
    assert!(next_step(&s).text.contains("8 frames reviewed"));
    let one = Summary {
        frames_reviewed: 1,
        ..s
    };
    assert!(next_step(&one).text.starts_with("1 frame reviewed"));
}

#[test]
fn an_export_nothing_trained_on_goes_to_train_or_says_why_not() {
    let s = Summary {
        frames_collected: 80,
        frames_reviewed: 80,
        exported_frames: 80,
        exports: 1,
        ..counted()
    };
    assert_eq!(next_step(&s).tab, TRAIN);
    assert_eq!(key(&s), "train");
    let no = Summary {
        can_train: false,
        ..s
    };
    assert_eq!(key(&no), "cannot_train");
}

#[test]
fn a_finished_model_comes_before_more_work() {
    let s = Summary {
        frames_collected: 300,
        frames_to_review: 100,
        unused_model: Some("custom-yolo26s".into()),
        ..counted()
    };
    // Not benchmarked yet: benchmark it first (the one step that leads out of the area).
    let n = next_step(&s);
    assert_eq!(
        (n.key, n.tab, n.link.as_str()),
        ("benchmark_model", BENCHMARK, "/benchmark/run")
    );
    assert!(n.text.contains("custom-yolo26s"), "{}", n.text);
    assert_eq!(n.label, "Benchmark it");
    // Benchmarked: make it the default, on its row of the Models tab.
    let n = next_step(&Summary {
        unused_benchmarked: true,
        unused_run: Some("r7".into()),
        ..s.clone()
    });
    assert_eq!(
        (n.key, n.tab, n.link.as_str()),
        ("use_model", MODELS, "/train/models#run-r7")
    );
    assert_eq!(n.label, "Make it the default");
    // A run id is always known in practice; without one the tab itself.
    let n = next_step(&Summary {
        unused_benchmarked: true,
        ..s.clone()
    });
    assert_eq!(n.link, "/train/models");
    // `/train` stays in the area: the Models tab, not the Benchmark page.
    assert_eq!(entry_link(next_step(&s)), "/train/models");
    // No benchmark file: not benchmarked. A file listing the model: benchmarked (the names
    // only, any spelling `normalize_name` folds).
    assert!(!benchmarked(
        std::path::Path::new("/no/such/config.json"),
        "m"
    ));
    let dir = std::env::temp_dir().join(format!("bop-bench-names-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = dir.join("blue_onyx_prism_config.json");
    std::fs::write(
        crate::benchmark::results_path(&cfg),
        r#"{"format": 9, "models": [{"model": "Custom-YOLO26s", "devices": []}]}"#,
    )
    .unwrap();
    assert!(benchmarked(&cfg, "custom-yolo26s"));
    assert!(!benchmarked(&cfg, "custom-rfdetr"));
    std::fs::write(crate::benchmark::results_path(&cfg), "{not json").unwrap();
    assert!(
        !benchmarked(&cfg, "custom-yolo26s"),
        "a damaged file: no results"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn the_benchmark_names_are_read_again_only_when_the_file_changes() {
    static CACHE: BenchmarkedCache =
        crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);
    let reads = || BENCHMARK_READS.with(|n| n.get());
    let dir = std::env::temp_dir().join(format!("bop-bench-reads-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = dir.join("blue_onyx_prism_config.json");
    let results = crate::benchmark::results_path(&cfg);
    std::fs::write(&results, r#"{"models": [{"model": "a"}]}"#).unwrap();
    let before = reads();
    assert!(benchmarked_in(&CACHE, &cfg, "a"));
    assert_eq!(reads(), before + 1, "the first ask reads the file");
    for name in ["a", "b", "A"] {
        benchmarked_in(&CACHE, &cfg, name);
    }
    assert_eq!(reads(), before + 1, "an unchanged file is not read again");
    // Another length: read again.
    std::fs::write(&results, r#"{"models": [{"model": "a"}, {"model": "b"}]}"#).unwrap();
    assert!(benchmarked_in(&CACHE, &cfg, "b"));
    assert_eq!(reads(), before + 2);
    // Gone: not benchmarked, and the missing file is kept as such too.
    std::fs::remove_file(&results).unwrap();
    assert!(!benchmarked_in(&CACHE, &cfg, "a"));
    assert!(!benchmarked_in(&CACHE, &cfg, "a"));
    assert_eq!(reads(), before + 3);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn history_runs_are_counted_per_model_and_read_again_only_when_the_file_changes() {
    static CACHE: HistoryRunsCache =
        crate::benchmark::search::IdleCache::new(crate::benchmark::search::CACHE_IDLE);
    let reads = || HISTORY_READS.with(|n| n.get());
    let dir = std::env::temp_dir().join(format!("bop-hist-runs-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let cfg = dir.join("blue_onyx_prism_config.json");
    let history = crate::benchmark::history::history_path(&crate::benchmark::results_path(&cfg));
    assert_eq!(
        history_runs_in(&CACHE, &cfg, "IPcam-general"),
        None,
        "no file"
    );
    let run = |id: &str, model: &str| format!(r#"{{"run_id": "{id}", "model": "{model}"}}"#);
    std::fs::write(
        &history,
        format!(
            r#"{{"version": 1, "models": {{"IPcam-general": [{}, {}, {}], "Empty": []}}}}"#,
            run("a", "IPcam-general"),
            run("b", "IPcam-general"),
            run("c", "IPcam-general")
        ),
    )
    .unwrap();
    let before = reads();
    // Any spelling `normalize_name` folds; the answer names the file's own key.
    assert_eq!(
        history_runs_in(&CACHE, &cfg, "ipcam-general.onnx"),
        Some(("IPcam-general".to_string(), 3))
    );
    assert_eq!(history_runs_in(&CACHE, &cfg, "empty"), None, "no runs kept");
    assert_eq!(history_runs_in(&CACHE, &cfg, "other"), None);
    assert_eq!(reads(), before + 1, "an unchanged file is read once");
    std::fs::write(&history, "{not json").unwrap();
    assert_eq!(
        history_runs_in(&CACHE, &cfg, "IPcam-general"),
        None,
        "a damaged file: no runs"
    );
    assert_eq!(reads(), before + 2);
    // History's rules: entries without `run_id` / `model` are dropped, a model whose history
    // is not a list drops only that model.
    std::fs::write(
        &history,
        format!(
            r#"{{"version": 1, "models": {{"a": [{{}}, {{}}], "b": [{}, {{}}], "c": "x"}}}}"#,
            run("r1", "b")
        ),
    )
    .unwrap();
    assert_eq!(history_runs_in(&CACHE, &cfg, "a"), None, "no entry loads");
    assert_eq!(
        history_runs_in(&CACHE, &cfg, "b"),
        Some(("b".to_string(), 1)),
        "the entry that loads"
    );
    assert_eq!(history_runs_in(&CACHE, &cfg, "c"), None, "not a list");
    // A later format is no history this build reads (History ignores it too).
    std::fs::write(
        &history,
        format!(
            r#"{{"version": 99, "models": {{"b": [{}]}}}}"#,
            run("r1", "b")
        ),
    )
    .unwrap();
    assert_eq!(history_runs_in(&CACHE, &cfg, "b"), None, "a newer format");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_job_comes_first_and_names_its_tab() {
    let s = Summary {
        frames_to_review: 5,
        unused_model: Some("m".into()),
        job: Some(Job {
            id: "t2".to_string(),
            what: "An import".to_string(),
            tab: IMPORT,
            state: JobState::Paused,
        }),
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!((n.key, n.link.as_str()), ("job", "/train/jobs#job-t2"));
    assert_eq!(n.tab, JOBS);
    assert!(n.text.contains("An import is paused"), "{}", n.text);
}

/// A queued job is said queued (it read "running"), and the rail's counts cover every job.
#[test]
fn a_queued_job_is_said_queued() {
    let rec = |id: &str, s: RunState| {
        runs::tests::record(
            id,
            crate::training::dataset::SceneFilter::default(),
            None,
            s,
            None,
        )
    };
    let job = current_job(&[rec("q", RunState::Queued)], &[]).unwrap();
    assert_eq!(job.state, JobState::Queued);
    let n = next_step(&Summary {
        job: Some(job),
        ..counted()
    });
    assert!(n.text.starts_with("Training is queued."), "{}", n.text);
    let all = [
        rec("d", RunState::Done),
        rec("q", RunState::Queued),
        rec("p", RunState::Paused),
        rec("r", RunState::Running),
    ];
    assert_eq!(current_job(&all, &[]).unwrap().state, JobState::Running);
    let list = jobs::view(&all, &[], &|_| None, &jobs::Beside::default());
    assert_eq!(
        job_counts(&list),
        JobCounts {
            running: 1,
            paused: 1,
            queued: 1
        }
    );
}

#[test]
fn a_failed_run_is_named_once_the_frames_are_done() {
    let s = Summary {
        frames_collected: 80,
        frames_reviewed: 80,
        exported_frames: 80,
        exports: 1,
        runs: 1,
        last_run_failed: true,
        ..counted()
    };
    assert_eq!(key(&s), "run_failed");
}

#[test]
fn with_everything_done_it_says_so() {
    let s = Summary {
        frames_collected: 80,
        frames_reviewed: 80,
        exported_frames: 80,
        exports: 1,
        runs: 1,
        models: 1,
        ..counted()
    };
    assert_eq!(key(&s), "done");
    assert!(next_step(&s).text.contains("Turn on collecting"));
    let on = Summary {
        collecting: true,
        ..s
    };
    assert_eq!(key(&on), "done");
    assert!(!next_step(&on).text.contains("Turn on"));
}

#[test]
fn while_counting_it_does_not_guess() {
    let s = Summary {
        counted: false,
        frames_collected: 5000,
        ..counted()
    };
    assert_eq!(key(&s), "counting");
    // Nothing collected and collection off needs no count.
    let s = Summary {
        counted: false,
        ..counted()
    };
    assert_eq!(key(&s), "start_collecting");
}

#[test]
fn every_link_is_a_tab_of_the_area() {
    for s in [
        counted(),
        Summary {
            frames_to_review: 3,
            ..counted()
        },
        Summary {
            frames_reviewed: 3,
            ..counted()
        },
        Summary {
            open_relabel_add: Some((1, 1)),
            ..checkable()
        },
        checkable(),
        Summary {
            quick_model: true,
            ..checkable()
        },
        Summary {
            unused_model: Some("m".into()),
            ..counted()
        },
        Summary {
            unused_model: Some("m".into()),
            unused_run: Some("r1".into()),
            unused_benchmarked: true,
            ..counted()
        },
    ] {
        let n = next_step(&s);
        // The one step that leads out of the area: the Benchmark page.
        if n.tab == BENCHMARK {
            assert_eq!(n.link, "/benchmark/run");
            continue;
        }
        assert!(n.link.starts_with(&format!("/train/{}", n.tab)), "{n:?}");
        assert!(TABS.iter().any(|(t, _)| *t == n.tab));
    }
}

#[test]
fn the_jobs_forms_land_on_their_tab() {
    assert_eq!(jobs_tab(Some("import"), TRAIN), IMPORT);
    assert_eq!(jobs_tab(Some("models"), TRAIN), MODELS);
    assert_eq!(jobs_tab(Some("refine"), TRAIN), REFINE);
    assert_eq!(jobs_tab(Some("jobs"), TRAIN), JOBS);
    assert_eq!(jobs_tab(None, MODELS), MODELS);
    assert_eq!(jobs_tab(Some("../x"), TRAIN), TRAIN);
    assert_eq!(jobs_tab(Some("review"), TRAIN), TRAIN);
}

#[test]
fn every_kind_of_task_has_its_tab() {
    assert_eq!(task_tab(TaskKind::Import), IMPORT);
    assert_eq!(task_tab(TaskKind::Autolabel), AUTOLABEL);
    assert_eq!(task_tab(TaskKind::Overlaps), AUTOLABEL);
    assert_eq!(task_tab(TaskKind::Refine), REFINE);
    // The strip's job link opens the job's row in the Jobs tab's history.
    let s = Summary {
        job: Some(Job {
            id: "c1".to_string(),
            what: "A refine check".to_string(),
            tab: task_tab(TaskKind::Refine),
            state: JobState::Running,
        }),
        ..counted()
    };
    let n = next_step(&s);
    assert_eq!(n.link, "/train/jobs#job-c1");
}

#[test]
fn export_rows_read_the_report_and_survive_without_one() {
    use crate::collect::labels::export::export_when_in;
    let dir = scratch();
    let e = dir.join("20261106T064704883Z");
    std::fs::create_dir_all(&e).unwrap();
    std::fs::write(
        e.join("export.json"),
        r#"{"frames":26,"train":17,"val":9,"formats":["yolo","benchmark"],
                "per_class":{"bicycle":1,"person":27}}"#,
    )
    .unwrap();
    let r = export_row(&e);
    assert_eq!(
        export_when_in(crate::clock::Zone::Utc, "20261106T064704883Z"),
        "2026-11-06 06:47 UTC"
    );
    let la: crate::clock::Zone = "America/Los_Angeles".parse().unwrap();
    assert_eq!(
        export_when_in(la, "20261106T064704883Z"),
        "2026-11-05 22:47 PST"
    );
    assert_eq!(
        export_when_in(la, "20261105T224704883-0800"),
        "2026-11-05 22:47 PST"
    );
    assert_eq!(export_when_in(la, "my-export"), "my-export");
    assert!(r.when.starts_with("2026-11-0"), "{}", r.when);
    assert_eq!(r.frames, Some(26));
    assert_eq!(r.split, "17 train, 9 held out");
    assert_eq!(r.classes, "person 27, bicycle 1");
    assert_eq!(r.formats, "yolo, benchmark");
    let plain = dir.join("my-export");
    std::fs::create_dir_all(&plain).unwrap();
    let r = export_row(&plain);
    assert_eq!((r.when.as_str(), r.frames), ("my-export", None));
    assert!(r.split.is_empty() && r.classes.is_empty());
}

/// N134: an `export.json` that is there and does not say how many frames it holds is not one that is
/// missing.
#[test]
fn an_unreadable_export_report_is_not_a_missing_one() {
    let dir = crate::test_dirs::TempDir::new("export-unread");
    let row = || {
        let r = export_row(&dir);
        (r.frames, r.report_unread)
    };
    let report = dir.join("export.json");
    assert_eq!(row(), (None, false), "missing");
    for bytes in ["{ not json", "", "{}"] {
        std::fs::write(&report, bytes).unwrap();
        assert_eq!(row(), (None, true), "{bytes:?}");
    }
    std::fs::write(&report, r#"{"frames": 0}"#).unwrap();
    assert_eq!(row(), (Some(0), false));
    // A folder in its place fails a read on every OS.
    std::fs::remove_file(&report).unwrap();
    std::fs::create_dir(&report).unwrap();
    assert_eq!(row(), (None, true));
}

/// N134: with the newest export's report unreadable nothing says how many frames are new since it, and with
/// nothing else to do the last step says why; it comes after every other step but "All caught up".
#[test]
fn an_unreadable_export_report_gives_no_advice_on_new_frames() {
    let known = Summary {
        frames_collected: 500,
        frames_reviewed: 500,
        exports: 1,
        runs: 1,
        ..counted()
    };
    assert_eq!(key(&known), "export");
    let unread = Summary {
        export_unread: true,
        ..known
    };
    let n = next_step(&unread);
    assert_eq!(
        (n.key, n.tab, n.link.as_str()),
        ("export_unread", DATASET, "/train/dataset#exports")
    );
    assert!(n.text.contains("is not known"), "{}", n.text);
    let few = Summary {
        frames_reviewed: 8,
        collecting: true,
        ..unread.clone()
    };
    assert_eq!(key(&few), "export_unread");
    // Nothing reviewed: nothing can be new.
    let none = Summary {
        frames_reviewed: 0,
        ..unread.clone()
    };
    assert_eq!(key(&none), "done");
    let failed = Summary {
        last_run_failed: true,
        ..unread.clone()
    };
    assert_eq!(key(&failed), "run_failed");
    let untrained = Summary {
        runs: 0,
        ..unread.clone()
    };
    assert_eq!(key(&untrained), "train");
    let review = Summary {
        frames_to_review: 5,
        frames_queued: 5,
        ..unread
    };
    assert_eq!(key(&review), "review");
}

/// N134: while something could not be read, the first step does not say that there are no frames.
#[test]
fn no_frames_yet_is_not_said_of_what_could_not_be_read() {
    for collecting in [false, true] {
        let text = |unreadable| {
            let n = next_step(&Summary {
                collecting,
                unreadable,
                ..counted()
            });
            n.text
        };
        let yet = |t: &str| t.contains("No frames yet") || t.contains("have arrived yet");
        assert!(yet(&text(0)), "{}", text(0));
        assert!(!yet(&text(2)), "{}", text(2));
        assert!(
            text(2).contains("frames in what could be read"),
            "{}",
            text(2)
        );
    }
}

/// N134: the strip's answer, the Dataset tab's Exports card and the Train tab's list tell a report without a
/// frame count from a missing one.
#[tokio::test]
async fn an_unreadable_export_report_is_said_on_the_dataset_tab() {
    const CHIP: &str = "export.json gives no frame count";
    let dir = crate::test_dirs::TempDir::new("export-unread-tab");
    let export = dir.join("training/exports/20261106T064704883Z");
    std::fs::create_dir_all(&export).unwrap();
    std::fs::write(export.join("classes.txt"), "person\n").unwrap();
    let state = state_in(&dir);
    let said = async || {
        let (s, _) = summary_of(&state, Duration::ZERO, Duration::ZERO);
        let (_, html) = get_text(&state, "/train/dataset").await;
        assert!(html.contains("20261106T064704883Z"), "{html}");
        let (_, train) = get_text(&state, "/train/train").await;
        assert!(train.contains("20261106T064704883Z"), "{train}");
        (
            s.exported_frames,
            s.export_unread,
            html.contains(CHIP),
            train.contains(CHIP),
        )
    };
    assert_eq!(said().await, (0, false, false, false), "missing");
    for bytes in ["{ not json", "{}"] {
        std::fs::write(export.join("export.json"), bytes).unwrap();
        assert_eq!(said().await, (0, true, true, true), "{bytes}");
    }
    std::fs::write(export.join("export.json"), r#"{"frames": 26}"#).unwrap();
    assert_eq!(said().await, (26, false, false, false));
}

/// N134: files and folders the walk could not read are said on the Dataset tab and in the strip's
/// answer; the boxes are then not "none yet".
#[tokio::test]
async fn what_the_walk_could_not_read_is_said() {
    use crate::collect::labels::bulk::test_support::put_frame_at;
    assert_eq!(unread_line(0), None);
    assert_eq!(
        unread_line(1).unwrap(),
        "1 file or folder could not be read, so the counts here may be too low."
    );
    let said = async |dir: &crate::test_dirs::TempDir| {
        let state = state_in(dir);
        walk_finished(&state);
        let (s, body) = get_text(&state, "/v1/train/summary").await;
        assert_eq!(s, StatusCode::OK);
        let v: serde_json::Value = serde_json::from_str(&body).unwrap();
        let (_, html) = get_text(&state, "/train/dataset").await;
        (v["summary"]["unreadable"].as_u64(), html)
    };
    let whole = crate::test_dirs::TempDir::new("train-read");
    let broken = crate::test_dirs::TempDir::new("train-unread");
    for dir in [&whole, &broken] {
        for camera in ["a", "b"] {
            put_frame_at(&dir.join("dataset"), camera, "f1", (64, 48), None, vec![]);
        }
    }
    let ir = broken.join("dataset").join("ir");
    std::fs::write(ir.join("a/2026-10-21/f1.labels.json"), b"{ not json").unwrap();
    let _broken = crate::collect::layout::break_off(&ir.join("b"), 0);
    let (n, html) = said(&whole).await;
    assert_eq!(n, Some(0));
    assert!(html.contains("No reviewed boxes yet in"), "{html}");
    assert!(!html.contains("coverage-unread"), "{html}");
    let (n, html) = said(&broken).await;
    assert_eq!(n, Some(2));
    assert!(html.contains(&unread_line(2).unwrap()), "{html}");
    assert!(!html.contains("No reviewed boxes yet"), "{html}");
    assert!(
        html.contains("No reviewed boxes in what could be read of"),
        "{html}"
    );
}

#[test]
fn coverage_lists_classes_by_boxes_and_folds_the_cameras_past_the_limit() {
    let mut t = Tally::default();
    let mut person = queue::ClassCoverage {
        boxes: 12,
        ..Default::default()
    };
    person.by_scene.insert("day".into(), 9);
    person.by_scene.insert("ir".into(), 3);
    for i in 0..10 {
        person
            .by_camera
            .insert(format!("cam{i}"), if i < 2 { 2 } else { 1 });
    }
    t.coverage.insert("person".into(), person);
    t.coverage.insert(
        "car".into(),
        queue::ClassCoverage {
            boxes: 1,
            by_scene: [("night".to_string(), 1)].into(),
            by_camera: [("cam0".to_string(), 1)].into(),
        },
    );
    let one = |n: u64, cam: &str| queue::ClassCoverage {
        boxes: n,
        by_scene: [("day".to_string(), n)].into(),
        by_camera: [(cam.to_string(), n)].into(),
    };
    // Spellings of one class merge into the list's; classes off the list and hidden ones
    // count nowhere, as an export and the Refine tab's Coverage card count them.
    t.coverage.insert("motorbike".into(), one(2, "cam0"));
    t.coverage.insert("motorcycle".into(), one(1, "cam1"));
    t.coverage.insert("toilet".into(), one(5, "cam0"));
    t.coverage.insert("dog".into(), one(4, "cam0"));
    let classes: Vec<String> = ["person", "car", "motorcycle", "dog"]
        .iter()
        .map(|c| (*c).to_string())
        .collect();
    let hidden = vec!["dog".to_string()];
    let wanted = crate::collect::labels::bulk::Wanted {
        classes: &classes,
        hidden: &hidden,
    };
    let merged = wanted_coverage(&t, &wanted);
    assert_eq!(
        merged.keys().map(String::as_str).collect::<Vec<_>>(),
        ["car", "motorcycle", "person"]
    );
    assert_eq!(merged["motorcycle"].boxes, 3);
    assert_eq!(merged["motorcycle"].by_camera["cam0"], 2);
    let (rows, cameras, other) = coverage(&merged);
    assert_eq!(rows[0].class, "person");
    assert_eq!(rows[0].scenes, vec![9, 0, 3], "{SCENES:?}");
    assert_eq!(cameras.len(), COVERAGE_CAMERAS);
    assert!(other);
    assert_eq!(rows[0].other, 2);
    assert_eq!(rows[1].class, "motorcycle");
    assert_eq!(rows[2].scenes, vec![0, 1, 0]);
}

/// The tabs' URLs as a server sees them.
const PAGES: [(&str, &str); 9] = [
    ("/train/collect", "collect"),
    ("/train/import", "import"),
    ("/train/autolabel", "autolabel"),
    ("/train/review", "review"),
    ("/train/refine", "refine"),
    ("/train/dataset", "dataset"),
    ("/train/train", "train"),
    ("/train/models", "models"),
    ("/train/jobs", "jobs"),
];

/// A folder of its own for a test (under the system's temp folder).
fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_area_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A state whose dataset, training and download folders are `dir`'s.
fn state_in(dir: &Path) -> Arc<AppState> {
    let dir = dir.to_path_buf();
    test_state_with(move |c| {
        c.download_dir = Some(dir.clone());
        c.collect.dir = Some(dir.join("dataset"));
        c.training.dir = Some(dir.join("training"));
    })
}

/// Finishes the first walk of `state`'s review folder: `GET /train` waits 400 ms for it and
/// the summary not at all, a busy machine can take longer, and what is kept is answered at
/// once however old.
fn walk_finished(state: &AppState) {
    let config = state.config_read().clone();
    let dir = config.collect.resolved_review_dir(&config.data_root());
    assert!(
        tally_of(&dir, Duration::from_secs(60)).is_some(),
        "no walk of {} in 60 s",
        dir.display()
    );
}

/// QA-237: the strip's words for each job kind, derived from [`TaskKind::noun`], read as they
/// did when each was written out.
#[test]
fn each_job_kind_is_named_with_its_article() {
    let words: Vec<String> = [
        TaskKind::Import,
        TaskKind::Autolabel,
        TaskKind::Overlaps,
        TaskKind::Refine,
    ]
    .into_iter()
    .map(|k| with_article(k.noun()))
    .collect();
    assert_eq!(
        words,
        [
            "An import",
            "An auto-label run",
            "An overlap check",
            "A refine check"
        ]
    );
}

#[test]
fn the_size_floor_line_names_the_floor_or_is_absent() {
    use crate::collect::labels::SizeFloor;
    let line = |px: f32, input: u32| size_floor_line(Some(SizeFloor { px, input }));
    assert_eq!(
        line(10.0, 384).as_deref(),
        Some(
            "Size floor: objects under 10 px at 384 are exported as ignore regions (out of the \
                 YOLO labels, listed in ignore.json, marked difficult in COCO), while the \
                 X-AnyLabeling format keeps them as boxes."
        )
    );
    // The f32's tail is dropped, as the Refine tab prints it.
    assert!(line(7.3, 640).unwrap().contains("under 7.3 px at 640"));
    assert!(line(7.25, 640).unwrap().contains("under 7.25 px at 640"));
    assert_eq!(size_floor_line(None), None);
    assert_eq!(line(0.0, 384), None, "a floor that is off says nothing");
    assert_eq!(line(10.0, 0), None);
}

#[tokio::test]
async fn the_export_card_has_the_open_suggestions_line_and_the_saved_floor() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, html) = get_text(&state, "/train/dataset").await;
    assert_eq!(s, StatusCode::OK);
    // The line is there for the script to fill, hidden, before the Export button; no floor,
    // no floor line.
    let open = html.find("id=\"export-open\"").expect("open line");
    let button = html
        .find("<button type=\"submit\">Export</button>")
        .unwrap();
    assert!(open < button);
    assert!(html[open..button].contains("hidden"));
    assert!(!html.contains("id=\"export-size-floor\""));
    assert!(!html.contains("Size floor:"));
    // A saved floor shows, before the button too.
    let dir2 = scratch();
    let state = {
        let dir = dir2.clone();
        test_state_with(move |c| {
            c.download_dir = Some(dir.clone());
            c.collect.dir = Some(dir.join("dataset"));
            c.training.dir = Some(dir.join("training"));
            c.collect.size_floor = Some(crate::collect::labels::SizeFloor {
                px: 10.0,
                input: 384,
            });
        })
    };
    let (_, html) = get_text(&state, "/train/dataset").await;
    let at = html.find("id=\"export-size-floor\"").expect("floor line");
    let button = html
        .find("<button type=\"submit\">Export</button>")
        .unwrap();
    assert!(at < button);
    assert!(html.contains(
        "Size floor: objects under 10 px at 384 are exported as ignore regions (out of the \
             YOLO labels, listed in ignore.json, marked difficult in COCO), while the \
             X-AnyLabeling format keeps them as boxes."
    ));
    assert!(html.contains("/static/train-dataset.js?v="));
}

/// Review round 1 of P1: with the folder under review missing, what the reviewed boxes cover is not
/// known, not "none yet".
#[tokio::test]
async fn the_coverage_of_a_missing_folder_is_not_known() {
    for review in [true, false] {
        let dir = scratch();
        let gone = dir.join("drive").join("dataset");
        let state = {
            let (dir, gone) = (dir.clone(), gone.clone());
            test_state_with(move |c| {
                c.download_dir = Some(dir.clone());
                c.training.dir = Some(dir.join("training"));
                if review {
                    c.collect.review_dir = Some(gone);
                } else {
                    c.collect.dir = Some(gone);
                }
            })
        };
        let (s, html) = get_text(&state, "/train/dataset").await;
        assert_eq!(s, StatusCode::OK);
        assert!(!html.contains("No reviewed boxes yet"), "{html}");
        assert!(
            html.contains("Not known while the folder under review is not available"),
            "{html}"
        );
        assert!(!gone.exists());
    }
}

#[tokio::test]
async fn a_saved_folder_is_trained_on_as_saved_and_a_missing_one_not_at_all() {
    let dir = scratch();
    std::fs::create_dir_all(dir.join("mine")).unwrap();
    let state = {
        let dir = dir.clone();
        test_state_with(move |c| {
            c.download_dir = Some(dir.clone());
            c.collect.dir = Some(dir.join("dataset"));
            c.training.dir = Some(dir.join("training"));
            c.training.datasets = vec!["mine".into(), "gone".into()];
        })
    };
    let (_, html) = get_text(&state, "/train/dataset").await;
    // The relative path as saved: the Train tab ticks that row, never a second spelling.
    assert!(
        html.contains("href=\"/train/train?dataset=mine\""),
        "{html}"
    );
    assert_eq!(html.matches(">Train on it</a>").count(), 1, "{html}");
    assert!(html.contains("folder missing"));
}
async fn status_and_location(state: &Arc<AppState>, url: &str) -> (StatusCode, String) {
    let (s, h, _) = call(state, Request::get(url).body(Body::empty()).unwrap()).await;
    let at = h
        .get(header::LOCATION)
        .and_then(|v| v.to_str().ok())
        .unwrap_or_default()
        .to_string();
    (s, at)
}

#[tokio::test]
async fn train_goes_to_the_tab_of_the_next_step() {
    let dir = scratch();
    let state = state_in(&dir);
    let _queue = own_queue(&state).await;
    walk_finished(&state);
    let (s, at) = status_and_location(&state, "/train").await;
    assert_eq!(s, StatusCode::TEMPORARY_REDIRECT);
    assert_eq!(at, "/train/collect");
}

#[tokio::test]
async fn the_summary_route_answers_counts_and_a_next_step() {
    let dir = scratch();
    let state = state_in(&dir);
    let _queue = own_queue(&state).await;
    walk_finished(&state);
    let (s, body) = get_text(&state, "/v1/train/summary").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["success"], true);
    assert_eq!(v["summary"]["counted"], true, "{v}");
    assert_eq!(v["summary"]["frames_to_review"], 0);
    assert_eq!(v["next"]["key"], "start_collecting");
    assert_eq!(v["next"]["link"], "/train/collect");
}

#[tokio::test]
async fn the_jobs_route_answers_with_no_queue_yet() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, body) = get_text(&state, "/v1/train/jobs").await;
    assert_eq!(s, StatusCode::OK);
    let v: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["success"], true);
    assert!(v["jobs"]["active"].is_array(), "{v}");
    assert!(v["jobs"]["queued"].is_array(), "{v}");
}

#[tokio::test]
async fn the_jobs_tab_says_when_nothing_runs_and_every_tab_links_to_it() {
    let dir = scratch();
    let state = state_in(&dir);
    let (s, html) = get_text(&state, "/train/jobs").await;
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains(r#"id="train-jobs-empty""#), "{html}");
    assert!(html.contains(r#"id="train-jobs""#), "{html}");
    for (url, _) in PAGES {
        let (_, page) = get_text(&state, url).await;
        assert!(page.contains(r#"<a href="/train/jobs""#), "{url}");
        // A running or paused job shows on the rail's Jobs item (shell.js).
        assert!(page.contains(r#"data-badge="jobs""#), "{url}");
    }
}

#[tokio::test]
async fn every_tab_renders_with_its_assets_and_the_nav_marks_it() {
    let dir = scratch();
    let state = state_in(&dir);
    for (url, tab) in PAGES {
        let (s, html) = get_text(&state, url).await;
        assert_eq!(s, StatusCode::OK, "{url}");
        assert!(html.contains("href=\"/train/collect\""), "{url}: rail");
        assert!(
            html.contains(&format!("<a href=\"{url}\" aria-current=\"page\">")),
            "{url}: its rail item"
        );
        assert!(html.contains(&format!("id=\"train-strip\" data-tab=\"{tab}\"")));
        let mut rest = html.as_str();
        let mut seen = 0;
        while let Some(i) = rest.find("/static/") {
            rest = &rest[i..];
            let end = rest.find('"').unwrap();
            let (path, after) = rest.split_at(end);
            rest = after;
            let tag = crate::server::pages::asset_tag();
            assert!(
                path.ends_with(&format!("?v={tag}")),
                "{url}: {path} has no tag"
            );
            let (s, _) = get_text(&state, path).await;
            assert_eq!(s, StatusCode::OK, "{url}: {path}");
            seen += 1;
        }
        assert!(seen >= 3, "{url}: {seen} assets");
    }
}

/// What a tab must and must not hold: the split of the old pages.
#[tokio::test]
async fn each_tab_holds_its_own_content() {
    let dir = scratch();
    let state = state_in(&dir);
    let cases: [(&str, &[&str], &[&str]); 9] = [
        (
            "/train/collect",
            &["action=\"/train/collect/settings\"", "name=\"enabled\""],
            &["id=\"rv-export\"", "id=\"import-form\""],
        ),
        (
            "/train/import",
            &["id=\"import-form\"", "id=\"jobs\""],
            &["id=\"autolabel-form\"", "id=\"train\""],
        ),
        (
            "/train/autolabel",
            &["id=\"autolabel-form\"", "id=\"jobs\"", "id=\"al-advanced\""],
            &["id=\"import-form\"", "id=\"train\""],
        ),
        (
            "/train/review",
            &[
                "id=\"rv-canvas\"",
                "id=\"rv-filters\"",
                "id=\"rv-bulk\"",
                "id=\"rv-autolabel-link\"",
            ],
            &[
                "id=\"rv-autolabel\"",
                "id=\"rv-export\"",
                "id=\"rv-classes\"",
                "id=\"jobs\"",
            ],
        ),
        (
            "/train/refine",
            &[
                "id=\"refine-form\"",
                "id=\"refine-findings\"",
                "id=\"refine-coverage\"",
                "id=\"jobs\"",
            ],
            &["id=\"rv-canvas\"", "id=\"autolabel-form\""],
        ),
        (
            "/train/dataset",
            &[
                "id=\"rv-export\"",
                "id=\"rv-import\"",
                "id=\"rv-classes\"",
                "id=\"coverage\"",
            ],
            &["id=\"rv-canvas\"", "id=\"jobs\""],
        ),
        (
            "/train/train",
            &["id=\"train\"", "id=\"jobs\"", "id=\"train-advanced\""],
            &["id=\"import-form\"", "id=\"use\""],
        ),
        (
            "/train/models",
            &["id=\"use\""],
            &["id=\"train\"", "id=\"autolabel-form\"", "id=\"jobs\""],
        ),
        (
            "/train/jobs",
            &["id=\"train-jobs\"", "id=\"history\""],
            &["id=\"use\"", "id=\"train\"", "id=\"jobs\""],
        ),
    ];
    for (url, has, hasnt) in cases {
        let (_, html) = get_text(&state, url).await;
        for h in has {
            assert!(html.contains(h), "{url} should hold {h}");
        }
        for h in hasnt {
            assert!(!html.contains(h), "{url} should not hold {h}");
        }
    }
}

/// A form's answer is the tab it belongs to, whichever address it posted to.
#[tokio::test]
async fn forms_answer_with_their_tab() {
    // These forms reach `training::service`, which moves the process's queue to this test's
    // folder and would replace the jobs another test is waiting on.
    let _queue = QUEUE_TEST_LOCK.lock().await;
    let dir = scratch();
    let state = state_in(&dir);
    let on_tab = |html: &str, tab: &str| html.contains(&format!("data-tab=\"{tab}\""));
    for (url, form, tab) in [
        ("/train/train/queue", "dataset=%2Fx", "train"),
        ("/train/train/datasets", "add=%2Fno%2Fsuch", "train"),
        ("/train/import/start", "source=path", "import"),
        ("/train/autolabel/start", "mode=model", "autolabel"),
        ("/train/models/use", "id=nope&role=night", "models"),
        ("/train/models/revert", "forget=1", "models"),
        ("/train/jobs/cancel", "id=nope", "train"),
        ("/train/jobs/cancel", "id=nope&tab=import", "import"),
        ("/train/jobs/pause", "id=nope&tab=autolabel", "autolabel"),
        ("/train/jobs/remove", "id=nope&tab=models", "models"),
        ("/train/collect/settings", "enabled=on&max_gb=0", "collect"),
    ] {
        let (_, _, b) = call(&state, post_form(url, form, true)).await;
        let html = String::from_utf8(b).unwrap();
        assert!(on_tab(&html, tab), "{url} {form}: not on {tab}");
    }
}

#[test]
fn a_walk_answers_and_is_kept_while_the_next_one_runs() {
    let dir = scratch();
    let first = tally_of(&dir, Duration::from_secs(60)).expect("a walk of an empty folder");
    assert_eq!(first.frames, 0);
    // Kept: the same answer, no new walk needed.
    let again = tally_of(&dir, Duration::ZERO).unwrap();
    assert!(Arc::ptr_eq(&first, &again));
    // Past its time it still answers at once, while a new walk runs behind it.
    let old = Instant::now().checked_sub(Duration::from_secs(60)).unwrap();
    if let Some(k) = KEPT.lock_recover().get_mut(&dir) {
        k.done.as_mut().unwrap().0 = old;
    }
    let stale = tally_of(&dir, Duration::ZERO).unwrap();
    assert!(Arc::ptr_eq(&first, &stale));
}

/// QA-092: a walk whose thread the OS refuses leaves the folder not walking, so the next ask
/// starts one (it stayed "counting" until a restart, and the handler panicked).
#[test]
fn a_walk_whose_thread_fails_to_start_is_tried_again() {
    let dir = scratch();
    let refused: SpawnWalk = |_| Err(std::io::Error::other("no threads left"));
    assert!(walked_with(&dir, Duration::from_secs(1), Duration::ZERO, refused).is_none());
    assert!(!KEPT.lock_recover().get(&dir).unwrap().walking);
    let w = walked_with(&dir, Duration::from_secs(60), Duration::ZERO, spawn_walk).expect("walked");
    assert_eq!(w.0.frames, 0);
}

/// The rail's asks off the Train tabs ([`RAIL_GAP`]): an answer younger than the gap serves
/// without a walk, past [`keep_for`] and after a rescan too (whose mark stays for a Train
/// tab's ask); an older one starts a walk.
#[test]
fn a_rail_ask_walks_at_most_once_per_gap() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static STARTS: AtomicUsize = AtomicUsize::new(0);
    // Counts the walk without running it (it would wait for the lock `walked_with` holds).
    let counting: SpawnWalk = |_| {
        STARTS.fetch_add(1, Ordering::SeqCst);
        Ok(())
    };
    let dir = scratch();
    let first = tally_of(&dir, Duration::from_secs(60)).expect("walked");
    // The kept answer made `secs` ago, no walk running.
    let made_ago = |secs: u64| {
        let mut kept = KEPT.lock_recover();
        let k = kept.get_mut(&dir).unwrap();
        k.walking = false;
        k.done.as_mut().unwrap().0 = Instant::now()
            .checked_sub(Duration::from_secs(secs))
            .unwrap();
    };
    let walks = |gap: Duration| {
        let before = STARTS.load(Ordering::SeqCst);
        let w = walked_with(&dir, Duration::ZERO, gap, counting).expect("kept");
        assert!(Arc::ptr_eq(&w.0, &first), "the kept answer serves");
        STARTS.load(Ordering::SeqCst) - before
    };
    made_ago(60); // past keep_for of a quick walk (10 s)
    assert_eq!(walks(RAIL_GAP), 0, "a rail ask inside the gap");
    assert_eq!(walks(Duration::ZERO), 1, "a Train tab's ask");
    made_ago(60);
    forget_tally(&dir);
    assert_eq!(walks(RAIL_GAP), 0, "a rescan waits for the gap");
    assert!(
        KEPT.lock_recover().get(&dir).unwrap().redo,
        "its mark stays"
    );
    assert_eq!(walks(Duration::ZERO), 1, "for a Train tab's ask");
    made_ago(RAIL_GAP.as_secs() + 1);
    assert_eq!(walks(RAIL_GAP), 1, "past the gap");
    KEPT.lock_recover().get_mut(&dir).unwrap().walking = false;
}

/// A rescan: the kept answer still serves at once, a new walk starts; one running at the
/// drop is not taken as fresh.
#[test]
fn a_forgotten_tally_is_walked_again_and_serves_meanwhile() {
    let dir = scratch();
    let first = tally_of(&dir, Duration::from_secs(60)).unwrap();
    forget_tally(&dir);
    let served = tally_of(&dir, Duration::ZERO).unwrap();
    assert!(Arc::ptr_eq(&first, &served), "served while the walk runs");
    let walk_in = |was: &Arc<Tally>| {
        let until = Instant::now() + Duration::from_secs(30);
        loop {
            {
                let kept = KEPT.lock_recover();
                let k = kept.get(&dir).unwrap();
                let now = k.done.as_ref().map(|d| d.2.0.clone()).unwrap();
                if !k.walking && !Arc::ptr_eq(&now, was) {
                    return now;
                }
            }
            assert!(Instant::now() < until, "no new walk");
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    let second = walk_in(&first);
    // A drop while a walk runs: its answer lands, and is not fresh.
    KEPT.lock_recover().get_mut(&dir).unwrap().walking = true;
    forget_tally(&dir);
    KEPT.lock_recover().get_mut(&dir).unwrap().walking = false;
    tally_of(&dir, Duration::ZERO).unwrap();
    let third = walk_in(&second);
    // Walked after the drop: fresh, kept.
    let again = tally_of(&dir, Duration::ZERO).unwrap();
    assert!(Arc::ptr_eq(&third, &again));
}

/// RA-099: other folders' answers past their time go, at most [`KEPT_MAX`] folders stay
/// (the oldest answers go first), and neither the asked folder nor one being walked is ever
/// dropped.
#[test]
fn kept_walks_are_pruned_but_never_the_asked_or_a_walking_one() {
    let now = Instant::now();
    let ago = |s: u64| now.checked_sub(Duration::from_secs(s)).unwrap();
    let walked = || (Arc::new(Tally::default()), Arc::new(AutoGap::default()));
    let done = |at: Instant| Kept {
        done: Some((at, Duration::from_millis(5), walked())),
        ..Kept::default()
    };
    let p = |n: &str| PathBuf::from(n);
    let mut kept = BTreeMap::new();
    kept.insert(p("asked"), done(ago(600)));
    kept.insert(p("stale"), done(ago(600)));
    kept.insert(
        p("walking"),
        Kept {
            walking: true,
            ..done(ago(600))
        },
    );
    kept.insert(p("failed"), Kept::default());
    kept.insert(p("fresh"), done(ago(1)));
    prune_kept(&mut kept, Path::new("asked"), now, KEPT_MAX);
    let names: Vec<_> = kept.keys().cloned().collect();
    assert_eq!(names, [p("asked"), p("fresh"), p("walking")]);

    // Past the cap: the oldest answers go, the asked and walking ones stay.
    for i in 0..6 {
        kept.insert(p(&format!("f{i}")), done(ago(9 - i)));
    }
    prune_kept(&mut kept, Path::new("asked"), now, KEPT_MAX);
    assert_eq!(kept.len(), KEPT_MAX);
    assert!(kept.contains_key(&p("asked")) && kept.contains_key(&p("walking")));
    assert!(kept.contains_key(&p("fresh")), "the newest answer");
    assert!(kept.contains_key(&p("f5")), "the next newest");

    // Every other entry walking: over the cap rather than drop one.
    let mut busy: BTreeMap<PathBuf, Kept> = (0..6)
        .map(|i| {
            (
                p(&format!("w{i}")),
                Kept {
                    walking: true,
                    ..Kept::default()
                },
            )
        })
        .collect();
    prune_kept(&mut busy, Path::new("w0"), now, KEPT_MAX);
    assert_eq!(busy.len(), 6);
}

#[test]
fn slow_walks_are_kept_longer() {
    assert_eq!(keep_for(Duration::from_millis(5)), Duration::from_secs(10));
    assert_eq!(keep_for(Duration::from_secs(3)), Duration::from_secs(60));
}

/// Rescan folder sits in the folder form, after its submit button, as a plain button (Enter
/// in the path still submits "Review this folder"), with no inline handler or style.
#[tokio::test]
async fn the_review_tab_has_its_rescan_button_in_the_folder_form() {
    let dir = scratch();
    let state = state_in(&dir);
    let (_, html) = get_text(&state, "/train/review").await;
    let form = html
        .find("<form id=\"rv-folder\"")
        .expect("the folder form");
    let end = form + html[form..].find("</form>").unwrap();
    let button = html.find("id=\"rv-rescan\"").expect("the rescan button");
    assert!(form < button && button < end, "inside #rv-folder");
    assert_eq!(html.matches("id=\"rv-rescan\"").count(), 1);
    let submit = form + html[form..end].find("type=\"submit\"").unwrap();
    assert!(submit < button, "after the submit button");
    let open = html[..button].rfind('<').unwrap();
    let tag = &html[open..button + html[button..].find('>').unwrap()];
    assert!(tag.starts_with("<button type=\"button\""), "{tag}");
    assert!(!tag.contains(" on") && !tag.contains("style="), "{tag}");
    assert!(html[button..end].contains(">Rescan folder</button>"));
}

#[tokio::test]
async fn the_advanced_sections_start_closed() {
    let dir = scratch();
    let state = state_in(&dir);
    let (_, html) = get_text(&state, "/train/autolabel").await;
    assert!(html.contains("<details class=\"tr-more\" id=\"al-advanced\">"));
    let (_, html) = get_text(&state, "/train/train").await;
    assert!(html.contains("<details class=\"tr-more\" id=\"train-advanced\">"));
    let (_, html) = get_text(&state, "/train/collect").await;
    assert!(html.contains("<details class=\"tr-more\" id=\"collect-advanced\">"));
    let (_, html) = get_text(&state, "/train/review").await;
    // Review's help is one line and its colours a legend under the frame, nothing to open.
    assert!(html.contains("<p class=\"rv-help muted\">"));
    assert!(html.contains("<p class=\"rv-legend\" role=\"group\""));
    assert!(html.contains("<details class=\"card rv-bulk\" id=\"rv-bulk\">"));
    assert!(html.contains("<details id=\"rv-stats\" class=\"rv-stats\">"));
}
