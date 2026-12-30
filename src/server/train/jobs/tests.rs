//! Tests of the Jobs tab's live list ([`super`]): the line of each kind of job, times and links.

use super::*;
use crate::training::dataset::SceneFilter;
use crate::training::task::TaskKind;

const NO_CLOCK: fn(&str) -> Option<JobTiming> = |_| None;

/// Nothing beside the queue.
fn none() -> Beside {
    Beside::default()
}

fn clock(elapsed_s: f64, step_left_s: Option<f64>) -> JobTiming {
    JobTiming {
        elapsed_s,
        paused_s: 0.0,
        step_left_s,
    }
}

fn task(id: &str, kind: TaskKind, state: RunState) -> TaskRecord {
    TaskRecord {
        id: id.into(),
        kind,
        title: "Label 900 frames".into(),
        created: String::new(),
        state,
        stage: Some("labelling".into()),
        step: 4,
        steps: 5,
        percent: 72,
        detail: "312 of 900 frames".into(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    }
}

fn run(id: &str, state: RunState) -> RunRecord {
    runs::tests::record(id, SceneFilter::default(), None, state, None)
}

#[test]
fn a_task_line_says_step_detail_time_and_where_it_lives() {
    let tasks = [task("t1", TaskKind::Autolabel, RunState::Running)];
    let v = view(&[], &tasks, &|_| Some(clock(300.0, Some(720.0))), &none());
    assert_eq!(v.active.len(), 1);
    let l = &v.active[0];
    assert_eq!(l.kind, "Auto-label");
    assert_eq!(l.step, "Step 4 of 5");
    assert_eq!(l.phase, "Labelling");
    assert_eq!(l.detail, "312 of 900 frames");
    assert_eq!(l.percent, 72);
    assert_eq!(l.time, "about 12 min left in this step");
    assert_eq!(l.tab, "Jobs");
    assert_eq!(l.link, "/train/jobs#job-t1");
}

#[test]
fn each_job_links_to_its_row_in_the_history_and_a_check_to_its_card() {
    let tasks = [
        task("i", TaskKind::Import, RunState::Running),
        task("o", TaskKind::Overlaps, RunState::Paused),
        task("f", TaskKind::Refine, RunState::Running),
    ];
    let runs = [run("r", RunState::Running)];
    let v = view(&runs, &tasks, &NO_CLOCK, &none());
    let links: Vec<_> = v.active.iter().map(|l| l.link.as_str()).collect();
    assert_eq!(
        links,
        [
            "/train/jobs#job-r",
            "/train/jobs#job-i",
            "/train/jobs#job-o",
            "/train/refine#job-f"
        ]
    );
    // The tab the link names: the Jobs tab's history, the Refine card for a dataset check.
    let tabs: Vec<_> = v.active.iter().map(|l| l.tab).collect();
    assert_eq!(tabs, ["Jobs", "Jobs", "Jobs", "Refine"]);
    assert!(v.active[2].paused);
}

#[test]
fn only_the_last_step_speaks_for_the_whole_job() {
    let mut t = task("t", TaskKind::Import, RunState::Running);
    t.step = 7;
    t.steps = 7;
    let v = view(&[], &[t], &|_| Some(clock(10.0, Some(30.0))), &none());
    assert_eq!(v.active[0].time, "under a minute left");
}

#[test]
fn with_no_estimate_the_line_says_how_long_it_ran() {
    let t = clock(180.0, None);
    assert_eq!(time_text(false, false, Some(t), None), "running for 3 min");
    assert_eq!(time_text(false, false, None, None), "starting");
    assert_eq!(
        time_text(true, false, Some(clock(180.0, Some(60.0))), None),
        "paused after 3 min"
    );
}

#[test]
fn training_time_is_a_range_from_its_epochs_not_the_steps_percent() {
    let p = TrainProgress {
        epoch: 11,
        epochs: 50,
        elapsed_s: 1100.0,
        stop_epoch: Some(20),
        ..TrainProgress::default()
    };
    let t = clock(1200.0, Some(5.0));
    assert_eq!(
        time_text(false, false, Some(t), Some(&p)),
        "18 min to 73 min of training left"
    );
    // Before the first batch, and during the export: no guess from the stage's percent.
    let none = TrainProgress::default();
    assert_eq!(
        time_text(false, false, Some(t), Some(&none)),
        "running for 20 min"
    );
}

#[test]
fn a_training_range_collapses_when_its_ends_meet() {
    assert_eq!(
        training_time(1000.0, 1000.0),
        "about 17 min of training left"
    );
    assert_eq!(training_time(20.0, 1000.0), "up to 17 min of training left");
    assert_eq!(training_time(10.0, 30.0), "under a minute of training left");
}

#[test]
fn queued_jobs_are_listed_with_a_link_and_finished_ones_not_at_all() {
    let mut after = task("a", TaskKind::Autolabel, RunState::Queued);
    after.after = Some("imp1".into());
    after.stage = None;
    after.step = 0;
    after.detail = String::new();
    let tasks = [
        after,
        task("imp1", TaskKind::Import, RunState::Done),
        task("c", TaskKind::Import, RunState::Queued),
        task("d", TaskKind::Import, RunState::Done),
        task("e", TaskKind::Overlaps, RunState::Failed),
    ];
    let runs = [
        run("r1", RunState::Queued),
        run("r2", RunState::Cancelled),
        run("r3", RunState::Done),
    ];
    let v = view(&runs, &tasks, &NO_CLOCK, &none());
    assert!(v.active.is_empty());
    let q: Vec<_> = v
        .queued
        .iter()
        .map(|q| (q.id.as_str(), q.time.as_str(), q.link.as_str(), q.queued))
        .collect();
    assert_eq!(
        q,
        [
            ("r1", WAITING, "/train/jobs#job-r1", true),
            (
                "a",
                "starts after Label 900 frames",
                "/train/jobs#job-a",
                true
            ),
            ("c", WAITING, "/train/jobs#job-c", true),
        ]
    );
    assert_eq!(v.queued[1].step, "");
}

#[test]
fn a_follower_gets_its_task_without_log_or_result_and_the_full_answer_stays() {
    let mut done = task("d", TaskKind::Autolabel, RunState::Done);
    done.log = vec!["a long line".into(); 50];
    done.result = Some(serde_json::json!({ "frames": 900 }));
    done.summary = Some("labelled 900 frames".into());
    let tasks = [done, task("o", TaskKind::Overlaps, RunState::Running)];
    let plain = answer(&[], &tasks, &NO_CLOCK, &none(), &JobsQuery::default());
    assert!(plain.get("task").is_none() && plain.get("tasks").is_none());
    assert_eq!(
        plain["jobs"],
        serde_json::to_value(view(&[], &tasks, &NO_CLOCK, &none())).unwrap()
    );
    let q = JobsQuery {
        task: Some("d".into()),
        tasks: Some("busy".into()),
    };
    let v = answer(&[], &tasks, &NO_CLOCK, &none(), &q);
    assert_eq!(v["task"]["state"], "done");
    assert_eq!(v["task"]["summary"], "labelled 900 frames");
    assert!(v["task"].get("log").is_none() && v["task"].get("result").is_none());
    let busy: Vec<_> = v["tasks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["id"].clone())
        .collect();
    assert_eq!(busy, ["o"]);
    assert_eq!(v["tasks"][0]["kind"], "overlaps");
    let gone = JobsQuery {
        task: Some("nope".into()),
        tasks: None,
    };
    assert!(answer(&[], &tasks, &NO_CLOCK, &none(), &gone)["task"].is_null());
}

fn export_status(id: &'static str, state: ExportState, started: Option<Instant>) -> ExportStatus {
    ExportStatus {
        id,
        title: "YOLO26 s",
        state,
        log: vec!["a child line".into()],
        started,
    }
}

/// Everything beside the queue at once: an export of the Dataset tab, a benchmark run, a
/// running and a queued model export, beside a training run.
fn busy_beside() -> (
    Beside,
    Arc<crate::server::side_jobs::SideJobs>,
    crate::server::side_jobs::SideJob,
) {
    use crate::benchmark::service::ProgressView;
    use crate::resources::export::Stage;
    use crate::server::side_jobs::{SideJobs, SideKind, export_report};
    let now = Instant::now();
    let ago = |s: u64| now.checked_sub(std::time::Duration::from_secs(s)).unwrap();
    let jobs = Arc::new(SideJobs::default());
    let job = jobs.start(SideKind::DatasetExport, "YOLO, COCO to D:/exports/a".into());
    job.report(export_report(
        crate::collect::labels::export::ExportStep::Writing { done: 50, of: 100 },
    ));
    let beside = Beside {
        side: jobs.views(now),
        benchmark: Some(BenchRunning {
            models: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            progress: Some(ProgressView {
                stage: "benchmark".into(),
                model: "a".into(),
                device: "openvino:gpu".into(),
                phase: "timing".into(),
                done: 40,
                total: 200,
                runs_done: 2,
                runs_total: 8,
                percent: 31.6,
                eta_secs: Some(600.0),
                ..ProgressView::default()
            }),
            started: Some(ago(300)),
        }),
        exports: vec![
            export_status(
                "model:yolo26s",
                ExportState::Running {
                    stage: Stage::Packages,
                    step: 3,
                    steps: 8,
                    percent: 40,
                    detail: "downloading torch".into(),
                },
                Some(ago(240)),
            ),
            export_status("model:yolo26m", ExportState::Queued, None),
        ],
        now,
    };
    (beside, jobs, job)
}

#[test]
fn exports_imports_benchmarks_and_model_exports_are_listed_beside_the_queue() {
    let (beside, _jobs, _job) = busy_beside();
    let runs = [run("r", RunState::Running)];
    let v = view(&runs, &[], &NO_CLOCK, &beside);
    let ids: Vec<_> = v.active.iter().map(|l| l.id.as_str()).collect();
    assert_eq!(
        ids,
        ["r", "side-1", "benchmark", "model-export-model:yolo26s"]
    );

    let side = &v.active[1];
    assert_eq!(side.kind, "Dataset export");
    assert_eq!(side.title, "YOLO, COCO to D:/exports/a");
    assert_eq!(side.step, "Step 2 of 3");
    assert_eq!(side.phase, "Writing files");
    assert_eq!(side.detail, "50 of 100 files written");
    assert_eq!(side.percent, 61);
    assert_eq!(
        (side.tab, side.link.as_str()),
        ("Dataset", "/train/dataset#export")
    );
    assert!(side.time.starts_with("running for"), "{}", side.time);

    let b = &v.active[2];
    assert_eq!(b.kind, "Benchmark");
    assert_eq!(b.title, "a, b, c and 1 more");
    assert_eq!(b.step, "Run 3 of 8");
    assert_eq!(b.phase, "Measuring");
    assert_eq!(b.detail, "a on openvino:gpu: timing 40 of 200");
    assert_eq!(b.percent, 32);
    assert_eq!(b.time, "about 10 min left");
    assert_eq!((b.tab, b.link.as_str()), ("Benchmark", "/benchmark/run"));

    let e = &v.active[3];
    assert_eq!(e.kind, "Model export");
    assert_eq!(e.title, "YOLO26 s");
    assert_eq!(e.step, "Step 3 of 8");
    assert_eq!(e.phase, "Installing the pinned Python packages");
    assert_eq!(e.detail, "downloading torch");
    assert_eq!(e.percent, 40);
    assert_eq!(e.time, "running for 4 min");
    assert_eq!(e.link, "/config#res-models-export");

    let q: Vec<_> = v
        .queued
        .iter()
        .map(|l| (l.id.as_str(), l.queued, l.time.as_str()))
        .collect();
    assert_eq!(q, [("model-export-model:yolo26m", true, WAITING)]);

    // One id per line across every source.
    let mut all: Vec<_> = v
        .active
        .iter()
        .chain(&v.queued)
        .map(|l| l.id.clone())
        .collect();
    let n = all.len();
    all.sort();
    all.dedup();
    assert_eq!(all.len(), n);
}

#[test]
fn a_side_job_ends_its_line_when_its_guard_drops() {
    let (beside, jobs, job) = busy_beside();
    assert!(
        view(&[], &[], &NO_CLOCK, &beside)
            .active
            .iter()
            .any(|l| l.id == "side-1")
    );
    drop(job);
    let now = Beside {
        side: jobs.views(Instant::now()),
        ..Beside::default()
    };
    assert!(view(&[], &[], &NO_CLOCK, &now).active.is_empty());
}

#[test]
fn a_side_job_before_its_first_report_is_starting_and_a_benchmark_before_its_first_too() {
    use crate::server::side_jobs::{SideJobs, SideKind};
    let jobs = Arc::new(SideJobs::default());
    let _g = jobs.start(SideKind::XanyImport, "From D:/x".into());
    let beside = Beside {
        side: jobs.views(Instant::now()),
        benchmark: Some(BenchRunning {
            models: Vec::new(),
            progress: None,
            started: Some(Instant::now()),
        }),
        ..Beside::default()
    };
    let v = view(&[], &[], &NO_CLOCK, &beside);
    let l = &v.active[0];
    assert_eq!(
        (l.kind, l.time.as_str(), l.percent),
        ("X-AnyLabeling import", "starting", 0)
    );
    assert_eq!(l.step, "");
    assert_eq!(l.link, "/train/dataset#xany-import");
    let b = &v.active[1];
    assert_eq!(
        (b.title.as_str(), b.time.as_str()),
        ("The enabled models", "starting")
    );
    // A finished or failed model export is no job.
    let gone = export_status("x", ExportState::Installed, None);
    assert!(export_line(&gone, Instant::now()).is_none());
}

#[test]
fn nothing_on_the_queue_is_an_empty_summary() {
    let done = [task("d", TaskKind::Import, RunState::Done)];
    assert_eq!(view(&[], &done, &NO_CLOCK, &none()), Jobs::default());
}
