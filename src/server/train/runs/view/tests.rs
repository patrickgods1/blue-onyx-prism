//! Tests of the training tabs' views ([`super`]): the rows of runs and results, and which cards
//! each tab draws.

use super::models_tab::{result_groups, result_items};
use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::training::capability::capability;
use crate::training::dataset::SceneFilter;
use crate::training::retry::sizes::SizeCache;
use crate::training::service::RunState;
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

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

/// N155: a group whose runs were not all scored on the same images and labels says so with both causes
/// (changed labels, an image limit), and so does one where that is not known of some runs. Known of
/// none, or the same for all: the head as before.
#[test]
fn a_group_scored_on_other_labels_says_so() {
    use crate::server::train::runs::tests::record;
    let head = |labels: &[Option<&str>]| {
        let runs: Vec<_> = labels
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let ap = Some((0.5, 0.4, 0.3));
                let mut r = record(&format!("r{i}"), SceneFilter::DAY, None, RunState::Done, ap);
                r.benchmark.as_mut().unwrap().heldout_labels = l.map(str::to_string);
                r.output = Some(crate::training::job::TrainOutput {
                    name: format!("m{i}"),
                    onnx: "m.onnx".into(),
                    yaml: "m.yaml".into(),
                    provenance: "m.provenance.json".into(),
                    family: crate::model::ModelFamilyKind::Yolo26,
                    classes: vec!["person".into()],
                    license: "AGPL-3.0".into(),
                    heldout: None,
                    device: "mps".into(),
                    train_seconds: 1.0,
                });
                r
            })
            .collect();
        let cache = SizeCache::new();
        let sizes = PageSizes::of_cache(&cache, Duration::MAX);
        let items = result_items(&runs, &[], "", "", &BTreeMap::new(), &sizes);
        let groups = result_groups(items);
        assert_eq!(groups.len(), 1, "one group whatever the labels");
        groups[0].head.clone()
    };
    let (a, b) = (Some("a"), Some("b"));
    let same = "2 runs scored on the same held-out frames (set f1\u{2026})";
    assert_eq!(head(&[a, a]), same);
    assert_eq!(head(&[None, None]), same);
    let one = head(&[a]);
    assert!(one.ends_with("\u{2026})"), "{one}");
    let changed = ". But labels were changed between the runs, or a run was scored on fewer of these \
                   frames, so the order may not be right";
    assert_eq!(head(&[a, b]), format!("{same}{changed}"));
    assert!(head(&[a, None, b]).ends_with(changed));
    let unknown = ". Some of these runs did not record the labels they were scored on (an older \
                   version): if labels were changed since, or a run was scored on fewer of these \
                   frames, the order may not be right";
    assert_eq!(head(&[a, None]), format!("{same}{unknown}"));
}

/// The Comparison card knows the classes of runs that asked for none: runs whose exports had other
/// classes were scored on other labels for that reason, and are not told that labels were changed.
/// A queued run, whose classes are not known yet, differs from nothing.
#[test]
fn runs_of_other_export_classes_are_not_told_of_changed_labels() {
    use crate::server::train::runs::tests::record;
    let run = |id: &str, class: &str, labels: &str| {
        let ap = Some((0.5, 0.4, 0.3));
        let mut r = record(id, SceneFilter::DAY, Some("g"), RunState::Done, ap);
        r.request.classes = None;
        r.benchmark.as_mut().unwrap().heldout_labels = Some(labels.into());
        r.dataset = Some(
            serde_json::from_value(serde_json::json!({
                "classes": [class], "train_images": 1, "valid_images": 1, "heldout_images": 1,
                "heldout_dir": null, "warnings": [],
            }))
            .unwrap(),
        );
        r
    };
    let mut queued = record("q", SceneFilter::DAY, Some("g"), RunState::Queued, None);
    queued.request.classes = None;
    let card = |runs: &[RunRecord]| {
        let cards = compare_cards(runs);
        (cards[0].comparable, cards[0].warnings.join("; "))
    };
    let (ok, said) = card(&[run("a", "person", "l1"), run("b", "car", "l2")]);
    assert!(ok, "{said}");
    assert!(said.contains("train different classes"), "{said}");
    assert!(!said.contains("labels were changed"), "{said}");
    let (ok, said) = card(&[run("a", "person", "l1"), run("b", "person", "l2")]);
    assert!(!ok && said.contains("labels were changed"), "{said}");
    let (ok, said) = card(&[run("a", "person", "l1"), queued]);
    assert!(ok && !said.contains("different classes"), "{said}");
}

/// The Comparison card of runs on other held-out frames, or on other labels of them: the time alone has
/// a best value, and the runs stand as they were queued, also after a sort is reset.
#[test]
fn a_card_that_does_not_compare_marks_no_best_run() {
    use crate::server::train::runs::tests::record;
    let table = |frames: &str, labels: &str| {
        let runs = [("a", 0.3, "f1", "l1"), ("b", 0.6, frames, labels)].map(|(id, ap, f, l)| {
            let ap = Some((ap, ap, ap));
            let mut r = record(id, SceneFilter::DAY, Some("g"), RunState::Done, ap);
            let b = r.benchmark.as_mut().unwrap();
            b.heldout_fingerprint = Some(f.into());
            b.heldout_labels = Some(l.into());
            r
        });
        let (page, _) = pages_with_sizes(&runs, &SizeCache::new(), Duration::MAX);
        let (_, card) = page.split_once("id=\"compare\"").unwrap();
        card.split_once("</table>").unwrap().0.to_string()
    };
    let t = table("f1", "l1");
    assert!(t.contains("data-sort-default=\"best\""), "{t}");
    assert!(
        t.contains("data-best=\"1\"") && t.contains("data-best=\"2\""),
        "{t}"
    );
    assert!(t.matches("best-val").count() > 1, "{t}");
    for (frames, labels) in [("f2", "l1"), ("f1", "l2")] {
        let t = table(frames, labels);
        assert!(t.contains("Not comparable: "), "{t}");
        assert!(!t.contains("data-best"), "{t}");
        assert!(!t.contains("data-sort-default"), "{t}");
        assert_eq!(t.matches("best-val").count(), 1, "the time: {t}");
        assert!(t.contains("best-val\">10.3</td>"), "{t}");
        let at = |run: &str| t.find(&format!("-yolo26n-{run}</code>")).unwrap();
        assert!(at("a") < at("b"), "{t}");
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
    let cache = SizeCache::new();
    let sizes = PageSizes::of_cache(&cache, Duration::MAX);
    let run_row = |r: &RunRecord| super::run_row(r, &Offers::default(), &sizes);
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
    let dir = crate::test_dirs::TempDir::new("run-files");
    std::fs::write(dir.join("weights.bin"), vec![0u8; 4096]).unwrap();
    for (st, measured) in [
        (RunState::Failed, true),
        (RunState::Cancelled, true),
        (RunState::Done, false),
    ] {
        let mut r = all[1].clone();
        r.state = st;
        r.run_dir = dir.to_path_buf();
        let files = run_row(&r).files;
        assert_eq!(!files.size.is_empty(), measured, "{st:?}");
        assert_eq!(files.there, measured, "{st:?}");
    }
    drop(dir);
    let names = vec!["mine".to_string(), "other".to_string()];
    let mut roles = BTreeMap::new();
    roles.insert("mine".to_string(), vec!["night model of other".to_string()]);
    let items = result_items(&all, &names, "MINE", "", &roles, &sizes);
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
    let not_default = result_items(&all, &names, "other", "", &BTreeMap::new(), &sizes);
    assert!(not_default[0].row.in_config && !not_default[0].row.is_default);
    assert!(!not_default[0].row.default_disabled);
    // The configured default's entry is disabled: its row says so, and is not the default.
    let disabled = result_items(&all, &names, "", "mine", &BTreeMap::new(), &sizes);
    assert!(disabled[0].row.default_disabled && !disabled[0].row.is_default);
    assert!(
        !result_items(&all, &[], "Mine", "", &BTreeMap::new(), &sizes)[0]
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

/// The Trained models and Jobs pages of `all` with `budget` for sizes that `cache` does not have.
fn pages_with_sizes(all: &[RunRecord], cache: &SizeCache, budget: Duration) -> (String, String) {
    let config = crate::server::test_util::test_state().config_read().clone();
    let shared = |tab| shared_page(tab, None, None, all, &[], None);
    let models = models_tab(
        shared(MODELS),
        &config,
        all,
        |_| false,
        &PageSizes::of_cache(cache, budget),
    );
    let jobs = JobsTab {
        shared: shared(JOBS),
        history: history(
            all,
            &[],
            HistoryFilter::default(),
            &Offers::default(),
            &PageSizes::of_cache(cache, budget),
        ),
    };
    (models.render().unwrap(), jobs.render().unwrap())
}

/// *Remove and delete files* shows while the run's folder is there. A size that is not known yet is
/// left out of the button, of its question and of the files line: it is neither 0 nor nothing to
/// delete. On the Jobs tab a finished model's row still has no such button.
#[test]
fn a_run_can_be_deleted_before_its_size_is_known() {
    let root = crate::test_dirs::TempDir::new("train-view-sizes");
    let mut done = installed("d", None);
    let mut failed = installed("f", None);
    failed.state = RunState::Failed;
    failed.output = None;
    for r in [&mut done, &mut failed] {
        r.run_dir = root.join(&r.id);
        std::fs::create_dir_all(&r.run_dir).unwrap();
        std::fs::write(r.run_dir.join("a.bin"), vec![0u8; 3000]).unwrap();
    }
    let all = [done, failed];
    let cache = SizeCache::new();
    let check = |budget: Duration, size: &str| {
        let (models, jobs) = pages_with_sizes(&all, &cache, budget);
        for (page, r) in [(&models, &all[0]), (&jobs, &all[1])] {
            assert_eq!(page.matches("name=\"delete_files\"").count(), 1, "{page}");
            let button = format!(">Remove and delete files{size}</button>");
            assert!(page.contains(&button), "{page}");
            let question = format!(
                "Delete the files of run {}{size} from this machine?",
                r.name
            );
            assert!(page.contains(&question), "{page}");
            assert_eq!(page.contains("Run files: "), !size.is_empty(), "{page}");
        }
    };
    check(Duration::ZERO, "");
    check(Duration::MAX, " (3 kB)");
    // Kept: shown without any time.
    check(Duration::ZERO, " (3 kB)");
    // The folders gone: nothing to delete, whatever is kept.
    for r in &all {
        std::fs::remove_dir_all(&r.run_dir).unwrap();
    }
    let (models, jobs) = pages_with_sizes(&all, &cache, Duration::MAX);
    assert!(!models.contains("delete_files") && !jobs.contains("delete_files"));
}

/// The time of the Trained models tab over `BOP_MEASURE_RUNS` finished runs of `BOP_MEASURE_FRAMES`
/// images (hard links) and as many label files each: the first view, the views until every size is
/// known, and one more. 50 runs of 2000 frames make 100,000 files and as many links.
#[test]
#[ignore = "a measurement: set BOP_MEASURE_RUNS and BOP_MEASURE_FRAMES"]
fn measure_models_page_with_many_runs() {
    let number = |key: &str| -> usize {
        std::env::var(key)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or_else(|| panic!("set {key} to a number"))
    };
    let (runs, frames) = (number("BOP_MEASURE_RUNS"), number("BOP_MEASURE_FRAMES"));
    let root = crate::test_dirs::TempDir::new("train-view-measure");
    // NTFS allows 1024 names per file.
    let images = (runs * frames).div_ceil(1000).max(100);
    for i in 0..images {
        std::fs::write(root.join(format!("{i}.jpg")), [0u8; 4096]).unwrap();
    }
    let all: Vec<RunRecord> = (0..runs)
        .map(|n| {
            let mut r = installed(&n.to_string(), None);
            r.run_dir = root.join("runs").join(&r.id);
            let data = r.run_dir.join("data");
            for dir in ["images", "labels"] {
                std::fs::create_dir_all(data.join(dir)).unwrap();
            }
            for f in 0..frames {
                let image = root.join(format!("{}.jpg", (n * frames + f) % images));
                std::fs::hard_link(image, data.join(format!("images/{f}.jpg"))).unwrap();
                std::fs::write(data.join(format!("labels/{f}.txt")), b"0 0.5 0.5 0.1 0.1").unwrap();
            }
            r
        })
        .collect();
    let config = crate::server::test_util::test_state().config_read().clone();
    let cache = SizeCache::new();
    let mut views = 0;
    loop {
        views += 1;
        let start = Instant::now();
        let page = models_tab(
            shared_page(MODELS, None, None, &all, &[], None),
            &config,
            &all,
            |_| false,
            &PageSizes::of_cache(&cache, Duration::from_millis(300)),
        )
        .render()
        .unwrap();
        let known = page.matches("Run files: ").count();
        println!(
            "view {views}: {known} of {runs} sizes, {:?}",
            start.elapsed()
        );
        let walked = cache.walks.load(std::sync::atomic::Ordering::SeqCst);
        assert!(walked >= views.min(runs), "a view measured nothing");
        if views > 1 && known == runs {
            break;
        }
    }
}

/// Q6: the training ledger cannot be read, so a failed run with a checkpoint gets no Retry export: its row
/// says why. A ledger that is not there, or a run that left nothing, has nothing to say.
#[test]
fn a_row_says_why_retry_export_is_missing() {
    let root = crate::test_dirs::TempDir::new("train-view-ledger");
    let config = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let mut r = installed("f", None);
    r.state = RunState::Failed;
    r.output = None;
    r.run_dir = crate::training::training_dir(&config).join(&r.id);
    let cache = SizeCache::new();
    let sizes = PageSizes::of_cache(&cache, Duration::MAX);
    let row = |r: &RunRecord| super::run_row(r, &Offers::of(&config), &sizes);
    let ledger = root.join(crate::training::ledger::FILE);
    std::fs::write(&ledger, "{\"format\":1,").unwrap();
    assert_eq!(row(&r).retry_note, "", "no checkpoint");
    for f in ["data/dataset.json", "work/run/weights/best.pt"] {
        let f = r.run_dir.join(f);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, "x").unwrap();
    }
    let shown = row(&r);
    assert!(!shown.can_retry);
    assert!(
        shown
            .retry_note
            .contains(&format!("{} is damaged", ledger.display())),
        "{}",
        shown.retry_note
    );
    std::fs::remove_file(&ledger).unwrap();
    let shown = row(&r);
    assert!(!shown.can_retry, "no entry");
    assert_eq!(shown.retry_note, "");
}
