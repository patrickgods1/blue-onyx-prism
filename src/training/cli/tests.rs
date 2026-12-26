//! Tests of the `train` commands ([`super`]): their flags, the config they override, and the
//! printed text.

use super::args::parse_scene;
use super::prepare::{classes_json, classes_text};
use super::run::{balance_note, queue_runs, seed_run_name};
use super::runs::list_text;
use super::tasks::{autolabel_dry_run_text, chain_ok, plan_import, task_shown};
use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::resources::catalog;
use crate::training::dataset::{self, Excluded, IgnoreMode, SceneFilter};
use crate::training::job::TrainRequest;
use crate::training::recipe::TrainRecipe;
use crate::training::service::{self, RunState, TrainingService};
use anyhow::bail;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

#[test]
fn capability_text_lists_families_and_fits() {
    let cap = capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(8.0),
    );
    let t = capability_text(&cap);
    assert!(t.contains("YOLO26 [AGPL-3.0]"), "{t}");
    assert!(t.contains("RF-DETR [Apache-2.0]"), "{t}");
    assert!(t.contains("D-FINE [Apache-2.0] (not here:"), "{t}");
    assert!(!t.contains("--gpu"), "one GPU: nothing to choose: {t}");
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    assert!(capability_text(&none).contains("train_model.py"));
}

/// QA-100: a balanced run's summary is printed once, from the record, when it first appears.
#[test]
fn the_balance_summary_is_printed_once_from_the_record() {
    let mut d = service::DatasetCounts::default();
    let mut shown = false;
    assert_eq!(balance_note(None, &mut shown), None, "nothing prepared yet");
    assert_eq!(balance_note(Some(&d), &mut shown), None, "not balanced");
    assert!(!shown);
    d.balance_summary = Some("209 -> 412 images/epoch".into());
    assert_eq!(
        balance_note(Some(&d), &mut shown),
        Some("209 -> 412 images/epoch")
    );
    assert_eq!(balance_note(Some(&d), &mut shown), None, "once only");
}

#[derive(clap::Parser)]
struct T {
    #[command(subcommand)]
    c: TrainCommand,
}

fn parse(args: &[&str]) -> Result<TrainCommand, clap::Error> {
    use clap::Parser;
    T::try_parse_from(std::iter::once("train").chain(args.iter().copied())).map(|t| t.c)
}

/// A task that prints `n` lines, each once the follower has printed the one before (so no
/// line is evicted from the tail between two polls), then finishes.
struct Printing {
    n: usize,
    printed: Arc<std::sync::atomic::AtomicUsize>,
}

impl super::super::task::Task for Printing {
    fn id(&self) -> &str {
        "printing"
    }
    fn kind(&self) -> super::super::task::TaskKind {
        super::super::task::TaskKind::Import
    }
    fn title(&self) -> String {
        "print lines".into()
    }
    fn steps(&self) -> usize {
        1
    }
    fn run(
        &self,
        _ctx: super::super::task::TaskContext<'_>,
        report: &mut dyn FnMut(super::super::task::TaskReport<'_>),
        _cancel: &AtomicBool,
    ) -> Result<super::super::task::TaskOutcome> {
        use std::sync::atomic::Ordering;
        for i in 0..self.n {
            report(super::super::task::TaskReport::Stage {
                stage: "printing",
                step: 1,
                steps: 1,
                percent: 50,
                step_percent: 50,
                detail: "",
            });
            report(super::super::task::TaskReport::Line(&format!("line {i}")));
            let deadline = std::time::Instant::now() + Duration::from_secs(60);
            while self.printed.load(Ordering::SeqCst) <= i {
                if std::time::Instant::now() > deadline {
                    bail!("the follower never printed line {i}");
                }
                std::thread::sleep(Duration::from_millis(1));
            }
        }
        Ok(super::super::task::TaskOutcome {
            summary: "printed".into(),
            result: serde_json::Value::Null,
        })
    }
}

/// QA-249: the task commands' follower over a real queue: a task printing 200 lines (more
/// than the record's tail of 60) has every line printed once, in order, with `--verbose`,
/// and its final record returned.
#[test]
fn a_task_printing_200_lines_is_followed_line_by_line() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let dir = crate::test_dirs::TempDir::new("cli-follow");
    let fake = Arc::new(crate::resources::export::fake::Fake::default());
    let svc = TrainingService::start(
        fake.clone(),
        fake,
        Arc::new(super::super::job::NoHooks),
        Some(dir.join("runs.json")),
    );
    let printed = Arc::new(AtomicUsize::new(0));
    let id = svc
        .enqueue_task(Box::new(Printing {
            n: 200,
            printed: printed.clone(),
        }))
        .unwrap();
    let mut lines = Vec::new();
    let end = follow::follow(
        || svc.wait_task_logged(&id, Duration::from_millis(5)),
        task_shown,
        usize::MAX,
        &AtomicBool::new(false),
        &|| {},
        true,
        &mut |_| {},
        &mut |l| {
            if let Some(l) = l.strip_prefix("    ") {
                lines.push(l.to_string());
                printed.fetch_add(1, Ordering::SeqCst);
            }
        },
    )
    .expect("the task's record");
    svc.shutdown();
    assert_eq!(end.state, RunState::Done, "{:?}", end.error);
    let want: Vec<String> = (0..200).map(|i| format!("line {i}")).collect();
    assert_eq!(lines, want);
}

/// `--ignore-memory-check` on every command that starts a checked job reaches its request;
/// without it, false.
#[test]
fn ignore_memory_check_reaches_every_checked_request() {
    let flag = "--ignore-memory-check";
    for on in [false, true] {
        let with = |args: &[&'static str]| {
            let mut v = args.to_vec();
            if on {
                v.push(flag);
            }
            parse(&v).unwrap()
        };
        let TrainCommand::Autolabel(a) = with(&["autolabel"]) else {
            panic!()
        };
        assert_eq!(autolabel_request(&a).unwrap().ignore_memory_check, on);
        let TrainCommand::Refine(a) = with(&["refine"]) else {
            panic!()
        };
        assert_eq!(refine_request(&a).unwrap().ignore_memory_check, on);
        let TrainCommand::Import(a) = with(&["import", "--path", "clips", "--autolabel"]) else {
            panic!()
        };
        assert_eq!(import_request(&a).unwrap().unwrap().ignore_memory_check, on);
        let chained = import_chain(&a).unwrap().autolabel.unwrap();
        assert_eq!(
            chained.ignore_memory_check, on,
            "the chained auto-label too"
        );
        let TrainCommand::Overlaps(a) = with(&["overlaps"]) else {
            panic!()
        };
        assert_eq!(a.ignore_memory_check, on);
        let TrainCommand::Run(a) = with(&["run", "--model", "yolo26n"]) else {
            panic!()
        };
        assert_eq!(a.ignore_memory_check, on);
    }
}

#[test]
fn autolabel_dry_run_parses_and_prints_the_warnings() {
    let TrainCommand::Autolabel(a) = parse(&[
        "autolabel",
        "--dry-run",
        "--frames",
        "status=reviewed,auto=overlaps,again=1,limit=500",
    ])
    .unwrap() else {
        panic!("autolabel");
    };
    assert!(a.dry_run);
    let r = autolabel_request(&a).unwrap();
    assert_eq!(r.frames.query["auto"], "overlaps");
    assert!(r.frames.again());
    assert_eq!(r.frames.limit, 500);
    let p = super::super::autolabel::preview::AutolabelPreview::new(
        &r,
        "D:/dataset".into(),
        "labelers".into(),
        3,
        &super::super::autolabel::preview::Counts::default(),
        vec![],
        vec!["a note".into()],
    );
    let t = autolabel_dry_run_text(&p);
    assert!(t.starts_with("D:/dataset: "), "{t}");
    assert!(t.contains("No frame matches"), "{t}");
    assert!(t.ends_with("warning: a note"), "{t}");
}

#[test]
fn overlaps_flags_parse() {
    let TrainCommand::Overlaps(a) = parse(&[
        "overlaps",
        "--frames",
        "scene=ir,limit=20,again=1",
        "--gpu",
        "cuda:1",
        "--allow-large",
        "--dry-run",
    ])
    .unwrap() else {
        panic!()
    };
    assert_eq!(a.gpu.as_deref(), Some("cuda:1"));
    assert!(a.allow_large && a.dry_run && !a.verbose);
    let r = super::super::overlaps::OverlapsRequest::parse(&a.frames).unwrap();
    assert_eq!(r.frames.limit, 20);
    assert!(r.frames.again());
    let TrainCommand::Overlaps(d) = parse(&["overlaps"]).unwrap() else {
        panic!()
    };
    assert_eq!(d.frames, "");
}

#[test]
fn refine_flags_parse() {
    let TrainCommand::Refine(a) = parse(&[
        "refine",
        "--dry-run",
        "--folds",
        "3",
        "--epochs",
        "5",
        "--frames",
        "scene=ir,camera=patio",
        "--gpu",
        "cuda:1",
        "--allow-large",
        "--verbose",
    ])
    .unwrap() else {
        panic!()
    };
    assert!(a.dry_run && a.allow_large && a.verbose);
    let r = refine_request(&a).unwrap();
    assert_eq!((r.folds, r.epochs), (3, 5));
    assert_eq!(r.frames.scenes, ["ir"]);
    assert_eq!(r.frames.cameras, ["patio"]);
    assert_eq!(r.gpu.as_deref(), Some("cuda:1"));
    let TrainCommand::Refine(d) = parse(&["refine"]).unwrap() else {
        panic!()
    };
    let r = refine_request(&d).unwrap();
    assert_eq!(r, super::super::refine::RefineRequest::default());
    assert_eq!(r.tighten, None, "the default follows the weights on disk");
    assert!(!d.dry_run);
    // --tighten / --no-tighten say it, and not both.
    for (flag, want) in [("--tighten", Some(true)), ("--no-tighten", Some(false))] {
        let TrainCommand::Refine(t) = parse(&["refine", flag]).unwrap() else {
            panic!()
        };
        assert_eq!(refine_request(&t).unwrap().tighten, want, "{flag}");
    }
    assert!(parse(&["refine", "--tighten", "--no-tighten"]).is_err());
    assert_eq!(r.model, None);
    // --with-model: a quick check; the frame filter, GPU, closer look and dry run as for the
    // full check, folds and epochs not at all (it trains nothing).
    let TrainCommand::Refine(q) = parse(&[
        "refine",
        "--with-model",
        "custom-rf-detr-nano-3",
        "--frames",
        "camera=patio",
        "--gpu",
        "cuda:0",
        "--no-tighten",
        "--dry-run",
    ])
    .unwrap() else {
        panic!()
    };
    let r = refine_request(&q).unwrap();
    assert_eq!(r.model.as_deref(), Some("custom-rf-detr-nano-3"));
    assert_eq!(r.quick_model(), Some("custom-rf-detr-nano-3"));
    assert_eq!(r.frames.cameras, ["patio"]);
    assert_eq!((r.tighten, r.gpu.as_deref()), (Some(false), Some("cuda:0")));
    assert!(q.dry_run);
    for flags in [
        vec!["refine", "--with-model", "m", "--folds", "3"],
        vec!["refine", "--with-model", "m", "--epochs", "3"],
        vec!["refine", "--folds", "3", "--with-model", "m"],
    ] {
        let e = parse(&flags).unwrap_err().to_string();
        assert!(e.contains("cannot be used with"), "{flags:?}: {e}");
    }
    let TrainCommand::Refine(empty) = parse(&["refine", "--with-model", " "]).unwrap() else {
        panic!()
    };
    assert!(refine_request(&empty).is_err(), "an empty name");
    for bad in [
        vec!["refine", "--folds", "1"],
        vec!["refine", "--epochs", "0"],
        vec!["refine", "--frames", "limit=3"],
    ] {
        let TrainCommand::Refine(b) = parse(&bad).unwrap() else {
            panic!()
        };
        assert!(refine_request(&b).is_err(), "{bad:?}");
    }
}

/// P1: this process does not know that the service saw a chosen folder. While one is not there, the
/// folder an import would make could be that one, whatever the paths say: in the place of a drive
/// that is gone the service would go on collecting, and a run would read an empty list of held-out
/// days.
#[test]
fn the_import_command_does_not_make_a_chosen_dataset_folder() {
    for key in ["collect.dir", "collect.review_dir"] {
        the_import_command_with_a_missing(key);
    }
}

fn the_import_command_with_a_missing(key: &str) {
    let root = std::env::temp_dir().join(format!("bop-cli-import-{}", uuid::Uuid::new_v4()));
    let footage = root.join("footage");
    std::fs::create_dir_all(&footage).unwrap();
    image::RgbImage::new(64, 48)
        .save(footage.join("Yard.20260101_120000.jpg"))
        .unwrap();
    let mut config = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let cap = capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(8.0),
    );
    let plan = |config: &Config, out_dir: Option<PathBuf>| {
        let mut req = super::super::import::ImportRequest::new(
            super::super::import::ImportSource::Path(footage.clone()),
        );
        req.license_confirmed = true;
        req.allow_large = true;
        req.out_dir = out_dir;
        plan_import(config, req, &cap).map(|j| j.dataset_dir)
    };
    let own = root.join("own");
    let default = root.join("dataset");
    // Nothing chosen: the default folder, and one of the command's own.
    assert_eq!(plan(&config, None).unwrap(), default);
    assert_eq!(plan(&config, Some(own.clone())).unwrap(), own);
    std::fs::create_dir(root.join("drive")).unwrap();
    let chosen = root.join("drive").join("frames");
    let set = |config: &mut Config, dir: &Path| {
        config.collect.dir = (key == "collect.dir").then(|| dir.into());
        config.collect.review_dir = (key == "collect.review_dir").then(|| dir.into());
    };
    set(&mut config, &chosen);
    let usual = plan(&config, None).unwrap_err().to_string();
    assert_eq!(usual.contains("neither"), key == "collect.review_dir");
    let e = plan(&config, Some(chosen.clone())).unwrap_err().to_string();
    assert!(e.contains(&format!("({key})")), "{e}");
    assert_eq!(e.matches(&chosen.display().to_string()).count(), 1, "{e}");
    let e = plan(&config, Some(own.clone())).unwrap_err().to_string();
    for part in [
        &own.display().to_string(),
        &chosen.display().to_string(),
        key,
    ] {
        assert!(e.contains(part), "{part}: {e}");
    }
    // Made by hand.
    std::fs::create_dir(&own).unwrap();
    assert_eq!(plan(&config, Some(own.clone())).unwrap(), own);
    // Links that end where the folder would be made.
    #[cfg(unix)]
    {
        let (first, second) = (root.join("first"), root.join("second"));
        std::os::unix::fs::symlink(&chosen, &first).unwrap();
        std::os::unix::fs::symlink(&first, &second).unwrap();
        for link in [second.clone(), root.join("second/")] {
            set(&mut config, &link);
            plan(&config, Some(chosen.clone())).unwrap_err();
            set(&mut config, &chosen);
            plan(&config, Some(link)).unwrap_err();
        }
    }
    // The chosen one there: new folders are made as ever.
    std::fs::create_dir(&chosen).unwrap();
    let new = root.join("new");
    assert_eq!(plan(&config, Some(new.clone())).unwrap(), new);
    assert!(plan(&config, None).is_ok());
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn import_and_autolabel_flags_parse() {
    let TrainCommand::Import(a) = parse(&[
        "import",
        "--path",
        "clips",
        "--frames",
        "50",
        "--select",
        "dhash",
        "--confirm-licence",
        "--licence",
        "CC BY 4.0",
    ])
    .unwrap() else {
        panic!("not import")
    };
    let r = import_request(&a).unwrap().unwrap();
    assert_eq!(r.frames, 50);
    assert_eq!(r.selection, super::super::import::Selection::Dhash);
    assert!(r.license_confirmed);
    assert_eq!(r.license.as_deref(), Some("CC BY 4.0"));
    assert_eq!(
        (r.workers, r.hwaccel),
        (0, super::super::import::HwAccel::Auto)
    );
    let TrainCommand::Import(w) = parse(&[
        "import",
        "--path",
        "clips",
        "--workers",
        "2",
        "--hwaccel",
        "off",
    ])
    .unwrap() else {
        panic!("not import")
    };
    let w = import_request(&w).unwrap().unwrap();
    assert_eq!(
        (w.workers, w.hwaccel),
        (2, super::super::import::HwAccel::Off)
    );
    assert!(parse(&["import", "--path", "a", "--hwaccel", "cuda"]).is_err());
    let TrainCommand::Import(many) = parse(&["import", "--path", "a", "--workers", "99"]).unwrap()
    else {
        panic!("not import")
    };
    assert!(import_request(&many).is_err(), "at most 16 workers");
    assert!(parse(&["import"]).is_err(), "a source is required");
    assert!(
        parse(&["import", "--path", "a", "--url", "https://x/y"]).is_err(),
        "one source only"
    );
    let TrainCommand::Import(l) = parse(&["import", "--list-datasets"]).unwrap() else {
        panic!()
    };
    assert!(import_request(&l).unwrap().is_none());
    assert!(parse(&["import", "--path", "a", "--select", "x"]).is_err());

    let TrainCommand::Autolabel(a) = parse(&[
        "autolabel",
        "--frames",
        "scene=ir,limit=20",
        "--gdino",
        "base",
        "--vlm",
        "off",
        "--no-siglip",
    ])
    .unwrap() else {
        panic!()
    };
    let r = autolabel_request(&a).unwrap();
    assert_eq!(r.frames.limit, 20);
    assert_eq!(r.frames.query["status"], "unreviewed");
    assert_eq!(r.gdino, Some(super::super::autolabel::GdinoSize::Base));
    assert_eq!(r.vlm, None);
    assert!(!r.siglip && r.rfdetr);
    assert!(r.vlm_batch && r.prefetch && r.keep_on_cancel);
    assert_eq!(
        r.vlm_min_score,
        Some(crate::training::autolabel::SUGGESTED_VLM_MIN_SCORE)
    );
    let TrainCommand::Autolabel(o) = parse(&["autolabel", "--vlm-all-boxes"]).unwrap() else {
        panic!()
    };
    assert_eq!(autolabel_request(&o).unwrap().vlm_min_score, None);
    let TrainCommand::Autolabel(o) = parse(&[
        "autolabel",
        "--no-vlm-batch",
        "--vlm-min-score",
        "0.2",
        "--no-prefetch",
        "--discard-on-cancel",
    ])
    .unwrap() else {
        panic!()
    };
    let o = autolabel_request(&o).unwrap();
    assert!(!o.vlm_batch && !o.prefetch && !o.keep_on_cancel);
    assert_eq!(o.vlm_min_score, Some(0.2));
    let TrainCommand::Autolabel(z) = parse(&["autolabel", "--vlm-min-score", "0"]).unwrap() else {
        panic!()
    };
    assert!(autolabel_request(&z).is_err(), "0 is not a minimum score");
    let TrainCommand::Autolabel(m) =
        parse(&["autolabel", "--with-model", "night-yolo26n-1"]).unwrap()
    else {
        panic!()
    };
    let r = autolabel_request(&m).unwrap();
    assert_eq!(r.with_model.as_deref(), Some("night-yolo26n-1"));
    assert_eq!(
        r.frames.query["status"], "unreviewed",
        "first-pass labelling by default; self-training is status=any"
    );
    assert_eq!((r.device, r.model_accept_score), (None, None));
    let TrainCommand::Autolabel(m) = parse(&[
        "autolabel",
        "--with-model",
        "resource:model:rfdetr-large",
        "--device",
        "CPU",
        "--accept-score-model",
        "0.8",
        "--confirm-license",
        "--frames",
        "status=any",
    ])
    .unwrap() else {
        panic!()
    };
    let r = autolabel_request(&m).unwrap();
    assert_eq!(r.device.as_deref(), Some("CPU"));
    assert_eq!(r.model_accept_score, Some(0.8));
    assert!(r.confirm_license);
    assert_eq!(r.frames.query["status"], "any");
    assert!(!r.missing_only);
    let TrainCommand::Autolabel(m) =
        parse(&["autolabel", "--with-model", "m", "--missing-only"]).unwrap()
    else {
        panic!()
    };
    assert!(autolabel_request(&m).unwrap().missing_only);
    for bad in [
        &[
            "autolabel",
            "--with-model",
            "m",
            "--accept-score-model",
            "0.1",
        ][..],
        &["autolabel", "--with-model", "m", "--device", "tpu"],
        &["autolabel", "--accept-score-model", "0.8"],
        &["autolabel", "--device", "openvino:cpu"],
        &["autolabel", "--missing-only"],
        &[
            "autolabel",
            "--with-model",
            "m",
            "--missing-only",
            "--accept-score-model",
            "0.8",
        ],
    ] {
        let TrainCommand::Autolabel(b) = parse(bad).unwrap() else {
            panic!()
        };
        assert!(autolabel_request(&b).is_err(), "{bad:?}");
    }
    let TrainCommand::Autolabel(bad) = parse(&["autolabel", "--gdino", "huge"]).unwrap() else {
        panic!()
    };
    assert!(autolabel_request(&bad).is_err());
}

#[test]
fn the_sam3_threshold_needs_sam3_and_a_value_in_range() {
    let args = |rest: &[&str]| -> AutolabelArgs {
        let mut v = vec!["autolabel"];
        v.extend_from_slice(rest);
        let TrainCommand::Autolabel(a) = parse(&v).unwrap() else {
            panic!("not autolabel")
        };
        a
    };
    let near = |a: f32, b: f32| (a - b).abs() < f32::EPSILON;
    let r = autolabel_request(&args(&["--sam3"])).unwrap();
    assert!(near(r.sam3_threshold, 0.3), "the default");
    let r = autolabel_request(&args(&["--sam3", "--sam3-threshold", "0.45"])).unwrap();
    assert!(near(r.sam3_threshold, 0.45));
    for edge in ["0.01", "1"] {
        let a = args(&["--sam3", "--sam3-threshold", edge]);
        assert!(autolabel_request(&a).is_ok(), "{edge}");
    }
    for bad in ["0", "1.5", "NaN", "inf"] {
        let a = args(&["--sam3", "--sam3-threshold", bad]);
        let e = autolabel_request(&a).unwrap_err().to_string();
        assert!(e.contains("sam3 threshold"), "{bad}: {e}");
    }
    assert!(parse(&["autolabel", "--sam3", "--sam3-threshold", "high"]).is_err());
    let e = parse(&["autolabel", "--sam3-threshold", "0.45"])
        .err()
        .unwrap()
        .to_string();
    assert!(e.contains("--sam3"), "{e}");
}

#[test]
fn night_options_parse() {
    use crate::model::enhance::Preprocess;
    let req = |rest: &[&str]| {
        let mut v = vec!["autolabel"];
        v.extend_from_slice(rest);
        let TrainCommand::Autolabel(a) = parse(&v).unwrap() else {
            panic!("not autolabel")
        };
        autolabel_request(&a)
    };
    let r = req(&[]).unwrap();
    assert_eq!(r.night_enhance, Some(Preprocess::CLAHE));
    assert!(!r.mdv6 && r.missing_unreviewed);
    assert_eq!(
        req(&["--night-enhance", "none"]).unwrap().night_enhance,
        Some(Preprocess::None)
    );
    assert_eq!(
        req(&["--night-enhance", "gamma:0.6"])
            .unwrap()
            .night_enhance,
        Some(Preprocess::Gamma(0.6))
    );
    let e = req(&["--night-enhance", "sharpen"])
        .unwrap_err()
        .to_string();
    assert!(e.contains("--night-enhance"), "{e}");
    let r = req(&["--mdv6", "--mdv6-threshold", "0.3"]).unwrap();
    assert!(r.mdv6 && (r.mdv6_threshold - 0.3).abs() < f32::EPSILON);
    let e = req(&["--mdv6", "--no-siglip"]).unwrap_err().to_string();
    assert!(e.contains("SigLIP 2"), "{e}");
    assert!(
        parse(&["autolabel", "--mdv6-threshold", "0.3"]).is_err(),
        "needs --mdv6"
    );
    let r = req(&[
        "--with-model",
        "x",
        "--missing-only",
        "--missing-reviewed-only",
    ])
    .unwrap();
    assert!(r.missing_only && !r.missing_unreviewed);
    assert!(
        parse(&["autolabel", "--missing-reviewed-only"]).is_err(),
        "needs --missing-only"
    );
    let unrev = |rest: &[&str]| {
        let mut v = vec!["--with-model", "x", "--missing-only"];
        v.extend_from_slice(rest);
        req(&v)
    };
    assert_eq!(
        unrev(&["--missing-unreviewed-limit", "50"])
            .unwrap()
            .missing_unreviewed_limit,
        50
    );
    assert!(unrev(&["--missing-unreviewed-limit", "0"]).is_err());
    assert_eq!(
        unrev(&[]).unwrap().missing_unreviewed_limit,
        crate::training::autolabel::MISSING_UNREVIEWED_LIMIT
    );
}

#[test]
fn sam3_clears_the_gdino_default_and_refuses_an_explicit_one() {
    let TrainCommand::Autolabel(a) = parse(&["autolabel", "--sam3"]).unwrap() else {
        panic!()
    };
    let r = autolabel_request(&a).unwrap();
    assert!(r.sam3);
    assert_eq!(r.gdino, None);
    assert!(r.rfdetr, "only the seat changes");
    let TrainCommand::Autolabel(a) = parse(&["autolabel"]).unwrap() else {
        panic!()
    };
    let r = autolabel_request(&a).unwrap();
    assert!(!r.sam3);
    assert_eq!(r.gdino, Some(super::super::autolabel::GdinoSize::Tiny));
    let e = parse(&["autolabel", "--sam3", "--gdino", "base"])
        .unwrap_err()
        .to_string();
    assert!(e.contains("--sam3") && e.contains("--gdino"), "{e}");
    let TrainCommand::Autolabel(a) = parse(&["autolabel", "--sam3", "--with-model", "x"]).unwrap()
    else {
        panic!()
    };
    let e = autolabel_request(&a).unwrap_err().to_string();
    assert!(e.contains("--with-model"), "{e}");
}

#[test]
fn import_follow_up_flags_parse_and_are_checked() {
    let chain = |args: &[&str]| {
        let mut v = vec!["import", "--path", "clips"];
        v.extend_from_slice(args);
        let TrainCommand::Import(a) = parse(&v).unwrap() else {
            panic!("not import")
        };
        import_chain(&a)
    };
    let none = chain(&[]).unwrap();
    assert_eq!(none.autolabel, None);
    assert!(!none.accept_auto && !none.review_folder && none.reject_below.is_none());
    let c = chain(&[
        "--autolabel",
        "--reject-below",
        "0.3",
        "--accept-auto",
        "--allow-large",
    ])
    .unwrap();
    let r = c.autolabel.unwrap();
    assert_eq!(r.with_model, None);
    assert!(r.allow_large && r.rfdetr);
    assert_eq!((c.reject_below, c.accept_auto), (Some(0.3), true));
    let m = chain(&["--autolabel-with-model", "ipcam-general"]).unwrap();
    assert_eq!(
        m.autolabel.unwrap().with_model.as_deref(),
        Some("ipcam-general"),
        "implies --autolabel"
    );
    let f = chain(&["--review-folder", "--out-dir", "picked"]).unwrap();
    assert!(f.review_folder && f.autolabel.is_none());
    for (bad, what) in [
        (&["--review-folder"][..], "--out-dir"),
        (&["--reject-below", "0.3"][..], "--autolabel"),
        (&["--accept-auto"][..], "--autolabel"),
        (
            &["--autolabel", "--reject-below", "0"][..],
            "between 0.01 and 1",
        ),
        (
            &["--autolabel", "--reject-below", "1.5"][..],
            "between 0.01 and 1",
        ),
    ] {
        let e = chain(bad).unwrap_err().to_string();
        assert!(e.contains(what), "{bad:?}: {e}");
    }
    assert!(parse(&["import", "--path", "a", "--reject-below", "x"]).is_err());
    let ok = |i, st, summary: Option<&str>| {
        let mut r = super::super::task::TaskRecord {
            id: "x".into(),
            kind: super::super::task::TaskKind::Autolabel,
            title: String::new(),
            created: String::new(),
            state: st,
            stage: None,
            step: 0,
            steps: 1,
            percent: 0,
            detail: String::new(),
            log: vec![],
            summary: None,
            result: None,
            error: None,
            finished: None,
            after: None,
            uses: Vec::new(),
        };
        r.summary = summary.map(str::to_string);
        chain_ok(i, Some(&r))
    };
    let nothing_new = Some(super::super::autolabel::NO_NEW_FRAMES);
    assert!(ok(0, RunState::Done, None));
    assert!(ok(1, RunState::Cancelled, nothing_new));
    assert!(!ok(0, RunState::Cancelled, nothing_new));
    assert!(!ok(
        1,
        RunState::Cancelled,
        Some("not run: the import it follows failed")
    ));
    assert!(!ok(1, RunState::Failed, None));
    assert!(!chain_ok(0, None));
}

#[test]
fn the_gpu_flag_reaches_the_requests() {
    let TrainCommand::Run(RunArgs { gpu, .. }) =
        parse(&["run", "--model", "yolo26n", "--gpu", "cuda:1"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(gpu.as_deref(), Some("cuda:1"));
    let TrainCommand::Run(RunArgs { gpu, .. }) = parse(&["run", "--model", "yolo26n"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(gpu, None);
    let TrainCommand::Autolabel(a) = parse(&["autolabel", "--gpu", "cuda:1"]).unwrap() else {
        panic!("not autolabel")
    };
    assert_eq!(
        autolabel_request(&a).unwrap().gpu.as_deref(),
        Some("cuda:1")
    );
    for bad in [
        &["autolabel", "--gpu", "fast"][..],
        &["autolabel", "--with-model", "m", "--gpu", "cuda:0"],
    ] {
        let TrainCommand::Autolabel(b) = parse(bad).unwrap() else {
            panic!()
        };
        assert!(autolabel_request(&b).is_err(), "{bad:?}");
    }
}

#[test]
fn run_takes_an_install_folder() {
    let TrainCommand::Run(RunArgs { install_dir, .. }) =
        parse(&["run", "--model", "yolo26n", "--install-dir", "/srv/models"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(install_dir, Some(PathBuf::from("/srv/models")));
    let TrainCommand::Run(RunArgs { install_dir, .. }) =
        parse(&["run", "--model", "yolo26n"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(install_dir, None);
}

#[test]
fn flags_parse() {
    assert_eq!(
        dataset::parse_rename("motorbike=motorcycle").unwrap(),
        ("motorbike".into(), "motorcycle".into())
    );
    assert_eq!(
        dataset::parse_rename("tree=").unwrap(),
        ("tree".into(), String::new())
    );
    assert!(dataset::parse_rename("=x").is_err());
    assert_eq!(parse_scene("night+ir").unwrap(), SceneFilter::NIGHT_IR);
    assert_eq!(
        parse_scene("night").unwrap(),
        SceneFilter::new(false, true, false)
    );
    assert!(parse_scene("dusk").is_err());
}

#[test]
fn seeds_parse_and_name_the_repeats() {
    let TrainCommand::Run(RunArgs { seeds, name, .. }) =
        parse(&["run", "--model", "yolo26n", "--seeds", "3", "--name", "cam"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!((seeds, name.as_deref()), (3, Some("cam")));
    let TrainCommand::Run(RunArgs { seeds, .. }) = parse(&["run", "--model", "yolo26n"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(seeds, 1);
    assert!(parse(&["run", "--model", "a", "--seeds", "4"]).is_err());
    // --select-metric: the ids of the one list; unset = None (config, else map).
    let metric = |args: &[&str]| match parse(args) {
        Ok(TrainCommand::Run(RunArgs { select_metric, .. })) => Ok(select_metric),
        Ok(_) => panic!("not run"),
        Err(e) => Err(e.to_string()),
    };
    assert_eq!(metric(&["run", "--model", "a"]), Ok(None));
    assert_eq!(
        metric(&["run", "--model", "a", "--select-metric", "f0_5"]),
        Ok(Some(recipe::SelectMetric::F05))
    );
    let e = metric(&["run", "--model", "a", "--select-metric", "f3"]).unwrap_err();
    assert!(
        e.contains("f3") && e.contains("map50") && e.contains("iou"),
        "{e}"
    );
    assert!(parse(&["run", "--model", "a", "--seeds", "0"]).is_err());
    let req = TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap();
    let all = SceneFilter::ALL_SCENES;
    assert_eq!(
        seed_run_name(Some("cam"), &req, all, 0).as_deref(),
        Some("cam")
    );
    assert_eq!(
        seed_run_name(Some("cam"), &req, all, 2).as_deref(),
        Some("cam-s2")
    );
    assert_eq!(seed_run_name(None, &req, all, 0), None);
    assert!(seed_run_name(None, &req, all, 1).unwrap().ends_with("-s1"));
}

/// P2: `train run` with the same model twice gives two runs of one name: nothing is queued, not
/// the first one alone.
#[test]
fn a_train_run_that_cannot_queue_all_its_runs_queues_none() {
    use crate::resources::export::fake::Fake;
    let tmp = crate::test_dirs::TempDir::new("cli-twice");
    let config = Config {
        download_dir: Some(tmp.to_path_buf()),
        ..Config::default()
    };
    let cap = capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    );
    let request: TrainRequest = serde_json::from_value(serde_json::json!({
        "recipe": TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap(),
        "datasets": [tmp.join("export")],
    }))
    .unwrap();
    let job = |name: &str| {
        crate::training::plan_job(&config, request.clone(), &cap, Some(name.into())).unwrap()
    };
    let fake = Arc::new(Fake::new());
    let store = crate::training::runs_file(&config);
    let svc = TrainingService::start(
        fake.clone(),
        fake,
        Arc::new(crate::training::job::NoHooks),
        Some(store.clone()),
    );
    let e = queue_runs(&svc, vec![job("day"), job("cam"), job("cam")])
        .unwrap_err()
        .to_string();
    assert!(e.contains("give each model only once"), "{e}");
    assert!(svc.records().is_empty());
    assert!(!store.exists());
    svc.shutdown();
}

#[test]
fn scenes_excluded_classes_and_patience_parse() {
    let TrainCommand::Run(RunArgs {
        data,
        patience,
        epochs,
        ..
    }) = parse(&[
        "run",
        "--model",
        "yolo26n",
        "--scene",
        "day",
        "--scene",
        "night+ir",
        "--scene",
        "day",
        "--excluded",
        "drop-frame",
        "--classes",
        "person,car",
        "--classes",
        "dog",
    ])
    .unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(patience, None);
    assert_eq!(epochs, None);
    assert_eq!(
        data.scenes(),
        vec![SceneFilter::DAY, SceneFilter::NIGHT_IR],
        "repeated, deduplicated, in order"
    );
    assert_eq!(data.excluded, Excluded::DropFrame);
    assert_eq!(data.class_list().unwrap(), ["person", "car", "dog"]);

    let TrainCommand::Run(RunArgs { data, patience, .. }) =
        parse(&["run", "--model", "yolo26n", "--patience", "0"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(patience, Some(0), "0 = early stopping off");
    assert_eq!(data.scenes(), vec![SceneFilter::ALL_SCENES]);
    assert_eq!(data.excluded, Excluded::Background);
    assert_eq!(data.class_list(), None);
    assert!(parse(&["run", "--model", "a", "--scene", "dusk"]).is_err());
    assert!(parse(&["run", "--model", "a", "--excluded", "x"]).is_err());
}

#[test]
fn help_states_the_recommended_starting_points() {
    // The `--epochs` / `--patience` help text is static; keep it in sync with the table.
    use crate::resources::catalog::TrainFamily;
    use recipe::recommended;
    let y = recommended(TrainFamily::Yolo26);
    let r = recommended(TrainFamily::Rfdetr);
    let t = recommended(TrainFamily::Rtdetrv2);
    assert_eq!(recommended(TrainFamily::Dfine).epochs, t.epochs);
    assert_eq!((y.epochs, r.epochs, t.epochs), (100, 100, 80));
    assert_eq!((y.patience, r.patience, t.patience), (15, 10, 10));
}

#[test]
fn classes_command_parses_and_tabulates() {
    let TrainCommand::Classes(a) = parse(&[
        "classes",
        "--dataset",
        "a",
        "--dataset",
        "b",
        "--scene",
        "night+ir",
        "--rename",
        "x=y",
        "--json",
    ])
    .unwrap() else {
        panic!("not classes")
    };
    assert_eq!(a.datasets.len(), 2);
    assert_eq!(a.scene, Some(SceneFilter::NIGHT_IR));
    assert!(a.json);

    let dir = std::env::temp_dir().join(format!("bop-cli-classes-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(dir.join("images")).unwrap();
    std::fs::create_dir_all(dir.join("labels")).unwrap();
    std::fs::write(dir.join("classes.txt"), "person\ncar").unwrap();
    let mut images = Vec::new();
    for (name, label, scene) in [
        ("a.jpg", "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", "day"),
        ("b.jpg", "0 0.5 0.5 0.2 0.2\n", "night"),
        ("c.jpg", "0 0.5 0.5 0.2 0.2\n0 0.2 0.2 0.1 0.1\n", "ir"),
    ] {
        image::RgbImage::new(64, 48)
            .save(dir.join("images").join(name))
            .unwrap();
        let stem = name.trim_end_matches(".jpg");
        std::fs::write(dir.join("labels").join(format!("{stem}.txt")), label).unwrap();
        images.push(serde_json::json!({"file": name, "width": 64, "height": 48, "tags": [scene]}));
    }
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_vec(&serde_json::json!({"images": images})).unwrap(),
    )
    .unwrap();
    let sources = vec![dataset::read_export(&dir).unwrap()];
    let inv = dataset::inventory(&sources, &BTreeMap::new());
    let _ = std::fs::remove_dir_all(&dir);

    let t = classes_text(&inv, None);
    let person = t.lines().find(|l| l.starts_with("person")).unwrap();
    assert_eq!(
        person.split_whitespace().collect::<Vec<_>>(),
        ["person", "4", "3", "1", "1", "2", "0"]
    );
    assert!(
        !t.contains("in "),
        "no in-scope column without --scene: {t}"
    );
    let t = classes_text(&inv, Some(SceneFilter::NIGHT_IR));
    assert!(t.lines().next().unwrap().ends_with("in night+ir"));
    let person = t.lines().find(|l| l.starts_with("person")).unwrap();
    assert!(person.ends_with(" 3"), "{person}");
    let car = t.lines().find(|l| l.starts_with("car")).unwrap();
    assert!(car.ends_with(" 0"), "{car}");
    let j: serde_json::Value =
        serde_json::from_str(&classes_json(&inv, Some(SceneFilter::DAY)).unwrap()).unwrap();
    assert_eq!(j[0]["name"], "person");
    assert_eq!(j[0]["in_scope"], 1);
    assert_eq!(j[0]["by_scene"]["ir"], 2);
}

fn prepare_data(args: &[&str]) -> DataArgs {
    let mut v = vec!["prepare", "--out", "o"];
    v.extend_from_slice(args);
    let TrainCommand::Prepare { data, .. } = parse(&v).unwrap() else {
        panic!("not prepare")
    };
    data
}

#[test]
fn the_static_cap_flag_overrides_the_config_in_memory() {
    let mut cfg = Config::default();
    cfg.training.static_cap = 7;
    let none = prepare_data(&[]);
    assert_eq!(none.static_cap, None);
    assert_eq!(none.with_static_cap(&cfg).training.static_cap, 7);
    let off = prepare_data(&["--static-cap", "0"]);
    let c = off.with_static_cap(&cfg);
    assert_eq!(c.training.static_cap_option(), None);
    assert_eq!(cfg.training.static_cap, 7, "the config itself is unchanged");
    let five = prepare_data(&["--static-cap", "5"]);
    assert_eq!(
        five.with_static_cap(&cfg).training.static_cap_option(),
        Some(5)
    );
    assert!(parse(&["prepare", "--out", "o", "--static-cap", "-1"]).is_err());
    assert!(parse(&["prepare", "--out", "o", "--static-cap", "100001"]).is_err());
    // `train run` takes it too.
    let TrainCommand::Run(RunArgs { data, .. }) =
        parse(&["run", "--model", "yolo26n", "--static-cap", "3"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(data.static_cap, Some(3));
}

#[test]
fn the_ignore_flag_overrides_the_config_in_memory() {
    let mut cfg = Config::default();
    assert_eq!(cfg.training.ignore, IgnoreMode::Background);
    let none = prepare_data(&[]);
    assert_eq!(none.ignore, None);
    assert_eq!(
        none.with_plan_flags(&cfg).training.ignore,
        IgnoreMode::Background
    );
    let drop = prepare_data(&["--ignore", "drop-frame"]);
    assert_eq!(
        drop.with_plan_flags(&cfg).training.ignore,
        IgnoreMode::DropFrame
    );
    assert_eq!(cfg.training.ignore, IgnoreMode::Background, "unchanged");
    cfg.training.ignore = IgnoreMode::DropFrame;
    assert_eq!(
        none.with_plan_flags(&cfg).training.ignore,
        IgnoreMode::DropFrame,
        "no flag: the config's"
    );
    let back = prepare_data(&["--ignore", "background", "--static-cap", "4"]);
    let c = back.with_plan_flags(&cfg);
    assert_eq!(c.training.ignore, IgnoreMode::Background);
    assert_eq!(c.training.static_cap_option(), Some(4), "both flags apply");
    assert!(parse(&["prepare", "--out", "o", "--ignore", "skip"]).is_err());
    assert!(
        parse(&["prepare", "--out", "o", "--ignore", ""]).is_err(),
        "an empty value is refused, not read as the default"
    );
    let TrainCommand::Run(RunArgs { data, .. }) =
        parse(&["run", "--model", "yolo26n", "--ignore", "drop-frame"]).unwrap()
    else {
        panic!("not run")
    };
    assert_eq!(data.ignore, Some(IgnoreMode::DropFrame));
}

#[test]
fn balance_flags_parse() {
    use dataset::BalanceAxis::*;
    let cfg = Config::default();
    let d = prepare_data(&["--balance", "class,scene", "--balance", "camera-day"]);
    let b = d.balance(&cfg).unwrap();
    assert_eq!(
        b.axes.iter().copied().collect::<Vec<_>>(),
        [Class, Scene, CameraDay]
    );
    assert_eq!((b.strength, b.max_repeat, b.cap_dominant), (0.5, 4, None));
    let d = prepare_data(&[
        "--balance",
        "camera",
        "--balance-strength",
        "1",
        "--balance-max-repeat",
        "8",
        "--balance-cap",
        "2.5",
    ]);
    let b = d.balance(&cfg).unwrap();
    assert_eq!(
        (b.strength, b.max_repeat, b.cap_dominant),
        (1.0, 8, Some(2.5))
    );
    assert!(
        prepare_data(&["--balance", "off"])
            .balance(&cfg)
            .unwrap()
            .is_off()
    );
    assert!(prepare_data(&[]).balance(&cfg).unwrap().is_off());
}

#[test]
fn balance_flags_reject_bad_values() {
    let cfg = Config::default();
    let e = prepare_data(&["--balance", "class,weather"])
        .balance(&cfg)
        .unwrap_err();
    assert!(e.to_string().contains("'weather'"), "{e}");
    assert!(
        prepare_data(&["--balance", "class", "--balance-strength", "1.5"])
            .balance(&cfg)
            .is_err()
    );
    assert!(
        prepare_data(&["--balance", "class", "--balance-max-repeat", "11"])
            .balance(&cfg)
            .is_err()
    );
    assert!(
        prepare_data(&["--balance", "class", "--balance-cap", "0.5"])
            .balance(&cfg)
            .is_err()
    );
}

#[test]
fn balance_defaults_to_the_config() {
    let mut cfg = Config::default();
    cfg.training.balance = Some(dataset::Balance {
        axes: [dataset::BalanceAxis::Scene].into(),
        max_repeat: 6,
        ..Default::default()
    });
    let b = prepare_data(&[]).balance(&cfg).unwrap();
    assert_eq!(b.axes.len(), 1);
    assert_eq!(b.max_repeat, 6);
    // A flag wins; `off` switches the config default off.
    let b = prepare_data(&["--balance", "class", "--balance-strength", "1"])
        .balance(&cfg)
        .unwrap();
    assert!(b.axes.contains(&dataset::BalanceAxis::Class) && b.axes.len() == 1);
    assert_eq!((b.strength, b.max_repeat), (1.0, 6));
    assert!(
        prepare_data(&["--balance", "off"])
            .balance(&cfg)
            .unwrap()
            .is_off()
    );
}

/// With the training folder's drive away, `prepare` makes nothing in its place, and `list` does
/// not say that there are no runs.
#[test]
fn prepare_and_list_say_that_the_training_folder_is_away() {
    let tmp = crate::test_dirs::TempDir::new("cli-away");
    let drive = tmp.join("drive");
    let mut cfg = Config {
        download_dir: Some(tmp.to_path_buf()),
        ..Config::default()
    };
    cfg.training.dir = Some(drive.join("training"));
    let out = drive.join("training").join("mine");
    let e = cmd_prepare(&cfg, &prepare_data(&[]), Some(out), false, false).unwrap_err();
    assert!(
        e.to_string()
            .starts_with("not prepared: The training folder is not available: "),
        "{e}"
    );
    assert!(!drive.exists());
    // Elsewhere it is no hindrance: the next step is what is missing.
    let e = cmd_prepare(
        &cfg,
        &prepare_data(&[]),
        Some(tmp.join("mine")),
        false,
        false,
    )
    .unwrap_err();
    assert!(e.to_string().starts_with("no dataset: "), "{e}");

    let why = crate::training::folder_problem(&cfg).unwrap();
    assert_eq!(list_text(&cfg), format!("{why}\n"));
    std::fs::create_dir_all(drive.join("training")).unwrap();
    assert!(list_text(&cfg).starts_with("no training runs in "));
    // Not there in a way that reading `runs.json` calls an error (on Unix).
    std::fs::write(tmp.join("file"), "x").unwrap();
    cfg.training.dir = Some(tmp.join("file").join("training"));
    let why = crate::training::folder_problem(&cfg).unwrap();
    assert_eq!(list_text(&cfg), format!("{why}\n"));
}

#[test]
fn prepare_dry_run_needs_no_out() {
    assert!(parse(&["prepare", "--dry-run"]).is_ok());
    assert!(parse(&["prepare"]).is_err());
}

fn map(v: &[(&str, usize)]) -> BTreeMap<String, usize> {
    v.iter().map(|(k, n)| (k.to_string(), *n)).collect()
}

#[test]
fn dry_run_text_shows_before_and_after() {
    let balance = dataset::Balance {
        axes: [dataset::BalanceAxis::Class, dataset::BalanceAxis::CameraDay].into(),
        cap_dominant: Some(3.0),
        ..Default::default()
    };
    let report = dataset::BalanceReport {
        balance: balance.clone(),
        before: dataset::BalanceCounts {
            images: 209,
            boxes_per_class: map(&[("person", 443), ("raccoon", 32)]),
            frames_per_class: map(&[("person", 150), ("raccoon", 20)]),
            frames_per_scene: map(&[("day", 180), ("ir", 29)]),
            frames_per_camera: map(&[("front", 150), ("yard", 59)]),
            camera_days: vec![("front/2026-01-02".into(), 100)],
            negative_share: 0.15,
        },
        after: dataset::BalanceCounts {
            images: 412,
            boxes_per_class: map(&[("person", 443), ("raccoon", 118)]),
            frames_per_class: map(&[("person", 150), ("raccoon", 70)]),
            frames_per_scene: map(&[("day", 250), ("ir", 162)]),
            frames_per_camera: map(&[("front", 250), ("yard", 162)]),
            camera_days: vec![("front/2026-01-02".into(), 130)],
            negative_share: 0.14,
        },
        frames_before: 209,
        frames_after: 200,
        dropped: 9,
        max_repeat: 4,
    };
    let plan = dataset::Plan {
        classes: vec!["person".into(), "raccoon".into()],
        train: vec![((0, 0), 1); 200],
        valid: vec![(0, 1); 20],
        heldout: vec![(0, 2); 40],
        warnings: vec!["few unique frames".into()],
        balance: Some(report),
        stats: dataset::Stats {
            valid_groups: vec!["yard/2026-10-01".into()],
            ..Default::default()
        },
        ..Default::default()
    };
    let t = dry_run_text(&plan, &[], &balance);
    assert!(t.contains("validation on 1 camera day(s) kept out of training: yard/2026-10-01"));
    assert!(
        t.contains("200 training frames, 20 validation, 40 held-out"),
        "{t}"
    );
    assert!(t.contains("images per epoch: 209 -> 412"), "{t}");
    assert!(t.contains("9 capped"), "{t}");
    assert!(
        t.contains("raccoon: boxes 32 -> 118, frames 20 -> 70"),
        "{t}"
    );
    assert!(t.contains("person: boxes 443 -> 443"), "{t}");
    assert!(t.contains("frames per scene"), "{t}");
    assert!(t.contains("ir") && t.contains("29 -> 162"), "{t}");
    assert!(t.contains("top cameras") && t.contains("front"), "{t}");
    assert!(
        t.contains("top camera-days") && t.contains("front/2026-01-02"),
        "{t}"
    );
    assert!(t.contains("warning: few unique frames"), "{t}");
    assert!(t.contains("15.0% -> 14.0%"), "{t}");
    // Without balancing: the split and the boxes per class.
    let mut plain = plan.clone();
    plain.balance = None;
    plain.stats.train_boxes = map(&[("person", 443)]);
    let t = dry_run_text(&plain, &[], &dataset::Balance::default());
    assert!(
        t.contains("person: 443") && t.contains("balance: off"),
        "{t}"
    );
    assert!(!t.contains("images per epoch"), "{t}");
}

/// The training folder of a config of its own, with one run's folder in it.
fn one_run_folder(tag: &str) -> (crate::test_dirs::TempDir, Config, PathBuf) {
    let tmp = crate::test_dirs::TempDir::new(tag);
    let cfg = Config {
        download_dir: Some(tmp.to_path_buf()),
        ..Config::default()
    };
    let run = crate::training::training_dir(&cfg).join("20261101-a");
    std::fs::create_dir_all(&run).unwrap();
    std::fs::write(run.join("train.log"), "epoch 1").unwrap();
    (tmp, cfg, run)
}

/// `runs.json` with the finished run of the folder `run`, of record format `format`.
fn runs_json(run: &Path, format: u32) -> String {
    serde_json::json!([{
        "format": format, "id": run.file_name().unwrap().to_str().unwrap(), "name": "mine",
        "created": "2026-11-01T02:05:04Z", "state": "done", "stage": null, "step": 8, "steps": 8,
        "percent": 100, "detail": "", "device": "cuda", "run_dir": run,
        "request": {"recipe": TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap(),
                    "datasets": []}
    }])
    .to_string()
}

/// N149: a run folder is called lost, and one to delete, only when every record is known. Else `train
/// list` names what is in the way.
#[test]
fn list_never_says_that_a_run_can_go_while_records_are_unknown() {
    let (_tmp, cfg, run) = one_run_folder("cli-list-unknown");
    let store = crate::training::runs_file(&cfg);
    let (file, folder) = (store.display().to_string(), run.display().to_string());
    let format = crate::training::task::RECORD_FORMAT;
    let unknown = |what: &str, why: &str| {
        let t = list_text(&cfg);
        assert!(t.contains("may be missing from this list"), "{what}: {t}");
        assert!(t.contains(why) && t.contains(&folder), "{what}: {t}");
        assert!(t.contains("keep them"), "{what}: {t}");
        for wrong in ["delete", "was lost", "no training runs"] {
            assert!(!t.contains(wrong), "{what}: {t}");
        }
    };
    unknown("no file", &format!("{file} is not there"));
    std::fs::write(&store, "[{\"id\":").unwrap();
    unknown("damaged", &format!("{file} is damaged"));
    std::fs::write(&store, runs_json(&run, format + 1)).unwrap();
    unknown("newer", &format!("{file} holds 1 record(s)"));
    std::fs::remove_file(&store).unwrap();
    std::fs::create_dir(&store).unwrap();
    unknown("not readable", &format!("{file} cannot be read"));
    std::fs::remove_dir(&store).unwrap();

    // Its record is in the memory of the queue that trains it, which could not save the file.
    std::fs::write(&store, "[]").unwrap();
    let training = crate::storage::Busy::hold(&run);
    unknown("in training", &format!("a training is using {folder}"));
    drop(training);

    // Every record is known: the folder has none. Why is not known.
    let t = list_text(&cfg);
    assert!(t.starts_with("no training runs in "), "{t}");
    assert!(
        t.contains("delete only what you do not need") && t.contains(&folder),
        "{t}"
    );
    for cause in ["was not saved", "you removed", "an earlier version lost"] {
        assert!(t.contains(cause), "{t}");
    }
    std::fs::write(&store, runs_json(&run, format)).unwrap();
    let t = list_text(&cfg);
    assert!(t.starts_with("20261101-a  mine  "), "{t}");
    assert_eq!(t.lines().count(), 1, "{t}");
}

/// The service set the damaged file aside at its start: `runs.json` is whole again, and what was in it is
/// still not known.
#[test]
fn list_names_the_file_that_was_set_aside() {
    let (_tmp, cfg, run) = one_run_folder("cli-list-aside");
    let store = crate::training::runs_file(&cfg);
    std::fs::write(&store, "[{\"id\":").unwrap();
    let fake = Arc::new(crate::resources::export::fake::Fake::default());
    TrainingService::start(
        fake.clone(),
        fake,
        Arc::new(crate::training::job::NoHooks),
        Some(store.clone()),
    )
    .shutdown();
    std::fs::write(&store, "[]").unwrap();
    let aside = std::fs::read_dir(store.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.to_string_lossy().contains("runs.json.corrupt-"))
        .expect("the damaged file is set aside");
    let t = list_text(&cfg);
    assert!(t.contains(&aside.display().to_string()), "{t}");
    assert!(t.contains("put them back into"), "how to end it: {t}");
    assert!(t.contains(&run.display().to_string()), "{t}");
    assert!(t.contains("keep them") && !t.contains("delete"), "{t}");
}

/// N152: what `train prepare` refuses, it refuses before the public subset is asked for: a large download.
#[test]
fn prepare_refuses_before_it_downloads_the_public_subset() {
    let tmp = crate::test_dirs::TempDir::new("cli-public");
    let cfg = Config {
        download_dir: Some(tmp.to_path_buf()),
        ..Config::default()
    };
    let gone = tmp.join("gone").display().to_string();
    let refused = |args: &[&str]| {
        let out = Some(tmp.join("out"));
        let e = cmd_prepare(&cfg, &prepare_data(args), out, false, false).unwrap_err();
        format!("{e:#}")
    };
    let e = refused(&["--public"]);
    assert!(e.starts_with("no dataset: "), "{e}");
    let e = refused(&["--public", "--dataset", &gone]);
    assert!(e.contains("does not exist") && e.contains(&gone), "{e}");
    let e = refused(&["--public", "--scene", "day", "--scene", "night"]);
    assert!(e.contains("one --scene"), "{e}");
    // The folder to write into, with a dataset that can be read.
    let export = tmp.join("export");
    for d in ["images", "labels"] {
        std::fs::create_dir_all(export.join(d)).unwrap();
    }
    std::fs::write(export.join("classes.txt"), "person\n").unwrap();
    std::fs::create_dir(tmp.join("out")).unwrap();
    std::fs::write(tmp.join("out").join("mine.txt"), "x").unwrap();
    let export = export.display().to_string();
    let e = refused(&["--public", "--dataset", &export]);
    assert!(e.ends_with("is not empty"), "{e}");
}
