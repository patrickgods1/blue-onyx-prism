//! Tests of the training tabs' views ([`super`]): the environment, families, models, runs and which
//! cards each tab draws.

use super::*;
use crate::backend::detect::{
    ComputeCapability, CudaInfo, GpuAdapter, GpuVendor, HardwareInfo, apple_gpu,
};
use crate::training::capability::capability;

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

#[test]
fn a_seed_spread_reads_mean_then_min_to_max() {
    // A Comparison card's "mean of N seeds" row read "0.715 (0.713EN—0.717)".
    let s = compare::Spread {
        mean: 0.715,
        min: 0.713,
        max: 0.717,
    };
    assert_eq!(
        spread_text(Some(&s), 3, 1.0, ""),
        "0.715 (0.713\u{2013}0.717)"
    );
    assert_eq!(
        spread_text(Some(&s), 1, 100.0, " %"),
        "71.5 % (71.3\u{2013}71.7 %)"
    );
    assert_eq!(spread_text(None, 3, 1.0, ""), "\u{2014}");
}

fn nvidia(name: &str, cc: (u32, u32), vram_mb: u64, ordinal: u32) -> GpuAdapter {
    GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb,
        index: ordinal,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(cc.0, cc.1),
        }),
    }
}

/// An RTX 5090 (cu130, the automatic pick) and two cu126 cards, on a CUDA 13 driver.
fn two_lanes() -> Capability {
    capability(
        &HardwareInfo::new(
            "windows",
            "x86_64",
            vec![
                nvidia("RTX 5090", (12, 0), 32768, 0),
                nvidia("RTX 3090", (8, 6), 24576, 1),
                nvidia("GTX 1060", (6, 1), 6144, 2),
            ],
        )
        .with_cuda_driver(13, 0),
        Some(32.0),
    )
}

fn mac() -> Capability {
    capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    )
}

fn paths(root: &std::path::Path) -> TrainPaths {
    TrainPaths::new(root, root.join("models"))
}

#[test]
fn env_view_without_an_accelerator_offers_nothing() {
    let root = crate::test_dirs::TempDir::new("train-view-env-none");
    let cap = capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let v = env_view(&cap, &paths(&root), Platform::current());
    assert!(!v.ready);
    assert_eq!(v.note, "not available on this machine");
    assert_eq!(v.download, "");
    assert!(v.gpu_choices.is_empty());
    assert_eq!(v.other_env, None);
    assert_eq!(
        large_downloads(&cap, false, &EnvView::default(), &paths(&root)),
        (None, None)
    );
}

#[test]
fn env_view_names_the_download_and_the_other_lanes() {
    let root = crate::test_dirs::TempDir::new("train-view-env-lanes");
    let p = paths(&root);
    let cap = two_lanes();
    let v = env_view(&cap, &p, Platform::current());
    let auto = cap.accelerator.as_ref().unwrap().lane();
    let (dl, disk) = auto.estimate();
    assert!(!v.ready);
    assert_eq!(
        v.note,
        format!(
            "not set up: the first run downloads about {} (PyTorch {} and the trainers, {} on \
                 disk under {})",
            catalog::format_size(dl),
            auto.as_str(),
            catalog::format_size(disk),
            p.export.tools.display()
        )
    );
    assert_eq!(
        v.download,
        format!(
            "the training environment (about {})",
            catalog::format_size(dl)
        )
    );
    let values: Vec<&str> = v.gpu_choices.iter().map(|g| g.value.as_str()).collect();
    assert_eq!(values, ["cuda:0", "cuda:1", "cuda:2"]);
    // Both cu126 cards share one entry; the automatic pick's lane is not listed.
    let other = cap.cuda_options[1].lane();
    assert_ne!(other, auto);
    assert_eq!(
        v.other_env.as_deref(),
        Some(
            format!(
                "PyTorch {}, about {}, for RTX 3090, GTX 1060",
                other.as_str(),
                catalog::format_size(other.estimate().0)
            )
            .as_str()
        )
    );
    // Large downloads allowed: no confirmation.
    assert_eq!(large_downloads(&cap, true, &v, &p), (None, None));
    // Not allowed: the import names the environment, the auto-label run the other GPU too.
    let (import, label) = large_downloads(&cap, false, &v, &p);
    assert!(import.unwrap().starts_with(&v.download));
    let label = label.unwrap();
    assert!(label.starts_with(&v.download), "{label}");
    assert!(
        label.contains("the training environment of another GPU if you choose it (PyTorch"),
        "{label}"
    );
}

#[test]
fn one_gpu_has_no_choices_and_no_other_lane() {
    let root = crate::test_dirs::TempDir::new("train-view-env-mac");
    let v = env_view(&mac(), &paths(&root), Platform::current());
    assert!(v.gpu_choices.is_empty());
    assert_eq!(v.other_env, None);
    assert!(v.note.starts_with("not set up: "), "{}", v.note);
}

#[test]
fn family_rows_pad_to_the_widest_family() {
    let cap = mac();
    let (rows, cols) = family_rows(&cap);
    assert_eq!(rows.len(), cap.families.len());
    assert_eq!(
        cols,
        cap.families.iter().map(|f| f.sizes.len()).max().unwrap()
    );
    for (row, f) in rows.iter().zip(&cap.families) {
        assert_eq!(row.title, f.title);
        assert_eq!(row.sizes.len() + row.pad, cols);
        assert_eq!(row.default_lr, recipe::default_lr_label(f.family));
        let r = recipe::recommended(f.family);
        assert_eq!(
            row.recommended,
            format!(
                "{} ep \u{b7} patience {} \u{b7} lr {}",
                r.epochs, r.patience, row.default_lr
            )
        );
        for (cell, z) in row.sizes.iter().zip(&f.sizes) {
            assert_eq!(cell.label, f.family.base_name(z.size));
            assert_eq!(cell.weight, latency_parts(z.latency).0);
            // An estimate is shown with its short form, or neither.
            assert_eq!(cell.estimate.is_empty(), cell.short.is_empty());
        }
    }
}

#[test]
fn notices_and_latencies_are_listed_once_in_order() {
    let cap = mac();
    let notices = notice_rows(&cap);
    let mut seen = Vec::new();
    for n in &notices {
        assert!(!seen.contains(&n.notice), "{}", n.notice);
        seen.push(n.notice);
    }
    for f in cap.families.iter().filter(|f| f.available) {
        let row = notices
            .iter()
            .find(|n| n.notice == f.family.notice())
            .unwrap();
        assert!(row.families.split(", ").any(|t| t == f.title));
    }
    let weights: Vec<&str> = latency_rows(&cap).iter().map(|l| l.weight).collect();
    let rank = |w: &str| match w {
        "light" => 0,
        "medium" => 1,
        _ => 2,
    };
    assert!(
        weights.windows(2).all(|w| rank(w[0]) < rank(w[1])),
        "{weights:?}"
    );
}

#[test]
fn a_models_row_names_what_it_serves_and_its_speed() {
    let model = |name: &str, night: Option<&str>, verify: Option<&str>, enabled: bool| {
        let mut m = crate::config::ModelConfig {
            name: Some(name.into()),
            enabled,
            night_model: night.map(str::to_string),
            ..Default::default()
        };
        m.verify = verify.map(|v| crate::verify::VerifyConfig {
            model: v.into(),
            ..Default::default()
        });
        m
    };
    let config = crate::config::Config {
        models: vec![
            // Any spelling a config lookup takes: case, a `.onnx` file name.
            model("IPcam", Some("Night-Mine"), Some("night-mine.onnx"), true),
            model("Other", Some("Night-Mine"), None, false),
        ],
        ..Default::default()
    };
    let roles = roles_of(&config);
    assert_eq!(
        roles["night-mine"],
        ["night model of IPcam", "verifier of IPcam"],
        "a disabled model is served by nothing"
    );
    assert_eq!(roles.len(), 1);
    let b = BenchSummary {
        ms_p50: Some(12.34),
        device: Some("openvino:gpu".into()),
        ..Default::default()
    };
    assert_eq!(speed_text(Some(&b)), "12.3 ms \u{b7} openvino:gpu");
    assert_eq!(speed_text(None), "\u{2014}");
}

#[test]
fn the_current_default_line_names_what_serves_it_and_its_results() {
    let config = crate::config::Config {
        models: vec![
            crate::config::ModelConfig {
                name: Some("Old".into()),
                enabled: false,
                ..Default::default()
            },
            crate::config::ModelConfig {
                name: Some("IPcam General".into()),
                enabled: true,
                night_model: Some("night-x".into()),
                verify: Some(crate::verify::VerifyConfig {
                    enabled: true,
                    model: "checker".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    // Results are looked up by the normalized name; the link encodes the configured one.
    let c = CurrentDefault::of(&config, |m| m == "ipcam general");
    assert_eq!(c.name, "IPcam General");
    assert_eq!(
        (c.night.as_str(), c.verifier.as_str()),
        ("night-x", "checker")
    );
    assert_eq!(c.bench_href, "/benchmark/compare?model=IPcam%20General");
    let none = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        none.bench_href, "",
        "no results: the line links the Benchmark page"
    );
    // The three states: results (history is not asked), history only, neither.
    let both = CurrentDefault::of(&config, |m| m == "ipcam general")
        .with_history(|_| Some(("IPcam General".into(), 2)));
    assert_eq!(both.history_href, "", "results win");
    let kept = CurrentDefault::of(&config, |_| false)
        .with_history(|m| (m == "IPcam General").then(|| ("IPcam general".into(), 3)));
    assert_eq!(
        (kept.history_href.as_str(), kept.history_runs.as_str()),
        ("/benchmark/history?model=IPcam%20general", "3 earlier runs"),
        "history's own key in the link"
    );
    let one =
        CurrentDefault::of(&config, |_| false).with_history(|_| Some(("IPcam General".into(), 1)));
    assert_eq!(one.history_runs, "1 earlier run");
    let never = CurrentDefault::of(&config, |_| false).with_history(|_| None);
    assert_eq!(
        (never.bench_href.as_str(), never.history_href.as_str()),
        ("", "")
    );
    let mut bare = config.clone();
    bare.models[1].night_model = None;
    bare.models[1].verify = None;
    let c = CurrentDefault::of(&bare, |_| false);
    assert_eq!((c.night.as_str(), c.verifier.as_str()), ("", ""));
    assert_eq!(
        CurrentDefault::of(&crate::config::Config::default(), |_| true),
        CurrentDefault::default(),
        "no model, no line"
    );
    assert_eq!(
        (c.configured.as_str(), c.idle),
        ("", false),
        "the default serves"
    );
}

#[test]
fn a_disabled_or_missing_default_is_said_with_what_serves_instead() {
    let model = |name: &str, enabled: bool| crate::config::ModelConfig {
        name: Some(name.into()),
        enabled,
        ..Default::default()
    };
    // The configured default is disabled and nothing else is enabled: nothing serves.
    let mut config = crate::config::Config {
        models: vec![
            model("custom-rf-detr-nano-6", false),
            model("IPcam-general", false),
        ],
        default_model: Some("custom-rf-detr-nano-6".into()),
        ..Default::default()
    };
    let c = CurrentDefault::of(&config, |_| true);
    assert_eq!(c.name, "", "nothing is served");
    assert_eq!(
        (c.configured.as_str(), c.configured_state, c.idle),
        ("custom-rf-detr-nano-6", "disabled", false)
    );
    // Another model is enabled: it serves in the default's place, and the line names both.
    config.models[1].enabled = true;
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(c.name, "IPcam-general");
    assert_eq!(
        (c.configured.as_str(), c.configured_state),
        ("custom-rf-detr-nano-6", "disabled")
    );
    // A default the config does not list.
    config.default_model = Some("gone".into());
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        (c.name.as_str(), c.configured.as_str(), c.configured_state),
        ("IPcam-general", "gone", "not in the config")
    );
    // No default set and no model enabled.
    config.default_model = None;
    config.models[1].enabled = false;
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        (c.name.as_str(), c.configured.as_str(), c.idle),
        ("", "", true)
    );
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

#[test]
fn form_defaults_show_blank_for_unset() {
    assert_eq!(blank_or::<u32>(None), "");
    assert_eq!(blank_or(Some(0.0005_f32)), "0.0005");
    let choices = lr_schedule_choices(None);
    assert_eq!(choices[0].value, "");
    assert_eq!(choices.iter().filter(|c| c.selected).count(), 1);
    assert!(choices[0].selected);
    let s = recipe::LrSchedule::ALL[0];
    let choices = lr_schedule_choices(Some(s));
    let picked: Vec<&str> = choices
        .iter()
        .filter(|c| c.selected)
        .map(|c| c.value)
        .collect();
    assert_eq!(picked, [s.as_str()]);
    let (metrics, hint) = select_choices(&Default::default());
    assert_eq!(metrics.iter().filter(|m| m.selected).count(), 1);
    assert_eq!(metrics.iter().find(|m| m.selected).unwrap().hint, hint);
    let scenes = scene_choices();
    assert_eq!(scenes.len(), SCENE_CHOICES.len());
    assert_eq!(scenes[0].value, "all");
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
