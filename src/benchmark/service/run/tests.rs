//! Tests of the service's run ([`super`]): a model's own device, and the saves.

use super::super::tests::request;
use super::super::{BenchmarkService, RunState};
use super::*;
use crate::backend::spec;
use crate::benchmark::eval::Goal;
use crate::benchmark::grade::{AccuracyMetric, Weights};
use crate::benchmark::results_io;
use std::collections::HashMap;
use std::path::Path;
use std::time::Duration;

/// G1: a request without devices runs a model on its own device only, whatever else the
/// machine has. (No runtime here: the one row fails, which is what counts.)
#[test]
fn no_devices_means_the_models_own_device() {
    assert_eq!(
        own_device(Some("ort:cpu")),
        Some(vec![
            spec::parse("ort:cpu").unwrap().device().copied().unwrap()
        ])
    );
    assert_eq!(own_device(None), None);

    let dir = crate::test_dirs::TempDir::new("own");
    let svc = BenchmarkService::new();
    svc.start(one_model(&dir), request(&["m"])).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(30)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Done, "{st:?}");
    let devices: Vec<&str> = st.models[0]
        .devices
        .iter()
        .map(|d| d.device.as_str())
        .collect();
    assert_eq!(devices, ["ort:cuda:0"], "{st:?}");
}

/// A server in `dir` with the model `m` on `ort:cuda:0` and no runtime.
fn one_model(dir: &Path) -> RunContext {
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"not a model").unwrap();
    let config = Config {
        models: vec![crate::config::ModelConfig {
            name: Some("m".into()),
            path: model,
            device: Some("ort:cuda:0".into()),
            family: crate::model::ModelFamilyKind::Yolo5,
            ..Default::default()
        }],
        download_dir: Some(dir.to_path_buf()),
        ..Default::default()
    };
    let rt = Runtimes::new_with(
        &CoreOptions {
            openvino_dir: Some(dir.join("none")),
            ..Default::default()
        },
        &crate::backend::OrtOptions {
            onnxruntime_dir: Some(dir.join("none")),
            default_dir: Some(dir.join("none")),
            cuda_libs_dir: None,
        },
    );
    RunContext {
        config,
        results_path: dir.join("benchmark.json"),
        runtimes: Some(Arc::new(Mutex::new(rt))),
        loaded: HashMap::new(),
        resources: None,
        profile: None,
        metrics: None,
    }
}

/// A burst test that gave up on its worker leaves it on the device, so the breadcrumb keeps the
/// device's name while the results are saved.
#[test]
fn a_device_the_burst_test_left_busy_stays_on_record() {
    use crate::benchmark::burst::BurstResult;
    use crate::benchmark::report::test_support::{dev, model, scene};
    let reapers = crate::worker::Reapers::leaked();
    let gpu = spec::parse("ort:cuda:0").unwrap().device().copied();
    let mut r = model(vec![dev("ort:cuda:0", 20.0, scene())], None);
    assert!(!left_busy(reapers, gpu, &r));
    // Its worker never loaded: the compile may still run.
    let run = r.devices[0].run.as_mut().unwrap();
    run.burst = Some(BurstResult {
        error: Some("its worker did not load".into()),
        ..Default::default()
    });
    assert!(left_busy(reapers, gpu, &r));
    r.devices[0].run.as_mut().unwrap().burst = Some(BurstResult::default());
    assert!(!left_busy(reapers, gpu, &r));
    // An inference that has not returned, before it counts as a hang.
    let call = Arc::new(());
    let alive = Arc::downgrade(&call);
    let now = Instant::now();
    let counts_from = now + crate::backend::hang::BLOCKED_AFTER;
    reapers.hangs().mark("ort:cuda:0", now, counts_from, alive);
    assert!(left_busy(reapers, gpu, &r));
    drop(call);
    assert!(!left_busy(reapers, gpu, &r));
}

/// A Cancel used to have no effect while another process held the results file, for up to ten
/// minutes. Now the run ends, and says that its last model is not saved.
#[test]
fn a_cancel_ends_the_wait_for_another_process() {
    let dir = crate::test_dirs::TempDir::new("cancel-save");
    let ctx = one_model(&dir);
    let results = ctx.results_path.clone();
    let other = std::fs::File::create(dir.join(results_io::LOCK_FILE)).unwrap();
    fs4::FileExt::try_lock(&other).unwrap();
    let svc = BenchmarkService::new();
    svc.start(ctx, request(&["m"])).unwrap();
    let started = Instant::now();
    while svc.status().models.is_empty() {
        assert!(started.elapsed() < Duration::from_secs(30));
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(svc.is_running(), "it waits for the lock");
    assert!(svc.cancel());
    assert!(svc.wait_idle(Duration::from_secs(30)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Cancelled, "{st:?}");
    assert!(
        st.message
            .as_deref()
            .is_some_and(|m| m.contains("not saved")),
        "{st:?}"
    );
    assert!(!results.exists());
}

fn model(name: &str, datasets: &[&str]) -> ModelResult {
    let mut m = ModelResult::failed(name, "", String::new());
    m.error = None;
    m.datasets = datasets.iter().map(|d| d.to_string()).collect();
    m
}

fn info(id: &str, title: &str) -> super::super::super::report::ImageSetInfo {
    let mut s = super::super::super::report::ImageSetInfo::of(&ImageSet::sample());
    s.id = id.into();
    s.title = title.into();
    s
}

fn results(
    hw: &str,
    models: Vec<ModelResult>,
    sets: Vec<super::super::super::report::ImageSetInfo>,
) -> BenchmarkResults {
    let mut r = BenchmarkResults::new(
        HardwareSummary {
            cpu: hw.into(),
            ..Default::default()
        },
        RuntimeVersions::default(),
        models,
    );
    r.image_sets = sets;
    r
}

/// Merging a run's models one at a time (each through the file) gives the single merge
/// of all of them, also where a merge of the first model alone would drop a set (BM-11).
#[test]
fn per_model_saves_equal_one_merge() {
    let run_sets = || vec![info("s1", "new"), info("s3", "new")];
    let run_models = || vec![model("a", &[]), model("c", &["s1", "s3"])];
    let prevs = [
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        Some(results(
            "other",
            vec![model("b", &["s2"])],
            vec![info("s2", "old")],
        )),
        None,
    ];
    for prev in prevs {
        for models in [run_models(), vec![model("a", &[]), model("x", &[])]] {
            let one =
                BenchmarkResults::merge(prev.clone(), results("hw", models.clone(), run_sets()));
            let mut saver = Saver {
                hardware: HardwareSummary {
                    cpu: "hw".into(),
                    ..Default::default()
                },
                versions: RuntimeVersions::default(),
                retain_sets: None,
                finalized: false,
                bookkeeping_ms: 0.0,
                snapshot: RunSnapshot::default(),
            };
            let mut file = prev.clone();
            let n = models.len();
            for (i, m) in models.into_iter().enumerate() {
                let new = results("hw", vec![m], run_sets());
                // Through JSON, like the file.
                let merged = saver.merge(file.take(), new, i + 1 == n);
                file =
                    Some(serde_json::from_str(&serde_json::to_string(&merged).unwrap()).unwrap());
            }
            let file = file.unwrap();
            assert_eq!(file.models, one.models);
            assert_eq!(file.image_sets, one.image_sets, "{prev:?}");
        }
    }
    // The case a naive per-model merge gets wrong: "a" alone drops s1 (only "a" referred
    // to it), which then comes back after s2.
    let one = BenchmarkResults::merge(
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        results("hw", run_models(), run_sets()),
    );
    let ids: Vec<&str> = one.image_sets.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(ids, ["s1", "s2", "s3"]);
}

/// The CLI's one save of a run and the service's save per model, both through
/// [`save::save`] and the file, write the same `benchmark.json` (QA-123).
#[test]
fn cli_and_service_saves_write_the_same_file() {
    // Every stamp fixed, the models' too: `ModelResult::failed` stamps the current second, and
    // the CLI's and the service's results are built at different moments (a slow runner
    // crossed a second between them).
    let fixed = |mut r: BenchmarkResults| {
        r.timestamp = "2026-11-24T00:00:00Z".into();
        for m in &mut r.models {
            m.timestamp = "2026-11-24T00:00:00Z".into();
        }
        r
    };
    let goal = Goal::default();
    fn what<'a>(path: &'a Path, results: BenchmarkResults, goal: &'a Goal) -> Save<'a> {
        Save {
            path,
            results,
            sets: &[],
            cameras: None,
            goal,
            metric: AccuracyMetric::default(),
            weights: Weights::default(),
            cancelled: None,
        }
    }
    let run_sets = || vec![info("s1", "new"), info("s3", "new")];
    let prevs = [
        Some(results(
            "hw",
            vec![model("a", &["s1"]), model("b", &["s2"])],
            vec![info("s1", "old"), info("s2", "old")],
        )),
        Some(results(
            "other",
            vec![model("b", &["s2"])],
            vec![info("s2", "old")],
        )),
        None,
    ];
    for prev in prevs {
        let dir = crate::test_dirs::TempDir::new("bench-save");
        // The history and the predictions are found by the folder.
        let (cli, svc) = (dir.join("cli/r.json"), dir.join("svc/r.json"));
        if let Some(p) = &prev {
            p.save(&cli).unwrap();
            p.save(&svc).unwrap();
        }
        let models = || vec![model("a", &[]), model("c", &["s1", "s3"])];
        // The CLI: one merge of the whole run.
        let new = fixed(results("hw", models(), run_sets()));
        let mut once = RunSnapshot::default();
        let c = save::save(what(&cli, new, &goal), &mut once, BenchmarkResults::merge).unwrap();
        assert_eq!(
            c.merge_warning.is_some(),
            prev.as_ref().is_some_and(|p| p.hardware.cpu == "other")
        );
        // The service: one save per finished model, each through the file.
        let mut saver = Saver {
            hardware: HardwareSummary {
                cpu: "hw".into(),
                ..Default::default()
            },
            versions: RuntimeVersions::default(),
            retain_sets: None,
            finalized: false,
            bookkeeping_ms: 0.0,
            snapshot: RunSnapshot::default(),
        };
        let n = models().len();
        for (i, m) in models().into_iter().enumerate() {
            let new = fixed(results("hw", vec![m], run_sets()));
            save::save(what(&svc, new, &goal), &mut once, |p, n2| {
                saver.merge(p, n2, i + 1 == n)
            })
            .unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(&cli).unwrap(),
            std::fs::read_to_string(&svc).unwrap(),
            "{prev:?}"
        );
    }
}
