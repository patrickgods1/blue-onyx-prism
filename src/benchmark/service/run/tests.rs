//! Tests of the service's run ([`super`]): a model's own device, and the saves.

use super::super::tests::request;
use super::super::{BenchmarkService, RunState};
use super::*;
use crate::backend::spec;
use crate::benchmark::grade::{AccuracyMetric, Weights};
use std::collections::HashMap;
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

    let dir = std::env::temp_dir().join(format!("bop-own-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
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
        download_dir: Some(dir.clone()),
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
    let ctx = RunContext {
        config,
        results_path: dir.join("benchmark.json"),
        runtimes: Some(Arc::new(Mutex::new(rt))),
        loaded: HashMap::new(),
        resources: None,
        profile: None,
        metrics: None,
    };
    let svc = BenchmarkService::new();
    svc.start(ctx, request(&["m"])).unwrap();
    assert!(svc.wait_idle(Duration::from_secs(30)));
    let st = svc.status();
    assert_eq!(st.state, RunState::Done, "{st:?}");
    let devices: Vec<&str> = st.models[0]
        .devices
        .iter()
        .map(|d| d.device.as_str())
        .collect();
    assert_eq!(devices, ["ort:cuda:0"], "{st:?}");
    std::fs::remove_dir_all(&dir).ok();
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
                snapshot_written: false,
                snapshot: None,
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
/// [`super::super::super::save::commit`] and the file, write the same `benchmark.json` (QA-123).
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
    let grade = (AccuracyMetric::default(), Weights::default());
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
        let (cli, svc) = (dir.join("cli.json"), dir.join("svc.json"));
        if let Some(p) = &prev {
            p.save(&cli).unwrap();
            p.save(&svc).unwrap();
        }
        let models = || vec![model("a", &[]), model("c", &["s1", "s3"])];
        // The CLI: one merge of the whole run.
        let (loaded, _) = BenchmarkResults::load_for_merge(&cli).unwrap();
        let new = fixed(results("hw", models(), run_sets()));
        let c = super::super::super::save::commit(
            &cli,
            loaded,
            new,
            BenchmarkResults::merge,
            None,
            grade,
        )
        .unwrap();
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
            snapshot_written: false,
            snapshot: None,
        };
        let n = models().len();
        for (i, m) in models().into_iter().enumerate() {
            let (loaded, _) = BenchmarkResults::load_for_merge(&svc).unwrap();
            let new = fixed(results("hw", vec![m], run_sets()));
            super::super::super::save::commit(
                &svc,
                loaded,
                new,
                |p, n2| saver.merge(p, n2, i + 1 == n),
                None,
                grade,
            )
            .unwrap();
        }
        assert_eq!(
            std::fs::read_to_string(&cli).unwrap(),
            std::fs::read_to_string(&svc).unwrap(),
            "{prev:?}"
        );
    }
}
