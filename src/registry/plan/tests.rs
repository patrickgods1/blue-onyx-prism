//! Tests of worker planning ([`super`]): which models are spawned, which wait for a file or a
//! runtime, and which fail.

use super::*;
use crate::backend::select::{EpStatus, OpenVinoProbe, OrtProbe, OvDevice, RuntimeProbe, select};
use crate::backend::spec::Target;
use crate::backend::{GpuAdapter, GpuVendor, HardwareInfo, Selection, plan_for};
use std::sync::Arc;

/// A machine with the runtimes a test names, planned the way [`Runtimes`] does it.
struct Fake {
    ov_loaded: bool,
    sel: Selection,
    ov_devices: Vec<String>,
}

impl Fake {
    /// `openvino`: the devices of the one that is loaded; `ort`: the targets ONNX Runtime runs on.
    fn new(openvino: Option<&[&str]>, ort: &[Target]) -> Self {
        let devices = openvino.unwrap_or_default();
        let probe = RuntimeProbe {
            openvino: OpenVinoProbe {
                error: openvino.is_none().then(|| "not installed".into()),
                devices: devices.iter().map(|d| OvDevice::named(d)).collect(),
            },
            ort: if ort.is_empty() {
                OrtProbe::not_in_build()
            } else {
                let eps = ort.iter().map(|t| EpStatus::usable(*t)).collect();
                OrtProbe::installed("gpu", eps)
            },
        };
        let gpu = GpuAdapter {
            vendor: GpuVendor::Nvidia,
            name: "NVIDIA GeForce RTX 3060".into(),
            vram_mb: 12288,
            index: 0,
            discrete: true,
            cuda: None,
        };
        let hw = HardwareInfo::new("linux", "x86_64", vec![gpu]);
        Self {
            ov_loaded: openvino.is_some(),
            sel: select(&hw, &probe, true),
            ov_devices: devices.iter().map(|d| d.to_string()).collect(),
        }
    }

    fn cpu_only() -> Self {
        Self::new(Some(&["CPU"]), &[])
    }

    fn ort_only() -> Self {
        Self::new(None, &[Target::Cpu])
    }
}

impl PlanRuntimes for Fake {
    fn first_runnable(&self, spec: &DeviceSpec, _model: &Path) -> Option<(Device, String)> {
        plan_for(spec, &self.sel, &self.ov_devices)
            .into_iter()
            .find_map(|c| {
                self.sel
                    .option(&c.device)
                    .filter(|o| o.runnable)
                    .map(|o| (c.device, o.label.clone()))
            })
    }

    fn openvino_loaded(&self) -> bool {
        self.ov_loaded
    }
}

fn temp_dir() -> crate::test_dirs::TempDir {
    crate::test_dirs::TempDir::new("plan")
}

fn config_with(models: Vec<ModelConfig>) -> Config {
    Config {
        models,
        ..Default::default()
    }
}

fn entry(path: PathBuf) -> ModelConfig {
    ModelConfig {
        path,
        ..Default::default()
    }
}

fn plan_one(config: &Config) -> ModelPlan {
    let best = DeviceSpec::OPENVINO_CPU;
    let mut plans = plan_models(config, &Fake::cpu_only(), None, best).unwrap();
    assert_eq!(plans.len(), 1);
    plans.remove(0)
}

#[test]
fn present_model_is_spawned_with_its_device_and_classes() {
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let plan = plan_one(&config_with(vec![entry(file.clone())]));
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert_eq!(plan.name, "m");
    assert_eq!(plan.path, file);
    assert_eq!(plan.device, DeviceSpec::Auto);
    assert_eq!(plan.classes, crate::model::classes::coco80());
    assert!(plan.wait.is_none());
    let (device, label) = plan.planned.unwrap();
    assert_eq!(device.to_string(), "openvino:cpu");
    assert!(label.contains("OpenVINO"), "{label}");
}

#[test]
fn force_cpu_uses_the_best_cpu_device() {
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let mut config = config_with(vec![entry(file)]);
    config.force_cpu = true;
    let plan = plan_one(&config);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert_eq!(plan.device, DeviceSpec::OPENVINO_CPU);
}

#[test]
fn missing_file_fails_with_the_path() {
    let dir = temp_dir();
    let file = dir.join("absent.onnx");
    let plan = plan_one(&config_with(vec![entry(file.clone())]));
    let PlanOutcome::Failed(msg) = &plan.outcome else {
        panic!("expected Failed");
    };
    assert!(msg.contains("model file not found"), "{msg}");
    assert!(msg.contains("absent.onnx"), "{msg}");
    assert!(plan.classes.is_empty());
}

#[test]
fn exportable_model_without_a_file_needs_an_export() {
    let dir = temp_dir();
    let file = dir.join("yolo26s.onnx");
    let plan = plan_one(&config_with(vec![entry(file)]));
    let PlanOutcome::Failed(msg) = &plan.outcome else {
        panic!("expected Failed");
    };
    assert!(!msg.contains("model file not found"), "{msg}");
}

/// The rules of a classes file chosen on a page are not the loader's: a config file naming a
/// `.txt`, a `.json` or a file in a protected folder keeps its classes.
#[test]
fn class_file_of_any_name_in_a_config_file_loads() {
    let dir = temp_dir();
    std::fs::create_dir_all(dir.join("tools")).unwrap();
    std::fs::write(dir.join("m.onnx"), b"x").unwrap();
    std::fs::write(dir.join("names.txt"), "- person\n- car\n").unwrap();
    std::fs::write(dir.join("names.json"), r#"{"names": ["person", "car"]}"#).unwrap();
    std::fs::write(dir.join("tools/c.yaml"), "names: [person, car]\n").unwrap();
    for classes in ["names.txt", "names.json", "tools/c.yaml"] {
        let file = dir.join("config.json");
        let json = serde_json::json!({
            "download_dir": dir.to_path_buf(),
            "models": [{ "path": "m.onnx", "classes": classes }],
        });
        std::fs::write(&file, json.to_string()).unwrap();
        let config = Config::load(&file).unwrap();
        let plan = plan_one(&config);
        assert_eq!(plan.outcome, PlanOutcome::Spawn, "{classes}");
        assert_eq!(plan.classes, ["person", "car"], "{classes}");
    }
}

#[test]
fn unreadable_classes_fail() {
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let mut m = entry(file);
    m.classes = Some(dir.join("missing.yaml"));
    let plan = plan_one(&config_with(vec![m]));
    let PlanOutcome::Failed(msg) = &plan.outcome else {
        panic!("expected Failed");
    };
    assert!(msg.contains("loading class names"), "{msg}");
}

#[test]
fn invalid_device_spec_fails() {
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let mut m = entry(file);
    m.device = Some("bogus:thing".into());
    let plan = plan_one(&config_with(vec![m]));
    let PlanOutcome::Failed(msg) = &plan.outcome else {
        panic!("expected Failed");
    };
    assert!(msg.contains("device"), "{msg}");
    assert!(plan.planned.is_none());
}

#[test]
fn disabled_models_are_not_planned_and_duplicates_are_rejected() {
    let dir = temp_dir();
    let a = dir.join("a.onnx");
    let b = dir.join("b.onnx");
    std::fs::write(&a, b"x").unwrap();
    let mut off = entry(b);
    off.enabled = false;
    let config = config_with(vec![entry(a), off]);
    let plans = plan_models(&config, &Fake::cpu_only(), None, DeviceSpec::OPENVINO_CPU).unwrap();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].name, "a");

    let dup = config_with(vec![entry(dir.join("a.onnx")), entry(dir.join("a.onnx"))]);
    assert!(plan_models(&dup, &Fake::cpu_only(), None, DeviceSpec::OPENVINO_CPU).is_err());
}

/// A runtime and a model file of the catalog, as blocks of a waiting model.
fn blocks(kinds: &[bool]) -> Vec<crate::resources::provision::Block> {
    use crate::resources::catalog;
    kinds
        .iter()
        .map(|&runtime| {
            let resource = catalog::all()
                .find(|r| {
                    if runtime {
                        !r.kind.is_plain_files()
                    } else {
                        r.kind.is_model()
                    }
                })
                .unwrap();
            crate::resources::provision::Block {
                key: resource.id.to_string(),
                resource,
            }
        })
        .collect()
}

/// [`Fake`] whose runtimes stay busy past the reload's wait (`LockedRuntimes` timing out).
struct Busy(Fake);

impl PlanRuntimes for Busy {
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        self.0.first_runnable(spec, model)
    }

    fn first_runnable_wait(&self, _: &DeviceSpec, _: &Path) -> Option<(Device, String)> {
        None
    }

    fn runs_now(&self, _: &DeviceSpec, _: &Path) -> bool {
        true
    }

    fn openvino_loaded(&self) -> bool {
        self.0.openvino_loaded()
    }
}

/// QA-151: the plan of model `m` (file `file`, written when `present`) waiting for
/// `kinds` (true: a runtime, false: a model file) on a manager that never runs them.
fn plan_waiting<R: PlanRuntimes>(runtimes: &R, present: bool, kinds: &[bool]) -> ModelPlan {
    plan_blocked(runtimes, present, kinds, |p| {
        assert!(p.wait_for("m", false).is_some());
        p
    })
}

/// The same with the provision as `edit` leaves it.
fn plan_blocked<R: PlanRuntimes>(
    runtimes: &R,
    present: bool,
    kinds: &[bool],
    edit: impl FnOnce(Provision) -> Provision,
) -> ModelPlan {
    use crate::resources::manager::{Manager, ManagerOptions};
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    if present {
        std::fs::write(&file, b"x").unwrap();
    }
    let config = config_with(vec![entry(file)]);
    let manager = std::sync::Arc::new(Manager::start(ManagerOptions::new(dir.join("downloads"))));
    let provision = edit(Provision::with_blocks(&config, manager, "m", blocks(kinds)));
    let mut plans = plan_models(
        &config,
        runtimes,
        Some(&provision),
        DeviceSpec::OPENVINO_CPU,
    )
    .unwrap();
    plans.remove(0)
}

/// Only a runtime downloads and the file is here: it loads now on what runs already.
#[test]
fn a_model_waiting_only_for_a_runtime_loads_on_an_interim_device() {
    let plan = plan_waiting(&Fake::cpu_only(), true, &[true]);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert!(plan.wait.is_none());
    assert_eq!(plan.device, DeviceSpec::Auto);
    assert_eq!(plan.classes, crate::model::classes::coco80());
}

/// The model file itself downloads: it waits, its classes read later by the worker.
#[test]
fn a_model_waiting_for_its_file_keeps_the_wait() {
    // Not for our OpenVINO as well where another one is loaded.
    for (runtimes, waits_for) in [(Fake::ort_only(), 2), (Fake::cpu_only(), 1)] {
        let plan = plan_waiting(&runtimes, true, &[true, false]);
        assert_eq!(plan.outcome, PlanOutcome::Spawn);
        let wait = plan.wait.as_ref().unwrap();
        assert_eq!(wait.blocks().len(), waits_for);
        assert!(wait.blocks().iter().any(|b| !b.is_runtime()));
        assert!(plan.classes.is_empty());
    }
}

/// Only a runtime downloads but the file is not there: nothing to load in the meantime.
#[test]
fn a_runtime_wait_without_the_file_keeps_the_wait() {
    let plan = plan_waiting(&Fake::ort_only(), false, &[true]);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert!(plan.wait.is_some());
    assert!(plan.classes.is_empty());
}

/// A runtime that is no longer downloaded: the model serves on what there is. It fails with the reason
/// where nothing runs it, and where its file is missing.
#[test]
fn a_model_whose_runtime_was_given_up_serves_on_a_fallback() {
    let (ort, none) = (Fake::ort_only(), Fake::new(None, &[]));
    let cases: [(&Fake, bool, &[bool], bool); 4] = [
        (&ort, true, &[true], true),
        (&none, true, &[true], false),
        (&ort, false, &[true], false),
        (&ort, true, &[true, false], false),
    ];
    for (runtimes, present, kinds, serves) in cases {
        let plan = plan_blocked(runtimes, present, kinds, |p| p.given_up("deleted"));
        let what = format!("present {present}, {kinds:?}");
        if serves {
            assert_eq!(plan.outcome, PlanOutcome::Spawn, "{what}");
            assert!(plan.wait.is_none() && !plan.classes.is_empty(), "{what}");
            assert_eq!(plan.planned.unwrap().0.to_string(), "ort:cpu");
        } else {
            assert_eq!(
                plan.outcome,
                PlanOutcome::Failed("deleted".into()),
                "{what}"
            );
        }
    }
}

/// Where another OpenVINO is loaded, ours is not missed, also once it was given up: a model whose file
/// still downloads waits for that.
#[test]
fn a_model_waits_for_its_file_though_our_openvino_was_given_up() {
    let runtimes = Fake::cpu_only();
    let plan = plan_blocked(&runtimes, false, &[true, false], |p| p.given_up("deleted"));
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    let wait = plan.wait.unwrap();
    assert_eq!(wait.blocks().len(), 1);
    assert!(!wait.blocks()[0].is_runtime());
}

/// Runtimes busy compiling another model (no answer within the reload's wait): it waits.
#[test]
fn busy_runtimes_keep_the_wait() {
    let plan = plan_waiting(&Busy(Fake::ort_only()), true, &[true]);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert!(plan.wait.is_some());
    assert!(plan.classes.is_empty());
    // The label still comes from the plain query.
    assert!(plan.planned.is_some());
}

/// The plan of `m` on `device` with `auto_download` off, where the OpenVINO this server downloads
/// is not installed (`openvino_dir`: `named`), but all else is. Its file is there when `present`.
fn plan_by_hand<R: PlanRuntimes>(
    runtimes: &R,
    device: &str,
    present: bool,
    named: Option<&str>,
) -> ModelPlan {
    use crate::resources::catalog;
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let mut m = entry(file.clone());
    m.device = Some("openvino:cpu".into());
    let mut config = config_with(vec![m]);
    config.auto_download = false;
    config.download_dir = Some(dir.to_path_buf());
    config.openvino_dir = named.map(|n| dir.join(n));
    let provision = crate::resources::provision::Provisioner::new().prepare(&config, None);
    let waits_for: Vec<&str> = provision
        .blocks("m")
        .iter()
        .map(|b| b.resource.id)
        .collect();
    assert_eq!(waits_for, [catalog::OPENVINO_RUNTIME_ID]);
    assert!(provision.manual_failure("m", false).is_some());
    // What waits for OpenVINO on another device depends on the machine the test runs on.
    config.models[0].device = Some(device.into());
    if !present {
        std::fs::remove_file(&file).unwrap();
    }
    let best = DeviceSpec::OPENVINO_CPU;
    plan_models(&config, runtimes, Some(&provision), best)
        .unwrap()
        .remove(0)
}

/// An OpenVINO that is not ours is loaded, the system's or one from a folder the config no longer
/// names: the model runs on what there is for it, whatever `openvino_dir` says and though nobody
/// downloads ours.
#[test]
fn a_model_runs_where_another_openvino_is_loaded() {
    if !crate::test_dirs::in_own_process(
        "registry::plan::tests::a_model_runs_where_another_openvino_is_loaded",
    ) {
        return;
    }
    let cpu = Fake::cpu_only();
    let cuda = Fake::new(Some(&["CPU"]), &[Target::Cuda, Target::Cpu]);
    for named in [None, Some("gone")] {
        for (runtimes, device, runs_on) in [
            (&cpu, "openvino:cpu", "openvino:cpu"),
            (&cpu, "openvino:gpu", "openvino:cpu"),
            (&cpu, "auto", "openvino:cpu"),
            (&cuda, "auto", "ort:cuda:0"),
        ] {
            let plan = plan_by_hand(runtimes, device, true, named);
            assert_eq!(plan.outcome, PlanOutcome::Spawn, "{device}, {named:?}");
            assert!(plan.wait.is_none() && !plan.classes.is_empty());
            assert_eq!(plan.planned.unwrap().0.to_string(), runs_on, "{device}");
        }
    }
    // Another model compiles: nobody can say what runs, but something does.
    let plan = plan_by_hand(&Busy(cpu), "openvino:cpu", true, None);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
}

/// Not without OpenVINO, not when nothing runs at all, and not without its file: it says what is
/// missing.
#[test]
fn a_model_that_nothing_runs_says_what_is_missing() {
    if !crate::test_dirs::in_own_process(
        "registry::plan::tests::a_model_that_nothing_runs_says_what_is_missing",
    ) {
        return;
    }
    let ort = Fake::ort_only();
    for (runtimes, device, present) in [
        (&ort, "openvino:cpu", true),
        (&ort, "auto", true),
        (&Fake::new(Some(&[]), &[]), "openvino:cpu", true),
        (&Fake::cpu_only(), "openvino:cpu", false),
    ] {
        let plan = plan_by_hand(runtimes, device, present, None);
        let PlanOutcome::Failed(msg) = &plan.outcome else {
            panic!("{device} runs, file: {present}");
        };
        assert!(msg.contains("auto_download is off; missing: "), "{msg}");
    }
}

/// Nor does it wait for a download of ours, also while the runtimes are busy.
#[test]
fn a_model_does_not_wait_for_ours_where_another_openvino_is_loaded() {
    assert_eq!(
        blocks(&[true])[0].resource.kind,
        ResourceKind::OpenVinoRuntime
    );
    let plan = plan_waiting(&Busy(Fake::cpu_only()), true, &[true]);
    assert_eq!(plan.outcome, PlanOutcome::Spawn);
    assert!(plan.wait.is_none() && !plan.classes.is_empty());
}

/// A reload asks without waiting for a compile: busy runtimes run something.
#[test]
fn a_reload_never_waits_to_ask_what_runs() {
    let script = crate::backend::fake::FakeScript::new(1, (64, 64));
    let runtimes = Mutex::new(Runtimes::fake(script));
    let locked = LockedRuntimes(&runtimes, LoadedRuntimes::default());
    let runs = || locked.runs_now(&DeviceSpec::Auto, Path::new("m.onnx"));
    // The fake lists no device.
    assert!(!runs());
    let _compiles = runtimes.lock().unwrap();
    let asked = std::time::Instant::now();
    assert!(runs());
    assert!(asked.elapsed() < RELOAD_LOCK_WAIT);
}

#[test]
fn provision_without_needs_changes_nothing() {
    let dir = temp_dir();
    let file = dir.join("m.onnx");
    std::fs::write(&file, b"x").unwrap();
    let config = config_with(vec![entry(file)]);
    let provision = Provision::none(&config);
    let plans = plan_models(
        &config,
        &Fake::cpu_only(),
        Some(&provision),
        DeviceSpec::OPENVINO_CPU,
    )
    .unwrap();
    assert_eq!(plans[0].outcome, PlanOutcome::Spawn);
    assert!(plans[0].wait.is_none());
}

#[test]
fn bounded_lock_wait_gives_up_on_a_busy_lock() {
    let m = Arc::new(Mutex::new(1u32));
    assert_eq!(
        try_lock_within(&m, Duration::from_millis(10)).map(|g| *g),
        Some(1)
    );
    // Held for the whole wait (a compiling model): give up after about `wait`.
    let held = m.lock().unwrap();
    let t = Instant::now();
    assert!(try_lock_within(&m, Duration::from_millis(100)).is_none());
    let waited = t.elapsed();
    assert!(waited >= Duration::from_millis(100), "{waited:?}");
    assert!(waited < Duration::from_secs(2), "{waited:?}");
    drop(held);
    // Released during the wait: taken.
    let m2 = m.clone();
    let g = m.lock().unwrap();
    let h = std::thread::spawn(move || try_lock_within(&m2, Duration::from_secs(5)).map(|g| *g));
    std::thread::sleep(Duration::from_millis(50));
    drop(g);
    assert_eq!(h.join().unwrap(), Some(1));
    assert_eq!(RELOAD_LOCK_WAIT, Duration::from_secs(2));
}
