//! Planning the workers of a registry generation: for each enabled model, where it is headed
//! and whether it can be spawned at all. Pure decisions over the config, the provisioning plan
//! and what the runtimes offer; no threads are started here (`Spawner::spawn_model`
//! turns a [`ModelPlan`] into a worker).

use super::{
    LoadedRuntimes, RELOAD_LOCK_WAIT, load_request, lock_runtimes_within, try_lock_runtimes,
    validate_names,
};
use crate::backend::spec::Device;
use crate::backend::{DeviceSpec, LoadRequest, Runtimes};
use crate::config::{Config, ModelConfig};
use crate::model::classes::resolve_class_names;
use crate::resources::catalog::ResourceKind;
use crate::resources::provision::{Block, Provision, Wait};
use crate::worker::LiveSettings;
use anyhow::{Result, bail};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use tracing::info;

/// What the planner asks the runtimes. [`Runtimes`] answers it directly; `LockedRuntimes`
/// answers through the generation's mutex (reloads); tests use a fake.
pub trait PlanRuntimes {
    /// The first runnable load candidate of `spec` for `model` and its option label; None when
    /// nothing can run, or when the runtimes are busy compiling and the answer is not worth
    /// waiting for.
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)>;

    /// As [`Self::first_runnable`], but may wait a little for busy runtimes (a reload waits at
    /// most [`RELOAD_LOCK_WAIT`]; None when they stay busy).
    fn first_runnable_wait(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        self.first_runnable(spec, model)
    }

    /// Whether anything `spec` can fall back to runs `model` now. Yes while the runtimes are busy: one
    /// of them compiles, and the load finds out. Never waits.
    fn runs_now(&self, spec: &DeviceSpec, model: &Path) -> bool {
        self.first_runnable(spec, model).is_some()
    }

    /// OpenVINO is loaded. Never waits.
    fn openvino_loaded(&self) -> bool;
}

impl PlanRuntimes for Runtimes {
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        Runtimes::first_runnable(self, spec, model)
    }

    fn openvino_loaded(&self) -> bool {
        self.openvino().is_some()
    }
}

/// The generation's shared runtimes, for planning a reload while other models may compile:
/// the label query only tries the lock, the interim-device query waits for it at most
/// [`RELOAD_LOCK_WAIT`] (PL-11: a reload runs on the config-save path and must not wait for a
/// whole compile; when the lock stays busy the model waits for its downloads instead of
/// loading on an interim device).
pub(super) struct LockedRuntimes<'a>(pub &'a Mutex<Runtimes>, pub LoadedRuntimes);

impl PlanRuntimes for LockedRuntimes<'_> {
    fn first_runnable(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        try_lock_runtimes(self.0)?.first_runnable(spec, model)
    }

    fn first_runnable_wait(&self, spec: &DeviceSpec, model: &Path) -> Option<(Device, String)> {
        lock_runtimes_within(self.0, RELOAD_LOCK_WAIT)?.first_runnable(spec, model)
    }

    fn runs_now(&self, spec: &DeviceSpec, model: &Path) -> bool {
        try_lock_runtimes(self.0).is_none_or(|rt| rt.first_runnable(spec, model).is_some())
    }

    fn openvino_loaded(&self) -> bool {
        self.1.openvino
    }
}

/// Whether a planned model can be spawned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanOutcome {
    /// Spawn a worker (it may still wait for downloads: see [`ModelPlan::wait`]).
    Spawn,
    /// No worker can be set up: the message becomes the model's `Failed` state (missing file,
    /// pending export, bad classes, downloads that must be fetched by hand).
    Failed(String),
}

/// Everything `Spawner::spawn_model` needs to start the worker of one model.
#[derive(Debug)]
pub struct ModelPlan {
    pub name: String,
    /// Absolute model path.
    pub path: PathBuf,
    /// Where to run (for a failed plan: the best guess, unused).
    pub device: DeviceSpec,
    pub load: LoadRequest,
    /// Empty while `wait` is set (read from disk once the files are there).
    pub classes: Vec<String>,
    pub live: LiveSettings,
    pub lazy: bool,
    /// Downloads the worker waits for before loading; None when the model can load now.
    pub wait: Option<Wait>,
    /// The config entry with its paths resolved.
    pub model: ModelConfig,
    /// Where the model is headed (its first runnable load candidate) and that option's label.
    pub planned: Option<(Device, String)>,
    pub outcome: PlanOutcome,
}

/// Plans for every enabled model of `config`, in config order. Errors for duplicate names.
pub fn plan_models<R: PlanRuntimes + ?Sized>(
    config: &Config,
    runtimes: &R,
    provision: Option<&Provision>,
    best_cpu: DeviceSpec,
) -> Result<Vec<ModelPlan>> {
    validate_names(config)?;
    Ok(config
        .enabled_models()
        .map(|m| plan_model(config, m, runtimes, provision, best_cpu))
        .collect())
}

/// The plan of one model (`m` is an entry of `config`).
pub fn plan_model<R: PlanRuntimes + ?Sized>(
    config: &Config,
    m: &ModelConfig,
    runtimes: &R,
    provision: Option<&Provision>,
    best_cpu: DeviceSpec,
) -> ModelPlan {
    let name = m.effective_name();
    let path = config.data_path(&m.path);
    let load = load_request(config, m, path.clone());
    let model = ModelConfig {
        path: path.clone(),
        classes: m.classes.as_deref().map(|c| config.data_path(c)),
        ..m.clone()
    };

    let spec = if config.force_cpu {
        Some(best_cpu)
    } else {
        config.device_spec_for(m).ok()
    };
    // Where it is headed, shown as "<label> (loading)".
    let planned = spec.and_then(|device| runtimes.first_runnable(&device, &path));

    let mut plan = ModelPlan {
        name: name.clone(),
        path: path.clone(),
        device: best_cpu,
        load,
        classes: Vec::new(),
        live: LiveSettings::for_model(config, m),
        lazy: m.lazy,
        wait: None,
        model,
        planned,
        outcome: PlanOutcome::Spawn,
    };

    // Downloads this model waits for (phase 7.3).
    let provision =
        provision.filter(|p| !runs_without_ours(p.blocks(&name), spec, &path, runtimes));
    if let Some(p) = provision
        && let Some(msg) = p.manual_failure(&name)
    {
        plan.outcome = PlanOutcome::Failed(msg);
        return plan;
    }
    let mut wait = provision.and_then(|p| p.wait_for(&name));
    if let Some(w) = &wait {
        let only_runtimes = w.blocks().iter().all(|b| b.is_runtime());
        if only_runtimes && path.is_file() {
            let device = config.device_spec_for(m).unwrap_or(best_cpu);
            if let Some((interim, _)) = runtimes.first_runnable_wait(&device, &path) {
                let ids: Vec<&str> = w.blocks().iter().map(|b| b.resource.id).collect();
                info!(
                    model = %name,
                    "loading on {} while {} downloads; switching after it is installed",
                    interim,
                    ids.join(", ")
                );
                wait = None;
            }
        }
    }

    let setup = (|| -> Result<(DeviceSpec, Vec<String>)> {
        // `force_cpu`: the best CPU option (OpenVINO, else ONNX Runtime).
        let device = if config.force_cpu {
            best_cpu
        } else {
            config.device_spec_for(m)?
        };
        if wait.is_some() {
            // Class names are read after the files arrive (in the worker).
            return Ok((device, Vec::new()));
        }
        // An exported model's file is made by a user-started export, never downloaded;
        // a file from another version (the old RF-DETR large download) is not used.
        if let Some(r) = crate::resources::export::pending_export(&path) {
            bail!(
                "{}",
                crate::resources::export::needs_export_message(r, &m.path, path.is_file())
            );
        }
        if !path.is_file() {
            bail!(
                "model file not found: {}; it was not downloaded yet or `path` points to the \
                 wrong place; download it with `download-models` (or the Resources page) or fix \
                 `path` for this model",
                path.display()
            );
        }
        let classes_path = m.classes.as_deref().map(|c| config.data_path(c));
        let classes = resolve_class_names(&path, classes_path.as_deref()).map_err(|e| {
            anyhow::anyhow!(
                "{e:#}; the classes file is missing or not a YOLO-style `names:` list or map; \
                 fix the file or the `classes` path of this model (or remove it to use \
                 <model>.yaml or COCO-80)"
            )
        })?;
        Ok((device, classes))
    })();
    match setup {
        Ok((device, classes)) => {
            plan.device = device;
            plan.classes = classes;
            plan.wait = wait;
        }
        Err(e) => plan.outcome = PlanOutcome::Failed(format!("{e:#}")),
    }
    plan
}

/// Whether a model that waits for `blocks` runs without them: all it lacks is the OpenVINO this server
/// downloads, another one is loaded (the system's, or one from a folder that the config no longer
/// names), and something runs it now. (An ONNX Runtime that is loaded never counts as missing.)
fn runs_without_ours<R: PlanRuntimes + ?Sized>(
    blocks: &[Block],
    spec: Option<DeviceSpec>,
    path: &Path,
    runtimes: &R,
) -> bool {
    runtimes.openvino_loaded()
        && blocks
            .iter()
            .all(|b| b.resource.kind == ResourceKind::OpenVinoRuntime)
        && path.is_file()
        && spec.is_some_and(|spec| runtimes.runs_now(&spec, path))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::select::{
        EpStatus, OpenVinoProbe, OrtProbe, OvDevice, RuntimeProbe, select,
    };
    use crate::backend::spec::Target;
    use crate::backend::{GpuAdapter, GpuVendor, HardwareInfo, Selection, plan_for};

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
        let plans =
            plan_models(&config, &Fake::cpu_only(), None, DeviceSpec::OPENVINO_CPU).unwrap();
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
        use crate::resources::manager::{Manager, ManagerOptions};
        let dir = temp_dir();
        let file = dir.join("m.onnx");
        if present {
            std::fs::write(&file, b"x").unwrap();
        }
        let config = config_with(vec![entry(file)]);
        let manager =
            std::sync::Arc::new(Manager::start(ManagerOptions::new(dir.join("downloads"))));
        let provision = Provision::with_blocks(&config, manager, "m", blocks(kinds));
        assert!(provision.wait_for("m").is_some());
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
        let plan = plan_waiting(&Fake::cpu_only(), true, &[true, false]);
        assert_eq!(plan.outcome, PlanOutcome::Spawn);
        assert_eq!(plan.wait.as_ref().unwrap().blocks().len(), 2);
        assert!(plan.classes.is_empty());
    }

    /// Only a runtime downloads but the file is not there: nothing to load in the meantime.
    #[test]
    fn a_runtime_wait_without_the_file_keeps_the_wait() {
        let plan = plan_waiting(&Fake::cpu_only(), false, &[true]);
        assert_eq!(plan.outcome, PlanOutcome::Spawn);
        assert!(plan.wait.is_some());
        assert!(plan.classes.is_empty());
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
        assert!(provision.manual_failure("m").is_some());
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
}
