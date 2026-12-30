//! Tests of the startup provisioning ([`super`]): what is planned or waited for with named,
//! loaded and staged runtimes, and subscriptions.

use super::*;
use crate::backend::detect::{GpuAdapter, GpuVendor, HardwareInfo};
use crate::config::ModelConfig;
use crate::resources::actions;
use crate::resources::status::{self, ResourcesCtx};

/// After a *Restart server* with an `onnxruntime_dir` that holds no library (or none named any
/// more), the library this process loaded still serves: nothing is planned as missing.
#[test]
fn a_loaded_onnxruntime_is_not_missing_when_its_folder_left_the_config() {
    // Without this shell's `ORT_DYLIB_PATH`.
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_loaded_onnxruntime_is_not_missing_when_its_folder_left_the_config",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-held");
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"onnx").unwrap();
    for named in [Some(dir.join("mistyped")), None] {
        let config = Config {
            download_dir: Some(dir.to_path_buf()),
            onnxruntime_dir: named.clone(),
            auto_download: false,
            models: vec![ModelConfig {
                path: model.clone(),
                device: Some("ort:cpu".into()),
                ..Default::default()
            }],
            ..Default::default()
        };
        let ort_needs = |loaded| {
            let plan = Provisioner::new().prepare(&config, loaded).resolution;
            let ids = plan.needs.iter().chain(&plan.optional);
            ids.filter(|n| n.resource.flavor().is_some()).count()
        };
        assert_eq!(ort_needs(Some(Flavor::Cpu)), 0, "{named:?}");
        if cfg!(feature = "onnxruntime") {
            assert_eq!(ort_needs(None), 1, "{named:?}: needed without one");
        }
    }
}

/// A folder as `openvino_dir` / `onnxruntime_dir` may name it when it is of no use.
fn useless_folders(dir: &std::path::Path) -> [std::path::PathBuf; 4] {
    let (empty, other) = (dir.join("empty"), dir.join("other"));
    for d in [&empty, &other] {
        std::fs::create_dir_all(d).unwrap();
    }
    std::fs::write(other.join("readme.txt"), b"x").unwrap();
    // The last one is relative: looked for beside the program.
    [dir.join("missing"), empty, other, "no-such-folder".into()]
}

/// A model on `device`, its data root in `dir`; nothing is downloaded.
fn config_on(device: &str, dir: &std::path::Path) -> Config {
    let model = dir.join("m.onnx");
    std::fs::write(&model, b"onnx").unwrap();
    Config {
        download_dir: Some(dir.to_path_buf()),
        auto_download: false,
        models: vec![ModelConfig {
            path: model,
            device: Some(device.into()),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// A complete install of `res` at `version` in the data root `root`, with its library.
fn install(root: &std::path::Path, res: &Resource, version: &str) {
    let dir = root.join(res.dest);
    if let Some(f) = res.flavor() {
        crate::test_dirs::put_onnxruntime(&dir);
        std::fs::write(dir.join(crate::backend::libs::ORT_FLAVOR_FILE), f.as_str()).unwrap();
    } else {
        crate::test_dirs::put_openvino(&dir);
    }
    put_manifest(&dir, res, version, &[]);
}

fn put_manifest(dir: &std::path::Path, res: &Resource, version: &str, files: &[&str]) {
    std::fs::create_dir_all(dir).unwrap();
    let m = manager::Manifest {
        id: res.id.into(),
        version: version.into(),
        sha256: Vec::new(),
        files: files.iter().map(|f| f.to_string()).collect(),
    };
    let text = serde_json::to_vec(&m).unwrap();
    std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
}

/// The runtime of `config`'s model that its plan downloads.
fn planned(config: &Config) -> &'static Resource {
    let plan = Provisioner::new().prepare(config, None).resolution;
    let device = plan.models[0].device.unwrap();
    let of_it = |n: &&Need| match device.runtime {
        Runtime::OpenVino => n.resource.kind == ResourceKind::OpenVinoRuntime,
        Runtime::Ort => n.resource.flavor().is_some(),
    };
    plan.needs.iter().find(of_it).unwrap().resource
}

/// The plan of `config` downloads `res`, or offers it (a large update).
fn needs(config: &Config, res: &Resource) -> bool {
    let plan = Provisioner::new().prepare(config, None).resolution;
    let mut all = plan.needs.iter().chain(&plan.optional);
    all.any(|n| n.id() == res.id)
}

/// A named folder without the library counts as not named: the runtime is planned, then the
/// downloaded one is used, and a warning says so.
#[test]
fn a_named_folder_without_its_library_is_as_if_not_named() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_named_folder_without_its_library_is_as_if_not_named",
    ) {
        return;
    }
    for device in ["openvino:cpu", "ort:cpu"] {
        let openvino = device.starts_with("openvino");
        if !openvino && !cfg!(feature = "onnxruntime") {
            continue;
        }
        // Where the system has an OpenVINO, the warning names that one instead.
        if openvino && openvino_sys::library::find().is_some() {
            continue;
        }
        for i in 0..4 {
            let dir = crate::test_dirs::TempDir::new("provision-useless");
            let folder = useless_folders(&dir)[i].clone();
            let mut config = config_on(device, &dir);
            let key = if openvino {
                config.openvino_dir = Some(folder.clone());
                "openvino_dir"
            } else {
                config.onnxruntime_dir = Some(folder.clone());
                "onnxruntime_dir"
            };
            let warned = || {
                let w = Provisioner::new().prepare(&config, None).folder_warnings;
                assert_eq!(w, folder_warnings(&config));
                assert_eq!(w.len(), 1, "{w:?}");
                w.into_iter().next().unwrap()
            };
            let named = crate::resolve_path(&folder).display().to_string();
            let res = planned(&config);
            let root = dir.join(if openvino { "openvino" } else { "onnxruntime" });
            let w = warned();
            assert!(w.contains(key) && w.contains(&named), "{w}");
            assert!(w.contains("in the config file"), "{w}");
            assert_eq!(w.contains("It must name the"), !openvino, "{w}");
            assert!(w.contains("No other"), "nothing is downloaded: {w}");
            let auto = Config {
                auto_download: true,
                ..config.clone()
            };
            let w = folder_warnings(&auto).remove(0);
            let title = if openvino { "OpenVINO" } else { "ONNX Runtime" };
            let into = format!("downloads {title} into {}", root.display());
            assert!(w.contains(&into), "{w}");

            install(&dir, res, res.version);
            assert!(!needs(&config, res), "{}", folder.display());
            let used = if openvino {
                config.openvino_dir_effective().unwrap()
            } else {
                let library = config.ort_options().lookup().library.unwrap();
                library.parent().unwrap().to_path_buf()
            };
            assert_eq!(used, dir.join(res.dest));
            let w = warned();
            assert!(
                w.contains(&format!("{} is used instead", used.display())),
                "{w}"
            );

            // Ours, so it is updated.
            install(&dir, res, "0.1");
            assert!(needs(&config, res), "{device}: {}", folder.display());
        }
    }
}

/// The folder with the system's libraries holds the file itself, but it is no install folder.
#[test]
fn a_folder_with_only_the_library_is_not_said_to_lack_it() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_folder_with_only_the_library_is_not_said_to_lack_it",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-library-only");
    let file = crate::backend::libs::openvino_c_file_name();
    let mut config = config_on("openvino:cpu", &dir);
    for named in [dir.join("lib"), dir.join("openvino")] {
        std::fs::create_dir_all(&named).unwrap();
        std::fs::write(named.join(&file), b"").unwrap();
        config.openvino_dir = Some(named.clone());
        for auto_download in [false, true] {
            config.auto_download = auto_download;
            let w = folder_warnings(&config).remove(0);
            let what = format!(
                "openvino_dir names {}, but that is not an OpenVINO install folder, which \
                     contains the folder runtime with {file} below it. ",
                named.display()
            );
            assert!(w.starts_with(&what), "{w}");
            assert!(!w.contains("is not there"), "{w}");
        }
    }
}

/// The folder the download goes into anyway needs no correction.
#[test]
fn a_named_download_folder_is_only_waited_for() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_named_download_folder_is_only_waited_for",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-same");
    let mut config = config_on("openvino:cpu", &dir);
    config.openvino_dir = Some(dir.join("openvino"));
    config.onnxruntime_dir = Some(dir.join("onnxruntime"));
    for (auto_download, says) in [
        (true, " into that folder when a model needs it."),
        (false, ", download it (Config > Resources)"),
    ] {
        config.auto_download = auto_download;
        let w = folder_warnings(&config);
        assert_eq!(w.len(), if cfg!(feature = "onnxruntime") { 2 } else { 1 });
        for w in &w {
            // Where the system has an OpenVINO, that one is used.
            if w.starts_with("openvino_dir") && openvino_sys::library::find().is_some() {
                continue;
            }
            assert!(w.contains(says), "{w}");
            assert!(!w.contains("remove") && !w.contains("orrect"), "{w}");
        }
    }
    crate::test_dirs::put_openvino(&dir.join("openvino"));
    crate::test_dirs::put_onnxruntime(&dir.join("onnxruntime/cpu"));
    assert_eq!(folder_warnings(&config), Vec::<String>::new());
}

/// What this process holds goes on, whatever is found now; and who chose the other one is named.
#[test]
fn the_folder_warning_names_what_is_used() {
    let text = |held: Option<&str>, other: Option<&str>, by_env| {
        folder_warning(&UselessFolder {
            key: "onnxruntime_dir",
            title: "ONNX Runtime",
            wrong: "ONNX Runtime (libonnxruntime.so) is not there".into(),
            expected: "It must name the folder. ",
            named: "/named".into(),
            held: held.map(Into::into),
            other: other.map(Into::into),
            by_env,
            decided: None,
            target: "/data/onnxruntime".into(),
            auto_download: true,
        })
    };
    let restart = "/old/lib.so stays in use until the service or the program is restarted.";
    for other in [None, Some("/new")] {
        let w = text(Some("/old/lib.so"), other, false);
        assert!(w.contains(restart) && !w.contains("/new"), "{w}");
    }
    let w = text(Some("/new/lib.so"), Some("/new"), false);
    assert!(w.contains(". /new is used instead. "), "{w}");
    let w = text(None, Some("/new"), true);
    assert!(w.contains("because ORT_DYLIB_PATH names it"), "{w}");
    assert!(w.contains("(or the option --onnxruntime-dir)"), "{w}");
}

/// An OpenVINO of the system never counts as installed, with a useless `openvino_dir` as without the
/// key: it may not load, so ours stays planned and can be downloaded. The warning names what is
/// used until then.
#[test]
fn a_system_openvino_never_counts_as_installed() {
    const VAR: &str = "INTEL_OPENVINO_DIR";
    let system = crate::test_dirs::TempDir::new("provision-system");
    crate::test_dirs::put_openvino(&system);
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::a_system_openvino_never_counts_as_installed",
        &[(VAR, &system)],
    ) {
        return;
    }
    let system = std::env::var(VAR).unwrap();
    let dir = crate::test_dirs::TempDir::new("provision-no-own");
    let mut config = config_on("openvino:cpu", &dir);
    let res = planned(&config);
    for folder in useless_folders(&dir) {
        config.openvino_dir = Some(folder);
        for auto_download in [false, true] {
            config.auto_download = auto_download;
            // Only the plan: a `Provisioner` would start the download.
            let found = resolve::detect_installed(&config, &dir, None);
            let plan = resolve::needed(&config, crate::backend::detect::hardware(), &found);
            assert!(plan.needs.iter().any(|n| n.id() == res.id), "{plan:?}");
            let w = folder_warnings(&config).remove(0);
            assert!(w.contains(&system) && w.contains("is used instead"), "{w}");
        }
    }
    config.auto_download = false;
    install(&dir, res, "0.1");
    assert!(needs(&config, res), "ours, so it is updated");
    let w = folder_warnings(&config).remove(0);
    assert!(!w.contains(&system), "{w}");
}

/// `OPENVINO_INSTALL_DIR` wins over the key: a download would not be used, and correcting the key
/// alone changes nothing.
#[test]
fn a_variable_that_wins_over_the_key_is_named() {
    const VAR: &str = "OPENVINO_INSTALL_DIR";
    let outside = crate::test_dirs::TempDir::new("provision-variable");
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::a_variable_that_wins_over_the_key_is_named",
        &[(VAR, &outside)],
    ) {
        return;
    }
    let outside = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
    let dir = crate::test_dirs::TempDir::new("provision-loses");
    let mut config = config_on("openvino:cpu", &dir);
    config.auto_download = true;
    for named in [dir.join("gone"), dir.join("openvino")] {
        config.openvino_dir = Some(named);
        for holds in [false, true] {
            if holds {
                crate::test_dirs::put_openvino(&outside);
            }
            let w = folder_warnings(&config).remove(0);
            let set = format!("{VAR} is set to {}", outside.display());
            assert!(w.contains(&set) && w.contains("unset the variable"), "{w}");
            assert!(!w.contains("download"), "{w}");
        }
        std::fs::remove_dir_all(outside.join("runtime")).unwrap();
    }
}

/// The OpenVINO package of this machine.
fn openvino() -> &'static Resource {
    let here = catalog::Platform::current();
    catalog::openvino_runtime(here.os, here.arch).unwrap()
}

/// `OPENVINO_INSTALL_DIR` names an OpenVINO: ours would never be used, so it is not downloaded, and
/// an old one is not updated.
#[test]
fn an_openvino_that_the_variable_names_counts_as_installed() {
    let outside = crate::test_dirs::TempDir::new("provision-named");
    crate::test_dirs::put_openvino(&outside);
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::an_openvino_that_the_variable_names_counts_as_installed",
        &[("OPENVINO_INSTALL_DIR", &outside)],
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused");
    let config = config_on("openvino:cpu", &dir);
    let plan = Provisioner::new().prepare(&config, None);
    assert!(plan.installed.contains(openvino().id));
    assert!(!needs(&config, openvino()));
    assert_eq!(plan.folder_warnings, Vec::<String>::new());
    install(&dir, openvino(), "0.1");
    assert!(!needs(&config, openvino()));
}

/// It names a folder without OpenVINO: that is said, and ours, which would not be used either, is
/// neither downloaded nor waited for. It does not count as installed.
#[test]
fn a_variable_that_names_a_useless_folder_is_told_and_stops_the_download() {
    const VAR: &str = "OPENVINO_INSTALL_DIR";
    let outside = crate::test_dirs::TempDir::new("provision-named-empty");
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::a_variable_that_names_a_useless_folder_is_told_and_stops_the_download",
        &[(VAR, &outside)],
    ) {
        return;
    }
    let outside = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
    let dir = crate::test_dirs::TempDir::new("provision-not-used");
    let mut config = config_on("openvino:cpu", &dir);
    let system = openvino_sys::library::find();
    let plan = Provisioner::new().prepare(&config, None);
    assert!(!plan.installed.contains(openvino().id));
    // Beside an OpenVINO of the system ours stays planned: that one may not load.
    assert_eq!(needs(&config, openvino()), system.is_some());
    assert_eq!(plan.blocks("m").is_empty(), system.is_none());
    for auto_download in [false, true] {
        config.auto_download = auto_download;
        let w = folder_warnings(&config);
        assert_eq!(w.len(), 1, "{w:?}");
        let set = format!("{VAR} is set to {}, but", outside.display());
        assert!(w[0].contains(&set), "{w:?}");
        assert!(w[0].contains("Correct or unset the variable"), "{w:?}");
    }
    // Ours is there: `prepare_environment` says that the variable keeps it from use.
    install(&dir, openvino(), openvino().version);
    assert_eq!(folder_warnings(&config), Vec::<String>::new());
}

/// Whether to run the test `name`: only in a process of its own whose `OPENVINO_INSTALL_DIR` names an
/// empty folder, and not where the system has an OpenVINO, beside which ours stays planned.
fn alone_with_a_useless_variable(name: &str) -> bool {
    let empty = crate::test_dirs::TempDir::new("provision-useless");
    let name = format!("resources::provision::tests::{name}");
    crate::test_dirs::in_own_process_with(&name, &[("OPENVINO_INSTALL_DIR", &empty)])
        && openvino_sys::library::find().is_none()
}

/// What the pages know of a server with `config` that has loaded no runtime.
fn nothing_loaded(p: &Arc<Provisioner>, config: &Config) -> ResourcesCtx {
    ResourcesCtx {
        provisioner: p.clone(),
        provision: Arc::new(p.prepare(config, None)),
        openvino_loaded: false,
        ort_loaded: None,
    }
}

/// A change of device does not queue ours either, so no message says that it is downloaded and that
/// the model then switches to it.
#[test]
fn a_useless_variable_keeps_a_device_change_from_downloading() {
    if !alone_with_a_useless_variable("a_useless_variable_keeps_a_device_change_from_downloading") {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused-queue");
    let _held = lock(&dir);
    let p = Arc::new(patient());
    let _stop = Stopped(&p);
    let mut config = downloads_openvino(&dir);
    for auto_download in [true, false] {
        config.auto_download = auto_download;
        let queued = actions::queue_needs(&nothing_loaded(&p, &config), &config);
        assert_eq!(queued, Vec::<String>::new());
    }
}

/// Nor does the *Resources* row say that it is needed.
#[test]
fn a_useless_variable_leaves_openvino_only_available() {
    if !alone_with_a_useless_variable("a_useless_variable_leaves_openvino_only_available") {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused-row");
    let p = Arc::new(Provisioner::new());
    let config = config_on("openvino:cpu", &dir);
    let rows = status::rows(Some(&nothing_loaded(&p, &config)), &config);
    let row = rows.into_iter().find(|r| r.id == openvino().id).unwrap();
    assert_eq!(row.state, status::RowState::Available, "{row:?}");
    assert!(row.blocking.is_empty(), "{row:?}");
}

/// The Download button does what a person asks, and says why it changes nothing yet.
#[test]
fn a_download_that_a_useless_variable_keeps_from_use_says_so() {
    if !alone_with_a_useless_variable("a_download_that_a_useless_variable_keeps_from_use_says_so") {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused-press");
    let _held = lock(&dir);
    let p = Arc::new(patient());
    let _stop = Stopped(&p);
    let config = downloads_openvino(&dir);
    let ctx = nothing_loaded(&p, &config);
    let said = actions::download(&ctx, &config, openvino().id, false).unwrap();
    assert!(said.contains("OPENVINO_INSTALL_DIR"), "{said}");
    assert!(!said.contains("the server restarts"), "{said}");
}

/// Downloaded all the same, it starts no generation, which could not load it: neither when the
/// download ends nor at the next config change.
#[test]
fn a_useless_variable_keeps_a_downloaded_openvino_from_restarting() {
    if !alone_with_a_useless_variable(
        "a_useless_variable_keeps_a_downloaded_openvino_from_restarting",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused-restart");
    let config = config_on("openvino:cpu", &dir);
    let p = Provisioner::new();
    let started = p.prepare(&config, None);
    let ask = started.restart_for(openvino(), &["m".into()], Loaded::default(), |_| true);
    assert!(ask.is_err(), "the download ended");
    install(&dir, openvino(), openvino().version);
    let plan = p.prepare(&config, None);
    assert!(plan.installed.contains(openvino().id));
    assert_eq!(ask_for(&started, &plan, Loaded::default()), None);
}

/// Nor is a device offered as one that its download makes usable.
#[test]
fn a_useless_variable_leaves_openvino_devices_without_a_download() {
    use crate::backend::select::{OpenVinoProbe, OrtProbe, RuntimeProbe, select};
    if !alone_with_a_useless_variable(
        "a_useless_variable_leaves_openvino_devices_without_a_download",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-unused-offer");
    let config = config_on("auto", &dir);
    let hw = HardwareInfo::new("linux", "x86_64", vec![]);
    let installed = resolve::Installed::default();
    let on_openvino = |d: &Device| d.runtime == Runtime::OpenVino;
    let all = resolve::downloadable_options(&config, &hw, &installed, true);
    assert!(all.iter().any(|d| on_openvino(&d.device)), "{all:?}");
    let probe = RuntimeProbe {
        openvino: OpenVinoProbe::unavailable("missing"),
        ort: OrtProbe::not_in_build(),
    };
    let mut sel = select(&hw, &probe, true);
    resolve::annotate_selection(&mut sel, &config, &hw, &installed, true);
    let mut offered = sel.options.iter().filter(|o| o.download.is_some());
    assert!(!offered.any(|o| on_openvino(&o.spec)), "{:?}", sel.options);
}

/// It names the folder the download goes into: that one is downloaded, used and updated.
#[test]
fn a_variable_that_names_the_download_folder_changes_nothing() {
    const VAR: &str = "OPENVINO_INSTALL_DIR";
    let root = crate::test_dirs::TempDir::new("provision-named-ours");
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::a_variable_that_names_the_download_folder_changes_nothing",
        &[(VAR, &root.join("openvino"))],
    ) {
        return;
    }
    let ours = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
    let config = config_on("openvino:cpu", ours.parent().unwrap());
    assert!(needs(&config, openvino()));
    assert_eq!(folder_warnings(&config), Vec::<String>::new());
    install(ours.parent().unwrap(), openvino(), "0.1");
    assert!(needs(&config, openvino()), "ours, so it is updated");
}

/// The system's OpenVINO that this process loaded stays in use when ours is installed later.
#[test]
fn a_loaded_system_openvino_is_named_as_in_use() {
    let system = crate::test_dirs::TempDir::new("provision-system-held");
    crate::test_dirs::put_openvino(&system);
    if !crate::test_dirs::in_own_process_with(
        "resources::provision::tests::a_loaded_system_openvino_is_named_as_in_use",
        &[("INTEL_OPENVINO_DIR", &system)],
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-ours");
    crate::test_dirs::hold_a_library();
    crate::backend::libs::note_loaded();
    let system = openvino_sys::library::find().unwrap();
    let mut config = config_on("openvino:cpu", &dir);
    config.openvino_dir = Some(dir.join("gone"));
    crate::test_dirs::put_openvino(&dir.join("openvino"));
    let w = folder_warnings(&config).remove(0);
    let held = format!("{} stays in use", system.display());
    assert!(w.contains(&held), "{w}");
}

/// A user's own runtime is used as it is, whatever was downloaded: nothing is planned, nothing is
/// put into its folder and nothing is warned about.
#[test]
fn a_users_own_runtime_is_never_replaced() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_users_own_runtime_is_never_replaced",
    ) {
        return;
    }
    for device in ["openvino:cpu", "ort:cpu"] {
        let openvino = device.starts_with("openvino");
        if !openvino && !cfg!(feature = "onnxruntime") {
            continue;
        }
        let dir = crate::test_dirs::TempDir::new("provision-own");
        let mut config = config_on(device, &dir);
        let res = planned(&config);
        let ours = dir.join(res.dest);
        install(&dir, res, "0.1");
        let staged = manager::pending_dir(&ours).unwrap();
        put_manifest(&staged, res, res.version, &[]);
        let own = dir.join("own");
        if openvino {
            crate::test_dirs::put_openvino(&own);
            config.openvino_dir = Some(own.clone());
            assert_eq!(config.openvino_dir_effective(), Some(own.clone()));
        } else {
            crate::test_dirs::put_onnxruntime(&own);
            config.onnxruntime_dir = Some(own.clone());
        }
        assert!(!needs(&config, res), "{device}");
        assert_eq!(folder_warnings(&config), Vec::<String>::new());
        assert!(!own.join(manager::MANIFEST_FILE).exists());
        assert!(!staged.exists(), "it goes to the downloaded copy");
    }
}

/// Only a library that is really in the named folder keeps the plan on its flavor.
#[test]
fn the_best_onnxruntime_is_planned_when_the_named_folder_has_none() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::the_best_onnxruntime_is_planned_when_the_named_folder_has_none",
    ) {
        return;
    }
    let nvidia = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "NVIDIA GeForce RTX 3060".into(),
        vram_mb: 12288,
        index: 0,
        discrete: true,
        cuda: None,
    };
    let machines = [
        ("linux", "ort:cuda:0", Flavor::Cuda),
        ("windows", "ort:directml:0", Flavor::DirectMl),
    ];
    for (os, device, best) in machines {
        let hw = HardwareInfo::new(os, "x86_64", vec![nvidia.clone()]);
        let dir = crate::test_dirs::TempDir::new("provision-flavor");
        let mut config = config_on(device, &dir);
        config.allow_large_downloads = true;
        let plan = |config: &Config| {
            let mut found = resolve::detect_installed(config, &dir, None);
            found.ort_in_build = true;
            resolve::needed(config, &hw, &found)
        };
        for folder in useless_folders(&dir) {
            config.onnxruntime_dir = Some(folder);
            let r = plan(&config);
            assert!(!r.ort_pinned);
            assert!(
                r.needs.iter().any(|n| n.id() == best.resource_id()),
                "{r:?}"
            );
        }
        let own = dir.join("own");
        crate::test_dirs::put_onnxruntime(&own);
        config.onnxruntime_dir = Some(own);
        let r = plan(&config);
        assert!(r.ort_pinned);
        assert!(
            r.needs.iter().all(|n| n.resource.flavor().is_none()),
            "{r:?}"
        );
    }
}

/// A repair that waits beside what is left of the install goes in at the next start. Not while
/// the runtime is in use.
#[test]
fn a_staged_repair_is_put_in_place_at_the_next_start() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_staged_repair_is_put_in_place_at_the_next_start",
    ) {
        return;
    }
    for (device, in_use) in [
        ("openvino:cpu", false),
        ("ort:cpu", false),
        ("ort:cpu", true),
    ] {
        if device.starts_with("ort") && !cfg!(feature = "onnxruntime") {
            continue;
        }
        let dir = crate::test_dirs::TempDir::new("provision-repair");
        let config = config_on(device, &dir);
        let res = planned(&config);
        let target = dir.join(res.dest);
        put_manifest(&target, res, res.version, &[]);
        if in_use {
            manager::before_load(&target);
        }
        put_manifest(&target, res, res.version, &["lib"]);
        let staged = manager::pending_dir(&target).unwrap();
        put_manifest(&staged, res, res.version, &["lib"]);
        std::fs::write(staged.join("lib"), b"new").unwrap();
        assert_eq!(needs(&config, res), in_use, "{device}");
        assert_eq!(target.join("lib").is_file(), !in_use);
        assert_eq!(staged.exists(), in_use);
    }
}

/// The same for every runtime there is here, the CUDA libraries too, also when no model needs it
/// and when what it replaces is whole but older.
#[test]
fn what_waits_beside_any_runtime_goes_in_at_the_next_start() {
    for damaged in [true, false] {
        let dir = crate::test_dirs::TempDir::new("provision-waits");
        let config = config_on("openvino:cpu", &dir);
        let here = catalog::Platform::current();
        let all: Vec<&Resource> = catalog::for_platform(here.os, here.arch)
            .filter(|r| r.kind.is_runtime())
            .collect();
        for res in &all {
            let target = dir.join(res.dest);
            if damaged {
                put_manifest(&target, res, res.version, &["lib"]);
            } else {
                put_manifest(&target, res, "0.1", &[]);
            }
            let staged = manager::pending_dir(&target).unwrap();
            put_manifest(&staged, res, res.version, &["lib"]);
            std::fs::write(staged.join("lib"), b"new").unwrap();
        }
        Provisioner::new().prepare(&config, None);
        for res in all {
            let there = dir.join(res.dest).join("lib").is_file();
            assert!(there, "{} (damaged: {damaged})", res.id);
        }
    }
}

/// Generations that start and end while nothing is downloaded leave no listener behind.
#[test]
fn a_dropped_subscription_leaves_the_list() {
    let p = Provisioner::new();
    let kept = p.subscribe();
    for _ in 0..10 {
        drop(p.subscribe());
    }
    assert_eq!(p.subscribers().len(), 1);
    let ev = manager::Event::Installed {
        key: "k".into(),
        id: catalog::OPENVINO_RUNTIME_ID,
        target: "t".into(),
    };
    p.subscribers().emit(&ev);
    assert_eq!(kept.try_recv(), Ok(ev));
    drop(kept);
    assert_eq!(p.subscribers().len(), 0);
}

/// OpenVINO is not loaded, and `ort` is held (`Some(None)`: a library that does not work).
fn holding(ort: Option<Option<Flavor>>) -> Loaded {
    Loaded {
        openvino: false,
        ort: ort.flatten(),
        ort_held: ort.is_some(),
        cuda_libs: false,
    }
}

/// The plan of `m` on `device` on a Linux machine with an NVIDIA GPU where `ids` are installed.
fn plan_on(device: &str, ids: &[&str], loaded_ort: Option<Flavor>) -> Provision {
    plan_with(device, ids, loaded_ort, true)
}

/// [`plan_on`] with `allow_large_downloads` at `large`.
pub(crate) fn plan_with(
    device: &str,
    ids: &[&str],
    loaded_ort: Option<Flavor>,
    large: bool,
) -> Provision {
    let gpu = GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: "NVIDIA GeForce RTX 3060".into(),
        vram_mb: 12288,
        index: 0,
        discrete: true,
        cuda: None,
    };
    let hw = HardwareInfo::new("linux", "x86_64", vec![gpu]);
    let config = Config {
        allow_large_downloads: large,
        models: vec![ModelConfig {
            name: Some("M".into()),
            path: "m.onnx".into(),
            device: Some(device.into()),
            ..Default::default()
        }],
        ..Default::default()
    };
    let installed = resolve::Installed {
        active_ort: loaded_ort,
        ort_in_build: true,
        ..Default::default()
    }
    .with_resources(ids)
    .with_files(&["m.onnx"]);
    Provision {
        resolution: resolve::needed(&config, &hw, &installed),
        installed: installed.resources,
        ..Provision::none(&config)
    }
}

/// [`runtime_to_load`] where no download ended since the start.
fn ask_for(started: &Provision, plan: &Provision, loaded: Loaded) -> Option<&'static str> {
    runtime_to_load(started, plan, &BTreeSet::new(), loaded)
}

#[test]
fn a_config_change_asks_for_a_runtime_installed_since_the_start() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    const LIBS: &str = catalog::CUDA_LIBS_ID;
    let (cpu, cuda) = (Flavor::Cpu.resource_id(), Flavor::Cuda.resource_id());
    type Case<'a> = (
        &'a str,
        &'a [&'a str],
        &'a [&'a str],
        Option<Flavor>,
        Option<&'a str>,
    );
    // The device, what was installed at the start and what is now, the loaded flavor.
    let cases: &[Case] = &[
        ("openvino:cpu", &[cpu], &[cpu, OV], None, Some(OV)),
        ("openvino:cpu", &[cpu, OV], &[cpu, OV], None, None),
        (
            "openvino:cpu",
            &[cpu],
            &[cpu, OV],
            Some(Flavor::Cpu),
            Some(OV),
        ),
        // Not there yet: its download ends with an event.
        ("openvino:cpu", &[cpu], &[cpu], None, None),
        // Installed since, but the model does not run on it.
        ("openvino:cpu", &[OV], &[OV, cpu], None, None),
        ("ort:cpu", &[OV], &[OV, cpu], None, Some(cpu)),
        ("ort:cpu", &[OV, cpu], &[OV, cpu, LIBS], None, None),
        ("ort:cuda:0", &[OV], &[OV, cuda, LIBS], None, Some(cuda)),
        // The libraries do nothing before their flavor is there.
        ("ort:cuda:0", &[OV], &[OV, LIBS], None, None),
        (
            "ort:cuda:0",
            &[OV, cuda],
            &[OV, cuda, LIBS],
            None,
            Some(LIBS),
        ),
        (
            "ort:cuda:0",
            &[OV, cuda],
            &[OV, cuda, LIBS],
            Some(Flavor::Cuda),
            Some(LIBS),
        ),
        (
            "ort:cuda:0",
            &[OV, cuda, LIBS],
            &[OV, cuda, LIBS],
            None,
            None,
        ),
        // Another flavor is held: only a process restart loads this one, or uses its libraries.
        (
            "ort:cuda:0",
            &[OV, cpu],
            &[OV, cpu, cuda, LIBS],
            Some(Flavor::Cpu),
            None,
        ),
    ];
    for (device, before, now, loaded, want) in cases {
        let started = plan_on("openvino:cpu", before, None);
        let plan = plan_on(device, now, *loaded);
        let planned = plan.resolution.models[0].device.unwrap();
        assert_eq!(planned.to_string(), *device);
        let what = format!("{device}: {before:?} -> {now:?}, {loaded:?} loaded");
        let held = holding(loaded.map(Some));
        assert_eq!(ask_for(&started, &plan, held), *want, "{what}");
        // Loaded from the folder the config named when the process first used it.
        let all = Loaded {
            openvino: true,
            ..held
        };
        let want = want.filter(|id| *id != OV);
        assert_eq!(ask_for(&started, &plan, all), want, "{what}");
    }
    // Held, but it failed to initialise: no flavor counts as loaded, and no other loads.
    let started = plan_on("openvino:cpu", &[OV], None);
    let plan = plan_on("ort:cuda:0", &[OV, cuda, LIBS], None);
    assert_eq!(ask_for(&started, &plan, holding(Some(None))), None);
}

/// It was there at the start and was downloaded again since. Not one that this process has loaded
/// or can no longer load.
#[test]
fn a_config_change_asks_for_a_runtime_repaired_since_the_start() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    const LIBS: &str = catalog::CUDA_LIBS_ID;
    let cuda = Flavor::Cuda.resource_id();
    let all = [OV, cuda, LIBS];
    let started = plan_on("openvino:cpu", &all, None);
    let holds_cuda = holding(Some(Some(Flavor::Cuda)));
    let openvino = Loaded {
        openvino: true,
        ..Default::default()
    };
    let tried = Loaded {
        cuda_libs: true,
        ..holds_cuda
    };
    for (device, id, loaded, want) in [
        ("openvino:cpu", OV, Loaded::default(), Some(OV)),
        ("openvino:cpu", OV, openvino, None),
        ("openvino:cpu", cuda, Loaded::default(), None),
        ("ort:cuda:0", cuda, Loaded::default(), Some(cuda)),
        ("ort:cuda:0", cuda, holds_cuda, None),
        ("ort:cuda:0", LIBS, holds_cuda, Some(LIBS)),
        ("ort:cuda:0", LIBS, tried, None),
    ] {
        let plan = plan_on(device, &all, loaded.ort);
        let ask = runtime_to_load(&started, &plan, &[id].into(), loaded);
        assert_eq!(ask, want, "{id} for {device}, {loaded:?}");
    }
}

/// With `allow_large_downloads` off, a config change asks for what is there as the end of a
/// download does: only once the flavor and its libraries both are.
#[test]
fn a_config_change_asks_for_large_runtimes_fetched_by_hand_together() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    const LIBS: &str = catalog::CUDA_LIBS_ID;
    let cuda = Flavor::Cuda.resource_id();
    let started = plan_with("openvino:cpu", &[OV], None, false);
    let cases: [(&[&str], _, _); 4] = [
        (&[OV, cuda], None, None),
        (&[OV, LIBS], None, None),
        (&[OV, cuda, LIBS], None, Some(cuda)),
        (&[OV, cuda, LIBS], Some(Flavor::Cpu), None),
    ];
    for (now, held, want) in cases {
        let plan = plan_with("ort:cuda:0", now, held, false);
        let ask = ask_for(&started, &plan, holding(held.map(Some)));
        assert_eq!(ask, want, "{now:?}, {held:?} held");
    }
}

/// Without `allow_large_downloads` the CUDA downloads are only on offer, and the model is ready
/// on another device: fetched by hand, they are loaded once both are there.
#[test]
fn large_runtimes_fetched_by_hand_are_loaded_together() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    const LIBS: &str = catalog::CUDA_LIBS_ID;
    let cuda = Flavor::Cuda.resource_id();
    let plan = plan_with("ort:cuda:0", &[OV], None, false);
    let ids = |needs: &[Need]| needs.iter().map(Need::id).collect::<Vec<_>>();
    assert_eq!(ids(&plan.resolution.optional), [cuda, LIBS]);
    let resource = |plan: &Provision, id| {
        let mut listed = plan.resolution.optional.iter();
        listed.find(|n| n.id() == id).unwrap().resource
    };
    let restarts = |plan: &Provision, id, now: &[&str], ort| {
        plan.restart_for(resource(plan, id), &[], holding(ort), |id| {
            now.contains(&id)
        })
        .is_ok()
    };
    for (first, second) in [(cuda, LIBS), (LIBS, cuda)] {
        assert!(!restarts(&plan, first, &[OV, first], None));
        assert!(restarts(&plan, second, &[OV, cuda, LIBS], None));
        // Another flavor is held, or a library that did not work.
        for ort in [Some(Flavor::Cpu), None] {
            assert!(!restarts(&plan, second, &[OV, cuda, LIBS], Some(ort)));
        }
    }

    // The flavor was there before; this process may have loaded it for the CPU.
    let plan = plan_with("ort:cuda:0", &[OV, cuda], None, false);
    assert_eq!(ids(&plan.resolution.optional), [LIBS]);
    for ort in [None, Some(Some(Flavor::Cuda))] {
        assert!(restarts(&plan, LIBS, &[OV, cuda, LIBS], ort));
    }

    // An update keeps for the next process, also one the device cannot do without.
    let mut plan = plan_with("ort:cuda:0", &[OV], None, false);
    plan.resolution.optional[0].update_from = Some("1.0".into());
    assert!(!restarts(&plan, cuda, &[OV, cuda, LIBS], None));
    assert!(restarts(&plan, LIBS, &[OV, cuda, LIBS], None));
    plan.resolution.optional[0].unusable = Some("no kernels".into());
    assert!(!restarts(&plan, cuda, &[OV, cuda, LIBS], None));
    assert!(!restarts(&plan, LIBS, &[OV, cuda, LIBS], None));
}

/// A second flavor lands, or the libraries only that one uses, while the first one is held.
/// The plan of the first generation knows of none.
#[test]
fn a_second_flavor_needs_no_new_generation() {
    let plan = plan_on("ort:cuda:0", &[Flavor::Cpu.resource_id()], None);
    for id in [Flavor::Cuda.resource_id(), catalog::CUDA_LIBS_ID] {
        let need = plan.resolution.needs.iter().find(|n| n.id() == id);
        let ask = |ort| {
            let res = need.unwrap().resource;
            plan.restart_for(res, &["m".into()], holding(ort), |_| true)
        };
        for ort in [Some(Flavor::Cpu), None] {
            let why = ask(Some(ort)).unwrap_err();
            assert!(why.contains("restart the service"), "{id}: {why}");
        }
        assert_eq!(ask(None), Ok(()), "{id}");
        // The libraries go with the flavor that is held; a new copy of that one does not.
        let cuda = ask(Some(Some(Flavor::Cuda)));
        assert_eq!(cuda.is_ok(), id == catalog::CUDA_LIBS_ID, "{id}");
    }
}

/// All was installed when the plan was made, so it lists nothing; then one is downloaded again.
/// The model may be ready on another device, as one on `auto` is.
#[test]
fn a_runtime_no_plan_lists_is_loaded_for_a_model_planned_on_it() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    const LIBS: &str = catalog::CUDA_LIBS_ID;
    let cuda = Flavor::Cuda.resource_id();
    let all = [OV, cuda, Flavor::Cpu.resource_id(), LIBS];
    for (device, waits_for) in [("openvino:cpu", vec![OV]), ("ort:cuda:0", vec![cuda, LIBS])] {
        let plan = plan_on(device, &all, None);
        let r = &plan.resolution;
        assert!(r.needs.is_empty() && r.optional.is_empty());
        for id in all {
            let res = catalog::find(id, "linux", "x86_64").unwrap();
            let ask = |not_ready: &[String], loaded| {
                plan.restart_for(res, not_ready, loaded, |_| true).is_ok()
            };
            let none = Loaded::default();
            let waits = waits_for.contains(&id);
            assert_eq!(ask(&["m".into()], none), waits, "{id} for {device}");
            assert_eq!(ask(&[], none), waits, "{id} for {device}, ready");
            for held in [Flavor::Cpu, Flavor::Cuda] {
                let loaded = Loaded {
                    openvino: true,
                    cuda_libs: held == Flavor::Cuda,
                    ..holding(Some(Some(held)))
                };
                assert!(!ask(&["m".into()], loaded), "{id}: loaded, or held off");
            }
        }
    }
    // The libraries do nothing before their flavor, which is only on offer, is there.
    let plan = plan_with("ort:cuda:0", &[OV, LIBS], None, false);
    let libs = catalog::find(LIBS, "linux", "x86_64").unwrap();
    let ask = plan.restart_for(libs, &[], Loaded::default(), |id| id != cuda);
    assert!(ask.is_err(), "{ask:?}");
    // On `auto`, ready on ONNX Runtime CPU.
    let plan = plan_with("auto", &[OV, Flavor::Cpu.resource_id()], None, false);
    let res = catalog::find(OV, "linux", "x86_64").unwrap();
    let on_ort = holding(Some(Some(Flavor::Cpu)));
    assert_eq!(plan.restart_for(res, &[], on_ort, |_| true), Ok(()));
}

/// Our OpenVINO lands beside one that is loaded: no restart could load it, whatever the plan says of it.
#[test]
fn an_openvino_beside_a_loaded_one_needs_no_new_generation() {
    const OV: &str = catalog::OPENVINO_RUNTIME_ID;
    let blocked = plan_on("openvino:cpu", &[Flavor::Cpu.resource_id()], None);
    let need = blocked.resolution.needs.iter().find(|n| n.id() == OV);
    let need = need.unwrap().clone();
    let mut offered = plan_on("openvino:cpu", &[Flavor::Cpu.resource_id()], None);
    offered.resolution.needs.clear();
    offered.resolution.optional = vec![need.clone()];
    for (what, plan) in [("needed", blocked), ("offered", offered)] {
        let ask = |openvino| {
            let loaded = Loaded {
                openvino,
                ..Default::default()
            };
            plan.restart_for(need.resource, &["m".into()], loaded, |_| true)
        };
        assert_eq!(ask(false), Ok(()), "{what}");
        let why = ask(true).unwrap_err();
        assert!(why.contains("restart the service"), "{what}: {why}");
    }
}

/// Stops the download thread of a provisioner when dropped: the locks that keep it from downloading.
struct Stopped<'a>(&'a Provisioner);

impl Drop for Stopped<'_> {
    fn drop(&mut self) {
        self.0.stop_for_exit(std::time::Instant::now() + SOON);
    }
}

const SOON: Duration = Duration::from_secs(20);

/// Hold the download lock of `root`, so that nothing is downloaded there. A manager that just started
/// has it for a moment.
fn lock(root: &Path) -> manager::DownloadLock {
    let t = std::time::Instant::now();
    loop {
        if let Some(held) = manager::DownloadLock::try_acquire(root).unwrap() {
            return held;
        }
        assert!(t.elapsed() < SOON, "{} stays locked", root.display());
    }
}

/// `config_on` OpenVINO in `dir` with `auto_download`, where all it needs but OpenVINO is installed.
fn downloads_openvino(dir: &Path) -> Config {
    let mut config = config_on("openvino:cpu", dir);
    for need in Provisioner::new().prepare(&config, None).resolution.needs {
        if need.id() != openvino().id {
            install(dir, need.resource, need.resource.version);
        }
    }
    config.auto_download = true;
    config
}

/// A provisioner whose jobs wait for the download lock for as long as it takes.
fn patient() -> Provisioner {
    Provisioner::with_options(ProvisionOptions {
        backoff: Some(|_| Duration::from_millis(20)),
        max_attempts: Some(u32::MAX),
        ..Default::default()
    })
}

/// Wait until the job `key` of `m` is in a state that `is` accepts.
fn until(m: &Manager, key: &str, is: impl Fn(&State) -> bool) {
    let t = std::time::Instant::now();
    while !m.status(key).is_some_and(|s| is(&s.state)) {
        assert!(t.elapsed() < SOON, "{:?}", m.status(key));
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// `m` works in the data root `root`.
fn works_in(m: &Manager, root: &Path) -> bool {
    format!("{m:?}").contains(&format!("{root:?}"))
}

/// `download_dir` changed: the next generation moves the downloads to a manager in the new root (its
/// lock file, its archives), and nothing before it does. The old one is stopped, and who listens hears
/// of the new one.
#[test]
fn a_generation_with_a_new_data_root_moves_the_downloads() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-root-a"),
        crate::test_dirs::TempDir::new("provision-root-b"),
    );
    let (config_a, config_b) = (config_on("openvino:cpu", &a), config_on("openvino:cpu", &b));
    let p = patient();
    let _stop = Stopped(&p);
    let told = p.subscribe();
    p.start_generation(&config_a, None);
    assert!(p.manager().is_none(), "nothing was downloaded");
    // A page or a save that has read the new file already.
    let old = p.manager_for(&config_b);
    assert!(works_in(&old, &a), "{old:?}");
    p.prepare(&config_b, None);
    assert!(Arc::ptr_eq(&old, &p.manager_for(&config_b)));
    p.start_generation(&config_a, None);
    assert!(Arc::ptr_eq(&old, &p.manager().unwrap()));

    p.start_generation(&config_b, None);
    let new = p.manager().unwrap();
    assert!(works_in(&new, &b), "{new:?}");
    assert!(!old.is_alive() && new.is_alive());

    let res = openvino();
    install(&b, res, res.version);
    new.enqueue(Job::new(res, &b));
    let ev = told.recv_timeout(SOON).unwrap();
    assert!(
        matches!(&ev, manager::Event::Installed { target, .. } if target.starts_with(&*b)),
        "{ev:?}"
    );
}

/// The exporter lives for the whole run. It downloads with the manager of now: the one of a new data
/// root, and the one that took over from a dead one when the next export is asked for.
#[test]
fn an_export_downloads_with_the_present_manager() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-export-a"),
        crate::test_dirs::TempDir::new("provision-export-b"),
    );
    let (config_a, config_b) = (config_on("openvino:cpu", &a), config_on("openvino:cpu", &b));
    // In place, so nothing is fetched.
    let res = openvino();
    install(&b, res, res.version);
    let p = patient();
    let _stop = Stopped(&p);
    p.start_generation(&config_a, None);
    let exporter = p.exporter_for(&config_a);
    let fetch = || {
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let to = b.join(res.dest);
        exporter.fetcher().fetch(res, &to, &mut |_, _| (), &cancel)
    };

    p.start_generation(&config_b, None);
    fetch().unwrap();
    let new = p.manager().unwrap();
    assert!(works_in(&new, &b));
    assert!(new.statuses().iter().any(|s| s.id == res.id));

    new.shutdown();
    let again = p.exporter_for(&config_b);
    assert!(Arc::ptr_eq(&again, &exporter));
    fetch().unwrap();
}

/// A download that is queued or runs is finished where it was started; the generation after that
/// moves. Meanwhile, and afterwards, what is installed in the old root is none for the new one.
#[test]
fn a_running_download_keeps_its_manager() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-busy-a"),
        crate::test_dirs::TempDir::new("provision-busy-b"),
    );
    // Neither root downloads anything.
    let (held, _held) = (lock(&a), lock(&b));
    let p = patient();
    let _stop = Stopped(&p);
    let (config_a, config_b) = (config_on("openvino:cpu", &a), config_on("openvino:cpu", &b));
    let res = openvino();
    p.start_generation(&config_a, None);
    let old = p.manager_for(&config_a);
    let key = old.enqueue(Job::new(res, &a));
    let waits = |plan: &Provision| plan.wait_for(&config_model(plan), false).is_some();
    assert!(waits(&p.prepare(&config_a, None)));
    let plan = p.start_generation(&config_b, None);
    assert!(!waits(&plan), "it goes to the old root");
    assert!(Arc::ptr_eq(&old, &p.manager_for(&config_b)));
    assert!(old.is_alive());

    install(&a, res, res.version);
    drop(held);
    until(&old, &key, |s| *s == State::Installed);
    assert!(!waits(&p.prepare(&config_b, None)));
    p.start_generation(&config_b, None);
    assert!(works_in(&p.manager().unwrap(), &b) && !old.is_alive());
}

/// A download that only waits for its next try does not keep the old root, whose disk may be full. It is
/// cancelled, but not while a training, an import or an export waits for it.
#[test]
fn a_download_between_two_tries_is_cancelled_unless_a_job_waits_for_it() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-retry-a"),
        crate::test_dirs::TempDir::new("provision-retry-b"),
    );
    // No lock file can be made there, so every try fails at once.
    std::fs::create_dir(a.join(".downloads.lock")).unwrap();
    let p = Provisioner::with_options(ProvisionOptions {
        backoff: Some(|_| Duration::from_secs(3600)),
        ..Default::default()
    });
    let _stop = Stopped(&p);
    let (config_a, config_b) = (config_on("openvino:cpu", &a), config_on("openvino:cpu", &b));
    p.start_generation(&config_a, None);
    let old = p.manager_for(&config_a);
    let waiter = old.enqueue_waiting(Job::new(openvino(), &a));
    let key = waiter.key().to_string();
    until(&old, &key, |s| {
        matches!(
            s,
            State::Failed {
                retry_at: Some(_),
                ..
            }
        )
    });
    p.start_generation(&config_b, None);
    assert!(old.is_alive() && Arc::ptr_eq(&old, &p.manager().unwrap()));

    drop(waiter);
    p.start_generation(&config_b, None);
    assert!(works_in(&p.manager().unwrap(), &b) && !old.is_alive());
    // Nobody waits for a try that never comes.
    assert!(old.status(&key).unwrap().state.is_final());
}

/// Any call gets the downloads going again after their thread ended, in the same root. A run that was
/// stopped gets no new thread, also not for another root.
#[test]
fn a_dead_download_thread_is_replaced_until_the_stop() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-dead-a"),
        crate::test_dirs::TempDir::new("provision-dead-b"),
    );
    let config_b = config_on("openvino:cpu", &b);
    let p = Provisioner::new();
    p.start_generation(&config_on("openvino:cpu", &a), None);
    let old = p.manager_for(&config_b);
    old.shutdown();
    assert!(!old.is_alive());
    let new = p.manager_for(&config_b);
    assert!(new.is_alive() && works_in(&new, &a), "{new:?}");

    p.stop_for_exit(std::time::Instant::now() + SOON);
    p.start_generation(&config_b, None);
    let late = p.manager_for(&config_b);
    assert!(Arc::ptr_eq(&late, &new) && !late.is_alive());
}

/// Lost installs are counted once each, also when the thread that made them is gone, and a new manager
/// does not start the downloads again. Another root has a count of its own; a press on Download forgets
/// them all.
#[test]
fn lost_installs_are_counted_across_managers() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-lost-a"),
        crate::test_dirs::TempDir::new("provision-lost-b"),
    );
    let _b = lock(&b);
    let mut held = Some(lock(&a));
    let p = patient();
    let stop = Stopped(&p);
    let res = openvino();
    let job = Job::new(res, &a);
    let config = downloads_openvino(&a);
    let elsewhere = downloads_openvino(&b);
    let gives_up = |plan: &Provision| {
        let model = config_model(plan);
        let why = plan.manual_failure(&model, false);
        assert_eq!(why.is_some(), plan.wait_for(&model, false).is_none());
        why.is_some_and(|w| w.contains("antivirus"))
    };
    for n in 0..MAX_LOST_INSTALLS {
        // Prepared more than once, as by every save.
        for _ in 0..2 {
            assert!(!gives_up(&p.prepare(&config, None)), "after {n}");
        }
        install(&a, res, res.version);
        drop(held.take());
        let m = p.manager().unwrap();
        until(&m, &job.key(), |s| *s == State::Installed);
        // Its thread ends; the next plan finds out.
        if n > 0 {
            m.shutdown();
        }
        held = Some(lock(&a));
        std::fs::remove_dir_all(&job.target).unwrap();
    }
    assert!(gives_up(&p.prepare(&config, None)));
    p.manager_for(&config).shutdown();
    assert!(gives_up(&p.prepare(&config, None)));
    assert!(!gives_up(&p.start_generation(&elsewhere, None)));
    assert!(gives_up(&p.start_generation(&config, None)), "as before");

    // A person downloads it again.
    assert_eq!(p.lost.lock_recover().len(), 2);
    p.forget_lost(res.id);
    assert!(p.lost.lock_recover().is_empty());
    assert!(!gives_up(&p.start_generation(&config, None)));
    drop(stop);
    drop(held);
}

/// A model download that stops at a file that is not ours has failed; it is no lost install. The model
/// names the file at every start, however many there were, nothing tries again in between, and the old
/// data root is not kept for it.
#[test]
fn a_download_stopped_by_a_file_that_is_not_ours_is_no_lost_install() {
    let (a, b) = (
        crate::test_dirs::TempDir::new("provision-not-ours-a"),
        crate::test_dirs::TempDir::new("provision-not-ours-b"),
    );
    // Nothing answers there.
    let part = |file_name| catalog::Part {
        url: "http://127.0.0.1:9/",
        sha256: "00",
        size: 10_000,
        file_name,
        archive: None,
        layout: catalog::Layout::File,
    };
    let res: &'static Resource = Box::leak(Box::new(Resource {
        id: "model:pair",
        parts: Box::leak(Box::new([part("pair.onnx"), part("pair.yaml")])),
        provides: catalog::Provides::Model {
            name: "pair",
            family: crate::model::ModelFamilyKind::Yolo5,
        },
        ..*catalog::model("IPcam-general").unwrap()
    }));
    let mut config = downloads_openvino(&a);
    install(&a, openvino(), openvino().version);
    config.models[0].path = a.join("pair.onnx");
    config.auto_download = false;
    let p = Provisioner::with_options(ProvisionOptions {
        extra_models: vec![res],
        ..Default::default()
    });
    let _stop = Stopped(&p);
    let needs = p.start_generation(&config, None).resolution.needs;
    let ids: Vec<_> = needs.iter().map(Need::id).collect();
    assert_eq!(ids, [res.id], "nothing else may be downloaded");
    config.auto_download = true;

    // Installed in this run. Then somebody deletes the model and leaves a class file they changed.
    for part in res.parts {
        std::fs::write(a.join(part.file_name), b"ours").unwrap();
    }
    let manifest = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: Vec::new(),
    };
    let text = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(manager::manifest_path(res, &a), text).unwrap();
    let job = Job::into_dir(res, a.to_path_buf());
    let told = p.subscribe();
    let old = p.manager_for(&config);
    let key = old.enqueue(job.clone());
    let ev = told.recv_timeout(SOON).unwrap();
    assert!(matches!(&ev, manager::Event::Installed { .. }), "{ev:?}");
    std::fs::remove_file(a.join("pair.onnx")).unwrap();
    std::fs::write(a.join("pair.yaml"), b"names: [heron]").unwrap();

    for n in 0..=MAX_LOST_INSTALLS {
        let plan = p.start_generation(&config, None);
        let wait = plan.wait_for(&config_model(&plan), false).unwrap();
        let ev = told.recv_timeout(SOON).unwrap();
        assert!(
            matches!(&ev, manager::Event::Failed { retry_at: None, .. }),
            "{ev:?}"
        );
        let WaitStatus::Failed(why) = wait.poll() else {
            panic!("start {n}: {:?}", wait.poll());
        };
        assert!(why.contains("pair.yaml is not the catalog's file"), "{why}");
        assert!(told.try_recv().is_err(), "start {n}: once");
    }
    assert_eq!(p.count_lost(&job), 1, "only the install that was deleted");

    // Also not while a job still holds on to it.
    let _waiter = old.enqueue_waiting(job);
    until(&old, &key, State::is_final);
    config.auto_download = false;
    config.download_dir = Some(b.to_path_buf());
    p.start_generation(&config, None);
    assert!(works_in(&p.manager().unwrap(), &b) && !old.is_alive());
}

/// The only model of `plan`.
fn config_model(plan: &Provision) -> String {
    plan.resolution.models[0].model.clone()
}

/// A repair that waits for the next process is not lost: every plan finds it "installed" and still
/// needed.
#[test]
fn a_staged_repair_is_never_given_up() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_staged_repair_is_never_given_up",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-staged");
    let _held = lock(&dir);
    let p = patient();
    let _stop = Stopped(&p);
    let mut config = downloads_openvino(&dir);
    let res = openvino();
    let job = Job::new(res, &dir);
    put_manifest(&job.target, res, res.version, &[]);
    manager::before_load(&job.target);
    put_manifest(&job.target, res, res.version, &["lib"]);
    let staged = manager::pending_dir(&job.target).unwrap();
    put_manifest(&staged, res, res.version, &[]);
    for _ in 0..=MAX_LOST_INSTALLS {
        let plan = p.prepare(&config, None);
        assert!(plan.wait_for(&config_model(&plan), false).is_some());
        let m = p.manager().unwrap();
        until(&m, &job.key(), |s| *s == State::Installed);
    }
    // Fetched by hand it counts as well; its model says what to do.
    config.auto_download = false;
    let plan = p.prepare(&config, None);
    let wait = plan.wait_for(&config_model(&plan), false).unwrap();
    assert!(matches!(wait.poll(), WaitStatus::AwaitingRestart(_)));
}

/// With `auto_download` off, a runtime fetched by hand whose files are gone again is missing, not
/// waited for.
#[test]
fn a_runtime_fetched_by_hand_and_lost_is_missing() {
    let dir = crate::test_dirs::TempDir::new("provision-by-hand");
    let p = patient();
    let _stop = Stopped(&p);
    let config = config_on("openvino:cpu", &dir);
    let res = openvino();
    let job = Job::new(res, &dir);
    install(&dir, res, res.version);
    let m = p.manager_for(&config);
    let key = m.enqueue(job.clone());
    until(&m, &key, |s| *s == State::Installed);
    std::fs::remove_dir_all(&job.target).unwrap();
    let plan = p.prepare(&config, None);
    let model = config_model(&plan);
    assert!(plan.wait_for(&model, false).is_none());
    let why = plan.manual_failure(&model, false).unwrap();
    assert!(why.contains("auto_download is off"), "{why}");
}

/// A model lacks its file and our OpenVINO, `auto_download` is off, and another OpenVINO is loaded: the
/// file is all that is missing, and once a download of it was started, all that the model waits for.
#[test]
fn a_missing_file_is_all_a_model_waits_for_beside_another_openvino() {
    if !crate::test_dirs::in_own_process(
        "resources::provision::tests::a_missing_file_is_all_a_model_waits_for_beside_another_openvino",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("provision-only-the-file");
    let _held = lock(&dir);
    let p = patient();
    let _stop = Stopped(&p);
    let res = catalog::model("IPcam-general").unwrap();
    let mut config = config_on("openvino:cpu", &dir);
    config.models[0].path = dir.join("models").join(res.parts[0].file_name);
    let plan = p.prepare(&config, None);
    let model = config_model(&plan);
    let missing = |loaded| {
        let why = plan.manual_failure(&model, loaded).unwrap();
        [res, openvino()].map(|r| why.contains(&r.describe()))
    };
    assert_eq!(missing(false), [true, true]);
    assert_eq!(missing(true), [true, false]);
    assert!(plan.wait_for(&model, true).is_none(), "nobody downloads it");

    let mut file = plan.resolution.needs.clone();
    file.retain(|n| n.id() == res.id);
    for job in manager::jobs_for(&plan.resolution, &file, &dir) {
        p.manager_for(&config).enqueue(job);
    }
    let plan = p.prepare(&config, None);
    assert_eq!(plan.manual_failure(&model, true), None);
    let wait = plan.wait_for(&model, true).unwrap();
    let ids: Vec<_> = wait.blocks().iter().map(|b| b.resource.id).collect();
    assert_eq!(ids, [res.id]);
    // Without another one it needs both.
    assert!(plan.wait_for(&model, false).is_none());
}
