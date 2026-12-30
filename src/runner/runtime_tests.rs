//! When a runtime that got installed starts a new generation, when it must not, and what a restart
//! goes back to when no runtime loads: real generations ([`Process::build_generation`]) and the
//! whole run loop ([`run_loop`]), on the fake runtime or on installs without a library.
//!
//! Nothing is downloaded. Where a test lets a download end, it holds the download lock, so the
//! queued job waits; it then puts the install in place by hand and lets go, and the download thread
//! finds the job done and reports it like any other. The other tests send that report themselves.

use super::*;
use crate::config::{LogLevel, ModelConfig};
use crate::registry::ModelRegistry;
use crate::resources::actions;
use crate::resources::catalog::{self, Flavor, Platform, Resource};
use crate::resources::manager::{self, DownloadLock, Event, Manifest, Subscription};
use crate::resources::provision::tests::plan_with;
use crate::resources::provision::{MAX_LOST_INSTALLS, Provision, ProvisionOptions};
use crate::startup::ModelState;
use crate::sync::LockExt;
use crate::test_dirs::TempDir;
use std::cell::RefCell;
use std::path::Path;

/// What a registry is started on.
enum Start {
    /// The fake runtime, which reports these runtimes as loaded.
    Fake(LoadedRuntimes),
    /// What is installed.
    Real,
}

/// Called each time a registry is started, with the run's shared parts, the generation's config and
/// what it does when no runtime loads.
type OnStart = Box<dyn Fn(&Process, &Config, NoRuntime) -> Start>;

/// None of the fake's runtimes counts as loaded, as when the installed libraries do not load.
const FAKE_START: Start = Start::Fake(LoadedRuntimes {
    openvino: false,
    ort: None,
});

/// OpenVINO loaded.
const WORKING: Start = Start::Fake(LoadedRuntimes {
    openvino: true,
    ort: None,
});

thread_local! {
    /// Set: it says what the generations built on this thread run on.
    static FAKE: RefCell<Option<OnStart>> = const { RefCell::new(None) };
}

/// The registry [`Process::start_registry`] uses instead of a real one when [`FAKE`] says so.
pub(super) fn fake_registry(
    process: &Process,
    config: &Config,
    workers: &CancellationToken,
    provision: &Provision,
    no_runtime: NoRuntime,
) -> Option<ModelRegistry> {
    FAKE.with_borrow(|on_start| {
        let Start::Fake(loaded) = on_start.as_ref()?(process, config, no_runtime) else {
            return None;
        };
        Some(ModelRegistry::fake_for_test(
            config,
            Some(provision),
            workers.clone(),
            loaded,
        ))
    })
}

const SOON: Duration = Duration::from_secs(20);

fn openvino() -> &'static Resource {
    let here = Platform::current();
    catalog::openvino_runtime(here.os, here.arch).unwrap()
}

/// Put `version` of `res` into `dir`, as an install that lists no files.
fn install_as(dir: &Path, res: &Resource, version: &str) {
    install_with(dir, res, version, &[]);
}

/// The same for an install that lists `files`; none is written.
fn install_with(dir: &Path, res: &Resource, version: &str, files: &[&str]) {
    std::fs::create_dir_all(dir).unwrap();
    let manifest = Manifest {
        id: res.id.into(),
        version: version.into(),
        sha256: Vec::new(),
        files: files.iter().map(|f| f.to_string()).collect(),
    };
    let text = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
}

/// Install `res` where the data root `root` has it.
fn install(root: &Path, res: &Resource) {
    install_as(&root.join(res.dest), res, res.version);
}

/// The config of model `m` on `openvino:cpu`, not switched on, with its data root in `dir`.
fn config_in(dir: &Path) -> Config {
    let path = dir.join("m.onnx");
    std::fs::write(&path, b"fake").unwrap();
    let mut config = Config {
        download_dir: Some(dir.to_path_buf()),
        models: vec![ModelConfig {
            name: Some("m".into()),
            path,
            device: Some("openvino:cpu".into()),
            enabled: false,
            ..Default::default()
        }],
        ..Default::default()
    };
    config.normalize();
    config
}

/// Install all that `m` can use but OpenVINO: its CPU fallback, for a build with ONNX Runtime.
fn install_the_rest(config: &Config, dir: &Path) {
    let mut config = config.clone();
    config.models[0].enabled = true;
    config.auto_download = false;
    for need in Provisioner::new().prepare(&config, None).resolution.needs {
        if need.id() != openvino().id {
            install(dir, need.resource);
        }
    }
}

fn tell_installed(provisioner: &Provisioner, res: &Resource, dir: &Path) {
    provisioner.subscribers().emit(&Event::Installed {
        key: "k".into(),
        id: res.id,
        target: dir.join(res.dest),
    });
}

fn provisioner() -> Provisioner {
    Provisioner::with_options(ProvisionOptions {
        // The download lock may be held for longer than one attempt waits.
        backoff: Some(|_| Duration::from_millis(20)),
        max_attempts: Some(u32::MAX),
        ..Default::default()
    })
}

/// A run without its HTTP side. Everything `m` can use is installed but OpenVINO.
struct Service {
    process: Process,
    shutdown: CancellationToken,
    /// Held: no download goes on. Dropped after the download thread was stopped.
    downloads: Option<DownloadLock>,
    dir: TempDir,
}

impl Service {
    fn new(edit: impl FnOnce(&mut Config)) -> Self {
        FAKE.set(Some(Box::new(|_, _, _| FAKE_START)));
        let dir = TempDir::new("runner-runtime");
        let mut config = config_in(&dir);
        install_the_rest(&config, &dir);
        edit(&mut config);
        let mut process = Process::new(
            &config,
            [false; 2],
            dir.join("config.json"),
            LogReloadHandle::detached(LogLevel::Info).into(),
            Arc::new(provisioner()),
            Instant::now(),
            config.port,
        );
        // Else every config change here would set the time zone of the whole test process.
        process.parts.log_reload = None;
        Self {
            process,
            shutdown: CancellationToken::new(),
            downloads: Some(DownloadLock::try_acquire(&dir).unwrap().unwrap()),
            dir,
        }
    }

    /// The next generation, from the live config.
    fn start(&self) -> Built {
        self.try_start(NoRuntime::Fails).unwrap()
    }

    fn try_start(&self, no_runtime: NoRuntime) -> Result<Built> {
        let config = self.process.parts.config.snapshot().1;
        self.process
            .build_generation(&config, &self.shutdown, None, None, no_runtime)
    }

    /// Tell every watcher that the download of `res` ended.
    fn tell_installed(&self, res: &Resource) {
        tell_installed(&self.process.provisioner, res, &self.dir);
    }

    /// Save `edit` without applying it.
    fn save(&self, edit: impl FnOnce(&mut ModelConfig)) {
        let one = |c: &mut Config| {
            edit(&mut c.models[0]);
            Ok(())
        };
        self.process.parts.config.update("test", one).unwrap();
    }

    fn install_by_hand(&self) {
        install(&self.dir, openvino());
    }

    /// Let the queued download of OpenVINO end, and return once every watcher was told.
    fn finish_download(&mut self) {
        // The last on the list, so the others were told before.
        let told = self.process.provisioner.subscribe();
        self.install_by_hand();
        self.finish_job(&told);
    }

    /// The same for a download that is in place already.
    fn finish_job(&mut self, told: &Subscription) {
        self.downloads = None;
        let end = Instant::now() + SOON;
        while let Ok(ev) = told.recv_deadline(end) {
            if matches!(ev, Event::Installed { id, .. } if id == openvino().id) {
                return;
            }
        }
        panic!("the download did not end");
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        FAKE.set(None);
        self.shutdown.cancel();
        // Before the lock goes: a job still queued would start its download.
        self.process
            .provisioner
            .stop_for_exit(Instant::now() + SOON);
    }
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let t = Instant::now();
    while !done() {
        assert!(t.elapsed() < SOON, "not {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

impl Built {
    /// The generation ended for a runtime.
    fn restarts_for_runtime(&self) -> bool {
        let t = Instant::now();
        while !self.generation.is_cancelled() && t.elapsed() < SOON {
            std::thread::sleep(Duration::from_millis(5));
        }
        self.generation.is_cancelled() && self.next.state.runtime_restart.load(Ordering::SeqCst)
    }

    /// Nothing ended the generation, also a moment later.
    fn stays(&self) -> bool {
        std::thread::sleep(Duration::from_millis(100));
        !self.generation.is_cancelled() && !self.next.state.runtime_restart.load(Ordering::SeqCst)
    }

    /// The answer of the Resources card's Download button.
    fn press_download(&self) -> String {
        let state = &self.next.state;
        let ctx = state.resources.as_ref().unwrap();
        actions::download(ctx, &state.running(), openvino().id, false).unwrap()
    }

    fn retire(self) {
        self.next.retire(Duration::ZERO);
    }
}

/// The start needed nothing, so there is no download manager yet; a model that is switched on
/// then needs a runtime.
#[test]
fn a_runtime_downloaded_after_a_healthy_start_is_loaded() {
    for auto_download in [true, false] {
        let mut s = Service::new(|c| c.auto_download = auto_download);
        let g = s.start();
        assert!(s.process.provisioner.manager().is_none());
        s.save(|m| m.enabled = true);
        let applied = server::apply_config(&g.next.state);
        assert_eq!(applied.queued.len(), 1, "{applied:?}");
        assert_eq!(applied.to_load, None);
        assert!(g.stays());
        s.finish_download();
        assert!(g.restarts_for_runtime(), "auto_download {auto_download}");
        g.retire();
        let g = s.start();
        assert!(g.stays());
        g.retire();
    }
}

/// A run whose models, `m` and what `edit` adds, are on OpenVINO unless they say otherwise.
fn on_openvino(auto_download: bool, edit: impl FnOnce(&mut Config)) -> Service {
    Service::new(|c| {
        c.auto_download = auto_download;
        c.device = "openvino:cpu".into();
        edit(c);
    })
}

/// The entry of the default model as a config without models gets it.
fn default_entry(config: &Config) -> ModelConfig {
    let mut c = Config {
        models: Vec::new(),
        ..config.clone()
    };
    c.seed_default_model();
    c.models.remove(0)
}

/// Edit the config file by hand; the store has read it when this returns.
fn edit_by_hand(s: &Service, edit: impl FnOnce(&mut Config)) {
    let store = &s.process.parts.config;
    let mut file = store.snapshot().1;
    edit(&mut file);
    file.save(store.path()).unwrap();
    assert!(store.check_disk().is_some());
}

/// Nobody picked the default model of a file without models: it is downloaded with `auto_download`
/// only, also where it was listed but switched off or ran on another device, and where a page saves
/// another setting before it is applied.
#[test]
fn a_default_model_nobody_picked_is_downloaded_only_with_auto_download() {
    for auto_download in [true, false] {
        for listed in [None, Some(false), Some(true)] {
            for save in [false, true] {
                let s = on_openvino(auto_download, |c| {
                    if let Some(enabled) = listed {
                        c.models.push(ModelConfig {
                            enabled,
                            device: Some("CPU".into()),
                            ..default_entry(c)
                        });
                    }
                });
                let g = s.start();
                edit_by_hand(&s, |c| c.models.clear());
                if save {
                    let timeout = |c: &mut Config| {
                        c.request_timeout_secs = 6;
                        Ok(())
                    };
                    s.process.parts.config.update("test", timeout).unwrap();
                }
                let applied = server::apply_config(&g.next.state);
                assert_eq!(names(&g.next.state.running()), ["IPcam-general"]);
                let case = format!("listed {listed:?}, save {save}: {applied:?}");
                assert_eq!(applied.queued.is_empty(), !auto_download, "{case}");
                assert_eq!(s.process.provisioner.manager().is_some(), auto_download);
                g.retire();
            }
        }
    }
}

/// The same model is downloaded in any case when a person switched it on, wrote it into the file, or
/// added it on a page, and when a person changes the device it runs on.
#[test]
fn a_default_model_someone_picked_is_downloaded_without_auto_download() {
    let only_default = |c: &mut Config| c.models = vec![default_entry(c)];
    type Pick<'a> = &'a dyn Fn(&Service, &Built);
    let picks: [(&str, Pick); 4] = [
        ("switched on", &|s, _| s.save(|m| m.enabled = true)),
        ("in the file", &|s, _| edit_by_hand(s, only_default)),
        ("on a page", &|s, _| {
            let add = |c: &mut Config| {
                only_default(c);
                Ok(())
            };
            s.process.parts.config.update("test", add).unwrap();
        }),
        ("its device", &|s, g| {
            edit_by_hand(s, |c| c.models.clear());
            let applied = server::apply_config(&g.next.state);
            assert!(applied.queued.is_empty(), "{applied:?}");
            s.save(|m| m.device = Some("CPU".into()));
        }),
    ];
    for (how, pick) in picks {
        let s = on_openvino(false, |c| {
            if how == "switched on" {
                only_default(c);
                c.models[0].enabled = false;
            }
        });
        let g = s.start();
        pick(&s, &g);
        let applied = server::apply_config(&g.next.state);
        assert_eq!(names(&g.next.state.running()), ["IPcam-general"]);
        assert!(!applied.queued.is_empty(), "{how}: {applied:?}");
        g.retire();
    }
}

#[test]
fn a_missing_runtime_fetched_with_the_download_button_is_loaded() {
    let mut s = Service::new(|c| {
        c.auto_download = false;
        c.models[0].enabled = true;
    });
    let g = s.start();
    assert!(s.process.provisioner.manager().is_none());
    let m = g.next.registry.by_name("m").unwrap();
    assert!(matches!(m.state.get(), ModelState::Failed(_)));
    let msg = g.press_download();
    assert!(msg.contains("the server restarts by itself"), "{msg}");
    s.finish_download();
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// Nothing is missing when the model is switched to it, so no download ever ends. The new
/// generation counts no runtime as loaded (`fake_registry`): one that does not load is tried once.
#[test]
fn a_runtime_fetched_before_a_model_needs_it_is_loaded_once() {
    let mut s = Service::new(|_| ());
    let g = s.start();
    g.press_download();
    s.finish_download();
    assert!(g.stays(), "nothing needs it");

    s.save(|m| m.enabled = true);
    let applied = server::apply_config(&g.next.state);
    assert_eq!(applied.to_load, Some(openvino().id));
    assert!(applied.queued.is_empty(), "{applied:?}");
    assert!(g.restarts_for_runtime());
    g.retire();

    let g = s.start();
    assert!(!g.next.registry.loaded_runtimes().openvino);
    for enabled in [false, true] {
        s.save(|m| m.enabled = enabled);
        let applied = server::apply_config(&g.next.state);
        assert_eq!(applied.reloads.len(), 1, "{applied:?}");
        assert_eq!(applied.to_load, None);
    }
    assert!(g.stays());
    g.retire();
}

/// Something deletes the files of OpenVINO after every install (an antivirus program). Each install
/// restarts the server, so the service gives up after a few, and says so, until a person presses
/// Download.
#[test]
fn a_runtime_that_is_deleted_after_every_install_is_given_up() {
    let mut s = Service::new(|c| c.models[0].enabled = true);
    let install_and_lose = |s: &mut Service, g: Built| {
        s.finish_download();
        assert!(g.restarts_for_runtime());
        g.retire();
        s.downloads = Some(DownloadLock::try_acquire(&s.dir).unwrap().unwrap());
        std::fs::remove_dir_all(s.dir.join(openvino().dest)).unwrap();
    };
    for round in ["by itself", "after a press"] {
        for n in 0..MAX_LOST_INSTALLS {
            let g = s.start();
            if n == 0 && round == "after a press" {
                // Given up, and nothing is queued: the model says why, Home offers the download.
                let m = g.next.registry.by_name("m").unwrap();
                let ModelState::Failed(why) = m.state.get() else {
                    panic!("{}", m.state.describe());
                };
                assert!(
                    why.contains("3 times") && why.contains("antivirus"),
                    "{why}"
                );
                assert!(why.contains("press Download"), "{why}");
                drop(m);
                let manager = s.process.provisioner.manager().unwrap();
                assert!(manager.statuses().iter().all(|j| j.id != openvino().id));
                let plan = &g.next.state.resources.as_ref().unwrap().provision;
                assert!(plan.blocks("m").iter().all(|b| !plan.block_installed(b)));
                assert!(g.stays());
                // Neither a save nor a change of device starts it again.
                for enabled in [false, true] {
                    s.save(|m| m.enabled = enabled);
                    let applied = server::apply_config(&g.next.state);
                    assert!(applied.queued.is_empty(), "{applied:?}");
                }
                assert!(manager.statuses().iter().all(|j| j.id != openvino().id));
                g.press_download();
            }
            install_and_lose(&mut s, g);
        }
    }
}

/// A `download_dir` written into the file applies to the downloads with the next generation.
#[test]
fn a_new_download_dir_moves_the_downloads_at_a_restart() {
    // Dropped after the download thread has stopped.
    let other = TempDir::new("runner-new-root");
    let s = Service::new(|_| ());
    let g = s.start();
    let works_in = |root: &Path| {
        let live = s.process.parts.config.snapshot().1;
        let manager = s.process.provisioner.manager_for(&live);
        format!("{manager:?}").contains(&format!("{root:?}"))
    };
    assert!(works_in(&s.dir));
    edit_by_hand(&s, |c| c.download_dir = Some(other.to_path_buf()));
    server::apply_config(&g.next.state);
    assert!(works_in(&s.dir), "before the restart");
    let next = s.start();
    g.retire();
    assert!(works_in(&other));
    next.retire();
}

/// Between `queue_needs` and `prepare` of a config change: the event finds a plan that knows
/// nothing of the runtime, and the new plan finds nothing missing.
#[test]
fn a_runtime_that_lands_before_the_new_plan_is_made_is_loaded() {
    let mut s = Service::new(|_| ());
    let g = s.start();
    s.save(|m| m.enabled = true);
    let ctx = g.next.state.resources.as_ref().unwrap();
    let next = s.process.parts.config.snapshot().1;
    assert_eq!(actions::queue_needs(ctx, &next).len(), 1);
    s.finish_download();
    assert!(g.stays(), "nothing needs it yet");
    let applied = server::apply_config(&g.next.state);
    assert_eq!(applied.to_load, Some(openvino().id));
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// Between `prepare` and `set_provision`: the watcher waits for the plan the download is in.
#[test]
fn a_download_that_ends_before_the_new_plan_is_recorded_is_loaded() {
    let mut s = Service::new(|_| ());
    let g = s.start();
    let state = &g.next.state;
    s.save(|m| m.enabled = true);
    let ctx = state.resources.as_ref().unwrap();
    let next = s.process.parts.config.snapshot().1;
    let applying = state.apply_lock.lock_recover();
    actions::queue_needs(ctx, &next);
    let plan = Arc::new(ctx.provisioner.prepare(&next, ctx.ort_loaded));
    s.finish_download();
    assert!(g.stays());
    state.registry.set_provision(plan);
    drop(applying);
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// An event for a generation that had the runtime at its start says something new only when it did
/// not load: the model is ready, on another one.
#[test]
fn a_runtime_there_at_the_start_is_loaded_again_only_when_it_did_not_load() {
    for works in [true, false] {
        let s = Service::new(|c| c.models[0].enabled = true);
        if works {
            FAKE.set(Some(Box::new(|_, _, _| WORKING)));
        }
        s.install_by_hand();
        let g = s.start();
        let m = g.next.registry.by_name("m").unwrap();
        wait_until("ready", || m.state.is_ready());
        drop(m);
        s.tell_installed(openvino());
        if works {
            assert!(g.stays());
        } else {
            assert!(g.restarts_for_runtime());
        }
        g.retire();
    }
}

/// A runtime that did not load is downloaded again while no model is planned on it. The model that
/// is switched back to it loads the new copy, once.
#[test]
fn a_runtime_repaired_before_a_model_is_switched_back_to_it_is_loaded_once() {
    let off: &[fn(&mut ModelConfig)] = &[
        |m| m.enabled = false,
        // Without the feature it runs on OpenVINO instead.
        #[cfg(feature = "onnxruntime")]
        |m| m.device = Some("ort:cpu".into()),
    ];
    let on = |m: &mut ModelConfig| {
        m.enabled = true;
        m.device = Some("openvino:cpu".into());
    };
    for &off in off {
        let mut s = Service::new(|c| c.models[0].enabled = true);
        s.install_by_hand();
        let mut switched = s.process.parts.config.snapshot().1;
        off(&mut switched.models[0]);
        install_the_rest(&switched, &s.dir);
        let g = s.start();
        let state = &g.next.state;
        s.save(off);
        let applied = server::apply_config(state);
        assert!(applied.queued.is_empty(), "a real download: {applied:?}");
        assert_eq!(applied.to_load, None);
        actions::remove(state.resources.as_ref(), &state.running(), openvino().id).unwrap();
        g.press_download();
        s.finish_download();
        assert!(g.stays(), "nothing needs it");
        s.save(on);
        assert_eq!(server::apply_config(state).to_load, Some(openvino().id));
        assert!(g.restarts_for_runtime());
        g.retire();

        let g = s.start();
        for edit in [off, on] {
            s.save(edit);
            let applied = server::apply_config(&g.next.state);
            assert_eq!(applied.reloads.len(), 1, "{applied:?}");
            assert_eq!(applied.to_load, None);
        }
        assert!(g.stays());
        g.retire();
    }
}

/// The model runs on the old version when the new one is there, beside it. Nothing holds the old one
/// here, so the first save's plan swaps the new one in. That is no reason to restart either.
#[test]
fn a_staged_update_restarts_nothing() {
    let mut s = Service::new(|c| {
        c.auto_download = false;
        c.models[0].enabled = true;
    });
    let res = openvino();
    let dir = s.dir.join(res.dest);
    install_as(&dir, res, "2020.1");
    let g = s.start();
    let m = g.next.registry.by_name("m").unwrap();
    wait_until("ready", || m.state.is_ready());
    let told = s.process.provisioner.subscribe();
    g.press_download();
    install_as(&manager::pending_dir(&dir).unwrap(), res, res.version);
    s.finish_job(&told);
    assert!(g.stays());
    drop(m);
    for enabled in [false, true] {
        s.save(|m| m.enabled = enabled);
        let applied = server::apply_config(&g.next.state);
        assert_eq!(applied.reloads.len(), 1, "{applied:?}");
        assert!(applied.queued.is_empty(), "{applied:?}");
        assert_eq!(applied.to_load, None);
    }
    assert!(g.stays());
    g.retire();
}

/// A restart is under way: the old generation still serves while the next one, which waits for
/// the same download, is built. One restart comes of it, asked for by the next one.
#[test]
fn a_download_during_a_restart_restarts_only_the_new_generation() {
    let mut s = Service::new(|_| ());
    let old = s.start();
    s.save(|m| m.enabled = true);
    server::apply_config(&old.next.state);
    old.generation.cancel();
    let new = s.start();
    s.finish_download();
    assert!(new.restarts_for_runtime());
    assert!(!old.next.state.runtime_restart.load(Ordering::SeqCst));
    old.retire();
    let last = s.start();
    new.retire();
    assert!(last.stays());
    last.retire();
}

/// Also while there is no download manager, and while a config change holds the lock an event
/// waits for.
#[test]
fn a_cancel_ends_the_watcher_at_once() {
    let s = Service::new(|_| ());
    for event in [false, true] {
        let mut g = s.start();
        assert!(s.process.provisioner.manager().is_none());
        let state = g.next.state.clone();
        let _applying = state.apply_lock.lock_recover();
        if event {
            s.tell_installed(openvino());
        }
        std::thread::sleep(Duration::from_millis(50));
        let watcher = g
            .next
            .watcher
            .take()
            .expect("a watcher in every generation");
        assert!(!watcher.is_finished());
        let t = Instant::now();
        g.generation.cancel();
        while !watcher.is_finished() {
            assert!(t.elapsed() < Duration::from_secs(1), "event {event}");
            std::thread::sleep(Duration::from_millis(5));
        }
        watcher.join().unwrap();
        assert_eq!(s.process.provisioner.subscribers().len(), 0);
    }
}

/// The CUDA flavor and its libraries, as on a Linux machine with an NVIDIA GPU.
fn cuda_pair() -> [&'static Resource; 2] {
    [
        catalog::onnxruntime("linux", "x86_64", Flavor::Cuda).unwrap(),
        catalog::cuda_libs_for("linux", "x86_64").unwrap(),
    ]
}

/// `allow_large_downloads` is off, so the plan only offers the two, and the model is ready on
/// another device.
#[test]
fn large_runtimes_fetched_by_hand_start_one_generation() {
    let s = Service::new(|c| c.models[0].enabled = true);
    s.install_by_hand();
    let g = s.start();
    let m = g.next.registry.by_name("m").unwrap();
    wait_until("ready", || m.state.is_ready());
    drop(m);
    let plan = plan_with("ort:cuda:0", &[openvino().id], None, false);
    g.next.registry.set_provision(Arc::new(plan));
    let [flavor, libs] = cuda_pair();
    install(&s.dir, flavor);
    s.tell_installed(flavor);
    assert!(g.stays(), "no CUDA without the libraries");
    install(&s.dir, libs);
    s.tell_installed(libs);
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// The first generation's plan was made before it loaded its flavor. `m` waits for OpenVINO.
#[test]
fn a_second_flavor_restarts_nothing_in_the_first_generation() {
    for (loaded, restarts) in [(Some(Flavor::Cpu), false), (None, true)] {
        let s = Service::new(|c| {
            c.auto_download = false;
            c.models[0].enabled = true;
        });
        FAKE.set(Some(Box::new(move |_, _, _| {
            Start::Fake(LoadedRuntimes {
                openvino: false,
                ort: loaded,
            })
        })));
        let g = s.start();
        let plan = plan_with("ort:cuda:0", &[Flavor::Cpu.resource_id()], None, true);
        g.next.registry.set_provision(Arc::new(plan));
        for res in cuda_pair() {
            install(&s.dir, res);
            s.tell_installed(res);
        }
        if restarts {
            assert!(g.restarts_for_runtime());
        } else {
            assert!(g.stays());
        }
        g.retire();
    }
}

/// Model `m` waits for OpenVINO. It lands while another model is saved, before that save makes its
/// plan: the new plan finds nothing missing, and the event finds a plan that lists nothing.
#[test]
fn a_save_of_another_model_does_not_hide_a_runtime_that_lands() {
    let s = Service::new(|c| {
        c.auto_download = false;
        c.models[0].enabled = true;
        let other = c.models[0].clone();
        let name = Some("other".into());
        c.models.push(ModelConfig { name, ..other });
    });
    let g = s.start();
    let other_off = |c: &mut Config| {
        c.models[1].enabled = false;
        Ok(())
    };
    s.process.parts.config.update("test", other_off).unwrap();
    s.install_by_hand();
    let applied = server::apply_config(&g.next.state);
    assert_eq!(applied.reloads.len(), 1, "{applied:?}");
    assert_eq!(applied.to_load, Some(openvino().id));
    s.tell_installed(openvino());
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// A restart builds from the saved config, also when the generation has not applied it, and goes
/// back to the one that ran.
#[test]
fn a_restart_starts_from_the_live_config() {
    let s = Service::new(|_| ());
    let g = s.start();
    s.save(|m| m.confidence_threshold = Some(0.25));
    server::apply_config(&g.next.state);
    s.save(|m| m.enabled = true);
    let (revision, live, running) = saved_and_running(&g.next.state);
    assert_eq!(revision, s.process.parts.config.revision());
    let model = |c: &Config| (c.models[0].confidence_threshold, c.models[0].enabled);
    assert_eq!(model(&live), (Some(0.25), true));
    assert_eq!(model(&running), (Some(0.25), false));
    g.retire();
}

/// Whether to run the test `runtime_tests::<name>`, which starts on what is installed: only in a
/// process of its own, and not where a system-wide OpenVINO would load instead (then it says so
/// and does nothing; the CI machines have none).
fn alone_without_openvino(name: &str) -> bool {
    if !alone(name) {
        return false;
    }
    let system = openvino_sys::library::find();
    if let Some(lib) = &system {
        eprintln!("skipped: OpenVINO is installed at {}", lib.display());
    }
    system.is_none()
}

/// For a test that runs the loop, which sets what holds for a whole process.
fn alone(name: &str) -> bool {
    crate::test_dirs::in_own_process(&format!("runner::runtime_tests::{name}"))
}

/// OpenVINO is installed but has no library, and there is no other runtime.
#[test]
fn a_restart_that_can_go_back_needs_a_runtime() {
    if !alone_without_openvino("a_restart_that_can_go_back_needs_a_runtime") {
        return;
    }
    let s = Service::new(|c| c.models[0].enabled = true);
    FAKE.set(Some(Box::new(|_, _, _| Start::Real)));
    s.install_by_hand();
    let e = s.try_start(NoRuntime::Fails).err().expect("it can go back");
    assert!(format!("{e:#}").contains("OpenVINO"), "{e:#}");
    let g = s.try_start(NoRuntime::GoesOn).unwrap();
    let m = g.next.registry.by_name("m").unwrap();
    wait_until("failed", || matches!(m.state.get(), ModelState::Failed(_)));
    let why = m.state.describe();
    assert!(why.contains("OpenVINO"), "{why}");
    drop(m);
    assert!(g.stays());
    g.retire();
}

/// OpenVINO was there at the start but did not load. Remove makes no plan, so no plan lists the
/// download that replaces it.
#[test]
fn a_broken_runtime_that_is_downloaded_again_is_loaded() {
    if !alone_without_openvino("a_broken_runtime_that_is_downloaded_again_is_loaded") {
        return;
    }
    let mut s = Service::new(|c| c.models[0].enabled = true);
    FAKE.set(Some(Box::new(|_, _, _| Start::Real)));
    s.install_by_hand();
    let g = s.try_start(NoRuntime::GoesOnIfNoneIsThere).unwrap();
    let m = g.next.registry.by_name("m").unwrap();
    wait_until("failed", || matches!(m.state.get(), ModelState::Failed(_)));
    drop(m);
    // `m` does not run on it.
    let here = Platform::current();
    let flavor = catalog::ort_flavors(here.os, here.arch)[0];
    s.tell_installed(catalog::onnxruntime(here.os, here.arch, flavor).unwrap());
    assert!(g.stays());

    let state = &g.next.state;
    actions::remove(state.resources.as_ref(), &state.running(), openvino().id).unwrap();
    g.press_download();
    s.finish_download();
    assert!(g.restarts_for_runtime());
    g.retire();
    // The next one had it at its start: once is enough.
    let g = s.try_start(NoRuntime::GoesOnIfNoneIsThere).unwrap();
    assert!(g.stays());
    g.retire();
}

/// What is left of OpenVINO has no library, so no process has it in use: the repair is put in place
/// at once, and a new generation loads it.
#[test]
fn the_repair_of_a_runtime_without_its_library_is_loaded() {
    if !alone_without_openvino("the_repair_of_a_runtime_without_its_library_is_loaded") {
        return;
    }
    let s = Service::new(|c| {
        c.auto_download = false;
        c.models[0].enabled = true;
    });
    FAKE.set(Some(Box::new(|_, _, _| Start::Real)));
    s.install_by_hand();
    let g = s.try_start(NoRuntime::GoesOnIfNoneIsThere).unwrap();
    let staging = s.dir.join("staging");
    install_as(&staging, openvino(), openvino().version);
    crate::test_dirs::put_openvino(&staging);
    let placed = manager::place(openvino(), &staging, &s.dir.join(openvino().dest)).unwrap();
    assert_eq!(placed, manager::Placed::InPlace);
    s.tell_installed(openvino());
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// Who works with a run ([`run_loop`]).
struct User {
    config: Config,
    dir: std::path::PathBuf,
    store: Arc<crate::config_store::ConfigStore>,
    provisioner: Arc<Provisioner>,
    starts: Arc<std::sync::atomic::AtomicUsize>,
    log: LogReloadHandle,
    rt: tokio::runtime::Runtime,
}

impl User {
    /// How many registries were started so far.
    fn starts(&self) -> usize {
        self.starts.load(Ordering::SeqCst)
    }

    /// Save `edit`; the server has applied what it can when this returns.
    fn save(&self, edit: impl FnOnce(&mut Config)) {
        let edit = |c: &mut Config| {
            edit(c);
            Ok(())
        };
        self.store.update("test", edit).unwrap();
        self.ask(reqwest::Method::GET, "/v1/config");
    }

    /// The config file's content.
    fn file(&self) -> serde_json::Value {
        let text = std::fs::read(self.dir.join("config.json")).unwrap();
        serde_json::from_slice(&text).unwrap()
    }

    /// Edit the config file by hand.
    fn edit_by_hand(&self, edit: impl FnOnce(&mut serde_json::Value)) {
        let mut file = self.file();
        edit(&mut file);
        let text = serde_json::to_vec(&file).unwrap();
        std::fs::write(self.dir.join("config.json"), text).unwrap();
    }

    /// Wait for the generation that serves after `act`, and a little for one too many.
    fn restarts_after(&self, act: impl FnOnce()) {
        let before = self.store.generation();
        act();
        wait_until("serving again", || self.store.generation() > before);
        std::thread::sleep(Duration::from_millis(500));
    }

    /// OpenVINO is downloaded.
    fn fetch_openvino(&self) {
        install(&self.dir, openvino());
        tell_installed(&self.provisioner, openvino(), &self.dir);
    }

    /// The open readiness answer (503 while a model is not ready).
    fn status(&self) -> serde_json::Value {
        let status = format!("http://127.0.0.1:{}/v1/status", self.config.port);
        self.rt.block_on(async {
            let r = reqwest::get(status).await.unwrap();
            r.json().await.unwrap()
        })
    }

    fn press_restart(&self) {
        self.ask(reqwest::Method::POST, "/config/restart");
    }

    /// The answer over HTTPS to a script with the API token.
    fn ask(&self, method: reqwest::Method, route: &str) -> String {
        let cert = crate::tls::cert_path(&self.config);
        let token = crate::admin_token::path(&self.config);
        wait_until("listening", || cert.is_file() && token.is_file());
        let token = crate::admin_token::for_command(&self.config, false).unwrap();
        let headers = crate::tls::bearer_header(token.reveal()).unwrap();
        let url = format!("https://127.0.0.1:{}{route}", self.config.https_port);
        let client = crate::tls::pinned_client(&cert)
            .unwrap()
            .default_headers(headers);
        self.rt.block_on(async {
            let client = client.build().unwrap();
            let t = Instant::now();
            loop {
                match client.request(method.clone(), &url).send().await {
                    Ok(r) => {
                        assert!(r.status().is_success(), "{r:?}");
                        break r.text().await.unwrap();
                    }
                    Err(e) => assert!(t.elapsed() < SOON, "{e}"),
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
    }
}

/// [`run`] for a loop that ends because `user` returned.
fn run_loop(
    config: impl Into<StartConfig>,
    dir: &Path,
    on_start: impl Fn(usize, &Process, &Config, NoRuntime) -> Start + 'static,
    user: impl FnOnce(&User) + Send + 'static,
) {
    run(config, dir, on_start, user).unwrap();
}

/// Run the whole loop on two free ports until `user`, on a thread of its own, returns, or until it
/// ends by itself. `on_start` is told the number of each start.
fn run(
    config: impl Into<StartConfig>,
    dir: &Path,
    on_start: impl Fn(usize, &Process, &Config, NoRuntime) -> Start + 'static,
    user: impl FnOnce(&User) + Send + 'static,
) -> Result<()> {
    let StartConfig { mut config, typed } = config.into();
    let starts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = starts.clone();
    let (tx, parts) = std::sync::mpsc::channel();
    FAKE.set(Some(Box::new(move |p, c, no_runtime| {
        let n = count.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 1 {
            tx.send((p.parts.config.clone(), p.provisioner.clone()))
                .unwrap();
        }
        on_start(n, p, c, no_runtime)
    })));
    let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (http, https) = (free(), free());
    config.bind_address = [127, 0, 0, 1].into();
    config.port = http.local_addr().unwrap().port();
    config.https_port = https.local_addr().unwrap().port();
    let shutdown = CancellationToken::new();
    let stop = shutdown.clone();
    let (served, root) = (config.clone(), dir.to_path_buf());
    let log = LogReloadHandle::detached(config.log_level);
    let users_log = log.clone();
    let user = std::thread::spawn(move || {
        let _stop = stop.drop_guard();
        let (store, provisioner) = parts.recv_timeout(SOON).unwrap();
        user(&User {
            config: served,
            dir: root,
            store,
            provisioner,
            starts,
            log: users_log,
            rt: build_runtime().unwrap(),
        });
    });
    let rt = build_runtime().unwrap();
    // Kept until now: the run binds them at once.
    drop((http, https));
    let ended = run_server_with(
        &rt,
        StartConfig { config, typed },
        dir.join("config.json"),
        log,
        shutdown,
        provisioner(),
    );
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    user.join().unwrap();
    FAKE.set(None);
    ended
}

/// A runtime fetched by hand is loaded by a second generation; while that one is built, another
/// runtime and a change to it arrive, which the runner itself applies: a third generation, and then
/// no more.
#[cfg(feature = "onnxruntime")]
#[test]
fn the_run_loop_serves_each_runtime_with_one_more_generation() {
    if !alone("the_run_loop_serves_each_runtime_with_one_more_generation") {
        return;
    }
    let dir = TempDir::new("runner-runtime-loop");
    let _downloads = DownloadLock::try_acquire(&dir).unwrap().unwrap();
    let config = config_in(&dir);
    let here = Platform::current();
    // The flavor `ort:cpu` is planned on here.
    let flavor = {
        let mut c = config.clone();
        c.auto_download = false;
        c.models[0].enabled = true;
        c.models[0].device = Some("ort:cpu".into());
        let plan = Provisioner::new().prepare(&c, None).resolution;
        catalog::onnxruntime(here.os, here.arch, plan.ort_flavor.unwrap()).unwrap()
    };
    let root = dir.to_path_buf();
    let on_start = move |n, p: &Process, _: &Config, _| {
        if n == 2 {
            install(&root, flavor);
            let to_ort = |c: &mut Config| {
                c.models[0].device = Some("ort:cpu".into());
                Ok(())
            };
            p.parts.config.update("test", to_ort).unwrap();
        }
        FAKE_START
    };
    run_loop(config, &dir, on_start, |user| {
        // It needs nothing, so it stays.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(user.starts(), 1);
        install(&user.dir, openvino());
        user.save(|c| c.models[0].enabled = true);
        wait_until("at the third generation", || user.starts() >= 3);
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(user.starts(), 3);
    });
}

/// `config_in(dir)` with `m` on, where all but OpenVINO is installed and nothing is downloaded.
fn waiting_for_openvino(dir: &Path) -> Config {
    let mut config = config_in(dir);
    install_the_rest(&config, dir);
    config.auto_download = false;
    config.models[0].enabled = true;
    config
}

/// A per-request setting, one that is read when needed, one of a model and one that waits for the
/// next process.
fn save_four(user: &User) {
    user.save(|c| c.request_timeout_secs = 7);
    user.save(|c| c.save_image_max_mb = 123);
    user.save(|c| c.models[0].confidence_threshold = Some(0.25));
    user.save(|c| c.log_format = crate::config::LogFormat::Json);
}

/// What [`save_four`] saved is in the file.
fn has_the_four(user: &User) {
    let file = user.file();
    assert_eq!(file["request_timeout_secs"], 7, "{file}");
    assert_eq!(file["save_image_max_mb"], 123, "{file}");
    assert_eq!(file["models"][0]["confidence_threshold"], 0.25, "{file}");
    assert_eq!(file["log_format"], "json", "{file}");
}

/// A runtime a model waits for is installed, but its library does not load, and there is no other:
/// the server goes on without one and tries no more. *Restart server* then fails the same way.
/// Neither takes back what was saved, also not with the next save.
#[test]
fn a_runtime_that_does_not_load_ends_no_server() {
    if !alone_without_openvino("a_runtime_that_does_not_load_ends_no_server") {
        return;
    }
    let dir = TempDir::new("runner-broken-runtime");
    let config = waiting_for_openvino(&dir);
    let on_start = |n, _: &Process, _: &Config, no_runtime| {
        // None that is replaced here runs on a runtime.
        let expected = match n {
            3 | 5 => NoRuntime::GoesOn,
            _ => NoRuntime::GoesOnIfNoneIsThere,
        };
        assert_eq!(no_runtime, expected, "start {n}");
        if n == 1 { FAKE_START } else { Start::Real }
    };
    run_loop(config, &dir, on_start, |user| {
        crate::test_dirs::put_openvino(&user.dir.join(openvino().dest));
        user.restarts_after(|| user.fetch_openvino());
        assert_eq!(user.starts(), 3, "the first, one that failed, one without");
        let answer = user.status();
        assert_eq!(answer["models"][0]["state"], "failed", "{answer}");
        let home = user.ask(reqwest::Method::GET, "/");
        assert!(home.contains("OpenVINO Core::new failed"), "{home}");

        save_four(user);
        // One that only a restart applies: it was not what failed either.
        user.save(|c| c.intra_threads = 3);
        user.restarts_after(|| user.press_restart());
        assert_eq!(user.starts(), 5);
        has_the_four(user);
        user.save(|c| c.save_image_max_age_days = 9);
        has_the_four(user);
        assert_eq!(user.file()["save_image_max_age_days"], 9);
        assert_eq!(user.file()["intra_threads"], 3);
    });
}

/// This process has OpenVINO in use when one of its files is deleted, and nothing runs without that
/// file. The repair waits beside it for the next process. Every generation needs the runtime again and
/// hears at once that it is there; none of them could use it.
#[test]
fn a_staged_repair_of_a_runtime_in_use_restarts_nothing() {
    if !alone("a_staged_repair_of_a_runtime_in_use_restarts_nothing") {
        return;
    }
    let dir = TempDir::new("runner-staged-repair");
    // Never let go: should the download not count as done, it waits here instead of starting.
    let _downloads = DownloadLock::try_acquire(&dir).unwrap().unwrap();
    let mut config = waiting_for_openvino(&dir);
    config.auto_download = true;
    let res = openvino();
    let target = dir.join(res.dest);
    install(&dir, res);
    manager::before_load(&target);
    install_with(&target, res, res.version, &["deleted"]);
    let staging = dir.join("staging");
    install_as(&staging, res, res.version);
    let placed = manager::place(res, &staging, &target).unwrap();
    assert!(matches!(placed, manager::Placed::Staged(_)), "{placed:?}");
    let on_start = |_, _: &Process, _: &Config, _| FAKE_START;
    run_loop(config, &dir, on_start, |user| {
        let ended = || {
            let jobs = user.provisioner.manager().map(|m| m.statuses());
            let of_it = |s: &manager::Status| s.id == openvino().id;
            jobs.and_then(|j| j.into_iter().find(of_it))
                .is_some_and(|s| s.state == manager::State::Installed)
        };
        wait_until("told that the repair is there", ended);
        std::thread::sleep(Duration::from_secs(1));
        assert_eq!(user.starts(), 1);

        // Only a restart of the process helps, and everything says so.
        let restart = "restart the service or the program to use it";
        let says = |what: &str, text: &str| assert!(text.contains(restart), "{what}: {text}");
        let model = || user.status()["models"][0].to_string();
        wait_until("the model waits for a restart", || {
            model().contains(restart)
        });
        let rows = user.ask(reqwest::Method::GET, "/v1/resources");
        let rows: serde_json::Value = serde_json::from_str(&rows).unwrap();
        let of_it = |r: &&serde_json::Value| r["id"] == openvino().id;
        let row = rows["resources"].as_array().unwrap().iter().find(of_it);
        let row = row.unwrap();
        let text = row["state_text"].as_str().unwrap();
        says("the row", text);
        assert!(!text.contains("Delete"), "{text}");
        let ctx = crate::resources::status::ResourcesCtx {
            provision: Arc::new(Provision::none(&user.config)),
            provisioner: user.provisioner.clone(),
            openvino_loaded: true,
            ort_loaded: None,
        };
        let press = || actions::download(&ctx, &user.config, openvino().id, false).unwrap();
        says("the Download button", &press());

        // An elevated server never puts it in place, however often it is restarted.
        wait_until("told again", ended);
        let waits = user.provisioner.prepare(&user.config, None);
        let waits = waits.wait_for("m", false).unwrap();
        wait_until("downloaded", ended);
        let elevated = |f: &dyn Fn() -> String| {
            use crate::backend::load_guard::{Class, Elevation, with_test_policy};
            let server = "blue-onyx-prism";
            let text = with_test_policy(server, Class::LoadsRuntime, Elevation::Administrator, f);
            assert!(text.contains("once without administrator rights"), "{text}");
            assert!(!text.contains(restart), "{text}");
        };
        elevated(&press);
        wait_until("downloaded", ended);
        elevated(&|| format!("{:?}", waits.poll()));
    });
}

/// What an earlier update left beside a runtime that is whole says nothing about it.
#[test]
fn a_runtime_beside_an_old_staged_copy_is_loaded() {
    let s = Service::new(|c| {
        c.auto_download = false;
        c.models[0].enabled = true;
    });
    let g = s.start();
    let staged = manager::pending_dir(&s.dir.join(openvino().dest)).unwrap();
    install_as(&staged, openvino(), "2020.1");
    s.install_by_hand();
    s.tell_installed(openvino());
    assert!(g.restarts_for_runtime());
    g.retire();
}

/// A config that names a useless folder, where nothing else is installed: the server starts all the
/// same, says what is wrong and leaves the file as it is. The runtime it downloads is loaded.
#[test]
fn a_config_that_names_a_useless_folder_starts() {
    if !alone_without_openvino("a_config_that_names_a_useless_folder_starts") {
        return;
    }
    for (empty, auto_download, enabled) in [
        (true, true, true),
        (false, true, true),
        (true, false, true),
        (false, false, false),
    ] {
        let dir = TempDir::new("runner-useless-folder");
        // Held to the end: nothing is downloaded.
        let _downloads = DownloadLock::try_acquire(&dir).unwrap().unwrap();
        let named = dir.join("named");
        if empty {
            std::fs::create_dir(&named).unwrap();
        }
        let mut config = config_in(&dir);
        config.models[0].enabled = enabled;
        config.auto_download = auto_download;
        config.openvino_dir = Some(named.clone());
        config.onnxruntime_dir = Some(named.clone());
        config.save(&dir.join("config.json")).unwrap();
        let downloaded = dir.join(openvino().dest);
        let on_start = move |n, _: &Process, c: &Config, _| {
            if n == 1 {
                return Start::Real;
            }
            assert_eq!(c.openvino_dir_effective().as_ref(), Some(&downloaded));
            WORKING
        };
        run_loop(config, &dir, on_start, move |user| {
            let file = user.file();
            let home = user.ask(reqwest::Method::GET, "/");
            for key in ["openvino_dir", "onnxruntime_dir"] {
                let shown = home.contains(&format!("{key} names"));
                let built = key == "openvino_dir" || cfg!(feature = "onnxruntime");
                assert_eq!(shown, built, "{key}: {home}");
            }
            if enabled {
                crate::test_dirs::put_openvino(&user.dir.join(openvino().dest));
                user.restarts_after(|| user.fetch_openvino());
                let home = user.ask(reqwest::Method::GET, "/");
                assert!(home.contains("is used instead"), "{home}");
            }
            assert_eq!(user.starts(), if enabled { 2 } else { 1 });
            assert_eq!(user.file(), file);
            assert_eq!(file["openvino_dir"], named.to_str().unwrap());
        });
    }
}

/// Run the loop on what is installed, with `config` in the file, until `user` returns; it starts one
/// registry.
fn start_real(config: &Config, dir: &Path, user: fn(&User)) {
    config.save(&dir.join("config.json")).unwrap();
    let on_start = |_, _: &Process, _: &Config, _| Start::Real;
    run_loop(config.clone(), dir, on_start, move |u| {
        user(u);
        assert_eq!(u.starts(), 1);
    });
}

/// The error a process ends with when its first start, on what is installed, fails.
fn first_start_error(config: &Config, dir: &Path) -> String {
    config.save(&dir.join("config.json")).unwrap();
    let on_start = |_, _: &Process, _: &Config, _| Start::Real;
    let ended = run(config.clone(), dir, on_start, |_| ());
    format!("{:#}", ended.expect_err("the server started"))
}

/// With no runtime anywhere a process starts its server, also when the plan misses nothing: while
/// the config names a useless folder, and once the key was removed as the warning says.
#[test]
fn a_process_starts_where_there_is_no_runtime() {
    if !alone_without_openvino("a_process_starts_where_there_is_no_runtime") {
        return;
    }
    let dir = TempDir::new("runner-no-runtime");
    // No model is on, so nothing is needed.
    let mut config = config_in(&dir);
    config.auto_download = false;
    config.openvino_dir = Some(dir.join("gone"));
    start_real(&config, &dir, |user| {
        let home = user.ask(reqwest::Method::GET, "/");
        assert!(home.contains("openvino_dir names"), "{home}");
    });
    config.openvino_dir = None;
    start_real(&config, &dir, |user| {
        let home = user.ask(reqwest::Method::GET, "/");
        assert!(!home.contains("openvino_dir names"), "{home}");
    });
}

/// A server without any runtime has nothing to go back to: *Restart server* applies what was corrected
/// in the file, the removed key as its warning says and a setting of the runtimes.
#[test]
fn a_restart_where_nothing_runs_applies_the_new_config() {
    if !alone_without_openvino("a_restart_where_nothing_runs_applies_the_new_config") {
        return;
    }
    let dir = TempDir::new("runner-nothing-runs");
    let mut config = config_in(&dir);
    config.auto_download = false;
    config.openvino_dir = Some(dir.join("gone"));
    config.save(&dir.join("config.json")).unwrap();
    let on_start = |_, _: &Process, _: &Config, _| Start::Real;
    run_loop(config, &dir, on_start, |user| {
        let warns = || {
            let home = user.ask(reqwest::Method::GET, "/");
            home.contains("openvino_dir names")
        };
        assert!(warns());
        user.edit_by_hand(|file| {
            file.as_object_mut().unwrap().remove("openvino_dir");
            file["intra_threads"] = 3.into();
        });
        user.restarts_after(|| user.press_restart());
        assert_eq!(user.starts(), 2);
        let runs = user.store.snapshot().1;
        assert_eq!((runs.openvino_dir.as_ref(), runs.intra_threads), (None, 3));
        assert!(!warns());
        assert_eq!(user.file()["intra_threads"], 3);
    });
}

/// An OpenVINO of the system is loaded, ours is not installed and nothing is downloaded by itself: the
/// model runs with a useless `openvino_dir`, and once the key was removed as the warning says.
#[test]
fn a_model_runs_on_a_loaded_openvino_that_is_not_ours() {
    if !alone("a_model_runs_on_a_loaded_openvino_that_is_not_ours") {
        return;
    }
    let dir = TempDir::new("runner-loaded-elsewhere");
    let mut config = waiting_for_openvino(&dir);
    config.auto_download = false;
    config.openvino_dir = Some(dir.join("gone"));
    config.save(&dir.join("config.json")).unwrap();
    let on_start = |_, _: &Process, _: &Config, _| WORKING;
    run_loop(config, &dir, on_start, |user| {
        let runs = |when: &str| {
            let state = || user.status()["models"][0]["state"].to_string();
            wait_until(when, || !state().contains("initializing"));
            assert!(state().contains("ready"), "{when}: {}", user.status());
            let home = user.ask(reqwest::Method::GET, "/");
            assert!(!home.contains("missing"), "{when}: {home}");
        };
        runs("a useless folder");
        user.edit_by_hand(|file| {
            file.as_object_mut().unwrap().remove("openvino_dir");
        });
        user.restarts_after(|| user.press_restart());
        assert_eq!(user.store.snapshot().1.openvino_dir, None);
        runs("no key");
    });
}

/// With `auto_download` off, a model that is switched on beside such an OpenVINO runs on it: ours is
/// not downloaded, and the answer to the save does not speak of it.
#[test]
fn a_model_switched_on_beside_a_loaded_openvino_downloads_none() {
    for auto_download in [false, true] {
        let s = Service::new(|c| c.auto_download = auto_download);
        FAKE.set(Some(Box::new(|_, _, _| WORKING)));
        let g = s.start();
        s.save(|m| m.enabled = true);
        let applied = server::apply_config(&g.next.state);
        assert_eq!(applied.queued.is_empty(), !auto_download, "{applied:?}");
        assert_eq!(s.process.provisioner.manager().is_some(), auto_download);
        let m = g.next.registry.by_name("m").unwrap();
        wait_until("ready", || m.state.is_ready());
        drop(m);
        if auto_download {
            // It could not be loaded beside the other one.
            s.install_by_hand();
            s.tell_installed(openvino());
        }
        assert!(g.stays(), "auto_download {auto_download}");
        g.retire();
    }
}

/// The model's file is missing too. It waits for that one, not for our OpenVINO, which is downloaded as
/// well but which no restart of this process could load.
#[test]
fn a_model_that_waits_beside_a_loaded_openvino_loads_without_a_restart() {
    let mut s = on_openvino(true, |c| c.models = vec![default_entry(c)]);
    FAKE.set(Some(Box::new(|_, _, _| WORKING)));
    let g = s.start();
    let m = g.next.registry.by_name("IPcam-general").unwrap();
    wait_until("waiting", || {
        matches!(m.state.detail_kind(), Some((_, true)))
    });
    // Both are in place before the downloads go on, so nothing is fetched.
    let told = s.process.provisioner.subscribe();
    let model = catalog::model("IPcam-general").unwrap();
    put_default_model(&s.dir);
    let manifest = Manifest {
        id: model.id.into(),
        version: model.version.into(),
        sha256: Vec::new(),
        files: Vec::new(),
    };
    let path = manager::manifest_path(model, &s.dir.join("models"));
    std::fs::write(path, serde_json::to_vec(&manifest).unwrap()).unwrap();
    s.install_by_hand();
    let jobs = s.process.provisioner.manager().unwrap().statuses();
    let both = |id| id == model.id || id == openvino().id;
    assert!(jobs.iter().all(|j| both(j.id)), "{jobs:?}");
    s.finish_job(&told);
    wait_until("ready", || m.state.is_ready());
    drop(m);
    assert!(g.stays());
    g.retire();
}

/// Such a model that fails for another reason shows that one on Home, not the download it can do
/// without.
#[test]
fn a_model_that_failed_on_a_loaded_openvino_shows_its_own_cause() {
    if !alone("a_model_that_failed_on_a_loaded_openvino_shows_its_own_cause") {
        return;
    }
    let dir = TempDir::new("runner-own-cause");
    let mut config = waiting_for_openvino(&dir);
    config.models[0].classes = Some(dir.join("gone.yaml"));
    for (openvino, short) in [
        (true, "it did not load"),
        (false, "a download it needs is missing"),
    ] {
        let loaded = LoadedRuntimes {
            openvino,
            ort: None,
        };
        let on_start = move |_, _: &Process, _: &Config, _| Start::Fake(loaded);
        run_loop(config.clone(), &dir, on_start, move |user| {
            let state = || user.status()["models"][0]["state"].to_string();
            wait_until("failed", || state().contains("failed"));
            let home = user.ask(reqwest::Method::GET, "/");
            assert!(home.contains(short), "{short}: {home}");
        });
    }
}

/// A library that is there but does not load ends the first start, so that the process is started
/// again: what keeps it from loading may pass. A useless folder in the config changes nothing.
#[test]
fn a_runtime_that_does_not_load_ends_the_first_start() {
    if !alone_without_openvino("a_runtime_that_does_not_load_ends_the_first_start") {
        return;
    }
    // One folder for both: on Windows the process keeps the first one that has a library.
    let dir = TempDir::new("runner-first-broken");
    let mut config = config_in(&dir);
    crate::test_dirs::put_openvino(&dir.join(openvino().dest));
    for named in [None, Some(dir.join("gone"))] {
        config.openvino_dir = named;
        let e = first_start_error(&config, &dir);
        assert!(e.contains("OpenVINO Core::new failed"), "{e}");
    }
}

/// The same when ONNX Runtime is the one that is there.
#[cfg(feature = "onnxruntime")]
#[test]
fn an_onnxruntime_that_does_not_load_ends_the_first_start() {
    if !alone_without_openvino("an_onnxruntime_that_does_not_load_ends_the_first_start") {
        return;
    }
    let dir = TempDir::new("runner-first-broken-ort");
    let config = config_in(&dir);
    crate::test_dirs::put_onnxruntime(&dir.join("onnxruntime/cpu"));
    let e = first_start_error(&config, &dir);
    assert!(e.contains("loading ONNX Runtime from"), "{e}");
}

/// A refused folder counts as one with a library, here one without: an elevated server does not stay
/// up on what it must not load.
#[test]
fn a_refused_runtime_ends_the_first_start() {
    use crate::backend::load_guard::{Class, Elevation, tests as guard, with_test_policy};
    if !alone_without_openvino("a_refused_runtime_ends_the_first_start") {
        return;
    }
    let s = Service::new(|_| ());
    FAKE.set(Some(Box::new(|_, _, _| Start::Real)));
    let folder = s.dir.join(openvino().dest);
    std::fs::create_dir_all(&folder).unwrap();
    if !guard::open_up(&folder) {
        return;
    }
    let server = "blue-onyx-prism";
    let start = || s.try_start(NoRuntime::GoesOnIfNoneIsThere);
    let started = with_test_policy(server, Class::LoadsRuntime, Elevation::Administrator, start);
    let e = format!("{:#}", started.err().expect("refused"));
    assert!(e.contains(&format!("refused: `{server}`")), "{e}");
}

/// *Restart server*, or a restart for a runtime, with an `openvino_dir` in the file whose library
/// does not load: the config that ran before serves again, on its own runtime and with what was
/// saved since it started, a log level set right before the restart included. A useless
/// `onnxruntime_dir`, which both name, changes nothing about that. The flags of the command line stay
/// on all the while, and the refused file stays out although it lacks them.
#[test]
fn a_config_whose_runtime_does_not_load_leaves_the_previous_one_serving() {
    if !alone_without_openvino(
        "a_config_whose_runtime_does_not_load_leaves_the_previous_one_serving",
    ) {
        return;
    }
    for by_hand in [true, false] {
        let dir = TempDir::new("runner-bad-config");
        let mut config = waiting_for_openvino(&dir);
        config.onnxruntime_dir = Some(dir.join("gone"));
        let typed = [true, true];
        config.add_one_off_flags(typed);
        if by_hand {
            install(&dir, openvino());
        }
        let broken = dir.join("broken");
        crate::test_dirs::put_openvino(&broken);
        let bad = broken.clone();
        let on_start = move |n, _: &Process, c: &Config, no_runtime| {
            let expected = match n {
                1 => NoRuntime::GoesOnIfNoneIsThere,
                2 => NoRuntime::Fails,
                _ => NoRuntime::GoesOn,
            };
            assert_eq!(no_runtime, expected, "start {n}");
            assert_eq!(c.one_off_flags(), [true, true], "start {n}");
            assert_eq!(c.openvino_dir.as_ref(), (n == 2).then_some(&bad));
            if n == 3 {
                assert_eq!(c.request_timeout_secs, 7, "by hand: {by_hand}");
            }
            match n {
                2 => Start::Real,
                // OpenVINO is what it waits for.
                1 if !by_hand => Start::Fake(LoadedRuntimes {
                    openvino: false,
                    ort: Some(Flavor::Cpu),
                }),
                _ => WORKING,
            }
        };
        run_loop(StartConfig { config, typed }, &dir, on_start, move |user| {
            save_four(user);
            user.edit_by_hand(|file| file["openvino_dir"] = broken.to_str().unwrap().into());
            // The server has read it.
            user.ask(reqwest::Method::GET, "/v1/config");
            user.restarts_after(|| {
                user.ask(reqwest::Method::POST, "/v1/logs/level?level=debug");
                if by_hand {
                    user.press_restart();
                } else {
                    user.fetch_openvino();
                }
            });
            assert_eq!(user.starts(), 3, "by hand: {by_hand}");
            // After a restart for a runtime the folder still waits for *Restart server*.
            let kept = (!by_hand).then_some(broken);
            assert_eq!(user.store.snapshot().1.openvino_dir, kept);
            let now = user.store.snapshot().1;
            assert_eq!(now.request_timeout_secs, 7);
            assert_eq!(now.one_off_flags(), [true, true], "by hand: {by_hand}");
            assert_eq!(now.log_level, LogLevel::Debug, "by hand: {by_hand}");
            assert_eq!(user.log.level(), LogLevel::Debug);
            user.save(|c| c.save_image_max_age_days = 9);
            has_the_four(user);
            let folder = kept.map_or(serde_json::Value::Null, |k| k.to_str().unwrap().into());
            assert_eq!(user.file()["openvino_dir"], folder);
        });
    }
}

/// N120: a page asks while the previous config loads again. The server does not take the file over that
/// the restart failed with, unless that config was not to blame: no runtime loads for the previous one
/// either.
#[test]
fn a_poll_during_a_failed_restart_leaves_the_file_out() {
    if !alone_without_openvino("a_poll_during_a_failed_restart_leaves_the_file_out") {
        return;
    }
    for to_blame in [true, false] {
        let dir = TempDir::new("runner-poll-in-restart");
        let config = waiting_for_openvino(&dir);
        install(&dir, openvino());
        let broken = dir.join("broken");
        crate::test_dirs::put_openvino(&broken);
        let on_start = move |n, p: &Process, _: &Config, _| match n {
            2 => Start::Real,
            3 => {
                // What the poll does with the file.
                assert!(p.parts.config.check_disk().is_none(), "blame: {to_blame}");
                if to_blame { WORKING } else { FAKE_START }
            }
            _ => WORKING,
        };
        run_loop(config, &dir, on_start, move |user| {
            user.save(|c| c.request_timeout_secs = 7);
            user.restarts_after(|| {
                user.edit_by_hand(|file| file["openvino_dir"] = broken.to_str().unwrap().into());
                user.press_restart();
            });
            assert_eq!(user.starts(), 3, "blame: {to_blame}");
            let expected = (!to_blame).then_some(broken);
            wait_until("the right config in use", || {
                user.ask(reqwest::Method::GET, "/v1/config");
                user.store.snapshot().1.openvino_dir == expected
            });
        });
    }
}

/// N110: a run takes the log level and the time zone of its config, whatever the log had before: a run
/// of the service may follow one whose level was changed on the Logs page. Also a run that fails.
#[test]
fn a_run_sets_the_level_and_the_zone_of_its_config() {
    if !alone("a_run_sets_the_level_and_the_zone_of_its_config") {
        return;
    }
    let log = LogReloadHandle::detached(LogLevel::Info);
    log.set_level(LogLevel::Debug).unwrap();
    let config = Config {
        models: Vec::new(),
        timezone: "Asia/Tokyo".parse().unwrap(),
        ..Config::default()
    };
    let zone = config.timezone;
    let rt = build_runtime().unwrap();
    let path = PathBuf::from("/x/cfg.json");
    let stop = CancellationToken::new();
    run_server_with(&rt, config, path, log.clone(), stop, provisioner()).unwrap_err();
    assert_eq!((log.level(), crate::clock::zone()), (LogLevel::Info, zone));
}

/// N39: the first run of the service fails after it loaded a library. The next one, with another
/// `openvino_dir`, still has the first folder.
#[test]
fn a_run_that_fails_leaves_its_folder_to_the_next() {
    if !alone("a_run_that_fails_leaves_its_folder_to_the_next") {
        return;
    }
    let dir = TempDir::new("runner-folder-of-failed-run");
    let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (http, https) = (free(), free());
    let mut config = config_in(&dir);
    config.auto_download = false;
    config.bind_address = [127, 0, 0, 1].into();
    config.port = http.local_addr().unwrap().port();
    config.https_port = https.local_addr().unwrap().port();
    config.openvino_dir = Some("openvino-first".into());
    // Two models of one name: no registry starts.
    config.models.push(config.models[0].clone());
    let edited = Config {
        openvino_dir: Some("openvino-elsewhere".into()),
        ..config.clone()
    };
    crate::test_dirs::hold_a_library();
    let os = OsProcess::from(LogReloadHandle::detached(LogLevel::Info));
    let rt = build_runtime().unwrap();
    drop((http, https));
    let path = dir.join("config.json");
    let stop = CancellationToken::new();
    let ended = run_server_with(&rt, config, path, os.clone(), stop, provisioner());
    let e = format!("{:#}", ended.unwrap_err());
    assert!(e.contains("duplicate model name"), "{e}");
    os.note_folders(Some(&edited));
    assert_eq!(os.openvino_dir.get(), Some(&Some("openvino-first".into())));
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
}

/// *Restart server* keeps the config that runs when the file cannot be read: the one with every
/// save, not the one the generation started with.
#[test]
fn a_restart_with_a_damaged_config_file_keeps_what_was_saved() {
    if !alone("a_restart_with_a_damaged_config_file_keeps_what_was_saved") {
        return;
    }
    let dir = TempDir::new("runner-damaged-config");
    let config = waiting_for_openvino(&dir);
    install(&dir, openvino());
    run_loop(
        config,
        &dir,
        |_, _, _, _| WORKING,
        |user| {
            save_four(user);
            std::fs::write(user.dir.join("config.json"), "{ no").unwrap();
            user.restarts_after(|| user.press_restart());
            assert_eq!(user.starts(), 2);
            user.save(|c| c.save_image_max_age_days = 9);
            has_the_four(user);
        },
    );
}

/// `--log-level` wins at the start and is written to the file, so that it stays with *Restart
/// server*; a level written into the file later wins from then on.
#[test]
fn a_typed_log_level_counts_until_the_file_is_edited() {
    if !alone("a_typed_log_level_counts_until_the_file_is_edited") {
        return;
    }
    let dir = TempDir::new("runner-typed-level");
    install(&dir, openvino());
    waiting_for_openvino(&dir)
        .save(&dir.join("config.json"))
        .unwrap();
    let cli = crate::cli::Cli {
        config: Some(dir.join("config.json")),
        log_level: Some(LogLevel::Warn),
        ..Default::default()
    };
    let (config, _) = crate::cli::resolve_config(&cli).unwrap();
    assert_eq!(config.log_level, LogLevel::Warn);
    run_loop(
        config,
        &dir,
        |_, _, _, _| WORKING,
        |user| {
            assert_eq!(user.log.level(), LogLevel::Warn);
            assert_eq!(user.file()["log_level"], "warn");
            user.restarts_after(|| user.press_restart());
            assert_eq!(user.log.level(), LogLevel::Warn);
            user.edit_by_hand(|file| file["log_level"] = "debug".into());
            wait_until("applied", || user.log.level() == LogLevel::Debug);
            user.restarts_after(|| user.press_restart());
            assert_eq!(user.log.level(), LogLevel::Debug);
        },
    );
}

/// N109: reading the file for a restart applies nothing yet, since the generation may not start and
/// the previous config come back.
#[test]
fn a_reloaded_file_changes_neither_the_log_nor_the_zone() {
    if !alone("a_reloaded_file_changes_neither_the_log_nor_the_zone") {
        return;
    }
    let mut s = Service::new(|_| ());
    let log = LogReloadHandle::detached(LogLevel::Info);
    s.process.parts.log_reload = Some(log.clone());
    let running = s.process.parts.config.snapshot().1;
    let tokyo = "Asia/Tokyo".parse().unwrap();
    assert_ne!(crate::clock::zone(), tokyo);
    let edited = Config {
        log_level: LogLevel::Debug,
        timezone: tokyo,
        ..running.clone()
    };
    edited.save(&s.dir.join("config.json")).unwrap();
    let next = s.process.reload_config(&running);
    assert_eq!((next.log_level, next.timezone), (LogLevel::Debug, tokyo));
    assert_eq!(log.level(), running.log_level);
    assert_eq!(crate::clock::zone(), running.timezone);
}

/// The time zone of the file a restart reads applies with it, and so does the log level, also when the
/// server had not read the file before.
#[test]
fn a_restart_applies_the_zone_and_the_level_of_the_file() {
    if !alone("a_restart_applies_the_zone_and_the_level_of_the_file") {
        return;
    }
    let dir = TempDir::new("runner-zone");
    let config = waiting_for_openvino(&dir);
    install(&dir, openvino());
    run_loop(
        config,
        &dir,
        |_, _, _, _| WORKING,
        |user| {
            user.save(|c| c.request_timeout_secs = 7);
            // One at a time: neither may take the other along.
            user.restarts_after(|| {
                user.edit_by_hand(|file| file["timezone"] = "Asia/Tokyo".into());
                user.press_restart();
            });
            assert_eq!(crate::clock::zone(), "Asia/Tokyo".parse().unwrap());
            user.restarts_after(|| {
                user.edit_by_hand(|file| file["log_level"] = "debug".into());
                user.press_restart();
            });
            assert_eq!(user.log.level(), LogLevel::Debug);
        },
    );
}

/// N46: a level set on the Logs page while the server restarts. The restart has read the file from
/// before the save, and does not bring its level back.
#[test]
fn a_restart_does_not_undo_the_logs_page() {
    if !alone("a_restart_does_not_undo_the_logs_page") {
        return;
    }
    let dir = TempDir::new("runner-logs-page");
    let config = waiting_for_openvino(&dir);
    install(&dir, openvino());
    run_loop(
        config,
        &dir,
        |_, _, _, _| WORKING,
        |user| {
            user.save(|c| c.request_timeout_secs = 7);
            let (saving, at_the_write) = std::sync::mpsc::channel();
            let (go_on, wait) = std::sync::mpsc::channel::<()>();
            let wait = std::sync::Mutex::new(wait);
            user.store.set_write_hook(Some(Arc::new(move || {
                saving.send(()).unwrap();
                wait.lock_recover().recv_timeout(SOON).unwrap();
            })));
            user.restarts_after(|| {
                std::thread::scope(|s| {
                    s.spawn(|| user.ask(reqwest::Method::POST, "/v1/logs/level?level=debug"));
                    at_the_write.recv_timeout(SOON).unwrap();
                    user.press_restart();
                    // It has read the file: what follows is the new registry.
                    wait_until("building", || user.starts() == 2);
                    go_on.send(()).unwrap();
                });
            });
            assert_eq!(user.store.read().log_level, LogLevel::Debug);
            assert_eq!(user.log.level(), LogLevel::Debug);
        },
    );
}

/// S4: the flags of the command line stay on through an edit of the file by hand and *Restart
/// server*, no page asks for a restart because of them, and the file never gets them.
#[test]
fn typed_flags_stay_on_through_an_edit_and_a_restart() {
    if !alone("typed_flags_stay_on_through_an_edit_and_a_restart") {
        return;
    }
    let dir = TempDir::new("runner-typed-flags");
    let mut config = waiting_for_openvino(&dir);
    install(&dir, openvino());
    let typed = [true, true];
    config.add_one_off_flags(typed);
    let on_start = |n, _: &Process, c: &Config, _| {
        assert_eq!(c.one_off_flags(), [true, true], "start {n}");
        WORKING
    };
    run_loop(StartConfig { config, typed }, &dir, on_start, |user| {
        user.save(|c| c.request_timeout_secs = 7);
        let in_the_file = || {
            let file = user.file();
            assert_eq!(
                (&file["force_cpu"], &file["save_ref_image"]),
                (&false.into(), &false.into())
            );
        };
        in_the_file();
        user.edit_by_hand(|file| file["request_timeout_secs"] = 8.into());
        let now = || -> serde_json::Value {
            serde_json::from_str(&user.ask(reqwest::Method::GET, "/v1/config")).unwrap()
        };
        wait_until("read", || {
            now();
            user.store.read().request_timeout_secs == 8
        });
        assert_eq!(user.store.read().one_off_flags(), [true, true]);
        assert_eq!(now()["restartNeeded"], false);
        user.restarts_after(|| user.press_restart());
        assert_eq!(user.starts(), 2);
        assert_eq!(user.store.read().one_off_flags(), [true, true]);
        assert_eq!(now()["restartNeeded"], false);
        in_the_file();
        user.save(|c| c.request_timeout_secs = 9);
        in_the_file();
    });
}

/// The names of the models in `config`.
fn names(config: &Config) -> Vec<String> {
    config
        .models
        .iter()
        .map(ModelConfig::effective_name)
        .collect()
}

/// Put files for the default model into the data root `dir`, so that nothing is missing.
fn put_default_model(dir: &Path) {
    let models = dir.join("models");
    std::fs::create_dir(&models).unwrap();
    std::fs::write(models.join("IPcam-general.onnx"), b"fake").unwrap();
    std::fs::write(models.join("IPcam-general.yaml"), "names: [person]\n").unwrap();
}

/// Write the config file by hand, without models and with this timeout, and return its text once the
/// server has read it.
fn write_without_models(user: &User, timeout: u64) -> Vec<u8> {
    let mut file = user.file();
    file["models"] = serde_json::json!([]);
    file["request_timeout_secs"] = timeout.into();
    let text = serde_json::to_vec(&file).unwrap();
    std::fs::write(user.dir.join("config.json"), &text).unwrap();
    wait_until("read", || {
        user.ask(reqwest::Method::GET, "/v1/config");
        user.store.snapshot().1.request_timeout_secs == timeout
    });
    text
}

/// A config file without models, written by hand: the default model runs at once and after *Restart
/// server*, also when the file is gone by then, and stays when another key is edited. Nothing is
/// written until the next save.
#[test]
fn a_file_without_models_runs_the_default_one() {
    if !alone("a_file_without_models_runs_the_default_one") {
        return;
    }
    for missing in [false, true] {
        let dir = TempDir::new("runner-no-models");
        let mut config = waiting_for_openvino(&dir);
        config.device = "openvino:cpu".into();
        install(&dir, openvino());
        put_default_model(&dir);
        let on_start = |n, _: &Process, c: &Config, _| {
            let expected = if n == 1 { "m" } else { "IPcam-general" };
            assert_eq!(names(c), [expected], "start {n}");
            WORKING
        };
        run_loop(config, &dir, on_start, move |user| {
            let file = user.dir.join("config.json");
            let runs_the_default = |text: Option<Vec<u8>>| {
                user.ask(reqwest::Method::GET, "/v1/config");
                assert_eq!(names(&user.store.snapshot().1), ["IPcam-general"]);
                assert_eq!(std::fs::read(&file).ok(), text);
            };
            user.save(|c| c.request_timeout_secs = 6);
            let text = write_without_models(user, 7);
            runs_the_default(Some(text.clone()));
            if missing {
                std::fs::remove_file(&file).unwrap();
            }
            user.restarts_after(|| user.press_restart());
            assert_eq!(user.starts(), 2);
            runs_the_default((!missing).then_some(text));
            if !missing {
                runs_the_default(Some(write_without_models(user, 9)));
            }

            user.save(|c| c.request_timeout_secs = 8);
            assert_eq!(user.file()["models"][0]["name"], "IPcam-general");
            assert_eq!(user.file()["request_timeout_secs"], 8);
        });
    }
}

/// A restart that fails after a page removed the last model: what it goes back to gets the default
/// model, since a config without one does not start and the process would end.
#[test]
fn a_failed_restart_goes_back_also_where_no_model_ran() {
    if !alone_without_openvino("a_failed_restart_goes_back_also_where_no_model_ran") {
        return;
    }
    let dir = TempDir::new("runner-no-models-fails");
    let mut config = waiting_for_openvino(&dir);
    config.device = "openvino:cpu".into();
    install(&dir, openvino());
    // With something missing, a restart goes on without a runtime.
    put_default_model(&dir);
    crate::test_dirs::put_openvino(&dir.join(openvino().dest));
    let on_start = |n, _: &Process, c: &Config, _| {
        let expected = if n == 1 { "m" } else { "IPcam-general" };
        assert_eq!(names(c), [expected], "start {n}");
        if n == 2 { Start::Real } else { WORKING }
    };
    run_loop(config, &dir, on_start, |user| {
        user.save(|c| c.models.clear());
        assert!(user.store.snapshot().1.models.is_empty());
        let file = user.file();
        user.restarts_after(|| user.press_restart());
        assert_eq!(
            user.starts(),
            3,
            "the first, one that failed, the one before"
        );
        user.ask(reqwest::Method::GET, "/v1/config");
        assert_eq!(names(&user.store.snapshot().1), ["IPcam-general"]);
        assert_eq!(user.file(), file);
    });
}
