//! When a runtime that got installed starts a new generation, and when it must not: real
//! generations ([`Process::build_generation`], once the whole run loop) on the fake runtime.
//!
//! Nothing is downloaded. The test holds the download lock, so a queued job waits; it then puts
//! the install in place by hand and lets go, and the download thread finds the job done and
//! reports it like any other.

use super::*;
use crate::config::ModelConfig;
use crate::registry::LoadedRuntimes;
use crate::resources::actions;
use crate::resources::catalog::Flavor;
use crate::resources::catalog::{self, Platform, Resource};
use crate::resources::manager::{self, DownloadLock, Event, Manifest};
use crate::resources::provision::ProvisionOptions;
use crate::resources::provision::tests::plan_with;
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
/// whether it restores the previous one.
type OnStart = Box<dyn Fn(&Process, &Config, bool) -> Start>;

/// None of the fake's runtimes counts as loaded, as when the installed libraries do not load.
const FAKE_START: Start = Start::Fake(LoadedRuntimes {
    openvino: false,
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
    restoring: bool,
) -> Option<ModelRegistry> {
    FAKE.with_borrow(|on_start| {
        let Start::Fake(loaded) = on_start.as_ref()?(process, config, restoring) else {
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
    std::fs::create_dir_all(dir).unwrap();
    let manifest = Manifest {
        id: res.id.into(),
        version: version.into(),
        sha256: Vec::new(),
        files: Vec::new(),
    };
    let text = serde_json::to_vec(&manifest).unwrap();
    std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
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
            let res = need.resource;
            install_as(&dir.join(res.dest), res, res.version);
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
        let process = Process::new(
            &config,
            dir.join("config.json"),
            LogReloadHandle::detached(crate::config::LogLevel::Info),
            Arc::new(provisioner()),
            Instant::now(),
            config.port,
        );
        Self {
            process,
            shutdown: CancellationToken::new(),
            downloads: Some(DownloadLock::try_acquire(&dir).unwrap().unwrap()),
            dir,
        }
    }

    /// The next generation, from the live config.
    fn start(&self) -> Built {
        self.try_start(false).unwrap()
    }

    fn try_start(&self, restoring: bool) -> Result<Built> {
        let config = self.process.parts.config.snapshot().1;
        self.process
            .build_generation(&config, &self.shutdown, None, None, restoring)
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
        let res = openvino();
        install_as(&self.dir.join(res.dest), res, res.version);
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

/// Between `queue_needs` and `prepare` of a config change: the event finds a plan that knows
/// nothing of the runtime, and the new plan finds nothing missing.
#[test]
fn a_download_that_ends_before_the_new_plan_is_loaded() {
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

/// An event that no longer says anything new, for a generation that had the runtime at its start.
#[test]
fn a_runtime_there_at_the_start_restarts_nothing() {
    let s = Service::new(|c| c.models[0].enabled = true);
    s.install_by_hand();
    let g = s.start();
    s.tell_installed(openvino());
    assert!(g.stays());
    g.retire();
}

/// The model runs on the old version; the new one waits beside it for the next process.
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
    let t = Instant::now();
    while !m.state.is_ready() {
        assert!(t.elapsed() < SOON, "{:?}", m.state.get());
        std::thread::sleep(Duration::from_millis(5));
    }
    let told = s.process.provisioner.subscribe();
    g.press_download();
    install_as(&manager::pending_dir(&dir).unwrap(), res, res.version);
    s.finish_job(&told);
    assert!(g.stays());
    drop(m);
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
    install_as(&s.dir.join(flavor.dest), flavor, flavor.version);
    s.tell_installed(flavor);
    assert!(g.stays(), "no CUDA without the libraries");
    install_as(&s.dir.join(libs.dest), libs, libs.version);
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
            install_as(&s.dir.join(res.dest), res, res.version);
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

/// Whether this is the process of its own that a test needs that loads real libraries or runs the
/// loop (`runtime_tests::<name>`). No system-wide OpenVINO may serve there.
fn alone(name: &str) -> bool {
    let alone = crate::test_dirs::in_own_process(&format!("runner::runtime_tests::{name}"));
    if alone {
        assert_eq!(openvino_sys::library::find(), None);
    }
    alone
}

/// OpenVINO is installed but has no library, and there is no other runtime.
#[test]
fn only_a_generation_that_restores_starts_without_a_runtime() {
    if !alone("only_a_generation_that_restores_starts_without_a_runtime") {
        return;
    }
    let s = Service::new(|c| c.models[0].enabled = true);
    FAKE.set(Some(Box::new(|_, _, _| Start::Real)));
    s.install_by_hand();
    let e = s.try_start(false).err().expect("a first attempt is strict");
    assert!(format!("{e:#}").contains("OpenVINO"), "{e:#}");
    let g = s.try_start(true).unwrap();
    let m = g.next.registry.by_name("m").unwrap();
    wait_until("failed", || matches!(m.state.get(), ModelState::Failed(_)));
    let why = m.state.describe();
    assert!(why.contains("OpenVINO"), "{why}");
    drop(m);
    assert!(g.stays());
    g.retire();
}

fn wait_until(what: &str, done: impl Fn() -> bool) {
    let t = Instant::now();
    while !done() {
        assert!(t.elapsed() < SOON, "not {what}");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// `config_in(dir)` on two free ports.
fn served_config_in(dir: &Path) -> Config {
    let free = || std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let (http, https) = (free(), free());
    Config {
        bind_address: [127, 0, 0, 1].into(),
        port: http.local_addr().unwrap().port(),
        https_port: https.local_addr().unwrap().port(),
        ..config_in(dir)
    }
}

/// The parts of a run its user works with.
type Parts = (Arc<crate::config_store::ConfigStore>, Arc<Provisioner>);

/// Run the whole loop until `user`, on a thread of its own, returns. `on_start` is told the number
/// of each start.
fn run_loop(
    config: Config,
    dir: &Path,
    on_start: impl Fn(usize, &Process, &Config, bool) -> Start + 'static,
    user: impl FnOnce(Parts, &dyn Fn() -> usize) + Send + 'static,
) {
    let starts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let count = starts.clone();
    let (tx, parts) = std::sync::mpsc::channel();
    FAKE.set(Some(Box::new(move |p, c, restoring| {
        let n = count.fetch_add(1, Ordering::SeqCst) + 1;
        if n == 1 {
            tx.send((p.parts.config.clone(), p.provisioner.clone()))
                .unwrap();
        }
        on_start(n, p, c, restoring)
    })));
    let shutdown = CancellationToken::new();
    let stop = shutdown.clone();
    let user = std::thread::spawn(move || {
        let _stop = stop.drop_guard();
        let parts = parts.recv_timeout(SOON).unwrap();
        user(parts, &|| starts.load(Ordering::SeqCst));
    });
    let rt = build_runtime().unwrap();
    let ended = run_server_with(
        &rt,
        config,
        dir.join("config.json"),
        LogReloadHandle::detached(crate::config::LogLevel::Info),
        shutdown,
        provisioner(),
    );
    rt.shutdown_timeout(RUNTIME_SHUTDOWN_GRACE);
    user.join().unwrap();
    ended.unwrap();
    FAKE.set(None);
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
    let config = served_config_in(&dir);
    let root = dir.to_path_buf();
    let install = move |res: &Resource| install_as(&root.join(res.dest), res, res.version);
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
    let by_hand = install.clone();
    let on_start = move |n, p: &Process, _: &Config, _| {
        if n == 2 {
            by_hand(flavor);
            let to_ort = |c: &mut Config| {
                c.models[0].device = Some("ort:cpu".into());
                Ok(())
            };
            p.parts.config.update("test", to_ort).unwrap();
        }
        FAKE_START
    };
    run_loop(config, &dir, on_start, move |(store, _), starts| {
        // It needs nothing, so it stays.
        std::thread::sleep(Duration::from_millis(200));
        assert_eq!(starts(), 1);
        install(openvino());
        let switch_on = |c: &mut Config| {
            c.models[0].enabled = true;
            Ok(())
        };
        store.update("test", switch_on).unwrap();
        wait_until("at the third generation", || starts() >= 3);
        std::thread::sleep(Duration::from_millis(500));
        assert_eq!(starts(), 3);
    });
}

/// A runtime a model waits for is installed, but its library does not load, and there is no other:
/// the server goes on without one and tries no more. What was saved before stays.
#[test]
fn a_runtime_that_does_not_load_ends_no_server() {
    if !alone("a_runtime_that_does_not_load_ends_no_server") {
        return;
    }
    let dir = TempDir::new("runner-broken-runtime");
    let mut config = served_config_in(&dir);
    install_the_rest(&config, &dir);
    config.auto_download = false;
    config.models[0].enabled = true;
    let status = format!("http://127.0.0.1:{}/v1/status", config.port);
    let root = dir.to_path_buf();
    let on_start = |n, _: &Process, _: &Config, restoring| {
        assert_eq!(restoring, n == 3);
        if n == 1 { FAKE_START } else { Start::Real }
    };
    run_loop(
        config,
        &dir,
        on_start,
        move |(store, provisioner), starts| {
            let save = |c: &mut Config| {
                c.save_image_max_mb = 123;
                Ok(())
            };
            store.update("test", save).unwrap();
            let before = store.generation();
            let res = openvino();
            install_as(&root.join(res.dest), res, res.version);
            tell_installed(&provisioner, res, &root);
            wait_until("serving again", || store.generation() > before);
            std::thread::sleep(Duration::from_millis(500));
            assert_eq!(
                starts(),
                3,
                "the first, the failed one, the one without a runtime"
            );
            assert_eq!(store.snapshot().1.save_image_max_mb, 123);
            let answer = build_runtime().unwrap().block_on(async {
                let r = reqwest::get(status).await.unwrap();
                r.json::<serde_json::Value>().await.unwrap()
            });
            assert_eq!(answer["models"][0]["state"], "failed", "{answer}");
        },
    );
}

/// *Restart server*, or a restart for a runtime, with a mistyped `openvino_dir`: the config that
/// ran before serves again, on its own runtime.
#[test]
fn a_config_whose_runtime_does_not_load_is_not_kept() {
    if !alone("a_config_whose_runtime_does_not_load_is_not_kept") {
        return;
    }
    for by_hand in [true, false] {
        let dir = TempDir::new("runner-bad-config");
        let mut config = served_config_in(&dir);
        install_the_rest(&config, &dir);
        config.auto_download = false;
        config.models[0].enabled = true;
        let res = openvino();
        if by_hand {
            install_as(&dir.join(res.dest), res, res.version);
        }
        let mistyped = dir.join("mistyped");
        let bad = mistyped.clone();
        let on_start = move |n, _: &Process, c: &Config, restoring| {
            assert_eq!(restoring, n == 3);
            assert_eq!(c.openvino_dir.as_ref(), (n == 2).then_some(&bad));
            if n == 2 { Start::Real } else { FAKE_START }
        };
        let (root, served) = (dir.to_path_buf(), config.clone());
        run_loop(
            config,
            &dir,
            on_start,
            move |(store, provisioner), starts| {
                let mistype = |c: &mut Config| {
                    c.openvino_dir = Some(mistyped.clone());
                    Ok(())
                };
                let before = store.generation();
                store.update("test", mistype).unwrap();
                if by_hand {
                    press_restart(&served);
                } else {
                    install_as(&root.join(res.dest), res, res.version);
                    tell_installed(&provisioner, res, &root);
                }
                wait_until("serving again", || store.generation() > before);
                std::thread::sleep(Duration::from_millis(200));
                assert_eq!(starts(), 3, "by hand: {by_hand}");
                // After a restart for a runtime the folder still waits for *Restart server*.
                let kept = (!by_hand).then_some(mistyped);
                assert_eq!(store.snapshot().1.openvino_dir, kept);
            },
        );
    }
}

/// `POST /config/restart` as a script sends it.
fn press_restart(config: &Config) {
    let cert = crate::tls::cert_path(config);
    let token = crate::admin_token::path(config);
    wait_until("listening", || cert.is_file() && token.is_file());
    let token = crate::admin_token::for_command(config, false).unwrap();
    let headers = crate::tls::bearer_header(token.reveal()).unwrap();
    let url = format!("https://127.0.0.1:{}/config/restart", config.https_port);
    let client = crate::tls::pinned_client(&cert)
        .unwrap()
        .default_headers(headers);
    build_runtime().unwrap().block_on(async {
        let client = client.build().unwrap();
        let t = Instant::now();
        loop {
            match client.post(&url).send().await {
                Ok(r) => break assert!(r.status().is_success(), "{r:?}"),
                Err(e) => assert!(t.elapsed() < SOON, "{e}"),
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    });
}
