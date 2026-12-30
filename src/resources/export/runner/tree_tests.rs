//! Tests of [`super::SystemRunner`] on real process trees: stop, pause, timeout, helpers left
//! behind and the parent pipe.

use super::*;
use std::sync::Mutex;

/// A child that starts a grandchild, which ticks about once a second: one line on stdout, read
/// by the runner, and one more line in [`Self::file`], which outlives the runner's interest. The
/// file is watched by its size (no handle held, so no sharing rules: a second handle may not
/// read a file a Windows process has locked). The loop ends by itself after two minutes, so a
/// failing test leaves nothing running; no test lets it run that long.
struct Ticker {
    dir: PathBuf,
    file: PathBuf,
}

impl Ticker {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("bop-tree-{tag}-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(windows)]
        std::fs::write(
            dir.join("tick.cmd"),
            "@echo off\r\nfor /L %%i in (1,1,120) do (\r\n  echo tick\r\n  \
                 echo tick>>ticks.txt\r\n  ping -n 2 127.0.0.1 >NUL\r\n)\r\n",
        )
        .unwrap();
        // PIPE ignored: when the runner stops reading, only the kill may end the loop.
        #[cfg(unix)]
        std::fs::write(
            dir.join("tick.sh"),
            "trap '' PIPE\ni=0\nwhile [ $i -lt 120 ]; do\n  echo tick\n  \
                 echo tick >>ticks.txt\n  sleep 1\n  i=$((i+1))\ndone\n",
        )
        .unwrap();
        let file = dir.join("ticks.txt");
        Self { dir, file }
    }

    /// The tree: a shell that waits for a second shell, which runs the loop.
    fn cmd(&self, timeout: Duration) -> Cmd {
        #[cfg(windows)]
        let (program, args) = ("cmd", vec!["/C", "cmd", "/C", "tick.cmd"]);
        #[cfg(unix)]
        let (program, args) = ("/bin/sh", vec!["-c", "sh tick.sh & wait"]);
        Cmd {
            stage: Stage::Export,
            program: program.into(),
            args: args.iter().map(OsString::from).collect(),
            env: vec![],
            cwd: self.dir.clone(),
            timeout,
            low_priority: false,
        }
    }

    fn size(&self) -> u64 {
        std::fs::metadata(&self.file).map_or(0, |m| m.len())
    }

    /// Assert that the file stops growing: quiet for several ticks, within a long bound (a
    /// surviving ticker never gets there).
    fn assert_stops(&self, what: &str) {
        let quiet = Duration::from_secs(4);
        let until = Instant::now() + Duration::from_secs(45);
        let (mut last, mut since) = (self.size(), Instant::now());
        while since.elapsed() < quiet {
            assert!(
                Instant::now() < until,
                "{what}: the grandchild kept ticking"
            );
            std::thread::sleep(Duration::from_millis(100));
            let now = self.size();
            if now != last {
                (last, since) = (now, Instant::now());
            }
        }
    }
}

impl Drop for Ticker {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// A [`SystemRunner::run_pausable`] on its own thread, with its flags and the output lines.
struct Running {
    lines: Arc<Mutex<Vec<String>>>,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    worker: std::thread::JoinHandle<Result<()>>,
}

impl Running {
    fn start(cmd: Cmd) -> Self {
        let lines = Arc::new(Mutex::new(Vec::new()));
        let cancel = Arc::new(AtomicBool::new(false));
        let pause = Arc::new(AtomicBool::new(false));
        let worker = {
            let (lines, cancel, pause) = (lines.clone(), cancel.clone(), pause.clone());
            std::thread::spawn(move || {
                SystemRunner.run_pausable(
                    &cmd,
                    &mut |l| lines.lock().unwrap().push(l.to_string()),
                    &cancel,
                    &pause,
                )
            })
        };
        Self {
            lines,
            cancel,
            pause,
            worker,
        }
    }

    fn count(&self) -> usize {
        self.lines.lock().unwrap().len()
    }

    /// Wait for `n` lines. A failure here is a tree that does not run, whatever it says of the
    /// flags.
    fn wait_for(&self, n: usize) {
        let until = Instant::now() + Duration::from_secs(60);
        while self.count() < n {
            assert!(
                Instant::now() < until && !self.worker.is_finished(),
                "{} of {n} lines; finished: {}",
                self.count(),
                self.worker.is_finished()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// Set the pause and wait until the tree is quiet (longer than a tick, the lines in flight
    /// in). Returns the lines and the file's size from then on.
    fn pause(&self, t: &Ticker) -> (usize, u64) {
        self.pause.store(true, Ordering::Relaxed);
        let until = Instant::now() + Duration::from_secs(45);
        let mut last = (self.count(), t.size());
        let mut since = Instant::now();
        while since.elapsed() < Duration::from_secs(2) {
            assert!(Instant::now() < until, "the tree kept ticking when paused");
            std::thread::sleep(Duration::from_millis(50));
            let now = (self.count(), t.size());
            if now != last {
                (last, since) = (now, Instant::now());
            }
        }
        last
    }

    /// The runner's result. A runner that never returns fails here rather than hanging the
    /// test binary.
    fn finish(self) -> Result<()> {
        let until = Instant::now() + Duration::from_secs(120);
        while !self.worker.is_finished() {
            assert!(Instant::now() < until, "the runner did not return");
            std::thread::sleep(Duration::from_millis(20));
        }
        self.worker.join().unwrap()
    }
}

#[test]
fn a_cancel_stops_the_whole_tree() {
    let t = Ticker::new("cancel");
    let run = Running::start(t.cmd(Duration::from_secs(600)));
    run.wait_for(2);
    run.cancel.store(true, Ordering::Relaxed);
    let e = run.finish().unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    t.assert_stops("cancel");
}

#[test]
fn a_timeout_stops_the_whole_tree() {
    let t = Ticker::new("timeout");
    let run = Running::start(t.cmd(Duration::from_secs(3)));
    let e = run.finish().unwrap_err();
    assert!(format!("{e:#}").contains("timed out"), "{e:#}");
    t.assert_stops("timeout");
}

#[test]
fn a_pause_holds_the_whole_tree_and_a_resume_continues_it() {
    let t = Ticker::new("pause");
    let run = Running::start(t.cmd(Duration::from_secs(600)));
    run.wait_for(2);
    let (lines, size) = run.pause(&t);
    // Several ticks' worth of silence: the grandchild does the ticking.
    std::thread::sleep(Duration::from_secs(4));
    assert_eq!(run.count(), lines, "output while paused");
    assert_eq!(t.size(), size, "the grandchild ran while paused");
    run.pause.store(false, Ordering::Relaxed);
    run.wait_for(lines + 2);
    assert!(t.size() > size, "no tick after the resume");
    // Paused again, a cancel still reaches the tree, and nothing it held comes back to life.
    run.pause(&t);
    run.cancel.store(true, Ordering::Relaxed);
    let e = run.finish().unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    t.assert_stops("cancel while paused");
}

/// The pause alone outlasts the child's `TIMEOUT`, yet the child goes on after it, and the runner
/// still times it out once it has used up the rest.
#[test]
fn paused_time_does_not_count_toward_the_timeout() {
    const TIMEOUT: Duration = Duration::from_secs(15);
    let t = Ticker::new("paused-timeout");
    let run = Running::start(t.cmd(TIMEOUT));
    run.wait_for(1);
    let (lines, _) = run.pause(&t);
    std::thread::sleep(TIMEOUT + Duration::from_secs(1));
    if run.worker.is_finished() {
        let why = run.finish().map_err(|e| format!("{e:#}"));
        panic!("the runner ended during the pause: {why:?}");
    }
    run.pause.store(false, Ordering::Relaxed);
    // Had the deadline stayed, the first poll after the resume would end the child.
    run.wait_for(lines + 3);
    let e = run.finish().unwrap_err();
    assert!(format!("{e:#}").contains("timed out"), "{e:#}");
    t.assert_stops("timeout after a pause");
}

/// Entered while paused, the child does not start until the pause clears; a cancel while it
/// waits returns without starting it.
#[test]
fn nothing_starts_during_a_pause() {
    let t = Ticker::new("entered-paused");
    let pause = Arc::new(AtomicBool::new(true));
    let cancel = Arc::new(AtomicBool::new(false));
    let worker = {
        let (pause, cancel) = (pause.clone(), cancel.clone());
        let cmd = t.cmd(Duration::from_secs(600));
        std::thread::spawn(move || SystemRunner.run_pausable(&cmd, &mut |_| {}, &cancel, &pause))
    };
    std::thread::sleep(POLL * 5);
    assert_eq!(t.size(), 0, "started during the pause");
    assert!(!worker.is_finished());
    cancel.store(true, Ordering::Relaxed);
    let e = worker.join().unwrap().unwrap_err();
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    assert_eq!(t.size(), 0);
}

/// A helper that outlives a successful child, holding the output pipes, is stopped after the
/// grace period: the run ends long before the helper would, and well before its timeout.
#[test]
fn a_helper_left_behind_is_stopped() {
    let t = Ticker::new("orphan");
    const TIMEOUT: Duration = Duration::from_secs(600);
    #[cfg(windows)]
    let args = ["/C", "start", "/B", "cmd", "/C", "tick.cmd"];
    #[cfg(unix)]
    let args = ["-c", "sh tick.sh & exit 0"];
    let mut cmd = t.cmd(TIMEOUT);
    cmd.args = args.iter().map(OsString::from).collect();
    let run = Running::start(cmd);
    run.finish().unwrap();
    t.assert_stops("a helper left behind");
}

#[test]
fn record_root_is_the_parent_of_the_tools_folder() {
    let root = Path::new("/data/root");
    assert_eq!(
        record_root(&root.join("tools/uv/uv")),
        Some(root.to_path_buf())
    );
    assert_eq!(
        record_root(&root.join("tools/export-env/bin/python")),
        Some(root.to_path_buf())
    );
    // The nearest `tools` above the program counts, not one in the data root's own path.
    assert_eq!(
        record_root(Path::new("/home/u/tools/bop/tools/train-env/bin/python")),
        Some(PathBuf::from("/home/u/tools/bop"))
    );
    assert_eq!(record_root(Path::new("/bin/sh")), None);
    assert_eq!(record_root(Path::new("tools")), None);
}

/// A shell command as a [`Cmd`] in `dir`.
#[cfg(unix)]
fn sh_cmd(dir: &Path, script: &str) -> Cmd {
    Cmd {
        stage: Stage::Export,
        program: "/bin/sh".into(),
        args: vec!["-c".into(), script.into()],
        env: vec![],
        cwd: dir.to_path_buf(),
        timeout: Duration::from_secs(120),
        low_priority: false,
    }
}

/// Whether `pid` is gone (or a zombie) within 15 s.
#[cfg(unix)]
fn gone(pid: u32) -> bool {
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        let out = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        let stat = String::from_utf8_lossy(&out.stdout).trim().to_string();
        if stat.is_empty() || stat.starts_with('Z') {
            return true;
        }
        if Instant::now() > until {
            return false;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The first line of the tree's stdout (a pid the script echoes).
#[cfg(unix)]
fn first_line(tree: &mut Tree) -> String {
    use std::io::BufRead as _;
    let out = tree.child.stdout.take().unwrap();
    let mut line = String::new();
    std::io::BufReader::new(out).read_line(&mut line).unwrap();
    line.trim().to_string()
}

/// The parent watch (RA resources-1): the child's stdin is a pipe nothing writes to, it is
/// told so by `BOP_PARENT_PIPE=1`, and a child waiting on it (the scripts' watcher; here a
/// shell `cat`) sees EOF exactly when the write end closes, as it does when the service dies.
#[cfg(unix)]
#[test]
fn the_parent_pipe_ends_a_child_that_watches_it() {
    let t = Ticker::new("pipe");
    let mut tree = Tree::spawn(&sh_cmd(
        &t.dir,
        "[ \"$BOP_PARENT_PIPE\" = 1 ] || exit 9; cat >/dev/null; exit 7",
    ))
    .unwrap();
    std::thread::sleep(Duration::from_millis(500));
    assert!(
        tree.child.try_wait().unwrap().is_none(),
        "the child did not wait on its stdin"
    );
    tree.close_parent_pipe();
    let until = Instant::now() + Duration::from_secs(15);
    let status = loop {
        if let Some(s) = tree.child.try_wait().unwrap() {
            tree.exited();
            break s;
        }
        assert!(Instant::now() < until, "EOF never reached the child");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(status.code(), Some(7), "{status}");
}

/// Every child is told to load no yt-dlp plugins, whatever its command's environment says.
#[cfg(unix)]
#[test]
fn children_load_no_yt_dlp_plugins() {
    let t = Ticker::new("plugins");
    let mut cmd = sh_cmd(&t.dir, "echo \"plugins off: $YTDLP_NO_PLUGINS\"");
    cmd.env = vec![("YTDLP_NO_PLUGINS".into(), "".into())];
    let mut tree = Tree::spawn(&cmd).unwrap();
    assert_eq!(first_line(&mut tree), "plugins off: 1");
    tree.child.wait().unwrap();
    tree.exited();
}

/// The same through the real script watcher: `watch_parent()` of each script, started with
/// `BOP_PARENT_PIPE=1`, ends the process (and its group) once the pipe closes.
#[cfg(unix)]
#[test]
fn the_scripts_exit_when_the_parent_pipe_closes() {
    let Some(python) = crate::training::progress::test_python::python3(
        "the_scripts_exit_when_the_parent_pipe_closes",
    ) else {
        return;
    };
    let t = Ticker::new("py-pipe");
    let scripts = concat!(env!("CARGO_MANIFEST_DIR"), "/scripts");
    for name in ["export_model", "train_model", "autolabel", "import_footage"] {
        // A grandchild in the script's group: it must die with it.
        let code = format!(
            "import importlib.util, subprocess, sys, time\n\
                 spec = importlib.util.spec_from_file_location('m', '{scripts}/{name}.py')\n\
                 m = importlib.util.module_from_spec(spec)\n\
                 spec.loader.exec_module(m)\n\
                 kid = subprocess.Popen(['sleep', '60'], stdin=subprocess.DEVNULL)\n\
                 print(kid.pid, flush=True)\n\
                 m.watch_parent()\n\
                 time.sleep(60)\n"
        );
        let cmd = Cmd {
            program: python.into(),
            args: vec!["-I".into(), "-c".into(), code.into()],
            ..sh_cmd(&t.dir, "")
        };
        let mut tree = Tree::spawn(&cmd).unwrap();
        let kid: u32 = first_line(&mut tree)
            .parse()
            .unwrap_or_else(|e| panic!("{name}: no pid line ({e})"));
        std::thread::sleep(Duration::from_millis(300));
        assert!(
            tree.child.try_wait().unwrap().is_none(),
            "{name} exited early"
        );
        let t0 = Instant::now();
        tree.close_parent_pipe();
        let until = Instant::now() + Duration::from_secs(20);
        while tree.child.try_wait().unwrap().is_none() {
            assert!(Instant::now() < until, "{name} kept running");
            std::thread::sleep(Duration::from_millis(20));
        }
        tree.exited();
        // The pipe, not the 2 s parent poll (the parent never changed here).
        assert!(
            t0.elapsed() < Duration::from_secs(10),
            "{name}: {:?}",
            t0.elapsed()
        );
        assert!(gone(kid), "{name}: its child {kid} survived");
    }
}

/// RA resources-1 (+extra): a tree dropped before its child was reaped is killed with its
/// whole group, also when it is paused.
#[cfg(unix)]
#[test]
fn dropping_a_running_or_paused_tree_kills_its_group() {
    let t = Ticker::new("drop");
    for paused in [false, true] {
        let mut tree = Tree::spawn(&sh_cmd(&t.dir, "sleep 60 & echo $!; wait")).unwrap();
        let leader = tree.child.id();
        let kid: u32 = first_line(&mut tree).parse().unwrap();
        assert!(LIVE.lock_recover().contains(&leader));
        if paused {
            tree.suspend();
            assert!(tree.stopped);
        }
        drop(tree);
        assert!(
            gone(kid),
            "paused={paused}: grandchild {kid} survived the drop"
        );
        assert!(
            gone(leader),
            "paused={paused}: leader {leader} survived the drop"
        );
        assert!(!LIVE.lock_recover().contains(&leader));
    }
}

/// A child under `<root>/tools/` is in `<root>/.children.json` while it runs and gone after.
#[cfg(unix)]
#[test]
fn a_running_child_is_recorded_until_it_is_reaped() {
    let t = Ticker::new("record");
    let tools = t.dir.join(TOOLS_DIR);
    std::fs::create_dir_all(&tools).unwrap();
    let sh = tools.join("sh");
    std::os::unix::fs::symlink("/bin/sh", &sh).unwrap();
    let reg = crate::children::Registry::new(&t.dir);
    let cmd = Cmd {
        program: sh,
        ..sh_cmd(&t.dir, "sleep 2")
    };
    let run =
        std::thread::spawn(move || SystemRunner.run(&cmd, &mut |_| {}, &AtomicBool::new(false)));
    let until = Instant::now() + Duration::from_secs(20);
    let entry = loop {
        if let Some(e) = reg.entries().unwrap().into_iter().next() {
            break e;
        }
        assert!(Instant::now() < until, "never recorded");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert_eq!(entry.kind, "sh");
    assert_eq!(entry.owner_pid, std::process::id());
    run.join().unwrap().unwrap();
    assert!(
        reg.entries().unwrap().is_empty(),
        "still listed after the reap"
    );
}

/// RA resources-8: a helper that left the tree's process group and holds the output pipes
/// does not hang the runner: it stops waiting after the bounded drain.
#[cfg(unix)]
#[test]
fn a_helper_outside_the_group_does_not_hang_the_runner() {
    let t = Ticker::new("escaped");
    // `set -m` in bash: the background job gets a process group of its own (dash, Ubuntu's
    // `/bin/sh`, only warns without a terminal and keeps the job in the group).
    let cmd = sh_cmd(&t.dir, "bash -c 'set -m; sleep 60 & echo $!; exit 0'");
    let mut lines = Vec::new();
    let t0 = Instant::now();
    SystemRunner
        .run(
            &cmd,
            &mut |l| lines.push(l.to_string()),
            &AtomicBool::new(false),
        )
        .unwrap();
    let took = t0.elapsed();
    let helper: u32 = lines
        .iter()
        .find_map(|l| l.trim().parse().ok())
        .unwrap_or_else(|| panic!("no helper pid in {lines:?}"));
    let _ = crate::backend::process::kill_pid(helper);
    assert!(took < Duration::from_secs(30), "{took:?}");
    assert!(took >= ORPHAN_GRACE + DRAIN_AFTER_KILL, "{took:?}");
}

/// The drain after the exit honours a cancel too: set once the child has exited, while the
/// escaped helper still holds the pipes, it ends the run before the orphan grace.
#[cfg(unix)]
#[test]
fn a_cancel_ends_the_drain() {
    let t = Ticker::new("drain-cancel");
    let cmd = sh_cmd(&t.dir, "bash -c 'set -m; sleep 60 & echo $!; exit 0'");
    let cancel = Arc::new(AtomicBool::new(false));
    let setter = {
        let cancel = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(800));
            cancel.store(true, Ordering::Relaxed);
        })
    };
    let mut lines = Vec::new();
    let t0 = Instant::now();
    let e = SystemRunner
        .run(&cmd, &mut |l| lines.push(l.to_string()), &cancel)
        .unwrap_err();
    setter.join().unwrap();
    let helper: u32 = lines
        .iter()
        .find_map(|l| l.trim().parse().ok())
        .unwrap_or_else(|| panic!("no helper pid in {lines:?}"));
    let _ = crate::backend::process::kill_pid(helper);
    assert!(e.downcast_ref::<Cancelled>().is_some(), "{e:#}");
    assert!(
        t0.elapsed() < ORPHAN_GRACE + Duration::from_millis(500),
        "{:?}",
        t0.elapsed()
    );
}
