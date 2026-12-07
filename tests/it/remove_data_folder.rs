//! The uninstall's data folder delete, `blue-onyx-prism-service.exe --remove-data-folder <folder>`
//! (`REMOVEDATA=1`; audit S1c H1). The data folder lets the service's account rename and create
//! anything in it, so while setup deletes it as SYSTEM a process of that account could turn a
//! subfolder into a link to another folder. These tests race that without administrator rights:
//! `packaging/windows/junction-racer.ps1 -RacerFlip` turns every empty folder named `v*` in the
//! folder into a mount point to a canary folder outside it and back, over and over, while the
//! delete runs.
//!
//! - `rd /s /q`, which the MSI used before, checks an entry, then opens it by path, so a folder
//!   that became a mount point in between is entered and the canary's files are deleted. Here
//!   that is only reported (10 runs; a slow machine may never lose the race, which says nothing
//!   about the exe); smoke-test round 5 requires it.
//! - The service exe, whose delete opens every entry by handle relative to its parent and never
//!   follows a link (`std::fs::remove_dir_all`), must leave the canary whole and the folder gone
//!   on every run: at the top level and one level down, for a mount point to a drive path and to
//!   a `\\?\Volume{...}\` path (what a volume mount point is). Directory symbolic links (which
//!   need the right to make one) and junctions already in the folder are deleted as links.
//!
//! The elevated case (an account with fewer rights racing a delete run by an administrator, the
//! canary writable only by administrators) is in `packaging/windows/smoke-test.ps1` round 5.
//! Windows only; the temp folder must be on NTFS (reparse points).
#![cfg(windows)]
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use crate::common;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

/// One race at a time: each racer keeps a core busy, and two at once on a small CI runner could
/// slow the other's delete and race (and other timing-sensitive tests in this binary).
fn one_race() -> std::sync::MutexGuard<'static, ()> {
    static RACE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    RACE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Files in the folder deleted first, and the folders the racer turns.
const FILES: usize = 500;
const VICTIMS: usize = 50;

fn system32(name: &str) -> PathBuf {
    let root = std::env::var_os("SystemRoot").expect("SystemRoot");
    Path::new(&root).join("System32").join(name)
}

fn service_exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_blue-onyx-prism-service"))
}

fn cmd(line: &str) -> Output {
    Command::new(system32("cmd.exe"))
        .raw_arg(format!("/d /c {line}"))
        .output()
        .expect("run cmd.exe")
}

/// `target` as a `\\?\Volume{...}\` path: `mountvol <drive> /L` names the volume.
fn volume_path(target: &Path) -> String {
    let text = target.to_str().unwrap();
    let out = Command::new(system32("mountvol.exe"))
        .args([&text[..3], "/L"])
        .output()
        .expect("run mountvol.exe");
    let volume = String::from_utf8_lossy(&out.stdout).trim().to_string();
    assert!(
        volume.starts_with(r"\\?\Volume{") && volume.ends_with('\\'),
        "mountvol {} /L gave {volume:?}",
        &text[..3]
    );
    format!("{volume}{}", &text[3..])
}

/// junction-racer.ps1 in its flip mode, as this account.
struct Racer {
    child: Child,
    stop: PathBuf,
    log: PathBuf,
}

impl Racer {
    fn start(root: &Path, target: &str, work: &Path) -> Racer {
        std::fs::create_dir_all(work).unwrap();
        let script =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("packaging/windows/junction-racer.ps1");
        let (log, stop, ready) = (
            work.join("racer.log"),
            work.join("stop"),
            work.join("ready"),
        );
        // A PSModulePath inherited from pwsh 7 makes Windows PowerShell load PowerShell 7's
        // modules, which fail.
        let child = Command::new(system32(r"WindowsPowerShell\v1.0\powershell.exe"))
            .env_remove("PSModulePath")
            .args([
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
            ])
            .arg(&script)
            .arg("-RacerPath")
            .arg(root)
            .arg("-RacerTarget")
            .arg(target)
            .arg("-RacerLog")
            .arg(&log)
            .arg("-RacerStop")
            .arg(&stop)
            .arg("-RacerReady")
            .arg(&ready)
            .args(["-RacerFlip", "-RacerSeconds", "120"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("run powershell.exe");
        let racer = Racer { child, stop, log };
        let deadline = Instant::now() + Duration::from_secs(90);
        // The marker may exist a moment before its text does.
        let mut text = String::new();
        while !text.starts_with("admin=") && !text.starts_with("failed") {
            assert!(
                Instant::now() < deadline,
                "the racer did not start within 90 s ({text:?})"
            );
            std::thread::sleep(Duration::from_millis(50));
            text = std::fs::read_to_string(&ready).unwrap_or_default();
        }
        assert!(
            text.starts_with("admin="),
            "the racer failed to start: {text:?}"
        );
        racer
    }

    /// Stops the racer; its result line, "flipped <conversions> of <folders> ...".
    fn stop(mut self) -> String {
        std::fs::write(&self.stop, b"stop").unwrap();
        let deadline = Instant::now() + Duration::from_secs(60);
        while self.child.try_wait().unwrap().is_none() {
            assert!(
                Instant::now() < deadline,
                "the racer did not stop within 60 s"
            );
            std::thread::sleep(Duration::from_millis(50));
        }
        std::fs::read_to_string(&self.log)
            .unwrap_or_default()
            .trim()
            .to_string()
    }
}

impl Drop for Racer {
    fn drop(&mut self) {
        let _ = std::fs::write(&self.stop, b"stop");
        if matches!(self.child.try_wait(), Ok(None)) {
            std::thread::sleep(Duration::from_millis(500));
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

/// How many conversions a result line counts; panics on a racer that failed.
fn flips(result: &str) -> u64 {
    let n = result
        .strip_prefix("flipped ")
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse().ok());
    n.unwrap_or_else(|| panic!("the racer said {result:?}"))
}

struct Canary(PathBuf);

impl Canary {
    fn new(base: &Path) -> Canary {
        let dir = base.join("canary");
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        let canary = Canary(dir);
        canary.reset();
        canary
    }
    fn files(&self) -> [PathBuf; 2] {
        [self.0.join("keep.txt"), self.0.join("sub").join("keep.txt")]
    }
    fn reset(&self) {
        // rd deletes the subfolder too when it follows a mount point.
        std::fs::create_dir_all(self.0.join("sub")).unwrap();
        for f in self.files() {
            std::fs::write(f, b"keep").unwrap();
        }
    }
    fn whole(&self) -> bool {
        self.files().iter().all(|f| f.is_file())
    }
}

/// `<base>\root-<n>` (with `deep`, its `x` subfolder) holding `a` (FILES files, deleted first)
/// and the empty folders `v000`.. the racer turns.
fn layout(base: &Path, n: usize, deep: bool) -> PathBuf {
    let root = base.join(format!("root-{n}"));
    let parent = if deep { root.join("x") } else { root.clone() };
    let a = parent.join("a");
    std::fs::create_dir_all(&a).unwrap();
    for i in 0..FILES {
        std::fs::write(a.join(format!("{i:05}.txt")), b"data").unwrap();
    }
    for i in 0..VICTIMS {
        std::fs::create_dir(parent.join(format!("v{i:03}"))).unwrap();
    }
    root
}

fn rd(root: &Path) -> Output {
    cmd(&format!("rd /s /q \"{}\"", root.display()))
}

fn remove_data_folder(root: &Path) -> Output {
    Command::new(service_exe())
        .arg("--remove-data-folder")
        .arg(root)
        .output()
        .expect("run blue-onyx-prism-service.exe")
}

fn text(out: &Output) -> String {
    format!(
        "{} (stdout {:?}, stderr {:?})",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    )
}

/// How often `rd /s` follows the racer's mount points, for the log only. On a slow or busy
/// machine `rd` can finish every run before the racer wins once, so a miss here says nothing
/// about the delete under test and never fails the suite (CI runs `--ignored` tests too, so an
/// `#[ignore]` would not help). The proof that the racer catches a by-path delete is smoke-test
/// round 5 (`packaging/windows/smoke-test.ps1`, `Assert-DeleteRace`), which requires it on the
/// MSI's runner. What this still requires is that the racer ran: flips > 0 in every run.
#[test]
fn the_racer_against_rd_is_reported() {
    let _one = one_race();
    let base = common::temp_dir("rd_race");
    let canary = Canary::new(&base);
    let target = canary.0.display().to_string();
    for n in 1..=10 {
        let root = layout(&base, n, false);
        let racer = Racer::start(&root, &target, &base.join(format!("racer-{n}")));
        let out = rd(&root);
        let result = racer.stop();
        assert!(
            flips(&result) > 0,
            "run {n}: the racer turned nothing ({result})"
        );
        if !canary.whole() {
            eprintln!("run {n}: rd followed a mount point ({result})");
            return;
        }
        eprintln!("run {n}: {result}, canary whole; rd {}", text(&out));
    }
    eprintln!(
        "rd /s did not follow a mount point in 10 runs here (a slow or busy machine); \
         smoke-test round 5 is the proof that the racer catches it"
    );
}

/// The service exe's delete against the racer, `runs` times: the canary stays whole and the
/// folder goes every time.
fn handle_delete_holds(deep: bool, volume: bool) {
    let _one = one_race();
    let base = common::temp_dir("remove_data_race");
    let canary = Canary::new(&base);
    let target = if volume {
        volume_path(&canary.0)
    } else {
        canary.0.display().to_string()
    };
    for n in 1..=5 {
        let root = layout(&base, n, deep);
        let racer = Racer::start(&root, &target, &base.join(format!("racer-{n}")));
        let out = remove_data_folder(&root);
        let result = racer.stop();
        let what = format!("deep={deep} volume={volume} run {n} ({result})");
        assert!(flips(&result) > 0, "{what}: the racer turned nothing");
        assert!(
            canary.whole(),
            "{what}: the delete followed a mount point: {}",
            text(&out)
        );
        assert!(out.status.success(), "{what}: {}", text(&out));
        assert!(
            std::fs::symlink_metadata(&root).is_err(),
            "{what}: {} is still there: {}",
            root.display(),
            text(&out)
        );
        assert!(
            String::from_utf8_lossy(&out.stdout).contains("never followed"),
            "{what}: {}",
            text(&out)
        );
    }
}

#[test]
fn the_handle_delete_never_follows_a_mount_point() {
    handle_delete_holds(false, false);
    handle_delete_holds(true, false);
}

#[test]
fn the_handle_delete_never_follows_a_volume_mount_point() {
    handle_delete_holds(false, true);
    handle_delete_holds(true, true);
}

/// Links already in the folder (a junction, and a directory symbolic link when this account may
/// make one) are deleted as links, their targets kept.
#[test]
fn links_in_the_folder_are_deleted_as_links() {
    let base = common::temp_dir("remove_data_links");
    let canary = Canary::new(&base);
    let root = base.join("root");
    std::fs::create_dir_all(root.join("x")).unwrap();
    std::fs::write(root.join("x").join("f.txt"), b"f").unwrap();
    let make = |flag: &str, link: &Path| {
        cmd(&format!(
            "mklink {flag} \"{}\" \"{}\"",
            link.display(),
            canary.0.display()
        ))
    };
    let out = make("/J", &root.join("junction"));
    assert!(out.status.success(), "mklink /J: {}", text(&out));
    let out = make("/J", &root.join("x").join("junction"));
    assert!(out.status.success(), "mklink /J: {}", text(&out));
    if !make("/D", &root.join("symlink")).status.success() {
        eprintln!("no directory symbolic link: this account may not make one");
    }
    let out = remove_data_folder(&root);
    assert!(out.status.success(), "{}", text(&out));
    assert!(std::fs::symlink_metadata(&root).is_err());
    assert!(canary.whole());
}

/// A data folder that is itself a link is refused (exit 2), the link and its target kept.
#[test]
fn a_linked_data_folder_is_refused() {
    let base = common::temp_dir("remove_data_link");
    let canary = Canary::new(&base);
    let root = base.join("root");
    let out = cmd(&format!(
        "mklink /J \"{}\" \"{}\"",
        root.display(),
        canary.0.display()
    ));
    assert!(out.status.success(), "mklink /J: {}", text(&out));
    let out = remove_data_folder(&root);
    assert_eq!(out.status.code(), Some(2), "{}", text(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("reparse point"));
    assert!(std::fs::symlink_metadata(&root).is_ok());
    assert!(canary.whole());
    // The link only (rmdir without /s removes a junction itself).
    let _ = cmd(&format!("rmdir \"{}\"", root.display()));
}

/// Bad arguments are refused before anything is touched; a missing folder is nothing to do.
#[test]
fn the_argument_is_checked() {
    let exe = service_exe();
    for args in [
        vec!["--remove-data-folder"],
        vec!["--remove-data-folder", r"C:\"],
        vec!["--remove-data-folder", r"relative\folder"],
        vec!["--remove-data-folder", r"C:\x", r"C:\y"],
    ] {
        let out = Command::new(&exe).args(&args).output().unwrap();
        assert_eq!(out.status.code(), Some(2), "{args:?}: {}", text(&out));
        assert!(String::from_utf8_lossy(&out.stdout).contains("refused"));
    }
    let base = common::temp_dir("remove_data_missing");
    let out = remove_data_folder(&base.join("missing"));
    assert!(out.status.success(), "{}", text(&out));
    assert!(String::from_utf8_lossy(&out.stdout).contains("does not exist"));
}
