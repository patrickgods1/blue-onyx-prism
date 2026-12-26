//! What an install does with files that are there already, and with an install folder on a drive that is
//! gone: a person's file is neither replaced nor removed, whether the install works, fails, is undone, is
//! asked for again or meets another one of its name; and no folder is made in the drive's place.

use super::*;
use crate::test_dirs::TempDir;
use std::io::ErrorKind;

const NAME: &str = "night-yolo26n-test";
const EXTS: [&str; 4] = ["onnx", "xml", "yaml", "provenance.json"];

fn file(dir: &Path, ext: &str) -> PathBuf {
    dir.join(format!("{NAME}.{ext}"))
}

fn yolo(root: &Path) -> TrainJob {
    job(root, TrainFamily::Yolo26, "n", mps(), Platform::MACOS_ARM64)
}

/// The names in `dir`, sorted.
fn listing(dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    v.sort();
    v
}

/// The fake trainer, with something else that happens after its self-check or its training.
struct Meanwhile<'a> {
    fake: TrainFake,
    after_self_check: bool,
    act: &'a (dyn Fn() + Send + Sync),
}

impl CommandRunner for Meanwhile<'_> {
    fn run(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
        let r = self.fake.run(cmd, on_line, cancel);
        let d = cmd.display();
        if d.contains("train_model.py") && d.contains("--self-check") == self.after_self_check {
            (self.act)();
        }
        r
    }
}

fn go(
    j: &TrainJob,
    runner: &dyn CommandRunner,
    hooks: &dyn Hooks,
) -> Result<RunOutcome, TrainError> {
    run_training(
        j,
        runner,
        &TrainFake::new(),
        hooks,
        &mut |_| {},
        &AtomicBool::new(false),
    )
}

/// `j` is refused, for the reason returned, before any command.
fn refused(j: &TrainJob) -> String {
    let fake = TrainFake::new();
    let e = go(j, &fake, &NoHooks).unwrap_err();
    assert_eq!(e.stage, None, "{}", e.message);
    assert_eq!(fake.inner.runs.load(Ordering::SeqCst), 0, "{}", e.message);
    assert!(fake.train_cmds.lock().unwrap().is_empty());
    e.message
}

/// N125: a file under any name of the model, or an OpenVINO model of that name, stops the run before it
/// costs anything.
#[test]
fn a_file_under_the_models_name_refuses_the_run_before_it_starts() {
    for ext in EXTS {
        for bytes in [&b"mine"[..], b""] {
            let t = TempDir::new("in-the-way");
            let j = yolo(&t);
            let models = t.join("models");
            std::fs::create_dir(&models).unwrap();
            std::fs::write(file(&models, ext), bytes).unwrap();
            let e = refused(&j);
            assert!(e.contains(&format!("{NAME}.{ext} already exists")), "{e}");
            assert!(e.contains("choose another model name"), "{e}");
            assert_eq!(std::fs::read(file(&models, ext)).unwrap(), bytes);
            assert_eq!(listing(&models), [format!("{NAME}.{ext}")]);
        }
    }
    // All of them at once, so that nobody has to try again for each.
    let t = TempDir::new("in-the-way-all");
    for ext in EXTS {
        std::fs::write(file(&t, ext), b"mine").unwrap();
    }
    let what = in_the_way(&t, NAME, None).unwrap().unwrap();
    for ext in EXTS {
        assert!(what.contains(&format!("{NAME}.{ext}")), "{what}");
    }
    assert!(what.contains("already exist in"), "{what}");
    // A link to nothing and a folder take the name too.
    let t = TempDir::new("in-the-way-link");
    std::fs::create_dir(t.join("gone")).unwrap();
    crate::test_dirs::link_dir(&t.join("gone"), &file(&t, "yaml"));
    std::fs::remove_dir(t.join("gone")).unwrap();
    assert!(in_the_way(&t, NAME, None).unwrap().is_some());
    let t = TempDir::new("in-the-way-folder");
    std::fs::create_dir(file(&t, "yaml")).unwrap();
    assert!(in_the_way(&t, NAME, None).unwrap().is_some());
    // Other names do not count, nor does a folder that is not there.
    let t = TempDir::new("in-the-way-none");
    std::fs::write(t.join(format!("{NAME}.txt")), b"mine").unwrap();
    std::fs::write(t.join(format!("{NAME}-2.yaml")), b"mine").unwrap();
    assert_eq!(in_the_way(&t, NAME, None).unwrap(), None);
    assert_eq!(in_the_way(&t.join("none"), NAME, None).unwrap(), None);
}

/// Cannot be looked at is not "is not there".
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_looked_into_is_no_free_name() {
    let t = TempDir::new("in-the-way-blind");
    // A file in the folder's place: every question about a name in it fails with "not a directory".
    std::fs::write(t.join("models"), b"x").unwrap();
    let e = in_the_way(&t.join("models"), NAME, None).unwrap_err();
    assert!(format!("{e:#}").contains("cannot be told"), "{e:#}");
}

/// N125: training takes hours. A file that came meanwhile stays, the run keeps its checkpoint, and Retry
/// export makes the model once the file is moved.
#[test]
fn a_file_that_comes_during_the_training_is_not_replaced() {
    for ext in EXTS {
        let t = TempDir::new("came-meanwhile");
        let j = yolo(&t);
        let models = t.join("models");
        let act = || std::fs::write(file(&models, ext), b"mine").unwrap();
        let runner = Meanwhile {
            fake: TrainFake {
                checkpoint: true,
                ..TrainFake::new()
            },
            after_self_check: false,
            act: &act,
        };
        let e = go(&j, &runner, &NoHooks).unwrap_err();
        assert_eq!(e.stage, Some(TrainStage::Install), "{}", e.message);
        assert!(
            e.message.contains(&format!("{NAME}.{ext} already exists")),
            "{}",
            e.message
        );
        assert!(e.message.contains("Retry export"), "{}", e.message);
        assert_eq!(std::fs::read(file(&models, ext)).unwrap(), b"mine");
        assert_eq!(listing(&models), [format!("{NAME}.{ext}")]);

        let retry = retry_of(&j);
        let e = refused(&retry);
        assert!(!e.contains("choose another model name"), "{e}");
        std::fs::rename(file(&models, ext), t.join("moved")).unwrap();
        let out = go(&retry, &TrainFake::new(), &NoHooks).unwrap().output;
        assert!(out.onnx.is_file() && out.yaml.is_file() && out.provenance.is_file());
        assert_eq!(listing(&models).len(), 3);
    }
}

// The three files of an install, each holding its owner's name and its own.

const ORDER: [&str; 3] = ["provenance.json", "yaml", "onnx"];

fn staged(root: &Path, who: &str) -> PathBuf {
    let dir = root.join(format!("staging-{who}"));
    std::fs::create_dir(&dir).unwrap();
    for ext in ORDER {
        std::fs::write(file(&dir, ext), format!("{who} {ext}")).unwrap();
    }
    dir
}

/// The files of `who`, as [`staged`] left them in `from`, on their way into `to`.
fn with_files<R>(to: &Path, who: &str, from: &Path, f: impl FnOnce(&Files<'_>) -> R) -> R {
    let text = |ext: &str| format!("{who} {ext}");
    f(&Files {
        staging: from,
        models: to,
        name: NAME,
        provenance: Some(text("provenance.json").as_bytes()),
        yaml: Some(text("yaml").as_bytes()),
    })
}

/// The install of `who` into `to`.
fn put(to: &Path, who: &str, from: &Path, how: impl Fn(&Path, &Path) -> Result<()>) -> Result<()> {
    with_files(to, who, from, |files| put_all(files, how))
}

/// [`place`] on a file system with hard links, and on one without.
fn placing(links: bool) -> impl Fn(&Path, &Path) -> Result<()> + Copy {
    move |a: &Path, b: &Path| {
        place(a, b, |a, b| {
            if links {
                std::fs::hard_link(a, b)
            } else {
                Err(ErrorKind::Unsupported.into())
            }
        })
    }
}

fn read(dir: &Path, ext: &str) -> String {
    std::fs::read_to_string(file(dir, ext)).unwrap()
}

/// What the install itself does: the provenance, which tells whose the files are, before the class file,
/// the model last; and no name that is taken.
#[test]
fn an_install_puts_its_files_in_order_and_only_where_nothing_is() {
    let t = TempDir::new("order");
    let from = staged(&t, "run");
    let order = std::cell::RefCell::new(Vec::new());
    let note = |a: &Path, b: &Path| {
        order.borrow_mut().push((a.to_path_buf(), b.to_path_buf()));
        Ok(())
    };
    put(&t.join("models"), "run", &from, note).unwrap();
    let to = t.join("models");
    assert_eq!(
        order.into_inner(),
        ORDER.map(|e| (file(&from, e), file(&to, e)))
    );

    std::fs::create_dir(&to).unwrap();
    for ext in ORDER {
        std::fs::write(file(&to, ext), "mine").unwrap();
        with_files(&to, "run", &from, put_in_place).unwrap_err();
        assert_eq!(read(&to, ext), "mine");
        assert_eq!(listing(&to), [format!("{NAME}.{ext}")]);
        std::fs::remove_file(file(&to, ext)).unwrap();
    }
    with_files(&to, "run", &from, put_in_place).unwrap();
    assert_eq!(
        ORDER.map(|e| read(&to, e)),
        ORDER.map(|e| format!("run {e}"))
    );
}

/// After a power cut a file can have its name but not its contents, and by then the checkpoint is gone:
/// both files are on the disk before they get their names, and the names before the model counts.
#[test]
fn an_installed_model_is_on_the_disk() {
    let t = TempDir::new("on-the-disk");
    let j = yolo(&t);
    go(&j, &TrainFake::new(), &NoHooks).unwrap();
    let models = t.join("models");
    let staging = format!(".{NAME}.train-staging");
    let seen = crate::fsx::watch::under(&models);
    let at = |what: String| seen.iter().position(|s| *s == what).unwrap();
    let last = at("folder ".into());
    assert!(at(format!("sync {staging}/{NAME}.yaml")) < last, "{seen:?}");
    assert!(at(format!("sync {staging}/{NAME}.onnx")) < last, "{seen:?}");

    // The disk is full when the model is written out: nothing is installed, the checkpoint stays.
    let t = TempDir::new("not-on-the-disk");
    let mut j = yolo(&t);
    let full = crate::fsx::watch::DISK_FULL;
    j.name = full.strip_suffix(".onnx").unwrap().into();
    let fake = TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    };
    let e = go(&j, &fake, &NoHooks).unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Install), "{}", e.message);
    assert!(e.message.contains("the disk filled up"), "{}", e.message);
    assert!(e.message.contains("Retry export"), "{}", e.message);
    assert_eq!(listing(&t.join("models")), Vec::<String>::new());
}

/// N125: an install that fails half way takes back what it put there and nothing else.
#[test]
fn an_install_that_fails_takes_back_only_its_own_files() {
    for links in [true, false] {
        let real = placing(links);
        // Someone puts a model of the name there just before ours.
        let t = TempDir::new("undo-onnx");
        let to = t.join("models");
        std::fs::create_dir(&to).unwrap();
        let from = staged(&t, "run");
        let r = put(&to, "run", &from, |a, b| {
            if b == file(&to, "onnx") {
                assert_eq!(listing(&to).len(), 2, "both small files are there first");
                std::fs::write(b, "mine").unwrap();
            }
            real(a, b)
        });
        let e = format!("{:#}", r.unwrap_err());
        assert!(e.contains("onnx already exists"), "{e}");
        assert_eq!(read(&to, "onnx"), "mine");
        assert_eq!(listing(&to), [format!("{NAME}.onnx")], "links: {links}");

        // Someone saves another class file over ours before the install fails.
        let t = TempDir::new("undo-yaml");
        let to = t.join("models");
        std::fs::create_dir(&to).unwrap();
        let from = staged(&t, "run");
        let r = put(&to, "run", &from, |a, b| {
            if b == file(&to, "onnx") {
                // In place: the file may still be a second name of the staged one.
                std::fs::write(file(&to, "yaml"), "mine").unwrap();
                bail!("the disk is gone");
            }
            real(a, b)
        });
        assert!(format!("{:#}", r.unwrap_err()).contains("the disk is gone"));
        assert_eq!(read(&to, "yaml"), "mine");
        assert_eq!(listing(&to), [format!("{NAME}.yaml")], "links: {links}");

        // Each name taken by someone else: refused there, and nothing of ours is left.
        for ext in ORDER {
            let t = TempDir::new("undo-each");
            let to = t.join("models");
            std::fs::create_dir(&to).unwrap();
            std::fs::write(file(&to, ext), "mine").unwrap();
            put(&to, "run", &staged(&t, "run"), real).unwrap_err();
            assert_eq!(read(&to, ext), "mine");
            assert_eq!(listing(&to), [format!("{NAME}.{ext}")], "links: {links}");
        }
    }
}

/// When the class file cannot be taken back, the provenance stays with it: it tells a Retry export that
/// the file is the run's own.
#[test]
fn what_cannot_be_taken_back_keeps_its_provenance() {
    let t = TempDir::new("undo-fails");
    let to = t.join("models");
    std::fs::create_dir(&to).unwrap();
    let from = staged(&t, "run");
    let r = put(&to, "run", &from, |a, b| {
        if b == file(&to, "onnx") {
            // Cannot be read, as a file that another program holds.
            std::fs::remove_file(file(&to, "yaml")).unwrap();
            std::fs::create_dir(file(&to, "yaml")).unwrap();
            bail!("the disk is gone");
        }
        placing(true)(a, b)
    });
    let e = format!("{:#}", r.unwrap_err());
    assert!(e.contains("could not be removed again"), "{e}");
    assert!(e.contains("the disk is gone"), "{e}");
    assert_eq!(read(&to, "provenance.json"), "run provenance.json");
}

/// The same when our own empty file cannot be removed (a scanner holds it): without the provenance it
/// would be nobody's and block the name. An empty file of someone else is no reason to leave ours.
#[test]
fn an_empty_file_that_stays_keeps_its_provenance() {
    for ours in [true, false] {
        let t = TempDir::new("claim-stays");
        let to = t.join("models");
        std::fs::create_dir(&to).unwrap();
        let r = put(&to, "run", &staged(&t, "run"), |a, b| {
            if b != file(&to, "onnx") {
                return placing(false)(a, b);
            }
            std::fs::write(b, b"").unwrap();
            let e = anyhow!("the disk is gone");
            Err(if ours {
                e.context(ClaimLeft {
                    path: b.to_path_buf(),
                    why: ErrorKind::PermissionDenied.into(),
                })
                .context("one level up")
            } else {
                e
            })
        });
        r.unwrap_err();
        let left: &[&str] = if ours {
            &["onnx", "provenance.json", "yaml"]
        } else {
            &["onnx"]
        };
        let left: Vec<String> = left.iter().map(|e| format!("{NAME}.{e}")).collect();
        assert_eq!(listing(&to), left, "ours: {ours}");
    }
}

/// [`claim`] says that its empty file is still there. It is held on Windows; elsewhere its folder has lost
/// the right to remove it.
#[test]
fn a_claim_that_cannot_be_removed_is_reported() {
    let t = TempDir::new("claim-held");
    let to = t.join("models");
    std::fs::create_dir(&to).unwrap();
    let dst = to.join("m.onnx");
    #[cfg(unix)]
    let mode = |m| {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&to, std::fs::Permissions::from_mode(m)).unwrap();
    };
    #[cfg(unix)]
    {
        mode(0o555);
        let root = std::fs::write(to.join("probe"), b"").is_ok();
        mode(0o755);
        if root {
            // Permissions do not hold root back: nothing to test then.
            return;
        }
    }
    #[cfg(windows)]
    let held = std::cell::RefCell::new(None);
    let r = claim(&dst, || {
        #[cfg(unix)]
        mode(0o555);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            let mut open = std::fs::OpenOptions::new();
            *held.borrow_mut() = Some(open.read(true).share_mode(0).open(&dst).unwrap());
        }
        bail!("the disk is gone")
    });
    #[cfg(unix)]
    mode(0o755);
    #[cfg(windows)]
    drop(held);
    let e = r.unwrap_err();
    let left = e.downcast_ref::<ClaimLeft>().map(|c| c.path.as_path());
    assert_eq!(left, Some(dst.as_path()), "{e:#}");
    assert!(format!("{e:#}").contains("the disk is gone"), "{e:#}");
    assert_eq!(std::fs::read(&dst).unwrap(), b"");

    // Filled by someone else meanwhile: theirs, and no claim of ours.
    let other = to.join("other.onnx");
    let e = claim(&other, || {
        std::fs::write(&other, b"mine").unwrap();
        bail!("the disk is gone")
    })
    .unwrap_err();
    assert!(e.downcast_ref::<ClaimLeft>().is_none(), "{e:#}");
    assert_eq!(std::fs::read(&other).unwrap(), b"mine");
}

/// N125: two installs of one name meet at any step. The second one is refused and touches nothing of the
/// first, which ends whole.
#[test]
fn of_two_installs_of_one_name_only_the_first_is_done() {
    for links in [true, false] {
        let real = placing(links);
        for at in ORDER {
            let t = TempDir::new("two-installs");
            let to = t.join("models");
            std::fs::create_dir(&to).unwrap();
            let (a, b) = (staged(&t, "a"), staged(&t, "b"));
            put(&to, "a", &a, |from, dst| {
                real(from, dst)?;
                if dst == file(&to, at) {
                    put(&to, "b", &b, real).unwrap_err();
                }
                Ok(())
            })
            .unwrap();
            for ext in ORDER {
                assert_eq!(read(&to, ext), format!("a {ext}"), "{at}, links: {links}");
            }
            assert_eq!(listing(&to).len(), 3);
        }
        // Really at once.
        for _ in 0..50 {
            let t = TempDir::new("installs-at-once");
            let to = t.join("models");
            std::fs::create_dir(&to).unwrap();
            let start = std::sync::Barrier::new(4);
            let done: Vec<String> = std::thread::scope(|s| {
                let all = ["a", "b", "c", "d"].map(|who| {
                    let from = staged(&t, who);
                    let (to, start) = (&to, &start);
                    s.spawn(move || {
                        start.wait();
                        put(to, who, &from, real).is_ok().then(|| who.to_string())
                    })
                });
                all.into_iter().filter_map(|h| h.join().unwrap()).collect()
            });
            assert_eq!(done.len(), 1, "{done:?}, links: {links}");
            for ext in ORDER {
                assert_eq!(read(&to, ext), format!("{} {ext}", done[0]));
            }
            assert_eq!(listing(&to).len(), 3);
        }
    }
}

/// Without hard links the name is taken with an empty file first. It goes again when the move fails.
#[test]
fn a_name_taken_for_a_move_that_fails_is_free_again() {
    let t = TempDir::new("claim");
    let to = t.join("m.onnx");
    placing(false)(&t.join("no-such-file"), &to).unwrap_err();
    assert_eq!(listing(&t), Vec::<String>::new());
    std::fs::write(&to, b"").unwrap();
    std::fs::write(t.join("new"), b"new").unwrap();
    placing(false)(&t.join("new"), &to).unwrap_err();
    assert_eq!(std::fs::read(&to).unwrap(), b"", "not even an empty file");
}

/// N93: both renames of a move wait for a program that holds the file for a moment
/// (`fsx::rename_waiting` is the one that is watched).
#[test]
fn both_renames_of_a_move_wait() {
    let t = TempDir::new("move-waits");
    std::fs::write(t.join("a"), b"x").unwrap();
    let copy = |_: &Path, tmp: &Path| std::fs::write(tmp, b"x").map(|()| 1);
    move_file(&t.join("a"), &t.join("moved"), copy).unwrap();
    move_file(&t.join("no-such-file"), &t.join("copied"), copy).unwrap();
    assert_eq!(
        crate::fsx::watch::under(&t),
        ["rename moved", "rename copied"]
    );
}

/// N125: what a crash left of a run's own install does not stop its Retry export, and is no one
/// else's to use. A class file someone changed or put there since is theirs.
#[test]
fn what_a_crash_left_of_the_run_itself_is_used_again() {
    let t = TempDir::new("own-leftovers");
    let j = yolo(&t);
    let models = t.join("models");
    let fake = TrainFake {
        checkpoint: true,
        ..TrainFake::new()
    };
    // Installed, not registered: the checkpoint stays.
    let e = go(&j, &fake, &RegisterFails).unwrap_err();
    assert_eq!(e.stage, Some(TrainStage::Register), "{}", e.message);
    assert!(
        e.message.contains(&format!(
            "delete it together with {NAME}.yaml and {NAME}.provenance.json"
        )),
        "{}",
        e.message
    );
    let yaml = std::fs::read(file(&models, "yaml")).unwrap();
    let provenance = std::fs::read(file(&models, "provenance.json")).unwrap();
    let retry = retry_of(&j);
    // The model itself is there: nothing is made in its place.
    assert!(refused(&retry).contains(&format!("{NAME}.onnx")));

    let leave = |onnx: Option<&[u8]>, class_file: Option<&[u8]>| {
        for ext in EXTS {
            let _ = std::fs::remove_file(file(&models, ext));
        }
        std::fs::write(file(&models, "provenance.json"), &provenance).unwrap();
        for (ext, bytes) in [("onnx", onnx), ("yaml", class_file)] {
            if let Some(b) = bytes {
                std::fs::write(file(&models, ext), b).unwrap();
            }
        }
    };
    let whole = Some(yaml.as_slice());
    for (onnx, class_file) in [
        (None, None),
        (None, whole),
        (None, Some(&b""[..])),
        (Some(&b""[..]), whole),
    ] {
        leave(onnx, class_file);
        let e = go(&retry, &TrainFake::new(), &RegisterFails).unwrap_err();
        assert_eq!(e.stage, Some(TrainStage::Register), "{}", e.message);
        assert_eq!(std::fs::read(file(&models, "yaml")).unwrap(), yaml);
        assert_eq!(std::fs::read(file(&models, "onnx")).unwrap().len(), 4096);
        let p = std::fs::read(file(&models, "provenance.json")).unwrap();
        let p: Provenance = serde_json::from_slice(&p).unwrap();
        // Written anew: a retry has the device of the run.
        assert_eq!(
            (p.run_id, p.device),
            (j.id.clone(), "NVIDIA RTX".to_string())
        );
    }

    leave(None, Some(b"NAMES: [mine]\n"));
    let e = go(&retry, &TrainFake::new(), &NoHooks).unwrap_err();
    assert!(
        e.message
            .contains("differs from the class file this run writes now"),
        "{}",
        e.message
    );
    assert_eq!(
        std::fs::read(file(&models, "yaml")).unwrap(),
        b"NAMES: [mine]\n"
    );
    assert!(!file(&models, "onnx").exists());

    // Another run of the name, and an OpenVINO model beside them.
    leave(None, whole);
    let mut other = j.clone();
    other.id = "another-run".into();
    let e = refused(&other);
    assert!(
        e.contains(&format!(
            "{NAME}.yaml, {NAME}.provenance.json already exist"
        )),
        "{e}"
    );
    std::fs::write(file(&models, "xml"), b"<net/>").unwrap();
    assert!(refused(&retry).contains(&format!("{NAME}.xml")));
    // A provenance of another version says whose it is by the run alone.
    let v2 = serde_json::json!({"version": 2, "run_id": j.id});
    leave(None, None);
    std::fs::write(file(&models, "provenance.json"), v2.to_string()).unwrap();
    assert_eq!(in_the_way(&models, NAME, Some(&j.id)).unwrap(), None);
    // One that does not say it is not this run's.
    std::fs::write(file(&models, "provenance.json"), b"{\"run_id\": 1}").unwrap();
    refused(&retry);
}

/// `<tmp>/data` (the data root) and a run that installs into `<tmp>/drive/models`, which is not made.
fn on_a_drive(t: &TempDir) -> TrainJob {
    std::fs::create_dir(t.join("data")).unwrap();
    let mut j = yolo(&t.join("data"));
    j.request.install_dir = Some(t.join("drive").join("models"));
    j
}

const GONE: &str = "The folder to install the model in is not available: ";

/// The drive of the install folder is gone when the run's turn comes: the run is refused before it costs
/// anything, and no folder is made in the drive's place.
#[test]
fn a_run_whose_install_drive_is_gone_is_refused_and_makes_nothing() {
    // The mount point is gone too.
    let t = TempDir::new("install-drive");
    let j = on_a_drive(&t);
    let e = refused(&j);
    assert!(e.contains(GONE), "{e}");
    assert!(!t.join("drive").exists());
    assert!(!j.run_dir.exists());
    // The drive is back.
    std::fs::create_dir_all(j.install_dir()).unwrap();
    assert!(go(&j, &TrainFake::new(), &NoHooks).is_ok());

    // Its mount point stays as an empty folder; the install folder was there when the run was planned.
    let t = TempDir::new("install-drive-known");
    let j = on_a_drive(&t);
    std::fs::create_dir_all(j.install_dir()).unwrap();
    assert_eq!(install_folder_problem(&j), None);
    std::fs::remove_dir(j.install_dir()).unwrap();
    let e = refused(&j);
    assert!(e.contains(GONE), "{e}");
    assert!(listing(&t.join("drive")).is_empty());

    // A run that left a checkpoint had the folder, also when this process never saw it.
    let t = TempDir::new("install-drive-retry");
    let mut j = on_a_drive(&t);
    std::fs::create_dir(t.join("drive")).unwrap();
    assert_eq!(install_folder_problem(&j), None, "a new folder may be made");
    j.export_only = Some(ExportRetry {
        checkpoint: t.join("best.pt"),
        kept: None,
        train_seconds: None,
        device: "mps".into(),
    });
    let e = refused(&j);
    assert!(e.contains(GONE), "{e}");
    assert!(listing(&t.join("drive")).is_empty());
}

/// A new folder is made when the one above it is there. A fold of the dataset check installs into its own
/// run's folder, which is made with it wherever the training folder is.
#[test]
fn a_new_install_folder_is_made_in_a_folder_that_is_there() {
    let t = TempDir::new("install-new");
    let j = on_a_drive(&t);
    std::fs::create_dir(t.join("drive")).unwrap();
    let o = go(&j, &TrainFake::new(), &NoHooks).unwrap().output;
    assert_eq!(o.onnx, file(&t.join("drive").join("models"), "onnx"));
    assert_eq!(listing(j.install_dir()).len(), 3);

    let mut fold = j.clone();
    fold.run_dir = t.join("elsewhere").join("fold-1");
    fold.request.install_dir = Some(fold.run_dir.join("model"));
    assert_eq!(install_folder_problem(&fold), None);
    // Out of the data root by its spelling only.
    fold.request.install_dir = Some(t.join("data").join("..").join("none").join("models"));
    assert!(install_folder_problem(&fold).is_some());
}

/// The drive goes while the environment is checked: not even the staging folder's busy marker is made in
/// its place.
#[test]
fn an_install_drive_that_goes_before_the_training_is_not_made_anew() {
    let t = TempDir::new("install-drive-goes");
    let j = on_a_drive(&t);
    let models = j.install_dir().to_path_buf();
    std::fs::create_dir_all(&models).unwrap();
    let act = || std::fs::remove_dir(&models).unwrap();
    let runner = Meanwhile {
        fake: TrainFake::new(),
        after_self_check: true,
        act: &act,
    };
    let e = go(&j, &runner, &NoHooks).unwrap_err();
    assert!(e.message.contains(GONE), "{}", e.message);
    assert!(listing(&t.join("drive")).is_empty());
    let trained = runner.fake.train_cmds.lock().unwrap().len();
    assert_eq!(trained, 1, "only the self-check ran");
}

/// The same for a Retry export, which makes its staging folder at another place in the code.
#[test]
fn an_install_drive_that_goes_before_the_export_is_not_made_anew() {
    let t = TempDir::new("install-drive-goes-retry");
    let j = on_a_drive(&t);
    let models = j.install_dir().to_path_buf();
    std::fs::create_dir_all(&models).unwrap();
    let fake = TrainFake {
        checkpoint: true,
        export_fails: vec!["RuntimeError: disagree"],
        ..TrainFake::new()
    };
    go(&j, &fake, &NoHooks).unwrap_err();
    let retry = retry_of(&j);
    let act = || std::fs::remove_dir(&models).unwrap();
    let runner = Meanwhile {
        fake: TrainFake::new(),
        after_self_check: true,
        act: &act,
    };
    let e = go(&retry, &runner, &NoHooks).unwrap_err();
    assert!(e.message.contains(GONE), "{}", e.message);
    assert!(e.message.contains("Retry export"), "{}", e.message);
    assert!(!e.message.contains(".."), "{}", e.message);
    assert!(listing(&t.join("drive")).is_empty());
    let ran = runner.fake.train_cmds.lock().unwrap().len();
    assert_eq!(ran, 1, "only the self-check ran");
}

/// The drive goes while the run trains: the run fails and keeps its checkpoint. (Unix: Windows does not
/// let go of a folder with an open file in it.)
#[cfg(unix)]
#[test]
fn an_install_drive_that_goes_during_the_training_leaves_the_checkpoint() {
    let t = TempDir::new("install-drive-went");
    let j = on_a_drive(&t);
    std::fs::create_dir_all(j.install_dir()).unwrap();
    let act = || std::fs::remove_dir_all(t.join("drive")).unwrap();
    let runner = Meanwhile {
        fake: TrainFake {
            checkpoint: true,
            ..TrainFake::new()
        },
        after_self_check: false,
        act: &act,
    };
    let e = go(&j, &runner, &NoHooks).unwrap_err();
    assert!(e.message.contains(GONE), "{}", e.message);
    assert!(e.message.contains("Retry export"), "{}", e.message);
    assert!(!e.message.contains(".."), "{}", e.message);
    assert!(!t.join("drive").exists());
}
