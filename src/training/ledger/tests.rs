use super::*;
use crate::test_dirs::TempDir;

static NO: AtomicBool = AtomicBool::new(false);

fn put(p: &Path, bytes: &[u8]) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, bytes).unwrap();
}

fn read(trainer: Trainer, work: &Path) -> Option<Checkpoint> {
    Checkpoint::read(trainer, work, &NO).unwrap()
}

/// What each trainer's export loads is hashed, and nothing else of the work folder.
#[test]
fn every_file_the_export_reads_is_hashed() {
    let d = TempDir::new("ledger-files");
    assert_eq!(read(Trainer::Ultralytics, &d), None);
    put(&d.join("run/weights/last.pt"), b"last");
    put(&d.join("run/args.yaml"), b"x");
    put(&d.join("rfdetr-out/checkpoint_best_ema.pth"), b"ema");
    put(&d.join("rfdetr-out/training_config.json"), b"{}");
    put(&d.join("rfdetr-out/log.txt"), b"log");
    put(&d.join("hf-best/config.json"), b"{}");
    put(&d.join("hf-best/model.safetensors"), b"w");
    put(&d.join("hf-best/sub/extra.json"), b"e");
    let names = |t| {
        let c = read(t, &d).unwrap();
        (c.path, c.files.into_keys().collect::<Vec<_>>())
    };
    assert_eq!(
        names(Trainer::Ultralytics),
        (
            "run/weights/last.pt".to_string(),
            vec!["run/weights/last.pt".to_string()]
        )
    );
    assert_eq!(
        names(Trainer::RfDetr).1,
        [
            "rfdetr-out/checkpoint_best_ema.pth",
            "rfdetr-out/training_config.json"
        ]
    );
    assert_eq!(
        names(Trainer::Transformers),
        (
            "hf-best".to_string(),
            [
                "hf-best/config.json",
                "hf-best/model.safetensors",
                "hf-best/sub/extra.json"
            ]
            .map(String::from)
            .to_vec()
        )
    );
    let c = read(Trainer::Ultralytics, &d).unwrap();
    assert_eq!(
        c.files["run/weights/last.pt"],
        FileHash {
            size: 4,
            sha256: crate::resources::manager::sha256_hex(b"last"),
        }
    );
}

/// Any change of what would be loaded is [`Changed`]: other bytes of the same size, a file the
/// export would pick first, a file added to or removed from the folder it loads whole.
#[test]
fn a_changed_added_or_removed_file_does_not_verify() {
    let d = TempDir::new("ledger-verify");
    let changed = |c: &Checkpoint, t| {
        let e = c.verify(t, &d, &NO).unwrap_err();
        assert!(e.downcast_ref::<Changed>().is_some(), "{e:#}");
    };
    let last = d.join("run/weights/last.pt");
    put(&last, b"last");
    let c = read(Trainer::Ultralytics, &d).unwrap();
    assert_eq!(c.verify(Trainer::Ultralytics, &d, &NO).unwrap(), last);
    put(&last, b"evil");
    assert!(c.looks_unchanged(Trainer::Ultralytics, &d), "same size");
    changed(&c, Trainer::Ultralytics);
    put(&last, b"last");
    put(&d.join("run/weights/best.pt"), b"last");
    changed(&c, Trainer::Ultralytics);

    put(&d.join("rfdetr-out/checkpoint_best_ema.pth"), b"ema");
    put(&d.join("rfdetr-out/training_config.json"), b"{}");
    let c = read(Trainer::RfDetr, &d).unwrap();
    c.verify(Trainer::RfDetr, &d, &NO).unwrap();
    put(&d.join("rfdetr-out/training_config.json"), b"[]");
    changed(&c, Trainer::RfDetr);

    put(&d.join("hf-best/config.json"), b"{}");
    put(&d.join("hf-best/model.safetensors"), b"w");
    let c = read(Trainer::Transformers, &d).unwrap();
    c.verify(Trainer::Transformers, &d, &NO).unwrap();
    put(&d.join("hf-best/pytorch_model.bin"), b"p");
    changed(&c, Trainer::Transformers);
    std::fs::remove_file(d.join("hf-best/pytorch_model.bin")).unwrap();
    c.verify(Trainer::Transformers, &d, &NO).unwrap();
    std::fs::remove_dir_all(d.join("hf-best")).unwrap();
    changed(&c, Trainer::Transformers);
}

/// A link in the folder the export loads is no checkpoint, and an entry is settled all the same.
#[cfg(unix)]
#[test]
fn a_link_in_the_loaded_folder_is_no_checkpoint() {
    let d = TempDir::new("ledger-link");
    put(&d.join("hf-best/config.json"), b"{}");
    put(&d.join("elsewhere"), b"w");
    std::os::unix::fs::symlink(d.join("elsewhere"), d.join("hf-best/model.safetensors")).unwrap();
    assert!(Checkpoint::read(Trainer::Transformers, &d, &NO).is_err());
    assert_eq!(
        read_failed("r", Trainer::Transformers, &d, &NO),
        Some(Ok(None))
    );
    let stop = AtomicBool::new(true);
    assert_eq!(read_failed("r", Trainer::Transformers, &d, &stop), None);
}

/// Only the answers of a device that is gone say that a checkpoint's drive went; a file that is locked,
/// refused or missing does not.
#[cfg(unix)]
#[test]
fn only_a_device_that_does_not_answer_is_gone() {
    let e = |code| {
        let io = std::io::Error::from_raw_os_error(code);
        device_gone(&anyhow::Error::new(io).context("reading best.pt"))
    };
    assert!(e(5) && e(6) && e(19));
    assert!(!e(2) && !e(13));
    assert!(!device_gone(&anyhow!("a link or a special file")));
}

/// An entry is made once and changes once.
#[test]
fn an_entry_changes_exactly_once() {
    let d = TempDir::new("ledger-once");
    let l = Ledger::in_root(&d);
    let f = d.join("training");
    let fam = TrainFamily::Yolo26;
    assert!(
        !l.fail("r", &f, None).unwrap(),
        "no entry is made by an end"
    );
    assert!(!d.join(FILE).exists());
    assert!(l.open("r", &f, fam).unwrap());
    assert!(!l.open("r", &f, fam).unwrap());
    assert_eq!(l.unsettled(&f).unwrap().len(), 1);
    assert!(l.unsettled(&d.join("other")).unwrap().is_empty());
    assert!(l.close("r", &f).unwrap());
    for again in [
        l.open("r", &f, fam).unwrap(),
        l.fail("r", &f, None).unwrap(),
        l.close("r", &f).unwrap(),
    ] {
        assert!(!again);
    }
    // The same run id in another folder is another run.
    assert!(l.open("r", &d.join("other"), fam).unwrap());
    let v = Ledger::in_root(&d).entries().unwrap();
    assert_eq!(v.len(), 2);
    assert_eq!((&v[0].state, &v[1].state), (&State::Closed, &State::Open));
    assert!(
        kept(&v, "r", &f, fam)
            .unwrap_err()
            .contains("was cancelled or was removed")
    );
    assert!(
        kept(&v, "x", &f, fam)
            .unwrap_err()
            .contains("no record of training run x")
    );
}

/// docs/reference/file-formats.md, "Training ledger": the spelling on disk.
#[test]
fn the_file_reads_as_documented() {
    let d = TempDir::new("ledger-format");
    let text = r#"{"format":1,"runs":[
        {"run":"a","folder":"/t","family":"yolo26","state":"open"},
        {"run":"b","folder":"/t","family":"rfdetr","state":"failed","checkpoint":
          {"path":"run/weights/best.pt","files":{"run/weights/best.pt":{"size":1,"sha256":"00"}}}},
        {"run":"c","folder":"/t","family":"dfine","state":"failed","checkpoint":null},
        {"run":"d","folder":"/t","family":"yolo11","state":"closed"}]}"#;
    put(&d.join(FILE), text.as_bytes());
    let l = Ledger::in_root(&d);
    assert_eq!(l.entries().unwrap().len(), 4);
    assert!(l.close("a", Path::new("/t")).unwrap());
    let mut want: serde_json::Value = serde_json::from_str(text).unwrap();
    want["runs"][0]["state"] = "closed".into();
    let got: serde_json::Value =
        serde_json::from_slice(&std::fs::read(d.join(FILE)).unwrap()).unwrap();
    assert_eq!(got, want);
}

/// A file that cannot be read, or of a newer version, is never written over; a damaged one is kept
/// aside and its runs are unknown.
#[test]
fn an_unusable_ledger_is_left_alone_and_a_damaged_one_set_aside() {
    let d = TempDir::new("ledger-bad");
    let l = Ledger::in_root(&d);
    let (path, f) = (d.join(FILE), d.join("training"));
    let newer = br#"{"format":2,"runs":[]}"#;
    put(&path, newer);
    assert!(l.entries().is_err());
    assert!(l.open("r", &f, TrainFamily::Yolo26).is_err());
    assert_eq!(std::fs::read(&path).unwrap(), newer);

    // A folder in its place fails every read, on every system.
    std::fs::remove_file(&path).unwrap();
    std::fs::create_dir(&path).unwrap();
    assert!(l.entries().is_err());
    assert!(l.open("r", &f, TrainFamily::Yolo26).is_err());
    assert!(path.is_dir());
    std::fs::remove_dir(&path).unwrap();

    put(&path, b"{\"format\":1,\"runs\":[{");
    assert!(l.entries().unwrap_err().contains("damaged"));
    assert_eq!(
        std::fs::read(&path).unwrap().len(),
        21,
        "a reader only reads"
    );
    assert!(l.open("r", &f, TrainFamily::Yolo26).unwrap());
    assert_eq!(l.entries().unwrap().len(), 1);
    let asides = std::fs::read_dir(&*d)
        .unwrap()
        .flatten()
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".training-runs.json.corrupt-")
        })
        .count();
    assert_eq!(asides, 1);
}

/// Several writers (the service and a command are two processes; here two handles each) lose no
/// entry.
#[test]
fn writers_at_once_lose_nothing() {
    let d = TempDir::new("ledger-writers");
    std::thread::scope(|s| {
        for w in 0..4 {
            let d = &d;
            s.spawn(move || {
                let l = Ledger::in_root(d);
                for i in 0..10 {
                    assert!(l.open(&format!("{w}-{i}"), d, TrainFamily::Yolo26).unwrap());
                }
            });
        }
    });
    assert_eq!(Ledger::in_root(&d).entries().unwrap().len(), 40);
}
