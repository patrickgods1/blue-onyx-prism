//! Tests of the task records ([`super`]): their file and format, damaged and unreadable files,
//! older and newer records, and the readers that only read.

use super::*;

/// Saves create the folder, leave no temporary file, and two writers at once (the tcore-1
/// case: the service and a CLI command) never rename a mixed file into place.
#[test]
fn save_file_is_atomic_per_writer() {
    let dir = std::env::temp_dir().join(format!("bop-save-file-{}", uuid::Uuid::new_v4()));
    let path = std::sync::Arc::new(dir.join("sub").join("runs.json"));
    save_file(&path, &[serde_json::json!({"n": 0})]);
    assert_eq!(read_records::<serde_json::Value>(&path).len(), 1);
    let writers: Vec<_> = [1usize, 300]
        .into_iter()
        .map(|n| {
            let path = path.clone();
            std::thread::spawn(move || {
                let records: Vec<serde_json::Value> =
                    (0..n).map(|i| serde_json::json!({ "n": i })).collect();
                for _ in 0..50 {
                    save_file(&path, &records);
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    let text = std::fs::read(&*path).unwrap();
    let list: Vec<serde_json::Value> = serde_json::from_slice(&text).unwrap();
    assert!(matches!(list.len(), 1 | 300), "{}", list.len());
    let names: Vec<String> = std::fs::read_dir(dir.join("sub"))
        .unwrap()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .collect();
    assert_eq!(names, ["runs.json"]);
    std::fs::remove_dir_all(&dir).ok();
}

/// The pure reader takes what parses and leaves the file exactly as it was, damaged or not.
#[test]
fn read_records_only_reads() {
    let dir = std::env::temp_dir().join(format!("bop-read-records-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("runs.json");
    let listing = || -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .collect();
        v.sort();
        v
    };
    assert!(read_records::<serde_json::Value>(&path).is_empty());
    assert!(try_read_records::<serde_json::Value>(&path).is_err());
    for bytes in [&b"{ not json"[..], b"{\"a\": 1}", b""] {
        std::fs::write(&path, bytes).unwrap();
        assert!(read_records::<serde_json::Value>(&path).is_empty());
        assert!(try_read_records::<serde_json::Value>(&path).is_ok_and(|v| v.is_empty()));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
        assert_eq!(listing(), ["runs.json"]);
    }
    // A record of a newer format, and one of the wrong shape, are skipped; the rest read.
    let newer = format!("{{\"{FORMAT_KEY}\": {}}}", RECORD_FORMAT + 1);
    let text = format!("[{{\"n\": 1}}, {newer}, 7, {{\"n\": 2}}]");
    std::fs::write(&path, &text).unwrap();
    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct N {
        n: u32,
    }
    assert_eq!(read_records::<N>(&path), [N { n: 1 }, N { n: 2 }]);
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
    assert_eq!(listing(), ["runs.json"]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn overall_percent_and_describe() {
    assert_eq!(overall(1, 4, 0), 0);
    assert_eq!(overall(1, 4, 100), 25);
    assert_eq!(overall(3, 4, 50), 62);
    assert_eq!(overall(4, 4, 100), 100);
    assert_eq!(overall(9, 4, 100), 100);
    let mut r = TaskRecord {
        id: "x".into(),
        kind: TaskKind::Import,
        title: "import".into(),
        created: String::new(),
        state: RunState::Running,
        stage: Some("extracting frames".into()),
        step: 2,
        steps: 5,
        percent: 30,
        detail: "12 frames".into(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    };
    assert_eq!(r.describe(), "extracting frames (2/5): 12 frames");
    r.state = RunState::Paused;
    assert_eq!(r.describe(), "paused (extracting frames 2/5): 12 frames");
    r.state = RunState::Cancelled;
    assert_eq!(r.describe(), "cancelled");
    r.summary = Some("kept 7 labelled frames".into());
    assert_eq!(r.describe(), "cancelled: kept 7 labelled frames");
    r.summary = None;
    r.state = RunState::Failed;
    r.error = Some("boom".into());
    assert_eq!(r.describe(), "failed while extracting frames: boom");
    // An error that starts with what its stage already says says it once.
    r.stage = Some("checking fold 3 of 4".into());
    r.error = Some("fold 3 of 4: training failed".into());
    assert_eq!(
        r.describe(),
        "failed while checking fold 3 of 4: training failed"
    );
    assert_eq!(after_stage("extracting frames", "frames: none"), "none");
    assert_eq!(after_stage("checking fold 3 of 4", "boom: x"), "boom: x");
}

#[test]
fn the_newest_finished_tasks_are_kept_and_busy_ones_always() {
    let mut tasks: Vec<TaskRecord> = Vec::new();
    // A queued and a running task among the oldest, then 2 more finished than the cap.
    for i in 0..MAX_FINISHED_TASKS + 4 {
        let mut r = record(&format!("t{i}"));
        r.state = match i {
            1 => RunState::Queued,
            2 => RunState::Running,
            3 => RunState::Failed,
            _ => RunState::Done,
        };
        tasks.push(r);
    }
    cap_finished(&mut tasks);
    let ids: Vec<&str> = tasks.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(tasks.len(), MAX_FINISHED_TASKS + 2);
    assert_eq!(
        ids[..3],
        ["t1", "t2", "t4"],
        "t0 and t3 were the oldest finished"
    );
    assert_eq!(
        tasks.iter().filter(|r| !r.state.is_busy()).count(),
        MAX_FINISHED_TASKS
    );
    assert_eq!(*ids.last().unwrap(), format!("t{}", MAX_FINISHED_TASKS + 3));
    // Under the cap nothing goes, busy or not.
    let before = tasks.clone();
    cap_finished(&mut tasks);
    assert_eq!(tasks, before);
    let mut busy: Vec<TaskRecord> = (0..MAX_FINISHED_TASKS + 5)
        .map(|i| {
            let mut r = record(&format!("q{i}"));
            r.state = RunState::Queued;
            r
        })
        .collect();
    cap_finished(&mut busy);
    assert_eq!(busy.len(), MAX_FINISHED_TASKS + 5);
}

#[test]
fn a_tasks_json_from_before_uses_still_parses() {
    let old = r#"[{"id":"a","kind":"autolabel","title":"t","created":"c","state":"done",
            "step":1,"steps":1,"percent":100}]"#;
    let r: Vec<TaskRecord> = serde_json::from_str(old).unwrap();
    assert!(r[0].uses.is_empty());
    let json = serde_json::to_string(&r[0]).unwrap();
    assert!(!json.contains("uses"), "{json}");
}

#[test]
fn a_dataset_check_round_trips_as_refine_beside_older_records() {
    assert_eq!(TaskKind::Refine.as_str(), "refine");
    let mut r = record("c");
    r.kind = TaskKind::Refine;
    let json = serde_json::to_string(&r).unwrap();
    assert!(json.contains(r#""kind":"refine""#), "{json}");
    assert_eq!(serde_json::from_str::<TaskRecord>(&json).unwrap(), r);
    // Each kind's spelling is its serde name.
    for k in [
        TaskKind::Import,
        TaskKind::Autolabel,
        TaskKind::Overlaps,
        TaskKind::Refine,
    ] {
        assert_eq!(
            serde_json::to_value(k).unwrap(),
            serde_json::Value::from(k.as_str())
        );
    }
    // A file of an older build (no format, no uses) with a refine record of this one: all load.
    let dir = scratch("refine");
    let p = dir.join(TASKS_FILE);
    let old = r#"[{"id":"a","kind":"overlaps","title":"t","created":"c","state":"done",
            "step":1,"steps":1,"percent":100}]"#;
    let mut list: Vec<serde_json::Value> = serde_json::from_str(old).unwrap();
    list.push(serde_json::to_value(&r).unwrap());
    std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
    let back = load_records(&p);
    assert_eq!(
        back.iter().map(|x| x.kind).collect::<Vec<_>>(),
        [TaskKind::Overlaps, TaskKind::Refine]
    );
    assert!(asides(&p).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn records_round_trip_and_busy_ones_are_interrupted() {
    let dir = std::env::temp_dir().join(format!("bop-tasks-{}", uuid::Uuid::new_v4()));
    let p = tasks_file(&dir.join("runs.json"));
    assert!(p.ends_with(TASKS_FILE));
    let r = TaskRecord {
        id: "a".into(),
        kind: TaskKind::Autolabel,
        title: "t".into(),
        created: "c".into(),
        state: RunState::Paused,
        stage: None,
        step: 0,
        steps: 3,
        percent: 0,
        detail: String::new(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    };
    let json = serde_json::to_string(&r).unwrap();
    assert!(json.contains(r#""state":"paused""#), "{json}");
    assert_eq!(serde_json::from_str::<TaskRecord>(&json).unwrap(), r);
    save_records(&p, &[r]);
    let back = load_records(&p);
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].state, RunState::Failed);
    assert!(back[0].error.as_deref().unwrap().contains("interrupted"));
    let _ = std::fs::remove_dir_all(&dir);
}

fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("bop-records-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn record(id: &str) -> TaskRecord {
    TaskRecord {
        id: id.into(),
        kind: TaskKind::Import,
        title: "import".into(),
        created: String::new(),
        state: RunState::Done,
        stage: None,
        step: 1,
        steps: 1,
        percent: 100,
        detail: String::new(),
        log: vec![],
        summary: None,
        result: None,
        error: None,
        finished: None,
        after: None,
        uses: Vec::new(),
    }
}

/// The `<name>.corrupt-<time>` files beside `path`, oldest name first.
fn asides(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().unwrap().to_str().unwrap().to_string();
    let mut v: Vec<PathBuf> = std::fs::read_dir(path.parent().unwrap())
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with(&format!("{name}.corrupt-"))
        })
        .collect();
    v.sort();
    v
}

#[test]
fn a_missing_file_is_an_empty_history() {
    let dir = scratch("missing");
    let p = dir.join(TASKS_FILE);
    assert!(load_records(&p).is_empty());
    assert!(asides(&p).is_empty());
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_file_goes_aside_and_the_next_save_cannot_touch_it() {
    // Cut by a crash, emptied by one, or not the list this version writes.
    for bytes in [&b"[{\"id\":\"cut"[..], b"", b"{\"id\": \"x\"}", b"\xff\xfe"] {
        let dir = scratch("corrupt");
        let p = dir.join(TASKS_FILE);
        std::fs::write(&p, bytes).unwrap();
        // A reader leaves it where it is; the owner's load moves it.
        assert!(load_records(&p).is_empty());
        assert_eq!(std::fs::read(&p).unwrap(), bytes);
        assert!(asides(&p).is_empty());
        assert!(open_records(&p).records.is_empty());
        assert!(!p.exists(), "moved, not copied");
        let aside = asides(&p);
        assert_eq!(aside.len(), 1);
        assert_eq!(std::fs::read(&aside[0]).unwrap(), bytes);
        save_records(&p, &[record("a")]);
        assert_eq!(open_records(&p).records.len(), 1);
        assert_eq!(std::fs::read(&aside[0]).unwrap(), bytes, "still there");
        assert_eq!(asides(&p).len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

/// A read that fails says nothing about the file: antivirus or a backup can hold it for a
/// moment. It stays where it is, and nothing is saved over it.
#[test]
fn a_file_that_cannot_be_read_stays_and_is_not_written_over() {
    let dir = scratch("unreadable");
    let p = dir.join(TASKS_FILE);
    // Reading a folder fails on every OS, with something other than "not found".
    std::fs::create_dir(&p).unwrap();
    let l: Loaded<TaskRecord> = load_or_move_aside(&p);
    assert!(l.records.is_empty());
    assert!(!l.writable);
    assert!(p.exists());
    assert!(asides(&p).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_record_this_build_cannot_read_stays_aside_and_the_rest_load() {
    let dir = scratch("one-record");
    let p = dir.join(TASKS_FILE);
    // What a downgrade finds: a kind added by a later version.
    let mut newer = serde_json::to_value(record("newer")).unwrap();
    newer["kind"] = "transcode".into();
    let list = serde_json::json!([record("a"), newer, record("b")]);
    std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
    let ids = |v: &[TaskRecord]| v.iter().map(|r| r.id.clone()).collect::<Vec<_>>();
    // A reader skips it and copies nothing.
    assert_eq!(ids(&load_records(&p)), ["a", "b"]);
    assert!(asides(&p).is_empty());
    let own = || open_records(&p).records;
    assert_eq!(ids(&own()), ["a", "b"]);
    let aside = asides(&p);
    assert_eq!(aside.len(), 1);
    let kept: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(&aside[0]).unwrap()).unwrap();
    assert_eq!(kept, [newer.clone()]);
    // Loading again (the owner opens the folder once more, after a restart) adds no copy.
    assert_eq!(ids(&own()), ["a", "b"]);
    assert_eq!(asides(&p).len(), 1);
    // The next save drops it from the file, not from the disk.
    save_records(&p, &own());
    assert_eq!(ids(&own()), ["a", "b"]);
    assert_eq!(asides(&p).len(), 1);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn saved_records_carry_their_format_and_the_file_stays_a_bare_list() {
    let dir = scratch("format");
    let p = dir.join(TASKS_FILE);
    let mut r = record("a");
    r.uses = vec!["sam3".into()];
    save_records(&p, &[r.clone(), record("b")]);
    let text = std::fs::read_to_string(&p).unwrap();
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let list = v.as_array().expect("a bare JSON list");
    assert!(
        list.iter().all(|x| x[FORMAT_KEY] == RECORD_FORMAT),
        "{text}"
    );
    assert_eq!(
        text.matches("\"format\"").count(),
        2,
        "once per record: {text}"
    );
    assert!(
        serde_json::to_value(&r).unwrap().get(FORMAT_KEY).is_none(),
        "the record has no field of that name: the stamp is the only one"
    );
    // This build reads it back unchanged...
    assert_eq!(load_records(&p), [r.clone(), record("b")]);
    // ...and so does a reader that knows no `format` and ignores unknown fields, as 0.2.0
    // did (today's struct, read the old way: the whole file as one list).
    let old_way: Vec<TaskRecord> = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    assert_eq!(old_way, [r, record("b")]);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_record_of_a_later_format_is_set_aside_unread_and_the_rest_load() {
    let dir = scratch("later-format");
    let p = dir.join(TASKS_FILE);
    let stamp = |id: &str, format: serde_json::Value| {
        let mut v = serde_json::to_value(record(id)).unwrap();
        v[FORMAT_KEY] = format;
        v
    };
    // A later format parses as a record here, and is still not read: its fields may mean
    // something else now. A field this build does not know is fine at a known format.
    let mut known = stamp("known", RECORD_FORMAT.into());
    known["later_field"] = "ignored".into();
    let later = stamp("later", (RECORD_FORMAT + 1).into());
    let odd = stamp("odd", "1".into());
    let list = serde_json::json!([
        record("old"),
        known,
        later.clone(),
        odd.clone(),
        stamp("zero", 0.into())
    ]);
    std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
    let l = load_or_move_aside::<TaskRecord>(&p);
    let ids: Vec<&str> = l.records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, ["old", "known", "zero"]);
    assert!(l.writable, "the unread ones are safe aside");
    let aside = asides(&p);
    assert_eq!(aside.len(), 1);
    let kept: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(&aside[0]).unwrap()).unwrap();
    assert_eq!(kept, [later, odd]);
    assert!(
        record_format(&stamp("x", (RECORD_FORMAT + 1).into()))
            .unwrap_err()
            .contains(&format!("this version reads format {RECORD_FORMAT}"))
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_second_corrupt_file_does_not_replace_the_first() {
    let dir = scratch("twice");
    let p = dir.join(TASKS_FILE);
    std::fs::write(&p, b"first").unwrap();
    open_records(&p);
    std::fs::write(&p, b"second").unwrap();
    open_records(&p);
    let texts: std::collections::BTreeSet<Vec<u8>> = asides(&p)
        .iter()
        .map(|a| std::fs::read(a).unwrap())
        .collect();
    assert_eq!(
        texts,
        [b"first".to_vec(), b"second".to_vec()]
            .into_iter()
            .collect()
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// QA-187 / QA-058: a damaged file that cannot be renamed (Windows: another process holds
/// it) is copied once: the first load copies it and stays writable, a second load adds no
/// copy, and a save then replaces the original.
#[test]
fn a_damaged_file_that_cannot_be_renamed_is_copied_once() {
    let dir = scratch("held");
    let p = dir.join(TASKS_FILE);
    std::fs::write(&p, b"[{\"id\":\"cut").unwrap();
    let held = |_: &Path, _: &Path| -> std::io::Result<()> {
        Err(std::io::Error::other("held by another process"))
    };
    let l = load_checked::<TaskRecord>(&p, &held);
    assert!(l.records.is_empty());
    assert!(
        l.writable,
        "a copy is safe aside: the file may be written over"
    );
    assert_eq!(std::fs::read(&p).unwrap(), b"[{\"id\":\"cut", "still there");
    let aside = asides(&p);
    assert_eq!(aside.len(), 1);
    assert_eq!(std::fs::read(&aside[0]).unwrap(), b"[{\"id\":\"cut");
    // The file is still held and still damaged: no second copy.
    let l = load_checked::<TaskRecord>(&p, &held);
    assert!(l.writable);
    assert_eq!(asides(&p), aside);
    save_records(&p, &[record("a")]);
    assert_eq!(load_records(&p), [record("a")]);
    assert_eq!(asides(&p), aside);
    let _ = std::fs::remove_dir_all(&dir);
}

/// quality extra 22: a reader never shows another process's live job as interrupted. While a
/// second handle holds `.queue.lock` (what the owner's process does), a running record reads
/// as running; with the lock free it reads interrupted; the file is never written.
#[test]
fn a_reader_keeps_a_live_owners_busy_record_and_never_writes() {
    let dir = scratch("reader-owner");
    let p = dir.join(TASKS_FILE);
    let mut r = record("live");
    r.state = RunState::Running;
    save_records(&p, &[r]);
    let before = std::fs::read(&p).unwrap();
    // No lock file at all: no queue of this version ever owned the folder.
    assert_eq!(load_records(&p)[0].state, RunState::Failed);
    assert!(
        !queue_lock_file(&p).exists(),
        "a reader creates no lock file"
    );
    let held = QueueLock::try_take(&queue_lock_file(&p), std::time::Duration::ZERO)
        .unwrap()
        .expect("free");
    assert!(queue_owned(&queue_lock_file(&p)));
    assert_eq!(load_records(&p)[0].state, RunState::Running);
    assert!(
        QueueLock::try_take(&queue_lock_file(&p), std::time::Duration::ZERO)
            .unwrap()
            .is_none(),
        "one owner at a time"
    );
    drop(held);
    assert!(!queue_owned(&queue_lock_file(&p)));
    let shown = load_records(&p);
    assert_eq!(shown[0].state, RunState::Failed);
    assert!(
        shown[0]
            .error
            .as_deref()
            .unwrap()
            .starts_with("interrupted")
    );
    assert_eq!(std::fs::read(&p).unwrap(), before, "the file is unchanged");
    assert!(
        queue_lock_file(&p).exists(),
        "the lock file is never deleted"
    );
    let _ = std::fs::remove_dir_all(&dir);
}

/// A reader that says what it does not know names the file, or the asides an earlier load left: what it did
/// not get may exist. It moves and writes nothing.
#[test]
fn a_known_read_says_why_records_may_be_missing() {
    let dir = crate::test_dirs::TempDir::new("records-known");
    let p = dir.join(TASKS_FILE);
    let shown = p.display().to_string();
    let k = read_known::<TaskRecord>(&p);
    assert!(!k.there && k.unknown.is_none() && k.records.is_empty());

    save_records(&p, &[record("a")]);
    let k = read_known::<TaskRecord>(&p);
    assert!(k.there && k.unknown.is_none());
    assert_eq!(k.records, [record("a")]);

    let mut newer = serde_json::to_value(record("b")).unwrap();
    newer[FORMAT_KEY] = (RECORD_FORMAT + 1).into();
    let list = [serde_json::to_value(record("a")).unwrap(), newer];
    std::fs::write(&p, serde_json::to_vec(&list).unwrap()).unwrap();
    let k = read_known::<TaskRecord>(&p);
    assert_eq!(k.records, [record("a")]);
    let why = k.unknown.unwrap();
    assert!(why.contains("holds 1 record(s) this version cannot read") && why.contains(&shown));

    std::fs::write(&p, "[{\"id\":").unwrap();
    let k = read_known::<TaskRecord>(&p);
    assert!(k.there && k.records.is_empty());
    assert!(
        k.unknown
            .unwrap()
            .starts_with(&format!("{shown} is damaged"))
    );
    assert!(asides(&p).is_empty(), "a reader only reads");

    // Set aside by the owner's load: the next file is whole, and still not everything.
    assert!(open_records(&p).records.is_empty());
    save_records(&p, &[record("c")]);
    let k = read_known::<TaskRecord>(&p);
    assert_eq!(k.records, [record("c")]);
    let aside = asides(&p)[0].display().to_string();
    assert!(k.unknown.unwrap().contains(&aside));

    // A folder in its place fails every read, on every system.
    std::fs::remove_file(&p).unwrap();
    std::fs::create_dir(&p).unwrap();
    let k = read_known::<TaskRecord>(&p);
    assert!(k.there);
    assert!(k.unknown.unwrap().contains("cannot be read"));
}

/// A lock file that cannot be opened tells nothing: the folder counts as owned, and nobody is named.
#[test]
fn a_lock_file_that_cannot_be_opened_has_an_unknown_holder() {
    let dir = crate::test_dirs::TempDir::new("records-holder");
    let lock = queue_lock_file(&dir.join(TASKS_FILE));
    assert!(matches!(queue_holder(&lock), Holder::Nobody));
    let held = QueueLock::try_take(&lock, std::time::Duration::ZERO)
        .unwrap()
        .expect("free");
    assert!(matches!(queue_holder(&lock), Holder::Queue));
    drop(held);
    assert!(matches!(queue_holder(&lock), Holder::Nobody));
    std::fs::remove_file(&lock).unwrap();
    std::fs::create_dir(&lock).unwrap();
    assert!(matches!(queue_holder(&lock), Holder::Unknown(_)));
    assert!(queue_owned(&lock));
}
