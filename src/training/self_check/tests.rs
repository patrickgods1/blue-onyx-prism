//! Tests of skipping the self-check ([`super`]): what makes a check count no longer, and the saved
//! file.

use super::*;

fn fp() -> Fingerprint {
    Fingerprint {
        env_marker_sha256: "aa".into(),
        env_marker: FileId {
            len: 10,
            mtime_ns: 1,
        },
        python: FileId {
            len: 20,
            mtime_ns: 2,
        },
        train_script_sha256: "bb".into(),
        export_script_sha256: "cc".into(),
        trainer: "ultralytics".into(),
        device: "cuda:0".into(),
        accelerator: "GTX".into(),
        platform: "windows/x86_64".into(),
        build: "0.1".into(),
    }
}

fn at(s: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(s)
}

#[test]
fn an_unchanged_fresh_check_is_skipped_and_any_doubt_runs_it() {
    let k = key("ultralytics", "cuda:0");
    let t0 = 1_000_000;
    let file = serde_json::to_vec(&with_passed(None, &k, &fp(), at(t0))).unwrap();
    let skip = |bytes: Option<&[u8]>, f: &Fingerprint, now: u64| passed_at(bytes, &k, f, at(now));
    assert_eq!(
        skip(Some(&file), &fp(), t0 + 60),
        Some(t0),
        "unchanged: skipped"
    );
    // A changed script hash, environment marker or Python: run.
    let mut f = fp();
    f.train_script_sha256 = "other".into();
    assert_eq!(skip(Some(&file), &f, t0 + 60), None, "script changed");
    let mut f = fp();
    f.export_script_sha256 = "other".into();
    assert_eq!(
        skip(Some(&file), &f, t0 + 60),
        None,
        "export script changed"
    );
    let mut f = fp();
    f.env_marker_sha256 = "other".into();
    assert_eq!(
        skip(Some(&file), &f, t0 + 60),
        None,
        "env marker bytes changed"
    );
    let mut f = fp();
    f.env_marker.mtime_ns = 9;
    assert_eq!(
        skip(Some(&file), &f, t0 + 60),
        None,
        "env rebuilt (marker rewritten)"
    );
    let mut f = fp();
    f.python.len = 21;
    assert_eq!(skip(Some(&file), &f, t0 + 60), None, "python replaced");
    let mut f = fp();
    f.accelerator = "RTX".into();
    assert_eq!(skip(Some(&file), &f, t0 + 60), None, "another GPU");
    let mut f = fp();
    f.build = "0.2".into();
    assert_eq!(skip(Some(&file), &f, t0 + 60), None, "another build");
    // Missing, damaged or other-format marker: run.
    assert_eq!(skip(None, &fp(), t0 + 60), None, "no marker");
    assert_eq!(skip(Some(b"{not json"), &fp(), t0 + 60), None, "corrupt");
    assert_eq!(skip(Some(b""), &fp(), t0 + 60), None, "empty");
    let mut newer = with_passed(None, &k, &fp(), at(t0));
    newer.format = MARKER_FORMAT + 1;
    let newer = serde_json::to_vec(&newer).unwrap();
    assert_eq!(skip(Some(&newer), &fp(), t0 + 60), None, "another format");
    // Another trainer or device has its own entry.
    assert_eq!(
        passed_at(Some(&file), &key("rfdetr", "cuda:0"), &fp(), at(t0 + 60)),
        None
    );
    assert_eq!(
        passed_at(
            Some(&file),
            &key("ultralytics", "cuda:1"),
            &fp(),
            at(t0 + 60)
        ),
        None
    );
    // Too old, or dated in the future: run.
    let max = MAX_AGE.as_secs();
    assert_eq!(skip(Some(&file), &fp(), t0 + max), Some(t0), "at the limit");
    assert_eq!(skip(Some(&file), &fp(), t0 + max + 1), None, "too old");
    assert_eq!(skip(Some(&file), &fp(), t0 - 1), None, "in the future");
}

#[test]
fn record_and_forget_keep_the_other_entries_and_repair_a_damaged_file() {
    let d = std::env::temp_dir().join(format!("bop-self-check-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    let p = d.join(MARKER_FILE);
    let (a, b) = (key("ultralytics", "cuda:0"), key("rfdetr", "cuda:0"));
    let now = SystemTime::now();
    // A damaged file is replaced by the first record.
    std::fs::write(&p, b"garbage").unwrap();
    record(&p, &a, &fp(), now).unwrap();
    record(&p, &b, &fp(), now).unwrap();
    assert!(skip_since(&p, &a, &fp(), now).is_some());
    assert!(skip_since(&p, &b, &fp(), now).is_some());
    forget(&p, &a);
    assert_eq!(skip_since(&p, &a, &fp(), now), None, "forgotten");
    assert!(skip_since(&p, &b, &fp(), now).is_some(), "the other stays");
    // Forgetting in a damaged file removes it.
    std::fs::write(&p, b"garbage").unwrap();
    forget(&p, &b);
    assert!(!p.exists());
    forget(&p, &b);
    // No temporary files left.
    let left: Vec<_> = std::fs::read_dir(&d).unwrap().flatten().collect();
    assert!(left.is_empty(), "{left:?}");
    let _ = std::fs::remove_dir_all(&d);
}
