//! Tests of the `collect` config section ([`super`]): defaults, round trips and validation, a
//! missing dataset folder told from a new one, and that `docs/reference/config.md` has every key.

use super::*;

/// What is said of the names in this `collect` section that are no setting; None without any.
fn unknown(section: &serde_json::Value) -> Option<String> {
    let text = serde_json::json!({ "collect": section }).to_string();
    crate::config::unknown_keys(&text).map(|names| names.line())
}

/// A section with every optional key set (each bucket with a margin and a night interval:
/// [`RawBucket`] reads them on every bucket, validation refuses them there).
fn known_shape() -> serde_json::Value {
    let mut c = CollectConfig {
        dir: Some("d".into()),
        review_dir: Some("r".into()),
        hidden_classes: vec![DEFAULT_CLASSES[0].to_string()],
        size_floor: Some(super::super::labels::SizeFloor {
            px: 10.0,
            input: 384,
        }),
        ..CollectConfig::default()
    };
    for b in Bucket::ALL {
        let bc = c.buckets.get_mut(b);
        bc.margin = Some(DEFAULT_NEAR_MARGIN);
        bc.night_interval_s = Some(DEFAULT_EMPTY_NIGHT_INTERVAL_S);
    }
    serde_json::to_value(&c).unwrap()
}

/// P1: one rule for a folder that is not there: the default may be made, a chosen one in a
/// parent that is there, a chosen review folder never.
#[test]
fn a_missing_folder_is_told_from_one_still_to_be_made() {
    let root = crate::test_dirs::TempDir::new("absent");
    let with = |dir: Option<PathBuf>, review: Option<PathBuf>| CollectConfig {
        dir,
        review_dir: review,
        ..CollectConfig::default()
    };
    let collect = |c: &CollectConfig| CollectSettings::from_config(c, &root).folder_problem();
    let review = |c: &CollectConfig| c.review_folder_problem(&c.resolved_review_dir(&root));
    let gone = root.join("drive/dataset");
    for (c, missing) in [
        (with(None, None), false),
        (with(Some(PathBuf::new()), Some(PathBuf::new())), false),
        (with(Some(root.join("new")), None), false),
        (with(Some("new".into()), None), false),
        (with(Some(gone.clone()), None), true),
    ] {
        assert_eq!(collect(&c).is_some(), missing, "{:?}", c.dir);
        assert_eq!(review(&c).is_some(), missing, "{:?}", c.dir);
    }
    let c = with(None, Some(root.join("other")));
    assert_eq!(collect(&c), None);
    assert!(
        review(&c)
            .unwrap()
            .starts_with("The folder under review is not available: ")
    );
    let p = collect(&with(Some(gone.clone()), None)).unwrap();
    assert_eq!(
        p,
        format!(
            "The dataset folder is not available: {} ({}, the folder above it, does not \
                 exist); connect the drive, create this folder if it is new, or choose another \
                 folder.",
            gone.display(),
            root.join("drive").display()
        )
    );
    // A file in its place is no folder.
    std::fs::write(root.join("new"), b"x").unwrap();
    assert!(collect(&with(Some(root.join("new")), None)).is_some());
}

/// Review round 1 of P1: something else that writes on the drive (saved images, say) makes the
/// drive's folder again. A dataset folder this process saw, or said is missing, is then still
/// missing; only the folder itself being there ends it. The default folder is made as ever.
#[test]
fn a_folder_that_was_there_is_never_taken_for_a_new_one() {
    let root = crate::test_dirs::TempDir::unmade("known");
    let drive = root.join("drive");
    std::fs::create_dir_all(&drive).unwrap();
    let ask = |dir: &Path| dataset_folder_problem(dir, Absent::MakeInParent);
    // Seen, then its drive went and the drive's folder was made again.
    let seen = drive.join("seen");
    std::fs::create_dir(&seen).unwrap();
    assert_eq!(ask(&seen), None);
    std::fs::remove_dir(&seen).unwrap();
    let p = ask(&seen).unwrap();
    assert!(p.contains(&seen.display().to_string()), "{p}");
    assert!(p.contains("create this folder if it is new"), "{p}");
    // Reported missing with its parent gone, never seen; the parent is made.
    let late = root.join("late/dataset");
    let p = ask(&late).unwrap();
    assert!(p.contains(&root.join("late").display().to_string()), "{p}");
    std::fs::create_dir(root.join("late")).unwrap();
    assert!(ask(&late).is_some());
    std::fs::create_dir(&late).unwrap();
    assert_eq!(ask(&late), None, "the folder itself ends it");
    // A new folder in a parent that is there may be made, however often it is asked for.
    let new = drive.join("new");
    for _ in 0..2 {
        assert_eq!(ask(&new), None);
    }
    // Once: made and gone again before anyone looked, it is not made a second time.
    make_dataset_folder(&new).unwrap();
    std::fs::remove_dir(&new).unwrap();
    assert!(make_dataset_folder(&new).is_err());
    assert!(!new.exists() && ask(&new).is_some());
    // The default folder is made again.
    let default = root.join("dataset");
    for _ in 0..2 {
        assert_eq!(dataset_folder_problem(&default, Absent::Make), None);
        make_dataset_folder(&default).unwrap();
        assert_eq!(dataset_folder_problem(&default, Absent::Make), None);
        // Also when it was named in the config before.
        assert_eq!(ask(&default), None);
        std::fs::remove_dir(&default).unwrap();
        assert!(make_dataset_folder(&default).is_err());
    }
}

/// Review round 2: a folder another thread makes between two looks is there, not gone and no link
/// that leads nowhere, for the one that makes it too and for the one that only asks.
#[test]
fn a_folder_made_between_two_looks_is_there() {
    let root = crate::test_dirs::TempDir::new("twice");
    for i in 0..1000 {
        let dir = root.join(i.to_string());
        assert_eq!(dataset_folder_problem(&dir, Absent::MakeInParent), None);
        let start = std::sync::Barrier::new(9);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    start.wait();
                    make_dataset_folder(&dir).unwrap();
                });
            }
            start.wait();
            assert_eq!(dataset_folder_problem(&dir, Absent::MakeInParent), None);
        });
    }
}

/// Review round 1 of P1: a link whose target is gone (a dataset folder that links to a drive) is a
/// missing folder whatever may be made there: nothing can be.
#[cfg(unix)]
#[test]
fn a_link_to_a_folder_that_is_gone_is_a_missing_folder() {
    let root = crate::test_dirs::TempDir::new("link");
    let target = root.join("drive");
    let link = root.join("dataset");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    for absent in [Absent::Make, Absent::MakeInParent, Absent::Never] {
        for link in [&link, &root.join("dataset/"), &root.join("dataset/.")] {
            let p = dataset_folder_problem(link, absent).unwrap();
            assert!(p.contains("a link to a folder"), "{}: {p}", link.display());
            assert!(!p.contains("create this folder"), "{p}");
        }
        std::fs::create_dir(&target).unwrap();
        assert_eq!(dataset_folder_problem(&link, absent), None, "{absent:?}");
        std::fs::remove_dir(&target).unwrap();
    }
}

#[test]
fn set_review_dir_keeps_another_folder_and_drops_the_dataset_folder() {
    let root = crate::test_dirs::TempDir::unmade("review-dir");
    std::fs::create_dir_all(root.join(DEFAULT_DIR_NAME)).unwrap();
    let mut c = crate::config::Config {
        download_dir: Some(root.to_path_buf()),
        ..crate::config::Config::default()
    };
    let other = root.join("imports").join("a");
    set_review_dir(&mut c, Some(other.clone())).unwrap();
    assert_eq!(c.collect.review_dir, Some(other));
    set_review_dir(&mut c, Some(root.join(DEFAULT_DIR_NAME))).unwrap();
    assert_eq!(c.collect.review_dir, None, "the dataset folder itself");
    set_review_dir(&mut c, Some(DEFAULT_DIR_NAME.into())).unwrap();
    assert_eq!(c.collect.review_dir, None, "relative to the data root");
    set_review_dir(&mut c, Some("imports/b".into())).unwrap();
    assert_eq!(c.collect.review_dir, Some(PathBuf::from("imports/b")));
    set_review_dir(&mut c, Some(PathBuf::new())).unwrap();
    assert_eq!(c.collect.review_dir, None);
}

#[test]
fn defaults() {
    let c = CollectConfig::default();
    assert!(!c.enabled);
    assert!(c.is_default());
    assert_eq!(c.max_gb, 5.0);
    assert_eq!(c.max_age_days, 90);
    assert_eq!(c.dedup_hamming, 6);
    assert_eq!(c.classes.len(), 14);
    assert_eq!(c.classes[7], "raccoon");
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
    assert_eq!(c.buckets.empty.night_interval_s, None);
    let e = Bucket::Empty;
    assert_eq!(c.buckets.empty.interval_for(e, Scene::Day), 600);
    assert_eq!(c.buckets.empty.interval_for(e, Scene::Night), 120);
    assert_eq!(c.buckets.empty.interval_for(e, Scene::Ir), 120);
    assert_eq!(c.buckets.positive.night_interval_s, None);
    assert_eq!(
        c.buckets
            .positive
            .interval_for(Bucket::Positive, Scene::Night),
        30
    );
    // Never stricter than the day interval.
    let mut b = c.buckets.empty.clone();
    b.per_camera_min_interval_s = 30;
    assert_eq!(b.interval_for(e, Scene::Night), 30);
    b.per_camera_min_interval_s = 0;
    assert_eq!(b.interval_for(e, Scene::Ir), 0);
    b.night_interval_s = Some(500);
    assert_eq!(
        b.interval_for(e, Scene::Ir),
        500,
        "an explicit value is kept"
    );
    assert!(
        !serde_json::to_string(&c)
            .unwrap()
            .contains("night_interval")
    );
    assert_eq!(c.buckets.near_margin(), 0.1);
    assert!(Bucket::ALL.iter().all(|b| c.buckets.get(*b).enabled));
    c.validate(Path::new("/data")).unwrap();
    assert_eq!(
        c.resolved_dir(Path::new("/data")),
        Path::new("/data").join("dataset")
    );
    assert_eq!(
        c.resolved_review_dir(Path::new("/data")),
        Path::new("/data").join("dataset")
    );
    let r = CollectConfig {
        review_dir: Some("imports/drive".into()),
        ..CollectConfig::default()
    };
    assert_eq!(
        r.resolved_review_dir(Path::new("/data")),
        Path::new("/data").join("imports/drive")
    );
    assert!(!r.is_default());
    assert!(
        !serde_json::to_string(&CollectConfig::default())
            .unwrap()
            .contains("review_dir")
    );
    assert_eq!(c.max_bytes(), 5 * 1024 * 1024 * 1024);
}

#[test]
fn partial_buckets_keep_their_own_defaults() {
    let c: CollectConfig = serde_json::from_str(
        r#"{"enabled": true, "buckets": {"empty": {"enabled": false}, "near_threshold": {"margin": 0.05}}}"#,
    )
    .unwrap();
    assert!(c.enabled);
    assert!(!c.buckets.empty.enabled);
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
    assert_eq!(c.buckets.near_margin(), 0.05);
    assert_eq!(
        c.buckets.positive,
        BucketConfig::default_for(Bucket::Positive)
    );
    c.validate(Path::new("/data")).unwrap();
}

#[test]
fn the_night_interval_parses_round_trips_and_is_checked() {
    let c: CollectConfig =
        serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": 0}}}"#).unwrap();
    assert_eq!(c.buckets.empty.night_interval_s, Some(0));
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
    assert_eq!(c.buckets.empty.interval_for(Bucket::Empty, Scene::Ir), 0);
    c.validate(Path::new("/data")).unwrap();
    let back: CollectConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
    assert_eq!(back, c);
    let c: CollectConfig =
        serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": 30}}}"#).unwrap();
    assert!(
        serde_json::to_string(&c)
            .unwrap()
            .contains("\"night_interval\":30")
    );
    let none: CollectConfig = serde_json::from_str(r#"{"buckets": {"empty": {}}}"#).unwrap();
    assert_eq!(
        none.buckets.empty.night_interval_s, None,
        "absent = default"
    );
    let null: CollectConfig =
        serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": null}}}"#).unwrap();
    assert_eq!(null.buckets.empty.night_interval_s, None);
    assert_eq!(
        unknown(&serde_json::json!({"buckets": {"empty": {"night_interval": 5}}})),
        None
    );
    let mut bad = CollectConfig::default();
    bad.buckets.empty.night_interval_s = Some(MAX_INTERVAL_S + 1);
    assert!(
        bad.validate(Path::new("/data"))
            .unwrap_err()
            .to_string()
            .contains("collect.buckets.empty.night_interval")
    );
    let mut bad = CollectConfig::default();
    bad.buckets.positive.night_interval_s = Some(5);
    assert!(
        bad.validate(Path::new("/data"))
            .unwrap_err()
            .to_string()
            .contains("only empty has a night interval")
    );
}

#[test]
fn round_trip_with_clean_numbers() {
    let mut c = CollectConfig {
        enabled: true,
        dir: Some("frames".into()),
        max_gb: 0.5,
        max_age_days: 30,
        dedup_hamming: 4,
        ..CollectConfig::default()
    };
    c.buckets.positive.rate = 0.3;
    c.buckets.near_threshold.margin = Some(0.15);
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains("\"rate\":0.3,"), "{text}");
    assert!(text.contains("\"margin\":0.15"), "{text}");
    assert!(text.contains("\"max_gb\":0.5"), "{text}");
    let back: CollectConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    assert_eq!(
        back.resolved_dir(Path::new("/data")),
        Path::new("/data").join("frames")
    );
}

#[test]
fn validation_names_the_field() {
    let root = Path::new("/data");
    let bad = |edit: &dyn Fn(&mut CollectConfig), needle: &str| {
        let mut c = CollectConfig::default();
        edit(&mut c);
        let e = c.validate(root).unwrap_err().to_string();
        assert!(e.contains(needle), "{e} lacks {needle}");
    };
    bad(&|c| c.max_gb = 0.0, "collect.max_gb");
    bad(&|c| c.max_gb = f32::NAN, "collect.max_gb");
    bad(&|c| c.max_age_days = 5000, "collect.max_age_days");
    bad(&|c| c.dedup_hamming = 33, "collect.dedup_hamming");
    bad(
        &|c| c.buckets.empty.rate = 1.5,
        "collect.buckets.empty.rate",
    );
    bad(
        &|c| c.buckets.suppressed.per_camera_min_interval_s = MAX_INTERVAL_S + 1,
        "collect.buckets.suppressed.per_camera_min_interval_s",
    );
    bad(
        &|c| c.buckets.near_threshold.margin = Some(0.0),
        "collect.buckets.near_threshold.margin",
    );
    bad(
        &|c| c.buckets.positive.margin = Some(0.1),
        "only near_threshold has a margin",
    );
    bad(&|c| c.dir = Some("../x".into()), "collect.dir");
    bad(&|c| c.dir = Some("/etc/frames".into()), "system directory");
    bad(&|c| c.classes.clear(), "collect.classes");
    bad(&|c| c.classes.push("person".into()), "listed twice");
    bad(&|c| c.classes.push(" cow".into()), "not a valid class name");
    bad(&|c| c.classes.push("a\nb".into()), "not a valid class name");
    bad(
        &|c| c.hidden_classes = vec!["unicorn".into()],
        "collect.hidden_classes",
    );
    bad(
        &|c| c.hidden_classes = vec!["bird".into(), "Bird".into()],
        "listed twice",
    );
}

#[test]
fn hidden_classes_are_listed_classes_and_pruned_with_them() {
    let mut c = CollectConfig {
        hidden_classes: vec!["BIRD".into(), "skunk".into()],
        ..CollectConfig::default()
    };
    c.validate(Path::new("/data")).unwrap();
    let text = serde_json::to_string(&c).unwrap();
    assert!(
        text.contains("\"hidden_classes\":[\"BIRD\",\"skunk\"]"),
        "{text}"
    );
    assert_eq!(serde_json::from_str::<CollectConfig>(&text).unwrap(), c);
    assert!(
        !serde_json::to_string(&CollectConfig::default())
            .unwrap()
            .contains("hidden_classes"),
        "not written when empty"
    );
    c.classes.retain(|x| x != "skunk");
    c.hidden_classes.push("bird".into());
    c.prune_hidden();
    assert_eq!(c.hidden_classes, ["bird"], "the list's spelling, once");
    c.validate(Path::new("/data")).unwrap();
}

#[test]
fn config_round_trip_and_validation() {
    let mut c = crate::config::Config::default();
    assert!(
        !c.saved_text().unwrap().contains("collect"),
        "default not written"
    );
    c.collect.enabled = true;
    c.collect.buckets.empty.per_camera_min_interval_s = 300;
    c.collect.buckets.positive.rate = 0.25;
    let text = c.saved_text().unwrap();
    assert!(text.contains("\"collect\""), "{text}");
    let back: crate::config::Config = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    assert_eq!(back.saved_text().unwrap(), text);
    back.validate().unwrap();
    c.collect.dedup_hamming = 99;
    let e = c.validate().unwrap_err().to_string();
    assert!(e.contains("collect.dedup_hamming"), "{e}");
}

/// Every key of the section has a row in docs/reference/config.md (`| `collect.<key>` |`).
#[test]
fn config_reference_documents_every_collect_key() {
    let readme = include_str!("../../../docs/reference/config.md");
    // serde's field list of the derived (`remote = "Self"`) deserializer, so keys written
    // only while set are covered too; it holds every key of a fully set section.
    let fields = crate::config::serde_fields(CollectConfig::deserialize);
    let serde_json::Value::Object(m) = known_shape() else {
        panic!("not an object")
    };
    for k in m.keys() {
        assert!(fields.contains(&k.as_str()), "{k} is not in {fields:?}");
    }
    assert!(fields.contains(&"size_floor") && fields.contains(&"review_dir"));
    assert!(readme.contains("| `collect` |"));
    let missing: Vec<&&str> = fields
        .iter()
        .filter(|k| !readme.contains(&format!("| `collect.{k}` |")))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/reference/config.md lacks collect.{missing:?}"
    );
    for b in Bucket::ALL {
        assert!(
            readme.contains(&format!("`{}`", b.as_str())),
            "docs/reference/config.md lacks {b:?}"
        );
    }
}

#[test]
fn unknown_keys_are_ignored_and_named() {
    let text = r#"{"enable": true, "max_gb": 2, "buckets": {"positives": {},
            "empty": {"interval": 5, "enabled": false}, "near_threshold": {"margin": 0.2}}}"#;
    let c: CollectConfig = serde_json::from_str(text).unwrap();
    assert!(!c.enabled, "the misspelt key changes nothing");
    assert_eq!(c.max_gb, 2.0);
    assert!(
        !c.buckets.empty.enabled,
        "known keys beside an unknown one still apply"
    );
    assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
    assert_eq!(c.buckets.near_margin(), 0.2);
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    let said = unknown(&v).unwrap();
    let names = "3 settings that this version does not know: \"collect.buckets.empty.interval\", \
                 \"collect.buckets.positives\" and \"collect.enable\"";
    assert!(said.contains(names), "{said}");
    // Every key a full section writes is known, a margin on any bucket included.
    let full = known_shape();
    assert_eq!(unknown(&full), None);
    assert!(full["dir"].is_string() && full["hidden_classes"].is_array());
    assert_eq!(
        unknown(&serde_json::json!({"buckets": {"empty": {"margin": 0.1}}})),
        None
    );
    // A wrong type is still an error, naming the section.
    let e = serde_json::from_str::<CollectConfig>(r#"{"max_gb": "big"}"#)
        .unwrap_err()
        .to_string();
    assert!(e.starts_with("collect: "), "{e}");
}

#[test]
fn a_config_with_a_new_collect_key_loads_and_keeps_the_known_ones() {
    let c: crate::config::Config = serde_json::from_str(
        r#"{"port": 4100, "collect": {"enabled": true, "later_setting": {"x": 1},
                "buckets": {"empty": {"rate": 0.5, "later_bucket_key": true}}}}"#,
    )
    .unwrap();
    assert_eq!(c.port, 4100);
    assert!(c.collect.enabled);
    assert_eq!(c.collect.buckets.empty.rate, 0.5);
    c.validate().unwrap();
    let text = c.saved_text().unwrap();
    assert!(!text.contains("later_"), "not written back: {text}");
}

#[test]
fn the_size_floor_is_off_by_default_round_trips_and_is_bounded() {
    use super::super::labels::SizeFloor;
    let c = CollectConfig::default();
    assert_eq!(c.size_floor, None);
    assert!(
        !serde_json::to_string(&c).unwrap().contains("size_floor"),
        "not written while off: exports and configs of everyone else stay as they were"
    );
    let text = r#"{"size_floor": {"px": 10, "input": 384}}"#;
    let on: CollectConfig = serde_json::from_str(text).unwrap();
    assert_eq!(
        on.size_floor,
        Some(SizeFloor {
            px: 10.0,
            input: 384
        })
    );
    assert_eq!(unknown(&serde_json::from_str(text).unwrap()), None);
    let back: CollectConfig = serde_json::from_str(&serde_json::to_string(&on).unwrap()).unwrap();
    assert_eq!(back, on);
    on.validate(Path::new("/data")).unwrap();
    // A key inside it this version does not know is named, not refused.
    let later = serde_json::json!({"size_floor": {"px": 10, "input": 384, "later": 1}});
    let said = unknown(&later).unwrap();
    assert!(said.contains("\"collect.size_floor.later\""), "{said}");
    assert!(serde_json::from_value::<CollectConfig>(later).is_ok());
    let bad = |px: f32, input: u32| {
        CollectConfig {
            size_floor: Some(SizeFloor { px, input }),
            ..CollectConfig::default()
        }
        .validate(Path::new("/data"))
        .map_err(|e| e.to_string())
    };
    for (px, input) in [(1.0, 64), (64.0, 4096), (8.5, 640)] {
        bad(px, input).unwrap();
    }
    for (px, input, key) in [
        (0.5, 384, "collect.size_floor.px"),
        (64.5, 384, "collect.size_floor.px"),
        (f32::NAN, 384, "collect.size_floor.px"),
        (10.0, 63, "collect.size_floor.input"),
        (10.0, 4097, "collect.size_floor.input"),
    ] {
        let e = bad(px, input).unwrap_err();
        assert!(e.contains(key), "{px} {input}: {e}");
    }
}

#[test]
fn dedup_mode_reads_both_and_dhash_and_falls_back_to_both() {
    let read = |v: serde_json::Value| -> CollectConfig {
        serde_json::from_value(serde_json::json!({"dedup_mode": v})).unwrap()
    };
    assert_eq!(CollectConfig::default().dedup_mode, DedupMode::Both);
    assert_eq!(read("both".into()).dedup_mode, DedupMode::Both);
    assert_eq!(read("dhash".into()).dedup_mode, DedupMode::Dhash);
    // An unknown value (or type) does not fail the config: `both`, with a warning.
    assert_eq!(read("blocks".into()).dedup_mode, DedupMode::Both);
    assert_eq!(read(3.into()).dedup_mode, DedupMode::Both);
    for m in [DedupMode::Both, DedupMode::Dhash] {
        assert_eq!(DedupMode::parse(m.as_str()), Some(m));
        let c = CollectConfig {
            dedup_mode: m,
            ..CollectConfig::default()
        };
        let v = serde_json::to_value(&c).unwrap();
        assert_eq!(v["dedup_mode"], m.as_str());
        assert_eq!(
            serde_json::from_value::<CollectConfig>(v)
                .unwrap()
                .dedup_mode,
            m
        );
    }
    assert_eq!(DedupMode::parse("Both"), None);
}
