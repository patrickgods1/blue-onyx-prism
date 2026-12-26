//! Tests of the `training` config section ([`super`]): defaults, round trips, validation, and that
//! `docs/reference/config.md` has every key.

use super::*;

#[test]
fn defaults_validate_and_round_trip() {
    let c = TrainingConfig::default();
    c.validate().unwrap();
    assert!(c.is_default());
    let text = serde_json::to_string(&c).unwrap();
    assert!(text.contains(r#""negative_share":0.15"#), "{text}");
    let back: TrainingConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    // Missing keys take their defaults.
    let partial: TrainingConfig = serde_json::from_str(r#"{"epochs": 3}"#).unwrap();
    assert_eq!(partial.epochs, Some(3));
    assert_eq!(partial.oversample, DEFAULT_OVERSAMPLE);
    assert_eq!(partial.workers, None);
    assert!(!text.contains("workers"), "{text}");
    let forced: TrainingConfig = serde_json::from_str(r#"{"workers": 0}"#).unwrap();
    assert_eq!(forced.workers, Some(0));
    forced.validate().unwrap();
    assert_eq!(
        serde_json::from_str::<TrainingConfig>(&serde_json::to_string(&forced).unwrap()).unwrap(),
        forced
    );
}

#[test]
fn the_static_cap_is_written_only_when_changed() {
    let c = TrainingConfig::default();
    assert_eq!(c.static_cap, DEFAULT_STATIC_CAP);
    assert_eq!(c.static_cap_option(), Some(20));
    assert!(!serde_json::to_string(&c).unwrap().contains("static_cap"));
    // A config without the key: the default, and a save leaves it out.
    let old: TrainingConfig = serde_json::from_str(r#"{"oversample": 2}"#).unwrap();
    assert_eq!(old.static_cap, DEFAULT_STATIC_CAP);
    assert!(!serde_json::to_string(&old).unwrap().contains("static_cap"));
    // Off, and another value: written and read back.
    for n in [0, 5] {
        let c = TrainingConfig {
            static_cap: n,
            ..TrainingConfig::default()
        };
        let text = serde_json::to_string(&c).unwrap();
        assert!(text.contains(&format!(r#""static_cap":{n}"#)), "{text}");
        assert_eq!(serde_json::from_str::<TrainingConfig>(&text).unwrap(), c);
        c.validate().unwrap();
    }
    assert_eq!(
        TrainingConfig {
            static_cap: 0,
            ..TrainingConfig::default()
        }
        .static_cap_option(),
        None
    );
    let too_many = TrainingConfig {
        static_cap: MAX_STATIC_CAP + 1,
        ..TrainingConfig::default()
    };
    assert!(
        too_many
            .validate()
            .unwrap_err()
            .to_string()
            .contains("training.static_cap")
    );
}

#[test]
fn the_ignore_mode_defaults_to_background_and_is_written_only_when_changed() {
    use crate::training::dataset::IgnoreMode;
    let c = TrainingConfig::default();
    assert_eq!(c.ignore, IgnoreMode::Background);
    assert!(!serde_json::to_string(&c).unwrap().contains("ignore"));
    let old: TrainingConfig = serde_json::from_str(r#"{"oversample": 2}"#).unwrap();
    assert_eq!(old.ignore, IgnoreMode::Background);
    let drop: TrainingConfig = serde_json::from_str(r#"{"ignore": "drop-frame"}"#).unwrap();
    assert_eq!(drop.ignore, IgnoreMode::DropFrame);
    let text = serde_json::to_string(&drop).unwrap();
    assert!(text.contains(r#""ignore":"drop-frame""#), "{text}");
    assert_eq!(serde_json::from_str::<TrainingConfig>(&text).unwrap(), drop);
    assert!(serde_json::from_str::<TrainingConfig>(r#"{"ignore": "skip"}"#).is_err());
    for m in [IgnoreMode::Background, IgnoreMode::DropFrame] {
        assert_eq!(IgnoreMode::parse(m.as_str()), Some(m));
    }
    assert_eq!(IgnoreMode::parse("Drop_Frame"), Some(IgnoreMode::DropFrame));
    assert_eq!(IgnoreMode::parse("x"), None);
    // An empty `--ignore` is a mistake, not a choice of the default.
    assert_eq!(IgnoreMode::parse(""), None);
    assert_eq!(IgnoreMode::parse("  "), None);
}

#[test]
fn validation_names_the_key() {
    let bad = |f: fn(&mut TrainingConfig)| {
        let mut c = TrainingConfig::default();
        f(&mut c);
        c.validate().unwrap_err().to_string()
    };
    assert!(bad(|c| c.epochs = Some(0)).contains("training.epochs"));
    assert!(bad(|c| c.patience = Some(MAX_EPOCHS + 1)).contains("training.patience"));
    assert!(
        bad(|c| {
            c.epochs = Some(5);
            c.patience = Some(6);
        })
        .contains("must not exceed")
    );
    assert!(bad(|c| c.negative_share = 0.95).contains("training.negative_share"));
    assert!(bad(|c| c.heldout_share = f32::NAN).contains("training.heldout_share"));
    assert!(bad(|c| c.oversample = 0).contains("training.oversample"));
    assert!(bad(|c| c.timeout_hours = 0).contains("training.timeout_hours"));
    assert!(bad(|c| c.workers = Some(MAX_WORKERS + 1)).contains("training.workers"));
    assert!(bad(|c| c.datasets = vec![PathBuf::new()]).contains("training.datasets"));
    assert!(
        bad(|c| c.synonyms = [("raccoon".to_string(), vec!["a. b".to_string()])].into())
            .contains("training.synonyms")
    );
    assert!(bad(|c| c.metric_columns = vec![String::new()]).contains("metric_columns"));
    assert!(bad(|c| c.metric_columns = vec!["x".repeat(65)]).contains("metric_columns"));
    assert!(bad(|c| c.metric_columns = vec!["a\nb".into()]).contains("metric_columns"));
    assert!(bad(|c| c.metric_columns = vec!["f2".into(), "f2".into()]).contains("twice"));
    let balance = |f: fn(&mut crate::training::dataset::Balance)| {
        let mut c = TrainingConfig::default();
        let mut b = crate::training::dataset::Balance::default();
        f(&mut b);
        c.balance = Some(b);
        c.validate().map_err(|e| e.to_string())
    };
    assert!(balance(|_| {}).is_ok());
    let e = balance(|b| b.strength = 1.5).unwrap_err();
    assert!(e.contains("training.balance.strength"), "{e}");
    assert!(balance(|b| b.strength = f32::NAN).is_err());
    assert!(
        balance(|b| b.max_repeat = 0)
            .unwrap_err()
            .contains("training.balance.max_repeat")
    );
    assert!(balance(|b| b.max_repeat = 11).is_err());
    assert!(
        balance(|b| b.cap_dominant = Some(0.5))
            .unwrap_err()
            .contains("cap_dominant")
    );
    assert!(balance(|b| b.cap_dominant = Some(f32::INFINITY)).is_err());
    assert!(balance(|b| b.cap_dominant = Some(1.0)).is_ok());
    assert!(
        bad(|c| c.metric_columns = (0..21).map(|i| format!("m{i}")).collect())
            .contains("at most 20")
    );
}

#[test]
fn metric_columns_default_round_trip_and_take_raw_names() {
    let mut c = TrainingConfig::default();
    assert_eq!(
        c.effective_metric_columns(),
        [
            "map",
            "map50",
            "iou",
            "f1",
            "f2",
            "precision",
            "recall",
            "loss"
        ]
    );
    // Not written while empty.
    assert!(
        !serde_json::to_string(&c)
            .unwrap()
            .contains("metric_columns")
    );
    c.metric_columns = vec![
        "f2".into(),
        "val/AP/raccoon".into(),
        "metrics/mAP50(B)".into(),
    ];
    c.validate().unwrap();
    let text = serde_json::to_string(&c).unwrap();
    let back: TrainingConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back.effective_metric_columns(), c.metric_columns);
    // Every known id is a valid column.
    let ids: Vec<String> = crate::training::progress::METRICS
        .iter()
        .take(MAX_METRIC_COLUMNS)
        .map(|m| m.id.to_string())
        .collect();
    validate_metric_columns(&ids).unwrap();
    for d in DEFAULT_METRIC_COLUMNS {
        assert!(crate::training::progress::metric(d).is_some(), "{d}");
    }
}

/// Every `training.*` key has a row in docs/reference/config.md: serde's field list
/// ([`crate::config::serde_fields`]), so keys written only while set are covered too.
#[test]
fn config_reference_documents_every_training_key() {
    let readme = include_str!("../../../docs/reference/config.md");
    assert!(readme.contains("| `training` |"));
    let fields = crate::config::serde_fields(TrainingConfig::deserialize);
    let c = TrainingConfig {
        dir: Some("x".into()),
        balance: Some(Default::default()),
        ..TrainingConfig::default()
    };
    let v = serde_json::to_value(c).unwrap();
    for k in v.as_object().unwrap().keys() {
        assert!(fields.contains(&k.as_str()), "{k} is not in {fields:?}");
    }
    assert!(fields.contains(&"dir") && fields.contains(&"lr_schedule"));
    let missing: Vec<&&str> = fields
        .iter()
        .filter(|k| !readme.contains(&format!("| `training.{k}` |")))
        .collect();
    assert!(
        missing.is_empty(),
        "docs/reference/config.md lacks rows for training.{missing:?}"
    );
}

#[test]
fn epochs_and_patience_fall_back_to_the_family_and_legacy_50_is_unset() {
    let c = TrainingConfig::default();
    assert!(!serde_json::to_string(&c).unwrap().contains("epochs"));
    assert_eq!(c.epochs_for(TrainFamily::Yolo26), 100);
    assert_eq!(c.patience_for(TrainFamily::Yolo26), 15);
    assert_eq!(c.epochs_for(TrainFamily::Dfine), 80);
    assert_eq!(c.patience_for(TrainFamily::Rfdetr), 10);
    // The old default, written by every save: the recommendation again.
    let old: TrainingConfig = serde_json::from_str(r#"{"epochs": 50}"#).unwrap();
    assert_eq!(old.epochs, None);
    assert!(old.is_default());
    let null: TrainingConfig = serde_json::from_str(r#"{"epochs": null}"#).unwrap();
    assert_eq!(null.epochs, None);
    let set: TrainingConfig = serde_json::from_str(r#"{"epochs": 30, "patience": 0}"#).unwrap();
    set.validate().unwrap();
    assert_eq!(set.epochs_for(TrainFamily::Rtdetrv2), 30);
    assert_eq!(set.patience_for(TrainFamily::Yolo11), 0);
    let text = serde_json::to_string(&set).unwrap();
    assert!(text.contains(r#""epochs":30,"patience":0"#), "{text}");
    // A recommended patience above a small epochs override is capped by it.
    let small: TrainingConfig = serde_json::from_str(r#"{"epochs": 8}"#).unwrap();
    assert_eq!(small.patience_for(TrainFamily::Yolo26), 8);
}

#[test]
fn learning_rate_settings_validate_round_trip_and_fit_the_family() {
    use crate::training::recipe::LrSchedule;
    let bad = |f: fn(&mut TrainingConfig)| {
        let mut c = TrainingConfig::default();
        f(&mut c);
        c.validate().unwrap_err().to_string()
    };
    for lr in [0.0, 1.0, -1e-4, f32::NAN] {
        let c = TrainingConfig {
            lr: Some(lr),
            ..TrainingConfig::default()
        };
        assert!(
            c.validate()
                .unwrap_err()
                .to_string()
                .contains("training.lr "),
            "{lr}"
        );
    }
    assert!(bad(|c| c.lr_min_factor = Some(1.5)).contains("training.lr_min_factor"));
    assert!(bad(|c| c.lr_min_factor = Some(f32::NAN)).contains("training.lr_min_factor"));
    let c: TrainingConfig =
        serde_json::from_str(r#"{"lr": 0.002, "lr_schedule": "step", "lr_min_factor": 0.2}"#)
            .unwrap();
    c.validate().unwrap();
    assert_eq!(
        (c.lr, c.lr_schedule, c.lr_min_factor),
        (Some(0.002), Some(LrSchedule::Step), Some(0.2))
    );
    let back: TrainingConfig = serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
    assert_eq!(back, c);
    assert!(serde_json::from_str::<TrainingConfig>(r#"{"lr_schedule": "exp"}"#).is_err());
    // The selected metric: absent = None and not written; a set one round-trips; an unknown
    // one is refused, naming the choices.
    use crate::training::recipe::SelectMetric;
    assert_eq!(TrainingConfig::default().select_metric, None);
    assert!(
        !serde_json::to_string(&TrainingConfig::default())
            .unwrap()
            .contains("select_metric")
    );
    let m: TrainingConfig = serde_json::from_str(r#"{"select_metric": "f0_5"}"#).unwrap();
    assert_eq!(m.select_metric, Some(SelectMetric::F05));
    let text = serde_json::to_string(&m).unwrap();
    assert!(text.contains(r#""select_metric":"f0_5""#), "{text}");
    assert_eq!(serde_json::from_str::<TrainingConfig>(&text).unwrap(), m);
    let e = serde_json::from_str::<TrainingConfig>(r#"{"select_metric": "f3"}"#)
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("f3") && e.contains("map50") && e.contains("f0_5"),
        "{e}"
    );
    assert_eq!(m.select_metric_for(None), SelectMetric::F05);
    assert_eq!(
        m.select_metric_for(Some(SelectMetric::Map)),
        SelectMetric::Map
    );
    assert_eq!(
        TrainingConfig::default().select_metric_for(None),
        SelectMetric::Map
    );
    // Unset: not written.
    let text = serde_json::to_string(&TrainingConfig::default()).unwrap();
    assert!(!text.contains("\"lr"), "{text}");
    // A schedule the family does not take falls back to its default.
    assert_eq!(
        c.lr_schedule_for(TrainFamily::Rfdetr),
        (Some(LrSchedule::Step), Some(0.2))
    );
    assert_eq!(c.lr_schedule_for(TrainFamily::Yolo26), (None, Some(0.2)));
    let lin = TrainingConfig {
        lr_schedule: Some(LrSchedule::Linear),
        lr_min_factor: Some(0.1),
        ..TrainingConfig::default()
    };
    assert_eq!(
        lin.lr_schedule_for(TrainFamily::Yolo11),
        (Some(LrSchedule::Linear), Some(0.1))
    );
    // transformers' linear schedule ends at 0: the factor is dropped, not the schedule.
    assert_eq!(
        lin.lr_schedule_for(TrainFamily::Dfine),
        (Some(LrSchedule::Linear), None)
    );
    assert_eq!(lin.lr_schedule_for(TrainFamily::Rfdetr), (None, Some(0.1)));
    // Typed values win; the stored ones fill the gaps where they suit.
    let stored = TrainingConfig {
        lr: Some(0.002),
        lr_schedule: Some(LrSchedule::Cosine),
        lr_min_factor: Some(0.05),
        ..TrainingConfig::default()
    };
    let mut r = crate::training::recipe::TrainRecipe::new(TrainFamily::Dfine, "s").unwrap();
    stored.apply_lr(&mut r, None, None, None);
    assert_eq!(
        (r.lr, r.lr_schedule, r.lr_min_factor),
        (Some(0.002), Some(LrSchedule::Cosine), Some(0.05))
    );
    r.validate().unwrap();
    // A typed linear schedule drops the stored factor (D-FINE's linear ends at 0).
    stored.apply_lr(&mut r, Some(1e-4), Some(LrSchedule::Linear), None);
    assert_eq!(
        (r.lr, r.lr_schedule, r.lr_min_factor),
        (Some(1e-4), Some(LrSchedule::Linear), None)
    );
    r.validate().unwrap();
    // Nothing stored, nothing typed: the family's defaults.
    TrainingConfig::default().apply_lr(&mut r, None, None, None);
    assert_eq!((r.lr, r.lr_schedule, r.lr_min_factor), (None, None, None));
}

#[test]
fn balance_defaults_off_and_round_trips() {
    use crate::training::dataset::{Balance, BalanceAxis};
    // An older config has no balance: off, and not written back.
    let old: TrainingConfig = serde_json::from_str(r#"{"oversample": 2}"#).unwrap();
    assert_eq!(old.balance, None);
    assert!(!serde_json::to_string(&old).unwrap().contains("balance"));
    let c: TrainingConfig = serde_json::from_str(
        r#"{"balance": {"axes": ["class", "camera-day"], "strength": 1, "cap_dominant": 3}}"#,
    )
    .unwrap();
    c.validate().unwrap();
    let b = c.balance.clone().unwrap();
    assert_eq!(
        b.axes.iter().copied().collect::<Vec<_>>(),
        [BalanceAxis::Class, BalanceAxis::CameraDay]
    );
    assert_eq!(
        (b.strength, b.max_repeat, b.cap_dominant),
        (1.0, 4, Some(3.0))
    );
    let text = serde_json::to_string(&c).unwrap();
    assert!(
        text.contains(
            r#""axes":["class","camera-day"],"strength":1.0,"max_repeat":4,"cap_dominant":3.0"#
        ),
        "{text}"
    );
    let back: TrainingConfig = serde_json::from_str(&text).unwrap();
    assert_eq!(back, c);
    assert!(Balance::default().is_off());
}

#[test]
fn dir_resolves_against_the_data_root() {
    let root = Path::new("/data");
    let mut c = TrainingConfig::default();
    assert_eq!(c.dir_in(root), root.join("training"));
    c.dir = Some("runs".into());
    assert_eq!(c.dir_in(root), root.join("runs"));
    c.dir = Some("/abs/runs".into());
    assert_eq!(c.dir_in(root), PathBuf::from("/abs/runs"));
}

#[test]
fn the_job_timeout_is_the_hours_as_a_duration() {
    let c = TrainingConfig {
        timeout_hours: 3,
        ..TrainingConfig::default()
    };
    assert_eq!(c.timeout(), std::time::Duration::from_secs(3 * 3600));
}
