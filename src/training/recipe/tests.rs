//! Tests of the training recipe ([`super`]): defaults and starting points per family, validation,
//! model names and the metric that selects the best epoch.

use super::*;

/// The prepared short side of every family: RF-DETR's equal rfdetr 1.11.2's own
/// `draft_size_for_transforms("train", imgsz, multi_scale=.., expanded_scales=True,
/// scale_jitter=True)` for every size at its default, 384 and 640 px, multi-scale on and off
/// (printed from the installed package); Ultralytics 1.5 x imgsz rounded up; transformers
/// imgsz.
#[test]
fn prepared_short_side_per_family() {
    // (size, imgsz, multi-scale on, off)
    let rfdetr = [
        ("nano", 384, 600, 600),
        ("nano", 640, 800, 640),
        ("small", 384, 600, 600),
        ("small", 512, 672, 600),
        ("small", 640, 800, 640),
        ("medium", 384, 600, 600),
        ("medium", 576, 736, 600),
        ("medium", 640, 800, 640),
        ("base", 384, 616, 600),
        ("base", 560, 840, 600),
        ("base", 640, 896, 640),
        ("large", 384, 600, 600),
        ("large", 640, 800, 640),
        ("large", 704, 864, 704),
    ];
    for (size, imgsz, on, off) in rfdetr {
        let r = TrainRecipe {
            imgsz,
            ..TrainRecipe::new(TrainFamily::Rfdetr, size).unwrap()
        };
        assert_eq!(r.prepared_short_side(true), on, "{size} {imgsz} on");
        assert_eq!(r.prepared_short_side(false), off, "{size} {imgsz} off");
    }
    for f in [
        TrainFamily::Yolo26,
        TrainFamily::Yolo11,
        TrainFamily::Yolov8,
    ] {
        for (imgsz, want) in [(640, 960), (384, 576), (321, 482), (1536, 2304)] {
            let r = TrainRecipe {
                imgsz,
                ..TrainRecipe::new(f, f.sizes()[0]).unwrap()
            };
            // Multi-scale is RF-DETR's only.
            assert_eq!(r.prepared_short_side(true), want, "{f:?} {imgsz}");
            assert_eq!(r.prepared_short_side(false), want, "{f:?} {imgsz}");
        }
    }
    for f in [TrainFamily::Rtdetrv2, TrainFamily::Dfine] {
        for imgsz in [640, 384, 800] {
            let r = TrainRecipe {
                imgsz,
                ..TrainRecipe::new(f, f.sizes()[0]).unwrap()
            };
            assert_eq!(r.prepared_short_side(true), imgsz, "{f:?} {imgsz}");
            assert_eq!(r.prepared_short_side(false), imgsz, "{f:?} {imgsz}");
        }
    }
}

#[test]
fn defaults_follow_the_family() {
    let r = TrainRecipe::new(TrainFamily::Rfdetr, "small").unwrap();
    assert_eq!((r.size.as_str(), r.imgsz, r.batch), ("small", 512, 4));
    assert_eq!(r.label(), "rfdetr-small");
    assert_eq!(r.base().unwrap().id, "train-base:rfdetr-small");
    r.validate().unwrap();
    let y = TrainRecipe::new(TrainFamily::Yolo26, "nano").unwrap();
    assert_eq!((y.size.as_str(), y.imgsz, y.batch), ("n", 640, 8));
    assert_eq!(y.base().unwrap().id, "model:yolo26n");
    assert!(TrainRecipe::new(TrainFamily::Dfine, "n").is_err());
    assert_eq!(
        y.default_name("night", "20261022-1930"),
        "night-yolo26n-20261022-1930"
    );
    assert_eq!(
        TrainRecipe::new(TrainFamily::Rtdetrv2, "s")
            .unwrap()
            .default_name("custom", "x"),
        "custom-rt-detrv2-s-x"
    );
}

#[test]
fn validation_rejects_bad_values() {
    let base = TrainRecipe::new(TrainFamily::Yolo11, "s").unwrap();
    let bad = |f: fn(&mut TrainRecipe)| {
        let mut r = base.clone();
        f(&mut r);
        r.validate().unwrap_err().to_string()
    };
    assert!(bad(|r| r.imgsz = 650).contains("multiple of 32"));
    assert!(bad(|r| r.imgsz = 64).contains("between 160"));
    assert!(bad(|r| r.epochs = 0).contains("epochs"));
    assert!(bad(|r| r.patience = r.epochs + 1).contains("patience"));
    assert!(bad(|r| r.batch = 0).contains("batch"));
    assert!(bad(|r| r.lr = Some(2.0)).contains("learning rate"));
    assert!(bad(|r| r.lr = Some(f32::NAN)).contains("learning rate"));
    assert!(bad(|r| r.augment.gray = 1.5).contains("grayscale"));
    assert!(bad(|r| r.size = "small".into()).contains("spelled 's'"));
    assert!(bad(|r| r.size = "q".into()).contains("no size"));
    assert!(bad(|r| r.base_weights = Some("train-base:rfdetr-nano".into())).contains("not YOLO11"));
    assert!(bad(|r| r.base_weights = Some("model:yolo26s".into())).contains("not YOLO11"));
    assert!(bad(|r| r.base_weights = Some("nope".into())).contains("unknown base weights"));
    let mut ok = base.clone();
    ok.base_weights = Some("model:yolo11m".into());
    ok.validate().unwrap();
    // RF-DETR base: patch 14 x 4 windows.
    let mut rf = TrainRecipe::new(TrainFamily::Rfdetr, "base").unwrap();
    rf.imgsz = 640;
    assert!(
        rf.validate()
            .unwrap_err()
            .to_string()
            .contains("multiple of 56")
    );
    rf.imgsz = 672;
    rf.validate().unwrap();
}

#[test]
fn recipe_round_trips_as_json() {
    let mut r = TrainRecipe::new(TrainFamily::Rtdetrv2, "m").unwrap();
    r.lr = Some(2e-4);
    r.augment = Augment::NIGHT;
    let text = serde_json::to_string(&r).unwrap();
    assert!(text.contains(r#""family":"rtdetrv2""#), "{text}");
    let back: TrainRecipe = serde_json::from_str(&text).unwrap();
    assert_eq!(back, r);
    assert!(!r.augment.is_off());
}

#[test]
fn recommended_starting_points_per_family() {
    let row = |f| {
        let r = recommended(f);
        (r.epochs, r.patience, r.min_epochs, r.min_delta, r.lr)
    };
    for f in [
        TrainFamily::Yolo26,
        TrainFamily::Yolo11,
        TrainFamily::Yolov8,
    ] {
        assert_eq!(row(f), (100, 15, 10, 0.001, None), "{f}");
    }
    assert_eq!(row(TrainFamily::Rfdetr), (100, 10, 10, 0.001, None));
    for f in [TrainFamily::Rtdetrv2, TrainFamily::Dfine] {
        assert_eq!(row(f), (80, 10, 10, 0.001, None), "{f}");
    }
    assert_eq!(recommended(TrainFamily::Rfdetr).min_delta_f64(), 0.001);
    for f in TrainFamily::ALL {
        let r = TrainRecipe::new(f, f.sizes()[0]).unwrap();
        let rec = recommended(f);
        assert_eq!(
            (r.epochs, r.patience, r.lr),
            (rec.epochs, rec.patience, rec.lr)
        );
        assert!(r.early_stopping(), "{f}");
        r.validate().unwrap();
        assert_eq!(rec.smooth, 3, "{f}");
    }
}

#[test]
fn a_small_validation_split_doubles_only_a_recommended_patience() {
    let r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    assert!(r.patience_recommended);
    assert_eq!(
        r.convergence_patience(16),
        (
            20,
            "convergence (by the classes with at least 20 validation boxes, every class \
                 when none has): 16 validation images (< 50): patience 20 instead of 10; mAP \
                 averaged over the last 3 epochs"
                .into()
        )
    );
    // 50 images and more: as recommended.
    assert_eq!(
        r.convergence_patience(50),
        (
            10,
            "convergence (by the classes with at least 20 validation boxes, every class \
                 when none has): 50 validation images: patience 10; mAP averaged over the last 3 \
                 epochs"
                .into()
        )
    );
    // `iou` is pooled over every class: no class sentence.
    let iou = TrainRecipe {
        select_metric: SelectMetric::Iou,
        ..r.clone()
    };
    assert_eq!(
        iou.convergence_patience(50).1,
        "convergence: 50 validation images: patience 10; IoU averaged over the last 3 epochs"
    );
    // The hints and the line name the same class floor as the benchmark and the script.
    let floor = format!(
        "at least {} validation boxes",
        crate::benchmark::metrics::MIN_CLASS_GT
    );
    for o in SELECT_METRICS {
        if o.metric != SelectMetric::Iou {
            assert!(o.hint.contains(&floor), "{}", o.hint);
        }
    }
    // Capped by the epochs.
    let short = TrainRecipe {
        epochs: 15,
        ..r.clone()
    };
    assert_eq!(short.convergence_patience(16).0, 15);
    // A typed patience (also one equal to the recommendation) is kept; so is 0 (off).
    let typed = TrainRecipe {
        patience_recommended: false,
        ..r.clone()
    };
    let (p, line) = typed.convergence_patience(16);
    assert_eq!(p, 10);
    assert!(line.contains("patience 10 (set)"), "{line}");
    let off = TrainRecipe {
        patience: 0,
        ..r.clone()
    };
    assert_eq!(off.convergence_patience(16).0, 0);
    // The flag is written only when set; an old recipe reads as typed.
    let mut v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["patience_recommended"], true);
    v.as_object_mut().unwrap().remove("patience_recommended");
    let old: TrainRecipe = serde_json::from_value(v).unwrap();
    assert!(!old.patience_recommended);
    assert!(
        !serde_json::to_string(&typed)
            .unwrap()
            .contains("patience_recommended")
    );
}

#[test]
fn rfdetr_gets_a_lower_learning_rate_on_a_small_training_split() {
    let r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    let small = r.effective_lr(312).unwrap();
    assert_eq!(
        (small.lr, small.encoder, small.small_dataset),
        (5e-5, Some(7.5e-5), true)
    );
    // The script gets the decimal text.
    assert_eq!(
        (small.lr.to_string(), small.encoder.unwrap().to_string()),
        ("0.00005".into(), "0.000075".into())
    );
    assert_eq!(
        r.lr_line(312),
        "lr: 0.00005, encoder 0.000075 (312 unique training frames < 1000: lower than RF-DETR's \
             default 0.0001 for small datasets); schedule cosine (default), final factor 0.1 (default)"
    );
    // 1000 unique frames and more: rfdetr's defaults.
    assert_eq!(r.effective_lr(SMALL_TRAIN_IMAGES), None);
    assert_eq!(
        r.lr_line(1000),
        "lr: 1000 unique training frames: the trainer's default; schedule cosine (default), final factor 0.1 (default)"
    );
    // A typed rate wins at any size, with the encoder at 1.5x.
    let typed = TrainRecipe {
        lr: Some(1e-4),
        ..r.clone()
    };
    for n in [10, 5000] {
        let l = typed.effective_lr(n).unwrap();
        assert_eq!(
            (l.lr, l.encoder, l.small_dataset),
            (1e-4, Some(1.5e-4), false)
        );
        assert_eq!(l.encoder.unwrap().to_string(), "0.00015");
    }
    assert!(
        typed
            .lr_line(10)
            .starts_with("lr: 0.0001, encoder 0.00015 (set); schedule cosine")
    );
    // Other families: the typed rate only, never an encoder rate.
    let y = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
    assert_eq!(y.effective_lr(10), None);
    let y = TrainRecipe {
        lr: Some(0.01),
        ..y
    };
    assert_eq!(
        y.effective_lr(10),
        Some(LearningRate {
            lr: 0.01,
            encoder: None,
            small_dataset: false
        })
    );
    assert_eq!(
        y.lr_line(10),
        "lr: 0.01 (set); schedule linear (default), final factor 0.01 (default)"
    );
}

#[test]
fn lr_schedules_are_checked_per_family() {
    use LrSchedule::*;
    let with = |f: TrainFamily, s: Option<LrSchedule>, k: Option<f32>| {
        let mut r = TrainRecipe::new(f, f.sizes()[0]).unwrap();
        r.lr_schedule = s;
        r.lr_min_factor = k;
        r.validate().map_err(|e| e.to_string())
    };
    // Defaults: YOLO linear 0.01, RF-DETR cosine 0.1, RT-DETRv2 / D-FINE cosine 0.
    for (f, d, k) in [
        (TrainFamily::Yolo26, Linear, 0.01),
        (TrainFamily::Yolo11, Linear, 0.01),
        (TrainFamily::Yolov8, Linear, 0.01),
        (TrainFamily::Rfdetr, Cosine, 0.1),
        (TrainFamily::Rtdetrv2, Cosine, 0.0),
        (TrainFamily::Dfine, Cosine, 0.0),
    ] {
        let r = TrainRecipe::new(f, f.sizes()[0]).unwrap();
        assert_eq!(
            (r.effective_lr_schedule(), r.effective_lr_min_factor()),
            (d, k),
            "{f}"
        );
        assert_eq!(lr_schedules(f).allowed[0], d, "{f}");
        with(f, None, None).unwrap();
        with(f, Some(Cosine), Some(0.0)).unwrap();
        with(f, Some(d), Some(1.0)).unwrap();
        for bad in [-0.1, 1.5, f32::NAN] {
            let e = with(f, None, Some(bad)).unwrap_err();
            assert!(e.contains("final learning rate factor"), "{f} {e}");
        }
    }
    with(TrainFamily::Yolo26, Some(Linear), Some(0.05)).unwrap();
    let e = with(TrainFamily::Yolo26, Some(Step), None).unwrap_err();
    assert!(
        e.contains("YOLO26 has no 'step'") && e.contains("linear or cosine"),
        "{e}"
    );
    with(TrainFamily::Rfdetr, Some(Step), Some(0.2)).unwrap();
    let e = with(TrainFamily::Rfdetr, Some(Linear), None).unwrap_err();
    assert!(e.contains("cosine or step"), "{e}");
    with(TrainFamily::Dfine, Some(Linear), None).unwrap();
    with(TrainFamily::Dfine, Some(Linear), Some(0.0)).unwrap();
    assert!(with(TrainFamily::Dfine, Some(Step), None).is_err());
    let e = with(TrainFamily::Rtdetrv2, Some(Linear), Some(0.1)).unwrap_err();
    assert!(e.contains("always decays to 0"), "{e}");
    // Default factor 0.1 with cosine: transformers' cosine_with_min_lr.
    with(TrainFamily::Rtdetrv2, None, Some(0.1)).unwrap();
    // The log line names the set values.
    let mut r = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
    r.lr_schedule = Some(Cosine);
    r.lr_min_factor = Some(0.05);
    assert_eq!(
        r.lr_line(10),
        "lr: 10 unique training frames: the trainer's default; schedule cosine (set), final factor \
             0.05 (set)"
    );
    let mut rf = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    rf.lr_schedule = Some(Step);
    assert!(
        rf.lr_line(5000)
            .ends_with("schedule step (set), anneal factor 0.1 (default)"),
        "{}",
        rf.lr_line(5000)
    );
    // Labels and parsing.
    assert_eq!(
        default_lr_label(TrainFamily::Yolo11),
        "auto (optimizer picks)"
    );
    assert_eq!(
        default_lr_label(TrainFamily::Rfdetr),
        "1e-4 (5e-5 under 1000 unique frames)"
    );
    assert_eq!(default_lr_label(TrainFamily::Dfine), "1e-4");
    for s in LrSchedule::ALL {
        assert_eq!(LrSchedule::parse(s.as_str()), Some(s));
        assert_eq!(
            serde_json::to_string(&s).unwrap(),
            format!("\"{}\"", s.as_str())
        );
    }
    assert_eq!(LrSchedule::parse(" Cosine "), Some(Cosine));
    assert_eq!(LrSchedule::parse("default"), None);
    // Written only when set; an older recipe reads as unset.
    let text = serde_json::to_string(&r).unwrap();
    assert!(
        text.contains(r#""lr_schedule":"cosine","lr_min_factor":0.05"#),
        "{text}"
    );
    let back: TrainRecipe = serde_json::from_str(&text).unwrap();
    assert_eq!(back, r);
    let plain =
        serde_json::to_string(&TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap()).unwrap();
    assert!(!plain.contains("lr_schedule") && !plain.contains("lr_min_factor"));
}

#[test]
fn rfdetr_anneals_half_its_patience_at_least_five_epochs() {
    let mut r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    assert_eq!((r.epochs, r.patience), (100, 10));
    assert_eq!(r.anneal_epochs(), 5);
    r.patience = 20;
    assert_eq!(r.anneal_epochs(), 10);
    r.patience = 15;
    assert_eq!(r.anneal_epochs(), 8);
    r.patience = 4;
    assert_eq!(r.anneal_epochs(), 5);
    // Early stopping off: nothing to anneal before.
    r.patience = 0;
    assert_eq!(r.anneal_epochs(), 0);
    r.patience = 100;
    assert_eq!(r.anneal_epochs(), 0);
    // Other trainers' schedules already decay.
    for f in [
        TrainFamily::Yolo26,
        TrainFamily::Yolo11,
        TrainFamily::Yolov8,
        TrainFamily::Rtdetrv2,
        TrainFamily::Dfine,
    ] {
        let size = f.sizes()[0];
        assert_eq!(TrainRecipe::new(f, size).unwrap().anneal_epochs(), 0, "{f}");
    }
}

#[test]
fn patience_bounds_and_early_stopping() {
    let mut r = TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap();
    r.epochs = 10;
    r.patience = 10;
    r.validate().unwrap();
    assert!(!r.early_stopping(), "patience = epochs never fires");
    r.patience = 0;
    r.validate().unwrap();
    assert!(!r.early_stopping());
    r.patience = 3;
    assert!(r.early_stopping());
    r.patience = 11;
    assert!(
        r.validate()
            .unwrap_err()
            .to_string()
            .contains("patience (11)")
    );
    // A recipe queued before `patience` existed: off.
    let mut v = serde_json::to_value(&r).unwrap();
    v.as_object_mut().unwrap().remove("patience");
    let old: TrainRecipe = serde_json::from_value(v).unwrap();
    assert_eq!(old.patience, 0);
}

#[test]
fn labels_parse_to_family_and_size() {
    assert_eq!(parse_label("yolo26n"), Some((TrainFamily::Yolo26, "n")));
    assert_eq!(parse_label("YOLOv8m"), Some((TrainFamily::Yolov8, "m")));
    assert_eq!(parse_label("yolo11-x"), Some((TrainFamily::Yolo11, "x")));
    assert_eq!(
        parse_label("rfdetr-nano"),
        Some((TrainFamily::Rfdetr, "nano"))
    );
    assert_eq!(
        parse_label("rf-detr-s"),
        Some((TrainFamily::Rfdetr, "small"))
    );
    assert_eq!(
        parse_label("rt-detrv2-s"),
        Some((TrainFamily::Rtdetrv2, "s"))
    );
    assert_eq!(parse_label("d-fine-l"), Some((TrainFamily::Dfine, "l")));
    assert_eq!(parse_label("deimv2-s"), None);
    assert_eq!(parse_label("rfdetr-xl"), None);
    assert_eq!(parse_label("yolo26q"), None);
    for f in TrainFamily::ALL {
        for s in f.sizes() {
            assert_eq!(parse_label(&f.base_name(s)), Some((f, *s)), "{f} {s}");
        }
    }
}

#[test]
fn model_names_are_url_safe() {
    valid_model_name("night-yolo26n-20261022-1930").unwrap();
    for bad in ["", ".hidden", "a/b", "a b", "x?y", &"a".repeat(65)] {
        assert!(valid_model_name(bad).is_err(), "{bad}");
    }
}

// QA-098: Windows device names are refused on every OS (the model file would be the device).
#[test]
fn model_names_that_are_windows_device_names_are_refused() {
    for bad in ["NUL", "com1", "aux.v2", "Con", "lpt9.onnx"] {
        let e = valid_model_name(bad).unwrap_err().to_string();
        assert!(e.contains("Windows device name"), "{bad}: {e}");
    }
    for ok in ["console", "com10", "nullable", "my-aux"] {
        valid_model_name(ok).unwrap();
    }
}

#[test]
fn select_metrics_are_one_list() {
    let ids: Vec<&str> = SELECT_METRICS.iter().map(|o| o.metric.id()).collect();
    assert_eq!(ids, ["map", "map50", "f1", "f2", "f0_5", "iou"]);
    assert_eq!(SELECT_METRICS[0].metric, SelectMetric::default());
    for o in SELECT_METRICS {
        let info = crate::training::progress::metric(o.metric.id())
            .unwrap_or_else(|| panic!("{} is not a metric id", o.metric.id()));
        assert_eq!(o.metric.short(), info.short);
        assert_eq!(info.higher_better, Some(true), "{}", o.metric.id());
        assert!(!o.label.is_empty() && !o.hint.is_empty());
        assert_eq!(SelectMetric::parse(o.metric.id()), Some(o.metric));
        // The serialized form is the id.
        assert_eq!(
            serde_json::to_value(o.metric).unwrap(),
            serde_json::json!(o.metric.id())
        );
    }
    assert_eq!(SelectMetric::parse(" F2 "), Some(SelectMetric::F2));
    assert_eq!(SelectMetric::parse("f3"), None);
    assert_eq!(SelectMetric::parse(""), None);
    let e = select_metric_error("f3");
    assert_eq!(e, "'f3' is not one of map, map50, f1, f2, f0_5, iou");
    // The hints say what each one trades.
    let hint = |m: SelectMetric| {
        SELECT_METRICS
            .iter()
            .find(|o| o.metric == m)
            .unwrap()
            .hint
            .to_ascii_lowercase()
    };
    assert!(hint(SelectMetric::F2).contains("catching objects over false alarms"));
    assert!(hint(SelectMetric::F05).contains("fewer false alarms over catching objects"));
    assert!(hint(SelectMetric::Iou).contains("ignores missed objects"));
    assert!(hint(SelectMetric::Iou).contains("misses more"));
}

#[test]
fn the_select_metric_is_kept_only_when_set() {
    let mut r = TrainRecipe::new(TrainFamily::Rfdetr, "nano").unwrap();
    assert_eq!(r.select_metric, SelectMetric::Map);
    let plain = serde_json::to_string(&r).unwrap();
    assert!(!plain.contains("select_metric"), "{plain}");
    // A recipe queued before the setting existed.
    let old: TrainRecipe = serde_json::from_str(&plain).unwrap();
    assert_eq!(old.select_metric, SelectMetric::Map);
    assert!(
        r.convergence_patience(100)
            .1
            .contains("mAP averaged over the last 3 epochs")
    );
    r.select_metric = SelectMetric::F05;
    let text = serde_json::to_string(&r).unwrap();
    assert!(text.contains(r#""select_metric":"f0_5""#), "{text}");
    assert_eq!(serde_json::from_str::<TrainRecipe>(&text).unwrap(), r);
    assert!(
        r.convergence_patience(10)
            .1
            .contains("F0.5 averaged over the last 3 epochs")
    );
}

#[test]
fn build_recipe_layers_typed_over_saved_over_recommended() {
    let cap = crate::training::capability::host_for_tests();
    let none = RecipeInputs {
        epochs: None,
        patience: None,
        imgsz: None,
        batch: None,
        lr: None,
        lr_schedule: None,
        lr_min_factor: None,
        select_metric: None,
        augment: Augment::default(),
        multi_scale: MultiScale::default(),
    };
    let saved = crate::training::config::TrainingConfig::default();
    let r = build_recipe(TrainFamily::Yolo26, "n", &none, &saved, &cap).unwrap();
    assert_eq!(r.epochs, recommended(TrainFamily::Yolo26).epochs);
    assert!(r.patience_recommended && r.patience <= r.epochs);
    assert!(r.batch <= 16);
    let typed = RecipeInputs {
        epochs: Some(12),
        patience: Some(4),
        imgsz: Some(480),
        batch: Some(3),
        lr: Some(0.002),
        lr_schedule: Some(LrSchedule::Cosine),
        lr_min_factor: Some(0.05),
        select_metric: Some(SelectMetric::default()),
        augment: Augment::NIGHT,
        multi_scale: MultiScale::default(),
    };
    let r = build_recipe(TrainFamily::Yolo26, "n", &typed, &saved, &cap).unwrap();
    assert_eq!((r.epochs, r.patience, r.imgsz, r.batch), (12, 4, 480, 3));
    assert!(!r.patience_recommended);
    assert_eq!(r.lr, Some(0.002));
    assert_eq!(r.augment, Augment::NIGHT);
    assert!(build_recipe(TrainFamily::Dfine, "n", &typed, &saved, &cap).is_err());
}
