//! Tests of the pipeline variants ([`super`]): their spelling, what the config gives them, and the
//! model a result belongs to.

use super::*;

#[test]
fn parses_lists_with_mode_commas() {
    let v = parse_variants("none, filters,pre:clahe,pre:gamma:0.6,night-pre:clahe:3,4").unwrap();
    let names: Vec<&str> = v.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "none",
            "filters",
            "pre:clahe",
            "pre:gamma:0.6",
            "night-pre:clahe:3,4"
        ]
    );
    assert!(v[0].is_plain());
    assert!(v[1].filters && v[1].preprocess.is_none());
    assert_eq!(v[2].preprocess, Some(Preprocess::CLAHE));
    assert_eq!(v[3].preprocess, Some(Preprocess::Gamma(0.6)));
    assert_eq!(
        v[4].night_preprocess,
        Some(Preprocess::Clahe {
            clip: 3.0,
            tiles: 4
        })
    );
    let combo = parse_variant("filters+night-pre:grayscale").unwrap();
    assert!(combo.filters);
    assert_eq!(combo.night_preprocess, Some(Preprocess::Grayscale));
}

#[test]
fn rejects_bad_variants() {
    for bad in [
        "",
        "pre:sharpen",
        "blur",
        "filters,filters",
        "filters+filters",
        "pre:clahe+pre:none",
        "pre:gamma:0",
    ] {
        assert!(parse_variants(bad).is_err(), "{bad}");
    }
}

#[test]
fn filters_resolve_from_the_config_else_the_preset() {
    let config = Config::default();
    let m = ModelConfig::default();
    let spec = parse_variant("filters").unwrap();
    let v = spec.resolve(&config, Some(&m), "m").unwrap().unwrap();
    assert_eq!(v.filters, Some(night_default_filters()));
    assert_eq!(v.filters_source, Some("night-default preset"));
    assert!(
        v.describe().contains("night threshold 0.5"),
        "{}",
        v.describe()
    );

    let config = Config {
        night_confidence_threshold: Some(0.7),
        ..Config::default()
    };
    let v = spec.resolve(&config, Some(&m), "m").unwrap().unwrap();
    assert_eq!(v.filters.unwrap().night_confidence_threshold, Some(0.7));
    assert_eq!(v.filters_source, Some("configured"));
    // A --model file gets the global rules.
    let v = spec.resolve(&config, None, "m").unwrap().unwrap();
    assert_eq!(v.filters.unwrap().night_confidence_threshold, Some(0.7));

    assert!(
        parse_variant("none")
            .unwrap()
            .resolve(&config, None, "m")
            .unwrap()
            .is_none()
    );
    let pre = parse_variant("night-pre:clahe")
        .unwrap()
        .resolve(&config, None, "m")
        .unwrap()
        .unwrap();
    assert!(pre.filters.is_none());
    assert_eq!(pre.modes().preprocess, Preprocess::None);
    assert_eq!(pre.modes().night_preprocess, Some(Preprocess::CLAHE));
    assert_eq!(
        variant_name("IPcam-general", &pre),
        "IPcam-general+night-pre:clahe"
    );
}

#[test]
fn verify_variants_parse_and_resolve() {
    let v = parse_variants("verify:yolo26s,filters+verify:YOLO26S").unwrap();
    assert_eq!(v[0].verify.as_deref(), Some("yolo26s"));
    assert!(!v[0].is_plain() && !v[0].filters);
    assert!(v[1].filters);
    assert_eq!(v[1].name, "filters+verify:yolo26s");
    assert!(parse_variant("verify:").is_err());
    assert!(parse_variant("verify:a+verify:b").is_err());

    let dir = std::env::temp_dir().join(format!("bop-variant-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["a.onnx", "b.onnx"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    let entry = |n: &str| ModelConfig {
        name: Some(n.into()),
        path: dir.join(format!("{n}.onnx")),
        ..ModelConfig::default()
    };
    let mut a = entry("a");
    a.verify = Some(VerifyConfig {
        min_confidence: 0.6,
        ..VerifyConfig::with_model("B")
    });
    let config = Config {
        models: vec![a.clone(), entry("b")],
        ..Config::default()
    };
    let spec = parse_variant("verify:b").unwrap();
    let r = spec.resolve(&config, Some(&a), "a").unwrap().unwrap();
    let vv = r.verify.as_ref().unwrap();
    assert_eq!(vv.config.min_confidence, 0.6);
    assert_eq!(vv.source, "configured");
    assert_eq!(vv.job.name, "b");
    assert!(r.filters.is_none());
    assert!(
        r.describe()
            .contains("verify (configured): B verifies person"),
        "{}",
        r.describe()
    );
    // A --model file (no entry): the defaults.
    let r = spec.resolve(&config, None, "x").unwrap().unwrap();
    let vv = r.verify.unwrap();
    assert_eq!(vv.config, VerifyConfig::with_model("b"));
    assert_eq!(vv.source, "defaults");
    // Itself, unknown.
    let e = parse_variant("verify:a")
        .unwrap()
        .resolve(&config, Some(&a), "a")
        .unwrap_err()
        .to_string();
    assert!(e.contains("cannot verify itself"), "{e}");
    let e = parse_variant("verify:zzz")
        .unwrap()
        .resolve(&config, Some(&a), "a")
        .unwrap_err()
        .to_string();
    assert!(e.contains("not a configured model"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

fn named(name: &str) -> ModelConfig {
    ModelConfig {
        name: Some(name.into()),
        ..ModelConfig::default()
    }
}

/// QA-034 / QA-191: a result name maps to the configured model it belongs to: As served and
/// `--variants` names (whose variant may itself hold `+`), never a prefix whose remainder is
/// no variant, and a configured name with a literal `+` wins.
#[test]
fn owner_maps_served_and_variant_results_to_their_model() {
    let config = Config {
        models: vec![named("m"), named("a+b")],
        ..Config::default()
    };
    let owner_of = |r: &str| owner(&config, r).map(ModelConfig::effective_name);
    for r in [
        "m",
        "M.onnx",
        "m+served",
        "m+SERVED",
        "m+filters",
        "M.onnx+filters",
        "m+filters+verify:x",
        "m+pre:clahe:2,8",
        "m+filters+night-pre:grayscale",
    ] {
        assert_eq!(owner_of(r).as_deref(), Some("m"), "{r}");
    }
    // Not a variant remainder; another model; a bare suffix.
    for r in ["m+blur", "mm+served", "mm", "+served", "m+"] {
        assert_eq!(owner_of(r), None, "{r}");
    }
    // The literal `+` name owns its own results; its prefix `a` is no model.
    assert_eq!(owner_of("a+b").as_deref(), Some("a+b"));
    assert_eq!(owner_of("a+b+served").as_deref(), Some("a+b"));
    assert_eq!(owner_of("a+b+filters").as_deref(), Some("a+b"));
    // A configured `m+filters` owns that name over `m`.
    let config = Config {
        models: vec![named("m"), named("m+filters")],
        ..Config::default()
    };
    assert_eq!(
        owner(&config, "m+filters").map(ModelConfig::effective_name),
        Some("m+filters".into())
    );

    assert!(owned_by("m+served", "m") && owned_by("M.onnx+filters", "m.onnx"));
    assert!(owned_by("m+filters+verify:x", "M"));
    assert!(!owned_by("mm+served", "m") && !owned_by("m+blur", "m"));
}
