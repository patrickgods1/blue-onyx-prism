//! Tests of the Models tab's chips and its current default's line ([`super`]).

use super::*;

#[test]
fn a_models_row_names_what_it_serves_and_its_speed() {
    let model = |name: &str, night: Option<&str>, verify: Option<&str>, enabled: bool| {
        let mut m = crate::config::ModelConfig {
            name: Some(name.into()),
            enabled,
            night_model: night.map(str::to_string),
            ..Default::default()
        };
        m.verify = verify.map(|v| crate::verify::VerifyConfig {
            model: v.into(),
            ..Default::default()
        });
        m
    };
    let config = crate::config::Config {
        models: vec![
            // Any spelling a config lookup takes: case, a `.onnx` file name.
            model("IPcam", Some("Night-Mine"), Some("night-mine.onnx"), true),
            model("Other", Some("Night-Mine"), None, false),
        ],
        ..Default::default()
    };
    let roles = roles_of(&config);
    assert_eq!(
        roles["night-mine"],
        ["night model of IPcam", "verifier of IPcam"],
        "a disabled model is served by nothing"
    );
    assert_eq!(roles.len(), 1);
    let b = BenchSummary {
        ms_p50: Some(12.34),
        device: Some("openvino:gpu".into()),
        ..Default::default()
    };
    assert_eq!(speed_text(Some(&b)), "12.3 ms \u{b7} openvino:gpu");
    assert_eq!(speed_text(None), "\u{2014}");
}

#[test]
fn the_current_default_line_names_what_serves_it_and_its_results() {
    let config = crate::config::Config {
        models: vec![
            crate::config::ModelConfig {
                name: Some("Old".into()),
                enabled: false,
                ..Default::default()
            },
            crate::config::ModelConfig {
                name: Some("IPcam General".into()),
                enabled: true,
                night_model: Some("night-x".into()),
                verify: Some(crate::verify::VerifyConfig {
                    enabled: true,
                    model: "checker".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    // Results are looked up by the normalized name; the link encodes the configured one.
    let c = CurrentDefault::of(&config, |m| m == "ipcam general");
    assert_eq!(c.name, "IPcam General");
    assert_eq!(
        (c.night.as_str(), c.verifier.as_str()),
        ("night-x", "checker")
    );
    assert_eq!(c.bench_href, "/benchmark/compare?model=IPcam%20General");
    let none = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        none.bench_href, "",
        "no results: the line links the Benchmark page"
    );
    // The three states: results (history is not asked), history only, neither.
    let both = CurrentDefault::of(&config, |m| m == "ipcam general")
        .with_history(|_| Some(("IPcam General".into(), 2)));
    assert_eq!(both.history_href, "", "results win");
    let kept = CurrentDefault::of(&config, |_| false)
        .with_history(|m| (m == "IPcam General").then(|| ("IPcam general".into(), 3)));
    assert_eq!(
        (kept.history_href.as_str(), kept.history_runs.as_str()),
        ("/benchmark/history?model=IPcam%20general", "3 earlier runs"),
        "history's own key in the link"
    );
    let one =
        CurrentDefault::of(&config, |_| false).with_history(|_| Some(("IPcam General".into(), 1)));
    assert_eq!(one.history_runs, "1 earlier run");
    let never = CurrentDefault::of(&config, |_| false).with_history(|_| None);
    assert_eq!(
        (never.bench_href.as_str(), never.history_href.as_str()),
        ("", "")
    );
    let mut bare = config.clone();
    bare.models[1].night_model = None;
    bare.models[1].verify = None;
    let c = CurrentDefault::of(&bare, |_| false);
    assert_eq!((c.night.as_str(), c.verifier.as_str()), ("", ""));
    assert_eq!(
        CurrentDefault::of(&crate::config::Config::default(), |_| true),
        CurrentDefault::default(),
        "no model, no line"
    );
    assert_eq!(
        (c.configured.as_str(), c.idle),
        ("", false),
        "the default serves"
    );
}

#[test]
fn a_disabled_or_missing_default_is_said_with_what_serves_instead() {
    let model = |name: &str, enabled: bool| crate::config::ModelConfig {
        name: Some(name.into()),
        enabled,
        ..Default::default()
    };
    // The configured default is disabled and nothing else is enabled: nothing serves.
    let mut config = crate::config::Config {
        models: vec![
            model("custom-rf-detr-nano-6", false),
            model("IPcam-general", false),
        ],
        default_model: Some("custom-rf-detr-nano-6".into()),
        ..Default::default()
    };
    let c = CurrentDefault::of(&config, |_| true);
    assert_eq!(c.name, "", "nothing is served");
    assert_eq!(
        (c.configured.as_str(), c.configured_state, c.idle),
        ("custom-rf-detr-nano-6", "disabled", false)
    );
    // Another model is enabled: it serves in the default's place, and the line names both.
    config.models[1].enabled = true;
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(c.name, "IPcam-general");
    assert_eq!(
        (c.configured.as_str(), c.configured_state),
        ("custom-rf-detr-nano-6", "disabled")
    );
    // A default the config does not list.
    config.default_model = Some("gone".into());
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        (c.name.as_str(), c.configured.as_str(), c.configured_state),
        ("IPcam-general", "gone", "not in the config")
    );
    // No default set and no model enabled.
    config.default_model = None;
    config.models[1].enabled = false;
    let c = CurrentDefault::of(&config, |_| false);
    assert_eq!(
        (c.name.as_str(), c.configured.as_str(), c.idle),
        ("", "", true)
    );
}
