//! Tests of the config page and its writers ([`super`]): the Server form, the Models card, device
//! choices, badges, notices and restarts.

use super::*;

use crate::backend::detect::HardwareInfo;
use crate::backend::select::{RuntimeProbe, select};
use crate::server::test_util::*;

use crate::config::Config;
use crate::sync::LockExt;

use axum::http::StatusCode;

use std::time::Duration;

use axum::body::Body;
use axum::http::Request;

#[test]
fn timezone_choices_select_the_current_value() {
    let selected = |cur: &str| -> Vec<String> {
        timezone_choices(cur)
            .into_iter()
            .filter(|t| t.selected)
            .map(|t| format!("{}|{}", t.value, t.label))
            .collect()
    };
    assert_eq!(selected("utc"), ["utc|UTC"]);
    assert_eq!(selected(""), ["local|Local (this computer's time zone)"]);
    assert_eq!(
        selected("local"),
        ["local|Local (this computer's time zone)"]
    );
    assert_eq!(
        timezone_choices("")[0].value,
        "local",
        "the default comes first"
    );
    assert_eq!(
        selected("America/Los_Angeles"),
        ["America/Los_Angeles|Pacific (Los Angeles)"]
    );
    // Values set in the config file stay selected as a custom option.
    let custom = timezone_choices("+08:00");
    assert_eq!(custom[0].value, "+08:00");
    assert_eq!(custom[0].label, "Custom: +08:00");
    assert!(custom[0].selected);
    assert_eq!(custom.iter().filter(|t| t.selected).count(), 1);
    // Every offered value is accepted by the config parser.
    for (value, _) in TIMEZONES {
        value
            .parse::<crate::clock::Zone>()
            .unwrap_or_else(|e| panic!("{value}: {e:#}"));
    }
}

/// U1: what a save says when the config file on disk is one the service cannot use: a save
/// that changes nothing does not claim the file has these values, one that replaces the file
/// names the copy, and one refused because of the file does not ask to correct a value.
#[tokio::test]
async fn a_save_over_a_refused_file_says_what_became_of_it() {
    let state = test_state();
    let save = async |body: &str| {
        let mut req = post_form("/config", body, false);
        let json = "application/json".parse().unwrap();
        req.headers_mut().insert("accept", json);
        let (s, _, b) = call(&state, req).await;
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        (s, j["message"].as_str().unwrap().to_string())
    };
    assert_eq!(save("port=4000").await.0, StatusCode::OK);
    let path = state.config_path.clone();
    std::fs::write(&path, "{ not json").unwrap();
    let (s, m) = save("port=4000").await;
    assert_eq!(s, StatusCode::OK);
    assert!(m.contains("still cannot use it"), "{m}");
    assert!(!m.contains("already has these values"), "{m}");
    let (s, m) = save("port=4001").await;
    assert_eq!(s, StatusCode::OK);
    let (_, rest) = m.split_once("Your edited file is kept as ").expect(&m);
    let copy = rest
        .split_once(". ")
        .map_or(rest.trim_end_matches('.'), |r| r.0);
    assert_eq!(std::fs::read(copy).unwrap(), b"{ not json");
    // The next one has nothing to tell.
    let (_, m) = save("port=4002").await;
    assert!(!m.contains("is kept as"), "{m}");
    // A file of a later format: the reason, and no value to correct.
    std::fs::write(&path, "{\"format\": 99}").unwrap();
    let (s, m) = save("port=4003").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(m.contains("later version"), "{m}");
    assert!(!m.contains("Correct that value"), "{m}");
    assert!(m.starts_with("Not saved: no setting can be saved"), "{m}");
    std::fs::remove_file(&path).unwrap();
    let (_, m) = save("port=0").await;
    assert!(m.contains("Correct that value"), "{m}");
}

fn snapshot(devices: &[&str]) -> DevicesSnapshot {
    use crate::backend::detect::{GpuAdapter, GpuVendor};
    let hardware = HardwareInfo::new(
        "linux",
        "x86_64",
        vec![
            GpuAdapter {
                vendor: GpuVendor::Intel,
                name: "UHD 630".into(),
                vram_mb: 0,
                index: 0,
                discrete: false,
                cuda: None,
            },
            GpuAdapter {
                vendor: GpuVendor::Nvidia,
                name: "RTX 3060".into(),
                vram_mb: 12288,
                index: 1,
                discrete: true,
                cuda: None,
            },
        ],
    );
    let names: Vec<String> = devices.iter().map(|d| d.to_string()).collect();
    let probe = RuntimeProbe::openvino_only(&names);
    let selection = select(&hardware, &probe, true);
    DevicesSnapshot {
        hardware,
        selection,
        probe,
        openvino_version: "test".into(),
        openvino_devices: names,
        onnxruntime: None,
    }
}

#[test]
fn device_choices_list_auto_first_and_grey_out_unrunnable() {
    let snap = snapshot(&["CPU", "GPU.0"]);
    let c = device_choices(&snap, "auto", "0");
    assert_eq!(c[0].value, "auto");
    assert!(
        c[0].label.starts_with("Auto \u{2014} currently: "),
        "{}",
        c[0].label
    );
    assert!(c[0].selected && !c[0].disabled);
    assert_eq!(c.iter().filter(|d| d.selected).count(), 1);
    let gpu = c
        .iter()
        .find(|d| d.value == "openvino:gpu.0")
        .expect("gpu option");
    assert!(!gpu.disabled);
    // ONNX Runtime is not in this probe: its options are listed, disabled, with a reason.
    let cuda = c
        .iter()
        .find(|d| d.value.starts_with("ort:cuda"))
        .expect("cuda option");
    assert!(cuda.disabled && !cuda.selected && cuda.label.contains("not available"));
    // Runnable options come before the disabled ones.
    let first_disabled = c.iter().position(|d| d.disabled).unwrap();
    assert!(c[..first_disabled].iter().all(|d| !d.disabled));
    assert!(c[first_disabled..].iter().all(|d| d.disabled));
}

/// Choosing it is what makes the next process load its ONNX Runtime.
#[test]
fn a_device_that_waits_for_a_restart_can_be_chosen() {
    let mut snap = snapshot(&["CPU"]);
    let cuda = crate::backend::spec::parse("ort:cuda:0").unwrap();
    snap.selection.offer_restart(*cuda.device().unwrap());
    let c = device_choices(&snap, "auto", "0");
    let cuda = c.iter().find(|d| d.value == "ort:cuda:0").unwrap();
    assert!(!cuda.disabled && !cuda.selected);
    let label = "ort:cuda:0 \u{2014} installed: set the default model to it, save, ";
    assert!(cuda.label.starts_with(label), "{}", cuda.label);
}

#[test]
fn device_choices_select_current_value() {
    let snap = snapshot(&["CPU", "GPU.0"]);
    // Legacy spellings map to their option.
    for cur in ["GPU", "openvino:gpu", " gpu "] {
        let c = device_choices(&snap, cur, "0");
        let sel: Vec<_> = c.iter().filter(|d| d.selected).collect();
        assert_eq!(sel.len(), 1, "{cur}");
        assert_eq!(sel[0].value, "openvino:gpu.0", "{cur}");
    }
    // A current value that cannot run stays selected and enabled (so saving keeps it).
    let c = device_choices(&snap, "ort:cuda", "0");
    let sel: Vec<_> = c.iter().filter(|d| d.selected).collect();
    assert_eq!(sel.len(), 1);
    assert!(!sel[0].disabled && sel[0].label.contains("not available"));
    // An unparseable value is kept as an extra option.
    let c = device_choices(&snap, "vulkan", "0");
    let last = c.last().unwrap();
    assert!(last.selected && last.value == "vulkan");
}

#[test]
fn model_device_options_carry_the_threshold_per_device() {
    let snap = snapshot(&["CPU", "GPU.0"]);
    let c = Config {
        device: "auto".into(),
        ..Default::default()
    };
    let m = crate::config::ModelConfig {
        name: Some("m".into()),
        path: "models/m.onnx".into(),
        device: Some("openvino:gpu.0".into()),
        confidence_threshold: Some(0.38),
        device_thresholds: [("openvino:gpu".to_string(), 0.3)].into(),
        ..Default::default()
    };
    let facts = live::BenchFacts {
        devices: vec![
            live::DeviceFact {
                device: "openvino:cpu".into(),
                p50_ms: Some(24.4),
                best: Some(0.34),
            },
            live::DeviceFact {
                device: "openvino:gpu.0".into(),
                p50_ms: Some(8.25),
                best: None,
            },
        ],
        ..Default::default()
    };
    let mut v = model_device_choices(&snap, m.device.as_deref(), "auto");
    annotate_model_devices(&mut v, &c, &m, &snap.selection, None, Some(&facts));
    let by = |value: &str| v.iter().find(|d| d.value == value).unwrap();
    let cpu = by("openvino:cpu");
    assert_eq!(cpu.key, "openvino:cpu");
    assert_eq!((cpu.thr.as_str(), cpu.bench.as_str()), ("", "0.34"));
    assert_eq!(cpu.src, "model default 0.38");
    assert!(
        cpu.label.ends_with(" \u{b7} 24 ms \u{b7} threshold 0.34"),
        "{}",
        cpu.label
    );
    // gpu.0 matches the `openvino:gpu` profile; a sub-10 ms speed keeps a decimal.
    let gpu = by("openvino:gpu.0");
    assert!(gpu.selected);
    assert_eq!((gpu.thr.as_str(), gpu.src.as_str()), ("0.30", "profile"));
    assert_eq!(gpu.bench, "");
    assert!(gpu.label.ends_with(" \u{b7} 8.2 ms"), "{}", gpu.label);
    // Auto and Global name the device they resolve to for this model.
    let auto = by("auto");
    assert!(!auto.key.is_empty());
    assert!(
        auto.label
            .starts_with(&format!("Auto \u{2014} currently: {}", auto.key))
    );
    let global = by("");
    assert_eq!(global.key, auto.key);
    assert!(
        global
            .label
            .starts_with(&format!("Global (auto \u{2192} {})", global.key)),
        "{}",
        global.label
    );
    // Loaded: the selected option is the device the model runs on (a fallback here).
    let mut v = model_device_choices(&snap, m.device.as_deref(), "auto");
    annotate_model_devices(
        &mut v,
        &c,
        &m,
        &snap.selection,
        Some("openvino:cpu"),
        Some(&facts),
    );
    let gpu = v.iter().find(|d| d.selected).unwrap();
    assert_eq!(
        (gpu.key.as_str(), gpu.bench.as_str()),
        ("openvino:cpu", "0.34")
    );
    // A value that is not a device resolves to nothing.
    let mut v = model_device_choices(&snap, Some("vulkan"), "auto");
    annotate_model_devices(&mut v, &c, &m, &snap.selection, None, None);
    let bad = v.iter().find(|d| d.selected).unwrap();
    assert_eq!((bad.key.as_str(), bad.thr.as_str()), ("", ""));
}

/// Only the two thresholds are for night frames: the other fields of the group take boxes away
/// in daylight too, which the page has to say (a person who sits is wider than tall).
#[test]
fn the_night_group_says_what_acts_by_day_too() {
    let html = page_with_accounts(&test_state(), |_| {});
    let at = html.find("name=\"night_settings\"").unwrap();
    let group = &html[at..at + html[at..].find("</fieldset>").unwrap()];
    assert!(!group.contains("rules apply to dark"), "{group}");
    let said = group.find("day and night").expect(group);
    let night = group.find("name=\"night_person_threshold\"").unwrap();
    assert!(night < said, "{group}");
    for want in ["lying", "sitting", "wider than", "<code>night_only</code>"] {
        assert!(group.contains(want), "{want}: {group}");
    }
}

#[tokio::test]
async fn models_card_threshold_follows_the_selected_device() {
    let state = test_state_with(|c| {
        let m = &mut c.models[0];
        m.device = Some("openvino:cpu".into());
        m.confidence_threshold = Some(0.38);
        m.device_thresholds = [
            ("openvino:cpu".to_string(), 0.3),
            ("ort:coreml".to_string(), 0.25),
        ]
        .into();
    });
    live::tests::write_profiled_bench(&state);
    let (_, html) = get_text(&state, "/config").await;
    // Each tab's Save names what it saves.
    for b in [
        "value=\"save\">Save models</button>",
        "value=\"restart\" class=\"danger\">Save models and restart</button>",
        "<button type=\"submit\">Save server settings</button>",
    ] {
        assert!(html.contains(b), "{b}");
    }
    // The options carry the device, its profile, the threshold source and the benchmark's best.
    assert!(
        html.contains(
            "<option value=\"openvino:cpu\" selected data-key=\"openvino:cpu\" data-thr=\"0.30\" data-src=\"profile\" data-bench=\"0.34\">"
        ),
        "{html}"
    );
    assert!(html.contains("threshold 0.34</option>"), "{html}");
    // The field shows the profile of the selected device; the placeholder the fallback.
    assert!(
        html.contains(
            "name=\"threshold.ipcam-general\" min=\"0\" max=\"1\" step=\"0.01\" value=\"0.30\" placeholder=\"0.38\""
        ),
        "{html}"
    );
    assert!(
        html.contains(
            "<input type=\"hidden\" class=\"thr-key\" name=\"threshold_key.ipcam-general\" value=\"openvino:cpu\">"
        ),
        "{html}"
    );
    assert!(html.contains("for <code>openvino:cpu</code>"), "{html}");
    assert!(html.contains("benchmark's threshold 0.34"), "{html}");
    assert!(html.contains("data-use-threshold=\"0.34\""), "{html}");
    // Every profile with a remove box, and the default for other devices.
    assert!(
        html.contains(
            "<code>ort:coreml</code> 0.25 <label class=\"check small\"><input type=\"checkbox\" name=\"profile_remove.ipcam-general\" value=\"ort:coreml\"> remove</label>"
        ),
        "{html}"
    );
    assert!(html.contains("Threshold per device (2)"), "{html}");
    assert!(
        html.contains("name=\"threshold_default.ipcam-general\" min=\"0\" max=\"1\" step=\"0.01\" value=\"0.38\""),
        "{html}"
    );

    // Saving the card for another device writes that device's profile only.
    let body = "enabled=ipcam-general&enabled=%3Cb%3Eevil%3C%2Fb%3E&device.ipcam-general=openvino%3Acpu\
                    &threshold.ipcam-general=0.34&threshold_key.ipcam-general=openvino%3Acpu\
                    &threshold_default.ipcam-general=0.38&profile_remove.ipcam-general=ort%3Acoreml&action=save";
    let (s, _, b) = call(&state, post_form("/config/models", body, false)).await;
    assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
    let saved = Config::load(&state.config_path).unwrap();
    assert_eq!(
        saved.models[0].device_thresholds,
        [("openvino:cpu".to_string(), 0.34)].into()
    );
    assert_eq!(saved.models[0].confidence_threshold, Some(0.38));
    let (_, html) = get_text(&state, "/config").await;
    assert!(html.contains("Threshold per device (1)"), "{html}");
    // The device's profile now equals the benchmark's best: no "use" button.
    assert!(!html.contains("data-use-threshold=\"0.34\""), "{html}");
    assert!(
        html.contains("benchmark's threshold 0.34</span> <span class=\"muted\">set</span>"),
        "{html}"
    );
}

/// A saved `timezone` becomes the process-wide zone at once (logs, names, pages).
#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the test lock serializes the tests that set the process-wide zone"
)]
async fn a_saved_time_zone_applies_at_once() {
    let _g = crate::clock::TEST_LOCK.lock_recover();
    let before = crate::clock::set(crate::clock::Zone::Utc);
    let mut st = Arc::try_unwrap(test_state()).ok().unwrap();
    st.log_reload = Some(crate::cli::LogReloadHandle::detached(LogLevel::Info));
    let state = Arc::new(st);
    let body = format!("timezone={}", urlencode("Asia/Tokyo"));
    let (s, _, b) = call(&state, post_form("/config", &body, true)).await;
    let now = crate::clock::zone();
    crate::clock::set(before);
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("Applied now: Time zone"), "{page}");
    assert_eq!(now, "Asia/Tokyo".parse().unwrap());
    assert_eq!(state.config_read().timezone, now);
    assert!(
        page.contains("<option value=\"Asia/Tokyo\" selected>"),
        "{page}"
    );
}

/// *Restart server* does not apply a changed port, so the answer to a save asks for no such
/// restart.
#[tokio::test]
async fn a_saved_port_asks_for_a_process_restart() {
    let state = test_state();
    let (_, _, b) = call(&state, post_form("/config", "port=4000", true)).await;
    let page = String::from_utf8(b).unwrap();
    assert!(!page.contains("Restart the server to apply"), "{page}");
    assert!(
        page.contains("Restart the service or the program to apply what still waits"),
        "{page}"
    );
}

/// Each restart button shows only while that restart applies something of what waits.
#[tokio::test]
async fn restart_buttons_show_only_when_they_help() {
    let state = test_state();
    let hidden = |page: &str, from: &str| {
        let at = page.find(from).unwrap_or_else(|| panic!("{from}: {page}"));
        let tag = &page[at..at + page[at..].find('>').unwrap()];
        tag.ends_with(" hidden")
    };
    let pending_box = "<form method=\"post\" action=\"/config/restart?back=restart\"";
    let buttons = [
        "<button type=\"submit\" class=\"danger small\" data-restart",
        "<button type=\"submit\" formaction=\"/config/restart?back=models\"",
    ];
    for (form, helps) in [
        ("port=4000", false),
        ("port=4000&force_cpu=on&inference_settings=1", true),
    ] {
        call(&state, post_form("/config", form, true)).await;
        let (_, page) = get_text(&state, "/config").await;
        assert!(!hidden(&page, pending_box), "{form}");
        for b in buttons {
            assert_eq!(!hidden(&page, b), helps, "{form}: {b}");
        }
        let j = super::super::live::payload(&state);
        assert_eq!(j["pending"]["serverRestartHelps"], helps, "{form}");
    }
    // The header's link lands on the pending box, which is above every tab.
    let (_, page) = get_text(&state, "/config").await;
    let at = |s: &str| page.find(s).unwrap_or_else(|| panic!("{s}"));
    assert!(
        page.contains("hidden><a href=\"/config#at-restart\">"),
        "{page}"
    );
    assert!(at("id=\"at-restart\"") < at("id=\"pending-box\""));
    assert!(at("id=\"pending-box\"") < at("id=\"tab-models\""));
}

#[tokio::test]
async fn config_save_and_validation() {
    let state = test_state();
    let path = state.config_path.clone();

    let bad = format!("port=4000&models_json={}", urlencode("[{not json"));
    let (s, _, b) = call(&state, post_form("/config", &bad, true)).await;
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        page.contains("class=\"error\">Not saved: models:"),
        "{page}"
    );
    // The rejected submission is shown as typed; nothing changed or written.
    assert!(page.contains("[{not json</textarea>"));
    assert!(!path.exists());
    assert_eq!(state.config_read().port, crate::DEFAULT_PORT);

    let models =
        r#"[{"name":"ipcam-general","path":"models/ipcam-general.onnx","family":"yolo5"}]"#;
    let good = format!(
        "port=4000&request_timeout_secs=20&device=CPU&inference_settings=1&force_cpu=on&confidence_threshold=0.4\
             &object_filter={}&log_level=info&default_model=ipcam-general&models_json={}",
        urlencode("person, car"),
        urlencode(models)
    );
    let (_, _, b) = call(&state, post_form("/config", &good, true)).await;
    let page = String::from_utf8(b).unwrap();
    // Force CPU does; the port needs more than that restart.
    assert!(page.contains("Restart the server to apply"), "{page}");
    assert!(
        page.contains("they wait until the service or the program is restarted"),
        "{page}"
    );
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.port, 4000);
    assert!(saved.force_cpu);
    assert_eq!(saved.object_filter, vec!["person", "car"]);
    assert_eq!(saved.models.len(), 1);
    assert_eq!(*state.config_read(), saved);

    // A models list with every entry disabled is rejected; file and memory unchanged.
    let off = r#"[{"name":"ipcam-general","path":"models/ipcam-general.onnx","enabled":false}]"#;
    let body = format!("port=4002&models_json={}", urlencode(off));
    let (s, _, b) = call(&state, post_form("/config", &body, true)).await;
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        page.contains("Not saved: models: at least one model must be enabled"),
        "{page}"
    );
    assert_eq!(Config::load(&path).unwrap(), saved);
    assert_eq!(*state.config_read(), saved);
}

/// N140: the models JSON editor saves an entry with a misspelled setting without it, and says so, also
/// when nothing else in the list is new. The name only, never the value.
#[tokio::test]
async fn the_models_json_names_what_it_left_out() {
    let state = test_state();
    let models = |more: &str| {
        let models = format!(
            r#"[{{"name":"ipcam-general","path":"models/ipcam-general.onnx","family":"yolo5"{more}}}]"#
        );
        format!("models_json={}", urlencode(&models))
    };
    let save = async |body: &str| {
        let mut req = post_form("/config", body, false);
        let json = "application/json".parse().unwrap();
        req.headers_mut().insert("accept", json);
        let (s, _, b) = call(&state, req).await;
        assert_eq!(s, StatusCode::OK);
        let j: serde_json::Value = serde_json::from_slice(&b).unwrap();
        j["message"].as_str().unwrap().to_string()
    };
    let odd = models(r#","treshold":"hunter2","_note":1"#);
    let left_out = "\"models[0].treshold\" is not a setting this version knows and was left out.";
    for start in ["Saved to ", "No changes: "] {
        let m = save(&odd).await;
        assert!(m.starts_with(start) && m.ends_with(left_out), "{m}");
        assert!(!m.contains("hunter2") && !m.contains("_note"), "{m}");
    }
    let m = save(&models(r#","lazy":true"#)).await;
    assert!(m.starts_with("Saved to ") && !m.contains("left out"), "{m}");
}

/// A predictions file that cannot be read does not keep a removed model's results, and the answer
/// says which of the two stayed.
#[tokio::test]
async fn a_removal_says_what_stays_of_the_benchmark_results() {
    use crate::benchmark::{BenchmarkResults, ModelResult};
    let state = test_state_with(|c| {
        c.models.push(crate::config::ModelConfig {
            name: Some("dfine-m".into()),
            path: "models/dfine-m.onnx".into(),
            enabled: false,
            ..Default::default()
        });
    });
    let results = crate::benchmark::results_path(&state.config_path);
    let model = ModelResult::failed("dfine-m", "m.onnx", "x".into());
    BenchmarkResults::new(Default::default(), Default::default(), vec![model])
        .save(&results)
        .unwrap();
    // A folder in the file's place cannot be read on any system.
    let preds = results.with_file_name(crate::benchmark::search::PREDS_FILE);
    std::fs::create_dir(&preds).unwrap();
    let post = post_form("/v1/models/remove", "name=dfine-m", false);
    let (s, _, b) = call(&state, post).await;
    let b: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert_eq!(s, StatusCode::OK, "{b}");
    let msg = b["message"].as_str().unwrap();
    assert!(msg.contains("dropped its benchmark results"), "{msg}");
    assert!(msg.contains("stored predictions of it stay"), "{msg}");
    assert!(!msg.contains("could not all be dropped"), "{msg}");
    let left = BenchmarkResults::load(&results).unwrap().unwrap();
    assert!(left.models.is_empty());
}

/// `POST /v1/models/remove`: a disabled entry goes, an enabled one and an
/// unknown name are refused, and only loopback peers (same-site) may call it.
#[tokio::test]
async fn config_models_remove_entry() {
    let state = test_state_with(|c| {
        c.models.push(crate::config::ModelConfig {
            name: Some("dfine-m".into()),
            path: "models/dfine-m.onnx".into(),
            enabled: false,
            ..Default::default()
        });
        c.default_model = Some("dfine-m".into());
    });
    let path = state.config_path.clone();
    let (_, html) = get_text(&state, "/config").await;
    assert!(
        html.contains("action=\"/v1/models/remove#at-models\" id=\"model-remove\""),
        "{html}"
    );
    // Remove sits in each row's "…" menu (opening in the row's flow: the table scrolls in its
    // box), as "Remove and delete files…" with its confirm; off for an enabled model, with
    // the line saying why, which a disabled row does not show.
    assert!(
        html.contains(
            "<td class=\"rc-action mc-menu\"><details class=\"row-menu in-place\"><summary \
             aria-label=\"More actions for ipcam-general\">&hellip;</summary>"
        ),
        "{html}"
    );
    assert!(html.contains(
        "form=\"model-remove\" name=\"name\" value=\"ipcam-general\" data-confirm=\"Remove ipcam-general from the config and delete its files in the models folder? Files outside it and catalog models stay.\" disabled>Remove and delete files&hellip;</button>\n      <p class=\"muted small mc-remove-why\">Enabled: untick Load and save first.</p>"
    ), "{html}");
    assert!(html.contains(
        "value=\"dfine-m\" data-confirm=\"Remove dfine-m from the config and delete its files in the models folder? Files outside it and catalog models stay.\">Remove and delete files&hellip;</button>\n      <p class=\"muted small mc-remove-why\" hidden>"
    ), "{html}");
    // The full model path is a tap away, and so are the reasons of a restart badge.
    assert!(html.contains("<button type=\"button\" class=\"term mc-path\" data-tip=\""));
    assert!(
        html.contains("<code>dfine-m.onnx</code></button>"),
        "{html}"
    );
    assert!(
        html.contains(
            "<button type=\"button\" class=\"term tag restart pending-badge\" data-tip=\""
        )
    );

    // A request that is not signed in and a cross-site page are refused; nothing changes.
    let remote = anonymous(from_peer(
        post_form("/v1/models/remove", "name=dfine-m", false),
        REMOTE,
    ));
    let (s, _, _) = call(&state, remote).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    let mut cross = post_form("/v1/models/remove", "name=dfine-m", false);
    cross
        .headers_mut()
        .insert("sec-fetch-site", "cross-site".parse().unwrap());
    let (s, _, _) = call(&state, cross).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    assert_eq!(state.config_read().models.len(), 3);

    let post = |body: &'static str| {
        let state = state.clone();
        async move {
            let (s, _, b) = call(&state, post_form("/v1/models/remove", body, false)).await;
            (s, serde_json::from_slice::<serde_json::Value>(&b).unwrap())
        }
    };
    let (s, b) = post("name=nope").await;
    assert_eq!(s, StatusCode::NOT_FOUND, "{b}");
    for body in ["name=", "name=+", ""] {
        let (s, b) = post(body).await;
        assert_eq!(s, StatusCode::BAD_REQUEST, "{b}");
        assert!(
            b["message"].as_str().unwrap().contains("no `name`"),
            "{body}: {b}"
        );
    }
    let (s, b) = post("name=ipcam-general").await;
    assert_eq!(s, StatusCode::CONFLICT, "{b}");
    assert!(
        b["message"].as_str().unwrap().contains("disable it first"),
        "{b}"
    );
    assert_eq!(state.config_read().models.len(), 3);

    let (s, b) = post("name=DFINE-M").await;
    assert_eq!(s, StatusCode::OK, "{b}");
    assert_eq!(b["success"], true);
    let msg = b["message"].as_str().unwrap();
    assert!(
        msg.starts_with("removed 'dfine-m' from the config. Saved to"),
        "{msg}"
    );
    let saved = Config::load(&path).unwrap();
    let names: Vec<String> = saved.models.iter().map(|m| m.effective_name()).collect();
    assert_eq!(names, ["ipcam-general", "<b>evil</b>"]);
    assert_eq!(saved.default_model, None, "the dangling default is cleared");
    assert_eq!(*state.config_read(), saved);
    let last = state.config.changes(1).pop().expect("logged");
    assert_eq!(last.source, "config page (remove model entry)");

    // Browsers get the page at the Models card.
    let (s, _, b) = call(&state, post_form("/v1/models/remove", "name=dfine-m", true)).await;
    assert_eq!(s, StatusCode::NOT_FOUND);
    let page = String::from_utf8(b).unwrap();
    assert!(
        page.contains("class=\"error\">Not removed: no model named &#39;dfine-m&#39;"),
        "{page}"
    );
}

/// The Resources card: one state chip ("in use" for what this process loaded, "next start"
/// for the flavor named for the next start), Delete files in the row's menu with the row's
/// own confirm, and a long description clamped to one line plus More. The rows' states are set
/// here, never read from this machine.
#[test]
fn resources_rows_say_in_use_or_next_start_and_delete_from_a_menu() {
    use crate::resources::status::RowState;
    let state = test_state();
    let mut t = config_template(&state, &PageCtx::default(), None, None, None);
    t.resources_enabled = true;
    let (mut ort, mut bench) = (None, None);
    for row in t.resource_groups.iter_mut().flat_map(|g| g.rows.iter_mut()) {
        match row.kind {
            "openvino-runtime" => {
                row.state = RowState::Installed;
                row.loaded = true;
                row.removable = false;
                row.remove_blocked =
                    Some("in use: loaded by this server; stop the service, then remove it".into());
            }
            "onnx-runtime" if ort.is_none() => {
                row.state = RowState::Installed;
                row.active = true;
                row.removable = true;
                ort = Some(row.title);
            }
            "onnx-runtime" => row.active = false,
            "bench-images" if bench.is_none() => bench = Some(row.description),
            _ => {}
        }
    }
    let html = t.render().expect("the Config page renders");
    assert_eq!(
        html.matches("<span class=\"tag res-in-use\">in use</span>")
            .count(),
        1
    );
    assert_eq!(
        html.matches("<span class=\"tag res-next\">next start</span>")
            .count(),
        1
    );
    assert!(!html.contains("tag\">active<") && !html.contains("tag\">loaded<"));
    assert!(html.contains("in use: loaded by this server; stop the service, then remove it"));
    let ort = ort.expect("an ONNX Runtime row");
    assert!(html.contains(&format!(
        "<details class=\"row-menu in-place res-menu\"><summary aria-label=\"More actions for {ort}\">&hellip;</summary>"
    )), "{html}");
    assert!(
        html.contains(&format!(
            "data-confirm=\"Delete the files of {ort}?\">Delete files&hellip;</button>"
        )),
        "{html}"
    );
    let card = &html[html.find("id=\"resources\"").unwrap()..html.find("id=\"storage\"").unwrap()];
    assert!(!card.contains(">Remove</button>"), "{card}");
    let bench = bench.expect("a benchmark image set");
    assert!(bench.chars().count() > DESCRIPTION_LINE, "a long one");
    let text = bench
        .replace('&', "&#38;")
        .replace('"', "&#34;")
        .replace('\'', "&#39;")
        .replace('<', "&#60;")
        .replace('>', "&#62;");
    assert!(html.contains(&format!(
        "<details class=\"more-line muted res-desc\"><summary><span class=\"res-desc-text\">{text}</span> <span class=\"more-word\" aria-hidden=\"true\">More</span></summary></details>"
    )), "{html}");
}

/// The Models card lists enabled models first (config order within each group), hides the
/// disabled ones behind "Show N disabled models" (a checkbox outside every posted field, so
/// their fields still post and Save is unchanged), says Running only of enabled models, and
/// shows every row when none is enabled.
#[tokio::test]
async fn the_models_card_lists_enabled_models_first_and_hides_the_others() {
    let state = test_state_with(|c| {
        c.models.insert(
            0,
            crate::config::ModelConfig {
                name: Some("dfine-m".into()),
                path: "models/dfine-m.onnx".into(),
                enabled: false,
                ..Default::default()
            },
        );
    });
    let (_, html) = get_text(&state, "/config").await;
    let at = |needle: &str| html.find(needle).unwrap_or_else(|| panic!("{needle}"));
    assert!(at("id=\"mrow-ipcam-general\"") < at("id=\"mrow-dfine-m\""));
    assert!(at("id=\"mrow-&#60;b&#62;evil&#60;/b&#62;\"") < at("id=\"mrow-dfine-m\""));
    assert!(
        html.contains("<tr id=\"mrow-dfine-m\" data-model=\"dfine-m\" class=\"mc-off\">"),
        "{html}"
    );
    assert!(html.contains("<tr id=\"mrow-ipcam-general\" data-model=\"ipcam-general\">"));
    assert!(html.contains(
        "<p class=\"mc-off-row\"><label class=\"check\"><input type=\"checkbox\" \
             id=\"mc-show-off\"> Show 1 disabled model</label></p>"
    ));
    // The hidden row's fields are in the form, as before (they post with Save).
    let row = &html[at("id=\"mrow-dfine-m\"")..];
    let row = &row[..row.find("</tr>").unwrap()];
    for name in [
        "name=\"enabled\" value=\"dfine-m\"",
        "name=\"device.dfine-m\"",
        "name=\"threshold.dfine-m\"",
        "name=\"night.dfine-m\"",
        "name=\"object_filter.dfine-m\"",
    ] {
        assert!(row.contains(name), "{name}");
    }
    // Running is said of enabled models only.
    assert!(row.contains("data-label=\"Running\"></td>"), "{row}");
    let css = crate::server::pages::static_file("style.css").unwrap();
    assert!(css.contains("#models:not(:has(#mc-show-off:checked)) tr.mc-off { display: none; }"));
    // The placeholder is the value alone; the hint says what empty means.
    assert!(html.contains("placeholder=\"0.50\" aria-label=\"Threshold of ipcam-general on the selected device (empty = 0.50 global)\""), "{html}");
    assert!(
        html.contains(
            "<span class=\"thr-hint sub\"><span class=\"muted\">empty = 0.50 global</span>"
        ),
        "{html}"
    );

    // Nothing enabled: nothing hidden.
    let none = test_state_with(|c| c.models.iter_mut().for_each(|m| m.enabled = false));
    let (_, html) = get_text(&none, "/config").await;
    assert!(!html.contains("mc-off") && !html.contains("mc-show-off"));
}

/// A Models row's id (`mrow-<key>`, the target of Home's, Compare's and Tune's links) is never
/// another element's: a model named `remove` or `sources` leaves the Remove form
/// (`model-remove`) and the sources section their ids, and every `mrow-` id is a row.
#[tokio::test]
async fn model_row_ids_never_collide_with_page_ids() {
    let state = test_state_with(|c| {
        for name in ["remove", "sources"] {
            c.models.push(crate::config::ModelConfig {
                name: Some(name.into()),
                path: format!("models/{name}.onnx").into(),
                ..Default::default()
            });
        }
    });
    let (_, html) = get_text(&state, "/config").await;
    let mut seen = std::collections::HashSet::new();
    for (i, _) in html.match_indices(" id=\"") {
        let rest = &html[i + 5..];
        let id = &rest[..rest.find('"').unwrap()];
        assert!(seen.insert(id), "id {id} twice");
        if id.starts_with("mrow-") {
            let tag = &html[html[..i].rfind('<').unwrap()..i];
            assert_eq!(tag, "<tr", "{id} is on a row");
        }
    }
    assert!(seen.contains("mrow-remove") && seen.contains("mrow-sources"));
    assert!(html.contains(
        "<form method=\"post\" action=\"/v1/models/remove#at-models\" id=\"model-remove\" hidden>"
    ));
}

#[tokio::test]
async fn config_models_selection() {
    let state = test_state();
    let path = state.config_path.clone();
    let evil = urlencode("<b>evil</b>");

    let (_, cfg) = get_text(&state, "/config").await;
    assert!(cfg.contains("action=\"/config/models#at-models\""), "{cfg}");
    assert!(cfg.contains(
        "name=\"enabled\" value=\"ipcam-general\" aria-label=\"Load ipcam-general\" checked"
    ));
    assert!(cfg.contains(
        "name=\"default_model\" value=\"ipcam-general\" aria-label=\"Default ipcam-general\" checked"
    ));
    assert!(cfg.contains("(missing)"));
    assert!(!cfg.contains("<b>evil</b>"));
    // The main form no longer carries default_model.
    assert!(!cfg.contains("name=\"default_model\" value=\"\""));

    // Enable a subset with an explicit default.
    let body = format!("enabled={evil}&default_model={evil}&action=save");
    let (s, _, b) = call(&state, post_form("/config/models", &body, true)).await;
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::OK);
    assert!(page.contains("Restart the server to apply"), "{page}");
    let saved = Config::load(&path).unwrap();
    let on: Vec<bool> = saved.models.iter().map(|m| m.enabled).collect();
    assert_eq!(on, [false, true]);
    assert_eq!(saved.default_model.as_deref(), Some("<b>evil</b>"));
    assert_eq!(*state.config_read(), saved);
    assert!(
        page.contains(
            "name=\"enabled\" value=\"ipcam-general\" aria-label=\"Load ipcam-general\">"
        )
    );

    // A default that is not checked gets enabled.
    let body = format!("enabled={evil}&default_model=ipcam-general&action=save");
    call(&state, post_form("/config/models", &body, true)).await;
    let saved = Config::load(&path).unwrap();
    assert!(saved.models.iter().all(|m| m.enabled));
    assert_eq!(saved.default_model.as_deref(), Some("ipcam-general"));

    // The main form keeps default_model and the enabled flags.
    let body = "enabled=ipcam-general&default_model=ipcam-general&action=save";
    call(&state, post_form("/config/models", body, true)).await;
    let models_json = serde_json::to_string(&state.config_read().models).unwrap();
    let main = format!("port=4001&models_json={}", urlencode(&models_json));
    call(&state, post_form("/config", &main, true)).await;
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.port, 4001);
    assert_eq!(saved.default_model.as_deref(), Some("ipcam-general"));
    let on: Vec<bool> = saved.models.iter().map(|m| m.enabled).collect();
    assert_eq!(on, [true, false]);

    // Zero enabled models are rejected and nothing changes.
    let (s, _, b) = call(&state, post_form("/config/models", "action=save", true)).await;
    let page = String::from_utf8(b).unwrap();
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(
        page.contains("class=\"error\">Models not saved: select at least one model"),
        "{page}"
    );
    assert_eq!(Config::load(&path).unwrap(), saved);
    assert_eq!(*state.config_read(), saved);
    let (_, _, b) = call(
        &state,
        post_form("/config/models", "enabled=zzz&action=save", true),
    )
    .await;
    assert!(String::from_utf8(b).unwrap().contains("Models not saved"));
    assert!(!state.restart.is_cancelled());

    // Save models and restart.
    let (s, _, b) = call(
        &state,
        post_form(
            "/config/models",
            &format!("enabled=ipcam-general&enabled={evil}&action=restart"),
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8(b).unwrap().contains("Restarting"));
    let saved = Config::load(&path).unwrap();
    assert!(saved.models.iter().all(|m| m.enabled));
    assert_eq!(saved.default_model, None);
    tokio::time::timeout(Duration::from_secs(5), state.restart.cancelled())
        .await
        .expect("restart token cancelled");
}

/// QA-093: a save that is refused (the file on disk is a later config format) leaves the
/// running log level where it was, so the answer "not changed" is true.
#[tokio::test]
async fn a_failed_log_level_save_leaves_the_running_level() {
    let mut st = Arc::try_unwrap(test_state()).ok().unwrap();
    let handle = crate::cli::LogReloadHandle::detached(crate::config::LogLevel::Info);
    st.log_reload = Some(handle.clone());
    let state = Arc::new(st);
    std::fs::write(&state.config_path, "{\"format\": 999}").unwrap();
    let (s, _, b) = call(&state, post_form("/v1/logs/level", "level=debug", false)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8(b).unwrap().contains("not changed"));
    assert_eq!(handle.level(), crate::config::LogLevel::Info);
    assert_eq!(state.config_read().log_level, crate::config::LogLevel::Info);
}

#[tokio::test]
async fn loglevel_and_restart() {
    let state = test_state();
    // No reload handle in tests: the change is refused and nothing is persisted.
    let (s, _, b) = call(&state, post_form("/v1/logs/level", "level=debug", false)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(String::from_utf8(b).unwrap().contains("not available"));
    let (s, _, _) = call(&state, post_form("/v1/logs/level", "level=loud", false)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let (s, _, b) = call(&state, post_form("/v1/logs/level", "", true)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let page = String::from_utf8(b).unwrap();
    assert!(
        page.contains("the request has no") && page.contains("level") && page.contains("reload it"),
        "{page}"
    );
    // A blank level is a missing one (it was parsed as the level '' before).
    let (s, _, b) = call(&state, post_form("/v1/logs/level", "level=+", false)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let v: serde_json::Value = serde_json::from_slice(&b).unwrap();
    assert!(v["message"].as_str().unwrap().contains("no `level`"), "{v}");
    assert!(!state.config_path.exists());

    assert!(!state.restart.is_cancelled());
    let (s, _, b) = call(
        &state,
        Request::post("/config/restart")
            .body(Body::empty())
            .unwrap(),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    assert!(String::from_utf8(b).unwrap().contains("Restarting"));
    tokio::time::timeout(Duration::from_secs(5), state.restart.cancelled())
        .await
        .expect("restart token cancelled");
}

/// Models JSON paths: a new or changed file outside the browsable folders is refused
/// (naming the model and the field), an unchanged one is kept, and a missing file inside
/// the data root (a download still to come) is accepted.
#[test]
fn models_json_paths_must_stay_inside_the_roots() {
    use super::super::browse::allowed_or_missing_inside_roots as allowed;
    let root = crate::test_dirs::TempDir::new("cfg-roots");
    // Not canonicalized: a Windows verbatim (`\\?\`) path is refused as typed input.
    std::fs::create_dir_all(root.join("models")).unwrap();
    let out = crate::test_dirs::TempDir::new("cfg-out");
    let outside = out.canonicalize().unwrap();
    let model = |name: &str, path: PathBuf| crate::config::ModelConfig {
        name: Some(name.into()),
        path,
        ..Default::default()
    };
    let before = Config {
        download_dir: Some(root.to_path_buf()),
        models: vec![model("old", outside.join("old.onnx"))],
        ..Default::default()
    };
    // Unchanged entry outside every root: kept.
    let mut after = before.clone();
    after.models[0].lazy = true;
    check_new_model_paths(&before, &after, allowed).unwrap();
    // New entry inside the data root, not downloaded yet: accepted (relative or absolute).
    after
        .models
        .push(model("later", "models/later.onnx".into()));
    after
        .models
        .push(model("abs", root.join("models/sub/abs.onnx")));
    check_new_model_paths(&before, &after, allowed).unwrap();
    // A changed path or classes file outside: refused, naming the model and the field.
    let in_home = ["HOME", "USERPROFILE"].iter().any(|v| {
        std::env::var_os(v)
            .and_then(|h| PathBuf::from(h).canonicalize().ok())
            .is_some_and(|h| outside.starts_with(h))
    });
    if !in_home {
        let mut moved = after.clone();
        moved.models[1].path = outside.join("later.onnx");
        let e = check_new_model_paths(&before, &moved, allowed)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("path of model 'later'") && e.contains("Browse"),
            "{e}"
        );
        let mut classes = after.clone();
        classes.models[0].classes = Some(outside.join("c.yaml"));
        let e = check_new_model_paths(&before, &classes, allowed)
            .unwrap_err()
            .to_string();
        assert!(e.contains("classes of model 'old'"), "{e}");
    }
    // The rule with a stand-in check: only the new paths are asked about.
    let mut asked = Vec::new();
    let _ = check_new_model_paths(&before, &after, |_, p: &str| {
        asked.push(p.to_string());
        Ok::<PathBuf, ()>(PathBuf::new())
    });
    assert_eq!(asked.len(), 2, "{asked:?}");
    assert!(
        asked
            .iter()
            .all(|p| p.starts_with(&root.display().to_string()))
    );
}

/// Models JSON: a new `classes` must be a `.yaml` / `.yml` file outside the data root's
/// protected folders, also one saved before as a `path`; what the config already has stays.
#[test]
fn class_file_rules_of_the_models_json() {
    use super::super::browse::allowed_or_missing_inside_roots as allowed;
    let root = crate::test_dirs::TempDir::new("cfg-classes");
    for d in ["models", "tools"] {
        std::fs::create_dir_all(root.join(d)).unwrap();
    }
    for f in ["models/c.yaml", "names.txt", "tools/c.yaml"] {
        std::fs::write(root.join(f), "names: [a]\n").unwrap();
    }
    crate::test_dirs::link_dir(&root.join("tools"), &root.join("models/link"));
    let entry = |path: &str, classes: Option<&str>| crate::config::ModelConfig {
        path: path.into(),
        classes: classes.map(Into::into),
        ..Default::default()
    };
    let before = Config {
        download_dir: Some(root.to_path_buf()),
        models: vec![
            entry("models/old.onnx", Some("names.txt")),
            entry("notes.json", None),
        ],
        ..Default::default()
    };
    let save = |classes: &str| {
        let mut after = before.clone();
        after.models[0].lazy = true;
        after.models.push(entry("models/new.onnx", Some(classes)));
        check_new_model_paths(&before, &after, allowed).map_err(|e| format!("{e:#}"))
    };
    // Also one that is still to come, and the `.txt` the config already names.
    for ok in ["models/c.yaml", "models/later.YML", "names.txt"] {
        save(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    for bad in ["notes.json", "notes.txt", "models/c", "models/c.yaml.txt"] {
        let e = save(bad).unwrap_err();
        assert!(
            e.contains(".yaml or .yml") && e.contains("'new'"),
            "{bad}: {e}"
        );
    }
    for bad in [
        "tools/c.yaml",
        "tools/later.yaml",
        "models/link/c.yaml",
        "openvino/c.yaml",
        "onnxruntime/c.yml",
    ] {
        let e = save(bad).unwrap_err();
        assert!(e.contains("the programs it runs"), "{bad}: {e}");
    }
}

#[test]
fn server_tab_badges_follow_the_merge_rules() {
    // Whether a runtime folder needs a process restart depends on what this process has loaded.
    if !crate::test_dirs::in_own_process(
        "server::config_page::tests::server_tab_badges_follow_the_merge_rules",
    ) {
        return;
    }
    use crate::config_merge::{
        PROCESS_GLOBALS, flatten_all, needs_process_when, pending, pending_when,
    };
    // Process restart: exactly what `pending` reports as needing a process restart.
    let base = Config::default();
    let mut c = base.clone();
    c.port = base.port.wrapping_add(1);
    c.bind_address = "127.0.0.1".parse().unwrap();
    c.https_port = base.https_port.wrapping_add(1);
    c.tls_cert_path = Some("cert.pem".into());
    c.tls_key_path = Some("key.pem".into());
    c.log_path = Some("logs-elsewhere".into());
    c.log_format = match base.log_format {
        crate::config::LogFormat::Text => crate::config::LogFormat::Json,
        crate::config::LogFormat::Json => crate::config::LogFormat::Text,
    };
    c.openvino_dir = Some("openvino-elsewhere".into());
    c.onnxruntime_dir = Some("ort-elsewhere".into());
    let p = pending_when(&base, &c, |_| true);
    assert_eq!(p.process.len(), PROCESS_GLOBALS.len(), "{:?}", p.process);
    assert!(p.global.is_empty(), "{:?}", p.global);
    // The badge asks what `pending` asks: this process has loaded no runtime.
    for k in PROCESS_GLOBALS {
        assert!(needs_process_when(k, |_| true), "{k}");
        let folder = ["openvino_dir", "onnxruntime_dir"].contains(k);
        assert_eq!(ApplyWhen::of(k) == ApplyWhen::Restart, folder, "{k}");
    }
    // A runtime-level field: a server restart; a live one: now.
    let mut c = base.clone();
    c.worker_queue_size += 3;
    let p = pending(&base, &c);
    assert_eq!((p.global.len(), p.process.len()), (1, 0), "{p:?}");
    assert_eq!(ApplyWhen::of("worker_queue_size"), ApplyWhen::Restart);
    assert_eq!(ApplyWhen::of("request_timeout_secs"), ApplyWhen::Now);
    // Groups: one badge when the fields agree, none when they differ.
    assert!(when_badge("confidence_threshold,nms_iou").contains(">applies on save<"));
    assert!(when_badge("device,cache_dir").contains(">applies after restart<"));
    assert_eq!(when_badge("port,request_timeout_secs"), "");
    assert!(when_badge("port").contains(">applies after a process restart<"));
    // Every key the template asks about is a real global config field (serialized, or one
    // serialized only when set).
    let known = flatten_all(&base);
    let source = include_str!("../../config.rs");
    let tpl = include_str!("../../../templates/config.html");
    let mut n = 0;
    for part in tpl.split("self.badge(\"").skip(1) {
        let keys = &part[..part.find('"').unwrap()];
        for k in keys.split(',') {
            n += 1;
            assert!(
                known.contains_key(k) || source.contains(&format!("    pub {k}: ")),
                "unknown config key {k} in a Server tab badge"
            );
        }
    }
    assert!(n > 20, "{n}");
}

#[tokio::test]
async fn config_page_renders_and_saves_the_per_model_classes() {
    let state = test_state_with(|c| {
        c.models[1].object_filter = Some(vec![]);
    });
    let (s, html) = get_text(&state, "/config").await;
    assert_eq!(s, StatusCode::OK);
    // No per-model filter = global; an empty one = all; both rendered in the hidden field.
    assert!(
        html.contains(
            "class=\"of-value\" name=\"object_filter.ipcam-general\" value=\"__global__\""
        ),
        "{html}"
    );
    assert!(html.contains("class=\"of-summary\" data-model=\"ipcam-general\">global<"));
    assert!(
        html.contains("value=\"\"><span class=\"of-summary\""),
        "{html}"
    );
    assert!(html.contains("id=\"of-global-edit\""));
    assert!(html.contains("id=\"class-dialog\""));
    let (picker, cfg) = (
        html.find("/static/class-picker.js?v=").unwrap(),
        html.find("/static/config.js?v=").unwrap(),
    );
    assert!(picker < cfg);

    // A list, then empty, then global again round-trip into ModelConfig.object_filter.
    for (value, want) in [
        ("person%2C+car", Some(vec!["person", "car"])),
        ("", Some(vec![])),
        ("__global__", None),
    ] {
        let body = format!(
            "enabled=ipcam-general&enabled=%3Cb%3Eevil%3C%2Fb%3E&object_filter.ipcam-general={value}&action=save"
        );
        let (s, _, b) = call(&state, post_form("/config/models", &body, false)).await;
        assert_eq!(s, StatusCode::OK, "{}", String::from_utf8_lossy(&b));
        let saved = Config::load(&state.config_path).unwrap();
        let want: Option<Vec<String>> = want.map(|v| v.into_iter().map(String::from).collect());
        assert_eq!(saved.models[0].object_filter, want, "{value}");
    }
    // A list that names no class is refused; the saved value stays.
    let body = "enabled=ipcam-general&object_filter.ipcam-general=%2C+%2C&action=save";
    let (_, _, b) = call(&state, post_form("/config/models", body, false)).await;
    let page = String::from_utf8(b).unwrap();
    assert!(page.contains("Models not saved"), "{page}");
    assert!(page.contains("names no class"), "{page}");
    assert_eq!(
        Config::load(&state.config_path).unwrap().models[0].object_filter,
        None
    );

    // The saved list shows in the cell.
    let body = "enabled=ipcam-general&object_filter.ipcam-general=person%2Ccar&action=save";
    call(&state, post_form("/config/models", body, false)).await;
    let (_, html) = get_text(&state, "/config").await;
    assert!(html.contains("value=\"person,car\""), "{html}");
    assert!(html.contains(">person, car</span>"), "{html}");
}

#[tokio::test]
async fn config_page_has_browse_buttons() {
    let state = test_state();
    let (s, html) = get_text(&state, "/config").await;
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains("data-browse=\"model\" data-target=\"path\""));
    assert!(html.contains("data-browse=\"classes\" data-target=\"classes\""));
    assert!(html.contains("id=\"browse-dialog\""));
    // The folder settings of the Server tab browse folders; the shared picker script
    // (native dialog, else the in-page browser) is loaded after config.js.
    for target in ["cache_dir", "log_path", "save_image_path", "models_dir"] {
        assert!(
            html.contains(&format!("data-browse=\"folder\" data-target=\"{target}\"")),
            "{target}"
        );
    }
    // The settings that decide which libraries load are shown, never posted or browsed.
    for key in crate::config_form::LIBRARY_PATH_SETTINGS {
        assert!(!html.contains(&format!("data-target=\"{key}\"")), "{key}");
        assert!(!html.contains(&format!("name=\"{key}\"")), "{key}");
        assert!(
            html.contains(&format!("data-view=\"{key}\" readonly")),
            "{key}"
        );
    }
    let (cfg_js, browse_js) = (
        html.find("/static/config.js?v=").unwrap(),
        html.find("/static/browse.js?v=").unwrap(),
    );
    assert!(cfg_js < browse_js);
    assert!(
        super::super::pages::static_file("config.js")
            .is_some_and(|js| !js.contains("/v1/fs/browse"))
    );
    // The path hint is a file under the models dir in this OS's form (where Browse starts).
    let cfg = state.config_read().clone();
    let example = cfg
        .data_path(&cfg.models_dir)
        .join("my-rfdetr")
        .join("inference_model.onnx");
    let escaped = askama::filters::escape(example.display(), askama::filters::Html)
        .unwrap()
        .to_string();
    assert!(
        html.contains(&format!("placeholder=\"{escaped}\"")),
        "{html}"
    );
    let (s, body) = get_text(&state, "/v1/fs/browse?kind=nope").await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    assert!(body.contains("\"success\":false"));
}

/// S2 through the route: a changed library folder is refused with the way to change it,
/// nothing is saved, and the page keeps showing the real value, not the refused one.
#[tokio::test]
async fn config_post_refuses_library_folders() {
    for key in crate::config_form::LIBRARY_PATH_SETTINGS {
        let state = test_state();
        let before = state.config_read().clone();
        let body = format!("port=4000&{key}={}", urlencode("/tmp/evil-libs"));
        let (s, _, b) = call(&state, post_form("/config", &body, true)).await;
        let page = String::from_utf8(b).unwrap();
        assert_eq!(s, StatusCode::BAD_REQUEST);
        assert!(page.contains("class=\"error\">Not saved: "), "{page}");
        assert!(page.contains("config file"), "{page}");
        assert!(!page.contains("value=\"/tmp/evil-libs\""), "{key}");
        assert_eq!(*state.config_read(), before);
        assert!(!state.config_path.exists(), "{key}");
    }
}

/// `allowed_networks` is shown read-only, a save from the page keeps it (in memory and in
/// the file), and a post that changes it is refused with nothing saved.
#[tokio::test]
async fn config_page_keeps_allowed_networks() {
    let state = test_state_with(|c| c.allowed_networks = vec!["100.64.0.0/10".into()]);
    let (_, html) = get_text(&state, "/config").await;
    assert!(
        html.contains("data-view=\"allowed_networks\" readonly value=\"100.64.0.0/10\""),
        "{html}"
    );
    assert!(!html.contains("name=\"allowed_networks\""));
    let (s, _, b) = call(&state, post_form("/config", "port=4000", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert!(!String::from_utf8(b).unwrap().contains("Not saved"));
    assert_eq!(state.config_read().port, 4000);
    assert_eq!(state.config_read().allowed_networks, vec!["100.64.0.0/10"]);
    let file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state.config_path).unwrap()).unwrap();
    assert_eq!(
        file["allowed_networks"],
        serde_json::json!(["100.64.0.0/10"])
    );
    let body = format!("port=4001&allowed_networks={}", urlencode("0.0.0.0/1"));
    let (_, _, b) = call(&state, post_form("/config", &body, true)).await;
    let page = String::from_utf8(b).unwrap();
    assert!(
        page.contains("class=\"error\">Not saved: allowed_networks"),
        "{page}"
    );
    assert_eq!(state.config_read().port, 4000);
    assert_eq!(state.config_read().allowed_networks, vec!["100.64.0.0/10"]);
}

/// `detection_clients` is shown read-only and kept by a save from the page; a form that
/// tries to set it is not saved.
#[tokio::test]
async fn config_page_keeps_detection_clients() {
    let state = test_state_with(|c| {
        c.detection_clients = Some(crate::config::DetectionClients::List(vec![
            "this machine".into(),
            "192.168.1.20/32".into(),
        ]));
    });
    let (_, html) = get_text(&state, "/config").await;
    assert!(
        html.contains(
            "data-view=\"detection_clients\" readonly value=\"[&#34;this machine&#34;,&#34;192.168.1.20/32&#34;]\""
        ),
        "{html}"
    );
    assert!(!html.contains("name=\"detection_clients\""));
    let (s, _, b) = call(&state, post_form("/config", "port=4000", true)).await;
    assert_eq!(s, StatusCode::OK);
    assert!(!String::from_utf8(b).unwrap().contains("Not saved"));
    let file: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state.config_path).unwrap()).unwrap();
    assert_eq!(
        file["detection_clients"],
        serde_json::json!(["this machine", "192.168.1.20/32"])
    );
    let body = format!("port=4001&detection_clients={}", urlencode("lan"));
    let (_, _, b) = call(&state, post_form("/config", &body, true)).await;
    let page = String::from_utf8(b).unwrap();
    assert!(
        page.contains("class=\"error\">Not saved: detection_clients"),
        "{page}"
    );
    assert_eq!(state.config_read().port, 4000);
}

#[tokio::test]
async fn config_page_shows_and_saves_allowed_hosts() {
    let state = test_state_with(|c| c.allowed_hosts = vec!["nas.local".into(), "b.lan".into()]);
    let (_, html) = get_text(&state, "/config").await;
    assert!(
        html.contains("name=\"allowed_hosts\" id=\"cfg-allowed-hosts\" value=\"nas.local, b.lan\""),
        "{html}"
    );
    let (_, _, b) = call(&state, post_form("/config", "allowed_hosts=nope%3A1", true)).await;
    let page = String::from_utf8(b).unwrap();
    assert!(
        page.contains("class=\"error\">Not saved: allowed_hosts"),
        "{page}"
    );
    // Shown as typed, like every other rejected field.
    assert!(page.contains("value=\"nope:1\""), "{page}");
    assert_eq!(state.config_read().allowed_hosts.len(), 2);
}

#[tokio::test]
async fn the_models_card_names_the_licence_of_a_catalog_models_weights() {
    let state = test_state_with(|c| {
        c.models[0].name = Some("IPcam-general".into());
    });
    let (s, html) = get_text(&state, "/config").await;
    assert_eq!(s, StatusCode::OK);
    let card = html
        .split("<table class=\"model-card rcards\" data-sort=\"models\">")
        .nth(1)
        .and_then(|t| t.split("</table>").next())
        .expect("the Models card");
    assert!(card.contains("AGPL-3.0"), "{card}");
}

#[tokio::test]
async fn config_page_renders_the_resources_card() {
    let (state, root) = resources_state();
    let (s, html) = get_text(&state, "/config").await;
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains("<h2>Resources</h2>"), "{html}");
    // One collapsible group per kind with its counts, one filter box above them, one
    // column layout.
    assert!(
        html.contains("<details class=\"res-group\" id=\"res-"),
        "{html}"
    );
    assert!(html.contains("id=\"res-filter\""));
    assert!(html.contains("<col class=\"c-size\"><col class=\"c-state\"><col class=\"c-action\">"));
    assert!(html.contains(" resources") || html.contains("1 resource"));
    assert!(html.contains("model:fixture-model"));
    assert!(html.contains("action=\"/v1/resources/download#resource-"));
    assert!(
        html.contains("Download 629 MB (large)"),
        "large button shows the size"
    );
    assert!(html.contains("export_model.py"));
    assert!(html.contains("name=\"auto_download\" checked"));
    assert!(html.contains("name=\"allow_large_downloads\">"));
    // A browser download goes back to the page with a notice.
    let (s, _, b) = call(
        &state,
        post_form("/v1/resources/download", "id=model%3Abig-model", true),
    )
    .await;
    assert_eq!(s, StatusCode::CONFLICT);
    let b = String::from_utf8(b).unwrap();
    assert!(b.contains("confirm the large download"), "{b}");
    // ... shown in the resource's row (the form posts to that row's #fragment), not at the
    // top of the page.
    let row = b
        .find("id=\"resource-model:big-model\"")
        .expect("row anchor");
    let note = b.find("confirm the large download").unwrap();
    let next_row = b[row + 1..].find("<tr ").map_or(b.len(), |i| row + 1 + i);
    assert!(row < note && note < next_row, "message in the row");
    assert!(b.contains("action=\"/v1/resources/download#resource-model:big-model\""));
    assert!(b.contains("data-ajax"));
    // Without a manager (plain test state) the card says so and downloads are refused.
    let plain = test_state();
    let (_, html) = get_text(&plain, "/config").await;
    assert!(html.contains("has no download manager"));
    let (s, _) = post_action(&plain, "/v1/resources/download", "id=openvino-runtime").await;
    assert_eq!(s, StatusCode::INTERNAL_SERVER_ERROR);
    let _ = std::fs::remove_dir_all(&root);
}
#[tokio::test]
async fn no_js_answers_land_in_their_section() {
    let state = test_state();
    let (_, html) = get_text(&state, "/config").await;
    for a in [
        "action=\"/config/models#at-models\"",
        "action=\"/config#at-server\"",
        "action=\"/config/restart?back=restart\"",
        "formaction=\"/config/restart?back=models\"",
    ] {
        assert!(html.contains(a), "{a}");
    }
    let between = |b: &str, msg: &str, from: &str, to: &str| {
        let m = b.find(msg).unwrap_or_else(|| panic!("{msg} missing: {b}"));
        b.find(from).unwrap() < m && m < b.find(to).unwrap()
    };
    // Server form save: the notice right above the Server form.
    let body = format!(
        "base_revision=0&port={}&request_timeout_secs=15&worker_queue_size=0&device=auto&gpu_index=0&confidence_threshold=0.5&nms_iou=0.4&intra_threads=0&log_level=info",
        state.config_read().port
    );
    let (s, _, b) = call(&state, post_form("/config", &body, true)).await;
    assert_eq!(s, StatusCode::OK);
    let b = String::from_utf8(b).unwrap();
    assert!(
        between(&b, "class=\"notice\"", "id=\"at-server\"", "id=\"server\""),
        "{b}"
    );
    // Models card save: above the card.
    let (s, _, b) = call(
        &state,
        post_form(
            "/config/models",
            "base_revision=0&enabled=ipcam-general&action=save",
            true,
        ),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let b = String::from_utf8(b).unwrap();
    let m = b.find("id=\"at-models\"").unwrap();
    let card = b.find("id=\"models\"").unwrap();
    assert!(
        b[m..card].contains("class=\"notice\"") || b[m..card].contains("class=\"error\""),
        "{b}"
    );
    // Restart returns to the section it came from.
    let (_, _, b) = call(&state, post_form("/config/restart?back=models", "", true)).await;
    let b = String::from_utf8(b).unwrap();
    assert!(b.contains("/config#at-models"), "{b}");
}

/// The export notice covers every recipe and every restrictive license in the catalog.
#[test]
fn export_notice_is_derived_from_the_catalog() {
    use crate::resources::catalog;
    let n = super::export_notice();
    let mut seen = std::collections::HashSet::new();
    for res in catalog::all() {
        let Some(r) = catalog::export_recipe(res) else {
            continue;
        };
        if seen.insert(r) {
            assert!(n.contains(r.notice()), "{r:?} notice missing: {n}");
        }
        if res.license.to_ascii_lowercase().contains("non-commercial") {
            let name = res.model_name().unwrap();
            assert!(n.contains(name), "{name} missing: {n}");
            assert!(n.contains(res.license), "{} missing: {n}", res.license);
        }
    }
    // The recipes added with the night work.
    assert!(seen.contains(&catalog::ExportRecipe::RtDetrV2), "{seen:?}");
    assert!(n.contains("MegaDetector v6 RT-DETR"), "{n}");
    assert!(n.contains("exdark-rfdetr-small"), "{n}");
    assert!(n.contains("trained on ExDark"), "{n}");
    // Each notice once, however many models share it.
    assert_eq!(n.matches("Ultralytics YOLO weights and").count(), 1, "{n}");
}

/// The apply words: `ApplyWhen::tag` and the `ui::applies` macro write the same markup, no
/// template writes them by hand or in older words, and a badge sits beside a name (an h2, a
/// legend, a `.field-label`, a check box's label), never on a line of its own.
#[test]
fn apply_words_come_from_one_place_and_sit_beside_their_name() {
    let macros = include_str!("../../../templates/ui_macros.html");
    for w in [ApplyWhen::Now, ApplyWhen::Restart, ApplyWhen::Process] {
        assert!(macros.contains(w.tag()), "{}", w.tag());
    }
    fn walk(dir: &std::path::Path, out: &mut Vec<(String, String)>) {
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "html") {
                out.push((
                    p.display().to_string(),
                    std::fs::read_to_string(&p).unwrap(),
                ));
            }
        }
    }
    let mut files = Vec::new();
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("templates"),
        &mut files,
    );
    for (path, text) in &files {
        for old in [
            "applies now",
            "needs restart",
            ">process restart<",
            "applies when saved",
        ] {
            assert!(!text.contains(old), "{path}: {old}");
        }
        if !path.ends_with("ui_macros.html") {
            for w in [
                "applies on save",
                "applies after restart",
                "applies after a process",
            ] {
                assert!(!text.contains(w), "{path}: write {w:?} with ui::applies");
            }
        }
        // Every call names a kind the macro writes (any other writes nothing).
        for (at, _) in text.match_indices("ui::applies(") {
            let kind = text[at + "ui::applies(".len()..]
                .split(')')
                .next()
                .unwrap_or("");
            assert!(
                ["\"now\"", "\"restart\"", "\"process\""].contains(&kind),
                "{path}: ui::applies({kind})"
            );
        }
        for (at, _) in text.match_indices("self.badge(") {
            let line_start = text[..at].rfind('\n').map_or(0, |i| i + 1);
            let before = &text[line_start..at];
            // The nearest of the places a badge may sit, still open where the badge is.
            let inside = [
                ("<legend>", "</legend>"),
                ("<span class=\"field-label\">", "</span>"),
                ("<label class=\"check\">", "</label>"),
                ("<h2>", "</h2>"),
            ]
            .iter()
            .filter_map(|(open, close)| Some((before.rfind(open)?, *close)))
            .max_by_key(|(o, _)| *o)
            .is_some_and(|(o, close)| !before[o..].contains(close));
            assert!(
                inside,
                "{path}: a badge outside a legend, h2 or field label: {before}"
            );
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Every answer with the page
// ---------------------------------------------------------------------------------------------

/// A post of `body` (None: one that is no form, so it cannot be read) that asks for `accept`.
fn post_as(uri: &str, body: Option<&str>, accept: &str) -> Request<Body> {
    let mut r = post_form(uri, body.unwrap_or("port=4000"), false);
    r.headers_mut().insert("accept", accept.parse().unwrap());
    if body.is_none() {
        r.headers_mut().remove("content-type");
    }
    r
}

/// The page shows who is signed in and the API token card with its button: what each answer to a
/// browser on this machine holds.
fn assert_whole_page(html: &str, what: &str) {
    for part in [
        "id=\"admin-token\"",
        "action=\"/v1/admin-token/rotate#admin-token\"",
        &format!("{TEST_USER}</span> <span class=\"tag now\">you</span>"),
        &format!("name=\"username\" value=\"{TEST_USER}\""),
    ] {
        assert!(html.contains(part), "{what}: no {part}");
    }
}

/// S6: a refused form of the Config page gets the whole page and the status its JSON answer has,
/// on every route that answers with it.
#[tokio::test]
async fn a_refused_form_gets_the_whole_page_with_the_status_of_its_json_answer() {
    let plain = test_state();
    let (res, _root) = resources_state();
    // The new token cannot replace a folder.
    let token = crate::admin_token::path_in(plain.auth.data_root());
    std::fs::create_dir_all(token.join("in the way")).unwrap();
    for (state, uri, body) in [
        (&plain, "/config", None),
        (&plain, "/config", Some("port=0")),
        (&plain, "/config/models", None),
        (&plain, "/config/models", Some("action=save")),
        (&plain, "/v1/models/remove", None),
        (&plain, "/v1/models/remove", Some("name=nope")),
        (&plain, "/v1/models/remove", Some("name=ipcam-general")),
        (&plain, "/v1/logs/level", Some("level=loud")),
        (&plain, "/v1/admin-token/rotate", Some("")),
        (&plain, "/v1/resources/download", Some("id=nope")),
        (&res, "/v1/resources/download", None),
        (&res, "/v1/resources/download", Some("id=nope")),
        (&res, "/v1/resources/download", Some("id=model%3Abig-model")),
        (&res, "/v1/resources/remove", Some("id=nope")),
        (&res, "/v1/resources/add-to-config", Some("id=nope")),
        (&res, "/v1/resources/export", Some("id=nope")),
        (&res, "/v1/resources/export/cancel", Some("id=nope")),
        (&res, "/v1/models/add", None),
        (&res, "/v1/models/add", Some("path=missing.onnx")),
    ] {
        let what = format!("{uri} {body:?}");
        let (json, _, b) = call(state, post_as(uri, body, "application/json")).await;
        let j: serde_json::Value = serde_json::from_slice(&b).expect(&what);
        assert_eq!(j["success"], false, "{what}: {j}");
        assert!(!json.is_success(), "{what}: {json}");
        let (s, _, b) = call(state, post_as(uri, body, "text/html")).await;
        assert_eq!(s, json, "{what}");
        let html = String::from_utf8(b).unwrap();
        assert!(html.contains("class=\"error\">"), "{what}");
        assert_whole_page(&html, &what);
    }
}

/// S6: so does one that is done.
#[tokio::test]
#[allow(
    clippy::await_holding_lock,
    reason = "the test lock serializes the tests that set the process-wide zone"
)]
async fn a_form_that_is_done_gets_the_whole_page() {
    let mut st = test_state_with(|c| {
        c.models.push(crate::config::ModelConfig {
            name: Some("off".into()),
            path: "models/off.onnx".into(),
            enabled: false,
            ..Default::default()
        });
    });
    // `/v1/logs/level` also sets the process-wide zone.
    let _g = crate::clock::TEST_LOCK.lock_recover();
    let zone = crate::clock::zone();
    Arc::get_mut(&mut st).unwrap().log_reload =
        Some(crate::cli::LogReloadHandle::detached(LogLevel::Info));
    let (res, root) = resources_state();
    std::fs::create_dir_all(root.join("own")).unwrap();
    std::fs::write(root.join("own/m.onnx"), b"x").unwrap();
    std::fs::write(root.join("own/m.yaml"), b"names: [a]\n").unwrap();
    let mut answers = Vec::new();
    for (state, uri, body) in [
        (&st, "/config", "port=4000"),
        (&st, "/config/models", "enabled=ipcam-general&action=save"),
        (&st, "/v1/models/remove", "name=off"),
        (&st, "/v1/logs/level", "level=debug"),
        (&st, "/v1/admin-token/rotate", ""),
        (
            &res,
            "/v1/models/add",
            "path=own%2Fm.onnx&name=mine&family=yolo5&classes=own%2Fm.yaml",
        ),
    ] {
        let (s, _, b) = call(state, post_as(uri, Some(body), "text/html")).await;
        answers.push((uri, s, String::from_utf8(b).unwrap()));
    }
    crate::clock::set(zone);
    for (uri, s, html) in answers {
        assert_eq!(s, StatusCode::OK, "{uri}: {html}");
        assert!(html.contains("class=\"notice\">"), "{uri}");
        assert_whole_page(&html, uri);
    }
}

/// The answers to a form follow the one who asks, as `GET /config` does: no *Rotate token* for
/// another machine or through a proxy, and no account forms with the API token.
#[tokio::test]
async fn the_answers_show_the_one_who_asks_no_more_than_the_page_does() {
    let state = test_state();
    let token = "ab".repeat(32);
    std::fs::write(crate::admin_token::path_in(state.auth.data_root()), &token).unwrap();
    let post = || post_as("/config/models", Some("action=save"), "text/html");
    let mut proxied = post();
    proxied
        .headers_mut()
        .insert("x-forwarded-for", "192.168.1.9".parse().unwrap());
    for (who, req) in [
        ("another machine", as_peer(post(), REMOTE)),
        ("a proxy", proxied),
        ("the API token", as_peer(bearer(post(), &token), REMOTE)),
    ] {
        let (s, _, b) = call(&state, req).await;
        let html = String::from_utf8(b).unwrap();
        assert_eq!(s, StatusCode::BAD_REQUEST, "{who}: {html}");
        assert!(html.contains("id=\"admin-token\""), "{who}");
        assert!(!html.contains("action=\"/v1/admin-token/rotate"), "{who}");
        assert!(!html.contains(&token), "{who}");
        let account = !who.contains("token");
        for (part, there) in [
            ("action=\"/v1/accounts/add#accounts\"", account),
            ("<span class=\"tag now\">you</span>", account),
            ("You are using the API token", !account),
        ] {
            assert_eq!(html.contains(part), there, "{who}: {part}");
        }
    }
}

/// N141: a refused Server form comes back as typed, every field of it.
#[tokio::test]
async fn a_refused_server_form_shows_every_field_as_typed() {
    let config = Config::default();
    let view = |v: &ConfigView| serde_json::to_value(v).unwrap();
    let saved = view(&ConfigView::from_config(&config));
    let mut typed: HashMap<String, String> = [
        "inference_settings",
        "image_settings",
        "download_settings",
        "night_settings",
    ]
    .iter()
    .map(|marker| (marker.to_string(), "1".to_string()))
    .collect();
    for &key in FORM_FIELDS {
        let v = match saved[key].as_bool() {
            Some(true) => "0".to_string(),
            Some(false) => "on".to_string(),
            None => format!("typed {key}"),
        };
        typed.insert(key.to_string(), v);
    }
    let mut shown = ConfigView::from_config(&config);
    shown.overlay(&typed);
    let shown = view(&shown);
    for &key in FORM_FIELDS {
        match saved[key].as_bool() {
            Some(on) => assert_eq!(shown[key], !on, "{key}"),
            None => assert_eq!(shown[key], typed[key], "{key}"),
        }
    }

    let state = test_state();
    let (s, _, b) = call(&state, post_form("/config", "port=0&https_port=8443", true)).await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
    let html = String::from_utf8(b).unwrap();
    assert!(
        html.contains("name=\"https_port\" min=\"1\" max=\"65535\" value=\"8443\""),
        "{html}"
    );
}

/// C5: the Server form's checkboxes read a value as every route does (`form::truthy`), saved or
/// shown again after a refusal.
#[test]
fn the_server_forms_checkboxes_read_a_value_as_every_route_does() {
    let base = test_state().config_read().clone();
    let form = |pairs: &[(&str, &str)]| -> HashMap<String, String> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    };
    for (marker, key) in [
        ("inference_settings", "force_cpu"),
        ("image_settings", "save_ref_image"),
        ("download_settings", "auto_download"),
        ("download_settings", "allow_large_downloads"),
        ("night_settings", "drop_person_on_plant"),
        ("night_settings", "static_suppression"),
    ] {
        let off = crate::server::form::FALSE_LIKE.map(|v| (v, false));
        let on = ["on", "1", "yes", "true"].map(|v| (v, true));
        for (v, want) in off.into_iter().chain(on) {
            // From the other state.
            let mut c = base.clone();
            let start = if want { "0" } else { "on" };
            crate::config_form::apply_config_form(&mut c, &form(&[(marker, "1"), (key, start)]))
                .unwrap();
            let is_on = |view: &ConfigView| serde_json::to_value(view).unwrap()[key] == true;
            let mut refused = ConfigView::from_config(&c);
            assert_eq!(is_on(&refused), !want, "{key}={start}");
            let posted = form(&[(marker, "1"), (key, v)]);
            refused.overlay(&posted);
            assert_eq!(is_on(&refused), want, "{key}={v:?}, refused");
            crate::config_form::apply_config_form(&mut c, &posted).unwrap();
            assert_eq!(
                is_on(&ConfigView::from_config(&c)),
                want,
                "{key}={v:?}, saved"
            );
        }
    }
}
