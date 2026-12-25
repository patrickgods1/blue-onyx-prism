//! Applying the web UI's forms to a [`Config`]: the `/config` page form, the Models card
//! selection, and the per-model device and threshold picks the benchmark page and CLI apply.
//! All appliers are atomic (the config is untouched on error) and validate through
//! [`crate::config::validate_config`] / [`crate::config::validate_models`].

use crate::config::{
    Config, check_threshold, round_threshold, thr, validate_config, validate_dir_setting,
};
use anyhow::Result;
use serde::Serialize;
use std::path::PathBuf;
use tracing::warn;

/// Fields edited by the main `/config` web form, besides `models_json` (the `models` array as
/// JSON). `default_model` and the per-model `enabled` flags are owned by the Models card
/// (`POST /config/models`, see [`apply_models_selection`]); `apply_config_form` still accepts a
/// `default_model` field for API clients.
/// Checkboxes (`force_cpu`, `save_ref_image`, `auto_download`, `allow_large_downloads`,
/// `drop_person_on_plant`, `static_suppression`) are on when present and [`truthy`], and off when
/// absent (browsers omit unchecked boxes); each is read only when its form's marker field
/// (`inference_settings`, `image_settings`, `download_settings`, `night_settings`) is posted too, so
/// a form that does not show the box never clears it. [`LIBRARY_PATH_SETTINGS`]
/// and [`FILE_ONLY_SETTINGS`] are not here: the page shows them read-only.
pub const FORM_FIELDS: &[&str] = &[
    "port",
    "bind_address",
    "https_port",
    "allowed_hosts",
    "request_timeout_secs",
    "worker_queue_size",
    "device",
    "gpu_index",
    "force_cpu",
    "cache_dir",
    "models_dir",
    "confidence_threshold",
    "nms_iou",
    "object_filter",
    "timezone",
    "log_level",
    "log_path",
    "save_image_path",
    "save_ref_image",
    "save_image_max_age_days",
    "save_image_max_mb",
    "intra_threads",
    "auto_download",
    "allow_large_downloads",
    "night_confidence_threshold",
    "night_person_threshold",
    "person_aspect_min",
    "person_aspect_max",
    "drop_person_on_plant",
    "static_suppression",
];

/// Whether a form value means on: anything but empty, `0`, `false`, `off` or `no` (any case,
/// surrounding blanks ignored). `server::form` reads the on / off fields of the routes with it.
pub(crate) fn truthy(v: &str) -> bool {
    !matches!(
        v.trim().to_ascii_lowercase().as_str(),
        "" | "0" | "false" | "off" | "no"
    )
}

/// The settings that decide which shared libraries the service loads. Whoever could change
/// them could run code as the service, so even a signed-in web user may not: only the config
/// file and the command line (people who already control the service) may set them; a form
/// gets [`check_library_paths`].
pub const LIBRARY_PATH_SETTINGS: [&str; 3] = ["download_dir", "onnxruntime_dir", "openvino_dir"];

/// Other settings only the config file sets, for the same reason: `allowed_networks` decides
/// which networks reach the server at all (`server::network`), so a page that could widen it
/// could open the server to the internet; `tls_cert_path` / `tls_key_path` name files the
/// service loads as its HTTPS identity, so a page that could point them elsewhere could make it
/// serve a certificate of someone else's choosing (or read a file of the service's account as a
/// key); `detection_clients` decides who may call the open detection API, so a page that could
/// widen it could hand detections (and the dataset collector) to any client of the LAN. A form
/// gets [`check_file_only`]; every other writer starts from the current config, so a save from a
/// page keeps the file's value.
pub const FILE_ONLY_SETTINGS: [&str; 4] = [
    "allowed_networks",
    "tls_cert_path",
    "tls_key_path",
    "detection_clients",
];

/// `detection_clients` as the Config page shows it: its JSON (`"this machine"`, `["this
/// machine","192.168.1.20/32"]`), empty when unset (the default for where it runs).
pub fn detection_clients_shown(c: &Config) -> String {
    c.detection_clients
        .as_ref()
        .map(crate::config::DetectionClients::json)
        .unwrap_or_default()
}

/// The overlap rule behind the Config page's "drop person on potted plant" checkbox.
pub const PLANT_RULE: (&str, &str) = ("person", "potted plant");

/// The config has the [`PLANT_RULE`] overlap rule (any IoU, any night gating).
pub fn has_plant_rule(c: &Config) -> bool {
    c.suppress_overlaps.iter().any(is_plant_rule)
}

fn is_plant_rule(r: &crate::model::filters::OverlapRule) -> bool {
    r.drop.trim().eq_ignore_ascii_case(PLANT_RULE.0)
        && r.if_overlaps.trim().eq_ignore_ascii_case(PLANT_RULE.1)
}

/// The global `night_label_thresholds` entry of `person` (any case).
pub fn night_person_threshold(c: &Config) -> Option<f32> {
    c.night_label_thresholds
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(crate::model::filters::PERSON))
        .map(|(_, v)| *v)
}

/// Apply a submitted `/config` form to `config`. All fields are validated first; on any error
/// `config` is left untouched. Text fields that are absent keep their current value; empty
/// optional paths / `default_model` become `None`. The directory settings
/// (`save_image_path`, `log_path`, `cache_dir`, `models_dir`) go through
/// [`crate::config::validate_dir_setting`] (stored absolute; relative ones under the data
/// root), and a change of one is logged at warn level: it moves where the service writes.
/// A folder that changes must also pass [`crate::config::check_folder_edit`] (no drive root,
/// `C:\Users`, ..., and nothing that is, holds or lies inside the data root's `auth`, `tools`,
/// `openvino` or `onnxruntime`); one that stays as saved is not checked again, so a config file
/// already holding such a folder can still be saved with other changes.
/// A change of a [`LIBRARY_PATH_SETTINGS`] entry is refused.
pub fn apply_config_form(
    config: &mut Config,
    form: &std::collections::HashMap<String, String>,
) -> Result<()> {
    let mut c = config.clone();
    parse_config_form(&mut c, form)?;
    validate_config(&c)?;
    check_changed_folders(config, &c)?;
    let show = |p: &Option<PathBuf>| {
        p.as_ref()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "(none)".into())
    };
    for (key, from, to) in [
        (
            "save_image_path",
            show(&config.save_image_path),
            show(&c.save_image_path),
        ),
        ("log_path", show(&config.log_path), show(&c.log_path)),
        ("cache_dir", config.cache_dir.clone(), c.cache_dir.clone()),
        (
            "models_dir",
            config.models_dir.display().to_string(),
            c.models_dir.display().to_string(),
        ),
    ] {
        if from != to {
            warn!(key, %from, %to, "directory setting changed by a config form");
        }
    }
    *config = c;
    Ok(())
}

/// [`crate::config::check_folder_edit`] for each folder setting of the form whose folder differs
/// between `old` and `new`. Both sides are resolved the way the form resolves what it is sent
/// (relative under the data root, [`crate::config::validate_dir_setting`]), so a relative value
/// from an older file that the page sends back as it is never counts as a change just because
/// the exe folder ([`crate::resolve_path`]) is not the data root.
pub(crate) fn check_changed_folders(old: &Config, new: &Config) -> Result<()> {
    let root = new.data_root();
    let resolve = |p: &std::path::Path| {
        if crate::config::is_absolute_path_text(&p.to_string_lossy()) {
            p.to_path_buf()
        } else {
            root.join(p)
        }
    };
    let opt = |p: &Option<PathBuf>| p.as_deref().map(resolve);
    let text = |s: &str| (!s.trim().is_empty()).then(|| resolve(std::path::Path::new(s)));
    let folders = [
        (
            "save_image_path",
            opt(&old.save_image_path),
            opt(&new.save_image_path),
        ),
        ("log_path", opt(&old.log_path), opt(&new.log_path)),
        ("cache_dir", text(&old.cache_dir), text(&new.cache_dir)),
        (
            "models_dir",
            Some(resolve(&old.models_dir)),
            Some(resolve(&new.models_dir)),
        ),
    ];
    for (key, from, to) in folders {
        if let Some(to) = to
            && from.as_ref() != Some(&to)
        {
            crate::config::check_folder_edit(key, &to, &root)?;
        }
    }
    Ok(())
}

/// The field-by-field part of [`apply_config_form`]: parse and range-check every submitted
/// field into `c` (absent fields keep their value). Cross-field checks are
/// [`validate_config`]'s. On error `c` may be partly modified (callers pass a copy).
pub fn parse_config_form(
    c: &mut Config,
    form: &std::collections::HashMap<String, String>,
) -> Result<()> {
    use anyhow::bail;
    let get = |k: &str| form.get(k).map(|v| v.trim());
    fn num<T: std::str::FromStr>(field: &str, v: &str) -> Result<T> {
        v.parse::<T>()
            .map_err(|_| anyhow::anyhow!("{field}: '{v}' is not a valid number"))
    }
    let checkbox = |k: &str| get(k).is_some_and(truthy);
    // Directory settings: syntax-checked, relative ones resolved under the data root, system
    // directories refused (SV-03).
    check_library_paths(c, form)?;
    check_file_only(c, form)?;
    parse_models_dir(c, form)?;
    let data_root = c.data_root();
    let dir = |key: &str, v: &str| validate_dir_setting(key, v, &data_root);

    if let Some(v) = get("port") {
        c.port = num("port", v)?;
        if c.port == 0 {
            bail!("port: must be 1-65535");
        }
    }
    if let Some(v) = get("https_port") {
        c.https_port = num("https_port", v)?;
        if c.https_port == 0 {
            bail!("https_port: must be 1-65535");
        }
    }
    if let Some(v) = get("bind_address") {
        c.bind_address = v.parse().map_err(|_| {
            anyhow::anyhow!("bind_address: '{v}' is not an IP address (e.g. 0.0.0.0 or 127.0.0.1)")
        })?;
    }
    // Commas or spaces between names; `normalize` below and `validate_config` do the rest.
    if let Some(v) = get("allowed_hosts") {
        c.allowed_hosts = v
            .split([',', ' ', '\t', '\r', '\n'])
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
    }
    if let Some(v) = get("request_timeout_secs") {
        c.request_timeout_secs = num("request_timeout_secs", v)?;
        if c.request_timeout_secs == 0 {
            bail!("request_timeout_secs: must be at least 1");
        }
    }
    if let Some(v) = get("worker_queue_size") {
        c.worker_queue_size = num("worker_queue_size", v)?;
    }
    if let Some(v) = get("device") {
        crate::backend::spec::parse(v).map_err(|e| anyhow::anyhow!("device: {e}"))?;
        c.device = v.to_string();
    }
    if let Some(v) = get("gpu_index") {
        c.gpu_index = num("gpu_index", v)?;
    }
    // Checkboxes changed only by forms that show them (hidden `inference_settings` /
    // `image_settings` markers), so a post of other fields never clears them by omission.
    if form.contains_key("inference_settings") {
        c.force_cpu = checkbox("force_cpu");
    }
    if let Some(v) = get("cache_dir") {
        c.cache_dir = dir("cache_dir", v)?
            .map(|p| p.display().to_string())
            .unwrap_or_default();
    }
    for (field, slot) in [
        ("confidence_threshold", &mut c.confidence_threshold),
        ("nms_iou", &mut c.nms_iou),
    ] {
        if let Some(v) = get(field) {
            let x: f32 = num(field, v)?;
            check_threshold(field, x)?;
            *slot = x;
        }
    }
    if let Some(v) = get("object_filter") {
        c.object_filter = v
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
    }
    if let Some(v) = get("log_level") {
        c.log_level = v.parse().map_err(|e| anyhow::anyhow!("log_level: {e}"))?;
    }
    if let Some(v) = get("log_path") {
        c.log_path = dir("log_path", v)?;
    }
    if let Some(v) = get("timezone") {
        c.timezone = v.parse()?;
    }
    // Not on the Config page (not in `FORM_FIELDS`); accepted from API clients.
    if let Some(v) = get("log_format") {
        c.log_format = v.parse()?;
    }
    if let Some(v) = get("save_image_path") {
        c.save_image_path = dir("save_image_path", v)?;
    }
    if let Some(v) = get("save_image_max_age_days") {
        c.save_image_max_age_days = num("save_image_max_age_days", v)?;
    }
    if let Some(v) = get("save_image_max_mb") {
        c.save_image_max_mb = num("save_image_max_mb", v)?;
    }
    if form.contains_key("image_settings") {
        c.save_ref_image = checkbox("save_ref_image");
    }
    // Download settings are checkboxes too, but only forms that show them (marked with the
    // hidden `download_settings` field) change them, so older form posts keep their values.
    if form.contains_key("download_settings") {
        c.auto_download = checkbox("auto_download");
        c.allow_large_downloads = checkbox("allow_large_downloads");
    }
    if let Some(v) = get("intra_threads") {
        c.intra_threads = num("intra_threads", v)?;
    }
    parse_night_fields(c, form)?;
    if let Some(v) = form.get("models_json") {
        c.models = serde_json::from_str(v).map_err(|e| anyhow::anyhow!("models: {e}"))?;
    }
    if let Some(v) = get("default_model") {
        c.default_model = (!v.is_empty()).then(|| v.to_string());
    }
    c.normalize();
    Ok(())
}

/// The end of the answer to a save of `form`: the names in its models JSON that are no setting of a
/// model, which the save left out. Empty without any.
pub(crate) fn left_out(form: &std::collections::HashMap<String, String>) -> String {
    form.get("models_json")
        .and_then(|v| crate::config::unknown_model_keys(v))
        .map(|names| format!(" {}", names.left_out()))
        .unwrap_or_default()
}

/// Refuse a form that changes a [`LIBRARY_PATH_SETTINGS`] entry. The value the page shows, or
/// for an unset one an empty field, is no change, and no field at all keeps the setting too.
fn check_library_paths(c: &Config, form: &std::collections::HashMap<String, String>) -> Result<()> {
    let [download, ort, openvino] = LIBRARY_PATH_SETTINGS;
    for (key, current, how) in [
        (download, &c.download_dir, ""),
        (ort, &c.onnxruntime_dir, " or start with --onnxruntime-dir"),
        (openvino, &c.openvino_dir, " or start with --openvino-dir"),
    ] {
        let shown = current.as_ref().map(|p| p.display().to_string());
        if form
            .get(key)
            .is_some_and(|v| v.trim() != shown.as_deref().unwrap_or(""))
        {
            anyhow::bail!(
                "{key}: not changed. This folder decides which libraries the service loads, so \
                 a web form cannot set it: anyone who can reach this page could run their own \
                 code as the service. Edit \"{key}\" in the config file{how}, then restart the \
                 service"
            );
        }
    }
    Ok(())
}

/// Refuse a form that changes a [`FILE_ONLY_SETTINGS`] entry. The list the page shows (any
/// separators, any spelling of the same networks) is no change, and no field keeps it too.
fn check_file_only(c: &Config, form: &std::collections::HashMap<String, String>) -> Result<()> {
    let [networks, cert, key, clients] = FILE_ONLY_SETTINGS;
    if form
        .get(clients)
        .is_some_and(|v| v.trim() != detection_clients_shown(c))
    {
        anyhow::bail!(
            "{clients}: not changed. It decides who may call the detection API, so a web form \
             cannot set it. Edit \"{clients}\" in the config file on the server; it applies at \
             once"
        );
    }
    for (name, current) in [(cert, &c.tls_cert_path), (key, &c.tls_key_path)] {
        let shown = current.as_ref().map(|p| p.display().to_string());
        if form
            .get(name)
            .is_some_and(|v| v.trim() != shown.as_deref().unwrap_or(""))
        {
            anyhow::bail!(
                "{name}: not changed. It names the file the HTTPS listener loads as its identity, \
                 so a web form cannot set it. Edit \"{name}\" in the config file on the server \
                 (with its partner, tls_cert_path and tls_key_path go together), then restart \
                 the service"
            );
        }
    }
    let Some(v) = form.get(networks) else {
        return Ok(());
    };
    let posted: Vec<String> = v
        .split([',', ' ', '\t', '\r', '\n'])
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect();
    let mut posted = crate::config::normalized_networks(&posted);
    let mut current = crate::config::normalized_networks(&c.allowed_networks);
    posted.sort();
    current.sort();
    if posted != current {
        anyhow::bail!(
            "{networks}: not changed. It decides which networks reach this server at all, so a \
             web form cannot set it: a page that could widen it could open the server to the \
             internet. Edit \"{networks}\" in the config file on the server; it applies at once"
        );
    }
    Ok(())
}

/// `models_dir` of the "Folders" fieldset, through [`validate_dir_setting`], under the data
/// root; empty = the default (`models`). A value equal to the current one, as the page shows
/// it, is kept as stored, so saving the form unchanged never turns a relative setting into an
/// absolute one.
fn parse_models_dir(
    c: &mut Config,
    form: &std::collections::HashMap<String, String>,
) -> Result<()> {
    if let Some(v) = form.get("models_dir").map(|v| v.trim())
        && v != c.models_dir.display().to_string()
    {
        c.models_dir = if v.is_empty() {
            Config::default().models_dir
        } else {
            let root = c.data_root();
            validate_dir_setting("models_dir", v, &root)?.unwrap_or_else(|| root.join("models"))
        };
    }
    Ok(())
}

/// A model file path (`path` or `classes`) of a models list that the saved config does not
/// have yet: new or changed. See [`new_model_paths`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewModelPath {
    /// Effective model name.
    pub model: String,
    /// `path` or `classes`.
    pub field: &'static str,
    /// The path as configured (relative ones are under the data root).
    pub path: PathBuf,
}

/// The `path` / `classes` values of `after`'s models that no model of `before` uses in the same
/// field: what a models JSON edit added or changed. Unchanged entries (and values only moved
/// between entries) are not listed, so existing configs are never re-checked. The fields are
/// compared apart because they have rules of their own: a file known as a `path` is new as
/// `classes` ([`check_classes_file`]).
pub fn new_model_paths(before: &Config, after: &Config) -> Vec<NewModelPath> {
    let known: std::collections::HashSet<(&str, &std::path::Path)> = before
        .models
        .iter()
        .flat_map(|m| {
            std::iter::once(("path", m.path.as_path()))
                .chain(m.classes.as_deref().map(|c| ("classes", c)))
        })
        .collect();
    let mut out = Vec::new();
    for m in &after.models {
        for (field, p) in [("path", Some(&m.path)), ("classes", m.classes.as_ref())] {
            if let Some(p) = p
                && !known.contains(&(field, p.as_path()))
            {
                out.push(NewModelPath {
                    model: m.effective_name(),
                    field,
                    path: p.clone(),
                });
            }
        }
    }
    out
}

/// The rule of a classes file chosen in the web UI: a `.yaml` / `.yml` by name, and not inside a
/// protected folder of the data root, also through a link ([`crate::config::inside_protected`]).
/// Never the loader's rule: a config file (and `add-model`) may name any file.
pub fn check_classes_file(p: &std::path::Path, data_root: &std::path::Path) -> Result<()> {
    if !crate::resources::actions::is_classes_file(p) {
        anyhow::bail!(
            "the classes file {} must be a .yaml or .yml file; rename it, or set `classes` in the \
             config file",
            p.display()
        );
    }
    if let Some(d) = crate::config::inside_protected(p, data_root) {
        anyhow::bail!(
            "the classes file {} is inside {}, which keeps the service's secrets or the programs \
             it runs; move it beside the model",
            p.display(),
            d.display()
        );
    }
    Ok(())
}

/// [`check_classes_file`] for every `classes` of `after` that is new against `before`
/// ([`new_model_paths`]), as typed or as found beside a model added by path.
pub fn check_new_classes(before: &Config, after: &Config) -> Result<()> {
    let root = after.data_root();
    for n in new_model_paths(before, after) {
        if n.field == "classes" {
            check_classes_file(&after.data_path(&n.path), &root)
                .map_err(|e| anyhow::anyhow!("models: model '{}': {e:#}", n.model))?;
        }
    }
    Ok(())
}

/// The "Night / IR" fieldset: `night_confidence_threshold` and `night_person_threshold`
/// (empty = off), `person_aspect_min` / `person_aspect_max` (both or neither), and the
/// `drop_person_on_plant` / `static_suppression` checkboxes, read only with the fieldset's
/// `night_settings` marker. Only the parts the fieldset shows are changed: other label
/// thresholds and overlap rules stay as configured.
fn parse_night_fields(
    c: &mut Config,
    form: &std::collections::HashMap<String, String>,
) -> Result<()> {
    use anyhow::bail;
    let get = |k: &str| form.get(k).map(|v| v.trim());
    let opt = |field: &str| -> Result<Option<f32>> {
        match get(field) {
            None | Some("") => Ok(None),
            Some(v) => {
                let x: f32 = v
                    .parse()
                    .map_err(|_| anyhow::anyhow!("{field}: '{v}' is not a valid number"))?;
                Ok(Some(x))
            }
        }
    };
    if form.contains_key("night_confidence_threshold") {
        let t = opt("night_confidence_threshold")?;
        if let Some(t) = t {
            check_threshold("night_confidence_threshold", t)?;
        }
        c.night_confidence_threshold = t;
    }
    if form.contains_key("night_person_threshold") {
        let t = opt("night_person_threshold")?;
        c.night_label_thresholds
            .retain(|k, _| !k.eq_ignore_ascii_case(crate::model::filters::PERSON));
        if let Some(t) = t {
            check_threshold("night_label_thresholds.person", t)?;
            c.night_label_thresholds
                .insert(crate::model::filters::PERSON.to_string(), t);
        }
    }
    if form.contains_key("person_aspect_min") || form.contains_key("person_aspect_max") {
        c.person_aspect = match (opt("person_aspect_min")?, opt("person_aspect_max")?) {
            (None, None) => None,
            (Some(lo), Some(hi)) => Some([lo, hi]),
            _ => bail!(
                "person_aspect: set both the minimum and the maximum width/height (e.g. 0.2 and \
                 0.9), or clear both to turn the rule off"
            ),
        };
    }
    if form.contains_key("night_settings") {
        let checkbox = |k: &str| get(k).is_some_and(truthy);
        let want = checkbox("drop_person_on_plant");
        if want && !has_plant_rule(c) {
            c.suppress_overlaps
                .push(crate::model::filters::OverlapRule {
                    drop: PLANT_RULE.0.to_string(),
                    if_overlaps: PLANT_RULE.1.to_string(),
                    iou: crate::model::filters::DEFAULT_OVERLAP_IOU,
                    night_only: false,
                });
        } else if !want {
            c.suppress_overlaps.retain(|r| !is_plant_rule(r));
        }
        c.static_suppression.enabled = checkbox("static_suppression");
    }
    Ok(())
}

/// Apply the Models card of the `/config` page: exactly the models named in `enabled` (effective
/// names, matched like `/v1/vision/custom/{model}`) are enabled, the rest disabled, and
/// `default_model` becomes `default` (an empty/absent `default` clears it). A chosen default that
/// is not checked is enabled too. Fails without modifying `config` when a name is unknown or no
/// model ends up enabled.
pub fn apply_models_selection(
    config: &mut Config,
    enabled: &[String],
    default: Option<&str>,
) -> Result<()> {
    use anyhow::bail;
    let mut c = config.clone();
    let index_of = |name: &str| c.model_index(name);
    let mut on = vec![false; c.models.len()];
    for name in enabled {
        match index_of(name).and_then(|i| on.get_mut(i)) {
            Some(slot) => *slot = true,
            None => bail!("'{name}' is not one of the configured models"),
        }
    }
    let default = default.map(str::trim).filter(|d| !d.is_empty());
    let default_idx = match default {
        Some(d) => match index_of(d) {
            Some(i) => Some(i),
            None => bail!("default model '{d}' is not one of the configured models"),
        },
        None => None,
    };
    if let Some(slot) = default_idx.and_then(|i| on.get_mut(i)) {
        *slot = true;
    }
    if !on.iter().any(|&b| b) {
        bail!("select at least one model to load");
    }
    for (m, e) in c.models.iter_mut().zip(on) {
        m.enabled = e;
    }
    c.default_model = default_idx
        .and_then(|i| c.models.get(i))
        .map(|m| m.effective_name());
    *config = c;
    Ok(())
}

/// A per-model `device` change made by [`apply_model_devices`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceChange {
    pub model: String,
    /// Previous per-model device (None = global).
    pub from: Option<String>,
    /// New per-model device (None = global).
    pub to: Option<String>,
}

impl DeviceChange {
    /// "IPcam-general: global -> openvino:cpu".
    pub fn describe(&self) -> String {
        let show = |d: &Option<String>| d.clone().unwrap_or_else(|| "global".to_string());
        format!("{}: {} -> {}", self.model, show(&self.from), show(&self.to))
    }
}

/// Set the per-model `device` of the named models (matched like `/v1/vision/custom/{model}`);
/// `None` or an empty/"global" value clears it (the model follows the global device). Every
/// name and device is validated first; on error `config` is unchanged. Returns the entries that
/// actually changed.
pub fn apply_model_devices(
    config: &mut Config,
    devices: &[(String, Option<String>)],
) -> Result<Vec<DeviceChange>> {
    let mut c = config.clone();
    let mut changes = Vec::new();
    for (name, device) in devices {
        let Some(m) = c.model_mut(name) else {
            anyhow::bail!("'{name}' is not one of the configured models");
        };
        let device = device
            .as_deref()
            .map(str::trim)
            .filter(|d| !d.is_empty() && !d.eq_ignore_ascii_case("global"));
        let new = match device {
            Some(d) => {
                crate::backend::spec::parse(d)
                    .map_err(|e| anyhow::anyhow!("model '{name}' device: {e}"))?;
                Some(d.to_string())
            }
            None => None,
        };
        if m.device != new {
            changes.push(DeviceChange {
                model: m.effective_name(),
                from: m.device.clone(),
                to: new.clone(),
            });
            m.device = new;
        }
    }
    *config = c;
    Ok(changes)
}

/// A per-model `confidence_threshold` change made by [`apply_model_thresholds`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ThresholdChange {
    pub model: String,
    /// Previous per-model threshold (None = global).
    #[serde(serialize_with = "thr::ser_opt")]
    pub from: Option<f32>,
    #[serde(serialize_with = "thr::ser")]
    pub to: f32,
    /// The global `confidence_threshold`.
    #[serde(serialize_with = "thr::ser")]
    pub global: f32,
}

impl ThresholdChange {
    /// "IPcam-general: 0.50 (global) -> 0.35".
    pub fn describe(&self) -> String {
        let from = match self.from {
            Some(t) => format!("{t:.2}"),
            None => format!("{:.2} (global)", self.global),
        };
        format!("{}: {from} -> {:.2}", self.model, self.to)
    }
}

/// Set the per-model `confidence_threshold` of the named models (matched like
/// `/v1/vision/custom/{model}`). A model whose effective threshold (its own, else the global
/// one) already equals the value is left alone. Every name and value (0 < t <= 1) is validated
/// first; on error `config` is unchanged. Returns the entries that changed.
pub fn apply_model_thresholds(
    config: &mut Config,
    thresholds: &[(String, f32)],
) -> Result<Vec<ThresholdChange>> {
    let mut c = config.clone();
    let global = c.confidence_threshold;
    let mut changes = Vec::new();
    for (name, t) in thresholds {
        // The shared range ([`check_threshold`]); a benchmark pick of 0 (report every box)
        // is never a useful recommendation, so this applier also wants it above 0.
        check_threshold(&format!("model '{name}': confidence_threshold"), *t)?;
        let t = &round_threshold(*t);
        if *t <= 0.0 {
            anyhow::bail!("model '{name}': confidence threshold rounds to 0");
        }
        let Some(m) = c.model_mut(name) else {
            anyhow::bail!("'{name}' is not one of the configured models");
        };
        let effective = m.confidence_threshold.unwrap_or(global);
        if (effective - t).abs() > 1e-6 {
            changes.push(ThresholdChange {
                model: m.effective_name(),
                from: m.confidence_threshold,
                to: *t,
                global,
            });
            m.confidence_threshold = Some(*t);
        }
    }
    *config = c;
    Ok(changes)
}

/// A confidence profile change ([`crate::config::ModelConfig::device_thresholds`]) made by
/// [`apply_device_thresholds`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ProfileChange {
    pub model: String,
    /// Canonical device spec ([`crate::config::device_threshold_key`]).
    pub device: String,
    /// Previous profile value (None = no profile: the device used the model's default).
    #[serde(serialize_with = "thr::ser_opt")]
    pub from: Option<f32>,
    /// New profile value (None = removed).
    #[serde(serialize_with = "thr::ser_opt")]
    pub to: Option<f32>,
}

impl ProfileChange {
    /// "rfdetr-nano on ort:coreml: 0.38 -> 0.30", "... : none -> 0.34" (new),
    /// "... : 0.30 -> none" (removed).
    pub fn describe(&self) -> String {
        let show = |t: Option<f32>| t.map_or_else(|| "none".to_string(), |t| format!("{t:.2}"));
        format!(
            "{} on {}: {} -> {}",
            self.model,
            self.device,
            show(self.from),
            show(self.to)
        )
    }
}

/// Set or remove confidence profiles: each entry is `(model, device, value)`, the model matched
/// like `/v1/vision/custom/{model}`, the device any spec naming one device (stored under its
/// canonical key, [`crate::config::device_threshold_key`]; an existing entry for the same device
/// under another spelling, e.g. `openvino:gpu.0` for `openvino:gpu`, is replaced), and `None`
/// removing the profile. Values must pass [`check_threshold`] and not round to 0. Every entry
/// is validated first; on error `config` is unchanged. A later entry for the same model and
/// device wins. Returns the profiles that actually changed, in first-touched order; the model's
/// `confidence_threshold` is never changed.
pub fn apply_device_thresholds(
    config: &mut Config,
    entries: &[(String, String, Option<f32>)],
) -> Result<Vec<ProfileChange>> {
    use crate::config::{device_threshold_key, lookup_device_threshold, same_device};
    let mut c = config.clone();
    // (model index, canonical device) in first-touched order.
    let mut touched: Vec<(usize, String)> = Vec::new();
    for (name, device, value) in entries {
        let key = device_threshold_key(device)
            .map_err(|e| anyhow::anyhow!("model '{name}' confidence profile: {e}"))?;
        let value = match value {
            Some(t) => {
                check_threshold(&format!("model '{name}': confidence profile for {key}"), *t)?;
                let t = round_threshold(*t);
                if t <= 0.0 {
                    anyhow::bail!("model '{name}': confidence profile for {key} rounds to 0");
                }
                Some(t)
            }
            None => None,
        };
        let Some((i, m)) = c
            .model_index(name)
            .and_then(|i| Some((i, c.models.get_mut(i)?)))
        else {
            anyhow::bail!("'{name}' is not one of the configured models");
        };
        let map = &mut m.device_thresholds;
        if same_value(lookup_device_threshold(map, &key), value) {
            continue;
        }
        map.retain(|k, _| !(k == &key || same_device(k, &key)));
        if let Some(t) = value {
            map.insert(key.clone(), t);
        }
        if !touched.iter().any(|(j, k)| *j == i && *k == key) {
            touched.push((i, key));
        }
    }
    // Models are only edited, never added or removed, so `i` indexes both configs.
    let changes = touched
        .into_iter()
        .filter_map(|(i, key)| {
            let (old, new) = (config.models.get(i)?, c.models.get(i)?);
            let from = lookup_device_threshold(&old.device_thresholds, &key);
            let to = new.device_thresholds.get(&key).copied();
            (!same_value(from, to)).then(|| ProfileChange {
                model: new.effective_name(),
                device: key,
                from,
                to,
            })
        })
        .collect();
    *config = c;
    Ok(changes)
}

/// Two optional thresholds are equal (within `f32` noise).
fn same_value(a: Option<f32>, b: Option<f32>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => (a - b).abs() <= 1e-6,
        (None, None) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests;
