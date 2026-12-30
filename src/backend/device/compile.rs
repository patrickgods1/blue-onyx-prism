//! Loading one model on one device ([`load_model`]): reading it, static shapes, the hint
//! ([`hint_properties`]) and the precision ([`needs_f32`], [`gpu_precision`]) of the compile, and
//! its compile cache.
//!
//! Model cache: before each compile, CACHE_DIR of the device's plugin is pointed at the model's
//! own subfolder `<cache>/openvino-<class>-<precision>/<stem>-<key16>/`
//! ([`ov_cache_dir`] for the precision folder, [`crate::storage::caches::model_cache_dir`] for
//! the subfolder and its `model.txt`), so the storage sweep can remove the blobs of a removed or
//! retrained model while the folder stays in use. CACHE_DIR is a Core property: compiles are
//! serialized under one `Runtimes`, and each `Runtimes` has its own Core, so it never changes
//! under another compile. A [`LoadRequest::no_cache`] compile switches it off instead.

use super::super::spec::Runtime;
use super::super::{Candidate, LoadRequest, ModelInfo, OvCompiled};
use super::ports::{introspect, make_static, read_model};
use super::properties::{compiled_property, core_property, core_set_property, full_device_name};
use super::{DeviceInfo, dynamic_image_shape, find_image_input, image_input_size};
use crate::model::PortSpec;
use crate::model::detr::is_detr;
use crate::model::record::trained_rfdetr_at_load;
use crate::profile::{DeviceTuning, PerfHint};
use anyhow::{Context, Result};
use openvino::{DeviceType, Model, PropertyKey, RwPropertyKey};
use std::time::Instant;

/// The CPU plugin's own `INFERENCE_PRECISION_HINT` (f16 on ARM, f32 / bf16 on x86), read before
/// the first change so later models get it back.
static CPU_DEFAULT_PRECISION: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// CPU: f32 for models that need it ([`needs_f32`]); otherwise the
/// plugin default, restored if an earlier model changed it (the hint is a Core-wide setting).
fn set_cpu_precision(core: &mut openvino::Core, dt: &DeviceType, needs_f32: bool) {
    if !needs_f32 && CPU_DEFAULT_PRECISION.get().is_none() {
        return;
    }
    let default = CPU_DEFAULT_PRECISION.get_or_init(|| {
        core_property(
            core,
            dt.as_ref(),
            &PropertyKey::Rw(RwPropertyKey::HintInferencePrecision),
        )
        .unwrap_or_else(|_| "f32".to_string())
    });
    let want = if needs_f32 { "f32" } else { default.as_str() };
    match core_set_property(core, dt, &RwPropertyKey::HintInferencePrecision, want) {
        Ok(()) => tracing::info!("OpenVINO {dt}: INFERENCE_PRECISION_HINT={want}"),
        Err(e) => {
            tracing::warn!("OpenVINO {dt}: failed to set INFERENCE_PRECISION_HINT={want}: {e}")
        }
    }
}

/// The OpenVINO device class a device name belongs to (`GPU.1` -> `GPU`): Core-level properties
/// such as CACHE_DIR are kept per plugin.
fn device_class(device: &str) -> String {
    device
        .split('.')
        .next()
        .unwrap_or(device)
        .to_ascii_uppercase()
}

/// The OpenVINO model cache folder for compiles on `device` with inference precision
/// `precision`: `<root>/openvino-<class>-<precision>` (`openvino-cpu-f32`, `openvino-gpu-f16`).
/// Each model compiles into its own subfolder of it ([`select_cache_dir`]).
///
/// OpenVINO's blob hash covers only the plugin's `CACHING_PROPERTIES`; for CPU that is just
/// FULL_DEVICE_NAME, so a blob compiled with INFERENCE_PRECISION_HINT=f16 (the transformed,
/// f16-converted graph) was served again after the model moved to f32. One folder per precision
/// means a precision change can never reuse a blob compiled for another one.
pub(crate) fn ov_cache_dir(
    root: &std::path::Path,
    device: &str,
    precision: &str,
) -> std::path::PathBuf {
    let clean = |s: &str| {
        let t: String = s
            .trim()
            .to_ascii_lowercase()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        if t.is_empty() {
            "default".to_string()
        } else {
            t
        }
    };
    root.join(format!(
        "openvino-{}-{}",
        clean(&device_class(device)),
        clean(precision)
    ))
}

/// `true` for a blob OpenVINO wrote directly into the cache root before the per-precision
/// folders (`<decimal hash>.blob`).
fn is_legacy_blob(name: &str) -> bool {
    name.strip_suffix(".blob")
        .is_some_and(|h| !h.is_empty() && h.bytes().all(|b| b.is_ascii_digit()))
}

/// Removes the OpenVINO blobs of older versions from the cache root: they were keyed without
/// the precision (see [`ov_cache_dir`]) and are never read again.
pub(super) fn prune_legacy_blobs(root: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    let mut removed = 0u32;
    for e in entries.flatten() {
        let name = e.file_name();
        let Some(name) = name.to_str() else { continue };
        if is_legacy_blob(name) && e.path().is_file() && std::fs::remove_file(e.path()).is_ok() {
            removed += 1;
        }
    }
    if removed > 0 {
        tracing::info!(
            "OpenVINO cache {}: removed {removed} compiled blob(s) of an older version (cached \
             without their inference precision); models compile once more into openvino-<device>-<precision>/",
            root.display()
        );
    }
}

/// Points CACHE_DIR of `device`'s plugin at `model`'s subfolder of the folder for the precision
/// it compiles with now (read back from the Core; see the module docs). Caching is switched off
/// when that fails, so a blob of another precision is never imported and nothing is written
/// where the sweep cannot tell its model.
fn select_cache_dir(
    core: &mut openvino::Core,
    cache_root: Option<&std::path::Path>,
    device: &str,
    wanted: &str,
    model: &std::path::Path,
) {
    let Some(root) = cache_root else { return };
    let class_name = device_class(device);
    let class = DeviceType::from(class_name.as_str());
    let precision = core_property(
        core,
        class.as_ref(),
        &PropertyKey::Rw(RwPropertyKey::HintInferencePrecision),
    )
    .ok()
    .map(|s| s.trim().to_string())
    .filter(|s| !s.is_empty())
    .unwrap_or_else(|| wanted.to_string());
    let dir = ov_cache_dir(root, device, &precision);
    // `model_cache_dir` records the use of the subfolder and the folder (the storage sweep
    // deletes those no load used for 60 days).
    let set = crate::storage::caches::model_cache_dir(&dir, model)
        .with_context(|| format!("creating OpenVINO cache dir in {}", dir.display()))
        .and_then(|sub| {
            let s = sub
                .to_str()
                .with_context(|| format!("cache dir {} is not valid UTF-8", sub.display()))?;
            core_set_property(core, &class, &RwPropertyKey::CacheDir, s)?;
            Ok(sub)
        });
    match set {
        Ok(sub) => {
            tracing::debug!("OpenVINO {class}: CACHE_DIR={}", sub.display());
        }
        Err(e) => {
            tracing::warn!(
                "OpenVINO {class}: could not use the model cache {} ({e:#}); compiling without \
                 a cache (check that the cache dir is writable)",
                dir.display()
            );
            if let Err(e) = core_set_property(core, &class, &RwPropertyKey::CacheDir, "") {
                tracing::warn!("OpenVINO {class}: failed to switch the model cache off: {e:#}");
            }
        }
    }
}

/// One OpenVINO property a compile sets on its device for its performance hint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HintProp {
    pub key: &'static str,
    pub value: &'static str,
}

/// The properties a compile sets on its device (`CPU`, `GPU`, `GPU.1`, ...) for `hint`, the
/// same on every device. Pure. `PERFORMANCE_HINT` = the hint, always: a plugin keeps the last
/// value, so every compile sets its own.
///
/// Auto-batching (OpenVINO wraps a GPU THROUGHPUT compile in `BATCH:GPU`, which holds requests
/// until a batch fills or `AUTO_BATCH_TIMEOUT` passes) needs no switch: the OpenVINO archive
/// `setup-openvino` installs has no auto-batching plugin, and OpenVINO skips auto-batching
/// without it. Measured on the UHD 630 (plan phase 3.6): THROUGHPUT compiled with
/// NUM_STREAMS=2 and OPTIMAL_NUMBER_OF_INFER_REQUESTS=4, two per stream, no batch. (The Core's
/// `ALLOW_AUTO_BATCHING` cannot be set through the C API's empty device name: that name reaches
/// the AUTO plugin, which refuses the key.)
///
/// The model cache needs no key of its own per hint: the GPU plugin's caching properties
/// include `PERFORMANCE_HINT`, so OpenVINO hashes blobs of the two hints apart.
pub(crate) fn hint_properties(hint: PerfHint) -> [HintProp; 1] {
    [HintProp {
        key: "PERFORMANCE_HINT",
        value: hint.as_str(),
    }]
}

/// Whether the model file `path` with these ports needs f32: a catalog model that does, by its file
/// name ([`crate::resources::catalog::F32_MODELS`]), or a trained RF-DETR of any size, by the
/// record beside it ([`crate::model::record`]): the fine-tunes measured (nano and small) lose most
/// of their confidence in f16. A stock RF-DETR has no such record.
fn needs_f32(path: &std::path::Path, inputs: &[PortSpec], outputs: &[PortSpec]) -> bool {
    path.file_name()
        .and_then(|f| f.to_str())
        .is_some_and(crate::resources::catalog::needs_f32)
        || (is_detr(inputs, outputs) && trained_rfdetr_at_load(path))
}

/// The inference precision on a GPU: the config's when it names one, else f32 for a model that
/// needs it, else f16. Pure.
fn gpu_precision(configured: Option<&str>, needs_f32: bool) -> String {
    configured
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(if needs_f32 { "f32" } else { "f16" })
        .to_ascii_lowercase()
}

#[allow(clippy::too_many_arguments)]
fn compile_on(
    core: &mut openvino::Core,
    cache_root: Option<&std::path::Path>,
    model: &Model,
    device: &str,
    gpu_precision: &str,
    needs_f32: bool,
    hint: PerfHint,
    path: &std::path::Path,
    no_cache: bool,
) -> Result<openvino::CompiledModel> {
    let dt = DeviceType::from(device);
    // Core-wide settings like the precision hint: set before every compile so each model gets
    // its own (THROUGHPUT for a discrete GPU, a many-core CPU or `performance_hint:
    // throughput`, see `profile`).
    for p in hint_properties(hint) {
        let key = RwPropertyKey::Other(p.key.into());
        match core_set_property(core, &dt, &key, p.value) {
            Ok(()) => tracing::debug!("OpenVINO {device}: {}={}", p.key, p.value),
            Err(e) => tracing::warn!(
                "OpenVINO {device}: failed to set {}={}: {e}",
                p.key,
                p.value
            ),
        }
    }
    if device.eq_ignore_ascii_case("CPU") {
        set_cpu_precision(core, &dt, needs_f32);
    }
    if device.to_ascii_uppercase().starts_with("GPU") {
        core_set_property(
            core,
            &dt,
            &RwPropertyKey::HintInferencePrecision,
            gpu_precision,
        )
        .with_context(|| format!("setting INFERENCE_PRECISION_HINT={gpu_precision} on {device}"))?;
        tracing::info!("OpenVINO {device}: INFERENCE_PRECISION_HINT={gpu_precision}");
    }
    // Fallback key when the Core cannot report the hint it compiles with.
    let wanted = if device.to_ascii_uppercase().starts_with("GPU") {
        gpu_precision
    } else if needs_f32 {
        "f32"
    } else {
        CPU_DEFAULT_PRECISION
            .get()
            .map_or("default", String::as_str)
    };
    if no_cache {
        // [`LoadRequest::no_cache`]: a throwaway model, whose blob would never be read again. The
        // next compile points CACHE_DIR at its folder again (`select_cache_dir`).
        if cache_root.is_some() {
            let class_name = device_class(device);
            let class = DeviceType::from(class_name.as_str());
            match core_set_property(core, &class, &RwPropertyKey::CacheDir, "") {
                Ok(()) => {
                    tracing::debug!("OpenVINO {class}: no model cache for {}", path.display())
                }
                Err(e) => tracing::warn!(
                    "OpenVINO {class}: could not switch the model cache off for {} ({e:#}); its \
                     compiled blob goes to the cache",
                    path.display()
                ),
            }
        }
    } else {
        select_cache_dir(core, cache_root, device, wanted, path);
    }
    core.compile_model(model, dt)
        .with_context(|| format!("compiling model {} on {device}", path.display()))
}

/// With several GPUs (`GPU.0`, `GPU.1`, ...), OpenVINO's OpenCL plugin can also list non-Intel
/// cards (e.g. an NVIDIA dGPU). A bare `GPU` request is resolved to the first Intel GPU so it never
/// lands on an unsupported device. Explicit `GPU.N` requests are honoured as-is.
fn prefer_intel_gpu(core: &openvino::Core, primary: &str, available: &[String]) -> Option<String> {
    if !primary.eq_ignore_ascii_case("GPU") || !available.iter().any(|d| d.starts_with("GPU.")) {
        return None;
    }
    // Same resolution as `Runtimes::device_class` (through the probe), so the tuning class and
    // the compiled device agree (BE-09).
    let gpus: Vec<super::super::select::OvDevice> = available
        .iter()
        .filter(|d| d.starts_with("GPU."))
        .map(|d| super::super::select::OvDevice {
            name: d.clone(),
            full_name: full_device_name(core, d),
            device_type: None,
        })
        .collect();
    super::super::select::bare_gpu_device(&gpus)
        .filter(|d| d.name != "GPU.0")
        .map(|d| d.name.clone())
}

/// Read, reshape to static, compile on exactly `cand.device` (an OpenVINO device; a bare `GPU`
/// may resolve to the first Intel `GPU.N`) and introspect ports. No fallback here.
pub(crate) fn load_model(
    core: &mut openvino::Core,
    cache_root: Option<&std::path::Path>,
    available: &[String],
    cand: &Candidate,
    req: &LoadRequest,
    tuning: &DeviceTuning,
) -> Result<OvCompiled> {
    let mut primary = cand
        .device
        .openvino_device()
        .with_context(|| format!("{} is not an OpenVINO device", cand.device))?;
    let path = &req.path;
    if !path.is_file() {
        anyhow::bail!("model file {} does not exist", path.display());
    }
    let t0 = Instant::now();
    let mut model = read_model(core, path)?;
    let (inputs, outputs) =
        introspect(&model).with_context(|| format!("introspecting model {}", path.display()))?;
    let image_default = dynamic_image_shape(path, &outputs);
    let image_idx = find_image_input(&inputs).with_context(|| {
        format!(
            "model {}: no image input (named 'images'/'input' or 4-D) among {:?}",
            path.display(),
            inputs
                .iter()
                .map(|p| (&p.name, &p.shape))
                .collect::<Vec<_>>()
        )
    })?;
    let (inputs, outputs) = if make_static(&mut model, &inputs, image_idx, &image_default, path)? {
        introspect(&model)
            .with_context(|| format!("introspecting reshaped model {}", path.display()))?
    } else {
        // Nothing was reshaped: the ports read above are still the model's.
        (inputs, outputs)
    };
    let img = inputs.get(image_idx).with_context(|| {
        format!(
            "model {}: image input disappeared after reshape",
            path.display()
        )
    })?;
    // Checked before the compile, so an oversized input fails here rather than in a plugin.
    let input_size = image_input_size(path, img)?;
    let image_input = img.name.clone();

    if let Some(intel) = prefer_intel_gpu(core, &primary, available) {
        tracing::info!(
            "model {}: device GPU resolved to {intel} (first Intel GPU; non-Intel OpenCL GPUs are skipped)",
            path.display()
        );
        primary = intel;
    }
    let needs_f32 = needs_f32(path, &inputs, &outputs);
    let precision = gpu_precision(req.gpu_precision.as_deref(), needs_f32);
    let compiled = compile_on(
        core,
        cache_root,
        &model,
        &primary,
        &precision,
        needs_f32,
        tuning.hint,
        path,
        super::super::load_guard::no_cache(req.no_cache),
    )?;
    let actual = primary;
    let compile_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    // Streams the plugin created for the hint (THROUGHPUT: several); bounds `inflight`.
    let read_count = |key: PropertyKey| {
        compiled_property(&compiled, &key)
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
    };
    let streams = read_count(PropertyKey::Rw(RwPropertyKey::NumStreams));
    let optimal_requests = read_count(PropertyKey::OptimalNumberOfInferRequests);
    let device = DeviceInfo {
        requested: req.requested.clone(),
        full_name: full_device_name(core, &actual),
        actual,
        fell_back: cand.fell_back,
        runtime: Runtime::OpenVino,
        spec: cand.device.to_string(),
    };
    tracing::info!(
        "model {} compiled on {} ({}) in {compile_ms} ms, PERFORMANCE_HINT={}, NUM_STREAMS={}, \
         OPTIMAL_NUMBER_OF_INFER_REQUESTS={}; inputs {:?}, outputs {:?}",
        path.display(),
        device.actual,
        device.full_name,
        tuning.hint.as_str(),
        streams.map_or("?".to_string(), |n| n.to_string()),
        optimal_requests.map_or("?".to_string(), |n| n.to_string()),
        inputs
            .iter()
            .map(|p| (&p.name, &p.shape))
            .collect::<Vec<_>>(),
        outputs
            .iter()
            .map(|p| (&p.name, &p.shape))
            .collect::<Vec<_>>()
    );
    Ok(OvCompiled {
        compiled,
        tuning: *tuning,
        streams,
        optimal_requests,
        info: ModelInfo {
            path: path.clone(),
            inputs,
            outputs,
            device,
            image_input,
            input_size,
            compile_ms,
        },
    })
}

#[cfg(test)]
mod tests;
