//! The device snapshot (hardware + runtimes) and `GET /v1/devices`.

use super::{AppState, blocking, live};
use crate::backend::detect::HardwareInfo;
use crate::backend::select::{OpenVinoProbe, OrtProbe, RuntimeProbe, Selection, select};
use crate::backend::spec::{self, DeviceSpec};
use crate::config::{Config, ModelConfig};
use crate::setup_onnxruntime::InstalledOrt;
use axum::Json;
use axum::extract::State;
use std::sync::Arc;

/// "Force CPU is on — overrides device auto (would use ort:coreml)" when `force_cpu` is set.
pub(super) fn force_cpu_note(cfg: &Config, snap: &DevicesSnapshot) -> Option<String> {
    if !cfg.force_cpu {
        return None;
    }
    let would = match spec::parse(&cfg.device) {
        Ok(DeviceSpec::Auto) => snap
            .selection
            .auto_pick()
            .map_or_else(|| "nothing runnable".to_string(), |o| o.spec.to_string()),
        Ok(d) => d.with_default_index(cfg.gpu_index).to_string(),
        Err(_) => cfg.device.trim().to_string(),
    };
    Some(format!(
        "Force CPU is on \u{2014} overrides device {} (would use {would}). Uncheck Force CPU on \
         the Config page to use it.",
        cfg.device.trim()
    ))
}

/// Hardware, runtimes and device options as seen by this process.
pub(super) struct DevicesSnapshot {
    pub(super) hardware: HardwareInfo,
    /// Global options and `auto` ranking (any model, with an `.onnx`).
    pub(super) selection: Selection,
    /// What the options were built from (per-model selections, [`Self::model_selection`]).
    pub(super) probe: RuntimeProbe,
    pub(super) openvino_version: String,
    pub(super) openvino_devices: Vec<String>,
    pub(super) onnxruntime: Option<InstalledOrt>,
}

impl DevicesSnapshot {
    /// The selection model `m` loads with: see [`model_selection`].
    pub(super) fn model_selection(
        &self,
        state: &AppState,
        cfg: &Config,
        m: &ModelConfig,
    ) -> Selection {
        model_selection(state, &self.hardware, &self.probe, cfg, m)
    }

    /// Display text of the device `auto` resolves to.
    pub(super) fn auto_pick_label(&self) -> String {
        match self.selection.auto_pick() {
            Some(o) => format!("{} \u{b7} {}", o.spec, o.label),
            None => "nothing runnable".to_string(),
        }
    }

    pub(super) fn onnxruntime_label(&self) -> String {
        match &self.onnxruntime {
            Some(o) => format!("{} ({})", o.version, o.flavor),
            None => "not installed (run setup-onnxruntime)".to_string(),
        }
    }
}

/// The selection model `m` loads with (after a restart, as the registry builds it): its own
/// `.onnx` check, and `auto` ordered by the model's benchmark speed order from the current
/// `benchmark.json` (cached by file stamp, see `live::bench_summary`).
pub(super) fn model_selection(
    state: &AppState,
    hw: &HardwareInfo,
    probe: &RuntimeProbe,
    cfg: &Config,
    m: &ModelConfig,
) -> Selection {
    let path = cfg.data_path(&m.path);
    let mut sel = select(
        hw,
        probe,
        crate::backend::select::onnx_path_for(&path).is_some(),
    );
    let bench = live::bench_summary(&crate::benchmark::results_path(&state.config_path));
    let key = m.key();
    if let Some(order) = (*bench)
        .as_ref()
        .and_then(|b| b.models.get(&key))
        .and_then(|f| f.auto_order.as_deref())
    {
        sel.apply_measured_order(order);
    }
    sel
}

/// Hardware and runtime probe of this generation: the shared runtimes' own when they are free,
/// else (a worker holds the lock while compiling; waiting would stall the page) the same facts
/// captured when the registry started ([`crate::registry::StartupDevices`]). None only for
/// registries without runtimes.
pub(super) fn runtime_facts(state: &AppState) -> Option<(HardwareInfo, RuntimeProbe)> {
    let reg = &state.registry;
    reg.runtimes()
        .and_then(|rt| {
            let rt = rt.try_lock().ok()?;
            Some((rt.hardware().clone(), rt.probe().clone()))
        })
        .or_else(|| {
            reg.startup_devices()
                .map(|s| (s.hardware.clone(), s.probe.clone()))
        })
}

/// Snapshot of the process's devices, from [`runtime_facts`], else (registries without
/// runtimes) rebuilt from the OpenVINO facts the registry captured at startup. The global
/// selection is `Runtimes::selection(None)`'s: any model, an `.onnx` assumed, no measured order
/// (per-model orders come from [`DevicesSnapshot::model_selection`]).
pub(super) fn devices_snapshot(state: &AppState) -> DevicesSnapshot {
    let info = &state.registry.runtime_info;
    let facts = runtime_facts(state);
    let live_probe = facts.as_ref().map(|(_, p)| p.clone());
    let (hardware, probe) = facts.unwrap_or_else(|| {
        let hardware = crate::backend::detect::hardware().clone();
        let probe = if info.openvino_version.is_empty() && info.available_devices.is_empty() {
            RuntimeProbe {
                openvino: OpenVinoProbe::unavailable(crate::backend::OV_UNAVAILABLE),
                ort: OrtProbe::not_in_build(),
            }
        } else {
            RuntimeProbe::openvino_only(&info.available_devices)
        };
        (hardware, probe)
    });
    let mut selection = select(&hardware, &probe, true);
    // Options a download would make runnable ("downloadable").
    {
        let cfg = state.config_read();
        let root = crate::resources::download_root(&cfg);
        let installed = crate::resources::detect_installed(&cfg, &root, live_probe);
        crate::resources::resolve::annotate_selection(
            &mut selection,
            &cfg,
            &hardware,
            &installed,
            true,
        );
    }
    // The install the ONNX Runtime loader picks (explicit dir, ORT_DYLIB_PATH, active flavor,
    // legacy flat dir, ...), searched under `download_dir` like the loader does.
    let ort_opts = state.config_read().ort_options();
    let onnxruntime = ort_opts
        .lookup()
        .library
        .and_then(|lib| lib.parent().map(std::path::Path::to_path_buf))
        .and_then(|dir| crate::setup_onnxruntime::installed(&dir));
    DevicesSnapshot {
        hardware,
        selection,
        probe,
        openvino_version: info.openvino_version.clone(),
        openvino_devices: info.available_devices.clone(),
        onnxruntime,
    }
}

/// The hardware profile of the running generation and its decode + preprocess threads, else
/// (registries without runtimes) the profile the current config gives.
pub(super) fn profile_view(state: &AppState) -> (crate::profile::Profile, usize) {
    if let Some((p, n)) = state.registry.profile() {
        return (p.clone(), n);
    }
    let cfg = state.config_read();
    let p = cfg.profile();
    let n = crate::registry::preprocess_threads(&cfg, &p, &[]);
    (p, n)
}

/// `gpuMemory` of `GET /v1/devices`: every adapter with a live reading
/// ([`crate::backend::vram::VramReading`], `index` = `hardware.gpus[].index`) and the loaded
/// models holding memory on it (`models`: `{model, device, adapter, heldMb}`). Empty where no
/// adapter can be read (macOS: unified memory).
pub(super) fn gpu_memory_json(
    readings: &[crate::backend::vram::VramReading],
    holders: &[crate::backend::vram::Holder],
) -> serde_json::Value {
    readings
        .iter()
        .map(|r| {
            let mut v = serde_json::to_value(r).unwrap_or_default();
            if let Some(o) = v.as_object_mut() {
                o.insert("usedMb".into(), r.used_mb().into());
                o.insert("text".into(), r.text().into());
                o.insert(
                    "models".into(),
                    serde_json::to_value(
                        holders
                            .iter()
                            .filter(|h| h.adapter == r.index)
                            .collect::<Vec<_>>(),
                    )
                    .unwrap_or_default(),
                );
            }
            v
        })
        .collect()
}

/// `GET /v1/devices`: detected hardware, runtimes and every device option with `auto`'s pick.
pub(super) async fn devices_json(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    blocking(move || {
        let snap = devices_snapshot(&state);
        let (profile, threads) = profile_view(&state);
        Json(serde_json::json!({
            "success": true,
            "hardware": snap.hardware,
            "runtimes": {
                "openvino": {
                    "version": snap.openvino_version,
                    "devices": snap.openvino_devices,
                },
                "onnxruntime": snap.onnxruntime.as_ref().map(|o| serde_json::json!({
                    "version": o.version,
                    "flavor": o.flavor,
                })),
            },
            "selection": snap.selection,
            "autoPick": snap.selection.auto_pick().map(|o| o.spec.to_string()),
            "profile": profile.to_json(threads),
            "gpuMemory": gpu_memory_json(
                &crate::backend::vram::readings(),
                &crate::backend::vram::holders(),
            ),
        }))
    })
    .await
}

#[cfg(test)]
mod tests;
