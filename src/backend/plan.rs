//! Load plan: the ordered devices a model is tried on, and the loop that tries them.
//!
//! Pure (no runtime libraries): [`plan_for`] turns a [`DeviceSpec`] plus the machine's
//! [`Selection`] into candidates, and [`try_candidates`] runs a caller-supplied attempt
//! (compile + create request + warm-up in the worker) on each until one succeeds.
//!
//! Semantics:
//! - `auto` -> the `select` ranking ([`auto_candidates`]; reordered by the model's benchmark
//!   speed order when it has one, `Selection::apply_measured_order`): the first candidate is not
//!   a fallback, every later one (down to CPU) is. A machine whose ranking is CPU only loads CPU as
//!   a regular pick, with a note when a GPU was found but nothing GPU-class can run.
//! - `openvino:gpu[.N]` -> GPU, then CPU as a fallback. When OpenVINO does not list the requested
//!   GPU (no GPU at all for `gpu`, no `GPU.N` for `gpu.N`), only CPU is tried, with a note, and it
//!   counts as a fallback (unchanged from the old `DeviceSelection`).
//! - `openvino:cpu` / `openvino:npu` -> just that device (plus ONNX Runtime CPU as a fallback
//!   when OpenVINO cannot run it, e.g. the OpenVINO runtime is missing).
//! - `ort:*` -> that device (with a note when the detected hardware has no such index), then
//!   the best other CPU option ([`best_cpu`]: OpenVINO CPU, else ONNX Runtime CPU) as a fallback.
//!
//! "No GPU" fallbacks also use [`best_cpu`], so a legacy `GPU` config on a machine with only
//! ONNX Runtime lands on `ort:cpu`.

use super::detect::HardwareInfo;
use super::select::{RuntimeProbe, Selection, is_ov_gpu, ov_gpu_name_matches, select};
use super::spec::{Device, DeviceSpec, Runtime, Target};
use anyhow::Result;
use tracing::warn;

/// One device to try.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub device: Device,
    /// Reported as `DeviceInfo::fell_back` (", fallback" in `executionProvider`) when this
    /// candidate is the one that loads.
    pub fell_back: bool,
    /// Why the plan already deviates from the request before anything was tried (logged).
    pub note: Option<String>,
}

impl Candidate {
    fn new(device: Device, fell_back: bool) -> Self {
        Self {
            device,
            fell_back,
            note: None,
        }
    }
}

/// Why a device candidate failed to load, as far as trying it again is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadFailure {
    /// The device has no memory for it now; something else may free some.
    Memory,
    /// The device stopped answering or was reset; it may come back.
    DeviceLost,
    /// Anything else: a model that does not compile there or a missing runtime fails the same
    /// way every time.
    Other,
}

impl LoadFailure {
    /// Classify the error of a compile or a warm-up by its text: the runtimes report these
    /// conditions only in their messages (OpenCL, CUDA and DXGI names), and neither the
    /// backend's own context nor a model path holds any of the phrases below.
    pub fn of(e: &anyhow::Error) -> Self {
        Self::of_text(&format!("{e:#}"))
    }

    /// [`Self::of`] on the text of an error.
    pub fn of_text(text: &str) -> Self {
        const MEMORY: &[&str] = &[
            "out of memory",
            "out_of_memory",
            "outofmemory",
            "cl_out_of_resources",
            "cl_out_of_host_memory",
            "cl_mem_object_allocation_failure",
            "out of gpu resources",
            "exceeded max size of memory object allocation",
            "failed to allocate",
            "allocation failed",
            "bad_alloc",
            "bad allocation",
            "not enough memory",
            "insufficient memory",
            "8007000e",
        ];
        const DEVICE_LOST: &[&str] = &[
            "device lost",
            "device_lost",
            "device removed",
            "device_removed",
            "device hung",
            "device_hung",
            "device_reset",
            "device instance has been suspended",
            "may have been reset or lost",
            "the device driver may have hung",
            "cl_device_not_available",
            "cuda_error_unknown",
            "cuda failure 999",
            "launch_timeout",
            "fallen off the bus",
            "887a0005",
            "887a0006",
            "887a0007",
            "887a0020",
        ];
        let text = text.to_ascii_lowercase();
        let has = |list: &[&str]| list.iter().any(|p| text.contains(p));
        if has(MEMORY) {
            Self::Memory
        } else if has(DEVICE_LOST) {
            Self::DeviceLost
        } else {
            Self::Other
        }
    }

    /// True when the same candidate may work later.
    pub fn retryable(self) -> bool {
        self != Self::Other
    }
}

/// A candidate better than the device a model loaded on, which failed for a reason that may
/// pass ([`LoadFailure::retryable`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Better {
    pub candidate: Candidate,
    pub failure: LoadFailure,
    /// The error, for the log.
    pub reason: String,
}

impl Better {
    /// `candidate`'s failure `e`, when it is worth another try.
    pub fn of(candidate: &Candidate, e: &anyhow::Error) -> Option<Self> {
        let failure = LoadFailure::of(e);
        failure.retryable().then(|| Self {
            candidate: candidate.clone(),
            failure,
            reason: format!("{e:#}"),
        })
    }
}

/// True when `now` comes after `before` in `candidates`: the model runs on a lesser device than
/// it did. Specs are canonical (`DeviceInfo::spec`); one that is not listed compares as false.
pub fn lesser_device(candidates: &[Candidate], before: &str, now: &str) -> bool {
    let at = |spec: &str| candidates.iter().position(|c| c.device.to_string() == spec);
    matches!((at(before), at(now)), (Some(b), Some(n)) if n > b)
}

/// Ordered candidates for `spec` on a machine described by `sel` (from [`select`]).
pub fn plan_for(
    spec: &DeviceSpec,
    sel: &Selection,
    available_ov_devices: &[String],
) -> Vec<Candidate> {
    match spec {
        DeviceSpec::Auto => auto_candidates(sel),
        DeviceSpec::Device(d) => explicit_candidates(*d, sel, available_ov_devices),
    }
}

/// Ordered candidates for `spec` knowing only the device names OpenVINO lists
/// (`["CPU", "GPU.0", ..]`): `auto` is ranked as if no other runtime or GPU were present, which
/// for OpenVINO with an Intel GPU is `openvino:gpu`, then `openvino:cpu`.
pub fn plan_candidates(spec: &DeviceSpec, available_ov_devices: &[String]) -> Vec<Candidate> {
    let sel = select(
        &HardwareInfo::default(),
        &RuntimeProbe::openvino_only(available_ov_devices),
        true,
    );
    plan_for(spec, &sel, available_ov_devices)
}

fn ort_cpu() -> Device {
    Device {
        runtime: Runtime::Ort,
        target: Target::Cpu,
        index: None,
    }
}

fn runnable(sel: &Selection, d: &Device) -> bool {
    sel.option(d).is_some_and(|o| o.runnable)
}

/// The best CPU option (`force_cpu`, "no GPU" fallbacks): OpenVINO CPU when it can run, else
/// ONNX Runtime CPU when it can, else OpenVINO CPU (so the error names the missing runtime).
pub fn best_cpu(sel: &Selection) -> Device {
    [Device::OPENVINO_CPU, ort_cpu()]
        .into_iter()
        .find(|d| runnable(sel, d))
        .unwrap_or(Device::OPENVINO_CPU)
}

/// CPU fallback for an explicit `device`: the first runnable CPU option other than `device`,
/// else OpenVINO CPU unless that is `device` itself.
fn fallback_cpu(sel: &Selection, device: Device) -> Option<Device> {
    [Device::OPENVINO_CPU, ort_cpu()]
        .into_iter()
        .filter(|d| *d != device)
        .find(|d| runnable(sel, d))
        .or_else(|| (device != Device::OPENVINO_CPU).then_some(Device::OPENVINO_CPU))
}

/// The `auto` ranking as candidates. Without anything runnable, OpenVINO CPU is still tried so
/// the error names the missing runtime.
pub fn auto_candidates(sel: &Selection) -> Vec<Candidate> {
    if sel.auto.is_empty() {
        return vec![Candidate {
            note: Some(
                "no runnable device found, because no inference runtime loaded (OpenVINO and \
                 ONNX Runtime missing or failed to initialize); trying OpenVINO CPU so its error \
                 is shown; run `setup-openvino` (or `setup-onnxruntime`) and check `list-devices`"
                    .to_string(),
            ),
            ..Candidate::new(Device::OPENVINO_CPU, false)
        }];
    }
    let mut out: Vec<Candidate> = sel
        .auto
        .iter()
        .enumerate()
        .map(|(i, d)| Candidate::new(*d, i > 0))
        .collect();
    if let [only] = out.as_mut_slice()
        && only.device.is_cpu()
    {
        let blocked: Vec<String> = sel
            .options
            .iter()
            .filter(|o| !o.runnable && o.spec.is_gpu_like())
            .map(|o| {
                format!(
                    "{}: {}",
                    o.spec,
                    o.reason.as_deref().unwrap_or("not runnable")
                )
            })
            .collect();
        if !blocked.is_empty() {
            only.note = Some(format!(
                "no GPU option can run ({}); using {}; fix the reason shown for the GPU (or \
                 download what `list-devices` offers) to use it",
                blocked.join("; "),
                only.device
            ));
        }
    }
    out
}

/// An explicit device, then its fallback.
fn explicit_candidates(
    device: Device,
    sel: &Selection,
    available_ov_devices: &[String],
) -> Vec<Candidate> {
    let fallback = |d: Device| Candidate::new(d, true);
    match (device.runtime, device.target) {
        (Runtime::OpenVino, Target::Gpu) => {
            let cpu = best_cpu(sel);
            if ov_gpu_listed(available_ov_devices, device.index) {
                vec![Candidate::new(device, false), fallback(cpu)]
            } else {
                let requested = device.openvino_device().unwrap_or_default();
                let using = if cpu == Device::OPENVINO_CPU {
                    "CPU".to_string()
                } else {
                    cpu.to_string()
                };
                let cause = if available_ov_devices.iter().any(|d| is_ov_gpu(d)) {
                    "the GPU index is probably wrong"
                } else {
                    "OpenVINO sees no GPU (Intel graphics driver / compute runtime missing?)"
                };
                vec![Candidate {
                    note: Some(format!(
                        "requested device {requested} not available (devices: {available_ov_devices:?}); \
                         {cause}; using {using}; set `device` to a listed device or run `list-devices`"
                    )),
                    ..fallback(cpu)
                }]
            }
        }
        (Runtime::OpenVino, _) => {
            let mut out = vec![Candidate::new(device, false)];
            if !runnable(sel, &device)
                && let Some(cpu) = fallback_cpu(sel, device).filter(|d| runnable(sel, d))
            {
                out.push(fallback(cpu));
            }
            out
        }
        (Runtime::Ort, _) => {
            let mut out = vec![Candidate {
                note: missing_index_note(device, sel),
                ..Candidate::new(device, false)
            }];
            out.extend(fallback_cpu(sel, device).map(fallback));
            out
        }
    }
}

/// Whether OpenVINO lists the GPU `index` asks for: any GPU for a bare `openvino:gpu`; for
/// `openvino:gpu.N` the rule of [`ov_gpu_name_matches`].
fn ov_gpu_listed(available: &[String], index: Option<u32>) -> bool {
    let names = available.iter().map(String::as_str);
    match index {
        None => available.iter().any(|d| is_ov_gpu(d)),
        Some(n) => ov_gpu_name_matches(names, n).is_some(),
    }
}

/// For an explicit ONNX Runtime device with an index (`ort:cuda:3`): a note when the detected
/// hardware lists devices of that kind but none with that index. The device is still tried
/// (detection can miss a GPU), the note says why it will most likely fail.
fn missing_index_note(device: Device, sel: &Selection) -> Option<String> {
    let n = device.index?;
    let have: Vec<String> = sel
        .options
        .iter()
        .filter(|o| {
            o.spec.runtime == device.runtime
                && o.spec.target == device.target
                && o.spec.index.is_some()
        })
        .map(|o| o.spec.to_string())
        .collect();
    if have.is_empty() || have.contains(&device.to_string()) {
        return None;
    }
    Some(format!(
        "no {} device with index {n} (have {}: {}); the index is probably wrong; trying it anyway, \
         set `device` to a listed one or run `list-devices`",
        device.target.as_str(),
        have.len(),
        have.join(", ")
    ))
}

/// Run `attempt` on each candidate in order and return the first success. Failures are logged
/// (`warn!`, prefixed with `label`) and, when every candidate fails, listed in the error.
pub fn try_candidates<T>(
    label: &str,
    candidates: &[Candidate],
    mut attempt: impl FnMut(&Candidate) -> Result<T>,
) -> Result<T> {
    let mut failures: Vec<(String, anyhow::Error)> = Vec::new();
    for (i, cand) in candidates.iter().enumerate() {
        if let Some(note) = &cand.note {
            warn!("{label}: {note}");
        }
        match attempt(cand) {
            Ok(v) => return Ok(v),
            Err(e) => {
                match candidates.get(i + 1) {
                    Some(next) => warn!(
                        "{label}: {} failed: {e:#}; trying {}",
                        cand.device, next.device
                    ),
                    None if candidates.len() > 1 => warn!("{label}: {} failed: {e:#}", cand.device),
                    None => {}
                }
                failures.push((cand.device.to_string(), e));
            }
        }
    }
    match failures.as_slice() {
        [] => anyhow::bail!("{label}: no device to try"),
        // A single candidate keeps its own error chain.
        [_] => Err(failures
            .into_iter()
            .map(|(_, e)| e)
            .next()
            .unwrap_or_else(|| anyhow::anyhow!("{label}: no device to try"))),
        _ => {
            let list: Vec<String> = failures
                .iter()
                .map(|(dev, e)| format!("{dev}: {e:#}"))
                .collect();
            anyhow::bail!("every device failed ({})", list.join("; "))
        }
    }
}

#[cfg(test)]
mod tests;
