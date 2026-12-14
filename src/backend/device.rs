//! OpenVINO core properties, model loading on one device, tensor IO. The GPU->CPU fallback is
//! the caller's candidate loop (`plan.rs`, `WorkerCtx::load`).
//!
//! Built against the `openvino` 0.11 crate (runtime-linking). Port metadata is read from the
//! (possibly reshaped) `Model` before compilation; tensors are addressed by port index so models
//! whose ports have no tensor names still work.
//!
//! Model cache: before each compile, CACHE_DIR of the device's plugin is pointed at the model's
//! own subfolder `<cache>/openvino-<class>-<precision>/<stem>-<key16>/`
//! ([`ov_cache_dir`] for the precision folder, [`crate::storage::caches::model_cache_dir`] for
//! the subfolder and its `model.txt`), so the storage sweep can remove the blobs of a removed or
//! retrained model while the folder stays in use. CACHE_DIR is a Core property: compiles are
//! serialized under one `Runtimes`, and each `Runtimes` has its own Core, so it never changes
//! under another compile. A [`LoadRequest::no_cache`] compile switches it off instead.

use super::spec::{Runtime, Target};
use super::{Candidate, Completion, CoreOptions, LoadRequest, ModelInfo, OvBackend, OvCompiled};
use crate::model::{ExtraInput, NamedOutput, PortElem, PortSpec};
use crate::profile::{DeviceTuning, PerfHint};
use anyhow::{Context, Result};
use crossbeam_channel::Sender;
use openvino::{
    DeviceType, ElementType, Model, Node, PartialShape, PropertyKey, RwPropertyKey, Shape, Tensor,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Static input shape used when the image input has dynamic dimensions and nothing better is
/// known (what [`dynamic_image_shape`] returns for an unknown model).
#[cfg(test)]
pub(crate) const DEFAULT_IMAGE_SHAPE: [i64; 4] = [
    1,
    3,
    crate::model::DEFAULT_INPUT_SIZE as i64,
    crate::model::DEFAULT_INPUT_SIZE as i64,
];

/// `[1, 3, H, W]` for a model at `path` whose image input has dynamic dimensions: the size from
/// [`crate::model::dynamic_input_size`] (catalog size by file name, Hugging Face
/// `preprocessor_config.json`, RF-DETR default, else 640). The catalog lookup happens here so
/// the model layer stays independent of `crate::resources`.
pub(crate) fn dynamic_image_shape(path: &std::path::Path, outputs: &[PortSpec]) -> [i64; 4] {
    let catalog_hint = path
        .file_name()
        .and_then(|f| f.to_str())
        .and_then(crate::resources::catalog::model_input_size);
    let (w, h) = crate::model::dynamic_input_size(path, outputs, catalog_hint);
    [1, 3, h as i64, w as i64]
}
/// Static shape for RT-DETR's `orig_target_sizes` when dynamic.
pub(crate) const DEFAULT_TARGET_SIZES_SHAPE: [i64; 2] = [1, 2];

/// Which device a model was requested on and ended up on.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceInfo {
    /// Device as configured ("GPU", "GPU.1", "CPU", "auto", "ort:cuda", ...).
    pub requested: String,
    /// Runtime device: "GPU", "GPU.1", "CPU" for OpenVINO.
    pub actual: String,
    /// FULL_DEVICE_NAME, e.g. "Intel(R) UHD Graphics 630 (iGPU)"
    pub full_name: String,
    pub fell_back: bool,
    pub runtime: Runtime,
    /// Canonical spec of the candidate that loaded, e.g. "openvino:gpu", "openvino:cpu".
    pub spec: String,
}

impl DeviceInfo {
    pub(crate) fn is_gpu(&self) -> bool {
        match self.runtime {
            Runtime::OpenVino => self.actual.starts_with("GPU"),
            Runtime::Ort => super::spec::parse(&self.spec).is_ok_and(|s| s.is_gpu_like()),
        }
    }
    /// String reported as `executionProvider` in API responses, e.g.
    /// "OpenVINO GPU (Intel(R) UHD Graphics 630, fallback)".
    pub fn execution_provider(&self) -> String {
        let kind = match self.runtime {
            // OpenVINO keeps the pre-6.1 wording: GPU or CPU only.
            Runtime::OpenVino if self.is_gpu() => "GPU",
            Runtime::OpenVino => "CPU",
            Runtime::Ort => super::spec::parse(&self.spec)
                .ok()
                .and_then(|s| s.device().map(|d| d.target.display_name()))
                .unwrap_or(Target::Cpu.display_name()),
        };
        let runtime = self.runtime.display_name();
        let fb = if self.fell_back { ", fallback" } else { "" };
        if self.full_name.is_empty() {
            format!("{runtime} {kind}{fb}")
        } else {
            format!("{runtime} {kind} ({}{fb})", self.full_name)
        }
    }
}

impl DeviceInfo {
    /// The device as the pages write it: its canonical spec with the index a GPU takes
    /// (`openvino:gpu.0`, `ort:cuda:0`, `openvino:cpu`), the index read from the runtime device
    /// (`GPU.1`, `cuda:1`; 0 when it names none). A spec that does not parse is shown as stored.
    pub fn shown_spec(&self) -> String {
        let Ok(spec) = super::spec::parse(&self.spec) else {
            return self.spec.clone();
        };
        let index = self
            .actual
            .rsplit(['.', ':'])
            .next()
            .filter(|n| *n != self.actual)
            .and_then(|n| n.parse::<u32>().ok())
            .unwrap_or(0);
        spec.with_default_index(index).to_string()
    }

    /// The line the pages write under [`Self::shown_spec`]: the adapter's full name, and
    /// "fallback" when it is not the device the model asked for.
    pub fn shown_name(&self) -> String {
        match (self.full_name.trim(), self.fell_back) {
            ("", false) => String::new(),
            ("", true) => "fallback".to_string(),
            (n, false) => n.to_string(),
            (n, true) => format!("{n}, fallback"),
        }
    }
}

/// An OpenVINO device name as the pages write it (`GPU.0` -> `openvino:gpu.0`, `GPU` ->
/// `openvino:gpu.0`, `CPU` -> `openvino:cpu`); a name the spec parser does not know is lowercased
/// under `openvino:`.
pub fn openvino_name_spec(name: &str) -> String {
    match super::spec::parse(name.trim()) {
        Ok(s) if s.device().is_some_and(|d| d.runtime == Runtime::OpenVino) => {
            s.with_default_index(0).to_string()
        }
        _ => format!("openvino:{}", name.trim().to_ascii_lowercase()),
    }
}

fn has_device(available: &[String], prefix: &str) -> bool {
    available.iter().any(|d| d.starts_with(prefix))
}

/// `Core::set_property`, except on Apple arm64 where openvino-sys calls the variadic C function
/// with the wrong ABI (see `libs::core_set_property_variadic`).
fn core_set_property(
    core: &mut openvino::Core,
    device: &DeviceType,
    key: &RwPropertyKey,
    value: &str,
) -> Result<()> {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    {
        super::libs::core_set_property_variadic(core, device.as_ref(), key.as_ref(), value)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "aarch64")))]
    {
        core.set_property(device, key, value)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }
}

fn set_prop(core: &mut openvino::Core, device: &DeviceType, key: RwPropertyKey, value: &str) {
    match core_set_property(core, device, &key, value) {
        Ok(()) => tracing::info!("OpenVINO {device}: {}={value}", key.as_ref()),
        Err(e) => tracing::warn!(
            "OpenVINO {device}: failed to set {}={value}: {e}",
            key.as_ref()
        ),
    }
}

pub(crate) fn apply_core_properties(
    core: &mut openvino::Core,
    opts: &CoreOptions,
    available: &[String],
) -> Result<()> {
    tracing::info!("OpenVINO available devices: {available:?}");
    // S1d: an elevated run reads no compiled blob (`load_guard::no_cache`), not even by default.
    let cache_dir = opts
        .cache_dir
        .as_ref()
        .filter(|_| !super::load_guard::checks_folders());
    let cache = match cache_dir {
        Some(dir) => {
            std::fs::create_dir_all(dir)
                .with_context(|| format!("creating OpenVINO cache dir {}", dir.display()))?;
            Some(
                dir.to_str()
                    .with_context(|| format!("cache dir {} is not valid UTF-8", dir.display()))?
                    .to_string(),
            )
        }
        None => None,
    };
    let mut devices = Vec::new();
    if has_device(available, "CPU") {
        devices.push(DeviceType::CPU);
    }
    if has_device(available, "GPU") {
        devices.push(DeviceType::GPU);
    }
    if let Some(dir) = cache_dir {
        prune_legacy_blobs(dir);
    }
    for dev in &devices {
        // CACHE_DIR is set per compile to a per-precision folder (`compile_on`, `ov_cache_dir`);
        // the root is only the startup default until the first compile replaces it.
        if let Some(c) = &cache {
            set_prop(core, dev, RwPropertyKey::CacheDir, c);
        }
        set_prop(core, dev, RwPropertyKey::HintPerformanceMode, "LATENCY");
        if *dev == DeviceType::CPU {
            set_prop(
                core,
                dev,
                RwPropertyKey::InferenceNumThreads,
                &super::cpu_threads::effective(opts.intra_threads).to_string(),
            );
        }
    }
    Ok(())
}

/// The `ov_core_t` behind an `openvino::Core`.
fn raw_core(core: &openvino::Core) -> *mut openvino_sys::ov_core_t {
    // `openvino::Core` (0.11) is a struct whose only field is this pointer and has no public
    // getter for it (`libs::core_set_property_variadic` reads it the same way). Cargo.toml pins
    // `openvino` exactly (`=0.11.0`), so the layout cannot change under a `cargo update`; the
    // asserts catch a deliberate bump (BE-11).
    const _: () = assert!(
        std::mem::size_of::<openvino::Core>()
            == std::mem::size_of::<*mut openvino_sys::ov_core_t>()
            && std::mem::align_of::<openvino::Core>()
                == std::mem::align_of::<*mut openvino_sys::ov_core_t>()
    );
    // SAFETY: same size and alignment (asserted above) and the single field is the pointer;
    // reading it does not transfer ownership (`core` still frees it).
    unsafe { std::mem::transmute_copy(core) }
}

/// The `ov_compiled_model_t` behind an `openvino::CompiledModel`.
fn raw_compiled(compiled: &openvino::CompiledModel) -> *mut openvino_sys::ov_compiled_model_t {
    // As `raw_core`: a single-pointer struct in the exact `=0.11.0` pin.
    const _: () = assert!(
        std::mem::size_of::<openvino::CompiledModel>()
            == std::mem::size_of::<*mut openvino_sys::ov_compiled_model_t>()
            && std::mem::align_of::<openvino::CompiledModel>()
                == std::mem::align_of::<*mut openvino_sys::ov_compiled_model_t>()
    );
    // SAFETY: same size and alignment (asserted above) and the single field is the pointer;
    // reading it does not transfer ownership (`compiled` still frees it).
    unsafe { std::mem::transmute_copy(compiled) }
}

/// A NUL-terminated C string copied into a `String`, invalid UTF-8 replaced (the crate's
/// `Core::get_property` panics on it).
///
/// # Safety
/// `p` must be null or point at a NUL-terminated string alive for the call.
unsafe fn copy_c_string(p: *const std::ffi::c_char) -> Option<String> {
    if p.is_null() {
        return None;
    }
    // SAFETY: non-null and NUL-terminated per the caller's contract.
    Some(
        unsafe { std::ffi::CStr::from_ptr(p) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Copies the string a `*_get_property` call wrote and frees it with `ov_free` (null: nothing
/// to free). `status` is the call's result.
///
/// # Safety
/// `value` must be null or a string OpenVINO allocated for the caller, not freed elsewhere.
unsafe fn take_property(
    status: openvino_sys::ov_status_e,
    value: *mut std::ffi::c_char,
    what: impl FnOnce() -> String,
) -> Result<String> {
    // Read before anything else calls into OpenVINO.
    let failed = (status != openvino_sys::ov_status_e::OK).then(last_error);
    // SAFETY: per this function's contract.
    let copied = unsafe { copy_c_string(value) };
    if !value.is_null() {
        // SAFETY: allocated by OpenVINO for the caller (`str_to_char_array`); freed once, here.
        unsafe { openvino_sys::ov_free(value) };
    }
    if let Some(msg) = failed {
        anyhow::bail!("reading {}: status {status:?}: {msg}", what());
    }
    copied.with_context(|| format!("reading {}: OpenVINO returned no value", what()))
}

/// `Core::get_property` without its leak: `openvino` 0.11 copies the value and never frees the
/// C string OpenVINO allocated for it (a few hundred bytes per compile, for the life of the
/// process, RA-085). Calls `ov_core_get_property` and frees the value with `ov_free`.
pub(crate) fn core_property(
    core: &openvino::Core,
    device: &str,
    key: &PropertyKey,
) -> Result<String> {
    let c_device = std::ffi::CString::new(device)
        .with_context(|| format!("device name {device:?} contains a NUL byte"))?;
    let c_key = std::ffi::CString::new(key.as_ref())
        .with_context(|| format!("property key {:?} contains a NUL byte", key.as_ref()))?;
    let mut value: *mut std::ffi::c_char = std::ptr::null_mut();
    // SAFETY: `raw_core` is the live core (borrowed for the call); the C strings are
    // NUL-terminated and outlive the call; on success OpenVINO writes a string allocated for
    // the caller, which `take_property` copies and frees once.
    unsafe {
        let status = openvino_sys::ov_core_get_property(
            raw_core(core),
            c_device.as_ptr(),
            c_key.as_ptr(),
            &mut value,
        );
        take_property(status, value, || {
            format!("OpenVINO {device} property {}", key.as_ref())
        })
    }
}

/// `CompiledModel::get_property` without its leak (its `Cow` borrows the C string, which is
/// never freed; RA-085). Calls `ov_compiled_model_get_property` and frees the value.
pub(crate) fn compiled_property(
    compiled: &openvino::CompiledModel,
    key: &PropertyKey,
) -> Result<String> {
    let c_key = std::ffi::CString::new(key.as_ref())
        .with_context(|| format!("property key {:?} contains a NUL byte", key.as_ref()))?;
    let mut value: *mut std::ffi::c_char = std::ptr::null_mut();
    // SAFETY: as in `core_property`, on the live compiled model borrowed for the call.
    unsafe {
        let status = openvino_sys::ov_compiled_model_get_property(
            raw_compiled(compiled),
            c_key.as_ptr(),
            &mut value,
        );
        take_property(status, value, || {
            format!("compiled model property {}", key.as_ref())
        })
    }
}

pub(crate) fn full_device_name(core: &openvino::Core, device: &str) -> String {
    core_property(core, device, &PropertyKey::DeviceFullName)
        .map(|s| s.trim().to_string())
        .ok()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| device.to_string())
}

fn port_elem(e: ElementType) -> PortElem {
    match e {
        ElementType::F32 => PortElem::F32,
        ElementType::F16 => PortElem::F16,
        ElementType::I64 => PortElem::I64,
        ElementType::I32 => PortElem::I32,
        ElementType::U8 => PortElem::U8,
        _ => PortElem::Other,
    }
}

/// Dimensions of a partial shape with -1 for dynamic dims; empty for a dynamic rank.
fn partial_dims(ps: &PartialShape) -> Vec<i64> {
    let rank = ps.get_rank();
    if rank.get_min() != rank.get_max() || rank.get_max() < 0 {
        return Vec::new();
    }
    ps.get_dimensions()
        .iter()
        .map(|d| if d.is_dynamic() { -1 } else { d.get_min() })
        .collect()
}

/// A model port (`ov_output_const_port_t`) that is freed when dropped.
///
/// `openvino::Node` (0.11) has no `Drop`: the port it wraps is never freed. A port holds a
/// reference to its node, and an output (`Result`) node holds its producers, so every leaked
/// port kept the whole graph of the read `Model` alive, weights included: about 39 MB per
/// reload of a 29 MB ONNX model, for as long as the process ran.
struct Port(Node);

impl Port {
    fn raw(&self) -> *mut openvino_sys::ov_output_const_port_t {
        // `openvino::Node` (0.11) is a struct whose only field is this pointer; its accessor
        // (`as_ptr`) is `pub(crate)`. Cargo.toml pins `openvino` exactly (`=0.11.0`), so the
        // layout cannot change under a `cargo update`; the asserts catch a deliberate bump (BE-11).
        const _: () = assert!(
            std::mem::size_of::<Node>()
                == std::mem::size_of::<*mut openvino_sys::ov_output_const_port_t>()
                && std::mem::align_of::<Node>()
                    == std::mem::align_of::<*mut openvino_sys::ov_output_const_port_t>()
        );
        // SAFETY: same size and alignment (asserted above) and the single field is the pointer; reading it
        // does not transfer ownership (`Port` frees it once, on drop).
        unsafe { std::mem::transmute_copy(&self.0) }
    }

    /// The port's tensor name (`Node::get_name` leaks the C string; this frees it).
    fn name(&self) -> Option<String> {
        let mut c_name: *mut std::ffi::c_char = std::ptr::null_mut();
        // SAFETY: `self.raw()` is a live port; on success OpenVINO writes a NUL-terminated
        // string allocated for the caller, freed with `ov_free` after copying it.
        unsafe {
            let status = openvino_sys::ov_port_get_any_name(self.raw(), &mut c_name);
            if c_name.is_null() {
                return None;
            }
            let name = (status == openvino_sys::ov_status_e::OK).then(|| {
                std::ffi::CStr::from_ptr(c_name)
                    .to_string_lossy()
                    .into_owned()
            });
            openvino_sys::ov_free(c_name);
            name
        }
    }
}

impl Drop for Port {
    fn drop(&mut self) {
        let ptr = self.raw();
        if !ptr.is_null() {
            // SAFETY: the port was returned by `ov_model_const_*_by_index` and is freed only
            // here (`Node` itself never frees it).
            unsafe { openvino_sys::ov_output_const_port_free(ptr) }
        }
    }
}

fn port_spec(port: &Port, idx: usize, kind: &str) -> Result<PortSpec> {
    // Ports without tensor names get a synthesized one (IO is index-based).
    let name = port.name().unwrap_or_else(|| format!("{kind}{idx}"));
    let ps = port
        .0
        .get_partial_shape()
        .with_context(|| format!("reading shape of {kind} port {idx} ({name})"))?;
    let elem = port
        .0
        .get_element_type()
        .with_context(|| format!("reading element type of {kind} port {idx} ({name})"))?;
    Ok(PortSpec {
        name,
        shape: partial_dims(&ps),
        elem: port_elem(elem),
    })
}

fn introspect(model: &Model) -> Result<(Vec<PortSpec>, Vec<PortSpec>)> {
    let n_in = model.get_inputs_len().context("counting model inputs")?;
    let n_out = model.get_outputs_len().context("counting model outputs")?;
    let mut inputs = Vec::with_capacity(n_in);
    for i in 0..n_in {
        let port = Port(
            model
                .get_input_by_index(i)
                .with_context(|| format!("getting input port {i}"))?,
        );
        inputs.push(port_spec(&port, i, "input")?);
    }
    let mut outputs = Vec::with_capacity(n_out);
    for i in 0..n_out {
        let port = Port(
            model
                .get_output_by_index(i)
                .with_context(|| format!("getting output port {i}"))?,
        );
        outputs.push(port_spec(&port, i, "output")?);
    }
    Ok((inputs, outputs))
}

/// Index of the image input: named `images`/`input`, else the first 4-D input.
pub(crate) fn find_image_input(inputs: &[PortSpec]) -> Option<usize> {
    inputs
        .iter()
        .position(|p| p.name == "images")
        .or_else(|| inputs.iter().position(|p| p.name == "input"))
        .or_else(|| inputs.iter().position(|p| p.shape.len() == 4))
}

/// The `(w, h)` of the image input `port` (`[N, C, H, W]`, every dim static and positive),
/// checked against [`crate::model::preprocess::check_input_size`]. Both backends call it at
/// load, so every [`ModelInfo::input_size`] is one the preprocessor accepts and a model whose
/// file asks for a huge input fails to load with this error before a warm-up frame, a pooled
/// tensor or an inference buffer is allocated for it (QA-026, PL-04).
pub(crate) fn image_input_size(path: &std::path::Path, port: &PortSpec) -> Result<(u32, u32)> {
    let [_, _, h, w] = port.shape.as_slice() else {
        anyhow::bail!(
            "model {}: image input '{}' has shape {:?}, not 4-D NCHW; export the model with \
             an [N, 3, H, W] image input",
            path.display(),
            port.name,
            port.shape
        );
    };
    if port.shape.iter().any(|&d| d <= 0) {
        anyhow::bail!(
            "model {}: image input '{}' has non-static shape {:?} (a dynamic or zero \
             dimension that could not be pinned); export the model with a static input size \
             such as [1, 3, 640, 640]",
            path.display(),
            port.name,
            port.shape
        );
    }
    let (Ok(w), Ok(h)) = (u32::try_from(*w), u32::try_from(*h)) else {
        anyhow::bail!(
            "model {}: image input '{}' size {w}x{h} is out of range; export the model at a \
             smaller input size such as 640x640",
            path.display(),
            port.name
        );
    };
    crate::model::preprocess::check_input_size(w, h).map_err(|e| {
        anyhow::anyhow!(
            "model {}: image input '{}': {e}; the model cannot be served: export it at a \
             smaller input size such as 640x640",
            path.display(),
            port.name
        )
    })?;
    Ok((w, h))
}

fn read_model(core: &mut openvino::Core, path: &std::path::Path) -> Result<Model> {
    let p = path
        .to_str()
        .with_context(|| format!("model path {} is not valid UTF-8", path.display()))?;
    match core.read_model_from_file(p, "") {
        Ok(m) => Ok(m),
        Err(e) => {
            let is_xml = path
                .extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("xml"));
            let bin = path.with_extension("bin");
            if is_xml && bin.is_file() {
                tracing::warn!(
                    "reading {} with implicit weights failed ({e}); retrying with {}",
                    path.display(),
                    bin.display()
                );
                let b = bin.to_str().with_context(|| {
                    format!("weights path {} is not valid UTF-8", bin.display())
                })?;
                core.read_model_from_file(p, b)
                    .with_context(|| format!("reading model {} (weights {b})", path.display()))
            } else {
                Err(anyhow::Error::new(e).context(format!("reading model {}", path.display())))
            }
        }
    }
}

/// Index of the extra (non-image) input `name`. IR converted from ONNX can keep the ONNX name
/// only as a tensor alias (e.g. RT-DETR's `orig_target_sizes` shows up as
/// `/postprocessor/Expand_output_0`), so fall back to the sole other input when it is 2-D.
pub(crate) fn extra_input_index(
    inputs: &[PortSpec],
    image_idx: usize,
    name: &str,
) -> Option<usize> {
    if let Some(i) = inputs.iter().position(|p| p.name == name) {
        return Some(i);
    }
    let mut others = inputs.iter().enumerate().filter(|&(i, _)| i != image_idx);
    match (others.next(), others.next()) {
        (Some((i, p)), None) if p.shape.is_empty() || p.shape.len() == 2 => Some(i),
        _ => None,
    }
}

/// Reshape dynamic image / `orig_target_sizes` inputs to static shapes. Returns true if reshaped.
fn make_static(
    model: &mut Model,
    inputs: &[PortSpec],
    image_idx: usize,
    image_default: &[i64; 4],
    path: &std::path::Path,
) -> Result<bool> {
    let mut targets: Vec<(usize, Vec<i64>)> = Vec::new();
    let img = inputs
        .get(image_idx)
        .with_context(|| format!("model {}: image input index out of range", path.display()))?;
    if img.shape.len() != 4 && !img.shape.is_empty() {
        anyhow::bail!(
            "model {}: image input '{}' has rank {} (expected 4-D NCHW, shape {:?})",
            path.display(),
            img.name,
            img.shape.len(),
            img.shape
        );
    }
    if img.shape.is_empty() || img.shape.iter().any(|&d| d < 0) {
        let dims: Vec<i64> = image_default
            .iter()
            .enumerate()
            .map(|(i, &default)| match img.shape.get(i) {
                Some(&d) if d >= 0 => d,
                _ => default,
            })
            .collect();
        targets.push((image_idx, dims));
    }
    if let Some(i) = extra_input_index(inputs, image_idx, "orig_target_sizes")
        && let Some(p) = inputs.get(i)
        && (p.shape.is_empty() || p.shape.iter().any(|&d| d < 0))
    {
        targets.push((i, DEFAULT_TARGET_SIZES_SHAPE.to_vec()));
    }
    if targets.is_empty() {
        return Ok(false);
    }
    let shapes: Vec<(usize, PartialShape)> = targets
        .iter()
        .map(|(i, d)| {
            PartialShape::new_static(d.len() as i64, d)
                .map(|ps| (*i, ps))
                .with_context(|| format!("creating static shape {d:?}"))
        })
        .collect::<Result<_>>()?;
    let refs: Vec<(usize, &PartialShape)> = shapes.iter().map(|(i, s)| (*i, s)).collect();
    let named = || {
        targets
            .iter()
            .map(|(i, d)| (inputs.get(*i).map_or("?", |p| p.name.as_str()), d))
            .collect::<Vec<_>>()
    };
    model.reshape_by_port_indexes(&refs).with_context(|| {
        format!(
            "model {}: reshaping dynamic inputs to {:?}",
            path.display(),
            named()
        )
    })?;
    tracing::info!(
        "model {}: reshaped dynamic inputs {:?}",
        path.display(),
        named()
    );
    Ok(true)
}

/// The CPU plugin's own `INFERENCE_PRECISION_HINT` (f16 on ARM, f32 / bf16 on x86), read before
/// the first change so later models get it back.
static CPU_DEFAULT_PRECISION: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// CPU: f32 for models that need it ([`crate::resources::catalog::F32_MODELS`]); otherwise the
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
fn prune_legacy_blobs(root: &std::path::Path) {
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
    let gpus: Vec<super::select::OvDevice> = available
        .iter()
        .filter(|d| d.starts_with("GPU."))
        .map(|d| super::select::OvDevice {
            name: d.clone(),
            full_name: full_device_name(core, d),
            device_type: None,
        })
        .collect();
    super::select::bare_gpu_device(&gpus)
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
    // Models whose activations overflow f16 (DEIMv2 L/X, RF-DETR L) default to f32.
    let needs_f32 = path
        .file_name()
        .and_then(|f| f.to_str())
        .is_some_and(crate::resources::catalog::needs_f32);
    let precision = req
        .gpu_precision
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(if needs_f32 { "f32" } else { "f16" })
        .to_ascii_lowercase();
    let compiled = compile_on(
        core,
        cache_root,
        &model,
        &primary,
        &precision,
        needs_f32,
        tuning.hint,
        path,
        super::load_guard::no_cache(req.no_cache),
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

/// Context of one slot's completion callback: boxed in the slot, so its address is stable for
/// the lifetime of the slot's `InferRequest`.
pub(crate) struct CallbackCtx {
    slot: usize,
    /// Sequence number of the inference in flight (set by `submit` before `infer_async`).
    seq: AtomicU64,
    tx: Sender<Completion>,
}

/// `ov_callback_t` of a slot. Holds a raw pointer to the slot's own [`CallbackCtx`] only.
pub(crate) struct CallbackBox {
    _cb: Box<openvino_sys::ov_callback_t>,
}

// SAFETY: the only pointer inside is `args`, which points at the slot's boxed `CallbackCtx`
// (an `AtomicU64` and a crossbeam `Sender`, both `Send + Sync`); it moves with the slot.
unsafe impl Send for CallbackBox {}

/// Called by OpenVINO on its own thread when an asynchronous inference finished (also after a
/// failure or cancel). Never panics: it only reads the context and sends on an unbounded
/// channel.
unsafe extern "C" fn on_infer_done(args: *mut std::ffi::c_void) {
    if args.is_null() {
        return;
    }
    // SAFETY: `args` is the `CallbackCtx` boxed in the same slot as the request; the slot drops
    // its request (which waits for running inferences) before the context.
    let ctx = unsafe { &*(args as *const CallbackCtx) };
    let _ = ctx.tx.send(Completion {
        slot: ctx.slot,
        seq: ctx.seq.load(Ordering::Acquire),
        at: Instant::now(),
    });
}

/// The `ov_infer_request_t` behind an `openvino::InferRequest`.
fn raw_request(r: &openvino::InferRequest) -> *mut openvino_sys::ov_infer_request_t {
    // `openvino::InferRequest` (0.11) is a struct whose only field is this pointer and has no
    // public getter for it. Cargo.toml pins `openvino` exactly (`=0.11.0`), so the layout cannot
    // change under a `cargo update`; the asserts catch a deliberate bump (BE-11).
    const _: () = assert!(
        std::mem::size_of::<openvino::InferRequest>()
            == std::mem::size_of::<*mut openvino_sys::ov_infer_request_t>()
            && std::mem::align_of::<openvino::InferRequest>()
                == std::mem::align_of::<*mut openvino_sys::ov_infer_request_t>()
    );
    // SAFETY: same size and alignment (asserted above) and the single field is the pointer; reading it does
    // not transfer ownership (`r` still frees it).
    unsafe { std::mem::transmute_copy(r) }
}

/// The last OpenVINO C API error message (empty when none).
fn last_error() -> String {
    // SAFETY: returns a pointer to a thread-local NUL-terminated string or null.
    unsafe {
        let p = openvino_sys::ov_get_last_err_msg();
        if p.is_null() {
            String::new()
        } else {
            std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    }
}

/// Block until the request's current inference finished (`ov_infer_request_wait`). The crate
/// only exposes `wait_for`, whose C wrapper reports success when the timeout expires, so it
/// cannot tell "done" from "still running".
fn wait_done(request: &mut openvino::InferRequest) -> Result<()> {
    // SAFETY: the pointer is a live request owned by `request` (borrowed mutably for the call).
    let status = unsafe { openvino_sys::ov_infer_request_wait(raw_request(request)) };
    if status == openvino_sys::ov_status_e::OK {
        Ok(())
    } else {
        let msg = last_error();
        anyhow::bail!("{status:?}: {msg}")
    }
}

/// Register `ctx` as the completion callback of `request`.
fn set_callback(request: &mut openvino::InferRequest, ctx: &CallbackCtx) -> Result<CallbackBox> {
    let cb = Box::new(openvino_sys::ov_callback_t {
        callback_func: Some(on_infer_done),
        args: ctx as *const CallbackCtx as *mut std::ffi::c_void,
    });
    // SAFETY: the C API keeps the `ov_callback_t` pointer (boxed and kept in the slot next to
    // the request, dropped after it) and calls `on_infer_done(args)` on completion.
    let status = unsafe {
        openvino_sys::ov_infer_request_set_callback(raw_request(request), &*cb as *const _)
    };
    if status != openvino_sys::ov_status_e::OK {
        anyhow::bail!(
            "setting the completion callback: {status:?}: {}",
            last_error()
        );
    }
    Ok(CallbackBox { _cb: cb })
}

/// One `InferRequest` of a compiled model with its input tensor and output buffers.
/// Field order matters: the request is dropped before its callback.
pub(crate) struct OvSlot {
    request: openvino::InferRequest,
    input: Tensor,
    /// Extra inputs of the inference in flight, alive until it completes.
    extras: Vec<Tensor>,
    /// Output buffers, lent out by `collect` and returned by `recycle`.
    outputs: Vec<NamedOutput>,
    busy: bool,
    _callback: CallbackBox,
    ctx: Box<CallbackCtx>,
}

pub(crate) fn create_backend(compiled: OvCompiled) -> Result<OvBackend> {
    let OvCompiled {
        mut compiled,
        info: model,
        tuning,
        streams,
        optimal_requests,
    } = compiled;
    let idx = model.image_index()?;
    let spec = model.inputs.get(idx).with_context(|| {
        format!(
            "model {}: image input index out of range",
            model.path.display()
        )
    })?;
    if spec.elem != PortElem::F32 {
        anyhow::bail!(
            "model {}: image input '{}' has element type {:?}; only f32 is supported",
            model.path.display(),
            spec.name,
            spec.elem
        );
    }
    let shape = Shape::new(&spec.shape).with_context(|| {
        format!(
            "model {}: creating shape {:?} for input '{}'",
            model.path.display(),
            spec.shape,
            spec.name
        )
    })?;
    let n = tuning.effective_inflight(streams, optimal_requests);
    let (done_tx, done_rx) = crossbeam_channel::unbounded();
    let mut slots = Vec::with_capacity(n);
    for slot in 0..n {
        let input = Tensor::new(ElementType::F32, &shape).with_context(|| {
            format!(
                "model {}: allocating f32 input tensor {:?} for '{}'",
                model.path.display(),
                spec.shape,
                spec.name
            )
        })?;
        let mut request = compiled.create_infer_request().with_context(|| {
            format!(
                "model {}: creating infer request {slot} on {}",
                model.path.display(),
                model.device.actual
            )
        })?;
        let ctx = Box::new(CallbackCtx {
            slot,
            seq: AtomicU64::new(0),
            tx: done_tx.clone(),
        });
        let callback = set_callback(&mut request, &ctx).with_context(|| {
            format!(
                "model {}: infer request {slot} on {}",
                model.path.display(),
                model.device.actual
            )
        })?;
        slots.push(OvSlot {
            request,
            input,
            extras: Vec::new(),
            outputs: Vec::new(),
            busy: false,
            _callback: callback,
            ctx,
        });
    }
    tracing::debug!(
        "model {} on {}: {n} infer request(s) (PERFORMANCE_HINT={}, NUM_STREAMS={streams:?}, \
         OPTIMAL_NUMBER_OF_INFER_REQUESTS={optimal_requests:?})",
        model.path.display(),
        model.device.actual,
        tuning.hint.as_str()
    );
    Ok(OvBackend {
        info: model,
        slots,
        done_rx,
        tuning,
        streams,
        _compiled: compiled,
    })
}

fn extra_tensor(model: &ModelInfo, port: &PortSpec, extra: &ExtraInput) -> Result<Tensor> {
    let ctx = || {
        format!(
            "model {}: extra input '{}' shape {:?}",
            model.path.display(),
            extra.name,
            extra.shape
        )
    };
    if let Err(m) = extra.checked_len() {
        let n = m
            .elements
            .map_or_else(|| "too many".to_string(), |n| n.to_string());
        anyhow::bail!("{}: {} values for {n} elements", ctx(), m.values);
    }
    let dims = extra
        .shape
        .iter()
        .map(|&d| i64::try_from(d))
        .collect::<Result<Vec<i64>, _>>()
        .with_context(ctx)?;
    let shape = Shape::new(&dims).with_context(ctx)?;
    // Convert to the port's element type when it differs from the supplied data.
    let target = match port.elem {
        PortElem::I64 => ElementType::I64,
        PortElem::I32 => ElementType::I32,
        PortElem::F32 => ElementType::F32,
        other => anyhow::bail!("{}: unsupported port element type {other:?}", ctx()),
    };
    let mut t = Tensor::new(target, &shape).with_context(ctx)?;
    // `checked_len` proved the data fills the tensor, so the copies cannot panic.
    match target {
        ElementType::I64 => t
            .get_data_mut::<i64>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_i64()),
        ElementType::I32 => t
            .get_data_mut::<i32>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_i32()),
        _ => t
            .get_data_mut::<f32>()
            .with_context(ctx)?
            .copy_from_slice(&extra.data.to_f32()),
    }
    Ok(t)
}

/// IEEE 754 half -> single precision.
fn f16_to_f32(h: u16) -> f32 {
    let sign = (u32::from(h) & 0x8000) << 16;
    let exp = (u32::from(h) >> 10) & 0x1f;
    let mant = u32::from(h) & 0x3ff;
    match exp {
        0 => {
            // Zero or subnormal: mant * 2^-24.
            let v = mant as f32 * (1.0 / 16_777_216.0);
            if sign != 0 { -v } else { v }
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mant << 13)),
        _ => f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13)),
    }
}

/// The number of values of a tensor of `shape`: the product of its dimensions, an error when it
/// does not fit in `usize` (a runtime reporting a garbage shape must not wrap to a small count
/// that then passes the length check).
fn shape_len(shape: &[usize]) -> Result<usize> {
    shape
        .iter()
        .try_fold(1usize, |n, &d| n.checked_mul(d))
        .ok_or_else(|| anyhow::anyhow!("output shape {shape:?} has more values than fit in memory"))
}

/// Copy output `tensor` into `out`, reusing its buffer (no allocation once it has grown to the
/// output's size). f16 outputs are widened to f32.
fn read_output_into(
    model: &ModelInfo,
    tensor: &Tensor,
    spec: &PortSpec,
    out: &mut NamedOutput,
) -> Result<()> {
    let ctx = || {
        format!(
            "model {} on {}: output '{}'",
            model.path.display(),
            model.device.actual,
            spec.name
        )
    };
    out.shape.clear();
    out.shape.extend(
        tensor
            .get_shape()
            .with_context(ctx)?
            .get_dimensions()
            .iter()
            .map(|&d| usize::try_from(d).unwrap_or(0)),
    );
    let elem = tensor.get_element_type().with_context(ctx)?;
    let n = shape_len(&out.shape).with_context(ctx)?;
    match elem {
        ElementType::F32 => out
            .data
            .f32_mut()
            .extend_from_slice(tensor.get_data::<f32>().with_context(ctx)?),
        ElementType::F16 => {
            let src = tensor.get_data::<u16>().with_context(ctx)?;
            out.data
                .f32_mut()
                .extend(src.iter().map(|&h| f16_to_f32(h)));
        }
        ElementType::I64 => out
            .data
            .i64_mut()
            .extend_from_slice(tensor.get_data::<i64>().with_context(ctx)?),
        ElementType::I32 => out
            .data
            .i32_mut()
            .extend_from_slice(tensor.get_data::<i32>().with_context(ctx)?),
        other => anyhow::bail!("{}: unsupported element type {other}", ctx()),
    }
    let len = out.data.len();
    if len != n {
        anyhow::bail!("{}: {len} values but shape {:?}", ctx(), out.shape);
    }
    if out.name != spec.name {
        out.name.clone_from(&spec.name);
    }
    Ok(())
}

/// Read every output of a finished `request` into `outs` (one entry per model output, buffers
/// reused).
pub(crate) fn read_outputs(
    model: &ModelInfo,
    request: &openvino::InferRequest,
    outs: &mut Vec<NamedOutput>,
) -> Result<()> {
    NamedOutput::resize_slots(outs, model.outputs.len());
    for (i, (spec, out)) in model.outputs.iter().zip(outs.iter_mut()).enumerate() {
        let t = request.get_output_tensor_by_index(i).with_context(|| {
            format!(
                "model {} on {}: getting output '{}' (#{i})",
                model.path.display(),
                model.device.actual,
                spec.name
            )
        })?;
        read_output_into(model, &t, spec, out)?;
    }
    Ok(())
}

/// Start an inference on `slot` (`infer_async`); its completion arrives on the backend's
/// completion channel with the returned sequence number. On error the slot stays idle and the
/// caller has nothing to collect (see the comment inside on stray completions).
pub(crate) fn submit(
    model: &ModelInfo,
    slots: &mut [OvSlot],
    slot: usize,
    chw: &[f32],
    extra: &[ExtraInput],
) -> Result<u64> {
    let where_ = || format!("model {} on {}", model.path.display(), model.device.actual);
    let n = slots.len();
    let s = slots
        .get_mut(slot)
        .with_context(|| format!("{}: no infer request {slot} (have {n})", where_()))?;
    if s.busy {
        anyhow::bail!("{}: infer request {slot} is busy", where_());
    }
    let idx = model.image_index()?;
    {
        let dst = s
            .input
            .get_data_mut::<f32>()
            .with_context(|| format!("{}: mapping input '{}'", where_(), model.image_input))?;
        if dst.len() != chw.len() {
            anyhow::bail!(
                "{}: input '{}' expects {} f32 values ({:?}), got {}",
                where_(),
                model.image_input,
                dst.len(),
                model.inputs.get(idx).map(|p| &p.shape),
                chw.len()
            );
        }
        dst.copy_from_slice(chw);
    }
    s.request
        .set_input_tensor_by_index(idx, &s.input)
        .with_context(|| format!("{}: setting input '{}'", where_(), model.image_input))?;

    // Extra tensors stay alive in the slot until the inference completes.
    s.extras.clear();
    for e in extra {
        let i = extra_input_index(&model.inputs, idx, &e.name).with_context(|| {
            format!(
                "{}: extra input '{}' not among model inputs {:?}",
                where_(),
                e.name,
                model.inputs.iter().map(|p| &p.name).collect::<Vec<_>>()
            )
        })?;
        let port = model
            .inputs
            .get(i)
            .with_context(|| format!("{}: input index {i} out of range", where_()))?;
        let t = extra_tensor(model, port, e)?;
        s.request
            .set_input_tensor_by_index(i, &t)
            .with_context(|| format!("{}: setting input '{}'", where_(), e.name))?;
        s.extras.push(t);
    }
    // The sequence number is set before `infer_async` because the callback may run before
    // `infer_async` returns. A start that fails (BE-14) is owned by the backend: the slot stays
    // idle, `wait_done` makes sure nothing still runs on the request, the extras are released
    // and the failed start's `seq` is never returned. A completion the plugin may still send
    // for it carries that unreturned `seq` (or, if it fires late, the next submit's `seq`, for
    // which `collect` still waits on the request itself), so callers that match completions
    // by (slot, seq) of a successful `submit` (as the worker does) can never act on it.
    let seq = s.ctx.seq.fetch_add(1, Ordering::AcqRel) + 1;
    if let Err(e) = s.request.infer_async() {
        let _ = wait_done(&mut s.request);
        s.extras.clear();
        return Err(e).with_context(|| {
            format!(
                "{}: starting inference failed; the GPU/device may have been reset or lost; \
                 retry, and reload the model or restart the service if it persists",
                where_()
            )
        });
    }
    s.busy = true;
    Ok(seq)
}

/// Wait for `slot`'s inference (immediate once its completion arrived) and read its outputs
/// into the slot's buffers, which are lent to the caller (give them back with [`recycle`]).
pub(crate) fn collect(
    model: &ModelInfo,
    slots: &mut [OvSlot],
    slot: usize,
) -> Result<Vec<NamedOutput>> {
    let where_ = || format!("model {} on {}", model.path.display(), model.device.actual);
    let s = slots
        .get_mut(slot)
        .with_context(|| format!("{}: no infer request {slot}", where_()))?;
    if !s.busy {
        anyhow::bail!(
            "{}: infer request {slot} has no inference in flight",
            where_()
        );
    }
    s.busy = false;
    let waited = wait_done(&mut s.request);
    s.extras.clear();
    waited.with_context(|| format!("{}: inference failed", where_()))?;
    let mut outs = std::mem::take(&mut s.outputs);
    read_outputs(model, &s.request, &mut outs)?;
    Ok(outs)
}

/// Give output buffers lent by [`collect`] back to `slot`.
pub(crate) fn recycle(slots: &mut [OvSlot], slot: usize, outs: Vec<NamedOutput>) {
    if let Some(s) = slots.get_mut(slot) {
        s.outputs = outs;
    }
}

/// True while `slot` has an inference in flight.
pub(crate) fn is_busy(slots: &[OvSlot], slot: usize) -> bool {
    slots.get(slot).is_some_and(|s| s.busy)
}

/// Cancel every inference in flight and wait for it, so no request runs past this call.
pub(crate) fn abort(slots: &mut [OvSlot]) {
    for s in slots.iter_mut().filter(|s| s.busy) {
        if let Err(e) = s.request.cancel() {
            tracing::debug!("cancelling an inference: {e}");
        }
        // A cancelled request reports an error from `wait`; it is finished either way.
        let _ = wait_done(&mut s.request);
        s.busy = false;
        s.extras.clear();
    }
}

#[cfg(test)]
mod tests {
    /// S2b: an output shape's value count overflows to an error, never a wrapped small number.
    #[test]
    fn shape_len_refuses_an_overflow() {
        use super::shape_len;
        assert_eq!(shape_len(&[1, 300, 6]).unwrap(), 1800);
        assert_eq!(shape_len(&[]).unwrap(), 1);
        assert_eq!(shape_len(&[4, 0, 9]).unwrap(), 0);
        assert!(shape_len(&[usize::MAX, 2]).is_err());
        assert!(shape_len(&[1 << 33, 1 << 33, 1]).is_err());
        let e = shape_len(&[usize::MAX / 2 + 1, 2]).unwrap_err().to_string();
        assert!(e.contains("shape"), "{e}");
    }

    use super::*;

    fn image_port(shape: &[i64]) -> PortSpec {
        PortSpec {
            name: "images".into(),
            shape: shape.to_vec(),
            elem: PortElem::F32,
        }
    }

    /// QA-026: the load-time check rejects what the preprocessor could not serve, naming the
    /// model, the port and the limit, before anything is allocated for it.
    #[test]
    fn image_input_size_rejects_what_cannot_be_served() {
        let path = std::path::Path::new("models/huge.onnx");
        let size = |shape: &[i64]| image_input_size(path, &image_port(shape));
        assert_eq!(size(&[1, 3, 640, 640]).unwrap(), (640, 640));
        assert_eq!(size(&[1, 3, 384, 640]).unwrap(), (640, 384), "(w, h)");
        assert_eq!(size(&[1, 3, 4096, 4096]).unwrap(), (4096, 4096));
        let err = |shape: &[i64]| format!("{:#}", size(shape).unwrap_err());
        // Over the side limit.
        let e = err(&[1, 3, 16384, 16384]);
        assert!(
            e.contains("16384x16384") && e.contains("8192") && e.contains("huge.onnx"),
            "{e}"
        );
        assert!(e.contains("'images'"), "{e}");
        // Within the side limit, over the tensor bytes limit.
        let e = err(&[1, 3, 8192, 8192]);
        assert!(e.contains("byte"), "{e}");
        // The worker's 60000x60000 warm-up frame of PL-04.
        let e = err(&[1, 3, 60000, 60000]);
        assert!(e.contains("8192"), "{e}");
        // Dynamic, zero and negative dims.
        for shape in [
            [1, 3, -1, 640],
            [1, 3, 640, -1],
            [-1, 3, 640, 640],
            [1, 3, 0, 640],
            [1, 0, 640, 640],
            [1, 3, -7, -7],
        ] {
            let e = err(&shape);
            assert!(e.contains("non-static shape"), "{shape:?}: {e}");
        }
        // Too large for u32.
        let e = err(&[1, 3, 1 << 33, 640]);
        assert!(e.contains("out of range"), "{e}");
        // Not NCHW.
        for shape in [&[][..], &[3, 640, 640][..], &[1, 1, 3, 640, 640][..]] {
            let e = err(shape);
            assert!(e.contains("not 4-D"), "{shape:?}: {e}");
        }
    }

    /// RA-085: a property value is copied without the crate's `unwrap` on non-UTF-8 text.
    #[test]
    fn property_strings_are_copied_lossily() {
        let s = std::ffi::CString::new(b"Intel(R) UHD \xff 630".to_vec()).unwrap();
        // SAFETY: a live NUL-terminated string.
        let copied = unsafe { copy_c_string(s.as_ptr()) }.unwrap();
        assert_eq!(copied, "Intel(R) UHD \u{fffd} 630");
        // SAFETY: null is allowed.
        assert_eq!(unsafe { copy_c_string(std::ptr::null()) }, None);
    }

    #[test]
    fn hint_properties_set_only_the_hint() {
        for h in [PerfHint::Latency, PerfHint::Throughput] {
            assert_eq!(
                hint_properties(h),
                [HintProp {
                    key: "PERFORMANCE_HINT",
                    value: h.as_str(),
                }]
            );
        }
        assert_eq!(hint_properties(PerfHint::Throughput)[0].value, "THROUGHPUT");
        // The key is OpenVINO's own name; nothing touches auto-batching (the AUTO plugin
        // refuses ALLOW_AUTO_BATCHING through the empty device name).
        assert_eq!(
            RwPropertyKey::HintPerformanceMode.as_ref(),
            hint_properties(PerfHint::Latency)[0].key
        );
    }

    #[test]
    fn dynamic_image_shapes() {
        use std::path::Path;
        let out = |c: i64| {
            vec![
                PortSpec {
                    name: "logits".into(),
                    shape: vec![-1, 300, c],
                    elem: PortElem::F32,
                },
                PortSpec {
                    name: "pred_boxes".into(),
                    shape: vec![-1, 300, 4],
                    elem: PortElem::F32,
                },
            ]
        };
        let unknown = Path::new("models/custom.onnx");
        assert_eq!(dynamic_image_shape(unknown, &[]), DEFAULT_IMAGE_SHAPE);
        assert_eq!(dynamic_image_shape(unknown, &out(80)), DEFAULT_IMAGE_SHAPE);
        assert_eq!(dynamic_image_shape(unknown, &out(91)), [1, 3, 560, 560]);
        assert_eq!(
            dynamic_image_shape(Path::new("m/rfdetr-small.onnx"), &out(91)),
            [1, 3, 512, 512]
        );
        // Catalog sizes by file name (case-insensitive), wired through as the hint.
        assert_eq!(
            dynamic_image_shape(Path::new("models/rfdetr-nano.onnx"), &[]),
            [1, 3, 384, 384]
        );
        assert_eq!(
            dynamic_image_shape(Path::new("x/RFDETR-MEDIUM.onnx"), &out(91)),
            [1, 3, 576, 576]
        );
        assert_eq!(
            dynamic_image_shape(Path::new("models/dfine-s.onnx"), &[]),
            DEFAULT_IMAGE_SHAPE
        );
    }

    #[test]
    fn execution_provider_strings() {
        let mut info = DeviceInfo {
            requested: "GPU".into(),
            actual: "GPU".into(),
            full_name: "Intel(R) UHD Graphics 630".into(),
            fell_back: false,
            runtime: Runtime::OpenVino,
            spec: "openvino:gpu".into(),
        };
        assert!(info.is_gpu());
        assert_eq!(
            info.execution_provider(),
            "OpenVINO GPU (Intel(R) UHD Graphics 630)"
        );
        info.actual = "GPU.1".into();
        assert_eq!(
            info.execution_provider(),
            "OpenVINO GPU (Intel(R) UHD Graphics 630)"
        );
        info.actual = "CPU".into();
        info.full_name = "Apple M1".into();
        info.fell_back = true;
        info.spec = "openvino:cpu".into();
        assert!(!info.is_gpu());
        assert_eq!(
            info.execution_provider(),
            "OpenVINO CPU (Apple M1, fallback)"
        );
        info.full_name.clear();
        assert_eq!(info.execution_provider(), "OpenVINO CPU, fallback");
        info.fell_back = false;
        assert_eq!(info.execution_provider(), "OpenVINO CPU");

        let ort = DeviceInfo {
            requested: "ort:cuda".into(),
            actual: "cuda:0".into(),
            full_name: "NVIDIA GeForce RTX 3060".into(),
            fell_back: false,
            runtime: Runtime::Ort,
            spec: "ort:cuda:0".into(),
        };
        assert!(ort.is_gpu());
        assert_eq!(
            ort.execution_provider(),
            "ONNX Runtime CUDA (NVIDIA GeForce RTX 3060)"
        );
    }

    #[test]
    fn the_shown_spec_carries_the_index_a_gpu_takes() {
        let info = |runtime, actual: &str, spec: &str| DeviceInfo {
            requested: String::new(),
            actual: actual.into(),
            full_name: String::new(),
            fell_back: false,
            runtime,
            spec: spec.into(),
        };
        let ov = Runtime::OpenVino;
        // A spec without its index takes the runtime device's, else 0.
        assert_eq!(
            info(ov, "GPU", "openvino:gpu").shown_spec(),
            "openvino:gpu.0"
        );
        assert_eq!(
            info(ov, "GPU.1", "openvino:gpu").shown_spec(),
            "openvino:gpu.1"
        );
        // An indexed spec stays as it is.
        assert_eq!(
            info(ov, "GPU.1", "openvino:gpu.1").shown_spec(),
            "openvino:gpu.1"
        );
        assert_eq!(
            info(ov, "GPU", "openvino:gpu.0").shown_spec(),
            "openvino:gpu.0"
        );
        // Devices that take no index.
        assert_eq!(info(ov, "CPU", "openvino:cpu").shown_spec(), "openvino:cpu");
        assert_eq!(info(ov, "NPU", "openvino:npu").shown_spec(), "openvino:npu");
        let ort = Runtime::Ort;
        assert_eq!(info(ort, "cuda:0", "ort:cuda").shown_spec(), "ort:cuda:0");
        assert_eq!(info(ort, "cuda:1", "ort:cuda").shown_spec(), "ort:cuda:1");
        assert_eq!(info(ort, "cuda:1", "ort:cuda:1").shown_spec(), "ort:cuda:1");
        assert_eq!(info(ort, "CPU", "ort:cpu").shown_spec(), "ort:cpu");
        assert_eq!(info(ort, "CoreML", "ort:coreml").shown_spec(), "ort:coreml");
        // Legacy and unknown specs.
        assert_eq!(info(ov, "GPU.1", "GPU").shown_spec(), "openvino:gpu.1");
        assert_eq!(info(ov, "X", "not a spec").shown_spec(), "not a spec");
        // The line under it.
        let mut i = info(ov, "GPU", "openvino:gpu");
        assert_eq!(i.shown_name(), "");
        i.fell_back = true;
        assert_eq!(i.shown_name(), "fallback");
        i.full_name = "Intel(R) UHD Graphics 630".into();
        assert_eq!(i.shown_name(), "Intel(R) UHD Graphics 630, fallback");
        i.fell_back = false;
        assert_eq!(i.shown_name(), "Intel(R) UHD Graphics 630");
    }

    #[test]
    fn openvino_device_names_are_written_as_specs() {
        assert_eq!(openvino_name_spec("CPU"), "openvino:cpu");
        assert_eq!(openvino_name_spec("GPU"), "openvino:gpu.0");
        assert_eq!(openvino_name_spec("GPU.0"), "openvino:gpu.0");
        assert_eq!(openvino_name_spec("GPU.1"), "openvino:gpu.1");
        assert_eq!(openvino_name_spec("NPU"), "openvino:npu");
        assert_eq!(openvino_name_spec("HETERO"), "openvino:hetero");
    }

    #[test]
    fn extra_input_lookup() {
        use crate::model::{PortElem, PortSpec};
        let port = |name: &str, shape: &[i64]| PortSpec {
            name: name.into(),
            shape: shape.to_vec(),
            elem: PortElem::F32,
        };
        let onnx = [
            port("images", &[1, 3, 640, 640]),
            port("orig_target_sizes", &[1, 2]),
        ];
        assert_eq!(extra_input_index(&onnx, 0, "orig_target_sizes"), Some(1));
        let ir = [
            port("images", &[1, 3, 640, 640]),
            port("/postprocessor/Expand_output_0", &[-1, 2]),
        ];
        assert_eq!(extra_input_index(&ir, 0, "orig_target_sizes"), Some(1));
        assert_eq!(extra_input_index(&ir[..1], 0, "orig_target_sizes"), None);
        let ambiguous = [
            port("a", &[1, 2]),
            port("images", &[1, 3, 640, 640]),
            port("b", &[1, 2]),
        ];
        assert_eq!(extra_input_index(&ambiguous, 1, "orig_target_sizes"), None);
        let not_2d = [
            port("images", &[1, 3, 640, 640]),
            port("mask", &[1, 1, 640, 640]),
        ];
        assert_eq!(extra_input_index(&not_2d, 0, "orig_target_sizes"), None);
    }

    #[test]
    fn half_conversion() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x3555), 0.333_251_95);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 5.960_464_5e-8);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn image_input_detection() {
        let p = |n: &str, s: &[i64]| PortSpec {
            name: n.into(),
            shape: s.to_vec(),
            elem: PortElem::F32,
        };
        assert_eq!(
            find_image_input(&[p("x", &[1, 2]), p("images", &[1, 3, 640, 640])]),
            Some(1)
        );
        assert_eq!(
            find_image_input(&[p("a", &[1, 2]), p("b", &[-1, 3, -1, -1])]),
            Some(1)
        );
        assert_eq!(find_image_input(&[p("a", &[1, 2])]), None);
    }

    #[test]
    fn cache_dir_is_partitioned_by_device_class_and_precision() {
        let root = std::path::Path::new("cache");
        let cpu32 = ov_cache_dir(root, "CPU", "f32");
        let cpu16 = ov_cache_dir(root, "CPU", "f16");
        assert_eq!(cpu32, root.join("openvino-cpu-f32"));
        assert_eq!(cpu16, root.join("openvino-cpu-f16"));
        assert_ne!(cpu32, cpu16);
        // GPU.N share their plugin's CACHE_DIR; OpenVINO's GPU hash keys the card itself.
        assert_eq!(
            ov_cache_dir(root, "GPU.1", "f16"),
            root.join("openvino-gpu-f16")
        );
        assert_eq!(
            ov_cache_dir(root, "gpu", " F32 "),
            root.join("openvino-gpu-f32")
        );
        assert_ne!(
            ov_cache_dir(root, "GPU", "f16"),
            ov_cache_dir(root, "GPU", "f32")
        );
        assert_ne!(
            ov_cache_dir(root, "CPU", "f32"),
            ov_cache_dir(root, "GPU", "f32")
        );
        // Nothing in a precision string can leave the cache root.
        assert_eq!(
            ov_cache_dir(root, "CPU", "../x"),
            root.join("openvino-cpu-___x")
        );
        assert_eq!(
            ov_cache_dir(root, "CPU", ""),
            root.join("openvino-cpu-default")
        );
    }

    #[test]
    fn legacy_blobs_are_pruned_and_nothing_else() {
        assert!(is_legacy_blob("4574847747418676496.blob"));
        assert!(!is_legacy_blob(".blob") && !is_legacy_blob("model.blob"));
        assert!(!is_legacy_blob("123.onnx") && !is_legacy_blob("123.blob.tmp"));
        let root = crate::test_dirs::TempDir::new("ovcache");
        std::fs::create_dir_all(root.join("openvino-cpu-f32")).unwrap();
        std::fs::create_dir_all(root.join("coreml")).unwrap();
        for f in [
            "123.blob",
            "openvino-cpu-f32/456.blob",
            "coreml/m.onnx",
            "notes.blob",
        ] {
            std::fs::write(root.join(f), b"x").unwrap();
        }
        prune_legacy_blobs(&root);
        assert!(!root.join("123.blob").exists());
        for f in ["openvino-cpu-f32/456.blob", "coreml/m.onnx", "notes.blob"] {
            assert!(root.join(f).exists(), "{f} removed");
        }
    }

    /// A real compile writes its blob into the model's own subfolder with `model.txt`; the next
    /// compile of the same file hits it; a changed file gets a new subfolder (the old one, which
    /// this process compiled into, is kept by the sweep and reported superseded); a `no_cache`
    /// compile writes nothing. Needs `openvino/` and `models/IPcam-general.onnx` under
    /// [`crate::test_dirs::fixture_root`]: `cargo test --lib -- --ignored backend::device::tests::real_compile`.
    #[test]
    #[ignore = "needs openvino/ and models/IPcam-general.onnx at the repo root"]
    fn real_compile_caches_per_model() {
        use crate::storage::caches;
        let root = crate::test_dirs::fixture_root();
        let ov = root.join("openvino");
        let src = root.join("models").join("IPcam-general.onnx");
        assert!(ov.is_dir() && src.is_file(), "fixtures missing");
        let dir = crate::test_dirs::TempDir::new("ov-sub");
        let model = dir.join("cam.onnx");
        std::fs::copy(&src, &model).unwrap();
        let cache = dir.join("cache");
        let mut rt = super::super::Runtimes::new(&CoreOptions {
            cache_dir: Some(cache.clone()),
            intra_threads: 0,
            openvino_dir: Some(ov),
        });
        rt.require_any().unwrap();
        let cpu = super::super::spec::parse("openvino:cpu").unwrap();
        let req = |no_cache| LoadRequest {
            path: model.clone(),
            requested: "openvino:cpu".into(),
            gpu_precision: None,
            no_cache,
        };
        // (subfolder, blob count) under every `openvino-*` folder, and flat blobs (none).
        let layout = || {
            let mut subs = Vec::new();
            let mut flat = 0;
            for f in caches::cache_dirs(&cache) {
                for e in std::fs::read_dir(&f).unwrap().flatten() {
                    let p = e.path();
                    if p.is_dir() {
                        let blobs = std::fs::read_dir(&p)
                            .unwrap()
                            .flatten()
                            .filter(|b| b.file_name().to_string_lossy().ends_with(".blob"))
                            .count();
                        subs.push((p, blobs));
                    } else if p.extension().is_some_and(|x| x == "blob") {
                        flat += 1;
                    }
                }
            }
            subs.sort();
            (subs, flat)
        };
        let ms = |rt: &mut super::super::Runtimes, no_cache| {
            rt.load(&cpu, &req(no_cache)).unwrap().info().compile_ms
        };
        let cold = ms(&mut rt, false);
        let (subs, flat) = layout();
        println!("cold compile {cold} ms: {subs:?}");
        assert_eq!(flat, 0);
        let [(sub, 1)] = subs.as_slice() else {
            panic!("{subs:?}")
        };
        let (canonical, key) = caches::model_identity(&model).unwrap();
        assert_eq!(
            sub.file_name().unwrap().to_string_lossy(),
            format!("cam-{key}")
        );
        assert_eq!(
            std::fs::read_to_string(sub.join(caches::MODEL_FILE))
                .unwrap()
                .trim(),
            canonical.to_str().unwrap()
        );
        let warm = ms(&mut rt, false);
        println!("warm compile {warm} ms");
        assert_eq!(layout().0, subs, "a hit adds nothing");
        // A no_cache compile writes nothing.
        let thrown = ms(&mut rt, true);
        println!("no_cache compile {thrown} ms");
        assert_eq!(layout().0, subs);
        // Retrained at the same path (a new modification time): a new subfolder.
        let f = std::fs::File::options().write(true).open(&model).unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(5))
            .unwrap();
        drop(f);
        let _ = ms(&mut rt, false);
        let (after, _) = layout();
        assert_eq!(after.len(), 2, "{after:?}");
        let mut out = Vec::new();
        caches::sweep_compiled(&cache, &[], std::time::SystemTime::now(), &mut out);
        assert!(
            out.is_empty(),
            "this process's subfolders are kept: {out:?}"
        );
        let folder = sub.parent().unwrap();
        let entries = caches::compiled_entries(folder);
        assert!(
            entries.iter().any(|u| &u.path == sub && u.superseded),
            "{entries:?}"
        );
        assert!(
            entries
                .iter()
                .any(|u| &u.path != sub && !u.superseded && u.bytes > 0)
        );
        drop(rt);
    }
}
