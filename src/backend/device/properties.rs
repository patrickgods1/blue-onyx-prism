//! Properties of the OpenVINO Core and of a compiled model: setting them on a device's plugin
//! ([`core_set_property`]; [`apply_core_properties`] for those set once at startup) and reading
//! them without the crate's leak ([`core_property`], [`compiled_property`]). Also the last error
//! message of the C API ([`last_error`]).

use super::super::CoreOptions;
use super::compile::prune_legacy_blobs;
use anyhow::{Context, Result};
use openvino::{DeviceType, PropertyKey, RwPropertyKey};

fn has_device(available: &[String], prefix: &str) -> bool {
    available.iter().any(|d| d.starts_with(prefix))
}

/// `Core::set_property`, except on Apple arm64 where openvino-sys calls the variadic C function
/// with the wrong ABI (see `libs::core_set_property_variadic`).
pub(super) fn core_set_property(
    core: &mut openvino::Core,
    device: &DeviceType,
    key: &RwPropertyKey,
    value: &str,
) -> Result<()> {
    #[cfg(all(target_vendor = "apple", target_arch = "aarch64"))]
    {
        super::super::libs::core_set_property_variadic(core, device.as_ref(), key.as_ref(), value)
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
        .filter(|_| !super::super::load_guard::checks_folders());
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
                &super::super::cpu_threads::effective(opts.intra_threads).to_string(),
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

/// The last OpenVINO C API error message (empty when none).
pub(super) fn last_error() -> String {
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

#[cfg(test)]
mod tests;
