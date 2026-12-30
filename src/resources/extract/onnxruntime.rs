//! ONNX Runtime and DirectML packages ([`Layout::OrtRelease`], [`Layout::NugetOrt`],
//! [`Layout::NugetDirectMl`]): the per-flavor shared-library whitelist (written flat), the
//! license notices under `licenses/`, and the check that the core library landed. A NuGet
//! package holds every platform's libraries (`runtimes/<rid>/native/`); only the target's RID
//! ([`nuget_rid`]) is extracted.

use super::*;

// ---------------------------------------------------------------------------------------------
// ONNX Runtime / DirectML
// ---------------------------------------------------------------------------------------------

/// Library stem of a file name (`onnxruntime.dll` -> `onnxruntime`,
/// `libonnxruntime.so.1.24.4` -> `onnxruntime`, `libonnxruntime.1.24.4.dylib` -> `onnxruntime`).
/// None when the name is not a shared library of the target OS.
pub(crate) fn lib_stem(name: &str, windows: bool) -> Option<&str> {
    if windows {
        return name.strip_suffix(".dll");
    }
    if !(name.contains(".so") || name.ends_with(".dylib")) {
        return None;
    }
    name.strip_prefix("lib")?.split('.').next()
}

/// Libraries every flavor needs.
const CORE_STEMS: &[&str] = &["onnxruntime", "onnxruntime_providers_shared"];
/// Provider libraries of the CUDA/TensorRT package.
const GPU_STEMS: &[&str] = &[
    "onnxruntime_providers_cuda",
    "onnxruntime_providers_tensorrt",
];
const DIRECTML_DLL: &str = "DirectML.dll";

pub(super) fn stem_allowed(stem: &str, flavor: Flavor) -> bool {
    CORE_STEMS.contains(&stem) || (flavor == Flavor::Cuda && GPU_STEMS.contains(&stem))
}

/// NuGet runtime identifier of `target` (the `runtimes/<rid>/native/` folder of an ONNX Runtime
/// NuGet package); None for a platform the packages do not ship.
pub(crate) fn nuget_rid(target: Target<'_>) -> Option<&'static str> {
    match (target.os, target.arch) {
        ("windows", "x86_64") => Some("win-x64"),
        ("windows", "aarch64") => Some("win-arm64"),
        ("linux", "x86_64") => Some("linux-x64"),
        ("linux", "aarch64") => Some("linux-arm64"),
        ("macos", "aarch64") => Some("osx-arm64"),
        _ => None,
    }
}

/// Where the ONNX Runtime license notices go in an install directory.
pub(crate) const ORT_LICENSE_DIR: &str = "licenses/onnxruntime";
/// Where the DirectML license notices go in an install directory.
pub(crate) const DIRECTML_LICENSE_DIR: &str = "licenses/directml";

/// License notices of the ONNX Runtime / DirectML archives (NR-17): the release archives and the
/// ONNX Runtime NuGets (`Microsoft.ML.OnnxRuntime`, `.DirectML`) have `LICENSE` +
/// `ThirdPartyNotices.txt` (below the top folder, or at the root of the package), the DirectML NuGet `LICENSE.txt` + `ThirdPartyNotices.txt` at its root.
/// Returns the destination below `licenses/` (never flat, so the two packages of the DirectML
/// flavor cannot overwrite each other's notices).
fn ort_license_wanted(layout: Layout, dirs: &[&str], name: &str) -> Option<String> {
    let (at_place, dir, names): (bool, &str, &[&str]) = match layout {
        Layout::OrtRelease => (
            dirs.len() == 1,
            ORT_LICENSE_DIR,
            &["LICENSE", "ThirdPartyNotices.txt"],
        ),
        Layout::NugetOrt => (
            dirs.is_empty(),
            ORT_LICENSE_DIR,
            &["LICENSE", "ThirdPartyNotices.txt"],
        ),
        Layout::NugetDirectMl => (
            dirs.is_empty(),
            DIRECTML_LICENSE_DIR,
            &["LICENSE.txt", "ThirdPartyNotices.txt"],
        ),
        _ => return None,
    };
    (at_place && names.contains(&name)).then(|| format!("{dir}/{name}"))
}

/// Decide whether an ONNX Runtime / DirectML archive entry belongs to the runtime subset for
/// `target`. Returns the flat destination file name (the entry's last component, itself
/// whitelisted), or `licenses/<component>/<name>` for a license notice.
pub(crate) fn ort_wanted(
    layout: Layout,
    flavor: Flavor,
    target: Target<'_>,
    entry: &str,
) -> Option<String> {
    let windows = target.windows();
    let parts = components(entry)?;
    let (name, dirs) = parts.split_last()?;
    let dirs: Vec<&str> = dirs.iter().map(String::as_str).collect();
    if let Some(license) = ort_license_wanted(layout, &dirs, name) {
        return Some(license);
    }
    match layout {
        Layout::OrtRelease => {
            // `<top>/lib/<file>` (some Windows packages use `bin`).
            if dirs.len() != 2 || !matches!(dirs.get(1), Some(&("lib" | "bin"))) {
                return None;
            }
            let stem = lib_stem(name, windows)?;
            stem_allowed(stem, flavor).then(|| name.clone())
        }
        Layout::NugetOrt => {
            if dirs != ["runtimes", nuget_rid(target)?, "native"] {
                return None;
            }
            let stem = lib_stem(name, windows)?;
            stem_allowed(stem, flavor).then(|| name.clone())
        }
        Layout::NugetDirectMl => {
            (dirs == ["bin", "x64-win"] && name == DIRECTML_DLL).then(|| name.clone())
        }
        Layout::OpenVino
        | Layout::NvidiaWheel
        | Layout::Uv
        | Layout::SourceTree
        | Layout::VcRuntime
        | Layout::File => None,
    }
}

/// True for a file a previous ONNX Runtime install may have left in a directory (removed before
/// installing into a shared directory so flavors never mix).
pub(crate) fn is_ort_file(name: &str, windows: bool) -> bool {
    name == FLAVOR_FILE
        || name == VERSION_FILE
        || name == DIRECTML_DLL
        || lib_stem(name, windows)
            .is_some_and(|s| CORE_STEMS.contains(&s) || GPU_STEMS.contains(&s))
}

/// Warn about missing expected files; fail when the core library is missing.
pub(crate) fn ort_check(
    flavor: Flavor,
    windows: bool,
    got: &BTreeSet<String>,
) -> Result<Vec<String>> {
    let has = |stem: &str| got.iter().any(|n| lib_stem(n, windows) == Some(stem));
    if !has("onnxruntime") {
        anyhow::bail!("the archive does not contain the onnxruntime shared library");
    }
    let mut warnings = Vec::new();
    if flavor == Flavor::Cuda {
        for stem in GPU_STEMS {
            if !has(stem) {
                warnings.push(format!("ONNX Runtime package is missing '{stem}'"));
            }
        }
    }
    if flavor == Flavor::DirectMl && !got.contains(DIRECTML_DLL) {
        warnings.push(format!("DirectML package is missing '{DIRECTML_DLL}'"));
    }
    for w in &warnings {
        tracing::warn!("{w}");
    }
    Ok(warnings)
}

#[cfg(test)]
mod tests;
