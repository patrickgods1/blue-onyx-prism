//! NVIDIA CUDA / cuDNN wheels ([`Layout::NvidiaWheel`]): shared libraries from
//! `nvidia/<component>/{bin,lib}/` written flat, the soname links a wheel leaves out, and the
//! check that the CUDA provider's dependencies are all present.

use super::*;

// ---------------------------------------------------------------------------------------------
// NVIDIA wheels
// ---------------------------------------------------------------------------------------------

/// `nvidia/<component>/bin/<x>.dll` (Windows) or `nvidia/<component>/lib/lib<x>.so[.N]`
/// (Linux) -> the flat file name.
pub(crate) fn wheel_wanted(windows: bool, entry: &str) -> Option<String> {
    let parts = components(entry)?;
    let (name, dirs) = parts.split_last()?;
    let [top, component, sub] = dirs else {
        return None;
    };
    let component_ok = !component.is_empty()
        && component
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_');
    if top != "nvidia" || !component_ok {
        return None;
    }
    let is_lib = if windows {
        sub == "bin" && name.to_ascii_lowercase().ends_with(".dll")
    } else {
        sub == "lib" && name.starts_with("lib") && name.contains(".so")
    };
    (is_lib && !name.starts_with('.')).then(|| name.clone())
}

/// Exact library names ONNX Runtime 1.24's CUDA provider links (`DT_NEEDED` / imports, checked
/// on `libonnxruntime_providers_cuda.so`): they must exist after extraction.
pub(crate) fn cuda_provider_needs(windows: bool) -> &'static [&'static str] {
    if windows {
        &[
            "cudart64_12.dll",
            "cublas64_12.dll",
            "cublasLt64_12.dll",
            "cudnn64_9.dll",
            "cufft64_11.dll",
            "curand64_10.dll",
        ]
    } else {
        &[
            "libcudart.so.12",
            "libcublas.so.12",
            "libcublasLt.so.12",
            "libcudnn.so.9",
            "libcufft.so.11",
            "libcurand.so.10",
        ]
    }
}

/// Soname links missing among extracted Linux libraries: `libfoo.so.12.8.90` without
/// `libfoo.so.12` gives `("libfoo.so.12", "libfoo.so.12.8.90")` (the shortest longer name wins
/// when there are several). The NVIDIA wheels normally ship the soname itself.
pub(crate) fn soname_links(names: &BTreeSet<String>) -> Vec<(String, String)> {
    let mut out: BTreeMap<String, String> = BTreeMap::new();
    for n in names {
        let Some((base, ver)) = n.split_once(".so.") else {
            continue;
        };
        let mut parts = ver.split('.');
        let Some(major) = parts
            .next()
            .filter(|m| m.chars().all(|c| c.is_ascii_digit()))
        else {
            continue;
        };
        if parts.next().is_none() || !base.starts_with("lib") || base.contains('/') {
            continue;
        }
        let link = format!("{base}.so.{major}");
        if names.contains(&link) {
            continue;
        }
        match out.get(&link) {
            Some(t) if t.len() <= n.len() => {}
            _ => {
                out.insert(link, n.clone());
            }
        }
    }
    out.into_iter().collect()
}

/// Create the [`soname_links`] in `dest` (symlinks on Unix, copies elsewhere).
fn add_soname_links(dest: &Path, got: &mut BTreeSet<String>) -> Result<()> {
    for (link, target) in soname_links(got) {
        // Flat names (the wheel layout is flat), so the symlink names `target` itself.
        super::place_link(dest, &link, &target)?;
        got.insert(link);
    }
    Ok(())
}

/// Linux: add soname links; then every library the CUDA provider links must be there.
pub(super) fn wheel_check(
    windows: bool,
    dest: &Path,
    got: &mut BTreeSet<String>,
) -> Result<Vec<String>> {
    if !windows {
        add_soname_links(dest, got)?;
    }
    let missing: Vec<&str> = cuda_provider_needs(windows)
        .iter()
        .copied()
        .filter(|n| !got.contains(*n))
        .collect();
    if !missing.is_empty() {
        anyhow::bail!("the CUDA wheels are missing {}", missing.join(", "));
    }
    Ok(Vec::new())
}

#[cfg(test)]
mod tests;
