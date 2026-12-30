//! Whitelist-only extraction of downloaded archives, shared by the download manager and the
//! `setup-*` commands. Dispatches on the catalog [`Layout`] of each part.
//!
//! # Trust model
//!
//! An archive reaches this module only after the download manager checked it against the
//! catalog pin (`https://` URL, exact size, SHA-256; see `super::manager`), or when the user
//! passed a local archive to a `setup-*` command. Its entries are still treated as untrusted
//! data:
//! - only whitelisted file names are written, to destination paths built from our own
//!   whitelist (never taken verbatim from the entry path);
//! - an entry whose path is absolute (`/x`, `C:/x`, `\\x`) or has a `..` component fails the
//!   whole extraction, even when it is not whitelisted; a wanted entry carrying the setuid or
//!   setgid bit fails it too;
//! - symlinks and hard links are only recreated (as same-directory links) when both ends are
//!   whitelisted files in the same directory, and never followed when writing;
//! - decompressed data is counted while streaming (never trusted from headers), against
//!   `MAX_ENTRY_BYTES` per file and `MAX_TOTAL_BYTES` per archive;
//! - every archive is extracted into a staging directory (`run_job` in `super::manager`) that is
//!   renamed into place only after every entry passed and the install was checked
//!   (`finalize`); a failure removes the staging directory;
//! - nothing from an archive is executed here. The `uv` binary and the DEIMv2 sources are run
//!   only by a model export the user starts explicitly (`super::export`). The Visual C++ runtime
//!   DLLs are only loaded by that export's Python.
//!
//! Layouts:
//! - [`Layout::OpenVino`]: the toolkit's `runtime/...` libraries, layout preserved (what
//!   `openvino-finder` expects under `OPENVINO_INSTALL_DIR`), plus its license notices
//!   (`docs/licensing/LICENSE`, the `*third-party-programs.txt` files of the runtime, oneDNN
//!   and oneTBB, `runtime/3rdparty/tbb/TBB-LICENSE`).
//! - [`Layout::OrtRelease`], [`Layout::NugetOrt`], [`Layout::NugetDirectMl`]: ONNX Runtime and
//!   DirectML shared libraries (of a NuGet package only the target's `runtimes/<rid>/native/`),
//!   flat, plus the license notices under `licenses/onnxruntime/`
//!   (`LICENSE`, `ThirdPartyNotices.txt`) and `licenses/directml/` (`LICENSE.txt`,
//!   `ThirdPartyNotices.txt`) so a redistributed install keeps them (NR-17).
//! - [`Layout::NvidiaWheel`]: CUDA/cuDNN shared libraries from `nvidia/<component>/{bin,lib}/`,
//!   flat.
//! - [`Layout::Uv`]: only the `uv` / `uv.exe` binary of a uv release archive (made executable;
//!   it is run only by a model export the user starts, see `super::export`).
//! - [`Layout::SourceTree`]: the DEIMv2 source archive: `engine/**/*.py`, `configs/**/*.yml` and
//!   the license, paths kept (plain path components only). Imported / read only by a DEIMv2
//!   export the user starts.
//! - [`Layout::VcRuntime`]: the `msvc-runtime` wheel: only the pinned Visual C++ runtime DLLs
//!   (`catalog::VC_RUNTIME_DLLS`, exact entry paths), flat, each checked against its own pinned
//!   SHA-256 after extraction. Copied next to the export's Python only by a model export.
//! - [`Layout::File`]: not an archive; the manager moves the verified file into place.

use super::catalog::{ArchiveKind, Flavor, Layout, Resource, ResourceKind, VC_RUNTIME_DLLS};
use anyhow::{Context, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
mod fuzz_tests;
mod nvidia;
mod onnxruntime;
mod openvino;
#[cfg(test)]
mod test_util;

pub(crate) use nvidia::*;
pub(crate) use onnxruntime::*;
pub(crate) use openvino::*;

/// File naming the flavor in an ONNX Runtime install directory (`cpu`, `cuda`, ...), written by
/// [`finalize`] and read by `setup-onnxruntime` and the loader (`backend::libs`).
pub const FLAVOR_FILE: &str = "flavor.txt";
/// File holding the installed version of a runtime or tool, written by [`finalize`] (a lone
/// `VERSION` without a manifest is an install from before manifests, `resolve`).
pub const VERSION_FILE: &str = "VERSION";

/// An extraction stopped because its stop flag was set (service shutdown).
#[derive(Debug, thiserror::Error)]
#[error("cancelled")]
pub(crate) struct Cancelled;

/// Target platform of an extraction (the resource's platform, normally this machine's).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Target<'a> {
    pub os: &'a str,
    pub arch: &'a str,
}

impl Target<'_> {
    fn windows(&self) -> bool {
        self.os == "windows"
    }
}

/// Most decompressed bytes one extracted file may have (4 GiB). The largest real entry is a
/// cuDNN engine library of about 1 GiB.
pub(crate) const MAX_ENTRY_BYTES: u64 = 4 << 30;
/// Most decompressed bytes one archive may produce in total (8 GiB). The largest real archive
/// (the cuDNN wheel) extracts to about 1.5 GiB of whitelisted libraries.
pub(crate) const MAX_TOTAL_BYTES: u64 = 8 << 30;

/// Decompressed-size ceilings of one extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Per extracted file.
    pub entry_bytes: u64,
    /// Over every extracted file of the archive.
    pub total_bytes: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            entry_bytes: MAX_ENTRY_BYTES,
            total_bytes: MAX_TOTAL_BYTES,
        }
    }
}

/// Bytes written so far against [`Limits`], and the stop flag checked while writing.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Budget<'a> {
    limits: Limits,
    used: u64,
    stop: Option<&'a AtomicBool>,
}

/// An archive exceeded a decompressed-size ceiling.
#[derive(Debug, thiserror::Error)]
#[error("{entry}: extracted data exceeds {limit} bytes ({what}); the archive is refused")]
pub(crate) struct OverLimit {
    pub entry: String,
    pub limit: u64,
    pub what: &'static str,
}

/// An archive entry whose path or mode is not acceptable.
#[derive(Debug, thiserror::Error)]
#[error("archive entry {entry:?} is refused: {why}")]
pub(crate) struct HostileEntry {
    pub entry: String,
    pub why: &'static str,
}

impl<'a> Budget<'a> {
    fn new(limits: Limits, stop: Option<&'a AtomicBool>) -> Self {
        Self {
            limits,
            used: 0,
            stop,
        }
    }

    /// Fail with [`Cancelled`] once the stop flag is set.
    fn check_stop(&self) -> Result<()> {
        if self.stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            return Err(anyhow::Error::new(Cancelled));
        }
        Ok(())
    }

    /// Bytes one more entry may still write: the smaller of the per-file ceiling and what is
    /// left of the total.
    fn allowance(&self) -> u64 {
        self.limits
            .entry_bytes
            .min(self.limits.total_bytes.saturating_sub(self.used))
    }

    fn over(&self, entry: &str) -> OverLimit {
        if self.limits.total_bytes.saturating_sub(self.used) < self.limits.entry_bytes {
            OverLimit {
                entry: entry.to_string(),
                limit: self.limits.total_bytes,
                what: "archive total",
            }
        } else {
            OverLimit {
                entry: entry.to_string(),
                limit: self.limits.entry_bytes,
                what: "per file",
            }
        }
    }
}

/// Refuse an entry path that is absolute or climbs out of the archive, whatever the
/// whitelist says about it: a real release archive never has one.
fn check_entry_path(entry: &str) -> Result<()> {
    let e = entry.replace('\\', "/");
    let why = if e.starts_with('/') {
        Some("absolute path")
    } else if e
        .split('/')
        .next()
        .is_some_and(|first| first.len() == 2 && first.ends_with(':'))
    {
        Some("absolute path (drive letter)")
    } else if e.split('/').any(|p| p == "..") {
        Some("`..` path component")
    } else {
        None
    };
    match why {
        Some(why) => Err(anyhow::Error::new(HostileEntry {
            entry: entry.to_string(),
            why,
        })),
        None => Ok(()),
    }
}

/// Refuse a wanted file with the setuid or setgid bit. (Entry modes are never applied to
/// written files anyway; `uv` is made 0o755 explicitly. The zip reader strips these bits
/// before they reach us, so this bites on tar headers.)
fn check_entry_mode(entry: &str, mode: Option<u32>) -> Result<()> {
    if mode.is_some_and(|m| m & 0o6000 != 0) {
        return Err(anyhow::Error::new(HostileEntry {
            entry: entry.to_string(),
            why: "setuid/setgid bit set",
        }));
    }
    Ok(())
}

/// Extract the whitelisted entries of one downloaded `archive` (a part with `layout`) into
/// `dest`. Returns the written paths relative to `dest` (`/`-separated). Tests only: the
/// manager extracts through [`extract_part_until`].
#[cfg(test)]
pub(crate) fn extract_part(
    archive: &Path,
    kind: ArchiveKind,
    layout: Layout,
    flavor: Option<Flavor>,
    target: Target<'_>,
    dest: &Path,
) -> Result<BTreeSet<String>> {
    extract_part_with(
        archive,
        kind,
        layout,
        flavor,
        target,
        dest,
        Limits::default(),
    )
}

/// Extract the whitelisted entries of one downloaded `archive` (a part with `layout`) into
/// `dest`, stopping with [`Cancelled`] as soon as `stop` is set (checked between
/// entries and every 256 KiB inside one), so a service stop does not wait for a large archive.
pub(crate) fn extract_part_until(
    archive: &Path,
    kind: ArchiveKind,
    layout: Layout,
    flavor: Option<Flavor>,
    target: Target<'_>,
    dest: &Path,
    stop: &AtomicBool,
) -> Result<BTreeSet<String>> {
    extract_impl(
        archive,
        kind,
        layout,
        flavor,
        target,
        dest,
        Budget::new(Limits::default(), Some(stop)),
    )
}

/// [`extract_part`] with explicit decompressed-size [`Limits`]. Tests only.
#[cfg(test)]
pub(crate) fn extract_part_with(
    archive: &Path,
    kind: ArchiveKind,
    layout: Layout,
    flavor: Option<Flavor>,
    target: Target<'_>,
    dest: &Path,
    limits: Limits,
) -> Result<BTreeSet<String>> {
    extract_impl(
        archive,
        kind,
        layout,
        flavor,
        target,
        dest,
        Budget::new(limits, None),
    )
}

fn extract_impl(
    archive: &Path,
    kind: ArchiveKind,
    layout: Layout,
    flavor: Option<Flavor>,
    target: Target<'_>,
    dest: &Path,
    mut budget: Budget<'_>,
) -> Result<BTreeSet<String>> {
    std::fs::create_dir_all(dest).with_context(|| format!("creating {}", dest.display()))?;
    let windows = target.windows();
    let flavor = flavor.unwrap_or(Flavor::Cpu);
    let wanted = wanted_by(layout, flavor, target)?;
    let b = &mut budget;
    match layout {
        Layout::OpenVino => {
            let link = |rel: &str, t: &str, hard: bool| {
                let name = same_dir_link_target(rel, t, hard)?;
                let dir = rel.rsplit_once('/').map_or("", |(d, _)| d);
                Some(format!("{dir}/{name}"))
            };
            drive(kind, archive, dest, wanted, link, b)
        }
        Layout::OrtRelease | Layout::NugetOrt | Layout::NugetDirectMl => {
            // Flat destination: the link must name a same-directory, whitelisted library.
            let link = |rel: &str, t: &str, hard: bool| {
                let tn = same_dir_link_target(&format!("x/{rel}"), t, hard)?;
                lib_stem(&tn, windows)
                    .is_some_and(|s| stem_allowed(s, flavor))
                    .then_some(tn)
            };
            drive(kind, archive, dest, wanted, link, b)
        }
        Layout::NvidiaWheel | Layout::Uv | Layout::SourceTree | Layout::VcRuntime => {
            drive(kind, archive, dest, wanted, no_links, b)
        }
        Layout::File => anyhow::bail!("{} is not an archive", archive.display()),
    }
}

/// Where an archive entry of a part goes below the destination; None for one that is not extracted.
type Wanted<'a> = Box<dyn Fn(&str) -> Option<String> + 'a>;

/// The whitelist of `layout`, for [`extract_impl`] and [`unpacked_size`] alike.
fn wanted_by(layout: Layout, flavor: Flavor, target: Target<'_>) -> Result<Wanted<'_>> {
    let windows = target.windows();
    let wanted: Wanted<'_> = match layout {
        Layout::OpenVino => {
            let sel = selection_for(target.os)?;
            Box::new(move |e: &str| {
                strip_top(e).and_then(|r| sel.wanted(&r).or_else(|| openvino_license_wanted(&r)))
            })
        }
        Layout::OrtRelease | Layout::NugetOrt | Layout::NugetDirectMl => {
            Box::new(move |e: &str| ort_wanted(layout, flavor, target, e))
        }
        Layout::NvidiaWheel => Box::new(move |e: &str| wheel_wanted(windows, e)),
        Layout::Uv => Box::new(move |e: &str| uv_wanted(windows, e)),
        Layout::SourceTree => Box::new(source_wanted),
        Layout::VcRuntime => Box::new(vc_runtime_wanted),
        Layout::File => Box::new(|_: &str| None),
    };
    Ok(wanted)
}

/// Unpacked size of a tar.gz as a multiple of the archive: it is only known by unpacking it. What is
/// extracted from the pinned ones (OpenVINO 2026.5, uv 0.13.13) is 1.8 to 2.3 times the archive.
const TAR_GZ_FACTOR: u64 = 3;

/// Bytes [`extract_part_until`] will write for this `archive`, to compare with the free disk space:
/// what a zip states for its whitelisted files, an estimate for a tar.gz ([`TAR_GZ_FACTOR`]). No
/// protection against a hostile archive: that is [`Limits`], counted while unpacking.
pub(crate) fn unpacked_size(
    archive: &Path,
    kind: ArchiveKind,
    layout: Layout,
    flavor: Option<Flavor>,
    target: Target<'_>,
) -> Result<u64> {
    if kind == ArchiveKind::TarGz {
        let packed = std::fs::metadata(archive)
            .with_context(|| format!("opening archive {}", archive.display()))?
            .len();
        return Ok(packed.saturating_mul(TAR_GZ_FACTOR));
    }
    let wanted = wanted_by(layout, flavor.unwrap_or(Flavor::Cpu), target)?;
    let zip = open_zip(archive)?;
    let mut bytes = 0u64;
    for i in 0..zip.len() {
        let meta = zip
            .by_index_data(i)
            .with_context(|| format!("reading zip entry #{i} of {}", archive.display()))?;
        // A name that cannot be read fails the extraction, which says so.
        if !meta.is_dir() && !meta.is_symlink() && meta.name().is_ok_and(|n| wanted(&n).is_some()) {
            bytes = bytes.saturating_add(meta.size());
        }
    }
    Ok(bytes)
}

/// Run the driver of `kind`: [`extract_zip`] (which never recreates links) or [`extract_tgz`]
/// with `link`.
fn drive(
    kind: ArchiveKind,
    archive: &Path,
    dest: &Path,
    wanted: impl Fn(&str) -> Option<String>,
    link: impl Fn(&str, &str, bool) -> Option<String>,
    b: &mut Budget<'_>,
) -> Result<BTreeSet<String>> {
    match kind {
        ArchiveKind::Zip => extract_zip(archive, dest, wanted, b),
        ArchiveKind::TarGz => extract_tgz(archive, dest, wanted, link, b),
    }
}

/// The `link` of a layout whose links are never recreated.
fn no_links(_rel: &str, _target: &str, _hard: bool) -> Option<String> {
    None
}

/// Source archives (`<top>/...`, as GitHub makes them): `engine/**/*.py`, `configs/**/*.yml`
/// (the training configs the model is built from) and the top-level `LICENSE` / `LICENSE.md`,
/// paths kept below the top folder. Every component must be a plain
/// name (ASCII letters, digits, `_`, `-`, `.`; not starting with `.`).
pub(crate) fn source_wanted(entry: &str) -> Option<String> {
    let parts = components(entry)?;
    let rest = parts.get(1..)?;
    let plain = |p: &String| {
        !p.starts_with('.')
            && p.bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    };
    if rest.is_empty() || !rest.iter().all(plain) {
        return None;
    }
    match rest {
        [f] if f == "LICENSE" || f == "LICENSE.md" => Some(f.clone()),
        [first, .., last] if first == "engine" && last.ends_with(".py") => Some(rest.join("/")),
        [first, .., last] if first == "configs" && last.ends_with(".yml") => Some(rest.join("/")),
        _ => None,
    }
}

/// A source archive must have given us the package to import.
fn source_check(got: &BTreeSet<String>) -> Result<Vec<String>> {
    if !got.iter().any(|f| f.starts_with("engine/"))
        || !got.iter().any(|f| f.starts_with("configs/"))
    {
        anyhow::bail!("the source archive has no engine/ package or configs/");
    }
    Ok(Vec::new())
}

/// `msvc-runtime` wheel entries: exactly the pinned paths of `catalog::VC_RUNTIME_DLLS` (the
/// `data/` DLLs and `data/Scripts/vcruntime140*.dll`), written flat under their file name.
pub(crate) fn vc_runtime_wanted(entry: &str) -> Option<String> {
    let e = entry.replace('\\', "/");
    VC_RUNTIME_DLLS
        .iter()
        .find(|(_, path, _)| *path == e)
        .map(|(name, _, _)| (*name).to_string())
}

/// Every pinned Visual C++ runtime DLL was extracted and has its pinned SHA-256.
fn vc_runtime_check(dest: &Path, got: &BTreeSet<String>) -> Result<Vec<String>> {
    for (name, _, sha) in VC_RUNTIME_DLLS {
        if !got.contains(*name) {
            anyhow::bail!("the Visual C++ runtime wheel has no {name}");
        }
        let actual = super::manager::sha256_file(&dest.join(name))?;
        if !actual.eq_ignore_ascii_case(sha) {
            anyhow::bail!(
                "{name} from the Visual C++ runtime wheel has SHA-256 {actual}, pinned {sha}; \
                 the download is refused"
            );
        }
    }
    Ok(Vec::new())
}

/// File name of the uv binary.
pub(crate) fn uv_binary_name(windows: bool) -> &'static str {
    if windows { "uv.exe" } else { "uv" }
}

/// uv release archives: `uv-<triple>/uv` (tar.gz) or `uv.exe` at the top (Windows zip). Only the
/// binary itself is kept (not `uvx` / `uvw`).
pub(crate) fn uv_wanted(windows: bool, entry: &str) -> Option<String> {
    let parts = components(entry)?;
    let name = uv_binary_name(windows);
    match parts.as_slice() {
        [file] | [_, file] if file == name => Some(name.to_string()),
        _ => None,
    }
}

/// Make the extracted uv binary executable and check it is there.
fn uv_check(windows: bool, dest: &Path, got: &BTreeSet<String>) -> Result<Vec<String>> {
    let name = uv_binary_name(windows);
    if !got.contains(name) {
        anyhow::bail!("the uv archive has no {name}");
    }
    #[cfg(unix)]
    {
        use crate::private_dir::nofollow;
        let path = dest.join(name);
        nofollow::open_read(&path)
            .and_then(|f| nofollow::set_mode(&f, 0o755))
            .with_context(|| format!("making {} executable", path.display()))?;
    }
    #[cfg(not(unix))]
    let _ = dest;
    Ok(Vec::new())
}

/// After every part of `resource` is extracted into `dest`: platform fix-ups, sanity checks
/// (errors when the core library is missing, warnings otherwise) and the `VERSION` /
/// `flavor.txt` marker files. Returns the warnings; `got` gains the files written here.
pub(crate) fn finalize(
    resource: &Resource,
    version: &str,
    target: Target<'_>,
    dest: &Path,
    got: &mut BTreeSet<String>,
) -> Result<Vec<String>> {
    let warnings = match resource.kind {
        ResourceKind::OpenVinoRuntime => {
            let sel = selection_for(target.os)?;
            mirror_tbb_into_lib_dir(&sel, dest, got)?;
            sel.check(target.arch, got)?
        }
        ResourceKind::OnnxRuntime(flavor) => {
            let w = ort_check(flavor, target.windows(), got)?;
            write_marker(dest, FLAVOR_FILE, flavor.as_str(), got)?;
            w
        }
        ResourceKind::CudaLibs => wheel_check(target.windows(), dest, got)?,
        ResourceKind::Tool if resource.parts.iter().all(|p| p.layout == Layout::VcRuntime) => {
            vc_runtime_check(dest, got)?
        }
        ResourceKind::Tool
            if resource
                .parts
                .iter()
                .all(|p| p.layout == Layout::SourceTree) =>
        {
            source_check(got)?
        }
        ResourceKind::Tool => uv_check(target.windows(), dest, got)?,
        ResourceKind::Model | ResourceKind::BenchImages | ResourceKind::ExportModel => Vec::new(),
    };
    if !resource.kind.is_plain_files() {
        write_marker(dest, VERSION_FILE, version, got)?;
    }
    Ok(warnings)
}

fn write_marker(dest: &Path, name: &str, value: &str, got: &mut BTreeSet<String>) -> Result<()> {
    crate::private_dir::nofollow::create_new(&dest.join(name))
        .and_then(|mut f| f.write_all(format!("{value}\n").as_bytes()))
        .with_context(|| format!("writing {}", dest.join(name).display()))?;
    got.insert(name.to_string());
    Ok(())
}

/// What the user should know after installing `resource`.
pub(crate) fn install_note(resource: &Resource) -> Option<&'static str> {
    match resource.kind {
        ResourceKind::OnnxRuntime(Flavor::Cuda) => Some(
            "CUDA 12.x and cuDNN 9 runtimes are not part of this package; install them, or \
             fetch `nvidia-cuda-libs` (large, opt-in), or use the OpenVINO runtime.",
        ),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------------------------

/// Strip the archive's single top-level folder (`openvino_toolkit_.../`) and normalise slashes.
/// Returns None for entries with suspicious components.
pub(crate) fn strip_top(entry: &str) -> Option<String> {
    let e = entry.replace('\\', "/");
    let mut parts = e.split('/').filter(|p| !p.is_empty() && *p != ".");
    let first = parts.next()?;
    let rest: Vec<&str> = if first == "runtime" {
        std::iter::once(first).chain(parts).collect()
    } else {
        parts.collect()
    };
    if rest.is_empty() || rest.iter().any(|p| *p == ".." || p.contains(':')) {
        return None;
    }
    Some(rest.join("/"))
}

/// File name of the target of a tar link entry at `rel` (top folder already stripped) when the
/// target lives in the same directory; None otherwise. Symlink targets are relative to the
/// link's directory (`libfoo.so -> libfoo.so.2026.4.0`); hard-link targets are full archive
/// paths (`openvino_toolkit_.../runtime/lib/.../libfoo.2026.4.0.dylib`) and go through
/// [`strip_top`] like regular entries.
pub(crate) fn same_dir_link_target(rel: &str, target: &str, hard: bool) -> Option<String> {
    let (dir, _) = rel.rsplit_once('/')?;
    let t = target.replace('\\', "/");
    let t = t.strip_prefix("./").unwrap_or(&t);
    let name = if !t.contains('/') {
        t.to_string()
    } else if hard {
        let stripped = strip_top(t)?;
        let (tdir, name) = stripped.rsplit_once('/')?;
        if tdir != dir {
            return None;
        }
        name.to_string()
    } else {
        return None;
    };
    if name.is_empty() || name.starts_with('.') || name.contains(':') {
        return None;
    }
    Some(name)
}

/// Write `reader` to `dest/rel` through a `.partial` file, counting the bytes against
/// `budget` while streaming (the archive's own size fields are not trusted). An entry that
/// goes over the allowance is removed and fails with [`OverLimit`].
pub(crate) fn write_entry(
    dest: &Path,
    rel: &str,
    reader: &mut dyn Read,
    budget: &mut Budget<'_>,
) -> Result<u64> {
    budget.check_stop()?;
    let out = dest.join(rel);
    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating directory {}", parent.display()))?;
    }
    // `<name>.partial` keeps the whole name (`with_extension` would turn
    // `libonnxruntime.so.1.24.4` into `libonnxruntime.so.1.24.partial`).
    let tmp = out.with_file_name({
        let mut name = out.file_name().unwrap_or_default().to_os_string();
        name.push(".partial");
        name
    });
    let mut f = crate::private_dir::nofollow::create_new(&tmp)
        .with_context(|| format!("creating {}", tmp.display()))?;
    let allowance = budget.allowance();
    // One byte more than allowed: reaching it proves the entry is too large.
    let mut stoppable = StopRead {
        inner: reader,
        stop: budget.stop,
        since_check: 0,
    };
    let mut capped = (&mut stoppable).take(allowance.saturating_add(1));
    let n =
        std::io::copy(&mut capped, &mut f).with_context(|| format!("writing {}", out.display()));
    let n = match n {
        Ok(n) if n <= allowance => n,
        Ok(_) => {
            drop(f);
            let _ = std::fs::remove_file(&tmp);
            return Err(anyhow::Error::new(budget.over(rel)));
        }
        Err(e) => {
            drop(f);
            let _ = std::fs::remove_file(&tmp);
            budget.check_stop()?;
            return Err(e);
        }
    };
    budget.used = budget.used.saturating_add(n);
    f.flush()?;
    drop(f);
    if out.symlink_metadata().is_ok() {
        std::fs::remove_file(&out).with_context(|| format!("replacing {}", out.display()))?;
    }
    crate::fsx::rename_waiting(&tmp, &out)
        .with_context(|| format!("renaming to {}", out.display()))?;
    Ok(n)
}

/// A reader that fails with [`Cancelled`] once `stop` is set (checked every 256 KiB).
struct StopRead<'r, 's> {
    inner: &'r mut dyn Read,
    stop: Option<&'s AtomicBool>,
    since_check: usize,
}

impl Read for StopRead<'_, '_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if self.since_check >= 256 * 1024 || self.since_check == 0 {
            self.since_check = 0;
            if self.stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
                return Err(std::io::Error::other(Cancelled));
            }
        }
        let n = self.inner.read(buf)?;
        self.since_check = self.since_check.saturating_add(n.max(1));
        Ok(n)
    }
}

/// Make `dest/link_rel` point at `dest/target_rel`, a file in the same directory: a symlink to
/// its bare file name on Unix, a copy elsewhere. Whatever is at `link_rel` is removed first
/// (a failed removal shows as the link's own error).
fn place_link(dest: &Path, link_rel: &str, target_rel: &str) -> Result<()> {
    let link_path = dest.join(link_rel);
    if link_path.symlink_metadata().is_ok() {
        std::fs::remove_file(&link_path).ok();
    }
    #[cfg(unix)]
    {
        let name = target_rel.rsplit('/').next().unwrap_or(target_rel);
        std::os::unix::fs::symlink(name, &link_path)
            .with_context(|| format!("creating symlink {}", link_path.display()))?;
    }
    #[cfg(not(unix))]
    std::fs::copy(dest.join(target_rel), &link_path)
        .with_context(|| format!("copying {}", link_path.display()))?;
    Ok(())
}

/// Split an archive entry name into clean components; None for suspicious ones.
fn components(entry: &str) -> Option<Vec<String>> {
    let e = entry.replace('\\', "/");
    let parts: Vec<String> = e
        .split('/')
        .filter(|p| !p.is_empty() && *p != ".")
        .map(str::to_string)
        .collect();
    if parts.is_empty() || parts.iter().any(|p| p == ".." || p.contains(':')) {
        return None;
    }
    Some(parts)
}

fn open_zip(archive: &Path) -> Result<zip::ZipArchive<std::io::BufReader<std::fs::File>>> {
    let file = std::fs::File::open(archive)
        .with_context(|| format!("opening archive {}", archive.display()))?;
    zip::ZipArchive::new(std::io::BufReader::new(file))
        .with_context(|| format!("reading zip {}", archive.display()))
}

/// Zip driver: regular files whose name `wanted` maps to a destination path. Symlink entries
/// are never recreated (no zip in the catalog has any); directories are implied by the files.
fn extract_zip(
    archive: &Path,
    dest: &Path,
    wanted: impl Fn(&str) -> Option<String>,
    budget: &mut Budget<'_>,
) -> Result<BTreeSet<String>> {
    let mut zip = open_zip(archive)?;
    let mut got = BTreeSet::new();
    for i in 0..zip.len() {
        budget.check_stop()?;
        // Filter on the central-directory metadata; only wanted entries are opened (seek,
        // local header, decompressor).
        let (name, rel) = {
            let meta = zip
                .by_index_data(i)
                .with_context(|| format!("reading zip entry #{i} of {}", archive.display()))?;
            let name = meta.name().with_context(|| {
                format!(
                    "reading the name of zip entry #{i} of {}",
                    archive.display()
                )
            })?;
            check_entry_path(&name)?;
            if meta.is_dir() || meta.is_symlink() {
                continue;
            }
            let Some(rel) = wanted(&name) else {
                continue;
            };
            check_entry_mode(&name, meta.unix_mode())?;
            (name.into_owned(), rel)
        };
        let mut entry = zip
            .by_index(i)
            .with_context(|| format!("opening zip entry #{i} ({name}) of {}", archive.display()))?;
        write_entry(dest, &rel, &mut entry, budget)
            .with_context(|| format!("extracting {name}"))?;
        got.insert(rel);
    }
    Ok(got)
}

/// Tar.gz driver: regular files mapped by `wanted`; links are recreated when `link(rel,
/// target, hard)` maps them to a same-directory destination path that was extracted.
fn extract_tgz(
    archive: &Path,
    dest: &Path,
    wanted: impl Fn(&str) -> Option<String>,
    link: impl Fn(&str, &str, bool) -> Option<String>,
    budget: &mut Budget<'_>,
) -> Result<BTreeSet<String>> {
    let file = std::fs::File::open(archive)
        .with_context(|| format!("opening archive {}", archive.display()))?;
    let gz = flate2::read::GzDecoder::new(std::io::BufReader::new(file));
    let mut tar = tar::Archive::new(gz);
    let mut got = BTreeSet::new();
    // (link rel path, target rel path in the same directory)
    let mut links: Vec<(String, String)> = Vec::new();
    for entry in tar
        .entries()
        .with_context(|| format!("reading tar {}", archive.display()))?
    {
        budget.check_stop()?;
        let mut entry =
            entry.with_context(|| format!("reading tar entry in {}", archive.display()))?;
        // `Entry::path` already refuses `..` and absolute paths on GNU/ustar headers; the
        // raw bytes are checked too so a PAX `path` record cannot sidestep that.
        let raw = String::from_utf8_lossy(&entry.path_bytes()).into_owned();
        check_entry_path(&raw)?;
        let path = entry
            .path()
            .with_context(|| format!("reading an entry name in {}", archive.display()))?
            .to_string_lossy()
            .into_owned();
        check_entry_path(&path)?;
        let Some(rel) = wanted(&path) else {
            continue;
        };
        let ty = entry.header().entry_type();
        if ty.is_symlink() || ty.is_hard_link() {
            if let Some(target) = entry.link_name()? {
                let t = target.to_string_lossy().into_owned();
                match link(&rel, &t, ty.is_hard_link()) {
                    Some(target_rel) => links.push((rel, target_rel)),
                    None => tracing::debug!("skipping link {path} -> {t}"),
                }
            }
            continue;
        }
        if !ty.is_file() {
            continue;
        }
        check_entry_mode(&path, entry.header().mode().ok())?;
        write_entry(dest, &rel, &mut entry, budget)
            .with_context(|| format!("extracting {path}"))?;
        got.insert(rel);
    }
    // Resolve link chains (a -> b -> real file) by repeated passes.
    for _ in 0..4 {
        let mut progressed = false;
        for (rel, target_rel) in &links {
            if got.contains(rel) || !got.contains(target_rel) {
                continue;
            }
            place_link(dest, rel, target_rel)?;
            got.insert(rel.clone());
            progressed = true;
        }
        if !progressed {
            break;
        }
    }
    Ok(got)
}

#[cfg(test)]
mod tests;
