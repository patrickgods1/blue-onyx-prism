//! Path settings (SV-03) and the file browser's path syntax (SV-10): which folders a setting may
//! name, and the folders of the data root that nothing else may use ([`PROTECTED_DATA_DIRS`]).

use anyhow::Result;
use std::path::{Path, PathBuf};

use super::Config;

/// Longest accepted path setting, in bytes.
pub const MAX_PATH_LEN: usize = 4096;
/// Longest accepted path component, in bytes.
pub const MAX_PATH_COMPONENT_LEN: usize = 255;

/// The settings that name a directory and go through [`validate_dir_setting`].
pub const DIR_SETTINGS: &[&str] = &[
    "save_image_path",
    "log_path",
    "cache_dir",
    "download_dir",
    "models_dir",
];

/// Directory settings that must not be empty.
const REQUIRED_DIR_SETTINGS: &[&str] = &["models_dir"];

/// Directories the service must never write to or list from, as the target or an ancestor
/// (matched on both platforms' spellings, so a Windows path typed on Linux is refused too).
const SYSTEM_DIRS: &[&str] = &["/etc", "/bin", "/sbin", "/usr", "/system", "/library"];
/// Windows system directories, matched on any drive letter: `<x>:/windows`,
/// `<x>:/program files*`.
const WINDOWS_SYSTEM_DIRS: &[&str] = &["windows", "program files"];

/// `p` with `\` as `/`, lowercased, without a trailing separator (for prefix comparisons).
fn normalized(p: &str) -> String {
    let s = p.replace('\\', "/").to_ascii_lowercase();
    let t = s.trim_end_matches('/');
    if t.is_empty() { s } else { t.to_string() }
}

/// `C:` / `c:` at the start of `s` (a Windows drive).
fn drive_prefix(s: &str) -> bool {
    matches!(s.as_bytes(), [d, b':', ..] if d.is_ascii_alphabetic())
}

/// Absolute on either platform: `/x`, `\x`, `C:\x`, `C:/x`.
pub fn is_absolute_path_text(s: &str) -> bool {
    if s.starts_with('/') || s.starts_with('\\') {
        return true;
    }
    drive_prefix(s)
        && s.as_bytes()
            .get(2)
            .is_some_and(|c| *c == b'\\' || *c == b'/')
}

/// Whether `raw` starts with two separators of either kind: a UNC path to Windows, which
/// treats `/` and `\` alike (`\\host`, `//host`, `\/host`, `/\host`).
fn has_unc_prefix(raw: &str) -> bool {
    let sep = |b: Option<&u8>| matches!(b, Some(b'/' | b'\\'));
    let b = raw.as_bytes();
    sep(b.first()) && sep(b.get(1))
}

/// Whether `raw` starts with a Windows verbatim prefix.
fn has_verbatim_prefix(raw: &str) -> bool {
    raw.starts_with(r"\\?\") || raw.starts_with(r"\??\") || raw.starts_with("//?/")
}

/// Syntax checks shared by the path settings and the file browser: no NUL bytes, at most
/// [`MAX_PATH_LEN`] bytes and [`MAX_PATH_COMPONENT_LEN`] per component, no `..` component, no
/// Windows verbatim (`\\?\`) or UNC (`\\server\share`, either separator) prefix and no
/// drive-relative path
/// (`C:foo`). `key` names the setting in the error.
pub fn check_path_syntax(key: &str, raw: &str) -> Result<()> {
    use anyhow::bail;
    if raw.contains('\0') {
        bail!("{key}: the path contains a NUL byte");
    }
    if raw.len() > MAX_PATH_LEN {
        bail!("{key}: the path is longer than {MAX_PATH_LEN} bytes");
    }
    if has_verbatim_prefix(raw) {
        bail!("{key}: verbatim paths (\\\\?\\) are not accepted");
    }
    if has_unc_prefix(raw) {
        bail!("{key}: UNC paths (\\\\server\\share) are not accepted");
    }
    if drive_prefix(raw) && !is_absolute_path_text(raw) {
        bail!(
            "{key}: drive-relative paths ({}) are not accepted; give the full path",
            &raw[..2]
        );
    }
    for part in raw.split(['/', '\\']) {
        if part == ".." {
            bail!("{key}: '..' is not accepted in a path");
        }
        if part.len() > MAX_PATH_COMPONENT_LEN {
            bail!("{key}: a path component is longer than {MAX_PATH_COMPONENT_LEN} bytes");
        }
    }
    Ok(())
}

/// Folders a folder setting changed from the web UI may not be, matched exactly (the folder
/// itself; folders below stay allowed, so a dataset in a home folder keeps working): `/`, the
/// folders holding every user's or program's data, and on Windows the drive roots plus
/// [`WINDOWS_EXACT_SYSTEM_DIRS`] on any drive. Lowercase, `/` separators.
const EXACT_SYSTEM_DIRS: &[&str] = &["/", "/var", "/opt", "/root", "/home", "/users"];
/// Windows folders matched exactly on any drive letter: `<x>:/programdata`, `<x>:/users`.
const WINDOWS_EXACT_SYSTEM_DIRS: &[&str] = &["programdata", "users"];

/// Folders of the data root that hold what runs with the service's rights or its secrets: the
/// accounts, sessions, API token and HTTPS key (`auth`), the Python toolchains and the Hugging
/// Face token (`tools`), and the OpenVINO / ONNX Runtime libraries the service loads. Nothing
/// inside them is ever deleted by a Remove or a prune, and a folder setting changed from the web
/// UI may not be one, hold one or lie inside one ([`protected_conflict`]).
pub const PROTECTED_DATA_DIRS: &[&str] = &["auth", "tools", "openvino", "onnxruntime"];

/// `p` without a Windows verbatim prefix (`\\?\C:\x` -> `C:\x`, `\\?\UNC\s\x` -> `\\s\x`), as
/// text: `canonicalize` adds one on Windows, a configured path has none. The one copy: the folder
/// rules here, the file browser and the native picker (`server::browse`, `server::pick`).
pub(crate) fn strip_verbatim(p: &str) -> String {
    if let Some(rest) = p.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = p.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        p.to_string()
    }
}

/// `p` as compared by the folder rules: canonical where it exists (a junction or symlink is
/// followed), else its deepest existing ancestor's canonical form with the rest appended, else
/// `p` itself; then [`normalized`] (lowercase, `/`). Lowercase on every OS: the rules only
/// refuse, so a case that differs on a case-sensitive file system refuses at worst a look-alike.
fn folder_key(p: &Path) -> String {
    let mut rest = Vec::new();
    let mut cur = Some(p);
    let mut resolved = None;
    while let Some(c) = cur {
        if let Ok(canon) = c.canonicalize() {
            let mut out = canon;
            for part in rest.iter().rev() {
                out.push(part);
            }
            resolved = Some(out);
            break;
        }
        match c.file_name() {
            Some(name) => rest.push(as_created(name)),
            None => break,
        }
        cur = c.parent();
    }
    let p = resolved.unwrap_or_else(|| p.to_path_buf());
    normalized(&strip_verbatim(&p.to_string_lossy()))
}

/// The name a folder `name` would get when it is made: Windows leaves out dots and spaces at the
/// end, so `openvino.` makes `openvino`.
fn as_created(name: &std::ffi::OsStr) -> std::ffi::OsString {
    let text = name.to_string_lossy();
    let kept = text.trim_end_matches(['.', ' ']);
    if cfg!(windows) && !kept.is_empty() && kept.len() < text.len() {
        kept.into()
    } else {
        name.to_os_string()
    }
}

/// Whether the [`folder_key`] `inner` is `outer` or lies below it.
fn key_within(inner: &str, outer: &str) -> bool {
    if inner == outer {
        return true;
    }
    let prefix = if outer.ends_with('/') {
        outer.to_string()
    } else {
        format!("{outer}/")
    };
    inner.starts_with(&prefix)
}

/// The protected folder of `data_root` ([`PROTECTED_DATA_DIRS`]) that `p` is or lies inside,
/// compared canonically where the paths exist (so a symlink or junction leading there counts).
/// None when `p` is outside all of them.
pub fn inside_protected(p: &Path, data_root: &Path) -> Option<PathBuf> {
    if data_root.as_os_str().is_empty() {
        return None;
    }
    let key = folder_key(p);
    PROTECTED_DATA_DIRS
        .iter()
        .map(|d| data_root.join(d))
        .find(|d| key_within(&key, &folder_key(d)))
}

/// The protected folder of `data_root` ([`PROTECTED_DATA_DIRS`]) that the folder `dir` is,
/// holds or lies inside (so the data root itself conflicts: it holds them all). None when it
/// touches none of them.
pub fn protected_conflict(dir: &Path, data_root: &Path) -> Option<PathBuf> {
    if data_root.as_os_str().is_empty() {
        return None;
    }
    let key = folder_key(dir);
    PROTECTED_DATA_DIRS
        .iter()
        .map(|d| data_root.join(d))
        .find(|d| {
            let pk = folder_key(d);
            key_within(&key, &pk) || key_within(&pk, &key)
        })
}

/// Whether `p` is one of the folders matched exactly ([`EXACT_SYSTEM_DIRS`], a drive root,
/// [`WINDOWS_EXACT_SYSTEM_DIRS`]), compared as written and canonically where it exists.
fn is_exact_system_dir(p: &Path) -> bool {
    let keys = [
        normalized(&strip_verbatim(&p.to_string_lossy())),
        folder_key(p),
    ];
    keys.iter().any(|n| {
        if EXACT_SYSTEM_DIRS.contains(&n.as_str()) {
            return true;
        }
        if !drive_prefix(n) {
            return false;
        }
        // `c:` (what `normalized` makes of `C:\`), `c:/`, `c:/users`, `c:/programdata`.
        match n.get(2..) {
            None | Some("" | "/") => true,
            Some(rest) => rest
                .strip_prefix('/')
                .is_some_and(|r| WINDOWS_EXACT_SYSTEM_DIRS.contains(&r)),
        }
    })
}

/// Whether `p` lies below `data_root` as written (no `..` component, compared [`normalized`]):
/// the data root is the service's own, so the system-folder rule does not apply under it even
/// when the root itself is in a system tree (an archive install in `C:\Program Files`, macOS's
/// `/usr/local/var/...`). The protected folders under it are checked apart, canonically.
fn under_data_root(p: &Path, data_root: &Path) -> bool {
    !data_root.as_os_str().is_empty()
        && !p
            .components()
            .any(|c| matches!(c, std::path::Component::ParentDir))
        && normalized(&p.to_string_lossy())
            .starts_with(&format!("{}/", normalized(&data_root.to_string_lossy())))
}

/// The checks of a folder setting the web UI changes (the Config page's folders, the dataset,
/// review and training folders), on top of [`validate_dir_setting`] / the browse checks: outside
/// the data root ([`under_data_root`], the same test as [`validate_dir_setting`]), not a system
/// folder ([`is_system_dir`], which also matches drive roots, `C:\Users`, `C:\ProgramData`,
/// `/home`, ... exactly); anywhere, not a protected folder of the data root, nor a folder holding
/// or inside one ([`protected_conflict`]; so not the data root itself). `key` names the setting.
/// Only for a value that changes: a config file already holding such a value still loads (with a
/// start warning, [`protected_dir_warnings`]); what would delete in it is refused instead.
pub fn check_folder_edit(key: &str, dir: &Path, data_root: &Path) -> Result<()> {
    if !under_data_root(dir, data_root) && is_system_dir(dir) {
        anyhow::bail!(
            "{key}: {} is a system folder or holds other accounts' or programs' files; choose a \
             folder of your own (a folder inside it is fine, for example {})",
            dir.display(),
            dir.join("blue-onyx-prism").display()
        );
    }
    if let Some(p) = protected_conflict(dir, data_root) {
        anyhow::bail!(
            "{key}: {} is, holds or lies inside {}, which keeps the service's secrets or the \
             programs it runs; choose another folder (for example {})",
            dir.display(),
            p.display(),
            data_root.join("data").display()
        );
    }
    Ok(())
}

/// The check of a folder the service only writes results into (a review export, an import's frames,
/// a trained model, a benchmark report): not a protected folder of the data root, nor inside one
/// ([`inside_protected`], through a link too). Weaker than [`check_folder_edit`] on purpose: a
/// folder that holds the data root (a drive, `Downloads`) is a fine place for a report. `key` names
/// the field. Give it the folder as resolved by the browse checks.
pub fn check_output_folder(key: &str, dir: &Path, data_root: &Path) -> Result<()> {
    if let Some(p) = inside_protected(dir, data_root) {
        anyhow::bail!(
            "{key}: {} is inside {}, which keeps the service's secrets or the programs it runs; \
             choose another folder (for example {})",
            dir.display(),
            p.display(),
            data_root.join("data").display()
        );
    }
    Ok(())
}

/// The folder settings of `config` that a web edit would refuse ([`check_folder_edit`]), as
/// start warnings: the service runs with them; retention does not prune a saved-image folder that
/// is, holds or lies inside a protected folder ([`protected_conflict`]) until it is changed (in a
/// system folder it deletes only the images the service saved). Also a `training.dir` that
/// exists and lets other accounts write in it ([`crate::private_dir::open_to_others`]: Windows'
/// DACL, Unix `o+w`), which the Train tab would refuse. `download_dir` is the data root and is never checked; `models_dir` may
/// lie outside the data root (Docker's `/app/models`).
pub fn protected_dir_warnings(config: &Config) -> Vec<String> {
    protected_dir_warnings_with(config, &crate::private_dir::open_to_others)
}

/// [`protected_dir_warnings`] with the training folder's permission check passed in (tests fake
/// it; the real one is [`crate::private_dir::open_to_others`]).
pub fn protected_dir_warnings_with(
    config: &Config,
    openness: &dyn Fn(&Path) -> Result<crate::private_dir::Openness>,
) -> Vec<String> {
    let root = config.data_root();
    let mut dirs: Vec<(&str, PathBuf)> = Vec::new();
    if let Some(p) = &config.save_image_path {
        dirs.push(("save_image_path", crate::resolve_path(p)));
    }
    if let Some(p) = &config.log_path {
        dirs.push(("log_path", crate::resolve_path(p)));
    }
    if let Some(p) = config.cache_dir_path() {
        dirs.push(("cache_dir", p));
    }
    dirs.push(("models_dir", config.data_path(&config.models_dir)));
    if config.collect.dir.is_some() {
        dirs.push(("collect.dir", config.collect.resolved_dir(&root)));
    }
    if config.collect.review_dir.is_some() {
        dirs.push((
            "collect.review_dir",
            config.collect.resolved_review_dir(&root),
        ));
    }
    let training = config
        .training
        .dir
        .is_some()
        .then(|| config.training.dir_in(&root));
    if let Some(t) = &training {
        dirs.push(("training.dir", t.clone()));
    }
    let mut out: Vec<String> = dirs
        .into_iter()
        .filter_map(|(key, dir)| {
            check_folder_edit(key, &dir, &root).err().map(|e| {
                // Retention's gate is the protected folders only (`retention::refused_folder`,
                // saved images); the dataset prune touches only the collector's own day folders.
                if key == "save_image_path" && protected_conflict(&dir, &root).is_some() {
                    format!(
                        "{e:#}. The service runs with it, but retention prunes nothing there \
                         until it is changed (Config page, or the config file)"
                    )
                } else if key == "save_image_path" {
                    format!(
                        "{e:#}. The service runs with it; retention there deletes only the \
                         images the service saved (Config page, or the config file, to change it)"
                    )
                } else {
                    format!(
                        "{e:#}. The service runs with it; set {key} to a folder of its own \
                         (Config page, or the config file)"
                    )
                }
            })
        })
        .collect();
    if let Some(t) = training.filter(|t| t.is_dir())
        && let Ok(crate::private_dir::Openness::OpenTo(who)) = openness(&t)
    {
        out.push(format!(
            "training.dir: {} lets {} write in it, and the service runs the models and scripts \
             it finds there; remove their write permission (Properties, Security) or choose \
             another folder on the Train tab",
            t.display(),
            who.join(", ")
        ));
    }
    out
}

/// Whether `p` (absolute, either platform's spelling) is one of the system directories or
/// inside one (see `SYSTEM_DIRS`, `WINDOWS_SYSTEM_DIRS`), or exactly one of the folders that
/// hold every user's or program's data ([`EXACT_SYSTEM_DIRS`]: `/`, `/home`, a drive root,
/// `C:\Users`, ...; folders below those stay allowed). The rule of web edits
/// ([`check_folder_edit`]); [`validate_dir_setting`], which a config file passes at load, uses
/// only the first part ([`is_system_tree`]), so a config file holding `D:\` still loads.
pub fn is_system_dir(p: &Path) -> bool {
    is_system_tree(p) || is_exact_system_dir(p)
}

/// Whether `p` (absolute, either platform's spelling) is one of the system directories or
/// inside one (see `SYSTEM_DIRS`, `WINDOWS_SYSTEM_DIRS`).
fn is_system_tree(p: &Path) -> bool {
    let n = normalized(&p.to_string_lossy());
    let under = |dir: &str| n == dir || n.starts_with(&format!("{dir}/"));
    if SYSTEM_DIRS.iter().any(|d| under(d)) {
        return true;
    }
    // `c:/windows`, `c:/program files`, `c:/program files (x86)`.
    let Some(rest) = n
        .get(3..)
        .filter(|_| drive_prefix(&n) && n.as_bytes().get(2) == Some(&b'/'))
    else {
        return false;
    };
    WINDOWS_SYSTEM_DIRS.iter().any(|d| {
        rest == *d
            || rest.starts_with(&format!("{d}/"))
            || (*d == "program files" && rest.starts_with(d))
    })
}

/// Validate a directory setting typed into the Config page (`key` is one of
/// [`DIR_SETTINGS`]): `Ok(None)` for an empty value (an error for a required one),
/// [`check_path_syntax`], relative paths resolved under `data_root`, a path that is not under
/// the data root must not be a system directory or inside one ([`is_system_tree`]), and a path
/// that exists must be a directory. Returns the path to store (absolute). A config file passes
/// this at load; a web edit of a folder also passes [`check_folder_edit`] (stricter).
pub fn validate_dir_setting(key: &str, raw: &str, data_root: &Path) -> Result<Option<PathBuf>> {
    use anyhow::bail;
    let raw = raw.trim();
    let raw = ['"', '\'']
        .iter()
        .find(|q| raw.len() >= 2 && raw.starts_with(**q) && raw.ends_with(**q))
        .map_or(raw, |_| raw.get(1..raw.len() - 1).unwrap_or(raw).trim());
    if raw.is_empty() {
        if REQUIRED_DIR_SETTINGS.contains(&key) {
            bail!("{key}: must not be empty");
        }
        return Ok(None);
    }
    if !has_verbatim_prefix(raw) && has_unc_prefix(raw) {
        // A network share picked in the native dialog arrives as `\\server\share\...`: the
        // service (often LocalService) may not reach it, and its paths are not checked here.
        bail!(
            "{key}: UNC paths (\\\\server\\share) are not accepted for a folder setting; map the \
             share to a drive letter (for example Z:, in File Explorer: This PC, Map network \
             drive) and choose the folder on that drive instead (a drive mapped in your \
             session is not visible to the installed service: use a local folder for it)"
        );
    }
    check_path_syntax(key, raw)?;
    let resolved = if is_absolute_path_text(raw) {
        PathBuf::from(raw)
    } else {
        data_root.join(raw)
    };
    if !under_data_root(&resolved, data_root) && is_system_tree(&resolved) {
        bail!(
            "{key}: {} is a system directory; choose a folder of your own (for example under {})",
            resolved.display(),
            data_root.display()
        );
    }
    if resolved.exists() && !resolved.is_dir() {
        bail!(
            "{key}: {} is not a folder; choose the folder itself, not a file in it",
            resolved.display()
        );
    }
    Ok(Some(resolved))
}
