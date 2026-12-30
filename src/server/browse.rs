//! `GET /v1/fs/browse`: a read-only, server-side file browser for the Config page's
//! "Add a model by path" form, the Import tab and the Collect tab's
//! folder picker (`kind=folder`: folders only). Lists folders plus model
//! (`.onnx`/`.xml`), classes (`.yaml`/`.yml`) or, for the import picker only (`kind=video`),
//! video (`.mp4`/`.mkv`/`.avi`/`.mov`) files, and only inside the roots the page offers ([`roots`]: the
//! data root, the models and download directories, the user's home and, on Windows, the
//! drives), so the unauthenticated page discloses as little as possible (SV-10). A path is
//! canonicalized first, so a symlink that leaves every root is refused like any other outside
//! path.
//!
//! [`allowed_path`] is the check for the paths the forms submit ("Add a model by path", the
//! footage import): inside a root as above, or a path the native file dialog of
//! [`super::pick`] returned in the last hour, or anything under it (canonicalized too, so a
//! symlink out of a picked folder is still refused). A pick is trusted because the person at
//! the server's own screen chose it, in a dialog only a loopback peer can open; that lets a
//! folder on another volume or share be used without widening the roots. The listing itself
//! ([`list`]) never trusts picks: it stays inside the roots (SV-10 unchanged).

use super::AppState;
use super::answer::Refused;
use super::form::Params;
use crate::config::Config;
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Entries returned at most.
const MAX_ENTRIES: usize = 2000;

#[derive(Debug, Deserialize)]
pub(super) struct BrowseQuery {
    path: Option<String>,
    kind: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Model,
    Classes,
    /// The footage import's picker: videos (folders of images are picked as folders).
    Video,
    /// The Collect tab's folder picker: folders only, no files.
    Folder,
}

impl Kind {
    fn parse(s: Option<&str>) -> Option<Kind> {
        match s.map(str::trim) {
            None | Some("") | Some("model") => Some(Kind::Model),
            Some("classes") => Some(Kind::Classes),
            Some("video") => Some(Kind::Video),
            Some("folder") => Some(Kind::Folder),
            _ => None,
        }
    }

    fn accepts(self, name: &str) -> bool {
        let ext = Path::new(name)
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match self {
            Kind::Model => ext == "onnx" || ext == "xml",
            Kind::Classes => ext == "yaml" || ext == "yml",
            Kind::Video => crate::training::import::source::VIDEO_EXTS.contains(&ext.as_str()),
            Kind::Folder => false,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Root {
    label: String,
    path: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Entry {
    name: String,
    path: String,
    dir: bool,
    size: Option<u64>,
    size_text: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Listing {
    path: String,
    parent: Option<String>,
    selected: Option<String>,
    roots: Vec<Root>,
    entries: Vec<Entry>,
    truncated: bool,
}

/// `GET /v1/fs/browse`. The listing (`read_dir` + `metadata` per entry, up to
/// [`MAX_ENTRIES`]) and the root probing (every drive letter on Windows) can block for seconds
/// on a slow or disconnected drive, so they run on the blocking pool, never on one of the two
/// runtime threads that serve detections (SV-07).
pub(super) async fn browse(
    State(state): State<Arc<AppState>>,
    Params(q): Params<BrowseQuery>,
) -> Response {
    super::blocking(move || {
        let cfg = state.config_read().clone();
        match list(&cfg, q.path.as_deref(), q.kind.as_deref()) {
            Ok(l) => Json(l).into_response(),
            Err(e) => e.into_response(),
        }
    })
    .await
}

/// `s` without the Windows `\\?\` verbatim prefix (`\\?\UNC\server\share` is
/// `\\server\share`): canonical paths carry it; dialogs, the folder settings and the forms do not.
/// The one spelling [`display`], [`plain`] and [`super::pick`] compare and show; the same function
/// the folder rules use ([`crate::config::strip_verbatim`]).
pub(super) use crate::config::strip_verbatim;

/// Display form of a path: canonical, without the Windows `\\?\` verbatim prefix
/// ([`strip_verbatim`]); lossy for a name that is not valid Unicode (it is only shown).
fn display(p: &Path) -> String {
    let s = p.to_string_lossy();
    #[cfg(windows)]
    {
        strip_verbatim(&s)
    }
    #[cfg(not(windows))]
    {
        s.into_owned()
    }
}

fn human_size(n: u64) -> String {
    const UNITS: [&str; 4] = ["KB", "MB", "GB", "TB"];
    if n < 1024 {
        return format!("{n} B");
    }
    let mut v = n as f64 / 1024.0;
    let mut i = 0;
    while v >= 1024.0 && i + 1 < UNITS.len() {
        v /= 1024.0;
        i += 1;
    }
    format!("{v:.1} {}", UNITS.get(i).copied().unwrap_or_default())
}

/// The browsable roots (label, canonical path), which are also the only places a listing or
/// an added model may come from.
fn roots(cfg: &Config) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let mut add = |label: &str, p: PathBuf| {
        if let Ok(c) = p.canonicalize()
            && !out.iter().any(|(_, r)| *r == c)
        {
            out.push((label.to_string(), c));
        }
    };
    add("Data root", cfg.data_root());
    let models = cfg.data_path(&cfg.models_dir);
    if models.is_dir() {
        add("Models", models);
    }
    if let Some(d) = &cfg.download_dir {
        add("Downloads", crate::resolve_path(d));
    }
    for var in ["HOME", "USERPROFILE"] {
        if let Some(h) = std::env::var_os(var).map(PathBuf::from)
            && h.is_dir()
        {
            add("Home", h);
            break;
        }
    }
    #[cfg(windows)]
    for letter in b'A'..=b'Z' {
        let d = PathBuf::from(format!("{}:\\", letter as char));
        if d.is_dir() {
            add(&format!("{}:\\", letter as char), d);
        }
    }
    #[cfg(unix)]
    for v in mounted_volumes() {
        let label = v
            .file_name()
            .map_or_else(|| display(&v), |n| n.to_string_lossy().into_owned());
        add(&label, v);
    }
    out
}

/// The folders where an external drive is mounted, the Unix twin of the Windows drive letters:
/// macOS `/Volumes/*`, Linux `/media/*`, `/media/<user>/*`, `/run/media/<user>/*` and `/mnt/*`.
#[cfg(unix)]
fn mounted_volumes() -> Vec<PathBuf> {
    let (bases, depth): (&[&str], usize) = if cfg!(target_os = "macos") {
        (&["/Volumes"], 1)
    } else {
        (&["/media", "/run/media", "/mnt"], 2)
    };
    let mut out = Vec::new();
    for base in bases {
        mount_points_under(Path::new(base), depth, &mut out);
    }
    out
}

/// The mount points among the folders under `base`, looking `depth` levels down past folders
/// that are not one. A mount point is a real folder (no symlink: `/Volumes/Macintosh HD` links to
/// `/`, which would make every path browsable) on another device than the folder holding it, so
/// an empty `/mnt/x` or a plain folder adds nothing.
#[cfg(unix)]
fn mount_points_under(base: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    use std::os::unix::fs::MetadataExt as _;
    let (Ok(parent), Ok(rd)) = (std::fs::symlink_metadata(base), std::fs::read_dir(base)) else {
        return;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let Ok(m) = std::fs::symlink_metadata(&p) else {
            continue;
        };
        if !m.file_type().is_dir() {
            continue;
        }
        if m.dev() != parent.dev() {
            out.push(p);
        } else if depth > 1 {
            mount_points_under(&p, depth - 1, out);
        }
    }
}

fn root_views(roots: &[(String, PathBuf)]) -> Vec<Root> {
    roots
        .iter()
        .map(|(label, p)| Root {
            label: label.clone(),
            path: display(p),
        })
        .collect()
}

/// Lexically inside one of `roots` (the canonical roots, or the data root as configured).
/// Compared without the Windows verbatim prefix: a canonical root carries `\\?\`, a path the
/// client sent (or the configured data root) does not, and `Path::starts_with` treats the
/// prefix as a component of its own.
fn inside_any(p: &Path, roots: &[(String, PathBuf)], cfg: &Config) -> bool {
    let p = PathBuf::from(display(p));
    roots.iter().any(|(_, r)| p.starts_with(display(r))) || p.starts_with(display(&cfg.data_root()))
}

/// The rest of a UNC path (`\\\\server\\share...` or `//server/share...`) after its leading
/// separators; `None` for anything else, including the verbatim (`\\\\?\\`) and device
/// (`\\\\.\\`) namespaces.
fn unc_rest(raw: &str) -> Option<&str> {
    let rest = raw.strip_prefix(r"\\").or_else(|| raw.strip_prefix("//"))?;
    let mut chars = rest.chars();
    let first = chars.next()?;
    let second = chars.next();
    if matches!(first, '?' | '.') && matches!(second, None | Some('\\' | '/')) {
        return None;
    }
    if matches!(first, '\\' | '/') {
        return None;
    }
    Some(rest)
}

/// The canonical path of `raw` (quotes trimmed; relative to the data root) when it exists
/// and lies inside one of [`roots`] or, for the forms, is covered by a native pick
/// ([`super::pick::picked_covers`]; a picked UNC share passes the syntax check too); 400 for
/// bad syntax, 404 when it does not exist inside a root or pick, 403 otherwise (including a
/// symlink whose target leaves every root and pick). Error messages repeat what the client
/// sent, not the resolved path.
pub(super) fn allowed_path(cfg: &Config, raw: &str) -> Result<PathBuf, Refused> {
    resolve(cfg, raw, true)
}

/// [`allowed_path`] for a path a form saves for later (a model typed into the Config page's
/// models JSON whose download has not happened yet): also accepted when it does not exist,
/// provided it lies inside one of [`roots`] (or a native pick) and its deepest existing
/// ancestor, canonicalized, does too or is free of symlinks (so a symlinked folder cannot
/// lead out of the roots).
/// Returns the canonical path when it exists, else the resolved one.
pub(super) fn allowed_or_missing_inside_roots(cfg: &Config, raw: &str) -> Result<PathBuf, Refused> {
    match allowed_path(cfg, raw) {
        Err(e) if e.status() == StatusCode::NOT_FOUND => {}
        other => return other,
    }
    // `allowed_path` answers 404 only after the lexical check passed.
    let raw = raw.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    let start = cfg.data_path(Path::new(raw));
    let roots = roots(cfg);
    let mut ancestor = start.parent();
    while let Some(a) = ancestor {
        if let Ok(canon) = a.canonicalize() {
            // No symlink on the way (a data root not created yet): the lexical check holds.
            let plain = Path::new(&display(&canon)) == a;
            if plain || inside_any(&canon, &roots, cfg) || super::pick::picked_covers(&canon) {
                return Ok(start);
            }
            break;
        }
        ancestor = a.parent();
    }
    Err(Refused::new(
        StatusCode::FORBIDDEN,
        format!("{raw} leads outside the browsable folders"),
    ))
}

/// [`allowed_path`], trusting native picks only when `trust_picked` (never for [`list`]).
fn resolve(cfg: &Config, raw: &str, trust_picked: bool) -> Result<PathBuf, Refused> {
    let raw = raw.trim().trim_matches(|c| c == '"' || c == '\'').trim();
    let picked = |p: &Path| trust_picked && super::pick::picked_covers(p);
    crate::config::check_path_syntax("path", raw)
        .or_else(|e| match unc_rest(raw) {
            // A share the person at the server's screen picked: the other checks still apply.
            Some(rest) if picked(Path::new(raw)) => crate::config::check_path_syntax("path", rest),
            _ => Err(e),
        })
        .map_err(|e| Refused::new(StatusCode::BAD_REQUEST, e.to_string()))?;
    let roots = roots(cfg);
    let start = cfg.data_path(Path::new(raw));
    let outside = || {
        Refused::new(
            StatusCode::FORBIDDEN,
            format!(
                "{raw} is outside the browsable folders ({}). Pick it with Browse... on this \
                 computer's screen to use it anyway.",
                roots
                    .iter()
                    .map(|(_, r)| display(r))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    };
    if !inside_any(&start, &roots, cfg) && !picked(&start) {
        return Err(outside());
    }
    if in_auth(cfg, &start) {
        return Err(secrets(raw));
    }
    let canon = start.canonicalize().map_err(|e| io_error(raw, &e))?;
    if !inside_any(&canon, &roots, cfg) && !picked(&canon) {
        return Err(outside());
    }
    // Also through a link, a junction or a native pick.
    if in_auth(cfg, &canon) {
        return Err(secrets(raw));
    }
    // Windows: `C:\x`, not the verbatim `\\?\C:\x` of `canonicalize` (the folder settings
    // refuse verbatim paths, and the forms store and show what this returns).
    Ok(plain(&canon))
}

/// Whether `p` is `<data root>/auth` or inside it (the service's secrets: accounts, sessions, the
/// API token, the HTTPS key; [`crate::private_dir`]), compared canonically where it exists
/// ([`crate::config::inside_protected`]). Never listed, never accepted by [`allowed_path`].
fn in_auth(cfg: &Config, p: &Path) -> bool {
    let root = cfg.data_root();
    crate::config::inside_protected(p, &root).is_some_and(|d| d == crate::private_dir::path(&root))
}

/// The refusal of a path inside `<data root>/auth`; `shown` is what the client sent.
fn secrets(shown: &str) -> Refused {
    Refused::new(
        StatusCode::FORBIDDEN,
        format!(
            "{shown} is inside the folder of the service's secrets (auth), which is never browsed \
             or used by a form"
        ),
    )
}

/// `p` without the Windows verbatim prefix ([`strip_verbatim`]); unchanged elsewhere, so a name
/// that is not valid UTF-8 (Linux allows any bytes) stays the folder it names rather than a lossy
/// spelling with U+FFFD that does not exist (extra [16]). [`super::pick`] compares its picks in
/// this form too.
pub(super) fn plain(p: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        // Only a path that is valid Unicode is rewritten; any other stays as it is.
        p.to_str()
            .map_or_else(|| p.to_path_buf(), |s| PathBuf::from(strip_verbatim(s)))
    }
    #[cfg(not(windows))]
    {
        p.to_path_buf()
    }
}

/// `shown` is what the client asked for (never a path the server resolved).
fn io_error(shown: &str, e: &std::io::Error) -> Refused {
    match e.kind() {
        std::io::ErrorKind::NotFound => {
            Refused::new(StatusCode::NOT_FOUND, format!("not found: {shown}"))
        }
        std::io::ErrorKind::PermissionDenied => {
            Refused::new(StatusCode::FORBIDDEN, format!("permission denied: {shown}"))
        }
        _ => Refused::new(
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("cannot read {shown}: {}", e.kind()),
        ),
    }
}

/// The pure listing behind the endpoint.
pub(super) fn list(
    cfg: &Config,
    path: Option<&str>,
    kind: Option<&str>,
) -> Result<Listing, Refused> {
    let kind = Kind::parse(kind).ok_or_else(|| {
        Refused::new(
            StatusCode::BAD_REQUEST,
            "unknown kind (use model, classes, video or folder)".to_string(),
        )
    })?;
    let raw = path
        .map(|p| p.trim().trim_matches(|c| c == '"' || c == '\'').trim())
        .unwrap_or("");
    let canon = if raw.is_empty() {
        let m = cfg.data_path(&cfg.models_dir);
        let start = if m.is_dir() { m } else { cfg.data_root() };
        start
            .canonicalize()
            .map_err(|e| io_error(&display(&start), &e))?
    } else {
        resolve(cfg, raw, false)?
    };
    let (dir, selected) = if canon.is_dir() {
        (canon, None)
    } else {
        let sel = canon.file_name().map(|n| n.to_string_lossy().into_owned());
        match canon.parent() {
            Some(p) => (p.to_path_buf(), sel),
            None => (canon, None),
        }
    };
    let shown = if raw.is_empty() {
        display(&dir)
    } else {
        raw.to_string()
    };
    let rd = std::fs::read_dir(&dir).map_err(|e| io_error(&shown, &e))?;
    let mut dirs: Vec<Entry> = Vec::new();
    let mut files: Vec<Entry> = Vec::new();
    let mut truncated = false;
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') {
            continue;
        }
        let Ok(meta) = std::fs::metadata(item.path()) else {
            continue;
        };
        // `auth` itself, or a link leading into it (only those are resolved: cheap per entry).
        let linked = item.file_type().is_ok_and(|t| t.is_symlink());
        if (linked || name.eq_ignore_ascii_case(crate::private_dir::DIR_NAME))
            && in_auth(cfg, &item.path())
        {
            continue;
        }
        let is_dir = meta.is_dir();
        if !is_dir && !(meta.is_file() && kind.accepts(&name)) {
            continue;
        }
        if dirs.len() + files.len() >= MAX_ENTRIES {
            truncated = true;
            break;
        }
        let e = Entry {
            path: display(&item.path()),
            dir: is_dir,
            size: (!is_dir).then_some(meta.len()),
            size_text: if is_dir {
                String::new()
            } else {
                human_size(meta.len())
            },
            name,
        };
        if is_dir { &mut dirs } else { &mut files }.push(e);
    }
    let key = |e: &Entry| e.name.to_lowercase();
    dirs.sort_by_key(key);
    files.sort_by_key(key);
    dirs.extend(files);
    Ok(Listing {
        path: display(&dir),
        parent: dir.parent().map(display),
        selected,
        roots: root_views(&roots(cfg)),
        entries: dirs,
        truncated,
    })
}

#[cfg(test)]
mod tests;
