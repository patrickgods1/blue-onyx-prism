//! The manifest of an install (`.installed.json`): written with the sizes of its files, read back, and
//! what it answers: whether an install is whole ([`is_installed`], [`install_damage`]), whether a
//! folder is ours alone ([`exclusively_ours`]) and whether a model file, downloaded or exported, is ours
//! or the user's own ([`is_own_model`], [`is_ours`]), with what is said of one that is not
//! ([`not_ours_in_the_way`], [`not_ours_text`]).

use super::*;

/// Manifest written into a completed install directory.
pub const MANIFEST_FILE: &str = ".installed.json";

/// `.installed.json`: what was installed into a directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manifest {
    pub id: String,
    pub version: String,
    /// SHA-256 of every downloaded part, in catalog order (empty for local archives).
    pub sha256: Vec<String>,
    /// Installed files, relative to the directory.
    pub files: Vec<String>,
}

/// Manifest location for `resource` installed in `dir`: `<dir>/.installed.json` for runtimes
/// (their directory is exclusive), `<dir>/.<model>.installed.json` for model files (a models
/// directory holds many).
pub fn manifest_path(resource: &Resource, dir: &Path) -> PathBuf {
    match resource.model_name() {
        Some(name) => dir.join(format!(".{name}{MANIFEST_FILE}")),
        None => dir.join(MANIFEST_FILE),
    }
}

/// Read a manifest file; None when absent or unreadable.
pub fn read_manifest(path: &Path) -> Option<Manifest> {
    serde_json::from_slice(&std::fs::read(path).ok()?).ok()
}

/// The manifest file as [`write_manifest`] writes it: a [`Manifest`] plus the size of every
/// installed file and the merge flag. Apart so they stay this module's detail; absent in older
/// files.
#[derive(Serialize)]
struct WrittenManifest<'a> {
    #[serde(flatten)]
    manifest: &'a Manifest,
    sizes: BTreeMap<&'a str, u64>,
    /// The install was merged file by file into a directory that was there before
    /// ([`mark_merged`]): that directory is never ours to replace ([`exclusively_ours`]).
    /// Written only when true.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    merged: bool,
}

/// The merge flag of a manifest ([`WrittenManifest::merged`]); absent = false.
#[derive(Deserialize)]
struct MergedFlag {
    #[serde(default)]
    merged: bool,
}

/// Top-level names that do not make a directory anyone else's: folder metadata the file managers
/// write (Finder, Explorer) and Python's bytecode cache. All rebuilt on demand, so replacing the
/// directory loses nothing a user made. Compared ASCII case-insensitively.
const REBUILDABLE_NAMES: &[&str] = &[".DS_Store", "Thumbs.db", "desktop.ini", "__pycache__"];

/// The file sizes of a manifest ([`WrittenManifest`]).
#[derive(Deserialize)]
struct RecordedSizes {
    #[serde(default)]
    sizes: BTreeMap<String, u64>,
}

/// Write `m` for the files as they are in `dir`, with their sizes: the last step of every install, a
/// download's and an export's. The caller has synced the files; their names in `dir` are synced here
/// before the manifest is written, so that after a power cut it never vouches for what is not there.
pub(crate) fn write_manifest(path: &Path, m: &Manifest, dir: &Path) -> Result<()> {
    write_manifest_as(path, m, dir, false)
}

/// Mark the install in `dir` (its `.installed.json`) as merged into a directory that already held
/// other files ([`WrittenManifest::merged`]). Called on the staging directory right before the
/// merge, so the flag arrives with the files. Nothing when `dir` has no readable manifest.
pub(super) fn mark_merged(dir: &Path) -> Result<()> {
    let path = dir.join(MANIFEST_FILE);
    match read_manifest(&path) {
        Some(m) => write_manifest_as(&path, &m, dir, true),
        None => Ok(()),
    }
}

/// The manifest at `path` says its install was merged ([`mark_merged`]).
pub(super) fn is_merged(path: &Path) -> bool {
    std::fs::read(path)
        .ok()
        .and_then(|b| serde_json::from_slice::<MergedFlag>(&b).ok())
        .is_some_and(|f| f.merged)
}

/// `dir` holds our install of resource `id` and nothing else, so replacing the whole directory
/// (rename aside, rename the new one in, delete the old) loses nothing (audit 2026-11, QA-025).
/// True only when its `.installed.json` names `id`, does not say the install was merged into a
/// directory that was there before ([`mark_merged`]: a user `--dir` / `--dest`, a legacy flat
/// `onnxruntime/`), and every top-level entry is the manifest (or its temp file), the first
/// component of a file the manifest lists, the `.partial` of a listed file, or one of
/// [`REBUILDABLE_NAMES`]. The content check covers manifests written before the flag. An
/// unreadable directory is not proven ours. Only the top level is looked at: one `read_dir`,
/// cheap enough for every Resources card.
pub fn exclusively_ours(dir: &Path, id: &str) -> bool {
    let path = dir.join(MANIFEST_FILE);
    let Some(m) = read_manifest(&path).filter(|m| m.id == id) else {
        return false;
    };
    if is_merged(&path) {
        return false;
    }
    let listed: HashSet<&std::ffi::OsStr> = m
        .files
        .iter()
        .filter_map(|f| match Path::new(f).components().next() {
            Some(std::path::Component::Normal(first)) => Some(first),
            _ => None,
        })
        .collect();
    let temp = format!("{MANIFEST_FILE}.tmp");
    let Ok(mut rd) = std::fs::read_dir(dir) else {
        return false;
    };
    rd.all(|e| {
        let Ok(e) = e else {
            return false;
        };
        let name = e.file_name();
        let text = name.to_string_lossy();
        text == MANIFEST_FILE
            || text == temp.as_str()
            || listed.contains(name.as_os_str())
            || text
                .strip_suffix(".partial")
                .is_some_and(|f| listed.contains(std::ffi::OsStr::new(f)))
            || REBUILDABLE_NAMES
                .iter()
                .any(|n| n.eq_ignore_ascii_case(&text))
    })
}

/// [`write_manifest`] with the merge flag. It fails only when the manifest is not in place.
pub(super) fn write_manifest_as(path: &Path, m: &Manifest, dir: &Path, merged: bool) -> Result<()> {
    let sizes = m
        .files
        .iter()
        .filter_map(|f| {
            let meta = std::fs::metadata(dir.join(f)).ok()?;
            meta.is_file().then_some((f.as_str(), meta.len()))
        })
        .collect();
    let written = WrittenManifest {
        manifest: m,
        sizes,
        merged,
    };
    let tmp = path.with_extension("json.tmp");
    let bytes = serde_json::to_vec_pretty(&written)?;
    crate::fsx::sync_dir(dir);
    crate::private_dir::nofollow::create_new(&tmp)
        .and_then(|mut f| f.write_all(&bytes))
        .and_then(|()| crate::fsx::sync_written(&tmp))
        .and_then(|()| crate::fsx::rename_waiting(&tmp, path))
        .inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
        .with_context(|| format!("writing {}", path.display()))?;
    crate::fsx::sync_dir(dir);
    Ok(())
}

/// What is wrong with the install of the manifest at `manifest` in `dir`: the first listed file
/// that is gone, or that has another size than the one recorded, in words; None when nothing is
/// (also without a readable manifest, and for a manifest that lists no files). Only sizes: one
/// `stat` per file, cheap enough for every status page. An older manifest has no sizes, so its
/// files only have to exist.
pub fn install_damage(manifest: &Path, dir: &Path) -> Option<String> {
    let bytes = std::fs::read(manifest).ok()?;
    let m: Manifest = serde_json::from_slice(&bytes).ok()?;
    let sizes = serde_json::from_slice::<RecordedSizes>(&bytes)
        .map(|r| r.sizes)
        .unwrap_or_default();
    m.files.iter().find_map(|f| {
        // Follows a link: one whose target went is as useless as a file that went.
        let Ok(meta) = std::fs::metadata(dir.join(f)) else {
            return Some(format!("{f} is missing"));
        };
        let want = sizes.get(f).copied()?;
        (meta.is_file() && meta.len() != want)
            .then(|| format!("{f} has {} bytes, {want} bytes were installed", meta.len()))
    })
}

/// The name of the model file of `res` and its pinned size. An export has none: its parts are the
/// weights it is made from.
pub(crate) fn model_file(res: &Resource) -> Option<(String, Option<u64>)> {
    if res.kind == ResourceKind::ExportModel {
        return super::super::catalog::export_files(res).map(|(onnx, _)| (onnx, None));
    }
    let part = res.parts.first()?;
    Some((part.file_name.to_string(), Some(part.size)))
}

/// Our manifest of the model `res` in `dir`, and the sizes it records.
fn recorded(res: &Resource, dir: &Path) -> Option<(Manifest, BTreeMap<String, u64>)> {
    let bytes = std::fs::read(manifest_path(res, dir)).ok()?;
    let m: Manifest = serde_json::from_slice(&bytes).ok()?;
    let sizes = serde_json::from_slice::<RecordedSizes>(&bytes).ok()?.sizes;
    (m.id == res.id).then_some((m, sizes))
}

/// Whether our manifest of `res` is in `dir` but records no size of its `file` (a download before 0.3.0,
/// an export before 0.3.1): only the hash then tells whose the file is.
pub(crate) fn only_hash_tells(res: &Resource, dir: &Path, file: &str) -> bool {
    recorded(res, dir).is_some_and(|(_, sizes)| !sizes.contains_key(file))
}

/// The version of the model `res` that `file`, its model file in `dir`, was downloaded or exported as:
/// our manifest names it and `file` has the size it records, or the pinned one (an update a crash cut
/// off before it wrote the manifest). None for any other file: it is the user's own, such as a
/// model they trained and saved under that name. So is one whose manifest has no sizes (of a download
/// before 0.3.0, of an export before 0.3.1): nothing tells the two apart without hashing. Two `stat`s
/// and a small read.
pub(crate) fn downloaded_version(res: &Resource, dir: &Path, file: &Path) -> Option<String> {
    let (name, pinned) = model_file(res)?;
    let len = std::fs::metadata(file).ok()?.len();
    let (m, sizes) = recorded(res, dir)?;
    (pinned == Some(len) || sizes.get(&name) == Some(&len)).then_some(m.version)
}

/// Whether `file` in `dir`, under the name of the model `res`, is the user's own: not empty, not of
/// the pinned size and neither downloaded nor exported by us ([`downloaded_version`]). A cut download
/// looks the same.
pub(crate) fn is_own_model(res: &Resource, dir: &Path, file: &Path) -> bool {
    std::fs::metadata(file).is_ok_and(|m| {
        m.is_file()
            && m.len() > 0
            && model_file(res).is_some_and(|(_, pinned)| pinned != Some(m.len()))
    }) && downloaded_version(res, dir, file).is_none()
}

/// How the files of a model get here, as the texts about them say it: "download" or "export", both the
/// noun and the verb.
pub(crate) fn how(res: &Resource) -> &'static str {
    match res.kind {
        ResourceKind::ExportModel => "export",
        _ => "download",
    }
}

/// Something other than an empty file is at `path`: also a folder, or a link to nothing.
fn in_the_way(path: &Path) -> bool {
    path.symlink_metadata()
        .is_ok_and(|m| !m.is_file() || m.len() > 0)
}

/// What is said when a download or an export of the model `res` would replace, with one of `files` in
/// `dir`, a file that we did not put there ([`is_ours`]); None when nothing is in the way. A provenance
/// file counts with the `.onnx`: it tells of a model trained here.
pub(crate) fn not_ours_in_the_way(
    res: &Resource,
    dir: &Path,
    files: &[&str],
    stop: &AtomicBool,
) -> Result<Option<String>> {
    let class_file = files.iter().any(|f| f.ends_with(".yaml"));
    for name in files {
        let file = dir.join(name);
        if in_the_way(&file) && !is_ours(res, dir, name, stop)? {
            return Ok(Some(not_ours_text(&file, class_file, how(res))));
        }
        let provenance = crate::model::record::provenance_of(&file);
        if name.ends_with(".onnx") && in_the_way(&provenance) {
            return Ok(Some(not_ours_text(&provenance, class_file, how(res))));
        }
    }
    Ok(None)
}

/// What is said when `file` keeps a model from being downloaded or exported (`how`: [`how`]).
/// `class_file`: a class file comes too.
pub(crate) fn not_ours_text(file: &Path, class_file: bool, how: &str) -> String {
    let not = match how {
        "export" => "was not exported here, or was changed since",
        _ => "is not the catalog's file",
    };
    format!(
        "{} {not}, so the {how} stopped. {}",
        file.display(),
        not_ours_advice(file, class_file, how)
    )
}

/// What to do about `file` ([`not_ours_text`]): it and the files of its name that belong to it.
pub(crate) fn not_ours_advice(file: &Path, class_file: bool, how: &str) -> String {
    let name = file.file_name().unwrap_or_default().to_string_lossy();
    let stem = name
        .strip_suffix(".provenance.json")
        .or_else(|| name.rsplit_once('.').map(|(s, _)| s))
        .unwrap_or(&name);
    let there = |ext: &&str| {
        file.with_file_name(format!("{stem}.{ext}"))
            .symlink_metadata()
            .is_ok()
    };
    // The model beside a class file is ours: an earlier export, which has to be made again to be used.
    let only_classes = how == "export" && name.ends_with(".yaml");
    if (only_classes || !there(&"onnx")) && !there(&"xml") {
        // What a deleted model left. The class file counts also when the download brings none: the new
        // model would use it.
        let mut left = vec![format!("{stem}.yaml"), format!("{stem}.provenance.json")];
        left.retain(|f| *f == name || file.with_file_name(f).symlink_metadata().is_ok());
        let class_file = if left.iter().any(|f| f.ends_with(".yaml")) {
            " To go on using your class file, enter its new name as the classes file of the model."
        } else {
            ""
        };
        let left = left.join(" and ");
        return format!("Rename or delete {left}, then {how} again.{class_file}");
    }
    // An OpenVINO model of the name uses the class file too.
    let (exts, copy): (&[&str], bool) = match (there(&"xml"), class_file) {
        (false, _) => (&["onnx", "yaml", "provenance.json"], false),
        (true, true) => (&["onnx", "xml", "bin", "yaml", "provenance.json"], false),
        (true, false) => (&["onnx", "provenance.json"], there(&"yaml")),
    };
    let files: Vec<String> = exts
        .iter()
        .filter(|e| there(e))
        .map(|e| format!("{stem}.{e}"))
        .collect();
    let copy = if copy {
        format!(" Copy {stem}.yaml to that name: {stem}.xml uses it too.")
    } else {
        String::new()
    };
    let broken = match how {
        "export" => "they were left by an interrupted export, delete them",
        _ => "it is a damaged download, delete it",
    };
    format!(
        "If you made or changed it, rename these files to one new name and change the config entry \
         that uses them: {}.{copy} If {broken} and {how} again.",
        files.join(", ")
    )
}

/// Whether `file` in `dir` is one we downloaded or exported for `res`, so that the next one may replace it
/// and Remove delete it: it has the hash our manifest lists for it, or the pinned one (an export has
/// none, so without our manifest it is not ours). By hash, because a model trained again or an edited
/// class file can have the same size. An empty file is nobody's work and counts as ours.
pub(crate) fn is_ours(res: &Resource, dir: &Path, file: &str, stop: &AtomicBool) -> Result<bool> {
    let recorded = read_manifest(&manifest_path(res, dir))
        .filter(|m| m.id == res.id)
        .and_then(|m| {
            let at = m.files.iter().position(|f| f == file)?;
            m.sha256.into_iter().nth(at)
        });
    let path = dir.join(file);
    let len = match std::fs::metadata(&path) {
        Ok(m) if m.is_file() => m.len(),
        _ => return Ok(false),
    };
    let mut parts = res.parts.iter();
    let pinned = parts.find(|p| p.file_name == file && p.size == len);
    if len == 0 || recorded.is_none() && pinned.is_none() {
        return Ok(len == 0);
    }
    let hash = sha256_file_until(&path, stop)?;
    Ok(recorded.is_some_and(|h| h == hash) || pinned.is_some_and(|p| p.sha256 == hash))
}

/// `resource` (this version) is installed in `dir` according to its manifest and every file the
/// manifest lists is intact ([`install_damage`]); for models every file of the catalog must also
/// still exist.
pub fn is_installed(resource: &Resource, dir: &Path) -> bool {
    let path = manifest_path(resource, dir);
    let Some(m) = read_manifest(&path) else {
        return false;
    };
    m.id == resource.id
        && m.version == resource.version
        && (!resource.kind.is_plain_files()
            || resource
                .parts
                .iter()
                .all(|p| dir.join(p.file_name).is_file()))
        && install_damage(&path, dir).is_none()
}
