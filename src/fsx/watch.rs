//! What was synced and renamed, in order, for the tests that check an order. Process-wide, because an
//! install runs on the download thread; a test asks for its own folder ([`under`]).

use crate::sync::LockExt as _;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// A file of this name, also as a `.partial`, does not reach the disk: it is full.
pub(crate) const DISK_FULL: &str = "disk-full.onnx";

static SEEN: Mutex<Vec<(&'static str, PathBuf)>> = Mutex::new(Vec::new());

pub(super) fn add(what: &'static str, path: &Path) -> std::io::Result<()> {
    SEEN.lock_recover().push((what, path.to_path_buf()));
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    if what == "sync" && name.starts_with(DISK_FULL) {
        return Err(std::io::ErrorKind::StorageFull.into());
    }
    Ok(())
}

/// What happened under `root` so far: `sync a/b`, `rename a/b` (the new name), `folder a`.
pub(crate) fn under(root: &Path) -> Vec<String> {
    let seen = SEEN.lock_recover();
    seen.iter()
        .filter_map(|(what, p)| {
            let p = p.strip_prefix(root).ok()?;
            Some(format!("{what} {}", p.to_string_lossy().replace('\\', "/")))
        })
        .collect()
}
