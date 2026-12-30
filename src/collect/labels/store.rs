//! Label files on the disk: reading them ([`read`], [`revision`], [`read_with_revision`]), the atomic
//! writes under the label write lock (`lock`): [`write()`], [`update`], and [`write_checked`], which
//! replaces a whole file and never loses one it could not read; and whether retention must keep a
//! frame for its label file ([`is_protected`]).

use super::super::layout;
use super::lock::write_lock;
use super::{LABELS_VERSION, LabelFile, index, overlaps, repeats};
use anyhow::{Context, Result, bail};
use serde::Deserialize;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Suffix of a label file after the frame's stem (`<stem>.labels.json`).
pub const LABELS_SUFFIX: &str = ".labels.json";
/// Largest label file read (bytes).
pub const MAX_LABEL_FILE_BYTES: u64 = 512 * 1024;
/// Largest sidecar read (bytes).
pub const MAX_SIDECAR_BYTES: u64 = 4 * 1024 * 1024;

/// Read at most `max` bytes of `path` (an error when it is larger).
pub fn read_capped(path: &Path, max: u64) -> Result<Vec<u8>> {
    let f = std::fs::File::open(path).with_context(|| format!("reading {}", path.display()))?;
    let mut buf = Vec::new();
    f.take(max.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("reading {}", path.display()))?;
    if buf.len() as u64 > max {
        bail!("{} is larger than {max} bytes", path.display());
    }
    Ok(buf)
}

/// The bytes of the label file at `path` ([`read_regular`]).
fn read_bytes(path: &Path) -> Result<Option<Vec<u8>>> {
    read_regular(path, MAX_LABEL_FILE_BYTES)
}

/// At most `max` bytes of the regular file at `path` (None when it does not exist; an error when it
/// is larger or something else, as a symlink, which is not followed).
fn read_regular(path: &Path, max: u64) -> Result<Option<Vec<u8>>> {
    match std::fs::symlink_metadata(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        Ok(m) if !m.file_type().is_file() => bail!("{} is not a regular file", path.display()),
        Ok(_) => {}
    }
    match read_capped(path, max) {
        Err(e)
            if e.downcast_ref::<std::io::Error>()
                .is_some_and(|io| io.kind() == std::io::ErrorKind::NotFound) =>
        {
            Ok(None)
        }
        r => r.map(Some),
    }
}

/// The revision of file bytes (`""` = no file): the first 16 hex digits of their SHA-256.
pub(super) fn revision_of(bytes: Option<&[u8]>) -> String {
    use sha2::Digest;
    bytes.map_or_else(String::new, |b| {
        sha2::Sha256::digest(b)
            .iter()
            .take(8)
            .map(|x| format!("{x:02x}"))
            .collect()
    })
}

/// The revision of the label file at `path`: `""` when it does not exist, else the first 16
/// hex digits of the SHA-256 of its bytes. A client sends it back with a save
/// ([`write_checked`]) so a frame changed meanwhile is not overwritten.
pub fn revision(path: &Path) -> Result<String> {
    Ok(revision_of(read_bytes(path)?.as_deref()))
}

/// The label file at `path` and its [`revision`], from one read.
pub fn read_with_revision(path: &Path) -> Result<(Option<LabelFile>, String)> {
    let bytes = read_bytes(path)?;
    let rev = revision_of(bytes.as_deref());
    match bytes {
        None => Ok((None, rev)),
        Some(b) => Ok((Some(parse(path, &b)?), rev)),
    }
}

/// The label file at `path`: None when it does not exist; an error when it does not parse or
/// is of a newer version.
pub fn read(path: &Path) -> Result<Option<LabelFile>> {
    match read_bytes(path)? {
        None => Ok(None),
        Some(b) => parse(path, &b).map(Some),
    }
}

/// Why the bytes of a label file are no [`LabelFile`] of this build.
#[derive(Debug)]
enum Unparsed {
    /// Its `version` (this text) is newer than [`LABELS_VERSION`]: the file is whole, whatever the
    /// shape of the rest, and an updated build reads it.
    Newer(String),
    /// Anything else that does not parse.
    Damaged(serde_json::Error),
}

impl Unparsed {
    /// The error of a reader of `path`.
    fn at(self, path: &Path) -> anyhow::Error {
        match self {
            Self::Newer(v) => anyhow::anyhow!(
                "{}: label file version {v} is newer than this build understands",
                path.display()
            ),
            Self::Damaged(e) => {
                anyhow::Error::new(e).context(format!("parsing {}", path.display()))
            }
        }
    }
}

/// The version of a label file that does not parse as this build's, when it is a newer one: the
/// shape of the rest may have changed, so only `version` is looked at.
fn newer_version(bytes: &[u8]) -> Option<String> {
    #[derive(Deserialize)]
    struct Head {
        version: serde_json::Number,
    }
    let v = serde_json::from_slice::<Head>(bytes).ok()?.version;
    v.as_f64()
        .is_some_and(|n| n > f64::from(LABELS_VERSION))
        .then(|| v.to_string())
}

/// The label file in `bytes`. The version decides before anything else does: a file of a newer
/// version is [`Unparsed::Newer`] even when the rest does not parse here (`version` alone is read
/// only then, so a good file is parsed once). Stored overlap suggestions are brought within their
/// bounds ([`overlaps::shorten`]), so a frame that holds a longer one can be saved.
fn parse_bytes(bytes: &[u8]) -> Result<LabelFile, Unparsed> {
    let mut f: LabelFile = serde_json::from_slice(bytes)
        .map_err(|e| newer_version(bytes).map_or_else(|| Unparsed::Damaged(e), Unparsed::Newer))?;
    if f.version > LABELS_VERSION {
        return Err(Unparsed::Newer(f.version.to_string()));
    }
    overlaps::shorten(&mut f.overlap_suggestions);
    Ok(f)
}

fn parse(path: &Path, bytes: &[u8]) -> Result<LabelFile> {
    parse_bytes(bytes).map_err(|e| e.at(path))
}

/// Write `f` to `path` atomically; the caller holds [`write_lock`].
fn write_locked(path: &Path, f: &LabelFile) -> Result<()> {
    let mut text = serde_json::to_vec_pretty(f)?;
    text.push(b'\n');
    let r =
        layout::write_atomic(path, &text).with_context(|| format!("writing {}", path.display()));
    repeats::written(path);
    index::written(path);
    r
}

/// Write `f` to `path` atomically (temporary file + rename).
pub fn write(path: &Path, f: &LabelFile) -> Result<()> {
    let _held = write_lock(path);
    write_locked(path, f)
}

/// Read-modify-write of the label file at `path` under the write lock: `f` gets the current
/// file (None when there is none) and returns the file to write (None = leave it). Returns
/// whether it wrote; a file that does not read is an error and stays as it is. `f` holds up every
/// writer of the folder, other processes too: keep it short.
pub fn update(
    path: &Path,
    f: impl FnOnce(Option<LabelFile>) -> Result<Option<LabelFile>>,
) -> Result<bool> {
    let _held = write_lock(path);
    match f(read(path)?)? {
        Some(new) => write_locked(path, &new).map(|()| true),
        None => Ok(false),
    }
}

/// What [`write_checked`] wrote.
#[derive(Debug)]
pub struct Checked {
    pub file: LabelFile,
    /// Where the bytes of the file it replaced are kept, when those did not parse.
    pub aside: Option<PathBuf>,
}

/// Why [`write_checked`] did not write. The label file is as it was in every case.
#[derive(Debug)]
pub enum NotWritten {
    /// The new file was refused by the caller's check.
    Invalid(anyhow::Error),
    /// The stored file is no longer at the expected revision (this is the current one).
    Conflict(String),
    /// The stored file could not be read, which says nothing about what is in it.
    Unreadable(anyhow::Error),
    /// The stored file is of a newer version: not damaged, only unknown to this build.
    Newer(anyhow::Error),
    /// The stored file does not parse and no copy of it could be kept.
    NotSetAside(anyhow::Error),
    /// The write failed.
    Failed(anyhow::Error),
}

/// Tag of a damaged label file set aside: `<stem>.labels.json.corrupt-<YYYYmmdd-HHMMSS>`
/// ([`crate::json_aside`]). The name ends in none of the suffixes a dataset walk takes, so an
/// aside is no label file, goes into no export and is deleted by nothing.
const ASIDE_TAG: &str = "corrupt";

/// Replace the whole label file at `path` (a review save) under the write lock: `check` gets the
/// stored file (None when there is none, or none that reads) and returns the file to write. With
/// `expected` (the [`revision`] the client read; `""` = there was no file) only a file still at
/// that revision is replaced.
///
/// A stored file is never lost: one that cannot be read or is of a newer version refuses the
/// write, and one that does not parse is copied aside first ([`crate::json_aside::keep_copy`]: a
/// copy, so that a write that then fails leaves the frame as it was). `check` runs before all of
/// that, so a file it refuses changes nothing on the disk.
pub fn write_checked(
    path: &Path,
    expected: Option<&str>,
    check: impl FnOnce(Option<&LabelFile>) -> Result<LabelFile>,
) -> Result<Checked, NotWritten> {
    write_checked_with(path, expected, check, &|path, bytes| {
        crate::json_aside::keep_copy(path, bytes, ASIDE_TAG).map(|(aside, _)| aside)
    })
}

/// [`write_checked`] with the step that keeps a damaged file's bytes given (tests make it fail).
fn write_checked_with(
    path: &Path,
    expected: Option<&str>,
    check: impl FnOnce(Option<&LabelFile>) -> Result<LabelFile>,
    keep: &dyn Fn(&Path, &[u8]) -> std::io::Result<PathBuf>,
) -> Result<Checked, NotWritten> {
    let _held = write_lock(path);
    let bytes = read_regular_retrying(path, MAX_LABEL_FILE_BYTES);
    let stored = match &bytes {
        Ok(Some(b)) => Some(parse_bytes(b)),
        _ => None,
    };
    let file = check(stored.as_ref().and_then(|s| s.as_ref().ok())).map_err(NotWritten::Invalid)?;
    let bytes = bytes.map_err(NotWritten::Unreadable)?;
    let current = revision_of(bytes.as_deref());
    if expected.is_some_and(|e| e != current) {
        return Err(NotWritten::Conflict(current));
    }
    let aside = match (stored, bytes) {
        (Some(Err(e @ Unparsed::Newer(_))), _) => return Err(NotWritten::Newer(e.at(path))),
        (Some(Err(e @ Unparsed::Damaged(_))), Some(b)) => {
            let e = e.at(path);
            let aside = keep(path, &b).map_err(|io| {
                NotWritten::NotSetAside(
                    anyhow::Error::new(io).context(format!("{e:#}; keeping a copy of it failed")),
                )
            })?;
            tracing::warn!(
                "a save replaces a damaged label file ({e:#}); what was in it is kept as {}",
                aside.display()
            );
            Some(aside)
        }
        _ => None,
    };
    write_locked(path, &file).map_err(NotWritten::Failed)?;
    Ok(Checked { file, aside })
}

/// [`read_regular`], tried again as [`crate::json_aside::read_retrying`] does while the system
/// refuses the read (antivirus or a backup can hold a file for a moment).
pub(super) fn read_regular_retrying(path: &Path, max: u64) -> Result<Option<Vec<u8>>> {
    use crate::json_aside::{READ_RETRY, READ_TRIES};
    for _ in 1..READ_TRIES {
        match read_regular(path, max) {
            Err(e) if e.downcast_ref::<std::io::Error>().is_some() => {
                std::thread::sleep(READ_RETRY);
            }
            r => return r,
        }
    }
    read_regular(path, max)
}

/// The label file of the frame image `jpg` (`<stem>.jpg` -> `<stem>.labels.json`).
pub fn path_of_frame(jpg: &Path) -> PathBuf {
    jpg.with_extension(LABELS_SUFFIX.trim_start_matches('.'))
}

/// True when retention must keep the frame of the label file at `path`: it holds a human decision
/// ([`LabelFile::has_human_decision`]), boxes await a reviewer ([`LabelFile::awaits_review`]), or it
/// cannot be read (it may hold either).
pub fn is_protected(path: &Path) -> bool {
    keeps_frame(read(path))
}

/// [`is_protected`] of a label file as [`read`].
pub(super) fn keeps_frame(label_file: Result<Option<LabelFile>>) -> bool {
    match label_file {
        Ok(None) => false,
        Ok(Some(f)) => f.has_human_decision() || f.awaits_review(),
        Err(e) => {
            tracing::debug!("retention: keeping the frame of an unreadable label file: {e:#}");
            true
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
