//! Writing a frame (image, sidecar, index line, all or nothing): [`write_frame`], the one writer the
//! collector and the import share. The image goes in first, through [`write_in_day`], which survives
//! retention removing a just-created, still empty day folder; the folders are made one level at a
//! time ([`create_day`]), never on the path of a drive that is gone.

use super::index::append_index;
use super::index_root;
use super::lines::write_atomic;
use crate::collect::record::{IndexLine, Record};
use std::path::Path;

/// Make the folder `dir` in a parent that is there. One that exists is success.
///
/// The only way a dataset folder and the folders in it are made: `create_dir_all` would make the
/// whole path again when the drive it is on is not connected, and frames would then go to the system
/// disk (P1). The dataset folder itself goes through [`super::super::config::make_dataset_folder`].
pub fn create_folder(dir: &Path) -> std::io::Result<()> {
    match std::fs::create_dir(dir) {
        Err(_) if dir.is_dir() => Ok(()),
        r => r,
    }
}

/// Make the day folder `day` (`<dataset>/<scene>/<camera>/<date>`) one level at a time, from the
/// dataset folder down ([`super::super::config::make_dataset_folder`], then [`create_below`]): with the
/// dataset's drive gone it fails with `NotFound` and makes nothing.
pub fn create_day(day: &Path) -> std::io::Result<()> {
    super::super::config::make_dataset_folder(index_root(day))?;
    create_below(day)
}

/// The levels of the day folder `day` below its dataset folder, each through [`create_folder`].
/// Retention removes an emptied day, camera and scene folder, and can take one of them between two
/// levels here, so a level that vanished is made once more; the dataset folder never is.
fn create_below(day: &Path) -> std::io::Result<()> {
    let root = index_root(day);
    let levels: Vec<&Path> = day.ancestors().take_while(|p| *p != root).collect();
    let make = || levels.iter().rev().try_for_each(|p| create_folder(p));
    match make() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && root.is_dir() => make(),
        r => r,
    }
}

/// Write `bytes` to `path`, a file of the day folder `day` the caller has just created, through
/// [`write_atomic`]; when the folder is gone, create it once more ([`create_below`]: a dataset folder
/// that went too is its drive, and stays gone) and write again. Retention
/// removes an empty day folder (left by an interrupted write, or emptied by the caps) under
/// [`super::INDEX_LOCK_FILE`], and a writer's [`create_day`] can land just before that removal. A
/// writer does not hold the lock from its [`create_day`] to its index append instead: an import
/// decodes and re-encodes images in between, and the collector thread would wait behind it for
/// every frame Blue Iris sends. Once the image is in, the folder is not empty and `remove_dir`
/// cannot take it, so the only window is up to the first write, and one retry covers it (another
/// removal needs another retention pass).
pub fn write_in_day(day: &Path, path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    match write_atomic(path, bytes) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && !day.is_dir() => {
            create_below(day)?;
            write_atomic(path, bytes)
        }
        r => r,
    }
}

/// Quality of the JPEG a frame that is not one is re-encoded to ([`write_frame`]).
pub const REENCODE_QUALITY: u8 = 92;

/// The steps of [`write_frame`] that touch the disk, in their order (what an
/// [`FrameWriteError::Io`] failed at).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameStep {
    /// Creating the day folder.
    Folder,
    /// Writing `<stem>.jpg`.
    Image,
    /// Writing `<stem>.json`.
    Sidecar,
    /// Appending the index line ([`append_index`]).
    Index,
}

/// Why [`write_frame`] wrote no frame. Nothing of the frame is left (the day folder it made may
/// stay, empty, for retention to remove).
#[derive(Debug)]
pub enum FrameWriteError {
    /// The image is not a JPEG and does not decode.
    Decode(anyhow::Error),
    /// The decoded image or the record could not be encoded (the JPEG, the sidecar's JSON).
    Encode(anyhow::Error),
    /// A file operation failed at `step`.
    Io {
        step: FrameStep,
        error: std::io::Error,
    },
}

impl std::fmt::Display for FrameWriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode(e) | Self::Encode(e) => write!(f, "{e}"),
            Self::Io { error, .. } => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for FrameWriteError {}

/// Write one frame into its day folder `day` as `<stem>.jpg`, `<stem>.json` and an index line,
/// the one writer of the on-disk frame contract (`docs/reference/file-formats.md`; the collector's
/// [`super::super::store`] and the import's [`crate::training::import::write`] call it). `image` is kept
/// as it is when it is a JPEG (starts with `FF D8`), else decoded and re-encoded at
/// [`REENCODE_QUALITY`]; that happens before the day folder is made, so an image that does not
/// decode leaves no folder. `record.id` becomes `stem` and `record.image` the written image; the
/// sidecar is `record` as pretty JSON. The image goes in first ([`write_in_day`]), then the sidecar
/// (each atomic), then the line ([`append_index`], under the dataset's index lock): a sidecar
/// always has its image, and a frame is complete or absent, as a failed sidecar write removes the
/// image and a failed append both. Returns the index line and the frame's bytes on disk (image +
/// sidecar, the line's `bytes`).
pub fn write_frame(
    day: &Path,
    stem: &str,
    image: &[u8],
    record: &mut Record,
) -> Result<(IndexLine, u64), FrameWriteError> {
    let (bytes, original) = if image.starts_with(&[0xFF, 0xD8]) {
        (std::borrow::Cow::Borrowed(image), true)
    } else {
        let img = crate::image::decode(image).map_err(FrameWriteError::Decode)?;
        let jpeg =
            crate::image::encode_jpeg(&img, REENCODE_QUALITY).map_err(FrameWriteError::Encode)?;
        (std::borrow::Cow::Owned(jpeg), false)
    };
    let io = |step: FrameStep| move |error: std::io::Error| FrameWriteError::Io { step, error };
    record.id = stem.to_string();
    record.image = super::super::record::ImageInfo {
        file: format!("{stem}.jpg"),
        bytes: bytes.len() as u64,
        original,
    };
    let json = serde_json::to_vec_pretty(&*record)
        .map_err(|e| FrameWriteError::Encode(anyhow::Error::from(e)))?;
    create_day(day).map_err(io(FrameStep::Folder))?;
    let jpg = day.join(format!("{stem}.jpg"));
    fault(FrameStep::Image)
        .and_then(|()| write_in_day(day, &jpg, &bytes))
        .map_err(io(FrameStep::Image))?;
    let side = day.join(format!("{stem}.json"));
    if let Err(e) = fault(FrameStep::Sidecar).and_then(|()| write_atomic(&side, &json)) {
        let _ = std::fs::remove_file(&jpg);
        return Err(io(FrameStep::Sidecar)(e));
    }
    let total = (bytes.len() + json.len()) as u64;
    let line = IndexLine::of(record, total);
    if let Err(e) = fault(FrameStep::Index).and_then(|()| append_index(day, &line)) {
        // Audit 2026-11 (QA-054): no index line, no frame. Left behind, it would be counted by
        // retention and listed as a stray, yet missing from the summary and the review queue.
        let _ = std::fs::remove_file(&side);
        let _ = std::fs::remove_file(&jpg);
        return Err(io(FrameStep::Index)(e));
    }
    Ok((line, total))
}

#[cfg(test)]
thread_local! {
    /// The step [`write_frame`] fails at on this thread, with this error kind (tests).
    static FRAME_FAULT: std::cell::Cell<Option<(FrameStep, std::io::ErrorKind)>> =
        const { std::cell::Cell::new(None) };
}

/// Make [`write_frame`] on this thread fail at a step, before doing it (`None`: never). Tests
/// only.
#[cfg(test)]
pub(crate) fn fail_frames_at(fault: Option<(FrameStep, std::io::ErrorKind)>) {
    FRAME_FAULT.with(|f| f.set(fault));
}

/// The error [`fail_frames_at`] asked for at `step`; always Ok outside the tests.
#[allow(
    clippy::unnecessary_wraps,
    reason = "the test fault seam: an error only under cfg(test)"
)]
fn fault(step: FrameStep) -> std::io::Result<()> {
    #[cfg(test)]
    if let Some((at, kind)) = FRAME_FAULT.with(std::cell::Cell::get)
        && at == step
    {
        return Err(std::io::Error::from(kind));
    }
    let _ = step;
    Ok(())
}
