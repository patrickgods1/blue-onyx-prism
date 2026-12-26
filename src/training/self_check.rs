//! When a training run may skip its separate self-check process (`train_model.py --self-check`,
//! about 13 s of PyTorch imports before the training process imports them all again): only when
//! nothing it checked can have changed since the last check that passed. A passing check records
//! a [`Fingerprint`] of what it ran on in `<train env>/.prism-self-check.json` ([`MARKER_FILE`],
//! written atomically, one entry per trainer and device, [`key`]); a run whose fingerprint equals
//! a recorded one younger than [`MAX_AGE`] skips the check and says so in its log ("self-check
//! skipped (unchanged since ...)").
//!
//! The fingerprint covers the environment's marker (its bytes and file identity: a rebuild
//! rewrites it, and `uv venv --clear` deletes this file with the rest of the environment), the
//! environment's Python executable, the embedded training and export scripts (SHA-256), the
//! check's arguments (trainer, `--device`), the GPU as described (name, compute capability,
//! memory, PyTorch lane), the platform and this build. Any doubt runs the check: no environment
//! marker, a file that cannot be read, a missing, damaged or newer marker file, another
//! fingerprint, an entry older than [`MAX_AGE`] (a driver can change under an unchanged
//! environment) or dated in the future. A training process that fails afterwards forgets the
//! entry ([`forget`]), so the next run checks again. Nothing here changes what a run trains on
//! or how: the check only decides whether a run starts at all.

use super::capability::Accelerator;
use super::file_id::FileId;
use crate::resources::catalog::Platform;
use crate::resources::export::train::TrainPaths;
use crate::resources::manager;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// The record of passed checks, inside the training environment.
pub const MARKER_FILE: &str = ".prism-self-check.json";
/// Format of [`MARKER_FILE`]; a file of another format is ignored (the check runs) and replaced.
pub const MARKER_FORMAT: u32 = 1;
/// Longest a passed check stands for: a GPU driver can be updated under an unchanged environment,
/// and a check costs seconds against hours of training.
pub const MAX_AGE: Duration = Duration::from_secs(12 * 3600);

/// `<train env>/.prism-self-check.json`.
pub fn marker_path(paths: &TrainPaths) -> PathBuf {
    paths.export.env.join(MARKER_FILE)
}

/// The entry of a check of `trainer` on `device` (`--device`, e.g. `cuda:0`).
pub fn key(trainer: &str, device: &str) -> String {
    format!("train:{trainer}:{device}")
}

/// What a passed check ran on (see the module docs). Compared as a whole.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fingerprint {
    /// SHA-256 of the environment's marker file and its identity.
    pub env_marker_sha256: String,
    pub env_marker: FileId,
    pub python: FileId,
    /// SHA-256 of the embedded `train_model.py` and `export_model.py`.
    pub train_script_sha256: String,
    pub export_script_sha256: String,
    pub trainer: String,
    pub device: String,
    /// [`Accelerator::describe`].
    pub accelerator: String,
    pub platform: String,
    pub build: String,
}

/// The fingerprint of a check of `trainer` on `accelerator` now; None when it cannot be told (no
/// environment marker or Python): then the check runs.
pub fn fingerprint(
    paths: &TrainPaths,
    platform: Platform,
    accelerator: &Accelerator,
    trainer: &str,
) -> Option<Fingerprint> {
    let marker = paths.export.env.join(crate::resources::export::ENV_MARKER);
    let bytes = std::fs::read(&marker).ok()?;
    Some(Fingerprint {
        env_marker_sha256: manager::sha256_hex(&bytes),
        env_marker: FileId::of(&marker)?,
        python: FileId::of(&paths.export.env_python(platform.os == "windows"))?,
        train_script_sha256: manager::sha256_hex(
            crate::resources::export::train::TRAIN_SCRIPT.as_bytes(),
        ),
        export_script_sha256: manager::sha256_hex(
            crate::resources::export::EXPORT_SCRIPT.as_bytes(),
        ),
        trainer: trainer.to_string(),
        device: accelerator.device_arg(),
        accelerator: accelerator.describe(),
        platform: format!("{}/{}", platform.os, platform.arch),
        build: crate::long_version(),
    })
}

/// One passed check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct Passed {
    fingerprint: Fingerprint,
    /// When it passed, seconds since the Unix epoch.
    at: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
struct Marker {
    format: u32,
    #[serde(default)]
    checks: BTreeMap<String, Passed>,
}

fn unix_s(t: SystemTime) -> u64 {
    t.duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn parse(bytes: &[u8]) -> Option<Marker> {
    serde_json::from_slice::<Marker>(bytes)
        .ok()
        .filter(|m| m.format == MARKER_FORMAT)
}

/// When the check `key` last passed with exactly `fp`, if that stands at `now` (see the module
/// docs); None = run the check. `marker` is the marker file's bytes (None: no file). Pure.
pub fn passed_at(
    marker: Option<&[u8]>,
    key: &str,
    fp: &Fingerprint,
    now: SystemTime,
) -> Option<u64> {
    let m = parse(marker?)?;
    let p = m.checks.get(key)?;
    if p.fingerprint != *fp {
        return None;
    }
    let now = unix_s(now);
    // Dated in the future (a clock set back): no telling how old it is.
    (p.at <= now && now - p.at <= MAX_AGE.as_secs()).then_some(p.at)
}

/// [`passed_at`] read from the marker file at `path`.
pub fn skip_since(path: &Path, key: &str, fp: &Fingerprint, now: SystemTime) -> Option<u64> {
    let bytes = std::fs::read(path).ok();
    passed_at(bytes.as_deref(), key, fp, now)
}

/// `marker` (the file's bytes, None: no file) with `key` recorded as passed with `fp` at `now`;
/// a damaged or other-format file starts over. Pure.
fn with_passed(marker: Option<&[u8]>, key: &str, fp: &Fingerprint, now: SystemTime) -> Marker {
    let mut m = marker.and_then(parse).unwrap_or(Marker {
        format: MARKER_FORMAT,
        checks: BTreeMap::new(),
    });
    m.checks.insert(
        key.to_string(),
        Passed {
            fingerprint: fp.clone(),
            at: unix_s(now),
        },
    );
    m
}

/// Record a passed check of `key` with `fp` in the marker file at `path` (atomically: a temporary
/// file and a rename). Only the training holding the training lock writes it.
pub fn record(path: &Path, key: &str, fp: &Fingerprint, now: SystemTime) -> Result<()> {
    let old = std::fs::read(path).ok();
    let m = with_passed(old.as_deref(), key, fp, now);
    let bytes = serde_json::to_vec_pretty(&m)?;
    crate::collect::layout::write_atomic(path, &bytes)
        .with_context(|| format!("writing {}", path.display()))
}

/// Drop `key` from the marker file at `path` (a training process failed after a skipped or
/// passed check: the next run checks again). A file that does not read is removed.
pub fn forget(path: &Path, key: &str) {
    let Ok(old) = std::fs::read(path) else {
        return;
    };
    let r = match parse(&old) {
        Some(mut m) => {
            if m.checks.remove(key).is_none() {
                return;
            }
            serde_json::to_vec_pretty(&m)
                .map_err(std::io::Error::other)
                .and_then(|b| crate::collect::layout::write_atomic(path, &b))
        }
        None => std::fs::remove_file(path),
    };
    if let Err(e) = r {
        tracing::warn!(
            "could not update {} ({e}); removing it so the next run checks again",
            path.display()
        );
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
