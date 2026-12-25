//! Free disk space: what would leave less than [`MIN_FREE`] on the volume it writes to is refused
//! before it writes a byte ([`check_space`], [`NoSpace`]).

use super::*;
use crate::resources::catalog::{Part, format_size};

/// What stays free on a volume: the floor at which saving frames and images stops too.
pub(crate) const MIN_FREE: u64 = crate::retention::MIN_FREE_MB * 1024 * 1024;

/// Too little free disk space (not retried automatically: only a person makes room).
#[derive(Debug, thiserror::Error)]
#[error(
    "not enough disk space in {}: {} must be free ({} to write, 1 GB to spare) and {} is. Free at \
     least {} there, then {advice}",
    dir.display(),
    format_size(needed.saturating_add(MIN_FREE)),
    format_size(*needed),
    format_size(*free),
    format_size(needed.saturating_add(MIN_FREE).saturating_sub(*free))
)]
pub(crate) struct NoSpace {
    pub dir: PathBuf,
    /// Bytes to write into `dir`.
    pub needed: u64,
    pub free: u64,
    /// How to start again.
    pub advice: String,
}

/// [`NoSpace`] when `needed` more bytes in `dir` would leave less than [`MIN_FREE`] of the `free` ones
/// there. With nothing to write, or `free` unknown, nothing is refused.
pub(crate) fn check_space(
    dir: &Path,
    needed: u64,
    free: Option<u64>,
    advice: &str,
) -> Result<(), NoSpace> {
    match free {
        Some(free) if needed > 0 && free < needed.saturating_add(MIN_FREE) => Err(NoSpace {
            dir: dir.to_path_buf(),
            needed,
            free,
            advice: advice.to_string(),
        }),
        _ => Ok(()),
    }
}

/// Bytes still to download for `parts` into `dir`: a `.partial` counts as far as it got. One that is
/// too long is started again.
pub(crate) fn unfetched_bytes<'a>(parts: impl IntoIterator<Item = &'a Part>, dir: &Path) -> u64 {
    parts
        .into_iter()
        .map(|p| {
            let have = resumable(&dir.join(format!("{}.partial", p.file_name)));
            p.size.checked_sub(have).unwrap_or(p.size)
        })
        .sum()
}

/// The free bytes [`ManagerOptions::new`] asks for. Unknown in the crate's own tests, which must not
/// depend on the disk they run on: those about space set their own.
pub(in crate::resources::manager) fn free_on_disk(dir: &Path) -> Option<u64> {
    if cfg!(test) {
        None
    } else {
        crate::retention::free_bytes(dir)
    }
}
