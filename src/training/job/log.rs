//! The run's log ([`LOG_FILE`]): appended to by the run and by a retry export of it, and cut at
//! [`MAX_LOG_BYTES`] for the whole file.

use super::*;
use std::io::Write;

/// Log file of a run.
pub const LOG_FILE: &str = "train.log";
/// Largest log written (bytes; the whole file, a retry export's lines included); later lines are
/// dropped with a note.
pub const MAX_LOG_BYTES: u64 = 20 * 1024 * 1024;

/// The run log, capped at [`MAX_LOG_BYTES`] for the whole file: a retry export of the run appends
/// to the same `train.log` and counts from its size, so the cap holds across reopenings and the
/// cut note is written once.
pub(super) struct Log {
    file: Option<std::fs::File>,
    written: u64,
    cap: u64,
}

/// The note a cut log ends with (`cap` in whole MB).
pub(super) fn cut_note(cap: u64) -> String {
    format!("[log cut at {} MB]", cap / (1024 * 1024))
}

impl Log {
    pub(super) fn open(path: &Path) -> Self {
        Self::open_capped(path, MAX_LOG_BYTES)
    }

    /// [`Log::open`] with another cap (tests use a small one).
    pub(super) fn open_capped(path: &Path, cap: u64) -> Self {
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .read(true)
            .append(true)
            .open(path)
            .map_err(|e| tracing::warn!("cannot write the training log {}: {e}", path.display()))
            .ok();
        let written = file.as_mut().map_or(0, |f| Self::already_written(f, cap));
        Self { file, written, cap }
    }

    /// What an existing log already holds against `cap`: its size, or past the cap when it ends
    /// with the cut note (a cut log may stay just under the cap: the dropped line is not in it).
    fn already_written(f: &mut std::fs::File, cap: u64) -> u64 {
        use std::io::{Read, Seek, SeekFrom};
        let len = f.metadata().map_or(0, |m| m.len());
        let note = cut_note(cap);
        let tail = u64::try_from(note.len() + 2).unwrap_or(u64::MAX);
        let mut end = Vec::new();
        let cut = f.seek(SeekFrom::Start(len.saturating_sub(tail))).is_ok()
            && f.read_to_end(&mut end).is_ok()
            && String::from_utf8_lossy(&end).trim_end().ends_with(&note);
        if cut {
            cap.saturating_add(1).max(len)
        } else {
            len
        }
    }

    pub(super) fn line(&mut self, l: &str) {
        let Some(f) = self.file.as_mut() else { return };
        if self.written > self.cap {
            return;
        }
        self.written += l.len() as u64 + 1;
        let _ = if self.written > self.cap {
            writeln!(f, "{}", cut_note(self.cap))
        } else {
            writeln!(f, "{l}")
        };
    }
}
