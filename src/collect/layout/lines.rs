//! The JSONL files of the dataset folder, which survive a crash or a full disk: [`append_line`] ends
//! a torn last line before writing, [`read_lines`] costs a damaged line only that line, and counts
//! it, and the rewrites ([`super::rewrite_index`], [`super::compact_review`]) replace the file whole
//! ([`write_atomic`]) and keep every line they cannot read as it is.

use super::index_root;
use serde::de::DeserializeOwned;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// What a JSONL file holds: the lines that parse, and how many did not.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonLines<T> {
    pub lines: Vec<T>,
    /// How many bytes of it were read; 0 for a file that is not there.
    pub bytes: u64,
    /// Lines that do not parse (torn by a crash, a damaged byte, an unknown format).
    pub damaged: usize,
    /// Why the file could not be read at all (a missing file is no failure: nothing in it).
    pub failed: Option<String>,
}

impl<T> Default for JsonLines<T> {
    /// An empty file.
    fn default() -> Self {
        Self {
            lines: Vec::new(),
            bytes: 0,
            damaged: 0,
            failed: None,
        }
    }
}

impl<T> JsonLines<T> {
    /// The file `path`, which could not be read.
    pub(super) fn unread(path: &Path, e: &std::io::Error) -> Self {
        Self {
            failed: Some(format!("{}: {e}", path.display())),
            ..Self::default()
        }
    }

    /// What the file holds and [`Self::lines`] does not, for a count of what could not be read: its
    /// damaged lines, or 1 for a file that could not be read at all.
    pub fn left_out(&self) -> u64 {
        self.damaged as u64 + u64::from(self.failed.is_some())
    }
}

/// The lines of the JSONL file `path`; none when it is not found. Bytes are split on newlines and
/// decoded lossily, so a damaged byte costs its own line, not the file; blank lines are not lines.
pub fn read_lines<T: DeserializeOwned>(path: &Path) -> JsonLines<T> {
    match try_lines(path) {
        Ok(read) => read,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => JsonLines::default(),
        Err(e) => JsonLines::unread(path, &e),
    }
}

/// [`read_lines`], a file that is not found an error too: the caller asks whether it is gone.
pub(super) fn try_lines<T: DeserializeOwned>(path: &Path) -> std::io::Result<JsonLines<T>> {
    let bytes = std::fs::read(path)?;
    let mut out = JsonLines {
        bytes: bytes.len() as u64,
        ..JsonLines::default()
    };
    for line in bytes.split(|b| *b == b'\n') {
        let text = String::from_utf8_lossy(line);
        if text.trim().is_empty() {
            continue;
        }
        match serde_json::from_str(&text) {
            Ok(v) => out.lines.push(v),
            Err(_) => out.damaged += 1,
        }
    }
    Ok(out)
}

/// Write `bytes` to `path` through a temporary file in the same folder and a rename, so a
/// reader never sees a half-written file ([`crate::fsx::write_atomic`]: `.<name>.<uuid>.tmp`,
/// synced, the target's permissions kept). The folder must exist.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    crate::fsx::write_atomic_with(path, bytes, &write_options(path)).map_err(std::io::Error::from)
}

/// The options of [`write_atomic`]: a file of a day folder counts its waits in vain with its whole
/// dataset, since a job goes through the days in any order.
fn write_options(path: &Path) -> crate::fsx::Options<'_> {
    crate::fsx::Options {
        place: path.parent().map(index_root),
        ..crate::fsx::Options::default()
    }
}

/// Whether the file `f` is empty or ends in a newline (a crash or a full disk mid-append leaves
/// it without one).
fn ends_a_line(f: &mut std::fs::File) -> std::io::Result<bool> {
    if f.metadata()?.len() == 0 {
        return Ok(true);
    }
    f.seek(SeekFrom::End(-1))?;
    let mut last = [0u8; 1];
    f.read_exact(&mut last)?;
    Ok(last == *b"\n")
}

/// Append one line (with its newline) to `path` in a single write, so concurrent appenders do not
/// interleave. After a torn last line the write starts with a newline: the torn line stays a bad
/// line of its own and this one is whole.
pub fn append_line(path: &Path, line: &str) -> std::io::Result<()> {
    append_lines(path, &[line], false)
}

/// [`append_line`] for several lines: all of them (each with its newline) in a single write, under
/// the same torn-tail rule; `sync` flushes the file's data to disk before returning. No lines, no
/// write (the file is still created).
pub fn append_lines<S: AsRef<str>>(path: &Path, lines: &[S], sync: bool) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .read(true)
        .append(true)
        .open(path)?;
    if lines.is_empty() {
        return Ok(());
    }
    let len: usize = lines.iter().map(|l| l.as_ref().len() + 1).sum();
    let mut buf = Vec::with_capacity(len + 1);
    if !ends_a_line(&mut f)? {
        buf.push(b'\n');
    }
    for line in lines {
        buf.extend_from_slice(line.as_ref().as_bytes());
        buf.push(b'\n');
    }
    f.write_all(&buf)?;
    if sync {
        f.sync_data()?;
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
