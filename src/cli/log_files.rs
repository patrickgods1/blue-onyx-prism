//! The file log: `blue_onyx_prism.log.<date>`, one file a day, dated in the
//! process-wide zone ([`crate::clock`]; a change of zone starts the new date's file; the names
//! `tracing_appender`'s daily rotation used, so older files are counted and pruned too). Bounded
//! three ways, so a long-running service cannot fill the disk with logs: the newest
//! [`super::MAX_LOG_FILES`] days are kept, the oldest go first while all of them hold more than
//! [`super::MAX_LOG_TOTAL_BYTES`], and one day's file stops at [`super::MAX_LOG_FILE_BYTES`] with a line saying
//! so. Today's file is never deleted. Runs on the `non_blocking` writer's thread, so it cannot log
//! its own failures; a file it cannot write is skipped, like a full disk.
//!
//! Past the cap (a lasting fault that logs far more than usual):
//! - ERROR lines still go to the file, up to [`super::MAX_LOG_ERROR_RESERVE_BYTES`] more (the level is
//!   read from the line: the word after the time stamp in text, `"level":"ERROR"` in JSON);
//! - the lines dropped are counted, and the file ends with one line saying how many, written when
//!   the day changes or the writer closes (a restart, a stop);
//! - [`super::file_log_capped`] is true until a day's file has room again (`GET /v1/status`, the
//!   Logs page).
//!
//! The total's pruning keeps the day such a fault began: while today's file is capped, the
//! oldest of the capped files that run back from today without an uncapped one between them (a
//! file within 1% of the cap counts as capped) is kept before the newer ones, as long as it fits
//! beside today's. The days in between go first, so the file with the first lines of the fault,
//! usually its cause, outlives two days of its repeats.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use chrono::NaiveDate;

/// File names start with this, then `.` and the date.
pub(crate) const PREFIX: &str = "blue_onyx_prism.log";
/// Target of the lines this writer adds itself. The text is fixed, wherever the module lives:
/// people search logs for it.
pub(crate) const TARGET: &str = "blue_onyx_prism::cli::log_files";
/// Bytes written between two checks of the folder's total.
const CHECK_EVERY: u64 = 16 * 1000 * 1000;

/// How many bytes under a file's cap still count as a capped file when pruning (1/this of
/// the cap): the line that met the cap was not written, so a capped file ends a little short
/// of it, by up to one line (a few KiB, or hundreds for a hostile request header).
const CAPPED_SLACK_DIV: u64 = 100;

/// The bounds (tests shrink them).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub files: usize,
    pub total: u64,
    pub per_file: u64,
    /// Bytes past `per_file` taken by ERROR lines only.
    pub error_reserve: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            files: super::MAX_LOG_FILES,
            total: super::MAX_LOG_TOTAL_BYTES,
            per_file: super::MAX_LOG_FILE_BYTES,
            error_reserve: super::MAX_LOG_ERROR_RESERVE_BYTES,
        }
    }
}

impl Limits {
    /// Whether a past day's file of `len` bytes reached its cap (see [`CAPPED_SLACK_DIV`]).
    fn hit_cap(&self, len: u64) -> bool {
        len >= self
            .per_file
            .saturating_sub(self.per_file / CAPPED_SLACK_DIV)
    }
}

/// Whether `line` (one formatted event) is at ERROR level: the token after the time stamp in
/// the text format (`<stamp> ERROR target: ...`), `"level":"ERROR"` near the start in JSON.
pub(crate) fn is_error(line: &[u8], json: bool) -> bool {
    /// Where the level is looked for in a JSON line: after the time stamp, which is first.
    const JSON_HEAD: usize = 128;
    if json {
        let head = line.get(..line.len().min(JSON_HEAD)).unwrap_or_default();
        return head
            .windows(b"\"level\":\"ERROR\"".len())
            .any(|w| w == b"\"level\":\"ERROR\"");
    }
    let Some(space) = line.iter().position(|&b| b == b' ') else {
        return false;
    };
    let rest = line.get(space..).unwrap_or_default();
    let level = rest.trim_ascii_start();
    level.starts_with(b"ERROR ")
}

/// The clock (tests pass their own).
pub(crate) type Clock = Box<dyn Fn() -> SystemTime + Send>;
/// The zone whose calendar day names the files, read at every write (a config change applies
/// to the next line; tests pass their own).
pub(crate) type ZoneFn = Box<dyn Fn() -> crate::clock::Zone + Send>;

pub(crate) struct LogFiles {
    dir: PathBuf,
    limits: Limits,
    json: bool,
    clock: Clock,
    zone: ZoneFn,
    /// The date (in the zone) of the open file.
    day: NaiveDate,
    file: Option<File>,
    /// Bytes in the open file.
    size: u64,
    /// Today's file reached its cap: lines below ERROR are dropped until tomorrow.
    capped: bool,
    /// Lines dropped since the cap (said in the file at the day change or when closed).
    dropped: u64,
    /// Where the cap state is published ([`super::file_log_capped`]; None in tests).
    flag: Option<&'static AtomicBool>,
    since_check: u64,
}

/// The file of `day` under `dir`.
pub(crate) fn path_of(dir: &Path, day: NaiveDate) -> PathBuf {
    dir.join(format!("{PREFIX}.{}", day.format("%Y-%m-%d")))
}

impl LogFiles {
    /// Open (append) today's file under `dir` and prune the folder.
    pub(crate) fn open(
        dir: &Path,
        limits: Limits,
        json: bool,
        clock: Clock,
        zone: ZoneFn,
    ) -> std::io::Result<Self> {
        let day = zone().day(clock());
        let mut me = Self {
            dir: dir.to_path_buf(),
            limits,
            json,
            clock,
            zone,
            day,
            file: None,
            size: 0,
            capped: false,
            dropped: 0,
            flag: None,
            since_check: 0,
        };
        me.open_day(day)?;
        Ok(me)
    }

    /// Publish the cap state in `flag` (now and on every change).
    pub(crate) fn reporting_to(mut self, flag: &'static AtomicBool) -> Self {
        flag.store(self.capped, Ordering::Relaxed);
        self.flag = Some(flag);
        self
    }

    /// Whether today's file reached its cap.
    #[cfg(test)]
    pub(crate) fn capped(&self) -> bool {
        self.capped
    }

    fn set_capped(&mut self, capped: bool) {
        self.capped = capped;
        if let Some(flag) = self.flag {
            flag.store(capped, Ordering::Relaxed);
        }
    }

    /// End the open file's record of dropped lines: one line saying how many (nothing when
    /// none was dropped).
    fn note_dropped(&mut self) {
        let dropped = std::mem::take(&mut self.dropped);
        if dropped == 0 {
            return;
        }
        let line = self.line(
            "WARN",
            &format!(
                "{dropped} lines were dropped after this file reached its cap of {} MB \
                 (ERROR lines were kept, up to {} MB more)",
                self.limits.per_file / 1_000_000,
                self.limits.error_reserve / 1_000_000
            ),
        );
        if let Some(file) = self.file.as_mut()
            && file.write_all(line.as_bytes()).is_ok()
        {
            self.size = self.size.saturating_add(line.len() as u64);
        }
    }

    fn open_day(&mut self, day: NaiveDate) -> std::io::Result<()> {
        if day != self.day {
            self.note_dropped();
        }
        self.day = day;
        self.file = None;
        self.since_check = 0;
        let path = path_of(&self.dir, day);
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)?;
        self.size = file.metadata().map(|m| m.len()).unwrap_or(0);
        // A restart on a day whose file is already full keeps it full.
        self.set_capped(self.size >= self.limits.per_file);
        self.file = Some(file);
        self.prune();
        Ok(())
    }

    /// The line written once when today's file reaches its cap.
    fn cap_line(&self) -> String {
        self.line(
            "WARN",
            &format!(
                "this log file reached {} MB, so the rest of today's lines are dropped, \
                 except errors; logging goes on in tomorrow's file. Something logs far more \
                 than usual: look at the lines above, or lower log_level",
                self.limits.per_file / 1_000_000
            ),
        )
    }

    /// A line of this writer's own at `level` (`WARN`), in the file's format.
    fn line(&self, level: &str, text: &str) -> String {
        let at = crate::clock::log_stamp(chrono::Utc::now());
        if self.json {
            serde_json::json!({
                "timestamp": at,
                "level": level,
                "fields": { "message": text },
                "target": TARGET,
            })
            .to_string()
                + "\n"
        } else {
            format!("{at} {level:>5} {TARGET}: {text}\n")
        }
    }

    /// Delete the oldest log files while there are more than `limits.files` or they hold more
    /// than `limits.total` bytes, never the open (today's) file. Files of another name are left
    /// alone.
    pub(crate) fn prune(&mut self) {
        let today = path_of(&self.dir, self.day);
        let Ok(entries) = std::fs::read_dir(&self.dir) else {
            return;
        };
        let mut files: Vec<(String, PathBuf, u64)> = entries
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_str()?.to_string();
                let rest = name.strip_prefix(PREFIX)?.strip_prefix('.')?;
                if rest.is_empty() {
                    return None;
                }
                let meta = e.metadata().ok()?;
                meta.is_file().then(|| (name, e.path(), meta.len()))
            })
            .collect();
        // Newest first: the dates sort as text.
        files.sort_by(|a, b| b.0.cmp(&a.0));
        let today_bytes = files.iter().find(|f| f.1 == today).map_or(0, |f| f.2);
        let mut kept = 1usize;
        let mut total = today_bytes;
        // The day a fault that lasts until today began (module doc): kept first.
        let onset = if self.capped {
            files
                .iter()
                .filter(|f| f.1 != today)
                .take_while(|f| self.limits.hit_cap(f.2))
                .last()
                .map(|f| (f.1.clone(), f.2))
        } else {
            None
        };
        let onset = onset.filter(|&(_, len)| {
            kept < self.limits.files && total.saturating_add(len) <= self.limits.total
        });
        if let Some((_, len)) = &onset {
            kept += 1;
            total = total.saturating_add(*len);
        }
        let keep_first = onset.map(|(path, _)| path);
        for (_, path, len) in files
            .into_iter()
            .filter(|f| f.1 != today && Some(&f.1) != keep_first.as_ref())
        {
            if kept < self.limits.files && total.saturating_add(len) <= self.limits.total {
                kept += 1;
                total = total.saturating_add(len);
            } else {
                let _ = std::fs::remove_file(&path);
            }
        }
    }
}

impl Write for LogFiles {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        let day = (self.zone)().day((self.clock)());
        if day != self.day || self.file.is_none() {
            // A file that cannot be opened drops the line; the next one tries again.
            if self.open_day(day).is_err() {
                return Ok(buf.len());
            }
        }
        let len = buf.len() as u64;
        if !self.capped && self.size.saturating_add(len) > self.limits.per_file {
            self.set_capped(true);
            let line = self.cap_line();
            if let Some(file) = self.file.as_mut()
                && file.write_all(line.as_bytes()).is_ok()
            {
                self.size = self.size.saturating_add(line.len() as u64);
            }
        }
        if self.capped {
            let room = self
                .limits
                .per_file
                .saturating_add(self.limits.error_reserve);
            if !is_error(buf, self.json) || self.size.saturating_add(len) > room {
                self.dropped = self.dropped.saturating_add(1);
                return Ok(buf.len());
            }
        }
        let Some(file) = self.file.as_mut() else {
            return Ok(buf.len());
        };
        file.write_all(buf)?;
        self.size = self.size.saturating_add(len);
        self.since_check = self.since_check.saturating_add(len);
        if self.since_check >= CHECK_EVERY.min(self.limits.total / 4).max(1) {
            self.since_check = 0;
            self.prune();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.file.as_mut().map_or(Ok(()), File::flush)
    }
}

impl Drop for LogFiles {
    /// A stop or restart ends the file with its count of dropped lines.
    fn drop(&mut self) {
        self.note_dropped();
    }
}
