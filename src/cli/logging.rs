//! The program's logging: the global subscriber ([`init_logging_opts`]), its level at runtime
//! ([`LogReloadHandle`]), the last lines at the end ([`flush_logs`]), and the bounds of the daily files
//! that [`log_files`] writes.

use super::log_files;
use crate::config::{LogFormat, LogLevel};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tracing_subscriber::{
    EnvFilter, Layer, Registry,
    layer::{Layered, SubscriberExt},
    reload,
    util::SubscriberInitExt,
};

type FilterHandle = reload::Handle<EnvFilter, Registry>;

/// Lets the log level be changed at runtime. Cheap to clone (the HTTP layer keeps one). The
/// file appender's flush guard is not in here but in [`LOG_GUARD`] ([`flush_logs`]): a clone kept
/// by a task that outlives the run must not decide when the file log's tail is written.
#[derive(Clone)]
pub struct LogReloadHandle {
    handle: FilterHandle,
    /// The level the filter currently has (for the "changed from X to Y" line).
    level: Arc<std::sync::Mutex<LogLevel>>,
    /// See [`Self::opened`].
    opened: (Option<PathBuf>, LogFormat),
    /// The in-memory ring behind the web UI's Logs page.
    buffer: crate::logbuf::LogBuffer,
    /// Keeps the filter layer of a [`Self::detached`] handle alive (reloads need it).
    _detached: Option<Arc<reload::Layer<EnvFilter, Registry>>>,
}

impl std::fmt::Debug for LogReloadHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogReloadHandle").finish_non_exhaustive()
    }
}

/// Whether `level` lets info events through.
fn shows_info(level: LogLevel) -> bool {
    matches!(level, LogLevel::Trace | LogLevel::Debug | LogLevel::Info)
}

impl LogReloadHandle {
    /// Replace the global level filter; takes effect immediately for every thread. A change is
    /// logged at info as "log level changed from X to Y", under whichever of the two levels
    /// shows info (before the switch when the new level hides it).
    pub fn set_level(&self, level: LogLevel) -> Result<()> {
        use crate::sync::LockExt;
        self.set_held(&mut self.level.lock_recover(), level)
    }

    /// Make the log level and the process-wide time zone those of the config in `store`, whoever
    /// changed it: the one way both follow it in a running server. The level's lock is held from the
    /// read to the set, so of two callers the one with the older config never has the last word. A
    /// caller may hold `apply_lock`; nothing under this lock takes another one of the config.
    pub(crate) fn follow(&self, store: &crate::config_store::ConfigStore) -> Result<()> {
        use crate::sync::LockExt;
        let mut current = self.level.lock_recover();
        let config = store.read();
        crate::clock::change(config.timezone);
        self.set_held(&mut current, config.log_level)
    }

    /// [`Self::set_level`] for a caller that holds the lock of [`Self::level`] (`current`), which is
    /// not reentrant.
    fn set_held(&self, current: &mut LogLevel, level: LogLevel) -> Result<()> {
        let from = *current;
        if from == level {
            return Ok(());
        }
        let announce = || {
            tracing::info!(
                from = from.as_str(),
                to = level.as_str(),
                "log level changed from {} to {}",
                from.as_str(),
                level.as_str()
            );
        };
        if !shows_info(level) {
            announce();
        }
        self.handle.reload(filter_for(level)).map_err(|e| {
            anyhow::anyhow!(
                "could not change the log level to {}: {e} (the logging system was shut down); \
                 restart the service to apply it",
                level.as_str()
            )
        })?;
        *current = level;
        if shows_info(level) {
            announce();
        }
        Ok(())
    }

    /// The level the filter has now.
    pub fn level(&self) -> LogLevel {
        use crate::sync::LockExt;
        *self.level.lock_recover()
    }

    /// `log_path` and `log_format` that logging was set up with, as the config spells them: the log
    /// file is opened once per process.
    pub(crate) fn opened(&self) -> &(Option<PathBuf>, LogFormat) {
        &self.opened
    }

    /// The recent log events (the Logs page).
    pub fn buffer(&self) -> &crate::logbuf::LogBuffer {
        &self.buffer
    }

    /// A handle that is not installed as the global subscriber: its level filter and buffer
    /// work but see no events unless `buffer` is fed directly (tests of the HTTP layer).
    pub fn detached(level: LogLevel) -> Self {
        let (layer, handle) = reload::Layer::<EnvFilter, Registry>::new(filter_for(level));
        let buffer = crate::logbuf::LogBuffer::default();
        Self {
            handle,
            level: Arc::new(std::sync::Mutex::new(level)),
            opened: Default::default(),
            buffer,
            _detached: Some(Arc::new(layer)),
        }
    }
}

/// The file log's non-blocking writer guard (audit 2026-11, RA-024): set by
/// [`init_logging_opts`], taken by [`flush_logs`]. Process-wide, because the paths that end the
/// process (`std::process::exit` on a second Ctrl-C or the shutdown deadline, the Windows service
/// giving up on a stop) run no destructors and must still get the last lines into the file.
static LOG_GUARD: std::sync::Mutex<Option<tracing_appender::non_blocking::WorkerGuard>> =
    std::sync::Mutex::new(None);

/// Write every queued file-log line now and stop the file writer (its guard's drop waits up to
/// about a second for the writer thread). Call it last: before `std::process::exit` and at the end
/// of a binary's main. Lines logged after it no longer reach the file (stdout logging and the
/// Windows event log are synchronous and unaffected). Idempotent; a no-op without a file log.
pub fn flush_logs() {
    use crate::sync::LockExt;
    let guard = LOG_GUARD.lock_recover().take();
    drop(guard);
}

/// Keep `guard` for [`flush_logs`] (a second file log replaces the first, flushing it).
fn keep_log_guard(guard: tracing_appender::non_blocking::WorkerGuard) {
    use crate::sync::LockExt;
    let old = LOG_GUARD.lock_recover().replace(guard);
    drop(old);
}

fn filter_for(level: LogLevel) -> EnvFilter {
    EnvFilter::new(level.as_str())
}

/// Subscriber below the extra layer passed to [`init_logging_with`]: the registry plus the
/// reloadable level filter.
pub type LogBase = Layered<reload::Layer<EnvFilter, Registry>, Registry>;

/// An additional log sink (e.g. the Windows event log in the service binary).
pub type ExtraLogLayer = Box<dyn Layer<LogBase> + Send + Sync>;

/// Daily log files kept under `log_path` (two weeks).
pub const MAX_LOG_FILES: usize = 14;
/// All log files under `log_path` together: past it the oldest go (never today's).
pub const MAX_LOG_TOTAL_BYTES: u64 = 500 * 1000 * 1000;
/// Most bytes written to one day's file. Past it the rest of the day's lines are dropped, after one
/// line saying so (ERROR lines still go in, up to [`MAX_LOG_ERROR_RESERVE_BYTES`]): today's log is
/// never deleted, so this is what bounds it.
pub const MAX_LOG_FILE_BYTES: u64 = 200 * 1000 * 1000;
/// Bytes past [`MAX_LOG_FILE_BYTES`] a day's file still takes for ERROR lines: a flood of warnings
/// that fills the file must not hide the error that follows it (a model going Failed, a panic,
/// the stop sequence). Small next to the cap, so the total stays bounded; about 50,000 lines.
pub const MAX_LOG_ERROR_RESERVE_BYTES: u64 = 10 * 1000 * 1000;

/// Whether today's log file reached its cap ([`MAX_LOG_FILE_BYTES`]) and lines are dropped; set
/// and cleared by the file log's writer ([`log_files`]), read by [`file_log_capped`].
static FILE_LOG_CAPPED: AtomicBool = AtomicBool::new(false);

/// Whether this process logs to files and today's file reached its cap, so lines below ERROR are
/// being dropped until the next day (`GET /v1/status` `fileLogCapped`, the Logs page).
pub fn file_log_capped() -> bool {
    FILE_LOG_CAPPED.load(Ordering::Relaxed)
}

/// Initialize global tracing. Logs to stdout, or to a daily file in `log_path` when given (see
/// [`log_files`]: [`MAX_LOG_FILES`] days, [`MAX_LOG_TOTAL_BYTES`] in all, [`MAX_LOG_FILE_BYTES`]
/// a day).
pub fn init_logging(level: LogLevel, log_path: Option<&Path>) -> Result<LogReloadHandle> {
    init_logging_with(level, log_path, None)
}

/// [`init_logging`] plus an optional extra layer, text log files.
pub fn init_logging_with(
    level: LogLevel,
    log_path: Option<&Path>,
    extra: Option<ExtraLogLayer>,
) -> Result<LogReloadHandle> {
    init_logging_opts(level, log_path, LogFormat::Text, extra)
}

/// The daily log files under `dir` (created when missing), lines in `format`; their cap state is
/// [`file_log_capped`].
fn file_appender(dir: &Path, format: LogFormat) -> Result<log_files::LogFiles> {
    std::fs::create_dir_all(dir)
        .with_context(|| format!("could not create the log directory {}", dir.display()))?;
    log_files::LogFiles::open(
        dir,
        log_files::Limits::default(),
        format == LogFormat::Json,
        Box::new(std::time::SystemTime::now),
        Box::new(crate::clock::zone),
    )
    .map(|f| f.reporting_to(&FILE_LOG_CAPPED))
    .with_context(|| format!("could not open a log file in {}", dir.display()))
}

/// Install the global subscriber: the reloadable level filter (which also governs `extra` and
/// the in-memory [`crate::logbuf::LogBuffer`] behind [`LogReloadHandle::buffer`]; `extra` may
/// add its own per-layer filter on top), then either a daily rolling file in `log_path` in
/// `format` (`json`: one object per line) or stdout (always text). Timestamps are in the
/// process-wide zone ([`crate::clock`]): set it from the config before this call
/// ([`crate::clock::set`]); [`crate::clock::change`] applies a later one to the next event.
///
/// `log_path` is the config's: a relative one is resolved here ([`crate::resolve_path`]).
/// One that cannot be created or opened does not stop the program (CO-11): logging
/// falls back to stdout with a warning. Messages kept by [`crate::logbuf::early`] before this
/// call are logged right after it.
pub fn init_logging_opts(
    level: LogLevel,
    log_path: Option<&Path>,
    format: LogFormat,
    extra: Option<ExtraLogLayer>,
) -> Result<LogReloadHandle> {
    let (filter, handle) = reload::Layer::new(filter_for(level));
    let buffer = crate::logbuf::LogBuffer::default();
    let timer = crate::logbuf::LogTimer;
    let registry = tracing_subscriber::registry()
        .with(filter)
        .with(extra)
        .with(buffer.clone());
    let dir = log_path.map(crate::resolve_path);
    let appender = match dir.map(|dir| (file_appender(&dir, format), dir)) {
        Some((Ok(a), _)) => Some(a),
        Some((Err(e), dir)) => {
            crate::logbuf::early(
                tracing::Level::WARN,
                format!(
                    "{e:#}; logging to stdout instead. The folder is probably not writable by \
                     this account or on a missing drive; fix log_path ({}) or its permissions \
                     and restart the service or the program",
                    dir.display()
                ),
            );
            None
        }
        None => None,
    };
    let init_err = |e: tracing_subscriber::util::TryInitError| {
        anyhow::anyhow!(
            "could not set up logging: {e} (logging was already set up in this process); \
             this is a bug, please report it"
        )
    };
    match appender {
        Some(appender) => {
            let (writer, guard) = tracing_appender::non_blocking(appender);
            let file_layer = match format {
                LogFormat::Text => tracing_subscriber::fmt::layer()
                    .with_timer(timer)
                    .with_writer(writer)
                    .with_ansi(false)
                    .boxed(),
                LogFormat::Json => tracing_subscriber::fmt::layer()
                    .json()
                    .with_timer(timer)
                    .with_writer(writer)
                    .with_ansi(false)
                    .boxed(),
            };
            registry.with(file_layer).try_init().map_err(init_err)?;
            keep_log_guard(guard);
        }
        None => {
            registry
                .with(tracing_subscriber::fmt::layer().with_timer(timer))
                .try_init()
                .map_err(init_err)?;
        }
    }
    crate::logbuf::replay_early();
    Ok(LogReloadHandle {
        handle,
        level: Arc::new(std::sync::Mutex::new(level)),
        opened: (log_path.map(Path::to_path_buf), format),
        buffer,
        _detached: None,
    })
}

#[cfg(test)]
mod tests;
