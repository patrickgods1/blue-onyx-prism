//! Why the config file on disk is not the config in use, and the words for it: the log line (also
//! `fileError` of `GET /v1/config`), the pages' banner (`fileNotice`: a short line and what is
//! behind "More") and the error of a save that would have to go over the file ([`NotSaved`]).
//!
//! [`judge`] is the one check of the file's bytes, for the store's disk check, its start, a restart
//! and a save: a later format first (as [`Config::load`]: a value this version cannot parse is then
//! no typo), then the parse, `normalize` and `validate`.

use super::DISK_POLL;
use crate::config::Config;
use std::path::{Path, PathBuf};

/// What keeps the config file from being used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Problem {
    /// It does not parse, or a value is not valid (why): a save replaces it, after keeping a copy.
    Refused(String),
    /// A later version wrote it (its format): never replaced.
    LaterFormat(u64),
    /// It is there but cannot be read (the system's error): never replaced, since nobody can tell
    /// what it holds.
    Unreadable(String),
}

/// The config in `bytes`, normalized and valid, or why the service cannot use them.
pub(super) fn judge(bytes: &[u8]) -> Result<Config, Problem> {
    let refused = |what: &str, e: &dyn std::fmt::Display| {
        let e = e.to_string();
        Problem::Refused(format!("{what}: {}", e.trim_end_matches('.')))
    };
    let text = std::str::from_utf8(bytes).map_err(|e| refused("it is not UTF-8 text", &e))?;
    if let Some(found) = crate::config::later_format(text) {
        return Err(Problem::LaterFormat(found));
    }
    let mut config: Config = serde_json::from_str(text).map_err(|e| {
        let what = if e.is_data() {
            "a value in it is not of the kind its setting takes"
        } else {
            "it is not valid JSON (most likely a missing comma, quote or bracket)"
        };
        refused(what, &e)
    })?;
    config.normalize();
    config
        .validate()
        .map_err(|e| refused("a value in it is not allowed", &format!("{e:#}")))?;
    Ok(config)
}

/// The config file cannot be used, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileError {
    pub path: PathBuf,
    pub problem: Problem,
}

impl FileError {
    pub(super) fn new(path: &Path, problem: Problem) -> Self {
        Self {
            path: path.to_path_buf(),
            problem,
        }
    }

    /// A save replaces the file (after keeping a copy); otherwise every save is refused.
    pub fn save_replaces(&self) -> bool {
        matches!(self.problem, Problem::Refused(_))
    }

    /// The log line, and `fileError` of `GET /v1/config`.
    pub fn message(&self) -> String {
        let path = self.path.display();
        let secs = DISK_POLL.as_secs();
        match &self.problem {
            Problem::Refused(why) => format!(
                "config file {path} changed on disk but was not applied: {why}. The service keeps \
                 running with the previous config. Fix the file and save it again: it is re-read \
                 within {secs} s. A save from the web pages that changes a setting replaces the \
                 file with the running config, and first keeps a copy of it beside it, named \
                 .bad-<time> (one that changes nothing leaves the file as it is)."
            ),
            Problem::LaterFormat(found) => format!(
                "config file {path} changed on disk but was not applied: {}. The service keeps \
                 running with the previous config, and no setting can be saved while this file is \
                 there.",
                crate::config::newer_format_error(*found)
            ),
            Problem::Unreadable(why) => format!(
                "config file {path} cannot be read ({why}), so a change in it is not applied. The \
                 service keeps running with the config it has, and no setting can be saved. Give \
                 the account the service runs as the right to read the file, or close the program \
                 that holds it: it is tried again every {secs} s."
            ),
        }
    }

    /// The pages' banner in one line, for a reader who never saw the file.
    pub fn line(&self) -> &'static str {
        match self.problem {
            Problem::Refused(_) => {
                "The settings file was changed, but the service cannot use it. It keeps running \
                 with the settings it had."
            }
            Problem::LaterFormat(_) => {
                "The settings file comes from a later version of Blue Onyx Prism, so this version \
                 cannot use it. It keeps running with the settings it had."
            }
            Problem::Unreadable(_) => {
                "The service cannot read its settings file. It keeps running with the settings it \
                 had."
            }
        }
    }

    /// What the banner shows behind "More", a paragraph each: the reason, the file, what to do.
    pub fn details(&self) -> Vec<String> {
        let secs = DISK_POLL.as_secs();
        let start = "the service may not start again after a restart of this computer";
        let (why, todo) = match &self.problem {
            Problem::Refused(why) => (
                format!("What is wrong: {why}."),
                vec![
                    format!(
                        "Fix the file and save it: it is read again within {secs} s. Until then \
                         {start}."
                    ),
                    "Saving a setting on any page replaces the file with the settings in use. A \
                     copy of your file is kept beside it, with .bad- and the time at the end of \
                     its name."
                        .to_string(),
                ],
            ),
            Problem::LaterFormat(found) => (
                format!(
                    "What is wrong: the file has format {found}, and this version reads format {} \
                     and older.",
                    crate::config::CONFIG_FORMAT
                ),
                vec![format!(
                    "Install the later version again, or put back a copy of the file from before \
                     the upgrade. Until then no setting can be saved, and {start}."
                )],
            ),
            Problem::Unreadable(why) => (
                format!("What is wrong: {why}."),
                vec![format!(
                    "Give the account the service runs as the right to read the file, or close \
                     the program that holds it: it is tried again every {secs} s. Until then no \
                     setting can be saved, and {start}."
                )],
            ),
        };
        let mut out = vec![why, format!("File: {}", self.path.display())];
        out.extend(todo);
        out
    }

    /// The error of a save that must not go over the file.
    pub(super) fn not_saved(&self) -> NotSaved {
        let path = self.path.display();
        NotSaved(match &self.problem {
            Problem::LaterFormat(found) => format!(
                "the config file {path} was not saved: {}",
                crate::config::newer_format_error(*found)
            ),
            // A refused file is replaced, so only the unreadable one gets here.
            Problem::Refused(why) | Problem::Unreadable(why) => format!(
                "the config file {path} was not saved: the service cannot read what is in it now \
                 ({why}), and a save would replace it unseen. Give the account the service runs as \
                 the right to read the file, or close the program that holds it, then save again; \
                 or move the file away, and the next save writes a new one"
            ),
        })
    }
}

/// A save refused because of the file it would replace, not because of a submitted value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotSaved(pub(super) String);

impl std::fmt::Display for NotSaved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotSaved {}
