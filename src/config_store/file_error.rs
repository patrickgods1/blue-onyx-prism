//! Why the config file on disk is not the config in use, and the words for it: the log line (also
//! `fileError` of `GET /v1/config`), the pages' banner and the question before a save over the file
//! (`fileNotice`), and the error of a save that must not go over it ([`NotSaved`]).
//!
//! [`judge`] is the one check of the file's bytes, for [`Config::load`], the store's disk check, a
//! restart and a save, so the start and the banner name the same reason.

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

/// `bytes` without the UTF-8 byte order mark that some Windows editors write first; no JSON parser
/// here takes it.
pub(crate) fn without_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(bytes)
}

/// The config in `bytes`, normalized and valid, with its text; or why the service cannot use them.
/// The verdict on the same bytes can change: `validate` looks at the folders they name.
pub(crate) fn judge(bytes: &[u8]) -> Result<(Config, &str), Problem> {
    let refused = |what: &str, e: &dyn std::fmt::Display| {
        let e = e.to_string();
        Problem::Refused(format!("{what}: {}", e.trim_end_matches('.')))
    };
    let text = std::str::from_utf8(without_bom(bytes))
        .map_err(|e| refused("it is not UTF-8 text (save it with the encoding UTF-8)", &e))?;
    // Before the parse: a later format may hold a value this version cannot parse, which is then no
    // typo to look for.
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
    Ok((config, text))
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
                "The config file was changed, but the service cannot use it. It keeps running with \
                 the settings it had."
            }
            Problem::LaterFormat(_) => {
                "The config file comes from a later version of Blue Onyx Prism, so this version \
                 cannot use it. It keeps running with the settings it had."
            }
            Problem::Unreadable(_) => {
                "The service cannot read its config file. It keeps running with the settings it had."
            }
        }
    }

    /// What the banner shows behind "More", a paragraph each: the reason, the file, what to do.
    pub fn details(&self) -> Vec<String> {
        let secs = DISK_POLL.as_secs();
        let start = "the service does not start again once it has stopped, for example when this \
                     computer restarts";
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

    /// What the Config page asks before a save, when a save replaces the file; None when every save
    /// is refused ([`Self::not_saved`]), which says why itself.
    pub fn save_question(&self) -> Option<&'static str> {
        matches!(self.problem, Problem::Refused(_)).then_some(
            "The service cannot use the config file as it is now. A save that changes a setting \
             replaces the file with the settings in use, without the edits you made in it. Your \
             edited file is kept beside it as a copy. Save anyway?",
        )
    }

    /// The error of a save, when the file must not be replaced; None when it may be, after a copy.
    pub(super) fn not_saved(&self) -> Option<NotSaved> {
        let path = self.path.display();
        match &self.problem {
            Problem::Refused(_) => None,
            Problem::LaterFormat(found) => Some(NotSaved(format!(
                "no setting can be saved while the config file {path} is there: {}",
                crate::config::newer_format_error(*found)
            ))),
            Problem::Unreadable(why) => Some(NotSaved(format!(
                "the service cannot read the config file {path} now ({why}), and does not replace \
                 what it has not read. Give the account the service runs as the right to read the \
                 file, or close the program that holds it, then save again; or move the file away, \
                 and the next save writes a new one"
            ))),
        }
    }

    /// The error of a save, when the copy of the file it would replace could not be kept (`e`).
    pub(super) fn no_copy(&self, e: &std::io::Error) -> NotSaved {
        let why = match &self.problem {
            Problem::Refused(why) | Problem::Unreadable(why) => why.clone(),
            Problem::LaterFormat(found) => crate::config::newer_format_error(*found).to_string(),
        };
        NotSaved(format!(
            "the service cannot use the config file {} as it is ({why}), and no copy of it could \
             be kept beside it ({e}), so nothing was changed. Fix the file, or make room and let \
             the service write in its folder, then save again",
            self.path.display()
        ))
    }
}

/// A save refused because of the file it would replace, not because of a submitted value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotSaved(String);

impl std::fmt::Display for NotSaved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotSaved {}

/// What a save's answer says when it replaced a file the service could not use, now kept as `copy`.
pub(super) fn replaced_note(copy: &Path) -> String {
    format!(
        "The config file could not be used and was replaced. Your edited file is kept as {}: copy \
         your edits from there if you still want them.",
        copy.display()
    )
}
