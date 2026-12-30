//! Why the config file on disk is not the config in use, and the words for it: the log line (also
//! `fileError` of `GET /v1/config`), the pages' banner and the question before a save over the file
//! (`fileNotice`), the error of a save that must not go over it ([`NotSaved`]), and where a save put
//! the file it replaced ([`Replaced`]).
//!
//! [`judge`] is the one check of the file's bytes, for [`Config::load`], the store's disk check, a
//! restart and a save, so the start and the banner name the same reason.

use super::{DISK_POLL, REPLACED_SHOWN};
use crate::config::Config;
use std::path::{Path, PathBuf};
use std::time::Instant;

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

fn refused(what: &str, e: &dyn std::fmt::Display) -> Problem {
    let e = e.to_string();
    Problem::Refused(format!("{what}: {}", e.trim_end_matches('.')))
}

/// The config in `bytes`, normalized and valid, with its text; or why the service cannot use them.
pub(crate) fn judge(bytes: &[u8]) -> Result<(Config, &str), Problem> {
    let (config, text) = parse(bytes)?;
    validate(&config)?;
    Ok((config, text))
}

/// The half of [`judge`] that is the same for the same bytes, its warnings included (a value that is
/// replaced by its default, a moved port).
pub(super) fn parse(bytes: &[u8]) -> Result<(Config, &str), Problem> {
    let text = std::str::from_utf8(without_bom(bytes))
        .map_err(|e| refused("it is not UTF-8 text (save it with the encoding UTF-8)", &e))?;
    // Before the parse: a later format may hold a value this version cannot parse, which is then no
    // typo to look for.
    if let Some(found) = crate::config::later_format(text) {
        return Err(Problem::LaterFormat(found));
    }
    if text.trim().is_empty() {
        return Err(Problem::Refused("the file is empty".into()));
    }
    let mut config: Config =
        serde_json::from_str(text).map_err(|e| Problem::Refused(not_json(&e)))?;
    config.normalize();
    Ok((config, text))
}

/// The other half, whose answer can change while the file does not: it looks at the folders the
/// config names. It runs at every check of a refused file, so what it logs is logged once per
/// process (`config::validate::first_self_overlap`).
pub(super) fn validate(config: &Config) -> Result<(), Problem> {
    config
        .validate()
        .map_err(|e| refused("a value in it is not allowed", &format!("{e:#}")))
}

/// The parser's error for a person: what to look for, then its own text with the place, where the
/// kinds of value have no name of the program's.
fn not_json(e: &serde_json::Error) -> String {
    let text = e.to_string();
    if !e.is_data() {
        let what = if text.starts_with("invalid escape") {
            r"a backslash in it is not written twice (write C:\\folder or C:/folder)"
        } else {
            "it is not valid JSON (most likely a missing comma, quote or bracket; look at the end of \
             the line above too)"
        };
        return format!("{what}: {text}");
    }
    let text = match text.rsplit_once(", expected ") {
        Some((found, expected)) => {
            let (kind, at) = expected
                .find(" at line ")
                .map_or((expected, ""), |i| expected.split_at(i));
            let kind = match kind {
                "u8" | "u16" | "u32" | "u64" | "usize" | "i8" | "i16" | "i32" | "i64" | "isize" => {
                    "a whole number"
                }
                "f32" | "f64" => "a number",
                "a boolean" => "true or false",
                other => other,
            };
            format!("{found}, expected {kind}{at}")
        }
        None => text,
    };
    format!("a value in it is not of the kind its setting takes: {text}")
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
             edited file is kept beside it as a copy. To repair the file yourself, choose Cancel. \
             Save anyway?",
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
}

/// A save refused because of the file it would replace, not because of a submitted value.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NotSaved(String);

impl NotSaved {
    /// An editor may be in the middle of writing the file.
    pub(super) fn being_written() -> Self {
        Self(
            "The config file is being written right now. Nothing was saved; save again in a few \
             seconds"
                .into(),
        )
    }

    /// No copy could be kept (`e`) of the file at `path`, which has `error` or changes that are not
    /// in use.
    pub(super) fn no_copy(path: &Path, error: Option<&FileError>, e: &std::io::Error) -> Self {
        let why = match error.map(|e| &e.problem) {
            Some(Problem::Refused(why)) => format!("the service cannot use it as it is: {why}"),
            _ => "it has changes that are not in use".into(),
        };
        Self(format!(
            "a save replaces the config file {} ({why}), and no copy of it could be kept beside it \
             ({e}), so nothing was changed. Fix the file, or make room and let the service write in \
             its folder, then save again",
            path.display()
        ))
    }
}

impl std::fmt::Display for NotSaved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for NotSaved {}

/// A file a save replaced that was not the store's own, for the answer to the save, the log and, for
/// a while, every page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replaced {
    /// Where the file is kept.
    pub copy: PathBuf,
    /// The service could use it, and did not yet: a restart failed with it, or it was changed right
    /// before the save.
    pub(super) usable: bool,
    /// The pages say it until then.
    pub(super) until: Instant,
}

impl Replaced {
    /// What happened, and where the file is.
    pub fn line(&self) -> String {
        let was = if self.usable {
            "held changes that were not in use"
        } else {
            "could not be used"
        };
        format!(
            "The config file {was} and was replaced by a save. Your edited file is kept as {}.",
            self.copy.display()
        )
    }

    /// What the pages show behind "More".
    pub fn details(&self) -> Vec<String> {
        vec![format!(
            "If you still want your edits, copy them from there into the config file, or set them on \
             the pages. This note goes away {} minutes after the save.",
            REPLACED_SHOWN.as_secs() / 60
        )]
    }
}
