//! The memory commit check before a job starts a Python model process (Windows): auto-label, the
//! overlap check, the dataset check (its fold training and its closer look) and an import's
//! SigLIP 2 selection. A job whose estimated commit ([`Need`]) does not fit what is free now plus
//! what the paging files may still grow by ([`Headroom`]) is refused with what happened, why and
//! what to do ([`problem`], pure), before any Python process is spawned.
//!
//! Why: Windows grows a paging file whose maximum is above its current size when the commit charge
//! nears the limit, in jumps of about 2 to 5.5 GB, until its drive is nearly full. The paging file
//! is usually on the system drive, which on a Blue Iris box often holds the recordings too: an
//! auto-label run (SAM 3 + RF-DETR L + Qwen3-VL 2B + SigLIP 2) grew `c:\pagefile.sys` to its 24 GB
//! maximum and left C: with 236 MB free (2026-11-18). So growth counts only while
//! [`PAGING_DISK_MARGIN_BYTES`] stay free on the file's drive, the rule `training::workers_for`
//! applies to data loader workers ([`growable_bytes`]).
//!
//! The rule: refused when `need + COMMIT_SLACK_BYTES > free commit + growable`. Only on Windows:
//! Linux overcommits and macOS grows its swap, so there is no limit to plan against ([`problem`]
//! takes the OS, so it is tested everywhere). A failed reading refuses nothing ([`read`] is None):
//! the check is a guard in front of jobs that ran without it, and a reading that failed says
//! nothing about the memory; refusing then would block every such job on that machine with a
//! message whose numbers are unknown and whose advice may not apply. The job then runs as it did
//! before the check, and a real shortage still ends it with WinError 1455 (as `workers_for` falls
//! back to the cores rule without a reading).
//!
//! The needs of each job are named constants beside the job, with where each figure came from:
//! [`crate::training::autolabel::memory::commit_need`], [`crate::training::overlaps::zoom::commit_need`],
//! [`crate::training::refine::commit_need`], [`crate::training::import::commit_need`],
//! [`crate::training::trainer_commit_need`] (a training run, checked in `training::job`).
//!
//! **Start anyway.** Every checked job's request carries `ignore_memory_check` (opt-in, stored with
//! the queued task or run, never a config key): [`gate`] then lets a refused job start, warns once
//! with the same numbers ([`OVERRIDDEN_PREFIX`]) into the log and the job's own log, and the
//! task's summary says so ([`noting`]). Previews give the refusal and the checkbox's
//! words ([`preview`], [`Preview`]).

use crate::backend::memory::{self, Commit, PAGING_DISK_MARGIN_BYTES, PagingFile, growable_bytes};
use crate::training::task::{TaskOutcome, TaskReport};
use serde::{Deserialize, Serialize};

const GB: u64 = 1 << 30;

/// Commit kept spare on top of a job's estimate. Measured: an RF-DETR L + SigLIP 2 auto-label run
/// (about 4.6 GB, flat after loading) started with 5.05 GB of commit free (18.6 of 23.65 GB in use)
/// and Windows still grew the paging file by 2 GB, so 0.45 GB to spare was not enough (the load's
/// peak sits above its steady size, and Blue Iris and the service commit more while a job runs).
/// The 1 GB is an estimate above that.
pub const COMMIT_SLACK_BYTES: u64 = GB;

/// What a job will commit at its peak (Windows), with the words of its refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Need {
    /// The job, as a sentence's subject: "this auto-label run", "the overlap check".
    pub what: String,
    /// Estimated peak commit of its processes, bytes ([`COMMIT_SLACK_BYTES`] is added on top).
    pub bytes: u64,
    /// What it loads: "SAM 3 6.4 GB + RF-DETR L 2.6 GB".
    pub detail: String,
    /// A lighter run that needs less, as an action: "turn SAM 3 off". None: no lighter run.
    pub lighter: Option<String>,
}

/// A paging file's drive whose free space limits its growth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Drive {
    /// `C:`.
    pub name: String,
    /// Free bytes on it now.
    pub free: u64,
}

/// What a job can commit now (Windows): the free commit and how far the paging files may grow.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Headroom {
    /// The commit limit and what is free of it now.
    pub commit: Commit,
    /// Bytes the paging files may still grow by while [`PAGING_DISK_MARGIN_BYTES`] stay free on
    /// each drive ([`growable_bytes`]).
    pub growable: u64,
    /// Bytes they could grow by to their maximum sizes, whatever the free space (`growable` <=
    /// this).
    pub room: u64,
    /// The paging files configured (0: paging is off).
    pub files: usize,
    /// The drives whose free space less the margin holds the growth below `room`.
    pub limited: Vec<Drive>,
    /// A growable file whose drive or free space could not be read: what it adds is unknown, so
    /// nothing is refused ([`problem`]).
    pub unread: bool,
}

impl Headroom {
    /// [`Headroom`] of `commit` on a machine with `total_phys` of RAM and the paging `files`, each
    /// on the volume root `volume_of` names (`C:\`) with `free_space` bytes free there (pure).
    pub fn of(
        commit: Commit,
        total_phys: u64,
        files: &[PagingFile],
        volume_of: impl Fn(&PagingFile) -> Option<String>,
        free_space: impl Fn(&str) -> Option<u64>,
    ) -> Self {
        let grow = |free: &dyn Fn(&str) -> Option<u64>| {
            growable_bytes(files, commit.limit, total_phys, &volume_of, free)
        };
        let room = grow(&|_| Some(u64::MAX));
        let growable = grow(&|r| free_space(r));
        let mut roots: Vec<String> = Vec::new();
        let mut unread = false;
        for f in files {
            match volume_of(f) {
                Some(r) => {
                    let r = r.to_ascii_uppercase();
                    if !roots.contains(&r) {
                        roots.push(r);
                    }
                }
                None => unread |= !f.fixed(),
            }
        }
        let mut limited = Vec::new();
        for root in roots {
            // Only this volume's free space applies: does it hold the growth below the maxima?
            let capped = grow(&|r| {
                if r.eq_ignore_ascii_case(&root) {
                    free_space(r)
                } else {
                    Some(u64::MAX)
                }
            });
            if capped >= room {
                continue;
            }
            match free_space(&root) {
                Some(free) => limited.push(Drive {
                    name: root.trim_end_matches('\\').to_string(),
                    free,
                }),
                None => unread = true,
            }
        }
        Self {
            commit,
            growable,
            room,
            files: files.len(),
            limited,
            unread,
        }
    }

    /// Commit a job can take now: the free commit plus the growth.
    pub fn total(&self) -> u64 {
        self.commit.available.saturating_add(self.growable)
    }
}

/// `1.0 GB`-style text of `bytes`.
fn gb(bytes: u64) -> String {
    format!("{:.1} GB", super::gib(bytes))
}

/// "C:", "C: and D:", "C:, D: and E:".
fn and_list(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{} and {last}", init.join(", ")),
    }
}

/// Why `need` cannot start on `os` with `headroom`, or None: it fits (with
/// [`COMMIT_SLACK_BYTES`] to spare), the OS is not Windows, or the reading failed (None, or
/// [`Headroom::unread`]; see the module docs for why that refuses nothing). Pure.
///
/// The sentence says what the job needs, what is free, why the paging file cannot make up the
/// rest (a drive near its [`PAGING_DISK_MARGIN_BYTES`], a fixed or full-size file, no paging
/// file), and what to do, ending "then start the job again".
pub fn problem(os: &str, need: &Need, headroom: Option<&Headroom>) -> Option<String> {
    if os != "windows" {
        return None;
    }
    let h = headroom?;
    let want = need.bytes.saturating_add(COMMIT_SLACK_BYTES);
    if want <= h.total() || h.unread {
        return None;
    }
    let margin = PAGING_DISK_MARGIN_BYTES / GB;
    let mut actions: Vec<String> = Vec::new();
    let paging = if !h.limited.is_empty() {
        let names: Vec<String> = h.limited.iter().map(|d| d.name.clone()).collect();
        let (file, there) = if names.len() == 1 {
            ("the paging file", "there")
        } else {
            ("the paging files", "on each")
        };
        let frees: Vec<String> = h
            .limited
            .iter()
            .map(|d| {
                if names.len() == 1 {
                    gb(d.free)
                } else {
                    format!("{} {}", d.name, gb(d.free))
                }
            })
            .collect();
        let by = if h.growable > 0 {
            format!(" by only {} more", gb(h.growable))
        } else {
            " only".to_string()
        };
        let on = and_list(&names);
        actions.push(format!("free space on {on}"));
        actions.push(format!("put {file} on another drive"));
        format!(
            " and {file} on {on} can grow{by} while {margin} GB stays free {there} ({} free now)",
            and_list(&frees)
        )
    } else if h.files == 0 {
        actions.push("close programs that use memory".into());
        actions.push("turn on a paging file on a drive with room to spare".into());
        " and paging is off".to_string()
    } else if h.room == 0 {
        actions.push("close programs that use memory".into());
        actions
            .push("let Windows manage the paging file size on a drive with room to spare".into());
        " and the paging file cannot grow (a fixed size, or at its maximum)".to_string()
    } else {
        actions.push("close programs that use memory".into());
        actions.push("raise the paging file's maximum size on a drive with room to spare".into());
        format!(
            " and the paging file can grow by only {} more (its maximum size)",
            gb(h.room)
        )
    };
    actions.extend(need.lighter.clone());
    let mut first = and_or(&actions);
    if let Some(c) = first.get(..1).map(str::to_ascii_uppercase) {
        first.replace_range(..1, &c);
    }
    Some(format!(
        "{} needs about {} of memory commit ({}, {} kept spare); {} is free{paging}. {first}, \
         then start the job again.",
        need.what,
        gb(want),
        need.detail,
        gb(COMMIT_SLACK_BYTES),
        gb(h.commit.available),
    ))
}

/// "a", "a or b", "a, b or c".
fn and_or(items: &[String]) -> String {
    match items {
        [] => String::new(),
        [one] => one.clone(),
        [init @ .., last] => format!("{}, or {last}", init.join(", ")),
    }
}

/// This machine's [`Headroom`] now: the commit (`GlobalMemoryStatusEx`), the registry's paging
/// files and each one's drive free space. None off Windows or when the commit, the RAM or the
/// registry cannot be read (nothing is refused then; see the module docs). Not cached.
pub fn read() -> Option<Headroom> {
    let commit = crate::system_info::commit()?;
    let physical = crate::system_info::physical()?;
    let (files, existing) = memory::paging_registry()?;
    let system_drive = std::env::var("SystemDrive").ok();
    Some(Headroom::of(
        commit,
        physical.total,
        &files,
        |f| memory::volume_root(f, &existing, system_drive.as_deref()),
        |root| fs4::available_space(root).ok(),
    ))
}

/// The reading jobs and previews use: [`read`], except in unit tests, where it is what the test's
/// thread set ([`tests_reading::set`], none by default), so no test depends on the host's memory.
pub fn now() -> Option<Headroom> {
    #[cfg(test)]
    {
        tests_reading::get()
    }
    #[cfg(not(test))]
    {
        read()
    }
}

/// [`problem`] of `need` with a reading of this machine (a job's [`now`] seam). A reading exists
/// only on Windows ([`read`] is None elsewhere, since `GlobalMemoryStatusEx` is the source), so a
/// reading is judged as Windows: a job test with a faked reading means the same on every OS.
pub fn refusal(need: &Need, reading: Option<&Headroom>) -> Option<String> {
    problem("windows", need, reading)
}

/// [`refusal`] of `need` on this machine now ([`now`]).
pub fn refusal_now(need: &Need) -> Option<String> {
    refusal(need, now().as_ref())
}

/// A job's refusal at its start ends with how to override it.
pub const OVERRIDE_HINT: &str =
    "To start it anyway, tick Start anyway beside its preview, or pass --ignore-memory-check.";

/// The start of the warning an overridden job logs (the rest is its refusal).
pub const OVERRIDDEN_PREFIX: &str = "memory check overridden: ";

/// What an overridden task's summary ends with ([`noting`]).
pub const OVERRIDDEN_NOTE: &str = "the memory check was overridden (Start anyway)";

/// What a preview shows when a start now would be refused: the refusal and the words of the
/// unticked "Start anyway" checkbox beside it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Preview {
    pub refusal: String,
    pub override_label: String,
}

impl Headroom {
    /// The words of the "Start anyway" checkbox: what overriding risks with this reading.
    pub fn override_label(&self) -> String {
        let margin = PAGING_DISK_MARGIN_BYTES / GB;
        if self.limited.is_empty() {
            return "Start anyway: this job may run out of memory commit (the paging file cannot \
                    grow)"
                .to_string();
        }
        let names: Vec<String> = self.limited.iter().map(|d| d.name.clone()).collect();
        format!(
            "Start anyway: this job may grow the paging file into the last {margin} GB of {}",
            and_list(&names)
        )
    }
}

/// [`Preview`] of `need` with `reading`: None when nothing would be refused ([`refusal`]).
pub fn preview(need: &Need, reading: Option<&Headroom>) -> Option<Preview> {
    let refusal = refusal(need, reading)?;
    Some(Preview {
        refusal,
        override_label: reading.map(Headroom::override_label).unwrap_or_default(),
    })
}

/// [`preview`] on this machine now ([`now`]).
pub fn preview_now(need: &Need) -> Option<Preview> {
    preview(need, now().as_ref())
}

/// What the check decides at a job's start ([`decide`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Decision {
    /// It fits, or there is nothing to judge (off Windows, no reading).
    Run,
    /// Refused: the message, ending with [`OVERRIDE_HINT`].
    Refused(String),
    /// It would be refused, and the request says start anyway: the warning line
    /// ([`OVERRIDDEN_PREFIX`] + the refusal).
    Overridden(String),
}

/// The decision for `need` with `reading` when the request's `ignore_memory_check` is `ignore`
/// (pure).
pub fn decide(need: &Need, reading: Option<&Headroom>, ignore: bool) -> Decision {
    match refusal(need, reading) {
        None => Decision::Run,
        Some(why) if ignore => Decision::Overridden(format!("{OVERRIDDEN_PREFIX}{why}")),
        Some(why) => Decision::Refused(format!("{why} {OVERRIDE_HINT}")),
    }
}

/// [`decide`] at a job's start: an error for a refusal; for an override, one warning in the log
/// and the same line through `line` (the job's own log); true when overridden.
pub fn gate(
    need: &Need,
    reading: Option<&Headroom>,
    ignore: bool,
    line: &mut dyn FnMut(&str),
) -> anyhow::Result<bool> {
    match decide(need, reading, ignore) {
        Decision::Run => Ok(false),
        Decision::Refused(why) => Err(anyhow::anyhow!(why)),
        Decision::Overridden(warn) => {
            tracing::warn!("{warn}");
            line(&warn);
            Ok(true)
        }
    }
}

/// [`gate`] reporting its line as a task's [`TaskReport::Line`].
pub fn gate_task(
    need: &Need,
    reading: Option<&Headroom>,
    ignore: bool,
    report: &mut dyn FnMut(TaskReport<'_>),
) -> anyhow::Result<bool> {
    gate(need, reading, ignore, &mut |l| report(TaskReport::Line(l)))
}

/// Runs a task's `stages`, reporting to `report`; when they reported an overridden check, the summary
/// of what they return says so ([`OVERRIDDEN_NOTE`]).
pub fn noting(
    report: &mut dyn FnMut(TaskReport<'_>),
    stages: impl FnOnce(&mut dyn FnMut(TaskReport<'_>)) -> anyhow::Result<TaskOutcome>,
) -> anyhow::Result<TaskOutcome> {
    let mut overridden = false;
    let r = stages(&mut |p: TaskReport<'_>| {
        watch(&p, &mut overridden);
        report(p);
    });
    noted(r, overridden)
}

/// Notes in `seen` whether `p` is the line of an overridden check.
fn watch(p: &TaskReport<'_>, seen: &mut bool) {
    if let TaskReport::Line(l) = p
        && l.starts_with(OVERRIDDEN_PREFIX)
    {
        *seen = true;
    }
}

/// `r` with [`OVERRIDDEN_NOTE`] at the end of its summary when the check was `overridden`.
fn noted(r: anyhow::Result<TaskOutcome>, overridden: bool) -> anyhow::Result<TaskOutcome> {
    r.map(|mut o| {
        if overridden {
            o.summary = if o.summary.is_empty() {
                OVERRIDDEN_NOTE.to_string()
            } else {
                format!("{}; {OVERRIDDEN_NOTE}", o.summary)
            };
        }
        o
    })
}

/// A reading that judges nothing: for a run whose need was checked already (a dataset check's
/// fold models, checked by the check before its first fold).
pub fn checked_already() -> Option<Headroom> {
    None
}

/// The reading [`now`] gives in unit tests: per thread, none by default.
#[cfg(test)]
pub(crate) mod tests_reading {
    use super::Headroom;
    use std::cell::RefCell;

    thread_local! {
        static READING: RefCell<Option<Headroom>> = const { RefCell::new(None) };
    }

    pub(crate) fn get() -> Option<Headroom> {
        READING.with(|r| r.borrow().clone())
    }

    /// Set (or clear) it for this thread.
    pub(crate) fn set(h: Option<Headroom>) {
        READING.with(|r| *r.borrow_mut() = h);
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
pub(crate) mod tests;
