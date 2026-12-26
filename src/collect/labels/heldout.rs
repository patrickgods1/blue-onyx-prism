//! Camera days held out for good: `<review dir>/heldout-days.json` ([`FILE`], docs/training/export.md
//! "Camera days held out for good"). The split of an export ([`super::export::assign_splits`]) hashes each camera day, so
//! by chance a camera can have no held-out day at all, and a benchmark of a custom model then never
//! sees it. This list makes the held-out set grow only: a day once held out stays held out in every
//! later export of the default split, and a training run holds it out even from an older export
//! that still had it in train (`training::dataset::Options::frozen_heldout`).
//!
//! - [`decide`] (pure): the export's split is today's hash split plus every listed day; a camera
//!   with fewer than [`MIN_HELDOUT_DAYS_PER_CAMERA`] held-out days gets more of its days, those no
//!   training run has seen or may see (`seen`, `training::seen_days`) first by lowest hash, never its
//!   last training day of the export. What it cannot reach is reported ([`Short`]).
//! - Only an export of the default split (default `holdout_fraction`, no named camera or day) that
//!   names no class ([`adds_days`]) adds days: its hash picks and the camera-minimum top-ups, never a
//!   day in `seen`. Other exports use their own split plus the listed days and write nothing: the days
//!   that hold a rare class are few, and each export filtered for it would take more of them from
//!   training for good. A refine fold export or any other selection without a [`HeldoutPolicy`] never
//!   reads or writes the list.
//! - A listed day that gave the export no frame, though a label file of it could not be used (it does
//!   not read, its class is not in the class list, it holds a pending box) or waits for review, counts
//!   as held out: none is added in its place. While its camera has fewer than two held-out days in the
//!   export, the report names the day. Skipped frames and deleted images are not coming back: a day
//!   left with only those counts for nothing. An export that names a class adds none, so it asks for no
//!   such day. When it would hold out none (two or more camera days, none of them listed or held out by
//!   its hash), it holds out one of its own.
//! - The file only grows. A file of a later version refuses the export as "newer"; a file that does
//!   not parse refuses it as "damaged" and is never moved aside or replaced: a shorter list would
//!   let held-out days flip to training.
//! - I/O ([`load`], [`update`], [`apply`]): one cross-process lock, [`LOCK_FILE`] at the review
//!   folder's root ([`crate::fsx::take_lock`], after this process's mutex, like the review
//!   queue's), waited for up to [`LOCK_WAIT`], held from the read to the rename of one update (the
//!   decision only, never a walk of the frames), never taken under the label lock. A lock that
//!   cannot work (a read-only share) refuses only an update that has days to add; a lock still held
//!   after the wait refuses.

use super::export::{
    ClassFilter, DEFAULT_HOLDOUT_FRACTION, Group, Split, SplitConfig, assign_splits, group_hash,
    hash_heldout,
};
use crate::fsx::{FileLock, Pauses, take_lock};
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::{Duration, SystemTime};

/// The list, at the review folder's root.
pub const FILE: &str = "heldout-days.json";
/// Its cross-process lock (zero bytes, never deleted).
pub const LOCK_FILE: &str = ".heldout-days.lock";
/// Version written; a later one is refused ([`load`]).
pub const VERSION: u32 = 1;
/// Fewest held-out camera days wanted per camera of an export: one day of a camera says little
/// (a single day's weather and light), two give its score a second, unrelated look.
pub const MIN_HELDOUT_DAYS_PER_CAMERA: usize = 2;
/// Longest wait for [`LOCK_FILE`]. An update holds it for a moment; running out means a
/// stopped process, and the export is refused rather than decided on a list that may be changing.
pub const LOCK_WAIT: Duration = Duration::from_secs(30);

/// Why a day is listed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Reason {
    /// The default split held it out: by its hash, or as the one day of an export that would hold none
    /// out ([`decide`]).
    Hash,
    /// Added so that its camera reaches [`MIN_HELDOUT_DAYS_PER_CAMERA`].
    CameraMinimum,
}

/// One listed camera day.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutDay {
    pub camera: String,
    pub date: String,
    /// When it was listed (UTC, RFC 3339).
    pub added: String,
    pub reason: Reason,
}

impl HeldoutDay {
    pub fn group(&self) -> Group {
        (self.camera.clone(), self.date.clone())
    }
}

/// [`FILE`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutFile {
    pub version: u32,
    /// In the order they were listed.
    pub days: Vec<HeldoutDay>,
}

impl Default for HeldoutFile {
    fn default() -> Self {
        Self {
            version: VERSION,
            days: Vec::new(),
        }
    }
}

impl HeldoutFile {
    /// The listed camera days.
    pub fn groups(&self) -> BTreeSet<Group> {
        self.days.iter().map(HeldoutDay::group).collect()
    }

    /// The `camera/day` keys of the listed days (`training::dataset::Options::frozen_heldout`).
    pub fn keys(&self) -> BTreeSet<String> {
        self.days
            .iter()
            .map(|d| format!("{}/{}", d.camera, d.date))
            .collect()
    }
}

/// How an export uses the list (`ExportRequest::heldout`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeldoutPolicy {
    /// The camera days a training run trained or validated on, or a queued one may
    /// (`training::seen_days`); None = that is not known for every run, so no day is added but those the
    /// hash holds out (another may have been trained on). Not asked for by an export that adds no day
    /// anyway ([`adds_days`]).
    pub seen: Option<BTreeSet<Group>>,
}

/// Which days [`decide`] may add to the list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Growth<'a> {
    /// The default split's picks, and more days for a camera under the minimum; none that is in here
    /// ([`HeldoutPolicy::seen`]).
    Unseen(&'a BTreeSet<Group>),
    /// Only the days that hash under the default fraction, which every default export holds out anyway:
    /// what past and queued training runs train on is not known.
    RunsUnread,
    /// None, and why, for [`Short::why`]: the caller only reads the list, the export names classes
    /// ([`adds_days`]), or it could not list every folder of the dataset. A camera with its held-out days
    /// in one looks like a camera without, and the split of the days that were read is not that of the
    /// whole dataset.
    Nothing(&'a str),
}

/// A camera of the export still under [`MIN_HELDOUT_DAYS_PER_CAMERA`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Short {
    pub camera: String,
    /// Its held-out days in this export.
    pub held: usize,
    pub wanted: usize,
    /// Why no more could be held out, with the next action.
    pub why: String,
}

/// What [`decide`] chose.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decision {
    /// The split of every group of the export.
    pub splits: BTreeMap<Group, Split>,
    /// Days to list, sorted: held out by this export's default split and not listed yet, or added
    /// for the camera minimum; never a day a run has seen. Empty for an export of other split settings
    /// and with [`Growth::Nothing`].
    pub added: Vec<(Group, Reason)>,
    /// Cameras under the minimum (default split only).
    pub short: Vec<Short>,
}

/// Whether `cfg` is the default split: the default fraction, no camera or day named.
fn is_default_split(cfg: &SplitConfig) -> bool {
    cfg.holdout_cameras.is_empty()
        && cfg.holdout_days.is_empty()
        && (cfg.holdout_fraction - DEFAULT_HOLDOUT_FRACTION).abs() < f32::EPSILON
}

/// Whether an export may add days to the list: the default split and no class named. Leaving out the
/// frames confirmed empty names no class.
pub fn adds_days(cfg: &SplitConfig, filter: &ClassFilter) -> bool {
    is_default_split(cfg) && filter.labels.is_empty()
}

/// The split of `groups` (see the module doc): [`assign_splits`] with `cfg`, every `listed` day
/// held out, and for the default split the days `growth` allows ([`Growth`]). `label_days` are the
/// camera days with a label file that may give a frame again
/// ([`super::export::Selection::label_days`]; empty for an export that may not add days, [`adds_days`]):
/// a listed one that is not in `groups` counts as held out.
///
/// When no day hashes under the default fraction, [`assign_splits`] holds out the lowest-hash one, so
/// that there is a held-out side. Here that comes last, and only when no listed day and no top-up is
/// that side: then it is the lowest-hash day no run has seen, and none when all were (a run then holds
/// out a share itself). Without [`Growth::Unseen`] nobody says what the runs have seen: it is the
/// lowest-hash day, held out for this export only.
///
/// The "one group each side" guard of the hash split never moves a listed day to train: when the
/// listed days leave nothing in train, the highest-hash day that is not listed trains. Pure.
pub fn decide(
    groups: &BTreeSet<Group>,
    label_days: &BTreeSet<Group>,
    cfg: &SplitConfig,
    listed: &BTreeSet<Group>,
    growth: Growth<'_>,
) -> Decision {
    let mut splits = assign_splits(groups, cfg);
    let default = is_default_split(cfg);
    let fraction = f64::from(cfg.holdout_fraction);
    // The day held out in place of a hash day trains until the others are decided.
    let no_hash_day = default && !groups.iter().any(|g| hash_heldout(&g.0, &g.1, fraction));
    if no_hash_day {
        splits.values_mut().for_each(|s| *s = Split::Train);
    }
    for g in groups.intersection(listed) {
        splits.insert(g.clone(), Split::Val);
    }
    let explicit = !cfg.holdout_cameras.is_empty() || !cfg.holdout_days.is_empty();
    if !explicit
        && cfg.holdout_fraction > 0.0
        && groups.len() >= 2
        && !splits.values().any(|s| *s == Split::Train)
        && let Some(g) = groups
            .iter()
            .filter(|g| !listed.contains(*g))
            .max_by_key(|g| (group_hash(g), (*g).clone()))
    {
        splits.insert(g.clone(), Split::Train);
    }
    if !default {
        return Decision {
            splits,
            added: Vec::new(),
            short: Vec::new(),
        };
    }
    // Listed days that may give a frame again but gave this export none.
    let away: BTreeSet<&Group> = label_days
        .iter()
        .filter(|g| listed.contains(*g) && !groups.contains(*g))
        .collect();
    let away_of = |camera: &str| -> Vec<String> {
        let here = away.iter().filter(|g| g.0 == camera);
        here.map(|g| g.1.clone()).collect()
    };
    let cameras: BTreeSet<&str> = groups
        .iter()
        .chain(away.iter().copied())
        .map(|g| g.0.as_str())
        .collect();
    let mut topped: BTreeSet<Group> = BTreeSet::new();
    if let Growth::Unseen(seen) = growth {
        for camera in &cameras {
            let held = away_of(camera).len() + days_of(&splits, camera, Split::Val).len();
            let train = days_of(&splits, camera, Split::Train);
            // Never the camera's last training day of the export.
            let most = train.len().saturating_sub(1);
            let wanted = MIN_HELDOUT_DAYS_PER_CAMERA.saturating_sub(held).min(most);
            let unseen = train.into_iter().filter(|g| !seen.contains(g));
            for g in unseen.take(wanted) {
                splits.insert(g.clone(), Split::Val);
                topped.insert(g);
            }
        }
    }
    // The day held out only for the export to have a held-out side.
    let mut only_side: Option<Group> = None;
    let held_out = !away.is_empty() || splits.values().any(|s| *s == Split::Val);
    if no_hash_day && groups.len() >= 2 && !held_out {
        let none = BTreeSet::new();
        let seen = match growth {
            Growth::Unseen(seen) => seen,
            Growth::RunsUnread | Growth::Nothing(_) => &none,
        };
        only_side = groups
            .difference(seen)
            .min_by_key(|g| (group_hash(g), (*g).clone()))
            .cloned();
        splits.extend(only_side.clone().map(|g| (g, Split::Val)));
    }
    let mut short = Vec::new();
    for camera in cameras {
        let held = days_of(&splits, camera, Split::Val).len();
        if held >= MIN_HELDOUT_DAYS_PER_CAMERA {
            continue;
        }
        let away_here = away_of(camera);
        let mut why = Vec::new();
        if !away_here.is_empty() {
            why.push(format!(
                "no frame of the {camera} day(s) {}, held out for good, is in this export: the frames \
                 could not be used (the warnings name them) or wait for review; put that right or \
                 review them, then export again",
                super::bulk::first_names(&away_here)
            ));
        }
        if held + away_here.len() < MIN_HELDOUT_DAYS_PER_CAMERA {
            let left = days_of(&splits, camera, Split::Train);
            why.push(no_more(camera, held, !away_here.is_empty(), &left, growth));
        }
        short.push(Short {
            camera: camera.to_string(),
            held,
            wanted: MIN_HELDOUT_DAYS_PER_CAMERA,
            why: why.join("; "),
        });
    }
    let may_list = |g: &Group| match growth {
        Growth::Unseen(seen) => !seen.contains(g),
        Growth::RunsUnread => only_side.as_ref() != Some(g),
        Growth::Nothing(_) => false,
    };
    let added = splits
        .iter()
        .filter(|(g, s)| **s == Split::Val && !listed.contains(*g) && may_list(g))
        .map(|(g, _)| {
            let reason = if topped.contains(g) {
                Reason::CameraMinimum
            } else {
                Reason::Hash
            };
            (g.clone(), reason)
        })
        .collect();
    Decision {
        splits,
        added,
        short,
    }
}

/// The days of `camera` on `side`, lowest hash first.
fn days_of(splits: &BTreeMap<Group, Split>, camera: &str, side: Split) -> Vec<Group> {
    let mut days: Vec<Group> = splits
        .iter()
        .filter(|(g, s)| g.0 == camera && **s == side)
        .map(|(g, _)| g.clone())
        .collect();
    days.sort_by_key(|g| (group_hash(g), g.clone()));
    days
}

/// Why no more days of `camera` could be held out, with the next action ([`Short::why`]): `held` are, `left`
/// train, and `away` says whether listed days of it gave the export no frame.
fn no_more(camera: &str, held: usize, away: bool, left: &[Group], growth: Growth<'_>) -> String {
    match growth {
        Growth::Nothing(why) => why.to_string(),
        Growth::RunsUnread => "the list of training runs, their frame lists or the exports a \
             queued run will train on could not all be read, so no other day was added (one may have \
             been trained on); the log names what could not be read"
            .to_string(),
        Growth::Unseen(_) if left.is_empty() && held == 0 => {
            format!("no other day of {camera} is in this export; review more days of {camera}")
        }
        Growth::Unseen(_) if left.is_empty() => format!(
            "only {held} reviewed {camera} day(s), all held out; review more days of {camera}"
        ),
        Growth::Unseen(seen) if left.iter().all(|g| seen.contains(g)) => {
            let other = if held > 0 || away { "other " } else { "" };
            format!(
                "every {other}reviewed {camera} day was trained on, or may be by a queued run; \
                 review a newer day"
            )
        }
        Growth::Unseen(_) => format!(
            "its one training day of this export stays in training; review another day of {camera}"
        ),
    }
}

/// The list in the review folder `dir`: an empty one when there is no file. A file of a later
/// version is refused as newer, one that does not parse as damaged, one that cannot be read as
/// such; none is touched.
pub fn load(dir: &Path) -> Result<HeldoutFile> {
    let path = dir.join(FILE);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(HeldoutFile::default()),
        Err(e) => bail!(
            "{} does not read ({e}): it lists the camera days held out for good, so nothing is \
             exported without it; check the folder's permissions and the drive, then export again",
            path.display()
        ),
    };
    parse(&path, &bytes)
}

/// The list in `bytes`, read from `path` ([`FILE`]): refused as [`load`] says when it is newer or
/// damaged. For a reader that has to tell those from a file it could not read.
pub fn parse(path: &Path, bytes: &[u8]) -> Result<HeldoutFile> {
    let damaged = |why: String| {
        anyhow::anyhow!(
            "{} is damaged ({why}): it lists the camera days held out for good, and a shorter \
             list would move held-out days to training, so it is never replaced or moved aside; \
             restore it from a backup or fix it by hand ({{\"version\":1,\"days\":[...]}}), then \
             export again",
            path.display()
        )
    };
    let value: serde_json::Value =
        serde_json::from_slice(bytes).map_err(|e| damaged(e.to_string()))?;
    let version = value.get("version").and_then(serde_json::Value::as_u64);
    match version {
        Some(v) if v > u64::from(VERSION) => bail!(
            "{} is newer (version {v}) than this build reads ({VERSION}): a newer Blue Onyx Prism \
             wrote it; update this one to export, the file stays as it is",
            path.display()
        ),
        Some(v) if v == u64::from(VERSION) => {}
        _ => return Err(damaged("no version 1".into())),
    }
    let mut file: HeldoutFile =
        serde_json::from_value(value).map_err(|e| damaged(e.to_string()))?;
    // A day listed twice counts once (its first listing).
    let mut once = BTreeSet::new();
    file.days.retain(|d| once.insert(d.group()));
    Ok(file)
}

/// Serializes this process's updates. Taken before [`LOCK_FILE`].
static HELDOUT_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Read-modify-write of the list of the review folder `dir` under its lock: `f` gets the list and
/// returns the days to add (any already listed are skipped) and its answer. Writes only when a day
/// is new (temporary file + rename). Returns the list as written (or read) and `f`'s answer.
pub fn update<T>(
    dir: &Path,
    f: impl FnOnce(&HeldoutFile) -> Result<(Vec<HeldoutDay>, T)>,
) -> Result<(HeldoutFile, T)> {
    update_with(dir, LOCK_WAIT, f)
}

fn update_with<T>(
    dir: &Path,
    wait: Duration,
    f: impl FnOnce(&HeldoutFile) -> Result<(Vec<HeldoutDay>, T)>,
) -> Result<(HeldoutFile, T)> {
    let _process = HELDOUT_LOCK.lock_recover();
    let lock_file = dir.join(LOCK_FILE);
    let pauses = Pauses::fixed(Duration::from_millis(2));
    let lock = take_lock(&lock_file, wait, pauses, || true);
    if matches!(lock, FileLock::Busy) {
        bail!(
            "{} stayed locked for {}s: another export (or a stopped process) is updating the \
             camera days held out for good; export again in a moment",
            lock_file.display(),
            wait.as_secs()
        );
    }
    let mut file = load(dir)?;
    let (days, answer) = f(&file)?;
    let listed = file.groups();
    let mut new: Vec<HeldoutDay> = Vec::new();
    for d in days {
        if !listed.contains(&d.group()) && !new.iter().any(|n| n.group() == d.group()) {
            new.push(d);
        }
    }
    if new.is_empty() {
        return Ok((file, answer));
    }
    if let FileLock::Broken(why) = &lock {
        bail!(
            "{} {why}: the camera days held out for good cannot be added to safely (a read-only or \
             network folder?); nothing was exported. Export with other split settings, or make \
             the review folder writable",
            lock_file.display()
        );
    }
    file.version = VERSION;
    file.days.extend(new);
    let mut text = serde_json::to_vec_pretty(&file)?;
    text.push(b'\n');
    let path = dir.join(FILE);
    crate::collect::layout::write_atomic(&path, &text)
        .with_context(|| format!("writing {}", path.display()))?;
    drop(lock);
    Ok((file, answer))
}

/// What an export did with the list (`ExportReport::heldout`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct HeldoutReport {
    /// Camera days in the list after this export.
    pub listed: usize,
    /// Days this export added.
    pub added: Vec<HeldoutDay>,
    /// Cameras of the export still under [`MIN_HELDOUT_DAYS_PER_CAMERA`].
    pub short: Vec<Short>,
    /// The export's split settings are not the default: the listed days were held out, nothing
    /// was added.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub custom_split: bool,
}

/// [`decide`] on the list of `dir` under its lock, adding what it chose ([`update`]): the split of
/// every group and the report.
pub fn apply(
    dir: &Path,
    groups: &BTreeSet<Group>,
    label_days: &BTreeSet<Group>,
    cfg: &SplitConfig,
    growth: Growth<'_>,
    now: SystemTime,
) -> Result<(BTreeMap<Group, Split>, HeldoutReport)> {
    apply_with(dir, groups, label_days, cfg, growth, now, LOCK_WAIT)
}

fn apply_with(
    dir: &Path,
    groups: &BTreeSet<Group>,
    label_days: &BTreeSet<Group>,
    cfg: &SplitConfig,
    growth: Growth<'_>,
    now: SystemTime,
    wait: Duration,
) -> Result<(BTreeMap<Group, Split>, HeldoutReport)> {
    let stamp = crate::collect::utc_rfc3339(now);
    let (file, (decision, added)) = update_with(dir, wait, |file| {
        let d = decide(groups, label_days, cfg, &file.groups(), growth);
        let added: Vec<HeldoutDay> = d
            .added
            .iter()
            .map(|((camera, date), reason)| HeldoutDay {
                camera: camera.clone(),
                date: date.clone(),
                added: stamp.clone(),
                reason: *reason,
            })
            .collect();
        Ok((added.clone(), (d, added)))
    })?;
    let report = HeldoutReport {
        listed: file.days.len(),
        added,
        short: decision.short,
        custom_split: !is_default_split(cfg),
    };
    Ok((decision.splits, report))
}

#[cfg(test)]
mod tests;
