//! What a person removes from the Storage card: its Clear actions ([`Clear`], [`clear`]), the old
//! log files among them ([`old_logs`]), and a review export by name ([`remove_export`]).

use super::super::busy::{self, State};
use super::super::{Removed, caches, remove_counted, usage};
use super::{
    Report, Settings, UvCacheKept, export_scratch, leftover_staging_all, not_deleted,
    remove_uv_cache, sweep_export_scratch, sweep_staging, sweep_work,
};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

/// Old log files under `dir`: `blue_onyx_prism.log*` files except the newest and any written in
/// the last day (the current day's file is never touched).
pub fn old_logs(dir: &Path, now: SystemTime) -> Vec<PathBuf> {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<(PathBuf, SystemTime)> = rd
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter(|e| {
            e.file_name()
                .to_str()
                .is_some_and(|n| n.starts_with("blue_onyx_prism.log"))
        })
        .filter_map(|e| Some((e.path(), e.metadata().ok()?.modified().ok()?)))
        .collect();
    files.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    files.pop();
    let day = Duration::from_secs(24 * 60 * 60);
    files
        .into_iter()
        .filter(|(_, m)| now.duration_since(*m).is_ok_and(|a| a >= day))
        .map(|(p, _)| p)
        .collect()
}

/// What the Storage card's Clear can act on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Clear {
    /// One cache folder, by name.
    Cache(String),
    Staging,
    /// The crashed work folders.
    Work,
    Logs,
    /// `tools/uv-cache`, whatever its age, while the export lock is free.
    UvCache,
}

impl Clear {
    /// From the card's id: `cache:<name>`, `staging`, `work`, `logs`, `uv-cache`.
    pub fn parse(id: &str) -> Option<Self> {
        match id {
            "staging" => Some(Self::Staging),
            "work" => Some(Self::Work),
            "logs" => Some(Self::Logs),
            "uv-cache" => Some(Self::UvCache),
            _ => id
                .strip_prefix("cache:")
                .filter(|n| caches::is_cache_name(n))
                .map(|n| Self::Cache(n.to_string())),
        }
    }
}

/// Run one Clear. The cache is looked up among the folders listed, never joined from the name.
/// What could not be deleted is in [`Report::kept`].
pub fn clear(s: &Settings, what: &Clear) -> anyhow::Result<Report> {
    let mut rep = Report::default();
    match what {
        Clear::Cache(name) => {
            let root = s
                .cache_root()
                .ok_or_else(|| anyhow::anyhow!("caching is off (cache_dir is empty)"))?;
            let dir = caches::cache_dirs(&root)
                .into_iter()
                .find(|d| d.file_name().is_some_and(|n| n == name.as_str()))
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "there is no cache folder {name} in {}; reload the page",
                        root.display()
                    )
                })?;
            let stayed = caches::clear(&dir, &mut rep.removed);
            rep.kept.extend(not_deleted(&stayed));
        }
        Clear::Staging => {
            for dir in s.staging_dirs() {
                sweep_staging(&dir, &mut rep.removed);
            }
            sweep_export_scratch(s, SystemTime::now(), &mut rep.removed);
            crate::resources::export::sweep_leftovers(s.config(), &mut rep.removed, &|| false);
            rep.kept.extend(not_deleted(&staging_left(s)));
        }
        Clear::Work => sweep_work(s, &mut rep),
        Clear::UvCache => {
            let paths = crate::resources::export::Paths::for_config(s.config());
            match remove_uv_cache(
                &paths,
                None,
                SystemTime::now(),
                "uv package cache, cleared from the Storage card",
                &mut rep.removed,
            ) {
                Ok(()) | Err(UvCacheKept::Missing) | Err(UvCacheKept::Fresh) => {}
                Err(UvCacheKept::Busy(why)) => anyhow::bail!("{why}"),
                Err(UvCacheKept::Failed) => anyhow::bail!(
                    "{} could not be removed (a file may be open in another program, such as an \
                     antivirus scan); see the log, then clear again or delete it by hand",
                    paths.uv_cache.display()
                ),
            }
        }
        Clear::Logs => {
            if let Some(dir) = s.log_dir() {
                let why = "old log file, cleared from the Storage card";
                let mut stayed = old_logs(&dir, SystemTime::now());
                stayed.retain(|p| !remove_counted(p, why, &mut rep.removed));
                rep.kept.extend(not_deleted(&stayed));
            }
        }
    }
    Ok(rep)
}

/// The folders the card's "Leftover staging" row still lists: right after a Clear, the ones that
/// could not be deleted.
fn staging_left(s: &Settings) -> Vec<PathBuf> {
    let mut left = leftover_staging_all(s);
    left.extend(
        export_scratch(s)
            .into_iter()
            .filter(|e| e.crashed)
            .map(|e| e.path),
    );
    left.extend(usage::export_leftovers(
        &crate::resources::export::Paths::for_config(s.config()),
    ));
    left
}

/// Remove the review export `name` of `training_dir`'s `exports` folder (the Storage card's
/// Remove). The name must be one the card lists, never a path; an export a queued or running
/// training run reads is refused (also one whose run's busy marker another process holds,
/// [`crate::training::service::run_in_use`]), and so is one `configured` (`training.datasets`, resolved)
/// lists, which `train run` and the Train tab would then miss.
pub fn remove_export(
    training_dir: &Path,
    name: &str,
    runs: &[crate::training::service::RunRecord],
    configured: &[std::path::PathBuf],
) -> anyhow::Result<Removed> {
    let dir = usage::exports(training_dir)
        .into_iter()
        .find(|p| p.file_name().is_some_and(|n| n == name))
        .ok_or_else(|| {
            anyhow::anyhow!(
                "there is no export {name} in {}; reload the page",
                training_dir.join("exports").display()
            )
        })?;
    let same = |p: &Path| {
        p == dir
            || p.canonicalize()
                .ok()
                .zip(dir.canonicalize().ok())
                .is_some_and(|(a, b)| a == b)
    };
    if let Some(r) = runs
        .iter()
        .find(|r| r.state.is_busy() && r.request.datasets.iter().any(|d| same(d)))
    {
        anyhow::bail!(
            "training run {} ({}) uses the export {name}; wait for it to finish or cancel it, \
             then remove the export",
            r.name,
            r.id
        );
    }
    // Whatever its record says (another process may run it, or a record read before it
    // started): a run whose busy marker is held is training on it now.
    if let Some(r) = runs.iter().find(|r| {
        r.request.datasets.iter().any(|d| same(d)) && matches!(busy::probe(&r.run_dir), State::Live)
    }) {
        anyhow::bail!(
            "a training in another process (run {}, {}) is using the export {name}; wait for it \
             to finish, then remove the export",
            r.name,
            r.id
        );
    }
    if configured.iter().any(|d| same(d)) {
        anyhow::bail!(
            "the export {name} is listed in training.datasets in the config; take it off that list \
             (Train tab or the config file) first, then remove the export"
        );
    }
    let mut out = Vec::new();
    if !remove_counted(
        &dir,
        "review export removed from the Storage card",
        &mut out,
    ) {
        anyhow::bail!(
            "{} could not be removed (a file may be open in another program); see the log",
            dir.display()
        );
    }
    out.pop()
        .ok_or_else(|| anyhow::anyhow!("internal: the removal was not recorded"))
}
