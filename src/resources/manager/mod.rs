//! Download manager (docs/history/PLAN.md, "Download manager"): one worker thread, a queue, one download
//! at a time, with shared progress.
//!
//! For each [`Job`]:
//! 1. Skip when the target already holds a matching [`Manifest`] (`.installed.json`) and every
//!    file it lists is there at the size it was installed with ([`install_damage`]): a check by
//!    size, not a hash of gigabytes, so a removed or cut library is downloaded again.
//! 2. Take the cross-process lock `<root>/.downloads.lock` (`File::try_lock`, an OS-level lock
//!    that is released when the process dies), so the CLI and the service never download at the
//!    same time. Re-check step 1 once it is held.
//!    Then refuse a job whose download would leave less than 1 GB free on the volume it goes to
//!    ([`check_space`]; not retried automatically), and before step 5 one whose unpacked files
//!    would, on the target's volume.
//! 3. Stream each part over HTTPS to `<file>.partial` (archives under `<root>/.downloads/`,
//!    model files next to their destination), resuming with `Range` when the server allows it.
//! 4. Check the exact size and the pinned SHA-256. A mismatch deletes the file and fails the job
//!    with "hash mismatch" (not retried automatically).
//! 5. Archives: extract the whitelisted entries ([`super::extract`]) into a staging directory
//!    next to the target, write the manifest there, then rename it into place (an earlier install
//!    is replaced as a whole only when the folder is that install alone, [`exclusively_ours`];
//!    otherwise, as in a user's `--dir`, the files are merged in and the user's stay). Model files
//!    are renamed into place once all are there, and never over a file that is not ours: then the
//!    job fails before it fetches anything. An update of a runtime that a process has loaded is kept
//!    beside it instead and swapped in by the next process that loads it (`in_use`).
//! 6. Optionally mark an ONNX Runtime flavor active (`onnxruntime/active.txt`).
//!
//! What an interrupted install leaves (`.partial` files, staging and set-aside folders, verified
//! archives nothing needs any more) is cleaned by `leftovers` under the same lock: when the download
//! thread starts, and from the storage sweep at startup and once a day ([`sweep_stale`]).
//!
//! Failures are retried with a 30 s -> 5 min exponential backoff ([`backoff`]) when
//! [`ManagerOptions::retry`] is set (the service); the CLI fails fast. Retries are bounded by
//! [`ManagerOptions::max_attempts`] (the service uses [`SERVICE_MAX_ATTEMPTS`], 12 attempts over
//! about 43 minutes): after the last one the job is `Failed { retry_at: None }` with the manual
//! `fetch` command in its message, and a blocked model fails instead of waiting forever. Queuing
//! the job again (the Download button of the Config page, a config save, a restart) starts a
//! fresh series of attempts.
//!
//! If the worker thread cannot start its runtime or HTTP client, or panics, every job it will
//! never run is marked `Failed { retry_at: None }` and later [`Manager::enqueue`] calls fail at
//! once ([`Manager::is_alive`]), so nothing waits on a dead queue. [`Manager::shutdown`] sets the
//! stop flag, which the download, hash and extraction loops check, and joins the worker for at
//! most `SHUTDOWN_JOIN` before leaving it to finish in the background
//! ([`Manager::shutdown_by`] takes the caller's deadline instead).
//!
//! **Cancelling one job** (audit 2026-11, RA resources-4): [`Manager::cancel`] ends a queued,
//! retrying or running job as `Failed { retry_at: None, error: "cancelled" }` (the running one
//! stops at its next chunk, hash step or extraction entry; its `.partial` is kept, so a later
//! attempt resumes). Queuing the key again starts it afresh. A job queued for one waiter
//! ([`Manager::enqueue_waiting`], the export and training fetches) is cancelled by
//! [`Waiter::give_up`] only when no other waiter and no plain [`Manager::enqueue`] (a Download
//! button, the service's provisioning, which keep it wanted until it ends) wants it.
//!
//! Every state change is
//! published in [`Status`] (shared, for `/stats` and `/v1/resources`), through the optional
//! [`ManagerOptions::on_progress`] hook (CLI progress bars) and, for terminal states, as an
//! [`Event`] to every [`Manager::subscribe`]r (the registry in phase 7.3).
//!
//! # Parts
//!
//! - `queue`: [`Manager`], its options and waiters, the state shared with the worker;
//! - `job`: [`Job`], [`State`], [`Status`], [`Event`];
//! - `worker`: the download thread, with its HTTP client, hashes and installs;
//! - `manifest`: `.installed.json`, and whether an install or a file is ours and whole;
//! - `lock`: the cross-process download lock;
//! - `in_use`: updates of runtimes a process has loaded;
//! - `leftovers`: the cleanup after interrupted installs;
//! - `progress`: the progress bars of the CLI.
//!
//! This file holds what joins them to the resolver: [`jobs_for`] and [`apply_ort_activation`]. Its
//! imports serve the parts too.
//!
//! # Trust model
//!
//! Everything downloadable is pinned in `super::catalog` (reviewed commits only): an `https://`
//! URL, the exact size and the SHA-256 of every file. The client refuses any other scheme for
//! the first URL and for every redirect hop (at most `MAX_REDIRECTS`); `http://` to the
//! loopback address is accepted only in the crate's own test build, for the local fixture
//! server. A response is failed, permanently, as soon as its `Content-Length` / `Content-Range`
//! or the running byte count disagrees with the pinned size, so a swapped file never costs more
//! than one attempt; a resumed download (`Range`) is hashed as a whole file again. A size or
//! hash mismatch deletes the file and is not retried automatically. Nothing downloaded is
//! executed by this module: archives go through the whitelist in [`super::extract`] into a
//! staging directory that is swapped into place only after every entry passed; model files are
//! read by the inference runtimes.
//!
//! # Gated resources
//!
//! A resource in [`super::catalog::GATED`] sends the current token ([`HfAuth`], read again for every
//! attempt, so a login counts without a restart) to the Hugging Face host and to nothing else:
//! reqwest strips the header from a redirect to another host, such as the CDN. A 401 or 403 from
//! that host, or with `X-Error-Code: GatedRepo`, is [`GatedRefused`]: not retried, since only the
//! user can change it. A 403 from the CDN stays an ordinary failure. Signed CDN URLs carry a
//! credential, so errors are stripped of their URL (`reqwest::Error::without_url`) and name the
//! pinned URL instead.

use super::catalog::{ArchiveKind, Gated, Layout, Resource, ResourceKind};
use super::extract::{self, Target};
use super::hf_token::{self, HfToken, Refusal, TokenSource};
use crate::sync::LockExt;
use anyhow::{Context, Result, anyhow, bail};
use crossbeam_channel::{Receiver, Sender};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime};

mod in_use;
mod job;
mod leftovers;
mod lock;
mod manifest;
mod progress;
mod queue;
mod worker;

#[cfg(test)]
pub(crate) use in_use::{Placed, place};
pub(crate) use in_use::{apply_pending, next_start, to_use, waits_for_next_start};
pub use in_use::{before_load, pending_dir, staged_version};
pub use job::*;
pub(crate) use leftovers::{recover_missing, runtime_targets, set_aside_name, sweep_stale};
pub(crate) use lock::*;
pub use manifest::*;
pub use progress::*;
pub use queue::*;
pub use worker::*;

/// Jobs for `needs` of a resolution: runtimes into `<root>/<dest>`, models into their
/// configured directory (relative ones under `root`, the config's data root). The wanted ORT flavor is marked active
/// once installed (see [`super::resolve::Resolution::ort_activation`]).
pub fn jobs_for(
    resolution: &super::resolve::Resolution,
    needs: &[super::resolve::Need],
    root: &Path,
) -> Vec<Job> {
    needs
        .iter()
        .map(|n| {
            let mut job = match &n.model_dir {
                // Relative model dirs live under the data root (`download_dir`, else the exe dir).
                Some(dir) if dir.is_absolute() => Job::into_dir(n.resource, dir.clone()),
                Some(dir) => Job::into_dir(n.resource, root.join(dir)),
                None => Job::new(n.resource, root),
            };
            job.activate_ort =
                n.resource.flavor().is_some() && n.resource.flavor() == resolution.ort_activation();
            job
        })
        .collect()
}

/// Mark the resolution's wanted ORT flavor active when it is already installed under `root`
/// (no download needed): its manifest names it and its files are intact ([`install_damage`]; a
/// damaged flavor is downloaded again, never marked active). Returns the flavor marked.
pub fn apply_ort_activation(
    resolution: &super::resolve::Resolution,
    root: &Path,
) -> Result<Option<super::catalog::Flavor>> {
    let Some(f) = resolution.ort_activation() else {
        return Ok(None);
    };
    let dir = root.join(f.dest());
    let manifest = dir.join(MANIFEST_FILE);
    if read_manifest(&manifest).is_some_and(|m| m.id == f.resource_id())
        && install_damage(&manifest, &dir).is_none()
    {
        let ort_root = root.join(crate::backend::libs::ORT_DIR_NAME);
        crate::backend::libs::write_active_flavor(&ort_root, f.as_str())
            .with_context(|| format!("marking {f} active in {}", ort_root.display()))?;
        return Ok(Some(f));
    }
    Ok(None)
}

/// [`install_each`], an error when any job is not installed.
pub fn install_all(opts: ManagerOptions, jobs: Vec<Job>) -> Result<Vec<Status>> {
    let (statuses, end) = install_each(opts, jobs);
    end.map(|()| statuses)
}
