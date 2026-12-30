//! The open suggestions of the dataset check, per kind ([`Open`]): the walk of the label files under
//! review that counts them ([`count_open`]) and its answers kept per folder and class list
//! ([`OpenStore`], one per process: [`OPEN`]). The Refine tab waits for a walk ([`open_counts`]);
//! the Train area's strip never does ([`open_cached`] starts one on its own thread). A check that
//! starts or ends drops the kept answer (the `stamp`), and so does a review save that changes a
//! frame's unanswered suggestions ([`save_changes_open`], [`forget_counts`]).

use crate::collect::labels::LabelFile;
use crate::collect::labels::bulk::Wanted;
use crate::collect::labels::queue::{self, Filters};
use crate::collect::labels::refine::{self as suggestions, Kind};
use crate::server::walk_cache::{WalkCache, wanted_key};
use crate::sync::LockExt;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How long a walk's counts answer the Refine tab.
const OPEN_TTL: Duration = Duration::from_secs(60);
/// How long a walk's counts answer the Train area's strip without a new walk: it polls every 30 s
/// on every Train tab, and a drop ([`forget_counts`]) or a change of the queue's checks ends the
/// count sooner.
const STRIP_OPEN_TTL: Duration = Duration::from_secs(10 * 60);
/// The strip starts at most one walk per key in this long.
const STRIP_WALK_EVERY: Duration = Duration::from_secs(60);
/// Most walks' answers kept at once (folders under review x class lists).
const OPEN_KEEP: usize = 8;

/// Live suggestions over the folder under review, per kind that exists today.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub(in crate::server) struct Open {
    pub(in crate::server) add: usize,
    pub(in crate::server) verify: usize,
    pub(in crate::server) relabel: usize,
    /// Better-fitting boxes for loose labels (the check's closer look).
    pub(in crate::server) tighten: usize,
    /// Frames holding at least one.
    pub(in crate::server) frames: usize,
    /// Label files and folders that could not be read ([`queue::labelled_map_checked`]): their
    /// suggestions are not counted.
    pub(in crate::server) unreadable: u64,
}

/// The open suggestions of the label files of `dir` ([`suggestions::live`]: answered, stale and
/// skipped-frame ones are not counted), judged against the class list as the Review routes are.
fn count_open(dir: &Path, classes: &[String], hidden: &[String]) -> Open {
    let wanted = Wanted { classes, hidden };
    let each = |_rel: &str, file: LabelFile| {
        let live = suggestions::live(&file, Some(&wanted));
        if live.is_empty() {
            return None;
        }
        let mut n = [0usize; 4];
        for l in &live {
            match l.suggestion.kind {
                Kind::Add => n[0] += 1,
                Kind::Verify => n[1] += 1,
                Kind::Relabel => n[2] += 1,
                Kind::Tighten => n[3] += 1,
                Kind::Unknown => {}
            }
        }
        (n.iter().sum::<usize>() > 0).then_some(n)
    };
    let (per_frame, unreadable) =
        queue::labelled_map_checked(dir, &Filters::default(), &|_| true, &each);
    let mut open = Open {
        unreadable,
        ..Open::default()
    };
    for n in per_frame {
        open.add += n[0];
        open.verify += n[1];
        open.relabel += n[2];
        open.tighten += n[3];
        open.frames += 1;
    }
    open
}

/// The walks' answers per folder and class list, and what keeps their walks in check. One per
/// process ([`OPEN`]); tests make their own. Derefs to its [`WalkCache`] of answers (by
/// [`wanted_key`]; fresh for [`OPEN_TTL`], kept up to [`STRIP_OPEN_TTL`] for [`open_cached`], at
/// most [`OPEN_KEEP`]), whose `forget` drops every kept answer.
pub(super) struct OpenStore {
    /// The kept answers.
    counts: WalkCache<Open>,
    /// Keys whose walk [`open_cached`] started and that has not ended: one background walk per key.
    refreshing: Mutex<BTreeSet<String>>,
    /// When [`open_cached`] last started a walk, per key: at most one per [`STRIP_WALK_EVERY`].
    started: Mutex<BTreeMap<String, Instant>>,
    /// Walks run (tests).
    walks: AtomicUsize,
}

impl std::ops::Deref for OpenStore {
    type Target = WalkCache<Open>;

    fn deref(&self) -> &Self::Target {
        &self.counts
    }
}

impl OpenStore {
    const fn new() -> Self {
        Self {
            counts: WalkCache::new(OPEN_KEEP, OPEN_TTL, STRIP_OPEN_TTL),
            refreshing: Mutex::new(BTreeSet::new()),
            started: Mutex::new(BTreeMap::new()),
            walks: AtomicUsize::new(0),
        }
    }
}

/// The process's walks.
pub(super) static OPEN: OpenStore = OpenStore::new();

/// [`count_open`], kept [`OPEN_TTL`]. `stamp` names the checks on the queue (ids and states): when
/// one starts, ends or is cancelled the kept answer is dropped.
pub(super) fn open_counts(dir: &Path, classes: &[String], hidden: &[String], stamp: &str) -> Open {
    open_counts_in(&OPEN, dir, classes, hidden, stamp)
}

fn open_counts_in(
    store: &OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Open {
    open_counts_with(store, dir, classes, hidden, stamp, || {
        count_open(dir, classes, hidden)
    })
}

/// [`open_counts_in`] with its walk (`count`).
fn open_counts_with(
    store: &OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
    count: impl FnOnce() -> Open,
) -> Open {
    store.get_or_walk(wanted_key(dir, classes, hidden), stamp, || {
        store.walks.fetch_add(1, Ordering::SeqCst);
        count()
    })
}

/// Takes its key out of [`OpenStore::refreshing`] when dropped, panic included, so a failed walk
/// does not stop the next one.
struct Refreshed(&'static OpenStore, String);

impl Drop for Refreshed {
    fn drop(&mut self) {
        self.0.refreshing.lock_recover().remove(&self.1);
    }
}

/// [`open_counts`] for a caller that must not wait (the Train area's strip, which polls every 30 s
/// on every Train tab): the kept answer of the same queue, None before the first walk, after a drop
/// ([`forget_counts`]) and once the queue's checks changed. An answer under [`STRIP_OPEN_TTL`] old
/// is given with no walk; otherwise a walk starts on its own thread (at most one per key at a time
/// and one started per key per [`STRIP_WALK_EVERY`]), which still waits its turn on the one walk at
/// a time, so never two walks at once, and a later call finds its answer. An older answer of the
/// same queue is given meanwhile.
pub(in crate::server) fn open_cached(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Option<Open> {
    open_cached_in(&OPEN, dir, classes, hidden, stamp)
}

fn open_cached_in(
    store: &'static OpenStore,
    dir: &Path,
    classes: &[String],
    hidden: &[String],
    stamp: &str,
) -> Option<Open> {
    let key = wanted_key(dir, classes, hidden);
    // Another queue: the answer is of the checks before, and no number is better than its.
    let kept = store
        .peek(&key, stamp)
        .map(|(open, age)| (open, age < STRIP_OPEN_TTL));
    if kept.as_ref().is_some_and(|(_, young)| *young) {
        return kept.map(|(open, _)| open);
    }
    let may_start = {
        let mut started = store.started.lock_recover();
        started.retain(|_, at| at.elapsed() < STRIP_WALK_EVERY);
        if started.contains_key(&key) {
            false
        } else if store.refreshing.lock_recover().insert(key.clone()) {
            started.insert(key.clone(), Instant::now());
            true
        } else {
            false
        }
    };
    if may_start {
        // Moved into the thread; dropped with the closure when the thread does not start.
        let done = Refreshed(store, key);
        let (dir, classes, hidden, stamp) = (
            dir.to_path_buf(),
            classes.to_vec(),
            hidden.to_vec(),
            stamp.to_string(),
        );
        let spawned = std::thread::Builder::new()
            .name("refine-open".into())
            .spawn(move || {
                // This walk starts from a poll nobody waits for: yield to detection like the
                // other background walks. Only here, never in `open_counts_in`, which the
                // Refine tab also runs on pooled blocking threads.
                crate::backend::priority::lower_this_thread(
                    crate::backend::priority::ThreadRole::Background,
                );
                let _done = done;
                open_counts_in(store, &dir, &classes, &hidden, &stamp);
            });
        if let Err(e) = spawned {
            tracing::warn!("could not start counting the refine check's open suggestions: {e}");
        }
    }
    kept.map(|(open, _)| open)
}

/// Drop every kept count: a review save that answered or changed suggestions changed what a walk
/// would find, so the strip shows no count until the next walk and the Refine tab walks again.
/// Other label writes call [`super::label_files_changed`].
pub(in crate::server) fn forget_counts() {
    OPEN.forget();
}

/// Count the open suggestions of `dir` now and keep the answer, as the Refine tab does; whether
/// it was kept (a drop elsewhere during the walk keeps nothing). Tests of other modules.
#[cfg(test)]
pub(in crate::server) fn keep_open_now(dir: &Path, classes: &[String], hidden: &[String]) -> bool {
    open_counts(dir, classes, hidden, "");
    kept_open(dir, classes, hidden).is_some()
}

/// The kept open count of `dir`, whatever the queue. Tests of other modules.
#[cfg(test)]
pub(in crate::server) fn kept_open(
    dir: &Path,
    classes: &[String],
    hidden: &[String],
) -> Option<Open> {
    let key = wanted_key(dir, classes, hidden);
    OPEN.kept.lock_recover().get(&key).map(|k| k.value.clone())
}

/// Whether a review save of `before` (the stored file, None when there was none) as `after` can
/// change the open count ([`count_open`]): either holds an unanswered suggestion. Answered ones are
/// never open, so a frame whose suggestions were all answered before and after changes nothing.
pub(in crate::server) fn save_changes_open(before: Option<&LabelFile>, after: &LabelFile) -> bool {
    let unanswered = |f: &LabelFile| f.refine.iter().any(|s| !s.answered());
    before.is_some_and(unanswered) || unanswered(after)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
