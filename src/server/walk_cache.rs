//! The kept answers of the Refine tab's label-file walks (QA-132): one [`WalkCache`] per card
//! (open suggestion counts, static spots, size floor, coverage), each a process-wide `static`.
//!
//! A walk reads every label file of the folder under review, so its answer is kept per key
//! ([`wanted_key`]: the folder and both class lists, plus what else the walk depends on) for
//! `fresh_ttl`, and only while the `stamp` its caller names (the checks on the queue) is the
//! same. One walk runs at a time: a second caller of the same key waits for the first and takes
//! its answer. [`WalkCache::forget`] drops every answer and bumps a generation under the map's
//! lock, so a walk that began before the drop answers its caller and keeps nothing (it may have
//! read a file before the change that caused the drop). At most `keep` answers stay: answers past
//! `evict_ttl` go first, then the oldest.

use crate::sync::LockExt;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// One kept answer.
pub(super) struct Kept<T> {
    /// When the walk that found it ended.
    pub(super) at: Instant,
    /// What the caller named the state outside the files with (the queue's checks).
    pub(super) stamp: String,
    pub(super) value: T,
}

/// The kept answers of one kind of walk (see the module doc). The fields are visible to the
/// caches' own tests, which age and count what is kept.
pub(super) struct WalkCache<T> {
    /// The kept answers, by key.
    pub(super) kept: Mutex<BTreeMap<String, Kept<T>>>,
    /// One walk at a time: a second caller waits and finds the first one's answer.
    walking: Mutex<()>,
    /// Bumped by [`Self::forget`] under `kept`'s lock: a walk that began before a drop answers
    /// its caller and keeps nothing.
    pub(super) generation: AtomicU64,
    /// Most answers kept at once.
    keep: usize,
    /// How long an answer answers [`Self::get_or_walk`].
    fresh_ttl: Duration,
    /// How long an answer stays at all (for [`Self::peek`]); at least `fresh_ttl`.
    evict_ttl: Duration,
}

impl<T: Clone> WalkCache<T> {
    pub(super) const fn new(keep: usize, fresh_ttl: Duration, evict_ttl: Duration) -> Self {
        Self {
            kept: Mutex::new(BTreeMap::new()),
            walking: Mutex::new(()),
            generation: AtomicU64::new(0),
            keep,
            fresh_ttl,
            evict_ttl,
        }
    }

    /// The answer kept under `key` for `stamp` if it is under `fresh_ttl` old, else `walk`'s,
    /// kept unless [`Self::forget`] ran meanwhile.
    pub(super) fn get_or_walk(&self, key: String, stamp: &str, walk: impl FnOnce() -> T) -> T {
        let fresh = |k: &Kept<T>| k.at.elapsed() < self.fresh_ttl && k.stamp == stamp;
        if let Some(k) = self.kept.lock_recover().get(&key).filter(|k| fresh(k)) {
            return k.value.clone();
        }
        let _walking = self.walking.lock_recover();
        if let Some(k) = self.kept.lock_recover().get(&key).filter(|k| fresh(k)) {
            return k.value.clone();
        }
        let generation = self.generation.load(Ordering::SeqCst);
        let value = walk();
        let mut map = self.kept.lock_recover();
        // A drop since the walk began: what it found may be the files before a change.
        if self.generation.load(Ordering::SeqCst) == generation {
            self.remember(
                &mut map,
                key,
                Kept {
                    at: Instant::now(),
                    stamp: stamp.to_string(),
                    value: value.clone(),
                },
            );
        }
        value
    }

    /// The answer kept under `key` for `stamp`, whatever its age, with its age; never waits for
    /// a walk.
    pub(super) fn peek(&self, key: &str, stamp: &str) -> Option<(T, Duration)> {
        self.kept
            .lock_recover()
            .get(key)
            .filter(|k| k.stamp == stamp)
            .map(|k| (k.value.clone(), k.at.elapsed()))
    }

    /// Drop every kept answer.
    pub(super) fn forget(&self) {
        // Under the map's lock: a walk storing its answer checks the generation under it too.
        let mut kept = self.kept.lock_recover();
        self.generation.fetch_add(1, Ordering::SeqCst);
        kept.clear();
    }

    /// How many times [`Self::forget`] dropped the answers (tests of the caches' callers).
    #[cfg(test)]
    pub(super) fn forgotten(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// Put `kept` in `map` under `key`: answers past `evict_ttl` go first, then the oldest, so at
    /// most `keep` stay (each folder under review and class list ever asked about would otherwise
    /// stay for the life of the process).
    fn remember(&self, map: &mut BTreeMap<String, Kept<T>>, key: String, kept: Kept<T>) {
        map.retain(|k, v| *k != key && v.at.elapsed() < self.evict_ttl);
        while map.len() >= self.keep {
            let Some(oldest) = map.iter().min_by_key(|(_, v)| v.at).map(|(k, _)| k.clone()) else {
                break;
            };
            map.remove(&oldest);
        }
        map.insert(key, kept);
    }
}

/// The key of a walk of the folder `dir` for the class lists `classes` and `hidden`: the folder,
/// then `\u{1f}`-separated lists joined by `\u{1e}` (the folder first, so the keys of one folder
/// share the prefix `"<dir>\u{1f}"`). A walk that depends on more appends `\u{1f}` and its parts.
pub(super) fn wanted_key(dir: &Path, classes: &[String], hidden: &[String]) -> String {
    format!(
        "{}\u{1f}{}\u{1f}{}",
        dir.display(),
        classes.join("\u{1e}"),
        hidden.join("\u{1e}")
    )
}

#[cfg(test)]
mod tests;
