//! A process-wide cache that empties itself: [`IdleCache`] keeps the last parsed files or computed
//! answers and drops each once nobody read it for the idle time ([`CACHE_IDLE`]). [`file_stamp`] is
//! what a cached file is keyed by, so a changed file is read again. Used by the benchmark, the
//! pages that show its results and the Train area.

use crate::sync::LockExt;
use std::path::Path;
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// (modified, length) of a file; None when it does not exist.
pub(crate) type FileStamp = Option<(Option<std::time::SystemTime>, u64)>;

pub(crate) fn file_stamp(p: &Path) -> FileStamp {
    std::fs::metadata(p)
        .ok()
        .map(|m| (m.modified().ok(), m.len()))
}

/// A parsed file nobody asked for in this long is dropped from its cache (M10).
pub(crate) const CACHE_IDLE: Duration = Duration::from_secs(10 * 60);

/// A cache of at most `cap` entries (one by default, [`IdleCache::new`]) whose entries are each
/// dropped once nobody read them for the idle time: a thread started with the first entry looks
/// every tenth of that time (at most a minute) and ends with the last entry, so an idle service
/// holds neither. Past `cap` the least recently read or put entry goes. Process-wide caches are
/// `static`s of it.
pub(crate) struct IdleCache<K, V> {
    state: Mutex<IdleState<K, V>>,
    idle: Duration,
    cap: usize,
}

struct IdleState<K, V> {
    /// Key, value and when it was last read or put.
    entries: std::collections::VecDeque<(K, V, Instant)>,
    /// The thread that drops idle entries is running.
    sweeping: bool,
}

impl<K, V> IdleCache<K, V>
where
    K: PartialEq + Send + 'static,
    V: Clone + Send + 'static,
{
    /// A one-entry cache: a put replaces any other entry.
    pub(crate) const fn new(idle: Duration) -> Self {
        Self::with_capacity(idle, 1)
    }

    /// A cache of at most `cap` entries (at least one).
    pub(crate) const fn with_capacity(idle: Duration, cap: usize) -> Self {
        Self {
            state: Mutex::new(IdleState {
                entries: std::collections::VecDeque::new(),
                sweeping: false,
            }),
            idle,
            cap: if cap == 0 { 1 } else { cap },
        }
    }

    /// The value cached under `key`, now counted as read.
    pub(crate) fn get(&self, key: &K) -> Option<V> {
        let mut st = self.state.lock_recover();
        let (_, v, used) = st.entries.iter_mut().find(|(k, _, _)| k == key)?;
        *used = Instant::now();
        Some(v.clone())
    }

    /// Cache `value` under `key` (replacing that key's entry; past the cap, the least recently
    /// used other entry goes).
    pub(crate) fn put(&'static self, key: K, value: V) {
        let mut st = self.state.lock_recover();
        self.insert(&mut st, key, value);
    }

    /// The value under `key`, or `make()`'s, cached. `make` runs under the cache's lock, so
    /// callers asking at once compute it once.
    pub(crate) fn get_or_insert_with(&'static self, key: K, make: impl FnOnce() -> V) -> V {
        let mut st = self.state.lock_recover();
        if let Some((_, v, used)) = st.entries.iter_mut().find(|(k, _, _)| *k == key) {
            *used = Instant::now();
            return v.clone();
        }
        let v = make();
        self.insert(&mut st, key, v.clone());
        v
    }

    /// Drop every entry now (the sweeping thread ends at its next look).
    pub(crate) fn clear(&self) {
        self.state.lock_recover().entries.clear();
    }

    fn insert(&'static self, st: &mut IdleState<K, V>, key: K, value: V) {
        st.entries.retain(|(k, _, _)| *k != key);
        while st.entries.len() >= self.cap {
            let oldest = st
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, _, used))| *used)
                .map(|(i, _)| i);
            match oldest {
                Some(i) => drop(st.entries.remove(i)),
                None => break,
            }
        }
        st.entries.push_back((key, value, Instant::now()));
        self.start_sweeping(st);
    }

    /// Start the thread that drops idle entries when none runs (under the lock, so it cannot end
    /// meanwhile). A thread that cannot start leaves the entries until the next put.
    fn start_sweeping(&'static self, st: &mut IdleState<K, V>) {
        if st.sweeping {
            return;
        }
        let every = (self.idle / 10).clamp(Duration::from_millis(1), Duration::from_secs(60));
        let spawned = std::thread::Builder::new()
            .name("bop-cache-idle".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(every);
                    if !self.sweep(Instant::now()) {
                        break;
                    }
                }
            });
        st.sweeping = spawned.is_ok();
    }

    /// Drop the entries not read for the idle time at `now`. False when no entry is left: the
    /// sweeping thread then ends (marked under the lock, so a put starts a new one).
    fn sweep(&self, now: Instant) -> bool {
        let mut st = self.state.lock_recover();
        st.entries
            .retain(|(_, _, used)| now.saturating_duration_since(*used) < self.idle);
        if st.entries.is_empty() {
            st.sweeping = false;
            return false;
        }
        true
    }

    /// [`IdleCache::sweep`] as the sweeping thread would run it at `now` (tests elsewhere in the
    /// crate, with a clock of their own).
    #[cfg(test)]
    pub(crate) fn sweep_at(&self, now: Instant) -> bool {
        self.sweep(now)
    }

    /// Whether no entry is cached (tests).
    #[cfg(test)]
    pub(crate) fn is_empty(&self) -> bool {
        self.state.lock_recover().entries.is_empty()
    }

    /// Entries cached (tests).
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.state.lock_recover().entries.len()
    }
}

#[cfg(test)]
mod tests;
