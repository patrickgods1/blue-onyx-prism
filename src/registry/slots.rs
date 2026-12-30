//! The served models ([`Slots`]): each one's worker ([`WorkerSlot`]), the lookup by name, the
//! default model, and the replacements that load in the background ([`Replacement`]). Only the
//! bookkeeping, which changes under one lock (`Served::slots`); no thread is started or stopped here.

use super::normalize_name;
use crate::config::Config;
use crate::worker::{Peers, WorkerHandle};
use std::collections::HashMap;
use std::sync::Arc;
use std::thread::JoinHandle;
use tokio_util::sync::CancellationToken;

/// The served model (index into the workers, looked up by normalized name in `by_name`) that
/// `config` makes the default: its effective default when that model is served, else the
/// first served model.
pub(super) fn default_by_name(
    config: &Config,
    by_name: &HashMap<String, usize>,
    served: usize,
) -> Option<usize> {
    config
        .effective_default_index()
        .and_then(|i| config.models.get(i))
        .and_then(|m| by_name.get(&m.key()).copied())
        .or((served > 0).then_some(0))
}

/// One served model: its handle (shared with the HTTP handlers that are using it), its own stop
/// token (a child of the generation's worker token) and its thread.
pub(super) struct WorkerSlot {
    pub(super) handle: Arc<WorkerHandle>,
    pub(super) stop: CancellationToken,
    pub(super) join: Option<JoinHandle<()>>,
}

/// A worker loading in the background while the model's current worker serves.
pub(super) struct Replacement {
    pub(super) slot: WorkerSlot,
    /// Tells this replacement from a later one of the same model.
    pub(super) id: u64,
    /// `LoadRequest::requested`, for the metrics when a failed replacement takes over.
    pub(super) requested: String,
    /// Another try of a better device ([`ModelRegistry::retry_better`]): it takes over only if
    /// it loads. A config reload takes over either way: its failure is the model's new state.
    ///
    /// [`ModelRegistry::retry_better`]: super::ModelRegistry::retry_better
    pub(super) upgrade: bool,
}

/// The served models. `by_name` and the default index always match `workers` (they change
/// together under one lock).
#[derive(Default)]
pub(super) struct Slots {
    pub(super) workers: Vec<WorkerSlot>,
    /// Lowercase name -> index into `workers`.
    pub(super) by_name: HashMap<String, usize>,
    pub(super) default_idx: Option<usize>,
    /// Normalized name -> reloads of that model in this generation.
    pub(super) reloads: HashMap<String, u64>,
    /// What the workers see of each other (night model switch); republished with `by_name`.
    pub(super) peers: Peers,
    /// Normalized name -> the replacement loading in the background, not served yet.
    pub(super) pending: HashMap<String, Replacement>,
}

impl Slots {
    pub(super) fn from_slots(
        workers: Vec<WorkerSlot>,
        default_idx: Option<usize>,
        peers: Peers,
    ) -> Self {
        let mut s = Self {
            workers,
            peers,
            ..Self::default()
        };
        s.rebuild_names();
        s.default_idx = default_idx.filter(|&i| i < s.workers.len());
        s
    }

    pub(super) fn rebuild_names(&mut self) {
        self.by_name = self
            .workers
            .iter()
            .enumerate()
            .map(|(i, w)| (normalize_name(&w.handle.name), i))
            .collect();
        self.peers.publish(self.workers.iter().map(|w| &w.handle));
    }

    /// Put the workers in `config` order (models it does not list keep their order at the end),
    /// rebuild the name map and resolve the default model.
    pub(super) fn reindex(&mut self, config: &Config) {
        let pos = |name: &str| config.model_index(name).unwrap_or(usize::MAX);
        self.workers.sort_by_key(|w| pos(&w.handle.name));
        self.rebuild_names();
        self.default_idx = default_by_name(config, &self.by_name, self.workers.len());
    }

    /// The worker serving `key` now.
    pub(super) fn current(&self, key: &str) -> Option<&WorkerSlot> {
        self.by_name.get(key).and_then(|&i| self.workers.get(i))
    }

    /// Put `slot` in the place of the worker serving `key` (the order and the default stay) and
    /// return that worker. The weak handles are republished under the caller's lock.
    pub(super) fn install(&mut self, key: &str, slot: WorkerSlot) -> Option<WorkerSlot> {
        let at = self.by_name.get(key).copied();
        let old = match at.and_then(|i| self.workers.get_mut(i)) {
            Some(w) => Some(std::mem::replace(w, slot)),
            None => {
                self.workers.push(slot);
                None
            }
        };
        *self.reloads.entry(key.to_string()).or_default() += u64::from(old.is_some());
        self.rebuild_names();
        old
    }
}
