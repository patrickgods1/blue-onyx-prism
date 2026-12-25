//! The light answer of `GET /v1/train?poll=1&have=...` that `TrainArea.follow` (`assets/train-area.js`) asks for every
//! few seconds: the epochs a page already holds are not sent again.
//!
//! `have` lists what the page holds, one `<run id>:<last epoch>:<prefix key>:<full key>` per run,
//! comma separated: the epoch of its last history row and the two keys the server sent with that
//! history (`history_keys`). A key is a digest of history rows ([`digests`]): the prefix key covers
//! every row but the last, the full key every row. The server finds the page's last epoch in its
//! own rows and answers, per run:
//!
//! - its rows up to that epoch digest to the full key: the page holds them all, so only the rows
//!   after it are sent (none for a run that did not change), with `history_since` = epoch + 1;
//! - else its rows before that epoch digest to the prefix key: only the last row changed (an eval
//!   event added its keys to the epoch's row), so it and the rows after it are sent, with
//!   `history_since` = that epoch;
//! - else (no such run on the page, a new attempt that restarted from epoch 1, the oldest rows
//!   dropped at [`crate::training::progress::MAX_HISTORY`], rows out of epoch order) the whole
//!   history, without `history_since`.
//!
//! The page keeps its rows before `history_since` and appends the ones sent
//! (`TrainMetrics.poll.merge` in `assets/train-metrics.js`, checked against [`answer`] by node in
//! the tests). Every answer carries the run's `history_keys` for the history it now stands for.
//!
//! The poll also leaves out what the page's tick never reads: `capability` (one full fetch on
//! load), `losses` (the history holds `loss`), the `log` of runs and tasks that are not queued,
//! running or paused (their log is on the rendered page) and the busy ones' lines past the last
//! [`POLL_LOG_LINES`], a run's install, benchmark and folder fields ([`UNREAD_RUN_FIELDS`]; of
//! `dataset` only `warnings`), the tasks' `result`, and the static `metrics` catalog once the page
//! sends `have` (its first poll has none and keeps the catalog). Without `poll` the answer is the
//! full one. What is left out is cleared before the record is serialized, never serialized only
//! to be dropped.
//!
//! A run's digests are computed once per history: [`Digests`] keeps them by run id and the
//! history's shared `Arc` (the running job's live one or the history cache's, a new `Arc` for
//! every change), so a poll of an unchanged run hashes nothing; it holds only the runs the last
//! answer listed.

use crate::sync::LockExt;
use crate::training::progress::EpochPoint;
use crate::training::service::RunRecord;
use crate::training::task::TaskRecord;
use serde_json::{Map, Value};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, Weak};

/// Log lines of a busy run or task in a poll answer (the page shows the last 40).
pub(super) const POLL_LOG_LINES: usize = 40;

/// Fields of a run the page's tick never reads, left out of a poll answer (the rendered page shows
/// them; they change only with a state the tick reloads the page for). Of `dataset` only
/// `warnings` stays.
const UNREAD_RUN_FIELDS: &[&str] = &[
    "output",
    "registered",
    "benchmark",
    "benchmark_error",
    "baseline",
    "run_dir",
];

/// Entries of `have` read (the rest are answered in full).
const MAX_HAVE: usize = 2000;

/// What the page holds of one run's history.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Have {
    pub(super) last_epoch: u32,
    pub(super) prefix: u64,
    pub(super) full: u64,
}

/// `have` of the query: run id -> what the page holds. Entries that do not parse are left out (that
/// run is answered in full).
pub(super) fn parse_have(raw: &str) -> HashMap<String, Have> {
    raw.split(',')
        .filter(|e| !e.is_empty())
        .take(MAX_HAVE)
        .filter_map(|e| {
            let mut parts = e.rsplitn(4, ':');
            let full = u64::from_str_radix(parts.next()?, 16).ok()?;
            let prefix = u64::from_str_radix(parts.next()?, 16).ok()?;
            let last_epoch = parts.next()?.parse().ok()?;
            let id = parts.next().filter(|id| !id.is_empty())?;
            Some((
                id.to_string(),
                Have {
                    last_epoch,
                    prefix,
                    full,
                },
            ))
        })
        .collect()
}

/// FNV-1a, 64 bit: stable across builds and restarts, so a page's keys stay valid after a service
/// restart that reads the same history.
#[derive(Clone, Copy)]
struct Fnv(u64);

impl Fnv {
    const START: Self = Self(crate::collect::hash::FNV_OFFSET);

    fn bytes(self, b: &[u8]) -> Self {
        Self(crate::collect::hash::fnv1a64_from(
            self.0,
            b.iter().copied(),
        ))
    }

    fn row(self, p: &EpochPoint) -> Self {
        let mut h = self
            .bytes(&p.epoch.to_le_bytes())
            .bytes(&p.elapsed_s.to_bits().to_le_bytes())
            .bytes(&(p.metrics.len() as u64).to_le_bytes());
        for (k, v) in &p.metrics {
            h = h
                .bytes(&(k.len() as u64).to_le_bytes())
                .bytes(k.as_bytes())
                .bytes(&v.to_bits().to_le_bytes());
        }
        h
    }
}

/// The digest of `rows[..i]` at index `i`, for every `i` in `0..=rows.len()`: element 0 stands for
/// no rows, the last for all of them.
fn digests(rows: &[EpochPoint]) -> Vec<u64> {
    let mut out = Vec::with_capacity(rows.len() + 1);
    let mut h = Fnv::START;
    out.push(h.0);
    for r in rows {
        h = h.row(r);
        out.push(h.0);
    }
    out
}

/// The digests ([`digests`]) of each run's history the polls answered, by run id: the history
/// they are of (weak: it does not keep the epochs alive, and the allocation it pins cannot be
/// reused by another history while the entry lives, so a pointer match is the same `Arc`, whose
/// epochs never change) and the digests. Rebuilt for a run whose history is another `Arc`; runs
/// an answer does not list are dropped ([`answer`]), so it holds at most the listed runs.
pub(super) struct Digests {
    by_run: Mutex<Option<DigestMap>>,
    /// Histories hashed (tests).
    #[cfg(test)]
    hashed: std::sync::atomic::AtomicUsize,
}

type DigestMap = HashMap<String, (Weak<Vec<EpochPoint>>, Arc<Vec<u64>>)>;

/// The server's polls' digests.
static DIGESTS: Digests = Digests::new();

impl Digests {
    pub(super) const fn new() -> Self {
        Self {
            by_run: Mutex::new(None),
            #[cfg(test)]
            hashed: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// [`digests`] of run `id`'s `rows`, kept when they are of the same `Arc`.
    fn of(&self, id: &str, rows: &Arc<Vec<EpochPoint>>) -> Arc<Vec<u64>> {
        if let Some((w, d)) = self.by_run.lock_recover().as_ref().and_then(|c| c.get(id))
            && std::ptr::eq(w.as_ptr(), Arc::as_ptr(rows))
        {
            return Arc::clone(d);
        }
        #[cfg(test)]
        self.hashed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // Hashed outside the lock.
        let d = Arc::new(digests(rows));
        self.by_run
            .lock_recover()
            .get_or_insert_with(HashMap::new)
            .insert(id.to_string(), (Arc::downgrade(rows), Arc::clone(&d)));
        d
    }

    /// Drop the digests of every run not in `listed` (removed runs).
    fn keep(&self, listed: &std::collections::HashSet<&str>) {
        if let Some(c) = self.by_run.lock_recover().as_mut() {
            c.retain(|id, _| listed.contains(id.as_str()));
        }
    }
}

/// A key as the page sends it back.
fn hex(k: u64) -> String {
    format!("{k:016x}")
}

/// Where the rows to send start, given what the page holds: `Some(i)` = send `rows[i..]` with
/// `history_since` = the epoch the page keeps rows before; None = the whole history.
fn resume_at(rows: &[EpochPoint], d: &[u64], have: Option<&Have>) -> Option<(usize, u32)> {
    let have = have?;
    if !rows
        .windows(2)
        .all(|w| matches!(w, [a, b] if a.epoch < b.epoch))
    {
        return None;
    }
    let i = rows.iter().position(|r| r.epoch == have.last_epoch)?;
    if d.get(i + 1) == Some(&have.full) {
        Some((i + 1, have.last_epoch.saturating_add(1)))
    } else if d.get(i) == Some(&have.prefix) {
        Some((i, have.last_epoch))
    } else {
        None
    }
}

/// `r` with its epochs `rows` as the poll answers it ([`answer`]). `rows` is shared (the
/// history cache's or the running job's copy): only the rows sent are serialized, and their
/// digests come from `digests` ([`Digests::of`]).
fn run_value(
    mut r: RunRecord,
    rows: &Arc<Vec<EpochPoint>>,
    have: Option<&Have>,
    digests: &Digests,
) -> Value {
    if let Some(p) = r.progress.as_mut() {
        p.losses.clear();
        // A record that still holds epochs of its own was handed `rows` from them
        // ([`crate::training::service::history::share`]); none is serialized from the record.
        p.history.clear();
    }
    let busy = r.state.is_busy();
    if busy {
        let skip = r.log.len().saturating_sub(POLL_LOG_LINES);
        r.log.drain(..skip);
    } else {
        // Removed from the answer below: not serialized first.
        r.log = Vec::new();
    }
    // [`UNREAD_RUN_FIELDS`], likewise (their keys are removed below).
    r.output = None;
    r.registered = None;
    r.benchmark = None;
    r.benchmark_error = None;
    r.baseline = None;
    let mut v = serde_json::to_value(&r).unwrap_or(Value::Null);
    let Some(obj) = v.as_object_mut() else {
        return v;
    };
    if !busy {
        obj.remove("log");
    }
    for k in UNREAD_RUN_FIELDS {
        obj.remove(*k);
    }
    if let Some(d) = obj.get_mut("dataset").and_then(Value::as_object_mut) {
        d.retain(|k, _| k == "warnings");
    }
    if let Some(p) = obj.get_mut("progress").and_then(Value::as_object_mut) {
        p.remove("losses");
        let d = digests.of(&r.id, rows);
        let (from, since) = match resume_at(rows, &d, have) {
            Some((i, since)) => (i, Some(since)),
            None => (0, None),
        };
        p.insert(
            "history".into(),
            serde_json::to_value(rows.get(from..).unwrap_or_default()).unwrap_or_default(),
        );
        if let Some(s) = since {
            p.insert("history_since".into(), Value::from(s));
        }
        // Keys of every row but the last, and of all of them (`d` has one more entry than rows).
        if let [.., prefix, full] = d.as_slice()
            && !rows.is_empty()
        {
            p.insert(
                "history_keys".into(),
                Value::from(vec![hex(*prefix), hex(*full)]),
            );
        }
    }
    v
}

/// A task as the poll answers it ([`task_value`]): every field of a [`TaskRecord`] borrowed, but
/// no `result` and a `log` only while it is busy (its tail), so neither is serialized only to be
/// dropped again (audit 2026-11, phase 5).
#[derive(serde::Serialize)]
struct TaskPoll<'a> {
    id: &'a str,
    kind: crate::training::task::TaskKind,
    title: &'a str,
    created: &'a str,
    state: crate::training::service::RunState,
    stage: Option<&'a str>,
    step: usize,
    steps: usize,
    percent: u8,
    detail: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    log: Option<&'a [String]>,
    summary: Option<&'a str>,
    error: Option<&'a str>,
    finished: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    after: Option<&'a str>,
    #[serde(skip_serializing_if = "no_uses")]
    uses: &'a [String],
}

/// `TaskRecord::uses`'s own `skip_serializing_if`, through the borrow.
fn no_uses(u: &&[String]) -> bool {
    u.is_empty()
}

/// `t` as the poll answers it: no `result`, a `log` only while it is busy (its tail).
fn task_value(t: &TaskRecord) -> Value {
    // Every field named, so a field added to the record fails to compile here until it is listed.
    let TaskRecord {
        id,
        kind,
        title,
        created,
        state,
        stage,
        step,
        steps,
        percent,
        detail,
        log,
        summary,
        result: _,
        error,
        finished,
        after,
        uses,
    } = t;
    let log = state.is_busy().then(|| {
        let skip = log.len().saturating_sub(POLL_LOG_LINES);
        log.get(skip..).unwrap_or_default()
    });
    serde_json::to_value(TaskPoll {
        id,
        kind: *kind,
        title,
        created,
        state: *state,
        stage: stage.as_deref(),
        step: *step,
        steps: *steps,
        percent: *percent,
        detail,
        log,
        summary: summary.as_deref(),
        error: error.as_deref(),
        finished: finished.as_deref(),
        after: after.as_deref(),
        uses,
    })
    .unwrap_or(Value::Null)
}

/// The poll answer (see the module docs) of `runs` and `tasks` for a page holding `have`; None =
/// the query had no `have` (the page's first poll), so the answer carries the `metrics` catalog,
/// which the page keeps.
pub(super) fn answer(
    runs: Vec<crate::training::service::Shown>,
    tasks: &[TaskRecord],
    busy: bool,
    metric_columns: Value,
    metrics: Value,
    have: Option<&HashMap<String, Have>>,
) -> Value {
    answer_with(&DIGESTS, runs, tasks, busy, metric_columns, metrics, have)
}

/// [`answer`] with the digests kept in `digests`.
fn answer_with(
    digests: &Digests,
    runs: Vec<crate::training::service::Shown>,
    tasks: &[TaskRecord],
    busy: bool,
    metric_columns: Value,
    metrics: Value,
    have: Option<&HashMap<String, Have>>,
) -> Value {
    let none = HashMap::new();
    let held = have.unwrap_or(&none);
    let listed: std::collections::HashSet<&str> = runs.iter().map(|(r, _)| r.id.as_str()).collect();
    digests.keep(&listed);
    let mut out = Map::new();
    out.insert("busy".into(), Value::from(busy));
    out.insert(
        "runs".into(),
        Value::from(
            runs.into_iter()
                .map(|(r, rows)| {
                    let h = held.get(&r.id);
                    run_value(r, &rows, h, digests)
                })
                .collect::<Vec<_>>(),
        ),
    );
    out.insert(
        "tasks".into(),
        Value::from(tasks.iter().map(task_value).collect::<Vec<_>>()),
    );
    out.insert("metric_columns".into(), metric_columns);
    if have.is_none() {
        out.insert("metrics".into(), metrics);
    }
    Value::Object(out)
}

#[cfg(test)]
mod tests;
