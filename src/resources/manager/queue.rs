//! The queue in front of the download worker: [`Manager`] (start, enqueue, cancel, wait, shutdown)
//! with its [`ManagerOptions`], the state it shares with the worker (`Shared`), the subscribers of
//! terminal events, the [`Waiter`]s, and [`install_all`] and [`install_each`] for the CLI.

use super::*;

/// Partial and verified archive downloads, under the download root.
pub(crate) const DOWNLOADS_DIR: &str = ".downloads";

/// First retry delay.
pub(crate) const BACKOFF_MIN: Duration = Duration::from_secs(30);
/// Longest retry delay.
pub(crate) const BACKOFF_MAX: Duration = Duration::from_secs(300);

/// Attempts per job in the service before it gives up (30 + 60 + 120 + 240 + 7 x 300 s of
/// backoff between them: about 43 minutes).
pub const SERVICE_MAX_ATTEMPTS: u32 = 12;
/// How long [`Manager::shutdown`] waits for the worker before detaching it.
pub(crate) const SHUTDOWN_JOIN: Duration = Duration::from_secs(5);

/// Delay before retry number `attempt` (1-based): 30 s, 60 s, 120 s, 240 s, then 300 s.
pub fn backoff(attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(16);
    BACKOFF_MIN
        .checked_mul(1u32 << shift)
        .unwrap_or(BACKOFF_MAX)
        .min(BACKOFF_MAX)
}

/// Who hears of terminal events: a list of its own, so that a listener can be on it before there
/// is a manager (`provision::Provisioner` owns the service's).
#[derive(Debug, Clone, Default)]
pub struct Subscribers(Arc<Mutex<Vec<Sender<Event>>>>);

impl Subscribers {
    /// Terminal events from now on (installed / failed), until the [`Subscription`] is dropped.
    pub fn subscribe(&self) -> Subscription {
        let (tx, events) = crossbeam_channel::unbounded();
        self.0.lock_recover().push(tx.clone());
        Subscription {
            events,
            tx,
            list: self.clone(),
        }
    }

    pub(crate) fn emit(&self, ev: &Event) {
        for s in self.0.lock_recover().iter() {
            // Cannot fail: a listener keeps its receiver until it has left the list.
            let _ = s.send(ev.clone());
        }
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.0.lock_recover().len()
    }
}

/// A place on a list of [`Subscribers`], given up on drop: a download may be far off, so nothing
/// else would take the listeners of past generations off the list.
#[derive(Debug)]
pub struct Subscription {
    events: Receiver<Event>,
    tx: Sender<Event>,
    list: Subscribers,
}

impl std::ops::Deref for Subscription {
    type Target = Receiver<Event>;

    fn deref(&self) -> &Receiver<Event> {
        &self.events
    }
}

impl Drop for Subscription {
    fn drop(&mut self) {
        let mut listeners = self.list.0.lock_recover();
        listeners.retain(|s| !s.same_channel(&self.tx));
    }
}

/// Progress hook: called on every state change (downloads at most every 100 ms). It must not call the
/// manager, which can hold a lock then.
pub(crate) type ProgressFn = Arc<dyn Fn(&Status) + Send + Sync>;

/// How gated downloads sign in.
#[derive(Clone)]
pub struct HfAuth {
    /// The only host that gets the token (tests: the loopback fixture).
    pub host: String,
    /// The token now; called for every attempt.
    pub token: Arc<dyn Fn() -> Option<HfToken> + Send + Sync>,
}

impl std::fmt::Debug for HfAuth {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfAuth")
            .field("host", &self.host)
            .finish_non_exhaustive()
    }
}

impl HfAuth {
    /// [`hf_token::lookup`] under the download root.
    fn for_root(root: PathBuf) -> Self {
        Self {
            host: hf_token::HF_HOST.to_string(),
            token: Arc::new(move || hf_token::lookup(&root).token().cloned()),
        }
    }
}

/// Manager settings.
#[derive(Clone)]
pub struct ManagerOptions {
    /// Download root: holds the lock file and `.downloads/`.
    pub root: PathBuf,
    /// Retry failed jobs with [`backoff`] (the service); the CLI fails fast.
    pub retry: bool,
    /// How long to wait for another process's lock before failing the attempt (None = wait).
    pub lock_wait: Option<Duration>,
    pub on_progress: Option<ProgressFn>,
    /// Retry schedule (tests shorten it).
    pub backoff: fn(u32) -> Duration,
    /// Free bytes on the volume of a folder that may not exist yet, None when unknown (tests set it).
    pub free_space: fn(&Path) -> Option<u64>,
    /// With `retry`: give up after this many attempts of one job (None = retry forever). The
    /// service uses [`SERVICE_MAX_ATTEMPTS`].
    pub max_attempts: Option<u32>,
    /// Sign-in of gated resources.
    pub hf: HfAuth,
    /// Who hears of terminal events (a list of this manager's own unless given one).
    pub subscribers: Subscribers,
}

impl ManagerOptions {
    pub fn new(root: impl Into<PathBuf>) -> Self {
        let root = root.into();
        Self {
            hf: HfAuth::for_root(root.clone()),
            root,
            retry: false,
            lock_wait: None,
            on_progress: None,
            backoff,
            // The crate's own tests must not depend on the disk they run on.
            free_space: if cfg!(test) {
                |_| None
            } else {
                crate::retention::free_bytes
            },
            max_attempts: None,
            subscribers: Subscribers::default(),
        }
    }
}

impl std::fmt::Debug for ManagerOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ManagerOptions")
            .field("root", &self.root)
            .field("retry", &self.retry)
            .field("lock_wait", &self.lock_wait)
            .field("max_attempts", &self.max_attempts)
            .finish_non_exhaustive()
    }
}

pub(super) struct Shared {
    pub(super) opts: ManagerOptions,
    statuses: Mutex<BTreeMap<String, Status>>,
    changed: Condvar,
    pub(super) stop: AtomicBool,
    /// Set by [`Manager::shutdown`] and by a [`Manager::cancel`] of the running job; the running
    /// job's download, hash and extraction loops check it (reset when the next job starts).
    pub(super) abort: AtomicBool,
    /// Cancelled keys and the running one (one lock, so a cancel and the worker's pickup of the
    /// same key cannot miss each other).
    pub(super) cancels: Mutex<Cancels>,
    /// Who wants each key ([`Interest`]).
    interest: Mutex<HashMap<String, Interest>>,
    /// The worker thread has exited (stopped, or died: see `dead_reason`).
    dead: AtomicBool,
    /// Why the worker died (None after a normal stop).
    pub(super) dead_reason: Mutex<Option<String>>,
}

/// See [`Shared::cancels`].
#[derive(Debug, Default)]
pub(super) struct Cancels {
    pub(super) keys: HashSet<String>,
    pub(super) running: Option<String>,
    /// The running job, cancelled, was asked for again: the worker queues this one when it has ended.
    pub(super) again: Option<Job>,
}

/// Who wants a key: `pinned` by a plain [`Manager::enqueue`] until the job ends, plus the
/// [`Waiter`]s of [`Manager::enqueue_waiting`].
#[derive(Debug, Default, Clone, Copy)]
struct Interest {
    pinned: bool,
    waiters: usize,
}

/// The error text of a cancelled job.
pub const CANCELLED: &str = "cancelled";

impl Shared {
    pub(super) fn set(&self, job: &Job, state: State) {
        let status = Status {
            key: job.key(),
            id: job.resource.id,
            title: job.resource.title,
            size: job.resource.size(),
            target: job.target.clone(),
            state,
        };
        self.publish(status);
    }

    /// Store `status`, tell the hook and the waiters; a final state ends the key's pin.
    fn publish(&self, status: Status) {
        if let Some(hook) = &self.opts.on_progress {
            hook(&status);
        }
        if status.state.is_final() {
            let mut interest = self.interest.lock_recover();
            if let Some(i) = interest.get_mut(&status.key) {
                i.pinned = false;
                if i.waiters == 0 {
                    interest.remove(&status.key);
                }
            }
        }
        let mut map = self.statuses.lock_recover();
        map.insert(status.key.clone(), status);
        drop(map);
        self.changed.notify_all();
    }

    /// The key was cancelled since it was last queued.
    pub(super) fn is_cancelled(&self, key: &str) -> bool {
        self.cancels.lock_recover().keys.contains(key)
    }

    /// Cancel `key` (see [`Manager::cancel`]).
    fn cancel(&self, key: &str) -> bool {
        let mut cancels = self.cancels.lock_recover();
        let Some(st) = self.statuses.lock_recover().get(key).cloned() else {
            return false;
        };
        if st.state.is_final() {
            return false;
        }
        cancels.keys.insert(key.to_string());
        if cancels.running.as_deref() == Some(key) {
            // The worker marks it cancelled when the job returns.
            cancels.again = None;
            self.abort.store(true, Ordering::SeqCst);
        } else {
            let attempts = match st.state {
                State::Failed { attempts, .. } => attempts,
                _ => 0,
            };
            drop(cancels);
            self.publish(Status {
                state: State::Failed {
                    error: CANCELLED.to_string(),
                    retry_at: None,
                    attempts,
                },
                ..st.clone()
            });
            self.emit(Event::Failed {
                key: st.key,
                id: st.id,
                error: CANCELLED.to_string(),
                retry_at: None,
            });
        }
        tracing::info!("download of {} cancelled", st.id);
        true
    }

    /// Start the worker's stop: no new job, the running one abandoned.
    fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.abort.store(true, Ordering::SeqCst);
    }

    fn state(&self, key: &str) -> Option<State> {
        let map = self.statuses.lock_recover();
        map.get(key).map(|s| s.state.clone())
    }

    pub(super) fn emit(&self, ev: Event) {
        self.opts.subscribers.emit(&ev);
    }

    /// Mark `job` failed for good (no retry) and tell the subscribers.
    fn fail(&self, job: &Job, error: String, attempts: u32) {
        crate::metrics::DOWNLOADS
            .failures
            .fetch_add(1, Ordering::Relaxed);
        self.set(
            job,
            State::Failed {
                error: error.clone(),
                retry_at: None,
                attempts,
            },
        );
        self.emit(Event::Failed {
            key: job.key(),
            id: job.resource.id,
            error,
            retry_at: None,
        });
    }

    /// Text for jobs the dead worker will never run.
    fn worker_gone_message(&self) -> String {
        let reason = self.dead_reason.lock_recover().clone();
        match reason {
            Some(r) => format!(
                "the download worker stopped ({r}); this is usually a missing TLS certificate \
                 store or an exhausted thread/file limit; fix it, then start the \
                 download, export or job again"
            ),
            None => "the download manager was stopped before this download finished; start the \
                     download, export or job again"
                .to_string(),
        }
    }

    /// Fail every job that is not final (the worker is gone and will never finish them).
    fn fail_unfinished(&self) {
        let error = self.worker_gone_message();
        let pending: Vec<Status> = {
            let map = self.statuses.lock_recover();
            map.values()
                .filter(|s| !s.state.is_final())
                .cloned()
                .collect()
        };
        for st in pending {
            let attempts = match st.state {
                State::Failed { attempts, .. } => attempts,
                _ => 0,
            };
            crate::metrics::DOWNLOADS
                .failures
                .fetch_add(1, Ordering::Relaxed);
            let state = State::Failed {
                error: error.clone(),
                retry_at: None,
                attempts,
            };
            if let Some(hook) = &self.opts.on_progress {
                hook(&Status {
                    state: state.clone(),
                    ..st.clone()
                });
            }
            self.statuses.lock_recover().insert(
                st.key.clone(),
                Status {
                    state,
                    ..st.clone()
                },
            );
            self.emit(Event::Failed {
                key: st.key.clone(),
                id: st.id,
                error: error.clone(),
                retry_at: None,
            });
        }
        self.changed.notify_all();
    }
}

/// Runs when the worker thread exits, normally or by panic: marks the manager dead and, unless
/// it was stopped on purpose, fails every job it will never run (RS-04).
pub(super) struct WorkerExit<'a>(pub(super) &'a Shared);

impl Drop for WorkerExit<'_> {
    fn drop(&mut self) {
        let shared = self.0;
        let stopping = shared.stop.load(Ordering::SeqCst);
        if std::thread::panicking() {
            let mut reason = shared.dead_reason.lock_recover();
            reason.get_or_insert_with(|| "the worker thread panicked".to_string());
        }
        shared.dead.store(true, Ordering::SeqCst);
        if !stopping {
            tracing::error!("download manager: {}", shared.worker_gone_message());
            shared.fail_unfinished();
        } else {
            shared.changed.notify_all();
        }
    }
}

pub(super) enum Msg {
    Job(Box<Job>),
    Stop,
}

/// The download manager. Cheap to share behind an `Arc`; dropping it stops the worker (an
/// unfinished download keeps its `.partial` file for the next start).
pub struct Manager {
    shared: Arc<Shared>,
    tx: Sender<Msg>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl std::fmt::Debug for Manager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Manager")
            .field("root", &self.shared.opts.root)
            .finish_non_exhaustive()
    }
}

impl Manager {
    /// Start the worker thread.
    #[allow(
        clippy::expect_used,
        reason = "invariant: the OS can create one more thread at startup; without it the \
                  process cannot work at all, so failing to spawn is a controlled abort"
    )]
    pub fn start(opts: ManagerOptions) -> Self {
        let shared = Arc::new(Shared {
            opts,
            statuses: Mutex::new(BTreeMap::new()),
            changed: Condvar::new(),
            stop: AtomicBool::new(false),
            abort: AtomicBool::new(false),
            cancels: Mutex::new(Cancels::default()),
            interest: Mutex::new(HashMap::new()),
            dead: AtomicBool::new(false),
            dead_reason: Mutex::new(None),
        });
        let (tx, rx) = crossbeam_channel::unbounded();
        let worker = Arc::clone(&shared);
        let thread = std::thread::Builder::new()
            .name("downloads".into())
            .spawn(move || worker_loop(&worker, &rx))
            .expect("spawning the download thread (OS thread limit or out of memory)");
        Self {
            shared,
            tx,
            thread: Mutex::new(Some(thread)),
        }
    }

    /// Queue `job` unless the same key is already queued, running or installed (and still is:
    /// an install that lost a file is queued again). Returns the key. The key stays wanted until
    /// the job ends: a [`Waiter::give_up`] does not cancel it meanwhile. One that was cancelled and still
    /// runs is queued when it has stopped, and is not reported as cancelled.
    pub fn enqueue(&self, job: Job) -> String {
        self.shared
            .interest
            .lock_recover()
            .entry(job.key())
            .or_default()
            .pinned = true;
        self.enqueue_inner(job)
    }

    /// [`Self::enqueue`] for one waiter that may give up ([`Waiter::give_up`] cancels the job when
    /// nobody else wants it). Dropping the waiter without giving up leaves the job alone.
    pub fn enqueue_waiting(&self, job: Job) -> Waiter {
        let key = job.key();
        self.shared
            .interest
            .lock_recover()
            .entry(key.clone())
            .or_default()
            .waiters += 1;
        self.enqueue_inner(job);
        Waiter {
            shared: Arc::clone(&self.shared),
            key,
            released: false,
        }
    }

    /// Cancel `key`: a queued or retrying job ends at once, the running one at its next stop
    /// check, as `Failed { retry_at: None, error: "cancelled" }` (its `.partial` is kept for a
    /// later attempt). Returns whether there was an unfinished job to cancel.
    pub fn cancel(&self, key: &str) -> bool {
        self.shared.cancel(key)
    }

    /// `key` was cancelled since it was last asked for: one that still runs is stopping.
    pub(crate) fn is_cancelled(&self, key: &str) -> bool {
        self.shared.is_cancelled(key)
    }

    fn enqueue_inner(&self, job: Job) -> String {
        let key = job.key();
        if self.is_alive() {
            let mut cancels = self.shared.cancels.lock_recover();
            if cancels.running.as_ref() == Some(&key) && cancels.keys.contains(&key) {
                cancels.again = Some(job);
                return key;
            }
        }
        let busy = match self.shared.state(&key) {
            Some(
                State::Queued | State::Downloading { .. } | State::Verifying | State::Extracting,
            ) => true,
            Some(State::Installed) => {
                job.local_archives.is_some() || is_installed(job.resource, &job.target)
            }
            _ => false,
        };
        if !busy {
            // A fresh request: an earlier cancel of the key no longer applies.
            self.shared.cancels.lock_recover().keys.remove(&key);
            self.shared.set(&job, State::Queued);
            let sent = self.tx.send(Msg::Job(Box::new(job.clone()))).is_ok();
            // Checked after the status is Queued: a worker dying concurrently either sees
            // the Queued status in `fail_unfinished`, or has already set `dead` (SeqCst).
            if !sent || self.shared.dead.load(Ordering::SeqCst) {
                let error = self.shared.worker_gone_message();
                tracing::warn!("download of {} not started: {error}", job.resource.id);
                self.shared.fail(&job, error, 0);
            }
        }
        key
    }

    /// The worker thread still runs (false after [`Self::shutdown`] or when it died).
    pub fn is_alive(&self) -> bool {
        !self.shared.dead.load(Ordering::SeqCst)
    }

    pub fn status(&self, key: &str) -> Option<Status> {
        let map = self.shared.statuses.lock_recover();
        map.get(key).cloned()
    }

    /// Somebody waits for `key` ([`Self::enqueue_waiting`]).
    pub(crate) fn is_waited_for(&self, key: &str) -> bool {
        let interest = self.shared.interest.lock_recover();
        interest.get(key).is_some_and(|i| i.waiters > 0)
    }

    /// Drop the remembered status of `key` (after its files were removed), so it can be
    /// queued again. Queued or running jobs are kept.
    pub fn forget(&self, key: &str) {
        let mut map = self.shared.statuses.lock_recover();
        if map.get(key).is_some_and(|s| s.state.is_final()) {
            map.remove(key);
        }
    }

    /// Every job seen so far.
    pub fn statuses(&self) -> Vec<Status> {
        let map = self.shared.statuses.lock_recover();
        map.values().cloned().collect()
    }

    /// Terminal events from now on (installed / failed).
    pub fn subscribe(&self) -> Subscription {
        self.shared.opts.subscribers.subscribe()
    }

    /// Block until every key is final ([`State::is_final`]) or `timeout` passes. Returns the
    /// statuses of `keys`.
    pub fn wait(&self, keys: &[String], timeout: Option<Duration>) -> Vec<Status> {
        let deadline = timeout.map(|t| Instant::now() + t);
        let mut map = self.shared.statuses.lock_recover();
        loop {
            let done = keys
                .iter()
                .all(|k| map.get(k).is_some_and(|s| s.state.is_final()));
            if done || self.shared.dead.load(Ordering::SeqCst) {
                break;
            }
            let wait = match deadline {
                Some(d) => match d.checked_duration_since(Instant::now()) {
                    Some(left) => left,
                    None => break,
                },
                None => Duration::from_secs(1),
            };
            map = self
                .shared
                .changed
                .wait_timeout(map, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        keys.iter().filter_map(|k| map.get(k).cloned()).collect()
    }

    /// Stop the worker (the current download is abandoned, its `.partial` kept) and join it
    /// for at most `SHUTDOWN_JOIN`; a worker still busy after that (a hash or an extraction
    /// between two stop checks, a stalled read) is detached and logged.
    pub fn shutdown(&self) {
        self.shutdown_by(Instant::now() + SHUTDOWN_JOIN);
    }

    /// Ask the worker to stop without waiting (the running download is abandoned at its next
    /// stop check). [`Self::shutdown_by`] then joins it.
    pub fn request_stop(&self) {
        self.shared.request_stop();
        let _ = self.tx.send(Msg::Stop);
    }

    /// [`Self::shutdown`] joining the worker until `deadline` at most (never past
    /// `SHUTDOWN_JOIN` from now). Idempotent.
    pub fn shutdown_by(&self, deadline: Instant) {
        self.request_stop();
        let until = deadline.min(Instant::now() + SHUTDOWN_JOIN);
        let thread = self.thread.lock_recover().take();
        if let Some(h) = thread
            && crate::sync::join_within(h, until, "downloads").is_err()
        {
            tracing::warn!(
                "download worker still busy after the stop request; leaving it to finish \
                 in the background (an unfinished download resumes on the next start)"
            );
        }
    }
}

impl Drop for Manager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// One waiter's interest in a key queued by [`Manager::enqueue_waiting`]. Dropping it only ends
/// the interest; [`Self::give_up`] also cancels the job when nobody else wants it.
#[derive(Debug)]
pub struct Waiter {
    shared: Arc<Shared>,
    key: String,
    released: bool,
}

impl std::fmt::Debug for Shared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Shared")
            .field("root", &self.opts.root)
            .finish_non_exhaustive()
    }
}

impl Waiter {
    /// The job's key.
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Stop waiting and cancel the job ([`Manager::cancel`]) unless another waiter or a plain
    /// enqueue still wants it. Returns whether it was cancelled.
    pub fn give_up(mut self) -> bool {
        let last = self.release();
        last && self.shared.cancel(&self.key)
    }

    /// End this interest; true when nobody wants the key any more.
    fn release(&mut self) -> bool {
        if self.released {
            return false;
        }
        self.released = true;
        let mut interest = self.shared.interest.lock_recover();
        let Some(i) = interest.get_mut(&self.key) else {
            return true;
        };
        i.waiters = i.waiters.saturating_sub(1);
        let last = i.waiters == 0 && !i.pinned;
        if i.waiters == 0 && !i.pinned {
            interest.remove(&self.key);
        }
        last
    }
}

impl Drop for Waiter {
    fn drop(&mut self) {
        self.release();
    }
}

/// [`install_each`], an error when any job is not installed.
pub fn install_all(opts: ManagerOptions, jobs: Vec<Job>) -> Result<Vec<Status>> {
    let (statuses, end) = install_each(opts, jobs);
    end.map(|()| statuses)
}

/// Install `jobs` now (CLI): one manager, no retries, wait for all. What became of each, and an
/// error that lists every job that is not installed (`not_installed`), for the caller to return when
/// it is done with the others.
pub fn install_each(opts: ManagerOptions, jobs: Vec<Job>) -> (Vec<Status>, Result<()>) {
    let manager = Manager::start(ManagerOptions {
        retry: false,
        ..opts
    });
    let keys: Vec<String> = jobs.into_iter().map(|j| manager.enqueue(j)).collect();
    let statuses = manager.wait(&keys, None);
    manager.shutdown();
    let failed = not_installed(&keys, &statuses);
    let end = if failed.is_empty() {
        Ok(())
    } else {
        Err(anyhow!(
            "{} (after a network error, check the connection and the proxy; then run the command \
             again: interrupted downloads resume)",
            failed.join("; ")
        ))
    };
    (statuses, end)
}

/// One line per key of `keys` that `statuses` (a [`Manager::wait`]) does not show installed:
/// failed, still queued or downloading (a wait ends early when the worker dies, before its jobs
/// are marked failed), or missing. Only "installed" is success (QA-080: a worker that died could
/// otherwise make a `fetch` report success with nothing installed).
fn not_installed(keys: &[String], statuses: &[Status]) -> Vec<String> {
    keys.iter()
        .filter_map(|k| match statuses.iter().find(|s| &s.key == k) {
            None => Some(format!(
                "{k}: never started (the download worker stopped; see the log)"
            )),
            Some(s) => match &s.state {
                State::Installed => None,
                State::Failed { error, .. } => Some(format!("{}: {error}", s.id)),
                other => Some(format!(
                    "{}: {} when the download worker stopped (see the log)",
                    s.id,
                    other.describe()
                )),
            },
        })
        .collect()
}

#[cfg(test)]
mod not_installed_tests {
    use super::*;

    fn status(key: &str, id: &'static str, state: State) -> Status {
        Status {
            key: key.into(),
            id,
            title: id,
            size: 0,
            target: PathBuf::from("t"),
            state,
        }
    }

    /// QA-080: a wait that ended because the worker died returns jobs still queued or
    /// downloading (and none for a key it never saw); `install_all` fails on each of them, not
    /// only on the ones marked failed.
    #[test]
    fn a_job_the_worker_did_not_finish_is_a_failure() {
        let keys: Vec<String> = ["a@t", "b@t", "c@t", "d@t"].map(String::from).to_vec();
        let statuses = vec![
            status("a@t", "a", State::Installed),
            status(
                "b@t",
                "b",
                State::Downloading {
                    bytes: 5_000_000,
                    total: 10_000_000,
                },
            ),
            status(
                "c@t",
                "c",
                State::Failed {
                    error: "HTTP 404".into(),
                    retry_at: None,
                    attempts: 1,
                },
            ),
        ];
        let failed = not_installed(&keys, &statuses);
        assert_eq!(failed.len(), 3, "{failed:?}");
        assert!(failed[0].starts_with("b: downloading 50%"), "{failed:?}");
        assert_eq!(failed[1], "c: HTTP 404");
        assert!(failed[2].starts_with("d@t: never started"), "{failed:?}");
        let done = vec![status("a@t", "a", State::Installed)];
        assert!(not_installed(&keys[..1], &done).is_empty());
    }
}

#[cfg(test)]
mod tests;
