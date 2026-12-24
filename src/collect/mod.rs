//! Dataset collector (`collect` config section, default off): saves frames Blue Iris sends,
//! with a sidecar JSON of what the model saw and did, for the later review, auto-label and
//! training stages. Layout and schema: `docs/reference/file-formats.md`.
//!
//! Flow: the worker's `finish` (or, for verified requests, the verify lane) builds a [`Draft`]
//! from the request (model, device, request id, camera key, scene, raw detections before the
//! rules, suppressed boxes with reasons, the reply's predictions, verifier outcomes), replies,
//! and then hands the draft with the request's own encoded bytes (a cheap `Bytes` clone, no
//! re-encode) to [`submit`]: a `try_send` into a bounded channel. A full channel drops the
//! frame and counts `dataset_dropped_total{reason="queue_full"}`; the inference thread never
//! waits and the reply is never delayed. One collector thread ([`store`]) decides the buckets
//! ([`record::decide`]), applies sampling, per-camera rate limits and the dHash + block-diff
//! dedup ([`blockdiff`]; both must agree), writes the files atomically, maintains the per-day `index.jsonl` and the in-memory [`layout::Summary`]
//! the Collect tab shows, applies the caps through [`crate::retention::prune_dataset`] and
//! stops on low free space or a full disk until space is back, and while the dataset folder's
//! drive is gone until it is there again. [`health`] turns its counts into
//! what the pages say.
//!
//! The thread runs below normal priority ([`crate::backend::priority::lower_this_thread`],
//! audit 2026-11 RA-116): frames are best effort (a starved thread shows as
//! `dataset_dropped_total{reason="queue_full"}`), and its work is bounded by the rate limits: the
//! luma decode (grayscale JPEG), the dHash, the block thumbnail and test, and the writes only
//! happen for frames that passed them. It takes the process-wide label write lock only for one
//! frame's read and unlinks at a time in a prune, so a Review save waits at most that long.
//!
//! Idle (audit 2026-11 phase 6): between messages the thread blocks on its channel, waking only for
//! the check for free space or the folder while collection is stopped ([`store::FREE_CHECK_INTERVAL`]) and for its
//! own prune timer while collection is on ([`PRUNE_INTERVAL`]); with neither it waits for the next
//! message. A prune request walks the folder only when a cap may have work
//! ([`store::Store::prune_if_due`]), and with collection off and both caps 0 no thread is started
//! for one.
//!
//! Frames another process writes (`train import` on the command line): a page that reads the
//! collector's figures (every open page does, for the rail) asks for a look
//! ([`Collector::ask_look`]), and the thread then compares the length of every index file with what
//! it counted ([`store::Store::look_for_others`]). The page never waits for it: it shows the new
//! figures the next time it asks. What is asked of the thread this way ([`Asks`]) stands beside the
//! channel, so a full queue loses none of it.
//!
//! Panics and stops (audit 2026-11 phase 1): every step of the thread (a frame, a prune, a
//! resume, a rescan, the disk re-arm check) runs under `catch_unwind`; a panic is the Collect
//! tab's last error and the thread goes on. A thread found gone anyway is reported and replaced by
//! the next message. [`Collector::stop_for_exit`] stops it between two messages (a prune in hand
//! between two frames, through [`stop_requested`]) and joins it by a deadline; the collector is
//! process-wide, so a later message starts a fresh thread. Until then the status describes no folder
//! ([`Ended`]): the pages read it themselves.

pub mod blockdiff;
pub mod config;
pub mod dhash;
pub mod hash;
pub mod health;
pub mod labels;
pub mod layout;
pub mod metrics;
pub mod record;
pub mod reindex;
pub mod store;

pub use config::{BucketConfig, Buckets, CollectConfig, CollectSettings};
pub use layout::{Summary, camera_dir};
pub use record::{Bucket, Record, decide};

use crate::model::Detection;
use crate::model::filters::SuppressReason;
use crate::retention::DatasetUsage;
use crate::sync::LockExt;
use crossbeam_channel::{Receiver, RecvTimeoutError, Sender, TrySendError};
use metrics::{Dropped, METRICS};
use record::{BoxPx, Det};
use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};
use tracing::warn;

/// Frames waiting for the collector thread at most (each holds its encoded image).
pub const QUEUE: usize = 16;
/// The collector applies the caps at least this often while it runs.
pub const PRUNE_INTERVAL: Duration = crate::retention::SWEEP_INTERVAL;
/// Most below-threshold detections recorded per frame (highest first).
pub const MAX_BELOW: usize = 20;
/// How long [`Collector::brief_of`] keeps the summary of a folder that is not the collector's.
const BRIEF_TTL: Duration = Duration::from_secs(10);
/// The collector looks for frames of another process at most this often ([`Collector::ask_look`]).
const LOOK_INTERVAL: Duration = Duration::from_secs(30);
/// ... and waits this many times as long as the last look took, the scan it led to included: no frame
/// is saved meanwhile, so on a slow share with many day folders looks take at most a twentieth of the
/// thread's time.
const LOOK_REST: u32 = 20;

/// UTC RFC 3339 with milliseconds (`2026-10-22T12:34:56.789Z`).
pub fn utc_rfc3339(t: SystemTime) -> String {
    chrono::DateTime::<chrono::Utc>::from(t)
        .format("%Y-%m-%dT%H:%M:%S%.3fZ")
        .to_string()
}

fn round1(x: f32) -> f32 {
    (x * 10.0).round() / 10.0
}

/// A detection's box clamped to the `w` x `h` frame, 0.1 px.
fn clamp_box(d: &Detection, w: u32, h: u32) -> BoxPx {
    let (w, h) = (w as f32, h as f32);
    [
        round1(d.x1.clamp(0.0, w)),
        round1(d.y1.clamp(0.0, h)),
        round1(d.x2.clamp(0.0, w)),
        round1(d.y2.clamp(0.0, h)),
    ]
}

fn det_of(d: &Detection, classes: &[String], w: u32, h: u32) -> Det {
    Det {
        label: crate::model::filters::label_of(classes, d.class_id).into_owned(),
        score: (d.score * 10_000.0).round() / 10_000.0,
        bbox: clamp_box(d, w, h),
    }
}

/// A prediction of the reply as a [`Det`].
pub fn det_of_prediction(p: &crate::api::Prediction) -> Det {
    Det {
        label: p.label.clone(),
        score: p.confidence,
        bbox: crate::verify::pred_box(p),
    }
}

/// What the worker knows of a request when it starts the draft.
#[derive(Debug, Clone)]
pub struct DraftInput<'a> {
    pub model: &'a str,
    pub device: &'a str,
    pub request_id: &'a str,
    pub routed_from: Option<&'a str>,
    pub image_name: &'a str,
    pub stats: crate::image_stats::ImageStats,
    pub width: u32,
    pub height: u32,
    pub threshold: f32,
    pub near_margin: Option<f32>,
    /// The address the upload came from (None: unknown, e.g. a test). Recorded in the sidecar
    /// (`peer`) and part of the collector's per-camera rate limits and dedup
    /// ([`store::limit_key`]); never of the camera's folder or `camera_key`.
    pub peer: Option<std::net::IpAddr>,
}

/// A record in the making (the worker fills it; the collector completes it).
#[derive(Debug, Clone)]
pub struct Draft {
    pub at: SystemTime,
    pub record: Record,
}

impl Draft {
    pub fn new(i: &DraftInput<'_>) -> Self {
        let at = SystemTime::now();
        let camera_key = crate::static_memory::camera_key(i.model, i.image_name, i.width, i.height);
        let record = Record {
            request_id: i.request_id.to_string(),
            timestamp: utc_rfc3339(at),
            model: i.model.to_string(),
            device: i.device.to_string(),
            routed_from: i.routed_from.map(str::to_string),
            image_name: crate::text::cap_name(i.image_name).to_string(),
            camera: camera_dir(&camera_key, i.width, i.height),
            camera_key,
            scene: i.stats.scene().as_str().to_string(),
            stats: i.stats.into(),
            width: i.width,
            height: i.height,
            threshold: i.threshold,
            near_margin: i.near_margin,
            peer: i.peer.map(|p| p.to_canonical().to_string()),
            ..record::empty_record()
        };
        Self { at, record }
    }

    /// The model's detections (at or above the threshold, before any rule), those just below
    /// it, and what the rules removed (labels resolved with `classes`).
    pub fn set_detections(
        &mut self,
        raw: &[Detection],
        below: &[Detection],
        removed: &[(Detection, SuppressReason)],
        classes: &[String],
    ) {
        let (w, h) = (self.record.width, self.record.height);
        self.record.raw = raw.iter().map(|d| det_of(d, classes, w, h)).collect();
        let mut below: Vec<Det> = below.iter().map(|d| det_of(d, classes, w, h)).collect();
        below.sort_by(|a, b| b.score.total_cmp(&a.score));
        below.truncate(MAX_BELOW);
        self.record.below_threshold = below;
        self.record.suppressed = removed
            .iter()
            .map(|(d, r)| {
                let x = det_of(d, classes, w, h);
                record::Suppressed {
                    label: x.label,
                    score: x.score,
                    bbox: x.bbox,
                    reason: r.as_str().to_string(),
                }
            })
            .collect();
    }

    /// Add the verifier's outcomes; its rejected candidates join `suppressed` with reason
    /// `verify`.
    pub fn set_verify(&mut self, v: record::VerifyInfo) {
        for c in v
            .candidates
            .iter()
            .filter(|c| c.is(crate::verify::Outcome::Rejected))
        {
            self.record.suppressed.push(record::Suppressed {
                label: c.label.clone(),
                score: c.score,
                bbox: c.bbox,
                reason: SuppressReason::Verify.as_str().to_string(),
            });
        }
        self.record.verify = Some(v);
    }

    /// The reply's predictions.
    pub fn set_predictions(&mut self, preds: &[crate::api::Prediction]) {
        self.record.predictions = preds.iter().map(det_of_prediction).collect();
    }
}

/// A finished draft with the image and the settings it was taken under.
#[derive(Debug)]
pub struct Frame {
    pub settings: Arc<CollectSettings>,
    /// The encoded image as the request carried it.
    pub image: bytes::Bytes,
    pub record: Draft,
}

/// What the Collect tab reads of the collector.
#[derive(Debug, Clone, Default)]
pub struct Status {
    /// Folder the summary describes (None: nothing collected or scanned yet).
    pub dir: Option<PathBuf>,
    pub summary: Summary,
    /// Why collection stopped on its own (low disk, full disk).
    pub disabled: Option<String>,
    /// The settings it stopped under: with others, the next frame starts it again
    /// ([`Self::seen_with`]).
    stopped_under: Option<CollectSettings>,
    /// Why nothing can be collected into the folder now, asked when the status was read
    /// ([`CollectSettings::folder_problem`]); the figures are then empty, and unknown, not zero.
    pub folder_problem: Option<String>,
    /// How the folder divides up; the collector's when it describes the folder, up to 10 minutes
    /// behind a review. Zero from [`Collector::brief_of`].
    pub usage: DatasetUsage,
    /// When this process last saved a frame (UTC, RFC 3339).
    pub last_saved_at: Option<String>,
    pub last_error: Option<health::LastError>,
    /// Told in the place of [`Self::last_error`] while there is none: the last clean-up of [`Self::dir`]
    /// ended at a lock another process holds. No error of saving frames.
    pub busy: Option<health::LastError>,
}

impl Status {
    /// The status for a page that shows `settings`: a stop made under other settings is over, though the
    /// collector hears of the change only with the next frame ([`store::Store::handle`]).
    fn seen_with(mut self, settings: &CollectSettings) -> Self {
        if self.stopped_under.as_ref().is_some_and(|s| s != settings) {
            self.disabled = None;
        }
        self
    }
}

enum Msg {
    Frame(Box<Frame>),
    Prune(Arc<CollectSettings>),
    Resume,
    /// Something is in [`Asks`].
    Wake,
}

/// What the thread is asked beside the channel, so that a full queue does not lose it: the asker
/// writes it here, then sends [`Msg::Wake`], and the thread looks here after every message. When
/// the queue is full, there are messages left to get through after the asker wrote.
#[derive(Debug, Default)]
struct Asks {
    /// Folders to read again: another writer of this process added frames (an import).
    rescan: BTreeSet<PathBuf>,
    /// Look whether another process added frames. Stays set until the look is over.
    look: bool,
    /// No look before this.
    next_look: Option<Instant>,
}

/// The pause after a look (or a scan) that took `took`.
fn look_pause(took: Duration) -> Duration {
    LOOK_INTERVAL.max(took.saturating_mul(LOOK_REST))
}

/// Dropped when the collector thread ends, by a stop or a panic: nobody keeps its figures current or
/// ends what it told of any more, and no thread may start again to do so (collection off, no caps). So
/// it describes no folder: the pages read that themselves.
struct Ended(Arc<Mutex<Status>>);

impl Drop for Ended {
    fn drop(&mut self) {
        let mut s = self.0.lock_recover();
        s.dir = None;
        s.busy = None;
    }
}

/// The collector thread of this process, while it runs.
#[derive(Debug)]
struct Running {
    tx: Sender<Msg>,
    asks: Arc<Mutex<Asks>>,
    /// Set by [`Collector::stop_for_exit`]; the thread's prunes see it too ([`stop_requested`]).
    stop: Arc<AtomicBool>,
    /// None only in tests that stand in for the thread.
    join: Option<std::thread::JoinHandle<()>>,
}

/// Whether the collector thread runs.
#[derive(Debug)]
enum Thread {
    /// Not started yet, or stopped: the next message starts one.
    Idle,
    Running(Running),
    /// It could not be started: frames are dropped with an error until a restart (no retry per
    /// frame, which would warn per frame).
    Failed,
}

/// The process's collector: a lazily started thread and what it publishes.
#[derive(Debug)]
pub struct Collector {
    thread: Mutex<Thread>,
    status: Arc<Mutex<Status>>,
    /// [`Self::brief_of`]'s summaries of folders that are not the collector's, with their age.
    briefs: Mutex<HashMap<PathBuf, (Instant, Summary)>>,
}

impl std::fmt::Debug for Msg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Msg::Frame(_) => "Frame",
            Msg::Prune(_) => "Prune",
            Msg::Resume => "Resume",
            Msg::Wake => "Wake",
        })
    }
}

static GLOBAL: OnceLock<Collector> = OnceLock::new();

/// The process's collector.
pub fn global() -> &'static Collector {
    GLOBAL.get_or_init(Collector::new)
}

/// Hand `frame` to the collector (never blocks; a full queue drops it with a count).
pub fn submit(frame: Frame) {
    METRICS.record_offered();
    global().submit(frame);
}

thread_local! {
    /// The stop flag of the collector thread this code runs on (None on every other thread).
    static STOP: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Whether the collector thread this is called on was asked to stop
/// ([`Collector::stop_for_exit`]); false on any other thread. [`crate::retention::prune_dataset`]
/// asks it between two frames.
pub fn stop_requested() -> bool {
    STOP.with(|s| {
        s.borrow()
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    })
}

/// Give this thread the stop flag [`stop_requested`] reads (the collector thread at its start;
/// tests). None removes it.
pub(crate) fn bind_stop(flag: Option<Arc<AtomicBool>>) {
    STOP.with(|s| *s.borrow_mut() = flag);
}

impl Collector {
    fn new() -> Self {
        Self {
            thread: Mutex::new(Thread::Idle),
            status: Arc::new(Mutex::new(Status::default())),
            briefs: Mutex::new(HashMap::new()),
        }
    }

    /// The process is stopping (audit 2026-11 phase 1): the thread finishes the message in hand
    /// (a frame's save, or a prune up to the frame it is deleting: [`stop_requested`]), drops what
    /// is still queued, and is joined by `deadline`; past it, it is left to finish and a warning
    /// says so. Idempotent.
    ///
    /// The collector is process-wide, so this is a pause, not an end: a frame (or prune, resume)
    /// that arrives afterwards starts a fresh thread, which is how an in-process restart (Windows
    /// service control 131) gets its collector back. A fresh thread prunes only when asked by the
    /// retention sweeper or after [`PRUNE_INTERVAL`], and its disk guard starts armed.
    pub fn stop_for_exit(&self, deadline: Instant) {
        let running = {
            let mut t = self.thread.lock_recover();
            match std::mem::replace(&mut *t, Thread::Idle) {
                Thread::Running(r) => r,
                other => {
                    *t = other;
                    return;
                }
            }
        };
        let Running { tx, stop, join, .. } = running;
        stop.store(true, Ordering::SeqCst);
        // Its sender: an idle thread wakes once the clone a submit may hold for a moment is gone.
        drop(tx);
        let Some(join) = join else { return };
        if crate::retention::join_within(join, deadline, "dataset collector").is_err() {
            warn!(
                "the dataset collector did not stop in time (a slow disk or a long write); it is \
                 left to finish the frame in hand, and the files it writes are atomic"
            );
        }
    }

    /// The running thread's sender, starting the thread when there is none.
    fn sender(&self) -> Option<Sender<Msg>> {
        let mut t = self.thread.lock_recover();
        if matches!(*t, Thread::Idle) {
            *t = match self.spawn() {
                Some(r) => Thread::Running(r),
                None => Thread::Failed,
            };
        }
        match &*t {
            Thread::Running(r) => Some(r.tx.clone()),
            Thread::Idle | Thread::Failed => None,
        }
    }

    /// The running thread's sender, when it runs.
    fn running(&self) -> Option<Sender<Msg>> {
        match &*self.thread.lock_recover() {
            Thread::Running(r) => Some(r.tx.clone()),
            Thread::Idle | Thread::Failed => None,
        }
    }

    fn spawn(&self) -> Option<Running> {
        let (tx, rx) = crossbeam_channel::bounded::<Msg>(QUEUE);
        let (status, ended) = (self.status.clone(), self.status.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let asks = Arc::new(Mutex::new(Asks::default()));
        let asked = asks.clone();
        match std::thread::Builder::new()
            .name("dataset-collector".into())
            .spawn(move || {
                crate::backend::priority::lower_this_thread(
                    crate::backend::priority::ThreadRole::Background,
                );
                let _ended = Ended(ended);
                run(&rx, status, flag, &asked);
            }) {
            Ok(join) => Some(Running {
                tx,
                asks,
                stop,
                join: Some(join),
            }),
            Err(e) => {
                warn!("could not start the dataset collector thread ({e}); frames are not saved");
                None
            }
        }
    }

    /// Record `message` as the collector's last error, for the Collect tab.
    fn note_dead(&self, message: &str) {
        let mut s = self.status.lock_recover();
        s.last_error = Some(health::LastError {
            message: message.to_string(),
            at: utc_rfc3339(SystemTime::now()),
        });
    }

    /// The thread behind `tx` is gone (it should never end on its own: every step is guarded):
    /// forget it, so the next message starts a new one, and say so on the Collect tab.
    fn lost(&self, tx: &Sender<Msg>) {
        let mut t = self.thread.lock_recover();
        if let Thread::Running(r) = &*t
            && r.tx.same_channel(tx)
        {
            *t = Thread::Idle;
        }
        drop(t);
        warn!(
            "the dataset collector thread ended unexpectedly; a new one starts with the next frame"
        );
        self.note_dead(
            "the collector thread stopped unexpectedly, so a frame was dropped; a new one starts \
             with the next frame (please report this with the log)",
        );
    }

    pub fn submit(&self, frame: Frame) {
        let Some(tx) = self.sender() else {
            METRICS.record_drop(Dropped::Error);
            self.note_dead(
                "the collector thread could not start, so no frame is saved; restart the service",
            );
            return;
        };
        match tx.try_send(Msg::Frame(Box::new(frame))) {
            Ok(()) => {}
            Err(TrySendError::Full(_)) => METRICS.record_drop(Dropped::QueueFull),
            Err(TrySendError::Disconnected(_)) => {
                METRICS.record_drop(Dropped::Error);
                self.lost(&tx);
            }
        }
    }

    /// Apply the caps to `settings.dir` on the collector thread (the retention sweeper's tick; the
    /// thread walks the folder only when a cap may have work, [`store::Store::prune_if_due`]).
    /// Sent when the folder exists and something could ever be deleted in it
    /// ([`store::never_prunes`]), or when the folder is not available: with collection on the
    /// thread then says so before a frame asks. With collection off, only a running thread hears that
    /// the folder is not available (it forgets the figures) or that nothing is deleted any more (it
    /// forgets a clean-up that waits, and its own timer the caps it had); none is started for that.
    pub fn request_prune(&self, settings: CollectSettings) {
        let gone = settings.folder_problem().is_some();
        let tx = if store::never_prunes(&settings) || (gone && !settings.enabled) {
            self.running()
        } else if gone || settings.dir.is_dir() {
            self.sender()
        } else {
            None
        };
        if let Some(tx) = tx
            && let Err(TrySendError::Disconnected(_)) = tx.try_send(Msg::Prune(Arc::new(settings)))
        {
            self.lost(&tx);
        }
    }

    /// Rebuild the summary of `dir` after frames were written there by an import (only when
    /// the collector thread runs in this process; otherwise the page scans the folder itself). Done
    /// after the message in hand, also when the queue is full.
    pub fn rescan_if_running(&self, dir: &std::path::Path) {
        if let Thread::Running(r) = &*self.thread.lock_recover() {
            r.asks.lock_recover().rescan.insert(dir.to_path_buf());
            // A full queue wakes it as well ([`Asks`]).
            let _ = r.tx.try_send(Msg::Wake);
        }
    }

    /// Have the collector thread, when it runs, look whether another process added frames to its
    /// folder. A page calls it with each reading of the figures: it costs a flag, and nothing while a
    /// look is asked for already or the last one is too recent ([`look_pause`]).
    fn ask_look(&self) {
        if let Thread::Running(r) = &*self.thread.lock_recover() {
            {
                let mut asks = r.asks.lock_recover();
                if asks.look || asks.next_look.is_some_and(|t| Instant::now() < t) {
                    return;
                }
                asks.look = true;
            }
            let _ = r.tx.try_send(Msg::Wake);
        }
    }

    /// Messages waiting for the collector thread.
    pub fn pending(&self) -> usize {
        match &*self.thread.lock_recover() {
            Thread::Running(r) => r.tx.len(),
            Thread::Idle | Thread::Failed => 0,
        }
    }

    /// Re-arm after a disk stop. False when the request could not be queued (the collector is
    /// busy, or its thread is gone): the stop stands and still shows.
    pub fn resume(&self) -> bool {
        let sent = self
            .sender()
            .is_some_and(|tx| tx.try_send(Msg::Resume).is_ok());
        if sent {
            let mut s = self.status.lock_recover();
            s.disabled = None;
        }
        sent
    }

    /// [`Self::status_of`] the dataset folder of `settings`, a stop under other settings left out; of a
    /// folder that is not available, why and no figures.
    pub fn status_for(&self, settings: &CollectSettings) -> Status {
        self.unavailable(settings)
            .unwrap_or_else(|| self.status_of(&settings.dir).seen_with(settings))
    }

    /// [`Self::brief_of`] the dataset folder of `settings`, as [`Self::status_for`].
    pub fn brief_for(&self, settings: &CollectSettings) -> Status {
        self.unavailable(settings)
            .unwrap_or_else(|| self.brief_of(&settings.dir).seen_with(settings))
    }

    /// The status of a dataset folder that is not available: never the figures of before.
    fn unavailable(&self, settings: &CollectSettings) -> Option<Status> {
        let problem = settings.folder_problem()?;
        let s = self.status.lock_recover();
        Some(Status {
            folder_problem: Some(problem),
            last_saved_at: s.last_saved_at.clone(),
            last_error: s.last_error.clone(),
            ..Status::default()
        })
    }

    /// Everything the collector knows of `dir`: its summary and usage (the collector's when it
    /// describes `dir`, else read from disk now, every label file included; call off the async
    /// runtime), the disk stop reason, the last frame and the last error.
    pub fn status_of(&self, dir: &std::path::Path) -> Status {
        self.status_with(dir, &|| {
            (Summary::scan(dir), crate::retention::dataset_usage(dir))
        })
    }

    /// [`Self::status_of`] without the walk over the label files and, for a folder that is not the
    /// collector's, with a summary up to [`BRIEF_TTL`] old: Home and the Train strip ask often.
    pub fn brief_of(&self, dir: &std::path::Path) -> Status {
        self.status_with(dir, &|| {
            (self.brief_summary(dir, BRIEF_TTL), DatasetUsage::default())
        })
    }

    /// The summary of `dir` kept for `ttl`, else a new one. No lock is held during the scan: two
    /// callers at once may both scan, and neither waits for the other's slow disk.
    fn brief_summary(&self, dir: &std::path::Path, ttl: Duration) -> Summary {
        if let Some((at, s)) = self.briefs.lock_recover().get(dir)
            && at.elapsed() < ttl
        {
            return s.clone();
        }
        let s = Summary::scan(dir);
        let mut kept = self.briefs.lock_recover();
        kept.retain(|_, (at, _)| at.elapsed() < ttl);
        kept.insert(dir.to_path_buf(), (Instant::now(), s.clone()));
        s
    }

    /// The collector's status when it describes `dir`, as it is now (frames another process wrote
    /// are in the next one, [`Self::ask_look`]), else with the figures `read` finds, though the
    /// collector may take the folder over meanwhile.
    fn status_with(
        &self,
        dir: &std::path::Path,
        read: &dyn Fn() -> (Summary, DatasetUsage),
    ) -> Status {
        let s = self.status.lock_recover().clone();
        if s.dir.as_deref() == Some(dir) {
            self.ask_look();
            return s;
        }
        let (summary, usage) = read();
        Status {
            dir: Some(dir.to_path_buf()),
            summary,
            usage,
            last_saved_at: None,
            busy: None,
            ..s
        }
    }
}

/// Tests: hold the collector thread before it takes the next message (a slow disk).
#[cfg(test)]
pub(crate) static PAUSE: AtomicBool = AtomicBool::new(false);

/// Tests: called on the collector thread before it prunes this folder (a panic, a wait).
#[cfg(test)]
type PruneHook = (PathBuf, fn(&std::path::Path));
#[cfg(test)]
/// Hooks keyed by the pruned folder: tests running at once each add and remove only their own
/// entry ([`HookGuard`]), so one test's cleanup never takes away another's hook.
static PRUNE_HOOK: Mutex<Vec<PruneHook>> = Mutex::new(Vec::new());

/// A [`PRUNE_HOOK`] entry, removed (that entry only) when dropped, a failed test included.
#[cfg(test)]
struct HookGuard(PathBuf);

#[cfg(test)]
impl HookGuard {
    fn set(dir: &std::path::Path, hook: fn(&std::path::Path)) -> Self {
        PRUNE_HOOK.lock_recover().push((dir.to_path_buf(), hook));
        Self(dir.to_path_buf())
    }
}

#[cfg(test)]
impl Drop for HookGuard {
    fn drop(&mut self) {
        PRUNE_HOOK.lock_recover().retain(|(dir, _)| *dir != self.0);
    }
}

/// Run `f` on the store; a panic in it is caught, noted as the collector's last error (`what`
/// names the step) and the thread goes on. False when it panicked.
fn guarded(st: &mut store::Store, what: &str, f: impl FnOnce(&mut store::Store)) -> bool {
    let ok = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(st))).is_ok();
    if !ok {
        st.note_error(&format!(
            "{what} panicked, so it was skipped; the collector goes on. Please report this with \
             the log"
        ));
    }
    ok
}

/// One message on the collector thread.
fn dispatch(
    st: &mut store::Store,
    msg: Msg,
    last: &mut Option<Arc<CollectSettings>>,
    last_prune: &mut Instant,
) {
    match msg {
        Msg::Frame(f) => {
            let settings = f.settings.clone();
            let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| st.handle(*f)));
            if out.is_err() {
                METRICS.record_drop(Dropped::Error);
                st.note_error(
                    "saving a frame panicked, so it was dropped; please report this with the log",
                );
            }
            *last = Some(settings);
        }
        Msg::Prune(s) => {
            // The timer's fallback prune uses the latest limits the sweeper sent, and nothing
            // once collection is off (frames no longer flow, so there is nothing to keep up).
            *last = s.enabled.then(|| s.clone());
            guarded(st, "applying the dataset's size and age caps", |st| {
                #[cfg(test)]
                {
                    // Not under the lock: the hook may panic.
                    let hook = PRUNE_HOOK
                        .lock_recover()
                        .iter()
                        .find(|(dir, _)| *dir == s.dir)
                        .cloned();
                    if let Some((dir, hook)) = hook {
                        hook(&dir);
                    }
                }
                st.prune_if_due(&s);
            });
            *last_prune = Instant::now();
        }
        Msg::Resume => {
            guarded(st, "resuming collection", store::Store::resume);
        }
        // [`answer`] does it, after every message.
        Msg::Wake => {}
    }
}

/// What was asked beside the channel ([`Asks`]), the lock never held while the folder is read.
fn answer(st: &mut store::Store, asks: &Mutex<Asks>) {
    let (rescan, look) = {
        let mut a = asks.lock_recover();
        (std::mem::take(&mut a.rescan), a.look)
    };
    if stop_requested() || (rescan.is_empty() && !look) {
        return;
    }
    let started = Instant::now();
    for dir in &rescan {
        guarded(st, "reading the dataset folder again", |st| st.rescan(dir));
    }
    if look {
        guarded(
            st,
            "looking for frames another process added",
            store::Store::look_for_others,
        );
    }
    let mut a = asks.lock_recover();
    if look {
        a.look = false;
    }
    a.next_look = Instant::now().checked_add(look_pause(started.elapsed()));
}

fn run(rx: &Receiver<Msg>, status: Arc<Mutex<Status>>, stop: Arc<AtomicBool>, asks: &Mutex<Asks>) {
    bind_stop(Some(stop.clone()));
    let mut st = store::Store::new(status);
    let mut last: Option<Arc<CollectSettings>> = None;
    let mut last_prune = Instant::now();
    loop {
        guarded(
            &mut st,
            "checking the free disk space",
            store::Store::poll_rearm,
        );
        guarded(
            &mut st,
            "looking for the dataset folder",
            store::Store::poll_folder,
        );
        #[cfg(test)]
        while PAUSE.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(2));
        }
        let wait = next_wake(
            st.is_disabled(),
            last.as_ref()
                .map(|_| PRUNE_INTERVAL.saturating_sub(last_prune.elapsed())),
        );
        let msg = match wait {
            Some(wait) => match rx.recv_timeout(wait) {
                Ok(m) => Some(m),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => return,
            },
            None => match rx.recv() {
                Ok(m) => Some(m),
                Err(_) => return,
            },
        };
        if stop.load(Ordering::SeqCst) {
            // What is still queued is dropped: the process is stopping.
            if let Some(m) = msg {
                tracing::debug!(
                    "dataset collector stopping: {} message(s) dropped",
                    1 + rx.len()
                );
                drop(m);
            }
            return;
        }
        if let Some(m) = msg {
            dispatch(&mut st, m, &mut last, &mut last_prune);
            answer(&mut st, asks);
        }
        if last_prune.elapsed() >= PRUNE_INTERVAL
            && let Some(s) = last.clone()
        {
            guarded(&mut st, "applying the dataset's size and age caps", |st| {
                st.prune_if_due(&s);
            });
            last_prune = Instant::now();
        }
    }
}

/// How long the collector thread may wait for the next message before it has work of its own:
/// the check for free space or for the missing folder while collection is stopped (`disabled`, every
/// [`store::FREE_CHECK_INTERVAL`]), the prune timer's time left (`prune_in`, while collection is
/// on), the sooner of the two; None = nothing to do until a message comes (it blocks).
fn next_wake(disabled: bool, prune_in: Option<Duration>) -> Option<Duration> {
    let rearm = disabled.then_some(store::FREE_CHECK_INTERVAL);
    match (rearm, prune_in) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
