//! `save_image_path` off the detection path: after a request is answered, its frame and
//! predictions go to one writer thread (`image-save`) that draws the boxes, encodes the
//! annotated JPEG and writes it ([`crate::image::save_annotated`], through a temporary file and a
//! rename, so a stop or crash mid-write never leaves a truncated JPEG); the reply never waits for
//! it, so `analysisRoundTripMs` holds no encode. The collector's pattern: a bounded queue fed by
//! `try_send`; a full queue drops the save, counted, with a warning at most once per
//! [`crate::metrics::LOG_THROTTLE_INTERVAL`]. A failed write (a folder the service cannot write,
//! a full disk, a share that is gone) is warned at most once per that interval too, by the
//! thread's own throttle, with the error of the save that gets through and the count held back:
//! such a write fails at once, so the queue never fills and every frame would log.
//!
//! A panic while one image is saved costs that image only: it is caught, and the thread goes on at
//! once with the next one and a new [`Budget`]. The panic hook logs a line for each
//! ([`crate::panic`]); only the thread's own warning is throttled. Should the thread end all the
//! same, the next image starts another one, at most once per [`SPAWN_BACKOFF`]
//! ([`Global::submit`]); the images in between are not saved ([`Submitted::Stopped`]).
//!
//! The worker and its verify lane both hand an answered request on through [`After`] (the
//! collector's record first, then the save, both after the reply), and build the save with
//! [`SaveJob::for_answer`].
//!
//! [`QUEUE`] bounds the memory: each queued save holds its decoded frame (12.3 MB for 2688x1520).
//! The thread keeps the normal priority: a lowered one could starve under CPU inference and
//! drop every save.
//!
//! Disk (S1): before each save the thread checks the free space of the folder's drive and
//! refuses the save below [`FREE_FLOOR_BYTES`] (the collector's stop point), warned through its
//! own throttle; and it keeps a running count of the bytes of its own files in the folder
//! ([`Budget`], measured once per folder with [`crate::retention::saved_images`], then added to
//! per save). Once the count passes `save_image_max_mb` by [`slack`], the thread prunes the
//! folder itself ([`crate::retention::prune_saved_images`], at most every
//! [`PRUNE_MIN_INTERVAL`]), so the folder cannot fill the disk between the sweeper's 10-minute
//! passes.
//!
//! Stop: [`flush`] (called by `ModelRegistry::shutdown` once its workers are gone, so their last
//! saves are queued) closes the queue and waits, until a deadline, for the thread to write what
//! is queued and end; what is still queued then is logged as lost, never silently. The next save
//! after a flush starts a new thread (the Windows service restarts in process).

use super::SPAWN_BACKOFF;
use crate::api::Prediction;
#[cfg(test)]
use crate::image::RgbImage;
use crate::metrics::LogThrottle;
use crate::sync::LockExt;
use crossbeam_channel::{Receiver, Sender};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tracing::{debug, error, warn};

/// Saves waiting for the writer. Four 2688x1520 frames are about 50 MB; a camera system that
/// triggers faster than one thread encodes loses saves instead of growing memory.
pub(super) const QUEUE: usize = 4;

/// Free space a save must leave on the drive of `save_image_path`: the collector's stop point
/// ([`crate::retention::MIN_FREE_MB`]). A save that finds less is refused (the detection was
/// already answered).
pub(super) const FREE_FLOOR_BYTES: u64 = crate::retention::MIN_FREE_MB * 1024 * 1024;
/// A prune of the image-save thread's own ([`Budget`]) runs at most this often.
pub(super) const PRUNE_MIN_INTERVAL: Duration = Duration::from_secs(30);

/// How far past the cap `cap_bytes` the running count may go before the thread prunes: a tenth
/// of the cap, at least 8 MB. A prune trims to exactly the cap, so without a margin every next
/// save would start another one.
pub(super) fn slack(cap_bytes: u64) -> u64 {
    (cap_bytes / 10).max(8 * 1024 * 1024)
}

/// Free bytes on the drive holding a path, None when unknown (tests fake a full disk).
pub(super) type FreeProbe = Box<dyn Fn(&std::path::Path) -> Option<u64> + Send>;

/// What the image-save thread keeps between saves (see the module docs): the free-space floor's
/// probe and log throttle, and the running count of its own files' bytes in the folder.
pub(super) struct Budget {
    /// The folder `bytes` counts.
    dir: Option<PathBuf>,
    /// Bytes of the writer's own files in `dir`; None until measured.
    bytes: Option<u64>,
    last_prune: Option<Instant>,
    /// Free bytes on the drive holding a path (tests fake a full disk).
    free: FreeProbe,
    /// Throttle of the "not saved: disk full" warning (not the write failures' one).
    floor_log: LogThrottle,
}

impl std::fmt::Debug for Budget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Budget")
            .field("dir", &self.dir)
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

impl Default for Budget {
    fn default() -> Self {
        Self::with_free(Box::new(crate::retention::free_bytes))
    }
}

impl Budget {
    /// A budget asking `free` for a drive's free bytes.
    pub(super) fn with_free(free: FreeProbe) -> Self {
        Self {
            dir: None,
            bytes: None,
            last_prune: None,
            free,
            floor_log: LogThrottle::default(),
        }
    }

    /// Before a save into `dir`: `Err(free bytes)` when its drive has less than
    /// [`FREE_FLOOR_BYTES`]. A drive whose free space is unknown is let through.
    fn admit(&self, dir: &std::path::Path) -> Result<(), u64> {
        match (self.free)(dir) {
            Some(free) if free < FREE_FLOOR_BYTES => Err(free),
            _ => Ok(()),
        }
    }

    /// After a save of `written` bytes into `dir`: count them (the first save into a folder
    /// measures what is there), then prune when the count passes the cap by [`slack`], never in a
    /// folder that is, holds or lies inside a protected folder of `data_root`
    /// ([`crate::retention::refused_folder`], the sweeper's rule; warned once).
    fn wrote(
        &mut self,
        dir: &std::path::Path,
        data_root: &std::path::Path,
        written: u64,
        max_mb: u64,
        max_age_days: u32,
    ) {
        let counted = match self.bytes {
            Some(b) if self.dir.as_deref() == Some(dir) => b.saturating_add(written),
            _ => {
                self.dir = Some(dir.to_path_buf());
                self.last_prune = None;
                crate::retention::saved_images(dir)
                    .map(|(entries, _)| entries.iter().map(|e| e.2).fold(0, u64::saturating_add))
                    .unwrap_or(written)
            }
        };
        self.bytes = Some(counted);
        if max_mb == 0 {
            return;
        }
        let cap = max_mb.saturating_mul(1024 * 1024);
        let now = Instant::now();
        if counted <= cap.saturating_add(slack(cap))
            || self
                .last_prune
                .is_some_and(|t| now.saturating_duration_since(t) < PRUNE_MIN_INTERVAL)
        {
            return;
        }
        self.last_prune = Some(now);
        if crate::retention::refused_folder("save_image_path", dir, data_root) {
            return;
        }
        match crate::retention::prune_saved_images(
            dir,
            max_age_days,
            max_mb,
            &tokio_util::sync::CancellationToken::new(),
        ) {
            Ok(r) => self.bytes = Some(r.remaining_bytes),
            Err(e) => warn!("saved-image retention after a save: {e:#}"),
        }
    }
}

/// One answered request's save.
#[derive(Debug)]
pub(super) struct SaveJob {
    pub(super) model: String,
    pub(super) dir: PathBuf,
    pub(super) image_name: String,
    /// The decoded frame as received (owned: it outlives the request; charged to the frame
    /// budget until written, so the save queue counts toward it, [`super::frames`]).
    pub(super) img: super::frames::Kept,
    pub(super) predictions: Vec<Prediction>,
    /// `save_ref_image`: also write the unannotated frame.
    pub(super) save_ref: bool,
    /// The upload's encoded bytes, written as the reference when they are a JPEG (None: the
    /// frame is encoded instead).
    pub(super) upload: Option<bytes::Bytes>,
    /// `save_image_max_mb` and `save_image_max_age_days` ([`Budget`]).
    pub(super) max_mb: u64,
    pub(super) max_age_days: u32,
    /// The data root, whose protected folders the thread never prunes
    /// ([`crate::config::protected_conflict`]).
    pub(super) data_root: PathBuf,
}

impl SaveJob {
    /// The save of an answer with `predictions` when the model saves images
    /// (`save_image_path`) and the frame was kept; None otherwise.
    pub(super) fn for_answer(
        model: &str,
        live: &super::LiveSettings,
        image_name: &str,
        img: Option<super::frames::Kept>,
        predictions: &[Prediction],
        upload: Option<&bytes::Bytes>,
    ) -> Option<Self> {
        let (Some(dir), Some(img)) = (&live.save_image_path, img) else {
            return None;
        };
        Some(Self {
            model: model.to_string(),
            dir: dir.clone(),
            image_name: image_name.to_string(),
            img,
            predictions: predictions.to_vec(),
            save_ref: live.save_ref_image,
            upload: upload.cloned(),
            max_mb: live.save_image_max_mb,
            max_age_days: live.save_image_max_age_days,
            data_root: live.data_root.clone(),
        })
    }
}

/// What an answered request still hands on once its reply went out: the collector's record
/// (with the answer's predictions) and the annotated image. [`Self::run`] keeps the order
/// (collector first, then the saver), each a `try_send` that never waits.
#[derive(Debug)]
pub(super) struct After {
    pub(super) collect: Option<(super::collect::Job, Vec<Prediction>)>,
    pub(super) save: Option<SaveJob>,
}

impl After {
    /// Submit the collector record, then the save (to `saver`, else the process-wide one).
    pub(super) fn run(self, saver: Option<&Saver>) {
        if let Some((job, predictions)) = self.collect {
            job.submit(&predictions);
        }
        if let Some(job) = self.save {
            submit(saver, job);
        }
    }
}

/// What [`Saver::submit`] did with a save.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Submitted {
    Queued,
    /// The queue was full; `warned` when this drop logged the warning.
    Dropped {
        warned: bool,
    },
    /// No writer thread takes saves: it has ended, or could not start ([`Global::submit`] warns).
    Stopped,
}

/// The writer's queue.
#[derive(Debug)]
pub(crate) struct Saver {
    tx: Sender<SaveJob>,
    dropped: AtomicU64,
    /// Throttle of the "queue is full" warning.
    full_log: LogThrottle,
    /// Saves queued and not written yet (the writer counts down after each write).
    queued: Arc<AtomicUsize>,
}

impl Saver {
    /// A saver with a queue of `capacity` and the receiving end (no thread).
    pub(super) fn unstarted(capacity: usize) -> (Self, Receiver<SaveJob>) {
        let (tx, rx) = crossbeam_channel::bounded(capacity);
        let saver = Self {
            tx,
            dropped: AtomicU64::new(0),
            full_log: LogThrottle::default(),
            queued: Arc::default(),
        };
        (saver, rx)
    }

    /// Queue `job` (never blocks).
    pub(super) fn submit(&self, job: SaveJob) -> Submitted {
        let model = job.model.clone();
        // Counted before the send: the writer may write it (and count down) at once.
        self.queued.fetch_add(1, Ordering::AcqRel);
        match self.tx.try_send(job) {
            Ok(()) => Submitted::Queued,
            Err(e) => {
                self.queued.fetch_sub(1, Ordering::AcqRel);
                self.dropped.fetch_add(1, Ordering::Relaxed);
                if e.is_disconnected() {
                    return Submitted::Stopped;
                }
                let held_back = self.full_log.allow_now();
                if let Some(held_back) = held_back {
                    warn!(
                        model = %model,
                        queue = QUEUE,
                        similar_since_last_warning = held_back,
                        "annotated image not saved: the image-save queue is full (images arrive \
                         faster than they are encoded and written); the detection was answered; \
                         check the disk under save_image_path, or turn save_image_path off"
                    );
                }
                Submitted::Dropped {
                    warned: held_back.is_some(),
                }
            }
        }
    }

    /// Saves dropped so far.
    #[cfg(test)]
    pub(super) fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }
}

/// A [`Saver`] with its `image-save` thread.
#[derive(Debug)]
struct Writer {
    saver: Saver,
    thread: JoinHandle<()>,
}

/// How [`flush`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flushed {
    /// Every queued save was written and the thread ended (or none was running).
    Drained,
    /// The deadline passed first: this many saves were still queued or being written (lost
    /// when the process exits; the thread is left to finish on its own).
    Left(usize),
}

/// How often [`Writer::finish`] looks at the thread.
const FLUSH_POLL: Duration = Duration::from_millis(10);

impl Writer {
    /// A saver whose `image-save` thread writes every queued save. `new_budget` makes the thread's
    /// [`Budget`], at its start and after each panic, which may have left the old one half changed.
    fn start(new_budget: impl Fn() -> Budget + Send + 'static) -> std::io::Result<Self> {
        let (saver, rx) = Saver::unstarted(QUEUE);
        let queued = saver.queued.clone();
        let thread = std::thread::Builder::new()
            .name("image-save".into())
            .spawn(move || {
                let failures = LogThrottle::default();
                let panics = LogThrottle::default();
                let mut budget = new_budget();
                let clock = Instant::now();
                while let Ok(job) = rx.recv() {
                    let model = job.model.clone();
                    // Unwind safe: the job is gone after a panic, the budget is replaced, and the
                    // throttle holds only atomics.
                    let wrote = catch_unwind(AssertUnwindSafe(|| {
                        write_logged(job, &failures, &mut budget, clock)
                    }));
                    queued.fetch_sub(1, Ordering::AcqRel);
                    if let Err(payload) = wrote {
                        budget = new_budget();
                        if let Some(held_back) = panics.allow_now() {
                            warn!(
                                model = %model,
                                similar_since_last_warning = held_back,
                                "saving an annotated image panicked ({}); it may be missing; \
                                 the detection was answered; this is a bug, please report the log",
                                crate::panic::payload_message(payload.as_ref())
                            );
                        }
                    }
                }
            })?;
        Ok(Self { saver, thread })
    }

    /// Close the queue and wait, until `deadline`, for the thread to write what is queued.
    fn finish(self, deadline: Instant) -> Flushed {
        let Self { saver, thread } = self;
        let queued = saver.queued.clone();
        // The thread's `recv` ends once the queue is empty and this, the only sender, is gone.
        drop(saver);
        while !thread.is_finished() && Instant::now() < deadline {
            std::thread::sleep(FLUSH_POLL);
        }
        if !thread.is_finished() {
            let left = queued.load(Ordering::Acquire);
            warn!(
                left,
                "{left} annotated image(s) for save_image_path were not written before the stop \
                 deadline (the disk is slow or full); they are lost; check the disk under \
                 save_image_path"
            );
            return Flushed::Left(left);
        }
        if thread.join().is_err() {
            error!("the image-save thread panicked; queued save_image_path images were lost");
        } else {
            debug!("image-save thread stopped; every queued image was written");
        }
        Flushed::Drained
    }
}

/// The process-wide writer.
#[derive(Debug)]
struct Global {
    /// None: not started yet, flushed, or its thread could not start.
    writer: Option<Writer>,
    /// Paces the starts of its thread.
    starts: LogThrottle,
}

impl Global {
    const fn new() -> Self {
        Self {
            writer: None,
            starts: LogThrottle::new(SPAWN_BACKOFF),
        }
    }

    /// Queue `job`, on a new thread when none runs and the last start is [`SPAWN_BACKOFF`] ago.
    fn submit(&mut self, job: SaveJob, now: Instant) -> Submitted {
        if let Some(ended) = self.writer.take_if(|w| w.thread.is_finished()) {
            let lost = ended.saver.queued.load(Ordering::Acquire);
            warn!(
                lost,
                "the image-save thread has ended (the log says why); {lost} queued \
                 save_image_path image(s) are lost; starting it again, at most once per {} s",
                SPAWN_BACKOFF.as_secs()
            );
        }
        if self.writer.is_none()
            && let Some(skipped) = self.starts.allow_at(now)
        {
            match Writer::start(Budget::default) {
                Ok(w) => self.writer = Some(w),
                Err(e) => warn!(
                    similar_since_last_warning = skipped,
                    "could not start the image-save thread ({e}); save_image_path images are \
                     not written; trying again in {} s; the system is out of threads or memory",
                    SPAWN_BACKOFF.as_secs()
                ),
            }
        }
        match &self.writer {
            Some(w) => w.saver.submit(job),
            None => Submitted::Stopped,
        }
    }
}

static GLOBAL: Mutex<Global> = Mutex::new(Global::new());

/// Queue `job` on `to`, else on the process-wide saver (started on first use).
pub(super) fn submit(to: Option<&Saver>, job: SaveJob) -> Submitted {
    if let Some(s) = to {
        return s.submit(job);
    }
    GLOBAL.lock_recover().submit(job, Instant::now())
}

/// Stop the process-wide saver: write what is queued, until `deadline` (see the module doc).
/// Saves submitted meanwhile go to a new writer.
pub(crate) fn flush(deadline: Instant) -> Flushed {
    let taken = std::mem::replace(&mut *GLOBAL.lock_recover(), Global::new());
    match taken.writer {
        Some(w) => w.finish(deadline),
        None => Flushed::Drained,
    }
}

/// Draw, encode and write one save (a warning on every failure; the writer thread uses
/// [`write_logged`]). Tests write what they took off a queue with it.
#[cfg(test)]
pub(super) fn write(job: SaveJob) {
    write_logged(
        job,
        &LogThrottle::new(Duration::ZERO),
        &mut Budget::with_free(Box::new(|_| None)),
        Instant::now(),
    );
}

/// Draw, encode and write one save; a failure is warned when `failures` lets it through (on the
/// millisecond clock that started at `clock`), with the count of failures held back since the
/// last warning. `Some(held back)` when this save failed and warned. The file name: the
/// request's image name, or a random one for an unnamed upload (`image.jpg`, Blue Iris'
/// default). `budget` refuses the save on a drive under [`FREE_FLOOR_BYTES`] (warned through
/// its own throttle, `None` returned) and counts what is written ([`Budget`]).
pub(super) fn write_logged(
    job: SaveJob,
    failures: &LogThrottle,
    budget: &mut Budget,
    clock: Instant,
) -> Option<u64> {
    let SaveJob {
        model,
        dir,
        image_name,
        img,
        predictions,
        save_ref,
        upload,
        max_mb,
        max_age_days,
        data_root,
    } = job;
    let now = || u64::try_from(clock.elapsed().as_millis()).unwrap_or(u64::MAX);
    if let Err(free) = budget.admit(&dir) {
        if let Some(held_back) = budget.floor_log.allow(now()) {
            warn!(
                model = %model,
                similar_since_last_warning = held_back,
                "annotated image not saved: the drive of save_image_path {} has {} MB free, \
                 below the {} MB it must keep; the detection was answered; free space there, \
                 lower save_image_max_mb, or turn save_image_path off",
                dir.display(),
                free / (1024 * 1024),
                crate::retention::MIN_FREE_MB
            );
        }
        return None;
    }
    let file_name = if image_name.is_empty() || image_name == "image.jpg" {
        format!("{}.jpg", uuid::Uuid::new_v4())
    } else {
        image_name
    };
    match crate::image::save_annotated(
        &dir,
        &file_name,
        &img,
        &predictions,
        save_ref,
        upload.as_deref(),
    ) {
        Ok(written) => {
            budget.wrote(&dir, &data_root, written, max_mb, max_age_days);
            None
        }
        Err(e) => {
            let held_back = failures.allow(now())?;
            warn!(
                model = %model,
                similar_since_last_warning = held_back,
                "could not save annotated image: {e:#}; check that save_image_path exists, is \
                 writable by the service and has free space, or turn save_image_path off"
            );
            Some(held_back)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
