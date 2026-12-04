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

use crate::api::Prediction;
#[cfg(test)]
use crate::image::RgbImage;
use crate::metrics::LogThrottle;
use crate::sync::LockExt;
use crossbeam_channel::{Receiver, Sender, TrySendError};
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
    /// The queue was full (or the writer gone); `warned` when this drop logged the warning.
    Dropped {
        warned: bool,
    },
}

/// The writer's queue.
#[derive(Debug)]
pub(crate) struct Saver {
    tx: Sender<SaveJob>,
    dropped: AtomicU64,
    log: LogThrottle,
    clock: Instant,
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
            log: LogThrottle::default(),
            clock: Instant::now(),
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
            Err(TrySendError::Full(_) | TrySendError::Disconnected(_)) => {
                self.queued.fetch_sub(1, Ordering::AcqRel);
                self.dropped.fetch_add(1, Ordering::Relaxed);
                let now = u64::try_from(self.clock.elapsed().as_millis()).unwrap_or(u64::MAX);
                let held_back = self.log.allow(now);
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
    /// A saver whose `image-save` thread writes every queued save (None: no thread).
    fn start(capacity: usize) -> Option<Self> {
        let (saver, rx) = Saver::unstarted(capacity);
        let queued = saver.queued.clone();
        let spawned = std::thread::Builder::new()
            .name("image-save".into())
            .spawn(move || {
                let failures = LogThrottle::default();
                let mut budget = Budget::default();
                let clock = Instant::now();
                while let Ok(job) = rx.recv() {
                    write_logged(job, &failures, &mut budget, clock);
                    queued.fetch_sub(1, Ordering::AcqRel);
                }
            });
        match spawned {
            Ok(thread) => Some(Self { saver, thread }),
            Err(e) => {
                warn!(
                    "could not start the image-save thread ({e}); save_image_path images are \
                     not written; the system is out of threads or memory; restart the service"
                );
                None
            }
        }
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
enum Global {
    /// Not started yet, or flushed: the next save starts it.
    Idle,
    Running(Writer),
    /// Its thread could not start (warned once); saves are dropped until the next flush.
    Failed,
}

static GLOBAL: Mutex<Global> = Mutex::new(Global::Idle);

/// Queue `job` on `to`, else on the process-wide saver (started on first use).
pub(super) fn submit(to: Option<&Saver>, job: SaveJob) -> Submitted {
    if let Some(s) = to {
        return s.submit(job);
    }
    let mut g = GLOBAL.lock_recover();
    if matches!(*g, Global::Idle) {
        *g = Writer::start(QUEUE).map_or(Global::Failed, Global::Running);
    }
    match &*g {
        Global::Running(w) => w.saver.submit(job),
        Global::Idle | Global::Failed => Submitted::Dropped { warned: false },
    }
}

/// Stop the process-wide saver: write what is queued, until `deadline` (see the module doc).
/// Saves submitted meanwhile go to a new writer.
pub(crate) fn flush(deadline: Instant) -> Flushed {
    let taken = std::mem::replace(&mut *GLOBAL.lock_recover(), Global::Idle);
    match taken {
        Global::Running(w) => w.finish(deadline),
        Global::Idle | Global::Failed => Flushed::Drained,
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
mod tests {
    use super::*;

    fn job(dir: &std::path::Path) -> SaveJob {
        SaveJob {
            model: "m".into(),
            dir: dir.to_path_buf(),
            image_name: "cam1.jpg".into(),
            img: super::super::frames::Kept::unaccounted(RgbImage {
                width: 8,
                height: 8,
                rgb: vec![100; 8 * 8 * 3],
            }),
            predictions: Vec::new(),
            save_ref: false,
            upload: None,
            max_mb: 0,
            max_age_days: 0,
            data_root: dir.parent().unwrap_or(dir).join("data-root"),
        }
    }

    /// A budget on a drive with plenty of room.
    fn roomy() -> Budget {
        Budget::with_free(Box::new(|_| Some(u64::MAX)))
    }

    /// A full queue drops the save, counted; only the first drop of an interval warns.
    #[test]
    fn a_full_queue_drops_with_one_warning() {
        let dir = crate::test_dirs::TempDir::unmade("save-test");
        let (saver, rx) = Saver::unstarted(1);
        assert_eq!(saver.submit(job(&dir)), Submitted::Queued);
        assert_eq!(saver.submit(job(&dir)), Submitted::Dropped { warned: true });
        assert_eq!(
            saver.submit(job(&dir)),
            Submitted::Dropped { warned: false },
            "rate-limited"
        );
        assert_eq!(saver.dropped(), 2);
        // The queued one is written by whoever drains the queue.
        write(rx.try_recv().unwrap());
        assert!(dir.join("cam1_od.jpg").is_file());
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            ["cam1_od.jpg"],
            "written in place by a rename, no temporary file"
        );
        assert!(rx.try_recv().is_err(), "the dropped ones are gone");
        // A writer that is gone drops too.
        drop(rx);
        assert!(matches!(saver.submit(job(&dir)), Submitted::Dropped { .. }));
    }

    fn files_in(dir: &std::path::Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .map(|d| {
                d.map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                    .collect()
            })
            .unwrap_or_default();
        names.sort();
        names
    }

    /// RA-075: a stop writes what is queued and ends the thread (before, the thread was
    /// detached and queued saves were lost without a word).
    #[test]
    fn finish_writes_the_queue_and_ends_the_thread() {
        let dir = crate::test_dirs::TempDir::unmade("save-flush");
        let w = Writer::start(4).unwrap();
        for name in ["a.jpg", "b.jpg", "c.jpg"] {
            let j = SaveJob {
                image_name: name.into(),
                ..job(&dir)
            };
            assert_eq!(w.saver.submit(j), Submitted::Queued);
        }
        let queued = w.saver.queued.clone();
        assert_eq!(
            w.finish(Instant::now() + Duration::from_secs(30)),
            Flushed::Drained
        );
        assert_eq!(files_in(&dir), ["a_od.jpg", "b_od.jpg", "c_od.jpg"]);
        assert_eq!(queued.load(Ordering::Acquire), 0);
    }

    /// Past the deadline the saves still queued are reported (and logged), and the thread is
    /// left to finish on its own.
    #[test]
    fn finish_past_the_deadline_reports_what_is_left() {
        let dir = crate::test_dirs::TempDir::unmade("save-late");
        let w = Writer::start(4).unwrap();
        // Large frames: encoding them takes long enough that none is done at once.
        let big = || RgbImage {
            width: 2000,
            height: 2000,
            rgb: vec![90; 2000 * 2000 * 3],
        };
        for name in ["a.jpg", "b.jpg", "c.jpg"] {
            let j = SaveJob {
                image_name: name.into(),
                img: super::super::frames::Kept::unaccounted(big()),
                ..job(&dir)
            };
            assert_eq!(w.saver.submit(j), Submitted::Queued);
        }
        let queued = w.saver.queued.clone();
        let Flushed::Left(n) = w.finish(Instant::now()) else {
            panic!("drained at once");
        };
        assert!((1..=3).contains(&n), "{n}");
        // The thread goes on writing them.
        let t = Instant::now();
        while queued.load(Ordering::Acquire) > 0 {
            assert!(t.elapsed() < Duration::from_secs(60), "never written");
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// The process-wide saver starts again after a flush (the Windows service restarts in
    /// process).
    #[test]
    fn the_global_saver_starts_again_after_a_flush() {
        let dir = crate::test_dirs::TempDir::unmade("save-global");
        let deadline = || Instant::now() + Duration::from_secs(30);
        // Another test's registry shutdown may flush the global saver at the same time, and
        // then writes this test's save itself: wait for the file rather than for this flush.
        let written = |want: &[&str]| {
            let t = Instant::now();
            while files_in(&dir) != want {
                assert!(
                    t.elapsed() < Duration::from_secs(30),
                    "{:?}",
                    files_in(&dir)
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        };
        assert_eq!(submit(None, job(&dir)), Submitted::Queued);
        assert_eq!(flush(deadline()), Flushed::Drained);
        written(&["cam1_od.jpg"]);
        let again = SaveJob {
            image_name: "cam2.jpg".into(),
            ..job(&dir)
        };
        assert_eq!(submit(None, again), Submitted::Queued, "a new writer");
        assert_eq!(flush(deadline()), Flushed::Drained);
        written(&["cam1_od.jpg", "cam2_od.jpg"]);
    }

    /// RA-110: a save that fails at once (here: its folder is a file) warns once per interval,
    /// not per frame, and the next warning counts the ones held back.
    #[test]
    fn failed_writes_warn_once_per_interval() {
        let root = crate::test_dirs::TempDir::new("save-fail");
        let dir = root.join("blocker");
        std::fs::write(&dir, b"not a folder").unwrap();
        let throttle = LogThrottle::default();
        let clock = Instant::now();
        let warned: Vec<Option<u64>> = (0..10)
            .map(|_| write_logged(job(&dir), &throttle, &mut roomy(), clock))
            .collect();
        assert_eq!(warned.first(), Some(&Some(0)), "{warned:?}");
        assert!(warned.iter().skip(1).all(Option::is_none), "{warned:?}");
        assert_eq!(throttle.held_back(), 9);
        // A write that works logs nothing and holds nothing back.
        let ok = crate::test_dirs::TempDir::unmade("save-ok");
        assert_eq!(write_logged(job(&ok), &throttle, &mut roomy(), clock), None);
        assert_eq!(throttle.held_back(), 9);
        // Past the interval (a clock started that long ago), the next failure reports the 9.
        let earlier = Instant::now()
            .checked_sub(crate::metrics::LOG_THROTTLE_INTERVAL * 2)
            .unwrap();
        assert_eq!(
            write_logged(job(&dir), &throttle, &mut roomy(), earlier),
            Some(9)
        );
    }

    /// S1: below the free-space floor a save is refused (nothing written), warned through its
    /// own throttle (the write failures' is untouched); back above it, saves go on.
    #[test]
    fn a_save_below_the_free_space_floor_is_refused() {
        let dir = crate::test_dirs::TempDir::unmade("save-floor");
        let free = std::sync::Arc::new(AtomicU64::new(FREE_FLOOR_BYTES - 1));
        let probe = free.clone();
        let mut budget = Budget::with_free(Box::new(move |_| Some(probe.load(Ordering::Relaxed))));
        let failures = LogThrottle::default();
        let clock = Instant::now();
        for _ in 0..3 {
            assert_eq!(write_logged(job(&dir), &failures, &mut budget, clock), None);
        }
        assert!(files_in(&dir).is_empty(), "{:?}", files_in(&dir));
        assert_eq!(
            budget.floor_log.held_back(),
            2,
            "one warning, two held back"
        );
        assert_eq!(failures.held_back(), 0);
        free.store(FREE_FLOOR_BYTES, Ordering::Relaxed);
        write_logged(job(&dir), &failures, &mut budget, clock);
        assert_eq!(files_in(&dir), ["cam1_od.jpg"]);
    }

    /// S1: the running count of the folder's own bytes starts from what is there and makes the
    /// thread prune once it passes the cap by the slack: the oldest saved images go, foreign files
    /// stay, and the count follows the prune.
    #[test]
    fn the_running_count_prunes_past_the_cap() {
        const MB: u64 = 1024 * 1024;
        let dir = crate::test_dirs::TempDir::new("save-count");
        let old = std::time::SystemTime::now() - Duration::from_secs(3600);
        for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg", "user.jpg"] {
            let p = dir.join(name);
            std::fs::write(&p, vec![0u8; (4 * MB) as usize]).unwrap();
            std::fs::File::options()
                .write(true)
                .open(&p)
                .unwrap()
                .set_modified(old)
                .unwrap();
        }
        // Cap 1 MB: 12 MB of own files is past 1 MB + 8 MB of slack.
        assert_eq!(slack(MB), 8 * MB);
        let mut budget = roomy();
        let mut j = job(&dir);
        j.max_mb = 1;
        write_logged(j, &LogThrottle::default(), &mut budget, Instant::now());
        assert_eq!(files_in(&dir), ["cam1_od.jpg", "user.jpg"]);
        let own = std::fs::metadata(dir.join("cam1_od.jpg")).unwrap().len();
        assert_eq!(budget.bytes, Some(own));
        // Under the cap the count only grows.
        let mut j = job(&dir);
        j.max_mb = 1;
        j.image_name = "cam2.jpg".into();
        write_logged(j, &LogThrottle::default(), &mut budget, Instant::now());
        assert!(budget.bytes.unwrap() > own);
        assert_eq!(files_in(&dir).len(), 3);
    }

    /// S1 review: a save_image_path that is, holds or lies inside a protected folder of the data
    /// root (a config file can hold one) is never pruned by the thread, however far past the cap.
    #[test]
    fn the_thread_never_prunes_a_protected_folder() {
        const MB: u64 = 1024 * 1024;
        let root = crate::test_dirs::TempDir::new("save-protected");
        for dir in [root.to_path_buf(), root.join("tools")] {
            std::fs::create_dir_all(root.join("auth")).unwrap();
            std::fs::create_dir_all(&dir).unwrap();
            let old = std::time::SystemTime::now() - Duration::from_secs(3600);
            for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg"] {
                let p = dir.join(name);
                std::fs::write(&p, vec![0u8; (4 * MB) as usize]).unwrap();
                std::fs::File::options()
                    .write(true)
                    .open(&p)
                    .unwrap()
                    .set_modified(old)
                    .unwrap();
            }
            let mut j = job(&dir);
            j.max_mb = 1;
            j.data_root = root.to_path_buf();
            write_logged(j, &LogThrottle::default(), &mut roomy(), Instant::now());
            let files = files_in(&dir);
            for name in ["a_od.jpg", "b_od.jpg", "c_od.jpg", "cam1_od.jpg"] {
                assert!(
                    files.iter().any(|f| f == name),
                    "{}: {files:?}",
                    dir.display()
                );
            }
        }
    }
}
