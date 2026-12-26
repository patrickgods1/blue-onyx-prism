//! The collector thread's state: bucket selection with per-camera rate limits and sampling,
//! near-duplicate dedup per camera, the frame's image + sidecar + index line (named in the
//! configured zone, written by [`layout::write_frame`]), the size /
//! age caps (through [`crate::retention::prune_dataset_with`], walking only when [`pass_due`] says
//! a cap may have work) and the disk guard that stops collection
//! on low free space or a full disk and re-arms it once space is back. A dataset folder whose drive
//! is gone ([`super::config::folder_problem`]) stops it the same way until it is there again
//! ([`Store::poll_folder`]); nothing here makes a folder in the drive's place. Single-threaded: only the
//! collector thread owns a [`Store`], and it runs both the collector's writes and retention, so
//! those two never meet. It is not the only writer of the dataset folder: an import
//! ([`crate::training::import::write`], on a job thread or in a `train import` process) adds frames
//! and index lines to the same day folders, so index lines go through [`layout::append_index`]
//! (the dataset's cross-process index lock, which retention's rewrite also takes). What another
//! writer added is counted when [`Store::look_for_others`] finds it.
//!
//! Dedup (`collect.dedup_mode`, [`DedupMode`]): each saved frame that was not itself a near
//! duplicate is remembered as a reference: its time, dHash, scene and, in `both` mode, its block
//! thumbnail ([`blockdiff::Thumb`], from the luma decoded for the dHash: one decode). A new frame
//! is a near duplicate when a reference of the same camera within [`DEDUP_WINDOW`] is within
//! `dedup_hamming` dHash bits and, in `both` mode (default), that same reference is of the same
//! scene, still has its thumbnail and the block test ([`blockdiff::Params::COLLECTOR`]) finds no
//! change against it. The offline evaluation (`tests/it/dedup_eval.rs`, docs/research/collector-dedup-2026-11.md) found the
//! dHash test alone missed 56% of labelled object changes on 1,009 reviewed pairs (76% in imported
//! footage); requiring both missed none, and confirmed no drop on those frames either (rain,
//! insects, IR flicker and foliage differ by more than a small animal), so volume is held by the
//! rate limits and the storm cap below, not by the dedup. Thumbnails are capped across cameras at
//! [`DEDUP_THUMB_BYTES`]; the oldest lose theirs first.
//!
//! "Never drops a frame the old rule kept" holds per decision, against the same references: `both`
//! drops a frame only when `dhash` would too, and a lost thumbnail only takes a drop away. It does
//! not hold over a sequence: a frame `both` keeps restarts its buckets' interval clocks and becomes
//! a reference, so a later frame can be dropped (by a rate limit, or as a near duplicate of it)
//! that `dhash` mode, which had dropped the earlier one, would have kept.
//!
//! Storm cap: every dHash look-alike counts toward [`DEDUP_SKIPS_PER_CAMERA`], as the duplicates of
//! `dhash` mode do. A look-alike the block test calls different is kept for a `positive` or
//! `empty` bucket; one whose passing buckets all skip the dedup ([`Bucket::skips_dedup`]) is held
//! to the cap, so that cap is never looser than in `dhash` mode. The rate limits and the night
//! interval come first. A kept frame's sidecar records what the dedup saw ([`DedupInfo`]).

use super::blockdiff::{self, Thumb};
use super::config::DedupMode;
use super::health::LastError;
use super::layout::{self, Summary};
use super::metrics::{Dropped, METRICS};
use super::record::{Bucket, DedupInfo, RECORD_VERSION};
use super::{CollectSettings, Frame, Status, dhash};
use crate::image_stats::Scene;
use crate::retention::DatasetUsage;
use crate::sync::LockExt as _;
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};
use tracing::{debug, info, warn};

/// Frames of one camera compared for near duplicates: those saved within this window.
pub const DEDUP_WINDOW: Duration = Duration::from_secs(10 * 60);
/// At most this many references (recent saved frames) per camera.
pub const DEDUP_KEEP: usize = 32;
/// Most bytes of reference thumbnails held across all cameras: 8 MiB, 910 thumbnails of
/// [`blockdiff::THUMB_CELLS`] (9,216) bytes, a full [`DEDUP_KEEP`] for 28 busy cameras. Past it the
/// oldest thumbnails (any camera) are dropped; their references keep their dHash, so `dhash` mode
/// is unchanged and in `both` mode they can no longer confirm a drop.
pub const DEDUP_THUMB_BYTES: usize = 8 * 1024 * 1024;
/// At most this many near duplicates of one camera are saved in [`DEDUP_SKIP_WINDOW`] because
/// their bucket skips the dedup ([`Bucket::skips_dedup`]); past it they are dropped as duplicates.
/// Those buckets have no minimum interval by default, so in a storm of look-alike frames near the
/// threshold this is what stops them: at most 14,400 frames a day per camera, around 4 GB at
/// 300 kB a frame, and `max_gb` still applies. Frames that do not look like a recent one are not
/// limited by it, as before; set a bucket's interval to limit those.
pub const DEDUP_SKIPS_PER_CAMERA: usize = 10;
/// See [`DEDUP_SKIPS_PER_CAMERA`].
pub const DEDUP_SKIP_WINDOW: Duration = Duration::from_secs(60);
/// Free space is checked at most this often.
pub const FREE_CHECK_INTERVAL: Duration = Duration::from_secs(30);
/// A disk stop re-arms on its own once this much more than the stop point
/// ([`crate::retention::MIN_FREE_MB`]) is free, so collection does not flap around the stop point.
pub const REARM_MARGIN_MB: u64 = 256;
/// A size-cap prune after a write runs at most this often.
pub const PRUNE_MIN_INTERVAL: Duration = Duration::from_secs(30);
/// The size cap starts a pass only once the deletable frames exceed it by [`prune_slack`]: a pass
/// trims to exactly the cap, so without a margin the next saved frame would start the next full
/// walk (every [`PRUNE_MIN_INTERVAL`] under steady traffic, audit 2026-11 RA-105). The pass still
/// deletes only what is over the cap, never earlier than the user's limit. This is the least
/// margin: 64 MiB is about 200 frames of 300 kB.
pub const PRUNE_SLACK_FLOOR: u64 = 64 * 1024 * 1024;
/// ... and the margin is at least 1 / this of the cap (1%), so a large cap is not walked every
/// 64 MiB.
pub const PRUNE_SLACK_DIVISOR: u64 = 100;
/// A pass walks the dataset at least this often even when no cap looks due ([`pass_due`]): it
/// corrects what the incremental figures cannot see (frames another process wrote while no page
/// asked, [`Store::look_for_others`]; a review that was undone) and does the walk's crash repair
/// (stale temporary files, orphan sidecars, day folders out of step). After figures that are not whole
/// ([`PassState::incomplete`]) the next pass comes after [`DAY_CACHE_TRUST`].
pub const FULL_PASS_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);
/// The day-folder cache of the walk ([`crate::retention::DayCache`]) is dropped when a pass
/// starts and it is older than this, so on a file system whose folder times do not move (FAT,
/// some network shares) a stale day is read again within the hour. The review index walks
/// everything every 30 minutes for the same reason. While the figures are not whole
/// ([`PassState::incomplete`]) passes come this often and the cache is kept for
/// [`FULL_PASS_INTERVAL`]: it never holds a day that could not be read, so a pass reads that one again,
/// and one that never can be read does not cost a whole walk every hour. Not while the deletable frames
/// are over the size cap: what goes is then decided on days read within the hour.
pub const DAY_CACHE_TRUST: Duration = Duration::from_secs(60 * 60);
/// An I/O failure is warned about at most this often.
const WARN_INTERVAL: Duration = Duration::from_secs(10 * 60);
/// A camera that sent no frame for this long is forgotten (its rate limits and recent hashes),
/// unless a bucket's `per_camera_min_interval_s` or night / IR interval
/// ([`BucketConfig::night_interval`]) is longer: then that interval, so forgetting never lets a
/// frame in early.
pub const CAMERA_IDLE: Duration = Duration::from_secs(24 * 60 * 60);
/// Most cameras remembered; a new one past it makes the one silent the longest forgotten. The
/// camera names come from upload file names, so a client sending random names must not grow the
/// collector's memory. Blue Iris installs have tens of cameras.
pub const MAX_CAMERAS: usize = 1024;
/// Idle cameras are looked for at most this often (frame time).
const SWEEP_INTERVAL: Duration = Duration::from_secs(10 * 60);

/// What happened to one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Handled {
    /// Saved under these buckets (relative image path).
    Saved {
        rel: String,
        buckets: Vec<Bucket>,
    },
    /// It matched no enabled bucket (not counted as a drop).
    NoBucket,
    /// Collection is off in its settings.
    Off,
    Dropped(Dropped),
}

/// Free-space probe: the bytes available on the folder's file system, None when unknown (no stop
/// and no re-arm then).
pub type FreeProbe = Box<dyn Fn(&Path) -> Option<u64> + Send>;

const BYTES_PER_MB: u64 = 1024 * 1024;

/// How far the deletable frames may exceed the size cap `max_bytes` before a pass is due:
/// max(1% of the cap, [`PRUNE_SLACK_FLOOR`]).
pub fn prune_slack(max_bytes: u64) -> u64 {
    (max_bytes / PRUNE_SLACK_DIVISOR).max(PRUNE_SLACK_FLOOR)
}

/// Whether no cap can ever delete anything in this folder and nothing is written to it: collection
/// off and both caps 0. Then retention never walks it.
pub fn never_prunes(settings: &CollectSettings) -> bool {
    !settings.enabled && settings.max_bytes == 0 && settings.max_age_days == 0
}

/// Why a retention pass walks the dataset now ([`pass_due`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PassReason {
    /// The store has no figures for this folder yet.
    FirstLook,
    /// [`FULL_PASS_INTERVAL`] since the last pass, [`DAY_CACHE_TRUST`] when the figures are not whole.
    Daily,
    /// The deletable frames exceed the size cap by more than [`prune_slack`].
    OverCap,
    /// The oldest deletable frame is past `max_age_days`.
    PastAge,
}

/// What the store knows of its folder without walking it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassState {
    /// The store's figures describe the settings' folder.
    pub knows_dir: bool,
    /// The deletable frames' bytes, kept up to date by every write.
    pub prunable_bytes: u64,
    /// How far they may exceed the size cap before a pass is due ([`prune_slack`]).
    pub slack: u64,
    /// The oldest deletable frame at the last walk.
    pub oldest_prunable: Option<SystemTime>,
    /// The last walk could not read all of the folder, so the figures may be too low.
    pub incomplete: bool,
    /// Time since the last pass walked the folder (None: never).
    pub since_pass: Option<Duration>,
}

/// Whether the retention tick should walk the dataset (audit 2026-11 RA-105 / RA-111): the tick
/// itself is this check on in-memory figures, and the walk happens only when a cap may have work
/// or the daily pass is due; with collection off and both caps 0, never. The figures can only be
/// off in the safe direction between walks: a review makes `prunable_bytes` too high (an extra
/// walk). A walk that could not read all of the folder makes them too low, and is done again an hour
/// later; what another process wrote is caught by the daily pass, or sooner while somebody looks at
/// the pages ([`Store::look_for_others`]).
pub fn pass_due(settings: &CollectSettings, st: &PassState, now: SystemTime) -> Option<PassReason> {
    if never_prunes(settings) {
        return None;
    }
    if !st.knows_dir {
        return Some(PassReason::FirstLook);
    }
    let every = if st.incomplete {
        DAY_CACHE_TRUST
    } else {
        FULL_PASS_INTERVAL
    };
    if st.since_pass.is_none_or(|d| d >= every) {
        return Some(PassReason::Daily);
    }
    if settings.max_bytes > 0 && st.prunable_bytes > settings.max_bytes.saturating_add(st.slack) {
        return Some(PassReason::OverCap);
    }
    let age = Duration::from_secs(u64::from(settings.max_age_days) * 24 * 60 * 60);
    if settings.max_age_days > 0
        && st
            .oldest_prunable
            .is_some_and(|t| now.duration_since(t).is_ok_and(|d| d > age))
    {
        return Some(PassReason::PastAge);
    }
    None
}

/// The free space at which a disk stop re-arms.
fn rearm_bytes() -> u64 {
    (crate::retention::MIN_FREE_MB + REARM_MARGIN_MB) * BYTES_PER_MB
}

/// Why collection is off on its own.
#[derive(Debug, Clone)]
struct Disabled {
    reason: String,
    /// The settings when it happened: a changed `collect` section re-arms, like Resume and free
    /// space coming back ([`Store::poll_rearm`]).
    settings: CollectSettings,
}

/// The dataset folder is not available: nothing is written, walked or remembered of it.
#[derive(Debug, Clone)]
struct Missing {
    /// The settings it was found with (its folder and rule are asked again).
    settings: CollectSettings,
    /// What the last error says meanwhile ([`CollectSettings::folder_problem`]).
    problem: String,
}

/// Tests: when [`Store::hook`] is done.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Moment {
    /// A retention pass is over, the folder is not read again yet.
    PassDone,
    /// The folder's sizes are known, its index files are read next.
    BeforeIndexes,
}

pub struct Store {
    shared: Arc<Mutex<Status>>,
    /// Folder the summary describes.
    dir: Option<PathBuf>,
    summary: Summary,
    /// How long the index files are that `summary` stands for ([`Self::look_for_others`]).
    indexes: layout::IndexLengths,
    /// How the folder divides up; `prunable_bytes` is what the size cap is compared with. A review
    /// meanwhile makes it too high until the next walk, never too low (but for frames another
    /// process wrote, which [`Self::look_for_others`] or the daily pass counts).
    usage: DatasetUsage,
    /// The oldest deletable frame at the last walk: the age cap has no work before it is
    /// `max_age_days` old ([`pass_due`]).
    oldest_prunable: Option<SystemTime>,
    /// That walk could not read all of the folder ([`crate::retention::Survey::incomplete`]).
    incomplete: bool,
    /// The walks' day-folder cache ([`crate::retention::DayCache`]) and when it was last dropped
    /// ([`DAY_CACHE_TRUST`]).
    days: crate::retention::DayCache,
    days_since: Option<Instant>,
    /// (camera, bucket) -> when its last frame was saved.
    last: HashMap<(String, Bucket), SystemTime>,
    /// camera -> its references, oldest first.
    recent: HashMap<String, VecDeque<Reference>>,
    /// Cap of the reference thumbnails' bytes ([`DEDUP_THUMB_BYTES`]; tests lower it).
    thumb_cap: usize,
    /// camera -> when near duplicates were saved for a bucket that skips the dedup.
    skips: HashMap<String, VecDeque<SystemTime>>,
    /// camera -> its latest frame that got as far as the per-camera limits. Every camera in
    /// `last`, `recent` and `skips` is here, so this bounds them ([`CAMERA_IDLE`],
    /// [`MAX_CAMERAS`]).
    seen: HashMap<String, SystemTime>,
    /// Frame time of the last sweep for idle cameras.
    swept: Option<SystemTime>,
    /// When this process last saved a frame.
    last_saved: Option<SystemTime>,
    last_error: Option<LastError>,
    disabled: Option<Disabled>,
    free_checked: Option<Instant>,
    missing: Option<Missing>,
    /// The folder last asked for and when ([`FREE_CHECK_INTERVAL`]).
    folder_checked: Option<(PathBuf, Instant)>,
    /// When the last retention pass walked the folder.
    last_prune: Option<Instant>,
    /// The folder whose last clean-up ended at a held lock, and what is told of it
    /// ([`Self::note_busy`]).
    busy: Option<(PathBuf, LastError)>,
    last_warn: Option<Instant>,
    free_probe: FreeProbe,
    /// Least size-cap overshoot that starts a pass ([`PRUNE_SLACK_FLOOR`]; tests lower it).
    slack_floor: u64,
    /// Tests: retention passes run (each one walks the folder).
    #[cfg(test)]
    pub(super) passes: usize,
    /// Tests: scans of the whole folder for its summary.
    #[cfg(test)]
    pub(super) scans: usize,
    /// Tests: done once, on reaching the moment ([`Moment`]).
    #[cfg(test)]
    pub(super) hook: Option<(Moment, Box<dyn FnOnce() + Send>)>,
    /// Tests: make the next writes fail with this error kind.
    #[cfg(test)]
    pub(super) fail_writes: Option<std::io::ErrorKind>,
    /// Tests: make the next index appends fail with this error kind (image and sidecar written).
    #[cfg(test)]
    pub(super) fail_index: Option<std::io::ErrorKind>,
    /// Tests: make the next writes find an image that does not decode (the upload's own decode
    /// passed, so only a seam reaches it).
    #[cfg(test)]
    pub(super) fail_decode: bool,
    /// Tests: the zone of day folders and stems instead of the process-wide one.
    #[cfg(test)]
    pub(super) zone: Option<crate::clock::Zone>,
}

impl std::fmt::Debug for Store {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Store")
            .field("dir", &self.dir)
            .field("frames", &self.summary.frames)
            .finish_non_exhaustive()
    }
}

/// The key of a frame's per-camera rate limits, dedup references and storm cap: its camera
/// folder (`record.camera`) joined by the address it came from (`record.peer`), so a client
/// elsewhere on the LAN that names its uploads like a camera cannot use up that camera's rate
/// limits or make its frames look like duplicates. Without an address: the camera alone. The
/// frame is still saved in the camera's folder with its `camera_key`.
/// The address is the client's ([`crate::metrics::peer_group`]: loopback one client, IPv6 by
/// its /64), as in the static memory's key; the sidecar keeps the address itself.
pub(crate) fn limit_key(record: &super::record::Record) -> String {
    match &record.peer {
        Some(peer) => match peer.parse::<std::net::IpAddr>() {
            Ok(ip) => format!("{}@{}", record.camera, crate::metrics::peer_group(ip)),
            Err(_) => format!("{}@{peer}", record.camera),
        },
        None => record.camera.clone(),
    }
}

/// Uniform in `[0, 1)` from the request id and bucket (FNV-1a), so sampling is deterministic.
pub fn sample(request_id: &str, bucket: Bucket) -> f64 {
    let mut h = super::hash::fnv1a64(
        request_id
            .bytes()
            .chain(std::iter::once(0xff))
            .chain(bucket.as_str().bytes()),
    );
    // Finalizer (murmur3 fmix64) so similar ids spread over the whole range.
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// How long a camera stays remembered with no frame: [`CAMERA_IDLE`], or the longest bucket
/// interval when that is longer.
fn idle_after(settings: &CollectSettings) -> Duration {
    Bucket::ALL
        .iter()
        .map(|b| {
            let c = settings.buckets.get(*b);
            Duration::from_secs(u64::from(
                c.per_camera_min_interval_s.max(c.night_interval(*b)),
            ))
        })
        .fold(CAMERA_IDLE, Duration::max)
}

/// A saved frame the dedup compares later frames of its camera with.
#[derive(Debug)]
struct Reference {
    at: SystemTime,
    hash: u64,
    scene: Scene,
    /// Its block thumbnail: None in `dhash` mode or once [`DEDUP_THUMB_BYTES`] evicted it.
    thumb: Option<Thumb>,
}

/// The Collect tab's error for a frame Blue Iris sent that does not decode (`e`, the decoder's).
fn undecodable(e: &anyhow::Error) -> String {
    format!(
        "could not read a frame Blue Iris sent, so it was not saved: {e:#}; the image may be \
         damaged or in a format the service cannot decode"
    )
}

/// The scene of a sidecar's `scene` (`day`, `night`, `ir`; anything else counts as day).
fn scene_of(s: &str) -> Scene {
    Scene::parse(s).unwrap_or_default()
}

/// What the dedup decided for a frame: a near duplicate, or why not ([`DedupInfo`]).
#[derive(Debug, Clone, PartialEq)]
struct DedupCheck {
    /// Dropped as a near duplicate unless a bucket skips the dedup.
    duplicate: bool,
    /// Some reference in the window is within `dedup_hamming` dHash bits (a dHash look-alike):
    /// counted toward [`DEDUP_SKIPS_PER_CAMERA`] like the duplicates of `dhash` mode.
    look_alike: bool,
    info: DedupInfo,
}

/// The dedup decision for a frame of `scene` with dHash `hash` and thumbnail `thumb` against the
/// camera's references (already limited to the window). Pure. See the module docs for the rule:
/// one reference must pass both tests. References are tried newest first and the first that
/// confirms stops the search; `nearest_hamming` is still the minimum over all of them. The new
/// frame's side of the block test is prepared once ([`blockdiff::Probe`]), on the first
/// look-alike that needs it.
fn dedup_check(
    refs: &VecDeque<Reference>,
    hash: u64,
    thumb: Option<&Thumb>,
    scene: Scene,
    max_hamming: u32,
    mode: DedupMode,
) -> DedupCheck {
    let mut info = DedupInfo {
        mode: mode.as_str().to_string(),
        nearest_hamming: refs.iter().map(|r| dhash::hamming(r.hash, hash)).min(),
        decided_by: if refs.is_empty() {
            DedupInfo::NO_REFERENCE
        } else {
            DedupInfo::DHASH
        }
        .to_string(),
        ..DedupInfo::default()
    };
    let record = |info: &mut DedupInfo, v: &blockdiff::Verdict| {
        info.block_max_z = Some((v.max_z * 10.0).round() / 10.0);
        info.block_largest_blob = Some(u32::try_from(v.largest_blob).unwrap_or(u32::MAX));
    };
    let mut probe: Option<blockdiff::Probe> = None;
    // The block test's closest call: the look-alike with the smallest changed group.
    let mut closest: Option<blockdiff::Verdict> = None;
    let mut look_alike = false;
    for r in refs.iter().rev() {
        if dhash::hamming(r.hash, hash) > max_hamming {
            continue;
        }
        look_alike = true;
        if mode == DedupMode::Dhash {
            return DedupCheck {
                duplicate: true,
                look_alike,
                info,
            };
        }
        let (Some(rt), Some(t)) = (r.thumb.as_ref(), thumb) else {
            continue;
        };
        if r.scene != scene {
            continue;
        }
        let v = probe
            .get_or_insert_with(|| blockdiff::Probe::new(t))
            .verdict(rt, scene, None, &blockdiff::Params::COLLECTOR);
        if !v.different {
            record(&mut info, &v);
            return DedupCheck {
                duplicate: true,
                look_alike,
                info,
            };
        }
        if closest.is_none_or(|c| (v.largest_blob, v.max_z) < (c.largest_blob, c.max_z)) {
            closest = Some(v);
        }
    }
    if look_alike {
        info.decided_by = if closest.is_some() {
            DedupInfo::BLOCKDIFF
        } else {
            DedupInfo::UNCHECKED
        }
        .to_string();
    }
    if let Some(v) = closest {
        record(&mut info, &v);
    }
    DedupCheck {
        duplicate: false,
        look_alike,
        info,
    }
}

/// True for the errors of a full disk or an exhausted quota.
pub fn is_disk_full(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        std::io::ErrorKind::StorageFull | std::io::ErrorKind::QuotaExceeded
    )
}

impl Store {
    pub fn new(shared: Arc<Mutex<Status>>) -> Self {
        // Tests that reach the process-wide collector must not depend on this machine's disk.
        #[cfg(test)]
        return Self::with_probe(shared, Box::new(|_| None));
        #[cfg(not(test))]
        Self::with_probe(shared, Box::new(|d: &Path| crate::retention::free_bytes(d)))
    }

    pub fn with_probe(shared: Arc<Mutex<Status>>, free_probe: FreeProbe) -> Self {
        Self {
            shared,
            dir: None,
            summary: Summary::default(),
            indexes: layout::IndexLengths::default(),
            usage: DatasetUsage::default(),
            oldest_prunable: None,
            incomplete: false,
            days: crate::retention::DayCache::default(),
            days_since: None,
            last: HashMap::new(),
            recent: HashMap::new(),
            thumb_cap: DEDUP_THUMB_BYTES,
            skips: HashMap::new(),
            seen: HashMap::new(),
            swept: None,
            last_saved: None,
            last_error: None,
            disabled: None,
            free_checked: None,
            missing: None,
            folder_checked: None,
            last_prune: None,
            busy: None,
            last_warn: None,
            free_probe,
            slack_floor: PRUNE_SLACK_FLOOR,
            #[cfg(test)]
            passes: 0,
            #[cfg(test)]
            scans: 0,
            #[cfg(test)]
            hook: None,
            #[cfg(test)]
            fail_writes: None,
            #[cfg(test)]
            fail_index: None,
            #[cfg(test)]
            fail_decode: false,
            #[cfg(test)]
            zone: None,
        }
    }

    #[cfg(test)]
    fn reached(&mut self, moment: Moment) {
        if let Some((_, f)) = self.hook.take_if(|(at, _)| *at == moment) {
            f();
        }
    }

    /// Point the summary at `dir` (scanned from disk on a change).
    fn use_dir(&mut self, dir: &Path) {
        if self.dir.as_deref() != Some(dir) {
            self.read(dir);
        }
    }

    /// `dir` is the folder in use: read its sizes and its summary, and publish. The lengths of its
    /// index files come first, so that a frame another process writes meanwhile is seen at the next
    /// look, in the sizes too.
    ///
    /// A reading that did not get to its end is not kept. When the folder went, what was known before is
    /// dropped too: the pages then read the folder themselves ([`super::Collector::status_of`]), and so
    /// does the next use. At a stop the end of the thread does that ([`super::Ended`]).
    fn read(&mut self, dir: &Path) {
        #[cfg(test)]
        {
            self.scans += 1;
        }
        // A new dataset folder is made by its first frame.
        let was_there = dir.is_dir();
        let indexes = layout::IndexLengths::of(dir);
        let survey = crate::retention::dataset_survey(dir, &mut self.days);
        #[cfg(test)]
        self.reached(Moment::BeforeIndexes);
        let scan = Summary::scan_checked(dir);
        if super::stop_requested() {
            return;
        }
        if was_there && !dir.is_dir() {
            self.folder_went();
            return;
        }
        self.indexes = indexes.only_read(&scan);
        self.summary = scan.summary;
        self.usage = survey.usage;
        self.oldest_prunable = survey.oldest_prunable;
        self.incomplete = survey.incomplete;
        self.dir = Some(dir.to_path_buf());
        self.busy.take_if(|(of, _)| of != dir);
        self.publish();
    }

    /// Rebuild the summary of `dir` when it is the folder in use (another writer added frames).
    /// One that is not there now (an import whose drive went) is forgotten, never read as empty.
    pub fn rescan(&mut self, dir: &Path) {
        if self.dir.as_deref() == Some(dir) {
            if dir.is_dir() {
                self.read(dir);
            } else {
                self.folder_went();
            }
        }
    }

    /// Read the folder in use again when another process wrote frames there (`train import` or
    /// `repair-index` on the command line, which this one hears nothing of): an index file is not as
    /// long as the frames counted make it, or could not be read and now can be
    /// ([`layout::IndexLengths`]). The collector's own frames move the known length along and
    /// retention's rewrites end in [`Self::read`], so neither brings a scan on. Costs one stat for each
    /// day folder when nothing changed. A folder that cannot be looked at is no change, and is left to
    /// [`Self::look`]. One that goes between the look and the reading is forgotten ([`Self::rescan`]).
    pub fn look_for_others(&mut self) {
        let Some(dir) = self.dir.clone() else { return };
        let now = layout::IndexLengths::of(&dir);
        // A stop cut the look short; a scan would hold it up.
        if super::stop_requested() || !now.changed_from(&self.indexes, &dir) {
            return;
        }
        debug!(
            "dataset in {}: another process changed it, so it is read again",
            dir.display()
        );
        self.rescan(&dir);
    }

    /// The folder in use was gone when it was to be read: forget it, and have the next frame or tick ask
    /// for it at once ([`Self::folder_missing`]).
    fn folder_went(&mut self) {
        self.forget_folder();
        self.folder_checked = None;
        self.publish();
    }

    /// Forget what is known of the folder in use: the next use reads it.
    fn forget_folder(&mut self) {
        self.dir = None;
        self.summary = Summary::default();
        self.indexes = layout::IndexLengths::default();
        self.usage = DatasetUsage::default();
        self.oldest_prunable = None;
        self.incomplete = false;
        self.days.clear();
        self.last_prune = None;
    }

    fn publish(&self) {
        METRICS.set_bytes(self.summary.bytes);
        METRICS.set_disabled(self.is_disabled());
        let mut s = self.shared.lock_recover();
        s.dir = self.dir.clone();
        s.summary = self.summary.clone();
        s.usage = self.usage;
        s.disabled = self.disabled.as_ref().map(|d| d.reason.clone());
        s.stopped_under = self.disabled.as_ref().map(|d| d.settings.clone());
        s.last_saved_at = self.last_saved.map(super::utc_rfc3339);
        s.last_error = self.last_error.clone();
        s.busy = self.busy.as_ref().map(|(_, e)| e.clone());
    }

    /// Remember `message` as the last error, for the Collect tab, and warn (throttled).
    pub fn note_error(&mut self, message: &str) {
        self.warn_throttled(message);
        self.last_error = Some(LastError {
            message: message.to_string(),
            at: super::utc_rfc3339(SystemTime::now()),
        });
        self.publish();
    }

    /// Whether the last clean-up of `dir` ended at the lock file `held` of another process
    /// ([`PruneReport::busy`](crate::retention::PruneReport)). The Collect tab tells of it when there
    /// is no error to show ([`Status::busy`]), the log at the first in a row only (one can come every
    /// [`PRUNE_MIN_INTERVAL`]). It is over with a pass that meets no held lock, with another folder
    /// ([`Self::read`]), once no pass can come ([`never_prunes`]), and with the thread
    /// ([`super::Ended`]).
    fn note_busy(&mut self, dir: &Path, held: Option<&str>) {
        let before = self.busy.take();
        if let Some(lock) = held {
            let message = format!(
                "the clean-up of {} ended early: another process holds {lock} (a \
                 `blue-onyx-prism train` command writing there, or one that hangs). The next pass \
                 goes on",
                dir.display()
            );
            if before.is_none() {
                warn!("{message}");
            } else {
                debug!("{message}");
            }
            let at = super::utc_rfc3339(SystemTime::now());
            self.busy = Some((dir.to_path_buf(), LastError { message, at }));
        } else if before.is_none() {
            return;
        }
        self.publish();
    }

    fn disable(&mut self, reason: String, settings: &CollectSettings) {
        warn!(
            dir = %settings.dir.display(),
            "dataset collection stopped: {reason}; it starts again on its own once {} MB is free \
             (free some space or lower collect.max_gb)",
            rearm_bytes() / BYTES_PER_MB
        );
        self.last_error = Some(LastError {
            message: format!("collection stopped: {reason}"),
            at: super::utc_rfc3339(SystemTime::now()),
        });
        self.disabled = Some(Disabled {
            reason,
            settings: settings.clone(),
        });
        self.publish();
    }

    /// Whether collection is stopped for low disk space or a missing folder (the thread then checks
    /// for either every [`FREE_CHECK_INTERVAL`]).
    pub fn is_disabled(&self) -> bool {
        self.disabled.is_some() || self.missing.is_some()
    }

    /// Whether the dataset folder of `settings` is not available, asked at most every
    /// [`FREE_CHECK_INTERVAL`] for one folder and at once for another.
    fn folder_missing(&mut self, settings: &CollectSettings) -> bool {
        if self
            .missing
            .as_ref()
            .is_some_and(|m| m.settings.dir != settings.dir)
        {
            info!("dataset collection: the folder that was not available is no longer in use");
            self.found();
        }
        let asked = self
            .folder_checked
            .as_ref()
            .is_some_and(|(dir, at)| *dir == settings.dir && at.elapsed() < FREE_CHECK_INTERVAL);
        if asked {
            return self.missing.is_some();
        }
        self.look(settings)
    }

    /// Ask for the folder of `settings` now. True when it is not available: collection stops with
    /// one warning, and what was remembered of it (summary, sizes, day cache) is forgotten, so it is
    /// read again from the folder that comes back, never adopted as zero. With the folder back it
    /// says so once and reads it.
    fn look(&mut self, settings: &CollectSettings) -> bool {
        self.folder_checked = Some((settings.dir.clone(), Instant::now()));
        let Some(problem) = settings.folder_problem() else {
            if self.missing.is_some() {
                info!(
                    dir = %settings.dir.display(),
                    "dataset collection goes on: the dataset folder is available again"
                );
                self.found();
                self.use_dir(&settings.dir);
            }
            return false;
        };
        if self.missing.is_none() {
            warn!(
                "dataset collection stopped: {problem} No frame is saved until then; it goes on by \
                 itself once the folder is there"
            );
            self.last_error = Some(LastError {
                message: problem.clone(),
                at: super::utc_rfc3339(SystemTime::now()),
            });
            self.missing = Some(Missing {
                settings: settings.clone(),
                problem,
            });
            self.forget_folder();
            // The missing folder is what stops it now; its free space is asked again on return.
            self.disabled = None;
            self.free_checked = None;
            self.publish();
        }
        true
    }

    /// Whether the folder of `settings`, with collection off, is not available: then its figures are
    /// forgotten too, but nothing was stopped and there is nothing to say.
    fn off_and_missing(&mut self, settings: &CollectSettings) -> bool {
        self.found();
        if settings.folder_problem().is_none() {
            return false;
        }
        if self.dir.as_deref() == Some(settings.dir.as_path()) {
            self.forget_folder();
            self.publish();
        }
        true
    }

    /// The folder is there, or another one is in use: its error is over.
    fn found(&mut self) {
        let Some(m) = self.missing.take() else { return };
        if self
            .last_error
            .as_ref()
            .is_some_and(|e| e.message == m.problem)
        {
            self.last_error = None;
        }
        self.publish();
    }

    /// Look for a missing folder again, at most every [`FREE_CHECK_INTERVAL`]. The collector
    /// thread calls it between messages, so collecting is ready before the next frame arrives.
    pub fn poll_folder(&mut self) {
        if let Some(m) = &self.missing {
            let settings = m.settings.clone();
            self.folder_missing(&settings);
        }
    }

    /// Re-arm after a disk stop (the Collect tab's Resume).
    pub fn resume(&mut self) {
        // A missing folder is asked for with the next frame.
        self.folder_checked = None;
        if self.disabled.take().is_some() {
            info!("dataset collection resumed");
            self.free_checked = None;
            self.publish();
        }
    }

    /// Re-arm a disk stop when free space is back: above the stop point by [`REARM_MARGIN_MB`],
    /// checked at most every [`FREE_CHECK_INTERVAL`]. The collector thread calls it between
    /// messages too, so it happens with no frame arriving. A disk whose free space is unknown stays
    /// stopped until Resume or a settings change.
    pub fn poll_rearm(&mut self) {
        let Some(d) = &self.disabled else { return };
        let now = Instant::now();
        if self
            .free_checked
            .is_some_and(|t| now.saturating_duration_since(t) < FREE_CHECK_INTERVAL)
        {
            return;
        }
        let free = (self.free_probe)(&d.settings.dir);
        self.free_checked = Some(now);
        if free.is_some_and(|f| f >= rearm_bytes()) {
            info!("dataset collection resumed: free space is back");
            self.disabled = None;
            self.publish();
        }
    }

    fn warn_throttled(&mut self, msg: &str) {
        let now = Instant::now();
        if self
            .last_warn
            .is_none_or(|t| now.saturating_duration_since(t) >= WARN_INTERVAL)
        {
            warn!("dataset collector: {msg}");
            self.last_warn = Some(now);
        } else {
            debug!("dataset collector: {msg}");
        }
    }

    /// Decide, dedup and save one frame.
    pub fn handle(&mut self, frame: Frame) -> Handled {
        let Frame {
            settings,
            image,
            mut record,
        } = frame;
        if !settings.enabled {
            return Handled::Off;
        }
        if let Some(d) = &self.disabled
            && d.settings != *settings
        {
            info!("dataset collection re-armed: the collect settings changed");
            self.disabled = None;
            self.free_checked = None;
            // Now: this frame may be left out before anything else publishes.
            self.publish();
        }
        let missing = self.folder_missing(&settings);
        if !missing {
            self.use_dir(&settings.dir);
            self.poll_rearm();
        }
        let at = record.at;
        let matched: Vec<Bucket> =
            super::record::decide(&record.record, settings.buckets.near_margin())
                .into_iter()
                .filter(|b| settings.buckets.get(*b).enabled)
                .collect();
        if matched.is_empty() {
            METRICS.record_no_bucket();
            return Handled::NoBucket;
        }
        if self.is_disabled() {
            METRICS.record_drop(Dropped::Disk);
            return Handled::Dropped(Dropped::Disk);
        }
        // The rate limits and the dedup are per camera and sending address; the folder is the
        // camera's alone (`record.camera`).
        let camera = limit_key(&record.record);
        self.note_camera(&camera, at, &settings);
        let scene = scene_of(&record.record.scene);
        let passing: Vec<Bucket> = matched
            .iter()
            .copied()
            .filter(|b| {
                let c = settings.buckets.get(*b);
                let sampled = f64::from(c.rate) >= 1.0
                    || sample(&record.record.request_id, *b) < f64::from(c.rate);
                let interval = Duration::from_secs(u64::from(c.interval_for(*b, scene)));
                let due = self.last.get(&(camera.clone(), *b)).is_none_or(|t| {
                    at.duration_since(*t)
                        .map_or(true, |since| since >= interval)
                });
                sampled && (interval.is_zero() || due)
            })
            .collect();
        if passing.is_empty() {
            METRICS.record_drop(Dropped::Rate);
            return Handled::Dropped(Dropped::Rate);
        }
        let mode = settings.dedup_mode;
        let (hash, thumb) = match dhash::luma_of_encoded(&image) {
            Ok((luma, w, h)) => (
                dhash::of_luma(&luma, w, h),
                (mode == DedupMode::Both)
                    .then(|| Thumb::of_luma(&luma, w, h))
                    .flatten(),
            ),
            Err(e) => {
                self.note_error(&undecodable(&e));
                METRICS.record_drop(Dropped::Error);
                return Handled::Dropped(Dropped::Error);
            }
        };
        let recent = self.recent.entry(camera.clone()).or_default();
        recent.retain(|r| {
            at.duration_since(r.at)
                .map_or(true, |since| since <= DEDUP_WINDOW)
        });
        let mut check = dedup_check(
            recent,
            hash,
            thumb.as_ref(),
            scene,
            settings.dedup_hamming,
            mode,
        );
        let near_duplicate = check.duplicate;
        // Storm cap: every dHash look-alike counts toward DEDUP_SKIPS_PER_CAMERA, as the
        // duplicates of `dhash` mode do. A look-alike the block test calls different is kept for
        // a `positive` / `empty` bucket (the point of `both`); one whose only passing buckets
        // skip the dedup is held to the cap, so on a rainy IR night the cap is never looser than
        // in `dhash` mode.
        let plain_bucket = passing.iter().any(|b| !b.skips_dedup());
        let counted = check.look_alike && (near_duplicate || !plain_bucket);
        if check.look_alike {
            let skips = self.skips.entry(camera.clone()).or_default();
            skips.retain(|t| {
                at.duration_since(*t)
                    .map_or(true, |since| since < DEDUP_SKIP_WINDOW)
            });
            let full = skips.len() >= DEDUP_SKIPS_PER_CAMERA;
            let drop = if near_duplicate {
                !passing.iter().any(|b| b.skips_dedup()) || full
            } else {
                !plain_bucket && full
            };
            if drop {
                METRICS.record_drop(Dropped::Dup);
                return Handled::Dropped(Dropped::Dup);
            }
            if near_duplicate {
                check.info.decided_by = DedupInfo::SKIPS_DEDUP.to_string();
            }
        }
        if let Some(reason) = self.check_free(&settings) {
            self.disable(reason, &settings);
            METRICS.record_drop(Dropped::Disk);
            return Handled::Dropped(Dropped::Disk);
        }
        record.record.version = RECORD_VERSION;
        record.record.matched = matched;
        record.record.buckets = passing.clone();
        record.record.dhash = dhash::hex(hash);
        record.record.dedup = Some(check.info);
        let rel = match self.write(&settings.dir, &mut record, &image) {
            Ok(rel) => rel,
            Err(layout::FrameWriteError::Io { error, .. }) if is_disk_full(&error) => {
                self.disable(format!("the disk is full ({error})"), &settings);
                METRICS.record_drop(Dropped::Disk);
                return Handled::Dropped(Dropped::Disk);
            }
            // The upload decoded for the dHash, so hardly ever: told as what it is, not as a
            // failed write.
            Err(layout::FrameWriteError::Decode(e)) => {
                self.note_error(&undecodable(&e));
                METRICS.record_drop(Dropped::Error);
                return Handled::Dropped(Dropped::Error);
            }
            // The drive went since the folder was last asked for.
            Err(layout::FrameWriteError::Io { .. }) if self.look(&settings) => {
                METRICS.record_drop(Dropped::Disk);
                return Handled::Dropped(Dropped::Disk);
            }
            Err(e) => {
                self.note_error(&format!(
                    "could not save a frame under {}: {e}; check that the folder exists and that \
                     the service's account can write to it",
                    settings.dir.display()
                ));
                METRICS.record_drop(Dropped::Error);
                return Handled::Dropped(Dropped::Error);
            }
        };
        for b in &passing {
            self.last.insert((camera.clone(), *b), at);
        }
        if counted {
            self.skips.entry(camera.clone()).or_default().push_back(at);
        }
        // A near duplicate saved for a skip bucket is no reference: its look-alike stays the one
        // remembered, so the skip does not extend the window.
        if !near_duplicate {
            let recent = self.recent.entry(camera).or_default();
            recent.push_back(Reference {
                at,
                hash,
                scene,
                thumb,
            });
            while recent.len() > DEDUP_KEEP {
                recent.pop_front();
            }
            self.cap_thumbs();
        }
        self.last_saved = Some(at);
        METRICS.record_frame(&passing);
        let over = settings.max_bytes > 0
            && self.usage.prunable_bytes
                > settings
                    .max_bytes
                    .saturating_add(self.slack(settings.max_bytes));
        if over {
            let due = self
                .last_prune
                .is_none_or(|t| t.elapsed() >= PRUNE_MIN_INTERVAL);
            if due {
                self.prune(&settings);
            }
        }
        self.publish();
        Handled::Saved {
            rel,
            buckets: passing,
        }
    }

    /// Cameras remembered (tests).
    #[cfg(test)]
    fn cameras(&self) -> usize {
        debug_assert!(
            self.last.keys().all(|(c, _)| self.seen.contains_key(c))
                && self.recent.keys().all(|c| self.seen.contains_key(c))
                && self.skips.keys().all(|c| self.seen.contains_key(c))
        );
        self.seen.len()
    }

    /// `camera` sent a frame at `at`: remember it, forget cameras idle past [`CAMERA_IDLE`]
    /// (checked every [`SWEEP_INTERVAL`]) and, for a new camera past [`MAX_CAMERAS`], the one
    /// silent the longest.
    fn note_camera(&mut self, camera: &str, at: SystemTime, settings: &CollectSettings) {
        // A clock set back sweeps too (and restarts the interval from there).
        let sweep_due = self.swept.is_none_or(|t| {
            at.duration_since(t)
                .map_or(true, |since| since >= SWEEP_INTERVAL)
        });
        if sweep_due {
            self.swept = Some(at);
            let idle = idle_after(settings);
            let stale: Vec<String> = self
                .seen
                .iter()
                .filter(|(c, t)| {
                    c.as_str() != camera && at.duration_since(**t).is_ok_and(|since| since >= idle)
                })
                .map(|(c, _)| c.clone())
                .collect();
            if !stale.is_empty() {
                debug!(
                    cameras = stale.len(),
                    "dataset collector: forgetting idle cameras"
                );
                self.forget(&stale);
            }
        }
        if !self.seen.contains_key(camera)
            && self.seen.len() >= MAX_CAMERAS
            && let Some(oldest) = self
                .seen
                .iter()
                .min_by_key(|(_, t)| **t)
                .map(|(c, _)| c.clone())
        {
            self.forget(std::slice::from_ref(&oldest));
        }
        self.seen.insert(camera.to_string(), at);
    }

    /// Bytes of the reference thumbnails held, all cameras.
    fn thumb_bytes(&self) -> usize {
        self.recent
            .values()
            .flatten()
            .filter_map(|r| r.thumb.as_ref())
            .map(Thumb::heap_bytes)
            .sum()
    }

    /// Drop the oldest thumbnails (any camera) until they fit in `thumb_cap`.
    fn cap_thumbs(&mut self) {
        let mut total = self.thumb_bytes();
        while total > self.thumb_cap {
            let oldest = self
                .recent
                .values_mut()
                .flat_map(|q| q.iter_mut())
                .filter(|r| r.thumb.is_some())
                .min_by_key(|r| r.at);
            let Some(r) = oldest else {
                break;
            };
            total = total.saturating_sub(r.thumb.take().map_or(0, |t| t.heap_bytes()));
        }
    }

    /// Drop everything remembered of `cameras`.
    fn forget(&mut self, cameras: &[String]) {
        let gone: std::collections::HashSet<&str> = cameras.iter().map(String::as_str).collect();
        self.last.retain(|(c, _), _| !gone.contains(c.as_str()));
        for c in cameras {
            self.recent.remove(c);
            self.skips.remove(c);
            self.seen.remove(c);
        }
    }

    /// The low-space warning when free space should be checked now and is low.
    fn check_free(&mut self, settings: &CollectSettings) -> Option<String> {
        let now = Instant::now();
        if self
            .free_checked
            .is_some_and(|t| now.saturating_duration_since(t) < FREE_CHECK_INTERVAL)
        {
            return None;
        }
        self.free_checked = Some(now);
        let free = (self.free_probe)(&settings.dir)?;
        crate::retention::low_space_message(&settings.dir, free, crate::retention::MIN_FREE_MB)
    }

    /// Image, sidecar, index line through [`layout::write_frame`] (each atomic; a frame is
    /// complete or absent), in the day folder and with the stem of the configured zone; then the
    /// summary and the usage count it. Returns the image path relative to `dir`.
    fn write(
        &mut self,
        dir: &Path,
        frame: &mut super::Draft,
        image: &[u8],
    ) -> Result<String, layout::FrameWriteError> {
        #[cfg(test)]
        if let Some(kind) = self.fail_writes {
            return Err(layout::FrameWriteError::Io {
                step: layout::FrameStep::Image,
                error: std::io::Error::from(kind),
            });
        }
        #[cfg(test)]
        if self.fail_decode {
            return Err(layout::FrameWriteError::Decode(anyhow::anyhow!(
                "test: not an image"
            )));
        }
        // Day folder and stem in the configured zone as of this write (a zone change takes effect
        // with the next frame); the sidecar's `timestamp` stays UTC.
        let zone = crate::clock::zone();
        #[cfg(test)]
        let zone = self.zone.unwrap_or(zone);
        let r = &mut frame.record;
        let date = layout::day_folder(zone, frame.at);
        let stem = format!(
            "{}_{}",
            zone.frame_stamp(frame.at),
            layout::safe_id(&r.request_id)
        );
        let rel = layout::Rel {
            scene: r.scene.clone(),
            camera: r.camera.clone(),
            date: date.clone(),
            stem: stem.clone(),
        };
        let day = dir.join(&rel.scene).join(&rel.camera).join(&date);
        #[cfg(test)]
        layout::fail_frames_at(self.fail_index.map(|kind| (layout::FrameStep::Index, kind)));
        let written = layout::write_frame(&day, &stem, image, r);
        #[cfg(test)]
        layout::fail_frames_at(None);
        let (line, total) = written?;
        self.summary.add(&line, &date);
        self.indexes.appended(&day, &line);
        self.usage.prunable_bytes = self.usage.prunable_bytes.saturating_add(total);
        Ok(rel.jpg())
    }

    /// [`prune_slack`] with this store's floor.
    fn slack(&self, max_bytes: u64) -> u64 {
        (max_bytes / PRUNE_SLACK_DIVISOR).max(self.slack_floor)
    }

    /// What the store knows of `settings.dir` without walking it.
    fn pass_state(&self, settings: &CollectSettings) -> PassState {
        PassState {
            knows_dir: self.dir.as_deref() == Some(settings.dir.as_path()),
            prunable_bytes: self.usage.prunable_bytes,
            slack: self.slack(settings.max_bytes),
            oldest_prunable: self.oldest_prunable,
            incomplete: self.incomplete,
            since_pass: self.last_prune.map(|t| t.elapsed()),
        }
    }

    /// The retention tick: walk and apply the caps ([`Self::prune`]) only when [`pass_due`] says a
    /// cap may have work or the daily pass is due. True when it walked. A missing folder is not
    /// walked: with collection on it stops collection, with it off there is nothing to say.
    pub fn prune_if_due(&mut self, settings: &CollectSettings) -> bool {
        let missing = if settings.enabled {
            self.folder_missing(settings)
        } else {
            self.off_and_missing(settings)
        };
        if never_prunes(settings) {
            self.note_busy(&settings.dir, None);
        }
        if missing {
            return false;
        }
        let Some(why) = pass_due(settings, &self.pass_state(settings), SystemTime::now()) else {
            return false;
        };
        debug!(
            "dataset retention pass over {} ({why:?})",
            settings.dir.display()
        );
        self.prune(settings);
        true
    }

    /// Apply the age and size caps to `settings.dir` (a walk of the folder, unchanged day folders
    /// from the cache) and rescan when something went.
    pub fn prune(&mut self, settings: &CollectSettings) {
        let now = Instant::now();
        self.last_prune = Some(now);
        #[cfg(test)]
        {
            self.passes += 1;
        }
        let within = settings.max_bytes == 0 || self.usage.prunable_bytes <= settings.max_bytes;
        let trust = if self.incomplete && within {
            FULL_PASS_INTERVAL
        } else {
            DAY_CACHE_TRUST
        };
        if self
            .days_since
            .is_none_or(|t| now.saturating_duration_since(t) >= trust)
        {
            self.days.clear();
            self.days_since = Some(now);
        }
        let pass = crate::retention::prune_dataset_with(
            &settings.dir,
            settings.max_age_days,
            settings.max_bytes,
            &super::stop_requested,
            &mut self.days,
        );
        #[cfg(test)]
        self.reached(Moment::PassDone);
        // The drive went during the walk: what it counted is not the folder's.
        let missing = if settings.enabled {
            self.look(settings)
        } else {
            self.off_and_missing(settings)
        };
        if missing {
            return;
        }
        match &pass {
            // It counted and did only a part, and says nothing of the locks. The thread ends now.
            Ok(r) if r.stopped => return,
            Ok(r)
                if r.deleted > 0
                    || r.failed > 0
                    || r.repaired_days > 0
                    || self.dir.as_deref() != Some(&settings.dir) =>
            {
                // All of it anew: a frame another process wrote after the pass's walk is in none of
                // its figures. Days that look unchanged come from the walk's cache.
                self.read(&settings.dir);
            }
            Ok(r) => {
                self.usage = r.usage;
                self.oldest_prunable = r.oldest_prunable;
                self.incomplete = r.incomplete;
                self.publish();
            }
            Err(e) => self.note_error(&format!(
                "could not apply the size and age caps to {}: {e:#}",
                settings.dir.display()
            )),
        }
        if let Ok(r) = pass {
            self.note_busy(&settings.dir, r.busy);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
