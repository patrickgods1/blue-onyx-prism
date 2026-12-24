//! Spot memory of fixed cameras, for labelers runs: the places a reviewer rejected again and again,
//! and the real objects a reviewer marked as parked.
//!
//! **Rejected spots** have no store of their own: they are read from the reviewer's decisions
//! ([`super::repeats::scan`]). A spot is at least [`REPEAT_MIN`] frames rejected at one place
//! ([`CameraMemory::rejections_at`]), within [`REJECTED_WINDOW_DAYS`] before the frame, with no
//! accepted box there (mixed spots are not spots). **Parked spots** live in
//! `<review folder>/spots/<camera>.json` ([`CameraSpots`]), because the history is capped and forgets;
//! `layout::day_dirs`, and so retention and the label walks, never go there (a scene folder is
//! the only way in). `moved_at` on that file ends the camera's past: every decision before it stops
//! counting ([`CameraMemory::new`]).
//!
//! IO here is the store ([`read`], [`update`], under its own lock, never held with the label write
//! lock, which is not reentrant) and [`Snapshot::take`]: a run reads once, at its start, because
//! [`super::repeats::history`] is invalidated by every label write the run makes. Only the service
//! writes the store. What a run does with a match is [`crate::training::autolabel::triage`]'s.

use super::repeats::{
    self, ACCEPT_SPOT_IOU, Decision, History, REJECT_SPOT_IOU, REPEAT_MIN, Spot, Verdict,
    same_object,
};
use super::{BoxState, LabelBox, iou, read_capped};
use crate::clock::Zone;
use crate::collect::layout;
use crate::sync::LockExt as _;
use anyhow::{Context, Result, bail};
use chrono::{DateTime, NaiveDate};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The folder of the store under the folder under review.
pub const SPOTS_DIR: &str = "spots";
/// Version of a store file.
pub const SPOTS_VERSION: u32 = 1;
/// Rejections older than this many days before a frame's date do not hide its boxes.
pub const REJECTED_WINDOW_DAYS: i64 = 30;
/// Days a folder date may be after "today" and still be in [`CameraMemory::rejected_spots`]'s
/// window: a day folder named before the `timezone` key is a UTC date, at most one day after the
/// date in a zone west of UTC.
pub const FOLDER_AHEAD_DAYS: i64 = 1;
/// The reason of a box a run accepted at a parked spot, kept as evidence.
pub const PARKED_REASON: &str = "parked_spot";
/// Most entries, live or retired, of one frame size in a store file.
pub const MAX_PARKED: usize = 500;
/// Largest store file read (bytes).
const MAX_FILE_BYTES: u64 = 1024 * 1024;

/// A real object a reviewer marked as parked.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Parked {
    pub label: String,
    /// `[x0, y0, x1, y1]` in pixels of the frame size the entry is filed under.
    pub bbox: [f32; 4],
    /// The date of the frame it was marked on (`YYYY-MM-DD`).
    pub from: String,
    /// When it stopped counting (`YYYY-MM-DD`, the date in the configured zone).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retired: Option<String>,
}

/// One store file: a camera's parked spots per frame size, and when it last moved.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraSpots {
    pub version: u32,
    /// When the camera moved (RFC 3339, UTC): nothing seen before it counts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moved_at: Option<String>,
    /// `<width>x<height>` -> entries.
    #[serde(default)]
    pub parked: BTreeMap<String, Vec<Parked>>,
}

impl Default for CameraSpots {
    fn default() -> Self {
        Self {
            version: SPOTS_VERSION,
            moved_at: None,
            parked: BTreeMap::new(),
        }
    }
}

fn size_key(width: u32, height: u32) -> String {
    format!("{width}x{height}")
}

impl CameraSpots {
    /// The entries still counting for a `width` x `height` frame.
    fn live(&self, width: u32, height: u32) -> impl Iterator<Item = &Parked> {
        self.parked
            .get(&size_key(width, height))
            .into_iter()
            .flatten()
            .filter(|p| p.retired.is_none())
    }

    /// Entries still counting, every frame size.
    pub fn live_count(&self) -> usize {
        self.parked
            .values()
            .flatten()
            .filter(|p| p.retired.is_none())
            .count()
    }
}

fn store_path(dir: &Path, camera: &str) -> Result<PathBuf> {
    if !layout::camera_ok(camera) {
        bail!(
            "'{}' is not a camera name of the dataset",
            camera.escape_debug()
        );
    }
    Ok(dir.join(SPOTS_DIR).join(format!("{camera}.json")))
}

/// The store of `camera` under `dir`; empty when it has no file. A damaged file or one of a newer
/// version is an error: going on without it would forget a camera move, and a write would lose it.
pub fn read(dir: &Path, camera: &str) -> Result<CameraSpots> {
    let path = store_path(dir, camera)?;
    if !path
        .try_exists()
        .with_context(|| format!("reading {}", path.display()))?
    {
        return Ok(CameraSpots::default());
    }
    let bytes = read_capped(&path, MAX_FILE_BYTES)?;
    let spots: CameraSpots = serde_json::from_slice(&bytes).with_context(|| {
        format!(
            "{} is damaged; repair or delete it (deleting forgets this camera's parked spots)",
            path.display()
        )
    })?;
    if spots.version > SPOTS_VERSION {
        bail!(
            "{} has version {}, newer than this build understands ({SPOTS_VERSION}); update Blue \
             Onyx Prism",
            path.display(),
            spots.version
        );
    }
    Ok(spots)
}

/// Serializes the store's writes within the process. Never taken with the label write lock.
static STORE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Read-modify-write of `camera`'s store under its lock: `edit` gets the file, and the file is
/// written atomically when `edit` changed it.
pub fn update<T>(
    dir: &Path,
    camera: &str,
    edit: impl FnOnce(&mut CameraSpots) -> Result<T>,
) -> Result<T> {
    let _held = STORE_LOCK.lock_recover();
    let before = read(dir, camera)?;
    let mut spots = before.clone();
    let out = edit(&mut spots)?;
    if spots != before {
        let path = store_path(dir, camera)?;
        if let Some(parent) = path.parent() {
            // Only `spots/`, never the dataset folder: its drive may be gone.
            layout::create_folder(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut text = serde_json::to_vec_pretty(&spots)?;
        text.push(b'\n');
        layout::write_atomic(&path, &text)
            .with_context(|| format!("writing {}", path.display()))?;
    }
    Ok(out)
}

/// A place on one camera's frames of one size ([`add_parked`], [`retire`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Place<'a> {
    pub camera: &'a str,
    pub width: u32,
    pub height: u32,
    pub label: &'a str,
    pub bbox: [f32; 4],
}

/// Add a parked spot, marked on a frame of date `from`. Returns the entry and whether it is new: a
/// live entry of that label at IoU >= [`ACCEPT_SPOT_IOU`] is that spot already (and keeps its date).
pub fn add_parked(dir: &Path, at: &Place<'_>, from: &str) -> Result<(Parked, bool)> {
    update(dir, at.camera, |s| {
        let list = s.parked.entry(size_key(at.width, at.height)).or_default();
        let same = |p: &&Parked| {
            p.retired.is_none() && p.label == at.label && iou(&p.bbox, &at.bbox) >= ACCEPT_SPOT_IOU
        };
        if let Some(p) = list.iter().find(same) {
            return Ok((p.clone(), false));
        }
        if list.len() >= MAX_PARKED {
            bail!(
                "{} already has {MAX_PARKED} parked spots at this frame size; use Camera moved: \
                 forget spots on the Review tab, or delete old entries from its file",
                at.camera
            );
        }
        let p = Parked {
            label: at.label.to_string(),
            bbox: at.bbox,
            from: from.to_string(),
            retired: None,
        };
        list.push(p.clone());
        Ok((p, true))
    })
}

/// Retire the live parked spot closest to `at` (same label, IoU >= [`ACCEPT_SPOT_IOU`]) on date
/// `today`; false when there is none.
pub fn retire(dir: &Path, at: &Place<'_>, today: &str) -> Result<bool> {
    update(dir, at.camera, |s| {
        let list = s.parked.get_mut(&size_key(at.width, at.height));
        let closest = list.and_then(|l| {
            l.iter_mut()
                .filter(|p| p.retired.is_none() && p.label == at.label)
                .map(|p| (iou(&p.bbox, &at.bbox), p))
                .filter(|(v, _)| *v >= ACCEPT_SPOT_IOU)
                .max_by(|a, b| a.0.total_cmp(&b.0))
        });
        Ok(closest
            .map(|(_, p)| p.retired = Some(today.to_string()))
            .is_some())
    })
}

/// The camera moved at `now` (RFC 3339, UTC, stored as given): every live parked spot retires, on
/// the date of `now` in `zone`, and `moved_at` is set. Returns how many spots retired.
pub fn camera_moved(dir: &Path, camera: &str, now: &str, zone: Zone) -> Result<usize> {
    let today = DateTime::parse_from_rfc3339(now).map_or_else(
        |_| now.get(..10).unwrap_or(now).to_string(),
        |t| zone.display_date(t),
    );
    update(dir, camera, |s| {
        let mut n = 0;
        for p in s.parked.values_mut().flatten() {
            if p.retired.is_none() {
                p.retired = Some(today.clone());
                n += 1;
            }
        }
        s.moved_at = Some(now.to_string());
        Ok(n)
    })
}

fn parse_date(s: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(s, "%Y-%m-%d").ok()
}

/// Whether a frame `rel` was taken after `moved_at` (RFC 3339, UTC). A stem that gives the time
/// ([`crate::clock::parse_frame_stamp`]: `20261105T102030123Z_<id>`, or `-0800` / `p0530` for
/// frames named in the configured zone) is compared as an instant. Without one only the day folder
/// can say, and it may be a UTC date (folders named before the `timezone` key) or a date in
/// `zone`, so the frame is after the move only when its folder date is after both dates of
/// `moved_at`; otherwise it counts as before: a rejection of the old view must not hide boxes of
/// the new one. An unreadable `moved_at` puts every frame before it.
fn after_move(rel: &layout::Rel, moved_at: &str, zone: Zone) -> bool {
    let Ok(moved) = DateTime::parse_from_rfc3339(moved_at).map(|t| t.to_utc()) else {
        return false;
    };
    if let Some(taken) = crate::clock::parse_frame_stamp(&rel.stem) {
        return taken >= moved;
    }
    parse_date(&rel.date).is_some_and(|d| d > moved.date_naive() && d > zone.day(moved))
}

/// A rejected spot as the Review tab lists it ([`CameraMemory::rejected_spots`]).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RejectedSpot {
    pub label: String,
    pub bbox: [f32; 4],
    pub width: u32,
    pub height: u32,
    /// Frames rejected there, in the window.
    pub rejections: usize,
    /// The newest of them (`YYYY-MM-DD`).
    pub last: String,
}

/// One earlier decision, ready to match.
#[derive(Debug, Clone)]
struct Seen {
    frame: String,
    date: NaiveDate,
    verdict: Verdict,
    spot: Spot,
}

impl Seen {
    fn of(d: &Decision, camera: &str, moved_at: Option<&str>, zone: Zone) -> Option<Self> {
        let rel = layout::parse_rel(&d.frame)?;
        if moved_at.is_some_and(|m| !after_move(&rel, m, zone)) {
            return None;
        }
        Some(Self {
            frame: d.frame.clone(),
            date: parse_date(&rel.date)?,
            verdict: match d.state {
                BoxState::Accepted => Verdict::Accept,
                _ => Verdict::Reject(d.reject_reason.clone()),
            },
            spot: Spot {
                camera: camera.to_string(),
                label: d.label.clone(),
                bbox: d.bbox,
                width: d.width,
                height: d.height,
                min_iou: REJECT_SPOT_IOU,
            },
        })
    }

    fn accepted(&self) -> bool {
        self.verdict == Verdict::Accept
    }
}

/// What one camera's spots are at a point in time: pure, so that a run holds it for its length.
#[derive(Debug, Clone, Default)]
pub struct CameraMemory {
    camera: String,
    store: CameraSpots,
    seen: Vec<Seen>,
}

impl CameraMemory {
    /// From `history` ([`repeats::scan`]) and the camera's store; decisions before
    /// [`CameraSpots::moved_at`] are left out, accepted ones with them. Frames without a time in
    /// their name are placed by their folder date in the process-wide zone ([`Self::in_zone`]).
    pub fn new(history: &History, store: CameraSpots) -> Self {
        Self::in_zone(history, store, crate::clock::zone())
    }

    /// [`Self::new`] with folder dates of frames without a time in their name read in `zone`.
    pub fn in_zone(history: &History, store: CameraSpots, zone: Zone) -> Self {
        let moved = store.moved_at.clone();
        let seen = history
            .decisions
            .iter()
            .filter_map(|d| Seen::of(d, &history.camera, moved.as_deref(), zone))
            .collect();
        Self {
            camera: history.camera.clone(),
            store,
            seen,
        }
    }

    pub fn store(&self) -> &CameraSpots {
        &self.store
    }

    /// The frames (other than `frame`, of its `width` x `height`) on which the reviewer rejected the
    /// place of `b`, a pending box ([`Spot::matches`] at [`REJECT_SPOT_IOU`]), when that makes it a
    /// spot, else 0. It takes at least [`REPEAT_MIN`] such frames, dated at most
    /// [`REJECTED_WINDOW_DAYS`] before `frame` and not after it. An accepted box there of the same
    /// object, of any date since a move, means something real comes here, so it is no spot. Frames
    /// are counted, not boxes: two boxes rejected on one frame are one look.
    pub fn rejections_at(&self, b: &LabelBox, frame: &str, width: u32, height: u32) -> usize {
        let Some(date) = layout::parse_rel(frame).and_then(|r| parse_date(&r.date)) else {
            return 0;
        };
        let mut frames = BTreeSet::new();
        for s in self.seen.iter().filter(|s| {
            s.frame != frame
                && (s.spot.width, s.spot.height) == (width, height)
                && s.spot.matches(b, &Verdict::Reject(None))
        }) {
            if s.accepted() {
                return 0;
            }
            let age = (date - s.date).num_days();
            if (0..=REJECTED_WINDOW_DAYS).contains(&age) {
                frames.insert(s.frame.as_str());
            }
        }
        if frames.len() >= REPEAT_MIN {
            frames.len()
        } else {
            0
        }
    }

    fn parked_spot(&self, p: &Parked, width: u32, height: u32, min_iou: f32) -> Spot {
        Spot {
            camera: self.camera.clone(),
            label: p.label.clone(),
            bbox: p.bbox,
            width,
            height,
            min_iou,
        }
    }

    /// The parked spot that takes `b`, a pending box of a `width` x `height` frame: the exact label
    /// at IoU >= [`ACCEPT_SPOT_IOU`] ([`Spot::matches`], [`Verdict::Accept`]).
    pub fn parked_at(&self, b: &LabelBox, width: u32, height: u32) -> Option<&Parked> {
        self.store.live(width, height).find(|p| {
            self.parked_spot(p, width, height, ACCEPT_SPOT_IOU)
                .matches(b, &Verdict::Accept)
        })
    }

    /// Whether a parked spot of the same object sits at `b`'s place, at the looser IoU of a rejected
    /// spot: a real object is known to be there, so `b` is not dismissed for the place.
    pub fn parked_near(&self, b: &LabelBox, width: u32, height: u32) -> bool {
        self.store.live(width, height).any(|p| {
            self.parked_spot(p, width, height, REJECT_SPOT_IOU)
                .matches(b, &Verdict::Reject(None))
        })
    }

    /// The camera's rejected spots as of `today` (the date in the configured zone), for the page:
    /// rejected decisions in the window grouped around the newest at a place, without mixed places
    /// and parked ones. A view of the same rule as [`Self::rejections_at`], which compares each new
    /// box with every decision. A folder date up to [`FOLDER_AHEAD_DAYS`] after `today` is in the
    /// window (a UTC folder of a frame taken this evening west of UTC).
    pub fn rejected_spots(&self, today: NaiveDate) -> Vec<RejectedSpot> {
        struct Group<'a> {
            seed: &'a Spot,
            last: NaiveDate,
            frames: BTreeSet<&'a str>,
        }
        let here = |a: &Spot, b: &Spot| {
            (a.width, a.height) == (b.width, b.height)
                && same_object(&a.label, &b.label)
                && iou(&a.bbox, &b.bbox) >= REJECT_SPOT_IOU
        };
        let mut rejected: Vec<&Seen> = self
            .seen
            .iter()
            .filter(|s| !s.accepted())
            .filter(|s| {
                (-FOLDER_AHEAD_DAYS..=REJECTED_WINDOW_DAYS).contains(&(today - s.date).num_days())
            })
            .collect();
        rejected.sort_by_key(|s| std::cmp::Reverse(s.date));
        let mut groups: Vec<Group<'_>> = Vec::new();
        for s in rejected {
            match groups.iter_mut().find(|g| here(g.seed, &s.spot)) {
                Some(g) => {
                    g.frames.insert(&s.frame);
                }
                None => groups.push(Group {
                    seed: &s.spot,
                    last: s.date,
                    frames: BTreeSet::from([s.frame.as_str()]),
                }),
            }
        }
        groups
            .into_iter()
            .filter(|g| g.frames.len() >= REPEAT_MIN)
            .filter(|g| {
                !self
                    .seen
                    .iter()
                    .any(|s| s.accepted() && here(g.seed, &s.spot))
            })
            .filter(|g| {
                !self.store.live(g.seed.width, g.seed.height).any(|p| {
                    same_object(&p.label, &g.seed.label)
                        && iou(&p.bbox, &g.seed.bbox) >= REJECT_SPOT_IOU
                })
            })
            .map(|g| RejectedSpot {
                label: g.seed.label.clone(),
                bbox: g.seed.bbox,
                width: g.seed.width,
                height: g.seed.height,
                rejections: g.frames.len(),
                last: g.last.format("%Y-%m-%d").to_string(),
            })
            .collect()
    }
}

/// The spots of a run: read once, at its start. A label write makes
/// [`repeats::history`] scan again, so a per-frame look would cost a scan per frame; and a run must
/// not learn from what it writes.
#[derive(Debug, Clone, Default)]
pub struct Snapshot {
    cameras: BTreeMap<String, CameraMemory>,
    /// Cameras whose store could not be read: they get no spots this run.
    pub warnings: Vec<String>,
}

impl Snapshot {
    /// The spots of every camera of `frames` under `dir`.
    pub fn take<'a>(dir: &Path, frames: impl Iterator<Item = &'a str>) -> Self {
        Self::take_with(
            frames,
            |camera| repeats::scan(dir, camera, repeats::HISTORY_CAP),
            |camera| read(dir, camera),
        )
    }

    fn take_with<'a>(
        frames: impl Iterator<Item = &'a str>,
        mut scan: impl FnMut(&str) -> History,
        mut store: impl FnMut(&str) -> Result<CameraSpots>,
    ) -> Self {
        let cameras: BTreeSet<String> = frames
            .filter_map(|f| layout::parse_rel(f).map(|r| r.camera))
            .collect();
        let mut out = Self::default();
        for camera in cameras {
            match store(&camera) {
                Ok(s) => {
                    let memory = CameraMemory::new(&scan(&camera), s);
                    out.cameras.insert(camera, memory);
                }
                Err(e) => out.warnings.push(format!(
                    "{camera}: no spot memory this run, its boxes all stay visible: {e:#}"
                )),
            }
        }
        out
    }

    /// The memory of `frame`'s camera.
    pub fn of(&self, frame: &str) -> Option<&CameraMemory> {
        self.cameras.get(&layout::parse_rel(frame)?.camera)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
