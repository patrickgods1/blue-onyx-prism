//! The `collect` config section (dataset collector, [`super`]): which buckets are kept, how
//! often per camera (the `empty` bucket has a second interval for night / IR frames, default
//! [`DEFAULT_EMPTY_NIGHT_INTERVAL_S`] or the day interval if that is shorter), the dedup distance
//! and the disk caps. Every field applies live. Pure data plus validation; [`CollectSettings`] is
//! the resolved form the workers carry in their live settings.

use super::Bucket;
use crate::image_stats::Scene;
use crate::sync::LockExt as _;
use serde::{Deserialize, Deserializer, Serialize};
use std::path::{Path, PathBuf};

/// Default total size cap of the dataset folder, in GB.
pub const DEFAULT_MAX_GB: f32 = 5.0;
/// Largest accepted `max_gb`.
pub const MAX_MAX_GB: f32 = 10_000.0;
/// Default age cap, in days.
pub const DEFAULT_MAX_AGE_DAYS: u32 = 90;
/// Largest accepted `max_age_days` (0 = keep forever).
pub const MAX_MAX_AGE_DAYS: u32 = 3650;
/// Default dHash Hamming distance at or below which a frame counts as a near duplicate.
pub const DEFAULT_DEDUP_HAMMING: u32 = 6;
/// Largest accepted `dedup_hamming` (of 64 bits; more would drop unrelated frames).
pub const MAX_DEDUP_HAMMING: u32 = 32;
/// Default `near_threshold.margin`.
pub const DEFAULT_NEAR_MARGIN: f32 = 0.1;
/// Largest accepted `near_threshold.margin`.
pub const MAX_NEAR_MARGIN: f32 = 0.5;
/// Largest accepted `per_camera_min_interval_s` (one week).
pub const MAX_INTERVAL_S: u32 = 7 * 24 * 3600;
/// Default `empty.night_interval` (when unset, and never longer than the day interval): Blue Iris
/// sends frames on motion only, so an empty night / IR frame means something moved that the model
/// did not detect (often an animal); keep more of them than the 600 s day interval allows.
pub const DEFAULT_EMPTY_NIGHT_INTERVAL_S: u32 = 120;
/// Which test drops a near duplicate (`collect.dedup_mode`, [`super::store`]). An unknown value
/// (a typo, or a mode of a later build) loads as [`DedupMode::Both`] with a warning instead of
/// failing the config: the `collect` section is lenient (unknown keys only warn,
/// [`unknown_keys`]), and `both` is the rule that drops less. Top-level enums such as `log_format`
/// stay parse errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum DedupMode {
    /// Dropped only when a kept frame of the same camera and scene in the window is within
    /// `dedup_hamming` dHash bits *and* the block test ([`super::blockdiff`],
    /// [`super::blockdiff::Params::COLLECTOR`]) finds no change against that same frame.
    #[default]
    Both,
    /// The dHash test alone (the rule before `both`).
    Dhash,
}

impl DedupMode {
    pub fn as_str(self) -> &'static str {
        match self {
            DedupMode::Both => "both",
            DedupMode::Dhash => "dhash",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "both" => Some(DedupMode::Both),
            "dhash" => Some(DedupMode::Dhash),
            _ => None,
        }
    }
}

impl<'de> Deserialize<'de> for DedupMode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        let mode = v.as_str().and_then(Self::parse);
        Ok(mode.unwrap_or_else(|| {
            tracing::warn!(
                "collect.dedup_mode: {v} is not one of \"both\", \"dhash\"; using \"both\" (a frame is \
                 dropped only when dHash and the block test agree)"
            );
            DedupMode::Both
        }))
    }
}

/// Folder name of the default dataset directory under the data root.
pub const DEFAULT_DIR_NAME: &str = "dataset";
/// Default review / training class list (`collect.classes`).
pub const DEFAULT_CLASSES: [&str; 14] = [
    "person",
    "car",
    "bicycle",
    "motorcycle",
    "truck",
    "dog",
    "cat",
    "raccoon",
    "opossum",
    "skunk",
    "fox",
    "deer",
    "squirrel",
    "bird",
];
/// Most classes in `collect.classes`.
pub const MAX_CLASSES: usize = 200;
/// Longest class name.
pub const MAX_CLASS_LEN: usize = 64;

/// [`DEFAULT_CLASSES`] as owned strings.
pub fn default_classes() -> Vec<String> {
    DEFAULT_CLASSES.iter().map(|c| (*c).to_string()).collect()
}

/// One bucket's settings.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BucketConfig {
    pub enabled: bool,
    /// Share of the matching frames kept (0..=1, sampled by request id).
    #[serde(serialize_with = "crate::config::thr::ser_clean")]
    pub rate: f32,
    /// At most one frame of this bucket per camera in this many seconds (0 = no limit).
    pub per_camera_min_interval_s: u32,
    /// `near_threshold` only: the band around the threshold (see [`super::decide`]).
    #[serde(
        skip_serializing_if = "Option::is_none",
        serialize_with = "crate::config::thr::ser_opt_clean"
    )]
    pub margin: Option<f32>,
    /// `empty` only: the per-camera interval for frames whose scene is `night` or `ir`
    /// (`night_interval` in the config; 0 = no limit). None (default, not written) =
    /// [`DEFAULT_EMPTY_NIGHT_INTERVAL_S`], or [`Self::per_camera_min_interval_s`] if that is
    /// shorter (see [`Self::night_interval`]).
    #[serde(rename = "night_interval", skip_serializing_if = "Option::is_none")]
    pub night_interval_s: Option<u32>,
}

impl BucketConfig {
    /// The interval for night / IR frames of `bucket`: the explicit `night_interval`, else for
    /// `empty` [`DEFAULT_EMPTY_NIGHT_INTERVAL_S`] capped at the day interval (a day interval of 0
    /// stays 0), else the day interval.
    pub fn night_interval(&self, bucket: Bucket) -> u32 {
        match (self.night_interval_s, bucket) {
            (Some(n), _) => n,
            (None, Bucket::Empty) => {
                DEFAULT_EMPTY_NIGHT_INTERVAL_S.min(self.per_camera_min_interval_s)
            }
            (None, _) => self.per_camera_min_interval_s,
        }
    }

    /// The per-camera interval for a frame of `bucket` whose scene is `scene`: the night one for
    /// night and IR ([`Scene::is_night`]).
    pub fn interval_for(&self, bucket: Bucket, scene: Scene) -> u32 {
        if scene.is_night() {
            self.night_interval(bucket)
        } else {
            self.per_camera_min_interval_s
        }
    }

    /// The default settings of `bucket`: every bucket on and fully sampled; `empty` at most one
    /// frame per camera per 10 min (night / IR: per 2 min, [`BucketConfig::night_interval`]),
    /// `positive` one per 30 s; `near_threshold` with a 0.1 band.
    pub fn default_for(bucket: Bucket) -> Self {
        Self {
            enabled: true,
            rate: 1.0,
            per_camera_min_interval_s: match bucket {
                Bucket::Empty => 600,
                Bucket::Positive => 30,
                _ => 0,
            },
            margin: (bucket == Bucket::NearThreshold).then_some(DEFAULT_NEAR_MARGIN),
            night_interval_s: None,
        }
    }
}

/// The settings of every bucket.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Buckets {
    pub positive: BucketConfig,
    pub empty: BucketConfig,
    pub suppressed: BucketConfig,
    pub verify_rejected: BucketConfig,
    pub verify_kept: BucketConfig,
    pub near_threshold: BucketConfig,
    pub disagreement: BucketConfig,
}

impl Default for Buckets {
    fn default() -> Self {
        Self {
            positive: BucketConfig::default_for(Bucket::Positive),
            empty: BucketConfig::default_for(Bucket::Empty),
            suppressed: BucketConfig::default_for(Bucket::Suppressed),
            verify_rejected: BucketConfig::default_for(Bucket::VerifyRejected),
            verify_kept: BucketConfig::default_for(Bucket::VerifyKept),
            near_threshold: BucketConfig::default_for(Bucket::NearThreshold),
            disagreement: BucketConfig::default_for(Bucket::Disagreement),
        }
    }
}

impl Buckets {
    pub fn get(&self, b: Bucket) -> &BucketConfig {
        match b {
            Bucket::Positive => &self.positive,
            Bucket::Empty => &self.empty,
            Bucket::Suppressed => &self.suppressed,
            Bucket::VerifyRejected => &self.verify_rejected,
            Bucket::VerifyKept => &self.verify_kept,
            Bucket::NearThreshold => &self.near_threshold,
            Bucket::Disagreement => &self.disagreement,
        }
    }

    pub fn get_mut(&mut self, b: Bucket) -> &mut BucketConfig {
        match b {
            Bucket::Positive => &mut self.positive,
            Bucket::Empty => &mut self.empty,
            Bucket::Suppressed => &mut self.suppressed,
            Bucket::VerifyRejected => &mut self.verify_rejected,
            Bucket::VerifyKept => &mut self.verify_kept,
            Bucket::NearThreshold => &mut self.near_threshold,
            Bucket::Disagreement => &mut self.disagreement,
        }
    }

    /// The `near_threshold` band.
    pub fn near_margin(&self) -> f32 {
        self.near_threshold.margin.unwrap_or(DEFAULT_NEAR_MARGIN)
    }
}

/// A bucket as written in the config: every field optional, missing ones take the bucket's
/// own default ([`BucketConfig::default_for`]), so `{"empty": {"enabled": false}}` keeps the
/// 600 s interval. An unknown key is ignored and named in a warning ([`unknown_keys`]).
#[derive(Deserialize, Default)]
struct RawBucket {
    enabled: Option<bool>,
    rate: Option<f32>,
    per_camera_min_interval_s: Option<u32>,
    margin: Option<f32>,
    night_interval: Option<u32>,
}

#[derive(Deserialize, Default)]
struct RawBuckets {
    positive: Option<RawBucket>,
    empty: Option<RawBucket>,
    suppressed: Option<RawBucket>,
    verify_rejected: Option<RawBucket>,
    verify_kept: Option<RawBucket>,
    near_threshold: Option<RawBucket>,
    disagreement: Option<RawBucket>,
}

fn fill(bucket: Bucket, raw: Option<RawBucket>) -> BucketConfig {
    let d = BucketConfig::default_for(bucket);
    let r = raw.unwrap_or_default();
    BucketConfig {
        enabled: r.enabled.unwrap_or(d.enabled),
        rate: r.rate.unwrap_or(d.rate),
        per_camera_min_interval_s: r
            .per_camera_min_interval_s
            .unwrap_or(d.per_camera_min_interval_s),
        // Kept as written (validation refuses a margin on another bucket).
        margin: r.margin.or(d.margin),
        // Likewise (validation refuses it on a bucket other than empty).
        night_interval_s: r.night_interval.or(d.night_interval_s),
    }
}

impl<'de> Deserialize<'de> for Buckets {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let r = RawBuckets::deserialize(d)?;
        Ok(Self {
            positive: fill(Bucket::Positive, r.positive),
            empty: fill(Bucket::Empty, r.empty),
            suppressed: fill(Bucket::Suppressed, r.suppressed),
            verify_rejected: fill(Bucket::VerifyRejected, r.verify_rejected),
            verify_kept: fill(Bucket::VerifyKept, r.verify_kept),
            near_threshold: fill(Bucket::NearThreshold, r.near_threshold),
            disagreement: fill(Bucket::Disagreement, r.disagreement),
        })
    }
}

/// `collect` in the config (see `docs/reference/config.md` and `docs/training/collect.md`). A key this version does not
/// know, here or in a bucket, is ignored and named once in a warning ([`unknown_keys`]): a
/// config written by a later version with a new `collect.*` setting still loads, and a typo
/// still shows in the log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, remote = "Self")]
pub struct CollectConfig {
    /// Save frames at all (default off).
    pub enabled: bool,
    /// Dataset folder; None = `<data root>/dataset`. Relative paths resolve against the data
    /// root.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dir: Option<PathBuf>,
    /// Folder the Review tab, its exports and the auto-labeler work on (an import saved
    /// elsewhere); None = the dataset folder. Relative paths resolve against the data root.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub review_dir: Option<PathBuf>,
    pub buckets: Buckets,
    /// Total size cap of the folder in GB; the oldest frames are deleted first.
    #[serde(serialize_with = "crate::config::thr::ser_clean")]
    pub max_gb: f32,
    /// Frames older than this many days are deleted (0 = keep forever).
    pub max_age_days: u32,
    /// dHash Hamming distance (of 64 bits) at or below which a frame of the same camera within
    /// the dedup window counts as a near duplicate and is dropped.
    pub dedup_hamming: u32,
    /// Which test drops a near duplicate ([`DedupMode`]): `both` (default) or `dhash`.
    pub dedup_mode: DedupMode,
    /// Classes of the Review tab and the label exports (YOLO class ids follow this order).
    pub classes: Vec<String>,
    /// Classes of `classes` the reviewer does not want (the Review tab's "don't want"): left out
    /// of the Review tab (pickers, shortcuts, their boxes), of the pre-fill and of auto-label
    /// runs, and their pending boxes rejected when a class becomes hidden
    /// ([`super::labels::bulk::Wanted`]); they stay in the list and keep their YOLO ids.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hidden_classes: Vec<String>,
    /// The size floor ([`super::labels::SizeFloor`], `{px, input}`): a training box whose short
    /// side at the model input `input` is under `px` pixels is exported as an ignore region, the
    /// dataset check judges by it, and the Refine tab's rule can hide (dismiss) pending proposals
    /// under it on unreviewed frames, and restore them. None (default, not written) = off: exports
    /// as before. Accepted and added labels never change for it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size_floor: Option<super::labels::SizeFloor>,
}

impl Serialize for CollectConfig {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        // The derived `remote = "Self"` serializer (an inherent function of the same name).
        Self::serialize(self, s)
    }
}

impl<'de> Deserialize<'de> for CollectConfig {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let v = serde_json::Value::deserialize(d)?;
        warn_unknown(&v);
        // The derived `remote = "Self"` deserializer (an inherent function of the same name).
        Self::deserialize(v).map_err(|e| serde::de::Error::custom(format!("collect: {e}")))
    }
}

/// The keys of the section as written (`v`, the `collect` object) that this version does not
/// know, as `collect.<key>` / `collect.buckets.<bucket>[.<key>]`, sorted. A key is known when a
/// fully set section ([`known_shape`]) serializes it, so a new field is known without a list to
/// keep.
pub fn unknown_keys(v: &serde_json::Value) -> Vec<String> {
    static KNOWN: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    let known = KNOWN.get_or_init(known_shape);
    let mut out = Vec::new();
    unknown_in(v, known, "collect", &mut out);
    out.sort();
    out
}

/// A section with every optional key set (each bucket with a margin and a night interval:
/// [`RawBucket`] reads them on every bucket, validation refuses them there).
fn known_shape() -> serde_json::Value {
    let mut c = CollectConfig {
        dir: Some("d".into()),
        review_dir: Some("r".into()),
        hidden_classes: vec![DEFAULT_CLASSES[0].to_string()],
        size_floor: Some(super::labels::SizeFloor {
            px: 10.0,
            input: 384,
        }),
        ..CollectConfig::default()
    };
    for b in Bucket::ALL {
        let bc = c.buckets.get_mut(b);
        bc.margin = Some(DEFAULT_NEAR_MARGIN);
        bc.night_interval_s = Some(DEFAULT_EMPTY_NIGHT_INTERVAL_S);
    }
    serde_json::to_value(&c).unwrap_or_default()
}

fn unknown_in(v: &serde_json::Value, known: &serde_json::Value, at: &str, out: &mut Vec<String>) {
    let (serde_json::Value::Object(m), serde_json::Value::Object(k)) = (v, known) else {
        return;
    };
    for (key, val) in m {
        let path = format!("{at}.{key}");
        match k.get(key) {
            Some(kv) => unknown_in(val, kv, &path, out),
            None => out.push(path),
        }
    }
}

/// Warn about the [`unknown_keys`] of `v`, each once per process (the config is parsed again
/// at every save and disk check).
fn warn_unknown(v: &serde_json::Value) {
    for key in first_seen(unknown_keys(v)) {
        tracing::warn!(
            "config: {key} is not a setting this version knows and is ignored: a typo (the \
             docs/reference/config.md lists every collect.* key), or a setting of a later version"
        );
    }
}

/// The keys of `keys` not returned by an earlier call.
fn first_seen(keys: Vec<String>) -> Vec<String> {
    use crate::sync::LockExt as _;
    static SEEN: std::sync::Mutex<std::collections::BTreeSet<String>> =
        std::sync::Mutex::new(std::collections::BTreeSet::new());
    if keys.is_empty() {
        return keys;
    }
    let mut seen = SEEN.lock_recover();
    keys.into_iter()
        .filter(|k| seen.insert(k.clone()))
        .collect()
}

impl Default for CollectConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            dir: None,
            review_dir: None,
            buckets: Buckets::default(),
            max_gb: DEFAULT_MAX_GB,
            max_age_days: DEFAULT_MAX_AGE_DAYS,
            dedup_hamming: DEFAULT_DEDUP_HAMMING,
            dedup_mode: DedupMode::Both,
            classes: default_classes(),
            hidden_classes: Vec::new(),
            size_floor: None,
        }
    }
}

impl CollectConfig {
    /// Serialized only when it differs from the default (old configs stay unchanged).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The dataset folder: `dir` resolved against `data_root`, or `<data_root>/dataset`.
    pub fn resolved_dir(&self, data_root: &Path) -> PathBuf {
        match self.dir.as_deref().filter(|d| !d.as_os_str().is_empty()) {
            Some(d) if d.is_absolute() => d.to_path_buf(),
            Some(d) => data_root.join(d),
            None => data_root.join(DEFAULT_DIR_NAME),
        }
    }

    /// The Review tab's folder: `review_dir` resolved against `data_root`, or the dataset
    /// folder ([`Self::resolved_dir`]).
    pub fn resolved_review_dir(&self, data_root: &Path) -> PathBuf {
        match self
            .review_dir
            .as_deref()
            .filter(|d| !d.as_os_str().is_empty())
        {
            Some(d) if d.is_absolute() => d.to_path_buf(),
            Some(d) => data_root.join(d),
            None => self.resolved_dir(data_root),
        }
    }

    /// Whether the dataset folder ([`Self::resolved_dir`]) may be made when it is not there.
    fn dir_absent(&self) -> Absent {
        match self.dir.as_deref().filter(|d| !d.as_os_str().is_empty()) {
            None => Absent::Make,
            Some(_) => Absent::MakeInParent,
        }
    }

    /// Why the folder under review `dir` cannot be used, in the Review page's words; None when it
    /// can ([`folder_problem`]). A folder that does not exist, an unmounted drive first of all,
    /// would otherwise look like an empty dataset. Only the dataset folder may be absent, by the
    /// rule the collector makes it by; a chosen `review_dir` must exist. The Review routes answer
    /// it as `folder_missing`; the dataset check refuses with it.
    pub fn review_folder_problem(&self, dir: &Path) -> Option<String> {
        review_folder_problem(dir, self.review_absent())
    }

    /// Whether the folder under review ([`Self::resolved_review_dir`]) may be absent.
    pub fn review_absent(&self) -> Absent {
        let chosen = self
            .review_dir
            .as_deref()
            .is_some_and(|d| !d.as_os_str().is_empty());
        if chosen {
            Absent::Never
        } else {
            self.dir_absent()
        }
    }

    /// `hidden_classes` without the names `classes` no longer lists (after a class list
    /// change), in the spelling of `classes`.
    pub fn prune_hidden(&mut self) {
        let classes = &self.classes;
        let mut kept: Vec<String> = Vec::new();
        for h in &self.hidden_classes {
            if let Some(c) = classes.iter().find(|c| c.eq_ignore_ascii_case(h.trim()))
                && !kept.iter().any(|k| k.eq_ignore_ascii_case(c))
            {
                kept.push(c.clone());
            }
        }
        self.hidden_classes = kept;
    }

    /// The size cap in bytes.
    pub fn max_bytes(&self) -> u64 {
        let b = f64::from(self.max_gb.max(0.0)) * 1024.0 * 1024.0 * 1024.0;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "validated to 0..=10000 GB, far below u64::MAX; non-negative by max(0)"
        )]
        let out = b.min(u64::MAX as f64) as u64;
        out
    }

    /// Ranges of every field; `data_root` resolves and checks `dir` like the other folder
    /// settings ([`crate::config::validate_dir_setting`]).
    pub fn validate(&self, data_root: &Path) -> anyhow::Result<()> {
        use anyhow::bail;
        if let Some(d) = &self.dir {
            crate::config::validate_dir_setting("collect.dir", &d.to_string_lossy(), data_root)?;
        }
        if let Some(d) = &self.review_dir {
            crate::config::validate_dir_setting(
                "collect.review_dir",
                &d.to_string_lossy(),
                data_root,
            )?;
        }
        if !(self.max_gb.is_finite() && self.max_gb > 0.0 && self.max_gb <= MAX_MAX_GB) {
            bail!(
                "collect.max_gb: must be above 0 and at most {MAX_MAX_GB}, got {}; the dataset \
                 needs a size cap (default {DEFAULT_MAX_GB})",
                self.max_gb
            );
        }
        crate::config::check_range(
            "collect.max_age_days",
            self.max_age_days,
            0,
            MAX_MAX_AGE_DAYS,
        )?;
        crate::config::check_range(
            "collect.dedup_hamming",
            self.dedup_hamming,
            0,
            MAX_DEDUP_HAMMING,
        )?;
        validate_classes(&self.classes)?;
        validate_hidden(&self.hidden_classes, &self.classes)?;
        if let Some(f) = &self.size_floor {
            f.validate("collect.size_floor")?;
        }
        for b in Bucket::ALL {
            let c = self.buckets.get(b);
            let field = format!("collect.buckets.{}", b.as_str());
            if !(c.rate.is_finite() && (0.0..=1.0).contains(&c.rate)) {
                bail!(
                    "{field}.rate: must be between 0 and 1 (the share of matching frames kept), \
                     got {}",
                    c.rate
                );
            }
            crate::config::check_range(
                &format!("{field}.per_camera_min_interval_s"),
                c.per_camera_min_interval_s,
                0,
                MAX_INTERVAL_S,
            )?;
            match (b, c.night_interval_s) {
                (Bucket::Empty, Some(n)) => crate::config::check_range(
                    &format!("{field}.night_interval"),
                    n,
                    0,
                    MAX_INTERVAL_S,
                )?,
                (Bucket::Empty, None) => {}
                (_, Some(_)) => {
                    bail!("{field}.night_interval: only empty has a night interval; remove it here")
                }
                (_, None) => {}
            }
            match (b, c.margin) {
                (Bucket::NearThreshold, Some(m)) => {
                    if !(m.is_finite() && m > 0.0 && m <= MAX_NEAR_MARGIN) {
                        bail!(
                            "{field}.margin: must be above 0 and at most {MAX_NEAR_MARGIN}, \
                             got {m}"
                        );
                    }
                }
                (Bucket::NearThreshold, None) => {}
                (_, Some(_)) => {
                    bail!("{field}.margin: only near_threshold has a margin; remove it here")
                }
                (_, None) => {}
            }
        }
        Ok(())
    }
}

/// `collect.classes`: 1 to [`MAX_CLASSES`] unique names of at most [`MAX_CLASS_LEN`]
/// characters, no control characters, no leading or trailing spaces.
pub fn validate_classes(classes: &[String]) -> anyhow::Result<()> {
    use anyhow::bail;
    if classes.is_empty() || classes.len() > MAX_CLASSES {
        bail!(
            "collect.classes: give 1 to {MAX_CLASSES} class names (the Dataset tab's class list), \
             got {}",
            classes.len()
        );
    }
    let mut seen = std::collections::BTreeSet::new();
    for c in classes {
        if c.is_empty()
            || c.chars().count() > MAX_CLASS_LEN
            || c.trim() != c
            || c.chars().any(char::is_control)
        {
            bail!(
                "collect.classes: '{}' is not a valid class name (1 to {MAX_CLASS_LEN} characters, \
                 no control characters, no leading or trailing spaces)",
                c.escape_debug()
            );
        }
        if !seen.insert(c.as_str()) {
            bail!("collect.classes: '{c}' is listed twice; class names must be unique");
        }
    }
    Ok(())
}

/// `collect.hidden_classes`: each a class of `classes` (case-insensitive), once.
pub fn validate_hidden(hidden: &[String], classes: &[String]) -> anyhow::Result<()> {
    use anyhow::bail;
    let mut seen = std::collections::BTreeSet::new();
    for h in hidden {
        if !classes.iter().any(|c| c.eq_ignore_ascii_case(h)) {
            bail!(
                "collect.hidden_classes: '{}' is not in collect.classes; only listed classes can \
                 be hidden",
                h.escape_debug()
            );
        }
        if !seen.insert(h.to_lowercase()) {
            bail!("collect.hidden_classes: '{h}' is listed twice");
        }
    }
    Ok(())
}

/// The resolved settings the workers carry ([`crate::worker::LiveSettings::collect`]) and the
/// collector thread applies per frame.
#[derive(Debug, Clone, PartialEq)]
pub struct CollectSettings {
    pub enabled: bool,
    /// Absolute dataset folder.
    pub dir: PathBuf,
    /// Whether `dir` may be made when it is not there.
    pub absent: Absent,
    pub buckets: Buckets,
    pub max_bytes: u64,
    pub max_age_days: u32,
    pub dedup_hamming: u32,
    pub dedup_mode: DedupMode,
}

impl Default for CollectSettings {
    fn default() -> Self {
        Self::from_config(&CollectConfig::default(), &crate::exe_dir())
    }
}

impl CollectSettings {
    pub fn from_config(c: &CollectConfig, data_root: &Path) -> Self {
        Self {
            enabled: c.enabled,
            dir: c.resolved_dir(data_root),
            absent: c.dir_absent(),
            buckets: c.buckets.clone(),
            max_bytes: c.max_bytes(),
            max_age_days: c.max_age_days,
            dedup_hamming: c.dedup_hamming,
            dedup_mode: c.dedup_mode,
        }
    }

    /// The settings of `config` (its `collect` section under its data root).
    pub fn for_config(config: &crate::config::Config) -> Self {
        Self::from_config(&config.collect, &config.data_root())
    }

    /// Why nothing can be collected into the dataset folder now, in plain words naming it; None
    /// when it is there or may be made ([`folder_problem`]).
    pub fn folder_problem(&self) -> Option<String> {
        dataset_folder_problem(&self.dir, self.absent)
    }

    /// Whether `dir`, the folder an import writes into, may be made: the dataset folder by its own
    /// rule, one chosen for that import when its parent is there.
    pub fn absent_at(&self, dir: &Path) -> Absent {
        if dir == self.dir {
            self.absent
        } else {
            Absent::MakeInParent
        }
    }

    /// Below-threshold detections are worth computing: collection and `near_threshold` on.
    pub fn wants_below_threshold(&self) -> bool {
        self.enabled && self.buckets.near_threshold.enabled
    }
}

/// What a dataset folder that is not there means.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Absent {
    /// The default folder: nothing was collected yet, and the first frame makes it.
    Make,
    /// A chosen `collect.dir`: the first frame makes it when its parent is there. A parent that is
    /// gone too is an unplugged drive.
    MakeInParent,
    /// A chosen `collect.review_dir`: it held a dataset when it was chosen, so it is missing.
    Never,
}

/// What this process knows of the chosen dataset folders it asked for ([`folder_problem`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Asked {
    /// It was there, or was reported missing: when it is not there, its drive is gone, whatever
    /// something else has made in the drive's place since. Only the folder itself ends that.
    Known,
    /// Not there, in a parent that is, and never known: it may be made, once
    /// ([`make_dataset_folder`]).
    New,
}

/// By folder, as configured. As many entries as folders were chosen while the process runs.
static ASKED: std::sync::Mutex<std::collections::BTreeMap<PathBuf, Asked>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Whether nothing at all is at `path`; a link whose target is gone is something. Asked without the `/`
/// or `/.` at its end, which would ask for the link's target.
fn nothing_at(path: &Path) -> bool {
    let path: PathBuf = path.components().collect();
    std::fs::symlink_metadata(path).is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
}

/// Why the dataset folder `dir` (`what` in the sentence) cannot be used now, None when it can: the
/// one rule for a missing drive, used by the collector, imports and everything that reads the
/// folder under review. Where it answers None for a folder that is not there, the folder may be
/// made, one level only ([`make_dataset_folder`]): never a folder in the place of a drive.
///
/// A parent that is there does not prove the drive is: another writer of the service (saved images,
/// say) can have made it again. So under [`Absent::MakeInParent`] a folder this process saw, or
/// reported missing, is never new again ([`Asked`]). A link whose target is gone is missing for every
/// `absent`: nothing can be made there.
pub fn folder_problem(what: &str, dir: &Path, absent: Absent) -> Option<String> {
    let there = std::fs::read_dir(dir);
    let known = || {
        if absent != Absent::Make {
            ASKED.lock_recover().insert(dir.to_path_buf(), Asked::Known);
        }
    };
    let Err(e) = there else {
        known();
        return None;
    };
    let gone = e.kind() == std::io::ErrorKind::NotFound;
    let nothing = gone && nothing_at(dir);
    let parent_there = dir.parent().is_some_and(Path::is_dir);
    let may_make = nothing
        && match absent {
            // The default folder has no history: it is made whenever it is not there, also when it was
            // a chosen one before.
            Absent::Make => {
                ASKED.lock_recover().remove(dir);
                true
            }
            Absent::MakeInParent => {
                parent_there
                    && *ASKED
                        .lock_recover()
                        .entry(dir.to_path_buf())
                        .or_insert(Asked::New)
                        == Asked::New
            }
            Absent::Never => false,
        };
    // Or made by another thread since it was looked for.
    if may_make || (gone && dir.is_dir()) {
        return None;
    }
    known();
    let why = match dir.parent() {
        _ if !gone => format!(" ({e})"),
        _ if !nothing => " (a link to a folder that is not there)".to_string(),
        Some(p) if absent == Absent::MakeInParent && !parent_there => {
            format!(" ({}, the folder above it, does not exist)", p.display())
        }
        _ => String::new(),
    };
    let new = if nothing && absent == Absent::MakeInParent {
        ", create this folder if it is new,"
    } else {
        ""
    };
    Some(format!(
        "{what} is not available: {}{why}; connect the drive{new} or choose another folder.",
        dir.display()
    ))
}

/// Make the dataset folder `dir` in a parent that is there ([`super::layout::create_folder`]); one
/// that exists is success. A folder [`folder_problem`] knows and that is not there is `NotFound`: its
/// drive went since the last look, and its parent may be one another writer made.
pub fn make_dataset_folder(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    // Never held over a disk access: a dead network drive would stop every page.
    let asked = ASKED.lock_recover().get(dir).copied();
    // Known and there: another thread made it since the look above.
    if asked == Some(Asked::Known) && !dir.is_dir() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::NotFound,
            "the dataset folder is gone",
        ));
    }
    super::layout::create_folder(dir)?;
    if asked == Some(Asked::New) {
        ASKED.lock_recover().insert(dir.to_path_buf(), Asked::Known);
    }
    Ok(())
}

/// [`folder_problem`] of a folder frames are written to, in the words of the collector and imports.
pub fn dataset_folder_problem(dir: &Path, absent: Absent) -> Option<String> {
    folder_problem("The dataset folder", dir, absent)
}

/// [`folder_problem`] of a folder whose labels are read, in the Review page's words.
pub fn review_folder_problem(dir: &Path, absent: Absent) -> Option<String> {
    folder_problem("The folder under review", dir, absent)
}

/// Point the Review tab at `dir` (`collect.review_dir` of `config`; None or the dataset folder
/// itself = the dataset folder) and check the section (`POST /v1/review/folder`, the
/// auto-label chain's folder switch).
pub fn set_review_dir(
    config: &mut crate::config::Config,
    dir: Option<PathBuf>,
) -> anyhow::Result<()> {
    let dataset = CollectSettings::for_config(config).dir;
    let same = |d: &Path| {
        let d = config.data_path(d);
        match (d.canonicalize(), dataset.canonicalize()) {
            (Ok(a), Ok(b)) => a == b,
            _ => d == dataset,
        }
    };
    let dir = dir.filter(|d| !d.as_os_str().is_empty() && !same(d));
    config.collect.review_dir = dir;
    config.collect.validate(&config.data_root())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// P1: one rule for a folder that is not there: the default may be made, a chosen one in a
    /// parent that is there, a chosen review folder never.
    #[test]
    fn a_missing_folder_is_told_from_one_still_to_be_made() {
        let root = std::env::temp_dir().join(format!("bop-absent-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let with = |dir: Option<PathBuf>, review: Option<PathBuf>| CollectConfig {
            dir,
            review_dir: review,
            ..CollectConfig::default()
        };
        let collect = |c: &CollectConfig| CollectSettings::from_config(c, &root).folder_problem();
        let review = |c: &CollectConfig| c.review_folder_problem(&c.resolved_review_dir(&root));
        let gone = root.join("drive/dataset");
        for (c, missing) in [
            (with(None, None), false),
            (with(Some(PathBuf::new()), Some(PathBuf::new())), false),
            (with(Some(root.join("new")), None), false),
            (with(Some("new".into()), None), false),
            (with(Some(gone.clone()), None), true),
        ] {
            assert_eq!(collect(&c).is_some(), missing, "{:?}", c.dir);
            assert_eq!(review(&c).is_some(), missing, "{:?}", c.dir);
        }
        let c = with(None, Some(root.join("other")));
        assert_eq!(collect(&c), None);
        assert!(
            review(&c)
                .unwrap()
                .starts_with("The folder under review is not available: ")
        );
        let p = collect(&with(Some(gone.clone()), None)).unwrap();
        assert_eq!(
            p,
            format!(
                "The dataset folder is not available: {} ({}, the folder above it, does not \
                 exist); connect the drive, create this folder if it is new, or choose another \
                 folder.",
                gone.display(),
                root.join("drive").display()
            )
        );
        // A file in its place is no folder.
        std::fs::write(root.join("new"), b"x").unwrap();
        assert!(collect(&with(Some(root.join("new")), None)).is_some());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Review round 1 of P1: something else that writes on the drive (saved images, say) makes the
    /// drive's folder again. A dataset folder this process saw, or said is missing, is then still
    /// missing; only the folder itself being there ends it. The default folder is made as ever.
    #[test]
    fn a_folder_that_was_there_is_never_taken_for_a_new_one() {
        let root = std::env::temp_dir().join(format!("bop-known-{}", uuid::Uuid::new_v4()));
        let drive = root.join("drive");
        std::fs::create_dir_all(&drive).unwrap();
        let ask = |dir: &Path| dataset_folder_problem(dir, Absent::MakeInParent);
        // Seen, then its drive went and the drive's folder was made again.
        let seen = drive.join("seen");
        std::fs::create_dir(&seen).unwrap();
        assert_eq!(ask(&seen), None);
        std::fs::remove_dir(&seen).unwrap();
        let p = ask(&seen).unwrap();
        assert!(p.contains(&seen.display().to_string()), "{p}");
        assert!(p.contains("create this folder if it is new"), "{p}");
        // Reported missing with its parent gone, never seen; the parent is made.
        let late = root.join("late/dataset");
        let p = ask(&late).unwrap();
        assert!(p.contains(&root.join("late").display().to_string()), "{p}");
        std::fs::create_dir(root.join("late")).unwrap();
        assert!(ask(&late).is_some());
        std::fs::create_dir(&late).unwrap();
        assert_eq!(ask(&late), None, "the folder itself ends it");
        // A new folder in a parent that is there may be made, however often it is asked for.
        let new = drive.join("new");
        for _ in 0..2 {
            assert_eq!(ask(&new), None);
        }
        // Once: made and gone again before anyone looked, it is not made a second time.
        make_dataset_folder(&new).unwrap();
        std::fs::remove_dir(&new).unwrap();
        assert!(make_dataset_folder(&new).is_err());
        assert!(!new.exists() && ask(&new).is_some());
        // The default folder is made again.
        let default = root.join("dataset");
        for _ in 0..2 {
            assert_eq!(dataset_folder_problem(&default, Absent::Make), None);
            make_dataset_folder(&default).unwrap();
            assert_eq!(dataset_folder_problem(&default, Absent::Make), None);
            // Also when it was named in the config before.
            assert_eq!(ask(&default), None);
            std::fs::remove_dir(&default).unwrap();
            assert!(make_dataset_folder(&default).is_err());
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Review round 2: a folder another thread makes between two looks is there, not gone and no link
    /// that leads nowhere, for the one that makes it too and for the one that only asks.
    #[test]
    fn a_folder_made_between_two_looks_is_there() {
        let root = std::env::temp_dir().join(format!("bop-twice-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        for i in 0..1000 {
            let dir = root.join(i.to_string());
            assert_eq!(dataset_folder_problem(&dir, Absent::MakeInParent), None);
            let start = std::sync::Barrier::new(9);
            std::thread::scope(|s| {
                for _ in 0..8 {
                    s.spawn(|| {
                        start.wait();
                        make_dataset_folder(&dir).unwrap();
                    });
                }
                start.wait();
                assert_eq!(dataset_folder_problem(&dir, Absent::MakeInParent), None);
            });
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Review round 1 of P1: a link whose target is gone (a dataset folder that links to a drive) is a
    /// missing folder whatever may be made there: nothing can be.
    #[cfg(unix)]
    #[test]
    fn a_link_to_a_folder_that_is_gone_is_a_missing_folder() {
        let root = std::env::temp_dir().join(format!("bop-link-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let target = root.join("drive");
        let link = root.join("dataset");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        for absent in [Absent::Make, Absent::MakeInParent, Absent::Never] {
            for link in [&link, &root.join("dataset/"), &root.join("dataset/.")] {
                let p = dataset_folder_problem(link, absent).unwrap();
                assert!(p.contains("a link to a folder"), "{}: {p}", link.display());
                assert!(!p.contains("create this folder"), "{p}");
            }
            std::fs::create_dir(&target).unwrap();
            assert_eq!(dataset_folder_problem(&link, absent), None, "{absent:?}");
            std::fs::remove_dir(&target).unwrap();
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn set_review_dir_keeps_another_folder_and_drops_the_dataset_folder() {
        let root = std::env::temp_dir().join(format!("bop-review-dir-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join(DEFAULT_DIR_NAME)).unwrap();
        let mut c = crate::config::Config {
            download_dir: Some(root.clone()),
            ..crate::config::Config::default()
        };
        let other = root.join("imports").join("a");
        set_review_dir(&mut c, Some(other.clone())).unwrap();
        assert_eq!(c.collect.review_dir, Some(other));
        set_review_dir(&mut c, Some(root.join(DEFAULT_DIR_NAME))).unwrap();
        assert_eq!(c.collect.review_dir, None, "the dataset folder itself");
        set_review_dir(&mut c, Some(DEFAULT_DIR_NAME.into())).unwrap();
        assert_eq!(c.collect.review_dir, None, "relative to the data root");
        set_review_dir(&mut c, Some("imports/b".into())).unwrap();
        assert_eq!(c.collect.review_dir, Some(PathBuf::from("imports/b")));
        set_review_dir(&mut c, Some(PathBuf::new())).unwrap();
        let _ = std::fs::remove_dir_all(&root);
        assert_eq!(c.collect.review_dir, None);
    }

    #[test]
    fn defaults() {
        let c = CollectConfig::default();
        assert!(!c.enabled);
        assert!(c.is_default());
        assert_eq!(c.max_gb, 5.0);
        assert_eq!(c.max_age_days, 90);
        assert_eq!(c.dedup_hamming, 6);
        assert_eq!(c.classes.len(), 14);
        assert_eq!(c.classes[7], "raccoon");
        assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
        assert_eq!(c.buckets.empty.night_interval_s, None);
        let e = Bucket::Empty;
        assert_eq!(c.buckets.empty.interval_for(e, Scene::Day), 600);
        assert_eq!(c.buckets.empty.interval_for(e, Scene::Night), 120);
        assert_eq!(c.buckets.empty.interval_for(e, Scene::Ir), 120);
        assert_eq!(c.buckets.positive.night_interval_s, None);
        assert_eq!(
            c.buckets
                .positive
                .interval_for(Bucket::Positive, Scene::Night),
            30
        );
        // Never stricter than the day interval.
        let mut b = c.buckets.empty.clone();
        b.per_camera_min_interval_s = 30;
        assert_eq!(b.interval_for(e, Scene::Night), 30);
        b.per_camera_min_interval_s = 0;
        assert_eq!(b.interval_for(e, Scene::Ir), 0);
        b.night_interval_s = Some(500);
        assert_eq!(
            b.interval_for(e, Scene::Ir),
            500,
            "an explicit value is kept"
        );
        assert!(
            !serde_json::to_string(&c)
                .unwrap()
                .contains("night_interval")
        );
        assert_eq!(c.buckets.near_margin(), 0.1);
        assert!(Bucket::ALL.iter().all(|b| c.buckets.get(*b).enabled));
        c.validate(Path::new("/data")).unwrap();
        assert_eq!(
            c.resolved_dir(Path::new("/data")),
            Path::new("/data").join("dataset")
        );
        assert_eq!(
            c.resolved_review_dir(Path::new("/data")),
            Path::new("/data").join("dataset")
        );
        let r = CollectConfig {
            review_dir: Some("imports/drive".into()),
            ..CollectConfig::default()
        };
        assert_eq!(
            r.resolved_review_dir(Path::new("/data")),
            Path::new("/data").join("imports/drive")
        );
        assert!(!r.is_default());
        assert!(
            !serde_json::to_string(&CollectConfig::default())
                .unwrap()
                .contains("review_dir")
        );
        assert_eq!(c.max_bytes(), 5 * 1024 * 1024 * 1024);
    }

    #[test]
    fn partial_buckets_keep_their_own_defaults() {
        let c: CollectConfig = serde_json::from_str(
            r#"{"enabled": true, "buckets": {"empty": {"enabled": false}, "near_threshold": {"margin": 0.05}}}"#,
        )
        .unwrap();
        assert!(c.enabled);
        assert!(!c.buckets.empty.enabled);
        assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
        assert_eq!(c.buckets.near_margin(), 0.05);
        assert_eq!(
            c.buckets.positive,
            BucketConfig::default_for(Bucket::Positive)
        );
        c.validate(Path::new("/data")).unwrap();
    }

    #[test]
    fn the_night_interval_parses_round_trips_and_is_checked() {
        let c: CollectConfig =
            serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": 0}}}"#).unwrap();
        assert_eq!(c.buckets.empty.night_interval_s, Some(0));
        assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
        assert_eq!(c.buckets.empty.interval_for(Bucket::Empty, Scene::Ir), 0);
        c.validate(Path::new("/data")).unwrap();
        let back: CollectConfig =
            serde_json::from_str(&serde_json::to_string(&c).unwrap()).unwrap();
        assert_eq!(back, c);
        let c: CollectConfig =
            serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": 30}}}"#).unwrap();
        assert!(
            serde_json::to_string(&c)
                .unwrap()
                .contains("\"night_interval\":30")
        );
        let none: CollectConfig = serde_json::from_str(r#"{"buckets": {"empty": {}}}"#).unwrap();
        assert_eq!(
            none.buckets.empty.night_interval_s, None,
            "absent = default"
        );
        let null: CollectConfig =
            serde_json::from_str(r#"{"buckets": {"empty": {"night_interval": null}}}"#).unwrap();
        assert_eq!(null.buckets.empty.night_interval_s, None);
        assert!(
            unknown_keys(&serde_json::json!({"buckets": {"empty": {"night_interval": 5}}}))
                .is_empty()
        );
        let mut bad = CollectConfig::default();
        bad.buckets.empty.night_interval_s = Some(MAX_INTERVAL_S + 1);
        assert!(
            bad.validate(Path::new("/data"))
                .unwrap_err()
                .to_string()
                .contains("collect.buckets.empty.night_interval")
        );
        let mut bad = CollectConfig::default();
        bad.buckets.positive.night_interval_s = Some(5);
        assert!(
            bad.validate(Path::new("/data"))
                .unwrap_err()
                .to_string()
                .contains("only empty has a night interval")
        );
    }

    #[test]
    fn round_trip_with_clean_numbers() {
        let mut c = CollectConfig {
            enabled: true,
            dir: Some("frames".into()),
            max_gb: 0.5,
            max_age_days: 30,
            dedup_hamming: 4,
            ..CollectConfig::default()
        };
        c.buckets.positive.rate = 0.3;
        c.buckets.near_threshold.margin = Some(0.15);
        let text = serde_json::to_string(&c).unwrap();
        assert!(text.contains("\"rate\":0.3,"), "{text}");
        assert!(text.contains("\"margin\":0.15"), "{text}");
        assert!(text.contains("\"max_gb\":0.5"), "{text}");
        let back: CollectConfig = serde_json::from_str(&text).unwrap();
        assert_eq!(back, c);
        assert_eq!(
            back.resolved_dir(Path::new("/data")),
            Path::new("/data").join("frames")
        );
    }

    #[test]
    fn validation_names_the_field() {
        let root = Path::new("/data");
        let bad = |edit: &dyn Fn(&mut CollectConfig), needle: &str| {
            let mut c = CollectConfig::default();
            edit(&mut c);
            let e = c.validate(root).unwrap_err().to_string();
            assert!(e.contains(needle), "{e} lacks {needle}");
        };
        bad(&|c| c.max_gb = 0.0, "collect.max_gb");
        bad(&|c| c.max_gb = f32::NAN, "collect.max_gb");
        bad(&|c| c.max_age_days = 5000, "collect.max_age_days");
        bad(&|c| c.dedup_hamming = 33, "collect.dedup_hamming");
        bad(
            &|c| c.buckets.empty.rate = 1.5,
            "collect.buckets.empty.rate",
        );
        bad(
            &|c| c.buckets.suppressed.per_camera_min_interval_s = MAX_INTERVAL_S + 1,
            "collect.buckets.suppressed.per_camera_min_interval_s",
        );
        bad(
            &|c| c.buckets.near_threshold.margin = Some(0.0),
            "collect.buckets.near_threshold.margin",
        );
        bad(
            &|c| c.buckets.positive.margin = Some(0.1),
            "only near_threshold has a margin",
        );
        bad(&|c| c.dir = Some("../x".into()), "collect.dir");
        bad(&|c| c.dir = Some("/etc/frames".into()), "system directory");
        bad(&|c| c.classes.clear(), "collect.classes");
        bad(&|c| c.classes.push("person".into()), "listed twice");
        bad(&|c| c.classes.push(" cow".into()), "not a valid class name");
        bad(&|c| c.classes.push("a\nb".into()), "not a valid class name");
        bad(
            &|c| c.hidden_classes = vec!["unicorn".into()],
            "collect.hidden_classes",
        );
        bad(
            &|c| c.hidden_classes = vec!["bird".into(), "Bird".into()],
            "listed twice",
        );
    }

    #[test]
    fn hidden_classes_are_listed_classes_and_pruned_with_them() {
        let mut c = CollectConfig {
            hidden_classes: vec!["BIRD".into(), "skunk".into()],
            ..CollectConfig::default()
        };
        c.validate(Path::new("/data")).unwrap();
        let text = serde_json::to_string(&c).unwrap();
        assert!(
            text.contains("\"hidden_classes\":[\"BIRD\",\"skunk\"]"),
            "{text}"
        );
        assert_eq!(serde_json::from_str::<CollectConfig>(&text).unwrap(), c);
        assert!(
            !serde_json::to_string(&CollectConfig::default())
                .unwrap()
                .contains("hidden_classes"),
            "not written when empty"
        );
        c.classes.retain(|x| x != "skunk");
        c.hidden_classes.push("bird".into());
        c.prune_hidden();
        assert_eq!(c.hidden_classes, ["bird"], "the list's spelling, once");
        c.validate(Path::new("/data")).unwrap();
    }

    #[test]
    fn config_round_trip_and_validation() {
        let mut c = crate::config::Config::default();
        assert!(
            !c.saved_text().unwrap().contains("collect"),
            "default not written"
        );
        c.collect.enabled = true;
        c.collect.buckets.empty.per_camera_min_interval_s = 300;
        c.collect.buckets.positive.rate = 0.25;
        let text = c.saved_text().unwrap();
        assert!(text.contains("\"collect\""), "{text}");
        let back: crate::config::Config = serde_json::from_str(&text).unwrap();
        assert_eq!(back, c);
        assert_eq!(back.saved_text().unwrap(), text);
        back.validate().unwrap();
        c.collect.dedup_hamming = 99;
        let e = c.validate().unwrap_err().to_string();
        assert!(e.contains("collect.dedup_hamming"), "{e}");
    }

    /// Every key of the section has a row in docs/reference/config.md (`| `collect.<key>` |`).
    #[test]
    fn config_reference_documents_every_collect_key() {
        let readme = include_str!("../../docs/reference/config.md");
        // serde's field list of the derived (`remote = "Self"`) deserializer, so keys written
        // only while set are covered too; it holds every key of a fully set section.
        let fields = crate::config::serde_fields(CollectConfig::deserialize);
        let serde_json::Value::Object(m) = known_shape() else {
            panic!("not an object")
        };
        for k in m.keys() {
            assert!(fields.contains(&k.as_str()), "{k} is not in {fields:?}");
        }
        assert!(fields.contains(&"size_floor") && fields.contains(&"review_dir"));
        assert!(readme.contains("| `collect` |"));
        let missing: Vec<&&str> = fields
            .iter()
            .filter(|k| !readme.contains(&format!("| `collect.{k}` |")))
            .collect();
        assert!(
            missing.is_empty(),
            "docs/reference/config.md lacks collect.{missing:?}"
        );
        for b in Bucket::ALL {
            assert!(
                readme.contains(&format!("`{}`", b.as_str())),
                "docs/reference/config.md lacks {b:?}"
            );
        }
    }

    #[test]
    fn unknown_keys_are_ignored_and_named() {
        let text = r#"{"enable": true, "max_gb": 2, "buckets": {"positives": {},
            "empty": {"interval": 5, "enabled": false}, "near_threshold": {"margin": 0.2}}}"#;
        let c: CollectConfig = serde_json::from_str(text).unwrap();
        assert!(!c.enabled, "the misspelt key changes nothing");
        assert_eq!(c.max_gb, 2.0);
        assert!(
            !c.buckets.empty.enabled,
            "known keys beside an unknown one still apply"
        );
        assert_eq!(c.buckets.empty.per_camera_min_interval_s, 600);
        assert_eq!(c.buckets.near_margin(), 0.2);
        let v: serde_json::Value = serde_json::from_str(text).unwrap();
        assert_eq!(
            unknown_keys(&v),
            [
                "collect.buckets.empty.interval",
                "collect.buckets.positives",
                "collect.enable"
            ]
        );
        // Every key a full section writes is known, a margin on any bucket included.
        let full = known_shape();
        assert!(unknown_keys(&full).is_empty());
        assert!(full["dir"].is_string() && full["hidden_classes"].is_array());
        assert!(
            unknown_keys(&serde_json::json!({"buckets": {"empty": {"margin": 0.1}}})).is_empty()
        );
        // A wrong type is still an error, naming the section.
        let e = serde_json::from_str::<CollectConfig>(r#"{"max_gb": "big"}"#)
            .unwrap_err()
            .to_string();
        assert!(e.starts_with("collect: "), "{e}");
    }

    #[test]
    fn a_config_with_a_new_collect_key_loads_and_keeps_the_known_ones() {
        let c: crate::config::Config = serde_json::from_str(
            r#"{"port": 4100, "collect": {"enabled": true, "later_setting": {"x": 1},
                "buckets": {"empty": {"rate": 0.5, "later_bucket_key": true}}}}"#,
        )
        .unwrap();
        assert_eq!(c.port, 4100);
        assert!(c.collect.enabled);
        assert_eq!(c.collect.buckets.empty.rate, 0.5);
        c.validate().unwrap();
        let text = c.saved_text().unwrap();
        assert!(!text.contains("later_"), "not written back: {text}");
    }

    #[test]
    fn the_size_floor_is_off_by_default_round_trips_and_is_bounded() {
        use super::super::labels::SizeFloor;
        let c = CollectConfig::default();
        assert_eq!(c.size_floor, None);
        assert!(
            !serde_json::to_string(&c).unwrap().contains("size_floor"),
            "not written while off: exports and configs of everyone else stay as they were"
        );
        let text = r#"{"size_floor": {"px": 10, "input": 384}}"#;
        let on: CollectConfig = serde_json::from_str(text).unwrap();
        assert_eq!(
            on.size_floor,
            Some(SizeFloor {
                px: 10.0,
                input: 384
            })
        );
        assert!(unknown_keys(&serde_json::from_str(text).unwrap()).is_empty());
        let back: CollectConfig =
            serde_json::from_str(&serde_json::to_string(&on).unwrap()).unwrap();
        assert_eq!(back, on);
        on.validate(Path::new("/data")).unwrap();
        // A key inside it this version does not know is named, not refused.
        let later = serde_json::json!({"size_floor": {"px": 10, "input": 384, "later": 1}});
        assert_eq!(unknown_keys(&later), ["collect.size_floor.later"]);
        assert!(serde_json::from_value::<CollectConfig>(later).is_ok());
        let bad = |px: f32, input: u32| {
            CollectConfig {
                size_floor: Some(SizeFloor { px, input }),
                ..CollectConfig::default()
            }
            .validate(Path::new("/data"))
            .map_err(|e| e.to_string())
        };
        for (px, input) in [(1.0, 64), (64.0, 4096), (8.5, 640)] {
            bad(px, input).unwrap();
        }
        for (px, input, key) in [
            (0.5, 384, "collect.size_floor.px"),
            (64.5, 384, "collect.size_floor.px"),
            (f32::NAN, 384, "collect.size_floor.px"),
            (10.0, 63, "collect.size_floor.input"),
            (10.0, 4097, "collect.size_floor.input"),
        ] {
            let e = bad(px, input).unwrap_err();
            assert!(e.contains(key), "{px} {input}: {e}");
        }
    }

    #[test]
    fn each_unknown_key_is_warned_once() {
        let k = |s: &str| vec![format!("collect.first-seen-test.{s}")];
        assert_eq!(first_seen(k("a")), k("a"));
        assert!(first_seen(k("a")).is_empty());
        assert_eq!(first_seen([k("a"), k("b")].concat()), k("b"));
        assert!(first_seen(Vec::new()).is_empty());
    }

    #[test]
    fn dedup_mode_reads_both_and_dhash_and_falls_back_to_both() {
        let read = |v: serde_json::Value| -> CollectConfig {
            serde_json::from_value(serde_json::json!({"dedup_mode": v})).unwrap()
        };
        assert_eq!(CollectConfig::default().dedup_mode, DedupMode::Both);
        assert_eq!(read("both".into()).dedup_mode, DedupMode::Both);
        assert_eq!(read("dhash".into()).dedup_mode, DedupMode::Dhash);
        // An unknown value (or type) does not fail the config: `both`, with a warning.
        assert_eq!(read("blocks".into()).dedup_mode, DedupMode::Both);
        assert_eq!(read(3.into()).dedup_mode, DedupMode::Both);
        for m in [DedupMode::Both, DedupMode::Dhash] {
            assert_eq!(DedupMode::parse(m.as_str()), Some(m));
            let c = CollectConfig {
                dedup_mode: m,
                ..CollectConfig::default()
            };
            let v = serde_json::to_value(&c).unwrap();
            assert_eq!(v["dedup_mode"], m.as_str());
            assert_eq!(
                serde_json::from_value::<CollectConfig>(v)
                    .unwrap()
                    .dedup_mode,
                m
            );
        }
        assert_eq!(DedupMode::parse("Both"), None);
    }
}
