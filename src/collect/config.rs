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
pub(crate) fn nothing_at(path: &Path) -> bool {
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
mod tests;
