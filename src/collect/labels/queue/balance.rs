//! What `balance=` weighs a frame by: the reviewed frames counted per class, scene and camera
//! ([`BalanceTally`]), and how much a frame's own values lack against the most reviewed ones
//! ([`BalanceNeed`]). Pure integer math, shared by the walk and the review index.

use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// What `balance=` puts first ([`super::Filters::balance`]): frames of the classes, scenes and cameras
/// the fewest reviewed frames have, so the next reviews even out the dataset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Balance {
    pub class: bool,
    pub scene: bool,
    pub camera: bool,
}

impl Balance {
    /// Every dimension.
    pub const ALL: Self = Self {
        class: true,
        scene: true,
        camera: true,
    };

    /// From a comma list of `class`, `scene` and `camera` (empty items ignored): None when it names
    /// none. An unknown item is an error naming it.
    pub fn parse(s: &str) -> Result<Option<Self>, String> {
        let mut b = Self::default();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part {
                "class" => b.class = true,
                "scene" => b.scene = true,
                "camera" => b.camera = true,
                other => {
                    return Err(format!(
                        "balance: '{}' is not class, scene or camera",
                        other.escape_debug()
                    ));
                }
            }
        }
        Ok((b != Self::default()).then_some(b))
    }
}

/// The most a dimension of [`Balance`] adds to [`BalanceNeed::score`]: a value with no reviewed
/// frame while another has some.
pub const BALANCE_NEED_MAX: u32 = 1000;

/// How much `n` reviewed frames lack against `most`, the most any value of the dimension has:
/// [`BALANCE_NEED_MAX`] x (1 - n / most), rounded down; 0 when nothing is reviewed (every value
/// is as rare as the others).
pub(super) fn lack(n: u64, most: u64) -> u32 {
    if most == 0 {
        return 0;
    }
    let short = most - n.min(most);
    u32::try_from(short * u64::from(BALANCE_NEED_MAX) / most).unwrap_or(BALANCE_NEED_MAX)
}

/// Reviewed frames per class, scene and camera: what [`super::Filters::balance`] weighs a frame against.
/// Over the frames [`super::Counts`] counts (the filters keep them, status and auto filters aside).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct BalanceTally {
    /// Reviewed frames with a training box of each wanted class (the class list's spelling).
    pub classes: BTreeMap<String, u64>,
    /// Reviewed frames with no training box of a wanted class: the negatives.
    pub empty: u64,
    pub scenes: BTreeMap<String, u64>,
    pub cameras: BTreeMap<String, u64>,
    /// Per camera, per wanted class: the reviewed frames a model or auto-labeler proposed the class
    /// on ([`super::proposed_labels`]), and how many of them kept it as a training box. A rejected
    /// proposal adds nothing to [`Self::classes`], so without this a camera that keeps proposing a
    /// false rare class would keep its frames first ([`Self::class_need`]).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub precision: BTreeMap<String, BTreeMap<String, Kept>>,
}

/// Reviewed frames on which a class was proposed, and those that kept it ([`BalanceTally::precision`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct Kept {
    pub kept: u64,
    pub proposed: u64,
}

impl Kept {
    /// Below 1: the class need is weighed by `(kept + 2) / (proposed + 2)`, which is 1 exactly with
    /// no proposal and with every proposal kept.
    fn lowers(self) -> bool {
        self.kept < self.proposed
    }
}

/// The class part of a frame's [`BalanceNeed`]: its wanted class whose need, weighed by how sure
/// the frame is of it, is the highest.
#[derive(Debug, Clone, PartialEq)]
pub(in crate::collect::labels) struct ClassNeed {
    /// What the class lacks ([`lack`]) x [`Self::confidence`] / 100, rounded down.
    pub need: u32,
    /// None: no wanted class on the frame, weighed as an empty frame.
    pub class: Option<String>,
    pub reviewed: u64,
    /// How sure the frame is of [`Self::class`], in hundredths (100 without a class).
    pub confidence: u8,
    /// The camera's proposals of [`Self::class`] when they lowered the need (some were not kept).
    pub kept: Option<Kept>,
}

impl BalanceTally {
    /// Add `n` reviewed frames of `scene` and `camera` whose training boxes have the wanted
    /// classes `classes`, on which a model or auto-labeler proposed the wanted classes `proposed`.
    pub(in crate::collect::labels) fn add(
        &mut self,
        n: u64,
        scene: &str,
        camera: &str,
        classes: &BTreeSet<String>,
        proposed: &BTreeSet<String>,
    ) {
        for c in classes {
            *self.classes.entry(c.clone()).or_default() += n;
        }
        if classes.is_empty() {
            self.empty += n;
        }
        *self.scenes.entry(scene.to_string()).or_default() += n;
        *self.cameras.entry(camera.to_string()).or_default() += n;
        if !proposed.is_empty() {
            let of = self.precision.entry(camera.to_string()).or_default();
            for c in proposed {
                let k = of.entry(c.clone()).or_default();
                k.proposed += n;
                if classes.contains(c) {
                    k.kept += n;
                }
            }
        }
    }

    pub(super) fn merge(&mut self, other: Self) {
        let Self {
            classes,
            empty,
            scenes,
            cameras,
            precision,
        } = other;
        for (k, n) in classes {
            *self.classes.entry(k).or_default() += n;
        }
        self.empty += empty;
        for (k, n) in scenes {
            *self.scenes.entry(k).or_default() += n;
        }
        for (k, n) in cameras {
            *self.cameras.entry(k).or_default() += n;
        }
        for (camera, of) in precision {
            let mine = self.precision.entry(camera).or_default();
            for (c, k) in of {
                let m = mine.entry(c).or_default();
                m.kept += k.kept;
                m.proposed += k.proposed;
            }
        }
    }

    /// The proposals of `class` on `camera`'s reviewed frames (none: zero both).
    fn kept(&self, camera: &str, class: &str) -> Kept {
        self.precision
            .get(camera)
            .and_then(|of| of.get(class))
            .copied()
            .unwrap_or_default()
    }

    /// The class part for a frame of `camera` with the wanted classes `classes` (each with how
    /// sure the frame is of it, in hundredths): the class whose need ([`lack`]) x confidence x the
    /// camera's kept share of its proposals is the highest, so a likely box of a rare class comes
    /// before an unlikely one (a review of a false box adds nothing to the class), and a camera
    /// whose proposals of the class were rejected stops putting its frames first; on a tie the one
    /// with fewer reviewed frames, then the first by name. The kept share is
    /// `(kept + 2) / (proposed + 2)` ([`Self::precision`]): 1 with no proposal reviewed, so a
    /// camera starts unweighed and a few rejects only lower it a little. Integer math, rounded
    /// down once. With no wanted class, the empty frames' count: the empty frames are a value of
    /// the class dimension, a dataset of reviewed cars and no negatives needs empty frames.
    pub(in crate::collect::labels) fn class_need(
        &self,
        classes: &BTreeMap<String, u8>,
        camera: &str,
    ) -> ClassNeed {
        let most = self
            .classes
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .max(self.empty);
        let mut best: Option<ClassNeed> = None;
        for (c, &sure) in classes {
            let sure = sure.min(100);
            let reviewed = self.classes.get(c).copied().unwrap_or(0);
            let kept = self.kept(camera, c);
            let need = weighed_need(lack(reviewed, most), sure, kept);
            if best.as_ref().is_none_or(|b| {
                (need, std::cmp::Reverse(reviewed)) > (b.need, std::cmp::Reverse(b.reviewed))
            }) {
                best = Some(ClassNeed {
                    need,
                    class: Some(c.clone()),
                    reviewed,
                    confidence: sure,
                    kept: kept.lowers().then_some(kept),
                });
            }
        }
        best.unwrap_or_else(|| ClassNeed {
            need: lack(self.empty, most),
            class: None,
            reviewed: self.empty,
            confidence: 100,
            kept: None,
        })
    }

    /// The need and reviewed frames of `value` in `of` (scenes or cameras).
    fn value_need(of: &BTreeMap<String, u64>, value: &str) -> (u32, u64) {
        let most = of.values().copied().max().unwrap_or(0);
        let n = of.get(value).copied().unwrap_or(0);
        (lack(n, most), n)
    }

    pub(in crate::collect::labels) fn scene_need(&self, scene: &str) -> (u32, u64) {
        Self::value_need(&self.scenes, scene)
    }

    pub(in crate::collect::labels) fn camera_need(&self, camera: &str) -> (u32, u64) {
        Self::value_need(&self.cameras, camera)
    }

    /// The need of a frame of `scene` and `camera` with the class part `class` (Some when `by`
    /// balances classes): each dimension of `by` adds its need.
    pub(in crate::collect::labels) fn need(
        &self,
        by: Balance,
        class: Option<ClassNeed>,
        scene: &str,
        camera: &str,
    ) -> BalanceNeed {
        let class = class.filter(|_| by.class);
        let scene = by.scene.then(|| self.scene_need(scene));
        let camera = by.camera.then(|| self.camera_need(camera));
        BalanceNeed {
            score: class.as_ref().map_or(0, |c| c.need)
                + scene.map_or(0, |s| s.0)
                + camera.map_or(0, |c| c.0),
            class_reviewed: class.as_ref().map(|c| c.reviewed),
            class_score: class
                .as_ref()
                .filter(|c| c.class.is_some())
                .map(|c| f32::from(c.confidence) / 100.0),
            class_kept: class.as_ref().and_then(|c| c.kept).map(|k| k.kept),
            class_proposed: class.as_ref().and_then(|c| c.kept).map(|k| k.proposed),
            class: class.and_then(|c| c.class),
            scene_reviewed: scene.map(|s| s.1),
            camera_reviewed: camera.map(|c| c.1),
        }
    }
}

/// A class's `lack` x `sure` / 100 x `(kept + 2) / (proposed + 2)`, rounded down once: the class
/// part of [`BalanceTally::class_need`]. Exactly `lack x sure / 100` with no proposal or every
/// proposal kept.
pub(super) fn weighed_need(lack: u32, sure: u8, kept: Kept) -> u32 {
    let num = u128::from(lack) * u128::from(sure) * (u128::from(kept.kept) + 2);
    let den = 100 * (u128::from(kept.proposed) + 2);
    u32::try_from(num / den).unwrap_or(BALANCE_NEED_MAX)
}

/// Why `balance=` places a frame where it does ([`BalanceTally::need`]).
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct BalanceNeed {
    /// Higher first: per dimension balanced by, [`BALANCE_NEED_MAX`] x (1 - the frame's value's
    /// reviewed frames / the most reviewed value's), summed; the class's part also x how sure
    /// the frame is of the class ([`Self::class_score`]) and x the camera's kept share of the
    /// class's proposals ([`Self::class_kept`]).
    pub score: u32,
    /// Balancing classes: the frame's wanted class with the highest need x confidence
    /// ([`BalanceTally::class_need`]); absent with `class_reviewed` = the frame has no wanted class
    /// and counts as an empty frame.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// Reviewed frames of [`Self::class`] (of empty frames without one).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_reviewed: Option<u64>,
    /// How sure the frame is of [`Self::class`], 0..=1 in hundredths: the best score of its
    /// pending boxes of the class, 1 for a decided box ([`super::file_confidence`]), the best prediction
    /// without a label file.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_score: Option<f32>,
    /// Of the reviewed frames of the frame's camera on which a model or auto-labeler proposed
    /// [`Self::class`] ([`Self::class_proposed`]), those that kept it: both only when some were
    /// not kept, which lowered the class part by `(kept + 2) / (proposed + 2)`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_kept: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_proposed: Option<u64>,
    /// Reviewed frames of the frame's scene, balancing scenes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scene_reviewed: Option<u64>,
    /// Reviewed frames of the frame's camera, balancing cameras.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub camera_reviewed: Option<u64>,
}
