//! What a run trains on, by its choices: the scenes ([`SceneFilter`]), a frame with a box of a
//! label the run does not train ([`Excluded`]) and a frame with ignore regions ([`IgnoreMode`]).

use serde::{Deserialize, Serialize};

/// Which frames a run trains on, by scene: any combination of day, night and IR. None or all
/// three = every frame (unknown scenes included). Serialized as its canonical string
/// ([`SceneFilter::as_str`]); every older spelling still parses. `night` alone is night only and
/// `ir` alone IR only (before scene sets both meant night + IR).
#[derive(Debug, Clone, Copy)]
pub struct SceneFilter {
    pub day: bool,
    pub night: bool,
    pub ir: bool,
}

impl Default for SceneFilter {
    fn default() -> Self {
        Self::ALL_SCENES
    }
}

impl SceneFilter {
    /// Every frame.
    pub const ALL_SCENES: SceneFilter = SceneFilter::new(true, true, true);
    pub const DAY: SceneFilter = SceneFilter::new(true, false, false);
    /// Night and IR frames (a night model).
    pub const NIGHT_IR: SceneFilter = SceneFilter::new(false, true, true);
    /// The page's checkboxes, in order.
    pub const CHOICES: [&'static str; 3] = ["day", "night", "ir"];
    /// The usual picks: a general, a day and a night model.
    pub const PRESETS: [SceneFilter; 3] = [Self::ALL_SCENES, Self::DAY, Self::NIGHT_IR];

    pub const fn new(day: bool, night: bool, ir: bool) -> Self {
        Self { day, night, ir }
    }

    /// No scene restriction (all three or none ticked).
    pub const fn is_all(self) -> bool {
        self.day == self.night && self.night == self.ir
    }

    /// A night model: night and / or IR, no day.
    pub const fn is_night(self) -> bool {
        !self.is_all() && !self.day && (self.night || self.ir)
    }

    /// The canonical spelling: `all`, `day`, `night`, `ir`, `day+night`, `day+ir`, `night+ir`.
    pub const fn as_str(self) -> &'static str {
        if self.is_all() {
            return "all";
        }
        match (self.day, self.night, self.ir) {
            (true, false, false) => "day",
            (false, true, false) => "night",
            (false, false, true) => "ir",
            (true, true, false) => "day+night",
            (true, false, true) => "day+ir",
            _ => "night+ir",
        }
    }

    /// The model-name prefix: `custom` (all), `day`, `night` (night + IR), `night-only`, `ir`,
    /// `day-night`, `day-ir`.
    pub const fn label(self) -> &'static str {
        if self.is_all() {
            return "custom";
        }
        match (self.day, self.night, self.ir) {
            (true, false, false) => "day",
            (false, true, false) => "night-only",
            (false, false, true) => "ir",
            (true, true, false) => "day-night",
            (true, false, true) => "day-ir",
            _ => "night",
        }
    }

    /// A human description (the page's preset list).
    pub const fn describe(self) -> &'static str {
        if self.is_all() {
            return "all frames (a general custom model)";
        }
        match (self.day, self.night, self.ir) {
            (true, false, false) => "day frames only",
            (false, true, false) => "night frames only (no IR)",
            (false, false, true) => "IR frames only",
            (true, true, false) => "day + night frames (no IR)",
            (true, false, true) => "day + IR frames",
            _ => "night + IR frames (a night model)",
        }
    }

    /// Parse scene names separated by `+`, `,` or spaces (`day`, `night`, `ir`, `all`), and the
    /// old spellings `night-ir` / `nightir`. Empty = all.
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        if matches!(s.as_str(), "night-ir" | "nightir") {
            return Some(Self::NIGHT_IR);
        }
        let mut f = Self::new(false, false, false);
        for t in s.split(|c: char| c == '+' || c == ',' || c.is_whitespace()) {
            match t {
                "" => {}
                "all" => f = Self::ALL_SCENES,
                "day" => f.day = true,
                "night" => f.night = true,
                "ir" => f.ir = true,
                _ => return None,
            }
        }
        Some(f.normalized())
    }

    /// All three ticked when none is (one spelling of "all").
    fn normalized(self) -> Self {
        if self.is_all() {
            Self::ALL_SCENES
        } else {
            self
        }
    }

    /// Whether a frame of `scene` (None = unknown) is in: everything for `all`, else only frames
    /// tagged with a chosen scene.
    pub fn keeps(self, scene: Option<&str>) -> bool {
        if self.is_all() {
            return true;
        }
        match scene {
            Some("day") => self.day,
            Some("night") => self.night,
            Some("ir") => self.ir,
            _ => false,
        }
    }
}

/// Equal by meaning: no scene ticked equals all three.
impl PartialEq for SceneFilter {
    fn eq(&self, other: &Self) -> bool {
        self.as_str() == other.as_str()
    }
}

impl Eq for SceneFilter {}

impl std::hash::Hash for SceneFilter {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.as_str().hash(h);
    }
}

impl std::fmt::Display for SceneFilter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for SceneFilter {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for SceneFilter {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        Self::parse(&s).ok_or_else(|| {
            serde::de::Error::custom(format!(
                "scene '{s}' is not all or a combination of day, night and ir"
            ))
        })
    }
}

/// What happens to a train / valid frame holding a box of a label the run does not train (not in
/// its classes, not dropped by an empty rename).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Excluded {
    /// The frame stays; the object is background (a frame left without a box is a negative).
    #[default]
    Background,
    /// The frame is left out, so a look-alike of a trained class is never taught as background.
    DropFrame,
}

impl Excluded {
    pub const fn as_str(self) -> &'static str {
        match self {
            Excluded::Background => "background",
            Excluded::DropFrame => "drop-frame",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "background" | "" => Some(Excluded::Background),
            "drop-frame" | "drop" => Some(Excluded::DropFrame),
            _ => None,
        }
    }
}

/// What happens to a train / valid frame with ignore regions ([`Frame::ignore`]: objects a reviewer
/// marked unsure or too small, or training boxes under the export's size floor). No trainer here
/// can leave a region out of its loss: either the object trains as background or the frame goes.
/// Held-out frames keep their regions as ignore regions in both modes.
///
/// [`Frame::ignore`]: super::Frame::ignore
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum IgnoreMode {
    /// The frame trains, its regions unlabelled (background), when it holds at least one box of the
    /// run's classes; a frame with nothing but regions is left out (an image whose only object is
    /// unlabelled would teach "nothing here" exactly where something is), and so is a frame of a
    /// camera day validated on (validation cannot ignore a region, and the day is validation's).
    /// Never a negative: such a frame shows a real object.
    #[default]
    Background,
    /// Every such frame is left out of train and valid (the behaviour of earlier versions): one
    /// unsure or tiny object takes its whole frame out of training.
    DropFrame,
}

impl IgnoreMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            IgnoreMode::Background => "background",
            IgnoreMode::DropFrame => "drop-frame",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().replace('_', "-").as_str() {
            "background" => Some(IgnoreMode::Background),
            "drop-frame" | "drop" => Some(IgnoreMode::DropFrame),
            _ => None,
        }
    }

    /// The default (not written in the config).
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}
