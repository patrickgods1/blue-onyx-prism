//! The class inventory of a run's sources ([`inventory`]): boxes and frames per class and scene,
//! for the class picker and `train classes`.

use super::Source;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

/// Boxes per scene of a class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Default)]
pub struct SceneCounts {
    pub day: usize,
    pub night: usize,
    pub ir: usize,
    /// Frames without a scene tag.
    pub unknown: usize,
}

impl SceneCounts {
    /// The count of `scene` (a frame's tag): `day`, `night`, `ir`, anything else (or none) is
    /// `unknown`.
    pub fn slot_mut(&mut self, scene: Option<&str>) -> &mut usize {
        match scene {
            Some("day") => &mut self.day,
            Some("night") => &mut self.night,
            Some("ir") => &mut self.ir,
            _ => &mut self.unknown,
        }
    }
}

/// One class of the chosen datasets (the Train tab's class picker, `train classes`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ClassCount {
    pub name: String,
    pub boxes: usize,
    /// Frames with at least one box of it.
    pub frames: usize,
    pub by_scene: SceneCounts,
}

/// Every class of `sources` after `rename` (an empty target drops the label), listed classes
/// without a box included, by box count (most first) then name. Pure.
pub fn inventory(sources: &[Source], rename: &BTreeMap<String, String>) -> Vec<ClassCount> {
    let renamed = |c: &String| -> Option<String> {
        let n = rename.get(c).unwrap_or(c);
        (!n.is_empty()).then(|| n.clone())
    };
    fn slot<'a>(by: &'a mut BTreeMap<String, ClassCount>, n: &str) -> &'a mut ClassCount {
        by.entry(n.to_string()).or_insert_with(|| ClassCount {
            name: n.to_string(),
            boxes: 0,
            frames: 0,
            by_scene: SceneCounts::default(),
        })
    }
    let mut by: BTreeMap<String, ClassCount> = BTreeMap::new();
    for s in sources {
        for c in s.classes.iter().filter_map(renamed) {
            slot(&mut by, &c);
        }
        for f in &s.frames {
            let mut seen: BTreeSet<String> = BTreeSet::new();
            for b in &f.boxes {
                let Some(n) = renamed(&b.class) else { continue };
                let cc = slot(&mut by, &n);
                cc.boxes += 1;
                *cc.by_scene.slot_mut(f.scene.as_deref()) += 1;
                if seen.insert(n) {
                    cc.frames += 1;
                }
            }
        }
    }
    let mut v: Vec<ClassCount> = by.into_values().collect();
    v.sort_by(|a, b| b.boxes.cmp(&a.boxes).then_with(|| a.name.cmp(&b.name)));
    v
}
