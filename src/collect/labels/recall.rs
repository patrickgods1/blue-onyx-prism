//! Measured recall of the newest trained models on their held-out frames, as one pure table the
//! Review queue can steer by ([`Measured`]; built from `runs.json` by
//! [`crate::training::bench::measured_recall`], cached by the server's `review::steer`).
//!
//! Cells. Every cell holds integer counts: `gt` held-out objects of a class and `missed` of
//! them (not found at the benchmark's threshold, IoU 0.5), so sums are exact in any order. A
//! [`Slice`] is one run's cells over a set of held-out frames: per class, and per camera and
//! class, with the run itself ([`Run`]: its id, its model's classes and its renames).
//! [`Measured::scenes`] holds one slice per scene (`day` / `night` / `ir`; the frames of that
//! scene, with per-camera cells from `heldout:camscene:<scene>:<camera>`), each from the newest
//! run that trained on the scene; [`Measured::overall`] one over every held-out frame
//! (`heldout:all`, per-camera cells from `heldout:cam:<camera>`), only from a run that trained on
//! every scene (a scene-filtered model never trained on some of those frames).
//!
//! Classes. A review class is first mapped through the run's renames (`fox -> animal`: the model
//! learnt foxes as `animal`; renamed to nothing: [`InRun::Dropped`]), then found among the run's
//! model classes ([`InRun::Absent`] when it is not one: the model cannot detect it at all, which
//! is no miss rate but the most a class can need). Names compare in the benchmark's canonical
//! spelling ([`crate::benchmark::metrics::canonical_label`]: lowercase, `_` as a space, VOC
//! spellings as COCO's), else through [`crate::model::coco::same_class`] (a review class
//! `motorbike` finds the model's `motorcycle`). Cells are stored in that canonical spelling.
//!
//! Shrinkage. A cell of 3 objects says little, so a miss rate is shrunk toward its parent:
//! `m = (missed + PRIOR_GT * m_parent) / (gt + PRIOR_GT)`, an empirical-Bayes mean with a prior
//! worth [`PRIOR_GT`] objects. The chain ([`Measured::miss`]): the overall miss rate (every class
//! on every held-out frame; without an overall slice the scene's own), the scene's (every class
//! in the scene), the class in the scene, then the camera's class in the scene. A cell of a class
//! of the model with no objects is its parent's rate; one with many moves toward its own.
//! [`PRIOR_GT`] is the benchmark's [`MIN_CLASS_GT`] (20): with fewer objects one object moves a
//! class by more than 5 points, which is where the benchmark stops averaging a class and where a
//! cell starts to carry half of its own weight here.

use crate::benchmark::metrics::{ClassRecall, MIN_CLASS_GT, canonical_label};
use crate::model::coco::same_class;
use std::collections::BTreeMap;

/// Objects a shrinkage prior is worth, and the "well supported" rule: a class measured on fewer
/// held-out objects of a camera is not trusted on its own ([`CameraRecall::well_supported`]).
pub const PRIOR_GT: usize = MIN_CLASS_GT;

/// The scenes a [`Measured`] may hold a slice for: the dataset's scene folders.
pub use crate::collect::layout::SCENES;

/// Held-out objects of one class (or of every class) and how many of them were missed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Cell {
    pub gt: usize,
    pub missed: usize,
}

impl Cell {
    /// The cell of a benchmark recall cell (`missed` clamped to `gt`).
    pub fn of(c: &ClassRecall) -> Self {
        Self {
            gt: c.gt,
            missed: c.missed.min(c.gt),
        }
    }

    pub fn add(&mut self, o: Cell) {
        self.gt += o.gt;
        self.missed += o.missed;
    }

    /// `missed / gt`; None without objects.
    pub fn rate(self) -> Option<f64> {
        (self.gt > 0).then(|| self.missed as f64 / self.gt as f64)
    }

    /// The miss rate shrunk toward `parent` ([`PRIOR_GT`], see the module docs): `parent`
    /// itself without objects.
    pub fn shrunk(self, parent: f64) -> f64 {
        (self.missed as f64 + PRIOR_GT as f64 * parent) / (self.gt + PRIOR_GT) as f64
    }
}

/// The canonical spelling a class is stored and looked up in.
fn canon(class: &str) -> String {
    canonical_label(class)
}

/// One class under two spellings (see the module docs).
fn same(a: &str, b: &str) -> bool {
    canon(a) == canon(b) || same_class(a, b)
}

/// The cell of model class `class` in `classes` (zero when it has none).
fn lookup(classes: &BTreeMap<String, Cell>, class: &str) -> Cell {
    classes
        .get(&canon(class))
        .or_else(|| {
            classes
                .iter()
                .find(|(k, _)| same_class(k, class))
                .map(|(_, c)| c)
        })
        .copied()
        .unwrap_or_default()
}

/// Cells keyed by canonical class; cells of one class under two spellings add up.
fn class_map(cells: &[ClassRecall]) -> BTreeMap<String, Cell> {
    let mut m: BTreeMap<String, Cell> = BTreeMap::new();
    for c in cells.iter().filter(|c| c.gt > 0) {
        m.entry(canon(&c.class)).or_default().add(Cell::of(c));
    }
    m
}

/// The run a slice came from: what its model can detect.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Run {
    /// `RunRecord::id`.
    pub id: String,
    /// The model's classes (`TrainOutput::classes`, after the renames).
    pub classes: Vec<String>,
    /// The run's renames (`TrainRequest::rename`): review label -> the model's class; an empty
    /// target dropped the label.
    pub rename: BTreeMap<String, String>,
}

/// What a review class is to a run's model ([`Run::resolve`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InRun {
    /// A class of the model, `class` in the model's spelling; `renamed`: the run's renames made
    /// the review class into it (`fox` learnt as `animal`).
    Class { class: String, renamed: bool },
    /// The run renamed the review class to nothing: the model never learnt it.
    Dropped,
    /// Not a class of the model: it cannot detect it at all.
    Absent,
}

impl InRun {
    /// The model's class, when it has one.
    pub fn class(&self) -> Option<&str> {
        match self {
            InRun::Class { class, .. } => Some(class),
            _ => None,
        }
    }
}

impl Run {
    /// What review class `class` is to this run's model: through the renames, then among its
    /// classes (see the module docs).
    pub fn resolve(&self, class: &str) -> InRun {
        let (name, renamed) = match self.rename.iter().find(|(from, _)| same(from, class)) {
            Some((_, to)) if to.trim().is_empty() => return InRun::Dropped,
            Some((_, to)) => (to.trim(), true),
            None => (class, false),
        };
        match self.classes.iter().find(|c| same(c, name)) {
            Some(c) => InRun::Class {
                class: c.clone(),
                renamed,
            },
            None => InRun::Absent,
        }
    }
}

/// One run's cells over a set of held-out frames (a scene's, or all of them).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Slice {
    /// The run the cells came from.
    pub run: Run,
    /// Canonical class -> cell.
    pub classes: BTreeMap<String, Cell>,
    /// Camera -> canonical class -> cell, on the same frames.
    pub cameras: BTreeMap<String, BTreeMap<String, Cell>>,
}

impl Slice {
    /// The slice of `run`: its per-class cells and per-camera per-class cells (cells without
    /// objects are dropped).
    pub fn new<'a>(
        run: Run,
        classes: &[ClassRecall],
        cameras: impl IntoIterator<Item = (&'a str, &'a [ClassRecall])>,
    ) -> Self {
        let mut cams: BTreeMap<String, BTreeMap<String, Cell>> = BTreeMap::new();
        for (camera, cells) in cameras {
            let m = class_map(cells);
            if !m.is_empty() {
                let e = cams.entry(camera.to_string()).or_default();
                for (k, c) in m {
                    e.entry(k).or_default().add(c);
                }
            }
        }
        Self {
            run,
            classes: class_map(classes),
            cameras: cams,
        }
    }

    /// Every class together.
    pub fn total(&self) -> Cell {
        let mut t = Cell::default();
        for c in self.classes.values() {
            t.add(*c);
        }
        t
    }

    /// The cell of the model's class `class` (zero without objects; no rename applied: see
    /// [`Run::resolve`]).
    pub fn class(&self, class: &str) -> Cell {
        lookup(&self.classes, class)
    }

    /// The cell of the model's class `class` on `camera` (zero without objects).
    pub fn camera_class(&self, camera: &str, class: &str) -> Cell {
        self.cameras
            .get(camera)
            .map(|m| lookup(m, class))
            .unwrap_or_default()
    }

    fn is_empty(&self) -> bool {
        self.total().gt == 0
    }
}

/// The measured recall the Review queue steers by (see the module docs).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Measured {
    /// Scene (`day` / `night` / `ir`) -> the cells of the newest run that trained on it.
    pub scenes: BTreeMap<String, Slice>,
    /// The cells over every held-out frame, of the newest run that trained on every scene; None
    /// without such a run.
    pub overall: Option<Slice>,
}

/// A shrunk miss rate of a camera's class in a scene ([`Measured::miss`]), with the raw counts it
/// came from so a page can explain it.
#[derive(Debug, Clone, PartialEq)]
pub struct Miss {
    /// What the review class is to the scene's model. Not [`InRun::Class`]: `rate` is None and
    /// the class cells are zero (the model cannot find it: no rate, the most need).
    pub class: InRun,
    /// The shrunk miss rate, 0..=1; None when the model has no such class.
    pub rate: Option<f64>,
    /// The camera's class in the scene (raw; zero without held-out objects).
    pub cell: Cell,
    /// The class in the scene, every camera (raw).
    pub class_cell: Cell,
    /// Every class in the scene (raw).
    pub scene_cell: Cell,
    /// The run the scene's cells came from.
    pub run: String,
}

/// A camera's shrunk recall of one class over every held-out scene
/// ([`Measured::class_recall_on_camera`]).
#[derive(Debug, Clone, PartialEq)]
pub struct CameraRecall {
    /// What the review class is to the overall slice's model (as [`Miss::class`]).
    pub class: InRun,
    /// `1 - ` the shrunk miss rate, 0..=1; None when the model has no such class.
    pub recall: Option<f64>,
    /// The raw cell: the camera's held-out objects of the class and how many were missed.
    pub cell: Cell,
    /// The run it came from.
    pub run: String,
}

impl CameraRecall {
    /// A class of the model measured on at least [`PRIOR_GT`] held-out objects of the camera:
    /// enough to rank the camera's classes by it.
    pub fn well_supported(&self) -> bool {
        self.recall.is_some() && self.cell.gt >= PRIOR_GT
    }
}

impl Measured {
    /// Nothing measured.
    pub fn is_empty(&self) -> bool {
        self.scenes.values().all(Slice::is_empty)
            && self.overall.as_ref().is_none_or(Slice::is_empty)
    }

    /// The overall miss rate (every class on every held-out frame of the overall slice); None
    /// without one.
    pub fn overall_rate(&self) -> Option<f64> {
        self.overall.as_ref().and_then(|o| o.total().rate())
    }

    /// The shrunk miss rate of review class `class` on `camera` in `scene` (see the module docs):
    /// the camera's cell in the scene, shrunk toward the class in the scene, toward the scene,
    /// toward the overall rate (the scene's own without an overall slice). A class of the model
    /// without held-out objects (or a camera without any of them) gets its parent's rate; a class
    /// the model does not have gets none ([`Miss::class`]). None when the scene has no slice of
    /// its own (no run that trained on it measured it, or a frame without a scene): another
    /// scene's model never stands in.
    pub fn miss(&self, camera: &str, scene: &str, class: &str) -> Option<Miss> {
        let slice = self.scenes.get(scene).filter(|s| !s.is_empty())?;
        let total = slice.total();
        let root = self.overall_rate().or_else(|| total.rate())?;
        let resolved = slice.run.resolve(class);
        let (rate, cell, class_cell) = match resolved.class() {
            Some(c) => {
                let class_cell = slice.class(c);
                let cell = slice.camera_class(camera, c);
                let rate = cell.shrunk(class_cell.shrunk(total.shrunk(root)));
                (Some(rate), cell, class_cell)
            }
            None => (None, Cell::default(), Cell::default()),
        };
        Some(Miss {
            class: resolved,
            rate,
            cell,
            class_cell,
            scene_cell: total,
            run: slice.run.id.clone(),
        })
    }

    /// The shrunk recall of review class `class` on `camera` over every held-out scene (the
    /// overall slice): the camera's cell shrunk toward the class's, toward the overall rate. A
    /// camera without held-out objects of the class gets the class's; a class the model does not
    /// have gets none ([`CameraRecall::class`]). None without an overall slice; check
    /// [`CameraRecall::well_supported`] before ranking by it.
    pub fn class_recall_on_camera(&self, camera: &str, class: &str) -> Option<CameraRecall> {
        let o = self.overall.as_ref()?;
        let root = o.total().rate()?;
        let resolved = o.run.resolve(class);
        let (recall, cell) = match resolved.class() {
            Some(c) => {
                let cell = o.camera_class(camera, c);
                (Some(1.0 - cell.shrunk(o.class(c).shrunk(root))), cell)
            }
            None => (None, Cell::default()),
        };
        Some(CameraRecall {
            class: resolved,
            recall,
            cell,
            run: o.run.id.clone(),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests;
