//! The class names: every label's one spelling ([`canonical_label`]), the scored classes
//! ([`CCTV_CLASSES`]), the groups and species that stand for others ([`CLASS_GROUPS`], [`SPECIES`],
//! [`WILDLIFE`]), and how a model's labels relate to the ground truth's ([`ClassMap`]; the rules are in the module
//! docs of [`super`]).

#[cfg(test)]
use super::GtBox;
use super::PredBox;
use std::collections::HashMap;

/// Classes the accuracy score is computed on (COCO spelling), when the model has them.
pub const CCTV_CLASSES: [&str; 10] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "dog",
    "cat",
    "bird",
    "horse",
];

/// Model labels that stand for several ground-truth classes. `animal` also takes every
/// [`WILDLIFE`] label (see [`ClassMap::gt_class`]).
pub const CLASS_GROUPS: [(&str, &[&str]); 2] = [
    ("vehicle", &["car", "truck", "bus"]),
    ("animal", &ANIMAL_GROUP),
];

/// The COCO animal classes a model's `animal` label stands for (MegaDetector's animal class
/// covers every animal, birds included).
pub const ANIMAL_GROUP: [&str; 10] = [
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
];

/// Fine-grained model labels that stand for one scored class: a label any of whose words
/// (split on spaces and hyphens) is listed counts as that class. ipcam-bird labels bird
/// species ("Blue Jay", "Eastern Screech-Owl", ...); "Purple Squirrel" matches nothing.
pub const SPECIES: [(&str, &[&str]); 1] = [(
    "bird",
    &[
        "bird",
        "blackbird",
        "bluebird",
        "bunting",
        "cardinal",
        "chickadee",
        "crow",
        "dove",
        "duck",
        "eagle",
        "falcon",
        "finch",
        "flicker",
        "goldfinch",
        "goose",
        "grackle",
        "gull",
        "hawk",
        "heron",
        "hummingbird",
        "jay",
        "junco",
        "kestrel",
        "magpie",
        "mockingbird",
        "nuthatch",
        "oriole",
        "owl",
        "parrot",
        "pigeon",
        "robin",
        "sparrow",
        "starling",
        "swallow",
        "tanager",
        "thrush",
        "towhee",
        "warbler",
        "woodpecker",
        "wren",
    ],
)];

/// The scored class a fine-grained label belongs to ([`SPECIES`]), if any.
pub fn species_class(label: &str) -> Option<&'static str> {
    let l = canonical_label(label);
    let words: Vec<&str> = l.split([' ', '-']).filter(|w| !w.is_empty()).collect();
    SPECIES
        .iter()
        .find(|(_, names)| words.iter().any(|w| names.contains(w)))
        .map(|(class, _)| *class)
}

/// Words of animal labels that are not COCO classes (camera-trap wildlife: CCT, ENA24, NACTI),
/// matched like [`SPECIES`]. A ground-truth box of one that the model cannot score is an
/// ignore region for the model's [`ANIMAL_CLASSES`] (see [`ClassMap::wildlife_ignore`]): a COCO
/// model that calls a raccoon a cat is neither right nor wrong, while a `person` box on it is
/// still a false positive.
pub const WILDLIFE: [&str; 40] = [
    "animal",
    "armadillo",
    "badger",
    "bear",
    "beaver",
    "boar",
    "bobcat",
    "chipmunk",
    "cottontail",
    "cougar",
    "coyote",
    "deer",
    "elk",
    "ermine",
    "fox",
    "groundhog",
    "hare",
    "jackrabbit",
    "javelina",
    "lion",
    "lynx",
    "marmot",
    "marten",
    "mink",
    "moose",
    "opossum",
    "otter",
    "peccary",
    "porcupine",
    "possum",
    "puma",
    "rabbit",
    "raccoon",
    "rodent",
    "skunk",
    "squirrel",
    "weasel",
    "wolf",
    "wolverine",
    "woodchuck",
];

/// COCO animal classes a detector may report for a [`WILDLIFE`] animal (`bear` too: a model
/// scored on bears is scored on bear ground truth and gets no regions for it).
pub const ANIMAL_CLASSES: [&str; 7] = ["dog", "cat", "bird", "horse", "sheep", "cow", "bear"];

/// `label` names a [`WILDLIFE`] animal (any of its words, split on spaces and hyphens; COCO's
/// `teddy bear` is not one). `bear` is listed so a COCO model without the `bear` class in its
/// scored set treats a black bear like other wildlife.
pub fn is_wildlife(label: &str) -> bool {
    let l = canonical_label(label);
    l != "teddy bear"
        && l.split([' ', '-'])
            .any(|w| !w.is_empty() && WILDLIFE.contains(&w))
}

/// Lowercase, trimmed, with VOC/YOLO spellings mapped to COCO's.
pub fn canonical_label(label: &str) -> String {
    let l = label.trim().to_ascii_lowercase().replace('_', " ");
    match l.as_str() {
        "motorbike" => "motorcycle",
        "aeroplane" => "airplane",
        "tvmonitor" | "tv monitor" => "tv",
        "sofa" => "couch",
        "diningtable" => "dining table",
        "pottedplant" => "potted plant",
        "pedestrian" | "people" => "person",
        "bike" => "bicycle",
        _ => return l,
    }
    .to_string()
}

/// How a model's labels relate to the scored ground-truth classes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ClassMap {
    /// Scored classes in the model's label space ("person", "vehicle", ...).
    pub classes: Vec<String>,
    /// Canonical ground-truth label -> scored class.
    gt: HashMap<String, String>,
    /// Canonical model label -> scored class.
    pred: HashMap<String, String>,
    /// The model has an `animal` group class: [`WILDLIFE`] ground truth is scored as `animal`.
    animal_group: bool,
}

impl ClassMap {
    /// The scored classes of a model with these labels (see the module docs).
    pub fn for_model(model_labels: &[String]) -> Self {
        let labels: Vec<String> = model_labels.iter().map(|l| canonical_label(l)).collect();
        let has = |c: &str| labels.iter().any(|l| l == c);
        let mut m = Self::default();
        for c in CCTV_CLASSES {
            if has(c) {
                m.classes.push(c.to_string());
                m.gt.insert(c.to_string(), c.to_string());
                m.pred.insert(c.to_string(), c.to_string());
            }
        }
        for l in &labels {
            if m.pred.contains_key(l) {
                continue;
            }
            if let Some(class) = species_class(l) {
                if !m.classes.iter().any(|c| c == class) {
                    m.classes.push(class.to_string());
                    m.gt.insert(class.to_string(), class.to_string());
                }
                m.pred.insert(l.clone(), class.to_string());
            }
        }
        for (group, members) in CLASS_GROUPS {
            if has(group) {
                m.classes.push(group.to_string());
                m.pred.insert(group.to_string(), group.to_string());
                for member in members {
                    m.gt.entry(member.to_string())
                        .or_insert_with(|| group.to_string());
                }
                m.animal_group |= group == "animal";
            }
        }
        m
    }

    /// Every label of the model (canonical), plus the [`CLASS_GROUPS`] it has: for AP over all
    /// classes, not just the CCTV ones.
    pub fn all_classes(model_labels: &[String]) -> Self {
        let mut m = Self::for_model(model_labels);
        for l in model_labels {
            let c = canonical_label(l);
            if c.is_empty() || c == "unknown" || m.pred.contains_key(&c) {
                continue;
            }
            m.classes.push(c.clone());
            m.gt.entry(c.clone()).or_insert_with(|| c.clone());
            m.pred.insert(c.clone(), c);
        }
        m
    }

    pub fn is_empty(&self) -> bool {
        self.classes.is_empty()
    }

    /// The scored classes of ground-truth labels `labels` (a set's `scored_labels`).
    pub fn restrict(&self, labels: &[String]) -> Vec<String> {
        let mut v: Vec<String> = labels
            .iter()
            .filter_map(|l| self.gt_class(l).map(str::to_string))
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Scored class of a ground-truth label (None = not scored). With an `animal` group class,
    /// a [`WILDLIFE`] label the model has no exact class for is `animal`.
    pub fn gt_class(&self, label: &str) -> Option<&str> {
        let l = canonical_label(label);
        match self.gt.get(&l) {
            Some(c) => Some(c.as_str()),
            None if self.animal_group && is_wildlife(&l) => Some("animal"),
            None => None,
        }
    }

    /// The scored class a user-typed class names (a goal's or a search's `classes`): a scored
    /// class by its canonical name, else the class its ground-truth label is scored as
    /// ("pedestrian" -> person, "car" -> vehicle on a model with a `vehicle` class). None = not
    /// scored; each caller decides whether that is an error.
    pub fn scored_class(&self, label: &str) -> Option<&String> {
        let canon = canonical_label(label);
        self.classes.iter().find(|k| **k == canon).or_else(|| {
            self.gt_class(&canon)
                .and_then(|g| self.classes.iter().find(|k| *k == g))
        })
    }

    /// Scored class of a model label (None = not scored).
    pub fn pred_class(&self, label: &str) -> Option<&str> {
        self.pred.get(&canonical_label(label)).map(String::as_str)
    }

    /// The scored classes an unscored wildlife ground-truth box (`label`, see [`WILDLIFE`])
    /// is an ignore region for: the model's [`ANIMAL_CLASSES`]. Empty when the model scores
    /// `label` itself (a model with a `raccoon` class is scored on raccoons) or it is not a
    /// wildlife label.
    pub fn wildlife_ignore(&self, label: &str) -> Vec<&str> {
        if self.gt_class(label).is_some() || !is_wildlife(label) {
            return Vec::new();
        }
        ANIMAL_CLASSES
            .iter()
            .filter_map(|a| {
                self.classes
                    .iter()
                    .find(|c| c.as_str() == *a)
                    .map(String::as_str)
            })
            .collect()
    }

    /// Ground truth in the scored label space (unscored boxes dropped): the tests' view of
    /// [`Self::gt_class`].
    #[cfg(test)]
    pub fn map_gt(&self, gt: &[GtBox]) -> Vec<GtBox> {
        gt.iter()
            .filter_map(|g| {
                self.gt_class(&g.label).map(|c| GtBox {
                    label: c.to_string(),
                    ..g.clone()
                })
            })
            .collect()
    }

    /// Predictions in the scored label space (unscored ones dropped).
    pub fn map_preds(&self, preds: &[PredBox]) -> Vec<PredBox> {
        preds
            .iter()
            .filter_map(|p| {
                self.pred_class(&p.label).map(|c| PredBox {
                    label: c.to_string(),
                    ..p.clone()
                })
            })
            .collect()
    }
}

/// The labels (scored label space) that count as a vehicle for
/// [`AlertStats::vehicle_recall`](super::AlertStats::vehicle_recall):
/// the `vehicle` group class and its members ([`CLASS_GROUPS`]: car, truck, bus).
pub fn is_vehicle_label(label: &str) -> bool {
    CLASS_GROUPS
        .iter()
        .find(|(g, _)| *g == "vehicle")
        .is_some_and(|(g, members)| label == *g || members.contains(&label))
}
