//! Tests of the measured recall table ([`super`]) on synthetic runs.

use super::*;

fn cr(class: &str, gt: usize, missed: usize) -> ClassRecall {
    ClassRecall::new(class, gt, missed)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "{a} != {b}");
}

/// A run `id` whose model has `classes`, renaming `rename` (from, to).
fn run(id: &str, classes: &[&str], rename: &[(&str, &str)]) -> Run {
    Run {
        id: id.into(),
        classes: classes.iter().map(|c| c.to_string()).collect(),
        rename: rename
            .iter()
            .map(|(a, b)| (a.to_string(), b.to_string()))
            .collect(),
    }
}

const MODEL: [&str; 3] = ["person", "raccoon", "skunk"];

/// Night: person 40 (4 missed), raccoon 10 (6 missed); camera `back` holds 5 raccoons (4
/// missed). Overall: person 100 (8), raccoon 20 (8); `back` 10 raccoons (6). Both models
/// have person, raccoon and skunk (no held-out skunk).
fn table() -> Measured {
    let night = Slice::new(
        run("run-night", &MODEL, &[]),
        &[cr("person", 40, 4), cr("Raccoon", 10, 6)],
        [("back", &[cr("raccoon", 5, 4)][..])],
    );
    let overall = Slice::new(
        run("run-all", &MODEL, &[]),
        &[cr("person", 100, 8), cr("raccoon", 20, 8)],
        [
            ("back", &[cr("raccoon", 10, 6)][..]),
            ("side:2", &[cr("person", 30, 3)][..]),
        ],
    );
    Measured {
        scenes: [("night".to_string(), night)].into_iter().collect(),
        overall: Some(overall),
    }
}

fn detected(c: &str) -> InRun {
    InRun::Class {
        class: c.into(),
        renamed: false,
    }
}

#[test]
fn shrinking_follows_the_chain() {
    let m = table();
    let p = PRIOR_GT as f64;
    let root = 16.0 / 120.0;
    close(m.overall_rate().unwrap(), root);
    let scene = (10.0 + p * root) / (50.0 + p);
    let class = (6.0 + p * scene) / (10.0 + p);
    let cam = (4.0 + p * class) / (5.0 + p);
    let x = m.miss("back", "night", "raccoon").unwrap();
    close(x.rate.unwrap(), cam);
    assert_eq!(x.class, detected("raccoon"));
    assert_eq!(x.cell, Cell { gt: 5, missed: 4 });
    assert_eq!(x.class_cell, Cell { gt: 10, missed: 6 });
    assert_eq!(x.scene_cell, Cell { gt: 50, missed: 10 });
    assert_eq!(x.run, "run-night");
    // A camera without held-out raccoons: the class's rate in the scene.
    let y = m.miss("front", "night", "RACCOON").unwrap();
    close(y.rate.unwrap(), class);
    assert_eq!(y.cell, Cell::default());
    // A class of the model never seen held out: the scene's rate.
    let s = m.miss("back", "night", "skunk").unwrap();
    assert_eq!(s.class, detected("skunk"));
    close(s.rate.unwrap(), scene);
}

/// A class the model does not have is no rate (never the parent's), and says so.
#[test]
fn a_class_outside_the_model_has_no_rate() {
    let m = table();
    let x = m.miss("back", "night", "fox").unwrap();
    assert_eq!(x.class, InRun::Absent);
    assert_eq!(x.rate, None);
    assert_eq!((x.cell, x.class_cell), (Cell::default(), Cell::default()));
    assert_eq!(x.scene_cell, Cell { gt: 50, missed: 10 });
    let r = m.class_recall_on_camera("back", "fox").unwrap();
    assert_eq!((r.class.clone(), r.recall), (InRun::Absent, None));
    assert!(!r.well_supported());
}

/// Renames: a renamed class is looked up under its new name (and says so); one renamed to
/// nothing is dropped, never given the parent's rate.
#[test]
fn renames_map_the_review_class() {
    let night = Slice::new(
        run(
            "merged",
            &["person", "animal"],
            &[("fox", "animal"), ("Raccoon", "animal"), ("skunk", " ")],
        ),
        &[cr("person", 40, 4), cr("animal", 12, 3)],
        [("back", &[cr("animal", 8, 2)][..])],
    );
    let m = Measured {
        scenes: [("night".to_string(), night)].into_iter().collect(),
        overall: None,
    };
    let fox = m.miss("back", "night", "fox").unwrap();
    assert_eq!(
        fox.class,
        InRun::Class {
            class: "animal".into(),
            renamed: true
        }
    );
    assert_eq!(fox.cell, Cell { gt: 8, missed: 2 });
    assert_eq!(fox.class_cell, Cell { gt: 12, missed: 3 });
    assert!(fox.rate.is_some());
    // The rename's key matches across spellings.
    assert_eq!(
        m.miss("back", "night", "raccoon").unwrap().class_cell,
        Cell { gt: 12, missed: 3 }
    );
    let skunk = m.miss("back", "night", "skunk").unwrap();
    assert_eq!((skunk.class, skunk.rate), (InRun::Dropped, None));
    // `animal` itself is a class of the model, not renamed.
    assert_eq!(
        m.miss("back", "night", "animal").unwrap().class,
        InRun::Class {
            class: "animal".into(),
            renamed: false
        }
    );
    // Without an overall slice the scene's own rate is the root.
    let p = PRIOR_GT as f64;
    let root = 7.0 / 52.0;
    let class = (3.0 + p * root) / (12.0 + p);
    close(
        m.miss("front", "night", "fox").unwrap().rate.unwrap(),
        class,
    );
    assert!(m.class_recall_on_camera("back", "fox").is_none());
}

/// A scene without its own slice is None: another scene's model never stands in.
#[test]
fn a_scene_without_its_slice_is_none() {
    let m = table();
    assert!(m.miss("back", "day", "raccoon").is_none());
    assert!(m.miss("back", "", "raccoon").is_none());
}

#[test]
fn class_recall_on_a_camera() {
    let m = table();
    let p = PRIOR_GT as f64;
    let root = 16.0 / 120.0;
    let class = (8.0 + p * root) / (20.0 + p);
    let r = m.class_recall_on_camera("back", "raccoon").unwrap();
    close(r.recall.unwrap(), 1.0 - (6.0 + p * class) / (10.0 + p));
    assert_eq!(r.cell, Cell { gt: 10, missed: 6 });
    assert_eq!(r.run, "run-all");
    assert!(!r.well_supported(), "10 objects < PRIOR_GT");
    // A camera name with a ':' is just a name.
    let s = m.class_recall_on_camera("side:2", "person").unwrap();
    assert_eq!(s.cell, Cell { gt: 30, missed: 3 });
    assert!(s.well_supported());
    // No held-out person on `back`: the class's recall, not supported.
    let b = m.class_recall_on_camera("back", "person").unwrap();
    close(b.recall.unwrap(), 1.0 - (8.0 + p * root) / (100.0 + p));
    assert_eq!(b.cell, Cell::default());
    assert!(!b.well_supported());
}

#[test]
fn nothing_measured_is_none() {
    let m = Measured::default();
    assert!(m.is_empty());
    assert!(m.miss("back", "night", "person").is_none());
    assert!(m.class_recall_on_camera("back", "person").is_none());
    // Cells without objects are no measurement either.
    let empty = Measured {
        scenes: [(
            "day".to_string(),
            Slice::new(run("r", &MODEL, &[]), &[cr("person", 0, 0)], []),
        )]
        .into_iter()
        .collect(),
        overall: None,
    };
    assert!(empty.is_empty());
    assert!(empty.miss("a", "day", "person").is_none());
}

#[test]
fn classes_match_across_spellings() {
    let s = Slice::new(
        run("r", &["motorcycle", "person"], &[]),
        &[
            cr("motorbike", 4, 1),
            cr("motorcycle", 6, 1),
            cr("Pedestrian", 3, 0),
        ],
        [],
    );
    // VOC spellings are stored as COCO's and add up.
    assert_eq!(s.class("motorcycle"), Cell { gt: 10, missed: 2 });
    assert_eq!(s.class("Motorbike"), Cell { gt: 10, missed: 2 });
    assert_eq!(s.class("person"), Cell { gt: 3, missed: 0 });
    assert_eq!(s.class("people"), Cell { gt: 3, missed: 0 });
    assert_eq!(s.class("fox"), Cell::default());
    assert_eq!(s.total(), Cell { gt: 13, missed: 2 });
    assert_eq!(s.run.resolve("motorbike"), detected("motorcycle"));
    assert_eq!(s.run.resolve("people"), detected("person"));
    assert_eq!(s.run.resolve("fox"), InRun::Absent);
}

/// Integer cells: the same totals in any order.
#[test]
fn cells_add_in_any_order() {
    let cells = [cr("a", 7, 3), cr("b", 11, 0), cr("a", 2, 2), cr("c", 5, 1)];
    let mut rev = cells.clone();
    rev.reverse();
    let r = || run("r", &["a", "b", "c"], &[]);
    assert_eq!(
        Slice::new(r(), &cells, []).classes,
        Slice::new(r(), &rev, []).classes
    );
    assert_eq!(
        Slice::new(r(), &cells, []).class("a"),
        Cell { gt: 9, missed: 5 }
    );
    close(Cell { gt: 0, missed: 0 }.shrunk(0.3), 0.3);
    assert_eq!(
        Cell::of(&ClassRecall {
            missed: 9,
            ..cr("x", 4, 0)
        })
        .missed,
        4
    );
}
