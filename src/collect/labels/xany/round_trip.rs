//! Tests of the round trip Review -> export -> X-AnyLabeling -> import, on real exports.

use super::super::bulk::test_support::{auto_box, put_frame};
use super::super::export::{self, BenchSplit, ExportRequest, Format, SplitConfig};
use super::super::{AutoRun, Triage, revision};
use super::record::{MAX_RECORD_BYTES, RECORD_FILE, RECORD_VERSION};
use super::*;
use crate::collect::record::Det;
use crate::test_dirs::TempDir;
use std::cell::Cell;
use std::path::PathBuf;

/// A dataset folder and its X-AnyLabeling export.
struct Trip {
    _root: TempDir,
    dir: PathBuf,
    out: PathBuf,
    x: PathBuf,
    classes: Vec<String>,
}

const PERSON: [f32; 4] = [2.0, 2.0, 30.0, 40.0];
const DOG: [f32; 4] = [40.0, 10.0, 60.0, 30.0];

fn human(label: &str, bbox: [f32; 4]) -> LabelBox {
    LabelBox {
        label: label.into(),
        bbox,
        source: Source::Human,
        score: None,
        state: BoxState::Added,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

impl Trip {
    fn new() -> Self {
        let root = TempDir::new("xany-trip");
        let out = root.join("out");
        Self {
            dir: root.join("dataset"),
            x: out.join("xanylabeling"),
            out,
            _root: root,
            classes: crate::collect::config::default_classes(),
        }
    }

    /// An unreviewed frame with `boxes`.
    fn frame(&self, stem: &str, boxes: Vec<LabelBox>) {
        put_frame(&self.dir, stem, None, boxes);
    }

    /// An unreviewed frame without a label file, `found` in its sidecar.
    fn unsaved(&self, stem: &str, found: Option<&str>) {
        self.frame(stem, vec![]);
        let f = self.at(stem);
        std::fs::remove_file(&f.labels).unwrap();
        let mut rec = f.record().unwrap();
        rec.predictions.extend(found.map(|label| Det {
            label: label.into(),
            score: 0.8,
            bbox: PERSON,
        }));
        std::fs::write(&f.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
    }

    /// A frame reviewed with one person.
    fn reviewed(&self, stem: &str) {
        self.frame(stem, vec![]);
        self.review(stem, |f| f.boxes = vec![human("person", PERSON)]);
    }

    fn at(&self, stem: &str) -> Frame {
        Frame::resolve(&self.dir, &format!("ir/cam/2026-10-21/{stem}.jpg")).unwrap()
    }

    fn labels(&self, stem: &str) -> LabelFile {
        self.at(stem).labels().unwrap().unwrap()
    }

    /// Change the label file of `stem` as another writer than a review save.
    fn change(&self, stem: &str, edit: impl FnOnce(&mut LabelFile)) {
        super::super::update(&self.at(stem).labels, |f| {
            let mut f = f.unwrap_or_default();
            edit(&mut f);
            Ok(Some(f))
        })
        .unwrap();
    }

    /// Save frame `stem` as reviewed after `edit`, as the Review tab does.
    fn review(&self, stem: &str, edit: impl FnOnce(&mut LabelFile)) {
        self.change(stem, |f| {
            f.status = Status::Reviewed;
            edit(f);
            *f = normalize(f.clone(), &self.classes, 64, 48, "t").unwrap();
        });
    }

    /// Export the reviewed frames and the queue's.
    fn export(&self) {
        let req = ExportRequest {
            formats: vec![Format::XAnyLabeling],
            out_dir: self.out.clone(),
            split: SplitConfig::default(),
            benchmark_split: BenchSplit::Val,
            include_unreviewed: true,
            hidden_classes: Vec::new(),
            size_floor: None,
            heldout: None,
        };
        export::run(&self.dir, &self.classes, &req).unwrap();
        assert!(self.record().is_file());
    }

    fn record(&self) -> PathBuf {
        self.x.join(RECORD_FILE)
    }

    fn json(stem: &str) -> String {
        format!("ir.cam.2026-10-21.{stem}.json")
    }

    /// Edit the file of `stem` as X-AnyLabeling would.
    fn edit(&self, stem: &str, edit: impl FnOnce(&mut serde_json::Value)) {
        let p = self.x.join(Self::json(stem));
        let mut v = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
        edit(&mut v);
        std::fs::write(&p, serde_json::to_vec(&v).unwrap()).unwrap();
    }

    fn request<'a>(&'a self, anyway: Option<&'a BTreeMap<String, String>>) -> ImportRequest<'a> {
        ImportRequest {
            dir: &self.dir,
            src: &self.x,
            classes: &self.classes,
            hidden: &[],
            treat_unchecked_as_reviewed: false,
            anyway,
            now: "t",
        }
    }

    fn run(&self, req: &ImportRequest<'_>) -> ImportReport {
        import(req, &|_, _| {}, &|| false).unwrap()
    }

    fn import(&self) -> ImportReport {
        self.run(&self.request(None))
    }

    fn import_unchecked_too(&self) -> ImportReport {
        self.run(&ImportRequest {
            treat_unchecked_as_reviewed: true,
            ..self.request(None)
        })
    }

    /// Import `clashes` anyway.
    fn anyway(&self, clashes: &[Clash]) -> ImportReport {
        let named = clashes
            .iter()
            .map(|c| (c.file.clone(), c.revision.clone()))
            .collect();
        self.run(&self.request(Some(&named)))
    }
}

/// The training labels of `f`, sorted.
fn labelled(f: &LabelFile) -> Vec<&str> {
    let mut v: Vec<&str> = f.training().map(|b| b.label.as_str()).collect();
    v.sort_unstable();
    v
}

/// What an import did: imported, same, untouched, unchecked, clashes; and no error.
fn counts(r: &ImportReport) -> [usize; 5] {
    assert_eq!((r.unmatched, r.errors.len()), (0, 0), "{r:?}");
    let clashes = r.clashes.len();
    [r.imported, r.same, r.untouched, r.unchecked, clashes]
}

const IMPORTED: [usize; 5] = [1, 0, 0, 0, 0];
const SAME: [usize; 5] = [0, 1, 0, 0, 0];
const UNTOUCHED: [usize; 5] = [0, 0, 1, 0, 0];
const UNCHECKED: [usize; 5] = [0, 0, 0, 1, 0];
const CLASH: [usize; 5] = [0, 0, 0, 0, 1];

fn add_dog(f: &mut LabelFile) {
    f.boxes.push(human("dog", DOG));
}

fn relabel(v: &mut serde_json::Value) {
    v["shapes"][0]["label"] = "raccoon".into();
}

fn check(v: &mut serde_json::Value) {
    v["checked"] = true.into();
}

/// The one clash of `r`.
fn clash(r: &ImportReport) -> &Clash {
    assert_eq!(counts(r), CLASH, "{r:?}");
    &r.clashes[0]
}

#[test]
fn an_untouched_file_leaves_later_review_work_alone() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    let r = t.import();
    assert_eq!(counts(&r), SAME, "nothing changed on either side: {r:?}");
    t.review("a", add_dog);
    let (before, record) = (t.labels("a"), std::fs::read(t.record()).unwrap());
    let r = t.import();
    assert_eq!(counts(&r), UNTOUCHED, "{r:?}");
    assert_eq!(t.labels("a"), before);
    assert_eq!(std::fs::read(t.record()).unwrap(), record);
    // Sent back to review, the same.
    t.change("a", |f| f.status = Status::Unreviewed);
    assert_eq!(counts(&t.import()), UNTOUCHED);
    assert_eq!(t.labels("a").status, Status::Unreviewed);
}

#[test]
fn only_the_file_edited_is_imported() {
    let t = Trip::new();
    t.reviewed("a");
    t.reviewed("b");
    t.export();
    t.edit("a", relabel);
    let r = t.import();
    assert_eq!(counts(&r), [1, 1, 0, 0, 0], "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
    // Again: already imported. Then edited in Review: the file has nothing new to say.
    assert_eq!(counts(&t.import()), [0, 2, 0, 0, 0]);
    t.review("a", add_dog);
    let r = t.import();
    assert_eq!(counts(&r), [0, 1, 1, 0, 0], "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["dog", "raccoon"]);
}

#[test]
fn a_file_edited_again_after_an_import_is_imported_again() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.edit("a", relabel);
    assert_eq!(counts(&t.import()), IMPORTED);
    t.edit("a", |v| v["shapes"][0]["label"] = "cat".into());
    let r = t.import();
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["cat"]);
    // Moved, marked unsure, a box gone: edits like any other.
    for edit in [
        |v: &mut serde_json::Value| v["shapes"][0]["points"][0][0] = 1.5.into(),
        |v: &mut serde_json::Value| v["shapes"][0]["difficult"] = true.into(),
        |v: &mut serde_json::Value| v["shapes"] = serde_json::json!([]),
    ] {
        t.edit("a", edit);
        assert_eq!(counts(&t.import()), IMPORTED);
    }
    assert!(t.labels("a").empty_confirmed);
}

#[test]
fn a_frame_changed_on_both_sides_is_listed_and_left_alone() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.review("a", add_dog);
    t.edit("a", relabel);
    let bytes = std::fs::read(&t.at("a").labels).unwrap();
    let r = t.import();
    let c = clash(&r);
    assert_eq!(c.file, Trip::json("a"));
    assert_eq!(c.frame, "ir/cam/2026-10-21/a.jpg");
    assert_eq!(c.revision, revision(&t.at("a").labels).unwrap());
    assert_eq!(c.why, ClashWhy::ChangedSinceExport);
    assert_eq!(std::fs::read(&t.at("a").labels).unwrap(), bytes);
    // Both sides then agree: nothing left to ask.
    t.review("a", |f| f.boxes = vec![human("raccoon", PERSON)]);
    assert_eq!(counts(&t.import()), SAME);
}

#[test]
fn a_frame_approved_by_checking_it_is_imported() {
    let t = Trip::new();
    t.frame("saved", vec![auto_box("person", 0.9, Triage::Accept)]);
    t.unsaved("unsaved", Some("person"));
    t.export();
    assert_eq!(counts(&t.import()), [0, 0, 0, 2, 0]);
    for stem in ["saved", "unsaved"] {
        t.edit(stem, check);
    }
    let r = t.import();
    assert_eq!(counts(&r), [2, 0, 0, 0, 0], "{r:?}");
    for stem in ["saved", "unsaved"] {
        let l = t.labels(stem);
        assert_eq!((l.status, labelled(&l)), (Status::Reviewed, vec!["person"]));
    }
    // Edited in Review since: the files say nothing new.
    t.review("saved", add_dog);
    assert_eq!(counts(&t.import()), [0, 1, 1, 0, 0]);
}

/// N90: a model's sliver at the picture's edge that a checked file still holds is an error of that file,
/// as a box a save would refuse: never left out without a word, which would make a frame with nothing
/// else an example of nothing there. Deleted in the file, it no longer stops the import.
#[test]
fn a_sliver_in_a_checked_file_is_told_and_one_deleted_there_stops_nothing() {
    let t = Trip::new();
    let sliver = || {
        let mut b = auto_box("person", 0.9, Triage::Accept);
        b.bbox = [63.5, 2.0, 70.0, 40.0];
        b
    };
    t.frame("only", vec![sliver()]);
    t.frame("both", vec![auto_box("car", 0.9, Triage::Accept), sliver()]);
    t.export();
    for stem in ["only", "both"] {
        t.edit(stem, check);
    }
    let r = t.import();
    assert_eq!((r.imported, r.errors.len()), (0, 2), "{r:?}");
    assert!(r.errors[0].contains("smaller than 1 px"), "{r:?}");
    for stem in ["only", "both"] {
        assert_eq!(t.labels(stem).status, Status::Unreviewed, "{stem}");
        t.edit(stem, |v| {
            v["shapes"].as_array_mut().unwrap().pop();
        });
    }
    assert_eq!(counts(&t.import()), [2, 0, 0, 0, 0]);
    let both = t.labels("both");
    assert_eq!((both.boxes.len(), labelled(&both)), (1, vec!["car"]));
    let only = t.labels("only");
    assert!(
        only.empty_confirmed && only.boxes.is_empty(),
        "a person emptied it"
    );
}

/// What a machine writes on an unreviewed frame after the export is no review work, also where the
/// pre-fill brought a model's own class name to the list's.
#[test]
fn an_auto_label_run_after_the_export_is_no_clash() {
    let t = Trip::new();
    t.frame("saved", vec![]);
    t.unsaved("unsaved", None);
    t.unsaved("respelled", Some("motorbike"));
    t.export();
    for stem in ["saved", "unsaved", "respelled"] {
        t.edit(stem, check);
        let f = t.at(stem);
        let (rec, classes) = (f.record().unwrap(), &t.classes);
        super::super::update(&f.labels, |saved| {
            let mut l = saved.unwrap_or_else(|| super::super::prefill(&rec, classes, &[]));
            let mut parked = auto_box("car", 0.9, Triage::Accept);
            parked.state = BoxState::Accepted;
            parked.reason = Some(super::super::spots::PARKED_REASON.into());
            parked.bbox = DOG;
            l.boxes.push(auto_box("dog", 0.4, Triage::Review));
            l.boxes.push(parked);
            l.auto_run = Some(AutoRun {
                at: "t".into(),
                labeler: "l".into(),
                classes: vec![],
            });
            Ok(Some(l))
        })
        .unwrap();
    }
    let respelled = &t.labels("respelled").boxes[0];
    assert_eq!(respelled.model_label.as_deref(), Some("motorbike"));
    let r = t.import();
    assert_eq!(counts(&r), [3, 0, 0, 0, 0], "{r:?}");
    assert_eq!(labelled(&t.labels("respelled")), ["motorcycle"]);
}

const CAR: [f32; 4] = [4.0, 42.0, 24.0, 47.0];

fn at(mut b: LabelBox, bbox: [f32; 4]) -> LabelBox {
    b.bbox = bbox;
    b
}

/// The labels of the hard negatives of `stem`, sorted.
fn negatives(t: &Trip, stem: &str) -> Vec<String> {
    let f = t.labels(stem);
    let mut v: Vec<String> = f.hard_negatives().map(|b| b.label.clone()).collect();
    v.sort_unstable();
    v
}

/// The labels the repeats history says were rejected at the camera.
fn rejected_spots(t: &Trip) -> Vec<String> {
    let h = super::super::repeats::scan(&t.dir, "cam", 100);
    let rejected = h.decisions.iter().filter(|d| d.state == BoxState::Rejected);
    rejected.map(|d| d.label.clone()).collect()
}

/// Remove the first shape of the file of `stem` and mark it checked.
fn remove_first(t: &Trip, stem: &str) {
    t.edit(stem, |v| {
        v["shapes"].as_array_mut().unwrap().remove(0);
        check(v);
    });
}

/// The report says that `boxes` boxes were left out on `frames` frames.
fn says(r: &ImportReport, boxes: usize, frames: usize) {
    let note = r.notes.last().unwrap();
    assert!(note.starts_with(&format!("{boxes} box(es) ")), "{note}");
    let on = format!("left out on {frames} frame(s)");
    assert!(note.contains(&on) && note.contains("The log"), "{note}");
}

/// N23: what a run found after the export was in no file, so nobody rejected it.
#[test]
fn a_box_found_after_the_export_is_no_rejection() {
    let t = Trip::new();
    t.frame("saved", vec![auto_box("person", 0.9, Triage::Accept)]);
    t.unsaved("unsaved", Some("person"));
    t.export();
    for stem in ["saved", "unsaved"] {
        t.edit(stem, check);
        let rec = t.at(stem).record().unwrap();
        super::super::update(&t.at(stem).labels, |saved| {
            let mut l = saved.unwrap_or_else(|| super::super::prefill(&rec, &t.classes, &[]));
            let mut audit = at(auto_box("dog", 0.1, Triage::Review), DOG);
            audit.auto.audit = true;
            let mut parked = at(auto_box("car", 0.9, Triage::Accept), CAR);
            parked.state = BoxState::Accepted;
            parked.reason = Some(super::super::spots::PARKED_REASON.into());
            l.boxes.extend([audit, parked]);
            Ok(Some(l))
        })
        .unwrap();
    }
    let r = t.import();
    assert_eq!(counts(&r), [2, 0, 0, 0, 0], "{r:?}");
    for stem in ["saved", "unsaved"] {
        let l = t.labels(stem);
        assert_eq!((l.status, labelled(&l)), (Status::Reviewed, vec!["person"]));
        assert_eq!(l.boxes.len(), 1, "{l:?}");
        assert_eq!(l.hard_negatives().count(), 0);
        assert!(l.boxes.iter().all(|b| b.audit_verdict() != Some(false)));
    }
    assert!(rejected_spots(&t).is_empty());
    says(&r, 4, 2);
    assert!(r.notes[0].contains("ir/cam/2026-10-21/saved.jpg"), "{r:?}");
    // The record knows the import.
    let r = t.import();
    assert_eq!((counts(&r), r.notes.len()), ([0, 2, 0, 0, 0], 0), "{r:?}");
}

/// N23: a flagged box and a model's hint are left out of the export, so the file never showed them.
#[test]
fn a_box_the_export_left_out_is_no_rejection() {
    let t = Trip::new();
    let flagged = at(auto_box("dog", 0.4, Triage::Review), DOG);
    let unconfirmed = LabelBox {
        source: Source::Model,
        origin: Some(super::super::Origin::BelowThreshold),
        state: BoxState::Pending,
        ..human("cat", CAR)
    };
    let person = auto_box("person", 0.9, Triage::Accept);
    t.frame("a", vec![person.clone(), flagged, unconfirmed.clone()]);
    t.frame("b", vec![person, unconfirmed]);
    t.export();
    for stem in ["a", "b"] {
        t.edit(stem, check);
    }
    let r = t.import();
    assert_eq!(counts(&r), [2, 0, 0, 0, 0], "{r:?}");
    for stem in ["a", "b"] {
        assert_eq!(labelled(&t.labels(stem)), ["person"]);
        assert!(negatives(&t, stem).is_empty(), "{:?}", t.labels(stem));
    }
    // A hint is no label by a save's default either, so only the flagged box is worth a word.
    says(&r, 1, 1);
}

/// A box the file showed and that is gone from it, or was moved far, was rejected by a person. It
/// stays so in later imports.
#[test]
fn a_box_removed_from_the_file_is_a_rejection() {
    let t = Trip::new();
    let dog = at(auto_box("dog", 0.9, Triage::Accept), DOG);
    let person = auto_box("person", 0.9, Triage::Accept);
    t.frame("saved", vec![person.clone(), dog.clone()]);
    t.frame("moved", vec![person.clone(), dog.clone()]);
    t.frame("clash", vec![person, dog]);
    t.unsaved("unsaved", Some("person"));
    t.export();
    for stem in ["saved", "unsaved", "clash"] {
        remove_first(&t, stem);
    }
    t.edit("moved", |v| {
        v["shapes"][0]["points"] = serde_json::json!([[30.0, 2.0], [60.0, 40.0]]);
        check(v);
    });
    // Also when the frame was changed in Review and the file is imported anyway.
    t.change("clash", |f| f.boxes.push(human("cat", CAR)));
    let r = t.import();
    assert_eq!(counts(&r), [3, 0, 0, 0, 1], "{r:?}");
    assert!(r.notes.is_empty(), "{r:?}");
    assert_eq!(counts(&t.anyway(&r.clashes)), IMPORTED);
    for stem in ["saved", "unsaved", "moved", "clash"] {
        assert_eq!(negatives(&t, stem), ["person"], "{stem}");
    }
    assert_eq!(labelled(&t.labels("moved")), ["dog", "person"]);
    assert_eq!(rejected_spots(&t).len(), 4);
    // Removed only in a later edit: the box is a label by then, and the first rejection stays.
    remove_first(&t, "saved");
    assert_eq!(t.import().imported, 1);
    assert_eq!(negatives(&t, "saved"), ["dog", "person"]);
}

/// N23: without a record of what the file showed, a box nobody decided on is no rejection; one that
/// was accepted is.
#[test]
fn a_box_not_known_to_be_in_the_file_is_no_rejection() {
    let empty = |v: &mut serde_json::Value| {
        v["shapes"] = serde_json::json!([]);
        check(v);
    };
    let left_out = |t: &Trip, r: &ImportReport, negative: &[&str]| {
        assert_eq!(counts(r), IMPORTED, "{r:?}");
        assert_eq!(negatives(t, "a"), negative);
        assert!(t.labels("a").empty_confirmed);
        says(r, 1, 1);
    };
    let person = auto_box("person", 0.9, Triage::Accept);
    let t = Trip::new();
    let mut dog = at(auto_box("dog", 0.9, Triage::Accept), DOG);
    dog.state = BoxState::Accepted;
    t.frame("a", vec![person.clone(), dog]);
    t.export();
    t.edit("a", empty);
    std::fs::remove_file(t.record()).unwrap();
    let r = t.import();
    assert_eq!(clash(&r).why, ClashWhy::NoRecord);
    left_out(&t, &t.anyway(&r.clashes), &["dog"]);
    // A record written before it listed the boxes shown.
    let t = Trip::new();
    t.frame("a", vec![person]);
    t.export();
    t.edit("a", empty);
    let mut v: serde_json::Value =
        serde_json::from_slice(&std::fs::read(t.record()).unwrap()).unwrap();
    for e in v["frames"].as_object_mut().unwrap().values_mut() {
        assert!(e.as_object_mut().unwrap().remove("shown").is_some());
    }
    std::fs::write(t.record(), serde_json::to_vec(&v).unwrap()).unwrap();
    left_out(&t, &t.import(), &[]);
}

/// A box accepted in Review after the export was not in the file either: Import anyway replaces the
/// labels, but makes no rejection of it.
#[test]
fn a_box_accepted_after_the_export_is_no_rejection() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    let mut dog = at(auto_box("dog", 0.9, Triage::Accept), DOG);
    dog.state = BoxState::Accepted;
    t.review("a", |f| f.boxes.push(dog));
    t.edit("a", relabel);
    let r = t.anyway(&t.import().clashes);
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
    assert!(negatives(&t, "a").is_empty(), "{:?}", t.labels("a"));
    assert!(rejected_spots(&t).is_empty());
    says(&r, 1, 1);
}

/// The record lists the boxes of a reviewed frame too: one a run accepted at a parked spot, seen in
/// the file and removed there, is a rejection also once the frame was sent back to review.
#[test]
fn a_parked_box_removed_from_the_file_of_a_reviewed_frame_is_a_rejection() {
    let t = Trip::new();
    let mut car = auto_box("car", 0.9, Triage::Accept);
    car.state = BoxState::Accepted;
    car.reason = Some(super::super::spots::PARKED_REASON.into());
    t.frame("a", vec![car, human("dog", DOG)]);
    t.review("a", |_| {});
    t.export();
    t.change("a", |f| f.status = Status::Unreviewed);
    remove_first(&t, "a");
    let r = t.anyway(&t.import().clashes);
    assert_eq!((counts(&r), r.notes.len()), (IMPORTED, 0), "{r:?}");
    assert_eq!(negatives(&t, "a"), ["car"]);
}

/// N94: a rectangle drawn a little tighter is still that object, so the box it replaces is no false
/// alarm. With another label it is: the object was not what the box said.
#[test]
fn a_box_adjusted_in_the_file_is_a_duplicate_and_no_negative() {
    let tighter = |v: &mut serde_json::Value| {
        v["shapes"][0]["points"] = serde_json::json!([[5.0, 5.0], [27.0, 37.0]]);
        check(v);
    };
    for no_record in [false, true] {
        let t = Trip::new();
        for stem in ["a", "b"] {
            t.frame(stem, vec![auto_box("person", 0.9, Triage::Accept)]);
        }
        t.export();
        t.edit("a", tighter);
        t.edit("b", |v| {
            tighter(v);
            relabel(v);
        });
        let r = if no_record {
            std::fs::remove_file(t.record()).unwrap();
            t.anyway(&t.import().clashes)
        } else {
            t.import()
        };
        assert_eq!(counts(&r), [2, 0, 0, 0, 0], "{r:?}");
        let l = t.labels("a");
        assert_eq!(labelled(&l), ["person"]);
        let old = l.rejected().next().unwrap();
        assert_eq!(
            old.reject_reason,
            Some(super::super::RejectReason::Duplicate)
        );
        assert!(negatives(&t, "a").is_empty());
        if no_record {
            // Not known to be shown, and no rectangle says that a person is there.
            assert!(negatives(&t, "b").is_empty());
            says(&r, 1, 1);
        } else {
            assert_eq!(negatives(&t, "b"), ["person"]);
            assert_eq!(rejected_spots(&t), ["person"]);
            assert!(r.notes.is_empty(), "{r:?}");
        }
    }
}

/// A shape past the edge of the image is a label cut at the edge; the record knows it by that box.
#[test]
fn a_box_cut_at_the_edge_and_then_removed_is_a_rejection() {
    let t = Trip::new();
    t.frame("a", vec![auto_box("person", 0.9, Triage::Accept)]);
    t.export();
    t.edit("a", |v| {
        v["shapes"][0]["points"] = serde_json::json!([[-1.0, 2.0], [30.0, 40.0]]);
        check(v);
    });
    assert_eq!(counts(&t.import()), IMPORTED);
    assert_eq!(t.labels("a").boxes[0].bbox, [0.0, 2.0, 30.0, 40.0]);
    remove_first(&t, "a");
    assert_eq!(counts(&t.import()), IMPORTED);
    assert_eq!(negatives(&t, "a"), ["person"]);
}

/// *Import unchecked files too* does not make a frame complete that has a box nobody decided on and
/// nobody saw in the file. A model's hint is no such box, and a checked file is imported.
#[test]
fn an_unchecked_file_is_left_alone_where_a_box_waits_for_a_decision() {
    let t = Trip::new();
    let person = auto_box("person", 0.9, Triage::Accept);
    let flagged = at(auto_box("dog", 0.4, Triage::Review), DOG);
    let hint = LabelBox {
        source: Source::Model,
        origin: Some(super::super::Origin::BelowThreshold),
        state: BoxState::Pending,
        ..human("cat", CAR)
    };
    t.frame("flagged", vec![person.clone(), flagged.clone()]);
    t.frame("hint", vec![person.clone(), hint]);
    t.frame("later", vec![person]);
    t.export();
    t.change("later", |f| f.boxes.push(flagged));
    let before = [t.labels("flagged"), t.labels("later")];
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), [1, 0, 0, 2, 0], "{r:?}");
    assert_eq!([t.labels("flagged"), t.labels("later")], before);
    assert_eq!(t.labels("hint").status, Status::Reviewed);
    let note = &r.notes[0];
    assert!(note.contains("2 unchecked file(s) left alone"), "{note}");
    assert!(note.contains("ir/cam/2026-10-21/flagged.jpg"), "{note}");
    for stem in ["flagged", "later"] {
        t.edit(stem, check);
    }
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), [2, 1, 0, 0, 0], "{r:?}");
    says(&r, 2, 2);
}

/// A box the file showed and that was removed there, with another box on the object kept: a duplicate.
#[test]
fn one_of_two_stacked_boxes_removed_from_the_file_is_a_duplicate() {
    let t = Trip::new();
    let person = auto_box("person", 0.9, Triage::Accept);
    let twin = at(person.clone(), [5.0, 2.0, 33.0, 40.0]);
    t.frame("a", vec![twin, person]);
    t.export();
    remove_first(&t, "a");
    let r = t.import();
    assert_eq!((counts(&r), r.notes.len()), (IMPORTED, 0), "{r:?}");
    assert_eq!(t.labels("a").rejected().count(), 1);
    assert!(negatives(&t, "a").is_empty());
}

/// Two people side by side, one of them not known to have been in the file: the other's rectangle does
/// not cover that up.
#[test]
fn a_box_beside_another_boxs_rectangle_is_left_out_and_told() {
    let t = Trip::new();
    let beside = at(
        auto_box("person", 0.4, Triage::Review),
        [16.0, 2.0, 44.0, 40.0],
    );
    t.frame("a", vec![auto_box("person", 0.9, Triage::Accept), beside]);
    t.export();
    std::fs::remove_file(t.record()).unwrap();
    let before = t.labels("a");
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), UNCHECKED, "{r:?}");
    assert_eq!(t.labels("a"), before);
    t.edit("a", check);
    let r = t.anyway(&t.import().clashes);
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    says(&r, 1, 1);
    assert_eq!(t.labels("a").boxes.len(), 1);
}

/// Add a shape `label` at `[x0, y0, x1, y1]` to a file.
fn draw(v: &mut serde_json::Value, label: &str, [x0, y0, x1, y1]: [f64; 4]) {
    let mut shape = v["shapes"][0].clone();
    shape["label"] = label.into();
    shape["points"] = serde_json::json!([[x0, y0], [x1, y1]]);
    v["shapes"].as_array_mut().unwrap().push(shape);
}

/// The same two people, the one in the file adjusted there: that rectangle speaks for the box it
/// replaces, not for the neighbour it covers too.
#[test]
fn an_adjusted_rectangle_does_not_hide_the_box_beside_it() {
    let beside = at(
        auto_box("person", 0.4, Triage::Review),
        [16.0, 2.0, 44.0, 40.0],
    );
    let boxes = vec![auto_box("person", 0.9, Triage::Accept), beside];
    let run = |checked: bool| {
        let t = Trip::new();
        t.frame("a", boxes.clone());
        t.export();
        t.edit("a", |v| {
            v["shapes"][0]["points"] = serde_json::json!([[5.0, 2.0], [30.0, 40.0]]);
            v["checked"] = checked.into();
        });
        let r = t.import_unchecked_too();
        (t, r)
    };
    let ((left, unchecked), (t, r)) = (run(false), run(true));
    let notes = [&unchecked, &r].map(|r| r.notes.len());
    assert_eq!(
        (counts(&unchecked), counts(&r), notes),
        (UNCHECKED, IMPORTED, [1, 1])
    );
    assert_eq!(left.labels("a").boxes, boxes);
    says(&r, 1, 1);
    let l = t.labels("a");
    assert_eq!((labelled(&l), l.rejected().count()), (vec!["person"], 1));
    assert!(negatives(&t, "a").is_empty());
}

/// The same two people, where the box the rectangle was drawn on is no live box of its class: it is that
/// one's rectangle all the same.
#[test]
fn a_rectangle_on_any_other_box_does_not_hide_the_box_beside_it() {
    use super::super::bulk::{DISMISSED_REASON, LOW_SCORE_REASON};
    const DRAWN: [f64; 4] = [5.0, 2.0, 30.0, 40.0];
    let hint = LabelBox {
        source: Source::Model,
        origin: Some(super::super::Origin::BelowThreshold),
        state: BoxState::Pending,
        ..human("person", PERSON)
    };
    let rejected = |why: &str| LabelBox {
        state: BoxState::Rejected,
        reason: Some(why.into()),
        ..auto_box("person", 0.1, Triage::Review)
    };
    let shown = auto_box("dog", 0.9, Triage::Accept);
    let mut got = Vec::new();
    for (case, on) in [
        ("hint", hint),
        ("dismissed by a run", rejected(DISMISSED_REASON)),
        ("rejected in bulk", rejected(LOW_SCORE_REASON)),
        ("shown with another class", shown),
    ] {
        for checked in [false, true] {
            let t = Trip::new();
            let beside = at(
                auto_box("person", 0.4, Triage::Review),
                [16.0, 2.0, 44.0, 40.0],
            );
            let cat = at(auto_box("cat", 0.9, Triage::Accept), CAR);
            let boxes = vec![on.clone(), beside, cat];
            t.frame("a", boxes.clone());
            t.export();
            t.edit("a", |v| {
                if on.label == "dog" {
                    v["shapes"].as_array_mut().unwrap().remove(0);
                }
                draw(v, "person", DRAWN);
                v["checked"] = checked.into();
            });
            let r = t.import_unchecked_too();
            let l = t.labels("a");
            let untouched = l.boxes == boxes;
            got.push((case, checked, counts(&r), r.notes.len(), untouched));
            if checked && !r.notes.is_empty() {
                says(&r, 1, 1);
                assert_eq!(labelled(&l), ["cat", "person"], "{case}");
            }
        }
    }
    let want: Vec<_> = got
        .iter()
        .map(|&(case, checked, ..)| {
            let counts = if checked { IMPORTED } else { UNCHECKED };
            (case, checked, counts, 1, !checked)
        })
        .collect();
    assert_eq!(got, want);
}

/// A flagged person far behind, or half beside, one the detector missed and the person drew in the
/// file: another object, so it is left out and told, although nothing else overlaps the rectangle.
#[test]
fn a_new_rectangle_does_not_hide_a_box_it_overlaps_a_little() {
    for (behind, drawn) in [
        ([10.0, 10.0, 20.0, 40.0], [0.0, 0.0, 64.0, 48.0]),
        ([16.0, 2.0, 44.0, 40.0], [5.0, 2.0, 30.0, 40.0]),
    ] {
        let t = Trip::new();
        let flagged = at(auto_box("person", 0.4, Triage::Review), behind);
        let cat = at(auto_box("cat", 0.9, Triage::Accept), CAR);
        t.frame("a", vec![flagged, cat]);
        t.export();
        t.edit("a", |v| {
            draw(v, "person", drawn);
            v["checked"] = true.into();
        });
        let r = t.import();
        assert_eq!(counts(&r), IMPORTED, "{r:?}");
        assert_eq!(labelled(&t.labels("a")), ["cat", "person"]);
        says(&r, 1, 1);
    }
}

/// Two people drawn in Review since the export, one rectangle over both: it speaks for one of them.
#[test]
fn one_rectangle_over_two_drawn_boxes_replaces_one_and_the_other_is_told() {
    let t = Trip::new();
    t.frame("a", vec![]);
    t.review("a", add_dog);
    t.export();
    t.review("a", |f| {
        for x in [2.0, 12.0] {
            f.boxes.push(human("person", [x, 2.0, x + 18.0, 40.0]));
        }
    });
    t.edit("a", |v| draw(v, "person", [4.0, 2.0, 26.0, 40.0]));
    let r = t.anyway(&t.import().clashes);
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["dog", "person"]);
    says(&r, 1, 1);
}

/// Of two boxes a drawn rectangle covers equally, it speaks for the first.
#[test]
fn a_rectangle_between_two_boxes_speaks_for_the_first() {
    let t = Trip::new();
    let flagged = |label, x| {
        let b = [x, 2.0, x + 18.0, 40.0];
        at(auto_box(label, 0.4, Triage::Review), b)
    };
    let dog = at(auto_box("dog", 0.9, Triage::Accept), DOG);
    t.frame("a", vec![flagged("car", 2.0), flagged("truck", 8.0), dog]);
    t.export();
    t.edit("a", |v| {
        draw(v, "truck", [5.0, 2.0, 23.0, 40.0]);
        check(v);
    });
    let r = t.import();
    says(&r, 1, 1);
    let l = t.labels("a");
    let old: Vec<&str> = l.rejected().map(|b| b.label.as_str()).collect();
    assert_eq!((labelled(&l), old), (vec!["dog", "truck"], vec!["car"]));
}

/// A flagged object the person drew in the file is a label now: nothing is missing.
#[test]
fn a_flagged_box_drawn_anew_in_the_file_is_a_duplicate() {
    let t = Trip::new();
    let flagged = at(auto_box("dog", 0.4, Triage::Review), DOG);
    t.frame("a", vec![auto_box("person", 0.9, Triage::Accept), flagged]);
    t.export();
    t.edit("a", |v| draw(v, "dog", [40.0, 10.0, 60.0, 26.0]));
    let r = t.import_unchecked_too();
    assert_eq!((counts(&r), r.notes.len()), (IMPORTED, 0), "{r:?}");
    let l = t.labels("a");
    assert_eq!(labelled(&l), ["dog", "person"]);
    assert_eq!(l.rejected().count(), 1);
    assert!(negatives(&t, "a").is_empty());
}

/// A box drawn in Review after the export goes with the labels Import anyway replaces; that is told.
#[test]
fn a_box_drawn_after_the_export_is_told_when_it_is_replaced() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.review("a", add_dog);
    t.edit("a", relabel);
    let r = t.anyway(&t.import().clashes);
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
    says(&r, 1, 1);
}

/// A frame reviewed since is a question also for an unchecked file: a person saved it with the box a
/// run accepted at a parked spot.
#[test]
fn an_unchecked_file_of_a_reviewed_frame_is_a_clash() {
    let t = Trip::new();
    t.frame("a", vec![auto_box("person", 0.9, Triage::Accept)]);
    t.export();
    let mut car = at(auto_box("car", 0.9, Triage::Accept), CAR);
    car.state = BoxState::Accepted;
    car.reason = Some(super::super::spots::PARKED_REASON.into());
    t.review("a", |f| f.boxes.push(car));
    t.edit("a", relabel);
    let r = t.import_unchecked_too();
    assert_eq!(clash(&r).why, ClashWhy::ChangedSinceExport);
}

/// The log names each frame with a box left out, also of an import that was stopped and gives no
/// report. It holds no label: the diagnostics zip takes the log.
#[test]
fn a_frame_with_boxes_left_out_is_in_the_log() {
    use tracing_subscriber::layer::SubscriberExt as _;
    let t = Trip::new();
    for stem in ["a", "b"] {
        let flagged = at(auto_box("dog", 0.4, Triage::Review), DOG);
        t.frame(stem, vec![auto_box("person", 0.9, Triage::Accept), flagged]);
    }
    t.export();
    for stem in ["a", "b"] {
        t.edit(stem, check);
    }
    // Two subscribers in the process: with one, a line first met on another test's thread is off.
    let _second = tracing::Dispatch::new(tracing_subscriber::registry());
    let logged = crate::logbuf::LogBuffer::new(1000);
    let _here =
        tracing::subscriber::set_default(tracing_subscriber::registry().with(logged.clone()));
    let looked = Cell::new(0usize);
    let stopped = import(&t.request(None), &|done, _| looked.set(done), &|| {
        looked.get() >= 1
    });
    assert!(export::is_stopped(&stopped.unwrap_err()));
    let mut lines = logged.since(0, None, 1000).entries;
    lines.retain(|e| e.message.contains("left out"));
    assert_eq!(lines.len(), 1, "{lines:?}");
    let (level, text) = (lines[0].level, &lines[0].message);
    assert_eq!(level, "WARN");
    assert!(
        text.contains("ir/cam/2026-10-21/a.jpg: 1 box(es)"),
        "{text}"
    );
    assert!(!text.contains("dog") && !text.contains("40"), "{text}");
}

#[test]
fn a_decision_made_on_an_unreviewed_frame_is_review_work_too() {
    let decisions: [fn(&mut LabelFile); 5] = [
        add_dog,
        |f| f.boxes[0].state = BoxState::Rejected,
        |f| {
            f.boxes[0].model_label = Some("person".into());
            f.boxes[0].label = "raccoon".into();
        },
        |f| f.empty_confirmed = true,
        |f| f.status = Status::Skipped,
    ];
    for (i, decide) in decisions.into_iter().enumerate() {
        let t = Trip::new();
        let model = LabelBox {
            source: Source::Model,
            state: BoxState::Pending,
            ..human("person", PERSON)
        };
        t.frame("a", vec![model]);
        t.export();
        t.change("a", decide);
        t.edit("a", check);
        let before = t.labels("a");
        let r = t.import();
        assert_eq!(counts(&r), CLASH, "decision {i}: {r:?}");
        assert_eq!(t.labels("a"), before);
    }
}

#[test]
fn import_anyway_takes_the_listed_files_at_their_revision() {
    let t = Trip::new();
    for stem in ["a", "b"] {
        t.reviewed(stem);
    }
    t.export();
    for stem in ["a", "b"] {
        t.review(stem, add_dog);
        t.edit(stem, relabel);
    }
    let r = t.import();
    assert_eq!(r.clashes.len(), 2, "{r:?}");
    // Saved again since the list was made: listed again, with the new revision.
    t.review("a", |f| f.boxes[0].difficult = true);
    let again = t.anyway(&r.clashes[..1]);
    let c = clash(&again);
    assert_eq!(c.why, ClashWhy::ChangedSinceListed);
    assert_ne!(c.revision, r.clashes[0].revision);
    assert_eq!(labelled(&t.labels("a")), ["dog", "person"]);
    // Also when the new save says what was exported: what was agreed to is that revision.
    t.review("a", |f| f.boxes = vec![human("person", PERSON)]);
    assert_eq!(counts(&t.anyway(&again.clashes)), CLASH);
    t.review("a", add_dog);
    let again = t.anyway(&again.clashes);
    // With that one it is imported, and the file not named stays a clash.
    let done = t.anyway(&again.clashes);
    assert_eq!(counts(&done), IMPORTED, "{done:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
    assert_eq!(labelled(&t.labels("b")), ["dog", "person"]);
    assert_eq!(
        counts(&t.anyway(&again.clashes)),
        SAME,
        "sent twice: it is already imported"
    );
    // The record knows the import: the next edit asks nothing.
    t.edit("a", |v| v["shapes"][0]["label"] = "cat".into());
    let r = t.import();
    assert_eq!((r.imported, r.clashes.len()), (1, 1), "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["cat"]);
    // An empty list is no file, never all of them.
    assert_eq!(counts(&t.anyway(&[])), [0; 5]);
}

#[test]
fn import_anyway_takes_only_names_in_the_folder() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.review("a", add_dog);
    t.edit("a", relabel);
    // The same file one folder up and one down.
    let name = Trip::json("a");
    std::fs::create_dir_all(t.x.join("sub")).unwrap();
    for other in [t.out.join(&name), t.x.join("sub").join(&name)] {
        std::fs::copy(t.x.join(&name), other).unwrap();
    }
    let rev = revision(&t.at("a").labels).unwrap();
    let absolute = t.x.join(&name).display().to_string();
    let bad = [
        format!("../{name}"),
        format!("sub/{name}"),
        format!("..\\{name}"),
        absolute,
        "..".into(),
        String::new(),
        RECORD_FILE.into(),
    ];
    let named: BTreeMap<String, String> = bad.iter().map(|n| (n.clone(), rev.clone())).collect();
    let r = t.run(&t.request(Some(&named)));
    assert_eq!((r.imported, r.errors.len()), (0, bad.len()), "{r:?}");
    assert!(r.errors.iter().all(|e| e.contains("no such file")), "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["dog", "person"]);
}

/// An export of an older version has no record: what already agrees is fine, the rest asks. Import
/// anyway then starts the record.
#[test]
fn an_export_without_a_record_asks_first() {
    let t = Trip::new();
    t.reviewed("a");
    t.reviewed("b");
    t.export();
    std::fs::remove_file(t.record()).unwrap();
    t.edit("a", relabel);
    let r = t.import();
    assert_eq!(counts(&r), [0, 1, 0, 0, 1], "{r:?}");
    assert_eq!(r.clashes[0].why, ClashWhy::NoRecord);
    assert_eq!(labelled(&t.labels("a")), ["person"]);
    assert_eq!(counts(&t.anyway(&r.clashes)), IMPORTED);
    t.edit("a", |v| v["shapes"][0]["label"] = "cat".into());
    assert_eq!(counts(&t.import()), [1, 1, 0, 0, 0]);
}

#[test]
fn a_record_that_cannot_be_used_asks_and_stays_as_it_is() {
    let version = |v: u32| format!(r#"{{"version": {v}, "frames": {{}}}}"#).into_bytes();
    let too_large = vec![b' '; usize::try_from(MAX_RECORD_BYTES).unwrap() + 1];
    for (bytes, says) in [
        (b"{\"version\": 1, \"fra".to_vec(), "is damaged"),
        (b"{\"version\": \"SECRET\"}".to_vec(), "is damaged"),
        (
            b"{\"version\": 1, \"frames\": \"SECRET\"}".to_vec(),
            "is damaged",
        ),
        (version(RECORD_VERSION + 1), "newer"),
        (version(RECORD_VERSION - 1), "version 0"),
        (too_large, "larger than"),
    ] {
        let t = Trip::new();
        t.reviewed("a");
        t.export();
        std::fs::write(t.record(), &bytes).unwrap();
        t.edit("a", relabel);
        let r = t.import();
        assert_eq!(clash(&r).why, ClashWhy::NoRecord);
        let note = r.notes.join("\n");
        assert!(note.contains(says) && note.contains("delete"), "{note}");
        assert!(!note.contains("SECRET"), "{note}");
        let r = t.anyway(&r.clashes);
        assert_eq!(counts(&r), IMPORTED, "{r:?}");
        assert!(std::fs::read(t.record()).unwrap() == bytes, "left as it is");
        // The way out: without it, the next import that asks starts a new one.
        std::fs::remove_file(t.record()).unwrap();
        assert_eq!(counts(&t.import()), SAME);
        t.edit("a", |v| v["shapes"][0]["label"] = "cat".into());
        let r = t.import();
        assert_eq!((counts(&r), r.notes.len()), (IMPORTED, 0), "{r:?}");
    }
}

/// Only a regular file is a record: nothing is read through a link, and nothing waits on a pipe.
#[test]
fn a_record_that_is_no_regular_file_is_not_read() {
    type Place = fn(&Path, &Path);
    let places: &[Place] = &[
        |at, _| std::fs::create_dir(at).unwrap(),
        #[cfg(unix)]
        |at, elsewhere| std::os::unix::fs::symlink(elsewhere, at).unwrap(),
        #[cfg(unix)]
        |at, _| {
            let made = std::process::Command::new("mkfifo").arg(at).status();
            assert!(made.unwrap().success());
        },
    ];
    for place in places {
        let t = Trip::new();
        t.reviewed("a");
        t.export();
        let elsewhere = t.out.join("elsewhere.json");
        std::fs::rename(t.record(), &elsewhere).unwrap();
        place(&t.record(), &elsewhere);
        t.edit("a", relabel);
        let r = t.import();
        assert_eq!(clash(&r).why, ClashWhy::NoRecord);
        assert!(r.notes[0].contains("not a regular file"), "{r:?}");
    }
}

/// The largest record an import takes files for is read back.
#[test]
fn a_record_of_the_most_files_is_under_the_cap() {
    let name = format!("night.{}.2026-10-21.{}.jpg", "c".repeat(64), "s".repeat(64));
    assert!(parse_flat_name(&name).is_some());
    let mut one = ExportRecord::default();
    let empty = one.to_bytes().unwrap().len();
    let shown: Vec<Rect> = (0..40u8)
        .map(|x| {
            (
                "person".into(),
                [f32::from(x), 0.0, 60.0, 40.0],
                None,
                false,
            )
        })
        .collect();
    one.set(name, Entry::of(None, &shown, false).unwrap());
    let entry = (one.to_bytes().unwrap().len() - empty + 1) as u64;
    assert!(entry * (MAX_IMPORT_FILES as u64) < MAX_RECORD_BYTES);
}

/// The labels are what counts: a record that cannot be saved is a note, and only when there was
/// something to remember.
#[cfg(unix)]
#[test]
fn a_folder_that_cannot_be_written_still_imports() {
    use std::os::unix::fs::PermissionsExt as _;
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.edit("a", relabel);
    let mode = |m| std::fs::set_permissions(&t.x, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o555);
    let as_root = std::fs::write(t.x.join("probe"), b"").is_ok();
    let r = t.import();
    // Now the frame is what the file says, and the record still says otherwise.
    let again = t.import();
    mode(0o755);
    if as_root {
        return; // root writes anywhere
    }
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert!(r.notes[0].contains("the labels are saved"), "{r:?}");
    assert_eq!((counts(&again), again.notes.len()), (SAME, 0), "{again:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
}

#[test]
fn a_class_gone_since_the_export_is_an_error_only_for_an_edited_file() {
    let mut t = Trip::new();
    t.reviewed("a");
    t.export();
    t.classes.retain(|c| c != "person");
    assert_eq!(counts(&t.import()), UNTOUCHED);
    t.edit("a", |v| v["shapes"][0]["difficult"] = true.into());
    let r = t.import();
    assert_eq!((r.imported, r.clashes.len()), (0, 0));
    assert!(r.errors[0].contains("not in the class list"), "{r:?}");
}

/// A damaged label file is an error for that file, also for an import anyway, and stays.
#[test]
fn a_damaged_label_file_is_an_error_and_stays() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.edit("a", relabel);
    let path = t.at("a").labels;
    std::fs::write(&path, b"{ damaged").unwrap();
    let named = BTreeMap::from([(Trip::json("a"), revision(&path).unwrap())]);
    for r in [t.import(), t.run(&t.request(Some(&named)))] {
        assert_eq!((r.imported, r.errors.len()), (0, 1), "{r:?}");
        assert_eq!(std::fs::read(&path).unwrap(), b"{ damaged");
    }
}

/// N22: X-AnyLabeling marks an image as failed with `"checked": "failed"`.
#[test]
fn a_file_marked_failed_is_counted_and_never_imported() {
    for (mark, says) in [
        (serde_json::json!("failed"), "1 file(s) marked as failed"),
        (serde_json::json!("later"), "`checked` is \"later\""),
        (serde_json::json!(1), "`checked` is 1"),
    ] {
        let t = Trip::new();
        t.reviewed("a");
        t.export();
        t.edit("a", |v| {
            relabel(v);
            v["checked"] = mark.clone();
        });
        for r in [t.import(), t.import_unchecked_too()] {
            assert_eq!(counts(&r), UNCHECKED, "{r:?}");
            let said = [r.notes, r.warnings].concat();
            assert!(said.iter().any(|w| w.contains(says)), "{said:?}");
        }
        assert_eq!(labelled(&t.labels("a")), ["person"]);
    }
}

/// A file nobody edited holds nothing new: a frame decided in Review since is skipped, not asked
/// about, and only one nobody touched is approved.
#[test]
fn importing_unchecked_files_too_never_asks_about_an_unedited_file() {
    let t = Trip::new();
    for stem in ["a", "b", "c"] {
        t.frame(stem, vec![auto_box("person", 0.9, Triage::Accept)]);
    }
    t.export();
    t.review("b", add_dog);
    t.change("c", |f| f.status = Status::Skipped);
    let before = t.labels("b");
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), [1, 0, 2, 0, 0], "{r:?}");
    assert_eq!(t.labels("a").status, Status::Reviewed);
    assert_eq!(t.labels("b"), before);
    assert_eq!(t.labels("c").status, Status::Skipped);
    // Edited there too: now it is a question.
    t.edit("b", relabel);
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), [0, 1, 1, 0, 1], "{r:?}");
}

/// The bulk rejects of an unreviewed frame are not in the labels fingerprint (an auto-label run
/// rejects by score too), but a shape of the file must not bring such a box back.
#[test]
fn a_box_rejected_in_bulk_since_the_export_does_not_come_back() {
    use super::super::{RejectReason, bulk, stacks};
    type Reject = fn(&mut LabelFile);
    let rejects: [Reject; 3] = [
        |f| {
            f.boxes[1].state = BoxState::Rejected;
            f.boxes[1].reason = Some(bulk::LOW_SCORE_REASON.into());
        },
        |f| {
            f.boxes[1].state = BoxState::Rejected;
            f.boxes[1].reason = Some(bulk::OTHER_CLASS_REASON.into());
        },
        |f| {
            f.boxes[1].state = BoxState::Rejected;
            f.boxes[1].reason = Some(stacks::DUPLICATE_REASON.into());
            f.boxes[1].reject_reason = Some(RejectReason::Duplicate);
        },
    ];
    let frame = |t: &Trip| {
        let mut second = auto_box("person", 0.9, Triage::Accept);
        second.bbox[0] += 0.5; // stacked on the first
        t.frame("a", vec![auto_box("person", 0.9, Triage::Accept), second]);
        t.export();
    };
    for (i, reject) in rejects.into_iter().enumerate() {
        let t = Trip::new();
        frame(&t);
        t.change("a", reject);
        let before = t.labels("a");
        let r = t.import_unchecked_too();
        assert_eq!(counts(&r), UNTOUCHED, "reject {i}: {r:?}");
        t.edit("a", check);
        let r = t.import();
        assert_eq!(clash(&r).why, ClashWhy::ChangedSinceExport, "reject {i}");
        assert_eq!(t.labels("a"), before);
        // The file without that box: the reject and the edit agree, nothing to ask.
        t.edit("a", |v| {
            v["shapes"].as_array_mut().unwrap().pop();
        });
        assert_eq!(counts(&t.import()), IMPORTED, "reject {i}");
        assert_eq!(t.labels("a").training().count(), 1);
    }
    // A dismissal is a labelers run's, nobody's decision.
    let t = Trip::new();
    frame(&t);
    t.change("a", |f| {
        f.boxes[1].state = BoxState::Rejected;
        f.boxes[1].reason = Some(bulk::DISMISSED_REASON.into());
    });
    t.edit("a", check);
    assert_eq!(counts(&t.import()), IMPORTED);
}

/// A shape is the live one of two boxes in its place, so a duplicate rejected before the export does
/// not count as brought back.
#[test]
fn a_shape_is_the_live_box_and_not_its_rejected_twin() {
    for shift in [0.0, 0.004] {
        let t = Trip::new();
        let live = auto_box("person", 0.9, Triage::Accept);
        let mut twin = live.clone();
        twin.state = BoxState::Rejected;
        twin.reason = Some(super::super::stacks::DUPLICATE_REASON.into());
        let mut live_too = live.clone();
        live_too.bbox[0] += shift; // still the same hundredth of a pixel
        t.frame("a", vec![live_too, twin.clone()]);
        t.frame("b", vec![twin, live]);
        t.export();
        assert_eq!(t.import_unchecked_too().imported, 2, "shift {shift}");
        for stem in ["a", "b"] {
            let f = t.labels(stem);
            assert_eq!((f.boxes.len(), f.training().count()), (2, 1), "{f:?}");
        }
    }
}

/// Another label over a rejected box is a new decision: the reject does not come back.
#[test]
fn another_label_over_a_rejected_box_is_imported() {
    let t = Trip::new();
    t.frame("a", vec![auto_box("person", 0.9, Triage::Accept)]);
    t.export();
    t.change("a", |f| {
        f.boxes[0].state = BoxState::Rejected;
        f.boxes[0].reason = Some(super::super::bulk::LOW_SCORE_REASON.into());
    });
    t.edit("a", relabel);
    t.edit("a", check);
    let r = t.import();
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
}

/// Without its label file a reviewed frame has no work of Review to protect: the file, unedited, is
/// offered, and Import anyway restores the labels.
#[test]
fn a_reviewed_frame_whose_label_file_is_gone_can_be_restored() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    let before = t.labels("a");
    std::fs::remove_file(t.at("a").labels).unwrap();
    let r = t.import();
    assert_eq!(clash(&r).why, ClashWhy::ChangedSinceExport);
    assert!(!t.at("a").labels.exists(), "asked first");
    let r = t.anyway(&r.clashes);
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    let now = t.labels("a");
    assert_eq!(
        (now.status, labelled(&now)),
        (before.status, labelled(&before))
    );
}

/// Both sides made the same change; the import then knows it, so later Review work stays.
#[test]
fn a_file_that_says_the_same_is_known_from_then_on() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    t.edit("a", relabel);
    t.review("a", |f| f.boxes = vec![human("raccoon", PERSON)]);
    assert_eq!(counts(&t.import()), SAME);
    t.review("a", add_dog);
    assert_eq!(counts(&t.import()), UNTOUCHED);
    assert_eq!(labelled(&t.labels("a")), ["dog", "raccoon"]);
}

/// The export's pre-fill of a model's own class name is the same as no label file.
#[test]
fn a_respelled_class_without_a_label_file_is_no_clash() {
    let t = Trip::new();
    t.unsaved("a", Some("motorbike"));
    t.export();
    t.edit("a", check);
    let r = t.import();
    assert_eq!(counts(&r), IMPORTED, "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["motorcycle"]);
}

#[test]
fn a_second_file_for_a_frame_is_an_error_and_changes_nothing() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    let (file, backup) = (Trip::json("a"), Trip::json("a_old"));
    std::fs::copy(t.x.join(&file), t.x.join(&backup)).unwrap();
    t.edit("a", relabel);
    let second = |r: &ImportReport, of: &str, used: &str, what: &str| {
        assert_eq!(r.errors.len(), 1, "{r:?}");
        let e = &r.errors[0];
        assert!(
            e.starts_with(of)
                && e.contains("a second file")
                && e.ends_with(&format!("; {used} is {what}")),
            "{e}"
        );
    };
    // The frame's own file is the one named as exported, whatever comes first or is asked for.
    for (imported, same) in [(1, 0), (0, 1)] {
        let r = t.import();
        assert_eq!((r.imported, r.same, r.clashes.len()), (imported, same, 0));
        second(&r, &backup, &file, "the frame's file");
        assert_eq!(labelled(&t.labels("a")), ["raccoon"]);
    }
    let rev = revision(&t.at("a").labels).unwrap();
    let named = BTreeMap::from([(backup.clone(), rev)]);
    let r = t.run(&t.request(Some(&named)));
    assert_eq!(r.imported, 0);
    second(&r, &backup, &file, "the frame's file");
    // Neither has that name: the first is used.
    let first = Trip::json("a_new");
    std::fs::rename(t.x.join(&file), t.x.join(&first)).unwrap();
    t.edit("a_new", |v| v["shapes"][0]["label"] = "cat".into());
    let r = t.import();
    assert_eq!((r.imported, r.clashes.len()), (1, 0), "{r:?}");
    second(&r, &backup, &first, "used");
    assert_eq!(labelled(&t.labels("a")), ["cat"]);
}

#[test]
fn a_damaged_file_of_a_frame_is_an_error_and_other_json_is_not() {
    let t = Trip::new();
    t.reviewed("a");
    t.export();
    for (name, text) in [
        (Trip::json("a"), "{\"shapes\": \"SECRET\""),
        ("export.json".into(), "{}"),
        ("notes.json".into(), "not json"),
    ] {
        std::fs::write(t.x.join(name), text).unwrap();
    }
    let r = t.import();
    assert_eq!((r.imported, r.errors.len()), (0, 1), "{r:?}");
    let e = &r.errors[0];
    assert!(
        e.starts_with(&Trip::json("a")) && !e.contains("SECRET"),
        "{e}"
    );
    assert_eq!(labelled(&t.labels("a")), ["person"]);
}

#[test]
fn an_unchecked_file_with_no_shapes_never_confirms_a_frame_empty() {
    let t = Trip::new();
    // Every box of this unreviewed frame is flagged, so the export writes no shape.
    t.frame("flagged", vec![auto_box("person", 0.4, Triage::Review)]);
    t.unsaved("unseen", None);
    t.export();
    let before = t.labels("flagged");
    let r = t.import_unchecked_too();
    assert_eq!(counts(&r), [0, 0, 0, 2, 0], "{r:?}");
    assert_eq!(t.labels("flagged"), before, "left alone");
    assert_eq!(t.at("unseen").labels().unwrap(), None, "no label file made");
    assert!(r.notes[0].contains("no boxes"), "{r:?}");
    // A file X-AnyLabeling marked checked says the frame is empty: a reviewer looked.
    for stem in ["flagged", "unseen"] {
        t.edit(stem, check);
    }
    assert_eq!(counts(&t.import()), [2, 0, 0, 0, 0]);
    let l = t.labels("unseen");
    assert!(l.empty_confirmed && l.status == Status::Reviewed);
}

/// Audit 2026-11 phase 1: a stop between two files ends the import there; the files done are
/// saved and the error says how far it got. The record is saved too, so the next import asks
/// nothing about them.
#[test]
fn a_stopped_import_keeps_the_frames_it_did_and_says_so() {
    let t = Trip::new();
    for stem in ["a", "b", "c"] {
        t.reviewed(stem);
    }
    t.export();
    for stem in ["a", "b", "c"] {
        t.edit(stem, relabel);
    }
    let looked = Cell::new(0usize);
    // Stop once the first file is done.
    let e = import(&t.request(None), &|done, _| looked.set(done), &|| {
        looked.get() >= 1
    })
    .unwrap_err();
    assert!(export::is_stopped(&e), "{e:#}");
    let text = format!("{e:#}");
    assert!(text.contains("after 1 of 3 files"), "{text}");
    assert!(text.contains("1 frame(s) imported"), "{text}");
    assert_eq!(labelled(&t.labels("a")), ["raccoon"], "the first is saved");
    for stem in ["b", "c"] {
        assert_eq!(labelled(&t.labels(stem)), ["person"]);
    }
    // Changed in Review before the import is run again: that work stays.
    t.review("a", add_dog);
    let r = t.import();
    assert_eq!(counts(&r), [2, 0, 1, 0, 0], "{r:?}");
    assert_eq!(labelled(&t.labels("a")), ["dog", "raccoon"]);
}

#[test]
fn an_import_cannot_lose_a_box_written_while_it_runs() {
    use std::sync::atomic::{AtomicBool, Ordering};
    const IMPORTS: usize = 120;
    let t = Trip::new();
    t.reviewed("race");
    t.export();
    let (stop, path) = (AtomicBool::new(false), t.at("race").labels);
    // The rejected boxes a concurrent writer adds, one at a time. An import keeps them (a pending
    // one it leaves out: `leave_out_unseen`). Their number stays well under `MAX_BOXES`.
    // Counted under the lock, so that no read is open while an import renames (Windows).
    let boxes = || {
        let mut n = 0;
        super::super::update(&path, |f| {
            let boxes = f.unwrap().boxes;
            n = boxes.iter().filter(|b| b.source == Source::Model).count();
            Ok(None)
        })
        .unwrap();
        n
    };
    let mut added = 0usize;
    std::thread::scope(|s| {
        s.spawn(|| {
            // Every import has an edit to write, away from the writer's boxes.
            for i in 0..IMPORTS {
                let label = if i % 2 == 0 { "dog" } else { "cat" };
                t.edit("race", |v| v["shapes"][0]["label"] = label.into());
                let r = t.import();
                assert_eq!(counts(&r), IMPORTED, "import {i}: {r:?}");
            }
            stop.store(true, Ordering::SeqCst);
        });
        while !stop.load(Ordering::SeqCst) && added < 300 {
            t.change("race", |f| {
                f.boxes.push(LabelBox {
                    source: Source::Model,
                    state: BoxState::Rejected,
                    reason: Some(super::super::bulk::LOW_SCORE_REASON.into()),
                    ..human("person", [50.0, 1.0, 60.0, 5.0 + (added % 40) as f32])
                });
            });
            added += 1;
            assert_eq!(boxes(), added, "a box written during an import was lost");
        }
    });
    assert!(added > 1, "both sides wrote");
    assert_eq!(boxes(), added);
}

/// The fingerprints are stored in people's folders: another formula needs a new
/// [`RECORD_VERSION`], or every export made before would clash or, worse, match.
#[test]
fn the_fingerprints_of_this_version_do_not_change() {
    let rects = [("dog".to_string(), DOG, Some(0.5), false)];
    let mut f = LabelFile {
        status: Status::Reviewed,
        boxes: vec![human("dog", DOG), human("person", PERSON)],
        ..LabelFile::default()
    };
    let of = |f: Option<&LabelFile>, rects: &[Rect], checked| {
        serde_json::to_value(Entry::of(f, rects, checked).unwrap()).unwrap()
    };
    let want = of(Some(&f), &rects, true);
    assert_eq!(
        want,
        serde_json::json!({"labels": "00d45acb4ddc6fcc", "shapes": "6a8f5e0582b4e6d7", "reviewed": true,
            "shown": "0396e7f7 90300a82"})
    );
    // Order, a move under a hundredth of a pixel and what is no decision change nothing.
    f.boxes.reverse();
    f.boxes[0].bbox[0] += 0.001;
    f.auto_run = Some(AutoRun {
        at: "t".into(),
        labeler: "l".into(),
        classes: vec![],
    });
    f.overlaps_checked = true;
    f.reviewed_at = Some("later".into());
    let scored = [("dog".to_string(), DOG, None, false)];
    assert_eq!(of(Some(&f), &scored, true), want);
    // The boxes shown are listed for an unreviewed frame too, sorted.
    let two = [rects[0].clone(), ("person".to_string(), PERSON, None, true)];
    assert_eq!(of(None, &two, false)["shown"], "0396e7f7 c05b87fa");
    // No file is an unreviewed one nobody worked on.
    assert_eq!(
        of(None, &rects, false),
        of(Some(&LabelFile::default()), &rects, false)
    );
}
