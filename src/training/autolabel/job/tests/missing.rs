//! `missing_only` runs.

use super::*;
use crate::collect::labels::export::flat_name;
use crate::collect::labels::{LabelBox, LabelFile};
use crate::collect::layout;

/// A reviewed file with an accepted model box per `(label, bbox)`.
fn reviewed(boxes: &[(&str, [f32; 4])]) -> LabelFile {
    LabelFile {
        status: Status::Reviewed,
        boxes: boxes
            .iter()
            .map(|(label, bbox)| LabelBox {
                label: (*label).into(),
                bbox: *bbox,
                source: Source::Model,
                score: Some(0.9),
                state: BoxState::Accepted,
                origin: Some(labels::Origin::Prediction),
                reason: None,
                model_label: None,
                orig_bbox: None,
                difficult: false,
                reject_reason: None,
                auto: Default::default(),
            })
            .collect(),
        ..LabelFile::default()
    }
}

fn put(dir: &Path, rel: &str, f: &LabelFile) {
    labels::write(&Frame::resolve(dir, rel).unwrap().labels, f).unwrap();
}

fn bytes(dir: &Path, rel: &str) -> Vec<u8> {
    std::fs::read(Frame::resolve(dir, rel).unwrap().labels).unwrap()
}

/// A planned run of the model `name`, on `cfg`, with `detector`.
fn plan(
    cfg: &Config,
    name: &str,
    filter: &str,
    detector: Arc<dyn Detector>,
) -> Result<AutolabelJob> {
    let mut req = AutolabelRequest::new(FrameFilter::parse(filter, "unreviewed")?);
    req.with_model = Some(name.into());
    req.missing_only = true;
    let mut job = plan_autolabel(cfg, req, &no_gpu())?;
    job.detector = Some(detector);
    Ok(job)
}

fn fake(dets: &[(&str, Vec<Det>)]) -> Arc<dyn Detector> {
    Arc::new(FakeDetector::new(
        dets.iter()
            .map(|(rel, d)| ((*rel).to_string(), d.clone()))
            .collect(),
    ))
}

/// The default model trained in run `id` on `rels`: its provenance and `train.txt`, each frame
/// repeated as balancing does, under source prefixes as the dataset writes them.
fn trained_on(cfg: &Config, id: &str, rels: &[&str]) {
    let entry = cfg.models.first().unwrap();
    let path = cfg.data_path(&entry.path);
    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        path.with_file_name(format!("{stem}.provenance.json")),
        serde_json::json!({"run_id": id}).to_string(),
    )
    .unwrap();
    let data = crate::training::training_dir(cfg).join(id).join("data");
    std::fs::create_dir_all(&data).unwrap();
    let mut text = String::new();
    for (i, rel) in rels.iter().enumerate() {
        let flat = flat_name(&layout::parse_rel(rel).unwrap());
        for _ in 0..3 {
            text.push_str(&format!("./images/s{i}-{flat}\n"));
        }
    }
    std::fs::write(data.join("train.txt"), text).unwrap();
}

const CAR: [f32; 4] = [1.0, 1.0, 30.0, 20.0];
const SPOT: [f32; 4] = [35.0, 20.0, 60.0, 46.0];

#[test]
fn plan_forces_every_frame_and_raises_the_defaults() {
    let t = tmp("missing-plan");
    let cfg = config(&t.0);
    let job = plan(&cfg, "IPcam-general", "", fake(&[])).unwrap();
    let f = &job.request.frames;
    assert_eq!(f.query["status"], "any");
    assert_eq!(f.query["source"], "all");
    assert_eq!(f.limit, crate::training::autolabel::MAX_LIMIT);
    assert_eq!(job.request.threshold, 0.5);
    assert!(
        job.title()
            .starts_with("find missing labels with IPcam-general")
    );
    // What a page posts: the queue's filters and its own status.
    let job = plan(
        &cfg,
        "IPcam-general",
        "status=reviewed,source=queue,scene=ir,limit=50",
        fake(&[]),
    )
    .unwrap();
    let f = &job.request.frames;
    assert_eq!(f.query["status"], "any");
    assert_eq!(f.query["source"], "all");
    assert_eq!(f.query["scene"], "ir", "other filters stay");
    assert_eq!(f.limit, 50, "a limit somebody chose stays");
    // A threshold somebody chose stays.
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("IPcam-general".into());
    req.missing_only = true;
    req.threshold = 0.7;
    let job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    assert_eq!(job.request.threshold, 0.7);
    // A normal run is not changed.
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("IPcam-general".into());
    let job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    assert_eq!(job.request.frames.query["status"], "unreviewed");
    assert_eq!(job.request.frames.limit, 200);
    assert!((job.request.threshold - 0.3).abs() < 1e-6);
    // Bad requests are refused before anything else.
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.missing_only = true;
    let e = plan_autolabel(&cfg, req, &no_gpu())
        .unwrap_err()
        .to_string();
    assert!(e.contains("--with-model"), "{e}");
}

#[test]
fn only_frames_gaining_a_box_are_written() {
    let t = tmp("missing-write");
    let rels = frames(&t.0, 6, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // Gains a box.
    let mut gains = reviewed(&[("person", SPOT)]);
    gains.overlaps_checked = true;
    put(&dir, &rels[0], &gains);
    // The detection is the labelled object, under the other vehicle name.
    put(&dir, &rels[1], &reviewed(&[("truck", CAR)]));
    // The model trained on this one.
    put(&dir, &rels[2], &reviewed(&[("person", SPOT)]));
    // Confirmed empty.
    let mut empty = reviewed(&[]);
    empty.empty_confirmed = true;
    put(&dir, &rels[3], &empty);
    // Skipped.
    let mut skipped = reviewed(&[]);
    skipped.status = Status::Skipped;
    put(&dir, &rels[4], &skipped);
    // rels[5]: no label file.
    trained_on(&cfg, "20261031-1", &[&rels[2]]);
    let before: Vec<Vec<u8>> = (1..5).map(|i| bytes(&dir, &rels[i])).collect();
    // Frames reviewed under "all collected": not in the queue file, and still reached.
    let queue_file = dir.join(layout::REVIEW_QUEUE_FILE);
    std::fs::remove_file(&queue_file).unwrap();
    let car = || vec![det("car", 0.9, CAR)];
    let detector = fake(&[
        (&rels[0], car()),
        (&rels[1], car()),
        (&rels[2], car()),
        (&rels[3], car()),
        (&rels[4], car()),
        (&rels[5], car()),
    ]);
    let mut job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    // The reviewed frames only (`unreviewed_frames_take_the_model_as_a_labeler_...` has the
    // others): rels[5] has no label file and must get none.
    job.request.missing_unreviewed = false;
    // The preview walks the frames as the run does, the training record included.
    let p = job.preview().unwrap();
    assert_eq!(p.matched, 3, "{p:?}");
    assert_eq!((p.taken, p.skipped_trained, p.skipped_done), (2, 1, 0));
    assert!(p.frames.contains(&rels[0]) && p.frames.contains(&rels[1]));
    assert!(!p.frames.contains(&rels[2]), "trained on");
    let mut short = job.clone();
    short.request.frames.limit = 1;
    let cut = short.preview().unwrap();
    assert_eq!((cut.taken, cut.over_limit), (1, 1), "{cut:?}");
    assert_eq!(cut.skipped_trained, 1, "past the limit too: {cut:?}");
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(rep["missing_only"], true, "{rep}");
    assert_eq!(rep["skipped_trained"], p.skipped_trained, "{rep}");
    assert_eq!(rep["frames"], p.taken, "{rep}");
    assert_eq!(rep["frames"], 2, "reviewed, not trained on: {rep}");
    assert_eq!(rep["skipped_trained"], 1, "{rep}");
    assert_eq!(rep["proposals"], 2, "{rep}");
    assert_eq!(rep["candidates"], 1, "{rep}");
    assert_eq!(rep["added"], 1, "{rep}");
    assert_eq!(rep["dropped"], 1, "{rep}");
    assert_eq!(rep["reopened"], 1, "{rep}");
    assert_eq!(rep["disagreements"], 0, "{rep}");
    let summary = &out.summary;
    assert!(summary.contains("1 candidate boxes"), "{summary}");
    assert!(summary.contains("1 frames reopened"), "{summary}");
    assert!(
        summary.contains("leave exports until you save"),
        "{summary}"
    );
    // Untouched frames are byte-identical, and no file appears for a frame without one.
    let after: Vec<Vec<u8>> = (1..5).map(|i| bytes(&dir, &rels[i])).collect();
    assert_eq!(before, after);
    assert!(!Frame::resolve(&dir, &rels[5]).unwrap().labels.exists());
    // The changed frame.
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(
        f.disagreement.as_deref(),
        Some("re-label by IPcam-general: 1 new box")
    );
    assert!(!f.overlaps_checked);
    assert_eq!(f.auto_run, None, "no marker");
    assert_eq!(f.boxes.len(), 2);
    assert_eq!(f.boxes[1].state, BoxState::Pending);
    assert_eq!(f.boxes[1].auto.triage, Some(Triage::Review));
    // Only that frame was queued.
    let queued: Vec<String> = layout::read_review(&queue_file)
        .into_iter()
        .map(|l| l.frame)
        .collect();
    assert_eq!(queued, [rels[0].clone()]);
    // A save through the page's normalisation takes it back to reviewed, boxes accepted.
    let classes = cfg.collect.classes.clone();
    let mut f = f;
    f.status = Status::Reviewed;
    f.boxes
        .iter_mut()
        .for_each(|b| b.state = BoxState::Accepted);
    let saved = labels::normalize(f, &classes, 64, 48, "2026-11-04T00:00:00.000Z").unwrap();
    assert_eq!(saved.training().count(), 2);
    assert_eq!(saved.disagreement, None);
}

#[test]
fn unreviewed_frames_take_the_model_as_a_labeler_unless_it_saw_them() {
    let t = tmp("missing-unreviewed");
    let rels = frames(&t.0, 5, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // rels[0]: no label file. rels[1]: a pending box of a labelers run, with its marker.
    let mut open = reviewed(&[("car", CAR)]);
    open.status = Status::Unreviewed;
    open.boxes[0].state = BoxState::Pending;
    open.boxes[0].source = Source::Auto;
    open.boxes[0].origin = None;
    open.boxes[0].auto.labelers.insert("gdino".into(), 0.41);
    open.boxes[0].auto.triage = Some(Triage::Review);
    open.auto_run = Some(labels::AutoRun {
        at: "2026-11-01T00:00:00Z".into(),
        labeler: "mm-gdino-tiny + rfdetr-large".into(),
        classes: Vec::new(),
    });
    put(&dir, &rels[1], &open);
    // rels[2]: validated on, rels[3]: trained on (both unreviewed), rels[4]: reviewed.
    put(&dir, &rels[4], &reviewed(&[("car", CAR)]));
    trained_on(&cfg, "20261031-2", &[&rels[3]]);
    let data = crate::training::training_dir(&cfg)
        .join("20261031-2")
        .join("data");
    let flat = flat_name(&layout::parse_rel(&rels[2]).unwrap());
    std::fs::write(data.join("valid.txt"), format!("./images/s0-{flat}\n")).unwrap();
    let car = || vec![det("car", 0.9, CAR)];
    let detector = fake(&[
        (&rels[0], car()),
        (&rels[1], car()),
        (&rels[2], car()),
        (&rels[3], car()),
        (&rels[4], vec![det("car", 0.9, CAR)]),
    ]);
    let job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(rep["unreviewed_frames"], 2, "{rep}");
    assert_eq!(rep["unreviewed_added"], 1, "{rep}");
    assert_eq!(
        rep["skipped_trained"], 2,
        "trained on and validated on: {rep}"
    );
    assert!(
        out.summary.contains("on 2 unreviewed frames"),
        "{}",
        out.summary
    );
    // The new frame: a pending auto box with the model as its labeler, and no marker.
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(f.auto_run, None);
    let b = f.boxes.iter().find(|b| b.source == Source::Auto).unwrap();
    assert_eq!(b.state, BoxState::Pending);
    assert!(b.auto.labelers.contains_key("IPcam-general"), "{b:?}");
    // The labelers' box gains the model's vote; their marker stays.
    let f = labels_of(&dir, &rels[1]);
    assert_eq!(f.boxes.len(), 1);
    assert!(f.boxes[0].auto.labelers.contains_key("IPcam-general"));
    assert_eq!(f.auto_run, open.auto_run);
    // Frames it saw get no file; the reviewed one takes the reviewed path (its car covers it).
    assert!(!Frame::resolve(&dir, &rels[2]).unwrap().labels.exists());
    assert!(!Frame::resolve(&dir, &rels[3]).unwrap().labels.exists());
    assert_eq!(labels_of(&dir, &rels[4]).status, Status::Reviewed);
    // Off: the unreviewed frames are not looked at.
    let detector = fake(&[(&rels[0], car())]);
    let mut job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    job.request.missing_unreviewed = false;
    let before = bytes(&dir, &rels[0]);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["unreviewed_frames"], 0, "{}", out.result);
    assert_eq!(bytes(&dir, &rels[0]), before);
}

#[test]
fn reviewed_frames_keep_the_limit_and_unreviewed_ones_come_after_up_to_their_own_cap() {
    let t = tmp("missing-caps");
    let rels = frames(&t.0, 9, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // Three reviewed frames among nine; six unreviewed, more than the limit of 3.
    for rel in [&rels[1], &rels[4], &rels[7]] {
        put(&dir, rel, &reviewed(&[("car", CAR)]));
    }
    let detector = fake(&[]);
    let job = plan(&cfg, "IPcam-general", "limit=3", detector.clone()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!(
        (p.taken, p.taken_unreviewed, p.taken_by_status.reviewed),
        (9, 6, 3),
        "every reviewed frame, then the unreviewed ones: {p:?}"
    );
    assert!(
        p.summary
            .contains("Of them 3 reviewed or sent back (limit 3), then 6 unreviewed"),
        "{}",
        p.summary
    );
    // The reviewed frames come first in the run's list.
    let first: BTreeSet<&String> = p.frames.iter().take(3).collect();
    assert_eq!(first, [&rels[1], &rels[4], &rels[7]].into_iter().collect());
    // Their own cap.
    let mut capped = plan(&cfg, "IPcam-general", "limit=3", detector.clone()).unwrap();
    capped.request.missing_unreviewed_limit = 2;
    let p = capped.preview().unwrap();
    assert_eq!((p.taken, p.taken_unreviewed), (5, 2), "{p:?}");
    // The limit takes every reviewed frame, so raising it brings none of the other four.
    assert_eq!((p.over_limit, p.over_unreviewed_limit), (0, 4), "{p:?}");
    let cap = "4 more unreviewed frames stay out of this run, which takes at most 2 of them";
    assert!(p.warnings.iter().any(|w| w.starts_with(cap)), "{p:?}");
    assert!(
        !p.warnings.iter().any(|w| w.contains("Raise Limit")),
        "{p:?}"
    );
    let out = run_job(&capped, &LabelFake::default()).unwrap();
    assert_eq!(
        (
            &out.result["taken_reviewed"],
            &out.result["taken_unreviewed"]
        ),
        (&3.into(), &2.into()),
        "{}",
        out.result
    );
    assert!(
        out.summary
            .contains("(3 reviewed or sent back, 2 unreviewed)"),
        "{}",
        out.summary
    );
    // A limit below the reviewed frames cuts them, never for an unreviewed one.
    let p = plan(&cfg, "IPcam-general", "limit=2", detector)
        .unwrap()
        .preview()
        .unwrap();
    assert_eq!(
        (p.taken_by_status.reviewed, p.taken_unreviewed),
        (2, 6),
        "{p:?}"
    );
    let partial = "Partial pass: limit 2 takes 2 of the 3 reviewed or sent-back frames, so 1 stay";
    assert!(p.warnings.iter().any(|w| w.starts_with(partial)), "{p:?}");
    assert!(
        p.warnings.iter().any(|w| w.contains("Raise Limit to 3")),
        "{p:?}"
    );
}

#[test]
fn a_frame_the_model_saw_never_takes_the_unreviewed_path_even_when_reopened_while_it_ran() {
    let t = tmp("missing-reopen-race");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // Both reviewed (the reviewed path takes validation frames); the model validated on rels[0].
    for rel in &rels {
        put(&dir, rel, &reviewed(&[("car", CAR)]));
    }
    trained_on(&cfg, "20261031-3", &[]);
    let data = crate::training::training_dir(&cfg)
        .join("20261031-3")
        .join("data");
    let flat = flat_name(&layout::parse_rel(&rels[0]).unwrap());
    std::fs::write(data.join("valid.txt"), format!("./images/s0-{flat}\n")).unwrap();
    // While the model runs, a reviewer sends both back to unreviewed (no note).
    let reopened = LabelFile {
        status: Status::Unreviewed,
        ..reviewed(&[("car", CAR)])
    };
    let detector = Arc::new(ReopeningDetector {
        dets: rels
            .iter()
            .map(|r| (r.clone(), vec![det("person", 0.9, SPOT)]))
            .collect(),
        rewrite: rels
            .iter()
            .map(|r| (Frame::resolve(&dir, r).unwrap().labels, reopened.clone()))
            .collect(),
    });
    let job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    assert_eq!(job.preview().unwrap().taken_by_status.reviewed, 2);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["unreviewed_frames"], 1, "{}", out.result);
    // The validation frame keeps what the reviewer left, no box of the model's.
    let saw = labels_of(&dir, &rels[0]);
    assert_eq!((saw.status, saw.boxes.len()), (Status::Unreviewed, 1));
    // The other one, now unreviewed, takes the model as a labeler.
    let other = labels_of(&dir, &rels[1]);
    assert_eq!(other.boxes.len(), 2, "{other:?}");
    assert!(other.boxes[1].auto.labelers.contains_key("IPcam-general"));
}

#[test]
fn a_missing_only_run_writes_no_vote_on_a_box_it_finds_again() {
    let t = tmp("missing-vote");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let mut f = reviewed(&[("car", CAR)]);
    f.boxes[0].auto.labelers.insert("gdino".into(), 0.41);
    put(&dir, &rels[0], &f);
    let before = bytes(&dir, &rels[0]);
    let detector = fake(&[(&rels[0], vec![det("car", 0.9, CAR)])]);
    let job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["votes"], 0, "{}", out.result);
    assert_eq!(out.result["dropped"], 1, "{}", out.result);
    assert!(!out.summary.contains("vote"), "{}", out.summary);
    assert_eq!(bytes(&dir, &rels[0]), before, "the file is not written");
}

#[test]
fn a_model_run_votes_on_boxes_it_finds_again_and_queues_no_frame_for_it() {
    let t = tmp("model-vote");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // A pending box of a labelers run, a reviewed box with evidence, an evidence-free car.
    let mut open = reviewed(&[("car", CAR)]);
    open.status = Status::Unreviewed;
    open.boxes[0].state = BoxState::Pending;
    open.boxes[0].source = Source::Auto;
    open.boxes[0].origin = None;
    open.boxes[0].auto.labelers.insert("gdino".into(), 0.41);
    open.boxes[0].auto.triage = Some(Triage::Review);
    put(&dir, &rels[0], &open);
    let mut done = reviewed(&[("car", CAR)]);
    done.boxes[0].auto.labelers.insert("gdino".into(), 0.41);
    put(&dir, &rels[1], &done);
    let plain = LabelFile {
        status: Status::Unreviewed,
        ..reviewed(&[("car", CAR)])
    };
    put(&dir, &rels[2], &plain);
    let queue_file = dir.join(layout::REVIEW_QUEUE_FILE);
    std::fs::remove_file(&queue_file).unwrap();

    let car = || vec![det("car", 0.9, CAR)];
    let mut req = AutolabelRequest::new(FrameFilter::parse("status=any", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(fake(&[
        (&rels[0], car()),
        (&rels[1], car()),
        (&rels[2], car()),
    ]));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(rep["votes"], 2, "{rep}");
    // The third frame's box takes the evidence, as before: annotated, and queued for that.
    assert_eq!(rep["annotated"], 1, "{rep}");
    assert_eq!(
        (&rep["added"], &rep["dropped"]),
        (&0.into(), &3.into()),
        "{rep}"
    );
    assert_eq!(
        (&rep["disagreements"], &rep["reopened"]),
        (&0.into(), &0.into())
    );
    assert!(
        out.summary
            .contains("2 existing boxes gained a labeler's vote"),
        "{}",
        out.summary
    );

    // Only `labelers` and the marker changed on the voted frames.
    for (rel, before) in [(&rels[0], open), (&rels[1], done)] {
        let mut f = labels_of(&dir, rel);
        let voted = &f.boxes[0].auto.labelers;
        assert_eq!(voted["gdino"], 0.41, "{voted:?}");
        assert_eq!(voted["IPcam-general"], 0.9, "{voted:?}");
        assert!(f.auto_run.is_some(), "every frame gets the marker");
        f.boxes[0].auto.labelers = before.boxes[0].auto.labelers.clone();
        f.auto_run = None;
        assert_eq!(f, before);
    }
    // A vote queues nothing; the annotated frame is queued as before.
    let queued: Vec<String> = layout::read_review(&queue_file)
        .into_iter()
        .map(|l| l.frame)
        .collect();
    assert_eq!(queued, [rels[2].clone()]);
}

#[test]
fn two_models_run_in_turn_and_a_rerun_adds_nothing() {
    let t = tmp("missing-turn");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.models.push(ModelConfig {
        name: Some("second".into()),
        path: "models/second.onnx".into(),
        enabled: false,
        ..ModelConfig::default()
    });
    put(&dir, &rels[0], &reviewed(&[]));
    let first = fake(&[(&rels[0], vec![det("car", 0.9, CAR)])]);
    let job = plan(&cfg, "IPcam-general", "", first.clone()).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["candidates"], 1);
    // No marker, so the second model is not turned away; the frame is unreviewed now, with
    // the note, so it is still in scope. It sees the same car and a dog.
    let both = fake(&[(&rels[0], vec![det("car", 0.8, CAR), det("dog", 0.7, SPOT)])]);
    let job = plan(&cfg, "second", "", both).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["frames"], 1, "{}", out.result);
    assert_eq!(out.result["candidates"], 1, "the dog only: {}", out.result);
    assert_eq!(out.result["reopened"], 0, "it was open already");
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.boxes.len(), 2);
    assert_eq!(
        f.disagreement.as_deref(),
        Some("re-label by IPcam-general, second: 2 new boxes")
    );
    // A rerun of the first adds nothing and writes nothing.
    let before = bytes(&dir, &rels[0]);
    let job = plan(&cfg, "IPcam-general", "", first).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["candidates"], 0);
    assert!(!out.summary.contains("leave exports"), "{}", out.summary);
    assert_eq!(bytes(&dir, &rels[0]), before);
}

#[test]
fn the_limit_counts_frames_in_scope() {
    let t = tmp("missing-limit");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // One of three frames in scope; the others sort anywhere.
    put(&dir, &rels[2], &reviewed(&[]));
    let job = plan(
        &cfg,
        "IPcam-general",
        "limit=1",
        fake(&[(&rels[2], vec![det("car", 0.9, CAR)])]),
    )
    .unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    // The limit is the reviewed frame's; the two unreviewed ones come after it, under their cap.
    assert_eq!(out.result["taken_reviewed"], 1, "{}", out.result);
    assert_eq!(out.result["taken_unreviewed"], 2, "{}", out.result);
    assert_eq!(out.result["frames"], 3);
    assert_eq!(out.result["candidates"], 1);
}

/// Takes a frame out of scope while the model runs, as a reviewer on the page can.
struct SkipDuring {
    inner: Arc<dyn Detector>,
    dir: PathBuf,
    rel: String,
}

impl Detector for SkipDuring {
    fn detect(
        &self,
        config: &Config,
        model: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<super::super::super::relabel::Detections> {
        let mut f = labels_of(&self.dir, &self.rel);
        f.status = Status::Skipped;
        put(&self.dir, &self.rel, &f);
        self.inner
            .detect(config, model, device, images, threshold, cancel)
    }
}

#[test]
fn the_scope_is_checked_again_under_the_write_lock() {
    let t = tmp("missing-recheck");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    put(&dir, &rels[0], &reviewed(&[]));
    let detector = Arc::new(SkipDuring {
        inner: fake(&[(&rels[0], vec![det("car", 0.9, CAR)])]),
        dir: dir.clone(),
        rel: rels[0].clone(),
    });
    let job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["candidates"], 0);
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.status, Status::Skipped);
    assert!(f.boxes.is_empty());
}

#[test]
fn a_model_without_a_record_warns_and_runs_a_lost_list_refuses() {
    let t = tmp("missing-record");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    put(&dir, &rels[0], &reviewed(&[]));
    let detector = fake(&[(&rels[0], vec![det("car", 0.9, CAR)])]);
    let job = plan(&cfg, "IPcam-general", "", detector.clone()).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["candidates"], 1);
    let warn = out.result["warnings"][0].as_str().unwrap();
    assert!(warn.contains("no training record"), "{warn}");
    assert!(
        out.summary.contains("no training record"),
        "{}",
        out.summary
    );
    // The record is there, its run folder is not: nothing runs, nothing is written.
    trained_on(&cfg, "20261031-1", &[]);
    std::fs::remove_dir_all(crate::training::training_dir(&cfg).join("20261031-1")).unwrap();
    let before = bytes(&dir, &rels[0]);
    let job = plan(&cfg, "IPcam-general", "", detector).unwrap();
    let e = run_job(&job, &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("20261031-1") && e.contains("train.txt"), "{e}");
    assert_eq!(bytes(&dir, &rels[0]), before);
}

#[test]
fn a_local_model_finds_its_record_before_it_is_in_the_config() {
    let t = tmp("missing-local");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    put(&dir, &rels[0], &reviewed(&[]));
    put(&dir, &rels[1], &reviewed(&[]));
    // The default entry's record, then the same record for a file no entry uses.
    trained_on(&cfg, "20261031-1", &[&rels[0]]);
    let models = cfg.data_path(&cfg.models_dir);
    std::fs::create_dir_all(&models).unwrap();
    let path = cfg.data_path(&cfg.models.first().unwrap().path);
    let stem = path.file_stem().unwrap().to_string_lossy().into_owned();
    std::fs::write(models.join("mine.onnx"), b"x").unwrap();
    std::fs::rename(
        path.with_file_name(format!("{stem}.provenance.json")),
        models.join("mine.provenance.json"),
    )
    .unwrap();
    let detector = fake(&[(&rels[1], vec![det("car", 0.9, CAR)])]);
    let mut job = plan(&cfg, "local:mine.onnx", "", detector).unwrap();
    job.config_writer = Some(Arc::new(MemWriter(Mutex::new(cfg.clone()))));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["skipped_trained"], 1, "{}", out.result);
    assert_eq!(out.result["frames"], 1, "{}", out.result);
}

#[test]
fn nothing_in_scope_says_why() {
    let t = tmp("missing-none");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    put(&dir, &rels[0], &reviewed(&[]));
    trained_on(&cfg, "20261031-1", &[&rels[0]]);
    let job = plan(&cfg, "IPcam-general", "", fake(&[])).unwrap();
    let e = run_job(&job, &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("1 reviewed frame(s)") && e.contains("trained on"),
        "{e}"
    );
}

#[test]
fn a_cancel_keeps_the_finished_frames_and_says_a_rerun_looks_again() {
    let t = tmp("missing-cancel");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    put(&dir, &rels[0], &reviewed(&[]));
    put(&dir, &rels[1], &reviewed(&[]));
    let dets = rels
        .iter()
        .map(|r| (r.clone(), vec![det("car", 0.9, CAR)]))
        .collect();
    let detector = FakeDetector {
        stop_after: Some(1),
        ..FakeDetector::new(dets)
    };
    let job = plan(&cfg, "IPcam-general", "", Arc::new(detector)).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["cancelled"], true);
    assert_eq!(out.result["candidates"], 1);
    assert!(
        out.summary.starts_with("stopped by Cancel after 1 of 2"),
        "{}",
        out.summary
    );
    assert!(out.summary.contains("run it again"), "{}", out.summary);
}
