//! The auto-label stage machine over fakes: the export's [`Fake`] for uv and downloads, a fake
//! `autolabel.py` that proposes boxes for every frame it is given, and a fake [`Detector`] for
//! the self-training loop.

use super::*;
use crate::backend::detect::HardwareInfo;
use crate::collect::labels::{BoxState, Source, Status};
use crate::config::ModelConfig;
use crate::resources::catalog::Platform;
use crate::resources::export::fake::{Fake, arg_after};
use crate::resources::export::{Cmd, CommandRunner, Fetcher};
use crate::training::autolabel::FrameFilter;
use crate::training::autolabel::models::{ConfigWriter, Install, Target};
use crate::training::autolabel::triage::Det;
use crate::training::capability::{self, Capability};
use crate::training::service::RunState;
use std::path::Path;
use std::sync::Mutex;

/// [`crate::training::autolabel::plan_autolabel`]; nothing here reads the config file's path.
fn plan_autolabel(
    config: &Config,
    request: AutolabelRequest,
    cap: &Capability,
) -> Result<AutolabelJob> {
    crate::training::autolabel::plan_autolabel(config, Path::new("config.json"), request, cap)
}

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("bop-autolabel-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

fn host() -> Capability {
    // The host's platform: a job finds the training environment of the OS it runs on.
    capability::host_for_tests()
}

/// `n` imported 64x48 frames (gray = IR, else colour) in `<root>/dataset`; returns their paths.
fn frames(root: &Path, n: usize, gray: bool) -> Vec<String> {
    frames_every(root, n, gray, 1)
}

/// [`frames`], `step` seconds apart (a day apart = each in its own folder).
fn frames_every(root: &Path, n: usize, gray: bool, step: u64) -> Vec<String> {
    let dir = root.join("dataset");
    let src = root.join("src.jpg");
    let mut rgb = Vec::with_capacity(64 * 48 * 3);
    for i in 0..64 * 48 {
        let v = u8::try_from(i % 200).unwrap();
        if gray {
            rgb.extend([v, v, v]);
        } else {
            rgb.extend([v, 255 - v, 128]);
        }
    }
    let img = crate::image::RgbImage {
        width: 64,
        height: 48,
        rgb,
    };
    let bytes = crate::image::encode_jpeg(&img, 90).unwrap();
    std::fs::write(&src, &bytes).unwrap();
    let decoded = crate::image::decode(&bytes).unwrap();
    let stats = crate::image_stats::ImageStats::compute(&decoded);
    let fs: Vec<crate::training::import::write::Frame> = (0..n)
        .map(|i| crate::training::import::write::Frame {
            file: src.clone(),
            image_name: "cam.jpg".into(),
            camera: "cam".into(),
            time: std::time::SystemTime::UNIX_EPOCH
                + Duration::from_secs(1_800_000_000 + i as u64 * step),
            width: 64,
            height: 48,
            stats,
            dhash: i as u64,
            provenance: crate::collect::record::Provenance {
                import_id: "20261022-000000-abcd".into(),
                ..Default::default()
            },
        })
        .collect();
    let (rels, _) =
        crate::training::import::write::write_frames(&dir, "20261022-000000-abcd", &fs).unwrap();
    crate::collect::layout::append_review(&dir, &rels).unwrap();
    rels
}

#[derive(Default)]
struct LabelFake {
    inner: Fake,
    cmds: Mutex<Vec<Cmd>>,
    /// Frames the fake labelers find nothing in.
    empty: Vec<String>,
    /// Cancel after writing this many proposal lines, the last one cut off mid-line (as the
    /// real runner does: the flag set, the script killed, `Cancelled`).
    stop_after: Option<usize>,
    /// Die after this many proposal lines and half of the next one, with a plain error.
    fail_after: Option<usize>,
    /// Write only this many lines, then exit cleanly without the `done` event.
    no_summary_after: Option<usize>,
    /// The boxes of every frame, in place of the default car, raccoon and unicorn.
    boxes: Option<serde_json::Value>,
    /// The boxes of single frames, in place of [`Self::boxes`].
    boxes_of: BTreeMap<String, serde_json::Value>,
    /// Label files a reviewer saves while the script runs (path, new content).
    saved_during_run: Vec<(PathBuf, LabelFile)>,
    /// Label files that cannot be written from the moment the script runs ([`unwritable`]).
    broken_during_run: Vec<PathBuf>,
    /// Night frames whose enhanced copy failed (`"enhanced": false` on their line).
    not_enhanced: Vec<String>,
}

/// Make [`labels::update`] fail on the label file at `path`, on every OS, as a full disk or a lost
/// permission fails it after the frames were selected. The update stops at the read, before the
/// triage; [`a_box_that_was_not_written_is_not_counted_as_added`] covers a write that fails after it.
fn unwritable(path: &Path) {
    std::fs::write(path, b"not a label file").unwrap();
}

impl CommandRunner for LabelFake {
    fn run(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
        if !cmd.display().contains("autolabel.py") {
            return self.inner.run(cmd, on_line, cancel);
        }
        if cmd.args.iter().any(|a| a == "--self-check") {
            on_line("@autolabel {\"event\":\"self_check\",\"mps\":true}");
            on_line("@autolabel {\"event\":\"self_test\",\"passed\":27}");
            return Ok(());
        }
        self.cmds.lock().unwrap().push(cmd.clone());
        for (path, f) in &self.saved_during_run {
            labels::write(path, f).unwrap();
        }
        for path in &self.broken_during_run {
            unwritable(path);
        }
        let list = arg_after(cmd, "--frames").unwrap();
        let out = arg_after(cmd, "--out").unwrap();
        let mut text = String::new();
        for (i, l) in std::fs::read_to_string(list).unwrap().lines().enumerate() {
            if self.fail_after == Some(i) {
                text.push_str("{\"frame\": \"torn");
                std::fs::write(&out, &text).unwrap();
                return Err(anyhow!("the GPU fell off the bus"));
            }
            if self.no_summary_after == Some(i) {
                std::fs::write(&out, &text).unwrap();
                return Ok(());
            }
            if let Some(k) = self.stop_after
                && i + 1 == k
            {
                // Killed while writing line k.
                let line = serde_json::json!({"frame": "x", "boxes": []}).to_string();
                text.push_str(&line[..line.len() / 2]);
                std::fs::write(&out, &text).unwrap();
                cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                return Err(anyhow!(crate::resources::export::Cancelled));
            }
            let f: serde_json::Value = serde_json::from_str(l).unwrap();
            if self.empty.iter().any(|e| f["frame"] == e.as_str()) {
                let line = serde_json::json!({"frame": f["frame"], "boxes": []});
                text.push_str(&line.to_string());
                text.push('\n');
                continue;
            }
            let seat = if cmd.args.iter().any(|a| a == "--sam3") {
                "sam3"
            } else {
                "gdino"
            };
            let own = f["frame"].as_str().and_then(|f| self.boxes_of.get(f));
            let boxes = own.or(self.boxes.as_ref()).cloned().unwrap_or_else(|| serde_json::json!([
                {"label": "car", "bbox": [1, 1, 30, 20], "score": 0.82, "agree": true,
                 "sources": {(seat): 0.7, "rfdetr": 0.94}},
                {"label": "raccoon", "bbox": [35, 20, 60, 46], "score": 0.31, "agree": false,
                 "sources": {(seat): 0.31},
                 "vlm": {"model": "qwen3-vl-2b", "answer": "rock", "expected": "animal", "ok": false},
                 "species_scores": {"raccoon": 0.6, "cat": 0.4}},
                {"label": "unicorn", "bbox": [1, 1, 5, 5], "score": 0.9, "agree": true, "sources": {}}
            ]));
            let mut line = serde_json::json!({"frame": f["frame"], "width": 64, "height": 48,
                                              "boxes": boxes, "ms": {"gdino": 10}});
            // The night extras on night and IR frames, as the script reports them.
            let night = f["scene"] == "ir" || f["scene"] == "night";
            if cmd.args.iter().any(|a| a == "--night-enhance") {
                let done = night && !self.not_enhanced.iter().any(|e| f["frame"] == e.as_str());
                line["enhanced"] = done.into();
                if done {
                    line["enhanced_boxes"] = serde_json::json!({"gdino": 1, "rfdetr": 0});
                }
            }
            if night && cmd.args.iter().any(|a| a == "--mdv6") {
                line["mdv6"] =
                    serde_json::json!({"votes": 1, "added": 1, "dropped": 0, "guesses": 1});
            }
            text.push_str(&line.to_string());
            text.push('\n');
            on_line(&format!(
                "@autolabel {{\"event\":\"frame\",\"index\":{},\"frames\":2,\"boxes\":3}}",
                i + 1
            ));
        }
        std::fs::write(out, text).unwrap();
        on_line("@autolabel {\"event\":\"done\",\"frames\":2}");
        Ok(())
    }
}

impl Fetcher for LabelFake {
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.inner.fetch(res, dir, progress, cancel)
    }
}

fn config(root: &Path) -> Config {
    let mut c = Config {
        download_dir: Some(root.to_path_buf()),
        allow_large_downloads: true,
        ..Config::default()
    };
    c.seed_default_model();
    c
}

fn run_job(job: &AutolabelJob, fake: &LabelFake) -> Result<TaskOutcome> {
    job.run(
        TaskContext {
            runner: fake,
            fetcher: fake,
        },
        &mut |_| {},
        &AtomicBool::new(false),
    )
}

#[test]
fn labelers_propose_triaged_pending_boxes_and_queue_the_frames() {
    let t = tmp("label");
    let rels = frames(&t.0, 2, true);
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake::default();
    let out = run_job(&job, &fake).unwrap();
    let rep = &out.result;
    assert_eq!(rep["frames"], 2);
    assert_eq!(rep["proposals"], 4, "unicorn is not a class: {rep}");
    assert_eq!(rep["accept"], 2);
    assert_eq!(rep["review"], 2);
    assert_eq!(rep["added"], 4);
    assert_eq!(rep["vlm_objections"], 2);
    // The per-frame times outlive `work` (removed below): in the result and the summary.
    assert_eq!(
        rep["labeler_ms"],
        serde_json::json!({"gdino": {"median": 10.0, "p90": 10.0, "frames": 2}})
    );
    assert!(
        out.summary
            .contains("time per frame (median / p90 ms): gdino 10 / 10"),
        "{}",
        out.summary
    );
    assert!(!job.work.exists());
    // Every labeler checkpoint was fetched (fake) and passed to the script.
    let fetched = fake.inner.fetched.lock().unwrap().clone();
    for id in [
        "autolabel:mm-gdino-tiny",
        "train-base:rfdetr-large",
        "autolabel:qwen3-vl-2b",
        "autolabel:siglip2-base",
    ] {
        assert!(
            fetched.contains(&id.to_string()),
            "{id} not fetched: {fetched:?}"
        );
    }
    let cmd = fake.cmds.lock().unwrap()[0].display();
    for flag in [
        "--gdino",
        "--rfdetr",
        "--vlm",
        "--siglip",
        "--categories",
        "--synonyms",
    ] {
        assert!(cmd.contains(flag), "{flag}: {cmd}");
    }
    assert!(cmd.contains("rf-detr-large-2026.pth"), "{cmd}");
    assert!(cmd.contains("--night-enhance clahe"), "{cmd}");
    assert!(!cmd.contains("--mdv6"), "MegaDetector is opt-in: {cmd}");
    assert_eq!(rep["night_enhance"], "clahe", "{rep}");
    // The label files: pending auto boxes with their triage; IR frames, so the car is accepted
    // (vehicles are not night-reviewed) and the raccoon reviewed.
    let dir = t.0.join("dataset");
    for rel in &rels {
        let f = Frame::resolve(&dir, rel)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap();
        assert_eq!(f.status, Status::Unreviewed);
        assert_eq!(f.boxes.len(), 2);
        assert!(
            f.boxes
                .iter()
                .all(|b| b.source == Source::Auto && b.state == BoxState::Pending)
        );
        let car = &f.boxes[0];
        assert_eq!(car.auto.triage, Some(Triage::Accept));
        let rac = &f.boxes[1];
        assert_eq!(rac.auto.triage, Some(Triage::Review));
        assert!(
            rac.auto
                .why
                .iter()
                .any(|w| w.contains("qwen3-vl-2b says rock")),
            "{:?}",
            rac.auto.why
        );
        assert!(rac.auto.why.iter().any(|w| w.contains("at night")));
        assert_eq!(rac.auto.species_scores.get("raccoon"), Some(&0.6));
        let run = f.auto_run.as_ref().unwrap();
        // IR frames: the marker names the enhanced copy the labelers also looked at.
        assert_eq!(
            run.labeler,
            format!("{} + night-clahe", rep["labeler"].as_str().unwrap())
        );
        assert!(run.at.starts_with("20"), "{run:?}");
    }
    // Queued for review once each (the import queued them already).
    let q =
        crate::collect::layout::read_review(&dir.join(crate::collect::layout::REVIEW_QUEUE_FILE));
    assert_eq!(q.len(), 2);
    // A second run of the same labelers skips the frames they looked at.
    let job2 =
        plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let e = run_job(&job2, &fake).unwrap_err().to_string();
    assert!(
        e.contains("all 2 frame(s)") && e.contains("again=1") && e.contains("Label again"),
        "{e}"
    );
    // Another set of labelers is a new run.
    let mut other = AutolabelRequest::new(FrameFilter::default());
    other.siglip = false;
    let job3 = plan_autolabel(&cfg, other, &host()).unwrap();
    let out3 = run_job(&job3, &fake).unwrap();
    assert_eq!(
        (
            out3.result["frames"].as_u64(),
            out3.result["skipped_done"].as_u64()
        ),
        (Some(2), Some(0))
    );
    // again=1: the same boxes, all covered, nothing added.
    let again = FrameFilter::parse("again=1", "unreviewed").unwrap();
    let job4 = plan_autolabel(&cfg, AutolabelRequest::new(again), &host()).unwrap();
    let out4 = run_job(&job4, &fake).unwrap();
    assert_eq!(out4.result["added"], 0);
    assert_eq!(out4.result["dropped"], 4);
    assert_eq!(out4.result["frames"], 2);
    assert!(!job.work.exists());
}

#[test]
fn hidden_classes_are_neither_labelled_nor_left_pending() {
    let t = tmp("hidden");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    // Frame 0 was pre-filled before `raccoon` was hidden: a pending model raccoon.
    let fr = Frame::resolve(&dir, &rels[0]).unwrap();
    let raccoon = labels::LabelBox {
        label: "raccoon".into(),
        bbox: [35.0, 20.0, 60.0, 46.0],
        source: Source::Model,
        score: Some(0.6),
        state: BoxState::Pending,
        origin: Some(labels::Origin::Prediction),
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    };
    let f = LabelFile {
        boxes: vec![raccoon],
        ..LabelFile::default()
    };
    labels::write(&fr.labels, &f).unwrap();
    let mut cfg = config(&t.0);
    cfg.collect.hidden_classes = vec!["raccoon".into()];
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    assert!(
        !job.classes.iter().any(|c| c == "raccoon"),
        "{:?}",
        job.classes
    );
    let fake = LabelFake::default();
    run_job(&job, &fake).unwrap();
    let cmd = fake.cmds.lock().unwrap()[0].clone();
    let classes = arg_after(&cmd, "--classes").unwrap();
    assert!(
        !classes.to_string_lossy().contains("raccoon"),
        "{classes:?}"
    );
    for rel in &rels {
        let l = Frame::resolve(&dir, rel)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap();
        assert_eq!(l.status, Status::Unreviewed);
        let pending: Vec<&str> = l
            .boxes
            .iter()
            .filter(|b| b.state == BoxState::Pending)
            .map(|b| b.label.as_str())
            .collect();
        assert_eq!(pending, ["car"], "{rel}: {:?}", l.boxes);
    }
    let f0 = fr.labels().unwrap().unwrap();
    assert_eq!(
        (f0.boxes[0].state, f0.boxes[0].reason.as_deref()),
        (BoxState::Rejected, Some(labels::bulk::OTHER_CLASS_REASON))
    );
}

#[test]
fn empty_frames_get_the_marker_and_other_class_boxes_a_suggestion() {
    let t = tmp("marker");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    // Frame 0: the serving model saw a dog where the labelers find a car.
    let fr = Frame::resolve(&dir, &rels[0]).unwrap();
    let mut f = labels::prefill(
        &fr.record().unwrap(),
        &crate::collect::config::default_classes(),
        &[],
    );
    f.boxes.push(labels::LabelBox {
        label: "dog".into(),
        bbox: [1.0, 1.0, 30.0, 20.0],
        source: Source::Model,
        score: Some(0.6),
        state: BoxState::Pending,
        origin: Some(labels::Origin::Prediction),
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    });
    labels::write(&fr.labels, &f).unwrap();
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        empty: vec![rels[2].clone()],
        ..LabelFake::default()
    };
    let out = run_job(&job, &fake).unwrap();
    let rep = &out.result;
    assert_eq!(
        (rep["frames"].as_u64(), rep["with_boxes"].as_u64()),
        (Some(3), Some(2)),
        "{rep}"
    );
    assert_eq!(rep["class_suggestions"], 1, "{rep}");
    assert!(
        out.summary.contains("1 class suggestions"),
        "{}",
        out.summary
    );
    let f0 = fr.labels().unwrap().unwrap();
    let dog = &f0.boxes[0];
    assert_eq!(
        (dog.label.as_str(), dog.auto.auto_label.as_deref()),
        ("dog", Some("car"))
    );
    assert_eq!(dog.auto.triage, Some(Triage::Review));
    assert_eq!(
        f0.boxes.len(),
        2,
        "the car is not added twice; the raccoon is"
    );
    // The empty frame: a label file with the marker and no boxes; not queued as changed.
    let f2 = Frame::resolve(&dir, &rels[2])
        .unwrap()
        .labels()
        .unwrap()
        .unwrap();
    assert!(f2.boxes.is_empty());
    assert_eq!(
        f2.auto_run.as_ref().unwrap().labeler,
        rep["labeler"].as_str().unwrap()
    );
    let sample: Vec<&str> = rep["sample"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(!sample.contains(&rels[2].as_str()), "{sample:?}");
    assert_eq!(sample.len(), 2);
    let q = |auto: &str| {
        let mut v: Vec<String> = queue::build(
            &dir,
            &queue::Filters::from_query(
                &[
                    ("source".to_string(), "all".to_string()),
                    ("auto".to_string(), auto.to_string()),
                ]
                .into(),
            )
            .unwrap(),
        )
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
        v.sort();
        v
    };
    assert_eq!(q("nothing"), [rels[2].clone()]);
    assert_eq!(q("review").len(), 2);
    assert!(q("none").is_empty());
    // Everything was looked at: a second run says so.
    let job2 =
        plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let e = run_job(&job2, &fake).unwrap_err().to_string();
    assert!(e.contains("all 3 frame(s)"), "{e}");
    // Only the frames never auto-labelled: none left.
    let never = FrameFilter::parse("auto=none,again=1", "unreviewed").unwrap();
    let job3 = plan_autolabel(&cfg, AutolabelRequest::new(never), &host()).unwrap();
    let e = run_job(&job3, &fake).unwrap_err().to_string();
    assert!(e.contains("no frame matches"), "{e}");
}

/// Detections per frame; records the model, device and config it was asked for.
#[derive(Default)]
struct FakeDetector {
    dets: BTreeMap<String, Vec<Det>>,
    calls: Mutex<Vec<(String, Option<String>, bool)>>,
    /// Cancel after this many frames (the flag set, the finished frames returned).
    stop_after: Option<usize>,
}

impl FakeDetector {
    fn new(dets: BTreeMap<String, Vec<Det>>) -> Self {
        Self {
            dets,
            calls: Mutex::default(),
            stop_after: None,
        }
    }
}

impl Detector for FakeDetector {
    fn detect(
        &self,
        config: &Config,
        model: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        _threshold: f32,
        cancel: &AtomicBool,
    ) -> Result<super::super::relabel::Detections> {
        let name = model.effective_name();
        let n = self.stop_after.unwrap_or(images.len()).min(images.len());
        if self.stop_after.is_some() {
            cancel.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        assert!(
            config.models.iter().any(|m| m.effective_name() == name),
            "the entry is in the config the detector gets"
        );
        self.calls
            .lock()
            .unwrap()
            .push((name, device.map(str::to_string), model.enabled));
        Ok(super::super::relabel::Detections {
            frames: images[..n]
                .iter()
                .map(|i| {
                    (
                        i.frame.clone(),
                        self.dets.get(&i.frame).cloned().unwrap_or_default(),
                    )
                })
                .collect(),
            device: device.unwrap_or("openvino:cpu").to_string(),
            cancelled: self.stop_after.is_some(),
            load_s: None,
        })
    }
}

fn det(label: &str, score: f32, bbox: [f32; 4]) -> Det {
    Det {
        label: label.into(),
        score,
        bbox,
    }
}

#[test]
fn self_training_sends_disagreeing_reviewed_frames_back_first() {
    let t = tmp("relabel");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    // Both frames reviewed with one drawn car.
    for rel in &rels {
        let fr = Frame::resolve(&dir, rel).unwrap();
        let mut f = labels::LabelFile {
            status: Status::Reviewed,
            ..Default::default()
        };
        f.boxes.push(labels::LabelBox {
            label: "car".into(),
            bbox: [1.0, 1.0, 30.0, 20.0],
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
        });
        labels::write(&fr.labels, &f).unwrap();
    }
    let cfg = config(&t.0);
    // Self-training: an explicit status=any (the default is unreviewed frames only).
    let mut req = AutolabelRequest::new(FrameFilter::parse("status=any", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    // No GPU needed for a re-label with a configured model.
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let mut job = plan_autolabel(&cfg, req, &none).unwrap();
    // Frame 0: the model agrees. Frame 1: a truck where the car is, and a new dog.
    let dets: BTreeMap<String, Vec<Det>> = [
        (
            rels[0].clone(),
            vec![det("car", 0.9, [1.0, 1.0, 30.0, 21.0])],
        ),
        (
            rels[1].clone(),
            vec![
                det("truck", 0.7, [1.0, 1.0, 30.0, 20.0]),
                det("dog", 0.6, [35.0, 20.0, 60.0, 46.0]),
            ],
        ),
    ]
    .into();
    job.detector = Some(Arc::new(FakeDetector::new(dets)));
    let fake = LabelFake::default();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["disagreements"], 1, "{}", out.result);
    assert_eq!(out.result["labeler"], "model:IPcam-general@auto");
    assert_eq!(out.result["requested_device"], "auto");
    assert!(fake.cmds.lock().unwrap().is_empty(), "no Python ran");
    assert_eq!(fake.inner.runs.load(std::sync::atomic::Ordering::SeqCst), 0);
    let f0 = Frame::resolve(&dir, &rels[0])
        .unwrap()
        .labels()
        .unwrap()
        .unwrap();
    assert_eq!(f0.status, Status::Reviewed);
    assert_eq!(f0.disagreement, None);
    assert_eq!(
        f0.auto_run.as_ref().map(|r| r.labeler.as_str()),
        Some("model:IPcam-general@auto"),
        "every frame the model looked at gets the marker"
    );
    let f1 = Frame::resolve(&dir, &rels[1])
        .unwrap()
        .labels()
        .unwrap()
        .unwrap();
    assert_eq!(f1.status, Status::Unreviewed);
    assert_eq!(
        f1.disagreement.as_deref(),
        Some("re-label by IPcam-general: 1 new box, 1 class change")
    );
    // The Review queue lists it first.
    let q = queue::build(
        &dir,
        &queue::Filters::from_query(&[("status".to_string(), "any".to_string())].into()).unwrap(),
    );
    assert_eq!(q.items[0].frame, rels[1]);
    assert!(q.items[0].uncertainty.relabel.is_some());
}

#[test]
fn planning_refuses_unknown_models_missing_gpus_and_empty_selections() {
    let t = tmp("plan");
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("nope".into());
    let e = plan_autolabel(&cfg, req, &host()).unwrap_err().to_string();
    assert!(e.contains("not a configured model"), "{e}");
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let e = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &none)
        .unwrap_err()
        .to_string();
    assert!(e.contains("--with-model"), "{e}");
    let mut small = cfg.clone();
    small.allow_large_downloads = false;
    let e = plan_autolabel(
        &small,
        AutolabelRequest::new(FrameFilter::default()),
        &host(),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("--allow-large"), "{e}");
    // No frames: the run fails with a hint.
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let e = run_job(&job, &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(e.contains("no frame matches"), "{e}");
}

/// Two NVIDIA GPUs on Linux: an RTX 3090 (24 GB, CUDA 12.6 build, the automatic pick) and an
/// RTX 5060 (8 GB, Blackwell: CUDA 13.0 build).
fn two_gpus() -> Capability {
    use crate::backend::detect::{ComputeCapability, CudaInfo, GpuAdapter, GpuVendor};
    let gpu = |name: &str, cc: (u32, u32), vram_mb: u64, ordinal: u32| GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb,
        index: ordinal,
        discrete: true,
        cuda: Some(CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(cc.0, cc.1),
        }),
    };
    capability::capability(
        &HardwareInfo::new(
            "linux",
            "x86_64",
            vec![
                gpu("NVIDIA GeForce RTX 3090", (8, 6), 24576, 0),
                gpu("NVIDIA GeForce RTX 5060", (12, 0), 8192, 1),
            ],
        )
        .with_cuda_driver(13, 0),
        None,
    )
}

#[test]
fn the_labelers_run_on_the_chosen_gpu_in_its_lanes_environment() {
    let t = tmp("gpu");
    frames(&t.0, 1, false);
    let cfg = config(&t.0);
    let cap = two_gpus();
    let run = |gpu: Option<&str>| {
        let mut req = AutolabelRequest::new(FrameFilter::parse("again=1", "unreviewed").unwrap());
        req.gpu = gpu.map(str::to_string);
        let mut job = plan_autolabel(&cfg, req, &cap).unwrap();
        // The environment of the planned GPU's platform (the tests may run on a Mac).
        job.platform = Platform::LINUX_X64;
        let fake = LabelFake::default();
        let out = run_job(&job, &fake).unwrap();
        let cmd = fake.cmds.lock().unwrap().last().unwrap().clone();
        let pip = fake
            .inner
            .cmds()
            .into_iter()
            .find(|c| c.contains(" pip install "))
            .unwrap();
        (job, out, cmd, pip)
    };
    let (job, out, cmd, pip) = run(Some("CUDA:1"));
    assert_eq!(job.request.gpu.as_deref(), Some("cuda:1"), "canonical");
    assert_eq!(
        job.title(),
        "auto-label on cuda:1 (again=1, source=all, status=unreviewed, limit 200)"
    );
    assert_eq!(
        arg_after(&cmd, "--device").unwrap().to_str(),
        Some("cuda:1")
    );
    assert!(pip.contains("--torch-backend cu130"), "{pip}");
    assert_eq!(out.result["device"], "cuda:1");
    // Automatic: the largest GPU and its lane; the title names no device.
    let (job, out, cmd, pip) = run(None);
    assert_eq!(job.request.gpu, None);
    assert!(job.title().starts_with("auto-label ("), "{}", job.title());
    assert_eq!(
        arg_after(&cmd, "--device").unwrap().to_str(),
        Some("cuda:0")
    );
    assert!(pip.contains("--torch-backend cu126"), "{pip}");
    assert_eq!(out.result["device"], "cuda:0");
}

#[test]
fn a_gpu_choice_is_checked_when_planned() {
    let t = tmp("gpu-plan");
    let cfg = config(&t.0);
    let plan = |gpu: &str, cap: &Capability| {
        let mut req = AutolabelRequest::new(FrameFilter::default());
        req.gpu = Some(gpu.into());
        plan_autolabel(&cfg, req, cap).map(|j| j.request.gpu)
    };
    let e = plan("cuda:2", &two_gpus()).unwrap_err().to_string();
    assert!(
        e.contains("no such CUDA device") && e.contains("RTX 5060 (cuda:1"),
        "{e}"
    );
    let e = plan("gpu1", &two_gpus()).unwrap_err().to_string();
    assert!(e.contains("is not cuda:N"), "{e}");
    let mac = capability::capability(
        &HardwareInfo::new(
            "macos",
            "aarch64",
            vec![crate::backend::detect::apple_gpu("Apple M1")],
        ),
        Some(16.0),
    );
    let e = plan("cuda:0", &mac).unwrap_err().to_string();
    assert!(e.contains("no GPU to choose"), "{e}");
    assert_eq!(plan("mps", &mac).unwrap().as_deref(), Some("mps"));
    assert_eq!(plan("auto", &two_gpus()).unwrap(), None);
    // A run with a model takes a device, not a GPU.
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("IPcam-general".into());
    req.gpu = Some("cuda:1".into());
    let e = plan_autolabel(&cfg, req, &two_gpus())
        .unwrap_err()
        .to_string();
    assert!(e.contains("--device"), "{e}");
}

#[test]
fn a_run_for_a_class_the_last_run_did_not_look_for_labels_the_frames_again() {
    let t = tmp("subset");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.collect.classes = vec!["person".into(), "car".into(), "raccoon".into()];
    // A run for car only: the marker names it.
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.classes = Some(vec!["CAR".into()]);
    let job = plan_autolabel(&cfg, req.clone(), &host()).unwrap();
    assert_eq!(job.classes, ["car"], "the list's spelling");
    let fake = LabelFake::default();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["frames"], 2);
    assert_eq!(
        out.result["by_label"],
        serde_json::json!({"car": 2}),
        "car only"
    );
    let marker = |rel: &str| {
        Frame::resolve(&dir, rel)
            .unwrap()
            .labels()
            .unwrap()
            .unwrap()
            .auto_run
            .unwrap()
    };
    assert_eq!(marker(&rels[0]).classes, ["car"]);
    // car again: covered, skipped.
    let e = run_job(&plan_autolabel(&cfg, req, &host()).unwrap(), &fake)
        .unwrap_err()
        .to_string();
    assert!(e.contains("all 2 frame(s)"), "{e}");
    // The whole list: raccoon and person were not looked for, so the frames are labelled.
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(
        (
            out.result["frames"].as_u64(),
            out.result["skipped_done"].as_u64()
        ),
        (Some(2), Some(0))
    );
    assert_eq!(marker(&rels[1]).classes, ["person", "car", "raccoon"]);
    // Now a subset is covered by the full run.
    let mut sub = AutolabelRequest::new(FrameFilter::default());
    sub.classes = Some(vec!["raccoon".into()]);
    let e = run_job(&plan_autolabel(&cfg, sub, &host()).unwrap(), &fake)
        .unwrap_err()
        .to_string();
    assert!(e.contains("all 2 frame(s)"), "{e}");
    // A marker of an old file (no classes) covers every class.
    let fr = Frame::resolve(&dir, &rels[0]).unwrap();
    labels::update(&fr.labels, |f| {
        let mut f = f.unwrap();
        f.auto_run.as_mut().unwrap().classes.clear();
        Ok(Some(f))
    })
    .unwrap();
    cfg.collect.classes.push("package".into());
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(
        (
            out.result["frames"].as_u64(),
            out.result["skipped_done"].as_u64()
        ),
        (Some(1), Some(1)),
        "the old marker covers package; the other frame did not look for it"
    );
    // A class outside collect.classes is refused.
    let mut bad = AutolabelRequest::new(FrameFilter::default());
    bad.classes = Some(vec!["unicorn".into()]);
    let e = plan_autolabel(&cfg, bad, &host()).unwrap_err().to_string();
    assert!(
        e.contains("unicorn") && e.contains("collect.classes"),
        "{e}"
    );
}

#[test]
fn self_training_for_some_classes_ignores_the_others() {
    let t = tmp("relabel-subset");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let fr = Frame::resolve(&dir, &rels[0]).unwrap();
    let mut f = labels::LabelFile {
        status: Status::Reviewed,
        ..Default::default()
    };
    // A reviewed dog the model will not see.
    f.boxes.push(labels::LabelBox {
        label: "dog".into(),
        bbox: [35.0, 20.0, 60.0, 46.0],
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
    });
    labels::write(&fr.labels, &f).unwrap();
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::parse("status=any", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    req.classes = Some(vec!["car".into()]);
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let mut job = plan_autolabel(&cfg, req, &none).unwrap();
    // The model sees a person (not in the run) and nothing else.
    let dets: BTreeMap<String, Vec<Det>> = [(
        rels[0].clone(),
        vec![det("person", 0.9, [1.0, 1.0, 30.0, 20.0])],
    )]
    .into();
    job.detector = Some(Arc::new(FakeDetector::new(dets)));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["disagreements"], 0, "{}", out.result);
    assert_eq!(
        out.result["dropped_other_class"], 1,
        "the person is counted"
    );
    let f = fr.labels().unwrap().unwrap();
    assert_eq!(f.status, Status::Reviewed);
    assert_eq!(f.disagreement, None);
    assert_eq!(f.boxes.len(), 1, "the person is not proposed");
}

/// The config file of a run that adds a model: kept in memory.
struct MemWriter(Mutex<Config>);

impl ConfigWriter for MemWriter {
    fn update(&self, edit: &mut dyn FnMut(&mut Config) -> Result<()>) -> Result<(Config, String)> {
        let mut c = self.0.lock().unwrap();
        edit(&mut c)?;
        Ok((c.clone(), "saved (test)".into()))
    }
}

fn no_gpu() -> Capability {
    capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None)
}

fn labels_of(dir: &Path, rel: &str) -> labels::LabelFile {
    Frame::resolve(dir, rel).unwrap().labels().unwrap().unwrap()
}

#[test]
fn model_runs_mark_their_frames_map_labels_and_pre_accept_sure_boxes() {
    let t = tmp("model-mark");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let dets: BTreeMap<String, Vec<Det>> = [
        (
            rels[0].clone(),
            vec![
                det("car", 0.9, [1.0, 1.0, 30.0, 20.0]),
                det("motorbike", 0.85, [35.0, 20.0, 60.0, 46.0]),
                det("tvmonitor", 0.95, [2.0, 25.0, 20.0, 46.0]),
            ],
        ),
        (
            rels[1].clone(),
            vec![det("car", 0.5, [1.0, 1.0, 30.0, 20.0])],
        ),
    ]
    .into();
    let detector = Arc::new(FakeDetector::new(dets));
    let plan = |filter: &str, device: Option<&str>| {
        let mut req = AutolabelRequest::new(FrameFilter::parse(filter, "unreviewed").unwrap());
        req.with_model = Some("IPcam-general".into());
        req.model_accept_score = Some(0.8);
        req.device = device.map(str::to_string);
        let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
        job.detector = Some(detector.clone());
        job
    };
    let job = plan("", None);
    assert_eq!(job.steps(), MODEL_STAGES.len());
    assert!(
        job.title().starts_with("label with IPcam-general on auto"),
        "{}",
        job.title()
    );
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(
        (
            rep["proposals"].as_u64(),
            rep["accept"].as_u64(),
            rep["review"].as_u64()
        ),
        (Some(3), Some(2), Some(1)),
        "{rep}"
    );
    assert_eq!(rep["dropped_other_class"], 1, "the tv: {rep}");
    assert_eq!(
        rep["renamed"],
        serde_json::json!({"motorbike": "motorcycle"})
    );
    assert_eq!(
        rep["by_label"],
        serde_json::json!({"car": 2, "motorcycle": 1})
    );
    assert_eq!(rep["labeler"], "model:IPcam-general@auto");
    assert_eq!(rep["device"], "openvino:cpu", "the device that ran");
    assert!(
        out.summary.contains("2 accept, 1 review"),
        "{}",
        out.summary
    );
    let f0 = labels_of(&dir, &rels[0]);
    assert_eq!(f0.boxes.len(), 2);
    assert!(
        f0.boxes
            .iter()
            .all(|b| b.auto.triage == Some(Triage::Accept))
    );
    let moto = &f0.boxes[1];
    assert_eq!(
        (moto.label.as_str(), moto.model_label.as_deref()),
        ("motorcycle", Some("motorbike"))
    );
    assert_eq!(moto.auto.why, ["model IPcam-general at 0.85 >= 0.80"]);
    assert!(
        labels::auto_accept_eligible(&f0),
        "the bulk accept takes it"
    );
    let f1 = labels_of(&dir, &rels[1]);
    assert_eq!(f1.boxes[0].auto.triage, Some(Triage::Review));
    assert!(!labels::auto_accept_eligible(&f1));
    for f in [&f0, &f1] {
        let m = f.auto_run.as_ref().unwrap();
        assert_eq!(m.labeler, "model:IPcam-general@auto");
        assert_eq!(m.classes, cfg.collect.classes);
    }
    // `auto=` filters see the marker.
    let q = queue::build(
        &dir,
        &queue::Filters::from_query(
            &[
                ("source".to_string(), "all".to_string()),
                ("auto".to_string(), "accept".to_string()),
            ]
            .into(),
        )
        .unwrap(),
    );
    assert_eq!(
        q.items.iter().map(|i| i.frame.clone()).collect::<Vec<_>>(),
        [rels[0].clone()]
    );
    // The same model on the same device: skipped unless again=1.
    let e = run_job(&plan("", None), &LabelFake::default())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("all 2 frame(s)") && e.contains("model:IPcam-general@auto"),
        "{e}"
    );
    let again = run_job(&plan("again=1", None), &LabelFake::default()).unwrap();
    assert_eq!(
        (
            again.result["frames"].as_u64(),
            again.result["added"].as_u64()
        ),
        (Some(2), Some(0))
    );
    // Another device is another labeler; the detector gets the run's device.
    let other = plan("", Some("CPU"));
    assert!(
        other.title().contains("on openvino:cpu"),
        "{}",
        other.title()
    );
    let out = run_job(&other, &LabelFake::default()).unwrap();
    assert_eq!(out.result["frames"], 2);
    assert_eq!(out.result["labeler"], "model:IPcam-general@openvino:cpu");
    assert_eq!(out.result["requested_device"], "openvino:cpu");
    let calls = detector.calls.lock().unwrap().clone();
    assert_eq!(calls.last().unwrap().1.as_deref(), Some("openvino:cpu"));
    assert_eq!(calls[0].1, None, "no override: the model's own device");
}

#[test]
fn night_person_boxes_of_a_model_stay_in_review() {
    let t = tmp("model-night");
    let rels = frames(&t.0, 1, true);
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("IPcam-general".into());
    req.model_accept_score = Some(0.5);
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(Arc::new(FakeDetector::new(
        [(
            rels[0].clone(),
            vec![
                det("person", 0.97, [1.0, 1.0, 30.0, 40.0]),
                det("car", 0.97, [35.0, 20.0, 60.0, 46.0]),
            ],
        )]
        .into(),
    )));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(
        (out.result["accept"].as_u64(), out.result["review"].as_u64()),
        (Some(1), Some(1))
    );
    let f = labels_of(&t.0.join("dataset"), &rels[0]);
    let person = f.boxes.iter().find(|b| b.label == "person").unwrap();
    assert_eq!(person.auto.triage, Some(Triage::Review));
    assert!(
        person.auto.why.iter().any(|w| w.contains("at night")),
        "{:?}",
        person.auto.why
    );
}

#[test]
fn a_catalog_model_is_downloaded_added_disabled_and_used() {
    let t = tmp("model-catalog");
    let rels = frames(&t.0, 1, false);
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("resource:model:rfdetr-base".into());
    let mut job = plan_autolabel(&cfg, req.clone(), &no_gpu()).unwrap();
    assert_eq!(job.model.as_ref().unwrap().install, Some(Install::Download));
    let det = Arc::new(FakeDetector::new(
        [(
            rels[0].clone(),
            vec![det("car", 0.9, [1.0, 1.0, 30.0, 20.0])],
        )]
        .into(),
    ));
    job.detector = Some(det.clone());
    let writer = Arc::new(MemWriter(Mutex::new(cfg.clone())));
    job.config_writer = Some(writer.clone());
    let fake = LabelFake::default();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(
        *fake.inner.fetched.lock().unwrap(),
        ["model:rfdetr-base".to_string()]
    );
    assert!(
        out.result["installed"]
            .as_str()
            .unwrap()
            .starts_with("downloaded RF-DETR base"),
        "{}",
        out.result
    );
    assert!(
        out.result["config_entry"]
            .as_str()
            .unwrap()
            .contains("disabled")
    );
    assert_eq!(out.result["added"], 1);
    let saved = writer.0.lock().unwrap().clone();
    let m = saved
        .models
        .iter()
        .find(|m| m.effective_name() == "rfdetr-base")
        .unwrap();
    assert!(!m.enabled, "never loaded for serving");
    assert_eq!(
        det.calls.lock().unwrap()[0],
        ("rfdetr-base".to_string(), None, false)
    );
    assert!(t.0.join("models/rfdetr-base.onnx").is_file());
    // Next time it is a configured model: nothing to install.
    let again = plan_autolabel(&saved, req, &no_gpu()).unwrap();
    let p = again.model.as_ref().unwrap();
    assert!(matches!(p.target, Target::Config { .. }) && p.install.is_none());
}

#[test]
fn an_export_model_is_exported_first_and_gated() {
    let t = tmp("model-export");
    let rels = frames(&t.0, 1, false);
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("resource:model:yolo26n".into());
    let p = Platform::current();
    if let Some(why) = crate::resources::export::unsupported_reason(p.os, p.arch) {
        let e = plan_autolabel(&cfg, req, &no_gpu())
            .unwrap_err()
            .to_string();
        assert!(e.contains(&why), "{e}");
        return;
    }
    // Without the large-download permission the toolchain setup is refused.
    let mut small = cfg.clone();
    small.allow_large_downloads = false;
    let e = plan_autolabel(&small, req.clone(), &no_gpu())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("--allow-large") && e.contains("export toolchain"),
        "{e}"
    );
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    assert_eq!(job.model.as_ref().unwrap().install, Some(Install::Export));
    job.detector = Some(Arc::new(FakeDetector::new(
        [(
            rels[0].clone(),
            vec![det("person", 0.9, [1.0, 1.0, 30.0, 40.0])],
        )]
        .into(),
    )));
    let writer = Arc::new(MemWriter(Mutex::new(cfg.clone())));
    job.config_writer = Some(writer.clone());
    let fake = LabelFake {
        inner: Fake::new(),
        ..LabelFake::default()
    };
    let mut stages: Vec<String> = Vec::new();
    let out = job
        .run(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |r| {
                if let TaskReport::Stage { stage, detail, .. } = r {
                    stages.push(format!("{stage}: {detail}"));
                }
            },
            &AtomicBool::new(false),
        )
        .unwrap();
    assert!(
        fake.inner
            .cmds()
            .iter()
            .any(|c| c.contains("export_model.py")),
        "{:?}",
        fake.inner.cmds()
    );
    assert!(
        stages
            .iter()
            .any(|s| s.starts_with("installing the model: exporting yolo26n")),
        "{stages:?}"
    );
    assert!(
        out.result["installed"]
            .as_str()
            .unwrap()
            .contains("exported yolo26n")
    );
    assert!(t.0.join("models/yolo26n.onnx").is_file());
    let saved = writer.0.lock().unwrap().clone();
    assert!(
        saved
            .models
            .iter()
            .any(|m| m.effective_name() == "yolo26n" && !m.enabled)
    );
}

#[test]
fn restricted_licences_need_a_confirmation() {
    let t = tmp("model-licence");
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("resource:model:deimv2-s".into());
    let p = Platform::current();
    let e = plan_autolabel(&cfg, req.clone(), &no_gpu())
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("--confirm-license") && e.contains("Non-commercial"),
        "{e}"
    );
    req.confirm_license = true;
    let r = plan_autolabel(&cfg, req, &no_gpu());
    if crate::resources::export::unsupported_reason(p.os, p.arch).is_none() {
        assert!(r.is_ok(), "{:?}", r.err());
    }
}

#[test]
fn a_local_model_file_is_added_with_family_auto() {
    let t = tmp("model-local");
    let rels = frames(&t.0, 1, false);
    std::fs::create_dir_all(t.0.join("models")).unwrap();
    std::fs::write(t.0.join("models/mine.onnx"), b"onnx").unwrap();
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("local:mine.onnx".into());
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(Arc::new(FakeDetector::new(
        [(
            rels[0].clone(),
            vec![det("Car", 0.9, [1.0, 1.0, 30.0, 20.0])],
        )]
        .into(),
    )));
    // No writer: the run uses the entry, says it was not saved.
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["by_label"], serde_json::json!({"car": 1}));
    assert!(
        out.result["warnings"][0]
            .as_str()
            .unwrap()
            .contains("not saved"),
        "{}",
        out.result
    );
    let f = labels_of(&t.0.join("dataset"), &rels[0]);
    assert_eq!(f.boxes[0].model_label, None, "a case-only change");
    assert_eq!(f.auto_run.unwrap().labeler, "model:mine@auto");
}

#[test]
fn a_failing_auto_family_names_the_fix() {
    struct Broken;
    impl Detector for Broken {
        fn detect(
            &self,
            _: &Config,
            _: &ModelConfig,
            _: Option<&str>,
            _: &[Image],
            _: f32,
            _: &AtomicBool,
        ) -> Result<super::super::relabel::Detections> {
            bail!("could not auto-detect the model family from its outputs")
        }
    }
    let t = tmp("model-broken");
    frames(&t.0, 1, false);
    std::fs::create_dir_all(t.0.join("models")).unwrap();
    std::fs::write(t.0.join("models/odd.onnx"), b"onnx").unwrap();
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.with_model = Some("local:odd.onnx".into());
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(Arc::new(Broken));
    let e = format!("{:#}", run_job(&job, &LabelFake::default()).unwrap_err());
    assert!(
        e.contains("family auto") && e.contains("Models card"),
        "{e}"
    );
}

fn run_cancellable(
    job: &AutolabelJob,
    fake: &LabelFake,
    cancel: &AtomicBool,
) -> Result<TaskOutcome> {
    job.run(
        TaskContext {
            runner: fake,
            fetcher: fake,
        },
        &mut |_| {},
        cancel,
    )
}

#[test]
fn script_flags_follow_the_run_options() {
    let t = tmp("flags");
    frames(&t.0, 1, false);
    let cfg = config(&t.0);
    let fake = LabelFake::default();
    let argv = |edit: &dyn Fn(&mut AutolabelRequest)| -> Vec<String> {
        let mut req = AutolabelRequest::new(FrameFilter::parse("again=1", "unreviewed").unwrap());
        edit(&mut req);
        let job = plan_autolabel(&cfg, req, &host()).unwrap();
        run_job(&job, &fake).unwrap();
        let cmd = fake.cmds.lock().unwrap().last().unwrap().clone();
        cmd.args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    };
    let after = |a: &[String], flag: &str| {
        a.iter()
            .position(|x| x == flag)
            .and_then(|i| a.get(i + 1).cloned())
    };
    let has = |a: &[String], flag: &str| a.iter().any(|x| x == flag);
    // The defaults: batches of 8, a score cutoff with its audit sample, the next frame prefetched.
    let a = argv(&|_| {});
    assert_eq!(after(&a, "--vlm-batch").as_deref(), Some("8"), "{a:?}");
    assert_eq!(
        after(&a, "--vlm-min-score").as_deref(),
        Some("0.15"),
        "{a:?}"
    );
    assert_eq!(after(&a, "--vlm-sample").as_deref(), Some("0.02"), "{a:?}");
    assert!(has(&a, "--prefetch"), "{a:?}");
    // Everything off.
    let a = argv(&|r| {
        r.vlm_batch = false;
        r.vlm_min_score = None;
        r.prefetch = false;
    });
    assert_eq!(after(&a, "--vlm-batch").as_deref(), Some("1"), "{a:?}");
    assert!(
        !has(&a, "--vlm-min-score") && !has(&a, "--vlm-sample") && !has(&a, "--prefetch"),
        "{a:?}"
    );
    // A minimum score.
    let a = argv(&|r| r.vlm_min_score = Some(0.2));
    assert_eq!(
        after(&a, "--vlm-min-score").as_deref(),
        Some("0.2"),
        "{a:?}"
    );
    assert_eq!(after(&a, "--vlm-batch").as_deref(), Some("8"), "{a:?}");
    // No VLM: no VLM flags, whatever the options say.
    let a = argv(&|r| {
        r.vlm = None;
        r.vlm_min_score = Some(0.5);
    });
    assert!(
        !has(&a, "--vlm") && !has(&a, "--vlm-batch") && !has(&a, "--vlm-min-score"),
        "{a:?}"
    );
    assert!(has(&a, "--prefetch"), "{a:?}");
    // The night extras: the enhanced copy by default, MegaDetector with its weights when asked.
    let a = argv(&|_| {});
    assert_eq!(
        after(&a, "--night-enhance").as_deref(),
        Some("clahe"),
        "{a:?}"
    );
    assert!(!has(&a, "--mdv6"), "{a:?}");
    let a = argv(&|r| {
        r.night_enhance = Some(crate::model::enhance::Preprocess::None);
        r.mdv6 = true;
        r.mdv6_threshold = 0.25;
    });
    assert!(!has(&a, "--night-enhance"), "{a:?}");
    let weights = after(&a, "--mdv6").unwrap();
    assert!(
        weights
            .replace('\\', "/")
            .ends_with("export-weights/mdv6-yolov9-c/MDV6-yolov9-c.pt"),
        "{weights}"
    );
    assert_eq!(
        after(&a, "--mdv6-threshold").as_deref(),
        Some("0.25"),
        "{a:?}"
    );
    assert!(
        fake.inner
            .fetched
            .lock()
            .unwrap()
            .contains(&"model:mdv6-yolov9-c".to_string()),
        "the weights are fetched"
    );
}

#[test]
fn a_night_run_records_its_extras_and_never_accepts_megadetector_alone() {
    let t = tmp("night-extras");
    let rels = frames(&t.0, 2, true);
    let cfg = config(&t.0);
    let fake = LabelFake {
        boxes: Some(serde_json::json!([
            {"label": "car", "bbox": [1, 1, 30, 20], "score": 0.82, "agree": true,
             "sources": {"gdino": 0.7, "rfdetr": 0.94, "mdv6": 0.9}},
            {"label": "raccoon", "bbox": [35, 20, 60, 46], "score": 0.92, "agree": true,
             "sources": {"mdv6": 0.92}, "animal_guess": true,
             "species_scores": {"raccoon": 0.41, "cat": 0.3}}
        ])),
        ..LabelFake::default()
    };
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.mdv6 = true;
    let job = plan_autolabel(&cfg, req, &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    let rep = &out.result;
    assert_eq!(rep["night_enhance"], "clahe", "{rep}");
    assert_eq!(rep["mdv6"], "mdv6-yolov9-c at 0.2", "{rep}");
    assert_eq!(rep["frames_enhanced"], 2, "{rep}");
    assert_eq!(rep["enhanced_boxes"]["gdino"], 2, "{rep}");
    assert_eq!(
        (&rep["mdv6_votes"], &rep["mdv6_added"], &rep["mdv6_guesses"]),
        (&2.into(), &2.into(), &2.into()),
        "{rep}"
    );
    assert!(
        out.summary
            .contains("2 night or IR frames also labelled on a copy enhanced by clahe (2 boxes"),
        "{}",
        out.summary
    );
    assert!(
        out.summary.contains("MegaDetector: 2 votes"),
        "{}",
        out.summary
    );
    let dir = t.0.join("dataset");
    for rel in &rels {
        let f = labels_of(&dir, rel);
        let marker = f.auto_run.as_ref().unwrap();
        assert!(
            marker.labeler.ends_with(" + mdv6-yolov9-c + night-clahe"),
            "{marker:?}"
        );
        // The car the labelers agree on keeps their triage; MegaDetector's vote is in its labelers.
        let car = f.boxes.iter().find(|b| b.label == "car").unwrap();
        assert_eq!(car.auto.triage, Some(Triage::Accept));
        assert!(car.auto.labelers.contains_key("mdv6"));
        // The raccoon only MegaDetector found: review, whatever its score and `agree` say.
        let rac = f.boxes.iter().find(|b| b.label == "raccoon").unwrap();
        assert_eq!(rac.auto.triage, Some(Triage::Review));
        assert!(
            rac.auto
                .why
                .iter()
                .any(|w| w.starts_with("animal? MegaDetector")),
            "{:?}",
            rac.auto.why
        );
        assert_eq!(rac.state, BoxState::Pending);
    }
    // The same run again skips them, and so does a run without MegaDetector: the marker covers it.
    let mut again = AutolabelRequest::new(FrameFilter::default());
    again.mdv6 = true;
    let job = plan_autolabel(&cfg, again, &host()).unwrap();
    assert_eq!(job.preview().unwrap().skipped_done, 2);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    assert_eq!(job.preview().unwrap().skipped_done, 2);
    // A run with another enhancement labels them again.
    let mut gamma = AutolabelRequest::new(FrameFilter::default());
    gamma.night_enhance = Some(crate::model::enhance::Preprocess::Gamma(0.6));
    let job = plan_autolabel(&cfg, gamma, &host()).unwrap();
    assert_eq!(job.preview().unwrap().skipped_done, 0);
}

/// [`FakeDetector`] that writes label files (a reviewer's saves) while the model runs.
struct ReopeningDetector {
    dets: BTreeMap<String, Vec<Det>>,
    rewrite: Vec<(PathBuf, LabelFile)>,
}

impl Detector for ReopeningDetector {
    fn detect(
        &self,
        _: &Config,
        _: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        _: f32,
        _: &AtomicBool,
    ) -> Result<super::super::relabel::Detections> {
        for (path, f) in &self.rewrite {
            labels::write(path, f).unwrap();
        }
        Ok(super::super::relabel::Detections {
            frames: images
                .iter()
                .map(|i| {
                    (
                        i.frame.clone(),
                        self.dets.get(&i.frame).cloned().unwrap_or_default(),
                    )
                })
                .collect(),
            device: device.unwrap_or("openvino:cpu").to_string(),
            cancelled: false,
            load_s: None,
        })
    }
}

/// A frame whose enhancement failed in the script gets no `night-<mode>` in its marker, so the
/// next run labels it again; the others are skipped.
#[test]
fn a_frame_whose_enhancement_failed_is_marked_without_it_and_labelled_again() {
    let t = tmp("night-failed");
    let rels = frames(&t.0, 2, true);
    let cfg = config(&t.0);
    let fake = LabelFake {
        not_enhanced: vec![rels[0].clone()],
        ..LabelFake::default()
    };
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["frames_enhanced"], 1, "{}", out.result);
    let dir = t.0.join("dataset");
    let failed = labels_of(&dir, &rels[0]).auto_run.unwrap().labeler;
    let done = labels_of(&dir, &rels[1]).auto_run.unwrap().labeler;
    assert!(!failed.contains("night-"), "{failed}");
    assert!(done.ends_with(" + night-clahe"), "{done}");
    let p = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host())
        .unwrap()
        .preview()
        .unwrap();
    assert_eq!(
        (p.skipped_done, p.frames.clone()),
        (1, vec![rels[0].clone()])
    );
}

/// A SAM 3 run, past the plan's login gate (it looks at this machine's token).
fn sam3_job(cfg: &Config) -> AutolabelJob {
    let mut job =
        plan_autolabel(cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    job.request.gdino = None;
    job.request.sam3 = true;
    job
}

#[test]
fn sam3_runs_in_the_gdino_seat_with_its_own_marker_and_never_accepts() {
    let t = tmp("sam3");
    let rels = frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let fake = LabelFake::default();

    let job = sam3_job(&cfg);
    assert_eq!(
        job.labeler(),
        "sam3 + rfdetr-large + qwen3-vl-2b + siglip2-base"
    );
    assert_eq!(Task::uses(&job), [catalog::SAM3_ID]);
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["frames"], 2);
    // The car both found at 0.82 would be `accept` with MM-Grounding-DINO.
    assert_eq!(out.result["accept"], 0, "{}", out.result);
    assert_eq!(out.result["review"], 4, "{}", out.result);
    let dir = t.0.join("dataset");
    let f = labels_of(&dir, &rels[0]);
    let car = f.boxes.iter().find(|b| b.label == "car").unwrap();
    assert_eq!(car.auto.triage, Some(labels::Triage::Review));
    assert!(car.auto.why.iter().any(|w| w.contains("SAM 3")), "{car:?}");
    assert_eq!(car.auto.labelers.keys().next().unwrap(), "rfdetr");
    assert!(car.auto.labelers.contains_key("sam3"), "{car:?}");
    assert_eq!(f.auto_run.unwrap().labeler, job.labeler());

    // The script's arguments: --sam3 with its folder, no --gdino.
    let cmd = fake.cmds.lock().unwrap().last().unwrap().clone();
    let weights = job.paths.weights.join("sam3");
    assert_eq!(arg_after(&cmd, "--sam3").unwrap(), weights);
    assert_eq!(
        arg_after(&cmd, "--sam3-threshold").unwrap(),
        Path::new("0.3")
    );
    assert!(arg_after(&cmd, "--gdino").is_none(), "{}", cmd.display());
    assert!(
        fake.inner
            .fetched
            .lock()
            .unwrap()
            .contains(&catalog::SAM3_ID.to_string())
    );

    // The same run again is covered; MM-Grounding-DINO's is another run.
    let e = run_job(&sam3_job(&cfg), &fake).unwrap_err().to_string();
    assert!(e.contains("all 2 frame(s)"), "{e}");
    let gdino =
        plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    assert!(Task::uses(&gdino).is_empty());
    let out = run_job(&gdino, &fake).unwrap();
    assert_eq!(out.result["frames"], 2);
    assert!(!out.summary.contains("SAM 3 threshold"), "{}", out.summary);
    // So is SAM 3 after it: a gdino marker does not skip these frames.
    assert_eq!(run_job(&sam3_job(&cfg), &fake).unwrap().result["frames"], 2);
}

#[test]
fn sam3_can_run_without_rfdetr() {
    let t = tmp("sam3-alone");
    frames(&t.0, 1, false);
    let cfg = config(&t.0);
    let fake = LabelFake::default();
    let mut job = sam3_job(&cfg);
    job.request.rfdetr = false;
    job.request.sam3_threshold = 0.45;
    let out = run_job(&job, &fake).unwrap();
    let cmd = fake.cmds.lock().unwrap().last().unwrap().clone();
    assert_eq!(
        arg_after(&cmd, "--sam3-threshold").unwrap(),
        Path::new("0.45")
    );
    assert!(arg_after(&cmd, "--rfdetr").is_none(), "{}", cmd.display());
    assert!(
        out.summary.contains("SAM 3 threshold 0.45"),
        "{}",
        out.summary
    );
}

#[test]
fn a_rerun_at_a_new_sam3_threshold_is_skipped_by_the_marker_without_again() {
    let t = tmp("sam3-again");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let fake = LabelFake::default();
    run_job(&sam3_job(&cfg), &fake).unwrap();
    let mut rerun = sam3_job(&cfg);
    rerun.request.sam3_threshold = 0.45;
    let p = rerun.preview().unwrap();
    assert_eq!((p.taken, p.skipped_done), (0, 2), "{p:?}");
    assert!(
        p.warnings
            .iter()
            .any(|w| w.contains("not the SAM 3 threshold")),
        "{p:?}"
    );
    assert!(run_job(&rerun, &fake).is_err(), "nothing left to label");
    rerun.request.frames = FrameFilter::parse("again=1", "unreviewed").unwrap();
    assert_eq!(rerun.preview().unwrap().taken, 2);
    assert_eq!(run_job(&rerun, &fake).unwrap().result["frames"], 2);
    let cmd = fake.cmds.lock().unwrap().last().unwrap().clone();
    assert_eq!(
        arg_after(&cmd, "--sam3-threshold").unwrap(),
        Path::new("0.45")
    );
}

#[test]
fn a_cancelled_labelers_run_keeps_the_finished_frames_and_a_rerun_resumes() {
    let t = tmp("keep");
    let rels = frames(&t.0, 5, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // Four lines written: three frames, the fourth cut off by the kill.
    let fake = LabelFake {
        stop_after: Some(4),
        ..LabelFake::default()
    };
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    // The order the run takes them in: its boxes change the queue's order afterwards.
    let list: Vec<String> = queue::build(&dir, &job.request.frames.filters().unwrap())
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
    let cancel = AtomicBool::new(false);
    let out = run_cancellable(&job, &fake, &cancel).unwrap();
    assert!(cancel.load(std::sync::atomic::Ordering::SeqCst));
    let rep = &out.result;
    assert_eq!(rep["cancelled"], true, "{rep}");
    assert_eq!(
        (rep["frames_done"].as_u64(), rep["frames_total"].as_u64()),
        (Some(3), Some(5)),
        "{rep}"
    );
    assert_eq!(rep["frames"], 3);
    assert_eq!(
        rep["added"], 6,
        "two class boxes on each of three frames: {rep}"
    );
    assert!(
        rep["warnings"].as_array().unwrap().is_empty(),
        "the cut-off line is no warning: {rep}"
    );
    assert!(
        out.summary
            .starts_with("stopped by Cancel after 3 of 5 frames; those 3 were saved for review"),
        "{}",
        out.summary
    );
    assert!(!job.work.exists(), "the work folder is removed");
    let labeler = rep["labeler"].as_str().unwrap();
    // The proposals follow the frame list's order: the first three are done.
    assert_eq!(list.len(), 5);
    for rel in &list[..3] {
        let f = labels_of(&dir, rel);
        assert_eq!(f.boxes.len(), 2, "{rel}");
        assert_eq!(f.auto_run.as_ref().unwrap().labeler, labeler);
    }
    for rel in &list[3..] {
        let f = Frame::resolve(&dir, rel).unwrap().labels().unwrap();
        assert!(f.is_none_or(|f| f.auto_run.is_none()), "{rel}");
    }
    // A rerun of the same labelers skips the three and labels the other two.
    let job2 =
        plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out2 = run_job(&job2, &LabelFake::default()).unwrap();
    assert_eq!(
        (
            out2.result["frames"].as_u64(),
            out2.result["skipped_done"].as_u64(),
            out2.result["cancelled"].as_bool()
        ),
        (Some(2), Some(3), Some(false)),
        "{}",
        out2.result
    );
    for rel in &rels {
        assert!(labels_of(&dir, rel).auto_run.is_some(), "{rel}");
    }
}

/// The run's GPU note comes from the card's free memory as `backend::vram` reads it; in tests that
/// is the card the test sets, never this machine's (whatever other programs hold on it).
#[test]
fn a_labelers_run_on_a_card_short_of_memory_says_so() {
    use crate::backend::detect::GpuVendor;
    use crate::backend::vram::{MemoryKind, Source as VramSource, VramReading, test_cards};
    let t = tmp("short-card");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let Some(capability::Accelerator::Cuda { ordinal, .. }) = job.accelerator.clone() else {
        // Apple silicon: unified memory, no free-memory note.
        return;
    };
    let _card = test_cards::set(vec![test_cards::Card {
        cuda_ordinal: Some(ordinal),
        reading: VramReading {
            index: 0,
            name: "NVIDIA GeForce RTX 3060".into(),
            vendor: GpuVendor::Nvidia,
            kind: MemoryKind::Dedicated,
            total_mb: 12288,
            free_mb: 300,
            source: VramSource::Nvml,
        },
        holders: vec![],
    }]);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let warnings = out.result["warnings"].as_array().unwrap();
    assert!(
        warnings
            .iter()
            .any(|w| w.as_str().unwrap().contains("may run out of GPU memory")),
        "{}",
        out.result
    );
}

/// Every `*.labels.json` under `dir`.
fn label_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.to_string_lossy().ends_with(".labels.json") {
                out.push(p);
            }
        }
    }
    out
}

/// This box's memory (5 GB of commit free, its paging file on C: held by the 16 GB margin): a SAM
/// 3 run is refused before any process starts and nothing is written; with room on C: it runs.
#[test]
fn a_labelers_run_short_of_commit_is_refused_before_any_process() {
    use crate::training::commit::tests::{headroom, this_box};
    let t = tmp("commit");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let dir = t.0.join("dataset");
    let fake = LabelFake::default();
    let mut job = sam3_job(&cfg);
    job.headroom = || Some(this_box());
    let e = run_job(&job, &fake).unwrap_err().to_string();
    assert!(e.starts_with("this auto-label run needs about "), "{e}");
    assert!(
        e.contains("(PyTorch and RF-DETR L 2.6 GB + SAM 3 6.4 GB + Qwen3-VL 2B 7.9 GB"),
        "{e}"
    );
    assert!(
        e.contains(
            "5.0 GB is free and the paging file on C: can grow only while 16 GB stays free there \
             (15.2 GB free now). Free space on C:, put the paging file on another drive, or turn \
             off Qwen3-VL 2B or SAM 3"
        ),
        "{e}"
    );
    assert!(
        e.ends_with(&format!(
            "then start the job again. {}",
            crate::training::commit::OVERRIDE_HINT
        )),
        "{e}"
    );
    assert!(fake.inner.cmds().is_empty(), "{:?}", fake.inner.cmds());
    assert!(fake.cmds.lock().unwrap().is_empty());
    assert!(label_files(&dir).is_empty(), "{:?}", label_files(&dir));
    // Start anyway: it runs, its log has the warning with the same numbers, its summary says so.
    let mut anyway = job.clone();
    anyway.request.ignore_memory_check = true;
    let mut lines: Vec<String> = Vec::new();
    let out = anyway
        .run(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |p| {
                if let TaskReport::Line(l) = p {
                    lines.push(l.to_string());
                }
            },
            &AtomicBool::new(false),
        )
        .unwrap();
    let warn = format!(
        "memory check overridden: {}",
        e.trim_end_matches(crate::training::commit::OVERRIDE_HINT)
            .trim_end()
    );
    assert_eq!(
        lines
            .iter()
            .filter(|l| l.starts_with("memory check overridden: "))
            .collect::<Vec<_>>(),
        [&warn]
    );
    assert!(
        out.summary
            .ends_with(crate::training::commit::OVERRIDDEN_NOTE),
        "{}",
        out.summary
    );
    assert!(!fake.cmds.lock().unwrap().is_empty(), "the labelers ran");
    assert!(!label_files(&dir).is_empty());
    // With 19 GB more free on C: the paging file may grow by 16.2 GB: it runs.
    job.headroom = || {
        Some(headroom(
            &[r"c:\pagefile.sys 2935 24576"],
            23.65,
            5.05,
            &[(r"C:\", 34.2)],
        ))
    };
    job.request.frames.query.insert("again".into(), "1".into());
    let out = run_job(&job, &fake).unwrap();
    assert!(
        !out.summary.contains("overridden"),
        "nothing to override: {}",
        out.summary
    );
}

#[test]
fn a_cancelled_run_without_keep_on_cancel_writes_nothing() {
    let t = tmp("discard");
    let rels = frames(&t.0, 5, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let fake = LabelFake {
        stop_after: Some(4),
        ..LabelFake::default()
    };
    let mut req = AutolabelRequest::new(FrameFilter::default());
    req.keep_on_cancel = false;
    let job = plan_autolabel(&cfg, req, &host()).unwrap();
    let e = run_cancellable(&job, &fake, &AtomicBool::new(false)).unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_some(),
        "{e:#}"
    );
    for rel in &rels {
        let f = Frame::resolve(&dir, rel).unwrap().labels().unwrap();
        assert!(
            f.is_none_or(|f| f.auto_run.is_none() && f.boxes.is_empty()),
            "{rel}"
        );
    }
    assert!(!job.work.exists());
    // Cancelled before any frame finished: a plain cancel with keep_on_cancel too.
    let first = LabelFake {
        stop_after: Some(1),
        ..LabelFake::default()
    };
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let e = run_cancellable(&job, &first, &AtomicBool::new(false)).unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_some(),
        "{e:#}"
    );
    assert!(!job.work.exists());
}

#[test]
fn a_cancelled_model_run_keeps_the_finished_frames() {
    let t = tmp("keep-model");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let dets: BTreeMap<String, Vec<Det>> = rels
        .iter()
        .map(|r| (r.clone(), vec![det("car", 0.9, [1.0, 1.0, 30.0, 20.0])]))
        .collect();
    let plan = |keep: bool| {
        let mut req = AutolabelRequest::new(FrameFilter::default());
        req.with_model = Some("IPcam-general".into());
        req.keep_on_cancel = keep;
        let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
        let mut d = FakeDetector::new(dets.clone());
        d.stop_after = Some(3);
        job.detector = Some(Arc::new(d));
        job
    };
    // Without keep_on_cancel: nothing written.
    let e =
        run_cancellable(&plan(false), &LabelFake::default(), &AtomicBool::new(false)).unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_some(),
        "{e:#}"
    );
    for rel in &rels {
        let f = Frame::resolve(&dir, rel).unwrap().labels().unwrap();
        assert!(f.is_none_or(|f| f.auto_run.is_none()), "{rel}");
    }
    let job = plan(true);
    let cancel = AtomicBool::new(false);
    let out = run_cancellable(&job, &LabelFake::default(), &cancel).unwrap();
    let rep = &out.result;
    assert_eq!(rep["cancelled"], true, "{rep}");
    assert_eq!(
        (rep["frames_done"].as_u64(), rep["frames_total"].as_u64()),
        (Some(3), Some(4)),
        "{rep}"
    );
    assert_eq!(rep["added"], 3, "{rep}");
    assert!(
        out.summary
            .starts_with("stopped by Cancel after 3 of 4 frames"),
        "{}",
        out.summary
    );
    let marked: Vec<&String> = rels
        .iter()
        .filter(|r| {
            Frame::resolve(&dir, r)
                .unwrap()
                .labels()
                .unwrap()
                .is_some_and(|f| f.auto_run.is_some())
        })
        .collect();
    assert_eq!(marked.len(), 3, "{marked:?}");
}

/// An import of `<root>/clips` (one image, dHash, no Python) planned with the id the test
/// frames carry.
fn import_job(cfg: &Config, root: &Path, frames: usize) -> crate::training::import::job::ImportJob {
    use crate::training::import::{ImportRequest, ImportSource, Selection, plan_import};
    std::fs::create_dir_all(root.join("clips")).unwrap();
    std::fs::copy(root.join("src.jpg"), root.join("clips/a.jpg")).unwrap();
    let mut r = ImportRequest::new(ImportSource::Path(root.join("clips")));
    r.license_confirmed = true;
    r.selection = Selection::Dhash;
    r.frames = frames;
    let mut j = plan_import(cfg, r, &host()).unwrap();
    j.id = "20261022-000000-abcd".into();
    j
}

#[test]
fn a_run_follows_an_import_and_is_skipped_when_it_wrote_nothing() {
    let t = tmp("follow");
    let _ = frames(&t.0, 1, true);
    let cfg = config(&t.0);
    let mut imp = import_job(&cfg, &t.0, 50);
    imp.dataset_dir = t.0.join("elsewhere");
    let mut job = plan_autolabel(
        &cfg,
        AutolabelRequest::new(FrameFilter::parse("scene=ir,again=1,limit=3", "any").unwrap()),
        &host(),
    )
    .unwrap();
    assert_eq!((job.after.as_deref(), job.finish.is_none()), (None, true));
    super::super::follow_import(&mut job, &imp);
    assert_eq!(job.after.as_deref(), Some("20261022-000000-abcd"));
    assert_eq!(job.dataset_dir, t.0.join("elsewhere"));
    let f = &job.request.frames;
    assert_eq!(f.import(), Some("20261022-000000-abcd"));
    assert_eq!(
        (f.query["status"].as_str(), f.query["source"].as_str()),
        ("any", "all")
    );
    assert!(!f.again() && !f.query.contains_key("scene"), "{f:?}");
    assert_eq!(f.limit, 50);
    assert_eq!(Task::after(&job), Some("20261022-000000-abcd"));
    assert!(
        job.title().contains("import 20261022-000000-abcd"),
        "{}",
        job.title()
    );
    let rec = TaskRecord::new(&job, String::new());
    assert_eq!(rec.describe(), "queued (after 20261022-000000-abcd)");
    // The limit follows the import's frame count, capped.
    imp.request.frames = super::super::MAX_LIMIT + 5;
    super::super::follow_import(&mut job, &imp);
    assert_eq!(job.request.frames.limit, super::super::MAX_LIMIT);

    // The import it follows.
    let mut dep = TaskRecord::new(&imp, String::new());
    dep.state = RunState::Done;
    dep.result = Some(serde_json::json!({ "frames": 7 }));
    assert_eq!(job.skip_reason(&dep), None);
    dep.result = Some(serde_json::json!({ "frames": 0 }));
    assert_eq!(
        job.skip_reason(&dep).as_deref(),
        Some(super::super::NO_NEW_FRAMES)
    );
    for (st, why) in [
        (RunState::Failed, "not run: the import it follows failed"),
        (
            RunState::Cancelled,
            "not run: the import it follows was cancelled",
        ),
    ] {
        dep.state = st;
        assert_eq!(job.skip_reason(&dep).as_deref(), Some(why));
    }
}

#[test]
fn a_chained_run_rejects_low_boxes_then_accepts_then_switches_the_folder() {
    use crate::training::finish::Finish;
    let t = tmp("finish");
    let rels = frames(&t.0, 2, true);
    let cfg = config(&t.0);
    let imp = import_job(&cfg, &t.0, 2);
    let mut job =
        plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    super::super::follow_import(&mut job, &imp);
    let writer = Arc::new(MemWriter(Mutex::new(cfg.clone())));
    let folder = t.0.join("dataset");
    let other = t.0.join("other");
    std::fs::create_dir_all(&other).unwrap();
    job.finish = Some(Finish {
        reject_below: Some(0.5),
        accept_auto: true,
        review_folder: Some(other.clone()),
        config_writer: Some(writer.clone()),
    });
    let out = run_job(&job, &LabelFake::default()).unwrap();
    // The raccoon (0.31, review) is rejected; then the car (accept) alone settles the frames.
    assert!(
        out.summary
            .contains("then: rejected 2 auto box(es) scoring below 0.5 on 2 frame(s) of import"),
        "{}",
        out.summary
    );
    assert!(
        out.summary.contains("accepted 2 frame(s)"),
        "{}",
        out.summary
    );
    assert!(
        out.summary.contains("the Review tab now shows"),
        "{}",
        out.summary
    );
    assert_eq!(out.result["finish"].as_array().unwrap().len(), 3);
    for rel in &rels {
        let f = labels_of(&folder, rel);
        assert_eq!(f.status, Status::Reviewed, "{rel}");
        assert!(f.bulk_accepted);
        let raccoon = f.boxes.iter().find(|b| b.label == "raccoon").unwrap();
        assert_eq!(raccoon.state, BoxState::Rejected);
        assert_eq!(raccoon.reason.as_deref(), Some("low_score"));
        let car = f.boxes.iter().find(|b| b.label == "car").unwrap();
        assert_eq!(car.state, BoxState::Accepted);
    }
    assert_eq!(writer.0.lock().unwrap().collect.review_dir, Some(other));
}

/// `missing_only` runs.
mod missing {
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
        let mut req =
            AutolabelRequest::new(FrameFilter::parse("status=any", "unreviewed").unwrap());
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
}

/// A reviewed file with one drawn car where the fake labelers find theirs, plus `extra` boxes.
fn reviewed_car(extra: Vec<labels::LabelBox>) -> LabelFile {
    let mut boxes = vec![labels::LabelBox {
        label: "car".into(),
        bbox: [1.0, 1.0, 30.0, 20.0],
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
    }];
    boxes.extend(extra);
    LabelFile {
        status: Status::Reviewed,
        reviewed_at: Some("2026-10-22T12:00:00.000Z".into()),
        boxes,
        ..LabelFile::default()
    }
}

/// A decided model box.
fn decided(label: &str, bbox: [f32; 4], state: BoxState) -> labels::LabelBox {
    labels::LabelBox {
        label: label.into(),
        bbox,
        source: Source::Model,
        score: Some(0.4),
        state,
        origin: Some(labels::Origin::Prediction),
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

fn review_queue(dir: &Path) -> Vec<String> {
    crate::collect::layout::read_review(&dir.join(crate::collect::layout::REVIEW_QUEUE_FILE))
        .into_iter()
        .map(|l| l.frame)
        .collect()
}

/// A SAM 3 run over `filter`, no VLM or SigLIP.
fn sam3_over(cfg: &Config, filter: &str) -> AutolabelJob {
    let mut job = sam3_job(cfg);
    job.request.frames = FrameFilter::parse(filter, "unreviewed").unwrap();
    job.request.vlm = None;
    job.request.siglip = false;
    job
}

/// The boxes every frame gets in the reviewed-frame runs: a confident second sight of the drawn
/// car, a confident person (both with a VLM yes, which the fake's script can give whatever the
/// request says), a weak dog.
fn sam3_boxes() -> serde_json::Value {
    let yes = serde_json::json!({"answer": "person", "expected": "person", "ok": true});
    serde_json::json!([
        {"label": "car", "bbox": [1, 1, 30, 20], "score": 0.35, "agree": false,
         "sources": {"sam3": 0.7}, "vlm": yes},
        {"label": "person", "bbox": [40, 5, 60, 40], "score": 0.45, "agree": false,
         "sources": {"sam3": 0.9}, "vlm": yes},
        {"label": "dog", "bbox": [2, 25, 30, 46], "score": 0.1, "agree": false,
         "sources": {"sam3": 0.2}}
    ])
}

#[test]
fn a_lone_box_with_no_vlm_answer_is_counted_and_reopens_nothing() {
    let t = tmp("unchecked");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    labels::write(
        &Frame::resolve(&dir, &rels[0]).unwrap().labels,
        &reviewed_car(vec![]),
    )
    .unwrap();
    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "status=any,limit=20");
    let fake = LabelFake {
        boxes: Some(serde_json::json!([
            {"label": "person", "bbox": [40, 5, 60, 40], "score": 0.45, "agree": false,
             "sources": {"sam3": 0.9}},
            {"label": "dog", "bbox": [2, 25, 30, 46], "score": 0.45, "agree": false,
             "sources": {"sam3": 0.9}, "vlm_skipped": "score"}
        ])),
        ..LabelFake::default()
    };
    let out = run_job(&job, &fake).unwrap();
    let rep = &out.result;
    assert_eq!(rep["filtered_unchecked"], 2, "{rep}");
    assert_eq!((&rep["added"], &rep["reopened"]), (&0.into(), &0.into()));
    assert!(
        out.summary
            .contains("2 found by one labeler with no VLM yes"),
        "{}",
        out.summary
    );
    let f = labels_of(&dir, &rels[0]);
    assert_eq!((f.status, f.boxes.len()), (Status::Reviewed, 1));
    assert!(f.auto_run.is_some());
}

#[test]
fn a_confirmed_empty_frame_nobody_reviewed_takes_only_the_marker() {
    let t = tmp("empty-unreviewed");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let path = Frame::resolve(&dir, &rels[0]).unwrap().labels;
    let empty = LabelFile {
        empty_confirmed: true,
        ..LabelFile::default()
    };
    labels::write(&path, &empty).unwrap();
    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "limit=20");
    let fake = LabelFake {
        boxes: Some(sam3_boxes()),
        ..LabelFake::default()
    };
    let rep = run_job(&job, &fake).unwrap().result;
    assert_eq!(rep["added"], 0, "{rep}");
    assert_eq!(rep["filtered_closed"], 3, "{rep}");
    let f = labels_of(&dir, &rels[0]);
    assert!(f.boxes.is_empty(), "{f:?}");
    assert!(f.auto_run.is_some(), "{f:?}");
}

#[test]
fn a_rerun_over_reviewed_frames_only_reopens_for_confident_new_objects() {
    let t = tmp("reviewed");
    let rels = frames(&t.0, 5, false);
    let dir = t.0.join("dataset");
    let write = |rel: &str, f: &LabelFile| {
        labels::write(&Frame::resolve(&dir, rel).unwrap().labels, f).unwrap();
    };
    // 0: the person is new. 1: a person is labelled, nothing is new. 2: the person sits on an
    // accepted cat. 3: skipped. 4: confirmed empty.
    let person = [40.0, 5.0, 60.0, 40.0];
    write(
        &rels[0],
        &reviewed_car(vec![decided(
            "dog",
            [2.0, 25.0, 30.0, 46.0],
            BoxState::Rejected,
        )]),
    );
    write(
        &rels[1],
        &reviewed_car(vec![decided("person", person, BoxState::Accepted)]),
    );
    write(
        &rels[2],
        &reviewed_car(vec![decided("cat", person, BoxState::Accepted)]),
    );
    let mut skipped = reviewed_car(vec![]);
    skipped.status = Status::Skipped;
    write(&rels[3], &skipped);
    write(
        &rels[4],
        &LabelFile {
            empty_confirmed: true,
            boxes: Vec::new(),
            ..reviewed_car(vec![])
        },
    );
    let before: Vec<LabelFile> = rels.iter().map(|r| labels_of(&dir, r)).collect();
    // Only the frames of this run in the queue file: nothing was reviewed through it.
    let queued_before = review_queue(&dir);

    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "status=any,limit=20");
    let fake = LabelFake {
        boxes: Some(sam3_boxes()),
        ..LabelFake::default()
    };
    let out = run_job(&job, &fake).unwrap();
    let rep = &out.result;
    assert_eq!(rep["frames"], 5, "{rep}");
    assert_eq!(rep["added"], 1, "the person of frame 0: {rep}");
    assert_eq!(rep["reopened"], 1, "{rep}");
    assert_eq!(
        rep["filtered_low_score"], 3,
        "the dog, frames 0 to 2: {rep}"
    );
    assert_eq!(
        rep["filtered_other_object"], 1,
        "the person on the cat: {rep}"
    );
    assert_eq!(
        rep["filtered_closed"], 6,
        "three boxes on frames 3 and 4: {rep}"
    );
    assert_eq!(
        rep["votes"], 6,
        "cars 0 to 3, the dog on frame 0's rejected dog, the person of frame 1: {rep}"
    );
    assert_eq!(rep["annotated"], 0, "a vote is no annotation: {rep}");
    assert!(
        out.summary.contains("leave exports until you save"),
        "{}",
        out.summary
    );
    assert!(out.summary.contains("Ask again"), "{}", out.summary);
    assert!(out.summary.contains("Restore reopened"), "{}", out.summary);
    assert!(out.summary.contains("3 not confident"), "{}", out.summary);

    let after: Vec<LabelFile> = rels.iter().map(|r| labels_of(&dir, r)).collect();
    // Decided boxes: every field but the `labelers` a vote adds, byte for byte.
    let bare = |b: &labels::LabelBox| {
        let mut b = b.clone();
        b.auto.labelers.clear();
        serde_json::to_string(&b).unwrap()
    };
    for (i, (a, b)) in after.iter().zip(&before).enumerate() {
        for (x, y) in a.boxes.iter().zip(&b.boxes) {
            assert_eq!(bare(x), bare(y), "frame {i}");
        }
        assert_eq!(
            a.auto_run.as_ref().unwrap().labeler,
            rep["labeler"].as_str().unwrap(),
            "frame {i}"
        );
    }
    // Frame 0: reopened, with a note and one new pending box; the vote on its drawn car.
    let f0 = &after[0];
    assert_eq!(f0.status, Status::Unreviewed);
    assert_eq!(f0.boxes.len(), 3);
    assert_eq!(f0.boxes[0].auto.labelers["sam3"], 0.7);
    assert_eq!(f0.boxes[2].state, BoxState::Pending);
    assert_eq!(
        f0.disagreement.as_deref(),
        Some("re-label by sam3: 1 new box"),
        "the short name"
    );
    // The others keep their status and their boxes.
    for i in 1..5 {
        assert_eq!(after[i].status, before[i].status, "frame {i}");
        assert_eq!(after[i].boxes.len(), before[i].boxes.len(), "frame {i}");
        assert_eq!(after[i].disagreement, None, "frame {i}");
    }
    assert!(!labels::auto_accept_eligible(&after[3]));
    // Only the reopened frame is queued, once more; a vote queues nothing.
    let queued = review_queue(&dir);
    assert_eq!(
        queued.len(),
        queued_before.len(),
        "every frame was queued by the import: {queued:?}"
    );
    assert_eq!(rep["sample"], serde_json::json!([rels[0]]));
    // A rerun of the same labelers finds its markers.
    let job2 = sam3_over(&cfg, "status=any,limit=20");
    let e = run_job(&job2, &fake).unwrap_err().to_string();
    assert!(e.contains("all 5 frame(s)"), "{e}");
}

#[test]
fn a_vote_only_write_adds_nothing_to_the_review_queue() {
    let t = tmp("vote-queue");
    let rels = frames(&t.0, 1, false);
    let dir = t.0.join("dataset");
    let fr = Frame::resolve(&dir, &rels[0]).unwrap();
    labels::write(&fr.labels, &reviewed_car(vec![])).unwrap();
    // The frame left the queue file: a reviewed frame from an older queue, or `source=all`.
    std::fs::write(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE), "").unwrap();
    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "status=reviewed,source=all");
    let fake = LabelFake {
        boxes: Some(serde_json::json!([sam3_boxes()[0]])),
        ..LabelFake::default()
    };
    let rep = run_job(&job, &fake).unwrap().result;
    assert_eq!(
        (rep["votes"].as_u64(), rep["reopened"].as_u64()),
        (Some(1), Some(0))
    );
    assert!(review_queue(&dir).is_empty(), "{:?}", review_queue(&dir));
    assert_eq!(rep["sample"], serde_json::json!([]));
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.status, Status::Reviewed);
    assert_eq!(f.boxes[0].auto.labelers["sam3"], 0.7);
    assert_eq!(f.boxes[0].state, BoxState::Added);
}

#[test]
fn the_frames_status_is_read_when_the_file_is_written() {
    let t = tmp("write-time");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "limit=20");
    // Both unreviewed when selected. A reviewer saves frame 0 and skips frame 1 while the labelers
    // run, with the car drawn and nothing else on it.
    let mut skipped = reviewed_car(vec![]);
    skipped.status = Status::Skipped;
    let fake = LabelFake {
        saved_during_run: vec![
            (
                Frame::resolve(&dir, &rels[0]).unwrap().labels,
                reviewed_car(vec![]),
            ),
            (Frame::resolve(&dir, &rels[1]).unwrap().labels, skipped),
        ],
        boxes: Some(serde_json::json!([
            sam3_boxes()[2],
            {"label": "dog", "bbox": [35, 25, 60, 46], "score": 0.15, "agree": false,
             "sources": {"sam3": 0.3}}
        ])),
        ..LabelFake::default()
    };
    let rep = run_job(&job, &fake).unwrap().result;
    assert_eq!(rep["added"], 0, "{rep}");
    assert_eq!(rep["reopened"], 0, "{rep}");
    assert_eq!(rep["filtered_low_score"], 2, "{rep}");
    assert_eq!(rep["filtered_closed"], 2, "{rep}");
    let f0 = labels_of(&dir, &rels[0]);
    assert_eq!((f0.status, f0.boxes.len()), (Status::Reviewed, 1));
    assert!(f0.auto_run.is_some());
    let f1 = labels_of(&dir, &rels[1]);
    assert_eq!((f1.status, f1.boxes.len()), (Status::Skipped, 1));
    assert!(f1.auto_run.is_some());
}

#[test]
fn a_failed_run_keeps_its_finished_frames_and_still_fails() {
    let t = tmp("salvage");
    let rels = frames(&t.0, 5, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    for keep in [true, false] {
        let mut request = AutolabelRequest::new(FrameFilter::default());
        request.keep_on_cancel = keep;
        let job = plan_autolabel(&cfg, request, &host()).unwrap();
        let fake = LabelFake {
            fail_after: Some(if keep { 2 } else { 1 }),
            ..LabelFake::default()
        };
        let e = run_job(&job, &fake).unwrap_err();
        let text = format!("{e:#}");
        let n = if keep { 2 } else { 1 };
        assert!(
            text.contains(&format!("failed after {n} of ")),
            "keep {keep}: {text}"
        );
        assert!(text.contains("labels only the rest"), "{text}");
        assert!(text.contains("the GPU fell off the bus"), "{text}");
        assert!(!crate::training::pyenv::is_cancel(&e), "a failure: {text}");
        assert!(!job.work.exists(), "the work folder is removed");
    }
    // The finished frames are written with their markers, the others left alone.
    let labelled: Vec<&String> = rels
        .iter()
        .filter(|r| labels_of_opt(&dir, r).is_some_and(|f| f.auto_run.is_some()))
        .collect();
    assert_eq!(labelled.len(), 3, "2 frames, then 1 more: {labelled:?}");
    for r in &labelled {
        assert_eq!(labels_of(&dir, r).boxes.len(), 2, "{r}");
    }
    // A rerun resumes after them.
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let rep = run_job(&job, &LabelFake::default()).unwrap().result;
    assert_eq!(
        (rep["frames"].as_u64(), rep["skipped_done"].as_u64()),
        (Some(2), Some(3)),
        "{rep}"
    );
}

/// [`labels_of`] of a frame that may have no label file yet.
fn labels_of_opt(dir: &Path, rel: &str) -> Option<LabelFile> {
    Frame::resolve(dir, rel).unwrap().labels().unwrap()
}

#[test]
fn a_failed_run_says_so_when_it_reopened_frames() {
    let t = tmp("salvage-reopen");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    for r in &rels {
        labels::write(
            &Frame::resolve(&dir, r).unwrap().labels,
            &reviewed_car(vec![]),
        )
        .unwrap();
    }
    let cfg = config(&t.0);
    let job = sam3_over(&cfg, "status=reviewed");
    let fake = LabelFake {
        fail_after: Some(1),
        boxes: Some(sam3_boxes()),
        ..LabelFake::default()
    };
    let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(text.contains("failed after 1 of 3"), "{text}");
    assert!(text.contains("1 frames reopened"), "{text}");
    assert!(text.contains("leave exports"), "{text}");
    let reopened: Vec<LabelFile> = rels
        .iter()
        .map(|r| labels_of(&dir, r))
        .filter(|f| f.status == Status::Unreviewed)
        .collect();
    assert_eq!(reopened.len(), 1);
    assert!(reopened[0].disagreement.is_some());
    assert_eq!(review_queue(&dir).len(), 3, "still queued once");
}

#[test]
fn a_run_that_fails_with_nothing_finished_stays_a_plain_failure() {
    let t = tmp("salvage-none");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        fail_after: Some(0),
        ..LabelFake::default()
    };
    let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(text.starts_with("the auto-labeler failed: "), "{text}");
    assert!(text.contains("the GPU fell off the bus"), "{text}");
    assert!(!text.contains("saved"), "{text}");
}

#[test]
fn a_script_that_exits_without_its_summary_is_a_failure_that_keeps_its_frames() {
    let t = tmp("salvage-summary");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        no_summary_after: Some(2),
        ..LabelFake::default()
    };
    let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(text.contains("failed after 2 of 3"), "{text}");
    assert!(text.contains("without its summary"), "{text}");
    let n = rels
        .iter()
        .filter(|r| labels_of_opt(&dir, r).is_some_and(|f| f.auto_run.is_some()))
        .count();
    assert_eq!(n, 2);
}

#[test]
fn a_cancel_without_keep_on_cancel_still_discards_a_failing_run() {
    /// Sets the cancel flag, then dies with a plain error.
    struct DiesCancelled(LabelFake);
    impl CommandRunner for DiesCancelled {
        fn run(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
            let r = self.0.run(cmd, on_line, cancel);
            if r.is_err() {
                cancel.store(true, std::sync::atomic::Ordering::SeqCst);
            }
            r
        }
    }
    impl Fetcher for DiesCancelled {
        fn fetch(
            &self,
            res: &'static Resource,
            dir: &Path,
            progress: &mut dyn FnMut(u64, u64),
            cancel: &AtomicBool,
        ) -> Result<()> {
            self.0.fetch(res, dir, progress, cancel)
        }
    }
    let t = tmp("salvage-cancel");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let mut request = AutolabelRequest::new(FrameFilter::default());
    request.keep_on_cancel = false;
    let job = plan_autolabel(&cfg, request, &host()).unwrap();
    let fake = DiesCancelled(LabelFake {
        fail_after: Some(2),
        ..LabelFake::default()
    });
    let cancel = AtomicBool::new(false);
    let ctx = TaskContext {
        runner: &fake,
        fetcher: &fake,
    };
    assert!(job.run(ctx, &mut |_| {}, &cancel).is_err());
    for r in &rels {
        assert!(labels_of_opt(&dir, r).is_none(), "{r}: asked to discard");
    }
}

/// The frames holding an `auto_run` marker, sorted.
fn marked(dir: &Path, rels: &[String]) -> Vec<String> {
    let mut v: Vec<String> = rels
        .iter()
        .filter(|r| labels_of_opt(dir, r).is_some_and(|f| f.auto_run.is_some()))
        .cloned()
        .collect();
    v.sort();
    v
}

fn request(filter: &str) -> AutolabelRequest {
    AutolabelRequest::new(FrameFilter::parse(filter, "unreviewed").unwrap())
}

#[test]
fn the_preview_takes_what_the_run_then_takes() {
    let t = tmp("preview-run");
    let rels = frames(&t.0, 6, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    // Two frames carry the labelers' marker.
    let first = plan_autolabel(&cfg, request("limit=2"), &host()).unwrap();
    let p = first.preview().unwrap();
    assert_eq!((p.matched, p.taken, p.over_limit), (6, 2, 4), "{p:?}");
    assert_eq!(p.skipped_done, 0, "{p:?}");
    run_job(&first, &LabelFake::default()).unwrap();
    let before = marked(&dir, &rels);
    assert_eq!(before.len(), 2);
    assert!(p.frames.iter().all(|f| before.contains(f)), "{p:?}");

    // Limit below what is left: same frames, same skipped count as the run's own stage 1.
    let job = plan_autolabel(&cfg, request("limit=3"), &host()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!((p.matched, p.taken, p.over_limit), (6, 3, 1), "{p:?}");
    assert_eq!(p.skipped_done, 2, "{p:?}");
    assert_eq!(p.matched_by_status.unreviewed, 6, "{p:?}");
    assert_eq!(p.taken_by_status.unreviewed, 3, "{p:?}");
    let sel = job.select(true, None).unwrap();
    let selected: Vec<String> = sel.frames.iter().map(|f| f.rel.clone()).collect();
    assert_eq!(selected, p.frames);
    assert_eq!(sel.skipped_done, p.skipped_done);
    let rep = run_job(&job, &LabelFake::default()).unwrap().result;
    assert_eq!(rep["frames"], p.taken, "{rep}");
    assert_eq!(rep["skipped_done"], p.skipped_done, "{rep}");
    let after = marked(&dir, &rels);
    let new: BTreeSet<&String> = after.iter().filter(|f| !before.contains(f)).collect();
    assert_eq!(new, p.frames.iter().collect(), "the frames it previewed");

    // The count of the left-out frames does not stop at the limit.
    let job = plan_autolabel(&cfg, request("limit=1"), &host()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!((p.skipped_done, p.taken, p.over_limit), (5, 1, 0), "{p:?}");

    // again=1 takes them back, and a rerun would start from the same frames.
    let job = plan_autolabel(&cfg, request("again=1,limit=4"), &host()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!((p.skipped_done, p.taken, p.over_limit), (0, 4, 2), "{p:?}");
    assert!(p.warnings[0].contains("same frames first"), "{p:?}");
    let rep = run_job(&job, &LabelFake::default()).unwrap().result;
    assert_eq!(rep["frames"], 4, "{rep}");
    assert_eq!(rep["skipped_done"], 0, "{rep}");

    // A class the labelers did not look for: the marker does not cover it.
    let mut wider = cfg.clone();
    wider.collect.classes.push("wombat".into());
    let job = plan_autolabel(&wider, request("limit=20"), &host()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!((p.skipped_done, p.taken), (0, 6), "{p:?}");
}

#[test]
fn the_preview_puts_a_labeler_the_gpu_cannot_hold_first() {
    // A small Apple GPU (a CI virtual machine reports 4.2 GB): the VLM check cannot load there.
    use crate::training::autolabel::tests_gpu;
    use crate::training::capability::Accelerator;
    let t = tmp("preview-small-gpu");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    tests_gpu::set(Some(Accelerator::Mps {
        name: "Apple M1 (Virtual)".into(),
        memory_mb: 4300,
    }));
    let p = crate::training::autolabel::preview_autolabel(&cfg, request(""));
    tests_gpu::set(None);
    let p = p.unwrap();
    let first = p.warnings.first().expect("a GPU note");
    assert!(first.starts_with("This run would be refused:"), "{first}");
    assert!(first.contains("Qwen3-VL"), "{first}");
}

/// `train autolabel --dry-run` and the Auto-label tab's preview say first when a start now would
/// be refused for memory commit; a run that fits, a run with a model or no reading says nothing.
#[test]
fn the_preview_puts_a_commit_refusal_first() {
    use crate::training::commit::tests::{headroom, this_box};
    use crate::training::commit::tests_reading;
    let t = tmp("preview-commit");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let preview =
        |r: AutolabelRequest| crate::training::autolabel::preview_autolabel(&cfg, r).unwrap();
    let refusal = "This run would be refused if it started now: this auto-label run needs about";
    tests_reading::set(Some(this_box()));
    let p = preview(request(""));
    let mut model = request("");
    model.with_model = Some("IPcam-general".into());
    let with_model = preview(model);
    let mut light = request("");
    (light.gdino, light.vlm, light.siglip) = (None, None, false);
    let light = preview(light);
    tests_reading::set(Some(headroom(
        &[r"c:\pagefile.sys 2935 24576"],
        23.65,
        5.05,
        &[(r"C:\", 34.2)],
    )));
    let roomy = preview(request(""));
    tests_reading::set(None);
    let none = preview(request(""));
    let first = p.warnings.first().expect("a commit note");
    assert!(first.starts_with(refusal), "{first}");
    assert!(
        first.ends_with("then start the job again. The memory is read again when it starts."),
        "{first}"
    );
    for (what, p) in [
        ("a model", &with_model),
        ("RF-DETR L alone", &light),
        ("room on C:", &roomy),
        ("no reading", &none),
    ] {
        assert!(
            !p.warnings.iter().any(|w| w.starts_with(refusal)),
            "{what}: {:?}",
            p.warnings
        );
    }
}

#[test]
fn the_preview_needs_no_gpu_and_splits_by_status() {
    let t = tmp("preview-gates");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.allow_large_downloads = false;
    labels::write(
        &Frame::resolve(&dir, &rels[0]).unwrap().labels,
        &reviewed_car(vec![]),
    )
    .unwrap();
    let skipped = LabelFile {
        status: Status::Skipped,
        ..LabelFile::default()
    };
    labels::write(&Frame::resolve(&dir, &rels[1]).unwrap().labels, &skipped).unwrap();
    assert!(
        plan_autolabel(&cfg, request("status=any"), &no_gpu()).is_err(),
        "a run needs a GPU"
    );
    let p = crate::training::autolabel::preview_autolabel(&cfg, request("status=any")).unwrap();
    assert_eq!(
        (p.matched_by_status.reviewed, p.matched_by_status.skipped),
        (1, 1),
        "{p:?}"
    );
    assert_eq!(p.matched_by_status.unreviewed, 1, "{p:?}");
    assert_eq!(p.taken_by_status, p.matched_by_status, "{p:?}");
    assert!(
        p.warnings.iter().any(|w| w.contains("leave exports")),
        "a reviewed frame may reopen: {p:?}"
    );
    // A run of SAM 3 needs a login; a count does not.
    let mut sam3 = request("status=unreviewed");
    sam3.sam3 = true;
    sam3.gdino = None;
    let p = crate::training::autolabel::preview_autolabel(&cfg, sam3).unwrap();
    let e = p.estimate.unwrap();
    let phrases = p.phrases as f64;
    assert!(
        phrases >= cfg.collect.classes.len() as f64,
        "synonyms count"
    );
    assert!(
        (e.total_seconds - (2.0 + 0.2 * phrases)).abs() < 1e-9,
        "{e:?}"
    );
    assert!(p.warnings.is_empty(), "no reviewed frame: {:?}", p.warnings);
    // A bad filter and an unknown class stay errors.
    let mut bad = request("");
    bad.classes = Some(vec!["unicorn".into()]);
    assert!(crate::training::autolabel::preview_autolabel(&cfg, bad).is_err());
}

#[test]
fn phrases_are_counted_as_the_script_folds_them() {
    let t = tmp("preview-phrases");
    let mut cfg = config(&t.0);
    cfg.collect.classes = vec!["car".into(), "truck".into()];
    cfg.training.synonyms = [
        (
            "car".to_string(),
            vec!["Pickup  Truck".to_string(), "car".to_string()],
        ),
        ("truck".to_string(), vec!["pickup truck".to_string()]),
    ]
    .into();
    let p = crate::training::autolabel::preview_autolabel(&cfg, request("")).unwrap();
    assert_eq!(p.phrases, 2, "{p:?}");
}

/// Two boxes of `label` on one object, accepted: an overlap for a reviewer to look at, unless the
/// class is unwanted.
fn overlapping(label: &str) -> LabelFile {
    let at = |bbox: [f32; 4]| labels::LabelBox {
        label: label.into(),
        bbox,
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
    };
    LabelFile {
        status: Status::Reviewed,
        reviewed_at: Some("2026-10-22T12:00:00.000Z".into()),
        boxes: vec![at([1.0, 1.0, 30.0, 20.0]), at([2.0, 1.0, 30.0, 20.0])],
        ..LabelFile::default()
    }
}

#[test]
fn a_job_and_the_page_agree_on_an_overlap_of_an_unwanted_class() {
    let t = tmp("preview-wanted");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.collect.classes = vec!["car".into(), "person".into(), "dog".into()];
    cfg.collect.hidden_classes = vec!["dog".into()];
    let put = |i: usize, f: &LabelFile| {
        labels::write(&Frame::resolve(&dir, &rels[i]).unwrap().labels, f).unwrap();
    };
    put(0, &overlapping("car"));
    put(1, &overlapping("dog"));
    put(2, &overlapping("pottery"));
    put(3, &reviewed_car(vec![]));

    let query: BTreeMap<String, String> = [
        ("status", "reviewed"),
        ("auto", "overlaps"),
        ("source", "all"),
    ]
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .into();
    let mut page = queue::Filters::from_query(&query).unwrap();
    // Without the class rules the two unwanted frames count: the gap this closes.
    assert_eq!(queue::build(&dir, &page).items.len(), 3);
    page.wanted = Some((
        cfg.collect.classes.clone(),
        cfg.collect.hidden_classes.clone(),
    ));
    let on_page: Vec<String> = queue::build(&dir, &page)
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
    assert_eq!(on_page, [rels[0].clone()]);

    let job = plan_autolabel(&cfg, request("status=reviewed,auto=overlaps"), &host()).unwrap();
    let selected: Vec<String> = job
        .select(false, None)
        .unwrap()
        .frames
        .into_iter()
        .map(|f| f.rel)
        .collect();
    assert_eq!(selected, on_page);
    assert_eq!(job.preview().unwrap().frames, on_page);
}

#[test]
fn the_page_the_preview_and_the_run_agree_on_auto_both() {
    let t = tmp("preview-both");
    let rels = frames(&t.0, 6, false);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.collect.classes = vec!["car".into(), "person".into(), "dog".into()];
    cfg.collect.hidden_classes = vec!["dog".into()];
    let found = |label: &str, labelers: &[&str], state: BoxState| labels::LabelBox {
        bbox: [1.0, 1.0, 30.0, 20.0],
        state,
        auto: labels::AutoInfo {
            labelers: labelers.iter().map(|k| ((*k).to_string(), 0.5)).collect(),
            ..Default::default()
        },
        ..labels::tests_support::auto_box(label)
    };
    let pair = ["sam3", "rfdetr"];
    let put = |i: usize, status: Status, boxes: Vec<labels::LabelBox>| {
        let f = LabelFile {
            status,
            boxes,
            ..LabelFile::default()
        };
        labels::write(&Frame::resolve(&dir, &rels[i]).unwrap().labels, &f).unwrap();
    };
    let open = Status::Unreviewed;
    put(0, open, vec![found("car", &["sam3"], BoxState::Pending)]);
    put(1, open, vec![found("car", &pair, BoxState::Pending)]);
    let two = found("car", &pair, BoxState::Pending);
    put(2, open, vec![two.clone(), two]);
    put(3, open, vec![found("dog", &pair, BoxState::Pending)]);
    put(
        4,
        Status::Reviewed,
        vec![found("car", &pair, BoxState::Accepted)],
    );
    // rels[5]: no label file.
    let want = [rels[2].clone(), rels[1].clone()];

    let query: BTreeMap<String, String> = [("status", "any"), ("auto", "both"), ("source", "all")]
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .into();
    let mut page = queue::Filters::from_query(&query).unwrap();
    page.wanted = Some((
        cfg.collect.classes.clone(),
        cfg.collect.hidden_classes.clone(),
    ));
    let on_page: Vec<String> = queue::build(&dir, &page)
        .items
        .into_iter()
        .map(|i| i.frame)
        .collect();
    assert_eq!(on_page, want);

    let job = plan_autolabel(&cfg, request("status=any,auto=both"), &host()).unwrap();
    let p = job.preview().unwrap();
    assert_eq!(p.frames, want);
    assert_eq!((p.matched, p.taken), (2, 2), "{p:?}");
    // `limit` keeps the most agreed frame.
    let first = plan_autolabel(&cfg, request("status=any,auto=both,limit=1"), &host()).unwrap();
    assert_eq!(first.preview().unwrap().frames, want[..1]);

    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["frames"], p.taken, "{}", out.result);
    let mut sorted = want.to_vec();
    sorted.sort();
    assert_eq!(
        marked(&dir, &rels),
        sorted,
        "the run took what it previewed"
    );
}

/// Every file under `root` with its time and bytes.
fn tree(root: &Path) -> BTreeMap<PathBuf, (std::time::SystemTime, Vec<u8>)> {
    let mut out = BTreeMap::new();
    let mut todo = vec![root.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let e = e.unwrap();
            let path = e.path();
            if path.is_dir() {
                todo.push(path);
            } else {
                let at = e.metadata().unwrap().modified().unwrap();
                let bytes = std::fs::read(&path).unwrap();
                out.insert(path, (at, bytes));
            }
        }
    }
    out
}

#[test]
fn dry_run_writes_nothing() {
    use clap::Parser;
    #[derive(clap::Parser)]
    struct T {
        #[command(subcommand)]
        c: crate::training::cli::TrainCommand,
    }
    let t = tmp("preview-dry");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    labels::write(
        &Frame::resolve(&dir, &rels[0]).unwrap().labels,
        &overlapping("car"),
    )
    .unwrap();
    let mut cfg = config(&t.0);
    cfg.collect.dir = Some(dir);
    let path = t.0.join("config.json");
    cfg.save(&path).unwrap();
    let before = tree(&t.0);
    for filter in ["status=reviewed,auto=overlaps", "status=any,limit=1"] {
        let args = T::parse_from([
            "train",
            "autolabel",
            "--dry-run",
            "--sam3",
            "--frames",
            filter,
        ]);
        let args = crate::training::cli::TrainArgs { command: args.c };
        assert!(crate::training::cli::run(args, Some(path.clone())).unwrap());
    }
    let after = tree(&t.0);
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>(),
        "no file came or went"
    );
    assert!(before == after, "no file changed");
}

#[test]
fn the_summary_says_what_the_tiers_did() {
    let mut rep = AutolabelReport::default();
    assert_eq!(
        rep.labelers_notes(),
        "",
        "a run of an older kind reads as before"
    );
    rep.count_labelers(&triage::LabelersReport {
        apply: triage::ApplyReport {
            merge: labels::MergeReport {
                added: 6,
                ..labels::MergeReport::default()
            },
            ..triage::ApplyReport::default()
        },
        dismissed: 3,
        audit: 1,
        likely: 2,
        ..triage::LabelersReport::default()
    });
    assert_eq!(
        (rep.added, rep.dismissed, rep.audit, rep.likely),
        (3, 3, 1, 2)
    );
    let s = rep.labelers_notes();
    assert!(s.contains("2 boxes likely real"), "{s}");
    assert!(
        s.contains("3 boxes below score 0.15 hidden, 1 more kept visible"),
        "{s}"
    );
    assert!(s.contains("Show hidden on the Review tab"), "{s}");
    let mut spots = AutolabelReport::default();
    spots.count_labelers(&triage::LabelersReport {
        apply: triage::ApplyReport {
            merge: labels::MergeReport {
                added: 6,
                ..labels::MergeReport::default()
            },
            ..triage::ApplyReport::default()
        },
        spot_dismissed: 2,
        parked_accepted: 3,
        parked_new: 1,
        ..triage::LabelersReport::default()
    });
    assert_eq!(
        (spots.added, spots.spot_dismissed, spots.parked_accepted),
        (3, 2, 3)
    );
    let s = spots.labelers_notes();
    assert!(s.contains("2 boxes hidden at spots you rejected"), "{s}");
    assert!(s.contains("3 boxes accepted at parked spots"), "{s}");
}

/// `rels` saved as reviewed with a rejected car at `bbox`.
fn rejected_on(dir: &Path, rels: &[String], bbox: [f32; 4]) {
    for rel in rels {
        let f = LabelFile {
            status: Status::Reviewed,
            boxes: vec![labels::LabelBox {
                bbox,
                state: BoxState::Rejected,
                ..labels::tests_support::auto_box("car")
            }],
            ..LabelFile::default()
        };
        labels::write(&Frame::resolve(dir, rel).unwrap().labels, &f).unwrap();
    }
}

fn car_at_spot(score: f32) -> serde_json::Value {
    serde_json::json!([{"label": "car", "bbox": [4, 4, 40, 40], "score": score, "agree": false,
                        "sources": {"gdino": score}}])
}

#[test]
fn a_run_hides_boxes_at_rejected_spots_from_a_snapshot_taken_once() {
    const SPOT: [f32; 4] = [4.0, 4.0, 40.0, 40.0];
    let t = tmp("spot-hidden");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    rejected_on(&dir, &rels[..2], SPOT);
    // While the script runs a reviewer accepts a car there. The run read the spots at its start,
    // so this mixed spot still counts until the next run.
    let accepted = LabelFile {
        status: Status::Reviewed,
        boxes: vec![labels::LabelBox {
            bbox: SPOT,
            state: BoxState::Accepted,
            ..labels::tests_support::auto_box("car")
        }],
        ..LabelFile::default()
    };
    let fake = LabelFake {
        boxes: Some(car_at_spot(0.3)),
        saved_during_run: vec![(Frame::resolve(&dir, &rels[3]).unwrap().labels, accepted)],
        ..LabelFake::default()
    };
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["spot_dismissed"], 1, "{}", out.result);
    assert_eq!(out.result["added"], 0, "hidden boxes are left out");
    assert!(
        out.summary.contains("1 boxes hidden at spots you rejected"),
        "{}",
        out.summary
    );
    let b = &labels_of(&dir, &rels[2]).boxes[0];
    assert_eq!(
        b.reason.as_deref(),
        Some(labels::bulk::SPOT_DISMISSED_REASON)
    );
    assert_eq!(b.auto.spot_rejections, Some(2));
    // The next run sees it: a mixed spot is no spot any more.
    let f = LabelFile::default();
    labels::write(&Frame::resolve(&dir, &rels[2]).unwrap().labels, &f).unwrap();
    let fake = LabelFake {
        boxes: Some(car_at_spot(0.3)),
        ..LabelFake::default()
    };
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["spot_dismissed"], 0, "{}", out.result);
    assert_eq!(labels_of(&dir, &rels[2]).boxes[0].state, BoxState::Pending);
}

#[test]
fn a_run_accepts_boxes_at_parked_spots_and_the_frame_can_be_saved_in_bulk() {
    let t = tmp("spot-parked");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let at = labels::spots::Place {
        camera: "cam",
        width: 64,
        height: 48,
        label: "car",
        bbox: [4.0, 4.0, 40.0, 40.0],
    };
    labels::spots::add_parked(&dir, &at, "2026-10-01").unwrap();
    let fake = LabelFake {
        boxes: Some(car_at_spot(0.4)),
        ..LabelFake::default()
    };
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &fake).unwrap();
    assert_eq!(out.result["parked_accepted"], 2, "{}", out.result);
    assert_eq!(out.result["added"], 0);
    assert!(
        out.summary.contains("2 boxes accepted at parked spots"),
        "{}",
        out.summary
    );
    let f = labels_of(&dir, &rels[0]);
    assert_eq!(f.status, Status::Unreviewed);
    assert_eq!(f.boxes[0].state, BoxState::Accepted);
    assert_eq!(
        f.boxes[0].reason.as_deref(),
        Some(labels::spots::PARKED_REASON)
    );
    assert!(labels::repeats::repeats_only(&f));
    let classes = cfg.collect.classes.clone();
    let filters = queue::Filters::default();
    let o = labels::bulk::bulk_accept_repeats(&dir, &filters, &classes, 10, "t", false, &|_| true);
    assert_eq!(o.done_count, 2, "{o:?}");
    let saved = labels_of(&dir, &rels[0]);
    assert_eq!(saved.status, Status::Reviewed);
    assert_eq!(
        saved.boxes[0].reason.as_deref(),
        Some(labels::spots::PARKED_REASON)
    );
}

#[test]
fn a_sam3_run_reads_no_spot() {
    let t = tmp("spot-sam3");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    rejected_on(&dir, &rels[..2], [4.0, 4.0, 40.0, 40.0]);
    let cfg = config(&t.0);
    let fake = LabelFake {
        boxes: Some(
            serde_json::json!([{"label": "car", "bbox": [4, 4, 40, 40], "score": 0.3,
                                        "agree": false, "sources": {"sam3": 0.3}}]),
        ),
        ..LabelFake::default()
    };
    let out = run_job(&sam3_job(&cfg), &fake).unwrap();
    assert_eq!(out.result["spot_dismissed"], 0, "{}", out.result);
    assert_eq!(labels_of(&dir, &rels[2]).boxes[0].state, BoxState::Pending);
}

/// The label files of `rels` (the failure seam of [`LabelFake::broken_during_run`]).
fn label_paths(dir: &Path, rels: &[String]) -> Vec<PathBuf> {
    rels.iter()
        .map(|r| Frame::resolve(dir, r).unwrap().labels)
        .collect()
}

#[test]
fn a_frame_that_cannot_be_written_keeps_the_proposals_and_says_where() {
    let t = tmp("write-fails");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let broken = Frame::resolve(&dir, &rels[1]).unwrap().labels;
    std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap();
    let fake = LabelFake {
        broken_during_run: vec![broken.clone()],
        ..LabelFake::default()
    };
    let out = run_job(&job, &fake).unwrap();
    let kept = job.work.join("proposals.jsonl");
    assert!(kept.is_file(), "the only copy of the frame's proposals");
    let rep = &out.result;
    assert_eq!(
        (&rep["frames_saved"], &rep["frames_failed"]),
        (&2.into(), &1.into()),
        "{rep}"
    );
    // The two frames written, two boxes each: the failed frame's boxes are not counted.
    assert_eq!(rep["added"], 4, "{rep}");
    assert!(
        out.summary
            .contains("1 of 3 label files could not be written"),
        "{}",
        out.summary
    );
    assert!(
        out.summary.contains(&kept.display().to_string()),
        "{}",
        out.summary
    );
    assert_eq!(std::fs::read_to_string(&kept).unwrap().lines().count(), 3);
    // Queued: the saved frames only.
    assert_eq!(review_queue(&dir).len(), 2);

    // Once the folder is writable again, a rerun labels only the frame that was lost.
    std::fs::remove_file(&broken).unwrap();
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert_eq!(out.result["frames"], 1, "{}", out.result);
    assert_eq!(out.result["frames_failed"], 0, "{}", out.result);
    assert!(!job.work.exists(), "a clean run removes its work folder");
    assert!(
        !out.summary.contains("could not be written"),
        "{}",
        out.summary
    );
}

/// The file reads and only the write fails, as on a full disk: the triage ran, and what it would
/// have added must not be reported as added.
#[cfg(unix)]
#[test]
fn a_box_that_was_not_written_is_not_counted_as_added() {
    use std::os::unix::fs::PermissionsExt;
    let t = tmp("write-fails-added");
    let rels = frames_every(&t.0, 2, false, 86_400);
    let dir = t.0.join("dataset");
    let day = Frame::resolve(&dir, &rels[0])
        .unwrap()
        .labels
        .parent()
        .unwrap()
        .to_path_buf();
    let set = |mode| std::fs::set_permissions(&day, std::fs::Permissions::from_mode(mode));
    set(0o555).unwrap();
    if std::fs::File::create(day.join("probe")).is_ok() {
        // Root ignores the mode: nothing to test here.
        let _ = set(0o755);
        return;
    }
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let out = run_job(&job, &LabelFake::default());
    set(0o755).unwrap();
    let rep = out.unwrap().result;
    assert_eq!(
        (&rep["frames_saved"], &rep["frames_failed"]),
        (&1.into(), &1.into()),
        "{rep}"
    );
    assert_eq!(rep["added"], 2, "the saved frame's two boxes: {rep}");
}

#[test]
fn a_run_that_saves_no_frame_fails_and_keeps_the_proposals() {
    let t = tmp("write-fails-all");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        broken_during_run: label_paths(&dir, &rels),
        ..LabelFake::default()
    };
    let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(
        text.contains("no label file could be written (2 tried"),
        "{text}"
    );
    let kept = job.work.join("proposals.jsonl");
    assert!(text.contains(&kept.display().to_string()), "{text}");
    assert_eq!(std::fs::read_to_string(&kept).unwrap().lines().count(), 2);
}

#[test]
fn a_failed_run_with_a_failed_write_keeps_the_proposals_too() {
    for (broken, says) in [
        (1, "1 of 2 label files could not be written"),
        (2, "no label file could be written (2 tried"),
    ] {
        let t = tmp("write-fails-crash");
        let rels = frames(&t.0, 4, false);
        let dir = t.0.join("dataset");
        let cfg = config(&t.0);
        let job =
            plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
        // The queue's order is newest first: the last two frames finish, then the script dies,
        // and `broken` of those two cannot be saved.
        let fake = LabelFake {
            fail_after: Some(2),
            broken_during_run: label_paths(&dir, &rels[4 - broken..]),
            ..LabelFake::default()
        };
        let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
        assert!(text.contains("the GPU fell off the bus"), "{text}");
        assert!(text.contains(says), "{text}");
        let kept = job.work.join("proposals.jsonl");
        assert!(text.contains(&kept.display().to_string()), "{text}");
        assert!(kept.is_file(), "the only copy of those proposals");
    }
}

#[test]
fn a_stopped_run_says_which_frames_were_not_saved() {
    let t = tmp("write-fails-stop");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        stop_after: Some(3),
        // Newest first: the last frame is one of the two that finish.
        broken_during_run: label_paths(&dir, &rels[3..]),
        ..LabelFake::default()
    };
    let cancel = AtomicBool::new(false);
    let ctx = TaskContext {
        runner: &fake,
        fetcher: &fake,
    };
    let out = job.run(ctx, &mut |_| {}, &cancel).unwrap();
    assert!(
        out.summary.contains("those 1 were saved"),
        "the frame not written is not called saved: {}",
        out.summary
    );
    assert!(
        out.summary
            .contains("1 of 2 label files could not be written"),
        "{}",
        out.summary
    );
    assert!(job.work.join("proposals.jsonl").is_file());
}

#[test]
fn a_model_run_counts_what_it_saved() {
    let t = tmp("write-fails-model");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let dets: BTreeMap<String, Vec<Det>> = rels
        .iter()
        .map(|r| (r.clone(), vec![det("car", 0.9, [1.0, 1.0, 30.0, 20.0])]))
        .collect();
    let run = |broken: &[String]| {
        let mut req = AutolabelRequest::new(FrameFilter::default());
        req.with_model = Some("IPcam-general".into());
        let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
        job.detector = Some(Arc::new(StallingDetector {
            dets: dets.clone(),
            before_returning: label_paths(&dir, broken),
        }));
        run_job(&job, &LabelFake::default())
    };
    // One frame fails: the run is done, and says so.
    let out = run(&rels[..1]).unwrap();
    let rep = &out.result;
    assert_eq!(
        (&rep["frames_saved"], &rep["frames_failed"]),
        (&2.into(), &1.into()),
        "{rep}"
    );
    assert_eq!(rep["added"], 2, "{rep}");
    assert!(
        out.summary
            .contains("1 of 3 label files could not be written"),
        "{}",
        out.summary
    );
    // The two saved frames are skipped by their marker, and the last one still cannot be saved.
    // No frame saved: a failure.
    std::fs::remove_file(Frame::resolve(&dir, &rels[0]).unwrap().labels).unwrap();
    let text = format!("{:#}", run(&rels[..1]).unwrap_err());
    assert!(
        text.contains("no label file could be written (1 tried"),
        "{text}"
    );
}

#[test]
fn a_missing_only_run_counts_what_it_saved() {
    let t = tmp("write-fails-missing");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    for r in &rels {
        labels::write(
            &Frame::resolve(&dir, r).unwrap().labels,
            &reviewed_car(vec![]),
        )
        .unwrap();
    }
    let cfg = config(&t.0);
    let far = det("person", 0.9, [40.0, 20.0, 60.0, 46.0]);
    let dets: BTreeMap<String, Vec<Det>> = rels
        .iter()
        .map(|r| (r.clone(), vec![far.clone()]))
        .collect();
    let mut req =
        AutolabelRequest::new(FrameFilter::parse("status=reviewed", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    req.missing_only = true;
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    job.detector = Some(Arc::new(StallingDetector {
        dets,
        before_returning: label_paths(&dir, &rels[..1]),
    }));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(
        (
            &rep["frames_saved"],
            &rep["frames_failed"],
            &rep["candidates"]
        ),
        (&1.into(), &1.into(), &1.into()),
        "{rep}"
    );
    assert!(
        out.summary
            .contains("1 of 2 label files could not be written"),
        "{}",
        out.summary
    );
}

/// [`FakeDetector`] for frames that were selected fine and fail to save: their label files break
/// once the model ran.
struct StallingDetector {
    dets: BTreeMap<String, Vec<Det>>,
    before_returning: Vec<PathBuf>,
}

impl Detector for StallingDetector {
    fn detect(
        &self,
        _: &Config,
        _: &ModelConfig,
        device: Option<&str>,
        images: &[Image],
        _: f32,
        _: &AtomicBool,
    ) -> Result<super::super::relabel::Detections> {
        for p in &self.before_returning {
            unwritable(p);
        }
        Ok(super::super::relabel::Detections {
            frames: images
                .iter()
                .map(|i| {
                    (
                        i.frame.clone(),
                        self.dets.get(&i.frame).cloned().unwrap_or_default(),
                    )
                })
                .collect(),
            device: device.unwrap_or("openvino:cpu").to_string(),
            cancelled: false,
            load_s: None,
        })
    }
}

/// A `status=any` re-label over confirmed-empty and skipped frames: the marker and nothing else,
/// so the frame stays in the exports with its hard negatives.
#[test]
fn a_model_run_leaves_closed_frames_closed() {
    let t = tmp("relabel-closed");
    let rels = frames(&t.0, 2, false);
    let dir = t.0.join("dataset");
    let closed = [
        LabelFile {
            status: Status::Reviewed,
            empty_confirmed: true,
            boxes: vec![decided("car", [5.0, 5.0, 30.0, 20.0], BoxState::Rejected)],
            ..LabelFile::default()
        },
        LabelFile {
            status: Status::Skipped,
            ..LabelFile::default()
        },
    ];
    for (r, f) in rels.iter().zip(&closed) {
        labels::write(&Frame::resolve(&dir, r).unwrap().labels, f).unwrap();
    }
    let queue_file = dir.join(crate::collect::layout::REVIEW_QUEUE_FILE);
    std::fs::remove_file(&queue_file).unwrap();
    let cfg = config(&t.0);
    let mut req = AutolabelRequest::new(FrameFilter::parse("status=any", "unreviewed").unwrap());
    req.with_model = Some("IPcam-general".into());
    let mut job = plan_autolabel(&cfg, req, &no_gpu()).unwrap();
    let dets: BTreeMap<String, Vec<Det>> = rels
        .iter()
        .map(|r| {
            (
                r.clone(),
                vec![det("person", 0.9, [40.0, 20.0, 60.0, 46.0])],
            )
        })
        .collect();
    job.detector = Some(Arc::new(FakeDetector::new(dets)));
    let out = run_job(&job, &LabelFake::default()).unwrap();
    let rep = &out.result;
    assert_eq!(
        (&rep["added"], &rep["disagreements"]),
        (&0.into(), &0.into()),
        "{rep}"
    );
    assert_eq!(rep["filtered_closed"], 2, "{rep}");
    for (r, before) in rels.iter().zip(&closed) {
        let mut f = labels_of(&dir, r);
        assert!(f.auto_run.is_some(), "{r}: the marker, so a rerun skips it");
        f.auto_run = None;
        assert_eq!(&f, before);
    }
    assert!(review_queue(&dir).is_empty(), "nothing to review");
    assert!(
        out.summary
            .contains("2 detections left out on skipped or confirmed-empty frames"),
        "{}",
        out.summary
    );
}

/// A run whose process died leaves `work` with its marker: the storage sweep writes the finished
/// proposals through the run's own write stage (markers included) and only then removes the
/// folder; while a label file cannot be written, the folder and its marker stay.
#[test]
fn a_crashed_runs_proposals_are_written_by_the_sweep_before_its_folder_goes() {
    use crate::storage::busy::marker_of;
    use crate::storage::sweep;
    let t = tmp("crash-sweep");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    // Every write fails, so the run keeps its proposals: the state a crash before the write stage
    // leaves, apart from the marker.
    let paths = label_paths(&dir, &rels);
    let fake = LabelFake {
        broken_during_run: paths.clone(),
        ..LabelFake::default()
    };
    run_job(&job, &fake).unwrap_err();
    assert!(job.work.join(PROPOSALS_FILE).is_file());
    assert!(job.work.join(JOB_FILE).is_file());
    assert!(
        !marker_of(&job.work).exists(),
        "an orderly end: kept on purpose, not crashed"
    );
    let s = crate::storage::Settings::for_config(&cfg);
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(job.work.is_dir(), "a kept folder is never swept");

    // The process died instead: the marker stays behind, unlocked.
    std::fs::write(marker_of(&job.work), b"1\n").unwrap();
    for p in &paths[1..] {
        std::fs::remove_file(p).unwrap();
    }
    std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(job.work.is_dir(), "one frame could not be written: kept");
    assert!(
        marker_of(&job.work).exists(),
        "so the next sweep tries again"
    );
    assert_eq!(rep.kept.len(), 1, "{rep:?}");
    assert!(rep.kept[0].contains("1 of 3"), "{}", rep.kept[0]);
    assert!(rep.removed.is_empty());
    let first = labels_of(&dir, &rels[1]);

    std::fs::remove_file(&paths[0]).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(rep.kept.is_empty(), "{rep:?}");
    assert_eq!(rep.removed.len(), 1);
    assert!(!job.work.exists());
    assert!(!marker_of(&job.work).exists());
    for r in &rels {
        let f = labels_of(&dir, r);
        assert!(f.auto_run.is_some(), "{r}: the run's marker");
        assert_eq!(f.boxes.len(), first.boxes.len(), "{r}");
    }
    // Written by the first sweep; the second left it alone.
    assert_eq!(labels_of(&dir, &rels[1]).boxes, first.boxes);
    assert_eq!(review_queue(&dir).len(), 3);
}

/// The crash state of [`a_crashed_runs_proposals_are_written_by_the_sweep_before_its_folder_goes`]:
/// a run whose label writes all failed keeps its proposals, then its process "died" (the marker
/// left behind, unlocked); the label files are writable again and the review queue is empty. The
/// job, the frames and their dataset folder.
fn crashed_run(root: &Path) -> (AutolabelJob, Vec<String>, PathBuf) {
    crashed_run_of(root, 3)
}

/// [`crashed_run`] over `n` frames.
fn crashed_run_of(root: &Path, n: usize) -> (AutolabelJob, Vec<String>, PathBuf) {
    use crate::storage::busy::marker_of;
    let rels = frames(root, n, false);
    let dir = root.join("dataset");
    let cfg = config(root);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let paths = label_paths(&dir, &rels);
    let fake = LabelFake {
        broken_during_run: paths.clone(),
        ..LabelFake::default()
    };
    run_job(&job, &fake).unwrap_err();
    assert!(job.work.join(PROPOSALS_FILE).is_file());
    std::fs::write(marker_of(&job.work), b"1\n").unwrap();
    for p in &paths {
        std::fs::remove_file(p).unwrap();
    }
    let _ = std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE));
    (job, rels, dir)
}

/// Review round 1 of P1: a run, and its preview, on a missing folder say so, never that no frame
/// matches; a run queued before the folder went says it when it starts.
#[test]
fn a_run_and_its_preview_refuse_a_missing_folder_under_review() {
    let t = tmp("no-folder");
    let _ = frames(&t.0, 2, true);
    let dir = t.0.join("dataset");
    let mut cfg = config(&t.0);
    cfg.collect.dir = Some(dir.clone());
    cfg.collect.review_dir = Some(dir.clone());
    let req = || AutolabelRequest::new(FrameFilter::default());
    let queued = plan_autolabel(&cfg, req(), &host()).unwrap();
    let mut chained = plan_autolabel(&cfg, req(), &host()).unwrap();
    let import = import_job(&cfg, &t.0, 2);
    super::super::follow_import(&mut chained, &import);
    let away = t.0.join("away");
    std::fs::rename(&dir, &away).unwrap();
    let missing = |e: anyhow::Error| {
        let e = format!("{e:#}");
        assert!(e.contains("is not available"), "{e}");
        assert!(e.contains(&dir.display().to_string()), "{e}");
    };
    missing(crate::training::autolabel::preview_autolabel(&cfg, req()).unwrap_err());
    // Before the GPU is asked for: the folder is what is wrong here.
    missing(plan_autolabel(&cfg, req(), &no_gpu()).unwrap_err());
    // The run an import chains is planned without it: the import may still make its folder.
    let path = Path::new("config.json");
    let planned =
        crate::training::autolabel::plan_after_import(&cfg, path, req(), &host(), &import);
    assert_eq!(planned.unwrap().dataset_dir, dir);
    let fake = LabelFake::default();
    missing(run_job(&queued, &fake).unwrap_err());
    missing(run_job(&chained, &fake).unwrap_err());
    assert!(!dir.exists());
}

/// A sweep that runs while the folder under review is not available (a drive or share not mounted
/// yet at startup) keeps the crashed run's folder and marker, saying why: every frame would
/// otherwise read as gone and the finished proposals be deleted with the folder. Once the folder is
/// back, the next sweep writes them. Whatever the config calls the folder now: it was there when the
/// run labelled it, so it is never one still to be made.
#[test]
fn a_crashed_run_waits_for_its_folder_under_review() {
    for (review_dir, dir) in [(true, false), (false, true), (false, false)] {
        a_crashed_run_waits_for_its_folder(review_dir, dir);
    }
}

fn a_crashed_run_waits_for_its_folder(as_review_dir: bool, as_dir: bool) {
    use crate::storage::busy::marker_of;
    use crate::storage::sweep;
    let t = tmp("crash-unmounted");
    let (job, rels, dir) = crashed_run(&t.0);
    let mut cfg = config(&t.0);
    cfg.collect.review_dir = as_review_dir.then(|| dir.clone());
    cfg.collect.dir = as_dir.then(|| dir.clone());
    let s = crate::storage::Settings::for_config(&cfg);
    let away = t.0.join("unplugged");
    std::fs::rename(&dir, &away).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(
        job.work.join(PROPOSALS_FILE).is_file(),
        "the proposals stay"
    );
    assert!(
        marker_of(&job.work).is_file(),
        "so the next sweep tries again"
    );
    assert!(rep.removed.is_empty(), "{rep:?}");
    assert_eq!(rep.kept.len(), 1, "{rep:?}");
    assert!(
        rep.kept[0].contains("The folder under review is not available"),
        "{}",
        rep.kept[0]
    );
    // Back again: written, queued, removed.
    std::fs::rename(&away, &dir).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(rep.kept.is_empty(), "{rep:?}");
    assert!(!job.work.exists());
    assert!(!marker_of(&job.work).exists());
    for r in &rels {
        assert!(labels_of(&dir, r).auto_run.is_some(), "{r}");
    }
    assert_eq!(review_queue(&dir).len(), 3);
}

/// A recovery that wrote every frame marks the proposals written: a second one (the folder's
/// removal failed, so the next sweep finds it again) writes and queues nothing, and the sweep then
/// only removes the folder.
#[test]
fn a_recovered_run_is_never_written_twice() {
    use crate::storage::busy::marker_of;
    use crate::storage::sweep;
    let t = tmp("crash-twice");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    let first = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!(
        (first.frames_saved, first.frames_failed),
        (3, 0),
        "{first:?}"
    );
    assert_eq!(first.queued, 3);
    assert!(!job.work.join(PROPOSALS_FILE).exists());
    assert!(job.work.join(APPLIED_FILE).is_file());
    let labels: Vec<LabelFile> = rels.iter().map(|r| labels_of(&dir, r)).collect();
    let queue = std::fs::read(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap();

    let again = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!(
        again,
        Recovered::default(),
        "nothing written the second time"
    );
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&crate::storage::Settings::for_config(&cfg), &mut rep);
    assert!(rep.kept.is_empty(), "{rep:?}");
    assert_eq!(rep.removed.len(), 1, "{rep:?}");
    assert!(!job.work.exists());
    assert!(!marker_of(&job.work).exists());
    let after: Vec<LabelFile> = rels.iter().map(|r| labels_of(&dir, r)).collect();
    assert_eq!(after, labels, "the label files are untouched");
    assert_eq!(
        std::fs::read(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap(),
        queue,
        "no review-queue line twice"
    );
}

/// A run's end removes its proposals before its folder: a folder that cannot be removed then keeps
/// its marker, unlocked, and the next sweep removes it without writing anything again. Proposals
/// that cannot be removed end the old way (marker deleted, the folder kept), never written twice.
#[cfg(unix)]
#[test]
fn a_work_folder_that_cannot_be_removed_is_left_to_the_sweep_without_its_proposals() {
    use crate::storage::Busy;
    use crate::storage::busy::{self, State, marker_of};
    use std::os::unix::fs::PermissionsExt;
    let t = tmp("remove-stuck");
    let cfg = config(&t.0);
    let work = crate::training::training_dir(&cfg).join("autolabel/20261123-1");
    let stuck = work.join("enhanced");
    let set = |p: &Path, mode: u32| {
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(mode)).unwrap();
    };
    std::fs::create_dir_all(&stuck).unwrap();
    std::fs::write(stuck.join("a.jpg"), b"x").unwrap();
    std::fs::write(work.join(PROPOSALS_FILE), b"{}\n").unwrap();
    set(&stuck, 0o555);
    if std::fs::write(stuck.join("probe"), b"x").is_ok() {
        set(&stuck, 0o755);
        eprintln!("skipped: permissions are not enforced for this user");
        return;
    }
    remove_work(Busy::hold(&work), &work);
    assert!(work.is_dir(), "the removal failed");
    assert!(
        !work.join(PROPOSALS_FILE).exists(),
        "the proposals went first"
    );
    let State::Crashed(claim) = busy::probe(&work) else {
        panic!("left to the sweep as a crashed job's folder")
    };
    drop(claim);
    set(&stuck, 0o755);
    let mut rep = crate::storage::sweep::Report::default();
    crate::storage::sweep::sweep_work(&crate::storage::Settings::for_config(&cfg), &mut rep);
    assert!(!work.exists(), "{rep:?}");
    assert!(!marker_of(&work).exists());

    // Proposals that cannot be removed: the marker goes, the folder (and its proposals) stay.
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(work.join(PROPOSALS_FILE), b"{}\n").unwrap();
    set(&work, 0o555);
    remove_work(Busy::hold(&work), &work);
    set(&work, 0o755);
    assert!(work.join(PROPOSALS_FILE).is_file());
    assert!(matches!(busy::probe(&work), State::Ended));
}

/// `labeler_ms`: nearest-rank median and p90 per labeler, lossy per line (a torn line, a line
/// without `ms` and non-numbers are left out); a report without them serializes no key (task
/// results are stored as JSON values, so older records without it load as before).
#[test]
fn labeler_times_are_median_and_p90_per_labeler() {
    let mut text = String::new();
    for i in 1..=10 {
        let mut ms = serde_json::json!({"gdino": i * 100, "rfdetr": 50});
        if i % 5 == 0 {
            ms["vlm"] = serde_json::json!(i);
        }
        text.push_str(
            &serde_json::json!({"frame": format!("f{i}"), "boxes": [], "ms": ms}).to_string(),
        );
        text.push('\n');
    }
    text.push_str("{\"frame\": \"f11\", \"boxes\": []}\n");
    text.push_str("{\"frame\": \"f12\", \"ms\": {\"gdino\": \"slow\", \"siglip\": -1}}\n");
    text.push_str("{\"frame\": \"torn\", \"ms\": {\"gdino\": 99");
    let t = super::labeler_ms(&text);
    let get = |k: &str| t.get(k).copied().unwrap();
    assert_eq!(
        get("gdino"),
        super::LabelerMs {
            median: 500.0,
            p90: 900.0,
            frames: 10
        }
    );
    assert_eq!(
        get("rfdetr"),
        super::LabelerMs {
            median: 50.0,
            p90: 50.0,
            frames: 10
        }
    );
    assert_eq!(
        get("vlm"),
        super::LabelerMs {
            median: 5.0,
            p90: 10.0,
            frames: 2
        }
    );
    assert_eq!(t.len(), 3, "{t:?}");
    assert!(super::labeler_ms("").is_empty());
    let none = serde_json::to_value(AutolabelReport::default()).unwrap();
    assert!(none.get("labeler_ms").is_none(), "{none}");
    // The stored form reads back.
    let back: LabelerMs =
        serde_json::from_value(serde_json::to_value(get("vlm")).unwrap()).unwrap();
    assert_eq!(back, get("vlm"));
}

/// The frame `rel` of `dir` deleted by hand, all its files, just before a run queues its frames; the
/// queue starts empty then.
fn deleted_before_queueing(dir: &Path, rel: &str) {
    let frame = Frame::resolve(dir, rel).unwrap();
    let queue = dir.join(crate::collect::layout::REVIEW_QUEUE_FILE);
    crate::collect::layout::before_queueing(move || {
        let _ = std::fs::remove_file(&queue);
        for p in [&frame.jpg, &frame.sidecar, &frame.labels] {
            std::fs::remove_file(p).unwrap();
        }
    });
}

/// N84: a frame deleted between its write and the queueing fails no run: the others are queued, and
/// the result names it.
#[test]
fn a_frame_deleted_before_it_is_queued_does_not_fail_the_run() {
    let t = tmp("gone-before-queue");
    let rels = frames(&t.0, 3, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    deleted_before_queueing(&dir, &rels[1]);
    let out = run_job(&job, &LabelFake::default()).unwrap();
    assert!(
        out.summary.contains("1 frame(s) are gone") && out.summary.contains(&rels[1]),
        "{}",
        out.summary
    );
    assert_eq!(out.result["frames_saved"], 3, "{}", out.result);
    let sample = out.result["sample"].as_array().unwrap();
    assert_eq!(
        sample.len(),
        2,
        "nothing to open for a gone frame: {sample:?}"
    );
    assert_eq!(review_queue(&dir).len(), 2);
    assert!(!job.work.exists());
}

/// N84: the same for a run that fails after some frames: its message names the frame.
#[test]
fn a_failed_run_names_a_frame_deleted_before_it_is_queued() {
    let t = tmp("gone-failed-run");
    let rels = frames(&t.0, 4, false);
    let dir = t.0.join("dataset");
    let cfg = config(&t.0);
    let job = plan_autolabel(&cfg, AutolabelRequest::new(FrameFilter::default()), &host()).unwrap();
    let fake = LabelFake {
        fail_after: Some(2),
        ..LabelFake::default()
    };
    // Newest first: the last frame is one of the two that finish.
    deleted_before_queueing(&dir, &rels[3]);
    let text = format!("{:#}", run_job(&job, &fake).unwrap_err());
    assert!(text.contains("(1 queued for review)"), "{text}");
    assert!(text.contains(&rels[3]), "{text}");
    assert!(!text.contains("queueing them for review failed"), "{text}");
    assert_eq!(review_queue(&dir).len(), 1);
}

/// N84: a crash recovery whose frame is deleted between its write and the queueing ends well: the
/// proposals are marked written, so no later sweep writes them again.
#[test]
fn a_recovery_with_a_frame_gone_before_the_queue_is_never_written_twice() {
    let t = tmp("crash-gone");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    deleted_before_queueing(&dir, &rels[0]);
    let first = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!(
        (first.frames_saved, first.frames_failed),
        (3, 0),
        "{first:?}"
    );
    assert_eq!((first.queued, first.gone), (2, 1), "{first:?}");
    assert!(!job.work.join(PROPOSALS_FILE).exists());
    assert!(job.work.join(APPLIED_FILE).is_file());
    let of = |r: &String| std::fs::read(&Frame::resolve(&dir, r).unwrap().labels).unwrap();
    let before = [of(&rels[1]), of(&rels[2])];
    assert_eq!(
        recover_crashed(&job.work, &cfg).unwrap(),
        Recovered::default()
    );
    assert_eq!([of(&rels[1]), of(&rels[2])], before);
    assert_eq!(review_queue(&dir).len(), 2);
}

/// A frame is gone only when its image or sidecar certainly is. Something else in the image's place is
/// a frame that failed: the proposals and the work folder stay, and the next sweep writes it.
#[test]
fn a_recovery_calls_a_frame_gone_only_when_it_certainly_is() {
    use crate::storage::busy::marker_of;
    use crate::storage::sweep;
    let t = tmp("crash-no-file");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    let jpg = dir.join(&rels[0]);
    let image = std::fs::read(&jpg).unwrap();
    std::fs::remove_file(&jpg).unwrap();
    std::fs::create_dir(&jpg).unwrap();
    let s = crate::storage::Settings::for_config(&cfg);
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(job.work.join(PROPOSALS_FILE).is_file(), "{rep:?}");
    assert!(marker_of(&job.work).is_file(), "the next sweep tries again");
    assert_eq!(rep.kept.len(), 1, "{rep:?}");
    assert!(
        rep.kept[0].contains(&rels[0]) && rep.kept[0].contains("no regular file"),
        "{}",
        rep.kept[0]
    );
    // It keeps the others neither from being written nor from the queue.
    let mut queued = review_queue(&dir);
    queued.sort();
    assert_eq!(queued, rels[1..]);
    // The image is back.
    std::fs::remove_dir(&jpg).unwrap();
    std::fs::write(&jpg, image).unwrap();
    let again = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!((again.frames_failed, again.gone), (0, 0), "{again:?}");
    assert!(labels_of(&dir, &rels[0]).auto_run.is_some());
    assert_eq!(review_queue(&dir).len(), 3);
    assert!(job.work.join(APPLIED_FILE).is_file());
    // One that is gone is no failure.
    let t = tmp("crash-one-gone");
    let (job, rels, dir) = crashed_run(&t.0);
    std::fs::remove_file(dir.join(&rels[0])).unwrap();
    let r = recover_crashed(&job.work, &config(&t.0)).unwrap();
    assert_eq!((r.frames_failed, r.gone, r.queued), (0, 1, 2), "{r:?}");
}

/// The folder under review is there and empty, as the mount point of a drive that is not mounted: every
/// frame would read as gone, and the finished proposals go with the work folder.
#[test]
fn a_crashed_run_waits_while_its_folder_under_review_is_empty() {
    use crate::storage::busy::marker_of;
    use crate::storage::sweep;
    let t = tmp("crash-mount-point");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    let s = crate::storage::Settings::for_config(&cfg);
    let away = t.0.join("on-the-drive");
    std::fs::rename(&dir, &away).unwrap();
    std::fs::create_dir(&dir).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(job.work.join(PROPOSALS_FILE).is_file(), "{rep:?}");
    assert!(marker_of(&job.work).is_file());
    assert_eq!(rep.kept.len(), 1, "{rep:?}");
    assert!(rep.kept[0].contains("no scene folder"), "{}", rep.kept[0]);
    std::fs::remove_dir(&dir).unwrap();
    std::fs::rename(&away, &dir).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(rep.kept.is_empty(), "{rep:?}");
    assert_eq!(review_queue(&dir).len(), rels.len());
}

/// The run wrote some of the label files and died before it queued them: writing them again changes
/// nothing for a reviewer, and they are queued all the same.
#[test]
fn a_recovery_queues_the_frames_the_crashed_run_had_written() {
    let t = tmp("crash-half-written");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    let proposals = job.work.join(PROPOSALS_FILE);
    let all = std::fs::read_to_string(&proposals).unwrap();
    let first: String = all.split_inclusive('\n').take(1).collect();
    std::fs::write(&proposals, first).unwrap();
    assert_eq!(recover_crashed(&job.work, &cfg).unwrap().frames_saved, 1);
    std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE)).unwrap();
    std::fs::remove_file(job.work.join(APPLIED_FILE)).unwrap();
    std::fs::write(&proposals, all).unwrap();

    let r = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!((r.frames_failed, r.queued), (0, 3), "{r:?}");
    let mut queued = review_queue(&dir);
    queued.sort();
    assert_eq!(queued, rels);
}

/// The label files were written and the queue could not be: the next recovery queues them. Not the
/// frame a person reviewed meanwhile, nor the one whose boxes are all decided.
#[test]
fn a_recovery_whose_queueing_failed_is_queued_by_the_next() {
    for reviewed_meanwhile in [false, true] {
        let t = tmp("crash-queue-failed");
        let (job, rels, dir) = crashed_run(&t.0);
        let cfg = config(&t.0);
        let queue = dir.join(crate::collect::layout::REVIEW_QUEUE_FILE);
        let blocked = queue.clone();
        crate::collect::layout::before_queueing(move || std::fs::create_dir(blocked).unwrap());
        let e = format!("{:#}", recover_crashed(&job.work, &cfg).unwrap_err());
        assert!(e.contains("queueing the labelled frames"), "{e}");
        assert!(job.work.join(PROPOSALS_FILE).is_file(), "tried again");
        std::fs::remove_dir(&queue).unwrap();
        let mut want = rels.clone();
        if reviewed_meanwhile {
            for (rel, status) in [(&rels[0], Status::Reviewed), (&rels[1], Status::Unreviewed)] {
                labels::update(&Frame::resolve(&dir, rel).unwrap().labels, |cur| {
                    let mut l = cur.unwrap();
                    assert!(l.boxes.iter().any(|b| b.state == BoxState::Pending));
                    l.status = status;
                    for b in &mut l.boxes {
                        b.state = BoxState::Accepted;
                    }
                    Ok(Some(l))
                })
                .unwrap();
            }
            want.drain(..2);
        }
        let boxes = || -> Vec<_> { rels.iter().map(|r| labels_of(&dir, r).boxes).collect() };
        let before = boxes();
        let r = recover_crashed(&job.work, &cfg).unwrap();
        assert_eq!((r.frames_failed, r.queued), (0, want.len()), "{r:?}");
        assert_eq!(boxes(), before, "the second pass adds and decides nothing");
        let mut queued = review_queue(&dir);
        queued.sort();
        assert_eq!(queued, want);
        assert!(job.work.join(APPLIED_FILE).is_file());
    }
}

/// With the review queue unreadable, nobody knows whether a frame matches: the run says that.
#[test]
fn a_run_over_a_queue_that_cannot_be_read_says_so() {
    let t = tmp("queue-unread");
    frames(&t.0, 2, false);
    let cfg = config(&t.0);
    let filter = FrameFilter::parse("source=queue", "unreviewed").unwrap();
    let job = plan_autolabel(&cfg, AutolabelRequest::new(filter), &host()).unwrap();
    let queue =
        t.0.join("dataset")
            .join(crate::collect::layout::REVIEW_QUEUE_FILE);
    std::fs::remove_file(&queue).unwrap();
    // Nothing queued is no failure.
    let e = format!("{:#}", run_job(&job, &LabelFake::default()).unwrap_err());
    assert!(e.contains("no frame matches"), "{e}");
    std::fs::create_dir(&queue).unwrap();
    let e = format!("{:#}", run_job(&job, &LabelFake::default()).unwrap_err());
    assert!(e.contains("the review queue could not be read"), "{e}");
    assert!(e.contains(&queue.display().to_string()), "{e}");
    assert!(!e.contains("no frame matches"), "{e}");
}

/// One frame that never works keeps the folder, but not the finished frames busy: later sweeps write
/// that frame alone, and leave what a person or a newer run saved on the others since.
#[test]
fn a_later_recovery_writes_only_the_frames_that_failed() {
    use crate::storage::sweep;
    let t = tmp("crash-one-bad");
    let (job, rels, dir) = crashed_run(&t.0);
    let cfg = config(&t.0);
    let sidecar = dir.join(&rels[0]).with_extension("json");
    let good = std::fs::read(&sidecar).unwrap();
    std::fs::write(&sidecar, b"{torn").unwrap();
    let first = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!((first.frames_failed, first.queued), (1, 2), "{first:?}");
    // A newer run labelled one of the others.
    let labels_at = |rel: &String| Frame::resolve(&dir, rel).unwrap().labels;
    labels::update(&labels_at(&rels[1]), |cur| {
        let mut l = cur.unwrap();
        l.auto_run.as_mut().unwrap().labeler = "a newer run".into();
        Ok(Some(l))
    })
    .unwrap();
    let bytes = || [1, 2].map(|i| std::fs::read(labels_at(&rels[i])).unwrap());
    let before = bytes();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&crate::storage::Settings::for_config(&cfg), &mut rep);
    assert_eq!(bytes(), before, "only the bad frame is tried again");
    assert_eq!(rep.kept.len(), 1, "{rep:?}");
    for part in ["1 of 1", rels[0].as_str(), "delete the folder by hand"] {
        assert!(rep.kept[0].contains(part), "{part}: {}", rep.kept[0]);
    }
    // Put right: written, queued, done.
    std::fs::write(&sidecar, good).unwrap();
    let last = recover_crashed(&job.work, &cfg).unwrap();
    assert_eq!(
        (last.frames_saved, last.frames_failed, last.queued),
        (1, 0, 1),
        "{last:?}"
    );
    assert_eq!(bytes(), before);
    assert_eq!(review_queue(&dir).len(), 3);
    assert!(job.work.join(APPLIED_FILE).is_file());
}

/// A box a rule accepted or dismissed is still for a person to see, and so is a model box whose class
/// was only respelled for the class list. A box the model alone found, where the labelers found nothing,
/// is not this run's to queue. A run that ends well on the same frames queues the same ones.
#[test]
fn a_recovery_queues_what_a_run_would_have_queued() {
    // The spot, the label file and the sidecar each frame starts with; nothing queued.
    let prepare = |dir: &Path, rels: &[String]| {
        let at = labels::spots::Place {
            camera: "cam",
            width: 64,
            height: 48,
            label: "car",
            bbox: [4.0, 4.0, 40.0, 40.0],
        };
        labels::spots::add_parked(dir, &at, "2026-10-01").unwrap();
        let model_box = labels::LabelBox {
            source: Source::Model,
            auto: Default::default(),
            ..labels::tests_support::auto_box("car")
        };
        assert_eq!(model_box.state, BoxState::Pending);
        let prefilled = LabelFile {
            boxes: vec![model_box],
            ..LabelFile::default()
        };
        labels::write(&Frame::resolve(dir, &rels[2]).unwrap().labels, &prefilled).unwrap();
        let frame = Frame::resolve(dir, &rels[3]).unwrap();
        let mut rec = frame.record().unwrap();
        rec.predictions = vec![crate::collect::record::Det {
            label: "motorbike".into(),
            score: 0.8,
            bbox: [10.0, 10.0, 40.0, 40.0],
        }];
        std::fs::write(&frame.sidecar, serde_json::to_vec(&rec).unwrap()).unwrap();
        let _ = std::fs::remove_file(dir.join(crate::collect::layout::REVIEW_QUEUE_FILE));
    };
    let queued = |dir: &Path| {
        let mut queued = review_queue(dir);
        queued.sort();
        queued
    };
    let t = tmp("crash-rules");
    let (job, rels, dir) = crashed_run_of(&t.0, 4);
    prepare(&dir, &rels);
    // Not one of the boxes kept back from dismissal to check the filter.
    let x = (2..20)
        .find(|x| !triage::audit_sample(&rels[1], "dog", &[*x as f32, 20.0, 60.0, 46.0]))
        .unwrap();
    let boxes_of: BTreeMap<String, serde_json::Value> = [
        car_at_spot(0.4),
        serde_json::json!([{"label": "dog", "bbox": [x, 20, 60, 46], "score": 0.1, "agree": false,
                            "sources": {"gdino": 0.1}}]),
        serde_json::json!([]),
        serde_json::json!([{"label": "motorcycle", "bbox": [10, 10, 40, 40], "score": 0.6,
                            "agree": false, "sources": {"gdino": 0.6}}]),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, boxes)| (rels[i].clone(), boxes))
    .collect();
    let text: String = boxes_of
        .iter()
        .map(|(rel, boxes)| format!("{}\n", serde_json::json!({"frame": rel, "boxes": boxes})))
        .collect();
    std::fs::write(job.work.join(PROPOSALS_FILE), text).unwrap();

    let r = recover_crashed(&job.work, &config(&t.0)).unwrap();
    assert_eq!((r.frames_saved, r.frames_failed), (4, 0), "{r:?}");
    let only = |rel: &String| {
        let boxes = labels_of(&dir, rel).boxes;
        assert_eq!(boxes.len(), 1, "{rel}");
        boxes[0].clone()
    };
    let reason = |rel: &String| only(rel).reason;
    assert_eq!(
        reason(&rels[0]).as_deref(),
        Some(labels::spots::PARKED_REASON)
    );
    assert_eq!(
        reason(&rels[1]).as_deref(),
        Some(labels::bulk::DISMISSED_REASON)
    );
    assert_eq!(only(&rels[2]).state, BoxState::Pending);
    let respelled = only(&rels[3]);
    assert_eq!(respelled.label, "motorcycle");
    assert_eq!(respelled.model_label.as_deref(), Some("motorbike"));
    assert!(respelled.source == Source::Model && !respelled.auto.is_empty());
    let want = [rels[0].clone(), rels[1].clone(), rels[3].clone()];
    assert_eq!(queued(&dir), want);

    let t = tmp("crash-rules-run");
    assert_eq!(frames(&t.0, 4, false), rels);
    let dir = t.0.join("dataset");
    prepare(&dir, &rels);
    let req = AutolabelRequest::new(FrameFilter::default());
    let job = plan_autolabel(&config(&t.0), req, &host()).unwrap();
    let fake = LabelFake {
        boxes_of,
        ..LabelFake::default()
    };
    run_job(&job, &fake).unwrap();
    assert_eq!(queued(&dir), want, "a run that ends well");
}

/// A proposal whose frame the crashed run's list lost cannot be written (its size and scene are not
/// known): it is kept and named, and the others are written. Without any list everything is kept.
#[test]
fn a_recovery_without_its_whole_frame_list_keeps_the_proposals() {
    use crate::storage::sweep;
    let t = tmp("crash-frame-list");
    let (job, rels, dir) = crashed_run(&t.0);
    let s = crate::storage::Settings::for_config(&config(&t.0));
    let list = job.work.join(FRAMES_FILE);
    let proposals = job.work.join(PROPOSALS_FILE);
    let whole = std::fs::read_to_string(&list).unwrap();
    let all = std::fs::read_to_string(&proposals).unwrap();
    let kept = |parts: &[&str]| {
        let mut rep = sweep::Report::default();
        sweep::sweep_work(&s, &mut rep);
        assert_eq!(rep.kept.len(), 1, "{rep:?}");
        for part in parts
            .iter()
            .chain(&[FRAMES_FILE, "delete the folder by hand"])
        {
            assert!(rep.kept[0].contains(part), "{part}: {}", rep.kept[0]);
        }
    };
    for text in [Some(""), Some("{\n"), None] {
        match text {
            Some(text) => std::fs::write(&list, text).unwrap(),
            None => std::fs::remove_file(&list).unwrap(),
        }
        kept(&["missing or empty"]);
        assert_eq!(std::fs::read_to_string(&proposals).unwrap(), all);
        assert!(rels.iter().all(|r| labels_of_opt(&dir, r).is_none()));
    }
    // Its last line cut off.
    std::fs::write(&list, &whole[..whole.len() - 20]).unwrap();
    let last: serde_json::Value = serde_json::from_str(whole.lines().last().unwrap()).unwrap();
    let lost = last["frame"].as_str().unwrap();
    for _ in 0..2 {
        kept(&[lost, "is not in"]);
        assert_eq!(
            std::fs::read_to_string(&proposals).unwrap().lines().count(),
            1
        );
        assert!(labels_of_opt(&dir, lost).is_none());
        let mut queued = review_queue(&dir);
        queued.sort();
        let others: Vec<String> = rels.iter().filter(|r| *r != lost).cloned().collect();
        assert_eq!(queued, others);
    }
    std::fs::write(&list, whole).unwrap();
    let mut rep = sweep::Report::default();
    sweep::sweep_work(&s, &mut rep);
    assert!(rep.kept.is_empty() && !job.work.exists(), "{rep:?}");
    assert_eq!(review_queue(&dir).len(), 3);
}
