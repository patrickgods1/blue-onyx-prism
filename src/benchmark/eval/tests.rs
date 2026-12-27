//! The Compare and Tune views end to end on synthetic runs: ranks and rank groups, the budget,
//! targets on their bound, low confidence, flat curves, determinism and the answers' shapes.

use super::compare::{self, Request};
use super::goal::{Goal, Optimize};
use super::rank::Block;
use super::tune;
use crate::benchmark::burst::BurstResult;
use crate::benchmark::combos::{Configured, Inputs};
use crate::benchmark::current::ModelNow;
use crate::benchmark::grade::Weights;
use crate::benchmark::images::{GroundTruth, SetKind};
use crate::benchmark::metrics::{GtBox, Window};
use crate::benchmark::report::test_support::{dev, model as base_model};
use crate::benchmark::report::{BenchmarkResults, DeviceResult, ImageInfo, ImageSetInfo};
use crate::benchmark::search::{StoredImage, StoredPred, StoredPreds, StoredRun};
use crate::benchmark::threshold::Objective;
use crate::benchmark::{ImageRun, ModelResult};
use std::collections::{BTreeSet, HashMap};

const BOX: [f32; 4] = [10.0, 10.0, 110.0, 110.0];
const OTHER: [f32; 4] = [300.0, 300.0, 400.0, 400.0];
const CAR: [f32; 4] = [450.0, 450.0, 600.0, 600.0];

/// (class index, confidence, box, window).
type Pred = (u32, f32, [f32; 4], Option<Window>);

/// A frame: its file, group, scene tag, whether it has a person, and each model's predictions.
struct Frame {
    file: String,
    group: String,
    scene: &'static str,
    person: bool,
}

/// `groups` camera days (cameras a and b), `per` frames each: every frame but each fifth has a
/// person; day frames, and night ones on odd days.
fn frames(groups: usize, per: usize) -> Vec<Frame> {
    let mut v = Vec::new();
    for g in 0..groups {
        let cam = if g % 2 == 0 { "a" } else { "b" };
        let day = g / 2 + 1;
        for i in 0..per {
            v.push(Frame {
                file: format!("{cam}_{day}_{i}.jpg"),
                group: format!("{cam}/2026-11-{day:02}"),
                scene: if day % 2 == 1 && i % 2 == 1 {
                    "night"
                } else {
                    "day"
                },
                person: i % 5 != 4,
            });
        }
    }
    v
}

fn info(f: &Frame) -> ImageInfo {
    ImageInfo {
        file: f.file.clone(),
        width: 640,
        height: 640,
        tags: vec![
            f.scene.to_string(),
            format!("camera:{}", &f.group[..1]),
            format!("date:{}", &f.group[2..]),
        ],
        objects: Some(if f.person {
            vec![GtBox {
                label: "person".into(),
                bbox: BOX,
                ignore: false,
                crowd: false,
            }]
        } else {
            Vec::new()
        }),
        scene: None,
        group: Some(f.group.clone()),
    }
}

fn stored(name: &str, device: &str, preds: Vec<(&Frame, Vec<Pred>)>) -> StoredRun {
    StoredRun {
        model: name.into(),
        device: device.into(),
        timestamp: String::new(),
        classes: vec!["person".into(), "car".into()],
        configured: 0.5,
        eval_confidence: 0.05,
        images: preds
            .into_iter()
            .map(|(f, p)| StoredImage {
                set: "own".into(),
                file: f.file.clone(),
                preds: p
                    .into_iter()
                    .map(|(class, confidence, bbox, window)| StoredPred {
                        class,
                        confidence,
                        bbox,
                        window,
                    })
                    .collect(),
                group: Some(f.group.clone()),
            })
            .collect(),
    }
}

fn timed(mut d: DeviceResult, frames: &[Frame], ms: f64) -> DeviceResult {
    if let Some(r) = d.run.as_mut() {
        r.per_image = frames
            .iter()
            .map(|f| ImageRun {
                set: "own".into(),
                file: f.file.clone(),
                total_ms: ms,
                infer_ms: ms,
                preds: Vec::new(),
                gt_matched: Vec::new(),
                counts: None,
                scene: None,
            })
            .collect();
        r.live_requests_per_min = Some(12.0);
    }
    d
}

fn model(name: &str, devices: Vec<DeviceResult>) -> ModelResult {
    let mut m = base_model(devices, None);
    m.model = name.into();
    m.datasets = vec!["own".into()];
    m
}

/// "good" finds every person at 0.9 (one false alert at 0.3 per camera day), on ort:coreml at
/// 40 ms and on openvino:cpu at 400 ms; "poor" finds every other person at 0.6 and alerts at 0.7
/// on most empty frames (ort:coreml, 30 ms).
pub(crate) fn fixture(groups: usize, per: usize) -> (BenchmarkResults, StoredPreds) {
    let fs = frames(groups, per);
    let good: Vec<(&Frame, Vec<Pred>)> = fs
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut p = Vec::new();
            if f.person {
                p.push((0, 0.9, BOX, None));
            } else if i % per == 4 {
                p.push((0, 0.3, OTHER, None));
            }
            (f, p)
        })
        .collect();
    let poor: Vec<(&Frame, Vec<Pred>)> = fs
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut p = Vec::new();
            if f.person && i % 2 == 0 {
                p.push((0, 0.6, BOX, None));
            }
            if !f.person && i % 3 != 0 {
                p.push((0, 0.7, OTHER, None));
            }
            (f, p)
        })
        .collect();
    let mut r: BenchmarkResults = serde_json::from_str("{}").unwrap();
    r.image_sets = vec![ImageSetInfo {
        snapshot: None,
        labels_stale: None,
        id: "own".into(),
        title: "Own frames".into(),
        kind: SetKind::Dir,
        dir: None,
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: GroundTruth::Yolo,
        scored_labels: None,
        images: fs.iter().map(info).collect(),
    }];
    r.models = vec![
        model(
            "ipcam-general",
            vec![
                timed(dev("ort:coreml", 40.0, Vec::new()), &fs, 40.0),
                timed(dev("openvino:cpu", 400.0, Vec::new()), &fs, 400.0),
            ],
        ),
        model(
            "dfine-s",
            vec![timed(dev("ort:coreml", 30.0, Vec::new()), &fs, 30.0)],
        ),
    ];
    let runs = vec![
        stored("ipcam-general", "ort:coreml", good.clone()),
        stored("ipcam-general", "openvino:cpu", good),
        stored("dfine-s", "ort:coreml", poor),
    ];
    (
        r,
        StoredPreds {
            version: String::new(),
            runs,
        },
    )
}

/// Two models that know different classes, on frames with a person and a car each: `ipcam-general`
/// knows both and scores its cars low (its own best threshold is below them), `dfine-s` knows
/// persons only, so Compare counts persons alone.
pub(crate) fn two_label_spaces() -> (BenchmarkResults, StoredPreds) {
    let (mut r, mut p) = fixture(10, 10);
    for i in &mut r.image_sets[0].images {
        i.objects.as_mut().unwrap().push(GtBox {
            label: "car".into(),
            bbox: CAR,
            ignore: false,
            crowd: false,
        });
    }
    for run in &mut p.runs {
        if run.model == "dfine-s" {
            run.classes = vec!["person".into()];
            continue;
        }
        for img in &mut run.images {
            img.preds.push(StoredPred {
                class: 1,
                confidence: 0.2,
                bbox: CAR,
                window: None,
            });
        }
    }
    (r, p)
}

/// P3: a pick is the combo's Tune view in short: its suggestion, and the figures at the saved and
/// the suggested value from the same grid; a saved value off the grid has no figures.
#[test]
fn a_pick_is_its_tune_view() {
    let (r, p) = two_label_spaces();
    let goal = Goal::default();
    let view = |saved| {
        tune::build(
            &r,
            &p,
            tune::Request {
                model: "ipcam-general",
                device: Some("ort:coreml"),
                set: Some("own"),
                goal: &goal,
                weights: Weights::default(),
                saved,
            },
        )
        .unwrap()
    };
    let v = view(Some((0.5, "global")));
    let pick = tune::Pick::of(&v);
    let s = v.suggested.as_ref().unwrap();
    assert!(s.threshold <= 0.2, "the cars count: {s:?}");
    assert_eq!(pick.threshold, Some(s.threshold));
    assert_eq!(pick.plateau, Some(s.plateau));
    assert_eq!(pick.saved, Some(0.5));
    let at = |t: f32| {
        v.grid
            .iter()
            .find(|g| (g.threshold - t).abs() < 1e-6)
            .unwrap()
    };
    let (a, b) = (pick.at_saved.unwrap(), pick.at_suggested.unwrap());
    assert_eq!((a.value, a.fa100), (at(0.5).f1, at(0.5).fa100));
    assert_eq!(
        (b.value, b.fa100),
        (at(s.threshold).f1, at(s.threshold).fa100)
    );
    assert!(b.value > a.value);
    for off in [0.0, 0.03] {
        let pick = tune::Pick::of(&view(Some((off, "global"))));
        assert_eq!((pick.saved, pick.at_saved), (Some(off), None));
    }
    let none = tune::Pick::of(&view(None));
    assert_eq!((none.saved, none.at_saved), (None, None));
}

/// P17: a threshold picked on images its model trained on, or may have, can be saved alone, and a save
/// of several leaves it out with the reason that is true of it. Frames that the run left out are none
/// of these, and *Use as default* ([`tune::suggestions`]) does not ask.
#[test]
fn a_pick_on_trained_images_is_left_out_of_a_save_of_several() {
    use crate::benchmark::cameras::{ID, seen::Seen};
    use crate::benchmark::combos::{PICK_TRAINED, PICK_UNKNOWN, Parts};
    use crate::benchmark::report::LeftOut;
    let (mut r, mut p) = fixture(10, 10);
    // File names that say which frame an image is.
    let named = |file: &str| format!("day.a.2026-11-01.{file}");
    for i in &mut r.image_sets[0].images {
        i.file = named(&i.file);
    }
    for i in p.runs.iter_mut().flat_map(|run| &mut run.images) {
        i.file = named(&i.file);
    }
    let goal = Goal::default();
    // The reason of dfine-s; ipcam-general never has one.
    let refusal = |r: &BenchmarkResults, p: &StoredPreds, parts: &Parts| {
        for s in tune::suggestions(r, p, &goal, Weights::default(), None) {
            assert_eq!(s.refusal, None, "{}", s.model);
        }
        let all = tune::to_save(r, p, &goal, Weights::default(), None, parts);
        assert_eq!(all.len(), 3);
        assert!(all.iter().all(|s| s.threshold.is_some()));
        assert!(all[..2].iter().all(|s| s.refusal.is_none()));
        all[2].refusal.clone()
    };
    let listed = |file: &str| {
        let frame = crate::training::autolabel::frame_of_file(&named(file)).unwrap();
        let mut parts = Parts::default();
        parts.trained.insert("dfine-s".into(), [frame].into());
        parts
    };
    // No training record; a run's list with one of the images; a list with others only.
    assert_eq!(refusal(&r, &p, &Parts::default()), None);
    let one = refusal(&r, &p, &listed("a_1_0.jpg"));
    assert_eq!(one.as_deref(), Some(PICK_TRAINED));
    assert_eq!(refusal(&r, &p, &listed("elsewhere.jpg")), None);
    // Without the list the share of the run counts, with it the list does.
    r.models[1].trained_on_share = Some(0.4);
    let share = refusal(&r, &p, &Parts::default());
    assert_eq!(share.as_deref(), Some(PICK_TRAINED));
    assert_eq!(refusal(&r, &p, &listed("elsewhere.jpg")), None);
    // The view: savable, with the reason; without the records nothing is said.
    let req = tune::Request {
        model: "dfine-s",
        device: None,
        set: None,
        goal: &goal,
        weights: Weights::default(),
        saved: None,
    };
    let v = tune::build_for(&r, &p, req, &Parts::default()).unwrap();
    assert!(v.savable && !v.confirm);
    assert_eq!(v.trained_on.as_deref(), Some(PICK_TRAINED));
    assert_eq!(tune::Pick::of(&v).trained_on, v.trained_on);
    assert_eq!(tune::build(&r, &p, req).unwrap().trained_on, None);

    // A record that cannot be read says nothing about other sets than Your cameras.
    r.models[1].trained_on_share = None;
    let mut blind = Parts::default();
    let why = Seen::Unknown("its lists do not read".into());
    blind.seen.insert("dfine-s".into(), why);
    assert_eq!(refusal(&r, &p, &blind), None);
    r.image_sets[0].id = ID.into();
    for i in p.runs.iter_mut().flat_map(|run| &mut run.images) {
        i.set = ID.into();
    }
    let unknown = refusal(&r, &p, &blind);
    assert_eq!(unknown.as_deref(), Some(PICK_UNKNOWN));
    // The run knew what the model saw and left it out: these frames are new to the model.
    let left_out = |unknown: Option<&str>| LeftOut {
        set: ID.into(),
        frames: 3,
        trained: 3,
        validated: 0,
        unknown: unknown.map(str::to_string),
    };
    r.models[1].trained_on_share = Some(0.4);
    r.models[1].left_out = Some(left_out(None));
    assert_eq!(refusal(&r, &p, &blind), None);
    assert_eq!(refusal(&r, &p, &Parts::default()), None);
    r.models[1].left_out = Some(left_out(Some("its lists do not read")));
    let unknown = refusal(&r, &p, &blind);
    assert_eq!(unknown.as_deref(), Some(PICK_UNKNOWN));
    // The record is gone since: what the run could not tell is still not known.
    let gone = refusal(&r, &p, &Parts::default());
    assert_eq!(gone.as_deref(), Some(PICK_UNKNOWN));
    // A record that reads now decides, also one that lists nothing of the set.
    assert_eq!(refusal(&r, &p, &listed("elsewhere.jpg")), None);
    let one = refusal(&r, &p, &listed("a_1_0.jpg"));
    assert_eq!(one.as_deref(), Some(PICK_TRAINED));
    let mut reads = Parts::default();
    let none = Seen::Frames {
        trained: Default::default(),
        validated: Default::default(),
    };
    reads.seen.insert("dfine-s".into(), none);
    assert_eq!(refusal(&r, &p, &reads), None);
    // An As served result goes by the record of its model.
    let mut served = r.models[1].clone();
    served.model = "dfine-s+served".into();
    let caution = |parts: &Parts| parts.pick_caution(&served, &[&r.image_sets[0]], []);
    assert_eq!(caution(&reads), Some(PICK_UNKNOWN), "no model owns it");
    reads.configured.push(Configured {
        name: "dfine-s".into(),
        blocked: None,
    });
    assert_eq!(caution(&reads), None);
    // It says nothing about a pick on another set.
    r.models[1].trained_on_share = None;
    r.image_sets[0].id = "own".into();
    for i in p.runs.iter_mut().flat_map(|run| &mut run.images) {
        i.set = "own".into();
    }
    assert_eq!(refusal(&r, &p, &Parts::default()), None);
}

/// The pick of a goal that only ranks is the pick of its tuning objective: Compare's `picks` ask for
/// the latter, without the ranking's intervals.
#[test]
fn a_ranking_goal_picks_like_its_tuning_objective() {
    let (r, p) = two_label_spaces();
    let pick = |optimize_for, tune_for, model| {
        let goal = Goal {
            optimize_for,
            tune_for,
            speed_budget_ms: Some(1.0),
            ..Goal::default()
        };
        let view = tune::build(
            &r,
            &p,
            tune::Request {
                model,
                device: Some("ort:coreml"),
                set: Some("own"),
                goal: &goal,
                weights: Weights::default(),
                saved: Some((0.5, "global")),
            },
        );
        tune::Pick::of(&view.unwrap())
    };
    for model in ["ipcam-general", "dfine-s"] {
        for tune_for in [Objective::F1, Objective::F2, Objective::Precision(0.9)] {
            let tuned = pick(Optimize::Threshold(tune_for), tune_for, model);
            let target = matches!(tune_for, Objective::Precision(_));
            assert!(target || tuned.threshold.is_some(), "{model} {tune_for:?}");
            for ranks in [
                Optimize::Ap50,
                Optimize::Ap5095,
                Optimize::RocAuc,
                Optimize::Grade,
            ] {
                let ranked = pick(ranks, tune_for, model);
                assert_eq!(ranked, tuned, "{model} {ranks:?} {tune_for:?}");
            }
        }
    }
}

struct World {
    results: BenchmarkResults,
    preds: StoredPreds,
    now: HashMap<String, ModelNow>,
    configured: Vec<Configured>,
}

impl World {
    fn new(groups: usize, per: usize) -> Self {
        let (results, preds) = fixture(groups, per);
        let configured = results
            .models
            .iter()
            .map(|m| Configured {
                name: m.model.clone(),
                blocked: None,
            })
            .collect();
        let mut now = HashMap::new();
        for m in ["ipcam-general", "dfine-s"] {
            now.insert(
                m.to_string(),
                ModelNow::new(0.5, None, Some("ort:coreml".into())),
            );
        }
        Self {
            results,
            preds,
            now,
            configured,
        }
    }

    fn compare(&self, goal: &Goal, scene: Option<&str>) -> compare::CompareView {
        let trained: HashMap<String, BTreeSet<String>> = HashMap::new();
        let seen = HashMap::new();
        compare::build(
            &Inputs {
                results: &self.results,
                preds: Some(&self.preds),
                now: &self.now,
                default_model: Some("ipcam-general"),
                configured: &self.configured,
                trained: &trained,
                seen: &seen,
                reachable: &|_| true,
            },
            Request {
                goal,
                weights: Weights::default(),
                set: None,
                scene,
            },
        )
    }
}

fn row<'a>(v: &'a compare::CompareView, model: &str, device: &str) -> &'a compare::Row {
    v.rows
        .iter()
        .find(|r| r.model == model && r.device == device)
        .unwrap()
}

#[test]
fn compare_ranks_groups_budget_and_headline() {
    let w = World::new(10, 10);
    let goal = Goal::default();
    let v = w.compare(&goal, None);
    assert_eq!(v.rows.len(), 3);
    let good = row(&v, "ipcam-general", "ort:coreml");
    let cpu = row(&v, "ipcam-general", "openvino:cpu");
    let poor = row(&v, "dfine-s", "ort:coreml");
    // The same predictions on two devices are not clearly different; the poor model is.
    assert_eq!((good.rank, cpu.rank), (1, 1));
    assert_eq!(poor.rank, 3);
    assert!(poor.vs_leader.unwrap().clearly_below());
    let m = good.metric.unwrap();
    assert!(
        m.low.unwrap() <= m.value && m.value <= m.high.unwrap(),
        "{m:?}"
    );
    assert!(good.flags.low_confidence.is_none());
    assert_eq!(good.folds, 5);
    assert!(v.headline.contains("has the best F1"), "{}", v.headline);
    let j = serde_json::to_value(&v).unwrap();
    assert_eq!(
        j["headlineParts"]["best"]["model"],
        v.rows[0].model.as_str()
    );
    assert!(
        j["headlineParts"]["sameDevice"].is_string() || j["headlineParts"]["sameDevice"].is_null()
    );
    assert!(
        v.headline.contains("not clearly different"),
        "{}",
        v.headline
    );
    // A budget makes the CPU combo too slow: ranked after, its own group.
    let budget = Goal {
        speed_budget_ms: Some(200.0),
        ..Goal::default()
    };
    let v = w.compare(&budget, None);
    let cpu = row(&v, "ipcam-general", "openvino:cpu");
    assert!(cpu.flags.too_slow);
    assert_eq!(cpu.block, Block::TooSlow);
    assert_eq!(v.rows.last().unwrap().device, "openvino:cpu");
    assert!(v.headline.contains("within budget"), "{}", v.headline);
    // Breakdowns.
    let good = row(&v, "ipcam-general", "ort:coreml");
    let scenes: Vec<&str> = good.scenes.iter().map(|s| s.scene.as_str()).collect();
    assert_eq!(scenes, ["day", "night"]);
    assert_eq!(good.classes[0].class, "person");
    assert_eq!(good.classes[0].objects, 80);
    assert!(good.cameras.is_empty(), "cameras only on Your cameras");
    assert_eq!(good.flags.live_load, Some(12.0));
    assert_eq!(good.speed.p95_ms, Some(40.0));
    assert_eq!(good.served_threshold, Some(0.5));
}

#[test]
fn compare_is_deterministic_and_camel_case() {
    let w = World::new(6, 10);
    let goal = Goal::default();
    let a = serde_json::to_value(w.compare(&goal, None)).unwrap();
    let mut b = serde_json::to_value(w.compare(&goal, None)).unwrap();
    b["elapsedMs"] = a["elapsedMs"].clone();
    assert_eq!(a, b, "the same inputs give the same answer");
    let r = &a["rows"][0];
    for k in [
        "model",
        "device",
        "metric",
        "rank",
        "position",
        "block",
        "recall",
        "precision",
        "fa100",
        "confidence",
        "pickInformative",
        "servedThreshold",
        "speed",
        "agreement",
        "flags",
        "scenes",
        "classes",
        "cameras",
    ] {
        assert!(r.get(k).is_some(), "row has no {k}: {r}");
    }
    for k in ["value", "low", "high"] {
        assert!(r["metric"].get(k).is_some(), "{k}");
    }
    for k in [
        "tooSlow",
        "unmet",
        "trainedHere",
        "relative",
        "served",
        "staleRules",
        "lowConfidence",
        "liveLoad",
        "videoDecode",
    ] {
        assert!(r["flags"].get(k).is_some(), "flags has no {k}");
    }
    for k in ["p50Ms", "p95Ms", "p99Ms", "burstP95Ms", "firstLoad"] {
        assert!(r["speed"].get(k).is_some(), "speed has no {k}");
    }
    for k in [
        "framesLeftOut",
        "classes",
        "ignoredClasses",
        "groups",
        "run",
    ] {
        assert!(a["set"].get(k).is_some(), "set has no {k}");
    }
    assert!(a["goal"]["metric"] == "F1");
    assert!(a["missing"].is_array() && a["sets"].is_array());
}

#[test]
fn a_target_unmet_on_its_bound_ranks_after_and_rank_only_goals_have_intervals() {
    let w = World::new(10, 10);
    let goal = Goal {
        optimize_for: Optimize::Threshold(Objective::Precision(0.95)),
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    let poor = row(&v, "dfine-s", "ort:coreml");
    assert!(poor.flags.unmet, "{:?}", poor.target);
    assert_eq!(poor.block, Block::Unmet);
    assert_eq!(v.rows.last().unwrap().model, "dfine-s");
    for g in [
        Optimize::Ap50,
        Optimize::RocAuc,
        Optimize::Grade,
        Optimize::Ap5095,
    ] {
        let goal = Goal {
            optimize_for: g,
            ..Goal::default()
        };
        let v = w.compare(&goal, None);
        let good = row(&v, "ipcam-general", "ort:coreml");
        let m = good.metric.unwrap_or_else(|| panic!("{g}: no metric"));
        assert!(m.low.is_some(), "{g}: no interval");
        assert_eq!(v.rows[0].model, "ipcam-general", "{g}");
        assert!(good.confidence.is_some(), "{g}: tuned for f1");
    }
    // Classes the goal names but no combo scores are listed.
    let goal = Goal {
        classes: vec!["person".into(), "giraffe".into()],
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    let set = v.set.unwrap();
    assert_eq!(set.classes, ["person"]);
    assert_eq!(set.ignored_classes, ["giraffe"]);
}

#[test]
fn too_little_data_is_low_confidence_and_a_scene_filters() {
    let w = World::new(3, 10);
    let v = w.compare(&Goal::default(), None);
    let good = row(&v, "ipcam-general", "ort:coreml");
    let why = good.flags.low_confidence.as_deref().unwrap();
    assert!(why.contains("3 group"), "{why}");
    assert_eq!(good.folds, 0);
    assert!(
        good.metric.unwrap().low.is_some(),
        "intervals still computed"
    );
    let night = w.compare(&Goal::default(), Some("night"));
    let s = night.set.unwrap();
    assert_eq!(s.scene.as_deref(), Some("night"));
    assert!(s.frames < 30);
}

#[test]
fn tune_lists_the_grid_the_pick_and_the_examples() {
    let w = World::new(10, 10);
    let goal = Goal::default();
    let t = tune::build(
        &w.results,
        &w.preds,
        tune::Request {
            model: "dfine-s",
            device: None,
            set: None,
            goal: &goal,
            weights: Weights::default(),
            saved: Some((0.5, "model")),
        },
    )
    .unwrap();
    assert_eq!(t.grid.len(), 96);
    assert_eq!(t.grid[0].threshold, 0.05);
    let s = t.suggested.as_ref().unwrap();
    assert!(s.plateau[0] <= s.threshold && s.threshold <= s.plateau[1]);
    assert!(s.metric.unwrap().low.is_some());
    assert!(t.savable && t.not_savable.is_none());
    assert_eq!(t.saved.as_ref().unwrap().source, "model");
    assert_eq!(t.frames, 100);
    assert_eq!(t.folds, 5);
    let j = serde_json::to_value(&t).unwrap();
    for k in [
        "grid",
        "suggested",
        "lowConfidence",
        "pickInformative",
        "savable",
        "notSavable",
    ] {
        assert!(j.get(k).is_some(), "{k}");
    }
    assert!(j["grid"][0].get("fn").is_some() && j["grid"][0].get("fa100").is_some());
    for k in ["missFrames", "fpFrames", "emptyAlerts"] {
        assert!(j["grid"][0][k].is_u64(), "{k}");
    }
    // Frames per grid value: never more than the objects or boxes they hold, none exactly when
    // there are none, and the empty frames alerting give FA/100 exactly.
    for r in &t.grid {
        assert!(r.miss_frames <= r.fn_ && r.fp_frames <= r.fp, "{r:?}");
        assert!(
            r.empty_alerts <= r.fp_frames && r.empty_alerts <= t.empty_frames,
            "{r:?}"
        );
        assert_eq!(
            (r.miss_frames == 0, r.fp_frames == 0),
            (r.fn_ == 0, r.fp == 0),
            "{r:?}"
        );
        let fa100 = 100.0 * r.empty_alerts as f64 / t.empty_frames as f64;
        assert!((r.fa100.unwrap() - fa100).abs() < 1e-9, "{r:?}");
    }
    assert!(t.grid.iter().any(|r| r.miss_frames > 0 && r.fp_frames > 0));
    let at_saved = t
        .grid
        .iter()
        .find(|r| (r.threshold - 0.5).abs() < 1e-6)
        .cloned()
        .unwrap();
    // A precision target it cannot reach is reported and not savable.
    let strict = Goal {
        optimize_for: Optimize::Threshold(Objective::Precision(0.99)),
        ..Goal::default()
    };
    let t = tune::build(
        &w.results,
        &w.preds,
        tune::Request {
            model: "dfine-s",
            device: Some("ort:coreml"),
            set: Some("own"),
            goal: &strict,
            weights: Weights::default(),
            saved: None,
        },
    )
    .unwrap();
    let tg = t.target.as_ref().unwrap();
    assert!(!tg.met && tg.text.starts_with("not met"), "{}", tg.text);
    assert!(!t.savable);
    // Misses, most missed first; false alerts, most confident first.
    let req = |kind, offset, limit| tune::ImagesRequest {
        model: "dfine-s",
        device: None,
        set: None,
        goal: &goal,
        threshold: 0.5,
        kind,
        camera: None,
        scene: None,
        offset,
        limit,
    };
    let ex = tune::images(&w.results, &w.preds, req(tune::Kind::Miss, 0, 5)).unwrap();
    assert_eq!(ex.frames.len(), 5);
    assert!(ex.total >= 5);
    assert!(ex.frames.iter().all(|f| f.missed >= 1));
    assert_eq!(ex.frames[0].camera.as_deref(), Some("a"));
    let fa = tune::images(&w.results, &w.preds, req(tune::Kind::Fa, 0, 200)).unwrap();
    assert!(fa.frames.iter().all(|f| f.top_false == Some(0.7)));
    // The grid's frame counts at the saved threshold are the strips' totals there.
    assert_eq!(
        (at_saved.miss_frames, at_saved.fp_frames),
        (ex.total, fa.total)
    );
    let misses = tune::images(&w.results, &w.preds, req(tune::Kind::Miss, 0, 1000)).unwrap();
    assert_eq!(
        (misses.frames.len(), fa.frames.len()),
        (misses.total, fa.total)
    );
    assert_eq!(
        (at_saved.fn_, at_saved.fp),
        (
            misses.frames.iter().map(|f| f.missed).sum::<usize>(),
            fa.frames.iter().map(|f| f.false_positives).sum::<usize>()
        )
    );
    // Every frame, the most errors first, in pages; one camera; the boxes' space.
    let all = tune::images(&w.results, &w.preds, req(tune::Kind::All, 0, 200)).unwrap();
    assert!(all.total >= ex.total.max(fa.total), "every frame");
    assert_eq!(all.frames.len(), all.total);
    assert!(
        all.frames
            .windows(2)
            .all(|p| p[0].missed + p[0].false_positives >= p[1].missed + p[1].false_positives)
    );
    assert!(all.frames.iter().all(|f| f.width > 0 && f.height > 0));
    let page = tune::images(&w.results, &w.preds, req(tune::Kind::All, 2, 3)).unwrap();
    assert_eq!((page.total, page.offset), (all.total, 2));
    assert_eq!(
        page.frames.iter().map(|f| &f.file).collect::<Vec<_>>(),
        all.frames[2..5].iter().map(|f| &f.file).collect::<Vec<_>>()
    );
    assert!(!all.cameras.is_empty());
    let cam = all.cameras[0].clone();
    let one = tune::images(
        &w.results,
        &w.preds,
        tune::ImagesRequest {
            camera: Some(&cam),
            ..req(tune::Kind::All, 0, 200)
        },
    )
    .unwrap();
    assert!(one.total > 0 && one.total <= all.total);
    assert!(
        one.frames
            .iter()
            .all(|f| f.camera.as_deref() == Some(cam.as_str()))
    );
    let none = tune::images(
        &w.results,
        &w.preds,
        tune::ImagesRequest {
            camera: Some("no such camera"),
            ..req(tune::Kind::All, 0, 200)
        },
    )
    .unwrap();
    assert_eq!(none.total, 0);
    assert!(
        tune::build(
            &w.results,
            &w.preds,
            tune::Request {
                model: "nobody",
                device: None,
                set: None,
                goal: &goal,
                weights: Weights::default(),
                saved: None,
            },
        )
        .is_err()
    );
}

#[test]
fn a_flat_curve_is_not_informative_and_not_savable() {
    let mut w = World::new(6, 10);
    // Every prediction returned at every threshold (as a night model's answers are).
    for run in &mut w.preds.runs {
        for img in &mut run.images {
            for p in &mut img.preds {
                p.window = Some(Window::ALWAYS);
            }
        }
    }
    let goal = Goal::default();
    let t = tune::build(
        &w.results,
        &w.preds,
        tune::Request {
            model: "ipcam-general",
            device: Some("ort:coreml"),
            set: None,
            goal: &goal,
            weights: Weights::default(),
            saved: None,
        },
    )
    .unwrap();
    assert!(!t.pick_informative);
    assert!(t.flat_note.is_some());
    assert!(!t.savable);
    let v = w.compare(&goal, None);
    assert!(v.rows.iter().all(|r| r.flags.flat));
    assert!(v.notes.iter().any(|n| n.contains("says nothing")));
}

/// Models that find nothing: no row is called the best (nor compared with one), whatever the goal,
/// and the flat curve's note names that first.
#[test]
fn no_combo_is_the_best_when_none_finds_anything() {
    let mut w = World::new(10, 10);
    for img in w.preds.runs.iter_mut().flat_map(|r| &mut r.images) {
        img.preds.clear();
    }
    for (goal, what) in [
        ("f1", "scores above 0.00 for F1"),
        ("f2", "scores above 0.00 for F2"),
        ("recall_at_fa:5", "scores above 0.00 for Recall"),
        ("youden", "scores above 0.00 for Youden's J"),
        ("ap50", "scores above 0.00 for AP50"),
        ("ap50_95", "scores above 0.00 for AP50-95"),
        ("grade", "scores above 0.00 for AP50"),
        ("roc_auc", "does better than guessing"),
    ] {
        let v = w.compare(
            &Goal {
                optimize_for: goal.parse().unwrap(),
                ..Goal::default()
            },
            None,
        );
        let h = &v.headline;
        if goal == "recall_at_fa:5" {
            // Too few empty frames to show the target: nothing meets the goal.
            assert!(h.starts_with("Nothing meets the goal"), "{goal}: {h}");
        } else {
            assert!(h.starts_with(&format!("No combo {what}")), "{goal}: {h}");
            assert!(v.rows.iter().all(|r| r.vs_best.is_none()), "{goal}");
        }
        assert!(v.headline_parts.is_none(), "{goal}: {h}");
    }
    let v = w.compare(&Goal::default(), None);
    let note = v.notes.iter().find(|n| n.contains("says nothing")).unwrap();
    let at = |part: &str| note.find(part).unwrap_or_else(|| panic!("{part}: {note}"));
    assert!(at("none or almost none of the labelled objects") < at("night model"));
}

#[test]
fn the_run_snapshot_carries_the_goal_metric() {
    let w = World::new(6, 10);
    let run = &w.preds.runs[0];
    let per_image = &w.results.models[0].devices[0]
        .run
        .as_ref()
        .unwrap()
        .per_image;
    let s = tune::run_snapshot(
        &w.results.image_sets,
        run,
        per_image,
        &Goal::default(),
        Weights::default(),
    )
    .unwrap();
    assert_eq!(s.optimize_for, "f1");
    assert_eq!(s.frames, 60);
    assert!(s.low.is_some() && s.high.is_some());
    // 48 labelled persons: under the 50 objects of the low-confidence rule.
    assert!(s.low_confidence);
    let w = World::new(10, 10);
    let per_image = &w.results.models[0].devices[0]
        .run
        .as_ref()
        .unwrap()
        .per_image;
    let s = tune::run_snapshot(
        &w.results.image_sets,
        &w.preds.runs[0],
        per_image,
        &Goal::default(),
        Weights::default(),
    )
    .unwrap();
    assert!(!s.low_confidence);
    assert_eq!(s.objects, 80);
}

/// Measures the views on saved results (not a check): `BOP_EVAL_DIR=<folder with benchmark.json
/// and benchmark-preds.json> [BOP_EVAL_SCALE=<copies>] cargo test --lib measure_eval_on_saved_results --
/// --ignored --nocapture`. A scale above 1 repeats every frame that many times (new file names,
/// each copy of a camera day one of three groups) to time a larger set with the same prediction
/// density.
#[test]
#[ignore = "measures saved results named by BOP_EVAL_DIR"]
fn measure_eval_on_saved_results() {
    let dir =
        std::env::var_os("BOP_EVAL_DIR").expect("BOP_EVAL_DIR names a folder with saved results");
    let dir = std::path::PathBuf::from(dir);
    let scale: usize = std::env::var("BOP_EVAL_SCALE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1)
        .max(1);
    let mut results = BenchmarkResults::load(&dir.join("benchmark.json"))
        .unwrap()
        .unwrap();
    let mut preds = StoredPreds::load(&dir.join("benchmark-preds.json"))
        .unwrap()
        .unwrap();
    if scale > 1 {
        let copy = |c: usize, f: &str| format!("x{c}_{f}");
        let regroup = |c: usize, g: &Option<String>| g.as_ref().map(|g| format!("{g}~{}", c % 3));
        for s in &mut results.image_sets {
            s.images = (0..scale)
                .flat_map(|c| {
                    s.images.iter().map(move |i| ImageInfo {
                        file: copy(c, &i.file),
                        group: regroup(c, &i.group),
                        ..i.clone()
                    })
                })
                .collect();
        }
        for m in &mut results.models {
            for d in &mut m.devices {
                if let Some(r) = d.run.as_mut() {
                    r.per_image = (0..scale)
                        .flat_map(|c| {
                            r.per_image.iter().map(move |i| ImageRun {
                                file: copy(c, &i.file),
                                ..i.clone()
                            })
                        })
                        .collect();
                }
            }
        }
        for run in &mut preds.runs {
            run.images = (0..scale)
                .flat_map(|c| {
                    run.images.iter().map(move |i| StoredImage {
                        file: copy(c, &i.file),
                        group: regroup(c, &i.group),
                        ..i.clone()
                    })
                })
                .collect();
        }
    }
    let configured: Vec<Configured> = results
        .models
        .iter()
        .map(|m| Configured {
            name: m.model.clone(),
            blocked: None,
        })
        .collect();
    let now = HashMap::new();
    let (trained, seen) = (HashMap::new(), HashMap::new());
    let inputs = Inputs {
        results: &results,
        preds: Some(&preds),
        now: &now,
        default_model: None,
        configured: &configured,
        trained: &trained,
        seen: &seen,
        reachable: &|_| true,
    };
    for goal in [
        "f1",
        "f2",
        "precision:0.9",
        "recall_at_fa:5",
        "ap50",
        "roc_auc",
    ] {
        let g = Goal {
            optimize_for: goal.parse().unwrap(),
            ..Goal::default()
        };
        let v = compare::build(
            &inputs,
            Request {
                goal: &g,
                weights: Weights::default(),
                set: None,
                scene: None,
            },
        );
        let set = v.set.as_ref().unwrap();
        println!(
            "compare goal {goal}: {} frames, {} groups, {} objects, {} combos in {:.0} ms",
            set.frames,
            set.groups,
            set.objects,
            v.rows.len(),
            v.elapsed_ms
        );
        for r in &v.rows {
            let m = r.metric.unwrap();
            println!(
                "  #{} {} on {}: {:.3} [{:.3}, {:.3}] conf {:?} P {:?} R {:?} FA/100 {:?} {:?}{}{}",
                r.rank,
                r.model,
                r.device,
                m.value,
                m.low.unwrap_or(f64::NAN),
                m.high.unwrap_or(f64::NAN),
                r.confidence,
                r.precision.map(|x| (x * 1000.0).round() / 1000.0),
                r.recall.map(|x| (x * 1000.0).round() / 1000.0),
                r.fa100.map(|x| (x * 10.0).round() / 10.0),
                r.block,
                r.target
                    .as_ref()
                    .map(|t| format!(" target met {} bound {:?}", t.met, t.bound))
                    .unwrap_or_default(),
                r.flags
                    .low_confidence
                    .as_ref()
                    .map(|l| format!(" [{l}]"))
                    .unwrap_or_default()
            );
        }
        println!("  {}", v.headline);
    }
    for run in &preds.runs {
        let t = tune::build(
            &results,
            &preds,
            tune::Request {
                model: &run.model,
                device: Some(&run.device),
                set: None,
                goal: &Goal::default(),
                weights: Weights::default(),
                saved: None,
            },
        )
        .unwrap();
        let s = t.suggested.as_ref().unwrap();
        println!(
            "tune {} on {}: pick {} plateau {:?} in-sample F1 {:?} OOF {:?} folds {} in {:.0} ms",
            t.model, t.device, s.threshold, s.plateau, s.in_sample, s.metric, t.folds, t.elapsed_ms
        );
        let started = std::time::Instant::now();
        let goal = Goal::default();
        let ex = tune::images(
            &results,
            &preds,
            tune::ImagesRequest {
                model: &run.model,
                device: Some(&run.device),
                set: None,
                goal: &goal,
                threshold: s.threshold,
                kind: tune::Kind::Miss,
                camera: None,
                scene: None,
                offset: 0,
                limit: 24,
            },
        )
        .unwrap();
        println!(
            "  images: {} miss frames, top {} in {:.0} ms",
            ex.total,
            ex.frames.len(),
            started.elapsed().as_secs_f64() * 1e3
        );
    }
}

/// S4: the headline names exactly the ok rows not clearly below the best one (their paired
/// difference from it), whatever their rank group.
#[test]
fn the_headline_names_the_rows_not_clearly_below_the_best() {
    use super::stats::Difference;
    let w = World::new(10, 10);
    let v = w.compare(&Goal::default(), None);
    let mut rows = v.rows.clone();
    assert_eq!(rows.len(), 3);
    for r in &mut rows {
        r.block = Block::Ok;
    }
    let below = Difference {
        value: -0.1,
        low: Some(-0.11),
        high: Some(-0.09),
    };
    let unclear = Difference {
        value: -0.11,
        low: Some(-0.4),
        high: Some(0.2),
    };
    rows[0].rank = 1;
    rows[0].vs_best = None;
    rows[1].rank = 2;
    rows[1].vs_best = Some(below);
    // Grouped under the second row by an older rule, but not clearly below the best.
    rows[2].rank = 2;
    rows[2].vs_best = Some(unclear);
    let h = compare::headline(&rows, &Goal::default(), None, false);
    let third = format!("{} on {}", rows[2].model, rows[2].device);
    let second = format!("{} on {}", rows[1].model, rows[1].device);
    assert!(
        h.contains(&format!("{third} is not clearly different")),
        "{h}"
    );
    assert!(!h.contains(&second), "{h}");
    // The page's parts name the same rows: the best and exactly the third.
    let p = compare::headline_parts(&rows, &Goal::default(), None).unwrap();
    assert_eq!(
        (p.best.model.as_str(), p.best.device.as_str()),
        (rows[0].model.as_str(), rows[0].device.as_str())
    );
    let ties: Vec<String> = p
        .ties
        .iter()
        .map(|c| format!("{} on {}", c.model, c.device))
        .collect();
    assert_eq!(ties, [third]);
    assert!(!p.others_worse);
    assert_eq!(p.metric, "F1");
    let values = [&rows[0], &rows[2]].map(|r| r.metric.as_ref().unwrap().value);
    assert_eq!(
        p.range,
        Some([values[0].min(values[1]), values[0].max(values[1])])
    );
    assert_eq!(
        p.same_device,
        (rows[2].device == rows[0].device).then(|| rows[0].device.clone())
    );
    // Every other row clearly below: no ties, the others are worse; no ok best: no parts.
    rows[2].vs_best = Some(below);
    let p = compare::headline_parts(&rows, &Goal::default(), None).unwrap();
    assert!(p.ties.is_empty() && p.others_worse, "{p:?}");
    assert_eq!(p.same_device.as_deref(), Some(rows[0].device.as_str()));
    rows[0].block = Block::TooSlow;
    assert!(compare::headline_parts(&rows, &Goal::default(), None).is_none());
}

/// S3: a fold whose other folds hold no counted object borrows the pick on every frame: its
/// figures are partly in-sample, so the row and the Tune view are low confidence (Save asks).
#[test]
fn a_fold_that_borrows_the_all_frames_pick_is_low_confidence() {
    let mut w = World::new(5, 80);
    let keep = w.results.image_sets[0].images[0].group.clone().unwrap();
    for i in &mut w.results.image_sets[0].images {
        if i.group.as_deref() != Some(keep.as_str()) {
            i.objects = Some(Vec::new());
        }
    }
    for run in &mut w.preds.runs {
        for img in &mut run.images {
            if img.group.as_deref() != Some(keep.as_str()) {
                img.preds.retain(|p| p.bbox != BOX);
            }
        }
    }
    let v = w.compare(&Goal::default(), None);
    let good = row(&v, "ipcam-general", "ort:coreml");
    assert_eq!(good.folds, 5);
    let lc = good
        .flags
        .low_confidence
        .as_deref()
        .expect("low confidence");
    assert!(
        lc.starts_with(
            "low confidence: in 1 of the 5 folds the other folds had no labelled object of the \
             counted classes to pick a confidence on, so those folds are counted at the pick on \
             every frame: the figures are partly in-sample."
        ),
        "{lc}"
    );
    let t = tune::build(
        &w.results,
        &w.preds,
        tune::Request {
            model: "ipcam-general",
            device: Some("ort:coreml"),
            set: None,
            goal: &Goal::default(),
            weights: Weights::default(),
            saved: None,
        },
    )
    .unwrap();
    assert!(t.low_confidence.is_some());
    assert!(t.confirm);
}

/// S8: the grade's speed is the set's p50 wherever a grade is shown: Compare's row and the
/// history's goal metric agree, also when the run-wide p50 differs from the set's.
#[test]
fn the_grade_uses_the_sets_p50_everywhere() {
    let mut w = World::new(10, 10);
    // The set's frames took 400 ms each; the run-wide stage p50 says 40 ms.
    let run = w.results.models[0].devices[0].run.as_mut().unwrap();
    for i in &mut run.per_image {
        i.total_ms = 400.0;
    }
    assert_eq!(run.stages_ms.total.p50, 40.0);
    let goal = Goal {
        optimize_for: Optimize::Grade,
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    let good = row(&v, "ipcam-general", "ort:coreml");
    assert_eq!(good.speed.p50_ms, Some(400.0));
    let per_image = &w.results.models[0].devices[0]
        .run
        .as_ref()
        .unwrap()
        .per_image;
    let snap = tune::run_snapshot(
        &w.results.image_sets,
        &w.preds.runs[0],
        per_image,
        &goal,
        Weights::default(),
    )
    .unwrap();
    let m = good.metric.unwrap().value;
    assert!(
        (snap.value - m).abs() < 1e-9,
        "history {} vs compare {m}",
        snap.value
    );
}

impl World {
    /// Only the first `days` groups keep labelled objects (and the detections on them); the
    /// other frames stay, empty.
    fn objects_on(mut self, days: usize) -> Self {
        let mut ids: Vec<String> = Vec::new();
        for i in &mut self.results.image_sets[0].images {
            let g = i.group.clone().unwrap();
            if !ids.contains(&g) {
                ids.push(g.clone());
            }
            if ids.iter().position(|x| *x == g).unwrap() >= days {
                i.objects = Some(Vec::new());
            }
        }
        let keep = &ids[..days];
        for img in self.preds.runs.iter_mut().flat_map(|r| &mut r.images) {
            if !keep.contains(img.group.as_ref().unwrap()) {
                img.preds.retain(|p| p.bbox != BOX);
            }
        }
        self
    }

    /// The frames of a public set: no camera day (a camera's name alone is none), each image its
    /// own group.
    fn without_days(self) -> Self {
        let mut w = self.held_out();
        for i in &mut w.results.image_sets[0].images {
            i.tags.retain(|t| !t.starts_with("date:"));
        }
        w
    }

    /// The frames of a held-out or exported set: their camera day is in the tags only.
    fn held_out(mut self) -> Self {
        for i in &mut self.results.image_sets[0].images {
            i.group = None;
        }
        for img in self.preds.runs.iter_mut().flat_map(|r| &mut r.images) {
            img.group = None;
        }
        self
    }

    /// The frames of a held-out set with these `camera:` and `date:` tags.
    fn tagged(self, tags: &[&str; 2]) -> Self {
        let mut w = self.held_out();
        for i in &mut w.results.image_sets[0].images {
            i.tags
                .retain(|t| !t.starts_with("camera:") && !t.starts_with("date:"));
            i.tags.extend(tags.iter().map(|t| (*t).to_string()));
        }
        w
    }

    /// The burst test of combo `device` of model `model`.
    fn burst(&mut self, model: usize, device: usize, b: Option<BurstResult>) {
        self.results.models[model].devices[device]
            .run
            .as_mut()
            .unwrap()
            .burst = b;
    }
}

/// `answered` of `requests` burst requests answered, the answered ones' p95 `p95` ms.
fn burst(requests: usize, answered: usize, p95: f64) -> BurstResult {
    let mut b = BurstResult {
        cameras: 8,
        images: 4,
        interval_ms: 500,
        bursts: 3,
        requests,
        answered,
        ..BurstResult::default()
    };
    b.latency_ms.p95 = p95;
    b
}

fn goal_of(s: &str) -> Goal {
    Goal {
        optimize_for: s.parse().unwrap(),
        ..Goal::default()
    }
}

/// B1: labelled objects on fewer than two camera days (whatever the other days hold) give no
/// interval, so no combo is "clearly" anything: all share a rank and the headline says why.
#[test]
fn objects_on_one_camera_day_tell_no_combo_from_another() {
    for goal in ["f1", "ap50", "roc_auc", "recall:0.5"] {
        for (what, w) in [
            ("one day", World::new(1, 10)),
            ("two days, objects on one", World::new(2, 10).objects_on(1)),
            ("six days, objects on one", World::new(6, 80).objects_on(1)),
        ] {
            let what = format!("{goal}, {what}");
            let v = w.compare(&goal_of(goal), None);
            let (good, poor) = (
                row(&v, "ipcam-general", "ort:coreml"),
                row(&v, "dfine-s", "ort:coreml"),
            );
            let (g, p) = (good.metric.unwrap(), poor.metric.unwrap());
            assert!(g.value > p.value + 0.05, "{what}: far apart, {g:?} {p:?}");
            for r in &v.rows {
                let m = r.metric.unwrap();
                assert_eq!((m.low, m.high), (None, None), "{what}: no interval");
                let low = r.flags.low_confidence.as_deref().unwrap_or_default();
                assert!(low.starts_with("low confidence: "), "{what}: {low}");
                assert!(low.contains("no interval"), "{what}: {low}");
            }
            assert!(!v.headline.contains("clearly"), "{what}: {}", v.headline);
            if poor.block != Block::Ok {
                continue; // a target it misses: not told apart by a difference
            }
            assert!(poor.vs_best.unwrap().low.is_none(), "{what}");
            assert_eq!(good.rank, poor.rank, "{what}");
            assert_eq!(
                v.headline,
                format!(
                    "{} on {} has the best {} so far; too few camera days with labelled objects \
                     to tell it from the others (low confidence).",
                    v.rows[0].model, v.rows[0].device, v.goal.metric
                ),
                "{what}"
            );
            let j = serde_json::to_value(&v).unwrap();
            let parts = &j["headlineParts"];
            assert_eq!(parts["othersWorse"], false, "{what}");
            assert_eq!(parts["ties"], serde_json::json!([]), "{what}");
        }
    }
}

/// B1: two camera days with objects are enough for an interval, and a combo can be clearly worse.
#[test]
fn objects_on_two_camera_days_can_tell_combos_apart() {
    for goal in ["f1", "ap50", "roc_auc"] {
        let v = World::new(2, 10).compare(&goal_of(goal), None);
        let poor = row(&v, "dfine-s", "ort:coreml");
        assert!(poor.metric.unwrap().low.is_some(), "{goal}");
        assert!(poor.vs_best.unwrap().clearly_below(), "{goal}");
        assert_eq!(poor.rank, 3, "{goal}");
        let low = poor.flags.low_confidence.as_deref().unwrap();
        assert!(!low.contains("no interval"), "{goal}: {low}");
        assert!(!v.headline.contains("too few"), "{goal}: {}", v.headline);
    }
}

/// B1: a public set has images for groups, and the headline says so; the best combo alone in its
/// block has no other to be told from.
#[test]
fn one_public_image_and_a_best_combo_alone() {
    let v = World::new(1, 1)
        .without_days()
        .compare(&Goal::default(), None);
    assert_eq!(v.set.as_ref().unwrap().frames, 1);
    assert!(v.rows.iter().all(|r| r.metric.unwrap().low.is_none()));
    assert!(
        v.headline.contains("too few images with labelled objects"),
        "{}",
        v.headline
    );
    let low = v.rows[0].flags.low_confidence.as_deref().unwrap();
    assert!(
        low.ends_with(
            " Fewer than 2 images hold a labelled object of the counted classes, so there is no \
             interval: the figures may not hold on other images, and no model can be called \
             clearly better or worse."
        ),
        "{low}"
    );
    // The others are over the budget: nothing to tell the best from, but the days are too few.
    let mut w = World::new(1, 10);
    w.results.models[1].devices[0]
        .run
        .as_mut()
        .unwrap()
        .per_image
        .iter_mut()
        .for_each(|i| i.total_ms = 900.0);
    let goal = Goal {
        speed_budget_ms: Some(200.0),
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    assert_eq!(
        v.headline,
        "ipcam-general on ort:coreml has the best F1 of the combos that are within budget (low \
         confidence: too few camera days with labelled objects)."
    );
    let low = v.rows[0].flags.low_confidence.as_deref().unwrap();
    assert!(
        low.ends_with(
            " Fewer than 2 camera days hold a labelled object of the counted classes, so there is \
             no interval: the figures may not hold on other days, and no model can be called \
             clearly better or worse."
        ),
        "{low}"
    );
}

/// The frames of a held-out or exported set name their camera and date, so its groups are camera
/// days as on Your cameras, in Compare, Tune and the history alike: frames of one day are near
/// copies. Without a date or a camera, or with the trainer's `unknown` for one, an image is its own
/// group. Under 4 groups nothing is cross-validated; objects on one day give no interval.
#[test]
fn a_held_out_set_counts_camera_days() {
    let (days, images) = ("camera days", "images");
    for (what, w, groups, unit, one_day) in [
        ("one day", World::new(1, 80).held_out(), 1, days, true),
        (
            "objects on one of three days",
            World::new(3, 80).objects_on(1).held_out(),
            3,
            days,
            true,
        ),
        ("two days", World::new(2, 40).held_out(), 2, days, false),
        ("five days", World::new(5, 20).held_out(), 5, days, false),
        (
            "no date",
            World::new(1, 80).without_days(),
            80,
            images,
            false,
        ),
        (
            "unknown camera and date",
            World::new(1, 80).tagged(&["camera:unknown", "date:unknown"]),
            80,
            images,
            false,
        ),
        (
            "unknown date",
            World::new(1, 80).tagged(&["camera:a", "date:unknown"]),
            80,
            images,
            false,
        ),
        (
            "unknown camera, one day",
            World::new(1, 80).tagged(&["camera:unknown", "date:2026-11-01"]),
            80,
            images,
            false,
        ),
    ] {
        let v = w.compare(&Goal::default(), None);
        let set = v.set.as_ref().unwrap();
        assert_eq!(
            (set.groups, set.group_unit.as_str()),
            (groups, unit),
            "{what}"
        );
        let good = row(&v, "ipcam-general", "ort:coreml");
        let poor = row(&v, "dfine-s", "ort:coreml");
        let folds = if groups < 4 { 0 } else { 5 };
        assert_eq!(good.folds, folds, "{what}");
        let said = format!("Figures are cross-validated over {unit}:");
        assert_eq!(
            v.notes.iter().any(|n| n.starts_with(&said)),
            folds > 0,
            "{what}: {:?}",
            v.notes
        );
        assert_eq!(good.metric.unwrap().low.is_none(), one_day, "{what}");
        let low = &good.flags.low_confidence;
        assert_eq!(low.is_some(), folds == 0, "{what}: {low:?}");
        assert_eq!(poor.rank == good.rank, one_day, "{what}");
        let j = serde_json::to_value(&v).unwrap();
        let too_few = v
            .headline
            .contains("; too few camera days with labelled objects");
        assert_eq!(too_few, one_day, "{what}: {}", v.headline);
        assert_eq!(j["rows"][0]["partlyInSample"], false, "{what}");
        let t = tune::build(
            &w.results,
            &w.preds,
            tune::Request {
                model: "ipcam-general",
                device: Some("ort:coreml"),
                set: None,
                goal: &Goal::default(),
                weights: Weights::default(),
                saved: None,
            },
        )
        .unwrap();
        let s = t.suggested.as_ref().unwrap();
        assert_eq!(s.metric.unwrap().low.is_none(), one_day, "{what}");
        assert_eq!((t.groups, t.group_unit.as_str()), (groups, unit), "{what}");
        assert_eq!((t.folds, t.confirm), (folds, folds == 0), "{what}");
        let j = serde_json::to_value(&t).unwrap();
        assert_eq!(j["partlyInSample"], false, "{what}");
        let snap = snapshot(&w);
        assert_eq!(snap["low"].is_null(), one_day, "{what}");
        // The three read the same groups: the same out-of-fold figure.
        let value = good.metric.unwrap().value;
        assert_eq!(s.metric.unwrap().value, value, "{what}");
        assert_eq!(snap["value"], value, "{what}");
    }
}

/// A held-out set with a frame of an unknown day: its groups are camera days and single images.
#[test]
fn a_set_with_days_and_loose_frames_names_both() {
    let mut w = World::new(5, 20).held_out();
    w.results.image_sets[0].images[0].tags.clear();
    let v = w.compare(&Goal::default(), None);
    let set = v.set.as_ref().unwrap();
    assert_eq!(
        (set.groups, set.group_unit.as_str()),
        (6, "camera days and single images")
    );
    assert!(
        v.notes
            .iter()
            .any(|n| n
                .starts_with("Figures are cross-validated over camera days and single images: ")),
        "{:?}",
        v.notes
    );
}

/// Two sets that hold frames of one camera day are one group of it; an image without a known day
/// stays apart from the same file name in another set.
#[test]
fn one_camera_day_is_one_group_across_sets() {
    let image = |tags: &[&str]| ImageInfo {
        tags: tags.iter().map(|t| (*t).to_string()).collect(),
        group: None,
        ..info(&frames(1, 1)[0])
    };
    let day = image(&["camera:a", "date:2026-11-01"]);
    assert_eq!(day.group_key("dir:x"), "a/2026-11-01");
    assert_eq!(day.group_key("dir:x"), day.group_key("dir:y"));
    for tags in [
        &["camera:unknown", "date:2026-11-01"][..],
        &["camera:a", "date:unknown"],
        &["camera:a"],
        &[],
    ] {
        let i = image(tags);
        assert_eq!(i.camera_day(), None, "{tags:?}");
        assert_eq!(i.group_key("dir:x"), "dir:x/a_1_0.jpg", "{tags:?}");
        assert_ne!(i.group_key("dir:x"), i.group_key("dir:y"), "{tags:?}");
    }
}

/// N57: the ROC AUC and Youden's J rest on the frames without an object as much as on those with
/// one. All of them from one camera day give no interval, whatever days the objects are on; a goal
/// that does not need them keeps its interval.
#[test]
fn empty_frames_on_one_camera_day_give_no_roc_interval() {
    let mut w = World::new(6, 20);
    for i in &mut w.results.image_sets[0].images {
        let empty = i.objects.as_ref().is_some_and(Vec::is_empty);
        if empty && i.group.as_deref() != Some("a/2026-11-01") {
            i.objects = None;
        }
    }
    for goal in ["roc_auc", "youden"] {
        let v = w.compare(&goal_of(goal), None);
        for r in &v.rows {
            let m = r.metric.unwrap();
            assert_eq!((m.low, m.high), (None, None), "{goal}");
            let low = r.flags.low_confidence.as_deref().unwrap();
            // Youden's J needs such frames for its pick too: the fold with that day borrows one.
            let borrowed = if goal == "youden" {
                " in 1 of the 5 folds the other folds had no frame without an object of the \
                 counted classes to pick a confidence on, so those folds are counted at the pick \
                 on every frame: the figures are partly in-sample."
            } else {
                ""
            };
            assert_eq!(
                low,
                format!(
                    "low confidence:{borrowed} Fewer than 2 camera days have a frame without an \
                     object of the counted classes, so there is no interval: the figures may not \
                     hold on other days, and no model can be called clearly better or worse."
                ),
                "{goal}"
            );
        }
        assert!(
            v.headline
                .contains(" so far; too few camera days with empty frames to tell it"),
            "{goal}: {}",
            v.headline
        );
    }
    let v = w.compare(&goal_of("f1"), None);
    assert!(v.rows.iter().all(|r| r.metric.unwrap().low.is_some()));
    assert!(v.rows.iter().all(|r| r.flags.low_confidence.is_none()));
    // Tune picks for F1 here: the pick rests on enough, whatever the ROC AUC lacks.
    let t = tune::build(
        &w.results,
        &w.preds,
        tune::Request {
            model: "ipcam-general",
            device: Some("ort:coreml"),
            set: None,
            goal: &goal_of("roc_auc"),
            weights: Weights::default(),
            saved: None,
        },
    )
    .unwrap();
    assert_eq!((t.low_confidence, t.confirm), (None, false));
}

/// N63: without a labelled object a grade is the speed's alone: no figure and no rank for the
/// grade goal, and the headline says why.
#[test]
fn a_grade_without_labelled_objects_ranks_nothing() {
    let v = World::new(10, 10)
        .objects_on(0)
        .compare(&goal_of("grade"), None);
    assert!(v.rows.iter().all(|r| r.metric.is_none()));
    assert!(v.rows.iter().all(|r| r.block == Block::Unfair));
    assert!(v.headline_parts.is_none());
    assert!(
        v.headline
            .contains("no labelled object of the counted classes on these frames"),
        "{}",
        v.headline
    );
}

/// W4: Compare and Tune count other classes for one combo, so each says which and why.
#[test]
fn both_views_say_which_classes_they_count() {
    let mut w = World::new(6, 10);
    for r in &mut w.preds.runs {
        r.classes = vec!["person".into(), "car".into(), "truck".into()];
    }
    let named = Goal {
        classes: vec!["car".into()],
        ..Goal::default()
    };
    let person = Goal {
        classes: vec!["person".into()],
        ..Goal::default()
    };
    for (goal, compared, tuned) in [
        (
            Goal::default(),
            "Counted: person, vehicle: the classes every model here has. Car, truck and bus count \
             as one vehicle.",
            "Counted: person, car, truck: this model's own classes. Compare counts car, truck and \
             bus as one vehicle.",
        ),
        (
            named,
            "Counted: vehicle: the classes every model here has, limited to the goal's. Car, \
             truck and bus count as one vehicle.",
            "Counted: car: this model's own classes, limited to the goal's. Compare counts car, \
             truck and bus as one vehicle.",
        ),
        (
            person,
            "Counted: person: the classes every model here has, limited to the goal's.",
            "Counted: person: this model's own classes, limited to the goal's.",
        ),
    ] {
        let v = w.compare(&goal, None);
        assert!(v.notes.iter().any(|n| n == compared), "{:?}", v.notes);
        let t = tune::build(
            &w.results,
            &w.preds,
            tune::Request {
                model: "ipcam-general",
                device: None,
                set: None,
                goal: &goal,
                weights: Weights::default(),
                saved: None,
            },
        )
        .unwrap();
        assert_eq!(t.classes_note, tuned);
    }
}

/// The history's snapshot of the good combo of `w`, as it is stored.
fn snapshot(w: &World) -> serde_json::Value {
    let run = w.results.models[0].devices[0].run.as_ref().unwrap();
    let s = tune::run_snapshot(
        &w.results.image_sets,
        &w.preds.runs[0],
        &run.per_image,
        &Goal::default(),
        Weights::default(),
    );
    serde_json::to_value(s.unwrap()).unwrap()
}

/// The history's snapshot stores the accuracy share a grade was weighted with, and none for a goal
/// that has no weights.
#[test]
fn the_run_snapshot_says_how_a_grade_was_weighted() {
    let w = World::new(10, 10);
    let run = w.results.models[0].devices[0].run.as_ref().unwrap();
    for (goal, want) in [("grade", Some(0.75)), ("f1", None), ("ap50", None)] {
        let s = tune::run_snapshot(
            &w.results.image_sets,
            &w.preds.runs[0],
            &run.per_image,
            &Goal {
                optimize_for: goal.parse().unwrap(),
                ..Goal::default()
            },
            // Weights are shares of their sum.
            Weights {
                accuracy: 0.9,
                speed: 0.3,
            },
        )
        .unwrap();
        let near = |w: f64| (w - want.unwrap_or(-1.0)).abs() < 1e-9;
        assert_eq!(s.accuracy_weight.is_some(), want.is_some(), "{goal}");
        assert!(s.accuracy_weight.is_none_or(near), "{goal}: {s:?}");
    }
}

/// The history's snapshot stores on how many camera days (else images) its labelled objects are:
/// with it an interval without width is a real one. On fewer than 2 of them there is no interval.
#[test]
fn the_run_snapshot_says_how_many_days_hold_objects() {
    for (w, days) in [
        (World::new(1, 10), 1),
        (World::new(3, 10), 3),
        (World::new(3, 10).held_out(), 3),
        (World::new(6, 10).objects_on(2), 2),
        (World::new(1, 10).without_days(), 8),
    ] {
        let s = snapshot(&w);
        assert_eq!(s["object_days"], days);
        assert_eq!(s["low"].is_null(), days < 2, "{days} days");
        assert_eq!(s["high"].is_null(), days < 2, "{days} days");
        assert!(days >= 2 || s["low_confidence"] == true, "{days} days");
    }
}

/// B2: more than 5% refused burst requests are too slow with or without a budget; once burst
/// requests were sent the budget is judged on their p95 alone, never on the idle time.
#[test]
fn refused_burst_requests_count_against_speed() {
    let failed = |b: BurstResult| BurstResult {
        error: Some("its worker did not load".into()),
        ..b
    };
    // The combo answers in 40 ms one at a time.
    for (what, b, budget, want) in [
        ("none refused", burst(96, 96, 480.0), None, None),
        ("exactly 5%", burst(100, 95, 50.0), Some(200.0), None),
        (
            "over 5%, the answered ones fast",
            burst(100, 94, 50.0),
            Some(200.0),
            Some("refused 6 of 100 burst requests (over 5%)"),
        ),
        (
            "over 5%, no budget",
            burst(96, 84, 50.0),
            None,
            Some("refused 12 of 96 burst requests (over 5%)"),
        ),
        (
            "all refused, the idle p95 within the budget",
            burst(96, 0, 0.0),
            Some(200.0),
            Some("refused 96 of 96 burst requests (over 5%)"),
        ),
        (
            "all refused, no budget",
            burst(96, 0, 0.0),
            None,
            Some("refused 96 of 96 burst requests (over 5%)"),
        ),
        (
            "nothing sent: the idle p95",
            failed(burst(0, 0, 0.0)),
            Some(200.0),
            None,
        ),
        (
            "nothing sent, the idle p95 over the budget",
            failed(burst(0, 0, 0.0)),
            Some(30.0),
            Some("p95 40 ms is over the 30 ms budget"),
        ),
        (
            "burst p95 over the budget",
            burst(96, 96, 1400.0),
            Some(1000.0),
            Some("burst p95 1.4 s is over the 1 s budget"),
        ),
        (
            "over 5% and the answered ones over the budget",
            burst(144, 18, 1400.0),
            Some(1000.0),
            Some(
                "refused 126 of 144 burst requests (over 5%); burst p95 1.4 s is over the 1 s \
                 budget",
            ),
        ),
        (
            "just over the budget",
            burst(96, 96, 1004.0),
            Some(1000.0),
            Some("burst p95 1004.0 ms is over the 1 s budget"),
        ),
        (
            "burst p95 within the budget",
            burst(96, 96, 150.0),
            Some(200.0),
            None,
        ),
        (
            "burst p95 within the budget the idle p95 misses",
            burst(96, 96, 25.0),
            Some(30.0),
            None,
        ),
        ("counts no run can have", burst(5, 9, 50.0), None, None),
    ] {
        let mut w = World::new(10, 10);
        w.burst(0, 0, Some(b));
        let goal = Goal {
            speed_budget_ms: budget,
            ..Goal::default()
        };
        let v = w.compare(&goal, None);
        let r = row(&v, "ipcam-general", "ort:coreml");
        assert_eq!(r.flags.too_slow, want.is_some(), "{what}");
        assert_eq!(r.block == Block::TooSlow, want.is_some(), "{what}");
        let j = serde_json::to_value(r).unwrap();
        assert_eq!(j["flags"]["tooSlowWhy"].as_str(), want, "{what}");
    }
}

/// B2: rows with and without a burst test were judged by different rules, and the headline says
/// so (a burst that sent nothing counts as none); "nothing meets the goal" names refusals apart
/// from the budget.
#[test]
fn the_headline_names_missing_burst_tests_and_refusals() {
    let parts = |v: &compare::CompareView| {
        serde_json::to_value(v).unwrap()["headlineParts"]["notBurstTested"].clone()
    };
    let mut w = World::new(10, 10);
    let v = w.compare(&Goal::default(), None);
    assert!(!v.headline.contains("burst"), "{}", v.headline);
    assert!(parts(&v).is_null());
    w.burst(0, 0, Some(burst(96, 96, 80.0)));
    w.burst(1, 0, Some(burst(0, 0, 0.0)));
    let v = w.compare(&Goal::default(), None);
    assert!(
        v.headline
            .ends_with(". 2 of 3 combos were not burst-tested (timed one image at a time only)."),
        "{}",
        v.headline
    );
    assert_eq!(
        parts(&v),
        " 2 of 3 combos were not burst-tested (timed one image at a time only)."
    );
    for (m, d) in [(0, 0), (0, 1), (1, 0)] {
        w.burst(m, d, Some(burst(96, 96, 80.0)));
    }
    let v = w.compare(&Goal::default(), None);
    assert!(!v.headline.contains("burst"), "{}", v.headline);
    // Nothing meets the goal: one refuses (and is over the budget too), two are over the budget.
    w.burst(0, 0, Some(burst(96, 48, 80.0)));
    let goal = Goal {
        speed_budget_ms: Some(20.0),
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    assert_eq!(
        v.headline,
        "Nothing meets the goal (F1 \u{b7} budget 20 ms): 1 refused over 5% of the burst \
         requests, 2 are over the speed budget."
    );
}

/// A headline speaks of all combos only when every row meets the goal; else it says whom the best
/// is the best of, and which others are worse.
#[test]
fn the_headline_names_whom_it_speaks_of() {
    // The refusing combo scores as well as the best one.
    let mut w = World::new(10, 10);
    w.burst(0, 0, Some(burst(96, 48, 30.0)));
    w.burst(0, 1, Some(burst(96, 96, 80.0)));
    w.burst(1, 0, Some(burst(96, 96, 80.0)));
    let v = w.compare(&Goal::default(), None);
    assert_eq!(
        v.headline,
        "ipcam-general on openvino:cpu has the best F1 of the combos that are not too slow; every \
         other one of them is clearly worse."
    );
    let j = serde_json::to_value(&v).unwrap();
    assert_eq!(
        j["headlineParts"]["among"],
        " of the combos that are not too slow"
    );
    let budget = Goal {
        speed_budget_ms: Some(200.0),
        ..Goal::default()
    };
    // Its answered requests are within the budget: only "not too slow" is true of the others.
    let v = w.compare(&budget, None);
    assert_eq!(
        v.headline,
        "ipcam-general on openvino:cpu has the best F1 of the combos that are not too slow; every \
         other one of them is clearly worse."
    );
    // Slow by its time alone: the budget says it.
    w.burst(0, 0, Some(burst(96, 96, 900.0)));
    let v = w.compare(&budget, None);
    assert_eq!(
        v.headline,
        "ipcam-general on openvino:cpu has the best F1 of the combos that are within budget; \
         every other one of them is clearly worse."
    );
}

/// Every form of the headline, on rows a (cpu), b (gpu), c (cpu) and d (gpu), best first.
#[test]
fn the_headline_in_all_its_forms() {
    use Block::*;
    let base = World::new(10, 10).compare(&Goal::default(), None).rows;
    let worse = super::stats::Difference {
        value: -0.1,
        low: Some(-0.11),
        high: Some(-0.09),
    };
    let unclear = super::stats::Difference {
        high: Some(0.02),
        ..worse
    };
    let rows = |blocks: &[Block]| -> Vec<compare::Row> {
        blocks
            .iter()
            .zip([("a", "cpu"), ("b", "gpu"), ("c", "cpu"), ("d", "gpu")])
            .enumerate()
            .map(|(i, (&block, (model, device)))| compare::Row {
                model: model.into(),
                device: device.into(),
                block,
                vs_best: (i > 0 && block == Ok).then_some(worse),
                ..base[0].clone()
            })
            .collect()
    };
    let speed_of = |b: BurstResult| Some(compare::BurstSpeed::of(&b));
    let refuses = |mut v: Vec<compare::Row>, i: usize| {
        for r in &mut v {
            r.speed.burst = speed_of(burst(96, 96, 80.0));
        }
        v[i].speed.burst = speed_of(burst(96, 48, 80.0));
        v
    };
    let burst_on = |mut v: Vec<compare::Row>, on: &[usize]| {
        for &i in on {
            v[i].speed.burst = speed_of(burst(96, 96, 80.0));
        }
        v
    };
    let ties = |mut v: Vec<compare::Row>, on: &[usize]| {
        for &i in on {
            v[i].vs_best = Some(unclear);
        }
        v
    };
    let low = |mut v: Vec<compare::Row>| {
        v[0].flags.low_confidence = Some("low confidence: why".into());
        v
    };
    // Goal metric and AP50 of each row.
    let scores = |mut v: Vec<compare::Row>, of: &[(f64, f64)]| {
        for (r, &(value, ap50)) in v.iter_mut().zip(of) {
            r.metric = Some(super::stats::Estimate {
                value,
                low: None,
                high: None,
            });
            r.ap50 = Some(ap50);
        }
        v
    };
    let no = Goal::default();
    let budget = Goal {
        speed_budget_ms: Some(1000.0),
        ..Goal::default()
    };
    let grade = Goal {
        optimize_for: Optimize::Grade,
        ..Goal::default()
    };
    let youden = Goal {
        optimize_for: Optimize::Threshold(Objective::Youden),
        ..Goal::default()
    };
    let roc = Goal {
        optimize_for: Optimize::RocAuc,
        ..Goal::default()
    };
    let few = |unit, empty| Some(super::assess::TooFew { unit, empty });
    let (days, images) = (few("camera days", false), few("images", false));
    let mut wrong = Vec::new();
    for (rows, goal, too_few, want) in [
        // Every row meets the goal.
        (rows(&[Ok]), &no, None, "a on cpu has the best F1."),
        (
            rows(&[Ok; 3]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse.",
        ),
        (
            rows(&[Ok; 3]),
            &budget,
            None,
            "a on cpu has the best F1 within budget; every other combo is clearly worse.",
        ),
        (
            ties(rows(&[Ok; 3]), &[2]),
            &no,
            None,
            "a on cpu has the best F1; c on cpu is not clearly different.",
        ),
        (
            low(ties(rows(&[Ok; 3]), &[1, 2])),
            &budget,
            None,
            "a on cpu has the best F1 within budget; b on gpu, c on cpu are not clearly different \
             (low confidence).",
        ),
        // Too few camera days.
        (
            low(rows(&[Ok; 3])),
            &no,
            days,
            "a on cpu has the best F1 so far; too few camera days with labelled objects to tell \
             it from the others (low confidence).",
        ),
        (
            low(rows(&[Ok; 3])),
            &budget,
            images,
            "a on cpu has the best F1 so far within budget; too few images with labelled objects \
             to tell it from the others (low confidence).",
        ),
        (
            low(rows(&[Ok])),
            &no,
            days,
            "a on cpu has the best F1 (low confidence: too few camera days with labelled \
             objects).",
        ),
        (
            low(rows(&[Ok])),
            &no,
            few("camera days", true),
            "a on cpu has the best F1 (low confidence: too few camera days with empty frames).",
        ),
        (
            low(rows(&[Ok; 2])),
            &no,
            few("images", true),
            "a on cpu has the best F1 so far; too few images without an object to tell it from \
             the others (low confidence).",
        ),
        (
            low(rows(&[Ok])),
            &budget,
            None,
            "a on cpu has the best F1 within budget (low confidence).",
        ),
        // Rows left out: whom the best is the best of.
        (
            rows(&[Ok, Ok, TooSlow]),
            &budget,
            None,
            "a on cpu has the best F1 of the combos that are within budget; every other one of \
             them is clearly worse.",
        ),
        (
            refuses(rows(&[Ok, Ok, TooSlow, TooSlow]), 3),
            &budget,
            None,
            "a on cpu has the best F1 of the combos that are not too slow; every other one of \
             them is clearly worse.",
        ),
        (
            refuses(rows(&[Ok, TooSlow]), 1),
            &no,
            None,
            "a on cpu has the best F1 of the combos that are not too slow.",
        ),
        (
            ties(rows(&[Ok, Ok, Unmet]), &[1]),
            &budget,
            None,
            "a on cpu has the best F1 of the combos that meet the target; b on gpu is not clearly \
             different.",
        ),
        (
            rows(&[Ok, Ok, Unfair]),
            &no,
            None,
            "a on cpu has the best F1 of the combos that can be judged fairly; every other one of \
             them is clearly worse.",
        ),
        (
            low(rows(&[Ok, Ok, TooSlow, Unfair])),
            &budget,
            days,
            "a on cpu has the best F1 so far of the combos that are within budget and can be \
             judged fairly; too few camera days with labelled objects to tell it from the others \
             (low confidence).",
        ),
        (
            low(rows(&[Ok, TooSlow, Unmet, Unfair])),
            &budget,
            images,
            "a on cpu has the best F1 of the combos that are within budget, meet the target and \
             can be judged fairly (low confidence: too few images with labelled objects).",
        ),
        // Not every combo had a burst test.
        (
            burst_on(rows(&[Ok; 3]), &[0, 1]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse. 1 of 3 combos was not \
             burst-tested (timed one image at a time only).",
        ),
        (
            burst_on(rows(&[Ok; 3]), &[0]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse. 2 of 3 combos were not \
             burst-tested (timed one image at a time only).",
        ),
        (
            burst_on(rows(&[Ok; 3]), &[1, 2]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse. 1 of 3 combos was not \
             burst-tested (timed one image at a time only): the best one.",
        ),
        (
            burst_on(rows(&[Ok; 3]), &[1]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse. 2 of 3 combos were not \
             burst-tested (timed one image at a time only), the best one among them.",
        ),
        // None scores above 0: none is the best, and the burst's sentence names none either.
        (
            scores(ties(rows(&[Ok; 3]), &[1, 2]), &[(0.0, 0.0); 3]),
            &no,
            None,
            "No combo scores above 0.00 for F1 on these frames, so none is the best.",
        ),
        (
            burst_on(scores(rows(&[Ok; 3]), &[(0.0, 0.0); 3]), &[1, 2]),
            &no,
            None,
            "No combo scores above 0.00 for F1 on these frames, so none is the best. 1 of 3 combos \
             was not burst-tested (timed one image at a time only).",
        ),
        (
            low(scores(rows(&[Ok; 2]), &[(0.0, 0.0); 2])),
            &no,
            days,
            "No combo scores above 0.00 for F1 on these frames, so none is the best (low \
             confidence: too few camera days with labelled objects).",
        ),
        (
            scores(
                rows(&[Ok, Ok, TooSlow]),
                &[(0.0, 0.0), (0.0, 0.0), (0.8, 0.8)],
            ),
            &budget,
            None,
            "None of the combos that are within budget scores above 0.00 for F1 on these frames, so \
             none is the best.",
        ),
        (
            scores(rows(&[Ok; 2]), &[(0.0, 0.5), (-0.2, 0.4)]),
            &youden,
            None,
            "No combo scores above 0.00 for Youden's J on these frames, so none is the best.",
        ),
        // One half is a ROC AUC of nothing found.
        (
            scores(rows(&[Ok; 2]), &[(0.5, 0.0), (0.45, 0.1)]),
            &roc,
            None,
            "No combo does better than guessing on these frames (a ROC AUC above 0.50), so none is \
             the best.",
        ),
        (
            scores(rows(&[Ok, TooSlow]), &[(0.5, 0.0), (0.9, 0.8)]),
            &roc,
            None,
            "None of the combos that are not too slow does better than guessing on these frames (a \
             ROC AUC above 0.50), so none is the best.",
        ),
        (
            scores(rows(&[Ok; 2]), &[(0.51, 0.0), (0.5, 0.0)]),
            &roc,
            None,
            "a on cpu has the best ROC AUC; every other combo is clearly worse.",
        ),
        // Little is not nothing.
        (
            scores(rows(&[Ok; 2]), &[(0.004, 0.0), (0.0, 0.0)]),
            &no,
            None,
            "a on cpu has the best F1; every other combo is clearly worse.",
        ),
        // A Grade counts speed too: it is the speed's alone where nothing is found.
        (
            scores(rows(&[Ok; 2]), &[(1.6, 0.0), (0.4, 0.0)]),
            &grade,
            None,
            "No combo scores above 0.00 for AP50 on these frames, so none is the best.",
        ),
        (
            scores(rows(&[Ok; 2]), &[(1.6, 0.0), (1.2, 0.6)]),
            &grade,
            None,
            "a on cpu has the best Grade; every other combo is clearly worse.",
        ),
        (
            scores(rows(&[Ok; 2]), &[(0.0, 0.2), (0.0, 0.1)]),
            &grade,
            None,
            "No combo has a Grade above F on these frames, so none is the best.",
        ),
        // Nothing meets the goal: every row counts once.
        (rows(&[]), &no, None, "No combo is scored on these frames."),
        (
            rows(&[Unfair; 2]),
            &no,
            None,
            "Nothing meets the goal (F1): none can be judged fairly on these frames.",
        ),
        (
            rows(&[Unmet, Unfair]),
            &no,
            None,
            "Nothing meets the goal (F1): 1 misses the target on its 95% bound, 1 cannot be judged \
             fairly on these frames.",
        ),
        (
            refuses(rows(&[TooSlow, TooSlow, Unmet, Unfair]), 0),
            &budget,
            None,
            "Nothing meets the goal (F1 \u{b7} budget 1 s): 1 misses the target on its 95% bound, \
             1 refused over 5% of the burst requests, 1 is over the speed budget, 1 cannot be \
             judged fairly on these frames.",
        ),
        (
            burst_on(rows(&[TooSlow, TooSlow]), &[1]),
            &budget,
            None,
            "Nothing meets the goal (F1 \u{b7} budget 1 s): 2 are over the speed budget. 1 of 2 \
             combos was not burst-tested (timed one image at a time only).",
        ),
    ] {
        let h = compare::headline(&rows, goal, too_few, false);
        if h != want {
            wrong.push(format!("{h}\n  not {want}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// "Nothing meets the goal" counts a row once, under what keeps it out: without a labelled object
/// no combo can be judged, whatever its speed.
#[test]
fn nothing_meets_the_goal_says_what_keeps_each_row_out() {
    let mut w = World::new(10, 10).objects_on(0);
    w.burst(0, 0, Some(burst(96, 48, 30.0)));
    let goal = Goal {
        speed_budget_ms: Some(200.0),
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    assert!(
        v.headline.contains(
            ": no labelled object of the counted classes on these frames. 2 of 3 combos were not"
        ),
        "{}",
        v.headline
    );
    // The note under the table states the same reason; it does not guess.
    let note =
        "No combo has a figure for F1 on these frames: no labelled object of the counted classes."
            .to_string();
    assert!(v.notes.contains(&note), "{:?}", v.notes);
    // No class of the goal is scored here: not for want of labelled objects.
    let mut other = goal.clone();
    other.classes = vec!["dog".into()];
    let v = w.compare(&other, None);
    assert!(
        v.headline
            .contains(": none can be judged fairly on these frames."),
        "{}",
        v.headline
    );
    // One over the budget, two refuse.
    let mut w = World::new(10, 10);
    w.burst(0, 0, Some(burst(96, 48, 30.0)));
    w.burst(0, 1, Some(burst(96, 48, 30.0)));
    let goal = Goal {
        speed_budget_ms: Some(20.0),
        ..Goal::default()
    };
    let v = w.compare(&goal, None);
    assert!(
        v.headline
            .contains(": 2 refused over 5% of the burst requests, 1 is over the speed budget."),
        "{}",
        v.headline
    );
}
