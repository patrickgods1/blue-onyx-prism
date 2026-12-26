//! The report's thresholds at their boundaries and the disk refusal, on synthetic plans.

use super::*;
use crate::training::dataset::{Frame, Options, SplitHint, YoloBox, plan};

fn cat() -> YoloBox {
    YoloBox {
        class: "cat".into(),
        cx: 0.5,
        cy: 0.5,
        w: 0.2,
        h: 0.2,
    }
}

fn frame(name: &str, scene: &str, boxes: Vec<YoloBox>, split: SplitHint) -> Frame {
    let mut parts = name.split('.');
    let _ = parts.next();
    let camera = parts.next().unwrap_or("c").to_string();
    let day = parts.next().unwrap_or("d").to_string();
    Frame {
        image: PathBuf::from("/export/images").join(format!("{name}.jpg")),
        boxes,
        ignore: Vec::new(),
        floor_regions: Vec::new(),
        scene: Some(scene.into()),
        camera,
        day,
        split,
        hard_negative: false,
        human_rejected: false,
        bulk_accepted: false,
        random_pick: false,
        size: Some((64, 48)),
        parked: Vec::new(),
    }
}

fn source(frames: Vec<Frame>) -> Source {
    Source {
        dir: PathBuf::from("/export"),
        public: None,
        classes: vec!["cat".into()],
        frames,
        warnings: Vec::new(),
        notes_known: true,
        size_floor: None,
    }
}

/// `train` training frames with a cat of `scene` and `held` held-out ones.
fn export(train: usize, held: usize, scene: &str) -> Source {
    let mut v = Vec::new();
    for i in 0..train {
        let name = format!("{scene}.cam{}.2026-10-0{}.f{i}", i % 4, i % 3 + 1);
        v.push(frame(&name, scene, vec![cat()], SplitHint::Train));
    }
    for i in 0..held {
        let name = format!("{scene}.held.2026-11-01.h{i}");
        v.push(frame(&name, scene, vec![cat()], SplitHint::Heldout));
    }
    source(v)
}

fn opts() -> Options {
    Options {
        min_valid: 0,
        val_share: 0.0,
        ..Options::default()
    }
}

fn says(warnings: &[String], text: &str) -> bool {
    warnings.iter().any(|w| w.contains(text))
}

#[test]
fn few_boxes_of_a_class_warn_under_the_threshold_only() {
    let sources = [export(MIN_CLASS_BOXES, 20, "day")];
    let p = planned(&sources, &opts()).unwrap();
    let at = |boxes: usize| {
        let mut p = p.clone();
        p.stats.train_boxes.insert("cat".into(), boxes);
        advice(&p, &sources)
    };
    assert!(says(
        &at(MIN_CLASS_BOXES - 1),
        "Only 49 training box(es) of 'cat'"
    ));
    assert!(says(&at(MIN_CLASS_BOXES - 1), "Review more frames with it"));
    assert!(!says(&at(MIN_CLASS_BOXES), "training box(es)"));
    // No box at all is the plan's own warning, not a second one.
    assert!(!says(&at(0), "training box(es)"));
}

#[test]
fn few_held_out_frames_warn_none_refuse() {
    let sources = [export(60, MIN_HELDOUT_FRAMES, "day")];
    let p = planned(&sources, &opts()).unwrap();
    assert_eq!(p.heldout.len(), MIN_HELDOUT_FRAMES);
    assert!(!says(&p.warnings, "held-out frame(s)"));
    assert!(refusals(&p, &sources, &opts()).is_empty());

    let sources = [export(60, MIN_HELDOUT_FRAMES - 1, "day")];
    let p = planned(&sources, &opts()).unwrap();
    assert_eq!(p.heldout.len(), MIN_HELDOUT_FRAMES - 1);
    assert!(
        says(&p.warnings, "Only 9 held-out frame(s)"),
        "{:?}",
        p.warnings
    );
    assert!(
        refusals(&p, &sources, &opts()).is_empty(),
        "a warning, no refusal"
    );

    // Empty: refused with the next action.
    let mut p2 = p.clone();
    p2.heldout.clear();
    let r = refusals(&p2, &sources, &opts());
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(
        r[0].contains("review more frames and export again"),
        "{r:?}"
    );
    assert!(check_plan(&p2, &sources, &opts()).is_err());
    // training.heldout_share 0 opts out: a warning stays, no refusal.
    let none = Options {
        heldout_share: 0.0,
        ..opts()
    };
    assert!(refusals(&p2, &sources, &none).is_empty());
}

#[test]
fn a_rare_scene_names_the_way_out() {
    let mut s = export(60, 12, "day");
    let night = export(12, 0, "night");
    s.frames.extend(night.frames);
    let sources = [s];
    let p = planned(&sources, &opts()).unwrap();
    assert!(
        says(
            &p.warnings,
            "night frame(s): review more, or train day only."
        ),
        "{:?}",
        p.warnings
    );
    // At the threshold, nothing.
    let at = |night: usize| {
        let mut s = export(60, 0, "day");
        s.frames.extend(export(night, 0, "night").frames);
        let p = Plan {
            classes: vec!["cat".into()],
            train: (0..s.frames.len()).map(|i| ((0, i), 1)).collect(),
            heldout: vec![(0, 0); MIN_HELDOUT_FRAMES],
            ..Plan::default()
        };
        advice(&p, &[s])
    };
    assert!(!says(&at(MIN_SCENE_FRAMES), "night frame(s)"));
    assert!(says(&at(MIN_SCENE_FRAMES - 1), "Only 49 night frame(s)"));
    // A night model has no other scene to suggest.
    let sources = [export(12, 12, "night")];
    let p = planned(&sources, &opts()).unwrap();
    assert!(
        says(
            &p.warnings,
            "night frame(s) to train on: review more of them."
        ),
        "{:?}",
        p.warnings
    );
}

#[test]
fn the_report_counts_splits_scenes_and_the_bulk_share() {
    let mut s = export(60, 10, "day");
    for f in s.frames.iter_mut().take(6) {
        f.bulk_accepted = true;
    }
    s.frames.push(frame(
        "night.cam9.2026-10-05.e1",
        "night",
        Vec::new(),
        SplitHint::Train,
    ));
    let sources = [s];
    let o = opts();
    let p = planned(&sources, &o).unwrap();
    let r = report(&p, &sources, &o, Some(7));
    assert_eq!(r.train_frames, p.train.len());
    assert_eq!(r.heldout_frames, 10);
    assert_eq!(r.classes.len(), 1);
    assert_eq!(r.classes[0].train + r.classes[0].valid, 60);
    assert_eq!(r.classes[0].heldout, 10);
    assert_eq!(r.classes[0].by_scene.day, r.classes[0].train);
    assert_eq!(r.scenes.day + r.scenes.night, r.train_frames);
    assert_eq!(r.bulk_accepted, Some(6));
    assert_eq!(r.own_frames, r.train_frames + r.valid_frames);
    assert!(r.notes.iter().any(|n| n.contains("6 of ")), "{:?}", r.notes);
    assert!(
        r.notes
            .iter()
            .any(|n| n.contains("7 frame(s) in the folder"))
    );
    assert!(text(&r).contains("cat: "), "{}", text(&r));
    // An export of an older version: said so, no number.
    let mut old = sources[0].clone();
    old.notes_known = false;
    let sources = [old];
    let r = report(&p, &sources, &o, None);
    assert_eq!(r.bulk_accepted, None);
    assert!(
        r.notes.iter().any(|n| n.contains("not known")),
        "{:?}",
        r.notes
    );
}

/// A camera day the exports disagree about: counted in the report and its text, and named in the
/// warnings of the plan the page and `train prepare --dry-run` show.
#[test]
fn a_disputed_camera_day_is_counted_and_named() {
    let mut a = export(60, 20, "day");
    a.dir = "/exports/new".into();
    let mut b = source(
        (0..7)
            .map(|i| {
                let name = format!("day.held.2026-11-01.b{i}");
                frame(&name, "day", vec![cat()], SplitHint::Train)
            })
            .collect(),
    );
    b.dir = "/exports/old".into();
    let s = [a, b];
    let p = planned(&s, &opts()).unwrap();
    let r = report(&p, &s, &opts(), None);
    assert_eq!((r.disputed_moved, r.heldout_frames), (7, 27));
    assert_eq!(serde_json::to_value(&r).unwrap()["disputed_moved"], 7);
    let line = "left out: 7 frames of 1 camera day the exports disagree about (used for testing \
                only)\n";
    assert!(text(&r).contains(line), "{}", text(&r));
    assert_eq!(serde_json::to_value(&r).unwrap()["disputed_days"], 1);
    // One frame, two days.
    let mut one = r.clone();
    one.disputed_moved = 1;
    assert!(text(&one).contains("left out: 1 frame of 1 camera day the"));
    let mut later = s.clone();
    for (x, tag) in later.iter_mut().zip(["n", "o"]) {
        let split = if tag == "n" {
            SplitHint::Heldout
        } else {
            SplitHint::Train
        };
        let name = format!("day.held.2026-11-02.{tag}");
        x.frames.push(frame(&name, "day", vec![cat()], split));
    }
    let p2 = planned(&later, &opts()).unwrap();
    let t2 = text(&report(&p2, &later, &opts(), None));
    assert!(
        t2.contains("left out: 8 frames of 2 camera days the"),
        "{t2}"
    );
    assert!(
        says(
            &r.warnings,
            "held/2026-11-01 (for testing in /exports/new, for training in /exports/old)"
        ),
        "{:?}",
        r.warnings
    );
    let dry = crate::training::cli::dry_run_text(&p, &s, &opts().balance);
    assert!(
        dry.contains("disagree about them: held/2026-11-01"),
        "{dry}"
    );
    // No dispute: no line.
    let s = [s[0].clone()];
    let p = planned(&s, &opts()).unwrap();
    assert!(!text(&report(&p, &s, &opts(), None)).contains("disagree"));
}

/// What the read of an export warned about was shown only once the run had written its dataset.
#[test]
fn the_reads_warnings_are_in_the_preview_once() {
    let mut a = export(60, 20, "day");
    a.warnings = vec!["heldout.txt names an image that is not there".into()];
    // The same folder ticked twice.
    let s = [a.clone(), a];
    let p = planned(&s, &opts()).unwrap();
    let said = |w: &str| w.contains("names an image that is not there");
    assert!(
        !p.warnings.iter().any(|w| said(w)),
        "the plan stays as it is"
    );
    let r = report(&p, &s, &opts(), None);
    assert_eq!(r.warnings.iter().filter(|w| said(w)).count(), 1);
    assert!(p.warnings.iter().all(|w| r.warnings.contains(w)));
    let dry = crate::training::cli::dry_run_text(&p, &s, &opts().balance) + &text(&r);
    assert_eq!(dry.lines().filter(|l| said(l)).count(), 1, "{dry}");
}

/// The pre-flight says when the memory commit check would refuse a run started now (the dev box:
/// 5 GB free, no growth on C:), with the checkbox's words, and is silent when it fits.
#[test]
fn the_preflight_shows_a_memory_refusal_with_the_override() {
    use crate::training::commit::tests::{headroom, this_box};
    use crate::training::job::Workers;
    let sources = [export(60, 10, "day")];
    let o = opts();
    let p = planned(&sources, &o).unwrap();
    let mut r = report(&p, &sources, &o, None);
    assert_eq!(r.memory, None);
    assert!(!text(&r).contains("memory:"), "{}", text(&r));
    let recipes = [
        TrainRecipe::new(catalog::TrainFamily::Rfdetr, "nano").unwrap(),
        TrainRecipe::new(catalog::TrainFamily::Yolo26, "n").unwrap(),
    ];
    r.memory = memory(&recipes, Workers::Auto, Some(&this_box()));
    let m = r.memory.clone().unwrap();
    assert!(
        m.refusal
            .starts_with("this training run needs about 9.0 GB of memory commit"),
        "{}",
        m.refusal
    );
    assert_eq!(
        m.override_label,
        "Start anyway: this job may grow the paging file into the last 16 GB of C:"
    );
    let t = text(&r);
    assert!(
        t.contains(&format!(
            "memory: a run would be refused if it started now: {} (--ignore-memory-check starts \
             it anyway)",
            m.refusal
        )),
        "{t}"
    );
    // Forced workers: the largest need of the ticked models (Ultralytics, 3 loaders).
    let forced = memory(&recipes, Workers::Fixed(1), Some(&this_box())).unwrap();
    assert!(
        forced.refusal.contains("1 data loader worker 4.1 GB"),
        "{}",
        forced.refusal
    );
    // Room on C:, no reading, no model: nothing.
    let roomy = headroom(
        &[r"c:\pagefile.sys 2935 24576"],
        23.65,
        5.05,
        &[(r"C:\", 34.2)],
    );
    assert_eq!(memory(&recipes, Workers::Auto, Some(&roomy)), None);
    assert_eq!(memory(&recipes, Workers::Auto, None), None);
    assert_eq!(memory(&[], Workers::Auto, Some(&this_box())), None);
    // Serialized: the key only when set.
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["memory"]["override_label"], m.override_label);
    r.memory = None;
    assert!(serde_json::to_value(&r).unwrap().get("memory").is_none());
}

#[test]
fn a_negative_counts_as_hard_when_confirmed_or_rejected_on() {
    let mut s = export(60, 10, "day");
    for (i, (confirmed, rejected)) in [(true, false), (false, true), (false, false)]
        .into_iter()
        .enumerate()
    {
        let mut f = frame(
            &format!("day.cam0.2026-10-01.n{i}"),
            "day",
            Vec::new(),
            SplitHint::Train,
        );
        f.hard_negative = confirmed;
        f.human_rejected = rejected;
        s.frames.push(f);
    }
    let sources = [s];
    let p = plan(&sources, &opts()).unwrap();
    let in_train = |keep: fn(&Frame) -> bool| {
        p.train
            .iter()
            .filter(|((_, i), _)| {
                let f = &sources[0].frames[*i];
                f.boxes.is_empty() && keep(f)
            })
            .count()
    };
    assert_eq!(p.stats.train_negatives, in_train(|_| true));
    assert_eq!(
        p.stats.hard_negatives,
        in_train(|f| f.hard_negative || f.human_rejected)
    );
    assert!(p.stats.train_negatives >= 2);
}

const GB: u64 = 1 << 30;

fn need(dir: &str, bytes: u64) -> VolumeNeed {
    VolumeNeed {
        dir: PathBuf::from(dir),
        bytes,
        advice: TRAINING_ADVICE,
    }
}

#[test]
fn the_disk_refusal_is_exact_at_the_margin_and_names_the_numbers() {
    // 100 GB volume: it keeps 5 GB free.
    let s = Space {
        available: 20 * GB,
        total: 100 * GB,
    };
    assert_eq!(s.margin(), 5 * GB);
    assert_eq!(refusal(&[(need("/t", 15 * GB), Some(s))]), None);
    let m = refusal(&[(need("/t", 15 * GB + 1), Some(s))]).unwrap();
    assert!(m.contains("Not enough disk space"), "{m}");
    assert!(m.contains("16.1 GB under /t"), "{m}");
    assert!(m.contains("21.5 GB is free"), "{m}");
    assert!(m.contains("Training folder"), "{m}");
    // Space unknown: no refusal.
    assert_eq!(refusal(&[(need("/t", u64::MAX), None)]), None);
    // Two short volumes: both named.
    let m = refusal(&[
        (need("/a", 99 * GB), Some(s)),
        (need("/b", 99 * GB), Some(s)),
    ])
    .unwrap();
    assert!(m.contains("/a") && m.contains("/b"), "{m}");
    let line = disk_line(&need("/t", GB), Some(s));
    assert_eq!(line.text, "about 1.1 GB needed under /t, 21.5 GB free");
    assert_eq!(line.keep, Some(5 * GB));
}

#[test]
fn a_real_volume_refuses_what_cannot_fit_and_needs_add_up() {
    let dir = std::env::temp_dir();
    REAL_DISK.with(|r| r.set(true));
    let e = check_disk(vec![VolumeNeed {
        dir: dir.clone(),
        bytes: u64::MAX / 2,
        advice: TOOLS_ADVICE,
    }])
    .unwrap_err()
    .to_string();
    assert!(e.contains("Not enough disk space"), "{e}");
    assert!(
        check_disk(vec![VolumeNeed {
            dir: dir.clone(),
            bytes: 0,
            advice: TOOLS_ADVICE,
        }])
        .is_ok()
    );
    let merged = combine(vec![
        VolumeNeed {
            dir: dir.clone(),
            bytes: 5,
            advice: TOOLS_ADVICE,
        },
        VolumeNeed {
            dir: dir.join("not-there-yet"),
            bytes: 7,
            advice: MODELS_ADVICE,
        },
    ]);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].bytes, 12);
}

#[test]
fn frames_that_cannot_be_linked_count_as_copies() {
    let root = std::env::temp_dir().join(format!("bop-preflight-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(root.join("images")).unwrap();
    let img = root.join("images/day.a.2026-10-01.x.jpg");
    std::fs::write(&img, vec![0u8; 1000]).unwrap();
    let mut f = frame("day.a.2026-10-01.x", "day", vec![cat()], SplitHint::Train);
    f.image = img.clone();
    let mut s = source(vec![f]);
    s.dir = root.clone();
    let sources = [s];
    let p = Plan {
        classes: vec!["cat".into()],
        train: vec![((0, 0), 1)],
        ..Plan::default()
    };
    // Same volume, hard links work: nothing to copy, and the probe, made in the training
    // folder's `runs` (where the storage sweep looks), left nothing behind.
    assert_eq!(copied_bytes(&p, &sources, &root.join("run")), 0);
    let mut names: Vec<String> = std::fs::read_dir(&root)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    assert_eq!(names, ["images", LINK_PROBE_DIR]);
    assert_eq!(
        std::fs::read_dir(root.join(LINK_PROBE_DIR))
            .unwrap()
            .count(),
        0
    );
    // The base weights set the rest of the need.
    let recipe = TrainRecipe::new(crate::resources::catalog::TrainFamily::Yolo26, "n").unwrap();
    let n = run_needs(&p, &sources, &recipe, &root.join("run"), &root.join("m")).unwrap();
    let w = recipe.base().unwrap().size();
    assert_eq!(n[0].bytes, LABEL_BYTES_PER_FRAME + WORK_WEIGHT_FACTOR * w);
    assert_eq!(n[1].bytes, w);
    let _ = std::fs::remove_dir_all(&root);
}

/// The probe goes where the storage sweep looks: `<training dir>/runs`, named with the sweep's
/// prefix, and is removed. A training folder that is not there gets no `runs` made under it.
#[test]
fn link_probes_are_made_where_the_sweep_clears_them() {
    let root = std::env::temp_dir().join(format!("bop-probe-{}", uuid::Uuid::new_v4()));
    let training = root.join("training");
    std::fs::create_dir_all(&training).unwrap();
    let img = root.join("a.jpg");
    std::fs::write(&img, b"x").unwrap();
    let run = training.join("20261123-1");
    assert_eq!(probe_dir(&run), Some(training.join(LINK_PROBE_DIR)));
    assert!(training.join(LINK_PROBE_DIR).is_dir());
    assert!(hard_links_work(&img, &run, &training.join(LINK_PROBE_DIR)));
    assert_eq!(
        std::fs::read_dir(training.join(LINK_PROBE_DIR))
            .unwrap()
            .count(),
        0
    );
    // No training folder: nothing made, the nearest existing folder as before.
    let gone = root.join("unplugged/training");
    assert_eq!(probe_dir(&gone.join("r")), Some(root.clone()));
    assert!(!gone.exists());
    let probe = probe_path(&training.join(LINK_PROBE_DIR));
    assert_eq!(
        probe.parent(),
        Some(training.join(LINK_PROBE_DIR).as_path())
    );
    let name = probe.file_name().unwrap().to_string_lossy().into_owned();
    assert!(
        name.starts_with(crate::storage::sweep::LINK_PROBE_PREFIX),
        "{name}"
    );
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_gpu_need_is_the_train_tabs_estimate() {
    use crate::backend::detect::ComputeCapability;
    use crate::resources::export::train::TrainLane;
    let cuda = Accelerator::Cuda {
        ordinal: 0,
        name: "NVIDIA GeForce GTX 1070 Ti".into(),
        compute_capability: ComputeCapability::new(6, 1),
        vram_mb: 8192,
        lane: TrainLane::Cu126,
    };
    let mut recipe = TrainRecipe::new(crate::resources::catalog::TrainFamily::Yolo26, "n").unwrap();
    recipe.batch = 16;
    recipe.imgsz = 640;
    let need = gpu_need(&recipe, &cuda).unwrap();
    let est = crate::training::estimate::estimate(recipe.family, "n", 640, 16, 1, 1, cuda.target())
        .unwrap();
    assert_eq!(need.need_mb, est.vram_mb);
    assert_eq!(need.what, "this training run");
    assert!(
        need.detail.starts_with("YOLO26 n at batch 16 and 640 px"),
        "{}",
        need.detail
    );
    // A larger batch needs more.
    recipe.batch = 32;
    assert!(gpu_need(&recipe, &cuda).unwrap().need_mb > need.need_mb);
    // Apple silicon: unified memory, no warning whatever the estimate.
    let mps = Accelerator::Mps {
        name: "Apple M1".into(),
        memory_mb: 1,
    };
    assert_eq!(gpu_warning(&recipe, &mps), None);
    // CUDA device 99 is on no adapter here: no reading, no warning.
    let far = Accelerator::Cuda {
        ordinal: 99,
        name: "far".into(),
        compute_capability: ComputeCapability::new(6, 1),
        vram_mb: 8192,
        lane: TrainLane::Cu126,
    };
    assert_eq!(gpu_warning(&recipe, &far), None);
}

#[test]
fn frames_over_the_static_cap_are_named_with_their_largest_spot() {
    // One camera with a car parked at one place on 45 frames over 3 days, and cars passing.
    let car = || YoloBox {
        class: "car".into(),
        ..cat()
    };
    let mut v = Vec::new();
    for i in 0..45 {
        let name = format!("day.patio.2026-10-0{}.f{i}", i % 3 + 1);
        v.push(frame(&name, "day", vec![car()], SplitHint::Train));
    }
    for i in 0..10 {
        let name = format!("day.patio.2026-10-0{}.g{i}", i % 3 + 1);
        let passing = YoloBox {
            cx: 0.1 + i as f32 * 0.08,
            cy: 0.2,
            w: 0.05,
            h: 0.1,
            ..car()
        };
        v.push(frame(&name, "day", vec![passing], SplitHint::Train));
    }
    for i in 0..12 {
        let name = format!("day.held.2026-11-01.h{i}");
        v.push(frame(&name, "day", vec![car()], SplitHint::Heldout));
    }
    let sources = [Source {
        classes: vec!["car".into()],
        ..source(v)
    }];
    let p = planned(&sources, &opts()).unwrap();
    assert_eq!(p.stats.static_capped, 25, "{:?}", p.stats);
    let r = report(&p, &sources, &opts(), None);
    assert_eq!((r.static_capped, r.static_spots), (25, 1));
    let t = text(&r);
    assert!(
        t.contains(
            "left out: 25 frame(s) showing nothing but parked objects, over the cap per static spot"
        ),
        "{t}"
    );
    assert!(
        t.contains("a car on camera patio (45 frames, 20 kept)"),
        "{t}"
    );
    // Few car boxes are left to train on: the warning names the cap and how to turn it off.
    let few = p
        .warnings
        .iter()
        .find(|w| w.starts_with("Only ") && w.contains("'car'"))
        .unwrap_or_else(|| panic!("{:?}", p.warnings));
    assert!(
        few.contains(
            "the static cap left out 25 box(es) of it on frames showing nothing but parked"
        ),
        "{few}"
    );
    assert!(few.contains("training.static_cap to 0"), "{few}");
    assert_eq!(p.stats.static_capped_boxes.get("car"), Some(&25));
    assert!(!r.notes.iter().any(|n| n.contains("no class of this run")));
    // The cars renamed into a merged class of their own: no spot can form, one note says so.
    let merged = Options {
        rename: [("car".to_string(), "vehicle".to_string())].into(),
        ..opts()
    };
    let p = planned(&sources, &merged).unwrap();
    assert_eq!((p.stats.static_capped, p.stats.static_spots), (0, 0));
    let r = report(&p, &sources, &merged, None);
    let idle: Vec<&String> = r
        .notes
        .iter()
        .filter(|n| n.contains("no class of this run (vehicle)"))
        .collect();
    assert_eq!(idle.len(), 1, "{:?}", r.notes);
    let off = Options {
        static_cap: None,
        ..merged
    };
    let p = planned(&sources, &off).unwrap();
    let r = report(&p, &sources, &off, None);
    assert!(!r.notes.iter().any(|n| n.contains("no class of this run")));
    // The same frames with a cat: animals never form a spot, nothing is capped.
    let cats = [source(
        sources[0]
            .frames
            .iter()
            .cloned()
            .map(|mut f| {
                f.boxes.iter_mut().for_each(|b| b.class = "cat".into());
                f
            })
            .collect(),
    )];
    let p = planned(&cats, &opts()).unwrap();
    assert_eq!((p.stats.static_capped, p.stats.static_spots), (0, 0));
    // Off: no line, no note.
    let off = Options {
        static_cap: None,
        ..opts()
    };
    let p = planned(&sources, &off).unwrap();
    let t = text(&report(&p, &sources, &off, None));
    assert!(!t.contains("static spot"), "{t}");
}

#[test]
fn the_report_says_what_became_of_frames_with_ignore_regions() {
    let mut s = export(60, 12, "day");
    // Two training frames with a cat and a tiny unlabelled dog, one with the dog alone.
    for i in [0, 1, 2] {
        s.frames[i].ignore.push(YoloBox {
            class: "dog".into(),
            cx: 0.9,
            cy: 0.9,
            w: 0.01,
            h: 0.01,
        });
    }
    s.frames[2].boxes.clear();
    let sources = [s];
    let o = opts();
    let p = planned(&sources, &o).unwrap();
    let r = report(&p, &sources, &o, None);
    assert_eq!(r.ignore_mode, dataset::IgnoreMode::Background);
    assert_eq!(r.ignore_only, 1);
    assert_eq!(r.ignore_kept + r.ignore_valid_day, 2, "{r:?}");
    assert_eq!(r.ignore_frames, r.ignore_only + r.ignore_valid_day);
    let t = text(&r);
    assert!(
        t.contains("left out: 1 frame(s) with nothing but unsure or too-small objects"),
        "{t}"
    );
    if r.ignore_kept > 0 {
        assert_eq!(r.ignore_boxes_background.get("dog"), Some(&r.ignore_kept));
        assert!(
            t.contains("trained with an unsure or too-small object as background"),
            "{t}"
        );
    }
    assert!(!t.contains("with unsure or too-small boxes"), "{t}");
    // Leaving every such frame out, as earlier versions did.
    let drop = Options {
        ignore: dataset::IgnoreMode::DropFrame,
        ..opts()
    };
    let p = planned(&sources, &drop).unwrap();
    let r = report(&p, &sources, &drop, None);
    assert_eq!((r.ignore_frames, r.ignore_kept, r.ignore_only), (3, 0, 0));
    let t = text(&r);
    assert!(
        t.contains("left out: 3 frame(s) with unsure or too-small boxes"),
        "{t}"
    );
    assert!(!t.contains("as background"), "{t}");
    let v = serde_json::to_value(&r).unwrap();
    assert_eq!(v["ignore_mode"], "drop-frame");
}
