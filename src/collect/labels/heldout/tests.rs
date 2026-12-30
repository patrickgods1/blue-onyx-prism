//! The camera days held out for good: the pure decision, then the list on disk through real
//! exports of a temporary review folder.

use super::super::export::{
    self, BenchSplit, ExportRequest, Format, Split, SplitConfig, assign_splits,
};
use super::super::{BoxState, LabelBox, LabelFile, Source, Status};
use super::*;
use std::path::PathBuf;

fn g(c: &str, d: &str) -> Group {
    (c.to_string(), d.to_string())
}

/// The hash of a group as a fraction of 2^64 (the default split holds out those under 0.2).
#[allow(clippy::cast_precision_loss, reason = "a fraction of 2^64")]
fn frac(group: &Group) -> f64 {
    group_hash(group) as f64 / 18_446_744_073_709_551_616.0
}

/// `n` days of `camera` in October to December 2026 whose hash `keep` takes, in date order.
fn dates(camera: &str, n: usize, keep: impl Fn(f64) -> bool) -> Vec<Group> {
    let mut out = Vec::new();
    for month in 10..=12 {
        for day in 1..=28 {
            let grp = g(camera, &format!("2026-{month:02}-{day:02}"));
            if keep(frac(&grp)) {
                out.push(grp);
            }
            if out.len() == n {
                return out;
            }
        }
    }
    panic!("not enough dates for {camera}");
}

/// Days the default split trains on.
fn train_days(camera: &str, n: usize) -> Vec<Group> {
    dates(camera, n, |x| x >= f64::from(DEFAULT_HOLDOUT_FRACTION))
}

/// Days the default split holds out.
fn val_days(camera: &str, n: usize) -> Vec<Group> {
    dates(camera, n, |x| x < f64::from(DEFAULT_HOLDOUT_FRACTION))
}

fn set(v: &[Group]) -> BTreeSet<Group> {
    v.iter().cloned().collect()
}

fn by_hash(mut v: Vec<Group>) -> Vec<Group> {
    v.sort_by_key(|x| (group_hash(x), x.clone()));
    v
}

/// [`super::decide`] with a frame of every day that has label files.
fn decide(
    groups: &BTreeSet<Group>,
    cfg: &SplitConfig,
    listed: &BTreeSet<Group>,
    growth: Growth<'_>,
) -> Decision {
    super::decide(groups, groups, cfg, listed, growth)
}

#[test]
fn the_hash_days_are_kept_and_listed() {
    let mut all = val_days("back", 2);
    all.extend(train_days("back", 4));
    all.extend(val_days("drive", 1));
    all.extend(train_days("drive", 5));
    let groups = set(&all);
    let cfg = SplitConfig::default();
    let base = assign_splits(&groups, &cfg);
    let d = decide(
        &groups,
        &cfg,
        &BTreeSet::new(),
        Growth::Unseen(&BTreeSet::new()),
    );
    for (grp, s) in &base {
        if *s == Split::Val {
            assert_eq!(d.splits[grp], Split::Val, "{grp:?}");
            assert!(d.added.contains(&(grp.clone(), Reason::Hash)), "{grp:?}");
        }
    }
    // drive has one hash day: one more, its lowest-hash training day.
    let drive_next = by_hash(train_days("drive", 5))[0].clone();
    assert_eq!(d.splits[&drive_next], Split::Val);
    assert!(
        d.added
            .contains(&(drive_next.clone(), Reason::CameraMinimum))
    );
    assert_eq!(d.added.len(), 4);
    assert!(d.short.is_empty());
    assert!(d.added.is_sorted());
    // The same input, the same answer.
    assert_eq!(
        d,
        decide(
            &groups,
            &cfg,
            &BTreeSet::new(),
            Growth::Unseen(&BTreeSet::new())
        )
    );
}

#[test]
fn a_listed_day_stays_held_out_at_fraction_zero_and_with_named_cameras() {
    let mut all = train_days("back", 3);
    all.extend(train_days("drive", 3));
    let groups = set(&all);
    let listed = set(&all[..1]);
    for cfg in [
        SplitConfig {
            holdout_fraction: 0.0,
            ..SplitConfig::default()
        },
        SplitConfig {
            holdout_cameras: vec!["drive".into()],
            ..SplitConfig::default()
        },
        SplitConfig {
            holdout_days: vec!["2027-01-01".into()],
            ..SplitConfig::default()
        },
        SplitConfig {
            holdout_fraction: 0.5,
            ..SplitConfig::default()
        },
    ] {
        let d = decide(&groups, &cfg, &listed, Growth::Unseen(&BTreeSet::new()));
        assert_eq!(d.splits[&all[0]], Split::Val, "{cfg:?}");
        // Not the default split: nothing added, nobody short.
        assert!(d.added.is_empty(), "{cfg:?}");
        assert!(d.short.is_empty(), "{cfg:?}");
        assert!(!is_default_split(&cfg));
    }
    // Fraction 0 alone: the listed day is all that is held out.
    let zero = SplitConfig {
        holdout_fraction: 0.0,
        ..SplitConfig::default()
    };
    let d = decide(&groups, &zero, &listed, Growth::RunsUnread);
    assert_eq!(
        d.splits.values().filter(|s| **s == Split::Val).count(),
        1,
        "{d:?}"
    );
    assert!(is_default_split(&SplitConfig::default()));
}

#[test]
fn top_ups_take_unseen_days_lowest_hash_first_and_never_the_last_training_day() {
    // nook: five training days, its lowest-hash one seen by a run.
    let nook = by_hash(train_days("nook", 5));
    // alley: two training days, none seen: one may go, the other trains.
    let alley = train_days("alley", 2);
    // porch: three training days, all seen.
    let porch = train_days("porch", 3);
    // back: one held-out day by hash, so the split has one.
    let back = val_days("back", 1);
    // side: one held-out day by hash, two training days, both seen.
    let side_val = val_days("side", 1);
    let side = train_days("side", 2);
    let mut all = nook.clone();
    all.extend(alley.clone());
    all.extend(porch.clone());
    all.extend(back.clone());
    all.extend(side_val.clone());
    all.extend(side.clone());
    let groups = set(&all);
    let mut seen = set(&porch);
    seen.insert(nook[0].clone());
    seen.extend(side.iter().cloned());
    let d = decide(
        &groups,
        &SplitConfig::default(),
        &BTreeSet::new(),
        Growth::Unseen(&seen),
    );
    // nook: the second and third lowest hash, the seen one skipped.
    assert_eq!(d.splits[&nook[0]], Split::Train);
    assert_eq!(d.splits[&nook[1]], Split::Val);
    assert_eq!(d.splits[&nook[2]], Split::Val);
    assert_eq!(d.splits[&nook[3]], Split::Train);
    assert_eq!(d.splits[&nook[4]], Split::Train);
    // alley: one held out, the last training day kept.
    let alley_val: Vec<&Group> = alley
        .iter()
        .filter(|x| d.splits[*x] == Split::Val)
        .collect();
    assert_eq!(alley_val, [&by_hash(alley.clone())[0]]);
    // porch: nothing unseen.
    assert!(porch.iter().all(|x| d.splits[x] == Split::Train));
    let mut want = vec![
        (nook[1].clone(), Reason::CameraMinimum),
        (nook[2].clone(), Reason::CameraMinimum),
        (by_hash(alley.clone())[0].clone(), Reason::CameraMinimum),
        (back[0].clone(), Reason::Hash),
        (side_val[0].clone(), Reason::Hash),
    ];
    want.sort();
    assert_eq!(d.added, want);
    let short: BTreeMap<&str, &Short> = d.short.iter().map(|s| (s.camera.as_str(), s)).collect();
    assert_eq!(short.len(), 4, "{:?}", d.short);
    assert_eq!(short["side"].held, 1);
    assert_eq!(
        short["side"].why,
        "every other reviewed side day was trained on, or may be by a queued run; review a newer day"
    );
    assert_eq!((short["alley"].held, short["alley"].wanted), (1, 2));
    assert_eq!(
        short["alley"].why,
        "its one training day of this export stays in training; review another day of alley"
    );
    assert_eq!(short["porch"].held, 0);
    assert_eq!(
        short["porch"].why,
        "every reviewed porch day was trained on, or may be by a queued run; review a newer day"
    );
    assert_eq!(short["back"].held, 1);
    assert_eq!(
        short["back"].why,
        "only 1 reviewed back day(s), all held out; review more days of back"
    );
}

#[test]
fn without_the_runs_lists_no_day_is_added_for_a_camera() {
    let nook = train_days("nook", 4);
    let back = val_days("back", 1);
    let mut all = nook.clone();
    all.extend(back.clone());
    let groups = set(&all);
    let d = decide(
        &groups,
        &SplitConfig::default(),
        &BTreeSet::new(),
        Growth::RunsUnread,
    );
    assert_eq!(d.added, [(back[0].clone(), Reason::Hash)]);
    assert!(nook.iter().all(|x| d.splits[x] == Split::Train));
    assert_eq!(d.short.len(), 2);
    assert!(
        d.short.iter().all(|s| s.why.starts_with(
            "the list of training runs, their frame lists or the exports a queued run"
        )),
        "{:?}",
        d.short
    );
}

#[test]
fn the_guard_never_moves_a_listed_day_to_train() {
    // Two held-out days by hash: the split's guard trains the higher one. Listed, it stays held
    // out, and the other trains.
    let two = by_hash(val_days("cam", 2));
    let groups = set(&two);
    let cfg = SplitConfig::default();
    assert_eq!(assign_splits(&groups, &cfg)[&two[1]], Split::Train);
    let listed = set(&two[1..]);
    let d = decide(&groups, &cfg, &listed, Growth::Unseen(&BTreeSet::new()));
    assert_eq!(d.splits[&two[1]], Split::Val);
    assert_eq!(d.splits[&two[0]], Split::Train);
    assert!(d.added.is_empty(), "{:?}", d.added);
    // Every day listed: all held out, none moved.
    let d = decide(&groups, &cfg, &groups, Growth::Unseen(&BTreeSet::new()));
    assert!(d.splits.values().all(|s| *s == Split::Val));
    assert!(d.added.is_empty());
    // A listed day that hashes to train, beside one that hashes to val: both held out would
    // leave nothing to train, so the unlisted one trains.
    let mut mixed = train_days("yard", 1);
    mixed.extend(val_days("yard", 1));
    let groups = set(&mixed);
    let d = decide(
        &groups,
        &cfg,
        &set(&mixed[..1]),
        Growth::Unseen(&BTreeSet::new()),
    );
    assert_eq!(d.splits[&mixed[0]], Split::Val);
    assert_eq!(d.splits[&mixed[1]], Split::Train);
}

/// The days `d` holds out.
fn held(d: &Decision) -> Vec<Group> {
    let val = d.splits.iter().filter(|(_, s)| **s == Split::Val);
    val.map(|(x, _)| x.clone()).collect()
}

/// No day hashes under the fraction and no camera can be topped up, so one is held out only for the
/// export to have a held-out side: never a day a run has seen, and none is picked where a listed day is
/// that side already.
#[test]
fn the_only_held_out_day_is_none_a_run_has_seen() {
    let cfg = SplitConfig::default();
    let none = BTreeSet::new();
    // Each camera's one day.
    let two = by_hash([train_days("a", 1), train_days("b", 1)].concat());
    let groups = set(&two);
    let d = decide(&groups, &cfg, &none, Growth::Unseen(&none));
    assert_eq!(d.added, [(two[0].clone(), Reason::Hash)]);
    assert_eq!(held(&d), two[..1]);
    let short: Vec<usize> = d.short.iter().map(|s| s.held).collect();
    assert_eq!(short.iter().sum::<usize>(), 1, "{:?}", d.short);
    // The lowest-hash day was trained on: the other one is held out and listed.
    let seen = set(&two[..1]);
    let d = decide(&groups, &cfg, &none, Growth::Unseen(&seen));
    assert_eq!(d.added, [(two[1].clone(), Reason::Hash)]);
    assert_eq!(held(&d), two[1..]);
    // Both were: neither.
    let d = decide(&groups, &cfg, &none, Growth::Unseen(&groups));
    assert!(d.added.is_empty() && held(&d).is_empty(), "{d:?}");
    // Not known: held out in this export, not for good.
    for growth in [Growth::RunsUnread, Growth::Nothing("read only")] {
        let d = decide(&groups, &cfg, &none, growth);
        assert!(d.added.is_empty(), "{d:?}");
        assert_eq!(held(&d), two[..1]);
    }
    // The export's only day trains.
    let one = set(&two[..1]);
    assert!(held(&decide(&one, &cfg, &none, Growth::Unseen(&none))).is_empty());
    // Two listed days are the held-out side: the lowest-hash day trains on.
    let four = by_hash(train_days("a", 4));
    let listed = set(&four[1..3]);
    let d = decide(&set(&four), &cfg, &listed, Growth::Unseen(&none));
    assert!(d.added.is_empty(), "{:?}", d.added);
    assert_eq!(set(&held(&d)), listed);
    // So is a listed day whose label files gave the export no frame.
    let away = set(&train_days("c", 1));
    let d = super::decide(&groups, &away, &cfg, &away, Growth::RunsUnread);
    assert!(held(&d).is_empty(), "{d:?}");
}

/// A new camera's only day has the lowest hash of an export without a hash day. Another camera's top-ups
/// are the held-out side, so the new camera's day trains and is not taken for good.
#[test]
fn a_new_cameras_only_day_is_not_held_out_beside_top_ups() {
    let new = by_hash(train_days("new", 12))[..1].to_vec();
    let old = by_hash(train_days("old", 12))[9..].to_vec();
    assert!(
        group_hash(&new[0]) < group_hash(&old[0]),
        "picks of this test"
    );
    let groups = set(&[new.clone(), old.clone()].concat());
    let d = decide(
        &groups,
        &SplitConfig::default(),
        &BTreeSet::new(),
        Growth::Unseen(&BTreeSet::new()),
    );
    assert_eq!(set(&held(&d)), set(&old[..2]));
    assert!(d.added.iter().all(|a| a.1 == Reason::CameraMinimum));
    assert_eq!(d.added.len(), 2);
}

/// A run with other split settings trained on a day that hashes under the fraction: this export holds
/// it out as every default one does, and does not list it.
#[test]
fn a_hash_day_a_run_has_seen_is_held_out_but_not_listed() {
    let hash = val_days("back", 1);
    let train = by_hash(train_days("back", 3));
    let groups = set(&[hash.clone(), train.clone()].concat());
    let d = decide(
        &groups,
        &SplitConfig::default(),
        &BTreeSet::new(),
        Growth::Unseen(&set(&hash)),
    );
    assert_eq!(d.splits[&hash[0]], Split::Val);
    assert_eq!(d.added, [(train[0].clone(), Reason::CameraMinimum)]);
}

/// A listed day whose label files may give a frame again is one of its camera's held-out days: none is
/// added for it. The export has fewer all the same, and says so.
#[test]
fn a_listed_day_without_a_frame_in_the_export_counts_as_held() {
    let cfg = SplitConfig::default();
    let none = BTreeSet::new();
    let days = by_hash(train_days("back", 5));
    let all = set(&days);
    let run = |groups: &[Group], listed: &[Group]| {
        super::decide(
            &set(groups),
            &all,
            &cfg,
            &set(listed),
            Growth::Unseen(&none),
        )
    };
    let d = run(&days[2..], &days[..2]);
    assert!(d.added.is_empty(), "{d:?}");
    assert!(d.splits.values().all(|s| *s == Split::Train));
    assert_eq!(d.splits.len(), 3, "only the export's own days");
    assert_eq!((d.short.len(), d.short[0].held), (1, 0), "{:?}", d.short);
    let mut dates = [days[0].1.as_str(), days[1].1.as_str()];
    dates.sort_unstable();
    assert_eq!(
        d.short[0].why,
        format!(
            "no frame of the back day(s) {}, held out for good, is in this export: the frames could \
             not be used (the warnings name them) or wait for review; put that right or review them, \
             then export again",
            dates.join(", ")
        )
    );
    // One of them: one more is wanted, and there are two days, so one still trains.
    let d = run(&days[3..], &days[..1]);
    assert_eq!(d.added, [(days[3].clone(), Reason::CameraMinimum)]);
    assert_eq!((d.short.len(), d.short[0].held), (1, 1), "{:?}", d.short);
    assert!(d.short[0].why.ends_with("then export again"), "no other");
    // The camera's last training day stays one.
    let d = run(&days[4..], &days[..1]);
    assert!(d.added.is_empty());
    assert_eq!((d.short[0].held, d.short[0].wanted), (0, 2));
    let why = &d.short[0].why;
    assert!(why.contains(&days[0].1), "{why}");
    let stays = "then export again; its one training day of this export stays in training; review \
                 another day of back";
    assert!(why.ends_with(stays), "{why}");
    // Days that are in no list count for nothing.
    let d = run(&days[2..], &[]);
    assert_eq!(d.added.len(), 2);
    assert!(d.short.is_empty(), "{:?}", d.short);
}

/// Listed days without a frame are their own camera's: another one is topped up as ever. A camera with
/// no frame at all in the export is reported too.
#[test]
fn listed_days_without_a_frame_count_for_their_camera_only() {
    let away = set(&train_days("back", 2));
    let yard = by_hash(train_days("yard", 4));
    let label_days = &set(&yard) | &away;
    let d = super::decide(
        &set(&yard),
        &label_days,
        &SplitConfig::default(),
        &away,
        Growth::Unseen(&BTreeSet::new()),
    );
    assert_eq!(set(&held(&d)), set(&yard[..2]));
    assert_eq!(d.added.len(), 2);
    assert_eq!(d.short.len(), 1, "{:?}", d.short);
    assert_eq!((d.short[0].camera.as_str(), d.short[0].held), ("back", 0));
}

// ---------------------------------------------------------------------------------------------
// On disk
// ---------------------------------------------------------------------------------------------

/// A temporary folder, removed on drop.
struct Tmp(crate::test_dirs::TempDir);

impl Tmp {
    fn new(tag: &str) -> Self {
        Self(crate::test_dirs::TempDir::new(&format!("heldout-{tag}")))
    }
}

fn person() -> LabelBox {
    LabelBox {
        label: "person".into(),
        bbox: [4.0, 4.0, 20.0, 30.0],
        source: Source::Model,
        score: Some(0.9),
        state: BoxState::Accepted,
        origin: None,
        reason: None,
        model_label: None,
        orig_bbox: None,
        difficult: false,
        reject_reason: None,
        auto: Default::default(),
    }
}

/// One reviewed frame with a person on each of `days`.
fn put_days(dir: &Path, days: &[Group]) {
    for (camera, date) in days {
        let day = dir.join("day").join(camera).join(date);
        std::fs::create_dir_all(&day).unwrap();
        image::RgbImage::from_pixel(64, 48, image::Rgb([90, 90, 90]))
            .save(day.join("f.jpg"))
            .unwrap();
        let mut r = crate::collect::record::empty_record();
        r.id = "f".into();
        r.camera = camera.clone();
        r.width = 64;
        r.height = 48;
        std::fs::write(day.join("f.json"), serde_json::to_vec(&r).unwrap()).unwrap();
        let f = LabelFile {
            status: Status::Reviewed,
            boxes: vec![person()],
            ..LabelFile::default()
        };
        super::super::write(&day.join(format!("f{}", super::super::LABELS_SUFFIX)), &f).unwrap();
    }
}

fn classes() -> Vec<String> {
    vec!["person".into()]
}

fn request(out: PathBuf, split: SplitConfig, heldout: Option<HeldoutPolicy>) -> ExportRequest {
    ExportRequest {
        formats: vec![Format::Yolo],
        out_dir: out,
        split,
        benchmark_split: BenchSplit::All,
        include_unreviewed: false,
        hidden_classes: Vec::new(),
        size_floor: None,
        heldout,
    }
}

fn unseen() -> Option<HeldoutPolicy> {
    Some(HeldoutPolicy {
        seen: Some(BTreeSet::new()),
    })
}

/// The groups of an export's report with `split`.
fn groups_of(r: &export::ExportReport, split: Split) -> BTreeSet<Group> {
    r.splits
        .iter()
        .filter(|s| s.split == split)
        .map(|s| (s.camera.clone(), s.date.clone()))
        .collect()
}

#[test]
fn the_first_export_lists_its_picks_and_a_second_only_grows_the_list() {
    let t = Tmp::new("grow");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 3));
    days.extend(train_days("drive", 3));
    put_days(&dir, &days);
    assert!(!dir.join(FILE).exists());
    let r = export::run(
        &dir,
        &classes(),
        &request(t.0.join("one"), SplitConfig::default(), unseen()),
    )
    .unwrap();
    let h = r.heldout.clone().unwrap();
    let file = load(&dir).unwrap();
    assert_eq!(file.version, VERSION);
    assert_eq!(h.listed, file.days.len());
    assert_eq!(file.days, h.added);
    // back: its hash day and one more; drive: two more.
    assert_eq!(file.days.len(), 4, "{:?}", file.days);
    assert_eq!(file.groups(), groups_of(&r, Split::Val));
    assert!(h.short.is_empty());
    assert!(!h.custom_split);
    let raw: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join(FILE)).unwrap()).unwrap();
    assert_eq!(raw["version"], 1);
    assert!(
        raw["days"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["reason"] == "hash")
    );
    assert!(
        raw["days"]
            .as_array()
            .unwrap()
            .iter()
            .any(|d| d["reason"] == "camera-minimum")
    );
    assert!(raw["days"][0]["added"].as_str().unwrap().ends_with('Z'));
    let json = serde_json::to_value(&r).unwrap();
    assert_eq!(json["heldout"]["listed"], 4);
    assert!(json["heldout"].get("custom_split").is_none());
    // `export.json` records it too.
    let recorded: serde_json::Value =
        serde_json::from_slice(&std::fs::read(r.out_dir.join("export.json")).unwrap()).unwrap();
    assert_eq!(recorded["heldout"], json["heldout"]);

    // A new camera: the list grows by its days, the earlier ones stay as they were.
    let more = train_days("alley", 3);
    put_days(&dir, &more);
    let r = export::run(
        &dir,
        &classes(),
        &request(t.0.join("two"), SplitConfig::default(), unseen()),
    )
    .unwrap();
    let after = load(&dir).unwrap();
    assert_eq!(&after.days[..4], file.days.as_slice());
    assert_eq!(after.days.len(), 6);
    assert!(after.days[4..].iter().all(|d| d.camera == "alley"));
    assert_eq!(r.heldout.unwrap().added, after.days[4..]);
    // Again: nothing new, the file untouched.
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let r = export::run(
        &dir,
        &classes(),
        &request(t.0.join("three"), SplitConfig::default(), unseen()),
    )
    .unwrap();
    assert!(r.heldout.unwrap().added.is_empty());
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
}

/// The label file of the frame [`put_days`] writes on `day`.
fn label_file(dir: &Path, day: &Group) -> PathBuf {
    let day = dir.join("day").join(&day.0).join(&day.1);
    day.join(format!("f{}", super::super::LABELS_SUFFIX))
}

/// A label file with one box.
fn one_box(status: Status, b: LabelBox) -> LabelFile {
    LabelFile {
        status,
        boxes: vec![b],
        ..LabelFile::default()
    }
}

/// N101: the listed days are there, but none of their frames is in the export: the label files do not
/// read, a class is off the class list, a box is pending, or the frames were sent back to review. No
/// other day is added for good, and the report names the two.
#[test]
fn listed_days_that_gave_no_frame_bring_no_new_ones() {
    let t = Tmp::new("no-frame");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 4));
    put_days(&dir, &days);
    let export = |out: &str| {
        let req = request(t.0.join(out), SplitConfig::default(), unseen());
        export::run(&dir, &classes(), &req).unwrap()
    };
    export("one");
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let listed = load(&dir).unwrap().groups();
    assert_eq!(listed.len(), 2);
    let with = |status: Status, b: LabelBox| serde_json::to_vec(&one_box(status, b)).unwrap();
    let cat = LabelBox {
        label: "cat".into(),
        ..person()
    };
    let pending = LabelBox {
        state: BoxState::Pending,
        ..person()
    };
    for (n, text) in [
        b"x".to_vec(),
        with(Status::Reviewed, cat),
        with(Status::Reviewed, pending),
        with(Status::Unreviewed, person()),
    ]
    .iter()
    .enumerate()
    {
        for day in &listed {
            std::fs::write(label_file(&dir, day), text).unwrap();
        }
        let r = export(&format!("again-{n}"));
        assert_eq!((r.frames, r.val), (3, 0), "{n}");
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes, "{n}");
        let h = r.heldout.unwrap();
        assert!(h.added.is_empty(), "{n}: {h:?}");
        assert_eq!((h.short.len(), h.short[0].held), (1, 0), "{n}: {h:?}");
        for (_, date) in &listed {
            assert!(h.short[0].why.contains(date), "{n}: {h:?}");
        }
    }
}

/// The frames of the listed days were skipped, or their images deleted: they are not coming back, so
/// the camera gets other days. The list keeps the old ones.
#[test]
fn listed_days_left_with_skipped_or_deleted_frames_are_replaced() {
    for deleted in [false, true] {
        let t = Tmp::new("not-back");
        let dir = t.0.join("dataset");
        let mut days = val_days("back", 1);
        days.extend(train_days("back", 4));
        put_days(&dir, &days);
        let export = |out: &str| {
            let req = request(t.0.join(out), SplitConfig::default(), unseen());
            export::run(&dir, &classes(), &req).unwrap()
        };
        export("one");
        let listed = load(&dir).unwrap().groups();
        for day in &listed {
            let file = label_file(&dir, day);
            if deleted {
                std::fs::remove_file(file.with_file_name("f.jpg")).unwrap();
            } else {
                super::super::write(&file, &one_box(Status::Skipped, person())).unwrap();
            }
        }
        let r = export("two");
        assert_eq!((r.frames, r.val), (3, 2), "deleted: {deleted}");
        let h = r.heldout.unwrap();
        assert_eq!((h.added.len(), h.listed), (2, 4), "deleted: {deleted}");
        assert!(h.short.is_empty(), "{h:?}");
        assert!(load(&dir).unwrap().groups().is_superset(&listed));
    }
}

/// The frames with a box of `label`.
fn only(label: &str) -> export::ClassFilter {
    export::ClassFilter {
        labels: vec![label.into()],
        include_empty: true,
    }
}

/// [`Short::why`] of an export with a class filter.
const FILTERED: &str =
    "an export with a class filter adds no camera day to those held out for good";

/// N156: the days with a rare class are few, and an export filtered for it would take more of them from
/// training each time. It has its own split plus the listed days, and says which camera is short.
#[test]
fn an_export_with_a_class_filter_adds_no_day() {
    let t = Tmp::new("class-filter");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 4));
    put_days(&dir, &days);
    let names = ["person".to_string(), "cat".to_string()];
    let req = |out: &str| request(t.0.join(out), SplitConfig::default(), unseen());
    export::run(&dir, &names, &req("one")).unwrap();
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let listed = load(&dir).unwrap().groups();
    assert_eq!(listed.len(), 2);
    // Cats on the other days, one of them a new day the split holds out.
    let hash_day = val_days("back", 2).pop().unwrap();
    put_days(&dir, std::slice::from_ref(&hash_day));
    days.push(hash_day.clone());
    let cat = LabelBox {
        label: "cat".into(),
        ..person()
    };
    let cat = one_box(Status::Reviewed, cat);
    for day in days.iter().filter(|d| !listed.contains(*d)) {
        super::super::write(&label_file(&dir, day), &cat).unwrap();
    }
    let r = export::run_filtered(&dir, &names, &req("two"), &only("cat")).unwrap();
    assert_eq!((r.frames, r.filtered_out), (4, 2));
    assert_eq!(
        groups_of(&r, Split::Val),
        set(std::slice::from_ref(&hash_day))
    );
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    let h = r.heldout.unwrap();
    assert!(h.added.is_empty() && h.listed == 2, "{h:?}");
    assert!(!h.custom_split);
    let short = Short {
        camera: "back".into(),
        held: 1,
        wanted: 2,
        why: FILTERED.into(),
    };
    assert_eq!(h.short, [short]);
    assert_eq!(r.warnings, Vec::<String>::new());
    // A listed day with a frame of the class stays held out.
    let back = listed.first().unwrap();
    super::super::write(&label_file(&dir, back), &cat).unwrap();
    let r = export::run_filtered(&dir, &names, &req("three"), &only("cat")).unwrap();
    assert_eq!(
        groups_of(&r, Split::Val),
        set(&[hash_day.clone(), back.clone()])
    );
    assert!(r.heldout.unwrap().short.is_empty());
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    // The same frames without a class filter: the new day is listed.
    let added = export::run(&dir, &names, &req("four"))
        .unwrap()
        .heldout
        .unwrap()
        .added;
    assert_eq!(added.len(), 1, "{added:?}");
    assert_eq!(added[0].group(), hash_day);
}

/// No list yet: an export with a class filter makes none, whatever is known of the runs, and gives no
/// advice about them.
#[test]
fn an_export_with_a_class_filter_creates_no_list() {
    let t = Tmp::new("class-filter-first");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 3));
    put_days(&dir, &days);
    for (n, policy) in [Some(HeldoutPolicy::default()), unseen()]
        .into_iter()
        .enumerate()
    {
        let req = request(t.0.join(format!("{n}")), SplitConfig::default(), policy);
        let r = export::run_filtered(&dir, &classes(), &req, &only("person")).unwrap();
        assert_eq!(groups_of(&r, Split::Val), set(&days[..1]), "{n}");
        assert!(!dir.join(FILE).exists(), "{n}");
        assert_eq!(r.warnings, Vec::<String>::new(), "{n}");
        let h = r.heldout.unwrap();
        assert!(h.added.is_empty() && h.listed == 0, "{n}: {h:?}");
        assert_eq!((h.short.len(), h.short[0].held), (1, 1), "{n}: {h:?}");
        assert_eq!(h.short[0].why, FILTERED, "{n}");
    }
}

/// With a class filter a folder that cannot be listed is named as ever, without the advice to export
/// again for days this export never adds.
#[test]
fn an_export_with_a_class_filter_and_an_unreadable_folder_gives_no_advice_about_days() {
    let t = Tmp::new("class-filter-unread");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 4));
    put_days(&dir, &days);
    let req = |out: &str| request(t.0.join(out), SplitConfig::default(), unseen());
    export::run(&dir, &classes(), &req("one")).unwrap();
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let broken: Vec<_> = load(&dir)
        .unwrap()
        .groups()
        .iter()
        .map(|(c, d)| crate::collect::layout::break_off(&dir.join("day").join(c).join(d), 0))
        .collect();
    let r = export::run_filtered(&dir, &classes(), &req("two"), &only("person")).unwrap();
    drop(broken);
    assert_eq!((r.frames, r.unreadable_folders), (3, 2));
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    assert_eq!(r.warnings.len(), 2, "{:?}", r.warnings);
    for w in &r.warnings {
        assert!(w.contains("could not be read, or not to its end"), "{w}");
        assert!(!w.contains("held out"), "{w}");
    }
    let h = r.heldout.unwrap();
    assert_eq!(h.short.len(), 1, "{h:?}");
    assert_eq!(h.short[0].why, FILTERED);
}

/// The listed day waits for review, and no day of the export hashes as held out: with a class filter the
/// export holds one of its own out, and does not ask to review the listed one.
#[test]
fn an_export_with_a_class_filter_holds_out_a_day_beside_a_listed_one_that_waits() {
    let t = Tmp::new("class-filter-waits");
    let dir = t.0.join("dataset");
    let waits = train_days("back", 1);
    let front = by_hash(train_days("front", 2));
    put_days(&dir, &waits);
    put_days(&dir, &front);
    let unreviewed = one_box(Status::Unreviewed, person());
    super::super::write(&label_file(&dir, &waits[0]), &unreviewed).unwrap();
    let list = HeldoutFile {
        version: VERSION,
        days: vec![HeldoutDay {
            camera: waits[0].0.clone(),
            date: waits[0].1.clone(),
            added: "2026-11-01T00:00:00.000Z".into(),
            reason: Reason::Hash,
        }],
    };
    let bytes = serde_json::to_vec_pretty(&list).unwrap();
    std::fs::write(dir.join(FILE), &bytes).unwrap();
    let req = request(t.0.join("out"), SplitConfig::default(), unseen());
    let r = export::run_filtered(&dir, &classes(), &req, &only("person")).unwrap();
    assert_eq!(groups_of(&r, Split::Val), set(&front[..1]));
    assert_eq!(groups_of(&r, Split::Train), set(&front[1..]));
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    let h = r.heldout.unwrap();
    assert!(h.added.is_empty(), "{h:?}");
    let short: Vec<_> = h
        .short
        .iter()
        .map(|s| (&*s.camera, s.held, &*s.why))
        .collect();
    assert_eq!(short, [("front", 1, FILTERED)]);
}

/// Which exports add days: the default split without a class named. Frames confirmed empty left out
/// name none.
#[test]
fn only_a_default_split_that_names_no_class_adds_days() {
    let all = export::ClassFilter::default();
    let no_empty = export::ClassFilter {
        include_empty: false,
        ..all.clone()
    };
    let split = SplitConfig::default();
    assert!(adds_days(&split, &all) && adds_days(&split, &no_empty));
    assert!(!adds_days(&split, &only("cat")));
    let other = SplitConfig {
        holdout_fraction: 0.3,
        ..split
    };
    assert!(!adds_days(&other, &all));
}

/// A filter that leaves out every frame of the listed days: they do not count as held out, also not for
/// a frame there that waits for review. With a class named the export holds out a day of the frames it
/// has, for itself; one that only leaves out the frames confirmed empty lists other days.
#[test]
fn days_left_out_by_the_class_filter_do_not_count_as_held() {
    let t = Tmp::new("filtered");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 4));
    put_days(&dir, &days);
    let names = ["person".to_string(), "cat".to_string()];
    let req = |out: &str| request(t.0.join(out), SplitConfig::default(), unseen());
    export::run(&dir, &names, &req("one")).unwrap();
    let listed = load(&dir).unwrap().groups();
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let cat = LabelBox {
        label: "cat".into(),
        ..person()
    };
    let cat = one_box(Status::Reviewed, cat);
    let others: Vec<Group> = days
        .into_iter()
        .filter(|day| !listed.contains(day))
        .collect();
    for day in &others {
        super::super::write(&label_file(&dir, day), &cat).unwrap();
    }
    let empty = LabelFile {
        status: Status::Reviewed,
        empty_confirmed: true,
        ..LabelFile::default()
    };
    for day in &listed {
        let first = label_file(&dir, day);
        super::super::write(&first, &empty).unwrap();
        // A frame that waits for review on a day the filter left out does not count it back in.
        for ext in ["jpg", "json"] {
            let (from, to) = (format!("f.{ext}"), format!("g.{ext}"));
            std::fs::copy(first.with_file_name(from), first.with_file_name(to)).unwrap();
        }
        let second = first.with_file_name(format!("g{}", super::super::LABELS_SUFFIX));
        super::super::write(&second, &one_box(Status::Unreviewed, person())).unwrap();
    }
    let no_empty = |labels: Vec<String>| export::ClassFilter {
        labels,
        include_empty: false,
    };
    let filter = no_empty(vec!["cat".into()]);
    let r = export::run_filtered(&dir, &names, &req("two"), &filter).unwrap();
    assert_eq!((r.frames, r.filtered_out), (3, 2));
    let lowest = by_hash(others)[0].clone();
    assert_eq!(groups_of(&r, Split::Val), set(&[lowest]));
    let h = r.heldout.unwrap();
    assert_eq!((h.added.len(), h.short.len(), h.short[0].held), (0, 1, 1));
    assert_eq!(
        h.short[0].why, FILTERED,
        "no advice to review the listed days"
    );
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);

    let r = export::run_filtered(&dir, &names, &req("three"), &no_empty(Vec::new())).unwrap();
    assert_eq!((r.frames, r.filtered_out), (3, 2));
    assert_eq!(r.heldout.unwrap().added.len(), 2);
    assert!(load(&dir).unwrap().groups().is_superset(&listed));
}

/// A camera whose held-out days cannot be read looks like one that has none. The list only grows, so
/// it is left as it is, and the export goes on and says why.
#[test]
fn an_export_that_could_not_list_every_folder_adds_no_day() {
    let t = Tmp::new("unread-folder");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 4));
    put_days(&dir, &days);
    let export = |out: &str| {
        let req = request(t.0.join(out), SplitConfig::default(), unseen());
        export::run(&dir, &classes(), &req).unwrap()
    };
    export("one");
    let bytes = std::fs::read(dir.join(FILE)).unwrap();
    let listed = load(&dir).unwrap().groups();
    assert_eq!(listed.len(), 2);
    let broken: Vec<_> = listed
        .iter()
        .map(|(c, d)| crate::collect::layout::break_off(&dir.join("day").join(c).join(d), 0))
        .collect();
    let r = export("two");
    drop(broken);
    assert_eq!((r.frames, r.unreadable_folders), (3, 2));
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
    let h = r.heldout.unwrap();
    assert!(h.added.is_empty() && h.listed == 2, "{h:?}");
    let texts = [r.warnings.join("\n"), h.short[0].why.clone()];
    for text in &texts {
        assert!(text.contains("could not be listed"), "{text}");
        assert!(text.contains("no day was added") || text.contains("no camera day was added"));
        assert!(!text.contains("training runs"), "{text}");
    }
    // Everything listed again: nothing to add.
    assert!(export("three").heldout.unwrap().added.is_empty());
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), bytes);
}

#[test]
fn a_listed_day_is_held_out_by_every_export_of_the_list() {
    let t = Tmp::new("listed");
    let dir = t.0.join("dataset");
    let days = train_days("back", 4);
    put_days(&dir, &days);
    let listed = HeldoutFile {
        version: VERSION,
        days: vec![HeldoutDay {
            camera: days[2].0.clone(),
            date: days[2].1.clone(),
            added: "2026-11-01T00:00:00.000Z".into(),
            reason: Reason::Hash,
        }],
    };
    std::fs::write(dir.join(FILE), serde_json::to_vec_pretty(&listed).unwrap()).unwrap();
    let before = std::fs::read(dir.join(FILE)).unwrap();
    // Other split settings: the listed day held out, nothing written.
    let r = export::run(
        &dir,
        &classes(),
        &request(
            t.0.join("custom"),
            SplitConfig {
                holdout_fraction: 0.0,
                ..SplitConfig::default()
            },
            unseen(),
        ),
    )
    .unwrap();
    assert_eq!(groups_of(&r, Split::Val), set(&days[2..3]));
    let h = r.heldout.unwrap();
    assert!(h.custom_split && h.added.is_empty() && h.listed == 1);
    assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), before);
    // Without the policy (the dataset check's selections): the split alone.
    let r = export::run(
        &dir,
        &classes(),
        &request(
            t.0.join("plain"),
            SplitConfig {
                holdout_fraction: 0.0,
                ..SplitConfig::default()
            },
            None,
        ),
    )
    .unwrap();
    assert!(groups_of(&r, Split::Val).is_empty());
    assert!(r.heldout.is_none());
}

#[test]
fn an_export_of_other_split_settings_creates_no_list() {
    let t = Tmp::new("custom");
    let dir = t.0.join("dataset");
    let mut days = val_days("back", 1);
    days.extend(train_days("back", 3));
    put_days(&dir, &days);
    for (n, split) in [
        SplitConfig {
            holdout_fraction: 0.3,
            ..SplitConfig::default()
        },
        SplitConfig {
            holdout_cameras: vec!["back".into()],
            ..SplitConfig::default()
        },
    ]
    .into_iter()
    .enumerate()
    {
        let r = export::run(
            &dir,
            &classes(),
            &request(t.0.join(format!("out{n}")), split, unseen()),
        )
        .unwrap();
        assert!(r.heldout.unwrap().custom_split);
        assert!(!dir.join(FILE).exists());
    }
}

#[test]
fn a_newer_or_damaged_list_refuses_the_export_and_stays_as_it_is() {
    let t = Tmp::new("refuse");
    let dir = t.0.join("dataset");
    put_days(&dir, &train_days("back", 3));
    for (text, word) in [
        (r#"{"version":2,"days":[]}"#, "newer"),
        ("{\"version\":1,\"days\":[{\"camera\":", "damaged"),
        (r#"{"days":[]}"#, "damaged"),
        (r#"{"version":1,"days":[{"camera":"a"}]}"#, "damaged"),
        ("", "damaged"),
    ] {
        std::fs::write(dir.join(FILE), text).unwrap();
        let out = t.0.join("out");
        for policy in [unseen(), Some(HeldoutPolicy { seen: None })] {
            let e = export::run(
                &dir,
                &classes(),
                &request(out.clone(), SplitConfig::default(), policy),
            )
            .unwrap_err();
            let e = format!("{e:#}");
            assert!(e.contains(word), "{text}: {e}");
            assert!(e.contains(FILE), "{e}");
        }
        assert_eq!(std::fs::read(dir.join(FILE)).unwrap(), text.as_bytes());
        assert!(!out.exists(), "nothing exported");
        // Nothing moved aside beside it.
        let names: Vec<String> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("heldout"))
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
    }
    // A plain export (no policy) does not read it.
    let r = export::run(
        &dir,
        &classes(),
        &request(t.0.join("plain"), SplitConfig::default(), None),
    );
    assert!(r.is_ok());
}

#[test]
fn an_update_waits_for_a_lock_another_holder_has() {
    let t = Tmp::new("lock");
    let dir = t.0.to_path_buf();
    let held = std::fs::File::create(dir.join(LOCK_FILE)).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let d = dir.clone();
    std::thread::spawn(move || {
        let r = update(&d, |_| {
            Ok((
                vec![HeldoutDay {
                    camera: "back".into(),
                    date: "2026-11-01".into(),
                    added: "2026-11-18T00:00:00.000Z".into(),
                    reason: Reason::Hash,
                }],
                (),
            ))
        });
        tx.send(r.map(|(f, ())| f.days.len()).map_err(|e| e.to_string()))
            .unwrap();
    });
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "the update went past a held lock"
    );
    assert!(!dir.join(FILE).exists());
    fs4::FileExt::unlock(&held).unwrap();
    let n = rx.recv_timeout(Duration::from_secs(20)).unwrap().unwrap();
    assert_eq!(n, 1);
    assert_eq!(load(&dir).unwrap().days.len(), 1);
}

#[test]
fn a_lock_held_past_the_wait_refuses_and_writes_nothing() {
    let t = Tmp::new("busy");
    let dir = t.0.to_path_buf();
    let held = std::fs::File::create(dir.join(LOCK_FILE)).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let groups = set(&val_days("back", 1));
    let e = apply_with(
        &dir,
        &groups,
        &groups,
        &SplitConfig::default(),
        Growth::RunsUnread,
        SystemTime::now(),
        Duration::from_millis(50),
    )
    .unwrap_err();
    assert!(e.to_string().contains("stayed locked"), "{e}");
    assert!(!dir.join(FILE).exists());
    fs4::FileExt::unlock(&held).unwrap();
}

#[test]
fn a_lock_that_cannot_work_refuses_only_days_to_add() {
    let t = Tmp::new("broken");
    let dir = t.0.to_path_buf();
    // Something at the lock's path that cannot be opened as a file.
    std::fs::create_dir(dir.join(LOCK_FILE)).unwrap();
    let back = val_days("back", 1);
    let unseen = BTreeSet::new();
    let growth = Growth::Unseen(&unseen);
    let e = apply(
        &dir,
        &set(&back),
        &set(&back),
        &SplitConfig::default(),
        growth,
        SystemTime::now(),
    )
    .unwrap_err();
    assert!(e.to_string().contains("cannot be"), "{e}");
    assert!(!dir.join(FILE).exists());
    // Nothing to add (other split settings, or every day listed already): it goes on.
    let custom = SplitConfig {
        holdout_fraction: 0.5,
        ..SplitConfig::default()
    };
    let back = set(&back);
    let (splits, report) = apply(&dir, &back, &back, &custom, growth, SystemTime::now()).unwrap();
    assert_eq!(splits.len(), 1);
    assert!(report.added.is_empty());
}

#[test]
fn a_day_listed_twice_counts_once() {
    let t = Tmp::new("twice");
    let day = |added: &str| HeldoutDay {
        camera: "back".into(),
        date: "2026-11-01".into(),
        added: added.into(),
        reason: Reason::Hash,
    };
    let f = HeldoutFile {
        version: VERSION,
        days: vec![
            day("2026-11-01T00:00:00.000Z"),
            day("2026-11-02T00:00:00.000Z"),
        ],
    };
    std::fs::write(t.0.join(FILE), serde_json::to_vec(&f).unwrap()).unwrap();
    let read = load(&t.0).unwrap();
    assert_eq!(read.days, [day("2026-11-01T00:00:00.000Z")]);
    assert_eq!(read.keys(), BTreeSet::from(["back/2026-11-01".to_string()]));
}

/// A lock file root made (`sudo blue-onyx-prism train ...`) is one the service may only read: it
/// locks through a read handle, against other holders too.
#[cfg(unix)]
#[test]
fn a_lock_file_it_may_only_read_still_locks() {
    use std::os::unix::fs::PermissionsExt;
    let t = Tmp::new("read-only-lock");
    let dir = t.0.to_path_buf();
    let lock = dir.join(LOCK_FILE);
    std::fs::write(&lock, b"").unwrap();
    std::fs::set_permissions(&lock, std::fs::Permissions::from_mode(0o444)).unwrap();
    let days = set(&val_days("back", 1));
    let update = |wait: Duration| {
        apply_with(
            &dir,
            &days,
            &days,
            &SplitConfig::default(),
            Growth::RunsUnread,
            SystemTime::now(),
            wait,
        )
    };
    let held = std::fs::File::open(&lock).unwrap();
    fs4::FileExt::try_lock(&held).unwrap();
    let e = update(Duration::from_millis(50)).unwrap_err();
    assert!(e.to_string().contains("stayed locked"), "{e}");
    fs4::FileExt::unlock(&held).unwrap();
    assert_eq!(update(LOCK_WAIT).unwrap().1.added.len(), 1);
    assert_eq!(load(&dir).unwrap().days.len(), 1);
}
