//! Camera days the exports of a run disagree about ([`DisputedDay`]): held out by one, for training
//! in another. Such a day is used for testing only.

use super::*;

/// `n` frames `<cam>.<day>.<tag><i>` named like a review export's, with one box of `class` ("" =
/// none), at `split`.
fn fr(
    cam: &str,
    day: &str,
    tag: &str,
    n: usize,
    class: &'static str,
    split: SplitHint,
) -> Vec<Frame> {
    (0..n)
        .map(|i| {
            let boxes: &[TBox] = if class.is_empty() {
                &[]
            } else {
                &[(class, 0.1 + i as f32 * 0.02, 0.5, 0.05, 0.2)]
            };
            let mut f = patio_frame(Path::new("x"), i, 1, "day", boxes);
            f.image = PathBuf::from("x").join(format!("day.{cam}.{day}.{tag}{i:03}.jpg"));
            f.camera = cam.into();
            f.day = day.into();
            f.split = split;
            f
        })
        .collect()
}

fn src(name: &str, frames: Vec<Vec<Frame>>) -> Source {
    patio_source(Path::new(name), frames.into_iter().flatten().collect())
}

const HELD: SplitHint = SplitHint::Heldout;
const TRAIN: SplitHint = SplitHint::Train;
const D1: &str = "2026-10-01";
const D2: &str = "2026-10-02";
const D3: &str = "2026-10-03";

fn opts() -> Options {
    Options {
        negative_share: 0.0,
        static_cap: None,
        ..Options::default()
    }
}

/// Training frames of other days, so a plan has something to train on.
fn other_days() -> Vec<Frame> {
    [D1, D2, D3]
        .iter()
        .flat_map(|d| fr("yard", d, "o", 20, "person", TRAIN))
        .collect()
}

fn days(s: &[Source], refs: impl Iterator<Item = FrameRef>) -> BTreeSet<String> {
    refs.map(|r| group_key(&s[r.0].frames[r.1])).collect()
}

fn train_days(s: &[Source], p: &Plan) -> BTreeSet<String> {
    days(s, p.train.iter().map(|(r, _)| *r))
}

fn held_days(s: &[Source], p: &Plan) -> BTreeSet<String> {
    days(s, p.heldout.iter().copied())
}

fn set<const N: usize>(v: [&str; N]) -> BTreeSet<String> {
    v.map(String::from).into()
}

fn stat(p: &Plan, key: &str) -> serde_json::Value {
    serde_json::to_value(&p.stats).unwrap()[key].clone()
}

fn says<'a>(p: &'a Plan, text: &str) -> Vec<&'a String> {
    p.warnings.iter().filter(|w| w.contains(text)).collect()
}

/// No frame of a held-out day trains or validates.
fn assert_apart(s: &[Source], p: &Plan) {
    let held = held_days(s, p);
    assert!(held.is_disjoint(&train_days(s, p)), "{held:?}");
    assert!(held.is_disjoint(&days(s, p.valid.iter().copied())));
    assert!(p.stats.valid_groups.iter().all(|d| !held.contains(d)));
}

/// No trace of a dispute.
fn assert_agreed(p: &Plan) {
    assert!(stat(p, "disputed_moved").is_null(), "{:?}", p.stats);
    assert!(stat(p, "disputed_days").is_null(), "{:?}", p.stats);
    assert!(says(p, "disagree").is_empty(), "{:?}", p.warnings);
}

/// Export `a` holds gate's first day out, export `b` has other frames of it for training.
fn split_between_two() -> [Source; 2] {
    [
        src(
            "a",
            vec![fr("gate", D1, "a", 10, "person", HELD), other_days()],
        ),
        src("b", vec![fr("gate", D1, "b", 15, "person", TRAIN)]),
    ]
}

#[test]
fn a_day_split_between_two_exports_is_used_for_testing_only() {
    let s = split_between_two();
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(held_days(&s, &p), set(["gate/2026-10-01"]));
    assert_eq!(p.heldout.len(), 25);
    assert_apart(&s, &p);
    assert_eq!(p.train.len() + p.valid.len(), 60);
    assert_eq!(stat(&p, "disputed_moved"), 15);
    assert_eq!(
        stat(&p, "disputed_days"),
        serde_json::json!([{"day": "gate/2026-10-01", "testing_in": [0], "training_in": [1]}])
    );
    let w = says(&p, "disagree");
    assert_eq!(w.len(), 1, "{:?}", p.warnings);
    assert!(
        w[0].starts_with(
            "15 frame(s) of 1 camera day(s) are used for testing only, because the \
             exports disagree about them: gate/2026-10-01 (for testing in a, for training in b)"
        ),
        "{}",
        w[0]
    );
    assert!(says(&p, "older export").is_empty());
    assert_eq!(p.stats.frozen_moved, 0);
    assert!(
        w[0].ends_with(
            "To train on these days, export again with one split that has them in training, and \
             leave out the exports it replaces"
        ),
        "{}",
        w[0]
    );
    // The order of the exports changes nothing but the numbers.
    let s = {
        let [a, b] = split_between_two();
        [b, a]
    };
    let q = plan(&s, &opts()).unwrap();
    assert_eq!(q.heldout_fingerprint, p.heldout_fingerprint);
    assert_eq!(stat(&q, "disputed_moved"), 15);
}

#[test]
fn only_the_same_frame_in_both_exports_is_no_dispute() {
    let held = fr("gate", D1, "a", 10, "person", HELD);
    let mut again = held.clone();
    for f in &mut again {
        f.split = TRAIN;
    }
    let s = [
        src("a", vec![again, other_days()]),
        src("b", vec![held.clone()]),
    ];
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(p.stats.duplicates_dropped, 10);
    assert_eq!(held_days(&s, &p), set(["gate/2026-10-01"]));
    assert_agreed(&p);
}

#[test]
fn a_split_inside_one_export_stays() {
    let own = vec![
        fr("gate", D1, "h", 10, "person", HELD),
        fr("gate", D1, "t", 10, "person", TRAIN),
        other_days(),
    ];
    let other = src("b", vec![fr("pond", D1, "p", 10, "person", TRAIN)]);
    let s = [src("a", own.clone()), other];
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(p.heldout.len(), 10);
    assert_agreed(&p);
    // Another export that holds copies of the same frames adds nothing, in either order.
    let mut copy = own.clone();
    copy.iter_mut().flatten().for_each(|f| f.split = TRAIN);
    for s in [
        [src("a", own.clone()), src("copy", copy.clone())],
        [src("copy", copy.clone()), src("a", own.clone())],
    ] {
        let q = plan(&s, &opts()).unwrap();
        assert_eq!(q.heldout_fingerprint, p.heldout_fingerprint);
        assert_agreed(&q);
    }
    // The same folder ticked twice is one export.
    let mut plain = own.clone();
    for (i, f) in plain.iter_mut().flatten().enumerate() {
        f.image = PathBuf::from("x").join(format!("f{i:04}.jpg"));
    }
    let s = [src("a", plain.clone()), src("a", plain)];
    assert_agreed(&plan(&s, &opts()).unwrap());
    // A frame of the day in another export only: the exports disagree, and the whole day goes.
    let s = [
        src("a", own),
        src("b", vec![fr("gate", D1, "new", 5, "person", TRAIN)]),
    ];
    let q = plan(&s, &opts()).unwrap();
    assert_eq!(q.heldout.len(), 25);
    assert_apart(&s, &q);
    assert_eq!(stat(&q, "disputed_moved"), 15);
    // `a` has frames of the day on both sides, and most of those that moved: named on both.
    let w = says(&q, "disagree");
    assert!(
        w[0].contains("gate/2026-10-01 (for testing in a, for training in a, b)"),
        "{}",
        w[0]
    );
}

/// The dataset folder grew and was exported again with another split: the new export repeats the
/// held-out frames of the first for training and has new frames of the day.
#[test]
fn an_export_made_again_with_another_split_disputes_the_day() {
    let first = src(
        "a",
        vec![fr("gate", D1, "a", 10, "person", HELD), other_days()],
    );
    let again = src(
        "b",
        vec![
            fr("gate", D1, "a", 10, "person", TRAIN),
            fr("gate", D1, "new", 6, "person", TRAIN),
            other_days(),
        ],
    );
    let mut prints = BTreeSet::new();
    for s in [[first.clone(), again.clone()], [again, first]] {
        let p = plan(&s, &opts()).unwrap();
        assert_eq!(p.stats.duplicates_dropped, 70);
        assert_eq!(p.heldout.len(), 16);
        assert_apart(&s, &p);
        assert_eq!(stat(&p, "disputed_moved"), 6);
        let w = says(&p, "disagree");
        assert!(
            w[0].contains("(for testing in a, for training in b)"),
            "{}",
            w[0]
        );
        prints.insert(p.heldout_fingerprint);
    }
    assert_eq!(prints.len(), 1);
}

/// An export is named as the pages name it, by its folder's time, with the folder's name; a folder
/// with another name by its path.
#[test]
fn exports_are_named_as_on_the_page() {
    // Another test may change the process-wide zone the names are in.
    let _zone = crate::clock::TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let folder = "20261221T101500000Z";
    let when = crate::clock::zone().display(crate::clock::parse_frame_stamp(folder).unwrap());
    let mut s = split_between_two();
    s[0].dir = Path::new("exports").join(folder);
    s[1].dir = Path::new("exports").join("mine");
    let named = format!(
        "(for testing in {when} [{folder}], for training in {})",
        s[1].dir.display()
    );
    let p = plan(&s, &opts()).unwrap();
    let w = says(&p, "disagree");
    assert!(w[0].contains(&named), "{}", w[0]);
    let mut s = all_held(&[]);
    s[0].dir = Path::new("exports").join(folder);
    s[1].dir = Path::new("exports").join("mine");
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(e.contains(&named), "{e}");
    assert!(e.contains(&format!("Leave out {when} [{folder}]: ")), "{e}");
}

#[test]
fn a_flat_folder_without_a_split_beside_a_review_export() {
    let s = [
        src(
            "flat",
            vec![fr("gate", D1, "f", 12, "person", SplitHint::None), {
                let mut v = other_days();
                v.iter_mut().for_each(|f| f.split = SplitHint::None);
                v
            }],
        ),
        src("review", vec![fr("gate", D1, "r", 10, "person", HELD)]),
    ];
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(p.heldout.len(), 22);
    assert_apart(&s, &p);
    assert_eq!(stat(&p, "disputed_moved"), 12);
}

#[test]
fn an_unknown_camera_or_day_is_never_disputed() {
    for (cam, day) in [(UNKNOWN, D1), ("gate", UNKNOWN), (UNKNOWN, UNKNOWN)] {
        let s = [
            src(
                "a",
                vec![fr(cam, day, "a", 10, "person", HELD), other_days()],
            ),
            src("b", vec![fr(cam, day, "b", 15, "person", TRAIN)]),
        ];
        let p = plan(&s, &opts()).unwrap();
        assert_eq!(p.heldout.len(), 10, "{cam}/{day}");
        assert_agreed(&p);
    }
}

#[test]
fn a_frozen_and_disputed_day_is_reported_once_as_frozen() {
    let o = Options {
        frozen_heldout: set(["gate/2026-10-01"]),
        ..opts()
    };
    let s = split_between_two();
    let p = plan(&s, &o).unwrap();
    assert_eq!(p.heldout.len(), 25);
    assert_eq!(p.stats.frozen_moved, 15);
    assert_eq!(says(&p, "held out for good").len(), 1);
    assert_agreed(&p);
    // Also where nothing is left on the training side of the exports' split.
    let s = [
        src(
            "a",
            vec![
                fr("gate", D1, "a", 10, "person", HELD),
                fr("gate", D2, "a", 10, "person", HELD),
                fr("gate", D3, "a", 10, "person", HELD),
            ],
        ),
        src("b", vec![fr("gate", D1, "b", 15, "person", TRAIN)]),
    ];
    let p = plan(&s, &o).unwrap();
    assert_eq!(p.stats.frozen_moved, 15);
    let w = says(&p, "are held out here, never trained on");
    assert_eq!(w.len(), 1);
    assert!(
        w[0].contains("the other days are split again, also those an export held out"),
        "{}",
        w[0]
    );
    assert_agreed(&p);
    // Another day beside it, disputed only: each has its own line.
    let s = [
        src(
            "a",
            vec![
                fr("gate", D1, "a", 10, "person", HELD),
                fr("gate", D2, "a", 10, "person", HELD),
                other_days(),
            ],
        ),
        src(
            "b",
            vec![
                fr("gate", D1, "b", 15, "person", TRAIN),
                fr("gate", D2, "b", 5, "person", TRAIN),
            ],
        ),
    ];
    let p = plan(&s, &o).unwrap();
    assert_eq!((p.heldout.len(), p.stats.frozen_moved), (40, 15));
    assert_eq!(stat(&p, "disputed_moved"), 5);
    let w = says(&p, "disagree");
    assert_eq!(w.len(), 1);
    assert!(!w[0].contains("2026-10-01"), "{}", w[0]);
}

/// The one other day trains although `a` held it out, and the frozen warning says so: the disputed
/// day is held out for good, so no other warning can.
#[test]
fn a_frozen_and_disputed_day_says_what_it_did_to_the_others() {
    let s = [
        src(
            "a",
            vec![
                fr("gate", D1, "a", 10, "person", HELD),
                fr("yard", D2, "a", 10, "person", HELD),
            ],
        ),
        src("b", vec![fr("gate", D1, "b", 15, "person", TRAIN)]),
    ];
    let o = Options {
        frozen_heldout: set(["gate/2026-10-01"]),
        ..opts()
    };
    let p = plan(&s, &o).unwrap();
    assert_eq!(train_days(&s, &p), set(["yard/2026-10-02"]));
    assert_apart(&s, &p);
    let w = says(&p, "held out for good (gate/2026-10-01)");
    assert_eq!(w.len(), 1);
    assert!(
        w[0].ends_with(
            "export again so the export agrees. With these days held out, the exports' own split \
             leaves nothing to train on, so every other day is used for training and \
             validation, also one an export held out (but none held out for good)"
        ),
        "{}",
        w[0]
    );
    // Without a dispute the frozen warning is as it was.
    let s = [src(
        "a",
        vec![
            fr("gate", D1, "a", 10, "person", TRAIN),
            fr("yard", D2, "a", 10, "person", TRAIN),
        ],
    )];
    let p = plan(&s, &o).unwrap();
    let w = says(&p, "held out for good");
    assert!(
        w[0].ends_with("export again so the export agrees"),
        "{}",
        w[0]
    );
}

/// Another day is held out for good: it does not train, and the warning does not say it does.
#[test]
fn the_other_days_that_train_do_not_include_one_held_out_for_good() {
    let s = all_held(&[D2, D3]);
    let o = Options {
        heldout_share: 0.0,
        frozen_heldout: set(["gate/2026-10-03"]),
        ..opts()
    };
    let p = plan(&s, &o).unwrap();
    assert_eq!(train_days(&s, &p), set(["gate/2026-10-02"]));
    let w = says(&p, "disagree");
    assert!(
        w[0].ends_with(
            "so every other day is used for training and validation, also one an export held out \
             (but none held out for good)"
        ),
        "{}",
        w[0]
    );
}

/// Export `a` holds everything out and `b`'s only day is one of them: after the dispute the
/// exports' split leaves nothing to train on.
fn all_held(extra: &[&str]) -> [Source; 2] {
    let mut a = vec![fr("gate", D1, "a", 10, "person", HELD)];
    a.extend(extra.iter().map(|d| fr("gate", d, "a", 10, "person", HELD)));
    [
        src("a", a),
        src("b", vec![fr("gate", D1, "b", 15, "person", TRAIN)]),
    ]
}

#[test]
fn every_review_frame_held_out_after_it() {
    let own = |s: &[Source], p: &Plan| -> BTreeSet<String> {
        days(
            s,
            p.train
                .iter()
                .map(|(r, _)| *r)
                .filter(|r| s[r.0].public.is_none()),
        )
    };
    // Without public frames the other days are split anew, whatever the share: never the
    // disputed day.
    for share in [0.2, 0.0] {
        let o = Options {
            heldout_share: share,
            ..opts()
        };
        let s = all_held(&[D2, D3]);
        let p = plan(&s, &o).unwrap();
        assert_apart(&s, &p);
        assert!(held_days(&s, &p).contains("gate/2026-10-01"));
        assert_eq!(stat(&p, "disputed_moved"), 15, "share {share}");
        let w = says(&p, "disagree");
        assert_eq!(w.len(), 1, "{:?}", p.warnings);
        let what = if share > 0.0 {
            "the other days are split again, also those an export held out (but none held out for \
             good)"
        } else {
            "every other day is used for training and validation, also one an export held out \
             (but none held out for good)"
        };
        assert!(w[0].ends_with(what), "{}", w[0]);
        // One other day: it trains whole, the disputed day is the test.
        let s = all_held(&[D2]);
        let p = plan(&s, &o).unwrap();
        assert_apart(&s, &p);
        assert_eq!(p.heldout.len(), 25);
        assert_eq!(train_days(&s, &p), set(["gate/2026-10-02"]));
        assert!(says(&p, "one camera on one day").is_empty());
        assert_eq!(says(&p, "every other day is used for training").len(), 1);
    }
    // With public frames the exports' split stays, and the public frames train alone.
    let mut public = src("pub", vec![fr(UNKNOWN, UNKNOWN, "p", 30, "person", TRAIN)]);
    public.public = Some(Public {
        id: "pub".into(),
        license: "cc".into(),
    });
    let [a, b] = all_held(&[D2]);
    let s = [a, b, public];
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(p.heldout.len(), 35);
    assert!(own(&s, &p).is_empty());
    let w = says(&p, "disagree");
    assert!(
        w[0].contains("no frame of your own is left to train on"),
        "{}",
        w[0]
    );
}

#[test]
fn nothing_left_to_train_names_the_days_and_the_export_to_leave_out() {
    let e = format!("{:#}", plan(&all_held(&[]), &opts()).unwrap_err());
    assert_eq!(
        e,
        "no training frame has a box of the classes [\"car\", \"person\"], because the \
         exports disagree about 1 camera day(s), which are then used for testing only: \
         gate/2026-10-01 (for testing in a, for training in b). Leave out a: the run then trains on \
         the other export(s). Or export again with one split that has these days in training, \
         and leave out the exports it replaces"
    );
    // With no held-out share a run need not be tested on anything: the advice stands.
    let none = Options {
        heldout_share: 0.0,
        ..opts()
    };
    let e = format!("{:#}", plan(&all_held(&[]), &none).unwrap_err());
    assert!(e.contains(" Leave out a: "), "{e}");
    // Each export trains on the day the other holds out: either alone trains, without `a` on more.
    let s = [
        src(
            "a",
            vec![
                fr("gate", D1, "a", 10, "person", HELD),
                fr("gate", D2, "a", 10, "person", TRAIN),
            ],
        ),
        src(
            "b",
            vec![
                fr("gate", D1, "b", 30, "person", TRAIN),
                fr("gate", D2, "b", 10, "person", HELD),
            ],
        ),
    ];
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(
        e.contains(
            "2 camera day(s), which are then used for testing only: gate/2026-10-01 (for testing \
             in a, for training in b); gate/2026-10-02 (for testing in b, for training in a). \
             Leave out a: "
        ),
        "{e}"
    );
    // The day's objects are all in the export that holds it out: leaving that one out would not
    // help, the other one does.
    let s = [
        src(
            "a",
            vec![
                fr("gate", D1, "a", 10, "person", HELD),
                fr("gate", D1, "t", 10, "person", TRAIN),
            ],
        ),
        src("b", vec![fr("gate", D1, "b", 15, "", TRAIN)]),
    ];
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(e.contains("Leave out b: "), "{e}");
    // Two exports hold it out: only without the third do the others agree.
    let s = [
        src("a", vec![fr("gate", D1, "a", 10, "person", HELD)]),
        src("b", vec![fr("gate", D1, "b", 10, "person", HELD)]),
        src("c", vec![fr("gate", D1, "c", 10, "person", TRAIN)]),
    ];
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(e.contains("Leave out c: "), "{e}");
    // Two on each side: none to leave out, but `b` alone trains, and on the most frames.
    let four = |n: usize| {
        [
            src("a", vec![fr("gate", D1, "a", n, "person", HELD)]),
            src("b", vec![fr("gate", D1, "b", 3 * n, "person", TRAIN)]),
            src("c", vec![fr("gate", D1, "c", n, "person", HELD)]),
            src("d", vec![fr("gate", D1, "d", n, "person", TRAIN)]),
        ]
    };
    let e = format!("{:#}", plan(&four(10), &opts()).unwrap_err());
    assert!(
        e.ends_with(
            "Use only b: the run then trains on its frames. Or export again with one split that \
             has these days in training, and leave out the exports it replaces"
        ),
        "{e}"
    );
    // One frame each: no run of them could be tested, so no export is named.
    let s = [
        src("a", vec![fr("gate", D1, "a", 1, "person", HELD)]),
        src("b", vec![fr("gate", D1, "b", 1, "person", TRAIN)]),
    ];
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(
        e.ends_with(
            "for training in b). Review frames of these classes from other camera days, or export \
             again with one split that has these days in training, and leave out the exports it \
             replaces"
        ),
        "{e}"
    );
    // Without `a` one frame is left, which trains with nothing to test on: `b` is named.
    let s = [
        src("a", vec![fr("gate", D1, "a", 2, "person", HELD)]),
        src("b", vec![fr("gate", D1, "b", 1, "person", TRAIN)]),
    ];
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(e.contains("Leave out b: "), "{e}");
    // Not the dispute's doing: the usual words.
    let mut s = split_between_two();
    s[1].frames.iter_mut().for_each(|f| f.boxes.clear());
    s[0].frames
        .iter_mut()
        .filter(|f| f.split == TRAIN)
        .for_each(|f| f.boxes.clear());
    let e = format!("{:#}", plan(&s, &opts()).unwrap_err());
    assert!(e.contains("review more frames with objects"), "{e}");
    assert!(!e.contains("disagree"), "{e}");
}

/// The error blames the dispute only for frames that would have trained without it: in the run's
/// scenes, without an ignore region or an untrained label where those leave a frame out.
#[test]
fn frames_that_would_not_train_anyway_are_not_the_disputes_doing() {
    let person = Options {
        classes: Some(vec!["person".into()]),
        ..opts()
    };
    let region = |f: &mut Frame| f.ignore = f.boxes.clone();
    let car = |f: &mut Frame| {
        f.boxes.push(YoloBox {
            class: "car".into(),
            ..f.boxes[0].clone()
        });
    };
    let night = |f: &mut Frame| f.scene = Some("night".into());
    type Change<'a> = &'a dyn Fn(&mut Frame);
    let cases: [(&str, Change<'_>, Options, Options); 3] = [
        (
            "scene",
            &night,
            Options {
                scene: SceneFilter::NIGHT_IR,
                ..person.clone()
            },
            Options {
                scene: SceneFilter::DAY,
                ..person.clone()
            },
        ),
        (
            "ignore regions",
            &region,
            person.clone(),
            Options {
                ignore: IgnoreMode::DropFrame,
                ..person.clone()
            },
        ),
        (
            "excluded class",
            &car,
            person.clone(),
            Options {
                excluded: Excluded::DropFrame,
                ..person.clone()
            },
        ),
    ];
    for (what, change, trains, does_not) in cases {
        let mut s = all_held(&[]);
        s[1].frames.iter_mut().for_each(change);
        let e = format!("{:#}", plan(&s, &trains).unwrap_err());
        assert!(e.contains("disagree"), "{what}: {e}");
        let e = format!("{:#}", plan(&s, &does_not).unwrap_err());
        assert!(!e.contains("disagree"), "{what}: {e}");
        assert!(e.contains("review more frames with objects"), "{what}: {e}");
    }
}

#[test]
fn no_held_out_share_still_tests_on_a_disputed_day_only() {
    let o = Options {
        heldout_share: 0.0,
        ..opts()
    };
    let s = split_between_two();
    let p = plan(&s, &o).unwrap();
    assert_eq!(p.heldout.len(), 25);
    assert_apart(&s, &p);
}

#[test]
fn a_disputed_day_is_never_validated_on() {
    for seed in 0..30 {
        let s = split_between_two();
        let p = plan(&s, &Options { seed, ..opts() }).unwrap();
        assert!(!p.stats.valid_groups.is_empty());
        assert_apart(&s, &p);
    }
}

#[test]
fn the_warning_names_ten_days_and_counts_the_rest() {
    let day = |i: usize| format!("2026-09-{i:02}");
    let s = [
        src(
            "a",
            (1..=12)
                .map(|i| fr("gate", &day(i), "a", 2, "person", HELD))
                .chain([other_days()])
                .collect(),
        ),
        src(
            "b",
            (1..=12)
                .map(|i| fr("gate", &day(i), "b", 3, "person", TRAIN))
                .collect(),
        ),
    ];
    let p = plan(&s, &opts()).unwrap();
    assert_eq!(stat(&p, "disputed_moved"), 36);
    let w = says(&p, "disagree");
    assert!(
        w[0].contains("gate/2026-09-10 and 2 more (for testing in a, for training in b)"),
        "{}",
        w[0]
    );
    assert!(!w[0].contains("2026-09-11"), "{}", w[0]);
    // Ten over all the groups of exports, not in each.
    let many = |cam: &str, tag: &str, n: usize, split: SplitHint| -> Vec<Frame> {
        (1..=n)
            .flat_map(|i| fr(cam, &day(i), tag, 1, "person", split))
            .collect()
    };
    let s = [
        src(
            "a",
            vec![
                many("c1", "a", 8, HELD),
                many("c2", "a", 5, HELD),
                other_days(),
            ],
        ),
        src(
            "b",
            vec![many("c1", "b", 8, TRAIN), many("c3", "b", 3, HELD)],
        ),
        src(
            "c",
            vec![many("c2", "c", 5, TRAIN), many("c3", "c", 3, TRAIN)],
        ),
    ];
    let p = plan(&s, &opts()).unwrap();
    let w = says(&p, "disagree");
    assert!(
        w[0].contains(
            "c1/2026-09-08 (for testing in a, for training in b); c2/2026-09-01, c2/2026-09-02 and \
             3 more (for testing in a, for training in c); 3 day(s) (for testing in b, for \
             training in c)"
        ),
        "{}",
        w[0]
    );
}

/// A class whose boxes are held out for a disputed day says so, with numbers that add up: every
/// box of the class there counts, also those of the export that holds the day out.
#[test]
fn a_class_only_on_disputed_days_says_so() {
    let mut s = split_between_two();
    for x in &mut s {
        for f in x.frames.iter_mut().filter(|f| f.camera == "gate") {
            f.boxes.iter_mut().for_each(|b| b.class = "car".into());
        }
    }
    let p = plan(&s, &opts()).unwrap();
    let w = says(&p, "class 'car' has no training box");
    assert_eq!(
        w,
        [
            "class 'car' has no training box: its 25 box(es) are only on camera days the exports \
             disagree about, which are used for testing only, so the model cannot learn it; \
             review frames with it from other camera days, or export again with one split that \
             has these boxes in training, and leave out the exports it replaces"
        ]
    );
    // Some on a day the exports agree to hold out.
    s[0].frames.extend(fr("pond", D1, "p", 7, "car", HELD));
    let p = plan(&s, &opts()).unwrap();
    let w = says(&p, "class 'car' has no training box");
    assert!(
        w[0].contains(
            "its 32 box(es) are only in held-out frames: 25 on camera days the exports disagree \
             about (used for testing only), 7 on others, so the model cannot learn it"
        ),
        "{}",
        w[0]
    );
}

/// `dataset.json` records the dispute, and one of an older run (without the fields) still reads.
#[test]
fn dataset_json_records_the_dispute_and_an_older_one_reads() {
    let t = tmp("disputed-json");
    let mut s = split_between_two();
    for x in &mut s {
        let dir = t.0.join(&x.dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in &mut x.frames {
            f.image = dir.join(f.image.file_name().unwrap());
            std::fs::write(&f.image, f.image.to_string_lossy().as_bytes()).unwrap();
        }
        x.dir = dir;
    }
    let o = opts();
    let p = plan(&s, &o).unwrap();
    let out = t.0.join("data");
    write(&s, &p, &o, &out).unwrap();
    let file = out.join("dataset.json");
    let mut v: serde_json::Value = serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
    assert_eq!(v["stats"]["disputed_moved"], 15);
    assert_eq!(v["stats"]["disputed_days"][0]["day"], "gate/2026-10-01");
    let read = read_prepared(&out).unwrap();
    assert!(read.warnings.iter().any(|w| w.contains("disagree")));
    let stats = v["stats"].as_object_mut().unwrap();
    stats.remove("disputed_moved");
    stats.remove("disputed_days");
    std::fs::write(&file, serde_json::to_vec(&v).unwrap()).unwrap();
    assert_eq!(read_prepared(&out).unwrap(), read);
}
