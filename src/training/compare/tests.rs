//! Tests of the comparison of runs ([`super`]): the rows, best columns, the routed row, the order
//! and the warnings.

use super::*;

fn ap(v: f64) -> SceneAp {
    SceneAp {
        ap50: Some(v + 0.2),
        ap50_95: Some(v),
        images: 10,
        ap_basis: None,
    }
}

fn run(name: &str, scene: SceneFilter, day: f64, night: f64, ir: f64, ms: f64) -> CompareRun {
    let by_scene = [
        ("day", day),
        ("night", night),
        ("ir", ir),
        ("all", (day + night + ir) / 3.0),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), ap(v)))
    .collect();
    CompareRun {
        name: name.into(),
        seed: None,
        model: "yolo26n".into(),
        scene,
        classes: vec!["person".into()],
        rename: BTreeMap::new(),
        excluded: Excluded::Background,
        ignore: Some(IgnoreMode::Background),
        negative_share: Some(0.15),
        static_cap: Some(20),
        workers: Some(2),
        balance: Balance::default(),
        best_epoch: Some(12),
        stopped_epoch: Some(27),
        select_metric: SelectMetric::Map,
        select_classes: None,
        bench: Some(BenchSummary {
            ms_p50: Some(ms),
            by_scene,
            in_scope: Some(ap(day)),
            heldout_fingerprint: Some("abc".into()),
            ..BenchSummary::default()
        }),
    }
}

#[test]
fn rows_best_columns_and_the_routed_row() {
    let runs = [
        run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0),
        run("night-a", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.45, 11.0),
        run("custom-a", SceneFilter::ALL_SCENES, 0.55, 0.4, 0.5, 9.0),
    ];
    let c = compare(&runs);
    assert!(c.comparable);
    assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    assert_eq!(c.rows.len(), 4);
    assert_eq!(c.best_per_column["day"], 0);
    assert_eq!(c.best_per_column["night"], 1);
    assert_eq!(c.best_per_column["ir"], 2);
    assert_eq!(c.best_per_column["ms_p50"], 2);
    assert_eq!(c.best_per_column["night_ap50"], 1);
    let routed = &c.rows[3];
    assert!(routed.routed);
    assert_eq!(routed.name, "day-a + night-a");
    assert_eq!(routed.scene, "day + night+ir routed");
    assert_eq!(routed.day.ap50_95, Some(0.6));
    assert_eq!(routed.night.ap50_95, Some(0.5));
    assert_eq!(routed.ir.ap50_95, Some(0.45));
    assert_eq!(routed.all.ap50_95, None, "no invented combined AP");
    assert_eq!(c.rows[0].best_epoch, Some(12));
    let t = c.render_text();
    assert!(t.contains("0.600*"), "{t}");
    assert!(t.contains("best 12/27"), "{t}");
    assert!(t.contains("day-a + night-a"), "{t}");
}

/// `run` with alerting figures at threshold 0.5.
fn alerting(mut r: CompareRun, person: f64, vehicle: f64, alerts: usize) -> CompareRun {
    let b = r.bench.as_mut().unwrap();
    b.threshold = Some(0.5);
    b.person_recall = Some(person);
    b.vehicle_recall = Some(vehicle);
    b.empty_frames = Some(130);
    b.empty_frame_alerts = Some(alerts);
    r
}

#[test]
fn best_first_is_person_then_vehicle_recall_then_ap_with_missing_last() {
    let k = |p: Option<f64>, v: Option<f64>, a: Option<f64>| -> BestKeys { [p, v, a] };
    let keys = [
        k(Some(0.8), Some(0.5), Some(0.30)),
        k(Some(0.9), Some(0.1), Some(0.10)),
        k(Some(0.8), Some(0.7), Some(0.20)),
        k(None, Some(0.99), Some(0.99)),
        k(Some(0.8), Some(0.7), Some(0.25)),
        k(Some(f64::NAN), None, None),
        k(Some(0.8), None, Some(0.9)),
        k(Some(0.8), Some(0.5), Some(0.30)),
    ];
    // Person R first; equal person R: vehicle R; equal both: AP50-95; a missing figure after
    // the present ones (NaN counts as missing); an exact tie keeps the given order.
    assert_eq!(best_order_by(&keys), [1, 4, 2, 0, 7, 6, 3, 5]);
    assert!(best_order_by(&[]).is_empty());
    // From a benchmark summary: person R, vehicle R, AP50-95 on every held-out frame.
    let b = alerting(run("x", SceneFilter::DAY, 0.6, 0.3, 0.3, 10.0), 0.7, 0.4, 3).bench;
    let got = best_keys(b.as_ref());
    assert_eq!((got[0], got[1]), (Some(0.7), Some(0.4)));
    assert!((got[2].unwrap() - 0.4).abs() < 1e-9);
    assert_eq!(best_keys(None), [None; 3]);
}

#[test]
fn the_comparison_best_order_leaves_routed_rows_out() {
    let runs = [
        alerting(
            run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0),
            0.5,
            0.5,
            1,
        ),
        alerting(
            run("night-a", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.45, 11.0),
            0.9,
            0.2,
            1,
        ),
        run("custom-a", SceneFilter::ALL_SCENES, 0.55, 0.4, 0.5, 9.0),
    ];
    let c = compare(&runs);
    assert!(c.rows[3].routed);
    assert_eq!(best_order(&c), [1, 0, 2]);
}

#[test]
fn seeds_of_one_model_and_scene_get_a_mean_and_range_row() {
    let seeded = |name: &str, seed: u64, day: f64, ms: f64| {
        let mut r = run(name, SceneFilter::DAY, day, 0.2, 0.1, ms);
        r.seed = Some(seed);
        r
    };
    let runs = [
        seeded("a", 0, 0.40, 10.0),
        seeded("b", 1, 0.50, 12.0),
        seeded("c", 2, 0.60, 14.0),
        // Alone in its scene: no summary.
        {
            let mut r = run("d", SceneFilter::NIGHT_IR, 0.1, 0.5, 0.4, 10.0);
            r.seed = Some(0);
            r
        },
    ];
    let c = compare(&runs);
    // Four runs and the routed day + night row; summaries are not rows.
    assert_eq!(c.rows.len(), 5);
    assert_eq!(c.rows[1].seed, Some(1));
    assert_eq!(c.seed_summaries.len(), 1);
    let s = &c.seed_summaries[0];
    assert_eq!(s.label, "mean of 3 seeds");
    assert_eq!(s.runs, 3);
    let day = s.columns["day"];
    assert!((day.mean - 0.5).abs() < 1e-9 && day.min == 0.4 && day.max == 0.6);
    let ms = s.columns["ms_p50"];
    assert!((ms.mean - 12.0).abs() < 1e-9 && ms.min == 10.0 && ms.max == 14.0);
    // The best of a column is a run, never the summary.
    assert_eq!(c.best_per_column["day"], 2);
    let text = c.render_text();
    assert!(text.contains("a (seed 0)"), "{text}");
    assert!(text.contains("mean of 3 seeds"), "{text}");
    assert!(text.contains("0.500 (0.400-0.600)"), "{text}");
    // Runs without a seed make no summary.
    let plain = compare(&[
        run("x", SceneFilter::DAY, 0.4, 0.2, 0.1, 10.0),
        run("y", SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0),
    ]);
    assert!(plain.seed_summaries.is_empty());
}

#[test]
fn recall_and_false_alert_columns() {
    let runs = [
        alerting(
            run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0),
            0.39,
            0.8,
            9,
        ),
        alerting(
            run("night-a", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.45, 11.0),
            0.7,
            0.6,
            2,
        ),
        // An older run: no figures, never the best, dashes.
        run("old-a", SceneFilter::ALL_SCENES, 0.1, 0.1, 0.1, 12.0),
    ];
    let c = compare(&runs);
    assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    assert_eq!(c.best_per_column["person_recall"], 1);
    assert_eq!(c.best_per_column["vehicle_recall"], 0);
    assert_eq!(c.best_per_column["false_alerts"], 1, "lowest rate");
    let fa = c.rows[0].false_alerts.unwrap();
    assert_eq!((fa.text(), fa.rate()), ("9/130".into(), Some(9.0 / 130.0)));
    assert_eq!(c.rows[2].person_recall, None);
    assert_eq!(c.rows[2].false_alerts, None);
    // The routed row has none of them (they cover every held-out frame).
    let routed = c.rows.last().unwrap();
    assert!(routed.routed);
    assert_eq!(
        (routed.person_recall, routed.false_alerts, routed.threshold),
        (None, None, None)
    );
    let t = c.render_text();
    assert!(t.contains("at 0.50"), "{t}");
    assert!(t.contains("person R"), "{t}");
    assert!(t.contains("0.70*"), "{t}");
    assert!(t.contains("0.80*"), "{t}");
    assert!(t.contains("2/130*"), "{t}");
    assert!(
        t.lines()
            .any(|l| l.contains(" 9/130 ") && !l.contains("9/130*")),
        "{t}"
    );
    // A rate is compared, not the count: 3 of 300 beats 2 of 130.
    let mut more = runs.clone();
    let b = more[0].bench.as_mut().unwrap();
    b.empty_frames = Some(300);
    b.empty_frame_alerts = Some(3);
    assert_eq!(compare(&more).best_per_column["false_alerts"], 0);
    // No empty frames: no rate, no best.
    for r in more.iter_mut().take(2) {
        r.bench.as_mut().unwrap().empty_frames = Some(0);
        r.bench.as_mut().unwrap().empty_frame_alerts = Some(0);
    }
    assert!(!compare(&more).best_per_column.contains_key("false_alerts"));
    // Different thresholds warn.
    let mut other = runs.clone();
    other[1].bench.as_mut().unwrap().threshold = Some(0.4);
    let c = compare(&other);
    assert!(
        c.warnings.iter().any(|w| w
            == "the runs were benchmarked at different confidence thresholds \
                               (0.50 / 0.40): their recall and false alerts are not comparable"),
        "{:?}",
        c.warnings
    );
    assert!(c.render_text().contains("at each run's threshold"));
    // Serialized for `GET /v1/train/compare`.
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["rows"][0]["false_alerts"]["empty_frames"], 130);
    assert_eq!(v["rows"][0]["person_recall"], 0.39);
}

/// False person alerts on frames without a person: a lower-is-better rate column.
#[test]
fn person_false_alert_column() {
    let with = |name: &str, alerts: usize, frames: usize| {
        let mut r = alerting(
            run(name, SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0),
            0.8,
            0.8,
            1,
        );
        let b = r.bench.as_mut().unwrap();
        b.person_false_alerts = Some(alerts);
        b.person_free_frames = Some(frames);
        r
    };
    // 3 of 300 (1%) beats 2 of 100 (2%): the rate, not the count.
    let c = compare(&[
        with("a", 2, 100),
        with("b", 3, 300),
        run("old", SceneFilter::DAY, 0.1, 0.1, 0.1, 9.0),
    ]);
    assert_eq!(c.best_per_column["person_false_alerts"], 1);
    let pa = c.rows[1].person_false_alerts.unwrap();
    assert_eq!((pa.text(), pa.rate()), ("3/300".into(), Some(0.01)));
    assert_eq!(c.rows[2].person_false_alerts, None, "an older run");
    let t = c.render_text();
    assert!(t.contains("person FA"), "{t}");
    assert!(t.contains("3/300*"), "{t}");
    assert!(t.contains("person FA: frames without a person"), "{t}");
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["rows"][0]["person_false_alerts"]["frames"], 100);
    // Seed repeats get its mean and range.
    let mut s0 = with("s0", 2, 100);
    s0.seed = Some(0);
    let mut s1 = with("s1", 4, 100);
    s1.seed = Some(1);
    let c = compare(&[s0, s1]);
    let sp = c.seed_summaries[0].columns["person_false_alerts"];
    assert!((sp.mean - 0.03).abs() < 1e-12 && sp.min == 0.02 && sp.max == 0.04);
}

/// Runs whose AP averages different classes are warned about; unrecorded classes say nothing.
#[test]
fn runs_averaging_different_classes_warn() {
    use crate::benchmark::metrics::ApBasis;
    let based = |name: &str, classes: &[&str]| {
        let mut r = run(name, SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0);
        r.bench.as_mut().unwrap().ap_basis = Some(ApBasis {
            min_gt: 20,
            classes: classes.iter().map(|c| c.to_string()).collect(),
            fell_back: false,
        });
        r
    };
    let c = compare(&[
        based("a", &["person", "car"]),
        based("b", &["car", "person", "truck"]),
    ]);
    assert_eq!(
        c.warnings,
        [
            "the runs' AP averages different classes (car, person / car, person, truck): a \
                 class counts in the average only with at least 20 held-out objects, so their AP \
                 columns are not comparable"
        ]
    );
    // The same classes in another order, or a run of an older version: no warning.
    assert!(
        compare(&[
            based("a", &["person", "car"]),
            based("b", &["car", "person"])
        ])
        .warnings
        .is_empty()
    );
    let old = run("old", SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0);
    assert!(
        compare(&[based("a", &["person", "car"]), old])
            .warnings
            .is_empty()
    );
}

#[test]
fn no_routed_row_without_a_day_and_a_night_run() {
    let c = compare(&[
        run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0),
        run("custom-a", SceneFilter::ALL_SCENES, 0.5, 0.4, 0.5, 9.0),
    ]);
    assert!(c.rows.iter().all(|r| !r.routed));
    // A night-only run counts as the night side.
    let c = compare(&[
        run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0),
        run(
            "n-a",
            SceneFilter::new(false, true, false),
            0.1,
            0.5,
            0.2,
            10.0,
        ),
    ]);
    assert!(c.rows.last().unwrap().routed);
}

#[test]
fn mismatches_warn() {
    let mut b = run("night-a", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.4, 11.0);
    b.bench.as_mut().unwrap().heldout_fingerprint = Some("other".into());
    b.classes.push("car".into());
    b.excluded = Excluded::DropFrame;
    b.balance
        .axes
        .insert(crate::training::dataset::BalanceAxis::Class);
    let c = compare(&[run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0), b]);
    assert!(!c.comparable);
    assert_eq!(c.warnings.len(), 4, "{:?}", c.warnings);
    assert!(
        c.warnings
            .iter()
            .any(|w| w.contains("balance") && w.contains("off / class, strength 0.5")),
        "{:?}",
        c.warnings
    );
    assert!(
        c.render_text()
            .contains("warning: the runs were benchmarked")
    );
    // The ignore mode differs: said once; a run not started yet (no mode) says nothing.
    let mut d = run("night-b", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.4, 11.0);
    d.ignore = Some(IgnoreMode::DropFrame);
    let mut queued = run("night-c", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.4, 11.0);
    queued.ignore = None;
    let day = run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0);
    let c = compare(&[day.clone(), d, queued.clone()]);
    assert_eq!(
        c.warnings,
        [
            "the runs treat frames with an unsure or too-small object differently \
              (background / drop-frame): their training and validation frames differ, so AP \
              differences may come from that"
        ]
    );
    assert!(compare(&[day.clone(), queued.clone()]).warnings.is_empty());
    // Empty-frame share and static cap: said once each, only when known values differ.
    let mut s25 = run("day-b", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0);
    s25.negative_share = Some(0.25);
    s25.static_cap = Some(0);
    let c = compare(&[day.clone(), s25.clone()]);
    assert_eq!(
        c.warnings,
        [
            "the runs keep different shares of empty training frames (15% / 25%): their training frames differ, so differences in false alerts may come from that",
            "the runs cap static objects differently (20 / off): their training frames differ, so AP differences may come from that"
        ]
    );
    let mut unknown = day.clone();
    unknown.negative_share = None;
    unknown.static_cap = None;
    assert!(compare(&[unknown.clone(), day.clone()]).warnings.is_empty());
    assert!(compare(&[unknown, s25]).warnings.is_empty());
    // Worker counts: said when known counts differ (a record without one says nothing).
    let mut w0 = day.clone();
    w0.workers = Some(0);
    assert_eq!(
        compare(&[day.clone(), w0.clone()]).warnings,
        [
            "the runs used different numbers of data loader workers (2 / 0): each worker \
                 draws its own random augmentations, so even the same seed trained on other \
                 images; small AP differences may come from that"
        ]
    );
    let mut w_unknown = day.clone();
    w_unknown.workers = None;
    assert!(
        compare(&[day.clone(), w_unknown.clone()])
            .warnings
            .is_empty()
    );
    assert!(compare(&[w0, w_unknown]).warnings.is_empty());
    let mut same = day.clone();
    same.name = "day-c".into();
    assert!(compare(&[day, same]).warnings.is_empty());
    // A run without a benchmark is a row of dashes and never the best.
    let mut x = run("x", SceneFilter::DAY, 0.9, 0.9, 0.9, 1.0);
    x.bench = None;
    let c = compare(&[x, run("y", SceneFilter::DAY, 0.1, 0.1, 0.1, 5.0)]);
    assert!(c.comparable);
    assert_eq!(c.best_per_column["day"], 1);
    assert_eq!(c.rows[0].day.ap50_95, None);
}

/// `run` with `n` held-out random picks scored at AP50-95 `ap`.
fn picked(mut r: CompareRun, n: usize, ap: f64) -> CompareRun {
    r.bench.as_mut().unwrap().random = Some(SubsetScore {
        images: n,
        gt: 2 * n,
        ap50: Some(ap + 0.2),
        ap50_95: Some(ap),
        recall: Some(0.8),
        ap_basis: None,
    });
    r
}

#[test]
fn the_random_picks_column_needs_enough_frames_in_every_run() {
    let a = || run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0);
    let b = || run("all-a", SceneFilter::ALL_SCENES, 0.5, 0.4, 0.5, 9.0);
    // Every run at 50 or more: shown, with a best.
    let c = compare(&[picked(a(), 60, 0.31), picked(b(), 60, 0.42)]);
    assert!(c.random_column);
    assert!(c.warnings.is_empty(), "{:?}", c.warnings);
    assert_eq!(c.best_per_column["random"], 1);
    assert_eq!(c.rows[0].random.as_ref().unwrap().images, 60);
    let t = c.render_text();
    assert!(t.contains("in-scope  random"), "{t}");
    assert!(t.contains("0.420*"), "{t}");
    let v = serde_json::to_value(&c).unwrap();
    assert_eq!(v["random_column"], true);
    assert_eq!(v["rows"][1]["random"]["ap50_95"], 0.42);
    // Exactly the minimum is enough.
    let c = compare(&[
        picked(a(), MIN_RANDOM_HELDOUT, 0.31),
        picked(b(), MIN_RANDOM_HELDOUT, 0.42),
    ]);
    assert!(c.random_column);
    // One run under it: hidden everywhere, the rows keep their figures.
    let c = compare(&[picked(a(), 60, 0.31), picked(b(), 49, 0.42)]);
    assert!(!c.random_column);
    assert!(!c.best_per_column.contains_key("random"));
    let t = c.render_text();
    assert!(
        t.lines().nth(1).is_some_and(|h| !h.contains("random")),
        "{t}"
    );
    assert!(!t.contains("0.420"), "{t}");
    assert_eq!(c.rows[1].random.as_ref().unwrap().images, 49);
    assert_eq!(c.warnings.len(), 1, "60 / 49 differ: {:?}", c.warnings);
    // A run without any (an older version, or no random pick held out): hidden.
    let c = compare(&[picked(a(), 60, 0.31), b()]);
    assert!(!c.random_column);
    assert!(!compare(&[a(), b()]).random_column);
    // A run not benchmarked yet hides nothing; the routed row has none.
    let mut queued = b();
    queued.bench = None;
    let night = picked(
        run("night-a", SceneFilter::NIGHT_IR, 0.3, 0.5, 0.45, 11.0),
        60,
        0.2,
    );
    let c = compare(&[picked(a(), 60, 0.31), night, queued]);
    assert!(c.random_column);
    let routed = c.rows.last().unwrap();
    assert!(routed.routed && routed.random.is_none());
    assert_eq!(c.best_per_column["random"], 0);
    // Seed repeats: the column joins their mean only when shown.
    let seeded = |n: usize, seed: u64, ap: f64| {
        let mut r = picked(a(), n, ap);
        r.seed = Some(seed);
        r
    };
    let c = compare(&[seeded(60, 0, 0.3), seeded(60, 1, 0.4)]);
    let spread = c.seed_summaries[0].columns["random"];
    assert!((spread.mean - 0.35).abs() < 1e-9, "{spread:?}");
    let c = compare(&[seeded(60, 0, 0.3), seeded(40, 1, 0.4)]);
    assert!(!c.seed_summaries[0].columns.contains_key("random"));
}

/// N155: the same held-out frames scored on other labels (or on fewer images) do not compare. A run that
/// recorded none (an older version) says nothing, nor do runs of other classes.
#[test]
fn other_heldout_labels_do_not_compare() {
    let on = |name: &str, labels: Option<&str>| {
        let mut r = run(name, SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0);
        r.bench.as_mut().unwrap().heldout_labels = labels.map(str::to_string);
        r
    };
    let (a, b, old) = (on("a", Some("l1")), on("b", Some("l2")), on("old", None));
    for runs in [
        &[a.clone(), b.clone()][..],
        &[a.clone(), old.clone(), b][..],
    ] {
        let c = compare(runs);
        assert!(!c.comparable);
        assert_eq!(
            c.warnings,
            [
                "the runs were not all scored on the same held-out images and labels (labels were \
                 changed between them, or a run was scored on fewer images), so their AP is not \
                 comparable; queue the comparison again"
            ]
        );
    }
    for other in [on("b", Some("l1")), old] {
        let c = compare(&[a.clone(), other]);
        assert!(c.comparable && c.warnings.is_empty(), "{:?}", c.warnings);
    }
    let mut car = on("car", Some("l2"));
    car.classes = vec!["car".into()];
    assert!(compare(&[a, car]).comparable);
}

/// Runs on other held-out frames, or on other labels of them, have no best: no order, and no mark but
/// that of the time, which does not rest on them.
#[test]
fn runs_that_do_not_compare_have_no_best() {
    let on = |name: &str, frames: &str, labels: &str, ap: f64, ms: f64| {
        let r = run(name, SceneFilter::DAY, ap, 0.2, 0.1, ms);
        let mut r = picked(alerting(r, ap, ap, 1), 60, ap);
        let b = r.bench.as_mut().unwrap();
        b.heldout_fingerprint = Some(frames.into());
        b.heldout_labels = Some(labels.into());
        r
    };
    let a = on("a", "f1", "l1", 0.3, 10.0);
    let c = compare(&[a.clone(), on("b", "f1", "l1", 0.6, 11.0)]);
    assert_eq!(best_order(&c), [1, 0]);
    assert!(c.render_text().contains("0.600*"), "{}", c.render_text());
    for (frames, labels) in [("f2", "l1"), ("f1", "l2")] {
        let c = compare(&[a.clone(), on("b", frames, labels, 0.6, 11.0)]);
        assert!(!c.comparable);
        let marked: Vec<_> = c.best_per_column.iter().collect();
        assert_eq!(marked, [(&"ms_p50".to_string(), &0)]);
        assert!(best_order(&c).is_empty());
        let t = c.render_text();
        let (_, table) = t.split_once('\n').unwrap();
        assert!(
            table.contains("10.0*") && table.matches('*').count() == 1,
            "{t}"
        );
    }
}

#[test]
fn differing_random_pick_counts_warn() {
    let a = picked(run("day-a", SceneFilter::DAY, 0.6, 0.2, 0.1, 10.0), 60, 0.3);
    let b = picked(run("day-b", SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0), 58, 0.4);
    let c = compare(&[a.clone(), b]);
    assert_eq!(
        c.warnings,
        [
            "the runs have different numbers of random picks among their held-out frames \
                 (60 / 58): the label files changed between their exports, so their random-pick \
                 scores are not comparable; queue the comparison again"
        ]
    );
    assert!(c.comparable, "the rest of the table still compares");
    assert!(c.random_column, "both have enough: shown, with the warning");
    // A run without random picks is no count.
    let plain = run("day-c", SceneFilter::DAY, 0.5, 0.2, 0.1, 10.0);
    assert!(compare(&[a, plain]).warnings.is_empty());
}

#[test]
fn runs_picking_over_different_classes_warn() {
    let a = run("a", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0);
    let mut b = run("b", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0);
    let same = compare(&[a.clone(), b.clone()]);
    assert!(
        !same
            .warnings
            .iter()
            .any(|w| w.contains("over different classes"))
    );
    b.select_classes = Some(vec!["car".into(), "person".into()]);
    let c = compare(&[a, b]);
    let w = c
        .warnings
        .iter()
        .find(|w| w.contains("over different classes"))
        .expect("a warning");
    assert!(w.contains("every class / car, person"), "{w}");
    assert!(w.contains("20 validation boxes"), "{w}");
}

#[test]
fn every_setting_warning_in_order_and_its_dedupe_rule() {
    use crate::training::dataset::BalanceAxis;
    let a = run("a", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0);
    let mut b = run("b", SceneFilter::DAY, 0.4, 0.4, 0.4, 10.0);
    b.bench.as_mut().unwrap().heldout_fingerprint = None;
    b.classes.push("car".into());
    b.rename.insert("truck".into(), "car".into());
    b.rename.insert("bike".into(), String::new());
    b.excluded = Excluded::DropFrame;
    b.ignore = Some(IgnoreMode::DropFrame);
    b.negative_share = Some(0.25);
    b.static_cap = Some(0);
    b.balance.axes.insert(BalanceAxis::Class);
    b.balance.axes.insert(BalanceAxis::Camera);
    b.select_classes = Some(vec!["person".into()]);
    b.workers = Some(4);
    b.select_metric = SelectMetric::F2;
    let mut a = a;
    a.bench.as_mut().unwrap().threshold = Some(0.4);
    a.bench.as_mut().unwrap().ap_basis = Some(crate::benchmark::metrics::ApBasis {
        min_gt: 10,
        classes: vec!["person".into(), "car".into()],
        fell_back: false,
    });
    b.bench.as_mut().unwrap().threshold = Some(0.55);
    b.bench.as_mut().unwrap().ap_basis = Some(crate::benchmark::metrics::ApBasis {
        min_gt: 10,
        classes: vec!["person".into()],
        fell_back: false,
    });
    let c = compare(&[a.clone(), b.clone()]);
    assert!(c.comparable);
    assert_eq!(c.warnings, every_warning(), "{:#?}", c.warnings);

    // Thresholds are told apart as numbers, then printed to two places: 0.501 and 0.502
    // warn as "0.50 / 0.50".
    let (mut t1, mut t2) = (run("t1", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0), a.clone());
    t2.name = "t2".into();
    t1.bench.as_mut().unwrap().ap_basis = a.bench.as_ref().unwrap().ap_basis.clone();
    t1.bench.as_mut().unwrap().threshold = Some(0.501);
    t2.bench.as_mut().unwrap().threshold = Some(0.502);
    assert_eq!(
        compare(&[t1, t2]).warnings,
        [
            "the runs were benchmarked at different confidence thresholds (0.50 / 0.50): \
                 their recall and false alerts are not comparable"
        ]
    );
    // The empty-frame share is told apart as printed: 15.1% and 15.2% are both "15%".
    let (mut n1, mut n2) = (a.clone(), a.clone());
    n1.negative_share = Some(0.151);
    n2.negative_share = Some(0.152);
    assert!(compare(&[n1, n2]).warnings.is_empty());
    // Balancing warns when the settings differ, even when they read the same ("off").
    let (b1, mut b2) = (a.clone(), a.clone());
    b2.balance.strength = 1.0;
    assert_eq!(b1.balance.describe(), b2.balance.describe());
    assert_eq!(
        compare(&[b1, b2]).warnings,
        [
            "the runs balance their training frames differently (off): AP differences may \
                 come from the balancing"
        ]
    );
}

#[test]
fn distinct_keeps_first_seen_order_and_warn_if_mixed_needs_two() {
    assert_eq!(distinct([3, 1, 3, 2, 1]), [3, 1, 2]);
    assert_eq!(distinct([0.501_f32, 0.502, 0.501]), [0.501, 0.502]);
    assert!(distinct(Vec::<u8>::new()).is_empty());
    let mut w = Vec::new();
    warn_if_mixed(&mut w, &["a".into()], |l| format!("({l})"));
    assert!(w.is_empty());
    warn_if_mixed(&mut w, &["a".into(), "b".into()], |l| format!("({l})"));
    assert_eq!(w, ["(a / b)"]);
}

/// What [`every_setting_warning_in_order_and_its_dedupe_rule`] pins: every warning of two
/// runs that differ in everything, in their order.
fn every_warning() -> Vec<String> {
    let min = crate::benchmark::metrics::MIN_CLASS_GT;
    vec![
        "b recorded no held-out fingerprint (an older version): the held-out frames may differ"
            .to_string(),
        "the runs train different classes: AP is averaged over different classes".into(),
        "the runs merge classes differently (bike \u{2192} dropped on 1 of 2, truck \u{2192} car \
             on 1 of 2)"
            .into(),
        "the runs treat objects of untrained classes differently (background / frame left out)"
            .into(),
        "the runs treat frames with an unsure or too-small object differently (background / \
             drop-frame): their training and validation frames differ, so AP differences may come \
             from that"
            .into(),
        "the runs keep different shares of empty training frames (15% / 25%): their training \
             frames differ, so differences in false alerts may come from that"
            .into(),
        "the runs cap static objects differently (20 / off): their training frames differ, so \
             AP differences may come from that"
            .into(),
        "the runs were benchmarked at different confidence thresholds (0.40 / 0.55): their \
             recall and false alerts are not comparable"
            .into(),
        "the runs balance their training frames differently (off / class+camera, strength \
             0.5, max 4x): AP differences may come from the balancing"
            .into(),
        format!(
            "the runs' AP averages different classes (car, person / person): a class counts in \
                 the average only with at least {min} held-out objects, so their AP columns are \
                 not comparable"
        ),
        format!(
            "the runs picked their best epoch over different classes (every class / person): \
                 a class counts only with at least {min} validation boxes, so their best epochs \
                 were chosen on different evidence"
        ),
        "the runs used different numbers of data loader workers (2 / 4): each worker draws \
             its own random augmentations, so even the same seed trained on other images; small \
             AP differences may come from that"
            .into(),
        "the runs picked their best epoch by different metrics (mAP / F2): AP differences may \
             come from that choice"
            .into(),
    ]
}

#[test]
fn runs_selected_by_different_metrics_are_marked() {
    let same = compare(&[
        run("a", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0),
        run("b", SceneFilter::DAY, 0.4, 0.4, 0.4, 10.0),
    ]);
    assert!(same.warnings.is_empty(), "{:?}", same.warnings);
    assert_eq!(same.rows[0].selected_by(), "");
    assert!(same.render_text().contains("best 12/27"));
    let mut b = run("b", SceneFilter::DAY, 0.4, 0.4, 0.4, 10.0);
    b.select_metric = SelectMetric::F2;
    let c = compare(&[run("a", SceneFilter::DAY, 0.5, 0.5, 0.5, 10.0), b]);
    assert_eq!(c.warnings.len(), 1);
    assert!(
        c.warnings[0].contains("different metrics (mAP / F2)"),
        "{:?}",
        c.warnings
    );
    assert_eq!(c.rows[1].select_metric, Some(SelectMetric::F2));
    assert_eq!(c.rows[1].selected_by(), " by F2");
    let text = c.render_text();
    assert!(text.contains("best 12 by F2/27"), "{text}");
    let json = serde_json::to_value(&c).unwrap();
    assert_eq!(json["rows"][1]["select_metric"], "f2");
}
