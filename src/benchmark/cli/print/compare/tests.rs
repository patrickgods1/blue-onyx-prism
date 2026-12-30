//! Tests of the comparing tables ([`super`]): the p95 cell of a burst, the ranks, flags and the note of
//! the Compare view.

use super::*;

/// The p95 a Compare row shows is the one the speed budget is judged on: once burst requests
/// were sent never the idle time, also when nothing was answered.
#[test]
fn the_p95_cell_never_shows_the_idle_time_of_a_burst_nobody_answered() {
    use crate::benchmark::burst::BurstResult;
    use crate::benchmark::eval::compare::{BurstSpeed, FirstLoad, Speed};
    let speed = |burst: Option<BurstResult>| {
        let burst = burst.as_ref().map(BurstSpeed::of);
        Speed {
            p50_ms: Some(30.0),
            p95_ms: Some(40.0),
            p99_ms: None,
            frames: 10,
            decode_ms: 0.0,
            preprocess_ms: 0.0,
            infer_ms: 0.0,
            postprocess_ms: 0.0,
            burst_p95_ms: burst.as_ref().and_then(|b| b.p95_ms),
            burst,
            first_load: FirstLoad {
                compile_ms: 0.0,
                warmup_ms: 0.0,
                cache: String::new(),
            },
        }
    };
    let burst = |requests, answered| {
        let mut b = BurstResult {
            requests,
            answered,
            ..BurstResult::default()
        };
        b.latency_ms.p95 = 480.0;
        Some(b)
    };
    assert_eq!(p95_cell(&speed(None)), "40.0");
    assert_eq!(p95_cell(&speed(burst(96, 96))), "480.0b");
    // It did not load: nothing was sent.
    assert_eq!(p95_cell(&speed(burst(0, 0))), "40.0");
    assert_eq!(p95_cell(&speed(burst(96, 0))), "no answer");
}

/// The Compare view of the stored fixture: three rows.
fn view() -> CompareView {
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    let v = crate::benchmark::cli::compare_view(
        &crate::config::Config::default(),
        &results,
        &preds,
        &Default::default(),
        &Default::default(),
        Default::default(),
    );
    assert_eq!(v.rows.len(), 3, "{}", v.headline);
    v
}

/// The line of row `i`.
fn row_line(v: &CompareView, i: usize) -> String {
    let head = |l: &String| l.contains("flags");
    let lines = compare_lines(v);
    let first = lines.iter().position(head).unwrap() + 1;
    lines[first + i].clone()
}

/// N58: only a row that is judged and meets the goal has a rank, as on the page.
#[test]
fn a_row_that_is_not_ranked_has_a_dash() {
    let mut v = view();
    for (block, want) in [
        (Block::Ok, "2"),
        (Block::TooSlow, "-"),
        (Block::Unmet, "-"),
        (Block::Unfair, "-"),
    ] {
        v.rows[0].block = block;
        v.rows[0].rank = 2;
        let line = row_line(&v, 0);
        let rank = line.split_whitespace().next();
        assert_eq!(rank, Some(want), "{block:?}: {line}");
    }
}

/// N58: "cross-validated" is said only of figures that are.
#[test]
fn figures_on_the_frames_of_the_pick_are_not_called_cross_validated() {
    let mut v = view();
    let validated = |v: &CompareView| compare_lines(v).join("\n").contains("are cross-validated");
    assert!(validated(&v));
    v.rows[0].folds = 0;
    assert!(validated(&v));
    let all = compare_lines(&v).join("\n");
    assert!(all.contains("In the rows with too little data"), "{all}");
    assert!(row_line(&v, 0).contains("counted on the frames it was picked on"));
    assert!(!row_line(&v, 1).contains("counted on the frames"));
    v.rows[1].partly_in_sample = true;
    assert!(row_line(&v, 1).contains("partly on frames the pick saw"));
    for r in &mut v.rows {
        r.folds = 0;
    }
    assert!(!validated(&v));
    // A metric that needs no threshold is not what the note speaks of.
    v.goal.rank_only = true;
    let all = compare_lines(&v).join("\n");
    assert!(
        all.contains("Recall, precision and false alerts are"),
        "{all}"
    );
    assert!(!row_line(&v, 0).contains("picked on"));
}

/// C5: "trained on these frames" only where that is known.
#[test]
fn an_unknown_training_is_not_called_trained_here() {
    let mut v = view();
    v.rows[0].flags.trained_here = true;
    assert!(row_line(&v, 0).contains("trained on these frames"));
    v.rows[0].flags.unknown_seen = Some("its lists cannot be read".into());
    let line = row_line(&v, 0);
    assert!(
        line.contains("training unknown: its lists cannot be read"),
        "{line}"
    );
    assert!(!line.contains("trained on these frames"), "{line}");
}

/// N58: the page's ±, the side of the interval that is farther from the value.
#[test]
fn the_plus_minus_is_the_larger_side() {
    let e = |low, high| crate::benchmark::eval::stats::Estimate {
        value: 0.8,
        low: Some(low),
        high: Some(high),
    };
    assert_eq!(estimate_text(Some(&e(0.7, 0.82))), "0.800 ± 0.100");
    assert_eq!(estimate_text(Some(&e(0.78, 0.9))), "0.800 ± 0.100");
    // Both ends on the value.
    assert_eq!(estimate_text(Some(&e(0.8, 0.8))), "0.800 ± 0.000");
}

/// N58, P17: the line of a pick says on which frames its figure was counted, and when its model was
/// trained on them.
#[test]
fn the_pick_says_where_it_was_checked() {
    use crate::benchmark::cli::print::cv_pick_line;
    use crate::benchmark::eval::tune::{Request, build};
    let (results, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    let mut t = build(
        &results,
        &preds,
        Request {
            model: "ipcam-general",
            device: None,
            set: None,
            goal: &Default::default(),
            weights: Default::default(),
            saved: None,
        },
    )
    .unwrap();
    assert!(t.folds > 0 && !t.partly_in_sample);
    assert!(cv_pick_line(&t).contains("checked on frames the pick never saw"));
    t.partly_in_sample = true;
    assert!(cv_pick_line(&t).contains("checked partly on frames the pick saw"));
    t.folds = 0;
    let line = cv_pick_line(&t);
    assert!(
        line.contains("counted on the frames it was picked on"),
        "{line}"
    );
    assert!(
        !line.contains("0 folds") && !line.contains("out of fold"),
        "{line}"
    );
    let why = crate::benchmark::combos::PICK_TRAINED;
    assert!(!line.contains(why), "{line}");
    t.trained_on = Some(why.into());
    assert_eq!(cv_pick_line(&t).matches(why).count(), 1);
}

/// W4, N56: the terminal says which classes are counted and what the folds are made of, as the page does.
#[test]
fn the_notes_name_the_classes_and_the_groups() {
    let mut v = view();
    v.set.as_mut().unwrap().group_unit = "camera days and single images".into();
    let all = compare_lines(&v).join("\n");
    assert!(
        all.contains("cross-validated over camera days and single images: "),
        "{all}"
    );
    let classes = v.set.as_ref().unwrap().classes.join(", ");
    assert!(
        all.contains(&format!(
            "  Counted: {classes}: the classes every model here has."
        )),
        "{all}"
    );
    v.goal.classes = vec!["person".into()];
    let all = compare_lines(&v).join("\n");
    assert!(all.contains("limited to the goal's"), "{all}");
}
