//! Tests of the ranks and rank groups ([`super`]): the paired difference, who joins a leader, and
//! the rows that come last.

use super::*;

fn draws(centre: f64, spread: f64) -> Vec<Option<f64>> {
    (0..200)
        .map(|i| Some(centre + spread * (f64::from(i % 21) - 10.0) / 10.0))
        .collect()
}

#[test]
fn rank_groups_follow_the_paired_difference() {
    let a = draws(0.80, 0.01);
    let b = draws(0.795, 0.03); // not clearly worse than a
    let c = draws(0.60, 0.01); // clearly worse than a
    let d = draws(0.598, 0.02); // not clearly worse than c
    let slow = draws(0.95, 0.01);
    let row = |m: f64, r: &[Option<f64>]| -> (f64, Vec<Option<f64>>) { (m, r.to_vec()) };
    let data = [
        row(0.60, &c),
        row(0.80, &a),
        row(0.95, &slow),
        row(0.795, &b),
        row(0.598, &d),
    ];
    let mut rows: Vec<Rankable<'_>> = data
        .iter()
        .map(|(m, r)| Rankable {
            metric: Some(*m),
            resampled: r,
            too_slow: false,
            unmet: false,
            unfair: false,
            p95_ms: Some(100.0),
        })
        .collect();
    rows[2].too_slow = true;
    let (order, places) = rank(&rows);
    assert_eq!(order, [1, 3, 0, 4, 2]);
    let ranks: Vec<usize> = order.iter().map(|&i| places[i].rank).collect();
    // a and b share rank 1; c is clearly worse: rank 3 with d; the slow row after them.
    assert_eq!(ranks, [1, 1, 3, 3, 5]);
    assert_eq!(places[4].leader, 0);
    assert_eq!(places[2].block, Block::TooSlow);
    assert!(places[0].vs_leader.unwrap().clearly_below());
    assert!(places[1].vs_leader.is_none());
}

/// S4, the reviewers' case: A 0.80 ± 0.005, B 0.70 ± 0.005, C 0.69 with very wide resamples.
/// B is clearly worse than A: rank 2. C is not clearly worse than A, the first leader in
/// rank order, so it shares rank 1 (comparing it with B's group alone put it at rank 2).
#[test]
fn a_row_joins_the_first_leader_it_is_not_clearly_worse_than() {
    let a = draws(0.80, 0.005);
    let b = draws(0.70, 0.005);
    let c = draws(0.69, 0.5);
    let rows: Vec<Rankable<'_>> = [(0.80, &a), (0.70, &b), (0.69, &c)]
        .iter()
        .map(|(m, r)| Rankable {
            metric: Some(*m),
            resampled: r,
            too_slow: false,
            unmet: false,
            unfair: false,
            p95_ms: Some(100.0),
        })
        .collect();
    let (order, places) = rank(&rows);
    assert_eq!(order, [0, 1, 2]);
    assert_eq!(places[0].rank, 1);
    assert_eq!(places[1].rank, 2, "B is clearly worse than A");
    assert_eq!(places[2].rank, 1, "C is not clearly worse than A");
    assert_eq!(places[2].leader, 0);
    assert!(places[1].vs_best.unwrap().clearly_below());
    assert!(!places[2].vs_best.unwrap().clearly_below());
    assert!(places[0].vs_best.is_none());
}

#[test]
fn unmet_and_unfair_rows_come_last() {
    let r = draws(0.5, 0.01);
    let base = Rankable {
        metric: Some(0.5),
        resampled: &r,
        too_slow: false,
        unmet: false,
        unfair: false,
        p95_ms: None,
    };
    let rows = [
        Rankable {
            unmet: true,
            metric: Some(0.99),
            ..base
        },
        Rankable {
            metric: None,
            ..base
        },
        base,
        Rankable {
            too_slow: true,
            unmet: true,
            ..base
        },
    ];
    let (order, places) = rank(&rows);
    assert_eq!(order, [2, 0, 3, 1]);
    assert_eq!(places[0].block, Block::Unmet);
    assert_eq!(places[3].block, Block::Unmet);
    assert_eq!(places[1].block, Block::Unfair);
    // A new block starts a new group.
    assert_eq!(places[0].rank, 2);
}
