//! Tests of the Comparison cards' texts ([`super`]).

use super::*;

#[test]
fn a_seed_spread_reads_mean_then_min_to_max() {
    // A Comparison card's "mean of N seeds" row read "0.715 (0.713EN—0.717)".
    let s = compare::Spread {
        mean: 0.715,
        min: 0.713,
        max: 0.717,
    };
    assert_eq!(
        spread_text(Some(&s), 3, 1.0, ""),
        "0.715 (0.713\u{2013}0.717)"
    );
    assert_eq!(
        spread_text(Some(&s), 1, 100.0, " %"),
        "71.5 % (71.3\u{2013}71.7 %)"
    );
    assert_eq!(spread_text(None, 3, 1.0, ""), "\u{2014}");
}
