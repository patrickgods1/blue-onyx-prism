//! The texts of a run's summary, from what it counted ([`super::AutolabelReport`]).

use super::*;
use crate::collect::labels;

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
