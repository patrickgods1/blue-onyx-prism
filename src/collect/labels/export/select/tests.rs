//! Tests of the selection ([`super`]): the unreviewed frames' labels as an export shows them.

use super::*;

#[test]
fn a_preview_leaves_out_boxes_a_reviewer_has_yet_to_decide() {
    let mut flagged = super::super::super::tests_support::auto_box("person");
    flagged.auto.triage = Some(super::super::super::Triage::Review);
    let plain = super::super::super::tests_support::auto_box("car");
    let p = preview(&LabelFile {
        boxes: vec![flagged, plain],
        ..LabelFile::default()
    });
    assert_eq!(p.boxes.len(), 1);
    assert_eq!(p.boxes[0].label, "car");
    assert_eq!(p.boxes[0].state, BoxState::Accepted);
}
