//! Tests of the split ([`super`]): the groups of frames, and frames whose group has no split.

use super::super::tests::{frame, g};
use super::*;
use crate::collect::layout;

// QA-184: a split goes by (camera, day) group; a frame whose group has none trains.
#[test]
fn splits_go_by_camera_day_and_default_to_train() {
    let at = |rel: &str| ExportFrame {
        rel: layout::parse_rel(rel).unwrap(),
        ..frame(Vec::new(), true)
    };
    let mut frames = vec![
        at("day/a/2026-10-21/20261021T010203004Z_x.jpg"),
        at("ir/a/2026-10-21/20261021T020203004Z_y.jpg"),
        at("day/a/2026-10-22/20261022T010203004Z_z.jpg"),
        at("day/b/2026-10-21/20261021T010203004Z_w.jpg"),
    ];
    assert_eq!(
        groups_of(&frames),
        [
            g("a", "2026-10-21"),
            g("a", "2026-10-22"),
            g("b", "2026-10-21")
        ]
        .into_iter()
        .collect::<BTreeSet<_>>(),
        "scenes of one camera day are one group"
    );
    let splits: BTreeMap<Group, Split> = [
        (g("a", "2026-10-21"), Split::Val),
        (g("a", "2026-10-22"), Split::Train),
    ]
    .into_iter()
    .collect();
    set_splits(&mut frames, &splits);
    let got: Vec<Split> = frames.iter().map(|f| f.split).collect();
    assert_eq!(got, [Split::Val, Split::Val, Split::Train, Split::Train]);
}
