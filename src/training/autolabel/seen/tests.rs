//! The frame a `train.txt` line names ([`super::trained_frame`]). The lists of whole runs are tested
//! with the request.

use super::*;

#[test]
fn train_lines_map_to_frames() {
    assert_eq!(
        trained_frame("./images/s0-day.back.2026-10-25.20261026T003155612Z_2e444695.jpg\n")
            .as_deref(),
        Some("day/back/2026-10-25/20261026T003155612Z_2e444695.jpg")
    );
    assert_eq!(
        trained_frame("./images/s12-ir.a-b_c.2026-01-02.x-1.jpg").as_deref(),
        Some("ir/a-b_c/2026-01-02/x-1.jpg")
    );
    for other in [
        "./images/s0-img_001.jpg",
        "./images/sx-day.back.2026-10-25.a.jpg",
        "./images/s-day.back.2026-10-25.a.jpg",
        "./images/day.back.2026-10-25.a.jpg",
        "./images/s0-day.back.2026-10-25.a",
        "",
    ] {
        assert_eq!(trained_frame(other), None, "{other}");
    }
}
