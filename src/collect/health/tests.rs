//! Tests of the collector's health ([`super`]): the sentence and the word shown for each state, and
//! where the last frame is taken from.

use super::*;

fn counts(requests: u64, offered: u64, saved: u64) -> Counts {
    Counts {
        requests_seen: requests,
        frames_offered: offered,
        frames_saved: saved,
        ..Counts::default()
    }
}

fn drop_of(d: Dropped, count: u64) -> DropCount {
    DropCount {
        reason: d.as_str(),
        plain: d.plain(),
        count,
    }
}

#[test]
fn no_requests_says_so_in_the_wanted_words() {
    assert_eq!(
        note(true, false, &counts(0, 0, 0), None).unwrap(),
        "Blue Iris has not sent any images since this service started."
    );
}

#[test]
fn off_stopped_or_saving_needs_no_sentence() {
    assert_eq!(note(false, false, &counts(0, 0, 0), None), None);
    assert_eq!(note(true, true, &counts(5, 5, 0), None), None);
    assert_eq!(note(true, false, &counts(5, 5, 1), None), None);
}

#[test]
fn nothing_saved_after_requests_names_the_cause() {
    let e = LastError {
        message: "could not save a frame under /x: Permission denied".into(),
        at: "2026-11-05T10:00:00.000Z".into(),
    };
    let n = note(true, false, &counts(7, 7, 0), Some(&e)).unwrap();
    assert!(n.starts_with("7 images have reached the collector"), "{n}");
    assert!(n.contains("no frame was saved"), "{n}");
    assert!(n.contains("Permission denied"), "{n}");

    let mut c = counts(1, 1, 0);
    c.dropped = vec![drop_of(Dropped::Rate, 1), drop_of(Dropped::Dup, 0)];
    let n = note(true, false, &c, None).unwrap();
    assert!(n.starts_with("1 image has reached"), "{n}");
    assert!(n.contains(Dropped::Rate.plain()), "{n}");

    let mut c = counts(3, 3, 0);
    c.no_bucket = 3;
    assert!(
        note(true, false, &c, None)
            .unwrap()
            .contains("matched a bucket")
    );
}

#[test]
fn requests_that_never_reached_the_collector_are_not_blamed_on_blue_iris() {
    let n = note(true, false, &counts(4, 0, 0), None).unwrap();
    assert!(n.starts_with("4 images have come in"), "{n}");
    assert!(n.contains("model is ready"), "{n}");
}

#[test]
fn the_most_frequent_drop_leads() {
    let mut c = counts(9, 9, 0);
    c.dropped = vec![drop_of(Dropped::Rate, 2), drop_of(Dropped::Error, 7)];
    assert_eq!(c.top_drop().unwrap().reason, "error");
}

#[test]
fn home_state_words() {
    assert_eq!(state_word(true, false), "collecting");
    assert_eq!(state_word(false, false), "not collecting");
    assert_eq!(state_word(false, true), "not collecting");
    assert_eq!(state_word(true, true), "stopped");
}

#[test]
fn health_prefers_this_process_then_the_folder_for_the_last_frame() {
    let mut s = Status::default();
    assert_eq!(Health::of(true, &s, counts(0, 0, 0)).last_frame_at, None);
    s.summary.by_camera.insert(
        "a".into(),
        super::super::layout::CameraTotals {
            frames: 1,
            bytes: 1,
            newest: "2026-01-01T00:00:00.000Z".into(),
        },
    );
    s.summary.by_camera.insert(
        "b".into(),
        super::super::layout::CameraTotals {
            frames: 1,
            bytes: 1,
            newest: "2026-02-01T00:00:00.000Z".into(),
        },
    );
    assert_eq!(
        Health::of(true, &s, counts(0, 0, 0)).last_frame_at.unwrap(),
        "2026-02-01T00:00:00.000Z"
    );
    s.last_saved_at = Some("2026-03-01T00:00:00.000Z".into());
    s.last_error = Some(LastError {
        message: "m".into(),
        at: "t".into(),
    });
    let h = Health::of(true, &s, counts(1, 1, 1));
    assert_eq!(h.last_frame_at.unwrap(), "2026-03-01T00:00:00.000Z");
    assert_eq!(
        (h.last_error.as_deref(), h.last_error_at.as_deref()),
        (Some("m"), Some("t"))
    );
}
