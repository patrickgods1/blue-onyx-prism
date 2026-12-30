//! Tests of the open suggestions' counts ([`super`]): how long an answer is kept, what drops it, and
//! that the strip never waits for a walk.

use super::*;
use crate::collect::labels::refine::{Answer, Suggestion};
use crate::server::refine::label_files_changed;
use crate::server::refine::tests::{FAR, frame_with, get, json, scratch, suggestion};
use crate::server::test_util::test_state_with;
use axum::http::StatusCode;

#[test]
fn counts_are_kept_until_the_queue_changes() {
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "a1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    let none: Vec<String> = Vec::new();
    // A store of its own: every label write in other tests clears the process's
    // (`label_files_changed`), which made the second read below walk again on main's macOS CI.
    let store = store();
    assert_eq!(open_counts_in(store, &review, &classes, &none, "").add, 1);
    // A second frame is not seen inside the 60 s with the same queue ...
    frame_with(
        &review,
        "patio",
        "a2",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    // ... and the process's caches dropped meanwhile do not touch this one ...
    label_files_changed();
    assert_eq!(open_counts_in(store, &review, &classes, &none, "").add, 1);
    // ... but a check starting or ending drops it.
    assert_eq!(
        open_counts_in(store, &review, &classes, &none, "t1:running").add,
        2
    );
}

/// A store of its own: the process's is shared by every test.
fn store() -> &'static OpenStore {
    Box::leak(Box::new(OpenStore::new()))
}

/// [`open_cached_in`] until it answers `want` (a walk on its own thread), at most a minute.
fn cached_until(
    store: &'static OpenStore,
    review: &Path,
    classes: &[String],
    stamp: &str,
    want: usize,
) -> Open {
    let until = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(o) =
            open_cached_in(store, review, classes, &[], stamp).filter(|o| o.add == want)
        {
            return o;
        }
        assert!(Instant::now() < until, "no count of {want} in 60 s");
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// As if the strip's last walk of every key started `ago`.
fn started_ago(store: &OpenStore, ago: Duration) {
    for at in store.started.lock_recover().values_mut() {
        *at = Instant::now() - ago;
    }
}

/// As if every kept answer were `ago` old.
fn kept_ago(store: &OpenStore, ago: Duration) {
    for k in store.kept.lock_recover().values_mut() {
        k.at = Instant::now() - ago;
    }
}

/// A hand-edited `PERSON` in `hidden_classes`: the Train area's strip
/// ([`crate::server::train::summary_of`]) asks for the count under the same key as the
/// Refine tab, which keeps it in the class list's spelling
/// ([`crate::server::review::review_ctx`]), so the strip
/// answers the tab's count with no walk of its own.
#[tokio::test]
async fn the_strip_finds_the_tabs_count_under_a_hand_edited_hidden_spelling() {
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "h1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let d = dir.clone();
    let state = test_state_with(move |c| {
        c.download_dir = Some(d.clone());
        c.collect.dir = Some(d.join("dataset"));
        c.training.dir = Some(d.join("training"));
        c.collect.classes = vec!["car".into(), "person".into()];
        c.collect.hidden_classes = vec!["PERSON".into()];
    });
    let classes = vec!["car".to_string(), "person".to_string()];
    let key = |hidden: &str| wanted_key(&review, &classes, &[hidden.to_string()]);
    for attempt in 0..5 {
        let (s, v) = json(&state, get("/v1/refine")).await;
        assert_eq!(
            (s, v["open"]["add"].as_u64()),
            (StatusCode::OK, Some(1)),
            "{v}"
        );
        let (strip, _) = crate::server::train::summary_of(&state, Duration::ZERO, Duration::ZERO);
        if let Some(open) = strip.open_relabel_add {
            assert_eq!(open, (0, 1));
            return;
        }
        // Another test dropped the process's counts between the two reads: the strip started
        // a walk of its own, which must be of the tab's key.
        let started = OPEN.started.lock_recover();
        assert!(started.contains_key(&key("person")), "attempt {attempt}");
        assert!(!started.contains_key(&key("PERSON")), "attempt {attempt}");
    }
    panic!("the strip never found the tab's count");
}

/// The strip's read never waits: nothing before the first walk, then the kept answer, nothing
/// once the queue's checks changed while the next walk runs on its own thread.
#[test]
fn the_cached_counts_never_wait_and_a_changed_queue_starts_a_walk() {
    let store = store();
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "c1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    let first = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert!(matches!(first, Some(1) | None), "{first:?}");
    assert_eq!(cached_until(store, &review, &classes, "", 1).frames, 1);
    frame_with(
        &review,
        "patio",
        "c2",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    // Fresh: the kept answer, no walk.
    let fresh = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert_eq!(fresh, Some(1));
    // A check started: no number, and a walk once the last one is a minute old.
    started_ago(store, STRIP_WALK_EVERY);
    let stale = open_cached_in(store, &review, &classes, &[], "t1:running").map(|o| o.add);
    assert_eq!(stale, None, "the count of the queue before");
    assert_eq!(
        cached_until(store, &review, &classes, "t1:running", 2).add,
        2
    );
    // Many readers at once: none waits for a walk, and the one walk they start answers.
    started_ago(store, STRIP_WALK_EVERY);
    let walks = store.walks.load(Ordering::SeqCst);
    let readers: Vec<_> = (0..8)
        .map(|_| {
            let (review, classes) = (review.clone(), classes.clone());
            std::thread::spawn(move || open_cached_in(store, &review, &classes, &[], "t1:done"))
        })
        .collect();
    for r in readers {
        let got = r.join().unwrap().map(|o| o.add);
        assert!(matches!(got, Some(2) | None), "{got:?}");
    }
    assert_eq!(cached_until(store, &review, &classes, "t1:done", 2).add, 2);
    assert_eq!(store.walks.load(Ordering::SeqCst), walks + 1, "one walk");
}

/// The strip polls every 30 s on every Train tab: a kept count of the same queue answers it
/// with no walk up to [`STRIP_OPEN_TTL`] old, and the strip starts at most one walk a minute.
#[test]
fn the_strip_walks_only_for_a_count_past_its_age_and_at_most_once_a_minute() {
    let store = store();
    let dir = scratch();
    let review = dir.join("dataset");
    frame_with(
        &review,
        "patio",
        "d1",
        vec![suggestion(Kind::Add, None, Some(FAR))],
    );
    let classes = vec!["car".to_string()];
    assert_eq!(open_counts_in(store, &review, &classes, &[], "").add, 1);
    assert_eq!(store.walks.load(Ordering::SeqCst), 1);
    // Past the Refine tab's minute, inside the strip's age: the count, no walk.
    kept_ago(store, STRIP_OPEN_TTL - Duration::from_secs(30));
    for _ in 0..3 {
        let got = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
        assert_eq!(got, Some(1));
    }
    assert!(store.started.lock_recover().is_empty(), "no walk started");
    assert!(store.refreshing.lock_recover().is_empty());
    assert_eq!(store.walks.load(Ordering::SeqCst), 1);
    // Past it: the old count while one walk runs.
    kept_ago(store, STRIP_OPEN_TTL);
    let old = open_cached_in(store, &review, &classes, &[], "").map(|o| o.add);
    assert_eq!(old, Some(1));
    let until = Instant::now() + Duration::from_secs(60);
    while store.walks.load(Ordering::SeqCst) < 2 || !store.refreshing.lock_recover().is_empty() {
        assert!(Instant::now() < until, "no walk in 60 s");
        std::thread::sleep(Duration::from_millis(20));
    }
    // Dropped (a save answered a suggestion): nothing, and no second walk inside the minute.
    store.forget();
    for _ in 0..3 {
        assert_eq!(open_cached_in(store, &review, &classes, &[], ""), None);
    }
    assert!(store.refreshing.lock_recover().is_empty());
    assert_eq!(store.walks.load(Ordering::SeqCst), 2);
    // A minute on, the next read starts one.
    started_ago(store, STRIP_WALK_EVERY);
    assert_eq!(cached_until(store, &review, &classes, "", 1).add, 1);
    assert_eq!(store.walks.load(Ordering::SeqCst), 3);
}

/// A walk that began before a drop keeps its answer to itself: it may have read a frame
/// before the save that caused the drop.
#[test]
fn a_walk_from_before_a_drop_is_not_kept() {
    let store = store();
    let review = scratch().join("dataset");
    let classes = vec!["car".to_string()];
    let mid_walk = || {
        store.forget();
        Open {
            add: 5,
            ..Open::default()
        }
    };
    assert_eq!(
        open_counts_with(store, &review, &classes, &[], "", mid_walk).add,
        5
    );
    assert!(store.kept.lock_recover().is_empty(), "not kept");
    let walk = || Open {
        add: 7,
        ..Open::default()
    };
    assert_eq!(
        open_counts_with(store, &review, &classes, &[], "", walk).add,
        7
    );
    assert_eq!(
        open_counts_in(store, &review, &classes, &[], "").add,
        7,
        "kept"
    );
}

/// A save changes the open count only when the file held, or holds, an unanswered suggestion.
#[test]
fn a_save_drops_the_count_only_around_unanswered_suggestions() {
    let open = || suggestion(Kind::Add, None, Some(FAR));
    let answered = || {
        let mut s = open();
        s.answer = Some(Answer::Dismissed);
        s
    };
    let file = |list: Vec<Suggestion>| LabelFile {
        refine: list,
        ..LabelFile::default()
    };
    let (none, done, live) = (file(vec![]), file(vec![answered()]), file(vec![open()]));
    assert!(!save_changes_open(None, &none));
    assert!(!save_changes_open(Some(&none), &none));
    assert!(!save_changes_open(Some(&done), &done), "all answered");
    assert!(save_changes_open(Some(&live), &done), "answered now");
    assert!(save_changes_open(Some(&live), &live), "a box moved");
    assert!(save_changes_open(Some(&none), &live));
    assert!(save_changes_open(None, &live));
}

/// N134: a label file and a folder that do not read are counted beside the suggestions that were read.
#[test]
fn what_could_not_be_read_is_counted_beside_the_suggestions() {
    let dir = crate::test_dirs::TempDir::new("open-unread");
    let review = dir.join("dataset");
    for (camera, stem) in [("patio", "a1"), ("patio", "a2"), ("front", "b1")] {
        let add = vec![suggestion(Kind::Add, None, Some(FAR))];
        frame_with(&review, camera, stem, add);
    }
    let classes = vec!["car".to_string()];
    let counts = || {
        let o = count_open(&review, &classes, &[]);
        (o.add, o.frames, o.unreadable)
    };
    assert_eq!(counts(), (3, 3, 0));
    let a2 = review.join("ir/patio/2026-10-21/a2.labels.json");
    assert!(a2.is_file());
    std::fs::write(&a2, b"{ not json").unwrap();
    assert_eq!(counts(), (2, 2, 1));
    let _broken = crate::collect::layout::break_off(&review.join("ir").join("front"), 0);
    assert_eq!(counts(), (1, 1, 2));
}
