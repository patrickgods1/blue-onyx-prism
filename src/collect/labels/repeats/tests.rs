//! Tests of the repeat detections ([`super`]): which boxes a spot takes, the history it learns from,
//! its cache, and that the page's script has the same constants.

use super::super::tests_support::auto_box;
use super::*;

fn spot(min_iou: f32) -> Spot {
    Spot {
        camera: "patio".into(),
        label: "car".into(),
        bbox: [10.0, 10.0, 50.0, 50.0], // auto_box's place
        width: 640,
        height: 480,
        min_iou,
    }
}

#[test]
fn a_spot_takes_pending_model_and_auto_boxes_of_the_object_at_the_place() {
    let s = spot(REJECT_SPOT_IOU);
    let rej = Verdict::Reject(None);
    let mut b = auto_box("truck");
    assert!(s.matches(&b, &rej), "a vehicle pair for a reject");
    assert!(
        !s.matches(&b, &Verdict::Accept),
        "the same label only for an accept"
    );
    b.label = "dog".into();
    assert!(!s.matches(&b, &rej), "another object class");
    b.label = "car".into();
    b.bbox = [10.0, 10.0, 50.0, 33.0]; // IoU 0.575
    assert!(super::super::iou(&b.bbox, &s.bbox) < 0.6);
    assert!(!s.matches(&b, &rej), "IoU below the minimum");
    b.bbox = s.bbox;
    b.state = BoxState::Accepted;
    assert!(!s.matches(&b, &rej), "already decided");
    b.state = BoxState::Pending;
    b.source = Source::Human;
    assert!(!s.matches(&b, &rej), "a drawn box");
    b.source = Source::Model;
    assert!(s.matches(&b, &rej));
    // An accept needs 0.8: a box at ~0.7 is left alone.
    let a = spot(ACCEPT_SPOT_IOU);
    b.bbox = [10.0, 10.0, 50.0, 40.0]; // IoU 0.75
    assert!(!a.matches(&b, &Verdict::Accept));
    assert!(s.matches(&b, &rej));
}

#[test]
fn apply_rejects_marks_the_frame_and_keeps_provenance() {
    let s = spot(REJECT_SPOT_IOU);
    let mut f = LabelFile::default();
    let mut model = auto_box("car");
    model.source = Source::Model;
    model.reason = Some("night_threshold".into());
    model.difficult = true;
    f.boxes = vec![auto_box("car"), model, auto_box("dog")];
    let why = Verdict::Reject(Some(RejectReason::StaticObject));
    assert_eq!(s.count(&f, &why), 2);
    assert!(!repeats_only(&f));
    assert_eq!(s.apply(&mut f, &why), 2);
    assert!(f.repeat_spot);
    assert_eq!(f.boxes[0].reason.as_deref(), Some(REPEAT_SPOT_REASON));
    assert_eq!(f.boxes[1].reason.as_deref(), Some("night_threshold"));
    assert!(!f.boxes[1].difficult);
    assert_eq!(f.boxes[1].reject_reason, Some(RejectReason::StaticObject));
    assert_eq!(f.boxes[2].state, BoxState::Pending);
    assert!(!repeats_only(&f), "the dog is still pending");
    f.boxes[2].state = BoxState::Rejected;
    assert!(repeats_only(&f));
    f.status = Status::Reviewed;
    assert!(!repeats_only(&f));
    assert_eq!(s.count(&f, &why), 0, "reviewed frames are left alone");
}

#[test]
fn the_history_lists_one_cameras_looked_at_decisions_newest_first() {
    use super::super::bulk::test_support::{labels_of, put_frame_at};
    let dir = std::env::temp_dir().join(format!("bop-history-{}", uuid::Uuid::new_v4()));
    let decided = |label: &str, state: BoxState, reason: Option<&str>| {
        let mut b = auto_box(label);
        b.state = state;
        b.reason = reason.map(str::to_string);
        b
    };
    let mut why = decided("car", BoxState::Rejected, None);
    why.reject_reason = Some(RejectReason::Reflection);
    put_frame_at(
        &dir,
        "cam",
        "20261021T010000000Z_a",
        (64, 48),
        None,
        vec![
            why,
            decided("car", BoxState::Pending, None),
            decided("dog", BoxState::Rejected, Some("low_score")),
        ],
    );
    let newer = put_frame_at(
        &dir,
        "cam",
        "20261021T020000000Z_b",
        (64, 48),
        None,
        vec![decided("car", BoxState::Accepted, Some("night_threshold"))],
    );
    put_frame_at(
        &dir,
        "drive",
        "20261021T030000000Z_c",
        (64, 48),
        None,
        vec![decided("car", BoxState::Rejected, None)],
    );
    let h = scan(&dir, "cam", HISTORY_CAP);
    let got: Vec<(&str, BoxState)> = h
        .decisions
        .iter()
        .map(|d| (d.label.as_str(), d.state))
        .collect();
    assert_eq!(
        got,
        [("car", BoxState::Accepted), ("car", BoxState::Rejected)],
        "newest first, rules and pending left out"
    );
    assert_eq!(h.decisions[1].reject_reason, Some(RejectReason::Reflection));
    assert_eq!((h.decisions[0].width, h.decisions[0].height), (64, 48));
    assert_eq!(h.decisions[0].frame, newer);
    assert!(!h.truncated);
    let capped = scan(&dir, "cam", 1);
    assert_eq!((capped.decisions.len(), capped.truncated), (1, true));
    assert_eq!(scan(&dir, "drive", HISTORY_CAP).decisions.len(), 1);
    // Cached: a change behind its back (another process) is not seen...
    assert_eq!(history(&dir, "cam").decisions.len(), 2);
    let frame = super::super::Frame::resolve(&dir, &newer).unwrap();
    let mut l = labels_of(&dir, &newer);
    l.boxes.push(decided("person", BoxState::Rejected, None));
    std::fs::write(&frame.labels, serde_json::to_vec(&l).unwrap()).unwrap();
    assert_eq!(history(&dir, "cam").decisions.len(), 2, "cached");
    invalidate(&dir);
    assert_eq!(history(&dir, "cam").decisions.len(), 3);
    // ...a write through this module drops it at once.
    l.boxes.push(decided("bird", BoxState::Rejected, None));
    super::super::write(&frame.labels, &l).unwrap();
    assert_eq!(history(&dir, "cam").decisions.len(), 4);
    invalidate(&dir);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn decisions_by_rules_do_not_count_as_a_look() {
    let mut b = auto_box("car");
    assert!(!counts(&b), "pending");
    b.state = BoxState::Rejected;
    assert!(counts(&b));
    for r in ["low_score", "other_class", REPEAT_SPOT_REASON] {
        b.reason = Some(r.into());
        assert!(!counts(&b), "{r}");
    }
    // A reviewer looking at the frame chose to reject it: that teaches the spot.
    b.reason = Some(super::super::REST_REASON.into());
    assert!(counts(&b), "reject the rest");
    b.reason = Some("night_threshold".into());
    assert!(
        counts(&b),
        "a suppression reason is provenance, the decision was the reviewer's"
    );
    b.reject_reason = Some(RejectReason::Reflection);
    assert!(counts(&b), "a reason of the reviewer's");
    b.reject_reason = Some(RejectReason::Duplicate);
    assert!(!counts(&b), "a duplicate says nothing about the spot");
    b.reject_reason = Some(RejectReason::TooSmall);
    assert!(!counts(&b), "too small is no verdict on the spot either");
    b.reject_reason = None;
    b.state = BoxState::Accepted;
    b.difficult = true;
    assert!(counts(&b), "an unsure accept is still the reviewer's look");
    b.difficult = false;
    b.source = Source::Human;
    b.state = BoxState::Added;
    assert!(!counts(&b));
}

fn dismissed() -> LabelBox {
    LabelBox {
        state: BoxState::Rejected,
        reason: Some(super::super::bulk::DISMISSED_REASON.into()),
        ..super::super::tests_support::auto_box("car")
    }
}

#[test]
fn a_dismissed_box_teaches_the_spot_nothing() {
    assert!(!counts(&dismissed()));
    // Once a reviewer rejects it the reason is gone, and it counts.
    let mut judged = dismissed();
    judged.reason = None;
    assert!(counts(&judged));
}

#[test]
fn the_rules_of_a_run_teach_the_spot_nothing_either() {
    let mut b = dismissed();
    b.reason = Some(super::super::bulk::SPOT_DISMISSED_REASON.into());
    assert!(!counts(&b), "spot_dismissed");
    b.reason = Some(super::super::spots::PARKED_REASON.into());
    b.state = BoxState::Accepted;
    assert!(!counts(&b), "a parked accept is the rule's");
    b.reason = None;
    assert!(counts(&b), "\"Real, parked\" itself is a reviewer's look");
}

/// `assets/<name>`, read at run time: `include_str!` would rebuild this test binary on a page
/// edit.
fn page_script(name: &str) -> String {
    let assets = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets");
    std::fs::read_to_string(assets.join(name)).unwrap()
}

#[test]
fn the_page_shares_the_spot_constants() {
    let js = page_script("review-spots.js");
    assert!(js.contains(&format!("REPEAT_MIN = {REPEAT_MIN}")));
    assert!(js.contains(&format!("REPEAT_IOU = {REJECT_SPOT_IOU},")));
    assert!(js.contains(&format!("ACCEPT_SPOT_IOU = {ACCEPT_SPOT_IOU};")));
    let rules = page_script("review-rules.js");
    for reason in [
        super::super::bulk::DISMISSED_REASON,
        super::super::bulk::SPOT_DISMISSED_REASON,
        super::super::bulk::SIZE_FLOOR_REASON,
        super::super::spots::PARKED_REASON,
        super::super::stacks::DUPLICATE_REASON,
    ] {
        assert!(rules.contains(&format!("'{reason}'")), "{reason}");
    }
}

/// The thresholds and the vehicle list of the page's rules, by their text: this runs where
/// `tests/it/js_rules.rs` skips for want of `node`, which compares the values too.
#[test]
fn the_page_shares_the_stack_thresholds_and_the_vehicles() {
    use super::super::stacks::{NESTED_SHARE, OVERLAP_IOU, STACK_IOU};
    let rules = page_script("review-rules.js");
    for line in [
        format!(
            "var STACK_IOU = {STACK_IOU}, OVERLAP_IOU = {OVERLAP_IOU}, \
                 NESTED_SHARE = {NESTED_SHARE};"
        ),
        format!(
            "var VEHICLES = [{}];",
            VEHICLES.map(|v| format!("'{v}'")).join(", ")
        ),
    ] {
        assert!(rules.contains(&line), "{line}");
    }
}

#[test]
fn a_frame_with_a_dismissed_box_is_not_repeat_only() {
    let mut f = LabelFile {
        repeat_spot: true,
        boxes: vec![LabelBox {
            state: BoxState::Rejected,
            ..super::super::tests_support::auto_box("dog")
        }],
        ..LabelFile::default()
    };
    assert!(repeats_only(&f));
    f.boxes.push(dismissed());
    assert!(!repeats_only(&f), "a bulk save would pass over it unseen");
}

#[test]
fn a_spot_edit_leaves_a_dismissed_box_alone() {
    let d = dismissed();
    let spot = Spot {
        camera: "c".into(),
        label: "car".into(),
        bbox: d.bbox,
        width: 640,
        height: 480,
        min_iou: REJECT_SPOT_IOU,
    };
    assert!(!spot.matches(&d, &Verdict::Reject(None)));
    assert!(!spot.matches(&d, &Verdict::Accept));
}

/// Test of [`history_with`]: a scan that says it started and waits to be let go.
struct Gated {
    scans: std::sync::atomic::AtomicUsize,
    started: Mutex<std::sync::mpsc::Sender<usize>>,
    go: Mutex<std::sync::mpsc::Receiver<()>>,
}

impl Gated {
    fn scan(&self) -> History {
        use std::sync::atomic::Ordering::SeqCst;
        let n = self.scans.fetch_add(1, SeqCst) + 1;
        self.started.lock().unwrap().send(n).unwrap();
        self.go.lock().unwrap().recv().unwrap();
        History {
            camera: format!("scan {n}"),
            ..History::default()
        }
    }
}

type Gate = (
    Arc<Gated>,
    std::sync::mpsc::Receiver<usize>,
    std::sync::mpsc::Sender<()>,
);

fn gated() -> Gate {
    let (started_tx, started) = std::sync::mpsc::channel();
    let (go, go_rx) = std::sync::mpsc::channel();
    let g = Gated {
        scans: std::sync::atomic::AtomicUsize::new(0),
        started: Mutex::new(started_tx),
        go: Mutex::new(go_rx),
    };
    (Arc::new(g), started, go)
}

fn fresh_key() -> Key {
    let root = PathBuf::from(format!("/bop-flight-{}", uuid::Uuid::new_v4()));
    (root, "cam".to_string())
}

fn call(key: &Key, g: &Arc<Gated>) -> std::thread::JoinHandle<Arc<History>> {
    let (key, g) = (key.clone(), g.clone());
    std::thread::spawn(move || history_with(key, &|| g.scan()))
}

/// Wait until `n` callers wait for the running scan of `key`.
fn wait_for_waiters(key: &Key, n: usize) {
    let until = Instant::now() + Duration::from_secs(30);
    loop {
        // The list and the scan's own landing hold one each.
        let held = flights()
            .lock_recover()
            .get(key)
            .map_or(0, |f| Arc::strong_count(f).saturating_sub(2));
        if held == n {
            return;
        }
        assert!(Instant::now() < until, "{held} waiting, not {n}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn scans_left(key: &Key) -> bool {
    flights().lock_recover().contains_key(key)
        || scanning().lock_recover().values().any(|(d, _)| *d == key.0)
}

#[test]
fn a_second_caller_waits_for_the_running_scan() {
    let (g, started, go) = gated();
    let key = fresh_key();
    let lead = call(&key, &g);
    started.recv().unwrap();
    let waiters: Vec<_> = (0..4).map(|_| call(&key, &g)).collect();
    wait_for_waiters(&key, 4);
    go.send(()).unwrap();
    let first = lead.join().unwrap();
    assert_eq!(first.camera, "scan 1");
    for w in waiters {
        assert!(Arc::ptr_eq(&w.join().unwrap(), &first), "the same scan");
    }
    assert_eq!(g.scans.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(!scans_left(&key));
    // Another camera of the folder is its own scan.
    let other = (key.0.clone(), "drive".to_string());
    let lead = call(&other, &g);
    started.recv().unwrap();
    go.send(()).unwrap();
    assert_eq!(lead.join().unwrap().camera, "scan 2");
}

#[test]
fn a_panic_in_a_scan_wedges_nobody() {
    let (g, started, go) = gated();
    let key = fresh_key();
    let (let_go, wait) = std::sync::mpsc::channel::<()>();
    let panicking = {
        let (key, started) = (key.clone(), g.started.lock().unwrap().clone());
        std::thread::spawn(move || {
            history_with(key, &|| {
                started.send(0).unwrap();
                wait.recv().unwrap();
                panic!("a scan fails");
            })
        })
    };
    assert_eq!(started.recv().unwrap(), 0);
    let waiter = call(&key, &g);
    wait_for_waiters(&key, 1);
    let_go.send(()).unwrap();
    assert!(panicking.join().is_err());
    // The waiter takes over.
    assert_eq!(started.recv().unwrap(), 1);
    go.send(()).unwrap();
    assert_eq!(waiter.join().unwrap().camera, "scan 1");
    assert!(!scans_left(&key));
}

#[test]
fn a_waiter_of_an_overtaken_scan_does_not_get_the_old_answer() {
    let (g, started, go) = gated();
    let key = fresh_key();
    let lead = call(&key, &g);
    started.recv().unwrap();
    let waiter = call(&key, &g);
    wait_for_waiters(&key, 1);
    written(&key.0.join("ir/cam/2026-10-21/a.labels.json"));
    go.send(()).unwrap();
    assert_eq!(lead.join().unwrap().camera, "scan 1", "its caller's answer");
    // Not cached: the waiter scans again, after the write.
    started.recv().unwrap();
    go.send(()).unwrap();
    assert_eq!(waiter.join().unwrap().camera, "scan 2");
    // That one saw no write: it is cached.
    let cached = history_with(key, &|| panic!("cached"));
    assert_eq!(cached.camera, "scan 2");
}

/// A rescan drops the folder's histories while a scan of it runs: that scan's answer, read
/// before the drop, is not cached over it.
#[test]
fn a_scan_running_when_its_folder_is_invalidated_is_not_cached() {
    let (g, started, go) = gated();
    let key = fresh_key();
    let lead = call(&key, &g);
    started.recv().unwrap();
    invalidate(&key.0);
    go.send(()).unwrap();
    assert_eq!(lead.join().unwrap().camera, "scan 1", "its caller's answer");
    let again = call(&key, &g);
    started.recv().unwrap();
    go.send(()).unwrap();
    assert_eq!(again.join().unwrap().camera, "scan 2", "scanned again");
    // Another folder's drop leaves a running scan alone.
    let other = fresh_key();
    let lead = call(&other, &g);
    started.recv().unwrap();
    invalidate(&key.0);
    go.send(()).unwrap();
    lead.join().unwrap();
    assert_eq!(
        history_with(other, &|| panic!("cached")).camera,
        "scan 3",
        "cached"
    );
}

#[test]
fn under_steady_writes_a_waiter_takes_the_scan_that_started_after_it() {
    let (g, started, go) = gated();
    let key = fresh_key();
    let lead = call(&key, &g);
    started.recv().unwrap();
    let waiters: Vec<_> = (0..3).map(|_| call(&key, &g)).collect();
    wait_for_waiters(&key, 3);
    let label = key.0.join("ir/cam/2026-10-21/a.labels.json");
    written(&label);
    go.send(()).unwrap();
    lead.join().unwrap();
    // One of them scans again; the others join it, and it too is overtaken.
    started.recv().unwrap();
    wait_for_waiters(&key, 2);
    written(&label);
    go.send(()).unwrap();
    for w in waiters {
        assert_eq!(w.join().unwrap().camera, "scan 2");
    }
    assert_eq!(g.scans.load(std::sync::atomic::Ordering::SeqCst), 2);
}

/// Audit 2026-11 phase 9 (Q:collect-14): a lock poisoned by a panic elsewhere is used as any
/// other: the cache still answers, and a label write still drops what it holds (every site
/// goes through `lock_recover`; a skipped `if let Ok(..)` used to rescan on every call and
/// leave the entry for a write to miss).
#[test]
fn a_poisoned_lock_still_caches_and_a_write_still_drops_the_history() {
    let _ = std::thread::spawn(|| {
        let _held = cache().lock_recover();
        panic!("poisons the cache");
    })
    .join();
    let _ = std::thread::spawn(|| {
        let _held = scanning().lock_recover();
        panic!("poisons the running scans");
    })
    .join();
    assert!(cache().is_poisoned() && scanning().is_poisoned());
    let key = fresh_key();
    let scans = std::sync::atomic::AtomicUsize::new(0);
    let scan = || History {
        camera: format!(
            "scan {}",
            scans.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1
        ),
        ..History::default()
    };
    assert_eq!(history_with(key.clone(), &scan).camera, "scan 1");
    assert_eq!(history_with(key.clone(), &scan).camera, "scan 1", "cached");
    written(&key.0.join("ir/cam/2026-10-21/a.labels.json"));
    assert!(!cache().lock_recover().contains_key(&key), "dropped");
    assert_eq!(history_with(key.clone(), &scan).camera, "scan 2");
    invalidate(&key.0);
    assert_eq!(history_with(key, &scan).camera, "scan 3");
}

#[test]
fn an_insert_drops_the_expired_histories() {
    let mut c: Cache = HashMap::new();
    let start = Instant::now();
    let old: Key = (PathBuf::from("folder-a"), "gate".into());
    let recent: Key = (PathBuf::from("folder-a"), "yard".into());
    let new: Key = (PathBuf::from("folder-b"), "gate".into());
    cache_insert(&mut c, old.clone(), Arc::new(History::default()), start);
    let later = start + HISTORY_TTL / 2;
    cache_insert(&mut c, recent.clone(), Arc::new(History::default()), later);
    assert_eq!(c.len(), 2, "both within the TTL");
    // A TTL after the first insert: the first entry is expired, the second is not.
    let now = start + HISTORY_TTL;
    cache_insert(&mut c, new.clone(), Arc::new(History::default()), now);
    assert!(!c.contains_key(&old), "expired, dropped by the insert");
    assert!(c.contains_key(&recent) && c.contains_key(&new));
    // Nothing asked for in a TTL: an insert leaves only itself.
    cache_insert(
        &mut c,
        old.clone(),
        Arc::new(History::default()),
        now + HISTORY_TTL,
    );
    assert_eq!(c.keys().collect::<Vec<_>>(), vec![&old]);
}

#[test]
fn history_lists_only_the_folders_of_its_camera() {
    let dir = std::env::temp_dir().join(format!("bop-repeats-{}", uuid::Uuid::new_v4()));
    let rejected = LabelBox {
        state: BoxState::Rejected,
        ..auto_box("car")
    };
    let frame = |camera, stem, b: &LabelBox| {
        use super::super::bulk::test_support::put_frame_at;
        put_frame_at(&dir, camera, stem, (64, 48), None, vec![b.clone()]);
    };
    frame("cam", "20261021T010000000Z_a", &rejected);
    frame("drive", "20261021T010000000Z_b", &rejected);
    assert_eq!(scan(&dir, "cam", HISTORY_CAP).decisions.len(), 1);
    assert!(scan(&dir, "..", HISTORY_CAP).decisions.is_empty());
    assert!(scan(&dir, "nobody", HISTORY_CAP).decisions.is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}
