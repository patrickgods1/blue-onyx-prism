//! Tests of the collector ([`super`]): the thread behind [`super::Collector`] (prunes, stops, panics)
//! and the draft a worker makes of a frame.

use super::*;

/// A collector whose "thread" is the test, reading `tx`'s receiver.
fn collector(tx: Sender<Msg>, disabled: &str) -> Collector {
    let c = Collector::new();
    c.status.lock().unwrap().disabled = Some(disabled.to_string());
    *c.thread.lock().unwrap() = Thread::Running(Running {
        tx,
        stop: Arc::new(AtomicBool::new(false)),
        asks: Arc::default(),
        join: None,
    });
    c
}

#[test]
fn resume_clears_the_stop_only_when_the_request_was_queued() {
    let (tx, rx) = crossbeam_channel::bounded::<Msg>(1);
    tx.try_send(Msg::Resume).unwrap();
    let c = collector(tx, "low disk");
    // The queue is full: the collector would never hear of it, so the page must not lie.
    assert!(!c.resume());
    assert_eq!(
        c.status.lock().unwrap().disabled.as_deref(),
        Some("low disk")
    );
    rx.try_recv().unwrap();
    assert!(c.resume());
    assert_eq!(c.status.lock().unwrap().disabled, None);
    assert!(matches!(rx.try_recv(), Ok(Msg::Resume)));
    // The thread is gone.
    drop(rx);
    c.status.lock().unwrap().disabled = Some("low disk".into());
    assert!(!c.resume());
    assert!(c.status.lock().unwrap().disabled.is_some());
}

/// A fresh temp folder, removed on drop.
struct Tmp(PathBuf);
impl Tmp {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("bop-collector-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn settings_for(dir: &std::path::Path) -> CollectSettings {
    let c = CollectConfig {
        enabled: true,
        dir: Some(dir.to_path_buf()),
        ..CollectConfig::default()
    };
    CollectSettings::from_config(&c, dir)
}

/// A frame with a person in it, for the positive bucket.
fn person_frame(dir: &std::path::Path, rid: &str) -> Frame {
    let (w, h) = (96u32, 64u32);
    let img = crate::image::RgbImage {
        width: w,
        height: h,
        rgb: (0..w * h)
            .flat_map(|i| {
                let v = ((i % w) * 37 % 251) as u8;
                [v, v / 2, 255 - v]
            })
            .collect(),
    };
    let det = record::Det {
        label: "person".into(),
        score: 0.9,
        bbox: [1.0, 1.0, 10.0, 20.0],
    };
    Frame {
        settings: Arc::new(settings_for(dir)),
        image: crate::image::encode_jpeg(&img, 90).unwrap().into(),
        record: Draft {
            at: SystemTime::now(),
            record: Record {
                camera: "drive".into(),
                camera_key: "m|cam:drive".into(),
                request_id: rid.into(),
                raw: vec![det.clone()],
                predictions: vec![det],
                ..record::empty_record()
            },
        },
    }
}

/// Wait (20 s at most) until the collector has saved a frame.
fn wait_saved(c: &Collector) {
    let deadline = Instant::now() + Duration::from_secs(20);
    while c.status.lock().unwrap().last_saved_at.is_none() {
        assert!(Instant::now() < deadline, "no frame was saved");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// RA-064: a Prune message replaces the timer's remembered settings (before, the first
/// frame's limits stayed for good), and a Prune with collection off forgets them.
#[test]
fn a_prune_message_replaces_the_remembered_limits_and_off_clears_them() {
    let dir = Tmp::new();
    let mut st =
        store::Store::with_probe(Arc::new(Mutex::new(Status::default())), Box::new(|_| None));
    let mut last = Some(Arc::new(settings_for(&dir.0)));
    let mut last_prune = Instant::now();
    let mut newer = settings_for(&dir.0);
    newer.max_bytes = 12345;
    dispatch(
        &mut st,
        Msg::Prune(Arc::new(newer)),
        &mut last,
        &mut last_prune,
    );
    assert_eq!(last.as_ref().map(|s| s.max_bytes), Some(12345));
    let mut off = settings_for(&dir.0);
    off.enabled = false;
    dispatch(
        &mut st,
        Msg::Prune(Arc::new(off)),
        &mut last,
        &mut last_prune,
    );
    assert!(last.is_none(), "no timer prune with old limits");
}

fn panics(_: &std::path::Path) {
    panic!("test: the prune panics");
}

/// Audit 2026-11 phase 1 (collect-6 / collect-12): a panic while applying the caps is caught,
/// shown as the last error, and the thread goes on to save the next frame.
#[test]
fn a_panic_in_a_prune_is_caught_and_the_next_frame_is_saved() {
    let (pruned, data) = (Tmp::new(), Tmp::new());
    let hook = HookGuard::set(&pruned.0, panics);
    let c = Collector::new();
    c.request_prune(settings_for(&pruned.0));
    c.submit(person_frame(&data.0, "abcd1234"));
    wait_saved(&c);
    let error = c.status.lock().unwrap().last_error.clone().unwrap();
    assert!(
        error.message.contains("size and age caps panicked"),
        "{}",
        error.message
    );
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Running(_)));
    drop(hook);
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
}

static ENTERED: AtomicBool = AtomicBool::new(false);
static STOPPED_PRUNE: Mutex<Option<bool>> = Mutex::new(None);

/// Waits on the collector thread until it is asked to stop, then prunes (cap 1 byte).
fn waits_for_the_stop(dir: &std::path::Path) {
    ENTERED.store(true, Ordering::SeqCst);
    let deadline = Instant::now() + Duration::from_secs(20);
    while !stop_requested() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
    let r = crate::retention::prune_dataset(dir, 0, 1).unwrap();
    *STOPPED_PRUNE.lock().unwrap() = Some(r.stopped);
}

/// A stop reaches a prune in hand between two frames, the thread is joined, and the next
/// frame starts a fresh thread (an in-process restart).
#[test]
fn a_stop_ends_a_prune_between_frames_and_a_later_frame_starts_again() {
    let (pruned, data) = (Tmp::new(), Tmp::new());
    // One frame the cap would delete.
    let mut st =
        store::Store::with_probe(Arc::new(Mutex::new(Status::default())), Box::new(|_| None));
    let saved = st.handle(person_frame(&pruned.0, "oldframe"));
    let store::Handled::Saved { rel, .. } = saved else {
        panic!("{saved:?}")
    };
    let jpg = layout::resolve(&pruned.0, &rel, "jpg").unwrap();
    let hook = HookGuard::set(&pruned.0, waits_for_the_stop);
    let c = Collector::new();
    c.request_prune(settings_for(&pruned.0));
    let deadline = Instant::now() + Duration::from_secs(20);
    while !ENTERED.load(Ordering::SeqCst) {
        assert!(Instant::now() < deadline, "the prune never started");
        std::thread::sleep(Duration::from_millis(2));
    }
    let started = Instant::now();
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
    assert!(
        started.elapsed() < Duration::from_secs(10),
        "joined, not timed out"
    );
    assert_eq!(*STOPPED_PRUNE.lock().unwrap(), Some(true));
    assert!(jpg.is_file(), "the stop came before the frame was deleted");
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Idle));
    drop(hook);
    // Again, idempotent.
    c.stop_for_exit(Instant::now());
    // A later frame: a fresh thread saves it.
    c.submit(person_frame(&data.0, "efgh5678"));
    wait_saved(&c);
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Idle));
}

/// A thread that is gone is noticed by the next frame, which says so and starts a new one.
#[test]
fn a_lost_thread_is_reported_and_replaced() {
    let (tx, rx) = crossbeam_channel::bounded::<Msg>(1);
    let c = collector(tx, "x");
    drop(rx);
    let data = Tmp::new();
    c.submit(person_frame(&data.0, "lost0001"));
    let error = c.status.lock().unwrap().last_error.clone().unwrap();
    assert!(
        error.message.contains("stopped unexpectedly"),
        "{}",
        error.message
    );
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Idle));
    c.submit(person_frame(&data.0, "lost0002"));
    wait_saved(&c);
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
}

#[test]
fn timestamps() {
    let t = SystemTime::UNIX_EPOCH + Duration::from_millis(1_790_000_000_123);
    assert_eq!(utc_rfc3339(t), "2026-09-21T14:13:20.123Z");
}

/// M2: a long upload name is cut before it reaches the sidecar (the camera folder has its own,
/// shorter cap).
#[test]
fn a_draft_caps_the_image_name_and_camera_key() {
    let name = format!("{}.jpg", "Ä".repeat(500));
    let d = Draft::new(&DraftInput {
        model: "m",
        device: "openvino:cpu",
        request_id: "abc",
        routed_from: None,
        image_name: &name,
        stats: crate::image_stats::ImageStats::default(),
        width: 100,
        height: 80,
        threshold: 0.5,
        near_margin: None,
        peer: None,
    });
    let cap = crate::text::MAX_NAME_BYTES;
    assert!(d.record.image_name.len() <= cap && d.record.image_name.len() > cap - 4);
    assert!(name.starts_with(&d.record.image_name));
    assert!(d.record.camera_key.len() <= cap);
    assert!(d.record.camera.len() <= 64, "the camera folder's own cap");
}

/// S2b (d, e): the same camera from two addresses lands in the same dataset folder under the
/// same `camera_key`; the address is only an added sidecar field (`peer`), absent when unknown.
#[test]
fn the_same_camera_from_two_peers_shares_its_folder_and_key() {
    let draft = |peer: Option<&str>| {
        Draft::new(&DraftInput {
            model: "m",
            device: "openvino:cpu",
            request_id: "abc",
            routed_from: None,
            image_name: "Driveway.20240101_120000.jpg",
            stats: crate::image_stats::ImageStats::default(),
            width: 100,
            height: 80,
            threshold: 0.5,
            near_margin: None,
            peer: peer.map(|p| p.parse().unwrap()),
        })
    };
    let (a, b) = (draft(Some("10.0.0.7")), draft(Some("::ffff:10.0.0.8")));
    assert_eq!(
        (a.record.camera.as_str(), b.record.camera.as_str()),
        ("driveway", "driveway")
    );
    assert_eq!(a.record.camera_key, "m|cam:driveway");
    assert_eq!(b.record.camera_key, a.record.camera_key);
    assert_eq!(a.record.peer.as_deref(), Some("10.0.0.7"));
    assert_eq!(b.record.peer.as_deref(), Some("10.0.0.8"), "plain IPv4");
    let v = serde_json::to_value(&a.record).unwrap();
    assert_eq!(v["peer"], "10.0.0.7");
    let none = draft(None);
    assert_eq!(none.record.camera_key, a.record.camera_key);
    let v = serde_json::to_value(&none.record).unwrap();
    assert!(v.get("peer").is_none(), "absent when unknown: {v}");
}

// QA-186: a Blue Iris camera short-named AUX gets a folder Windows can create.
#[test]
fn a_draft_of_a_camera_named_like_a_windows_device_gets_a_safe_folder() {
    let d = Draft::new(&DraftInput {
        model: "m",
        device: "openvino:cpu",
        request_id: "abc",
        routed_from: None,
        image_name: "AUX.20261116_140211.jpg",
        stats: crate::image_stats::ImageStats::default(),
        width: 100,
        height: 80,
        threshold: 0.5,
        near_margin: None,
        peer: None,
    });
    assert_eq!(d.record.camera_key, "m|cam:aux");
    assert_ne!(d.record.camera, "aux");
    assert_eq!(d.record.camera, "aux_");
    assert!(!crate::fsx::is_windows_reserved(&d.record.camera));
}

#[test]
fn draft_records_detections_with_labels_and_clamped_boxes() {
    let stats = crate::image_stats::ImageStats {
        is_ir: true,
        ..Default::default()
    };
    let mut d = Draft::new(&DraftInput {
        model: "m",
        device: "openvino:cpu",
        request_id: "abc",
        routed_from: Some("primary"),
        image_name: "Driveway.20240101_120000.jpg",
        stats,
        width: 100,
        height: 80,
        threshold: 0.5,
        near_margin: Some(0.1),
        peer: None,
    });
    assert_eq!(d.record.scene, "ir");
    assert_eq!(d.record.camera, "driveway");
    assert_eq!(d.record.camera_key, "m|cam:driveway");
    let det = |x1: f32, score: f32, class_id: usize| Detection {
        x1,
        y1: -5.0,
        x2: 150.0,
        y2: 40.04,
        score,
        class_id,
    };
    let classes = vec!["person".to_string()];
    let below: Vec<Detection> = (0..30)
        .map(|i| det(1.0, 0.4 + i as f32 / 1000.0, 0))
        .collect();
    d.set_detections(
        &[det(10.0, 0.8, 0)],
        &below,
        &[(det(20.0, 0.55, 3), SuppressReason::Aspect)],
        &classes,
    );
    assert_eq!(d.record.raw[0].label, "person");
    assert_eq!(d.record.raw[0].bbox, [10.0, 0.0, 100.0, 40.0]);
    assert_eq!(d.record.below_threshold.len(), MAX_BELOW);
    assert!(d.record.below_threshold[0].score >= d.record.below_threshold[1].score);
    assert_eq!(d.record.suppressed[0].label, "class_3");
    assert_eq!(d.record.suppressed[0].reason, "aspect");
    d.set_verify(record::VerifyInfo {
        verifier: "v".into(),
        mode: "crop".into(),
        candidates: vec![record::VerifyCandidate {
            label: "person".into(),
            score: 0.8,
            bbox: [1.0, 2.0, 3.0, 4.0],
            outcome: "rejected".into(),
        }],
        ..Default::default()
    });
    assert_eq!(d.record.suppressed.len(), 2);
    assert_eq!(d.record.suppressed[1].reason, "verify");
}

#[test]
fn a_brief_of_another_folder_is_kept_for_a_moment_and_a_status_reads_now() {
    let (tx, _rx) = crossbeam_channel::bounded::<Msg>(1);
    let c = collector(tx, "x");
    let dir = std::env::temp_dir().join(format!("bop-brief-{}", uuid::Uuid::new_v4()));
    let day = dir.join("ir/cam/2026-10-22");
    std::fs::create_dir_all(&day).unwrap();
    assert_eq!(c.brief_of(&dir).summary.frames, 0);
    let line = record::IndexLine {
        id: "a".into(),
        timestamp: "2026-10-22T00:00:00Z".into(),
        scene: "ir".into(),
        camera: "cam".into(),
        model: "m".into(),
        buckets: vec![],
        labels: vec![],
        bytes: 1,
    };
    let text = serde_json::to_string(&line).unwrap();
    std::fs::write(day.join(layout::INDEX_FILE), text + "\n").unwrap();
    assert_eq!(c.brief_of(&dir).summary.frames, 0, "kept");
    assert_eq!(
        c.status_of(&dir).summary.frames,
        1,
        "not kept: a page asked"
    );
    // Past its time.
    assert_eq!(c.brief_summary(&dir, Duration::ZERO).frames, 1);
    assert_eq!(c.brief_of(&dir).summary.frames, 1, "replaced");
    // Per folder.
    let other = dir.join("other");
    assert_eq!(c.brief_of(&other).summary.frames, 0);
    assert_eq!(c.brief_of(&dir).summary.frames, 1);
    // The collector's own folder never goes through it.
    c.status.lock().unwrap().dir = Some(dir.clone());
    c.status.lock().unwrap().summary.frames = 7;
    assert_eq!(c.brief_of(&dir).summary.frames, 7);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 2026-11 phase 6: an idle collector thread blocks on its channel; it wakes on its own
/// only for the disk re-arm check while collection is stopped and for its prune timer.
#[test]
fn an_idle_collector_waits_for_a_message() {
    let five = Duration::from_secs(5);
    assert_eq!(next_wake(false, None), None);
    assert_eq!(next_wake(true, None), Some(store::FREE_CHECK_INTERVAL));
    assert_eq!(next_wake(false, Some(five)), Some(five));
    assert_eq!(next_wake(true, Some(five)), Some(five));
    assert_eq!(
        next_wake(true, Some(PRUNE_INTERVAL)),
        Some(store::FREE_CHECK_INTERVAL)
    );
}

/// With collection off or without caps, a running thread still hears that the folder is gone
/// (it forgets the figures and that it was stopped); no thread is started for that.
#[test]
fn a_running_collector_hears_of_a_missing_folder_with_collection_off() {
    let tmp = Tmp::new();
    let mut s = settings_for(&tmp.0.join("drive/dataset"));
    s.enabled = false;
    for max_bytes in [0, 1] {
        s.max_bytes = max_bytes;
        s.max_age_days = 0;
        let idle = Collector::new();
        idle.request_prune(s.clone());
        assert!(matches!(*idle.thread.lock().unwrap(), Thread::Idle));
        let (tx, rx) = crossbeam_channel::bounded::<Msg>(1);
        collector(tx, "x").request_prune(s.clone());
        assert!(matches!(rx.try_recv(), Ok(Msg::Prune(_))), "{max_bytes}");
    }
    // Collection on: the thread is started to say it.
    s.enabled = true;
    let c = Collector::new();
    c.request_prune(s);
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Running(_)));
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
}

/// P1: a page reads of a missing folder why, and never the figures it had before.
#[test]
fn the_status_of_a_missing_folder_has_its_reason_and_no_figures() {
    let tmp = Tmp::new();
    let c = Collector::new();
    let s = settings_for(&tmp.0.join("drive/dataset"));
    {
        let mut st = c.status.lock().unwrap();
        st.dir = Some(s.dir.clone());
        st.summary.frames = 7;
    }
    for st in [c.status_for(&s), c.brief_for(&s)] {
        let p = st.folder_problem.clone().unwrap();
        assert!(p.contains(&s.dir.display().to_string()), "{p}");
        assert_eq!(st.summary.frames, 0);
        let h = health::Health::of(true, &st, health::Counts::default());
        assert_eq!(h.note, None, "the missing folder is said on its own");
    }
    std::fs::create_dir(tmp.0.join("drive")).unwrap();
    assert!(c.brief_for(&s).folder_problem.is_some());
    std::fs::create_dir(&s.dir).unwrap();
    let st = c.brief_for(&s);
    assert_eq!((st.folder_problem, st.summary.frames), (None, 7));
}

/// A clean-up that waits for a lock is told of its own folder, never of one just chosen.
#[test]
fn a_clean_up_that_waits_is_told_of_its_own_folder_only() {
    let (tmp, other) = (Tmp::new(), Tmp::new());
    let c = Collector::new();
    {
        let mut st = c.status.lock().unwrap();
        st.dir = Some(tmp.0.clone());
        st.busy = Some(health::LastError {
            message: "waits".into(),
            at: "t".into(),
        });
    }
    let shown = |dir: &std::path::Path| {
        let st = c.brief_for(&settings_for(dir));
        health::Health::of(true, &st, health::Counts::default()).last_error
    };
    assert_eq!(shown(&tmp.0).as_deref(), Some("waits"));
    assert_eq!(shown(&other.0), None);
}

/// RA-111: with collection off and both caps 0 the sweeper's request starts no thread. A running one
/// hears of it: a clean-up that waited for a lock is then over.
#[test]
fn a_prune_request_with_nothing_to_delete_starts_no_thread() {
    let tmp = Tmp::new();
    let c = Collector::new();
    let mut s = settings_for(&tmp.0);
    s.enabled = false;
    s.max_bytes = 0;
    s.max_age_days = 0;
    c.request_prune(s.clone());
    assert!(matches!(*c.thread.lock().unwrap(), Thread::Idle));
    let (tx, rx) = crossbeam_channel::bounded::<Msg>(1);
    collector(tx, "x").request_prune(s);
    assert!(matches!(rx.try_recv(), Ok(Msg::Prune(_))));
}

static HELD: AtomicBool = AtomicBool::new(false);
static LET_GO: AtomicBool = AtomicBool::new(false);

/// Keeps the collector thread until [`LET_GO`], also past its stop (a slow disk).
fn outlasts_the_stop(_: &std::path::Path) {
    HELD.store(true, Ordering::SeqCst);
    let deadline = Instant::now() + Duration::from_secs(20);
    while !LET_GO.load(Ordering::SeqCst) && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(2));
    }
}

/// What waits for a lock ends with the thread, also with one that outlasts its stop and tells of it
/// late: after an in-process restart with collection off and no caps no thread would start to end it.
#[test]
fn a_clean_up_that_waits_ends_with_the_thread() {
    let within = |what: &str, done: &dyn Fn() -> bool| {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !done() {
            assert!(Instant::now() < deadline, "{what}");
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    let tmp = Tmp::new();
    let c = Collector::new();
    c.submit(person_frame(&tmp.0, "abcd1234"));
    wait_saved(&c);
    let _hook = HookGuard::set(&tmp.0, outlasts_the_stop);
    let mut off = settings_for(&tmp.0);
    (off.enabled, off.max_bytes, off.max_age_days) = (false, 0, 0);
    c.request_prune(off);
    within("the thread is held", &|| HELD.load(Ordering::SeqCst));
    c.stop_for_exit(Instant::now());
    c.status.lock().unwrap().busy = Some(health::LastError {
        message: "waits".into(),
        at: "t".into(),
    });
    LET_GO.store(true, Ordering::SeqCst);
    within("it is told of for ever", &|| {
        c.status.lock().unwrap().busy.is_none()
    });
}

/// Another process writes a frame into `dir` and tells nobody (`train import` on the command line).
fn foreign_frame(dir: &std::path::Path) {
    let img = crate::image::RgbImage {
        width: 16,
        height: 8,
        rgb: vec![90; 16 * 8 * 3],
    };
    let jpeg = crate::image::encode_jpeg(&img, 90).unwrap();
    let mut record = Record {
        scene: "ir".into(),
        camera: "gate".into(),
        ..record::empty_record()
    };
    layout::write_frame(
        &dir.join("ir/gate/2026-01-01"),
        "20260101T000000000Z_imp-aaaa-00001",
        &jpeg,
        &mut record,
    )
    .unwrap();
}

/// Wait (10 s at most) until `done`.
fn within(what: &str, done: &dyn Fn() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(10);
    while !done() {
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// N13: frames another process imports while the collector runs show on the pages, which only ask.
#[test]
fn a_page_that_asks_brings_the_frames_of_another_process_in() {
    let tmp = Tmp::new();
    let c = Collector::new();
    c.submit(person_frame(&tmp.0, "abcd1234"));
    wait_saved(&c);
    foreign_frame(&tmp.0);
    let first = c.brief_of(&tmp.0).summary.frames;
    assert_eq!(first, 1, "the page that asks does not wait for the look");
    within("the frame is never counted", &|| {
        c.brief_of(&tmp.0).summary.frames == 2
    });
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
}

static BUSY: AtomicBool = AtomicBool::new(false);
static GO_ON: AtomicBool = AtomicBool::new(false);

/// Keeps the collector thread busy until [`GO_ON`].
fn busy_until_told(_: &std::path::Path) {
    BUSY.store(true, Ordering::SeqCst);
    within("never told to go on", &|| GO_ON.load(Ordering::SeqCst));
}

/// N13: the rescan at the end of an import is done although the queue was full when it was asked for.
#[test]
fn a_rescan_asked_for_with_a_full_queue_is_done() {
    let tmp = Tmp::new();
    let c = Collector::new();
    c.submit(person_frame(&tmp.0, "abcd1234"));
    wait_saved(&c);
    let _hook = HookGuard::set(&tmp.0, busy_until_told);
    c.request_prune(settings_for(&tmp.0));
    within("the thread is busy", &|| BUSY.load(Ordering::SeqCst));
    while c.resume() {}
    assert_eq!(c.pending(), QUEUE);
    foreign_frame(&tmp.0);
    c.rescan_if_running(&tmp.0);
    GO_ON.store(true, Ordering::SeqCst);
    // Not through a page, which would ask for a look.
    within("the rescan is lost", &|| {
        c.status.lock().unwrap().summary.frames == 2
    });
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
}

/// N13: however many pages ask, one look is asked for at a time, and none before the pause is over;
/// a folder that is not the collector's asks for none.
#[test]
fn pages_ask_for_one_look_at_a_time() {
    let tmp = Tmp::new();
    let (tx, rx) = crossbeam_channel::bounded::<Msg>(QUEUE);
    let c = collector(tx, "x");
    let asks = match &*c.thread.lock().unwrap() {
        Thread::Running(r) => r.asks.clone(),
        other => panic!("{other:?}"),
    };
    let wakes = || {
        for _ in 0..5 {
            c.brief_of(&tmp.0);
        }
        rx.try_iter().filter(|m| matches!(m, Msg::Wake)).count()
    };
    assert_eq!(wakes(), 0, "not the collector's folder: the page reads it");
    c.status.lock().unwrap().dir = Some(tmp.0.clone());
    assert_eq!(wakes(), 1);
    assert_eq!(wakes(), 0, "asked for already");
    let mut st = store::Store::with_probe(c.status.clone(), Box::new(|_| None));
    answer(&mut st, &asks);
    assert_eq!(wakes(), 0, "just looked");
    assert!(asks.lock().unwrap().next_look.unwrap() > Instant::now() + LOOK_INTERVAL / 2);
    asks.lock().unwrap().next_look = Some(Instant::now());
    assert_eq!(wakes(), 1, "the pause is over");
}

/// A look waits 30 s after the last one, or 20 times as long as that one took.
#[test]
fn a_slow_look_is_followed_by_a_longer_pause() {
    assert_eq!(look_pause(Duration::from_millis(40)), LOOK_INTERVAL);
    assert_eq!(look_pause(Duration::from_secs(9)), Duration::from_secs(180));
}

/// N86: settings changed after a disk stop start the collector again, and the page says so at once,
/// also when the next frame is one no bucket wants.
#[test]
fn a_settings_change_after_a_disk_stop_shows_at_once() {
    use std::sync::atomic::AtomicU64;
    let dir = Tmp::new();
    let c = Collector::new();
    let free = Arc::new(AtomicU64::new(1024 * 1024));
    let probe = free.clone();
    let mut st = store::Store::with_probe(
        c.status.clone(),
        Box::new(move |_| Some(probe.load(Ordering::Relaxed))),
    );
    let (mut last, mut last_prune) = (None, Instant::now());
    let mut send = |f: Frame| {
        dispatch(&mut st, Msg::Frame(Box::new(f)), &mut last, &mut last_prune);
    };
    send(person_frame(&dir.0, "r1"));
    let page = |s: &CollectSettings| (c.status_for(s).disabled, c.brief_for(s).disabled);
    let (full, brief) = page(&settings_for(&dir.0));
    assert!(full.unwrap().contains("low disk space"));
    assert!(brief.is_some());
    free.store(u64::MAX / 2, Ordering::Relaxed);
    let mut changed = settings_for(&dir.0);
    changed.max_bytes += 1;
    // Nothing found in it, and that bucket is off.
    changed.buckets.empty.enabled = false;
    let mut nothing = person_frame(&dir.0, "r2");
    nothing.record.record.raw.clear();
    nothing.record.record.predictions.clear();
    nothing.settings = Arc::new(changed.clone());
    send(nothing);
    assert_eq!(page(&changed), (None, None));
    assert!(
        c.status.lock().unwrap().last_saved_at.is_none(),
        "not saved"
    );
}

/// The pages that ask after the settings were saved do not wait for the next frame: a stop made under
/// other settings is over. Under the same ones it stands.
#[test]
fn a_saved_settings_change_ends_a_disk_stop_with_no_frame() {
    let dir = Tmp::new();
    let c = Collector::new();
    let mut st = store::Store::with_probe(c.status.clone(), Box::new(|_| Some(1024 * 1024)));
    let (mut last, mut last_prune) = (None, Instant::now());
    let frame = Msg::Frame(Box::new(person_frame(&dir.0, "r1")));
    dispatch(&mut st, frame, &mut last, &mut last_prune);
    let stopped =
        |s: &CollectSettings| [c.status_for(s), c.brief_for(s)].map(|s| s.disabled.is_some());
    let was = settings_for(&dir.0);
    assert_eq!(stopped(&was), [true; 2]);
    let mut changed = was.clone();
    changed.max_bytes += 1;
    assert_eq!(stopped(&changed), [false; 2]);
    // Put back before any frame came: the collector is still stopped under them.
    assert_eq!(stopped(&was), [true; 2]);
    // Off: nothing is stopped, and the frames that would tell the collector do not come.
    let mut off = was;
    off.enabled = false;
    assert_eq!(stopped(&off), [false; 2]);
}

/// With the thread gone nobody keeps its figures current, so the pages read the folder themselves: after
/// a stop, whatever it cut short.
#[test]
fn a_stopped_collector_describes_no_folder() {
    let tmp = Tmp::new();
    let c = Collector::new();
    c.submit(person_frame(&tmp.0, "abcd1234"));
    wait_saved(&c);
    assert_eq!(c.status.lock().unwrap().dir.as_deref(), Some(&*tmp.0));
    c.stop_for_exit(Instant::now() + Duration::from_secs(10));
    assert_eq!(c.status.lock().unwrap().dir, None);
    foreign_frame(&tmp.0);
    let shown = c.status_of(&tmp.0);
    assert_eq!(shown.summary.frames, 2);
    assert_eq!(shown.usage, crate::retention::dataset_usage(&tmp.0));
}

/// The collector takes the folder over while a page reads it itself: the page still gets sizes. The
/// second day's index is a pipe, so the page's scan waits there until the test lets it go on.
#[cfg(unix)]
#[test]
fn a_status_read_while_the_collector_takes_the_folder_over_has_its_sizes() {
    let tmp = Tmp::new();
    foreign_frame(&tmp.0);
    let day = tmp.0.join("ir/gate/2026-01-02");
    std::fs::create_dir(&day).unwrap();
    let pipe = day.join(layout::INDEX_FILE);
    let made = std::process::Command::new("mkfifo").arg(&pipe).status();
    assert!(made.unwrap().success());
    let c = Arc::new(Collector::new());
    let (page, dir) = (c.clone(), tmp.0.clone());
    let (answer, answered) = crossbeam_channel::bounded(1);
    std::thread::spawn(move || {
        let _ = answer.send(page.status_of(&dir));
    });
    let (opened, scanning) = crossbeam_channel::bounded(1);
    std::thread::spawn(move || {
        // Opens once the scan reads it.
        let _ = opened.send(std::fs::File::options().write(true).open(&pipe).unwrap());
    });
    let hold = scanning.recv_timeout(Duration::from_secs(10)).unwrap();
    c.status.lock().unwrap().dir = Some(tmp.0.clone());
    drop(hold);
    // Not for ever: a page that opened the pipe twice would wait for a writer that is gone.
    let shown = answered.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(shown.summary.frames, 1);
    assert!(shown.usage.prunable_bytes > 0, "{:?}", shown.usage);
}

/// Whatever way the thread ends, a panic too.
#[test]
fn a_thread_that_panics_describes_no_folder_either() {
    let status = Arc::new(Mutex::new(Status {
        dir: Some(PathBuf::from("dataset")),
        ..Status::default()
    }));
    let ended = Ended(status.clone());
    let thread = std::thread::spawn(move || {
        let _ended = ended;
        panic!("a test");
    });
    assert!(thread.join().is_err());
    assert_eq!(status.lock_recover().dir, None);
}
