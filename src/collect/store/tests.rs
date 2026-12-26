//! Tests of the collector thread's state ([`super::Store`]) on temporary dataset folders: rate limits
//! and sampling, dedup, the disk guard, a missing folder and the prune.

use super::*;
use crate::collect::record::{Det, Record};
use crate::collect::{CollectConfig, Draft};
use crate::image::RgbImage;
use std::sync::atomic::{AtomicU64, Ordering};

const MB: u64 = 1024 * 1024;
/// Free space under the stop point, between it and the re-arm point, and above that.
const LOW: u64 = 100 * MB;
const BETWEEN: u64 = (crate::retention::MIN_FREE_MB + 100) * MB;
const PLENTY: u64 = (crate::retention::MIN_FREE_MB + REARM_MARGIN_MB) * MB;

/// A store whose free-space probe answers `free`.
fn probed_store(free: &Arc<AtomicU64>, shared: &Arc<Mutex<Status>>) -> Store {
    let free = free.clone();
    Store::with_probe(
        shared.clone(),
        Box::new(move |_| Some(free.load(Ordering::Relaxed))),
    )
}

pub(crate) struct Tmp(pub crate::test_dirs::TempDir);
impl Tmp {
    pub(crate) fn new() -> Self {
        Self(crate::test_dirs::TempDir::new("collect"))
    }
}

fn settings(dir: &Path, edit: impl FnOnce(&mut CollectConfig)) -> Arc<CollectSettings> {
    let mut c = CollectConfig {
        enabled: true,
        dir: Some(dir.to_path_buf()),
        ..CollectConfig::default()
    };
    edit(&mut c);
    Arc::new(CollectSettings::from_config(&c, dir))
}

/// A JPEG of a scene: `seed` picks the pattern (different seeds hash far apart).
fn jpeg(seed: u32) -> bytes::Bytes {
    let (w, h) = (96u32, 64u32);
    let img = RgbImage {
        width: w,
        height: h,
        rgb: (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let v = ((x * (seed + 1) * 37 + y * 11 * (seed + 3)) % 251) as u8;
                [v, v / 2, 255 - v]
            })
            .collect(),
    };
    crate::image::encode_jpeg(&img, 90).unwrap().into()
}

fn base(camera: &str, rid: &str, at: SystemTime) -> Draft {
    Draft {
        at,
        record: Record {
            camera: camera.into(),
            camera_key: format!("m|cam:{camera}"),
            request_id: rid.into(),
            ..crate::collect::record::empty_record()
        },
    }
}

fn positive(camera: &str, rid: &str, at: SystemTime) -> Draft {
    let mut d = base(camera, rid, at);
    let det = Det {
        label: "person".into(),
        score: 0.9,
        bbox: [1.0, 1.0, 10.0, 20.0],
    };
    d.record.raw = vec![det.clone()];
    d.record.predictions = vec![det];
    d
}

fn frame(s: &Arc<CollectSettings>, d: Draft, seed: u32) -> Frame {
    Frame {
        settings: s.clone(),
        image: jpeg(seed),
        record: d,
    }
}

fn store() -> Store {
    Store::with_probe(Arc::new(Mutex::new(Status::default())), Box::new(|_| None))
}

fn t(secs: u64) -> SystemTime {
    SystemTime::UNIX_EPOCH + Duration::from_secs(1_790_000_000 + secs)
}

#[test]
fn saves_image_sidecar_and_index_atomically() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    let out = st.handle(frame(&s, positive("drive", "abcd1234", t(0)), 1));
    let Handled::Saved { rel, buckets } = out else {
        panic!("{out:?}")
    };
    assert_eq!(buckets, vec![Bucket::Positive]);
    assert!(rel.starts_with("day/drive/"), "{rel}");
    assert!(rel.ends_with("_abcd1234.jpg"), "{rel}");
    let jpg = layout::resolve(&tmp.0, &rel, "jpg").unwrap();
    assert_eq!(
        std::fs::read(&jpg).unwrap(),
        jpeg(1).to_vec(),
        "original bytes"
    );
    let side: Record =
        serde_json::from_slice(&std::fs::read(jpg.with_extension("json")).unwrap()).unwrap();
    assert_eq!(side.version, RECORD_VERSION);
    assert_eq!(side.buckets, vec![Bucket::Positive]);
    assert_eq!(side.matched, vec![Bucket::Positive]);
    assert_eq!(side.dhash.len(), 16);
    assert!(side.image.original);
    let day = jpg.parent().unwrap();
    let idx = layout::read_index(&day.join(layout::INDEX_FILE));
    assert_eq!(idx.len(), 1);
    assert_eq!(idx[0].id, side.id);
    // No temporary files left behind.
    let leftovers: Vec<_> = std::fs::read_dir(day)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
        .collect();
    assert!(leftovers.is_empty());
    // The summary rebuilt from disk equals the live one.
    assert_eq!(Summary::scan(&tmp.0), st.summary);
    assert_eq!(st.summary.count("day", Bucket::Positive), 1);
}

/// Audit 2026-11 phase 9 (Q:collect-7), pinned before the shared frame writer: the record's id
/// and image, the index line's bytes (image + sidecar) and the usage the store adds them to.
#[test]
fn a_saved_frame_counts_its_image_and_sidecar_bytes() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    st.zone = Some(crate::clock::Zone::Utc);
    let before = st.usage.prunable_bytes;
    let out = st.handle(frame(&s, positive("drive", "ab/cd", t(0)), 1));
    let Handled::Saved { rel, .. } = out else {
        panic!("{out:?}")
    };
    assert_eq!(rel, "day/drive/2026-09-21/20260921T141320000Z_abcd.jpg");
    let jpg = layout::resolve(&tmp.0, &rel, "jpg").unwrap();
    let side = std::fs::read(jpg.with_extension("json")).unwrap();
    let rec: Record = serde_json::from_slice(&side).unwrap();
    assert_eq!(rec.id, "20260921T141320000Z_abcd");
    assert_eq!(
        rec.image,
        crate::collect::record::ImageInfo {
            file: "20260921T141320000Z_abcd.jpg".into(),
            bytes: jpeg(1).len() as u64,
            original: true,
        }
    );
    assert_eq!(side, serde_json::to_vec_pretty(&rec).unwrap());
    let total = (jpeg(1).len() + side.len()) as u64;
    let idx = layout::read_index(&jpg.parent().unwrap().join(layout::INDEX_FILE));
    assert_eq!(idx, [crate::collect::record::IndexLine::of(&rec, total)]);
    assert_eq!(st.usage.prunable_bytes, before + total);
}

#[test]
fn day_folders_and_stems_follow_the_zone() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    // 2026-09-22T00:13:20Z: still the 21st in Los Angeles (PDT), the 22nd in UTC and India.
    let at = t(10 * 3600);
    let saved = |st: &mut Store, camera: &str, rid: &str, seed: u32| {
        let out = st.handle(frame(&s, positive(camera, rid, at), seed));
        let Handled::Saved { rel, .. } = out else {
            panic!("{out:?}")
        };
        rel
    };
    st.zone = Some("America/Los_Angeles".parse().unwrap());
    let la = saved(&mut st, "a", "r1", 1);
    assert_eq!(la, "day/a/2026-09-21/20260921T171320000-0700_r1.jpg");
    st.zone = Some(crate::clock::Zone::Utc);
    let utc = saved(&mut st, "b", "r2", 2);
    assert_eq!(utc, "day/b/2026-09-22/20260922T001320000Z_r2.jpg");
    st.zone = Some("+05:30".parse().unwrap());
    let ist = saved(&mut st, "c", "r3", 3);
    assert_eq!(ist, "day/c/2026-09-22/20260922T054320000p0530_r3.jpg");
    for rel in [&la, &utc, &ist] {
        let r = layout::parse_rel(rel).unwrap();
        assert_eq!(
            crate::clock::parse_frame_stamp(&r.stem),
            Some(at.into()),
            "{rel}"
        );
        let jpg = layout::resolve(&tmp.0, rel, "jpg").unwrap();
        let side: Record =
            serde_json::from_slice(&std::fs::read(jpg.with_extension("json")).unwrap()).unwrap();
        assert_eq!(side.id, r.stem);
    }
    assert_eq!(Summary::scan(&tmp.0), st.summary);
}

/// S2b (d): the per-camera rate limit is per camera and address: the same camera name from
/// another address is not held back by the first one's frame (a LAN client naming its
/// uploads like a camera cannot use up that camera's limit), and both frames land in the
/// camera's one folder with the same `camera_key`.
#[test]
fn rate_limits_are_per_peer_and_the_folder_is_not() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 30
    });
    let mut st = store();
    let from = |peer: &str, rid: &str, at: SystemTime| {
        let mut d = positive("drive", rid, at);
        d.record.peer = Some(peer.to_string());
        d
    };
    let saved = |out: Handled| match out {
        Handled::Saved { rel, .. } => rel,
        other => panic!("{other:?}"),
    };
    let a = saved(st.handle(frame(&s, from("10.0.0.7", "r1", t(0)), 1)));
    let b = saved(st.handle(frame(&s, from("10.0.0.8", "r2", t(5)), 2)));
    assert_eq!(
        st.handle(frame(&s, from("10.0.0.7", "r3", t(10)), 3)),
        Handled::Dropped(Dropped::Rate),
        "the first address is still limited"
    );
    let folder = |rel: &str| rel.rsplit_once('/').unwrap().0.to_string();
    assert_eq!(folder(&a), folder(&b));
    assert!(a.starts_with("day/drive/"), "{a}");
    for rel in [&a, &b] {
        let jpg = layout::resolve(&tmp.0, rel, "jpg").unwrap();
        let side: Record =
            serde_json::from_slice(&std::fs::read(jpg.with_extension("json")).unwrap()).unwrap();
        assert_eq!(
            (side.camera.as_str(), side.camera_key.as_str()),
            ("drive", "m|cam:drive")
        );
    }
    assert_eq!(st.cameras(), 2, "two limit keys, one camera");
    // No address: the camera alone, as before.
    let mut d = positive("drive", "r4", t(20));
    d.record.peer = None;
    assert_eq!(limit_key(&d.record), "drive");
    // One client: loopback in either family, and one IPv6 /64.
    let key = |peer: &str| {
        let mut d = positive("drive", "r5", t(20));
        d.record.peer = Some(peer.to_string());
        limit_key(&d.record)
    };
    assert_eq!(key("::1"), key("127.0.0.1"));
    assert_eq!(key("fd00:1:2:3::a"), key("fd00:1:2:3::b"));
    assert_ne!(key("fd00:1:2:3::a"), key("fd00:1:2:4::a"));
}

#[test]
fn per_camera_interval_and_sampling() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 30
    });
    let mut st = store();
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Saved { .. }
    ));
    // Same camera within 30 s: rate limited (even though the scene differs).
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2", t(10)), 2)),
        Handled::Dropped(Dropped::Rate)
    );
    // Another camera is independent.
    assert!(matches!(
        st.handle(frame(&s, positive("b", "r3", t(10)), 3)),
        Handled::Saved { .. }
    ));
    // After the interval: saved again.
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r4", t(31)), 4)),
        Handled::Saved { .. }
    ));
    // rate 0: never; a disabled bucket: not matched at all.
    let s0 = settings(&tmp.0, |c| c.buckets.positive.rate = 0.0);
    assert_eq!(
        st.handle(frame(&s0, positive("c", "r5", t(100)), 5)),
        Handled::Dropped(Dropped::Rate)
    );
    let off = settings(&tmp.0, |c| c.buckets.positive.enabled = false);
    assert_eq!(
        st.handle(frame(&off, positive("c", "r6", t(200)), 6)),
        Handled::NoBucket
    );
    let disabled = settings(&tmp.0, |c| c.enabled = false);
    assert_eq!(
        st.handle(frame(&disabled, positive("c", "r7", t(300)), 7)),
        Handled::Off
    );
}

#[test]
fn sampling_rate_is_close_to_the_setting() {
    let n = 20_000;
    let kept = (0..n)
        .filter(|i| sample(&format!("{i:08x}"), Bucket::Empty) < 0.25)
        .count();
    let share = kept as f64 / f64::from(n);
    assert!((share - 0.25).abs() < 0.02, "{share}");
    assert_eq!(sample("abc", Bucket::Empty), sample("abc", Bucket::Empty));
}

// QA-192: the sampling hash is pinned to fixed values: a change would move which frames a
// `rate` below 1 keeps (FNV-1a 64 of the id, 0xff, the bucket name; then fmix64).
#[test]
fn the_sampling_hash_is_pinned() {
    let bits = |id: &str, b: Bucket| sample(id, b).to_bits();
    assert_eq!(bits("", Bucket::Empty), 4_602_976_074_687_621_006);
    assert_eq!(bits("abc", Bucket::Empty), 4_598_601_937_906_302_452);
    assert_eq!(bits("abc", Bucket::Positive), 4_602_658_211_284_360_880);
    assert_eq!(
        bits("req-0001", Bucket::NearThreshold),
        4_578_650_398_360_034_880
    );
    // About 0.27: kept at a rate of 0.3, dropped at 0.25.
    assert!((sample("abc", Bucket::Empty) - 0.273_687_627_472_070_76).abs() < 1e-15);
}

/// An empty frame at night or IR is kept after the shorter `night_interval` (120 s); a day one
/// waits the full 600 s.
#[test]
fn night_and_ir_empty_frames_use_the_night_interval() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    let scene = |cam: &str, rid: &str, at: u64, scene: &str| {
        let mut d = base(cam, rid, t(at));
        d.record.scene = scene.into();
        d
    };
    for (cam, scene_name) in [("n", "night"), ("i", "ir"), ("d", "day")] {
        assert!(matches!(
            st.handle(frame(&s, scene(cam, "r1", 0, scene_name), 1)),
            Handled::Saved { .. }
        ));
        // 60 s on: limited in every scene.
        assert_eq!(
            st.handle(frame(&s, scene(cam, "r2", 60, scene_name), 2)),
            Handled::Dropped(Dropped::Rate),
            "{scene_name}"
        );
        // 130 s on: night / IR are due again, day is not.
        let out = st.handle(frame(&s, scene(cam, "r3", 130, scene_name), 3));
        if scene_name == "day" {
            assert_eq!(out, Handled::Dropped(Dropped::Rate));
            assert!(matches!(
                st.handle(frame(&s, scene(cam, "r4", 601, scene_name), 4)),
                Handled::Saved { .. }
            ));
        } else {
            assert!(
                matches!(out, Handled::Saved { .. }),
                "{scene_name}: {out:?}"
            );
        }
    }
}

/// One camera, mixed scenes: the empty bucket has a single clock, the interval depends on the
/// scene of the frame that asks.
#[test]
fn mixed_scenes_share_one_clock_with_the_asking_frames_interval() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    let mut f = |rid: &str, at: u64, scene: &str, seed: u32| {
        let mut d = base("a", rid, t(at));
        d.record.scene = scene.into();
        st.handle(frame(&s, d, seed))
    };
    assert!(matches!(f("r1", 0, "day", 1), Handled::Saved { .. }));
    assert!(matches!(f("r2", 130, "night", 2), Handled::Saved { .. }));
    assert_eq!(
        f("r3", 601, "day", 3),
        Handled::Dropped(Dropped::Rate),
        "600 s from the night save at 130 s"
    );
    assert!(matches!(f("r4", 731, "day", 4), Handled::Saved { .. }));
}

/// Unset night interval: never stricter than the day interval.
#[test]
fn an_unset_night_interval_is_never_stricter_than_the_day_one() {
    for day in [0u32, 30] {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| c.buckets.empty.per_camera_min_interval_s = day);
        let mut st = store();
        let mut n = 0u32;
        let mut go = |at: u64, scene: &str| {
            n += 1;
            let mut d = base("a", &format!("r{n}"), t(at));
            d.record.scene = scene.into();
            st.handle(frame(&s, d, n))
        };
        assert!(matches!(go(0, "night"), Handled::Saved { .. }));
        assert!(
            matches!(go(31, "night"), Handled::Saved { .. }),
            "day {day}"
        );
        if day == 0 {
            assert!(matches!(go(32, "ir"), Handled::Saved { .. }));
        } else {
            assert_eq!(go(40, "ir"), Handled::Dropped(Dropped::Rate));
        }
    }
}

#[test]
fn a_night_interval_of_zero_is_no_limit() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.empty.night_interval_s = Some(0));
    let mut st = store();
    for (i, at) in [0u64, 1, 2].into_iter().enumerate() {
        let mut d = base("a", &format!("r{i}"), t(at));
        d.record.scene = "ir".into();
        assert!(
            matches!(st.handle(frame(&s, d, i as u32 + 1)), Handled::Saved { .. }),
            "{i}"
        );
    }
    // A day frame is still held to 600 s.
    let mut d = base("a", "rd", t(3));
    d.record.scene = "day".into();
    assert_eq!(st.handle(frame(&s, d, 9)), Handled::Dropped(Dropped::Rate));
}

/// Forgetting never lets a night frame in before the night interval is over.
#[test]
fn a_camera_inside_a_longer_night_interval_is_kept() {
    let tmp = Tmp::new();
    let two_days = 2 * CAMERA_IDLE.as_secs();
    let s = settings(&tmp.0, |c| {
        c.buckets.empty.night_interval_s = Some(u32::try_from(two_days).unwrap())
    });
    let mut st = store();
    let mut night = |cam: &str, rid: &str, at: u64, seed: u32| {
        let mut d = base(cam, rid, t(at));
        d.record.scene = "night".into();
        st.handle(frame(&s, d, seed))
    };
    assert!(matches!(night("a", "a1", 0, 1), Handled::Saved { .. }));
    let later = two_days * 3 / 4;
    assert!(matches!(night("b", "b1", later, 2), Handled::Saved { .. }));
    assert_eq!(
        night("a", "a2", later, 3),
        Handled::Dropped(Dropped::Rate),
        "past a day, inside the night interval: a is still limited"
    );
}

/// Both modes: `dhash` is the rule from before `both`, and on these pictures (the same one, or
/// one far apart) `both` decides alike.
#[test]
fn near_duplicates_of_a_camera_are_dropped_within_the_window() {
    for mode in [DedupMode::Dhash, DedupMode::Both] {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| {
            c.buckets.positive.per_camera_min_interval_s = 0;
            c.dedup_mode = mode;
        });
        let mut st = store();
        assert!(matches!(
            st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
            Handled::Saved { .. }
        ));
        assert_eq!(
            st.handle(frame(&s, positive("a", "r2", t(5)), 1)),
            Handled::Dropped(Dropped::Dup),
            "{mode:?}"
        );
        // Another scene of the same camera is kept; the same picture on another camera too.
        assert!(matches!(
            st.handle(frame(&s, positive("a", "r3", t(6)), 7)),
            Handled::Saved { .. }
        ));
        assert!(matches!(
            st.handle(frame(&s, positive("b", "r4", t(6)), 1)),
            Handled::Saved { .. }
        ));
        // Past the window the same picture is saved again.
        let later = t(DEDUP_WINDOW.as_secs() + 10);
        assert!(matches!(
            st.handle(frame(&s, positive("a", "r5", later), 1)),
            Handled::Saved { .. }
        ));
        assert_eq!(st.summary.frames, 4, "{mode:?}");
        // `dhash` mode keeps no thumbnails.
        assert_eq!(st.thumb_bytes() == 0, mode == DedupMode::Dhash);
    }
}

/// A 640 x 360 grey picture: a left-to-right ramp of `slope` grey levels, an optional `size` x `size` blob of
/// `delta` at `(x, y)` and `step` grey levels added to every other 71 px column band.
fn ramp_jpeg(slope: u32, blob: Option<(u32, u32, u32, i32)>, step: i32) -> bytes::Bytes {
    let (w, h) = (640u32, 360u32);
    let rgb = (0..w * h)
        .flat_map(|i| {
            let (x, y) = (i % w, i / w);
            let mut v = 40 + (x * slope / w) as i32 + if (x / 71) % 2 == 1 { step } else { 0 };
            if let Some((bx, by, size, delta)) = blob
                && (bx..bx + size).contains(&x)
                && (by..by + size).contains(&y)
            {
                v += delta;
            }
            let v = v.clamp(0, 255) as u8;
            [v, v, v]
        })
        .collect();
    let img = RgbImage {
        width: w,
        height: h,
        rgb,
    };
    crate::image::encode_jpeg(&img, 92).unwrap().into()
}

fn with_image(s: &Arc<CollectSettings>, d: Draft, image: bytes::Bytes) -> Frame {
    Frame {
        settings: s.clone(),
        image,
        record: d,
    }
}

/// The sidecar of a saved frame.
fn sidecar(dir: &Path, out: &Handled) -> Record {
    let Handled::Saved { rel, .. } = out else {
        panic!("{out:?}")
    };
    let path = dir.join(rel.replace(".jpg", ".json"));
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn scene_frame(camera: &str, rid: &str, at: SystemTime, scene: &str) -> Draft {
    let mut d = positive(camera, rid, at);
    d.record.scene = scene.into();
    d
}

#[test]
fn a_small_object_dhash_cannot_see_keeps_the_frame_in_both_mode_only() {
    let plain = ramp_jpeg(150, None, 0);
    let blob = ramp_jpeg(150, Some((300, 150, 24, 70)), 0);
    let (ha, _, _) = dhash::of_encoded(&plain).unwrap();
    let (hb, _, _) = dhash::of_encoded(&blob).unwrap();
    assert!(dhash::hamming(ha, hb) <= 6, "{}", dhash::hamming(ha, hb));
    for mode in [DedupMode::Both, DedupMode::Dhash] {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| {
            c.buckets.positive.per_camera_min_interval_s = 0;
            c.dedup_mode = mode;
        });
        let mut st = store();
        let first = st.handle(with_image(&s, positive("a", "r1", t(0)), plain.clone()));
        let info = sidecar(&tmp.0, &first).dedup.unwrap();
        assert_eq!(info.decided_by, DedupInfo::NO_REFERENCE);
        assert_eq!(info.mode, mode.as_str());
        let out = st.handle(with_image(&s, positive("a", "r2", t(5)), blob.clone()));
        if mode == DedupMode::Dhash {
            assert_eq!(out, Handled::Dropped(Dropped::Dup));
            continue;
        }
        let info = sidecar(&tmp.0, &out).dedup.unwrap();
        assert_eq!(info.decided_by, DedupInfo::BLOCKDIFF, "{info:?}");
        assert!(info.nearest_hamming.unwrap() <= 6);
        assert!(info.block_largest_blob.unwrap() >= 3, "{info:?}");
        assert!(info.block_max_z.unwrap() > 5.0, "{info:?}");
        // Both agree on the same picture again: dropped.
        assert_eq!(
            st.handle(with_image(&s, positive("a", "r3", t(6)), blob.clone())),
            Handled::Dropped(Dropped::Dup)
        );
    }
}

#[test]
fn a_dhash_change_the_block_test_calls_noise_is_kept() {
    // Faint column bands flip dHash bits; 4 grey levels are under the block test's d_min.
    let plain = ramp_jpeg(0, None, 0);
    let banded = ramp_jpeg(0, None, 4);
    let (ha, _, _) = dhash::of_encoded(&plain).unwrap();
    let (hb, _, _) = dhash::of_encoded(&banded).unwrap();
    assert!(dhash::hamming(ha, hb) > 0);
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.dedup_hamming = 0;
    });
    let mut st = store();
    st.handle(with_image(&s, positive("a", "r1", t(0)), plain));
    let out = st.handle(with_image(&s, positive("a", "r2", t(5)), banded.clone()));
    let info = sidecar(&tmp.0, &out).dedup.unwrap();
    assert_eq!(info.decided_by, DedupInfo::DHASH, "{info:?}");
    // The block test alone would call it a duplicate.
    let refs = &st.recent["a"];
    let t0 = refs[0].thumb.as_ref().unwrap();
    let t1 = refs[1].thumb.as_ref().unwrap();
    let v = blockdiff::verdict_with(t1, t0, Scene::Day, None, &blockdiff::Params::COLLECTOR);
    assert!(!v.different, "{v:?}");
}

#[test]
fn a_reference_of_another_scene_never_matches_in_both_mode() {
    for mode in [DedupMode::Both, DedupMode::Dhash] {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| {
            c.buckets.positive.per_camera_min_interval_s = 0;
            c.dedup_mode = mode;
        });
        let mut st = store();
        let img = ramp_jpeg(150, None, 0);
        st.handle(with_image(
            &s,
            scene_frame("a", "r1", t(0), "day"),
            img.clone(),
        ));
        let out = st.handle(with_image(
            &s,
            scene_frame("a", "r2", t(5), "ir"),
            img.clone(),
        ));
        if mode == DedupMode::Dhash {
            // The old rule compares across scenes.
            assert_eq!(out, Handled::Dropped(Dropped::Dup));
        } else {
            let info = sidecar(&tmp.0, &out).dedup.unwrap();
            assert_eq!(info.decided_by, DedupInfo::UNCHECKED, "{info:?}");
            // Its own scene's reference now matches.
            assert_eq!(
                st.handle(with_image(&s, scene_frame("a", "r3", t(6), "ir"), img)),
                Handled::Dropped(Dropped::Dup)
            );
        }
    }
}

#[test]
fn the_thumbnail_cap_evicts_the_oldest_and_only_ever_keeps_more() {
    assert_eq!(DEDUP_THUMB_BYTES / blockdiff::THUMB_CELLS, 910);
    // One reference: its struct plus one thumbnail on the heap.
    assert!(
        std::mem::size_of::<Reference>() <= 96,
        "{}",
        std::mem::size_of::<Reference>()
    );
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.positive.per_camera_min_interval_s = 0);
    let mut st = store();
    st.thumb_cap = 2 * blockdiff::THUMB_CELLS;
    let img = ramp_jpeg(150, None, 0);
    for (i, cam) in ["a", "b", "c"].into_iter().enumerate() {
        let out = st.handle(with_image(&s, positive(cam, cam, t(i as u64)), img.clone()));
        assert!(matches!(out, Handled::Saved { .. }));
        assert!(st.thumb_bytes() <= st.thumb_cap);
    }
    let thumb = |cam: &str| st.recent[cam][0].thumb.as_ref().map(Thumb::heap_bytes);
    assert_eq!(thumb("a"), None, "the oldest lost its thumbnail");
    assert_eq!(thumb("b"), Some(blockdiff::THUMB_CELLS));
    assert_eq!(thumb("c"), Some(blockdiff::THUMB_CELLS));
    // Camera a's reference keeps its hash but cannot confirm a drop any more: kept.
    let out = st.handle(with_image(&s, positive("a", "a2", t(10)), img.clone()));
    let info = sidecar(&tmp.0, &out).dedup.unwrap();
    assert_eq!(info.decided_by, DedupInfo::UNCHECKED);
    // Camera c's still can.
    assert_eq!(
        st.handle(with_image(&s, positive("c", "c2", t(11)), img)),
        Handled::Dropped(Dropped::Dup)
    );
    // Forgetting a camera frees its thumbnails.
    let before = st.thumb_bytes();
    st.forget(&["c".to_string()]);
    assert!(st.thumb_bytes() < before);
}

/// A minute of rain-like look-alikes at 1 fps (dHash alike, each with a new blob the block test
/// sees) on a bucket that skips the dedup: at most the cap is saved, in both modes; a
/// `positive` look-alike the block test calls different is still kept.
#[test]
fn a_storm_of_block_different_look_alikes_is_capped_like_dhash_mode() {
    for mode in [DedupMode::Both, DedupMode::Dhash] {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| {
            c.buckets.positive.per_camera_min_interval_s = 0;
            c.dedup_mode = mode;
        });
        let mut st = store();
        let mut saved = 0;
        for k in 0..60u32 {
            let img = ramp_jpeg(
                150,
                Some((20 + (k % 12) * 50, 30 + (k / 12) * 60, 24, 70)),
                0,
            );
            let rid = format!("n{k}");
            if matches!(
                st.handle(with_image(&s, near("a", &rid, t(u64::from(k))), img)),
                Handled::Saved { .. }
            ) {
                saved += 1;
            }
        }
        assert!(
            saved <= 1 + DEDUP_SKIPS_PER_CAMERA,
            "{mode:?}: {saved} saved in a minute"
        );
        assert!(saved > DEDUP_SKIPS_PER_CAMERA / 2, "{mode:?}: {saved}");
        let img = ramp_jpeg(150, Some((600, 300, 24, 70)), 0);
        let out = st.handle(with_image(&s, positive("a", "p", t(59)), img));
        assert_eq!(
            matches!(out, Handled::Saved { .. }),
            mode == DedupMode::Both,
            "{mode:?}: {out:?}"
        );
    }
}

/// One reference must pass both tests: dHash matching reference A and the block test matching
/// reference B is no duplicate.
#[test]
fn both_tests_must_pass_on_the_same_reference() {
    let plain = Thumb::of_encoded(&ramp_jpeg(150, None, 0)).unwrap().0;
    let blob = Thumb::of_encoded(&ramp_jpeg(150, Some((300, 150, 24, 70)), 0))
        .unwrap()
        .0;
    let hash = 0x0123_4567_89ab_cdef_u64;
    let refs: VecDeque<Reference> = [
        // A: the same dHash, but the block test sees the blob.
        (hash, blob),
        // B: the block test finds nothing, but dHash is far.
        (!hash, plain.clone()),
    ]
    .into_iter()
    .enumerate()
    .map(|(k, (h, th))| Reference {
        at: t(k as u64),
        hash: h,
        scene: Scene::Day,
        thumb: Some(th),
    })
    .collect();
    let c = dedup_check(&refs, hash, Some(&plain), Scene::Day, 6, DedupMode::Both);
    assert!(!c.duplicate && c.look_alike, "{c:?}");
    assert_eq!(c.info.decided_by, DedupInfo::BLOCKDIFF);
    assert_eq!(c.info.nearest_hamming, Some(0));
    // `nearest_hamming` is the minimum over every reference, also when one confirms.
    let mut refs = refs;
    refs.push_back(Reference {
        at: t(5),
        hash: hash ^ 0b111,
        scene: Scene::Day,
        thumb: Some(plain.clone()),
    });
    let c = dedup_check(&refs, hash, Some(&plain), Scene::Day, 6, DedupMode::Both);
    assert!(c.duplicate);
    assert_eq!(c.info.nearest_hamming, Some(0));
    assert!(
        c.info.block_largest_blob.is_some(),
        "the confirming verdict is recorded"
    );
}

#[test]
fn the_night_interval_applies_before_the_dedup() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let mut st = store();
    let empty_ir = |rid: &str, at: u64| {
        let mut d = base("n", rid, t(at));
        d.record.scene = "ir".into();
        d
    };
    let img = ramp_jpeg(150, None, 0);
    assert!(matches!(
        st.handle(with_image(&s, empty_ir("r1", 0), img.clone())),
        Handled::Saved { .. }
    ));
    // Inside the 120 s night interval: the rate limit, before any dedup.
    assert_eq!(
        st.handle(with_image(&s, empty_ir("r2", 60), img.clone())),
        Handled::Dropped(Dropped::Rate)
    );
    // Past it: now the dedup decides (the same picture).
    assert_eq!(
        st.handle(with_image(&s, empty_ir("r3", 130), img)),
        Handled::Dropped(Dropped::Dup)
    );
}

/// The dedup's cost per frame on a 2688 x 1520 frame against 32 references that all pass dHash
/// and all differ by the block test (the worst case: every one is compared). A measurement:
/// prints, needs `BOP_DEDUP_BENCH=1` (debug numbers are slow; use `--release` for real
/// ones).
#[test]
#[ignore = "a measurement: set BOP_DEDUP_BENCH"]
fn measure_dedup_cost_per_frame() {
    assert!(
        std::env::var_os("BOP_DEDUP_BENCH").is_some(),
        "set BOP_DEDUP_BENCH=1 to run it"
    );
    let (w, h) = (2688usize, 1520usize);
    let luma = |blob_x: usize| -> Vec<u8> {
        (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let v = 40 + x * 150 / w + ((x / 8 + y / 8) % 3);
                let blob = (blob_x..blob_x + 60).contains(&x) && (700..760).contains(&y);
                (v + if blob { 60 } else { 0 }) as u8
            })
            .collect()
    };
    let img = |blob_x: usize| {
        let l = luma(blob_x);
        let rgb = l.iter().flat_map(|&v| [v, v, v]).collect();
        let img = RgbImage {
            width: w as u32,
            height: h as u32,
            rgb,
        };
        crate::image::encode_jpeg(&img, 90).unwrap()
    };
    let mut refs = VecDeque::new();
    for k in 0..DEDUP_KEEP {
        let l = luma(100 + k * 70);
        refs.push_back(Reference {
            at: t(k as u64),
            hash: dhash::of_luma(&l, w, h),
            scene: Scene::Ir,
            thumb: Thumb::of_luma(&l, w, h),
        });
    }
    let new = img(2500);
    let runs = 10;
    let (mut prep, mut check) = (Vec::new(), Vec::new());
    for _ in 0..runs {
        let t0 = Instant::now();
        let (l, lw, lh) = dhash::luma_of_encoded(&new).unwrap();
        let hash = dhash::of_luma(&l, lw, lh);
        let thumb = Thumb::of_luma(&l, lw, lh);
        let t1 = Instant::now();
        let c = dedup_check(&refs, hash, thumb.as_ref(), Scene::Ir, 6, DedupMode::Both);
        let t2 = Instant::now();
        assert!(!c.duplicate);
        assert_eq!(c.info.decided_by, DedupInfo::BLOCKDIFF);
        prep.push((t1 - t0).as_secs_f64() * 1e3);
        check.push((t2 - t1).as_secs_f64() * 1e3);
    }
    prep.sort_by(f64::total_cmp);
    check.sort_by(f64::total_cmp);
    eprintln!(
        "dedup cost, median of {runs}: decode + dHash + thumbnail {:.1} ms, check against {} \
             look-alike references {:.1} ms ({:.2} ms each)",
        prep[runs / 2],
        DEDUP_KEEP,
        check[runs / 2],
        check[runs / 2] / DEDUP_KEEP as f64
    );
    eprintln!(
        "a reference: {} bytes + a {}-byte thumbnail",
        std::mem::size_of::<Reference>(),
        blockdiff::THUMB_CELLS
    );
}

#[test]
fn low_disk_disables_until_resumed_or_reconfigured() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.positive.per_camera_min_interval_s = 0);
    let free = Arc::new(AtomicU64::new(LOW));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = probed_store(&free, &shared);
    assert_eq!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(
        shared
            .lock()
            .unwrap()
            .disabled
            .as_deref()
            .unwrap()
            .contains("low disk space")
    );
    assert!(METRICS.dropped(Dropped::Disk) >= 1);
    // Stays off while nothing changes, without probing again.
    free.store(PLENTY, Ordering::Relaxed);
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2", t(1)), 2)),
        Handled::Dropped(Dropped::Disk)
    );
    st.resume();
    assert!(shared.lock().unwrap().disabled.is_none());
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r3", t(2)), 3)),
        Handled::Saved { .. }
    ));
    // A full disk while writing disables it too; a settings change re-arms.
    st.fail_writes = Some(std::io::ErrorKind::StorageFull);
    assert_eq!(
        st.handle(frame(&s, positive("a", "r4", t(3)), 4)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(
        shared
            .lock()
            .unwrap()
            .disabled
            .as_deref()
            .unwrap()
            .contains("full")
    );
    st.fail_writes = None;
    let changed = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.max_gb = 4.0;
    });
    assert!(matches!(
        st.handle(frame(&changed, positive("a", "r5", t(4)), 5)),
        Handled::Saved { .. }
    ));
    // Another write error is an error, not a disk stop.
    st.fail_writes = Some(std::io::ErrorKind::PermissionDenied);
    assert_eq!(
        st.handle(frame(&changed, positive("a", "r6", t(5)), 6)),
        Handled::Dropped(Dropped::Error)
    );
    assert!(shared.lock().unwrap().disabled.is_none());
}

/// QA-054: an index append that fails (a full disk) leaves neither the image nor the sidecar,
/// and the full disk stops collecting as a failed image write does.
#[test]
fn a_failed_index_append_leaves_no_image_or_sidecar() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.positive.per_camera_min_interval_s = 0);
    let free = Arc::new(AtomicU64::new(PLENTY));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = probed_store(&free, &shared);
    st.fail_index = Some(std::io::ErrorKind::StorageFull);
    assert_eq!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Dropped(Dropped::Disk)
    );
    let mut left = Vec::new();
    let mut todo = vec![tmp.0.to_path_buf()];
    while let Some(d) = todo.pop() {
        for e in std::fs::read_dir(&d).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                todo.push(p);
            } else if p.extension().is_some_and(|x| x == "jpg" || x == "json") {
                left.push(p);
            }
        }
    }
    assert!(left.is_empty(), "{left:?}");
    assert!(shared.lock().unwrap().disabled.is_some());
}

#[test]
fn a_disk_stop_rearms_on_its_own_once_space_is_back() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.positive.per_camera_min_interval_s = 0);
    let free = Arc::new(AtomicU64::new(LOW));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = probed_store(&free, &shared);
    st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    let reason = shared.lock().unwrap().disabled.clone().unwrap();
    assert!(reason.contains("low disk space"), "{reason}");
    let err = shared.lock().unwrap().last_error.clone().unwrap();
    assert!(err.message.contains(&reason), "{}", err.message);
    // Within the check interval nothing is probed, even with space back.
    free.store(PLENTY, Ordering::Relaxed);
    st.poll_rearm();
    assert!(shared.lock().unwrap().disabled.is_some());
    // Above the stop point but inside the margin: still stopped.
    free.store(BETWEEN, Ordering::Relaxed);
    st.free_checked = None;
    st.poll_rearm();
    assert!(shared.lock().unwrap().disabled.is_some());
    // Past the margin, with no frame arriving: back on, and the next frame is saved.
    free.store(PLENTY, Ordering::Relaxed);
    st.free_checked = None;
    st.poll_rearm();
    assert!(shared.lock().unwrap().disabled.is_none());
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r2", t(1)), 2)),
        Handled::Saved { .. }
    ));
    // A frame triggers the check too.
    free.store(LOW, Ordering::Relaxed);
    st.free_checked = None;
    assert_eq!(
        st.handle(frame(&s, positive("a", "r3", t(2)), 3)),
        Handled::Dropped(Dropped::Disk)
    );
    free.store(PLENTY, Ordering::Relaxed);
    st.free_checked = None;
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r4", t(3)), 4)),
        Handled::Saved { .. }
    ));
}

#[test]
fn free_space_inside_the_margin_does_not_stop_a_running_collector() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let free = Arc::new(AtomicU64::new(BETWEEN));
    let mut st = probed_store(&free, &Arc::new(Mutex::new(Status::default())));
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Saved { .. }
    ));
}

#[test]
fn an_unknown_free_space_never_rearms() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.fail_writes = Some(std::io::ErrorKind::StorageFull);
    st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    assert!(shared.lock().unwrap().disabled.is_some());
    st.free_checked = None;
    st.poll_rearm();
    assert!(shared.lock().unwrap().disabled.is_some());
}

/// A frame near the threshold (a box scoring 0.45 under the default 0.5, margin 0.1).
fn near(camera: &str, rid: &str, at: SystemTime) -> Draft {
    let mut d = base(camera, rid, at);
    d.record.threshold = 0.5;
    d.record.below_threshold = vec![Det {
        label: "person".into(),
        score: 0.45,
        bbox: [1.0, 1.0, 10.0, 20.0],
    }];
    d.record.raw = d.record.below_threshold.clone();
    d
}

#[test]
fn frames_a_reviewer_wants_skip_the_dedup_and_positive_and_empty_keep_it() {
    let tmp = Tmp::new();
    // Near-threshold only, so the row of look-alikes below tests that bucket alone.
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.buckets.empty.per_camera_min_interval_s = 0;
    });
    let mut st = store();
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Saved { .. }
    ));
    // The same picture: dropped as a plain positive, or as empty ...
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2", t(1)), 1)),
        Handled::Dropped(Dropped::Dup)
    );
    assert_eq!(
        st.handle(frame(&s, base("a", "r3", t(2)), 1)),
        Handled::Dropped(Dropped::Dup)
    );
    // ... saved near the threshold, and with a removed box, a verifier verdict or a
    // disagreement.
    let out = st.handle(frame(&s, near("a", "r4", t(3)), 1));
    let Handled::Saved { buckets, .. } = out else {
        panic!("{out:?}")
    };
    assert_eq!(buckets, vec![Bucket::NearThreshold]);
    let mut d = positive("a", "r5", t(4));
    d.record.suppressed = vec![crate::collect::record::Suppressed {
        label: "person".into(),
        score: 0.9,
        bbox: [1.0, 1.0, 10.0, 20.0],
        reason: "aspect".into(),
    }];
    let out = st.handle(frame(&s, d, 1));
    let Handled::Saved { buckets, .. } = out else {
        panic!("{out:?}")
    };
    // It is also a positive frame: it keeps every bucket it was kept for.
    assert_eq!(buckets, vec![Bucket::Positive, Bucket::Suppressed]);
    for (rid, outcome, want) in [
        ("r6", "rejected", Bucket::VerifyRejected),
        ("r7", "kept", Bucket::VerifyKept),
    ] {
        let mut d = base("a", rid, t(5));
        d.record.raw = vec![Det {
            label: "person".into(),
            score: 0.9,
            bbox: [1.0, 1.0, 10.0, 20.0],
        }];
        d.record.verify = Some(crate::collect::record::VerifyInfo {
            candidates: vec![crate::collect::record::VerifyCandidate {
                label: "person".into(),
                score: 0.9,
                bbox: [1.0, 1.0, 10.0, 20.0],
                outcome: outcome.into(),
            }],
            ..Default::default()
        });
        let out = st.handle(frame(&s, d, 1));
        let Handled::Saved { buckets, .. } = out else {
            panic!("{out:?}")
        };
        assert!(buckets.contains(&want), "{buckets:?}");
    }
}

/// M2: the per-camera maps forget a camera silent for a day, and hold at most
/// [`MAX_CAMERAS`] however many names clients make up.
#[test]
fn idle_cameras_are_forgotten_and_the_count_is_capped() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 30
    });
    let mut st = store();
    let day = CAMERA_IDLE.as_secs();
    for (cam, seed) in [("a", 1), ("b", 2)] {
        assert!(matches!(
            st.handle(frame(&s, positive(cam, cam, t(0)), seed)),
            Handled::Saved { .. }
        ));
    }
    // `b` sends again before the day is out; `a` does not.
    assert!(matches!(
        st.handle(frame(&s, positive("b", "b2", t(day - 3600)), 3)),
        Handled::Saved { .. }
    ));
    assert_eq!(st.cameras(), 2);
    assert!(matches!(
        st.handle(frame(&s, positive("c", "c1", t(day + 60)), 4)),
        Handled::Saved { .. }
    ));
    assert_eq!(st.cameras(), 2, "a is forgotten, b and c stay");
    assert!(!st.seen.contains_key("a") && !st.recent.contains_key("a"));
    assert!(!st.last.keys().any(|(c, _)| c == "a"));
    assert!(st.last.contains_key(&("b".to_string(), Bucket::Positive)));
    // A flood of made-up names (rate 0: none is written, each still counts as seen).
    let none = settings(&tmp.0, |c| c.buckets.positive.rate = 0.0);
    for i in 0..MAX_CAMERAS + 10 {
        let at = t(day + 100 + i as u64);
        assert_eq!(
            st.handle(frame(&none, positive(&format!("x{i}"), "r", at), 5)),
            Handled::Dropped(Dropped::Rate)
        );
    }
    assert_eq!(st.cameras(), MAX_CAMERAS);
    assert!(
        st.last.is_empty() && st.recent.is_empty(),
        "b and c went first"
    );
    assert!(st.seen.contains_key(&format!("x{}", MAX_CAMERAS + 9)));
    assert!(!st.seen.contains_key("x0"));
}

/// Forgetting never lets a frame in before its bucket's interval is over.
#[test]
fn a_camera_inside_a_longer_interval_is_kept() {
    let tmp = Tmp::new();
    let two_days = 2 * CAMERA_IDLE.as_secs();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = u32::try_from(two_days).unwrap()
    });
    let mut st = store();
    assert!(matches!(
        st.handle(frame(&s, positive("a", "a1", t(0)), 1)),
        Handled::Saved { .. }
    ));
    let later = two_days * 3 / 4;
    assert!(matches!(
        st.handle(frame(&s, positive("b", "b1", t(later)), 2)),
        Handled::Saved { .. }
    ));
    assert_eq!(st.cameras(), 2, "past a day, inside the interval: kept");
    assert_eq!(
        st.handle(frame(&s, positive("a", "a2", t(later + 10)), 3)),
        Handled::Dropped(Dropped::Rate)
    );
    assert!(matches!(
        st.handle(frame(&s, positive("a", "a3", t(two_days + 1)), 4)),
        Handled::Saved { .. }
    ));
}

#[test]
fn a_storm_of_look_alikes_is_capped_per_camera_even_at_interval_zero() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    assert_eq!(s.buckets.near_threshold.per_camera_min_interval_s, 0);
    let mut st = store();
    // The look-alike of the storm, saved as an ordinary positive first.
    assert!(matches!(
        st.handle(frame(&s, positive("a", "first", t(0)), 1)),
        Handled::Saved { .. }
    ));
    let storm = |st: &mut Store, camera: &str, from: u64| {
        (0..100u64)
            .filter(|i| {
                let rid = format!("r{from}x{i}");
                // Five frames a second.
                let at = t(from) + Duration::from_millis(200 * i + 1);
                matches!(
                    st.handle(frame(&s, near(camera, &rid, at), 1)),
                    Handled::Saved { .. }
                )
            })
            .count()
    };
    assert_eq!(storm(&mut st, "a", 1), DEDUP_SKIPS_PER_CAMERA);
    // Another camera has its own allowance (its first frame is no duplicate of anything).
    assert_eq!(storm(&mut st, "b", 1), DEDUP_SKIPS_PER_CAMERA + 1);
    // A frame that looks different is no skip and is still saved.
    assert!(matches!(
        st.handle(frame(&s, near("a", "other", t(30)), 7)),
        Handled::Saved { .. }
    ));
    // A new window, a new allowance.
    assert_eq!(storm(&mut st, "a", 90), DEDUP_SKIPS_PER_CAMERA);
}

#[test]
fn write_failures_reach_the_status_with_their_time() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.fail_writes = Some(std::io::ErrorKind::PermissionDenied);
    assert_eq!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Dropped(Dropped::Error)
    );
    let e = shared.lock().unwrap().last_error.clone().unwrap();
    assert!(
        e.message.contains("could not save a frame under"),
        "{}",
        e.message
    );
    assert!(e.at.ends_with('Z'), "{}", e.at);
    assert_eq!(shared.lock().unwrap().last_saved_at, None);
    // A later success leaves the error on show and adds the frame's time.
    st.fail_writes = None;
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r2", t(1)), 2)),
        Handled::Saved { .. }
    ));
    let now = shared.lock().unwrap().clone();
    assert!(now.last_error.is_some());
    assert_eq!(now.last_saved_at, Some(crate::collect::utc_rfc3339(t(1))));
}

/// Phase 9 left open: a frame the writer cannot decode is reported as one that does not
/// decode, not as a failed write under the folder (named behaviour change, phase 10).
#[test]
fn a_frame_the_writer_cannot_decode_is_told_as_undecodable() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.fail_decode = true;
    assert_eq!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Dropped(Dropped::Error)
    );
    let e = shared.lock().unwrap().last_error.clone().unwrap();
    assert_eq!(
        e.message,
        "could not read a frame Blue Iris sent, so it was not saved: test: not an image; the \
             image may be damaged or in a format the service cannot decode"
    );
    assert!(shared.lock().unwrap().disabled.is_none(), "no disk stop");
    assert_eq!(shared.lock().unwrap().last_saved_at, None);
}

#[test]
fn a_frame_no_bucket_wants_is_counted_and_an_undecodable_one_is_an_error() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| c.buckets.positive.enabled = false);
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    let before = METRICS.no_bucket();
    assert_eq!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::NoBucket
    );
    assert!(METRICS.no_bucket() > before);
    let on = settings(&tmp.0, |_| {});
    assert_eq!(
        st.handle(Frame {
            settings: on,
            image: bytes::Bytes::from_static(b"not an image"),
            record: positive("a", "r2", t(1)),
        }),
        Handled::Dropped(Dropped::Error)
    );
    let e = shared.lock().unwrap().last_error.clone().unwrap();
    assert!(
        e.message.contains("could not read a frame"),
        "{}",
        e.message
    );
}

#[test]
fn the_size_check_ignores_protected_frames_and_prunes_only_when_over() {
    use crate::collect::labels::{self, LabelFile, Status as Reviewed};
    let tmp = Tmp::new();
    let mut st = store();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.max_gb = 1.0;
    });
    let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    let Handled::Saved { rel, .. } = out else {
        panic!("{out:?}")
    };
    let bytes = st.summary.bytes;
    assert_eq!(st.usage.prunable_bytes, bytes);
    let jpg = layout::resolve(&tmp.0, &rel, "jpg").unwrap();
    labels::write(
        &labels::path_of_frame(&jpg),
        &LabelFile {
            status: Reviewed::Reviewed,
            ..LabelFile::default()
        },
    )
    .unwrap();
    // A review moves the frame out of the figure at the next prune.
    st.prune(&s);
    assert_eq!(st.usage.prunable_bytes, 0);
    assert_eq!(st.usage.protected_bytes, bytes);
    assert_eq!(st.usage.protected_frames, 1);
    // A cap below the protected data: with nothing prunable, no prune is due after a write,
    // although the whole folder is over the cap.
    let tiny = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.buckets.positive.rate = 1.0;
        c.max_gb = 1.0;
    });
    st.last_prune = None;
    st.handle(frame(&tiny, positive("b", "r2", t(1)), 2));
    assert!(st.last_prune.is_none(), "no prune below the cap");
    assert!(st.summary.bytes > st.usage.prunable_bytes);
    // A store that starts on the folder knows the split at once.
    let mut fresh = store();
    fresh.use_dir(&tmp.0);
    assert_eq!(fresh.usage.protected_bytes, bytes);
    assert_eq!(fresh.usage.prunable_bytes + bytes, fresh.summary.bytes);
}

#[test]
fn size_cap_prunes_the_oldest_frames_and_the_index() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.max_gb = 1e-9; // ~1 byte: everything but the newest goes.
    });
    let mut st = store();
    // No overshoot margin: each write past the cap starts a pass.
    st.slack_floor = 0;
    for i in 0..3u32 {
        let out = st.handle(frame(
            &s,
            positive(&format!("c{i}"), &format!("r{i}"), t(u64::from(i))),
            i,
        ));
        assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
        st.last_prune = None;
    }
    let scanned = Summary::scan(&tmp.0);
    assert_eq!(scanned, st.summary);
    assert!(scanned.frames <= 1, "{}", scanned.frames);
    for day in layout::day_dirs(&tmp.0) {
        for l in layout::read_index(&day.join(layout::INDEX_FILE)) {
            assert!(day.join(format!("{}.jpg", l.id)).is_file());
        }
    }
}

#[test]
fn non_jpeg_uploads_are_reencoded() {
    let tmp = Tmp::new();
    let s = settings(&tmp.0, |_| {});
    let img = RgbImage {
        width: 32,
        height: 24,
        rgb: vec![90; 32 * 24 * 3],
    };
    let mut png = Vec::new();
    image::write_buffer_with_format(
        &mut std::io::Cursor::new(&mut png),
        &img.rgb,
        32,
        24,
        image::ExtendedColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .unwrap();
    let mut st = store();
    let out = st.handle(Frame {
        settings: s,
        image: png.into(),
        record: positive("p", "r1", t(0)),
    });
    let Handled::Saved { rel, .. } = out else {
        panic!("{out:?}")
    };
    let jpg = layout::resolve(&tmp.0, &rel, "jpg").unwrap();
    assert!(std::fs::read(&jpg).unwrap().starts_with(&[0xFF, 0xD8]));
    let side: Record =
        serde_json::from_slice(&std::fs::read(jpg.with_extension("json")).unwrap()).unwrap();
    assert!(!side.image.original);
}

/// RA-105 / RA-111: the retention tick walks only when a cap may have work.
#[test]
fn a_pass_is_due_only_when_a_cap_may_have_work() {
    let tmp = Tmp::new();
    let now = SystemTime::now();
    let day = Duration::from_secs(24 * 60 * 60);
    let off = settings(&tmp.0, |c| {
        c.enabled = false;
        c.max_gb = 0.0;
        c.max_age_days = 0;
    });
    let fresh = PassState {
        knows_dir: false,
        prunable_bytes: u64::MAX,
        slack: 0,
        oldest_prunable: Some(SystemTime::UNIX_EPOCH),
        incomplete: false,
        since_pass: None,
    };
    assert!(never_prunes(&off));
    assert_eq!(pass_due(&off, &fresh, now), None, "nothing can go: never");
    let on = settings(&tmp.0, |c| {
        c.max_gb = 1.0;
        c.max_age_days = 30;
    });
    assert_eq!(pass_due(&on, &fresh, now), Some(PassReason::FirstLook));
    let cap = on.max_bytes;
    let slack = prune_slack(cap);
    assert_eq!(slack, PRUNE_SLACK_FLOOR, "1% of 1 GiB is under the floor");
    assert_eq!(prune_slack(100 * cap), cap, "1% of 100 GiB");
    let known = PassState {
        knows_dir: true,
        prunable_bytes: cap,
        slack,
        oldest_prunable: Some(now - 29 * day),
        incomplete: false,
        since_pass: Some(Duration::from_secs(600)),
    };
    assert_eq!(pass_due(&on, &known, now), None, "at the cap, nothing old");
    let within = PassState {
        prunable_bytes: cap + slack,
        ..known
    };
    assert_eq!(pass_due(&on, &within, now), None, "inside the margin");
    let over = PassState {
        prunable_bytes: cap + slack + 1,
        ..known
    };
    assert_eq!(pass_due(&on, &over, now), Some(PassReason::OverCap));
    let old = PassState {
        oldest_prunable: Some(now - 31 * day),
        ..known
    };
    assert_eq!(pass_due(&on, &old, now), Some(PassReason::PastAge));
    let none_left = PassState {
        oldest_prunable: None,
        ..known
    };
    assert_eq!(pass_due(&on, &none_left, now), None);
    let stale = PassState {
        since_pass: Some(FULL_PASS_INTERVAL),
        ..known
    };
    assert_eq!(pass_due(&on, &stale, now), Some(PassReason::Daily));
    // Collection off with caps set: the caps still apply to the folder.
    let off_capped = settings(&tmp.0, |c| {
        c.enabled = false;
        c.max_gb = 1.0;
    });
    assert_eq!(pass_due(&off_capped, &over, now), Some(PassReason::OverCap));
    assert_eq!(pass_due(&off_capped, &known, now), None);
}

/// RA-105 / RA-111 through the store: no walk with nothing to delete, none inside the margin
/// (after a write or at the tick), one past it and one a day after the last.
#[test]
fn the_retention_tick_walks_only_when_due() {
    let tmp = Tmp::new();
    let mut st = store();
    let off = settings(&tmp.0, |c| {
        c.enabled = false;
        c.max_gb = 0.0;
        c.max_age_days = 0;
    });
    for _ in 0..3 {
        assert!(!st.prune_if_due(&off));
    }
    assert_eq!(
        st.passes, 0,
        "collection off and both caps 0: no walk at all"
    );

    let s = settings(&tmp.0, |c| {
        c.buckets.positive.per_camera_min_interval_s = 0;
        c.max_gb = 1e-9; // ~1 byte
    });
    st.slack_floor = 1 << 40;
    assert!(st.prune_if_due(&s), "the first tick learns the folder");
    assert_eq!(st.passes, 1);
    assert!(!st.prune_if_due(&s));
    let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
    assert!(st.usage.prunable_bytes > s.max_bytes);
    assert!(!st.prune_if_due(&s));
    assert_eq!(st.passes, 1, "over the cap, inside the margin: no walk");

    st.slack_floor = 0;
    assert!(st.prune_if_due(&s));
    assert_eq!(st.passes, 2, "past the margin: a walk");
    assert_eq!(st.usage.prunable_bytes, 0, "trimmed to the cap");
    assert!(!st.prune_if_due(&s));
    if let Some(long_ago) = Instant::now().checked_sub(FULL_PASS_INTERVAL) {
        st.last_prune = Some(long_ago);
        assert!(st.prune_if_due(&s));
        assert_eq!(st.passes, 3, "a day since the last walk");
    }
}

/// D2: images someone put into a day folder, over both limits, bring no pass on (none could
/// make the folder smaller), and a pass leaves them.
#[test]
fn hand_placed_images_over_the_limits_never_bring_a_pass_on() {
    let tmp = Tmp::new();
    let day = tmp.0.join("day/gate/2026-01-01");
    std::fs::create_dir_all(&day).unwrap();
    let mine = day.join("holiday.jpg");
    std::fs::write(&mine, vec![0u8; 5000]).unwrap();
    std::fs::File::options()
        .write(true)
        .open(&mine)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(400 * 24 * 60 * 60))
        .unwrap();
    let s = settings(&tmp.0, |c| {
        c.max_gb = 1e-9; // ~1 byte
        c.max_age_days = 30;
    });
    let mut st = store();
    st.slack_floor = 0;
    assert!(st.prune_if_due(&s), "the first tick learns the folder");
    for _ in 0..3 {
        assert!(!st.prune_if_due(&s), "{:?}", st.usage);
    }
    assert_eq!(st.passes, 1);
    assert_eq!(st.oldest_prunable, None);
    assert_eq!(
        (st.usage.prunable_bytes, st.usage.hand_placed_frames),
        (0, 1)
    );
    assert!(mine.exists());
}

/// Settings of `dir`, chosen in the config, with no interval between frames.
fn chosen(dir: &Path) -> Arc<CollectSettings> {
    settings(dir, |c| c.buckets.positive.per_camera_min_interval_s = 0)
}

/// P1: with the drive of a chosen folder gone nothing is written or made, said once; frames are
/// saved again once it is back, and its figures are read again.
#[test]
fn a_frame_is_not_saved_while_the_folders_drive_is_gone() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    let s = chosen(&drive.join("dataset"));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    assert_eq!(out, Handled::Dropped(Dropped::Disk));
    assert!(!drive.exists(), "nothing was made");
    assert!(!st.prune_if_due(&s));
    assert!(!drive.exists());
    assert!(st.is_disabled());
    let e = shared.lock().unwrap().last_error.clone().unwrap().message;
    assert!(e.contains(&s.dir.display().to_string()), "{e}");
    // Said once: a later look, still gone, does not say it again.
    st.last_error = None;
    st.folder_checked = None;
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2", t(60)), 2)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(st.last_error.is_none());

    // The drive's folder alone, made again by another writer, is not the drive.
    std::fs::create_dir(&drive).unwrap();
    st.folder_checked = None;
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2b", t(90)), 2)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(!s.dir.exists(), "nothing was made");
    st.folder_checked = Some((s.dir.clone(), Instant::now()));

    // The dataset folder is there.
    std::fs::create_dir(&s.dir).unwrap();
    st.poll_folder();
    assert!(st.is_disabled(), "asked at most every FREE_CHECK_INTERVAL");
    st.folder_checked = None;
    st.poll_folder();
    assert!(!st.is_disabled());
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r3", t(120)), 3)),
        Handled::Saved { .. }
    ));
    assert_eq!(shared.lock().unwrap().summary.frames, 1);
    let bytes = st.usage.prunable_bytes;
    assert!(bytes > 0);

    // Pulled between the check and the write: the write says so.
    std::fs::rename(&drive, &away).unwrap();
    assert_eq!(
        st.handle(frame(&s, positive("a", "r4", t(180)), 4)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(!drive.exists());
    // Another writer of the service makes the drive's folder again: no second dataset there.
    std::fs::create_dir(&drive).unwrap();
    for (id, at) in [("r4b", 190), ("r4c", 200)] {
        st.folder_checked = None;
        assert_eq!(
            st.handle(frame(&s, positive("a", id, t(at)), 4)),
            Handled::Dropped(Dropped::Disk)
        );
        assert!(!s.dir.exists(), "{id}");
    }
    std::fs::remove_dir(&drive).unwrap();
    let now = shared.lock().unwrap().clone();
    assert_eq!(
        (now.dir, now.summary.frames),
        (None, 0),
        "nothing remembered"
    );
    assert!(now.last_error.is_some());
    st.folder_checked = None;
    assert!(!st.prune_if_due(&s), "never walked, never adopted as empty");
    assert_eq!(st.dir, None);

    // Back with what it held, before any frame.
    std::fs::rename(&away, &drive).unwrap();
    st.folder_checked = None;
    st.poll_folder();
    let now = shared.lock().unwrap().clone();
    assert_eq!(now.dir.as_deref(), Some(s.dir.as_path()));
    assert_eq!(now.summary.frames, 1);
    assert_eq!(now.usage.prunable_bytes, bytes);
    assert_eq!(now.last_error, None, "its error is over");
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r5", t(240)), 5)),
        Handled::Saved { .. }
    ));
}

/// A rescan (an import's end) or a prune with collection off, just when the drive is gone,
/// leaves no zero behind that is taken for the folder's figures once it is back.
#[test]
fn a_missing_folder_is_never_adopted_as_empty() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    std::fs::create_dir(&drive).unwrap();
    let on = chosen(&drive.join("dataset"));
    let mut off = (*on).clone();
    off.enabled = false;
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    let steps: [fn(&mut Store, &CollectSettings); 3] = [
        |st, s| st.rescan(&s.dir),
        |st, s| {
            let mut off = s.clone();
            off.enabled = false;
            assert!(!st.prune_if_due(&off));
        },
        |st, s| {
            let mut off = s.clone();
            off.enabled = false;
            st.prune(&off);
        },
    ];
    for (i, step) in steps.into_iter().enumerate() {
        let id = u32::try_from(i).unwrap();
        let saved = st.handle(frame(
            &on,
            positive("a", &format!("r{i}"), t(u64::from(id) * 60)),
            id + 1,
        ));
        assert!(matches!(saved, Handled::Saved { .. }), "{i}: {saved:?}");
        let had = shared.lock().unwrap().clone();
        std::fs::rename(&drive, &away).unwrap();
        step(&mut st, &on);
        let now = shared.lock().unwrap().clone();
        assert_eq!((now.dir, now.summary.frames), (None, 0), "{i}: forgotten");
        std::fs::rename(&away, &drive).unwrap();
        st.use_dir(&on.dir);
        let now = shared.lock().unwrap().clone();
        assert_eq!(now.summary.frames, had.summary.frames, "{i}: read again");
        assert_eq!(now.usage, had.usage, "{i}");
    }
    // Collection turned off while the folder is missing: not stopped any more, just off.
    std::fs::rename(&drive, &away).unwrap();
    st.folder_checked = None;
    assert!(!st.prune_if_due(&on));
    assert!(st.is_disabled());
    assert!(!st.prune_if_due(&off));
    assert!(!st.is_disabled());
    assert_eq!(st.last_error, None);
}

/// Review round 1 of P1: the drive goes and its folder is made again between two looks (at most
/// every [`FREE_CHECK_INTERVAL`]): the write itself does not start a second dataset there, also
/// not for a folder the collector made with the frame before.
#[test]
fn a_drive_folder_made_again_between_two_looks_gets_no_second_dataset() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    std::fs::create_dir(&drive).unwrap();
    let s = chosen(&drive.join("dataset"));
    let mut st = store();
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r1", t(0)), 1)),
        Handled::Saved { .. }
    ));
    std::fs::rename(&drive, &away).unwrap();
    std::fs::create_dir(&drive).unwrap();
    assert_eq!(
        st.handle(frame(&s, positive("a", "r2", t(60)), 2)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(!s.dir.exists());
    assert!(st.is_disabled());
    // The drive back: it goes on, with the count of what is there.
    std::fs::remove_dir(&drive).unwrap();
    std::fs::rename(&away, &drive).unwrap();
    st.folder_checked = None;
    assert!(matches!(
        st.handle(frame(&s, positive("a", "r3", t(120)), 3)),
        Handled::Saved { .. }
    ));
    assert_eq!(st.summary.frames, 2);
}

/// Review round 1 of P1: a dataset folder (chosen or the default) that is a link to a drive that
/// is gone: no frame, no zero counts; right again as soon as the drive is back.
#[cfg(unix)]
#[test]
fn a_dataset_folder_that_links_to_a_gone_drive_is_missing() {
    for default in [false, true] {
        let tmp = Tmp::new();
        let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
        std::fs::create_dir(&drive).unwrap();
        let link = tmp.0.join("dataset");
        std::os::unix::fs::symlink(&drive, &link).unwrap();
        let s = if default {
            let mut c = CollectConfig {
                enabled: true,
                ..CollectConfig::default()
            };
            c.buckets.positive.per_camera_min_interval_s = 0;
            Arc::new(CollectSettings::from_config(&c, &tmp.0))
        } else {
            chosen(&link)
        };
        assert_eq!(s.dir, link);
        let mut first = store();
        assert!(matches!(
            first.handle(frame(&s, positive("a", "r1", t(0)), 1)),
            Handled::Saved { .. }
        ));
        // The service starts with the drive gone.
        std::fs::rename(&drive, &away).unwrap();
        let shared = Arc::new(Mutex::new(Status::default()));
        let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
        assert!(!st.prune_if_due(&s));
        assert_eq!(st.dir, None, "never adopted as empty (default: {default})");
        assert_eq!(
            st.handle(frame(&s, positive("a", "r2", t(60)), 2)),
            Handled::Dropped(Dropped::Disk)
        );
        let e = shared.lock().unwrap().last_error.clone().unwrap().message;
        assert!(e.contains("is not available"), "{e}");
        std::fs::rename(&away, &drive).unwrap();
        st.folder_checked = None;
        st.poll_folder();
        let now = shared.lock().unwrap().clone();
        assert_eq!((now.summary.frames, now.last_error), (1, None));
    }
}

/// One missing folder replaced by another in the settings: the new one is named.
#[test]
fn a_second_missing_folder_is_said_too() {
    let tmp = Tmp::new();
    let [a, b] = ["one", "two"].map(|d| chosen(&tmp.0.join(d).join("dataset")));
    let mut st = store();
    for (s, id) in [(&a, "r1"), (&b, "r2"), (&a, "r3")] {
        assert_eq!(
            st.handle(frame(s, positive("a", id, t(0)), 1)),
            Handled::Dropped(Dropped::Disk)
        );
        let e = st.last_error.clone().unwrap().message;
        assert!(e.contains(&s.dir.display().to_string()), "{e}");
        assert_eq!(st.missing.as_ref().unwrap().settings.dir, s.dir);
    }
}

/// The default folder is made by its first frame; another folder chosen while one is missing is
/// used at once.
#[test]
fn the_default_folder_is_made_and_a_new_choice_ends_a_missing_one() {
    let tmp = Tmp::new();
    let gone = chosen(&tmp.0.join("drive/dataset"));
    let c = CollectConfig {
        enabled: true,
        ..CollectConfig::default()
    };
    let default = Arc::new(CollectSettings::from_config(&c, &tmp.0));
    assert_eq!(default.dir, tmp.0.join("dataset"));
    let mut st = store();
    assert_eq!(
        st.handle(frame(&gone, positive("a", "r1", t(0)), 1)),
        Handled::Dropped(Dropped::Disk)
    );
    assert!(matches!(
        st.handle(frame(&default, positive("a", "r2", t(1)), 2)),
        Handled::Saved { .. }
    ));
    assert!(!st.is_disabled());
    assert_eq!(st.last_error, None);
    assert_eq!(st.summary.frames, 1);
    assert!(!tmp.0.join("drive").exists());
}

/// A store with one saved frame, the caps a pass deletes it under, and the dataset's label lock held
/// by another program.
struct Held {
    shared: Arc<Mutex<Status>>,
    st: Store,
    tight: CollectSettings,
    rel: String,
    lock: std::fs::File,
    /// Last: the files above are closed when it goes.
    tmp: Tmp,
}

impl Held {
    fn new() -> Self {
        let tmp = Tmp::new();
        let s = settings(&tmp.0, |c| c.buckets.positive.per_camera_min_interval_s = 0);
        let shared = Arc::new(Mutex::new(Status::default()));
        let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
        let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
        let Handled::Saved { rel, .. } = out else {
            panic!("{out:?}")
        };
        let mut tight = (*s).clone();
        tight.max_bytes = 1;
        let lock = std::fs::File::create(tmp.0.join(".labels.lock")).unwrap();
        fs4::FileExt::try_lock(&lock).unwrap();
        Self {
            tmp,
            shared,
            st,
            tight,
            rel,
            lock,
        }
    }

    /// What the Collect tab shows, of a service that got a frame and saved none.
    fn health(&self) -> crate::collect::health::Health {
        let counts = crate::collect::health::Counts {
            requests_seen: 1,
            frames_offered: 1,
            ..Default::default()
        };
        crate::collect::health::Health::of(true, &self.shared.lock().unwrap(), counts)
    }

    fn shown(&self) -> Option<String> {
        self.health().last_error
    }

    fn assert_shown(&self) {
        let e = self.shown().unwrap();
        assert!(e.contains(".labels.lock"), "{e}");
        assert!(e.contains(&self.tmp.0.display().to_string()), "{e}");
    }
}

/// D6: a clean-up that ends at a lock another process holds is told where the Collect tab shows
/// errors, with the lock's name, until a pass gets through. It never explains why no frame was saved.
#[test]
fn a_clean_up_that_meets_a_held_lock_is_told_until_one_gets_through() {
    let mut h = Held::new();
    for _ in 0..2 {
        h.st.prune(&h.tight);
        h.assert_shown();
        assert!(h.health().last_error_when.is_some());
        let note = h.health().note.unwrap();
        assert!(!note.contains(".labels.lock"), "{note}");
    }
    assert!(h.tmp.0.join(&h.rel).is_file());
    assert_eq!(h.shared.lock().unwrap().summary.frames, 1);
    // An import that reads the folder again does not end it.
    h.st.rescan(&h.tmp.0);
    h.assert_shown();
    fs4::FileExt::unlock(&h.lock).unwrap();
    h.st.prune(&h.tight);
    assert_eq!(h.shown(), None, "it is over");
    assert!(!h.tmp.0.join(&h.rel).exists());
}

/// An error in saving frames is worth more than a clean-up that waits: neither hides nor ends the other.
#[test]
fn a_held_lock_neither_hides_nor_ends_a_real_error() {
    let mut h = Held::new();
    h.st.note_error("could not save a frame");
    h.st.prune(&h.tight);
    assert_eq!(h.shown().as_deref(), Some("could not save a frame"));
    fs4::FileExt::unlock(&h.lock).unwrap();
    h.st.prune(&h.tight);
    assert_eq!(h.shown().as_deref(), Some("could not save a frame"));
}

/// The clean-up that waits is over with its folder: when frames go to another, and when nothing is
/// left to clean up.
#[test]
fn a_held_lock_is_not_told_of_a_folder_no_longer_cleaned() {
    let mut h = Held::new();
    h.st.prune(&h.tight);
    h.assert_shown();
    let other = Tmp::new();
    let out = h.st.handle(frame(
        &settings(&other.0, |c| {
            c.buckets.positive.per_camera_min_interval_s = 0
        }),
        positive("a", "r2", t(1)),
        2,
    ));
    assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
    assert_eq!(h.shown(), None);

    let mut h = Held::new();
    h.st.prune(&h.tight);
    h.assert_shown();
    let mut off = h.tight.clone();
    off.enabled = false;
    // Collection off alone still has the cap to apply.
    h.st.prune_if_due(&off);
    h.assert_shown();
    (off.max_bytes, off.max_age_days) = (0, 0);
    assert!(!h.st.prune_if_due(&off));
    assert_eq!(h.shown(), None);
}

/// Another process writes the frame `stem` into the day folder `day` of `dir` and tells nobody (what
/// `train import` on the command line does).
fn foreign(dir: &Path, day: &str, stem: &str) {
    let rel: Vec<&str> = day.split('/').collect();
    let mut record = Record {
        scene: rel[0].into(),
        camera: rel[1].into(),
        ..crate::collect::record::empty_record()
    };
    layout::write_frame(&dir.join(day), stem, &jpeg(9), &mut record).unwrap();
}

/// N13: frames another process writes are counted at the next look, size and all, once.
#[test]
fn frames_of_another_process_are_counted_at_the_next_look() {
    let tmp = Tmp::new();
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.look_for_others();
    assert_eq!(st.scans, 0, "no folder in use yet");
    st.use_dir(&tmp.0);
    foreign(
        &tmp.0,
        "ir/gate/2026-01-01",
        "20260101T000000000Z_imp-aaaa-00001",
    );
    foreign(
        &tmp.0,
        "ir/gate/2026-01-02",
        "20260102T000000000Z_imp-aaaa-00002",
    );
    for _ in 0..3 {
        st.look_for_others();
    }
    assert_eq!(st.scans, 2, "the first use and the change, no more");
    let shown = shared.lock().unwrap().clone();
    assert_eq!(shown.summary.frames, 2);
    assert_eq!(shown.usage, crate::retention::dataset_usage(&tmp.0));
    assert!(shown.usage.prunable_bytes > 0);
}

/// N13: the collector's own frames bring no scan on, with a look after each.
#[test]
fn collecting_a_hundred_frames_scans_the_folder_once() {
    let tmp = Tmp::new();
    let s = chosen(&tmp.0);
    let mut st = store();
    for i in 0..100u32 {
        // Past the dedup's window, so over two days.
        let at = t(u64::from(i) * 700);
        let out = st.handle(frame(&s, positive("a", &format!("r{i}"), at), i));
        assert!(matches!(out, Handled::Saved { .. }), "{i}: {out:?}");
        st.look_for_others();
    }
    assert_eq!(st.scans, 1, "the first use of the folder");
    assert_eq!(st.summary, Summary::scan(&tmp.0));
    assert_eq!(st.summary.frames, 100);
}

/// N13: another process writes the day the collector writes too, between two of its frames.
#[test]
fn a_frame_of_another_process_between_two_own_ones_is_counted() {
    let tmp = Tmp::new();
    let s = chosen(&tmp.0);
    let mut st = store();
    st.zone = Some(crate::clock::Zone::Utc);
    let save = |st: &mut Store, i: u32| {
        let at = t(u64::from(i) * 700);
        let out = st.handle(frame(&s, positive("a", &format!("r{i}"), at), i));
        let Handled::Saved { rel, .. } = out else {
            panic!("{out:?}")
        };
        rel.rsplit_once('/').unwrap().0.to_string()
    };
    let day = save(&mut st, 0);
    foreign(&tmp.0, &day, "20260101T000000000Z_imp-aaaa-00001");
    assert_eq!(save(&mut st, 1), day, "the same day folder");
    assert_eq!(st.summary.frames, 2);
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (3, 2));
    save(&mut st, 2);
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (4, 2));
}

/// N13: neither a clean-up's own rewrite of an index nor a label saved in Review is another
/// process's frame.
#[test]
fn a_clean_up_and_a_review_bring_no_scan_on() {
    let tmp = Tmp::new();
    let s = chosen(&tmp.0);
    let mut st = store();
    let mut last = PathBuf::new();
    for i in 0..3u32 {
        let at = t(u64::from(i) * 700);
        let out = st.handle(frame(&s, positive("a", &format!("r{i}"), at), i));
        let Handled::Saved { rel, .. } = out else {
            panic!("{out:?}")
        };
        last = tmp.0.join(rel);
    }
    let reviewed = crate::collect::labels::LabelFile {
        status: crate::collect::labels::Status::Reviewed,
        ..Default::default()
    };
    crate::collect::labels::write(&last.with_extension("labels.json"), &reviewed).unwrap();
    st.look_for_others();
    assert_eq!(st.scans, 1, "a review");
    let mut tight = (*s).clone();
    tight.max_bytes = 1;
    st.prune(&tight);
    assert_eq!(st.summary.frames, 1, "the reviewed one is left");
    let scans = st.scans;
    st.look_for_others();
    assert_eq!(st.scans, scans, "a clean-up");
}

/// N13: a look at a folder whose drive is gone forgets nothing and reads nothing; back again, it is
/// as it was.
#[test]
fn a_look_at_a_folder_that_is_gone_changes_nothing() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    std::fs::create_dir(&drive).unwrap();
    let s = chosen(&drive.join("dataset"));
    let mut st = store();
    let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
    std::fs::rename(&drive, &away).unwrap();
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (1, 1));
    assert_eq!(st.dir.as_deref(), Some(s.dir.as_path()));
    std::fs::rename(&away, &drive).unwrap();
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (1, 1));
}

/// An index file nobody can read until this is dropped: another program holds it (Windows), this
/// account has no right to it (elsewhere). Its length can still be asked.
struct Unreadable {
    #[cfg(windows)]
    _file: std::fs::File,
    #[cfg(not(windows))]
    path: PathBuf,
}

impl Unreadable {
    #[cfg(windows)]
    fn new(path: &Path) -> Self {
        use std::os::windows::fs::OpenOptionsExt as _;
        let mut o = std::fs::OpenOptions::new();
        Self {
            _file: o.read(true).share_mode(0).open(path).unwrap(),
        }
    }

    #[cfg(not(windows))]
    fn new(path: &Path) -> Self {
        Self::mode(path, 0o000);
        Self { path: path.into() }
    }

    #[cfg(not(windows))]
    fn mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode)).unwrap();
    }
}

#[cfg(not(windows))]
impl Drop for Unreadable {
    fn drop(&mut self) {
        Self::mode(&self.path, 0o644);
    }
}

const STEM: &str = "20260101T000000000Z_imp-aaaa-0000";

/// M1: an index that cannot be read is no known one: its frames count at the first look after it can
/// be read, and until then no look reads the folder again for it.
#[test]
fn an_index_that_could_not_be_read_is_read_once_it_can_be() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/gate/2026-01-02", &format!("{STEM}2"));
    let index = tmp.0.join("ir/gate/2026-01-01").join(layout::INDEX_FILE);
    let held = Unreadable::new(&index);
    if std::fs::read(&index).is_ok() {
        return; // root reads everything
    }
    let mut st = store();
    st.use_dir(&tmp.0);
    for _ in 0..3 {
        st.look_for_others();
    }
    assert_eq!((st.summary.frames, st.scans), (1, 1), "nothing new to read");
    // Another day changes meanwhile: read again for that one, then quiet again.
    foreign(&tmp.0, "ir/gate/2026-01-03", &format!("{STEM}3"));
    for _ in 0..3 {
        st.look_for_others();
    }
    assert_eq!((st.summary.frames, st.scans), (2, 2));
    drop(held);
    for _ in 0..3 {
        st.look_for_others();
    }
    assert_eq!((st.summary.frames, st.scans), (3, 3));
}

/// M1: a camera folder that could not be listed during the scan leaves no known length behind.
#[test]
fn a_camera_the_scan_could_not_list_is_read_at_the_next_look() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/yard/2026-01-01", &format!("{STEM}2"));
    let mut st = store();
    let (broken, camera) = (Arc::new(Mutex::new(None)), tmp.0.join("ir/yard"));
    let kept = broken.clone();
    st.hook = Some((
        Moment::BeforeIndexes,
        Box::new(move || *kept.lock().unwrap() = Some(layout::break_off(&camera, 0))),
    ));
    st.use_dir(&tmp.0);
    assert_eq!(st.summary.frames, 1);
    broken.lock().unwrap().take();
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (2, 2));
}

/// M1: the drive goes while the folder is read: nothing of that reading is kept, and with the drive
/// back it is read as a whole.
#[test]
fn a_folder_that_goes_while_it_is_read_is_forgotten() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    let dir = drive.join("dataset");
    std::fs::create_dir_all(&dir).unwrap();
    foreign(&dir, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.use_dir(&dir);
    foreign(&dir, "ir/gate/2026-01-01", &format!("{STEM}2"));
    let (from, to) = (drive.clone(), away.clone());
    st.hook = Some((
        Moment::BeforeIndexes,
        Box::new(move || std::fs::rename(from, to).unwrap()),
    ));
    st.look_for_others();
    assert_eq!(
        shared.lock().unwrap().dir,
        None,
        "the pages read it themselves"
    );
    std::fs::rename(&away, &drive).unwrap();
    st.use_dir(&dir);
    assert_eq!(st.summary.frames, 2);
    assert_eq!(st.usage, crate::retention::dataset_usage(&dir));
}

/// M2: a frame another process writes right after a clean-up, or while the folder is read after it,
/// is in the frames and in the sizes at the next look at the latest.
#[test]
fn a_frame_written_right_after_a_clean_up_is_in_the_sizes_too() {
    for moment in [Moment::PassDone, Moment::BeforeIndexes] {
        let tmp = Tmp::new();
        let s = chosen(&tmp.0);
        let mut st = store();
        for i in 0..2u32 {
            let at = t(u64::from(i) * 700);
            st.handle(frame(&s, positive("a", &format!("r{i}"), at), i));
        }
        let mut tight = (*s).clone();
        tight.max_bytes = 1;
        let dir = tmp.0.to_path_buf();
        st.hook = Some((
            moment,
            Box::new(move || foreign(&dir, "ir/gate/2026-01-01", &format!("{STEM}1"))),
        ));
        st.prune(&tight);
        st.look_for_others();
        assert_eq!(st.summary, Summary::scan(&tmp.0), "{moment:?}");
        assert_eq!(st.summary.frames, 1, "{moment:?}");
        assert_eq!(
            st.usage,
            crate::retention::dataset_usage(&tmp.0),
            "{moment:?}"
        );
    }
}

/// B1: a camera folder that is a link is written to and never listed. Its days are not gone.
#[cfg(unix)]
#[test]
fn a_linked_camera_folder_brings_no_scan_on() {
    let (tmp, other) = (Tmp::new(), Tmp::new());
    let s = chosen(&tmp.0);
    let mut st = store();
    st.handle(frame(&s, positive("b", "r0", t(0)), 0));
    std::os::unix::fs::symlink(&other.0, tmp.0.join("day/a")).unwrap();
    for i in 1..4u32 {
        let at = t(u64::from(i) * 700);
        let out = st.handle(frame(&s, positive("a", &format!("r{i}"), at), i));
        assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
        st.look_for_others();
    }
    assert_eq!((st.summary.frames, st.scans), (4, 1));
}

/// B2: a folder that lists nothing at all where days were known (an empty mount point, a share that
/// just came up) is no emptied dataset. One day that went is a change.
#[test]
fn a_folder_that_suddenly_lists_nothing_changes_nothing() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/gate/2026-01-02", &format!("{STEM}2"));
    let mut st = store();
    st.use_dir(&tmp.0);
    let away = tmp.0.join("away");
    std::fs::rename(tmp.0.join("ir"), &away).unwrap();
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (2, 1));
    std::fs::rename(&away, tmp.0.join("ir")).unwrap();
    std::fs::remove_dir_all(tmp.0.join("ir/gate/2026-01-01")).unwrap();
    st.look_for_others();
    assert_eq!((st.summary.frames, st.scans), (1, 2));
}

/// B5: a stop ends the reading a look started, and nothing of it is shown: what was known stays until
/// the thread ends ([`crate::collect::Collector`]).
#[test]
fn a_stop_ends_the_reading_of_the_folder() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    st.use_dir(&tmp.0);
    foreign(&tmp.0, "ir/gate/2026-01-02", &format!("{STEM}2"));
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    crate::collect::bind_stop(Some(stop.clone()));
    st.hook = Some((
        Moment::BeforeIndexes,
        Box::new(move || stop.store(true, Ordering::SeqCst)),
    ));
    st.look_for_others();
    let half = Summary::scan(&tmp.0).frames;
    crate::collect::bind_stop(None);
    assert_eq!(half, 0, "a scan ends at a stop");
    let shown = shared.lock().unwrap().clone();
    assert_eq!(
        (shown.dir, shown.summary.frames),
        (Some(tmp.0.to_path_buf()), 1)
    );
}

/// An index that is not found while the folder is read is no empty one once it is back: its frames count
/// at the next look.
#[test]
fn an_index_not_found_during_the_scan_is_read_once_it_is_back() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/yard/2026-01-01", &format!("{STEM}2"));
    let index = tmp.0.join("ir/yard/2026-01-01").join(layout::INDEX_FILE);
    let away = tmp.0.join("away");
    let (from, to) = (index.clone(), away.clone());
    let mut st = store();
    st.hook = Some((
        Moment::BeforeIndexes,
        Box::new(move || std::fs::rename(from, to).unwrap()),
    ));
    st.use_dir(&tmp.0);
    assert_eq!(st.summary.frames, 1);
    std::fs::rename(&away, &index).unwrap();
    for _ in 0..3 {
        st.look_for_others();
    }
    assert_eq!((st.summary.frames, st.scans), (2, 2));
}

/// Why a pass over the folder of `s` would be due, `since` after the last one.
fn due_after(st: &Store, s: &CollectSettings, since: Duration) -> Option<PassReason> {
    let state = PassState {
        since_pass: Some(since),
        ..st.pass_state(s)
    };
    pass_due(s, &state, SystemTime::now())
}

/// Sizes without a camera that could not be listed are corrected within the hour, not the day.
#[test]
fn sizes_without_a_camera_that_was_not_listed_bring_the_next_pass_sooner() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/yard/2026-01-01", &format!("{STEM}2"));
    let whole = crate::retention::dataset_usage(&tmp.0);
    let s = chosen(&tmp.0);
    let mut st = store();
    let broken = layout::break_off(&tmp.0.join("ir/yard"), 0);
    st.use_dir(&tmp.0);
    assert!(st.usage.prunable_bytes < whole.prunable_bytes);
    let just_before = DAY_CACHE_TRUST - Duration::from_secs(1);
    assert_eq!(due_after(&st, &s, just_before), None);
    assert!(due_after(&st, &s, DAY_CACHE_TRUST).is_some());
    // Still not listed: the pass says so too.
    st.prune(&s);
    assert!(due_after(&st, &s, DAY_CACHE_TRUST).is_some());
    drop(broken);
    st.prune(&s);
    assert_eq!(st.usage, whole);
    assert_eq!(due_after(&st, &s, DAY_CACHE_TRUST), None, "whole again");
    assert!(due_after(&st, &s, FULL_PASS_INTERVAL).is_some());
}

/// N103: while the figures are not whole a pass comes every hour, and only the days that were not read
/// are read again: the day cache is dropped once a day then, and at the hourly pass otherwise. Over the
/// size cap too, since frames are then deleted on what it says.
#[test]
fn the_day_cache_outlives_the_hourly_pass_while_the_sizes_are_not_whole() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    foreign(&tmp.0, "ir/yard/2026-01-01", &format!("{STEM}2"));
    let mut s = (*chosen(&tmp.0)).clone();
    let mut st = store();
    // Whether a pass `since` after the cache was dropped drops it again. None: the system runs for less.
    let dropped = |st: &mut Store, s: &CollectSettings, since: Duration| {
        let then = Instant::now().checked_sub(since)?;
        st.days_since = Some(then);
        st.prune(s);
        Some(st.days_since != Some(then))
    };
    let broken = layout::break_off(&tmp.0.join("ir/yard"), 0);
    st.use_dir(&tmp.0);
    assert!(st.incomplete);
    // No cap, then one far off.
    for cap in [0, 1 << 30] {
        s.max_bytes = cap;
        assert_ne!(dropped(&mut st, &s, DAY_CACHE_TRUST), Some(true), "{cap}");
        assert_ne!(dropped(&mut st, &s, FULL_PASS_INTERVAL), Some(false));
        assert!(st.incomplete);
    }
    st.usage.prunable_bytes = s.max_bytes + 1;
    assert_ne!(dropped(&mut st, &s, DAY_CACHE_TRUST), Some(false), "over");
    assert!(st.incomplete);
    drop(broken);
    st.prune(&s);
    assert!(!st.incomplete);
    assert_ne!(dropped(&mut st, &s, DAY_CACHE_TRUST), Some(false));
}

/// A daily pass over a folder that suddenly lists nothing (an empty mount point): the sizes are 0 and
/// not taken for whole, so the next pass comes within the hour, and nothing is deleted.
#[test]
fn a_daily_pass_over_a_folder_that_lists_nothing_is_not_the_last_word() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let s = chosen(&tmp.0);
    let mut st = store();
    assert!(st.prune_if_due(&s));
    let whole = st.usage;
    assert!(whole.prunable_bytes > 0);
    assert_eq!(due_after(&st, &s, DAY_CACHE_TRUST), None);
    std::fs::rename(tmp.0.join("ir"), tmp.0.join("away")).unwrap();
    for _ in 0..2 {
        // A day later: the day cache is dropped too.
        (st.last_prune, st.days_since) = (None, None);
        assert!(st.prune_if_due(&s));
        assert_eq!((st.usage.prunable_bytes, st.summary.frames), (0, 1));
        assert!(due_after(&st, &s, DAY_CACHE_TRUST).is_some());
    }
    std::fs::rename(tmp.0.join("away"), tmp.0.join("ir")).unwrap();
    st.prune(&s);
    assert_eq!((st.usage, st.summary.frames), (whole, 1));
    assert_eq!(due_after(&st, &s, DAY_CACHE_TRUST), None);
}

/// A folder the clean-up itself emptied has whole sizes: 0.
#[test]
fn a_folder_the_caps_emptied_waits_for_the_daily_pass() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let mut s = (*chosen(&tmp.0)).clone();
    s.max_bytes = 1;
    let mut st = store();
    st.prune(&s);
    assert!(!tmp.0.join("ir").exists());
    for _ in 0..2 {
        assert_eq!(st.usage.prunable_bytes, 0);
        assert_eq!(due_after(&st, &s, DAY_CACHE_TRUST), None);
        st.prune(&s);
    }
}

/// A pass that a stop cut short shows none of its half figures.
#[test]
fn a_pass_cut_short_by_a_stop_shows_nothing_of_it() {
    let tmp = Tmp::new();
    foreign(&tmp.0, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let shared = Arc::new(Mutex::new(Status::default()));
    let mut st = Store::with_probe(shared.clone(), Box::new(|_| None));
    let s = chosen(&tmp.0);
    st.use_dir(&tmp.0);
    let before = shared.lock().unwrap().usage;
    assert!(before.prunable_bytes > 0);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(true));
    crate::collect::bind_stop(Some(stop));
    st.prune(&s);
    crate::collect::bind_stop(None);
    let shown = shared.lock().unwrap().clone();
    assert_eq!(
        (shown.dir, shown.usage),
        (Some(tmp.0.to_path_buf()), before)
    );
}

/// A reading that finds the drive gone has the next frame ask for the folder at once, not up to
/// [`FREE_CHECK_INTERVAL`] later, also one that is not to be saved: the folder is never read as empty.
#[test]
fn a_frame_after_a_reading_lost_the_folder_asks_for_it() {
    let tmp = Tmp::new();
    let (drive, away) = (tmp.0.join("drive"), tmp.0.join("away"));
    std::fs::create_dir(&drive).unwrap();
    let s = settings(&drive.join("dataset"), |c| {
        c.buckets.positive.per_camera_min_interval_s = 60;
    });
    let mut st = store();
    let out = st.handle(frame(&s, positive("a", "r1", t(0)), 1));
    assert!(matches!(out, Handled::Saved { .. }), "{out:?}");
    foreign(&s.dir, "ir/gate/2026-01-01", &format!("{STEM}1"));
    let (from, to) = (drive.clone(), away.clone());
    st.hook = Some((
        Moment::BeforeIndexes,
        Box::new(move || std::fs::rename(from, to).unwrap()),
    ));
    st.look_for_others();
    let out = st.handle(frame(&s, positive("a", "r2", t(1)), 2));
    assert_eq!((&st.dir, st.is_disabled()), (&None, true), "{out:?}");
    assert_eq!(out, Handled::Dropped(Dropped::Disk));
    assert!(!drive.exists(), "nothing was made");
}
