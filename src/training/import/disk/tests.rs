//! Tests of an import's disk space rules ([`super`]): the estimate, the margins, the refusal,
//! full-disk errors and the guard.

use super::*;

const GB: u64 = 1_000_000_000;

#[test]
fn sizes_scale_like_the_helper() {
    assert_eq!(scaled_size(1920, 1080, 640), (640, 360));
    assert_eq!(scaled_size(1080, 1920, 640), (360, 640));
    assert_eq!(scaled_size(3840, 2160, 640), (640, 360));
    assert_eq!(scaled_size(2592, 1944, 640), (640, 480));
    assert_eq!(scaled_size(640, 480, 640), (640, 480));
    assert_eq!(scaled_size(1920, 1080, 0), (1920, 1080));
    assert_eq!(scaled_size(5000, 3, 640), (640, 1));
    // 1080p: about 1 MB at full resolution, about 186 kB as a candidate.
    assert_eq!(full_frame_bytes(1920, 1080), 1_036_800 + 2_000);
    assert_eq!(candidate_frame_bytes(1920, 1080), 184_320 + 2_000);
    // A small video is not scaled: its candidate is the full frame.
    assert_eq!(candidate_frame_bytes(640, 360), full_frame_bytes(640, 360));
}

#[test]
fn the_estimate_counts_candidates_reextracts_and_kept_frames() {
    let p = Plan {
        video_candidates: 20_000,
        image_candidates: 0,
        frames: 200,
        source: None,
        image_bytes: 0,
        download: 0,
    };
    let n = estimate(&p);
    assert_eq!(n.work, 20_000 * 186_320 + 200 * 1_038_800);
    assert_eq!(n.dataset, 200 * 1_038_800);
    // Before: 20 000 full frames in the work folder.
    assert!(n.work * 5 < 20_000 * full_frame_bytes(1920, 1080));
    // 4K: candidates stay small, the kept frames grow.
    let k = estimate(&Plan {
        source: Some((3840, 2160)),
        ..p
    });
    assert_eq!(k.work, 20_000 * 186_320 + 200 * (4_147_200 + 2_000));
    // Images only: nothing in the work folder, the copies at their mean size.
    let i = estimate(&Plan {
        video_candidates: 0,
        image_candidates: 50,
        frames: 200,
        source: None,
        image_bytes: 300_000,
        download: 7,
    });
    assert_eq!(
        i,
        Need {
            work: 7,
            dataset: 50 * 300_000
        }
    );
    // Mixed: the larger per-frame size.
    let m = estimate(&Plan {
        video_candidates: 10,
        image_candidates: 10,
        frames: 15,
        source: None,
        image_bytes: 3_000_000,
        download: 0,
    });
    assert_eq!(m.dataset, 15 * 3_000_000);
    assert_eq!(m.work, 10 * 186_320 + 10 * 1_038_800);
}

#[test]
fn margins_are_five_percent_within_one_and_five_gib() {
    assert_eq!(margin(10 * GB), GIB);
    assert_eq!(margin(60 * GIB), 3 * GIB);
    assert_eq!(margin(4_000 * GB), 5 * GIB);
    let s = Space {
        available: 0,
        total: 60 * GIB,
    };
    assert_eq!(s.floor(), 3 * GIB / 2);
}

#[test]
fn the_preflight_refuses_with_an_actionable_message() {
    let need = Need {
        work: 18_200_000_000,
        dataset: 0,
    };
    let s = Space {
        available: 12_900_000_000,
        total: 500 * GB,
    };
    let w = Path::new("/data/training/imports/x");
    let d = Path::new("/data/dataset");
    let m = refusal(need, (w, Some(s)), (d, Some(s)), false).unwrap();
    assert_eq!(
        m,
        "the import needs about 18.2 GB under /data/training/imports/x, 12.9 GB free (it keeps \
             5.4 GB free): lower Candidates per video (--max-candidates), sample less often (a \
             larger One frame every / --every, a lower Max frames per second / --max-fps), or set \
             training.dir (the work folder) to a bigger disk"
    );
    // Enough with the margin left: fine; unknown space: fine.
    let big = Space {
        available: 30 * GB,
        total: 500 * GB,
    };
    assert!(refusal(need, (w, Some(big)), (d, Some(big)), false).is_none());
    assert!(refusal(need, (w, None), (d, None), false).is_none());
    // On one volume the two add up.
    let both = Need {
        work: 15 * GB,
        dataset: 10 * GB,
    };
    let m = refusal(both, (w, Some(big)), (d, Some(big)), true).unwrap();
    assert!(
        m.starts_with("the import needs about 25.0 GB under /data/training"),
        "{m}"
    );
    assert!(
        m.contains("set training.dir") && m.contains("--out-dir"),
        "{m}"
    );
    assert!(refusal(both, (w, Some(big)), (d, Some(big)), false).is_none());
    // The dataset volume alone.
    let small = Space {
        available: 2 * GB,
        total: 20 * GB,
    };
    let m = refusal(both, (w, Some(big)), (d, Some(small)), false).unwrap();
    assert!(
        m.starts_with("the import needs about 10.0 GB under /data/dataset"),
        "{m}"
    );
    assert!(m.ends_with("(Save frames to, --out-dir)"), "{m}");
}

#[test]
fn full_disks_are_recognized_in_rust_and_helper_errors() {
    let io = anyhow::Error::from(std::io::Error::from(std::io::ErrorKind::StorageFull))
        .context("writing x.jpg");
    assert!(is_disk_full(&io));
    #[cfg(unix)]
    assert!(is_disk_full(&anyhow::Error::from(
        std::io::Error::from_raw_os_error(28)
    )));
    #[cfg(windows)]
    assert!(is_disk_full(&anyhow::Error::from(
        std::io::Error::from_raw_os_error(112)
    )));
    let child = anyhow::Error::from(crate::resources::export::ChildFailed {
        program: "python".into(),
        status: "exit code: 1".into(),
        lines: vec![
            "[import_footage] error: no space left on device writing f.jpg ([Errno 28] No \
                 space left on device)"
                .into(),
        ],
    })
    .context("the helper failed");
    assert!(is_disk_full(&child));
    let win = anyhow!("OSError: [WinError 112] There is not enough space on the disk");
    assert!(is_disk_full(&win));
    assert!(!is_disk_full(&anyhow!("cannot open the video")));
    assert!(!is_disk_full(&anyhow::Error::from(std::io::Error::from(
        std::io::ErrorKind::NotFound
    ))));
}

fn low(_: &Path) -> Option<Space> {
    Some(Space {
        available: 100_000_000,
        total: 100 * GB,
    })
}
fn plenty(_: &Path) -> Option<Space> {
    Some(Space {
        available: 50 * GB,
        total: 100 * GB,
    })
}

#[test]
fn the_guard_trips_below_the_floor_and_stops() {
    let g = Guard::with_probe(Path::new("/w"), Path::new("/d"), plenty);
    assert!(g.check_work() && g.check_dataset());
    assert!(!g.check_work_for(49 * GB), "a large download's rest");
    assert_eq!(g.tripped(), Some(Trip::Low));
    let g = Guard::with_probe(Path::new("/w"), Path::new("/d"), low);
    assert!(!g.stop.load(Ordering::SeqCst));
    assert!(!g.check_work());
    assert!(g.stop.load(Ordering::SeqCst));
    assert_eq!(g.tripped(), Some(Trip::Low));
    g.trip(Trip::Full);
    assert_eq!(g.tripped(), Some(Trip::Low), "the first reason stays");
    let m = g.message(Trip::Low);
    assert!(
        m.starts_with(
            "the import stopped before the disk filled up: 100 MB free under /w, below the \
                 2.5 GB it keeps free while running; free some space, lower Candidates per video"
        ),
        "{m}"
    );
    let m = g.message(Trip::Full);
    assert!(
        m.starts_with("the import stopped: the disk under /w is full (100 MB free); free some space, lower Candidates per video"),
        "{m}"
    );
}

/// A job test builds its guard with [`Guard::new`]: the machine's disk stays out of it unless
/// the test asks for it, however full a runner is.
#[test]
fn a_tests_guard_reads_the_real_disk_only_when_asked() {
    let d = std::env::temp_dir();
    let more_than_any_disk = u64::MAX / 2;
    assert!(Guard::new(&d, &d).check_work_for(more_than_any_disk));
    crate::training::preflight::REAL_DISK.with(|r| r.set(true));
    let g = Guard::new(&d, &d);
    assert!(!g.check_work_for(more_than_any_disk));
    assert_eq!(g.tripped(), Some(Trip::Low));
}

#[test]
fn the_space_of_a_real_folder_is_known() {
    let d = std::env::temp_dir();
    let s = space(&d.join("not/yet/there")).unwrap();
    assert!(s.total > 0 && s.available <= s.total);
    assert!(same_volume(&d, &d.join("x/y")));
}

/// A file system that answers 0 of 0 bytes, as some network mounts do, says nothing about its space.
#[cfg(unix)]
#[test]
fn a_volume_of_no_size_has_no_known_space() {
    // Linux; macOS (the automounter's folder, where it is on).
    let mut seen = 0;
    for p in ["/proc", "/System/Volumes/Data/home"].map(Path::new) {
        if fs4::statvfs(p).is_ok_and(|s| s.total_space() == 0) {
            seen += 1;
            assert_eq!(space(p), None, "{}", p.display());
        }
    }
    assert!(seen > 0 || !cfg!(target_os = "linux"));
}
