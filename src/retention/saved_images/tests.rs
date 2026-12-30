//! Tests of the saved images' prune ([`super`]): each file's own size counted, no quadratic time,
//! files that are gone already, a cancel. The test of the freed bytes prunes a dataset too.

use super::super::prune_dataset;
use super::super::tests::{Tmp, at, dataset_frame, e};
use super::*;
use std::time::Instant;

/// RA-104 / QA-031: each deletion's freed bytes are its own entry's size, on mixed sizes.
#[test]
fn freed_bytes_are_the_sum_of_the_doomed_sizes() {
    let v = [
        e("a", 1, 7),
        e("b", 2, 300),
        e("c", 3, 11),
        e("d", 4, 5000),
        e("e", 5, 42),
        e("f", 6, 1),
    ];
    let doomed: u64 = plan_prune(&v, at(10), None, Some(5050))
        .iter()
        .map(|e| e.2)
        .sum();
    assert_eq!(doomed, 7 + 300 + 11);
    let r = delete_planned(
        &v,
        at(10),
        None,
        Some(5050),
        &CancellationToken::new(),
        &mut |_| Ok(()),
    );
    assert_eq!((r.deleted, r.freed_bytes, r.remaining), (3, doomed, 3));

    // The dataset: frames of mixed sizes, image + sidecar each.
    let d = Tmp::new();
    let p = d.path();
    for (stem, size, age) in [("a", 100, 9), ("b", 250, 8), ("c", 37, 7), ("d", 400, 6)] {
        dataset_frame(p, "ir/cam/2026-01-01", stem, size, age);
    }
    // 1574 bytes in all; a cap of 850 takes a, b and c (774 bytes), d's 800 stay.
    let r = prune_dataset(p, 0, 850).unwrap();
    assert_eq!((r.deleted, r.freed_bytes), (3, 2 * (100 + 250 + 37)));
    assert_eq!(r.usage.prunable_bytes, 800);
    assert!(p.join("ir/cam/2026-01-01/d.jpg").is_file());
}

/// RA-104: 200k files with 50k doomed is planned and applied at once (each doomed file looked
/// up again in the whole list took about 1.25e9 path comparisons: minutes).
#[test]
fn a_large_prune_takes_no_quadratic_time() {
    let n: u64 = 200_000;
    let v: Vec<(PathBuf, SystemTime, u64)> = (0..n)
        .map(|i| {
            (
                PathBuf::from(format!("saved/cam{}/{i:08}.jpg", i % 7)),
                at(i),
                10,
            )
        })
        .collect();
    let started = Instant::now();
    let mut removed = 0u64;
    let r = delete_planned(
        &v,
        at(n),
        None,
        Some(150_000 * 10),
        &CancellationToken::new(),
        &mut |_| {
            removed += 1;
            Ok(())
        },
    );
    let took = started.elapsed();
    assert_eq!(
        (r.deleted, r.freed_bytes, removed),
        (50_000, 500_000, 50_000)
    );
    assert!(took < Duration::from_secs(5), "took {took:?}");
}

/// S1 review: a file another pass deleted first (the image-save thread and the sweeper both
/// prune the folder) is gone, not a failure: it leaves the remaining count and is neither
/// deleted nor failed here.
#[test]
fn a_file_another_pass_deleted_is_not_a_failure() {
    let v: Vec<_> = (0..4).map(|i| e(&format!("{i}_od.jpg"), i, 10)).collect();
    let mut calls = 0;
    let r = delete_planned(
        &v,
        at(100),
        None,
        Some(10),
        &CancellationToken::new(),
        &mut |_| {
            calls += 1;
            if calls == 1 {
                Err(std::io::Error::from(std::io::ErrorKind::NotFound))
            } else {
                Ok(())
            }
        },
    );
    assert_eq!((r.failed, r.deleted, r.freed_bytes), (0, 2, 20), "{r:?}");
    assert_eq!((r.remaining, r.remaining_bytes), (1, 10), "{r:?}");
    // Through the folder: the annotated image gone between the listing and its removal.
    let d = Tmp::new();
    std::fs::write(d.path().join("a_od.jpg"), b"x").unwrap();
    let (entries, _) = saved_images(d.path()).unwrap();
    std::fs::remove_file(d.path().join("a_od.jpg")).unwrap();
    let r = delete_planned(
        &entries,
        SystemTime::now(),
        None,
        Some(0),
        &CancellationToken::new(),
        &mut |p| std::fs::remove_file(p),
    );
    assert_eq!((r.failed, r.remaining), (0, 0), "{r:?}");
}

/// RA-104: a cancel stops the saved-image prune between two deletions.
#[test]
fn a_cancel_stops_the_saved_image_prune_between_deletions() {
    let v: Vec<_> = (0..10).map(|i| e(&format!("{i}.jpg"), i, 1)).collect();
    let stop = CancellationToken::new();
    let mut removed = 0;
    let r = delete_planned(&v, at(100), None, Some(1), &stop, &mut |_| {
        removed += 1;
        if removed == 3 {
            stop.cancel();
        }
        Ok(())
    });
    assert!(r.stopped);
    assert_eq!((r.deleted, r.remaining, removed), (3, 7, 3));

    // Through the folder: a cancelled token deletes nothing.
    let d = Tmp::new();
    std::fs::write(d.path().join("a_od.jpg"), vec![0u8; 2 * 1024 * 1024]).unwrap();
    let r = prune_saved_images(d.path(), 0, 1, &stop).unwrap();
    assert!(r.stopped && r.deleted == 0);
    assert!(d.path().join("a_od.jpg").is_file());
}
