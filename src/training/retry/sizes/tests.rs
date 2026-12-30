//! Tests of the kept run sizes ([`super`]): when a run is walked again, and what a view does without
//! time. Each has a [`SizeCache`] of its own: other tests empty the process's.

use super::*;
use crate::resources::catalog::TrainFamily;
use crate::test_dirs::TempDir;
use crate::training::recipe::TrainRecipe;
use crate::training::retry::disk_use;
use std::sync::atomic::Ordering;

/// A finished run whose folder is `dir`.
fn run(dir: &Path) -> RunRecord {
    serde_json::from_value(serde_json::json!({
        "id": "r", "name": "r", "created": "2026-12-01T09:00:00Z",
        "finished": "2026-12-01T10:00:00Z",
        "request": {"recipe": TrainRecipe::new(TrainFamily::Yolo26, "n").unwrap(), "datasets": []},
        "device": "cuda", "state": "done", "stage": null, "step": 8, "steps": 8,
        "percent": 100, "detail": "", "run_dir": dir
    }))
    .unwrap()
}

fn put(p: &Path, n: usize) {
    std::fs::create_dir_all(p.parent().unwrap()).unwrap();
    std::fs::write(p, vec![1u8; n]).unwrap();
}

/// A page view with time for every walk.
fn view(cache: &SizeCache) -> PageSizes<'_> {
    PageSizes::of_cache(cache, Duration::MAX)
}

fn walks(cache: &SizeCache) -> usize {
    cache.walks.load(Ordering::SeqCst)
}

#[test]
fn a_size_is_measured_once_for_ten_minutes() {
    let d = TempDir::new("sizes-kept");
    let r = run(&d.join("r"));
    put(&r.run_dir.join("data/a.bin"), 1000);
    put(&r.run_dir.join("work/w.bin"), 500);
    // A second name in `work`: deleting `work` alone frees nothing of it, deleting the run all.
    std::fs::hard_link(r.run_dir.join("data/a.bin"), r.run_dir.join("work/a.bin")).unwrap();
    put(&d.join("export/c.bin"), 300);
    std::fs::hard_link(d.join("export/c.bin"), r.run_dir.join("data/c.bin")).unwrap();
    let cache = SizeCache::new();
    let size = RunSize {
        total: 1500,
        work: 500,
    };
    for _ in 0..2 {
        assert_eq!(view(&cache).of(&r), Some(size));
    }
    assert_eq!(walks(&cache), 1);
    assert_eq!(disk_use(&r.run_dir), size.total, "what Remove measures");
    assert_eq!(cache.get(&r, Instant::now()), Ok(Some(size)));
    assert!(cache.get(&r, Instant::now() + KEEP).is_err());
}

/// A finished run has no `work`: that is no folder that could not be read.
#[test]
fn a_run_without_checkpoints_is_kept_too() {
    let d = TempDir::new("sizes-no-work");
    let r = run(&d);
    put(&d.join("data/a.bin"), 1000);
    let cache = SizeCache::new();
    for _ in 0..2 {
        let size = view(&cache).of(&r).unwrap();
        assert_eq!((size.total, size.work), (1000, 0));
    }
    assert_eq!(walks(&cache), 1);
}

/// A Retry export deletes the checkpoints when it ends, long after the click that queued it.
#[test]
fn a_run_that_ended_again_is_measured_again() {
    let d = TempDir::new("sizes-again");
    let mut r = run(&d);
    r.state = RunState::Failed;
    put(&d.join("work/w.bin"), 500);
    let cache = SizeCache::new();
    assert_eq!(view(&cache).of(&r).unwrap().total, 500);
    std::fs::remove_dir_all(d.join("work")).unwrap();
    r.finished = Some("2026-12-01T11:00:00Z".into());
    assert_eq!(view(&cache).of(&r).unwrap().total, 0);
    r.state = RunState::Done;
    put(&d.join("data/a.bin"), 70);
    assert_eq!(view(&cache).of(&r).unwrap().total, 70);
    assert_eq!(walks(&cache), 3);
}

/// Each view measures one more run, however little time it has, and none without time.
#[test]
fn a_view_measures_until_its_time_is_used_up() {
    let d = TempDir::new("sizes-budget");
    let runs: Vec<RunRecord> = (0..3).map(|i| run(&d.join(i.to_string()))).collect();
    for r in &runs {
        put(&r.run_dir.join("a.bin"), 10);
    }
    let cache = SizeCache::new();
    let known = |budget: Duration| {
        let page = PageSizes::of_cache(&cache, budget);
        runs.iter().filter(|r| page.of(r).is_some()).count()
    };
    assert_eq!(known(Duration::ZERO), 0);
    assert_eq!(walks(&cache), 0);
    for n in 1..=3 {
        assert_eq!(known(Duration::from_nanos(1)), n);
        assert_eq!(walks(&cache), n);
    }
    assert_eq!(known(Duration::ZERO), 3, "kept sizes take no time");
}

#[test]
fn a_forgotten_size_is_measured_again_and_a_walk_from_before_is_not_kept() {
    let d = TempDir::new("sizes-forget");
    let r = run(&d);
    put(&d.join("a.bin"), 10);
    let cache = SizeCache::new();
    assert!(view(&cache).of(&r).is_some());
    cache.forget();
    // A walk under way while the files are deleted.
    let epoch = cache.get(&r, Instant::now()).unwrap_err();
    cache.forget();
    let size = RunSize { total: 10, work: 0 };
    cache.keep(&r, Some(size), Instant::now(), epoch);
    assert!(cache.get(&r, Instant::now()).is_err());
    assert_eq!(view(&cache).of(&r), Some(size));
    assert_eq!(walks(&cache), 2);
}

/// A folder that cannot be read whole has no size. The next view does not walk it again, so its time
/// goes to the runs after it.
#[test]
fn a_walk_that_failed_does_not_take_the_time_of_the_other_runs() {
    let d = TempDir::new("sizes-failed");
    let (bad, good) = (run(&d.join("bad")), run(&d.join("good")));
    put(&good.run_dir.join("a.bin"), 10);
    let cache = SizeCache::new();
    let sizes = || {
        let page = PageSizes::of_cache(&cache, Duration::from_nanos(1));
        [&bad, &good].map(|r| page.of(r).map(|s| s.total))
    };
    assert_eq!(sizes(), [None, None]);
    assert_eq!(sizes(), [None, Some(10)]);
    assert_eq!(walks(&cache), 2);
    // It is tried again like any other.
    assert!(cache.get(&bad, Instant::now() + KEEP).is_err());
    put(&bad.run_dir.join("a.bin"), 20);
    cache.forget();
    assert_eq!(view(&cache).of(&bad).unwrap().total, 20);
}

#[cfg(unix)]
#[test]
fn a_part_that_cannot_be_read_leaves_no_size() {
    use std::os::unix::fs::PermissionsExt;
    for part in ["data", "work"] {
        let d = TempDir::new("sizes-denied");
        let r = run(&d);
        put(&d.join("a.bin"), 10);
        put(&d.join(part).join("b.bin"), 10);
        let mode =
            |m| std::fs::set_permissions(d.join(part), std::fs::Permissions::from_mode(m)).unwrap();
        mode(0o000);
        let denied = std::fs::read_dir(d.join(part)).is_err();
        let cache = SizeCache::new();
        let size = view(&cache).of(&r);
        mode(0o755);
        // Root reads everything: nothing to show then.
        if denied {
            assert_eq!(size, None, "{part}");
            cache.forget();
            assert_eq!(view(&cache).of(&r).unwrap().total, 20, "{part}");
        }
    }
}
