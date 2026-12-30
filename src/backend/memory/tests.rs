//! Tests of the memory readings ([`super`]): this process, the machine, the commit and paging
//! files, and the allocator trim.

#[test]
fn trim_returns_and_reports_what_it_did() {
    let block = vec![1u8; 32 << 20];
    std::hint::black_box(&block);
    drop(block);
    let t = super::trim();
    let expected = cfg!(any(
        all(target_os = "linux", target_env = "gnu"),
        target_os = "macos",
        windows
    ));
    assert_eq!(t.asked, expected, "{t:?}");
    assert_eq!(t.released.is_some(), cfg!(target_os = "macos"), "{t:?}");
    if cfg!(any(target_os = "linux", target_os = "macos", windows)) {
        assert!(
            t.resident_before.is_some() && t.resident_after.is_some(),
            "{t:?}"
        );
    }
    assert_eq!(
        t.footprint_after.is_some(),
        cfg!(target_os = "macos"),
        "{t:?}"
    );
    // A second call right after is harmless.
    let _ = super::trim();
}

#[test]
fn trim_due_coalesces_a_burst_and_keeps_the_gap() {
    use super::{TRIM_MAX_DELAY, TRIM_MIN_GAP, TRIM_QUIET, trim_due};
    use std::time::Duration;
    let t0 = std::time::Instant::now();
    // One request: quiet time after it.
    assert_eq!(trim_due(t0, t0, None), t0 + TRIM_QUIET);
    // A later request in the burst pushes it back...
    let t1 = t0 + Duration::from_secs(1);
    assert_eq!(trim_due(t0, t1, None), t1 + TRIM_QUIET);
    // ...but never past the burst's cap.
    let late = t0 + TRIM_MAX_DELAY + Duration::from_secs(5);
    assert_eq!(trim_due(t0, late, None), t0 + TRIM_MAX_DELAY);
    // A recent trim holds the next one off for the gap.
    assert_eq!(trim_due(t0, t0, Some(t0)), t0 + TRIM_MIN_GAP);
    // An old one does not.
    let past = t0.checked_sub(Duration::from_secs(60));
    if let Some(past) = past {
        assert_eq!(trim_due(t0, t0, Some(past)), t0 + TRIM_QUIET);
    }
}

/// The thread runs one trim for a burst and exits once nothing is pending.
#[test]
fn trim_soon_runs_one_trim_for_a_burst_then_stops_its_thread() {
    let before = super::trims_run();
    for _ in 0..5 {
        super::trim_soon("test burst");
    }
    let deadline = std::time::Instant::now() + super::TRIM_MAX_DELAY + super::TRIM_MIN_GAP;
    while super::trims_run() == before && std::time::Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    assert!(super::trims_run() > before, "no trim ran");
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    loop {
        let alive = super::TRIM.0.lock().map(|s| s.thread).unwrap_or(true);
        if !alive {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "bop-trim thread did not exit"
        );
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
}

/// Grows by a large touched allocation. Other tests of this binary free memory at any moment,
/// so one attempt showing the growth is enough; a counter that does not move fails them all.
#[cfg(any(windows, target_os = "macos"))]
#[test]
fn process_memory_is_non_zero_and_grows_after_a_large_allocation() {
    const SIZE: usize = 256 << 20;
    let read = || super::process_memory().unwrap();
    let first = read();
    assert!(first.resident > 1 << 20, "{first:?}");
    assert_eq!(first.footprint.is_some(), cfg!(target_os = "macos"));
    assert!(first.footprint.is_none_or(|b| b > 1 << 20), "{first:?}");
    let grew = (0..5).any(|_| {
        let before = read();
        let block = vec![1u8; SIZE];
        let after = read();
        std::hint::black_box(&block);
        let by = |a: Option<u64>, b: Option<u64>| {
            a.zip(b)
                .is_none_or(|(a, b)| b.saturating_sub(a) >= SIZE as u64 / 2)
        };
        after.resident.saturating_sub(before.resident) >= SIZE as u64 / 2
            && by(before.footprint, after.footprint)
    });
    assert!(grew, "no growth seen over 5 allocations of {SIZE} bytes");
}

/// Private bytes are read where the OS has them, and are plausible: at least a MiB, and on
/// macOS the footprint (its stand-in). Growth is not asserted (other tests free memory).
#[cfg(any(windows, target_os = "macos"))]
#[test]
fn private_bytes_are_read_where_supported() {
    let m = super::process_memory().unwrap();
    assert!(m.private.is_some_and(|b| b > 1 << 20), "{m:?}");
    if cfg!(target_os = "macos") {
        assert_eq!(m.private, m.footprint);
    }
    let t = super::trim();
    assert!(
        t.private_before.is_some() && t.private_after.is_some(),
        "{t:?}"
    );
}

#[test]
fn allocator_plan_leaves_what_the_environment_chose() {
    use super::{AllocatorPlan, MMAP_THRESHOLD, allocator_plan};
    use std::ffi::OsString;
    let plan = |vars: &[(&str, &str)]| {
        let vars: Vec<(String, OsString)> = vars
            .iter()
            .map(|(k, v)| ((*k).to_string(), OsString::from(v)))
            .collect();
        allocator_plan(move |k| vars.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone()))
    };
    let both = AllocatorPlan {
        arena_max: Some(2),
        mmap_threshold: Some(MMAP_THRESHOLD),
    };
    let none = AllocatorPlan {
        arena_max: None,
        mmap_threshold: None,
    };
    // Nothing set: both.
    assert_eq!(plan(&[]), both);
    // Unrelated variables and tunables change nothing.
    assert_eq!(
        plan(&[
            ("MALLOC_TRIM_THRESHOLD_", "1"),
            (
                "GLIBC_TUNABLES",
                "glibc.malloc.tcache_count=0:glibc.malloc.arena_test=4"
            ),
        ]),
        both
    );
    // The variables (any value, even empty) win.
    let arena_only = AllocatorPlan {
        arena_max: None,
        ..both
    };
    let mmap_only = AllocatorPlan {
        mmap_threshold: None,
        ..both
    };
    assert_eq!(plan(&[("MALLOC_ARENA_MAX", "4")]), arena_only);
    assert_eq!(plan(&[("MALLOC_ARENA_MAX", "")]), arena_only);
    assert_eq!(plan(&[("MALLOC_MMAP_THRESHOLD_", "131072")]), mmap_only);
    assert_eq!(
        plan(&[("MALLOC_ARENA_MAX", "2"), ("MALLOC_MMAP_THRESHOLD_", "1")]),
        none
    );
    // Without the trailing underscore it is not glibc's variable.
    assert_eq!(plan(&[("MALLOC_MMAP_THRESHOLD", "1")]), both);
    // Tunables, alone or in a list, by exact name.
    assert_eq!(
        plan(&[("GLIBC_TUNABLES", "glibc.malloc.arena_max=1")]),
        arena_only
    );
    assert_eq!(
        plan(&[(
            "GLIBC_TUNABLES",
            "glibc.malloc.tcache_count=0:glibc.malloc.mmap_threshold=65536"
        )]),
        mmap_only
    );
    assert_eq!(
        plan(&[(
            "GLIBC_TUNABLES",
            "glibc.malloc.mmap_threshold=65536:glibc.malloc.arena_max=8"
        )]),
        none
    );
    assert_eq!(
        plan(&[("GLIBC_TUNABLES", "glibc.malloc.arena_max_x=1")]),
        both
    );
    // A variable and a tunable, one each.
    assert_eq!(
        plan(&[
            ("MALLOC_ARENA_MAX", "2"),
            ("GLIBC_TUNABLES", "glibc.malloc.mmap_threshold=1048576"),
        ]),
        none
    );
    // The threshold stays under glibc's 32 MiB maximum (a larger one is refused).
    const { assert!(MMAP_THRESHOLD > 0 && MMAP_THRESHOLD <= 32 << 20) };
}

/// Harmless to call again (threads already run here): it only sets glibc parameters.
#[test]
fn tune_allocator_is_callable_anywhere() {
    super::tune_allocator();
    let v = vec![0u8; 16 << 20];
    std::hint::black_box(&v);
}

#[cfg(not(any(windows, target_os = "macos")))]
#[test]
fn process_memory_is_left_to_proc_elsewhere() {
    assert_eq!(super::process_memory(), None);
}

#[test]
fn total_physical_bytes_is_plausible() {
    let got = super::total_physical_bytes();
    if cfg!(windows) {
        // Any machine running the tests has more than 256 MiB.
        assert!(got.is_some_and(|b| b > 256 << 20), "{got:?}");
    } else {
        assert_eq!(got, None);
    }
}

#[test]
fn commit_is_plausible() {
    let got = super::commit_bytes();
    if cfg!(windows) {
        let c = got.unwrap();
        // The limit covers RAM (plus any paging file); what is free fits in it.
        assert!(
            c.limit >= super::total_physical_bytes().unwrap() / 2,
            "{c:?}"
        );
        assert!(c.available <= c.limit, "{c:?}");
        assert_eq!(c.in_use(), c.limit - c.available);
    } else {
        assert_eq!(got, None);
    }
}

#[test]
fn physical_is_plausible() {
    let got = super::physical_bytes();
    if cfg!(windows) {
        let p = got.unwrap();
        assert_eq!(Some(p.total), super::total_physical_bytes());
        assert!(p.available > 0 && p.available <= p.total, "{p:?}");
    } else {
        assert_eq!(got, None);
    }
}

#[test]
fn vmstat_majfault_is_parsed() {
    let text = "nr_free_pages 1234\npgmajfault 98765\npgmajfault_s 1\n";
    assert_eq!(super::parse_vmstat_majfault(text), Some(98765));
    assert_eq!(super::parse_vmstat_majfault("pgfault 5\n"), None);
    assert_eq!(super::parse_vmstat_majfault("pgmajfault x\n"), None);
}

/// The live counter: open on Windows and Linux, a rate that is a plain non-negative number.
#[test]
fn page_ins_read_where_supported() {
    let got = super::PageIns::open();
    if cfg!(any(windows, target_os = "linux")) {
        let mut c = got.expect("the page-in counter opens");
        std::thread::sleep(std::time::Duration::from_millis(50));
        let r = c.rate();
        assert!(r.is_some_and(|r| r.is_finite() && r >= 0.0), "{r:?}");
    } else {
        assert!(got.is_none());
    }
}

/// The live registry: every Windows installation has the value (empty when paging is off).
#[test]
fn paging_registry_reads_on_windows_only() {
    let got = super::paging_registry();
    if cfg!(windows) {
        let (files, _existing) = got.unwrap();
        for f in &files {
            assert!(f.system_managed || f.max_mb >= f.initial_mb, "{f:?}");
        }
    } else {
        assert_eq!(got, None);
    }
}

fn lines(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| (*s).to_string()).collect()
}

fn file(path: &str, initial_mb: u64, max_mb: u64) -> PagingFile {
    PagingFile {
        path: path.into(),
        initial_mb,
        max_mb,
        system_managed: false,
    }
}

use super::{PAGING_DISK_MARGIN_BYTES, PagingFile, growable_bytes, parse_paging_files};

const GB: u64 = 1 << 30;

#[test]
fn paging_files_parse_custom_system_managed_and_skip_garbage() {
    // This box's value.
    let got = parse_paging_files(&lines(&[r"c:\pagefile.sys 2935 24576"]));
    assert_eq!(got, vec![file(r"c:\pagefile.sys", 2935, 24576)]);
    assert!(!got[0].fixed());
    assert_eq!(got[0].drive(), Some('C'));
    assert_eq!(got[0].max_bytes(16 * GB), 24 * GB);
    // Fixed.
    let fixed = &parse_paging_files(&lines(&[r"D:\pagefile.sys 5600 5600"]))[0];
    assert!(fixed.fixed());
    // System-managed: all drives (`?:`), sizes 0 0, no sizes.
    let sm = parse_paging_files(&lines(&[
        r"?:\pagefile.sys",
        r"c:\pagefile.sys 0 0",
        r"E:\pagefile.sys",
    ]));
    assert_eq!(sm.len(), 3);
    assert!(sm.iter().all(|f| f.system_managed && !f.fixed()), "{sm:?}");
    assert_eq!(sm[0].drive(), None);
    assert_eq!(sm[2].drive(), Some('E'));
    // 3 x RAM, at least 4 GB.
    assert_eq!(sm[0].max_bytes(16 * GB), 48 * GB);
    assert_eq!(sm[0].max_bytes(GB), 4 * GB);
    // A `?:` path keeps system-managed even with sizes.
    assert!(parse_paging_files(&lines(&[r"?:\pagefile.sys 100 200"]))[0].system_managed);
    // Garbage: skipped, the good lines kept.
    let got = parse_paging_files(&lines(&[
        "",
        "   ",
        "pagefile.sys 100 200",
        r"c:pagefile.sys 100 200",
        r"1:\pagefile.sys 100 200",
        r"c:\pagefile.sys 100",
        r"c:\pagefile.sys a b",
        r"c:\pagefile.sys -1 200",
        r"c:\pagefile.sys 300 200",
        r"c:\pagefile.sys 100 200 300",
        r"c:\",
        r"  d:\pagefile.sys   1024   2048  ",
    ]));
    assert_eq!(got, vec![file(r"d:\pagefile.sys", 1024, 2048)]);
}

#[test]
fn volume_roots_follow_the_letter_the_existing_file_or_the_system_drive() {
    let root = super::volume_root;
    let sm = &parse_paging_files(&lines(&[r"?:\pagefile.sys"]))[0];
    let existing = lines(&[r"\??\D:\pagefile.sys"]);
    assert_eq!(
        root(&file(r"e:\p.sys", 1, 2), &existing, Some("C:")),
        Some(r"E:\".into())
    );
    assert_eq!(root(sm, &existing, Some("C:")), Some(r"D:\".into()));
    assert_eq!(root(sm, &[], Some("c:")), Some(r"C:\".into()));
    assert_eq!(root(sm, &[], None), None);
    assert_eq!(root(sm, &lines(&["junk"]), Some("")), None);
}

/// Commit limit = RAM + the paging file (as GlobalMemoryStatusEx sees it), free space per root.
fn grow(files: &[PagingFile], limit: u64, ram: u64, free: &[(&str, u64)]) -> u64 {
    growable_bytes(
        files,
        limit,
        ram,
        |f| super::volume_root(f, &lines(&[r"\??\C:\pagefile.sys"]), Some("C:")),
        |root| free.iter().find(|(r, _)| *r == root).map(|(_, b)| *b),
    )
}

#[test]
fn growth_is_the_maximum_less_the_current_size_within_the_free_disk() {
    let ram = 16 * GB;
    let this_box = parse_paging_files(&lines(&[r"c:\pagefile.sys 2935 24576"]));
    // A 7.5 GB file now (limit 23.5), 24 GB max: 16.5 GB to go; plenty of disk.
    assert_eq!(
        grow(&this_box, ram + 15 * GB / 2, ram, &[(r"C:\", 100 * GB)]),
        33 * GB / 2
    );
    // 31 GB free on C: keeps 16: 15.
    assert_eq!(
        grow(&this_box, ram + 15 * GB / 2, ram, &[(r"C:\", 31 * GB)]),
        15 * GB
    );
    // 19 GB free keeps 16: 3; 15 GB free (this box on 2026-11-18): none.
    assert_eq!(
        grow(&this_box, ram + 15 * GB / 2, ram, &[(r"C:\", 19 * GB)]),
        3 * GB
    );
    assert_eq!(
        grow(&this_box, ram + 15 * GB / 2, ram, &[(r"C:\", 15 * GB)]),
        0
    );
    // A full disk (or under the margin): no growth.
    assert_eq!(grow(&this_box, ram + 7 * GB, ram, &[(r"C:\", 3 * GB)]), 0);
    assert_eq!(
        grow(
            &this_box,
            ram + 7 * GB,
            ram,
            &[(r"C:\", PAGING_DISK_MARGIN_BYTES)]
        ),
        0
    );
    // The free space cannot be read: no growth.
    assert_eq!(grow(&this_box, ram + 7 * GB, ram, &[]), 0);
    // Already at its maximum (or the limit says more): none.
    assert_eq!(
        grow(&this_box, ram + 25 * GB, ram, &[(r"C:\", 100 * GB)]),
        0
    );
    // Fixed: none, whatever the disk.
    let fixed = parse_paging_files(&lines(&[r"c:\pagefile.sys 5600 5600"]));
    assert_eq!(grow(&fixed, ram + 3 * GB, ram, &[(r"C:\", 100 * GB)]), 0);
    // No paging file: none.
    assert_eq!(grow(&[], ram, ram, &[(r"C:\", 100 * GB)]), 0);
    // System-managed (`?:`, on C: per ExistingPageFiles): up to 3 x RAM.
    let sm = parse_paging_files(&lines(&[r"?:\pagefile.sys"]));
    assert_eq!(grow(&sm, ram + 8 * GB, ram, &[(r"C:\", 100 * GB)]), 40 * GB);
    assert_eq!(grow(&sm, ram + 8 * GB, ram, &[(r"C:\", 22 * GB)]), 6 * GB);
    // Two files: the current 12 GB shared 1:2 by initial size (4 + 8); each volume its own cap.
    let two = parse_paging_files(&lines(&[
        r"c:\pagefile.sys 4096 16384",
        r"d:\pagefile.sys 8192 8192",
    ]));
    let plenty = [(r"C:\", 100 * GB), (r"D:\", 100 * GB)];
    assert_eq!(grow(&two, ram + 12 * GB, ram, &plenty), 12 * GB);
    let tight = [(r"C:\", 21 * GB), (r"D:\", 100 * GB)];
    assert_eq!(grow(&two, ram + 12 * GB, ram, &tight), 5 * GB);
    // Initial sizes of 0 (weights 0): equal shares of the current 4 GB.
    let zero = parse_paging_files(&lines(&[r"c:\a.sys 0 8192", r"d:\b.sys 0 8192"]));
    assert_eq!(grow(&zero, ram + 4 * GB, ram, &plenty), 12 * GB);
    // Two growable files on one volume share its free space.
    let same = parse_paging_files(&lines(&[
        r"c:\pagefile.sys 4096 16384",
        r"C:\pagefile2.sys 4096 16384",
    ]));
    assert_eq!(
        grow(&same, ram + 8 * GB, ram, &[(r"C:\", 100 * GB)]),
        24 * GB
    );
    assert_eq!(
        grow(&same, ram + 8 * GB, ram, &[(r"C:\", 26 * GB)]),
        10 * GB
    );
}
