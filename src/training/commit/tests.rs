//! Tests of the memory commit check ([`super`]): paging files and their drives, what is refused,
//! the override, and the readings other tests of the training area use.

use super::*;
use crate::backend::memory::{parse_paging_files, volume_root};

pub(crate) fn gbf(v: f64) -> u64 {
    (v * GB as f64) as u64
}

/// `files` on a machine with 15.9 GB of RAM, a commit limit of `limit_gb` with `free_gb` free,
/// and `disk` free bytes per volume root.
pub(crate) fn headroom(
    lines: &[&str],
    limit_gb: f64,
    free_gb: f64,
    disk: &[(&str, f64)],
) -> Headroom {
    let files = parse_paging_files(&lines.iter().map(|s| (*s).to_string()).collect::<Vec<_>>());
    Headroom::of(
        Commit {
            limit: gbf(limit_gb),
            available: gbf(free_gb),
        },
        gbf(15.9),
        &files,
        |f| volume_root(f, &[], Some("C:")),
        |root| disk.iter().find(|(r, _)| *r == root).map(|(_, b)| gbf(*b)),
    )
}

/// This box on 2026-11-18: 15.9 GB of RAM, `c:\pagefile.sys 2935 24576`, commit 23.65 GB
/// limit with about 5.05 GB free (18.6 GB in use), 15.2 GB free on C:.
pub(crate) fn this_box() -> Headroom {
    headroom(
        &[r"c:\pagefile.sys 2935 24576"],
        23.65,
        5.05,
        &[(r"C:\", 15.2)],
    )
}

fn need(what: &str, gb_need: f64) -> Need {
    Need {
        what: what.into(),
        bytes: gbf(gb_need),
        detail: format!("{what} {gb_need} GB"),
        lighter: None,
    }
}

#[test]
fn this_box_cannot_grow_its_paging_file_and_says_why() {
    let h = this_box();
    // The file is 7.75 GB now (23.65 - 15.9) of 24: 16.25 GB of room, but C: has 15.2 GB free,
    // under the 16 GB margin: no growth.
    assert_eq!(h.growable, 0);
    assert_eq!(h.room, gbf(24.0) - (gbf(23.65) - gbf(15.9)));
    assert_eq!(
        h.limited,
        vec![Drive {
            name: "C:".into(),
            free: gbf(15.2)
        }]
    );
    assert!(!h.unread);
    let e = problem("windows", &need("this auto-label run", 9.0), Some(&h)).unwrap();
    assert_eq!(
        e,
        "this auto-label run needs about 10.0 GB of memory commit (this auto-label run 9 GB, \
             1.0 GB kept spare); 5.0 GB is free and the paging file on C: can grow only while 16 \
             GB stays free there (15.2 GB free now). Free space on C:, or put the paging file on \
             another drive, then start the job again."
    );
}

#[test]
fn a_job_fits_the_free_commit_with_the_slack_to_spare() {
    let h = this_box();
    // 5.05 GB free: 4.0 + 1 fits, 4.1 + 1 does not.
    assert_eq!(problem("windows", &need("a", 4.0), Some(&h)), None);
    assert!(problem("windows", &need("a", 4.1), Some(&h)).is_some());
    // The measured RF-DETR L + SigLIP 2 run (4.6 GB) grew the paging file by 2 GB from this
    // state: refused.
    assert!(problem("windows", &need("a", 4.6), Some(&h)).is_some());
}

#[test]
fn growth_counts_until_the_drive_margin() {
    // 19 GB free on C: keeps 16: 3 GB of growth.
    let h = headroom(
        &[r"c:\pagefile.sys 2935 24576"],
        23.65,
        5.05,
        &[(r"C:\", 19.0)],
    );
    assert_eq!(h.growable, gbf(19.0) - PAGING_DISK_MARGIN_BYTES);
    assert_eq!(problem("windows", &need("a", 7.0), Some(&h)), None);
    let e = problem("windows", &need("a", 7.1), Some(&h)).unwrap();
    assert!(
        e.contains(
            "and the paging file on C: can grow by only 3.0 GB more while 16 GB stays free \
                 there (19.0 GB free now)"
        ),
        "{e}"
    );
    // Plenty of disk: the maximum size limits it (7.6 GB now, 24 GB at most).
    let h = headroom(
        &[r"c:\pagefile.sys 2935 24576"],
        23.5,
        5.05,
        &[(r"C:\", 100.0)],
    );
    assert!(h.limited.is_empty());
    assert_eq!(h.growable, h.room);
    let e = problem("windows", &need("a", 30.0), Some(&h)).unwrap();
    assert!(
        e.contains("and the paging file can grow by only 16.4 GB more (its maximum size)"),
        "{e}"
    );
    assert!(e.contains("raise the paging file's maximum size"), "{e}");
}

#[test]
fn a_fixed_paging_file_gives_no_growth() {
    let h = headroom(
        &[r"c:\pagefile.sys 5600 5600"],
        21.4,
        5.05,
        &[(r"C:\", 100.0)],
    );
    assert_eq!((h.growable, h.room), (0, 0));
    assert!(h.limited.is_empty());
    let e = problem("windows", &need("the overlap check", 4.6), Some(&h)).unwrap();
    assert!(
        e.contains(
            "5.0 GB is free and the paging file cannot grow (a fixed size, or at its maximum)"
        ),
        "{e}"
    );
    assert!(e.contains("Close programs that use memory"), "{e}");
    // No paging file at all.
    let h = headroom(&[], 15.9, 5.05, &[]);
    let e = problem("windows", &need("a", 9.0), Some(&h)).unwrap();
    assert!(e.contains("and paging is off"), "{e}");
}

#[test]
fn two_drives_near_their_margin_are_both_named() {
    let h = headroom(
        &[r"c:\pagefile.sys 2048 8192", r"d:\pagefile.sys 2048 8192"],
        15.9 + 4.0,
        2.0,
        &[(r"C:\", 15.0), (r"D:\", 10.0)],
    );
    assert_eq!(h.limited.len(), 2);
    let e = problem("windows", &need("a", 5.0), Some(&h)).unwrap();
    assert!(
        e.contains(
            "the paging files on C: and D: can grow only while 16 GB stays free on each (C: \
                 15.0 GB and D: 10.0 GB free now). Free space on C: and D:, or put the paging \
                 files on another drive"
        ),
        "{e}"
    );
}

#[test]
fn a_lighter_run_is_offered_last() {
    let mut n = need("this auto-label run", 9.0);
    n.lighter = Some("turn SAM 3 off".into());
    let e = problem("windows", &n, Some(&this_box())).unwrap();
    assert!(
        e.ends_with(
            "Free space on C:, put the paging file on another drive, or turn SAM 3 off, then \
                 start the job again."
        ),
        "{e}"
    );
}

/// A failed reading refuses nothing: no reading at all, or a growable file whose drive or
/// free space cannot be read.
#[test]
fn a_missing_reading_refuses_nothing() {
    let n = need("a", 30.0);
    assert_eq!(problem("windows", &n, None), None);
    let unknown_disk = headroom(&[r"c:\pagefile.sys 2935 24576"], 23.65, 1.0, &[]);
    assert!(unknown_disk.unread, "{unknown_disk:?}");
    assert_eq!(problem("windows", &n, Some(&unknown_disk)), None);
    // A file with no drive (`?:` with neither ExistingPageFiles nor SystemDrive).
    let files = parse_paging_files(&[r"?:\pagefile.sys".to_string()]);
    let h = Headroom::of(
        Commit {
            limit: gbf(30.0),
            available: GB,
        },
        gbf(15.9),
        &files,
        |f| volume_root(f, &[], None),
        |_| Some(gbf(100.0)),
    );
    assert!(h.unread);
    assert_eq!(problem("windows", &n, Some(&h)), None);
    // A fixed file with an unreadable drive adds nothing either way: still judged.
    let fixed = headroom(&[r"c:\pagefile.sys 5600 5600"], 21.4, 1.0, &[]);
    assert!(!fixed.unread);
    assert!(problem("windows", &n, Some(&fixed)).is_some());
}

#[test]
fn only_windows_is_checked() {
    let n = need("a", 30.0);
    let h = this_box();
    assert!(problem("windows", &n, Some(&h)).is_some());
    assert_eq!(problem("linux", &n, Some(&h)), None);
    assert_eq!(problem("macos", &n, Some(&h)), None);
}

#[test]
fn a_refusal_names_the_override_and_an_override_warns_with_the_same_numbers() {
    let n = need("this auto-label run", 9.0);
    let h = this_box();
    let why = refusal(&n, Some(&h)).unwrap();
    assert_eq!(
        decide(&n, Some(&h), false),
        Decision::Refused(format!("{why} {OVERRIDE_HINT}"))
    );
    assert_eq!(
        decide(&n, Some(&h), true),
        Decision::Overridden(format!("memory check overridden: {why}"))
    );
    // Nothing to override: it fits, or there is no reading.
    assert_eq!(decide(&need("a", 1.0), Some(&h), true), Decision::Run);
    assert_eq!(decide(&n, None, false), Decision::Run);
    // gate: an error, or one line through the job's log.
    let mut lines = Vec::new();
    let e = gate(&n, Some(&h), false, &mut |l| lines.push(l.to_string())).unwrap_err();
    assert!(
        e.to_string().ends_with("or pass --ignore-memory-check."),
        "{e}"
    );
    assert!(lines.is_empty());
    assert!(gate(&n, Some(&h), true, &mut |l| lines.push(l.to_string())).unwrap());
    assert_eq!(lines, [format!("{OVERRIDDEN_PREFIX}{why}")]);
    assert!(!gate(&n, None, true, &mut |l| lines.push(l.to_string())).unwrap());
    assert_eq!(lines.len(), 1);
    // A task's summary says so only when the check was overridden.
    let mut seen = false;
    watch(&TaskReport::Line("an ordinary line"), &mut seen);
    assert!(!seen);
    watch(&TaskReport::Line(&lines[0]), &mut seen);
    assert!(seen);
    let out = |s: &str| {
        Ok(TaskOutcome {
            summary: s.into(),
            result: serde_json::Value::Null,
        })
    };
    assert_eq!(
        noted(out("3 frames"), true).unwrap().summary,
        format!("3 frames; {OVERRIDDEN_NOTE}")
    );
    assert_eq!(noted(out("3 frames"), false).unwrap().summary, "3 frames");
    assert!(noted(Err(anyhow::anyhow!("x")), true).is_err());
}

#[test]
fn the_preview_gives_the_checkbox_its_drive() {
    let n = need("a", 9.0);
    let p = preview(&n, Some(&this_box())).unwrap();
    assert_eq!(p.refusal, refusal(&n, Some(&this_box())).unwrap());
    assert_eq!(
        p.override_label,
        "Start anyway: this job may grow the paging file into the last 16 GB of C:"
    );
    let fixed = headroom(&[r"c:\pagefile.sys 4096 4096"], 19.9, 1.0, &[]);
    assert_eq!(
        preview(&n, Some(&fixed)).unwrap().override_label,
        "Start anyway: this job may run out of memory commit (the paging file cannot grow)"
    );
    assert_eq!(preview(&need("a", 1.0), Some(&this_box())), None);
    assert_eq!(preview(&n, None), None);
    // Serialized for the pages: {refusal, override_label}.
    let v = serde_json::to_value(&p).unwrap();
    assert_eq!(
        v.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["override_label", "refusal"]
    );
}

/// Every checked job's request carries the override: written only when set, read back, and
/// false in a record stored before it existed.
#[test]
fn the_override_round_trips_through_every_request_and_old_records_read_false() {
    use crate::training::autolabel::{AutolabelRequest, FrameFilter};
    use crate::training::import::{ImportRequest, ImportSource};
    use crate::training::overlaps::OverlapsRequest;
    use crate::training::refine::RefineRequest;
    fn check<T>(mut r: T, set: fn(&mut T), get: fn(&T) -> bool)
    where
        T: Serialize + for<'de> Deserialize<'de>,
    {
        let v = serde_json::to_value(&r).unwrap();
        assert!(v.get("ignore_memory_check").is_none(), "{v}");
        let old: T = serde_json::from_value(v).unwrap();
        assert!(!get(&old));
        set(&mut r);
        let v = serde_json::to_value(&r).unwrap();
        assert_eq!(v["ignore_memory_check"], true, "{v}");
        assert!(get(&serde_json::from_value::<T>(v).unwrap()));
    }
    check(
        AutolabelRequest::new(FrameFilter::default()),
        |r| r.ignore_memory_check = true,
        |r| r.ignore_memory_check,
    );
    check(
        OverlapsRequest::parse("").unwrap(),
        |r| r.ignore_memory_check = true,
        |r| r.ignore_memory_check,
    );
    check(
        RefineRequest::default(),
        |r| r.ignore_memory_check = true,
        |r| r.ignore_memory_check,
    );
    check(
        ImportRequest::new(ImportSource::Path("clips".into())),
        |r| r.ignore_memory_check = true,
        |r| r.ignore_memory_check,
    );
    let train = crate::training::job::TrainRequest {
        recipe: crate::training::TrainRecipe::new(
            crate::resources::catalog::TrainFamily::Yolo26,
            "n",
        )
        .unwrap(),
        datasets: vec!["export".into()],
        include_public: false,
        scene: Default::default(),
        classes: None,
        rename: Default::default(),
        benchmark_sets: Vec::new(),
        benchmark_devices: Vec::new(),
        allow_large: false,
        install_dir: None,
        gpu: None,
        excluded: Default::default(),
        balance: Default::default(),
        compare_group: None,
        train_seed: None,
        ignore_memory_check: false,
    };
    check(
        train,
        |r| r.ignore_memory_check = true,
        |r| r.ignore_memory_check,
    );
}

/// The live reading: present on Windows, consistent; None elsewhere.
#[test]
fn read_is_windows_only_and_consistent() {
    let h = read();
    if cfg!(windows) {
        let h = h.unwrap();
        println!("{h:?}");
        assert!(h.growable <= h.room, "{h:?}");
        assert!(h.commit.available <= h.commit.limit, "{h:?}");
    } else {
        assert_eq!(h, None);
    }
    // Unit tests never see the host through `now`.
    assert_eq!(now(), None);
}
