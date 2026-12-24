//! Tests of the leftovers that carry no job's marker ([`super`]): the exact names and the ages.

use super::super::tests::{age, put, settings, tmp};
use super::*;
use std::path::PathBuf;

#[test]
fn crash_left_temp_files_go_once_old_and_nothing_else_does() {
    let root = tmp("temps");
    let s = settings(&root).with_config_path(&root.join("cfg").join("prism.json"));
    let auth = root.join("auth");
    let tls = auth.join("tls");
    let cfg = root.join("cfg");
    let training = s.training_dir();
    for d in [&auth, &tls, &cfg, &training] {
        std::fs::create_dir_all(d).unwrap();
    }
    let id = "0123456789abcdef0123456789abcdef";
    let hour = Duration::from_secs(3600);
    let old_temps = [
        auth.join(format!(".users.json.{id}.tmp")),
        tls.join(format!(".cert.pem.{id}.tmp")),
        cfg.join(format!(".prism.json.{id}.tmp")),
        cfg.join("prism.json.tmp"),
        training.join("runs.json.tmp"),
        root.join(format!(".children.json.{id}.tmp")),
    ];
    let kept = [
        // Too young: a write may be in progress.
        (
            auth.join(format!(".sessions.json.{}.tmp", "f".repeat(32))),
            Duration::ZERO,
        ),
        // Not the exact shape.
        (auth.join(".users.json.tmp"), 2 * hour),
        (
            cfg.join(format!(".prism.json.{}.tmp", "g".repeat(32))),
            2 * hour,
        ),
        (cfg.join("prism.json"), 2 * hour),
        // A folder of the right name is never a temp file.
        (training.join(format!(".x.{id}.tmp")), 2 * hour),
    ];
    for p in &old_temps {
        put(p, 3);
        age(p, 2 * hour);
    }
    for (p, a) in &kept {
        if p.ends_with(format!(".x.{id}.tmp")) {
            std::fs::create_dir_all(p).unwrap();
            continue;
        }
        put(p, 3);
        age(p, *a);
    }
    let mut out = Vec::new();
    sweep_temp_files(&s, SystemTime::now(), &mut out);
    for p in &old_temps {
        assert!(!p.exists(), "{} should be gone", p.display());
    }
    for (p, _) in &kept {
        assert!(p.exists(), "{} should stay", p.display());
    }
    assert_eq!(out.len(), old_temps.len());
    std::fs::remove_dir_all(&root).ok();
}

/// Audit 2026-11 phase 2 (RA-074): hard-link probes a crash left go once old, in the folders
/// probes are made in; the frame they name keeps its bytes.
#[test]
fn hard_link_probes_a_crash_left_go_once_old() {
    let root = tmp("probes");
    let s = settings(&root);
    let t = s.training_dir();
    let runs = t.join("runs");
    let base = s.near_dataset_bases()[0].clone();
    let frame = s.dataset_dirs()[0].join("night/cam/2026-11-23/a.jpg");
    put(&frame, 5);
    let hour = Duration::from_secs(3600);
    let probe = |dir: &Path, tag: &str| dir.join(format!("{LINK_PROBE_PREFIX}{tag}"));
    let old = [
        probe(&runs, "11111111-1111-1111-1111-111111111111"),
        probe(&base, "2"),
        probe(&t, "3"),
    ];
    for p in &old {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::hard_link(&frame, p).unwrap();
        age(p, 2 * hour);
    }
    // Another frame: the links of one share its modification time.
    let other_frame = s.dataset_dirs()[0].join("night/cam/2026-11-23/b.jpg");
    put(&other_frame, 5);
    let young = probe(&runs, "young");
    std::fs::hard_link(&other_frame, &young).unwrap();
    let elsewhere = probe(&s.dataset_dirs()[0], "x");
    put(&elsewhere, 1);
    age(&elsewhere, 2 * hour);
    let bare = runs.join(LINK_PROBE_PREFIX);
    put(&bare, 1);
    age(&bare, 2 * hour);
    let folder = probe(&runs, "dir");
    std::fs::create_dir_all(&folder).unwrap();
    let mut out = Vec::new();
    sweep_link_probes(&s, SystemTime::now() + Duration::from_secs(1), &mut out);
    let mut gone: Vec<&PathBuf> = out.iter().map(|r| &r.path).collect();
    gone.sort();
    let mut want: Vec<&PathBuf> = old.iter().collect();
    want.sort();
    assert_eq!(gone, want);
    assert_eq!(
        std::fs::read(&frame).unwrap(),
        vec![1u8; 5],
        "the frame stays"
    );
    for p in [&young, &elsewhere, &bare, &folder] {
        assert!(p.exists(), "{} stays", p.display());
    }
    let _ = std::fs::remove_dir_all(&root);
}

/// The age is the newest top-level entry's (or the folder's own): a cache whose folder and
/// entries are old goes, one with a fresh entry stays.
#[cfg(unix)]
#[test]
fn the_uv_caches_age_is_its_newest_top_level_entry() {
    let root = tmp("uv-cache-age");
    let s = settings(&root);
    let p = crate::resources::export::Paths::for_config(s.config());
    let old = p.uv_cache.join("archive-v0");
    put(&old, 5);
    let days = |n: u64| Duration::from_secs(n * 24 * 60 * 60);
    let set = |path: &Path, ago: Duration| {
        std::fs::File::open(path)
            .unwrap()
            .set_modified(SystemTime::now() - ago)
            .unwrap();
    };
    set(&old, days(3));
    set(&p.uv_cache, days(3));
    assert!(
        newest_top_level(&p.uv_cache)
            .is_some_and(|t| SystemTime::now().duration_since(t).unwrap() >= days(2))
    );
    let fresh = p.uv_cache.join("CACHEDIR.TAG");
    put(&fresh, 1);
    set(&p.uv_cache, days(3));
    let mut out = Vec::new();
    sweep_uv_cache(&s, SystemTime::now(), &mut out);
    assert!(old.is_file(), "a fresh entry keeps the cache");
    set(&fresh, days(2));
    set(&p.uv_cache, days(3));
    sweep_uv_cache(&s, SystemTime::now(), &mut out);
    assert!(!p.uv_cache.exists(), "every entry a day old: gone");
    let _ = std::fs::remove_dir_all(&root);
}
