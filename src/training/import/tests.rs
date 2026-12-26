//! Tests of an import's request and plan ([`super`]): validation, licence, downloads and the
//! budget. The job and its parts have theirs beside them.

use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};

fn mac() -> Capability {
    super::super::capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    )
}

#[test]
fn requests_validate_and_build_the_select_expression() {
    let r = ImportRequest::new(ImportSource::Dataset("meva-sample".into()));
    r.validate().unwrap();
    assert!(r.select_expr().contains("gt(scene,0.01)"));
    for f in [
        |r: &mut ImportRequest| r.frames = 0,
        |r: &mut ImportRequest| r.scene_threshold = 1.5,
        |r: &mut ImportRequest| r.max_fps = f32::NAN,
        |r: &mut ImportRequest| r.every_s = -1.0,
        |r: &mut ImportRequest| r.dedup_hamming = 40,
        |r: &mut ImportRequest| r.max_candidates = 0,
        |r: &mut ImportRequest| r.workers = 17,
    ] {
        let mut x = r.clone();
        f(&mut x);
        assert!(x.validate().is_err(), "{x:?}");
    }
    assert_eq!(Selection::parse("SigLIP2"), Some(Selection::Siglip));
    assert_eq!(Selection::parse("dhash"), Some(Selection::Dhash));
    assert_eq!(Selection::parse("x"), None);
    assert_eq!(HwAccel::parse(" OFF "), Some(HwAccel::Off));
    assert_eq!(HwAccel::parse("auto"), Some(HwAccel::Auto));
    assert_eq!(HwAccel::parse("cuda"), None);
    // Requests saved before the fields existed still load.
    let mut v = serde_json::to_value(&r).unwrap();
    let o = v.as_object_mut().unwrap();
    o.remove("workers");
    o.remove("hwaccel");
    o.remove("out_dir");
    let back: ImportRequest = serde_json::from_value(v).unwrap();
    assert_eq!((back.workers, back.hwaccel), (0, HwAccel::Auto));
    assert_eq!(back.out_dir, None);
}

#[test]
fn planning_checks_the_source_licence_and_downloads() {
    let root = std::env::temp_dir().join(format!("bop-import-plan-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(root.join("clips")).unwrap();
    std::fs::write(root.join("clips/Drive.20240101_010101.mp4"), b"x").unwrap();
    std::fs::write(root.join("clips/a.jpg"), b"x").unwrap();
    let c = Config {
        download_dir: Some(root.clone()),
        ..Config::default()
    };
    let cap = mac();
    let mut r = ImportRequest::new(ImportSource::Path("clips".into()));
    // No confirmation.
    let e = plan_import(&c, r.clone(), &cap).unwrap_err().to_string();
    assert!(e.contains("confirm"), "{e}");
    r.license_confirmed = true;
    // The environment is not set up and large downloads are not allowed.
    let e = plan_import(&c, r.clone(), &cap).unwrap_err().to_string();
    assert!(e.contains("--allow-large"), "{e}");
    r.allow_large = true;
    let j = plan_import(&c, r.clone(), &cap).unwrap();
    assert!(j.needs_python);
    assert_eq!(j.license, "own footage");
    assert!(j.work.starts_with(root.join("training/imports")));
    assert_eq!(j.dataset_dir, root.join("dataset"));
    // Another output folder (relative = under the data root); a file is refused.
    let mut o = r.clone();
    o.out_dir = Some("picked".into());
    assert_eq!(
        plan_import(&c, o.clone(), &cap).unwrap().dataset_dir,
        root.join("picked")
    );
    o.out_dir = Some("clips/a.jpg".into());
    let e = plan_import(&c, o, &cap).unwrap_err().to_string();
    assert!(e.contains("is a file"), "{e}");
    // A denylisted URL fails before anything is queued.
    let mut u = ImportRequest::new(ImportSource::Url(
        "http://www.insecam.org/en/view/1/".into(),
    ));
    u.license = Some("CC0".into());
    u.license_confirmed = true;
    u.allow_large = true;
    assert!(
        plan_import(&c, u, &cap)
            .unwrap_err()
            .to_string()
            .contains("refused")
    );
    // An internal host, as text or by its DNS answer, fails before anything is queued too.
    let url = |u: &str| {
        let mut r = ImportRequest::new(ImportSource::Url(u.into()));
        r.license = Some("CC0".into());
        r.license_confirmed = true;
        r.allow_large = true;
        r
    };
    let e = plan_import(&c, url("http://169.254.169.254/latest/"), &cap)
        .unwrap_err()
        .to_string();
    assert!(e.contains("private or local"), "{e}");
    let private = |_: &str| Ok(vec![std::net::IpAddr::from([192, 168, 1, 1])]);
    let e = plan_import_with(&c, url("https://nas.example.com/v.mp4"), &cap, &private)
        .unwrap_err()
        .to_string();
    assert!(e.contains("nas.example.com resolves to"), "{e}");
    let public = |_: &str| Ok(vec![std::net::IpAddr::from([8, 8, 8, 8])]);
    plan_import_with(&c, url("https://example.com/v.mp4"), &cap, &public).unwrap();
    // A resolver that fails leaves the answer to yt-dlp.
    let down = |_: &str| Err(std::io::Error::other("no DNS"));
    plan_import_with(&c, url("https://example.com/v.mp4"), &cap, &down).unwrap();
    // Without a GPU: videos are refused, an image folder with dHash selection is fine.
    let none =
        super::super::capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let e = plan_import(&c, r.clone(), &none).unwrap_err().to_string();
    assert!(e.contains("--select dhash"), "{e}");
    std::fs::remove_file(root.join("clips/Drive.20240101_010101.mp4")).unwrap();
    r.selection = Selection::Dhash;
    let j = plan_import(&c, r, &none).unwrap();
    assert!(!j.needs_python);
    let e = plan_import(
        &c,
        ImportRequest::new(ImportSource::Dataset("nope".into())),
        &cap,
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("meva-sample"), "{e}");
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn the_plan_counts_the_budget_and_the_images_mean_size() {
    let root = std::env::temp_dir().join(format!("bop-import-est-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let images: Vec<PathBuf> = (0..4)
        .map(|i| {
            let p = root.join(format!("i{i}.jpg"));
            std::fs::write(&p, vec![0u8; 1000 * (i + 1)]).unwrap();
            p
        })
        .collect();
    let s = PlanSources {
        cameras: vec!["a".into(), "a".into(), "b".into()],
        images,
    };
    let mut r = ImportRequest::new(ImportSource::Path(root.clone()));
    r.max_candidates = 100;
    let p = s.plan(&r);
    assert_eq!(p.video_candidates, 300);
    assert_eq!(p.image_candidates, 4);
    assert_eq!(p.image_bytes, 2500);
    let n = disk::estimate(&p);
    assert_eq!(
        n.work,
        300 * disk::candidate_frame_bytes(1920, 1080) + 200 * disk::full_frame_bytes(1920, 1080)
    );
    assert_eq!(n.dataset, 200 * disk::full_frame_bytes(1920, 1080));
    let _ = std::fs::remove_dir_all(&root);
}
