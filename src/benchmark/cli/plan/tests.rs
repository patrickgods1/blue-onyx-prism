//! Tests of what a run is made of ([`super`]): the choice of image sets, several GPUs, the image cap.

use super::*;
use crate::benchmark::cli::tests::parse;

#[test]
fn dataset_precedence() {
    let mut config = Config::default();
    config.benchmark.datasets = vec![DatasetRef::Id("sample".into())];
    let a = parse(&["x"]).unwrap();
    assert_eq!(dataset_refs(&a, &config, None), config.benchmark.datasets);
    let a = parse(&[
        "x",
        "--dataset",
        "coco-cctv",
        "--images",
        "/srv/a",
        "--gt",
        "/srv/g.json",
    ])
    .unwrap();
    let refs = dataset_refs(&a, &config, None);
    assert_eq!(refs[0], DatasetRef::Id("coco-cctv".into()));
    assert_eq!(refs[1].dir().unwrap().1, Some(PathBuf::from("/srv/g.json")));
    // An unknown dataset is a clear error before any runtime is loaded.
    let a = parse(&["x", "--dataset", "nope", "--model", "m.onnx"]).unwrap();
    let err = load_sets(&a, &config).unwrap_err();
    assert!(format!("{err:#}").contains("valid ids"), "{err:#}");
}

/// C3: a folder typed on the command line is under the folder the person stands in, a set's id is no
/// folder, and a folder of the config stays under the data root.
#[test]
fn a_typed_folder_is_under_the_current_one() {
    let base = std::env::temp_dir();
    let mut config = Config::default();
    config.benchmark.datasets = vec![DatasetRef::Id("dir:own".into())];
    let refs = |argv: &[&str]| dataset_refs(&parse(argv).unwrap(), &config, Some(&base));
    assert_eq!(refs(&["x"]), config.benchmark.datasets);
    let got = refs(&["x", "--images", "pics", "--gt", "./labels"]);
    let want = (base.join("pics"), Some(base.join("labels")), None);
    assert_eq!(got[0].dir().unwrap(), want);
    let got = refs(&["x", "--dataset", "dir:pics", "--dataset", "sample"]);
    assert_eq!(got[0].dir().unwrap().0, base.join("pics"));
    assert_eq!(got[1], DatasetRef::Id("sample".into()));
    // An absolute one stays as it is, and so does the id of its set.
    let there = format!("dir:{}", base.join("a").display());
    assert_eq!(
        refs(&["x", "--dataset", &there])[0],
        DatasetRef::Id(there.clone())
    );
}

/// A folder in the data folder is one set however it is typed: under the short name that the config and
/// the runs of the service give it.
#[test]
fn a_typed_folder_in_the_data_folder_keeps_its_short_name() {
    let root = crate::test_dirs::TempDir::new("typed-dir");
    std::fs::create_dir_all(root.join("sub")).unwrap();
    std::fs::create_dir_all(root.join("pics")).unwrap();
    let mut config = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let sub = root.join("sub");
    let of = |config: &Config, cwd: &Path, typed: &str| {
        let args = parse(&["x", "--dataset", &format!("dir:{typed}")]).unwrap();
        let set = dataset_refs(&args, config, Some(cwd)).remove(0).label();
        let args = parse(&["x", "--images", typed]).unwrap();
        let images = dataset_refs(&args, config, Some(cwd)).remove(0).label();
        assert_eq!(set, images, "{typed}");
        set
    };
    assert_eq!(of(&config, &root, "pics"), "dir:pics");
    assert_eq!(of(&config, &root, "./pics"), "dir:pics");
    assert_eq!(of(&config, &sub, "../pics"), "dir:pics");
    let deep = Path::new("sub").join("a");
    assert_eq!(of(&config, &sub, "a"), format!("dir:{}", deep.display()));
    // The data folder itself has no shorter name.
    assert_eq!(of(&config, &root, "."), format!("dir:{}", root.display()));
    // Typed as a whole path it is the set of that path.
    let whole = root.join("pics").display().to_string();
    assert_eq!(of(&config, &sub, &whole), format!("dir:{whole}"));
    // The config's own spelling wins.
    config.benchmark.datasets = vec![DatasetRef::Id(format!("dir:{whole}"))];
    assert_eq!(of(&config, &root, "pics"), format!("dir:{whole}"));
}

/// `C:pics` is under the current folder of drive C, not a folder to look for in the data folder.
#[cfg(windows)]
#[test]
fn a_folder_typed_with_its_drive_only_is_made_whole() {
    let there = typed_path(Some(Path::new(r"C:\cams")), Path::new("C:pics"));
    assert!(there.is_absolute(), "{}", there.display());
    assert!(there.ends_with("pics"));
}

fn selection_of(opts: &[(&str, bool)]) -> crate::backend::Selection {
    let options: Vec<_> = opts
        .iter()
        .map(|&(s, runnable)| crate::backend::select::DeviceOption {
            spec: *spec::parse(s).unwrap().device().unwrap(),
            label: format!("label of {s}"),
            runnable,
            reason: (!runnable).then(|| "not runnable".to_string()),
            download: None,
            after_restart: false,
        })
        .collect();
    crate::backend::Selection {
        auto: options
            .iter()
            .filter(|o| o.runnable)
            .map(|o| o.spec)
            .collect(),
        options,
        auto_measured: false,
    }
}

fn names(gpus: &[(spec::Device, String)]) -> Vec<String> {
    gpus.iter().map(|(d, _)| d.to_string()).collect()
}

/// The GTX 1070 Ti + UHD 630 machine: what a sweep would touch, and the refusal.
#[test]
fn a_sweep_over_several_gpus_needs_a_confirmation() {
    let sel = selection_of(&[
        ("ort:cuda:0", true),
        ("ort:tensorrt:0", false),
        ("openvino:gpu.0", true),
        ("ort:directml:1", true),
        ("openvino:cpu", true),
        ("ort:cpu", true),
    ]);
    let all = sweep_gpus(&sel, None);
    assert_eq!(
        names(&all),
        ["ort:cuda:0", "openvino:gpu.0", "ort:directml:1"],
        "runnable GPU-class options only"
    );
    let dev = |s: &str| *spec::parse(s).unwrap().device().unwrap();
    let one = [
        dev("openvino:cpu"),
        dev("ort:cuda:0"),
        dev("ort:tensorrt:0"),
    ];
    assert_eq!(names(&sweep_gpus(&sel, Some(&one))), ["ort:cuda:0"]);
    assert!(sweep_gpus(&sel, Some(&[])).is_empty());
    let msg = several_gpus_refusal(&all);
    assert!(msg.contains("3 GPU devices"), "{msg}");
    // The gate: one GPU device goes, two need the confirmation, which lets them through.
    assert!(gpu_gate(&all[..1], false).is_none(), "one GPU device");
    assert!(gpu_gate(&[], false).is_none());
    assert_eq!(
        gpu_gate(&all[..2], false),
        Some(several_gpus_refusal(&all[..2]))
    );
    assert!(gpu_gate(&all, true).is_none(), "confirmed");
    assert!(
        msg.contains("ort:cuda:0 (label of ort:cuda:0), openvino:gpu.0 (label of"),
        "{msg}"
    );
    assert!(msg.contains("has hung a machine"), "{msg}");
    assert!(msg.contains("--confirm-gpus") && msg.contains("benchmark.devices"));
    assert!(
        parse(&["x", "--apply", "--confirm-gpus"])
            .unwrap()
            .confirm_gpus
    );
    assert!(!parse(&["x", "--apply"]).unwrap().confirm_gpus);
}

/// RA-078: a CLI run over the service's cap is cut with a warning; `--no-image-cap` keeps all.
#[test]
fn cli_runs_are_capped_unless_told_not_to() {
    let set = |n: usize| {
        let mut s = ImageSet::sample();
        let img = s.images[0].clone();
        s.images = (0..n)
            .map(|i| {
                let mut x = img.clone();
                x.file = format!("{i}.jpg");
                x
            })
            .collect();
        s
    };
    let cap = crate::benchmark::service::MAX_IMAGES_PER_RUN;
    let (mut sets, mut warnings) = (vec![set(cap + 500)], Vec::new());
    cap_run(&mut sets, &mut warnings, cap, false);
    assert!(sets[0].images.len() <= cap);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let (mut sets, mut warnings) = (vec![set(cap + 500)], Vec::new());
    cap_run(&mut sets, &mut warnings, cap, true);
    assert_eq!(sets[0].images.len(), cap + 500);
    assert!(warnings.is_empty());
    let a = parse(&["x", "--no-image-cap"]).unwrap();
    assert!(a.no_image_cap && !parse(&["x"]).unwrap().no_image_cap);
}
