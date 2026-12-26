//! The queue form's runs and their names, on a made-up Mac.

use super::*;
use crate::backend::detect::{HardwareInfo, apple_gpu};
use crate::test_dirs::TempDir;

/// The names of the runs `form` asks for, with `busy` queued or running.
fn names(root: &TempDir, form: &str, busy: &[&str]) -> Vec<String> {
    let mut config = Config {
        download_dir: Some(root.to_path_buf()),
        allow_large_downloads: true,
        ..Config::default()
    };
    config.training.datasets = vec![root.join("export")];
    let cap = crate::training::capability::capability(
        &HardwareInfo::new("macos", "aarch64", vec![apple_gpu("Apple M1")]),
        Some(16.0),
    );
    let busy: Vec<String> = busy.iter().map(|n| n.to_string()).collect();
    let f = crate::server::form::parse(form.as_bytes());
    let batch = plan_batch(&f, &config, &cap, &busy, "20260101-1000").unwrap();
    batch.jobs.into_iter().map(|j| j.name).collect()
}

/// A typed name is taken as it is, busy or not (the queue refuses the whole form then); a default
/// name leaves the busy ones and the form's earlier ones alone.
#[test]
fn typed_names_stay_and_default_names_step_aside() {
    let root = TempDir::new("queue-form");
    assert_eq!(
        names(&root, "model=yolo26n&seeds=3&name=foo", &["foo-s1"]),
        ["foo", "foo-s1", "foo-s2"]
    );
    let base = "custom-yolo26n-20260101-1000";
    assert_eq!(names(&root, "model=yolo26n", &[]), [base]);
    let taken = base.to_uppercase();
    assert_eq!(
        names(&root, "model=yolo26n&seeds=2", &[taken.as_str()]),
        [format!("{base}-2"), format!("{base}-s1")]
    );
    // The same model ticked twice.
    assert_eq!(
        names(&root, "model=yolo26n&model=yolo26n", &[]),
        [base.to_string(), format!("{base}-2")]
    );
    // N125: a class file of the name alone, without a model.
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models").join(format!("{base}.yaml")), b"mine").unwrap();
    assert_eq!(names(&root, "model=yolo26n", &[]), [format!("{base}-2")]);
}
