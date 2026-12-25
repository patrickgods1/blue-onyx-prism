//! Tests of Home ([`super`]): whose OpenVINO runs, and what it says of collecting.

use super::*;

use crate::server::test_util::*;

/// Ours counts as ours in every spelling of its path, also when its file is gone.
#[test]
fn a_damaged_openvino_of_ours_is_not_another_one() {
    let dir = crate::test_dirs::TempDir::new("home-openvino");
    let (root, elsewhere) = (dir.join("data"), dir.join("elsewhere"));
    for folder in [root.join("openvino"), elsewhere.clone()] {
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("lib"), b"").unwrap();
    }
    let linked = dir.join("linked");
    crate::test_dirs::link_dir(&root, &linked);
    let cpu = ["CPU".to_string()];
    let runs = |lib: &std::path::Path| another_openvino_runs(&cpu, Some(lib), &root);
    assert!(!runs(&root.join("openvino/lib")));
    assert!(!runs(&linked.join("openvino/lib")), "the same folder");
    assert!(!runs(&root.join("openvino/gone")));
    assert!(runs(&elsewhere.join("lib")));
    assert!(another_openvino_runs(&cpu, None, &root));
    assert!(!another_openvino_runs(&[], Some(&elsewhere), &root));
}

/// Home and Stats rank their rows by the benchmark (`data-best` = the model's place in the
/// cross-model ranking; `/v1/stats` `best`), unbenchmarked models without one (after the
/// ranked ones, in config order).
/// Home suggests collecting while it is off; on a machine that cannot train it says so there.
#[tokio::test]
async fn home_says_that_this_machine_cannot_train_before_you_collect() {
    use crate::backend::detect::HardwareInfo;
    use crate::training::capability::{capability, host_for_tests};
    let none = capability(&HardwareInfo::new("windows", "x86_64", vec![]), None);
    let home = async |state: &Arc<AppState>, cap| {
        let b = welcome_page(state, cap).into_body();
        let b = axum::body::to_bytes(b, usize::MAX).await.unwrap();
        String::from_utf8(b.to_vec()).unwrap()
    };
    let off = test_state_with(|c| c.collect.enabled = false);
    let html = home(&off, &none).await;
    assert!(html.contains("Turn on collecting"), "{html}");
    assert_eq!(html.matches("cannot train a model").count(), 1, "{html}");
    let trains = host_for_tests();
    assert!(!home(&off, &trains).await.contains("cannot train"));
    let on = test_state_with(|c| c.collect.enabled = true);
    assert!(!home(&on, &none).await.contains("cannot train"));
}
