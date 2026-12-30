//! Tests of the resource rows ([`super`]): their states, pending updates, what may be removed and
//! the notes.

use super::*;

fn row(id: &'static str, group: &'static str, state: &'static str) -> ResourceRow {
    let any = catalog::all().next().unwrap();
    ResourceRow {
        id,
        title: id,
        description: "",
        kind: "model",
        group,
        version: "1",
        license: "MIT",
        size: 1,
        size_text: "1 B".into(),
        state: RowState::ALL
            .into_iter()
            .find(|s| s.as_str() == state)
            .unwrap(),
        state_text: state.into(),
        target: String::new(),
        ..ResourceRow::base(any, &Config::default())
    }
}

/// The states serialize as the page and its JS spell them (QA-129), and the busy ones are
/// those of a download or an export in progress.
#[test]
fn row_states_serialize_as_before() {
    let spelled = [
        "installed",
        "downloading",
        "queued",
        "verifying",
        "extracting",
        "failed",
        "needed",
        "needs-export",
        "optional",
        "available",
        "unavailable",
        "exporting",
    ];
    for (s, want) in RowState::ALL.into_iter().zip(spelled) {
        assert_eq!(serde_json::to_value(s).unwrap(), want);
        assert_eq!(s.as_str(), want);
        assert_eq!(s.to_string(), want);
        assert!(s == want);
    }
    let busy: Vec<&str> = RowState::ALL
        .into_iter()
        .filter(|s| s.is_busy())
        .map(RowState::as_str)
        .collect();
    assert_eq!(
        busy,
        [
            "downloading",
            "queued",
            "verifying",
            "extracting",
            "exporting"
        ]
    );
}

/// The download state from the manager's status and the disk: a failed update shows (the
/// installed one still works), a failed download of what is installed does not.
#[test]
fn download_state_orders_the_manager_then_the_disk() {
    let busy = State::Downloading {
        bytes: 50,
        total: 100,
    };
    assert_eq!(
        download_state(Some(&busy), true, false, true, true),
        (RowState::Downloading, Some(50), None, None)
    );
    let failed = State::Failed {
        error: "boom".into(),
        retry_at: None,
        attempts: 1,
    };
    assert_eq!(
        download_state(Some(&failed), false, false, false, false),
        (RowState::Failed, None, Some("boom".into()), None)
    );
    assert_eq!(
        download_state(Some(&failed), true, true, false, false).0,
        RowState::Failed
    );
    assert_eq!(
        download_state(Some(&failed), true, false, false, false).0,
        RowState::Installed
    );
    assert_eq!(
        download_state(None, false, false, true, true).0,
        RowState::Needed
    );
    assert_eq!(
        download_state(None, false, false, false, true).0,
        RowState::Optional
    );
    assert_eq!(
        download_state(None, false, false, false, false).0,
        RowState::Available
    );
}

/// RA resources-11: a staged update is reported with its size: beside an install as an
/// earlier download (Remove deletes both), alone as waiting for an install that is gone; the
/// catalog's version already named by the installed text adds nothing.
#[test]
fn a_pending_update_is_reported_with_its_size() {
    let p = (PathBuf::from("rt/.cpu.pending"), 3_000_000);
    let alone = with_pending("available".into(), Some(&p), false, false);
    assert!(
        alone.starts_with("available; a downloaded update (3"),
        "{alone}"
    );
    assert!(
        alone.contains("install that is gone; Delete files… deletes it"),
        "{alone}"
    );
    let beside = with_pending("installed".into(), Some(&p), true, false);
    assert!(beside.contains("earlier downloaded update"), "{beside}");
    assert!(beside.contains(".cpu.pending"), "{beside}");
    assert_eq!(
        with_pending("installed x".into(), Some(&p), true, true),
        "installed x"
    );
    assert_eq!(
        with_pending("available".into(), None, false, false),
        "available"
    );
}

/// A repair that waits beside a damaged runtime is put in place by the next start, so its row
/// does not offer to delete it. An elevated server never does that: there it can be deleted.
#[test]
fn a_waiting_repair_is_not_offered_for_deletion() {
    use crate::backend::load_guard::{Class, Elevation, with_test_policy};
    let root = crate::test_dirs::TempDir::new("status-repair");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let here = Platform::current();
    let res = catalog::openvino_runtime(here.os, here.arch).unwrap();
    let target = target_dir(&c, res);
    // The damaged copy lacks the file it lists.
    for (dir, whole) in [
        (target.clone(), false),
        (manager::pending_dir(&target).unwrap(), true),
    ] {
        std::fs::create_dir_all(&dir).unwrap();
        let m = manager::Manifest {
            id: res.id.into(),
            version: res.version.into(),
            sha256: Vec::new(),
            files: vec!["lib".into()],
        };
        let text = serde_json::to_vec(&m).unwrap();
        std::fs::write(dir.join(manager::MANIFEST_FILE), text).unwrap();
        if whole {
            std::fs::write(dir.join("lib"), b"new").unwrap();
        }
    }
    let row = || rows(None, &c).into_iter().find(|r| r.id == res.id).unwrap();
    let r = row();
    assert!(r.state_text.contains("restart the service"), "{r:?}");
    assert!(!r.removable && r.remove_blocked.is_some(), "{r:?}");
    let command = "blue-onyx-prism";
    with_test_policy(
        command,
        Class::LoadsRuntime,
        Elevation::Administrator,
        || {
            let r = row();
            assert!(!r.state_text.contains("restart the service"), "{r:?}");
            assert!(r.state_text.contains("damaged copy"), "{r:?}");
            let once = "once without administrator rights to use it";
            assert!(r.state_text.contains(once), "{r:?}");
            assert!(r.removable, "{r:?}");
        },
    );
}

/// `pending_update`: only a runtime's `.pending` whose manifest names it, with its size.
#[test]
fn pending_update_is_ours_only() {
    let root = crate::test_dirs::TempDir::new("status-pend");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let res = catalog::all()
        .find(|r| r.kind == ResourceKind::OpenVinoRuntime)
        .unwrap();
    let pending = manager::pending_dir(&target_dir(&c, res)).unwrap();
    std::fs::create_dir_all(&pending).unwrap();
    std::fs::write(pending.join("lib.bin"), vec![0u8; 5000]).unwrap();
    assert_eq!(pending_update(res, &c), None, "no manifest: not ours");
    let m = manager::Manifest {
        id: res.id.into(),
        version: "9".into(),
        sha256: Vec::new(),
        files: vec!["lib.bin".into()],
    };
    std::fs::write(
        pending.join(manager::MANIFEST_FILE),
        serde_json::to_vec(&m).unwrap(),
    )
    .unwrap();
    let (p, bytes) = pending_update(res, &c).unwrap();
    assert_eq!(p, pending);
    assert!(bytes >= 5000, "{bytes}");
    assert!(ours(res, &c), "a pending of ours makes it ours to remove");
    let model = catalog::model("dfine-m").unwrap();
    assert_eq!(pending_update(model, &c), None);
}

/// QA-025: Remove deletes a runtime's whole folder, so only a folder that is our install
/// alone is ours; one that also holds the user's files, or whose manifest says the install
/// was merged into it, is left for the user, with a reason that says so.
#[test]
fn a_merged_install_is_not_ours_to_remove() {
    let root = crate::test_dirs::TempDir::new("status-merged");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    let res = catalog::all()
        .find(|r| r.kind == ResourceKind::OpenVinoRuntime)
        .unwrap();
    let dir = target_dir(&c, res);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("lib.bin"), b"ours").unwrap();
    let manifest = |merged: bool| {
        let mut v = serde_json::to_value(manager::Manifest {
            id: res.id.into(),
            version: "9".into(),
            sha256: Vec::new(),
            files: vec!["lib.bin".into()],
        })
        .unwrap();
        if merged {
            v["merged"] = true.into();
        }
        std::fs::write(
            dir.join(manager::MANIFEST_FILE),
            serde_json::to_vec(&v).unwrap(),
        )
        .unwrap();
    };
    manifest(false);
    assert!(ours(res, &c));
    assert_eq!(remove_blocked(None, res, &c, None), None);
    manifest(true);
    assert!(!ours(res, &c), "merged into a folder that was there");
    manifest(false);
    std::fs::write(dir.join("keep.txt"), b"mine").unwrap();
    assert!(!ours(res, &c), "the user's file beside ours");
    let why = remove_blocked(None, res, &c, None).unwrap();
    assert!(why.contains("did not install"), "{why}");
    // A pending update beside it does not make the user's folder ours to remove.
    let pending = manager::pending_dir(&dir).unwrap();
    std::fs::create_dir_all(&pending).unwrap();
    std::fs::write(pending.join("lib.bin"), b"v2").unwrap();
    std::fs::copy(
        dir.join(manager::MANIFEST_FILE),
        pending.join(manager::MANIFEST_FILE),
    )
    .unwrap();
    assert!(pending_update(res, &c).is_some());
    assert!(!ours(res, &c));
}

/// Why the row of `id` cannot be removed on a server with `config` that has loaded OpenVINO and the ONNX
/// Runtime flavor `ort`.
fn why_kept(config: &Config, ort: Option<Flavor>, id: &str) -> String {
    let ctx = ResourcesCtx {
        provisioner: Arc::new(Provisioner::new()),
        provision: Arc::new(Provision::none(config)),
        openvino_loaded: true,
        ort_loaded: ort,
    };
    let row = rows(Some(&ctx), config).into_iter().find(|r| r.id == id);
    row.unwrap().remove_blocked.unwrap()
}

/// The OpenVINO in use is the user's own (here by the variable): the row does not say to delete our folder,
/// where there is none. It does for ours.
#[test]
fn only_our_loaded_openvino_is_deleted_by_hand() {
    const VAR: &str = "OPENVINO_INSTALL_DIR";
    let root = crate::test_dirs::TempDir::new("status-loaded");
    if !crate::test_dirs::in_own_process_with(
        "resources::status::tests::only_our_loaded_openvino_is_deleted_by_hand",
        &[(VAR, &root.join("openvino"))],
    ) {
        return;
    }
    let loaded = PathBuf::from(std::env::var_os(VAR).unwrap());
    crate::test_dirs::put_openvino(&loaded);
    let here = Platform::current();
    let res = catalog::openvino_runtime(here.os, here.arch).unwrap();
    let m = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: Vec::new(),
        files: Vec::new(),
    };
    let text = serde_json::to_vec(&m).unwrap();
    std::fs::write(loaded.join(manager::MANIFEST_FILE), &text).unwrap();
    let other = crate::test_dirs::TempDir::new("status-not-loaded");
    let why = |root: &Path| {
        let config = Config {
            download_dir: Some(root.to_path_buf()),
            ..Default::default()
        };
        why_kept(&config, None, res.id)
    };
    let by_hand = |dir: &Path| format!("delete the folder {}", dir.display());
    let ours = why(loaded.parent().unwrap());
    assert!(ours.contains(&by_hand(&loaded)), "{ours}");
    let theirs = why(&other);
    assert!(theirs.contains("user-managed"), "{theirs}");
    assert!(!theirs.contains("delete the folder"), "{theirs}");
    // Ours beside it, which a restart of the server marked in use: Remove would refuse it.
    let beside = other.join("openvino");
    std::fs::create_dir_all(&beside).unwrap();
    std::fs::write(beside.join(manager::MANIFEST_FILE), &text).unwrap();
    manager::before_load(&beside);
    let marked = why(&other);
    assert!(marked.contains(&by_hand(&beside)), "{marked}");
}

/// The same for an ONNX Runtime in the user's `onnxruntime_dir`.
#[cfg(feature = "onnxruntime")]
#[test]
fn a_loaded_onnxruntime_of_the_users_is_not_ours_to_delete() {
    if !crate::test_dirs::in_own_process(
        "resources::status::tests::a_loaded_onnxruntime_of_the_users_is_not_ours_to_delete",
    ) {
        return;
    }
    let root = crate::test_dirs::TempDir::new("status-own-ort");
    let own = root.join("own");
    crate::test_dirs::put_onnxruntime(&own);
    let lib = crate::backend::libs::find_ort_library_in(&own).unwrap();
    crate::backend::ort::hold_for_test(&lib);
    let config = Config {
        download_dir: Some(root.join("data")),
        onnxruntime_dir: Some(own),
        ..Default::default()
    };
    let why = why_kept(&config, Some(Flavor::Cpu), Flavor::Cpu.resource_id());
    assert!(why.contains("user-managed"), "{why}");
}

/// The "update available" tail: an update blocks nobody and says when it is used.
#[test]
fn update_note_says_when_the_update_is_used() {
    let ov = catalog::openvino_runtime("windows", "x86_64").unwrap();
    let model = catalog::model("IPcam-general.onnx").unwrap();
    let need = |r: &'static Resource, blocking: &[&str], after_restart: bool| resolve::Need {
        resource: r,
        reason: "x".into(),
        blocking_models: blocking.iter().map(|s| s.to_string()).collect(),
        device: None,
        after_restart,
        update_from: Some("old".into()),
        unusable: None,
        model_dir: None,
    };
    assert_eq!(
        update_note(ov, Some(&need(ov, &[], true)), false),
        "; used at the next start"
    );
    assert_eq!(update_note(ov, None, true), "; used at the next start");
    assert_eq!(update_note(ov, None, false), "");
    assert_eq!(
        update_note(model, Some(&need(model, &[], true)), false),
        "; used the next time the model loads"
    );
    // An ONNX Runtime flavor a model waits for (the CUDA build without its GPU's kernels).
    assert_eq!(
        update_note(ov, Some(&need(ov, &["a"], true)), true),
        "; needed by a, used at the next start"
    );
    assert_eq!(
        update_note(ov, Some(&need(ov, &["a"], false)), false),
        "; needed by a"
    );
    // The installed build cannot run the device: the card says why first.
    let mut cannot = need(ov, &["a"], true);
    cannot.unusable = Some("no kernels for 6.1".into());
    assert_eq!(
        update_note(ov, Some(&cannot), false),
        "; cannot run here: no kernels for 6.1; needed by a, used at the next start"
    );
}

#[test]
fn groups_open_only_with_rows_that_need_attention() {
    let mut busy = row("d", "models-rt-detr", "downloading");
    busy.busy = true;
    let mut update = row("u", "models-d-fine", "installed");
    update.update_available = Some("2");
    let rows = vec![
        row("a", "models-yolov5", "available"),
        row("b", "models-yolov5", "available"),
        row("rt", "runtimes", "needed"),
        busy,
        update,
        row("f", "bench-images", "failed"),
        row("x", EXPORT_GROUP, "available"),
    ];
    let g = grouped(rows, Some("toolchain once".into()));
    let by = |k: &str| g.iter().find(|g| g.key == k).unwrap();
    assert!(!by("models-yolov5").open);
    assert_eq!(by("models-yolov5").summary, "2 resources");
    assert!(by("runtimes").open);
    assert_eq!(by("runtimes").summary, "1 resource \u{b7} 1 needed");
    assert!(by("models-rt-detr").open);
    assert_eq!(
        by("models-rt-detr").summary,
        "1 resource \u{b7} 1 in progress"
    );
    assert!(by("models-d-fine").open);
    assert_eq!(
        by("models-d-fine").summary,
        "1 resource \u{b7} 1 installed \u{b7} 1 update"
    );
    assert!(by("bench-images").open);
    assert_eq!(by("bench-images").summary, "1 resource \u{b7} 1 failed");
    // The toolchain line goes to the export group only.
    assert!(!by(EXPORT_GROUP).open);
    assert_eq!(by(EXPORT_GROUP).note.as_deref(), Some("toolchain once"));
    assert!(by("runtimes").note.is_none());
    // Empty groups are dropped, the display order kept.
    let keys: Vec<_> = g.iter().map(|g| g.key).collect();
    assert_eq!(
        keys,
        [
            "runtimes",
            "models-yolov5",
            "models-rt-detr",
            "models-d-fine",
            EXPORT_GROUP,
            "bench-images"
        ]
    );
}

#[test]
fn export_note_states_the_toolchain_cost_once() {
    let t = export_note_text(false, Some("~375 MB download, ~1.3 GB on disk"));
    assert!(
        t.contains("once (~375 MB download, ~1.3 GB on disk)"),
        "{t}"
    );
    assert!(export_note_text(false, None).contains("once (large)"));
    assert!(export_note_text(true, None).starts_with("Export toolchain installed"));
}

/// N1: while an export or a training runs, in any process, neither the toolchain nor an exported model
/// is offered for deletion, and the row says why.
#[test]
fn a_held_tool_lock_blocks_the_toolchain_and_the_exports() {
    let here = Platform::current();
    if export::unsupported_reason(here.os, here.arch).is_some() {
        return;
    }
    let root = crate::test_dirs::TempDir::new("status-tool-locks");
    let c = Config {
        download_dir: Some(root.to_path_buf()),
        ..Default::default()
    };
    // Of yolo26s only the weights are left.
    for f in [
        "tools/uv/uv",
        "models/yolo26n.onnx",
        "models/yolo26n.yaml",
        "tools/export-weights/yolo26s/w.pt",
    ] {
        let f = root.join(f);
        std::fs::create_dir_all(f.parent().unwrap()).unwrap();
        std::fs::write(f, b"x").unwrap();
    }
    let (dir, res) = (
        root.join("models"),
        catalog::export_model("yolo26n").unwrap(),
    );
    let m = manager::Manifest {
        id: res.id.into(),
        version: res.version.into(),
        sha256: vec![manager::sha256_hex(b"x"); 2],
        files: vec!["yolo26n.onnx".into(), "yolo26n.yaml".into()],
    };
    manager::write_manifest(&manager::manifest_path(res, &dir), &m, &dir).unwrap();
    let of = |id: &str| rows(None, &c).into_iter().find(|r| r.id == id).unwrap();
    for name in [".train.lock", ".model-export.lock"] {
        let lock = std::fs::File::create(root.join("tools").join(name)).unwrap();
        lock.lock().unwrap();
        for id in ["tool:uv", "model:yolo26n"] {
            let r = of(id);
            assert!(!r.removable, "{r:?}");
            assert!(r.remove_blocked.unwrap().contains("Train area"));
        }
        let left = of("model:yolo26s").state_text;
        assert!(left.ends_with("on disk"), "no button to name: {left}");
        lock.unlock().unwrap();
        for id in ["tool:uv", "model:yolo26n"] {
            let r = of(id);
            assert!(r.removable, "{r:?}");
        }
        let left = of("model:yolo26s").state_text;
        assert!(left.ends_with("(Delete files… deletes them)"), "{left}");
    }
}
