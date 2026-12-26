//! Tests of the shared Python environment ([`super`]): the scripts' events, install folders and
//! files that need no download.

use super::*;

/// Audit 2026-11 phase 9 (Q:gap-6): one rule for every tag, the training's: the marker
/// anywhere in the line, the JSON after its first one.
#[test]
fn events_parse_after_any_prefix_and_only_whole_markers() {
    let v = parse_event("50% |###| @import {\"event\":\"progress\"}  ", "import").unwrap();
    assert_eq!(v["event"], "progress");
    let v = parse_event("a@b @autolabel {\"event\":\"done\"}", "autolabel").unwrap();
    assert_eq!(v["event"], "done");
    // The first marker decides: bad JSON after it is no event.
    assert!(parse_event("@import {bad @import {}", "import").is_none());
    assert!(parse_event("x@importx {} @import", "import").is_none());
    assert!(parse_event("@import{}", "import").is_none());
    assert_eq!(
        parse_event("@train {\"event\":\"x\"}", "train").unwrap()["event"],
        "x"
    );
}

/// What a site, a file name or a trainer can hold and JSON cannot (NaN, half of a surrogate pair)
/// reaches the service as a line it reads, from every script that sends events. Python's own
/// `json.loads` takes both, so only this parser shows it.
#[test]
fn an_event_with_what_json_cannot_hold_still_parses() {
    use crate::training::progress::test_python;
    let Some(python) = test_python::python3("events with odd values") else {
        return;
    };
    let code = r#"
import sys
ns = {"__name__": "under_test"}
exec(compile(sys.stdin.read(), "script.py", "exec"), ns)
ns["event"]("fetched", file="video.mp4", duration=float("nan"), title="cat \ud83d", uploader="\ud83d\ude00")
"#;
    for (tag, script) in [
        ("import", include_str!("../../../scripts/import_footage.py")),
        ("autolabel", include_str!("../../../scripts/autolabel.py")),
        ("train", include_str!("../../../scripts/train_model.py")),
    ] {
        let out = test_python::run(python, &["-I", "-c", code], script);
        let text = String::from_utf8_lossy(&out.stdout);
        let events: Vec<_> = text.lines().filter_map(|l| parse_event(l, tag)).collect();
        assert_eq!(
            events,
            [serde_json::json!({
                "event": "fetched", "file": "video.mp4", "duration": null,
                "title": "cat \u{fffd}", "uploader": "\u{1f600}"
            })],
            "{tag}: {text}"
        );
    }
}

#[test]
fn events_parse_by_tag() {
    let v = parse_event("@import {\"event\":\"frame\",\"t\":1.5}", "import").unwrap();
    assert_eq!(v["event"], "frame");
    assert!(parse_event("@import {broken", "import").is_none());
    assert!(parse_event("@train {\"event\":\"x\"}", "import").is_none());
    assert!(parse_event("[import] hello", "import").is_none());
    assert!(parse_event("@importx {}", "import").is_none());
    assert!(
        gpu_failure(
            &[
                "x".into(),
                "RuntimeError: MPS backend out of memory (MPS)".into()
            ],
            "autolabel",
            false
        )
        .unwrap()
        .contains("--gdino tiny")
    );
    // QA-102: cuBLAS's allocation failure is a GPU out of memory here as in training.
    assert!(
        gpu_failure(
            &[
                "RuntimeError: CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling \
                   `cublasCreate(handle)`"
                    .into()
            ],
            "autolabel",
            false
        )
        .is_some_and(|m| m.contains("--gdino tiny"))
    );
    // A SAM 3 run refuses --gdino, so the hint must not offer it.
    let sam3 = gpu_failure(&["CUDA out of memory".into()], "autolabel", true).unwrap();
    assert!(!sam3.contains("--gdino"), "{sam3}");
    assert!(sam3.contains("--no-siglip"), "{sam3}");
    assert!(
        gpu_failure(&["CUDA out of memory".into()], "overlaps", false)
            .unwrap()
            .contains("keeps the finished pairs")
    );
    // The host out of memory too (Windows commit): not the GPU's fault.
    assert_eq!(
        gpu_failure(
            &[
                "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU \
                     0 has a total capacity of 8.00 GiB of which 6.17 GiB is free."
                    .into(),
                "RuntimeError: [enforce fail at alloc_cpu.cpp:117] data. DefaultCPUAllocator: \
                     not enough memory: you tried to allocate 262144 bytes."
                    .into(),
            ],
            "autolabel",
            false
        ),
        None
    );
    assert_eq!(task_name("autolabel"), "auto-label");
    assert_eq!(task_name("overlaps"), "overlap check");
    assert_eq!(task_name("import"), "import");
}

#[test]
fn install_dirs_have_no_colons() {
    let root = Path::new("/d");
    let p = TrainPaths::new(root, root.join("models"));
    let g = catalog::autolabel_weights("mm-gdino-tiny").unwrap();
    assert_eq!(
        weights_dir(&p, g),
        root.join("tools/train-weights/mm-gdino-tiny")
    );
    let rf = catalog::base_weights(catalog::TrainFamily::Rfdetr, "large").unwrap();
    assert_eq!(
        weights_dir(&p, rf),
        root.join("tools/train-weights/rfdetr-large")
    );
    let m = catalog::import_dataset("meva-sample").unwrap();
    assert_eq!(dataset_dir(root, m), root.join("train-data/meva-sample"));
}

#[test]
fn files_on_disk_at_their_pinned_size_are_not_a_download() {
    let part = |name: &'static str| catalog::Part {
        url: "https://example.invalid/x",
        sha256: "00",
        size: 4,
        file_name: name,
        archive: None,
        layout: catalog::Layout::File,
    };
    let parts: &'static [catalog::Part] = Box::leak(vec![part("a"), part("b")].into_boxed_slice());
    let res: &'static Resource = Box::leak(Box::new(Resource {
        id: "autolabel:adopt-test",
        kind: catalog::ResourceKind::ExportModel,
        version: "1",
        platform: None,
        parts,
        dest: catalog::TRAIN_WEIGHTS_DEST,
        provides: catalog::Provides::Tool { name: "adopt-test" },
        title: "fixture",
        description: "fixture",
        license: "MIT",
    }));
    let dir = std::env::temp_dir().join(format!("bop-pyenv-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    let list = vec![(res, dir.clone())];
    assert_eq!(missing_bytes(&list), 8, "nothing on disk");
    std::fs::write(dir.join("a"), b"1234").unwrap();
    std::fs::write(dir.join("b"), b"123").unwrap();
    assert_eq!(missing_bytes(&list), 8, "a short file is not there");
    std::fs::write(dir.join("b"), b"1234").unwrap();
    assert_eq!(missing_bytes(&list), 0, "adopted by hash, no network");
    let _ = std::fs::remove_dir_all(&dir);
}
