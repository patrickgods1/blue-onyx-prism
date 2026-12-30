//! Tests of the `ort`-free rules of the ONNX Runtime backend ([`super`]): dependency reasons,
//! environment switches, dimension overrides and the CPU thread budget.

use super::*;
use crate::backend::device::DEFAULT_IMAGE_SHAPE;
use crate::model::PortElem;

fn port(name: &str, shape: &[i64], elem: PortElem) -> PortSpec {
    PortSpec {
        name: name.into(),
        shape: shape.to_vec(),
        elem,
    }
}

fn syms(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn fixed_shapes() {
    assert_eq!(
        fixed_shape(&[-1, 3, -1, -1], &DEFAULT_IMAGE_SHAPE),
        vec![1, 3, 640, 640]
    );
    assert_eq!(
        fixed_shape(&[1, 3, 480, 640], &DEFAULT_IMAGE_SHAPE),
        vec![1, 3, 480, 640]
    );
    assert_eq!(
        fixed_shape(&[-1, 2], &DEFAULT_TARGET_SIZES_SHAPE),
        vec![1, 2]
    );
}

#[test]
fn overrides_for_named_dynamic_dims() {
    // RT-DETR style: batch "N" shared by both inputs, image H/W named.
    let inputs = [
        port("images", &[-1, 3, -1, -1], PortElem::F32),
        port("orig_target_sizes", &[-1, 2], PortElem::I64),
    ];
    let s = [syms(&["N", "", "H", "W"]), syms(&["N", ""])];
    assert_eq!(
        dimension_overrides(&inputs, &s, 0, Some(1), &DEFAULT_IMAGE_SHAPE),
        vec![
            ("N".to_string(), 1),
            ("H".to_string(), 640),
            ("W".to_string(), 640)
        ]
    );
    // Static model: nothing to do.
    let st = [port("images", &[1, 3, 640, 640], PortElem::F32)];
    assert!(
        dimension_overrides(
            &st,
            &[syms(&["", "", "", ""])],
            0,
            None,
            &DEFAULT_IMAGE_SHAPE
        )
        .is_empty()
    );
    // Unnamed dynamic dims cannot be overridden.
    let un = [port("images", &[-1, 3, -1, -1], PortElem::F32)];
    assert!(
        dimension_overrides(
            &un,
            &[syms(&["", "", "", ""])],
            0,
            None,
            &DEFAULT_IMAGE_SHAPE
        )
        .is_empty()
    );
    // One symbol for H and the channel count would need 3 and 640: left dynamic.
    let bad = [port("images", &[1, -1, -1, 640], PortElem::F32)];
    assert!(
        dimension_overrides(
            &bad,
            &[syms(&["", "d", "d", ""])],
            0,
            None,
            &DEFAULT_IMAGE_SHAPE
        )
        .is_empty()
    );
}

#[test]
fn coreml_rewrite_switch() {
    for on in [None, Some("1"), Some("true"), Some(""), Some("yes")] {
        assert!(coreml_rewrite_enabled(on), "{on:?}");
    }
    for off in ["0", "false", "OFF", " no "] {
        assert!(!coreml_rewrite_enabled(Some(off)), "{off}");
    }
}

#[test]
fn cudnn_search_override_logs_once_and_plainly() {
    assert_eq!(conv_search_choice(Ok(None)), (ConvSearch::Heuristic, None));
    // The default named explicitly: an info line, never "HEURISTIC instead of HEURISTIC".
    let (s, note) = conv_search_choice(Ok(Some(ConvSearch::Heuristic)));
    assert_eq!(s, ConvSearch::Heuristic);
    let (warn, msg) = note.unwrap();
    assert!(!warn && msg.contains("set to the default"), "{msg}");
    assert!(!msg.contains("instead of"), "{msg}");
    for other in [ConvSearch::Exhaustive, ConvSearch::Default] {
        let (s, note) = conv_search_choice(Ok(Some(other)));
        assert_eq!(s, other);
        let (warn, msg) = note.unwrap();
        assert!(warn, "{msg}");
        assert!(
            msg.contains(&format!("={} instead of HEURISTIC", other.as_str())),
            "{msg}"
        );
    }
    let (s, note) = conv_search_choice(Err("fast".into()));
    assert_eq!(s, ConvSearch::Heuristic);
    let (warn, msg) = note.unwrap();
    assert!(warn && msg.contains("'fast'"), "{msg}");
}

#[test]
fn ort_spinning_switch() {
    for on in [Some("1"), Some("true"), Some(" ON "), Some("yes")] {
        assert!(ort_spinning_enabled(on), "{on:?}");
    }
    for off in [
        None,
        Some(""),
        Some("0"),
        Some("false"),
        Some("off"),
        Some("no"),
        Some("2"),
    ] {
        assert!(!ort_spinning_enabled(off), "{off:?}");
    }
}

/// RA-094: the CPU arena stays on unless the measurement switch turns it off.
#[test]
fn cpu_arena_switch() {
    assert_eq!(ENV_ORT_CPU_ARENA, "BOP_ORT_CPU_ARENA");
    for on in [
        None,
        Some(""),
        Some("1"),
        Some("on"),
        Some("yes"),
        Some("2"),
    ] {
        assert!(cpu_arena_enabled(on), "{on:?}");
    }
    for off in [Some("0"), Some("false"), Some(" OFF "), Some("no")] {
        assert!(!cpu_arena_enabled(off), "{off:?}");
    }
}

/// RA-086: the probe loads the CUDA runtime and cuDNN (BE-02) but only looks for TensorRT's
/// `nvinfer`, which a TensorRT session loads by path right before its provider registers.
#[test]
fn tensorrt_is_probed_by_file_and_loaded_by_its_session() {
    assert_eq!(dep_check(dep_names::CUDART), DepCheck::Load);
    assert_eq!(dep_check(dep_names::CUDNN), DepCheck::Load);
    assert_eq!(dep_check(dep_names::NVINFER), DepCheck::Exists);
    assert_eq!(session_preloads(Target::TensorRt), dep_names::NVINFER);
    for t in [Target::Cpu, Target::Cuda, Target::DirectMl, Target::CoreMl] {
        assert!(session_preloads(t).is_empty(), "{t:?}");
    }
    // What `nvidia_deps` asks its check for, and how: nvinfer only for TensorRT.
    let asked = Mutex::new(Vec::new());
    let check = |names: &[&str], _: &[&Path]| {
        asked
            .lock()
            .unwrap()
            .push((names[0].to_string(), dep_check(names)));
        names != dep_names::NVINFER
    };
    let dir = Path::new("ort-dir");
    let cuda = nvidia_deps_with(Target::Cuda, dir, None, &check);
    assert_eq!(cuda.len(), 3);
    let trt = nvidia_deps_with(Target::TensorRt, dir, None, &check);
    let nv = trt.iter().find(|d| d.label == "TensorRT 10").unwrap();
    assert!(!nv.loadable && !nv.cuda_lib);
    let asked = asked.into_inner().unwrap();
    let loaded: Vec<&str> = asked
        .iter()
        .filter(|(_, c)| *c == DepCheck::Load)
        .map(|(n, _)| n.as_str())
        .collect();
    assert!(!loaded.contains(&dep_names::NVINFER[0]), "{asked:?}");
    assert_eq!(
        asked
            .iter()
            .filter(|(n, _)| n == dep_names::NVINFER[0])
            .count(),
        1,
        "{asked:?}"
    );
    // A TensorRT install that is not there: the reason names it, nothing was loaded.
    let empty = std::env::temp_dir().join(format!("bop-no-trt-{}", uuid::Uuid::new_v4()));
    assert!(!any_present(&["bop-not-a-library.so.10"], &[&empty]));
}

#[test]
fn rtdetr_on_coreml_needs_pinned_dims() {
    let inputs = [
        port("images", &[-1, 3, 640, 640], PortElem::F32),
        port("orig_target_sizes", &[-1, 2], PortElem::I64),
    ];
    let named = [syms(&["N", "", "", ""]), syms(&["N", ""])];
    let ov = dimension_overrides(&inputs, &named, 0, Some(1), &DEFAULT_IMAGE_SHAPE);
    assert_eq!(ov, vec![("N".to_string(), 1)]);
    assert!(unpinned_dims(&inputs, &named, &ov).is_empty());
    // Named batch, pinned: runs on CoreML.
    assert_eq!(unsupported_on(Target::CoreMl, &inputs, &named, &ov), None);
    // Without the override (or with unnamed dims) the batch stays dynamic: refused.
    assert_eq!(
        unpinned_dims(&inputs, &named, &[]),
        vec!["images[0]", "orig_target_sizes[0]"]
    );
    let r = unsupported_on(Target::CoreMl, &inputs, &named, &[]).unwrap();
    assert!(r.contains("images[0], orig_target_sizes[0]"), "{r}");
    let unnamed = [syms(&["", "", "", ""]), syms(&["", ""])];
    let ov = dimension_overrides(&inputs, &unnamed, 0, Some(1), &DEFAULT_IMAGE_SHAPE);
    assert!(unsupported_on(Target::CoreMl, &inputs, &unnamed, &ov).is_some());
    // Other targets and non-RT-DETR models are never refused.
    assert_eq!(unsupported_on(Target::Cpu, &inputs, &unnamed, &[]), None);
    let yolo = [port("images", &[-1, 3, -1, -1], PortElem::F32)];
    assert_eq!(
        unsupported_on(Target::CoreMl, &yolo, &[syms(&["", "", "", ""])], &[]),
        None
    );
    // Fully static RT-DETR: nothing to pin, runs.
    let st = [
        port("images", &[1, 3, 640, 640], PortElem::F32),
        port("orig_target_sizes", &[1, 2], PortElem::I64),
    ];
    assert_eq!(unsupported_on(Target::CoreMl, &st, &[], &[]), None);
}

#[test]
fn nvidia_reasons_name_what_is_missing() {
    let dep = |label, names, loadable| Dep {
        label,
        names,
        loadable,
        cuda_lib: label != "TensorRT 10",
    };
    assert_eq!(
        missing_deps_reason(
            "CUDA",
            &[
                dep("the CUDA runtime", &["cudart64_12.dll"], true),
                dep("cuDNN 9", &["cudnn64_9.dll"], true)
            ]
        ),
        None
    );
    let r = missing_deps_reason(
        "CUDA",
        &[
            dep(
                "the CUDA runtime",
                &["libcudart.so.12", "libcudart.so.13"],
                true,
            ),
            dep("cuDNN 9", &["libcudnn.so.9"], false),
        ],
    )
    .unwrap();
    assert!(
        r.starts_with("CUDA execution provider needs cuDNN 9 (libcudnn.so.9)"),
        "{r}"
    );
    assert!(!r.contains("cudart"), "{r}");
    let r = missing_deps_reason(
        "TensorRT",
        &[
            dep("the CUDA runtime", &["a", "b"], false),
            dep("TensorRT 10", &["c"], false),
        ],
    )
    .unwrap();
    assert!(
        r.contains("the CUDA runtime (a / b) and TensorRT 10 (c)"),
        "{r}"
    );

    // Downloadable CUDA libraries: the reason says how to get them.
    let hint = cuda_download_hint("linux", "x86_64").unwrap();
    assert!(hint.contains("fetch --resource nvidia-cuda-libs"), "{hint}");
    assert!(
        hint.contains("allow_large_downloads") && hint.contains("GB"),
        "{hint}"
    );
    assert!(cuda_download_hint("macos", "aarch64").is_none());
    let r = missing_deps_reason_with(
        "CUDA",
        &[dep("cuDNN 9", &["libcudnn.so.9"], false)],
        Some(&hint),
    )
    .unwrap();
    assert!(r.ends_with(&hint), "{r}");
    // Only TensorRT missing: not fixed by the download.
    let r = missing_deps_reason_with(
        "TensorRT",
        &[dep("TensorRT 10", &["c"], false)],
        Some(&hint),
    )
    .unwrap();
    assert!(r.contains("install it"), "{r}");
}

#[test]
fn cpu_sessions_share_the_thread_budget() {
    assert_eq!(session_threads(Target::Cpu, 5, 1), 5);
    assert_eq!(session_threads(Target::Cpu, 5, 2), 2);
    assert_eq!(session_threads(Target::Cpu, 5, 4), 1);
    assert_eq!(session_threads(Target::Cpu, 1, 4), 1);
    assert_eq!(session_threads(Target::Cpu, 5, 0), 5);
    assert_eq!(session_threads(Target::Cuda, 5, 2), 5);
}
