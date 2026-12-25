//! Tests of the resource catalog ([`super`]): lookups, sizes, the CUDA pins and the OpenVINO
//! version the by-hand export instructions name.

use super::*;

/// The by-hand export instructions (docs/guides/models.md "Exporting models", the release archive's
/// `scripts/requirements-export.txt`) name the OpenVINO the service loads, and no other.
#[test]
fn by_hand_export_instructions_pin_the_service_openvino() {
    let want = format!("openvino=={OPENVINO_VERSION}");
    for rel in ["docs/guides/models.md", "scripts/requirements-export.txt"] {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let pins: Vec<&str> = text
            .match_indices("openvino==")
            .map(|(at, _)| {
                let rest = text.get(at..).unwrap_or_default();
                let end = rest
                    .find(|c: char| c.is_whitespace() || c == '`' || c == '"')
                    .unwrap_or(rest.len());
                rest.get(..end).unwrap_or_default()
            })
            .collect();
        assert!(!pins.is_empty(), "{rel} names no openvino== pin");
        assert!(
            pins.iter().all(|p| *p == want),
            "{rel}: {pins:?}, want {want}"
        );
    }
}

#[test]
fn strip_prefix_ci_is_char_boundary_safe() {
    assert_eq!(strip_prefix_ci("MODEL:x", "model:"), Some("x"));
    assert_eq!(strip_prefix_ci("abcdeé", "abcdef"), None);
    assert_eq!(strip_prefix_ci("abcdé", "abcdef"), None);
    assert_eq!(strip_prefix_ci("é", "ab"), None);
    assert_eq!(strip_prefix_ci("ab", "abc"), None);
}

#[test]
fn ort_cuda_compute_capabilities() {
    let archs = |os: &str, v: &str| ort_cuda_archs(os, CudaLane::Cuda12, v).unwrap();
    assert!(ort_cuda_archs("macos", CudaLane::Cuda12, "1.31.0").is_none());
    assert!(ort_cuda_archs("windows", CudaLane::Cuda12, "1.30.0").is_none());
    assert_eq!(
        ort_cuda_catalog_archs("windows"),
        Some(archs("windows", ONNXRUNTIME_CUDA_VERSION))
    );
    let runs = |a: &CudaArchs, v: &[(u32, u32)]| -> Vec<bool> {
        v.iter().map(|&(m, n)| a.runs_on(cc(m, n))).collect()
    };
    let probe = [
        (5, 2),
        (6, 0),
        (6, 1),
        (7, 0),
        (7, 2),
        (7, 5),
        (8, 0),
        (8, 6),
        (8, 7),
        (8, 9),
        (9, 0),
        (10, 0),
        (12, 0),
    ];
    // 1.24.4: Windows from Turing with PTX for Hopper and up; Linux from Pascal.
    let win_old = archs("windows", "1.24.4");
    assert_eq!(win_old.min(), Some(cc(7, 5)));
    assert_eq!(
        runs(win_old, &probe),
        [
            false, false, false, false, false, true, false, true, true, true, true, true, true
        ]
    );
    assert_eq!(win_old.describe(), "7.5, 8.6, 8.9 (PTX 9.0)");
    let linux_old = archs("linux", "1.24.4");
    assert_eq!(linux_old.min(), Some(cc(6, 0)));
    assert_eq!(
        runs(linux_old, &probe),
        [
            false, true, true, true, true, true, true, true, true, true, true, true, true
        ]
    );
    // 1.31.0: Pascal is back on Windows; no PTX anywhere, so the gaps are real.
    let win = archs("windows", "1.31.0");
    assert_eq!(win.min(), Some(cc(6, 1)));
    assert_eq!(
        runs(win, &probe),
        [
            false, false, true, false, false, true, false, true, true, true, false, false, true
        ]
    );
    assert_eq!(win.describe(), "6.1, 7.5, 8.6, 8.9, 12.0");
    let linux = archs("linux", "1.31.0");
    assert_eq!(linux.min(), Some(cc(6, 0)));
    assert_eq!(
        runs(linux, &probe),
        [
            false, true, true, true, true, true, true, true, true, true, true, false, true
        ]
    );
    // 1.31.1: the same GPU code as 1.31.0 on both OSes.
    assert_eq!(archs("windows", "1.31.1"), win);
    assert_eq!(archs("linux", "1.31.1"), linux);
    // 1.32.0: the same lists again (fewer, larger fatbinaries; sm_61 / sm_60 kept).
    assert_eq!(archs("windows", "1.32.0"), win);
    assert_eq!(archs("linux", "1.32.0"), linux);
    assert!(TENSORRT_MIN_CC > cc(6, 1) && TENSORRT_MIN_CC <= cc(7, 5));
}

/// cuDNN 9.11 removed the Maxwell/Pascal/Volta kernels: while the catalog's CUDA 12 build
/// targets GPUs below Turing, the cuDNN pin must stay below 9.11 (and be the one shipped).
#[test]
fn cudnn_pin_keeps_pascal_while_the_cuda12_lane_has_pascal_kernels() {
    let parse = |v: &str| -> (u32, u32) {
        let mut it = v.split('.').map(|n| n.parse::<u32>().unwrap());
        (it.next().unwrap(), it.next().unwrap())
    };
    assert!(CUDA_LIBS_VERSION.ends_with(&format!("+cudnn-{CUDNN_VERSION}")));
    for r in CUDA_LIBS {
        let cudnn: Vec<&Part> = r
            .parts
            .iter()
            .filter(|p| p.file_name.starts_with("nvidia_cudnn_cu12-"))
            .collect();
        assert_eq!(cudnn.len(), 1, "{}", r.id);
        assert!(
            cudnn[0]
                .file_name
                .starts_with(&format!("nvidia_cudnn_cu12-{CUDNN_VERSION}-")),
            "{}",
            cudnn[0].file_name
        );
    }
    let pre_turing = ORT_CUDA_BUILDS.iter().any(|b| {
        b.lane == CudaLane::Cuda12
            && b.version == ONNXRUNTIME_CUDA_VERSION
            && b.archs.sass.iter().any(|a| *a < cc(7, 5))
    });
    assert!(pre_turing, "the CUDA 12 lane is expected to cover Pascal");
    assert!(
        parse(CUDNN_VERSION) < (9, 11),
        "cuDNN {CUDNN_VERSION} has no Pascal kernels"
    );
}

#[test]
fn wheel_names_and_model_lookup() {
    assert_eq!(
        CUDA_LIBS[0].parts[0].file_name,
        "nvidia_cuda_runtime_cu12-12.8.90-py3-none-win_amd64.whl"
    );
    assert_eq!(
        model("ipcam-general.ONNX").unwrap().id,
        "model:IPcam-general"
    );
    assert_eq!(model("RT-DETRV2-S").unwrap().id, "model:rt-detrv2-s");
    let rf = model("rfdetr-base.onnx").unwrap();
    assert_eq!(rf.parts.len(), 1);
    assert_eq!(rf.parts[0].file_name, "rfdetr-base.onnx");
    assert_eq!(
        rf.parts[0].url,
        "https://huggingface.co/onnx-community/rfdetr_base-ONNX/resolve/\
             7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f/onnx/model.onnx"
    );
    assert_eq!(rf.version, "7b18fa82ba7b1d6bc9446518cf2cc1d991097a3f");
    assert!(model("yolo26s").is_none());
    assert_eq!(
        find("MODEL:ipcam-dark", "linux", "x86_64").unwrap().id,
        "model:IPcam-dark"
    );
    let cuda = find("onnxruntime-cuda", "windows", "x86_64").unwrap();
    assert_eq!(
        cuda.parts[0].file_name,
        "microsoft.ml.onnxruntime.gpu.windows.1.32.0.nupkg"
    );
    assert!(cuda.parts[0].url.starts_with(ORT_CUDA12_FEED));
    assert!(find("onnxruntime-cuda", "macos", "aarch64").is_none());
}

#[test]
fn detr_models() {
    let detr: Vec<_> = MODELS
        .iter()
        .filter_map(|r| match r.provides {
            Provides::Model { name, family }
                if matches!(family, ModelFamilyKind::Detr | ModelFamilyKind::RfDetr) =>
            {
                Some((r, name, family))
            }
            _ => None,
        })
        .collect();
    assert_eq!(detr.len(), 8);
    for (r, name, family) in detr {
        assert_eq!(r.license, "Apache-2.0");
        assert_eq!(r.parts.len(), 1, "{name}: no class file part");
        let p = &r.parts[0];
        assert_eq!(p.file_name, format!("{name}.onnx"));
        assert!(p.url.starts_with("https://huggingface.co/onnx-community/"));
        assert!(
            p.url
                .ends_with(&format!("/resolve/{}/onnx/model.onnx", r.version))
        );
        assert_eq!(r.version.len(), 40);
        assert_eq!(p.sha256.len(), 64);
        assert!(p.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
        let want = if name.starts_with("rfdetr") {
            ModelFamilyKind::RfDetr
        } else {
            ModelFamilyKind::Detr
        };
        assert_eq!(family, want, "{name}");
        assert!(model_input_size(name).is_some(), "{name} has no input size");
    }
    assert_eq!(model_input_size("RFDETR-NANO.onnx"), Some(384));
    assert_eq!(model_input_size("dfine-s"), Some(640));
    assert_eq!(model_input_size("IPcam-general.onnx"), None);
    assert_eq!(model_input_size("unknown"), None);
    // Every size entry names a catalog model (downloaded or exported).
    for (n, _) in MODEL_INPUT_SIZES {
        assert!(model(n).or_else(|| export_model(n)).is_some(), "{n}");
    }
    // RF-DETR L is exported now (704 px); the old onnx-community v1 download is gone.
    assert!(model("rfdetr-large").is_none());
    assert_eq!(model_input_size("rfdetr-large.onnx"), Some(704));
    assert_eq!(model_input_size("DEIMV2-ATTO"), Some(320));
    assert_eq!(model_input_size("deimv2-femto.onnx"), Some(416));
    assert_eq!(model_input_size("deimv2-n"), None);
}

#[test]
fn export_models() {
    use std::collections::HashSet;
    let mut names = HashSet::new();
    for r in EXPORT_MODELS {
        let name = r.model_name().unwrap();
        assert!(names.insert(name), "duplicate {name}");
        assert_eq!(r.id, format!("model:{name}"));
        assert_eq!(r.kind, ResourceKind::ExportModel);
        assert!(r.platform.is_none());
        let recipe = export_recipe(r).unwrap_or_else(|| panic!("{name} has no recipe"));
        let Provides::Model { family, .. } = r.provides else {
            panic!("{name}")
        };
        for p in r.parts {
            assert_eq!(p.sha256.len(), 64, "{name}");
            assert!(p.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
            assert!(p.url.starts_with("https://"), "{name}");
            assert!(p.url.ends_with(p.file_name), "{name}");
            assert_eq!(p.layout, Layout::File);
            assert!(p.size > 0);
        }
        assert!(!r.is_large(), "{name}");
        let mdv6 = name.starts_with("mdv6-");
        let exdark = name.starts_with("exdark-");
        assert_eq!(
            export_class_count(r),
            if mdv6 {
                3
            } else if exdark {
                12
            } else {
                80
            },
            "{name}"
        );
        if mdv6 {
            assert_eq!(export_class_names(r), Some(&MDV6_CLASSES[..]));
            let url = r.parts[0].url;
            assert!(url.starts_with("https://zenodo.org/records/"), "{url}");
            assert!(url.contains("/15398270/files/MDV6-"), "{url}");
            assert_eq!(export_input_size(r), 640);
        }
        match recipe {
            ExportRecipe::Ultralytics => {
                assert_eq!(r.parts.len(), 1);
                assert_eq!(r.license, ULTRALYTICS_LICENSE);
                // End-to-end heads (v10, 26) vs raw heads with NMS.
                let e2e = ["yolov10", "yolo26", "mdv6-yolov10"]
                    .iter()
                    .any(|p| name.starts_with(p));
                let want = if e2e {
                    ModelFamilyKind::Yolo26
                } else {
                    ModelFamilyKind::Yolo8
                };
                assert_eq!(family, want, "{name}");
                if mdv6 {
                    assert_eq!(r.version, MDV6_ULTRALYTICS_VERSION);
                    assert!(r.parts[0].file_name.ends_with(".pt"));
                } else {
                    assert_eq!(r.parts[0].file_name, format!("{name}.pt"));
                    assert_eq!(r.version, ULTRALYTICS_EXPORT_VERSION);
                    assert!(r.parts[0].url.contains(ULTRALYTICS_ASSETS_RELEASE));
                    assert_eq!(export_input_size(r), 640);
                }
            }
            ExportRecipe::RtDetrV2 => {
                assert!(mdv6, "{name}");
                assert_eq!(family, ModelFamilyKind::RtDetr);
                assert_eq!(r.version, MDV6_RTDETR_VERSION);
                assert!(r.version.contains(&DEIMV2_COMMIT[..7]));
                assert_eq!(r.parts.len(), 1);
                assert!(r.parts[0].file_name.ends_with(".pth"));
                assert_eq!(r.license, "Apache-2.0");
                assert_eq!(export_extras(r), [deimv2_source().unwrap()]);
                assert!(recipe.takes_file() && recipe.needs_deimv2_source());
            }
            ExportRecipe::RfDetr if exdark => {
                assert_eq!(family, ModelFamilyKind::RfDetr);
                assert!(r.version.contains(TRANSFORMERS_VERSION));
                assert_eq!(export_class_names(r), Some(&EXDARK_CLASSES[..]));
                let files: Vec<_> = r.parts.iter().map(|p| p.file_name).collect();
                assert_eq!(files, ["checkpoint_best_total.pth", "config.json"]);
                for p in r.parts {
                    assert!(p.url.contains("huggingface.co/dronefreak/exdark-rfdetr-"));
                    // Pinned to a commit, not a branch.
                    assert!(!p.url.contains("/resolve/main/"), "{}", p.url);
                    assert!(r.version.ends_with(p.url.split('/').nth(6).unwrap()));
                }
                assert!(r.license.starts_with("Non-commercial"), "{name}");
                let want = if name.ends_with("nano") { 384 } else { 512 };
                assert_eq!(export_input_size(r), want);
                // Every ExDark class has a COCO spelling.
                let coco = crate::model::classes::coco80();
                for c in EXDARK_CLASSES {
                    let c = crate::benchmark::metrics::canonical_label(c);
                    assert!(
                        coco.iter()
                            .any(|n| crate::benchmark::metrics::canonical_label(n) == c),
                        "{c}"
                    );
                }
            }
            ExportRecipe::RfDetr => {
                assert_eq!(family, ModelFamilyKind::RfDetr);
                assert!(r.version.contains(RFDETR_LARGE_REVISION));
                assert!(r.version.contains(TRANSFORMERS_VERSION));
                assert_eq!(export_input_size(r), 704);
            }
            ExportRecipe::DeimV2 => {
                assert_eq!(family, ModelFamilyKind::RtDetr);
                assert!(
                    r.parts
                        .iter()
                        .any(|p| p.url.contains("huggingface.co/Intellindust/DEIMv2_"))
                );
                assert_eq!(export_extras(r), [deimv2_source().unwrap()]);
            }
        }
        let files: Vec<_> = r.parts.iter().map(|p| p.file_name).collect();
        if !recipe.takes_file() && !exdark {
            assert_eq!(files, ["model.safetensors", "config.json"], "{name}");
            if recipe == ExportRecipe::DeimV2 {
                assert!(r.license.starts_with("Non-commercial"), "{name}");
            } else {
                assert!(r.license.starts_with("Apache-2.0"), "{name}");
            }
        }
    }
    // Every size the request asked for.
    for n in [
        "yolov8n",
        "yolov8s",
        "yolov8m",
        "yolov8l",
        "yolov8x",
        "yolov9t",
        "yolov9s",
        "yolov9m",
        "yolov9c",
        "yolov9e",
        "yolov10n",
        "yolov10s",
        "yolov10m",
        "yolov10b",
        "yolov10l",
        "yolov10x",
        "yolo11n",
        "yolo11s",
        "yolo11m",
        "yolo11l",
        "yolo11x",
        "yolo12n",
        "yolo12s",
        "yolo12m",
        "yolo12l",
        "yolo12x",
        "yolo26n",
        "yolo26s",
        "yolo26m",
        "yolo26l",
        "yolo26x",
        "rfdetr-large",
        "deimv2-atto",
        "deimv2-femto",
        "deimv2-pico",
        "deimv2-n",
        "deimv2-s",
        "deimv2-m",
        "deimv2-l",
        "deimv2-x",
        "mdv6-rtdetr-c",
        "mdv6-yolov9-c",
        "mdv6-yolov10-c",
        "exdark-rfdetr-small",
        "exdark-rfdetr-nano",
    ] {
        assert!(names.contains(n), "{n}");
    }
    assert_eq!(names.len(), 45);
    assert_eq!(export_model("YOLOV8N.onnx").unwrap().id, "model:yolov8n");
    assert_eq!(
        find("model:deimv2-s", "linux", "x86_64").unwrap().id,
        "model:deimv2-s"
    );
    assert_eq!(
        find("model:rfdetr-large", "linux", "x86_64").unwrap().kind,
        ResourceKind::ExportModel
    );
    let src = find(DEIMV2_SRC_ID, "windows", "x86_64").unwrap();
    assert_eq!(src.parts[0].layout, Layout::SourceTree);
    assert!(src.parts[0].url.contains(DEIMV2_COMMIT));
    assert_eq!(src.version, DEIMV2_COMMIT);
    assert!(needs_f32("DEIMV2-L.onnx") && needs_f32("rfdetr-large"));
    assert!(!needs_f32("deimv2-s.onnx") && !needs_f32("rfdetr-base.onnx"));
    for m in F32_MODELS {
        assert!(export_model(m).is_some(), "{m}");
    }
    // Exports of the earlier exporters stay valid (their manifests are on users' disks).
    assert_eq!(
        ULTRALYTICS_EXPORT_VERSION,
        format!("ultralytics-{ULTRALYTICS_VERSION}+assets-v8.4.0")
    );
    for before in ["8.4.163", "8.4.184", "8.4.197"] {
        assert!(export_version_matches(
            ULTRALYTICS_EXPORT_VERSION,
            &format!("ultralytics-{before}+assets-v8.4.0")
        ));
        assert!(export_version_matches(
            MDV6_ULTRALYTICS_VERSION,
            &format!("ultralytics-{before}+zenodo-15398270")
        ));
    }
    let rf = export_model("rfdetr-large").unwrap();
    for before in ["5.17.0", "5.20.2", "5.22.1"] {
        assert!(export_version_matches(
            rf.version,
            &format!(
                "transformers-{before}+rf-detr-large-f62f7dd5252b61097cbace33886045816dadbde9"
            )
        ));
    }
    // Other weights, another recipe, or the old onnx-community download: not a match.
    assert!(!export_version_matches(
        ULTRALYTICS_EXPORT_VERSION,
        "ultralytics-8.4.163+assets-v8.3.0"
    ));
    assert!(!export_version_matches(
        rf.version,
        "transformers-5.17.0+rf-detr-large-0000000"
    ));
    assert!(!export_version_matches(
        rf.version,
        "4988fbacee4aa815e43c2e0666377ab26bddf1e8"
    ));
    assert!(!export_version_matches(
        ULTRALYTICS_EXPORT_VERSION,
        "ultralytics-8.4.100+assets-v8.4.0"
    ));
    // Every entry names the current exporter and an older one.
    for (now, before) in EARLIER_EXPORTERS {
        assert_ne!(now, before);
        let pkg = now.split('-').next().unwrap();
        assert!(before.starts_with(pkg), "{now} {before}");
        let current = match pkg {
            "ultralytics" => ULTRALYTICS_VERSION,
            "transformers" => TRANSFORMERS_VERSION,
            _ => panic!("{now}"),
        };
        assert_eq!(*now, format!("{pkg}-{current}+"));
    }
}

#[test]
fn sizes_and_large_flag() {
    assert_eq!(format_size(29465778), "29 MB");
    assert_eq!(format_size(1_800_000_000), "1.8 GB");
    assert_eq!(format_size(52), "52 B");
    assert_eq!(format_size(5_240_000), "5.2 MB", "the pages' rule");
    assert!(!is_large(LARGE_DOWNLOAD_BYTES));
    assert!(is_large(LARGE_DOWNLOAD_BYTES + 1));
    for r in CUDA_LIBS {
        assert!(r.is_large(), "{} {}", r.id, r.size());
    }
    for r in OPENVINO.iter().chain(ONNXRUNTIME).chain(MODELS) {
        assert!(!r.is_large(), "{} {:?}", r.id, r.platform);
    }
}

#[test]
fn provides_labels() {
    let ov = openvino_runtime("windows", "x86_64").unwrap();
    assert_eq!(ov.provides.labels(), ["openvino:gpu", "openvino:cpu"]);
    assert!(ov.provides.provides_target(Runtime::OpenVino, Target::Gpu));
    let mac = openvino_runtime("macos", "aarch64").unwrap();
    assert!(!mac.provides.provides_target(Runtime::OpenVino, Target::Gpu));
    let json =
        serde_json::to_value(onnxruntime("macos", "aarch64", Flavor::CoreMl).unwrap()).unwrap();
    assert_eq!(
        json["provides"],
        serde_json::json!(["ort:coreml", "ort:cpu"])
    );
    assert_eq!(
        json["kind"],
        serde_json::json!({"type": "onnx-runtime", "flavor": "coreml"})
    );
    for f in Flavor::ALL {
        assert_eq!(Flavor::parse(f.as_str()), Some(f));
    }
    assert_eq!(Flavor::parse(" GPU "), Some(Flavor::Cuda));
}
