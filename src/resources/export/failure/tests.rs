//! Tests of the child failure messages ([`super`]): each recognized cause, and the text kept for
//! the rest.

use super::*;

fn lines(text: &str) -> Vec<String> {
    text.lines().map(str::to_string).collect()
}

fn ctx(windows: bool) -> FailureContext<'static> {
    FailureContext {
        windows,
        system_msvcp140: Some(FileVersion([14, 26, 28720, 3])),
        tools: Path::new("D:/bop/tools"),
        python_script: true,
        task: "export",
    }
}

/// The incident's output, run with `-X faulthandler`.
const INCIDENT: &str = r#"[export_model] yolo26n: exporting ONNX (opset 17)
Windows fatal exception: access violation

Current thread 0x00001a2c (most recent call first):
  File "C:\ProgramData\BlueOnyxPrism\tools\export-env\Lib\site-packages\torch\__init__.py", line 281 in _load_dll_libraries
  File "C:\ProgramData\BlueOnyxPrism\tools\export-env\Lib\site-packages\torch\__init__.py", line 296 in <module>
  File "<frozen importlib._bootstrap>", line 241 in _call_with_frames_removed
Traceback (most recent call last):
  File "C:\ProgramData\BlueOnyxPrism\tools\export-work\export_model.py", line 322, in ultralytics_model
OSError: [WinError 1114] A dynamic link library (DLL) initialization routine failed. Error loading "C:\ProgramData\BlueOnyxPrism\tools\export-env\Lib\site-packages\torch\lib\c10.dll" or one of its dependencies."#;

#[test]
fn vc_runtime_failures() {
    let m = classify(&lines(INCIDENT), &ctx(true)).unwrap();
    assert!(
        m.starts_with("Python could not load PyTorch's native libraries (c10.dll)"),
        "{m}"
    );
    assert!(
        m.contains("too old or broken for PyTorch (found msvcp140.dll 14.26.28720.3 in System32, needs 14.40 or newer)"),
        "{m}"
    );
    assert!(
        m.contains("https://aka.ms/vs/17/release/vc_redist.x64.exe"),
        "{m}"
    );
    // The access violation alone (no OSError yet) during an import.
    let av: String = INCIDENT.lines().take(7).collect::<Vec<_>>().join("\n");
    let m = classify(&lines(&av), &ctx(true)).unwrap();
    assert!(m.contains("Visual C++ runtime"), "{m}");
    // Not on Linux/macOS: there it is a generic native crash.
    let m = classify(&lines(&av), &ctx(false)).unwrap();
    assert!(m.starts_with("Python crashed in native code"), "{m}");
    let c = FailureContext {
        system_msvcp140: None,
        ..ctx(true)
    };
    let m = classify(&lines("OSError: [WinError 127] The specified procedure could not be found. Error loading \"C:\\x\\torch\\lib\\torch_cpu.dll\" or one of its dependencies."), &c).unwrap();
    assert!(
        m.contains("(torch_cpu.dll)") && m.contains("found no msvcp140.dll"),
        "{m}"
    );
}

#[test]
fn missing_dll_and_modules() {
    let m = classify(
        &lines("Traceback (most recent call last):\nImportError: DLL load failed while importing _C: The specified module could not be found."),
        &ctx(true),
    )
    .unwrap();
    assert!(
        m.starts_with("a library needed by the Python module _C could not be loaded"),
        "{m}"
    );
    assert!(m.contains("Remove export toolchain"), "{m}");
    let m = classify(
        &lines("OSError: [WinError 126] The specified module could not be found. Error loading \"C:\\e\\torch\\lib\\fbgemm.dll\" or one of its dependencies."),
        &ctx(true),
    )
    .unwrap();
    assert!(m.starts_with("a library needed by fbgemm.dll"), "{m}");
    let m = classify(
        &lines("Traceback (most recent call last):\n  File \"x.py\", line 1, in <module>\nModuleNotFoundError: No module named 'onnxruntime'"),
        &ctx(false),
    )
    .unwrap();
    assert!(
        m.starts_with("the export environment is incomplete (module onnxruntime)"),
        "{m}"
    );
    assert!(m.contains("Remove export toolchain"), "{m}");
    let m = classify(
        &lines(
            "ImportError: cannot import name 'RfDetrForObjectDetection' from 'transformers' (x)",
        ),
        &ctx(false),
    )
    .unwrap();
    assert!(m.contains("(module transformers)"), "{m}");
}

#[test]
fn memory_and_disk() {
    let m = classify(
        &lines("OSError: [WinError 1455] The paging file is too small for this operation to complete. Error loading \"C:\\e\\torch\\lib\\c10.dll\""),
        &ctx(true),
    )
    .unwrap();
    assert!(m.starts_with("the export ran out of memory"), "{m}");
    assert!(m.contains("paging file"), "{m}");
    let m = classify(&lines("MemoryError"), &ctx(false)).unwrap();
    assert!(
        m.starts_with("the export ran out of memory") && !m.contains("paging"),
        "{m}"
    );
    let m = classify(
        &lines("RuntimeError: [enforce fail at alloc_cpu.cpp:115] data. DefaultCPUAllocator: not enough memory: you tried to allocate 123 bytes."),
        &ctx(true),
    )
    .unwrap();
    assert!(m.contains("out of memory"), "{m}");
    let m = classify(
        &lines("OSError: [Errno 28] No space left on device: '/data/tools/export-work/x'"),
        &ctx(false),
    )
    .unwrap();
    assert!(
        m.starts_with("the disk holding D:/bop/tools is full"),
        "{m}"
    );
    let m = classify(
        &lines("error: Failed to write: [WinError 112] There is not enough space on the disk."),
        &FailureContext {
            python_script: false,
            ..ctx(true)
        },
    )
    .unwrap();
    assert!(m.contains("is full"), "{m}");
    assert!(m.ends_with("then export again"), "{m}");
    // Training, auto-label and import name themselves.
    let train = FailureContext {
        task: "training",
        ..ctx(true)
    };
    let m = classify(
        &lines(
            "OSError: [WinError 1455] The paging file is too small for this operation to complete.",
        ),
        &train,
    )
    .unwrap();
    assert!(m.starts_with("the training ran out of memory"), "{m}");
    assert!(m.ends_with("close other programs and train again"), "{m}");
    let m = classify(
        &lines("OSError: [Errno 28] No space left on device"),
        &train,
    )
    .unwrap();
    assert!(m.ends_with("then train again"), "{m}");
    let m = classify(
        &lines("MemoryError"),
        &FailureContext {
            task: "auto-label",
            ..ctx(false)
        },
    )
    .unwrap();
    assert!(
        m.starts_with("the auto-label ran out of memory") && m.ends_with("and auto-label again"),
        "{m}"
    );
    let m = classify(
        &lines("MemoryError"),
        &FailureContext {
            task: "import",
            ..ctx(false)
        },
    )
    .unwrap();
    assert!(m.starts_with("the import ran out of memory"), "{m}");
}

#[test]
fn silent_exit_and_unclassified() {
    let m = classify(
        &lines("[export_model] yolo26n: exporting ONNX (opset 17)"),
        &ctx(true),
    )
    .unwrap();
    assert!(
        m.starts_with("Python exited without an error message after \"[export_model] yolo26n: exporting ONNX (opset 17)\" (likely a native crash in a library)"),
        "{m}"
    );
    assert!(
        classify(&[], &ctx(true))
            .unwrap()
            .starts_with("Python exited without")
    );
    // uv's own failures are not "silent Python exits".
    let uv = FailureContext {
        python_script: false,
        ..ctx(true)
    };
    assert_eq!(classify(&[], &uv), None);
    assert_eq!(
        classify(
            &lines("error: Failed to fetch: `https://x`\n  Caused by: timed out"),
            &uv
        ),
        None
    );
    // Some other Python error stays as it is.
    assert_eq!(
        classify(
            &lines("[export_model] x\nValueError: bad shape"),
            &ctx(true)
        ),
        None
    );
}

#[test]
fn explain_wraps_only_recognized_child_failures() {
    let child = ChildFailed {
        program: "python.exe".into(),
        status: "exit code: 255".into(),
        lines: lines(INCIDENT),
    };
    let e = explain(anyhow::Error::new(child), &ctx(true));
    let s = format!("{e:#}");
    assert!(
        s.starts_with("Python could not load PyTorch's native libraries"),
        "{s}"
    );
    assert!(
        s.contains("[python.exe failed (exit code: 255); last output: "),
        "{s}"
    );
    let e = explain(anyhow!("plain"), &ctx(true));
    assert_eq!(format!("{e:#}"), "plain");
    let child = ChildFailed {
        program: "uv.exe".into(),
        status: "exit code: 2".into(),
        lines: lines("error: nope"),
    };
    let e = explain(
        anyhow::Error::new(child),
        &FailureContext {
            python_script: false,
            ..ctx(true)
        },
    );
    assert_eq!(
        format!("{e:#}"),
        "uv.exe failed (exit code: 2); last output: error: nope"
    );
}
