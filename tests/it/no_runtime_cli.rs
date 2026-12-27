//! S1d: the commands that load no runtime and start no tool, run as the real CLI against a data
//! root whose runtime folders hold junk named like the libraries (`openvino_c.dll`,
//! `libonnxruntime.so`, ...) and a config naming them. Each must finish without its load guard
//! tripping (`backend::load_guard`: a NoRuntime command that reached a runtime load or a tool
//! start would end with an "internal error ... must never" refusal and a failing exit); the ones
//! that work offline must exit 0.
//!
//! A junk CUDA install sits on `CUDA_PATH` too: on a machine with an NVIDIA GPU,
//! `list-resources`, `diagnostics` and `fetch` ask whether one is there (by its files, never by
//! loading it). The Hugging Face token lookup reads only the junk root.
//!
//! Proven able to fail (on a private copy): an `admin-token` that also prepared OpenVINO exits 1
//! with the latch's error here.

use crate::common;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Most a command may take (the slowest, `diagnostics`, reads the hardware once).
const DEADLINE: Duration = Duration::from_secs(120);

/// `root` with junk runtime libraries and tools where the config and the download root point,
/// and the config file naming them; its path.
fn junk_root(root: &Path) -> PathBuf {
    let files = [
        "openvino/runtime/bin/intel64/Release/openvino_c.dll",
        "openvino/runtime/lib/intel64/libopenvino_c.so",
        "openvino/runtime/lib/arm64/Release/libopenvino_c.dylib",
        "onnxruntime/onnxruntime.dll",
        "onnxruntime/libonnxruntime.so",
        "onnxruntime/libonnxruntime.dylib",
        "onnxruntime/cuda-libs/cudart64_12.dll",
        "onnxruntime/cuda-libs/libcudart.so.12",
        "cuda/bin/cudart64_12.dll",
        "cuda/bin/cublas64_12.dll",
        "cuda/bin/cudnn64_9.dll",
        "cuda/lib64/libcudart.so.12",
        "cuda/lib64/libcublas.so.12",
        "cuda/lib64/libcudnn.so.9",
        "tools/uv/uv.exe",
        "tools/uv/uv",
        "models/junk.onnx",
    ];
    for f in files {
        let p = root.join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(&p, b"not a library").unwrap();
    }
    std::fs::create_dir_all(root.join("dataset")).unwrap();
    let config = serde_json::json!({
        "download_dir": root,
        "openvino_dir": root.join("openvino"),
        "onnxruntime_dir": root.join("onnxruntime"),
        "models_dir": root.join("models"),
        "auto_download": false,
        "port": 47913,
    });
    let file = root.join("blue_onyx_prism_config.json");
    std::fs::write(&file, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    file
}

/// Run the CLI with `args` (after `--config <config>`), stdin closed, within [`DEADLINE`]:
/// (exit code, stdout + stderr).
fn run(config: &Path, args: &[&str], root: &Path) -> (Option<i32>, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_blue-onyx-prism"))
        .arg("--config")
        .arg(config)
        .args(args)
        .current_dir(root)
        .env("ORT_DYLIB_PATH", root.join("onnxruntime"))
        .env("CUDA_PATH", root.join("cuda"))
        .env_remove("CUDA_HOME")
        .env("HF_HOME", root.join("hf"))
        .env("HF_TOKEN_PATH", root.join("hf").join("token"))
        .env_remove("HF_TOKEN")
        .env_remove("OPENVINO_INSTALL_DIR")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start the CLI");
    let start = Instant::now();
    loop {
        if child.try_wait().expect("wait").is_some() {
            break;
        }
        if start.elapsed() > DEADLINE {
            let _ = child.kill();
            panic!("{args:?} took longer than {DEADLINE:?}");
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    let out = child.wait_with_output().expect("output");
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    (out.status.code(), text)
}

#[test]
fn no_runtime_commands_never_load_a_runtime_or_start_a_tool() {
    let dir = common::temp_dir("no-runtime-cli");
    let root = dir.to_path_buf();
    let config = junk_root(&root);
    let models = root.join("models");
    let models = models.to_str().unwrap();
    let dataset = root.join("dataset");
    let dataset = dataset.to_str().unwrap();
    let junk_model = root.join("models").join("junk.onnx");
    let junk_model = junk_model.to_str().unwrap();
    let zip = root.join("diag.zip");
    let zip = zip.to_str().unwrap();
    // (arguments, must exit 0): the ones that need the network, a terminal or the service
    // manager only must not trip the guard. (`hf-login` is left out:
    // it reads the console itself, which would wait for a key.)
    let cases: &[(&[&str], bool)] = &[
        (&["admin-token"], true),
        (&["admin-token", "--metrics"], true),
        (&["setup-code"], true),
        (&["user", "list"], true),
        (&["tls-fingerprint"], true),
        (&["tls-regenerate"], true),
        (&["hf-logout"], true),
        (&["repair-index", "--dir", dataset, "--dry-run"], true),
        (&["list-models", "--dir", models], true),
        (
            &["add-model", "--path", junk_model, "--family", "yolo5"],
            true,
        ),
        (&["diagnostics", "--out", zip], true),
        (&["list-resources"], true),
        (&["train", "list"], true),
        // Exits 1 where training is not available (no GPU, as on hosted CI runners).
        (&["train", "capability"], false),
        (&["service", "status"], false),
        (
            &[
                "download-models",
                "--name",
                "bop-no-such-model",
                "--dir",
                models,
            ],
            false,
        ),
        (&["fetch", "--resource", "bop-no-such-resource"], false),
    ];
    for (args, must_succeed) in cases {
        let (code, text) = run(&config, args, &root);
        assert!(
            !text.contains("internal error") && !text.contains("must never"),
            "{args:?} tripped the load guard:\n{text}"
        );
        assert!(
            !text.contains("refused: `"),
            "{args:?} was refused:\n{text}"
        );
        if *must_succeed {
            assert_eq!(code, Some(0), "{args:?} failed:\n{text}");
        }
    }
}

/// The error of a command that keeps a log stands on the terminal once: not as a log line as well.
#[test]
fn the_error_of_a_command_is_said_once() {
    let dir = common::temp_dir("one-error-cli");
    let config = junk_root(&dir);
    let missing = dir.join("no-such-dataset");
    let args = ["repair-index", "--dir", missing.to_str().unwrap()];
    let (code, text) = run(&config, &args, &dir);
    assert_eq!(code, Some(1), "{text}");
    assert_eq!(text.matches("is not a folder").count(), 1, "{text}");
}

/// A config file without models means the default one for these commands too, as it does for the
/// service: the log sends people to them when its files are missing. The file stays as it is. A file
/// that is not there is named, and needs nothing.
#[test]
fn a_config_without_models_needs_the_default_one() {
    let dir = common::temp_dir("no-models-cli");
    let config = junk_root(&dir);
    let before = std::fs::read(&config).unwrap();
    let (code, text) = run(&config, &["list-resources"], &dir);
    assert_eq!(code, Some(0), "{text}");
    assert!(text.contains("model 'IPcam-general'"), "{text}");
    assert!(!text.contains("Everything the config needs"), "{text}");
    assert_eq!(std::fs::read(&config).unwrap(), before);

    let missing = dir.join("mistyped.json");
    let (code, text) = run(&missing, &["list-resources"], &dir);
    assert_eq!(code, Some(0), "{text}");
    assert!(text.contains("No config file at"), "{text}");
    assert!(text.contains("mistyped.json"), "{text}");
    assert!(!text.contains("IPcam-general'"), "{text}");
    assert!(!missing.exists());
}

/// A config file this user may not even look for (Unix: the service's folder is 0750) is there: the
/// commands end with an error that says how to run them, never with "everything is installed" or "no
/// config file".
#[cfg(unix)]
#[test]
fn a_config_file_in_a_closed_folder_is_an_error() {
    use std::os::unix::fs::PermissionsExt;
    let dir = common::temp_dir("closed-config-cli");
    let config = junk_root(&dir);
    let closed = dir.join("closed");
    std::fs::create_dir(&closed).unwrap();
    let file = closed.join("service.json");
    std::fs::copy(&config, &file).unwrap();
    let mode = |m| std::fs::set_permissions(&closed, std::fs::Permissions::from_mode(m)).unwrap();
    mode(0o000);
    // Root reads everything.
    let refused = file.try_exists().is_err();
    let hint = blue_onyx_prism::cli::shown::rights_hint();
    let outs: Vec<_> = [
        &["list-resources"][..],
        &["fetch", "--for-config"],
        &["setup-code"],
        &["user", "list"],
        &["admin-token"],
        &["train", "list"],
    ]
    .map(|args| (args, run(&file, args, &dir)))
    .into();
    let diagnostics = run(&file, &["diagnostics"], &dir);
    mode(0o700);
    if !refused {
        return;
    }
    let mut wrong = Vec::new();
    for (args, (code, text)) in outs {
        let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
        if code == Some(0)
            || !text.contains("service.json")
            || !text.contains("ermission denied")
            || !one_line.contains(&hint)
        {
            wrong.push(format!("{args:?} exited {code:?}: {text}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    // The bug report is still made (the error is a note in it).
    assert_eq!(diagnostics.0, Some(0), "{}", diagnostics.1);
}
