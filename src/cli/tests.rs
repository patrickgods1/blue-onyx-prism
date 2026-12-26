//! Tests of the command line ([`super`]): each command's flags, load class and what it writes, the
//! config a start resolves and saves, the service's own config, the bounds of the log file, and
//! that `docs/reference/cli.md` is what the commands say. The parts in `cli/` have their own.

use super::*;

/// S1d: the console server's preflight reads the runtime folders its run loads from: the
/// command line's `--openvino-dir` / `--onnxruntime-dir` over the config file's (CI's elevated
/// smoke loads them from Program Files while the exe dir holds other copies). `list-devices`
/// takes `--openvino-dir` only; other commands read the file alone.
#[test]
fn the_server_preflight_reads_the_command_line_runtime_dirs() {
    let root = std::env::temp_dir().join(format!("bo_cli_pre_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    let file = root.join("c.json");
    let (file_ov, file_ort) = (root.join("file-ov"), root.join("file-ort"));
    Config {
        openvino_dir: Some(file_ov.clone()),
        onnxruntime_dir: Some(file_ort.clone()),
        ..Default::default()
    }
    .save(&file)
    .unwrap();
    let (ov, ort) = (root.join("cli-ov"), root.join("cli-ort"));
    let read = |sub: &[&str]| {
        let mut argv = vec!["blue-onyx-prism", "--config", file.to_str().unwrap()];
        argv.extend(["--openvino-dir", ov.to_str().unwrap()]);
        argv.extend(["--onnxruntime-dir", ort.to_str().unwrap()]);
        argv.extend_from_slice(sub);
        let c = preflight_config(&Cli::try_parse_from(argv).unwrap()).unwrap();
        (c.openvino_dir.unwrap(), c.onnxruntime_dir.unwrap())
    };
    assert_eq!(read(&[]), (ov.clone(), ort.clone()));
    assert_eq!(read(&["list-devices"]), (ov.clone(), file_ort.clone()));
    assert_eq!(read(&["benchmark"]), (file_ov, file_ort));
    let _ = std::fs::remove_dir_all(&root);
}

/// S1d: what each command may load or start. The `match` in [`command_class`] has no
/// wildcard, so a new command fails to build until it chooses; this pins the choices.
#[test]
fn every_command_has_its_load_class() {
    use crate::backend::load_guard::Class::{self, *};
    let class = |argv: &[&str]| -> (String, Class) {
        let mut v = vec!["blue-onyx-prism"];
        v.extend_from_slice(argv);
        let cli = Cli::try_parse_from(v).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        command_class(cli.command.as_ref())
    };
    assert_eq!(
        class(&[]),
        (
            "blue-onyx-prism (the server)".to_string(),
            LoadsRuntimeAndRunsTools
        )
    );
    let cases: &[(&[&str], Class)] = &[
        (&["setup-openvino"], NoRuntime),
        (&["setup-onnxruntime"], NoRuntime),
        (&["download-models", "--all"], NoRuntime),
        (&["add-model", "--path", "m.onnx"], NoRuntime),
        (&["list-models"], NoRuntime),
        (&["fetch"], NoRuntime),
        (&["fetch", "--for-config", "--all-for-platform"], NoRuntime),
        (&["fetch", "--resource", "model:IPcam-general"], NoRuntime),
        (&["fetch", "--resource", "tool:uv"], NoRuntime),
        (&["fetch", "--resource", "tool:vc-runtime"], NoRuntime),
        (&["fetch", "--resource", "model:yolo26s"], RunsTools),
        (
            &["fetch", "--resource", "train-base:rfdetr-large"],
            NoRuntime,
        ),
        (&["list-resources"], NoRuntime),
        (&["list-resources", "--check-urls"], NoRuntime),
        (&["benchmark"], LoadsRuntime),
        (&["benchmark", "--list-datasets"], NoRuntime),
        (&["list-devices"], LoadsRuntime),
        (&["service", "status"], NoRuntime),
        (&["hf-login"], NoRuntime),
        (&["hf-logout"], NoRuntime),
        (&["admin-token"], NoRuntime),
        (&["admin-token", "--metrics", "--rotate"], NoRuntime),
        (&["user", "list"], NoRuntime),
        (&["setup-code"], NoRuntime),
        (&["tls-fingerprint"], NoRuntime),
        (&["tls-regenerate"], NoRuntime),
        (&["diagnostics"], NoRuntime),
        (&["repair-index"], NoRuntime),
        (&["train", "capability"], NoRuntime),
        (
            &["train", "estimate", "--model", "yolo26n", "--images", "10"],
            NoRuntime,
        ),
        (&["train", "prepare", "--out", "o"], NoRuntime),
        (&["train", "classes"], NoRuntime),
        (&["train", "list"], NoRuntime),
        (&["train", "remove-env"], NoRuntime),
        (
            &["train", "run", "--model", "yolo26n"],
            LoadsRuntimeAndRunsTools,
        ),
        (
            &["train", "run", "--model", "yolo26n", "--no-benchmark"],
            RunsTools,
        ),
        (
            &["train", "run", "--model", "yolo26n", "--no-register"],
            RunsTools,
        ),
        (&["train", "retry-export", "r1"], LoadsRuntimeAndRunsTools),
        (
            &["train", "retry-export", "r1", "--no-benchmark"],
            RunsTools,
        ),
        (&["train", "import", "--path", "clips"], RunsTools),
        (&["train", "autolabel"], RunsTools),
        (
            &["train", "autolabel", "--with-model", "m"],
            LoadsRuntimeAndRunsTools,
        ),
        (&["train", "overlaps"], RunsTools),
        (&["train", "refine"], LoadsRuntimeAndRunsTools),
        (
            &["train", "refine", "--with-model", "m"],
            LoadsRuntimeAndRunsTools,
        ),
    ];
    for (argv, want) in cases {
        let (name, got) = class(argv);
        assert_eq!(got, *want, "{argv:?}");
        assert!(name.starts_with("blue-onyx-prism "), "{name}");
    }
    assert_eq!(class(&["user", "list"]).0, "blue-onyx-prism user");
    assert_eq!(
        class(&["train", "run", "--model", "x"]).0,
        "blue-onyx-prism train run"
    );
}

/// What each command writes, pinned like the load classes above: a command that changes the
/// service's data is never `Nothing`, and only the server and `service` are exempt.
#[test]
fn every_command_says_what_it_writes() {
    // A full path, which no command changes (on Windows `/d` is one of the current drive).
    const D: &str = if cfg!(windows) { r"C:\d" } else { "/d" };
    let writes = |argv: &[&str]| -> Writes {
        let mut v = vec!["blue-onyx-prism"];
        v.extend_from_slice(argv);
        let cli = Cli::try_parse_from(v).unwrap_or_else(|e| panic!("{argv:?}: {e}"));
        command_writes(cli.command.as_ref())
    };
    for argv in [&[][..], &["service", "status"], &["service", "restart"]] {
        assert_eq!(writes(argv), Writes::Exempt, "{argv:?}");
    }
    for argv in [
        &["list-models"][..],
        &["list-resources"],
        &["list-resources", "--check-urls"],
        &["list-devices"],
        &["benchmark", "--list-datasets"],
        &["repair-index", "--dry-run", "--dir", D],
        &["train", "capability"],
        &["train", "estimate", "--model", "yolo26n"],
        &["train", "classes"],
        &["train", "list"],
        &["train", "prepare", "--dry-run"],
    ] {
        assert_eq!(writes(argv), Writes::Nothing, "{argv:?}");
    }
    let d = || Place::Named(PathBuf::from(D));
    let data: Vec<(&[&str], Vec<Place>)> = vec![
        (&["setup-openvino"], vec![Place::Downloads, Place::Openvino]),
        (
            &["setup-openvino", "--dest", D],
            vec![Place::Downloads, d()],
        ),
        (
            &["setup-onnxruntime"],
            vec![Place::Downloads, Place::Onnxruntime],
        ),
        (
            &["setup-onnxruntime", "--dir", D],
            vec![Place::Downloads, d()],
        ),
        (
            &["download-models", "--all"],
            vec![Place::Downloads, Place::Models],
        ),
        (
            &["download-models", "--all", "--dir", D],
            vec![Place::Downloads, d()],
        ),
        (&["add-model", "--path", "m.onnx"], vec![]),
        (&["hf-login"], vec![Place::Login]),
        (&["hf-logout"], vec![Place::Login]),
        (&["admin-token"], vec![Place::Auth]),
        (&["user", "list"], vec![Place::Auth]),
        (&["setup-code"], vec![Place::Auth]),
        (&["tls-fingerprint"], vec![Place::Auth]),
        (&["tls-regenerate"], vec![Place::Auth]),
        (&["repair-index"], vec![Place::Review]),
        (&["repair-index", "--dir", D], vec![d()]),
        (&["benchmark"], vec![Place::Downloads, Place::BenchImages]),
        (
            &["benchmark", "--report", D],
            vec![Place::Downloads, Place::BenchImages, d()],
        ),
        (
            &["train", "prepare", "--out", D],
            vec![Place::Downloads, Place::BenchImages, d()],
        ),
        (&["train", "remove-env"], vec![Place::Tools]),
        (
            &["train", "import", "--path", "clips"],
            vec![
                Place::Downloads,
                Place::Models,
                Place::Tools,
                Place::Training,
                Place::Dataset,
            ],
        ),
        (
            &["train", "import", "--path", "clips", "--out-dir", D],
            vec![
                Place::Downloads,
                Place::Models,
                Place::Tools,
                Place::Training,
                d(),
            ],
        ),
    ];
    for (argv, places) in data {
        assert_eq!(writes(argv), Writes::Data(places), "{argv:?}");
    }
    for (argv, place) in [
        (&["fetch"][..], Place::Models),
        (&["fetch"], Place::ModelEntries),
        (&["train", "autolabel"], Place::Downloads),
        (&["train", "retry-export", "r1"], Place::BenchImages),
        (&["fetch", "--resource", "model:yolo26s"], Place::Tools),
        (&["train", "run", "--model", "yolo26n"], Place::Models),
        (
            &["train", "run", "--model", "yolo26n", "--install-dir", D],
            d(),
        ),
        (&["train", "retry-export", "r1"], Place::Training),
        (&["train", "autolabel"], Place::Review),
        (&["train", "autolabel", "--dry-run"], Place::Review),
        (&["train", "overlaps"], Place::Review),
        (&["train", "refine"], Place::Review),
    ] {
        let Writes::Data(places) = writes(argv) else {
            panic!("{argv:?}");
        };
        assert!(places.contains(&place), "{argv:?}: {places:?}");
    }
    assert_eq!(
        writes(&["diagnostics", "--out", D]),
        Writes::Diagnostics(PathBuf::from(D))
    );
    let Writes::Diagnostics(cwd) = writes(&["diagnostics"]) else {
        panic!("diagnostics writes to a folder");
    };
    assert!(cwd.is_absolute());
}

/// `--config` goes before the subcommand, and a token has no way in through argv (`Cmd`
/// logs argv, shells keep history).
#[test]
fn hf_login_takes_no_token_and_config_goes_first() {
    let cli = Cli::try_parse_from(["bop", "--config", "c.json", "hf-login"]).unwrap();
    assert!(matches!(cli.command, Some(Command::HfLogin)));
    // `--config` works on either side of `admin-token`, and relative paths follow the cwd.
    let cli = Cli::try_parse_from(["x", "admin-token", "--rotate", "--config", "c.json"])
        .unwrap()
        .absolutized(Path::new("/work"));
    assert!(matches!(
        cli.command,
        Some(Command::AdminToken { rotate: true, metrics: false, config: Some(ref p) })
            if p.as_path() == Path::new("/work/c.json")
    ));
    let cli = Cli::try_parse_from(["x", "--config", "c.json", "admin-token"]).unwrap();
    assert!(cli.config.is_some());
    assert!(matches!(
        cli.command,
        Some(Command::AdminToken {
            rotate: false,
            metrics: false,
            config: None
        })
    ));
    // `--metrics`, with or without `--rotate`, in any order; it takes no value.
    for args in [
        &["x", "admin-token", "--metrics"][..],
        &[
            "x",
            "admin-token",
            "--rotate",
            "--metrics",
            "--config",
            "c.json",
        ],
        &[
            "x",
            "admin-token",
            "--metrics",
            "--config",
            "c.json",
            "--rotate",
        ],
    ] {
        let cli = Cli::try_parse_from(args).unwrap();
        assert!(
            matches!(
                cli.command,
                Some(Command::AdminToken { metrics: true, rotate, .. })
                    if rotate == args.contains(&"--rotate")
            ),
            "{args:?}"
        );
    }
    assert!(Cli::try_parse_from(["x", "admin-token", "--metrics=abc"]).is_err());
    assert_eq!(cli.config.as_deref(), Some(Path::new("c.json")));
    let cli = Cli::try_parse_from(["bop", "--config", "c.json", "hf-logout"]).unwrap();
    assert!(matches!(cli.command, Some(Command::HfLogout)));
    assert!(Cli::try_parse_from(["bop", "hf-login", "--config", "c.json"]).is_err());
    assert!(Cli::try_parse_from(["bop", "hf-login", "--token", "x"]).is_err());
    assert!(Cli::try_parse_from(["bop", "hf-login", "x"]).is_err());
}

#[test]
fn user_and_setup_code_commands_parse() {
    let base = std::env::temp_dir();
    let parse = |args: &[&str]| Cli::try_parse_from(args).map(|c| c.absolutized(&base));
    for (args, want) in [
        (
            &["x", "user", "add", "Alice"][..],
            UserCommand::Add {
                name: "Alice".into(),
            },
        ),
        (
            &["x", "user", "remove", "bob"][..],
            UserCommand::Remove { name: "bob".into() },
        ),
        (&["x", "user", "list"][..], UserCommand::List),
        (
            &["x", "user", "reset-password", "bob"][..],
            UserCommand::ResetPassword { name: "bob".into() },
        ),
        (
            &["x", "user", "unlock", "bob"][..],
            UserCommand::Unlock { name: "bob".into() },
        ),
    ] {
        let cli = parse(args).unwrap();
        assert!(
            matches!(&cli.command, Some(Command::User { action, config: None }) if *action == want),
            "{args:?}: {:?}",
            cli.command
        );
        // `--config` after the verb, after `user`, or before everything.
        let mut with: Vec<&str> = args.to_vec();
        with.extend(["--config", "c.json"]);
        let cli = parse(&with).unwrap();
        assert!(
            matches!(&cli.command, Some(Command::User { config: Some(p), .. }) if *p == base.join("c.json")),
            "{with:?}"
        );
        let mut early: Vec<&str> = vec!["x", "user", "--config", "c.json"];
        early.extend(&args[2..]);
        assert!(matches!(
            parse(&early).unwrap().command,
            Some(Command::User {
                config: Some(_),
                ..
            })
        ));
        let mut first: Vec<&str> = vec!["x", "--config", "c.json"];
        first.extend(&args[1..]);
        let cli = Cli::try_parse_from(&first).unwrap();
        assert_eq!(cli.config.as_deref(), Some(Path::new("c.json")));
    }
    // No password has a way in through argv.
    assert!(parse(&["x", "user", "add"]).is_err());
    assert!(parse(&["x", "user", "add", "bob", "secret-password"]).is_err());
    assert!(parse(&["x", "user", "add", "bob", "--password", "p"]).is_err());
    assert!(parse(&["x", "user", "list", "extra"]).is_err());
    assert!(parse(&["x", "user"]).is_err());
    let cli = parse(&["x", "setup-code", "--config", "c.json"]).unwrap();
    assert!(matches!(
        cli.command,
        Some(Command::SetupCode { config: Some(ref p) }) if *p == base.join("c.json")
    ));
    assert!(matches!(
        parse(&["x", "setup-code"]).unwrap().command,
        Some(Command::SetupCode { config: None })
    ));
    assert!(parse(&["x", "setup-code", "extra"]).is_err());
}

#[test]
fn tls_commands_take_config_on_either_side() {
    let base = std::env::temp_dir();
    for verb in ["tls-fingerprint", "tls-regenerate"] {
        let cli = Cli::try_parse_from(["x", verb, "--config", "c.json"])
            .unwrap()
            .absolutized(&base);
        let config = match cli.command {
            Some(Command::TlsFingerprint { config } | Command::TlsRegenerate { config }) => config,
            other => panic!("{verb}: {other:?}"),
        };
        assert_eq!(config, Some(base.join("c.json")), "{verb}");
        let cli = Cli::try_parse_from(["x", "--config", "c.json", verb]).unwrap();
        assert_eq!(cli.config.as_deref(), Some(Path::new("c.json")));
        assert!(Cli::try_parse_from(["x", verb, "extra"]).is_err());
    }
}

#[test]
fn family_values() {
    for k in ModelFamilyKind::ALL {
        let cli = Cli::try_parse_from(["bop", "--family", k.name()]).unwrap();
        assert_eq!(cli.family, Some(k));
    }
    let err = Cli::try_parse_from(["bop", "--family", "bogus"])
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("[possible values: auto, yolo26, yolo5, yolo8, rtdetr, detr, rfdetr]"),
        "{err}"
    );
}

fn temp_cfg() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("bo_cli_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    dir.join("cfg.json")
}

#[test]
fn parses_args() {
    let cli = Cli::try_parse_from([
        "x",
        "--port",
        "1234",
        "--family",
        "yolo5",
        "--force-cpu",
        "--object-filter",
        "person,car",
    ])
    .unwrap();
    assert_eq!(cli.port, Some(1234));
    assert_eq!(cli.family, Some(ModelFamilyKind::Yolo5));
    assert!(cli.force_cpu);
    assert_eq!(cli.object_filter.unwrap(), vec!["person", "car"]);
    let cli = Cli::try_parse_from([
        "x",
        "--config",
        "c.json",
        "benchmark",
        "--all-devices",
        "--apply",
        "--repeat",
        "3",
    ])
    .unwrap();
    assert_eq!(cli.config, Some(PathBuf::from("c.json")));
    match cli.command {
        Some(Command::Benchmark(a)) => {
            assert!(a.all_devices && a.apply);
            assert_eq!(a.repeat, Some(3));
            assert_eq!(a.config, None);
        }
        _ => panic!("wrong command"),
    }
    let cli = Cli::try_parse_from(["x", "download-models", "--name", "a", "--name", "b"]).unwrap();
    match cli.command {
        Some(Command::DownloadModels { name, all, .. }) => {
            assert_eq!(name, vec!["a", "b"]);
            assert!(!all);
        }
        _ => panic!("wrong command"),
    }
}

#[test]
fn add_model_parses_and_absolutizes() {
    let base = std::env::temp_dir().join("bo-cli-base");
    let cli = Cli::try_parse_from([
        "x",
        "add-model",
        "--path",
        "m/inference_model.onnx",
        "--name",
        "mine",
        "--family",
        "rfdetr",
        "--classes",
        "c.yaml",
    ])
    .unwrap()
    .absolutized(&base);
    match cli.command {
        Some(Command::AddModel {
            path,
            name,
            family,
            classes,
        }) => {
            assert_eq!(path, base.join("m/inference_model.onnx"));
            assert_eq!(name.as_deref(), Some("mine"));
            assert_eq!(family, crate::model::ModelFamilyKind::RfDetr);
            assert_eq!(classes, Some(base.join("c.yaml")));
        }
        _ => panic!("wrong command"),
    }
    let cli = Cli::try_parse_from(["x", "add-model", "--path", "d"]).unwrap();
    assert!(matches!(
        cli.command,
        Some(Command::AddModel {
            family: crate::model::ModelFamilyKind::Auto,
            ..
        })
    ));
    assert!(Cli::try_parse_from(["x", "add-model"]).is_err());
}

#[test]
fn device_flag_is_validated() {
    for ok in [
        "GPU",
        "gpu.1",
        "auto",
        "openvino:npu",
        "ort:cuda:1",
        " ort:coreml ",
    ] {
        let cli = Cli::try_parse_from(["x", "--device", ok]).unwrap();
        assert_eq!(cli.device.as_deref(), Some(ok.trim()));
    }
    for bad in ["G P U", "ort:gpu", "xpu", ""] {
        assert!(
            Cli::try_parse_from(["x", "--device", bad]).is_err(),
            "{bad:?}"
        );
    }
}

#[test]
fn access_flags_are_merged_only_when_given() {
    let cli =
        Cli::try_parse_from(["x", "--bind-address", "127.0.0.1", "--allow-remote-admin"]).unwrap();
    let mut cfg = Config::default();
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.bind_address.to_string(), "127.0.0.1");
    // The retired flag still parses (old service units pass it) and changes nothing.
    assert!(cli.allow_remote_admin);
    assert!(!cfg.allow_remote_admin);
    // Absent flags keep the config's values.
    let mut cfg = Config {
        bind_address: "::".parse().unwrap(),
        ..Default::default()
    };
    merge_cli(&mut cfg, &Cli::default());
    assert_eq!(cfg.bind_address.to_string(), "::");
    assert!(Cli::try_parse_from(["x", "--bind-address", "localhost"]).is_err());
}

#[test]
fn one_off_flags_are_not_written_back() {
    let path = temp_cfg();
    Config {
        port: 4000,
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        port: Some(5000),
        allow_remote_admin: true,
        force_cpu: true,
        save_ref_image: true,
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(cli.one_off_flags(), c.one_off_flags());
    // In memory: applied (the retired flag is not).
    assert!(c.force_cpu && c.save_ref_image);
    assert!(!c.allow_remote_admin);
    // On disk: the ordinary option is written, the one-off flags are not.
    let disk = Config::load(&path).unwrap();
    assert_eq!(disk.port, 5000);
    assert!(!disk.allow_remote_admin && !disk.force_cpu && !disk.save_ref_image);
    assert!(
        !std::fs::read_to_string(&path)
            .unwrap()
            .contains("allow_remote_admin")
    );

    // Flags alone do not rewrite an existing file; values set in the file stay.
    let file = Config {
        force_cpu: true,
        ..Default::default()
    };
    file.save(&path).unwrap();
    let before = std::fs::read(&path).unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        save_ref_image: true,
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(cli.one_off_flags(), [false, true], "only what was typed");
    assert!(c.save_ref_image && c.force_cpu);
    assert_eq!(std::fs::read(&path).unwrap(), before);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn default_model_flag_is_merged() {
    let cli = Cli::try_parse_from(["x", "--default-model", "yolo26s"]).unwrap();
    let mut cfg = Config::default();
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.default_model.as_deref(), Some("yolo26s"));
    let mut cfg = Config {
        default_model: Some("a".into()),
        ..Default::default()
    };
    merge_cli(&mut cfg, &Cli::default());
    assert_eq!(cfg.default_model.as_deref(), Some("a"));
    let cli = Cli::try_parse_from(["x", "download-models", "--all", "--add-to-config"]).unwrap();
    assert!(matches!(
        cli.command,
        Some(Command::DownloadModels {
            add_to_config: true,
            ..
        })
    ));
}

#[test]
fn absent_option_keeps_file_value() {
    let path = temp_cfg();
    let file = Config {
        port: 4000,
        confidence_threshold: 0.7,
        force_cpu: true,
        ..Default::default()
    };
    file.save(&path).unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        ..Default::default()
    };
    let (c, p) = resolve_config(&cli).unwrap();
    assert_eq!(p, path);
    assert_eq!(c, file);
}

#[test]
fn given_option_overrides_and_is_written_back() {
    let path = temp_cfg();
    Config {
        port: 4000,
        confidence_threshold: 0.7,
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        port: Some(5000),
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c.port, 5000);
    assert_eq!(c.confidence_threshold, 0.7);
    assert_eq!(Config::load(&path).unwrap().port, 5000);
}

#[test]
fn model_is_appended_when_not_configured() {
    let path = temp_cfg();
    let existing = ModelConfig {
        name: Some("old".into()),
        path: "models/old.xml".into(),
        enabled: false,
        ..Default::default()
    };
    let other = ModelConfig {
        name: Some("other".into()),
        path: "models/other.onnx".into(),
        ..Default::default()
    };
    Config {
        models: vec![existing.clone(), other.clone()],
        default_model: Some("other".into()),
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        model: Some("models/new.onnx".into()),
        family: Some(ModelFamilyKind::Yolo5),
        classes: Some("c.yaml".into()),
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    let cwd = std::env::current_dir().unwrap();
    // The other entries are kept as they were (CO-01), the new one is appended enabled.
    assert_eq!(c.models.len(), 3);
    assert_eq!(c.models[0], existing);
    assert_eq!(c.models[1], other);
    assert_eq!(c.default_model.as_deref(), Some("other"));
    assert_eq!(c.models[2].path, cwd.join("models/new.onnx"));
    assert_eq!(c.models[2].family, ModelFamilyKind::Yolo5);
    assert_eq!(c.models[2].classes, Some(cwd.join("c.yaml")));
    assert!(c.models[2].enabled);
    assert_eq!(Config::load(&path).unwrap(), c);

    // Already present: list is untouched, and the file is not rewritten.
    let before = std::fs::metadata(&path).unwrap().modified().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    let cli = Cli {
        config: Some(path.clone()),
        model: Some("models/new.onnx".into()),
        ..Default::default()
    };
    let (c2, _) = resolve_config(&cli).unwrap();
    assert_eq!(c2.models, c.models);
    assert_eq!(
        std::fs::metadata(&path).unwrap().modified().unwrap(),
        before
    );

    // A new file whose stem is taken by another entry gets a distinct name.
    let mut cfg = c2.clone();
    let cli = Cli {
        model: Some(cwd.join("elsewhere/old.xml")),
        ..Default::default()
    };
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.models.len(), 4);
    assert_eq!(cfg.models[3].name.as_deref(), Some("old-2"));
    assert!(cfg.validate().is_ok());
}

#[test]
fn model_matches_a_relative_config_entry() {
    // A relative entry (what `download-models --add-to-config` writes) resolves under
    // `download_dir`; `--model` with the same file enables it instead of adding a copy.
    let root = std::env::temp_dir().join(format!("bo_cli_root_{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(root.join("models")).unwrap();
    std::fs::write(root.join("models/IPcam-general.onnx"), b"x").unwrap();
    let mut cfg = Config {
        download_dir: Some(root.clone()),
        models: vec![
            ModelConfig {
                name: Some("IPcam-general".into()),
                path: "models/IPcam-general.onnx".into(),
                enabled: false,
                ..Default::default()
            },
            ModelConfig {
                name: Some("b".into()),
                path: "models/b.onnx".into(),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let before = cfg.clone();
    // The CLI path as `absolutized` makes it from the install dir (with a `.` segment that
    // only canonicalization removes).
    let cli = Cli {
        model: Some(root.join(".").join("models/IPcam-general.onnx")),
        ..Default::default()
    };
    merge_cli(&mut cfg, &cli);
    assert_eq!(cfg.models.len(), 2);
    assert!(cfg.models[0].enabled);
    assert_eq!(cfg.models[0].path, before.models[0].path);
    assert_eq!(cfg.models[1], before.models[1]);
    std::fs::remove_dir_all(&root).ok();
}

#[test]
fn invalid_cli_value_is_rejected_and_not_written() {
    let path = temp_cfg();
    Config {
        port: 4000,
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        confidence_threshold: Some(7.0),
        ..Default::default()
    };
    let err = format!("{:#}", resolve_config(&cli).unwrap_err());
    assert!(err.contains("confidence_threshold"), "{err}");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
    let cli = Cli {
        config: Some(path.clone()),
        worker_queue_size: Some(usize::MAX),
        ..Default::default()
    };
    assert!(resolve_config(&cli).is_err());
    assert_eq!(std::fs::read_to_string(&path).unwrap(), text);
}

#[test]
fn cli_paths_are_absolutized_against_cwd() {
    let base = if cfg!(windows) {
        PathBuf::from(r"C:\work")
    } else {
        PathBuf::from("/work")
    };
    let other_abs = if cfg!(windows) {
        PathBuf::from(r"D:\abs\m.xml")
    } else {
        PathBuf::from("/abs/m.xml")
    };
    let cli = Cli::try_parse_from([
        "x",
        "--model",
        "target/release/models/ipcam-bird.onnx",
        "--classes",
        "c.yaml",
        "--cache-dir",
        "target/release/cache",
        "--log-path",
        "logs",
        "--save-image-path",
        "imgs",
        "--openvino-dir",
        "ov",
        "--onnxruntime-dir",
        "ort",
        "--config",
        "cfg.json",
    ])
    .unwrap()
    .absolutized(&base);
    assert_eq!(
        cli.model.as_deref(),
        Some(base.join("target/release/models/ipcam-bird.onnx").as_path())
    );
    assert_eq!(cli.classes, Some(base.join("c.yaml")));
    assert_eq!(
        cli.cache_dir.as_deref().map(PathBuf::from),
        Some(base.join("target/release/cache"))
    );
    assert_eq!(cli.log_path, Some(base.join("logs")));
    assert_eq!(cli.save_image_path, Some(base.join("imgs")));
    assert_eq!(cli.openvino_dir, Some(base.join("ov")));
    assert_eq!(cli.onnxruntime_dir, Some(base.join("ort")));
    assert_eq!(cli.config, Some(base.join("cfg.json")));

    // Absolute paths, empty cache dir (= disabled) and absent options are unchanged.
    let cli = Cli {
        model: Some(other_abs.clone()),
        cache_dir: Some(String::new()),
        ..Default::default()
    }
    .absolutized(&base);
    assert_eq!(cli.model, Some(other_abs));
    assert_eq!(cli.cache_dir.as_deref(), Some(""));
    assert_eq!(cli.log_path, None);

    // Merged into the config, the absolute path survives `resolve_path` (no exe-dir join).
    let mut cfg = Config::default();
    let cli = Cli::try_parse_from(["x", "--model", "m/a.onnx", "--cache-dir", "cache"])
        .unwrap()
        .absolutized(&base);
    merge_cli(&mut cfg, &cli);
    assert_eq!(
        crate::resolve_path(&cfg.models[0].path),
        base.join("m/a.onnx")
    );
    assert_eq!(cfg.cache_dir_path(), Some(base.join("cache")));

    // Subcommand paths too.
    let cli = Cli::try_parse_from(["x", "download-models", "--name", "a", "--dir", "d"])
        .unwrap()
        .absolutized(&base);
    match cli.command {
        Some(Command::DownloadModels { dir, .. }) => assert_eq!(dir, Some(base.join("d"))),
        _ => panic!("wrong command"),
    }
}

#[test]
fn missing_config_uses_defaults_and_creates_file() {
    let path = temp_cfg();
    let cli = Cli {
        config: Some(path.clone()),
        ..Default::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c, Config::default());
    assert!(path.exists());
}

#[test]
fn version_includes_sha_and_build_date() {
    let v = long_version_str();
    assert!(v.starts_with(crate::VERSION), "{v}");
    assert!(
        v.contains(crate::GIT_SHA) && v.contains(crate::BUILD_DATE),
        "{v}"
    );
    let err = Cli::try_parse_from(["x", "--version"]).unwrap_err();
    assert_eq!(err.kind(), clap::error::ErrorKind::DisplayVersion);
    assert!(err.to_string().contains(v), "{err}");
}

/// A first start with the one-off flags and no models: `resolve_config`, then the seed,
/// as the service's start does. Memory keeps them for this run, the file never gets them.
#[test]
fn a_first_start_with_one_off_flags_does_not_save_them() {
    let flags = |c: &Config| (c.force_cpu, c.save_ref_image);
    for existing in [false, true] {
        let path = temp_cfg();
        if existing {
            Config::default().save(&path).unwrap();
        }
        let cli = Cli {
            config: Some(path.clone()),
            force_cpu: true,
            save_ref_image: true,
            ..Default::default()
        };
        let (mut c, _) = resolve_config(&cli).unwrap();
        assert!(seed_default_model(&mut c, &path));
        assert_eq!(flags(&c), (true, true), "this run");
        let disk = Config::load(&path).unwrap();
        assert_eq!(disk.models.len(), 1, "the seed is saved");
        assert_eq!(flags(&disk), (false, false), "existing: {existing}");
    }
}

/// The seed keeps what the file itself says: these are no one-offs. A retired
/// `allow_remote_admin` of an old file is read, and dropped by the write.
#[test]
fn the_seed_keeps_flags_the_file_holds() {
    let path = temp_cfg();
    std::fs::write(
        &path,
        r#"{"allow_remote_admin": true, "save_ref_image": true, "models": []}"#,
    )
    .unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        ..Default::default()
    };
    let (mut c, p) = resolve_config(&cli).unwrap();
    assert!(
        c.allow_remote_admin,
        "read for the start's warning and token rotation"
    );
    let w = retired_remote_admin_warning(&c, &p).unwrap();
    assert!(
        w.contains("no longer used") && w.contains("setup-code"),
        "{w}"
    );
    assert!(retired_remote_admin_warning(&Config::default(), &p).is_none());
    assert!(seed_default_model(&mut c, &path));
    let disk = Config::load(&path).unwrap();
    assert!(disk.save_ref_image && !disk.force_cpu);
    assert!(!disk.allow_remote_admin);
}

#[test]
fn the_seeded_model_note_names_its_license() {
    assert_eq!(
        seeded_model_note(crate::config::DEFAULT_MODEL_NAME, true),
        "default model IPcam-general (license: AGPL-3.0) added to the config; its weights \
             download now"
    );
    assert!(seeded_model_note("IPcam-general", false).contains("auto_download is off"));
    assert!(seeded_model_note("no-such-model", true).contains("license: unknown"));
}

#[test]
fn seed_default_model_fills_and_saves_an_empty_config() {
    let path = temp_cfg();
    let mut c = Config::default();
    assert!(seed_default_model(&mut c, &path));
    assert_eq!(c.models.len(), 1);
    assert_eq!(
        c.models[0].name.as_deref(),
        Some(crate::config::DEFAULT_MODEL_NAME)
    );
    assert_eq!(Config::load(&path).unwrap().models, c.models);
    // A config with models is left alone.
    assert!(!seed_default_model(&mut c, &path));
    assert_eq!(c.models.len(), 1);
}

/// S2b review: the service's start loads a config with nothing to move without the config
/// lock, so a command holding it (an `add-model`, a `train` job's save) never delays it.
#[test]
fn a_service_start_with_nothing_to_move_takes_no_lock() {
    let path = temp_cfg();
    let current = format!(
        r#"{{"format": {}, "port": 4000, "max_image_pixels": 50000000}}"#,
        crate::config::CONFIG_FORMAT
    );
    std::fs::write(&path, &current).unwrap();
    let held = crate::config_file::lock(&path, std::time::Duration::from_secs(1)).unwrap();
    let t0 = std::time::Instant::now();
    let c = upgrade_service_config(&path).unwrap();
    assert!(
        t0.elapsed() < std::time::Duration::from_secs(5),
        "waited {:?} for the lock",
        t0.elapsed()
    );
    assert_eq!((c.port, c.max_image_pixels), (4000, 50_000_000));
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        current,
        "not written"
    );
    drop(held);
    std::fs::remove_dir_all(path.parent().unwrap()).ok();
}

/// S2b: a config of an older format holding the old `max_image_pixels` default is written in
/// the current format at the start (the service's and the command line's), so the move
/// happens and is logged once; a file of the current format is not rewritten.
#[test]
fn a_start_writes_an_older_format_once() {
    // With the byte order mark some Windows editors write first.
    let old = "\u{feff}{\"port\": 4000, \"max_image_pixels\": 50000000, \"models\": [{\"name\": \"m\", \"path\": \"m.onnx\"}]}";
    let path = temp_cfg();
    std::fs::write(&path, old).unwrap();
    let exe_dir = path.parent().unwrap().to_path_buf();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert_eq!(c.max_image_pixels, crate::image::MAX_IMAGE_PIXELS_DEFAULT);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(crate::config::format_moves(&text).is_empty(), "{text}");
    assert_eq!(Config::load(&path).unwrap().port, 4000);
    // The command line's start.
    let path = temp_cfg();
    std::fs::write(&path, old).unwrap();
    let cli = Cli {
        config: Some(path.clone()),
        ..Cli::default()
    };
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c.max_image_pixels, crate::image::MAX_IMAGE_PIXELS_DEFAULT);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(crate::config::format_moves(&text).is_empty(), "{text}");
    // This format: left as it is, the user's 50000000 included.
    let mine = format!(
        r#"{{"format": {}, "max_image_pixels": 50000000}}"#,
        crate::config::CONFIG_FORMAT
    );
    std::fs::write(&path, &mine).unwrap();
    let (c, _) = resolve_config(&cli).unwrap();
    assert_eq!(c.max_image_pixels, 50_000_000);
    assert_eq!(
        std::fs::read_to_string(&path).unwrap(),
        mine,
        "not rewritten"
    );
}

/// CO-05: the service's first start (no file) and a service config with an empty models
/// list both get the default model, so the server binds and serves the UI.
#[test]
fn service_config_is_seeded_with_the_default_model() {
    let path = temp_cfg();
    let exe_dir = path.parent().unwrap().to_path_buf();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert_eq!(c.log_level, LogLevel::Info);
    assert_eq!(c.log_path.as_deref(), Some(Path::new(SERVICE_LOG_DIR)));
    assert_eq!(c.models.len(), 1);
    assert!(crate::config::validate_config(&c).is_ok());
    assert_eq!(Config::load(&path).unwrap().models.len(), 1);
    let path = temp_cfg();
    Config {
        port: 4000,
        ..Default::default()
    }
    .save(&path)
    .unwrap();
    let c = for_service_at(&path).unwrap();
    assert_eq!((c.port, c.models.len()), (4000, 1));
}

/// A service config created next to the exe keeps today's relative defaults.
#[test]
fn service_config_in_the_exe_dir_keeps_relative_defaults() {
    let path = temp_cfg();
    let dir = path.parent().unwrap().to_path_buf();
    // A differently spelled path to the same folder still counts as the exe dir.
    let exe_dir = dir.join(".").join("sub").join("..");
    std::fs::create_dir_all(dir.join("sub")).unwrap();
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    let d = Config::default();
    assert_eq!(c.log_path.as_deref(), Some(Path::new(SERVICE_LOG_DIR)));
    assert_eq!(c.cache_dir, d.cache_dir);
    assert_eq!(c.download_dir, None);
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.download_dir, None);
    assert_eq!(saved.cache_dir, d.cache_dir);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A service config created outside the exe dir (`--config`, MSI data folder) keeps its
/// downloads, cache and logs next to it; the folder is created when missing.
#[test]
fn service_config_outside_the_exe_dir_keeps_data_next_to_it() {
    let root = temp_cfg().parent().unwrap().to_path_buf();
    let exe_dir = root.join("app");
    std::fs::create_dir_all(&exe_dir).unwrap();
    let data = root.join("data").join("nested");
    let path = data.join("cfg.json");
    let c = for_service_at_in(&path, &exe_dir).unwrap();
    assert!(path.is_file());
    assert_eq!(c.log_level, LogLevel::Info);
    assert_eq!(c.download_dir.as_deref(), Some(data.as_path()));
    assert_eq!(c.log_path, Some(data.join(SERVICE_LOG_DIR)));
    assert_eq!(PathBuf::from(&c.cache_dir), data.join("cache"));
    // Everything resolves under that folder, not the exe dir.
    assert_eq!(c.data_root(), data);
    assert_eq!(c.cache_dir_path(), Some(data.join("cache")));
    assert_eq!(
        c.data_path(Path::new("models/x.onnx")),
        data.join("models/x.onnx")
    );
    assert_eq!(
        c.ort_options().default_dir,
        Some(data.join(crate::backend::libs::ORT_DIR_NAME))
    );
    std::fs::create_dir_all(data.join(crate::backend::libs::BUNDLED_DIR_NAME)).unwrap();
    assert_eq!(
        c.openvino_dir_effective(),
        Some(data.join(crate::backend::libs::BUNDLED_DIR_NAME))
    );
    assert!(crate::config::validate_config(&c).is_ok());
    let saved = Config::load(&path).unwrap();
    assert_eq!(saved.download_dir, c.download_dir);
    assert_eq!(saved.cache_dir, c.cache_dir);
    assert_eq!(saved.log_path, c.log_path);
    // An existing file is loaded as is (no seeding of paths).
    let c2 = for_service_at_in(&path, &data).unwrap();
    assert_eq!(c2.download_dir, c.download_dir);
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn service_default_config_compares_directories() {
    let exe = Path::new(if cfg!(windows) {
        r"C:\nonexistent-bop\app"
    } else {
        "/nonexistent-bop/app"
    });
    let c = service_default_config(exe, exe);
    assert_eq!((c.download_dir, c.cache_dir.as_str()), (None, "cache"));
    let other = exe.parent().unwrap().join("data");
    let c = service_default_config(&other, exe);
    assert_eq!(c.download_dir.as_deref(), Some(other.as_path()));
    assert_eq!(c.log_path, Some(other.join("logs")));
    assert_eq!(c.log_level, LogLevel::Info);
}

#[test]
fn service_config_arg_parses_both_spellings() {
    let exe = Path::new(if cfg!(windows) { r"C:\bop" } else { "/bop" });
    let abs = if cfg!(windows) {
        r"D:\data\cfg.json"
    } else {
        "/data/cfg.json"
    };
    let none: [&str; 0] = [];
    assert_eq!(service_config_arg(none, exe).unwrap(), None);
    assert_eq!(service_config_arg(["--version"], exe).unwrap(), None);
    assert_eq!(
        service_config_arg(["--config", abs], exe).unwrap(),
        Some(PathBuf::from(abs))
    );
    assert_eq!(
        service_config_arg([format!("--config={abs}")], exe).unwrap(),
        Some(PathBuf::from(abs))
    );
    // Relative paths resolve against the exe dir (the service cwd is System32).
    assert_eq!(
        service_config_arg(["-V", "--config", "conf/c.json"], exe).unwrap(),
        Some(exe.join("conf/c.json"))
    );
    assert_eq!(
        service_config_arg(["--config=c.json", "--other"], exe).unwrap(),
        Some(exe.join("c.json"))
    );
    // A path with spaces arrives as one argument.
    assert_eq!(
        service_config_arg(["--config", "my dir/c.json"], exe).unwrap(),
        Some(exe.join("my dir/c.json"))
    );
    // `--configx` is not the flag.
    assert_eq!(service_config_arg(["--configx=a"], exe).unwrap(), None);
    for bad in [
        vec!["--config"],
        vec!["--config="],
        vec!["--config", ""],
        vec!["--config", "a", "--config=b"],
    ] {
        let e = service_config_arg(bad.clone(), exe)
            .unwrap_err()
            .to_string();
        assert!(e.contains("--config"), "{bad:?}: {e}");
    }
}

#[test]
fn thresholds_that_block_every_detection_are_reported() {
    let mut c = Config::default();
    c.models.push(crate::config::ModelConfig {
        name: Some("a".into()),
        ..Default::default()
    });
    c.models.push(crate::config::ModelConfig {
        name: Some("b".into()),
        confidence_threshold: Some(0.5),
        ..Default::default()
    });
    assert!(blocking_thresholds(&c).is_empty());
    c.confidence_threshold = 1.0;
    assert_eq!(
        blocking_thresholds(&c),
        [("confidence_threshold".to_string(), 1.0)]
    );
    // Model b overrides the global one; a 1.0 override is reported for b alone.
    c.confidence_threshold = 0.5;
    c.models[1].confidence_threshold = Some(1.0);
    assert_eq!(
        blocking_thresholds(&c),
        [("model 'b' confidence_threshold".to_string(), 1.0)]
    );
    // A disabled model does not count; a global 1.0 with every model overriding neither.
    c.models[1].enabled = false;
    assert!(blocking_thresholds(&c).is_empty());
    c.confidence_threshold = 1.0;
    c.models[0].confidence_threshold = Some(0.4);
    assert!(blocking_thresholds(&c).is_empty());
    // A device profile at 1.0 blocks on that device; below 1 it does not.
    c.models[0]
        .device_thresholds
        .insert("ort:coreml".into(), 0.99);
    assert!(blocking_thresholds(&c).is_empty());
    c.models[0]
        .device_thresholds
        .insert("ort:coreml".into(), 1.0);
    assert_eq!(
        blocking_thresholds(&c),
        [(
            "model 'a' confidence profile for ort:coreml".to_string(),
            1.0
        )]
    );
    c.models[1]
        .device_thresholds
        .insert("openvino:cpu".into(), 1.0);
    assert_eq!(blocking_thresholds(&c).len(), 1, "b is disabled");
}

/// RA-024: a line queued on the non-blocking file writer reaches the file once
/// `flush_logs` returns, with no `LogReloadHandle` dropped (the forced-exit paths run no
/// destructors), and a second call is a no-op.
#[test]
fn flush_logs_writes_the_queued_tail() {
    #[derive(Clone, Default)]
    struct Sink(Arc<std::sync::Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            // Slow, so the line is still queued when `flush_logs` starts.
            std::thread::sleep(std::time::Duration::from_millis(50));
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let sink = Sink::default();
    let (mut writer, guard) = tracing_appender::non_blocking(sink.clone());
    keep_log_guard(guard);
    for i in 0..5 {
        std::io::Write::write_all(&mut writer, format!("line {i}\n").as_bytes()).unwrap();
    }
    flush_logs();
    let text = String::from_utf8(sink.0.lock().unwrap().clone()).unwrap();
    assert!(text.ends_with("line 4\n"), "{text:?}");
    assert!(LOG_GUARD.lock().unwrap().is_none());
    flush_logs();
}

/// N39: the handle has `log_path` as the config spells it, or a relative one would wait for a
/// process restart for ever.
#[test]
fn the_log_handle_knows_what_was_opened() {
    if !crate::test_dirs::in_own_process("cli::tests::the_log_handle_knows_what_was_opened") {
        return;
    }
    let relative = PathBuf::from(format!("log-test-{}", uuid::Uuid::new_v4()));
    let log = init_logging_opts(LogLevel::Info, Some(&relative), LogFormat::Json, None);
    let dir = crate::resolve_path(&relative);
    let made = dir.is_dir();
    flush_logs();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(made);
    assert_eq!(*log.unwrap().opened(), (Some(relative), LogFormat::Json));
}

#[test]
fn set_level_tracks_the_current_level() {
    let h = LogReloadHandle::detached(LogLevel::Info);
    assert_eq!(h.level(), LogLevel::Info);
    h.set_level(LogLevel::Warn).unwrap();
    assert_eq!(h.level(), LogLevel::Warn);
    h.set_level(LogLevel::Debug).unwrap();
    h.set_level(LogLevel::Debug).unwrap();
    assert_eq!(h.clone().level(), LogLevel::Debug);
}

/// The config is read once the level's lock is held: a caller that had to wait for it sets what
/// the store holds by then, not what it held before.
#[test]
fn the_log_follows_the_newest_config() {
    use crate::config_store::ConfigStore;
    use crate::sync::LockExt;
    let _zone = crate::clock::TEST_LOCK.lock_recover();
    let zone_before = crate::clock::zone();
    let path = temp_cfg();
    let store = ConfigStore::new(Config::default(), path.clone());
    let log = LogReloadHandle::detached(LogLevel::Info);
    std::thread::scope(|s| {
        let other = log.level.lock_recover();
        let waits = s.spawn(|| log.follow(&store).unwrap());
        std::thread::sleep(std::time::Duration::from_millis(200));
        let edit = |c: &mut Config| {
            c.log_level = LogLevel::Debug;
            c.timezone = "Asia/Tokyo".parse()?;
            Ok(())
        };
        store.update("test", edit).unwrap();
        drop(other);
        waits.join().unwrap();
    });
    let zone = crate::clock::set(zone_before);
    assert_eq!(log.level(), LogLevel::Debug);
    assert_eq!(zone, store.read().timezone);
    let _ = std::fs::remove_file(&path);
}

/// CO-11: an unusable log directory is an error of the appender only; the caller falls
/// back to stdout.
#[cfg(unix)]
#[test]
fn unusable_log_dir_is_reported_not_panicking() {
    let dir = temp_cfg().with_file_name("a-file");
    std::fs::write(&dir, "x").unwrap();
    let err = format!(
        "{:#}",
        file_appender(&dir.join("logs"), LogFormat::Text)
            .err()
            .unwrap()
    );
    assert!(err.contains("could not create the log directory"), "{err}");
    let ok = temp_cfg().with_file_name("logs");
    assert!(file_appender(&ok, LogFormat::Text).is_ok());
    assert!(ok.is_dir());
    let _ = std::fs::remove_dir_all(ok.parent().unwrap());
    let _ = std::fs::remove_dir_all(dir.parent().unwrap());
}

mod log_file_bounds {
    use super::super::log_files::{LogFiles, PREFIX, path_of};
    use super::super::*;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{Duration, SystemTime};

    /// A log folder, removed when dropped.
    struct Dir(PathBuf);
    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    fn dir() -> Dir {
        let d = std::env::temp_dir().join(format!("bop-logs-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        Dir(d)
    }

    const DAY: u64 = 86_400;
    /// Day number (since 1970) of the tests' "today" (2026-11-07).
    const TODAY_NUM: i64 = 20_764;

    /// The date `n` days from the tests' "today" (the UTC zone's).
    fn day(n: i64) -> chrono::NaiveDate {
        chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap()
            + chrono::TimeDelta::days(TODAY_NUM + n)
    }

    fn utc() -> log_files::ZoneFn {
        Box::new(|| crate::clock::Zone::Utc)
    }

    /// A clock at `TODAY_NUM` + the seconds in the returned cell.
    fn clock() -> (log_files::Clock, Arc<AtomicU64>) {
        let offset = Arc::new(AtomicU64::new(3600));
        let o = offset.clone();
        let clock: log_files::Clock = Box::new(move || {
            SystemTime::UNIX_EPOCH
                + Duration::from_secs(TODAY_NUM as u64 * DAY + o.load(Ordering::Relaxed))
        });
        (clock, offset)
    }

    fn limits(files: usize, total: u64, per_file: u64) -> log_files::Limits {
        log_files::Limits {
            files,
            total,
            per_file,
            error_reserve: 0,
        }
    }

    fn names(d: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn todays_file_has_the_dated_name() {
        assert_eq!(
            path_of(Path::new("x"), day(0)),
            Path::new("x").join("blue_onyx_prism.log.2026-11-07")
        );
        assert_eq!(PREFIX, "blue_onyx_prism.log");
    }

    /// M8: old days go past the count and past the total, today's file never; other files in
    /// the folder are left alone.
    #[test]
    fn the_oldest_files_go_past_the_count_and_the_total() {
        let d = dir();
        for back in 1..=20 {
            std::fs::write(path_of(&d.0, day(-back)), [b'x'; 10]).unwrap();
        }
        std::fs::write(d.0.join("stdout.log"), "keep").unwrap();
        std::fs::write(d.0.join(PREFIX), "keep").unwrap();
        let (c, _) = clock();
        let _f = LogFiles::open(&d.0, limits(5, 1_000_000, 1000), false, c, utc()).unwrap();
        let want: Vec<String> = [
            PREFIX.to_string(),
            format!("{PREFIX}.2026-11-03"),
            format!("{PREFIX}.2026-11-04"),
            format!("{PREFIX}.2026-11-05"),
            format!("{PREFIX}.2026-11-06"),
            format!("{PREFIX}.2026-11-07"),
            "stdout.log".to_string(),
        ]
        .into();
        assert_eq!(names(&d.0), want);

        // By size: today (10 bytes) + two days of 10 fit in 35, a third does not.
        std::fs::write(path_of(&d.0, day(0)), [b'x'; 10]).unwrap();
        let (c, _) = clock();
        let _f = LogFiles::open(&d.0, limits(14, 35, 1000), false, c, utc()).unwrap();
        assert_eq!(names(&d.0).len(), 3 + 2, "{:?}", names(&d.0));
        assert!(path_of(&d.0, day(-2)).exists() && !path_of(&d.0, day(-3)).exists());

        // Today alone over the total: kept, everything older goes.
        std::fs::write(path_of(&d.0, day(0)), [b'x'; 100]).unwrap();
        let (c, _) = clock();
        let _f = LogFiles::open(&d.0, limits(14, 35, 1000), false, c, utc()).unwrap();
        assert!(path_of(&d.0, day(0)).exists());
        assert!(!path_of(&d.0, day(-1)).exists());
    }

    /// M8: one day's file stops at its cap with one line saying so, also across a restart,
    /// and the next day starts a new file.
    #[test]
    fn a_day_file_stops_at_its_cap_and_the_next_day_starts_fresh() {
        let d = dir();
        let (c, offset) = clock();
        let mut f = LogFiles::open(&d.0, limits(14, 1_000_000, 100), false, c, utc()).unwrap();
        let line = [b'a'; 29].iter().chain(b"\n").copied().collect::<Vec<u8>>();
        for _ in 0..5 {
            assert_eq!(
                f.write(&line).unwrap(),
                30,
                "a dropped line still counts as written"
            );
        }
        f.flush().unwrap();
        let today = std::fs::read_to_string(path_of(&d.0, day(0))).unwrap();
        let lines: Vec<&str> = today.lines().collect();
        assert_eq!(lines.len(), 4, "{today}");
        assert!(
            lines[3].contains("WARN") && lines[3].contains("reached 0 MB"),
            "{today}"
        );
        let size = today.len();

        // A restart the same day: still full.
        let (c, _) = clock();
        let mut again = LogFiles::open(&d.0, limits(14, 1_000_000, 100), false, c, utc()).unwrap();
        again.write_all(&line).unwrap();
        assert_eq!(std::fs::read(path_of(&d.0, day(0))).unwrap().len(), size);

        // Tomorrow: a new file; yesterday's ends with the count of lines it dropped.
        offset.store(DAY + 60, Ordering::Relaxed);
        f.write_all(&line).unwrap();
        f.flush().unwrap();
        assert_eq!(std::fs::read(path_of(&d.0, day(1))).unwrap(), line);
        let yesterday = std::fs::read_to_string(path_of(&d.0, day(0))).unwrap();
        assert_eq!(yesterday.get(..size), Some(today.as_str()));
        let tail: Vec<&str> = yesterday.get(size..).unwrap().lines().collect();
        assert_eq!(tail.len(), 1, "{yesterday}");
        assert!(tail[0].contains("WARN") && tail[0].contains("2 lines were dropped"));
        assert!(!f.capped(), "a new day has room");
    }

    /// A text line as the fmt layer writes it.
    fn text_line(level: &str, n: usize) -> Vec<u8> {
        format!(
            "2026-11-07T01:00:00.000Z {level:>5} blue_onyx_prism::x: {}\n",
            "m".repeat(n)
        )
        .into_bytes()
    }

    #[test]
    fn the_level_is_read_from_text_and_json_lines() {
        assert!(log_files::is_error(&text_line("ERROR", 3), false));
        assert!(!log_files::is_error(&text_line("WARN", 3), false));
        assert!(!log_files::is_error(&text_line("INFO", 3), false));
        assert!(!log_files::is_error(
            b"2026-11-07T01:00:00.000Z  WARN x: ERROR in text\n",
            false
        ));
        assert!(!log_files::is_error(b"", false));
        let json = |level: &str| {
            format!(
                "{{\"timestamp\":\"2026-11-07T01:00:00.000+08:00\",\"level\":\"{level}\",\
                     \"fields\":{{\"message\":\"\\\"level\\\":\\\"ERROR\\\"\"}}}}\n"
            )
        };
        assert!(log_files::is_error(json("ERROR").as_bytes(), true));
        assert!(!log_files::is_error(json("WARN").as_bytes(), true));
    }

    /// RA-117: past the cap, ERROR lines still go in (up to the reserve), others are dropped
    /// and counted, the flag says so, and a stop ends the file with the count.
    #[test]
    fn errors_pass_the_cap_up_to_the_reserve_and_the_drops_are_counted() {
        for json in [false, true] {
            let d = dir();
            let flag: &'static AtomicBool = Box::leak(Box::new(AtomicBool::new(false)));
            let (c, _) = clock();
            let lim = log_files::Limits {
                error_reserve: 1000,
                ..limits(14, 1_000_000, 300)
            };
            let mut f = LogFiles::open(&d.0, lim, json, c, utc())
                .unwrap()
                .reporting_to(flag);
            let (warn, error) = if json {
                let l = |level: &str| {
                    format!(
                        "{{\"timestamp\":\"t\",\"level\":\"{level}\",\"fields\":{{\"m\":\"{}\"}}}}\n",
                        "m".repeat(40)
                    )
                    .into_bytes()
                };
                (l("WARN"), l("ERROR"))
            } else {
                (text_line("WARN", 40), text_line("ERROR", 40))
            };
            while !f.capped() {
                f.write_all(&warn).unwrap();
            }
            assert!(flag.load(Ordering::Relaxed), "capped is published");
            let at_cap = std::fs::read(path_of(&d.0, day(0))).unwrap().len();
            f.write_all(&warn).unwrap();
            f.write_all(&error).unwrap();
            f.flush().unwrap();
            let body = std::fs::read(path_of(&d.0, day(0))).unwrap();
            assert_eq!(
                body.len(),
                at_cap + error.len(),
                "the error went in, the warning not"
            );
            assert!(body.ends_with(&error));
            // Errors stop at the reserve too.
            for _ in 0..100 {
                f.write_all(&error).unwrap();
            }
            f.flush().unwrap();
            let full = std::fs::read(path_of(&d.0, day(0))).unwrap().len() as u64;
            assert!(full <= 300 + 1000, "{full}");
            assert!(
                full + error.len() as u64 > 300 + 1000,
                "the reserve was used: {full}"
            );
            drop(f);
            let text = std::fs::read_to_string(path_of(&d.0, day(0))).unwrap();
            let last = text.lines().last().unwrap();
            assert!(last.contains("lines were dropped"), "{last}");
            if json {
                let v: serde_json::Value = serde_json::from_str(last).unwrap();
                assert_eq!(v["level"], "WARN");
            }
        }
    }

    /// RA-117: on day 3 of a fault that caps every day, the total keeps the day it began and
    /// drops the day between, not the reverse; with no fault, the newest days stay.
    #[test]
    fn the_day_a_lasting_fault_began_outlives_its_repeats() {
        let d = dir();
        // Cap 100, total 250: today + one more capped day fit, not two.
        let lim = limits(14, 250, 100);
        std::fs::write(path_of(&d.0, day(-3)), [b'x'; 10]).unwrap();
        std::fs::write(path_of(&d.0, day(-2)), [b'x'; 100]).unwrap(); // the fault began
        std::fs::write(path_of(&d.0, day(-1)), [b'x'; 99]).unwrap(); // within 1% counts
        std::fs::write(path_of(&d.0, day(0)), [b'x'; 100]).unwrap();
        let (c, _) = clock();
        let f = LogFiles::open(&d.0, lim, false, c, utc()).unwrap();
        assert!(f.capped());
        assert!(path_of(&d.0, day(-2)).exists(), "the onset stays");
        assert!(!path_of(&d.0, day(-1)).exists(), "a repeat goes");
        assert!(
            path_of(&d.0, day(-3)).exists(),
            "a small older day still fits"
        );
        drop(f);

        // Today not capped: newest first as before.
        let d = dir();
        std::fs::write(path_of(&d.0, day(-2)), [b'x'; 100]).unwrap();
        std::fs::write(path_of(&d.0, day(-1)), [b'x'; 100]).unwrap();
        std::fs::write(path_of(&d.0, day(0)), [b'x'; 10]).unwrap();
        let (c, _) = clock();
        let _f = LogFiles::open(&d.0, limits(14, 150, 100), false, c, utc()).unwrap();
        assert!(path_of(&d.0, day(-1)).exists());
        assert!(!path_of(&d.0, day(-2)).exists());
    }

    /// The file's date is the zone's: 22:00 UTC is already tomorrow in +08:00, and a change of
    /// zone starts that date's file; today's (the open) file is never pruned.
    #[test]
    fn the_file_date_follows_the_zone() {
        let d = dir();
        let (c, offset) = clock();
        offset.store(22 * 3600, Ordering::Relaxed);
        let zone = Arc::new(std::sync::Mutex::new(crate::clock::Zone::Utc));
        let z = zone.clone();
        let mut f = LogFiles::open(
            &d.0,
            limits(1, 1_000_000, 1000),
            false,
            c,
            Box::new(move || *z.lock().unwrap()),
        )
        .unwrap();
        f.write_all(b"utc\n").unwrap();
        assert_eq!(std::fs::read(path_of(&d.0, day(0))).unwrap(), b"utc\n");
        *zone.lock().unwrap() = "+08:00".parse().unwrap();
        f.write_all(b"east\n").unwrap();
        f.flush().unwrap();
        assert_eq!(std::fs::read(path_of(&d.0, day(1))).unwrap(), b"east\n");
        // One file kept: the open one stays, the older goes at the next check.
        f.prune();
        assert!(path_of(&d.0, day(1)).exists() && !path_of(&d.0, day(0)).exists());
    }

    #[test]
    fn the_cap_line_of_a_json_log_is_json() {
        let d = dir();
        let (c, _) = clock();
        let mut f = LogFiles::open(&d.0, limits(14, 1_000_000, 10), true, c, utc()).unwrap();
        f.write_all(&[b'{'; 20]).unwrap();
        let text = std::fs::read_to_string(path_of(&d.0, day(0))).unwrap();
        let v: serde_json::Value = serde_json::from_str(text.trim()).unwrap();
        assert_eq!(v["level"], "WARN");
        assert!(v["fields"]["message"].as_str().unwrap().contains("dropped"));
    }

    /// The defaults the service runs with.
    #[test]
    fn default_bounds() {
        let l = log_files::Limits::default();
        assert_eq!(l.files, MAX_LOG_FILES);
        assert_eq!(l.total, 500 * 1000 * 1000);
        assert!(l.per_file < l.total);
    }
}

/// Collapse every run of whitespace (newlines included) to one space.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The Markdown row of one argument for `docs/reference/cli.md`, or `None` for clap's own
/// `--help` / `--version` and hidden arguments.
fn argument_row(arg: &clap::Arg) -> Option<String> {
    if arg.is_hide_set() || matches!(arg.get_id().as_str(), "help" | "version") {
        return None;
    }
    let takes_value = arg.get_action().takes_values();
    let value = || {
        let names: Vec<String> = arg
            .get_value_names()
            .map(|n| n.iter().map(|v| v.to_string()).collect())
            .unwrap_or_else(|| vec![arg.get_id().as_str().to_uppercase()]);
        names
            .iter()
            .map(|n| format!("<{n}>"))
            .collect::<Vec<_>>()
            .join(" ")
    };
    let name = if arg.is_positional() {
        value()
    } else {
        let mut names = Vec::new();
        if let Some(short) = arg.get_short() {
            names.push(format!("-{short}"));
        }
        if let Some(long) = arg.get_long() {
            names.push(format!("--{long}"));
        }
        let names = names.join(", ");
        if takes_value {
            format!("{names} {}", value())
        } else {
            names
        }
    };
    let help = arg.get_long_help().or(arg.get_help());
    let mut meaning = help.map(|h| one_line(&h.to_string())).unwrap_or_default();
    if takes_value {
        // clap drops the final full stop of a one-sentence doc comment: put it back before
        // the `Default` / `Values` sentences.
        if !meaning.is_empty() && !meaning.ends_with(['.', '!', '?']) {
            meaning.push('.');
        }
        let defaults: Vec<String> = arg
            .get_default_values()
            .iter()
            .map(|d| format!("`{}`", d.to_string_lossy()))
            .collect();
        if !defaults.is_empty() {
            meaning.push_str(&format!(" Default: {}.", defaults.join(", ")));
        }
        let values: Vec<String> = arg
            .get_possible_values()
            .iter()
            .filter(|v| !v.is_hide_set())
            .map(|v| format!("`{}`", v.get_name()))
            .collect();
        if !values.is_empty() {
            meaning.push_str(&format!(" Values: {}.", values.join(", ")));
        }
    }
    let escape = |t: &str| t.replace('|', "\\|");
    Some(format!(
        "| `{}` | {} |\n",
        escape(&name),
        // `<exe_dir>` in help text would render as an HTML tag.
        escape(&meaning.trim().replace('<', "\\<"))
    ))
}

/// One command's section: heading, description, option table; then its subcommands in
/// declared order. No terminal width and no `render_help()`: raw help strings only.
fn render_command(cmd: &clap::Command, path: &str, out: &mut String) {
    out.push_str(&format!("### `{path}`\n\n"));
    if let Some(about) = cmd.get_long_about().or(cmd.get_about()) {
        let paragraphs: Vec<String> = about
            .to_string()
            .split("\n\n")
            .map(one_line)
            .filter(|p| !p.is_empty())
            .collect();
        if !paragraphs.is_empty() {
            out.push_str(&paragraphs.join("\n\n"));
            out.push_str("\n\n");
        }
    }
    let rows: String = cmd.get_arguments().filter_map(argument_row).collect();
    if !rows.is_empty() {
        out.push_str("| Option | Meaning |\n|---|---|\n");
        out.push_str(&rows);
        out.push('\n');
    }
    for sub in cmd.get_subcommands() {
        if sub.is_hide_set() || sub.get_name() == "help" {
            continue;
        }
        render_command(sub, &format!("{path} {}", sub.get_name()), out);
    }
}

/// `docs/reference/cli.md` holds, between its `cli:begin` / `cli:end` lines, the text rendered
/// from the real clap command tree. `BOP_UPDATE_DOCS=1` rewrites it.
#[test]
fn cli_reference_matches_the_docs() {
    use clap::CommandFactory;
    const BEGIN: &str = "<!-- cli:begin -->\n";
    const END: &str = "<!-- cli:end -->";
    let mut rendered = String::new();
    render_command(&Cli::command(), "blue-onyx-prism", &mut rendered);
    let rendered = rendered.trim_end().to_string() + "\n";

    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("docs/reference/cli.md");
    let page = std::fs::read_to_string(&path)
        .expect("docs/reference/cli.md is readable")
        .replace("\r\n", "\n");
    let start = page.find(BEGIN).expect("cli.md has the cli:begin line") + BEGIN.len();
    let end = start
        + page[start..]
            .find(END)
            .expect("cli.md has the cli:end line after cli:begin");
    if std::env::var("BOP_UPDATE_DOCS").is_ok_and(|v| v == "1") {
        let updated = format!("{}{}{}", &page[..start], rendered, &page[end..]);
        if updated != page {
            std::fs::write(&path, updated).expect("write docs/reference/cli.md");
        }
        return;
    }
    assert!(
        page[start..end] == rendered,
        "docs/reference/cli.md is out of date: run BOP_UPDATE_DOCS=1 cargo test --lib cli_reference"
    );
}
