//! Tests of `fetch` and `list-resources` ([`super`]): the variable that keeps OpenVINO out, gated
//! downloads, the errors of two steps, and what `list-resources` ends with.

use super::*;

/// Only where OpenVINO would be fetched for the config, and only while the variable is why not.
#[test]
fn a_fetch_says_that_the_variable_keeps_openvino_out() {
    const VAR: &str = "OPENVINO_INSTALL_DIR";
    let outside = crate::test_dirs::TempDir::new("fetch-variable");
    if !crate::test_dirs::in_own_process_with(
        "resources::commands::tests::a_fetch_says_that_the_variable_keeps_openvino_out",
        &[(VAR, &outside)],
    ) {
        return;
    }
    let outside = std::path::PathBuf::from(std::env::var_os(VAR).unwrap());
    let root = crate::test_dirs::TempDir::new("fetch-root");
    let mut config = Config::default();
    let mut req = FetchRequest {
        for_config: true,
        resources: Vec::new(),
        all_for_platform: false,
        allow_large: false,
    };
    // Without OpenVINO in it: `folder_warnings` tells of that.
    assert_eq!(variable_note(&config, &root, &req), None);
    crate::test_dirs::put_openvino(&outside);
    let note = variable_note(&config, &root, &req).unwrap();
    let names = format!("{VAR} names {}, so", outside.display());
    assert!(note.starts_with(&names), "{note}");
    // `openvino_dir` is why ours is not fetched.
    crate::test_dirs::put_openvino(&outside.join("own"));
    config.openvino_dir = Some(outside.join("own"));
    assert_eq!(variable_note(&config, &root, &req), None);
    config.openvino_dir = None;
    (req.for_config, req.resources) = (false, vec!["model:IPcam-general".into()]);
    assert_eq!(variable_note(&config, &root, &req), None);
}

/// One canned answer per connection.
fn answering(head: &'static str) -> String {
    use std::io::{Read, Write};
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/file", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut s) = stream else { continue };
            let mut buf = Vec::new();
            let mut b = [0u8; 1];
            while !buf.ends_with(b"\r\n\r\n") {
                if s.read(&mut b).map_or(true, |n| n == 0) {
                    break;
                }
                buf.push(b[0]);
            }
            let _ = write!(s, "HTTP/1.1 {head}\r\nConnection: close\r\n\r\n");
        }
    });
    url
}

fn ask(url: &str, gated: bool) -> Result<Remote> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(remote_size(&reqwest::Client::new(), url, gated))
}

/// The weekly check holds no token: for a gated part the expected refusal is fine, and only
/// that one; every other part stays strict.
#[test]
fn a_gated_refusal_counts_for_gated_parts_only() {
    let refused = answering("401 Unauthorized\r\nX-Error-Code: GatedRepo\r\nContent-Length: 0");
    assert_eq!(ask(&refused, true).unwrap(), Remote::Gated);
    assert!(ask(&refused, false).is_err());

    // A plain 401 (no such repo, say) and a 403 are failures for a gated part too.
    let plain = answering("401 Unauthorized\r\nContent-Length: 0");
    assert!(ask(&plain, true).is_err());
    let forbidden = answering("403 Forbidden\r\nX-Error-Code: GatedRepo\r\nContent-Length: 0");
    assert!(ask(&forbidden, true).is_err());
    let other = answering("401 Unauthorized\r\nX-Error-Code: RepoNotFound\r\nContent-Length: 0");
    assert!(ask(&other, true).is_err());

    // A gated part that opens up is sized like any other.
    let open =
        answering("206 Partial Content\r\nContent-Range: bytes 0-0/1234\r\nContent-Length: 0");
    assert_eq!(ask(&open, true).unwrap(), Remote::Size(1234));
}

/// A config file that cannot be written does not hide the refused download (`download-models`).
#[test]
fn the_errors_of_two_steps_are_both_said() {
    let failed = |text: &'static str| Err(anyhow::anyhow!(text));
    let said = |a, b| both(a, b).unwrap_err().to_string();
    assert_eq!(
        said(failed("refused"), failed("no config")),
        "refused; no config"
    );
    assert_eq!(said(failed("refused"), Ok(())), "refused");
    assert_eq!(said(Ok(()), failed("no config")), "no config");
    assert!(both(Ok(()), Ok(())).is_ok());
}

#[test]
fn the_check_covers_the_gated_pins() {
    for g in catalog::GATED {
        assert!(url_check_resources().any(|r| r.id == g.id), "{}", g.id);
    }
}

/// N76: a model whose file is not there and that nothing offers needs no download, and does not run.
#[test]
fn nothing_to_download_is_not_everything_installed() {
    let config = Config {
        models: vec![crate::config::ModelConfig {
            path: "models/mine.onnx".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    let hw = HardwareInfo::new("linux", "x86_64", Vec::new());
    let installed = Installed {
        ort_in_build: true,
        ..Installed::default()
    };
    let text = list_resources(&config, &hw, &installed);
    assert!(text.contains("model 'mine': "), "{text}");
    assert!(!text.contains("Everything the config needs"), "{text}");
    assert!(
        text.contains("1 model(s) cannot run as configured"),
        "{text}"
    );
}
