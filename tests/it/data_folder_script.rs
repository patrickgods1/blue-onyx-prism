//! `scripts/data_folder.ps1`, the Windows data-folder rule the MSI and `scripts/install_service.ps1`
//! share: `packaging/windows/test-data-folder.ps1` checks it without administrator rights (the
//! rule over SDDL text, the MSI's install / remove entry points and `install_service.ps1
//! -CheckOnly` on temporary folders). Windows only; the elevated cases (ProgramData, the MSI
//! itself, a non-admin racing it) are in `packaging/windows/smoke-test.ps1` (CI job `installers`).
#![cfg(windows)]
#![allow(clippy::unwrap_used)]

use crate::common;
use std::path::Path;
use std::process::Command;

#[test]
fn the_data_folder_rule_passes_its_checks() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = repo.join("packaging/windows/test-data-folder.ps1");
    let base = common::temp_dir("data_folder_script");
    // A PSModulePath inherited from pwsh 7 (CI's default shell) makes Windows PowerShell load
    // PowerShell 7's modules, which fail; without it powershell.exe uses its own default.
    let out = Command::new("powershell.exe")
        .env_remove("PSModulePath")
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script)
        .arg("-Base")
        .arg(&*base)
        .output()
        .expect("run powershell.exe");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "test-data-folder.ps1 failed ({}):\n{stdout}\n{stderr}",
        out.status
    );
    assert_eq!(
        stdout.lines().map(str::trim).rfind(|l| !l.is_empty()),
        Some("all ok"),
        "test-data-folder.ps1 did not end with `all ok`:\n{stdout}\n{stderr}"
    );
}

/// The MSI runs the script from the program folder after InstallFiles and before the service
/// starts, and makes the data folder only through it (a CreateFolder entry would make it with
/// ProgramData's permissions first).
#[test]
fn the_msi_makes_the_data_folder_only_through_the_script() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    assert!(wxs.contains(
        r#"<File Id="DataFolderScript" Source="$(var.RepoRoot)\scripts\data_folder.ps1""#
    ));
    assert!(wxs.contains(r#"<Custom Action="BopDataFolder" After="InstallFiles""#));
    assert!(wxs.contains(r#"-File &quot;[#DataFolderScript]&quot; -BopMode Install "#));
    assert!(
        !wxs.contains("<CreateFolder"),
        "main.wxs must not create folders itself"
    );
    assert!(wxs.contains(r#"<MajorUpgrade Schedule="afterInstallInitialize""#));
}

/// The MSI's stop waits for the service to stop (files replaced while it was still exiting, then
/// a start in the same transaction, took the CI machine down on a repair with the service
/// running); its start does not wait (the service reports Running only once its port is bound).
#[test]
fn the_msi_waits_for_the_stop_and_not_for_the_start() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    let controls: Vec<&str> = wxs
        .split("<ServiceControl ")
        .skip(1)
        .map(|rest| &rest[..rest.find("/>").expect("ServiceControl closes")])
        .collect();
    assert_eq!(controls.len(), 2, "two ServiceControl rows: {controls:?}");
    for control in &controls {
        let stops = control.contains("Stop=");
        let starts = control.contains("Start=");
        assert!(stops != starts, "a row either stops or starts: {control}");
        let wait = if stops {
            r#"Wait="yes""#
        } else {
            r#"Wait="no""#
        };
        assert!(control.contains(wait), "expected {wait}: {control}");
    }
}

/// The folders the MSI's two script steps pass: the ones Windows Installer resolved, which the
/// script compares with the ones Windows knows. The test-only parameters (`-BopAnyFolders` skips
/// that comparison; owners and admin stand-ins) never appear in the MSI.
#[test]
fn the_msi_passes_its_folders_and_no_test_parameter() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    let folders = r#" -BopRoot &quot;[CommonAppDataFolder]BlueOnyxPrism&quot; -BopProgramFolder &quot;[ProgramFiles64Folder]Blue Onyx Prism&quot;" />"#;
    for mode in ["Install", "Remove"] {
        let call = format!(r#"-File &quot;[#DataFolderScript]&quot; -BopMode {mode}{folders}"#);
        assert!(
            wxs.contains(&call),
            "the {mode} step passes exactly: {call}"
        );
    }
    assert_eq!(wxs.matches("[#DataFolderScript]").count(), 2);
    for test_only in ["-BopAnyFolders", "-BopOwner", "-BopAdmin"] {
        assert!(!wxs.contains(test_only), "main.wxs passes {test_only}");
    }
}

/// Version 0.2.0 or earlier installed with its data folder there: stopped by a launch condition,
/// before anything changes, rather than by the script after the old version's removal.
#[test]
fn the_msi_stops_over_an_older_data_folder_before_any_change() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    assert!(wxs.contains(
        r#"<UpgradeVersion Maximum="0.2.0" IncludeMaximum="yes" OnlyDetect="yes" Property="BOP_OLD_RELEASE" />"#
    ));
    assert!(wxs.contains(r#"<DirectorySearch Id="OldDataFolderSearch" Path="[CommonAppDataFolder]BlueOnyxPrism" Depth="0" />"#));
    assert!(wxs.contains(
        r#"<Launch Condition="Installed OR NOT BOP_OLD_RELEASE OR NOT BOP_OLD_DATADIR"
            Message="Blue Onyx Prism setup stopped: "#
    ));
}

/// The inline command of `BopWaitServiceExit`, as Windows Installer formats it with `folder` as
/// INSTALLFOLDER, and the full command line WixQuietExec starts.
fn wait_command(wxs: &str, folder: &str) -> String {
    let start = wxs
        .find(r#"<SetProperty Id="BopWaitServiceExit""#)
        .expect("the wait's SetProperty");
    let rest = &wxs[start..];
    let value = &rest[rest.find(r#"Value=""#).unwrap() + 7..];
    let value = &value[..value.find('"').unwrap()];
    let value = value.replace("&quot;", "\"");
    assert!(!value.contains('&'), "only &quot; is escaped: {value}");
    // Windows Installer formats [ ] and { }: only these properties may be in it.
    let props: Vec<&str> = value
        .match_indices('[')
        .map(|(i, _)| &value[i..i + value[i..].find(']').unwrap() + 1])
        .collect();
    assert_eq!(props, ["[System64Folder]", "[INSTALLFOLDER]"], "{value}");
    assert!(!value.contains('{') && !value.contains('}'), "{value}");
    let system = std::env::var("SystemRoot").unwrap() + r"\System32\";
    value
        .replace("[System64Folder]", &system)
        .replace("[INSTALLFOLDER]", folder)
}

/// After the stop and before the files: the MSI waits until the service's process has ended
/// (Stopped comes before it), at most 60 s, and stops setup when one is still running. Never on
/// an uninstall, which must not depend on PowerShell. Runs the command against stand-in
/// processes of the same name: one in the install folder is waited for, one elsewhere is not
/// (no clock: the wait returns while that one still runs).
#[test]
fn the_msi_waits_for_the_service_process_to_end() {
    use std::os::windows::process::CommandExt;
    use std::time::Duration;
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    let not_uninstall = r#"Condition="NOT REMOVE~=&quot;ALL&quot;""#;
    assert!(wxs.contains(&format!(
        r#"<Custom Action="BopWaitServiceExit" After="StopServices" {not_uninstall} />"#
    )));
    assert!(wxs.contains(&format!(
        r#"<SetProperty Id="BopWaitServiceExit" Before="BopWaitServiceExit" Sequence="execute" {not_uninstall}"#
    )));
    let action = &wxs[wxs
        .find(r#"<CustomAction Id="BopWaitServiceExit""#)
        .unwrap()..];
    let action = &action[..action.find("/>").unwrap()];
    assert!(action.contains(r#"Impersonate="no""#) && action.contains(r#"Return="check""#));
    let first = wait_command(&wxs, "");
    let script = &first[first.find("-Command \"").expect("-Command") + 10..];
    assert!(
        script.starts_with("$env:PSModulePath = $PSHOME + '\\Modules'; "),
        "PSModulePath first: {script}"
    );
    assert!(script.contains("Wait-Process -Timeout 60 "));

    // A real service of this name (another install) would be waited for too: skip then.
    let tasks = Command::new("tasklist")
        .args(["/FI", "IMAGENAME eq blue-onyx-prism-service.exe", "/NH"])
        .output()
        .expect("tasklist");
    if String::from_utf8_lossy(&tasks.stdout).contains("blue-onyx-prism-service") {
        eprintln!("skipped: a blue-onyx-prism-service process runs on this machine");
        return;
    }
    let base = common::temp_dir("msi_wait_service_exit");
    let folder = base.join("program");
    let elsewhere = base.join("elsewhere");
    let ping = Path::new(&std::env::var("SystemRoot").unwrap()).join(r"System32\PING.EXE");
    for dir in [&folder, &elsewhere] {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::copy(&ping, dir.join("blue-onyx-prism-service.exe")).unwrap();
    }
    let folder_text = format!("{}\\", folder.display());
    let run = || {
        // As WixQuietExec starts it: the quoted program, then the rest of the line as is.
        let line = wait_command(&wxs, &folder_text);
        let (program, args) = line[1..].split_once("\" ").expect("a quoted program");
        let out = Command::new(program)
            .raw_arg(args)
            .env_remove("PSModulePath")
            .output()
            .expect("run the wait");
        let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
        (out.status.code(), text)
    };
    // ping -n <count>: about count - 1 seconds.
    let stand_in = |dir: &Path, count: &str| {
        Command::new(dir.join("blue-onyx-prism-service.exe"))
            .args(["-n", count, "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    };

    let (code, text) = run();
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.starts_with("Blue Onyx Prism stop wait: 0 process(es) of "),
        "{text}"
    );

    let mut other = stand_in(&elsewhere, "60");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run();
    let other_running = other.try_wait().unwrap().is_none();
    other.kill().ok();
    other.wait().ok();
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.contains(" 0 process(es) of "),
        "another folder's process is not waited for: {text}"
    );
    assert!(
        other_running,
        "the wait returned only once the other folder's process ended: {text}"
    );

    // Long enough to outlast a slow PowerShell start, well under the 60 s bound.
    let mut ours = stand_in(&folder, "10");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run();
    let ended = ours.try_wait().unwrap().is_some();
    ours.kill().ok();
    ours.wait().ok();
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.contains(" 1 process(es) of ") && text.contains(", 0 still running after "),
        "{text}"
    );
    assert!(ended, "the wait returned before the process ended: {text}");
}
