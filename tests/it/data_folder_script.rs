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
    assert!(wxs.contains(r#"-File &quot;[#DataFolderScript]&quot; -BopMode Install"#));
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
