//! `packaging/windows/msi-edit.ps1`, which `smoke-test.ps1` round 8 uses to make the older build
//! it upgrades from (a copy of this MSI whose service runs as LocalService): run by
//! `packaging/windows/test-msi-edit.ps1` against a database it makes, without administrator
//! rights and without installing anything, in Windows PowerShell and, when installed, PowerShell 7
//! (which sees no methods on the Windows Installer COM objects; the smoke test runs in it).
//! Windows only.
#![cfg(windows)]
#![allow(clippy::unwrap_used)]

use crate::common;
use std::path::Path;
use std::process::Command;

fn run(shell: &str, label: &str) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = repo.join("packaging/windows/test-msi-edit.ps1");
    let dir = common::temp_dir(&format!("msi_edit_{label}"));
    // A PSModulePath inherited from pwsh 7 makes Windows PowerShell load PowerShell 7's modules.
    let out = Command::new(shell)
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
        .arg("-Dir")
        .arg(&*dir)
        .output()
        .unwrap_or_else(|e| panic!("run {shell}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "test-msi-edit.ps1 under {label} failed ({}):\n{stdout}\n{stderr}",
        out.status
    );
    assert_eq!(
        stdout.lines().map(str::trim).rfind(|l| !l.is_empty()),
        Some("all ok"),
        "test-msi-edit.ps1 under {label} did not end with `all ok`:\n{stdout}\n{stderr}"
    );
}

#[test]
fn the_localservice_build_of_round_8_is_made_in_both_powershells() {
    run("powershell.exe", "powershell");
    let pwsh = Command::new("pwsh")
        .args(["-NoLogo", "-NoProfile", "-Command", "exit 0"])
        .env_remove("PSModulePath")
        .status()
        .is_ok_and(|s| s.success());
    if pwsh {
        run("pwsh", "pwsh");
    } else {
        eprintln!("skipped: PowerShell 7 (pwsh) is not installed");
    }
}
