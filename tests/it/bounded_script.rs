//! `packaging/windows/bounded.ps1`, the helpers the Windows installer tests (CI job `installers`)
//! dot-source: `packaging/windows/test-bounded.ps1` checks, without administrator rights, that a
//! program past its limit ends with every process it started through its Job object (also one
//! whose parent already ended, which `taskkill /T` missed), that a test in its kill-on-close job
//! takes what it started with it when it is killed, and how the wait for the service's process
//! measures and gives up. Windows only.
#![cfg(windows)]
#![allow(clippy::unwrap_used)]

use crate::common;
use std::path::Path;
use std::process::Command;

#[test]
fn the_installer_tests_end_their_processes_by_job_and_measure_the_service_exit() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = repo.join("packaging/windows/test-bounded.ps1");
    let base = common::temp_dir("bounded_script");
    // A PSModulePath inherited from pwsh 7 makes Windows PowerShell load PowerShell 7's modules.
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
        "test-bounded.ps1 failed ({}):\n{stdout}\n{stderr}",
        out.status
    );
    assert_eq!(
        stdout.lines().map(str::trim).rfind(|l| !l.is_empty()),
        Some("all ok"),
        "test-bounded.ps1 did not end with `all ok`:\n{stdout}\n{stderr}"
    );
}
