//! `scripts/service_layout.ps1`, the rules `scripts/install_service.ps1` applies to a
//! release-archive install: the program in the install dir, which the service gets no permission
//! on, and its config and data in the data root (`%ProgramData%\BlueOnyxPrism` by default). An
//! install in an earlier version's layout (config and data beside the exe) is refused before any
//! change, with the steps to take by hand; nothing is moved.
//! `packaging/windows/test-service-layout.ps1` runs the rules without administrator rights and
//! without any permission, service or registry change, in Windows PowerShell and, when installed,
//! PowerShell 7: a service's command line read as the Service Control Manager reads it, an earlier
//! layout beside an exe and the refusal's steps, the permission entries (inherited ones too) that
//! let another account change the program, and the install dir's walk over temporary folders.
//! The script's refusals through `install_service.ps1 -CheckOnly` are cases in
//! `test-data-folder.ps1`; the install itself is the elevated `zip-smoke-test.ps1` (CI).
//! Windows only.
#![cfg(windows)]
#![allow(clippy::unwrap_used)]

use crate::common;
use base64::Engine as _;
use std::path::Path;
use std::process::Command;

fn run(shell: &str, label: &str) {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let script = repo.join("packaging/windows/test-service-layout.ps1");
    let base = common::temp_dir("service_layout_script");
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
        .arg("-Base")
        .arg(&*base)
        .output()
        .unwrap_or_else(|e| panic!("run {shell}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "test-service-layout.ps1 under {label} failed ({}):\n{stdout}\n{stderr}",
        out.status
    );
    assert_eq!(
        stdout.lines().map(str::trim).rfind(|l| !l.is_empty()),
        Some("all ok"),
        "test-service-layout.ps1 under {label} did not end with `all ok`:\n{stdout}\n{stderr}"
    );
}

#[test]
fn the_archive_install_rules_hold_in_both_powershells() {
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

/// `install_service.ps1` refuses while the MSI is installed by asking Windows Installer for the
/// products of the MSI's UpgradeCode: the two must name the same code.
#[test]
fn the_archive_install_knows_the_msis_upgrade_code() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    let code = wxs
        .split("UpgradeCode=\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .expect("main.wxs names an UpgradeCode");
    let layout = std::fs::read_to_string(repo.join("scripts/service_layout.ps1")).unwrap();
    let line = format!("$BopMsiUpgradeCode = '{{{code}}}'");
    assert_eq!(
        layout.matches(line.as_str()).count(),
        1,
        "scripts/service_layout.ps1 must hold `{line}` once"
    );
    let install = std::fs::read_to_string(repo.join("scripts/install_service.ps1")).unwrap();
    assert!(
        install.contains("Get-BopMsiProducts"),
        "install_service.ps1 must ask for the MSI's products"
    );
}

/// The archive's service starts with the data root's config, as the MSI's does: never the config
/// beside the exe (which would keep its data in the install dir).
#[test]
fn the_archive_service_starts_with_the_data_roots_config() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let install = std::fs::read_to_string(repo.join("scripts/install_service.ps1")).unwrap();
    assert_eq!(
        install
            .matches(r#"$binPath = "`"$exe`" --config `"$cfgFile`"""#)
            .count(),
        1,
        "the service's command line names the data root's config"
    );
    assert!(install.contains("$cfgFile = Join-Path $dataRoot $ConfigName"));
    assert!(
        !install.contains("binPath= $binPath"),
        "sc.exe's command line splits a binPath with quotes inside: New-Service sets it"
    );
}

/// The order of what `install_service.ps1` does: an earlier version's layout (the install dir and
/// the existing service's folder) is looked for among the checks, before anything changes; the
/// service is registered disabled and set to start automatically only at the end, and only by a
/// run without `-NoStart` (an upgrade by hand copies data out of the old folder, which the
/// service's account can still change, while it stays disabled); and the exe of the install dir
/// runs as administrator only after the install dir passed its walk and got its permissions
/// (`--set-preshutdown-timeout` is its only run). Nothing moves data any more.
#[test]
fn the_archive_install_checks_first_and_runs_its_exe_last() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let install = std::fs::read_to_string(repo.join("scripts/install_service.ps1")).unwrap();
    let layout = std::fs::read_to_string(repo.join("scripts/service_layout.ps1")).unwrap();
    assert_eq!(install.matches("-StartupType Disabled").count(), 2);
    assert!(!install.contains("-StartupType Automatic -"));
    assert_eq!(
        install
            .matches("Set-Service -Name $ServiceName -StartupType Automatic")
            .count(),
        1
    );
    // The one `Automatic` is in the branch a `-NoStart` run never takes.
    let auto = install
        .find("Set-Service -Name $ServiceName -StartupType Automatic")
        .unwrap();
    let branch = install[..auto]
        .rfind("if ($NoStart) {")
        .expect("the start type is set inside `if ($NoStart) { ... } else { ... }`");
    let between = &install[branch..auto];
    assert!(
        between.contains("} else {")
            && between.matches('{').count() == between.matches('}').count() + 1,
        "`Set-Service ... Automatic` must be in the `else` of `if ($NoStart)`: {between}"
    );
    let at = |needle: &str| {
        install
            .find(needle)
            .unwrap_or_else(|| panic!("install_service.ps1 has no `{needle}`"))
    };
    let order = [
        "$InstallDir = Get-BopGivenFolder 'install dir' $InstallDir",
        "the users' profiles: a profile is its user's to change",
        // LocalService and NetworkService are refused as the service's account before any check
        // that reads the existing service.
        "if ($svcSid -eq $BopLS -or $svcSid -eq 'S-1-5-20') { Stop-Install $sharedAccount }",
        "$image = Get-BopImagePathExe ([string]$existing.PathName)",
        "$found = @(Get-BopOldLayout $d)",
        "Stop-Install (Get-BopStrayConfigRefusal $d $found $shownRoot)",
        "Stop-Install (Get-BopOldLayoutRefusal $d $found $shownRoot $ServiceName $oldStart)",
        "$p = @(Get-BopProgramTreeProblems -Dir $InstallDir",
        "the data root $dataRoot gives LocalService permissions",
        "$walk = Get-BopDataRootWalk $dataRoot (@($trusted) + @($svcSid, $BopSvc))",
        "Write-Host \"-CheckOnly: nothing was changed.\"",
        // The password is asked for before the old service is removed (a cancel changes nothing).
        "$cred = Get-Credential",
        "# ---- Changes ----",
        "Remove-ServiceIfPresent $ServiceName",
        "-StartupType Disabled",
        "Set-BopInstallDir $InstallDir",
        "& $exe --set-preshutdown-timeout",
        "Set-Service -Name $ServiceName -StartupType Automatic",
    ];
    for pair in order.windows(2) {
        assert!(
            at(pair[0]) < at(pair[1]),
            "`{}` must come before `{}`",
            pair[0],
            pair[1]
        );
    }
    // The install dir's exe runs once, after its permissions; nothing runs from another folder.
    assert_eq!(install.matches("& $exe ").count(), 1, "{install}");
    assert!(install.contains("$exe = Join-Path $InstallDir \"blue-onyx-prism-service.exe\""));
    // No move, no record of one.
    let uninstall = std::fs::read_to_string(repo.join("scripts/uninstall_service.ps1")).unwrap();
    for gone in [
        "--layout-",
        "Invoke-BopLayout",
        "Invoke-BopMove",
        "Set-BopMovedEntries",
        "Lock-BopOldFolder",
        "ArchiveMove",
        "MoveRecord",
        ".moved-from",
    ] {
        for (name, text) in [
            ("install_service.ps1", &install),
            ("service_layout.ps1", &layout),
            ("uninstall_service.ps1", &uninstall),
        ] {
            assert!(!text.contains(gone), "{name} still has `{gone}`");
        }
    }
    assert!(!uninstall.contains("Remove-Item -Path $StateKey -Recurse"));
}

/// The install dir's DACL (`$BopInstallDacl`) is the one the zip smoke test asserts, with OWNER
/// RIGHTS read-permissions only, and nothing for the service.
#[test]
fn the_install_dirs_dacl_limits_owners() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let layout = std::fs::read_to_string(repo.join("scripts/service_layout.ps1")).unwrap();
    let dacl = "$BopInstallDacl = 'D:PAI(A;OICI;FA;;;S-1-5-32-544)(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;S-1-5-32-545)(A;OICI;0x20000;;;S-1-3-4)'";
    assert_eq!(layout.matches(dacl).count(), 1, "{dacl}");
    let smoke = std::fs::read_to_string(repo.join("packaging/windows/zip-smoke-test.ps1")).unwrap();
    assert!(smoke.contains("-Dacl $BopInstallDacl"));
}

/// Every command the archive install's scripts and their tests call is a function of the script,
/// of what it dot-sources (or, for `test-data-folder.ps1`, of `install_service.ps1`, whose helpers
/// it takes from the text), or a command Windows PowerShell has. These scripts run whole only
/// elevated (CI): a helper renamed or left in another branch would otherwise fail there first.
#[test]
fn every_command_the_archive_scripts_call_is_defined() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sets: &[(&str, &[&str])] = &[
        (
            "scripts/install_service.ps1",
            &["scripts/data_folder.ps1", "scripts/service_layout.ps1"],
        ),
        ("scripts/uninstall_service.ps1", &[]),
        ("scripts/service_layout.ps1", &["scripts/data_folder.ps1"]),
        (
            "packaging/windows/zip-smoke-test.ps1",
            &[
                "scripts/data_folder.ps1",
                "scripts/service_layout.ps1",
                "packaging/windows/bounded.ps1",
            ],
        ),
        (
            "packaging/windows/test-data-folder.ps1",
            &["scripts/data_folder.ps1", "scripts/install_service.ps1"],
        ),
        (
            "packaging/windows/test-service-layout.ps1",
            &["scripts/data_folder.ps1", "scripts/service_layout.ps1"],
        ),
    ];
    let mut list = String::new();
    for (file, with) in sets {
        let text = std::fs::read_to_string(repo.join(file)).unwrap();
        for w in *with {
            let name = Path::new(w).file_name().unwrap().to_str().unwrap();
            assert!(text.contains(name), "{file} does not use {name}");
        }
        for (i, f) in std::iter::once(file).chain(with.iter()).enumerate() {
            let path = repo.join(f);
            list.push_str(&format!(
                "{}|{}\n",
                if i == 0 { "+" } else { " " },
                path.display()
            ));
        }
    }
    let check = r#"
$ErrorActionPreference = 'Stop'
$bad = @()
$defined = @{}; $calls = @{}; $file = $null
function Close-Set {
    foreach ($n in $script:calls.Keys) {
        if (-not $script:defined.ContainsKey($n) -and -not (Get-Command $n -ErrorAction SilentlyContinue)) { $script:bad += "$($script:file):$($script:calls[$n]) calls $n" }
    }
}
foreach ($line in ($env:BOP_SCRIPT_SETS -split "`n" | Where-Object { $_ })) {
    $first = $line[0] -eq '+'
    $path = $line.Substring(2).Trim()
    if ($first) { if ($file) { Close-Set }; $defined = @{}; $calls = @{}; $file = $path }
    $e = $null
    $ast = [System.Management.Automation.Language.Parser]::ParseFile($path, [ref]$null, [ref]$e)
    if ($e) { $bad += "$path does not parse: $($e[0].Message)"; continue }
    foreach ($d in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] }, $true)) { $defined[$d.Name] = 1 }
    if ($first) {
        foreach ($c in $ast.FindAll({ param($n) $n -is [System.Management.Automation.Language.CommandAst] }, $true)) {
            $n = $c.GetCommandName()
            if ($n -and $c.InvocationOperator -ne 'Dot' -and $n -notmatch '[\\/$]') { $calls[$n] = $c.Extent.StartLineNumber }
        }
    }
}
if ($file) { Close-Set }
if ($bad.Count -gt 0) { $bad; exit 1 }
'all ok'
"#;
    // -EncodedCommand: base64 of the UTF-16LE text, so nothing in it needs quoting.
    let encoded: Vec<u8> = check.encode_utf16().flat_map(u16::to_le_bytes).collect();
    let out = Command::new("powershell.exe")
        .env_remove("PSModulePath")
        .env("BOP_SCRIPT_SETS", &list)
        .args([
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-EncodedCommand",
        ])
        .arg(base64::engine::general_purpose::STANDARD.encode(&encoded))
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.trim_end().ends_with("all ok"),
        "commands no script defines:\n{stdout}\n{stderr}"
    );
}
