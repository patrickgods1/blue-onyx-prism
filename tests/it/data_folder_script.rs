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
    // The folders `install_service.ps1 -CheckOnly` accepts in a config may not be in a profile
    // (the temp dir is), so they go to a new folder straight under the system drive, which the
    // script makes (only when it runs those cases) and this guard removes.
    let drive = std::env::var("SystemDrive").unwrap_or_else(|_| "C:".to_string());
    let named = NamedBase(std::path::PathBuf::from(format!(
        "{drive}\\bop-test-{}",
        uuid::Uuid::new_v4().simple()
    )));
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
        .arg("-ServiceExe")
        .arg(env!("CARGO_BIN_EXE_blue-onyx-prism-service"))
        .arg("-NamedBase")
        .arg(&named.0)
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
    // The path cases under PowerShell 7 are the ones that matter (its GetFullPath accepts an NTFS
    // stream name that Windows PowerShell's refuses, audit S1c review S4); the script skips them
    // when pwsh 7.2+ is missing, and a passing test's output is never shown, so CI (which has
    // pwsh 7) must prove they ran.
    if std::env::var_os("GITHUB_ACTIONS").is_some() {
        assert!(
            !stdout.contains("skipped: the -CheckOnly path cases under PowerShell 7")
                && stdout.contains("ok: pwsh refuses"),
            "the -CheckOnly path cases under PowerShell 7 did not run in CI:\n{stdout}"
        );
    }
}

/// `-NamedBase`, removed when the test ends (std's `remove_dir_all` removes a junction in it
/// without following it). Kept with `BOP_KEEP_TEST_DIRS=1`, like `common::temp_dir`.
struct NamedBase(std::path::PathBuf);

impl Drop for NamedBase {
    fn drop(&mut self) {
        if std::env::var_os("BOP_KEEP_TEST_DIRS").is_none() && self.0.exists() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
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
    // An MSI built again from the same version replaces the installed one; without the attribute
    // Windows Installer installs it beside that one (smoke-test.ps1 round 9 installs both).
    let upgrade = &wxs[wxs.find("<MajorUpgrade ").expect("a MajorUpgrade")..];
    let upgrade = &upgrade[..upgrade.find("/>").expect("MajorUpgrade closes")];
    assert!(
        upgrade.contains(r#"AllowSameVersionUpgrades="yes""#),
        "an MSI of the installed version must replace it: {upgrade}"
    );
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

/// The value of the `SetProperty` with this `Id`, `&quot;` unescaped.
fn set_property(wxs: &str, id: &str) -> String {
    let start = wxs
        .find(&format!(r#"<SetProperty Id="{id}""#))
        .unwrap_or_else(|| panic!("the SetProperty {id}"));
    let rest = &wxs[start..];
    let value = &rest[rest.find(r#"Value=""#).unwrap() + 7..];
    let value = value[..value.find('"').unwrap()].replace("&quot;", "\"");
    assert!(!value.contains('&'), "only &quot; is escaped: {value}");
    value
}

/// `value` as Windows Installer formats it: every `[...]` must be one of `props`, which are
/// replaced by their values, and no `{ }` may hold a `[` (Windows Installer drops a `{ }`
/// segment whose property is empty and keeps the others as they are).
fn format_msi(value: &str, props: &[(&str, &str)]) -> String {
    let found: Vec<&str> = value
        .match_indices('[')
        .map(|(i, _)| &value[i..i + value[i..].find(']').unwrap() + 1])
        .collect();
    for prop in &found {
        assert!(
            props.iter().any(|(name, _)| name == prop),
            "{prop} is formatted by Windows Installer: {value}"
        );
    }
    for (i, _) in value.match_indices('{') {
        let group = &value[i..i + value[i..].find('}').expect("{ closes") + 1];
        assert!(!group.contains('['), "a {{ }} holds a [ ]: {group}");
    }
    props.iter().fold(value.to_string(), |text, (name, with)| {
        text.replace(name, with)
    })
}

/// Runs a command line as WixQuietExec starts it: the quoted program, then the rest as is.
fn run_line(line: &str) -> (Option<i32>, String) {
    use std::os::windows::process::CommandExt;
    let (program, args) = line[1..].split_once("\" ").expect("a quoted program");
    let out = Command::new(program)
        .raw_arg(args)
        .env_remove("PSModulePath")
        .output()
        .expect("run the line");
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string()
        + String::from_utf8_lossy(&out.stderr).trim();
    (out.status.code(), text)
}

fn system32() -> String {
    std::env::var("SystemRoot").unwrap() + r"\System32\"
}

/// The folders the MSI's two script steps pass: the ones Windows Installer resolved, which the
/// script compares with the ones Windows knows. The data folder is DATADIR, the folder of the
/// config the service starts with, so a DATADIR= on the command line is refused rather than
/// leaving the service on a folder nobody checked. The test-only parameters (`-BopAnyFolders`
/// skips that comparison; owners and admin stand-ins) never appear in the MSI.
#[test]
fn the_msi_passes_its_folders_and_no_test_parameter() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    assert!(wxs.contains(
        r#"Arguments="--config &quot;[DATADIR]blue_onyx_prism_config_service.json&quot;""#
    ));
    let folders = r#" -BopRoot &quot;[DATADIR]\&quot; -BopProgramFolder &quot;[ProgramFiles64Folder]Blue Onyx Prism&quot;" />"#;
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

    // The line as formatted (DATADIR ends with a backslash, so [DATADIR]\ before the quote),
    // run with a stand-in script that prints what it was given.
    let base = common::temp_dir("msi_script_folders");
    let stub = base.join("data_folder.ps1");
    std::fs::write(
        &stub,
        "param($BopMode, $BopRoot, $BopProgramFolder)\r\n\
         Write-Host \"mode=$BopMode|root=$BopRoot|program=$BopProgramFolder|\"\r\n",
    )
    .unwrap();
    let stub = stub.display().to_string();
    for (mode, id) in [
        ("Install", "BopDataFolder"),
        ("Remove", "BopDataFolderRemove"),
    ] {
        let line = format_msi(
            &set_property(&wxs, id),
            &[
                ("[System64Folder]", &system32()),
                ("[#DataFolderScript]", &stub),
                ("[DATADIR]", r"C:\ProgramData\BlueOnyxPrism\"),
                ("[ProgramFiles64Folder]", r"C:\Program Files\"),
            ],
        );
        let (code, text) = run_line(&line);
        assert_eq!(code, Some(0), "{line}: {text}");
        assert_eq!(
            text,
            format!(
                r"mode={mode}|root=C:\ProgramData\BlueOnyxPrism\|program=C:\Program Files\Blue Onyx Prism|"
            ),
            "{line}"
        );
    }
}

/// An installed version without the data-folder rule (0.2.0 or earlier, or a build from main
/// before the rule, which is 0.2.0 too) is stopped by launch conditions, before anything
/// changes, rather than by the script after the old version's removal, whose rollback would
/// write the old files back as SYSTEM: when anything (a folder or a file) is at the data
/// folder's place, and when its service exe is outside the one program folder. A build with the
/// rule writes a marker that lets the next build upgrade it.
#[test]
fn the_msi_stops_over_an_older_version_before_any_change() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR"));
    let wxs = std::fs::read_to_string(repo.join("packaging/windows/main.wxs")).unwrap();
    for part in [
        r#"<UpgradeVersion Maximum="0.2.0" IncludeMaximum="yes" OnlyDetect="yes" Property="BOP_OLD_RELEASE" />"#,
        r#"<DirectorySearch Id="OldDataFolderSearch" Path="[CommonAppDataFolder]BlueOnyxPrism" Depth="0" />"#,
        r#"<DirectorySearch Id="ProgramDataSearch" Path="[CommonAppDataFolder]" Depth="0">
        <FileSearch Id="OldDataFileSearch" Name="BlueOnyxPrism" />"#,
        // ServiceComponent's GUID in the published 0.1.0 and 0.2.0 MSIs (read from their
        // Component tables; WiX derives it from the folder and file, so builds share it).
        r#"<ComponentSearch Id="OldServiceExeSearch" Guid="9D2369AD-1E9C-5ED3-B4B7-219F020CA66E" Type="file" />"#,
        // The marker: written by every install with the rule, read before the conditions.
        r#"<RegistryValue Root="HKLM" Key="SOFTWARE\BlueOnyxPrism" Name="DataFolderRule" Type="integer" Value="1" KeyPath="yes" />"#,
        r#"<RegistrySearch Id="DataFolderRuleSearch" Root="HKLM" Key="SOFTWARE\BlueOnyxPrism" Name="DataFolderRule" Type="raw" Bitness="always64" />"#,
        // Known before LaunchConditions, in both sequences.
        r#"<SetProperty Id="BOP_DEFAULT_INSTALLFOLDER" Value="[ProgramFiles64Folder]Blue Onyx Prism\" Before="LaunchConditions" Sequence="both" />"#,
    ] {
        assert!(wxs.contains(part), "main.wxs has {part}");
    }
    let marker = &wxs[wxs
        .find(r#"<Component Id="DataFolderRuleComponent""#)
        .unwrap()..];
    let marker = &marker[..marker.find("</Component>").unwrap()];
    assert!(marker.contains("DataFolderRule"), "{marker}");
    let feature_group = &wxs[wxs.find(r#"<ComponentGroup Id="ProgramFiles""#).unwrap()..];
    assert!(
        feature_group[..feature_group.find("</ComponentGroup>").unwrap()]
            .contains(r#"<Component Id="DataFolderRuleComponent""#),
        "the marker is installed with the program"
    );
    let stopped = "Blue Onyx Prism setup stopped: version 0.2.0 or earlier (or a development build from before this rule) is installed";
    for condition in [
        "Installed OR BOP_RULE_MARKER OR NOT BOP_OLD_RELEASE OR (NOT BOP_OLD_DATADIR AND NOT BOP_OLD_DATAFILE)",
        "Installed OR BOP_RULE_MARKER OR NOT BOP_OLD_RELEASE OR NOT BOP_OLD_PROGRAM OR BOP_OLD_PROGRAM ~= BOP_DEFAULT_INSTALLFOLDER",
    ] {
        let launch = format!("<Launch Condition=\"{condition}\"\n            Message=\"{stopped}");
        assert!(wxs.contains(&launch), "main.wxs has {launch}");
    }
}

/// The SID of the account running this test.
fn my_sid() -> String {
    let out = Command::new(system32() + "whoami.exe")
        .args(["/user", "/fo", "csv", "/nh"])
        .output()
        .expect("whoami");
    let text = String::from_utf8_lossy(&out.stdout);
    let sid = text.trim().rsplit(',').next().unwrap().trim_matches('"');
    assert!(sid.starts_with("S-1-5-"), "{text}");
    sid.to_string()
}

/// After the stop and before the files: the MSI waits until the service's process has ended
/// (Stopped comes before it), at most 60 s, and stops setup when one is still running. Only
/// processes of the service's account (LocalService) count: any account can start a process of
/// that name. An uninstall (also the old version's removal inside an upgrade) runs the same line
/// as an action of its own that never stops it (`Return="ignore"`): it must not depend on
/// PowerShell, but its files must not go while the process still ends. Runs the command against
/// stand-in processes of the same name, run by this test's account: with the MSI's owner they are
/// not waited for (no clock: the wait returns while one still runs); with this account as the
/// owner one is waited for until it ends, and one that outlasts a short limit stops setup. The
/// whole line has a deadline (`$deadline`, 90 s; WixQuietExec never kills it): past it the line
/// says so and ends, stopping an install and letting an uninstall go on.
#[test]
fn the_msi_waits_for_the_service_process_to_end() {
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
    let custom_action = |id: &str| {
        let action = &wxs[wxs
            .find(&format!(r#"<CustomAction Id="{id}""#))
            .unwrap_or_else(|| panic!("the CustomAction {id}"))..];
        action[..action.find("/>").unwrap()].to_string()
    };
    let action = custom_action("BopWaitServiceExit");
    assert!(action.contains(r#"Execute="deferred""#) && action.contains(r#"Impersonate="no""#));
    assert!(action.contains(r#"Return="check""#), "{action}");
    // The uninstall's own action: after the stop (so before BopDataFolderRemove, which is right
    // before RemoveFiles), on every REMOVE=ALL (an upgrade removes the old version so too), never
    // stopping it, with the same line.
    let uninstall = r#"Condition="REMOVE~=&quot;ALL&quot;""#;
    assert!(
        wxs.contains(&format!(
            r#"<Custom Action="BopWaitServiceExitOnRemove" After="StopServices" {uninstall} />"#
        )),
        "BopWaitServiceExitOnRemove after StopServices on every uninstall"
    );
    assert!(wxs.contains(&format!(
        r#"<SetProperty Id="BopWaitServiceExitOnRemove" Before="BopWaitServiceExitOnRemove" Sequence="execute" {uninstall}"#
    )));
    let on_remove = custom_action("BopWaitServiceExitOnRemove");
    assert!(
        on_remove.contains(r#"Execute="deferred""#) && on_remove.contains(r#"Impersonate="no""#)
    );
    assert!(on_remove.contains(r#"Return="ignore""#), "{on_remove}");
    let remove = "$remove = 0; ";
    assert_eq!(
        set_property(&wxs, "BopWaitServiceExitOnRemove"),
        set_property(&wxs, "BopWaitServiceExit").replace(remove, "$remove = 1; "),
        "the uninstall waits with the same line, $remove = 1"
    );
    let line = format_msi(
        &set_property(&wxs, "BopWaitServiceExit"),
        &[("[System64Folder]", &system32())],
    );
    let script = &line[line.find("-Command \"").expect("-Command") + 10..];
    assert!(
        script.starts_with("$env:PSModulePath = $PSHOME + '\\Modules'; "),
        "PSModulePath first: {script}"
    );
    let owner = "$owner = 'S-1-5-19'; ";
    let limit = "$limit = 60; ";
    let deadline = "$deadline = 90; ";
    // S1d: every process of the service's own SID too, whatever its name: the SID data_folder.ps1
    // grants the data folder to.
    let rule = std::fs::read_to_string(repo.join("scripts/data_folder.ps1")).unwrap();
    let bop_svc = rule
        .lines()
        .find_map(|l| l.strip_prefix("$BopSvc = '"))
        .and_then(|l| l.strip_suffix('\''))
        .expect("$BopSvc in data_folder.ps1");
    let svc = format!("$svc = '{bop_svc}'; ");
    for part in [
        owner,
        &svc,
        limit,
        deadline,
        remove,
        "Wait-Process -Timeout $limit ",
        "WaitOne($deadline * 1000)",
        // An owner that cannot be read counts, while the process runs.
        "(-not $sid -or $sid -eq $owner -or $sid -eq $svc)",
        "Get-Process -IncludeUserName -ErrorAction Stop | Where-Object { $_.UserName -eq $name ",
        // A process id reused between the list and the open is not the one listed.
        "($s - $c.CreationDate).Duration().TotalSeconds -lt 1 ",
    ] {
        assert_eq!(script.matches(part).count(), 1, "{part} in {script}");
    }
    // Every CIM call is bounded: WixQuietExec never kills the line.
    for call in ["Get-CimInstance ", "Invoke-CimMethod "] {
        assert!(script.contains(call), "{call} in {script}");
        for (i, _) in script.match_indices(call) {
            let rest = &script[i..];
            let end = rest.find(['|', ')', ';']).unwrap_or(rest.len());
            assert!(
                rest[..end].contains("-OperationTimeoutSec 30"),
                "{call} without -OperationTimeoutSec 30: {}",
                &rest[..end]
            );
        }
    }
    for path in ["Where-Object Path", "ExecutablePath", "INSTALLFOLDER"] {
        assert!(!script.contains(path), "no process path counts: {script}");
    }
    // The stand-ins are copies of PING.EXE under a name of this run's own, and the line looks for
    // that name instead: a blue-onyx-prism-service.exe that another test runs meanwhile
    // (remove_data_folder runs the real one, as this account) is never counted, nor a real service.
    let filter = "'Name = ''blue-onyx-prism-service.exe'''";
    assert_eq!(script.matches(filter).count(), 1, "{script}");
    let stand_name = format!("bop-wait-{}.exe", std::process::id());
    let stand_filter = format!("'Name = ''{stand_name}'''");
    let line = line.replace(filter, &stand_filter);
    // The line with another owner and limit.
    let with = |sid: &str, seconds: u32| {
        line.replace(owner, &format!("$owner = '{sid}'; "))
            .replace(limit, &format!("$limit = {seconds}; "))
    };

    let base = common::temp_dir("msi_wait_service_exit");
    let exe = base.join(&stand_name);
    std::fs::copy(Path::new(&system32()).join("PING.EXE"), &exe).unwrap();
    // ping -n <count>: about count - 1 seconds.
    let stand_in = |count: &str| {
        Command::new(&exe)
            .args(["-n", count, "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap()
    };
    let me = my_sid();

    // Nothing of that name: nothing to wait for.
    let (code, text) = run_line(&line);
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.starts_with(
            "Blue Onyx Prism stop wait: 0 process(es) of the service account S-1-5-19 "
        ),
        "{text}"
    );

    // Another account's process of that name (this test's, for the MSI's LocalService): not
    // waited for, so it cannot hold up a repair or an upgrade.
    let mut other = stand_in("60");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run_line(&line);
    let other_running = other.try_wait().unwrap().is_none();
    other.kill().ok();
    other.wait().ok();
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.contains(" 0 process(es) of "),
        "another account's process is not waited for: {text}"
    );
    assert!(
        other_running,
        "the wait returned only once the other account's process ended: {text}"
    );

    // This account as the owner: its process is waited for until it ends. Long enough to
    // outlast a slow PowerShell start, well under the limit.
    let mut ours = stand_in("10");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run_line(&with(&me, 60));
    let ended = ours.try_wait().unwrap().is_some();
    ours.kill().ok();
    ours.wait().ok();
    assert_eq!(code, Some(0), "{text}");
    assert!(
        text.contains(&format!(" 1 process(es) of the service account {me} "))
            && text.contains(", 0 still running after "),
        "{text}"
    );
    assert!(ended, "the wait returned before the process ended: {text}");

    // One still running at the limit: exit 1, which stops setup (Return="check").
    let mut stuck = stand_in("60");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run_line(&with(&me, 2));
    let still = stuck.try_wait().unwrap().is_none();
    stuck.kill().ok();
    stuck.wait().ok();
    assert_eq!(code, Some(1), "{text}");
    assert!(
        text.contains(" 1 process(es) of ") && text.contains(", 1 still running after "),
        "{text}"
    );
    assert!(still, "the stand-in ended before the limit: {text}");

    // A process whose owner cannot be read (here GetOwnerSid named as a method that does not
    // exist, so every call fails) is counted as the service's while it runs, and the line says
    // so: a timeout never lets setup go on past a live process.
    let method = "-MethodName GetOwnerSid ";
    assert_eq!(script.matches(method).count(), 1, "{script}");
    let mut unread = stand_in("60");
    std::thread::sleep(Duration::from_millis(300));
    let (code, text) = run_line(&with("S-1-5-19", 2).replace(method, "-MethodName NoSuchMethod "));
    let still = unread.try_wait().unwrap().is_none();
    unread.kill().ok();
    unread.wait().ok();
    assert_eq!(code, Some(1), "{text}");
    assert!(
        text.contains(" 1 process(es) of ")
            && text.contains(", 1 of them counted because their owner could not be read")
            && text.contains(", 1 still running after "),
        "{text}"
    );
    assert!(still, "the stand-in ended before the limit: {text}");

    // A process list that fails at once (here a query Windows refuses) is named as itself, never
    // as a hang: exit 1 on an install, 0 on an uninstall.
    for (remove_value, want) in [(0, 1), (1, 0)] {
        let broken = line
            .replace(&stand_filter, "'Name = '")
            .replace(remove, &format!("$remove = {remove_value}; "));
        let (code, text) = run_line(&broken);
        assert_eq!(code, Some(want), "$remove = {remove_value}: {text}");
        assert!(
            text.starts_with(
                "Blue Onyx Prism stop wait: the list of the service's processes failed ("
            ),
            "{text}"
        );
    }

    // The virtual account's processes that cannot be listed (here a parameter that does not
    // exist, with this account standing in for the virtual one so its name resolves): an install
    // stops with the error named, an uninstall goes on and says so.
    let include = "Get-Process -IncludeUserName ";
    assert_eq!(script.matches(include).count(), 1, "{script}");
    for (remove_value, want) in [(0, 1), (1, 0)] {
        let unlisted = line
            .replace(&svc, &format!("$svc = '{me}'; "))
            .replace(include, "Get-Process -NoSuchParameter ")
            .replace(remove, &format!("$remove = {remove_value}; "));
        let (code, text) = run_line(&unlisted);
        assert_eq!(code, Some(want), "$remove = {remove_value}: {text}");
        if remove_value == 0 {
            assert!(
                text.starts_with("Blue Onyx Prism stop wait: the processes of ")
                    && text.contains(" could not be listed ("),
                "{text}"
            );
        } else {
            assert!(
                text.contains(" 0 process(es) of ") && text.contains(" could not be listed: "),
                "{text}"
            );
        }
    }

    // The whole line past its deadline (here the wait outlasts it): it says so and ends, exit 1
    // on an install (stops setup), 0 on an uninstall ($remove = 1), never waiting for the wait.
    for (remove_value, want) in [(0, 1), (1, 0)] {
        let mut stuck = stand_in("60");
        std::thread::sleep(Duration::from_millis(300));
        let short = with(&me, 60)
            .replace(deadline, "$deadline = 3; ")
            .replace(remove, &format!("$remove = {remove_value}; "));
        let started = std::time::Instant::now();
        let (code, text) = run_line(&short);
        let took = started.elapsed();
        let still = stuck.try_wait().unwrap().is_none();
        stuck.kill().ok();
        stuck.wait().ok();
        assert_eq!(code, Some(want), "$remove = {remove_value}: {text}");
        assert!(
            text.starts_with("Blue Onyx Prism stop wait: no answer within 3 s "),
            "{text}"
        );
        assert!(
            took < Duration::from_secs(30),
            "the deadline took {took:?}: {text}"
        );
        assert!(still, "the stand-in ended before the deadline: {text}");
    }
}
