//! Windows: give a folder of secrets a protected DACL, inheriting nothing: Administrators and
//! SYSTEM full control, the account running this full control, the installed service read or
//! modify ([`ServiceAccess`]). Used for `<data root>/auth` ([`crate::private_dir`], modify: the
//! service writes its certificate, accounts and sessions there) and the Hugging Face token's
//! folder `tools\hf` ([`crate::resources::hf_token`], read: the service never writes the token).
//!
//! The service is named by its own SID, `NT SERVICE\BlueOnyxPrismService` ([`SERVICE_SID`]),
//! when its token holds it: the archive install's virtual account, and the MSI's LocalService
//! service once its SID type is unrestricted (`sc qsidtype`, audit S1c M2). LocalService is shared
//! by every service running as it, so it is named only for a service without its own SID (an
//! older MSI's). Modify for the service's SID is the installers' layout
//! (`scripts/data_folder.ps1`, `Get-BopModifyAces`): modify on what is inside, inherit-only, the
//! same without DELETE on the folder itself, and OWNER RIGHTS read-permissions only, so what the
//! service creates (owned by LocalService) gives no other LocalService process the owner's
//! implicit right to rewrite its DACL. That also means the service cannot give a folder it made
//! itself this DACL (it has no WRITE_DAC there): such a folder keeps the data root's inherited
//! permissions, which name the same accounts, and the start warns until an administrator runs a
//! command that protects it (see [`crate::private_dir`]).
//!
//! The data root's own ACL lets every local user read (the tray reads the config there), so a
//! secret cannot rely on it. `icacls` does it, since `unsafe` stays in `src/backend/`: every
//! argument is one array element with no shell, and no secret is in any of them.
//!
//! Everything here but `service_account` builds and runs on every OS, so the tests reach it
//! through a fake [`Run`].

use std::ffi::OsString;
use std::path::{Path, PathBuf};

// icacls' `*SID` form: account names are translated on a non-English Windows.
const ADMINISTRATORS: &str = "*S-1-5-32-544";
const SYSTEM: &str = "*S-1-5-18";
const LOCAL_SERVICE: &str = "*S-1-5-19";
const NETWORK_SERVICE: &str = "*S-1-5-20";
const OWNER_RIGHTS: &str = "*S-1-3-4";
/// `NT SERVICE\BlueOnyxPrismService`: S-1-5-80 and the SHA-1 of the upper-case service name
/// (UTF-16LE) as five little-endian numbers, the same as `$BopSvc` in `scripts/data_folder.ps1`
/// (a test compares them; `test-data-folder.ps1` checks that one against Windows' rule).
pub(crate) const SERVICE_SID: &str =
    "*S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847";
const FULL: &str = "(OI)(CI)F";
const READ: &str = "(OI)(CI)RX";
const MODIFY: &str = "(OI)(CI)M";
/// Modify on what is inside the folder (inherit-only, 0x1301bf) ...
const MODIFY_INSIDE: &str = "(OI)(CI)(IO)M";
/// ... and on the folder itself without DELETE (0x1201bf: read and execute, write, read
/// permissions, synchronize), so the service cannot rename it away.
const MODIFY_HERE: &str = "(RD,WD,AD,REA,WEA,X,RA,WA,RC,S)";
/// OWNER RIGHTS: read permissions only, inherited by everything.
const OWNER_READ_CONTROL: &str = "(OI)(CI)(RC)";

/// What the service's account gets on a protected folder: read for the Hugging Face token
/// (the service never writes it), modify for `<data root>/auth` ([`crate::private_dir`]),
/// where the service writes its certificate and, later, accounts and sessions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ServiceAccess {
    Read,
    Modify,
}

impl ServiceAccess {
    fn rights(self) -> &'static str {
        match self {
            Self::Read => READ,
            Self::Modify => MODIFY,
        }
    }
}
/// The most of a tool's answer kept in a message.
const MAX_ANSWER_CHARS: usize = 300;

/// Runs one system tool: its standard output, or why it failed.
pub(crate) type Run<'a> = &'a dyn Fn(&str, &[OsString]) -> Result<String, String>;

/// The name `icacls` should get for the Service Control Manager's account `account`. `None`
/// for LocalSystem (an empty name means it too), which [`grants`] always lists. The built-in
/// accounts become SIDs: their names are translated, and only the SCM takes the English ones
/// everywhere. `.\user` is the SCM's own spelling of a local account; `icacls` cannot look up
/// the dot. LocalService with `own_sid` (the service's SID type is unrestricted, [`own_sid`]) and
/// the service's virtual account are the service's own SID.
fn service_principal(account: &str, own_sid: bool) -> Option<String> {
    let account = account.trim();
    match account.to_ascii_lowercase().as_str() {
        "" | "localsystem" | ".\\localsystem" | "nt authority\\system" => None,
        "nt authority\\localservice" | "nt authority\\local service" if own_sid => {
            Some(SERVICE_SID.to_string())
        }
        "nt authority\\localservice" | "nt authority\\local service" => {
            Some(LOCAL_SERVICE.to_string())
        }
        "nt service\\blueonyxprismservice" => Some(SERVICE_SID.to_string()),
        "nt authority\\networkservice" | "nt authority\\network service" => {
            Some(NETWORK_SERVICE.to_string())
        }
        _ => Some(account.strip_prefix(".\\").unwrap_or(account).to_string()),
    }
}

/// The grants of the folder: `me` is the account running this, `service` the service's,
/// which gets `access`. A service named by its own SID gets the installers' split modify and an
/// OWNER RIGHTS entry (see the module docs); LocalService itself (a service without its own SID)
/// keeps a plain modify. `me_is_the_service`: this process is the service ([`protect`]), so `me`
/// gets no full control of its own: the service's grant is its access (with full control it
/// could delete the folder or rewrite its DACL).
fn grants(
    service: Option<&str>,
    me: &str,
    me_is_the_service: bool,
    access: ServiceAccess,
) -> Vec<String> {
    let mut out = vec![
        format!("{ADMINISTRATORS}:{FULL}"),
        format!("{SYSTEM}:{FULL}"),
    ];
    if me != ADMINISTRATORS && me != SYSTEM && !me_is_the_service {
        out.push(format!("{me}:{FULL}"));
    }
    match service.filter(|s| *s != SYSTEM && (*s != me || me_is_the_service)) {
        Some(service) if access == ServiceAccess::Modify && service != LOCAL_SERVICE => {
            out.push(format!("{service}:{MODIFY_INSIDE}"));
            out.push(format!("{service}:{MODIFY_HERE}"));
            out.push(format!("{OWNER_RIGHTS}:{OWNER_READ_CONTROL}"));
        }
        Some(service) => out.push(format!("{service}:{}", access.rights())),
        None => {}
    }
    out
}

/// Whether `sc qsidtype` says the service's SID type is unrestricted (its token holds its own
/// SID). Anything else, an error included, is false: the grant then names LocalService, which
/// any service running as it holds, so the service is never locked out.
fn own_sid(run: Run<'_>) -> bool {
    let args = [
        "qsidtype".into(),
        crate::service_ctl::WINDOWS_SERVICE_NAME.into(),
    ];
    run("sc.exe", &args).is_ok_and(|out| {
        out.lines().any(|l| {
            let mut parts = l.splitn(2, ':');
            parts.next().is_some_and(|k| k.trim() == "SERVICE_SID_TYPE")
                && parts.next().is_some_and(|v| v.trim() == "UNRESTRICTED")
        })
    })
}

/// Whether this process's token holds the service's SID (`whoami /groups`): the service itself,
/// not another LocalService process (a command started as LocalService by hand, which would lock
/// itself out of the folder without its own entry). An error is false.
fn holds_service_sid(run: Run<'_>) -> bool {
    let args = ["/groups", "/fo", "csv", "/nh"].map(OsString::from);
    let sid = format!("\"{}\"", SERVICE_SID.trim_start_matches('*'));
    run("whoami.exe", &args).is_ok_and(|out| out.lines().any(|l| l.contains(&sid)))
}

/// The two `icacls` runs. `/reset` first: it drops every explicit entry (a grant of an earlier
/// login too), and `/inheritance:r` then drops the inherited ones, so `/grant` adds to an empty
/// list (`/grant:r` would let the second of the service's two entries replace the first).
/// Inherited access is back only until the second run, and the new secret is written after both.
fn icacls_commands(dir: &Path, grants: &[String]) -> [Vec<OsString>; 2] {
    let reset = vec![dir.as_os_str().to_owned(), "/reset".into(), "/Q".into()];
    let mut protect = vec![
        dir.as_os_str().to_owned(),
        "/inheritance:r".into(),
        "/grant".into(),
    ];
    protect.extend(grants.iter().map(OsString::from));
    protect.push("/Q".into());
    [reset, protect]
}

/// The SID in the output of `whoami /user /fo csv /nh`, as `*S-1-...`. The account name before
/// it can hold a comma, and is translated.
fn parse_whoami(output: &str) -> Option<String> {
    let sid = output.trim().rsplit(',').next()?.trim_matches('"');
    let rest = sid.strip_prefix("S-1-")?;
    let shaped = !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit() || b == b'-')
        && !rest.ends_with('-');
    shaped.then(|| format!("*{sid}"))
}

/// Protect `dir`. `service`: the service's account, `None` with no service installed. When
/// either account is unknown the ACL stays as it is: guessing could lock the service, or the
/// user, out of the secret.
pub(crate) fn protect(
    dir: &Path,
    service: Result<Option<String>, String>,
    run: Run<'_>,
    access: ServiceAccess,
) -> Result<(), String> {
    let service = service.map_err(|e| format!("the service's account is unknown: {e}"))?;
    let whoami = ["/user", "/fo", "csv", "/nh"].map(OsString::from);
    let answer = run("whoami.exe", &whoami)?;
    let me = parse_whoami(&answer)
        .ok_or_else(|| "whoami did not name the current account".to_string())?;
    let own = service
        .as_deref()
        .is_some_and(|a| service_principal(a, false).as_deref() == Some(LOCAL_SERVICE))
        && own_sid(run);
    let principal = service.as_deref().and_then(|a| service_principal(a, own));
    // The service itself: its virtual account (an archive install) or LocalService holding the
    // service's SID (the MSI's).
    let me_is_the_service = principal.as_deref() == Some(SERVICE_SID)
        && (me == SERVICE_SID || (me == LOCAL_SERVICE && holds_service_sid(run)));
    let grants = grants(principal.as_deref(), &me, me_is_the_service, access);
    for args in icacls_commands(dir, &grants) {
        run("icacls.exe", &args)?;
    }
    Ok(())
}

/// Give `dir` a protected DACL: Administrators and SYSTEM full control, the account running this
/// full control, the installed service's account `access`, nothing inherited, no Users. The
/// shared half of the Hugging Face token's folder and [`crate::private_dir`]. `Err`: why not.
#[cfg(windows)]
pub(crate) fn protect_private_folder(dir: &Path, access: ServiceAccess) -> Result<(), String> {
    protect(dir, service_account(), &run_system_tool, access)
}

/// `name` in System32 of the Windows folder `root`: by absolute path, because an elevated
/// login must not run an `icacls.exe` that happens to lie on the search path.
fn tool_path(root: Option<OsString>, name: &str) -> PathBuf {
    Path::new(&root.unwrap_or_else(|| "C:\\Windows".into()))
        .join("System32")
        .join(name)
}

/// Runs a System32 tool by absolute path (see [`tool_path`]).
#[cfg(windows)]
fn run_system_tool(name: &str, args: &[OsString]) -> Result<String, String> {
    run_at(&tool_path(std::env::var_os("SystemRoot"), name), args)
}

/// Run `exe`: its standard output when it exits with 0, otherwise what it said.
fn run_at(exe: &Path, args: &[OsString]) -> Result<String, String> {
    let out = std::process::Command::new(exe)
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .map_err(|e| format!("{} did not run: {e}", exe.display()))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    if out.status.success() {
        return Ok(stdout);
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    let said: String = format!("{} {}", stdout.trim(), stderr.trim())
        .trim()
        .chars()
        .take(MAX_ANSWER_CHARS)
        .collect();
    Err(format!("{} failed, {}: {said}", exe.display(), out.status))
}

/// The account the installed service runs as: `None` with no service installed. Asking needs
/// no administrator rights.
#[cfg(windows)]
fn service_account() -> Result<Option<String>, String> {
    use crate::service_ctl::WINDOWS_SERVICE_NAME;
    use windows_service::service::ServiceAccess;
    use windows_service::service_manager::{ServiceManager, ServiceManagerAccess};
    const ERROR_SERVICE_DOES_NOT_EXIST: i32 = 1060;
    let manager = ServiceManager::local_computer(None::<&str>, ServiceManagerAccess::CONNECT)
        .map_err(|e| e.to_string())?;
    let service = match manager.open_service(WINDOWS_SERVICE_NAME, ServiceAccess::QUERY_CONFIG) {
        Ok(service) => service,
        Err(windows_service::Error::Winapi(e))
            if e.raw_os_error() == Some(ERROR_SERVICE_DOES_NOT_EXIST) =>
        {
            return Ok(None);
        }
        Err(e) => return Err(e.to_string()),
    };
    let config = service.query_config().map_err(|e| e.to_string())?;
    let account = config.account_name.unwrap_or_default();
    Ok(Some(account.to_string_lossy().into_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strings(args: &[OsString]) -> Vec<String> {
        args.iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect()
    }

    /// Every SID form, so a non-English Windows resolves them; one element per argument, so a
    /// path or an account with a space stays one.
    #[test]
    fn icacls_arguments_are_a_protected_dacl_for_three_accounts() {
        let dir = Path::new("D:/Data Root/tools/hf");
        let grants = grants(
            Some("NT SERVICE\\BlueOnyxPrismService"),
            "*S-1-5-21-1-2-3-1001",
            false,
            ServiceAccess::Read,
        );
        let [reset, protect] = icacls_commands(dir, &grants);
        assert_eq!(strings(&reset), [dir.to_str().unwrap(), "/reset", "/Q"]);
        assert_eq!(
            strings(&protect),
            [
                dir.to_str().unwrap(),
                "/inheritance:r",
                "/grant",
                "*S-1-5-32-544:(OI)(CI)F",
                "*S-1-5-18:(OI)(CI)F",
                "*S-1-5-21-1-2-3-1001:(OI)(CI)F",
                "NT SERVICE\\BlueOnyxPrismService:(OI)(CI)RX",
                "/Q",
            ]
        );
    }

    /// `<data root>/auth` (`private_dir`): the service writes there, so it gets modify.
    #[test]
    fn a_folder_the_service_writes_grants_it_modify() {
        assert_eq!(
            grants(
                Some("*S-1-5-19"),
                "*S-1-5-21-1-2-3-1001",
                false,
                ServiceAccess::Modify
            ),
            [
                "*S-1-5-32-544:(OI)(CI)F",
                "*S-1-5-18:(OI)(CI)F",
                "*S-1-5-21-1-2-3-1001:(OI)(CI)F",
                "*S-1-5-19:(OI)(CI)M",
            ]
        );
    }

    /// The service named by its own SID (audit S1c M2): modify inside, the folder itself without
    /// DELETE, OWNER RIGHTS read-permissions only, the installers' `Get-BopModifyAces`.
    #[test]
    fn the_service_sid_gets_the_split_modify_and_owner_rights() {
        let want = [
            "*S-1-5-32-544:(OI)(CI)F",
            "*S-1-5-18:(OI)(CI)F",
            "*S-1-5-21-1-2-3-1001:(OI)(CI)F",
            "*S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847:(OI)(CI)(IO)M",
            "*S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847:(RD,WD,AD,REA,WEA,X,RA,WA,RC,S)",
            "*S-1-3-4:(OI)(CI)(RC)",
        ];
        let got = grants(
            Some(SERVICE_SID),
            "*S-1-5-21-1-2-3-1001",
            false,
            ServiceAccess::Modify,
        );
        assert_eq!(got, want);
        // The service's own process (LocalService holding the SID, or the virtual account) gets
        // nothing beyond the service SID's: no DELETE or WRITE_DAC through a full control entry.
        for me in [LOCAL_SERVICE, SERVICE_SID] {
            let got = grants(Some(SERVICE_SID), me, true, ServiceAccess::Modify);
            assert_eq!(got[..2], want[..2], "{me}");
            assert_eq!(got[2..], want[3..], "{me}");
        }
        // A LocalService process without the SID (started by hand) keeps its own entry.
        let got = grants(
            Some(SERVICE_SID),
            LOCAL_SERVICE,
            false,
            ServiceAccess::Modify,
        );
        assert_eq!(got[2], "*S-1-5-19:(OI)(CI)F");
        assert_eq!(got[3..], want[3..]);
        // Read stays one entry: no write, so nothing to split.
        assert_eq!(
            grants(
                Some(SERVICE_SID),
                "*S-1-5-21-1-2-3-1001",
                false,
                ServiceAccess::Read
            )[3],
            format!("{SERVICE_SID}:(OI)(CI)RX")
        );
    }

    /// The SID is spelled twice, here and in the installers' script; `test-data-folder.ps1`
    /// derives the script's from the service name.
    #[test]
    fn the_service_sid_matches_the_installers() {
        let script = include_str!("../../scripts/data_folder.ps1");
        let line = script
            .lines()
            .find(|l| l.starts_with("$BopSvc = "))
            .expect("$BopSvc in data_folder.ps1");
        assert_eq!(
            line.trim_end(),
            format!("$BopSvc = '{}'", SERVICE_SID.trim_start_matches('*'))
        );
    }

    #[test]
    fn an_account_that_already_has_full_control_is_not_granted_twice() {
        // The login ran as the service's account, or as SYSTEM.
        assert_eq!(
            grants(Some("*S-1-5-19"), "*S-1-5-19", false, ServiceAccess::Read),
            [
                "*S-1-5-32-544:(OI)(CI)F",
                "*S-1-5-18:(OI)(CI)F",
                "*S-1-5-19:(OI)(CI)F",
            ]
        );
        assert_eq!(
            grants(None, "*S-1-5-18", false, ServiceAccess::Modify),
            ["*S-1-5-32-544:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"]
        );
    }

    #[test]
    fn the_scm_account_maps_to_what_icacls_resolves_in_any_language() {
        let cases = [
            ("NT AUTHORITY\\LocalService", Some("*S-1-5-19")),
            ("nt authority\\local service", Some("*S-1-5-19")),
            ("NT AUTHORITY\\NetworkService", Some("*S-1-5-20")),
            ("NT SERVICE\\BlueOnyxPrismService", Some(SERVICE_SID)),
            ("nt service\\blueonyxprismservice", Some(SERVICE_SID)),
            ("NT SERVICE\\OtherService", Some("NT SERVICE\\OtherService")),
            ("DOMAIN\\John Smith", Some("DOMAIN\\John Smith")),
            // SCM's spelling of a local account: icacls cannot look up the dot.
            (".\\camera", Some("camera")),
            // Always in the list.
            ("LocalSystem", None),
            ("NT AUTHORITY\\SYSTEM", None),
            ("", None),
        ];
        for (account, want) in cases {
            assert_eq!(
                service_principal(account, false).as_deref(),
                want,
                "{account}"
            );
        }
        // LocalService whose token holds the service's SID: the grant names that SID.
        for account in ["NT AUTHORITY\\LocalService", "nt authority\\local service"] {
            assert_eq!(
                service_principal(account, true).as_deref(),
                Some(SERVICE_SID)
            );
        }
        assert_eq!(service_principal("LocalSystem", true), None);
        assert_eq!(
            service_principal("NT AUTHORITY\\NetworkService", true).as_deref(),
            Some("*S-1-5-20")
        );
    }

    #[test]
    fn whoami_output_gives_the_sid() {
        let out = "\"desktop-1\\pat, jr\",\"S-1-5-21-111-222-333-1001\"\r\n";
        assert_eq!(
            parse_whoami(out).as_deref(),
            Some("*S-1-5-21-111-222-333-1001")
        );
        for bad in [
            "",
            "\"a\",\"b\"",
            "\"a\",\"S-1-\"",
            "\"a\",\"S-1-5-x\"",
            "denied",
        ] {
            assert_eq!(parse_whoami(bad), None, "{bad}");
        }
    }

    type Calls = std::cell::RefCell<Vec<(String, Vec<String>)>>;

    /// A fake of the tools: `whoami` answers, `sc` answers `sc_says` (an error when `None`), the
    /// rest succeed; the calls are kept.
    fn answering<'a>(
        calls: &'a Calls,
        sc_says: Option<&'a str>,
    ) -> impl Fn(&str, &[OsString]) -> Result<String, String> + 'a {
        move |tool, args| {
            calls.borrow_mut().push((tool.to_string(), strings(args)));
            match tool {
                "whoami.exe" => Ok("\"pc\\me\",\"S-1-5-21-9-1001\"\r\n".to_string()),
                "sc.exe" => sc_says
                    .map(str::to_string)
                    .ok_or_else(|| "OpenService FAILED 1060".to_string()),
                _ => Ok(String::new()),
            }
        }
    }

    /// [`answering`] with an `sc` that fails (an older Windows, or no service yet).
    fn recording(calls: &Calls) -> impl Fn(&str, &[OsString]) -> Result<String, String> + '_ {
        answering(calls, None)
    }

    /// `sc qsidtype`'s answer for a service with its own SID.
    const UNRESTRICTED: &str = "[SC] QueryServiceConfig2 SUCCESS\r\n\r\nSERVICE_NAME: BlueOnyxPrismService\r\nSERVICE_SID_TYPE:  UNRESTRICTED\r\n";

    #[test]
    fn protect_runs_whoami_then_both_icacls_steps() {
        let calls = Calls::default();
        let run = recording(&calls);
        let service = Ok(Some("NT AUTHORITY\\LocalService".to_string()));
        protect(Path::new("auth"), service, &run, ServiceAccess::Modify).unwrap();
        let calls = calls.borrow();
        let tools: Vec<_> = calls.iter().map(|(tool, _)| tool.as_str()).collect();
        assert_eq!(tools, ["whoami.exe", "sc.exe", "icacls.exe", "icacls.exe"]);
        assert_eq!(calls[0].1, ["/user", "/fo", "csv", "/nh"]);
        assert_eq!(calls[1].1, ["qsidtype", "BlueOnyxPrismService"]);
        assert_eq!(calls[2].1, ["auth", "/reset", "/Q"]);
        // `sc` failed: LocalService, which the service holds whatever its SID type.
        assert!(calls[3].1.contains(&"*S-1-5-19:(OI)(CI)M".to_string()));
        assert!(
            calls[3]
                .1
                .contains(&"*S-1-5-21-9-1001:(OI)(CI)F".to_string())
        );
    }

    /// A LocalService service with its own SID is granted by that SID, never LocalService, which
    /// every other service running as it holds too. Only an exact UNRESTRICTED counts.
    #[test]
    fn a_service_with_its_own_sid_is_granted_by_it() {
        let service = || Ok(Some("NT AUTHORITY\\LocalService".to_string()));
        let calls = Calls::default();
        let run = answering(&calls, Some(UNRESTRICTED));
        protect(Path::new("auth"), service(), &run, ServiceAccess::Modify).unwrap();
        let protect_args = calls.borrow()[3].1.clone();
        assert!(protect_args.contains(&format!("{SERVICE_SID}:(OI)(CI)(IO)M")));
        assert!(protect_args.contains(&"*S-1-3-4:(OI)(CI)(RC)".to_string()));
        assert!(!protect_args.iter().any(|a| a.starts_with("*S-1-5-19")));

        for said in [
            "SERVICE_SID_TYPE:  NONE\r\n",
            "SERVICE_SID_TYPE:  RESTRICTED\r\n",
            "SERVICE_SID_TYPE_UNRESTRICTED\r\n",
            "",
        ] {
            let calls = Calls::default();
            let run = answering(&calls, Some(said));
            protect(Path::new("auth"), service(), &run, ServiceAccess::Modify).unwrap();
            let protect_args = calls.borrow()[3].1.clone();
            assert!(
                protect_args.contains(&"*S-1-5-19:(OI)(CI)M".to_string()),
                "{said}: {protect_args:?}"
            );
        }

        // Only LocalService asks: the virtual account is the service's SID already.
        let calls = Calls::default();
        let run = answering(&calls, Some(UNRESTRICTED));
        let virtual_account = Ok(Some("NT SERVICE\\BlueOnyxPrismService".to_string()));
        protect(Path::new("hf"), virtual_account, &run, ServiceAccess::Read).unwrap();
        let calls = calls.borrow();
        assert!(calls.iter().all(|(tool, _)| tool != "sc.exe"));
        assert!(calls[2].1.contains(&format!("{SERVICE_SID}:(OI)(CI)RX")));
    }

    /// Run by the service itself (LocalService whose token holds the service's SID): no full
    /// control entry for LocalService, which every other LocalService process would share. Run
    /// as LocalService without that SID (a command started by hand): its own entry stays, so it
    /// keeps the folder it protects.
    #[test]
    fn the_service_itself_gets_only_the_service_grant() {
        let service = || Ok(Some("NT AUTHORITY\\LocalService".to_string()));
        for (groups, kept) in [
            (
                "\"NT SERVICE\\BlueOnyxPrismService\",\"Well-known group\",\"S-1-5-80-4030596459-2207540831-2259705816-1193312814-3081061847\",\"Enabled\"\r\n",
                false,
            ),
            (
                "\"Everyone\",\"Well-known group\",\"S-1-1-0\",\"Enabled\"\r\n",
                true,
            ),
        ] {
            let calls = Calls::default();
            let run = |tool: &str, args: &[OsString]| {
                calls.borrow_mut().push((tool.to_string(), strings(args)));
                Ok(match (tool, strings(args)[0].as_str()) {
                    ("whoami.exe", "/user") => {
                        "\"NT AUTHORITY\\LOCAL SERVICE\",\"S-1-5-19\"\r\n".to_string()
                    }
                    ("whoami.exe", _) => groups.to_string(),
                    ("sc.exe", _) => UNRESTRICTED.to_string(),
                    _ => String::new(),
                })
            };
            protect(Path::new("auth"), service(), &run, ServiceAccess::Modify).unwrap();
            let calls = calls.borrow();
            let tools: Vec<_> = calls.iter().map(|(tool, _)| tool.as_str()).collect();
            assert_eq!(
                tools,
                [
                    "whoami.exe",
                    "sc.exe",
                    "whoami.exe",
                    "icacls.exe",
                    "icacls.exe"
                ]
            );
            assert_eq!(calls[2].1, ["/groups", "/fo", "csv", "/nh"]);
            let protect_args = &calls[4].1;
            assert_eq!(
                protect_args.contains(&"*S-1-5-19:(OI)(CI)F".to_string()),
                kept,
                "{groups}: {protect_args:?}"
            );
            assert!(protect_args.contains(&format!("{SERVICE_SID}:(OI)(CI)(IO)M")));
        }
    }

    /// Real `icacls` on a temporary folder (S1c M2): the service SID's two entries and OWNER
    /// RIGHTS land as three ACEs with the masks and flags the installers write
    /// (`scripts/data_folder.ps1`, `Get-BopModifyAces`), nothing inherited. The `/grant` forms are
    /// what `install_service.ps1` passes for a separate `download_dir` too.
    #[cfg(windows)]
    #[test]
    fn icacls_writes_the_split_modify_as_three_entries() {
        struct Gone(PathBuf);
        impl Drop for Gone {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = std::env::temp_dir().join(format!("bo_acl_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let _gone = Gone(dir.clone());
        // icacls looks a SID up (1332 for one nothing maps), and the service's maps only where it
        // is installed: TrustedInstaller's, another service SID every Windows has, stands in.
        const STAND_IN: &str = "*S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464";
        let whoami = ["/user", "/fo", "csv", "/nh"].map(OsString::from);
        let me = parse_whoami(&run_system_tool("whoami.exe", &whoami).unwrap()).unwrap();
        let grants = grants(Some(STAND_IN), &me, false, ServiceAccess::Modify);
        for args in icacls_commands(&dir, &grants) {
            run_system_tool("icacls.exe", &args).unwrap();
        }

        // Get-Acl by SID and access mask, as smoke-test.ps1's Get-DaclLines reads the MSI's.
        let script = r#"$ErrorActionPreference = 'Stop'
$a = Get-Acl -LiteralPath 'PATH'
"protected=$($a.AreAccessRulesProtected)"
foreach ($r in $a.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier])) {
    $f = @()
    if ($r.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ObjectInherit) { $f += 'OI' }
    if ($r.InheritanceFlags -band [System.Security.AccessControl.InheritanceFlags]::ContainerInherit) { $f += 'CI' }
    if ($r.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::NoPropagateInherit) { $f += 'NP' }
    if ($r.PropagationFlags -band [System.Security.AccessControl.PropagationFlags]::InheritOnly) { $f += 'IO' }
    $mask = [int64]([int]$r.FileSystemRights) -band 0xFFFFFFFFL
    $flags = if ($f) { $f -join ',' } else { '-' }
    "{0} 0x{1:x} {2} {3} inherited={4}" -f $r.IdentityReference.Value, $mask, $flags, $r.AccessControlType, $r.IsInherited
}
"#
        .replace("PATH", &dir.display().to_string().replace('\'', "''"));
        let encoded = {
            use base64::Engine as _;
            let bytes: Vec<u8> = script.encode_utf16().flat_map(u16::to_le_bytes).collect();
            base64::engine::general_purpose::STANDARD.encode(bytes)
        };
        let out = crate::system_info::windows_powershell_command(
            crate::system_info::windows_powershell_exe(),
        )
        .args(["-NoProfile", "-NonInteractive", "-EncodedCommand", &encoded])
        .output()
        .unwrap();
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "{text}\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let mut lines: Vec<String> = text.lines().map(|l| l.trim().to_string()).collect();
        lines.retain(|l| !l.is_empty());
        lines.sort();
        let svc = STAND_IN.trim_start_matches('*');
        let me = me.trim_start_matches('*');
        let mut want = vec![
            "protected=True".to_string(),
            "S-1-5-32-544 0x1f01ff OI,CI Allow inherited=False".to_string(),
            "S-1-5-18 0x1f01ff OI,CI Allow inherited=False".to_string(),
            format!("{svc} 0x1301bf OI,CI,IO Allow inherited=False"),
            format!("{svc} 0x1201bf - Allow inherited=False"),
            "S-1-3-4 0x20000 OI,CI Allow inherited=False".to_string(),
        ];
        if me != "S-1-5-32-544" && me != "S-1-5-18" {
            want.push(format!("{me} 0x1f01ff OI,CI Allow inherited=False"));
        }
        want.sort();
        assert_eq!(lines, want, "{text}");
    }

    /// Protecting a folder without knowing who needs it could lock the service or the user out
    /// of their own secret: nothing changes, and the error says why.
    #[test]
    fn an_unknown_account_leaves_the_acl_alone() {
        let calls = Calls::default();
        let run = recording(&calls);
        let dir = Path::new("hf");
        let why = protect(
            dir,
            Err("the SCM said no".to_string()),
            &run,
            ServiceAccess::Read,
        )
        .unwrap_err();
        assert!(why.contains("the SCM said no"), "{why}");
        assert!(calls.borrow().is_empty());

        let no_sid: Run<'_> = &|tool, args| {
            calls.borrow_mut().push((tool.to_string(), strings(args)));
            Ok("not csv".to_string())
        };
        let why = protect(dir, Ok(None), no_sid, ServiceAccess::Modify).unwrap_err();
        assert!(why.contains("whoami"), "{why}");
        assert!(calls.borrow().iter().all(|(tool, _)| tool == "whoami.exe"));
    }

    /// Tools are found by absolute path, never through the search path.
    #[test]
    fn tools_come_from_system32() {
        assert_eq!(
            tool_path(Some("D:\\Win".into()), "icacls.exe"),
            Path::new("D:\\Win").join("System32").join("icacls.exe")
        );
        assert_eq!(
            tool_path(None, "icacls.exe"),
            Path::new("C:\\Windows").join("System32").join("icacls.exe")
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_tool_that_fails_reports_what_it_said() {
        let sh = Path::new("/bin/sh");
        let args = |script: &str| ["-c".into(), script.into()];
        assert_eq!(run_at(sh, &args("printf ok")).as_deref(), Ok("ok"));
        let why = run_at(sh, &args("echo denied; echo more >&2; exit 3")).unwrap_err();
        assert!(why.contains("denied") && why.contains("more"), "{why}");
        let why = run_at(Path::new("/no/such/tool"), &[]).unwrap_err();
        assert!(why.contains("/no/such/tool"), "{why}");
    }
}
