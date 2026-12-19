//! macOS: the launchd daemon `system/com.blueonyx.prism` through `launchctl`. Stop unloads the
//! job (`bootout`; KeepAlive would respawn a killed process) until the next boot or start; start
//! enables and bootstraps the plist; restart is `kickstart -k`.
//!
//! The daemon's stdout / stderr go to [`STDOUT_LOG`], in a folder of root's: newsyslog rotates the
//! file as root, so the daemon must not be able to put another file at its place. The daemon cannot
//! make the file again either, so a start that does not come up says when it is missing.

use super::{
    Action, CHANGE_TIMEOUT, LAUNCHD_LABEL, LAUNCHD_PLIST, QUERY_TIMEOUT, ServiceState,
    admin_rights_error, is_root, not_installed_error, output_text, parse_launchctl_pid,
    parse_launchctl_print, run,
};
use anyhow::{Result, bail};
use std::path::Path;
use std::time::{Duration, Instant};

const LAUNCHCTL: &str = "/bin/launchctl";
/// The daemon's stdout / stderr (StandardOutPath in deploy/com.blueonyx.prism.plist), which the
/// installer makes (`STDOUT_DIR` in scripts/launchd_common.sh).
const STDOUT_LOG: &str = "/var/log/blue-onyx-prism-launchd/stdout.log";
/// Where to look when the daemon does not start or stop: its daily logs (the config's `log_path`),
/// and what it prints before logging starts.
const LOGS: &str = "/var/log/blue-onyx-prism/ and /var/log/blue-onyx-prism-launchd/stdout.log";
/// How long a start waits for `state = running`.
const START_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a stop waits for the job to be gone: above the plist's ExitTimeOut
/// (`runner::SERVICE_MANAGER_STOP`, 75 s), since `bootout` returns before the process has exited.
const STOP_TIMEOUT: Duration = crate::runner::SERVICE_CTL_STOP_WAIT;
/// How long a restart (`kickstart -k`: the old process stops first, up to ExitTimeOut) waits for
/// the new process to run.
const RESTART_TIMEOUT: Duration = STOP_TIMEOUT.saturating_add(START_TIMEOUT);
const POLL: Duration = Duration::from_millis(250);

fn target() -> String {
    format!("system/{LAUNCHD_LABEL}")
}

/// The loaded job: its state and pid, or None when launchd does not know it.
fn loaded() -> Result<Option<(ServiceState, Option<u32>)>> {
    let out = run(LAUNCHCTL, &["print", &target()], QUERY_TIMEOUT)?;
    if !out.success() {
        return Ok(None);
    }
    let text = String::from_utf8_lossy(&out.stdout);
    Ok(Some((
        parse_launchctl_print(&text),
        parse_launchctl_pid(&text),
    )))
}

pub(super) fn query() -> Result<ServiceState> {
    Ok(match loaded()? {
        Some((state, _)) => state,
        None if Path::new(LAUNCHD_PLIST).exists() => ServiceState::Stopped,
        None => ServiceState::NotInstalled,
    })
}

pub(super) fn control(action: Action) -> Result<ServiceState> {
    if !Path::new(LAUNCHD_PLIST).exists() && loaded()?.is_none() {
        return Err(not_installed_error(action));
    }
    if !is_root() {
        return Err(admin_rights_error(action));
    }
    match action {
        Action::Start => start(),
        Action::Stop => stop(),
        Action::Restart => match loaded()? {
            Some((_, pid)) => {
                launchctl(&["kickstart", "-k", &target()], "restart")?;
                came_up(wait_running(pid, RESTART_TIMEOUT)?)
            }
            None => start(),
        },
    }
}

fn start() -> Result<ServiceState> {
    match loaded()? {
        Some((ServiceState::Running, _)) => return Ok(ServiceState::Running),
        Some(_) => {
            launchctl(&["kickstart", &target()], "start")?;
        }
        None => {
            if !Path::new(LAUNCHD_PLIST).exists() {
                return Err(not_installed_error(Action::Start));
            }
            // A `launchctl disable` (by hand or an older uninstall) would make bootstrap fail.
            launchctl(&["enable", &target()], "start")?;
            let out = run(
                LAUNCHCTL,
                &["bootstrap", "system", LAUNCHD_PLIST],
                CHANGE_TIMEOUT,
            )?;
            // "Bootstrap failed: 5: Input/output error" also means "already loaded" (e.g. a
            // concurrent start); only an unloaded job after the call is a failure.
            if !out.success() && loaded()?.is_none() {
                bail!(
                    "Starting the service failed: `launchctl bootstrap system {LAUNCHD_PLIST}` \
                     said: {}. Check the plist with `plutil -lint {LAUNCHD_PLIST}` and the logs \
                     in {LOGS}, or reinstall the service.",
                    output_text(&out)
                );
            }
        }
    }
    came_up(wait_running(None, START_TIMEOUT)?)
}

/// The state after a start or restart, or the reason when the daemon is not running and its
/// stdout file is missing.
fn came_up(state: ServiceState) -> Result<ServiceState> {
    let plist = std::fs::read_to_string(LAUNCHD_PLIST).unwrap_or_default();
    match missing_stdout(state, &plist, Path::new(STDOUT_LOG).exists()) {
        Some(why) => bail!(why),
        None => Ok(state),
    }
}

/// Why the daemon may not have come up, when its stdout file does not exist. Only for a plist that
/// names [`STDOUT_LOG`]: an older one names a file the daemon makes itself.
fn missing_stdout(state: ServiceState, plist: &str, exists: bool) -> Option<String> {
    if state == ServiceState::Running || exists || !plist.contains(STDOUT_LOG) {
        return None;
    }
    let dir = STDOUT_LOG.trim_end_matches("/stdout.log");
    Some(format!(
        "The service did not start: {STDOUT_LOG}, where launchd sends its output, is missing, and \
         the service may not make it itself. Run `sudo install -d -o root -g wheel -m 755 {dir}`, \
         `sudo install -o _blueonyx -g _blueonyx -m 640 /dev/null {STDOUT_LOG}` and \
         `sudo blue-onyx-prism service start`, or reinstall the service."
    ))
}

fn stop() -> Result<ServiceState> {
    if loaded()?.is_none() {
        return Ok(ServiceState::Stopped);
    }
    // bootout may report an error such as "36: Operation now in progress" while the job is
    // still exiting; whether the job is gone in the end is what counts.
    let out = run(LAUNCHCTL, &["bootout", &target()], CHANGE_TIMEOUT)?;
    let deadline = Instant::now() + STOP_TIMEOUT;
    loop {
        if loaded()?.is_none() {
            return Ok(ServiceState::Stopped);
        }
        if Instant::now() >= deadline {
            let said = if out.success() {
                String::new()
            } else {
                format!(" (`launchctl bootout` said: {})", output_text(&out))
            };
            bail!(
                "Stopping the service timed out: launchd still has the job after {} s{said}. \
                 It may still be shutting down; check `blue-onyx-prism service status` again, \
                 or the logs in {LOGS}.",
                STOP_TIMEOUT.as_secs()
            );
        }
        std::thread::sleep(POLL);
    }
}

/// Poll until the job runs (with a pid other than `old_pid`, after a restart) or `timeout`;
/// returns the last state seen.
fn wait_running(old_pid: Option<u32>, timeout: Duration) -> Result<ServiceState> {
    let deadline = Instant::now() + timeout;
    loop {
        let state = match loaded()? {
            Some((ServiceState::Running, pid)) if old_pid.is_none() || pid != old_pid => {
                return Ok(ServiceState::Running);
            }
            Some((ServiceState::Running, _)) => ServiceState::Starting,
            Some((state, _)) => state,
            None => ServiceState::Stopped,
        };
        if Instant::now() >= deadline {
            return Ok(state);
        }
        std::thread::sleep(POLL);
    }
}

/// Run `launchctl <args>` (a state change: `kickstart`, `enable`), failing with its message.
fn launchctl(args: &[&str], what: &str) -> Result<()> {
    let out = run(LAUNCHCTL, args, CHANGE_TIMEOUT)?;
    if !out.success() {
        bail!(
            "Could not {what} the service: `launchctl {}` said: {}. Check the logs in \
             {LOGS}, or reinstall the service.",
            args.join(" "),
            output_text(&out)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLIST: &str = include_str!("../../deploy/com.blueonyx.prism.plist");

    /// The file newsyslog rotates as root is in root's folder, never in the daemon's, and the
    /// plist, the installer, both uninstalls and the messages here name the same one.
    #[test]
    fn stdout_goes_to_a_file_outside_the_daemon_s_log_folder() {
        let path = |key: &str| {
            let after = PLIST.split_once(&format!("<key>{key}</key>")).unwrap().1;
            let value = after.split_once("<string>").unwrap().1;
            value.split_once("</string>").unwrap().0.to_string()
        };
        assert_eq!(path("StandardOutPath"), STDOUT_LOG);
        assert_eq!(path("StandardErrorPath"), STDOUT_LOG);
        assert!(LOGS.contains(STDOUT_LOG));
        let dir = STDOUT_LOG.strip_suffix("/stdout.log").unwrap();
        assert!(!dir.starts_with("/var/log/blue-onyx-prism/"));

        let common = include_str!("../../scripts/launchd_common.sh");
        assert!(common.contains(&format!("STDOUT_DIR=\"${{STDOUT_DIR:-{dir}}}\"")));
        assert!(common.contains("\n$STDOUT_DIR/stdout.log    $SVC:$SVC"));
        assert!(!common.contains("$LOG_DIR/stdout.log"));
        let uninstall = include_str!("../../scripts/uninstall_launchd.sh");
        assert!(uninstall.contains(&format!("\nSTDOUT_DIR={dir}\n")));
        let app = include_str!("../../packaging/macos/uninstaller.applescript");
        assert!(app.contains(&format!("\"{dir}\"")));
    }

    /// Only a daemon that is not up, with a plist naming the file, is explained by its absence.
    #[test]
    fn a_missing_stdout_file_is_named_when_the_daemon_is_not_up() {
        let why = missing_stdout(ServiceState::Starting, PLIST, false).unwrap();
        assert!(why.contains(STDOUT_LOG), "{why}");
        assert!(why.contains("install -o _blueonyx -g _blueonyx -m 640 /dev/null"));
        assert_eq!(missing_stdout(ServiceState::Running, PLIST, false), None);
        assert_eq!(missing_stdout(ServiceState::Stopped, PLIST, true), None);
        let old = PLIST.replace("blue-onyx-prism-launchd", "blue-onyx-prism");
        assert_eq!(missing_stdout(ServiceState::Stopped, &old, false), None);
    }
}
