//! The tray (Windows) / menu bar (macOS) app `blue-onyx-prism-tray`: shows whether the
//! background service runs and is ready, and starts, stops or restarts it by running
//! `blue-onyx-prism service <action>` with administrator rights. Quitting the tray leaves the
//! service running.
//!
//! - [`model`]: pure state -> texts, icon color and enabled menu actions.
//! - [`probe`]: `GET /v1/status` over a plain `TcpStream` and its parser.
//! - [`schedule`]: when the poll thread probes and asks the service manager (pure).
//! - [`icon`]: the runtime-drawn icon.
//! - [`config`]: which address to ask, what *Open Web UI* opens, the CLI's path.
//! - [`elevate`]: UAC / password-prompt elevation, error dialog, opening the browser.
//! - `app` (Windows and macOS only): the tao event loop, the menu and the poll thread.
//!
//! On other OSes [`run`] prints how to control the service there and exits 2.

pub mod config;
pub mod elevate;
pub mod icon;
pub mod model;
pub mod probe;
pub mod schedule;

#[cfg(any(windows, target_os = "macos"))]
mod app;

use std::fs::File;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Command line of `blue-onyx-prism-tray`.
#[derive(Debug, Clone, Default, clap::Parser)]
#[command(
    name = "blue-onyx-prism-tray",
    version,
    about = "Blue Onyx Prism tray / menu bar app: shows the background service's status and \
             starts, stops or restarts it"
)]
pub struct TrayArgs {
    /// HTTP port of the service, and the only one the tray then asks (default: the installed service
    /// config's port when it can be read, else 32168; a changed one is followed). The address follows
    /// the config's `bind_address` either way.
    #[arg(long)]
    pub port: Option<u16>,
    /// HTTPS port of the web UI, which "Open Web UI" then opens directly (default: it opens the HTTP
    /// port, which sends the browser to the HTTPS port in use).
    #[arg(long)]
    pub https_port: Option<u16>,
    /// The `blue-onyx-prism` CLI used to control the service (default: next to the tray on
    /// Windows, /usr/local/blue-onyx-prism/blue-onyx-prism on macOS).
    #[arg(long)]
    pub cli: Option<PathBuf>,
}

/// Printed on OSes without a tray app.
pub const UNSUPPORTED_MESSAGE: &str = "The tray app is available on Windows and macOS; on Linux \
     use `sudo systemctl start|stop blue-onyx-prism` or `blue-onyx-prism service ...`";

/// Name of the single-instance lock file in the per-user temp dir.
pub const LOCK_FILE: &str = "blue-onyx-prism-tray.lock";

/// Run the tray until the user quits it. A second instance for the same user exits 0 at once.
pub fn run(args: TrayArgs) -> ExitCode {
    #[cfg(any(windows, target_os = "macos"))]
    {
        app::run(args)
    }
    #[cfg(not(any(windows, target_os = "macos")))]
    {
        let _ = args;
        eprintln!("{UNSUPPORTED_MESSAGE}");
        ExitCode::from(2)
    }
}

/// Take the exclusive lock on `path` (created if missing). `Ok(None)`: another process holds it.
/// The lock lasts as long as the returned file is open. On Windows the file is deleted when the
/// last handle closes, also when the tray is killed (an uninstall terminates it), so nothing is
/// left in the user's temp folder; the uninstall script removes it on macOS.
pub fn try_lock_file(path: &Path) -> std::io::Result<Option<File>> {
    let mut options = std::fs::OpenOptions::new();
    options.create(true).truncate(false).read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x1;
        const FILE_SHARE_WRITE: u32 = 0x2;
        const FILE_SHARE_DELETE: u32 = 0x4;
        const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;
        options
            .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
            .custom_flags(FILE_FLAG_DELETE_ON_CLOSE);
    }
    let file = options.open(path)?;
    match fs4::FileExt::try_lock(&file) {
        Ok(()) => Ok(Some(file)),
        Err(fs4::TryLockError::WouldBlock) => Ok(None),
        Err(fs4::TryLockError::Error(e)) => Err(e),
    }
}

/// The per-user single-instance lock ([`LOCK_FILE`] in `std::env::temp_dir()`, which is
/// per-user on Windows and macOS).
pub fn single_instance() -> std::io::Result<Option<File>> {
    try_lock_file(&std::env::temp_dir().join(LOCK_FILE))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser as _;
    use std::time::{Duration, Instant};

    #[test]
    fn second_lock_is_refused_until_the_first_is_dropped() {
        let dir = crate::test_dirs::TempDir::new("tray-lock");
        let path = dir.join(LOCK_FILE);
        let first = try_lock_file(&path).unwrap();
        assert!(first.is_some());
        assert!(try_lock_file(&path).unwrap().is_none());
        drop(first);
        // A child another test spawns at this moment shares the open file until it execs, so the
        // lock can look held for a moment after the drop (`TrainLock::try_acquire` has the same
        // grace). A lock that was really kept stays refused until the limit.
        let until = Instant::now() + Duration::from_secs(30);
        while try_lock_file(&path).unwrap().is_none() {
            assert!(Instant::now() < until, "still refused after the drop");
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[test]
    fn parses_the_command_line() {
        let a = TrayArgs::try_parse_from(["t", "--port", "8080", "--cli", "/x/y"]).unwrap();
        assert_eq!(a.port, Some(8080));
        assert_eq!(a.https_port, None);
        assert_eq!(a.cli.as_deref(), Some(Path::new("/x/y")));
        let a = TrayArgs::try_parse_from(["t", "--https-port", "8443"]).unwrap();
        assert_eq!(a.https_port, Some(8443));
        let a = TrayArgs::try_parse_from(["t"]).unwrap();
        assert_eq!((a.port, a.cli), (None, None));
        assert!(TrayArgs::try_parse_from(["t", "--port", "70000"]).is_err());
    }
}
