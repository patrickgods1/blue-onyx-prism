//! The API token (called the admin token in file and command names): what scripts and Prometheus
//! send as `Authorization: Bearer` to the HTTPS port instead of signing in with an account
//! (`server::auth` checks it). 256 bits of OS randomness ([`crate::secret`]) as hex in
//! `<data root>/auth/admin-token`, made at every start when missing ([`ensure_for`]) or by
//! `blue-onyx-prism admin-token`. Nothing here is a route: the service only compares, and only
//! the CLI prints.
//!
//! Earlier versions also accepted it in a `bop_admin` cookie over plain HTTP when
//! `allow_remote_admin` was on, so it may have been seen on the network: the first start of this
//! version with that key in the config rotates it once ([`rotate_once_after_remote_admin`]).
//!
//! The file is the one source. The service reads it on every check ([`read`]), so a rotation by
//! another process applies at once and there is no cache to get stale; a file that is missing,
//! unreadable or not exactly one token passes nobody, which also keeps an empty file from ever
//! matching an empty credential.
//!
//! It lives in the private `auth` folder ([`crate::private_dir`]: 0700/0600 on Unix, a protected
//! DACL without Users on Windows) and is written through a temporary file there and a rename.
//! Earlier versions kept it in the data root (`<data root>/admin-token`); [`prepare`], which the
//! service (at start and on config changes) and the CLI go through, moves such a file into
//! `auth/` under `auth/.lock` (see [`migrate`]).
//!
//! [`AdminToken`] has no `Display` or `Serialize` and its `Debug` hides the value, so it cannot end
//! up in a log line, an HTTP answer or an error by accident; no error here quotes the file.
//!
//! **The metrics token** (`<data root>/auth/metrics-token`, [`METRICS_FILE_NAME`]) is a second
//! token of the same kind and the same rules (private folder, read per check, written through a
//! temporary file and a rename under `auth/.lock`), for a Prometheus scraper: `server::auth`
//! accepts it on `GET /prometheus` only, and anywhere else it is a wrong token. It is made by the
//! first `blue-onyx-prism admin-token --metrics` (never at start: no file, no such token) and
//! replaced by `--rotate` with it ([`for_metrics_command`]). A scraper's config then holds a
//! credential that reads metrics and nothing else.

use crate::cli::shown::{self, ShownCommand};
use crate::config::Config;
use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// File name in `<data root>/auth/` (and, from earlier versions, in the data root itself).
pub const FILE_NAME: &str = "admin-token";
/// The metrics token's file name in `<data root>/auth/` (see the module docs).
pub const METRICS_FILE_NAME: &str = "metrics-token";
/// Hex characters of a token (256 bits).
const TOKEN_LEN: usize = 64;
/// The most of the file that is read: a token, its newline and room for the file to be too long.
const READ_LIMIT: u64 = 256;

/// A well-formed token. See the module docs for what it refuses to do.
#[derive(Clone, PartialEq, Eq)]
pub struct AdminToken(String);

impl std::fmt::Debug for AdminToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("AdminToken(..)")
    }
}

impl AdminToken {
    /// The value, for `admin-token` to print and for the CLI's own clients (`diagnostics`, the
    /// load test) to send as a bearer. Nothing else should call this.
    pub fn reveal(&self) -> &str {
        &self.0
    }

    /// Whether `presented` is this token, in time that depends on neither: both are hashed and
    /// the digests compared with no early exit.
    pub fn matches(&self, presented: &[u8]) -> bool {
        crate::secret::digest_eq(self.0.as_bytes(), presented)
    }
}

/// Where the token of `config` lives: `<data root>/auth/admin-token`, the same for the service
/// and the CLI. No I/O; [`prepare`] makes the folder and moves an old file.
pub fn path(config: &Config) -> PathBuf {
    path_in(&config.data_root())
}

/// The token's path under the data root `data_root` (the service checks the one of the data root
/// it started with, `accounts::Auth::data_root`).
pub fn path_in(data_root: &Path) -> PathBuf {
    crate::private_dir::path(data_root).join(FILE_NAME)
}

/// Where the metrics token of `config` lives: `<data root>/auth/metrics-token`.
pub fn metrics_path(config: &Config) -> PathBuf {
    metrics_path_in(&config.data_root())
}

/// The metrics token's path under the data root `data_root`.
pub fn metrics_path_in(data_root: &Path) -> PathBuf {
    crate::private_dir::path(data_root).join(METRICS_FILE_NAME)
}

/// What the token at `path` is called in messages, and the command that prints it.
fn names(path: &Path) -> (&'static str, &'static str) {
    match path.file_name().and_then(|n| n.to_str()) {
        Some(METRICS_FILE_NAME) => ("the metrics token", "blue-onyx-prism admin-token --metrics"),
        Some(FILE_NAME) => ("the API token", "blue-onyx-prism admin-token"),
        // A file of the user's own (the load test's `--token-file`): either token.
        _ => ("the token", "blue-onyx-prism admin-token [--metrics]"),
    }
}

/// Where earlier versions kept it: `<data root>/admin-token`.
pub fn old_path(config: &Config) -> PathBuf {
    config.data_root().join(FILE_NAME)
}

/// 256 bits from the OS as 64 hex characters.
fn generate() -> String {
    crate::secret::random_hex(TOKEN_LEN / 2)
}

/// What [`migrate`] did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Migrated {
    /// No old file: nothing to do.
    Nothing,
    /// The old file was moved into `auth/`.
    Moved,
    /// Both exist: the new one counts, the old one was left alone (a warning names it).
    BothKept,
    /// The old one is no token file of ours to move (a link, a folder, a file with a second name
    /// seen by root, something that is not a token); it was left alone. Why.
    Left(String),
}

/// Move a token file from the data root (`old`) to `new` in the auth folder, under
/// `auth/.lock`: when `new` is missing and `old` exists. The content is written anew through
/// [`crate::private_dir::write_file`] and the old file deleted, never renamed: a renamed file keeps
/// its own permissions (on Windows the data root's, which Users may read), and a link put in its
/// place would come along. The old file is opened without following a link
/// ([`crate::private_dir::nofollow`]); one that cannot be used is left alone
/// ([`Migrated::Left`]), since every start comes by here and has to get its token either way.
/// When both exist the new one wins and the old one is left as it is.
pub fn migrate(old: &Path, new: &Path) -> Result<Migrated> {
    let auth = new
        .parent()
        .context("the admin token file has no parent folder")?;
    let there = |p: &Path| std::fs::symlink_metadata(p).is_ok();
    if !there(old) {
        return Ok(Migrated::Nothing);
    }
    let _held = crate::accounts::lock::lock(auth)?;
    if !there(old) {
        return Ok(Migrated::Nothing);
    }
    if new.exists() {
        return Ok(Migrated::BothKept);
    }
    if !std::fs::symlink_metadata(old).is_ok_and(|m| m.is_file()) {
        return Ok(Migrated::Left("it is a link or no file".to_string()));
    }
    let file = match crate::private_dir::nofollow::open_read(old) {
        Ok(f) => f,
        // A link, a second name, no right to read it.
        Err(e) => return Ok(Migrated::Left(e.to_string())),
    };
    let mut bytes = Vec::new();
    if let Err(e) = file.take(READ_LIMIT + 1).read_to_end(&mut bytes) {
        return Ok(Migrated::Left(e.to_string()));
    }
    let text = match String::from_utf8(bytes) {
        Ok(t) if is_token(t.as_bytes().trim_ascii()) => t,
        _ => return Ok(Migrated::Left("it does not hold a token".to_string())),
    };
    crate::private_dir::write_file(auth, FILE_NAME, &text)?;
    std::fs::remove_file(old).with_context(|| {
        format!(
            "removing the old admin token {} after copying it to {}; delete it by hand",
            old.display(),
            new.display()
        )
    })?;
    Ok(Migrated::Moved)
}

/// Make the auth folder of `config` and move an old token into it ([`migrate`]): the token's
/// path. Both the service and the CLI go through this before they use the token.
pub fn prepare(config: &Config) -> Result<PathBuf> {
    prepare_held(config).map(|(path, _)| path)
}

/// [`prepare`], and the auth folder to keep until the token is written.
fn prepare_held(config: &Config) -> Result<(PathBuf, crate::private_dir::PrivateDir)> {
    let auth = crate::private_dir::ensure(&config.data_root())?;
    let (old, new) = (old_path(config), path(config));
    match migrate(&old, &new)? {
        Migrated::Nothing => {}
        Migrated::Moved => info!(
            from = %old.display(),
            to = %new.display(),
            "moved the admin token into the private auth folder"
        ),
        Migrated::BothKept => warn!(
            "{} is an admin token from an earlier version, but {} exists and is the one in use; \
             delete the old file (it is not read any more)",
            old.display(),
            new.display()
        ),
        Migrated::Left(why) => warn!(
            "{} is where an earlier version kept the admin token, but it was not used ({why}); \
             delete it",
            old.display()
        ),
    }
    Ok((new, auth))
}

/// The token in `path`; `None` when there is no such file.
fn load(path: &Path) -> Result<Option<AdminToken>> {
    let file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(unreadable(path, &e)),
    };
    let mut bytes = Vec::with_capacity(TOKEN_LEN + 2);
    file.take(READ_LIMIT)
        .read_to_end(&mut bytes)
        .map_err(|e| unreadable(path, &e))?;
    let text = bytes.trim_ascii();
    if !is_token(text) {
        let (what, command) = names(path);
        bail!(
            "{} does not hold a token (64 hexadecimal characters), so no request passes with \
             {what}; it was probably edited by hand. Replace it with `{command} --rotate`",
            path.display()
        );
    }
    Ok(Some(AdminToken(String::from_utf8_lossy(text).into_owned())))
}

/// 64 lower-case hexadecimal characters.
fn is_token(text: &[u8]) -> bool {
    text.len() == TOKEN_LEN
        && text
            .iter()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
}

fn unreadable(path: &Path, e: &std::io::Error) -> anyhow::Error {
    let (what, command) = names(path);
    anyhow::anyhow!(
        "could not read {what} in {} ({e}), so no request passes with it{}. `{command} --rotate` \
         replaces the file",
        path.display(),
        shown::if_refused(path, e)
    )
}

/// The token in `path`. Missing, unreadable or malformed is an error: the caller refuses.
pub fn read(path: &Path) -> Result<AdminToken> {
    match load(path)? {
        Some(t) => Ok(t),
        None => {
            let (what, command) = names(path);
            let made = if path.file_name().is_some_and(|n| n == FILE_NAME) {
                "at the service's start, or "
            } else {
                ""
            };
            bail!(
                "{} does not exist, so no request passes with {what}; it is made {made}by \
                 `{command}`",
                path.display()
            )
        }
    }
}

/// The token in `path`, `None` when there is no such file; unreadable or malformed is an error.
pub fn read_if_present(path: &Path) -> Result<Option<AdminToken>> {
    load(path)
}

/// Run `f` under `auth/.lock` (the lock of the folder holding `path`), the one lock of every
/// read-modify-write in `auth/`: the service's `ensure_for` and the CLI's `admin-token` never
/// interleave their check and their write.
fn locked<T>(path: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let dir = path
        .parent()
        .context("the admin token file has no parent folder")?;
    let _held = crate::accounts::lock::lock(dir)?;
    f()
}

/// [`rotate`] without the lock, for a caller that holds `auth/.lock` already.
fn write_new(path: &Path) -> Result<AdminToken> {
    let dir = path
        .parent()
        .context("the admin token file has no parent folder")?;
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .context("the admin token file has no name")?;
    let value = generate();
    crate::private_dir::write_file(dir, name, &format!("{value}\n"))?;
    Ok(AdminToken(value))
}

/// Replace `path` with a new token (a new file: whatever was there, even unusable, goes). Its
/// folder must exist ([`prepare`] makes the real one). A failure leaves the old token working,
/// and no copy of the new one behind. Run as root, the file goes to the folder's owner. Under
/// `auth/.lock`.
pub fn rotate(path: &Path) -> Result<AdminToken> {
    locked(path, || write_new(path))
}

/// The token in `path`, made if there is none (true: made now). A file that exists and cannot be
/// used is an error and stays: replacing it silently would lock out whoever holds the token,
/// and it may only be unreadable for this account. Load, write and read back are one step under
/// `auth/.lock`, so of two first starts (service and CLI) one makes the token and the other
/// returns that same one.
pub fn ensure(path: &Path) -> Result<(AdminToken, bool)> {
    locked(path, || {
        if let Some(t) = load(path)? {
            return Ok((t, false));
        }
        write_new(path)?;
        Ok((read(path)?, true))
    })
}

/// Make the token when there is none, after moving a token of an earlier version into `auth/`
/// ([`prepare`]). A failure is logged and leaves the token closed (the check fails on a missing
/// file); sign-in with an account and detection are not affected.
pub fn ensure_for(config: &Config) {
    let (path, _auth) = match prepare_held(config) {
        Ok(p) => p,
        Err(e) => {
            warn!("the API token is not available (Bearer requests are refused): {e:#}");
            return;
        }
    };
    match ensure(&path) {
        Ok((_, true)) => info!(path = %path.display(), "created the API token"),
        Ok((_, false)) => {}
        Err(e) => warn!("the API token is not available (Bearer requests are refused): {e:#}"),
    }
}

/// The marker in `auth/` that the one-time rotation of [`rotate_once_after_remote_admin`] was
/// done.
pub const ROTATED_MARKER: &str = ".token-rotated-v1";

/// When `config` (as read from its file) still has the retired `allow_remote_admin: true` and
/// this data root has no [`ROTATED_MARKER`] yet: rotate the token once (earlier versions sent it
/// in a cookie over plain HTTP, so it may have been seen on the network), then write the marker.
/// True when it rotated now. Without that key, or with the marker, nothing happens.
pub fn rotate_once_after_remote_admin(config: &Config) -> Result<bool> {
    if !config.allow_remote_admin {
        return Ok(false);
    }
    let (path, _auth) = prepare_held(config)?;
    let auth = path
        .parent()
        .context("the admin token file has no parent folder")?;
    locked(&path, || {
        if auth.join(ROTATED_MARKER).exists() {
            return Ok(false);
        }
        write_new(&path)?;
        crate::private_dir::write_file(
            auth,
            ROTATED_MARKER,
            "The API token was rotated once by the upgrade that retired allow_remote_admin.\n",
        )?;
        Ok(true)
    })
}

/// `blue-onyx-prism admin-token [--rotate]` for `config`: the token to print (made when there is
/// none, replaced with `rotate`), after an old file was moved ([`prepare`]).
pub fn for_command(config: &Config, rotate_it: bool) -> Result<AdminToken> {
    let (path, _auth) = prepare_held(config)?;
    if rotate_it {
        rotate(&path)
    } else {
        Ok(ensure(&path)?.0)
    }
}

/// `blue-onyx-prism admin-token --metrics [--rotate]` for `config`: the metrics token to print
/// (made when there is none, replaced with `rotate`), in the auth folder [`prepare`] makes.
pub fn for_metrics_command(config: &Config, rotate_it: bool) -> Result<AdminToken> {
    let (_, _auth) = prepare_held(config)?;
    let path = metrics_path(config);
    if rotate_it {
        rotate(&path)
    } else {
        Ok(ensure(&path)?.0)
    }
}

/// The command that prints the token of the service using the config at `config`.
pub fn read_command(config: &Path) -> ShownCommand {
    shown::shown_for(config, "admin-token")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A scratch folder, removed on drop (also when the test fails). A removal that fails, such
    /// as antivirus holding a file on Windows, never fails a passing test.
    struct Scratch(std::path::PathBuf);

    impl std::ops::Deref for Scratch {
        type Target = Path;
        fn deref(&self) -> &Path {
            &self.0
        }
    }

    impl AsRef<Path> for Scratch {
        fn as_ref(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn dir() -> Scratch {
        let d = std::env::temp_dir().join(format!("bo_token_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        Scratch(d)
    }

    fn hex64(t: &str) -> bool {
        t.len() == 64
            && t.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    }

    #[test]
    fn ensure_creates_once_and_keeps_the_token() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let (a, created) = ensure(&p).unwrap();
        assert!(created);
        assert!(hex64(a.reveal()), "not 256 bits of hex");
        let (b, created) = ensure(&p).unwrap();
        assert!(!created);
        assert_eq!(a.reveal(), b.reveal());
        assert_eq!(read(&p).unwrap().reveal(), a.reveal());
        let left: Vec<_> = std::fs::read_dir(&d).unwrap().collect();
        assert_eq!(left.len(), 2, "the token and the lock only");
    }

    /// QA-231: concurrent first starts (the service and a CLI command) agree: exactly one makes
    /// the token and every caller returns the one on disk (`auth/.lock` around load, write and
    /// read back, an fs4 lock that conflicts between handles of one process too).
    #[test]
    fn concurrent_first_starts_return_the_token_on_disk() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let results: Vec<(AdminToken, bool)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8).map(|_| s.spawn(|| ensure(&p).unwrap())).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let on_disk = read(&p).unwrap();
        assert!(results.iter().all(|(t, _)| t.reveal() == on_disk.reveal()));
        assert_eq!(results.iter().filter(|(_, created)| *created).count(), 1);
    }

    /// QA-231: rotations racing first starts: every `ensure` returns a token that was on disk
    /// at the time (the first one or a rotation's), and the file ends as the last writer's.
    #[test]
    fn rotations_and_first_starts_never_return_a_lost_token() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let (ensured, rotated): (Vec<AdminToken>, Vec<AdminToken>) = std::thread::scope(|s| {
            let ensures: Vec<_> = (0..6).map(|_| s.spawn(|| ensure(&p).unwrap().0)).collect();
            let rotates: Vec<_> = (0..3).map(|_| s.spawn(|| rotate(&p).unwrap())).collect();
            (
                ensures.into_iter().map(|h| h.join().unwrap()).collect(),
                rotates.into_iter().map(|h| h.join().unwrap()).collect(),
            )
        });
        let on_disk = read(&p).unwrap();
        // The file holds one of the rotations' tokens, or the first start's when every rotation
        // ran before it (then no rotation's token survives, and all ensures agree with it).
        let made: Vec<&str> = ensured
            .iter()
            .chain(rotated.iter())
            .map(AdminToken::reveal)
            .collect();
        assert!(
            made.contains(&on_disk.reveal()),
            "the file holds a returned token"
        );
        // At most one token came from a first start: every other ensure returned a token some
        // caller wrote (the first start's or a rotation's).
        let firsts: std::collections::HashSet<&str> = ensured
            .iter()
            .map(AdminToken::reveal)
            .filter(|t| !rotated.iter().any(|r| r.reveal() == *t))
            .collect();
        assert!(firsts.len() <= 1, "two first starts made a token each");
    }

    fn config_in(root: &Path) -> Config {
        Config {
            download_dir: Some(root.to_path_buf()),
            ..Default::default()
        }
    }

    #[test]
    fn prepare_makes_the_private_folder_when_it_is_missing() {
        let d = dir();
        let config = config_in(&d.join("not").join("yet"));
        let p = prepare(&config).unwrap();
        assert_eq!(p, path(&config));
        assert_eq!(p.parent().unwrap().file_name().unwrap(), "auth");
        assert!(p.parent().unwrap().is_dir());
        assert!(ensure(&p).unwrap().1);
    }

    #[test]
    fn an_old_token_moves_into_the_auth_folder_unchanged() {
        let d = dir();
        let config = config_in(&d);
        let value = "ab".repeat(32);
        std::fs::write(old_path(&config), format!("{value}\n")).unwrap();
        let p = prepare(&config).unwrap();
        assert!(!old_path(&config).exists(), "the old file is gone");
        assert_eq!(std::fs::read_to_string(&p).unwrap(), format!("{value}\n"));
        assert_eq!(read(&p).unwrap().reveal(), value);
        // The command prints that same token, and keeps doing so.
        assert_eq!(for_command(&config, false).unwrap().reveal(), value);
        assert_eq!(for_command(&config, false).unwrap().reveal(), value);
        // Nothing is left in either folder but the token, the lock and the auth folder.
        let mut top: Vec<String> = std::fs::read_dir(&d)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        top.sort();
        assert_eq!(top, ["auth"]);
        let mut inside: Vec<String> = std::fs::read_dir(p.parent().unwrap())
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        inside.sort();
        assert_eq!(inside, [".lock", FILE_NAME]);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }
    }

    #[test]
    fn with_both_files_the_new_one_wins_and_the_old_stays() {
        let d = dir();
        let config = config_in(&d);
        let (old, new) = ("ab".repeat(32), "cd".repeat(32));
        let p = prepare(&config).unwrap();
        std::fs::write(&p, &new).unwrap();
        std::fs::write(old_path(&config), &old).unwrap();
        assert_eq!(migrate(&old_path(&config), &p).unwrap(), Migrated::BothKept);
        prepare(&config).unwrap();
        assert_eq!(std::fs::read_to_string(old_path(&config)).unwrap(), old);
        assert_eq!(for_command(&config, false).unwrap().reveal(), new);
        assert_eq!(migrate(&d.join("none"), &p).unwrap(), Migrated::Nothing);
    }

    /// The metrics token: its own file beside the API token, made by the first `--metrics`
    /// (never at start), kept, replaced by `--rotate`; neither command touches the other token.
    /// A token file of the user's own (the load test's `--token-file`) may hold either token:
    /// its messages say "the token".
    #[test]
    fn a_file_of_another_name_is_just_the_token() {
        let d = dir();
        let p = d.join("scrape.txt");
        let e = format!("{:#}", read(&p).unwrap_err());
        assert!(e.contains("no request passes with the token"), "{e}");
        assert!(
            !e.contains("API token") && !e.contains("service's start"),
            "{e}"
        );
        std::fs::write(&p, "not a token").unwrap();
        let e = format!("{:#}", read(&p).unwrap_err());
        assert!(e.contains("with the token;") && !e.contains("API"), "{e}");
    }

    #[test]
    fn the_metrics_token_is_its_own_file() {
        let d = dir();
        let config = config_in(&d);
        ensure_for(&config);
        let api = read(&path(&config)).unwrap();
        assert!(!metrics_path(&config).exists(), "not made at start");
        assert!(read_if_present(&metrics_path(&config)).unwrap().is_none());
        let e = format!("{:#}", read(&metrics_path(&config)).unwrap_err());
        assert!(e.contains("admin-token --metrics"), "{e}");
        let m = for_metrics_command(&config, false).unwrap();
        assert!(hex64(m.reveal()));
        assert_ne!(m.reveal(), api.reveal());
        assert_eq!(
            metrics_path(&config).parent(),
            path(&config).parent(),
            "in auth/"
        );
        assert_eq!(for_metrics_command(&config, false).unwrap(), m, "kept");
        let rotated = for_metrics_command(&config, true).unwrap();
        assert_ne!(rotated, m);
        assert_eq!(read(&metrics_path(&config)).unwrap(), rotated);
        assert_eq!(read(&path(&config)).unwrap(), api, "the API token stays");
        for_command(&config, true).unwrap();
        assert_eq!(read(&metrics_path(&config)).unwrap(), rotated);
        // A damaged file names its own command.
        std::fs::write(metrics_path(&config), "nope").unwrap();
        let e = format!("{:#}", read(&metrics_path(&config)).unwrap_err());
        assert!(e.contains("admin-token --metrics --rotate"), "{e}");
        assert!(read_if_present(&metrics_path(&config)).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for_metrics_command(&config, true).unwrap();
            let mode = std::fs::metadata(metrics_path(&config))
                .unwrap()
                .permissions()
                .mode();
            assert_eq!(mode & 0o777, 0o600);
        }
    }

    /// The service makes the token at every start, and moves an old one first.
    #[test]
    fn the_service_ensures_the_token_and_moves_an_old_one() {
        let d = dir();
        let config = config_in(&d);
        ensure_for(&config);
        let made = read(&path(&config)).unwrap();
        ensure_for(&config);
        assert_eq!(
            read(&path(&config)).unwrap().reveal(),
            made.reveal(),
            "kept"
        );
        let d = dir();
        let config = config_in(&d);
        std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
        ensure_for(&config);
        assert!(!old_path(&config).exists());
        assert_eq!(read(&path(&config)).unwrap().reveal(), "ab".repeat(32));
    }

    /// An old config with `allow_remote_admin: true` rotates the token once (marker), never again,
    /// and a config without the key never does.
    #[test]
    fn remote_admin_in_an_old_config_rotates_the_token_once() {
        let d = dir();
        let mut config = config_in(&d);
        std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
        ensure_for(&config);
        assert!(
            !rotate_once_after_remote_admin(&config).unwrap(),
            "key absent"
        );
        assert_eq!(read(&path(&config)).unwrap().reveal(), "ab".repeat(32));
        config.allow_remote_admin = true;
        assert!(rotate_once_after_remote_admin(&config).unwrap());
        let new = read(&path(&config)).unwrap();
        assert_ne!(new.reveal(), "ab".repeat(32));
        let marker = path(&config).parent().unwrap().join(ROTATED_MARKER);
        assert!(marker.is_file());
        assert!(
            !std::fs::read_to_string(&marker)
                .unwrap()
                .contains(new.reveal())
        );
        assert!(!rotate_once_after_remote_admin(&config).unwrap(), "once");
        assert_eq!(read(&path(&config)).unwrap().reveal(), new.reveal());
    }

    #[test]
    fn rotating_through_the_command_replaces_the_moved_token() {
        let d = dir();
        let config = config_in(&d);
        std::fs::write(old_path(&config), "ab".repeat(32)).unwrap();
        let t = for_command(&config, true).unwrap();
        assert_ne!(t.reveal(), "ab".repeat(32));
        assert!(!old_path(&config).exists());
        assert_eq!(read(&path(&config)).unwrap().reveal(), t.reveal());
    }

    #[test]
    fn ensure_never_replaces_a_file_it_cannot_use() {
        let d = dir();
        let p = d.join(FILE_NAME);
        std::fs::write(&p, "not a token").unwrap();
        let e = format!("{:#}", ensure(&p).unwrap_err());
        assert!(e.contains("--rotate"), "{e}");
        assert!(!e.contains("not a token"), "{e}");
        assert_eq!(std::fs::read_to_string(&p).unwrap(), "not a token");
    }

    #[test]
    fn tokens_differ_and_rotate_replaces_the_file() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let (a, _) = ensure(&p).unwrap();
        let b = rotate(&p).unwrap();
        assert_ne!(a.reveal(), b.reveal());
        assert!(hex64(b.reveal()));
        assert_eq!(read(&p).unwrap().reveal(), b.reveal());
        // An unusable file does not stop a rotation: it is the way out.
        std::fs::write(&p, "").unwrap();
        assert!(hex64(rotate(&p).unwrap().reveal()));
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 2, "token + lock");
    }

    /// A service and a CLI starting together: every caller gets the token that ends up on disk and
    /// only one made it.
    #[test]
    fn concurrent_first_starts_agree_on_one_token() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let results: Vec<(AdminToken, bool)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..8).map(|_| s.spawn(|| ensure(&p).unwrap())).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let on_disk = read(&p).unwrap();
        for (t, _) in &results {
            assert_eq!(t.reveal(), on_disk.reveal());
        }
        assert_eq!(results.iter().filter(|(_, made)| *made).count(), 1);
    }

    /// A held `auth/.lock` holds `ensure` back: nothing is written until it is released.
    #[test]
    fn ensure_waits_for_the_auth_lock() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let held = crate::accounts::lock::lock(&d).unwrap();
        std::thread::scope(|s| {
            let h = s.spawn(|| ensure(&p).unwrap());
            std::thread::sleep(std::time::Duration::from_millis(150));
            assert!(!p.exists(), "written while another holder had the lock");
            drop(held);
            assert!(h.join().unwrap().1);
        });
    }

    #[cfg(unix)]
    #[test]
    fn the_file_is_private_on_unix() {
        use std::os::unix::fs::PermissionsExt;
        let d = dir();
        let p = d.join(FILE_NAME);
        let mode = |p: &Path| std::fs::metadata(p).unwrap().permissions().mode() & 0o777;
        ensure(&p).unwrap();
        assert_eq!(mode(&p), 0o600);
        rotate(&p).unwrap();
        assert_eq!(mode(&p), 0o600);
    }

    /// Reading fails closed: nothing but one well-formed token counts, so an empty file can
    /// never match an empty credential.
    #[test]
    fn read_refuses_everything_but_one_token() {
        let d = dir();
        let p = d.join(FILE_NAME);
        assert!(read(&p).is_err(), "missing");
        let good = "ab".repeat(32);
        for bad in [
            String::new(),
            "\n".into(),
            "abc".into(),
            format!("{good}a"),
            good.replace('a', "z"),
            format!("{good}\n{good}"),
            "A".repeat(10_000),
        ] {
            std::fs::write(&p, &bad).unwrap();
            let e = format!("{:#}", read(&p).unwrap_err());
            assert!(bad.len() < 8 || !e.contains(&bad), "{e}");
        }
        std::fs::write(&p, format!("{good}\n")).unwrap();
        assert_eq!(read(&p).unwrap().reveal(), good);
        // A directory in its place, what an unreadable file looks like on every OS.
        std::fs::remove_file(&p).unwrap();
        std::fs::create_dir(&p).unwrap();
        assert!(read(&p).is_err());
    }

    #[test]
    fn matches_needs_the_exact_token() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let (t, _) = ensure(&p).unwrap();
        let value = t.reveal().to_string();
        assert!(t.matches(value.as_bytes()));
        assert!(!t.matches(b""));
        assert!(!t.matches(&value.as_bytes()[..63]));
        assert!(!t.matches(format!("{value}0").as_bytes()));
    }

    #[test]
    fn debug_never_shows_the_value() {
        let d = dir();
        let p = d.join(FILE_NAME);
        let (t, _) = ensure(&p).unwrap();
        assert!(!format!("{t:?}").contains(t.reveal()));
    }

    /// A file that holds no token, at the place where earlier versions kept it, is neither moved nor
    /// an error: the start still gets its token.
    #[test]
    fn an_old_file_without_a_token_is_left_alone() {
        for content in [&b"hunter2"[..], b"\xff\xfe not text", b""] {
            let d = dir();
            let config = config_in(&d);
            std::fs::write(old_path(&config), content).unwrap();
            ensure_for(&config);
            assert_eq!(std::fs::read(old_path(&config)).unwrap(), content);
            assert_ne!(read(&path(&config)).unwrap().reveal().as_bytes(), content);
        }
    }

    /// A link where earlier versions kept the token (every start looks there) is left alone: it is
    /// not moved into `auth/`, its target keeps its mode, and a token of our own is made.
    #[cfg(unix)]
    #[test]
    fn a_link_in_place_of_the_old_token_is_left_alone() {
        use std::os::unix::fs::PermissionsExt;
        let d = dir();
        let config = config_in(&d);
        let target = d.join("theirs");
        std::fs::write(&target, "ab".repeat(32)).unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o644)).unwrap();
        std::os::unix::fs::symlink(&target, old_path(&config)).unwrap();
        ensure_for(&config);
        let mode = std::fs::metadata(&target).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o644, "the target's mode changed");
        let p = path(&config);
        assert!(std::fs::symlink_metadata(&p).unwrap().is_file());
        assert_ne!(read(&p).unwrap().reveal(), "ab".repeat(32));
        assert!(
            std::fs::symlink_metadata(old_path(&config))
                .unwrap()
                .is_symlink()
        );
    }
}
