//! The Hugging Face token of gated downloads ([`catalog::GATED`], SAM 3): where it comes from
//! ([`lookup`]: `HF_TOKEN`, then the login of `blue-onyx-prism hf-login` in
//! `<data root>/tools/hf/token`, then the `hf` CLI's file), what an answer of Hugging Face means
//! ([`refusal`], [`probe`]), `hf-login` / `hf-logout` ([`login`], [`logout`]) and the command the
//! page shows ([`login_command`]).
//!
//! The value leaves this module only through [`HfToken::secret`], for one `Authorization` header to
//! the Hugging Face host. [`HfToken`] has no `Display` or `Serialize`, and its `Debug` prints the
//! source only, so a token cannot end up in a log line, an HTTP response or an error by accident.
//! It is never an argument of a command (`Cmd::display()` logs argv, shells keep history), and the
//! helpers stay offline: they get no token.
//!
//! The environment is an injected lookup ([`Env`]), so the tests never touch the process's.

use super::catalog::{self, Gated, Resource};
use super::export::train::TrainPaths;
use super::manager;
use crate::cli::shown::{self, CommandPlace, ShownCommand};
use crate::config::Config;
#[cfg(any(windows, test))]
use crate::private_dir::acl;
use anyhow::{Context, Result, anyhow, bail};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Duration;

/// The only host a token is sent to.
pub const HF_HOST: &str = "huggingface.co";
/// Who a token belongs to.
pub const WHOAMI_URL: &str = "https://huggingface.co/api/whoami-v2";
/// Where an account makes a token.
pub const TOKENS_URL: &str = "https://huggingface.co/settings/tokens";
/// Header Hugging Face adds to a refusal from a gated repo.
pub const ERROR_CODE_HEADER: &str = "x-error-code";
/// Its value.
pub const GATED_REPO: &str = "GatedRepo";

/// How long [`probe`] and [`whoami`] wait for an answer.
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Reads one environment variable.
pub type Env<'a> = &'a dyn Fn(&str) -> Option<String>;

/// The process's environment.
fn process_env(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Where a token was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenSource {
    /// `HF_TOKEN`.
    Env,
    /// `<data root>/tools/hf/token`, written by `hf-login`.
    Saved,
    /// The file of `hf auth login`.
    HfCli,
}

impl TokenSource {
    /// For people: the page and the error messages.
    pub const fn label(self) -> &'static str {
        match self {
            TokenSource::Env => "the HF_TOKEN environment variable",
            TokenSource::Saved => "the saved login (hf-login)",
            TokenSource::HfCli => "the hf CLI's login file",
        }
    }
}

/// A token and where it came from. See the module docs for what it refuses to do.
#[derive(Clone, PartialEq, Eq)]
pub struct HfToken {
    value: String,
    source: TokenSource,
}

impl std::fmt::Debug for HfToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HfToken")
            .field("source", &self.source)
            .finish_non_exhaustive()
    }
}

impl HfToken {
    /// `raw` without the whitespace around it. What cannot go into an HTTP header is refused;
    /// the reason does not quote it.
    pub fn new(raw: &str, source: TokenSource) -> Result<Self, String> {
        let value = raw.trim();
        if value.is_empty() {
            return Err("it is empty".to_string());
        }
        if !value.bytes().all(|b| b.is_ascii_graphic()) {
            return Err("it has characters a token cannot have".to_string());
        }
        Ok(Self {
            value: value.to_string(),
            source,
        })
    }

    /// The value, for the `Authorization` header. Nothing else should call this.
    pub(crate) fn secret(&self) -> &str {
        &self.value
    }

    pub fn source(&self) -> TokenSource {
        self.source
    }

    /// Tells two tokens apart without keeping or showing either.
    pub(crate) fn fingerprint(&self) -> String {
        manager::sha256_hex(self.value.as_bytes())
    }
}

/// What [`lookup`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    Found(HfToken),
    /// The first source that exists does not give a token. It wins over the sources below it: a
    /// login the service cannot read should be fixed, not silently replaced by another account.
    Unreadable {
        source: TokenSource,
        /// The file (None: `HF_TOKEN`).
        path: Option<PathBuf>,
        reason: String,
    },
    Missing,
}

impl Lookup {
    pub fn token(&self) -> Option<&HfToken> {
        match self {
            Lookup::Found(t) => Some(t),
            _ => None,
        }
    }

    /// What is wrong with an [`Lookup::Unreadable`] source and what to do; None otherwise.
    pub fn problem(&self) -> Option<String> {
        let Lookup::Unreadable {
            source,
            path,
            reason,
        } = self
        else {
            return None;
        };
        Some(match path {
            Some(p) => format!(
                "{} ({}) cannot be read: {reason}. This account needs to read it: fix its \
                 permissions, or sign in again with the command below",
                source.label(),
                p.display()
            ),
            None => format!(
                "{} is not usable: {reason}. Correct it or unset it",
                source.label()
            ),
        })
    }
}

/// The file name of the saved login in `<data root>/tools/hf`.
const TOKEN_FILE: &str = "token";

/// Where `hf-login` keeps the token under `data_root`.
pub fn saved_token_path(data_root: &Path) -> PathBuf {
    data_root.join("tools").join("hf").join(TOKEN_FILE)
}

/// The files of `hf auth login`, as `huggingface_hub` finds them, first one first.
fn hf_cli_paths(env: Env<'_>) -> Vec<PathBuf> {
    let set = |name: &str| env(name).filter(|v| !v.trim().is_empty());
    let mut out = Vec::new();
    if let Some(p) = set("HF_TOKEN_PATH") {
        out.push(PathBuf::from(p));
    }
    if let Some(p) = set("HF_HOME") {
        out.push(Path::new(&p).join("token"));
    }
    if let Some(p) = set("XDG_CACHE_HOME") {
        out.push(Path::new(&p).join("huggingface").join("token"));
    }
    if let Some(home) = set(if cfg!(windows) { "USERPROFILE" } else { "HOME" }) {
        out.push(
            Path::new(&home)
                .join(".cache")
                .join("huggingface")
                .join("token"),
        );
    }
    out
}

/// The token in `path`. None: no such file, or an empty one (`hf auth logout` may leave that).
fn from_file(path: &Path, source: TokenSource) -> Option<Lookup> {
    let unreadable = |reason: String| {
        Some(Lookup::Unreadable {
            source,
            path: Some(path.to_path_buf()),
            reason,
        })
    };
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
        Err(e) => return unreadable(e.to_string()),
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return unreadable("it is not text".to_string());
    };
    if text.trim().is_empty() {
        return None;
    }
    match HfToken::new(text, source) {
        Ok(t) => Some(Lookup::Found(t)),
        Err(reason) => unreadable(reason),
    }
}

/// What the files below `HF_TOKEN` hold.
fn lookup_files(env: Env<'_>, data_root: &Path) -> Lookup {
    from_file(&saved_token_path(data_root), TokenSource::Saved)
        .or_else(|| {
            hf_cli_paths(env)
                .iter()
                .find_map(|p| from_file(p, TokenSource::HfCli))
        })
        .unwrap_or(Lookup::Missing)
}

/// The token to use, with `env` as the environment: `HF_TOKEN`, then `hf-login`'s file, then the
/// `hf` CLI's (`HF_TOKEN_PATH`, `HF_HOME/token`, `XDG_CACHE_HOME/huggingface/token`,
/// `~/.cache/huggingface/token`). An unset or blank variable and a missing or empty file are
/// skipped; see [`Lookup::Unreadable`] for the rest.
pub fn lookup_with(env: Env<'_>, data_root: &Path) -> Lookup {
    match env("HF_TOKEN").filter(|v| !v.trim().is_empty()) {
        Some(raw) => match HfToken::new(&raw, TokenSource::Env) {
            Ok(t) => Lookup::Found(t),
            Err(reason) => Lookup::Unreadable {
                source: TokenSource::Env,
                path: None,
                reason,
            },
        },
        None => lookup_files(env, data_root),
    }
}

/// [`lookup_with`] on the process's environment.
pub fn lookup(data_root: &Path) -> Lookup {
    lookup_with(&process_env, data_root)
}

/// `HF_TOKEN` is in use and hides a login on disk: signing in again will not change the token
/// this process sends.
pub fn env_overrides_login_with(env: Env<'_>, data_root: &Path) -> bool {
    lookup_with(env, data_root)
        .token()
        .is_some_and(|t| t.source() == TokenSource::Env)
        && lookup_files(env, data_root) != Lookup::Missing
}

/// [`env_overrides_login_with`] on the process's environment.
pub fn env_overrides_login(data_root: &Path) -> bool {
    env_overrides_login_with(&process_env, data_root)
}

#[cfg(unix)]
use crate::private_dir::{chown_to, nofollow};

/// Unix: the token's folder `dir` (`tools/hf`) is 0700, and run as root (`sudo hf-login`) it and
/// `tools` are handed to the data root's owner when root owns them, or the service could not
/// read the token (nor add its own folders to a `tools` that root created). Who we are is read
/// from the folder (no libc call): a folder made by root is root's. The token file itself is
/// handed to the folder's owner by [`crate::private_dir::write_file`].
///
/// Both folders are opened as themselves ([`nofollow`]). A `tools` that is a link (to another
/// disk) is fine for the service's account, but root does not work through one.
#[cfg(unix)]
fn hand_over_folder(data_root: &Path, dir: &Path) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let folder = nofollow::open_dir(dir)
        .and_then(|f| nofollow::set_mode(&f, 0o700).map(|()| f))
        .with_context(|| format!("restricting {}", dir.display()))?;
    let (me, _) = nofollow::owner(&folder).with_context(|| format!("reading {}", dir.display()))?;
    let root_meta =
        std::fs::metadata(data_root).with_context(|| format!("reading {}", data_root.display()))?;
    let owner = (root_meta.uid(), root_meta.gid());
    if chown_to(me, owner).is_none() {
        return Ok(());
    }
    let tools = dir.parent().unwrap_or(data_root);
    nofollow::open_dir(tools)
        .and_then(|f| nofollow::hand_over(&f, owner))
        .with_context(|| format!("giving {} to uid {}", tools.display(), owner.0))?;
    nofollow::hand_over(&folder, owner)
        .with_context(|| format!("giving {} to uid {}", dir.display(), owner.0))
}

/// What the user reads when the token's folder could not be protected (Windows; `why` from
/// [`acl::protect`]).
#[cfg(any(windows, test))]
fn unprotected_warning(dir: &Path, why: &str) -> String {
    format!(
        "could not restrict {} to the service's account, Administrators and you ({why}). The \
         token is saved, but the folder keeps the permissions of its parent, so other \
         accounts on this computer may be able to read it. Run this command again from an \
         elevated terminal (Run as administrator); if that fails too, the drive may not \
         support NTFS permissions: keep the data folder on an NTFS drive.",
        dir.display()
    )
}

/// The Windows half of [`save`]: who may reach the token's folder. `tools\hf` gets a protected
/// DACL ([`acl::protect_private_folder`]): Administrators and SYSTEM (full control, the
/// uninstaller and `hf-logout` of another admin), the account running this login (full control),
/// the service's account (read: it never writes the token). The warning for the user when that
/// failed.
#[cfg(windows)]
fn protect_token_folder(dir: &Path) -> Option<String> {
    acl::protect_private_folder(dir, acl::ServiceAccess::Read)
        .err()
        .map(|why| unprotected_warning(dir, &why))
}

/// Unix needs nothing first: the file is 0600 from its first byte, and `hand_over_folder`
/// closes the folder.
#[cfg(not(windows))]
fn protect_token_folder(_dir: &Path) -> Option<String> {
    None
}

/// A saved login.
#[derive(Debug)]
pub struct Saved {
    pub path: PathBuf,
    /// The login stands, but its folder could not be protected: tell the user.
    pub warning: Option<String>,
}

/// Save `token` as the login under `data_root`.
pub fn save(data_root: &Path, token: &HfToken) -> Result<Saved> {
    save_with(data_root, token, &protect_token_folder)
}

/// [`save`] with `protect` as the folder's protection, run before the token is on disk. The old
/// login stays until the rename replaces it, so a failure at any point leaves it working, and no
/// copy of the new token behind.
fn save_with(
    data_root: &Path,
    token: &HfToken,
    protect: &dyn Fn(&Path) -> Option<String>,
) -> Result<Saved> {
    let path = saved_token_path(data_root);
    let dir = path
        .parent()
        .context("the token file has no parent directory")?;
    let tools = dir.parent().unwrap_or(data_root);
    std::fs::create_dir_all(tools).with_context(|| format!("creating {}", tools.display()))?;
    if crate::backend::load_guard::rights().is_elevated() {
        // Not through a link another account may have put there.
        crate::private_dir::refuse_link(tools)?;
    }
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    // Held until the token is written; before any permission is read.
    let _held = crate::private_dir::hold(&[tools, dir])?;
    let warning = protect(dir);
    if let Some(w) = &warning {
        tracing::warn!("{w}");
    }
    #[cfg(unix)]
    hand_over_folder(data_root, dir)?;
    // `.token.<uuid>.tmp`, 0600 from its first byte, handed to the folder's owner when run as
    // root, synced, then renamed over the old login, retried while Windows reports the file in
    // use (`crate::private_dir::write_file`; a failure removes it).
    crate::private_dir::write_file(dir, TOKEN_FILE, token.secret())?;
    Ok(Saved { path, warning })
}

/// Delete the saved login. Returns whether there was one.
pub fn remove_saved(data_root: &Path) -> Result<bool> {
    let path = saved_token_path(data_root);
    let dir = path.parent().unwrap_or(data_root);
    if !dir.is_dir() {
        return Ok(false);
    }
    // An elevated command deletes nothing behind a link the service's account put there.
    let _held = crate::private_dir::hold(&[dir.parent().unwrap_or(data_root), dir])?;
    match std::fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e).with_context(|| format!("removing {}", path.display())),
    }
}

// ---------------------------------------------------------------------------------------------
// What Hugging Face answered
// ---------------------------------------------------------------------------------------------

/// Why a gated repo said no. Measured on `facebook/sam3`: no token or a bad one = 401, a valid
/// token of an account not approved = 403, both with `X-Error-Code: GatedRepo`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    NeedsLogin,
    NeedsAccess,
}

/// Whether the account may read a gated repo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Access {
    Granted,
    Refused(Refusal),
}

/// The refusal in a response: a 401 or 403 from the Hugging Face host, or from anywhere with the
/// gated header. A 403 from the CDN without that header (an expired signed URL) is not one.
pub fn refusal(status: u16, gated_header: bool, from_hf: bool) -> Option<Refusal> {
    if !(gated_header || from_hf) {
        return None;
    }
    match status {
        401 => Some(Refusal::NeedsLogin),
        403 => Some(Refusal::NeedsAccess),
        _ => None,
    }
}

/// `headers` carry `X-Error-Code: GatedRepo`.
pub fn has_gated_header(headers: &reqwest::header::HeaderMap) -> bool {
    headers
        .get(ERROR_CODE_HEADER)
        .and_then(|v| v.to_str().ok())
        .is_some_and(|v| v.trim() == GATED_REPO)
}

/// `url`'s host is exactly `host`.
pub fn url_on_host(url: &str, host: &str) -> bool {
    reqwest::Url::parse(url)
        .ok()
        .and_then(|u| u.host_str().map(|h| h.eq_ignore_ascii_case(host)))
        .unwrap_or(false)
}

/// `req` with the token when `url` is on `host` and there is a token. A redirect to another host
/// loses the header: reqwest strips it (a test holds it to that).
pub(crate) fn signed(
    req: reqwest::RequestBuilder,
    url: &str,
    token: Option<&HfToken>,
    host: &str,
) -> reqwest::RequestBuilder {
    match token {
        Some(t) if url_on_host(url, host) => req.bearer_auth(t.secret()),
        _ => req,
    }
}

/// What to tell the user about a refusal of `gated`. `token`: the source of the token that was
/// sent, if one was.
pub fn refusal_message(refusal: Refusal, gated: &Gated, token: Option<TokenSource>) -> String {
    match (refusal, token) {
        (Refusal::NeedsLogin, None) => format!(
            "Hugging Face asks for a login for this repo and no token is set up. Accept the {} \
             at {}, then sign in with the hf-login command the Auto-label tab's SAM 3 panel shows \
             with its full path (a read-only token is enough) and try again",
            gated.license, gated.repo_url
        ),
        (Refusal::NeedsLogin, Some(s)) => format!(
            "Hugging Face refused the token from {} (expired, revoked or mistyped). Make a new \
             read-only token at {TOKENS_URL}, sign in with the hf-login command the Auto-label \
             tab's SAM 3 panel shows with its full path and try again",
            s.label()
        ),
        (Refusal::NeedsAccess, source) => format!(
            "the account behind {} has no access to this repo yet. Request it at {} ({}) and try \
             again once it is approved. A fine-grained token also needs read access to public \
             gated repos",
            source.map_or("the token", TokenSource::label),
            gated.repo_url,
            gated.license
        ),
    }
}

/// Ask Hugging Face whether the account behind `token` can read `url` (the pinned `config.json`
/// of a gated repo). Reads one byte. `Err`: no usable answer (network, a server error).
pub async fn probe(
    client: &reqwest::Client,
    url: &str,
    token: Option<&HfToken>,
    host: &str,
) -> Result<Access> {
    let req = client
        .get(url)
        .header(reqwest::header::RANGE, "bytes=0-0")
        .timeout(REQUEST_TIMEOUT);
    let resp = signed(req, url, token, host)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("asking {host} about the gated repo"))?;
    let status = resp.status();
    if status.is_success() {
        return Ok(Access::Granted);
    }
    let from_hf = resp.url().host_str() == Some(host);
    match refusal(status.as_u16(), has_gated_header(resp.headers()), from_hf) {
        Some(r) => Ok(Access::Refused(r)),
        None => bail!("{host} answered {status}; try again in a moment"),
    }
}

/// The account name of `token`, from `url` ([`WHOAMI_URL`]). `Err`: the token was refused, or no
/// usable answer.
pub async fn whoami(client: &reqwest::Client, url: &str, token: &HfToken) -> Result<String> {
    #[derive(serde::Deserialize)]
    struct Who {
        name: String,
    }
    let resp = client
        .get(url)
        .bearer_auth(token.secret())
        .timeout(REQUEST_TIMEOUT)
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .context("asking Hugging Face who this token belongs to")?;
    let status = resp.status();
    if status == reqwest::StatusCode::UNAUTHORIZED {
        bail!(
            "Hugging Face refused this token (expired, revoked or mistyped); nothing was saved. \
             Make a read-only token at {TOKENS_URL} and run this again"
        );
    }
    if !status.is_success() {
        bail!("Hugging Face answered {status}; nothing was saved. Try again in a moment");
    }
    let who: Who = resp
        .json()
        .await
        .map_err(reqwest::Error::without_url)
        .context("reading Hugging Face's answer; nothing was saved")?;
    Ok(who.name)
}

// ---------------------------------------------------------------------------------------------
// SAM 3 on disk
// ---------------------------------------------------------------------------------------------

/// The SAM 3 pin.
pub fn sam3_resource() -> Option<&'static Resource> {
    catalog::autolabel_weights(catalog::SAM3_KEY)
}

/// The pinned file that tells whether an account has access.
pub fn probe_url(res: &Resource) -> Option<&'static str> {
    res.parts
        .iter()
        .find(|p| p.file_name == "config.json")
        .map(|p| p.url)
}

/// Every file of `res` is in `dir` at its pinned size. The hash is the manager's to check, but a
/// folder that passes this needs no download, so no login.
pub fn parts_present(res: &Resource, dir: &Path) -> bool {
    res.parts.iter().all(|p| {
        std::fs::metadata(dir.join(p.file_name)).is_ok_and(|m| m.is_file() && m.len() == p.size)
    })
}

/// SAM 3 is installed: verified by hash, its manifest written.
pub fn sam3_ready(paths: &TrainPaths) -> bool {
    sam3_resource()
        .is_some_and(|r| manager::is_installed(r, &crate::training::pyenv::weights_dir(paths, r)))
}

/// [`parts_present`] for SAM 3: installed, or adoptable with no network.
pub fn sam3_parts_present(paths: &TrainPaths) -> bool {
    sam3_resource()
        .is_some_and(|r| parts_present(r, &crate::training::pyenv::weights_dir(paths, r)))
}

// ---------------------------------------------------------------------------------------------
// The command shown
// ---------------------------------------------------------------------------------------------

/// The command that signs in for the service at `place` and how to run it ([`shown::shown`]).
fn login_command(place: &CommandPlace<'_>) -> ShownCommand {
    let mut c = shown::shown(place, "hf-login");
    c.note.push_str(
        " The command then asks for your Hugging Face token and does not show what you paste; a \
         read-only token is enough.",
    );
    c
}

/// [`login_command`] for this process, serving the config at `config`.
pub fn login_command_for(config: &Path) -> ShownCommand {
    shown::with_place(config, login_command)
}

// ---------------------------------------------------------------------------------------------
// hf-login, hf-logout
// ---------------------------------------------------------------------------------------------

/// What a login talks to.
#[derive(Debug, Clone, Copy)]
struct Endpoints<'a> {
    whoami: &'a str,
    probe: &'a str,
    host: &'a str,
}

/// What a login found.
#[derive(Debug)]
struct LoginReport {
    name: String,
    path: PathBuf,
    /// Err: the access check itself failed; the login still stands.
    access: Result<Access, String>,
    /// The token's folder could not be protected ([`Saved::warning`]).
    warning: Option<String>,
}

impl LoginReport {
    /// The answer of `hf-login`.
    fn text(&self, gated: Option<&Gated>) -> String {
        let access = match &self.access {
            Ok(Access::Granted) => "yes".to_string(),
            Ok(Access::Refused(_)) => match gated {
                Some(g) => format!("not yet (request it at {}, {})", g.repo_url, g.license),
                None => "not yet".to_string(),
            },
            Err(e) => format!("unknown ({e})"),
        };
        let saved = format!(
            "Logged in as {}, SAM 3 access: {access}\nSaved to {}. A read-only token is enough.",
            self.name,
            self.path.display()
        );
        match &self.warning {
            Some(w) => format!("{saved}\nwarning: {w}"),
            None => saved,
        }
    }
}

/// Validate `token`, save it under `data_root`, then see what it can read.
async fn sign_in(
    client: &reqwest::Client,
    at: Endpoints<'_>,
    data_root: &Path,
    token: &HfToken,
) -> Result<LoginReport> {
    let name = whoami(client, at.whoami, token).await?;
    let Saved { path, warning } = save(data_root, token)?;
    let access = probe(client, at.probe, Some(token), at.host)
        .await
        .map_err(|e| format!("{e:#}"));
    Ok(LoginReport {
        name,
        path,
        access,
        warning,
    })
}

/// The token from the terminal with no echo, or from stdin when piped. Never from argv.
fn read_secret() -> Result<String> {
    use std::io::{BufRead, IsTerminal};
    eprintln!("Paste a Hugging Face token ({TOKENS_URL}). A read-only token is enough.");
    if std::io::stdin().is_terminal() {
        rpassword::prompt_password("Token (hidden): ").context("reading the token")
    } else {
        let mut line = String::new();
        std::io::stdin()
            .lock()
            .read_line(&mut line)
            .context("reading the token from stdin")?;
        Ok(line)
    }
}

/// `blue-onyx-prism hf-login`.
pub fn login(config: &Config) -> Result<()> {
    let raw = read_secret()?;
    let token = HfToken::new(&raw, TokenSource::Saved)
        .map_err(|why| anyhow!("that is not a token: {why}"))?;
    let root = config.data_root();
    let res = sam3_resource().context("this build has no SAM 3 pin")?;
    let probe = probe_url(res).context("the SAM 3 pin has no config.json")?;
    let client = manager::http_client()?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("creating the async runtime")?;
    let report = rt.block_on(sign_in(
        &client,
        Endpoints {
            whoami: WHOAMI_URL,
            probe,
            host: HF_HOST,
        },
        &root,
        &token,
    ))?;
    println!("{}", report.text(catalog::gated(res.id)));
    if env_overrides_login(&root) {
        println!("note: HF_TOKEN is set here, and it wins over this login while it stays set.");
    }
    Ok(())
}

/// `blue-onyx-prism hf-logout`: deletes the saved login. Says what is still in effect, because
/// the `hf` CLI's file and `HF_TOKEN` are not ours to remove.
pub fn logout(config: &Config) -> Result<()> {
    let root = config.data_root();
    let path = saved_token_path(&root);
    if remove_saved(&root)? {
        println!("Removed the saved login {}.", path.display());
    } else {
        println!("No saved login at {}.", path.display());
    }
    if let Some(t) = lookup(&root).token() {
        println!(
            "note: a token is still in use, from {}.",
            t.source().label()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
