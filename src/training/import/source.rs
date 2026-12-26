//! What an import reads: local video files and image folders (Blue Iris clip and alert folders
//! included), a video URL, or pinned open footage. Pure planning plus a directory walk:
//! [`discover`] lists the videos and images under a path (Blue Iris `.bvr` clips are counted and
//! explained, never read), [`check_url`] refuses URLs of unsecured-camera aggregators, internal
//! hosts, user names and passwords, and anything but http(s), [`check_resolved`] refuses names that
//! resolve to an internal address, [`redact_url`] is how a URL is shown and recorded,
//! [`check_license`] enforces the per-import licence confirmation, and
//! [`blue_iris_time`] (wall time in the configured zone) / [`camera_of`] read Blue Iris file names
//! (`Driveway.20240315_083012.mp4`).

use anyhow::{Result, bail};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use tracing::debug;

/// Video extensions read by the import (PyAV / FFmpeg decodes them).
pub const VIDEO_EXTS: [&str; 4] = ["mp4", "mkv", "avi", "mov"];
/// Image extensions read by the import.
pub const IMAGE_EXTS: [&str; 4] = ["jpg", "jpeg", "png", "bmp"];
/// Most files a folder import lists.
pub const MAX_FILES: usize = 20_000;
/// Deepest folder level walked below the import path.
pub const MAX_DEPTH: usize = 6;

/// Hosts (and their subdomains) that list unsecured or private cameras without their owners'
/// consent. Footage from them is never imported, whatever licence is claimed.
pub const DENYLIST: [&str; 12] = [
    "insecam.org",
    "insecam.com",
    "insecam.net",
    "insecam.cc",
    "opentopia.com",
    "shodan.io",
    "camhacker.com",
    "camhackers.com",
    "lookcam.com",
    "unsecuredcams.com",
    "unsecuredcameras.com",
    "openipcam.com",
];

/// Where the frames come from.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase", tag = "kind", content = "value")]
pub enum ImportSource {
    /// A video file, an image, or a folder of them (a Blue Iris clip / alert folder).
    Path(PathBuf),
    /// A video page or file URL, downloaded with yt-dlp.
    Url(String),
    /// Pinned open footage (`meva-sample`).
    Dataset(String),
}

impl ImportSource {
    /// Short text for titles and the provenance (`clip.mp4`, `https://...` as [`redact_url`]
    /// shows it, `meva-sample`).
    pub fn describe(&self) -> String {
        match self {
            ImportSource::Path(p) => p.file_name().map_or_else(
                || p.display().to_string(),
                |n| n.to_string_lossy().into_owned(),
            ),
            ImportSource::Url(u) => redact_url(u),
            ImportSource::Dataset(d) => d.clone(),
        }
    }
}

fn ext_of(p: &Path) -> String {
    p.extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default()
}

/// A video file the import reads.
pub fn is_video(p: &Path) -> bool {
    VIDEO_EXTS.contains(&ext_of(p).as_str())
}

/// An image file the import reads.
pub fn is_image(p: &Path) -> bool {
    IMAGE_EXTS.contains(&ext_of(p).as_str())
}

/// Why a listing stopped before the end of the walk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Stop {
    /// [`MAX_FILES`] videos and images listed, with more entries left.
    Files,
    /// [`Budget::max_dirs`] folders read.
    Folders,
    /// [`Budget::deadline`] passed.
    Time,
    /// [`Budget::cancel`] said so (a newer preview).
    Cancelled,
}

/// Limits of a walk on top of [`MAX_FILES`] and [`MAX_DEPTH`] (the preview's budget; an import
/// lists with [`Budget::default`], no further limit).
#[derive(Default)]
pub struct Budget<'a> {
    /// Most videos and images listed (None = [`MAX_FILES`]; smaller in tests).
    pub max_files: Option<usize>,
    /// Most folders read (`read_dir` calls).
    pub max_dirs: Option<usize>,
    /// The walk stops when this passes (checked per folder and every [`CHECK_EVERY`] entries).
    pub deadline: Option<std::time::Instant>,
    /// Stop when this answers true (checked like the deadline).
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
    /// Sum the sizes of the videos and images into [`Discovered::bytes`].
    pub sizes: bool,
}

/// Entries between two checks of the deadline and the cancel flag inside one folder.
pub const CHECK_EVERY: usize = 256;

impl std::fmt::Debug for Budget<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Budget")
            .field("max_files", &self.max_files)
            .field("max_dirs", &self.max_dirs)
            .field("deadline", &self.deadline)
            .field("cancel", &self.cancel.is_some())
            .field("sizes", &self.sizes)
            .finish()
    }
}

impl Budget<'_> {
    fn interrupted(&self) -> Option<Stop> {
        if self.cancel.is_some_and(|c| c()) {
            return Some(Stop::Cancelled);
        }
        if self
            .deadline
            .is_some_and(|d| std::time::Instant::now() >= d)
        {
            return Some(Stop::Time);
        }
        None
    }
}

/// What a path holds.
#[derive(Debug, Clone, Default, PartialEq, Eq, serde::Serialize)]
pub struct Discovered {
    pub videos: Vec<PathBuf>,
    pub images: Vec<PathBuf>,
    /// Blue Iris `.bvr` clips (not readable: export them to MP4 in Blue Iris).
    pub bvr: usize,
    /// Other files skipped.
    pub other: usize,
    /// The listing stopped early ([`Discovered::stopped`] says why).
    pub truncated: bool,
    pub stopped: Option<Stop>,
    /// Folders read.
    pub dirs: usize,
    /// Size of the videos and images (only with [`Budget::sizes`]).
    pub bytes: u64,
}

impl Discovered {
    /// Warnings for the report.
    pub fn warnings(&self) -> Vec<String> {
        let mut w = Vec::new();
        if self.bvr > 0 {
            w.push(format!(
                "{} Blue Iris .bvr clip(s) skipped: .bvr is Blue Iris's own format and cannot be \
                 read; export the clips to MP4 in Blue Iris (select the clips, right-click, Export, \
                 format MP4) and import the exported files",
                self.bvr
            ));
        }
        match self.stopped {
            Some(Stop::Files) => w.push(format!(
                "only the first {MAX_FILES} videos and images are listed; import sub-folders one \
                 at a time"
            )),
            Some(Stop::Folders | Stop::Time) => w.push(format!(
                "a large folder: the preview counted the first {} folders only; an import lists \
                 up to {MAX_FILES} videos and images",
                self.dirs
            )),
            Some(Stop::Cancelled) | None => {}
        }
        w
    }
}

/// The videos and images at `path` (a file, or a folder walked [`MAX_DEPTH`] levels deep; hidden
/// entries and symlinked folders skipped), sorted by path. The walk stops as soon as
/// [`MAX_FILES`] videos and images are listed.
pub fn discover(path: &Path) -> Result<Discovered> {
    discover_with(path, &Budget::default())
}

/// [`discover`] within `budget`: the walk stops (`truncated`, [`Discovered::stopped`]) at the
/// first limit reached and never reads another folder after it. A cancelled walk answers what
/// it found (maybe nothing) without an error; a walk stopped by the budget before finding
/// anything is an error that says so.
pub fn discover_with(path: &Path, budget: &Budget<'_>) -> Result<Discovered> {
    let meta = std::fs::metadata(path)
        .map_err(|e| anyhow::anyhow!("cannot read {}: {e}", path.display()))?;
    let mut d = Discovered::default();
    if meta.is_file() {
        classify(path, &mut d);
        if budget.sizes && (!d.videos.is_empty() || !d.images.is_empty()) {
            d.bytes = meta.len();
        }
        if d.videos.is_empty() && d.images.is_empty() {
            if d.bvr > 0 {
                bail!("{}", d.warnings().join("; "));
            }
            bail!(
                "{} is not a video ({}) or image ({}) file",
                path.display(),
                VIDEO_EXTS.join(", "),
                IMAGE_EXTS.join(", ")
            );
        }
        return Ok(d);
    }
    d.stopped = walk(path, budget, &mut d);
    d.truncated = d.stopped.is_some();
    d.videos.sort();
    d.images.sort();
    let empty = d.videos.is_empty() && d.images.is_empty();
    if d.stopped == Some(Stop::Cancelled) {
        return Ok(d);
    }
    if empty && matches!(d.stopped, Some(Stop::Folders | Stop::Time)) {
        bail!(
            "{} is a large folder: no video ({}) or image ({}) files in the first {} folders the \
             preview reads; choose the sub-folder that holds the clips",
            path.display(),
            VIDEO_EXTS.join(", "),
            IMAGE_EXTS.join(", "),
            d.dirs
        );
    }
    if empty {
        let mut why = format!(
            "{} has no video ({}) or image ({}) files",
            path.display(),
            VIDEO_EXTS.join(", "),
            IMAGE_EXTS.join(", ")
        );
        for w in d.warnings() {
            why.push_str("; ");
            why.push_str(&w);
        }
        bail!("{why}");
    }
    Ok(d)
}

/// The folder walk of [`discover_with`]: why it stopped early, None when it listed everything.
fn walk(path: &Path, budget: &Budget<'_>, d: &mut Discovered) -> Option<Stop> {
    let mut stack = vec![(path.to_path_buf(), 0usize)];
    let mut seen = 0usize;
    let mut tick = |budget: &Budget<'_>| -> Option<Stop> {
        seen += 1;
        if seen.is_multiple_of(CHECK_EVERY) {
            budget.interrupted()
        } else {
            None
        }
    };
    while let Some((dir, depth)) = stack.pop() {
        if let Some(stop) = budget.interrupted() {
            return Some(stop);
        }
        if budget.max_dirs.is_some_and(|m| d.dirs >= m) {
            return Some(Stop::Folders);
        }
        d.dirs += 1;
        let Ok(rd) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries = Vec::new();
        for e in rd.flatten() {
            entries.push(e);
            if let Some(stop) = tick(budget) {
                return Some(stop);
            }
        }
        entries.sort_by_key(std::fs::DirEntry::file_name);
        let mut rest = entries.into_iter().peekable();
        while let Some(e) = rest.next() {
            if let Some(stop) = tick(budget) {
                return Some(stop);
            }
            if e.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                if depth < MAX_DEPTH {
                    stack.push((e.path(), depth + 1));
                }
            } else if ft.is_file() {
                let p = e.path();
                let media = is_video(&p) || is_image(&p);
                classify(&p, d);
                if media && budget.sizes {
                    d.bytes += e.metadata().map_or(0, |m| m.len());
                }
                if media && d.videos.len() + d.images.len() >= budget.max_files.unwrap_or(MAX_FILES)
                {
                    // Full: stop here; "more" when anything is left to look at.
                    let more = rest.peek().is_some() || !stack.is_empty();
                    return more.then_some(Stop::Files);
                }
            }
        }
    }
    None
}

fn classify(p: &Path, d: &mut Discovered) {
    if is_video(p) {
        d.videos.push(p.to_path_buf());
    } else if is_image(p) {
        d.images.push(p.to_path_buf());
    } else if ext_of(p) == "bvr" {
        d.bvr += 1;
    } else {
        d.other += 1;
    }
}

/// The authority of a lowercase http(s) URL: what lies between `//` and the path.
fn authority_of(url: &str) -> Option<&str> {
    let rest = url
        .strip_prefix("https://")
        .or_else(|| url.strip_prefix("http://"))?;
    rest.split(['/', '?', '#']).next()
}

/// The host of an http(s) URL, lowercase, without credentials, port or a trailing dot.
fn host_of(url: &str) -> Option<String> {
    let host_port = authority_of(url)?.rsplit('@').next()?;
    let host = if let Some(v6) = host_port.strip_prefix('[') {
        v6.split(']').next()?.to_string()
    } else {
        host_port.split(':').next()?.to_string()
    };
    let h = host.trim_end_matches('.').to_ascii_lowercase();
    (!h.is_empty()).then_some(h)
}

/// Sites whose page URL names the video in its query: the host (and its subdomains) and the
/// parameter with the ID.
const SITE_ID_PARAMS: [(&str, &str); 4] = [
    ("youtube.com", "v"),
    ("youtube-nocookie.com", "v"),
    ("facebook.com", "v"),
    ("dailymotion.com", "video"),
];

/// `url` as titles, logs and records show it: without a user name, query and fragment, where
/// passwords, signatures and tokens are. The video ID of a site in [`SITE_ID_PARAMS`] stays, or
/// the text would not say which video it is.
pub fn redact_url(url: &str) -> String {
    let no_fragment = url.split('#').next().unwrap_or_default();
    let (page, query) = no_fragment.split_once('?').unwrap_or((no_fragment, ""));
    let mut out = match page.split_once("://") {
        Some((scheme, rest)) => {
            let (authority, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            let host = authority.rsplit('@').next().unwrap_or_default();
            format!("{scheme}://{host}{path}")
        }
        None => page.to_string(),
    };
    let host = host_of(&url.to_ascii_lowercase()).unwrap_or_default();
    let param = SITE_ID_PARAMS
        .iter()
        .find(|(site, _)| host == *site || host.ends_with(&format!(".{site}")))
        .map(|(_, p)| *p);
    let id = param.and_then(|p| {
        query
            .split('&')
            .filter_map(|kv| kv.split_once('='))
            .find(|(k, _)| *k == p)
    });
    if let Some((k, v)) = id
        && (1..=64).contains(&v.len())
        && v.chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
    {
        out.push_str(&format!("?{k}={v}"));
    }
    out
}

/// The site a URL import names its camera after when none is given: the URL's host without
/// credentials, port, brackets or a leading `www.` ([`host_of`]; QA-107: never the user name of
/// `https://user:pw@host/`), else `web`.
pub(super) fn site_of(url: &str) -> String {
    host_of(&url.trim().to_ascii_lowercase())
        .map(|h| h.trim_start_matches("www.").to_string())
        .filter(|h| !h.is_empty())
        .unwrap_or_else(|| "web".into())
}

/// Name endings that only ever mean this machine or the local network, whatever a resolver
/// answers.
const INTERNAL_SUFFIXES: [&str; 3] = [".localhost", ".local", ".internal"];

/// The next action in every "this host is internal" refusal.
const INTERNAL_HINT: &str = "a URL import only fetches public sites, because the job runs with \
                             the service's network access. For a video on your own network, \
                             copy it to this machine and import the file";

/// One part of a number-form IPv4 address: decimal, octal after a `0`, hex after `0x`. Lowercase
/// input (see [`host_of`]).
fn ipv4_part(part: &str) -> Option<u64> {
    let (digits, radix) = match (part.strip_prefix("0x"), part.strip_prefix('0')) {
        (Some(hex), _) => (hex, 16),
        (None, Some(oct)) if !oct.is_empty() => (oct, 8),
        _ => (part, 10),
    };
    if digits.is_empty() {
        // `0x` alone: 0 for URL parsers, so it must not pass as a name.
        return (radix == 16).then_some(0);
    }
    // `from_str_radix` also takes a sign, which no address form has.
    if !digits.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    u64::from_str_radix(digits, radix).ok()
}

/// `host` read the way `inet_aton` reads it, as `getaddrinfo`, curl and browsers do: one to four
/// parts, each decimal, octal or hex, the last filling every byte left (`127.1`, `2130706433`,
/// `0x7f.0.0.1`, `0177.0.0.1`). `None` when it is not one.
fn parse_ipv4(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    let (last, head) = parts.split_last()?;
    let largest_last: u32 = match head.len() {
        0 => u32::MAX,
        1 => 0x00ff_ffff,
        2 => 0xffff,
        3 => 0xff,
        _ => return None,
    };
    let mut bytes = [0u8; 4];
    for (slot, part) in bytes.iter_mut().zip(head) {
        *slot = u8::try_from(ipv4_part(part)?).ok()?;
    }
    let last = u32::try_from(ipv4_part(last)?).ok()?;
    if last > largest_last {
        return None;
    }
    let value = u32::from_be_bytes(bytes) | last;
    Some(Ipv4Addr::from(value))
}

/// The last label of `host` is a number, so resolvers and URL parsers read the whole host as an
/// address, never as a name: no top-level domain is numeric.
fn ends_in_number(host: &str) -> bool {
    let last = host.rsplit('.').next().unwrap_or(host);
    match last.strip_prefix("0x") {
        Some(hex) => hex.chars().all(|c| c.is_ascii_hexdigit()),
        None => !last.is_empty() && last.chars().all(|c| c.is_ascii_digit()),
    }
}

/// An IPv4 address that is not on the public internet: loopback, private, link-local, CGNAT,
/// "this network" (0.0.0.0/8), multicast, reserved or broadcast.
fn is_internal_v4(ip: Ipv4Addr) -> bool {
    let [a, b, ..] = ip.octets();
    ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || a == 0
        || (a == 100 && (64..128).contains(&b))
        || ip.is_multicast()
        || a >= 240
}

/// The IPv4 address that traffic for `ip` ends up at, for the forms that carry one: IPv4-mapped
/// and IPv4-translated (`::ffff:0:0/96` around them), IPv4-compatible, NAT64 (`64:ff9b::/96`)
/// and 6to4 (`2002::/16`).
fn embedded_v4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    let [.., o12, o13, o14, o15] = ip.octets();
    let [_, _, o2, o3, o4, o5, ..] = ip.octets();
    match ip.segments() {
        [0, 0, 0, 0, 0, 0xffff, ..]
        | [0, 0, 0, 0, 0xffff, 0, ..]
        | [0, 0, 0, 0, 0, 0, ..]
        | [0x64, 0xff9b, 0, 0, 0, 0, ..] => Some(Ipv4Addr::new(o12, o13, o14, o15)),
        [0x2002, ..] => Some(Ipv4Addr::new(o2, o3, o4, o5)),
        _ => None,
    }
}

/// An IPv6 address that is not on the public internet: unspecified, loopback, link-local,
/// site-local, unique-local, multicast, or a form around an internal IPv4 address.
fn is_internal_v6(ip: Ipv6Addr) -> bool {
    let [first, ..] = ip.segments();
    ip.is_unspecified()
        || ip.is_loopback()
        || (first & 0xffc0) == 0xfe80
        || (first & 0xffc0) == 0xfec0
        || (first & 0xfe00) == 0xfc00
        || ip.is_multicast()
        || embedded_v4(ip).is_some_and(is_internal_v4)
}

/// `ip` is not on the public internet. Its twin in `scripts/import_footage.py` checks each
/// connection of the download (a parity test keeps them equal).
fn is_internal_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_internal_v4(v4),
        IpAddr::V6(v6) => is_internal_v6(v6),
    }
}

/// `host` (from [`host_of`]) as an address literal in any form it can be spelled.
fn literal_ip(host: &str) -> Option<IpAddr> {
    host.parse::<Ipv6Addr>()
        .ok()
        .map(IpAddr::V6)
        .or_else(|| parse_ipv4(host).map(IpAddr::V4))
}

/// Refuse a URL whose host is internal, as far as the text tells: an address in any spelling, or
/// a local name. Anything a URL parser might read differently from [`host_of`] is refused too,
/// since the host checked here has to be the host yt-dlp connects to.
fn check_host(url: &str, host: &str) -> Result<()> {
    let authority = authority_of(url).unwrap_or_default();
    // A backslash ends the authority for urllib3 but not for `urlsplit`, and yt-dlp holds both.
    if authority.contains('\\') {
        bail!("the URL is not valid: its host has a backslash; write it with forward slashes");
    }
    if authority
        .rsplit('@')
        .next()
        .is_some_and(|h| h.starts_with('['))
    {
        return match host.parse::<Ipv6Addr>() {
            Ok(ip) if is_internal_v6(ip) => {
                bail!("{host} is a private or local address: {INTERNAL_HINT}")
            }
            Ok(_) => Ok(()),
            Err(_) => bail!("the URL is not valid: {host} is not an IPv6 address"),
        };
    }
    // Only plain ASCII names. A resolver folds Unicode (ideographic dots, full-width digits,
    // circled letters) to ASCII and `%` escapes are decoded by some parsers, so either could
    // spell `127.0.0.1` past the checks below. An international name has an `xn--` form.
    if !host
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '.' | '_'))
    {
        bail!(
            "the URL is not valid: its host {host:?} has characters a host name cannot hold; \
             write an international name in its xn-- form"
        );
    }
    if ends_in_number(host) {
        let Some(ip) = parse_ipv4(host) else {
            bail!(
                "the URL is not valid: {host} is no IP address, and a host name cannot end in a \
                 number"
            );
        };
        if is_internal_v4(ip) {
            bail!("{host} is a private or local address ({ip}): {INTERNAL_HINT}");
        }
        return Ok(());
    }
    if host == "localhost" || INTERNAL_SUFFIXES.iter().any(|s| host.ends_with(s)) {
        bail!("{host} is a private or local name: {INTERNAL_HINT}");
    }
    Ok(())
}

/// Check a video URL: http(s) only, a host, not on the [`DENYLIST`] of unsecured-camera
/// aggregators (the host or any parent domain), not an internal host (see [`check_host`]), and no
/// user name or password, which would end up in the dataset's records. Returns the URL trimmed. No
/// error repeats more of the URL than its host or scheme. Pure: no network, so it also runs when a
/// queued job starts.
///
/// This stops a URL from pointing at the service's own network; [`check_resolved`] does the same
/// for a name that resolves there. Both answer before anything is queued; what decides is
/// `ConnectGuard` in `scripts/import_footage.py`, which applies [`is_internal_ip`]'s rules to
/// every connection of the download: redirects, playlist segments, a DNS answer that changed.
pub fn check_url(url: &str) -> Result<String> {
    let u = url.trim();
    if u.is_empty() {
        bail!("no URL given");
    }
    if u.chars().any(char::is_control) || u.len() > 2048 {
        bail!("the URL is not valid");
    }
    let lower = u.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://")) {
        // Only a scheme is repeated: the text before a colon can also be a user name.
        let got = u.split_once("://").map_or("no scheme", |(s, _)| s);
        let got = if got.chars().all(|c| c.is_ascii_alphanumeric() || c == ' ') {
            got
        } else {
            "something else"
        };
        bail!(
            "only http:// and https:// video URLs can be imported (got {got}); for a camera \
             stream, record a clip and import the file"
        );
    }
    let Some(host) = host_of(&lower) else {
        bail!("the URL has no host");
    };
    if let Some(bad) = DENYLIST
        .iter()
        .find(|d| host == **d || host.ends_with(&format!(".{d}")))
    {
        bail!(
            "{host} is refused: {bad} lists unsecured or private cameras whose owners did not \
             agree to be watched; footage from such sites is never imported. Use your own \
             cameras' clips or footage published under a licence that allows it"
        );
    }
    check_host(&lower, &host)?;
    if authority_of(&lower).is_some_and(|a| a.contains('@')) {
        bail!(
            "the URL has a user name or password (before the @), which the import would have to \
             keep in its records; give the URL without it, or download the video yourself and \
             import the file"
        );
    }
    Ok(u.to_string())
}

/// Addresses of `host` from the system resolver.
pub fn system_resolve(host: &str) -> std::io::Result<Vec<IpAddr>> {
    Ok((host, 0u16).to_socket_addrs()?.map(|a| a.ip()).collect())
}

/// The second half of [`check_url`], at plan time: resolve the URL's host once through `resolve`
/// and refuse it when any answer is internal. A resolver failure carries on: yt-dlp reports a
/// name that does not resolve in its own words, and an offline planner must not guess. An
/// address literal needs no lookup. See [`check_url`] for what this does not cover.
pub fn check_resolved(
    url: &str,
    resolve: &dyn Fn(&str) -> std::io::Result<Vec<IpAddr>>,
) -> Result<()> {
    let Some(host) = host_of(url.to_ascii_lowercase().as_str()) else {
        return Ok(());
    };
    if literal_ip(&host).is_some() {
        return Ok(());
    }
    let answers = match resolve(&host) {
        Ok(a) => a,
        Err(e) => {
            debug!("resolving {host} for the import failed, yt-dlp will report it: {e}");
            return Ok(());
        }
    };
    if let Some(ip) = answers.into_iter().find(|ip| is_internal_ip(*ip)) {
        bail!("{host} resolves to a private or local address ({ip}): {INTERNAL_HINT}");
    }
    Ok(())
}

/// The licence of an import: the stated one (or `default` when allowed) and the confirmation,
/// which a file or URL import must carry. Errors say what to pass.
pub fn check_license(
    source: &ImportSource,
    license: Option<&str>,
    confirmed: bool,
) -> Result<String> {
    let stated = license.map(str::trim).filter(|l| !l.is_empty());
    match source {
        ImportSource::Dataset(_) => Ok(stated.unwrap_or_default().to_string()),
        ImportSource::Url(_) => {
            let Some(l) = stated else {
                bail!(
                    "state the video's licence (--license, e.g. \"CC BY 4.0\" or \"own footage\") \
                     and confirm you may use it for training (--confirm-license)"
                );
            };
            if !confirmed {
                bail!(
                    "confirm that the licence \"{l}\" allows you to use this video for training \
                     (--confirm-license, or tick the box on the Import tab)"
                );
            }
            if l.chars().count() > 200 || l.chars().any(char::is_control) {
                bail!("the licence text must be one line of at most 200 characters");
            }
            Ok(l.to_string())
        }
        ImportSource::Path(_) => {
            let l = stated.unwrap_or("own footage");
            if !confirmed {
                bail!(
                    "confirm that you may use this footage for training (licence \"{l}\"; \
                     --confirm-license, or tick the box on the Import tab)"
                );
            }
            if l.chars().count() > 200 || l.chars().any(char::is_control) {
                bail!("the licence text must be one line of at most 200 characters");
            }
            Ok(l.to_string())
        }
    }
}

/// The recording time of a Blue Iris file name (`Driveway.20240315_083012.mp4`,
/// `Cam1.20240315_083012.123456.3-1.jpg`): the first `.YYYYMMDD_HHMMSS` part. Blue Iris names
/// files by the wall clock of its computer, so the time is read in `zone` (the configured
/// `timezone`, [`crate::clock::Zone::parse_wall`]: the earlier hour at a DST fold).
pub fn blue_iris_time(
    name: &str,
    zone: crate::clock::Zone,
) -> Option<chrono::DateTime<chrono::Utc>> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    for part in file.split('.').skip(1) {
        let b = part.as_bytes();
        if b.len() >= 15
            && b.get(8) == Some(&b'_')
            && b.get(..8).is_some_and(|d| d.iter().all(u8::is_ascii_digit))
            && b.get(9..15)
                .is_some_and(|d| d.iter().all(u8::is_ascii_digit))
        {
            let s = part.get(..15)?;
            if let Ok(t) = chrono::NaiveDateTime::parse_from_str(s, "%Y%m%d_%H%M%S") {
                return zone.parse_wall(t);
            }
        }
    }
    None
}

/// The part of a Blue Iris recording exported in segments (`Back.20261010_160000_3.mp4`: every
/// part carries the recording's start time, numbered `_1`, `_2`, ...): the input up to and
/// including the time (folder, camera and time: the recording's key) and the part number; `None`
/// for any other name.
pub fn blue_iris_segment(name: &str) -> Option<(&str, u32)> {
    let start = name.rfind(['/', '\\']).map_or(0, |i| i + 1);
    let file = name.get(start..)?;
    let mut at = file.find('.')? + 1;
    for part in file.split('.').skip(1) {
        let b = part.as_bytes();
        let digits = |r: std::ops::Range<usize>| {
            b.get(r)
                .is_some_and(|d| !d.is_empty() && d.iter().all(u8::is_ascii_digit))
        };
        if b.len() > 16
            && b.len() <= 21
            && digits(0..8)
            && b.get(8) == Some(&b'_')
            && digits(9..15)
            && b.get(15) == Some(&b'_')
            && digits(16..b.len())
        {
            let n = part.get(16..)?.parse().ok()?;
            return Some((name.get(..start + at + 15)?, n));
        }
        at += part.len() + 1;
    }
    None
}

/// Start offsets (seconds after the time in the name) of `videos` (path, length in seconds): the
/// parts of one segmented Blue Iris recording ([`blue_iris_segment`], same folder, camera and
/// time) follow each other in part order, each after the lengths of the lower parts in the list
/// (a part of unknown length counts as 0); every other video starts at 0. Without this, all the
/// parts of a recording claim the same minute and the dedup drops them as near duplicates.
pub fn segment_offsets(videos: &[(&str, Option<f64>)]) -> Vec<f64> {
    let mut by_rec: std::collections::BTreeMap<&str, Vec<(u32, usize)>> =
        std::collections::BTreeMap::new();
    for (i, (name, _)) in videos.iter().enumerate() {
        if let Some((key, n)) = blue_iris_segment(name) {
            by_rec.entry(key).or_default().push((n, i));
        }
    }
    let mut out = vec![0.0; videos.len()];
    for parts in by_rec.values_mut() {
        parts.sort_unstable();
        let mut at = 0.0;
        for (_, i) in parts.iter() {
            if let Some(o) = out.get_mut(*i) {
                *o = at;
            }
            let len = videos.get(*i).and_then(|v| v.1);
            at += len.filter(|d| d.is_finite() && *d > 0.0).unwrap_or(0.0);
        }
    }
    out
}

/// The recording time of a MEVA clip name (`2018-03-11.23-55-00.00-00-00.school.G639.r13.avi`),
/// UTC: a public dataset's times, not the user's cameras.
pub fn meva_time(name: &str) -> Option<chrono::DateTime<chrono::Utc>> {
    let file = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let mut parts = file.split('.');
    let (d, t) = (parts.next()?, parts.next()?);
    chrono::NaiveDateTime::parse_from_str(&format!("{d} {t}"), "%Y-%m-%d %H-%M-%S")
        .ok()
        .map(|x| x.and_utc())
}

/// The camera folder of a file: `camera` when given, else the file name's camera part the way
/// the collector names Blue Iris uploads (`Driveway.20240315_083012.mp4` -> `driveway`; a MEVA
/// clip -> `<site>-<camera>`), else `import`.
pub fn camera_of(file: &Path, camera: Option<&str>) -> String {
    let fallback = |s: &str| crate::collect::layout::camera_dir(&format!("import|cam:{s}"), 0, 0);
    if let Some(c) = camera.map(str::trim).filter(|c| !c.is_empty()) {
        return fallback(c);
    }
    let name = file
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if meva_time(&name).is_some() {
        let parts: Vec<&str> = name.split('.').collect();
        if let (Some(site), Some(cam)) = (parts.get(3), parts.get(4)) {
            return fallback(&format!("meva-{site}-{cam}"));
        }
    }
    let key = crate::static_memory::camera_key("import", &name, 0, 0);
    if key.contains("|cam:") {
        crate::collect::layout::camera_dir(&key, 0, 0)
    } else {
        "import".into()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
