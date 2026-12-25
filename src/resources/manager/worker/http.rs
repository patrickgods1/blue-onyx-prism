//! The network side of a download: the HTTPS-only client and its redirect rule, the token of a gated
//! resource, [`download_part`] (one part streamed to its `.partial`, resumed, checked against the
//! pinned size), and the errors of a download with the rule which of them are retried
//! ([`retryable`]).

use super::*;

/// `http://` to the loopback address is accepted only in the crate's own test build (the
/// fixture server of the unit tests) or after [`allow_loopback_http_for_tests`]; otherwise the
/// client is HTTPS-only.
static LOOPBACK_HTTP_ALLOWED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(cfg!(test));

fn loopback_http_allowed() -> bool {
    LOOPBACK_HTTP_ALLOWED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Accept plain `http://127.0.0.1:*` / `http://localhost:*` download URLs for the rest of the
/// process. Only for integration tests with a loopback fixture server; no config or CLI path
/// reaches it. Must be called before the first download.
pub fn allow_loopback_http_for_tests() {
    LOOPBACK_HTTP_ALLOWED.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// The download client: HTTPS only (plus loopback `http://` under `cfg(test)`), the same
/// rule applied to every redirect target, at most [`MAX_REDIRECTS`] hops.
pub(crate) fn http_client() -> Result<reqwest::Client> {
    let policy = reqwest::redirect::Policy::custom(|attempt| {
        // `previous` holds the initial URL and every hop so far.
        if attempt.previous().len() > MAX_REDIRECTS {
            return attempt.error(RedirectRefused::TooMany);
        }
        let next = attempt.url().to_string();
        if url_allowed(&next) {
            attempt.follow()
        } else {
            attempt.error(RedirectRefused::Scheme(without_query(&next).to_string()))
        }
    });
    reqwest::Client::builder()
        .user_agent(concat!("blue-onyx-prism/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(30))
        .read_timeout(Duration::from_secs(60))
        .https_only(!loopback_http_allowed())
        .redirect(policy)
        .build()
        .context("creating HTTP client")
}

/// Why a redirect was not followed (wrapped in a `reqwest::Error` that `is_redirect()`).
#[derive(Debug, thiserror::Error)]
enum RedirectRefused {
    #[error(
        "redirect to {0} refused: only https URLs are allowed (a changed server or an \
         intercepting proxy); update Blue Onyx Prism or report it"
    )]
    Scheme(String),
    #[error("too many redirects (more than {MAX_REDIRECTS})")]
    TooMany,
}

/// `url` for an error message: a signed URL's query is a credential.
fn without_query(url: &str) -> &str {
    url.split(['?', '#']).next().unwrap_or(url)
}

/// `https://`, or `http://` to the loopback address when [`loopback_http_allowed`].
pub(super) fn url_allowed(url: &str) -> bool {
    url.starts_with("https://")
        || (loopback_http_allowed()
            && (url.starts_with("http://127.0.0.1:") || url.starts_with("http://localhost:")))
}

fn check_url(url: &str) -> Result<()> {
    if url_allowed(url) {
        Ok(())
    } else {
        Err(anyhow!(UrlRefused(url.to_string())))
    }
}

/// What a gated resource adds to a download: its entry and the token of this attempt.
pub(super) struct Gate<'a> {
    gated: &'static Gated,
    host: &'a str,
    token: Option<HfToken>,
}

/// The [`Gate`] of `res`; None for an ordinary resource, which never sees a token.
pub(super) fn gate_of<'a>(shared: &'a Shared, res: &Resource) -> Option<Gate<'a>> {
    crate::resources::catalog::gated(res.id).map(|gated| Gate {
        gated,
        host: &shared.opts.hf.host,
        token: (shared.opts.hf.token)(),
    })
}

/// A downloaded file does not match its pinned hash (not retried automatically).
#[derive(Debug, thiserror::Error)]
#[error(
    "hash mismatch for {file}: expected sha256 {expected}, got {actual}; the file was deleted. \
     The server sent other bytes than the pinned release (a re-uploaded file, a proxy or \
     antivirus rewriting downloads, or tampering); try again later, and report it if it persists"
)]
pub(crate) struct HashMismatch {
    pub file: String,
    pub expected: String,
    pub actual: String,
}

/// The server offers a file of another size than the pinned one (not retried automatically):
/// the pin is stale or the URL was swapped; retrying would only download it again.
#[derive(Debug, thiserror::Error)]
#[error(
    "size mismatch for {file}: the server offers {offered} bytes, pinned {expected}. The release \
     file changed upstream or a proxy serves another file; try again later, and report it if it \
     persists"
)]
pub(crate) struct SizeMismatch {
    pub file: String,
    pub expected: u64,
    /// What the server offered, or `>expected` when the body simply kept coming.
    pub offered: String,
}

/// A gated repo refused the download (not retried automatically): only a login or the repo's
/// owner can change that. The text never holds the token.
#[derive(Debug, thiserror::Error)]
#[error("{file}: {}", hf_token::refusal_message(*refusal, gated, *token))]
pub(crate) struct GatedRefused {
    pub file: String,
    pub refusal: Refusal,
    pub gated: &'static Gated,
    /// Where the token that was sent came from.
    pub token: Option<TokenSource>,
}

/// Retry this error later? Hash and size mismatches, refused URLs, a gated repo's refusal, a file
/// in the way ([`NotOurs`]) and too little disk space ([`NoSpace`]) are permanent.
pub(super) fn retryable(e: &anyhow::Error) -> bool {
    !(e.downcast_ref::<HashMismatch>().is_some()
        || e.downcast_ref::<SizeMismatch>().is_some()
        || e.downcast_ref::<UrlRefused>().is_some()
        || e.downcast_ref::<GatedRefused>().is_some()
        || e.downcast_ref::<NotOurs>().is_some()
        || e.downcast_ref::<NoSpace>().is_some()
        || e.chain().any(|c| {
            c.downcast_ref::<reqwest::Error>()
                .is_some_and(|r| r.is_redirect())
        }))
}

#[derive(Debug, thiserror::Error)]
#[error(
    "refusing to download {0}: only https URLs are allowed; the pinned URL or a redirect left \
     https (a changed server or an intercepting proxy); update Blue Onyx Prism or report it"
)]
struct UrlRefused(String);

/// Most redirect hops followed for one download (GitHub and Hugging Face use one or two).
pub(crate) const MAX_REDIRECTS: usize = 5;

/// Total size from a `Content-Range: bytes a-b/total` header, when stated.
fn content_range(resp: &reqwest::Response) -> Option<(u64, u64)> {
    let v = resp
        .headers()
        .get(reqwest::header::CONTENT_RANGE)?
        .to_str()
        .ok()?;
    let v = v.strip_prefix("bytes ")?;
    let (range, total) = v.split_once('/')?;
    let start = range.split('-').next()?.parse::<u64>().ok()?;
    let total = total.parse::<u64>().ok()?;
    Some((start, total))
}

fn size_mismatch(
    part: &crate::resources::catalog::Part,
    offered: impl std::fmt::Display,
) -> anyhow::Error {
    anyhow!(SizeMismatch {
        file: part.file_name.to_string(),
        expected: part.size,
        offered: offered.to_string(),
    })
}

/// Open `partial` to write to, and the bytes it holds: at its end with `append`, else a new file
/// in its place. Never through a link ([`crate::private_dir::nofollow`]).
pub(super) fn open_partial(partial: &Path, append: bool) -> std::io::Result<(std::fs::File, u64)> {
    use crate::private_dir::nofollow;
    use std::io::{Seek, SeekFrom};
    if !append {
        return nofollow::create_new(partial).map(|f| (f, 0));
    }
    let mut f = nofollow::open_or_create(partial)?;
    let have = f.seek(SeekFrom::End(0))?;
    Ok((f, have))
}

/// The bytes of an unfinished download at `partial` to go on from. One that cannot be gone on with
/// (a link, a file with a second name seen by root) counts as none: it is replaced.
pub(super) fn resumable(partial: &Path) -> u64 {
    match crate::private_dir::nofollow::open_read(partial).and_then(|f| f.metadata()) {
        Ok(m) => m.len(),
        Err(_) => 0,
    }
}

/// Stream `part` into `partial`, resuming from its current length with a `Range` request.
/// `progress` gets the bytes of this part on disk.
///
/// The response is checked against the pinned size before and while streaming: a
/// `Content-Length` (or `Content-Range` total) that disagrees with it, or a body that keeps
/// coming past it, is a permanent [`SizeMismatch`] (the `.partial` is deleted). A body that
/// stops short is an interrupted transfer, resumed on the next attempt; the whole file is
/// hashed by [`verify`] afterwards, resumed or not.
///
/// With a `gate` the first request carries the token (when it goes to the gate's host), and a
/// refusal is a permanent [`GatedRefused`]. reqwest's errors name the URL they failed on, here
/// possibly a signed one, so each is stripped of it and names the pinned URL.
pub(super) async fn download_part(
    client: &reqwest::Client,
    part: &crate::resources::catalog::Part,
    partial: &Path,
    stop: &AtomicBool,
    gate: Option<&Gate<'_>>,
    mut progress: impl FnMut(u64),
) -> Result<()> {
    use futures_util::StreamExt;
    check_url(part.url)?;
    let mut have = resumable(partial);
    if have > part.size {
        std::fs::remove_file(partial).ok();
        have = 0;
    }
    if have == part.size {
        return Ok(());
    }
    let mut req = client.get(part.url);
    if have > 0 {
        req = req.header(reqwest::header::RANGE, format!("bytes={have}-"));
    }
    if let Some(g) = gate {
        req = hf_token::signed(req, part.url, g.token.as_ref(), g.host);
    }
    let resp = req
        .send()
        .await
        .map_err(reqwest::Error::without_url)
        .with_context(|| format!("GET {}", part.url))?;
    if !url_allowed(resp.url().as_str()) {
        bail!(UrlRefused(without_query(resp.url().as_str()).to_string()));
    }
    let status = resp.status();
    if let Some(g) = gate
        && let Some(refusal) = hf_token::refusal(
            status.as_u16(),
            hf_token::has_gated_header(resp.headers()),
            hf_token::url_on_host(resp.url().as_str(), g.host),
        )
    {
        return Err(anyhow!(GatedRefused {
            file: part.file_name.to_string(),
            refusal,
            gated: g.gated,
            token: g.token.as_ref().map(HfToken::source),
        }));
    }
    let append = if status == reqwest::StatusCode::PARTIAL_CONTENT {
        // Only append when the server resumed exactly where we are, in a file of the
        // pinned size.
        let (start, total) = content_range(&resp)
            .with_context(|| format!("GET {}: 206 without a usable Content-Range", part.url))?;
        if total != part.size {
            std::fs::remove_file(partial).ok();
            return Err(size_mismatch(part, total));
        }
        if start != have {
            bail!(
                "GET {}: server resumed at {start}, expected {have}",
                part.url
            );
        }
        true
    } else if status == reqwest::StatusCode::RANGE_NOT_SATISFIABLE {
        std::fs::remove_file(partial).ok();
        bail!("GET {}: range not satisfiable; restarting", part.url);
    } else {
        resp.error_for_status_ref()
            .map_err(|e| e.without_url())
            .with_context(|| format!("GET {}", part.url))?;
        false
    };
    if !append {
        have = 0;
    }
    // The announced body must be exactly what is still missing (when it is announced at all:
    // chunked responses have no Content-Length and are checked by the running count).
    if let Some(len) = resp.content_length()
        && len != part.size - have
    {
        std::fs::remove_file(partial).ok();
        return Err(size_mismatch(part, have + len));
    }
    if let Some(parent) = partial.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("creating {}", parent.display()))?;
    }
    let (mut f, at) =
        open_partial(partial, append).with_context(|| format!("opening {}", partial.display()))?;
    if at != have {
        bail!(
            "{} changed while its download was starting; trying again",
            partial.display()
        );
    }
    progress(have);
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        if stop.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        let chunk = chunk
            .map_err(reqwest::Error::without_url)
            .with_context(|| format!("downloading {}", part.url))?;
        have = have.saturating_add(chunk.len() as u64);
        if have > part.size {
            drop(f);
            std::fs::remove_file(partial).ok();
            return Err(size_mismatch(part, format!(">{}", part.size)));
        }
        f.write_all(&chunk)
            .with_context(|| format!("writing {}", partial.display()))?;
        crate::metrics::DOWNLOADS
            .bytes
            .fetch_add(chunk.len() as u64, Ordering::Relaxed);
        progress(have);
    }
    f.flush()?;
    if have != part.size {
        bail!(
            "download of {} interrupted at {have} of {} bytes (will resume)",
            part.url,
            part.size
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
