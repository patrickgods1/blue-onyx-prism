//! The download of a video URL (`import_footage.py fetch-url`, yt-dlp; `ImportJob::fetch_url`): the
//! private file that hands the script the URL ([`UrlFile`]), the video in the work folder and the
//! site's metadata for the provenance ([`site_info`]).

use super::super::disk::Guard;
use super::super::{MAX_URL_BYTES, repeats, source};
use super::{ImportJob, STAGES, Video};
use crate::resources::export::CommandRunner;
use crate::training::pyenv::{self, stage};
use crate::training::task::TaskReport;
use anyhow::{Context, Result, anyhow, bail};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// What [`ImportJob::fetch_url`] downloaded.
pub(super) struct FetchedUrl {
    pub(super) video: Video,
    /// The site's metadata, for the provenance ([`site_info`]).
    pub(super) site: serde_json::Value,
    /// The site reports another licence than the confirmed one.
    pub(super) warning: Option<String>,
}

/// The file with the URL for `import_footage.py fetch-url` (`{"url", "shown"}`), readable by this
/// account only and removed when dropped: an argument would show a signed URL to every account of
/// the machine, and a kept work folder must not hold it.
struct UrlFile(PathBuf);

impl UrlFile {
    fn write(dir: &Path, url: &str) -> Result<Self> {
        let path = dir.join("url.json");
        let text = serde_json::json!({"url": url, "shown": source::redact_url(url)}).to_string();
        let options = crate::fsx::Options {
            create_parent: true,
            private: true,
            ..Default::default()
        };
        crate::fsx::write_atomic_with(&path, text.as_bytes(), &options)
            .with_context(|| format!("writing {}", path.display()))?;
        Ok(Self(path))
    }
}

impl Drop for UrlFile {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_file(&self.0) {
            tracing::warn!("could not remove {}: {e}", self.0.display());
        }
    }
}

/// The provenance's site metadata of yt-dlp's `fetched` event `ev` (the event without its
/// `event` and `file`; the page URL and ID without the query unless yt-dlp knows the site
/// ([`repeats::is_site`]), whose
/// page and ID say what the licence belongs to; a page that is the URL `asked` for loses it
/// always, as `import_footage.py` has done already), and a warning when the licence it reports is neither the confirmed
/// `license` nor contains it (or is contained in it), case aside.
fn site_info(
    ev: &serde_json::Value,
    asked: &str,
    license: &str,
) -> (serde_json::Value, Option<String>) {
    let bare = |u: &str| u.split('#').next().unwrap_or_default().to_string();
    let mut site = ev.clone();
    if let Some(o) = site.as_object_mut() {
        o.remove("event");
        o.remove("file");
        let known = o
            .get("extractor")
            .and_then(serde_json::Value::as_str)
            .is_some_and(repeats::is_site);
        if let Some(serde_json::Value::String(u)) = o.get_mut("webpage_url") {
            *u = if !known || bare(u) == bare(asked) {
                source::redact_url(u)
            } else {
                bare(u)
            };
        }
        // Made from the URL: kept only when the page without its query shows it too.
        if !known && let Some(serde_json::Value::String(mut id)) = o.remove("id") {
            id.truncate(id.find(['?', '#']).unwrap_or(id.len()));
            let page = o.get("webpage_url").and_then(serde_json::Value::as_str);
            if !id.is_empty()
                && (source::redact_url(asked).contains(&id)
                    || page.is_some_and(|p| p.contains(&id)))
            {
                o.insert("id".into(), id.into());
            }
        }
    }
    let warning = site
        .get("license")
        .and_then(serde_json::Value::as_str)
        .filter(|l| {
            let (a, b) = (l.to_ascii_lowercase(), license.to_ascii_lowercase());
            !l.is_empty() && !a.contains(&b) && !b.contains(&a)
        })
        .map(|l| {
            format!(
                "the site reports the licence \"{l}\"; you confirmed \"{license}\" (both are in \
                 the provenance)"
            )
        });
    (site, warning)
}

impl ImportJob {
    /// Download the video at `u` with yt-dlp (`import_footage.py fetch-url`, the second half of
    /// step 3) into the work folder's `download`: the video (its camera the site's name unless the
    /// request names one), the site's metadata for the provenance and a warning when the site's
    /// licence differs from the confirmed `license` ([`site_info`]).
    pub(super) fn fetch_url(
        &self,
        u: &str,
        script: &dyn Fn() -> Result<OsString>,
        license: &str,
        runner: &dyn CommandRunner,
        report: &mut dyn FnMut(TaskReport<'_>),
        guard: &Guard,
    ) -> Result<FetchedUrl> {
        self.step(report, 3, 50, "downloading the video with yt-dlp");
        let dl = self.work.join("download");
        let mut fetched: Option<serde_json::Value> = None;
        let url_file = UrlFile::write(&self.work, u)?;
        pyenv::run_script(
            runner,
            &self.paths,
            self.platform,
            &self.work,
            self.timeout,
            vec![
                script()?,
                "fetch-url".into(),
                "--url-file".into(),
                url_file.0.clone().into_os_string(),
                "--out".into(),
                dl.clone().into_os_string(),
                "--max-bytes".into(),
                MAX_URL_BYTES.to_string().into(),
                "--max-height".into(),
                "1080".into(),
            ],
            "import",
            &mut |ev, report| match ev.get("event").and_then(serde_json::Value::as_str) {
                Some("fetched") => fetched = Some(ev.clone()),
                Some("progress") => {
                    let n = |k: &str| ev.get(k).and_then(serde_json::Value::as_u64);
                    let (bytes, total) = (n("bytes").unwrap_or(0), n("total").unwrap_or(0));
                    guard.check_work_for(total.saturating_sub(bytes));
                    // The second half of the step (the first is the pinned downloads).
                    if let Some(share) = (49 * bytes.min(total)).checked_div(total) {
                        let pct = 50 + share;
                        stage(
                            report,
                            STAGES[2],
                            3,
                            STAGES.len(),
                            u8::try_from(pct).unwrap_or(99),
                            &format!(
                                "downloading the video with yt-dlp: {} of {} MB",
                                bytes / 1_000_000,
                                total / 1_000_000
                            ),
                        );
                    }
                }
                _ => {}
            },
            report,
            &guard.stop,
        )
        .context("downloading the video")?;
        drop(url_file);
        let ev = fetched.ok_or_else(|| anyhow!("yt-dlp reported no downloaded file"))?;
        let file = PathBuf::from(
            ev.get("file")
                .and_then(serde_json::Value::as_str)
                .unwrap_or_default(),
        );
        if !file.starts_with(&dl) || !file.is_file() {
            bail!("yt-dlp wrote no video into {}", dl.display());
        }
        let host = source::site_of(u);
        let camera = source::camera_of(&file, self.request.camera.as_deref().or(Some(&host)));
        let (site, warning) = site_info(&ev, u, license);
        Ok(FetchedUrl {
            video: Video {
                path: file,
                name: source::redact_url(u),
                camera,
                base: SystemTime::now(),
                kind: "video",
                print: None,
                site: repeats::site_key(&site),
            },
            site,
            warning,
        })
    }
}

#[cfg(test)]
mod tests;
