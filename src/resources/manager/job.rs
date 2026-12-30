//! What a download is and where it stands: [`Job`], its [`State`] and the texts for it, the
//! [`Status`] others read and the [`Event`] it ends with.

use super::*;

/// Command that downloads `res` by hand (with `--allow-large` when it needs it).
pub fn fetch_command(res: &Resource) -> String {
    format!(
        "blue-onyx-prism fetch --resource {}{}",
        res.id,
        if res.is_large() { " --allow-large" } else { "" }
    )
}

/// One resource to install.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Job {
    pub resource: &'static Resource,
    /// Install directory (runtimes: exclusive directory; models: the models directory).
    pub target: PathBuf,
    /// After installing an ONNX Runtime flavor, make it the active one (`active.txt` in the
    /// target's parent directory).
    pub activate_ort: bool,
    /// Install from these local archives (one per part) instead of downloading; no hash check.
    pub local_archives: Option<Vec<PathBuf>>,
    /// Version recorded in `VERSION` and the manifest (default: the resource's).
    pub version: Option<String>,
    /// Keep downloaded archives in `<root>/.downloads` after installing.
    pub keep_downloads: bool,
}

impl Job {
    /// Install `resource` into `<root>/<resource.dest>`.
    pub fn new(resource: &'static Resource, root: &Path) -> Self {
        Self::into_dir(resource, root.join(resource.dest))
    }

    /// Install `resource` into `dir` (models: the directory the files go in).
    pub fn into_dir(resource: &'static Resource, dir: PathBuf) -> Self {
        Self {
            resource,
            target: dir,
            activate_ort: false,
            local_archives: None,
            version: None,
            keep_downloads: false,
        }
    }

    /// Queue key: resource id and target directory.
    pub fn key(&self) -> String {
        format!("{}@{}", self.resource.id, self.target.display())
    }

    pub(super) fn version(&self) -> &str {
        self.version.as_deref().unwrap_or(self.resource.version)
    }
}

/// Where a job is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum State {
    Queued,
    /// `bytes` of `total` (all parts) downloaded.
    Downloading {
        bytes: u64,
        total: u64,
    },
    Verifying,
    Extracting,
    Installed,
    /// `retry_at` (Unix seconds) is set when an automatic retry is scheduled.
    Failed {
        error: String,
        retry_at: Option<u64>,
        attempts: u32,
    },
}

impl State {
    /// Installed, or failed without a scheduled retry.
    pub fn is_final(&self) -> bool {
        matches!(
            self,
            State::Installed | State::Failed { retry_at: None, .. }
        )
    }

    /// "downloading 42% (35/83 MB)", "installed", ...
    pub fn describe(&self) -> String {
        match self {
            State::Queued => "queued".to_string(),
            State::Downloading { bytes, total } => {
                format!("downloading {}", downloading_text(*bytes, *total))
            }
            State::Verifying => "verifying".to_string(),
            State::Extracting => "extracting".to_string(),
            State::Installed => "installed".to_string(),
            State::Failed {
                error, retry_at, ..
            } => match retry_in(*retry_at) {
                Some(s) => format!("failed: {error} (retrying in {s} s)"),
                None => format!("failed: {error}"),
            },
        }
    }
}

/// "42% (35/83 MB)": `bytes` of `total` as [`percent`] and whole megabytes (the total rounded up).
fn downloading_text(bytes: u64, total: u64) -> String {
    format!(
        "{}% ({}/{} MB)",
        percent(bytes, total),
        bytes / 1_000_000,
        total.div_ceil(1_000_000)
    )
}

/// Seconds until the retry at `retry_at` (Unix seconds); None without one, or once it is due.
pub(crate) fn retry_in(retry_at: Option<u64>) -> Option<u64> {
    retry_in_at(retry_at, unix_now())
}

/// [`retry_in`] at `now` (Unix seconds).
fn retry_in_at(retry_at: Option<u64>, now: u64) -> Option<u64> {
    retry_at.and_then(|t| t.checked_sub(now)).filter(|s| *s > 0)
}

impl State {
    /// Model-state text naming the resource: "downloading OpenVINO runtime 42% (18/44 MB)",
    /// "download of OpenVINO runtime failed; retrying in 60 s", ... The open `/v1/status` shows
    /// it while the model waits, so a try that is repeated gives no error (the log and
    /// [`Self::describe`] do); a final failure, which open routes never show, does.
    pub fn describe_for(&self, title: &str) -> String {
        match self {
            State::Queued => format!("waiting to download {title}"),
            State::Downloading { bytes, total } => {
                format!("downloading {title} {}", downloading_text(*bytes, *total))
            }
            State::Verifying => format!("verifying {title}"),
            State::Extracting => format!("installing {title}"),
            State::Installed => format!("{title} installed"),
            State::Failed {
                error,
                retry_at: None,
                ..
            } => format!("download of {title} failed: {error}"),
            State::Failed { retry_at, .. } => match retry_in(*retry_at) {
                Some(s) => format!("download of {title} failed; retrying in {s} s"),
                None => format!("download of {title} failed; retrying"),
            },
        }
    }
}

/// Shared status of one job.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Status {
    /// Queue key ([`Job::key`]).
    pub key: String,
    pub id: &'static str,
    pub title: &'static str,
    pub size: u64,
    pub target: PathBuf,
    #[serde(flatten)]
    pub state: State,
}

/// Terminal outcomes, sent to subscribers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    Installed {
        key: String,
        id: &'static str,
        target: PathBuf,
    },
    Failed {
        key: String,
        id: &'static str,
        error: String,
        /// When the next automatic attempt happens (None = no retry).
        retry_at: Option<SystemTime>,
    },
}

/// `done` of `total` as a percent in 0..=100 (0 when `total` is 0).
pub fn percent(done: u64, total: u64) -> u8 {
    let p = (u128::from(done.min(total)) * 100)
        .checked_div(u128::from(total))
        .unwrap_or(0);
    u8::try_from(p).unwrap_or(100)
}

/// The texts of a download's state: [`State::describe`] (resource rows), [`State::describe_for`]
/// (model states) and [`retry_in`], which both describes and the resource rows share.
#[cfg(test)]
mod describe_tests {
    use super::*;

    fn failed(retry_at: Option<u64>) -> State {
        State::Failed {
            error: "HTTP 404".into(),
            retry_at,
            attempts: 2,
        }
    }

    #[test]
    fn every_state_reads_the_same_in_both_texts() {
        let dl = State::Downloading {
            bytes: 18_500_000,
            total: 44_000_001,
        };
        assert_eq!(dl.describe(), "downloading 42% (18/45 MB)");
        assert_eq!(
            dl.describe_for("OpenVINO runtime"),
            "downloading OpenVINO runtime 42% (18/45 MB)"
        );
        let empty = State::Downloading { bytes: 0, total: 0 };
        assert_eq!(empty.describe(), "downloading 0% (0/0 MB)");
        let t = "OpenVINO runtime";
        let cases = [
            (
                State::Queued,
                "queued",
                "waiting to download OpenVINO runtime",
            ),
            (State::Verifying, "verifying", "verifying OpenVINO runtime"),
            (
                State::Extracting,
                "extracting",
                "installing OpenVINO runtime",
            ),
            (State::Installed, "installed", "OpenVINO runtime installed"),
            (
                failed(None),
                "failed: HTTP 404",
                "download of OpenVINO runtime failed: HTTP 404",
            ),
            // A retry that is due (or past) has no countdown, in either text.
            (
                failed(Some(1)),
                "failed: HTTP 404",
                "download of OpenVINO runtime failed; retrying",
            ),
        ];
        for (state, plain, named) in cases {
            assert_eq!(state.describe(), plain, "{state:?}");
            assert_eq!(state.describe_for(t), named, "{state:?}");
        }
        let later = failed(Some(unix_now() + 3600));
        let text = later.describe();
        assert!(
            text.starts_with("failed: HTTP 404 (retrying in 3"),
            "{text}"
        );
        assert!(text.ends_with(" s)"), "{text}");
        let text = later.describe_for(t);
        assert!(
            text.starts_with("download of OpenVINO runtime failed; retrying in 3"),
            "{text}"
        );
    }

    #[test]
    fn a_retry_counts_down_and_is_gone_once_due() {
        assert_eq!(retry_in_at(Some(100), 40), Some(60));
        assert_eq!(retry_in_at(Some(100), 99), Some(1));
        assert_eq!(retry_in_at(Some(100), 100), None);
        assert_eq!(retry_in_at(Some(5), 100), None);
        assert_eq!(retry_in_at(None, 100), None);
    }

    /// Percent through [`percent`]: never above 100, even for a server that sent more than it
    /// announced.
    #[test]
    fn the_download_text_caps_at_one_hundred_percent() {
        assert_eq!(downloading_text(2_000_000, 1_000_000), "100% (2/1 MB)");
        assert_eq!(downloading_text(999_999, 1_000_000), "99% (0/1 MB)");
    }
}
