//! The diagnostics bundle a user attaches to a bug report: one zip, built by
//! `blue-onyx-prism diagnostics [--out <dir>]` and by the admin route `GET /v1/diagnostics`.
//!
//! What it holds (names inside the zip): `README.txt` (this list, for the reader), `system.json`
//! (version, git sha, build date, OS, CPU, memory), `devices.json` (the `/v1/devices` answer; the
//! CLI without a running service: the detected hardware only), `resources.json` (installed,
//! needed and available runtimes and models), `config.json` (the running or file config) and
//! `config-file.json` (the file as it is on disk, also when it does not parse), `logs/` (the
//! newest [`LOG_TAIL_BYTES`] of the log files, and `recent.txt`, the in-memory log of the
//! running service), `metrics.txt` (Prometheus text), `benchmark-summary.json` (per model and
//! device: the speed and grades of `benchmark.json`, without its per-image data) and
//! `problems.txt` (each part that could not be collected, and why).
//!
//! What it never holds: camera frames, label files (nor the labels a benchmark of Your cameras
//! scored against, `benchmark-gt.json`: the summary leaves every image's boxes out), datasets,
//! model weights, and the secrets.
//! The admin token, the Hugging Face token and everything in the private `auth` folder (the
//! accounts' password hashes in `users.json`, `sessions.json`, `devices.json`, the setup code,
//! the HTTPS key) live in their own files and are never read into a part; as a second line every
//! part is scrubbed of their values ([`known_secrets`]) before it is written. Camera names and file paths do stay (they are in the config and the logs, and
//! support needs them); docs/guides/troubleshooting.md says so.

use crate::config::Config;
use anyhow::{Context, Result};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// How much of the log files goes in: the newest bytes, across the daily files.
pub const LOG_TAIL_BYTES: u64 = 5 * 1024 * 1024;

/// What replaces a secret's value in every part.
pub const REDACTED: &str = "[redacted]";

/// Secrets shorter than this are not scrubbed (a value that short would match ordinary text;
/// no real token is).
const MIN_SECRET_LEN: usize = 8;

/// The parts only a running service has (the CLI fills what it can).
#[derive(Debug, Default)]
pub struct Live {
    /// The `/v1/devices` answer.
    pub devices: Option<serde_json::Value>,
    /// The `/v1/resources` answer (the CLI builds it without the download manager).
    pub resources: Option<serde_json::Value>,
    /// Prometheus text.
    pub metrics: Option<String>,
    /// What the service runs with; a save can have changed the config since. Its `log_path` is where the
    /// log files go (None: the config's), and its secrets can stand in them.
    pub running: Option<Arc<Config>>,
    /// The data root the service started with, where the accounts and tokens in force stay when a
    /// restart of the server takes another one ([`crate::accounts::Auth::data_root`]).
    pub auth_root: Option<PathBuf>,
    /// The in-memory log, one line per event.
    pub recent_logs: Option<String>,
    /// Why a part is missing (e.g. "the service is not running").
    pub notes: Vec<String>,
}

/// The values to scrub: the admin token (in `auth/` and where earlier versions kept it), the
/// metrics token, the token `hf-login` saved, the Hugging Face token this process would use
/// (`HF_TOKEN`, the `hf` CLI's file), the setup code (as stored and as printed), the password
/// hashes of `users.json` and every token-like string of it and of `sessions.json` / `devices.json` ([`token_like`]),
/// and the lines of the HTTPS key (generated, or the config's own `tls_key_path`). Never logged,
/// never returned.
pub fn known_secrets(config: &Config) -> Vec<String> {
    let root = config.data_root();
    let auth = crate::private_dir::path(&root);
    let mut out = Vec::new();
    let file = |p: PathBuf| {
        std::fs::read_to_string(p)
            .ok()
            .map(|s| s.trim().to_string())
    };
    out.extend(file(crate::admin_token::path(config)));
    out.extend(file(crate::admin_token::old_path(config)));
    out.extend(file(crate::admin_token::metrics_path(config)));
    out.extend(file(crate::resources::hf_token::saved_token_path(&root)));
    if let Some(t) = crate::resources::hf_token::lookup(&root).token() {
        out.push(t.secret().to_string());
    }
    if let Some(code) = file(auth.join(crate::accounts::setup::FILE_NAME)) {
        let grouped = code
            .as_bytes()
            .chunks(4)
            .map(|c| String::from_utf8_lossy(c).into_owned())
            .collect::<Vec<_>>()
            .join("-");
        out.push(grouped);
        out.push(code);
    }
    for name in [
        crate::accounts::FILE_NAME,
        crate::accounts::sessions::FILE_NAME,
        crate::accounts::devices::FILE_NAME,
    ] {
        if let Some(v) = file(auth.join(name)).and_then(|t| serde_json::from_str(&t).ok()) {
            token_like(&v, &mut out);
        }
    }
    let key = crate::tls::Source::of(config).paths().1;
    if let Some(pem) = file(key) {
        let body: Vec<&str> = pem
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("-----"))
            .collect();
        out.push(body.concat());
        out.extend(body.iter().map(|l| (*l).to_string()));
    }
    out.retain(|s| s.len() >= MIN_SECRET_LEN);
    longest_first(&mut out);
    out
}

/// Each secret once and the longest first, so that one that holds another is replaced whole.
fn longest_first(secrets: &mut Vec<String>) {
    secrets.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
    secrets.dedup();
}

/// Strings of at least this length without whitespace count as token-like in the auth files:
/// longer than any username (32), shorter than a hex SHA-256 (64) or a PHC string.
const TOKEN_LIKE_LEN: usize = 40;

/// Every token-like string (keys and values) in `v`, and the `$`-separated parts of a PHC
/// string (its salt and hash) of 16 characters or more.
fn token_like(v: &serde_json::Value, out: &mut Vec<String>) {
    let mut push = |s: &str| {
        if s.len() >= TOKEN_LIKE_LEN && !s.chars().any(char::is_whitespace) {
            out.push(s.to_string());
            if s.starts_with('$') {
                out.extend(s.split('$').filter(|p| p.len() >= 16).map(str::to_string));
            }
        }
    };
    let mut stack = vec![v];
    while let Some(v) = stack.pop() {
        match v {
            serde_json::Value::String(s) => push(s),
            serde_json::Value::Array(a) => stack.extend(a),
            serde_json::Value::Object(o) => {
                for (k, v) in o {
                    push(k);
                    stack.push(v);
                }
            }
            _ => {}
        }
    }
}

/// `text` with every secret replaced by [`REDACTED`].
pub fn scrub(text: &str, secrets: &[String]) -> String {
    secrets
        .iter()
        .fold(text.to_string(), |t, s| t.replace(s.as_str(), REDACTED))
}

/// The newest log files under `dir` (`blue_onyx_prism.log.<date>`, newest first) with at most
/// `budget` bytes in all: whole files while they fit, then the tail of the next one (cut at a
/// line start). (name, text) pairs, newest first.
pub fn log_tail(dir: &Path, budget: u64) -> Vec<(String, String)> {
    let prefix = crate::cli::log_files::PREFIX;
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_ok_and(|t| t.is_file()))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter(|n| n.starts_with(prefix))
        .collect();
    // The date suffix sorts by age.
    names.sort_by(|a, b| b.cmp(a));
    let mut left = budget;
    let mut out = Vec::new();
    for name in names {
        if left == 0 {
            break;
        }
        let Some((bytes, cut)) = read_tail(&dir.join(&name), left) else {
            continue;
        };
        left = left.saturating_sub(bytes.len() as u64);
        if !bytes.is_empty() {
            out.push((name, String::from_utf8_lossy(&bytes).into_owned()));
        }
        if cut {
            // The budget ended inside this file: older ones do not fit.
            break;
        }
    }
    out
}

/// The last `max` bytes of `path`, starting after a newline when cut; and whether it was cut.
fn read_tail(path: &Path, max: u64) -> Option<(Vec<u8>, bool)> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let start = len.saturating_sub(max);
    f.seek(SeekFrom::Start(start)).ok()?;
    let mut buf = Vec::new();
    f.take(max).read_to_end(&mut buf).ok()?;
    if start > 0
        && let Some(nl) = buf.iter().position(|&b| b == b'\n')
    {
        buf.drain(..=nl);
    }
    Some((buf, start > 0))
}

/// Version, OS and machine facts.
pub fn system_json() -> serde_json::Value {
    serde_json::json!({
        "version": crate::VERSION,
        "longVersion": crate::long_version(),
        "gitSha": crate::GIT_SHA,
        "buildDate": crate::BUILD_DATE,
        "os": crate::system_info::os_description(),
        "arch": std::env::consts::ARCH,
        "family": std::env::consts::OS,
        "cpu": crate::system_info::cpu_name(),
        "memoryGb": crate::system_info::total_memory_gb(),
        "generatedAt": chrono::Utc::now().to_rfc3339(),
    })
}

/// `benchmark.json` beside `config_path` reduced to what support reads: per model the
/// recommendation and threshold, per device the median time, throughput, grades or error. None
/// when there are no results.
pub fn benchmark_summary(config_path: &Path) -> Result<Option<serde_json::Value>> {
    let path = crate::benchmark::results_path(config_path);
    let Some(r) = crate::benchmark::BenchmarkResults::load(&path)? else {
        return Ok(None);
    };
    let models: Vec<serde_json::Value> = r
        .models
        .iter()
        .map(|m| {
            let devices: Vec<serde_json::Value> = m
                .devices
                .iter()
                .map(|d| {
                    serde_json::json!({
                        "device": d.device,
                        "label": d.label,
                        "error": d.error,
                        "fellBack": d.run.as_ref().map(|r| r.fell_back),
                        "totalP50Ms": d.total_p50(),
                        "throughputFps": d.run.as_ref().map(|r| r.throughput_fps),
                        "compileMs": d.run.as_ref().map(|r| r.compile_ms),
                        "grades": d.grades(),
                    })
                })
                .collect();
            serde_json::json!({
                "model": m.model,
                "family": m.family,
                "timestamp": m.timestamp,
                "datasets": m.datasets,
                "images": m.images,
                "configured": m.configured,
                "recommended": m.recommended,
                "recommendation": m.recommendation_text(),
                "error": m.error,
                "threshold": m.threshold.as_ref().and_then(|t| t.apply_value()),
                "devices": devices,
            })
        })
        .collect();
    Ok(Some(serde_json::json!({
        "version": r.version,
        "timestamp": r.timestamp,
        "hardware": r.hardware,
        "runtimes": r.runtimes,
        "models": models,
    })))
}

/// The bundle as zip bytes for `config` (the running or file config) read from `config_path`.
pub fn build(config: &Config, config_path: &Path, live: Live) -> Result<Vec<u8>> {
    let mut secrets = known_secrets(config);
    if let Some(running) = &live.running {
        secrets.extend(known_secrets(running));
    }
    if let Some(root) = &live.auth_root {
        let running = live.running.as_deref().unwrap_or(config);
        secrets.extend(known_secrets(&Config {
            download_dir: Some(root.clone()),
            ..running.clone()
        }));
    }
    longest_first(&mut secrets);
    let mut parts: Vec<(String, String)> = Vec::new();
    let mut problems: Vec<String> = live.notes.clone();
    let json = |v: &serde_json::Value| serde_json::to_string_pretty(v).unwrap_or_default();

    parts.push(("README.txt".into(), readme()));
    parts.push(("system.json".into(), json(&system_json())));
    match &live.devices {
        Some(d) => parts.push(("devices.json".into(), json(d))),
        None => parts.push((
            "devices.json".into(),
            json(&serde_json::json!({
                "note": "no running service answered, so this is the detected hardware only \
                         (no runtimes, no device options)",
                "hardware": crate::backend::detect::hardware(),
            })),
        )),
    }
    let resources = live.resources.clone().unwrap_or_else(|| {
        serde_json::json!({
            "resources": crate::resources::status::rows(None, config),
            "localModels": crate::resources::status::local_models(None, config),
        })
    });
    parts.push(("resources.json".into(), json(&resources)));
    match config.saved_text() {
        Ok(t) => parts.push(("config.json".into(), t)),
        Err(e) => problems.push(format!("config.json: {e:#}")),
    }
    match std::fs::read(config_path) {
        Ok(b) => parts.push((
            "config-file.json".into(),
            String::from_utf8_lossy(&b).into_owned(),
        )),
        Err(e) => problems.push(format!(
            "config-file.json: reading {}: {e}",
            config_path.display()
        )),
    }
    let opened = live.running.as_ref().and_then(|r| r.log_path.as_deref());
    let log_path = opened.or(config.log_path.as_deref());
    match log_path.map(crate::resolve_path) {
        Some(dir) => {
            let logs = log_tail(&dir, LOG_TAIL_BYTES);
            if logs.is_empty() {
                problems.push(format!("logs: no log files in {}", dir.display()));
            }
            for (name, text) in logs {
                parts.push((format!("logs/{name}"), text));
            }
        }
        None => problems.push(
            "logs: no log_path is configured (the log goes to the console), so only the \
             running service's recent log is included"
                .into(),
        ),
    }
    if let Some(recent) = &live.recent_logs {
        parts.push(("logs/recent.txt".into(), recent.clone()));
    }
    match &live.metrics {
        Some(m) => parts.push(("metrics.txt".into(), m.clone())),
        None => problems.push("metrics.txt: no running service answered".into()),
    }
    match benchmark_summary(config_path) {
        Ok(Some(b)) => parts.push(("benchmark-summary.json".into(), json(&b))),
        Ok(None) => problems.push("benchmark-summary.json: no benchmark results yet".into()),
        Err(e) => problems.push(format!("benchmark-summary.json: {e:#}")),
    }
    if !problems.is_empty() {
        parts.push(("problems.txt".into(), problems.join("\n") + "\n"));
    }

    let mut zip = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let mut options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    if let Some(t) = zip_time(crate::clock::zone(), chrono::Utc::now()) {
        options = options.last_modified_time(t);
    }
    for (name, text) in parts {
        zip.start_file(name.as_str(), options)
            .with_context(|| format!("adding {name} to the diagnostics zip"))?;
        zip.write_all(scrub(&text, &secrets).as_bytes())
            .with_context(|| format!("writing {name} into the diagnostics zip"))?;
    }
    Ok(zip
        .finish()
        .context("finishing the diagnostics zip")?
        .into_inner())
}

/// `now` as a zip entry time: the wall time in `zone` (DOS times have no zone), None outside
/// 1980..=2107.
fn zip_time(zone: crate::clock::Zone, now: chrono::DateTime<chrono::Utc>) -> Option<zip::DateTime> {
    use chrono::{Datelike, Timelike};
    let now = zone.wall(now);
    let small = |v: u32| u8::try_from(v).ok();
    zip::DateTime::from_date_and_time(
        u16::try_from(now.year()).ok()?,
        small(now.month())?,
        small(now.day())?,
        small(now.hour())?,
        small(now.minute())?,
        small(now.second())?,
    )
    .ok()
}

fn readme() -> String {
    format!(
        "Blue Onyx Prism diagnostics, {}\n\n\
         Attach this zip to a bug report. It holds: the version and OS (system.json), devices \
         and runtimes (devices.json), resources (resources.json), the config (config.json, \
         config-file.json), the newest {} MB of the log files (logs/), metrics (metrics.txt) and \
         a benchmark summary (benchmark-summary.json). problems.txt lists what could not be \
         collected.\n\n\
         It never holds camera frames, labels, datasets, model weights, the admin token or a \
         Hugging Face token. Camera names and file paths are included: look through it before \
         you share it publicly.\n",
        crate::long_version(),
        LOG_TAIL_BYTES / (1024 * 1024),
    )
}

/// File name of a bundle made now: `blue-onyx-prism-diagnostics-<time zone wall time>.zip`.
pub fn file_name() -> String {
    format!(
        "blue-onyx-prism-diagnostics-{}.zip",
        crate::clock::name_stamp(std::time::SystemTime::now())
    )
}

/// The client that asks the service of `config` for the live parts: its HTTPS port,
/// pinned to the certificate in its file ([`crate::tls::pinned_client`]), with the API token as
/// `Authorization: Bearer`. `Err` says what is missing (no token, no certificate yet).
fn live_client(config: &Config) -> Result<reqwest::Client> {
    let token = crate::admin_token::read(&crate::admin_token::path(config))
        .context("the API token is not available")?;
    let headers = crate::tls::bearer_header(token.reveal())?;
    crate::tls::pinned_client(&crate::tls::cert_path(config))?
        .default_headers(headers)
        .timeout(std::time::Duration::from_secs(5))
        .build()
        .context("setting up the HTTPS client")
}

/// What a running service on this machine answers for the live parts (`/v1/devices`,
/// `/prometheus`), asked over HTTPS at its web UI's address ([`crate::local_url::web_url`]) with the API
/// token and the service's own certificate pinned ([`live_client`]); None for each part it does not
/// answer, with a note why.
async fn fetch_live(config: &Config) -> Live {
    let mut live = Live::default();
    let client = match live_client(config) {
        Ok(c) => c,
        Err(e) => {
            live.notes.push(format!(
                "devices, metrics: not asked ({e:#}); name the service's config file (--config), \
                 or use the Diagnostics link of its web page"
            ));
            return live;
        }
    };
    let url = crate::local_url::web_url(config.bind_address, config.https_port);
    let base = url.trim_end_matches('/');
    match client.get(format!("{base}/v1/devices")).send().await {
        Ok(r) if r.status().is_success() => live.devices = r.json().await.ok(),
        Ok(r) => live
            .notes
            .push(format!("devices: the service answered HTTP {}", r.status())),
        Err(e) => live.notes.push(format!(
            "devices, metrics: no service answered on {base} ({e}); start it for the live \
             parts, or use the Diagnostics link of its web page"
        )),
    }
    if live.devices.is_some() {
        match client.get(format!("{base}/prometheus")).send().await {
            Ok(r) if r.status().is_success() => live.metrics = r.text().await.ok(),
            Ok(r) => live
                .notes
                .push(format!("metrics: the service answered HTTP {}", r.status())),
            Err(e) => live.notes.push(format!("metrics: {e}")),
        }
    }
    live
}

/// `blue-onyx-prism diagnostics`: build the bundle for the config at `config_path` (its values
/// unchecked when it parses but fails validation, defaults when the file does not exist or does
/// not parse; the raw file is included either way), ask a service running on this machine for
/// the live parts, and write the zip into `out` (default: the current directory). Returns the
/// zip's path.
pub fn command(config_path: &Path, out: Option<&Path>) -> Result<PathBuf> {
    let mut notes = Vec::new();
    // One that may not be looked for is there: the note below says so.
    let config = if config_path.try_exists().unwrap_or(true) {
        Config::load(config_path).unwrap_or_else(|e| match Config::parse_file(config_path) {
            // A config that parses but fails a check (a value out of range, a later format):
            // its log folder and data root still are the service's, and the bundle needs them
            // for the logs and for the secrets it scrubs (QA-078).
            Some(mut parsed) => {
                parsed.normalize();
                notes.push(format!(
                    "config: {e:#}; the file's values are used for the rest as they are, \
                     unchecked (config-file.json is the file as it is)"
                ));
                parsed
            }
            None => {
                notes.push(format!(
                    "config: {e:#}; the defaults are used for the rest (config-file.json is the \
                     file as it is)"
                ));
                Config::default()
            }
        })
    } else {
        notes.push(format!(
            "config: there is no config file at {}; defaults are used (pass --config <file> \
             before the subcommand for the service's config)",
            config_path.display()
        ));
        Config::default()
    };
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building a runtime to ask the service")?;
    let mut live = rt.block_on(fetch_live(&config));
    live.notes.splice(0..0, notes);
    let bytes = build(&config, config_path, live)?;
    let dir = match out {
        Some(d) => d.to_path_buf(),
        None => std::env::current_dir().context("finding the current directory")?,
    };
    std::fs::create_dir_all(&dir)
        .with_context(|| format!("creating {} for the diagnostics zip", dir.display()))?;
    let path = dir.join(file_name());
    write_zip(&path, &bytes).with_context(|| {
        format!(
            "writing {}; choose a writable folder with --out <dir>",
            path.display()
        )
    })?;
    Ok(path)
}

/// Write the zip as a new file that only this account may read: it holds the config and the logs, and
/// in a folder others may write to (`/tmp`) a link of its name could lead elsewhere.
fn write_zip(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use crate::private_dir::nofollow;
    use std::io::Write;
    let mut f = nofollow::create_new(path)?;
    #[cfg(unix)]
    nofollow::set_mode(&f, 0o600)?;
    f.write_all(bytes)
}

#[cfg(test)]
pub(crate) mod tests;
