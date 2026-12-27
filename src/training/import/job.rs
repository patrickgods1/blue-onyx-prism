//! The import's stage machine ([`ImportJob`], run on the training queue as a
//! [`Task`]): check the source -> set up the training environment (when videos, a URL or the
//! SigLIP selection need it) -> download (the URL with yt-dlp, pinned footage and the SigLIP 2
//! checkpoint through the download manager) -> extract frames (`import_footage.py extract`, one
//! run per video, several at a time, each video's share of the candidate budget as its
//! `--max-frames`) -> analyse (decode, dHash, scene on all cores but one below normal priority,
//! then the dedup; in Rust) -> select (SigLIP embeddings from `import_footage.py embed`, k-center
//! per scene; embeddings that fail fall back to the dHash k-center with a warning) -> write (the kept video frames again at
//! full resolution with `import_footage.py frames`, then the dataset layout, the review queue,
//! `imports.jsonl`). `ImportJob::stages` runs them in that order, one linear driver, here
//! with the self-check (`ImportJob::self_check`, its line `self_check_line`), what is queued and
//! recorded at the end and the wrapper that guards, explains and cleans up
//! (`ImportJob::run_guarded`).
//!
//! Parts, each a helper run with its own inputs and outputs, as a method of [`ImportJob`]: the
//! extraction of one video in [`extract`], the URL download and the site's metadata in [`url`], the
//! SigLIP 2 embeddings and the fall back to dHash in [`embed`], the kept frames again at full
//! resolution in [`full`].
//!
//! The candidates are stored downscaled ([`disk::CANDIDATE_MAX_SIDE`]); a kept video frame is
//! written from its full-resolution extraction only, never from the candidate (a frame that cannot
//! be extracted again is skipped with a warning). The space is checked before the extraction and
//! before the write ([`disk::check`]) and watched while helpers run ([`disk::Guard`]): a trip or
//! a full disk stops the helpers through the cancel flag and ends the import with advice.
//!
//! A kept image that is gone or cannot be read when it is written is left out and counted, unless the
//! folder it came from went too, which stops the import. A Cancel during the write keeps the frames
//! written and ends with a summary that says how many (`ImportReport::cancelled`). Frames that were
//! written but could not be queued for review stay too, are listed in `imports.jsonl` and named in the
//! error (a later import of the same source skips them, so it would never queue them; after a stopped
//! import of a URL it would write them again, which is said too, `ImportJob::url_again`).
//!
//! A video that is in the dataset already, or twice in the import, is left out before anything is
//! extracted ([`repeats`], `ImportJob::without_repeats`), and the log, the warnings and the summary say so.
//! With nothing else to import the import ends there, done and without a line in `imports.jsonl`.
//!
//! The work folder is held busy while the import runs ([`crate::storage::Busy`]) and removed when
//! it ends, unless `keep_work`; a removal that fails (a file still open) leaves the folder with its
//! marker to the next storage sweep.

use super::disk::{self, Guard, Trip};
use super::parallel;
use super::repeats::{self, Known, Look, Same};
use super::select;
use super::source::{self, ImportSource};
use super::write::{self, ImportLine, ImportedVideo};
use super::{ImportRequest, MAX_CANDIDATES_TOTAL, Selection};
use crate::collect::config::{Absent, dataset_folder_problem};
use crate::collect::layout::{Queued, append_review};
use crate::collect::record::Provenance;
use crate::image_stats::ImageStats;
use crate::resources::catalog::{self, Platform, Resource};
use crate::resources::export::CommandRunner;
use crate::resources::export::train::TrainPaths;
use crate::training::capability::Accelerator;
use crate::training::pyenv::{self, check, stage};
use crate::training::task::{Task, TaskContext, TaskKind, TaskOutcome, TaskReport};
use anyhow::{Context, Result, anyhow, bail};
use embed::embeddings_or_dhash;
use extract::Extracted;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime};

mod embed;
mod extract;
mod full;
mod url;

pub use embed::read_embeddings;
pub(super) use extract::capped_warning;

/// Stages of an import.
pub const STAGES: [&str; 7] = [
    "checking the source",
    "setting up the training environment",
    "downloading",
    "extracting frames",
    "analysing frames",
    "selecting frames",
    "writing frames",
];

/// A planned import ([`super::plan_import`]).
#[derive(Debug, Clone)]
pub struct ImportJob {
    pub id: String,
    pub request: ImportRequest,
    /// The licence the user confirmed (or the pinned dataset's, filled in at the download).
    pub license: String,
    /// When it was confirmed.
    pub confirmed_at: String,
    /// The dataset folder (`collect.dir`).
    pub dataset_dir: PathBuf,
    /// Whether it may be made when it is not there ([`Self::folder_problem`]).
    pub dataset_absent: Absent,
    /// The folders it never reads ([`super::own_folders`]).
    pub own: Vec<source::Own>,
    /// `<training dir>/imports/<id>`: downloads and extracted candidates (deleted at the end).
    pub work: PathBuf,
    pub paths: TrainPaths,
    pub platform: Platform,
    pub accelerator: Option<Accelerator>,
    pub root: PathBuf,
    pub timeout: Duration,
    /// Videos, a URL or the SigLIP selection: the training environment is used.
    pub needs_python: bool,
    /// Steps after a finished import that nothing follows ([`crate::training::finish`]; the
    /// Review folder switch).
    pub finish: Option<crate::training::finish::Finish>,
    /// The memory commit a job can take now ([`crate::training::commit::now`]; tests fake it),
    /// checked before the first Python process of a SigLIP 2 selection ([`super::commit_need`]).
    pub headroom: fn() -> Option<crate::training::commit::Headroom>,
}

/// A frame before the selection.
#[derive(Debug, Clone)]
struct Candidate {
    file: PathBuf,
    origin: PathBuf,
    image_name: String,
    camera: String,
    base: SystemTime,
    offset: Option<f64>,
    kind: &'static str,
    /// Where a video frame is in its video (`None`: an image, read in place).
    at: Option<FrameRef>,
}

/// A candidate frame of a video: how to find it again at full resolution.
#[derive(Debug, Clone, Copy, PartialEq)]
struct FrameRef {
    /// Index into the job's videos.
    video: usize,
    /// The frame's own time in the video (seconds), when it has one.
    pts: Option<f64>,
    /// Its decode index.
    n: Option<u64>,
    /// The video's frame size.
    width: u32,
    height: u32,
    /// The candidate file is the full-resolution frame (the video is that small).
    full: bool,
}

/// A video to extract and where its frames go.
#[derive(Debug, Clone)]
struct Video {
    path: PathBuf,
    /// What the import calls it: its file name or its URL.
    name: String,
    camera: String,
    base: SystemTime,
    kind: &'static str,
    /// [`repeats::print_of`], once it was looked up.
    print: Option<String>,
    /// [`repeats::site_key`].
    site: Option<String>,
}

impl Video {
    /// The video file `path`, its camera named by the import's `camera` or its own name.
    fn file(path: PathBuf, camera: Option<&str>, zone: crate::clock::Zone) -> Self {
        Self {
            name: file_name(&path),
            camera: source::camera_of(&path, camera),
            base: base_time(&path, zone),
            path,
            kind: "video",
            print: None,
            site: None,
        }
    }
}

/// The report of a finished import.
#[derive(Debug, Clone, Serialize)]
pub struct ImportReport {
    pub import_id: String,
    pub source: String,
    pub license: String,
    pub videos: usize,
    pub images: usize,
    /// Frames out of the extraction (and the images).
    pub candidates: usize,
    /// After the dHash dedup.
    pub unique: usize,
    pub frames: usize,
    pub scenes: BTreeMap<String, usize>,
    pub cameras: Vec<String>,
    pub selection: String,
    pub dataset_dir: PathBuf,
    /// The first written frames (`<scene>/<camera>/<date>/<stem>.jpg`).
    pub sample: Vec<String>,
    pub warnings: Vec<String>,
    /// The videos that were skipped, as they are in the dataset or twice in the import ([`Same::text`]).
    pub skipped_videos: Vec<String>,
    /// Kept frames that were not written: their image was gone or could not be read.
    pub unread: usize,
    /// Stopped by Cancel while writing: `frames` of the kept ones are in the dataset.
    pub cancelled: bool,
}

fn mtime(p: &Path) -> Option<SystemTime> {
    std::fs::metadata(p).and_then(|m| m.modified()).ok()
}

/// When a file was recorded: the time in a Blue Iris name (wall time in `zone`) or a MEVA name
/// (UTC), else its modification time.
fn base_time(p: &Path, zone: crate::clock::Zone) -> SystemTime {
    let name = p
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    source::blue_iris_time(&name, zone)
        .or_else(|| source::meva_time(&name))
        .map(SystemTime::from)
        .or_else(|| mtime(p))
        .unwrap_or_else(SystemTime::now)
}

/// dHash, scene stats, width and height of a frame.
type Analysis = (u64, ImageStats, u32, u32);

/// Decode `p` and compute its [`Analysis`].
fn analyse_file(p: &Path) -> Result<Analysis> {
    let b = std::fs::read(p)?;
    let img = crate::image::decode(&b)?;
    Ok((
        crate::collect::dhash::of_rgb(&img),
        ImageStats::compute(&img),
        img.width,
        img.height,
    ))
}

/// Mean size of `files` (up to 200 of them, an even spread; 0 without any).
fn mean_size(files: &[&PathBuf]) -> u64 {
    let k = select::stride(files.len(), files.len().min(200));
    let sizes: Vec<u64> = k
        .iter()
        .filter_map(|i| std::fs::metadata(files.get(*i)?).ok().map(|m| m.len()))
        .collect();
    if sizes.is_empty() {
        0
    } else {
        sizes.iter().sum::<u64>() / sizes.len() as u64
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The line the self-check event `ev` of `import_footage.py --self-check` is reported as: PyAV,
/// FFmpeg's licence, yt-dlp (`?` when missing), the hardware decoders and the request's
/// `hwaccel`.
fn self_check_line(ev: &serde_json::Value, hwaccel: &str) -> String {
    let text = |k: &str| ev.get(k).and_then(serde_json::Value::as_str).unwrap_or("?");
    let hw: Vec<&str> = ev
        .get("hwdevices")
        .and_then(serde_json::Value::as_array)
        .map(|a| a.iter().filter_map(serde_json::Value::as_str).collect())
        .unwrap_or_default();
    format!(
        "PyAV {} (FFmpeg {}), yt-dlp {}; hardware decoders: {}; video decoding: {hwaccel}",
        text("av"),
        text("ffmpeg_license"),
        text("yt_dlp"),
        if hw.is_empty() {
            "none".to_string()
        } else {
            hw.join(", ")
        },
    )
}

impl ImportJob {
    fn step(&self, report: &mut dyn FnMut(TaskReport<'_>), n: usize, pct: u8, detail: &str) {
        let name = STAGES.get(n.saturating_sub(1)).copied().unwrap_or("");
        stage(report, name, n, STAGES.len(), pct, detail);
    }

    fn device(&self) -> String {
        self.accelerator
            .as_ref()
            .map_or_else(|| "cpu".to_string(), Accelerator::device_arg)
    }

    fn siglip(&self) -> Result<&'static Resource> {
        catalog::autolabel_weights("siglip2-base")
            .ok_or_else(|| anyhow!("SigLIP 2 is not pinned in this build"))
    }

    fn provenance(&self, c: &Candidate, url: Option<&(String, serde_json::Value)>) -> Provenance {
        let dataset = match &self.request.source {
            ImportSource::Dataset(d) => catalog::import_dataset(d).map(|r| r.id.to_string()),
            _ => None,
        };
        Provenance {
            import_id: self.id.clone(),
            kind: if url.is_some() {
                "url".into()
            } else if dataset.is_some() {
                "dataset".into()
            } else {
                c.kind.into()
            },
            path: (url.is_none()).then(|| c.origin.display().to_string()),
            url: url.map(|(u, _)| source::redact_url(u)),
            attribution: dataset
                .as_ref()
                .map(|_| catalog::MEVA_ATTRIBUTION.to_string()),
            dataset,
            license: self.license.clone(),
            license_confirmed: !matches!(self.request.source, ImportSource::Dataset(_)),
            confirmed_at: (!matches!(self.request.source, ImportSource::Dataset(_)))
                .then(|| self.confirmed_at.clone()),
            site: url.map(|(_, s)| s.clone()),
            time_offset_s: c.offset.map(|o| (o * 1000.0).round() / 1000.0),
        }
    }

    /// Queue the written frames `rels` for review and list the import in `imports.jsonl`, also when
    /// the queueing failed; the frames per scene and the cameras are the [`written_tally`] of
    /// `frames` at `written`, the indices [`write::Step::Written`] reported. `videos`: those of
    /// [`finished_videos`].
    fn record_written(
        &self,
        frames: &[write::Frame],
        written: &[usize],
        rels: &[String],
        license: &str,
        attribution: Option<String>,
        videos: Vec<ImportedVideo>,
    ) -> Recorded {
        let kind = match &self.request.source {
            ImportSource::Path(_) => "path",
            ImportSource::Url(_) => "url",
            ImportSource::Dataset(_) => "dataset",
        };
        let (scenes, cameras) = written_tally(frames, written);
        let line = ImportLine {
            id: self.id.clone(),
            created: crate::collect::utc_rfc3339(SystemTime::now()),
            source: self.request.source.describe(),
            kind: kind.into(),
            license: license.to_string(),
            attribution,
            frames: rels.len(),
            cameras: cameras.clone(),
            scenes: scenes.clone(),
            videos,
        };
        let queued = append_review(&self.dataset_dir, rels)
            .context("queueing the imported frames for review");
        // Nothing makes a folder that went.
        let there = queued.is_ok() || self.dataset_dir.is_dir();
        let appended = if there {
            write::append_import(&self.dataset_dir, &line)
        } else {
            Ok(())
        };
        let listed = there && appended.is_ok();
        crate::collect::global().rescan_if_running(&self.dataset_dir);
        let (queued, problem) = match (queued, appended) {
            (Err(e), _) => {
                let what = "queueing them for review failed: find them with the frame filters on \
                            the Review tab";
                (None, Some((what, e)))
            }
            (Ok(q), Err(e)) => (
                Some(q),
                Some(("the list of imports could not be written", e)),
            ),
            (Ok(q), Ok(())) => (Some(q), None),
        };
        Recorded {
            scenes,
            cameras,
            queued,
            listed,
            problem,
        }
    }

    /// `videos` without those that are in the dataset already or twice among them ([`Known`]). Those go
    /// to `skipped`, each with a line in the log, all in one warning ([`repeats::note`]).
    fn without_repeats(
        &self,
        mut videos: Vec<Video>,
        zone: crate::clock::Zone,
        skipped: &mut Vec<Same>,
        warnings: &mut Vec<String>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<Vec<Video>> {
        if videos.is_empty() {
            return Ok(videos);
        }
        let mut known = Known::read(&self.dataset_dir, zone);
        warnings.extend(known.problem());
        let total = videos.len();
        for (i, v) in videos.iter_mut().enumerate() {
            // Two MiB each: a folder of clips on a slow share takes a while. (A URL is one video, and
            // the pinned footage few: they are looked up in step 3.)
            if i > 0 && i % 10 == 0 {
                self.step(
                    report,
                    1,
                    u8::try_from(100 * i / total).unwrap_or(99),
                    &format!("looking for videos imported before: {i} of {total}"),
                );
            }
            v.print = repeats::print_of(&v.path, &|| cancel.load(Ordering::Relaxed));
            check(cancel)?;
        }
        let looks: Vec<Look<'_>> = videos
            .iter()
            .map(|v| Look {
                path: &v.path,
                name: &v.name,
                camera: &v.camera,
                print: v.print.as_deref(),
                site: v.site.as_deref(),
            })
            .collect();
        let (kept, copies) = repeats::split(&mut known, &looks);
        for (_, same) in copies {
            report(TaskReport::Line(&same.line()));
            skipped.push(same);
        }
        warnings.extend(repeats::note(skipped));
        let kept: HashSet<usize> = kept.into_iter().collect();
        Ok(videos
            .into_iter()
            .enumerate()
            .filter(|(i, _)| kept.contains(i))
            .map(|(_, v)| v)
            .collect())
    }

    /// The end of an import that found only videos that are in already, and maybe some that could not be
    /// read (`failed`: which and why): done, nothing written.
    fn nothing_new(
        &self,
        license: String,
        warnings: Vec<String>,
        skipped: &[Same],
        failed: &[String],
    ) -> Result<TaskOutcome> {
        let mut summary = "nothing new to import: ".to_string();
        for f in failed {
            summary.push_str(f);
            summary.push_str("; ");
        }
        summary.push_str(&repeats::note(skipped).unwrap_or_default());
        let rep = ImportReport {
            import_id: self.id.clone(),
            source: self.request.source.describe(),
            license,
            videos: 0,
            images: 0,
            candidates: 0,
            unique: 0,
            frames: 0,
            scenes: BTreeMap::new(),
            cameras: Vec::new(),
            selection: self.request.selection.as_str().into(),
            dataset_dir: self.dataset_dir.clone(),
            sample: Vec::new(),
            warnings,
            skipped_videos: skipped.iter().map(|s| s.text.clone()).collect(),
            unread: 0,
            cancelled: false,
        };
        Ok(TaskOutcome {
            summary,
            result: serde_json::to_value(&rep)?,
        })
    }

    /// Run `import_footage.py --self-check` (step 2, after the environment is set up) and report
    /// its versions and hardware decoders as one line ([`self_check_line`]).
    fn self_check(
        &self,
        runner: &dyn CommandRunner,
        import: &Path,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<()> {
        let mut seen = None;
        pyenv::run_script(
            runner,
            &self.paths,
            self.platform,
            &self.paths.scripts,
            Duration::from_secs(10 * 60),
            vec![import.as_os_str().to_os_string(), "--self-check".into()],
            "import",
            &mut |ev, _| {
                if ev.get("event").and_then(serde_json::Value::as_str) == Some("self_check") {
                    seen = Some(ev.clone());
                }
            },
            report,
            cancel,
        )
        .context("the import helpers' self-check failed")?;
        let Some(ev) = seen else {
            bail!("the import helpers' self-check printed no report; the script is damaged");
        };
        report(TaskReport::Line(&self_check_line(
            &ev,
            self.request.hwaccel.as_str(),
        )));
        Ok(())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one linear stage machine reads best in one place"
    )]
    fn stages(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        guard: &Guard,
    ) -> Result<TaskOutcome> {
        // Its drive may have gone while the import was queued.
        if let Some(p) = self.folder_problem() {
            bail!("{p}");
        }
        let cancel = &guard.stop;
        let r = &self.request;
        let mut warnings: Vec<String> = Vec::new();
        let mut license = self.license.clone();
        // One zone for the whole import: Blue Iris names are read in it, and the frames' day
        // folders and stems are named and matched in it (a config change meanwhile waits).
        let zone = crate::clock::zone();

        // 1. The source.
        self.step(report, 1, 0, &r.source.describe());
        let mut videos: Vec<Video> = Vec::new();
        let mut images: Vec<PathBuf> = Vec::new();
        let mut skipped_videos: Vec<Same> = Vec::new();
        match &r.source {
            ImportSource::Path(p) => {
                let d = source::discover_with(
                    p,
                    &source::Budget {
                        own: &self.own,
                        ..Default::default()
                    },
                )?;
                warnings.extend(d.warnings());
                let found = d
                    .videos
                    .into_iter()
                    .map(|v| Video::file(v, r.camera.as_deref(), zone))
                    .collect();
                videos = self.without_repeats(
                    found,
                    zone,
                    &mut skipped_videos,
                    &mut warnings,
                    report,
                    cancel,
                )?;
                images = d.images;
            }
            ImportSource::Url(u) => {
                source::check_url(u)?;
            }
            ImportSource::Dataset(_) => {}
        }
        self.step(report, 1, 100, &r.source.describe());
        check(cancel)?;
        if videos.is_empty() && images.is_empty() && !skipped_videos.is_empty() {
            return self.nothing_new(license, warnings, &skipped_videos, &[]);
        }
        // Before the first Python process: the SigLIP 2 selection loads a model (hours of
        // extraction later; refused now rather than then).
        if let Some(need) = super::commit_need(r.selection) {
            crate::training::commit::gate_task(
                &need,
                (self.headroom)().as_ref(),
                r.ignore_memory_check,
                report,
            )?;
        }

        // 2. The environment.
        let _lock =
            crate::resources::export::train::TrainLock::try_acquire(&self.paths.train_lock_file())?;
        // Not for a folder whose videos are all skipped, when the images need none.
        let needs_python = self.needs_python
            && (r.selection == Selection::Siglip
                || !videos.is_empty()
                || !matches!(r.source, ImportSource::Path(_)));
        let scripts = if needs_python {
            let accel = self.accelerator.as_ref().ok_or_else(|| {
                anyhow!("no NVIDIA GPU or Apple silicon: the training environment cannot run here")
            })?;
            pyenv::setup(
                &self.paths,
                self.platform,
                accel,
                ctx.runner,
                ctx.fetcher,
                report,
                (STAGES[1], 2, STAGES.len()),
                cancel,
            )?;
            let (import, _) = crate::resources::export::train::write_task_scripts(&self.paths)?;
            self.step(report, 2, 95, "checking PyAV and yt-dlp");
            self.self_check(ctx.runner, &import, report, cancel)?;
            Some(import)
        } else {
            self.step(report, 2, 100, "not needed");
            None
        };
        check(cancel)?;
        let script = || -> Result<OsString> {
            scripts
                .clone()
                .map(PathBuf::into_os_string)
                .ok_or_else(|| anyhow!("internal: no import script"))
        };

        // 3. Downloads.
        let mut downloads: Vec<(&'static Resource, PathBuf)> = Vec::new();
        if r.selection == Selection::Siglip {
            let s = self.siglip()?;
            downloads.push((s, pyenv::weights_dir(&self.paths, s)));
        }
        let mut dataset_res = None;
        if let ImportSource::Dataset(d) = &r.source {
            let res = catalog::import_dataset(d).ok_or_else(|| anyhow!("unknown dataset {d}"))?;
            downloads.push((res, pyenv::dataset_dir(&self.root, res)));
            dataset_res = Some(res);
            license = res.license.to_string();
        }
        pyenv::check_large(&downloads, r.allow_large)?;
        pyenv::fetch_missing(
            ctx.fetcher,
            &downloads,
            report,
            (STAGES[2], 3, STAGES.len()),
            cancel,
        )?;
        if let Some(res) = dataset_res {
            let dir = pyenv::dataset_dir(&self.root, res);
            for p in res.parts {
                let v = dir.join(p.file_name);
                videos.push(Video::file(v, r.camera.as_deref(), zone));
            }
        }
        let mut url_info: Option<(String, serde_json::Value)> = None;
        if let ImportSource::Url(u) = &r.source {
            let fetched = self.fetch_url(u, &script, &license, ctx.runner, report, guard)?;
            warnings.extend(fetched.warning);
            url_info = Some((u.clone(), fetched.site));
            videos.push(fetched.video);
        }
        if !matches!(r.source, ImportSource::Path(_)) {
            videos = self.without_repeats(
                videos,
                zone,
                &mut skipped_videos,
                &mut warnings,
                report,
                cancel,
            )?;
        }
        self.step(report, 3, 100, "done");
        check(cancel)?;
        if videos.is_empty() && images.is_empty() && !skipped_videos.is_empty() {
            return self.nothing_new(license, warnings, &skipped_videos, &[]);
        }

        // 4. Extract: the candidate budget shared fairly by the cameras, their videos and the
        // images, then the videos `workers` at a time.
        let cams: Vec<&str> = videos.iter().map(|v| v.camera.as_str()).collect();
        let budget = select::budget(&cams, images.len(), MAX_CANDIDATES_TOTAL, r.max_candidates);
        warnings.extend(budget.warnings(MAX_CANDIDATES_TOTAL));
        let used_images: Vec<&PathBuf> = select::stride(images.len(), budget.images)
            .into_iter()
            .filter_map(|i| images.get(i))
            .collect();
        let todo: Vec<(usize, usize)> = budget
            .per_video
            .iter()
            .enumerate()
            .filter(|(_, q)| **q > 0)
            .map(|(i, q)| (i, *q))
            .collect();
        // The space, now that the videos are known (and a download is on disk).
        let plan = disk::Plan {
            video_candidates: budget.per_video.iter().sum(),
            image_candidates: budget.images,
            frames: r.frames,
            source: None,
            image_bytes: mean_size(&used_images),
            download: 0,
        };
        disk::check(disk::estimate(&plan), &self.work, &self.dataset_dir)?;
        let mut cands: Vec<Candidate> = Vec::new();
        // The videos that could not be read, and why.
        let mut failed: Vec<String> = Vec::new();
        // The length of each video.
        let mut seconds: Vec<Option<f64>> = vec![None; videos.len()];
        if !todo.is_empty() {
            let script = script()?;
            let expr = r.select_expr();
            let total = todo.len();
            let workers = parallel::extract_workers(r.workers, total);
            let names: Vec<String> = todo
                .iter()
                .map(|(i, _)| {
                    videos
                        .get(*i)
                        .map(|v| file_name(&v.path))
                        .unwrap_or_default()
                })
                .collect();
            self.step(
                report,
                4,
                0,
                &format!(
                    "{total} video(s), {workers} at a time, up to {} frames each",
                    budget.max_per_video()
                ),
            );
            let runner = ctx.runner;
            let work = |k: usize, line: &mut dyn FnMut(&str)| -> Result<Extracted> {
                let (i, quota) = todo
                    .get(k)
                    .copied()
                    .ok_or_else(|| anyhow!("internal: no video {k}"))?;
                let v = videos
                    .get(i)
                    .ok_or_else(|| anyhow!("internal: no video {i}"))?;
                let name = file_name(&v.path);
                let out = self.work.join("frames").join(format!("v{i:04}"));
                guard.check_work();
                check(cancel)?;
                let ex = self
                    .extract_one(
                        runner,
                        &script,
                        &expr,
                        &v.path,
                        &out,
                        quota,
                        &mut |l| line(&format!("{name}: {l}")),
                        guard,
                    )
                    .inspect_err(|e| {
                        // At once, so no other video starts.
                        if disk::is_disk_full(e) {
                            guard.trip(Trip::Full);
                        }
                    })?;
                line(&format!(
                    "{name}: {} candidate frames ({})",
                    ex.found.len(),
                    ex.decoder.as_deref().unwrap_or("decoder not reported")
                ));
                Ok(ex)
            };
            let mut running: Vec<usize> = Vec::new();
            let mut done = 0usize;
            let results = parallel::run_with_lines(
                total,
                workers,
                &work,
                &mut |e| {
                    match e {
                        parallel::Event::Line(_, l) => {
                            report(TaskReport::Line(l));
                            return;
                        }
                        parallel::Event::Started(k) => running.push(k),
                        parallel::Event::Finished(k) => {
                            running.retain(|x| *x != k);
                            done += 1;
                        }
                        parallel::Event::Tick(_) => return,
                    }
                    let reading: Vec<&str> = running
                        .iter()
                        .filter_map(|k| names.get(*k).map(String::as_str))
                        .collect();
                    let mut detail = format!("videos {done}/{total} done");
                    if !reading.is_empty() {
                        detail.push_str("; reading ");
                        detail.push_str(&reading.join(", "));
                    }
                    let pct = u8::try_from(done * 100 / total.max(1)).unwrap_or(100);
                    self.step(report, 4, pct, &detail);
                },
                cancel,
            );
            // In video order: the dedup keeps the first of near duplicates.
            let mut capped: Vec<usize> = Vec::new();
            let mut read: Vec<(usize, Extracted)> = Vec::new();
            for (k, res) in results.into_iter().enumerate() {
                let Some(((i, quota), res)) = todo.get(k).copied().zip(res) else {
                    continue;
                };
                let Some(v) = videos.get(i) else { continue };
                let ex = match res {
                    Ok(ex) => ex,
                    Err(e) => {
                        if e.downcast_ref::<crate::resources::export::Cancelled>()
                            .is_some()
                        {
                            return Err(e);
                        }
                        if disk::is_disk_full(&e) {
                            guard.trip(Trip::Full);
                            return Err(e);
                        }
                        failed.push(format!("{}: not read ({e:#})", file_name(&v.path)));
                        continue;
                    }
                };
                if ex.capped {
                    capped.push(quota);
                }
                read.push((i, ex));
            }
            warnings.extend(failed.iter().cloned());
            // The parts of a segmented Blue Iris recording all carry its start time: each part
            // starts after the ones before it (a capped part's length is still its whole video), those
            // that were skipped too.
            for (i, ex) in &read {
                if let Some(s) = seconds.get_mut(*i) {
                    let last = ex.found.iter().map(|f| f.t).reduce(f64::max);
                    *s = ex.duration.or(last);
                }
            }
            let length_of = |i: usize| seconds.get(i).copied().flatten();
            let parts: Vec<(String, Option<f64>)> = read
                .iter()
                .filter_map(|(i, _)| Some((&videos.get(*i)?.path, length_of(*i))))
                .chain(
                    skipped_videos
                        .iter()
                        .map(|s| (&s.path, s.seconds.or_else(|| length_of(s.of?)))),
                )
                .map(|(p, len)| (p.to_string_lossy().into_owned(), len))
                .collect();
            let lengths: Vec<(&str, Option<f64>)> =
                parts.iter().map(|(p, len)| (p.as_str(), *len)).collect();
            let shifts = source::segment_offsets(&lengths);
            for ((i, ex), shift) in read.into_iter().zip(shifts) {
                let Some(v) = videos.get(i) else { continue };
                let base = Duration::try_from_secs_f64(shift)
                    .ok()
                    .and_then(|d| v.base.checked_add(d))
                    .unwrap_or(v.base);
                let out = self.work.join("frames").join(format!("v{i:04}"));
                for f in ex.found {
                    if f.file.contains(['/', '\\']) || f.file.contains("..") {
                        continue;
                    }
                    cands.push(Candidate {
                        file: out.join(&f.file),
                        origin: v.path.clone(),
                        image_name: file_name(&v.path),
                        camera: v.camera.clone(),
                        base,
                        offset: Some(f.t),
                        kind: v.kind,
                        at: Some(FrameRef {
                            video: i,
                            pts: f.pts,
                            n: f.n,
                            width: f.width,
                            height: f.height,
                            full: f.full,
                        }),
                    });
                }
            }
            warnings.extend(capped_warning(&capped, total, r.max_candidates));
            check(cancel)?;
        }
        for img in used_images {
            cands.push(Candidate {
                file: img.clone(),
                origin: img.clone(),
                image_name: file_name(img),
                camera: source::camera_of(img, r.camera.as_deref()),
                base: base_time(img, zone),
                offset: None,
                kind: "image",
                at: None,
            });
        }
        // A guard only: the budget keeps the candidates within the total.
        if cands.len() > MAX_CANDIDATES_TOTAL {
            warnings.push(format!(
                "{} candidate frames; only the first {MAX_CANDIDATES_TOTAL} are considered",
                cands.len()
            ));
            cands.truncate(MAX_CANDIDATES_TOTAL);
        }
        self.step(report, 4, 100, &format!("{} candidate frames", cands.len()));
        if cands.is_empty() && !skipped_videos.is_empty() {
            return self.nothing_new(license, warnings, &skipped_videos, &failed);
        }
        if cands.is_empty() {
            bail!(
                "no frames to import{}",
                if warnings.is_empty() {
                    String::new()
                } else {
                    format!(": {}", warnings.join("; "))
                }
            );
        }
        check(cancel)?;

        // 5. Analyse: decode, dHash, scene (in parallel); dedup per camera.
        let n = cands.len();
        let threads = parallel::analyse_threads(n);
        self.step(report, 5, 0, &format!("0 of {n} ({threads} threads)"));
        let analyse = |i: usize| -> Result<Analysis> {
            let c = cands
                .get(i)
                .ok_or_else(|| anyhow!("internal: no candidate {i}"))?;
            analyse_file(&c.file)
        };
        let analysed = parallel::map(
            n,
            threads,
            crate::parallel::Spawned::Background,
            &analyse,
            &mut |done| {
                let pct = u8::try_from(done * 100 / n.max(1)).unwrap_or(100);
                self.step(
                    report,
                    5,
                    pct,
                    &format!("{done} of {n} ({threads} threads)"),
                );
            },
            Duration::from_millis(250),
            cancel,
        );
        check(cancel)?;
        let analysed = analysed.ok_or_else(|| anyhow!("internal: the analysis stopped early"))?;
        let mut info: Vec<Option<Analysis>> = Vec::with_capacity(n);
        for (c, a) in cands.iter().zip(analysed) {
            match a {
                Ok(x) => info.push(Some(x)),
                Err(e) => {
                    warnings.push(format!("{}: not decoded ({e:#})", c.file.display()));
                    info.push(None);
                }
            }
        }
        let ok: Vec<usize> = (0..n)
            .filter(|i| info.get(*i).is_some_and(Option::is_some))
            .collect();
        let keys: Vec<(u64, &str, f64)> = ok
            .iter()
            .filter_map(|i| {
                let h = info.get(*i)?.as_ref()?.0;
                let c = cands.get(*i)?;
                let t = write::frame_time(c.base, c.offset)
                    .duration_since(SystemTime::UNIX_EPOCH)
                    .map_or(0.0, |d| d.as_secs_f64());
                Some((h, c.camera.as_str(), t))
            })
            .collect();
        let unique: Vec<usize> = select::dedup(&keys, r.dedup_hamming, f64::from(r.dedup_window_s))
            .into_iter()
            .filter_map(|k| ok.get(k).copied())
            .collect();
        self.step(
            report,
            5,
            100,
            &format!(
                "{} unique of {n} (dHash within {} bits in {} s)",
                unique.len(),
                r.dedup_hamming,
                r.dedup_window_s
            ),
        );
        check(cancel)?;

        // 6. Select.
        let groups: Vec<String> = unique
            .iter()
            .filter_map(|i| {
                info.get(*i)?
                    .as_ref()
                    .map(|x| x.1.scene().as_str().to_string())
            })
            .collect();
        let hashes: Vec<u64> = unique
            .iter()
            .filter_map(|i| info.get(*i)?.as_ref().map(|x| x.0))
            .collect();
        let embeddings = if r.selection == Selection::Siglip && unique.len() > r.frames {
            let embedded = self.embed(&cands, &unique, &script, ctx.runner, report, cancel);
            embeddings_or_dhash(embedded, guard, &mut warnings)?
        } else {
            None
        };
        let group_refs: Vec<&str> = groups.iter().map(String::as_str).collect();
        let picked = select::pick(
            &group_refs,
            &hashes,
            embeddings.as_ref().map(|(e, d)| (e.as_slice(), *d)),
            r.frames,
            r.balance,
        );
        let chosen: Vec<usize> = picked
            .iter()
            .filter_map(|p| unique.get(*p).copied())
            .collect();
        self.step(
            report,
            6,
            100,
            &format!(
                "{} of {} frames ({})",
                chosen.len(),
                unique.len(),
                if embeddings.is_some() {
                    "SigLIP 2 k-center"
                } else {
                    "dHash k-center"
                }
            ),
        );
        check(cancel)?;

        // 7. Write: the kept video frames again at full resolution, then into the dataset.
        self.step(report, 7, 0, &format!("{} frames", chosen.len()));
        if !r.keep_work {
            // The candidates are done with, except the kept ones that are full frames.
            let kept: HashSet<usize> = chosen.iter().copied().collect();
            for (i, c) in cands.iter().enumerate() {
                let keep = c.at.is_some_and(|a| a.full) && kept.contains(&i);
                if c.at.is_some() && !keep {
                    let _ = std::fs::remove_file(&c.file);
                }
            }
        }
        let mut need = disk::Need::default();
        for c in chosen.iter().filter_map(|i| cands.get(*i)) {
            match c.at {
                Some(a) if !a.full => {
                    let b = disk::full_frame_bytes(a.width, a.height);
                    need.work = need.work.saturating_add(b);
                    need.dataset = need.dataset.saturating_add(b);
                }
                _ => {
                    let b = std::fs::metadata(&c.file).map_or(0, |m| m.len());
                    need.dataset = need.dataset.saturating_add(b);
                }
            }
        }
        if let Some(p) = self.folder_problem() {
            bail!("{p}");
        }
        disk::check(need, &self.work, &self.dataset_dir)?;
        let full = self.full_frames(
            ctx.runner,
            scripts.as_ref().map(|p| p.clone().into_os_string()),
            &videos,
            &cands,
            &chosen,
            report,
            guard,
            &mut warnings,
        )?;
        // The frames, and the video each is from.
        let (frames, from): (Vec<write::Frame>, Vec<Option<usize>>) = chosen
            .iter()
            .filter_map(|i| {
                let c = cands.get(*i)?;
                // A downscaled candidate is never written: only its full-resolution frame.
                let (file, (h, stats, w, hh)) = match c.at {
                    Some(a) if !a.full => {
                        let (p, x) = full.get(i)?;
                        (p.clone(), *x)
                    }
                    _ => (c.file.clone(), (*info.get(*i)?)?),
                };
                let frame = write::Frame {
                    file,
                    image_name: c.image_name.clone(),
                    camera: c.camera.clone(),
                    time: write::frame_time(c.base, c.offset),
                    width: w,
                    height: hh,
                    stats,
                    dhash: h,
                    provenance: Provenance {
                        license: license.clone(),
                        ..self.provenance(c, url_info.as_ref())
                    },
                };
                Some((frame, c.at.map(|a| a.video)))
            })
            .unzip();
        let n_write = frames.len();
        self.step(report, 7, 60, &format!("writing {n_write} frames"));
        let full_dir = self.work.join("full");
        // The frames written (`Step::Written`), in order: what imports.jsonl counts (QA-108).
        let mut written_at: Vec<usize> = Vec::new();
        // The frames that were there already (`Step::Already`), with their paths.
        let mut there: Vec<(usize, String)> = Vec::new();
        // The images that could not be read (`Step::Unreadable`).
        let mut unread: Vec<&Path> = Vec::new();
        let written = write::write_frames_with(
            &self.dataset_dir,
            zone,
            &self.id,
            &frames,
            &mut |st| match st {
                write::Step::Before(k) => {
                    if k % 10 == 0 {
                        guard.check_dataset();
                        // 60..100 of the step: `k` frames are behind (written or skipped).
                        let pct = 60 + 40 * k / n_write.max(1);
                        self.step(
                            report,
                            7,
                            u8::try_from(pct.min(99)).unwrap_or(99),
                            &format!("{k} of {n_write} frames written"),
                        );
                    }
                    check(cancel)
                }
                write::Step::Written(k) => {
                    written_at.push(k);
                    if let Some(f) = frames.get(k)
                        && !r.keep_work
                        && f.file.starts_with(&full_dir)
                    {
                        let _ = std::fs::remove_file(&f.file);
                    }
                    Ok(())
                }
                write::Step::Already(k, rel) => {
                    there.push((k, rel));
                    Ok(())
                }
                write::Step::Unreadable(k) => match frames.get(k) {
                    Some(f) if self.root_is_there(&f.file) => {
                        unread.push(&f.file);
                        Ok(())
                    }
                    _ => bail!("the folder of frame {k} is gone"),
                },
            },
        );
        let so_far = match &written {
            Ok((rels, _)) => rels,
            Err(p) => &p.rels,
        };
        there.extend(written_at.iter().copied().zip(so_far.iter().cloned()));
        let wanted = chosen
            .iter()
            .filter_map(|i| cands.get(*i)?.at.map(|a| a.video));
        let finished = finished_videos(&videos, &seconds, wanted, &from, there);
        let attribution = dataset_res.map(|_| catalog::MEVA_ATTRIBUTION.to_string());
        let (rels, skipped, stopped) = match written {
            Ok((rels, skipped)) => (rels, skipped, false),
            // The user's Cancel: the frames written stay, and the outcome says how many, because the
            // record of a cancelled task takes no error. A trip stops the write the same way and is
            // an error below, with its advice.
            Err(p)
                if !p.rels.is_empty()
                    && guard.tripped().is_none()
                    && pyenv::is_cancel(&p.error) =>
            {
                (p.rels, p.skipped, true)
            }
            Err(p) => {
                if !p.rels.is_empty() {
                    let done = self.record_written(
                        &frames,
                        &written_at,
                        &p.rels,
                        &license,
                        attribution,
                        finished,
                    );
                    guard.note(format!(
                        "{} frame(s) were written to {} before it stopped{}{}",
                        p.rels.len(),
                        self.dataset_dir.display(),
                        match done.queued.map(|q| (q.queued(), q.gone_text())) {
                            Some((_, None)) => " (queued for review)".to_string(),
                            Some((n, Some(gone))) => format!(" ({n} queued for review; {gone})"),
                            None => String::new(),
                        },
                        done.problem
                            .map(|(what, e)| {
                                tracing::warn!("import {}: {what} ({e:#})", self.id);
                                format!(", but {what}")
                            })
                            .unwrap_or_default()
                    ));
                    if let Some(again) = self.url_again() {
                        guard.note(again);
                    }
                }
                return Err(p.error);
            }
        };
        let unread_note = unread.first().map(|first| {
            format!(
                "{} frame(s) were not written, because their image is gone or cannot be read (first: \
                 {})",
                unread.len(),
                first.display()
            )
        });
        if let Some(note) = &unread_note {
            if rels.is_empty() && skipped == 0 {
                bail!("{note}");
            }
            warnings.push(note.clone());
        }
        if skipped > 0 {
            warnings.push(format!(
                "{skipped} frame(s) were imported before (same camera, time and picture) and \
                 skipped"
            ));
        }
        let Recorded {
            scenes,
            cameras,
            queued,
            listed,
            problem,
        } = self.record_written(&frames, &written_at, &rels, &license, attribution, finished);
        // A video that is not listed as finished comes in again.
        let again = self
            .url_again()
            .filter(|_| stopped || (!listed && !rels.is_empty()));
        let problem = match problem {
            Some((what, e)) => {
                let text = format!(
                    "{} frame(s) were written to {}, but {what}",
                    rels.len(),
                    self.dataset_dir.display()
                );
                // A cancelled task's record takes no error: its summary says it.
                if !cancel.load(Ordering::SeqCst) || guard.tripped().is_some() {
                    guard.note(text);
                    if let Some(again) = again {
                        guard.note(again);
                    }
                    return Err(e);
                }
                let text = format!("{text} ({e:#})");
                tracing::warn!("import {}: {text}", self.id);
                warnings.push(text.clone());
                format!("; {text}")
            }
            None => String::new(),
        };
        let gone = queued.as_ref().and_then(Queued::gone_text);
        warnings.extend(gone.clone());
        // The work folder goes in `run_guarded`, with the hold on it.
        self.step(report, 7, 100, &format!("{} frames", rels.len()));
        let rep = ImportReport {
            import_id: self.id.clone(),
            source: r.source.describe(),
            license,
            videos: videos.len(),
            images: images.len(),
            candidates: n,
            unique: unique.len(),
            frames: rels.len(),
            scenes,
            cameras,
            selection: if embeddings.is_some() {
                Selection::Siglip.as_str().into()
            } else {
                Selection::Dhash.as_str().into()
            },
            dataset_dir: self.dataset_dir.clone(),
            sample: rels.iter().take(20).cloned().collect(),
            warnings,
            skipped_videos: skipped_videos.iter().map(|s| s.text.clone()).collect(),
            unread: unread.len(),
            cancelled: stopped,
        };
        let summary = format!(
            "{}{} frames from {} ({} candidates, {} unique; {}) in {}{}{}{}{problem}{}{}",
            // (The service's stop comes the same way: the text names no cause.)
            if stopped {
                format!(
                    "stopped after {} of {n_write} frames; ",
                    rep.frames + skipped + rep.unread
                )
            } else {
                String::new()
            },
            rep.frames,
            rep.source,
            rep.candidates,
            rep.unique,
            rep.scenes
                .iter()
                .map(|(k, v)| format!("{v} {k}"))
                .collect::<Vec<_>>()
                .join(", "),
            self.dataset_dir.display(),
            match &queued {
                Some(q) if gone.is_some() => format!("; {} queued for review", q.queued()),
                Some(_) => "; queued for review".to_string(),
                None => String::new(),
            },
            gone.map(|g| format!("; {g}")).unwrap_or_default(),
            unread_note.map(|n| format!("; {n}")).unwrap_or_default(),
            repeats::note(&skipped_videos)
                .map(|n| format!("; {n}"))
                .unwrap_or_default(),
            again.map(|t| format!("; {t}")).unwrap_or_default()
        );
        Ok(TaskOutcome {
            summary,
            result: serde_json::to_value(&rep)?,
        })
    }

    /// What an import of a URL that stopped, or could not be listed, says about the frames it wrote. Those of
    /// a file are known again by their camera and recording time, but a URL has no recording time (its frames
    /// count from the import), so a second import writes them all again.
    fn url_again(&self) -> Option<String> {
        matches!(self.request.source, ImportSource::Url(_)).then(|| {
            format!(
                "before you import this URL again, delete the frames this import wrote (the files with \
                 _imp-{}- in their names), or they come in twice",
                write::tag_of(&self.id)
            )
        })
    }
}

/// The videos the import is done with, for its line in `imports.jsonl`: those of which every kept frame is in
/// the dataset, written now or before. One that lacks a frame (the write stopped, or the frame was not found
/// again at full resolution) is not finished, so it can be imported again. `wanted` is the video of each kept
/// video frame, `from` that of each frame the write got, `there` the frames that are in the dataset, by their
/// index in `from`.
fn finished_videos(
    videos: &[Video],
    seconds: &[Option<f64>],
    wanted: impl Iterator<Item = usize>,
    from: &[Option<usize>],
    there: Vec<(usize, String)>,
) -> Vec<ImportedVideo> {
    let mut lacks: BTreeMap<usize, usize> = BTreeMap::new();
    for i in wanted {
        *lacks.entry(i).or_default() += 1;
    }
    let mut by_video: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for (k, rel) in there {
        if let Some(i) = from.get(k).copied().flatten() {
            by_video.entry(i).or_default().insert(rel);
            if let Some(n) = lacks.get_mut(&i) {
                *n = n.saturating_sub(1);
            }
        }
    }
    by_video
        .into_iter()
        .filter(|(i, _)| lacks.get(i) == Some(&0))
        .filter_map(|(i, frames)| {
            let v = videos.get(i)?;
            Some(ImportedVideo {
                name: v.name.clone(),
                camera: v.camera.clone(),
                print: v.print.clone(),
                site: v.site.clone(),
                seconds: seconds.get(i).copied().flatten(),
                frames: frames.into_iter().collect(),
            })
        })
        .collect()
}

/// What [`ImportJob::record_written`] did with the frames written.
struct Recorded {
    scenes: BTreeMap<String, usize>,
    cameras: Vec<String>,
    /// None when queueing them failed. A frame deleted since it was written is not queued, and is told
    /// ([`Queued::gone_text`]), not an error.
    queued: Option<Queued>,
    /// The import has its line in `imports.jsonl`.
    listed: bool,
    /// The first of the two that failed: what to say of the frames, and the cause.
    problem: Option<(&'static str, anyhow::Error)>,
}

/// Sets its flag when dropped (also when the stages panic).
struct SetOnDrop<'a>(&'a AtomicBool);

impl Drop for SetOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

impl ImportJob {
    /// [`Task::run`] with `guard`: the task's `cancel` is mirrored into the guard's stop flag
    /// (every helper and pool watches that one), a trip or a full disk becomes the actionable
    /// error, and the run's end removes the work folder (unless `keep_work`).
    ///
    /// Until this returns, a storage sweep leaves `work` alone; after a crash it removes it
    /// ([`crate::storage::sweep`]). A kept work folder (`keep_work`) outlives the marker; one that
    /// cannot be removed keeps it, unlocked, for the next sweep ([`Busy::finish_removing`]).
    ///
    /// [`Busy::finish_removing`]: crate::storage::Busy::finish_removing
    fn run_guarded(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
        guard: Guard,
    ) -> Result<TaskOutcome> {
        let busy = crate::storage::Busy::hold(&self.work);
        let finished = AtomicBool::new(false);
        let r = std::thread::scope(|s| {
            s.spawn(|| {
                while !finished.load(Ordering::SeqCst) {
                    if cancel.load(Ordering::Relaxed) {
                        guard.stop.store(true, Ordering::SeqCst);
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
            });
            let _done = SetOnDrop(&finished);
            // Mirrored after every report too, so a cancel seen there counts at the next check.
            self.stages(
                ctx,
                &mut |p| {
                    report(p);
                    if cancel.load(Ordering::Relaxed) {
                        guard.stop.store(true, Ordering::SeqCst);
                    }
                },
                &guard,
            )
        });
        let r = r.map_err(|e| self.explain(e, &guard));
        if !self.request.keep_work {
            busy.finish_removing();
        }
        r
    }

    /// Whether what `file` was read from is still there (the path imported, or the work folder of the
    /// extracted frames): then only the file is gone or cannot be read, else every one after it is too.
    fn root_is_there(&self, file: &Path) -> bool {
        let root = match &self.request.source {
            ImportSource::Path(p) if !file.starts_with(&self.work) => p,
            _ => &self.work,
        };
        root.try_exists().unwrap_or(false)
    }

    /// Why no frame can be written to the dataset folder now: its drive is gone, say. Nothing of an
    /// import makes the folder then.
    fn folder_problem(&self) -> Option<String> {
        dataset_folder_problem(&self.dataset_dir, self.dataset_absent)
    }

    /// The import's error for `e`: the guard's message when it tripped or the disk is full
    /// (with what was written and the work folder's fate), that the dataset folder is gone when it
    /// is (with what was written), else `e`, with what was written before it.
    fn explain(&self, e: anyhow::Error, guard: &Guard) -> anyhow::Error {
        let trip = match guard.tripped() {
            Some(t) => t,
            None if disk::is_disk_full(&e) => Trip::Full,
            None => {
                // A Cancel is no error to explain.
                if guard.stop.load(Ordering::SeqCst) {
                    return e;
                }
                let notes = guard.notes();
                return match self.folder_problem() {
                    Some(p) if !e.to_string().contains(&p) => {
                        let sep = if notes.is_empty() { "" } else { " " };
                        e.context(format!("{p}{sep}{}", notes.join("; ")))
                    }
                    _ if notes.is_empty() => e,
                    _ => e.context(notes.join("; ")),
                };
            }
        };
        let mut m = guard.message(trip);
        for n in guard.notes() {
            m.push_str("; ");
            m.push_str(&n);
        }
        if self.request.keep_work {
            m.push_str(&format!(
                "; the work folder {} was kept (keep work)",
                self.work.display()
            ));
        } else {
            m.push_str("; the work folder was removed");
        }
        tracing::warn!("import {}: {m} ({e:#})", self.id);
        anyhow!(m)
    }
}

impl Task for ImportJob {
    fn id(&self) -> &str {
        &self.id
    }
    fn kind(&self) -> TaskKind {
        TaskKind::Import
    }
    fn title(&self) -> String {
        format!(
            "import of {} ({} frames, {})",
            self.request.source.describe(),
            self.request.frames,
            self.request.selection.as_str()
        )
    }
    fn steps(&self) -> usize {
        STAGES.len()
    }
    fn run(
        &self,
        ctx: TaskContext<'_>,
        report: &mut dyn FnMut(TaskReport<'_>),
        cancel: &AtomicBool,
    ) -> Result<TaskOutcome> {
        let guard = Guard::new(&self.work, &self.dataset_dir);
        let mut out = crate::training::commit::noting(report, |report| {
            self.run_guarded(ctx, report, cancel, guard)
        })?;
        if let Some(fin) = self.finish.as_ref().filter(|f| !f.is_empty())
            && !cancel.load(Ordering::Relaxed)
        {
            let lines = fin.apply(&self.dataset_dir, Some(&self.id), &[], &[]);
            crate::training::finish::append(&mut out, lines);
        }
        Ok(out)
    }
}

/// The frames per scene and the cameras (in first-written order) of the frames of `frames` at
/// the indices `written`. Exact (QA-108): never matched by the text of the written paths, where a
/// skipped `cam1` frame looked written beside a `cam10` frame of the same time.
fn written_tally(
    frames: &[write::Frame],
    written: &[usize],
) -> (BTreeMap<String, usize>, Vec<String>) {
    let mut scenes: BTreeMap<String, usize> = BTreeMap::new();
    let mut cameras: Vec<String> = Vec::new();
    for f in written.iter().filter_map(|&k| frames.get(k)) {
        *scenes
            .entry(f.stats.scene().as_str().to_string())
            .or_default() += 1;
        if !cameras.contains(&f.camera) {
            cameras.push(f.camera.clone());
        }
    }
    (scenes, cameras)
}

#[cfg(test)]
mod tests;
