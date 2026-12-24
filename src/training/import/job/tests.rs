//! The import stage machine over fakes (no network, no Python): the export's [`Fake`] for uv and
//! downloads, plus a fake `import_footage.py` that "extracts" synthetic JPEGs, "downloads" a
//! URL and writes embeddings.

use super::*;
use crate::backend::detect::HardwareInfo;
use crate::config::Config;
use crate::resources::export::fake::{Fake, arg_after};
use crate::resources::export::{Cmd, CommandRunner, Fetcher};
use crate::training::capability::{self, Capability};
use crate::training::import::{ImportRequest, plan_import};
use crate::training::service::{RunState, TrainingService};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct Tmp(PathBuf);

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tmp(tag: &str) -> Tmp {
    let d = std::env::temp_dir().join(format!("bop-import-job-{tag}-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&d).unwrap();
    Tmp(d)
}

/// A synthetic frame: pattern `i` (distinct dHashes), gray (IR) or coloured (day); the size of
/// the fake's candidates.
fn jpeg(i: usize, gray: bool) -> Vec<u8> {
    jpeg_sized(i, gray, 48, 32)
}

/// The fake video's full resolution (its candidates are [`jpeg`]'s 48x32).
const FULL: (u32, u32) = (96, 64);

fn jpeg_sized(i: usize, gray: bool, w: u32, h: u32) -> Vec<u8> {
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            // A different stripe frequency and phase per pattern.
            let f = 1 + (i % 7) as u32;
            let v = (((x * f + y * (i as u32 % 5) + (i as u32) * 13) % 32) * 8) as u8;
            if gray {
                rgb.extend([v, v, v]);
            } else {
                rgb.extend([v, 255 - v, v / 3 + 40]);
            }
        }
    }
    crate::image::encode_jpeg(
        &crate::image::RgbImage {
            width: w,
            height: h,
            rgb,
        },
        92,
    )
    .unwrap()
}

#[derive(Default)]
struct ImportFake {
    inner: Fake,
    /// Frames each extraction writes; the first `gray` of them gray.
    frames: usize,
    gray: usize,
    /// Every frame of a video is the same picture (dedup test).
    duplicates: bool,
    cmds: Mutex<Vec<Cmd>>,
    /// Extractions running now and at most at once.
    active: AtomicUsize,
    peak: AtomicUsize,
    /// How long an extraction of `v<k>.mp4` takes: `(slow - k) * delay_ms` (later videos first).
    delay_ms: u64,
    slow: u64,
    /// An extraction of a video whose path contains this fails.
    fail_on: Option<&'static str>,
    /// Once this many extractions run at once, set the cancel flag (and wait for it).
    cancel_at: usize,
    /// Every extraction reports `capped` (it stopped at its `--max-frames`).
    capped: bool,
    /// Frames (file names) `frames` reports missing.
    missing: Vec<&'static str>,
    /// An extraction of a video whose path contains this fails with a full disk.
    disk_full_on: Option<&'static str>,
    /// Delete the video after extracting it (gone before the second pass).
    delete_video: bool,
    /// Check the cancel flag between frames (a helper the runner kills).
    killable: bool,
    /// Block every extraction until it is cancelled (at most 10 s).
    block: bool,
    /// The video length every extraction reports in its `done` event.
    duration: Option<f64>,
    /// The lists `frames` got.
    lists: Mutex<Vec<serde_json::Value>>,
    /// Each video `v<k>.mp4` has its own pictures (pattern `k * frames + i`), so no frame of one
    /// is a duplicate of another's.
    per_video: bool,
    /// How long `frames` of `v<k>.mp4` takes: `(slow - k) * refetch_delay_ms` (later videos first).
    refetch_delay_ms: u64,
    /// `frames` runs now and at most at once.
    refetch_active: AtomicUsize,
    refetch_peak: AtomicUsize,
    /// `fetch-url` reports its download's progress (half, then all of 3 MB) before `fetched`.
    url_progress: bool,
    /// `embed` fails as PIL does on a truncated JPEG; or, with `embed_cancel`, the user cancels
    /// while it runs.
    embed_fails: bool,
    embed_cancel: bool,
    /// What the `--url-file` of `fetch-url` said, and the file.
    url_files: Mutex<Vec<(PathBuf, serde_json::Value)>>,
    /// The site `fetched` names, when not the default one.
    site: Option<serde_json::Value>,
    /// `fetch-url` fails.
    fetch_fails: bool,
}

/// `k` of a fake video `v<k>.mp4` (0 for any other name).
fn video_number(video: &Path) -> u64 {
    video
        .file_stem()
        .and_then(|s| s.to_str())
        .and_then(|s| s.trim_start_matches('v').parse().ok())
        .unwrap_or(0)
}

impl ImportFake {
    fn new(frames: usize, gray: usize) -> Self {
        Self {
            inner: Fake::new(),
            frames,
            gray,
            ..Default::default()
        }
    }

    /// The fake `import_footage.py extract`.
    fn extract(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
        let video = arg_after(cmd, "--video").unwrap();
        if self.cancel_at > 0 {
            let t = std::time::Instant::now();
            while self.active.load(Ordering::SeqCst) < self.cancel_at
                && t.elapsed() < Duration::from_secs(5)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            cancel.store(true, Ordering::SeqCst);
        }
        if self.delay_ms > 0 {
            let k = video_number(&video);
            std::thread::sleep(Duration::from_millis(
                self.slow.saturating_sub(k) * self.delay_ms,
            ));
        }
        crate::training::pyenv::check(cancel)?;
        if let Some(bad) = self.fail_on
            && video.to_string_lossy().contains(bad)
        {
            on_line("[import_footage] error: cannot open the video");
            bail!("the helper failed (exit 1)");
        }
        if let Some(bad) = self.disk_full_on
            && video.to_string_lossy().contains(bad)
        {
            on_line(
                "[import_footage] error: no space left on device writing f_000003.jpg ([Errno \
                 28] No space left on device)",
            );
            return Err(crate::resources::export::ChildFailed {
                program: "python".into(),
                status: "exit code: 1".into(),
                lines: vec![
                    "[import_footage] error: no space left on device writing f_000003.jpg".into(),
                ],
            }
            .into());
        }
        if self.block {
            let t = std::time::Instant::now();
            while !cancel.load(Ordering::SeqCst) && t.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(1));
            }
            crate::training::pyenv::check(cancel)?;
        }
        let out = arg_after(cmd, "--out").unwrap();
        std::fs::create_dir_all(&out).unwrap();
        assert_eq!(
            arg_after(cmd, "--max-side").unwrap(),
            PathBuf::from(disk::CANDIDATE_MAX_SIDE.to_string())
        );
        on_line(r#"@import {"event":"start","decoder":"hw:videotoolbox"}"#);
        for i in 0..self.frames {
            if self.killable {
                crate::training::pyenv::check(cancel)?;
            }
            let name = format!("f_{i:06}.jpg");
            let pat = self.pattern(&video, i);
            std::fs::write(out.join(&name), jpeg(pat, i < self.gray)).unwrap();
            // The frame's own time (pts) and decode index (n, 25 fps) beside the time from the
            // start; the source is FULL, the stored candidate 48x32.
            on_line(&format!(
                "@import {{\"event\":\"frame\",\"file\":\"{name}\",\"t\":{}.5,\"w\":48,\"h\":32,\
                 \"sw\":{},\"sh\":{},\"pts\":{}.5,\"n\":{},\"full\":false}}",
                i * 10,
                FULL.0,
                FULL.1,
                i * 10 + 100,
                (i * 10 + 100) * 25 + 12
            ));
        }
        if self.delete_video {
            std::fs::remove_file(&video).unwrap();
        }
        on_line("[import_footage] some log line");
        let duration = self
            .duration
            .map_or(String::new(), |d| format!(",\"duration\":{d}"));
        on_line(&format!(
            "@import {{\"event\":\"done\",\"frames\":{},\"capped\":{}{duration}}}",
            self.frames, self.capped
        ));
        Ok(())
    }

    /// The fake `import_footage.py frames`: the listed frames at full resolution, the same
    /// picture as the candidate of that number.
    fn refetch(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str)) {
        let list = arg_after(cmd, "--list").unwrap();
        let out = arg_after(cmd, "--out").unwrap();
        let video = arg_after(cmd, "--video").unwrap();
        if self.refetch_delay_ms > 0 {
            std::thread::sleep(Duration::from_millis(
                self.slow.saturating_sub(video_number(&video)) * self.refetch_delay_ms,
            ));
        }
        let items: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&list).unwrap()).unwrap();
        self.lists.lock().unwrap().push(items.clone());
        std::fs::create_dir_all(&out).unwrap();
        for it in items.as_array().unwrap() {
            let name = it["name"].as_str().unwrap();
            if self.missing.contains(&name) {
                on_line(&format!(
                    "@import {}",
                    serde_json::json!({"event": "missing", "name": name, "reason": "no frame at 1.000 s"})
                ));
                continue;
            }
            let i: usize = name
                .trim_start_matches("f_")
                .trim_end_matches(".jpg")
                .parse()
                .unwrap();
            let pat = self.pattern(&video, i);
            std::fs::write(
                out.join(name),
                jpeg_sized(pat, i < self.gray, FULL.0, FULL.1),
            )
            .unwrap();
            on_line(&format!(
                "@import {}",
                serde_json::json!({"event": "frame", "name": name, "pts": it["pts"], "n": it["n"],
                    "w": FULL.0, "h": FULL.1})
            ));
        }
        on_line(r#"@import {"event":"done"}"#);
    }

    /// The picture of frame `i` of `video` ([`jpeg`]'s pattern).
    fn pattern(&self, video: &Path, i: usize) -> usize {
        if self.duplicates {
            0
        } else if self.per_video {
            usize::try_from(video_number(video)).unwrap() * self.frames + i
        } else {
            i
        }
    }

    fn script_cmds(&self, sub: &str) -> Vec<Cmd> {
        self.cmds
            .lock()
            .unwrap()
            .iter()
            .filter(|c| c.args.iter().any(|a| a == sub))
            .cloned()
            .collect()
    }
}

impl CommandRunner for ImportFake {
    fn run(&self, cmd: &Cmd, on_line: &mut dyn FnMut(&str), cancel: &AtomicBool) -> Result<()> {
        let d = cmd.display();
        if !d.contains("import_footage.py") {
            return self.inner.run(cmd, on_line, cancel);
        }
        self.cmds.lock().unwrap().push(cmd.clone());
        if cmd.args.iter().any(|a| a == "--self-check") {
            on_line(
                r#"@import {"event":"self_check","av":"18.1.0","yt_dlp":"2026.08.19","ffmpeg_license":"LGPL version 3 or later"}"#,
            );
        } else if cmd.args.iter().any(|a| a == "extract") {
            let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.peak.fetch_max(now, Ordering::SeqCst);
            let r = self.extract(cmd, on_line, cancel);
            self.active.fetch_sub(1, Ordering::SeqCst);
            r?;
        } else if cmd.args.iter().any(|a| a == "frames") {
            let now = self.refetch_active.fetch_add(1, Ordering::SeqCst) + 1;
            self.refetch_peak.fetch_max(now, Ordering::SeqCst);
            self.refetch(cmd, on_line);
            self.refetch_active.fetch_sub(1, Ordering::SeqCst);
        } else if cmd.args.iter().any(|a| a == "fetch-url") {
            let out = arg_after(cmd, "--out").unwrap();
            std::fs::create_dir_all(&out).unwrap();
            let f = out.join("video.mp4");
            std::fs::write(&f, b"video").unwrap();
            let url_file = arg_after(cmd, "--url-file").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                let mode = std::fs::metadata(&url_file).unwrap().permissions().mode();
                assert_eq!(mode & 0o777, 0o600, "only the service reads the URL");
            }
            let asked = serde_json::from_slice(&std::fs::read(&url_file).unwrap()).unwrap();
            self.url_files.lock().unwrap().push((url_file, asked));
            if self.fetch_fails {
                anyhow::bail!("exit code: 1");
            }
            if self.url_progress {
                for bytes in [1_500_000, 3_000_000] {
                    on_line(&format!(
                        "@import {{\"event\":\"progress\",\"bytes\":{bytes},\"total\":3000000}}"
                    ));
                }
            }
            let mut ev = serde_json::json!({"event": "fetched", "file": f, "size": 5, "title": "A street",
                "uploader": "someone", "license": "Creative Commons Attribution license (reuse allowed)",
                "webpage_url": "https://example.org/v/1", "extractor": "generic"});
            if let Some(site) = &self.site {
                let o = ev.as_object_mut().unwrap();
                o.extend(site.as_object().unwrap().clone());
            }
            on_line(&format!("@import {ev}"));
        } else if cmd.args.iter().any(|a| a == "embed") {
            if self.embed_cancel {
                cancel.store(true, Ordering::SeqCst);
                crate::training::pyenv::check(cancel)?;
            }
            if self.embed_fails {
                on_line("[import_footage] error: image file is truncated (3 bytes not processed)");
                return Err(crate::resources::export::ChildFailed {
                    program: "python".into(),
                    status: "exit code: 1".into(),
                    lines: vec!["OSError: image file is truncated (3 bytes not processed)".into()],
                }
                .into());
            }
            let list = arg_after(cmd, "--list").unwrap();
            let out = arg_after(cmd, "--out").unwrap();
            let n = std::fs::read_to_string(&list).unwrap().lines().count();
            let mut bytes = Vec::new();
            for i in 0..n {
                // Two tight clusters plus one outlier at the end.
                let v: [f32; 4] = if i + 1 == n {
                    [0.0, 0.0, 0.0, 1.0]
                } else if i % 2 == 0 {
                    [1.0, 0.0, 0.0, 0.0]
                } else {
                    [0.0, 1.0, 0.0, 0.0]
                };
                for x in v {
                    bytes.extend(x.to_le_bytes());
                }
            }
            std::fs::write(&out, bytes).unwrap();
            on_line(&format!(
                "@import {{\"event\":\"progress\",\"done\":{n},\"images\":{n}}}"
            ));
            on_line(&format!(
                "@import {{\"event\":\"done\",\"images\":{n},\"dim\":4}}"
            ));
        }
        Ok(())
    }
}

impl Fetcher for ImportFake {
    fn fetch(
        &self,
        res: &'static Resource,
        dir: &Path,
        progress: &mut dyn FnMut(u64, u64),
        cancel: &AtomicBool,
    ) -> Result<()> {
        self.inner.fetch(res, dir, progress, cancel)
    }
}

fn host() -> Capability {
    // The host's platform: a job finds the training environment of the OS it runs on.
    capability::host_for_tests()
}

fn config(root: &Path) -> Config {
    Config {
        download_dir: Some(root.to_path_buf()),
        allow_large_downloads: true,
        ..Config::default()
    }
}

fn run(job: &ImportJob, fake: &ImportFake) -> (Result<TaskOutcome>, Vec<String>) {
    let cancel = AtomicBool::new(false);
    let mut stages = Vec::new();
    let r = job.run(
        TaskContext {
            runner: fake,
            fetcher: fake,
        },
        &mut |p| {
            if let TaskReport::Stage { stage, .. } = p
                && stages.last().is_none_or(|s: &String| s != stage)
            {
                stages.push(stage.to_string());
            }
        },
        &cancel,
    );
    (r, stages)
}

/// [`run`], with every report as a line of text: `stage <step>/<steps> <percent>% (<step
/// percent>%) <stage>: <detail>` or `line <text>`.
fn run_reports(job: &ImportJob, fake: &ImportFake) -> (Result<TaskOutcome>, Vec<String>) {
    let cancel = AtomicBool::new(false);
    let mut reports = Vec::new();
    let r = job.run(
        TaskContext {
            runner: fake,
            fetcher: fake,
        },
        &mut |p| {
            reports.push(match p {
                TaskReport::Stage {
                    stage,
                    step,
                    steps,
                    percent,
                    step_percent,
                    detail,
                } => format!("stage {step}/{steps} {percent}% ({step_percent}%) {stage}: {detail}"),
                TaskReport::Line(l) => format!("line {l}"),
            });
        },
        &cancel,
    );
    (r, reports)
}

/// The process-wide zone set to `zone` while held, under `clock::TEST_LOCK`; the old one is put
/// back on drop (a failed assertion included).
struct ZoneSet {
    old: crate::clock::Zone,
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl ZoneSet {
    fn new(zone: &str) -> Self {
        let lock = crate::clock::TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let old = crate::clock::set(zone.parse().unwrap());
        Self { old, _lock: lock }
    }
}

impl Drop for ZoneSet {
    fn drop(&mut self) {
        crate::clock::set(self.old);
    }
}

fn records(dir: &Path) -> Vec<crate::collect::Record> {
    crate::collect::labels::queue::candidates(
        dir,
        crate::collect::labels::queue::QueueSource::Queue,
    )
    .iter()
    .map(|c| {
        crate::collect::labels::Frame::resolve(dir, &c.rel)
            .unwrap()
            .record()
            .unwrap()
    })
    .collect()
}

#[test]
fn a_folder_import_extracts_dedups_selects_and_writes_reviewable_frames() {
    // Blue Iris names are wall time in the configured zone, and so are the frames' names.
    let _zone = ZoneSet::new("-07:00");
    let t = tmp("folder");
    let root = &t.0;
    let clips = root.join("BlueIris");
    std::fs::create_dir_all(clips.join("Alerts")).unwrap();
    std::fs::write(clips.join("Driveway.20240315_083012.mp4"), b"v").unwrap();
    std::fs::write(clips.join("Driveway.20240315_090000.bvr"), b"v").unwrap();
    std::fs::write(
        clips.join("Alerts/Porch.20240316_220000.123.jpg"),
        jpeg(3, true),
    )
    .unwrap();
    let cfg = config(root);
    let mut req = ImportRequest::new(ImportSource::Path(clips.clone()));
    req.license_confirmed = true;
    req.frames = 4;
    let job = plan_import(&cfg, req, &host()).unwrap();
    let fake = ImportFake::new(8, 3);
    let (r, stages) = run(&job, &fake);
    let out = r.unwrap();
    assert_eq!(stages, STAGES.map(String::from).to_vec());
    let rep: serde_json::Value = out.result;
    assert_eq!(rep["videos"], 1);
    assert_eq!(rep["images"], 1);
    assert_eq!(rep["candidates"], 9);
    assert_eq!(rep["frames"], 4);
    assert_eq!(rep["selection"], "siglip");
    assert!(
        rep["warnings"][0].as_str().unwrap().contains(".bvr"),
        "{rep}"
    );
    // The select expression and the frame cap went to the extraction.
    let ex = fake.script_cmds("extract");
    assert_eq!(ex.len(), 1);
    assert!(
        arg_after(&ex[0], "--select")
            .unwrap()
            .to_string_lossy()
            .contains("gt(scene,0.01)")
    );
    assert_eq!(fake.script_cmds("embed").len(), 1);
    // Frames in the dataset, queued for review, with provenance.
    let dir = root.join("dataset");
    let recs = records(&dir);
    assert_eq!(recs.len(), 4);
    for rec in &recs {
        assert_eq!(
            rec.source.as_deref(),
            Some(format!("import:{}", job.id).as_str())
        );
        let p = rec.provenance.as_ref().unwrap();
        assert_eq!(p.license, "own footage");
        assert!(p.license_confirmed && p.confirmed_at.is_some());
        assert!(rec.predictions.is_empty());
    }
    // Both scenes are represented (balanced), cameras from the Blue Iris names.
    let scenes: std::collections::BTreeSet<&str> = recs.iter().map(|r| r.scene.as_str()).collect();
    assert!(
        scenes.contains("ir") && scenes.contains("day"),
        "{scenes:?}"
    );
    let cams: std::collections::BTreeSet<&str> = recs.iter().map(|r| r.camera.as_str()).collect();
    assert!(
        cams.iter().all(|c| *c == "driveway" || *c == "porch"),
        "{cams:?}"
    );
    let video_frame = recs
        .iter()
        .find(|r| r.camera == "driveway")
        .expect("a video frame");
    let p = video_frame.provenance.as_ref().unwrap();
    assert!(p.time_offset_s.unwrap() >= 0.5);
    // 08:30:12 at -07:00, stored UTC; the stem names the wall time with its offset.
    assert!(
        video_frame.timestamp.starts_with("2024-03-15T15:30:"),
        "{}",
        video_frame.timestamp
    );
    assert!(
        video_frame.id.starts_with("20240315T0830") && video_frame.id.contains("-0700_imp-"),
        "{}",
        video_frame.id
    );
    // The alert image, when the selection kept it.
    if let Some(porch) = recs.iter().find(|r| r.camera == "porch") {
        assert!(
            porch.id.starts_with("20240316T220000000-0700_imp-"),
            "{}",
            porch.id
        );
        assert_eq!(porch.timestamp, "2024-03-17T05:00:00.000Z");
    }
    let imports = write::read_imports(&dir);
    assert_eq!(imports.len(), 1);
    assert_eq!(imports[0].frames, 4);
    // The work folder is gone.
    assert!(!job.work.exists());
}

#[test]
fn duplicates_are_dropped_and_dhash_selection_runs_without_embeddings() {
    let t = tmp("dup");
    let root = &t.0;
    std::fs::write(root.join("clip.mp4"), b"v").unwrap();
    let mut req = ImportRequest::new(ImportSource::Path(root.join("clip.mp4")));
    req.license = Some("CC BY 4.0".into());
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    // Any time apart (the fake's frames are 10 s apart, the default window).
    req.dedup_window_s = 0.0;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(6, 0);
    fake.duplicates = true;
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["candidates"], 6);
    assert_eq!(rep["unique"], 1, "{rep}");
    assert_eq!(rep["frames"], 1);
    assert_eq!(rep["selection"], "dhash");
    assert!(fake.script_cmds("embed").is_empty());
    assert_eq!(
        records(&root.join("dataset"))[0]
            .provenance
            .as_ref()
            .unwrap()
            .license,
        "CC BY 4.0"
    );
}

/// Audit 2026-11 (QA-263): the SigLIP 2 embedder failing on one image (PIL refuses a truncated
/// alert JPEG the Rust decoder reads) falls back to the dHash selection with a warning: the frames
/// are still written. A Cancel while it runs still cancels the import.
#[test]
fn a_failed_embedding_falls_back_to_dhash_and_a_cancel_still_cancels() {
    let t = tmp("embed-fails");
    let root = &t.0;
    std::fs::write(root.join("clip.mp4"), b"v").unwrap();
    let mut req = ImportRequest::new(ImportSource::Path(root.join("clip.mp4")));
    req.license_confirmed = true;
    req.frames = 3;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(8, 3);
    fake.embed_fails = true;
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(fake.script_cmds("embed").len(), 1, "SigLIP 2 was tried");
    assert_eq!(rep["selection"], "dhash", "{rep}");
    assert_eq!(rep["frames"], 3, "{rep}");
    assert_eq!(records(&root.join("dataset")).len(), 3);
    let warned = rep["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(serde_json::Value::as_str)
        .find(|w| w.starts_with("the SigLIP 2 embeddings could not be computed ("))
        .unwrap_or_else(|| panic!("no warning: {rep}"));
    assert!(
        warned.ends_with("; a damaged image?), so the frames were picked by dHash instead"),
        "{warned}"
    );

    let t = tmp("embed-cancel");
    let root = &t.0;
    std::fs::write(root.join("clip.mp4"), b"v").unwrap();
    let mut req = ImportRequest::new(ImportSource::Path(root.join("clip.mp4")));
    req.license_confirmed = true;
    req.frames = 3;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(8, 3);
    fake.embed_cancel = true;
    let (r, _) = run(&job, &fake);
    let e = r.unwrap_err();
    assert!(crate::training::pyenv::is_cancel(&e), "{e:#}");
    assert!(records(&root.join("dataset")).is_empty());
}

#[test]
fn an_image_folder_with_dhash_selection_needs_no_python() {
    let t = tmp("images");
    let root = &t.0;
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    for i in 0..5 {
        std::fs::write(
            root.join(format!("snaps/Gate.2024010{i}_120000.jpg")),
            jpeg(i, i % 2 == 0),
        )
        .unwrap();
    }
    let mut req = ImportRequest::new(ImportSource::Path(root.join("snaps")));
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    req.frames = 3;
    let mut cfg = config(root);
    cfg.allow_large_downloads = false;
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let job = plan_import(&cfg, req, &none).unwrap();
    let fake = ImportFake::new(0, 0);
    let (r, _) = run(&job, &fake);
    assert_eq!(r.unwrap().result["frames"], 3);
    assert_eq!(fake.inner.runs.load(Ordering::SeqCst), 0, "no process ran");
    assert!(
        fake.inner.fetched.lock().unwrap().is_empty(),
        "nothing downloaded"
    );
    let recs = records(&root.join("dataset"));
    assert!(recs.iter().all(|r| r.camera == "gate"));
    assert!(
        recs.iter()
            .all(|r| r.provenance.as_ref().unwrap().kind == "image")
    );
}

/// The SigLIP 2 selection loads a model (4.6 GB + 1 GB spare): on this box's memory (5 GB free, no
/// growth on C:) it is refused before any process; the dHash selection loads none and is not
/// checked.
#[test]
fn a_siglip_import_short_of_commit_is_refused_before_any_process() {
    use crate::training::commit::tests::this_box;
    let t = tmp("commit");
    let root = &t.0;
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    for i in 0..5 {
        std::fs::write(
            root.join(format!("snaps/Gate.2024010{i}_120000.jpg")),
            jpeg(i, false),
        )
        .unwrap();
    }
    let cfg = config(root);
    let mut req = ImportRequest::new(ImportSource::Path(root.join("snaps")));
    req.license_confirmed = true;
    req.selection = Selection::Siglip;
    req.frames = 3;
    let mut job = plan_import(&cfg, req.clone(), &host()).unwrap();
    job.headroom = || Some(this_box());
    let fake = ImportFake::new(0, 0);
    let (r, _) = run(&job, &fake);
    let e = r.unwrap_err().to_string();
    assert!(
        e.starts_with(
            "this import's SigLIP 2 selection needs about 5.6 GB of memory commit (PyTorch and \
             SigLIP 2 4.6 GB, 1.0 GB kept spare); 5.0 GB is free"
        ),
        "{e}"
    );
    assert!(
        e.contains("or use the dHash selection (--select dhash), which loads no model, then"),
        "{e}"
    );
    assert_eq!(fake.inner.runs.load(Ordering::SeqCst), 0, "no process ran");
    assert!(fake.cmds.lock().unwrap().is_empty());
    assert!(records(&root.join("dataset")).is_empty());
    // dHash: no model, no check.
    req.selection = Selection::Dhash;
    let mut job = plan_import(&cfg, req, &host()).unwrap();
    job.headroom = || Some(this_box());
    let (r, _) = run(&job, &ImportFake::new(0, 0));
    assert_eq!(r.unwrap().result["frames"], 3);
}

#[test]
fn a_url_import_records_the_site_and_the_confirmed_licence() {
    let t = tmp("url");
    let root = &t.0;
    let mut req = ImportRequest::new(ImportSource::Url("https://www.example.org/v/1".into()));
    req.license = Some("CC BY 4.0".into());
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    req.frames = 2;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let fake = ImportFake::new(4, 0);
    let (r, _) = run(&job, &fake);
    let out = r.unwrap();
    assert_eq!(out.result["frames"], 2);
    assert!(
        out.result["warnings"][0]
            .as_str()
            .unwrap()
            .contains("the site reports the licence"),
        "{}",
        out.result
    );
    let rec = &records(&root.join("dataset"))[0];
    let p = rec.provenance.as_ref().unwrap();
    assert_eq!(p.kind, "url");
    assert_eq!(p.url.as_deref(), Some("https://www.example.org/v/1"));
    assert_eq!(p.site.as_ref().unwrap()["title"], "A street");
    assert_eq!(p.license, "CC BY 4.0");
    assert!(p.path.is_none());
    assert_eq!(rec.camera, "example_org");
    let fetch = fake.script_cmds("fetch-url");
    assert_eq!(fetch.len(), 1);
    assert!(fetch[0].display().contains("--max-height 1080"));
}

/// Every file under `dir` that holds `text`.
fn files_with(dir: &Path, text: &str) -> Vec<PathBuf> {
    let mut hits = Vec::new();
    for e in std::fs::read_dir(dir).unwrap().flatten() {
        let p = e.path();
        if p.is_dir() {
            hits.extend(files_with(&p, text));
        } else if String::from_utf8_lossy(&std::fs::read(&p).unwrap()).contains(text) {
            hits.push(p);
        }
    }
    hits
}

/// A signed URL reaches the helper in a private file, removed after the download, and nothing
/// else: no argument, report, result, title or file of the import names its query.
#[test]
fn a_url_imports_query_stays_out_of_arguments_reports_and_records() {
    let t = tmp("url-secret");
    let root = &t.0;
    let url = "https://cdn.example.org/v/1.mp4?sig=s3cr3t&e=9#s3cr3t";
    let shown = "https://cdn.example.org/v/1.mp4";
    let request = || {
        let mut req = ImportRequest::new(ImportSource::Url(url.into()));
        req.license = Some("CC BY 4.0".into());
        req.license_confirmed = true;
        req.selection = Selection::Dhash;
        req.frames = 2;
        req.keep_work = true;
        req
    };
    let job = plan_import(&config(root), request(), &host()).unwrap();
    assert!(job.title().contains(shown), "{}", job.title());
    let fake = ImportFake {
        site: Some(serde_json::json!({"webpage_url": url, "id": "1.mp4?sig=s3cr3t&e=9#s3cr3t"})),
        ..ImportFake::new(4, 0)
    };
    let (r, reports) = run_reports(&job, &fake);
    let out = r.unwrap();
    let (file, asked) = fake.url_files.lock().unwrap()[0].clone();
    assert_eq!(asked, serde_json::json!({"url": url, "shown": shown}));
    assert!(file.starts_with(&job.work) && job.work.is_dir());
    assert!(
        !file.exists(),
        "the URL's file is removed after the download"
    );
    let said = format!(
        "{}{}{}{reports:?}{:?}",
        job.title(),
        out.summary,
        out.result,
        fake.cmds.lock().unwrap()
    );
    assert!(!said.contains("s3cr3t"), "{said}");
    let rec = &records(&root.join("dataset"))[0];
    let p = rec.provenance.as_ref().unwrap();
    assert_eq!(p.url.as_deref(), Some(shown));
    assert_eq!(p.site.as_ref().unwrap()["webpage_url"], shown);
    assert_eq!(p.site.as_ref().unwrap()["id"], "1.mp4");
    assert_eq!(files_with(root, "s3cr3t"), Vec::<PathBuf>::new());

    // Also when the download fails.
    let job = plan_import(&config(root), request(), &host()).unwrap();
    let fake = ImportFake {
        fetch_fails: true,
        ..ImportFake::new(4, 0)
    };
    let (r, reports) = run_reports(&job, &fake);
    let e = format!("{:#}", r.unwrap_err());
    assert!(!format!("{e}{reports:?}").contains("s3cr3t"), "{e}");
    assert_eq!(files_with(root, "s3cr3t"), Vec::<PathBuf>::new());
}

/// Audit 2026-11 phase 9 (Q:training-jobs-9), pinned before the self-check, URL download and
/// embedding blocks moved out of `stages`: what a URL import with the SigLIP 2 selection reports
/// from the self-check to the end of the selection, byte for byte.
#[test]
fn a_url_import_reports_its_self_check_download_and_embeddings_as_before() {
    let t = tmp("url-reports");
    let root = &t.0;
    let mut req = ImportRequest::new(ImportSource::Url("https://www.example.org/v/1".into()));
    req.license = Some("CC BY 4.0".into());
    req.license_confirmed = true;
    req.selection = Selection::Siglip;
    req.frames = 2;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let fake = ImportFake {
        url_progress: true,
        ..ImportFake::new(4, 0)
    };
    let (r, reports) = run_reports(&job, &fake);
    let out = r.unwrap();
    assert_eq!(out.result["frames"], 2);
    assert_eq!(fake.script_cmds("embed").len(), 1);
    let from = reports
        .iter()
        .position(|l| l.ends_with("checking PyAV and yt-dlp"))
        .unwrap();
    let to = reports
        .iter()
        .position(|l| l.starts_with("stage 7/"))
        .unwrap();
    let shown: Vec<&str> = reports[from..to]
        .iter()
        .map(String::as_str)
        .filter(|l| !l.starts_with("stage 4/") && !l.starts_with("stage 5/"))
        .filter(|l| !l.starts_with("line v") && !l.starts_with("line video.mp4"))
        .collect();
    assert_eq!(job.request.hwaccel.as_str(), "auto");
    let expected = [
        "stage 2/7 27% (95%) setting up the training environment: checking PyAV and yt-dlp",
        "line PyAV 18.1.0 (FFmpeg LGPL version 3 or later), yt-dlp 2026.08.19; hardware \
         decoders: none; video decoding: auto",
        "stage 3/7 28% (0%) downloading: SigLIP 2 base (patch 16, 224 px)",
        "stage 3/7 35% (49%) downloading: SigLIP 2 base (patch 16, 224 px) 769 of 1539 MB",
        "stage 3/7 35% (50%) downloading: downloading the video with yt-dlp",
        "stage 3/7 39% (74%) downloading: downloading the video with yt-dlp: 1 of 3 MB",
        "stage 3/7 42% (99%) downloading: downloading the video with yt-dlp: 3 of 3 MB",
        "stage 3/7 42% (100%) downloading: done",
        "stage 6/7 71% (0%) selecting frames: SigLIP 2 embeddings",
        "stage 6/7 84% (90%) selecting frames: SigLIP 2 embeddings 4 of 4",
        "stage 6/7 85% (100%) selecting frames: 2 of 4 frames (SigLIP 2 k-center)",
    ];
    assert_eq!(shown, expected, "{shown:#?}");
}

#[test]
fn the_self_check_line_names_the_versions_and_the_hardware_decoders() {
    let ev = serde_json::json!({"event": "self_check", "av": "18.1.0", "yt_dlp": "2026.08.19",
        "ffmpeg_license": "LGPL version 3 or later", "hwdevices": ["videotoolbox", 7, "cuda"]});
    assert_eq!(
        self_check_line(&ev, "auto"),
        "PyAV 18.1.0 (FFmpeg LGPL version 3 or later), yt-dlp 2026.08.19; hardware decoders: \
         videotoolbox, cuda; video decoding: auto"
    );
    assert_eq!(
        self_check_line(&serde_json::json!({"event": "self_check", "av": 18}), "off"),
        "PyAV ? (FFmpeg ?), yt-dlp ?; hardware decoders: none; video decoding: off"
    );
}

#[test]
fn the_site_info_leaves_out_the_event_and_file_and_warns_on_another_licence() {
    let ev = serde_json::json!({"event": "fetched", "file": "/w/download/v.mp4", "title": "A",
        "license": "Creative Commons Attribution license (reuse allowed)"});
    let (site, warning) = site_info(&ev, "", "CC BY 4.0");
    assert_eq!(
        site,
        serde_json::json!({"title": "A",
            "license": "Creative Commons Attribution license (reuse allowed)"})
    );
    assert_eq!(
        warning.as_deref(),
        Some(
            "the site reports the licence \"Creative Commons Attribution license (reuse \
             allowed)\"; you confirmed \"CC BY 4.0\" (both are in the provenance)"
        )
    );
    // The same licence, either inside the other (case aside), none or an empty one: no warning.
    for (reported, confirmed) in [
        ("CC BY 4.0", "cc by 4.0"),
        ("CC BY 4.0 International", "CC BY 4.0"),
        ("cc by", "CC BY 4.0"),
        ("", "CC BY 4.0"),
    ] {
        let ev = serde_json::json!({"event": "fetched", "license": reported});
        assert_eq!(
            site_info(&ev, "", confirmed).1,
            None,
            "{reported} / {confirmed}"
        );
    }
    let (site, warning) = site_info(&serde_json::json!({"event": "fetched"}), "", "CC BY 4.0");
    assert_eq!((site, warning), (serde_json::json!({}), None));
}

/// A site yt-dlp knows keeps its name, the video's ID and the page URL, which the licence belongs
/// to; a file or page it does not know (or does not name) loses the query.
#[test]
fn the_site_info_keeps_a_known_sites_page_and_drops_other_queries() {
    let page = "https://archive.example/details/x?item=7";
    let ev = |extractor: Option<&str>| {
        serde_json::json!({"event": "fetched", "extractor": extractor, "id": "x?item=7",
            "webpage_url": page})
    };
    let known = site_info(&ev(Some("archive.org")), "https://other.example/x", "CC0").0;
    assert_eq!(known["extractor"], "archive.org");
    assert_eq!(known["id"], "x?item=7");
    assert_eq!(known["webpage_url"], page);
    // Many sites report no page of their own: yt-dlp gives the URL that was asked for.
    for asked in [page.to_string(), format!("{page}#t=3")] {
        let site = site_info(&ev(Some("archive.org")), &asked, "CC0").0;
        assert_eq!(site["webpage_url"], "https://archive.example/details/x");
    }
    for other in [Some("generic"), Some("Generic"), Some(""), None] {
        let site = site_info(&ev(other), "https://other.example/x", "CC0").0;
        assert_eq!(site["id"], "x");
        assert_eq!(site["webpage_url"], "https://archive.example/details/x");
    }
}

#[test]
fn pinned_footage_is_downloaded_and_attributed() {
    let t = tmp("meva");
    let root = &t.0;
    let mut req = ImportRequest::new(ImportSource::Dataset("meva-sample".into()));
    req.selection = Selection::Dhash;
    req.frames = 5;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let fake = ImportFake::new(2, 1);
    let (r, _) = run(&job, &fake);
    let out = r.unwrap();
    assert_eq!(out.result["license"], catalog::MEVA_LICENSE);
    assert_eq!(out.result["videos"], 6);
    assert!(
        fake.inner
            .fetched
            .lock()
            .unwrap()
            .contains(&"import-data:meva-sample".to_string())
    );
    let recs = records(&root.join("dataset"));
    assert_eq!(recs.len(), 5);
    let p = recs[0].provenance.as_ref().unwrap();
    assert_eq!(p.kind, "dataset");
    assert_eq!(p.dataset.as_deref(), Some("import-data:meva-sample"));
    assert!(p.attribution.as_deref().unwrap().contains("CC BY 4.0"));
    assert!(
        !p.license_confirmed,
        "nothing to confirm for pinned footage"
    );
    assert!(recs.iter().all(|r| r.camera.starts_with("meva-")));
}

#[test]
fn imports_run_on_the_training_queue_and_can_be_cancelled_while_queued() {
    let t = tmp("queue");
    let root = &t.0;
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    for i in 0..3 {
        std::fs::write(root.join(format!("snaps/s{i}.jpg")), jpeg(i, false)).unwrap();
    }
    let mut req = ImportRequest::new(ImportSource::Path(root.join("snaps")));
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    let cfg = config(root);
    let fake = Arc::new(ImportFake::new(0, 0));
    let svc = TrainingService::start(
        fake.clone(),
        fake.clone(),
        Arc::new(crate::training::job::NoHooks),
        Some(root.join("training/runs.json")),
    );
    let j1 = plan_import(&cfg, req.clone(), &host()).unwrap();
    let id = svc.enqueue_task(Box::new(j1)).unwrap();
    let rec = svc.wait_task(&id, Duration::from_secs(30)).unwrap();
    assert_eq!(rec.state, RunState::Done, "{}", rec.describe());
    assert!(
        rec.summary.as_deref().unwrap().contains("3 frames"),
        "{rec:?}"
    );
    assert_eq!(rec.steps, STAGES.len());
    // Saved beside runs.json.
    let saved = crate::training::task::load_records(&root.join("training/tasks.json"));
    assert_eq!(saved.len(), 1);
    assert!(svc.remove(&id).is_ok());
    assert!(svc.tasks().is_empty());
    svc.shutdown();
}

/// `n` empty video files `v0.mp4`.. in `dir` (one camera: `import`).
fn videos(dir: &Path, n: usize) {
    std::fs::create_dir_all(dir).unwrap();
    for k in 0..n {
        std::fs::write(dir.join(format!("v{k}.mp4")), b"v").unwrap();
    }
}

fn path_request(p: PathBuf) -> ImportRequest {
    let mut req = ImportRequest::new(ImportSource::Path(p));
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    req
}

#[test]
fn videos_are_extracted_in_parallel_and_reassembled_in_video_order() {
    let t = tmp("parallel");
    let root = &t.0;
    videos(&root.join("clips"), 6);
    let mut req = path_request(root.join("clips"));
    req.workers = 3;
    let job = plan_import(&config(root), req, &host()).unwrap();
    // Every video has the same two pictures at the same times: duplicates across videos, and
    // the dedup keeps the first video's. v0 is the slowest, so it finishes last.
    let mut fake = ImportFake::new(2, 0);
    fake.delay_ms = 25;
    fake.slow = 6;
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    let peak = fake.peak.load(Ordering::SeqCst);
    assert!(peak > 1 && peak <= 3, "peak {peak}");
    assert_eq!(rep["videos"], 6);
    assert_eq!(rep["candidates"], 12);
    assert_eq!(rep["unique"], 2, "{rep}");
    let recs = records(&root.join("dataset"));
    assert_eq!(recs.len(), 2);
    for rec in &recs {
        let p = rec.provenance.as_ref().unwrap().path.clone().unwrap();
        assert!(
            p.ends_with("v0.mp4"),
            "the first video's frames are kept: {p}"
        );
    }
    // Each video got its quota and the decoder choice.
    let ex = fake.script_cmds("extract");
    assert_eq!(ex.len(), 6);
    for c in &ex {
        assert_eq!(arg_after(c, "--max-frames").unwrap(), PathBuf::from("1500"));
        assert_eq!(arg_after(c, "--hwaccel").unwrap(), PathBuf::from("auto"));
    }
}

#[test]
fn the_parts_of_a_segmented_blue_iris_recording_are_not_duplicates_of_each_other() {
    // The names' wall time read as UTC, so the stored times below are the names' own.
    let _zone = ZoneSet::new("utc");
    let t = tmp("segments");
    let root = &t.0;
    let clips = root.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    // Six one-minute parts of one recording, all named after its start time (as Blue Iris
    // exports them), each with the same two pictures of a fixed camera.
    for k in 1..=6 {
        std::fs::write(clips.join(format!("Back.20261010_160000_{k}.mp4")), b"v").unwrap();
    }
    let job = plan_import(&config(root), path_request(clips), &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.duration = Some(60.0);
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["candidates"], 12);
    assert_eq!(
        rep["unique"], 12,
        "a minute apart, nothing is a duplicate: {rep}"
    );
    let recs = records(&root.join("dataset"));
    assert_eq!(recs.len(), 12);
    // Part k starts (k - 1) minutes after 16:00:00; its frames are 0.5 s and 10.5 s in.
    let mut stamps: Vec<(String, String)> = recs
        .iter()
        .map(|rec| {
            let p = rec.provenance.as_ref().unwrap().path.clone().unwrap();
            let part = p
                .rsplit('_')
                .next()
                .unwrap()
                .trim_end_matches(".mp4")
                .to_string();
            (part, rec.timestamp.clone())
        })
        .collect();
    stamps.sort();
    for (part, ts) in &stamps {
        let k: u32 = part.parse().unwrap();
        let minute = format!("2026-10-10T16:{:02}:", k - 1);
        assert!(ts.starts_with(&minute), "part {part}: {ts}");
    }
}

#[test]
fn each_video_gets_its_share_of_the_budget_as_max_frames() {
    let t = tmp("quota");
    let root = &t.0;
    let clips = root.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    for f in [
        "Drive.20240101_010101.mp4",
        "Porch.20240101_010101.mp4",
        "Porch.20240101_020202.mp4",
        "Porch.20240101_030303.mp4",
    ] {
        std::fs::write(clips.join(f), b"v").unwrap();
    }
    for i in 0..2 {
        std::fs::write(
            clips.join(format!("Gate.2024010{i}_120000.jpg")),
            jpeg(i, false),
        )
        .unwrap();
    }
    let mut req = path_request(clips.clone());
    req.max_candidates = MAX_CANDIDATES_TOTAL;
    req.hwaccel = super::super::HwAccel::Off;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let fake = ImportFake::new(1, 0);
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["images"], 2);
    // Drive, Porch and the images share 20 000 fairly: the images take their 2, the two
    // cameras 9 999 each, Porch's split by its three videos.
    let quota = |name: &str| -> String {
        let c = fake
            .script_cmds("extract")
            .into_iter()
            .find(|c| arg_after(c, "--video").unwrap().ends_with(name))
            .unwrap();
        assert_eq!(arg_after(&c, "--hwaccel").unwrap(), PathBuf::from("off"));
        arg_after(&c, "--max-frames")
            .unwrap()
            .to_string_lossy()
            .into_owned()
    };
    assert_eq!(quota("Drive.20240101_010101.mp4"), "9999");
    for f in [
        "Porch.20240101_010101.mp4",
        "Porch.20240101_020202.mp4",
        "Porch.20240101_030303.mp4",
    ] {
        assert_eq!(quota(f), "3333");
    }
    assert_eq!(
        rep["candidates"],
        4 + 2,
        "one frame per video and the images"
    );
}

#[test]
fn a_video_that_fails_is_a_warning() {
    let t = tmp("fail");
    let root = &t.0;
    videos(&root.join("clips"), 2);
    std::fs::write(root.join("clips/bad.mp4"), b"v").unwrap();
    let mut req = path_request(root.join("clips"));
    req.workers = 2;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.fail_on = Some("bad.mp4");
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["candidates"], 4, "{rep}");
    let w: Vec<&str> = rep["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    assert!(
        w.iter().any(|w| w.starts_with("bad.mp4: not read")),
        "{w:?}"
    );
}

#[test]
fn videos_stopped_at_their_share_are_one_warning() {
    let t = tmp("capped");
    let root = &t.0;
    videos(&root.join("clips"), 3);
    let mut req = path_request(root.join("clips"));
    req.workers = 2;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.capped = true;
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    let w: Vec<&str> = rep["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(serde_json::Value::as_str)
        .collect();
    let stopped: Vec<&&str> = w.iter().filter(|w| w.contains("stopped at")).collect();
    assert_eq!(stopped.len(), 1, "{w:?}");
    assert!(
        stopped[0].starts_with("3 of 3 videos stopped at their share (1,500 frames each)"),
        "{w:?}"
    );
}

#[test]
fn the_capped_warning_names_counts_and_the_quota_range() {
    assert_eq!(capped_warning(&[], 5, 1500), None);
    let one = capped_warning(&[9999], 1, 1500).unwrap();
    assert!(
        one.starts_with(
            "1 of 1 video stopped at their share (9,999 frames each); the rest of that video"
        ),
        "{one}"
    );
    let range = capped_warning(&[3333, 9999, 3333], 40, 10_000).unwrap();
    assert!(
        range.starts_with(
            "3 of 40 videos stopped at their share (3,333-9,999 frames); the rest of those videos"
        ),
        "{range}"
    );
    assert!(
        range.ends_with("at most 20,000 candidate frames, at most 10,000 per video)"),
        "{range}"
    );
}

#[test]
fn a_cancel_stops_every_extraction() {
    let t = tmp("cancel");
    let root = &t.0;
    videos(&root.join("clips"), 8);
    let mut req = path_request(root.join("clips"));
    req.workers = 2;
    req.keep_work = false;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.cancel_at = 2;
    let (r, _) = run(&job, &fake);
    let e = r.unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_some(),
        "{e:#}"
    );
    assert_eq!(
        fake.script_cmds("extract").len(),
        2,
        "no video started after the cancel"
    );
    assert!(!root.join("dataset/imports.jsonl").exists());
}

/// The size of a JPEG file.
fn jpeg_size(p: &Path) -> (u32, u32) {
    let img = crate::image::decode(&std::fs::read(p).unwrap()).unwrap();
    (img.width, img.height)
}

fn warnings(rep: &serde_json::Value) -> Vec<String> {
    rep["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|w| w.as_str().map(str::to_string))
        .collect()
}

#[test]
fn kept_frames_are_extracted_again_at_full_resolution_by_their_time() {
    let t = tmp("twopass");
    let root = &t.0;
    std::fs::write(root.join("clip.mp4"), b"v").unwrap();
    let mut req = path_request(root.join("clip.mp4"));
    req.frames = 3;
    req.keep_work = true;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let fake = ImportFake::new(8, 2);
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(
        (rep["candidates"].as_u64(), rep["frames"].as_u64()),
        (Some(8), Some(3))
    );
    // One second pass for the video, with the kept frames only, by the video's own time.
    let ex = fake.script_cmds("frames");
    assert_eq!(ex.len(), 1);
    assert!(arg_after(&ex[0], "--video").unwrap().ends_with("clip.mp4"));
    assert_eq!(
        arg_after(&ex[0], "--hwaccel").unwrap(),
        PathBuf::from("auto")
    );
    let lists = fake.lists.lock().unwrap().clone();
    let items = lists[0].as_array().unwrap();
    assert_eq!(items.len(), 3);
    for it in items {
        let i: u64 = it["name"]
            .as_str()
            .unwrap()
            .trim_start_matches("f_")
            .trim_end_matches(".jpg")
            .parse()
            .unwrap();
        assert_eq!(
            it["pts"].as_f64(),
            Some((i * 10 + 100) as f64 + 0.5),
            "{it}"
        );
        assert_eq!(it["n"].as_u64(), Some((i * 10 + 100) * 25 + 12), "{it}");
    }
    // The dataset has the full-resolution frames; the record says so.
    let dir = root.join("dataset");
    let recs = records(&dir);
    assert_eq!(recs.len(), 3);
    for rec in &recs {
        assert_eq!((rec.width, rec.height), FULL);
        // The time offset stays the one from the start of the video.
        let off = rec.provenance.as_ref().unwrap().time_offset_s.unwrap();
        assert!((off - 0.5) % 10.0 == 0.0, "{off}");
    }
    for c in crate::collect::labels::queue::candidates(
        &dir,
        crate::collect::labels::queue::QueueSource::Queue,
    ) {
        let f = crate::collect::labels::Frame::resolve(&dir, &c.rel).unwrap();
        assert_eq!(jpeg_size(&f.jpg), FULL, "never a downscaled frame");
    }
    // Kept work: the candidates are the small ones, the full frames went to the dataset.
    assert_eq!(
        jpeg_size(&job.work.join("frames/v0000/f_000000.jpg")),
        (48, 32)
    );
}

#[test]
fn the_full_resolution_pass_runs_videos_in_parallel_and_keeps_video_order() {
    let t = tmp("twopass-parallel");
    let root = &t.0;
    videos(&root.join("clips"), 4);
    let mut req = path_request(root.join("clips"));
    req.frames = 12;
    req.workers = 3;
    let job = plan_import(&config(root), req, &host()).unwrap();
    // Three pictures per video, none shared; v0 is the slowest, so its pass finishes last. The
    // second frame of every video is not found again.
    let mut fake = ImportFake::new(3, 0);
    fake.per_video = true;
    fake.refetch_delay_ms = 25;
    fake.slow = 4;
    fake.missing = vec!["f_000001.jpg"];
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    let peak = fake.refetch_peak.load(Ordering::SeqCst);
    assert!(peak > 1 && peak <= 3, "peak {peak}");
    assert_eq!(fake.script_cmds("frames").len(), 4);
    assert_eq!(rep["frames"], 8, "{rep}");
    // One warning per video, in video order although v3 finished first.
    let w: Vec<String> = warnings(&rep)
        .into_iter()
        .filter(|w| w.contains("not found again"))
        .collect();
    let want: Vec<String> = (0..4)
        .map(|k| {
            format!(
                "v{k}.mp4: 1 kept frame(s) not found again at full resolution and skipped (no \
                 frame at 1.000 s)"
            )
        })
        .collect();
    assert_eq!(w, want);
    // Every video's own frames, at full resolution.
    let recs = records(&root.join("dataset"));
    assert_eq!(recs.len(), 8);
    for k in 0..4 {
        let n = recs
            .iter()
            .filter(|r| {
                r.provenance
                    .as_ref()
                    .and_then(|p| p.path.as_deref())
                    .is_some_and(|p| p.ends_with(&format!("v{k}.mp4")))
            })
            .count();
        assert_eq!(n, 2, "v{k}.mp4");
    }
    assert!(recs.iter().all(|r| (r.width, r.height) == FULL));
}

#[test]
fn a_frame_not_found_again_is_skipped_never_written_downscaled() {
    let t = tmp("missing");
    let root = &t.0;
    std::fs::write(root.join("clip.mp4"), b"v").unwrap();
    let mut req = path_request(root.join("clip.mp4"));
    req.frames = 10;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(4, 0);
    fake.missing = vec!["f_000001.jpg"];
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["frames"], 3, "{rep}");
    let w = warnings(&rep);
    assert!(
        w.iter().any(|w| w
            == "clip.mp4: 1 kept frame(s) not found again at full resolution and skipped (no \
                frame at 1.000 s)"),
        "{w:?}"
    );
    assert!(
        records(&root.join("dataset"))
            .iter()
            .all(|r| (r.width, r.height) == FULL)
    );
    assert!(!job.work.exists());
}

#[test]
fn a_video_gone_before_the_second_pass_is_a_warning_and_images_are_copied_as_they_are() {
    let t = tmp("gone");
    let root = &t.0;
    let clips = root.join("clips");
    std::fs::create_dir_all(&clips).unwrap();
    std::fs::write(clips.join("Drive.20240101_010101.mp4"), b"v").unwrap();
    let img = jpeg_sized(5, false, 80, 60);
    std::fs::write(clips.join("Gate.20240102_120000.jpg"), &img).unwrap();
    let mut req = path_request(clips);
    req.frames = 10;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(3, 0);
    fake.delete_video = true;
    let (r, _) = run(&job, &fake);
    let rep = r.unwrap().result;
    assert_eq!(rep["frames"], 1, "{rep}");
    let w = warnings(&rep);
    assert!(
        w.iter().any(|w| w
            == "Drive.20240101_010101.mp4: the video is gone, so its 3 kept frame(s) cannot be \
                written at full resolution and were skipped"),
        "{w:?}"
    );
    // The image: no second pass, the file as it is.
    let dir = root.join("dataset");
    let c = crate::collect::labels::queue::candidates(
        &dir,
        crate::collect::labels::queue::QueueSource::Queue,
    );
    assert_eq!(c.len(), 1);
    let f = crate::collect::labels::Frame::resolve(&dir, &c[0].rel).unwrap();
    assert_eq!(std::fs::read(&f.jpg).unwrap(), img);
    assert!(fake.script_cmds("frames").is_empty());
}

#[test]
fn a_full_disk_in_the_helper_ends_the_import_with_advice_and_removes_the_work_folder() {
    let t = tmp("enospc");
    let root = &t.0;
    videos(&root.join("clips"), 3);
    let mut req = path_request(root.join("clips"));
    req.workers = 1;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.disk_full_on = Some("v1.mp4");
    let (r, _) = run(&job, &fake);
    let e = r.unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_none()
    );
    let m = e.to_string();
    assert!(
        m.starts_with(&format!(
            "the import stopped: the disk under {} is full (",
            job.work.display()
        )),
        "{m}"
    );
    assert!(
        m.contains("free some space, lower Candidates per video (--max-candidates)"),
        "{m}"
    );
    assert!(m.ends_with("; the work folder was removed"), "{m}");
    assert!(!m.contains("Errno"), "no raw OS error: {m}");
    assert!(!job.work.exists());
    assert!(!root.join("dataset/imports.jsonl").exists());
    // Not a per-video warning: nothing after the full disk was started.
    assert_eq!(fake.script_cmds("extract").len(), 2);
}

/// Free space for the guard tests: plenty for the first `GUARD_OK` probes, then nearly none.
static PROBES: AtomicUsize = AtomicUsize::new(0);
const GUARD_OK: usize = 2;

fn filling(_: &Path) -> Option<disk::Space> {
    let n = PROBES.fetch_add(1, Ordering::SeqCst);
    Some(disk::Space {
        available: if n < GUARD_OK {
            500_000_000_000
        } else {
            10_000_000
        },
        total: 1_000_000_000_000,
    })
}

#[test]
fn the_guard_stops_the_helpers_before_the_disk_fills_up() {
    let t = tmp("guard");
    let root = &t.0;
    videos(&root.join("clips"), 3);
    let mut req = path_request(root.join("clips"));
    req.workers = 1;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(200, 0);
    fake.killable = true;
    let cancel = AtomicBool::new(false);
    // Probe 1: the first video's start; 2: its 20th frame; 3 (40th frame): low.
    let r = job.run_guarded(
        TaskContext {
            runner: &fake,
            fetcher: &fake,
        },
        &mut |_| {},
        &cancel,
        disk::Guard::with_probe(&job.work, &job.dataset_dir, filling),
    );
    let m = r.unwrap_err().to_string();
    assert!(
        m.starts_with(&format!(
            "the import stopped before the disk filled up: 10 MB free under {}, below the 2.7 GB \
             it keeps free while running; free some space, lower Candidates per video",
            job.work.display()
        )),
        "{m}"
    );
    assert!(m.ends_with("; the work folder was removed"), "{m}");
    assert_eq!(
        fake.script_cmds("extract").len(),
        1,
        "no video after the trip"
    );
    assert!(!job.work.exists());
    assert!(
        !cancel.load(Ordering::SeqCst),
        "the task itself was not cancelled"
    );
}

#[test]
fn the_task_cancel_reaches_the_running_helpers() {
    let t = tmp("mirror");
    let root = &t.0;
    videos(&root.join("clips"), 2);
    let mut req = path_request(root.join("clips"));
    req.workers = 1;
    let job = plan_import(&config(root), req, &host()).unwrap();
    let mut fake = ImportFake::new(2, 0);
    fake.block = true;
    let cancel = AtomicBool::new(false);
    let started = std::time::Instant::now();
    let r = std::thread::scope(|s| {
        s.spawn(|| {
            while fake.active.load(Ordering::SeqCst) == 0
                && started.elapsed() < Duration::from_secs(5)
            {
                std::thread::sleep(Duration::from_millis(1));
            }
            cancel.store(true, Ordering::SeqCst);
        });
        job.run(
            TaskContext {
                runner: &fake,
                fetcher: &fake,
            },
            &mut |_| {},
            &cancel,
        )
    });
    let e = r.unwrap_err();
    assert!(
        e.downcast_ref::<crate::resources::export::Cancelled>()
            .is_some(),
        "{e:#}"
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(fake.script_cmds("extract").len(), 1);
}

#[test]
fn extract_events_parse_with_and_without_the_source_fields() {
    let ev = serde_json::json!({"event": "frame", "file": "f_000001.jpg", "t": 1.5, "w": 640,
        "h": 360, "sw": 1920, "sh": 1080, "pts": 101.5, "n": 2537, "full": false});
    assert_eq!(
        Found::parse(&ev),
        Some(Found {
            file: "f_000001.jpg".into(),
            t: 1.5,
            pts: Some(101.5),
            n: Some(2537),
            width: 1920,
            height: 1080,
            full: false,
        })
    );
    // An event without them: the stored frame is the full one.
    let old = serde_json::json!({"event": "frame", "file": "f.jpg", "t": 2.0, "w": 48, "h": 32});
    let f = Found::parse(&old).unwrap();
    assert!(f.full && (f.width, f.height) == (48, 32) && f.pts.is_none());
    assert!(Found::parse(&serde_json::json!({"file": "f.jpg"})).is_none());
}

/// The embeddings file is read into one flat `Vec<f32>` (no copy of the bytes or a `Vec` per row
/// left alive, audit 2026-11, RA-101), and the selection picks what it picked from the rows.
#[test]
fn embeddings_read_flat_and_pick_the_same_frames() {
    let t = tmp("embeddings");
    let (n, dim) = (40usize, 5usize);
    // Unit rows on a few clusters, one far off.
    let rows: Vec<Vec<f32>> = (0..n)
        .map(|i| {
            let mut v: Vec<f32> = (0..dim)
                .map(|j| ((i % 4 + j) as f32 * 0.7).sin() + if i == 17 { 3.0 } else { 0.0 })
                .collect();
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.iter_mut().for_each(|x| *x /= norm);
            v
        })
        .collect();
    let path = t.0.join("emb.f32");
    // Over two read chunks.
    let big = EMBED_READ_CHUNK / 4 / dim + 3;
    let many: Vec<Vec<f32>> = (0..big).map(|i| rows[i % n].clone()).collect();
    let bytes: Vec<u8> = many
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    std::fs::write(&path, &bytes).unwrap();
    let (flat, d) = read_embeddings(&path, big, Some(dim as u64)).unwrap();
    assert_eq!(d, dim);
    assert_eq!(flat, many.concat(), "every float, in order");
    assert_eq!(
        flat.capacity(),
        flat.len(),
        "one allocation of the exact size"
    );
    assert_eq!(
        read_embeddings(&path, big, None).unwrap().1,
        dim,
        "dim from the size"
    );
    // The rows of the fixture: the picks equal k-center over the rows themselves.
    let bytes: Vec<u8> = rows
        .iter()
        .flatten()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    std::fs::write(&path, &bytes).unwrap();
    let (flat, d) = read_embeddings(&path, n, Some(dim as u64)).unwrap();
    let hashes: Vec<u64> = (0..n as u64).collect();
    let groups: Vec<&str> = (0..n)
        .map(|i| if i % 3 == 0 { "ir" } else { "day" })
        .collect();
    for (total, balance) in [(7, false), (9, true), (n, true), (3, true)] {
        let picked = select::pick(&groups, &hashes, Some((&flat, d)), total, balance);
        assert_eq!(
            picked,
            pick_rows(&groups, &rows, total, balance),
            "total {total} balance {balance}"
        );
    }
    assert!(select::pick(&groups, &hashes, Some((&flat, d)), 7, false).contains(&17));
    // A file of another size is refused, naming it.
    std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();
    let e = read_embeddings(&path, n, Some(dim as u64)).unwrap_err();
    assert!(
        e.to_string().contains("are not 40 embeddings of 5 floats"),
        "{e:#}"
    );
    assert_eq!(read_embeddings(&path, 0, None).unwrap(), (Vec::new(), 0));
}

/// The selection as it was over one `Vec` per row (before RA-101): per group's quota, k-center
/// over the group's rows.
fn pick_rows(groups: &[&str], rows: &[Vec<f32>], total: usize, balance: bool) -> Vec<usize> {
    let mut members: std::collections::BTreeMap<String, Vec<usize>> = Default::default();
    for (i, g) in groups.iter().enumerate() {
        let key = if balance {
            g.to_string()
        } else {
            String::new()
        };
        members.entry(key).or_default().push(i);
    }
    let avail = members.iter().map(|(k, v)| (k.clone(), v.len())).collect();
    let q = select::quotas(&avail, total);
    let mut out = Vec::new();
    for (g, idx) in &members {
        let vs: Vec<&[f32]> = idx.iter().map(|i| rows[*i].as_slice()).collect();
        let k = q.get(g).copied().unwrap_or(0);
        out.extend(select::k_center(&vs, k).into_iter().map(|p| idx[p]));
    }
    out.sort_unstable();
    out
}

/// QA-108: two Blue Iris cameras `cam1` and `cam10` with a frame at the same time, `cam1`'s
/// imported before and skipped: the import's record counts `cam10` only, and its scenes sum to the
/// frames written.
#[test]
fn a_skipped_frame_is_not_counted_beside_a_written_one_of_the_same_time() {
    let t = tmp("tally");
    let dir = t.0.join("dataset");
    let src = t.0.join("f.jpg");
    let bytes = jpeg(1, false);
    std::fs::write(&src, &bytes).unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let at = SystemTime::UNIX_EPOCH + Duration::from_secs(1_710_491_412);
    let frame = |camera: &str| write::Frame {
        file: src.clone(),
        image_name: format!("{camera}.20240315_083012.mp4"),
        camera: camera.into(),
        time: at,
        width: img.width,
        height: img.height,
        stats: ImageStats::compute(&img),
        dhash: 7,
        provenance: Provenance::default(),
    };
    let zone = crate::clock::Zone::Utc;
    write::write_frames_with(
        &dir,
        zone,
        "20261022-120000-ab12",
        &[frame("cam1")],
        &mut |_| Ok(()),
    )
    .unwrap();
    let frames = [frame("cam1"), frame("cam10")];
    let mut written = Vec::new();
    let (rels, skipped) =
        write::write_frames_with(&dir, zone, "20261022-120001-cd34", &frames, &mut |st| {
            if let write::Step::Written(k) = st {
                written.push(k);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!((rels.len(), skipped), (1, 1), "{rels:?}");
    assert!(
        rels[0].contains("cam1") && rels[0].contains("cam10"),
        "the trap: {rels:?}"
    );
    let (scenes, cameras) = written_tally(&frames, &written);
    assert_eq!(cameras, ["cam10"]);
    assert_eq!(scenes.values().sum::<usize>(), rels.len());
}

/// P1: an import into a folder whose drive is gone is refused at its plan, and a queued one before
/// its first stage; neither makes the folder.
#[test]
fn an_import_never_makes_the_folder_of_a_drive_that_is_gone() {
    let t = tmp("gone-drive");
    let root = &t.0;
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    std::fs::write(root.join("snaps/Gate.20240101_120000.jpg"), jpeg(1, false)).unwrap();
    let mut req = ImportRequest::new(ImportSource::Path(root.join("snaps")));
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let drive = root.join("drive");
    let mut cfg = config(root);
    cfg.collect.dir = Some(drive.join("dataset"));
    let e = plan_import(&cfg, req.clone(), &none)
        .unwrap_err()
        .to_string();
    assert!(e.contains("is not available"), "{e}");
    assert!(
        e.contains(&drive.join("dataset").display().to_string()),
        "{e}"
    );
    let mut other = req.clone();
    other.out_dir = Some(drive.join("frames"));
    let e = plan_import(&config(root), other, &none)
        .unwrap_err()
        .to_string();
    assert!(e.contains("is not available"), "{e}");
    assert!(!drive.exists());
    // A new folder in one that is not there either, no drive involved: what to do is said.
    assert!(
        e.contains(&format!("{}, the folder above it", drive.display())),
        "{e}"
    );
    assert!(e.contains("create this folder if it is new"), "{e}");
    // Something else makes the drive's folder again: still refused, for a folder said to be missing.
    std::fs::create_dir(&drive).unwrap();
    assert!(plan_import(&cfg, req.clone(), &none).is_err());
    assert!(!drive.join("dataset").exists());
    // Planned while it was there, gone when the queue comes to it.
    cfg.collect.dir = Some(drive.join("new"));
    let job = plan_import(&cfg, req, &none).unwrap();
    std::fs::remove_dir(&drive).unwrap();
    let (r, stages) = run(&job, &ImportFake::new(0, 0));
    let e = format!("{:#}", r.unwrap_err());
    assert!(e.contains("is not available"), "{e}");
    assert!(stages.is_empty(), "before any work: {stages:?}");
    assert!(!drive.exists());
    // Its folder is there: the same job writes its frame.
    std::fs::create_dir_all(drive.join("new")).unwrap();
    let (r, _) = run(&job, &ImportFake::new(0, 0));
    assert_eq!(r.unwrap().result["frames"], 1);
    assert_eq!(records(&drive.join("new")).len(), 1);
}

/// Review round 1 of P1: an import whose dataset folder goes while it writes (a volume that is the
/// dataset folder, so its parent stays) names the folder and the frames it had written.
#[test]
fn an_import_whose_volume_goes_says_so_and_what_it_wrote() {
    let t = tmp("detached");
    let root = &t.0;
    std::fs::create_dir_all(root.join("snaps")).unwrap();
    std::fs::write(root.join("snaps/Gate.20240101_120000.jpg"), jpeg(1, false)).unwrap();
    let mut req = ImportRequest::new(ImportSource::Path(root.join("snaps")));
    req.license_confirmed = true;
    req.selection = Selection::Dhash;
    let volume = root.join("volume");
    req.out_dir = Some(volume.clone());
    let none = capability::capability(&HardwareInfo::new("linux", "x86_64", vec![]), None);
    let job = plan_import(&config(root), req, &none).unwrap();
    // The import makes the folder itself, and nothing has looked at it since.
    let (r, _) = run(&job, &ImportFake::new(0, 0));
    assert_eq!(r.unwrap().result["frames"], 1);
    std::fs::remove_dir_all(&volume).unwrap();
    let guard = disk::Guard::new(&job.work, &volume);
    guard.note("1 frame was written before".into());
    let io = std::io::Error::from(std::io::ErrorKind::NotFound);
    let e = job.explain(anyhow::Error::from(io).context("creating a folder"), &guard);
    let e = e.to_string();
    assert!(e.contains("is not available"), "{e}");
    assert!(e.contains(&volume.display().to_string()), "{e}");
    assert!(e.ends_with("1 frame was written before"), "{e}");
}

/// N84: a frame deleted between its write and the queueing (retention over its limit) fails no import:
/// the others are queued, and the result names it.
#[test]
fn a_frame_deleted_before_it_is_queued_does_not_fail_the_import() {
    let t = tmp("gone-before-queue");
    let images = t.0.join("photos");
    std::fs::create_dir_all(&images).unwrap();
    for i in 0..3 {
        std::fs::write(images.join(format!("p{i}.jpg")), jpeg(i, false)).unwrap();
    }
    let mut req = path_request(images);
    req.frames = 3;
    let job = plan_import(&config(&t.0), req, &host()).unwrap();
    let dir = t.0.join("dataset");
    let first = dir.clone();
    crate::collect::layout::before_queueing(move || {
        let image = crate::collect::layout::day_dirs(&first)
            .iter()
            .flat_map(|day| std::fs::read_dir(day).unwrap())
            .map(|e| e.unwrap().path())
            .find(|p| p.extension().is_some_and(|x| x == "jpg"))
            .unwrap();
        std::fs::remove_file(image).unwrap();
    });
    let out = run(&job, &ImportFake::new(0, 0)).0.unwrap();
    assert!(
        out.summary
            .contains("; 2 queued for review; 1 frame(s) are gone"),
        "{}",
        out.summary
    );
    assert!(
        warnings(&out.result)
            .iter()
            .any(|w| w.starts_with("1 frame(s) are gone")),
        "{}",
        out.result
    );
    assert_eq!(records(&dir).len(), 2);
    assert_eq!(write::read_imports(&dir).len(), 1, "the import is listed");
}
