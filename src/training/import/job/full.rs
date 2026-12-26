//! The second pass over the kept video frames: each extracted again at full resolution
//! (`import_footage.py frames`, one run per video, several at a time) and analysed
//! (`ImportJob::full_frames`). What cannot be found again is a warning and is skipped.

use super::super::disk::{self, Guard, Trip};
use super::super::parallel;
use super::{Analysis, Candidate, ImportJob, STAGES, Video, analyse_file, file_name};
use crate::resources::export::CommandRunner;
use crate::training::pyenv::{self, check, stage};
use crate::training::task::TaskReport;
use anyhow::{Context, Result, anyhow};
use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::path::PathBuf;
use std::time::Duration;

/// How the full-resolution pass of one video ended ([`ImportJob::full_frames`]).
enum FullVideo {
    /// The video is no longer there.
    Gone,
    /// The helper ran: the candidates it wrote into `out`, the reasons of those it did not find,
    /// and its error (a cancel, a full disk or a failure; `got` holds what it wrote before).
    Ran {
        out: PathBuf,
        got: Vec<usize>,
        missing: Vec<String>,
        error: Option<anyhow::Error>,
    },
}

impl ImportJob {
    /// The kept video frames `chosen` (indices into `cands`) that are downscaled candidates,
    /// extracted again at full resolution (`import_footage.py frames`, one run per video, as many
    /// videos at a time as the extraction runs) into `<work>/full/v<i>/`, and analysed: the file,
    /// dHash, scene stats and size per candidate.
    /// A frame that is not found again, a video that is gone or fails, or a file whose size is
    /// not the video's is a warning and the frame is skipped.
    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "the second pass over the stage machine's state"
    )]
    pub(super) fn full_frames(
        &self,
        runner: &dyn CommandRunner,
        script: Option<OsString>,
        videos: &[Video],
        cands: &[Candidate],
        chosen: &[usize],
        report: &mut dyn FnMut(TaskReport<'_>),
        guard: &Guard,
        warnings: &mut Vec<String>,
    ) -> Result<HashMap<usize, (PathBuf, Analysis)>> {
        let cancel = &guard.stop;
        let mut by_video: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for i in chosen {
            if let Some(a) = cands.get(*i).and_then(|c| c.at)
                && !a.full
            {
                by_video.entry(a.video).or_default().push(*i);
            }
        }
        if by_video.is_empty() {
            return Ok(HashMap::new());
        }
        let script = script.ok_or_else(|| anyhow!("internal: no import script"))?;
        let total: usize = by_video.values().map(Vec::len).sum();
        let todo: Vec<(usize, &Vec<usize>)> = by_video.iter().map(|(v, i)| (*v, i)).collect();
        // Like the extraction: one helper per video, `workers` at a time (each decodes with
        // FFmpeg's own threads, or the hardware decoder), results reassembled in video order.
        let workers = parallel::extract_workers(self.request.workers, todo.len());
        let work = |k: usize, note: &mut dyn FnMut(parallel::Note<'_>)| -> Result<FullVideo> {
            let (vi, idxs) = todo
                .get(k)
                .copied()
                .ok_or_else(|| anyhow!("internal: no video {k}"))?;
            let v = videos
                .get(vi)
                .ok_or_else(|| anyhow!("internal: no video {vi}"))?;
            if !v.path.is_file() {
                for _ in idxs {
                    note(parallel::Note::Tick);
                }
                return Ok(FullVideo::Gone);
            }
            check(cancel)?;
            let name = file_name(&v.path);
            let out = self.work.join("full").join(format!("v{vi:04}"));
            std::fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
            let list = self.work.join("full").join(format!("v{vi:04}.json"));
            let mut by_name: HashMap<String, usize> = HashMap::new();
            let items: Vec<serde_json::Value> = idxs
                .iter()
                .filter_map(|i| {
                    let c = cands.get(*i)?;
                    let a = c.at?;
                    let n = file_name(&c.file);
                    by_name.insert(n.clone(), *i);
                    Some(serde_json::json!({"name": n, "pts": a.pts, "n": a.n}))
                })
                .collect();
            std::fs::write(&list, serde_json::to_vec(&items)?)
                .with_context(|| format!("writing {}", list.display()))?;
            let mut got: Vec<usize> = Vec::new();
            let mut missing: Vec<String> = Vec::new();
            // The script's events and its log lines (named after the video: several run at once)
            // both go to `note`, from two callbacks.
            let note = std::cell::RefCell::new(note);
            let res = pyenv::run_script(
                runner,
                &self.paths,
                self.platform,
                &self.work,
                self.timeout,
                vec![
                    script.clone(),
                    "frames".into(),
                    "--video".into(),
                    v.path.as_os_str().to_owned(),
                    "--out".into(),
                    out.as_os_str().to_owned(),
                    "--list".into(),
                    list.into_os_string(),
                    "--hwaccel".into(),
                    self.request.hwaccel.as_str().into(),
                ],
                "import",
                &mut |ev, _| {
                    let text = |k: &str| ev.get(k).and_then(serde_json::Value::as_str);
                    match text("event") {
                        Some("frame") => {
                            if let Some(i) = text("name").and_then(|n| by_name.get(n)) {
                                got.push(*i);
                                guard.check_work();
                                (*note.borrow_mut())(parallel::Note::Tick);
                            }
                        }
                        Some("missing") => {
                            missing.push(text("reason").unwrap_or("not found").to_string());
                            (*note.borrow_mut())(parallel::Note::Tick);
                        }
                        _ => {}
                    }
                },
                &mut |rep| {
                    if let TaskReport::Line(l) = rep {
                        (*note.borrow_mut())(parallel::Note::Line(&format!("{name}: {l}")));
                    }
                },
                cancel,
            );
            if let Err(e) = &res
                && disk::is_disk_full(e)
            {
                // At once, so no other video starts.
                guard.trip(Trip::Full);
            }
            Ok(FullVideo::Ran {
                out,
                got,
                missing,
                error: res.err(),
            })
        };
        let mut done = 0usize;
        let results = parallel::run_with_notes(
            todo.len(),
            workers,
            &work,
            &mut |e| match e {
                parallel::Event::Line(_, l) => report(TaskReport::Line(l)),
                parallel::Event::Tick(_) => {
                    done += 1;
                    let pct = u8::try_from(done * 60 / total.max(1)).unwrap_or(60);
                    stage(
                        report,
                        STAGES[6],
                        7,
                        STAGES.len(),
                        pct,
                        &format!("full resolution: {done} of {total} frames"),
                    );
                }
                parallel::Event::Started(_) | parallel::Event::Finished(_) => {}
            },
            cancel,
        );
        // (candidate, file, the video's size), in video order.
        let mut files: Vec<(usize, PathBuf, u32, u32)> = Vec::new();
        for (k, res) in results.into_iter().enumerate() {
            let (Some((vi, idxs)), Some(res)) = (todo.get(k).copied(), res) else {
                continue;
            };
            let Some(v) = videos.get(vi) else { continue };
            let name = file_name(&v.path);
            let (out, got, missing, error) = match res? {
                FullVideo::Gone => {
                    warnings.push(format!(
                        "{name}: the video is gone, so its {} kept frame(s) cannot be written at \
                         full resolution and were skipped",
                        idxs.len()
                    ));
                    continue;
                }
                FullVideo::Ran {
                    out,
                    got,
                    missing,
                    error,
                } => (out, got, missing, error),
            };
            if let Some(e) = error {
                if e.downcast_ref::<crate::resources::export::Cancelled>()
                    .is_some()
                {
                    return Err(e);
                }
                if disk::is_disk_full(&e) {
                    guard.trip(Trip::Full);
                    return Err(e);
                }
                warnings.push(format!(
                    "{name}: the kept frames could not be extracted again at full resolution \
                     ({e:#}); {} frame(s) skipped",
                    idxs.len().saturating_sub(got.len())
                ));
            } else if !missing.is_empty() {
                warnings.push(format!(
                    "{name}: {} kept frame(s) not found again at full resolution and skipped \
                     ({})",
                    missing.len(),
                    missing.first().map_or("", String::as_str)
                ));
            }
            for i in got {
                let (Some(c), Some(a)) = (cands.get(i), cands.get(i).and_then(|c| c.at)) else {
                    continue;
                };
                let f = out.join(file_name(&c.file));
                if f.is_file() {
                    files.push((i, f, a.width, a.height));
                }
            }
        }
        check(cancel)?;
        let threads = parallel::analyse_threads(files.len());
        let analysed = parallel::map(
            files.len(),
            threads,
            crate::parallel::Spawned::Background,
            &|k| {
                files
                    .get(k)
                    .ok_or_else(|| anyhow!("internal: no frame {k}"))
                    .and_then(|(_, p, _, _)| analyse_file(p))
            },
            &mut |_| {},
            Duration::from_millis(250),
            cancel,
        );
        check(cancel)?;
        let analysed = analysed.ok_or_else(|| anyhow!("internal: the analysis stopped early"))?;
        let mut out = HashMap::new();
        for ((i, p, w, h), a) in files.into_iter().zip(analysed) {
            match a {
                Ok(x) if (x.2, x.3) == (w, h) => {
                    out.insert(i, (p, x));
                }
                Ok(x) => warnings.push(format!(
                    "{}: extracted again at {}x{}, not the video's {w}x{h}; skipped",
                    p.display(),
                    x.2,
                    x.3
                )),
                Err(e) => warnings.push(format!("{}: not decoded ({e:#}); skipped", p.display())),
            }
        }
        Ok(out)
    }
}
