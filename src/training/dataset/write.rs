//! Step 3, write ([`write`], [`write_reusing`]): the planned frames as the trainer's input, the
//! held-out benchmark set and `dataset.json` ([`Summary`]).

use super::super::file_id;
use super::image_files::link_or_copy;
use super::{
    BalanceReport, Frame, FrameRef, Frames, IMAGE_SOURCES_FILE, Options, Plan, Prepared, Source,
    SourceSummary, Stats, YoloBox, at_run_input, file_name, heldout_tags, mapped, mapped_boxes,
    names, prepare_image, reuse, source_warnings,
};
use crate::benchmark::images::{self, Manifest, ManifestObject};
use crate::collect::labels::export::sync_tree;
use anyhow::{Context, Result, bail};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

/// `dataset.json`: what went into a prepared dataset.
#[derive(Debug, Clone, Serialize)]
pub struct Summary<'a> {
    pub version: u32,
    pub created: String,
    pub classes: &'a [String],
    pub options: &'a Options,
    pub sources: Vec<SourceSummary>,
    pub stats: &'a Stats,
    pub train_images: usize,
    /// Unique training frames (repeats counted once).
    pub train_frames: usize,
    pub valid_images: usize,
    pub heldout_images: usize,
    pub heldout_fingerprint: &'a str,
    pub warnings: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub balance: Option<&'a BalanceReport>,
    /// [`Options::prepared_short_side`] (null = every image as it was).
    pub prepared_short_side: Option<u32>,
    /// Train / valid images written downscaled to it (the others are links or copies).
    pub resized_images: usize,
}

/// Licence noted for the user's own frames.
pub const OWN_FRAMES_LICENSE: &str = "own camera footage (private)";

pub(super) fn yolo_line(class: usize, b: &YoloBox) -> String {
    format!("{class} {:.6} {:.6} {:.6} {:.6}\n", b.cx, b.cy, b.w, b.h)
}

/// Write `plan` into `out` (created; must not exist or be empty). The frames as the plan read them
/// ([`at_run_input`]: size floor regions a run at `opts.imgsz` can learn are boxes). Not
/// cancellable (`train prepare`; a training run uses [`write_reusing`] with its cancel flag).
///
/// The folder is on the disk when this returns (`export::sync_tree`): nothing builds it again, and after a
/// power cut an empty label file would read as "no objects". A run's own folder is not synced: a run
/// that was cut off is not trained on, and thousands of syncs per run would be for nothing.
pub fn write(sources: &[Source], plan: &Plan, opts: &Options, out: &Path) -> Result<Prepared> {
    let (prepared, _) = write_reusing(sources, plan, opts, out, &[], &AtomicBool::new(false))?;
    sync_tree(out, &|| false)?;
    Ok(prepared)
}

/// Refuses a folder `out` that has something in it: a dataset is never written over another.
pub fn check_empty(out: &Path) -> Result<()> {
    if out.exists()
        && std::fs::read_dir(out)
            .with_context(|| format!("reading {}", out.display()))?
            .next()
            .is_some()
    {
        bail!("{} is not empty", out.display());
    }
    Ok(())
}

/// `Err(Cancelled)` once `cancel` is set: [`write_reusing`] asks before every frame.
fn check_cancel(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        Err(anyhow::anyhow!(crate::resources::export::Cancelled))
    } else {
        Ok(())
    }
}

/// What [`write_reusing`] took from a donor.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Reused {
    /// The donor dataset folder whose plan matched; None = none did.
    pub from: Option<PathBuf>,
    /// Image files hard-linked from it, of `images` written in all.
    pub linked: usize,
    pub images: usize,
}

impl Reused {
    /// The run log's line, when anything was linked.
    pub fn describe(&self) -> Option<String> {
        let from = self.from.as_ref().filter(|_| self.linked > 0)?;
        Some(format!(
            "{} of {} image files hard-linked from the identical dataset of {} (the same plan, \
             sources unchanged) instead of written again",
            self.linked,
            self.images,
            from.display()
        ))
    }
}

/// The unique file names of a written dataset's frames (`s<source>-<name>`, [`names`]), each
/// frame named once.
#[derive(Default)]
struct Naming {
    named: BTreeMap<FrameRef, names::ImageName>,
    /// The stems taken ([`names::image_name`]).
    used: BTreeSet<String>,
}

impl Naming {
    fn of(&mut self, r: FrameRef, f: &Frame) -> names::ImageName {
        let used = &mut self.used;
        self.named
            .entry(r)
            .or_insert_with(|| names::image_name(r.0, &file_name(&f.image), used))
            .clone()
    }
}

/// The sizes of a written dataset's frames: the source's when it knows it, else read from the
/// image, each once.
#[derive(Default)]
struct Sizes(BTreeMap<FrameRef, (u32, u32)>);

impl Sizes {
    fn of(&mut self, r: FrameRef, f: &Frame) -> Result<(u32, u32)> {
        if let Some(s) = self.0.get(&r) {
            return Ok(*s);
        }
        let s = match f.size {
            Some(s) => s,
            None => image::image_dimensions(&f.image)
                .with_context(|| format!("reading the size of {}", f.image.display()))?,
        };
        self.0.insert(r, s);
        Ok(s)
    }
}

/// The YOLO label file of `f`: its boxes in the run's `classes`.
pub(super) fn label_text(f: &Frame, opts: &Options, classes: &[String]) -> String {
    mapped_boxes(f, opts, classes)
        .map(|(i, b)| yolo_line(i, b))
        .collect()
}

/// A held-out frame's ground truth: read back from the very lines [`label_text`] writes, as the
/// benchmark reads YOLO labels, so an ordinary box scores as it would from `labels/`. Ignore
/// regions follow, through the same class map.
pub(super) fn ground_truth(
    f: &Frame,
    (w, h): (u32, u32),
    opts: &Options,
    classes: &[String],
) -> Result<Vec<ManifestObject>> {
    let regions: String = mapped(&f.ignore, opts, classes)
        .map(|(i, b)| yolo_line(i, b))
        .collect();
    let mut objects = Vec::new();
    for (text, ignore) in [(label_text(f, opts, classes), false), (regions, true)] {
        for g in images::parse_yolo(&text, classes, w, h)? {
            objects.push(ManifestObject {
                label: g.label,
                bbox: g.bbox,
                ignore,
                crowd: false,
            });
        }
    }
    Ok(objects)
}

/// The COCO JSON of a split's image `entries` (frame, file name, written size): one image entry
/// each, its boxes in the run's `classes` in pixels (rounded to 0.01), category ids 0..C-1.
pub(super) fn coco_json(
    frames: Frames<'_>,
    entries: &[(FrameRef, String, (u32, u32))],
    opts: &Options,
    classes: &[String],
) -> Result<serde_json::Value> {
    let mut imgs = Vec::new();
    let mut anns = Vec::new();
    for (id, (r, n, (w, h))) in entries.iter().enumerate() {
        imgs.push(serde_json::json!({
            "id": id,
            "file_name": format!("images/{n}"),
            "width": w,
            "height": h,
        }));
        let f = frames.planned(*r)?;
        let (wf, hf) = (f64::from(*w), f64::from(*h));
        for (ci, b) in mapped_boxes(f, opts, classes) {
            let bw = f64::from(b.w) * wf;
            let bh = f64::from(b.h) * hf;
            let x = f64::from(b.cx) * wf - bw / 2.0;
            let y = f64::from(b.cy) * hf - bh / 2.0;
            let r2 = |v: f64| (v * 100.0).round() / 100.0;
            anns.push(serde_json::json!({
                "id": anns.len(),
                "image_id": id,
                "category_id": ci,
                "bbox": [r2(x.max(0.0)), r2(y.max(0.0)), r2(bw), r2(bh)],
                "area": r2(bw * bh),
                "iscrowd": 0,
            }));
        }
    }
    let cats: Vec<serde_json::Value> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| serde_json::json!({"id": i, "name": c, "supercategory": "object"}))
        .collect();
    Ok(serde_json::json!({"images": imgs, "annotations": anns, "categories": cats}))
}

/// `<out>/<file>`: the COCO JSON of a split ([`coco_json`]).
fn write_coco(
    out: &Path,
    file: &str,
    frames: Frames<'_>,
    entries: &[(FrameRef, String, (u32, u32))],
    opts: &Options,
    classes: &[String],
) -> Result<()> {
    let text = serde_json::to_string(&coco_json(frames, entries, opts, classes)?)?;
    std::fs::write(out.join(file), text)
        .with_context(|| format!("writing {}", out.join(file).display()))
}

/// What [`write_reusing`] reads while it writes: the frames, the options and classes, the donor
/// and the cancel flag.
#[derive(Clone, Copy)]
struct Writing<'a> {
    frames: Frames<'a>,
    opts: &'a Options,
    classes: &'a [String],
    donor: Option<&'a reuse::Donor>,
    cancel: &'a AtomicBool,
}

/// What [`write_reusing`] keeps track of as it writes.
#[derive(Default)]
struct Written {
    naming: Naming,
    sizes: Sizes,
    reused: Reused,
    recorder: reuse::Recorder,
}

/// The held-out benchmark set in `hd` (`images/`, `labels/`, `classes.txt` = `class_text`,
/// `manifest.json` with each frame's tags and ground truth): every frame of `heldout` at full
/// size, linked from the donor or the source. A frame whose size cannot be read is left out (its
/// boxes cannot be placed, as the benchmark always did); returns how many were.
fn write_heldout(
    hd: &Path,
    w: Writing<'_>,
    heldout: &[FrameRef],
    class_text: &str,
    state: &mut Written,
) -> Result<usize> {
    let (opts, classes) = (w.opts, w.classes);
    let mut unreadable = 0usize;
    std::fs::create_dir_all(hd.join("images"))?;
    std::fs::create_dir_all(hd.join("labels"))?;
    let mut m = Manifest {
        id: "heldout".into(),
        title: "Held-out frames of this training run".into(),
        description: "Your own frames, held out of training. Whole camera days when there \
                      are several (other days of the same camera may train), else a share of \
                      the one camera day."
            .into(),
        license: "private: your own camera footage, do not share".into(),
        scored_labels: Some(classes.to_vec()),
        ..Manifest::default()
    };
    for &r in heldout {
        check_cancel(w.cancel)?;
        let f = w.frames.planned(r)?;
        // Boxes cannot be placed without the size: left out, as the benchmark always did.
        let Some(size) = state.sizes.of(r, f).ok().filter(|s| s.0 > 0 && s.1 > 0) else {
            unreadable += 1;
            continue;
        };
        let named = state.naming.of(r, f);
        let n = named.image.clone();
        let dst = hd.join("images").join(&n);
        let rel = format!("heldout/images/{n}");
        let before = file_id::FileId::of(&f.image);
        state.reused.images += 1;
        match w.donor.and_then(|d| d.link(&rel, &f.image, &dst)) {
            Some(_) => state.reused.linked += 1,
            None => link_or_copy(&f.image, &dst)?,
        }
        state.recorder.add(rel, &f.image, before, &dst, None);
        let txt = hd.join("labels").join(named.label());
        std::fs::write(&txt, label_text(f, opts, classes))?;
        let mut tags = heldout_tags(f.scene.as_deref(), &f.camera, opts.scene, f.random_pick);
        tags.push(format!("camera:{}", f.camera));
        tags.push(format!("date:{}", f.day));
        if f.hard_negative {
            tags.push("hard-negative".into());
        }
        m.images.push(images::ManifestImage {
            file: n,
            url: None,
            sha256: None,
            size: None,
            width: Some(size.0),
            height: Some(size.1),
            tags,
            objects: Some(ground_truth(f, size, opts, classes)?),
        });
    }
    std::fs::write(hd.join("classes.txt"), class_text)?;
    std::fs::write(hd.join("manifest.json"), serde_json::to_vec_pretty(&m)?)?;
    Ok(unreadable)
}

/// [`write`], hard-linking the images of the first of `donors` (dataset folders of earlier runs)
/// whose plan is the same instead of writing them again, where that is safe ([`reuse`]); every
/// image it cannot link is written from its source as by [`write`]. Records its own images
/// ([`reuse::PREPARED_FILES_FILE`]) for a later run.
///
/// `cancel` is checked before every frame (also on the image writers' threads, so a cancel
/// stops within a frame per thread): then `Err(Cancelled)` with `out` half written, which the
/// caller removes (the run's own `data`; nothing else is written here).
pub fn write_reusing(
    sources: &[Source],
    plan: &Plan,
    opts: &Options,
    out: &Path,
    donors: &[PathBuf],
    cancel: &AtomicBool,
) -> Result<(Prepared, Reused)> {
    let at_input = at_run_input(sources, plan, opts);
    let sources: &[Source] = &at_input;
    let plan_fp = reuse::plan_fingerprint(sources, plan, opts);
    let donor = reuse::find_donor(donors, &plan_fp);
    let mut state = Written {
        reused: Reused {
            from: donor.as_ref().map(|d| d.dir.clone()),
            ..Reused::default()
        },
        ..Written::default()
    };
    check_empty(out)?;
    for d in ["images", "labels"] {
        std::fs::create_dir_all(out.join(d))
            .with_context(|| format!("creating {}", out.join(d).display()))?;
    }
    let frames = Frames { sources };
    let classes = &plan.classes;
    let w = Writing {
        frames,
        opts,
        classes,
        donor: donor.as_ref(),
        cancel,
    };
    // The train / valid images to write (each once), in plan order; written together below.
    let mut written: BTreeSet<FrameRef> = BTreeSet::new();
    let mut to_write: Vec<(FrameRef, String)> = Vec::new();
    let mut put = |r: FrameRef, f: &Frame, n: &names::ImageName| -> Result<()> {
        check_cancel(cancel)?;
        if written.insert(r) {
            to_write.push((r, n.image.clone()));
            let txt = out.join("labels").join(n.label());
            std::fs::write(&txt, label_text(f, opts, classes))
                .with_context(|| format!("writing {}", txt.display()))?;
        }
        Ok(())
    };
    // Where each image of `images/` came from ([`IMAGE_SOURCES_FILE`]).
    let mut image_sources: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut train_lines = String::new();
    let mut train_refs = Vec::new();
    for &(r, repeats) in &plan.train {
        let f = frames.planned(r)?;
        let named = state.naming.of(r, f);
        put(r, f, &named)?;
        let n = named.image;
        image_sources.insert(n.clone(), f.image.clone());
        for _ in 0..repeats.max(1) {
            train_lines.push_str(&format!("./images/{n}\n"));
            train_refs.push((r, n.clone()));
        }
    }
    let mut valid_lines = String::new();
    let mut valid_refs = Vec::new();
    for &r in &plan.valid {
        let f = frames.planned(r)?;
        let named = state.naming.of(r, f);
        put(r, f, &named)?;
        let n = named.image;
        image_sources.insert(n.clone(), f.image.clone());
        valid_lines.push_str(&format!("./images/{n}\n"));
        valid_refs.push((r, n.clone()));
    }
    // The images (downscaled to the run's need, or linked), in parallel.
    let jobs: Vec<(FrameRef, &Path, &str)> = to_write
        .iter()
        .map(|(r, n)| Ok((*r, frames.planned(*r)?.image.as_path(), n.as_str())))
        .collect::<Result<_>>()?;
    let images_written = write_images(
        &jobs,
        opts.prepared_short_side,
        &out.join("images"),
        donor.as_ref(),
        cancel,
    )?;
    let mut resized: BTreeMap<FrameRef, (u32, u32)> = BTreeMap::new();
    for (&(r, src, n), wi) in jobs.iter().zip(&images_written) {
        if let Some(s) = wi.resized {
            resized.insert(r, s);
        }
        state.reused.images += 1;
        state.reused.linked += usize::from(wi.linked);
        let dst = out.join("images").join(n);
        state
            .recorder
            .add(format!("images/{n}"), src, wi.before, &dst, wi.resized);
    }
    // COCO sizes: the written image's (labels are normalized, so they hold either way).
    let sizes = &mut state.sizes;
    let mut entry = |(r, n): (FrameRef, String)| -> Result<(FrameRef, String, (u32, u32))> {
        let s = match resized.get(&r) {
            Some(s) => *s,
            None => sizes.of(r, frames.planned(r)?)?,
        };
        Ok((r, n, s))
    };
    let train_entries: Vec<_> = train_refs
        .into_iter()
        .map(&mut entry)
        .collect::<Result<_>>()?;
    let valid_entries: Vec<_> = valid_refs
        .into_iter()
        .map(&mut entry)
        .collect::<Result<_>>()?;
    let write_text = |name: &str, text: &str| -> Result<()> {
        std::fs::write(out.join(name), text)
            .with_context(|| format!("writing {}", out.join(name).display()))
    };
    let mut class_text = classes.join("\n");
    class_text.push('\n');
    write_text("classes.txt", &class_text)?;
    write_text("train.txt", &train_lines)?;
    write_text("valid.txt", &valid_lines)?;
    write_text(
        IMAGE_SOURCES_FILE,
        &serde_json::to_string_pretty(&image_sources)?,
    )?;
    let abs = std::path::absolute(out).unwrap_or_else(|_| out.to_path_buf());
    let mut yaml = format!(
        "# Blue Onyx Prism training dataset (Ultralytics)\npath: {}\ntrain: train.txt\nval: valid.txt\nnames:\n",
        serde_json::to_string(&abs.to_string_lossy())?
    );
    for (i, c) in classes.iter().enumerate() {
        yaml.push_str(&format!("  {i}: {}\n", serde_json::to_string(c)?));
    }
    write_text("data.yaml", &yaml)?;
    write_coco(
        out,
        "train.coco.json",
        frames,
        &train_entries,
        opts,
        classes,
    )?;
    write_coco(
        out,
        "valid.coco.json",
        frames,
        &valid_entries,
        opts,
        classes,
    )?;
    // Held-out benchmark set.
    let heldout_dir = (!plan.heldout.is_empty()).then(|| out.join("heldout"));
    let unreadable = match &heldout_dir {
        Some(hd) => write_heldout(hd, w, &plan.heldout, &class_text, &mut state)?,
        None => 0,
    };
    let mut sources_summary = Vec::new();
    for (si, s) in sources.iter().enumerate() {
        sources_summary.push(SourceSummary {
            dir: s.dir.clone(),
            kind: s
                .public
                .as_ref()
                .map_or_else(|| "review".into(), |p| p.id.clone()),
            license: s
                .public
                .as_ref()
                .map_or_else(|| OWN_FRAMES_LICENSE.into(), |p| p.license.clone()),
            frames: s.frames.len(),
            used_train: plan.train.iter().filter(|((x, _), _)| *x == si).count(),
            used_heldout: plan.heldout.iter().filter(|(x, _)| *x == si).count(),
        });
    }
    let mut warnings = source_warnings(sources);
    warnings.extend(plan.warnings.iter().cloned());
    if unreadable > 0 {
        warnings.push(format!(
            "{unreadable} held-out image(s) could not be read and were left out of the benchmark \
             set: their boxes cannot be placed without the image size. The files are probably \
             damaged; replace them."
        ));
    }
    let summary = Summary {
        version: 1,
        created: chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Secs, true),
        classes,
        options: opts,
        sources: sources_summary,
        stats: &plan.stats,
        train_images: train_entries.len(),
        train_frames: plan.train.len(),
        valid_images: valid_entries.len(),
        heldout_images: plan.heldout.len(),
        heldout_fingerprint: &plan.heldout_fingerprint,
        warnings: &warnings,
        balance: plan.balance.as_ref(),
        prepared_short_side: opts.prepared_short_side,
        resized_images: resized.len(),
    };
    write_text("dataset.json", &serde_json::to_string_pretty(&summary)?)?;
    // Last: its presence says the folder is whole (a later run may link from it).
    state.recorder.write(out, plan_fp)?;
    let prepared = Prepared {
        dir: out.to_path_buf(),
        classes: classes.clone(),
        train_images: train_entries.len(),
        train_frames: plan.train.len(),
        valid_images: valid_entries.len(),
        valid_groups: plan.stats.valid_groups.clone(),
        heldout_dir,
        heldout_images: plan.heldout.len(),
        heldout_fingerprint: plan.heldout_fingerprint.clone(),
        warnings,
        balance_summary: plan.balance.as_ref().map(BalanceReport::summary),
    };
    Ok((prepared, state.reused))
}

/// How [`write_images`] wrote one image.
#[derive(Debug, Clone, Copy)]
struct WrittenImage {
    /// The size it was downscaled to, if it was.
    resized: Option<(u32, u32)>,
    /// The source's identity before it was written ([`reuse::Recorder::add`]).
    before: Option<file_id::FileId>,
    /// Hard-linked from the donor.
    linked: bool,
}

/// Write the images `jobs` (frame, source, file name in `dir`) of the train / valid splits: each
/// hard-linked from `donor` when it may ([`reuse::Donor::link`]), else through [`prepare_image`] at
/// `short`, or linked as it is when None. In parallel ([`crate::parallel::map_all_at`] on all
/// physical cores but one; the threads it spawns run below normal priority
/// ([`crate::parallel::Spawned::Background`]), so a downscale of thousands of frames never
/// competes with detections; the calling (training) thread works too at its own priority); the
/// first error is returned, `Cancelled` before any other once `cancel` is set (every image not
/// started by then is skipped). Returns how each was written, in `jobs` order.
fn write_images(
    jobs: &[(FrameRef, &Path, &str)],
    short: Option<u32>,
    dir: &Path,
    donor: Option<&reuse::Donor>,
    cancel: &AtomicBool,
) -> Result<Vec<WrittenImage>> {
    let one = |i: usize| -> Result<Option<WrittenImage>> {
        check_cancel(cancel)?;
        let Some(&(_, src, n)) = jobs.get(i) else {
            return Ok(None);
        };
        let dst = dir.join(n);
        let before = file_id::FileId::of(src);
        if let Some(resized) = donor.and_then(|d| d.link(&format!("images/{n}"), src, &dst)) {
            return Ok(Some(WrittenImage {
                resized,
                before,
                linked: true,
            }));
        }
        let resized = match short {
            Some(short) => prepare_image(src, &dst, short)?,
            None => {
                link_or_copy(src, &dst)?;
                None
            }
        };
        Ok(Some(WrittenImage {
            resized,
            before,
            linked: false,
        }))
    };
    // Linking is a syscall per file (a read walk's thread count); a downscale is CPU work.
    let threads = match short {
        Some(_) => crate::backend::cpu_threads::effective(0),
        None => crate::parallel::walk_threads_over(jobs.len()),
    };
    let done = crate::parallel::map_all_at(
        jobs.len(),
        threads,
        crate::parallel::Spawned::Background,
        &one,
    );
    check_cancel(cancel)?;
    let mut out = Vec::with_capacity(jobs.len());
    for d in done {
        if let Some(w) = d? {
            out.push(w);
        }
    }
    Ok(out)
}
