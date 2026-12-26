//! The loops of a run over its images: the untimed warm-up ([`Bench::warm_up`]) and the timed runs
//! ([`Bench::timed_runs`]), with the frames read and decoded ahead on a helper thread where the
//! run does that ([`Bench::timed_runs_ahead`]).

use super::frames::{
    Frame, READ_AHEAD, Source, decode, iteration_time, ms_duration, read_frames, serial_frames,
};
use super::pipeline::Pipeline;
use super::timings::{Sample, Timings, image_run};
use super::{Bench, Phase, ms};
use crate::benchmark::Job;
use crate::benchmark::images::{self, ImageSet};
use anyhow::{Context, Result, bail};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

impl Bench<'_> {
    /// The untimed warm-up ([`super::WarmupRule`]: the first [`super::WARMUP_IMAGES`] images in
    /// turn, each decoded and run through the served stages); returns its runs and wall time (ms).
    pub(super) fn warm_up(
        &self,
        job: &Job,
        requested: &str,
        all: &[(&ImageSet, &images::SetImage)],
        pipe: &mut Pipeline,
    ) -> Result<(usize, f64)> {
        let t = Instant::now();
        self.report(job, requested, Phase::Warmup, 0, self.warmup, "");
        if self.warmup == 0 {
            return Ok((0, ms(t.elapsed())));
        }
        // An image that cannot be read or decoded is left out here: the timed runs report it
        // in its own context, after the images before it.
        let mut frames: Vec<_> = all
            .iter()
            .take(self.warmup_rule.images.max(1))
            .filter_map(|(set, img)| Some((set.transform, img.bytes().ok()?)))
            .collect();
        let mut runs = 0;
        let mut next = 0;
        while !self.warmup_rule.done(self.warmup, runs, t.elapsed()) {
            self.check_cancel()?;
            if frames.is_empty() {
                break;
            }
            next %= frames.len();
            let Some((transform, bytes)) = frames.get(next) else {
                break;
            };
            let Ok(frame) = decode(bytes, *transform) else {
                frames.remove(next);
                continue;
            };
            pipe.serve(frame, None).context("warm-up inference")?;
            next += 1;
            runs += 1;
            self.report(
                job,
                requested,
                Phase::Warmup,
                runs,
                self.warmup.max(runs),
                "",
            );
        }
        Ok((runs, ms(t.elapsed())))
    }

    /// [`Self::timed_runs`] with the frames read and decoded ahead on a scoped helper thread
    /// (see the docs of [`super`]); the serial loop when the thread cannot start.
    pub(super) fn timed_runs_ahead(
        &self,
        job: &Job,
        requested: &str,
        all: &[(&ImageSet, &images::SetImage)],
        pipe: &mut Pipeline,
        repeat: usize,
    ) -> Result<Timings> {
        let cancel = self.cancel;
        std::thread::scope(|scope| {
            let (tx, rx) = crossbeam_channel::bounded::<Result<Frame>>(READ_AHEAD - 1);
            let reader = std::thread::Builder::new()
                .name("bench-read".into())
                .spawn_scoped(scope, move || read_frames(all, repeat, cancel, &tx));
            let reader = match reader {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(
                        "benchmark: could not start the image reader thread ({e}); reading \
                         and decoding on the inference thread"
                    );
                    return self.timed_runs(
                        job,
                        requested,
                        all,
                        pipe,
                        repeat,
                        Source::Serial,
                        &mut serial_frames(all, self.read_pause()),
                    );
                }
            };
            // `rx` moves into the source and drops with it when the loop ends (done, error or
            // cancel), which stops a reader waiting to hand a frame over.
            let mut source = move |_: usize| -> Result<Frame> {
                match rx.recv() {
                    Ok(f) => f,
                    // The reader stops early only on a cancel (or a panic, reported below).
                    Err(_) => {
                        self.check_cancel()?;
                        bail!("the benchmark's image reader thread stopped")
                    }
                }
            };
            let timed = self.timed_runs(
                job,
                requested,
                all,
                pipe,
                repeat,
                Source::Ahead,
                &mut source,
            );
            drop(source);
            let joined = reader.join();
            match (timed, joined) {
                (Ok(mut t), Ok(())) => {
                    t.pipelined = true;
                    Ok(t)
                }
                (Err(e), _) => Err(e),
                (Ok(_), Err(_)) => bail!("the benchmark's image reader thread panicked"),
            }
        })
    }

    /// `repeat` timed runs of every image; the last run of each image keeps its predictions
    /// (production and evaluation threshold). `frames` gives each run's decoded frame, in
    /// order (image by image, `repeat` per image; its argument is the image's index in `all`);
    /// `source` says where it reads them (what of its wait the throughput counts).
    #[allow(
        clippy::too_many_arguments,
        reason = "the timed loop's pieces, passed from its two callers"
    )]
    pub(super) fn timed_runs(
        &self,
        job: &Job,
        requested: &str,
        all: &[(&ImageSet, &images::SetImage)],
        pipe: &mut Pipeline,
        repeat: usize,
        source: Source,
        frames: &mut dyn FnMut(usize) -> Result<Frame>,
    ) -> Result<Timings> {
        let total_iters = all.len().saturating_mul(repeat);
        let mut timed = Timings {
            samples: Default::default(),
            by_res: BTreeMap::new(),
            per_image: Vec::with_capacity(all.len()),
            eval_preds: Vec::with_capacity(all.len()),
            total_iters,
            loop_time: Duration::ZERO,
            pipelined: false,
            routed: 0,
        };
        let mut done = 0;
        self.report(job, requested, Phase::Timing, 0, total_iters, "");
        for (i, (set, img)) in all.iter().enumerate() {
            // Not pre-sized by `repeat`: the CLI and service bound it, but stay safe regardless.
            let mut totals = Vec::new();
            let mut infers = Vec::new();
            let mut last: Option<Sample> = None;
            let bucket = img.resolution();
            for r in 0..repeat {
                self.check_cancel()?;
                let t = Instant::now();
                // A read failure as it is, a decode failure in the image's context (as before
                // read ahead).
                let frame = frames(i)?;
                let waited = t.elapsed();
                let decoded = frame.with_context(|| format!("image {}", img.file))?;
                let decode_ms = decoded.decode_ms;
                // Serially the wait also holds the file read and the set's transform, which the
                // service never does (the bytes come with the request): only the decode counts.
                let waited = match source {
                    Source::Ahead => waited,
                    Source::Serial => ms_duration(decode_ms),
                };
                // Not timed: the service keeps its decoded frame for the verifier without a
                // copy (B6).
                let original = pipe
                    .needs_original(decoded.scene)
                    .then(|| decoded.img.clone());
                let t = Instant::now();
                let served = pipe
                    .serve(decoded, original)
                    .with_context(|| format!("image {}", img.file))?;
                timed.loop_time += iteration_time(waited, t.elapsed(), decode_ms);
                // Not timed either: the evaluation post-process is the benchmark's own (B6).
                let sample = pipe
                    .evaluate(served, r + 1 == repeat)
                    .with_context(|| format!("image {}", img.file))?;
                let total = timed.record(bucket, &sample);
                totals.push(total);
                infers.push(sample.stages[2]);
                last = Some(sample);
                done += 1;
                self.report(job, requested, Phase::Timing, done, total_iters, &img.file);
            }
            timed.by_res.entry(bucket).or_default().1 += 1;
            let last = last.context("no timed run (repeat must be >= 1)")?;
            timed.routed += usize::from(last.routed);
            let (run, eval) = image_run(set, img, &last, &totals, &infers, self.max_stored_preds);
            if let Some(f) = self.on_image {
                f(&run);
            }
            timed.eval_preds.push(eval);
            timed.per_image.push(run);
        }
        Ok(timed)
    }
}
