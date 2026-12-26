//! Loading what a run measures ([`Bench::run_candidates`]): the model compiled on its device
//! candidates with its worker's tuning, then its companions ([`Companions`]: the verifier, the
//! night model of an As served run), and what the run records of the load (cache, tuning). It hands
//! them to `Bench::time` and then runs the burst test.

use super::cache::{cache_files, cache_status};
use super::{Bench, Phase, lock, ms};
use crate::backend::spec::{self, Runtime};
use crate::backend::{Backend, Candidate, LoadRequest, Runtimes};
use crate::benchmark::{Job, PipelineVariant, RunResult, RunTuning, ServedRun};
use anyhow::{Context, Result, bail};
use std::sync::Mutex;
use std::time::Instant;

/// What a run compiles beside the model: the verifier, the night model (As served) and the
/// record of what the served pipeline did.
pub(super) struct Companions<'j> {
    pub(super) verifier: Option<Backend>,
    pub(super) night: Option<NightLoaded<'j>>,
    pub(super) record: Option<ServedRun>,
}

/// The compiled night model of an As served run.
pub(super) struct NightLoaded<'j> {
    pub(super) job: &'j Job,
    pub(super) variant: &'j PipelineVariant,
    pub(super) backend: Backend,
    pub(super) verifier: Option<Backend>,
}

impl Bench<'_> {
    /// Set the run's priority for `device` (a device spec), when the run has one.
    fn enter_priority(&self, device: &str) {
        if let Some(p) = self.priority {
            p.enter(device);
        }
    }

    pub(super) fn run_candidates(
        &self,
        runtimes: &Mutex<Runtimes>,
        job: &Job,
        requested: &str,
        candidates: &[Candidate],
    ) -> Result<RunResult> {
        if self.image_count() == 0 {
            bail!("no benchmark images");
        }
        self.check_cancel()?;
        self.report(job, requested, Phase::Loading, 0, 1, "");
        let req = LoadRequest {
            path: job.path.clone(),
            requested: requested.to_string(),
            gpu_precision: job.gpu_precision.clone(),
            no_cache: self.no_cache,
        };
        let before = self.cache_dir.filter(|_| !self.no_cache).map(cache_files);
        let t = Instant::now();
        let label = format!("model {}", job.name);
        // Compile under the runtimes lock (workers compile through the same lock), create the
        // inference request outside it. A compile can not be interrupted: a cancel takes
        // effect after the current compile, before the next fallback candidate (BM-06).
        let loaded = crate::backend::try_candidates(&label, candidates, |cand| {
            self.check_cancel()?;
            // The compile counts as the device's run (OpenVINO's GPU compile is CPU work too,
            // and it keeps the normal priority with the GPU).
            self.enter_priority(&cand.device.to_string());
            // The worker's tuning on this device (B4): what serves is what is timed and cached.
            let (compiled, tuning) = {
                let mut rt = lock(runtimes);
                // Not on a device that hangs: this run has no watchdog, so it would block for good
                // there. Under the lock: the wait for it can last another model's compile.
                self.reapers.check(&cand.device)?;
                let tuning =
                    crate::worker::device_tuning(job.concurrency.as_ref(), &rt, &cand.device);
                (rt.compile_tuned(cand, &req, &tuning)?, tuning)
            };
            Ok((compiled.into_backend()?, tuning))
        });
        // A cancel during the compiles is a cancel, not a load failure (the error of several
        // failed candidates no longer carries `Cancelled`).
        self.check_cancel()?;
        let (backend, tuning) =
            loaded.with_context(|| format!("loading {}", job.path.display()))?;
        let tuning = run_tuning(&backend, &tuning);
        let compile_ms = ms(t.elapsed());
        // Decided again on the device it loaded on (a fallback to CPU is a CPU run).
        match backend.info().device.spec.as_str() {
            "" => self.enter_priority(requested),
            spec => self.enter_priority(spec),
        }
        let cache = match (self.cache_dir, before) {
            (None, _) | (_, None) => "disabled".to_string(),
            (Some(dir), Some(before)) => {
                cache_status(&before, &cache_files(dir), &backend.info().device)
            }
        };
        let loaded_spec = backend.info().device.spec.clone();
        let mut record = job
            .variant
            .as_ref()
            .and_then(|v| v.served.as_ref())
            .map(|s| ServedRun {
                night_model: s.night.as_ref().map(|n| n.model().to_string()),
                notes: s.notes.clone(),
                ..ServedRun::default()
            });
        let verifier = match job.variant.as_ref().and_then(|v| v.verify.as_ref()) {
            Some(v) => match (
                self.load_on(runtimes, &v.job, &loaded_spec, "the verifier"),
                record.as_mut(),
            ) {
                (Ok(b), _) => Some(b),
                // As served: a verifier that does not load leaves the candidates unverified,
                // as the service's fail-open does.
                (Err(e), Some(r)) => {
                    self.check_cancel()?;
                    r.notes.push(format!(
                        "verifier {} did not load ({e:#}): candidates stay unverified \
                         (fail-open, as served)",
                        v.job.name
                    ));
                    None
                }
                (Err(e), None) => return Err(e),
            },
            None => None,
        };
        let night = self.load_night(runtimes, job, &loaded_spec, record.as_mut())?;
        let companions = Companions {
            verifier,
            night,
            record,
        };
        // `time` owns the backend and its companions and drops them before it returns: the
        // burst's worker never loads beside the benchmark's own copy.
        let mut result = self.time(
            job, requested, backend, companions, compile_ms, cache, tuning,
        )?;
        if let Some(burst) = self.burst {
            self.check_cancel()?;
            result.burst = Some(burst.run(self, job, &result)?);
        }
        Ok(result)
    }

    /// As served: compile the night model (and its verifier) on `device`, the spec the model
    /// loaded on, with the night model's worker tuning. A night model that cannot be used is
    /// recorded in `record` as the reason its frames run on the model itself.
    fn load_night<'j>(
        &self,
        runtimes: &Mutex<Runtimes>,
        job: &'j Job,
        device: &str,
        record: Option<&mut ServedRun>,
    ) -> Result<Option<NightLoaded<'j>>> {
        let (Some(route), Some(record)) = (
            job.variant
                .as_ref()
                .and_then(|v| v.served.as_ref())
                .and_then(|s| s.night.as_ref()),
            record,
        ) else {
            return Ok(None);
        };
        let (njob, nvariant) = match route {
            super::super::variant::NightRoute::Model { job, variant } => (&**job, &**variant),
            super::super::variant::NightRoute::Fallback { reason, .. } => {
                record.night_fallback = Some(reason.clone());
                return Ok(None);
            }
        };
        let backend = match self.load_on(runtimes, njob, device, "the night model") {
            Ok(b) => b,
            Err(e) => {
                self.check_cancel()?;
                record.night_fallback = Some(format!("it did not load on {device}: {e:#}"));
                return Ok(None);
            }
        };
        let night_spec = backend.info().device.spec.clone();
        let verifier = match nvariant.verify.as_ref() {
            Some(v) => match self.load_on(runtimes, &v.job, &night_spec, "the verifier") {
                Ok(b) => Some(b),
                Err(e) => {
                    self.check_cancel()?;
                    record.notes.push(format!(
                        "the night model's verifier {} did not load ({e:#}): its candidates \
                         stay unverified (fail-open, as served)",
                        v.job.name
                    ));
                    None
                }
            },
            None => None,
        };
        Ok(Some(NightLoaded {
            job: njob,
            variant: nvariant,
            backend,
            verifier,
        }))
    }

    /// Compile `vjob` (the verifier of a `verify:<model>` variant, or a served model's night
    /// model or verifier: `what`) on `device` (the spec the benchmarked model loaded on; falls
    /// back like the service would), with its worker's tuning.
    fn load_on(
        &self,
        runtimes: &Mutex<Runtimes>,
        vjob: &Job,
        device: &str,
        what: &str,
    ) -> Result<Backend> {
        let spec = spec::parse(device)?;
        let candidates = lock(runtimes).plan(&spec, &vjob.path);
        let req = LoadRequest {
            path: vjob.path.clone(),
            requested: device.to_string(),
            gpu_precision: vjob.gpu_precision.clone(),
            no_cache: false,
        };
        let label = format!("{what} {}", vjob.name);
        let loaded = crate::backend::try_candidates(&label, &candidates, |cand| {
            self.check_cancel()?;
            let compiled = {
                let mut rt = lock(runtimes);
                self.reapers.check(&cand.device)?;
                let tuning =
                    crate::worker::device_tuning(vjob.concurrency.as_ref(), &rt, &cand.device);
                rt.compile_tuned(cand, &req, &tuning)?
            };
            compiled.into_backend()
        });
        self.check_cancel()?;
        loaded.with_context(|| format!("loading {what} {}", vjob.path.display()))
    }
}

/// What a compiled backend records of its tuning ([`super::RunResult::tuning`]): OpenVINO's hint as it
/// compiled, the in-flight requests it created (after its clamps) and the ONNX Runtime sessions.
fn run_tuning(backend: &Backend, tuning: &crate::profile::DeviceTuning) -> RunTuning {
    let ov = backend.info().device.runtime == Runtime::OpenVino;
    RunTuning {
        hint: ov.then(|| backend.hint_and_streams().0.as_str().to_string()),
        inflight: backend.slots(),
        ort_sessions: if ov { 1 } else { tuning.ort_sessions },
    }
}
