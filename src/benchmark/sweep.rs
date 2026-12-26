//! Device sweep: run one model on every chosen device, compare each device with a CPU reference
//! and finish the `ModelResult` (recommendation, verdicts). `partial_summary` is the live view
//! while the sweep is still running.

use super::run::lock;
use super::*;

/// Which devices a sweep runs.
#[derive(Debug, Clone, Default)]
pub struct SweepOptions {
    /// Exactly these devices (an option that cannot run for the model becomes a failed row);
    /// None = every runnable option of the model's selection.
    pub devices: Option<Vec<Device>>,
    /// The device the model is configured to run on (kept when within the noise margin of the
    /// best; marked in the UI).
    pub configured: Option<String>,
    /// What the best confidence threshold optimizes.
    pub threshold_objective: threshold::Objective,
}

/// The per-image details of a device run that [`ModelResult::summary`] drops.
type RunDetails = (
    Vec<ImageRun>,
    Vec<Vec<PredBox>>,
    Option<threshold::ThresholdSweep>,
);

/// The partial result of a sweep over the filled `slots`, finished ([`ModelResult::finish`] on
/// the full runs) and returned in its [`ModelResult::summary`] form, without cloning any
/// per-image data (BM-11): the runs move into `result` for `finish`, their details are moved
/// aside while the summary is cloned, then everything moves back into `slots`.
pub(super) fn partial_summary(
    result: &mut ModelResult,
    slots: &mut [Option<DeviceResult>],
) -> ModelResult {
    let filled: Vec<usize> = (0..slots.len())
        .filter(|&i| slots.get(i).is_some_and(Option::is_some))
        .collect();
    result.devices = slots.iter_mut().filter_map(Option::take).collect();
    result.finish();
    let details: Vec<Option<RunDetails>> = result
        .devices
        .iter_mut()
        .map(|d| {
            d.run.as_mut().map(|r| {
                (
                    std::mem::take(&mut r.per_image),
                    std::mem::take(&mut r.eval_preds),
                    r.accuracy.as_mut().and_then(|a| a.sweep.take()),
                )
            })
        })
        .collect();
    let summary = result.clone();
    for (d, det) in result.devices.iter_mut().zip(details) {
        if let (Some(r), Some((per_image, eval_preds, sweep))) = (d.run.as_mut(), det) {
            r.per_image = per_image;
            r.eval_preds = eval_preds;
            if let Some(a) = r.accuracy.as_mut() {
                a.sweep = sweep;
            }
        }
    }
    for (i, d) in filled.into_iter().zip(result.devices.drain(..)) {
        if let Some(slot) = slots.get_mut(i) {
            *slot = Some(d);
        }
    }
    summary
}

/// Why a device's run failed, as its row says it. For a device that hangs (not for one refused
/// only because no reaper is free) also what saving does: a run replaces the model's whole
/// entry, so this row takes the place of what an earlier run measured there, and a later run of
/// that device alone would drop the other devices of this one.
pub(super) fn failure_text(e: &anyhow::Error) -> String {
    let why = format!("{e:#}");
    if e.downcast_ref::<crate::worker::Hung>()
        .is_some_and(crate::worker::Hung::hangs)
    {
        return format!(
            "{why}. Saving this run replaces this model's earlier results on every device (History \
             keeps them). When the device answers again, benchmark the model on all its devices, \
             not on this one alone."
        );
    }
    why
}

/// Run `job` on every chosen device, compare detections with the CPU reference device (OpenVINO
/// CPU, else ONNX Runtime CPU, whichever ran) and recommend a device. The reference CPU devices
/// run first so each later result can be judged as it arrives; the result lists devices in the
/// selection's order. `on_device` sees the partial result after each device (live progress), in
/// its [`ModelResult::summary`] form (no per-image details: BM-11). A sweep that will touch more
/// than one GPU says so in a warning first ([`service::SEVERAL_GPUS_WARNING`]): on stderr for the
/// CLI, in the log for the service.
///
/// Errors only with [`Cancelled`]; device failures are recorded in the result.
pub fn sweep(
    bench: &Bench,
    runtimes: &Mutex<Runtimes>,
    job: &Job,
    opts: &SweepOptions,
    on_device: &mut dyn FnMut(&ModelResult),
) -> Result<ModelResult> {
    sweep_with(bench, runtimes, job, opts, &mut |_| {}, on_device)
}

/// [`sweep`], calling `before_device` right before each device starts (the service's
/// breadcrumb).
pub(super) fn sweep_with(
    bench: &Bench,
    runtimes: &Mutex<Runtimes>,
    job: &Job,
    opts: &SweepOptions,
    before_device: &mut dyn FnMut(&Device),
    on_device: &mut dyn FnMut(&ModelResult),
) -> Result<ModelResult> {
    let selection = lock(runtimes).selection(Some(&job.path));
    let mut result = ModelResult::new(job, bench, opts.configured.clone());
    result.threshold_objective = opts.threshold_objective;

    // (selection order, device, label, why it cannot run).
    let mut planned: Vec<(usize, Device, String, Option<String>)> = Vec::new();
    match &opts.devices {
        None => {
            for (i, o) in selection.options.iter().enumerate() {
                if o.runnable {
                    planned.push((i, o.spec, o.label.clone(), None));
                } else {
                    result.skipped.push(format!(
                        "{}: {}",
                        o.spec,
                        o.reason.as_deref().unwrap_or("not runnable")
                    ));
                }
            }
        }
        Some(devices) => {
            for d in devices {
                match selection
                    .options
                    .iter()
                    .enumerate()
                    .find(|(_, o)| o.spec == *d)
                {
                    Some((i, o)) => {
                        let why = (!o.runnable)
                            .then(|| o.reason.clone().unwrap_or_else(|| "not runnable".into()));
                        planned.push((i, o.spec, o.label.clone(), why));
                    }
                    None => planned.push((
                        usize::MAX,
                        *d,
                        d.to_string(),
                        Some("not a device option on this machine".into()),
                    )),
                }
            }
        }
    }
    planned.sort_by_key(|p| p.0);
    let gpus: Vec<String> = planned
        .iter()
        .filter(|p| p.3.is_none() && p.1.is_gpu_like())
        .map(|p| p.1.to_string())
        .collect();
    if gpus.len() > 1 {
        tracing::warn!(
            "{}: benchmark on {}. {}",
            job.name,
            gpus.join(", "),
            service::SEVERAL_GPUS_WARNING
        );
    }
    // Run order: the reference candidates first.
    let mut order: Vec<usize> = (0..planned.len()).collect();
    order.sort_by_key(|&k| {
        REFERENCE_DEVICES
            .iter()
            .position(|r| planned.get(k).is_some_and(|p| *r == p.1))
            .unwrap_or(REFERENCE_DEVICES.len())
    });

    let mut slots: Vec<Option<DeviceResult>> = vec![None; planned.len()];
    for k in order {
        // `order` is a permutation of 0..planned.len() and `slots` has the same length.
        let (Some((_, device, label, why)), true) = (planned.get(k), k < slots.len()) else {
            continue;
        };
        let entry = match why {
            Some(reason) => DeviceResult::failed(device, label, reason.clone()),
            None => {
                before_device(device);
                match bench.run_exact(runtimes, job, *device) {
                    Ok(run) => DeviceResult::ran(device, label, run),
                    Err(e) if is_cancelled(&e) => return Err(e),
                    Err(e) => {
                        tracing::warn!(model = %job.name, device = %device, "benchmark run failed: {e:#}");
                        DeviceResult::failed(device, label, failure_text(&e))
                    }
                }
            }
        };
        if let Some(slot) = slots.get_mut(k) {
            *slot = Some(entry);
        }
        let partial = partial_summary(&mut result, &mut slots);
        on_device(&partial);
    }
    result.devices = slots.into_iter().flatten().collect();
    result.finish();
    Ok(result)
}

#[cfg(test)]
mod tests;
