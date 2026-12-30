//! The report of a run that `--json` prints ([`Report`], one [`ModelReport`] per model), its warnings
//! and errors, and the banner before the tables.

use crate::benchmark::cli::apply::SuggestedRow;
use crate::benchmark::cli::search::SearchFound;
use crate::benchmark::images::ImageSet;
use crate::benchmark::report::RuntimeVersions;
use crate::benchmark::threshold::ThresholdAdvice;
use crate::benchmark::{Comparison, ModelResult, RunResult};
use crate::config_form::{DeviceChange, ProfileChange};
use anyhow::{Result, bail};
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Serialize)]
pub(in crate::benchmark::cli) struct ModelReport {
    pub(in crate::benchmark::cli) primary: RunResult,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) cpu: Option<RunResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) comparison: Option<Comparison>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) note: Option<String>,
    /// `--all-devices`: one run per runnable device option (`primary` is the recommended one, or
    /// the fastest by total p50 when none is recommended).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) all_devices: Vec<RunResult>,
    /// `--all-devices`: options that cannot run or failed for this model.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) skipped_devices: Vec<String>,
    /// `--all-devices`: the recommended device and why.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) recommended: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) recommendation: Option<String>,
    /// `--all-devices`: device whose detections the others were compared with.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) reference: Option<String>,
    /// `--all-devices`: the best confidence threshold.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) threshold: Option<ThresholdAdvice>,
}

#[derive(Debug, Clone, Serialize)]
pub(in crate::benchmark::cli) struct Report {
    pub(in crate::benchmark::cli) version: &'static str,
    pub(in crate::benchmark::cli) openvino_version: String,
    pub(in crate::benchmark::cli) available_devices: Vec<String>,
    pub(in crate::benchmark::cli) models: Vec<ModelReport>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) errors: Vec<String>,
    /// `--all-devices`: where the results were saved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) results_file: Option<String>,
    /// `--apply`: per-model device changes written to the config file.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) applied: Vec<DeviceChange>,
    /// `--apply-threshold`: per-device confidence profile changes written to the config file.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) applied_thresholds: Vec<ProfileChange>,
    /// Datasets used (ids) and warnings about them.
    pub(in crate::benchmark::cli) datasets: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) warnings: Vec<String>,
    /// Those of [`Self::warnings`] that the log has put on the terminal ([`Self::logged`]).
    #[serde(skip)]
    logged: Vec<String>,
    /// `--all-devices`: models ranked on their recommended devices.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) ranking: Vec<crate::benchmark::report::RankRow>,
    /// `--all-devices`: every combo on the default compare set judged for the goal
    /// ([`crate::benchmark::eval::compare`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) compare: Option<crate::benchmark::eval::compare::CompareView>,
    /// `--apply-threshold`: every suggestion, saved or not, with the reason.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(in crate::benchmark::cli) suggested: Vec<SuggestedRow>,
    /// `--threshold-search` of a run (nothing was stored before it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(in crate::benchmark::cli) search: Option<SearchFound>,
}

/// The banner of a table run: versions, devices, cache, datasets, iterations, then the
/// warnings and errors so far (stderr).
pub(in crate::benchmark::cli) fn print_header(
    report: &Report,
    versions: &RuntimeVersions,
    cache_dir: Option<&Path>,
    sets: &[ImageSet],
    warmup: usize,
    repeat: usize,
) {
    println!(
        "Blue Onyx Prism {} benchmark | OpenVINO {} | ONNX Runtime {} | devices {:?} | cache {}",
        report.version,
        report.openvino_version,
        versions
            .onnxruntime
            .as_deref()
            .map(|v| match &versions.onnxruntime_flavor {
                Some(f) => format!("{v} ({f})"),
                None => v.to_string(),
            })
            .unwrap_or_else(|| "not loaded".into()),
        report.available_devices,
        cache_dir
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "disabled".into())
    );
    let names: Vec<String> = sets
        .iter()
        .map(|s| {
            format!(
                "{} ({} images, {})",
                s.id,
                s.images.len(),
                s.ground_truth.describe()
            )
        })
        .collect();
    println!("datasets: {}", names.join("; "));
    println!("warmup {warmup} | {repeat} timed run(s) per image");
    report.problems().iter().for_each(|l| eprintln!("{l}"));
}

impl Report {
    /// Take in warnings that are logged, and so on the terminal already.
    pub(in crate::benchmark::cli) fn logged(&mut self, warnings: Vec<String>) {
        self.logged.extend(warnings.iter().cloned());
        self.warnings.extend(warnings);
    }

    /// The warnings and errors so far that the terminal does not have from the log, as the lines for
    /// stderr.
    pub(in crate::benchmark::cli) fn problems(&self) -> Vec<String> {
        let warnings = self.warnings.iter().filter(|w| !self.logged.contains(w));
        let warnings = warnings.map(|w| format!("warning: {w}"));
        let errors = self.errors.iter().map(|e| format!("error: {e}"));
        warnings.chain(errors).collect()
    }

    /// An empty report of a run over `sets`, with the errors and warnings so far.
    pub(in crate::benchmark::cli) fn new(
        info: crate::backend::RuntimeInfo,
        errors: Vec<String>,
        sets: &[ImageSet],
        warnings: Vec<String>,
    ) -> Self {
        Self {
            version: crate::VERSION,
            openvino_version: info.openvino_version,
            available_devices: info.available_devices,
            models: Vec::new(),
            errors,
            results_file: None,
            applied: Vec::new(),
            applied_thresholds: Vec::new(),
            datasets: sets.iter().map(|s| s.id.clone()).collect(),
            warnings,
            logged: Vec::new(),
            ranking: Vec::new(),
            compare: None,
            suggested: Vec::new(),
            search: None,
        }
    }

    /// Whether everything the run was asked for was done.
    pub(in crate::benchmark::cli) fn ok(&self) -> bool {
        self.errors.is_empty() && self.search.as_ref().is_none_or(SearchFound::ok)
    }

    /// Record a warning, printed on stderr unless `quiet`.
    pub(in crate::benchmark::cli) fn warn(&mut self, quiet: bool, w: String) {
        if !quiet {
            eprintln!("warning: {w}");
        }
        self.warnings.push(w);
    }

    /// Record an error, printed on stderr unless `quiet`.
    pub(in crate::benchmark::cli) fn error(&mut self, quiet: bool, msg: String) {
        if !quiet {
            eprintln!("error: {msg}");
        }
        self.errors.push(msg);
    }
}

/// A copy of a run for the report: the raw predictions at the lowest threshold (`eval_preds`, not
/// serialized) are only for scoring and would be held twice otherwise.
fn without_eval_preds(mut r: RunResult) -> RunResult {
    r.eval_preds = Vec::new();
    r
}

/// The `--all-devices` JSON/table view of a sweep.
pub(in crate::benchmark::cli) fn model_report(m: &ModelResult) -> Result<ModelReport> {
    let runs: Vec<RunResult> = m
        .devices
        .iter()
        .filter(|d| d.ok())
        .filter_map(|d| d.run.clone())
        .map(without_eval_preds)
        .collect();
    let mut skipped = m.skipped.clone();
    skipped.extend(
        m.devices
            .iter()
            .filter(|d| !d.ok())
            .map(|d| match (&d.error, &d.run) {
                (Some(e), _) => format!("{}: {e}", d.device),
                (None, Some(r)) => {
                    format!("{}: fell back to {}, result dropped", d.device, r.device)
                }
                (None, None) => format!("{}: did not run", d.device),
            }),
    );
    let primary = m
        .recommended
        .as_ref()
        .and_then(|rec| m.devices.iter().find(|d| &d.device == rec))
        .or_else(|| m.fastest())
        .and_then(|d| d.run.clone())
        .map(without_eval_preds);
    let Some(primary) = primary else {
        bail!(
            "no device option could run this model ({})",
            skipped.join("; ")
        );
    };
    Ok(ModelReport {
        primary,
        cpu: None,
        comparison: None,
        note: None,
        all_devices: runs,
        skipped_devices: skipped,
        recommended: m.recommended.clone(),
        recommendation: Some(m.recommendation.clone()),
        reference: m.reference.clone(),
        threshold: m.threshold.clone(),
    })
}
