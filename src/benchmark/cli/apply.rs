//! What follows once there are results, the ones a sweep just measured and the stored ones of
//! `--threshold-search` alike ([`Found`]): `--apply`, `--apply-threshold` and `--report`. Also reads the
//! stored predictions of the models a sweep did not run.
//!
//! What an option did to the config file is said model by model ([`Applied`]): "already" only when every
//! model was looked at, and the reason with each one that stayed as it was.

use super::print::print_saves;
use super::{BLUE_IRIS_NOTE, BenchArgs};
use crate::backend::spec::DeviceSpec;
use crate::benchmark::combos::Parts;
use crate::benchmark::eval::tune::{Suggested, to_save};
use crate::benchmark::export::saves::Kept;
use crate::benchmark::report::HardwareSummary;
use crate::benchmark::search::{StoredPreds, preds_path};
use crate::benchmark::{BenchmarkResults, ModelResult, current, export, find_model};
use crate::config::{Config, ModelConfig};
use crate::config_file::{Missing, edit_file};
use crate::config_form::{
    DeviceChange, ProfileChange, apply_device_thresholds, apply_model_devices,
};
use crate::registry::normalize_name;
use anyhow::Result;
use serde::Serialize;
use std::path::Path;

/// Results, and what the options need to use them.
pub(super) struct Found<'a> {
    pub(super) args: &'a BenchArgs,
    pub(super) config: &'a Config,
    pub(super) config_path: &'a Path,
    pub(super) results: &'a BenchmarkResults,
    pub(super) preds: &'a StoredPreds,
    /// The plain results: as-served and variant ones are measurements only, never applied.
    pub(super) plain: Vec<&'a ModelResult>,
    pub(super) goal: &'a crate::benchmark::eval::Goal,
    pub(super) weights: crate::benchmark::grade::Weights,
    /// The device a model runs on by a config; None: the one its result recorded.
    pub(super) device: &'a dyn Fn(&Config, &ModelConfig) -> Option<String>,
    /// How the machine the results were measured on differs from this one, if it does.
    pub(super) elsewhere: Option<String>,
    /// Why the stored predictions of earlier runs could not be read, if they could not.
    pub(super) unread: Option<String>,
    /// Whether the results are stored for a later save.
    pub(super) kept: Kept,
    /// The results are of a run this command just made, not the stored ones.
    pub(super) fresh: bool,
}

/// What [`Found::apply_and_report`] did, as `--json` prints it.
#[derive(Debug, Clone, Default, Serialize)]
pub(super) struct Done {
    /// `--apply`: per-model device changes written to the config file.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) applied: Vec<DeviceChange>,
    /// `--apply-threshold`: confidence profile changes written to the config file.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) applied_thresholds: Vec<ProfileChange>,
    /// `--apply-threshold`: every suggestion, saved or not.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) suggested: Vec<SuggestedRow>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) warnings: Vec<String>,
    /// The options that failed, and why (on stderr already). They go into the document's own errors.
    #[serde(skip)]
    pub(super) errors: Vec<String>,
}

/// One suggested confidence of `--apply-threshold`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(super) struct SuggestedRow {
    pub(super) model: String,
    pub(super) device: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) threshold: Option<f32>,
    /// Whether the config file holds it now.
    pub(super) saved: bool,
    /// Why it was not saved.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) refusal: Option<String>,
    /// Why it says little (it is saved all the same: the command asked for it).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) low_confidence: Option<String>,
}

/// How one model (on one device) came out of an option.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    Changed,
    /// The config had the value.
    Same,
    /// Left as it was, for the reason its line gives.
    Left,
}

/// What an option did to the config file.
#[derive(Debug)]
pub(super) struct Applied<C> {
    pub(super) changes: Vec<C>,
    /// One line per model (and device), in the order of the results.
    rows: Vec<(End, String)>,
}

impl<C> Applied<C> {
    /// The first line: `what` was saved, was there already, or why nothing changed.
    fn headline(&self, option: &str, what: &str, path: &Path, args: &BenchArgs) -> String {
        let path = path.display();
        let all = |end: End| self.rows.iter().all(|(e, _)| *e == end);
        if self.rows.is_empty() {
            let why = if args.search_model.is_empty() {
                "these results are all as-served or variant ones, which are never applied"
            } else {
                "no model of --search-model has a plain result (as-served and variant results are \
                 never applied)"
            };
            format!(
                "{option}: nothing to apply: {why}. Benchmark without --served (and \
                 benchmark.served in the config), or with none in --variants."
            )
        } else if !self.changes.is_empty() {
            format!("{option}: saved {what} in {path}:")
        } else if all(End::Same) {
            format!("{option}: {path} already has {what}; nothing changed:")
        } else {
            format!("{option}: nothing changed in {path}:")
        }
    }

    /// The lines of the option for a person.
    fn lines(&self, option: &str, what: &str, path: &Path, args: &BenchArgs) -> Vec<String> {
        let rows = self.rows.iter().map(|(_, text)| format!("  {text}"));
        std::iter::once(self.headline(option, what, path, args))
            .chain(rows)
            .collect()
    }

    /// The models left as they were, with the reason; the headline when there was nothing to apply.
    fn left(&self, option: &str, what: &str, path: &Path, args: &BenchArgs) -> Vec<String> {
        if self.rows.is_empty() {
            return vec![self.headline(option, what, path, args)];
        }
        let left = self.rows.iter().filter(|(e, _)| *e == End::Left);
        left.map(|(_, text)| format!("{option}: {text}")).collect()
    }
}

const NOT_CONFIGURED: &str = "it is not in the config";
const DEVICES: &str = "the recommended devices";
const CONFIDENCES: &str = "the suggested confidences";

/// The plain ones of `models` that `--search-model` names (every plain one without it).
pub(super) fn asked<'a>(
    args: &BenchArgs,
    models: impl Iterator<Item = &'a ModelResult>,
) -> Vec<&'a ModelResult> {
    let named: Vec<String> = args
        .search_model
        .iter()
        .map(|n| normalize_name(n))
        .collect();
    models
        .filter(|m| named.is_empty() || named.contains(&normalize_name(&m.model)))
        .collect()
}

/// Whether the stored result `name` is a plain one: a model of the config by that name, or a name that
/// is no `<model>+served` / `<model>+<variant>`.
pub(super) fn is_plain(config: &Config, name: &str) -> bool {
    find_model(config, name).is_some()
        || crate::benchmark::variant::owner_candidates(name).count() == 1
}

/// The device the config names for `m`. None where only a loaded runtime could tell (`auto`,
/// `force_cpu`).
pub(super) fn named_device(config: &Config, m: &ModelConfig) -> Option<String> {
    match config.device_spec_for(m) {
        Ok(DeviceSpec::Device(d)) if !config.force_cpu => Some(d.to_string()),
        _ => None,
    }
}

/// The predictions stored beside the config, for the models the sweep did not run; an error when there are
/// some that cannot be read. With `--no-save` the results are the sweep's alone: nothing is read.
pub(super) fn earlier_preds(config_path: &Path, no_save: bool) -> Result<Option<StoredPreds>> {
    if no_save {
        return Ok(None);
    }
    StoredPreds::load(&preds_path(config_path))
}

/// `--apply`: write the recommended devices of `plain` into the config file. None is written when the
/// results are of other hardware (`elsewhere`): a device named there can be another one here, or none.
fn apply_devices(
    plain: &[&ModelResult],
    elsewhere: Option<&str>,
    config_path: &Path,
) -> Result<(Applied<DeviceChange>, Config)> {
    // Under the config lock (QA-016): a page save of a running service is never undone.
    let edited = edit_file(config_path, Missing::Error, |cfg| {
        let picks: Vec<(String, Option<String>)> = plain
            .iter()
            .filter(|m| elsewhere.is_none() && find_model(cfg, &m.model).is_some())
            .filter_map(|m| Some((m.model.clone(), Some(m.recommended.clone()?))))
            .collect();
        apply_model_devices(cfg, &picks)
    })?;
    let (config, changes) = (edited.config, edited.value);
    let rows = plain
        .iter()
        .map(|m| {
            let name = &m.model;
            let key = normalize_name(name);
            let change = changes.iter().find(|c| normalize_name(&c.model) == key);
            if let (Some(_), Some(d)) = (find_model(&config, name), elsewhere) {
                let why = format!("measured on other hardware: {d}; benchmark it on this machine");
                return (End::Left, format!("{name}: unchanged ({why})"));
            }
            match (find_model(&config, name), &m.recommended, change) {
                (None, _, _) => (End::Left, format!("{name}: unchanged ({NOT_CONFIGURED})")),
                (_, None, _) => (
                    End::Left,
                    format!("{name}: unchanged ({})", m.recommendation_text()),
                ),
                (_, _, Some(c)) => (End::Changed, c.describe()),
                (_, Some(d), None) => (End::Same, format!("{name}: {d} (unchanged)")),
            }
        })
        .collect();
    Ok((Applied { changes, rows }, config))
}

/// `--apply-threshold`: write the suggested confidence of every device each config model ran on
/// (`suggested`, [`to_save`]: the Tune view's cross-validated pick for the run's goal, the same
/// rule as the web UI's Save all) into its confidence profiles (`device_thresholds`,
/// [`apply_device_thresholds`]); the model's `confidence_threshold` is left alone. A pick that must not
/// be saved (pseudo labels, a target not met on its bound, a flat curve) or that rests on images the
/// model trained on, or may have, is left alone and named; a low-confidence one is written (the command
/// asked for it) and marked. `plain`: the models asked for, each named also when it has no suggestion.
pub(super) fn apply_thresholds(
    plain: &[String],
    suggested: &[Suggested],
    config_path: &Path,
) -> Result<(Applied<ProfileChange>, Vec<SuggestedRow>)> {
    // Under the config lock (QA-016): a page save of a running service is never undone.
    let edited = edit_file(config_path, Missing::Error, |cfg| {
        let entries: Vec<(String, String, Option<f32>)> = suggested
            .iter()
            .filter(|s| s.refusal.is_none() && find_model(cfg, &s.model).is_some())
            .filter_map(|s| Some((s.model.clone(), s.device.clone(), Some(s.threshold?))))
            .collect();
        apply_device_thresholds(cfg, &entries)
    })?;
    let (config, changes) = (edited.config, edited.value);
    let mut rows = Vec::new();
    let mut out = Vec::new();
    for s in suggested {
        let on = format!("{} on {}", s.model, s.device);
        let refusal = if find_model(&config, &s.model).is_none() {
            Some(NOT_CONFIGURED.to_string())
        } else if s.threshold.is_none() && s.refusal.is_none() {
            Some("no suggestion".to_string())
        } else {
            s.refusal.clone()
        };
        let low = s
            .low_confidence
            .as_ref()
            .map(|l| format!(" ({l})"))
            .unwrap_or_default();
        let change = changes.iter().find(|c| {
            normalize_name(&c.model) == normalize_name(&s.model)
                && crate::config::same_device(&c.device, &s.device)
        });
        rows.push(match (&refusal, change, s.threshold) {
            (Some(why), _, _) => (End::Left, format!("{on}: unchanged ({why})")),
            (None, Some(c), _) => (End::Changed, format!("{}{low}", c.describe())),
            (None, None, t) => (
                End::Same,
                format!("{on}: {:.2} (unchanged){low}", t.unwrap_or_default()),
            ),
        });
        out.push(SuggestedRow {
            model: s.model.clone(),
            device: s.device.clone(),
            threshold: s.threshold,
            saved: refusal.is_none(),
            refusal,
            low_confidence: s.low_confidence.clone(),
        });
    }
    for name in plain {
        let key = normalize_name(name);
        if !suggested.iter().any(|s| normalize_name(&s.model) == key) {
            rows.push((
                End::Left,
                format!("{name}: unchanged (its benchmark kept no predictions to pick on)"),
            ));
        }
    }
    Ok((Applied { changes, rows }, out))
}

/// The filters of `--threshold-search` that were given and do not reach what `--apply-threshold` saves.
/// `--dataset` does when the run was just made (`fresh`): it chose the run's images.
fn narrowed(args: &BenchArgs, fresh: bool) -> Option<String> {
    let given: Vec<&str> = [
        ("--dataset", !fresh && !args.dataset.is_empty()),
        ("--tag", !args.tag.is_empty()),
        ("--class", !args.class.is_empty()),
        ("--search-device", args.search_device.is_some()),
        ("--iou", args.iou.is_some()),
    ]
    .iter()
    .filter_map(|&(flag, given)| given.then_some(flag))
    .collect();
    (args.threshold_search && !given.is_empty()).then(|| {
        format!(
            "{} narrow the search that is shown, not what is saved: the suggested confidences are \
             picked as on the Tune & save page",
            given.join(", ")
        )
    })
}

impl Done {
    /// Record the end of `option` if it failed.
    fn failed(&mut self, option: &str, end: Result<()>) {
        if let Err(e) = end {
            let e = format!("{option}: {e:#}");
            eprintln!("error: {e}");
            self.errors.push(e);
        }
    }

    /// Record a warning, printed on stderr unless `quiet`.
    fn warn(&mut self, quiet: bool, w: String) {
        if !quiet {
            eprintln!("warning: {w}");
        }
        self.warnings.push(w);
    }
}

/// Print the lines of an option unless `quiet`.
fn say(quiet: bool, lines: &[String]) {
    if !quiet {
        println!();
        for l in lines {
            println!("{l}");
        }
    }
}

impl Found<'_> {
    /// Do what `--apply`, `--apply-threshold` and `--report` ask, in this order (the report compares
    /// with the config as it is then), and say so on stdout unless `--json`. One that fails is said on
    /// stderr and in [`Done::errors`]; the others are done, and what was written stays in the answer.
    pub(super) fn apply_and_report(&self) -> Done {
        let args = self.args;
        let mut done = Done::default();
        if args.apply {
            let end = self.save_devices(&mut done);
            done.failed("--apply", end);
        }
        if args.apply_threshold {
            let end = self.save_thresholds(&mut done);
            done.failed("--apply-threshold", end);
        }
        if let Some(out) = &args.report {
            let end = self.write_report(out).map(|warning| {
                if !args.json {
                    println!("report written to {}", out.display());
                }
                if let Some(w) = warning {
                    done.warn(args.json, w);
                }
            });
            done.failed("--report", end);
        }
        done
    }

    /// `--apply`.
    fn save_devices(&self, done: &mut Done) -> Result<()> {
        let (args, path) = (self.args, self.config_path);
        let (applied, config) = apply_devices(&self.plain, self.elsewhere.as_deref(), path)?;
        let mut lines = applied.lines("--apply", DEVICES, path, args);
        if !applied.changes.is_empty() {
            lines.push(
                "A running server loads them on their new devices within seconds; its Config page \
                 says so when one waits for a restart."
                    .into(),
            );
        }
        if args.json {
            done.warnings
                .extend(applied.left("--apply", DEVICES, path, args));
        }
        if config.force_cpu {
            let note = "force_cpu is on in the config and overrides every per-model device";
            lines.push(format!("note: {note}"));
            if args.json {
                done.warnings.push(note.into());
            }
        }
        say(args.json, &lines);
        done.applied = applied.changes;
        Ok(())
    }

    /// The models asked for, and the suggestion of each device they ran on.
    fn suggested(&self) -> (Vec<String>, Vec<Suggested>) {
        let names: Vec<String> = self.plain.iter().map(|m| m.model.clone()).collect();
        let suggested = to_save(
            self.results,
            self.preds,
            self.goal,
            self.weights,
            Some(&names),
            &Parts::of(self.results, self.config),
        );
        (names, suggested)
    }

    /// Without `--apply-threshold`: name the values that a save writes, beside the curves' own best ones.
    pub(super) fn show_saves(&self) {
        let (_, suggested) = self.suggested();
        print_saves(&suggested, self.goal, self.config, self.kept);
    }

    /// `--apply-threshold`.
    fn save_thresholds(&self, done: &mut Done) -> Result<()> {
        let (args, path) = (self.args, self.config_path);
        let (names, suggested) = self.suggested();
        let (applied, rows) = apply_thresholds(&names, &suggested, path)?;
        let mut lines = applied.lines("--apply-threshold", CONFIDENCES, path, args);
        if !applied.changes.is_empty() {
            lines.push(
                "A running server applies them from the file within seconds (no restart needed); a \
                 device without a profile keeps the model's threshold."
                    .into(),
            );
        }
        if args.json {
            done.warnings
                .extend(applied.left("--apply-threshold", CONFIDENCES, path, args));
        }
        if let Some(n) = narrowed(args, self.fresh) {
            lines.push(format!("note: {n}."));
            if args.json {
                done.warnings.push(n);
            }
        }
        lines.push(BLUE_IRIS_NOTE.into());
        say(args.json, &lines);
        done.applied_thresholds = applied.changes;
        done.suggested = rows;
        if let Some(d) = &self.elsewhere {
            done.warn(
                args.json,
                format!(
                    "--apply-threshold: {}",
                    HardwareSummary::picked_elsewhere(d)
                ),
            );
        }
        Ok(())
    }

    /// `--report`: write the standalone report of the results, compared with the config file as it is
    /// now. When the file cannot be read, with the config this command began with, and a warning.
    fn write_report(&self, out: &Path) -> Result<Option<String>> {
        let (config, warning) = match Config::load_if_there(self.config_path) {
            Ok(c) => (c.unwrap_or_else(|| self.config.clone()), None),
            Err(e) => (
                self.config.clone(),
                Some(format!(
                    "the report compares with the config as it was when this command began: {e:#}"
                )),
            ),
        };
        let now = current::from_config(&config, &|m| (self.device)(&config, m), &|_| None);
        let mut view = self.results.clone();
        current::rebase(&mut view, Some(self.preds), &now);
        let saves = export::Saves::of(&view, Some(self.preds), self.goal, self.weights, &config)
            .unreadable(self.unread.clone())
            .kept(self.kept);
        export::write(&view, &saves, out)?;
        Ok(warning)
    }
}

#[cfg(test)]
mod tests;
