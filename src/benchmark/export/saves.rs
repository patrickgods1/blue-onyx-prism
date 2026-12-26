//! The report's "Confidence threshold to save": per model and device the value a save writes
//! ([`crate::benchmark::eval::tune::suggestions`], the rule of the Benchmark page and of
//! `--apply-threshold`), or why there is none, beside the command that writes it.

use super::{Numbers, Section, Table, pct};
use crate::benchmark::eval::Goal;
use crate::benchmark::eval::tune::{Suggested, suggestions};
use crate::benchmark::grade::Weights;
use crate::benchmark::report::{BenchmarkResults, ModelResult};
use crate::benchmark::search::StoredPreds;
use crate::benchmark::variant::{is_served, owner};
use crate::config::Config;
use crate::registry::normalize_name;

/// What a save writes for the results of a report.
#[derive(Debug, Clone)]
pub struct Saves<'a> {
    suggested: Vec<Suggested>,
    /// The goal the values are picked for.
    goal: &'a Goal,
    config: &'a Config,
}

impl<'a> Saves<'a> {
    /// The suggestions of `r` for `goal`; `config` is the config a save would change.
    pub fn of(
        r: &BenchmarkResults,
        preds: Option<&StoredPreds>,
        goal: &'a Goal,
        weights: Weights,
        config: &'a Config,
    ) -> Self {
        Self {
            suggested: preds
                .map(|p| suggestions(r, p, goal, weights, None))
                .unwrap_or_default(),
            goal,
            config,
        }
    }

    /// How to write these values. The command and the page pick for the config's goal, so a report
    /// made for another one names the options that give the same picks (the speed budget does not
    /// change a pick).
    fn how(&self) -> String {
        let (g, saved) = (self.goal, &self.config.benchmark.goal);
        let mut command = "benchmark --apply-threshold".to_string();
        if g.tuning() == saved.tuning() && g.classes == saved.classes {
            return format!("`{command}` or Tune on the Benchmark page writes them");
        }
        command.push_str(&format!(" --goal {}", g.optimize_for));
        if g.optimize_for.rank_only() {
            command.push_str(&format!(" --tune-for {}", g.tune_for));
        }
        if g.classes != saved.classes {
            let classes = if g.classes.is_empty() {
                "all".to_string()
            } else {
                g.classes.join(",")
            };
            command.push_str(&format!(" --goal-classes \"{classes}\""));
        }
        format!(
            "`{command}` writes them (without these options, and on the Benchmark page, the \
             config's goal, {}, is used and the values may differ)",
            saved.describe()
        )
    }

    /// The rows of one result: a device each, or one that says why there is no value.
    fn rows(&self, m: &ModelResult) -> Vec<Vec<String>> {
        let none = |why: String| {
            let mut row = vec![m.model.clone(), "-".into(), "-".into()];
            row.resize(7, "-".into());
            row.push(why);
            vec![row]
        };
        match owner(self.config, &m.model) {
            None => return none("not in the config: nothing to save it to".into()),
            Some(o) if normalize_name(&o.effective_name()) != normalize_name(&m.model) => {
                return none(format!(
                    "{}: the threshold is saved from the run of {} itself",
                    if is_served(&m.model) {
                        "an As served result"
                    } else {
                        "a variant"
                    },
                    o.effective_name()
                ));
            }
            Some(_) => {}
        }
        let mine: Vec<&Suggested> = self
            .suggested
            .iter()
            .filter(|s| s.model == m.model)
            .collect();
        if mine.is_empty() {
            return none(
                "no stored predictions to pick from: benchmark the model again".to_string(),
            );
        }
        mine.iter()
            .map(|s| {
                let f = s.figures.as_ref().filter(|_| s.refusal.is_none());
                vec![
                    s.model.clone(),
                    s.device.clone(),
                    match (s.threshold, &s.refusal) {
                        (Some(t), None) => format!("{t:.2}"),
                        _ => "-".into(),
                    },
                    f.map_or("-".into(), |f| f.set.clone()),
                    f.map_or("-".into(), |f| f.frames.to_string()),
                    pct(f.and_then(|f| f.precision)),
                    pct(f.and_then(|f| f.recall)),
                    s.refusal
                        .clone()
                        .or_else(|| s.low_confidence.clone())
                        .unwrap_or_default(),
                ]
            })
            .collect()
    }

    /// The section of the report (None without a model).
    pub(super) fn section(&self, r: &BenchmarkResults) -> Option<Section> {
        let rows: Vec<Vec<String>> = r
            .models
            .iter()
            .filter(|m| m.error.is_none())
            .flat_map(|m| self.rows(m))
            .collect();
        (!rows.is_empty()).then(|| Section {
            heading: "Confidence threshold to save".into(),
            level: 2,
            paragraphs: vec![
                format!(
                    "For the goal {}: the confidence threshold a save writes for each model and \
                     device, picked on every frame of the set named, with its precision and recall \
                     (%) on those frames. {}.",
                    self.goal.describe(),
                    self.how()
                ),
                "The server threshold is what a model reports; Blue Iris may send its own \
                 min_confidence per request (it then replaces the server threshold for that \
                 request), and each camera's minimum confidence filters the returned objects again."
                    .into(),
            ],
            tables: vec![Table {
                title: String::new(),
                numbers: Numbers::default(),
                head: [
                    "model",
                    "device",
                    "threshold to save",
                    "picked on",
                    "frames",
                    "P",
                    "R",
                    "note",
                ]
                .map(String::from)
                .to_vec(),
                rows,
            }],
        })
    }
}
