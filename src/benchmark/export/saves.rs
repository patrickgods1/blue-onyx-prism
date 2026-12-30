//! The report's "Confidence threshold to save": per model and device the value that Tune on the
//! Benchmark page saves ([`crate::benchmark::eval::tune::to_save`]), or why there is none, and
//! how to save it ([`Kept::how`]; [`how_to_save`]: `--apply-threshold` picks by the same rule, from the stored results
//! with `--threshold-search`, else from a new run).

use super::{Numbers, Section, Table, pct};
use crate::benchmark::combos::Parts;
use crate::benchmark::eval::Goal;
use crate::benchmark::eval::tune::{Suggested, to_save};
use crate::benchmark::grade::Weights;
use crate::benchmark::report::{BenchmarkResults, ModelResult};
use crate::benchmark::search::StoredPreds;
use crate::benchmark::variant::{is_served, owner};
use crate::config::Config;
use crate::registry::normalize_name;

/// Whether the results of a run, and the predictions a save picks from, are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kept {
    #[default]
    Stored,
    /// `--no-save`.
    NotSaved,
    /// The results are saved, this run's predictions are not (the write failed): what the file holds
    /// is of an earlier run.
    PredictionsNotSaved,
}

impl Kept {
    /// Of a run with `--no-save`, or whose predictions were (not) written ([`super::super::save::Saved`]).
    pub(crate) fn of(no_save: bool, preds_saved: bool) -> Self {
        match (no_save, preds_saved) {
            (true, _) => Self::NotSaved,
            (false, true) => Self::Stored,
            (false, false) => Self::PredictionsNotSaved,
        }
    }

    /// How the values are saved, or why neither the page nor another command can save them: what is
    /// stored then is another run, whose values are not these.
    pub(crate) fn how(self, goal: &Goal, saved: &Goal) -> String {
        match self {
            Self::Stored => how_to_save(goal, saved),
            Self::NotSaved => "These results were not saved (--no-save), so neither the Benchmark \
                               page nor another command has them."
                .into(),
            Self::PredictionsNotSaved => {
                "The predictions of this run could not be stored, so neither the Benchmark page nor \
                 another command can save the values of the models it ran: benchmark them again."
                    .into()
            }
        }
    }
}

/// How the suggestions for `goal` are saved, as sentences; `saved` is the config's goal. Tune saves
/// the values themselves on the images they were picked on (each model's own default set; it opens on the
/// one most models share), and so does the command from the stored results; without `--threshold-search`
/// it benchmarks again and saves what that run picks. For another goal than the config's it names the
/// options that pick for it (the speed budget does not change a pick). It says when `--config` is needed
/// and not its path: a report is a file people pass on.
pub(crate) fn how_to_save(goal: &Goal, saved: &Goal) -> String {
    let mut command = "benchmark --threshold-search --apply-threshold".to_string();
    let same = goal.tuning() == saved.tuning() && goal.classes == saved.classes;
    if !same {
        command.push_str(&format!(" --goal {}", goal.optimize_for));
        if goal.optimize_for.rank_only() {
            command.push_str(&format!(" --tune-for {}", goal.tune_for));
        }
        if goal.classes != saved.classes {
            let classes = if goal.classes.is_empty() {
                "all".to_string()
            } else {
                goal.classes.join(",")
            };
            command.push_str(&format!(" --goal-classes \"{classes}\""));
        }
    }
    let chosen = if same {
        "the images they were picked on are chosen there".to_string()
    } else {
        format!(
            "this goal (the config's is {}) and the images they were picked on are chosen there",
            saved.describe()
        )
    };
    format!(
        "Tune on the Benchmark page saves these values when {chosen}; it asks before it saves a \
         low-confidence one. `{command}` saves them from the stored results, those of every stored model \
         unless --search-model names some. It needs `--config FILE` when these results are not those of \
         the config file beside the program, as with an installed service. Without --threshold-search it \
         benchmarks again, on the config's datasets unless --dataset names others (--max-images counts \
         too), and saves what that run picks."
    )
}

/// What a save writes for the results of a report.
#[derive(Debug, Clone)]
pub struct Saves<'a> {
    suggested: Vec<Suggested>,
    /// Why some of the stored predictions are missing ([`Self::unreadable`]).
    unreadable: Option<String>,
    /// Whether the values can still be saved ([`Self::kept`]).
    kept: Kept,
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
                .map(|p| to_save(r, p, goal, weights, None, &Parts::of(r, config)))
                .unwrap_or_default(),
            unreadable: None,
            kept: Kept::Stored,
            goal,
            config,
        }
    }

    /// The stored predictions, or those of earlier runs, could not be read (`why`): a result
    /// without a value says so, not that it has none stored.
    pub fn unreadable(mut self, why: Option<String>) -> Self {
        self.unreadable = why;
        self
    }

    /// Whether the results are stored (without this call: they are).
    pub fn kept(mut self, kept: Kept) -> Self {
        self.kept = kept;
        self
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
            return none(match &self.unreadable {
                Some(why) => format!("the stored predictions could not be read: {why}"),
                None => "no stored predictions to pick from: benchmark the model again".into(),
            });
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
        // Without a value there is nothing to say on saving it.
        let how = if rows.iter().any(|r| r.get(2).is_some_and(|v| v != "-")) {
            format!(" {}", self.kept.how(self.goal, &self.config.benchmark.goal))
        } else {
            String::new()
        };
        (!rows.is_empty()).then(|| Section {
            heading: "Confidence threshold to save".into(),
            level: 2,
            paragraphs: vec![
                format!(
                    "For the goal {}: the suggested confidence threshold of each model and device, \
                     picked on every frame of the set named, with its precision and recall (%) on \
                     those frames.{how}",
                    self.goal.describe(),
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
