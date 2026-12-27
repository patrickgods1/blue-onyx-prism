//! Drop a removed model's benchmark results: its entry in `benchmark.json` (and the image sets
//! only it used), its stored predictions in `benchmark-preds.json` and its history in
//! `benchmark-history.json`, so the Benchmark page stops listing a model that is gone. The
//! model's variants go with it: its `<model>+served` results always, and CLI variant results
//! `<model>+<variant>` unless that full name is a model still in the config (model names may
//! contain `+`, so a bare prefix rule would drop another model's results).

use super::history::{self, History};
use super::report::{BenchmarkResults, load_or_move_aside};
use super::search::StoredPreds;
use crate::registry::normalize_name;
use anyhow::Result;
use std::collections::HashSet;
use std::path::Path;

/// What [`forget_model`] dropped.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Forgotten {
    pub results: bool,
    pub preds: usize,
    pub history: usize,
    /// Why the predictions file could not be looked at or saved (logged): it stays, the rest is
    /// dropped. The next run that can read it drops the predictions of a model without results.
    pub preds_left: Option<String>,
}

impl Forgotten {
    pub fn any(&self) -> bool {
        self.results || self.preds > 0 || self.history > 0
    }
}

/// Normalized names of the models in `config`, the `keep` set of [`forget_model`].
pub fn configured_names(config: &crate::config::Config) -> HashSet<String> {
    config.models.iter().map(|m| m.key()).collect()
}

/// Drop model `name` (normalized match) from the results file `results_file` and the
/// predictions and history files beside it, with its `+served` entry and its `+<variant>`
/// entries whose full normalized name is not in `keep` (the models still in the config).
/// Files without the model are not rewritten; a missing file is nothing to drop. What a rewrite
/// would lose of the other models (an entry this version cannot read) is copied aside first. A
/// results file that does not load stays as it is and fails the call; a predictions file that
/// cannot be read stays too, but the rest is dropped ([`Forgotten::preds_left`]).
pub fn forget_model(results_file: &Path, name: &str, keep: &HashSet<String>) -> Result<Forgotten> {
    let key = normalize_name(name);
    let same = |m: &str| {
        let full = normalize_name(m);
        if full == key || normalize_name(super::variant::base_name(m)) == key {
            return true;
        }
        // `<model>+<variant>`: some `+` splits the name into the model and a variant.
        !keep.contains(&full)
            && m.match_indices('+')
                .any(|(at, _)| m.get(..at).is_some_and(|b| normalize_name(b) == key))
    };
    let mut out = Forgotten::default();
    // One load-modify-save of the results files at a time.
    let _held = super::results_io::lock(results_file, super::results_io::Holder::Writer)?;

    // Loaded for a merge only when there is something to save: that load may move a file aside.
    let listed = BenchmarkResults::load(results_file)?
        .is_some_and(|r| r.models.iter().any(|m| same(&m.model)));
    if listed && let (Some(mut r), _) = BenchmarkResults::load_for_merge(results_file)? {
        r.models.retain(|m| !same(&m.model));
        r.retain_referenced_sets();
        r.save(results_file)?;
        out.results = true;
    }

    let preds_file = results_file.with_file_name(super::search::PREDS_FILE);
    match forget_preds(&preds_file, same) {
        Ok(n) => out.preds = n,
        Err(e) => {
            tracing::warn!("the stored predictions of '{name}' were not dropped: {e:#}");
            out.preds_left = Some(format!("{e:#}"));
        }
    }

    let history_file = history::history_path(results_file);
    if history_file.is_file() {
        let (n, _) = History::update(&history_file, None, |h| {
            let before: usize = h.models.values().map(Vec::len).sum();
            h.models.retain(|k, _| !same(k));
            Ok(before - h.models.values().map(Vec::len).sum::<usize>())
        })?;
        out.history = n;
    }
    Ok(out)
}

/// Drop the stored runs of the models `same` names; returns how many.
fn forget_preds(preds_file: &Path, same: impl Fn(&str) -> bool) -> Result<usize> {
    let (Some(mut p), _) = load_or_move_aside(preds_file, StoredPreds::load_counted)? else {
        return Ok(0);
    };
    let before = p.runs.len();
    p.runs.retain(|r| !same(&r.model));
    let dropped = before - p.runs.len();
    if dropped > 0 {
        p.save(preds_file)?;
    }
    Ok(dropped)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forgets_the_model_everywhere_and_keeps_the_others() {
        let dir = crate::test_dirs::TempDir::new("forget");
        let results = dir.join("benchmark.json");
        let model = |name: &str, sets: &[&str]| {
            let mut m = super::super::report::ModelResult::failed(name, "m.onnx", "x".into());
            m.datasets = sets.iter().map(|s| s.to_string()).collect();
            m
        };
        let mut r = BenchmarkResults::new(
            Default::default(),
            Default::default(),
            vec![
                model("keep", &["a"]),
                model("keep+served", &["a"]),
                model("gone-12", &["a"]),
                model("gone-1+x", &["a"]),
                model("Gone-1", &["a", "heldout-gone-1"]),
                model("Gone-1+served", &["a"]),
                model("gone-1+CLAHE", &["a", "heldout-gone-1"]),
            ],
        );
        r.image_sets = ["a", "heldout-gone-1"]
            .iter()
            .map(|id| {
                serde_json::from_value(serde_json::json!({"id": id, "kind": "dir", "ground_truth": {"kind": "manifest"}, "images": []}))
                    .unwrap()
            })
            .collect();
        r.save(&results).unwrap();
        let preds = dir.join(super::super::search::PREDS_FILE);
        std::fs::write(
            &preds,
            serde_json::json!({"version": "1", "runs": [
                {"model": "keep", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
                {"model": "gone-1", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
                {"model": "gone-1+served", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
                {"model": "gone-1+clahe", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
                {"model": "gone-1+x", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
                {"model": "keep+served", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
            ]})
            .to_string(),
        )
        .unwrap();
        let entry = |m: &str| serde_json::json!([{"run_id": "r1", "model": m}]);
        let history = history::history_path(&results);
        std::fs::write(
            &history,
            serde_json::json!({"version": 1, "models": {
                "keep": entry("keep"), "keep+served": entry("keep+served"),
                "gone-12": entry("gone-12"), "gone-1+x": entry("gone-1+x"),
                "Gone-1": entry("Gone-1"), "gone-1+served": entry("gone-1+served"),
                "gone-1+clahe": entry("gone-1+clahe"),
            }})
            .to_string(),
        )
        .unwrap();
        // `gone-1+x` is a model of its own that stays configured.
        let keep: HashSet<String> = ["keep", "gone-1+x"]
            .iter()
            .map(|n| normalize_name(n))
            .collect();

        let f = forget_model(&results, "gone-1", &keep).unwrap();
        assert!(f.results);
        assert_eq!(f.preds, 3);
        assert_eq!(f.history, 3);
        let r = BenchmarkResults::load(&results).unwrap().unwrap();
        let names: Vec<&str> = r.models.iter().map(|m| m.model.as_str()).collect();
        assert_eq!(names, ["keep", "keep+served", "gone-12", "gone-1+x"]);
        let sets: Vec<&str> = r.image_sets.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(sets, ["a"]);
        let p = StoredPreds::load(&preds).unwrap().unwrap();
        let kept: Vec<&str> = p.runs.iter().map(|r| r.model.as_str()).collect();
        assert_eq!(kept, ["keep", "gone-1+x", "keep+served"]);
        let h = History::load(&history).unwrap().unwrap();
        let kept: Vec<&String> = h.models.keys().collect();
        assert_eq!(kept, ["gone-1+x", "gone-12", "keep", "keep+served"]);
        // Nothing left to drop: nothing rewritten.
        assert!(!forget_model(&results, "gone-1", &keep).unwrap().any());
    }

    /// The asides of file `name` in `dir`.
    fn asides(dir: &Path, name: &str) -> Vec<std::path::PathBuf> {
        crate::json_aside::asides(&dir.join(name), super::super::report::ASIDE_TAG)
    }

    /// `benchmark.json` with a result of each of `names`, the history of each and no predictions.
    fn saved(dir: &Path, names: &[&str]) -> std::path::PathBuf {
        let results = dir.join("benchmark.json");
        let models = names
            .iter()
            .map(|n| super::super::report::ModelResult::failed(n, "m.onnx", "x".into()))
            .collect();
        BenchmarkResults::new(Default::default(), Default::default(), models)
            .save(&results)
            .unwrap();
        let models: serde_json::Map<String, serde_json::Value> = names
            .iter()
            .map(|n| {
                let runs = serde_json::json!([{"run_id": "r1", "model": n}]);
                (n.to_string(), runs)
            })
            .collect();
        std::fs::write(
            history::history_path(&results),
            serde_json::json!({"version": 1, "models": models}).to_string(),
        )
        .unwrap();
        results
    }

    /// Removing one model used to lose what this version could not read of the others.
    #[test]
    fn what_does_not_load_of_another_model_is_copied_aside() {
        let dir = crate::test_dirs::TempDir::new("forget-later");
        let results = saved(&dir, &["gone", "later"]);
        let mut v: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&results).unwrap()).unwrap();
        v["models"][1]["devices"] = "of a later version".into();
        let before = v.to_string();
        std::fs::write(&results, &before).unwrap();
        let preds = dir.join(super::super::search::PREDS_FILE);
        let preds_before = serde_json::json!({"version": "1", "runs": [
            {"model": "gone", "device": "ort:cpu", "configured": 0.5, "eval_confidence": 0.05},
            {"model": "later", "device": 7},
        ]})
        .to_string();
        std::fs::write(&preds, &preds_before).unwrap();

        // A model that is in neither file changes neither.
        assert!(
            !forget_model(&results, "other", &HashSet::new())
                .unwrap()
                .any()
        );
        assert_eq!(std::fs::read_to_string(&results).unwrap(), before);
        assert!(asides(&dir, "benchmark.json").is_empty());

        let f = forget_model(&results, "gone", &HashSet::new()).unwrap();
        assert_eq!((f.results, f.preds, f.history), (true, 1, 1));
        for (name, whole) in [
            ("benchmark.json", &before),
            (super::super::search::PREDS_FILE, &preds_before),
        ] {
            let kept = asides(&dir, name);
            assert_eq!(kept.len(), 1, "{name}");
            assert_eq!(&std::fs::read_to_string(&kept[0]).unwrap(), whole, "{name}");
        }
    }

    /// Predictions that do not load no longer end the removal before the history: damaged ones are
    /// set aside, and ones that cannot be read stay and are reported.
    #[test]
    fn predictions_that_do_not_load_leave_no_history_behind() {
        for damaged in [true, false] {
            let dir = crate::test_dirs::TempDir::new("forget-preds");
            let results = saved(&dir, &["gone", "keep"]);
            let preds = dir.join(super::super::search::PREDS_FILE);
            if damaged {
                std::fs::write(&preds, "{nope").unwrap();
            } else {
                // A folder in the file's place cannot be read on any system.
                std::fs::create_dir(&preds).unwrap();
            }
            let got = forget_model(&results, "gone", &HashSet::new()).unwrap();
            assert!(got.results);
            assert_eq!((got.preds, got.history), (0, 1));
            if damaged {
                assert_eq!(got.preds_left, None);
                assert_eq!(asides(&dir, super::super::search::PREDS_FILE).len(), 1);
            } else {
                let e = got.preds_left.unwrap();
                assert!(e.contains("cannot be read"), "{e}");
                assert!(preds.is_dir());
            }
            let h = History::load(&history::history_path(&results))
                .unwrap()
                .unwrap();
            assert_eq!(h.models.keys().collect::<Vec<_>>(), ["keep"]);
        }
    }

    /// The pages say what is wrong with a damaged results file; removing a model must not turn
    /// that into "no results yet".
    #[test]
    fn a_damaged_results_file_stays_where_it_is() {
        let dir = crate::test_dirs::TempDir::new("forget-damaged");
        let results = saved(&dir, &["gone"]);
        std::fs::write(&results, "{nope").unwrap();
        assert!(forget_model(&results, "gone", &HashSet::new()).is_err());
        assert_eq!(std::fs::read_to_string(&results).unwrap(), "{nope");
        assert!(asides(&dir, "benchmark.json").is_empty());
    }
}
