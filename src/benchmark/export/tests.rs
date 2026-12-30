//! Tests of the saved reports ([`super`]): Markdown and HTML, escaping, the sortable tables, the
//! burst test and the threshold sections.

use super::*;
use crate::benchmark::eval::Goal;
use crate::benchmark::eval::tune::suggestions;
use crate::benchmark::search::StoredPreds;
use crate::config::{Config, ModelConfig};

/// The reports of `r` where nothing can be saved: no stored predictions, an empty config.
fn md_of(r: &BenchmarkResults) -> String {
    let (goal, config) = (Goal::default(), Config::default());
    markdown(r, &Saves::of(r, None, &goal, Default::default(), &config))
}

fn html_of(r: &BenchmarkResults) -> String {
    let (goal, config) = (Goal::default(), Config::default());
    html(r, &Saves::of(r, None, &goal, Default::default(), &config))
}

/// A config with the models `names`.
fn config_of(names: &[&str]) -> Config {
    let model = |n: &&str| ModelConfig {
        name: Some((*n).to_string()),
        path: format!("{n}.onnx").into(),
        ..Default::default()
    };
    Config {
        models: names.iter().map(model).collect(),
        ..Default::default()
    }
}

/// The report names the classes AP and the macro ROC AUC average.
#[test]
fn accuracy_paragraphs_name_the_averaged_classes() {
    use super::super::metrics::{ApBasis, Summary};
    let run = super::super::report::test_support::run("openvino:cpu", 10.0, vec![]);
    let basis = |classes: &[&str], fell_back: bool| ApBasis {
        min_gt: 20,
        classes: classes.iter().map(|c| c.to_string()).collect(),
        fell_back,
    };
    let a = AccuracyReport {
        ground_truth: "ground truth".into(),
        relative: false,
        classes: vec!["person".into(), "car".into(), "dog".into()],
        threshold: 0.5,
        overall: Summary {
            ap_basis: Some(basis(&["person", "car"], false)),
            ..Default::default()
        },
        by_dataset: vec![],
        by_tag: vec![],
        all_classes: None,
        sweep: None,
        frame_roc: Some(super::super::roc::FrameRoc {
            auc_basis: Some(basis(&["person", "dog"], true)),
            ..Default::default()
        }),
    };
    let (mut paragraphs, mut tables) = (Vec::new(), Vec::new());
    accuracy_tables(&run, &a, &mut paragraphs, &mut tables);
    let text = paragraphs.join("\n");
    assert!(
        text.contains(
            "AP50 and AP50-95 average over person, car (\u{2265} 20 objects each); classes \
                 with fewer objects are scored in the By class table only."
        ),
        "{text}"
    );
    assert!(
        text.contains(
            "The macro ROC AUC averages every class: none had 20 objects (counted in frames \
                 with the class)."
        ),
        "{text}"
    );
    assert!(
        grades_section(AccuracyMetric::Ap50).paragraphs[2]
            .contains("at least 20 ground-truth objects")
    );
}

/// A device's burst test is a table of the model's section (and its failure a row that
/// says why); a model without one has no such table.
#[test]
fn the_report_shows_the_burst_test() {
    use super::super::burst::BurstResult;
    use super::super::report::test_support::{dev, model, scene};
    let mut d = dev("openvino:cpu", 20.0, scene());
    let mut b = BurstResult {
        cameras: 8,
        images: 4,
        interval_ms: 500,
        bursts: 3,
        requests: 96,
        answered: 94,
        triggers: 24,
        triggers_incomplete: 2,
        max_queue_depth: 12,
        ..BurstResult::default()
    };
    b.latency_ms.p95 = 480.0;
    b.trigger_ms.p95 = 1600.0;
    b.refused.insert("queue_full".into(), 2);
    d.run.as_mut().unwrap().burst = Some(b.clone());
    let mut failed = dev("ort:coreml", 10.0, scene());
    failed.run.as_mut().unwrap().burst = Some(BurstResult {
        error: Some("its worker did not load on ort:coreml".into()),
        ..b
    });
    let mut silent = dev("ort:cpu", 10.0, scene());
    silent.run.as_mut().unwrap().burst = Some(BurstResult {
        answered: 0,
        triggers_incomplete: 24,
        refused: [("queue_full".to_string(), 90), ("timeout".to_string(), 6)].into(),
        max_queue_depth: 15,
        ..failed.run.as_ref().unwrap().burst.clone().unwrap()
    });
    silent.run.as_mut().unwrap().burst.as_mut().unwrap().error = None;
    let m = model(vec![d, failed, silent], None);
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m]);
    let md = md_of(&r);
    assert!(md.contains("Burst test (ms)"), "{md}");
    // Requests sent and none answered: measured, with no time to show.
    assert!(
        md.contains(
            "| 96 | no answer | no answer | no answer | \\- | \\- | 96 (queue_full 90, timeout 6) \
                 | 15 |"
        ),
        "{md}"
    );
    assert!(md.contains("8 x 4 x 500 ms"), "{md}");
    assert!(
        md.contains("| 480.0 |") && md.contains("| 1600.0 |"),
        "{md}"
    );
    assert!(md.contains("2 (queue_full 2)"), "{md}");
    assert!(
        md.contains("not measured: its worker did not load on ort:coreml"),
        "{md}"
    );
    assert!(html_of(&r).contains("Burst test (ms)"));
    let plain = model(vec![dev("openvino:cpu", 20.0, scene())], None);
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![plain]);
    assert!(!md_of(&r).contains("Burst test"));
}

#[test]
fn reports_render_and_escape() {
    let mut m = ModelResult::failed("<b>m</b>", "m.onnx", "file | missing".into());
    m.datasets = vec!["sample".into()];
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m])
        .with_sets(&[super::super::images::ImageSet::sample()]);
    let md = md_of(&r);
    assert!(md.starts_with("# Blue Onyx Prism benchmark report"));
    assert!(md.contains("## &lt;b&gt;m&lt;/b&gt;"), "{md}");
    assert!(!md.contains("<b>"), "{md}");
    assert!(md.contains("Not benchmarked: file | missing"));
    // BM-08: block syntax, inline HTML and newlines in untrusted text are neutralized.
    assert_eq!(md_text("# a\nb <c> & d"), "\\# a b &lt;c&gt; &amp; d");
    assert_eq!(md_text("  * list"), "  \\* list");
    assert_eq!(md_text("plain * mid"), "plain * mid");
    // QA-060: no image or link mid-text either.
    assert_eq!(
        md_text("dir:/x/![a](http://h/i.png) [l](http://h)"),
        "dir:/x/!\\[a](http://h/i.png) \\[l](http://h)"
    );
    assert_eq!(md_cell("e [x](u)"), "e \\[x](u)");
    // The text's own backslash cannot undo the escape; a Windows path stays readable.
    assert_eq!(md_text("a \\[x](u)"), "a \\\\\\[x](u)");
    assert_eq!(md_text("C:\\models\\m.onnx"), "C:\\models\\m.onnx");
    assert_eq!(md_cell("a \\| b"), "a \\\\\\| b");
    assert_eq!(md_cell("| x"), "\\| x");
    assert!(md.contains("| sample (Embedded sample"), "{md}");
    assert!(md.contains("How grades are computed"));
    let h = html_of(&r);
    assert!(h.contains("&lt;b&gt;m&lt;/b&gt;") && !h.contains("<b>m</b>"));
    assert!(h.contains("prefers-color-scheme"));
    let dir = crate::test_dirs::TempDir::new("rep");
    let (goal, config) = (Goal::default(), Config::default());
    let saves = Saves::of(&r, None, &goal, Default::default(), &config);
    write(&r, &saves, &dir.join("r.md")).unwrap();
    write(&r, &saves, &dir.join("r.HTML")).unwrap();
    assert!(write(&r, &saves, &dir.join("r.txt")).is_err());
}

/// The HTML report's tables sort opened from disk: the sorter is inlined, every table has
/// its own `data-sort` key, the ranking table's numbers carry `data-v` (its rows stay in rank
/// order); Markdown is unchanged by it.
#[test]
fn the_html_report_sorts_its_tables() {
    use super::super::report::test_support::{graded, model};
    let mut a = model(vec![graded("openvino:cpu", 12.5, Some(0.9))], None);
    a.model = "first".into();
    let mut b = model(vec![graded("openvino:cpu", 40.0, Some(0.3))], None);
    b.model = "second".into();
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![b, a]);
    let h = html_of(&r);
    assert!(h.contains("<script>\n"), "the sorter is inline");
    assert!(h.contains("root.PrismSort = {"));
    assert!(h.contains("\n</script></body></html>\n"));
    // Nothing inside the script closes it early.
    let script = h.split("<script>").nth(1).unwrap();
    assert_eq!(
        script.matches("</").count(),
        3,
        "</script></body></html> only"
    );
    assert!(script.contains("PrismSort.attach"));
    assert!(h.contains("<table data-sort=\"report-1\">"));
    assert!(
        h.contains("<th data-sort-first=\"desc\">overall</th>"),
        "{h}"
    );
    let ranking = h
        .split("Best model for this machine")
        .nth(1)
        .and_then(|s| s.split("</table>").next())
        .unwrap();
    assert!(ranking.contains("<th>#</th>"));
    assert!(
        ranking.contains("<td data-v=\"1\">1</td><td>first</td>"),
        "{ranking}"
    );
    assert!(
        ranking.contains("<td data-v=\"2\">2</td><td>second</td>"),
        "{ranking}"
    );
    assert!(
        ranking.contains("<td data-v=\"12.5\">12.5</td>"),
        "{ranking}"
    );
    assert!(ranking.find("first").unwrap() < ranking.find("second").unwrap());
    let md = md_of(&r);
    assert!(!md.contains("data-v") && !md.contains("<script"), "{md}");
    assert!(md.contains("| 1 | first |"), "{md}");
}

/// F3: "Best" only when every ranked model ran on the same images with the same labels and trained on
/// none of them.
#[test]
fn best_is_said_only_of_models_on_the_same_images() {
    use super::super::report::best_text;
    use super::super::report::test_support::{graded, model};
    let named = |name: &str, p50: f64| {
        let mut m = model(vec![graded("openvino:cpu", p50, Some(0.9))], None);
        m.model = name.into();
        m
    };
    let text = |change: &dyn Fn(&mut ModelResult)| {
        let mut b = named("b", 40.0);
        change(&mut b);
        let r = BenchmarkResults::new(
            Default::default(),
            Default::default(),
            vec![named("a", 10.0), b],
        );
        let t = best_text(&r.models, &r.ranking());
        assert!(md_of(&r).contains(&t), "the report says it: {t}");
        t
    };
    let fair = "Best: a on openvino:cpu.";
    assert_eq!(text(&|_| {}), fair);
    assert_eq!(text(&|m| m.trained_on_share = Some(0.0)), fair);
    let changes: [&dyn Fn(&mut ModelResult); 4] = [
        &|m| m.datasets = vec!["coco-cctv".into()],
        &|m| m.images += 1,
        &|m| m.trained_on_share = Some(0.2),
        &|m| {
            m.left_out = Some(super::super::report::LeftOut {
                set: "cameras".into(),
                frames: 1,
                trained: 1,
                validated: 0,
                unknown: None,
            });
        },
    ];
    for (i, change) in changes.iter().enumerate() {
        let t = text(change);
        assert!(!t.contains("Best:"), "{i}: {t}");
        assert!(t.contains("on the same frames"), "{i}: {t}");
    }
    // Labels corrected between two saved models. One that recorded none (an older version) is judged as
    // before, also between two that differ.
    let labelled = |prints: &[Option<&str>]| {
        let models = prints.iter().zip(["a", "b", "c"]).map(|(print, name)| {
            let mut m = named(name, if name == "a" { 10.0 } else { 40.0 });
            m.label_prints = print
                .map(|p| ("cameras".to_string(), p.to_string()))
                .into_iter()
                .collect();
            m
        });
        let r = BenchmarkResults::new(Default::default(), Default::default(), models.collect());
        best_text(&r.models, &r.ranking())
    };
    assert_eq!(labelled(&[Some("l1"), Some("l1")]), fair);
    assert_eq!(labelled(&[Some("l1"), None]), fair);
    for prints in [
        &[Some("l1"), Some("l2")][..],
        &[Some("l1"), None, Some("l2")][..],
    ] {
        let t = labelled(prints);
        assert!(
            t.starts_with("These models were scored on different images or labels, or on frames"),
            "{t}"
        );
    }
    // A model whose training lists do not read may have trained on them too, also when both ran on
    // the same frames.
    let both = |unknown: Option<&str>| {
        let models = [("a", 10.0), ("b", 40.0)].map(|(name, p50)| {
            let mut m = named(name, p50);
            m.left_out = Some(super::super::report::LeftOut {
                set: "cameras".into(),
                frames: 0,
                trained: 0,
                validated: 0,
                unknown: unknown.map(str::to_string),
            });
            m
        });
        let r = BenchmarkResults::new(Default::default(), Default::default(), Vec::from(models));
        best_text(&r.models, &r.ranking())
    };
    assert_eq!(both(None), fair);
    assert!(!both(Some("train.txt does not read")).contains("Best:"));
    // A trained model beside one without a record: both ran on every frame, unless its lists do not read.
    let beside = |frames: usize, unknown: Option<&str>| {
        text(&|m| {
            m.left_out = Some(super::super::report::LeftOut {
                set: "cameras".into(),
                frames,
                trained: frames,
                validated: 0,
                unknown: unknown.map(str::to_string),
            });
        })
    };
    assert_eq!(beside(0, None), fair);
    assert!(!beside(0, Some("train.txt does not read")).contains("Best:"));
    // Two trained models that left the same frames out, split otherwise into training and validation: the
    // same images, which only their recorded labels can tell.
    let split = |prints: [Option<&str>; 2]| {
        let models = [("a", 10.0, 6), ("b", 40.0, 7)].into_iter().zip(prints);
        let models = models.map(|((name, p50, trained), print)| {
            let mut m = named(name, p50);
            m.left_out = Some(super::super::report::LeftOut {
                set: "cameras".into(),
                frames: 8,
                trained,
                validated: 8 - trained,
                unknown: None,
            });
            if let Some(p) = print {
                m.label_prints.insert("cameras".into(), p.into());
            }
            m
        });
        let r = BenchmarkResults::new(Default::default(), Default::default(), models.collect());
        best_text(&r.models, &r.ranking())
    };
    assert_eq!(split([Some("l1"), Some("l1")]), fair);
    for prints in [[Some("l1"), Some("l2")], [Some("l1"), None], [None, None]] {
        assert!(!split(prints).contains("Best:"), "{prints:?}");
    }
    // One model alone has nothing to be compared with.
    let mut m = named("a", 10.0);
    m.trained_on_share = Some(0.2);
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m]);
    assert_eq!(best_text(&r.models, &r.ranking()), fair);
}

/// None is the best where no model finds anything (one that was not scored changes nothing), nor
/// where none was scored; one model alone has no order.
#[test]
fn the_fastest_model_is_not_called_the_best() {
    use super::super::report::best_text;
    use super::super::report::test_support::{graded, graded_auc, model};
    use crate::benchmark::grade::AccuracyMetric::{self, Ap50, RocAuc};
    let nothing = "No model here has an accuracy above 0, so none is the best.";
    let guessing =
        "No model here does better than guessing (a ROC AUC above 50.0), so none is the best.";
    let unscored = "No model here was scored for accuracy, so none is the best: their order is by \
                    speed alone.";
    let alone = "a on openvino:cpu was not scored for accuracy, only for speed.";
    let best = "Best: a on openvino:cpu.";
    let fast = "a on openvino:cpu is first for its speed alone (its accuracy is 0), so it is not \
                called the best.";
    let fast_auc = "a on openvino:cpu is first for its speed alone (it does no better than \
                    guessing), so it is not called the best.";
    let cases: [(AccuracyMetric, &[Option<f64>], &str); 13] = [
        (Ap50, &[Some(0.0), Some(0.0)], nothing),
        (Ap50, &[Some(0.0), Some(0.0), None], nothing),
        (Ap50, &[Some(0.0)], nothing),
        (Ap50, &[None, None], unscored),
        (Ap50, &[None], alone),
        (Ap50, &[Some(0.8), Some(0.0), None], best),
        (Ap50, &[Some(0.0), Some(0.1)], fast),
        (RocAuc, &[Some(0.5), Some(0.55)], fast_auc),
        (RocAuc, &[Some(0.5), Some(0.5)], guessing),
        (RocAuc, &[Some(0.5), Some(0.3), None], guessing),
        (RocAuc, &[None, None], unscored),
        (RocAuc, &[Some(0.97), Some(0.5)], best),
        (RocAuc, &[Some(0.97)], best),
    ];
    for (metric, scores, want) in cases {
        let models: Vec<ModelResult> = scores
            .iter()
            // b is slower by two speed grades: a leads it by grade where neither accuracy counts.
            .zip([("a", 10.0), ("b", 140.0), ("c", 20.0)])
            .map(|(&score, (name, p50))| {
                let d = match metric {
                    Ap50 => graded("openvino:cpu", p50, score),
                    RocAuc => graded_auc("openvino:cpu", p50, score),
                };
                let mut m = model(vec![d], None);
                m.model = name.into();
                m
            })
            .collect();
        let r = BenchmarkResults::new(Default::default(), Default::default(), models);
        assert_eq!(
            best_text(&r.models, &r.ranking()),
            want,
            "{metric} {scores:?}"
        );
        assert!(md_of(&r).contains(want), "the report says it: {want}");
    }
}

/// N60: the device table says which device refused the burst, beside "fastest".
#[test]
fn the_device_table_marks_a_device_that_refuses_a_burst() {
    use super::super::report::test_support::{graded, model};
    let mut gpu = graded("ort:directml:0", 10.0, Some(0.9));
    gpu.run.as_mut().unwrap().burst = Some(super::super::burst::BurstResult {
        requests: 144,
        answered: 18,
        ..Default::default()
    });
    let m = model(vec![gpu, graded("openvino:cpu", 20.0, Some(0.9))], None);
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m]);
    let md = md_of(&r);
    assert!(
        md.contains("| ort:directml:0 (fastest, refused 126 of 144 burst requests) |"),
        "{md}"
    );
    assert!(md.contains("| openvino:cpu (recommended) |"), "{md}");
}

/// B4: the sentence on saving says that Tune saves the values and that the command benchmarks
/// again; for another goal than the config's it names that goal's options.
#[test]
fn how_to_save_names_what_saves_the_values() {
    let goal = |optimize: &str, tune: &str, classes: &[&str]| Goal {
        optimize_for: optimize.parse().unwrap(),
        tune_for: tune.parse().unwrap(),
        classes: classes.iter().map(ToString::to_string).collect(),
        ..Goal::default()
    };
    let how = saves::how_to_save;
    let f1 = goal("f1", "f1", &[]);
    assert_eq!(
        how(&f1, &f1),
        "Tune on the Benchmark page saves these values when the images they were picked on are chosen \
         there; it asks before it saves a low-confidence one. `benchmark --threshold-search \
         --apply-threshold` saves them from the stored results, those of every stored model unless \
         --search-model names some. It needs `--config FILE` when these results are not those of the \
         config file beside the program, as with an installed service. Without --threshold-search it benchmarks again, on the config's datasets unless \
         --dataset names others (--max-images counts too), and saves what that run picks."
    );
    // A goal that needs no threshold picks for its `tune_for`, as the same objective does.
    assert_eq!(how(&goal("roc_auc", "f1", &[]), &f1), how(&f1, &f1));
    for (g, saved, options) in [
        (goal("f2", "f1", &[]), f1.clone(), "--goal f2`"),
        (
            goal("roc_auc", "f2", &[]),
            f1.clone(),
            "--goal roc_auc --tune-for f2`",
        ),
        (
            f1.clone(),
            goal("f1", "f1", &["person"]),
            "--goal f1 --goal-classes \"all\"`",
        ),
    ] {
        let s = how(&g, &saved);
        assert!(
            s.contains(&format!(
                "`benchmark --threshold-search --apply-threshold {options}"
            )),
            "{s}"
        );
        let there = format!(
            "when this goal (the config's is {}) and the images they were picked on are chosen there",
            saved.describe()
        );
        assert!(s.contains(&there), "{s}");
    }
}

/// Whether a later save still has the results of a run.
#[test]
fn what_is_stored_says_whether_a_save_has_it() {
    use saves::Kept;
    assert_eq!(Kept::of(false, true), Kept::Stored);
    assert_eq!(Kept::of(false, false), Kept::PredictionsNotSaved);
    for preds_saved in [false, true] {
        assert_eq!(Kept::of(true, preds_saved), Kept::NotSaved);
    }
}

/// B4: the value is the one that a save writes ([`suggestions`]), not the best of the curve; where
/// nothing can be saved the report says why.
#[test]
fn the_report_names_the_threshold_a_save_writes() {
    use super::super::report::test_support::{dev, model, scene, with_sweep};
    let report = |r: &BenchmarkResults, p: Option<&StoredPreds>, goal: &Goal, names: &[&str]| {
        let config = config_of(names);
        markdown(r, &Saves::of(r, p, goal, Default::default(), &config))
    };
    let (mut r, preds) = crate::benchmark::eval::tests::fixture(10, 10);
    // The curve's best is 0.28.
    let sweep = [
        (0.9, true),
        (0.6, true),
        (0.55, false),
        (0.35, true),
        (0.2, false),
    ];
    let curve = model(
        vec![with_sweep(dev("ort:coreml", 10.0, scene()), 3, &sweep)],
        None,
    );
    let advice = curve.threshold.unwrap();
    assert_eq!(advice.best.as_ref().unwrap().threshold, 0.28);
    // As a version before 0.3.1 wrote it.
    r.models[0].recommendation = format!("speed A; {}", advice.summary().unwrap());
    r.models[0].threshold = Some(advice);
    let mut served = r.models[0].clone();
    served.model = "ipcam-general+served".into();
    let mut variant = served.clone();
    variant.model = "ipcam-general+filters".into();
    r.models.extend([served, variant]);
    let goal = Goal::default();
    let all = suggestions(&r, &preds, &goal, Default::default(), None);
    let of = |model: &str, device: &str| {
        let s = all.iter().find(|s| s.model == model && s.device == device);
        s.unwrap().threshold.unwrap()
    };
    let t = of("ipcam-general", "ort:coreml");
    assert!((t - 0.28).abs() > 0.05, "{t}: the two rules differ here");
    let md = report(&r, Some(&preds), &goal, &["ipcam-general"]);
    let section = |md: &str| {
        let s = md.split("## Confidence threshold to save").nth(1).unwrap();
        s.split("\n## ").next().unwrap().to_string()
    };
    let s = section(&md);
    assert!(s.contains(&saves::how_to_save(&goal, &goal)), "{s}");
    assert!(!s.contains("0.28"), "{s}");
    for device in ["ort:coreml", "openvino:cpu"] {
        let row = format!(
            "| ipcam-general | {device} | {:.2} | own | 100 | 100.0 | 100.0 |  |",
            of("ipcam-general", device)
        );
        assert!(s.contains(&row), "{row}\n{s}");
    }
    assert!(
        s.contains(
            "an As served result: the threshold is saved from the run of ipcam-general itself"
        ),
        "{s}"
    );
    assert!(
        s.contains("a variant: the threshold is saved from the run of ipcam-general itself"),
        "{s}"
    );
    assert!(
        s.contains("| dfine-s |") && s.contains("not in the config"),
        "{s}"
    );
    // The curve is still there, by its own name, and the recommendation is without its best.
    assert!(md.contains("## Threshold curve on all frames"), "{md}");
    assert!(md.contains("(speed A)"), "{md}");
    assert!(!md.contains("P/R at the best confidence threshold"), "{md}");
    // Another goal than the config's: the command names it.
    let f2 = Goal {
        optimize_for: "f2".parse().unwrap(),
        classes: vec!["person".into()],
        ..Goal::default()
    };
    let s = section(&report(&r, Some(&preds), &f2, &["ipcam-general"]));
    assert!(
        s.contains(
            "`benchmark --threshold-search --apply-threshold --goal f2 --goal-classes \"person\"`"
        ) && s.contains("(the config's is F1)"),
        "{s}"
    );
    // Results that no later save has: neither the page nor the command is named, only why.
    let config = config_of(&["ipcam-general"]);
    for (kept, why) in [
        (saves::Kept::NotSaved, "were not saved (--no-save)"),
        (saves::Kept::PredictionsNotSaved, "could not be stored"),
    ] {
        let of = Saves::of(&r, Some(&preds), &goal, Default::default(), &config);
        let s = section(&markdown(&r, &of.kept(kept)));
        assert!(s.contains(why) && !s.contains("--apply-threshold"), "{s}");
    }
    // A target that is not met is no value to type in.
    let precise = Goal {
        optimize_for: "precision:0.95".parse().unwrap(),
        ..Goal::default()
    };
    let s = section(&report(&r, Some(&preds), &precise, &["dfine-s"]));
    assert!(s.contains("| dfine-s | ort:coreml | \\- | \\- |"), "{s}");
    assert!(s.contains("not savable: the target is not met"), "{s}");
    assert!(!s.contains("--apply-threshold"), "no value to save: {s}");
    // Without stored predictions there is nothing to pick from.
    let s = section(&report(&r, None, &goal, &["ipcam-general"]));
    assert!(s.contains("no stored predictions to pick from"), "{s}");
    // ... and predictions that could not be read are not "none stored"; what was read still counts.
    let config = Config {
        models: vec![ModelConfig {
            name: Some("ipcam-general".into()),
            path: "ipcam-general.onnx".into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    for (p, picked) in [(None, false), (Some(&preds), true)] {
        let saves = Saves::of(&r, p, &goal, Default::default(), &config)
            .unreadable(Some("not a JSON file".into()));
        let s = section(&markdown(&r, &saves));
        assert!(!s.contains("no stored predictions"), "{s}");
        assert_eq!(
            s.contains("the stored predictions could not be read: not a JSON file"),
            !picked,
            "{s}"
        );
    }
    // P17: picked on images the model trained on: no save of several takes it, and the row says why.
    let mut own = r.clone();
    own.models[0].trained_on_share = Some(0.4);
    let s = section(&report(&own, Some(&preds), &goal, &["ipcam-general"]));
    let why = crate::benchmark::combos::PICK_TRAINED;
    let row = s.lines().find(|l| l.contains("| ort:coreml |")).unwrap();
    assert!(
        row.starts_with("| ipcam-general | ort:coreml | \\- |") && row.contains(why),
        "{s}"
    );
    // Too few camera days: the value, and that it rests on little.
    let (few, preds) = crate::benchmark::eval::tests::fixture(3, 10);
    let s = section(&report(&few, Some(&preds), &goal, &["ipcam-general"]));
    assert!(
        s.contains("| own | 30 | 100.0 | 100.0 | low confidence: "),
        "{s}"
    );
}

#[test]
fn threshold_sections() {
    use super::super::metrics::{Counts, SWEEP_THRESHOLDS, ThresholdPoint};
    use super::super::threshold::{GroupPick, Pick, ThresholdAdvice};
    let pt = |t: f32| {
        // Fewer detections as the threshold rises.
        let tp = (10.0 * (1.0 - t)) as usize;
        ThresholdPoint::new(
            t,
            Counts {
                tp,
                fp: (20.0 * (1.0 - t) * (1.0 - t)) as usize,
                fn_: 10 - tp,
            },
            4,
        )
        .with_frame(Some(super::super::roc::FrameRates::new(
            (8.0 * (1.0 - t)) as usize,
            (4.0 * (1.0 - t)) as usize,
            8,
            4,
        )))
    };
    let pick = |t: f32, o: &str, met: bool| Pick {
        objective: o.into(),
        threshold: t,
        point: pt(t),
        met,
        note: (!met).then(|| "unreachable".into()),
        exact_threshold: Some(t + 0.004),
        exact_score: Some(0.7),
        plateau: Some([t - 0.05, t + 0.05]),
        relative: false,
    };
    let mut m = ModelResult::failed("yolo26n", "m.onnx", String::new());
    m.error = None;
    m.threshold = Some(ThresholdAdvice {
        objective: "f1".into(),
        device: "ort:coreml".into(),
        relative: false,
        configured: pt(0.5),
        best: Some(pick(0.37, "f1", true)),
        alternatives: vec![
            pick(0.37, "f1", true),
            pick(0.21, "f2", true),
            pick(0.9, "precision:0.9", false),
            pick(0.33, "youden", true),
        ],
        curve: SWEEP_THRESHOLDS.iter().map(|&t| pt(t)).collect(),
        exact: vec![],
        by_dataset: vec![GroupPick {
            key: "exdark-night".into(),
            images: 2,
            gt: 5,
            relative: false,
            configured: pt(0.5),
            best: Some(pick(0.25, "f1", true)),
            roc_auc: Some(0.912),
            now: None,
        }],
        by_tag: vec![],
        per_class: vec![],
        by_device: vec![],
        roc: Some(super::super::roc::FrameRoc {
            auc: Some(0.934),
            ..Default::default()
        }),
        now: None,
    });
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m]);
    let md = md_of(&r);
    assert!(md.contains("## Threshold curve on all frames"), "{md}");
    assert!(md.contains("| yolo26n | ort:coreml | f1 | 0.50 |"), "{md}");
    // f2, precision:0.9 and youden picks, AUC, frame TPR / FPR at configured (0.50: 4 of 8,
    // 2 of 4) and best (0.37: 5 of 8, 2 of 4), night.
    assert!(
        md.contains(
            "| 0.21 | 0.90 (target not reached) | 0.33 | 93.4 | 50.0 / 50.0 | 62.5 / 50.0 | exdark-night 0.25 |"
        ),
        "{md}"
    );
    assert!(
        md.contains("Frame TPR / FPR: 62.5 / 50.0 at the best"),
        "{md}"
    );
    assert!(md.contains("| configured F1 | ROC AUC |"), "{md}");
    assert!(md.contains("| 91.2 |"), "{md}");
    assert!(
        md.contains("ROC AUC metric: macro frame-level ROC AUC"),
        "{md}"
    );
    assert!(md.contains("**Threshold curve on ort:coreml (%, IoU 0.5)**"));
    // 0.20..0.80 by 0.05 plus the off-grid best 0.37; marks (the last column) on best and configured.
    assert!(
        md.contains("| 0.37 |") && md.contains("| curve's best |\n"),
        "{md}"
    );
    assert!(md.contains("| configured |"));
    assert!(!md.contains("| 0.15 |") && md.contains("| 0.80 |"));
    assert!(
        md.contains("Best 0.01 step 0.37; near-optimal range"),
        "{md}"
    );
    assert!(md.contains("min_confidence"));
    let h = html_of(&r);
    assert!(h.contains("<h2>Threshold curve on all frames</h2>"));
}
