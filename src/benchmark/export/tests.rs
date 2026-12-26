//! Tests of the saved reports ([`super`]): Markdown and HTML, escaping, the sortable tables, the
//! burst test and the threshold sections.

use super::*;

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
    let md = markdown(&r);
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
    assert!(html(&r).contains("Burst test (ms)"));
    let plain = model(vec![dev("openvino:cpu", 20.0, scene())], None);
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![plain]);
    assert!(!markdown(&r).contains("Burst test"));
}

#[test]
fn reports_render_and_escape() {
    let mut m = ModelResult::failed("<b>m</b>", "m.onnx", "file | missing".into());
    m.datasets = vec!["sample".into()];
    let r = BenchmarkResults::new(Default::default(), Default::default(), vec![m])
        .with_sets(&[super::super::images::ImageSet::sample()]);
    let md = markdown(&r);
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
    let h = html(&r);
    assert!(h.contains("&lt;b&gt;m&lt;/b&gt;") && !h.contains("<b>m</b>"));
    assert!(h.contains("prefers-color-scheme"));
    let dir = std::env::temp_dir().join(format!("bop-rep-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&dir).unwrap();
    write(&r, &dir.join("r.md")).unwrap();
    write(&r, &dir.join("r.HTML")).unwrap();
    assert!(write(&r, &dir.join("r.txt")).is_err());
    std::fs::remove_dir_all(&dir).ok();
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
    let h = html(&r);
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
    let md = markdown(&r);
    assert!(!md.contains("data-v") && !md.contains("<script"), "{md}");
    assert!(md.contains("| 1 | first |"), "{md}");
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
    let md = markdown(&r);
    assert!(md.contains("## Best confidence threshold"), "{md}");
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
    assert!(md.contains("**Confidence threshold on ort:coreml (%, IoU 0.5)**"));
    // 0.20..0.80 by 0.05 plus the off-grid best 0.37; marks on best and configured.
    assert!(md.contains("| 0.37 |") && md.contains("| best |"), "{md}");
    assert!(md.contains("| configured |"));
    assert!(!md.contains("| 0.15 |") && md.contains("| 0.80 |"));
    assert!(
        md.contains("Best 0.01 step 0.37; near-optimal range"),
        "{md}"
    );
    assert!(md.contains("min_confidence"));
    let h = html(&r);
    assert!(h.contains("<h2>Best confidence threshold</h2>"));
}
