//! Tests of the Jobs tab's history ([`super`]): the filter, the order, the cap and the line of a
//! finished job.

use super::*;
use crate::server::train::runs::tests::record;
use crate::training::dataset::SceneFilter;

fn history(runs: &[RunRecord], tasks: &[TaskRecord], filter: HistoryFilter) -> History {
    super::history(
        runs,
        tasks,
        filter,
        &Offers::default(),
        &PageSizes::for_page(),
    )
}

fn task(id: &str, kind: TaskKind, state: RunState, created: &str) -> TaskRecord {
    TaskRecord {
        id: id.into(),
        kind,
        title: format!("{} {id}", kind.label()),
        created: created.into(),
        state,
        stage: Some("labelling".into()),
        step: 2,
        steps: 3,
        percent: 40,
        detail: "5 of 9 frames".into(),
        log: vec![],
        summary: Some("412 new frames".into()),
        result: None,
        error: None,
        finished: (!state.is_busy()).then(|| created.replace("T10", "T11")),
        after: None,
        uses: Vec::new(),
    }
}

fn run(id: &str, state: RunState, created: &str) -> RunRecord {
    let mut r = record(id, SceneFilter::DAY, None, state, None);
    r.created = created.into();
    r.finished = (!state.is_busy()).then(|| created.replace("T10", "T11"));
    r
}

fn ids(h: &History) -> Vec<String> {
    h.rows
        .iter()
        .map(|r| {
            r.run
                .as_ref()
                .map_or_else(|| r.task.as_ref().unwrap().id.clone(), |r| r.id.clone())
        })
        .collect()
}

#[test]
fn the_filter_reads_its_query_and_writes_it_back() {
    let f = |q: &str| HistoryFilter::of(&crate::server::form::parse(q.as_bytes()));
    assert_eq!(f(""), HistoryFilter::default());
    assert_eq!(f("").query(), "");
    let all = f("kind=autolabel&failed=1&all=1");
    assert_eq!(all.kind, Some(HistoryKind::Task(TaskKind::Autolabel)));
    assert!(all.failed && all.all);
    assert_eq!(all.query(), "?kind=autolabel&failed=1&all=1");
    assert_eq!(f("kind=training").kind, Some(HistoryKind::Training));
    // An unknown kind is every kind; a false-like flag is off.
    assert_eq!(f("kind=../x&failed=0&all=no"), HistoryFilter::default());
    for k in HistoryKind::ALL {
        assert_eq!(HistoryKind::parse(k.key()), Some(k));
    }
}

#[test]
fn busy_jobs_come_first_then_the_finished_newest_end_first() {
    let runs = vec![
        run("r-old", RunState::Done, "2026-01-01T10:00:00Z"),
        run("r-queued", RunState::Queued, "2026-01-05T10:00:00Z"),
    ];
    let tasks = vec![
        task(
            "t-failed",
            TaskKind::Import,
            RunState::Failed,
            "2026-01-03T10:00:00Z",
        ),
        task(
            "t-run",
            TaskKind::Autolabel,
            RunState::Running,
            "2026-01-06T10:00:00Z",
        ),
        task(
            "t-queued",
            TaskKind::Import,
            RunState::Queued,
            "2026-01-04T10:00:00Z",
        ),
        task(
            "t-done",
            TaskKind::Refine,
            RunState::Done,
            "2026-01-02T10:00:00Z",
        ),
    ];
    let h = history(&runs, &tasks, HistoryFilter::default());
    assert_eq!(
        ids(&h),
        [
            "t-run", "t-queued", "r-queued", "t-failed", "t-done", "r-old"
        ]
    );
    assert_eq!((h.finished, h.more), (3, 0));
    let row = &h.rows[3];
    assert_eq!(row.kind, "Import");
    assert!(!row.ended.is_empty() && h.rows[0].ended.is_empty());
    // One kind; failed only.
    let only = |kind, failed| {
        ids(&history(
            &runs,
            &tasks,
            HistoryFilter {
                kind,
                failed,
                ..HistoryFilter::default()
            },
        ))
    };
    assert_eq!(
        only(Some(HistoryKind::Training), false),
        ["r-queued", "r-old"]
    );
    assert_eq!(
        only(Some(HistoryKind::Task(TaskKind::Import)), false),
        ["t-queued", "t-failed"]
    );
    assert_eq!(only(None, true), ["t-failed"]);
    assert!(only(Some(HistoryKind::Training), true).is_empty());
    let none = history(
        &runs,
        &tasks,
        HistoryFilter {
            kind: Some(HistoryKind::Training),
            failed: true,
            ..HistoryFilter::default()
        },
    );
    assert_eq!(none.empty, "No failed training runs.");
    assert!(
        !none.nothing_yet,
        "a filter that keeps nothing is not an empty queue"
    );
    assert!(history(&[], &[], HistoryFilter::default()).nothing_yet);
    assert_eq!(
        history(&[], &[], HistoryFilter::default()).empty,
        "Nothing has run yet. Imports, auto-label runs, overlap checks, refine checks and \
             training runs are listed here from the moment they are queued."
    );
    assert!(h.kinds.iter().all(|k| !k.selected));
    assert_eq!(h.all_href, "/train/jobs?all=1#history");
}

#[test]
fn past_the_cap_the_newest_finished_jobs_are_listed_and_all_lists_every_one() {
    let tasks: Vec<TaskRecord> = (0..HISTORY_SHOWN + 5)
        .map(|i| {
            task(
                &format!("t{i:03}"),
                TaskKind::Autolabel,
                RunState::Done,
                &format!("2026-01-01T10:{:02}:{:02}Z", i / 60, i % 60),
            )
        })
        .chain([task(
            "busy",
            TaskKind::Import,
            RunState::Paused,
            "2025-01-01T10:00:00Z",
        )])
        .collect();
    let h = history(&[], &tasks, HistoryFilter::default());
    assert_eq!(h.rows.len(), HISTORY_SHOWN + 1, "the busy one is never cut");
    assert_eq!((h.finished, h.more), (HISTORY_SHOWN + 5, 5));
    let newest = format!("t{:03}", HISTORY_SHOWN + 4);
    assert_eq!(ids(&h)[..2], ["busy", newest.as_str()]);
    let all = history(
        &[],
        &tasks,
        HistoryFilter {
            all: true,
            ..HistoryFilter::default()
        },
    );
    assert_eq!((all.rows.len(), all.more), (HISTORY_SHOWN + 6, 0));
    assert_eq!(all.more_href, "");
}

#[test]
fn show_more_lists_the_next_step_and_every_link_keeps_the_filter() {
    let n = 2 * HISTORY_SHOWN + 10;
    let tasks: Vec<TaskRecord> = (0..n)
        .map(|i| {
            task(
                &format!("t{i:03}"),
                TaskKind::Import,
                RunState::Done,
                &format!("2026-01-01T10:{:02}:{:02}Z", i / 60, i % 60),
            )
        })
        .collect();
    let base = HistoryFilter {
        kind: Some(HistoryKind::Task(TaskKind::Import)),
        ..HistoryFilter::default()
    };
    let h = history(&[], &tasks, base);
    assert_eq!(
        (h.rows.len(), h.more, h.more_step),
        (HISTORY_SHOWN, n - HISTORY_SHOWN, HISTORY_SHOWN)
    );
    let next = 2 * HISTORY_SHOWN;
    assert_eq!(
        h.more_href,
        format!("/train/jobs?kind=import&shown={next}#history")
    );
    assert_eq!(h.all_href, "/train/jobs?kind=import&all=1#history");
    // The next page: the step is what is left.
    let f = HistoryFilter::of(&[
        ("kind".to_string(), "import".to_string()),
        ("shown".to_string(), next.to_string()),
    ]);
    assert_eq!(f.shown, Some(next));
    let h2 = history(&[], &tasks, f);
    assert_eq!((h2.rows.len(), h2.more, h2.more_step), (next, 10, 10));
    assert_eq!(
        h2.more_href,
        format!("/train/jobs?kind=import&shown={n}#history")
    );
    // Job actions post the filter's fields: `shown` is one of them.
    assert_eq!(
        h2.keep,
        [("kind", "import".to_string()), ("shown", next.to_string())]
    );
    assert_eq!(h2.query, format!("?kind=import&shown={next}"));
    // Everything listed: no more link. `all` wins over `shown` and drops it.
    let h3 = history(
        &[],
        &tasks,
        HistoryFilter {
            shown: Some(n),
            ..base
        },
    );
    assert_eq!((h3.rows.len(), h3.more, h3.more_href.as_str()), (n, 0, ""));
    let all = HistoryFilter {
        all: true,
        shown: Some(next),
        ..base
    };
    assert_eq!(all.query(), "?kind=import&all=1");
    // Nonsense or the default size is the default.
    for v in [
        "abc".to_string(),
        "-3".into(),
        "0".into(),
        HISTORY_SHOWN.to_string(),
    ] {
        let f = HistoryFilter::of(&[("shown".to_string(), v.clone())]);
        assert_eq!(f.shown, None, "{v}");
    }
}

#[test]
fn the_last_line_names_a_busy_job_else_the_newest_that_ended() {
    let k = HistoryKind::Task(TaskKind::Import);
    let none = last_line(k, &[], &[]);
    assert_eq!(none.text, "No import yet.");
    assert_eq!(none.link, "/train/jobs?kind=import");
    assert_eq!(none.link_text, "All import jobs");
    assert_eq!(none.busy, None);
    let mut tasks = vec![
        task(
            "a",
            TaskKind::Import,
            RunState::Done,
            "2026-01-01T10:00:00Z",
        ),
        task(
            "b",
            TaskKind::Autolabel,
            RunState::Running,
            "2026-01-02T10:00:00Z",
        ),
    ];
    let done = last_line(k, &[], &tasks);
    assert!(
        done.text.starts_with("Last import: queued ")
            && done.text.ends_with(", done: 412 new frames."),
        "{}",
        done.text
    );
    assert_eq!(done.busy, None);
    let running = last_line(HistoryKind::Task(TaskKind::Autolabel), &[], &tasks);
    assert!(
        running.text.starts_with("Auto-label run running: "),
        "{}",
        running.text
    );
    assert_eq!(running.link, "/train/jobs?kind=autolabel#job-b");
    assert_eq!(running.link_text, "See its progress");
    assert_eq!(running.busy.as_deref(), Some("b"));
    tasks.push(task(
        "c",
        TaskKind::Import,
        RunState::Queued,
        "2026-01-03T10:00:00Z",
    ));
    assert_eq!(last_line(k, &[], &tasks).text, "Import queued.");
    // Auto-label's line follows a busy overlap check too, by the check's own words and
    // kind; once it ends, the line is the auto-label runs' again.
    let al = HistoryKind::Task(TaskKind::Autolabel);
    let overlaps = [HistoryKind::Task(TaskKind::Overlaps)];
    let mut checks = vec![
        task(
            "a1",
            TaskKind::Autolabel,
            RunState::Done,
            "2026-01-01T10:00:00Z",
        ),
        task(
            "o1",
            TaskKind::Overlaps,
            RunState::Running,
            "2026-01-02T10:00:00Z",
        ),
    ];
    let line = last_line_with(al, &overlaps, &[], &checks);
    assert!(
        line.text.starts_with("Overlap check running: "),
        "{}",
        line.text
    );
    assert_eq!(line.link, "/train/jobs?kind=overlaps#job-o1");
    assert_eq!(line.busy.as_deref(), Some("o1"));
    checks[1].state = RunState::Done;
    let line = last_line_with(al, &overlaps, &[], &checks);
    assert!(
        line.text.starts_with("Last auto-label run: "),
        "{}",
        line.text
    );
    assert_eq!(line.busy, None);
    // A run that made a model says which.
    let mut r = run("r1", RunState::Done, "2026-01-01T10:00:00Z");
    r.output = Some(crate::training::job::TrainOutput {
        name: "Mine".into(),
        onnx: "Mine.onnx".into(),
        yaml: "Mine.yaml".into(),
        provenance: "Mine.provenance.json".into(),
        family: crate::model::ModelFamilyKind::Yolo26,
        classes: vec!["person".into()],
        license: "AGPL-3.0".into(),
        heldout: None,
        device: "cpu".into(),
        train_seconds: 1.0,
    });
    let line = last_line(HistoryKind::Training, &[r], &[]);
    assert!(line.text.ends_with(", done: made Mine."), "{}", line.text);
    assert_eq!(line.link, "/train/jobs?kind=training");
    assert_eq!(line.link_text, "All training jobs");
    // A long outcome is cut to its first line.
    assert_eq!(first_line("one\ntwo"), "one");
    let long = "x".repeat(LAST_OUTCOME_CHARS + 9);
    assert_eq!(first_line(&long).chars().count(), LAST_OUTCOME_CHARS + 1);
    // The first sentence is enough; 0.64 and e.g. end none.
    assert_eq!(
        first_line("off by 0.64 px, e.g. a car. Then more."),
        "off by 0.64 px, e.g. a car."
    );
    assert_eq!(first_line("a | b"), "a");
    // A long sentence is cut at a clause boundary, never in a word (the Auto-label line read
    // "... 4 class sugg…").
    let words = format!(
        "{}; 4 class suggestions on 12 frames",
        "1,234 boxes proposed ".repeat(7)
    );
    let cut = first_line(&words);
    assert!(
        cut.ends_with("proposed\u{2026}") || cut.ends_with("frames\u{2026}"),
        "{cut}"
    );
    let clause = format!("{}, {}", "word ".repeat(20).trim_end(), "other ".repeat(30));
    assert_eq!(
        first_line(&clause),
        format!("{}\u{2026}", "word ".repeat(20).trim_end())
    );
    assert!(!first_line(&"wordy ".repeat(40)).contains("wor\u{2026}"));
}

#[test]
fn a_finished_rows_outcome_is_its_first_sentence_then_more() {
    let o = outcome(
        RunState::Done,
        None,
        "done: 412 new frames. 3 were left out.",
    );
    assert_eq!(o.head, "412 new frames.");
    assert_eq!(o.more, "3 were left out.");
    let o = outcome(RunState::Done, None, "done: 412 new frames");
    assert_eq!((o.head.as_str(), o.more.as_str()), ("412 new frames", ""));
    let o = outcome(RunState::Cancelled, None, "cancelled");
    assert_eq!(o, Outcome::default());
    let o = outcome(
        RunState::Cancelled,
        None,
        "cancelled: stopped after 3 of 4 folds",
    );
    assert_eq!(o.head, "Stopped after 3 of 4 folds");
}

#[test]
fn a_failed_rows_line_is_its_cause_and_next_step() {
    // The RF-DETR fold row: the trainer's output joined by " | ", its last line the cause.
    let err = "fold 3 of 4: training its model failed while exporting: Traceback (most recent \
                   call last): | File \"x.py\", line 9 | RuntimeError: the ONNX export's boxes and \
                   rfdetr's PyTorch model's disagree by 0.64 px (limit 0.5 px). A fold model is \
                   throwaway (there is nothing to retry or export): fix the cause, then run the \
                   check again. The suggestions of the 2 finished fold(s) were still saved";
    let o = outcome(RunState::Failed, Some("checking fold 3 of 4"), err);
    assert_eq!(
        o.head,
        "RuntimeError: the ONNX export's boxes and rfdetr's PyTorch model's disagree by 0.64 \
             px (limit 0.5 px). A fold model is throwaway (there is nothing to retry or export): \
             fix the cause, then run the check again."
    );
    assert!(
        o.more
            .starts_with("It failed while checking fold 3 of 4:\ntraining its model failed"),
        "{}",
        o.more
    );
    assert!(o.more.contains("call last):\nFile"), "{}", o.more);
    // No joined output: the first sentence and the next.
    let o = outcome(
        RunState::Failed,
        None,
        "the disk is full. Free some space, then retry. Details.",
    );
    assert_eq!(o.head, "The disk is full. Free some space, then retry.");
    assert_eq!(
        o.more,
        "the disk is full. Free some space, then retry. Details."
    );
    let o = outcome(RunState::Failed, None, "boom");
    assert_eq!((o.head.as_str(), o.more.as_str()), ("Boom", ""));
}

/// A finished job is one line while its More is closed: the outcome's text (a job's progress
/// text can run to a thousand characters) sits in its own span, cut to one line with an
/// ellipsis, and the warnings chip and More are outside it, never cut; open, nothing clamps
/// it. A training run's charts row still hides with the closed row.
#[test]
fn a_finished_jobs_closed_line_is_one_line() {
    let css = crate::server::pages::static_file("style.css").unwrap();
    let body = |sel: &str| {
        let i = css
            .find(&format!("\n{sel} {{"))
            .unwrap_or_else(|| panic!("no rule {sel}"));
        let rest = &css[i..];
        rest[..rest.find('}').unwrap()].to_string()
    };
    let closed = "details.tr-done:not([open]) > summary";
    assert!(body(closed).contains("display: flex"));
    let head = body(&format!("{closed} > .tr-done-head"));
    for d in [
        "min-width: 0",
        "overflow: hidden",
        "white-space: nowrap",
        "text-overflow: ellipsis",
    ] {
        assert!(head.contains(d), "{d}: {head}");
    }
    assert!(body(&format!("{closed} > :not(.tr-done-head)")).contains("flex: none"));
    // As a table, the Progress cells' text never sets their column's width (a nowrap line of
    // a thousand characters made the table 7,500 px wide, its ellipsis and More off screen):
    // the column takes what the others leave. Only on wide screens: cards keep their own.
    let wide = css
        .find("@media (min-width: 701px) {\n  #training-history td.tr-job")
        .expect("the Jobs table's wide-screen block");
    let block = &css[wide..wide + css[wide..].find("\n}").unwrap()];
    assert!(
        block.contains(
            "#training-history > tbody > tr > td.rc-block { width: 100%; max-width: 0; }"
        ),
        "{block}"
    );
    assert!(
        block.contains("#training-history td.tr-job { min-width: 20rem; }"),
        "{block}"
    );
    // Only the closed line is cut.
    assert_eq!(css.matches(".tr-done-head {").count(), 1);
    assert!(css.contains(
        "#training-history tr:has(details.tr-done:not([open])) + tr.tr-metrics-row { display: none; }"
    ));
    // Both kinds of rows (runs, tasks): the head alone in the span, More after it.
    let jobs = include_str!("../../../../../templates/train/jobs.html");
    let opens: Vec<usize> = jobs
        .match_indices("<details class=\"more-line tr-done\"")
        .map(|(i, _)| i)
        .collect();
    assert_eq!(opens.len(), 2, "a run's row and a task's");
    for at in opens {
        let summary = &jobs[at..at + jobs[at..].find("</summary>").unwrap()];
        let open = summary
            .find("><summary><span class=\"tr-done-head\">")
            .unwrap_or_else(|| panic!("{summary}"));
        let inner = &summary[open..];
        let inner = &inner[inner.find("\">").unwrap() + 2..];
        let text = &inner[..inner.find("</span>").unwrap()];
        assert!(
            text.starts_with("{{ ") && text.ends_with(".outcome.head }}") && !text.contains('<'),
            "{text}"
        );
        assert!(inner.contains("<span class=\"more-word\""), "{summary}");
    }
}
