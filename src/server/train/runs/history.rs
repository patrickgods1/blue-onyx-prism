//! The Jobs tab's history (`GET /train/jobs?kind=&failed=1&all=1`, `train/jobs.html`) and the one
//! line Import, Auto-label and Train show of their jobs ([`last_line`]).
//!
//! The history is one table of the queue's jobs, runs and tasks alike: the busy ones first (running
//! and paused, then queued, each in queue order) with their controls and, for a run, its charts
//! open; then the finished ones, newest end first, the newest [`HISTORY_SHOWN`] unless `all=1`.
//! `kind=` keeps one kind, `failed=1` the failed jobs only. Everything comes from the records the
//! queue already holds (`runs.json`, `tasks.json`): nothing is walked for it but a finished run's
//! folder size, as the Models tab measures it.

use super::view::{RunRow, run_row};
use crate::server::train::tasks::{TaskRow, task_row};
use crate::text::capitalized;
use crate::training::service::{RunRecord, RunState};
use crate::training::task::{TaskKind, TaskRecord};

/// A kind of queue job, as the history's filter names it (`?kind=`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::server) enum HistoryKind {
    Task(TaskKind),
    Training,
}

impl HistoryKind {
    /// Every kind, in the filter's order.
    pub(in crate::server) const ALL: [Self; 5] = [
        Self::Task(TaskKind::Import),
        Self::Task(TaskKind::Autolabel),
        Self::Task(TaskKind::Overlaps),
        Self::Task(TaskKind::Refine),
        Self::Training,
    ];

    /// The query value: `import`, `autolabel`, `overlaps`, `refine`, `training`.
    pub(in crate::server) const fn key(self) -> &'static str {
        match self {
            Self::Task(k) => k.as_str(),
            Self::Training => "training",
        }
    }

    /// The filter's and the row's word: "Import", "Auto-label", ..., "Training".
    pub(in crate::server) const fn label(self) -> &'static str {
        match self {
            Self::Task(k) => k.label(),
            Self::Training => "Training",
        }
    }

    /// In a sentence: "import", "auto-label run", ..., "training run".
    const fn noun(self) -> &'static str {
        match self {
            Self::Task(k) => k.noun(),
            Self::Training => "training run",
        }
    }

    fn parse(v: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|k| k.key() == v)
    }
}

/// What the history shows (`GET /train/jobs?kind=<kind>&failed=1&all=1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::server) struct HistoryFilter {
    pub(in crate::server) kind: Option<HistoryKind>,
    /// Failed jobs only.
    pub(in crate::server) failed: bool,
    /// Every finished job, not only the newest [`HISTORY_SHOWN`].
    pub(in crate::server) all: bool,
}

impl HistoryFilter {
    /// The filter of the query's fields; an unknown kind is every kind.
    pub(in crate::server) fn of(fields: &[(String, String)]) -> Self {
        use crate::server::form::{checked, field};
        Self {
            kind: field(fields, "kind").and_then(HistoryKind::parse),
            failed: checked(fields, "failed"),
            all: checked(fields, "all"),
        }
    }

    /// The query of this filter, `?` included; empty for the default.
    pub(in crate::server) fn query(self) -> String {
        let parts: Vec<String> = self
            .fields()
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        if parts.is_empty() {
            String::new()
        } else {
            format!("?{}", parts.join("&"))
        }
    }

    /// The filter's fields (name, value), in query order; none for the default.
    pub(in crate::server) fn fields(self) -> Vec<(&'static str, &'static str)> {
        let mut out = Vec::new();
        if let Some(k) = self.kind {
            out.push(("kind", k.key()));
        }
        if self.failed {
            out.push(("failed", "1"));
        }
        if self.all {
            out.push(("all", "1"));
        }
        out
    }

    fn keeps_run(self, r: &RunRecord) -> bool {
        self.kind.is_none_or(|k| k == HistoryKind::Training)
            && (!self.failed || r.state == RunState::Failed)
    }

    fn keeps_task(self, t: &TaskRecord) -> bool {
        self.kind.is_none_or(|k| k == HistoryKind::Task(t.kind))
            && (!self.failed || t.state == RunState::Failed)
    }
}

/// Finished jobs the history lists before *Show all*: a year of daily auto-label runs would
/// otherwise measure every old run's folder and fill the page.
pub(in crate::server) const HISTORY_SHOWN: usize = 100;

/// One job of the history, a run or a task, with what every row shows.
pub(in crate::server) struct HistoryRow {
    /// "Training", "Import", "Auto-label", ...
    pub(in crate::server) kind: &'static str,
    /// When it was queued, in the configured zone.
    pub(in crate::server) when: String,
    /// When it ended, in the configured zone; empty while busy or without a recorded end.
    pub(in crate::server) ended: String,
    pub(in crate::server) run: Option<RunRow>,
    pub(in crate::server) task: Option<TaskRow>,
}

/// One option of the history's Kind select.
pub(in crate::server) struct KindChoice {
    pub(in crate::server) key: &'static str,
    pub(in crate::server) label: &'static str,
    pub(in crate::server) selected: bool,
}

/// The history as the Jobs tab shows it under `filter`.
pub(in crate::server) struct History {
    pub(in crate::server) rows: Vec<HistoryRow>,
    /// Finished jobs the filter keeps, listed or not.
    pub(in crate::server) finished: usize,
    /// Finished jobs left out by the [`HISTORY_SHOWN`] cap (0 with `all`).
    pub(in crate::server) more: usize,
    pub(in crate::server) kinds: Vec<KindChoice>,
    pub(in crate::server) failed_only: bool,
    /// The same filter with `all=1` (the *Show all* link).
    pub(in crate::server) all_href: String,
    /// What an empty table says.
    pub(in crate::server) empty: String,
    /// Nothing has run at all (no filter): the empty table links to the first steps.
    pub(in crate::server) nothing_yet: bool,
    /// The filter's query (`?kind=import&failed=1`, empty for none): the address bar keeps it
    /// after a job action answers with the page (`train-jobs.js`).
    pub(in crate::server) query: String,
    /// The filter as form fields: every job action posts them, so its answer keeps the filter.
    pub(in crate::server) keep: Vec<(&'static str, &'static str)>,
}

/// Seconds since the epoch of a stored time, 0 when it does not parse (sorts first: oldest).
fn stamp(raw: &str) -> i64 {
    chrono::DateTime::parse_from_rfc3339(raw).map_or(0, |t| t.timestamp())
}

/// Busy jobs first: running and paused (they hold the queue's thread), then queued, each in
/// queue order (oldest first).
const fn busy_rank(s: RunState) -> u8 {
    match s {
        RunState::Running | RunState::Paused => 0,
        _ => 1,
    }
}

/// A row before it is built: its sort keys and what to build it from.
enum Job<'a> {
    Run(&'a RunRecord),
    Task(&'a TaskRecord),
}

impl Job<'_> {
    fn state(&self) -> RunState {
        match self {
            Job::Run(r) => r.state,
            Job::Task(t) => t.state,
        }
    }

    fn created(&self) -> &str {
        match self {
            Job::Run(r) => &r.created,
            Job::Task(t) => &t.created,
        }
    }

    fn finished(&self) -> Option<&str> {
        match self {
            Job::Run(r) => r.finished.as_deref(),
            Job::Task(t) => t.finished.as_deref(),
        }
    }

    fn row(&self, tasks: &[TaskRecord]) -> HistoryRow {
        let ended = self
            .finished()
            .filter(|_| !self.state().is_busy())
            .map_or_else(String::new, crate::clock::display_stored);
        let when = crate::clock::display_stored(self.created());
        match self {
            Job::Run(r) => HistoryRow {
                kind: HistoryKind::Training.label(),
                when,
                ended,
                run: Some(run_row(r)),
                task: None,
            },
            Job::Task(t) => HistoryRow {
                kind: t.kind.label(),
                when,
                ended,
                run: None,
                task: Some(task_row(t, tasks)),
            },
        }
    }
}

/// The history of `runs` and `tasks` (oldest first, as the queue keeps them) under `filter`.
pub(in crate::server) fn history(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    filter: HistoryFilter,
) -> History {
    let jobs: Vec<Job<'_>> = runs
        .iter()
        .filter(|r| filter.keeps_run(r))
        .map(Job::Run)
        .chain(tasks.iter().filter(|t| filter.keeps_task(t)).map(Job::Task))
        .collect();
    let (mut busy, mut done): (Vec<Job<'_>>, Vec<Job<'_>>) =
        jobs.into_iter().partition(|j| j.state().is_busy());
    busy.sort_by_key(|j| (busy_rank(j.state()), stamp(j.created())));
    // Newest end first; a job without a recorded end by its queue time.
    done.sort_by_key(|j| std::cmp::Reverse(stamp(j.finished().unwrap_or(j.created()))));
    let finished = done.len();
    let keep = if filter.all {
        finished
    } else {
        finished.min(HISTORY_SHOWN)
    };
    let rows = busy
        .iter()
        .chain(done.iter().take(keep))
        .map(|j| j.row(tasks))
        .collect();
    let what = filter
        .kind
        .map_or("jobs".to_string(), |k| format!("{}s", k.noun()));
    let empty = match (filter.kind.is_some() || filter.failed, filter.failed) {
        (false, _) => "Nothing has run yet. Imports, auto-label runs, overlap checks, dataset \
                       checks and training runs are listed here from the moment they are queued."
            .to_string(),
        (true, true) => format!("No failed {what}."),
        (true, false) => format!("No {what} yet."),
    };
    History {
        rows,
        finished,
        more: finished - keep,
        kinds: HistoryKind::ALL
            .into_iter()
            .map(|k| KindChoice {
                key: k.key(),
                label: k.label(),
                selected: filter.kind == Some(k),
            })
            .collect(),
        failed_only: filter.failed,
        all_href: format!(
            "/train/jobs{}",
            HistoryFilter {
                all: true,
                ..filter
            }
            .query()
        ),
        nothing_yet: filter.kind.is_none() && !filter.failed,
        empty,
        query: filter.query(),
        keep: filter.fields(),
    }
}

/// The one line Import, Auto-label and Train show of their jobs, at the top of the tab
/// (`id="jobs"`; Auto-label's also names a busy overlap check, [`last_line_with`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(in crate::server) struct LastLine {
    pub(in crate::server) text: String,
    /// The Jobs tab filtered to the kind, at the job's row when one is busy.
    pub(in crate::server) link: String,
    /// The link's words: "See its progress" for a busy job, else "All import jobs".
    pub(in crate::server) link_text: String,
    /// The busy job the line names: the page reloads once it ends (`TrainArea.follow`).
    pub(in crate::server) busy: Option<String>,
}

/// At most this many characters of an outcome on the line (the history's row holds all of it).
const LAST_OUTCOME_CHARS: usize = 160;

/// Words whose period ends no sentence ("e.g. a car").
const NOT_SENTENCE_ENDS: [&str; 3] = ["e.g", "i.e", "vs"];

/// Where the first sentence of `s` ends and the rest starts (byte offsets): after a '.', '!' or
/// '?' followed by white space (not after [`NOT_SENTENCE_ENDS`]), at a line break, or at the
/// " | " that joins a trainer's output lines. None: `s` is one sentence.
fn sentence_end(s: &str) -> Option<(usize, usize)> {
    let mut it = s.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if c == '\n' {
            return Some((i, i + 1));
        }
        if s[i..].starts_with(" | ") {
            return Some((i, i + 3));
        }
        if matches!(c, '.' | '!' | '?') && it.peek().is_some_and(|(_, n)| n.is_whitespace()) {
            let word = s[..i]
                .rsplit(|w: char| w.is_whitespace() || w == '(')
                .next();
            if word.is_some_and(|w| NOT_SENTENCE_ENDS.iter().any(|x| w.eq_ignore_ascii_case(x))) {
                continue;
            }
            return Some((i + 1, i + 1));
        }
    }
    None
}

/// `s` split into its first sentence (with its own '.', trimmed) and the rest (trimmed; empty for
/// one sentence).
pub(in crate::server) fn first_sentence(s: &str) -> (&str, &str) {
    let s = s.trim();
    match sentence_end(s) {
        Some((h, r)) => (s[..h].trim_end(), s[r..].trim_start()),
        None => (s, ""),
    }
}

/// The first sentence of `s` within [`LAST_OUTCOME_CHARS`]: a longer one is cut at its last
/// clause boundary ("; ", ", ", ": ", " (") in the second half of the room, else at its last
/// space, never in a word, with "…".
fn first_line(s: &str) -> String {
    let (line, _) = first_sentence(s);
    if line.chars().count() <= LAST_OUTCOME_CHARS {
        return line.to_string();
    }
    let room = line
        .char_indices()
        .nth(LAST_OUTCOME_CHARS)
        .map_or(line.len(), |(i, _)| i);
    let head = &line[..room];
    let clause = ["; ", ", ", ": ", " ("]
        .iter()
        .filter_map(|b| head.rfind(b))
        .max()
        .filter(|&i| i >= room / 2);
    let cut = clause.or_else(|| head.rfind(' ')).unwrap_or(room);
    format!(
        "{}\u{2026}",
        line[..cut].trim_end_matches([',', ';', ':', ' '])
    )
}

/// A finished job's Progress cell on the Jobs tab: its first line, and the rest behind More.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(in crate::server) struct Outcome {
    /// The first sentence (the state column already says done / failed / cancelled); for a
    /// failed job the cause, see [`outcome`].
    pub(in crate::server) head: String,
    /// The rest (a failed job's whole message, its joined output lines one per line); empty:
    /// no More.
    pub(in crate::server) more: String,
}

/// The [`Outcome`] of a finished job in `state` whose record says `text`: its summary (a leading
/// "done: " / "cancelled: " the state column repeats is dropped), or for a failed job its error
/// and the `stage` it failed in. A failed job's line is its cause: the trainer's last output line
/// when the message joins its lines (" | "), else the message's first sentence, followed by the
/// next sentence (the messages say what happened, then what to do).
pub(in crate::server) fn outcome(state: RunState, stage: Option<&str>, text: &str) -> Outcome {
    let text = text.trim();
    if state == RunState::Failed {
        let from = text.rfind(" | ").map_or(0, |i| i + 3);
        let (cause, rest) = first_sentence(&text[from..]);
        let (next, _) = first_sentence(rest);
        let head = if next.is_empty() || next.len() > 240 {
            cause.to_string()
        } else {
            format!("{cause} {next}")
        };
        let mut more = text.replace(" | ", "\n");
        if let Some(s) = stage {
            more = format!(
                "It failed while {s}:\n{}",
                crate::training::task::after_stage(s, &more)
            );
        }
        if more == head {
            more.clear();
        }
        return Outcome {
            head: capitalized(&head),
            more,
        };
    }
    let body = text
        .strip_prefix(state.as_str())
        .map_or(text, |b| b.trim_start_matches([':', '.', ' ']));
    let (head, rest) = first_sentence(body);
    Outcome {
        head: capitalized(head),
        more: rest.to_string(),
    }
}

/// "Import running: step 3 of 5, 45 %." or "Last import: <when>, done: 412 new frames." for the
/// jobs of `kind` among `runs` and `tasks` (oldest first): a busy one first (running, paused,
/// then the first queued), else the newest that ended, else that none ran yet.
#[cfg(test)]
pub(in crate::server) fn last_line(
    kind: HistoryKind,
    runs: &[RunRecord],
    tasks: &[TaskRecord],
) -> LastLine {
    last_line_with(kind, &[], runs, tasks)
}

/// [`last_line`] that also names a busy job of the kinds `also` (the Auto-label tab's overlap
/// checks, which Review starts and nothing else shows outside Jobs); the line of a finished job
/// stays `kind`'s.
pub(in crate::server) fn last_line_with(
    kind: HistoryKind,
    also: &[HistoryKind],
    runs: &[RunRecord],
    tasks: &[TaskRecord],
) -> LastLine {
    // (kind, id, state, created, outcome) of every job of the kinds, oldest first per kind.
    let of = |kind: HistoryKind| -> Vec<(HistoryKind, &str, RunState, &str, String)> {
        match kind {
            HistoryKind::Training => runs
                .iter()
                .map(|r| {
                    let outcome = run_outcome(r);
                    (kind, r.id.as_str(), r.state, r.created.as_str(), outcome)
                })
                .collect(),
            HistoryKind::Task(k) => tasks
                .iter()
                .filter(|t| t.kind == k)
                .map(|t| {
                    (
                        kind,
                        t.id.as_str(),
                        t.state,
                        t.created.as_str(),
                        t.describe(),
                    )
                })
                .collect(),
        }
    };
    let jobs = of(kind);
    let others: Vec<_> = also.iter().flat_map(|k| of(*k)).collect();
    let link = format!("/train/jobs?kind={}", kind.key());
    let busy = [RunState::Running, RunState::Paused, RunState::Queued]
        .into_iter()
        .find_map(|s| jobs.iter().chain(&others).find(|j| j.2 == s));
    if let Some((of_kind, id, state, _, outcome)) = busy {
        let link = format!("/train/jobs?kind={}", of_kind.key());
        let noun = capitalized(of_kind.noun());
        let text = match state {
            RunState::Queued => format!("{noun} queued."),
            RunState::Paused => format!("{noun} paused."),
            _ => format!(
                "{noun} running: {}.",
                first_line(outcome).trim_end_matches('.')
            ),
        };
        return LastLine {
            text,
            link: format!("{link}#job-{id}"),
            link_text: "See its progress".to_string(),
            busy: Some((*id).to_string()),
        };
    }
    let text = match jobs.iter().rev().find(|j| !j.2.is_busy()) {
        Some((_, _, _, created, outcome)) => format!(
            "Last {}: queued {}, {}.",
            kind.noun(),
            crate::clock::display_stored(created),
            first_line(outcome).trim_end_matches('.')
        ),
        None => format!("No {} yet.", kind.noun()),
    };
    LastLine {
        text,
        link,
        link_text: format!("All {} jobs", kind.label().to_lowercase()),
        busy: None,
    }
}

/// What a run came to, in the words of its row: the model it made, else its state's words.
fn run_outcome(r: &RunRecord) -> String {
    match (&r.state, &r.output) {
        (RunState::Done, Some(o)) => format!("done: made {}", o.name),
        _ => r.describe(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::train::runs::tests::record;
    use crate::training::dataset::SceneFilter;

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
                    all: false,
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
                all: false,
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
            "Nothing has run yet. Imports, auto-label runs, overlap checks, dataset checks and \
             training runs are listed here from the moment they are queued."
        );
        assert!(h.kinds.iter().all(|k| !k.selected));
        assert_eq!(h.all_href, "/train/jobs?all=1");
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
        assert_eq!(ids(&h)[..2], ["busy", "t104"]);
        let all = history(
            &[],
            &tasks,
            HistoryFilter {
                all: true,
                ..HistoryFilter::default()
            },
        );
        assert_eq!((all.rows.len(), all.more), (HISTORY_SHOWN + 6, 0));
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
}
