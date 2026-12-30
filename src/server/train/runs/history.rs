//! The Jobs tab's history (`GET /train/jobs?kind=&failed=1&all=1`, `train/jobs.html`) and the one
//! line Import, Auto-label and Train show of their jobs ([`last_line`]).
//!
//! The history is one table of the queue's jobs, runs and tasks alike: the busy ones first (running
//! and paused, then queued, each in queue order) with their controls and, for a run, its charts
//! open; then the finished ones, newest end first, the newest [`HISTORY_SHOWN`] (`shown=<n>`: the
//! newest n, *Show N more*) unless `all=1`. `kind=` keeps one kind, `failed=1` the failed jobs
//! only. A finished row is one line until its outcome's More opens the rest (`train/jobs.html`). Everything comes from the records the
//! queue already holds (`runs.json`, `tasks.json`): nothing is walked for it but the folder of a
//! failed or cancelled run, for its size ([`crate::training::retry::sizes`], as on the Models tab).

use super::view::{RunRow, run_row};
use crate::server::train::tasks::{TaskRow, task_row};
use crate::text::capitalized;
use crate::training::ledger::Offers;
use crate::training::retry::sizes::PageSizes;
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

/// What the history shows (`GET /train/jobs?kind=<kind>&failed=1&shown=<n>&all=1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(in crate::server) struct HistoryFilter {
    pub(in crate::server) kind: Option<HistoryKind>,
    /// Failed jobs only.
    pub(in crate::server) failed: bool,
    /// Every finished job, not only the newest [`HISTORY_SHOWN`].
    pub(in crate::server) all: bool,
    /// The newest this many finished jobs (*Show N more*); None (or fewer than
    /// [`HISTORY_SHOWN`]) is [`HISTORY_SHOWN`]. `all` wins.
    pub(in crate::server) shown: Option<usize>,
}

impl HistoryFilter {
    /// The filter of the query's fields; an unknown kind is every kind.
    pub(in crate::server) fn of(fields: &[(String, String)]) -> Self {
        use crate::server::form::{checked, field};
        Self {
            kind: field(fields, "kind").and_then(HistoryKind::parse),
            failed: checked(fields, "failed"),
            all: checked(fields, "all"),
            shown: field(fields, "shown")
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|&n| n > HISTORY_SHOWN),
        }
    }

    /// How many finished jobs it lists before *Show N more* (`all` aside).
    fn cap(self) -> usize {
        self.shown.unwrap_or(HISTORY_SHOWN).max(HISTORY_SHOWN)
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
    pub(in crate::server) fn fields(self) -> Vec<(&'static str, String)> {
        let mut out = Vec::new();
        if let Some(k) = self.kind {
            out.push(("kind", k.key().to_string()));
        }
        if self.failed {
            out.push(("failed", "1".to_string()));
        }
        if self.all {
            out.push(("all", "1".to_string()));
        } else if let Some(n) = self.shown.filter(|&n| n > HISTORY_SHOWN) {
            out.push(("shown", n.to_string()));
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

/// Finished jobs the history lists before *Show N more* / *Show all* (and the step of *Show N
/// more*): a year of daily auto-label runs would otherwise measure every old run's folder and fill
/// the page.
pub(in crate::server) const HISTORY_SHOWN: usize = 25;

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
    /// Finished jobs left out by the cap (0 with `all`).
    pub(in crate::server) more: usize,
    /// The *Show N more* link (the next [`HISTORY_SHOWN`], or what is left; to the History
    /// card, `#history`) and its N; empty / 0 when nothing more is left out.
    pub(in crate::server) more_href: String,
    pub(in crate::server) more_step: usize,
    pub(in crate::server) kinds: Vec<KindChoice>,
    pub(in crate::server) failed_only: bool,
    /// The same filter with `all=1` (the *Show all* link, to the History card).
    pub(in crate::server) all_href: String,
    /// What an empty table says.
    pub(in crate::server) empty: String,
    /// Nothing has run at all (no filter): the empty table links to the first steps.
    pub(in crate::server) nothing_yet: bool,
    /// The filter's query (`?kind=import&failed=1`, empty for none): the address bar keeps it
    /// after a job action answers with the page (`train-jobs.js`).
    pub(in crate::server) query: String,
    /// The filter as form fields: every job action posts them, so its answer keeps the filter.
    pub(in crate::server) keep: Vec<(&'static str, String)>,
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

    fn row(&self, tasks: &[TaskRecord], offers: &Offers, sizes: &PageSizes<'_>) -> HistoryRow {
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
                run: Some(run_row(r, offers, sizes)),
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

/// The history of `runs` and `tasks` (oldest first, as the queue keeps them) under `filter`;
/// `offers` decides which failed runs have a Retry export button, `sizes` has what their files take.
pub(in crate::server) fn history(
    runs: &[RunRecord],
    tasks: &[TaskRecord],
    filter: HistoryFilter,
    offers: &Offers,
    sizes: &PageSizes<'_>,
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
        finished.min(filter.cap())
    };
    let more_step = (finished - keep).min(HISTORY_SHOWN);
    let rows = busy
        .iter()
        .chain(done.iter().take(keep))
        .map(|j| j.row(tasks, offers, sizes))
        .collect();
    let what = filter
        .kind
        .map_or("jobs".to_string(), |k| format!("{}s", k.noun()));
    let empty = match (filter.kind.is_some() || filter.failed, filter.failed) {
        (false, _) => "Nothing has run yet. Imports, auto-label runs, overlap checks, refine \
                       checks and training runs are listed here from the moment they are queued."
            .to_string(),
        (true, true) => format!("No failed {what}."),
        (true, false) => format!("No {what} yet."),
    };
    History {
        rows,
        finished,
        more: finished - keep,
        more_step,
        more_href: if more_step == 0 {
            String::new()
        } else {
            format!(
                "/train/jobs{}#history",
                HistoryFilter {
                    shown: Some(keep + more_step),
                    ..filter
                }
                .query()
            )
        },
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
            "/train/jobs{}#history",
            HistoryFilter {
                all: true,
                shown: None,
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
mod tests;
