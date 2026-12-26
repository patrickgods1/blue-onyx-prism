//! The polling core the CLI's job commands share (`train run`, `train retry-export` and the task
//! commands: import, auto-label, overlaps, refine): poll a queued job until it is no longer busy,
//! pass a Ctrl-C on, print the log lines new since the last poll (`--verbose`, through
//! [`LogFollower`]) and a progress line when it changed, then hand the final record back. What
//! each command prints at the end stays its own.

use crate::training::service::LogFollower;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// A progress line that changed but not in its key is printed at most this often.
pub(super) const QUIET_PRINT_EVERY: Duration = Duration::from_secs(10);

/// What one poll of a followed job shows ([`follow`]).
pub(super) struct Shown<'a, K> {
    /// Still queued, running or paused: the follower polls again.
    pub busy: bool,
    /// Running: progress lines print only then.
    pub running: bool,
    /// The progress line.
    pub line: String,
    /// What prints a changed line at once (the stage and percent of a run, a task's step; the
    /// line itself to print every change); a change outside it prints at most every
    /// [`QUIET_PRINT_EVERY`].
    pub key: K,
    /// The record's log tail ([`crate::training::service::push_log`]).
    pub log: &'a [String],
}

/// Follow a job: `poll` gives its record and the push count of its log (None once the record is
/// gone), `show` how the record reads. Per poll, in order: a set `cancel` calls `on_cancel` (every
/// poll while set, as the commands always did), the new log lines go to `out` indented by four
/// spaces when `verbose`, `each` sees the record (a run's one-time balance note), and a running
/// job's progress line goes to `out` when it differs from the last one printed and its key
/// changed since that one, or [`QUIET_PRINT_EVERY`] passed (`first` is the key before any
/// line). Returns the first record that is no longer busy; None when the record vanished.
#[allow(
    clippy::too_many_arguments,
    reason = "the job's poll and view, its cancel, the output and the one per-poll extra"
)]
pub(super) fn follow<R, K: PartialEq>(
    mut poll: impl FnMut() -> Option<(R, u64)>,
    show: impl for<'a> Fn(&'a R) -> Shown<'a, K>,
    first: K,
    cancel: &AtomicBool,
    on_cancel: &dyn Fn(),
    verbose: bool,
    each: &mut dyn FnMut(&R),
    out: &mut dyn FnMut(&str),
) -> Option<R> {
    let mut last_line = String::new();
    let mut last_key = first;
    let mut last_print = Instant::now();
    // QA-039: followed by the push count, not the tail's length (which stops at its cap).
    let mut follower = LogFollower::new();
    while let Some((r, seq)) = poll() {
        if cancel.load(Ordering::Relaxed) {
            on_cancel();
        }
        let s = show(&r);
        let fresh = follower.new_lines(s.log, seq);
        if verbose {
            for l in fresh {
                out(&format!("    {l}"));
            }
        }
        each(&r);
        if s.running
            && s.line != last_line
            && (s.key != last_key || last_print.elapsed() >= QUIET_PRINT_EVERY)
        {
            out(&s.line);
            last_line = s.line;
            last_key = s.key;
            last_print = Instant::now();
        }
        if !s.busy {
            return Some(r);
        }
    }
    None
}

#[cfg(test)]
mod tests;
