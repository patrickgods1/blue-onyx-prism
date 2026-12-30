//! Tests of following a queued job ([`super`]): each log line once, long bursts and the progress
//! lines.

use super::*;
use crate::training::service::push_log;

/// A followed record: its state, line, key and log tail with the push count.
#[derive(Clone, Default)]
struct Rec {
    busy: bool,
    running: bool,
    line: String,
    key: u32,
    log: Vec<String>,
}

fn show(r: &Rec) -> Shown<'_, u32> {
    Shown {
        busy: r.busy,
        running: r.running,
        line: r.line.clone(),
        key: r.key,
        log: &r.log,
    }
}

/// Follow the scripted polls `polls` (each a record and its push count); what was printed,
/// how often the cancel was passed on, and the returned record's line.
fn run(
    polls: Vec<(Rec, u64)>,
    cancel: bool,
    verbose: bool,
) -> (Vec<String>, usize, Option<String>) {
    let mut polls = polls.into_iter();
    let cancels = std::cell::Cell::new(0);
    let mut printed = Vec::new();
    let mut seen = 0;
    let end = follow(
        || polls.next(),
        show,
        0,
        &AtomicBool::new(cancel),
        &|| cancels.set(cancels.get() + 1),
        verbose,
        &mut |_| seen += 1,
        &mut |l| printed.push(l.to_string()),
    );
    assert!(seen > 0 || end.is_none());
    (printed, cancels.get(), end.map(|r| r.line))
}

/// A running record at `key` with line `line` and the tail `log` / `seq`.
fn at(line: &str, key: u32, log: &[String], seq: u64) -> (Rec, u64) {
    let r = Rec {
        busy: true,
        running: true,
        line: line.into(),
        key,
        log: log.to_vec(),
    };
    (r, seq)
}

/// QA-249 / QA-039: a job printing 200 lines, read 10 per poll: every line once, in order,
/// past the tail's cap of 60; nothing without `--verbose`.
#[test]
fn two_hundred_lines_are_each_printed_once_in_order() {
    let (mut log, mut seq) = (Vec::new(), 0u64);
    let mut polls = Vec::new();
    for chunk in 0..20 {
        for i in 0..10 {
            push_log(&mut log, &mut seq, &format!("line {}", chunk * 10 + i));
        }
        polls.push(at("10% training", 1, &log, seq));
    }
    let mut done = polls.last().unwrap().0.clone();
    done.busy = false;
    done.running = false;
    done.line = "done".into();
    polls.push((done, seq));
    let (printed, cancels, end) = run(polls.clone(), false, true);
    let lines: Vec<&String> = printed.iter().filter(|l| l.starts_with("    ")).collect();
    let want: Vec<String> = (0..200).map(|i| format!("    line {i}")).collect();
    assert_eq!(lines, want.iter().collect::<Vec<_>>());
    assert_eq!(cancels, 0);
    assert_eq!(end.as_deref(), Some("done"));
    // The progress line once (it never changed).
    assert_eq!(printed.iter().filter(|l| *l == "10% training").count(), 1);
    let (quiet, _, _) = run(polls, false, false);
    assert_eq!(quiet, ["10% training"]);
}

/// Lines pushed and evicted between two polls are skipped: the tail holds the last 60 of a
/// burst of 100 (the full text is in the job's log file).
#[test]
fn a_burst_past_the_tail_shows_its_last_lines() {
    let (mut log, mut seq) = (Vec::new(), 0u64);
    for i in 0..100 {
        push_log(&mut log, &mut seq, &format!("line {i}"));
    }
    let (printed, _, end) = run(vec![at("x", 1, &log, seq)], false, true);
    let want: Vec<String> = (40..100).map(|i| format!("    line {i}")).collect();
    assert_eq!(printed[..60], want[..]);
    assert_eq!(printed[60], "x");
    assert_eq!(end, None, "the record vanished");
}

/// A progress line prints when it changed and its key did (else at most every 10 s), only
/// while running; the cancel is passed on at every poll while set.
#[test]
fn progress_lines_print_on_a_key_change_and_only_while_running() {
    let mut paused = at("paused", 3, &[], 0);
    paused.0.running = false;
    let mut done = at("done", 4, &[], 0);
    done.0.busy = false;
    done.0.running = false;
    let polls = vec![
        at("1% a", 1, &[], 0),
        at("1% a", 1, &[], 0),
        // Changed text, same key: within 10 s, not printed.
        at("1% a: detail", 1, &[], 0),
        at("2% b", 2, &[], 0),
        paused,
        done,
    ];
    let (printed, cancels, end) = run(polls.clone(), false, false);
    assert_eq!(printed, ["1% a", "2% b"]);
    assert_eq!(cancels, 0);
    assert_eq!(end.as_deref(), Some("done"));
    let (_, cancels, _) = run(polls, true, false);
    assert_eq!(cancels, 6);
    // The key before any line: a first line at that key waits like any unchanged key.
    let (printed, _, _) = run(vec![at("0% starting", 0, &[], 0)], false, false);
    assert!(printed.is_empty(), "{printed:?}");
}
