//! Tests of the import's worker pools ([`super`]): how many workers, the order of lines, ticks and
//! results, and a cancel.

use super::*;
use std::sync::Mutex;
use std::time::Duration;

#[test]
fn worker_counts() {
    assert_eq!(extract_workers_for(0, 8, 12), 4);
    assert_eq!(extract_workers_for(0, 6, 12), 3);
    assert_eq!(extract_workers_for(0, 1, 12), 1);
    assert_eq!(
        extract_workers_for(0, 16, 2),
        2,
        "never more than the videos"
    );
    assert_eq!(extract_workers_for(6, 4, 10), 6, "an explicit count wins");
    assert_eq!(extract_workers_for(3, 8, 0), 1);
    assert_eq!(analyse_threads_for(8, 2000), 7);
    assert_eq!(analyse_threads_for(1, 2000), 1);
    assert_eq!(analyse_threads_for(8, 10), 2);
    assert_eq!(analyse_threads_for(8, 0), 1);
}

/// Peak number of `work` calls running at once.
struct Peak {
    now: AtomicUsize,
    peak: AtomicUsize,
}

impl Peak {
    fn enter(&self) {
        let n = self.now.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(n, Ordering::SeqCst);
    }
    fn leave(&self) {
        self.now.fetch_sub(1, Ordering::SeqCst);
    }
}

#[test]
fn lines_go_through_the_calling_thread_and_results_come_back_by_index() {
    let peak = Peak {
        now: AtomicUsize::new(0),
        peak: AtomicUsize::new(0),
    };
    let me = std::thread::current().id();
    let cancel = AtomicBool::new(false);
    let mut lines: Vec<(usize, String)> = Vec::new();
    let mut finished = Vec::new();
    let work = |i: usize, line: &mut dyn FnMut(&str)| -> Result<usize> {
        peak.enter();
        // Later items finish first.
        std::thread::sleep(Duration::from_millis(5 * (10 - i as u64)));
        line(&format!("item {i}"));
        peak.leave();
        if i == 3 {
            anyhow::bail!("item 3 failed");
        }
        Ok(i * 10)
    };
    let out = run_with_lines(
        10,
        3,
        &work,
        &mut |e| {
            assert_eq!(std::thread::current().id(), me);
            match e {
                Event::Line(i, l) => lines.push((i, l.to_string())),
                Event::Finished(i) => finished.push(i),
                Event::Started(_) | Event::Tick(_) => {}
            }
        },
        &cancel,
    );
    let p = peak.peak.load(Ordering::SeqCst);
    assert!(p > 1 && p <= 3, "peak {p}");
    assert_eq!(out.len(), 10);
    for (i, r) in out.iter().enumerate() {
        match r.as_ref().unwrap() {
            Ok(v) => assert_eq!(*v, i * 10),
            Err(e) => assert!(i == 3 && e.to_string().contains("item 3")),
        }
    }
    assert_eq!(lines.len(), 10);
    assert!(lines.iter().all(|(i, l)| *l == format!("item {i}")));
    assert_ne!(finished, (0..10).collect::<Vec<_>>(), "out of order");
}

#[test]
fn ticks_come_in_order_with_the_lines_of_their_item() {
    let me = std::thread::current().id();
    let cancel = AtomicBool::new(false);
    let mut seen: Vec<(usize, String)> = Vec::new();
    let work = |i: usize, note: &mut dyn FnMut(Note<'_>)| -> Result<usize> {
        for k in 0..3 {
            note(Note::Line(&format!("{i}.{k}")));
            note(Note::Tick);
        }
        Ok(i)
    };
    let out = run_with_notes(
        6,
        3,
        &work,
        &mut |e| {
            assert_eq!(std::thread::current().id(), me);
            match e {
                Event::Line(i, l) => seen.push((i, l.to_string())),
                Event::Tick(i) => seen.push((i, "tick".into())),
                Event::Started(_) | Event::Finished(_) => {}
            }
        },
        &cancel,
    );
    assert!(
        out.iter()
            .enumerate()
            .all(|(i, r)| r.as_ref().unwrap().as_ref().unwrap() == &i)
    );
    for i in 0..6 {
        let mine: Vec<&str> = seen
            .iter()
            .filter(|(k, _)| *k == i)
            .map(|(_, l)| l.as_str())
            .collect();
        let want = [
            format!("{i}.0"),
            "tick".into(),
            format!("{i}.1"),
            "tick".into(),
            format!("{i}.2"),
            "tick".into(),
        ];
        assert_eq!(mine, want.iter().map(String::as_str).collect::<Vec<_>>());
    }
}

#[test]
fn a_cancel_stops_every_worker() {
    let cancel = AtomicBool::new(false);
    let started = Mutex::new(Vec::new());
    let work = |i: usize, _: &mut dyn FnMut(&str)| -> Result<()> {
        started.lock().unwrap().push(i);
        if i == 1 {
            cancel.store(true, Ordering::SeqCst);
        }
        while !cancel.load(Ordering::SeqCst) {
            std::thread::sleep(Duration::from_millis(1));
        }
        anyhow::bail!("cancelled")
    };
    let out = run_with_lines(50, 2, &work, &mut |_| {}, &cancel);
    let n = started.lock().unwrap().len();
    assert!(n <= 3, "{n} started");
    assert_eq!(out.iter().filter(|r| r.is_some()).count(), n);
    assert!(out[49].is_none());
}
