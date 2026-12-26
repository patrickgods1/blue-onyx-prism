//! Tests of the restart rule ([`super`]): which failure restarts a run, with what, and when no
//! more.

use super::*;

const START: Tries = Tries {
    batch: 16,
    workers: 4,
    gpu_retries: 0,
    host_retries: 0,
};

fn host() -> Ended {
    Ended {
        host_oom: true,
        ..Ended::default()
    }
}

fn gpu(epochs: usize) -> Ended {
    Ended {
        gpu_oom: true,
        epochs,
        ..Ended::default()
    }
}

#[test]
fn the_rules_of_a_restart() {
    let workers = |from, to| Some(Retry::FewerWorkers { from, to });
    let batch = |from, to| Some(Retry::SmallerBatch { from, to });
    let at = |batch, workers, gpu_retries, host_retries| Tries {
        batch,
        workers,
        gpu_retries,
        host_retries,
    };
    let cancelled = |e: Ended| Ended {
        cancelled: true,
        ..e
    };
    let kept = |e: Ended| Ended { keep: true, ..e };
    let table: [(&str, Ended, Tries, Option<Retry>); 22] = [
        ("no memory failure", Ended::default(), START, None),
        (
            "no memory failure, epochs",
            Ended {
                epochs: 1,
                ..Ended::default()
            },
            START,
            None,
        ),
        // System memory: half the workers, the batch stays.
        ("host: halves the workers", host(), START, workers(4, 2)),
        (
            "host: 1 worker to 0",
            host(),
            at(16, 1, 0, 0),
            workers(1, 0),
        ),
        (
            "host: 3 workers to 1",
            host(),
            at(16, 3, 0, 2),
            workers(3, 1),
        ),
        ("host: no worker left", host(), at(16, 0, 0, 0), None),
        ("host: retries used up", host(), at(16, 4, 0, 3), None),
        (
            "host: GPU retries do not count",
            host(),
            at(16, 4, 3, 0),
            workers(4, 2),
        ),
        ("host: cancelled", cancelled(host()), START, None),
        ("host: checkpoints kept", kept(host()), START, None),
        // Epochs alone do not stop it: the kept checkpoints do.
        (
            "host: after epochs",
            Ended {
                epochs: 5,
                ..host()
            },
            START,
            workers(4, 2),
        ),
        // GPU memory: half the batch, only early.
        ("gpu: halves the batch", gpu(0), START, batch(16, 8)),
        ("gpu: 3 to 1", gpu(0), at(3, 4, 0, 0), batch(3, 1)),
        ("gpu: 2 to 1", gpu(2), at(2, 4, 2, 0), batch(2, 1)),
        ("gpu: batch 1", gpu(0), at(1, 4, 0, 0), None),
        ("gpu: retries used up", gpu(0), at(16, 4, 3, 0), None),
        ("gpu: 3 epochs finished", gpu(OOM_RETRY_EPOCHS), START, None),
        ("gpu: cancelled", cancelled(gpu(0)), START, None),
        ("gpu: checkpoints kept", kept(gpu(0)), START, None),
        // Both: fewer workers first; with no worker to halve, the batch.
        (
            "both: workers first",
            Ended {
                gpu_oom: true,
                ..host()
            },
            START,
            workers(4, 2),
        ),
        (
            "both, no worker: the batch",
            Ended {
                gpu_oom: true,
                ..host()
            },
            at(16, 0, 0, 0),
            batch(16, 8),
        ),
        (
            "both, host retries used up: the batch",
            Ended {
                gpu_oom: true,
                ..host()
            },
            at(16, 4, 0, 3),
            batch(16, 8),
        ),
    ];
    for (name, end, tries, want) in table {
        assert_eq!(next_attempt(&end, &tries), want, "{name}");
    }
}

#[test]
fn a_restart_moves_its_own_counter_and_says_what_it_does() {
    let r = next_attempt(&host(), &START).unwrap();
    assert_eq!(
        r.message(),
        "out of system memory with 4 data loader workers, retrying with 2"
    );
    assert_eq!(r.new_batch(), None);
    assert_eq!(
        r.next(START),
        Tries {
            workers: 2,
            host_retries: 1,
            ..START
        }
    );
    let r = next_attempt(
        &host(),
        &Tries {
            workers: 1,
            ..START
        },
    )
    .unwrap();
    assert_eq!(
        r.message(),
        "out of system memory with 1 data loader worker, retrying with 0"
    );
    let r = next_attempt(&gpu(1), &START).unwrap();
    assert_eq!(
        r.message(),
        "out of GPU memory at batch 16, retrying with batch 8"
    );
    assert_eq!(r.new_batch(), Some(8));
    assert_eq!(
        r.next(START),
        Tries {
            batch: 8,
            gpu_retries: 1,
            ..START
        }
    );
}

#[test]
fn restarts_stop_after_the_last_retry() {
    // Out of GPU memory every time from batch 64: 32, 16, 8, then the run fails.
    let mut at = Tries { batch: 64, ..START };
    let mut batches = Vec::new();
    while let Some(r) = next_attempt(&gpu(0), &at) {
        at = r.next(at);
        batches.push(at.batch);
    }
    assert_eq!(batches, [32, 16, 8]);
    assert_eq!(at.gpu_retries, OOM_RETRIES);
    // Out of system memory every time from 8 workers: 4, 2, 1, then the run fails.
    let mut at = Tries {
        workers: 8,
        ..START
    };
    let mut workers = Vec::new();
    while let Some(r) = next_attempt(&host(), &at) {
        at = r.next(at);
        workers.push(at.workers);
    }
    assert_eq!(workers, [4, 2, 1]);
    assert_eq!(at.batch, START.batch);
}
