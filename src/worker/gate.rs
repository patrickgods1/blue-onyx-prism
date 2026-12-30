//! The [`LoadGate`]: a one-shot signal a worker opens once its startup load is over. The next model
//! in config order waits on it, asleep on a condvar until the gate opens, its stop token is
//! cancelled or a timeout passes.

use crate::sync::LockExt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// One-shot "this worker is done with its startup load" signal, used by the registry to make
/// workers compile strictly in config order.
#[derive(Clone, Debug, Default)]
pub struct LoadGate(Arc<(Mutex<bool>, Condvar)>);

impl LoadGate {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn open(&self) {
        let (lock, cv) = &*self.0;
        let mut g = lock.lock_recover();
        *g = true;
        cv.notify_all();
    }

    pub fn is_open(&self) -> bool {
        *self.0.0.lock_recover()
    }

    /// Block until the gate opens or `shutdown` is cancelled. Returns true when opened.
    pub fn wait(&self, shutdown: &CancellationToken) -> bool {
        loop {
            match self.wait_timeout(shutdown, GATE_WAIT_SLICE) {
                GateWait::Open => return true,
                GateWait::Cancelled => return false,
                GateWait::TimedOut => {}
            }
        }
    }

    /// Block until the gate opens, `stop` is cancelled (the token or a parent) or `timeout`
    /// passes, whichever comes first. The thread sleeps on the gate's condvar the whole time: a
    /// cancel wakes it through the token's waker, so nothing polls.
    pub fn wait_timeout(&self, stop: &CancellationToken, timeout: Duration) -> GateWait {
        let (lock, cv) = &*self.0;
        let woke = Arc::new(AtomicBool::new(false));
        let waker = std::task::Waker::from(Arc::new(GateWaker {
            gate: self.0.clone(),
            woke: woke.clone(),
        }));
        let mut cx = std::task::Context::from_waker(&waker);
        let mut cancelled = std::pin::pin!(stop.cancelled());
        let end = Instant::now().checked_add(timeout);
        loop {
            // Polled without the gate's lock: the waker takes it.
            if cancelled.as_mut().poll(&mut cx).is_ready() {
                return GateWait::Cancelled;
            }
            let g = lock.lock_recover();
            if *g {
                return GateWait::Open;
            }
            // A wake that came since the poll: look at the token again. Checked under the lock
            // the waker takes before it notifies, so a later wake finds this thread waiting.
            if woke.swap(false, Ordering::AcqRel) {
                continue;
            }
            let left = match end {
                Some(end) => match end.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => left,
                    _ => return GateWait::TimedOut,
                },
                None => GATE_WAIT_SLICE,
            };
            drop(cv.wait_timeout(g, left).unwrap_or_else(|e| e.into_inner()));
        }
    }
}

/// Longest single condvar wait of [`LoadGate::wait`] (it waits again until the gate opens or
/// its token is cancelled; both wake it at once, so this only bounds one wait call).
const GATE_WAIT_SLICE: Duration = Duration::from_secs(3600);

/// How a [`LoadGate::wait_timeout`] ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateWait {
    /// The gate is open.
    Open,
    /// The token was cancelled first.
    Cancelled,
    /// Neither within the timeout.
    TimedOut,
}

/// Wakes a [`LoadGate::wait_timeout`] when its token is cancelled.
struct GateWaker {
    gate: Arc<(Mutex<bool>, Condvar)>,
    woke: Arc<AtomicBool>,
}

impl std::task::Wake for GateWaker {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woke.store(true, Ordering::Release);
        // Taken (and dropped) before the notify: a waiter that checked `woke` under the lock
        // before the store is now waiting, so the notify reaches it.
        drop(self.gate.0.lock_recover());
        self.gate.1.notify_all();
    }
}

#[cfg(test)]
mod tests;
