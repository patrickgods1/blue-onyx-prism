//! Tests of the backend reapers ([`super`]): the bound, what is leaked and which devices count as
//! hung.

use super::*;
use crate::backend::hang::BLOCKED_AFTER;
use crossbeam_channel::{Receiver, Sender, bounded};

const SOON: Duration = Duration::from_secs(10);

/// A value whose drop blocks until the test says so (a backend on a hung device).
struct Blocking {
    release: Receiver<()>,
    dropped: Sender<()>,
}

impl Drop for Blocking {
    fn drop(&mut self) {
        let _ = self.release.recv_timeout(SOON * 3);
        let _ = self.dropped.send(());
    }
}

fn blocking() -> (Blocking, Sender<()>, Receiver<()>) {
    let (release_tx, release) = bounded(1);
    let (dropped, dropped_rx) = bounded(1);
    (Blocking { release, dropped }, release_tx, dropped_rx)
}

/// Hand `what` over on `openvino:gpu`, counting as a hang at once.
fn hand_off<T: Send + 'static>(r: &'static Reapers, what: T) -> Handed {
    let now = Instant::now();
    r.hand_off("m", "openvino:gpu", now, now, what)
}

#[test]
fn the_caller_does_not_wait_and_the_drop_happens_once_the_hang_clears() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(2, &H);
    let (value, release, dropped) = blocking();
    // Returning here at all shows the caller did not wait: the drop blocks until the
    // release below.
    assert_eq!(hand_off(&R, value), Handed::Reaper);
    assert!(dropped.try_recv().is_err());
    assert!(!R.wait_idle(Duration::from_millis(1)));
    release.send(()).unwrap();
    dropped.recv_timeout(SOON).expect("dropped by the reaper");
    assert!(R.wait_idle(SOON));
}

#[test]
fn past_the_bound_a_value_is_leaked_and_never_dropped() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(2, &H);
    let held: Vec<_> = (0..2).map(|_| blocking()).collect();
    let mut releases = Vec::new();
    let mut drops = Vec::new();
    for (value, release, dropped) in held {
        assert_eq!(hand_off(&R, value), Handed::Reaper);
        releases.push(release);
        drops.push(dropped);
    }
    let (extra, extra_release, extra_dropped) = blocking();
    assert_eq!(hand_off(&R, extra), Handed::Leaked);
    // Never dropped, not even once it could finish.
    extra_release.send(()).unwrap();
    for r in &releases {
        r.send(()).unwrap();
    }
    for d in &drops {
        d.recv_timeout(SOON).expect("dropped by a reaper");
    }
    assert!(R.wait_idle(SOON));
    assert!(extra_dropped.try_recv().is_err());
    // The places came back.
    let (again, release, dropped) = blocking();
    assert_eq!(hand_off(&R, again), Handed::Reaper);
    release.send(()).unwrap();
    dropped.recv_timeout(SOON).unwrap();
    assert!(R.wait_idle(SOON));
}

#[test]
fn a_panicking_drop_gives_its_place_back() {
    struct Panics;
    impl Drop for Panics {
        fn drop(&mut self) {
            panic!("expected: a drop panics");
        }
    }
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(1, &H);
    assert_eq!(hand_off(&R, Panics), Handed::Reaper);
    assert!(R.wait_idle(SOON));
    assert_eq!(hand_off(&R, 1u8), Handed::Reaper);
    assert!(R.wait_idle(SOON));
}

fn dev(spec: &str) -> Device {
    *crate::backend::spec::parse(spec).unwrap().device().unwrap()
}

/// RA-082: a reaper still waiting on a device keeps that device from being tried again,
/// until it finishes; another device and the CPU stay retryable.
#[test]
fn a_blocked_reaper_holds_its_device_until_it_finishes() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(4, &H);
    let gpu = dev("openvino:gpu");
    let now = Instant::now;
    assert_eq!(R.hung(&gpu, now()), None);
    let (value, release, dropped) = blocking();
    assert_eq!(hand_off(&R, value), Handed::Reaper);
    let hung = R.hung(&gpu, now()).expect("held while its reaper waits");
    assert_eq!(hung.device, "openvino:gpu");
    assert_eq!(hung.blocked, 1);
    assert!(!hung.saturated);
    let text = hung.to_string();
    assert!(text.contains("still does not answer"), "{text}");
    assert!(text.contains("restart the service"), "{text}");
    // Read as a lost device: it stays a better device to try once the reaper is done.
    assert_eq!(
        crate::backend::plan::LoadFailure::of(&anyhow::Error::new(hung)),
        crate::backend::plan::LoadFailure::DeviceLost
    );
    assert_eq!(R.hung(&dev("openvino:gpu.1"), now()), None);
    assert_eq!(R.hung(&dev("ort:cuda"), now()), None);
    assert_eq!(R.hung(&dev("openvino:cpu"), now()), None);
    release.send(()).unwrap();
    dropped.recv_timeout(SOON).expect("dropped by the reaper");
    assert!(R.wait_idle(SOON));
    assert_eq!(R.hung(&gpu, now()), None, "retryable again once freed");
}

/// A reaper counts as a hang from the instant its caller gave: a normal free (a stopped
/// warm-up, an abort that returns) does not keep the device from the next load, unless every
/// reaper is busy: a hang there would leak then. Another GPU stays free until all of them count.
#[test]
fn a_reaper_counts_as_a_hang_from_the_given_instant() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(4, &H);
    let (value, release, dropped) = blocking();
    let since = Instant::now();
    let from = since + Duration::from_secs(180);
    assert_eq!(
        R.hand_off("m", "openvino:gpu", since, from, value),
        Handed::Reaper
    );
    // Every name of the device.
    for gpu in [dev("openvino:gpu"), dev("openvino:gpu.0")] {
        assert_eq!(R.hung(&gpu, from - Duration::from_secs(1)), None);
        let hung = R.hung(&gpu, from).expect("waited past the grace");
        assert_eq!(hung.blocked, 1);
        assert_eq!(hung.longest, Duration::from_secs(180));
    }
    let mut held = vec![(release, dropped)];
    for _ in 1..4 {
        let (value, release, dropped) = blocking();
        R.hand_off("m", "openvino:gpu", since, from, value);
        held.push((release, dropped));
    }
    let (gpu, other) = (dev("openvino:gpu"), dev("openvino:gpu.1"));
    let sooner = from - Duration::from_secs(1);
    let full = R.hung(&gpu, sooner).expect("no reaper is free");
    assert!(full.saturated && !full.hangs(), "{full}");
    assert_eq!(R.hung(&other, sooner), None);
    assert!(R.hung(&other, from).is_some_and(|h| h.saturated));
    for (release, dropped) in held {
        release.send(()).unwrap();
        dropped.recv_timeout(SOON).unwrap();
    }
    assert!(R.wait_idle(SOON));
    assert_eq!(R.hung(&gpu, from), None);
}

/// Every reaper waits on a hang: no device but a CPU is tried, since a new hang there would leak.
#[test]
fn with_every_reaper_on_a_hang_only_a_cpu_is_tried() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(1, &H);
    let (value, release, dropped) = blocking();
    assert_eq!(hand_off(&R, value), Handed::Reaper);
    let other = R
        .hung(&dev("ort:cuda:1"), Instant::now())
        .expect("saturated");
    assert!(other.saturated);
    assert_eq!(other.blocked, 0);
    assert!(other.to_string().contains("every thread"), "{other}");
    assert_eq!(R.hung(&dev("openvino:cpu"), Instant::now()), None);
    assert_eq!(R.hung(&dev("ort:cpu"), Instant::now()), None);
    release.send(()).unwrap();
    dropped.recv_timeout(SOON).unwrap();
    assert!(R.wait_idle(SOON));
    assert_eq!(R.hung(&dev("ort:cuda:1"), Instant::now()), None);
}

/// A bounded drop on a hung device, as ONNX Runtime's: it gives the session thread up (here
/// the token the test keeps) and leaves a mark.
struct GivesUp {
    hangs: &'static Hangs,
    since: Instant,
    session: std::sync::Weak<()>,
}

impl Drop for GivesUp {
    fn drop(&mut self) {
        self.hangs.mark(
            "ort:cuda:0",
            self.since,
            self.since + BLOCKED_AFTER,
            self.session.clone(),
        );
    }
}

/// The reaper of a backend whose drop gives up ends and gives its place back, and the
/// device still counts as hung. Five models on one GPU take no place, so another GPU is not
/// refused (four reapers kept waiting would refuse every GPU).
#[test]
fn hung_sessions_block_only_their_own_gpu() {
    static H: Hangs = Hangs::new();
    static R: Reapers = Reapers::new(MAX_REAPERS, &H);
    let since = Instant::now();
    let sessions: Vec<Arc<()>> = (0..5).map(|_| Arc::new(())).collect();
    for s in &sessions {
        let given_up = GivesUp {
            hangs: &H,
            since,
            session: Arc::downgrade(s),
        };
        assert_eq!(
            R.hand_off("m", "ort:cuda:0", since, since + BLOCKED_AFTER, given_up),
            Handed::Reaper
        );
        assert!(R.wait_idle(SOON));
    }
    let later = since + BLOCKED_AFTER * 2;
    let hung = R.hung(&dev("ort:cuda:0"), later).expect("they still hang");
    assert_eq!((hung.blocked, hung.saturated), (5, false));
    assert!(hung.hangs());
    assert_eq!(hung.longest, BLOCKED_AFTER * 2);
    // The other names of that GPU are refused, another GPU and a CPU are not.
    assert!(R.hung(&dev("ort:tensorrt"), later).is_some());
    assert_eq!(R.hung(&dev("ort:cuda:1"), later), None);
    assert_eq!(R.hung(&dev("ort:cpu"), later), None);
    drop(sessions);
    assert_eq!(R.hung(&dev("ort:cuda:0"), later), None, "they returned");
}

/// The text of a hang names the device, the one of busy reapers does not blame it, and both
/// read as a lost device (never as lack of memory, which would retire a serving copy).
#[test]
fn the_texts_read_as_a_lost_device() {
    use crate::backend::plan::LoadFailure;
    let hung = |blocked, saturated| Hung {
        device: "ort:cuda:0".into(),
        blocked,
        longest: Duration::from_secs(95),
        saturated,
    };
    assert_eq!(
        hung(1, false).to_string(),
        "ort:cuda:0 still does not answer: a call into it has not returned for 95 s (the \
             device driver may have hung); not trying it again until that call returns; restart \
             the service, or the machine if that does not help"
    );
    let two = hung(2, true).to_string();
    assert!(
        two.contains("2 calls into it have not returned, the oldest for 95 s"),
        "{two}"
    );
    assert!(hung(0, true).to_string().contains("every thread"));
    assert!(!hung(0, true).hangs());
    for h in [hung(1, false), hung(2, true), hung(0, true)] {
        let e = anyhow::Error::new(h.clone()).context("loading m.onnx");
        assert_eq!(LoadFailure::of(&e), LoadFailure::DeviceLost, "{h}");
    }
}
