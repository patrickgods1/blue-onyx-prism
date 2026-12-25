//! Tests of the recovery supervisor ([`super`]): the retry delays, what ends the retries, and the
//! tries for a better device.

use super::*;

#[test]
fn doubling_doubles_from_the_first_delay_up_to_the_cap() {
    let s = Duration::from_secs;
    assert_eq!(doubling(s(3), s(100), 0), s(3));
    assert_eq!(doubling(s(3), s(100), 1), s(3));
    assert_eq!(doubling(s(3), s(100), 2), s(6));
    assert_eq!(doubling(s(3), s(100), 6), s(96));
    assert_eq!(doubling(s(3), s(100), 7), s(100));
    assert_eq!(doubling(s(3), s(100), u32::MAX), s(100));
    // A first delay above the cap is capped; a huge one does not overflow.
    assert_eq!(doubling(s(200), s(100), 1), s(100));
    assert_eq!(doubling(Duration::MAX, s(100), 17), s(100));
}

#[test]
fn delays_double_up_to_the_cap() {
    assert_eq!(Recovery::delay(0), FIRST_DELAY);
    assert_eq!(Recovery::delay(1), FIRST_DELAY);
    assert_eq!(Recovery::delay(2), FIRST_DELAY * 2);
    assert_eq!(Recovery::delay(3), FIRST_DELAY * 4);
    assert_eq!(Recovery::delay(9), FIRST_DELAY * 256);
    assert_eq!(Recovery::delay(10), MAX_DELAY);
    assert_eq!(Recovery::delay(40), MAX_DELAY);
    assert_eq!(Recovery::delay(u32::MAX), MAX_DELAY);
}

#[test]
fn stuck_model_reloads_after_the_first_delay_then_backs_off() {
    let t0 = Instant::now();
    let mut r = Recovery::default();
    let stuck = [("a", Status::Stuck), ("b", Status::Ready)];
    // Seen stuck: not yet.
    assert!(r.due(t0, stuck).is_empty());
    assert!(r.due(t0 + FIRST_DELAY / 2, stuck).is_empty());
    // First reload after FIRST_DELAY.
    let d = r.due(t0 + FIRST_DELAY, stuck);
    assert_eq!(
        d,
        vec![Reload {
            name: "a".into(),
            attempt: 1,
            next_delay: FIRST_DELAY * 2
        }]
    );
    // Reloading: nothing to do while it compiles.
    assert!(
        r.due(
            t0 + FIRST_DELAY + Duration::from_secs(1),
            [("a", Status::Other)]
        )
        .is_empty()
    );
    // Stuck again right away: waits for the doubled delay.
    let t1 = t0 + FIRST_DELAY + Duration::from_secs(2);
    assert!(r.due(t1, stuck).is_empty());
    let d = r.due(t0 + FIRST_DELAY * 3, stuck);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].attempt, 2);
    assert_eq!(d[0].next_delay, FIRST_DELAY * 4);
}

#[test]
fn a_stable_model_starts_over() {
    let t0 = Instant::now();
    let mut r = Recovery::default();
    let stuck = [("a", Status::Stuck)];
    r.due(t0, stuck);
    assert_eq!(r.due(t0 + FIRST_DELAY, stuck).len(), 1);
    // Ready, but not for long enough: the streak continues (the next reload still waits
    // for the doubled delay).
    let ready = [("a", Status::Ready)];
    let soon = t0 + FIRST_DELAY + Duration::from_secs(5);
    r.due(soon, ready);
    assert_eq!(r.tracked(), 1);
    let d = r.due(soon, stuck);
    assert!(d.is_empty(), "{d:?}");
    // Served for STABLE after the reload: forgotten, the next failure is attempt 1 again.
    r.due(t0 + FIRST_DELAY + STABLE, ready);
    assert_eq!(r.tracked(), 0);
    r.due(t0 + FIRST_DELAY + STABLE, stuck);
    let d = r.due(t0 + FIRST_DELAY * 2 + STABLE, stuck);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].attempt, 1);
}

#[test]
fn removed_models_are_forgotten_and_load_failures_ignored() {
    let t0 = Instant::now();
    let mut r = Recovery::default();
    r.due(t0, [("a", Status::Stuck), ("b", Status::Other)]);
    assert_eq!(r.tracked(), 1);
    r.due(t0, [("b", Status::Other)]);
    assert_eq!(r.tracked(), 0);
    assert!(r.due(t0 + MAX_DELAY, [("b", Status::Other)]).is_empty());
}

#[test]
fn a_reload_that_loads_nowhere_stays_on_the_backoff() {
    let t0 = Instant::now();
    let mut r = Recovery::default();
    r.due(t0, [("a", Status::Stuck)]);
    assert_eq!(r.due(t0 + FIRST_DELAY, [("a", Status::Stuck)]).len(), 1);
    // The reload ran on every candidate and failed: the delays go on doubling.
    let failed = [("a", Status::ReloadFailed)];
    let t1 = t0 + FIRST_DELAY;
    assert!(r.due(t1 + FIRST_DELAY, failed).is_empty());
    let d = r.due(t1 + FIRST_DELAY * 2, failed);
    assert_eq!(d.len(), 1);
    assert_eq!((d[0].attempt, d[0].next_delay), (2, FIRST_DELAY * 4));
    let t2 = t1 + FIRST_DELAY * 2;
    assert!(r.due(t2 + FIRST_DELAY * 3, failed).is_empty());
    let d = r.due(t2 + FIRST_DELAY * 4, failed);
    assert_eq!((d[0].attempt, d[0].next_delay), (3, FIRST_DELAY * 8));
    // The delay stops growing at the cap, and retries never end.
    let mut t = t2 + FIRST_DELAY * 4;
    for attempt in 4..20 {
        t += MAX_DELAY;
        let d = r.due(t, failed);
        assert_eq!(d.len(), 1, "attempt {attempt}");
        assert_eq!(d[0].attempt, attempt);
        assert!(d[0].next_delay <= MAX_DELAY);
    }
    // Back up: stable service starts over.
    r.due(t + STABLE, [("a", Status::Ready)]);
    assert_eq!(r.tracked(), 0);
}

#[test]
fn a_saved_config_or_a_disable_ends_the_retries() {
    let t0 = Instant::now();
    let mut r = Recovery::default();
    r.due(t0, [("a", Status::Stuck)]);
    assert_eq!(r.due(t0 + FIRST_DELAY, [("a", Status::Stuck)]).len(), 1);
    // The operator saved the config: that worker is no automatic reload, so its failure to
    // load shows as `Other` and nothing retries it.
    assert!(r.due(t0 + MAX_DELAY, [("a", Status::Other)]).is_empty());
    assert!(r.due(t0 + MAX_DELAY * 2, [("a", Status::Other)]).is_empty());
    // Disabled: gone from the list, forgotten.
    r.due(t0 + MAX_DELAY * 3, []);
    assert_eq!(r.tracked(), 0);
}

fn better(device: crate::backend::spec::Device) -> Better {
    Better {
        candidate: crate::backend::Candidate {
            device,
            fell_back: false,
            note: None,
        },
        failure: crate::backend::plan::LoadFailure::Memory,
        reason: "CL_OUT_OF_RESOURCES".into(),
    }
}

#[test]
fn upgrade_delays_double_up_to_the_cap() {
    assert_eq!(Upgrades::delay(1), Duration::from_secs(5 * 60));
    assert_eq!(Upgrades::delay(2), Duration::from_secs(10 * 60));
    assert_eq!(Upgrades::delay(3), Duration::from_secs(20 * 60));
    assert_eq!(Upgrades::delay(4), Duration::from_secs(40 * 60));
    assert_eq!(Upgrades::delay(5), UPGRADE_MAX_DELAY);
    assert_eq!(Upgrades::delay(u32::MAX), UPGRADE_MAX_DELAY);
}

#[test]
fn a_better_device_is_tried_on_a_long_backoff() {
    use crate::backend::spec::{Device, Runtime, Target};
    let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
    let t0 = Instant::now();
    let mut u = Upgrades::default();
    let b = better(gpu);
    let list = [("a", &b, false)];
    assert!(u.due(t0, list, false).is_empty());
    assert!(u.due(t0 + UPGRADE_FIRST_DELAY / 2, list, false).is_empty());
    let t1 = t0 + UPGRADE_FIRST_DELAY;
    let d = u.due(t1, list, false);
    assert_eq!(d.len(), 1);
    assert_eq!(d[0].attempt, 1);
    assert_eq!(d[0].better, b);
    assert_eq!(d[0].next_delay, UPGRADE_FIRST_DELAY * 2);
    // Under way: the schedule stays. Failed: the current worker stays and the next try
    // waits for the doubled delay.
    assert!(u.due(t1, [("a", &b, true)], false).is_empty());
    assert_eq!(u.tracked(), 1);
    assert!(u.due(t1 + UPGRADE_FIRST_DELAY, list, false).is_empty());
    let t2 = t1 + UPGRADE_FIRST_DELAY * 2;
    assert_eq!(u.due(t2, list, false)[0].attempt, 2);
    // A GPU job holds the device: nothing starts, and the try comes when it ends.
    let t3 = t2 + UPGRADE_FIRST_DELAY * 4;
    assert!(u.due(t3, list, true).is_empty());
    assert!(u.due(t3 + UPGRADE_MAX_DELAY, list, true).is_empty());
    assert_eq!(u.due(t3 + UPGRADE_MAX_DELAY, list, false)[0].attempt, 3);
    // Moved, or the tries ended: forgotten.
    u.due(t3 + UPGRADE_MAX_DELAY, [], false);
    assert_eq!(u.tracked(), 0);
}

#[test]
fn another_better_device_starts_over() {
    use crate::backend::spec::{Device, Runtime, Target};
    let gpu = better(Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap());
    let other = better(Device::new(Runtime::Ort, Target::Cpu, None).unwrap());
    let t0 = Instant::now();
    let mut u = Upgrades::default();
    let list = [("a", &gpu, false)];
    u.due(t0, list, false);
    assert_eq!(u.due(t0 + UPGRADE_FIRST_DELAY, list, false).len(), 1);
    let t1 = t0 + UPGRADE_FIRST_DELAY;
    let list = [("a", &other, false)];
    assert!(u.due(t1, list, false).is_empty());
    assert!(u.due(t1 + UPGRADE_FIRST_DELAY / 2, list, false).is_empty());
    let d = u.due(t1 + UPGRADE_FIRST_DELAY, list, false);
    assert_eq!(d[0].attempt, 1);
}

#[test]
fn status_of_handles() {
    use crate::metrics::ModelMetrics;
    use std::sync::Arc;
    let m = Arc::new(ModelMetrics::new("x", "CPU", ""));
    let h = WorkerHandle::failed("x", "could not load", m);
    assert_eq!(Status::of(&h), Status::Other);
    h.stuck_flag()
        .store(true, std::sync::atomic::Ordering::Release);
    assert_eq!(Status::of(&h), Status::Stuck);
    h.state.set(ModelState::Ready);
    assert_eq!(Status::of(&h), Status::Ready);
    h.join();
    // A worker of an automatic reload that failed to load is the supervisor's business.
    let mut h = WorkerHandle::failed("y", "every device failed", Arc::new(metric()));
    assert_eq!(Status::of(&h), Status::Other);
    h.set_history(true, None);
    assert_eq!(Status::of(&h), Status::ReloadFailed);
    h.state.set(ModelState::Initializing);
    assert_eq!(Status::of(&h), Status::Other);
}

fn metric() -> crate::metrics::ModelMetrics {
    crate::metrics::ModelMetrics::new("y", "CPU", "")
}

fn gpu_better() -> Better {
    Better {
        candidate: crate::backend::Candidate {
            device: *crate::backend::spec::parse("openvino:gpu")
                .unwrap()
                .device()
                .unwrap(),
            fell_back: false,
            note: None,
        },
        failure: crate::backend::plan::LoadFailure::DeviceLost,
        reason: "warm-up did not finish".into(),
    }
}

/// RA-082: a held try is logged once when it starts and once when it ends, and a model that
/// stops listing a better device is forgotten.
#[test]
fn holds_log_each_change_once() {
    let b = gpu_better();
    let hung = crate::worker::Hung {
        device: "openvino:gpu".into(),
        blocked: 1,
        longest: Duration::from_secs(400),
        saturated: false,
    };
    let mut h = Holds::default();
    assert_eq!(h.note("a", &b, None), None);
    assert_eq!(h.note("a", &b, Some(&hung)), Some(HoldChange::Held));
    assert_eq!(h.note("a", &b, Some(&hung)), None);
    assert_eq!(h.held(), 1);
    assert_eq!(h.note("a", &b, None), Some(HoldChange::Released));
    assert_eq!(h.note("a", &b, None), None);
    assert_eq!(h.note("b", &b, Some(&hung)), Some(HoldChange::Held));
    h.forget_others(["a"]);
    assert_eq!(h.held(), 0);
}

/// A held try is passed to the schedule as one under way: it keeps its place and starts
/// once the hold ends, with no new first delay.
#[test]
fn a_held_try_keeps_its_place_in_the_schedule() {
    let b = gpu_better();
    let t0 = Instant::now();
    let mut u = Upgrades::default();
    assert!(u.due(t0, [("a", &b, false)], false).is_empty());
    let due = t0 + UPGRADE_FIRST_DELAY;
    // Held (hung) when due: nothing starts, the model stays on the schedule.
    assert!(u.due(due, [("a", &b, true)], false).is_empty());
    assert_eq!(u.tracked(), 1);
    // Released a minute later: the try starts at once.
    let tries = u.due(due + Duration::from_secs(60), [("a", &b, false)], false);
    assert_eq!(tries.len(), 1);
    assert_eq!(tries[0].attempt, 1);
}
