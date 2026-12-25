//! Tests of the priority changes ([`super`]): which devices lower it, for the process, the thread
//! and a child.

use super::*;

#[test]
fn child_flags_add_below_normal_only_when_asked() {
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    assert_eq!(child_creation_flags(CREATE_NO_WINDOW, true), 0x0800_4000);
    assert_eq!(
        child_creation_flags(CREATE_NO_WINDOW, false),
        CREATE_NO_WINDOW
    );
    assert_eq!(child_creation_flags(0, true), BELOW_NORMAL_PRIORITY_CLASS);
    #[cfg(windows)]
    assert_eq!(
        BELOW_NORMAL_PRIORITY_CLASS,
        windows::Win32::System::Threading::BELOW_NORMAL_PRIORITY_CLASS.0
    );
}

#[test]
fn only_cpu_devices_lower() {
    for cpu in ["openvino:cpu", "ort:cpu", "CPU", "cpu", " OpenVINO:CPU "] {
        assert!(lowers_device(cpu), "{cpu}");
    }
    for other in [
        "auto",
        "openvino:gpu",
        "openvino:gpu.1",
        "GPU",
        "GPU.0",
        "openvino:npu",
        "NPU",
        "ort:cuda",
        "ort:cuda:1",
        "ort:tensorrt",
        "ort:directml:0",
        "ort:coreml",
        "",
        "nonsense",
    ] {
        assert!(!lowers_device(other), "{other}");
    }
}

/// The decision table: off, then CPU only, then whether the OS can switch per device.
#[test]
fn decision_table() {
    use Applied::*;
    let rows = [
        // (enabled, device, per_device) -> applied
        (true, "openvino:cpu", true, BelowNormal),
        (true, "ort:cpu", true, BelowNormal),
        (true, "CPU", true, BelowNormal),
        (true, "openvino:gpu.0", true, Normal),
        (true, "ort:cuda:0", true, Normal),
        (true, "ort:directml", true, Normal),
        (true, "ort:coreml", true, Normal),
        (true, "openvino:npu", true, Normal),
        (true, "auto", true, Normal),
        (false, "openvino:cpu", true, Off),
        (false, "ort:cuda", true, Off),
        (true, "openvino:cpu", false, Unchanged),
        (true, "openvino:gpu", false, Normal),
        (false, "ort:cpu", false, Off),
    ];
    for (enabled, device, per_device, want) in rows {
        assert_eq!(
            decide(enabled, device, per_device),
            want,
            "{enabled} {device} {per_device}"
        );
    }
    // Up front (Unix CLI): only an enabled CPU-only run where per-device switching is
    // impossible.
    assert!(lowers_up_front(true, true, false));
    assert!(!lowers_up_front(true, false, false));
    assert!(!lowers_up_front(false, true, false));
    assert!(!lowers_up_front(true, true, true));
}

/// The nice value of the calling thread (Linux: nice is per thread, so a fresh thread sees
/// no other test's change).
#[cfg(target_os = "linux")]
fn own_nice() -> i32 {
    // SAFETY: reads the calling thread's scheduling priority.
    unsafe { libc::getpriority(libc::PRIO_PROCESS, 0) }
}

#[test]
fn disabled_is_noop() {
    let p = DevicePriority::new(false);
    assert_eq!(p.current(), None);
    assert_eq!(p.enter("openvino:cpu"), Applied::Off);
    assert_eq!(p.current(), Some(Applied::Off));
    assert!(p.state.lock_recover().guard.is_none());
    #[cfg(target_os = "linux")]
    std::thread::spawn(|| {
        let before = own_nice();
        drop(lower_up_front(false, true));
        drop(lower_up_front(true, false));
        assert_eq!(own_nice(), before);
    })
    .join()
    .unwrap();
}

/// A CPU device lowers the process, a GPU device restores it, the end of the run too.
#[cfg(windows)]
#[test]
fn device_priority_switches_and_restores() {
    use windows::Win32::System::Threading::{
        BELOW_NORMAL_PRIORITY_CLASS, GetCurrentProcess, GetPriorityClass,
    };
    // SAFETY: reads this process's priority class.
    let class = || unsafe { GetPriorityClass(GetCurrentProcess()) };
    let before = class();
    assert_ne!(before, 0);
    let p = DevicePriority::new(true);
    assert_eq!(p.enter("openvino:cpu"), Applied::BelowNormal);
    assert_eq!(class(), BELOW_NORMAL_PRIORITY_CLASS.0);
    // Again on the same or another CPU device: still lowered, one guard.
    assert_eq!(p.enter("ort:cpu"), Applied::BelowNormal);
    assert_eq!(class(), BELOW_NORMAL_PRIORITY_CLASS.0);
    assert_eq!(p.enter("openvino:gpu.0"), Applied::Normal);
    assert_eq!(class(), before, "restored before the GPU device runs");
    assert_eq!(p.enter("CPU"), Applied::BelowNormal);
    assert_eq!(class(), BELOW_NORMAL_PRIORITY_CLASS.0);
    drop(p);
    assert_eq!(class(), before, "restored at the end of the run");
    // Up front is a no-op where the priority switches per device.
    drop(lower_up_front(true, true));
    assert_eq!(class(), before);
}

// QA-042: the Unix benchmark set nice 10 unconditionally, raising the priority of a CLI run
// started under `nice -n 15` (as root) or failing with EACCES and a false log line.
#[test]
fn benchmark_nice_never_lowers_a_higher_nice() {
    assert_eq!(benchmark_nice(0), Some(CHILD_NICE));
    assert_eq!(benchmark_nice(-1), Some(CHILD_NICE));
    assert_eq!(benchmark_nice(CHILD_NICE - 1), Some(CHILD_NICE));
    assert_eq!(benchmark_nice(CHILD_NICE), None);
    assert_eq!(benchmark_nice(15), None);
    assert_eq!(benchmark_nice(19), None);
}

#[test]
fn thread_action_table() {
    use ThreadAction::{BelowNormal, Keep, NiceAtLeast};
    use ThreadRole::{Background, Detection};
    let table = [
        (Os::Windows, Detection, Keep),
        (Os::Windows, Background, BelowNormal),
        (Os::Linux, Detection, Keep),
        (Os::Linux, Background, NiceAtLeast(BACKGROUND_NICE)),
        (Os::Other, Detection, Keep),
        (Os::Other, Background, Keep),
    ];
    for (os, role, want) in table {
        assert_eq!(thread_action(os, role), want, "{os:?} {role:?}");
    }
    // Nice only ever goes up: a thread already at or above the target is left alone.
    assert_eq!(nice_target(0, NiceAtLeast(10)), Some(10));
    assert_eq!(nice_target(-5, NiceAtLeast(10)), Some(10));
    assert_eq!(nice_target(10, NiceAtLeast(10)), None);
    assert_eq!(nice_target(15, NiceAtLeast(10)), None);
    assert_eq!(nice_target(0, Keep), None);
    assert_eq!(nice_target(0, BelowNormal), None);
    let here = Os::current();
    #[cfg(windows)]
    assert_eq!(here, Os::Windows);
    #[cfg(target_os = "linux")]
    assert_eq!(here, Os::Linux);
    #[cfg(not(any(windows, target_os = "linux")))]
    assert_eq!(here, Os::Other);
}

/// A background thread is lowered, a detection thread and the spawning thread are not.
#[test]
fn only_the_calling_background_thread_is_lowered() {
    let level = thread_level;
    let before = level();
    let (detection, background) = std::thread::spawn(move || {
        let d = std::thread::spawn(move || {
            let changed = lower_this_thread(ThreadRole::Detection);
            (changed, level())
        })
        .join()
        .unwrap();
        let b = std::thread::spawn(move || {
            let changed = lower_this_thread(ThreadRole::Background);
            (changed, level())
        })
        .join()
        .unwrap();
        (d, b)
    })
    .join()
    .unwrap();
    assert_eq!(
        detection,
        (false, before),
        "detection threads keep their priority"
    );
    assert_eq!(level(), before, "the spawning thread is untouched");
    #[cfg(windows)]
    assert_eq!(
        background,
        (
            true,
            windows::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL.0
        )
    );
    #[cfg(target_os = "linux")]
    assert!(background.1 >= BACKGROUND_NICE, "{background:?}");
    #[cfg(not(any(windows, target_os = "linux")))]
    assert_eq!(background, (false, before));
}

#[cfg(unix)]
#[test]
fn unix_never_switches_per_device() {
    let p = DevicePriority::new(true);
    assert_eq!(p.enter("openvino:cpu"), Applied::Unchanged);
    assert_eq!(p.enter("openvino:gpu"), Applied::Normal);
    #[cfg(target_os = "linux")]
    std::thread::spawn(|| {
        let before = own_nice();
        assert_eq!(
            DevicePriority::new(true).enter("ort:cpu"),
            Applied::Unchanged
        );
        assert_eq!(own_nice(), before, "a running process keeps its priority");
        // The CLI's up-front path for a CPU-only run in the same fresh thread does lower
        // it: the check above can fail.
        drop(lower_up_front(true, true));
        assert!(own_nice() >= 10, "nice {}", own_nice());
    })
    .join()
    .unwrap();
}
