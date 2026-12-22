//! Which devices hang now: a mark per call into a device that does not return ([`Hangs`]).
//!
//! A driver that hangs keeps the thread that called it, so nobody is left to say so: the worker
//! stays blocked in `collect` (its watchdog marks it, `worker::watch::collect_watched`), and a
//! session thread `OrtBackend`'s `Drop` gives up on runs on by itself; a worker that stops can
//! block the same way in cancelling an inference (`WorkerCtx::run` marks it). Without a mark such a
//! device looks healthy, the model is loaded on it again, and every try leaves another session's
//! memory behind. `worker::reap` answers for both: these marks and the backends its reapers still
//! wait for.
//!
//! A mark holds no thread and needs no cleaning up: it lives as long as a token the blocked call
//! owns, so it ends when the call returns, whether with a result, an error or a panic (that of a
//! stopping worker: once its engine is freed). It counts from an instant its maker chose: at once
//! for a call already known to hang, [`BLOCKED_AFTER`] after its start for one that may only be
//! slow, and [`WARM_UP_LIMIT`] after it for a first one.
//!
//! Pure but for [`Hangs::hung`], which reads the detected hardware to know which device specs
//! are one card ([`same_card`]). No runtime calls, in every build.

use super::detect::{self, HardwareInfo};
use super::spec::{self, Device, Target};
use super::vram;
use crate::sync::LockExt;
use std::any::Any;
use std::sync::{Mutex, Weak};
use std::time::{Duration, Instant};

/// How long a call or a free may take before its device counts as hung. Longer than a normal
/// free: ONNX Runtime's abort waits at most `ABORT_TIMEOUT` (10 s), and an OpenVINO cancel of a
/// device that answers returns within a second; so what still waits after this waits for a device
/// that does not answer. Short enough that an upgrade try (at least `UPGRADE_FIRST_DELAY`,
/// 5 min, after the failure) sees it. The reload of a stuck model comes sooner (10 s), so the
/// watchdog's mark does not wait for this: it counts at once.
pub(crate) const BLOCKED_AFTER: Duration = Duration::from_secs(30);

/// Longest the first inferences of a model on a device (its warm-up) may take together. A device
/// that does not answer by then (a hung driver, a GPU that is not up yet after boot) is abandoned
/// and the next candidate tried, instead of the worker thread waiting forever with the model
/// "initializing". Generous: the first inference on a cold GPU can take many seconds. So the
/// device of a model stopped or dropped before it ever answered does not count as hung sooner
/// either.
pub(crate) const WARM_UP_LIMIT: Duration = Duration::from_secs(180);

/// The hangs of the process (tests make their own, so theirs never reach each other).
pub(crate) static HANGS: Hangs = Hangs::new();

/// One call into a device that has not returned.
#[derive(Debug, Clone)]
struct Mark {
    device: Device,
    /// When the call started.
    since: Instant,
    /// From when on it counts as a hang.
    counts_from: Instant,
    /// The blocked call owns the token: the mark ends with it.
    alive: Weak<dyn Any + Send + Sync>,
}

/// The calls of [`Hangs`] into one device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Calls {
    /// Blocked calls; the sessions of one backend count once.
    pub(crate) blocked: usize,
    /// How long the oldest has run.
    pub(crate) longest: Duration,
}

/// The marks of calls that do not return (see the module docs).
#[derive(Debug)]
pub(crate) struct Hangs(Mutex<Vec<Mark>>);

impl Hangs {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// A call into `device` (canonical spec) that started at `since` has not returned; it counts
    /// as a hang from `counts_from` on, for as long as `alive`'s token lives.
    pub(crate) fn mark(
        &self,
        device: &str,
        since: Instant,
        counts_from: Instant,
        alive: Weak<dyn Any + Send + Sync>,
    ) {
        let Some(device) = device_of(device) else {
            return;
        };
        let mut marks = self.0.lock_recover();
        marks.retain(is_alive);
        marks.push(Mark {
            device,
            since,
            counts_from,
            alive,
        });
    }

    /// The calls that hang on `device`'s card at `now`; None when there are none, and always for a
    /// CPU ([`same_card`]).
    pub(crate) fn hung(&self, device: &Device, now: Instant) -> Option<Calls> {
        // Copied: the first look at the hardware may take a moment, not under the lock.
        let marks = {
            let mut marks = self.0.lock_recover();
            marks.retain(is_alive);
            marks.clone()
        };
        let waits: Vec<Duration> = marks
            .iter()
            .filter(|m| m.counts_from <= now && same_card(detect::hardware(), &m.device, device))
            .map(|m| now.saturating_duration_since(m.since))
            .collect();
        waits.iter().max().map(|longest| Calls {
            blocked: waits.len(),
            longest: *longest,
        })
    }
}

/// Never by `upgrade`: the last owner of the token must not be this thread.
fn is_alive(m: &Mark) -> bool {
    m.alive.strong_count() > 0
}

/// The device a canonical spec names (None for `auto` and anything that is no device).
pub(crate) fn device_of(spec: &str) -> Option<Device> {
    spec::parse(spec).ok()?.device().copied()
}

/// Whether `a` and `b` are one device: the same graphics card when both name one that was
/// detected (CUDA, TensorRT, DirectML and OpenVINO on it are one GPU, whatever their numbers),
/// else the same runtime, kind and number (no number is 0). A CPU never is, not even with itself:
/// it is the last fallback, and a hang there must not take a model down that can serve.
///
/// Limit: [`vram::adapter_for`] counts Intel GPUs only for `openvino:gpu.N`, so where OpenVINO
/// lists another vendor's card as `GPU.0`, a hang on bare `openvino:gpu` is not seen from the
/// `openvino:gpu.1` it runs on.
pub(crate) fn same_card(hw: &HardwareInfo, a: &Device, b: &Device) -> bool {
    if a.is_cpu() || b.is_cpu() {
        return false;
    }
    if let (Some(a), Some(b)) = (vram::adapter_for(hw, a), vram::adapter_for(hw, b)) {
        return a == b;
    }
    // TensorRT runs on CUDA devices, by the same numbers.
    let kind = |d: &Device| match d.target {
        Target::TensorRt => Target::Cuda,
        t => t,
    };
    a.runtime == b.runtime && kind(a) == kind(b) && a.index.unwrap_or(0) == b.index.unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::detect::{CudaInfo, GpuAdapter, adapter_from_ids};
    use std::sync::Arc;

    fn dev(spec: &str) -> Device {
        device_of(spec).unwrap()
    }

    fn token() -> (Arc<dyn Any + Send + Sync>, Weak<dyn Any + Send + Sync>) {
        let t: Arc<dyn Any + Send + Sync> = Arc::new(());
        let w = Arc::downgrade(&t);
        (t, w)
    }

    fn nvidia(index: u32, ordinal: u32) -> GpuAdapter {
        let mut g = adapter_from_ids(index, detect::VENDOR_NVIDIA, 0x2504, Some("RTX"), 12288);
        g.cuda = Some(CudaInfo {
            ordinal,
            compute_capability: detect::ComputeCapability::new(8, 6),
        });
        g
    }

    fn windows(gpus: Vec<GpuAdapter>) -> HardwareInfo {
        HardwareInfo::new("windows", "x86_64", gpus)
    }

    /// `pairs` of specs on `hw`, both ways round.
    fn check(hw: &HardwareInfo, pairs: &[(&str, &str, bool)]) {
        for (a, b, same) in pairs {
            assert_eq!(same_card(hw, &dev(a), &dev(b)), *same, "{a} and {b}");
            assert_eq!(same_card(hw, &dev(b), &dev(a)), *same, "{b} and {a}");
        }
    }

    /// Without detected adapters: runtime, kind and number.
    #[test]
    fn devices_are_compared_by_kind_and_number_when_no_adapter_is_known() {
        check(
            &HardwareInfo::default(),
            &[
                ("ort:cuda", "ort:cuda:0", true),
                ("ort:cuda:0", "ort:tensorrt", true),
                ("ort:cuda:1", "ort:tensorrt:1", true),
                ("ort:cuda:0", "ort:cuda:1", false),
                ("ort:cuda:0", "ort:directml:0", false),
                ("ort:directml", "ort:directml:0", true),
                ("ort:coreml", "ort:coreml", true),
                ("openvino:gpu", "openvino:gpu.0", true),
                ("openvino:gpu", "openvino:gpu.1", false),
                ("openvino:gpu", "openvino:npu", false),
                ("openvino:npu", "openvino:npu", true),
                ("openvino:gpu", "ort:directml", false),
                // A CPU is no GPU, whatever hangs.
                ("openvino:cpu", "openvino:cpu", false),
                ("ort:cpu", "openvino:cpu", false),
            ],
        );
    }

    /// With adapters: the card decides, never the raw numbers. The UHD is DXGI 0, the NVIDIA
    /// cards are DXGI 1 and 3 but CUDA 1 and 0, the Arc is DXGI 2 and OpenVINO's `GPU.1`.
    #[test]
    fn runtimes_on_one_card_are_one_gpu() {
        let hw = windows(vec![
            adapter_from_ids(0, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128),
            nvidia(1, 1),
            adapter_from_ids(2, detect::VENDOR_INTEL, 0x56A0, Some("Arc A770"), 16000),
            nvidia(3, 0),
        ]);
        check(
            &hw,
            &[
                ("ort:cuda", "ort:directml:3", true),
                ("ort:tensorrt:1", "ort:directml:1", true),
                ("ort:cuda:0", "ort:directml:0", false),
                ("ort:cuda:1", "ort:directml:3", false),
                ("openvino:gpu.1", "ort:directml:2", true),
                ("openvino:gpu", "ort:directml", true),
                ("openvino:gpu.1", "ort:directml:1", false),
                ("openvino:gpu", "openvino:gpu.0", true),
                ("openvino:gpu", "openvino:gpu.1", false),
                ("openvino:npu", "openvino:gpu", false),
            ],
        );
    }

    /// The documented limit: OpenVINO lists the NVIDIA card as `GPU.0`, so bare `openvino:gpu`
    /// runs on `GPU.1`, which the adapter list does not know by that number.
    #[test]
    fn a_non_intel_gpu_0_hides_the_bare_gpu_from_gpu_1() {
        let hw = windows(vec![
            nvidia(0, 0),
            adapter_from_ids(1, detect::VENDOR_INTEL, 0x3E92, Some("UHD 630"), 128),
        ]);
        check(
            &hw,
            &[
                ("openvino:gpu", "openvino:gpu.0", true),
                ("openvino:gpu", "openvino:gpu.1", false),
                ("openvino:gpu.1", "openvino:gpu.1", true),
            ],
        );
        // No Intel GPU at all: by number.
        check(
            &windows(vec![nvidia(0, 0)]),
            &[("openvino:gpu", "openvino:gpu.0", true)],
        );
    }

    #[test]
    fn a_mark_counts_from_its_instant_and_ends_with_its_token() {
        let h = Hangs::new();
        let t0 = Instant::now();
        let gpu = dev("ort:cuda:0");
        let (slow, weak) = token();
        h.mark("ort:cuda:0", t0, t0 + BLOCKED_AFTER, weak);
        assert_eq!(h.hung(&gpu, t0), None);
        assert_eq!(h.hung(&gpu, t0 + BLOCKED_AFTER / 2), None);
        let later = t0 + BLOCKED_AFTER;
        assert_eq!(
            h.hung(&gpu, later),
            Some(Calls {
                blocked: 1,
                longest: BLOCKED_AFTER
            })
        );
        // A second call, known to hang: counts at once, beside the first.
        let (known, weak) = token();
        h.mark("ort:cuda", t0 + BLOCKED_AFTER / 2, t0, weak);
        assert_eq!(h.hung(&gpu, t0).map(|c| c.blocked), Some(1));
        assert_eq!(
            h.hung(&gpu, later),
            Some(Calls {
                blocked: 2,
                longest: BLOCKED_AFTER
            })
        );
        assert_eq!(h.hung(&dev("ort:cuda:1"), later), None);
        drop(slow);
        assert_eq!(
            h.hung(&gpu, later),
            Some(Calls {
                blocked: 1,
                longest: BLOCKED_AFTER / 2
            })
        );
        drop(known);
        assert_eq!(h.hung(&gpu, later), None);
        assert!(h.0.lock().unwrap().is_empty(), "ended marks are not kept");
    }

    #[test]
    fn a_cpu_is_never_hung() {
        let h = Hangs::new();
        let t0 = Instant::now();
        let (_alive, weak) = token();
        h.mark("openvino:cpu", t0, t0, weak.clone());
        h.mark("ort:cuda:0", t0, t0, weak);
        assert_eq!(h.hung(&dev("openvino:cpu"), t0), None);
        assert_eq!(h.hung(&dev("ort:cpu"), t0), None);
        assert!(h.hung(&dev("ort:cuda:0"), t0).is_some());
    }

    #[test]
    fn a_text_without_a_device_marks_nothing() {
        let h = Hangs::new();
        let t0 = Instant::now();
        let (_alive, weak) = token();
        h.mark("auto", t0, t0, weak.clone());
        h.mark("", t0, t0, weak);
        assert!(h.0.lock().unwrap().is_empty());
    }
}
