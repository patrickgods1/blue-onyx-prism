//! Tests of the ONNX Runtime backend ([`super`]): versions and options, pooled tensors, hung and
//! panicking sessions, warm-up limits and the loaded library.

use super::super::ort_plan::{ENV_CUDNN_CONV_ALGO_SEARCH, parse_conv_search};
use super::*;
use crate::model::ExtraData;

fn port(name: &str, shape: &[i64], elem: PortElem) -> PortSpec {
    PortSpec {
        name: name.into(),
        shape: shape.to_vec(),
        elem,
    }
}

#[test]
fn versions() {
    assert_eq!(parse_version("1.24.4"), Some((1, 24)));
    assert_eq!(parse_version(" 1.17.0\n"), Some((1, 17)));
    assert_eq!(parse_version("garbage"), None);
    assert!(version_supported("1.24.4", 17));
    assert!(version_supported("1.17.0", 17));
    assert!(!version_supported("1.16.3", 17));
    assert!(!version_supported("2.0.0", 17));
    assert!(!version_supported("", 17));
}

#[test]
fn cudnn_search_override_parses() {
    for unset in [None, Some(""), Some("  ")] {
        assert_eq!(parse_conv_search(unset), Ok(None), "{unset:?}");
    }
    for (v, want) in [
        ("exhaustive", ConvSearch::Exhaustive),
        (" HEURISTIC ", ConvSearch::Heuristic),
        ("Default", ConvSearch::Default),
    ] {
        assert_eq!(parse_conv_search(Some(v)), Ok(Some(want)), "{v}");
    }
    assert_eq!(parse_conv_search(Some(" fast ")), Err("fast".to_string()));
    // Each search reaches the provider options under ONNX Runtime's own name.
    for s in [
        ConvSearch::Exhaustive,
        ConvSearch::Heuristic,
        ConvSearch::Default,
    ] {
        let opts = format!("{:?}", cuda_provider_with(0, None, s));
        let want = format!("\"cudnn_conv_algo_search\": \"{}\"", s.as_str());
        assert!(opts.contains(&want), "{want} in {opts}");
    }
    assert_eq!(ENV_CUDNN_CONV_ALGO_SEARCH, "BOP_CUDNN_CONV_ALGO_SEARCH");
}

#[test]
fn cuda_sessions_grow_their_arena_by_the_request_and_search_heuristically() {
    let plain = format!("{:?}", cuda_provider_with(1, None, ConvSearch::Heuristic));
    for want in [
        "\"device_id\": \"1\"",
        "\"arena_extend_strategy\": \"kSameAsRequested\"",
        "\"cudnn_conv_algo_search\": \"HEURISTIC\"",
    ] {
        assert!(plain.contains(want), "{want} in {plain}");
    }
    assert!(!plain.contains("gpu_mem_limit"), "{plain}");
    let capped = format!("{:?}", cuda_provider(0, Some(1536)));
    // Without the measurement override every session searches heuristically.
    if std::env::var_os(ENV_CUDNN_CONV_ALGO_SEARCH).is_none() {
        assert!(capped.contains("\"cudnn_conv_algo_search\": \"HEURISTIC\""));
    }
    assert!(
        capped.contains("\"gpu_mem_limit\": \"1610612736\""),
        "{capped}"
    );
}

#[test]
fn extra_values_are_validated() {
    let e = ExtraInput {
        name: "orig_target_sizes".into(),
        shape: vec![1, 2],
        data: ExtraData::I64(vec![640]),
    };
    let p = port("orig_target_sizes", &[1, 2], PortElem::I64);
    let err = extra_value(&p, &e).unwrap_err();
    assert!(format!("{err:#}").contains("1 values for shape [1, 2]"));
    let e = ExtraInput {
        data: ExtraData::I64(vec![640, 640]),
        ..e
    };
    let p = port("orig_target_sizes", &[1, 2], PortElem::U8);
    assert!(extra_value(&p, &e).is_err());
}

fn nvidia(name: &str, index: u32, ordinal: Option<u32>) -> super::super::detect::GpuAdapter {
    use super::super::detect::{ComputeCapability, CudaInfo, GpuAdapter};
    GpuAdapter {
        vendor: GpuVendor::Nvidia,
        name: name.into(),
        vram_mb: 8060,
        index,
        discrete: true,
        cuda: ordinal.map(|ordinal| CudaInfo {
            ordinal,
            compute_capability: ComputeCapability::new(8, 6),
        }),
    }
}

#[test]
fn full_name_follows_cuda_ordinals() {
    use super::super::detect::GpuAdapter;
    // DXGI lists the 3060 first (index 0), the driver the 4090 (ordinal 0, index 2).
    let igpu = GpuAdapter {
        vendor: GpuVendor::Intel,
        name: "Intel(R) UHD Graphics 630".into(),
        vram_mb: 128,
        index: 1,
        discrete: false,
        cuda: None,
    };
    let hw = HardwareInfo::new(
        "windows",
        "x86_64",
        vec![
            nvidia("NVIDIA GeForce RTX 3060", 0, Some(1)),
            igpu,
            nvidia("NVIDIA GeForce RTX 4090", 2, Some(0)),
        ],
    );
    assert_eq!(
        gpu_full_name(&hw, Target::Cuda, 0),
        "NVIDIA GeForce RTX 4090"
    );
    assert_eq!(
        gpu_full_name(&hw, Target::TensorRt, 1),
        "NVIDIA GeForce RTX 3060"
    );
    assert_eq!(gpu_full_name(&hw, Target::Cuda, 2), "");
    // DirectML: the DXGI index.
    assert_eq!(
        gpu_full_name(&hw, Target::DirectMl, 0),
        "NVIDIA GeForce RTX 3060"
    );
    assert_eq!(
        gpu_full_name(&hw, Target::DirectMl, 1),
        "Intel(R) UHD Graphics 630"
    );
    assert_eq!(gpu_full_name(&hw, Target::Cpu, 0), "");
    // Two cards the driver says nothing of: which one is device 0 is not known.
    let cards = vec![nvidia("A", 0, None), nvidia("B", 1, None)];
    let hw = HardwareInfo::new("linux", "x86_64", cards);
    assert_eq!(gpu_full_name(&hw, Target::Cuda, 0), "");
}

/// An `OrtBackend` whose slots run `run` instead of a session.
fn fake_backend(
    slots: usize,
    run: impl Fn(&mut OrtJob) -> Result<()> + Send + Sync + Clone + 'static,
) -> OrtBackend {
    fake_backend_holding(slots, None, run)
}

/// [`fake_backend`] whose threads share `hold` as [`OrtCompiled::into_backend`]'s do.
fn fake_backend_holding(
    slots: usize,
    hold: Option<vram::Hold>,
    run: impl Fn(&mut OrtJob) -> Result<()> + Send + Sync + Clone + 'static,
) -> OrtBackend {
    let (done_tx, done_rx) = crossbeam_channel::unbounded();
    let life = Arc::new(SessionLife { _vram: hold });
    let slots = (0..slots)
        .map(|slot| {
            let (job_tx, job_rx) = crossbeam_channel::bounded::<OrtJob>(1);
            let (res_tx, res_rx) = crossbeam_channel::bounded::<OrtResult>(1);
            let (done, run) = (done_tx.clone(), run.clone());
            let thread = spawn_session(slot, life.clone(), move || {
                serve_jobs(slot, &job_rx, &res_tx, &done, run);
            })
            .unwrap();
            OrtSlot {
                jobs: Some(job_tx),
                results: res_rx,
                thread: Some(thread),
                chw: Vec::new(),
                outs: Vec::new(),
                busy: false,
                submitted: None,
                answered: false,
                seq: 0,
                dead: None,
            }
        })
        .collect();
    OrtBackend {
        info: ModelInfo {
            path: PathBuf::from("fake.onnx"),
            inputs: Vec::new(),
            outputs: Vec::new(),
            device: DeviceInfo {
                requested: "ort:cpu".into(),
                actual: "CPU".into(),
                full_name: String::new(),
                fell_back: false,
                runtime: Runtime::Ort,
                spec: "ort:cuda:0".into(),
            },
            image_input: "images".into(),
            input_size: (1, 1),
            compile_ms: 0,
        },
        slots,
        first_submit: None,
        life,
        hangs: Box::leak(Box::new(Hangs::new())),
        done_rx,
        abort_timeout: std::time::Duration::from_millis(100),
    }
}

/// A pooled tensor reaches the session thread as it is (the same allocation, no copy into
/// the slot) and goes back to its pool once the slot is collected; a slice is still copied.
#[test]
fn pooled_tensors_are_handed_over_without_a_copy() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let log = seen.clone();
    let mut b = fake_backend(1, move |job: &mut OrtJob| {
        let pooled = matches!(job.chw, OrtChw::Pooled(_));
        log.lock()
            .unwrap()
            .push((job.chw.as_ptr() as usize, job.chw.to_vec(), pooled));
        Ok(())
    });
    let pool = crate::prep::TensorPool::new();
    let mut chw = pool.take(3);
    chw.vec_mut().extend_from_slice(&[1.0, 2.0, 3.0]);
    let ptr = chw.as_ptr() as usize;
    b.submit_pooled(0, chw, &[]).unwrap();
    assert_eq!(pool.free_count(3), 0, "held while the inference runs");
    b.collect(0).unwrap();
    assert_eq!(pool.free_count(3), 1, "back in its pool once collected");
    b.submit(0, &[4.0, 5.0, 6.0], &[]).unwrap();
    b.collect(0).unwrap();
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0], (ptr, vec![1.0, 2.0, 3.0], true));
    assert_eq!((seen[1].1.clone(), seen[1].2), (vec![4.0, 5.0, 6.0], false));
    assert_ne!(seen[1].0, ptr, "a slice goes into the slot's own buffer");
}

#[test]
fn panicking_session_is_reported_dead() {
    let mut b = fake_backend(2, |job: &mut OrtJob| {
        assert!(job.chw.first() != Some(&13.0), "ort assertion");
        Ok(())
    });
    assert!(b.is_healthy());
    let seq = b.submit(0, &[1.0], &[]).unwrap();
    assert!(b.collect(0).is_ok());
    assert_eq!(b.completions().recv().unwrap().seq, seq);
    // The panic answers the job (and its completion) with SessionDead.
    let seq = b.submit(0, &[13.0], &[]).unwrap();
    let err = b.collect(0).unwrap_err();
    assert!(super::super::is_session_dead(&err), "{err:#}");
    assert!(format!("{err:#}").contains("panicked"), "{err:#}");
    assert_eq!(b.completions().recv().unwrap().seq, seq);
    assert!(!b.is_healthy());
    // The slot stays dead; the other one still works.
    let err = b.submit(0, &[1.0], &[]).unwrap_err();
    assert!(super::super::is_session_dead(&err), "{err:#}");
    assert!(!b.is_busy(0));
    b.submit(1, &[1.0], &[]).unwrap();
    assert!(b.collect(1).is_ok());
}

#[test]
fn hung_session_does_not_block_abort_or_drop() {
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
    let mut b = fake_backend(1, move |_job: &mut OrtJob| {
        let _ = release_rx.recv_timeout(std::time::Duration::from_secs(30));
        Ok(())
    });
    b.submit(0, &[1.0], &[]).unwrap();
    let t0 = Instant::now();
    b.abort();
    assert!(t0.elapsed() < std::time::Duration::from_secs(5));
    assert!(!b.is_busy(0));
    assert!(!b.is_healthy());
    let err = b.submit(0, &[1.0], &[]).unwrap_err();
    assert!(format!("{err:#}").contains("still running"), "{err:#}");
    let t0 = Instant::now();
    drop(b);
    // Bounded: abort (nothing busy any more) + JOIN_GRACE, then detached.
    assert!(t0.elapsed() < JOIN_GRACE + std::time::Duration::from_secs(2));
    drop(release_tx);
}

/// QA-161: `abort` shares one `abort_timeout` across every busy slot, so a hung model with
/// several sessions costs one timeout, never one per slot (shutdown and reloads would block
/// N x 10 s on a hung multi-session CUDA model).
#[test]
fn abort_shares_one_deadline_across_hung_slots() {
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
    let mut b = fake_backend(3, move |_job: &mut OrtJob| {
        let _ = release_rx.recv_timeout(std::time::Duration::from_secs(30));
        Ok(())
    });
    b.abort_timeout = std::time::Duration::from_millis(600);
    for slot in 0..3 {
        b.submit(slot, &[1.0], &[]).unwrap();
    }
    let t0 = Instant::now();
    b.abort();
    let took = t0.elapsed();
    // One shared deadline: ~0.6 s. A timeout per slot would take ~1.8 s.
    assert!(took < std::time::Duration::from_millis(1200), "{took:?}");
    assert!(!b.is_healthy());
    for slot in 0..3 {
        assert!(!b.is_busy(slot), "slot {slot}");
        let err = b.submit(slot, &[1.0], &[]).unwrap_err();
        assert!(super::super::is_session_dead(&err), "{err:#}");
        assert!(format!("{err:#}").contains("still running"), "{err:#}");
    }
    // The hung calls return, so the threads exit before the backend is dropped.
    drop(release_tx);
    drop(b);
}

/// RA-084: a session thread detached while hung keeps the model registered as a holder of
/// its GPU memory until the call returns; a backend whose threads stopped drops it at once.
#[test]
fn detached_session_keeps_its_vram_hold() {
    let held = |model: &str| vram::holders().iter().any(|h| h.model == model);
    let holder = |model: &str| vram::Holder {
        model: model.to_string(),
        device: "ort:cuda:0".into(),
        adapter: 0,
        held_mb: Some(1),
    };
    // A healthy backend: the registration ends with it.
    let quiet = format!("bop-quiet-{}", uuid::Uuid::new_v4());
    let mut b = fake_backend_holding(2, Some(vram::hold(holder(&quiet))), |_| Ok(()));
    b.submit(0, &[1.0], &[]).unwrap();
    b.collect(0).unwrap();
    assert!(held(&quiet));
    drop(b);
    assert!(
        !held(&quiet),
        "every thread joined: nothing holds the memory any more"
    );

    // A hung one: still listed after the drop, gone once the call returns.
    let hung = format!("bop-hung-{}", uuid::Uuid::new_v4());
    let (release_tx, release_rx) = crossbeam_channel::bounded::<()>(0);
    let mut b = fake_backend_holding(2, Some(vram::hold(holder(&hung))), move |_job| {
        let _ = release_rx.recv_timeout(std::time::Duration::from_secs(30));
        Ok(())
    });
    b.submit(1, &[1.0], &[]).unwrap();
    drop(b);
    assert!(
        held(&hung),
        "the detached thread's session still holds its memory"
    );
    drop(release_tx);
    let deadline = Instant::now() + std::time::Duration::from_secs(10);
    while held(&hung) && Instant::now() < deadline {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert!(!held(&hung), "released with the thread");
}

const CUDA0: super::super::spec::Device = super::super::spec::Device {
    runtime: Runtime::Ort,
    target: Target::Cuda,
    index: Some(0),
};

/// The calls that hang on the fake's device at `now`.
fn hanging(h: &Hangs, now: Instant) -> usize {
    h.hung(&CUDA0, now).map_or(0, |c| c.blocked)
}

fn wait_until(what: &str, cond: impl Fn() -> bool) {
    let t = Instant::now();
    while !cond() {
        assert!(t.elapsed() < std::time::Duration::from_secs(10), "{what}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A backend of `slots` sessions whose inferences hang from each session's `nth` (1-based) on,
/// until the sender is dropped.
fn hangs_from(nth: u64, slots: usize) -> (OrtBackend, crossbeam_channel::Sender<()>) {
    let (release, wait) = crossbeam_channel::bounded::<()>(0);
    let b = fake_backend(slots, move |job: &mut OrtJob| {
        if job.seq >= nth {
            let _ = wait.recv_timeout(std::time::Duration::from_secs(60));
        }
        Ok(())
    });
    (b, release)
}

/// `Drop` gives a hung call up and returns; the device stays marked, as hanging since the
/// inference started, until the call returns. One mark for the backend, however many of its
/// sessions hang.
#[test]
fn a_session_left_behind_marks_its_device_until_the_call_returns() {
    let (mut b, release_tx) = hangs_from(2, 2);
    let hangs = b.hangs;
    for slot in 0..2 {
        b.submit(slot, &[1.0], &[]).unwrap();
        b.collect(slot).unwrap();
    }
    b.submit(0, &[1.0], &[]).unwrap();
    let started = Instant::now();
    b.submit(1, &[1.0], &[]).unwrap();
    // As a reaper drops it: abort, then the drop (which has nothing left to abort).
    b.abort();
    assert_eq!(hanging(hangs, started + BLOCKED_AFTER), 0, "not dropped");
    drop(b);
    assert_eq!(hanging(hangs, started), 0, "it may still answer");
    // Not from the drop, which came later: from the oldest submit.
    assert_eq!(hanging(hangs, started + BLOCKED_AFTER), 1);
    drop(release_tx);
    let later = started + BLOCKED_AFTER * 2;
    wait_until("the mark ends", || hanging(hangs, later) == 0);
}

/// A model stopped or dropped during its first inference may only be slow to warm up: the
/// device counts as hung only once a warm-up would have given up.
#[test]
fn a_first_inference_may_take_as_long_as_a_warm_up() {
    let (mut b, release_tx) = hangs_from(1, 1);
    let hangs = b.hangs;
    let before = Instant::now();
    b.submit(0, &[1.0], &[]).unwrap();
    let started = Instant::now();
    drop(b);
    for secs in [40, 179] {
        let then = before + std::time::Duration::from_secs(secs);
        assert_eq!(hanging(hangs, then), 0, "after {secs} s");
    }
    assert_eq!(hanging(hangs, started + WARM_UP_LIMIT), 1);
    drop(release_tx);
    let later = started + WARM_UP_LIMIT;
    wait_until("the mark ends", || hanging(hangs, later) == 0);
}

/// The sessions of one warm-up share its limit, so a warm-up that gave up counts at once,
/// also when its last session started late. And the earliest of the sessions left behind
/// decides.
#[test]
fn the_sessions_of_a_warm_up_share_its_limit() {
    let (mut b, _release) = hangs_from(1, 1);
    let hangs = b.hangs;
    b.submit(0, &[1.0], &[]).unwrap();
    let first = Instant::now();
    // As if another session had gone first and answered after 100 s.
    b.slots[0].submitted = Some(first + std::time::Duration::from_secs(100));
    drop(b);
    assert_eq!(hanging(hangs, first + WARM_UP_LIMIT), 1);

    // One session answered before and hangs now, the other never answered.
    let (mut b, _release) = hangs_from(1, 2);
    let hangs = b.hangs;
    for slot in 0..2 {
        b.submit(slot, &[1.0], &[]).unwrap();
    }
    b.slots[0].answered = true;
    let started = Instant::now();
    drop(b);
    assert_eq!(hanging(hangs, started + BLOCKED_AFTER), 1);
}

#[test]
fn a_healthy_backend_leaves_no_mark() {
    let mut b = fake_backend(2, |_job: &mut OrtJob| Ok(()));
    let hangs = b.hangs;
    for slot in 0..2 {
        b.submit(slot, &[1.0], &[]).unwrap();
    }
    // One answer collected, one left to the drop.
    b.collect(0).unwrap();
    assert!(b.slots[0].submitted.is_none());
    assert!(b.slots[1].submitted.is_some());
    drop(b);
    assert_eq!(hanging(hangs, Instant::now() + BLOCKED_AFTER * 100), 0);
}

/// Blocks when a session thread named `on..` drops it, as a session whose memory frees slowly.
#[derive(Clone)]
struct SlowFree {
    on: String,
    freed: crossbeam_channel::Receiver<()>,
}

impl Drop for SlowFree {
    fn drop(&mut self) {
        // Not the copy `fake_backend` makes its threads' from.
        let thread = std::thread::current();
        if thread.name().is_some_and(|n| n.starts_with(&self.on)) {
            let _ = self.freed.recv_timeout(std::time::Duration::from_secs(60));
        }
    }
}

/// A session that only frees slowly must not send models to the CPU: with no call running
/// (none was submitted, or its answer came after the abort gave it up) it counts from the drop.
#[test]
fn a_slow_free_counts_only_after_the_grace() {
    for late_answer in [false, true] {
        let (free_tx, free_rx) = crossbeam_channel::bounded::<()>(0);
        let (answer_tx, answer_rx) = crossbeam_channel::bounded::<()>(0);
        let slow = SlowFree {
            on: "ort-session".into(),
            freed: free_rx,
        };
        let mut b = fake_backend(1, move |_job: &mut OrtJob| {
            let _slow = &slow;
            let _ = answer_rx.recv_timeout(std::time::Duration::from_secs(60));
            Ok(())
        });
        let hangs = b.hangs;
        if late_answer {
            b.submit(0, &[1.0], &[]).unwrap();
            b.abort();
            assert!(b.slots[0].submitted.is_some(), "it still runs");
            drop(answer_tx);
            wait_until("the late answer", || !b.slots[0].results.is_empty());
        }
        let dropping = Instant::now();
        drop(b);
        assert_eq!(hanging(hangs, dropping + BLOCKED_AFTER), 0, "{late_answer}");
        let later = Instant::now() + BLOCKED_AFTER;
        assert_eq!(
            hanging(hangs, later),
            1,
            "{late_answer}: it hangs after all"
        );
        drop(free_tx);
        wait_until("the mark ends", || hanging(hangs, later) == 0);
    }
}

/// A session with nothing in flight that frees slowly beside one still in its first inference
/// does not cut that one's time short: only a call that runs says since when the device hangs.
#[test]
fn a_slow_free_beside_a_first_inference_does_not_count_sooner() {
    // Per case: the hangs counted before and at the end of the warm-up's limit.
    let mut counted = Vec::new();
    for (running, idle, idle_answered) in [(0, 1, false), (1, 0, true)] {
        let (free_tx, freed) = crossbeam_channel::bounded::<()>(0);
        let (answer_tx, answer_rx) = crossbeam_channel::bounded::<()>(0);
        let slow = SlowFree {
            on: format!("ort-session-{idle}"),
            freed,
        };
        let hangs_on = format!("ort-session-{running}");
        let mut b = fake_backend(2, move |_job: &mut OrtJob| {
            let _slow = &slow;
            if std::thread::current().name() == Some(&hangs_on) {
                let _ = answer_rx.recv_timeout(std::time::Duration::from_secs(60));
            }
            Ok(())
        });
        let hangs = b.hangs;
        let before = Instant::now();
        if idle_answered {
            b.submit(idle, &[1.0], &[]).unwrap();
            b.collect(idle).unwrap();
        }
        b.submit(running, &[1.0], &[]).unwrap();
        let started = Instant::now();
        drop(b);
        let sooner = before + WARM_UP_LIMIT - std::time::Duration::from_secs(1);
        let later = started + WARM_UP_LIMIT;
        counted.push((hanging(hangs, sooner), hanging(hangs, later)));
        drop((free_tx, answer_tx));
        wait_until("the mark ends", || hanging(hangs, later) == 0);
    }
    assert_eq!(counted, [(0, 1), (0, 1)]);
}

// QA-046 / extra [2]: an output type `read_output_into` cannot read fails the load, naming
// the output, instead of every warm-up inference.
#[test]
fn unsupported_output_types_are_refused_at_compile() {
    let ok = [
        port("boxes", &[1, 300, 4], PortElem::F32),
        port("half_head", &[1, 84, 8400], PortElem::F16),
        port("labels", &[1, 300], PortElem::I64),
        port("count", &[1], PortElem::I32),
    ];
    assert_eq!(unsupported_output(&ok), None);
    assert_eq!(unsupported_output(&[]), None);
    for elem in [PortElem::U8, PortElem::Other] {
        let mut outs = ok.to_vec();
        outs.push(port("keep_mask", &[1, 300], elem));
        let why = unsupported_output(&outs).expect("refused");
        assert!(why.contains("output 'keep_mask'"), "{why}");
        assert!(why.contains(&format!("{elem:?}")), "{why}");
    }
}

/// The process keeps its library when `onnxruntime_dir` names a folder without one, or none.
#[test]
fn a_held_library_is_found_whatever_the_config_says() {
    use super::super::OrtOptions;
    if !crate::test_dirs::in_own_process(
        "backend::ort::tests::a_held_library_is_found_whatever_the_config_says",
    ) {
        return;
    }
    let dir = crate::test_dirs::TempDir::new("ort-held");
    let held = dir.join("first").join("libonnxruntime.so");
    let look = |named: Option<&str>| {
        let o = OrtOptions {
            onnxruntime_dir: named.map(|n| dir.join(n)),
            default_dir: Some(dir.join("none")),
            cuda_libs_dir: None,
        };
        o.lookup().library
    };
    let other = dir.join("other").join(libs::ort_library_file_name());
    std::fs::create_dir_all(other.parent().unwrap()).unwrap();
    std::fs::write(&other, b"").unwrap();
    assert_eq!(look(Some("other")), Some(other));
    super::hold_for_test(&held);
    for named in [Some("other"), Some("mistyped"), None] {
        assert_eq!(look(named), Some(held.clone()), "{named:?}");
    }
}

/// The same with a real library, through the runtimes a *Restart server* builds:
/// `cargo test --lib -- --ignored backend::ort::tests::a_loaded_library_stays_in_use`.
#[test]
#[ignore = "needs an ONNX Runtime library"]
fn a_loaded_library_stays_in_use() {
    use super::super::{CoreOptions, OrtOptions, Runtimes};
    let lib_dir = crate::test_dirs::ort_lib_dir().expect("an ONNX Runtime library");
    let none = crate::test_dirs::TempDir::new("ort-stays");
    let runtimes = |dir: Option<PathBuf>| {
        Runtimes::new_with(
            &CoreOptions {
                cache_dir: None,
                intra_threads: 0,
                openvino_dir: None,
            },
            &OrtOptions {
                onnxruntime_dir: dir,
                default_dir: Some(none.to_path_buf()),
                cuda_libs_dir: None,
            },
        )
    };
    let first = runtimes(Some(lib_dir));
    let used = |rt: &Runtimes| rt.ort.as_ref().map(|o| o.library_path().to_path_buf());
    assert!(used(&first).is_some(), "{:?}", first.onnxruntime_error());
    for dir in [Some(none.join("mistyped")), None] {
        let next = runtimes(dir.clone());
        assert_eq!(used(&next), used(&first), "{dir:?}");
    }
}

// QA-046: an f16 output is widened to f32 (it failed with "unsupported element type").
// Needs an ONNX Runtime library (tensors are created through its API), found by
// `test_dirs::ort_lib_dir` (`ORT_DYLIB_PATH`, `BLUE_ONYX_TEST_ROOT`, target/release):
// `cargo test --lib -- --ignored backend::ort::tests::f16_output_is_widened`.
#[test]
#[ignore = "needs an ONNX Runtime library"]
fn f16_output_is_widened_to_f32() {
    use super::super::{CoreOptions, OrtOptions, Runtimes};
    let lib_dir = crate::test_dirs::ort_lib_dir()
        .expect("set ORT_DYLIB_PATH / BLUE_ONYX_TEST_ROOT or install a flavor under target/release/onnxruntime");
    let rt = Runtimes::new_with(
        &CoreOptions {
            cache_dir: None,
            intra_threads: 0,
            openvino_dir: None,
        },
        &OrtOptions {
            onnxruntime_dir: Some(lib_dir),
            ..OrtOptions::default()
        },
    );
    assert!(rt.has_ort(), "{:?}", rt.onnxruntime_error());
    let want = [
        0.0f32,
        -1.5,
        65504.0,
        6.1035156e-5,
        5.9604645e-8,
        f32::INFINITY,
    ];
    let data: Vec<half::f16> = want.iter().map(|&v| half::f16::from_f32(v)).collect();
    let v = Tensor::from_array((vec![2usize, 3], data))
        .unwrap()
        .into_dyn();
    let mut out = NamedOutput::default();
    read_output_into("half_head", &v, &mut out).unwrap();
    assert_eq!(out.shape, [2, 3]);
    assert_eq!(out.as_f32().unwrap(), want);
    assert_eq!(out.name, "half_head");
}

/// A `no_cache` CoreML load (a fold model) leaves nothing in `cache/` and nothing beside the
/// model (the rewrite loads from memory) and computes what the cached load computes. Needs
/// `models/IPcam-general.onnx` under [`crate::test_dirs::fixture_root`] and an ONNX Runtime with
/// CoreML ([`crate::test_dirs::ort_lib_dir`]; every macOS flavor has it):
/// `cargo test --lib -- --ignored backend::ort::tests::no_cache_coreml`.
#[cfg(target_os = "macos")]
#[test]
#[ignore = "needs models/IPcam-general.onnx and an ONNX Runtime CoreML library"]
fn no_cache_coreml_leaves_nothing_behind() {
    use super::super::{CoreOptions, OrtOptions, Runtimes, spec};
    let src = crate::test_dirs::fixture_root()
        .join("models")
        .join("IPcam-general.onnx");
    let lib_dir = crate::test_dirs::ort_lib_dir();
    assert!(src.is_file() && lib_dir.is_some(), "fixtures missing");
    let lib_dir = lib_dir.unwrap();
    let dir = crate::test_dirs::TempDir::unmade("ort-nocache");
    let fold = dir.join("fold-0").join("model");
    std::fs::create_dir_all(&fold).unwrap();
    let model = fold.join("refine-fold-0.onnx");
    std::fs::copy(&src, &model).unwrap();
    let cache = dir.join("cache");
    let mut rt = Runtimes::new_with(
        &CoreOptions {
            cache_dir: Some(cache.clone()),
            intra_threads: 0,
            openvino_dir: None,
        },
        &OrtOptions {
            onnxruntime_dir: Some(lib_dir),
            ..OrtOptions::default()
        },
    );
    assert!(rt.has_ort(), "{:?}", rt.onnxruntime_error());
    let coreml = spec::parse("ort:coreml").unwrap();
    let req = |no_cache| LoadRequest {
        path: model.clone(),
        requested: "ort:coreml".into(),
        gpu_precision: None,
        no_cache,
    };
    let chw: Vec<f32> = (0..3 * 640 * 640u64)
        .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
        .collect();
    let mut run = |no_cache| {
        let mut b = rt
            .load(&coreml, &req(no_cache))
            .expect("load on ort:coreml");
        let ms = b.info().compile_ms;
        let out = b.infer(&chw, &[]).expect("infer")[0]
            .as_f32()
            .expect("f32 output")
            .to_vec();
        (out, ms)
    };
    let files = |d: &Path| -> Vec<PathBuf> {
        let mut v: Vec<PathBuf> = walk(d);
        v.sort();
        v
    };
    fn walk(d: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for e in std::fs::read_dir(d).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                out.extend(walk(&p));
            } else {
                out.push(p);
            }
        }
        out
    }
    let (thrown, ms) = run(true);
    println!("no_cache CoreML load {ms} ms; cache {:?}", files(&cache));
    assert!(
        files(&cache.join("coreml")).is_empty(),
        "{:?}",
        files(&cache)
    );
    assert_eq!(
        files(&fold),
        std::slice::from_ref(&model),
        "nothing beside the model"
    );
    let (cached, ms) = run(false);
    println!("cached CoreML load {ms} ms; cache {:?}", files(&cache));
    assert!(
        !files(&cache.join("coreml")).is_empty(),
        "the ordinary load caches"
    );
    let diff = thrown
        .iter()
        .zip(&cached)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    println!(
        "max |no_cache - cached| over {} outputs: {diff}",
        cached.len()
    );
    assert_eq!(thrown.len(), cached.len());
    assert!(diff < 1e-2, "{diff}");
    drop(rt);
}
