//! Tests of loading ([`super`]): the warm-up on the scripted fake backend (every slot, a device
//! that never answers, a stop meanwhile) and which outputs count as degenerate.

use super::*;

fn fake_backend(slots: usize, warmup_hangs: bool) -> (Backend, crate::backend::fake::FakeScript) {
    use crate::backend::LoadRequest;
    let mut script = crate::backend::fake::FakeScript::new(slots, (64, 64));
    script.warmup_hangs = warmup_hangs;
    let req = LoadRequest {
        path: std::path::PathBuf::from("models/fake.onnx"),
        requested: "auto".into(),
        gpu_precision: None,
        no_cache: false,
    };
    let b = script
        .compile(
            &req,
            "openvino:cpu",
            false,
            &crate::profile::DeviceTuning::SERIAL,
        )
        .into_backend();
    (Backend::Fake(b), script)
}

#[test]
fn warm_up_covers_every_slot_and_leaves_no_completion_behind() {
    use crate::backend::fake::Call;
    let (mut backend, script) = fake_backend(3, false);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let (outs, ms) = warm_up(
        &mut backend,
        &chw,
        &[],
        Duration::from_secs(5),
        &CancellationToken::new(),
    )
    .unwrap();
    assert_eq!(outs.len(), 1);
    assert!(ms < 1000);
    let calls = script.calls();
    assert_eq!(calls[0], Call::WarmupSubmit { slot: 0 });
    assert_eq!(calls[1], Call::Collect { slot: 0 });
    assert!(calls.contains(&Call::WarmupSubmit { slot: 1 }));
    assert!(calls.contains(&Call::WarmupSubmit { slot: 2 }));
    assert!(calls.contains(&Call::Collect { slot: 2 }));
    assert!(backend.completions().try_recv().is_err());
    assert!(!backend.is_busy(0) && !backend.is_busy(1) && !backend.is_busy(2));
}

#[test]
fn warm_up_gives_up_on_a_device_that_never_answers() {
    let (mut backend, _script) = fake_backend(2, true);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let t = Instant::now();
    let err = warm_up(
        &mut backend,
        &chw,
        &[],
        Duration::from_millis(100),
        &CancellationToken::new(),
    )
    .unwrap_err();
    assert!(t.elapsed() < Duration::from_secs(5));
    assert!(err.is::<WarmupTimeout>(), "{err:#}");
    let text = format!("{err:#}");
    assert!(text.contains("did not finish"), "{text}");
    assert!(text.contains("openvino:cpu"), "{text}");
    // Still in flight: the caller leaks the backend instead of waiting for it.
    assert!(backend.is_busy(0));
    std::mem::forget(backend);
}

/// A stop during a warm-up that hangs ends it within one [`POLL`] slice, long before its
/// timeout, with [`LoadStopped`] (not [`WarmupTimeout`]).
#[test]
fn warm_up_ends_soon_after_a_stop() {
    let (mut backend, _script) = fake_backend(1, true);
    let chw = vec![0.0f32; 3 * 64 * 64];
    let stop = CancellationToken::new();
    let canceller = {
        let stop = stop.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(100));
            stop.cancel();
        })
    };
    let t = Instant::now();
    let err = warm_up(&mut backend, &chw, &[], Duration::from_secs(60), &stop).unwrap_err();
    let waited = t.elapsed();
    canceller.join().unwrap();
    assert!(err.is::<LoadStopped>(), "{err:#}");
    assert!(!err.is::<WarmupTimeout>(), "{err:#}");
    assert!(waited < Duration::from_secs(10), "{waited:?}");
    assert!(backend.is_busy(0));
    std::mem::forget(backend);
}

#[test]
fn degenerate_outputs() {
    use crate::model::{NamedOutput, OutputBuf};
    let out = |data: OutputBuf| NamedOutput {
        name: "o".into(),
        shape: vec![],
        data,
    };
    assert!(!outputs_degenerate(&[]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![0.0; 8]))]));
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0, 0.0, 0.5
    ]))]));
    // One overflowed logit among normal values is a working model; only zeros and
    // non-finite values everywhere are not.
    assert!(!outputs_degenerate(&[out(OutputBuf::F32(vec![
        1.0,
        f32::NAN
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        f32::INFINITY
    ]))]));
    assert!(outputs_degenerate(&[out(OutputBuf::F32(vec![
        0.0,
        f32::NAN,
        0.0
    ]))]));
    // Zero labels with non-zero scores are a legitimate RT-DETR result.
    assert!(!outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0, 0])),
        out(OutputBuf::F32(vec![0.9, 0.2, 0.1]))
    ]));
    assert!(outputs_degenerate(&[
        out(OutputBuf::I64(vec![0, 0])),
        out(OutputBuf::I32(vec![0])),
        out(OutputBuf::F32(vec![0.0]))
    ]));
}
