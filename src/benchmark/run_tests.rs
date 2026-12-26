//! Read ahead (`run/timed_loop.rs`): the pipelined timed loop gives bit-identical predictions, the same
//! per-image results in the same order, the same `on_image` order, the same errors and the same
//! cancel behaviour as the serial loop. Driven through the fake backend (`backend::fake`) whose
//! synchronous inference is a function of each frame's pixels, over real JPEG and PNG files.

use super::*;
use crate::backend::fake::{FakeScript, InferFn, yolo26_output};
use crate::benchmark::images::{ImageTransform, SetImage, SetKind};
use crate::config::Config;
use crate::model::ModelFamilyKind;
use std::path::PathBuf;
use std::sync::Arc;

/// A temp folder removed on drop.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        let d = std::env::temp_dir().join(format!("bop-read-ahead-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Model input of the fake.
const INPUT: (u32, u32) = (64, 48);

/// Detections that depend on every pixel of the input tensor: eight bands of the CHW tensor,
/// each band's mean placing a box and setting its score (some below the production threshold,
/// some below the evaluation one).
fn infer_fn() -> InferFn {
    InferFn(Arc::new(|chw: &[f32]| {
        let n = chw.len();
        let rows: Vec<[f32; 6]> = (0..8)
            .map(|k| {
                let band = chw.get(k * n / 8..(k + 1) * n / 8).unwrap_or(&[]);
                let mean = band.iter().sum::<f32>() / band.len().max(1) as f32;
                let kf = k as f32;
                let x1 = mean * 40.0 + kf;
                let y1 = (1.0 - mean) * 25.0 + kf * 0.5;
                let score = 0.02 + 0.96 * (mean * 7.3 + kf * 0.13).fract();
                [x1, y1, x1 + 8.0 + kf, y1 + 10.0, score, (k % 3) as f32]
            })
            .collect();
        vec![yolo26_output(&rows)]
    }))
}

/// A frame of `w` x `h` whose pixels depend on `seed`, saved as `name` (JPEG or PNG by its
/// extension).
fn write_image(dir: &Path, name: &str, w: u32, h: u32, seed: u32) -> SetImage {
    let img = image::RgbImage::from_fn(w, h, |x, y| {
        let v = x.wrapping_mul(31 + seed) ^ y.wrapping_mul(17 + 3 * seed);
        image::Rgb([
            (v % 251) as u8,
            ((x + seed * 13) % 256) as u8,
            ((y * 7 + seed) % 256) as u8,
        ])
    });
    let path = dir.join(name);
    img.save(&path).unwrap();
    SetImage {
        file: name.into(),
        path: Some(path),
        width: w,
        height: h,
        tags: Vec::new(),
        gt: None,
    }
}

fn set(id: &str, images: Vec<SetImage>, transform: Option<ImageTransform>) -> ImageSet {
    ImageSet {
        id: id.into(),
        title: id.into(),
        kind: SetKind::Dir,
        dir: None,
        license: String::new(),
        attribution: String::new(),
        source: String::new(),
        ground_truth: GroundTruth::None,
        scored_labels: None,
        transform,
        images,
    }
}

/// Two sets (the second grayscale, the benchmark's NIR proxy) of JPEGs and PNGs in several
/// sizes.
fn sets(dir: &Path) -> Vec<ImageSet> {
    let day = vec![
        write_image(dir, "a.jpg", 640, 480, 1),
        write_image(dir, "b.png", 320, 200, 2),
        write_image(dir, "c.jpg", 1344, 760, 3),
        write_image(dir, "d.jpg", 1280, 720, 4),
        write_image(dir, "e.png", 97, 61, 5),
    ];
    let night = vec![
        write_image(dir, "f.jpg", 800, 600, 6),
        write_image(dir, "g.jpg", 960, 540, 7),
    ];
    vec![
        set("day", day, None),
        set("night", night, Some(ImageTransform::Grayscale)),
    ]
}

fn job(dir: &Path) -> Job {
    Job {
        name: "fake".into(),
        path: dir.join("fake.onnx"),
        family: ModelFamilyKind::Yolo26,
        classes: vec!["person".into(), "car".into(), "dog".into()],
        device: "openvino:cpu".into(),
        gpu_precision: None,
        confidence_threshold: None,
        object_filter: None,
        variant: None,
        concurrency: None,
        device_thresholds: Default::default(),
    }
}

fn runtimes() -> Mutex<Runtimes> {
    let mut script = FakeScript::new(1, INPUT);
    script.infer_fn = Some(infer_fn());
    Mutex::new(Runtimes::fake(script))
}

const PARAMS: PostParams = PostParams {
    confidence_threshold: 0.4,
    nms_iou: 0.45,
};

/// A prediction as exact bits.
fn bits(label: &str, confidence: f32, bbox: [f32; 4]) -> (String, u32, [u32; 4]) {
    (
        label.to_string(),
        confidence.to_bits(),
        bbox.map(f32::to_bits),
    )
}

/// What must not change with read ahead: per image (set, file, stored predictions as bits)
/// and the evaluation predictions as bits, in order.
type Outcome = (
    Vec<(String, String, Vec<(String, u32, [u32; 4])>)>,
    Vec<Vec<(String, u32, [u32; 4])>>,
);

fn outcome(r: &RunResult) -> Outcome {
    let per_image = r
        .per_image
        .iter()
        .map(|i| {
            let preds = i
                .preds
                .iter()
                .map(|p| bits(&p.label, p.confidence, p.bbox))
                .collect();
            (i.set.clone(), i.file.clone(), preds)
        })
        .collect();
    let eval = r
        .eval_preds
        .iter()
        .map(|v| {
            v.iter()
                .map(|p| bits(&p.label, p.confidence, p.bbox))
                .collect()
        })
        .collect();
    (per_image, eval)
}

/// Run `sets` with `read_ahead`; the result and the files `on_image` saw, in call order.
fn run(
    sets: &[ImageSet],
    job: &Job,
    read_ahead: ReadAhead,
    repeat: usize,
    cancel_after: Option<usize>,
) -> (Result<RunResult>, Vec<String>) {
    let rt = runtimes();
    let seen: Mutex<Vec<String>> = Mutex::default();
    let cancel = AtomicBool::new(false);
    let sink = |r: &ImageRun| {
        let mut s = seen.lock_recover();
        s.push(r.file.clone());
        if cancel_after.is_some_and(|n| s.len() >= n) {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let mut bench = Bench::new(sets, 1, repeat, PARAMS);
    bench.warmup_rule = WarmupRule::COUNT_ONLY;
    bench.read_ahead = read_ahead;
    bench.on_image = Some(&sink);
    bench.cancel = Some(&cancel);
    bench.max_stored_preds = 300;
    let r = bench.run(&rt, job, &job.device);
    (r, seen.into_inner().unwrap())
}

#[test]
fn read_ahead_matches_the_serial_loop_bit_for_bit() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let files: Vec<String> = sets
        .iter()
        .flat_map(|s| s.images.iter().map(|i| i.file.clone()))
        .collect();
    for repeat in [1, 3] {
        let (serial, serial_seen) = run(&sets, &job, ReadAhead::Off, repeat, None);
        let (ahead, ahead_seen) = run(&sets, &job, ReadAhead::Always, repeat, None);
        let (serial, ahead) = (serial.unwrap(), ahead.unwrap());
        assert!(!serial.pipelined && ahead.pipelined);
        assert_eq!(outcome(&serial), outcome(&ahead), "repeat {repeat}");
        // The fake's boxes reach both thresholds: the comparison is not of empty lists.
        let (per_image, eval) = outcome(&ahead);
        let stored: usize = per_image.iter().map(|i| i.2.len()).sum();
        let evaluated: usize = eval.iter().map(Vec::len).sum();
        assert!(stored > 0 && evaluated > stored, "{stored} {evaluated}");
        assert_eq!(serial_seen, files);
        assert_eq!(ahead_seen, files, "on_image fires in image order");
        assert_eq!(
            per_image.iter().map(|i| i.1.clone()).collect::<Vec<_>>(),
            files
        );
        assert_eq!(serial.detections, ahead.detections);
        // Every run timed every stage, decode included (measured on the reader thread).
        for r in [&serial, &ahead] {
            assert_eq!(r.repeat, repeat);
            assert_eq!(r.per_image.len(), files.len());
            assert!(r.stages_ms.decode.min > 0.0, "{:?}", r.stages_ms.decode);
            assert!(r.stages_ms.total.min >= r.stages_ms.decode.min);
            assert!(r.throughput_fps > 0.0);
            assert_eq!(
                r.by_resolution.iter().map(|b| b.images).sum::<usize>(),
                files.len()
            );
        }
    }
}

/// A benchmark's default reads ahead except on a CPU device (the fake loads on `openvino:cpu`).
#[test]
fn benchmarks_do_not_read_ahead_on_cpu() {
    for (device, applies) in [
        ("openvino:cpu", false),
        ("ort:cpu", false),
        ("CPU", false),
        ("openvino:gpu.0", true),
        ("ort:cuda:0", true),
        ("ort:directml", true),
        ("ort:coreml", true),
        ("openvino:npu", true),
    ] {
        assert_eq!(ReadAhead::ExceptCpu.applies(device), applies, "{device}");
        assert!(ReadAhead::Always.applies(device) && !ReadAhead::Off.applies(device));
    }
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let (default, _) = run(
        &sets,
        &job,
        Bench::new(&[], 0, 1, PARAMS).read_ahead,
        1,
        None,
    );
    let (ahead, _) = run(&sets, &job, ReadAhead::Always, 1, None);
    let (default, ahead) = (default.unwrap(), ahead.unwrap());
    assert!(!default.pipelined && ahead.pipelined);
    assert_eq!(outcome(&default), outcome(&ahead));
}

#[test]
fn read_ahead_stops_at_a_cancel_with_the_finished_images() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    for read_ahead in [ReadAhead::Off, ReadAhead::Always] {
        let (r, seen) = run(&sets, &job, read_ahead, 2, Some(3));
        let e = r.unwrap_err();
        assert!(is_cancelled(&e), "{e:#}");
        assert_eq!(seen, ["a.jpg", "b.png", "c.jpg"], "{read_ahead:?}");
    }
}

#[test]
fn read_ahead_fails_like_the_serial_loop() {
    let dir = Dir::new();
    let mut sets = sets(&dir.0);
    let job = job(&dir.0);
    // A file that is not an image (decode error) in the middle of the first set.
    let bad = dir.0.join("bad.jpg");
    std::fs::write(&bad, b"\xFF\xD8 not a jpeg").unwrap();
    let mut broken = sets.clone();
    broken[0].images.insert(
        2,
        SetImage {
            file: "bad.jpg".into(),
            path: Some(bad),
            width: 10,
            height: 10,
            tags: Vec::new(),
            gt: None,
        },
    );
    let (serial, serial_seen) = run(&broken, &job, ReadAhead::Off, 2, None);
    let (ahead, ahead_seen) = run(&broken, &job, ReadAhead::Always, 2, None);
    let (serial, ahead) = (serial.unwrap_err(), ahead.unwrap_err());
    assert_eq!(format!("{serial:#}"), format!("{ahead:#}"));
    assert!(format!("{ahead:#}").contains("image bad.jpg"), "{ahead:#}");
    assert_eq!(serial_seen, ["a.jpg", "b.png"]);
    assert_eq!(ahead_seen, serial_seen);

    // A file that cannot be read.
    sets[1].images[0].path = Some(dir.0.join("missing.jpg"));
    let (serial, serial_seen) = run(&sets, &job, ReadAhead::Off, 1, None);
    let (ahead, ahead_seen) = run(&sets, &job, ReadAhead::Always, 1, None);
    let (serial, ahead) = (serial.unwrap_err(), ahead.unwrap_err());
    assert_eq!(format!("{serial:#}"), format!("{ahead:#}"));
    assert_eq!(serial_seen.len(), 5);
    assert_eq!(ahead_seen, serial_seen);
}

/// A PNG of `w` x `h` from `f(x, y)` saved as `name` (lossless, so the computed scene is that of
/// these exact pixels).
fn write_png(dir: &Path, name: &str, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> SetImage {
    let img = image::RgbImage::from_fn(w, h, |x, y| image::Rgb(f(x, y)));
    let path = dir.join(name);
    img.save(&path).unwrap();
    SetImage {
        file: name.into(),
        path: Some(path),
        width: w,
        height: h,
        tags: Vec::new(),
        gt: None,
    }
}

/// The colourful frame of the `image_stats` tests (hue varies independently of brightness).
fn colour(x: u32, y: u32) -> [u8; 3] {
    [
        ((x * 7) % 256) as u8,
        ((y * 5 + 60) % 256) as u8,
        (((x + y) * 3 + 120) % 256) as u8,
    ]
}

/// The decode stage computes the scene the service does (`ImageStats::scene` after decode): a
/// colour frame is day, the same frame dark is night, and a set's grayscale transform (the NIR
/// proxy) makes it IR: the scene is that of the frame the set sends, the transform untimed.
#[test]
fn decode_computes_the_services_scene() {
    use crate::image_stats::Scene;
    let dir = Dir::new();
    let day = write_png(&dir.0, "day.png", 320, 240, colour);
    let night = write_png(&dir.0, "night.png", 320, 240, |x, y| {
        colour(x, y).map(|v| v / 8)
    });
    let bytes = |i: &SetImage| std::fs::read(i.path.as_ref().unwrap()).unwrap();
    assert_eq!(super::run::decode_scene(&bytes(&day), None), Scene::Day);
    assert_eq!(super::run::decode_scene(&bytes(&night), None), Scene::Night);
    assert_eq!(
        super::run::decode_scene(&bytes(&day), Some(ImageTransform::Grayscale)),
        Scene::Ir
    );
    // A run records each image's scene, and the scene splits follow it (not the tags).
    let mut tagged_day = night.clone();
    tagged_day.file = "tagged-day.png".into();
    tagged_day.tags = vec!["day".into()];
    let sets = vec![
        set("a", vec![day.clone(), night.clone(), tagged_day], None),
        set("nir", vec![day], Some(ImageTransform::Grayscale)),
    ];
    let job = job(&dir.0);
    let (r, _) = run(&sets, &job, ReadAhead::Off, 1, None);
    let r = r.unwrap();
    let scenes: Vec<_> = r.per_image.iter().map(|i| i.scene).collect();
    assert_eq!(
        scenes,
        [
            Some(Scene::Day),
            Some(Scene::Night),
            Some(Scene::Night),
            Some(Scene::Ir)
        ]
    );
    let in_split = |k: usize, key: &str| {
        let img = &sets.iter().flat_map(|s| &s.images).nth(k).unwrap();
        crate::benchmark::images::in_split(&img.tags, scenes[k], key)
    };
    assert!(
        in_split(2, "night") && !in_split(2, "day"),
        "computed over tagged"
    );
    assert!(crate::benchmark::images::in_split(
        &["day".to_string()],
        None,
        "day"
    ));
    assert!(!crate::benchmark::images::in_split(&[], None, "day"));
}

/// B5: the production predictions use the threshold the service uses on the device the model
/// loaded on: the model's profile for that device, else its own threshold, else the global one.
#[test]
fn predictions_use_the_served_threshold() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let mut job = job(&dir.0);
    let min_conf = |r: &RunResult| {
        r.per_image
            .iter()
            .flat_map(|i| &i.preds)
            .map(|p| p.confidence)
            .fold(1.0f32, f32::min)
    };
    let (global, _) = run(&sets, &job, ReadAhead::Off, 1, None);
    let global = global.unwrap();
    assert_eq!(global.served_threshold, Some(PARAMS.confidence_threshold));
    assert_eq!(global.served_threshold_source.as_deref(), Some("global"));
    assert!(
        min_conf(&global) < 0.7,
        "the fake's boxes span the thresholds"
    );

    job.confidence_threshold = Some(0.5);
    let (model, _) = run(&sets, &job, ReadAhead::Off, 1, None);
    let model = model.unwrap();
    assert_eq!(
        (
            model.served_threshold,
            model.served_threshold_source.as_deref()
        ),
        (Some(0.5), Some("model"))
    );

    // A profile for the device it ran on (`openvino:cpu`) wins; one for another device does not.
    job.device_thresholds = [("openvino:gpu".to_string(), 0.2)].into();
    let (other, _) = run(&sets, &job, ReadAhead::Off, 1, None);
    assert_eq!(other.unwrap().served_threshold, Some(0.5));
    job.device_thresholds.insert("openvino:cpu".into(), 0.7);
    let (profiled, _) = run(&sets, &job, ReadAhead::Off, 1, None);
    let profiled = profiled.unwrap();
    assert_eq!(
        (
            profiled.served_threshold,
            profiled.served_threshold_source.as_deref()
        ),
        (Some(0.7), Some("profile for openvino:cpu"))
    );
    assert!(min_conf(&profiled) >= 0.7, "{}", min_conf(&profiled));
    // The evaluation predictions are unchanged (0.05+), so AP does not move with it.
    assert_eq!(outcome(&profiled).1, outcome(&global).1);
}

/// B4: the benchmark compiles with the worker's tuning ([`crate::worker::device_tuning`], also
/// `worker::run_tests::the_worker_compiles_with_the_shared_tuning`) and records it: THROUGHPUT on
/// a 16-thread CPU, `performance_hint: throughput` on an integrated GPU, serial without a
/// profile.
#[test]
fn the_benchmark_compiles_with_the_workers_tuning() {
    use crate::backend::spec::Target;
    use crate::config::{Config, ModelConfig};
    use crate::profile::{DeviceTuning, Facts, PerfHint, PerformanceHint, classify};
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let hw = crate::backend::HardwareInfo::new("linux", "x86_64", vec![]);
    let profile = classify(&Facts::from_hardware(16, Some(32.0), &hw));
    let cpu = Device::new(Runtime::OpenVino, Target::Cpu, None).unwrap();
    let gpu = Device::new(Runtime::OpenVino, Target::Gpu, None).unwrap();
    for (device, hint, expected) in [
        (cpu, None, PerfHint::Throughput),
        (gpu, None, PerfHint::Latency),
        (gpu, Some(PerformanceHint::Throughput), PerfHint::Throughput),
    ] {
        let m = ModelConfig {
            path: dir.0.join("fake.onnx"),
            performance_hint: hint,
            ..ModelConfig::default()
        };
        let config = Config {
            models: vec![m.clone()],
            ..Config::default()
        };
        let mut job = job(&dir.0);
        let c = crate::worker::Concurrency::for_model(profile.clone(), &config, &m);
        job.concurrency = Some(c.clone());
        let mut script = FakeScript::new(1, INPUT);
        script.infer_fn = Some(infer_fn());
        let rt = Mutex::new(Runtimes::fake(script.clone()));
        let mut bench = Bench::new(&sets, 0, 1, PARAMS);
        bench.warmup_rule = WarmupRule::COUNT_ONLY;
        let r = bench.run_exact(&rt, &job, device).unwrap();
        let want = crate::worker::device_tuning(Some(&c), &super::run::lock(&rt), &device);
        assert_eq!(want.hint, expected, "{device} {hint:?}");
        assert_eq!(script.compiles(), vec![(device.to_string(), want)]);
        assert_eq!(
            r.tuning,
            Some(RunTuning {
                hint: Some(expected.as_str().to_string()),
                inflight: 1,
                ort_sessions: 1,
            })
        );
    }
    // No profile (detections over frames): serial.
    let mut script = FakeScript::new(1, INPUT);
    script.infer_fn = Some(infer_fn());
    let rt = Mutex::new(Runtimes::fake(script.clone()));
    let bench = Bench::new(&sets, 0, 1, PARAMS);
    bench.run_exact(&rt, &job(&dir.0), cpu).unwrap();
    assert_eq!(
        script.compiles(),
        vec![(cpu.to_string(), DeviceTuning::SERIAL)]
    );
}

/// A device that hangs is refused before anything compiles on it (the run itself has no
/// watchdog); a CPU, and the device once it answers, run.
#[test]
fn a_device_that_hangs_is_not_benchmarked() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let gpu = *crate::backend::spec::parse("ort:cuda:0")
        .unwrap()
        .device()
        .unwrap();
    let reapers = crate::worker::Reapers::leaked();
    let (call, now) = (Arc::new(()), Instant::now());
    let alive = Arc::downgrade(&call);
    reapers.hangs().mark("ort:tensorrt:0", now, now, alive);
    let mut script = FakeScript::new(1, INPUT);
    script.infer_fn = Some(infer_fn());
    let rt = Mutex::new(Runtimes::fake(script.clone()));
    let mut bench = Bench::new(&sets, 0, 1, PARAMS);
    bench.warmup_rule = WarmupRule::COUNT_ONLY;
    bench.reapers = reapers;

    let e = bench.run_exact(&rt, &job, gpu).unwrap_err();
    assert!(
        e.chain().any(|c| c.is::<crate::worker::Hung>()),
        "the error of a hung device: {e:#}"
    );
    assert!(format!("{e:#}").contains("ort:cuda:0 still does not answer"));
    assert!(script.compiles().is_empty(), "nothing compiled on it");
    // Refused only because no reaper is free: the device itself may be fine.
    let busy = anyhow::Error::from(crate::worker::Hung {
        device: "ort:cuda:0".into(),
        blocked: 0,
        longest: Duration::ZERO,
        saturated: true,
    })
    .context("loading m.onnx");
    let row = super::sweep::failure_text(&busy);
    assert_eq!(row, format!("{busy:#}"));

    bench.run_exact(&rt, &job, Device::OPENVINO_CPU).unwrap();
    drop(call);
    bench.run_exact(&rt, &job, gpu).unwrap();
    let on: Vec<String> = script.compiles().into_iter().map(|(d, _)| d).collect();
    assert_eq!(on, ["openvino:cpu", "ort:cuda:0"]);
}

/// The row of a hung GPU in a sweep says that saving replaces the model's earlier results on every
/// device, and so what to run again; the CPU's row is measured as ever.
#[test]
fn the_row_of_a_hung_device_says_what_saving_does() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let reapers = crate::worker::Reapers::leaked();
    let (call, now) = (Arc::new(()), Instant::now());
    let alive = Arc::downgrade(&call);
    reapers.hangs().mark("openvino:gpu", now, now, alive);
    let mut script = FakeScript::new(1, INPUT);
    script.infer_fn = Some(infer_fn());
    let rt = Mutex::new(Runtimes::fake(script).with_openvino_cpu_and_gpu());
    let mut bench = Bench::new(&sets, 0, 1, PARAMS);
    bench.warmup_rule = WarmupRule::COUNT_ONLY;
    bench.reapers = reapers;
    let opts = SweepOptions::default();
    let r = sweep(&bench, &rt, &job(&dir.0), &opts, &mut |_| {}).unwrap();
    let row = |device: &str| r.devices.iter().find(|d| d.device == device).unwrap();
    assert!(row("openvino:cpu").ok());
    let why = row("openvino:gpu").error.as_deref().unwrap();
    assert!(why.contains("openvino:gpu still does not answer"), "{why}");
    assert!(
        why.ends_with(
            ". Saving this run replaces this model's earlier results on every device (History keeps \
             them). When the device answers again, benchmark the model on all its devices, not on \
             this one alone."
        ),
        "{why}"
    );
}

/// B6: the throughput timer covers the wait for the frame and the served stages only: a slow
/// evaluation post-process (the benchmark's own untimed work) does not lower req/s.
#[test]
fn throughput_leaves_out_the_evaluation() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let delay = Duration::from_millis(60);
    for read_ahead in [ReadAhead::Off, ReadAhead::Always] {
        let rt = runtimes();
        let mut bench = Bench::new(&sets, 0, 1, PARAMS);
        bench.read_ahead = read_ahead;
        bench.slow_eval = Some(delay);
        let r = bench.run(&rt, &job, &job.device).unwrap();
        let n = r.per_image.len() as f64;
        let loop_ms = n / r.throughput_fps * 1e3;
        // The served stages of every run, measured inside it.
        let served_ms = r.stages_ms.total.mean * n;
        let eval_ms = delay.as_secs_f64() * 1e3 * n;
        assert!(
            loop_ms < served_ms + eval_ms / 2.0,
            "{read_ahead:?}: loop {loop_ms:.1} ms, stages {served_ms:.1} ms, evaluation {eval_ms:.0} ms"
        );
    }
}

/// R7: serially (a CPU device) the throughput timer starts after the file read and the set's
/// transform: a slow disk does not lower req/s (the service gets the bytes with the request).
#[test]
fn serial_throughput_leaves_out_the_file_read() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let pause = Duration::from_millis(60);
    let rt = runtimes();
    let mut bench = Bench::new(&sets, 0, 1, PARAMS);
    bench.read_ahead = ReadAhead::Off;
    bench.slow_read = Some(pause);
    let r = bench.run(&rt, &job, &job.device).unwrap();
    assert!(!r.pipelined);
    let n = r.per_image.len() as f64;
    let loop_ms = n / r.throughput_fps * 1e3;
    let served_ms = r.stages_ms.total.mean * n;
    let read_ms = pause.as_secs_f64() * 1e3 * n;
    assert!(
        loop_ms < served_ms + read_ms / 2.0,
        "loop {loop_ms:.1} ms, stages {served_ms:.1} ms, reads {read_ms:.0} ms"
    );
}

/// With read ahead an iteration lasts at least its frame's decode: the reader's head start
/// during the untimed evaluation is not counted as free decode time.
#[test]
fn an_iteration_lasts_at_least_its_decode() {
    let ms = Duration::from_millis;
    assert_eq!(super::run::iteration_time(ms(2), ms(10), 5.0), ms(12));
    assert_eq!(super::run::iteration_time(ms(0), ms(10), 25.0), ms(25));
    assert_eq!(super::run::iteration_time(ms(3), ms(4), f64::NAN), ms(7));
    assert_eq!(super::run::per_minute(15, Duration::from_secs(30)), 30.0);
    assert_eq!(super::run::per_minute(5, Duration::ZERO), 0.0);
}

/// The warm-up rule: at least `warmup` runs and the minimum time, at most the maximum time or
/// max(`warmup`, the run cap) runs; none for 0.
#[test]
fn the_warmup_rule() {
    let r = WarmupRule::DEFAULT;
    let s = Duration::from_secs;
    assert!(r.done(0, 0, s(0)));
    assert!(
        !r.done(3, 3, Duration::from_millis(500)),
        "the minimum time"
    );
    assert!(!r.done(3, 2, s(5)), "the minimum count");
    assert!(r.done(3, 3, s(2)));
    assert!(r.done(3, 50, s(20)), "the time cap");
    assert!(r.done(3, 200, s(1)), "the run cap");
    assert!(
        !r.done(300, 250, s(5)),
        "a larger warmup raises the run cap"
    );
    assert!(r.done(300, 300, s(1)));
    assert_eq!(
        (
            WARMUP_IMAGES,
            WARMUP_MIN_TIME,
            WARMUP_MAX_TIME,
            WARMUP_MAX_RUNS
        ),
        (5, s(2), s(20), 200)
    );
}

/// The warm-up cycles over the first [`WARMUP_IMAGES`] images (each decoded and served), lasts
/// the minimum time, and is recorded.
#[test]
fn the_warmup_cycles_over_the_first_images() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let seen: Arc<Mutex<Vec<u64>>> = Arc::default();
    let mut script = FakeScript::new(1, INPUT);
    let inner = infer_fn();
    let log = seen.clone();
    script.infer_fn = Some(InferFn(Arc::new(move |chw: &[f32]| {
        let sum: f64 = chw.iter().map(|v| f64::from(*v)).sum();
        log.lock_recover().push(sum.to_bits());
        (inner.0)(chw)
    })));
    let rt = Mutex::new(Runtimes::fake(script));
    let mut bench = Bench::new(&sets, 7, 1, PARAMS);
    bench.warmup_rule = WarmupRule {
        min_time: Duration::from_millis(50),
        ..WarmupRule::DEFAULT
    };
    let r = bench.run(&rt, &job, &job.device).unwrap();
    assert!(r.warmup_runs >= 7, "{}", r.warmup_runs);
    assert!(r.warmup_ms >= 50.0, "{}", r.warmup_ms);
    assert_eq!(r.warmup_iterations, 7);
    let seen = seen.lock_recover().clone();
    let (warm, timed) = seen.split_at(r.warmup_runs);
    assert_eq!(timed.len(), 7);
    // Run k of the warm-up is image k mod 5, the same tensor the timed run of that image saw.
    for (k, v) in warm.iter().enumerate() {
        assert_eq!(*v, timed[k % WARMUP_IMAGES], "warm-up run {k}");
    }
    // No warm-up at all for 0.
    let bench = Bench::new(&sets, 0, 1, PARAMS);
    let r = bench.run(&runtimes(), &job, &job.device).unwrap();
    assert_eq!(r.warmup_runs, 0);
}

/// The live detection requests answered during the timed phase are recorded (the service's
/// metrics); outside the service nothing is; off Windows there is no video-decode reading.
#[test]
fn live_load_during_the_timed_runs_is_recorded() {
    let dir = Dir::new();
    let sets = sets(&dir.0);
    let job = job(&dir.0);
    let served = std::sync::atomic::AtomicU64::new(100);
    let live = || served.fetch_add(15, Ordering::Relaxed);
    let mut bench = Bench::new(&sets, 0, 1, PARAMS);
    bench.live_requests = Some(&live);
    bench.video_decode = true;
    let r = bench.run(&runtimes(), &job, &job.device).unwrap();
    assert_eq!(r.live_requests, Some(15));
    assert!(r.live_requests_per_min.is_some_and(|v| v > 0.0));
    let text = crate::benchmark::report::shared_load_text(&r).unwrap();
    assert!(text.starts_with("measured while serving "), "{text}");
    #[cfg(not(windows))]
    assert_eq!(r.video_decode_pct, None);
    let bench = Bench::new(&sets, 0, 1, PARAMS);
    let r = bench.run(&runtimes(), &job, &job.device).unwrap();
    assert_eq!((r.live_requests, r.live_requests_per_min), (None, None));
    assert_eq!(crate::benchmark::report::shared_load_text(&r), None);
}

/// As served (`benchmark --served`): a config with the fake model `fake` (person, car, dog) and
/// the night model `night` (cat, bird, horse: its answers are told apart by their labels),
/// files and class sidecars in `dir`. `edit` changes the `fake` entry.
fn served_config(dir: &Path, edit: impl FnOnce(&mut crate::config::ModelConfig)) -> Config {
    let entry = |name: &str, labels: &str| {
        std::fs::write(dir.join(format!("{name}.onnx")), b"x").unwrap();
        std::fs::write(
            dir.join(format!("{name}.yaml")),
            format!("names: [{labels}]\n"),
        )
        .unwrap();
        crate::config::ModelConfig {
            name: Some(name.into()),
            path: dir.join(format!("{name}.onnx")),
            family: ModelFamilyKind::Yolo26,
            enabled: true,
            ..Default::default()
        }
    };
    let mut fake = entry("fake", "person, car, dog");
    edit(&mut fake);
    Config {
        models: vec![fake, entry("night", "cat, bird, horse")],
        ..Config::default()
    }
}

/// Day, night and IR frames (the IR set is the grayscale NIR proxy).
fn scene_sets(dir: &Path) -> Vec<ImageSet> {
    let day = |n: &str, k: u32| write_png(dir, n, 320 + k * 16, 240, colour);
    let dark = |n: &str, k: u32| {
        write_png(dir, n, 320, 240 + k * 8, |x, y| {
            colour(x + k, y).map(|v| v / 8)
        })
    };
    vec![
        set(
            "mixed",
            vec![
                day("d1.png", 0),
                dark("n1.png", 1),
                day("d2.png", 2),
                dark("n2.png", 3),
            ],
            None,
        ),
        set(
            "nir",
            vec![day("i1.png", 4)],
            Some(ImageTransform::Grayscale),
        ),
    ]
}

/// `fake` as served under `config` (or bare with `served` false), run over `sets`.
fn run_served(config: &Config, sets: &[ImageSet], served: bool) -> (RunResult, FakeScript) {
    let m = super::find_model(config, "fake").unwrap();
    let mut job = super::job_for_config(config, m, None).unwrap();
    if served {
        job.variant = Some(PipelineVariant::served(config, m, None));
        job.name = super::variant::served_name(&job.name);
    }
    let mut script = FakeScript::new(1, INPUT);
    script.infer_fn = Some(infer_fn());
    let rt = Mutex::new(Runtimes::fake(script.clone()));
    let mut bench = Bench::new(sets, 0, 1, PARAMS);
    bench.warmup_rule = WarmupRule::COUNT_ONLY;
    bench.read_ahead = ReadAhead::Off;
    bench.max_stored_preds = 300;
    let r = bench.run(&rt, &job, "openvino:cpu").unwrap();
    (r, script)
}

fn labels_of(i: &ImageRun) -> Vec<String> {
    i.preds.iter().map(|p| p.label.clone()).collect()
}

/// Night / IR frames of a model with a `night_model` are answered by the night model (its
/// labels), compiled on the same device; day frames by the model; the run records how many
/// went there. Their evaluation boxes keep the night model's own threshold at every threshold
/// of the sweep.
#[test]
fn as_served_routes_night_frames_to_the_night_model() {
    let dir = Dir::new();
    let config = served_config(&dir.0, |m| m.night_model = Some("night".into()));
    let sets = scene_sets(&dir.0);
    let (r, rt) = run_served(&config, &sets, true);
    let night_labels = ["cat", "bird", "horse"];
    let day_labels = ["person", "car", "dog"];
    let mut nights = 0;
    for (img, eval) in r.per_image.iter().zip(&r.eval_preds) {
        let scene = img.scene.unwrap();
        let want: &[&str] = if scene.is_night() {
            &night_labels
        } else {
            &day_labels
        };
        assert!(
            labels_of(img).iter().all(|l| want.contains(&l.as_str())),
            "{} {scene:?}: {:?}",
            img.file,
            labels_of(img)
        );
        if scene.is_night() {
            nights += 1;
            // The night model's classes are no scored class of `fake`: nothing to score.
            assert!(eval.is_empty(), "{eval:?}");
        }
    }
    assert_eq!(
        nights,
        3,
        "{:?}",
        r.per_image.iter().map(|i| i.scene).collect::<Vec<_>>()
    );
    let s = r.served.as_ref().unwrap();
    assert_eq!(s.night_routed, 3);
    assert_eq!(s.night_model.as_deref(), Some("night"));
    assert_eq!(s.night_fallback, None);
    assert!(
        s.describe()
            .contains("3 night / IR image(s) answered by the night model night")
    );
    // Both compiled on the device the model loaded on.
    let compiles = rt.compiles();
    assert_eq!(compiles.len(), 2, "{compiles:?}");
    assert!(
        compiles.iter().all(|(d, _)| d == "openvino:cpu"),
        "{compiles:?}"
    );
    assert!(r.per_image.iter().any(|i| !i.preds.is_empty()));
}

/// `night_threshold` replaces the threshold on night / IR frames only: their answers keep only
/// boxes at or above it (and their evaluation boxes are returned at every swept threshold), day
/// frames are what the bare model returns.
#[test]
fn as_served_night_threshold_applies_to_night_frames_only() {
    let dir = Dir::new();
    let config = served_config(&dir.0, |m| m.night_threshold = Some(0.8));
    let sets = scene_sets(&dir.0);
    let (served, _) = run_served(&config, &sets, true);
    let (bare, _) = run_served(&config, &sets, false);
    let mut day_seen = false;
    for ((s, b), eval) in served
        .per_image
        .iter()
        .zip(&bare.per_image)
        .zip(&served.eval_preds)
    {
        if s.scene.unwrap().is_night() {
            assert!(s.preds.iter().all(|p| p.confidence >= 0.8), "{:?}", s.preds);
            let want: Vec<_> = b.preds.iter().filter(|p| p.confidence >= 0.8).collect();
            assert_eq!(s.preds.iter().collect::<Vec<_>>(), want, "{}", s.file);
            assert!(
                eval.iter()
                    .all(|p| p.window == Some(crate::benchmark::metrics::Window::ALWAYS)),
                "{eval:?}"
            );
            assert!(eval.iter().all(|p| p.confidence >= 0.8));
        } else {
            day_seen = true;
            assert_eq!(labels_of(s), labels_of(b), "{}", s.file);
            assert_eq!(s.preds.len(), b.preds.len());
            assert!(eval.iter().all(|p| p.window.is_none()));
        }
    }
    assert!(day_seen);
    // The bare model returns boxes under 0.8 on some night frame: the threshold did something.
    assert!(
        bare.per_image
            .iter()
            .any(|i| i.scene.unwrap().is_night() && i.preds.iter().any(|p| p.confidence < 0.8))
    );
    assert_eq!(served.served.as_ref().unwrap().night_routed, 0);
}

/// A `night_model` that is no served model (missing, disabled, the model itself) leaves the
/// night / IR frames on the model, as the service's fallback does, and the run says why.
#[test]
fn as_served_falls_back_when_the_night_model_is_missing() {
    let dir = Dir::new();
    let sets = scene_sets(&dir.0);
    let (bare, _) = run_served(&served_config(&dir.0, |_| {}), &sets, false);
    for (night, why) in [
        ("nope", "not a configured model"),
        ("fake", "it is the model itself"),
        ("night-off", "it is disabled"),
    ] {
        let mut config = served_config(&dir.0, |m| m.night_model = Some(night.into()));
        config.models.push(crate::config::ModelConfig {
            name: Some("night-off".into()),
            enabled: false,
            ..config.models[1].clone()
        });
        let (r, rt) = run_served(&config, &sets, true);
        let s = r.served.as_ref().unwrap();
        assert_eq!(s.night_routed, 0, "{night}");
        assert_eq!(s.night_fallback.as_deref(), Some(why), "{night}");
        assert!(
            s.describe().contains("ran on the model itself"),
            "{}",
            s.describe()
        );
        for (a, b) in r.per_image.iter().zip(&bare.per_image) {
            assert_eq!(labels_of(a), labels_of(b), "{night} {}", a.file);
        }
        assert_eq!(rt.compiles().len(), 1);
    }
}
