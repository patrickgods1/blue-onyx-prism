//! Tests of the decode and preprocess pool ([`super`]): results, errors, the buffers it keeps and
//! frees, and stopping.

use super::*;

fn jpeg(w: u32, h: u32) -> Vec<u8> {
    let img = RgbImage {
        width: w,
        height: h,
        rgb: (0..w * h * 3).map(|i| (i % 251) as u8).collect(),
    };
    crate::image::encode_jpeg(&img, 90).unwrap()
}

fn job(image: Vec<u8>, spec: PrepSpec, keep: bool) -> (PrepJob, Receiver<Result<Prepared>>) {
    let (tx, rx) = crossbeam_channel::bounded(1);
    (
        PrepJob {
            input: PrepInput::Encoded(image.into()),
            spec,
            keep: keep.then_some(&crate::worker::frames::FRAMES),
            preprocess: PreprocessModes::default(),
            reply: tx,
        },
        rx,
    )
}

#[test]
fn pool_prepares_like_the_preprocessor() {
    let pool = PrepPool::new(2);
    assert_eq!(pool.threads(), 2);
    let spec = PrepSpec::new(64, 64, ResizeMode::Letterbox, None);
    let bytes = jpeg(160, 90);
    let (j, rx) = job(bytes.clone(), spec, true);
    pool.submit(j).unwrap();
    let p = rx.recv().unwrap().unwrap();
    let img = crate::image::decode(&bytes).unwrap();
    let mut pre = spec.preprocessor();
    let (want, ctx) = pre.run(&img.rgb, img.width, img.height).unwrap();
    assert_eq!(p.ctx, ctx);
    assert_eq!(&*p.chw, want);
    assert_eq!(p.img.as_ref().map(|i| (i.width, i.height)), Some((160, 90)));

    // Without `keep` the decoded image is dropped on the pool thread.
    let (j, rx) = job(bytes, spec, false);
    pool.submit(j).unwrap();
    assert!(rx.recv().unwrap().unwrap().img.is_none());
}

#[test]
fn enhancement_follows_the_scene_and_keeps_the_original() {
    use crate::model::enhance::Preprocess;
    let spec = PrepSpec::new(32, 32, ResizeMode::Stretch, None);
    let tensors = TensorPool::new();
    let mut pre = spec.preprocessor();
    // A monochrome (IR) frame and a colour (day) frame, both mid-bright.
    let ir = RgbImage {
        width: 32,
        height: 32,
        rgb: (0..32 * 32)
            .flat_map(|i| [(i % 200) as u8 + 30; 3])
            .collect(),
    };
    // Hues that do not follow brightness (a constant offset or gain would be tinted IR).
    let mut day = ir.clone();
    for (i, p) in day.rgb.chunks_mut(3).enumerate() {
        p[1] = ((i * 7) % 200) as u8 + 30;
        p[2] = ((i * 13) % 200) as u8 + 30;
    }
    let night_gamma = PreprocessModes {
        preprocess: Preprocess::None,
        night_preprocess: Some(Preprocess::Gamma(0.5)),
    };
    let tensor = |img: &RgbImage, mode: Preprocess, pre: &mut Preprocessor| {
        let mut e = img.clone();
        crate::model::enhance::apply(&mut e, mode);
        pre.run(&e.rgb, e.width, e.height).unwrap().0.to_vec()
    };
    for (img, want_mode) in [(&ir, Preprocess::Gamma(0.5)), (&day, Preprocess::None)] {
        let stats = ImageStats::compute(img);
        for keep in [false, true] {
            let p = PrepPool::prepare_image(
                &mut pre,
                &tensors,
                img.clone(),
                stats,
                &spec,
                keep,
                night_gamma,
            )
            .unwrap();
            assert_eq!(&*p.chw, tensor(img, want_mode, &mut pre), "{want_mode}");
            assert_eq!(p.stats, stats);
            // The kept image is the frame as received.
            assert_eq!(p.img.as_deref(), keep.then_some(img));
        }
    }
    assert_eq!(
        ImageStats::compute(&ir).scene(),
        crate::image_stats::Scene::Ir
    );
    assert_eq!(
        ImageStats::compute(&day).scene(),
        crate::image_stats::Scene::Day
    );
}

#[test]
fn bad_images_are_errors_and_the_pool_keeps_going() {
    let pool = PrepPool::new(1);
    let spec = PrepSpec::new(32, 32, ResizeMode::Stretch, Some(Normalization::IMAGENET));
    let (j, rx) = job(b"not an image".to_vec(), spec, false);
    pool.submit(j).unwrap();
    assert!(rx.recv().unwrap().is_err());
    let (j, rx) = job(jpeg(40, 40), spec, false);
    pool.submit(j).unwrap();
    let p = rx.recv().unwrap().unwrap();
    assert_eq!(p.chw.len(), 3 * 32 * 32);
    assert_eq!(spec.normalization(), Some(Normalization::IMAGENET));
}

#[test]
fn tensors_are_recycled() {
    let pool = PrepPool::new(1);
    let spec = PrepSpec::new(48, 48, ResizeMode::Letterbox, None);
    let len = spec.tensor_len();
    let tensors = pool.tensors().clone();
    let (j, rx) = job(jpeg(64, 64), spec, false);
    pool.submit(j).unwrap();
    let p = rx.recv().unwrap().unwrap();
    let ptr = p.chw.as_ptr();
    assert_eq!(tensors.free_count(len), 0);
    drop(p);
    assert_eq!(tensors.free_count(len), 1, "returned on drop");
    let (j, rx) = job(jpeg(64, 64), spec, false);
    pool.submit(j).unwrap();
    let p = rx.recv().unwrap().unwrap();
    assert_eq!(p.chw.as_ptr(), ptr, "same allocation reused");
}

/// Frames that are not kept are decoded into the thread's one buffer, again and again; a
/// kept frame never aliases it (and leaves it in place); a frame over the limit is not kept
/// by the thread.
#[test]
fn scratch_is_reused_bounded_and_never_kept() {
    let spec = PrepSpec::new(32, 32, ResizeMode::Letterbox, None);
    let tensors = TensorPool::new();
    let mut pre = spec.preprocessor();
    let small = jpeg(40, 30);
    let frame_len = 40 * 30 * 3;
    let mut scratch = Scratch::with_limit(frame_len);
    let run = |scratch: &mut Scratch, pre: &mut Preprocessor, bytes: &[u8], keep: bool| {
        PrepPool::prepare(
            pre,
            &tensors,
            scratch,
            PrepInput::Encoded(bytes.to_vec().into()),
            &spec,
            keep.then_some(&crate::worker::frames::FRAMES),
            PreprocessModes::default(),
        )
        .unwrap()
    };
    let want = PrepPool::prepare_now(
        &mut pre,
        &tensors,
        &small,
        &spec,
        true,
        PreprocessModes::default(),
    )
    .unwrap();
    let first = run(&mut scratch, &mut pre, &small, false);
    assert!(first.img.is_none());
    assert_eq!(*first.chw, *want.chw, "same tensor as a fresh decode");
    assert_eq!(scratch.capacity(), frame_len);
    let ptr = scratch.as_ptr();
    let again = run(&mut scratch, &mut pre, &small, false);
    assert_eq!(*again.chw, *want.chw);
    assert_eq!(scratch.as_ptr(), ptr, "the same buffer, reused");

    // A kept frame owns a buffer of its own; the thread's stays where it was.
    let kept = run(&mut scratch, &mut pre, &small, true);
    let img = kept.img.as_ref().unwrap();
    assert_ne!(
        img.rgb.as_ptr(),
        ptr,
        "a kept frame never aliases the scratch"
    );
    assert_eq!(&**img, &**want.img.as_ref().unwrap());
    assert_eq!(scratch.as_ptr(), ptr);

    // A larger frame than the limit: decoded, then its buffer is freed, not kept.
    let big = jpeg(64, 48);
    let p = run(&mut scratch, &mut pre, &big, false);
    assert_eq!(p.ctx.orig_w, 64);
    assert!(scratch.capacity() <= frame_len, "{}", scratch.capacity());

    // A bad image hands the buffer back too.
    let mut scratch = Scratch::with_limit(MAX_SCRATCH_BYTES);
    run(&mut scratch, &mut pre, &small, false);
    let ptr = scratch.as_ptr();
    assert!(
        PrepPool::prepare(
            &mut pre,
            &tensors,
            &mut scratch,
            PrepInput::Encoded(b"not an image".to_vec().into()),
            &spec,
            None,
            PreprocessModes::default(),
        )
        .is_err()
    );
    assert_eq!(scratch.as_ptr(), ptr);
}

/// A frame another worker decoded is prepared by a pool thread like an upload, with the
/// sender's decode time.
#[test]
fn decoded_frames_are_prepared_on_the_pool() {
    let pool = PrepPool::new(1);
    let spec = PrepSpec::new(64, 64, ResizeMode::Letterbox, None);
    let bytes = jpeg(160, 90);
    let img = crate::image::decode(&bytes).unwrap();
    let stats = ImageStats::compute(&img);
    for keep in [false, true] {
        let (tx, rx) = crossbeam_channel::bounded(1);
        let before = pool.jobs_done();
        pool.submit(PrepJob {
            input: PrepInput::Decoded {
                img: Kept::unaccounted(img.clone()),
                stats,
                decode: Duration::from_millis(7),
            },
            spec,
            keep: keep.then_some(&crate::worker::frames::FRAMES),
            preprocess: PreprocessModes::default(),
            reply: tx,
        })
        .unwrap();
        let p = rx.recv().unwrap().unwrap();
        assert_eq!(pool.jobs_done(), before + 1);
        let mut pre = spec.preprocessor();
        let (want, ctx) = pre.run(&img.rgb, 160, 90).unwrap();
        assert_eq!(&*p.chw, want);
        assert_eq!(p.ctx, ctx);
        assert_eq!(p.decode, Duration::from_millis(7));
        assert_eq!(p.stats, stats);
        assert_eq!(p.img.as_deref(), keep.then_some(&img));
    }
}

/// S2b: a frame to keep is charged to the frame budget for its buffer's capacity while it
/// is kept; one the budget has no room for is not kept (the request is still prepared and
/// answered, `not_kept` says why its frame is missing). A frame another worker already
/// charged is kept as it is, not charged twice.
#[test]
fn kept_frames_are_charged_and_one_over_the_budget_is_not_kept() {
    use crate::server::body_budget::leaked;
    let spec = PrepSpec::new(32, 32, ResizeMode::Letterbox, None);
    let tensors = TensorPool::new();
    let mut pre = spec.preprocessor();
    let mut scratch = Scratch::default();
    let bytes = jpeg(40, 30);
    let mut run = |input: PrepInput, keep: Option<&'static UploadBudget>| {
        PrepPool::prepare(
            &mut pre,
            &tensors,
            &mut scratch,
            input,
            &spec,
            keep,
            PreprocessModes::default(),
        )
        .unwrap()
    };
    let roomy = leaked(1 << 20);
    let p = run(PrepInput::Encoded(bytes.clone().into()), Some(roomy));
    let kept = p.img.as_ref().expect("kept");
    assert!(!p.not_kept);
    assert!(roomy.used() >= 40 * 30 * 3, "{}", roomy.used());
    assert_eq!(roomy.used(), kept.rgb.capacity());
    drop(p);
    assert_eq!(roomy.used(), 0, "given back with the frame");

    let full = leaked(0);
    let p = run(PrepInput::Encoded(bytes.clone().into()), Some(full));
    assert!(p.img.is_none() && p.not_kept);
    assert_eq!(p.ctx.orig_w, 40, "still prepared");
    assert_eq!(
        (full.used(), full.rejected()),
        (0, 0),
        "counted when it was needed"
    );
    let p = run(PrepInput::Encoded(bytes.into()), None);
    assert!(p.img.is_none() && !p.not_kept, "not asked to keep");

    // A forwarded frame keeps the sender's charge (not charged again, not refused).
    let img = crate::image::decode(&jpeg(40, 30)).unwrap();
    let sent = Kept::charge(img, roomy).unwrap();
    let held = roomy.used();
    let p = run(
        PrepInput::Decoded {
            img: sent,
            stats: ImageStats::default(),
            decode: Duration::ZERO,
        },
        Some(full),
    );
    assert!(p.img.is_some() && !p.not_kept);
    assert_eq!(roomy.used(), held);
    drop(p);
    assert_eq!(roomy.used(), 0);
    // Not kept here: the sender's charge goes with it.
    let img = crate::image::decode(&jpeg(40, 30)).unwrap();
    let sent = Kept::charge(img, roomy).unwrap();
    let p = run(
        PrepInput::Decoded {
            img: sent,
            stats: ImageStats::default(),
            decode: Duration::ZERO,
        },
        None,
    );
    assert!(p.img.is_none());
    assert_eq!(roomy.used(), 0);
}

/// A clock tests move by hand.
#[derive(Clone)]
struct FakeClock(Arc<Mutex<Instant>>);

impl FakeClock {
    fn new() -> Self {
        Self(Arc::new(Mutex::new(Instant::now())))
    }
    fn now(&self) -> Instant {
        *self.0.lock().unwrap()
    }
    fn advance(&self, by: Duration) {
        *self.0.lock().unwrap() += by;
    }
}

fn fake_pool() -> (Arc<TensorPool>, FakeClock) {
    let clock = FakeClock::new();
    let c = clock.clone();
    (TensorPool::with_clock(move || c.now()), clock)
}

/// Take `n` buffers of `len` at once, then give them all back.
fn cycle(pool: &Arc<TensorPool>, len: usize, n: usize) {
    let bufs: Vec<PooledBuf> = (0..n).map(|_| pool.take(len)).collect();
    drop(bufs);
}

const F32: usize = std::mem::size_of::<f32>();

#[test]
fn a_length_nobody_takes_for_the_idle_time_loses_its_buffers() {
    let (pool, clock) = fake_pool();
    let (a, b) = (100, 200);
    cycle(&pool, a, 3);
    cycle(&pool, b, 2);
    assert_eq!((pool.free_count(a), pool.free_count(b)), (3, 2));
    assert_eq!(pool.pooled_bytes(), (3 * a + 2 * b) * F32);
    assert_eq!(pool.lengths(), 2);

    // Just under the idle time: `a` stays, while `b` is in use.
    clock.advance(IDLE_DROP - Duration::from_secs(1));
    cycle(&pool, b, 1);
    assert_eq!(pool.free_count(a), 3);
    // The idle time reached: the next use of the pool drops `a`'s list.
    clock.advance(Duration::from_secs(1));
    cycle(&pool, b, 1);
    assert_eq!((pool.free_count(a), pool.free_count(b)), (0, 2));
    assert_eq!(pool.pooled_bytes(), 2 * b * F32);
    assert_eq!(pool.lengths(), 1);

    // A give-back alone drops idle lengths too (no take of another length needed).
    let held = pool.take(b);
    clock.advance(IDLE_DROP);
    drop(held);
    assert_eq!(
        (pool.free_count(b), pool.pooled_bytes(), pool.lengths()),
        (0, 0, 0)
    );

    // A buffer that was out while its length went idle is freed, not pooled again.
    let out = pool.take(a);
    clock.advance(IDLE_DROP + Duration::from_secs(5));
    cycle(&pool, b, 1);
    drop(out);
    assert_eq!(pool.free_count(a), 0);
    assert_eq!(pool.pooled_bytes(), b * F32);

    // Coming back costs one allocation; the length is pooled again.
    cycle(&pool, a, 1);
    assert_eq!(pool.free_count(a), 1);
}

#[test]
fn the_byte_cap_holds_and_evicts_the_length_taken_longest_ago() {
    let (pool, clock) = fake_pool();
    // 4 MiB tensors (capacity only: nothing is touched): the 64 MiB cap holds 16.
    let l = (4 << 20) / F32;
    cycle(&pool, l, 20);
    assert_eq!(pool.free_count(l), MAX_POOLED_BYTES / (l * F32));
    assert_eq!(pool.pooled_bytes(), MAX_POOLED_BYTES);
    // A length taken later takes the room of the older one, one buffer each.
    clock.advance(Duration::from_secs(1));
    let m = l - 3;
    cycle(&pool, m, 4);
    assert_eq!(pool.free_count(m), 4);
    assert_eq!(pool.free_count(l), 16 - 4);
    assert!(
        pool.pooled_bytes() <= MAX_POOLED_BYTES,
        "{}",
        pool.pooled_bytes()
    );
    // Lengths taken at the same time never evict each other: `l` (taken again now) fills the
    // room left and its 13th return is freed, `m` keeps its 4.
    let held: Vec<PooledBuf> = (0..13).map(|_| pool.take(l)).collect();
    assert_eq!(pool.free_count(l), 0);
    drop(held);
    assert_eq!((pool.free_count(l), pool.free_count(m)), (12, 4));
    assert!(
        pool.pooled_bytes() <= MAX_POOLED_BYTES,
        "{}",
        pool.pooled_bytes()
    );
    assert_eq!(
        pool.pooled_bytes(),
        pool.free_count(l) * l * F32 + pool.free_count(m) * m * F32
    );

    // A model with a huge input still keeps two of its tensors (36 MiB each, cap 72 MiB).
    let (big, _clock) = fake_pool();
    let h = (36 << 20) / F32;
    cycle(&big, h, 3);
    assert_eq!(big.free_count(h), MIN_POOLED_FRAMES);
    assert_eq!(big.pooled_bytes(), MIN_POOLED_FRAMES * h * F32);
}

/// The last hold of a length frees its buffers at once; a second holder (a replacement
/// loading beside the old worker) keeps them; other lengths stay.
#[test]
fn the_last_hold_of_a_length_frees_its_buffers_at_once() {
    let (pool, _clock) = fake_pool();
    let old = pool.hold_length(10);
    let other = pool.hold_length(20);
    cycle(&pool, 10, 2);
    cycle(&pool, 20, 3);
    let replacement = pool.hold_length(10);
    drop(old);
    assert_eq!((pool.free_count(10), pool.free_count(20)), (2, 3));
    drop(replacement);
    assert_eq!((pool.free_count(10), pool.free_count(20)), (0, 3));
    assert_eq!(pool.pooled_bytes(), 3 * 20 * F32);
    // A buffer of the released length still out is freed on return, not pooled.
    let out = pool.take(20);
    drop(other);
    assert_eq!(pool.free_count(20), 0);
    drop(out);
    assert_eq!((pool.pooled_bytes(), pool.free_count(20)), (0, 0));
    // A hold that outlives its pool is harmless.
    let late = pool.hold_length(30);
    drop(pool);
    drop(late);
}

/// The buffer holds the pool weakly: returned while the pool lives, freed (no panic, nothing
/// kept) once it is gone.
#[test]
fn a_buffer_outliving_its_pool_is_freed_and_pins_nothing() {
    let pool = TensorPool::new();
    let b = pool.take(10);
    assert_eq!(
        Arc::strong_count(&pool),
        1,
        "a buffer keeps no strong reference"
    );
    drop(b);
    assert_eq!(pool.free_count(10), 1, "returned while the pool lives");
    let kept = pool.take(10);
    let weak = Arc::downgrade(&pool);
    drop(pool);
    assert!(
        weak.upgrade().is_none(),
        "the pool is gone with a buffer still out"
    );
    assert_eq!(kept.as_slice().len(), 0);
    drop(kept);
}

#[test]
fn preprocessors_unused_for_the_idle_time_are_dropped() {
    let mut pres = Preprocessors::default();
    let a = PrepSpec::new(32, 32, ResizeMode::Letterbox, None);
    let b = PrepSpec::new(64, 48, ResizeMode::Stretch, None);
    let t0 = Instant::now();
    pres.get(a, t0);
    pres.get(b, t0 + Duration::from_secs(5 * 60));
    assert_eq!(pres.len(), 2);
    // `b` 5 minutes unused, `a` in use: both stay.
    pres.get(a, t0 + IDLE_DROP);
    assert_eq!(pres.len(), 2);
    // `b` unused for the idle time when the next job comes: dropped.
    pres.get(a, t0 + Duration::from_secs(5 * 60) + IDLE_DROP);
    assert_eq!(pres.len(), 1);
    assert!(pres.map.contains_key(&a));
    // The spec asked for is never the one dropped, however long it was unused.
    pres.get(a, t0 + 10 * IDLE_DROP);
    assert_eq!(pres.len(), 1);
    // A dropped geometry is rebuilt on demand and prepares as before.
    let img = RgbImage {
        width: 80,
        height: 60,
        rgb: vec![90; 80 * 60 * 3],
    };
    let want = b.preprocessor().run(&img.rgb, 80, 60).unwrap().0.to_vec();
    let got = pres
        .get(b, t0 + 10 * IDLE_DROP)
        .run(&img.rgb, 80, 60)
        .unwrap()
        .0
        .to_vec();
    assert_eq!(got, want);
    assert_eq!(pres.len(), 2);
    pres.remove(&b);
    assert_eq!(pres.len(), 1);
}

#[test]
fn dropping_the_pool_stops_its_threads() {
    let pool = PrepPool::new(3);
    let spec = PrepSpec::new(16, 16, ResizeMode::Letterbox, None);
    let (j, rx) = job(jpeg(20, 20), spec, false);
    pool.submit(j).unwrap();
    drop(pool); // joins: the queued job still completes or its reply is dropped
    let _ = rx.recv();
    let zero = PrepPool::new(0);
    assert_eq!(zero.threads(), 1, "at least one thread");
}
