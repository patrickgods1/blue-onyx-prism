//! Tests of the near-duplicate test ([`super`]) on synthetic scenes: noise, light and snow are
//! duplicates, a small object is not.

use super::*;
use crate::image::RgbImage;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    /// Near-Gaussian, σ = 1: the sum of four 16-bit uniforms of one draw.
    fn gauss(&mut self) -> f32 {
        let v = self.next();
        let s: f32 = (0..4)
            .map(|k| ((v >> (16 * k)) & 0xFFFF) as f32 / 65535.0 - 0.5)
            .sum();
        // Var of U(-0.5, 0.5) is 1/12, of the sum 1/3.
        s * 3f32.sqrt()
    }
}

/// A scene of `w` x `h`: a ramp, 60 rectangles of grey in `lo..hi` and an 8 px block texture.
fn make_scene(w: usize, h: usize, seed: u64, lo: f32, hi: f32) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut px: Vec<f32> = (0..w * h)
        .map(|i| lo + (hi - lo) * 0.3 * (i % w) as f32 / w as f32)
        .collect();
    for _ in 0..60 {
        let rw = ((0.05 + 0.2 * rng.unit()) * w as f32) as usize + 1;
        let rh = ((0.05 + 0.2 * rng.unit()) * h as f32) as usize + 1;
        let x0 = (rng.unit() * w as f32) as usize;
        let y0 = (rng.unit() * h as f32) as usize;
        let v = lo + (hi - lo) * rng.unit();
        for y in y0..(y0 + rh).min(h) {
            px[y * w + x0..y * w + (x0 + rw).min(w)].fill(v);
        }
    }
    for (i, p) in px.iter_mut().enumerate() {
        let (bx, by) = ((i % w) / 8, (i / w) / 8);
        let t = (bx.wrapping_mul(73_856_093) ^ by.wrapping_mul(19_349_663)) % 7;
        *p += t as f32 - 3.0;
    }
    px
}

/// `base` with per-pixel noise of `sigma`, rounded and clamped to u8.
fn render(base: &[f32], sigma: f32, seed: u64) -> Vec<u8> {
    let mut rng = Rng(seed);
    base.iter()
        .map(|v| (v + sigma * rng.gauss()).round().clamp(0.0, 255.0) as u8)
        .collect()
}

/// `px` with a `bw` x `bh` rectangle at `(x0, y0)` shifted by `delta`.
fn with_blob(
    px: &[f32],
    w: usize,
    (x0, y0, bw, bh): (usize, usize, usize, usize),
    delta: f32,
) -> Vec<f32> {
    let mut out = px.to_vec();
    for y in y0..y0 + bh {
        for x in x0..x0 + bw {
            out[y * w + x] += delta;
        }
    }
    out
}

fn thumb(px: &[u8], w: usize, h: usize) -> Thumb {
    Thumb::of_luma(px, w, h).unwrap()
}

const W: usize = 2688;
const H: usize = 1520;

#[test]
fn thumb_cells_are_exact_rounded_box_means() {
    // 256 x 144: every cell is 2 x 2 pixels.
    let (w, h) = (256, 144);
    let mut px = vec![0u8; w * h];
    px[0] = 1;
    px[1] = 2;
    px[w] = 2;
    px[w + 1] = 2; // mean 1.75 -> 2
    px[2] = 1; // cell (1, 0): mean 0.25 -> 0
    px[4] = 2; // cell (2, 0): mean 0.5 -> 1 (half up)
    let t = thumb(&px, w, h);
    assert_eq!((t.cols(), t.rows()), (128, 72));
    assert_eq!(&t.cells()[..3], &[2, 0, 1]);
    assert_eq!(Thumb::grid(1520, 2688), (72, 128));
    assert_eq!(BLUR_AREA as usize, BLUR_SIDE * BLUR_SIDE);
    let img = RgbImage {
        width: 4,
        height: 2,
        rgb: vec![200; 24],
    };
    assert!(
        Thumb::of_rgb(&img)
            .unwrap()
            .cells()
            .iter()
            .all(|&v| v == 200)
    );
}

#[test]
fn detail_of_a_flat_or_linear_grid_is_zero_inside() {
    let flat = Thumb::from_cells(128, 72, vec![90; 128 * 72]).unwrap();
    assert!(flat.detail81().iter().all(|&d| d == 0));
    let ramp: Vec<u8> = (0..128 * 72).map(|i| (i % 128) as u8).collect();
    let d = Thumb::from_cells(128, 72, ramp).unwrap().detail81();
    // Interior columns: the window mean equals the centre on a linear ramp.
    assert!((0..72).all(|y| (4..124).all(|x| d[y * 128 + x] == 0)));
    // Clamped edge: column 0 sees 0 four extra times: 81 * 0 - 9 * (0*5 + 1 + 2 + 3 + 4).
    assert_eq!(d[0], -90);
    assert!(Thumb::from_cells(2, 2, vec![0; 3]).is_none());
}

#[test]
fn robust_sigma_reads_the_mad() {
    // -2, -1, 0, 1, 2 equally often and a few outliers: median 0, MAD 1 -> σ 1.4826.
    let mut r: Vec<f32> = (0..1000).map(|i| (i % 5) as f32 - 2.0).collect();
    r.extend([500.0, -300.0, 90.0]);
    let s = robust_sigma(&r);
    assert!((s - MAD_TO_SIGMA).abs() < 1e-4, "{s}");
    assert_eq!(robust_sigma(&[0.0; 50]), SIGMA_FLOOR);
    assert_eq!(robust_sigma(&[]), SIGMA_FLOOR);
    // Gaussian noise of σ 3: within 5%.
    let mut rng = Rng(7);
    let g: Vec<f32> = (0..9216).map(|_| 3.0 * rng.gauss()).collect();
    let s = robust_sigma(&g);
    assert!((s - 3.0).abs() < 0.15, "{s}");
}

#[test]
fn static_scene_with_noise_is_a_duplicate() {
    for (scene, lo, hi, noise) in [(Scene::Day, 60.0, 200.0, 4.0), (Scene::Ir, 30.0, 70.0, 6.0)] {
        let base = make_scene(W, H, 1, lo, hi);
        let a = thumb(&render(&base, noise, 10), W, H);
        let b = thumb(&render(&base, noise, 11), W, H);
        let v = verdict(&b, &a, scene, None);
        assert!(!v.different, "{scene}: {v:?}");
        assert!(is_duplicate(&b, [&a], scene, None));
    }
}

#[test]
fn a_global_gain_or_offset_is_a_duplicate() {
    let base = make_scene(W, H, 2, 50.0, 160.0);
    let a = thumb(&render(&base, 3.0, 20), W, H);
    for (gain, offset) in [(1.25, 12.0), (0.8, -5.0), (1.0, 30.0)] {
        let changed: Vec<f32> = base.iter().map(|v| v * gain + offset).collect();
        let b = thumb(&render(&changed, 3.0, 21), W, H);
        let r = Residual::of(&b, &a).unwrap();
        assert!((r.gain - gain).abs() < 0.03, "gain {} for {gain}", r.gain);
        for scene in [Scene::Day, Scene::Night] {
            let v = r.verdict(scene, None, &Params::default());
            assert!(!v.different, "{gain} {offset} {scene}: {v:?}");
        }
    }
}

#[test]
fn a_30px_blob_is_different_at_night_and_by_day() {
    // Positions: inside one cell column, straddling four cells, at the frame's edge.
    let spots = [
        (1000, 700),
        (1013, 728),
        (0, 0),
        (W - 30, H - 30),
        (2100, 300),
    ];
    for (scene, lo, hi, noise, delta) in [
        (Scene::Ir, 40.0, 70.0, 4.0, 30.0),
        (Scene::Ir, 40.0, 70.0, 4.0, -30.0),
        (Scene::Night, 40.0, 70.0, 4.0, 30.0),
        (Scene::Day, 60.0, 200.0, 4.0, 40.0),
        (Scene::Day, 60.0, 200.0, 4.0, -40.0),
    ] {
        let base = make_scene(W, H, 3, lo, hi);
        let a = thumb(&render(&base, noise, 30), W, H);
        for (k, &(x, y)) in spots.iter().enumerate() {
            let b = thumb(
                &render(
                    &with_blob(&base, W, (x, y, 30, 30), delta),
                    noise,
                    31 + k as u64,
                ),
                W,
                H,
            );
            let v = verdict(&b, &a, scene, None);
            assert!(v.different, "{scene} {delta} at {x},{y}: {v:?}");
            assert!(!is_duplicate(&b, [&a], scene, None));
        }
    }
}

/// Snow: a 5 x 5 flake of `+amp` inside every third cell each way (no two flakes touch).
fn snow(base: &[f32], amp: f32, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut out = base.to_vec();
    let xs = dhash::cell_edges(W, 128);
    let ys = dhash::cell_edges(H, 72);
    for &(y0, _) in ys.iter().step_by(3) {
        for &(x0, _) in xs.iter().step_by(3) {
            let fx = x0 + 3 + (rng.unit() * 11.0) as usize;
            let fy = y0 + 3 + (rng.unit() * 11.0) as usize;
            let a = amp * (0.7 + 0.6 * rng.unit());
            for y in fy..fy + 5 {
                for x in fx..fx + 5 {
                    out[y * W + x] += a;
                }
            }
        }
    }
    out
}

#[test]
fn scattered_speckles_are_a_duplicate_but_a_person_in_them_is_not() {
    let base = make_scene(W, H, 4, 40.0, 70.0);
    let a = thumb(&render(&base, 3.0, 40), W, H);
    let snowy = snow(&base, 110.0, 41);
    let b = thumb(&render(&snowy, 3.0, 42), W, H);
    let v = verdict(&b, &a, Scene::Ir, None);
    assert!(v.weather && !v.different, "{v:?}");
    assert!(v.changed_cells as f32 > WEATHER_SHARE * 9216.0, "{v:?}");
    // A 60 x 100 person in the snow: a group of 4+ cells.
    let person = with_blob(&snowy, W, (1500, 900, 60, 100), 35.0);
    let c = thumb(&render(&person, 3.0, 43), W, H);
    let v = verdict(&c, &a, Scene::Ir, None);
    assert!(v.different && v.largest_blob >= WEATHER_COMPONENT, "{v:?}");
}

#[test]
fn a_headlight_wash_is_a_duplicate() {
    for scene in [Scene::Ir, Scene::Day] {
        let base = make_scene(W, H, 5, 40.0, 110.0);
        let a = thumb(&render(&base, 3.0, 50), W, H);
        let washed: Vec<f32> = base
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let x = (i % W) as f32 / W as f32;
                v + 50.0 * x + 40.0 * (-((x - 0.6) / 0.15).powi(2)).exp()
            })
            .collect();
        let b = thumb(&render(&washed, 3.0, 51), W, H);
        let v = verdict(&b, &a, scene, None);
        assert!(!v.different, "{scene}: {v:?}");
    }
}

#[test]
fn a_camera_shift_is_different() {
    let base = make_scene(W + 40, H + 20, 6, 50.0, 180.0);
    let crop = |dx: usize, dy: usize| -> Vec<f32> {
        (0..W * H)
            .map(|i| base[(i / W + dy) * (W + 40) + i % W + dx])
            .collect()
    };
    let a = thumb(&render(&crop(0, 0), 3.0, 60), W, H);
    let b = thumb(&render(&crop(16, 8), 3.0, 61), W, H);
    let v = verdict(&b, &a, Scene::Day, None);
    assert!(v.different && v.largest_blob > 20, "{v:?}");
}

#[test]
fn verdicts_are_deterministic() {
    let base = make_scene(W, H, 7, 40.0, 90.0);
    let pa = render(&base, 4.0, 70);
    let pb = render(&with_blob(&base, W, (600, 400, 30, 30), 25.0), 4.0, 71);
    let runs: Vec<(Thumb, Thumb, Residual, Verdict)> = (0..2)
        .map(|_| {
            let (a, b) = (thumb(&pa, W, H), thumb(&pb, W, H));
            let r = Residual::of(&b, &a).unwrap();
            let v = verdict(&b, &a, Scene::Ir, None);
            (a, b, r, v)
        })
        .collect();
    assert_eq!(runs[0], runs[1]);
}

#[test]
fn edge_sizes_work() {
    for (w, h) in [
        (1, 1),
        (2, 3),
        (9, 8),
        (127, 71),
        (129, 73),
        (1001, 777),
        (1920, 1080),
        (1520, 2688),
    ] {
        let base = make_scene(w, h, 8, 60.0, 160.0);
        let a = thumb(&render(&base, 2.0, 80), w, h);
        assert_eq!((a.cols(), a.rows()), Thumb::grid(w, h), "{w}x{h}");
        assert_eq!(a.cells().len(), a.cols() * a.rows());
        let v = verdict(&a, &a, Scene::Day, None);
        assert!(!v.different && v.changed_cells == 0, "{w}x{h}: {v:?}");
        if w >= 1000 {
            let b = thumb(&render(&base, 2.0, 81), w, h);
            assert!(!verdict(&b, &a, Scene::Day, None).different, "{w}x{h}");
            let blob = with_blob(&base, w, (w / 2, h / 3, 30, 30), 45.0);
            let c = thumb(&render(&blob, 2.0, 82), w, h);
            assert!(verdict(&c, &a, Scene::Day, None).different, "{w}x{h}");
        }
    }
    assert!(Thumb::of_luma(&[], 0, 0).is_none());
    assert!(Thumb::of_luma(&[1, 2], 2, 2).is_none());
    // Another grid never matches.
    let land = Thumb::from_cells(128, 72, vec![9; 9216]).unwrap();
    let port = Thumb::from_cells(72, 128, vec![9; 9216]).unwrap();
    assert_eq!(verdict(&land, &port, Scene::Day, None), Verdict::MISMATCH);
    assert!(!is_duplicate(&land, [&port], Scene::Day, None));
}

#[test]
fn duplicate_of_stops_at_the_first_matching_reference() {
    let base = make_scene(W, H, 9, 40.0, 90.0);
    let plain = thumb(&render(&base, 3.0, 90), W, H);
    let with = thumb(
        &render(&with_blob(&base, W, (800, 800, 40, 40), 30.0), 3.0, 91),
        W,
        H,
    );
    let new = thumb(&render(&base, 3.0, 92), W, H);
    let p = Params::default();
    assert_eq!(
        duplicate_of(&new, [&with, &plain, &plain], Scene::Ir, None, &p),
        Some(1)
    );
    assert_eq!(duplicate_of(&new, [&with], Scene::Ir, None, &p), None);
    assert_eq!(
        duplicate_of(&new, std::iter::empty(), Scene::Ir, None, &p),
        None
    );
}

#[test]
fn the_noise_map_raises_the_bar_where_cells_are_noisy() {
    let base = make_scene(W, H, 10, 40.0, 90.0);
    let a = thumb(&render(&base, 3.0, 100), W, H);
    let b = thumb(
        &render(&with_blob(&base, W, (1000, 600, 30, 30), 20.0), 3.0, 101),
        W,
        H,
    );
    let r = Residual::of(&b, &a).unwrap();
    assert!(r.verdict(Scene::Ir, None, &Params::default()).different);
    // A camera whose cells there flicker by about 20 levels: no longer a change.
    let mut map = NoiseMap::for_thumb(&a);
    let mut loud = r.clone();
    loud.r.iter_mut().for_each(|v| *v = 64.0);
    for _ in 0..40 {
        assert!(update_noise(&mut map, &loud));
    }
    assert_eq!(map.updates(), 40);
    let s = map.sigma_at(0).unwrap();
    let expected = 64.0 * (1.0 - (1.0 - NOISE_ALPHA).powi(40)) * MEAN_ABS_TO_SIGMA;
    assert!((s - expected).abs() < 1e-3, "{s} vs {expected}");
    assert!(
        !r.verdict(Scene::Ir, Some(&map), &Params::default())
            .different
    );
    // One update from zero: NOISE_ALPHA of |R|.
    let mut one = NoiseMap::for_thumb(&a);
    update_noise(&mut one, &loud);
    assert!((one.sigma_at(5).unwrap() - 4.0 * MEAN_ABS_TO_SIGMA).abs() < 1e-5);
    // A map of another grid is not used, nor updated.
    let mut other = NoiseMap::new(72, 128);
    assert!(!update_noise(&mut other, &r));
    assert!(
        r.verdict(Scene::Ir, Some(&other), &Params::default())
            .different
    );
}

#[test]
fn box_mean_clamps_edges() {
    let v: Vec<f32> = (0..12).map(|i| (i % 4) as f32).collect(); // 4 x 3, rows 0 1 2 3
    let m = box_mean(&v, 4, 3, 1);
    // Column 0 sees 0, 0, 1; column 3 sees 2, 3, 3.
    assert!(
        (m[0] - 1.0 / 3.0).abs() < 1e-6 && (m[3] - 8.0 / 3.0).abs() < 1e-6,
        "{m:?}"
    );
    assert!((m[5] - 1.0).abs() < 1e-6);
    assert_eq!(box_mean(&[1.0; 3], 2, 2, 1), vec![0.0; 3]);
}

#[test]
fn texture_masking_hides_changes_in_texture_only() {
    // Left half flat, right half a strong 2-cell checkerboard texture.
    let mut base = make_scene(W, H, 12, 60.0, 70.0);
    for (i, v) in base.iter_mut().enumerate() {
        let (x, y) = (i % W, i / W);
        if x >= W / 2 && ((x / 42) + (y / 42)) % 2 == 0 {
            *v += 120.0;
        }
    }
    let a = thumb(&render(&base, 3.0, 120), W, H);
    let masked = Params {
        texture_beta: 1.0,
        ..Params::default()
    };
    for (x, flat) in [(600, true), (2000, false)] {
        let b = thumb(
            &render(&with_blob(&base, W, (x, 700, 30, 30), 25.0), 3.0, 121),
            W,
            H,
        );
        let r = Residual::of(&b, &a).unwrap();
        assert!(
            r.verdict(Scene::Ir, None, &Params::default()).different,
            "{x}"
        );
        assert_eq!(r.verdict(Scene::Ir, None, &masked).different, flat, "{x}");
    }
}

/// On a scene with almost no detail, an object only the reference holds dominates the gain
/// fit; the gain range keeps it from fitting to 0 and hiding the object that left.
#[test]
fn an_object_that_left_a_plain_scene_is_different() {
    let (w, h) = (640, 360);
    let ramp: Vec<f32> = (0..w * h)
        .map(|i| 40.0 + 150.0 * (i % w) as f32 / w as f32)
        .collect();
    let plain = thumb(&render(&ramp, 0.0, 0), w, h);
    let blob = thumb(
        &render(&with_blob(&ramp, w, (300, 150, 24, 24), 70.0), 0.0, 0),
        w,
        h,
    );
    for p in [Params::default(), Params::COLLECTOR] {
        assert!(
            verdict_with(&plain, &blob, Scene::Day, None, &p).different,
            "left"
        );
        assert!(
            verdict_with(&blob, &plain, Scene::Day, None, &p).different,
            "came"
        );
    }
    let r = Residual::of(&plain, &blob).unwrap();
    assert!(r.gain >= MIN_GAIN, "{}", r.gain);
}

/// The 30 x 30 px object grid of the collector's parameters: (name, scene, lo, hi, delta,
/// coarse texture). The coarse texture is an 80 px checker of ±20 grey levels over the scene.
const GRID_CASES: [(&str, Scene, f32, f32, f32, bool); 4] = [
    ("IR 40-70 +30", Scene::Ir, 40.0, 70.0, 30.0, false),
    ("IR 20-120 +40", Scene::Ir, 20.0, 120.0, 40.0, false),
    ("day 60-200 +40", Scene::Day, 60.0, 200.0, 40.0, false),
    (
        "day 60-200, 80 px texture, +40",
        Scene::Day,
        60.0,
        200.0,
        40.0,
        true,
    ),
];
/// Positions per case.
const GRID_POSITIONS: usize = 40;

/// How many of [`GRID_POSITIONS`] 30 x 30 px objects of `delta` on a 2688 x 1520 scene the
/// block test at each of `params` calls different both when the object appears and when it
/// leaves, per [`GRID_CASES`] entry (fixed seeds; the two frames have independent noise of 4
/// grey levels).
fn grid_hits(params: &[Params]) -> Vec<Vec<usize>> {
    let mut out = vec![vec![0; GRID_CASES.len()]; params.len()];
    for (c, &(_, scene, lo, hi, delta, coarse)) in GRID_CASES.iter().enumerate() {
        let mut base = make_scene(W, H, 100 + c as u64, lo, hi);
        if coarse {
            for (i, v) in base.iter_mut().enumerate() {
                let (x, y) = (i % W, i / W);
                *v += if ((x / 80) + (y / 80)) % 2 == 0 {
                    20.0
                } else {
                    -20.0
                };
            }
        }
        let a = thumb(&render(&base, 4.0, 200 + c as u64), W, H);
        let mut left = Probe::new(&a);
        let mut b = render(&base, 4.0, 300 + c as u64);
        for k in 0..GRID_POSITIONS {
            let x = 150 + (k % 8) * 300 + (k * 37) % 21;
            let y = 120 + (k / 8) * 280 + (k * 53) % 21;
            let saved: Vec<u8> = (y..y + 30)
                .flat_map(|r| b[r * W + x..r * W + x + 30].to_vec())
                .collect();
            for r in y..y + 30 {
                for v in &mut b[r * W + x..r * W + x + 30] {
                    *v = (f32::from(*v) + delta).round().clamp(0.0, 255.0) as u8;
                }
            }
            let tb = thumb(&b, W, H);
            let mut appeared = Probe::new(&tb);
            for (pi, p) in params.iter().enumerate() {
                // Seen both when it appears and when it leaves (the reference holds it).
                if appeared.verdict(&a, scene, None, p).different
                    && left.verdict(&tb, scene, None, p).different
                {
                    out[pi][c] += 1;
                }
            }
            for (j, r) in (y..y + 30).enumerate() {
                b[r * W + x..r * W + x + 30].copy_from_slice(&saved[j * 30..j * 30 + 30]);
            }
        }
    }
    out
}

/// The collector's parameters ([`Params::COLLECTOR`]) still see a 30 x 30 px object on
/// textured backgrounds: at least 38 of 40 positions in every case.
#[test]
fn the_collector_parameters_see_a_30px_object_in_every_case() {
    let hits = grid_hits(&[Params::COLLECTOR]);
    for (c, case) in GRID_CASES.iter().enumerate() {
        assert!(hits[0][c] >= 38, "{}: {}/40", case.0, hits[0][c]);
    }
}

/// The grid for candidate parameters (a measurement: prints; needs `BOP_BLOCKDIFF_GRID=1`).
#[test]
#[ignore = "a measurement: set BOP_BLOCKDIFF_GRID"]
fn measure_grid_of_candidate_parameters() {
    assert!(
        std::env::var_os("BOP_BLOCKDIFF_GRID").is_some(),
        "set BOP_BLOCKDIFF_GRID=1 to run it"
    );
    let mut cands = Vec::new();
    for beta in [0.0, 0.25, 0.5, 1.0] {
        for minc in [2, 3] {
            cands.push(Params {
                texture_beta: beta,
                min_component: minc,
                ..Params::COLLECTOR
            });
        }
    }
    let hits = grid_hits(&cands);
    for (p, h) in cands.iter().zip(&hits) {
        eprintln!(
            "beta {} min_component {}: {:?} of {GRID_POSITIONS}",
            p.texture_beta, p.min_component, h
        );
    }
}

#[test]
fn an_encoded_jpeg_thumbs_like_its_pixels() {
    let (w, h) = (320usize, 180usize);
    let base = make_scene(w, h, 11, 40.0, 200.0);
    let px = render(&base, 0.0, 0);
    let img = RgbImage {
        width: w as u32,
        height: h as u32,
        rgb: px.iter().flat_map(|&v| [v, v, v]).collect(),
    };
    let jpeg = crate::image::encode_jpeg(&img, 95).unwrap();
    let (t, tw, th) = Thumb::of_encoded(&jpeg).unwrap();
    assert_eq!((tw, th), (320, 180));
    let direct = thumb(&px, w, h);
    let worst = t
        .cells()
        .iter()
        .zip(direct.cells())
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap();
    assert!(worst <= 3, "{worst}");
    assert!(!verdict(&t, &direct, Scene::Day, None).different);
    assert!(Thumb::of_encoded(b"nope").is_err());
}
