//! The frames of a run: each image read and decoded with its scene ([`decode`]), one by one on the
//! inference thread ([`serial_frames`]) or ahead of it on the reader thread ([`read_frames`]), and
//! the time an iteration counts for either way ([`iteration_time`]).

use super::ms;
use crate::benchmark::images::{self, ImageSet};
use crate::image_stats::{ImageStats, Scene};
use anyhow::{Context, Result};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Frames decoded ahead of the one inferring: the hand-over channel's capacity is one less
/// (a rendezvous for 1: the helper holds the decoded frame until the inference thread takes it).
pub(super) const READ_AHEAD: usize = 1;

/// Where the timed loop's frames come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Source {
    /// Read and decoded on this thread: the throughput counts the decode, not the wait.
    Serial,
    /// Read and decoded ahead on the reader thread: the throughput counts the wait for it.
    Ahead,
}

/// `ms` milliseconds (0 for a negative or not finite value).
pub(super) fn ms_duration(ms: f64) -> Duration {
    Duration::try_from_secs_f64(ms.max(0.0) / 1e3).unwrap_or(Duration::ZERO)
}

/// One timed run's decoded frame, or why it did not decode (a frame source's `Err` = the image
/// could not be read).
pub(super) type Frame = Result<Decoded>;

/// A decoded frame (the set's transform applied), its decode time and its scene.
pub(super) struct Decoded {
    pub(super) img: crate::image::RgbImage,
    /// Decode and the frame's statistics, as the service's decode stage counts them, without
    /// reading the file or the transform (ms).
    pub(super) decode_ms: f64,
    /// The scene the service computes after decode ([`ImageStats::scene`]).
    pub(super) scene: Scene,
}

/// Decode `bytes` and take the frame's statistics, both timed as the service's decode stage
/// (`prep.rs`); the set's `transform` (not part of any stage time) is applied between them, so
/// the scene is that of the frame the set stands for (a NIR proxy's grayscale frame is `ir`).
pub(super) fn decode(bytes: &[u8], transform: Option<images::ImageTransform>) -> Result<Decoded> {
    let t = Instant::now();
    let mut img = crate::image::decode(bytes)?;
    let mut decode = t.elapsed();
    if let Some(tr) = transform {
        tr.apply(&mut img);
    }
    let t = Instant::now();
    let scene = ImageStats::compute(&img).scene();
    decode += t.elapsed();
    Ok(Decoded {
        img,
        decode_ms: ms(decode),
        scene,
    })
}

/// The scene [`decode`] computes for `bytes` (tests).
#[cfg(test)]
pub(in crate::benchmark) fn decode_scene(
    bytes: &[u8],
    transform: Option<images::ImageTransform>,
) -> Scene {
    decode(bytes, transform)
        .map(|d| d.scene)
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// The time one timed iteration counts toward the throughput: the wait for its frame plus the
/// served stages (B6: nothing the service does not do per request), and at least the frame's
/// decode. With read ahead the reader decodes the next frame during the untimed evaluation
/// too; without the floor a decode-bound run would look faster than the 1-frame pipeline is
/// (the service's steady state is max(decode, serve) per frame). Serially the loop passes the
/// decode as the wait ([`Source::Serial`]), so the floor never applies.
pub(in crate::benchmark) fn iteration_time(
    waited: Duration,
    served: Duration,
    decode_ms: f64,
) -> Duration {
    (waited + served).max(ms_duration(decode_ms))
}

/// The serial frame source: each image read once (cached across its runs), decoded per run
/// on the calling thread.
pub(super) fn serial_frames<'s>(
    all: &'s [(&ImageSet, &images::SetImage)],
    read_pause: Duration,
) -> impl FnMut(usize) -> Result<Frame> + 's {
    let mut cached: Option<(usize, std::borrow::Cow<'static, [u8]>)> = None;
    move |i| {
        let (set, img) = all.get(i).context("frame index out of range")?;
        let bytes = match cached.take() {
            Some((at, b)) if at == i => b,
            _ => {
                if !read_pause.is_zero() {
                    std::thread::sleep(read_pause);
                }
                img.bytes()?
            }
        };
        let frame = decode(&bytes, set.transform);
        cached = Some((i, bytes));
        Ok(frame)
    }
}

/// The read-ahead thread: every image read once, decoded `repeat` times (one frame per timed
/// run, in the timed loop's order) and handed over through `tx`. Stops at a cancel, after a
/// failed read or decode (sent first), and when the inference thread is gone (`send` fails).
pub(super) fn read_frames(
    all: &[(&ImageSet, &images::SetImage)],
    repeat: usize,
    cancel: Option<&AtomicBool>,
    tx: &crossbeam_channel::Sender<Result<Frame>>,
) {
    let cancelled = || cancel.is_some_and(|c| c.load(Ordering::Relaxed));
    for (set, img) in all {
        if cancelled() {
            return;
        }
        let bytes = match img.bytes() {
            Ok(b) => b,
            Err(e) => {
                let _ = tx.send(Err(e));
                return;
            }
        };
        for _ in 0..repeat {
            if cancelled() {
                return;
            }
            let frame = decode(&bytes, set.transform);
            let failed = frame.is_err();
            if tx.send(Ok(frame)).is_err() || failed {
                return;
            }
        }
    }
}
