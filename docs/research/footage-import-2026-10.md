# Footage import measurements (2026-10)

How long footage imports took, and what parallel extraction, hardware decoding and the multi-threaded analysis
changed, on an Apple M1 and on a box with an i5-8500 and a GTX 1070 Ti. How an import works and how to run one
is in [the footage import guide](../training/import.md).

- **Dates**: the source gives no measurement dates. The text entered the docs on 2026-10-22 (the M1 sample
  imports and the decode rate), 2026-10-23 (the M1 VideoToolbox and analysis measurements), 2026-11-18 (the
  GTX 1070 Ti box's parallel extraction) and 2026-11-19 (its SigLIP embedding numbers), by the commits that
  added it.
- **Version**: the source gives no program version. PyAV 18.1.0 (pinned in the `train-*` locks) where named
  below.
- **Hardware and method**: per section below.

## Sample imports on an M1 (debug build, MPS)

- **Hardware**: Apple M1, debug build, MPS.
- **Method**: one import per row; the source gives the sources, not the command lines.

| Import | Time | Result |
|---|---|---|
| one MEVA night IR clip (G639, 5 min, 1072x1920) | 3 min 40 s, of it the environment rebuild for the new lock (95 packages, 37 s from the uv cache) and the SigLIP 2 download (1.5 GB) | before the dedup window: 30 candidates, 1 unique (a static night scene) |
| three MEVA clips (G419 day, G423 lit night, G475 thermal; 15 min) | 71 s | 331 candidates, 68 unique, 24 frames: 12 day, 12 IR (SigLIP 2 k-center) |
| 40 LILA night camera-trap images (CDLA-Permissive-1.0), `--camera lila-cct` | 24 s | 40 candidates, 27 unique, 10 IR frames |
| a public-domain parking-lot camera video on Wikimedia Commons, `--url https://commons.wikimedia.org/wiki/File:...webm` (yt-dlp's Wikimedia extractor, 68 MB WebM) | 58 s | 133 candidates, 58 unique, 12 frames (10 day, 2 IR); the site's licence ("Public domain"), title and uploader in the provenance |

Decoding ran at about 1400 frames/s (PyAV with threads, the 5-minute 1072x1920 H.264 clip in 6.2 s).

The first row's result is from before the dedup window: a fixed camera's frames are near duplicates by dHash
whatever moves in them, so without the window a static night scene keeps one unique frame. The guide's
[Why it works this way](../training/import.md#why-it-works-this-way) explains the window.

## VideoToolbox against software decoding on an M1

- **Hardware**: Apple M1, PyAV 18.1.0 wheel, whose FFmpeg has `videotoolbox` only.
- **Input**: synthetic 40 s 1080p 15 fps clips at 4 Mbit/s with sensor-like noise.
- **Method**: the helper's whole run, wall time and CPU time.

VideoToolbox decodes the same frames and keeps the same candidates, but one clip takes longer and uses about a
third of the CPU:

| Clips | VideoToolbox (wall / CPU) | Software (wall / CPU) |
|---|---|---|
| one H.264 clip | 4.0 s wall / 1.8 s CPU | 1.1 s / 4.6 s |
| one HEVC clip | 3.8 s / 1.7 s | 1.7 s / 4.7 s |
| four H.264 clips at once (4 workers) | 4.0 s / 2.9 s | 2.6 s / 20 s |

So on Apple silicon `--hwaccel auto` decodes in software, the faster import. D3D11VA, CUDA and VAAPI are not
measured yet.

## Analysis on one thread and on seven, on an M1

- **Hardware**: Apple M1 (4 performance + 4 efficiency cores), release build.
- **Input**: 2 000 synthetic 1280x720 JPEGs, `--select dhash`, 200 frames.
- **Method**: stage times from `GET /v1/train`, 3 runs each.

| Threads | Analysis and selection | Whole job |
|---|---|---|
| one | 2.95-3.34 s | 5.0-5.4 s |
| seven | 0.65-0.66 s | 2.7 s |

Writing the 200 frames (an fsync per file) is 2.0 s of the whole job either way.

## Videos in parallel and embedding on a GTX 1070 Ti box

Videos in parallel (the source does not say which stage was timed):

- **Hardware**: i5-8500 with a GTX 1070 Ti, D3D11VA decoding, a game using the GPU meanwhile.
- **Input**: three Blue Iris clips of 0.5-2.7 GB on a second drive, 33 kept frames, the same bytes either way.

| Videos | Time (two runs) |
|---|---|
| one video after another | 81 and 80 s |
| three at once | 74 and 76 s |

The videos share the hardware decoder and the drive, so the gain there is small.

Embedding, on the same box (i5-8500, GTX 1070 Ti), 220 candidate frames: the SigLIP embedding step (`embed`),
which decodes and preprocesses the next batch on a thread while the GPU embeds the current one, took 5.5 s,
against 6.0 and 6.3 s before the next batch was prepared on a thread. The embeddings were identical to the
byte.
