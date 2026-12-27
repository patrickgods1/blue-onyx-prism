# Footage import

How to put frames from other sources into the dataset: your own videos, Blue Iris clip and alert folders, a
video URL, or the pinned public clips. The import picks a varied set of frames, writes them in the collector's
layout and queues them for review. For anyone who wants training frames beyond what the collector saves.

## Quick path

1. Pick a source and paste its path (or URL) on the Train area's **Import** tab ([Sources](#sources)).
2. Read the preview line under the path field: how many videos, cameras and images the import would read
   ([Preview and the candidate budget](#preview-and-the-candidate-budget)).
3. Confirm the licence, set *Frames to keep* and start the import. It checks free disk space first
   ([Disk space](#disk-space)).
4. Optionally tick the auto-label box so the new frames get proposed boxes right after the import
   ([Auto-label after import](#auto-label-after-import)).
5. Review the frames on the Review tab ([Review](review.md)).

On the command line the same import is `blue-onyx-prism train import`; every option is in
[the command reference](../reference/cli.md#blue-onyx-prism-train-import).

## Where the frames go

`blue-onyx-prism train import` and the **Import** tab put frames from other sources into the dataset folder
(`collect.dir`), in the collector's layout. There they show on the Collect tab (*Imported footage*) and on the
Review tab (they are queued for review), like collected frames.

The import is refused before any work when that folder's drive is not connected, and never creates it in the
drive's place ([Disk](collect.md#disk)). The page creates a new folder only when the folder above it exists. The
command line creates no dataset folder while one you chose (`collect.dir` or `collect.review_dir`) is not there:
connect its drive, or create the import's folder yourself if it is new. It still imports into a folder that
exists.

To write them to another folder instead, use `--out-dir <dir>` (the page's *Save frames to*, with a native
folder picker):

- The folder gets the same layout, with its own `imports.jsonl` and review queue.
- On the command line a new folder is created when the folder it is in exists (create the upper folders yourself
  first) and no folder you chose is missing (above). The page never creates one: choose a folder that exists.
- The page refuses a folder inside the data root's `auth`, `tools`, `openvino` or `onnxruntime`.
- The Collect tab shows only `collect.dir`. To review the frames, choose the folder on the Review tab
  (*Folder under review*, `collect.review_dir`).
- The page accepts a browsable folder or one picked in the native dialog, like the source path.

## Sources

| Source | How | Licence |
|---|---|---|
| A video (`.mp4`, `.mkv`, `.avi`, `.mov`), an image, or a folder of them | `--path`; the page's *Browse...* lists folders and videos (`GET /v1/fs/browse?kind=video`). Folders are walked 6 levels deep, up to 20 000 files. | You confirm it (`--confirm-license`; default text "own footage") |
| Blue Iris clip and alert folders | The same `--path`: `Cam.20240315_083012.mp4` clips and `Cam.20240315_083012.123456.jpg` alert snapshots. The camera folder and the recording time come from the file name (wall time, read in the configured `timezone`). `.bvr` clips cannot be read (Blue Iris's own format): they are counted, and the report says to export them to MP4 in Blue Iris. | You confirm it |
| A video URL | `--url`, downloaded with yt-dlp (pinned in the environment). See the rules below the table. | `--license` (required) and `--confirm-license` |
| Pinned open footage | `--dataset meva-sample`: six five-minute MEVA clips (Kitware / IARPA, mevadata.org, **CC BY 4.0**; fixed outdoor cameras: a night IR camera, two thermal cameras, a lit night camera, two day cameras; 307 MB), SHA-256 pinned, downloaded by the download manager into `<data root>/train-data/meva-sample`. Frames carry the attribution. | Pinned (CC BY 4.0) |

A video URL is downloaded under these rules:

- Loopback, private and other internal addresses are refused: by name, after resolving it, and again for
  every connection of the download, so a redirect, a playlist segment or a changed DNS answer cannot lead
  there. For a video on your own network, copy it to this machine and import the file.
- Behind a proxy (`HTTP_PROXY` and the like, or the system's setting) only the connection to the proxy is
  made here. The proxy may be on your network; which sites it reaches is for the proxy to limit.
- No user name or password in the URL (`https://name:password@...`): download such a video yourself.
- The query of the URL (everything after `?`, where signatures and tokens are) is used for the download but
  not shown or stored: titles, logs, `imports.jsonl` and the provenance have the URL without it. The video ID
  of YouTube, Facebook and Dailymotion links stays. For a site yt-dlp knows, the provenance also keeps
  the site's name, the video's ID and the page URL as the site reports it, because the licence belongs to
  that page. For a player on any other page it keeps only what the URL without its query shows. A token
  in the path of a URL is not recognised, nor is a very short value of the query once a site repeats it in a
  message, and a URL typed after `--url` is in your shell's history.
- No playlists and no live streams.
- A video-only format up to 1080 p, so no streams have to be merged; at most 2 GB.
- yt-dlp downloads it alone: plugins are not loaded and no other program is started, also when ffmpeg or a
  JavaScript runtime is installed. Formats that need one (RTMP, some encrypted streams) are passed over for
  the next best; when there is no other, the import fails.
- What the site reports (title, uploader, page URL, licence) goes into the provenance next to your
  confirmation. A site licence that differs from yours is a warning.

**Our own pictures are never read.** They are in use already: a second copy could be used for training
and for testing. When the folder you import holds one of these (a whole drive, for example), it is left out, and an
import of one of them, or of something in it, is refused:

- the dataset folder and the training folder;
- the `day`, `night` and `ir` folders of the folder under review and of the folder in *Save frames to*. Clips
  beside them are read, so you can save the frames into the folder that holds the clips.

To add an image you put into the dataset folder yourself, copy it to a folder outside it and import that.

**A video comes in once.** An import skips a video that an earlier import into the same folder brought in, also
under another name, date or camera. Its frames could otherwise be used for training and for testing, and the test
result would look better than it is. Of copies in one import it reads one: the first whose name gives the
recording time, else the first. The job's log and result name the skipped videos and the date of the import they
came in with. An import that finds nothing else is done, with 0 frames, and names the videos it could not read.
How a video is recognised:

- by its size and the SHA-256 of its first and last MiB, before anything is extracted. A video URL is downloaded
  first. One from YouTube, Vimeo, Dailymotion, Rumble, Instagram, TikTok, X (Twitter), Reddit or a Twitch
  recording is also recognised by the site's own ID, even when the site now sends another file of it. For every
  other site only the file counts;
- only when all frames the earlier import kept of it came in, and at least one is still in the folder. A video
  whose import failed, was cancelled or lost a frame at full resolution can be imported again. For a video file,
  the frames that are there already are not written twice, as long as its camera and recording time are the same.

**Before you repeat a stopped import of a URL, delete the frames it left.** A URL has no recording time, so its
frames get the time of the import. A second import would write all of them again, maybe on another day. The message
of the stopped import names the files (`_imp-<id>-` in their names). The same holds for a URL import that lost a
frame at full resolution. Its result does not name the files: `<id>` is the last part of the import's `id` in
`imports.jsonl`.

Not recognised: videos imported before 0.3.1, a re-encoded or cut copy, and pictures (those have
[a check of their own](#frame-names-and-times)). A video that cannot be read for the comparison is imported as
usual.

To import a skipped video again, for example to keep more frames of it, first delete the frames it left:

1. Take the folders and the names from the message (`_imp-<id>-<from>` to `_imp-<id>-<to>`). The job's log has them
   for every skipped video, the summary for the first.
2. Delete those files in your file manager, the `.jpg` and the `.json` of each frame, and its `.labels.json` if it
   has one. When only the `.jpg` is gone, the video comes in, but its frames at the same time and camera still count
   as imported before.
3. Import the video.

What you marked on those frames goes with them. Frames that [retention](#retention) removed count as deleted too.

The full MEVA corpus (328 h, 516 GB, `s3://mevadata-public-01/drops-123-r13/`) is not pinned; more clips can
be added to the catalog the same way as the sample.

**Refused**: URLs of sites that list unsecured or private cameras without their owners' consent (Insecam and
the like: `insecam.*`, `opentopia.com`, `shodan.io`, ... `training::import::source::DENYLIST`, subdomains
included), whatever licence is claimed, and anything but `http://` / `https://`. For a camera's `rtsp://`
stream, record a clip and import the file. Scraping of cameras is not supported.

## Preview and the candidate budget

An import reads at most 20 000 candidate frames (`MAX_CANDIDATES_TOTAL`). Before anything is extracted,
`select::budget` shares them fairly:

1. The cameras of the videos (from the file names, or `--camera`) and the images (one more group) get equal
   shares, water-filled: a group that cannot use its share leaves the rest to the others.
2. A camera's share is split equally by its videos, each at most `--max-candidates` (1500) and at least 1.
   Each video's share is its `--max-frames` (the option the import passes to `import_footage.py extract`).
3. Images over their share are an even spread (stride-sampled, not cut from the end).
4. With more videos than the budget has frames, a camera reads one frame of an even spread of its videos, and
   the report warns.

For example, 200 clips of four cameras plus 5 000 alert snapshots read 80 frames per clip and 4 000 snapshots,
rather than the first clips by name taking everything and the snapshots none. The final cut to 20 000 stays as
a guard only.

The Import tab shows a preview line under the path field (debounced, also after *Browse...* fills it), e.g.
"12 videos from 4 cameras, 240 images (3.1 GB); 2 .bvr skipped; up to 1,500 frames per video".
*Candidates per video* in the page's Sampling options is `--max-candidates`.

The line comes from `GET /v1/import/preview?path=<p>[&camera=<c>][&max_candidates=<n>][&out_dir=<d>]`
(admin, the same path check as the import, so natively picked folders work). It answers what an import would read:

- the video and image counts, videos per camera, and the total size;
- the videos skipped because they are in the folder already (`out_dir`: *Save frames to*, else the dataset
  folder) or twice in the path; no other number counts them;
- the `.bvr` and other files skipped, and whether the listing was cut at 20 000 files;
- how many files and folders could not be read (what they hold is not imported);
- the largest and smallest per-video share, skipped videos and images used;
- the warnings and one `summary` line.

## Parallel extraction and hardware decoding

### Parallel extraction

Videos are extracted `--workers` at a time: default 0 = half the physical cores, 1 to 4; at most 16; never
more than the videos. Each is one `import_footage.py extract` process, on scoped threads.

- **Progress.** The workers send their output lines and results to the job thread, which alone reports
  progress ("videos 3/12 done; reading a.mp4, b.mp4").
- **Order.** The results are put back in video order before the dedup (which keeps the first of near
  duplicates), so the outcome does not depend on which video finished first.
- **Failures.** A video that fails is a warning (`<file>: not read (...)`).
- **Cancel.** A cancel stops every worker: the running helpers are killed, and no further video starts.
- **Full-resolution pass.** The pass over the kept frames (`import_footage.py frames`, see
  [Disk space](#disk-space)) runs the same way, as many videos at a time. Its frames, warnings and progress
  ("full resolution: 40 of 120 frames") come back in video order too, and its log lines carry the video's
  name.
- **Embedding.** The SigLIP embedding step (`embed`) decodes and preprocesses the next batch on a thread while
  the GPU embeds the current one.
- **Priority.** The helpers run below normal priority, like every training-environment helper
  ([System load](train.md#system-load-during-training)).

On the measured box the videos share the hardware decoder and the drive, so the gain was small
([Measured](#measured)).

### Hardware decoding

`--hwaccel auto` (default) decodes on the platform's hardware decoder when PyAV's FFmpeg has it
(`av.codec.hwaccel.hwdevices_available()`):

| Platform | Decoder `auto` tries |
|---|---|
| Windows | D3D11VA |
| Linux | CUDA, then VAAPI |
| macOS | none: decodes in software (see [Why it works this way](#why-it-works-this-way)) |

`--hwaccel off` decodes in software.

How a hardware decode runs and falls back:

- It is opened with `HWAccel(device_type=..., allow_software_fallback=True)` (PyAV, pinned in the
  `train-*` locks). A stream the hardware decoder cannot take is decoded in software by PyAV itself.
- A decoder that cannot open the video makes it try the next one of the platform's list, then software.
- A hardware decode error decodes the video again in software from the start (no seek; frames already passed
  are skipped by time, or by count when frames carry none) and sends a `decoder` event.
- The filter graph's buffer takes the first decoded frame's size and pixel format. A hardware context reports
  the device's format; the frames arrive downloaded, e.g. `nv12`. A frame that differs is converted to it.
- The `start` event names the decoder (`hw:d3d11va`, `hw:cuda`, ... or `sw`), shown per video in the job's log
  with its candidate count. The self-check lists the hardware decoders this FFmpeg has.

`done` reports `capped` only when the video had more to give than its share: a further frame passed the filter
within 12 s of video after the quota, or decoding stopped there with frames left.

### Analysis on all cores

The analysis (decode, dHash, scene of every candidate) runs on all physical cores but one: work-stealing by
index, results by index, so the order and the result are the same as on one thread.

## Disk space

An import writes in two passes, so its work folder stays small:

1. **Candidates.** It first writes candidate frames into its work folder (`<training dir>/imports/<id>`).
   These are JPEGs at most 640 px on the long side, which is all the dedup, scene stats and SigLIP selection
   need. Each one records its time and frame index in the video.
2. **Full resolution.** Only the kept frames are then extracted again from the video at full resolution and
   written to the dataset folder.

The stored frames are the same as with a single full-resolution pass (byte-identical in a PyAV check), while
the work folder is about 5-6x smaller for 1080p footage (much more for 4K). Image folders are read in place.

### Space check

The import estimates the space it needs (`import/disk.rs`) three times: before it is queued, after the
downloads, and again before the full-resolution pass.

- **Estimate.** About 190 kB per 1080p candidate, plus about 0.5 byte per pixel for each kept frame, in both
  the work folder and the dataset. The two add up when they share a volume.
- **Margin.** It refuses to start unless each volume keeps 5 % of its size free (at least 1 GiB, at most
  5 GiB). The message says what to lower (Candidates per video, the sampling rate, Frames to keep) or where to
  move `training.dir` / Save frames to.
- **While it runs.** It stops the helpers once free space falls below half that margin. A full disk (ENOSPC
  from Rust or the helper) ends the import with the same advice.

When an import stops for space, in both cases (the helpers stopped below half the margin, or a full disk):

- The work folder is removed (unless keep work; one that cannot be removed is left to the next storage sweep).
- Frames already written to the dataset stay complete and are queued for review.

If a source video is gone, or one of its kept frames cannot be found again, that frame is skipped with a
warning; a downscaled candidate is never written to the dataset. An image that is gone or cannot be read when
it is written is left out too, and the summary counts it. The import fails if the imported folder itself went,
or if no frame could be written and none was imported before. On Linux a mount point stays behind as an empty
folder when its drive is unmounted. If you import the mount point itself, that does not count as gone: choose
a folder on the drive.

A Cancel while the frames are written keeps those already in the dataset. They are queued for review, and the
summary says how many there are.

If the frames cannot be put in the review queue, they stay in the dataset and the import says so. Find them
with the frame filters on the Review tab. Importing the same files again does not queue them, because they
count as imported before.

## Frame selection

An import keeps up to *Frames to keep* frames out of the candidates, in five steps:

1. **Extraction** (`scripts/import_footage.py extract`, PyAV): FFmpeg's `select` filter keeps
   - the first frame,
   - a frame whose scene-change score is above `--scene` (default 0.01), at most `--max-fps` (1) times a
     second,
   - and one frame every `--every` seconds anyway (10),

   at most the video's share of the budget ([above](#preview-and-the-candidate-budget); at most
   `--max-candidates`, 1500). The filter is
   `if(isnan(prev_selected_t),1,gt(scene,0.01)*gte(t-prev_selected_t,1)+gte(t-prev_selected_t,10))`.
2. **Analysis** (Rust, all cores but one): every candidate is decoded once for its dHash (the collector's) and
   its scene (`day | night | ir`, `image_stats`).
3. **Dedup**: a frame is dropped when its dHash is within `--dedup` bits (6) of a kept frame of the same
   camera at most `--dedup-window` seconds apart (10; 0 = any time).
4. **Selection**: SigLIP 2 (`google/siglip2-base-patch16-224`, Apache-2.0, pinned) image embeddings of the
   unique frames (`import_footage.py embed`, L2-normalized), then k-center greedy on the cosine distance
   (Gonzalez; exact; starting at the frame closest to the mean).
   - The frames are picked per scene with equal quotas (water-filled when a scene has fewer frames) unless
     `--no-balance`.
   - `--select dhash` runs k-center on the dHash Hamming distance instead (no embeddings). An image-folder
     import then needs no Python, no GPU and no download.
   - On Windows a SigLIP 2 import needs about 4.6 GB of memory commit (plus 1 GB spare), checked before its
     first Python process. When it is short, the import is refused and the message offers the dHash selection
     ([Memory commit check before a job](train.md#memory-commit-check-before-a-job-windows)).
   - If the embeddings fail (for example on an image the embedder cannot read), the import warns and picks by
     dHash instead. A Cancel still cancels.
5. **Writing**: each frame becomes `<scene>/<camera>/<date>/<ts>_imp-<id>-<n>.jpg` (the JPEG copied as is),
   with:
   - a version-1 sidecar without detections, `source: "import:<id>"` and its `provenance`
     ([Imported frames](../reference/file-formats.md#imported-frames));
   - an `index.jsonl` line, a `review-queue.jsonl` line and the import's line in `<dataset>/imports.jsonl`.

   The extracted candidates (`<training dir>/imports/<id>`) are then deleted (`--keep-work` keeps them).

### Frame names and times

- The date and `<ts>` (`20240315T083012500-0700`) are in the configured `timezone`.
- The date is the recording time: from Blue Iris / MEVA file names, else the file's modification time; for a
  URL, the import time.
- A Blue Iris name is its computer's wall time and is read in the configured `timezone`, so set that to Blue
  Iris's zone. Imports made before the key existed read it as UTC.
- A MEVA name is UTC.
- The parts of a Blue Iris recording exported in segments (`Back.20261010_160000_1.mp4`, `_2`, ...: every part
  named after the recording's start) follow each other in part order, each after the lengths of the lower
  parts present. So they neither claim the same minute nor dedup each other away.
- A video imported before is skipped as a whole ([Sources](#sources)).
- A frame imported before (same camera, millisecond and dHash) is skipped, also when it was named in another
  zone or in UTC.

### Retention

Imported frames count against `collect.max_gb` and age out after `collect.max_age_days` like collected ones
until they are reviewed. A reviewed frame or one with a human decision is never pruned; a label file from
auto-labelling alone does not protect a frame (see Disk in [Dataset collector](collect.md)).

### Why it works this way

- **Scene threshold 0.01.** FFmpeg's score is the mean frame difference. A person crossing a fixed 1080 p
  camera scores about 0.002-0.015 (measured on the MEVA day clip: p99 0.012, maximum 0.014); a cut in edited
  footage scores 0.3 or more. So 0.3 would only ever keep the periodic frames of surveillance video.
- **Dedup window.** A fixed camera's frames are near duplicates by dHash whatever moves in them (a person
  flips a few of the 64 bits), so without the window a long clip keeps a single frame (measured: 3 clips, 90
  candidates, 3 frames).
- **No hardware decoding on macOS.** VideoToolbox decodes the same frames and keeps the same candidates, but
  one clip takes longer (it uses about a third of the CPU). VideoToolbox is therefore not used: on Apple
  silicon `auto` decodes in software, the faster import ([Measured](#measured)). D3D11VA, CUDA and VAAPI are
  not measured yet.
- **ffmpeg**: not a separate tool. The PyAV wheels of the environment's lock bundle an FFmpeg build that
  reports LGPL-3.0-or-later (`av._core.library_meta`; it includes the GPL x264/x265 *encoders*, which the
  import never uses). The filter graph runs in-process, and the wheels are pinned by the lock's SHA-256 like
  every other package. A `tool:ffmpeg` resource would have needed per-OS static builds (BtbN's Windows / Linux
  builds, a third party for macOS), their hashes and an extractor for each; PyAV was already in the lock (a
  dependency of the trainers) and decodes every format the import reads.

## Auto-label after import

The Import tab's **Auto-label the imported frames when the import finishes** box queues an
[auto-label](autolabel.md) run right behind the import.

- **Settings.** The run takes the settings of your last Auto-label tab run, or the defaults, and the classes
  picked on the Import tab (labelers or model), classes and run options (the page posts them as `al.<field>`).
- **Frames.** The card's *Which frames* fields are ignored: the run takes this import's frames
  (`import=<id>, status=any, source=all`, limit = Frames to keep) in the folder the import writes.
- **Checked up front.** The import and the auto-label are both planned before anything is queued, so a bad
  auto-label setting (no labeler, no model chosen, a class outside the list, a GPU it cannot use) refuses the
  import too ("Not imported: auto-label: ...").

### Follow-up options

These run after the auto-label, in this order, scoped to the import's frames:

1. *Then reject auto boxes scoring below* (0.3): the pending auto boxes under that score on the unreviewed
   frames become `rejected` with `reason: low_score` (hard negatives; a reviewer can still change them).
2. *Then accept frames whose boxes are all auto: accept* (off by default): those frames are saved as reviewed,
   like the Review tab's bulk accept. After the reject, a frame left with only `accept` boxes qualifies.
3. *Show this folder on the Review tab when done* (needs *Save frames to*; also works without auto-label):
   sets `collect.review_dir` to the import's folder.

A failing step is a `warning:` line in the job's summary, not a failed job.

### When the auto-label runs

The auto-label waits for the import (`Task::after`; the queue shows "queued (after import <id>)") and runs
only when the import ended Done with new frames:

| The import | The auto-label |
|---|---|
| ended Done with new frames | runs |
| failed or was cancelled | ends Cancelled "not run: the import it follows failed / was cancelled" |
| wrote no new frame (all imported before) | ends Cancelled "not run: the import wrote no new frames" |
| is cancelled while queued or running | is cancelled too |

The follow-up steps run after the last job of the chain, and only when it ended Done.

**Recent imports** (under the card) lists the imports of the folder auto-label works on (the Review page's,
`collect.review_dir` or the dataset folder). A row's **Auto-label** button fills the Auto-label card's filter
with `import=<id>`, status `any` and the import's frame count.

### On the command line

- `train import ... --autolabel` auto-labels with the labelers at their defaults.
- `--autolabel-with-model <name|local:<file>|resource:<id>>` uses a model instead (implies `--autolabel`).
- `--reject-below <0.01..1>` and `--accept-auto` need one of those two.
- `--review-folder` needs `--out-dir`. A model entry the run adds and the folder switch are saved to the
  config file.

The command runs the import, then the auto-label, and exits non-zero when either fails. A run skipped because
nothing new was imported is not a failure.

## Reference

- Every `train import` option and its default:
  [command reference](../reference/cli.md#blue-onyx-prism-train-import).
- The page's routes (`POST /train/import/start`, `GET /v1/import/preview`, `GET /v1/fs/browse`):
  [HTTP API](../reference/http-api.md#routes).
- Keys: `collect.dir`, `collect.review_dir`, `collect.max_gb`, `collect.max_age_days`, `training.dir` and
  `timezone` in [the config reference](../reference/config.md).
- The imported frame's sidecar and `provenance`:
  [Imported frames](../reference/file-formats.md#imported-frames).

## Measured

Three Blue Iris clips took 74 and 76 s with three videos at a time against 81 and 80 s one after another
(i5-8500 with a GTX 1070 Ti, D3D11VA), and analysis and selection took 0.65-0.66 s on seven threads of an
Apple M1 against 2.95-3.34 s on one.
The method, the VideoToolbox comparison and four sample imports are in
[Footage import measurements](../research/footage-import-2026-10.md).

## Related

- [Auto-label](autolabel.md): proposing boxes for the imported frames.
- [Review](review.md): reviewing them.
- [Dataset collector](collect.md): the layout and retention the imported frames share.
- [Training overview](README.md)
