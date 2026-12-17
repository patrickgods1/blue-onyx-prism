# Dataset collector

The collector saves frames that Blue Iris sends, together with what the model saw and did. Later stages
use them: the review page, footage import, auto-labelling and training (plan, Phase 5). It is off by
default. Turn it on with `collect.enabled` or on the **Collect** tab (`/train/collect`). Every setting
applies at once; [docs/reference/config.md](reference/config.md) lists them.

**Privacy:** the frames contain whatever your cameras see. They stay on this machine, in the dataset
folder. Nothing is uploaded anywhere. A benchmark of "Your cameras" reads the reviewed frames where
they are and keeps the labels it scored against in `benchmark-gt.json` beside `benchmark.json`
([How the later stages use it](#how-the-later-stages-use-it)): user data like the label files, never
in a diagnostics bundle, never deleted by the storage sweeper, git-ignored.

## How a frame is saved

1. **Record.** The worker finishes a request as usual. If collection is on, it fills in a small record:
   - the model, device, request id and camera key;
   - the scene and image statistics;
   - the detections before and after the rules;
   - what the verifier did.
2. **Hand-off.** After the reply has gone out, the worker passes the record and the upload's own
   encoded bytes (a reference, no copy, no re-encode) to a bounded queue of 16 frames.
   - A full queue drops the frame (`dataset_dropped_total{reason="queue_full"}`).
   - Neither the inference thread nor the reply ever waits for the collector.
3. **Collector thread.** One thread does the rest:
   - decides the buckets;
   - applies sampling and per-camera rate limits;
   - drops near duplicates;
   - writes the files;
   - keeps the index;
   - applies the size and age caps.
4. **Verified requests.** A request that goes through the verifier cascade is handed over by the verify
   lane, after its reply, with the verifier outcomes added.
5. **Not collected:** verifier checks (crops sent to the verifier model) and failed requests.

## Layout

Moved to [Dataset file formats](reference/file-formats.md#layout).

## Buckets

A frame can match several buckets. It is stored once, and its sidecar lists the buckets it was kept
for. Every bucket has `enabled`, a sampling `rate` (0 to 1, deterministic per request id) and
`per_camera_min_interval_s`.

| Bucket | When | Default interval |
|---|---|---|
| `positive` | The reply has predictions. | 30 s |
| `empty` | `raw` is empty: nothing at or above the threshold. Boxes only below it still count as empty. | 600 s |
| `suppressed` | A rule removed a box: `night_threshold`, `label_threshold`, `aspect`, `min_area`, `overlap` or `static`. These are false-positive candidates, or misses when the rule was wrong. | 0 |
| `verify_rejected` | The verifier rejected a candidate. | 0 |
| `verify_kept` | The verifier confirmed a candidate. | 0 |
| `near_threshold` | For some label, the top score over `raw` (suppressed boxes included) and `below_threshold` is within `margin` (default 0.1) of the request's threshold: `abs(top - threshold) <= margin`. It is per label, so an uncertain dog next to a sure person still counts. | 0 |
| `disagreement` | The verifier rejected a candidate, or in mode `frame` reported a box at or above its `min_confidence` that matches no `raw` box (same label, IoU at or above its `iou`): a miss of the model. | 0 |

**Night and IR empty frames.** `empty` has a second interval, `night_interval` (default: 120 s, or the day interval if that is shorter), used
instead of `per_camera_min_interval_s` (600 s) when the frame's scene is `night` or `ir`. Blue Iris sends
frames on motion only, so an empty frame in the dark means something moved that the model did not detect,
often an animal, and those frames are worth more than an empty day frame. The dedup still drops a frame
that looks like one saved in the last 10 minutes.

**What "disagreement" can and cannot measure:**

- With the night model switch (`night_model`), a night or IR frame runs on the night model only. The
  primary never sees it, so there is nothing to compare without a second inference, and none is spent.
  A forwarded frame (`routed_from` is set) can still become a `disagreement` through the night model's
  own verifier.
- Comparing the primary and the night model on the same frame is left to the offline stages.

**How a frame is kept or dropped:**

1. The frame's matching enabled buckets are collected in `matched`.
2. A bucket passes when its sampling and its per-camera interval (since the camera's last saved frame
   in that bucket) allow it. The passing buckets become `buckets`. If none passes, the frame is
   dropped (`reason="rate"`).
3. The frame is dropped as a near duplicate (`reason="dup"`) by the rule `collect.dedup_mode` picks
   ([Near duplicates](#near-duplicates) below has the details and the measurements):
   - `both` (default): some frame of the same camera **and scene** saved in the last 10 minutes (at
     most 32 are remembered) is within `dedup_hamming` dHash bits (default 6) **and** the block test
     finds no change against that same frame. Both must agree.
   - `dhash`: the dHash test alone, against any of those frames (the rule before `both`).
   - dHash is 64 bits: the luma is box-averaged to 9 x 8 cells, and a bit is set when a cell is brighter
     than its right neighbour.
   - This check is only for frames kept for `positive` or `empty`. A frame kept for `near_threshold`,
     `suppressed`, `verify_rejected`, `verify_kept` or `disagreement` skips it, because a distant person
     changes only a few of the 64 bits and those are the frames review needs most. If such a frame also
     passed `positive` or `empty`, it keeps those buckets too.
   - **The limit on skipping:** at most 10 near duplicates per camera per minute are saved this way
     (`store::DEDUP_SKIPS_PER_CAMERA`, `DEDUP_SKIP_WINDOW`). Past that they are dropped as duplicates.
     These five buckets have an interval of 0 by default, so in a storm of look-alike frames this limit
     is what holds: about 14,400 frames a day per camera at most, and `collect.max_gb` still applies.
     Frames that do not look like a recent one are not limited by it, as before. To limit those too,
     set the bucket's interval.
4. The frame is saved, and the passing buckets' interval clocks restart.

<a id="near-duplicates"></a>**Near duplicates.** dHash averages a 2688 x 1520 frame into cells of about
300 x 190 px, so a 30 x 30 px animal or a distant person in an otherwise identical night scene barely moves
it, and dHash alone drops exactly the frames with the small objects review needs. The block test
(`collect::blockdiff`) looks at the same luma at 128 x 72 cells (about 21 x 21 px): it removes slow light
changes (a 9 x 9 cell detail layer), fits the camera's gain, scores each cell against the pair's noise,
and calls the frames different when a connected group of changed cells qualifies. In `both` mode it
confirms each dHash drop at `blockdiff::Params::COLLECTOR`: `z_cell` 5, `d_min` 8 grey levels, groups of
3 cells or more, no texture masking.

- **Why no texture masking:** the sweep's best point had texture masking 1 (6.1% missed with dHash), but
  on synthetic 2688 x 1520 scenes it saw a 30 x 30 px object at only 22, 13, 9 and 0 of 40 positions (IR
  40-70 +30, IR 20-120 +40, day 60-200 +40, day with an 80 px texture +40); 0.25 still missed up to 33 of
  40. Without it, all 160 are seen, on plain and textured backgrounds alike (a unit test holds 38 of 40
  or more per case). A missed object costs more than a kept repeat: the rate limits and the storm cap
  bound the volume.
- **Storm cap:** every dHash look-alike counts toward the 10-per-minute skip limit, as the duplicates of
  `dhash` mode do. A look-alike the block test calls different is kept for `positive` or `empty`; one
  whose passing buckets all skip the dedup is held to the limit, so on a rainy IR night that limit is
  never looser than in `dhash` mode.
- **What "never drops more" means:** per decision, against the same remembered frames, `both` drops a
  frame only when `dhash` would too, and a lost thumbnail only takes a drop away. Over a sequence it is not
  a guarantee: a frame `both` keeps restarts its buckets' interval clocks and is remembered, so a later
  frame can be dropped by a rate limit or as its near duplicate where `dhash` mode would have kept it.
- **Memory:** each remembered frame keeps a 9,216-byte thumbnail beside its hash, at most 32 per camera
  and 8 MiB over all cameras (`store::DEDUP_THUMB_BYTES`, about 28 busy cameras). Past that the oldest
  thumbnails go first; a frame whose thumbnail is gone can no longer confirm a drop. Forgotten cameras
  free theirs.
- **Cost** per frame: the luma decode dHash already does, plus about 2 ms for the thumbnail and
  about 0.4 ms per dHash look-alike the block test checks (0.38 ms, 12 ms for all 32 in the worst
  case; release build). The new frame's side of the test is prepared once per frame.
- **The sidecar** of a kept frame records what the dedup saw, in `dedup` (see Sidecar JSON).

**How it was measured** (`tests/it/dedup_eval.rs`, `#[ignore]`d, runs only with `BOP_DEDUP_EVAL_DIR`; it
reads a review folder and writes `report.md` / `report.json` elsewhere). On 3,598 reviewed frames
(592 of them imported footage), 2,087 pairs of one camera and scene within 10 minutes, a pair is
*different* when a training box of one frame has no same-object box at IoU 0.5 in the other (1,009
pairs), else a *duplicate* (1,078). Missed-object rate = called duplicate though different; kept-repeat
rate = called different though a duplicate:

| rule | missed (all) | missed (collected frames) | missed (imported footage) | kept repeats (all) | kept repeats (collected) |
|---|---|---|---|---|---|
| dHash <= 6 (`dhash` mode) | 55.5% (560/1009) | 3.5% (10/284) | 75.9% (550/725) | 37.2% | 62.3% |
| dHash <= 2 | 20.7% | 0% | 28.8% | 64.2% | 100% |
| dHash <= 6 and the sweep's best point (texture masking 1) | 6.1% (62/1009) | 0.7% (2/284) | 8.3% | 71.2% | 89.9% |
| `both` (dHash <= 6 and `COLLECTOR`) | 0% (0/1009) | 0% (0/284) | 0% (0/725) | 100% | 100% |

A replay of the keep logic over those frames in time order dropped 451 of 3,598 with dHash <= 6 (173 of
them holding an object their matching frame lacked), 177 with the texture-masked point (27), and none with
`both`: on these frames `both` keeps everything a rate limit lets through, so expect more frames than
with `dhash` (bounded by the rate limits and the storm cap). **Caveats:** the folder only holds frames
the collector had already kept, so collected pairs had mostly passed dHash (its 3.5% there is low by
construction); the imported footage, picked by scene change instead, shows the problem. No labelled
object in these pairs was under 0.05% of the frame (the 30 x 30 px case is covered by unit tests only),
most objects were people, and a "duplicate" by labels can still hold rain, insects, IR flicker, foliage
or the clock overlay, which no pixel test tells from a small animal. The thresholds should be checked on
live frames: the sidecars' `dedup` field is there for that.

**`below_threshold`:** with `near_threshold` on, postprocessing runs `margin` below the request's
threshold (never below the 0.01 floor). Boxes under the threshold are only recorded, never reported.
Greedy NMS and its caps keep the highest scores, so the reported boxes are exactly those of a run at
the threshold (a unit test checks this). At most the 20 highest are kept.

## Sidecar JSON (version 1)

Moved to [Dataset file formats](reference/file-formats.md#sidecar-json-version-1).

### Imported frames

Moved to [Dataset file formats](reference/file-formats.md#imported-frames).

### `index.jsonl`

Moved to [Dataset file formats](reference/file-formats.md#indexjsonl).

### Frames by detected class

Moved to [Dataset file formats](reference/file-formats.md#frames-by-detected-class).

### `review-queue.jsonl`

Moved to [Dataset file formats](reference/file-formats.md#review-queuejsonl).

## Disk

- **Caps:** `collect.max_gb` (default 5) and `collect.max_age_days` (default 90, 0 = keep) are applied
  by `retention::prune_dataset`, oldest first.
  - It runs on the collector thread, which writes frames; an import (a job thread or a `train import`
    process) writes frames and index lines too, under the index lock above.
  - The retention sweeper asks every 10 minutes (also while collection is off, as long as the folder
    exists). That check reads only what the collector keeps in memory; the folder is walked when the
    frames that count toward the cap exceed it by more than max(1% of the cap, 64 MiB), when the
    oldest deletable frame is past `max_age_days`, or once a day; with collection off and both caps
    0 never. A write that takes the folder past the cap by that margin starts a pass at once (at most
    every 30 s). A pass still trims to exactly the cap and never deletes a frame earlier than the
    limits say.
  - A pass re-reads only the day folders that changed since the last one (the folder's time and its
    `index.jsonl`'s size and time); every day folder is read again at least hourly while passes run.
  - It deletes only frames in the layout above: the image, the sidecar and the frame's `.labels.json`.
    It never deletes `review-queue.jsonl`, `spots/` or anything else. A frame in the review queue is
    pruned like any other.
- **What is protected:** a reviewed or skipped frame, a frame that was reviewed before a re-label sent it
  back, and a frame with a human decision on it are never deleted and do not count toward `max_gb`. A
  human decision is an accepted or rejected box, a drawn, moved or relabelled box, an unsure mark, or
  a confirmed empty frame.
  - A frame with boxes waiting for review is kept too, because an auto-label run takes hours. Such
    frames can take the folder past `max_gb`; the disk guard still protects the volume, and the
    Collect tab's disk line shows them.
  - A label file with nothing left to look at does not protect its frame. That covers an auto-label
    run that found nothing, boxes a labeler dismissed or accepted at a parked spot, and bulk rejects
    by score, by class or as a stacked duplicate.
  - A label file that cannot be read protects its frame, in case it holds a person's work.
  - The size cap applies to the frames that can be deleted. The Collect tab's *Disk used (frames and
    their details files)* line shows the total, the part that counts toward the cap and the protected
    reviewed data, in SI units by the pages' one byte rule (GB from 1 GB on, whole MB from 10 MB), all in
    the total's unit, the total the sum of the two parts as shown (both from the store's figures of one
    moment); a part too small to show in that unit is written on its own ("12 MB" beside GB). The cap
    itself is binary, `max_gb` GiB (the field reads *Max size (GiB)*); the line names it and its SI size
    (*the 5 GiB limit (5.4 GB)*). The Storage card's *Dataset folder* row is larger: it measures the
    whole folder (labels, indexes and review files too). The protected
    figure can lag a review until the next pass (a day at most).
- **Low disk:** if free space under the folder drops below 1 GB (`retention::MIN_FREE_MB`, the same
  threshold as the low-space warning), or a write fails with a full disk or exhausted quota:
  - collection stops with a warning;
  - `dataset_collect_disabled` becomes 1 and frames count as `dataset_dropped_total{reason="disk"}`;
  - the Dataset and Home pages show the reason.
  - It starts again by itself once 1.25 GB is free (the stop point plus `store::REARM_MARGIN_MB`,
    256 MB), checked every 30 seconds whether or not frames arrive. **Resume** on the page or a change
    to the `collect` settings restart it sooner. If free space cannot be read, only those two do.
- **Other write errors** (permissions, a read-only folder) drop the frame (`reason="error"`) with a
  throttled warning, and show as the last error on the Collect tab.

## Is it working?

The Collect tab's Status card and `GET /v1/dataset` (`collection`) answer this, so an unwritable folder
does not look like a quiet camera. Counts start from zero when the service starts.

- **Requests seen:** detection requests received, collection on or off. Test page uploads do not count.
- **Frames saved:** frames written.
- **Frames not saved:** drops by reason in plain words (`dropped`: `reason`, `plain`, `count`), plus
  images that matched no bucket that is on (`no_bucket`).
- **Last frame:** the time of the last saved frame, or the newest in the folder after a restart.
- **Last error:** the last failure with its time. It stays after later frames save, so check the time.
- **A sentence** (`note`) when collection is on and nothing was saved: "Blue Iris has not sent any images
  since this service started" with no requests at all; otherwise how many images arrived and the likely
  reason.

Home shows one Dataset line: collecting, stopped or not collecting, the frames collected, the frames
to review and reviewed (the Train area's counts, the same words and definitions as its strip), and a
link to the Collect tab; while collection is stopped, the stop reason below it.

**Test page uploads** are never collected, so a test image `dog.jpg` does not become a camera `dog`. The
page's script sends the header `x-prism-no-collect` to the API routes, and the form path `POST /test`
marks the request itself.

## Metrics

| Metric | Meaning |
|---|---|
| `blue_onyx_prism_dataset_requests_total` | Detection requests received, Test page uploads excluded. |
| `blue_onyx_prism_dataset_offered_total` | Answered requests handed to the collector while it was on. |
| `blue_onyx_prism_dataset_saved_total` | Frames saved (once each). |
| `blue_onyx_prism_dataset_no_bucket_total` | Frames that matched no enabled bucket. |
| `blue_onyx_prism_dataset_frames_total{bucket}` | Frames saved per bucket (a frame counts in each bucket it was kept for). |
| `blue_onyx_prism_dataset_dropped_total{reason}` | `queue_full`, `rate`, `dup`, `disk`, `error`. |
| `blue_onyx_prism_dataset_bytes` | Image and sidecar bytes in the folder (from the index). |
| `blue_onyx_prism_dataset_collect_disabled` | 1 while collection is stopped for disk space. |

## How the later stages use it

- **Review tab** (`/train/review`, see [Review labels](#review-labels)):
  - reads `review-queue.jsonl` (or every indexed frame) and sorts it by uncertainty;
  - shows the `predictions`, `suppressed`, `below_threshold` and `verify.found` boxes from the sidecar;
  - writes `<stem>.labels.json` beside the frame; exports YOLO / COCO / X-AnyLabeling / a benchmark set.
  - Rejected boxes are kept as hard-negative evidence. Frames confirmed empty become negative images.
- **Auto-label** (offline, training env):
  - re-detects `empty` frames with the large labellers; a confident box is a candidate miss;
  - uses `below_threshold` and `verify.found` as cheap hints;
  - adds its boxes (`source: auto`) to the label files through the merge rule below.
- **Dataset assembly** (the export does the first part):
  - splits by whole camera days (camera and date folder), so frames of one camera on one day never sit
    on both sides; other days of a held-out camera can train unless the export names that camera. An
    export of a single camera day has no `val` split, so a run holds out a share of its frames, with a
    warning that frames of one day are similar;
  - uses a frame once when several ticked exports hold it (by the flat image name; the held-out copy
    wins);
  - balances by scene, class, camera or camera day only when asked (off by default,
    [Assembly](TRAINING.md#assembly-srctrainingdatasetrs) step 7).

  `dhash` is not used here: the collector and the import drop near duplicates when frames are saved,
  each within its own window ([Imported frames](reference/file-formats.md#imported-frames)), and nothing compares frames across
  days when a dataset is assembled.
- **Import:** imported footage uses the same layout and sidecar, with `source` and `provenance`
  added ([Imported frames](reference/file-formats.md#imported-frames)).
- **Benchmark "Your cameras"** (dataset id `cameras`, docs/guides/benchmark.md):
  the reviewed frames of the folder under review, selected by the export's rules in memory (no
  export, no lock, nothing written in the folder; a label file that changes while it is read is left
  out that time). Each frame is named by its export flat name (`<scene>.<camera>.<date>.<stem>.jpg`)
  and carries its camera day as its group. A trained model runs without the frames its run trained or
  validated on. A run writes, beside `benchmark.json` (next to the config file):

  ```
  benchmark.json                         results; the cameras set's frames without their boxes
  benchmark-preds.json                   stored predictions (per frame its `group`, the camera day)
  benchmark-gt.json                      the labels the run scored the set against (version 1):
                                           {version, set: "cameras", dir, created, classes, size_floor,
                                            frames: [{file, frame, width, height, revision, boxes}],
                                            reviewed: {<file>: <label revision>, ...}}
  ```

  `revision` is the label file's ([Saving, revisions and bulk accept](#saving-revisions-and-bulk-accept));
  `reviewed` lists every reviewed frame at the time, so a frame reviewed later counts as new. The file
  is written through a temporary file and a rename; one of a newer version is refused, never moved
  aside. A re-score (`POST /v1/benchmark/rescore`, `benchmark --rescore`) replaces it.

## Review labels

The **Review** tab (`/train/review`, admin only like the rest of the Train area) shows one frame at a time with its boxes.
Each decision is saved in `<stem>.labels.json` beside the sidecar. The sidecar is never changed.

The page works on the dataset folder, or on another folder in the same layout (an import saved with
*Save frames to* / `train import --out-dir`): *Folder under review* (a native folder picker, `POST
/v1/review/folder` with `{dir}`, empty = back to the dataset folder) saves it as `collect.review_dir`.
The queue, the label saves, the exports, the X-AnyLabeling import and auto-label runs then use that
folder; the collector and the Collect tab keep `collect.dir`.

*Rescan folder* (beside *Review this folder*, `POST /v1/review/rescan`) reads the folder under review
again now, for what changed outside the app: a label file or sidecar edited in place (which a folder
of 2,000 frames or more otherwise shows only after its 30-minute walk of everything), frames another
process added, a day folder copied in. The review index walks every frame while the rows it has keep
serving, and the page shows "Indexing x of y" until that walk is in; the reviewer's history, the
parked-spot table of the Recommended order and the Train strip's and Refine tab's counts are dropped
and counted again. The frame on screen is opened again, unless it has unsaved edits (a later save of
a file changed on disk is a conflict, as always). It then lists the **strays**: images in the
folder that no frame of the layout names, so neither the queue nor an export can see them: a `.jpg`
in a day folder with no `index.jsonl` or `review-queue.jsonl` line, another image type (`.png`,
`.jpeg`, `.bmp`) there, or any image directly in the folder, a scene folder or a camera folder.
Other subfolders (an export's `images/`, `refine/`, `spots/`) are not looked in, symlinks are not
followed, and a folder that cannot be listed is counted as unreadable. The answer names up to five
of them (sorted), the page the count and the first; **Import** is how outside images enter the layout.
A rescan never writes, moves or deletes anything in the folder, unless you ask it to repair the index
(below).

A `<stem>.jpg` with its `<stem>.json` sidecar beside it and no line is not a stray but an
**unlisted frame**: the collector wrote it whole, and a copy or restore of the folder left its
index line behind (the `index.jsonl` was taken before the frame came, or not copied at all). The
rescan counts these apart (`unlisted`, with the first five), and Import would add them twice. *Add
the index lines* on the message (`POST /v1/review/rescan` with `{"repair_index": true}`), or
`blue-onyx-prism repair-index [--dir <folder>] [--dry-run]` (the Review folder of the config by
default; safe while the service runs), writes each missing line from the sidecar: the one
`IndexLine` the collector would have written, with `scene` and `camera` those of the day folder and
`bytes` the image's and the sidecar's size. Only lines are added: no image, sidecar or label file
changes, a line already there is never touched, and each day folder is done under the dataset's index
lock, so the collector, an import and retention never lose a line to it. A frame whose sidecar does not
parse, or names another frame, gets no line and is listed with the reason; a day folder whose index cannot be
read is left as it is. Run it again after a copy that was running; a frame with a line is skipped.

### Label file (version 1)

Moved to [Dataset file formats](reference/file-formats.md#label-file-version-1).

### Pre-fill and the save rule

A frame without a label file starts with every sidecar box of a wanted class as `pending`, in this
order: `predictions`, `suppressed`, `below_threshold`, `verify.found`. Labels are mapped onto the list's
spelling (exact, ignoring case, then the COCO / VOC aliases: a VOC-spelled model's `pottedplant` is
`potted plant` when that is listed, with `model_label: "pottedplant"`); a box of no listed class, or of a
hidden class (see "Unwanted classes" below), is left out (the sidecar keeps it). A box is left out if an
earlier box has the same (mapped) label and IoU >= 0.95 (for `verify.found`, IoU >= 0.5). Label files
written before this rule can still hold model boxes of other classes: *Reject boxes of unwanted
classes* clears them (below).

When a frame is saved as `reviewed`, each `pending` box becomes:

| Box | Becomes |
|---|---|
| A prediction | `accepted` |
| An `auto` box | `accepted` |
| A `human` box | `added` |
| A suppressed, below-threshold or verifier-found box the auto-labelers confirmed (`triage: accept`, no `auto_label`) | `accepted` |
| Any other suppressed, below-threshold or verifier-found box | `rejected` |

In short, the reply's boxes are kept unless you reject them. A box the reply did not report must be
restored explicitly, or confirmed by the auto-labelers. Restoring a wrongly suppressed person is
false-negative evidence for that rule. The page applies the same rule before you save.

Every accepted or added label must be in `collect.classes`. A box with any other label must be
relabeled or rejected before the frame can be saved as reviewed.

### Merge rule (auto-labeler, re-labelling)

Later proposals (`source: auto` boxes, or a newer model's detections) are merged by
`labels::merge_proposals`, never by overwriting the file. Each proposal is compared with the existing box
of highest IoU at or above 0.5 (any label):

| Match | Result |
|---|---|
| No box | The proposal is added as `pending`. |
| A box with the same label | The proposal is dropped. The existing decision wins: a rejected box stays rejected. |
| A box with another label that is decided (`accepted`, `added` or `rejected`) | The proposal is added as `pending`, as a disagreement. |
| A box with another label that is still `pending` | The proposal is dropped. |

The auto-labeler (`training::autolabel::triage::apply`) runs two steps before this rule, per proposal,
against the boxes the file had before: the best box of the same label without auto evidence gets the
proposal's evidence (then dropped by the rule above); when no box of the same label matches and the best
box is a `pending` one of another label without auto evidence, that box gets the proposal's evidence as
a class suggestion (`auto_label`, `auto_score`, triage `review`) and the proposal is dropped.

A `reviewed` or `skipped` file that gains a box goes back to `unreviewed` and keeps its other decisions.
This is how the self-training loop sends disagreements back to review.

A `--missing-only` run (`triage::apply_missing`) uses its own rule instead: a looser match against
training and pending boxes, and proposals may replace rejected boxes no reviewer judged. See
[Find missing labels](TRAINING.md#find-missing-labels).

### Queue

`GET /v1/review/next` lists the frames of `review-queue.jsonl`, or with `source=all` also every indexed
frame. It accepts these filters: `bucket`, `scene`, `camera`, `label`, `status` (default
`unreviewed`; also `reviewed`, `skipped`, `any`) and `auto`, and the orders `order` and `balance` (below):

| `auto=` | Frames |
|---|---|
| `review` | a pending box triaged `review` (auto boxes, annotated model boxes, class suggestions) |
| `accept` | the auto-labelers' triage alone settles the frame (below) |
| `nothing` | `auto_run` set and no box carries auto evidence (the labelers found nothing) |
| `none` | never auto-labelled: no `auto_run` and no auto evidence (frames without a label file too) |
| `repeats` | spot edits or parked spots settled every box (`repeat_spot`, nothing pending, no accepted box the VLM said no to) |
| `overlaps` | stacked or overlapping boxes no reviewer has looked at (no `overlaps_checked`), any review status |
| `both` | a pending box two or more labelers found (`labelers`), of a wanted class; most such boxes first (item field `agreed_boxes`) |
| `dismissed` | a dismissed box (`reason: "auto_dismissed"` or `"spot_dismissed"` from a labelers run, `"size_floor"` from the size floor rule), pending boxes or not. The page shows those boxes on these frames |
| `refine` | a live suggestion of the dataset check (`refine`, below; `refine::live` with the class list), any review status; never a skipped frame or one without a label file. Strongest first (item fields `refine_strength` and `refine_open`). `refine_kind=add\|tighten\|relabel\|verify` (only with `auto=refine`, else 400) counts that kind alone |

`auto=overlaps` obeys `status` and `source` like the other filters, and most frames with overlaps need
`status=any&source=all`: a reviewed frame is often not in `review-queue.jsonl`, and reviewed frames need
this cleaning too. Choosing *overlapping boxes* on the page sets both.

A frame is **accept-ready** (`labels::auto_accept_eligible`) when it is `unreviewed`, not confirmed
empty, has no `disagreement`, has at least one pending box triaged `accept` without a class suggestion,
and every other pending box is a suppressed, below-threshold or verifier-found model box without auto
evidence (rejected on save). A pending prediction the labelers did not confirm keeps the frame out, and
so does a dismissed box: nobody has seen it, and saving would call the frame complete.

**`label`** keeps the frames that have a box of that class. With a label file, these are its boxes
that are not rejected (accepted, added and pending ones). Without one, they are the sidecar's
`predictions`. The value must be a valid class name (1 to 64 characters, no control characters). It
need not be in the class list, so a model label such as `class_7` works too. The answer's `labels`
lists the classes of the frames the other filters keep, for the page's **Class** list (which also
holds `collect.classes`). The auto-label form passes it on like the other filters.

**Recommended (default).** With no `auto=` and no `balance=`, `GET /v1/review/next` sorts by
`collect/labels/recommend.rs` and `collect/labels/need.rs` (`order=recommended`, or no `order`; page: Filters >
**Order**, *Recommended*). The goal: the frames reviewed next most raise each camera's recall on every class it
sees, from varied examples. Labelling neighbouring frames of one clip teaches a model little more than one of
them; a parked car on its hundredth frame teaches nothing; a raccoon the camera model called a cat, a person at
night the camera model scored below its threshold, or a class the trained model keeps missing on one camera
teaches most. So:

1. a re-label disagreement first, repeat-only frames last (as below);
2. the **need** (item field `need.visit_score`, below), divided by the event rank, in bands of 100
   (`NEED_BAND`), highest first, so the most uncertain frames lead within a band;
3. the uncertainty order below, from more likely boxes on; then newest, then by path.

**The event rank** (item field `event_rank`, 0 = the event's first frame to review; the page's details show
*event: frame N*). An event is one camera's activity: frames of one day folder (`<scene>/<camera>/<date>`, so an
event ends at midnight of the zone the folder was named in, and at a scene change) at most 60 s apart
(`EVENT_GAP_S`), at most 600 s from its first frame (`EVENT_MAX_S`). A frame whose time does not parse, and an
imported frame without a real time within its source (sidecar `model: "import"` with no `provenance`,
`provenance.kind: "image"` or no `provenance.time_offset_s`: image-folder imports carry file times, and import
already spread its frames out), is an event of its own (`recommend::own_event`). A frame of an imported video
(also a URL or dataset import) with an offset has a real time, the video's start plus the offset, and joins
events like a collected frame. Events are built over the frames the counts count (every filter but `status` and
`auto`), so they do not split as frames get reviewed: a frame's rank is the decided (reviewed or skipped) frames
of its event the queue does not list, plus the listed frames of its event ahead of it by the need at rank 0. The
rank divides the need: `need / (1 + rank · P)` (`need::visit_score`, integer math), P = 1, or 1/4 when the
**visit expands**: its event holds a decided training box of a class under the floor or of the camera's catch-up
class (below), so a rare animal's visit serves more of its poses (item field `need.expanded`; the details say
*frame N of a raccoon visit*).

**The need** of a frame f (camera m, scene s, date folder d): per wanted class k of its candidate boxes b,

```
κ_b  = (kept + 1)/(proposed + 1) of m's reviewed proposals of k for a weak box,
       (kept + 5)/(proposed + 5) for a strong one, 1 for a decided one
a_b  = e_b · (1/4 at a parked spot of m) · (2 if missed or a gap, e_b >= 0.5 and κ_b >= 0.5)
           · (1 + 10/(10 + n_{m,k,region(b)}))/2 · κ_b
one object: candidates of classes labelers confuse (an animal with an animal, a vehicle with a vehicle;
            never a person, never an animal with a vehicle), of areas within a factor 2, at IoU >= 0.5 or with
            80% of the smaller box inside the other, are one object, two decided boxes never; only its best
            class (a decided box's, else the largest Σ a_b · w_k) keeps its boxes
E_k  = crowd(S) = min(S, 1) + 0.5 · min(max(S − 1, 0), 2),  S = Σ a_b   (3 full boxes count 2, at most 2)
w_k  = v_k · D_k · F_k · r_k · U_k · g_k
v_k  = ½·100/(100 + n_{k,s}) + ½·30/(30 + n_{m,k,s})
D_k  = 1.5 if d is a new day of (m, k, s), else 1
F_k  = 3 while class k has fewer than 20 whole reviewed boxes (every camera and scene, parked ones too);
       when it is mostly false (proposed on 20 or more reviewed frames, every camera, and kept on fewer
       than a fifth), only on a frame with a strong or decided box of it that is its object's class: its
       lone weak boxes lose it
r_k  = 1 + 2·m̂   (m̂: the held-out miss rate of k on m in s, shrunk)
U_k  = 2 for camera m's lowest-recall class, else 1
g_k  = 2 on the split the cell needs: d is a held-out day and (m, k, s) has fewer than 20 held-out boxes,
       or d is a training day and (m, k, s) has 20 or more; else 1
V    = Σ_k E_k · w_k
H    = 0.5 · crowd(Σ_b f_b · 20/(20 + h_{m,k}) · v_k · region_b)
       f_b = max(1 − κ_b, 0.5 if the VLM said no) for a likely false box (κ_b < 0.5 or a VLM no), else 0
empty frame (no candidate): V = 0.3 · 100/(100 + empty_s) · (1 + 3 · p_{m,s}), H = 0
need = round(1000 · (V + H))
```

- **Candidates** (`need::of_file`, `need::of_reply`), of the wanted classes only (`collect.classes` without
  `collect.hidden_classes`): every box of an unreviewed or skipped frame that is not rejected and no ignore
  region, plus a second one for a box's class suggestion (`auto_label`, at `auto_score`: the merge keeps only the
  suggestion when the auto-labelers find a raccoon on a pending "cat"). A frame without a label file: the reply's
  predictions, plus the sidecar's `below_threshold` and `suppressed` boxes. At most 8 pending candidates of a class
  are kept (the strongest). One under 0.1 of evidence adds no need: it counts only when it is likely false (a VLM
  no, or κ under 0.5), for its hard-negative share alone, and a frame with nothing else is no empty frame: it scores
  its `H` (item field `hard_only`; the details: *likely false dog · ...: nothing else to label here; rejecting it
  teaches the model*). A reviewed frame gives the tally its training boxes, its hard negatives and its judged
  proposals, and the parked spots its training boxes unless an export leaves it out (a pending box, a training
  label not in the class list).
- **Missed** (`need::missed`): a pending box with evidence the camera model did not alert on (an auto-labeler
  found it: `source: auto` or any `labelers`; or the camera model scored it below its threshold or a rule
  suppressed it), with no prediction of the same object (vehicle classes are one) at IoU >= 0.5 on it. A class
  suggestion is always missed. It doubles only a box of evidence 0.5 or more on a camera that keeps at least half
  of the class's proposals, so a labeler's false-positive pattern never gets the most; the item field
  `need.missed` names a doubled box.
- **Evidence** `e_b` (`need::evidence`): a decided box 1; a pending box **strong** (1) with two or more labelers,
  `agree`, `likely` or a VLM yes; else `sqrt(score) · 0.5`. A VLM no multiplies either by 0.25 and makes the box
  weak (it ranks lower, never hides). A VLM check counts by its `ok` here, in either format: an older run's
  category answer (`plant` where `animal` was expected) is a no too. SigLIP's `species_scores` make no box
  strong: they sum to 1 over the wanted animals whatever the crop shows, so they name an animal without showing
  there is one.
- **κ** (the camera's kept share of the class's proposals) weighs every pending box, strong ones with a gentler
  prior (five kept proposals instead of one), so the order learns from each camera's rejects: thirty rejected
  strong proposals bring that camera's strong boxes of the class to a seventh, another camera's stay as they
  were. The item's `kept` / `proposed` show only when κ lowered a box of the class.
- **Hard negatives** (`H`, item fields `hard_negative` and `hard_class`): every frame also gets a value for its
  likely false boxes, as rejecting them teaches the model what the camera's false boxes look like, until the
  camera has about 20 hard negatives of the class (`h_{m,k}`: reviewed rejected machine boxes, not dismissals,
  duplicates or ignore regions). It is weighed by the class's diminishing returns and the box's region only,
  never by the floor, recall or catch-up gains, so a real object outranks a likely false one of its class at
  equal counts; likely false frames come up now and then (the details: *likely false person: rejecting it teaches
  the model*, or *some may be false* when they are of the frame's top class).
- **Reviewed boxes** `n` (`need::CellTally`, integer quarter-boxes, so the order frames are read in changes
  nothing): a training box of a reviewed frame counts 1, a quarter at a known parked spot of its camera
  (`statics`, the Refine tab's Static objects). Per (class, scene) over every camera, per (camera, class,
  scene), per (camera, class, region: the box centre on a 3 x 3 grid of the frame), and the days per (camera,
  class, scene); the floor counts whole boxes. They are the reviewed frames the view counts: with a `scene`,
  `camera`, `label`, `bucket` or `source` filter the need weighs within that view. `empty_s`: reviewed frames of
  scene s with no wanted training box; `p_{m,s}`: the share of camera m's reviewed frames in s with an animal's
  box (an "empty" frame of a camera that sees animals may hold one nobody proposed). The answer's `need` holds the
  per class and scene counts (page: *Counts*, *Reviewed boxes*).
- **Recall** (from `runs.json`: per scene the newest finished run measured on held-out frames,
  `collect/labels/recall.rs`): m̂ is the camera's miss rate of the class in the scene shrunk toward the class's,
  the scene's and the overall rate (a prior worth 20 objects). A class the trained model lacks needs most
  (`r = 3`, catch-up applies); a class the run dropped on purpose (a rename to nothing), a scene without its own
  measured run, and no measured run at all, are `r = U = 1`. **Catch-up** (water-filling): within a camera, its
  lowest recall over every held-out scene among the classes measured on at least 20 held-out objects of the
  camera, and any within 0.05 of it, get `U = 2` until they reach the next one. The queue only reads `runs.json`:
  a damaged one is no measured run, and is left as it is.
- **Gaps** (`need::day`, item field `need.gap`): per event, the tracked boxes (decided training boxes and pending
  strong ones) of its frames in time order; a class tracked in an earlier and a later frame, each within 20 s
  (`GAP_S`), with no box of the class on this frame at IoU >= 0.3 to the box interpolated between them, adds a
  candidate of evidence 0.5 there, weighed as missed.
- **Held-out steering** (`g_k`; item fields `heldout_day`, `heldout_boxes`, `heldout_floor`, `heldout_gain`): the
  benchmark scores a class from 20 held-out objects (`MIN_CLASS_GT`), so each cell (camera, class, scene) is
  steered to 20 held-out boxes (`HELDOUT_FLOOR`) and then to training. A camera day is **held out**
  (`Need::heldout_day`) when `heldout-days.json` in the review folder lists it ("Export" below) or the export's
  hash split holds it out at the default `holdout_fraction` (`export::hash_heldout`, the per-day rule of
  `assign_splits`): what the next export of the default split, and a training run from it, hold out. They can
  differ only where that export looks at more than one day: its "one group on each side" guard (a folder whose
  days all fall on one side), the days it adds for a camera with fewer than two held-out days (held out here once
  that export listed them), an export of other split settings, and a training run whose exports hold nothing out
  (it splits by `training.heldout_share`). The tally counts the training boxes of held-out days again, apart, per
  (camera, class, scene), in quarter-boxes like `n` (a parked box a quarter). A cell short of 20 doubles its
  held-out days' frames; one at 20 doubles its training days'. On a held-out day the missed doubling, the gap
  candidates and the hard-negative share are off: they would fill the held-out set with the hard cases the camera
  model misses or falsely proposes, its figures would read low, and a rejected box there never trains. **Bias:** the held-out set still leans to the frames the order serves first (rare classes,
  weak cells); each per-cell figure (`recall_cells`: `by_scene`, `by_camera`, `by_camera_scene`) stays exact
  over its own images, and the random picks (`heldout:random`, below) stay the unbiased figure for normal
  traffic. Without held-out steering (no steer: the walk outside the route) no day is held out and `g_k = 1`. The
  details say *held-out day: 7 of 20 test boxes for cat · IR on this camera*, or *training day: cat · IR has its
  20 test boxes on this camera*.
- **Steer** (`need::Steer`, `Filters.steer`, never from the query): one snapshot per request
  (`server/review/steer.rs`), handed to the index and the walk alike: the recall table (cached on `runs.json`'s
  time and size), the days `heldout-days.json` lists (cached on its time and size, read only: a newer or damaged
  file lists nothing, with a warning, and the hash split's days are held out alone) and the folder's parked spots,
  by the export's rules (`need::spot_obs`: reviewed frames without
  a pending box or a label off the class list, boxes at whole pixels), built on a background thread from the
  review index's rows when the folder has one (no label file read; again when they changed, at most every
  minute), neutral while a big folder's index is still building, else (a folder under 2000 frames) by a walk at
  most every 10 minutes; empty, so neutral, until the first build. A rebuild that finds the same table keeps it
  (the index's per-shard parts stay cached); a build that fails waits its interval before the next try. The order
  may shift a little when a new spot table lands. Nothing walks the folder on the request path for it.

The constants and their reasons are in `need.rs`'s first lines. The item's `need` explains the score: `score`,
`visit_score`, the top `class` (absent: an empty frame, with `empty_reviewed` and `animal_share`), its `boxes`
(E_k), `camera_reviewed` / `camera_target` (30) and `reviewed` / `target` (100) in the frame's scene,
`class_reviewed` / `floor` (20), `recall`, `heldout_gt` and `run` (or `model_lacks`), the flags `below_floor`,
`catch_up`, `missed`, `gap`, `spot`, `new_region` (these four only of boxes carrying at least a quarter of the
class's weight), `new_day`, `strong`, `expanded` with `visit_class` (the class decided in the visit that expands
it), the best `evidence`, `kept` / `proposed` when κ lowered a box of the class, and `hard_negative` /
`hard_class` (with `hard_only` when that is all the frame holds), and the held-out steering fields above. The page's details turn it into a sentence (`assets/review-need.js`), e.g. *raccoon · back · IR: 3
boxes on this camera (3 in all, floor 20), recall 22% on 9 held-out boxes (lowest on this camera), camera model
missed it, new place in view, frame 3 of a raccoon visit*.

`order=uncertain` (*Most uncertain first*) is the order below; an `auto=` or `balance=` filter keeps its own order
whatever `order` says (`balance=` still weighs reviewed frames per class, scene and camera, below); any other
`order` is 400. Only this route reads `order`: bulk actions, previews, the auto-label `select`, the Coverage card
and spots keep the uncertainty order.

**Date range and the two date orders.** `date_from` / `date_to` (`YYYY-MM-DD`, inclusive, either optional, an empty value
unbounded; a bad value is 400) with optional `time_from` / `time_to` (`HH:MM`, 24 h; a time without its date, or From after To, is 400; From equal to To keeps that one minute) keep the frames taken in the range: the frame's own time (the sidecar timestamp) in the configured
`timezone`, From at `time_from` (00:00 if none), To through the end of `time_to`'s minute (the whole day if none). The day folder is not used: older collectors named day folders in UTC, so evening frames sat under the next day. Page: Filters > *Date* (presets Any date, Last 7 days, Last 30 days, Older than
30 days, counted back from today in the page's zone) with *From* / *To* day pickers, each with a time (enabled once its day is set). `order=newest` / `order=oldest`
(*Newest first* / *Oldest first*) sort by the frame's time (the sidecar timestamp, UTC), then by path, and override an Auto filter's own order; with `balance=` either is 400 (the page never
sends both). The answer's `dates` is `{first, last}`, the earliest and latest frame day (configured zone) among the frames the scene, camera and bucket filters keep (null
for none); the pickers show it as their hint. Bulk actions (`accept-auto`, rejects, ...) and the auto-label link
follow the range like every other filter; spots stay per camera over all time. Random picks are off under a range, since
the pool is hashed over all frames and a range would skew it.

**Random picks.** An order that always serves hard and rare frames first would fill the held-out set (drawn from
reviewed frames) with hard frames, and its scores and thresholds would stop reflecting normal traffic. So in the
Review tab's default view, one served slot in five (`RANDOM_EVERY`) is a **random pick** (item field
`random_pick: true`; the page shows a *random pick* chip and saves the frame with `review_pick: "random"`):

- **The pool** is fixed by the frame's path alone: FNV-1a 64 of `bop-random-pick-v1/` (`RANDOM_SALT`) followed
  by `<scene>/<camera>/<date>/<stem>.jpg` (the item's `frame`), a multiple of 5 = in the pool
  (`recommend::in_pool`), about one frame in five. Nothing a model or a reviewer does moves a frame in or out. A
  reopened frame (a re-label disagreement) takes no random slot: it keeps its place first.
- **The slots** (`recommend::interleave`): slot `i` of the served list (0-based) is random when
  `(decided + i) % 5 == 4`, with `decided` = the counted frames reviewed or skipped (the answer's
  `counts.reviewed + counts.skipped`). A random slot takes the pool frame of the lowest hash (then path); every
  other slot takes the next frame of the Recommended order above, of the frames out of the pool. When one side
  runs out the other fills its slots; a pool frame is a random pick whichever slot it fills. A save or a skip of
  the frame shown adds one to `decided` and takes the frame out, so every frame after it keeps its slot and the
  frames the page loaded ahead stay the ones served.
- **Only the default view** has them (`recommend::random_slots`): the Recommended order, `status=unreviewed`
  and no `scene`, `camera`, `label`, `bucket`, `auto` or `balance` filter, each of which would make the picks
  depend on what the frames show. `source` (`queue` or `all`) is allowed: it is the population the picks are
  random among. In any other view pool frames sort like the rest and are not marked.
- They are random among the frames **sent to review** (the review folder's queue, or every indexed frame with
  `source=all`), not among everything the cameras saw: the collector's buckets, rate limits and dedup chose
  those first. A skipped pick is just skipped (it leaves the slot pattern as a save does); skipping the hard ones
  would bias what is left, so review them like any other. *Anything missing?* is always asked on a random pick,
  whatever the preference, because these frames score models: a missed object there is a false miss. A frame
  confirmed empty is not asked again (confirming it was that look).

**Most uncertain first** (`order=uncertain`, every `auto=` filter, bulk actions, auto-label runs):

1. a re-label disagreement (the label file's `disagreement`, item field `relabel`);
2. more pending likely boxes (item field `likely_boxes`), so a frame with one comes before a frame with none;
3. fewer pending boxes triaged `review` (item field `auto_review`): many flagged boxes with no likely one
   are mostly false, and such a frame used to open the queue;
4. the near-threshold margin: the smallest `|top score - threshold|` over the labels of `raw` and
   `below_threshold`, in hundredths;
5. verifier disagreement (the `disagreement` bucket, or a rejected verifier candidate);
6. more suppressed boxes;
7. newest.

Under `auto=overlaps` the frames with a live suggestion come first, strongest first (item field
`overlap_strength`; `collect/labels/overlaps.rs` `strength`): drops with no other detection on the box,
then with one under 0.2, then under 0.3, then two objects, then the weak band, then the witnesses alone,
each by the zoom's score. Frames with no live suggestion follow in the order above.

Under `auto=refine` every listed frame has a live suggestion; they come strongest first by the frame's
strongest one (item field `refine_strength`, `refine::strength`: `relabel` 4, `add` 3, `verify` 2,
`tighten` 1, times 1000, plus the score in thousandths; per error a wrong class costs a detector the most,
then a missing box, then a loose one), then in the order above. `refine_open` is how many of
the frame's suggestions are live (of `refine_kind` when given).

**Balancing the dataset.** `balance=` takes a comma list of `class`, `scene` and `camera` (page: Filters >
**Order**, *balance classes, scenes, cameras* or one of them; empty = the usual order, an unknown item = 400).
It changes the order only, never which frames are listed. Over the frames the counts count (every filter but
`status` and `auto`), it counts the **reviewed** frames per wanted class (frames with a training box of it,
aliases mapped through `collect.classes`, unwanted classes left out), per scene and per camera. A frame with no
wanted training class is an *empty* frame: the empty frames are one more value of the class dimension, so a
dataset with no reviewed negatives brings empty frames up. Each dimension then gives a frame a need of
`1000 x (1 - n / most)`, rounded down, where `n` is the reviewed frames of the frame's value and `most` that of
the most reviewed value (0 when nothing is reviewed yet). The class need is weighed by how sure the frame is
of the class: x its confidence, the best score of its pending boxes of the class (an accepted or added box, or a
pending one with no score, counts 1), or of the sidecar's predictions without a label file. Reviewing a likely box
of a rare class adds to that class; an unlikely one is mostly rejected and adds nothing, so a 0.95 truck comes
before a 0.3 one. It is also weighed by the camera's kept share of the class's proposals, `(kept + 2) /
(proposed + 2)`: of the camera's reviewed frames on which a model or auto-labeler proposed the class and a
reviewer judged the proposal (an accepted or rejected machine box of it, a relabelled one by its old label; not a
duplicate, an ignore region, or a box nobody judged: a dismissal, a bulk reject by score, a model hint the page's
save rejected by default, a labelers run's parked-spot accept), those that kept a training box of it. A rejected proposal never adds to the class, so without it a
camera that keeps calling a bush a bicycle would keep its frames first however often the bicycle is rejected;
with no proposal reviewed, or all of them kept, the share is 1. The class part is `lack x score x share`, rounded
down once. A frame's class is its wanted class with the highest weighed need, of its boxes that are not
rejected (pending ones too); ties go to fewer reviewed frames, then the first by name. The page's balancing note
shows the score when it is under 1. The needs of the chosen dimensions add up (0..=3000) and the frames
come highest first, right after the `overlaps`, `both` and `refine` orders and before everything above but
repeat-only frames, which stay last; equal needs keep the usual order. The counts are worked out again on
every request, so the order follows each save. The item carries `balance: {score, class, class_reviewed,
class_score, class_kept, class_proposed, scene_reviewed, camera_reviewed}` (each `_reviewed` only for a dimension
balanced by; `class` absent with `class_reviewed` = an empty frame; `class_kept` / `class_proposed` only when some
proposals were not kept), and the answer `balance: {classes, empty, scenes, cameras, precision}`, the reviewed
counts weighed against (`precision`: camera -> class -> `{kept, proposed}`, absent when empty). The page shows them
in the frame's details (*balancing: truck (4 reviewed), truck on this camera: 2 of 11 proposals kept, ir (12),
camera gate (30)*) and the counts (*Reviewed frames*). A pending box can be a false detection, so a rare class
brings up its false detections too; the likely-box order inside a need keeps real ones ahead.

`after=<frame>` returns the frame after the one shown, which is how **Next** skips a frame without saving.
After the last frame it returns the first one again with `"wrapped": true`. A save usually takes the
frame shown out of the list, so `after` names a frame that is no longer listed; `then=<frame>`, the frame
that was next after it, is then the answer itself, at the saved frame's old position (`queue::next_after`).
A listed `after` wins over `then`, and with neither listed the answer is the first frame. `then` alone gives
the position of the frame on screen. The answer also carries the
counts: reviewed, remaining, skipped, confirmed empty, rejected boxes, accepted boxes per class, and the
frames to review (`auto_review`) and accept-ready (`auto_accept`) by the `auto` rules. `audit_accepted`
and `audit_rejected` count the audit boxes of reviewed frames a reviewer found real or not; a bulk reject
by score or class, a duplicate and a too-small reject are no verdict and count as neither, while *Reject the
rest* counts as not real. The page shows them as *Hidden-box check: 1 of 40 was real*, with a percentage
from 20 boxes on. The counts follow every filter except `status` and `auto`.

### Saving, revisions and bulk accept

`GET /v1/review/labels` answers the file's `revision`: the first 16 hex digits of the SHA-256 of its
bytes, `""` when it is not saved yet. `POST /v1/review/labels?frame=...&revision=<rev>` saves only if the
file is still at that revision (checked and written under one lock, which auto-label runs take too);
otherwise it answers 409 `{"success": false, "conflict": true, "message": ...}` and writes nothing.
Without `revision` a save always overwrites (X-AnyLabeling and scripts).

`POST /v1/review/accept-auto` (JSON `{bucket?, scene?, camera?, label?, source?, dry_run, limit?}`, empty =
any, `limit` 1..20000, default 500) takes the queue with those filters, `status=unreviewed` and
`auto=accept`. `dry_run` answers `{success, eligible, accepted: 0, frames}` (the first 20). Otherwise
each frame, re-checked under the lock, is saved as `reviewed` by the save rule with `bulk_accepted:
true`: `{success, eligible, accepted, failed: ["<frame>: <why>", ...], frames, message}` (at most 20
listed each).

`POST /v1/review/reject-low` (JSON `{bucket?, scene?, camera?, label?, source?, min_score, dry_run,
limit?}`, `min_score` required, 0.01..1; the Review tab's Bulk tools, *Reject auto boxes below*) takes the
unreviewed frames of those filters and rejects their pending `source: auto` boxes scoring below
`min_score` (`state: rejected`, `reason: "low_score"`); the frame's status, its other boxes and reviewed
or skipped frames are left alone. `dry_run` answers `{success, eligible, boxes, rejected: 0, frames}`
(frames with such boxes, the boxes on them); otherwise each frame is re-checked under the lock:
`{success, eligible, boxes, rejected, failed, frames, message}` (`boxes` rejected, `rejected` frames
changed). The auto-label chain's reject step (docs/TRAINING.md, "Auto-label after import") is the
same code (`collect/labels/bulk.rs`), scoped to the import's frames.

### Unwanted classes

A label is **unwanted** when it maps to no class of `collect.classes` (never listed, or removed) or to a
class of `collect.hidden_classes` (the Classes card's *don't want (hide + reject)*; each a listed class,
case-insensitive). Hiding keeps the class in the list, so exports and YOLO class ids do not change; it
means "I do not review this class": the Review tab leaves it out of its pickers and shortcuts and does
not draw or list its boxes (nor rejected boxes of unlisted classes; they stay in the file, and a save
from the page rejects pending model / auto boxes of a hidden class instead of resolving them), the
pre-fill leaves its boxes out, auto-label runs leave it out of their classes (a run of hidden classes
only is refused) and reject pending boxes of unwanted classes in every frame they write.

When `POST /v1/review/classes` makes classes newly unwanted (removed or newly hidden; the answer's
`newly_unwanted`), the server right away rejects, on every unreviewed label file of the folder under
review, the pending `model` and `auto` boxes of unwanted classes (`reason: "other_class"`; an alias of a
wanted class is renamed instead) and answers `auto_rejected: {frames, boxes, relabelled, failed}` and
`reviewed_with_unwanted: {frames, boxes, classes}`: the reviewed frames whose accepted or added boxes are
of unwanted classes (both zero when nothing became unwanted). Human pending boxes are left to the
reviewer. A frame whose only pending boxes were unwanted leaves `auto=review` (and becomes accept-ready
when an `accept` box remains); it stays unreviewed. Reviewed frames are changed only on request: the page
asks "N reviewed frames have M accepted boxes of X, Y. Reject those too?" after a class save, after the
reject button below, and when the auto-label form leaves listed classes unticked (it first offers to hide
them: *Hide and auto-reject X, Y in Review? (Cancel = only skip them in this run)*).

`POST /v1/review/reject-other-class` (JSON `{bucket?, scene?, camera?, label?, source?, dry_run,
limit?}`; the Review tab's Bulk tools, *Reject boxes of unwanted classes*) takes the unreviewed frames of those
filters and, on each pending `source: model` or `source: auto` box whose label is not a wanted class in
the list's spelling: when the label is a wanted class under another spelling (ignoring case, or a COCO /
VOC alias such as `pottedplant` for `potted plant`), renames it to the list's spelling (still `pending`;
the old label in `model_label` unless only the case differs); otherwise rejects it (`state: rejected`,
`reason: "other_class"`). Human boxes, decided boxes, the frame's status and reviewed or skipped frames
are left alone. It clears the boxes of other classes a save would otherwise accept, which also makes a
frame accept-ready when they were all that kept it out. `dry_run` answers `{success, eligible, boxes,
relabelled, rejected: 0, frames, reviewed_with_unwanted}`; otherwise `{success, eligible, boxes,
relabelled, rejected, failed, frames, message, reviewed_with_unwanted}` (`boxes` rejected or renamed,
`relabelled` the renamed ones among them, `rejected` frames changed).

`POST /v1/review/reject-stacked` (JSON `{bucket?, scene?, camera?, label?, source?, dry_run, limit?}`;
the Review tab's Bulk tools, *Reject stacked duplicates*) walks every label file those filters select, reviewed
frames too (`source` is checked but does not narrow it). A stack is boxes of one object (the same label,
or two of car / truck / bus / van), neither rejected nor unwanted, at IoU >= 0.7; a chain is one stack.
The keeper is the drawn box, else a reviewer-edited one, else an accepted one, else a pending one (a hint
saving would reject last), then the highest score. The others get `state: rejected`, `reject_reason:
"duplicate"`, `difficult` off and `reason: "duplicate"` when they had none. `human` boxes are never
rejected; skipped frames and frames with `overlaps_checked` are left alone; the frame's status and
`reviewed_at` do not change. Nested or partly overlapping boxes (IoU >= 0.5, or the smaller >= 80% inside
the larger) are never taken: `auto=overlaps` lists them, and any stack still left, for a reviewer. Both
`dry_run` and a run answer `{success, eligible, boxes, rejected, failed, frames, message, overlaps_left,
overlaps_left_reviewed}` (`boxes` rejected, `rejected` frames changed, `overlaps_left` the frames
`auto=overlaps` would still list once the duplicates are gone, `overlaps_left_reviewed` the reviewed ones
among them). A save as reviewed, Shift+A and the bulk accept reject pending boxes stacked
on a better one the same way. A duplicate sits on a real object: it is left out of `hard_negatives.json`,
the rejected-box count and the per-camera repeat history.

`POST /v1/review/suggest-overlaps` (JSON `{bucket?, scene?, camera?, label?, gpu?, allow_large?, again?,
dry_run?, ignore_memory_check?}`; the Review tab's *Suggest overlaps...*) queues the overlap check on the label
files of the folder under review those filters select, reviewed frames too. `dry_run` needs no GPU and answers
`{success, frames, pairs, no_zoom, crops, answered, passed_over, message, memory}` (`memory`: on
Windows, `{refusal, override_label}` when a start now would be refused for memory commit, null when it
fits or there is no crop; the page then shows *Start anyway*, which sends `ignore_memory_check: true`;
docs/TRAINING.md "Memory commit check before a job"); otherwise `{success, message, id}`, the
task's id in `GET /v1/train`. `GET /v1/review/labels` carries `overlap_live`, the indices of the
frame's `overlap_suggestions` a reviewer can act on.

`POST /v1/review/reject-unwanted-reviewed` (JSON `{dry_run, limit?}`, `limit` 1..20000, default 20000)
rejects the accepted and added boxes of unwanted classes on every reviewed label file of the folder under
review (`reason: "other_class"`; a rejected `human` box is dropped at the frame's next save). The frames
stay `reviewed`, and their remaining training boxes are all of listed classes, so they still save and
export. `dry_run` answers `{success, eligible, boxes, classes, rejected: 0}`; otherwise `{success,
eligible, boxes, rejected, failed, frames, message}`. Both routes are admin routes like reject-low.

<a id="spots"></a>
### Spots

`<review folder>/spots/<camera>.json` holds a camera's parked spots: one file per camera, entries per frame
size. The folder sits outside the scene folders, so `layout::day_dirs`, the label walks and retention never
go there. Only the service writes it, atomically under its own lock. A labelers run reads it once, at its
start. A file that does not parse stops the routes that use it, and a run then gives that camera no spots
this time, with a warning.

```json
{
  "version": 1,
  "moved_at": "2026-11-05T10:20:30.123Z",
  "parked": {
    "1920x1080": [
      {"label": "car", "bbox": [100.0, 200.0, 400.0, 420.0], "from": "2026-10-01"},
      {"label": "truck", "bbox": [900.0, 200.0, 1300.0, 500.0], "from": "2026-10-03", "retired": "2026-10-20"}
    ]
  }
}
```

- **`from`:** the date of the frame where you pressed *Real, parked*.
- **`retired`** (optional): the date the spot stopped counting, in the configured `timezone`. The entry
  stays as a record.
- **`moved_at`** (optional): when you pressed *Camera moved: forget spots* (RFC 3339, UTC). Decisions on
  frames from before it no longer count: a frame's time comes from its name, compared as an instant
  whether the name is UTC (`...Z`) or carries an offset; a name without a time counts as after the move only
  when its day folder is later than both the UTC date and the zone's date of `moved_at`.

Rejected spots are not stored: they are derived from your decisions in the label files. What a run does
with both kinds is in [docs/TRAINING.md](TRAINING.md#spot-memory-of-fixed-cameras).

| Route (admin) | What it does |
|---|---|
| `GET /v1/review/spots?camera=` | parked spots, derived rejected spots (`rejections`, `last`), `moved_at`, and `live`, the number *Camera moved* would forget |
| `POST /v1/review/spots/parked` | `{frame, label, bbox}`: add a spot, from the frame's camera, size and date. The page accepts the box itself |
| `POST /v1/review/spots/retire` | `{camera, width, height, label, bbox}`: retire one spot, 404 if there is none |
| `POST /v1/review/spots/moved` | `{camera}`: retire every parked spot and set `moved_at` |

### Keyboard

| Key | Action |
|---|---|
| `1`-`9`, `0` | Pick class 1-10: relabel the selected box (accepting it), else set the class of new boxes. |
| `Shift+1`-`9` | After a rejection, or on a rejected box: why it was wrong (`reject_reason`, optional): nothing there, insect / web, rain / snow, IR glare, reflection, part of the scene, other object, too small, duplicate. *Too small* is also a button on the decision card: a real object too small to label, no negative, treated like unsure. |
| `q` / `w` | Select the previous / next box. |
| `e` | Yes to the suggestion on screen. An overlap suggestion: reject the box marked `drop?` as a duplicate and keep the other (a hint saving would reject is accepted, so the object keeps a box), or for two objects keep both. Once no overlap suggestion is on screen, accept the dataset check's suggestion. |
| `r` | No to the suggestion on screen. An overlap suggestion is ignored on this visit (nothing in the file changes; doing anything else ignores it too); a dataset check suggestion is answered no and remembered. |
| `t` | Unsure: a real object you cannot name for sure (`difficult`): kept out of training, its frame goes to held-out only, ignored by the benchmark (`?!` on the box); again: not unsure. |
| `a` | Accept the selected box (keep a drawn one) and go to the next. |
| `s`, `Enter`, `Ctrl`/`Cmd`+`S` | Save & next. A box the auto-labelers flagged (`?`) needs a decision first: the save refuses it, on the page and on the server, however often it is pressed. Then it asks about boxes not checked yet and, unless turned off in Panel options, *Anything missing?*. |
| `d` | Reject the selected box (delete a drawn one) and go to the next. |
| `f` | Zoom to the selected box and follow the selection; pressed again, or after zooming or panning by hand: fit the whole frame. |
| `g` | Next frame without saving (after `Shift+G`: the frame you came from). |
| `z`, `Ctrl`/`Cmd`+`Z` | Undo. |
| `x` | Reject the selected box as a duplicate of the box it overlaps. |
| `c` | Accept likely: every likely (★) box on the frame. |
| `v` | *Enhance* (the image mode), view only: auto (bright + equalised on night / IR frames), off, bright, bright + equalised. |
| `b` | Spotlight on / off: the frame dimmed outside the selected box, the other boxes faint. |
| `Shift+A` | Accept proposals: the pending boxes saving would accept (flagged `?` boxes and hints stay pending). |
| `Shift+D` | Reject the rest: every box still undecided (`reason: rest_rejected`; these count for the repeats history and spot memory), the way to clear the unlikely boxes. |
| `Shift+X` | Every stack on the frame: keep the best box, reject the others as duplicates. |
| `Shift+G` | Back to the previous frame of this session. |
| `Shift+E` | Confirmed empty (rejects every box). |
| `Shift+T` | Real, parked: accept the selected box and remember its spot. Not on drawn boxes, people, animals or classes this build cannot place. |
| `Shift+Q` | While *Anything missing?* asks: look at each quarter of the frame in turn. |
| `Delete`, `Backspace` | Delete a drawn box, reject a model box. |
| `Esc` | No box selected (during the quarter look: the whole frame first). |
| arrows | Move the selected box 1 px (Shift: 10 px). |
| `h` (hold), `l`, `i` | Hide the boxes; labels on / off; show / put away the hidden boxes. |
| `o` | Switch the overview between the side panel and a corner of the frame; under 900 px wide, show or hide it over the frame. |
| `[` / `]` | Image brightness down / up by 10 (view only). |
| `{` / `}` | Image contrast down / up by 10 (Shift+`[` / `]`; view only). |
| `Shift+0` | *Enhance* back to auto, brightness and contrast 0. |
| `?` | Every key, in an overlay (the same list as *Keyboard* under Panel options). |

Deciding a box moves to the next one: the next likely (★) box, then the next flagged (`?`) one, then the next
pending one, then each accepted or rejected box not checked yet (the check pass, marked *to check*).

The keys follow the letter a key types (`ev.key`), so they move with the keyboard layout. The digits follow
the key's place instead (`ev.code`): on AZERTY the unshifted digit row picks a class and `Shift`+digit gives a
reason (before, the unshifted row did nothing there and `Shift`+digit picked a class when no box took a
reason); the number pad picks a class only while it types digits (NumLock on). Every decision acts once per press, as do `f`, `o`, `h` and `Shift+Q`: holding the key does not repeat it. Every other key
repeats while held (the arrows, the brackets, `q` / `w`, undo, ...). `Ctrl`/`Cmd`+`S` and `+Z` are a text
field's own while you type in one, and `Ctrl`+`Alt` (AltGr) never saves or undoes. The keys moved to the
home row in this release; the page lists the old and new key once (*Review keys changed*) to anyone who
reviewed in this browser before.

Click a box to select it. Drag on the image to draw a new one. Drag any edge or corner of the selected box
to resize it, or inside it to move it (touch screens show handles at the corners and sides instead; a small box gets corners only, and a very small one none, so a drag moves it).

The frame is a zoomable editor. The wheel always zooms over it, up to 16x, with sharp pixels at high
zoom; the *+* and *-* buttons and the View menu zoom too. Box lines are 1 px, drawn just outside the
box's edge so the object's own edge stays visible. The colours, in the legend under the frame (on two lines where one is too narrow):
proposed (pending, accepted on save), likely ★ and flagged ? (outlined; a decision before saving; flagged
boxes after a run that sorted them are drawn quieter), accepted, drawn, rejected (dashed; a pending box under
the threshold or suppressed is dashed too and rejected on save unless accepted), hidden (dashed, dimmed) and
a dataset check's proposed box (dashed violet; not a box until accepted; a box it asks about is outlined in
violet). A decided and checked box shows only its number; the pointer over a box, or selecting it on a touch
screen, shows its full tag. A moved or resized box is accepted. On a wide screen a progress row sits over the frame: the
frame's place in the queue (`15 / 250`, or `249 left` for an order worked out again after every save), the
box meter (`3 / 8 done`) and what is left to decide, then the frame's camera, scene, time, random pick, the
session's pace and *Details*. When the editor is narrow the facts make way (pace first, then time, scene and
camera; all of them stay in *Details*); the progress always shows. The view buttons sit under the frame.
An overview of the whole frame, with the zoomed part outlined, sits at the top of the side panel (the default)
or, with `o`, *Overview in a corner* (View menu or Panel options) always shown in a corner of the frame. Under 900 px wide `o` (or View's *Show the overview*) shows or hides it over the frame instead; it
starts hidden, so the frame takes the width. Drag
the outline to pan, use the wheel over the overview to zoom, tap an empty spot to centre the view there, or tap
a box to select it. Drag the side panel's left edge to set its width (arrow keys on it too); it is kept for your next visits and
never takes more than 60% of the page. Until you set one (and after a double-click on the edge) the panel takes
the width that lets the frame fill the window's height, 280 to 400 px, but never narrower than its buttons and the
box's question need whole. The work area fits the window under the
title, the counts and the filters, so the page does not scroll when it loads; only when they leave it too little
room (an open Filters card, a short window, a phone on its side) does each new frame scroll the page to it. Under
900 px wide the frame box takes the shape of the tallest frame seen (a 16:9 camera gets no black band; a first 4:3
frame makes it taller once). A phone on its side keeps the frame and its view buttons over the bars at the foot, which
are fixed to the window's foot there (the six answers in one row, and the row of Back, Skip, Next and Undo over
them); the legend, the message and the card are a scroll away. Under 900 px a message whose line is under the bars
or off screen shows just above the bars until the next key or tap (a save's green note does not: the next frame is
the news), and *Look in quarters* (`Shift+Q`) brings the frame back on screen first. What the card's note already
says (*Anything missing?*, what saving does) is not repeated on the message line while the card is on screen. The last choice of
*Fit whole frame* or *Zoom to box* is remembered for the next box and frame; after a zoom you set yourself
(wheel, pinch, pan, overview drag) the next box is framed with *Zoom to box*.

The View menu (it opens upward on a wide screen; on a phone it is a sheet over the screen's foot, closed with
*Done*, so the frame stays in sight) also holds the image setting, which changes only what you
see, never the frame: the mode (`v`), *Brightness* (`[` / `]`, a gamma that lifts the shadows without
clipping the highlights) and *Contrast* (`{` / `}`, about the frame's median level, so a dark frame does not
go black), then *Reset image* (`Shift+0`). The tool row's *Enhance* button shows the mode (`Enhance: auto (off)`). The setting stays from frame to frame and for your next visits. *Label size*
(8 to 24 px, 12 by default) sets the size of the boxes' tags at every zoom; it is kept too, and *Reset image*
leaves it.

### Export

`POST /v1/review/export` exports the **reviewed** frames. Its body:

```json
{"formats": ["yolo", "coco", "xanylabeling", "benchmark"], "out_dir": "optional",
 "holdout_cameras": [], "holdout_days": [], "holdout_fraction": 0.2,
 "benchmark_split": "all", "include_unreviewed": false,
 "labels": [], "include_empty": true}
```

- **`formats`** (or `format`): one name, a list, or `all`. Default: all formats.
- **`out_dir`:** a new or empty folder. Default: `<data root>/training/exports/<ts>` (a frame time as
  above, in the configured `timezone`).
- **`labels`** (default empty = every class): export only the frames with a training box (accepted or
  added) of one of these classes. The other boxes of a kept frame stay labelled, and class ids still
  follow `collect.classes`. Every name must be in `collect.classes`; another one is a 400 that names
  it.
- **`include_empty`** (default true): also export the frames confirmed empty. With `labels` empty and
  `include_empty` false, every frame but the confirmed-empty ones is exported.
- The class filter applies before the split. `export.json` records it (`class_filter`) with the
  number of reviewed frames it left out (`filtered_out`). With `include_unreviewed`, the unreviewed
  X-AnyLabeling frames are filtered by the boxes a save would accept.
- **Frames left out, with a warning:** frames with a training label outside the class list, and frames
  whose image or sidecar is gone.
- **File names:** every frame is exported as `<scene>.<camera>.<date>.<stem>.jpg`. No part contains a
  `.`, so the name maps back to its frame.
- **Images** are hard-linked where the file system allows it, else copied.

```
<out>/
  images/{train,val}/<name>.jpg        YOLO and COCO share the images
  labels/{train,val}/<name>.txt        YOLO: `class cx cy w h`, normalised, clamped to 0..1, 6 decimals; empty file = no object
  classes.txt, data.yaml               class ids follow collect.classes; data.yaml is an Ultralytics dataset
  annotations/instances_{train,val}.json   COCO: categories 1..K in class order, image / annotation ids from 1,
                                       bbox [x, y, w, h] px (2 decimals), area = w * h, iscrowd 0,
                                       attributes.difficult on unsure boxes (left out of YOLO)
  hard_negatives.json                  rejected model / auto boxes (frame, label, bbox, origin, reason, reject_reason), without
                                       duplicate, too_small and dismissed (auto_dismissed, spot_dismissed, size_floor) ones
  ignore.json                          ignore regions per image, below, and in `parked` the frames whose
                                       training boxes all came from parked spots (for the training cap)
  frames.json                          `empty_confirmed`, `bulk_accepted` and `random_pick` (frames saved with
                                       `review_pick: "random"`): image names, for a training run whichever
                                       formats were ticked (absent in older exports; `random_pick` was added within
                                       version 1, older files have no key and older builds ignore it)
  xanylabeling/<name>.jpg + .json      X-AnyLabeling files (below)
  benchmark/images/<name>.jpg + manifest.json   a benchmark `dir:` set
  export.json                          the report, written last
```

<a id="ignore-regions"></a>**Ignore regions.** A real object not to train on, and no negative either: an
unsure box (`difficult`), a box rejected with `reject_reason: too_small`, or (with `collect.size_floor`
set) a training box under the size floor, below. YOLO has no way to say "skip this object", so a training
run decides what such a frame becomes (`training.ignore`, `docs/TRAINING.md` "Ignore regions"): by default
(`background`) a frame with a label of the run's classes trains with the object unlabelled, a frame of
nothing but such objects is left out (it is no "nothing here" frame, confirmed empty or not), and
validation never holds one; `drop-frame` leaves every such frame out of train and valid, as earlier versions
did. Counted in `dataset.json` (`ignore_frames`, `ignore_only`, `ignore_valid_day`, `ignore_kept`,
`ignore_boxes_background`) with a warning. It stays in the held-out set, where the box is `ignore`: a
detection on it counts neither way. `ignore.json` at the export's root carries them, in the numbers of a
YOLO label line, so no pixel size is needed to read it:

```json
{ "version": 1,
  "images": { "ir.drive.2026-10-22.20261022T010203004Z_abcd.jpg":
                [ { "label": "person", "cx": 0.11, "cy": 0.14, "w": 0.02, "h": 0.08 } ] } }
```

Keys are the image file names of `images/<split>/`, a frame without regions is not listed, and labels stay
as reviewed even outside the class list. Written with every export format. A folder without the file has no
regions, so an export from an older version still reads, with those objects unlabelled as before: export
again to use them. A damaged file stops the run rather than teach them as background.

<a id="size-floor"></a>**Size floor.** `collect.size_floor` (`{"px": 10, "input": 384}`; off by default)
says how small an object a model of that input size can learn: a training box whose short side at the
model's input, `min(w / W, h / H) * input` of the box clamped to the frame, is under `px` cannot be
learned (measured on 851 reviewed frames with fold models that never saw the camera day, at 384 px: under
8 px found 6% of the time, 8-12 px 37%, 12-24 px 83%, above that 94%). An export then writes such a box
(accepted or added, not already an ignore region) as an ignore region: out of the YOLO and the benchmark
ground truth, in `ignore.json` with `"size_floor": true` (and the floor at the file's top, `size_floor`),
`ignore: true` in the benchmark manifest, `attributes: {"difficult": true, "size_floor": true}` in COCO.
X-AnyLabeling files keep it as a plain box: an import would otherwise mark it unsure in the label file for
good. The label file never changes: the person stays "person, accepted", so another floor is just another
export. `export.json` records `size_floor` and counts `under_floor` (`train` and `val` per class, and
`frames_only`, frames left with no label but such regions; never "confirmed empty"). Older builds read such
an export as one with more unsure boxes. Held-out scores before and after a floor change do not compare:
the held-out set's ignore regions change, and with them its fingerprint (`heldout_fingerprint`). The
dataset check judges by the same rule (`docs/TRAINING.md`; its fold models train without it), and a
training run at a larger input than the floor's gives back the regions that are not under it there
(`docs/TRAINING.md`, Ignore regions). Accepted and added labels are never rewritten for the floor; the
Refine tab's one rule only hides *pending proposals* under the floor on unreviewed frames (`reason:
"size_floor"`, a dismissal like `auto_dismissed`, above), and its *Restore* gives back those a lower floor
or none no longer covers.

**Split.** Frames are split by whole camera days (camera and date folder), so frames of one camera on
one day never sit on both sides. That does not mean an unseen camera: other days of a held-out camera
train unless the camera is named in `holdout_cameras`.

- If `holdout_cameras` or `holdout_days` is given, a frame of a named camera or day goes to `val`, and
  every other frame to `train`.
- Otherwise a camera-day is held out when the first 8 bytes of SHA-256(`<camera>/<date>`), as a fraction
  of 2^64, fall below `holdout_fraction`. This is deterministic, and stable when days are added.
- Once there are two or more camera-days, at least one goes to each side.

**Camera days held out for good** (`src/collect/labels/heldout.rs`). Each camera day the split holds out
is listed in `<review folder>/heldout-days.json`, so a later export never trains on it again:

```json
{"version": 1, "days": [
  {"camera": "back", "date": "2026-10-02", "added": "2026-11-18T02:30:39.157Z", "reason": "hash"},
  {"camera": "alley", "date": "2026-11-21", "added": "2026-11-21T08:00:00.000Z", "reason": "camera-minimum"}]}
```

- Every export from the Dataset tab (`POST /v1/review/export`) holds out the listed days, whatever its
  settings. The "one camera-day each side" rule never moves a listed day to `train`.
- Only an export of the **default** split (`holdout_fraction` 0.2, no camera or day named) adds days:
  the days its hash holds out (`hash`), and for a camera of the export with fewer than two held-out days
  (`MIN_HELDOUT_DAYS_PER_CAMERA`), more of its days, lowest hash first (`camera-minimum`). A top-up is
  never a day a training run trained or validated on (any `<training dir>/<run>/data/train.txt` or
  `valid.txt`; when one of those lists does not read, nothing is topped up and the export warns), and
  never the camera's last training day of the export. An export of other settings uses its own split plus
  the listed days and writes nothing.
- The list only grows. A file of a later `version` refuses the export as newer, one that does not parse
  as damaged: it is never moved aside or replaced, since a shorter list would let held-out days train.
  Restore it from a backup or fix it by hand.
- Its writer holds `<review folder>/.heldout-days.lock` (cross-process, waited for up to 30 s, held from
  the read to the rename only; never with the label lock). A folder where that lock cannot work (a
  read-only share) refuses only an export that would add days.
- The dataset check's fold exports and every other selection of reviewed frames never read or write it.
- The report's `heldout` says what happened: `listed` (days in the file now), `added` (`camera`, `date`,
  `added`, `reason`), `short` (`camera`, `held`, `wanted`, `why`: a camera still under two, such as
  *every reviewed nook day was trained on; review a newer day*) and `custom_split` (true for other
  settings). The Dataset tab shows them under the result, e.g. *17 camera days held out for good; added
  this export: alley 2026-11-21 (camera minimum)* and *nook: 0 of 2 held-out days; every reviewed nook day
  was trained on; review a newer day*.
- A training run holds out a listed day even in an older export that has it in `train`
  (docs/TRAINING.md, "Input: review exports").

**Benchmark set.** `manifest.json` gives each frame its training boxes as ground truth, and its ignore
regions (too-small rejects included) as `ignore` objects. `scored_labels`
is the class list, so predictions of other labels count neither way. The tags are:

- `<scene>`, `camera:<c>`, `date:<d>`, `split:<s>`, and `bucket:<b>` for each bucket;
- `hard-negative` for a frame confirmed empty;
- `random` for a random pick of the Review queue (`review_pick: "random"`). A training run tags its held-out
  random picks `heldout:random` and scores them apart (docs/TRAINING.md, "Random picks").

`benchmark_split` (`all`, `val`, `train`) picks the frames. Run the set with
`blue-onyx-prism benchmark --dataset dir:<out>/benchmark`.

### X-AnyLabeling

X-AnyLabeling saves one LabelMe-style JSON per image, beside the image:

- **File keys:** `version`, `flags`, `shapes`, `imagePath`, `imageData`, `imageHeight`, `imageWidth`,
  `description`, `checked`.
- **Shape keys:** `label`, `score`, `points`, `group_id`, `description`, `difficult`, `shape_type`,
  `flags`, `attributes`, `kie_linking`.

**Export** writes each frame's training boxes as `rectangle` shapes with four corner points (top-left,
top-right, bottom-right, bottom-left), which is how X-AnyLabeling saves rectangles. Reviewed frames get
`checked: true`. With `include_unreviewed`, the queue's unreviewed frames are added with the boxes a save
would accept, and `checked: false`.

**Import** (`POST /v1/review/import` with `{"dir": "...", "treat_unchecked_as_reviewed": false}`) reads
every `*.json` in the folder. The frame comes from the `imagePath` file name, else the JSON's stem. A file
counts only when `checked` is true, unless unchecked files are treated as reviewed. Its rectangles
become the frame's complete set of training boxes:

- **Rectangles:** two-point or four-point rectangles, and polygons as their bounding box, are read.
  Other shapes are skipped with a warning.
- **Matching:** a rectangle at IoU >= 0.9 of an existing box replaces that box. A box of the same label
  is preferred. Its label and coordinates are taken, and the old label is kept in `model_label`.
- **New and deleted boxes:** any other rectangle becomes a `human` box. An existing box no rectangle
  matched is rejected (a model or auto box) or dropped (a human box).
- **Result:** the frame is saved as `reviewed`. With no rectangle it is `empty_confirmed`.
- **Refused files:** a file whose image size differs from the frame's (a resized copy), or whose labels
  are not in the class list, is an error for that file only.

### Safety

- **Frame references:** every `frame` parameter goes through `layout::parse_rel` / `layout::resolve`.
  The image and sidecar must be regular files inside the dataset folder, and the label file must not be
  a symlink. Anything else is a 404.
- **POST bodies** must be JSON (415 otherwise) and are capped: 256 KiB for labels, 16 KiB for export,
  import and classes (413).
- **Admin guard:** the routes sit behind sign-in (HTTPS, a session or the API token; 401 or a
  redirect to `/login` otherwise) and the cross-site check (403).
- **Folders:** `out_dir` and the import `dir` are checked like the other folder settings (no system
  folders), and must be under a browse root or picked in the native dialog. An `out_dir` that does not
  exist yet must be inside the browse roots or a picked folder.
- **Build and report:** an export is built in a hidden folder and appears under its name only once
  complete, so a failed one is never offered to training. The answer's `lost_frames` and
  `unreadable_folders` count reviewed frames left out because their image or sidecar is gone or a
  folder could not be read, and warnings name up to 20 of them. The hidden folder is held busy while
  it is built: one a kill or crash cut off is removed by the next storage sweep (also for an export
  into a folder of your choice, found through `<training dir>/exports-pending/`). One kept because its
  final move failed, or left by an older version, is only listed on the Storage card ("Unfinished
  review exports"): it hard-links frames, so it can hold frames retention has since deleted.
- **An unavailable folder:** a folder under review that is not there, such as an unplugged drive, is
  not an empty dataset. `/v1/review/next` answers `folder_missing: true`, the routes that need the
  folder answer 503, and the Train strip says so. Nothing is rejected or pruned meanwhile.
- **Several writers:** `<dataset root>/.labels.lock` is an empty file that keeps the service and a
  `train autolabel` from the CLI out of each other's label writes, one write at a time. Where locks
  do not work, such as some network shares, writes carry on with one warning.

**Retention:** a reviewed frame, one with a human decision, or one with boxes waiting for review is never
pruned and does not count toward `collect.max_gb` (see [Disk](#disk)). A label file with nothing left to
look at is pruned with its frame.
Delete reviewed frames yourself if they are no longer wanted.
