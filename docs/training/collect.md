# Collecting frames

How to have the service save the frames Blue Iris sends, together with what the model saw and did, so
you can review, label and train on them later. This page covers turning the dataset collector on, how
a frame is saved, the buckets with their rate limits and duplicate check, disk use, checking that it
works, its metrics, and what the later stages use.

## Quick path

1. Turn the collector on: tick it on the **Collect** tab (`/train/collect`) or set `collect.enabled`
   to `true` ([Turn the collector on](#turn-the-collector-on)).
2. Keep the default buckets, or change their sampling and intervals under Advanced
   ([Buckets](#buckets)).
3. Set the size and age caps, `collect.max_gb` and `collect.max_age_days` ([Disk](#disk)).
4. Check the Collect tab's Status card after Blue Iris has sent a few frames
   ([Is it working?](#is-it-working)).
5. Go on to review, import or auto-label the frames
   ([How the later stages use it](#how-the-later-stages-use-it)).

## Turn the collector on

The collector saves frames that Blue Iris sends, together with what the model saw and did. Later
stages use them: the review page, footage import, auto-labelling and training.

- It is off by default. Turn it on with `collect.enabled` or on the **Collect** tab
  (`/train/collect`).
- Every setting applies at once. Each key, with its default and range, has a row in the
  [config reference](../reference/config.md#the-config-file) (the `collect` rows).
- Where the files go (`<scene>/<camera>/<date>` day folders, sidecar, index) is in
  [Dataset file formats](../reference/file-formats.md#layout).

**Privacy:** the frames contain whatever your cameras see.

- They stay on this machine, in the dataset folder. Nothing is uploaded anywhere.
- A benchmark of "Your cameras" reads the reviewed frames where they are and keeps the labels it
  scored against in `benchmark-gt.json` beside `benchmark.json`
  ([How the later stages use it](#how-the-later-stages-use-it)).
- `benchmark-gt.json` is user data like the label files: never in a diagnostics bundle, never deleted
  by the storage sweeper, git-ignored.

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

The files a saved frame gets (image, sidecar, index line) are described in
[Dataset file formats](../reference/file-formats.md#sidecar-json-version-1).

## Buckets

A bucket is a reason to keep a frame. A frame can match several buckets. It is stored once, and its
sidecar lists the buckets it was kept for.

Every bucket has three settings:

- `enabled`;
- a sampling `rate` (0 to 1, deterministic per request id);
- `per_camera_min_interval_s`.

| Bucket | When | Default interval |
|---|---|---|
| `positive` | The reply has predictions. | 30 s |
| `empty` | `raw` is empty: nothing at or above the threshold. Boxes only below it still count as empty. | 600 s |
| `suppressed` | A rule removed a box: `night_threshold`, `label_threshold`, `aspect`, `min_area`, `overlap` or `static`. These are false-positive candidates, or misses when the rule was wrong. | 0 |
| `verify_rejected` | The verifier rejected a candidate. | 0 |
| `verify_kept` | The verifier confirmed a candidate. | 0 |
| `near_threshold` | For some label, the top score over `raw` (suppressed boxes included) and `below_threshold` is within `margin` (default 0.1) of the request's threshold: `abs(top - threshold) <= margin`. It is per label, so an uncertain dog next to a sure person still counts. | 0 |
| `disagreement` | The verifier rejected a candidate, or in mode `frame` reported a box at or above its `min_confidence` that matches no `raw` box (same label, IoU at or above its `iou`): a miss of the model. | 0 |

**Night and IR empty frames.** `empty` has a second interval, `night_interval`.

- It is used instead of `per_camera_min_interval_s` (600 s) when the frame's scene is `night` or `ir`.
- Default: 120 s, or the day interval if that is shorter.
- Why: Blue Iris sends frames on motion only, so an empty frame in the dark means something moved
  that the model did not detect, often an animal. Those frames are worth more than an empty day
  frame.
- The dedup still drops a frame that looks like one saved in the last 10 minutes.

**What "disagreement" can and cannot measure:**

- With the night model switch (`night_model`), a night or IR frame runs on the night model only. The
  primary never sees it, so there is nothing to compare without a second inference, and none is spent.
- A forwarded frame (`routed_from` is set) can still become a `disagreement` through the night model's
  own verifier.
- Comparing the primary and the night model on the same frame is left to the offline stages.

**`below_threshold`:** with `near_threshold` on, postprocessing runs `margin` below the request's
threshold (never below the 0.01 floor).

- Boxes under the threshold are only recorded, never reported.
- Greedy NMS and its caps keep the highest scores, so the reported boxes are exactly those of a run at
  the threshold (a unit test checks this).
- At most the 20 highest are kept.

### How a frame is kept or dropped

A frame passes three checks in turn (matching buckets, then sampling and intervals, then the duplicate
check) and is saved when it passes all three.

1. The frame's matching enabled buckets are collected in `matched`.
2. A bucket passes when its sampling and its per-camera interval (since the camera's last saved frame
   in that bucket) allow it. The passing buckets become `buckets`. If none passes, the frame is
   dropped (`reason="rate"`).
3. The frame is dropped as a near duplicate (`reason="dup"`) by the rule `collect.dedup_mode` picks
   ([Near duplicates](#near-duplicates) below has the details):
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
     Frames that do not look like a recent one are not limited by it. To limit those too, set the
     bucket's interval.
4. The frame is saved, and the passing buckets' interval clocks restart.

### Near duplicates

dHash alone misses small objects, so in `both` mode a finer block test must confirm each dHash drop.

- **What dHash misses.** dHash averages a 2688 x 1520 frame into cells of about 300 x 190 px, so a
  30 x 30 px animal or a distant person in an otherwise identical night scene barely moves it. dHash
  alone drops exactly the frames with the small objects review needs.
- **The block test** (`collect::blockdiff`) looks at the same luma at 128 x 72 cells (about
  21 x 21 px). It:
  1. removes slow light changes (a 9 x 9 cell detail layer);
  2. fits the camera's gain;
  3. scores each cell against the pair's noise;
  4. calls the frames different when a connected group of changed cells qualifies.
- **Its parameters.** In `both` mode it confirms each dHash drop at `blockdiff::Params::COLLECTOR`:
  `z_cell` 5, `d_min` 8 grey levels, groups of 3 cells or more, no texture masking (the reason is under
  [Why it works this way](#why-it-works-this-way)).
- **Storm cap:** every dHash look-alike counts toward the 10-per-minute skip limit, as the duplicates of
  `dhash` mode do.
  - A look-alike the block test calls different is kept for `positive` or `empty`.
  - One whose passing buckets all skip the dedup is held to the limit, so on a rainy IR night that
    limit is never looser than in `dhash` mode.
- **What "never drops more" means:** per decision, against the same remembered frames, `both` drops a
  frame only when `dhash` would too, and a lost thumbnail only takes a drop away. Over a sequence it is
  not a guarantee: a frame `both` keeps restarts its buckets' interval clocks and is remembered, so a
  later frame can be dropped by a rate limit or as its near duplicate where `dhash` mode would have
  kept it.
- **Memory:** each remembered frame keeps a 9,216-byte thumbnail beside its hash, at most 32 per camera
  and 8 MiB over all cameras (`store::DEDUP_THUMB_BYTES`, about 28 busy cameras).
  - Past that the oldest thumbnails go first; a frame whose thumbnail is gone can no longer confirm a
    drop.
  - Forgotten cameras free theirs.
- **Cost** per frame: the luma decode dHash already does, plus about 2 ms for the thumbnail and
  about 0.4 ms per dHash look-alike the block test checks (0.38 ms, 12 ms for all 32 in the worst
  case; release build; device not recorded). The new frame's side of the test is prepared once
  per frame.
- **The sidecar** of a kept frame records what the dedup saw, in `dedup` (see
  [Sidecar JSON](../reference/file-formats.md#sidecar-json-version-1)).
- **Expect more frames than with `dhash`.** On the reviewed frames it was measured on, `both` kept
  everything a rate limit let through. The rate limits and the storm cap bound the volume.
- **Check the thresholds on live frames.** They were measured on frames the collector had already kept
  plus imported footage ([Measured](#measured)); the sidecars' `dedup` field is there for that.

#### Why it works this way

- **Why no texture masking:** the sweep's best point had texture masking 1 (6.1% missed with dHash),
  but on synthetic 2688 x 1520 scenes it saw a 30 x 30 px object at only 22, 13, 9 and 0 of 40
  positions (IR 40-70 +30, IR 20-120 +40, day 60-200 +40, day with an 80 px texture +40); 0.25 still
  missed up to 33 of 40.
  - Without it, all 160 are seen, on plain and textured backgrounds alike (a unit test holds 38 of 40
    or more per case).
  - A missed object costs more than a kept repeat: the rate limits and the storm cap bound the volume.

## Disk

- **Caps:** `collect.max_gb` (default 5) and `collect.max_age_days` (default 90, 0 = keep) are applied
  by `retention::prune_dataset`, oldest first.
  - It runs on the collector thread, which writes frames; an import (a job thread or a `train import`
    process) writes frames and index lines too, under the index lock
    ([`index.jsonl`](../reference/file-formats.md#indexjsonl)).
  - The retention sweeper asks every 10 minutes (also while collection is off, as long as the folder
    exists). That check reads only what the collector keeps in memory.
  - The folder is walked when:
    - the frames that count toward the cap exceed it by more than max(1% of the cap, 64 MiB);
    - the oldest deletable frame is past `max_age_days`;
    - or once a day; an hour after the last time when a part of the folder could not be read then, since the
      sizes may be too low.

    With collection off and both caps 0, never.
  - A write that takes the folder past the cap by that margin starts a pass at once (at most every
    30 s).
  - A pass still trims to exactly the cap and never deletes a frame earlier than the limits say.
  - A pass ends early while another process, such as a `train autolabel` command, holds the dataset's label or
    index lock for more than a moment. The Collect tab shows it under *Last error* until a pass gets through,
    unless a real error stands there; the log has it either way. The next pass deletes the rest; it comes by the
    rules above, so a folder over the cap by less than that margin, or with only leftovers of an interrupted write,
    can wait for the daily one.
  - A pass re-reads only the day folders that changed since the last one (the folder's time and its
    `index.jsonl`'s size and time); every day folder is read again at least hourly while passes run.
  - It deletes only frames in the [dataset layout](../reference/file-formats.md#layout): the image,
    the sidecar and the frame's `.labels.json`. It never deletes `review-queue.jsonl`, `spots/` or
    anything else. A frame in the review queue is pruned like any other.
- **What is protected:** these frames are never deleted and do not count toward `max_gb`:
  - a reviewed or skipped frame;
  - a frame that was reviewed before a re-label sent it back;
  - a frame with a human decision on it. A human decision is a box you accepted, rejected, drew, moved or gave
    another class, an unsure mark, or a confirmed empty frame. Another spelling of the same class is none
    (`motorbike` on a box the class list calls `motorcycle`): such a box is as decided or undecided as it would
    be without it;
  - a frame with boxes waiting for review, because an auto-label run takes hours. Such frames can take
    the folder past `max_gb`; the disk guard still protects the volume, and the Collect tab's disk
    line shows them;
  - a frame whose label file cannot be read, in case it holds a person's work.

  An image you put into a day folder yourself is never deleted either. The clean-up takes an image for a
  collected frame only when its day's `index.jsonl` lists it, or when it has both a frame's name (it starts with
  the time stamp the collector and imports write) and its sidecar. A `.json` that LabelMe wrote beside your
  image changes nothing, and stays too. Your image does not count toward `max_gb`, and it is no frame of the
  dataset: copy it to a folder outside this one and add it from there with [Import](import.md), which never reads
  the dataset folder itself.

  A label file with nothing left to look at does not protect its frame. That covers an auto-label
  run that found nothing, boxes a labeler dismissed or accepted at a parked spot, and bulk rejects by
  score, by class or as a stacked duplicate.
- **What the Collect tab shows.** The size cap applies to the frames that can be deleted.
  - Frames that `blue-onyx-prism train import` or `repair-index` writes while the service runs are counted while
    any page of the service is open. Home and the Train area's strip show them within a minute or two, later on a
    slow network share with many day folders. The Collect tab's own figures are those of when it was opened:
    reload it.
  - The *Disk used (frames and their details files)* line shows the total, the part that counts
    toward the cap, the protected reviewed data, and the images put into the folder by hand.
  - Units: SI, by the pages' one byte rule (GB from 1 GB on, whole MB from 10 MB), all in the total's
    unit. The total is the sum of the parts as shown (all from the store's figures of one
    moment). A part too small to show in that unit is written on its own ("12 MB" beside GB).
  - The cap itself is binary, `max_gb` GiB (the field reads *Max size (GiB)*); the line names it and
    its SI size (*the 5 GiB limit (5.4 GB)*).
  - The Storage card's *Dataset folder* row is larger: it measures the whole folder (labels, indexes
    and review files too), exported frames included; see
    [the Storage card](../guides/web-ui.md#disk-use-the-storage-card).
  - The protected figure can lag a review until the next pass (a day at most).
- **Low disk:** if free space under the folder drops below 1 GB (`retention::MIN_FREE_MB`, the same
  threshold as the low-space warning), or a write fails with a full disk or exhausted quota:
  - collection stops with a warning;
  - `dataset_collect_disabled` becomes 1 and frames count as `dataset_dropped_total{reason="disk"}`;
  - the Dataset and Home pages show the reason.
  - It starts again by itself once 1.25 GB is free (the stop point plus `store::REARM_MARGIN_MB`,
    256 MB), checked every 30 seconds whether or not frames arrive. **Resume** on the page or a change
    to the `collect` settings restart it sooner. If free space cannot be read, only those two do.
- **The folder's drive is gone** (an unplugged or unmounted drive, a share that is offline):
  - nothing is saved, and nothing is created in its place. Detection goes on as usual. Frames count as
    `dataset_dropped_total{reason="disk"}`;
  - `dataset_collect_disabled` turns 1 and `dataset_bytes` 0 when the collector notices: with the next frame, or
    at its next clean-up check (every 10 minutes) when none arrives. Home, the Collect tab and `/v1/dataset` look
    for the folder themselves;
  - Home, the Collect tab and `/v1/dataset` (`folder_problem`) name the folder and show no counts for it; the log
    has one warning, and one line when the folder is back;
  - collecting starts again by itself within a minute once the folder is there, with its counts read again. Or
    choose another folder on the Collect tab.
- **When a missing folder is created:** the default folder (`dataset` under the data folder) with the first
  frame; a folder you chose (`collect.dir`) only when the folder it is in exists, and never more than that one
  level. So give the dataset a folder inside a folder on the drive (`D:\cctv\dataset`,
  `/mnt/usb/cctv/dataset`), and create the upper one (`cctv`) yourself first.
  - A chosen folder that the service has seen, or has reported missing, is not created again until the service
    restarts, even when something else has made the folder above it again. If you deleted it yourself, or it is
    new and its upper folder was missing at first, create it by hand.
  - `blue-onyx-prism train import` creates no dataset folder while one you chose (`collect.dir` or `collect.review_dir`)
    is not there: it cannot know whether the service saw one there. Connect the drive, or create the import's
    folder yourself if it is new.
  - A dataset folder that is a link to a folder that is gone is missing too, also the default one.
- **After a restart with the drive gone, a folder left in its place looks like a new one.** The service then
  remembers nothing, so frames can go to the system disk in these cases:
  - *Linux: an empty mount point.* When a drive is unmounted, its mount point (`/mnt/usb`) often stays behind as
    an empty folder. Frames for `/mnt/usb/dataset` would go there, and so would those of a mount point used as
    the dataset folder itself (that one also while the service runs). `/mnt/usb/cctv/dataset` is safe: its parent
    is gone with the drive.
  - *Logs, the cache, saved images or the training folder on the same drive.* They are created with every folder
    above them, so `/mnt/usb/cctv/logs` makes `cctv` again. Keep them outside the folder the dataset is in. Never
    put the training folder (`training.dir`) inside the dataset folder: a job then makes the dataset folder itself
    again, also while the service runs.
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
- **Last error:** the last failure with its time. It stays after later frames save, so check the time. A
  missing folder goes from here once it is back. With no error, a clean-up that waits for another program is told
  here ([Disk](#disk)); it does not stop frames from being saved.
- **A sentence** (`note`) when collection is on and nothing was saved: "Blue Iris has not sent any images
  since this service started" with no requests at all; otherwise how many images arrived and the likely
  reason.

Home shows one Dataset line:

- collecting, stopped or not collecting;
- the frames collected, the frames to review and reviewed (the Train area's counts, the same words and
  definitions as its strip);
- a link to the Collect tab;
- while collection is stopped, the stop reason below it. While the folder is not available, "folder not
  available" in place of the frames collected.

**Test page uploads** are never collected, so a test image `dog.jpg` does not become a camera `dog`.

- The page's script sends the header `x-prism-no-collect` to the API routes.
- The form path `POST /test` marks the request itself.

The full `/v1/dataset` answer is its row in the [HTTP API routes](../reference/http-api.md#routes).

## Metrics

The collector's Prometheus series (all names are also in the
[metrics reference](../reference/metrics.md#metrics)):

| Metric | Meaning |
|---|---|
| `blue_onyx_prism_dataset_requests_total` | Detection requests received, Test page uploads excluded. |
| `blue_onyx_prism_dataset_offered_total` | Answered requests handed to the collector while it was on. |
| `blue_onyx_prism_dataset_saved_total` | Frames saved (once each). |
| `blue_onyx_prism_dataset_no_bucket_total` | Frames that matched no enabled bucket. |
| `blue_onyx_prism_dataset_frames_total{bucket}` | Frames saved per bucket (a frame counts in each bucket it was kept for). |
| `blue_onyx_prism_dataset_dropped_total{reason}` | `queue_full`, `rate`, `dup`, `disk`, `error`. |
| `blue_onyx_prism_dataset_bytes` | Image and sidecar bytes in the folder (from the index). 0 while the folder is not available. |
| `blue_onyx_prism_dataset_collect_disabled` | 1 while collection is stopped for disk space or because its folder is not available. A missing folder is noticed with the next frame, or within 10 minutes. |

## How the later stages use it

- **Review tab** (`/train/review`, see [Reviewing frames](review.md)):
  - reads `review-queue.jsonl` (or every indexed frame) and sorts it by uncertainty;
  - shows the `predictions`, `suppressed`, `below_threshold` and `verify.found` boxes from the sidecar;
  - writes `<stem>.labels.json` beside the frame; exports YOLO / COCO / X-AnyLabeling / a benchmark set.
  - Rejected boxes are kept as hard-negative evidence. Frames confirmed empty become negative images.
- **Auto-label** (offline, training env; see [Auto-label](autolabel.md)):
  - re-detects `empty` frames with the large labellers; a confident box is a candidate miss;
  - uses `below_threshold` and `verify.found` as cheap hints;
  - adds its boxes (`source: auto`) to the label files through the merge rule (see
    [How later proposals merge](review.md#how-later-proposals-merge)).
- **Dataset assembly** (the export does the first part):
  - splits by whole camera days (camera and date folder), so frames of one camera on one day never sit
    on both sides; other days of a held-out camera can train unless the export names that camera. An
    export of a single camera day has no `val` split, so a run holds out a share of its frames, with a
    warning that frames of one day are similar;
  - uses a frame once when several ticked exports hold it (by the flat image name; the held-out copy
    wins);
  - balances by scene, class, camera or camera day only when asked (off by default,
    [Assembly](export.md#assembly) step 7).

  `dhash` is not used here: the collector and the import drop near duplicates when frames are saved,
  each within its own window ([Imported frames](../reference/file-formats.md#imported-frames)), and
  nothing compares frames across days when a dataset is assembled.
- **Import:** imported footage uses the same layout and sidecar, with `source` and `provenance`
  added ([Imported frames](../reference/file-formats.md#imported-frames); the job is on
  [Footage import](import.md)).
- **Benchmark "Your cameras"** (dataset id `cameras`, [Your cameras](../guides/benchmark.md#your-cameras)):
  - It takes the reviewed frames of the folder under review, selected by the export's rules in memory
    (no export, no lock, nothing written in the folder; a label file that changes while it is read is
    left out that time).
  - Each frame is named by its export flat name (`<scene>.<camera>.<date>.<stem>.jpg`) and carries its
    camera day as its group.
  - A trained model runs without the frames its run trained or validated on.
  - A run writes, beside `benchmark.json` (next to the config file):

    ```text
    benchmark.json                         results; the cameras set's frames without their boxes
    benchmark-preds.json                   stored predictions (per frame its `group`, the camera day)
    benchmark-gt.json                      the labels the run scored the set against (version 1):
                                             {version, set: "cameras", dir, created, classes, size_floor,
                                              frames: [{file, frame, width, height, revision, boxes}],
                                              reviewed: {<file>: <label revision>, ...}}
    ```

  - `revision` is the label file's (see
    [Saving, revisions and bulk accept](review.md#saving-revisions-and-bulk-accept)).
  - `reviewed` lists every reviewed frame at the time, so a frame reviewed later counts as new.
  - The file is written through a temporary file and a rename; one of a newer version is refused,
    never moved aside. A re-score (`POST /v1/benchmark/rescore`, `benchmark --rescore`) replaces it.

## Measured

On 3,598 reviewed frames (2,087 pairs of one camera and scene within 10 minutes), the `both` rule missed 0 of
1,009 pairs that differ by a labelled object, against 55.5% for dHash <= 6 alone (`dhash` mode); the
full table, the replay and the caveats are in
[Collector near-duplicate measurements](../research/collector-dedup-2026-11.md).

## Related

- [Training overview](README.md)
- [Footage import](import.md)
- [Auto-label](autolabel.md)
- [Reviewing frames](review.md)
- [Dataset file formats](../reference/file-formats.md)
- [Configuration reference](../reference/config.md#the-config-file)
- [Monitoring](../guides/monitoring.md)
