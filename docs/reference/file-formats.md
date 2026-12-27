# Dataset file formats

What the dataset collector, the footage import and the Review tab write on disk: the folder layout,
the sidecar JSON beside each frame, the index files and the label file; the
[record of an X-AnyLabeling export](#x-anylabeling-export-record); and the
[training ledger](#training-ledger). For how collection and review work, see
[Collecting frames](../training/collect.md).

## Layout

```
<dir>/                                   collect.dir, default <data root>/dataset
  review-queue.jsonl                     frames sent to review (the review page consumes it)
  spots/<camera>.json                    parked spots of the camera (below, Review labels: Spots)
  refine/report.json                     report of the last full dataset check (training/dataset-check.md)
  refine/report-quick.json               report of the last quick check (`mode: model`; each mode keeps its own)
  <scene>/                               day | night | ir (src/image_stats.rs)
    <camera>/                            camera folder (see below)
      <YYYY-MM-DD>/                      date in the configured `timezone` (UTC before that key)
        index.jsonl                      one line per frame of this folder
        <ts>_<request_id>.jpg            the frame
        <ts>_<request_id>.json           its sidecar
```

- **`<ts>`** is the frame's time to the millisecond, as wall time in the configured `timezone` followed by
  its offset from UTC: `YYYYMMDDTHHMMSSmmm` + `-hhmm` west of UTC (`20261022T053456789-0700`), `phhmm` east
  of it (`20261022T180456789p0530`; `p`, because a stem allows only `[A-Za-z0-9_-]` and `+` is a space in a
  URL), `Z` at offset 0 (`20261022T123456789Z`). Its first 8 digits are always the day folder's date.
  `<request_id>` is the request's id from the logs and the `X-Request-Id` header, limited to
  `[A-Za-z0-9_-]` and at most 32 characters.
- **Time zone.** Frames written before the `timezone` key have UTC day folders and `...Z` stems; they stay
  where they are, and every reader takes both forms (`clock::parse_frame_stamp`). Only new frames follow the
  zone, and a change of `timezone` applies from the next frame. At the switch, a UTC folder and a folder
  of the zone can have the same name and then hold frames of both: this moves at most one day boundary of
  each camera, by the zone's offset. The sidecar's `timestamp` and the index's stay UTC.
- **`<camera>`** is the camera part of `static_memory::camera_key`: the upload's file name up to the
  first `.`, without trailing digits, `_` and `-`, lowercase. So `Driveway.20240101_120000.jpg` becomes
  `driveway`.
  - A generic name (`image.jpg`, `blob`, ...) becomes `frame-<w>x<h>`.
  - Only `[a-z0-9_-]` is kept, at most 64 characters.
  - A Windows device name (`aux`, `con`, `nul`, `prn`, `com0`-`com9`, `lpt0`-`lpt9`) gets a `_` (`aux_`) on
    every OS, because Windows cannot create such a folder and a dataset may be copied there. A camera folder
    `aux`, `con`, `nul` or `prn` already written on Linux or macOS stays readable, but that camera's new
    frames go to `<name>_`, so it shows as two cameras.
  - Rate limits and dedup work per camera folder and client address, across models: frames from
    another address with the same camera name (a script, a test client) never use up the camera's
    rate limits or count as its near duplicates. The folder and `camera_key` never include the
    address, so the camera's frames stay in one folder whatever sends them.
- **The `.jpg`** is the upload byte for byte when it is a JPEG (`image.original: true`). Any other
  format is re-encoded as a quality-92 JPEG (`original: false`).
- **Writes** go to a temporary file in the same folder and are then renamed, in a fixed order: image
  first, then sidecar, then the index line.
  - A sidecar always has its image.
  - A frame counts as complete once its sidecar exists.
  - Temporary files of an interrupted write (`.<name>.<uuid>.tmp`) are deleted by retention after an
    hour. So is a sidecar left without its image (`<stem>.json` older than an hour, no `.jpg`, no
    protected `.labels.json`).
- **Files another OS left.** A folder copied from a Mac to exFAT, FAT or SMB holds a macOS AppleDouble
  file `._<name>` beside every file, plus `.DS_Store` (`layout::is_os_metadata`). They are no frames,
  label files or strays. Every scan skips them, and retention never deletes them: they are another OS's
  files, so a day folder holding them stays (with only them in it) after its frames are pruned.

## Sidecar JSON (version 1)

```json
{
  "version": 1,
  "id": "20261022T123456789Z_ab12cd34",
  "request_id": "ab12cd34",
  "timestamp": "2026-10-22T12:34:56.789Z",
  "model": "IPcam-general",
  "device": "openvino:cpu",
  "routed_from": "primary-model",
  "image_name": "Driveway.20261022_123456.jpg",
  "camera": "driveway",
  "camera_key": "IPcam-general|cam:driveway",
  "peer": "192.168.1.20",
  "scene": "ir",
  "stats": {"mean_luma": 61.2, "chroma_spread": 0.4, "tint_spread": 0.3, "is_ir": true, "is_dark": false},
  "width": 1920, "height": 1080,
  "image": {"file": "20261022T123456789Z_ab12cd34.jpg", "bytes": 412345, "original": true},
  "threshold": 0.5,
  "near_margin": 0.1,
  "raw": [{"label": "person", "score": 0.55, "box": [812.0, 400.5, 870.2, 560.0]}],
  "below_threshold": [{"label": "dog", "score": 0.43, "box": [100.0, 700.0, 180.0, 760.0]}],
  "suppressed": [{"label": "person", "score": 0.55, "box": [812.0, 400.5, 870.2, 560.0], "reason": "night_threshold"}],
  "predictions": [],
  "verify": {
    "verifier": "yolo26s", "mode": "frame", "failure": null,
    "candidates": [{"label": "person", "score": 0.7, "box": [10, 10, 50, 90], "outcome": "rejected"}],
    "found": [{"label": "car", "score": 0.61, "box": [600, 500, 900, 700]}],
    "min_confidence": 0.3, "iou": 0.3
  },
  "buckets": ["suppressed", "near_threshold"],
  "matched": ["suppressed", "near_threshold"],
  "dhash": "f0e1d2c3b4a59687",
  "dedup": {"mode": "both", "nearest_hamming": 4, "block_max_z": 23.5, "block_largest_blob": 7, "decided_by": "blockdiff"}
}
```

**Optional fields:**

- `dedup` is what the collector's dedup saw when it kept the frame ([Near duplicates](../training/collect.md#near-duplicates)):
  `mode` (`both` or `dhash`), `nearest_hamming` (the smallest dHash distance over every remembered
  frame of the camera in the window, any scene; absent without one), `block_max_z` and
  `block_largest_blob` (one block-test verdict, its largest |z| and its largest changed group in cells:
  on a near duplicate saved for a bucket that skips the dedup, the verdict of the frame that confirmed
  it; otherwise the closest call among the dHash look-alikes it checked, the smallest changed group;
  absent when it checked none) and `decided_by`: `no_reference`, `dhash` (no look-alike), `blockdiff` (the block
  test saw a change against every look-alike it checked), `unchecked` (look-alikes, none it could check:
  another scene or an evicted thumbnail) or `skips_dedup` (a near duplicate saved for a bucket that skips
  the dedup). Absent on imported frames and frames saved before it was recorded; older readers ignore it.
- `routed_from` is absent when the frame was not forwarded by another model.
- `peer` is the address the upload came from (an IPv4 client on a dual-stack socket as plain IPv4).
  Absent on imported frames and frames saved before it was recorded. The field is only written: nothing
  reads it back (older readers ignore it too), and it is never part of the folder or `camera_key`. The
  collector keys its in-memory per-camera rate limits and dedup by the request's client (loopback is one
  client, IPv6 counts by its /64), never by a saved sidecar.
- `near_margin` and `below_threshold` appear only with `near_threshold` on.
- `verify` appears only when the request went through the verifier. Its `failure` is set when
  candidates stayed unverified (`timeout`, `busy`, `not ready`, ...).
- `found` appears in frame mode only: crop-mode verifier boxes are in crop coordinates and are not
  kept.
- `source` and `provenance` appear on imported frames only (below).

**Detections:**

- Every box is `[x1, y1, x2, y2]` in pixels of the original frame, clamped to the frame and rounded to
  0.1 px. Scores are rounded to 4 decimals.
- `raw` holds the model's detections at or above the threshold, after NMS and before any rule or the
  object filter.
- `predictions` is exactly the reply: object filter applied, verifier rejections removed.
- `suppressed` lists every box a rule removed, plus the verifier's rejections (`reason: "verify"`).
- Labels are the model's class names (`class_<n>` for an id beyond the class list).

**Versioning:** `version` is bumped when a field changes meaning or is removed. Adding a field keeps
the version. Readers ignore unknown fields and skip records with a newer `version` than they know.

### Imported frames

Frames of a footage import (`train import`, docs/training/import.md) use the same layout,
file names `<ts>_imp-<import id>-<n>.jpg` (`<ts>` and the day folder in the configured `timezone`, as
above), and a version-1 sidecar with no detections (`raw`, `predictions`, `suppressed` empty, `buckets`
empty, `model: "import"`, `threshold: 0`) plus:

```json
{
  "source": "import:20261023-055526-88d5",
  "provenance": {
    "import_id": "20261023-055526-88d5",
    "kind": "video",
    "path": "/footage/2018-03-07.17-00-00.17-05-00.school.G419.r13.avi",
    "license": "CC BY 4.0 (MEVA, mevadata.org)",
    "license_confirmed": true,
    "confirmed_at": "2026-10-23T05:41:02.115Z",
    "time_offset_s": 36.0
  }
}
```

- `kind`: `video`, `image`, `url` (with `url`, without its query and fragment, where tokens are, except the
  video ID of YouTube, Facebook and Dailymotion links; and `site`: what yt-dlp reported (from a page without a
  site of its own only what the URL without its query shows), such as the title,
  uploader, page URL and the site's licence) or `dataset` (with `dataset`, the pinned resource, and
  `attribution`; nothing to confirm).
- `time_offset_s`: seconds from the start of the video (absent for an image). `timestamp` is the
  recording time when the file name has one (Blue Iris, MEVA), else the file's modification time.
  A Blue Iris name holds its computer's wall time and is read in the configured `timezone` (at a
  daylight-saving fold, the earlier of the two hours); a MEVA name is UTC. Set `timezone` to Blue Iris's
  zone, so imported and collected frames of one hour share a day folder. Imports made before the key
  read Blue Iris names as UTC. Importing the same footage again skips its frames (same camera,
  millisecond and dHash) also when the earlier copy was named in another zone or in UTC, except a Blue
  Iris clip imported before the key: its time was read differently.
- The camera folder is `--camera`, else the Blue Iris camera of the file name, `meva-<site>-<camera>`
  for MEVA, a URL's host, or `import`, named by the collector's rule above (a Windows device name such
  as `--camera COM1` becomes `com1_`).
- The import appends its frames to `review-queue.jsonl` and one line to `<dir>/imports.jsonl` (id,
  time, source, kind, licence, attribution, frames, cameras, frames per scene, videos), which the Collect tab
  lists. `videos` (since 0.3.1; absent without any) has one entry for each video of which every kept frame is
  in the dataset, by which a later import [skips the same video](../training/import.md#sources): `name` (file name, or
  the URL without its query), `camera`, `print` (`<size>-<SHA-256 of the first and last MiB>`, of the whole file
  when it is smaller), `site` (`<extractor>:<id>`, for the sites whose ID is enough), `seconds` (its length)
  and `frames` (`<scene>/<camera>/<date>/<stem>.jpg`; also those an earlier import had written, which the line's
  own `frames` does not count). Imported frames have no bucket, so the scene x bucket table does
  not count them; the frame total and the camera table do.

### `index.jsonl`

One JSON object per line, appended when a frame is saved:

```json
{"id": "...", "timestamp": "...", "scene": "ir", "camera": "driveway", "model": "IPcam-general", "buckets": ["suppressed"], "labels": [], "bytes": 415000}
```

- `bytes` is the image plus the sidecar.
- When frames are deleted, retention takes their lines out of the day's index, atomically. Every other line stays
  as it is, also one with fields this version does not know, and a damaged one while the folder holds an image.
- Every writer of an index takes `<dataset root>/.index.lock`: the collector's and an import's appends,
  and retention's rewrite together with its removal of emptied day, camera and scene folders. A day
  whose index names frames that are gone (an interrupted prune), and an empty day folder, are repaired
  by the next retention pass the same way.
- At startup, the service rebuilds the Collect tab's summary (counts by scene x bucket, by detected
  class and per camera, bytes, the newest 8 frames per bucket) from the index files.

### Frames by detected class

The Collect tab's **Frames by detected class** table counts frames per class and scene (`by_label`
in `GET /v1/dataset`).

- The classes are the `labels` of the index line: the reply's predictions at collection time, not
  reviewed labels. Reviewed labels are counted on the Dataset tab and in the export report.
- A frame counts once per class, however many boxes of that class it has.
- A frame without a prediction counts under `(none)`.
- Rows are sorted by total frames, most first. `(none)` is last.

### `review-queue.jsonl`

The Collect tab's **Send to review** appends one line per ticked frame that is not queued yet:

```json
{"version": 1, "frame": "ir/driveway/2026-10-22/<stem>.jpg", "sidecar": "ir/driveway/2026-10-22/<stem>.json", "id": "<stem>", "buckets": ["suppressed"], "scene": "ir", "camera": "driveway", "queued_at": "2026-10-22T13:00:00.000Z"}
```

Paths are relative to the dataset folder, with `/` separators. The page and the HTTP routes accept
only `<day|night|ir>/<camera>/<YYYY-MM-DD>/<stem>.jpg` with those character sets. A path that does not
resolve inside the folder to a regular file (symlinks refused) is a 404.

## Label file (version 1)

```json
{
  "version": 1,
  "status": "reviewed",
  "empty_confirmed": false,
  "boxes": [
    {"label": "person", "bbox": [812.0, 400.5, 870.2, 560.0], "source": "model", "score": 0.55,
     "state": "accepted", "origin": "suppressed", "reason": "night_threshold"},
    {"label": "raccoon", "bbox": [100.0, 700.0, 180.0, 760.0], "source": "model", "score": 0.43,
     "state": "accepted", "origin": "below_threshold", "model_label": "cat"},
    {"label": "dog", "bbox": [10.0, 10.0, 50.0, 90.0], "source": "model", "score": 0.71,
     "state": "rejected", "origin": "prediction"},
    {"label": "deer", "bbox": [600.0, 500.0, 900.0, 700.0], "source": "human", "state": "added"}
  ],
  "reviewed_at": "2026-10-22T13:05:00.000Z",
  "classes_version": "3f2a9c0d1e4b5a68"
}
```

- **`status`:** `unreviewed`, `reviewed` (every box decided, exported) or `skipped` (never exported).
- **`bbox`:** `[x0, y0, x1, y1]` in pixels of the original frame. Boxes are ordered and clamped to the
  frame on save, and both sides must be at least 1 px. A smaller one that no person made is left out of the save;
  a smaller one a person made refuses it.
- **`source`:** `model` (from the sidecar), `auto` (the auto-labeler) or `human` (drawn on the page).
- **`state`:**
  - `accepted`: a model or auto box that is a real object;
  - `added`: a box the reviewer drew (a miss);
  - `rejected`: a wrong box. It is kept as hard-negative evidence and never becomes a training label;
    a pending auto box rejected in bulk for its score has `reason: "low_score"`, a box rejected for an
    unwanted class (outside the list, or in `collect.hidden_classes`) `reason: "other_class"`, a box a
    labelers run set aside for its score `reason: "auto_dismissed"`, a box it set aside at a spot you
    rejected `reason: "spot_dismissed"`, a pending proposal the size floor rule set aside
    `reason: "size_floor"` (below);
  - `pending`: not decided yet. Only `unreviewed` and `skipped` files have pending boxes.
- **`origin`** (model boxes): `prediction` (the reply), `suppressed` (with the rule in `reason`),
  `below_threshold`, or `verify_found` (a box the frame-mode verifier found that matches nothing else).
- **`model_label`:** the label the model gave, when the reviewer changed it or it was mapped onto the
  class list's spelling (pre-fill, auto-label runs, *Reject boxes of unwanted classes*).
- **`orig_bbox`:** the proposed box before the reviewer moved or resized it (set by the page; checked
  and clamped like `bbox`, dropped when equal to it).
- **`difficult`** (written only when true): the reviewer marked the box *unsure* (Review tab `t`), a
  real object they cannot name for sure (PASCAL VOC `difficult`). It is an [ignore region](../training/export.md#ignore-regions):
  left out of the YOLO labels and listed in `ignore.json`, `ignore` in the benchmark manifest. It carries
  `"attributes": {"difficult": true}` in COCO and `difficult` in X-AnyLabeling (both ways). Cleared on a
  rejected box.
- **`reject_reason`** (optional, rejected boxes only): why the reviewer rejected it (Review tab,
  Shift+1-9 after `d`): `false_positive`, `duplicate`, `insect_web`, `rain_snow`, `ir_glare`,
  `reflection`, `static_object`, `other_object`, `too_small`. Absent = a plain false positive; a
  value this build does not know (a newer build's) loads and is written back unchanged (the API refuses
  one it is sent). Separate from `reason`, which is provenance. Copied to `hard_negatives.json`, which
  leaves out `duplicate` and `too_small` boxes (they sit on real objects). `too_small` (the *Too small*
  button of the decision card, or its reason chip) also makes the box an
  [ignore region](../training/export.md#ignore-regions), and like `duplicate` it says nothing about the spot, so the repeats
  history and "rejected here N times" skip it. Frames reviewed earlier follow this without a rewrite.
- **`reason: "auto_dismissed"`** (a *hidden* box on the Review tab): a labelers run found the box at a
  fused score below 0.15 on a frame nobody had reviewed. Those boxes were 5% real on public sets and 0% on
  a fixed camera, so they do not take a reviewer's time ([Likely, unlikely and hidden boxes](../training/autolabel.md#likely-unlikely-and-hidden-boxes)).
  The box is `rejected` so that it is no label and no live box, but nobody judged it: it is left out of
  `hard_negatives.json` and the repeats history, and a later run may replace it. Nothing is lost. Press
  `i` or *Show N hidden* on the page, or filter by `auto=dismissed`; accepting the box clears the reason, and
  so does rejecting it by hand, which makes it an ordinary negative. A frame with such a box is never
  saved in bulk (`auto=accept`, `auto=repeats`): a saved frame claims it is complete. A reviewer who saves it
  has been told how many are hidden, and a real object among them then counts as background, like any
  object left unlabelled.
- **`reason: "spot_dismissed"`** (a *hidden* box too): a labelers run found the box at a spot you rejected
  on at least 2 frames ([Spot memory of fixed cameras](../training/autolabel.md#spot-memory-of-fixed-cameras)). Every reader treats
  it exactly like `auto_dismissed`: no hard negative, not in the repeats history, `auto=dismissed` finds
  it, a later run may replace it, no bulk save takes its frame. `spot_rejections` holds the frames rejected
  there when the run looked, for the page's *hidden: you rejected this spot N times*.
- **`reason: "size_floor"`** (a *hidden* box too, *hidden: under the size floor*): the Refine tab's *Too
  small* rule set aside a pending model or auto proposal under the saved [size floor](../training/export.md#size-floor) on an
  unreviewed frame. Every reader treats it exactly like `auto_dismissed`: no ignore region (nobody looked,
  so it is not known to be a real object), no hard negative, not in the repeats history, no reviewer's
  decision, `auto=dismissed` finds it, no bulk save takes its frame; accepting or rejecting it by hand
  clears the reason (a reject with *Too small* then makes it an ordinary ignore region). The rule's
  *Restore* puts those the saved floor no longer covers (all of them when it is off) back to pending on
  unreviewed frames. A later labelers run brings one back only when what it finds is not under the floor in
  force. Like the other dismissals it keeps no frame from retention: an unreviewed frame with nothing but
  dismissals and no reviewer's decision ages out.
- **`reason: "parked_spot"`** with **`parked`** (`{since, bbox}`, the spot's date and own box): a labelers
  run accepted the box at a parked spot. It stays out of the repeats history, because a rule made the
  decision. The frame stays `unreviewed`, with `repeat_spot` set. Rejecting the box clears both fields,
  and then it is a look like any other.
- **`likely`** (written only when true): a labelers run's box with a fused score of 0.25 or more and a
  yes to the VLM's yes/no question, 77% real on public sets and 96% on a fixed camera. It is listed first,
  and the frame comes first in the queue. `triage` stays `review`. Boxes of older runs have no `likely`,
  and a seven-way VLM answer never gives one.
- **`audit`** (written only when true): one of the boxes that would have been dismissed, about 2%, left
  pending with the reason *audit sample: normally hidden*, so that the filter can be checked. A hash of
  the frame, the label and the whole-pixel box picks them, so a rerun picks the same boxes.
- **`empty_confirmed`:** the frame holds no object of any class. It is a hard-negative image, and it
  cannot have accepted or added boxes.
- **`classes_version`:** the first 16 hex digits of the SHA-256 of the class list (`collect.classes`,
  names joined by `\n`). The page flags a frame that was reviewed with another list.
- **`disagreement`:** set by a re-label with a trained model (`train autolabel --with-model`) when its
  detections disagree with the reviewed labels (`"re-label by night-yolo26n: 1 new box, 1 missed"`), or
  by a `--missing-only` run that found an object with no box (`"re-label by a, b: 2 new boxes"`); the
  file goes back to `unreviewed` and the Review queue lists it first. Cleared when the frame is saved
  as reviewed or skipped. At most 500 characters.
- **`auto_run`:** `{"at": "<RFC 3339>", "labeler": "mm-gdino-tiny + rfdetr-large + ..."}`, the last
  labelers-mode auto-label run that looked at the frame, boxes found or not (a frame with nothing found
  gets a label file with just this). A later run of the same labelers skips the frame unless its filter
  has `again=1`. The page round-trips it.
- **`bulk_accepted`:** `true` when the file was saved by a bulk accept (`POST /v1/review/accept-auto`,
  `accept-repeats`) rather than by a reviewer looking at the frame. Any other save clears it.
- **`repeat_spot`** (written only when true): a spot edit ("Reject / Accept this spot on all frames",
  `POST /v1/review/reject-spot` / `accept-spot`) changed boxes of this unreviewed frame. The boxes it
  rejected or accepted carry `reason: repeat_spot` when they had no provenance. With no pending box left
  the frame is *repeat-only*: last in the queue, `auto=repeats`, saved in bulk by `POST
  /v1/review/accept-repeats`. Cleared once the frame is reviewed or skipped.
- **`overlaps_checked`** (written only when true): the reviewer saved the frame as reviewed with stacked
  or overlapping boxes still on it, so they looked and kept them (two real nested cars). `auto=overlaps`
  passes the frame over and `POST /v1/review/reject-stacked` leaves it alone. Kept by saves; cleared when
  a merge adds a box. The Review page decides it on every reviewed save: true when a stack or an
  overlapping pair is left, whatever made it on that visit (a box drawn, moved or relabelled by hand, or
  an accepted `refine` suggestion, whose accept alone ends the flag on the file). That is sound because
  the save is the look: the page marks every pair it holds (the `dup` / `overlap` chips, "Overlap: a+b" in
  the progress line, "Overlaps box N" with `x` on the selected box), and the save's check pass steps
  through every decided box not looked at on that visit, so the partner of a new pair is shown before the
  save unless the reviewer looked at it already or saves again past the check.
- **`checked_before_reopen`** (written only when true): a rerun's new box took `overlaps_checked` off this
  frame. `POST /v1/review/restore-reopened` gives it back; a restore, a save or an accept-spot of a new box
  clears this field.
- **`overlap_suggestions`** (written only when not empty, at most 64): what the overlap check
  (`train overlaps`, [Overlap suggestions](../training/autolabel.md#overlap-suggestions)) suggests for overlapping
  pairs. Suggestions only: they change no box, status or `reviewed_at`.

  ```json
  {"a": [812.0, 314.6, 2589.1, 1507.5], "b": [857.0, 314.0, 1828.0, 996.0], "verdict": "drop_b",
   "why": "A closer look found only the kept box (0.61): 2 detectors (gdino, rfdetr) found it, 1 detector (serving) found the dropped one",
   "kept_score": 0.61, "other_score": 0.19}
  ```

  `a`, `b`: the two boxes by `bbox`, the lower first. That is the key: a suggestion whose boxes moved or
  went, or whose pair is no longer open, is stale and ignored, and so is any suggestion on a skipped or
  `overlaps_checked` frame. `verdict`: `drop_a`, `drop_b`, `two_objects`, or `unclear` (looked at, no
  suggestion: the page shows nothing, a rerun passes it over; an unknown value loads and is ignored).
  `kept_score`: the zoom's score on the kept box; `other_score`: the best other detection on the box to
  drop, 0 if none (`two_objects`: the zoom's scores on `a` and `b`). `low_confidence`: the zoom gave no
  answer, so only the witnesses speak. `weak`: `other_score` >= 0.3, where 6 of 17 judged drops removed a
  real object; the page warns. Kept by saves, merges, X-AnyLabeling imports and every bulk edit; a save
  whose body has no `overlap_suggestions` key keeps the stored list (a key that is there, `[]` too, is
  the client's list).
- **`refine`** (written only when not empty, at most 64): what the dataset check (`train refine`,
  [Dataset check](../training/dataset-check.md)) suggests. Suggestions only: the check changes no
  box, status or `reviewed_at`, and nothing but this list.

  ```json
  {"kind": "add", "bbox": [412.0, 220.5, 498.0, 371.0], "label": "person", "score": 0.82,
   "why": "a model that never saw this camera-day found a person here, score 0.82", "run": "<check id>"}
  ```

  `kind`: `add` (a box for an object no box labels: `bbox`, `label`), `relabel` (another class for a
  training box: `target` and `label`), `verify` (a training box no model found: `target`) or `tighten` (a
  better-fitting `bbox` for a loose label `target`, written by the check's closer look: RF-DETR L on a crop
  of the label and the fold model's box, docs/training/dataset-check.md "Closer look at loose labels (`tighten`)"; `score` is RF-DETR
  L's, `label` absent; the box may be tighter than the label, larger or shifted).
  `target` names an existing box by its exact `bbox`: that is the key. `target_label` (written by the check
  for `verify`, `relabel` and `tighten`; same bounds as `label`): the label of that box when the check ran, compared
  trimmed and case-insensitive, so of two boxes of different objects with the very same `bbox` the suggestion
  names the right one; without it (files of the first checks) the `bbox` alone is the key. `score`: the fold
  model's score, 0 to 1 (a quick check's, `train refine --with-model`: its model's). `why`: the evidence in
  plain words, at most 300 characters (a quick check's names its model: *mine (never trained on this frame)
  found a person here, score 0.82*). `spot`: an opaque group
  name, at most 200 bytes; the check writes it on an `add` at a static spot, the spot's id
  `<camera>/<object>/<x0>-<y0>-<x1>-<y1>` (`collect::labels::statics`, docs/training/dataset-check.md "Static spots"):
  the check's evidence, shown with the suggestion. It names a spot of that check's own table; the Refine
  tab's Static objects card and its bulk accept place an `add` by its box among the folder's spots now,
  never by this id. `run`: the id of the check that wrote it, at most 64 bytes. A suggestion whose box
  moved, went or was relabelled away from `target_label`, or that no longer holds, is stale and ignored: an
  `add` that a box of its object now covers; a `tighten` on a box a reviewer drew or moved; a `relabel` on a
  box a reviewer drew or gave another class (a `model_label` that is only another spelling of the box's class
  is none), or to a class that names the same object; a `verify` on a box a reviewer drew or moved; a
  `tighten`, `relabel` or `verify` whose box is an ignore region (marked unsure, `difficult`, or rejected as
  `too_small`: the check never judges one). (A `relabel` on a box a reviewer
  only moved, and a `tighten` on a box a reviewer only relabelled, stay live; taking an unsure mark back
  makes an unanswered suggestion about that box live again.) Staleness is computed when the file is read, never stored, and never an error. So
  is any suggestion on a skipped frame. `answer`: `kept` (a `verify` the reviewer confirmed: the label stays)
  or `dismissed` (the reviewer said no); an answered suggestion is never live again and stays in the file, so
  a rerun does not ask again, until a check finds its `target` box gone (moved, relabelled, deleted): then
  it is dropped (an answered `add` has no target and stays). Accepting an `add` writes a box (`source:
  auto`, `state: accepted`, `reason: refine`) in the place of the unjudged rejects it covers; accepting a
  `tighten` keeps the old box in `orig_bbox`; accepting a `relabel` keeps the old label in `model_label`;
  accepting any of these three removes the suggestion and ends `overlaps_checked` when the box is now in a
  stack or an open pair; accepting a `verify` answers it `kept`.

  `GET /v1/review/labels` serves the live ones as `refine_live`: `[{"index", "kind", "target",
  "target_label", "bbox", "label", "score", "why", "spot", "run", "target_box", "replaces"}]`, absent fields
  `null`; `index` is the place in `refine`, `target_box` (the box `target` names, `null` for an `add`) and
  `replaces` (the unjudged rejects an `add` takes the place of, closest first) are places in `boxes`. The
  queue finds the frames with `auto=refine` ([Queue](../training/review.md#queue)).

  A `kind` or an `answer` this build does not know (a newer build's) loads as `unknown`, is never live
  and is written back as `unknown`. A check rewrites only the unanswered suggestions of the kinds it makes
  (`add`, `verify`, `relabel` on every frame it checks; `tighten` only of the labels its closer look
  answered); answered ones and other kinds stay (over the 64 a frame holds, a check gives up its own new
  suggestions, never those), and when
  nothing changed the file is not written. It never writes a suggestion a save would refuse (scores are clamped to 0..1 and boxes to the
  frame first). Kept by saves: a save (`POST /v1/review/labels`) whose body has no `refine` key keeps
  the stored list with its answers (a script or client that rebuilds the file from the boxes); a key that
  is there, `[]` too, is the client's list (the page always sends it). A build from before the dataset check ignores the field
  and drops it when it rewrites the file; the list is rebuildable by running the check again (answers are
  lost with it).
- **`review_pick`** (written only when set): how the Review tab chose the frame the reviewer saved.
  `"random"` = it was served as a **random pick** ([Random picks](../training/review.md#random-picks)): a frame of the fixed pool, served in
  its slot whatever it shows, so results can be checked on frames nobody chose. The page sends it on every save
  of a frame the queue served as one in that page session (reviewed or skipped), also one passed with Next and
  saved after Back or a reload (the session's picks are kept in sessionStorage: which picks lost the mark would
  otherwise follow the reviewer's choices), never on a frame not served as one, and sends a loaded value back as
  it was; a save body without the key
  keeps the stored value, a key that is there (`null` too) is the client's. The server drops `"random"` from a
  frame that is not in the pool (`recommend::in_pool`), so a forged or mistaken mark cannot put a chosen frame
  among the random ones. A value this build does not know (a later build's) loads and is written back as it was
  (`ReviewPick::Other`, checked like an unknown reject reason; never a random pick); X-AnyLabeling imports and
  the other edits keep it. A build from before random picks ignores the field and drops
  it when it rewrites the file. Exports list such frames in `frames.json` `random_pick` and tag them `random` in
  the benchmark manifest; a training run scores its held-out random picks apart (`heldout:random`).
- **Auto-labeler fields** (`source: auto` boxes, and existing boxes an auto proposal confirmed), on the
  box itself, all optional:

  ```json
  {"label": "dog", "bbox": [1036.8, 489.6, 1372.0, 1189.1], "source": "auto", "score": 0.7541,
   "state": "pending", "reason": "auto: gdino + rfdetr", "agree": true, "triage": "review",
   "why": ["an animal at night: always reviewed"], "labelers": {"gdino": 0.6372, "rfdetr": 0.871},
   "vlm": {"model": "qwen3-vl-2b", "answer": "animal", "expected": "animal", "ok": true},
   "species_scores": {"dog": 0.9932, "cat": 0.0034, "fox": 0.0021}}
  ```

  `agree`: both labelers found it; `triage`: `accept` or `review` with the reasons in `why`;
  `labelers`: each labeler's (or the re-labelling model's) score; `vlm`: the crop check; `species_scores`:
  SigLIP's probabilities of the animal classes; `auto_label` / `auto_score`: a **class suggestion**, the
  class (and fused score) the auto-labelers give a pending box that is labelled otherwise (triage is then
  `review`, `why` says `"the auto-labelers say raccoon (0.90); the box says dog"`). The page shows them in
  the box list. They change what saving does in one case only: see the save rule.
- **Writes** go through a temporary file and a rename. A newer `version` is refused. Unknown fields are
  ignored.

## X-AnyLabeling export record

`export-record.json` in an exported `xanylabeling/` folder says what each frame and its file held when they
last agreed: at the export, then at each import. An import tells from it which side changed since
([X-AnyLabeling](../training/export.md#x-anylabeling)). The export and the import write it; do not edit it.
Without it an import asks before it changes a frame.

```json
{"version": 1, "frames": {
  "ir.back.2026-10-21.20261021T203010123Z_a1b2.jpg": {
    "labels": "00d45acb4ddc6fcc", "shapes": "be7b00d4c78105ba", "reviewed": true, "shown": "0396e7f7 90300a82"},
  "ir.back.2026-10-21.20261021T204511456Z_c3d4.jpg": {
    "labels": "f1a34cdf6b43ef11", "shapes": "7ff31a8b7c566411", "reviewed": false, "shown": "0396e7f7 90300a82"}}}
```

- **`frames`**: the exported image name of each frame, with two fingerprints (the first 16 hex digits of a
  SHA-256). Both compare boxes in any order, with coordinates rounded to 2 decimals.
- **`labels`**: the frame's status, `empty_confirmed`, the label, box and `difficult` of its training boxes
  (of a reviewed frame), and every box a person decided. On an unreviewed frame, pending proposals, scores,
  suggestions, boxes rejected in bulk and what an auto-label run writes are not in it. A run that sends a
  reviewed frame back to review does change it. A frame without a label file has the value of an unreviewed
  one nobody worked on.
- **`shapes`**: the label, box and `difficult` of the shapes in the frame's file, and whether it is checked.
- **`reviewed`**: the frame was reviewed then.
- **`shown`**: one fingerprint per shape, 8 hex digits, separated by blanks: its label, its box in hundredths of
  a pixel and `difficult`. A shape past the edge of the image has a second one, for the box cut at the edge that
  an import made of it. An import takes a missing box for rejected only when it is listed here. Without the key
  it is not known what the file showed, and only accepted boxes count as rejected.
- **Reads** take a regular file only (no link) of at most 64 MiB and of this `version`.
- **Writes** go through a temporary file and a rename. A record that cannot be used (not such a file, or
  damaged) is never written over; delete it to have the next import start a new one.

## Training ledger

`<data root>/.training-runs.json` lists the training runs of this installation and what each failed one left. It
alone decides whether a run may be exported again ([Retry export](../training/train.md#retry-export)). The
service and the `train` commands write it; do not edit it. Deleting it deletes no run, but no earlier failed run
can be retried afterwards.

```json
{"format": 1, "runs": [
  {"run": "20261218-101500-3f2a", "folder": "D:\\prism\\training", "family": "rfdetr", "state": "failed",
   "checkpoint": {"path": "rfdetr-out/checkpoint_best_ema.pth", "files": {
     "rfdetr-out/checkpoint_best_ema.pth": {"size": 121634816, "sha256": "9c1f..."},
     "rfdetr-out/training_config.json": {"size": 2310, "sha256": "41ab..."}}}},
  {"run": "20261218-140200-90bc", "folder": "D:\\prism\\training", "family": "yolo26", "state": "closed"}]}
```

- **`run`**, **`folder`**: the run's ID and its training folder as configured. The run's files are in
  `<folder>/<run>`; after the folder is moved or renamed, its runs are unknown.
- **`family`**: `yolo26`, `yolo11`, `yolov8`, `rfdetr`, `rtdetrv2` or `dfine`.
- **`state`**: `open` while it trains (and after a crash or a stop, until the next start; when the training
  folder's drive is missing then, or went away while the run trained, until the service finds the drive again),
  then once `failed` or `closed` (finished, cancelled, or removed with its files before the check).
- **`checkpoint`** (`failed` only): the file or folder the export loads and every file it reads, by path
  relative to the run's `work` folder, each with its size in bytes and SHA-256. `null`: the run left none.
- **Writes** hold `.training-runs.lock` beside it (zero bytes, never deleted) and go through a temporary file and
  a rename. A newer `format` is refused and left alone; a damaged file is set aside as
  `.training-runs.json.corrupt-<time>`.
