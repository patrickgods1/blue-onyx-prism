# Dataset collector

Collecting frames and reviewing their labels are described in [Collecting frames](training/collect.md)
and [Review labels](training/review.md). The sections below that are not yet moved are still here; moved
ones keep their heading and a link.

## How a frame is saved

Moved to [How a frame is saved](training/collect.md#how-a-frame-is-saved).

## Layout

Moved to [Dataset file formats](reference/file-formats.md#layout).

## Buckets

<a id="near-duplicates"></a>
Moved to [Buckets](training/collect.md#buckets); near duplicates: [Near duplicates](training/collect.md#near-duplicates).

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

Moved to [Disk](training/collect.md#disk).

## Is it working?

Moved to [Is it working?](training/collect.md#is-it-working).

## Metrics

Moved to [Metrics](training/collect.md#metrics).

## How the later stages use it

Moved to [How the later stages use it](training/collect.md#how-the-later-stages-use-it).

## Review labels

Moved to [Review labels](training/review.md).

### Label file (version 1)

Moved to [Dataset file formats](reference/file-formats.md#label-file-version-1).

### Pre-fill and the save rule

Moved to [What a frame starts with (pre-fill)](training/review.md#what-a-frame-starts-with-pre-fill).

### Merge rule (auto-labeler, re-labelling)

Moved to [How later proposals merge](training/review.md#how-later-proposals-merge).

### Queue

Moved to [Queue](training/review.md#queue).

### Saving, revisions and bulk accept

Moved to [Saving, revisions and bulk accept](training/review.md#saving-revisions-and-bulk-accept).

### Unwanted classes

Moved to [Unwanted classes](training/review.md#unwanted-classes).

### Spots

Moved to [Spots](training/review.md#spots).

### Keyboard

Moved to [Keyboard](training/review.md#keyboard).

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
pruned and does not count toward `collect.max_gb` (see [Disk](training/collect.md#disk)). A label file with nothing left to
look at is pruned with its frame.
Delete reviewed frames yourself if they are no longer wanted.
