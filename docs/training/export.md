# Exporting and assembling the training set

How reviewed frames become a training set: the Dataset tab's export (formats, split, camera days held out for
good, ignore regions and the size floor), the round trip through X-AnyLabeling, and then what a training run
does with the exports (classes, held-out set, validation, caps, balancing and the pre-flight report). For
anyone about to train a model on their own cameras.

## Quick path

1. Label each frame by the [labelling rules](#labelling-rules) on the Review tab.
2. On the Train area's **Dataset** tab, read the lines above the Export button (open suggestions of the
   dataset check, the size floor), then export. The default exports every format with the default split
   ([Export](#export)).
3. Optionally edit the frames in X-AnyLabeling and import them back ([X-AnyLabeling](#x-anylabeling)).
4. On the **Train** tab, tick the exports, pick the classes and the scenes, and optionally balancing ([Input:
   review exports](#input-review-exports), [Assembly](#assembly), [Balance](#balance)).
5. Read the pre-flight report above **Queue training**, then queue the run ([Pre-flight
   report](#pre-flight-report)). On the command line, `blue-onyx-prism train prepare --dry-run` prints the
   same report.

Every `train` command and option is in [the command reference](../reference/cli.md#training-commands); every
key named here has its row in [the config reference](../reference/config.md).

## Labelling rules

What the Review tab asks of each frame. Its help line names these rules; a model learns what the labels say.

- A tight box around the visible part of the object.
- Parked cars are cars: an object left unlabelled teaches the model it is background.
- A cyclist is a person box plus a bicycle box.
- A person inside a vehicle only if clearly visible.
- An object cut by the frame edge only if you can still recognise it.
- Dark frames: look at them brightened (`v`, *Enhance*) before deciding. A real object you still cannot name
  for sure is *unsure* (`t`): kept, left out of YOLO training, ignored by the benchmark set ([Ignore
  regions](#ignore-regions)). Reject what is not an object at all.
- Why a box was wrong is optional: after `d`, `Shift+1`-`9` (insect / web, IR glare, reflection, ...) marks it
  for hard-negative mining.
- Before saving, look over the whole frame for objects the model missed: they are the commonest label error.
  Small and distant ones are the easiest to miss: at *Anything missing?*, `Shift+Q` (or *Look in quarters*)
  zooms to each quarter of the frame in turn.

Every key is in [the Review keyboard table](review.md#keyboard).

## Export

`POST /v1/review/export` exports the **reviewed** frames. The Dataset tab's Export card posts it; its body:

```json
{"formats": ["yolo", "coco", "xanylabeling", "benchmark"], "out_dir": "optional",
 "holdout_cameras": [], "holdout_days": [], "holdout_fraction": 0.2,
 "benchmark_split": "all", "include_unreviewed": false,
 "labels": [], "include_empty": true}
```

### Before you export: the Export card's lines

Before the Export button, the Dataset tab's Export card can show two lines (`assets/train-dataset.js`,
`server::train::dataset_tab::size_floor_line`):

- **Open suggestions.** When the last refine check left open suggestions, one line: *The refine check has N
  open suggestions (A missing boxes, V labels to verify, R other class, T better boxes) on M frames. An export
  uses the labels as they are: answer them on the Refine tab first, or export anyway.*, with a link to
  `/train/refine`.
  - The counts are `open` of `GET /v1/refine`, which the page fetches once after it loads. That route keeps
    them 60 s per folder and class list, so the tab walks no label file itself.
  - Nothing is shown when none are open, when the review folder is unavailable or when the read fails.
  - The line only warns; the export is not blocked. The sentence is `DatasetOpen.line` (node-tested).
  - The check itself is on the [dataset check](dataset-check.md) page.
- **Size floor line.** When `collect.size_floor` is saved:
  *Size floor: objects under N px at M are left out of the labels of this export.* (rendered by the server
  with the page; a floor that is off says nothing). See [Size floor](#size-floor).

### Export options

- **`formats`** (or `format`): one name, a list, or `all`. Default: all formats.
- **`out_dir`:** a new or empty folder. Default: `<training dir>/exports/<ts>`, which is
  `<data root>/training/exports/<ts>` while `training.dir` is unset. `<ts>` is a frame time
  ([Layout](../reference/file-formats.md#layout)) in the configured `timezone`. The Train tab lists the
  exports found there.
- **`labels`** (default empty = every class): export only the frames with a training box (accepted or added)
  of one of these classes.
  - The other boxes of a kept frame stay labelled, and class ids still follow `collect.classes`.
  - Every name must be in `collect.classes`; another one is a 400 that names it.
- **`include_empty`** (default true): also export the frames confirmed empty. With `labels` empty and
  `include_empty` false, every frame but the confirmed-empty ones is exported.
- The class filter applies before the split. `export.json` records it (`class_filter`) with the number of
  reviewed frames it left out (`filtered_out`). With `include_unreviewed`, the unreviewed X-AnyLabeling frames
  are filtered by the boxes a save would accept.
- `holdout_cameras`, `holdout_days`, `holdout_fraction`: the [split](#split). `benchmark_split`: the
  [benchmark set](#benchmark-set). `include_unreviewed`: [X-AnyLabeling](#x-anylabeling).

What every export does:

- **Frames left out, with a warning:** frames with a training label outside the class list, and frames whose
  image or sidecar is gone.
- **File names:** every frame is exported as `<scene>.<camera>.<date>.<stem>.jpg`. No part contains a `.`, so
  the name maps back to its frame.
- **Images** are hard-linked where the file system allows it, else copied.

### What an export holds

```text
<out>/
  images/{train,val}/<name>.jpg        YOLO and COCO share the images
  labels/{train,val}/<name>.txt        YOLO: `class cx cy w h`, normalised, clamped to 0..1, 6 decimals; empty file = no object
  classes.txt, data.yaml               class ids follow collect.classes (class id = line number); data.yaml is an Ultralytics dataset
  annotations/instances_{train,val}.json   COCO: categories 1..K in class order, image / annotation ids from 1,
                                       bbox [x, y, w, h] px (2 decimals), area = w * h, iscrowd 0,
                                       attributes.difficult on unsure boxes (left out of YOLO)
  hard_negatives.json                  rejected model / auto boxes (frame, label, bbox, origin, reason, reject_reason), without
                                       duplicate, too_small and dismissed (auto_dismissed, spot_dismissed, size_floor) ones
  ignore.json                          ignore regions per image (see Ignore regions), and in `parked` the frames whose
                                       training boxes all came from parked spots (for the training cap)
  frames.json                          `empty_confirmed`, `bulk_accepted` and `random_pick` (frames saved with
                                       `review_pick: "random"`): image names, for a training run whichever
                                       formats were ticked (absent in older exports; `random_pick` was added within
                                       version 1, older files have no key and older builds ignore it)
  xanylabeling/<name>.jpg + .json      X-AnyLabeling files (below)
  xanylabeling/export-record.json      what was exported, for a later import; keep it with the files
  benchmark/images/<name>.jpg + manifest.json   a benchmark `dir:` set; tags: scene, camera:<c>, date:<d>, hard-negative, random
  export.json                          the report, written last
```

`images/val/` holds the frames the export held out, whole camera days ([Split](#split)); a training run uses
them as its held-out set ([Input: review exports](#input-review-exports)).

### Split

Frames are split by whole camera days (camera and date folder), so frames of one camera on one day never sit
on both sides. That does not mean an unseen camera: other days of a held-out camera train unless the camera is
named in `holdout_cameras`.

- If `holdout_cameras` or `holdout_days` is given, a frame of a named camera or day goes to `val`, and every
  other frame to `train`.
- Otherwise a camera-day is held out when the first 8 bytes of SHA-256(`<camera>/<date>`), as a fraction of
  2^64, fall below `holdout_fraction`. This is deterministic, and stable when days are added.
- Once there are two or more camera-days, at least one goes to each side. The [days held out for
  good](#camera-days-held-out-for-good) can change that: none is held out when every day was trained on
  already, or when a listed day waits for its frames to be put right or reviewed. An export with a class filter
  still holds one out then, for that export only.

### Camera days held out for good

Each camera day an export holds out for good is listed in `<review folder>/heldout-days.json`
(`src/collect/labels/heldout.rs`), so a later export never trains on it again:

```json
{"version": 1, "days": [
  {"camera": "back", "date": "2026-10-02", "added": "2026-11-18T02:30:39.157Z", "reason": "hash"},
  {"camera": "alley", "date": "2026-11-21", "added": "2026-11-21T08:00:00.000Z", "reason": "camera-minimum"}]}
```

- **Every export holds them out.** Every export from the Dataset tab (`POST /v1/review/export`) holds out the
  listed days, whatever its settings. The "one camera-day each side" rule never moves a listed day to `train`.
- **Only the default split without a class filter adds days.** Only an export of the **default** split
  (`holdout_fraction` 0.2, no camera or day named) that names no class in `labels` adds days:
  - the days its hash holds out (`hash`);
  - for a camera of the export with fewer than two held-out days (`MIN_HELDOUT_DAYS_PER_CAMERA`), more of its
    days, lowest hash first (`camera-minimum`), but never the camera's last training day of the export;
  - when nothing is held out by then, the day with the lowest hash that no run has trained on (`hash`).

  A day a training run trained or validated on (any `<training dir>/<run>/data/train.txt` or `valid.txt`) is
  never added, nor any day in the exports of a queued run: when their split leaves nothing to train on, the
  run trains on held-out days too. When the list of runs (`runs.json`) or one of those lists or exports
  does not read, only days below the fraction are added and the export warns.

  When a folder of the dataset could not be listed, no day is added at all and the export warns: a camera's
  held-out days may be in it.

  An export of other settings uses its own split plus the listed days and writes nothing. So does one with a
  class filter: the days with a rare class are few, and each such export would take more of them from training
  for good. It may hold out fewer than two days of a camera, and the report says so. Leaving out only the
  confirmed-empty frames (`include_empty` false, no class named) is no class filter here.
- **A listed day can count without a frame in the export.** When a label file of it does not read, has a class
  that is no longer in the class list, still has a pending box, or waits for review (it was sent back, say), no
  other day is added in its place. If the camera then has fewer than two held-out days in the export, the report
  names those days: put the frames right or review them, then export again. A listed day whose frames were
  skipped or deleted does not count, and the camera gets another one. Neither does a day of which the export
  left a frame out because of `labels` or `include_empty`. An export with a class filter adds no day anyway, so
  it neither counts nor names such days.
- **The list only grows.** A file of a later `version` refuses the export as newer, one that does not parse as
  damaged: it is never moved aside or replaced, since a shorter list would let held-out days train. Restore it
  from a backup or fix it by hand. Until it reads, the same list also stops every run (`train run`, the Train
  tab, `train prepare`); nothing moves or rewrites it. So does a review folder that is missing (its drive is
  unplugged): the list is then unknown, not empty. If you chose a folder and nothing was ever collected there,
  create it yourself before you train.
- **Lock.** Its writer holds `<review folder>/.heldout-days.lock` (cross-process, waited for up to 30 s, held
  from the read to the rename only; never with the label lock). A folder where that lock cannot work (a
  read-only share) refuses only an export that would add days.
- **Not read by fold exports.** The dataset check's fold exports and every other selection of reviewed frames
  never read or write it; the check's fold runs ignore it too (their split is the fold).
- **The report.** The report's `heldout` says what happened: `listed` (days in the file now), `added`
  (`camera`, `date`, `added`, `reason`), `short` (`camera`, `held`, `wanted`, `why`: a camera with fewer than
  two held-out days in this export, such as *every reviewed nook day was trained on, or may be by a queued run;
  review a newer day*, or *an export with a class filter adds no camera day to those held out for good*) and
  `custom_split` (true for other split settings). The Dataset tab shows them under the result, e.g.
  *17 camera days held out for good; added this export: alley 2026-11-21 (camera minimum)* and
  *nook: 0 of 2 held-out days; every reviewed nook day was trained on, or may be by a queued run; review a
  newer day*.
- **Training runs read it too.** A training run holds out a listed day even in an older export that has it in
  `train` ([Input: review exports](#input-review-exports)).
- **The Review queue reads it.** The Recommended order reads the list too (read only), with the hash split's
  days, and steers each camera's class and scene to 20 held-out boxes before its training days ([Recommended
  (default)](review.md#recommended-default), *Held-out steering* under [The need](review.md#the-need)):
  per-class recall per camera then has enough objects to be scored. The held-out set leans to the frames that
  order serves; the random picks (`heldout:random`, [Assembly](#assembly)) stay the unbiased figure.

### Benchmark set

`manifest.json` gives each frame its training boxes as ground truth, and its ignore regions (too-small rejects
included) as `ignore` objects. `scored_labels` is the class list, so predictions of other labels count neither
way. The tags are:

- `<scene>`, `camera:<c>`, `date:<d>`, `split:<s>`, and `bucket:<b>` for each bucket;
- `hard-negative` for a frame confirmed empty;
- `random` for a random pick of the Review queue (`review_pick: "random"`). A training run tags its held-out
  random picks `heldout:random` and scores them apart ([Random picks](review.md#random-picks), and
  [Assembly](#assembly) below).

`benchmark_split` (`all`, `val`, `train`) picks the frames. Run the set with
`blue-onyx-prism benchmark --dataset dir:<out>/benchmark` ([Datasets](../guides/benchmark.md#datasets)).

### X-AnyLabeling

X-AnyLabeling saves one LabelMe-style JSON per image, beside the image:

- **File keys:** `version`, `flags`, `shapes`, `imagePath`, `imageData`, `imageHeight`, `imageWidth`,
  `description`, `checked`.
- **Shape keys:** `label`, `score`, `points`, `group_id`, `description`, `difficult`, `shape_type`, `flags`,
  `attributes`, `kie_linking`.

**Export** writes each frame's training boxes as `rectangle` shapes with four corner points (top-left,
top-right, bottom-right, bottom-left), which is how X-AnyLabeling saves rectangles. Reviewed frames get
`checked: true`. With `include_unreviewed`, the queue's unreviewed frames are added with the boxes a save
would accept, and `checked: false`. `export-record.json` in the same folder records what each frame and its
file held ([format](../reference/file-formats.md#x-anylabeling-export-record)): keep it when you move or copy
the folder.

**Import** (`POST /v1/review/import` with `{"dir": "...", "treat_unchecked_as_reviewed": false}`) reads every
`*.json` in the folder. The frame comes from the `imagePath` file name, else the JSON's stem. A file counts
only when `checked` is true, unless unchecked files are treated as reviewed. Even then an unchecked file is
left alone when it has no shapes, or when its frame is not reviewed and has boxes nobody decided on that the
file is not known to have shown: decide on them in Review, or check the file in X-AnyLabeling. A file
X-AnyLabeling marked as failed (`"checked": "failed"`), or with any other value there, always counts as
unchecked.

**Review's work stays.** For each file that counts, the first line that holds decides (`xany::import`):

1. The frame already has the labels the file says: nothing is written (`same`).
2. The file is as it was at the export or the last import, and the frame was reviewed then or its labels
   changed since: the file holds nothing new, so nothing is written (`untouched`). When the frame's label file
   is gone, the file is listed instead (4), and **Import anyway** restores the labels.
3. The frame's labels did not change since the export: the file is imported (`imported`). An auto-label run
   that only proposed boxes on an unreviewed frame is no change. A box rejected in bulk on an unreviewed frame
   (**Reject low**, an unwanted class, a stacked duplicate) that the file holds counts as one, also when it
   was rejected before the export and you drew it again.
4. Otherwise both sides changed (`changed_since_export`), or the folder has no usable record of the frame
   (`no_record`: an export made before 0.3.1, or `export-record.json` missing, damaged or of another version).
   The frame stays as it is and the file is listed (`clashes`: `file`, `frame`, `revision`, `why`).

If you decide against a listed file, each later import of that folder lists it again. A new export ends that.

**One file per frame.** The file with the exported name (`<name>.json`) is the frame's file. Any other file
that names the same frame, such as a backup copy, is an error for that file. Without a file of that name, the
first in the order of names counts.

**One folder per export.** Do not copy single files from one export's folder into another's. The record there
is about the other export, so the import cannot tell that Review changed since, and Review's newer work would
be replaced. Import each folder by itself.

**Import anyway**, with the list on the Dataset tab, imports the listed files after you confirm. It replaces
what Review holds for those frames, and nothing brings that back. The request names each file with the
`revision` it was listed at (`"anyway": {"<file>": "<revision>"}`) and imports only those. A frame saved in
Review meanwhile is listed again (`changed_since_listed`). After an import the record holds the new state, so
a file you edit again later imports without a question. A record that is damaged or of another version is left
as it is, so every import asks about the files that differ; delete `export-record.json` to be asked only once
more.

The rectangles of an imported file become the frame's complete set of training boxes:

- **Rectangles:** two-point or four-point rectangles, and polygons as their bounding box, are read. Other
  shapes are skipped with a warning.
- **Matching:** a rectangle at IoU >= 0.9 of an existing box replaces that box. A box of the same label is
  preferred, then one that is not rejected. Its label and coordinates are taken, and the old label is kept in
  `model_label`.
- **New and deleted boxes:** any other rectangle becomes a `human` box. An existing box no rectangle matched
  is rejected (a model or auto box) or dropped (a human box).
- **Adjusted boxes:** when a rectangle covers such a model or auto box of the same class (IoU >= 0.3, or half of
  the box inside a larger rectangle; car, truck, bus and van count as one class), the object is real. The box is
  rejected as a `duplicate`, which is no hard negative.
- **Boxes the file never showed** are left out of the frame's labels, not rejected, because you did not remove
  them: an auto-label run found them after the export, you accepted or drew them in Review since, or they were
  flagged for a decision and so not exported. The exception is a box whose object you drew or adjusted in the
  file: a new rectangle belongs to the one box of the frame it overlaps best, and from an IoU of 0.5 on a model or
  auto box is a duplicate as above and one you drew in Review is replaced. A model's hints (suppressed or below
  the threshold) are never exported either. Without a record of what the files showed (a folder exported by 0.3.0
  or older), this holds for the boxes nobody decided on, and an accepted box counts as rejected.
- **What was left out:** the result says how many boxes a save in Review would have made labels (so without
  the hints), and names up to 20 of the frames. The log names all of them, with the number of boxes. Look at
  those frames in Review if they may lack a label.
- **Result:** the frame is saved as `reviewed`. With no rectangle it is `empty_confirmed`.
- **Refused files:** a file whose image size differs from the frame's (a resized copy), or whose labels are
  not in the class list, is an error for that file only. So is a file with an exported frame's name that is
  not whole. A class that left the list is no error for a file with nothing new (`untouched`).
- **A stopped import** (the service stops) keeps the frames it did. Import the folder again to go on.

### Safety

- **Frame references:** every `frame` parameter goes through `layout::parse_rel` / `layout::resolve`. The
  image and sidecar must be regular files inside the dataset folder, and the label file must not be a symlink.
  Anything else is a 404.
- **POST bodies** must be JSON (415 otherwise) and are capped (413): 256 KiB for labels, 20 MB for import
  (**Import anyway** names every file), 16 KiB for export and classes.
- **Admin guard:** the routes sit behind sign-in (HTTPS, a session or the API token; 401 or a redirect to
  `/login` otherwise) and the cross-site check (403).
- **Folders:** `out_dir` and the import `dir` are checked like the other folder settings (no system folders),
  and must be under a browse root or picked in the native dialog. An `out_dir` that does not exist yet must be
  inside the browse roots or a picked folder. An `out_dir` inside the data root's `auth`, `tools`, `openvino`
  or `onnxruntime` is refused (403, `config::check_output_folder`).
- **Build and report:** an export is built in a hidden folder and appears under its name only once complete
  and written to the disk, so a failed one, or one a power cut hit, is never offered to training. Writing it
  to the disk is the last step: it takes longer the more frames there are, on a hard disk clearly so.
  - The answer's `lost_frames` and `unreadable_folders` count reviewed frames left out because their image or
    sidecar is gone or a folder could not be read (or not to its end), and warnings name up to 20 of them.
  - The hidden folder is held busy while it is built: one a kill or crash cut off is removed by the next
    storage sweep (also for an export into a folder of your choice, found through
    `<training dir>/exports-pending/`; not one made while the training folder was missing).
  - One kept because its final move failed, or left by an older version, is only listed on the Storage card
    ("Unfinished review exports"): it hard-links frames, so it can hold frames retention has since deleted.
- **The training folder missing** ([its drive is not connected](train.md#training-folder)): an export without a
  folder of your choice is refused (503); one to another folder is made. That one lists no new held-out day to
  bring a camera up to its minimum, because nobody can tell which days the runs in the missing folder trained on.
- **An unavailable folder:** a folder under review that is not there, such as an unplugged drive, is not an
  empty dataset. `/v1/review/next` answers `folder_missing: true`, the routes that need the folder answer 503,
  and the Train strip says so. Nothing is rejected or pruned meanwhile.
- **Several writers:** `<dataset root>/.labels.lock` is an empty file that keeps the service and a
  `train autolabel` from the CLI out of each other's label writes, one write at a time. Where locks do not
  work, such as some network shares, writes carry on with one warning.

**Retention:** a reviewed frame, one with a human decision, or one with boxes waiting for review is never
pruned and does not count toward `collect.max_gb` (see [Disk](collect.md#disk)). A label file with nothing
left to look at is pruned with its frame. Delete reviewed frames yourself if they are no longer wanted.

## Ignore regions

An ignore region is a real object not to train on, and no negative either:

- an unsure box (`difficult`, Review tab `t`);
- a box rejected with `reject_reason: too_small` (the *Too small* button);
- with `collect.size_floor` set, a training box under the size floor ([Size floor](#size-floor)).

### In the export

`ignore.json` at the export's root carries them, in the numbers of a YOLO label line, so no pixel size is
needed to read it:

```json
{ "version": 1,
  "images": { "ir.drive.2026-10-22.20261022T010203004Z_abcd.jpg":
                [ { "label": "person", "cx": 0.11, "cy": 0.14, "w": 0.02, "h": 0.08 } ] } }
```

- Keys are the image file names of `images/<split>/`; a frame without regions is not listed, and labels stay
  as reviewed even outside the class list.
- It is written with every export format. A folder without the file has no regions (no file means none), so an
  export from an older version still reads, with those objects unlabelled in training as before: export again
  to use them.
- A damaged file stops the run rather than teach them as background.
- In the held-out set the regions stay, where the box is `ignore`: a detection on it counts neither way
  ([Held-out frames](#held-out-frames-keep-their-regions) below).

### In a training run

YOLO has no way to say "skip this object", and none of the trainers here can leave a box out of its loss:
Ultralytics and transformers show no ignore support and RF-DETR's crowd handling makes such a box background.
So either the object trains as background or its frame goes. `training.ignore` (`--ignore` on
`train prepare|run`, or the Refine tab's *Too small* card) decides:

- **`background` (default):** a train frame with a region and at least one box of the run's classes trains
  with the region simply unlabelled (`ignore_kept`, the regions per class in `ignore_boxes_background`).
  - A frame with nothing but regions is left out (`ignore_only`): an image whose only object is unlabelled
    would teach "nothing here" exactly where something is, so it is neither a positive nor a negative,
    confirmed empty or not.
  - Validation never holds a frame with a region (the trainer's validation cannot ignore one): when its camera
    day is picked for validation it leaves both sides (`ignore_valid_day`; the day is validation's), and that
    day's loss counts toward the rule that validation takes at most half of a class's boxes.
  - Positives that leave this way do not count for the negative target: the training negatives are trimmed to
    the positives that train or validate (`negatives_trimmed`, also in `negatives_dropped`; validation's
    negatives stay).
  - The parked and static caps run before validation is chosen and are not run again, so a capped spot may
    keep one frame fewer than its cap.
  - When every frame of your own has a region and the public subset is mixed in, validation is the public
    frames only, with a warning. Without a validation split the trainer validates on the training frames
    without regions.
- **`drop-frame`:** every train / valid frame with a region is left out, as earlier versions did; one unsure
  or tiny object takes its whole frame out of training. No frame with a region is in the pool, so nothing
  leaves with a validation day and no negative is trimmed.

What is counted and where:

- `dataset.json` counts them (`ignore_frames`, `ignore_only`, `ignore_valid_day`, `ignore_kept`,
  `ignore_boxes_background`) with a warning. `ignore_frames` is the frames left out for regions (in
  `background` mode `ignore_only + ignore_valid_day`).
- `dataset.json` records the mode in `options.ignore`, and the pre-flight report says it (`ignore_mode`,
  `ignore_kept`, `ignore_only`, `ignore_valid_day`).
- The scene filter comes first, so only in-scope frames count. The held-out set and its fingerprint do not
  depend on the mode.

> **Changed default: `training.ignore` is `background`.** Earlier versions left out of training and validation
> every frame that held an unsure or too-small object. Now such a frame trains with the object unlabelled when
> it also holds a label of the run's classes; only a frame of nothing but such objects is left out. Runs on
> the same data therefore differ from earlier ones: more training frames, other validation days (a validated
> day takes its frames with such objects out of both sides), and another number of negatives (their target
> follows the positive frames). To get the old behaviour back, set `training.ignore` to `drop-frame` (the
> Refine tab's *Too small* card, or `--ignore drop-frame` on `train prepare|run`). Each run records its mode
> (`progress.settings.ignore`), and the Comparison card warns when the runs it compares differ in it.

### Held-out frames keep their regions

**Held out:** the frames stay, in either mode.

- Their `manifest.json` entry has `objects` for every frame: the boxes read back from the frame's YOLO lines,
  so they score exactly as `labels/` did, and the regions with `ignore: true`, renamed like the boxes.
- A region of a label the run has no class for is left out, as predictions of that label are not scored.
- A detection of the region's label that overlaps it at the IoU being scored counts neither way (a detection
  of another label is still a false positive), the region is never a miss, and a frame of regions only is
  scored as empty. A frame with no objects stays an empty list, so it stays scored as empty.
- So the benchmark's "empty frames" (false alerts on frames without objects) include frames whose only objects
  are ignore regions: an alert on such a frame away from the region counts as a false alert, one on it does
  not count. That was so for unsure boxes before; a size floor adds frames of only tiny objects.

An export from an older version has no `ignore.json`, so its unsure objects stay unlabelled in training:
export again.

### Size floor

`collect.size_floor` (`{"px": 10, "input": 384}`; off by default) says how small an object a model of that
input size can learn: a training box whose short side at the model's input, `min(w / W, h / H) * input` of the
box clamped to the frame, is under `px` cannot be learned. Set it on the Refine tab's *Too small* card (its
row in [the config reference](../reference/config.md)).

**In the export.** An export then writes such a box (accepted or added, not already an ignore region) as an
ignore region:

- out of the YOLO and the benchmark ground truth;
- in `ignore.json` with `"size_floor": true` (and the floor at the file's top, `size_floor`);
- `ignore: true` in the benchmark manifest;
- `attributes: {"difficult": true, "size_floor": true}` in COCO;
- X-AnyLabeling files keep it as a plain box: an import would otherwise mark it unsure in the label file for
  good.

`export.json` records `size_floor` and counts `under_floor` (`train` and `val` per class, and `frames_only`,
frames left with no label but such regions; never "confirmed empty"). Older builds read such an export as one
with more unsure boxes.

**Labels never change.** The label file never changes: the person stays "person, accepted", so another floor
is just another export. Accepted and added labels are never rewritten for the floor; the Refine tab's one rule
only hides *pending proposals* under the floor on unreviewed frames (`reason: "size_floor"`, a dismissal like
`auto_dismissed`), and its *Restore* gives back those a lower floor or none no longer covers. The dataset
check judges by the same rule ([dataset check](dataset-check.md); its fold models train without it).

**Scores across a change.** A size floor changes what an export marks as ignore regions, held-out frames
included, and so the held-out set's fingerprint (`heldout_fingerprint`): held-out and benchmark scores of runs
trained before and after a floor change do not compare (the Comparison card says so: their held-out
fingerprints differ).

#### The size floor at the run's input

An export applies `collect.size_floor` at the floor's own `input` (`ignore.json` holds the floor, and marks
each region it made `size_floor`). A run trains at its recipe's `imgsz` (`dataset::Options::imgsz`), and the
plan compares the two:

- **Larger input** (a floor at 384, a run at 640): every size floor region of a train / valid frame is judged
  again at the run's input; one that is not under the floor's `px` there is given back as an ordinary box of
  its label, mapped through the run's classes and renames like any box (`floor_restored` per label in
  `dataset.json`, the pre-flight's "under the export's size floor but not at this run's input" line, and a
  warning). A frame whose regions all come back is a plain frame again (it may validate). Held-out frames keep
  their regions exactly as exported, so the held-out set and its fingerprint do not change, and a detection on
  such a region still counts neither way.
- **Smaller input** (a floor at 640, a run at 384): a box cannot be turned into a region by the plan, so it
  warns: "this run trains at 384 px, but the size floor of `<export>` was applied at 640: objects of 6.0 to 10
  px at this run's input are still labels (N on its training frames), though it cannot learn them; export
  again with the floor's input set to 384".
- **Unknown** (`train prepare` names no model, so `train prepare` and its `--dry-run` plan with no input
  size): nothing is given back, and a warning names the export's floor and the regions it made.

The plan also compares the exports' floors:

- exports made with different floors are named together ("the exports were made with different size floors:
  ..."; a frame in two exports keeps the first one's copy);
- with `collect.size_floor` set, an export made without a floor ("before it was set, or by an older version")
  or with another one is named with "export again";
- a floor that is off is not compared (`dataset::Options::size_floor` None).

### Why it works this way

Measured on 851 reviewed frames with fold models that never saw the camera day, at 384 px input: objects under
8 px were found 6% of the time, 8-12 px 37%, 12-24 px 83%, above that 94%. Objects under about one patch are
rarely found, so as background they teach little that is wrong, while leaving the frame out costs every other
label on it: with the floor at 10 px / 384 on that data, `drop-frame` trained on 527 frames with 136 person
boxes, `background` on 568 with all 164. That is why `background` is the default, and why a box under the size
floor is treated as one that cannot be learned.

## Dataset

What a training run (`train run`, the Train tab's **Queue training**, `train prepare`) does with the exports:
which it reads, how it assembles the dataset (`src/training/dataset.rs`), what it reports before it starts,
and what it writes.

### Input: review exports

The Train tab lists the folders in `training.datasets` and the Dataset tab's exports under
`<training dir>/exports/`. A missing label file means "no objects" (the Ultralytics convention). `ignore.json`
beside the labels lists [ignore regions](#ignore-regions); no file means none. A file or folder that is there
but cannot be read stops the run, and the message names it; for `frames.json` and `hard_negatives.json`, which
only rank and mark frames, it is a warning. Two layouts are read:

1. **The Dataset tab's YOLO export** (`src/collect/labels/export.rs`, layout in [What an export
   holds](#what-an-export-holds)). The run reads `classes.txt` (class id = line number), `data.yaml`,
   `images/train/<scene>.<camera>.<date>.<stem>.jpg` and `images/val/...`, `labels/train/<same stem>.txt`
   (YOLO `class cx cy w h`, normalized; empty = no objects) and `labels/val/...`, `benchmark/manifest.json`,
   `ignore.json` (ignore regions per image, frames with only parked-spot boxes), `frames.json` (frames
   confirmed empty, frames accepted in bulk, random picks) and `hard_negatives.json` (rejected boxes).
   - Scene, camera and date come from the flat file name (or the manifest tags).
   - The export's `val` split (whole camera + day groups) becomes the run's **held-out** set: never trained
     on, used for the benchmark. `test/`, `valid/` and `heldout/` folders count as held out too.
   - An export that holds nothing out (a single camera day goes wholly to one side) is held out by the run
     instead, [Assembly](#assembly) step 2.
2. **A flat YOLO folder**: `images/` (or the folder itself), `labels/<stem>.txt` or `<stem>.txt` beside the
   image, `classes.txt` or `data.yaml` (`names`), optionally `heldout.txt` / `test.txt` listing the held-out
   images, and a `manifest.json` in the benchmark format whose tags (`day` | `night` | `ir` | `grayscale`,
   `camera:<c>`, `date:<YYYY-MM-DD>`, `hard-negative`) give scene, camera and day.
   - `heldout.txt` holds one image file name per line, with its ending. `test.txt` is read only when there is no
     `heldout.txt`. Names that match no image hold nothing out, and the preview above **Queue training** warns
     how many there are. With the labels beside the images, `test.txt` beside `test.jpg` is that image's label
     file, not a list.
   - Save the list, the class list and the label files as UTF-8, with or without a byte-order mark. The run
     stops at any other encoding: `>` in Windows PowerShell 5.1 writes UTF-16, so use
     `Out-File -Encoding utf8` there.

**Camera days held out for good.** A run reads the same `heldout-days.json` the export does ([Camera days held
out for good](#camera-days-held-out-for-good)), from `collect.review_dir`, else the dataset folder
(`dataset::Options::frozen_heldout`, recorded in `dataset.json`):

- A review frame of a listed day is held out even when an older export has it in `train`, with a warning that
  counts those frames (`Stats.frozen_moved`).
- Adding days changes `heldout_fingerprint`, so the run comparison says the held-out sets differ.
- A list that is newer or does not parse, or whose folder is missing, stops the export and every run and plan
  preview (`train run`, the Train tab, `train prepare`) until it reads; nothing moves or rewrites it. *Retry
  export* of a failed run plans no dataset and works without it. Only the default dataset folder may be missing
  (nothing was collected yet): it lists no days.
- The dataset check's fold runs ignore it (their split is the fold).

**Camera days the exports disagree about.** When one export of a run holds out frames of a camera day and
another has other frames of the same camera and day that it does not hold out (an export of another split, or
a flat folder without one), the whole day is used for testing only (`dataset::heldout::disputed_days`). Frames
of one day are near copies: a run that trained on some of them and was tested on the others would score too
high.

- The run warns, with the days, how many frames that moved out of training, and the exports on each side
  (`disputed_moved` and `disputed_days` in `dataset.json`). A day that is also held out for good is reported
  as that only.
- How one export splits a day itself is left as it is, and so are frames of an `unknown` camera or day and
  public frames. The same frame in both exports is no disagreement (one copy stays, [Assembly](#assembly)
  step 2).
- It applies with `training.heldout_share` 0 too, as the exports' own split does.
- When the exports' split then leaves nothing to train on and no public frames are mixed in, the other days
  are split again by `training.heldout_share`, also those an export held out; with a share of 0, or a single
  other day, they are all used for training and validation. A day held out for good never is. The warning says
  so.
- When this leaves no training frame with a box of the run's classes (no day is left, or none with such a
  box), the run is refused, and the message names the days and the exports. It names an export to leave out,
  or the only one to use, when a run without it, or of it alone, has frames to train on and, unless
  `training.heldout_share` is 0, frames to be tested on (each is tried); otherwise it says to review frames
  from other camera days.
- The held-out set of such a run differs from the one an older version made of the same exports, so
  `heldout_fingerprint` does too, and the two runs do not compare.
- To train on such a day, export again with one split that has it in training, and leave out the exports it
  replaces. Name other days or cameras as held out for that export: the default split may hold this day out,
  and then for good ([Camera days held out for good](#camera-days-held-out-for-good)).

### Assembly

The run builds its dataset in these steps (`src/training/dataset.rs`):

1. **Classes**: the run's list (`--classes`, repeated or comma-separated; the page's class picker) in head
   order, else every class of the exports in first-seen order.
   - Labels are matched by name across exports (each export's ids are remapped).
   - `--rename from=to` renames, an empty `to` drops. The Train tab's **Merge classes** rows (`from` -> `to`,
     `to` a class, a new name or "drop") post the same `rename` fields.
   - The rename happens before the class list, so the list must name the target (`car`, not `truck`); a label
     renamed away is no longer a class of its own.
   - What happens to a box of a label that is not in the list is the **excluded mode** (`--excluded`, the
     page's radio under the picker): `background` (default) keeps the frame and the object is background (a
     frame left with no box is a negative, counted toward the negative share); `drop-frame` leaves out every
     training / validation frame that holds such an object, so a look-alike of a trained class (`dog` while
     training `cat`) is never taught as background.
   - Dropped frames are counted (`excluded_frames` in `dataset.json`), and a run that drops more than 30% of
     its in-scope frames gets a warning. Held-out frames are never dropped, so a comparison stays fair.
   - See [Class inventory](#class-inventory).
2. **Same frame in several exports**: a frame ticked twice would both train and be measured on. By the flat
   image name (`<scene>.<camera>.<date>.<stem>.jpg`, what survives into every export; other names never
   match), one copy stays: the held-out one, else the first export's. Counted (`duplicates_dropped`) and
   warned.

   **Held out**: chosen from **all** review frames, *before* the scene filter:
   - the export's split when it leaves frames on both sides, plus the whole of each camera day [the exports
     disagree about](#input-review-exports);
   - else whole `camera/day` groups, in a seeded hash order, until `training.heldout_share` (0.2) of the
     frames, never all groups;
   - with a single camera and day, the frames are split one by one, with a warning that frames of one day are
     similar and the benchmark reads better than the model is.

   The explicit options stay: `holdout_cameras` / `holdout_days` on the export, `training.heldout_share` 0 for
   no held-out set (a warning; every other empty held-out set is refused, [Pre-flight
   report](#pre-flight-report)). A whole camera day held out means that day's frames are unseen, not that the
   camera is: other days of it train unless the export names it in `holdout_cameras`. The held-out set keeps
   every scene, so a day model is also measured on night frames, and the same exports give the same held-out
   frames whatever the scene filter.

   **Fingerprint and tags.** `dataset.json` holds `heldout_fingerprint` (SHA-256 of the sorted held-out frame
   keys, a frame's ignore regions part of its key, so runs scored with other regions do not compare; a set
   without regions keeps the value older versions wrote), copied into the run's benchmark summary. The
   held-out `manifest.json` tags each frame with:
   - its scene plus `heldout:<scene>`, `heldout:all` and, for a frame of the run's scenes, `heldout:in-scope`,
     which the benchmark summary reads for per-scene AP;
   - `heldout:random` for a frame the Review queue served as a random pick (`review_pick: random` on its label
     file, listed in the export's `frames.json` `random_pick`). The benchmark summary keeps that tag's score
     as `random` (`images`, `gt`, `ap50`, `ap50_95`, `recall` at the threshold). Nobody chose those frames,
     while the rest of the reviewed set leans to the hard and rare frames the queue order puts first, so their
     score is the least biased one (the comparison of runs on [Trained models](trained-models.md)). The flag
     is not part of `heldout_fingerprint`: marking a frame changes no held-out frame.
   - its camera, `heldout:cam:<camera>` and `heldout:camscene:<scene>:<camera>` (the camera last: a folder
     name may hold a `:`).

   **Recall per class.** The benchmark keeps each `heldout:*` tag's recall per class (`per_class`: `class`,
   `gt`, `missed` at the threshold, IoU 0.5; the recall is `(gt - missed) / gt`) over every class the held-out
   set scores, the custom animals included (raccoon, fox, ... are no CCTV class, so they are in no AP, but
   they have their recall). A model with no CCTV class at all gets no accuracy, but its run still keeps these
   (`tag_recall`).
   - The summary's `recall_cells` holds them from the held-out tags only: `by_scene` (`day`, `night`, `ir`,
     `all`), `by_camera` and `by_camera_scene` (`{camera, scene, classes}`); the comparison with the default
     model keeps none.
   - The per-camera tags are left out of the Benchmark page's tag tables, tag choices and drill-down, and of
     the report (the `camera:` rows already show each camera).
   - The Review queue reads the newest of these per scene (`bench::measured_recall`: the newest finished run
     with a held-out fingerprint that trained on the scene; per camera over every scene only a run that
     trained on all scenes), with each run's model classes and renames: a review class the model does not
     have, or one a rename dropped, has no measured recall rather than a guess.
3. **Scene filter** (training and validation frames only): `all`, or any combination of `day`, `night` and
   `ir` joined by `+` (`day`, `night`, `ir`, `day+night`, `day+ir`, `night+ir`; the page's checkboxes).
   - Frames without a scene tag are left out by every filter but `all`, with a warning.
   - **Behaviour change**: `night` alone now means night frames only and `ir` IR frames only; use `night+ir`
     for both (what `night` used to mean). Saved requests and configs with the old spellings still load.
   - In-scope frames with [ignore regions](#ignore-regions) leave the pool next.

   **Parked-spot cap**: frames whose only boxes a labelers run accepted at a parked spot ([Parked
   spots](autolabel.md#parked-spots), [Spot memory](autolabel.md#spot-memory-of-fixed-cameras)) are nearly the
   same crop again and again, so at most 20 of them per spot stay for training and validation together, by
   seeded rank (`dataset::PARKED_CAP`).
   - A frame with several spots stays while one of them has room.
   - The rest count as `parked_capped` in `dataset.json`, with a warning.
   - Held-out frames are not capped. The frame where you pressed *Real, parked* holds a reviewer's box, so it
     is not capped.

   **Static cap** (after the parked-spot cap, on the positive frames it left): fixed cameras see the same
   parked cars at the same pixels in most frames, whoever labelled them (on one set of 851 reviewed frames,
   2,138 of 2,357 car boxes stood at static spots, [dataset check](dataset-check.md)), so the plan finds the
   spots itself.
   - **Where the spots come from**: by geometry over the training and validation pool's own frames after the
     scene filter (exports of any version, no `ignore.json` needed; the frames the parked-spot cap took out
     are in that pool too: they are looks at the place like any other, they only stay out of training). Per
     camera, a spot is a place where boxes of one object (car, truck, bus and van are one) sit at IoU 0.6 or
     more in normalised coordinates on 10 or more frames of 2 or more days on which the object stayed (the
     dwell rule of the static spots on the [dataset check](dataset-check.md) page).
   - **Which classes**: only vehicles and other known inanimate COCO classes form spots:
     **people and animals never do**, so a person or an animal frame is never capped, and neither is a class
     renamed into a name of its own (a merged `vehicle`: the pre-flight says so once when the cap is on and no
     class of the run can form a spot).
   - **The cap**: a frame whose every box of the run's classes (after the class mapping) lies at a spot shows
     nothing but parked objects; of those, at most `training.static_cap` (default 20, `0` = off,
     `--static-cap N` on `train prepare` / `train run`) per spot **and class of the box there** stay for
     training and validation together. A pickup labelled `truck` on 2 days at the place of a car labelled on
     60 keeps its frames (one quota for the place lost both days about half the time).
   - **Which frames stay**: chosen for variety: round-robin over the quota's (scene, day) groups, the scenes
     alternating, so the first frame of every group goes before the second of any (seeded order of scenes,
     days and frames). A frame counting toward several quotas stays while one of them has room and then counts
     toward all of them, so a quota can end over the cap (its frames were kept for another); each keeps at
     least the cap or all its frames, whichever is fewer.
   - **Never capped**: a frame with any other box of the run's classes (a person, a car passing; a box of a
     class the run does not train does not count, so a parked car beside an untrained label is capped), an
     empty frame or one whose boxes are all of classes the run does not train (a negative), held-out frames
     (decided before, so `heldout_fingerprint` is the same with the cap on and off), public frames, frames of
     an `unknown` camera.
   - The negatives (step 4) and the validation split (step 5) follow on what is left, balancing (step 7)
     after.
   - **Counts**: `dataset.json` counts `static_capped` and `static_spots`, lists `static_caps` (one entry per
     spot and class: `id` the spot, `camera`, `label` the class of the quota, `frames`: frames of the pool
     showing nothing but static objects with a box of that class at that spot, `kept`), largest first, and
     `static_capped_boxes` (boxes per class on the frames left out). The pre-flight and `train prepare` say *N
     frame(s) showing nothing but objects parked at M static spot(s) were left out (at most 20 kept per spot
     and class, across scenes and days); the largest: ...*, and a class with no or fewer than 50 training
     boxes says how many of its boxes the cap left out and how to turn it off.
   - The plan's spots come from its own pool (the train and validation frames of the ticked exports after the
     scene filter), the Refine tab's Static objects card from every reviewed frame of the folder under review,
     so the two can differ (in spots and ids).
4. **Hard negatives**: about `training.negative_share` (15%) of the training frames have no objects. Extra
   empty frames are dropped, those a reviewer confirmed empty or rejected a box on kept first (`frames.json`,
   `hard_negatives.json`, so the Benchmark format need not be ticked; a labelers run's dismissals and rejects
   for the class list do not count); too few give a warning.
5. **Validation**: 10% of your own training frames (of all training frames when there are none), but at least
   50 frames when the pool has them (`Options.min_valid`; never more than a quarter of the pool, so 100 frames
   give 25, 241 give 50, 1000 give 100; always at least one), for the trainer's checkpoint choice.
   - **Whole camera days** (`dataset/valid.rs`, always on): frames of one camera on one day are
     near-duplicates, so validation takes whole `camera/day` groups, never one that also trains. The day is
     the day folder: the date in the configured `timezone` for frames collected or imported since that key,
     the UTC date before it ([Layout](../reference/file-formats.md#layout), *Time zone*; at the switch one
     folder name can hold both).
   - Groups go by seeded rank, those adding a class validation lacks first, until the size is reached: the
     first pass accepts a group while the total stays within 1.5x that size, the second, when short, within
     `max(size, a quarter of the frames)`, so a day of 74 frames can stand in for 50 and a small pool can give
     up to 37.5% of its frames.
   - A group is skipped when validation would then hold more than half of a class's boxes in the pool, which
     also keeps a class's last training box in training (`Stats.valid_groups` in `dataset.json` and the
     `dataset:` line of `train.log` list the groups). Frames with neither a camera nor a day tag are no group
     and stay in training.
   - **Validation floor** (`VALID_CLASS_FLOORS`, person 80): a run that trains `person` gets more whole days
     in a third pass until validation holds 80 person boxes, so the checkpoint choice is not decided by a
     handful of boxes (34 person boxes made one box about 3% of the recall). It takes days with people in the
     same seeded rank under the same half rule, while validation stays within a third of the candidate frames.
     When 80 cannot be reached the plan warns, e.g. *validation has 54 person boxes, 80 wanted: the remaining
     camera days with people would take more than half of a class's training boxes or past a third of the
     frames; review more days with people*. The frame-by-frame fallback adds no day, it only warns.
     `Stats.valid_boxes` in `dataset.json` counts validation boxes per class.
   - **Fallback**: under 3 camera days left after the held-out split, groups reaching under half of the size,
     no group with a box, or no camera or day tag at all give a warning that says so and the frame-by-frame
     split (seeded rank, a frame holding a class's last training box stays in training); validation then
     shares camera days with training and reads optimistic. Pools of public frames only use the frame split
     without a warning.
   - Seeded choices rank by the path relative to the export folder or by the `camera/day` name, so the same
     exports give the same split wherever they are, the training seed (`--seeds`) never changes it, and the
     held-out set and `heldout_fingerprint` do not depend on it.
   - **Validation mAP now measures unseen camera days**: it reads lower than in runs of older versions and
     does not compare with them. Compare runs on the held-out benchmark.
   - A class with no training box gets a warning that says why: its boxes are only in the held-out split (the
     export's `val`: hold out other cameras or days when exporting, or review frames with it from the camera
     days that train), or no frame has one.
6. **Public subset**: optional, train only, never held out; your own frames then repeat `training.oversample`
   (3) times ([Public night subset](#public-night-subset)).
7. **Balance** (optional, off by default): on the training frames only; see [Balance](#balance).

### Balance

Balancing (`--balance`, the page's Balance fieldset, `training.balance` for the default; off by default) works
on the training frames only. It repeats existing frames of rare groups (oversampling) and can drop frames of
dominant ones. The axes, which can be combined:

- `class`: a frame belongs to every class that has a box in it.
- `scene`: `day`, `night`, `ir` (`unknown` without a tag).
- `camera`: the frame's camera (a public frame: its source).
- `camera-day`: `camera/day`, compared only with the other days of the *same* camera.

**Repeats.**

1. A group `g` with `n_g` training frames gets the weight `w(g) = (n_max / n_g)^strength`, `n_max` being the
   largest group of the axis (the largest day of the same camera for `camera-day`). `strength` is 0.5 by
   default, the square root, which evens out gently as in repeat-factor sampling; 1 equalises fully.
2. A frame's **class** factor is the largest weight over its classes; empty frames get 1. Boxes of a common
   class rise too when they share a frame with a rare one (a person beside a raccoon), so balancing narrows
   the gap rather than equalising box counts.
3. The factors of the ticked axes multiply and are capped at `--balance-max-repeat` (4 by default, at most
   10).
4. The repeats are `round(base x factor)` (`base` is the `training.oversample` repeat of the public mix, else
   1) with a **seeded systematic rounding**: each frame rounds up with the probability of its fraction, so the
   total is within +-1 of the exact sum and the same inputs give the same plan.

The optional **cap** (`--balance-cap r`, the page's "Cap dominant groups") first drops frames of groups above
`r x` the median group size, by seeded rank, down to that size: the frame-level axes first, then `class`,
where a frame leaves only when every class in it is above the limit. A reviewer-confirmed hard negative, a
frame holding the last training box of a class, and frames of a group at or below the median are never
dropped. Dropped frames are counted (`balance_dropped`).

Repeating raises only positive frames; the **negative share** (Assembly step 4) is then restored: the empty
frames repeat as much as needed (at most `max_repeat` times) to keep their share of the images per epoch.

**Never touched**: the held-out frames, the validation frames, the scene filter, the class list.

**The report.** The `balance` report in `dataset.json` has the counts before and after (boxes and frames per
class, frames per scene, camera and camera/day, images per epoch, the largest repeat, dropped frames), and the
same report is shown **before** a run: the Train tab's preview panel, or `train prepare --dry-run` (also
without balancing: the split and the boxes per class). Warnings: a group with a single frame repeated
`max_repeat` times (only repeats, no new information), and images per epoch more than doubled.

RF-DETR's night augmentation adds one augmented copy per *unique* training image, so repeats do not multiply
the augmented copies.

**When to balance.**

- `class` when animals or other rare classes sit beside many people and cars;
- `scene` for a mixed model with few night frames;
- `camera` or `camera-day` when one camera or one busy day dominates the set.

Repeats add no new information: they only make the trainer see the same frames more often, so collect more
frames of rare groups when you can, and keep `max_repeat` low for groups of a few frames (they overfit first).
Images per epoch grow, so epochs take longer; patience counts epochs. Try it with `--dry-run` first, and
compare against an unbalanced run on the same held-out frames.

The class factor follows repeat-factor sampling: Gupta et al., "LVIS: A Dataset for Large Vocabulary Instance
Segmentation", CVPR 2019, <https://arxiv.org/abs/1908.03195>.

### Pre-flight report

Above **Queue training** the page shows what the ticked data would give, for each run (the answer of
`POST /v1/train/balance-preview`; `train prepare --dry-run` prints the same, `src/training/preflight.rs`):

- boxes per class (train, validation, held out, and by scene) and training frames per scene;
- the splits;
- frames confirmed empty or with a rejected box;
- frames left out (ignore regions, parked-spot cap, static cap with its largest spots, frames repeated across
  exports, camera days the exports disagree about, the scene filter);
- the share accepted in bulk;
- frames of the folder under review not reviewed yet;
- disk needed against free per volume;
- warnings: first what was wrong with the files of the exports ([Input](#input-review-exports)), then what the
  plan found.

| Check | Limit (`preflight.rs`, disk: `preflight/room.rs`) | Result |
|---|---|---|
| No training box of any picked class | none | refused |
| No held-out frame, `training.heldout_share` above 0 | none | refused: the run could not be measured |
| Disk | need + the free space a volume keeps (5%, 1 to 5 GiB, as an import) | refused, with the numbers |
| Few training boxes of a class | under 50 (`MIN_CLASS_BOXES`) | warning |
| Few held-out frames | under 10 (`MIN_HELDOUT_FRAMES`) | warning |
| Few training frames of a scene | under 50 (`MIN_SCENE_FRAMES`) | warning, e.g. "Only 12 night frames: review more, or train day only." |
| Few validation boxes of person (runs that train it) | under 80 (`VALID_CLASS_FLOORS`) | more whole days for validation, else a warning; the report shows `validation: N person boxes (80 wanted ...)` (`valid_floors`) |
| A camera day held out for good in an older export's train split | any | held out anyway, with a warning |
| A camera day one ticked export holds out and another does not | any | used for testing only, with a warning; refused when nothing is left to train on |

The checks run when a run is queued (page, `train run`) and again when it starts. Warnings stay with the run:
on its row, in `dataset.json` and in `train.log`.

**Disk need.** The disk need adds up:

- the frames that cannot be hard-linked (another volume, or exFAT, probed with one link made in
  `<training dir>/runs`);
- labels;
- five times the base weights for the work folder (`WORK_WEIGHT_FACTOR`; measured: YOLO26n 16 MB, RT-DETRv2 S
  77 MB, RF-DETR nano 1.1 GB without rfdetr's interval archives, which the script turns off; two full nano
  runs that kept them used 1.6 and 3.5 GB);
- RF-DETR's augmented copies, the model, and what the environment and weights still have to download.

The frames are counted at full size, although the train / valid ones are written smaller ([Prepared image
size](#prepared-image-size)): the need is an upper bound.

### What a run writes

Output in `<training dir>/<run id>/data/`:

- `images/`, `labels/` (hard links, else copies), `classes.txt`;
- `train.txt` / `valid.txt` (repeats as repeated lines), `data.yaml` (Ultralytics);
- `train.coco.json` / `valid.coco.json` (category ids 0..C-1, `file_name` relative to the folder; a repeated
  frame is a separate image entry);
- `heldout/` (a benchmark `dir:` set: `images/`, YOLO `labels/`, `classes.txt`, `manifest.json` with tags,
  `scored_labels` and every frame's `objects`);
- `dataset.json` (sources, licences, counts, warnings);
- `prepared_files.json` (written last: every image with its source and the size and last-write time of both,
  and the plan's fingerprint).

`train prepare --out <dir>` writes the same without training
([`train prepare`](../reference/cli.md#blue-onyx-prism-train-prepare)).

**Seeds of a comparison group share their images.** The seeds of one group (and its other runs with the same
scene filter and prepared image size) assemble the same plan. A run of a group hard-links the image files of
the first earlier run of the group whose `prepared_files.json` names the same plan fingerprint (the options,
the prepared size, the plan, every frame it uses with its labels, and the build) instead of copying or
downscaling them again (`dataset/reuse.rs`; it saves a copy of every frame per seed, [Measured](#measured)).

- An image is linked only when its source is the same file, unchanged since the first run wrote it, the first
  run's file is unchanged too (checked again after the link), and it is no JPEG without its end marker.
- Anything else (a link that fails, a first run removed or changed) is written from its source as before, so
  the dataset is the same bytes either way (tested against a plain write).
- `train.log` says `dataset: N of M image files hard-linked from the identical dataset of <folder>`.
- Nothing writes into a prepared image in place: the writer creates every file under a new name (link, copy,
  or a temporary file renamed over it), a run folder is only removed whole, and Remove on the first run only
  drops its names.
- The one image a trainer writes back is a JPEG without its end marker ("corrupt JPEG restored and saved");
  Ultralytics does it through a temporary file and a rename, so the bytes behind a link stay, and such a file
  is still always copied, never linked, into a dataset (from the review export or from another run), whatever
  a trainer version does with it.

#### Prepared image size

A run writes its train and validation images with the short side at what its trainer reads at most
(`TrainRecipe::prepared_short_side`, `dataset.json` `prepared_short_side` and `resized_images`):

- A larger image is decoded, downscaled (Catmull-Rom convolution scaled to the ratio, an antialiased bicubic)
  and written as JPEG quality 95 (PNG stays PNG), through a temporary file and a rename, on all physical cores
  but one.
- An image at or under the size, of another format or with an EXIF rotation is linked as before.
- The held-out frames always stay full size (the benchmark scores them as a camera sends them).
- Labels are normalized, so they do not change; the COCO JSON gets the written width and height.
- The size floor and ignore-region decisions run before any image is written, on normalized boxes, so they are
  the same at any prepared size (tested).

Per trainer:

| Trainer | Short side | Why |
|---|---|---|
| RF-DETR | max(largest training side, 600): nano 384 600 (multi-scale on or off), nano 640 800 / 640, small 512 672 / 600, medium 576 736 / 600, base 560 840 / 600, large 704 864 / 704 | its square resize stretches to the largest multi-scale side (`rfdetr_max_side`, else `imgsz`); its scale-jitter branch first resizes the short side to 400 / 500 / 600 (`RFDETR_JITTER_FLOOR`); equal to rfdetr's own `draft_size_for_transforms`, the size its JPEG decoder already reduced to |
| Ultralytics | 1.5 x imgsz (960 at 640) | it resizes the long side to `imgsz` before mosaic and zoom; 1.5x leaves room to spare |
| transformers (RT-DETRv2, D-FINE) | imgsz | the image processor stretches to `imgsz` x `imgsz` |

This replaces a copy of every full frame per run and the trainers' per-image decode and resize of the full
frame ([Measured](#measured)). Results are not bit-identical to full-size input: the trainer now resizes from
the prepared image instead of the original (two resamplings instead of one), a difference of the order of JPEG
noise. The resampler is sharper than bilinear, without Lanczos3's ringing on the bright edges of night and IR
frames.

### Class inventory

`blue-onyx-prism train classes --dataset <export>... [--scene <s>] [--rename from=to] [--json]` lists the
classes of the datasets after the renames: boxes, frames holding one, and boxes per scene (day, night, ir,
unknown scene). With `--scene` an **in scope** column adds the boxes of those scenes (unknown-scene boxes
count only for `all`). All options: [`train classes`](../reference/cli.md#blue-onyx-prism-train-classes).

The Train tab's class picker shows the same counts (`GET /v1/train/dataset-classes`) and warns about:

- a class with fewer than 50 boxes (a fine-tuning floor, far below Ultralytics' best-case 10,000 instances);
- a class with no box in the scenes the run trains on (`person` with no night boxes in a night run).

The picker follows the Merge classes rows: a merged class shows the summed counts (and a note, "includes 61
truck"), the class merged away is gone from the list but stays a choice for "from" (`source_classes`).

### Public night subset

The public night subset (`train-data:lila-night`) adds night infrared camera-trap frames of animals to a run.
Tick *Mix in the public night subset* on the Train tab, or pass `--public`.

`assets/train/lila-night.json` defines it: a benchmark-format manifest (per image `file`, `url`, `sha256`,
`size`, `width`, `height`, `tags`, `objects` with `label` and pixel `bbox`), downloaded and verified by the
download manager into `<data root>/train-data/lila-night/` (one SHA-256 pinned part per image;
`list-resources --check-urls` checks every URL). Built by `scripts/build_bench_sets.py --set lila-night-train`
(seed 20261010) in a reviewed commit.

- **Content**: 2714 night infrared (monochrome) frames of fixed outdoor camera traps at 462 camera locations,
  **926 MB** (925,830,552 bytes).
  - 2421 boxes: deer 577, fox 544, opossum 527, skunk 525, raccoon 114, bird 107, cat 12, squirrel 9, dog 5,
    car 1; 407 empty frames (15%, tagged `empty`, read as hard negatives).
  - Labels are `collect.classes` names (species mapped: brocket deer and muntjac are deer, gray and culpeo
    foxes fox, wildcats cat, vehicles car); frames with any other animal (coyote, bobcat, rabbit, rodent, ...)
    are left out, so every animal in a frame is boxed.
  - No person boxes: a `person` class needs your own frames.
- **Sources** (LILA BC, CDLA-Permissive-1.0, attribution in the manifest): Caltech Camera Traps (764) and WCS
  Camera Traps (1059) by capture time 20:00-05:00, Channel Islands Camera Traps (890) and NACTI (1) by a mean
  luma below 110 when there is no time; every frame passes the grayscale (IR) test (chroma spread < 3.0/255).
  Not reviewed by hand: LILA's empty labels are per sequence, so a few empty frames may hold a missed small
  animal.
- **Leakage rule**: disjoint from the `nir-night` benchmark set by image and by camera location (none of its
  cameras is used; ENA24, which has no camera ids, is left out entirely), so `nir-night` stays a fair test of
  a model trained with the subset (a test checks the image side). In a run the public frames are only trained
  on: never held out, never oversampled, in the validation split only when none of your own frames trains;
  your own frames repeat `training.oversample` times beside them.
- **Large-download gate**: over the 500 MB limit, so a run that mixes it in (`--public`, the page's
  *Mix in the public night subset*) and has not downloaded it yet is refused unless `allow_large_downloads` is
  on, `--allow-large` is given (`train run`, `train prepare`, which also downloads it) or the page's
  *Download what is missing* box is ticked; the job checks again before it downloads. Once installed, nothing
  is asked.

Images with `ignore` or `crowd` regions would be left out by the reader (an unlabelled animal would be trained
as background); the subset has none.

ExDark is never used for training (its terms are non-commercial).

### Augmentation

`--night-aug` (page: *Night augmentation*) sets darkness 0.5, noise 0.3, grayscale 0.5 (per-image
probabilities; each also settable):

- grayscale = BT.601 luma in all channels (IR-like);
- darkness = exposure x0.05-0.4 in linear light (gamma 2.2), MAET-style;
- noise = shot noise proportional to the signal plus read noise, sigma 0.01-0.05.

Where it applies:

- Ultralytics: on the fly to the training batches, on top of its own mosaic / HSV / flip.
- transformers: on the fly to the training batches, plus a horizontal flip.
- RF-DETR, whose training loop is the `rfdetr` package's: one augmented copy of each training image the
  probabilities pick is added before training.

Each step computes its branch only for an image its coin picked, with the same random draws in the same order,
so the result and the generator state are bit for bit those of computing every branch (checked with a seeded
comparison on CPU and CUDA, 1,680 cases); the noise is still drawn for every image, as before.

## Reference

- Config keys: `collect.size_floor`, `training.datasets`, `training.dir`, `training.ignore`,
  `training.static_cap`, `training.negative_share`, `training.heldout_share`, `training.oversample`,
  `training.balance`, `allow_large_downloads` in [the config reference](../reference/config.md).
- Commands: [`train prepare`](../reference/cli.md#blue-onyx-prism-train-prepare),
  [`train classes`](../reference/cli.md#blue-onyx-prism-train-classes),
  [`train run`](../reference/cli.md#blue-onyx-prism-train-run).
- Routes: `POST /v1/review/export`, `POST /v1/review/import`, `POST /v1/train/balance-preview`,
  `GET /v1/train/dataset-classes`, `GET /v1/refine` in [the route table](../reference/http-api.md#routes).
- File formats: the label file and the dataset layout in [Dataset file formats](../reference/file-formats.md).

## Measured

Writing the train and validation images at the trainer's size took 27 ms per frame at 600 px on an i5-8500
(release build, 5 threads) and replaced a 930 MB copy per run from drive D: to C:; seeds that share their
images saved 930 MB and about 30 s per seed with the dataset on another volume than the training folder.
Details in [Training dataset preparation measurements](../research/training-dataset-2026-11.md).

## Related

- [Review labels](review.md): the reviewed frames an export takes, the queue and the keys.
- [Dataset check](dataset-check.md): the Refine tab's suggestions to answer before an export, static spots.
- [Training a model](train.md): starting points, convergence and a run.
- [Trained models](trained-models.md): comparing runs on the held-out set.
- [Benchmark](../guides/benchmark.md): running an exported `dir:` set.
- [Training overview](README.md)
