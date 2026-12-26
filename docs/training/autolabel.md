# Auto-label

How the auto-labeler proposes boxes for your dataset frames, how it sorts them for review, and the
related jobs: rerunning on part of the dataset, labelling with any model, self-training, finding
missing labels and overlap suggestions. For anyone preparing frames for a custom model.

`blue-onyx-prism train autolabel` and the **Auto-label** tab propose boxes for dataset frames. They
land in the frames' label files as **pending `source: auto` boxes** through `labels::merge_proposals`
(the service writes every label file; the script only returns proposals as JSONL), so the reviewer
decides. No box a reviewer decided is ever deleted (a box nobody judged, such as a hidden box or an
unjudged reject, can be replaced by a new proposal), and no frame is marked reviewed. Two kinds of box are
pre-sorted for you: boxes a run is sure are wrong are hidden (stored rejected with
`reason: "auto_dismissed"`, or `"spot_dismissed"` at a spot you keep rejecting, see
[Likely, unlikely and hidden boxes](#likely-unlikely-and-hidden-boxes)), and a box at a spot you parked is
accepted (`reason: "parked_spot"`, see [Parked spots](#parked-spots)); neither counts as a reviewer's
decision. Confirmed empty frames (hard negatives) come only from the review.

## Quick path

1. Pick the classes to look for ([Choosing classes](#choosing-classes)).
2. Pick the frames and click *Preview* ([Which frames a run takes](#which-frames-a-run-takes),
   [Preview](#preview)).
3. Start the run on the **Auto-label** tab, or `blue-onyx-prism train autolabel`
   ([Starting a run](#starting-a-run)).
4. Review the proposals on the Review tab: likely boxes first, then the rest
   ([Likely, unlikely and hidden boxes](#likely-unlikely-and-hidden-boxes)).
5. Later passes: rerun on part of the dataset ([Rerunning](#rerunning-labeling-on-part-of-the-dataset)),
   label with a model you trained ([Label with any model](#label-with-any-model),
   [Find missing labels](#find-missing-labels)), and settle overlapping boxes
   ([Overlap suggestions](#overlap-suggestions)).

## Starting a run

1. Open the **Auto-label** tab, or on the Review tab click *Auto-label these frames*, which passes the
   frames its filters select. On the command line: `blue-onyx-prism train autolabel` (every option in
   [`blue-onyx-prism train autolabel`](../reference/cli.md#blue-onyx-prism-train-autolabel)).
2. Choose the classes ([Choosing classes](#choosing-classes)) and the frames
   ([Which frames a run takes](#which-frames-a-run-takes)).
3. Click *Preview* to see how many frames the run takes and a rough time ([Preview](#preview)).
4. Start the run. It is a job of the training queue (one at a time); the Jobs tab follows it.

### Which frames a run takes

**Frames**: `--frames` takes the Review queue's filters as `key=value` pairs:

- `bucket`, `scene`, `camera`.
- `label`: `label=person|car` = frames with any of these classes (the queue's `label=` takes a comma
  list).
- `status` (default `unreviewed`), `source` (default `all`).
- `auto` (`review`, `accept`, `nothing`, `none`; more below: `auto=both`, `auto=overlaps`,
  `auto=dismissed`); the queue's filters are described in the Queue section of
  [the Review guide](review.md).
- `date_from` / `date_to` (`YYYY-MM-DD`) with optional `time_from` / `time_to` (`HH:MM`, To minute
  inclusive): the frame's own time in the configured zone, inclusive; the Review tab's Date filter.
- `import=<id>|any`.
- `again=1`: label frames the same labelers already looked at ([Marker](#the-marker-and-skipped-frames)).
- `limit` (default 200).

The frames are taken in the queue's uncertainty order (most uncertain first), not the Review tab's
default *Recommended* order, which only `GET /v1/review/next` uses. The Review tab's button sends its
own filters.

**Review tab filters and orders.** Besides Bucket, Scene, Camera, Class, Auto, Status and Frames,
*Date* (presets or *From* / *To* days with optional times, by the time each frame was taken in the
configured time zone, not its day folder) narrows the queue; bulk actions and *Auto-label these frames*
follow it. *Order* offers Recommended, Most uncertain first, *Newest first* / *Oldest first* (by the
frame's time, over an Auto filter's own order, not combinable with the balance orders) and the balance
orders; random picks are off under a date range (the Review queue in [the Review guide](review.md)).

### The marker and skipped frames

**Marker**: every frame the labelers return (boxes or not) gets `auto_run: {at, labeler, classes}` in
its label file (a frame without one gets its pre-fill plus the marker). Only frames whose boxes changed
are queued for review.

- A later run with the same labelers (`labeler`, e.g.
  `mm-gdino-tiny + rfdetr-large + qwen3-vl-2b + siglip2-base`) skips those frames (`skipped_done` in the
  report) unless the filter has `again=1` (Review tab: **Label again**).
- When every matching frame was skipped, the run fails saying so.
- A run with a model writes the marker too, with `labeler: "model:<name>@<device>"` (the device it
  asked for), so the same model on the same device skips the frames it looked at unless `again=1`,
  and `auto=` filters see them.
- Which classes a marker covers: [Choosing classes](#choosing-classes).

Writes take the label write lock, so a Review save with a stale `revision` gets a 409 instead of
overwriting merged boxes.

### Run options

**Run options** (Auto-label tab, Advanced):

| Option | Default | CLI | Script flag |
|---|---|---|---|
| Batch the VLM check: up to 8 of a frame's boxes per Qwen3-VL call | on | `--no-vlm-batch` | `--vlm-batch 8` (off: `1`) |
| Skip the VLM check below a fused score (0 < x <= 1); 2% of those boxes are asked anyway, to audit the cutoff | on, 0.15 | `--vlm-min-score X`, `--vlm-all-boxes` | `--vlm-min-score X --vlm-sample 0.02` |
| Load the next frame on a background thread while the GPU works; finish the frame before (WBF, SigLIP, the output line) on another | on | `--no-prefetch` | `--prefetch` |
| Keep finished frames if cancelled (both modes) | on | `--discard-on-cancel` | - |
| GPU of the labelers (shown with more than one usable NVIDIA GPU) | automatic (most VRAM) | `--gpu cuda:N` | `--device cuda:N` |
| Night and IR frames: also look at an enhanced copy ([Night and IR frames](#night-and-ir-frames)) | on, `clahe` | `--night-enhance <mode>` (`none` = off) | `--night-enhance clahe` |
| MegaDetector v6 on night and IR frames (AGPL-3.0 weights, needs SigLIP 2) | off | `--mdv6 [--mdv6-threshold 0.2]` | `--mdv6 <MDV6-yolov9-c.pt> --mdv6-threshold 0.2` |

- The VLM flags are left out when the VLM is off.
- The VLM check is the slow step: about 1 s per box on an M1 (MPS). Most checked boxes score low, which
  is what the minimum score skips; such a box is triaged without a VLM answer. Per-labeler times and the
  share skipped are in
  [the research page](../research/autolabel-2026-11.md#labeler-cost-per-frame-apple-m1-mps).
- Finishing a frame on another thread changes no proposal, score, source or species score; its speed-up
  is measured [there too](../research/autolabel-2026-11.md#finishing-a-frame-on-another-thread-gtx-1070-ti).

### Memory (Windows)

**Memory** (Windows): a labelers run keeps every labeler loaded, so their host memory commit adds up.

| Labeler | Memory commit |
|---|---|
| PyTorch and RF-DETR L | about 2.6 GB |
| SigLIP 2 | 2.0 GB |
| SAM 3 | 6.4 GB |
| MM-Grounding-DINO, Qwen3-VL | twice the checkpoint |
| The default run | about 13.8 GB |

- A run that would grow the paging file into the last 16 GB of its drive is refused before its first
  Python process, naming the labelers to turn off (largest first). The preview says so first.
- A run with a model labels in this process and is not checked.
- The check itself: [Memory commit check before a job](train.md#memory-commit-check-before-a-job-windows), after
  *Data loader workers*.

### Cancel, failure and resume

**Cancel** while the frames are labelled, with *Keep finished frames* on, and the frames finished so far
are not thrown away:

1. The labelers' script writes `proposals.jsonl` line by line (flushed per frame).
2. The run triages and writes those frames exactly like a finished run's (pending boxes, the `auto_run`
   marker, the review queue; a line cut off by the kill is skipped) and removes its work folder.
3. It ends with `stopped after 412 of 2,098 frames; those 412 were saved for review (...)`;
   its report has `cancelled: true`, `frames_done`, `frames_total`.

A run with a model does the same with the frames the model finished. Running the same auto-label again
**resumes**: the marker makes it skip the saved frames (`skipped_done`), and the frame limit counts only
the frames it labels. With `again=1` it looks at all of its frames again.

A cancel before any frame finished, or in another stage (selecting frames, environment, downloads,
installing a model), discards the run as before; so does any cancel with the option off.

**If a run fails.** A labelers run that fails after some frames finished (a crash, a reset GPU) writes
those frames like a Cancel does, then still reports the failure; run it again and it resumes. After a
crash of the service itself, the storage sweep writes the finished frames at the next start and queues those
with something for you to decide. It waits while the folder under review is unavailable, or empty because its
drive is not mounted. The work folder goes once every frame is written. While some cannot be, it stays with
the proposals of those alone, and each later sweep tries only them; the log says why. If that cannot be put
right, delete the folder by hand to drop them. When the folder under review goes while a labelers run writes
its frames, the run names the folder and keeps its proposals; run the same auto-label again once it is back.

**Frames it cannot read.** A frame whose image is gone or cannot be read gets no result. It is left as it was,
without a marker, so the next run takes it again; the other frames are labelled. The summary says how many
frames got no result and names the first. The job's log says why (for a run with a model, of the first few
images). A run in which no frame got a result fails. The summary also says how many files or folders could not
be read when the frames were selected.

**If queueing fails.** The frames are labelled and saved, but not in the review queue. The error says so. Find
them on the Review tab with *Frames: all collected* and the other filters.

### Per-frame times of a run

A labelers run keeps its per-frame times after its work folder is removed:

- the task report's `labeler_ms` has, per labeler, the nearest-rank `median` and `p90` of the per-frame `ms`
  and the `frames` it ran on (the VLM and SigLIP only on frames with a box to check);
- the summary adds `time per frame (median / p90 ms): gdino 412 / 530, rfdetr 85 / 97, ...`.

Records of older runs have no `labeler_ms`.

## Choosing classes

A run looks for `collect.classes` unless it names some of them (`--classes a,b`; the pages' class
picker).

- Each named class must be in the list (matched case-insensitively, the list's spelling kept). Anything
  else is refused before the run starts, because the reviewer could not accept its boxes.
- Proposals of other classes are dropped and counted (`dropped_other_class` in the report).
- A detection label is first mapped onto the list's spelling (`triage::map_label`: the same name, else
  the same name ignoring case, else the same COCO class through the aliases). A VOC-spelled model's
  `motorbike`, `tvmonitor`, `pottedplant`, `aeroplane`, `sofa`, `diningtable` count as the list's
  `motorcycle`, `tv`, `potted plant`, `airplane`, `couch`, `dining table`. The box gets the list's class
  and keeps the model's spelling in `model_label` (the Review tab shows "was motorbike"); the report
  lists the renames (`renamed`) and counts boxes per mapped class (`by_label`).

**Classes and the marker.** The marker records the run's classes (`auto_run.classes`; files written
before runs could pick classes have none, which counts as the whole list), and the skip rule becomes: a
frame is skipped only when the same labelers looked at it for **every** class of this run.

- A run for `raccoon` after one for `person, car` labels the frames again; a run for `car` after the
  full list skips them.
- `auto=nothing` still means "auto-labelled, no auto evidence"; the Review tab reads `auto_run.classes`
  to say which classes were found absent, which says nothing about the others.
- Self-training with `--classes` compares only detections and reviewed boxes of those classes (a
  detection of one may still match a reviewed box of another class: a class change).

**Classes outside COCO.** RF-DETR L proposes only COCO classes (`coco_class`, mirrored in Rust by
`training::autolabel::catalog::coco_class` with a parity test against `scripts/autolabel.py`); every
other class (`raccoon`, `opossum`, `package`) comes from MM-Grounding-DINO alone. Such boxes can never
have both labelers agree, so the triage always says `review` for them: pick them for a run when there
is time to review.

**The class catalog.** `GET /v1/review/class-catalog` (admin) lists every class worth offering: the
review list, the default phrases, vehicle and animal names, the 80 COCO classes and every configured
model's classes, each with its category, prompt phrases, `coco` flag and the models that emit it, plus
`relevant` (the review classes the enabled models report after their `object_filter`).

**Hidden classes.** `collect.hidden_classes` (subset of `collect.classes`; `POST /v1/review/classes`
with `hidden`; the Review tab's *don't want*) are classes you do not review:

- hidden from the Review tab, left out of the pre-fill and of auto-label runs (a run of hidden classes
  only is refused);
- their pending boxes are rejected (`reason: other_class`) when a class becomes hidden;
- they stay in the list and keep their YOLO class ids (Unwanted classes in [the Review guide](review.md));
- removing a class from the list drops it from the hidden list too.

Both keys' rows: [the config reference](../reference/config.md#the-config-file).

## Labelers

A labelers run passes each frame through these steps. Every model is pinned and downloaded on demand.

| Step | Model | Licence | Pin | Download |
|---|---|---|---|---|
| 1. Open vocabulary | MM-Grounding-DINO tiny (Swin-T, O365 + GoldG + V3Det) by default; base (Swin-B) or large (Swin-L, all data) with `--gdino` | Apache-2.0 | `openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det` at `ef2053aa`, `..._base_o365v1_goldg_v3det` at `6f52a617`, `..._large_all` at `0445d0a0` | 0.7 / 0.9 / 1.4 GB |
| 2. Closed set (COCO classes) | RF-DETR L | Apache-2.0 | `train-base:rfdetr-large` (the training base pin) | 0.14 GB |
| 4. Crop check | Qwen3-VL 2B Instruct by default; 4B / 8B with `--vlm`, `off` | Apache-2.0 | `Qwen/Qwen3-VL-2B-Instruct` at `89644892`, `-4B-` at `ebb281ec`, `-8B-` at `0c351dd0` | 4.3 / 8.9 / 17.5 GB |
| 4. Species ranking | SigLIP 2 base | Apache-2.0 | `google/siglip2-base-patch16-224` at `75de2d55` | 1.5 GB |
| Night and IR frames, opt-in | MegaDetector v6 YOLOv9 compact ([below](#night-and-ir-frames)) | AGPL-3.0 | `model:mdv6-yolov9-c`'s Zenodo file (`MDV6-yolov9-c.pt`) | 0.05 GB |

Every file is pinned by commit and SHA-256 (`src/resources/catalog/autolabel.rs`; the LFS SHA-256 of the
safetensors, the small files downloaded and hashed) and downloaded by the download manager into
`tools/train-weights/<key>`. Downloads over 500 MB need `--allow-large` (page: the download box) or
`allow_large_downloads`. SAM 3 can take step 1's seat ([SAM 3](#sam-3-as-the-open-vocabulary-labeler)).

The steps, per frame:

1. **MM-Grounding-DINO**: one prompt phrase per class plus its synonyms (built in for the default
   classes, e.g. `opossum` -> "opossum", "Virginia opossum"; `training.synonyms` replaces a class's
   phrases), joined as `a. b. c.` and split into batches of at most 200 text tokens (the encoder takes
   256). A phrase it reports partly or run together is mapped back to its class by the most shared
   words. Boxes at or above 0.2, class-aware NMS at IoU 0.6.
   - transformers 5.17 declares the per-layer decoder box heads of `MMGroundingDinoForObjectDetection`
     tied to layer 0's, but the checkpoints have one head per layer: loaded as is, every box came out a
     few pixels wide and the full frame high. The script loads each layer's head from the checkpoint
     again (`untie_decoder_heads`); after that the boxes are right (checked against the same image on
     CPU and MPS).
2. **RF-DETR L** for the classes that are COCO classes (with aliases: `motorbike` -> `motorcycle`), at
   or above 0.3.
3. **Fusion**: weighted boxes fusion (Solovyev et al., `conf_type="avg"`, IoU 0.55, weights 1:1), per
   class, written in the script and covered by its `--self-test` (also run by `cargo test` when a
   Python 3 is on PATH, and by every auto-label run).
   - A class only MM-Grounding-DINO knows (`raccoon`) is fused over it alone; a box only one of two
     labelers found keeps half its score.
   - Each box records each labeler's score (`labelers`) and whether both found it (`agree`).
4. **Checks**: Qwen3-VL answers "Is there a real <label> in this image? Answer yes or no." for the crop
   (20% padding, at most 448 px) of every box at or above `--vlm-min-score` (default 0.15), plus 2% of
   the boxes below it for the audit (`vlm`, with `expected: "yes"`).
   - A reply that is neither yes nor no leaves the box unchecked, never a no.
   - Older label files hold the earlier seven-way answer (`plant`, expected `person`), which still loads
     and shows.
   - SigLIP 2 ranks the animal classes on the crop (prompt ensembles; at night "an infrared night-vision
     photo of a ...") and stores the probabilities (`species_scores`).
5. **Triage** (the service, `training::autolabel::triage`): `accept` only when both labelers agree, the
   fused score is at least 0.6, the VLM did not object and SigLIP ranks the box's own species first; a
   person or an animal on a night or IR frame is always `review`. Every box gets `triage` and the
   reasons (`why`).
   - A proposal that matches an existing box of the same label (IoU >= 0.5) is dropped by the merge
     rule, but its evidence (VLM answer, species) is put on that box: a model box the VLM calls a rock
     shows it on the Review tab, and a suppressed / below-threshold / verifier-found box triaged
     `accept` is accepted on save instead of rejected.
   - A proposal on a *pending* box of another label (and no box of its own label) becomes a
     **class suggestion** on that box (`auto_label`, `auto_score`, triage `review`; `class_suggestions`
     in the report) instead of being lost.
   - New boxes on unreviewed frames are then sorted into
     [likely, unlikely and hidden](#likely-unlikely-and-hidden-boxes).
6. **Bulk accept**: frames whose triage alone settles them (`auto=accept`: boxes `accept`, nothing else
   pending but unconfirmed model hints, no hidden box) can be saved as reviewed in one go from the Review
   tab (`POST /v1/review/accept-auto`, `bulk_accepted: true` in the file); everything else waits for a
   reviewer.

On Apple silicon everything runs on MPS (float16 for Qwen3-VL); `PYTORCH_ENABLE_MPS_FALLBACK=1` covers
missing ops.

## Likely, unlikely and hidden boxes

A labelers run sorts the new boxes of frames nobody has reviewed into three tiers, from the
measurements in [Measuring auto-label](#measuring-auto-label). The constants are in
`training/autolabel/triage.rs`; change them only after measuring again.

| Tier | Rule | What the page does |
|---|---|---|
| Hidden | Pending auto box, score < 0.15, not a `truck`, not found by SAM 3 | Rejected with `reason: "auto_dismissed"`: not drawn or listed until you ask |
| Likely | Pending auto box, score >= 0.25, the VLM said yes to the yes/no question | Marked with a star, first in the list, and its frame first in the queue. `c` or *Accept likely (N)* accepts them all |
| Unlikely | Everything else | Drawn quieter, listed after the likely boxes. `Shift+D` clears them |

The run's summary and report give the counts: `likely`, `dismissed` (left out of `added`) and `audit`.

**Reviewing hidden boxes.**

- **Hidden boxes are recoverable.** They stay in the label file. *Show N hidden* or `i` shows a frame's
  boxes dimmed, `auto=dismissed` finds the frames, and accepting one makes it a label. They are no hard
  negatives and teach no spot memory, since nobody judged them.
- Before you save, *Anything missing?* says how many are hidden. `Shift+Q` (or *Look in quarters*) then
  zooms to each quarter of the frame in turn (`QUARTER_SHARE` 0.55 of each side, so an object on a
  centre line is whole in one; Esc or a fifth press shows the whole frame), because missed objects are
  mostly small or distant.
- No bulk save takes a frame with hidden boxes: a saved frame claims it is complete, so a real object
  nobody looked at would train as background.
- **The filter is checked.** About 2% of the boxes that would be hidden stay visible, marked *audit
  sample: normally hidden*. The same box gets the same answer on a rerun. Your verdicts show on the
  Review tab as *Hidden-box check: 1 of 40 was real*, with a percentage from 20 boxes on.

**The rules behind the tiers.**

- **Only the score hides a box.** A VLM no never does, because 40% of those boxes were real on public
  sets. With the VLM off nothing is likely, and the score still hides boxes.
- **`truck` is never hidden.** 10.7% of the real trucks scored below 0.15.
- **SAM 3 never hides a box.** A box it found stays, and so does anything else on a SAM 3 run, because
  these thresholds were measured with MM-Grounding-DINO. A run with a model and `--missing-only` hide
  nothing.
- **Classes only one labeler can report are safe.** The fusion does not halve them, so their score is at
  least that labeler's own threshold: 0.2 for MM-Grounding-DINO. A test holds a raccoon at 0.2 to this.
- **A rerun can bring a box back.** A later proposal of the same label on a hidden box takes its place
  and is sorted again: the same score hides it again, a higher one or SAM 3's shows it. A run with a
  model shows it too.
- **Only new boxes are sorted.** Boxes of older runs stay as they are, an old seven-way VLM answer is
  never likely, and reviewed, sent-back, skipped and confirmed-empty frames follow the rules under
  [Rerunning labeling](#rerunning-labeling-on-part-of-the-dataset) with no tiers.

## Spot memory of fixed cameras

On a fixed camera, most false boxes come back in the same few places, and real parked objects get
rejected frame after frame, which teaches the model that a real car is background. A labelers run uses
what you decided at each place: it hides boxes at spots you keep rejecting and accepts boxes at spots
you marked as parked. This runs in Rust, after the tiers above, on boxes of frames nobody has reviewed.
Serving does not change: alerts are as before. The evidence is one camera so far
([Measured](#measured)), so treat it as a first result.

### Rejected spots

**Rejected spots.** A place is a rejected spot when you rejected a box there on at least 2 frames:

- same camera and frame size, IoU >= 0.6, the same object class (vehicle classes count as one);
- spot edits, bulk rejects, and duplicates and too-small rejects do not count, as in the repeats
  history.

A new box at such a spot is hidden with `reason: "spot_dismissed"`, which every reader treats like
`auto_dismissed`, and the page says *hidden: you rejected this spot N times*.

- Only rejections of the 30 days up to the frame's date count (`spots::REJECTED_WINDOW_DAYS`). One
  dated after the frame does not. Dates are day folders; the Review tab's list of rejected spots is as
  of today in the configured `timezone` and also takes a folder dated the day after (a UTC folder named
  before the `timezone` key, on an evening west of UTC).
- A place where a box of that object was ever accepted is no spot, however often you rejected it there.
- A box with a fused score of 0.5 or more stays visible, and so does a likely box (0.25 or more with a
  VLM yes): a real object at a bad spot on an unlucky frame must not disappear.
- `truck` may be hidden here: that exception is for the score rule, and a spot rests on your own look.
- A SAM 3 run and a run with a model use no spots, and a box SAM 3 found is never hidden.
- The same 1 in 50 stays visible, marked `audit`. Its verdict counts in the *Hidden-box check* with the
  score filter's samples.
- A box below 0.15 is hidden by the score first, so it reads as `auto_dismissed`.

### Parked spots

**Parked spots.** *Real, parked* (`Shift+T` on the decision card) accepts the box and adds a spot to
`<review folder>/spots/<camera>.json` (Spots in [the Review guide](review.md)). This store exists
because the repeats history is capped and forgets.

- It is offered only for classes that park (`statics::may_be_static`: vehicles and other known
  inanimate COCO classes; never a person, an animal or a class this build cannot place, the labels
  answer's `parkable`). `POST /v1/review/spots/parked` refuses the others with a 400 (retiring a spot
  takes any label).
- A spot of a person or an animal saved by an earlier build is still read and still accepts boxes until
  it is retired: *Forget this spot* on the card of a box accepted there (*Parked here since ...*), or
  *Camera moved: forget spots* for every spot of the camera.

Later, a pending auto box of the exact same label at IoU >= 0.8 is accepted with `reason: "parked_spot"`
and keeps its evidence; its frame stays unreviewed.

- If the VLM said no to the yes/no question, the box stays flagged instead, so a car that left is not
  labelled. A box the VLM was not asked about is accepted.
- *Accept repeat-only frames* follows the same rule: it does not save a frame with an accepted box the
  VLM said no to.
- A SAM 3 run accepts nothing here, because a bulk accept reaches the exports.
- An existing box from an older run is taken too, but an audit sample and a box with another class
  suggested are not.
- A model box from the pre-fill stays pending, even when the labelers confirm it.

### The camera moved

**The camera moved.** *Camera moved: forget spots* in Panel options retires every parked spot and sets
`moved_at`, so that rejections and accepts from frames before that moment stop counting.

- The time in the frame's name decides, an old UTC name and a name in the configured `timezone` alike.
- A frame name with no time counts as before the move unless its day folder is later than the move's
  date (UTC and zone both).
- A run reads the spots once, at its start, so a run already going keeps what it read. It also learns
  nothing from its own writes.

The run's summary and report give `spot_dismissed` (left out of `added`) and `parked_accepted`.

## SAM 3 as the open-vocabulary labeler

SAM 3 (`facebook/sam3`) can take MM-Grounding-DINO's seat (step 1 of [Labelers](#labelers)):
`train autolabel --sam3`, or *SAM 3* in the open-vocabulary select under Advanced on the Auto-label tab.

- It is **opt-in**: the default stays MM-Grounding-DINO, and the full comparison of the two has not been
  run, so nothing here says SAM 3 is better.
- Steps 2 to 5 are unchanged, with one exception: **a SAM 3 box is never triaged `accept`** (the 0.6
  rule was tuned for MM-Grounding-DINO + RF-DETR), so *Accept auto-labeled frames* never takes a frame
  on SAM 3's word.
- It cannot be combined with *Label with a model*.

**Threshold.** `--sam3-threshold` (needs `--sam3`), or the *SAM 3 threshold* field on the Training and
Review cards, shown while SAM 3 is the chosen labeler (form field `sam3_threshold`; an import's chained
auto-label takes it too).

- It is SAM 3's own score before fusion, from 0.01 to 1, default 0.3: a higher value means fewer boxes
  and missed faint objects. A box only one labeler found scores half that after fusion.
- The value appears in the run's summary.
- The frames' marker names the labelers, not the threshold, so a rerun at a new value skips the frames
  already looked at unless the filter has `again=1` (*Label again*); Preview says so.
- A rerun adds boxes and removes none, so a higher value does not clear the boxes of an earlier, lower
  one.

**Cost.** About 5 s per frame on a GTX 1070 Ti with 22 prompt phrases (about 2 s plus 0.2 s per
phrase), against 0.55 s for MM-Grounding-DINO tiny. It was not measured on Apple GPUs. *Preview*
([below](#preview)) gives a rough time before you start.

**Licence.** The SAM License allows commercial use and modification; redistribution must carry the
licence, and it bars military and ITAR uses. The app does not ship the weights: it downloads them
(3.4 GB, pinned by commit and SHA-256) after you accept the licence on Hugging Face.

### Getting the SAM 3 weights

**Getting the weights.** The repository is gated, so the download needs a Hugging Face account that has
been approved:

1. Open <https://huggingface.co/facebook/sam3> (the Auto-label tab links it, under Advanced) and
   request access. Approval can take a while.
2. On the Auto-label tab, under Advanced, click **I have access, download**. This is also your consent
   to the 3.4 GB. If the files are already in the weights folder (a copy you made by hand), they are
   checked by hash and used with no login and no network.
3. If the page asks for a login, run the command it shows, from the account the service runs as
   ([Service accounts](#service-accounts)). It asks for a Hugging Face token without echoing it and
   checks it; a **read-only** token is enough (make one at <https://huggingface.co/settings/tokens>). A
   fine-grained token also needs read access to public gated repos. Click **Try again**.

What a refusal means:

| The page says | Cause | What to do |
|---|---|---|
| needs login | No token found, or Hugging Face refused it (expired, revoked, mistyped) | Run the shown command with a new token |
| token unreadable | A token file exists but this process cannot read it (often the service account) | Run the command as the service's account |
| needs access | The token is valid but the account is not approved for `facebook/sam3` yet, or a fine-grained token lacks the gated-repos permission | Request access, wait for approval, then Try again |

- A refusal is final for that attempt: the app does not retry a 401 or 403 from Hugging Face.
- The token is never shown, logged or passed to Python. It is looked up as `HF_TOKEN`, then the token
  saved by `hf-login` (`<data root>/tools/hf/token`), then the `hf` CLI's own file; the page says which
  one is in use and warns when `HF_TOKEN` hides a saved login.
- `blue-onyx-prism hf-logout` deletes the saved token.

### Service accounts

**Service accounts.** `hf auth login` alone does not reach a service: the `hf` tool exists only after
the training environment is built, and a service account cannot read your profile's login file. Run the
app's own `hf-login` as the account that runs the service, with the service's config (on Windows it
gives `tools\hf` a protected ACL: Administrators, SYSTEM, you, and the service account read-only; a
failure is a warning):

- The easiest way: the SAM 3 panel of the Auto-label tab shows the whole command for this install with a
  **Copy** button, and says how to run it.
- The same line by system: [Config file, log and commands on each
  system](../guides/troubleshooting.md#config-file-log-and-commands-on-each-system), with `hf-login` at its
  end. In Docker it asks for the token, so it needs `docker exec -it`.
- Docker, instead: start the container with `HF_TOKEN` set.

### Removing SAM 3

**Remove** (the panel's button) deletes the whole SAM 3 weights folder. It is refused:

- while any job of the service's queue is queued or running (the decision and the delete happen with
  new jobs held off, so no auto-label run is queued in between);
- while a `train` command in another process holds `tools/.train.lock`.

## Night and IR frames

The camera's model misses most at night, and the Review queue can only rank an object some labeler
proposed. A labelers run gives frames whose scene is `night` or `ir` two extras
(`training::autolabel::night`, `scripts/autolabel.py`): an enhanced copy (on by default) and
MegaDetector v6 (opt-in). A run with a model uses neither extra.

### Enhanced copy

**Enhanced copy** (on by default; Advanced: *Night and IR frames: also look at an enhanced copy*; CLI
`--night-enhance <mode>`, `none` turns it off): every labeler (MM-Grounding-DINO or SAM 3, RF-DETR L,
MegaDetector) also runs on a copy of the frame enhanced by CLAHE (clip 2, 8 x 8 tiles; any `preprocess`
mode of [the night / IR guide](../guides/night-ir.md#settings) works).

- The boxes of both copies are kept per labeler, then fused as usual. A box of the copy that is the same
  object as one of the original's (the same label, or two animal classes, or two vehicle classes, at IoU
  0.5 or more or with 80% of the smaller box inside the other) is that box, and the higher score wins; a
  person on a bicycle stays two.
- The copy has the frame's size, so its boxes are boxes of the frame. The VLM and SigLIP 2 crop the
  original, and the frame and label file keep the original.
- The open-vocabulary labeler takes about twice its time on those frames (Preview counts it).
- The script's `enhance_array` is the byte-for-byte twin of `model::enhance::apply` (a Rust test feeds
  both the same synthetic frames: colour and monochrome, black pixels, frames smaller than the tile
  grid).
- A request stored without the option (a queued job, an import's chained run) reads as on, CLAHE, like a
  new one; an explicit off stays off.

Whether the copy finds more real objects than false ones on your cameras has not been measured, so every
box says where it came from: the script's line gives each box `views` (`original`, `enhanced`) and
`enhanced_raised` (its score came from the copy). A box the copy alone found, or whose score came from
it:

- is **never triaged `accept`** and never hidden for its score (the thresholds were measured on original
  frames), nor accepted at a parked spot;
- carries the reason *found on the enhanced night copy only: always reviewed* or *its score came from the
  enhanced night copy: always reviewed* (`triage::ENHANCED_ONLY_WHY`, `ENHANCED_RAISED_WHY`), which a
  review keeps, so your accepts and rejects of those boxes can be counted later.

The report's `enhanced_boxes` gives, per labeler, the boxes only the copy found.

Why a copy is *added*, never put in the original's place: CLAHE and gamma on every frame lowered the
service models' person recall by 3 to 13 points on ExDark
([night / IR measurements](../research/night-ir-2026-10.md)), so the union keeps what the original finds
and adds what the copy finds.

### MegaDetector v6

**MegaDetector v6** (opt-in; Advanced: *MegaDetector v6 on night and IR frames*; CLI
`--mdv6 [--mdv6-threshold 0.2]`): Microsoft's camera-trap detector (`MDV6-yolov9-c.pt`, YOLOv9 compact,
trained on camera-trap images including night IR; classes `animal`, `person`, `vehicle`).

- It comes from the catalog's pin of the `mdv6-yolov9-c` export (Zenodo record 15398270, SHA-256
  pinned, 52 MB, into `tools/export-weights/mdv6-yolov9-c`), run by the training environment's
  Ultralytics.
- Its weights are **AGPL-3.0**: ticking the box accepts that licence (nothing is redistributed).
- It needs SigLIP 2, which names its animals.

| MegaDetector box | Becomes |
|---|---|
| `animal`, SigLIP 2's top species of the run's animal classes at 0.5 or more | a box of that species |
| `animal`, top species below 0.5 | a box of that best guess, reason *animal? MegaDetector found an animal; SigLIP's best guess is raccoon (0.32)*, with the scores |
| `animal`, the run has one animal class | that class, as *animal? ... dog is this run's only animal class, nothing ranked the species* |
| `person` | the run's person class (none: left out) |
| `vehicle` | a vote only, unless the run has a `vehicle` class |

A box on one of the other labelers' fused boxes of the same object (IoU over 0.55; for an animal any
animal class, for a vehicle any vehicle class) is a **vote**: `labelers["mdv6"]` on that box, its score
and `agree` unchanged, so agreement and *found by 2+ labelers* count it. Any other box joins with
MegaDetector's own score and `labelers: {"mdv6": s}`. Such a box (only MegaDetector found it):

- is **never triaged `accept`** (*found by MegaDetector only: always reviewed*): the accept rule was
  tuned on MM-Grounding-DINO + RF-DETR, and a bulk accept reaches the exports;
- is never hidden for its score (its score is MegaDetector's, not a fused one), but a spot you rejected
  hides it like any box;
- is never accepted at a parked spot.

A vote of MegaDetector on another labeler's box keeps that box from being hidden for its score too (a
raccoon MM-Grounding-DINO found at 0.1 that MegaDetector saw stays visible), and never moves it toward
`accept`: `agree` is about MM-Grounding-DINO and RF-DETR alone.

### The night extras and the marker

The frames' marker names the extras on night and IR frames only (`... + mdv6-yolov9-c + night-clahe`), as
the script reports it ran them on that frame: a frame whose enhanced copy failed gets no `night-clahe`,
so the next run labels it again.

- A marker with more extras than a run asks for covers it (after a MegaDetector run, a run without
  MegaDetector skips those frames).
- A run with an extra the marker lacks, or another enhancement mode, labels the night frames again, and
  skips its day frames.
- Preview counts MegaDetector's time (an estimate, 0.05 s per view, not measured) and, with the VLM on,
  one box of its own per night frame for the VLM (1 s).

The summary and report give `night_enhance`, `mdv6`, `frames_enhanced`, `enhanced_boxes`, `mdv6_votes`,
`mdv6_added`, `mdv6_guesses`.

## Rerunning labeling on part of the dataset

The Auto-label tab's **Which frames** select (under Advanced) picks the frames: *Unreviewed*,
*Reviewed*, *Reviewed with overlaps or duplicates*, *Unreviewed with overlaps or duplicates*, *All*, or
*Custom* (the existing fields).

- On the command line the same is `--frames "status=reviewed,auto=overlaps"` (`auto=overlaps` selects
  frames with overlapping boxes you have not yet checked; frames whose overlaps a reviewer already
  checked stay out).
- A frame the same labelers already looked at is skipped unless the filter has `again=1` (Review tab:
  *Label again*).

**Found by two.** `auto=both` (Review tab's Auto filter and the card's Custom *Auto-labelled* select:
*found by 2+ labelers*) selects frames with a pending box that two or more labelers found, most such
boxes first, so the likely real and still unsettled boxes come up early. Only pending boxes count, so a
reviewed frame has none, and boxes of unwanted classes do not count on the page or in a run.

### Preview

**Preview** (the button on the card; `train autolabel ... --dry-run` on the command line; nothing is run
or written, and no GPU, download or login is needed) shows:

- how many frames match, and how many a run takes after `limit`;
- how many are skipped because the labelers already ran;
- the split by status;
- a rough time (SAM 3: 2 s + 0.2 s per phrase per frame; MM-Grounding-DINO 0.55 s; both before the VLM
  check, on a GTX 1070 Ti).

It warns when reviewed frames are in scope, adds with the VLM off that a box only one labeler found
cannot reopen them, and warns when `limit` is below the match count (the preset never changes `limit`
for you).

### What happens to reviewed frames

**What happens to reviewed frames.** A rerun never changes a box you decided: accepted and rejected
boxes stay as they are. On a reviewed frame the run adds a proposal only when all of these hold:

1. it is a confident new object: the labelers agree, or one of them scored it 0.5 or more and Qwen3-VL
   said yes to it;
2. no check (Qwen3-VL, SigLIP 2) objected;
3. it does not sit on a box you decided as another class or on one you rejected.

A check that did not run counts for nothing: a box only one labeler found cannot reopen a frame at any
score when the VLM is off, when *Skip boxes scoring below* skipped it, or when its reply was unclear. The
report counts these as `filtered_unchecked`, which also takes in such boxes that only repeat one already
on the frame. Measured: with both checks off, 22 of 41 reviewed frames reopened, mostly on false boxes;
with them on, 0 of 16 ([research](../research/autolabel-2026-11.md#reruns-on-reviewed-frames)).

- A frame that gains a box goes back to **unreviewed** with a note ("re-label by sam3: ...") and
  **leaves the exports until you save it again**; exports you already made are unaffected.
- Frames you skipped and frames you confirmed empty, reviewed or not, never gain a box; the run only
  records its scores and its marker.
- These rules also apply to a frame an earlier re-label sent back.

**Undo.** *Restore reopened frames...* on the Review tab (`POST /v1/review/restore-reopened`, with a
dry-run count first) puts back to reviewed every frame the run reopened that has no pending box left,
for example after you rejected the proposals (*Reject auto boxes below...*). Frames with a pending box
are left alone. A frame you had checked for overlaps gets that check back, so
*Reject stacked duplicates* still leaves your kept boxes alone, unless *Accept this spot* took a new box
on it: that box was not part of your check.

**Votes and overlap suggestions.** When a rerun's labeler finds a box that is already there, its score
is added to that box's list of labelers (an extra witness for [Overlap suggestions](#overlap-suggestions));
nothing else on the box changes. New votes only count in the suggestions of frames that are not yet
checked, and pairs already answered stay answered, so tick **Ask again** on *Suggest overlaps...*
(`again=1` on the command line) after a rerun. Suggestions stay for you to confirm; how useful SAM 3 is
as a witness has not been measured.

A labelers run that fails part way resumes when you run it again
([If a run fails](#cancel-failure-and-resume)).

## Label with any model

`train autolabel --with-model <id>` (the Auto-label tab's *Label with a model*, under Advanced;
`POST /train/autolabel/start` `with_model`) labels the frames with a detection model through the
service's own pipeline (the benchmark's decode, preprocess, infer, postprocess; no Python, no training
GPU needed), default threshold 0.3, by default over the **unreviewed** frames (first-pass labelling).

- Its boxes are pending `source: auto` boxes like the labelers'.
- When it finds an existing box again, the merge drops its proposal as for the labelers, and the model's
  name and score join that box's labelers: a vote for overlap suggestions and `auto=both`, counted in
  the run's summary. The vote takes the best box of the same object at IoU 0.7 or more and changes
  nothing else on it: no state, frame status, disagreement note or review queue.
- A pending box with no evidence gets the model's evidence as before, not a vote.

### Which models a run can use

**Sources** (`GET /v1/autolabel/models`, admin, `training::autolabel::models`):

| `source` | What | `id` |
|---|---|---|
| `config` | every entry of `models`, enabled or not | its name |
| `local` | a model file in `models_dir` no entry uses (the Config page's *Local models*), family `auto` | `local:<file>` |
| `catalog` | a model resource of this platform no entry uses: downloaded, or exported on this machine (`needs_export`) | `resource:<catalog id>`, e.g. `resource:model:rfdetr-large` |

```json
{"success": true,
 "models": [{"id": "rfdetr-large", "source": "config", "name": "rfdetr-large", "installed": true,
             "in_config": true, "enabled": false, "family": "rfdetr", "classes": 80, "coco": true,
             "size_bytes": 135795376, "needs_export": false, "large": false, "license": "Apache-2.0",
             "note": "", "device": "auto"}],
 "devices": [{"value": "auto", "label": "auto (openvino:gpu)"}, {"value": "openvino:cpu", "label": "..."}],
 "default_threshold": 0.3}
```

- Sorted config (enabled first), local, then catalog by size (bigger is usually more accurate).
- `classes` is null when the class names are not known before a download (the YOLOv5 models with their
  own class file); `coco` says every class is a COCO class (aliases applied).
- `size_bytes` is the file size, or for a catalog model the download (an export: its weights).
- `large` means installing it needs the large-download permission: over 500 MB, or an export whose
  toolchain is not set up yet.
- `devices` are `auto` (with what it picks now) and every runnable device option.
- The CLI also takes a catalog model's plain name (`--with-model rfdetr-base`).

**Install on demand**: a catalog model that is not on disk is installed by the run itself, in its stage
2, *installing the model*: downloaded by the download manager (SHA-256, resume), or exported with the
export toolchain (`resources::export::run_export`, the export lock: one export at a time with the Config
page's), with progress on the task and cancel.

- It is gated like the Config page: a large download needs `allow_large` (page: the download box; CLI
  `--allow-large`) or `allow_large_downloads`, and an export this platform cannot run is refused.
- A non-commercial / personal-use licence (DEIMv2, the ExDark RF-DETRs) needs `confirm_license` (CLI
  `--confirm-license`), refused before the run starts.
- Stage 3 then adds a local or catalog model to the config **disabled** (the Config page's Add to config
  rules, through `save_config` in the service, the config file in the CLI), so it is never loaded for
  serving and the next run finds it as a config model.
- Nothing is downloaded outside a run the user started.
- A local model has family `auto` ([detected](../guides/models.md#adding-a-model-by-path) when it loads); when
  that fails the run says to set the family on the Config page (Models card).

### Device and pre-accept

**Device per run**: `device` (CLI `--device`, any device spec, `auto` included) overrides the model's
configured device for this run only (not saved); empty = the model's device. The report records the
device asked for (`requested_device`) and the one that ran (`device`), and the marker uses the asked one
(`model:<name>@<device>`). On a CPU, large models are slow: RF-DETR L takes about 1 s per frame, so pick
a GPU device or a smaller model for big batches.

**Pre-accept**: `model_accept_score` (CLI `--accept-score-model`, 0.01..1, at least the threshold;
default off) triages boxes at or above it `accept` (why: "model <name> at 0.87 >= 0.80"), the others
`review` ("score 0.55 below 0.80"); a person or an animal on a night or IR frame stays `review` (the
labelers' rule). Without it every box is `review`. Pre-accepted frames are what the bulk accept
(`auto=accept`, `POST /v1/review/accept-auto`) takes.

## Self-training

Self-training is a run with a trained model over the reviewed frames too: an explicit `status=any` (the
Auto-label tab's preset).

1. For a frame that was reviewed, its detections (labels mapped onto the list) are compared with the
   training labels (accepted and added boxes):
   - a detection matching none at IoU 0.5 is *new*;
   - one whose best match has another label is a *class change*;
   - a training box no detection matches is *missed*.

   A detection whose best match, of all boxes at IoU 0.5, is a box of its label that you rejected is neither
   *new* nor a *class change*: the merge drops it, so there is nothing to look at. A box that was rejected as a
   duplicate, by a rule, by score or class in bulk, or by saving the frame does not count as rejected by you.
   Nor does a model's hint (suppressed, below threshold, verifier find) that you rejected by itself without a
   reason: it is stored like one that saving rejected. One you rejected with *Reject the rest* counts as yours.
2. Any of them puts the frame back to `unreviewed` with
   `disagreement: "re-label by <model>: 1 new box, 1 missed"`, and the Review queue lists such frames
   first.
3. The detections are merged as pending auto boxes (`review`, or `accept` at a pre-accept score).

Train, re-label, review the disagreements, train again: 2-3 rounds, IR frames and rare species first.
To look only for unlabelled objects, use [Find missing labels](#find-missing-labels) instead.

## Find missing labels

`train autolabel --with-model <id> --missing-only` (the *Find missing labels* box on the Training and
Review tabs; `POST /train/autolabel/start` `missing_only`) looks for real objects with no box on frames
you already reviewed, and nothing else. An unlabelled object teaches a model that the object is
background and counts as a false alarm in validation.

1. Run it once per model, one task each. Existing boxes get no evidence and no vote.
2. Review the proposals: *Accept this spot on all frames* takes them like any pending box (parked cars),
   and `t` (unsure) marks an unclear one. For a labelers run, see
   [Spot memory](#spot-memory-of-fixed-cameras).

Why not the self-training loop above: it also reopens frames for missed boxes and class changes (with
`truck=car`, every truck), asks a model about frames it trained on, and its merge drops any proposal on
a rejected box, so a real car under an automatic reject stays hidden.

### Which frames it looks at

**Frames:** every frame of the folder under review (`status` and `source` of the filter are set to `any`
and `all`, other filters apply) that is `reviewed`, or `unreviewed` with a `disagreement` note, so a
second model can add to the first one's proposals.

- Frames confirmed empty are left out.
- So are the frames the model trained on: `<model>.provenance.json` beside the model file gives the run,
  `<training dir>/<run_id>/data/train.txt` the frames; validation and held-out frames stay in.
- A model without that record (a catalog or plain local model) gets a warning and no frames are left
  out.
- When the record is there but `train.txt` is gone the run refuses to start, since it can no longer
  tell.

**Defaults:** the threshold 0.3 becomes 0.5 and the limit 200 becomes 20000; any other value is used as
given, so `--threshold 0.3` cannot be asked for (0.31 can). `--accept-score-model` is refused: you check
every box.

### What it adds

**Rules** (`triage::apply_missing`), per detection, highest score first, against the boxes of the same
object (the same class, or two of car, truck, bus, van, so a car on a labelled truck is no new object):

| Existing box | Result |
|---|---|
| Accepted, added or pending, at IoU >= 0.3, or with at least 50% of the detection inside it (this run's boxes count) | Dropped. |
| Rejected at IoU >= 0.5 by a reviewer: by hand, as a repeat spot, as a duplicate, or with a reject reason | Dropped, whatever else matches. |
| Rejected at IoU >= 0.5 with no judgement: `reason: low_score`, or a model hint (suppressed, below threshold, verifier find) the save default rejected | The detection takes that box's place (other such boxes there are removed), so `hard_negatives.json` does not call the object a false positive. |
| None of these | Added. |

- Boxes are pending `source: auto`, triaged `review`; existing boxes get no evidence and no class
  suggestion.
- A frame that gains a box goes back to `unreviewed` with a `disagreement` note
  (`re-label by <models>: N new boxes`, first in the queue), loses `overlaps_checked` until a restore
  gives it back (`checked_before_reopen`) and is queued for review.
  **It leaves exports until you save it again**, because exports take reviewed frames only; the summary
  says so.
- Every other frame is not written at all.

No `auto_run` marker is written: it is one slot, and several models run in turn. A rerun detects again,
and the pending boxes keep it from adding anything twice. The report adds `missing_only`, `candidates`
(`added` + `overwritten`), `overwritten`, `dropped_judged`, `skipped_trained` to `reopened`.

### Unreviewed frames too

**Unreviewed frames** (on by default; *Also unreviewed frames it never trained or validated on*; CLI
`--missing-reviewed-only` turns it off): the run also looks at the frames nobody reviewed, skipped,
confirmed empty or sent back (`triage::unreviewed_scope`), leaving out the frames the model trained
**or validated** on (`<run>/data/valid.txt` too: a model's boxes there repeat what it saw).

- There the model is one more labeler, as in a first-pass run with a model (`triage::apply_relabel_at`):
  its boxes join as pending `source: auto` boxes with `labelers: {"<model>": score}`, triaged `review`;
  a box it finds again gets its vote, so agreement and the Review queue's "missed by the camera model"
  cue can use it.
- Nothing reopens and no marker is written there either, so a labelers run's marker stays.
- The reviewed and sent-back frames come first and keep the limit to themselves, exactly as before; the
  unreviewed frames come after them, up to 2,000 (`autolabel::MISSING_UNREVIEWED_LIMIT`; CLI
  `--missing-unreviewed-limit N`), so a large folder never pushes reviewed frames out.
- A rerun takes the same unreviewed frames first (nothing marks them), so raise the cap rather than
  rerunning to reach more. The preview says how many stay out because of it.
- The write checks the model's frames again: a frame it trained or validated on that a reviewer reopened
  while the model ran never takes the unreviewed path.

The summary says how many of each kind it took; the report adds `taken_reviewed`, `taken_unreviewed`,
`unreviewed_frames` and `unreviewed_added`.

## Overlap suggestions

`train overlaps` (the Review tab's *Suggest overlaps...*; `POST /v1/review/suggest-overlaps`) takes a
closer look at the nested and partly overlapping boxes that `Reject stacked duplicates` leaves to a
reviewer, and writes a suggestion for each pair.

**It changes no box, frame status, `reviewed_at` or `overlaps_checked`**: a box changes when you accept a
suggestion on the Review tab. The suggestions are assist-only, because an automatic rule failed a blind
test: 13 of 99 drops removed a real object, while it named the right box on 86 of 99. So it saves
looking, not deciding ([Measured](#measured)).

1. Run *Reject stacked duplicates* first: a stack is no open pair.
2. Click *Suggest overlaps...* on the Review tab, or run `train overlaps`.
3. Open *Auto: overlapping boxes* on the Review tab and answer each suggestion
   ([On the Review tab](#answering-suggestions-on-the-review-tab)).

**Frames:** every label file of the folder under review with an open pair, reviewed frames too.
`bucket`, `scene`, `camera`, `label`, `import` and `limit` narrow it, `status` and `source` do not.
Skipped frames and frames a reviewer checked (`overlaps_checked`) are passed over.

### The check

**The check.** RF-DETR L runs on a crop of the pair's union (20% padding, so a small pair fills the
model's input) at score 0.1, and its detections are matched one-to-one to the two boxes of the same
object (car, truck, bus and van are one object) at IoU >= 0.6 and score >= 0.5, the point the research
picked (`labels/overlaps.rs` holds these once). The other signal is the *witnesses* of a box: the
independent detectors that found it (the serving model and each auto-labeler, counted once, in any
state, at IoU >= 0.7).

| The zoom sees | Witnesses | Suggestion |
|---|---|---|
| Both boxes | Any | Two objects |
| Only X | X has more, or a tie | Drop the other |
| Only X | The other has more | None |
| Neither, or it cannot look | One box has more | Drop the other, marked lower confidence |
| Neither, or it cannot look | A tie | None |

It cannot look at a class outside RF-DETR's COCO label space (raccoon, opossum, ...) or an unreadable
frame. A drop where the best other detection on the dropped box scored 0.3 or more is the case the page
warns about (6 of 17 such drops failed in the blind test).

**Guards.** A drop never takes a drawn box, a box you moved (`orig_bbox`) or one you relabelled; that
pair gets no suggestion. `model_label` alone is not the mark of a relabel: an auto-label run and the
pre-fill set it too when they map a spelling (`motorbike` on a `motorcycle` box), so a label that names
the box's own class does not guard; another class (`truck` on a `car` box) or none of the list does.

### An overlaps run

**A run** is a task of the training queue, like an auto-label run: one job at a time, the training lock,
low priority, pause, and Cancel keeps the finished crops.

- A rerun skips every pair with an answer, `unclear` ones too, so it resumes; `again=1` in the filter
  looks afresh.
- A frame keeps at most 64 suggestions. Without `again=1` a run judges only as many new pairs as its
  list has room for, and the rest wait until a reviewer settles some (the dry run and the job summary
  count them).
- The stages are *selecting pairs*, *setting up the environment* (the training environment, RF-DETR L's
  weights through the pinned download if they are missing), *zoom check*
  (`scripts/autolabel.py --zoom-pairs`) and *writing suggestions*. A failed script keeps what finished
  too.
- The summary counts the files and folders that could not be read; their frames are left out. When the folder
  under review goes during the run, the run fails and names it.
- It needs an NVIDIA GPU or Apple silicon, about 500 MB of VRAM and on Windows about 2.6 GB of memory
  commit (plus 1 GB kept spare, the paging file's growth counted with its 16 GB drive margin), checked
  before the environment's first process when there is a crop to check ([Memory commit check before a
  job](train.md#memory-commit-check-before-a-job-windows)). The dry run and the Review tab's confirmation say first when a
  start now would be refused.
- Cost: about 5 minutes for 3,578 crops on a GTX 1070 Ti
  ([research](../research/autolabel-2026-11.md#overlap-suggestions-blind-test-and-speed)). The reader
  thread cuts the crops beside the decode and the output is flushed once per frame.

**Live reviews.** Each frame is judged again under the label write lock with the file as it stands: a
pair whose box moved or went is passed over, a frame you skipped or checked meanwhile is left alone, and
only a frame that gained a suggestion is written. A frame open on the page when the job writes it
answers its save with the usual "changed since you opened it" conflict.

### Answering suggestions on the Review tab

**On the Review tab**, *Auto: overlapping boxes* (which sets Status to any and Frames to all collected)
lists the frames strongest suggestion first. A frame opens on the box it would drop, marked `drop?` on
the frame and in the list, with its partner marked `keep`, and the decision bar says why.

- `e` accepts: the box is rejected as a duplicate (out of `hard_negatives.json` and the repeats
  history), and a keeper that is a hint a save would reject is accepted, so the object keeps a box.
- On a two-object suggestion `e` keeps both, and the save records `overlaps_checked`.
- To turn a suggestion down, press `r` or do anything else: decide the boxes yourself, or save with both
  kept. `r` only stops showing it on this visit (the next suggestion, or the dataset check's, comes up);
  the file keeps it unanswered and the save sends it unchanged.

The twin rules are `liveSuggestions` / `acceptOverlap` in `assets/review-rules.js` and `live` / `accept`
in `collect/labels/overlaps.rs`.

## Measuring auto-label

`scripts/research/eval_autolabel.py` scores the labelers' proposals against known boxes. Use it before
changing a threshold, a prompt or the question the VLM is asked; it changes no label file. Its own test:
`python scripts/research/eval_autolabel.py --self-test`.

What the measurement found, and what the tiers above rest on (the method and full table are on
[the research page](../research/autolabel-2026-11.md#labelers-proposals-against-known-boxes)):

- A VLM no ranks a box; it does not disprove one: 40% of the boxes at score >= 0.25 it said no to were
  real on public sets. So a VLM no never hides a box.
- One camera does not generalize: score >= 0.25 with a VLM yes hid 3% of the real objects on a fixed
  camera and 25% on public sets. So that rule only marks a box likely; the boxes it leaves out stay
  visible as unlikely unless they score below 0.15.
- Below a score of 0.15 lie 3.6% of the real objects the labelers found on public sets; trucks most often
  (10.7% of the real trucks), so the score hides those boxes and never a `truck`.
- The yes/no question ("Is there a real person in this image? Answer yes or no.") replaced a seven-way
  question that called many real people `plant`.

## Reference

- [`blue-onyx-prism train autolabel`](../reference/cli.md#blue-onyx-prism-train-autolabel) and
  [`blue-onyx-prism train overlaps`](../reference/cli.md#blue-onyx-prism-train-overlaps): every option;
  [Training commands](../reference/cli.md#training-commands) for the others.
- [The config file](../reference/config.md#the-config-file): the rows of `collect.classes`,
  `collect.hidden_classes`, `collect.review_dir`, `training.synonyms` and `allow_large_downloads`.
- [HTTP API routes](../reference/http-api.md#routes): `/train/autolabel/start`, `/v1/autolabel/preview`,
  `/v1/autolabel/models`, `/v1/autolabel/sam3*`, `/v1/review/suggest-overlaps`,
  `/v1/review/restore-reopened`, `/v1/review/class-catalog`.
- [Label file (version 1)](../reference/file-formats.md#label-file-version-1): the fields a run writes
  (`auto_run`, `labelers`, `triage`, `why`, `overlap_suggestions`).
- [Glossary](../reference/glossary.md): *likely*, *flagged*, *hidden box*, *overlap*, *VLM*.

## Measured

On public CCTV and night sets (2026-11), auto boxes scoring 0.25 or more with a VLM yes were 77% real
and boxes under 0.15 were 5.3% real; on one fixed camera, spots learned from 53 frames hid 657 of 1,008
later false boxes and none of 111 real ones; automatic overlap drops removed a real object 13 of 99
times. Method, hardware and tables:
[Auto-label measurements (2026-11)](../research/autolabel-2026-11.md).
A first run with downloads on an Apple M1 (MPS) over 16 imported frames took 10 min 17 s, most of it the
downloads: [Auto-label on an M1 (2026-10)](../research/autolabel-m1-run-2026-10.md).

## Related

- [Training overview](README.md): the steps from collecting frames to a trained model
- [Footage import](import.md): frames from recorded video, with an optional chained auto-label
- [Review](review.md): answering the proposals, spots, the queue and its filters
- [Dataset check](dataset-check.md): fold models that judge your reviewed labels
- [Night and IR](../guides/night-ir.md): the scene rules and `preprocess` modes the night copy uses
