# Dataset check (cross-check)

The dataset check looks for what the labels of your reviewed frames got wrong or left out, and writes
suggestions you answer on the Review tab; it changes no box itself. This page covers the full check, the quick
check with a model you trained, the closer look at loose labels, static spots and the Train area's **Refine**
tab, where you start a check and read its results. It is for anyone who reviews frames before training.

## Quick path

1. Open **Refine** in the Train area (`/train/refine`) ([Refine tab](#refine-tab)).
2. Pick the check on the *Check the dataset* card ([Check the dataset card](#check-the-dataset-card)):
   - *Full check (fold models, about an hour)* for the frames every trained model has already seen;
   - *Quick check with a model you trained (only frames it never saw)* for the frames reviewed since your last
     training run ([Quick check with a model](#quick-check-with-a-model)).
3. Click *Preview*, read what it would check and replace and how long it takes, then *Start*.
4. Follow a Findings link to the Review tab and answer each suggestion ([Answering
   suggestions](#answering-suggestions)).
5. Add the missing boxes at parked cars in bulk ([Accept at a spot](#accept-at-a-spot)), set a size floor
   ([Too small](#too-small)) and see where the data is thin ([Coverage](#coverage)).
6. Before a rerun, answer the open suggestions: a rerun replaces them ([What a rerun
   replaces](#what-a-rerun-replaces)).

## What the check finds

`train refine` compares your labels with an independent model's detections and suggests:

| Suggestion | Findings card name | What it says |
|---|---|---|
| `relabel` | *Other class suggested* | The box is of another class than the one an independent model sees. |
| `add` | *Missing boxes* | An object no box labels. |
| `verify` | *Labels no model found* | A label no model finds. |
| `tighten` | *Loose boxes* | A better-fitting box for a loose label ([closer look](#closer-look-at-loose-labels-tighten)). |

**It changes no box, frame status, config entry, model file, `runs.json` or `benchmark.json`**: it writes
suggestions to `LabelFile.refine` and a report, and a box changes only when a reviewer accepts a suggestion.

Two checks share everything else (selection, judge, writer, report, queue and lock):

- The **full check** exists for the frames every trained model has already seen, which
  `--with-model --missing-only` ([Find missing labels](autolabel.md#find-missing-labels)) cannot check: it
  skips them. It trains throwaway fold models, so every reviewed frame is judged by a model that never saw its
  camera day ([How the check works](#how-the-check-works)).
- The **quick check** is for the frames reviewed since your last training run: it asks that model instead and
  trains nothing ([Quick check with a model](#quick-check-with-a-model)).

A check starts from the Refine tab, the command line or the job queue. It finds some errors, not all: small,
dark or partly hidden objects most often slip past it, and no suggestion left does not make a frame complete.

## Before you start

- **Hardware**: the full check needs an NVIDIA GPU or Apple silicon and the training environment (a download
  over 500 MB needs `--allow-large` or `allow_large_downloads`). The quick check needs no GPU unless the
  closer look runs.
- **Frames**: at least 40 reviewed frames that can be exported, on at least 2 camera days
  (`refine::MIN_FRAMES`; [Which frames a check takes](#which-frames-a-check-takes)). A quick check needs one
  frame its model never saw.
- **Memory (Windows)**: the full check needs the memory commit of a fold's training (8.0 GB, more with a fixed
  `training.workers`, plus 1 GB spare), checked before the first fold. When it is short, the check is refused
  with nothing written, and the preview says so first (*Memory commit check before a job* in [Training a
  model](train.md)).
- **The folder under review** must be available. An unplugged drive refuses the check and the preview
  (`folder_missing`) with the Review page's message, never as an empty dataset.
- **One check at a time**: a check already queued or running refuses a start (409).

## Refine tab

The Train area's Refine tab (`/train/refine`, between Review and Dataset) starts the dataset check from the
web UI and shows its results; the check itself is the one this page describes and changes no box. Its cards,
top to bottom: *Check the dataset*, Findings, Static objects, Too small, Coverage. The tab has no card for
tighter boxes yet.

### Check the dataset card

**Check the dataset** is the card that starts a check:

1. Choose *How to check* (`check_mode`):
   - *Full check (fold models, about an hour)*, the default;
   - *Quick check with a model you trained (only frames it never saw)* ([Quick check with a
     model](#quick-check-with-a-model)).
2. For a quick check, choose the *Model*. The select lists the configured models with a training record whose
   model file, run folder and lists are there (`GET /v1/refine` `capability.models`:
   `{name, run, recipe, imgsz, enabled}`, newest first). `capability.unusable` names the ones with a record it
   cannot use, with why, and the note under the select says so.
3. For a full check, set folds (2 to 8) and epochs (1 to 50). In quick mode folds and epochs are hidden and
   not sent.
4. Optionally set a scene and a camera filter, and the GPU when there are several.
5. Leave *Propose better boxes for loose labels* ticked to run the [closer
   look](#closer-look-at-loose-labels-tighten). It is ticked when RF-DETR L's weights are downloaded
   (`GET /v1/refine` `capability.tighten_default`); the page sends it as `tighten` with the preview
   (`tighten=1|0`) and the start (`"tighten": true|false`).
6. Tick *Allow downloads over 500 MB* when the training environment or weights still need a large download.
7. Click *Preview*: it is `train refine --dry-run` (`GET /v1/refine/preview`). It shows the frames, what the
   export leaves out, camera days, each fold's size, the model, a rough time, warnings, or why a start would
   be refused. In quick mode it names the model, its run and the frames it skips, and counts how many reviewed
   frames the model never saw (a walk of the label files). When the memory commit check would refuse a start
   now, the answer holds `memory` `{refusal, override_label}` and the card shows the *Start anyway* box, which
   sends `"ignore_memory_check": true`.
8. Click *Start* (`POST /v1/refine/check`). It plans the check, gives it the running service's runtimes for
   the fold models' predictions (no second OpenVINO / ONNX Runtime instance) and queues it on the
   one-at-a-time queue.

While it runs, the card shows the check's progress row (step, percent, time left, Pause / Resume / Cancel).
The Jobs tab's live list links to it as `/train/refine#job-<id>`, and its history row has the same controls.

*Start* refuses, in the check's own words, when:

- too few reviewed frames can be checked;
- the folder under review is unplugged (503, `folder_missing`);
- a large download is not allowed;
- there is no GPU to train on (full check);
- a check is already queued or running (409);
- the start would replace open suggestions: it asks first (409 `needs_confirm`, the inline
  *Start and replace N open suggestions* button; [What a rerun replaces](#what-a-rerun-replaces)).

Details of the form:

- In quick mode, `model` is sent (`?model=` on the preview, `"model"` in the start; with folds or epochs it is
  a 400). *Start* needs a model but no GPU (`capability.can_check` is the full check's).
- `runs.json` and each record are read once per answer, and the model list is kept 5 s while the config
  revision and the records' size and time are the same; no file is hashed for it.
- When a reload of the list leaves the chosen model out, the select moves, and the preview and the replace
  question go with it.

### Findings

The open suggestions per kind, in the Review tab's order (*Other class suggested* = `relabel`, *Missing boxes*
= `add`, *Labels no model found* = `verify`, *Loose boxes* = `tighten`; `GET /v1/refine` `open`), each with a
link to the Review tab (`/train/review?auto=refine&refine_kind=<kind>`).

- The counts are taken over the label files of the folder under review (`refine::live`: answered and stale
  ones are not counted). They are kept 60 s and dropped when a check starts or ends, so a Review save shows
  within the minute: the card says *Counts refresh within a minute*.
- Label files and folders that could not be read are counted in `open.unreadable`, and the card says
  *2 files or folders could not be read, so the counts here may be too low.* The Static objects card and the
  table under [Where the data is thin](#where-the-data-is-thin) say the same of their own walks
  (`RefineFloor.unreadLine`).
- `GET /v1/refine` answers both last reports, `report` (the full check's `report.json`) and `quick_report`
  (`report-quick.json`), each with its own problem (`report_problem`, `quick_report_problem`). The card shows
  the newer one (`RefineFloor.reports`):
  - its date and folds done of folds; for a quick check: *quick check with <model> (training run <id>). N
    frames it never saw checked; M frames it trained on and V it validated on skipped*
    (`RefineFloor.lastLine`);
  - `cancelled` and its warnings;
  - *Loose labels counted: N, M with a proposed box* (`loose`, `found.tighten`;
    *N (no closer look in this check)* without one);
  - *Last full check: <date>* / *Last quick check: <date>* when the other mode's report exists
    (`RefineFloor.otherLine`).
- Under any report a muted line says
  *The check finds some errors, not all: small, dark or partly hidden objects most often slip past it.*
  (`RefineFloor.missesLine`). The Review card says the same once the last suggestion of a frame is answered:
  no suggestion left does not make a frame complete.
- Without a report the card says no check has run; a damaged or newer-format report is shown as a problem,
  never as an error page.
- The recall tables (Coverage and Too small cards) use the full check's report when there is one, else the
  quick check's (its recall reads *over the N frames <model> never saw*).

### Static objects

Between Findings and Coverage (`server/refine/spots.rs`): the [static spots](#static-spots) of the reviewed
frames of the folder under review (`statics::overview`), the busiest 200 first (most missing boxes, then most
frames). The list is kept 60 s and dropped when a check starts or ends and after a bulk accept.

Per spot the card shows:

- the camera and what (the label);
- the place: the newest frame labelled there (`/v1/dataset/image`), cropped around the box, with the box drawn
  over it by the page;
- frames labelled there and days;
- *Missing here*: the dataset check's live `add` suggestions that lie at the spot now
  (`statics::Table::spot_of_add`: the suggestion's box and class against the card's spots, as
  `statics::spot_at` places a label).

The `spot` id a check stored on a suggestion is that check's evidence only: the check made its spots from its
own selection (maybe scene filtered) and the labels as they were then, so its ids can differ from the card's
(the 2% rounding, a `~2` suffix). An `add` with another id at this place counts here; one with this id that
lies elsewhere does not.

Actions: *Review* (`/train/review?auto=refine&refine_kind=add&camera=<camera>`) and, with missing boxes,
*Accept the N at this spot...*.

#### Accept at a spot

**Accept at a spot** adds every live `add` suggestion at one spot in one step.

1. Click *Accept the N at this spot...*. The card asks first, inline: the dry run's numbers, "about 1 in 10
   such suggestions is wrong", then *Add them* / *Cancel*. When frames confirmed empty hold one, it says
   *N frames confirmed empty are left for one-by-one review*.
2. Click *Add them*. After the write the card lists up to 10 frames spread over the days under *Check these*,
   each opening that frame in Review (`/train/review?status=any&source=all&camera=<camera>&frame=<rel>`).
3. Open those frames and check them.

What it does (`POST /v1/refine/accept-spot` `{spot, min_score?, dry_run?, limit?}`, 4 KiB, unknown fields
refused):

- It takes every live `add` suggestion lying at that spot (by geometry, as *Missing here*) scoring `min_score`
  (default 0.5, 0..=1) or more on the reviewed frames.
- Each goes through `labels::update` + `refine::accept` (never around it): it replaces unjudged rejects,
  refuses a stale suggestion and keeps the frame reviewed. The new box is `source: auto`, accepted,
  `reason: "refine"`; nothing else in the file changes.
- A frame a reviewer confirmed empty gets nothing in bulk: `accept` would end its "empty", and about 1 in 10
  such suggestions is wrong. It is counted in `left_empty` and left for one-by-one review, where a reviewer
  looks at it.
- At most `limit` frames (default and maximum 500) are written per call; a rerun takes the rest.
- `dry_run` runs the same code on the files as read and writes nothing, so on an unchanged folder its
  `accepted` and `frames` are what the apply does, and a second apply accepts 0.

The answer:

```text
{success, dry_run, spot, min_score, accepted, frames, eligible, below_score, left_empty, stale, failed, failed_count, sample, message}
```


| Field | Meaning |
|---|---|
| `below_score` | Live adds at the spot under `min_score` (or no longer fitting once the others were added), left for one-by-one review. |
| `left_empty` | Frames confirmed empty with a live add at the spot (the dry run counts them the same). |
| `eligible` | Frames with something to add, also past the limit. |
| `stale` | Frames that changed between the look and the write (passed over). |
| `failed` | The first 20 `<frame>: <why>`. |

A spot id the reviewed frames do not make is 404 (a label change can move or drop a spot: reload the card), an
unplugged folder 503 `folder_missing`, a bad field 400.

#### Training cap

**Training cap**: the current `training.static_cap` (0 = off, 0..=100000) in a number field with *Save*
(`POST /v1/refine/static-cap` `{cap}`, through the config's one writer like the other settings routes). It
applies to the next training run; the pre-flight on the Train tab shows what it leaves out (its "Left out of
training" list carries the static-cap line, once). The cap itself is described in [Export](export.md).

### Too small

Between Static objects and Coverage (`server/refine/floor.rs`): the size floor (`collect.size_floor`
`{px, input}`: a box whose short side at the model input is under `px` pixels is too small; default off) and
the ignore mode (`training.ignore`).

Objects below about one patch of the model's input cannot be learned, so with a floor an export writes them as
ignore regions (out of the YOLO labels; X-AnyLabeling keeps them as boxes; accepted and added labels are never
rewritten), and a detection on one counts neither for nor against a model on held-out frames. The one rule
here that writes only hides *pending proposals* under the floor on unreviewed frames, and those can be
restored.

The card shows, top to bottom:

1. The **recall by size** of the full check's report, else of the quick check's (`recall_by_size` and its
   input size). It lives here, not on Coverage, which points to it; a quick check never replaces the full
   check's table. With it, how it was measured: "Measured with fold models trained on every label; the check
   treated labels under N px at <input> as ignore regions (counted in this table only)." (or "no size floor
   was set."); a quick check's says "Measured by <model> on N frames it never saw, at its own input of <px> px
   ...". A report of an earlier check says its fold models may have trained under the floor then saved.
2. The **floor form**: `px` (1..=64) and `input` (64..=4096), prefilled with the saved floor or, when off, the
   suggestion (10 px at the input size of the report the recall table shows, else the newest finished training
   run's, else 384).
   - *Preview* asks `GET /v1/refine/floor?px=&input=` for the form's values and shows, per class, the boxes,
     those under the floor and what is left, with a sentence where a floor leaves a class nothing ("every
     motorcycle label would be left out: the model cannot learn the class from these frames") or under 50
     labels. A class the floor does not touch is never flagged.
   - *Save* and *Turn off* (shown when one is saved) post `POST /v1/refine/size-floor`. Next to them: "Applies
     to the next export. Held-out scores from before and after a change do not compare, because the held-out
     labels change."
3. With a floor saved and pending proposals under it, *Hide N pending proposals under the floor...*: the rule
   `POST /v1/refine/resolve-small`, asked inline like the static spots (a dry run, "Hide N pending auto-label
   proposals on M unreviewed frames as under the floor. They are set aside unseen like the auto-labelers'
   hidden boxes: no label, no negative, not counted as your decisions. i on the Review tab shows them, and
   they can be restored here if the floor goes down or off.", then the write).
4. With hidden proposals the saved floor (or none, when off) no longer covers,
   *Restore N proposals the floor no longer covers...*: the same route with `restore: true`, asked the same
   way ("Restore N hidden proposals on M unreviewed frames that the size floor no longer covers: they become
   pending again, for you to decide on the Review tab.").
5. The **ignore mode**: *Keep the frame, train the object as background* (default) or
   *Leave the frame out of training*, with *Save* (`POST /v1/refine/ignore-mode`); see Ignore regions in
   [Export](export.md). The Train tab's pre-flight shows its effect: frames trained with an unlabelled object
   (`ignore_kept`, per class), frames left out for nothing but ignore regions (`ignore_only`) or because their
   camera day validates (`ignore_valid_day`), or, in `drop-frame`, every frame with a region
   (`ignore_frames`), and the size floor regions given back at the run's input (`floor_restored`).

**Too small routes** (admin, HTTPS, same-site; POSTs take 4 KiB JSON, unknown fields refused):

- `GET /v1/refine/floor[?px=&input=]` answers:

  ```text
  {success, folder_missing, message?, saved: {px,input}|null, shown: {px,input}|null,
   suggested: {px, input, from: "last_check"|"last_run"|"default"},
   bounds: {px_min, px_max, input_min, input_max},
   counts: {frames, frames_with, frames_only, per_class: [{class, boxes, under, left}], warnings}|null,
   pending: {boxes, frames}, restorable: {boxes, frames}, ignore_mode}
  ```

  - `shown` is the query's floor, else the saved one (no query); both `px` and `input` or neither, checked
    like a saved floor (400).
  - `counts` (`export::floor_counts` over the reviewed frames) and `pending` (the rule's dry run for the shown
    floor) are null / zero with no floor shown; `restorable` is the restore's dry run with the **saved** floor
    (every size floor dismissal when the floor is off).
  - Off the async workers; kept 60 s per folder, class list, shown and saved floor (at most 8), dropped by a
    floor save and by the rule's apply.
- `POST /v1/refine/size-floor` `{px, input}` or `{off: true}` answers `{success, message, size_floor}` (null
  when off); 400 out of bounds or for both / neither.
- `POST /v1/refine/ignore-mode` `{mode: "background" | "drop-frame"}` answers `{success, message, mode}`.
- `POST /v1/refine/resolve-small` `{dry_run?, limit?, restore?}` (`limit` 1..=500, default 500):
  - It runs `bulk::bulk_resolve_small` with the **saved** floor (400 when none is saved; 503 `folder_missing`)
    over the unreviewed frames of the folder under review (the queue and the index files).
  - Pending model and auto-labeler boxes under the floor are dismissed (`state: rejected`,
    `reason: size_floor`, no `reject_reason`), exactly like the labelers' `auto_dismissed` boxes: no ignore
    region, no hard negative, not in the repeats history, no reviewer's decision, hidden on the Review tab
    until `i` (`auto=dismissed` finds them), and a frame holding one is never bulk-accepted (`auto=accept`) or
    repeat-only.
  - Human, moved, unsure and audit boxes, a model's box changed to another class, reviewed and skipped frames
    are never touched, and a frame keeps its status.
  - With `restore: true` (no saved floor needed) it runs `bulk::bulk_restore_small`: the size floor dismissals
    on unreviewed frames that the saved floor no longer covers (all of them when it is off) go back to
    pending, their reason gone. A reviewed frame keeps its dismissals (it holds no pending box).
  - Answer `{success, dry_run, restore, boxes, frames, eligible, failed, failed_count, message}`: a dry run's
    `boxes` and `frames` cover every eligible frame, so on an unchanged folder they are what an apply with a
    large enough limit does, and a second apply finds 0.

How the floor reaches other places:

- **Later labelers runs.** A later labelers run that finds a hidden proposal again brings it back only when
  the floor in force does not cover what it found (`triage::undismiss_found` with the frame's size; a find
  still under the floor stays hidden, covered by the dismissal). A `--missing-only` run on a reviewed frame
  overwrites it in place like any unjudged reject.
- **Retention** treats a hidden proposal like the other dismissals: an unreviewed frame with nothing but
  dismissals and no reviewer's decision can be pruned.
- On the **Review tab** a box under the saved floor shows a *too small* chip in the box list and on its tag
  and, when selected, "Under the size floor (N px at <input>): left out of the labels at export."
  - It is computed live in the page (`ReviewRules.floorNote` on `underFloor`, from the frame's size, so a
    resize or a box being drawn follows), from `size_floor` in the labels answer
    (`GET|POST /v1/review/labels`, null = off: no chip), read with every frame.
  - A rejected or unsure box (already an ignore region) shows none.
  - It changes no box and saves nothing, and it speaks of the saved floor: an export made before it was saved
    (or with another) still holds the box as a label until exported again (the training pre-flight names such
    exports).
  - A hidden proposal reads "hidden: under the size floor".
- **Not updated by a floor change until the next check**: the dataset check's suggestions (`refine::live`
  knows no frame size, so one made before a floor was set stays until a check replaces it).
- **Static objects and the cap can differ.** The Static objects card counts boxes under the floor in its
  spots, while the training static cap (on the export's YOLO boxes) does not; and an export's "parked only"
  frames are judged on the boxes left after the floor (a parked car with a tiny accepted person beside it is
  parked only there).

### Coverage

The recall per camera, scene and class of the full check's report, else of the quick check's, each with its
95% interval (the per-size table is on the Too small card).

#### Where the data is thin

A second table on the card, **Where the data is thin** (`server/refine/coverage.rs`,
`GET /v1/refine/coverage`), has one row per camera x scene of the review folder (sorted by camera, then day,
night, ir):

| Column | What it counts |
|---|---|
| Reviewed frames | Reviewed frames of the row. |
| Person boxes | Accepted labels of reviewed frames (ignore regions and unwanted classes not counted). |
| Vehicle boxes | The same, over car, truck, bus, van, motorcycle, bicycle. |
| Empty frames | Reviewed, no training box and no ignore region, ticked "empty" or not: the training plan's negatives; an unsure or too-small object is no negative. The cell reads `14 (3 confirmed)`, just the number when none were ticked. |
| Person and vehicle recall | With the 95% interval, from the full check's report, else the quick check's (`-` when the report has no such row). Vehicles are the sums of boxes and found over the vehicle classes, the interval recomputed with `report::wilson`. A quick check's report says the recall covers only the frames its model never saw, in the recall table's own words. |
| *Unreviewed with a person* | Unreviewed frames holding a person (below). |
| What to do | A short advice (below). |

*Unreviewed with a person* is counted by the Review queue itself: `queue::build` with
`status=unreviewed&source=all&label=person` (one build for every row, grouped by the scene and camera the
queue filters on). So it holds exactly the frames its link
`/train/review?status=unreviewed&source=all&scene=<scene>&camera=<camera>&label=person` opens, frames of the
review queue and the index files nobody opened yet among them (no label file: the sidecar's predictions say
person). An unreviewed frame whose sidecar does not read is in no row, only in `unreadable`; a reviewed one is
in its row all the same (a test builds the queue per row and compares, frames without a label file included).
That build reads every candidate's sidecar (synthetic frames of `tests/it/review_walk.rs`, warm: 1.65 s at
50,000 frames on an M1, release build, [PRODUCTION_REVIEW](../history/PRODUCTION_REVIEW.md); on Windows, debug
build, 20,000 frames: 3.4 s, against 2.0 s for the label-file walk the table made alone before), kept with the
table's other counts. The counts can be up to a minute old after a Review save (the card says so).

The advice (`RefineFloor.coverageAdvice`, node-tested; each reason is a named constant):

| When | Advice | Why |
|---|---|---|
| Fewer than `MIN_PERSON_BOXES` 20 person boxes | *Few persons: review the N unreviewed frames with a person proposal* when N > 0, else *Few persons: collect more here* | Below 20 the class is a handful of boxes there. |
| Reviewed frames but no empty one (`empty` = 0) | *No empty frames: review some frames with nothing in them* | |
| The same, and at least `VEHICLE_FRAME_SHARE` 0.9 of the row's reviewed frames hold a vehicle box (`vehicle_frames`) | Instead: a parked vehicle is in about every frame: *about every frame here shows a vehicle, so false alerts on empty frames cannot be measured on this camera* | Counted in frames, never boxes, so 2 of 10 frames with 5 cars each is the ordinary advice. |
| At least `MIN_RECALL_BOXES` 20 person boxes in the check's recall and its interval's upper bound under `MISSED_RECALL_HIGH` 0.7 | *Persons are missed here: check the labels and collect more* | Under 20 boxes the interval is too wide to blame the labels; an upper bound under 70% is a miss, not chance. |

The route answers:

```text
{success, folder_missing, message?,
 rows: [{camera, scene, reviewed, persons, vehicles, vehicle_frames, empty, empty_confirmed,
         unreviewed_person_frames, person: {boxes, found, recall, low, high}|null, vehicle: {...}|null}],
 totals: {rows, reviewed, persons, vehicles, vehicle_frames, empty, empty_confirmed, unreviewed_person_frames},
 unreadable}
```

`unreadable` is the larger of what its two walks could not read, since both meet the same label files and
folders. The card says *At least N files or folders could not be read, so the counts here may be too low.*

It makes one walk over the label files (`queue::labelled_map_checked`, status any) and one build of the Review
queue, in `server::blocking`, kept 60 s per folder and class list (at most 4 kept), dropped when a check
starts or ends and by the Static objects and Too small cards' writes; the report's recall is joined on every
request.

### What the page loads

- `GET /v1/refine` carries all of it for the page (`review_folder`, `folder_missing`, `report`,
  `report_problem`, `quick_report`, `quick_report_problem`, `open`, `job`, `last`, `capability`, `limits`).
- `GET /v1/refine/spots` answers the Static objects card:

  ```text
  {success, folder_missing, message?,
   spots: [{id, camera, object, label, bbox, frames, days, stay_days, scenes, by_day, labelled, open_adds,
            crop, sample, sample_size}],
   truncated, totals: {spots, labelled_boxes, open_adds}, unreadable,
   static_cap, static_cap_default, static_cap_max}
  ```

  (`bbox` and `crop` normalised; `sample` is the newest labelled frame's rel path, `sample_size` its pixels).

## From the command line

```sh
blue-onyx-prism train refine [--dry-run] [--folds 4] [--epochs 8] [--frames "scene=ir,camera=patio"] \
    [--gpu cuda:N] [--allow-large] [--tighten | --no-tighten] [--verbose]
```

- `--folds` is 2 to 8 and `--epochs` 1 to 50 (defaults 4 and 8).
- `--frames` takes `scene=<day|night|ir>` and `camera=<name>` pairs, comma-separated; a key may repeat.
- `--dry-run` runs the preview: frames, what the export leaves out and why, camera days, each fold's size, the
  model, whether loose labels get the closer look, and a rough time (shown only when a GPU can train). It
  needs no GPU or download, writes nothing, and prints `refused:` with the reason when the check would not
  run.
- `--tighten` / `--no-tighten`: the [closer look at loose labels](#closer-look-at-loose-labels-tighten); by
  default it runs when RF-DETR L's weights are downloaded.

`train refine` is an explicit command and asks nothing before it replaces open suggestions, but prints the
same warnings as the preview before it starts. The quick check's form is in [Quick check with a
model](#quick-check-with-a-model); every option is in
[`blue-onyx-prism train refine`](../reference/cli.md#blue-onyx-prism-train-refine).

## Which frames a check takes

**Frames and recipe.** A check takes every reviewed frame of the folder under review that can be exported.

- Reviewed frames with pending boxes or labels off the class list are left out and counted.
- `--frames` (or the card's filters) narrows it by `scene=` and `camera=`, and then narrows the fold models'
  training too.
- At least 40 such frames on at least 2 camera days are needed. K, the number of folds, is lowered to the
  number of camera days when there are fewer (a warning says so).
- The preview and the report warn when a fold's model trains on under 90% of the frames the fold holds out
  (one camera day dominates the check: its fold model learns from less than it is asked about; two even folds
  that differ by a frame are no warning).
- They also warn when a fold model trains on fewer than 50 boxes of a class the selection has 50 of (that
  fold's labels of it get no `verify`).
- A folder under review that is not available (an unplugged drive) refuses the check and the preview
  (`folder_missing`) with the Review page's message, never as an empty dataset. The report is never written
  into a folder that is gone: writing it creates only `refine/`.

The fold models use the newest finished training run's model, input size, batch and multi-scale choice, else
RF-DETR nano at the GPU's suggested batch (when `runs.json` cannot be read, the preview says so); `--epochs`
epochs, early stopping off (every epoch runs, the best raw epoch is exported), the default learning rate, no
augmentation.

## Answering suggestions

### Finding them on the Review tab

**Finding them on the Review tab.** Follow a Findings link, or ask the queue yourself:

- `GET /v1/review/next?auto=refine` lists the frames with a live suggestion, of any review status (they are
  mostly reviewed frames, so add `status=any&source=all`), strongest first by the frame's strongest suggestion
  (item fields `refine_strength` and `refine_open`, the number of live suggestions; the order is in [Overlap
  and refine orders](review.md#overlap-and-refine-orders)).
- `refine_kind=add|tighten|relabel|verify` (only with `auto=refine`) narrows the filter, the order and the
  count to one kind.
- A frame without a label file is never listed, a skipped one neither.
- Classes are spelled and filtered through `collect.classes` and `collect.hidden_classes`, as the page shows
  them.
- A big folder answers `auto=refine` from the review index like the other filters.

`GET /v1/review/labels` answers `refine_live` beside `overlap_live`: the live suggestions, each
`{index, kind, target, target_label, bbox, label, score, why, spot, run, target_box, replaces}` (`index` into
`labels.refine`, `target_box` and `replaces` into `labels.boxes`). The page answers them in
`assets/review-rules.js` (`liveRefine`, `acceptRefine`, `dismissRefine`, twins of `refine::live`, `accept` and
`dismiss`, compared in `tests/it/js_rules.rs`) and saves the file as usual: an answer is a change to the file
a save checks (`refine::check`) and keeps; a check that wrote the frame meanwhile makes the save a 409 like
any other write.

On the Review tab a `tighten` is *the tighter box* when the proposal lies (95% or more of it) inside the
label, else *the better-fitting box* (larger or shifted; `ReviewRules.tightenWord`); the answers stay accept /
*Keep my box*.

### What an answer does

**What a reviewer's answer does** (`refine::accept`, `refine::dismiss`; stale suggestions change nothing):

| Suggestion | Accept | Dismiss |
|---|---|---|
| `add` | A new accepted box (`source: auto`, `reason: refine`, the suggestion's class and score) takes the place of the closest unjudged reject of its object at IoU 0.5 or more and removes the other such rejects, so `hard_negatives.json` does not call the real object a false positive (an unjudged reject is `low_score`, auto-dismissed, or a model hint the save default rejected; a reject with a reason, a spot edit or a duplicate is judged and blocks the `add`). The frame is no longer confirmed empty, and `overlaps_checked` ends if the new box is in a stack or an open pair. The suggestion goes. | Answered `dismissed`. |
| `relabel` | The box takes the class, the old label stays in `model_label`; `overlaps_checked` ends if the box is now in a stack or an open pair. The suggestion goes. | Answered `dismissed`. |
| `tighten` | `orig_bbox` keeps the old box, `bbox` becomes the proposal; `overlaps_checked` ends if the box is now in a stack or an open pair. The suggestion goes. | Answered `dismissed`. |
| `verify` | Answered `kept`; the label stays. | Answered `dismissed`. |

- A dismissal changes no box.
- Answers are remembered: a rerun does not ask the same question again.
- A suggestion names its box by `target` and `target_label`, so two boxes of different objects drawn at the
  same place each get their own.

Your own edits end a suggestion without an answer (`refine::live`, computed when the file is read):

- A `relabel`, `tighten` or `verify` is stale once its box is rejected (also as too small), marked unsure
  (`t`), deleted, moved (`tighten`, `verify`) or given another class (`relabel`; another spelling of its class,
  `motorbike` that became `motorcycle`, is none).
- An unsure or too-small box is an ignore region, which the judge never judges either; taking the unsure mark
  back makes an unanswered suggestion about it live again.
- An `add` is stale once a box of its object or an ignore box covers it, or a judged reject of its object lies
  on it.

### Fitting an accepted missing box

**Fitting an accepted missing box.**

1. *Accept: add this box* (`e`) adds the box and keeps it selected and in view; the next suggestion waits.
2. Drag the box or its edges (handles on a touch screen) to fit the object.
3. *Accept box* (`e` again) brings the next suggestion (after the last: *s saves*).

Meanwhile `r` does nothing, `z` undoes the moves one by one and then the accept itself (the suggestion is
back), and rejecting the box ends the step. Only adds work this way; a tighter box, a relabel or a kept label
moves on at once. The page marks the box `_adjusting` (`ReviewRules.adjustingBox` / `endAdjust`, page-only,
never saved; `tests/it/js_review_refine.rs`).

## What a rerun replaces

**What a rerun replaces.** On every frame it checks, a check replaces the unanswered `add`, `verify` and
`relabel` suggestions with what its own fold models find: a suggestion they do not find again is gone, even
when an earlier, stronger check made it. It keeps:

- answered suggestions (kept or dismissed);
- an unanswered `tighten`, unless the check's closer look answered its label (then it is replaced by what that
  look supports, or goes when it supports nothing); a check without the look, `--no-tighten`, never touches
  one;
- frames outside the check (another scene or camera of `--frames`, frames left out): they are not touched;
- every box: no box changes.

So a short check after a good one costs findings: on one dataset a check of 4 folds x 8 epochs left 139 open
suggestions, and two checks of 2 folds x 1 epoch, whose fold models found almost nothing, cut them to 88.

What the preview says before a start:

- It counts what a start would replace (`open_suggestions`, `open_frames`: unanswered, of those three kinds
  and live as the Review tab shows them, on the selected frames). With the closer look it also counts
  `open_tightens`, the live open `tighten` there (a bound, since the look replaces only those of the labels it
  answers), and `open_frames` then counts the frames holding either.
- It warns *this check replaces the N open suggestions on M frames ...* (with the look:
  *... and up to K open proposed boxes for loose labels ...*).
- It warns when the fold models are short, under half the family's recommended minimum epochs
  (`recipe::recommended(..).min_epochs`, 10 for every family, so 1 to 4 epochs; `refine::weak_epochs`), since
  fold models of 1 epoch found no missing box where 8 epochs found 123.

On the Refine tab a start over open suggestions (with the look, open `tighten` count too) is refused with a
409 and the card asks inline. The answer:

```text
{success: false, needs_confirm: true, open_suggestions, open_tightens, open_frames, folder_missing: false, message}
```

The card's question:

- *Start and replace N open suggestions* (*up to N* when open `tighten` are among them) posts again with
  `replace_open: true`;
- *Keep them* starts nothing.

Answer them on the Review tab first, or confirm to recompute them. `train refine` asks nothing but prints the
same warnings before it starts.

## Quick check with a model

The full check trains throwaway fold models so that every reviewed frame is judged by a model that never saw
its camera day: about 70 minutes of GPU for 851 frames. After you review a few hundred new frames, the custom
model you already trained has never seen those either. `train refine --with-model <name>` (the Refine tab's
*Quick check with a model you trained*) judges them with that model instead: **no training**, seconds to
minutes, and no GPU unless the closer look runs (the model runs on its own configured device, an integrated
GPU or the CPU included). It is the same check otherwise (`refine/quick.rs`): the same selection, judge,
writer, report, queue, lock and promise of changing nothing but `LabelFile.refine` and the report.

```sh
blue-onyx-prism train refine --with-model <name> [--dry-run] [--frames "scene=ir,camera=patio"] \
    [--gpu cuda:N] [--allow-large] [--tighten | --no-tighten] [--verbose]
```

`--with-model` conflicts with `--folds` and `--epochs` (it trains nothing).

### Which frames

**Which frames.** The reviewed frames of the selection (the same `--frames` scene and camera filter) minus
every frame the model trained or validated on.

1. The model's `<stem>.provenance.json` (beside its model file) names its training run.
2. The run folder is that run's `run_dir` in `runs.json` of the training folder, else
   `<training dir>/<run id>`.
3. Its `data/train.txt` lists what it trained on and `data/valid.txt` what it validated on. A validation frame
   chose the checkpoint, so it is not unseen.
4. Its held-out frames (`data/heldout/`) and frames reviewed since are unseen and are checked.

A frame counts as seen when either holds (the strictest reading available wins: a frame matched either way is
skipped):

- a listed image's name is the frame's flat name as the dataset spells it, with each `s<N>-` source prefix the
  lists use, and the dataset's 120-byte cut included: the stem-only cut of datasets written now and the
  whole-name cut of runs prepared before it, so a name the cut made ambiguous leaves out every frame it may
  be;
- for runs that record their image sources (`image_sources.json`, newer runs), the source's file name is the
  frame's flat name (exact whatever the dataset named the image).

### Refused, never guessed

**Refused, never guessed.** A model judging frames it trained on finds every label "right", so the check
refuses with what is missing for:

- a model without a training record (a stock, catalog or downloaded model: what it trained on is unknown);
- a record that does not read or names no run;
- a model file that is missing (also listed under `capability.unusable`);
- a run folder that is gone;
- lists that do not read;
- a source record that does not name a listed image;
- lists that name **no reviewed frame of the folder at all** (the frame filter aside) although they are not
  empty: the run trained on another folder or on renamed copies (a dataset folder made by hand or by another
  tool), so every frame it saw would pass for new
  (*none of the N images <model> trained or validated on is a reviewed frame of <folder>*). A model that truly
  never saw a frame of this folder is refused the same way: that is the safe side, and the full check covers
  it;
- another model file: at preview and plan time (never for the models list of `GET /v1/refine`) the model
  file's SHA-256 is compared with the record's `onnx_sha256`, and another file refuses (*<file> is not the
  file training run <id> produced (replaced since?): the frames it trained on are unknown*);
- a selection with no frame it never saw (`quick::MIN_UNSEEN_FRAMES` is 1: unlike the fold check's 40, which
  its models need to learn from, a trained model can judge any frame it never saw; the preview says how few
  that is).

Warnings instead of refusals:

- Listed images whose names are not this program's frame names (after the `s<N>-` prefix) are a warning with
  the count (`Seen::odd_names`): if any is a copy of a frame of this folder, the check judges that frame as
  never seen. A name the 120-byte cut shortened, an image whose recorded source is a frame name and the run's
  public sets, by their `dataset.json` sources, are not counted.
- A record without a hash, or an entry that names no `.onnx` (the hash is of the ONNX), is a warning that the
  file could not be checked.

### What differs from a fold

**What differs from a fold.**

- The model runs through the same predictor (`FoldPredictor` / `LocalPredictor`, the benchmark's per-image
  pipeline) with **its own configured entry**: its family, class file and device, but no confidence threshold
  of its own (per device or not) and no object filter (`quick::predict_entry`). So it answers from 0.15 like a
  fold model (its own 0.5 would turn every faint find into a `verify`).
- The judge's input size is the model's (its recipe's `imgsz`).
- The `verify` guard (`MIN_CLASS_BOXES`, 50) counts what that model's run trained on (`dataset.json`
  `stats.train_boxes`, mapped through the class list); without that file no label gets a `verify`.
- A wanted class the model does not have (`collect.classes` it lacks, `classes_missing`; e.g. a model trained
  on 7 of 14 classes):
  - gets no `verify` (its silence on such a label is no miss) and no `relabel` (its detections of another
    class cannot say the label is wrong), and is not in the recall;
  - such a label covers a detection of any class at IoU 0.5 or more (`judge::UNKNOWN_CLASS_COVER_IOU`: a model
    names an object it cannot name by another class, so no `add` on top of the label; a smaller object inside
    or beside it, such as a person in front of a labelled truck, is another object and still gets its `add`).
- Its detections of classes off the list are not used, as a fold model's.
- Every `why` names the model
  (*custom-rf-detr-nano-3 (never trained on this frame) found a person here, score 0.82*), never "a model that
  never saw this camera-day".
- The static spots come from every reviewed frame of the selection, the ones it trained on included: the spots
  are the reviewer's labels, which the model's training does not concern.
- The size floor applies as configured.
- **Only the frames it checks are written**: the frames it trained or validated on are never passed to the
  writer, so their suggestions, open or answered, stay exactly as they are. The replace count and question
  (`open_to_replace`, the preview, the 409 of `POST /v1/refine/check`) cover only the frames it checks.
- The closer look runs on its loose candidates after the pass, when on. It needs a GPU: asked for without one,
  the check is refused; on by default without one, it is off with a warning.

### What it cannot tell you

**What it cannot tell you.**

- A frame it never saw may be of a camera day it trained or validated on (static cameras: near copies of what
  it learned), so it finds those labels more easily than a fold model blind to the whole day; the preview and
  the report warn with the count (`same_day`).
- It is one model at its own input size, not short models of the recipe, so its recall measures that model on
  new frames.
- Its `verify` and `relabel` come from a model that learned from your labels, mistakes included.

Use the full check for the frames every model has seen; the quick check is for what was reviewed since.

### The quick check's run

**The run.** Steps:

1. *selecting the reviewed frames* (the model's frames read again: a run folder gone since the start fails
   it);
2. *checking with <model>* (the pass, then the judge and the writes);
3. the closer look, when on;
4. *writing the report*.

It takes the training lock after the selection, as a fold check. A Cancel during the pass writes nothing (a
plain cancel); a failed pass fails the check with nothing written; a Cancel during the closer look keeps what
the pass wrote. When the folder under review goes during the pass, the check fails and names it; suggestions
already written stay. Pause holds the closer look's helper only. The title is
*quick refine check with <model> (N frames it never saw, <filter>)*.

### The quick check's report

**The report** is `refine/report-quick.json`, the quick check's own (a full check's `report.json` stays, with
its whole-folder recall and the recall by size a floor is chosen from), with `mode: model`, `model` and
`folds` / `folds_done` 0. Its counts and recall tables cover only the frames it checked.

- The Findings card names the newer of the two reports (and says *Last full check: <date>* or
  *Last quick check: <date>* when the other exists).
- The recall tables of the Coverage and Too small cards and the coverage route's recall columns use the full
  check's report when there is one, else the quick one, each labelled by its `mode`
  (*N frames <model> never saw* for a quick check's).

### Quick check preview

**Preview** (`--dry-run`, `GET /v1/refine/preview?model=`) shows:

- the frames it would check and the camera days, and the frames skipped as trained and validated on;
- the model, its run, recipe, input size and configured device;
- whether frames were matched by source or by name only;
- the replace count of those frames;
- the same-day, missing-class, few-boxes, odd-name, model-file and closer-look warnings (a quick check's
  preview says when the look would be skipped now);
- a time. The last quick check with the same model measured its load and its time per frame
  (`report-quick.json` `predict_load_s`, `predict_s_per_frame`), so `load + per frame x frames`
  (`time_basis: last_check`: the load once, not once per frame). Else a documented guess
  (`time_basis: guess`): 60 s (loading and compiling the model) + 0.25 s per frame (decode and an RF-DETR nano
  at 384 on an integrated GPU, about 0.11 s, plus the judge and the write; a discrete GPU is several times
  faster), plus the closer look's own bound. Not measured.

A preview on a copy of a real dataset is in [Measured](#measured).

## How the check works

### Folds

**How it works.** The camera days of the reviewed frames (a camera on one date; frames of one day are near
copies) are split into K folds, whole days at a time (`refine/folds.rs`: largest day first, each into the fold
with the fewest frames so far, a fixed seed, so a rerun over the same frames uses the same folds). For each
fold a short model trains on the other folds' frames and is then asked only about the days it never saw.

- **Fold safety.** Before it runs, the job reads the fold model's `train.txt` and `valid.txt` and stops with
  an error if a frame of its own fold is in either, by name and by the source the dataset recorded for each
  image (`image_sources.json` beside the lists: the dataset cuts long names and numbers a name taken twice, so
  a name alone could miss one).
- **The fold model** is the training run as it is (`train run`'s stages), installed in the fold's folder,
  registered nowhere, benchmarked never, and compiled without the OpenVINO model cache
  (`LoadRequest::no_cache`: each one's blob, about 60 MB, would never be read again; a quick check's
  configured model keeps its cache).
- **No size floor in its export**, whatever `collect.size_floor` says: the fold models try to learn every
  label, so the recall by size measures what a model of the recipe finds (a model trained under the floor
  would never find what the floor left out, and the table would only repeat the floor). The judge still treats
  a box under the floor as an ignore region, and the per-fold class counts behind `verify` count what the fold
  model trained on, boxes under the floor included.

### The judge

**The judge** (`refine/judge.rs`, pure) compares the detections of a fold model at score 0.15 or more with the
frame's training boxes, ignore regions left out. It matches same-object pairs one to one first (best IoU
first; car, truck, bus and van are one object), so a loosely drawn label is not reported as a missing box plus
a label to verify. Then:

| Result | When |
|---|---|
| Loose label (counted in the report) | A matched pair below IoU 0.75 on a box no reviewer drew, moved or gave another class. With a detection at score 0.5 or more, of a class RF-DETR L can see, on a label not too small (the `add` floor), it is a candidate for the [closer look](#closer-look-at-loose-labels-tighten), which may propose a `tighten`. |
| `add`: a box for an object no box labels | An unmatched detection at score 0.5 or more (0.3 or more at a [static spot](#static-spots) that holds without the frame's camera-day), 10 px or more on its short side at model input, that no live box of its object and no ignore box covers, and no judged reject of its object lies on at IoU 0.5 or more. |
| `relabel`: another class | A training box no reviewer drew or gave another class, with a detection of another object at score 0.8 or more at IoU 0.7 or more, and no detection of its own object at score 0.3 or more at IoU 0.3 or more. The detection makes no `add`, the box no `verify`. |
| `verify`: a label no model found | An unmatched training box no reviewer drew or moved, with no detection of its object at score 0.15 or more at IoU 0.3 or more, of a class with 50 boxes or more in the frames its fold model trained on, 10 px or more on its short side. |

Before judging and writing:

- Detection scores are clamped to 0..1 and boxes to the frame first, so a suggestion never holds what a save
  would refuse.
- A box "covers" a detection (`labels::covers`) at IoU 0.3 or more, or with at least half of the detection
  inside it, never the other way round.
- Only suggestions a reviewer would see (`refine::live`) are kept.
- Hidden classes are not judged.
- Only `reviewed` frames are judged, at write time, under the label write lock and on the file as it is then:
  a frame saved back to unreviewed or skipped meanwhile gets nothing, and a confirmed-empty frame can get an
  `add`.

### Judge constants

The constants (`judge.rs`; `MAX_TIGHTEN_CANDIDATES` is in `refine/tighten.rs`), each with its reason:

| Name | Value | Meaning |
|---|---|---|
| `MATCH_MIN_SCORE` | 0.15 | Detections below it are not used at all (no pair, no "found it"); the fold models run with it as their threshold. At 0.05 a fold model's faint guesses overlapped nearly every label and silenced `verify`: 2 of 2,755 training boxes on the first real run, although the fold models missed 304 at score 0.3. Labels whose best detection scored under 0.15 were about half label problems on a by-hand check, those at 0.15-0.3 almost all real, dim objects. |
| `LOOSE_IOU_MIN` | 0.1 | IoU from which a detection and a training box of one object are a pair. |
| `GOOD_IOU` | 0.75 | IoU from which a pair is a good label; below it the label is loose. |
| `ADD_SCORE` | 0.5 | Score from which an unmatched detection is a missing box. |
| `ADD_SCORE_AT_SPOT` | 0.3 | The same at a static spot (never for people or animals, which form no spot): measured on the kept 8-epoch fold detections of 851 frames, an uncovered detection at a place labelled on 10 or more other frames of its camera is real about 90% of the time down to 0.3, while elsewhere detections at 0.3-0.5 are almost all false. |
| `FLOOR_PX` | 10 | Short side `min(w / W, h / H) * imgsz` under which no `add` or `verify` is made. With `collect.size_floor` set, that rule applies as well (the export's, at its own input size; nothing under either is suggested, so a permissive floor never lets through what the fold models cannot see), and a training box under the floor is an ignore region for the check: no `verify`, `relabel` or loose count, out of the recall but for `recall_by_size` (where it still counts, so a floor can be chosen from it), while it still covers detections of its object (no `add` on it). |
| `VERIFY_IOU` | 0.3 | IoU from which a detection of the object has found a training box. |
| `MIN_CLASS_BOXES` | 50 | Boxes of a class in what the fold model trained on (the selection without the fold's frames) from which a `verify` is made for it: a camera day that holds most of a class leaves its own fold model few. |
| `RELABEL_IOU` | 0.7 | IoU from which another object's detection lies on a training box. |
| `RELABEL_SCORE` | 0.8 | Score from which that detection is evidence for a `relabel`. |
| `RELABEL_BLOCK_SCORE` | 0.3 | Score from which a detection of the labelled object blocks a `relabel`. |
| `REJECT_BLOCK_IOU` | 0.5 | IoU from which a judged reject of the object blocks an `add` (`labels::MATCH_IOU`). |
| `FOUND_SCORE`, `FOUND_IOU` | 0.3, 0.5 | When a detection finds a training box in the report's recall. |
| `TIGHTEN_FOLD_SCORE` | 0.5 | Score from which a fold model's detection of a loose label makes it a candidate for the closer look: weaker finds are too often a short-trained model's guess to spend a crop on (the `add` cut-off). |
| `TIGHTEN_ZOOM_SCORE` | 0.5 | Score from which a detection of the closer look counts as a box: the overlap check's measured operating point (`overlaps::ZOOM_SCORE`), same model, same crops. |
| `TIGHTEN_AGREE_IOU` | 0.6 | IoU from which the closer look's box agrees with the fold model's: the overlap check's match IoU (`overlaps::ZOOM_MATCH_IOU`). Two independent looks that agree outvote the label; one alone does not. |
| `TIGHTEN_SPAN_INSIDE` | 0.8 | Share of a second box of the closer look inside the label from which the label spans that object too, and is not moved onto `Z`: the overlap check's nested share (`stacks::NESTED_SHARE`). |
| `TIGHTEN_EDGE_PX` | 1 | Pixels within which an edge of `Z` lies on an edge of its crop (inside the image): the object was cut there, no proposal. The script keeps boxes to 0.1 px on whole-pixel crops. |
| `MAX_TIGHTEN_CANDIDATES` | 2,000 | Most loose labels one check looks at closer, the most confident fold detections first: under 3 minutes at the measured 79 ms per crop (GTX 1070 Ti), about half an hour on a GPU ten times slower. |

### What it writes

**What it writes.** `refine::apply` changes `LabelFile.refine` and nothing else.

- The unanswered suggestions of the kinds a fold makes (`add`, `verify`, `relabel`) are replaced by what it
  found, and the closer look replaces the unanswered `tighten` of the labels it answered ([The
  write](#closer-look-at-loose-labels-tighten), step 4).
- Answered ones and other kinds stay, except an answered `verify`, `relabel` or `tighten` whose box is gone
  (moved, relabelled, deleted): it could never be live again and is dropped. An answered `add` stays: it keeps
  the question from coming back.
- A found suggestion is dropped when it is the same finding as an answered one (the same `target` and, when
  both have one, `target_label`; for an `add`, a box of the same object at IoU 0.5 or more), a weaker copy of
  another found one, or outside what a save accepts.
- A frame holds at most 64, strongest first (`relabel`, then `add`, then `verify`, then `tighten`, then by
  score): per error, a wrong class costs a detector the most, then a missing box, then a loose one.
- Over 64, a write gives up its own found suggestions, the weakest first: it never pushes out an answered one
  or one of a kind another write owns (the closer look's `tighten` never displaces a fold's `verify`, nor a
  fold's `add` an open `tighten`).
- A frame whose suggestions come out the same is not written, so its revision stays and an open Review page
  can still save.

The file format is in [Label file (version 1)](../reference/file-formats.md#label-file-version-1).

## Static spots

`collect/labels/statics.rs` (pure) finds the places of a fixed camera where the same object is labelled frame
after frame (a parked car). Two things use them:

- the training plan caps the frames that show nothing else (the static cap, `training.static_cap`, in
  [Export](export.md));
- the dataset check accepts a weaker detection there as an `add` ([Spots in the dataset
  check](#spots-in-the-dataset-check)).

A spot is a cluster of training boxes (accepted or added, no ignore region) of one object of one camera, in
coordinates normalised to the frame, on at least `MIN_FRAMES` 10 distinct frames of at least `MIN_DAYS` 2 days
on which the object stayed.

**Dwell rule** (`MIN_DAY_SHARE` 0.3): a day counts toward `MIN_DAYS` only when the spot is labelled on at
least 30% of that camera's frames of that day that have any training box (of any class: what the reviewer
labelled that day; empty frames are left out, their number follows the collector's rate limits rather than the
place). Visitors' cars stopping at a gate or a driveway mouth now and then, among the day's other traffic, are
on a small share of its frames; a parked car is on most of them.

| Constant | Value | Meaning |
|---|---|---|
| `SPOT_IOU` | 0.6 | IoU (normalised boxes) from which a box lies at a spot, and between two boxes of a cluster's seed. Measured on 851 reviewed frames ([Why these values](#why-these-values)). |
| `MIN_FRAMES` | 10 | Fewest distinct frames with a box at a place that make it a spot. |
| `MIN_DAYS` | 2 | Fewest days the object stayed (under the dwell rule). |
| `MIN_DAY_SHARE` | 0.3 | The dwell rule's share of a day's frames with any training box. Measured on the same frames ([Why these values](#why-these-values)). |
| `MAX_OBS_PER_CAMERA` | 4,000 | Most boxes of classes that may be static clustered per camera ([Bounds](#bounds)). |

### Only things that park form spots

**Only things that park form spots** (`statics::may_be_static`, one place in the code):

- A vehicle class (car, truck, bus, van, bicycle, motorcycle, train, boat, airplane) or another COCO class
  that is neither a person nor an animal (a bench, a potted plant; aliases such as `pottedplant` apply) can
  form a spot.
- People and animals (`statics::is_animate`: `person` and the auto-labeler's 33 animal names,
  `autolabel::Category`, a superset of the benchmark's COCO `animal` group, with raccoon, opossum, skunk, fox,
  deer, squirrel and others) are not clustered at all: a person or an animal is never parked, their frames are
  the scarce data a dataset needs most, and the 0.3 `add` cut-off was measured on vehicles. So they make no
  spot, never make a frame static-only (a parked car with a person beside it is not static-only), are never
  capped and never get the lower cut-off.
- A class this build cannot place, a custom name outside those lists (`groundhog`), forms no spot either: the
  safe side, since a missed cap or a missed low-score `add` costs little while a capped-away animal frame
  costs a scarce class. Give such a class a COCO name, or accept that its repeats are not capped.

### How spots are found

Clustering is per camera and object:

1. The boxes are put in a canonical order (box, frame, day, scene, label), so the result depends on the set of
   boxes only.
2. The box with the most support (distinct frames with a box at IoU >= `SPOT_IOU` with it) seeds a cluster.
3. Its members are, per frame, the unassigned box closest to the representative at IoU >= `SPOT_IOU`, and the
   representative becomes the coordinate-wise (lower) median of the members, both taken again until they
   settle (at most 20 rounds, `MAX_ROUNDS`).
4. A cluster on enough frames and days is a candidate; one that is not frees its boxes, but none of them seeds
   again.
5. Every box (sampled or not, see [Bounds](#bounds)) is counted once, in one pass, at the candidate of its
   object with the best IoU at `SPOT_IOU` or more (ties to the first id). A spot's `frames`, `days`,
   `stay_days`, `by_day`, `scenes` and label are those boxes' (one per frame, the closest), so they are
   exactly what `statics::spot_at` finds later. A candidate that no longer meets the rule on them (a neighbour
   took its boxes) is dropped and the rest counted again.

Every member lies within `SPOT_IOU` of one representative box, so two neighbouring parking places do not chain
into one as single linkage would. A box lies at a spot (`statics::spot_at`) at IoU >= `SPOT_IOU` with its
representative, same object, best IoU first.

Ids are `<camera>/<object>/<x0>-<y0>-<x1>-<y1>` with the representative in steps of 2% of the frame (`vehicle`
for every vehicle class): the same labels give the same ids, a rerun after more labels keeps an id unless the
median crosses a step, and two spots that round alike get `~2`.

### Bounds

**Bounds** (`MAX_OBS_PER_CAMERA` 4,000): a camera with more boxes of classes that may be static is clustered
on the boxes of a fixed sample of its frames (lowest FNV-1a hash of the frame's path first, whole frames; the
dwell rule uses the sample's own frames per day), then counted on every frame as above. A spot needs 10 frames
on 2 days, so a place labelled on 1 in 400 of a camera's boxes still shows up.

- No neighbour list is stored: support is counted on demand by a sweep over the boxes sorted by `x0` within
  the window an IoU of `SPOT_IOU` allows (`x0` within `[x0 - (1-t)/t w, x0 + (1-t) w]` for a box of width
  `w`), kept as an upper bound and recounted only when it reaches the top of a max-heap (supports only fall as
  boxes are assigned, so the seed is the one the eager rule picks; a test compares both on the same boxes).
- Clustering a camera costs O(S x W) IoUs for the S <= 4,000 boxes clustered (W the boxes in one window, at
  most S: at most 16 million for one car parked in every frame) and O(S) memory; counting costs O(N x K) for N
  boxes and K spots of their object, O(N) memory.
- Storing every neighbour pair had cost one jittered car in 20,000 frames 21.6 s and 4.1 GB in a release
  build; now a test builds the tables of that car in 20,000 and in 40,000 frames (plus scattered boxes) in
  under 2 s together in a debug build, and bounds the IoUs computed
  (`clustering_is_bounded_by_the_sample_and_counting_is_linear`). The 851 frames of the measurements below
  take about 60 ms per table in a debug build.

### Why these values

Both values were measured on the 851 reviewed frames of one installation (`measure_static_spots_on_a_copy`);
the tables are in [Dataset check measurements](../research/dataset-check-2026-11.md#static-spots-spot_iou).

- **`SPOT_IOU` 0.6.** Neighbours do not merge at any IoU from 0.5 to 0.8. From 0.7 on, one place splits into
  two or more spots (two representatives overlap at IoU 0.62 to 0.81), which would give a place twice the cap.
  0.6 keeps each place one spot (the closest two representatives, 0.49, are two cars of a row seen at an
  angle), is the IoU the dataset check's 90% measurement used, and puts about 94% of the car boxes in spots on
  all 851 frames.
- **`MIN_DAY_SHARE` 0.3.** 0.2 and 0.3 remove the same four smallest places (19 to 23 frames spread over 4 to
  7 days, on a few percent of each day's frames): cars at the frame's edge now and then, not parked. Every
  place of hundreds of frames stays at any share. 0.5 also removes two places of 51 frames and leaves
  mid-sized ones at the edge of `MIN_DAYS`; 0.3 keeps them with the same result as 0.2, so it is the value.

### Spots in the dataset check

The dataset check builds one spot table per check from its selection (`Selected::spots`, the label snapshot
every fold uses).

- **Evidence leaves out the frame's camera-day** (`Spot::holds_without`: the spot's frames without that day
  must still reach 10, and the days the object stayed without that day 2), since one day's frames are near
  copies of each other. It does not leave out the whole fold: the evidence is the reviewer's labels, which the
  fold model's blindness does not concern, and other days of the fold are other looks at the place.
- **An `add` at a spot** carries `spot` (the id: the check's evidence, shown; the Static objects card places a
  suggestion by its box, not by this id, see [Static objects](#static-objects)).
- **Its class**: its own class from 0.5 up (a clear truck at a car's place is another vehicle parked there),
  else the spot's most common label through the class list below (a truck found at 0.4 where a car is labelled
  becomes a car).
- **Its reason**: *a car is labelled at this place on N other frames of this camera; a model that never saw
  this camera-day found one here, score 0.xx* (*found a truck here* when its class is not the spot's).
- **Its strength** is that of any `add` of its score (`refine::strength` is unchanged: the same score ranks
  the same, at a spot or not).
- **Counts**: the check's counts (`found`, `adds_at_spots`) are what the label files keep. `refine::apply`
  drops a weaker copy of one finding (two detections of one parked vehicle both rewritten to the spot's
  label), and so does the count.

## Closer look at loose labels (`tighten`)

A loose label (an auto-label box half off its object, say) turns a correct detection into a miss plus a false
alarm when a model is scored, and teaches sloppy boxes. The fold models see them (148 loose pairs on the 851
reviewed frames measured), but a fold model's box alone is not precise enough to overrule a label: fold models
train a few epochs at a small input size (384 px). So a second, independent and sharper look decides, the
overlap check's zoom stage (`refine/tighten.rs`; [Overlap suggestions](autolabel.md#overlap-suggestions)):

1. **Candidates** (`judge.rs`, pure): each loose pair the judge counts, whose fold detection `D` scores
   `TIGHTEN_FOLD_SCORE` 0.5 or more, on a label of a class RF-DETR L can see (`coco_class`: a `van` cannot be
   looked at). Not a candidate: a reviewer's box (drawn, with an `orig_bbox`, or with a `model_label` of
   another class, `LabelBox::relabelled_from`), an ignore region, a label under the size floor or 10 px at the
   fold models' input. Each fold appends its candidates, with the fold model's detections of the frame, to
   `<work>/tighten-candidates.jsonl` as it finishes.
2. **The look**, once after the last fold, under the training lock the check holds:
   - `scripts/autolabel.py --zoom-pairs` (unchanged; the overlap check's runner, `overlaps::zoom::prepare` and
     `run`) runs RF-DETR L on one crop per candidate, the union of the label `L` and `D`, padded by 20%
     (`--zoom-pad`), at score 0.1. It writes one JSONL line per crop, flushed per frame (with the crop it cut
     and the image's size, which rule (g) uses).
   - At most `MAX_TIGHTEN_CANDIDATES` 2,000 candidates are sent, those with the most confident `D` (ties by
     frame and place, so the same on every run). The rest are left out with a warning in the report and the
     summary (`tighten_left_out`), and their open `tighten` stays.
   - It is the job's step *looking closer at N loose labels* (N the labels sent; its progress line counts
     *i of N crops*).
   - It needs what the overlap check needs: the training environment, RF-DETR L's weights (0.14 GB,
     `train-base:rfdetr-large`), about 500 MB of VRAM and on Windows about 2.6 GB of memory commit (plus 1 GB
     spare), checked again before the look's first process. When short, the look is skipped with a warning and
     the folds' suggestions stay. A quick check's preview says when the look would be skipped now.
3. **The decision** (`judge::tighten_verdict`, pure). The closer look's boxes of the object are its detections
   of the same object at `TIGHTEN_ZOOM_SCORE` 0.5 or more, clamped to the frame; `Z` is the one with the best
   IoU to `D` (ties: the higher score, then the earlier detection). A `tighten` to `Z` (`target` = `L` with
   its label, `score` = `Z`'s, the reason naming both looks) is made only when every rule below holds, checked
   in this order; the first that fails names the outcome.
4. **The write** judges each frame afresh under the label write lock: the frame still reviewed, the candidates
   found again from the kept fold detections on the file as it is now, each matched to its crop's answer by
   its exact boxes.
   - Only the open `tighten` of a label whose candidate the look answered is replaced (by what the answer
     supports, or nothing).
   - An open `tighten` on any other label of the frame (not a candidate this time, its crop unanswered, left
     out by the limit) is kept as it is; so a check without the look, a failed or cancelled look, or an
     unreadable frame never deletes an earlier one.
   - `found.tighten` counts this look's proposals that were kept, never the earlier ones left in place.
   - An answered `tighten` stays and is not asked again: `refine::same_finding` keys a `tighten` on its target
     box (exact `bbox` and label), whatever box it proposes.
   - Accepting one moves the box and keeps the old one in `orig_bbox`, so the label is a reviewer's from then
     on and is never a candidate again.

The decision's rules, in the order they are checked:

| Order | Rule | Outcome when it fails |
|---|---|---|
| (a) | `Z` agrees with the fold model: IoU(`Z`, `D`) >= `TIGHTEN_AGREE_IOU` 0.6 | *no_agree* (also with no `Z`) |
| (b) | The label is loose against `Z` too: IoU(`L`, `Z`) < 0.75 | *label_fine*: the label was fine and the fold model imprecise |
| (e) | No box of the closer look fits the label at IoU 0.75 or more | *label_found*: it found the label's object as labelled, and `D`, `Z` are another object, say a parked car behind the labelled one that the fold model found instead |
| (f) | The label spans no second object the closer look tells apart: no other of its boxes, not `Z` again (IoU with `Z` under 0.6 and not nested in or around it), no larger than `L` and lying `TIGHTEN_SPAN_INSIDE` 80% or more inside `L` (the overlap check's nested share), that no other box of the object on the frame covers | *spans_two*: moving the label onto `Z` would leave that object unlabelled |
| (c) | `Z` is a proper box not under the floor (the `add` floor) | *small* |
| (g) | `Z` was not cut by its crop: no edge of `Z` within `TIGHTEN_EDGE_PX` 1 px of an edge of the crop that is not the image's edge | *crop_edge*: the object goes on past the padded union |
| (d) | `Z` is no other object's box: no other training box or ignore region of the object overlaps `Z` more than `L` does | *neighbour*: the two looks found the neighbour |

The replay (`measure_refine_replay_on_a_copy` with `BOP_REFINE_ZOOM=1`) prints each answered candidate
without a proposal with its word, and the totals.

### When the closer look runs

**Default.** On when RF-DETR L's weights are downloaded (the overlap check downloads them, or
*Download RF-DETR L if missing* on the Review tab); else the check runs without it and the preview says so in
one warning. Asked for (`--tighten`, the Refine tab's box ticked) the weights come with the check, through the
same large-download gate as the overlap check's (at 0.14 GB they are under its 500 MB limit). `--no-tighten`
counts loose labels only.

### Cancel, pause and failure of the look

**Cancel, pause, failure.**

- The look pauses with the queue (its script is suspended like the overlap check's).
- A Cancel during it keeps the crops that finished: their boxes are written, the report is `cancelled` and the
  summary says *stopped by Cancel during the closer look ... after N of M crops*.
- A Cancel during the folds skips it (Cancel means stop; the report says the look did not run).
- After a failed fold it still runs on what the finished folds found, and the task's error names the failed
  fold and its cause first, then what was still saved
  (*... and the closer look at their loose labels then answered N of M and saved K better-fitting boxes*, or
  that it failed); the job's stage stays that fold, never the report step after it.
- A failure of the look (the environment, the download, the memory check, the script) keeps every fold's
  suggestions: the check ends as usual with the failure in its summary and in the report's warnings.

### Time of the look

**Time.** About 79 ms per crop on a GTX 1070 Ti (the overlap check's measurement), plus the environment check,
the script's self-check and loading RF-DETR L. The preview adds `90 s + 0.079 s` per selected frame, at most
2,000 (one crop per frame on average; 851 frames: about 3 minutes). Since the count of loose labels is known
only after the folds, it words this as a bound, not a total: "the closer look adds a minute or two to set up,
then up to about a second per loose label it looks at (at most 2,000)". `time_basis` is the folds' as before.

## The full check's report

**The report** is `<folder under review>/refine/report.json`, written atomically and replaced by each full
check. A [quick check](#quick-check-with-a-model) writes its own `refine/report-quick.json`, so each mode
keeps its last report and neither replaces the other. The dataset walkers and retention do not look in
`refine/`.

| Field | Meaning |
|---|---|
| `version` | `REPORT_VERSION` stays 1: the new fields are optional. |
| `run`, `created`, `cancelled` | The check's id, when it ran, whether it was cancelled. |
| `folds`, `folds_done` | Folds planned and finished (0 in a quick check). |
| `recipe` | `model`, `imgsz`, `epochs`, `batch`, `from`. |
| `camera_days`, `frames_selected`, `frames_checked` | The selection. |
| `left_out` | `pending`, `off_class_list`, `lost`, `unreadable`, `unreadable_files` (the first 20 of those frames' errors, `<frame>: <error>; left out`; absent when none and in earlier reports, whose `warnings` held them; `train refine --dry-run` prints each as an `unreadable:` line and the job's summary counts them), `unreadable_folders`, `filtered`. |
| `written`, `found` | `add`, `verify`, `relabel`, `tighten` (`tighten` absent in earlier reports, read as 0). `found.tighten` is this check's proposals that were kept, not earlier checks' open ones left in place. |
| `frames_written` | A frame the folds and the closer look both wrote counts once. |
| `loose` | Loose labels counted. |
| `tighten` | The check took the closer look (false in earlier reports). |
| `tighten_candidates` | Loose labels sent to it. |
| `tighten_left_out` | Candidates past its limit of 2,000, not sent (absent in earlier reports). |
| `zoomed` | Of those sent, the crops it answered. |
| `found_score`, `found_iou` | When a detection finds a training box in the recall. |
| `recall`, `recall_by_group` | Overall and per camera x scene x class. |
| `recall_by_size` | By short side at model input: under 8, 8-12, 12-24, 24-48, 48+ px. |
| `static_spots` | Spots of the selection. |
| `recall_at_spots`, `recall_elsewhere` | Training boxes at a static spot that holds without their camera-day, and the others. |
| `adds_at_spots` | Of `found.add`, those at a spot. `static_spots`, `recall_at_spots`, `recall_elsewhere` and `adds_at_spots` are absent in reports of earlier checks, read as 0. |
| `folds_every_label` | True: the fold exports applied no size floor, so the fold models trained on every label; false in reports of earlier checks, whose fold exports applied the floor in force then. |
| `size_floor` | The `collect.size_floor` the judge used; absent when off or in earlier reports. |
| `ignore_mode` | `training.ignore` the fold models trained with; absent in earlier reports and in quick checks. |
| `mode` | `folds`, or `model` for a [quick check](#quick-check-with-a-model); absent in earlier reports, read as `folds`. |
| `model` | A quick check's: `name`, `run`, `recipe`, `imgsz`, `trained_on`, `validated_on`, `same_day`, `classes_missing`, `by_source`, `device`; absent for fold models. |
| `predict_s_per_frame` | Seconds the detections took per frame, the model's load not included: reading and decoding the frame and the model's pass. |
| `predict_load_s` | Seconds a model took before its first frame: the runtime, and the read, compile and warm-up the benchmark pipeline measures as `compile_ms` + `warmup_ms`, averaged over the models that ran. This and `predict_s_per_frame` are absent in earlier reports; together they are a later quick check's time estimate. |
| `warnings` | The check's warnings. |

Each recall has `boxes`, `found`, `recall` and a Wilson 95% interval (`low`, `high`): how often a fold model
found the labelled objects of days it never saw, at score 0.3 and IoU 0.5 (in a quick check: how often its
model found the labelled objects of the frames it never saw). A `report.json` with `mode: model` (written by
the first builds of the quick check, never released) reads as what it says.

## A check in the queue

**A run** is a task of the training queue (`TaskKind::Refine`, one job at a time), with the stages:

1. *selecting the reviewed frames*;
2. one *checking fold N of K* each (export, train, check the fold is unseen, run the model, write);
3. with the closer look, *looking closer at N loose labels*;
4. *writing the report*.

It needs an NVIDIA GPU or Apple silicon and the training environment (a download over 500 MB needs
`--allow-large` or `allow_large_downloads`).

**Lock.** It takes the training lock after the selection and holds it to the last fold's writes, as the
auto-label and overlap jobs hold it. Each fold's training uses that hold, so no other process (the service, a
`train` command) trains or labels between a fold's training and its prediction or between two folds, and a
lock already held elsewhere refuses the check before anything trains.

**One snapshot.** The selection is one snapshot for every fold:

- a frame whose image or label file went since is left out of the fold's training and check;
- a frame the fold model cannot read (a damaged JPEG) gets no result;
- both are counted in a warning and the fold goes on;
- a frame whose suggestions cannot be written is a warning (the first 20 named, the rest counted in one line);
  a fold none of whose frames could be written counts as failed.

**Folders.**

- Each fold's folder (`<training dir>/refine/<id>/fold-N`) is deleted when the fold is written, the work
  folder at the end however the run ends; a crashed run's is removed by the storage sweep (`WORK_DIRS`).
- When the training folder is on another volume than the folder under review, and that volume allows hard
  links and has room for the folds (twice the selected images, five times the base weights, the labels, plus
  the free-space margin of an import), the fold folders go to
  `<parent of the folder under review>/.blue-onyx-prism-work/refine/<id>/fold-N` instead (`refine/place.rs`;
  never inside the dataset or review folder), so each fold's export hard-links the frames rather than copying
  them across volumes.
- That folder is held busy like a work folder, named in the work folder (`elsewhere.txt`) before it is made,
  and removed at the end with an emptied `.blue-onyx-prism-work/refine/`. After a crash the sweep removes it,
  and the emptied folders above it, by its own marker (`NEAR_WORK_DIRS` under `.blue-onyx-prism-work` beside
  the configured dataset and review folders) or through the work folder that names it, and the Storage card
  lists it with the other work folders.

**Pause** suspends the training processes; the export, prediction and writes of the running fold finish first.

### Cancel, failure and rerun

- **Cancel** keeps the suggestions of the finished folds (a fold is written whole or not at all) and ends with
  a report marked `cancelled` and a summary saying how many folds ran. A cancel before any fold finished is a
  plain cancel.
- **A failed fold** (training fails, the fold's frames are found in its training lists, none of its frames
  could be read or written, or the folder under review went) stops the job and fails it. The folds before keep
  their suggestions and the report, with a warning that the check stopped. A fold model is throwaway: there is
  nothing to retry, run the check again.
- **A rerun** checks every fold again. The folds are the same for the same frames; unanswered suggestions are
  replaced, answered ones stay (but for those whose box is gone). See [What a rerun
  replaces](#what-a-rerun-replaces).

## Reference

- [`blue-onyx-prism train refine`](../reference/cli.md#blue-onyx-prism-train-refine): every option, including
  `--ignore-memory-check`; [Training commands](../reference/cli.md#training-commands) for the others.
- [The config file](../reference/config.md#the-config-file): the rows of `collect.size_floor`,
  `training.static_cap`, `training.ignore`, `training.workers`, `collect.classes`, `collect.hidden_classes`,
  `collect.review_dir` and `allow_large_downloads`.
- [HTTP API routes](../reference/http-api.md#routes): `/train/refine`, `/v1/refine`, `/v1/refine/preview`,
  `/v1/refine/check`, `/v1/refine/spots`, `/v1/refine/coverage`, `/v1/refine/floor`, `/v1/refine/accept-spot`,
  `/v1/refine/static-cap`, `/v1/refine/size-floor`, `/v1/refine/ignore-mode`, `/v1/refine/resolve-small`,
  `/v1/review/next`, `/v1/review/labels`.
- [Label file (version 1)](../reference/file-formats.md#label-file-version-1): the `refine` field a check
  writes.
- [Glossary](../reference/glossary.md).

## Measured

On the 851 reviewed frames of one installation (2026-11), `SPOT_IOU` 0.6 kept each parking place one spot and
`MIN_DAY_SHARE` 0.3 dropped four small places of cars that were not parked; a replay of a 4 folds x 8 epochs
check made 172 `add` suggestions (151 at static spots), and fold models found 93.7% of the boxes at static
spots against 67.3% elsewhere; the closer look had 82 candidates among 148 loose pairs. Method and tables, and
a quick check's preview on a copy of a real dataset: [Dataset check measurements
(2026-11)](../research/dataset-check-2026-11.md).

## Related

- [Training overview](README.md): the steps from collecting frames to a trained model
- [Review](review.md): answering the suggestions, the queue's `auto=refine` order, spots
- [Auto-label](autolabel.md): the overlap check whose zoom stage the closer look reuses, and
  *Find missing labels*
- [Export](export.md): the static cap, ignore regions and the size floor at export
- [Training a model](train.md): the training run the fold models use, and the memory commit check
