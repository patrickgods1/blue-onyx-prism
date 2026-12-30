# Dataset check measurements (2026-11)

What chose the static-spot constants, what replays of a dataset check found on one installation's reviewed
frames, what the closer look at loose labels had to work on, and what a quick check's preview showed on a copy
of a real dataset. The features these numbers shaped are in [the dataset check
guide](../training/dataset-check.md).

- **Date**: 2026-11. The commits that added these measurements are dated 2026-11-11 (static spots) and
  2026-11-12 (the dwell rule, the closer look, the quick check); the quick check's preview says November 2026.
- **Data**: the 851 reviewed frames of one installation (cameras back, front, garage and patio), measured on
  copies, never on the dataset in use.
- **Hardware and version**: not recorded for the replays and the static-spot runs; the closer look's
  speed (79 ms per crop) is the overlap check's measurement on a GTX 1070 Ti.

## Static spots: `SPOT_IOU`

**Method.** `measure_static_spots_on_a_copy` on the 851 reviewed frames, 2,756 training boxes of wanted
classes, before people were excluded from spots. The person spots are listed for the record; since then they
are none, and nothing else changed: 19 spots at 0.6, the same car and truck counts, 420 static-only frames
instead of 453.

| `SPOT_IOU` | Spots (back / front / garage / patio) | Car boxes at a spot | Truck | Person | Static-only frames (of 731 with boxes) | Largest IoU between two representatives | Frames with two boxes at one spot |
|---|---|---|---|---|---|---|---|
| 0.5 | 26 (2 / 7 / 3 / 14) | 2,274 of 2,352 | 126 of 129 | 64 of 243 | 513 | 0.36 | 19 |
| **0.6** | **23 (2 / 7 / 3 / 11)** | **2,206** | **126** | **43** | **453** | **0.49** | **18** |
| 0.7 | 24 (1 / 8 / 2 / 13) | 2,162 | 126 | 10 | 418 | 0.63 | 18 |
| 0.8 | 28 (0 / 9 / 3 / 16) | 2,058 | 126 | 0 | 382 | 0.81 | 16 |

- Neighbours do not merge at any of them: the frames with two boxes of one object at one spot, 16 to 19, are
  the same few double labels at every IoU.
- From 0.7 on, one place splits into two or more spots: two representatives overlap at IoU 0.62 to 0.81 (the
  patio camera's two largest places, 373 and 381 frames at 0.6, become spots of 308, 338 and smaller ones at
  0.8), which would give a place twice the cap.
- 0.6 keeps each place one spot (the closest two representatives, 0.49, are two cars of a row seen at an
  angle), is the IoU the dataset check's 90% measurement used, and puts about 94% of the car boxes in spots on
  all 851 frames (the earlier estimate on one run's training split was 1,243 of 1,472, 84%: more frames make
  more spots).

## Static spots: the dwell share (`MIN_DAY_SHARE`)

**Method.** The same frames (a later copy, 2,761 boxes: five accepted `add`s more), at `SPOT_IOU` 0.6, every
count over all 851 frames (`measure_static_spots_on_a_copy`).

| Dwell share | Spots (front / garage / patio) | Car boxes at a spot (of 2,357) | Truck (of 129) | Static-only frames (of 731) | Spots it removes |
|---|---|---|---|---|---|
| none (0) | 19 (7 / 2 / 10) | 2,211 | 126 | 420 | - |
| 0.2 | 15 (6 / 2 / 7) | 2,138 | 126 | 412 | four: front 41-1-48-9 (19 frames on 4 days, median day share 0.22), patio 21-5-28-10 (21 on 6, 0.04), 40-0-41-1 (19 on 6, 0.03), 42-0-43-1 (23 on 7, 0.12) |
| **0.3** | **15 (6 / 2 / 7)** | **2,138** | **126** | **412** | **the same four** |
| 0.5 | 13 (6 / 2 / 5) | 2,035 | 126 | 371 | those and patio 39-4-44-8 (51 on 2 days, 0.38) and 39-0-41-2 (51 on 8, 0.10) |

- The four places 0.2 and 0.3 remove are the smallest of the 19 (19 to 23 frames spread over 4 to 7 days, on a
  few percent of each day's frames): cars at the frame's edge now and then, not parked.
- Every place of hundreds of frames stays at any share (patio 373 and 381 frames at a day share of 0.95 or
  more, front 158 at 1.0, the garage truck 123 at 0.94 or more, patio 289 and 286 at 0.47 or more).
- 0.5 also removes two places of 51 frames and leaves mid-sized ones on 2 or 3 qualifying days (patio
  0-9-2-14, 137 frames: 2), at the edge of `MIN_DAYS`; 0.3 keeps them with the same result as 0.2, so it is
  the value.

## Replays of a dataset check

**Method.** `measure_refine_replay_on_a_copy` replays the judge on the same 851 frames from the kept detections
of a 4 folds x 8 epochs check, people and animals excluded from spots. Recall is at score 0.3, with the 95%
interval.

| Replay | Spots | `add` (at static spots / elsewhere) | `verify` | `relabel` | Recall at static spots | Recall elsewhere |
|---|---|---|---|---|---|---|
| First replay | 19, all of vehicles | 172 (151 / 21; 123 before the spot rule) | 20 | 0 | 2,123 of 2,266 (93.7%, 95% 92.6-94.6) | 330 of 490 (67.3%, 63.1-71.4) |
| With the dwell rule, the kept counts and the confident class, on the later copy (six `add`s of the first replay accepted in between) | 15 | 165 (147 / 18) | 19 | 0 | 2,093 of 2,198 (95.2%, 95% 94.2-96.0) | 365 of 563 (64.8%, 60.8-68.7) |

- In the first replay a parked pickup labelled on 286 frames of its camera gets an `add` on 64 more frames (41
  before the spot rule).
- The answered suggestions (5 dismissed adds, 1 kept verify) stayed in the first replay; the same 6 answered
  suggestions stayed in the second.

## Closer look at loose labels

**Method.** `measure_refine_replay_on_a_copy` on the 851 frames, from the kept fold detections.

- 148 loose pairs, 82 candidates on 74 frames (77 cars, 4 persons, 1 truck).

## Quick check preview on a copy of a real dataset

**Method.** A read-only preview on the copy of the real dataset, November 2026.

- `custom-rf-detr-nano-3` (run `20261111-020504-cad6`, no image source record, so matched by name) skips 564
  frames it trained on and 83 it validated on, and would check 204 frames on 19 camera days (its 169 held-out
  frames and 35 others), 34 of them of camera days it trained on.
- It lacks 7 of the 14 classes (raccoon, opossum, skunk, fox, deer, squirrel, bird) and trained on fewer than
  50 bicycles, cats, dogs and motorcycles, so only persons, cars and trucks can get a `verify`.

## Related

- [Dataset check](../training/dataset-check.md): the guide, with the constants these numbers chose
- [Auto-label measurements (2026-11)](autolabel-2026-11.md): the overlap check's zoom stage the closer look
  reuses
