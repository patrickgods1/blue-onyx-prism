# Training dataset preparation measurements (2026-11)

What writing a run's train and validation images at the trainer's size, and sharing them across the seeds of
a comparison group, saved. How a run prepares its dataset is in
[the export and assembly guide](../training/export.md).

- **Dates**: not recorded. The text entered the docs on 2026-11-18, by the commits
  that added the prepared image size and the shared work across seeds.
- **Version**: not recorded.
- **Hardware and method**: per section below.

## Prepared image size

- **Hardware**: i5-8500, release build, 5 threads; frames of 2688 x 1520, the dataset on drive D: and the
  training folder on C:.
- **Method**: 240 frames of a run, written at the short sides below.

| Short side | Time per frame | Size per frame |
|---|---|---|
| 600 px | 27 ms (6.5 s for the 240) | 367 KB instead of 1,193 KB |
| 640 px | 20 ms | 415 KB |
| 960 px | 28 ms | 868 KB |

This replaces a 930 MB copy per run (D: to C:) and the trainers' per-image decode and resize of the full frame
(RF-DETR 31 ms, transformers 68 ms). The night augmentation's CPU cost per image (preset, one thread) falls
from 276 ms at full size to 27 ms at 1061 x 600.

## Seeds sharing their images

- **Hardware**: not recorded; the dataset was on another volume than the training folder.
- **Result**: before seeds of a comparison group hard-linked the first run's prepared images
  (`dataset/reuse.rs`), each seed copied or downscaled them again: 930 MB and about 30 s per seed.
