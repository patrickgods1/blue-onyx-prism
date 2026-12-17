# Training memory and convergence (2026-11)

Measurements behind three rules of a training run on Windows and CUDA: the data loader worker count, the
memory commit check before a job, and the convergence rule that decides when a run stops. How these rules work
is in [the training runs guide](../training/train.md).

- **Dates**: the convergence replay is from 2026-11. The rest gives no measurement date;
  the text entered the docs on 2026-11-18 (the worker measurements, the commit check and the replay) and
  2026-11-19 (the learned worker count), by the commits that added it.
- **Version**: not recorded.
- **Hardware and method**: per section below.

## Data loader workers on a GTX 1070 Ti box

- **Hardware**: GTX 1070 Ti, i5-8600K (6 cores), 16 GB (15.9 usable), growable 24 GB paging file
  (`c:\pagefile.sys 2935 24576`, 19 GB free on C:), Windows.
- **Method**: RF-DETR nano 384, batch 8, 2308 training images, 2 epochs, `--workers` forced. Everything else
  on the box committed ~17.9 GB; 6-7.6 GB of RAM was available before a run. Per worker process: ~1.43 GB
  commit, ~0.75 GB working set.

| Workers | `img_s` | Data wait | Commit (peak of limit) | Paging file | Least available RAM | Result |
|---|---|---|---|---|---|---|
| 0 | 8.5-8.7 | 35% | trainer 8.0 GB private, 2.6 GB working set | - | - | trained |
| 2 (6 Python processes: trainer, 2 train, 2 persistent validation workers) | 11.3-11.4 (+32%) | 15% | 31.4 of 32.4 GB | grew 7.6 -> 16.9 GB on its own, no WinError 1455 | 2.06 GB (up to 2.8k page-ins/s) | trained |
| 4 | 11.3 in epoch 1 (no gain over 2) | - | 36.6 of 37.8 GB | grew to 22.4 GB (not its 24 GB maximum) | 0.87 GB (12k page-ins/s) | epoch 2 failed: `DefaultCPUAllocator: not enough memory` |

The rule gives that box 2 with 7.6 GB of RAM available (commit alone would allow 4, the RAM bound 2; with 6 GB
available, 0); the old rule, the free commit only with a 6 GB reserve, gave 0 in 19 of 21 runs.

## Learned worker count on the same box

- **Method**: the three runs of the table above (RF-DETR nano 384, batch 8), fed one after the other to the
  learned worker rule.

After the 0-worker run (35% data wait, memory to spare) the next run gets 1; after the 2-worker run (15% data
wait, but only 2.06 GB of RAM left) it stays at 2; with the 4-worker run (no faster, then out of memory) it
settles at 2. The unit tests (`src/training/workers/tests.rs`) use these runs as their fixture.

## Memory commit check on the development box

- **Hardware**: the development box, Windows: 23.65 GB commit limit, ~5 GB free, 15.2 GB free on C:. No
  other hardware was recorded for it.
- **Method**: the check's estimated peaks (the table in the guide's *Memory commit check before a job*)
  against that state.

The default auto-label run is about 13.8 GB, SAM 3 + RF-DETR L + Qwen3-VL 2B + SigLIP 2 about 19 GB
(consistent with the run that filled C:, whose commit limit reached about 39.8 GB with ~18.6 GB in use by
everything else).

On that box RF-DETR L alone and the overlap check run (3.6 GB). Refused until C: has more free space, unless
started anyway:

- RF-DETR L + SigLIP 2 (5.6 GB: that run grew the paging file by 2 GB from this state);
- every SAM 3 run, and the default run;
- the dataset check (9.0 GB) and a SigLIP 2 import;
- a training run (8 GB + 1 spare against ~5 GB; with the 19 GB free of the measured runs above, 5.4 GB + 3 GB
  of growth would still be short).

## Convergence rule replay

- **Hardware**: GTX 1070 Ti.
- **Method**: *Replay* of the 14 run histories (2026-11, RF-DETR nano and D-FINE S, patience 10, `smooth` 3,
  `min_delta` 0.001, anneal 5 for RF-DETR) under the old rule (extend while the training loss falls) and the
  new one (extend while the validation still improves). The old rule replayed to the recorded stop in all 13
  runs that converged; the 14th was stopped by hand. The replay uses the recorded epochs, so the earlier
  anneal's lowered learning rate, which usually gives the best epoch, is not in it.

The old rule extended 12 of them and spent 33% of all training time after the first stop point; the new one
extends 1 (`a39b`, whose F2 was climbing back at epoch 27) and would have ended the 14 runs 27,607 s of
84,610 s (32.6%) sooner. The kept (best raw) value is the same in 10 of 14 and at most 0.0051 lower (mean
0.0010). The training loss is not consulted by the new rule: a DETR's keeps falling long after its validation
peaked.

| run | model | metric | stop old (extended at; anneal) | stop new | best epoch | kept old / new | saved |
|---|---|---|---|---|---|---|---|
| d455 | rfdetr nano 384 | mAP | 68 (-; 63) | 68 (-; 63) | 52 | 0.6906 / 0.6906 | 0 s |
| f36e | rfdetr nano 640 | mAP | 51 (25; 46) | 30 (-; 25) | 35 | 0.6961 / 0.6910 | 1,691 s |
| ab70 | rfdetr nano 640 | mAP | 58 (33, 43; 53) | 38 (-; 33) | 22 | 0.7126 / 0.7126 | 1,628 s |
| 200c | dfine s 640 | mAP | 49 (20, 30) | 20 | 37 | 0.6245 / 0.6204 | 1,766 s |
| dd9c | dfine s 640 | mAP | 39 (19, 29) | 19 | 9 | 0.5966 / 0.5966 | 1,334 s |
| ccb7 | rfdetr nano 384 | mAP | 63 (38, 48; 58) | 43 (-; 38) | 39 | 0.7502 / 0.7502 | 3,434 s |
| cad6 | rfdetr nano 384 | F2 | 47 (22, 32; 42) | 27 (-; 22) | 11 | 0.6667 / 0.6667 | 3,030 s |
| 2fff | rfdetr nano 384 | F2 | 51 (19, 29; 46) | 24 (-; 19) | 34 | 0.6720 / 0.6672 | 4,084 s |
| df88 | rfdetr nano 384 | F2 | 55 (40; 50) | 45 (-; 40) | 30 | 0.7407 / 0.7407 | 1,050 s |
| 5dfd | rfdetr nano 384 | F2 | 48 (23, 33; 43) | 28 (-; 23) | 46 | 0.7285 / 0.7285 | 2,066 s |
| a39b | rfdetr nano 384 | F2 | 56 (27, 41; 51) | 46 (27; 41) | 54 | 0.7288 / 0.7285 | 556 s |
| dee4 | rfdetr nano 384 | F2 | 40 (-; 35) | 40 (-; 35) | 24 | 0.5251 / 0.5251 | 0 s |
| 4813 | rfdetr nano 384 | F2 | 50 (25, 35; 45) | 30 (-; 25) | 13 | 0.6368 / 0.6368 | 5,371 s |
| 4a15 | rfdetr nano 384 | F2 | 44, stopped by hand (33, 43) | 38 (-; 33) | 23 | 0.6304 / 0.6304 | 1,596 s |

## Related

- [Training runs](../training/train.md): *Data loader workers*, *Learned worker count*, *Memory commit check
  before a job*, *The convergence rule*
- [Training on an Apple M1 (2026-10)](training-m1-2026-10.md)
