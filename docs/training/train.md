# Training runs

How a training run turns your exported frames into a model: what a run needs (a family, the training
environment, memory), how to start one and set its epochs and learning rate, what happens in each stage, what
to do when it fails, and how long it takes. For anyone whose frames are reviewed and exported and who is about
to train.

## Quick path

1. Check that this machine can train: `blue-onyx-prism train capability` or the top of the Train tab
   ([Can this machine train?](README.md#can-this-machine-train)).
2. On the Train tab, tick a family and a size. Read its licence first: YOLO results are AGPL-3.0
   ([Families](#families)).
3. Leave the epochs, patience and learning rate fields blank: the run then uses the family's recommendation and
   stops by itself once it no longer improves
   ([Starting points and convergence](#starting-points-and-convergence)).
4. Read the memory and time estimates on the page (or `blue-onyx-prism train estimate`); on Windows the run
   also checks the memory commit before it starts ([Estimates](#estimates),
   [Memory commit check before a job](#memory-commit-check-before-a-job-windows)).
5. Queue the run and follow its stages; **Finish now** stops it after the current epoch and keeps the best one
   ([A run](#a-run), [Finish now](#finish-now)).
6. If it fails and its row offers **Retry export** (whenever a best checkpoint was saved, also for a run that
   died while training), use it ([Retry export](#retry-export)).
7. Compare the new model with the others and put it to use ([Trained models](trained-models.md)).

On the command line a run is `blue-onyx-prism train run`; every option is in
[the command reference](../reference/cli.md#blue-onyx-prism-train-run). The `training.*` keys are in
[the configuration reference](../reference/config.md#the-config-file).

## Families

| Family | Sizes | Trainer | Base weights | Licence of the result | Service family |
|---|---|---|---|---|---|
| YOLO26 | n, s, m, l, x | Ultralytics 8.4.227 | the model export's `model:yolo26<size>` `.pt` pins | AGPL-3.0 | `yolo26` (end-to-end `[1, 300, 6]`) |
| YOLO11 | n, s, m, l, x | Ultralytics | `model:yolo11<size>` | AGPL-3.0 | `yolo8` (`[1, 4 + C, A]`, NMS in the service) |
| YOLOv8 | n, s, m, l, x | Ultralytics | `model:yolov8<size>` | AGPL-3.0 | `yolo8` |
| RF-DETR | nano, small, medium, base, large | `rfdetr` 1.13.0 (its training stack) | Roboflow's COCO checkpoints (`train-base:rfdetr-<size>`, the package's own pins, SHA-256 checked) | Apache-2.0 | `rfdetr` |
| RT-DETRv2 | s (R18), m (R34), l (R50), x (R101) | transformers 5.26 `RTDetrV2ForObjectDetection` + `Trainer` | `PekingU/rtdetr_v2_r*vd` at pinned commits | Apache-2.0 | `detr` |
| D-FINE | s, m, l, x | transformers `DFineForObjectDetection` + `Trainer` | `ustc-community/dfine-*-coco` (COCO-only checkpoints) | Apache-2.0 | `detr` |

On Apple silicon YOLO, RF-DETR and RT-DETRv2 are offered and D-FINE is CUDA-only: its backward pass fails on
MPS (an MPS kernel issue; the same run passes on the CPU). See [Measured](#measured).

- **Not offered:** DEIMv2 (its licence now claims the weights), RF-DETR XL / 2XL (Roboflow PML,
  non-commercial), the D-FINE `obj2coco` / `obj365` checkpoints (Objects365 pre-training; its dataset terms
  are research-oriented, so the COCO-only checkpoints are the base instead).
- **AGPL:** a model trained from Ultralytics weights with Ultralytics' trainer is AGPL-3.0. Keep it for your
  own use, or publish it and the code that serves it under AGPL-3.0. The page shows this next to the family.
- **Exports:** every family exports a static ONNX through `scripts/export_model.py` (Ultralytics' exporter
  with `nms=False`; transformers + `torch.onnx` for the DETRs), stamped with `COREML_CACHE_KEY`. The run fails
  unless ONNX Runtime and PyTorch agree: top-20 scores within 1e-2, boxes within 0.5 px.
  - RF-DETR is exported through transformers' `RfDetrForObjectDetection` and also compared with the `rfdetr`
    package's own PyTorch model. That model runs on the encoder candidates in ONNX Runtime's order where the two
    orders differ only by ties (scores within `TIE_GAP`, 1e-3): RF-DETR gives the n-th candidate the n-th learned
    query, so two tied candidates that change places get other boxes though neither runtime is wrong. Its
    extra unnamed logit is cut off, so the service never reports a `class_<n>` label.
  - RT-DETRv2 and D-FINE heads are sigmoid per class with RGB 0..1 input (no normalization), which is the
    service's `detr` family. A 91-class list is refused: it would read as a COCO category-id head.
- **No float64 in an export:** every transformers export (RT-DETRv2, D-FINE, RF-DETR) fails when a float64
  tensor can enter its graph (`export_model.py` `check_no_float64`: inputs, outputs, initializers, constants,
  `Cast` to double, subgraphs).
  - Why: the ONNX Runtime the service ships for the CPU, DirectML and CoreML (1.24.4) has no float64 kernel
    for some operators (`Cos`), while the training environment's (1.32) has. A float64 graph would pass the
    comparison above and then fail to load on `ort:cpu`.
  - transformers computes the encoder's sine position embedding in float64. D-FINE's trace kept that as
    float64 `Range` / `Sin` / `Cos` nodes, so the export passes the grid size as plain numbers and the
    embedding lands in the graph as a float32 constant, the tensor PyTorch uses (`train_model.py`
    `baked_position_embeddings`; training is unchanged).
  - D-FINE models exported before this fix have those nodes: train them again to run them on `ort:cpu`.

### Class head initialization

The new model's class head has one row per class of the run. Rows of classes the base model knows (COCO names,
case-insensitive, with aliases such as `motorbike` -> `motorcycle`) start from the base model's row of that
class; new classes (`raccoon`, ...) start fresh. Without this, a 3-class fine-tune starts its whole class head
from scratch and needs many epochs to reach what the COCO model already detects. Each trainer does it its own
way:

- **Ultralytics**: the class branch's hidden width depends on the class count (`max(ch[0], min(nc, 100))`), so
  Ultralytics' own name remap can only copy the biases. The trainer builds the COCO-sized model instead, loads
  every tensor (708/708 for YOLO26n) and replaces only the last class conv of each scale (one-to-many and
  one-to-one heads) by one with a row per class.
- **RF-DETR**: its loader keeps the first `classes + 1` rows of the 91-wide head (COCO category ids), which
  would give class 0 the head of the unused category 0, class 1 person's, ... The trainer first reorders the
  base checkpoint's `class_embed` / `enc_out_class_embed` rows by category id.
- **transformers**: after `from_pretrained(..., ignore_mismatched_sizes=True)` the rows of `class_embed`,
  `enc_score_head` and `denoising_class_embed` (plus its padding row) are copied from the base safetensors by
  the base config's `id2label`.

Measured: on 1-epoch smoke runs the head init raised held-out AP50 from 0.000 to 0.572 for yolo26n
([Measured](#measured)).

## The training environment

A run trains in `<data root>/tools/train-env`, a second Python 3.13 environment beside the model export's
`tools/export-env`, built with the same trust model (see `src/resources/export/mod.rs`). The first run sets it
up; it is large, so it needs your consent:

- Size: about 450 MB download / 1.5 GB on disk on macOS; about 3 GB download / 6.5 GB on disk with CUDA. Over
  500 MB, so the first run needs `allow_large_downloads`, the page's confirmation box or `--allow-large`.
- What it installs: `tool:uv` (SHA-256 pinned), Python 3.13 installed by that uv, and the packages of one lock
  (`scripts/model-export/locks/train-*.txt`), installed with `--require-hashes --no-deps --only-binary :all:`;
  PyTorch from the PyTorch CUDA index for the CUDA locks (`--torch-backend cu126|cu130`).
- Locks: `train-macos-arm64.txt`, `train-cu126-windows-x86_64.txt`, `train-cu126-linux-x86_64.txt`,
  `train-cu130-windows-x86_64.txt`, `train-cu130-linux-x86_64.txt`, generated from
  `scripts/requirements-model-train.txt` with `scripts/model-export/gen_train_locks.sh <pinned uv>`. All five
  are resolved with uv's cross-platform resolution (`--python-platform`), last on Windows.
  An earlier `train-cu126-windows-x86_64.txt` (Python 3.11) was installed and trained on a GTX 1070 Ti (Pascal,
  `sm_61` in `torch.cuda.get_arch_list()`; YOLO26n and RF-DETR nano ran end to end); the Linux and `cu130`
  locks have not been installed on a machine yet.
- Contents: torch 2.14.1 / torchvision 0.29.1, ultralytics 8.4.227, transformers 5.26.0, accelerate 1.16.0,
  rfdetr 1.13.0 with its training extra except `roboflow`, onnx, onnxruntime, onnxslim; for the footage import
  and auto-labelling PyAV 19.0.2 (`av`) and yt-dlp 2026.11.23. The shared pins match the
  export environment, so a trained model is exported like a downloaded one.
  - 2.14 is the last PyTorch with CUDA 12.6 builds and Pascal kernels: 2.15 ships `cu132` / `cu134` only,
    Turing and newer. The weekly upstream check reports a torch / torchvision release only once it has wheels
    on `cu126` and `cu130`.
  - `roboflow` is left out because it is only for uploading to Roboflow and pins a second OpenCV build that
    would overwrite Ultralytics' `cv2`.
- Shared with the export: uv, `tools/python`, the uv cache and the Ultralytics `.pt` files
  (`tools/export-weights/<name>`). The environment is built under the export lock, so an export and a training
  setup never run uv at the same time.
- One at a time: a run holds `tools/.train.lock`, so one training runs at a time across processes while
  exports go on. The same queue runs the imports and auto-label runs (one GPU job at a time,
  `tools/.train.lock` across processes); their records are in `<training dir>/tasks.json`. The records
  (`runs.json`, `tasks.json`) have one writer: the queue that holds `<training dir>/.queue.lock` (see
  [Training commands](../reference/cli.md#training-commands)).
- Other base weights: `tools/train-weights/<family>-<size>`. Settings and caches of the libraries:
  `tools/train-config` (`YOLO_CONFIG_DIR`, `HF_HOME`, `TORCH_HOME`, `MPLCONFIGDIR`, `RF_HOME`).
- Offline: `YOLO_OFFLINE=1`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`; the child starts from an empty
  environment (the export's allow-list). The scripts are embedded in the binary and written to
  `tools/train-work` before each run.

**Remove training environment** (page) or `train remove-env` deletes `train-env`, `train-weights`,
`train-config`, `train-work` and `tools/uv-cache`. uv and Python stay for the export.

- `tools/uv-cache`: a finished setup deletes the cache, so what is left there is a failed or cancelled setup's
  download, up to about 3 GB with CUDA. The daily storage sweep also deletes such a cache once it is a day
  old, and the Storage card's Clear at once, both only while no export or setup holds
  `tools/.model-export.lock`.
- The Config page's *Remove export toolchain* deletes uv and `tools/python` too. The training environment is
  then downloaded and rebuilt on the next run (an environment whose base Python is gone counts as not
  installed).
- Both are refused while a training, import, auto-label, dataset check, environment setup or export runs, in
  the service or in a `train` / `fetch` command (they hold `tools/.train.lock` or `tools/.model-export.lock`;
  the removal holds both while it deletes, and the page's button also waits for the service's queue to be
  empty). The two lock files stay.

**Extending it**: add the packages to `requirements-model-train.txt`, regenerate the locks and extend the
scripts' `--self-check`. The environment's marker records the lock's name and SHA-256, so every existing
environment is rebuilt once with the new packages (the import / auto-label packages were added this way: about
40 s on the M1 from the uv cache).

## Starting points and convergence

With nothing typed in, a run starts from the family's recommendation (`recipe::recommended`, shown beside each
family on the page). With early stopping on, **epochs is a cap**: the run normally ends sooner.

| Family | Epochs (cap) | Patience | Min epochs | Min delta | Smoothing | Learning rate |
|---|---|---|---|---|---|---|
| YOLO26 / YOLO11 / YOLOv8 | 100 | 15 | 10 | 0.001 | 3 epochs | the trainer's |
| RF-DETR | 100 | 10 | 10 | 0.001 | 3 epochs | 1e-4 (rfdetr's default); 5e-5 below 1000 unique training frames |
| RT-DETRv2 / D-FINE | 80 | 10 | 10 | 0.001 | 3 epochs | 1e-4 |

**Config.** `training.epochs` and `training.patience` are unset by default: unset means the family's
recommendation, a number overrides it for every family. The CLI's `--epochs` and `--patience` and the page's
blank fields follow the same order: the typed value, else the config, else the recommendation. A config
written by an older version that has `epochs: 50` (the old default, which every save wrote out) reads as
unset.

**Small validation splits.** With fewer than 50 validation images a **recommended** patience doubles (10 ->
20, at most the epochs; `recipe::SMALL_VALID_IMAGES`), because the metrics of so few images jump by several
points between epochs.

- A typed patience (form, `--patience`, `training.patience`) is never changed.
- The rule counts the frames validation really got: whole camera days can land under 50 in a pool that has
  more frames.
- The first lines of the train stage in `train.log` say which applied, e.g. `# convergence: 16 validation
  images (< 50): patience 20 instead of 10; mAP averaged over the last 3 epochs`.

**How much data.** Ultralytics' best-case targets are at least 1500 images and 10,000 instances per class, and
varied images (different lighting, weather, cameras) matter more than their count
(<https://docs.ultralytics.com/yolov5/tutorials/tips_for_best_training_results>); Frigate+ asks for at least
100 verified images per camera (<https://docs.frigate.video/plus>). Fewer still trains, but expect a noisy
held-out AP.

Sources of the starting points: the Ultralytics fine-tuning guide (patience 10-20 when fine-tuning) and the
`cfg` reference (<https://docs.ultralytics.com/guides/finetuning-guide>,
<https://docs.ultralytics.com/usage/cfg>); the RF-DETR training docs (100 epochs, lr 1e-4, effective batch 16,
early stopping patience 10 and min delta 0.001, <https://rfdetr.roboflow.com/learn/train/>). RT-DETRv2 and
D-FINE converge in fewer epochs from COCO weights. Fine-tuning trains **all layers** (no frozen backbone):
<https://docs.ultralytics.com/yolov5/tutorials/transfer-learning-with-frozen-layers>.

### Learning rate settings

1. On the Train tab, the Advanced section has a **Learning rate** field. Empty = the family's default; the
   placeholder follows the ticked family (`data-default-lr` on each size checkbox).
2. *Advanced* also has **LR schedule** (default, cosine, linear, step) and **Final LR factor** (the last
   epoch's rate as a share of the starting one, 0-1).
3. Blank fields fall back to `training.lr`, `training.lr_schedule` and `training.lr_min_factor` (prefilled on
   the page), else to the family's default. A stored schedule or factor a family does not take is skipped for
   that family (`TrainingConfig::apply_lr`).

`train run` takes `--lr`, `--lr-schedule` and `--lr-min-factor` the same way. The job passes `--lr-scheduler`
/ `--lr-min-factor` to the script only when one is set, so each trainer otherwise keeps its own.

| Family (trainer) | Learning rate | Schedules (default first) | Final factor (default) |
|---|---|---|---|
| YOLO26 / YOLO11 / YOLOv8 (Ultralytics) | auto: the optimizer picks (AdamW `0.002 * 5 / (4 + classes)` up to 10,000 iterations, else MuSGD 0.01); a typed rate uses AdamW | linear, cosine (`cos_lr`) | 0.01 (`lrf`) |
| RF-DETR (rfdetr) | 1e-4, 5e-5 below 1000 unique training frames; encoder 1.5x | cosine, step (rfdetr's own x0.1 after epoch 100) | 0.1 (the cosine's end and the anneal's) |
| RT-DETRv2 / D-FINE (transformers) | 1e-4 | cosine, linear | 0 (`cosine`; a factor above 0 is `cosine_with_min_lr` with `min_lr_rate`, transformers 4.38+, pinned 5.26.0) |

- A schedule a family does not take is refused when the run is queued, with the allowed ones in the message
  (`recipe::lr_schedule_error`); so is a factor above 0 with transformers' linear schedule (it always ends at
  0).
- With RF-DETR's step schedule the factor only ends the anneal before a convergence stop.
- `train.log` names everything: `# lr: ...; schedule linear (default), final factor 0.01 (default)`.

**RF-DETR learning rate and schedule.**

- The trainer passes `lr_scheduler="cosine"` with `lr_scheduler_kwargs={"min_factor": 0.1}`
  (`--lr-scheduler cosine|step`, `--lr-min-factor`): rfdetr's managed cosine decays from the learning rate to
  0.1x of it over the planned epochs (its total steps are Lightning's `estimated_stepping_batches`), after its
  warm-up.
- With no learning rate typed and fewer than 1000 unique training frames (`recipe::SMALL_TRAIN_IMAGES`), an
  RF-DETR run uses lr 5e-5 and encoder (backbone) lr 7.5e-5 instead of rfdetr's 1e-4 / 1.5e-4. Balancing and
  public-mix repeats count once, so 423 frames repeated to 1,019 lines are 423.
- A typed lr is used as is, with an encoder lr of 1.5x it (`TrainRecipe::effective_lr`, `--lr` /
  `--lr-encoder`).
- `train.log` says which applied, e.g. `# lr: 0.00005, encoder 0.000075 (312 unique training frames < 1000:
  lower than RF-DETR's default 0.0001 for small datasets); schedule cosine (default), final factor 0.1
  (default)`.
- An rfdetr that does not take these options trains without them (logged).
- Why cosine: rfdetr 1.11 defaults to a *step* schedule that drops the learning rate x0.1 only after epoch 100
  (`lr_drop`). The convergence rule usually stops before, so the rate never decayed (run
  `20261031-025744-2a83` stopped at epoch 93).

### The convergence rule

One rule decides when every trainer stops (`Convergence` in `scripts/train_model.py`; its display twin is
`progress::convergence_run`, parity-tested). The trainers' own early stopping is switched off, so only this
one decides:

1. **The value** is the **selected metric** (see [*Select best by*](#select-best-by); by default the
   validation **mAP50-95**, else mAP50 when the trainer reports no mAP50-95, averaged over the classes with at
   least 20 validation boxes, or over every class when none has), **averaged over the last `smooth` epochs**
   (3; fewer at the start; `--smooth 1` = each epoch's value).
2. **An improvement** is a mean above the best mean so far by more than `min_delta` (0.001).
3. A **stop point** is reached once `epoch >= min_epochs` (10) and `patience` epochs passed since the last
   improvement.
   - `patience` 0 turns it off (the run trains all its epochs).
   - It may not exceed the epochs, and a patience that is not below the epochs never fires (a warning says
     so).
4. At a stop point the run **goes on while the validation is still improving**. Over the last `patience`
   epochs, the mean of the later half of the smoothed values (n / 2 epochs; an odd middle one counts in
   neither; epochs without a value are skipped) must be more than `min_delta` above the earlier half's
   (`metric_rising`; fewer than 4 values = not rising).
   - A stop point means no new best for `patience` epochs, so this is a curve climbing back after a dip, not
     one still setting records.
   - The countdown then restarts there (the next stop point is `patience` epochs later, or sooner past a
     gain), at most 2 times (`MAX_EXTENSIONS`) and never at the last epoch; otherwise it stops.
   - The training loss is not consulted: a DETR's keeps falling long after its validation peaked.
   - The script prints `@train {"event":"converge_point","epoch":E,
     "best_epoch":B,"best":v,"rising":true,"value_from":a,"value_to":b,"extension":n,
     "next_check":E+patience}`.
   - The Train tab shows "Early stop reached at epoch 15 (best epoch 5, mAP 0.835; the selected metric's name
     when it is not mAP); validation still improving (mAP 0.786 -> 0.791). Continuing to epoch 25." with
     **Stop now and keep epoch 5** (the Finish now action) and **Continue** (hides the notice; the run goes on
     by itself, so an unattended run never waits).
   - Records written before this rule extended on a falling training loss (`loss_falling`, `loss_from`,
     `loss_to`; read and ignored).
5. **Anneal, then stop** (RF-DETR, `--anneal N`, 0 = off for the other trainers, whose schedules already
   decay): the first stop point that would stop (no extension left or the validation no longer improving,
   before the last epoch) instead trains `N` more epochs, at most up to the epochs, with a lowered learning
   rate, then stops ("converged").
   - Stop points during the anneal are ignored; Finish now still stops at once.
   - `N = max(5, ceil(patience / 2))` with early stopping on (`TrainRecipe::anneal_epochs`; 5 for the
     recommended patience 10, 10 for a doubled 20), in the `# convergence:` line of `train.log`.
   - The script bends rfdetr's per-step `LambdaLR` from its current factor f0 down to `--lr-min-factor` (0.1)
     along a half cosine over those epochs' optimizer steps (never above the schedule; `bend_lambda_lr`,
     tested with a stand-in scheduler); another scheduler is logged and only anneals-then-stops.
   - It prints
     `@train {"event":"anneal","epoch":E, "until":U,"best_epoch":B,"best":v,"rising":f,"extensions":n}` and
     the page shows "Early stop reached at epoch E (best epoch B, mAP v). Lowering the learning rate until
     epoch U, then stopping." (with Stop now / Continue) and "lowering the learning rate until epoch U, then
     stopping" in the run's progress line.
   - The best checkpoint is still the one exported, usually one of the annealed epochs.
6. The **best checkpoint** (highest raw value of the selected metric, not the smoothed one; the earliest epoch
   on a tie) is exported, not the last: Ultralytics `best.pt`, RF-DETR `checkpoint_best_total.pth`, and for
   RT-DETRv2 / D-FINE (transformers) the best model state, which is restored in memory before the export (the
   log names the exported epoch).

**Why a smoothed value.** A single noisy peak no longer starts the countdown: run `20261030-010233-b69d`
(RF-DETR nano, 16 validation images) stopped at epoch 15 on its epoch-5 peak with the raw value, while its
3-epoch mean still gained at epochs 7, 9 and 15.

Measured: replayed on 14 run histories, the rule would have ended the runs 32.6% sooner than the earlier rule
that extended on a falling training loss, keeping the same best value in 10 of 14 ([Measured](#measured)).

### Select best by

The Train tab's Advanced **Select best by** dropdown (`training.select_metric`, `train run --select-metric`,
the script's `--select-metric`; none of them set = `map`) picks the metric a run optimizes. It decides both
which epoch's weights are exported and the convergence rule's value, so a run never stops on mAP while
selecting on something else. The one list with labels and hints is `recipe::SELECT_METRICS`.

| Id | Metric | What it does |
|---|---|---|
| `map` (default) | mAP 50-95 | Average precision over IoU 0.5-0.95, per class: rewards finding objects and tight boxes |
| `map50` | mAP 50 | Average precision at IoU 0.5: finding objects counts, exact box fit does not |
| `f1` | F1 | Weighs catching objects and false alarms equally |
| `f2` | F2 | Favours catching objects over false alarms |
| `f0_5` | F0.5 | Favours fewer false alarms over catching objects |
| `iou` | Mean IoU | Box tightness of the matched boxes only: **it ignores missed objects, so it can prefer a model that misses more** |

- `f1`, `f2` and `f0_5` are macro averages over the classes at the one confidence threshold that maximizes
  that average, so they are not person or vehicle specific.
- `iou` is pooled over the matched boxes of all classes, at no threshold.
- All are on a 0..1 scale, so `min_delta` stays 0.001.

**A small validation split makes any choice noisier**: F-beta and IoU take the best threshold of few objects,
and a single box moves them. Whatever a run selects by, **the held-out benchmark stays the number to trust**;
compare two runs that differ only in this setting there (the Comparison card shows "best 12 by F2" and warns
when runs of a group were selected by different metrics).

**Only well-supported classes count.** Every choice but `iou` is averaged over the classes with at least 20
boxes in the validation split (`MIN_CLASS_BOXES` in `train_model.py`, twin of the benchmark's
`metrics::MIN_CLASS_GT`, parity-tested).

- The rare classes are still reported per class (`class/<name>/ap50`, `class/<name>/ap`,
  `class/<name>/recall`; the Train tab's per-class table marks them "too few to judge").
- When no class has 20 boxes, the average is over every class with boxes, as the trainer reports it.
- Why: a plain macro average let one box decide. Run nano-5's validation had car 428, person 34, truck 7,
  bicycle 1, motorcycle 1 and cat 1 boxes, so its F2 and mAP50 moved about 1/6 whenever a single bicycle or
  cat box flipped (0.459 -> 0.635 at epoch 3; nano-4 0.736 -> 0.531 at epoch 36), and the best epoch and the
  stop point followed that noise.

**How the classes are decided.** The script decides them once, at the first validation (`Selection.decide`,
from the boxes per class its matching saw):

- It logs "selecting by F2 over car, person (>=20 validation boxes each); too few to judge: truck 7, bicycle
  1, motorcycle 1, cat 1" and prints
  `@train {"event":"support","min_boxes":20,"boxes":{"car":428,...},"classes":["car","person"],"fell_back":false,"key":"f2_sup","reason":null}`.
- `key` is what the run selects by from then on: `map_sup`, `map50_sup`, `f1_sup`, `f2_sup`, `f0_5_sup` (the
  averages over `classes`, `class_metrics`), or with `fell_back` (and for `iou`) the metric's own all-class
  value.
- `map_sup` averages the trainer's own per-class AP 50-95 (Ultralytics `validator.metrics.box.all_ap` by
  `ap_class_index`, torchmetrics `map_per_class`, rfdetr's `val/AP/<name>` with `log_per_class_metrics=True`);
  without it `map_sup` falls to `map50_sup`, as `map` falls to `map50`.
- `map50_sup` is the script's own AP50 per class (`ap_from_matches`, 101-point COCO interpolation, at most 100
  detections per image and class: the benchmark's `average_precision` and `MAX_DETS`, parity-tested bit for
  bit).
- The F values are the script's sweep (`pr_sweep`, `fbeta_sweep`) over the same rows, all from one greedy
  IoU-0.5 matching of the validator's own predictions (`ClassMeter`, fed by the hooks that also give the mean
  IoU).
- The service reads the event (`progress.support`, kept in the stored record) and `TrainProgress::rule_key`
  follows the same key, so `progress.best`, the countdown and the notices ("best epoch 12, F2 (≥20) 0.734")
  agree with the script; the page says "by F2 over car, person".

**How each trainer follows it** (`Selection` and `pick_metric` in `train_model.py`). Only a run whose key is
`map` (mAP over all classes: no class has 20 boxes, or after a fall-back) keeps the trainer's own choice;
`map_sup` goes the same way as any other metric:

- **Ultralytics**: `NightTrainer.validate` restores `best_fitness` after Ultralytics' `validate` and applies
  the same comparison to the selected value, computed there from `validator.metrics.box`, the class averages
  and a peek at the IoU data (`on_fit_epoch_end`, which reports them, runs later). `best.pt` follows it, and
  `conv.step` gets the same number. `save_model` also writes on a tie, so a tie returns a fitness a hair below
  the best: the earlier epoch stays, as in the rule. Ultralytics' own stopper never fires (its patience is
  above the epochs), and a NaN mAP fitness stays Ultralytics' NaN recovery's.
- **RF-DETR**: `BestModelCallback` writes `checkpoint_best_total.pth` and knows only mAP / mAR. For its
  `on_validation_end` (after the first validation's decision) the script hands it a view of the trainer whose
  `callback_metrics` has the selected value (same dtype and device) under `monitor` and `_monitor_ema`.
  - The real metrics are never changed, so nothing reaches `metrics.csv`, the epoch event or the `map`
    columns.
  - With EMA (rfdetr's default) validation scores only the EMA model, the sweep, the per-class matching and
    the IoU included, and the EMA track is the only one.
  - rfdetr's high-water mark starts at 0.0 with a strict `>`, and it would backfill the final weights if
    nothing beat it; a run on another key starts it at -1, so a metric of exactly 0.0 at every epoch keeps
    epoch 1, as the rule and the page say. (A run on `map` keeps rfdetr's behaviour: all-zero mAP exports the
    final EMA weights.)
  - Why a view: writing into `trainer.callback_metrics` itself, as rfdetr's `smooth_alpha` does, has no
    effect. Lightning's property refreshes that dict from the logged results on every read until the
    validation loop resets them, and `val/ema_mAP_50_95` is logged.
- **RT-DETRv2 / D-FINE**: the rule's `improved` already keeps the weights, so only the value changes.

**Missing values and fall-back.**

- An F or the IoU missing at an epoch means nothing matched and counts as 0.0, the `_sup` ones too
  (`pick_metric`, Rust twin `progress::rule_values_by`).
- If the source itself failed (the F-beta sweep raised, a changed library internal took the IoU or per-class
  hook, or rfdetr's callback cannot be wrapped), the script logs it once, prints
  `@train {"event":"select_fallback","metric":"f2_sup","epoch":E,"reason":"..."}` and selects by mAP over all
  classes for the whole run; it never fails a run for this.
- Values on another scale cannot be compared, so the rule and the trainer's best start again at epoch E, and
  the page's best epoch and settings line follow.
- `progress.best`, the Best tile, the "best epoch" text and the Stop now / Continue notices follow the
  selected key.
- Records from before the setting read as `map`, records from before the support rule (no `support`) as the
  metric's all-class value.

### Finish now

A run in its train stage can be stopped after the current epoch, keeping the best checkpoint (it then exports,
installs and benchmarks as usual):

- the **Finish now** button beside Cancel on the Jobs tab (loopback / admin, like Cancel; a paused run is
  resumed first), or
- create the file `<run dir>/work/stop-request` (the run dir is `<training dir>/<run id>`, see `train list`).

The trainer checks the file after each epoch; a stale one is removed before training starts. A request made
during an attempt that then runs out of memory and restarts holds for the restart, which stops after its first
epoch (the log says "finish requested: the retry stops after its first epoch"). Ctrl-C in the CLI
cancels all runs of the command instead, and the one in training makes no model.

**The `stop` event.** When the rule (or the stop file) ends training the script prints
`@train {"event":"stop","reason":"converged"|"finish","epoch":N,"best_epoch":B,"best":v,"rising":f,"extensions":n,"anneal_until":U|null}`.
The log line says why: "validation no longer improving", that the extensions or epochs ran out, or that the
learning rate was lowered for N epochs after the stop point. The page shows "best epoch B, M epochs without
improvement (stops at patience P)" while training and then "converged at epoch N (best B)" or "finished on
request at epoch N (best B)"; `train run` prints the same in its progress lines.

### Following a run's progress

**On the page** the metrics view shows:

- a Learning rate tile (the current rate with its change from the previous epoch) and an LR curve once the
  history has `lr`;
- a Convergence tile ("since best 4 / 10, stops at epoch E", the anneal or extension when active; hidden with
  patience 0);
- the finish time under Time left;
- a run settings line (GPU, batch and input size, learning rate and schedule, cap and patience, "selected by
  F2" when the metric is not mAP, seed, scene, workers);
- an overfitting hint when the validation loss rises while the training loss falls.

The per-epoch metrics themselves are described in [Trained models](trained-models.md).

**Live learning rate.** Every `batch` event carries `lr`, the main parameter group's current rate (None when
unreadable):

- Ultralytics: the non-bias group with the lowest base rate. In 8.4 `build_optimizer` orders weight / bn /
  bias groups and MuSGD adds a x3 copy for the class heads; the bias group falls from `warmup_bias_lr` 0.1
  during warm-up, so it is never the one shown.
- rfdetr: the first group (the head, at `lr`; the backbone and decoder groups are scaled).
- transformers: `lr_scheduler.get_last_lr()`.

Ultralytics' epoch event also has that rate as an explicit `lr`, which wins over `lr/pg0` (a raw key that is a
canonical id itself wins over the trainer's aliases of it, `progress::TrainProgress::merge`).

**Progress fields** (`runs[].progress` of `GET /v1/train`, all absent / null on older records):

| Field | Meaning |
|---|---|
| `lr` | The latest batch event's rate, else the latest epoch's `lr` |
| `stop_epoch` | The epoch the convergence rule stops after when nothing improves from now on; null while early stopping is off and after a stop |
| `batch_size`, `imgsz` | The start event's, the job's halved batch before it after an out-of-memory retry |
| `settings` | `lr` / `lr_encoder` (null = the trainer's own), `lr_schedule` and `lr_min_factor` in effect, `select_metric` (absent on older records: `map`), `epochs`, `patience` in effect and `patience_doubled` (a small validation split), the requested `batch`, `workers`, `seed` (a seed repeat's), `scene` (`all`, `night+ir`, ...) and `gpu` (its name) |
| `select_fallback` | `{metric, epoch, reason}`, absent normally: the selected metric's source failed and the run went on by mAP |

The stage text ends with `lr 2.3e-4`.

## A run

A queued run goes through eight stages; the page and `train run` show them with percent and ETA:

1. **setup**: uv, Python, the lock's packages, on Windows the Visual C++ runtime check (the export's code).
2. **self-check**: `train_model.py --self-check` imports the trainer and reports what PyTorch sees; a CUDA run
   also launches a test kernel, so a driver or kernel problem fails here in seconds
   ([Self-check](#self-check)).
3. **weights**: the base weights (and the public subset), SHA-256 checked.
4. **dataset**: assembled as described in [Dataset export](export.md). A Cancel here stops between frames and
   removes the half-written `<run>/data` (a stop for process exit leaves it, like `work`).
5. **train**: `train_model.py` trains, then exports and checks the ONNX; a failure at any later point keeps
   `<run>/work`, see [Retry export](#retry-export). Progress, out-of-memory restarts and memory:
   [The train stage](#the-train-stage).
6. **install**: `<name>.onnx`, `<name>.yaml` (class names, family, size) and `<name>.provenance.json` into the
   models folder, or the folder given in *Install the model in* / `--install-dir`
   ([Install](#install-register-and-benchmark)). The checkpoints in `<run>/work` are deleted.
7. **register**: the same code as `add-model` adds the model to the config, disabled (enable it, or use one of
   the actions on the [Trained models](trained-models.md) tab, which also enable it).
8. **benchmark**: the regular benchmark on the held-out `dir:` set
   ([Benchmark](#install-register-and-benchmark)). A failed benchmark is reported but keeps the model.

Cancel kills the process tree. On Unix the trainer exits when the service process is gone; on Windows the job
object does it.

### Self-check

A passed check is recorded in `tools/train-env/.prism-self-check.json` (per trainer and device, written
atomically). A later run skips the separate process (about 13 s of imports) when nothing it checked changed
and the check is under 12 hours old (`self_check::MAX_AGE`: a driver can change under an unchanged
environment). What it checked:

- the environment's marker and Python executable (bytes, size, time);
- the embedded training and export scripts (SHA-256);
- the GPU as described, the platform and the build.

The log then says `self-check skipped (unchanged since <time>: ...)`. Any doubt runs it (no or a damaged
marker, another fingerprint, a time in the future), and a training process that fails forgets the pass, so the
next run checks again. The dataset check's folds are training runs: its first fold checks, the others skip.

### The train stage

**Progress.** Every event is one stdout line `@train {json}`: `start`, `batch`, `epoch` with loss and
validation mAP50 where the trainer reports it, `eval`, `phase`, `done`. `epoch` / `eval` also carry every
scalar metric (see [Trained models](trained-models.md)); a NaN or infinite value is written as `null`, since a
bare `NaN` is no JSON and the line would be lost. Everything else goes to `<run>/train.log`, capped at 20 MB
for the whole file, a retry export's lines included; the cut is noted once.

**Failures with their own message.** Out of GPU memory, missing kernels and unusable images get their own
messages (lower the batch or input size, ...); other failures go through the export's classifier.

**Out of GPU memory before 3 finished epochs** restarts the training at half the batch (down to 1, at most 3
restarts).

- The log, the stage text and `describe()` say "out of GPU memory at batch 16, retrying with batch 8".
- The run record and the provenance keep the batch that trained.
- RF-DETR keeps its effective batch 16 through gradient accumulation (`grad_accum_steps = 16 / batch`), so a
  smaller batch only costs speed.
- A run out of memory restarts only while that costs little: not once training ended, and not after 3 finished
  epochs when a checkpoint exists. It then fails with the checkpoint kept, and the row offers the best epoch
  so far ([Retry export](#retry-export)).

**On macOS** the trainer runs with `PYTORCH_MPS_HIGH_WATERMARK_RATIO=1.0` and
`PYTORCH_MPS_LOW_WATERMARK_RATIO=0.8` (unless the service's environment sets them). MPS may otherwise allocate
1.7x its recommended working set, more than the RAM of a 16 GB Mac, and an oversized batch then swaps for half
an hour before it fails (run `20261027-071956-7f1c`: RF-DETR nano 384, batch 16, 35 min for 148 images, then
out of memory). With the cap, batch 16 fails in about a minute and the retry takes over.

### Data loader workers

The number of data loader worker processes (`--workers`) is set when training starts:

- macOS: none.
- Elsewhere: all cores but one (1 to 8).
- Windows: also at most the smaller of two memory bounds, read when training starts, each down to 0 (data
  loaded in the training process: slower, never short of memory):
  - commit: `(free commit + growable paging file - 8 GB) / (1.4 GB x loaders)`;
  - RAM: `(available RAM - 2.6 GB - 2 GB) / (0.75 GB x loaders)`.
- `training.workers` in the config forces a count (0 = none; absent = automatic).
- The automatic count is that limit, or less once earlier runs of the machine and recipe showed fewer were as
  fast ([Learned worker count](#learned-worker-count)); the next line of `train.log` says which.

The decision is the first line of the train stage in `train.log`, naming each bound: `memory: commit 23.3 GB
limit (can grow to 38.3 GB), 5.4 GB free, RAM 7.6 GB free -> 2 data loader workers (cores allow 5, commit 4,
RAM 2)` (no "can grow" for a fixed paging file).

**How the bounds are counted.**

- The commit limit is RAM + paging files. A paging file whose maximum is above its current size (registry
  `PagingFiles`, e.g. `c:\pagefile.sys 2935 24576`: initial 2.9 GB, maximum 24 GB) is grown by Windows on
  demand, so what it can still grow by counts: maximum less current size (the commit limit less RAM), capped
  by its drive's free space less 16 GB.
  - The 16 GB margin: the paging file is usually on the system drive, which may hold Blue Iris's recordings;
    an auto-label job once grew it to its maximum and left 236 MB free.
  - A system-managed file (`?:\` or sizes `0 0`) may grow to 3 x RAM (at least 4 GB); a fixed one (initial =
    maximum) adds nothing, and so does any failed read.
- RAM: a commit the paging file backs still pages. The trainer keeps ~2.6 GB in RAM, each worker ~0.75 GB, and
  2 GB are left over.
- On Windows every worker is a spawned Python that imports PyTorch (~0.9 GB commit for the import, ~1.4 GB per
  worker while training; the RF-DETR nano 384 trainer process itself commits ~8 GB, hence the 8 GB reserve).
- The validation loader's workers stay alive beside the training loader's: `loaders` is 2 for RF-DETR and
  transformers (both loaders persistent) and 3 for Ultralytics (its validation loader gets twice the workers).
- Elsewhere neither bound applies (Linux overcommits and forks its workers).

Should a run still run out of host memory, the retry halves the workers
([Out of system memory](#out-of-system-memory)).

Measured: on a GTX 1070 Ti box with 16 GB RAM and a growable 24 GB paging file, RF-DETR nano 384 at batch 8
ran 32% faster with 2 workers than with 0, and 4 workers were no faster and then ran out of memory. The rule
gives that box 2 with 7.6 GB of RAM available (commit alone would allow 4, the RAM bound 2; with 6 GB
available, 0); the old rule, the free commit only with a 6 GB reserve, gave 0 in 19 of 21 runs
([Measured](#measured)).

### Memory commit check before a job (Windows)

Auto-label, the overlap check, the dataset check, an import's SigLIP 2 selection and every training run check
the memory commit before their first Python process (`training/commit.rs`). A job is refused when its
estimated peak plus 1 GB kept spare (`COMMIT_SLACK_BYTES`) is more than the free commit plus what the paging
files may grow by, counted with the same 16 GB drive margin as the
[data loader workers](#data-loader-workers). The refusal says what happened, why and what to do. For example:

`this auto-label run needs about 10.0 GB of memory commit (PyTorch and RF-DETR L 2.6 GB + SAM 3 6.4 GB, 1.0 GB
kept spare); 5.0 GB is free and the paging file on C: can grow only while 16 GB stays free there (15.2 GB free
now). Free space on C:, put the paging file on another drive, or turn off SAM 3 (or label with a trained
model, --with-model), then start the job again. To start it anyway, tick Start anyway beside its preview, or
pass --ignore-memory-check.`

- A fixed or full-size paging file, or none, gets its own reason and advice.
- The memory is read when the job starts, not when it is queued; a refused job fails with that message as its
  error and nothing written.
- The previews say so first, as "would be refused if it started now": `train autolabel --dry-run` and the
  Auto-label tab's preview, `train refine --dry-run` and the Refine tab's preview, `train overlaps --dry-run`
  and the Review tab's *Suggest overlaps* confirmation.
- Linux and macOS are never checked (no fixed commit limit), and a reading that fails (the commit, the RAM,
  the registry's paging files or a drive's free space) refuses nothing: the job then runs as it did before the
  check.
- Why: Windows grows a paging file in jumps of about 2 to 5.5 GB as the commit charge nears the limit. On the
  development box (Windows) an auto-label run (SAM 3 + RF-DETR L + Qwen3-VL 2B + SigLIP 2) grew
  `c:\pagefile.sys` to its 24 GB maximum and left C:, which holds Blue Iris's recordings, with 236 MB free.

**Start anyway.** Where a preview shows the refusal (the Auto-label preview, the Refine tab's preview, the
Review tab's *Suggest overlaps* answer, the Train tab's *Before you train*), an unticked checkbox "Start
anyway: this job may grow the paging file into the last 16 GB of C:" appears beside it (only then).

- On the command line it is `--ignore-memory-check` (`train autolabel`, `train overlaps`, `train refine`,
  `train import`, `train run`).
- It is the job's own `ignore_memory_check` request field, kept with the queued task or run (the memory is
  judged when it starts), never a config key and not part of what runs compare by.
- An overridden job starts and logs one warning with the same numbers (`memory check overridden: ...`, in the
  service log and the job's log, `train.log` for a run); a task's summary ends "the memory check was
  overridden (Start anyway)".
- The import page has no preview of its own memory, so an import overrides by the form field or the flag only.

**Training runs** are checked at the start of each run (each seed and each model of a queue at its own),
before the environment's tools, the self-check and the trainer: 8.0 GB (`MAIN_COMMIT_RESERVE_BYTES`, the
measured trainer) plus 1 GB spare, plus 1.4 GB per worker per loader only when `training.workers` forces a
count (automatic workers are fitted to what is left by the rule above). A refused run fails with the message
and keeps its record. The dataset check's fold runs are covered by the check's own test before its first fold
and not judged again; an export retry (`train retry-export`) trains nothing and is not checked.

| Job | Estimated peak commit | Where the figure comes from |
|---|---|---|
| Python, PyTorch, CUDA and RF-DETR L (every labelers run, the overlap check, the closer look) | 2.6 GB | measured (the overlap check) |
| + SigLIP 2 (with two or more animal classes, as the script loads it) | 2.0 GB | measured: RF-DETR L + SigLIP 2 took about 4.6 GB at load, flat over 220 frames |
| + SAM 3 | 6.4 GB (2 x its checkpoint) | estimate above a measured lower bound: SAM 3 + RF-DETR L was killed while still loading at >= 7.6 GB (5.0 GB beyond the base) |
| + MM-Grounding-DINO, + Qwen3-VL | 2 x the checkpoint (tiny 1.3 GB, Qwen3-VL 2B 7.9 GB) | estimate, not measured |
| Dataset check (fold training) | 8.0 GB, plus 1.4 GB per worker per loader when `training.workers` is set | the measured trainer (`MAIN_COMMIT_RESERVE_BYTES`); automatic workers are chosen to fit |
| Import, SigLIP 2 selection | 4.6 GB | counted as the measured RF-DETR L + SigLIP 2 run; `--select dhash` loads no model |

The default auto-label run is about 13.8 GB, SAM 3 + RF-DETR L + Qwen3-VL 2B + SigLIP 2 about 19 GB. What that
means on a box with little free commit, job by job, is in [Measured](#measured).

### Out of system memory

**Out of system memory** (`[WinError 1455]` "the paging file is too small",
`DefaultCPUAllocator: not enough memory`, `can't start new thread`, `MemoryError`, a worker killed by the OOM
killer) restarts the training with half the workers and the same batch:

- at most 3 restarts;
- after 3 finished epochs with a checkpoint on disk, or in the export, it fails instead and keeps the
  checkpoint ([Retry export](#retry-export));
- the log says "out of system memory with 5 data loader workers, retrying with 2".

Such a line also means the GPU was not the problem: on Windows (WDDM) a CUDA allocation fails too when the
commit is exhausted ("CUDA out of memory ... 6.17 GiB is free"), so a failure with both is not retried at a
smaller batch (run `20261029-235307-ae21`: RF-DETR nano on a GTX 1070 Ti with a fixed 5.6 GB paging file, 5 +
5 workers, halved to batch 1 and still failed when the validation workers spawned).

On a Windows machine with a fixed paging file, let Windows manage its size (System Properties > Advanced >
Performance > Virtual memory).

### Install, register and benchmark

**Install.** `<name>.onnx`, `<name>.yaml` and `<name>.provenance.json` go into the models folder, or the
folder given in *Install the model in* / `--install-dir` (relative = under the data root; the page accepts a
browsable folder or one picked in the native dialog, not one inside the data root's `auth`, `tools`,
`openvino` or `onnxruntime`).

- A file of yours is never replaced. When one of the three names is taken in that folder, or there is an OpenVINO
  model `<name>.xml`, the run is refused before it trains, and the message names the files: move or rename them, or
  choose another model name. When such a file appears during the training, the run fails at the install and keeps
  its checkpoint: move the file, then use [Retry export](#retry-export).
- When the folder is not there, a new one is made if the folder above it exists (inside the data root, with the
  whole path). When the folder's drive is not connected, the run fails and says so: connect the drive, then train
  again, or use Retry export if the row offers it.
- Linux: an empty mount point that stays while the drive is away can still pass for a new place, as for the
  [training folder](#training-folder): when you choose the mount point itself, or in a `train run` command.
- The config entry, the benchmark and *Use as* use the file where it was installed (an absolute path outside
  the data root).
- The `.yaml` names the family beside the classes: `auto` knows a trained RF-DETR
  [by it](../guides/models.md#adding-a-model-by-path). The size is there for you to read.
- The `.provenance.json` holds the licence and note, family, size, recipe, base weights with URL and SHA-256,
  datasets with their licences and counts, `exdark_used: false`, device, training time, the ONNX's SHA-256 and
  the Blue Onyx Prism version.

**Benchmark.** The regular benchmark runs on the held-out `dir:` set (and `nir-night`, `exdark-ir`,
`exdark-night` when ticked), so the results are in `benchmark.json` and its history like any other run (they
show on the Benchmark page).

- It runs on the devices ticked under **Benchmark on devices** (`training.benchmark_devices`, saved from the
  Train form; `--benchmark-device`, repeatable), one after the other, each released before the next loads.
- None ticked = only the device the model would load on (its own device, else what `auto` picks).
- It never sweeps every device of the machine: a GTX 1070 Ti + UHD 630 box hard-hung within seconds of that
  sweep starting, twice; the cause was never found.
- The Benchmark page keeps away from it too: it starts with the devices the models run on, asks before a run
  of several GPUs, refuses while a queue job runs, and leaves `<data root>/benchmark-breadcrumb.json` naming
  the device it was about to start, so a hang leaves the last device on record.
- The `benchmark` CLI does the same: a sweep (`--all-devices`, implied by `--apply`, `--apply-threshold`,
  `--threshold-search` and `--report`) over two or more GPUs is refused before any model loads unless
  `--confirm-gpus` is given (or `benchmark.devices` lists fewer), and it leaves the same breadcrumb, reported
  by the next run or service start.

Beyond the held-out set, the Benchmark page's **Your cameras** set (`cameras`, every reviewed frame,
[Your cameras](../guides/benchmark.md#your-cameras)) compares a trained model with the others on all your
reviewed frames: the frames its run trained or validated on (`train.txt`, `valid.txt`) are left out of its
run, and Compare scores every listed model on the frames none of them saw.

### Default name and run records

- Default name: `<scene>-<model>-<YYYYMMDD-HHMM>`: `custom-` for `all`, `day-`, `night-` for `night+ir`,
  `night-only-`, `ir-`, `day-night-`, `day-ir-`.
- Several models can be queued at once (one per ticked size, or `--model` repeated), and several scenes queue
  one run per scene per model (see comparing day, night/IR and mixed models in
  [Trained models](trained-models.md)); they run one at a time. All of them are queued, or none: when one is
  refused (a queued or running run trains the same model name, for example), nothing starts.
- Run records are kept in `<training dir>/runs.json`: state changes are saved at once, other progress at most
  every 5 minutes; runs are never dropped. `tasks.json` keeps the newest 200 finished tasks.
- A damaged `runs.json` moves to `runs.json.corrupt-<time>` and is logged; a file that cannot be read is left
  alone and not saved over. `tasks.json` likewise. Do not delete run folders that `train list` or the Storage card
  shows without a known record then: they may be finished runs. To end that, put the records back into `runs.json`
  if they can be repaired, then move the `runs.json.corrupt-<time>` file to another folder.
- The working folder goes only after the model is registered.
- A run interrupted by a stopped service is shown as failed.

### Pause and resume

A running training run, import or auto-label job has a **Pause** button in its row of the Jobs tab's history
(Resume while paused, Cancel in both).

- Pause suspends the job's helper processes (Python, ffmpeg and what they started) where they are: Unix sends
  `SIGSTOP` to the process group, Windows suspends every thread of the job object's processes. Resume
  continues exactly where it stopped.
- While paused, the models stay loaded and the GPU memory stays in use: pause frees CPU and GPU time, not
  memory.
- The paused job keeps its place: nothing else on the queue starts until you resume or cancel it, and paused
  time does not count toward a stage's time limit.
- A helper that would start while the job is paused waits. Work the service does itself between helpers
  (analysing imported frames, the in-process benchmark of a trained model, a download) finishes first; the
  pause takes hold at the next helper.
- Cancel works while paused. A service restart while paused shows the job as interrupted, like a running one.

### Training folder

**Training folder** (`training.dir`, default `<data root>/training`; This machine card of the Train tab, under
*Folders and training environment*, with a Folder... button) holds run records (`runs.json`, `tasks.json`),
prepared datasets, held-out sets, logs, import work and the Dataset tab's exports.

- A new folder must exist and pass the same checks as other folder settings (no system folder, browsable or
  natively picked).
- It applies at once, without a restart: the queue switches to the new folder's records when no run, import or
  auto-label job is queued or running, and the page refuses the change (409) while one is.
- Runs, imports and exports in the old folder stay there and are not moved (set the old folder again to see
  them).
- **On a drive that is not connected**, the folder counts as missing, not as empty: the tabs say which folder
  it is, no job starts (one that was waiting fails when its turn comes), and `runs.json` and `tasks.json` are
  not written. With the drive back the runs show again, without a restart.
- **A run keeps its Retry export when the drive goes away** while it trains (the run then fails), or when the
  service starts without the drive after a power cut or a stop interrupted the run. The service checks the run's
  checkpoint when the Train area is next used with the drive connected, at the latest when you click **Retry
  export**. A checkpoint that someone changed before that would be loaded. So if the drive was in a computer you
  do not trust in the meantime, train the run again instead. This needs a training folder you chose; a run whose
  files are missing from the default folder counts as deleted. When the system reported read errors as the drive
  went, or a `train run` command lost the drive while the service had the folder open, restart the service once the
  drive is back.
- **When a missing folder is made:** the default folder always. A folder you wrote into the config file is
  made at its first use when the folder above it exists. Otherwise the tabs say that it is not available and
  ask you to connect the drive or, if the folder is new, to create it: create the training folder itself (all
  of `/mnt/usb/cctv/training`, not only `cctv`). A folder the service saw or missed once is not made by it
  until the service restarts.
- An export without a folder of your choice, and `train prepare` with an `--out` in the training folder, are
  refused while the training folder is missing.
- Linux: a mount point (`/mnt/usb`) that stays as an empty folder while the drive is away looks like a new
  place. A job started then puts its files on the system disk, below the mount. The runs on the drive are
  kept, and those of that time are added to their list. An export made in that time does not know which
  camera days the runs on the drive trained on, and may hold one of them out. A folder below one on the drive
  (`/mnt/usb/cctv/training`) avoids this.

The dataset folders a run uses are checked too: a ticked folder is used as is only when the page offered it
(`training.datasets` or an export under `<training dir>/exports`); any other value, the typed *Another folder*
and its *Save folder* must be a browsable folder or one picked in the native dialog.

## When a run fails

What happens depends on when it fails:

| When | What happens |
|---|---|
| Out of GPU memory before 3 finished epochs | Restarts at half the batch, at most 3 times ([The train stage](#the-train-stage)) |
| Out of system memory, unless 3 epochs finished (or training ended) with a checkpoint on disk | Restarts with half the workers, at most 3 times ([Out of system memory](#out-of-system-memory)) |
| Out of GPU memory after 3 finished epochs, out of system memory with a checkpoint kept, or anything after training (export, install) | Fails and keeps `<run>/work`; **Retry export** ([Retry export](#retry-export)) |
| Refused by the memory commit check (Windows) | Fails with the message, record kept, nothing written ([Memory commit check before a job](#memory-commit-check-before-a-job-windows)) |
| A failed benchmark | Reported; the model is kept |

### Retry export

One process trains and exports. So that a failure late in a run does not take the checkpoints with it,
`<run>/work` goes only once the model is installed, or when you cancel; a failed run keeps it.

1. When `work` holds the best checkpoint the run left, the run's row (or `train retry-export <run>`) offers
   **Retry export**: a new process with `train_model.py --export-only <checkpoint>`, on the CPU, then install,
   config and benchmark as usual, under the run's own name. When the run was given a certain GPU that is not
   there any more, the retry uses the training environment of another GPU of the machine, one that is installed if
   there is any. If none is, the retry is refused with the size of the download, unless `allow_large_downloads` is
   on. A run with the automatic GPU takes the one the machine would pick now, with its environment.
2. The checkpoints go when that succeeds, or with **Remove and delete files**; the row states their size once it is
   measured.
3. Cancelling a retry returns the run to its failure. You can retry a run as often as you need.

| Family | Checkpoint | From a run that died while training |
|---|---|---|
| YOLO26, YOLO11, YOLOv8 | `run/weights/best.pt`, else `last.pt` | yes, the best epoch so far |
| RF-DETR | `rfdetr-out/checkpoint_best_total.pth`, else the running `checkpoint_best_ema.pth` / `_regular.pth` | yes, the best epoch so far |
| RT-DETRv2, D-FINE | `hf-best/` (saved at every new best epoch; `save_strategy="no"` keeps nothing else; after a crash between saves, `hf-best.old`, else `hf-best.tmp`) | yes, the best epoch so far; not for runs of older versions |

**Only checkpoints this installation made are loaded.** Loading a checkpoint can run code from it, so the data
root keeps a list of the runs trained here and the SHA-256 of what each failed run left
([Training ledger](../reference/file-formats.md#training-ledger)). A retry is refused, whatever the run's row or
`runs.json` says, when:

| The message says | Why | What to do |
|---|---|---|
| no record of training run ... | A version without the list trained it, or the training folder comes from another machine or was moved | Train it again |
| the checkpoint ... is not the one this run's training left there | A file was changed, added or removed since the run failed | Put the original back, or train it again |
| left no checkpoint when it failed | The file there now was added later | Train it again |
| finished, was cancelled or was removed | Such a run has no checkpoint to export | Train it again |
| is still being checked | After a crash or a stop, the next start reads the checkpoint once, in the background (if the training folder's drive was missing then, or went away while the run trained: the next use of the Train area with it) | Try again shortly |
| has not been checked yet | The service was already running when you switched to this training folder, when a `train` command crashed or lost its drive in it, the drive gave read errors when it went away, or another process owned the folder when it came back | Restart the service, then try again |

**What a failed run keeps.** Once a run has failed and its trainer has exited, it deletes the scratch that no
retry reads: RF-DETR's dataset layout with its augmented copies (`work/rfdetr-data`), its per-epoch
`rfdetr-out/last.ckpt` (only for resuming, which is not offered) and the export's scratch (`work/export`,
`work/rfdetr-export-weights`). The checkpoints in the table above, `training_config.json`, `hf-best.tmp` and
the trainer's own logs stay. A run stopped by the service shutting down keeps everything, and so does a run
started with `--keep-work`.

**No interval archives.** rfdetr's interval archives (`checkpoint_<epoch>.ckpt`, 483 MB each for a nano, every
10 epochs by default; one run left 3.1 GB of them) are off: the script passes
`checkpoint_interval = epochs + 1`, an interval Lightning never reaches. rfdetr 1.11 still writes `last.ckpt`
every epoch and its `BestModelCallback` the `checkpoint_best_*.pth` files above (checked in the installed
package; an rfdetr that refuses the setting trains with its default, as for the other optional settings).

**Training itself does not resume**: the convergence rule, the selection and the learning-rate bends live in
the trainer's process. D-FINE's retry export has not been run: it trains on CUDA only.

Measured: YOLO26n, RF-DETR nano and RT-DETRv2 S each exported after a failed export and after `kill -9` during
training, in 3 to 7 s on an M1 ([Measured](#measured)).

## System load during training

Training, import and auto-label keep every core (and the GPU) busy for hours, so their helpers run
**below normal priority**: `Cmd::low_priority` on the training environment's commands (`train_python_cmd`),
applied by the command runner at spawn.

- Windows: `BELOW_NORMAL_PRIORITY_CLASS` added to the creation flags (beside `CREATE_NO_WINDOW`; the job
  object is unchanged), inherited by what the helper starts (DataLoader workers, ffmpeg).
- Unix: nice raised to at least 10 between fork and exec (`backend::priority::lower_child`; a higher nice,
  e.g. `Nice=15` in the unit, is kept), inherited by its threads and children.
- The model export's own commands (uv, the export script) keep the normal priority.
- The jobs' work inside the service (an import's analysis threads, a training run's dataset downscale and
  linking) runs on threads below normal priority too (Windows `BELOW_NORMAL` thread priority, Linux nice 10
  per thread, macOS unchanged); the job's own thread keeps its priority.

The export after training runs in the same process as the training. Between training and export
`train_model.py` (`prepare_export`):

- **releases the training state** (`release_training_memory`): the trainer drops its trained model / trainer
  objects (Ultralytics' YOLO with its trainer and the base model; rfdetr's model with its Lightning trainer;
  transformers' `Trainer`, accelerate's references and the best epoch's CPU copy), stops every live
  multi-process DataLoader iterator found by `gc` (`_shutdown_workers()`: persistent workers outlive `fit`),
  collects and empties the CUDA / MPS cache. With psutil (in the training environment) the log line gives the
  process's RSS, commit and child processes before -> after. RF-DETR holds one model at a time: the export's
  transformers model is dropped before the ONNX Runtime check (`release_model`, an option of `export_rfdetr`
  that the plain model export leaves off), and rfdetr's own comparison model before the comparison session;
- **caps the CPU threads** of the trace and the ONNX Runtime checks to all physical cores but one
  (`BOP_EXPORT_THREADS`, set by the service; `torch.set_num_threads`, and the checks' session
  `intra_op_num_threads`; the plain model export leaves ONNX Runtime's default).
  Training itself keeps PyTorch's thread count (the GPU does the work);
- **waits for memory**: with less than 3 GB available physical memory or (Windows) 4 GB available commit it
  logs `warning: low memory (...): waiting up to 5 min for memory to free` and an export `phase` event with
  that detail (in `train.log`), polls every 10 s, and after 5 minutes (or a Finish now / stop file that
  appears during the wait) exports anyway: the check never fails a run.

**Why**: a 16 GB Windows machine with a fixed paging file froze there (hard reset right after an RF-DETR run
finished: the trainer committed 5.5 GB, four persistent DataLoader workers 1.4 GB each, 1.2 GB commit free).

## Estimates

The page and `train estimate` show GPU memory and time per epoch from a small table
(`src/training/estimate.rs`).

**Memory**: `vram = base + per_image x batch x (side / default)^2` MB, where `side` is the input size.

- RF-DETR trained multi-scale is the exception: rfdetr (`multi_scale="per-batch"`, `expanded_scales=True`)
  resizes every sample to its largest scale `(imgsz / (patch x windows) + 5) x patch x windows` (nano 384 ->
  544, small 512 -> 672, medium 576 -> 736, base 560 -> 840, large 704 -> 864), so its memory follows that
  side (about twice the input size's).
- RF-DETR nano's per-image cost (650 MB at 384 px) is calibrated on the run that ran out of memory on a 16 GB
  M1 (batch 16 needed over 20.4 GB; the estimate now says 22.4 GB) and on the M1 measurements
  ([Measured](#measured)); a 16 GB Mac now gets batch 4 suggested instead of 16. The other RF-DETR sizes keep
  their constants, now scaled by their multi-scale side, so their estimates rose 1.5-2.25x (conservative until
  measured).
- On CUDA, RF-DETR nano and D-FINE S use constants from full runs on a GTX 1070 Ti (`estimate::cuda_memory`):
  the peak `mem_gb` (`max_memory_reserved`) of 14 runs plus 400 MB for the CUDA context (`CUDA_CONTEXT_MB`,
  outside that peak).
  - RF-DETR nano: 1000 MB + 325 MB per image at 384 px (3.09 GiB at batch 4 and 5.57-5.62 GiB at batch 8
    multi-scale; its 640 px runs come out 24% high).
  - D-FINE S: 800 + 385 (3.39 GiB at batch 8, 640 px).
  - The old shared constants said 11.7 GB for nano at batch 8 where 5.6 GiB was measured, so `auto`
    multi-scale and the start-of-run warning misjudged 8 GB cards; now 6.2 GB.
- The suggested batch and `auto` multi-scale use the constants of the run's device (CUDA or MPS); the sizes
  not measured on CUDA keep the shared table there.
- The suggested batch is the largest power of two whose estimate fits 90% of the memory (capped at 16 when not
  given). Sizes whose estimated memory does not fit the GPU even at batch 1 are shown but cannot be ticked
  ([Can this machine train?](README.md#can-this-machine-train)).

**RF-DETR multi-scale** (`multi_scale` in the recipe: page form field `multi_scale`,
`train run --multi-scale auto|on|off`, script `--multi-scale on|off`): `auto` (default) keeps rfdetr's
multi-scale training when the estimate fits batch 4 or more with it, else trains at the input size only
(`multi_scale=False`), which halves the memory. `GET /v1/train` shows the choice per size (`multi_scale` of
each RF-DETR size). Multi-scale is an augmentation: off may cost some accuracy.

**Measured batches.** Once a run reported `mem_gb`, the suggested batch of that family, size and default input
size (and RF-DETR multi-scale setting) on the same GPU comes from the measured peak (`measured: true` in
`GET /v1/train`): linear in the batch above the fixed part for this kind of GPU (at most half the peak), 90% of
the VRAM on CUDA (400 MB are added to the peak there, for the CUDA context it leaves out), the whole MPS share
on a Mac (the driver's allocation includes the allocator's cache, the share is already 60% of the RAM against
PyTorch's own 74%). A batch measured by a run that finished is not lowered while it fits the whole memory.
A run whose training failed does not count as finished here, even when Retry export made its model.

**Time**: `epoch = images / (images per second x GPU factor) x (imgsz / default)^2`.

- Images per second are for a GTX 1080-class card (or an M1).
- The GPU factor is by generation: Volta 2.0, Turing 1.6, A100 4.0, Ampere consumer 2.2, Ada 3.2, Hopper 6.0,
  Blackwell 4.5.
- The M1 numbers of yolo26n, rfdetr-nano and rt-detrv2-s come from the MPS smoke runs ([Measured](#measured));
  everything else is a round number from public reports, good to a factor of about 1.5.

**Inference hint** (light / medium / heavy): the size class on the service's devices. nano / small run on a
CPU or a UHD 630; medium and up want a discrete GPU; the benchmark at the end of the run measures it.

### Learned worker count

The [data loader workers](#data-loader-workers) limit (cores, commit, RAM when training starts) is a safe
start, not the best count: on the box measured there it allowed 4, and 4 were no faster than 2 and then ran
out of host memory. So every run records what it used, and the next run of the same machine and recipe learns
from it (`src/training/workers.rs`). There is no file of its own: everything comes from `runs.json`.

*What a run records* (`resources` on its record; none on records from before):

- its workers and loaders (worker processes = workers x loaders), whether `training.workers` forced them, and
  the limit when it started;
- the machine: CPU model, logical cores, RAM rounded to GB, GPU name and memory;
- the median `img_s` and `data_wait` of its epochs;
- from a reading every 5 s between the start of the training stage and the export: the system commit at the
  start, its peak and the commit limit at the peak (Windows), the available RAM at the start and its minimum
  (Windows, Linux), and the most pages read in per second (hard faults: the PDH counter
  `\Memory\Pages Input/sec` on Windows, `pgmajfault` of `/proc/vmstat` on Linux; none on macOS);
- a run that ran out of host memory records the fewest workers it did so with (and that attempt's speed when
  it finished an epoch, since the restart's history starts over).

Once the trainer exits, the train log sums it up: `# resources: 2 data loader workers (4 processes), commit
17.9 GB at the start, peak 31.4 of 32.4 GB, RAM 7.6 GB free at the start, 2.06 GB at least, page-ins up to
2.8k/s, 11.4 img/s, waited on data 15%`.

*What the next run gets*, from the runs of the same machine, trainer, family, size, input size and batch
(another machine starts over; forced runs count as measurements too):

1. No such run: the limit, as before.
2. The speed of a count is that of its latest run. Going up from the fewest workers measured, a count becomes
   the best only when it is at least 5% faster than the best below it (repeats of one setting vary by about
   4%).
3. A measured count above the best (so no faster): the best.
4. The best is the highest count measured and its run waited on data more than 10% of its training time: one
   more, if what it left covers one more worker. Else the best.
   - What it left covers one more worker when its least available RAM less 2 GB and its commit limit less its
     peak are each at least one worker's measured share.
   - One worker's measured share: the run's growth in commit and in RAM over its start, divided by its worker
     processes, times the loaders. The growth includes the trainer, so this errs high. A run without workers
     uses 1.4 GB commit and 0.75 GB RAM per loader; a figure the OS does not give is not checked.
5. A run that ran out of host memory with N workers: at most N - 1, until the machine changes.
6. Never above the limit of the moment. `training.workers` always wins.

*Where it shows*:

- the train log, after the limit's line:
  `# data loader workers: 2 (learned on this machine: 4 was no faster than 2; limits allow 4)`
  (`nothing learned on this machine yet` without history);
- the Train tab's pre-flight shows the same sentence for each ticked model at the batch and input size typed
  (memory read now, so the run's own line may differ);
- `GET /v1/train` lists `workers_learned`, one entry per recipe measured on this machine (`family`, `size`,
  `imgsz`, `batch`, `workers` (what a run would get, the forced count included), `learned`, `limit`, `why`,
  `text`).

The dataset check's fold runs learn from the recorded runs too (they record nothing themselves). The unit
tests (`src/training/workers/tests.rs`) use the measured runs ([Measured](#measured)) as their fixture.

## Still to verify on an NVIDIA machine

- **Import and auto-label on CUDA**: MM-Grounding-DINO base / large and Qwen3-VL 4B / 8B memory and speed on
  8-12 GB cards (8B in bfloat16 needs about 17 GB: on a 12 GB card it does not fit without quantization, which
  is not pinned; use 2B or 4B there); a URL import through yt-dlp from Windows.
- The CUDA locks install on Linux (`cu126`) and with a Blackwell card (`cu130`); `cu126` on Windows installs
  and its self-check kernel passes on a GTX 1070 Ti (`sm_61`).
- **The GPU picker on a multi-GPU PC**: `cuda:N` of the service's probe is PyTorch's `cuda:N` (same
  `CUDA_DEVICE_ORDER`), a second-GPU run lands on that GPU and no other (`nvidia-smi`; RT-DETRv2 and D-FINE
  go through `CUDA_VISIBLE_DEVICES`, tested only without a GPU), and switching between a `cu126` and a `cu130`
  GPU rebuilds the environment once each way.
- 1-epoch runs of every family (D-FINE only trains there), and the estimate table against the real memory use
  (`nvidia-smi` during a run); adjust the constants.
- RF-DETR base (patch 14, 560 px) through the transformers export (the other sizes use patch 16).
- Ultralytics AMP on CUDA (the AMP self-test is replaced, see `train_model.py`; GTX 16xx cards run without AMP
  as Ultralytics recommends).
- Implemented behind the capability checks, not yet measured on an NVIDIA GPU: TF32 matmuls and cuDNN
  convolutions on compute capability 8.0+, `cudnn.benchmark` for Ultralytics and transformers (fixed input
  size; not rfdetr, whose multi-scale batches change size), transformers `bf16` instead of `fp16` on 8.0+,
  `pin_memory` and persistent workers on CUDA, and Linux / Windows data loader workers raised from half the
  cores (at most 4) to all cores but one (at most 8).

## Measured

- **Apple M1 (MPS)**: 1-epoch smoke runs train and export yolo26n, rfdetr-nano and rt-detrv2-s (held-out AP50
  0.572, 0.167, 0.719 with the class head init); dfine-s fails on MPS; a 1-epoch rfdetr-base run takes
  ~31 min. On RF-DETR nano 384 neither data loader workers nor fp32 made an epoch faster, and multi-scale off
  about halved the peak memory; a failed run's export retry takes 3 to 7 s.
  [Training on an Apple M1](../research/training-m1-2026-10.md).
- **GTX 1070 Ti box (Windows)**: 2 data loader workers ran RF-DETR nano 32% faster than 0, and 4 ran out of
  host memory; the convergence rule replayed on 14 runs ends them 32.6% sooner. The same page has the commit
  check's job-by-job verdicts on the development box.
  [Training memory and convergence](../research/training-memory-and-convergence-2026-11.md).

## Related

- [Training on your own cameras](README.md): whether this machine can train, the Train area and its Jobs tab
- [Dataset export](export.md): how the frames a run trains on are chosen and assembled
- [Dataset check](dataset-check.md): fold training that judges your labels before a run
- [Trained models](trained-models.md): per-epoch metrics, comparing runs, using a model
- [Benchmark](../guides/benchmark.md): the benchmark at the end of a run
- [Training commands](../reference/cli.md#training-commands): every `train` option
