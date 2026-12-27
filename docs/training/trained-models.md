# Trained models

What to do after a training run: read the **Trained models** tab's results list, read a run's metrics per
epoch, make a trained model the default (and revert that), and compare day, night/IR and mixed models before
you deploy them. For anyone who has trained a model in the Train area or with `blue-onyx-prism train run`.

## Quick path

1. Open the Train area's **Trained models** tab (`/train/models`). Its first line names the current default;
   below it the finished runs are grouped by held-out set, best first ([The results list](#the-results-list)).
2. Open a run's **Details**: how it compares with the default it had when it trained, its benchmark line and
   its training charts ([Details](#details), [The metrics view](#the-metrics-view)).
3. Press *Use as default*, read what changes, and confirm. **Revert** undoes it ([Use as](#use-as)).
4. To choose between a day model plus a night model and one mixed model, queue one run per scene and read the
   Comparison card ([Comparing day, night/IR and mixed models](#comparing-day-nightir-and-mixed-models)).

## The results list

The Trained models tab's *Use a trained model* card lists the finished runs. It starts with one line about the
current default, then the runs in groups.

### The current default line

When a model serves, the line starts by naming the current default, *Current default: IPcam-general*, with its
night model and verifier when set. What follows the name depends on the default's results:

| Situation | After the name |
|---|---|
| The default has results in `benchmark.json` | A link to its results on the Benchmark page's Compare step |
| No results in `benchmark.json`, but `benchmark-history.json` still keeps runs of it | *no current benchmark results: N earlier runs on History*; the link opens History on the model |
| Neither | *not benchmarked yet* and a link to the Benchmark page |

When the configured `default_model` does not serve, the line says so and links to the Config page's models;
that run's row carries *default (disabled)*:

| Situation | The line shows |
|---|---|
| Another enabled model serves in its place | *Current default: IPcam-general (in place of X, the configured default, which is disabled)* |
| Nothing is served | *Default: X, disabled: nothing is being served.*, or *No model is enabled* |

A model can have runs in the history and no results in `benchmark.json`: a save after a hardware or runtime
change keeps only the new run's models.

### Groups and order

The runs are grouped by what makes their held-out scores comparable: the held-out fingerprint of their
benchmark, their trained classes and their class merges
(`server::train::runs::view::models_tab::result_groups`).

- Each group starts with a header row, e.g. "4 runs scored on the same held-out frames (set 3f2a1c…)". When
  two groups share a held-out set, their headers name their classes and merges.
- The group does not depend on the labels of those frames, nor on how many of them were scored
  (`benchmark.max_images_per_dataset`; one benchmark scores at most 2000 images). When the runs differ in either,
  or some did not record it (older versions), the header adds that the order may not be right. When none of the
  runs recorded it, it says nothing.
- A run without a held-out benchmark is its own group, "No held-out score yet"; its Details say
  *no held-out score*.
- A run of an older version, without a fingerprint, is its own group too: "Scored before held-out sets were
  recorded".

Groups come newest first (by their newest run). Inside a group the runs come best first by the Comparison's
rule (`training::compare::best_order_by`), each figure highest first and a missing value last:

1. person recall;
2. then vehicle recall;
3. then AP50-95 on every held-out frame;
4. equal runs, newest first.

A click on a column header sorts the runs inside each group (`data-sort-group` in `assets/sort.js`), never
across groups.
**Best first** goes back to the order above.

The Comparison card's runs start in the same best-first order (runs that do not compare: as queued), its routed and
seed rows at the bottom (a seed row reads *mean (min–max)*). A table wider than the card scrolls sideways with its Run
column kept and a shadow at the edge that has more. Its columns: [The table](#the-table).

### A run's row

| Column | Holds |
|---|---|
| Model | Its name, then its family and when it trained, then its status chips: *default*, *default (disabled)*, *night model of X* and *verifier of X* (for an enabled model it serves), *not in config*, and the share of the benchmark it trained on ([Trained-on share](#trained-on-share)) |
| Person R, Vehicle R, AP50-95 | The held-out scores |
| Speed | Median ms per held-out image and the device; a dash without a benchmark |
| Buttons | *Use as default* and a row menu (**...**) |

The row menu holds *Remove from list*, which asks *Remove run X from the list? Its files stay.*, and
*Remove and delete files*, with the space that this frees. Measuring many runs takes a while, so some rows may
show no size at first; reload the page and more are measured. You can delete a run's files without it. A size
can be up to 10 minutes old; the message after the removal names what was freed.

A link to a run's row (`/train/models#run-<id>`, the strip's *Make it the default*) opens its Details, marks
the row and brings its *Use as default* button into view (`train-models.js`).

The card's width picks the layout (a container query, so the side rail coming and going does not matter):

- From 40rem it is a table exactly as wide as the card, with fixed columns: the figures 5rem, Speed 6.5rem,
  the buttons 12rem, Model the rest.
- Narrower, it is one card per run, as on a phone.

The list never scrolls sideways, so an open Details row is never cut; every cell wraps (a name after a hyphen
first).

### Details

**Details** under each row starts closed; its charts are drawn when it opens. It holds:

- the comparison with the default the run had when it trained, or that there was none, with a link to compare
  on the Benchmark page ([Comparison with the default](#comparison-with-the-default));
- the full benchmark line with *Compare on these images* ([The benchmark line](#the-benchmark-line));
- the dataset warnings, behind their own *N warnings* toggle;
- family, licence, classes and merges;
- the run files;
- the *Use as night model of / verifier of* form ([Night model and verifier](#night-model-and-verifier));
- the training charts ([The metrics view](#the-metrics-view)).

### Comparison with the default

After a run's benchmark, the current default runs on the same sets and devices (`Hooks::baseline`), so the
Details can say "On N held-out frames: new finds ...; the default when it trained (X) finds ...". The baseline
is the default of that time, which may since have changed.

- It runs for runs started on the Train tab only. `train run` and `train retry-export` benchmark the new model
  alone and print one line saying so.
- Its results stay in `<run>/baseline/`, removed afterwards. They never touch `benchmark.json`, the history or
  the `auto` order.
- It is skipped, with the reason in the row, when the default is the new model, is not loaded, or reports none
  of its classes.

A run of a comparison group (seeds, scene filters) takes over the baseline another run of the group measured,
instead of benchmarking again, when everything it depends on is equal (`bench::baseline_key`, stored as
`baseline.key`):

- the default's name, config entry, model and class file size and time;
- the config without its model list;
- each set's manifest, class file, held-out fingerprint and image sizes;
- the resolved devices;
- the build.

Two seeds of one group had the identical baseline AP 0.5793077331746791. The run's record then has
`baseline.reused_from: <run id>` and `train.log` says `baseline reused from <run>`. A baseline that failed,
carried a note or ran on another device than its key names is never reused.

### Trained-on share

`trained_on_share` on a benchmark result (`benchmark/trained_on.rs`) is the share of its frames the model
trained on (frame identity against the run's `train.txt`; None without a training record). Older results get
it when served. Profiles, Compare and the run row show a chip when it is above 0.

## Use as

The Trained models tab puts a run's model to work in one of three roles. All three, and Revert, go through the
Config page's save path and apply at once. A camera that names a custom model in Blue Iris keeps using that
model.

### Use as default

1. Press *Use as default* on the run's row. The page first shows what changes (`GET /v1/train/switch-preview`,
   `training/switch/diff.rs`): thresholds, classes, night model, filters, verifier, static suppression, device. A
   class reported today and not after the switch is called out, since Blue Iris may filter on labels.
2. Leave *Copy settings from* (followed by the current default's name) ticked, as it is by default, to copy
   the per-model behaviour settings onto the new model, narrowed to its classes. Classes, device and device
   profiles are not copied: they stay the new model's.
3. Read the held-out benchmark's threshold, offered in words (`suggest`, `ThresholdAdvice`). It is part of the
   switch, saved as the device's confidence profile. With low confidence it asks first, for example when
   the labelled objects of the held-out frames are all of one camera day
   ([Low confidence](../guides/benchmark.md#low-confidence)).
4. Confirm. The switch records `previous_default`.

### Revert

**Revert** (on this card and on Home, `POST /train/models/revert`) restores `default_model` and the fields the
switch changed. It writes the opposite record, so a second Revert redoes the switch.

Revert is refused, with the config unchanged, when:

- the old model is gone (the page offers to forget the record);
- the old model is disabled;
- the default was changed by hand since.

### Night model and verifier

The *Use as night model of / verifier of* form in a run's Details gives another model this one as a helper:

- *night model of* sets the chosen model's `night_model`: IR and dark frames go to the trained model.
- *verifier of* sets the chosen model's `verify` model. It refuses to replace a different verifier unless the
  confirm names it (`replace_verifier`).

The keys: [`default_model`, `previous_default`](../reference/config.md), and the per-model `night_model` and
`verify` rows of the [config reference](../reference/config.md); what they do: [Night / IR
detection](../guides/night-ir.md).

## Metrics per epoch

Each `epoch` and `eval` event of a run has `metrics`: every scalar the trainer reports for the epoch under its
own key, plus the script's own:

| Trainer | Keys (examples) |
|---|---|
| RF-DETR (rfdetr 1.11 Lightning `callback_metrics`) | `val/mAP_50_95`, `val/mAP_50`, `val/mAP_75`, `val/mAR` (the EMA model by default), `val/ema_*`, `val/F1`, `val/precision`, `val/recall` (at the best macro-F1 confidence), `train/loss`, `train/lr`, `train/loss_ce`, ...; its per-class AP 50-95 (`val/AP/<name>`, `val/ema_AP/<name>`, `log_per_class_metrics=True`) comes back as `class/<name>/ap` |
| Ultralytics (`trainer.metrics`, `tloss`, `lr`) | `metrics/mAP50-95(B)`, `metrics/mAP50(B)`, `metrics/precision(B)`, `metrics/recall(B)`, `val/box_loss`, `train/cls_loss`, `lr/pg0`, ...; `val_loss` = the sum of the `val/*_loss` |
| transformers (RT-DETRv2, D-FINE) | `eval_loss`, `learning_rate`, and a detection evaluation after each `evaluate` (an extra pass over the validation split): mAP 50-95 / 50 / 75 and mAR@100 with torchmetrics (COCO rules), P / R / F-beta from a greedy IoU-0.5 matching swept over 101 confidences |
| all (the script) | `f1`, `f1_thr`, `f2`, `f2_thr`, `f2_precision`, `f2_recall`, `f0_5`, `f0_5_thr`, ...: macro F-beta (`(1+b^2)PR/(b^2P+R)` per class, averaged over the classes with ground truth) at the best confidence of the sweep (rfdetr's own 101-threshold rows, Ultralytics' `p_curve` / `r_curve`); the same over the classes with at least 20 validation boxes, `map50_sup`, `map_sup`, `f1_sup`, `f2_sup`, `f0_5_sup` with their `_thr`, `_precision`, `_recall` (*Select best by*; left out when no class has 20); per class with validation boxes `class/<name>/ap50`, `class/<name>/ap` (the trainer's AP 50-95) and `class/<name>/recall` (at the best threshold of the selected F, else of F1); `iou` (mean IoU of the matched boxes, below); `mem_gb` (peak GPU memory: CUDA `max_memory_reserved`, MPS the driver's allocation sampled after every batch); `img_s` (training images per second, validation excluded); `gpu_util` (CUDA only: the mean of `torch.cuda.utilization`, NVML's whole-GPU busy share, so the service's own models on the same card count too, sampled at most every 2 s after a batch; left out when NVML or `nvidia-ml-py` fails, then for the rest of the run); `data_wait` (the epoch's summed wait from one batch's end, or the epoch start, to the next batch's start hook, over the training wall time: Ultralytics `on_train_batch_start`, Lightning `on_train_batch_start`, transformers `on_step_begin`). All four are display only (`EpochMeter`) |

- F2 weighs recall four times precision ("don't miss a person"), F0.5 the other way. The `*_thr` columns are a
  starting confidence threshold for the trained model.
- NaN, infinite and non-numeric values are dropped.
- At most 96 metrics are kept per epoch (`MAX_METRICS`, the service's `MAX_METRICS_PER_EPOCH`). Past that,
  keys with two slashes such as `class/car/ap50` are dropped first, then the longest.

### Mean IoU

`iou` is the same measurement for every family, taken at each validation on the validator's own predictions
(all scores, so no confidence threshold):

1. COCO-style greedy matching, highest score first, per class;
2. each ground truth matched once, at IoU >= 0.5;
3. then the mean IoU of the matched pairs, pooled over classes.

It measures how tight the boxes are, so it starts at 0.5 and missed objects do not lower it: read it alongside
recall. YOLO `box_loss` and RF-DETR `loss_giou` are loss terms on other scales and not comparable with it. By
default it is display only; `--select-metric iou` makes it the selected metric (*Select best by*).

### Metric ids and the best epoch

The service maps the keys to stable ids (`src/training/progress/metrics.rs` `canonical`): `map`, `map50`,
`map75`, `mar`, `iou`, `precision`, `recall`, `f1`, `f1_thr`, `f2`, `f2_thr`, `f2_precision`, `f2_recall`,
`f0_5`, `f0_5_thr`, `loss`, `val_loss`, `lr`, `mem_gb`, `img_s`, `gpu_util`, `data_wait`, the `_sup` twins
(`map_sup`, `f2_sup`, `f2_sup_thr`, ..., labelled "F2 (≥20)"), and `ema_map` ... for rfdetr's `val/ema_*`.
Unknown keys keep their raw name (`class/raccoon/ap50`, `train/loss_ce`), so nothing is lost when a library
renames one.

Each run's `progress` in `GET /v1/train` has:

- `history`: one point per epoch (`epoch`, `elapsed_s`, `metrics`); an `eval` event fills its epoch's point;
  at most 1000 points. It is kept in `<run dir>/history.jsonl`, one line per new or changed epoch, so
  `runs.json` holds only `best` and the latest values. An older `runs.json` that still holds history is moved
  into the files at start.
- `support`: the `support` event.
- `best`: `{metric, epoch, value}` on the selected key (`TrainProgress::rule_key`). By default that is
  `map_sup` once some class has 20 validation boxes, else `map`, else `map50`, else the lowest `val_loss`. The
  stage text shows it as "best mAP50-95 0.711 @ epoch 3".

`GET /v1/train` also has `metrics` (label, short label, `higher_better`, `format` of every id) and
`metric_columns`. Records written before this keep loading (no `history`: the page shows no metrics block).

### The metrics view

**The metrics view** is under a run's *Training charts*, on the Jobs tab's history and on the Trained models
tab, for every run with a history, running or finished. It is open while the run trains, and drawn when first
opened otherwise. It shows:

- KPI tiles: epoch, ETA, the convergence countdown with what it follows ("by F2 over car, person"), best of
  the selected key with its epoch, latest loss, validation loss and mean IoU with the change from the previous
  epoch;
- curves of the losses and of the quality metrics, with the best epoch marked;
- a per-epoch table, newest first (led by the selected key when it is a `_sup` average no chosen column
  shows);
- the per-class values of the best epoch (validation boxes, AP50, AP50-95, recall); classes under 20 boxes are
  marked "too few to judge"; a card per class on a phone;
- the raw trainer log, under a closed *Log* disclosure.

**Columns** picks the table's columns from every metric in the run's history (known ids by label, raw keys by
name) and their order. The choice applies at once and is saved as `training.metric_columns`
(`POST /v1/train/metric-columns` with `{"columns": [...]}`: at most 20 distinct names of 1-64 characters,
known ids or raw names; it answers the saved list, 400 otherwise). Empty (the default) =
`map, map50, iou, f1, f2, precision, recall, loss`. The key's row:
[`training.metric_columns`](../reference/config.md).

## Comparing day, night/IR and mixed models

Whether a night model or a mixed model serves a camera better is something to measure on your own frames: the
research behind these defaults found no source that compared one mixed model against separate day and night
models on CCTV near-infrared footage, which is why the comparison exists.

### Queue it

On the Train tab, tick several scene checkboxes (day, night, ir; each combination is a run), or repeat the
flag:

```sh
blue-onyx-prism train run --model yolo26s --dataset <export> \
    --scene day --scene night+ir --scene all
```

- One run per scene per model is queued: several `--model` x several `--scene` = the product. Identical scenes
  are queued once. The page lists the run names first.
- The runs run one at a time, in that order.
- They share a `compare_group` (`cmp-<YYYYMMDD-HHMMSS>`), the class list, the class merges and the excluded
  mode.

Every option: [`blue-onyx-prism train run`](../reference/cli.md#blue-onyx-prism-train-run).

### Same held-out frames

The held-out set is chosen before the scene filter, so every run of the group is benchmarked on the same
frames, all scenes included. The fingerprint in each run's benchmark summary proves it. If the fingerprints
differ (an export was edited between queuing and running), the comparison shows a warning instead of
comparing. The same goes for runs of the same classes when their labels were changed in between, or one was
scored on fewer of these frames. The card then marks a best value for the time alone, and the runs keep the order
they were queued in.

Runs trained with different shares of empty frames (`training.negative_share`) or different static caps
(`training.static_cap`) are flagged with a warning; runs from before these were recorded say nothing.

### The table

The Comparison card of the Trained models tab (one per group) and, at the end of a `train run` with several
scenes, the CLI table have one row per run:

| Column | Holds |
|---|---|
| Model, scene | The model and its scene filter |
| Best epoch | With "by F2" when not selected by mAP (a warning when runs of a group differ), and the epoch it stopped at |
| `day`, `night`, `ir`, `all` | Held-out AP50-95 on those frames, from the benchmark's per-tag results |
| **in-scope** | The AP over the scenes the run trained on: the run's headline |
| Random picks | AP on the held-out random picks; see [Random picks](#random-picks) |
| p50 | The p50 time |
| **Person R** | Person recall at the model's confidence threshold over every held-out frame |
| **Vehicle R** | Vehicle recall, car / truck / bus merged, so a car found as a truck counts |
| **False alerts** | `3/130`: frames without any object that got a detection at or above the threshold, of all such frames; a detection inside an ignore region does not count |
| **Person FA** | `2/210`: frames without a person (parked cars and other objects allowed) that got a person detection at the threshold, of all such frames. CLI `person FA` |

The last four columns are what alerting sees at the model's confidence threshold over every held-out frame. A
camera that always sees a parked car has no empty frame, so its false person alerts show only in
**Person FA**.

- The best value of each column is marked (`*` in the CLI): highest AP and recall, lowest time and false-alert
  rates. Of runs that do not compare, only the time is ([Same held-out frames](#same-held-out-frames)).
- Runs of older versions show a dash in the new columns.
- Runs that differ in classes, class merges, excluded mode or threshold get a warning.
- So do runs whose AP averages different classes: AP50 and AP50-95 average only the classes with at least 20
  held-out objects (`MIN_CLASS_GT`; every class when none has 20), so a class that crossed 20 objects in one
  run's held-out frames changes what its AP means.

### Random picks

**Random picks** score a model on the least biased part of the held-out set.

- One reviewed frame in five comes from the Review queue's random pool (Recommended order; see [Random
  picks](review.md#random-picks) on the Review page): it was reviewed because its slot came up, whatever it
  shows.
- The rest of the reviewed set leans to what the queue puts first (likely boxes, rare classes, uncertain
  frames), so AP on it is skewed.
- AP on the held-out random picks (`heldout:random`, benchmark summary `random`) is the least biased score.

The **Random picks** column (CLI `random`, after in-scope; higher is better) shows it, and its head's tip
gives the frame and object counts.

AP over a few dozen frames moves a lot from frame to frame, so the column is shown only when **every**
benchmarked run of the group has at least 50 held-out random picks (`compare::MIN_RANDOM_HELDOUT`). Otherwise
it is hidden everywhere, best mark and seed means included. A run still queued or running hides nothing; a run
of an older version, with no `random`, hides it.

- Picks are random among the frames sent to review, not among everything the cameras saw.
- The held-out set is shared by the group, so the counts should match. When they differ, the label files
  changed between the runs' exports, and the card warns that the random-pick scores are not comparable.
- Person and vehicle recall on the random picks alone are not computed (they would need the alerting figures
  per tag).

### The benchmark line

The same figures close each run's benchmark line on the page, which starts with the AP50 and the classes it
averages, `AP50 0.951 (car, person)`, and ends like this:

```text
person recall 0.39 · vehicle recall 0.67 · false alerts 4/130 empty frames · person alerts 2/210 frames without a person @ 0.50
```

- They are stored in the run's benchmark summary: `threshold`, `person_recall`, `vehicle_recall`,
  `empty_frames`, `empty_frame_alerts`, `person_free_frames`, `person_false_alerts`, and `ap_basis` (the
  averaged classes), also per scene.
- They come from the benchmark's overall score: `benchmark.json` `accuracy.overall` has the same fields, the
  per-class false alerts as `class_alerts` (IoU 0.5, same matching as its precision / recall).
- Like the overall AP, they cover every dataset of the run, built-in sets added to the held-out set included.

The Use card's comparison with the current default says the same ("..., false alerts 3 on 120 empty frames,
person alerts 2 on 210 frames without a person").

### The routed row

When the group has a day run and a night or IR run, a **day + night routed** row puts the day run's day AP
beside the night run's night / IR AP, which is what a service with `night_model` routing would score. The
scenes are scored separately, so no combined AP is invented.

### Deploying

Deploy whichever the table favours on the scenes your cameras see most:

- a day model as the `default_model` plus the night model as its `night_model` (Trained models card:
  *Use as default* on the day run, then *Use as* *night model of* on the night run; see [Use as](#use-as)), or
- the mixed model alone.

A scene with few held-out frames has a noisy AP; read the frame counts (`images`) beside it.

## Related

- [Training a model](train.md): starting a run, the trainer's options and *Select best by*
- [Training overview](README.md#jobs-tab): the Jobs tab, where a running job's metrics view also shows
- [Review](review.md#random-picks): where random picks come from
- [Benchmark](../guides/benchmark.md): the Compare, History and Tune pages the run's links open
- [Night / IR detection](../guides/night-ir.md): `night_model` routing and the verifier cascade
- [Configuration reference](../reference/config.md): `default_model`, `previous_default`, `night_model`,
  `verify`, `training.metric_columns`, `training.negative_share`, `training.static_cap`
- [HTTP API](../reference/http-api.md): `/v1/train`, `/v1/train/switch-preview`, `/v1/train/metric-columns`
