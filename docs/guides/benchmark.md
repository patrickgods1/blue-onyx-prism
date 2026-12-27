# Benchmark

How to find the best device and confidence threshold for each model: run every model on every
device over a set of images, read the ranking, and save the device and threshold that suit your
cameras. Then, for those who want to check a figure, how each result is computed.

## Quick path

1. Run a benchmark: on the command line `blue-onyx-prism benchmark --all-devices`
   ([Command line](#command-line)), or **Benchmark** in the web UI, step **1 Run**
   ([Web UI](#web-ui)).
2. Read the ranking on **2 Compare** ([Read the results](#read-the-results)).
3. Save each model's device and its threshold on **3 Tune & save**
   ([Save the device and the threshold](#save-the-device-and-the-threshold)), or on the command line with
   `--apply` (each model's recommended device) and `--apply-threshold`.
4. Benchmark on your own reviewed frames, *Your cameras*, once you have some
   ([Your cameras](#your-cameras)).

## Per-model devices

Every model can run on its own device: `"device"` in a model entry (any spec of `list-devices`:
`openvino:cpu`, `openvino:gpu.1`, `ort:coreml`, `ort:cuda`, ...) overrides the global `device`, so
OpenVINO and ONNX Runtime models are served side by side (one ONNX Runtime flavor per process).

- *Force CPU* overrides every per-model device.
- On the Config page the Models card has a **Device** select per model ("Global (...)" = follow the
  global device), shows the execution provider in use and links the latest benchmark
  recommendation.

Which device suits a model, and by how much, differs per model and machine (on an M1, `ort:coreml` was fastest
for every model measured, while `ort:cpu` took 1.4 to 2.3 times as long as `openvino:cpu` depending on the
model; [Speed and accuracy on an Apple M1](../research/performance-m1-2026-12.md)). The benchmark measures it:
each model on each runnable device over a set of images, graded for accuracy and speed, with a detection check
against the CPU when the run includes a CPU device. Device specs and the `auto` pick: [Devices](devices.md).

## Run a benchmark

### Command line

```sh
blue-onyx-prism benchmark --all-devices                     # config models x runnable devices x configured datasets
blue-onyx-prism benchmark --all-devices --apply             # ...and write each model's recommended device
blue-onyx-prism benchmark --all-devices --report report.html  # standalone HTML (or .md) report
blue-onyx-prism benchmark --list-datasets
```

- A sweep over two or more GPU devices is refused unless you add `--confirm-gpus`. Each runtime of a
  card counts (`openvino:gpu` and `ort:directml` on the same UHD 630 are two), because the spec does
  not say which share a card. Such a sweep hung a GTX 1070 Ti + UHD 630 machine twice. The web UI
  asks the same question before it starts.
- `--apply`, `--apply-threshold` and `--report` sweep every device. So does `--threshold-search` when there
  are no stored predictions; with them it runs nothing, also together with the other three.
- Like a run from the web page, the command line benchmarks at most 2000 images in total (spread
  over the datasets, with a warning when it cuts); `--no-image-cap` lifts that for a deliberate
  large run, which holds every result in memory until it ends.
- `benchmark --dataset cameras --config <file>` runs [Your cameras](#your-cameras).

Every option of the command: [`blue-onyx-prism benchmark`](../reference/cli.md#blue-onyx-prism-benchmark).

#### The `blue-onyx-prism-benchmark` program

```sh
blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --repeat 50 --warmup 5
blue-onyx-prism-benchmark --model models/yolo26s.xml --family yolo26 --device GPU --compare-cpu --json
blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --all-devices
```

`blue-onyx-prism-benchmark` takes the same flags as `blue-onyx-prism benchmark`. `--device` takes
any device spec and `--all-devices` benchmarks every runnable option for each model (grades,
agreement, recommendation, `benchmark.json`). Flags:

- what to run: `--model`, `--family`, `--device`, `--all-devices`, `--force-cpu`, `--config`
  (enabled models from the config when no `--model`), `--classes`, `--min-confidence`,
  `--cache-dir` (`""` disables), `--threads`;
- images: `--image` (one file), `--dataset` (repeatable), `--images <dir>`, `--gt`,
  `--max-images`, `--no-image-cap`, `--list-datasets`, `--reference-model`;
- timing: `--repeat` (timed runs per image; 100 for a single image), `--warmup`, `--compare-cpu`
  (also runs on CPU and diffs detections image by image at one threshold, so saved device profiles
  are not counted as differences);
- results: `--apply`, `--apply-threshold`, `--threshold-objective`, `--threshold-search` (with
  `--tag`, `--class`, `--search-model`, `--search-device`, `--iou`), `--report <file.html|.md>`,
  `--no-save`, `--accuracy-weight`, `--json`, `-v`.

If GPU latency is not clearly below CPU latency, the GPU was probably not used (check the log) or
the FP32 path is active.

### Web UI

1. Open **Benchmark** and choose datasets, models, devices and settings on **1 Run**.
2. **Start benchmark**: the run goes in the background, one run at a time, cancelable, with live progress and
   ETA.
3. Read the ranking on **2 Compare** ([Read the results](#read-the-results)).
4. Save what suits you on **3 Tune & save**
   ([Save the device and the threshold](#save-the-device-and-the-threshold)).

Benchmarking while serving competes for the CPU/GPU with live requests (each device result records
them, see *What is timed*).

**Save report** on **2 Compare** writes the same standalone HTML report as `--report` into a folder you
choose (Browse...) as `benchmark-report-<YYYYMMDD-HHMMSS>.html` (wall time in `timezone`); a folder
added as a dataset must also be browsable or picked. Its *Confidence threshold to save* lists, per model
and device, the value that Tune saves or why there is none, and how to save it
([One rule for saving](#one-rule-for-saving)); the *Threshold curve on all frames* below it is for reading.

The Benchmark is three steps at their own addresses, with the goal chip and the run's progress on
each:

- **1 Run** (`/benchmark/run`) ticks images (Your cameras first, with its frames, cameras, days and
  scenes), models and devices.
  - Two GPU devices ask for a confirmation in the page.
  - Two or more devices without a CPU one get the CPU reference ticked (with Undo), since without
    it no device is checked or recommended.
  - Start benchmark and the time estimate stay at the window's foot.
  - Your cameras' row links *reload for the numbers* while it counts; a device that cannot run says
    why under *More*; a folder's *Remove from list* keeps the folder.
  - While a run goes, each model on each device shows its state.
- **2 Compare** (`/benchmark/compare`, the first step once there are results): see
  [Read the results](#read-the-results).
- **3 Tune & save** (`/benchmark/tune`): see [Confidence profiles](#confidence-profiles).
- **History** (`/benchmark/history`) compares runs of one model (it opens on the default model,
  else the one run last, and on its newest pair of runs that compare).
- **Images** (`/benchmark/images`) shows every scored frame with its boxes.
- The Goal dialog (the chip) tries a goal without saving it (the address carries it, a banner
  offers Save and Back) or saves it. What a goal is:
  [Goal, cross-validation and ranks](#goal-cross-validation-and-ranks).

### Where results are kept

Results go to `benchmark.json` next to the config file; the CLI and the UI read and write the same
file (it stays there: `auto` device ordering reads it). The predictions go to
`benchmark-preds.json` and the Your cameras labels to `benchmark-gt.json`, both beside it.

A results, history or predictions file, or the Your cameras labels snapshot `benchmark-gt.json`,
that cannot be read is never saved over; a damaged one is moved aside as `<name>.bad-<time>`, and a
file with entries this version cannot read is copied aside the same way before a save drops them.
A new run replaces a model's earlier result, and the first run after an update of OpenVINO or ONNX Runtime drops
those of all models, because their times no longer compare. History keeps them. A run you deleted in History can
come back when it was the model's only one there and is still its saved result: the next run that replaces it
puts it into History again, so that it is not lost.

While a results or history file does not load, the pages show the reason instead of results. A damaged one
stays until the next run moves it aside; one another program holds shows again after a reload, once it
can be read.

## Image sets

What a run is scored on (`benchmark.datasets`, CLI `--dataset`).

### Your cameras

**Your cameras** (`cameras`, first in `benchmark.datasets` and on the Run tab) are the frames you
reviewed on the Train tab (the folder under review: `collect.review_dir`, default `collect.dir`),
read where they are, so models are compared and tuned on the exact uploads Blue Iris sends.

The selection is the Review export's, in memory (nothing is exported or written, no lock is
taken):

- reviewed frames only: reopened and skipped frames are out, and a frame with a label outside
  `collect.classes` or a pending box is left out with a warning;
- unsure boxes, boxes rejected as too small and boxes under `collect.size_floor` are ignore
  regions;
- frames confirmed empty count as empty (`hard-negative` tag);
- every split (`split:train` and `split:val`, from the default split and `heldout-days.json`, read
  only);
- tagged `<scene>`, `camera:<c>`, `date:<d>`, `bucket:<b>`;
- each frame carries its camera day as its group (`group` in `benchmark.json` and
  `benchmark-preds.json`).

The Run tab shows its frames, cameras, camera days, frame sizes and day / night / IR counts. It
cannot be ticked while the folder is missing or holds no reviewed frame, and a run skips it with a
note then (never fails). Under 4 camera days or 50 labelled objects a run warns that its figures are
low confidence. `benchmark --dataset cameras --config <file>` runs it from the command line.

**Trained models leave out what they saw**:

- A model with a training record (`<model>.provenance.json`) runs without the frames its run
  trained or validated on (`train.txt`, `valid.txt`, and the run's record of image sources),
  recorded per model as `left_out` (`frames`, `trained`, `validated`, or `unknown` with why when its
  lists do not read: then it is scored on every frame and never shown as best).
- Compare scores every listed model on the frames none of them saw and says how many were left out
  (`framesLeftOut`, `leftOutBy` of `GET /v1/benchmark/compare`).
- Models without a record see every frame.

**Labels snapshot**: a run stores the labels it scored against in `benchmark-gt.json` beside
`benchmark.json` (per frame: its name, identity, size, boxes and the label file's revision;
`benchmark.json` keeps the frames without their boxes). Everything that re-scores the saved results
(Compare, the confidence search, a regrade, the threshold advice) reads it, so results stay put
while you keep reviewing.

- `GET /v1/benchmark` reports `labelsChanged` (`frames`, `changed`, `left`, `joined`, `unknown`:
  frames whose labels changed, that left the reviewed set, that were reviewed since, or that the
  walk could not read this time; counted in the background, never during a poll; `stale: true`
  with a `message` when the snapshot is not the one the results were saved with, e.g. after an
  interrupted save).
- **Re-score** (`POST /v1/benchmark/rescore`, CLI `benchmark --rescore`) scores the stored
  predictions against the current labels without inference and replaces the snapshot. Frames
  reviewed since the run need a run, and frames that could not be read keep their labels and
  figures (listed in `unknown`).
- A Re-score after the folder under review or `collect.classes` changed is refused (409: run the
  benchmark again).
- A later run of fewer frames keeps the frames the earlier runs still score.
- The drill-down serves only frames of the snapshot.

### Datasets

**Datasets** (`benchmark.datasets`, CLI `--dataset`) other than Your cameras:

| Set | What it is |
|---|---|
| `coco-cctv` | COCO val2017 CCTV-relevant subset, 180 images |
| `bmd45-cctv` | real 1080p CCTV, vehicles, 44 images |
| `exdark-night` | low light, 160 images |
| `sample` | the embedded test image, offline |
| a folder | `dir:<path>` or `{"dir": "...", "gt": "...", "name": "..."}`, or on the CLI the option below |

- A folder from the CLI: `--images <dir> [--gt <file|dir>]`. A relative path typed on the command line is
  under the current folder; one in the config is under the data folder. A folder in the data folder keeps its
  short name (`dir:pics`) when you type a relative path to it, so its results stay with those of the config's
  set.
- The three built-in sets are pinned and SHA-256-checked, downloaded on demand to
  `<data root>/bench/<id>/` (resource `bench:<id>`, also on the Config page's Resources card).
  Their sources, licences and manifests: [Benchmark image sets](../reference/bench-images.md).
- A folder has optional ground truth as COCO instances JSON or YOLO txt labels, and tags in
  `manifest.json`.
  - A YOLO label file that cannot be read (e.g. UTF-16 or no permission) skips that folder with a
    warning naming the file; a UTF-8 byte-order mark is fine.
  - A YOLO label file with no .jpg/.jpeg/.png of the same name gives a warning naming it.
  - A file that does not read as an image is left out, with a warning.
  - Instead of labels, `manifest.json` can list the `objects` of every image. When some images have none
    listed, the listed ones are not used, and a warning says so.
- Without ground truth a dataset is scored against a reference model (the most accurate installed
  one, or `benchmark.reference_model`). Such scores are marked *relative*, and the reference model,
  its As served result and its `--variants` results are never scored on it (they would grade their
  own detections).

## Read the results

**2 Compare** (`/benchmark/compare`, the first step once there are results) ranks every model on
every device on one image set for the goal.

- A headline names the best combo and the ones not clearly different from it (listed under *Which ones*
  when there are two or more; a best model that is not enabled gets a note linking its Config row).
  With labelled objects on a single camera day it says that they are too few to tell the best from the
  others ([Intervals](#intervals)). When some combos do not meet the goal, it says whom the best is the
  best of ("of the combos that are not too slow"). When only some had a burst test, it counts the others
  and says whether the best is one of them.
- Columns: the cross-validated goal metric with its 95% interval, recall, precision, false alerts
  per 100 empty frames (*FA/100*), the suggested threshold and p95 (short column heads, each with a
  `?`; a shade marks columns past the box's edge). Precision is counted per box, not per frame or alert.
  Beside a burst p95 the cells and columns say which time is the burst's and which the idle one.
- Chips: default, trained here, too slow (its tip says why), target not met, served, stale rules, low
  confidence.
- Optional columns (remembered in the browser), and details per row with links to Tune and Images,
  the frames left out and why.
- Models without a result on these images, and why (folded away past three, with a button to run them). An
  As served or variant result is run from its model: the list says how.
- Which classes are counted, under the table: the ones every model here has, with car, truck and bus as
  one *vehicle*. Tune counts the model's own classes, so its figures can differ.
- A scatter of the goal metric against p95 and the Day / Night / IR, Classes, Cameras and Speed
  breakdowns.
- Save report and Download CSV. In the CSV `p95_ms` is one image at a time; the burst test is in
  `burst_p95_ms`, `burst_requests` and `burst_refused` at the end of each row.

`benchmark` prints the Compare view after a sweep (`--json`: `compare`). The page and the report also
rank the models ("best model for this machine"); the report names a best one only when all of them ran on
the same images and labels, trained on none of those, and at least one of them finds something.
How the ranks, grades and the device recommendation are computed: [How results are computed](#how-results-are-computed).

## Confidence profiles

The best confidence differs per device (a GPU's FP16 path scores a little differently from the CPU),
so it is saved per model and device in `device_thresholds`.

**3 Tune & save** (`/benchmark/tune`) shows one model on one device:

- the goal metric, recall, precision and FA/100 against the confidence with the suggested value,
  its equally good band and the saved one;
- a slider with the numbers and the frames it would miss and alert on (one counts line: missed
  objects and the frames they are in, wrong boxes and their frames, empty frames alerting);
- Save in a bar that stays at the window's foot and says what it replaces and where the model runs
  (a low-confidence pick asks first, and so does a suggestion picked on images the model was trained on; a
  pick that cannot be saved says why; a model that is not enabled is said so, with a link to its Config row);
- *All models and devices* shows the suggestion of every model on every device and saves them at once
  (*Save all suggested and use chosen devices* or *Save thresholds only*), each save with Undo. What it leaves
  out is named with the reason, for example an *As served* row: its threshold is saved on the model itself.

On the Config page, choosing another device in a model's dropdown shows that device's saved
profile, or pre-fills its benchmark best (Save keeps it). That is the curve's best on all frames, not Tune's
suggestion, and it may come from images the model was trained on. `/v1/status` shows each model's
`threshold` and `thresholdSource` (e.g. `profile for ort:coreml`). The key:
[`device_thresholds`](../reference/config.md#model-entries).

From the command line:

```sh
blue-onyx-prism benchmark --all-devices --apply-threshold    # also save each model's suggested confidence per measured device (device_thresholds; the Tune step's rule)
blue-onyx-prism benchmark --apply --apply-threshold --threshold-objective f2
blue-onyx-prism benchmark --threshold-search --tag night --threshold-objective recall:0.9   # stored predictions, no inference
blue-onyx-prism benchmark --threshold-search --dataset exdark-night --class person --iou 0.6 --json
blue-onyx-prism benchmark --all-devices --accuracy-metric roc_auc --threshold-objective youden
blue-onyx-prism benchmark --threshold-search --threshold-objective fpr:0.05   # frame ROC from stored predictions
blue-onyx-prism benchmark --threshold-search --threshold-objective recall_at_fa:5   # most found, <= 5 false alerts per 100 empty frames
```

`--apply-threshold` writes the Tune view's suggestion, picked on the run it has just made or, with
`--threshold-search`, on the stored predictions:
[One rule for saving](#one-rule-for-saving).

`--threshold-search` reads the stored predictions of the last runs, and runs the benchmark only when there are
none. `--apply`, `--apply-threshold` and `--report` then use the stored results too:

- `--search-model` says which models are saved.
- `--dataset`, `--tag`, `--class`, `--search-device` and `--iou` narrow only the search that is shown. The
  suggested confidences stay those of the Tune view.
- Each model that was not changed is listed with the reason.
- `--apply` saves the device that the stored run recommended. `--goal`, `--accuracy-metric` and
  `--accuracy-weight` do not change it. When the results were measured on other hardware, no device is saved,
  and `--apply-threshold` warns. A newer OpenVINO or ONNX Runtime is not noticed: benchmark again after an
  update.
- Options that say how to run (`--model`, `--repeat`, `--burst`, ...) do nothing, and a warning names them.
- `--json` prints one document, with `suggested` (what `--apply-threshold` found, saved or not) and
  `cross_validated` (the search's pick per model and device, with `trained_on` when it was picked on images the
  model was trained on, or that cannot be told). After a run the search is under `search`. What
  failed is in `errors`, beside the results.

The server threshold is what a model reports: Blue Iris may send its own `min_confidence` per
request (when it does, it replaces the server threshold for that request), and each camera's
minimum confidence filters the returned objects again on top.

### Save the device and the threshold

One model:

1. On **3 Tune & save**, choose the *Model*, the device to tune (*on*) and the *Images*.
2. Move the *Threshold* slider, or leave it at the suggested value.
3. Under *Run <model> on*, pick the device the model shall run on. The one marked *in use* is the current one.
   A threshold counts only on the device it was saved for, so pick the device you tune.
4. Press **Save <threshold> for <model> on <device>**.

All models at once, in the table *All models and devices* below it:

1. Pick each model's device under *Run on*. It starts at the device the model is set to, not at the
   benchmark's recommendation. That one is on the Config page, in the model's row ("benchmark recommends
   ..."). A model whose device you do not change keeps its device setting.
2. Press **Save all suggested and use chosen devices**, or **Save thresholds only** to leave the devices
   alone.

A new device applies at once where it can; else the answer says that it waits for a restart and shows
**Restart now**. When the device needs a runtime that is not installed, it is downloaded, also with
[`auto_download`](../reference/config.md#the-config-file) off, and the answer names the download. **Undo**
beside the answer puts the previous values back.

### Confidence search

The predictions behind the search are stored in `benchmark-preds.json` next to `benchmark.json`
(`[class, confidence, x_min, y_min, x_max, y_max]` per prediction and image, per model and device).
At most the 100 most confident predictions per image are kept: the run counts the images that had
more (`preds_capped_images`), and a search over them says so, since below their least confident kept
prediction it can differ from the run.

The benchmark pages have no separate card for this search: run it from the command line (the
`--threshold-search` lines above) or through `POST /v1/benchmark/threshold-search`, which answers in
milliseconds with the best threshold, P/R/F1/F2 and false positives per image at the best and the
configured threshold, the exact curve, a 0.05-step grid, results per dataset and class, and CSV
([HTTP API](../reference/http-api.md#routes)). Saving a threshold goes through Tune & save or
`--apply-threshold`.

## How results are computed

### What is timed

Each model runs as it serves.

- It is compiled with its worker's settings on that device (the hardware profile's performance
  hint, in-flight requests and ONNX Runtime sessions with the config's `performance_hint`,
  `inflight` and `ort_sessions`; OpenVINO's hint is part of its cache key, so this is also the
  compiled model the service then loads), recorded per device as `tuning`.
- Its predictions use the confidence it serves on that device (its profile in `device_thresholds`,
  else its own `confidence_threshold`, else the global one), recorded as `served_threshold` and
  `served_threshold_source`.
- Each image goes through decode (with the frame's statistics and scene, as the service's decode
  stage), preprocess, inference and postprocess, one request at a time; the stage times give min /
  mean / p50 / p95 / p99 / max (nearest rank).
- The warm-up (`benchmark.warmup` runs, 0 = none) cycles over the first 5 images until at least
  that many runs and 2 s have passed, at most 20 s or max(warmup, 200) runs (`warmup_runs`,
  `warmup_ms`).
- The first load (`compile_ms` and `cache`: hit, miss, unknown, none) shows as e.g. "2.1 s, cached"
  or "24 s, compiled".
- req/s counts the wait for each image plus its served stages, never the benchmark's own scoring;
  on a GPU only the next image's read and decode overlap each inference, and the service can do
  more (a decode pool, several inferences in flight).
- A run from the web UI records the live detection requests the service answered during each
  device's timed runs (`live_requests`, `live_requests_per_min`; the CLI records none) and, on
  Windows, the GPU video-decode engine's load (`video_decode_pct`: mean and max of the busiest
  decode engine, sampled once a second: Blue Iris' Quick Sync shares the iGPU). A device measured
  beside either gets a warning on the page and in the run's warnings ("measured while serving 14
  requests/min").

### Scenes

Each image's scene (day, night, IR) is computed as the service computes it after decode (a NIR proxy
set's grayscale frames are IR) and stored per image. The Day / Night / IR splits (the threshold
curves, the Compare columns) use it, and each scene has its own `scene:<day|night|ir>` breakdown
beside the manifest's tags; results saved before it fall back to the manifest's `day` / `night` /
`ir` tags. How a scene is decided: [Night and IR](night-ir.md).

### As served

Off by default: a run measures the bare model. Turn it on with `benchmark.served`, CLI
`benchmark --served`, or the page's Run settings checkbox *As served*. Each model then also runs
with the serving settings Blue Iris gets it with, in the service's order:

1. the frame's scene;
2. its `preprocess` / `night_preprocess`;
3. the threshold of the scene (`night_threshold` on night / IR frames when set);
4. the filter rules (`label_thresholds`, the night rules, `person_aspect`, `min_box_area_frac`,
   `suppress_overlaps`);
5. the object filter;
6. the `verify` verifier (fail-open, as served).

- Night / IR frames of a model with a `night_model` are answered by the night model with its own
  settings, compiled on the same device. When the night model is not a served model or does not
  load they run on the model itself, as the service falls back, and the result says why
  (`served.night_fallback`, beside `served.night_routed`).
- Static-box memory is left out (it is per-camera history).
- Timing is what the request costs (enhancement, filters and verifier included; a night frame's
  inference is the night model's).
- The threshold curves stay exact at every threshold: what the service returns at each threshold is
  scored, so a weak `potted plant` box only suppresses a person below its own confidence, as it does
  when served.
- The results are stored as `<model>+served`, apart from the bare `<model>` results (history,
  Compare and the stored predictions treat them as one more model); `auto` device ordering, the
  device recommendation and Apply read the bare results only.
- A result records the fingerprint of the settings it ran with, and `GET /v1/benchmark` marks it
  `stale_rules: true` once the model's (or its night model's or verifier's) serving settings
  change; a new day threshold does not, since the curves already cover it.
- `--served` is refused together with `--variants`.

### Burst test

Off by default; turn it on with `benchmark.burst`, CLI `benchmark --burst [C,K,I]`, or the Run
page's Options *Burst test*. Run it when choosing a device for many cameras.

The timed runs send one image at a time, but a Blue Iris with several cameras sends them together
(each trigger is 1 + "real-time images" a fixed time apart), and then the queue decides how long the
last answer takes.

- **The worker.** After each model x device's timed runs, the benchmark drops its own compiled
  copy, then starts a temporary worker of the serving code on exactly that device: the same compile
  tuning and inferences in flight, a decode + preprocess pool sized as the service sizes its own,
  `worker_queue_size` and `request_timeout_secs`, and the threshold the timed run used there (the
  model's serving rules in an As served run, the bare model otherwise; the night model and the
  verifier are other workers and stay out, and nothing is saved or collected). It never joins the
  served models: Blue Iris never reaches it and the served models keep answering beside it (two
  copies of the model at most, the serving one and this one).
- **The load.** Three bursts: in each, C cameras trigger at once and each sends K frames I ms apart
  (default 8 x 4 x 500 ms), the next burst K x I + 2 s later and at least 2 s after the last answer.
  The frames are the run's, Your cameras first, sent as their encoded bytes through the path an
  upload takes after its body is read (the queue-full and timeout rules included).
- **What is recorded.** The load is open loop: each request's latency counts from when it was due,
  so a send that ran late still counts from its intended time and queue wait is in it
  (`burst.latency_ms` p50 / p95 / p99). A trigger lasts from its first image being due to its last
  answer (`burst.trigger_ms`, "last answer"). Each refused request is counted once, by the reason its
  own answer carries (`burst.refused`: `queue_full`, `timeout`, `worker_gone`, ...; `error` for a
  failed answer without one, so answered + refused = requests), with the most requests waiting at
  once, the live requests and the GPU video-decode load meanwhile, as for the timed runs.
- **Stopping.** Afterwards the worker is stopped and waited for at most the request timeout + 5 s
  (its thread frees the device memory as it ends); a worker still compiling, or blocked in the
  runtime (a GPU reset), is left behind to end on its own and the burst's notes say so. A cancel
  stops a burst (also during its worker's load) within a fraction of a second, and a device the
  worker cannot load on, or not within 10 min, records why and the run goes on.
- **Where it shows.** The speed budget then applies to the burst p95 (Compare's *p95 (burst)*,
  *Burst p95* and *Last answer* columns, its row details and the Speed tab), the CLI prints a burst
  line per device, the HTML / Markdown report has a *Burst test* table and the history records the
  burst p95 with the requests sent and refused ([History](#history)).
- **Refused requests count against speed.** The p95 covers the answered requests only, so a combo that
  refused more than 5% of the burst requests is "too slow", with or without a speed budget. When none
  was answered, its p95 reads "no answer"; the time of one image at a time never stands in for it. A
  burst that sent nothing (its worker did not load) reads "not measured", and the p95 of one image at a
  time is judged.

It is off by default because it adds 10 s to a minute per combo, more when the queue backs up (the
Run page's estimate includes it), and loads the device like a busy Blue Iris. On an iGPU that also
decodes Blue Iris' video (Quick Sync), a run beside the live service is the realistic one; its
video-decode load is recorded.

### Accuracy

- AP@0.5, AP@[.5:.95] (COCO 101-point), precision/recall/F1 at the confidence the model serves on
  the device, recall by object size, by dataset and by tag (day/night, complexity, resolution,
  crowd, small objects, the computed scene).
- Scored classes: person, bicycle, car, motorcycle, bus, truck, dog, cat, bird, horse as far as the
  model has them (IPcam `vehicle` = car/truck/bus); AP over all of a COCO model's classes is
  reported too.
- AP50 and AP50-95 are the average over the classes with at least 20 labelled objects in the scored
  images (`MIN_CLASS_GT`; every class with objects when none has 20, said so). Rarer classes keep
  their own AP in *By class*, marked "too few to judge", and stay out of the headline (a set of 950
  cars, 180 persons and 2 cats would otherwise let the 2 cats decide a third of it). The page, the
  CLI and the report name the averaged classes; results of older versions keep the mean over every
  class they were saved with.
- The frame ROC AUC's class average follows the same rule (20 frames with the class).

### False alerts

Counted on empty frames, and per class on the frames without that class (*False alerts by class*; a
frame whose only box of the class is an unsure region is left out).

- Only the classes a dataset labels count on its frames: an empty frame has no object of any scored
  class its dataset labels (unsure regions alone still leave it empty), and it alerts at a threshold
  when one of its detections of such a class outside every unsure region is at or above it.
- A vehicle-only set such as `bmd45-cctv` adds no frames without a person.
- A camera that always sees a parked car has no empty frame, so its false person alerts show only in
  the person row: frames without a person that still got a person detection at the threshold.
- The run history compares that rate between runs (lower is better).

### Frame-level ROC AUC

What Blue Iris decides: alert on this frame or not. Box-level ROC is undefined for detection, so
each frame is one sample per scored class:

- positive when it has a non-ignored object of the class, negative when it has none (frames whose
  only objects of the class are ignore regions, and classes a dataset does not annotate, are left
  out);
- its score is the top confidence of the class in the frame (0 without a detection).

AUC is exact (Mann-Whitney U, ties count half), per class, macro over classes (the headline) and
micro (pooled), with the ROC curve and frame TPR / FPR (alert rate on frames with an object /
false-alert rate on frames without) at the configured and best thresholds (configured: the device's
confidence profile when it has one, else the model's threshold, else the global one). It uses the
0.05+ predictions: lower scores count as 0, which can only understate the AUC slightly.

### Grades

| Grade | Speed (full-request p50) | Accuracy, `ap50` | Accuracy, `roc_auc` |
|---|---|---|---|
| A | < 50 ms | >= 0.70 | >= 0.95 |
| B | < 100 | >= 0.60 | >= 0.90 |
| C | < 200 | >= 0.50 | >= 0.80 |
| D | < 400 | >= 0.40 | >= 0.70 |
| F | else | else | else |

- Accuracy is graded by `benchmark.accuracy_metric` / `--accuracy-metric`:
  - `ap50` (default): AP@0.5 over the classes with 20 or more objects (see *Accuracy*), blended 20%
    with small-object recall;
  - `roc_auc`: macro frame ROC AUC; 0.5 is chance.
- Overall = weighted grade points (`benchmark.weights`, default 60% accuracy / 40% speed).
- The metric also drives the ranking and the device recommendation's accuracy tie (0.015 AP50,
  0.01 AUC).
- Results kept from earlier runs are re-graded with the current metric when a run is saved.

### Agreement

When the run includes a CPU device (`openvino:cpu`, else `ort:cpu`), every other device of the model
is compared with it image by image over the images both ran (by dataset and file name).

- Both are compared at one confidence: the checked device's served confidence, applied to both
  devices' 0.05 predictions (results reloaded from `benchmark.json`, which keeps none, use the
  stored predictions at the higher of the two served confidences). The check catches a broken
  device path, not a difference between saved confidence profiles.
- Per image: the matched objects (same label, IoU >= 0.5) over the larger of the two counts (1 when
  both found nothing), averaged over the images, plus the mean confidence difference of the matched
  pairs.

| Verdict | Matched share | Confidence difference |
|---|---|---|
| *Agrees* | at least 0.8 | at most 0.05 apart |
| *minor* | at least 0.5 | at most 0.15 |
| *disagrees* | else | else |

A verdict needs both columns; anything else is *disagrees*.

Without a CPU device in the run (the default: each model on the device it runs on) a device is
*not checked against CPU*.

### Recommendation

- The best-graded device that agrees with the CPU reference (or is it) is recommended.
- A device with minor differences or that disagrees (e.g. a broken FP16 path) is reported, never
  recommended.
- An unchecked device is recommended only when it is the only device of its model that ran (so a
  default run still recommends the configured device), never over or beside another device; the
  measured `auto` order follows the same rule.
- A device that refused more than 5% of its burst test's requests is passed over while another one that is
  as accurate did not. When all of those did, the one that refused the smallest share is recommended, and
  speed decides between equal shares. The recommendation names each device passed over and what it refused.
  Without a burst test nothing changes. The measured [`auto` order](devices.md#benchmark-order) puts such a
  device after the ones that kept up; when all of them refused too many, it goes by speed.
- Within 5% of the best p50 the configured device is kept, unless it did worse in the burst test: it refused
  more than 5% and the best one did not, or refused a smaller share.
- The page and the report also rank the models ("best model for this machine").

### Confidence threshold

The same low-threshold (0.05) predictions are scored at every confidence threshold, without extra
inference: TP/FP/FN, precision, recall, F1, F2, false positives per image and false alerts per 100
empty frames, overall, per dataset, per tag (day, night, small objects) and per class.

This is the curve on all frames of the run. The threshold a save writes is picked for the goal instead
([One rule for saving](#one-rule-for-saving)).

**The curve's best.** The best threshold per model is chosen on the 0.01 grid: every step from 0.05 to 1.00
is scored exactly (filtering 0.05-threshold output at a higher threshold equals running at it, NMS
included). The steps scoring within 0.002 of the best one form runs, and the middle of the widest run
is taken (the lower middle for an even count; equally wide runs: the higher one), so the pick is
always a step that scores within 0.002 of the best.

**The objective** is `benchmark.threshold_objective` / `--threshold-objective`:

| Objective | Picks |
|---|---|
| `f1` | default |
| `f2` | favor recall: fewer missed people |
| `f05` | F0.5, favor precision: fewer false alerts |
| `precision:<p>` | highest recall with precision >= p, e.g. `precision:0.9` for fewer false alerts |
| `recall:<r>` | highest precision with recall >= r |
| `recall_at_fa:<N>` | highest recall with at most N false alerts per 100 empty frames, N in (0, 100], e.g. `recall_at_fa:5` |
| `youden` | highest frame-level TPR - FPR, Youden's J |
| `fpr:<x>` | highest frame alert rate with at most x of the frames without an object alerting, e.g. `fpr:0.05` |

- A target that no step reaches picks the closest step (most precise, highest recall, fewest false
  alerts) and is never applied.
- `youden` and `fpr:<x>` count one sample per frame: positive when it has an object of a scored
  class its dataset labels, negative when it has none (frames with only unsure regions are left
  out), scored by its most confident such detection outside every unsure region. The TPR / FPR shown
  beside their picks are these rates (the ROC curve and ROC AUC keep one sample per frame and
  class).
- On a dataset without ground truth the reference model is not scored at all (its detections are
  the labels), and a best threshold fitted on such a dataset is shown but never applied ("fitted on
  another model's detections, not on labels"); a value you type is.

### Goal, cross-validation and ranks

One goal decides how combos (a model on a device) are compared and which confidence is suggested:
`benchmark.goal`, `GET /v1/benchmark/compare`, `GET /v1/benchmark/tune`, CLI
`benchmark --goal <spec> [--tune-for] [--goal-classes] [--speed-budget]`. Its keys
([Benchmark settings](../reference/config.md#benchmark-settings)):

- `optimize_for` is a threshold objective (scored at each combo's cross-validated confidence) or a
  rank-only metric (`ap50`, `ap50_95`, `roc_auc`, `grade`; their confidence is picked for
  `tune_for`);
- `classes` limits what counts;
- `speed_budget_ms` marks slower combos "too slow". One that refused more than 5% of its
  [burst test](#burst-test)'s requests is too slow without a budget too.

#### Counts

TP / FP / FN at IoU 0.5 of the counted classes on the 0.01 grid (0.05 to 1.00, every value exact).
An empty frame has no counted object (unsure regions alone leave it empty) and a false alert is an
empty frame with a counted detection outside every unsure region: FA/100 = false alerts per 100
empty frames. Youden, `fpr:<x>` and ROC AUC use one sample per frame.

#### Cross-validation

The frames are grouped by camera day: on Your cameras, and on held-out and exported sets, whose frames
name their camera and date. Frames of one camera on one day look alike, so a fold must not see some and be
judged on others. An image without a known camera and date (every image of the built-in sets) is a group of
its own. The groups are dealt into K = min(5, groups) folds by the SHA-256 of the group (stable: the same
day always lands in the same fold). Each fold's confidence is picked on the other folds and counted on it; the pooled counts are
the reported figures (P, R, F1 / F2 / F0.5, FA/100, frame TPR / FPR). The suggested confidence is the
pick on every frame.

#### Targets

Targets (`precision:p`, `recall:r`, `recall_at_fa:N`, `fpr:x`) are judged on the 95% Wilson bound:

- the pick needs precision's (recall's) lower bound >= p (r), the upper bound of the false alerts
  per empty frame x 100 <= N, the frame FPR's upper bound <= x;
- a target is met when that holds on the cross-validated counts; an unmet target is shown and never
  saved.

On a synthetic detector a `precision:0.9` pick on its bound held on fresh frames in 98.5% of 200
trials, the point estimate in 53%.

- A 100% target (`precision:1`, `recall:1`, `fpr:0`) can never be shown on a finite set (its bound
  never reaches it) and is refused: use 0.99 or lower (fpr 0.01 or higher).
- `recall_at_fa:N` needs enough empty frames: even with no false alert at all, the upper bound of
  FA/100 on E empty frames is 100 x 3.84 / (E + 3.84), so the target can be met only with more than
  about 384 / N - 3.84 empty frames of the counted classes (N = 5: about 73 empty frames; N = 1:
  about 381).

#### Intervals

A cluster bootstrap over the groups with a fixed seed (the same results give the same interval):
1,000 resamples of the groups' counts for a threshold objective, 200 for AP50, AP50-95, ROC AUC and
the grade (recomputed from the resampled frames' matches); 95% percentile interval. Two combos on the
same frames are compared pair by pair (the same resamples): "clearly better" when the interval of
the difference excludes 0.

With labelled objects of the counted classes on fewer than 2 camera days there is no interval: every
resample would know the objects of one day only, so the interval would be far too narrow or have no
width. The figures then show without a ±, no combo is called clearly better or worse, and the headline
says so. ROC AUC and `youden` rest on the frames without an object as much: for them those must be from
2 camera days too. An image that is a group of its own counts for itself.

#### Ranks

Combos are ordered in four bands:

1. combos within the budget with the target met, by the goal metric;
2. the ones over the budget, and those that refused more than 5% of the burst requests ("too slow");
3. those whose target is not met;
4. models that trained on these frames.

The first combo is rank 1; each next one is compared with the group leaders so far, best first, and
shares the rank of the first one it is not clearly worse than; clearly worse than all of them, it
starts a new group at its position (so a combo with a wide interval that is not clearly worse than
the best shares rank 1). Without an interval no combo is clearly worse than another, so a band shares
one rank: they cannot be told apart.

The headline names the best combo and exactly the combos not clearly worse than it (`vsBest`). Without
an interval it names only the best and why it cannot be told from the others. When nothing meets the
goal it says why. When no combo scores above 0 (for ROC AUC above 0.5, which is guessing) it names no best
one; for the goal Grade, which counts speed too, that is when none has an AP50 above 0 or every Grade is 0 points.

#### Low confidence

- Under 4 groups (camera days, or images where none is known) or 50 labelled objects of the counted classes the figures are in-sample (at the
  pick on every frame), flagged `lowConfidence` with the reason; the interval is still computed
  (from 2 camera days with labelled objects on) and Save asks to confirm. In-sample figures flatter:
  the same set cross-validated often shows a lower one.
- Labelled objects on fewer than 2 camera days ([Intervals](#intervals)) are low confidence too, however
  many frames there are. A held-out set of fewer than 4 camera days therefore asks before its threshold is
  saved, also when a trained model becomes the default.
- A fold whose other folds hold nothing to pick on (no counted object or, for `youden` and the `fpr` and
  `recall_at_fa` targets, no frame without one) is counted at the pick on every frame: the figures are
  partly in-sample and flagged the same way. The reason names what was missing.
- A curve on which every grid value scores within 0.002 of the best (the model finds none or almost none
  of the labelled objects, or every scored frame is answered by the night model or held at a fixed night
  threshold) gives `pickInformative: false` and the pick is not
  savable.

#### Breakdowns

At each combo's cross-validated picks:

- per scene (metric, recall, FA/100, objects; under 50 objects flagged);
- per class (objects, P, R, F2, AP50, false alerts per 100 frames without the class);
- per camera on Your cameras (frames, objects, recall, FA/100, worst scene, worst first);
- speed (stage p50s, p50 / p95 / p99 of the set's frames, first load).

#### History

History records per run and device the goal metric with its interval (`goal`), the live load
(`live_requests_per_min`) and the burst test (`burst_p95_ms`, `burst_load`, `burst_requests`,
`burst_refused`). The A/B comparison calls a goal change only when the two runs' intervals do not
overlap, and none when a run has no interval. Runs saved before 0.3.1 hold one also from a single camera
day. Where that interval has no width (both ends equal, with low confidence) it is read as none; one
with a width cannot be told from a real one. Newer runs record on how many days their labelled objects
are (`goal.object_days`), so an interval without width counts there. Runs saved before 0.3.1 counted
each frame of a held-out or exported set on its own, so their intervals may be too narrow. History cannot tell
those sets from another folder of yours, so on every set except Your cameras and the built-in ones the goal
metric shows, but is not judged against such a run.

When the labels changed between two runs, a better score can come from the labels alone. So History shows their
accuracy, goal metric and suggested threshold, but does not judge them:

- The run has the chip *other labels*, the reason stands beside its figures, and its goal metric is a hollow point
  on the trend. Speed is still judged when both runs have the same number of images.
- What counts as a change: a corrected label, an image added, removed or renamed, and, for Your cameras, other
  classes (`collect.classes`) or a size floor (`collect.size_floor`) that now leaves out other objects. Another
  picture under the same name is not noticed.
- With another number of images (you reviewed new frames of Your cameras, for example) nothing is judged.
- To compare again, benchmark once after a round of corrections: later runs are judged against that one until the
  labels change again. If an older run is pinned as the baseline, pin the new one instead. Re-score does not help
  here: it updates the saved results, not the runs already in History.
- Runs saved before 0.3.1 did not record their labels and are judged as before.

Burst tests compare only when both runs have a burst result, under the same load. A run that refused
more than 5% of the requests is worse than one that did not; when both did, there is no verdict. Neither
is there one against a run saved before 0.3.1, which did not record the refused requests: both values
show, with the reason. A burst without an answer shows "no answer".

The page shows one device at a time. A run that was made for another goal (another metric or target, other
classes, or a Grade with another accuracy weight) shows its figure with that goal's name, and a hollow point on the trend: the two do not compare. The
comparison of two runs has the earlier one first, and each change is the later run against the earlier one.
Runs saved before 0.3.1 do not say the weight of their Grade; they are compared as if it was the same.

`benchmark` prints the Compare view after a sweep (`--json`: `compare`); `--threshold-search` adds each
combo's cross-validated pick and interval. A `-` instead of a rank means that the row is not ranked, with the
reason beside it. The line under the table says when there was too little data to cross-validate.

#### One rule for saving

The Tune step's Save and Save all, `POST /v1/benchmark/apply-profiles` and `apply-threshold` with
`all=1`, and `benchmark --apply-threshold` all write the Tune view's suggestion (the pick on every
frame for the goal, its target judged on the 95% bound). It is picked on the classes the model itself
knows, so it does not depend on which other models you compare it with; Compare's *Suggested threshold* is
picked on the classes all of them have and can differ.

The page saves what it shows: the image set you chose there and, while you try a goal without saving it, that
goal; the page then says so, and also when the results were measured on other hardware. The API's `all=1` and
the command line take each model's own default set (*Your cameras* where the model ran on them, else the
labelled set with the most frames) and the saved goal; on the command line `--goal`, `--tune-for`,
`--threshold-objective` and `--goal-classes` choose another.
`apply-threshold` is for scripts: the pages use `apply-profiles`.

- A pick that must not be saved (another model's detections, a target not met, a flat curve) is left
  alone and named.
- A low-confidence one is asked about on the page (*Save all* asks once for all of them), needs `confirm=1` in
  the API and is written and marked by the CLI.
- One that was picked on images the model was trained on may be too high or too low for new images. *Save all*,
  the API's `all=1` (also with `confirm=1`) and the CLI leave it alone and name it. So they do on *Your cameras*
  when the record of the model's training cannot be read. To save it all the same, choose the model on Tune and
  press Save, which asks first, or give the value yourself: on the slider, or with `threshold=` or `profile=` in
  the API. This does not happen with frames the benchmark left out because the model had seen them, nor with a
  model that has no training record now and had none when it ran. *Use as default* does not look at it and shows
  the share of such frames instead ([Trained-on share](../training/trained-models.md#trained-on-share)).
- `--apply-threshold` benchmarks again, on the config's datasets unless `--dataset` names others
  (`--max-images` counts too), and writes what that run picks. That can differ from the values shown before.
  With `--threshold-search` it writes the values of the stored results, without a run.
  For an installed service add `--config <file>` with the service's config and run the command as the service's
  account: without it the command uses the config file beside the program and the results stored there.
- The report, and the command line after a run, name the value that Tune saves ("Confidence threshold to
  save") and the image set it was picked on: choose that set in Tune to save the same value. For results that are
  not stored (`--no-save`) they say so instead. The run's own
  `threshold` advice in `benchmark.json`, the curve's best on all frames, is kept for the curve and older
  readers. It is marked as that, and none of the saves above takes it; the Config page fills it in when you
  choose another device there ([Save the device and the threshold](#save-the-device-and-the-threshold)).

## Reference

- [Benchmark settings](../reference/config.md#benchmark-settings): every `benchmark.*` key with its
  default (**Save as default** on the page writes them; all apply at once, read when a benchmark
  starts).
- [`blue-onyx-prism benchmark`](../reference/cli.md#blue-onyx-prism-benchmark): every option.
- [Benchmark image sets](../reference/bench-images.md): the built-in sets, their manifests and
  licences.
- [HTTP API](../reference/http-api.md#routes): the `/v1/benchmark*` routes.

## Related

- [Devices](devices.md): device specs, `auto` and how measured results order it
- [Models](models.md): adding and choosing models
- [Web UI](web-ui.md): the other pages, and how tables sort (*Best first* on Compare)
- [Night and IR](night-ir.md): night models, night thresholds and filters that *As served* measures
- [Trained models](../training/trained-models.md): a trained model compared on Your cameras
