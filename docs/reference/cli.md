# Command line

`blue-onyx-prism` runs the service when started without a command, and every management task with
one: downloads, devices, models, accounts, benchmarks and training. This page has the training
commands with their notes first, then every command and option, generated from the program itself.

- [Training commands](#training-commands): `blue-onyx-prism train ...`, with what the options do.
- [Every command](#every-command): each command's purpose, usage and options, as `--help` prints
  them.

Commands that act on an installed service (`admin-token`, `user`, `setup-code`, `tls-*`,
`hf-login`) take `--config <file>` with the service's config and must run as the service's account.

## Training commands

```sh
blue-onyx-prism train capability [--json]
blue-onyx-prism train estimate --model rfdetr-small --images 2000 --epochs 100 [--batch 8] [--imgsz 512]
blue-onyx-prism train classes --dataset <export> [--dataset <export>] [--scene night+ir] [--rename a=b] [--json]
blue-onyx-prism train prepare --dataset <export> [--dataset <export>] [--scene night+ir] \
    [--classes person,car,dog,cat,raccoon] [--excluded background|drop-frame] \
    [--rename motorbike=motorcycle] [--public [--allow-large]] \
    [--balance class,scene,camera,camera-day|off] [--balance-strength 0.5] [--balance-max-repeat 4] [--balance-cap 3] \
    [--static-cap 20 (0 = off)] (--out <dir> | --dry-run)
blue-onyx-prism train run --model yolo26n [--model rfdetr-nano ...] --dataset <export> \
    [--scene all|day|night|ir|night+ir|day+ir ... (repeat for a comparison)] \
    [--classes a,b] [--classes c] [--rename from=to ...] [--excluded background|drop-frame] \
    [--balance class,scene,camera,camera-day|off] [--balance-strength 0.5] [--balance-max-repeat 4] [--balance-cap 3] \
    [--static-cap 20 (0 = off)] [--epochs 100] [--patience 15 (0 = off)] [--batch 16] [--imgsz 640] [--lr 0.001] [--lr-schedule cosine|linear|step] [--lr-min-factor 0.05] [--select-metric map|map50|f1|f2|f0_5|iou] [--night-aug] [--aug-dark p --aug-noise p --aug-gray p] \
    [--name n] [--install-dir <dir>] [--gpu cuda:N] [--benchmark-set nir-night] [--benchmark-device ort:cuda:0] [--no-register] [--no-benchmark] [--keep-work] [--allow-large] [--ignore-memory-check] [--verbose]
blue-onyx-prism train import --path <video, image or folder> [--camera c] [--frames 200] [--select siglip|dhash] \
    [--scene 0.01] [--max-fps 1] [--every 10] [--dedup 6] [--dedup-window 10] [--no-balance] \
    [--max-candidates 1500] [--workers 0] [--hwaccel auto|off] \
    [--license "own footage"] --confirm-license [--allow-large] [--keep-work] [--ignore-memory-check] [--verbose] \
    [--out-dir <dir> [--review-folder]] [--autolabel | --autolabel-with-model <model>] \
    [--reject-below 0.3] [--accept-auto]
blue-onyx-prism train import --url <video URL> --license "CC BY 4.0" --confirm-license [...]
blue-onyx-prism train import --dataset meva-sample [...]
blue-onyx-prism train import --list-datasets
blue-onyx-prism train autolabel [--frames "scene=ir,status=unreviewed,import=any,limit=200"] \
    [--gdino tiny|base|large|off] [--no-rfdetr] [--vlm 2b|4b|8b|off] [--no-siglip] [--classes a,b] \
    [--no-vlm-batch] [--vlm-min-score 0.2] [--no-prefetch] [--discard-on-cancel] [--gpu cuda:N] [--allow-large] \
    [--night-enhance clahe|none|gamma:<g>|...] [--mdv6 [--mdv6-threshold 0.2]] [--ignore-memory-check] [--verbose]
blue-onyx-prism train autolabel --sam3 [--dry-run] [...]   # SAM 3 in MM-Grounding-DINO's seat; --dry-run only previews
blue-onyx-prism hf-login | hf-logout      # Hugging Face token for the SAM 3 download
blue-onyx-prism train overlaps [--frames "scene=ir,camera=patio,limit=200,again=1"] [--gpu cuda:0] \
    [--allow-large] [--ignore-memory-check] [--dry-run] [--verbose]    # suggestions for overlapping boxes; changes no box
blue-onyx-prism train refine [--dry-run] [--folds 4] [--epochs 8] [--frames "scene=ir,camera=patio"] \
    [--gpu cuda:N] [--allow-large] [--ignore-memory-check] [--verbose]    # dataset check by fold models; changes no box
blue-onyx-prism train refine --with-model <name> [--dry-run] [--frames ...] [--no-tighten]   # quick check:
    # a model trained here judges the reviewed frames it never trained or validated on; no training
blue-onyx-prism train autolabel --with-model <name|local:<file>|resource:<id>> [--threshold 0.3] \
    [--device <spec>] [--accept-score-model 0.8] [--missing-only [--missing-reviewed-only]] [--confirm-license] \
    [--allow-large] [--frames "status=any,..."]
blue-onyx-prism train list
blue-onyx-prism train retry-export <run> [--no-register] [--no-benchmark]    # a failed run's best checkpoint -> the model
blue-onyx-prism train remove-env
```

`--epochs` and `--patience` default to the family's recommendation ([Starting points and
convergence](../training/train.md#starting-points-and-convergence)). To finish a run
early while it trains, with a model of its best epoch, create the file `<run dir>/work/stop-request` (for a
run of the service, *Finish now* on the Jobs tab does it). Ctrl-C cancels all runs of the command instead:
the one in training makes no model, and `--keep-work` only leaves its checkpoints. `--scene` is
repeatable: several scenes (or models x scenes) run one after another on the same held-out frames and the
comparison table is printed at the end. `night` alone is night frames only; use `night+ir` for both.
`--balance` takes axes comma-separated and/or repeated (no flag: `training.balance`, else off); the
strength, max repeat and cap flags change that default's values. See [Assembly](../training/export.md#assembly)
step 7. `--static-cap N` (`prepare`, `run`) overrides `training.static_cap` for this command (0 = off; see
the static cap in step 3). `prepare --dry-run` writes nothing and prints images per epoch before -> after, boxes and frames per
class, frames per scene, the top cameras (and camera-days), dropped frames and warnings; `prepare` and
`run` print the balance summary. `--ignore-memory-check` (`run`, `import`, `autolabel`, `overlaps`,
`refine`) starts a job the memory commit check would refuse on Windows ([Memory commit check before a
job](../training/train.md#memory-commit-check-before-a-job-windows)); `prepare --dry-run` says when a run would be refused now.

Model labels: `yolo26n`..`yolo26x`, `yolo11n`.., `yolov8n`.., `rfdetr-nano|small|medium|base|large`,
`rt-detrv2-s|m|l|x`, `dfine-s|m|l|x`.

**Beside the service.** A training folder has one writer of `runs.json` and `tasks.json`: the queue
that holds `<training dir>/.queue.lock` (a zero-byte lock file that stays). The service's queue takes
it when it starts and keeps it while it runs. It starts with the first job started on a page, *Retry
export* or *Remove* (looking at a page does not start it, nor does a refused form of the Train tab), or
with the service when its last stop or a crash interrupted a training run;
a `train` command takes it for as long as it runs. So `train run`, `train retry-export`,
`train import`, `train autolabel`, `train overlaps` and `train refine` refuse while the service's queue
owns the folder ("the service's training queue owns <dir>; queue it on the Train tab, or stop the
service and run the command again"), before writing anything. While a command owns it, the Train tab
shows that command's runs and jobs as the files hold them and refuses to queue or remove ("another
blue-onyx-prism process (a `train` command) is using the training folder <dir>; wait for it to finish,
then try again") and to cancel, finish, pause or resume. *Finish now* then names the file that finishes the
run early; Ctrl-C in the command cancels all its jobs. A queue that has started takes the folder over at the
next visit after the command ends. `train list`, `--dry-run` and the pages only
read: they never write or move the files, and they show a job interrupted only when no queue holds the
lock (and, for a run, no process holds its busy marker `<training dir>/<run id>.busy`, which a run holds
while it trains). Remove with files, Retry export and the Storage card's Remove of an export refuse a
run whose busy marker another process holds. `train list` also names run folders (holding `train.log` or
`history.jsonl`) with no record in `runs.json`: a finished run whose record was not saved, a run you removed
from the list, or one an earlier version lost. They are only listed. If the service is running, look at its Jobs
tab first, and delete only what you do not need. When not every record is known (`runs.json` is missing, damaged,
not readable or of a newer version, a damaged one was set aside as `runs.json.corrupt-<time>`, or a training is
using such a folder), it says so instead. Keep the folders then: they may be finished runs.

## Every command

Generated from the program's own help by a test (`BOP_UPDATE_DOCS=1 cargo test --lib cli_reference`
rewrites it); do not edit between the markers.

<!-- cli:begin -->
### `blue-onyx-prism`

Blue Iris compatible object detection service on native OpenVINO

| Option | Meaning |
|---|---|
| `--config <CONFIG>` | Path to the JSON config file (default: \<exe_dir>/blue_onyx_prism_config.json). |
| `--port <PORT>` | HTTP listen port. |
| `--bind-address <BIND_ADDRESS>` | Address to listen on (config `bind_address`, default 0.0.0.0; 127.0.0.1 = this machine only). |
| `--model <MODEL>` | Model file (.xml OpenVINO IR or .onnx). Replaces the configured model list unless already present in it. |
| `--family <FAMILY>` | Model family for --model. Values: `auto`, `yolo26`, `yolo5`, `yolo8`, `rtdetr`, `detr`, `rfdetr`. |
| `--classes <CLASSES>` | Class names YAML for --model. |
| `--default-model <DEFAULT_MODEL>` | Name of the model that serves `/v1/vision/detection`. |
| `--device <DEVICE>` | Inference device spec, one of: auto, openvino:gpu[.N], openvino:cpu, openvino:npu, ort:cuda[:N], ort:tensorrt[:N], ort:directml[:N], ort:coreml, ort:cpu (legacy GPU, GPU.N, CPU, NPU mean OpenVINO). Case-insensitive. `list-devices` shows what can run on this machine and what `auto` picks. |
| `--gpu-index <GPU_INDEX>` | Device index added to a GPU device spec that has none (GPU -> GPU.N, ort:cuda -> ort:cuda:N). |
| `--force-cpu` | Force CPU inference, for this run only (not written to the config; see `force_cpu`) |
| `--confidence-threshold <CONFIDENCE_THRESHOLD>` | Default minimum confidence, 0-1 (config `confidence_threshold`); a request's `min_confidence` above 0 overrides it. |
| `--object-filter <OBJECT_FILTER>` | Only report these labels, comma separated. |
| `--log-level <LOG_LEVEL>` | Values: `trace`, `debug`, `info`, `warn`, `error`. |
| `--log-path <LOG_PATH>` | Directory for the daily rolling log files (config `log_path`). |
| `--save-image-path <SAVE_IMAGE_PATH>` | Save annotated detections in this folder (config `save_image_path`). |
| `--save-ref-image` | Also save the unannotated image, for this run only (not written to the config; see `save_ref_image`) |
| `--request-timeout-secs <REQUEST_TIMEOUT_SECS>` | Longest time a request may wait in the queue plus processing, in seconds (config `request_timeout_secs`). |
| `--worker-queue-size <WORKER_QUEUE_SIZE>` | Per-model queue length; 0 = automatic from the timeout and the measured inference time (config `worker_queue_size`). |
| `--intra-threads <INTRA_THREADS>` | CPU inference threads; 0 = all physical cores but one on machines with 4 or more (config `intra_threads`). |
| `--cache-dir <CACHE_DIR>` | Compiled-model cache folder; "" turns the cache off (config `cache_dir`). |
| `--openvino-dir <OPENVINO_DIR>` | Directory with the OpenVINO runtime libraries (default: openvino in the data root, else the system install; config `openvino_dir`). |
| `--onnxruntime-dir <ONNXRUNTIME_DIR>` | Directory with the ONNX Runtime libraries (default: \<exe_dir>/onnxruntime, see `setup-onnxruntime`). |

### `blue-onyx-prism setup-openvino`

Download the OpenVINO runtime libraries next to the executable

| Option | Meaning |
|---|---|
| `--dest <DEST>` | Destination directory (default: \<exe_dir>/openvino). |
| `--archive <ARCHIVE>` | Use an already downloaded archive instead of downloading. |

### `blue-onyx-prism setup-onnxruntime`

Download the ONNX Runtime libraries next to the executable (for the `ort:*` devices)

| Option | Meaning |
|---|---|
| `--flavor <FLAVOR>` | Which package to install; auto picks from the detected hardware. Default: `auto`. Values: `auto`, `cpu`, `cuda`, `directml`. |
| `--dir <DIR>` | Destination directory (default: \<exe_dir>/onnxruntime). |

### `blue-onyx-prism download-models`

Download models from Hugging Face

| Option | Meaning |
|---|---|
| `--all` | Download every model in the catalog |
| `--name <NAME>` | Model name (repeatable). See `list-models`. |
| `--dir <DIR>` | Destination directory (default: the configured models dir). |
| `--add-to-config` | Append the downloaded models to the config file's `models` list |

### `blue-onyx-prism add-model`

Add a custom model file (or the directory holding it) to the config's models list

| Option | Meaning |
|---|---|
| `--path <PATH>` | A `.onnx` / `.xml` file, or the directory holding one. |
| `--name <NAME>` | Name in `/v1/vision/custom/{name}` (default: the file name without extension). |
| `--family <FAMILY>` | Model family (`auto` does not know a fine-tuned RF-DETR from elsewhere: `rfdetr`). Default: `auto`. Values: `auto`, `yolo26`, `yolo5`, `yolo8`, `rtdetr`, `detr`, `rfdetr`. |
| `--classes <CLASSES>` | YAML with the class names (default: `\<model>.yaml` beside it, then COCO-80). |

### `blue-onyx-prism list-models`

List downloadable models and whether they are present locally

| Option | Meaning |
|---|---|
| `--dir <DIR>` | Models directory to look in (default: the configured models dir). |

### `blue-onyx-prism fetch`

Download what the config needs (default), named resources, or everything for this platform: runtimes, ONNX Runtime flavors, NVIDIA libraries and models (for Docker builds and offline preparation)

| Option | Meaning |
|---|---|
| `--for-config` | Everything the config needs on this machine (the default without other flags) |
| `--resource <RESOURCE>` | Resource id (repeatable), e.g. `openvino-runtime`, `onnxruntime-cuda`, `nvidia-cuda-libs`, `model:IPcam-general`. See `list-resources`. Exportable models (`model:yolov8n`, `model:yolo26s`, `model:rfdetr-large`, `model:deimv2-n`, ...) are exported on this machine (sets up a pinned uv + Python toolchain in `\<data root>/tools` the first time, which needs --allow-large). |
| `--all-for-platform` | Every resource available for this platform (large ones need --allow-large) |
| `--allow-large` | Allow downloads over 500 MB (also config `allow_large_downloads`) |

### `blue-onyx-prism list-resources`

Show the downloadable resources for this platform: installed, needed by the config, or available, with sizes

| Option | Meaning |
|---|---|
| `--check-urls` | Instead, check that every pinned URL of every platform answers with its catalogued size (no full download; used by the weekly CI job). Exits non-zero on failure |

### `blue-onyx-prism benchmark`

Benchmark models with the production pipeline (same flags as `blue-onyx-prism-benchmark`). `--all-devices` times every runnable device per model, checks detections against the CPU, recommends the fastest agreeing device and saves `benchmark.json` (web UI Benchmark page); `--apply` also writes the recommended per-model `device` into the config file

| Option | Meaning |
|---|---|
| `--model <MODEL>` | Model file (.xml or .onnx), repeatable. Default: every enabled model in the config file. |
| `--family <FAMILY>` | Model family for --model (default: auto-detect). Values: `auto`, `yolo26`, `yolo5`, `yolo8`, `rtdetr`, `detr`, `rfdetr`. |
| `--classes <CLASSES>` | Class names YAML for --model (default: \<model>.yaml beside the model, else COCO-80). |
| `--device <DEVICE>` | Device spec, one of: auto, openvino:gpu[.N], openvino:cpu, openvino:npu, ort:cuda[:N], ort:tensorrt[:N], ort:directml[:N], ort:coreml, ort:cpu (legacy GPU, GPU.N, CPU, NPU mean OpenVINO). A GPU request falls back to CPU like the server does (without the warm-up check). Default: auto for --model, the configured device for config models. |
| `--all-devices` | Run every runnable device option (see `list-devices`; `benchmark.devices` of the config limits them) for each model, grade accuracy and speed, compare detections with the CPU reference, print the recommended device, and save the results to `benchmark.json` next to the config file (web UI Benchmark page). Cannot be combined with --device, --force-cpu or --compare-cpu. Two or more GPUs need --confirm-gpus |
| `--apply` | Implies --all-devices: write each benchmarked config model's recommended device into its `device` in the config file and print what changed (a running server applies it within seconds, or says that it waits for a restart). Two or more GPUs need --confirm-gpus. With --threshold-search and stored predictions: the stored recommendation, without a run |
| `--apply-threshold` | Implies --all-devices: write the confidence threshold suggested for each benchmarked config model on every device it ran on (the one Tune on the Benchmark page suggests for --goal, not the curve's best) into its confidence profiles (`device_thresholds` in the config file: the threshold used when the model runs on that device) and print one line per device. One that was picked on images the model was trained on is not saved, and its line says so. The model's `confidence_threshold` (used on devices without a profile) is left alone; a running server applies the profiles without a restart. Independent of --apply (devices); both may be given. With --threshold-search and stored predictions: picked on those, without a run |
| `--threshold-objective <THRESHOLD_OBJECTIVE>` | What the best confidence threshold optimizes: f1 (balance), f2 (favor recall: fewer missed objects), f05 (favor precision: fewer false alerts), precision:\<p> (highest recall with precision >= p, e.g. precision:0.9 for fewer false alerts), recall:\<r> (highest precision with recall >= r), recall_at_fa:\<N> (highest recall with at most N false alerts per 100 empty frames, e.g. recall_at_fa:5), youden (frame-level Youden's J, one sample per frame: alert rate on frames with objects minus false-alert rate on frames without) or fpr:\<x> (highest frame alert rate with at most x false alerts per frame without objects, e.g. fpr:0.05). Every 0.01 step from 0.05 is scored. Default: benchmark.threshold_objective (f1). |
| `--accuracy-metric <ACCURACY_METRIC>` | What the accuracy grade, the ranking and the device recommendation use: ap50 (box-level AP@0.5 with small-object recall) or roc_auc (macro frame-level ROC AUC: how well a frame's top confidence separates frames with objects from frames without). Default: benchmark.accuracy_metric (ap50). |
| `--goal <GOAL>` | What the comparison optimizes (benchmark.goal.optimize_for): a threshold objective (f1, f2, f05, recall_at_fa:\<N>, precision:\<p>, recall:\<r>, youden, fpr:\<x>; scored at each combo's cross-validated confidence pick) or a rank-only metric (ap50, ap50_95, roc_auc, grade). --threshold-objective and --accuracy-metric map onto it. Default: the config's goal. |
| `--tune-for <TUNE_FOR>` | The threshold objective a rank-only --goal picks the confidence for (default: benchmark.goal.tune_for, f1). |
| `--goal-classes <GOAL_CLASSES>` | The classes that count, comma separated (e.g. person,car; `all` = every scored class the set labels). Default: benchmark.goal.classes. (--classes is the class-names YAML of --model.). |
| `--speed-budget <SPEED_BUDGET>` | The p95 latency budget in ms (e.g. 250, 1.5s; `none` = no budget): slower combos rank after the others, "too slow", as do those that refused over 5% of the burst test's requests, budget or not. Default: benchmark.goal.speed_budget_ms. |
| `--threshold-search` | Search the best confidence threshold over the predictions stored by the last benchmark (`benchmark-preds.json` beside the config; no inference), filtered by --dataset, --tag, --class, --search-model, --search-device and --iou, for --threshold-objective (also `recall:\<r>`). Runs the benchmark first when nothing is stored |
| `--tag <TAG>` | --threshold-search: only images with this tag (repeatable: all must match), e.g. night. |
| `--class <CLASS>` | --threshold-search: only these scored classes (repeatable), e.g. person. |
| `--search-model <SEARCH_MODEL>` | --threshold-search: only these models (repeatable; default every stored model). |
| `--search-device <SEARCH_DEVICE>` | --threshold-search: the device whose predictions to use (default each model's recommended device). |
| `--iou <IOU>` | --threshold-search: matching IoU, more than 0 and less than 1 (default 0.5). |
| `--report <REPORT>` | Implies --all-devices: also write a standalone report of the saved results (`.html` or `.md`). With --threshold-search and stored predictions: of the stored results, without a run. |
| `--confirm-gpus` | Run a device sweep (--all-devices, also implied by --apply, --apply-threshold, --threshold-search and --report) that touches two or more GPUs. Without it such a sweep is refused before any model loads: a sweep across several GPUs has hung a machine. To sweep one GPU, list the devices in `benchmark.devices` of the config instead |
| `--no-save` | Do not write `benchmark.json` (--all-devices) |
| `--force-cpu` | Force CPU inference |
| `--image <IMAGE>` | One JPEG/PNG to run on (overrides the datasets). |
| `--dataset <DATASET>` | Dataset, repeatable: `cameras` (Your cameras: the reviewed frames of the config's review folder, each trained model without the frames it trained or validated on), a built-in set id (see --list-datasets), `sample` (the embedded image) or `dir:\<path>` (a relative path is under the current folder). Default: `benchmark.datasets` of the config. |
| `--images <IMAGES>` | A directory of images (same as `--dataset dir:\<path>`), with optional COCO JSON / YOLO ground truth (see --gt) and manifest.json tags. A relative path is under the current folder. |
| `--gt <GT>` | Ground truth for --images: a COCO instances JSON file or a YOLO labels directory (default: found in the directory). A relative path is under the current folder. |
| `--max-images <MAX_IMAGES>` | Images per dataset, evenly spread (0 = all). Default: benchmark.max_images_per_dataset. |
| `--no-image-cap` | Do not cut the run to the service's cap of 2000 images in total: every image of every dataset is benchmarked, and the results are held in memory until the run ends (a large folder with several models and devices can need many GB) |
| `--list-datasets` | List the datasets (built-in sets, their download state, the configured selection) and exit |
| `--rescore` | Score the stored predictions of the last run on Your cameras (`cameras`) again against the labels as they are now, without inference, and replace its ground-truth snapshot (`benchmark-gt.json`); frames reviewed since the run need a run. Then exit |
| `--reference-model <REFERENCE_MODEL>` | Model whose detections are the pseudo ground truth of datasets without ground truth (default: benchmark.reference_model, else the most accurate installed model). |
| `--accuracy-weight <ACCURACY_WEIGHT>` | Share of accuracy in the overall grade, 0..1 (default: benchmark.weights, 0.6). |
| `--repeat <REPEAT>` | Timed runs per image. Default: 100 for a single image, else benchmark.repeat_per_image. |
| `--warmup <WARMUP>` | Untimed warm-up iterations. Default: benchmark.warmup. |
| `--compare-cpu` | Also run on CPU and compare timings and detections |
| `--cache-dir <CACHE_DIR>` | Compiled-model cache directory ("" disables). Default: the configured cache dir. |
| `--threads <THREADS>` | CPU inference threads (0 = all physical cores but one on machines with at least 4). Default: the configured intra_threads. |
| `--no-low-priority` | Keep the normal process priority (default: below normal while a CPU device runs so the desktop stays responsive, normal for GPU devices; also off with benchmark.low_priority = false) |
| `--min-confidence <MIN_CONFIDENCE>` | Confidence threshold. Default: the configured confidence_threshold. |
| `--config <CONFIG>` | Config file for defaults (default: \<exe_dir>/blue_onyx_prism_config.json if present). |
| `--json` | Print machine-readable JSON instead of tables |
| `--variants <VARIANTS>` | Pipeline variants, a comma list (each model runs once per variant, results named `\<model>+\<variant>`): none (the plain pipeline), filters (the model's night / IR filter rules from the config, else the night-default preset: night threshold 0.5, night person 0.6, person width/height 0.2..0.9, drop person on potted plant), pre:\<mode> (enhance every frame), night-pre:\<mode> (night / IR frames only); join parts with + (filters+night-pre:clahe). \<mode>: none, grayscale, gamma:\<g>, clahe[:\<clip>[,\<tiles>]]. Default: none. --apply / --apply-threshold use the plain results only. |
| `--served` | Benchmark each model as served: with its own serving settings (preprocess / night_preprocess, filter rules, night_threshold, night_model routing of night / IR frames, verify), timed as the request costs in the service; results are named `\<model>+served`, beside the bare ones. Also on with benchmark.served (then --variants runs instead). Refused together with --variants. --apply / --apply-threshold use the bare results only |
| `--burst <C,K,I>` | Run the burst test after each model x device's timed runs: a temporary worker of the serving code gets C cameras triggering at once, each sending K images I ms apart, three bursts (open loop: each request's latency counts from when it was due), and the request latency incl. queue wait, the time to each trigger's last answer and the refused requests are recorded. `--burst` alone uses benchmark.burst's load (8,4,500 by default); `--burst C,K,I` sets it (cameras 1-32, images 1-20, interval 50-5000 ms). Also on with benchmark.burst.enabled. 10 s to a minute per model x device. |
| `-v, --verbose` | Show info-level logs (on stderr) |

### `blue-onyx-prism train`

Train a custom model on reviewed frames (needs an NVIDIA GPU or Apple silicon; see docs/training/train.md): `train capability`, `train estimate`, `train prepare`, `train run --model yolo26n --dataset <review export>`, `train list`, `train remove-env`

### `blue-onyx-prism train capability`

Show whether this machine can train, on which GPU, and which families and sizes fit

| Option | Meaning |
|---|---|
| `--json` | Print JSON |

### `blue-onyx-prism train estimate`

Estimate GPU memory and time of a run (rough constants, see docs/training/train.md "Estimates")

| Option | Meaning |
|---|---|
| `--model <MODEL>` | Model label: yolo26n, yolo11s, yolov8m, rfdetr-nano, rt-detrv2-s, dfine-s, ... |
| `--images <IMAGES>` | Training images. Default: `1000`. |
| `--epochs <EPOCHS>` | Epochs (default: the family's, config `training.epochs`). |
| `--batch <BATCH>` | Images per batch (default: 8). |
| `--imgsz <IMGSZ>` | Square input size (default: the size's own, 640 for YOLO). |

### `blue-onyx-prism train prepare`

Assemble the dataset of a run without training (prints the counts and warnings)

| Option | Meaning |
|---|---|
| `--dataset <DATASETS>` | Review export folder (YOLO layout), repeatable. Default: `training.datasets`. |
| `--scene <SCENE>` | Scenes of the training frames: all, or scenes joined by `+`: day, night, ir (default all). Behaviour change: `night` alone is night frames only and `ir` IR frames only; use `night+ir` for both (the old `night`). The held-out frames always keep every scene. Repeat the flag (`run --scene day --scene night+ir --scene all`) for one run per scene that are compared on the same held-out frames; `prepare` takes one. |
| `--classes <CLASSES>` | The model's classes in head order, comma-separated and/or repeated (default: every class of the datasets; `train classes` lists them). |
| `--excluded <EXCLUDED>` | What happens to an object of a label that is not in --classes: `background` (the frame stays, the object is background) or `drop-frame` (frames holding one are left out of training, so a look-alike is never taught as background; warns above 30 % dropped). Default: `background`. |
| `--rename <RENAME>` | Rename a label, `from=to` (empty `to` drops it), repeatable. |
| `--public` | Mix in the pinned public night subset (train-data:lila-night) |
| `--balance <BALANCE>` | Balance the training frames over these axes, comma-separated and/or repeated: `class`, `scene`, `camera`, `camera-day` (the days within each camera), or `off`. Rare groups get their existing frames repeated (oversampling, no new information): `class` in the style of LVIS repeat-factor sampling (a frame takes the largest factor of its classes), `scene` evens out day / night / IR, `camera` and `camera-day` even out cameras and the days of each. A group g repeats (largest / g)^strength times. The share of empty frames is kept. Held-out and validation frames are never balanced. Default: `training.balance`, else off. |
| `--balance-strength <BALANCE_STRENGTH>` | How hard --balance equalises, 0..1: 0.5 (default) is the square root of the ratio, 1 full equalisation. |
| `--balance-max-repeat <BALANCE_MAX_REPEAT>` | Most times balancing repeats one frame, 1..10 (default 4). |
| `--balance-cap <BALANCE_CAP>` | Also cap dominant groups: a group keeps at most this many times the median group size (at least 1; 3 is a good start). The cap DROPS frames of the larger groups, never reviewer-confirmed hard negatives and never the last box of a class. |
| `--static-cap <STATIC_CAP>` | Most training frames kept per static spot of those showing nothing but objects parked at static spots (the same car at the same place frame after frame); 0 keeps them all. Default: `training.static_cap` (20). |
| `--ignore <IGNORE>` | What a training frame with an unsure or too-small object (an ignore region, also a box under collect.size_floor) becomes: `background` (it trains with the object unlabelled; a frame of nothing else is left out, and validation never holds one) or `drop-frame` (every such frame is left out). Held-out frames keep the regions either way. Default: `training.ignore` (background). |
| `--out <OUT>` | Output folder (must not exist or be empty). |
| `--dry-run` | Plan only: print the split and the balance report (images per epoch, boxes and frames per class, frames per scene, top cameras) and write nothing |
| `--allow-large` | With --public: allow downloading the public night subset (about 926 MB, over the 500 MB limit). Also config `allow_large_downloads` |

### `blue-onyx-prism train classes`

The classes of the datasets with their box counts per scene (day / night / ir)

| Option | Meaning |
|---|---|
| `--dataset <DATASETS>` | Review export folder (YOLO layout), repeatable. Default: `training.datasets`. |
| `--scene <SCENE>` | Add an "in scope" column: the boxes of these scenes (all, or day, night, ir joined by `+`). |
| `--rename <RENAME>` | Rename a label, `from=to` (empty `to` drops it), repeatable. |
| `--json` | Print JSON |

### `blue-onyx-prism train run`

Train one model or several in a row, export, install, add to the config and benchmark.

Several --scene values (or several --model x --scene) queue one run per scene, share a comparison group and are benchmarked on the same held-out frames; a table of AP per scene is printed at the end. With early stopping on (the default) --epochs is a cap: a run stops once the validation mAP (or --select-metric) has not improved for --patience epochs and exports its best checkpoint. To finish a run early while it trains, with a model of its best epoch, create the file `<run dir>/work/stop-request` (the run dir is under the training folder, see `train list`). Ctrl-C cancels all runs of the command instead: the one in training makes no model. With --keep-work its checkpoints stay, but Retry export takes only a failed run, not a cancelled one.

| Option | Meaning |
|---|---|
| `--model <MODELS>` | Model label, repeatable (runs one after the other): yolo26n, yolo11s, yolov8m, rfdetr-nano, rt-detrv2-s, dfine-s, ... |
| `--dataset <DATASETS>` | Review export folder (YOLO layout), repeatable. Default: `training.datasets`. |
| `--scene <SCENE>` | Scenes of the training frames: all, or scenes joined by `+`: day, night, ir (default all). Behaviour change: `night` alone is night frames only and `ir` IR frames only; use `night+ir` for both (the old `night`). The held-out frames always keep every scene. Repeat the flag (`run --scene day --scene night+ir --scene all`) for one run per scene that are compared on the same held-out frames; `prepare` takes one. |
| `--classes <CLASSES>` | The model's classes in head order, comma-separated and/or repeated (default: every class of the datasets; `train classes` lists them). |
| `--excluded <EXCLUDED>` | What happens to an object of a label that is not in --classes: `background` (the frame stays, the object is background) or `drop-frame` (frames holding one are left out of training, so a look-alike is never taught as background; warns above 30 % dropped). Default: `background`. |
| `--rename <RENAME>` | Rename a label, `from=to` (empty `to` drops it), repeatable. |
| `--public` | Mix in the pinned public night subset (train-data:lila-night) |
| `--balance <BALANCE>` | Balance the training frames over these axes, comma-separated and/or repeated: `class`, `scene`, `camera`, `camera-day` (the days within each camera), or `off`. Rare groups get their existing frames repeated (oversampling, no new information): `class` in the style of LVIS repeat-factor sampling (a frame takes the largest factor of its classes), `scene` evens out day / night / IR, `camera` and `camera-day` even out cameras and the days of each. A group g repeats (largest / g)^strength times. The share of empty frames is kept. Held-out and validation frames are never balanced. Default: `training.balance`, else off. |
| `--balance-strength <BALANCE_STRENGTH>` | How hard --balance equalises, 0..1: 0.5 (default) is the square root of the ratio, 1 full equalisation. |
| `--balance-max-repeat <BALANCE_MAX_REPEAT>` | Most times balancing repeats one frame, 1..10 (default 4). |
| `--balance-cap <BALANCE_CAP>` | Also cap dominant groups: a group keeps at most this many times the median group size (at least 1; 3 is a good start). The cap DROPS frames of the larger groups, never reviewer-confirmed hard negatives and never the last box of a class. |
| `--static-cap <STATIC_CAP>` | Most training frames kept per static spot of those showing nothing but objects parked at static spots (the same car at the same place frame after frame); 0 keeps them all. Default: `training.static_cap` (20). |
| `--ignore <IGNORE>` | What a training frame with an unsure or too-small object (an ignore region, also a box under collect.size_floor) becomes: `background` (it trains with the object unlabelled; a frame of nothing else is left out, and validation never holds one) or `drop-frame` (every such frame is left out). Held-out frames keep the regions either way. Default: `training.ignore` (background). |
| `--epochs <EPOCHS>` | Most epochs (default: the family's recommendation: YOLO 100, RF-DETR 100, RT-DETRv2 / D-FINE 80; config `training.epochs`). |
| `--patience <PATIENCE>` | Epochs without an improvement of the selected metric (--select-metric, mAP by default) before the run stops and keeps its best checkpoint; 0 = off (default: the family's recommendation: YOLO 15, others 10; config `training.patience`). At most --epochs. |
| `--batch <BATCH>` | Images per batch (default: the largest the GPU fits by the estimate, at most 16). |
| `--imgsz <IMGSZ>` | Square input size (default: the size's own, 640 for YOLO). |
| `--lr <LR>` | Learning rate (default: config `training.lr`, else the family's: YOLO auto (the optimizer picks), RF-DETR 1e-4 (5e-5 under 1000 unique training frames), RT-DETRv2 / D-FINE 1e-4). |
| `--lr-schedule <LR_SCHEDULE>` | Learning-rate schedule: cosine, linear or step (default: config `training.lr_schedule`, else the family's: YOLO linear (or cosine), RF-DETR cosine (or step), RT-DETRv2 / D-FINE cosine (or linear)). Values: `cosine`, `linear`, `step`. |
| `--lr-min-factor <LR_MIN_FACTOR>` | Final learning rate as a share of the starting one, 0-1 (default: config `training.lr_min_factor`, else the family's: YOLO 0.01, RF-DETR 0.1 (also its anneal's), RT-DETRv2 / D-FINE 0). |
| `--select-metric <SELECT_METRIC>` | The metric the run optimizes: it picks the exported epoch and drives the convergence rule (default: config `training.select_metric`, else map). With a small validation split any choice but mAP is noisy; the held-out benchmark stays the number to trust. Values: `map`, `map50`, `f1`, `f2`, `f0_5`, `iou`. |
| `--multi-scale <MULTI_SCALE>` | RF-DETR multi-scale training: auto (on when the estimate fits batch 4 with it), on (rfdetr's default: batches up to ~1.4x the input size, about twice the memory) or off. Default: `auto`. Values: `auto`, `on`, `off`. |
| `--night-aug` | Night augmentation preset: darkness 0.5, noise 0.3, grayscale 0.5 |
| `--aug-dark <AUG_DARK>` | Probability, 0-1, of the synthetic darkness augmentation per image (default: 0, or the --night-aug preset's). |
| `--aug-noise <AUG_NOISE>` | Probability, 0-1, of the sensor noise augmentation per image (default: 0, or the --night-aug preset's). |
| `--aug-gray <AUG_GRAY>` | Probability, 0-1, of the grayscale (IR-like) augmentation per image (default: 0, or the --night-aug preset's). |
| `--seeds <SEEDS>` | Repeat every run with N (1-3) different training seeds on the same frames; the runs form one comparison group and the Comparison card shows the spread. Differences of 2-3 mAP between seeds are noise. Default: `1`. |
| `--name <NAME>` | Model name (only with one --model and one --scene; repeats get -s1, -s2; default \<scene>-\<model>-\<stamp>: custom-, day-, night-, ...). |
| `--allow-large` | Allow downloads over 500 MB: the training environment and, with --public, the public night subset (about 926 MB). Also config `allow_large_downloads` |
| `--install-dir <INSTALL_DIR>` | Folder the model is installed in (default: the models folder; relative = under the data root). The config entry points at the file there. |
| `--gpu <GPU>` | GPU to train on, cuda:N (`train capability` lists the usable ones; default the one with the most memory). A GPU on another PyTorch build (cu126 / cu130) sets up that build's environment. |
| `--no-register` | Install the model but do not add it to the config (and do not benchmark it) |
| `--no-benchmark` | Do not benchmark the trained model |
| `--benchmark-set <BENCHMARK_SETS>` | Built-in benchmark set to run besides the held-out frames, repeatable (nir-night, exdark-ir, ...). |
| `--benchmark-device <BENCHMARK_DEVICES>` | Device to benchmark the trained model on, repeatable, run one after the other (ort:cuda:0, openvino:gpu.0, ...); default training.benchmark_devices, else the device the model would load on. |
| `--keep-work` | Keep the checkpoints in \<run>/work |
| `--ignore-memory-check` | Start even when the memory commit check (Windows) would refuse a run: it may grow the paging file into the last 16 GB of its drive. It logs a warning, in train.log too |
| `--verbose` | Print the trainer's output |

### `blue-onyx-prism train import`

Import frames from a video, an image folder (Blue Iris clips / alerts), a video URL or pinned open footage into the dataset folder, queued for review

| Option | Meaning |
|---|---|
| `--ignore-memory-check` | Start even when the memory commit check (Windows) would refuse: the job may grow the paging file into the last 16 GB of its drive. It logs a warning and its summary says so |
| `--path <PATH>` | A video (.mp4 .mkv .avi .mov), an image, or a folder of them (Blue Iris clip and alert folders; .bvr clips must be exported to MP4 first). |
| `--url <URL>` | A video page or file URL (downloaded with yt-dlp; needs --license and --confirm-license). |
| `--dataset <DATASET>` | Pinned open footage (`meva-sample`: MEVA, CC BY 4.0). |
| `--list-datasets` | List the pinned footage and the imports so far |
| `--camera <CAMERA>` | Camera folder of the frames (default: from the file names, else `import`). |
| `--frames <FRAMES>` | Frames to keep. Default: `200`. |
| `--scene <SCENE>` | FFmpeg scene-change threshold (0..1; 0.01 = motion in a fixed camera, 0.3 = cuts). Default: `0.01`. |
| `--max-fps <MAX_FPS>` | Most frames per second kept from scene changes (0 = no limit). Default: `1`. |
| `--every <EVERY>` | Keep one frame every this many seconds anyway (0 = off). Default: `10`. |
| `--dedup <DEDUP>` | dHash bits at or below which two frames are duplicates. Default: `6`. |
| `--dedup-window <DEDUP_WINDOW>` | Seconds within which two frames of a camera can be duplicates (0 = any time). Default: `10`. |
| `--select <SELECT>` | siglip (SigLIP 2 embeddings + k-center) or dhash (k-center on the dHashes, no Python for image folders). Default: `siglip`. |
| `--no-balance` | Do not share the frames out equally by scene (day / night / IR) |
| `--license <LICENSE>` | The footage's licence (default for files: "own footage"). |
| `--confirm-license` | Confirm that you may use the footage for training under that licence |
| `--max-candidates <MAX_CANDIDATES>` | Most frames extracted from one video before the selection (the 20,000 candidate frames of an import are shared fairly by the cameras, their videos and the images; this caps one video's share). Default: `1500`. |
| `--workers <WORKERS>` | Videos extracted at the same time (0 = half the physical cores, 1 to 4). Default: `0`. |
| `--hwaccel <HWACCEL>` | Hardware video decoding: auto (D3D11VA on Windows, CUDA then VAAPI on Linux when PyAV's FFmpeg has it; software when not or when it fails; macOS decodes in software, where VideoToolbox measured slower) or off. Default: `auto`. |
| `--allow-large` | Allow downloads over 500 MB (the training environment, SigLIP 2) |
| `--keep-work` | Keep the extracted candidates (\<training dir>/imports/\<id>) |
| `--out-dir <OUT_DIR>` | Dataset folder the frames are written to (default collect.dir, the folder the Dataset and Review tabs show; relative = under the data root). |
| `--autolabel` | Auto-label the imported frames when the import finished (the labelers with their defaults; they need an NVIDIA GPU or Apple silicon). Not run when the import fails or writes no new frame |
| `--autolabel-with-model <AUTOLABEL_WITH_MODEL>` | Auto-label the imported frames with this model instead (implies --autolabel): a configured model's name, local:\<file> or a catalog model (see `train autolabel --with-model`). |
| `--reject-below <REJECT_BELOW>` | After the auto-label: reject its pending boxes scoring below this (0.01..1) on the imported frames (kept as hard negatives, reason low_score). |
| `--accept-auto` | After the auto-label (and --reject-below): save the imported frames whose boxes are all `auto: accept` as reviewed |
| `--review-folder` | When done: point the Review tab at --out-dir (collect.review_dir) |
| `--verbose` | Print the helper's output |

### `blue-onyx-prism train autolabel`

Propose boxes for dataset frames (MM-Grounding-DINO + RF-DETR L, checked by Qwen3-VL and SigLIP 2), or re-label them with a trained model (--with-model)

| Option | Meaning |
|---|---|
| `--ignore-memory-check` | Start even when the memory commit check (Windows) would refuse: the job may grow the paging file into the last 16 GB of its drive. It logs a warning and its summary says so |
| `--frames <FRAMES>` | Which frames: key=value pairs, comma-separated: bucket, scene, camera, label, status (unreviewed \| reviewed \| skipped \| any), source (queue \| all), auto (review \| accept \| nothing \| none \| repeats \| overlaps \| both: frames in that auto-label state; overlaps = overlapping boxes a reviewer has not checked; both = a pending box two or more labelers found, most such boxes first), import (\<id> \| any), again=1 (also frames these labelers already looked at), limit (most frames, in queue order; default 200, at most 20000). --dry-run shows what a filter selects. Default: ``. |
| `--dry-run` | Only count the frames: how many match, how many this run takes after the limit, how many it leaves out, and a rough time. Needs no GPU, login or download, and writes nothing |
| `--gdino <GDINO>` | MM-Grounding-DINO size: tiny, base, large, or off. Default: `tiny`. |
| `--sam3` | SAM 3 in MM-Grounding-DINO's place (gated: request access and sign in first, see the Auto-label tab's SAM 3 panel). Its boxes always go to review. Not with --gdino or --with-model |
| `--sam3-threshold <SAM3_THRESHOLD>` | SAM 3's own score threshold before fusion, 0.01 to 1 (default 0.3). Higher means fewer boxes and missed faint objects. The frames' marker names the labelers, not this value, so a rerun at another threshold needs again=1 in --frames. Needs --sam3. |
| `--no-rfdetr` | Do not run RF-DETR L |
| `--vlm <VLM>` | Qwen3-VL crop check: 2b, 4b, 8b, or off. Default: `2b`. |
| `--no-siglip` | Do not rank species with SigLIP 2 |
| `--no-vlm-batch` | Ask Qwen3-VL about one box per call instead of up to 8 of a frame's boxes at once |
| `--vlm-min-score <VLM_MIN_SCORE>` | Check only boxes with a fused score of at least this (0..1] with Qwen3-VL (default: 0.15; most of the check time goes to boxes below it, which are almost never real). |
| `--vlm-all-boxes` | Check every box with Qwen3-VL, whatever its score |
| `--no-prefetch` | Do not load the next frame on a background thread while the GPU labels this one |
| `--night-enhance <NIGHT_ENHANCE>` | Night and IR frames: the labelers also look at a copy enhanced by this mode and keep the boxes of both (none to turn it off, grayscale, gamma:\<g>, clahe[:\<clip>[,\<tiles>]]; default clahe). Not used by --with-model. |
| `--mdv6` | MegaDetector v6 (YOLOv9 compact, AGPL-3.0 weights from Microsoft's Zenodo record, 52 MB) as an extra labeler on night and IR frames; SigLIP 2 names its animals. Its boxes are never accepted without you. Not with --with-model or --no-siglip |
| `--mdv6-threshold <MDV6_THRESHOLD>` | MegaDetector's own score threshold, 0.01 to 1 (default 0.2). Needs --mdv6. |
| `--discard-on-cancel` | On Ctrl-C while labelling, discard the frames already labelled (default: they are written for review, and a rerun skips them) |
| `--with-model <WITH_MODEL>` | Label with this model instead of the labelers: a configured model's name, local:\<file> (a model file in the models folder) or resource:\<catalog id> / a catalog model's name (downloaded or exported first, then added to the config disabled). Labels unreviewed frames unless --frames names a status; with status=any it is the self-training loop (frames whose reviewed labels it disagrees with go back to review first). |
| `--threshold <THRESHOLD>` | Score threshold of --with-model. Default: `0.3`. |
| `--device <DEVICE>` | Device of --with-model for this run (auto, openvino:gpu, ort:cuda, openvino:cpu, ...; default the model's configured device). Not saved. |
| `--accept-score-model <ACCEPT_SCORE_MODEL>` | Pre-accept --with-model's boxes at this score or more (at least --threshold): triaged accept, so `POST /v1/review/accept-auto` and the Review tab's bulk accept take them; night / IR person and animal boxes stay in review. Default off (every box reviewed). |
| `--missing-only` | With --with-model: only propose real objects that have no label on reviewed frames, for you to check. Frames the model trained on are left out; a frame goes back to review only when it gains a box, and leaves exports until you save it again. Looks at every frame (--frames status and source are ignored); a --threshold of 0.3 means 0.5 and a limit of 200 means 20000. Run it once per model. It also proposes on the unreviewed frames the model never trained or validated on, as one more labeler (pending boxes and votes, nothing reopened), unless --missing-reviewed-only |
| `--missing-reviewed-only` | With --missing-only: look at reviewed frames only, not at the unreviewed ones |
| `--missing-unreviewed-limit <MISSING_UNREVIEWED_LIMIT>` | With --missing-only: most unreviewed frames it looks at (default 2000), after the reviewed and sent-back frames, which keep the --frames limit to themselves. |
| `--confirm-license` | Confirm the licence of a non-commercial / personal-use catalog model --with-model installs or adds |
| `--classes <CLASSES>` | The class list (default collect.classes), comma-separated. |
| `--gpu <GPU>` | GPU of the labelers, cuda:N (`train capability` lists the usable ones; default the one with the most memory). Not with --with-model (use --device). |
| `--allow-large` | Allow downloads over 500 MB (the environment and the labelers) |
| `--verbose` | Print the labeler's output |

### `blue-onyx-prism train overlaps`

Check the overlapping boxes of the folder under review with RF-DETR L on a crop of each pair and write suggestions for you to confirm on the Review tab. It changes no box, status or reviewed time

| Option | Meaning |
|---|---|
| `--ignore-memory-check` | Start even when the memory commit check (Windows) would refuse: the job may grow the paging file into the last 16 GB of its drive. It logs a warning and its summary says so |
| `--frames <FRAMES>` | Which frames: key=value pairs, comma-separated: bucket, scene, camera, label, import, limit, again=1 (also pairs with an answer). Every label file of the folder under review but skipped frames and frames a reviewer checked; status and source do not narrow it. Default: ``. |
| `--gpu <GPU>` | GPU, cuda:N (`train capability` lists the usable ones; default the one with the most memory). |
| `--allow-large` | Allow downloads over 500 MB (the environment, RF-DETR L's weights) |
| `--dry-run` | Only count the frames, pairs and crops of the run |
| `--verbose` | Print the script's output |

### `blue-onyx-prism train refine`

Check the reviewed frames of the folder under review with short throwaway fold models, each trained without whole camera days and run on them, and write suggestions for you to confirm on the Review tab (missing boxes, labels to verify, other classes) plus a report (<folder under review>/refine/report.json). It changes no box, status, config, model or training run. With --with-model, a quick check: a model trained here judges the reviewed frames it never trained or validated on, and nothing trains

| Option | Meaning |
|---|---|
| `--ignore-memory-check` | Start even when the memory commit check (Windows) would refuse: the job may grow the paging file into the last 16 GB of its drive. It logs a warning and its summary says so |
| `--dry-run` | Only show what the check would do: frames, what the export leaves out and why, camera days, fold sizes, the model and a rough time. Needs no GPU or download and writes nothing |
| `--folds <FOLDS>` | Folds (2 to 8; fewer when there are fewer camera days). Each fold model trains on the other folds' camera days and is asked about its own. Default: `4`. |
| `--epochs <EPOCHS>` | Epochs of each fold model (1 to 50); every epoch runs. Default: `8`. |
| `--frames <FRAMES>` | Which reviewed frames: scene=\<day\|night\|ir> and camera=\<name> pairs, comma-separated (a key may repeat). Default every reviewed frame of the folder under review; a filter narrows the training of the fold models too. Default: ``. |
| `--gpu <GPU>` | GPU, cuda:N (`train capability` lists the usable ones; default the one with the most memory). |
| `--allow-large` | Allow downloads over 500 MB (the training environment, the base weights) |
| `--tighten` | After the last fold, look closer at the loose labels (RF-DETR L on a crop of each, the overlap check's model; its weights, 0.14 GB, are downloaded when missing) and propose better-fitting boxes. Default: on when those weights are downloaded |
| `--no-tighten` | Count the loose labels only: no closer look, no better-fitting box proposed |
| `--with-model <NAME>` | A quick check instead of fold models: this configured model, trained here, judges the reviewed frames it never trained or validated on (its training record names them). Nothing trains; refused for a model without a training record or whose run folder is gone. |
| `--verbose` | Print the trainer's output |

### `blue-onyx-prism train list`

List the runs recorded in the training folder

### `blue-onyx-prism train retry-export`

Export a failed run's best checkpoint without training again, then install, add to the config and benchmark it. `train list` shows the run ids

| Option | Meaning |
|---|---|
| `<RUN>` | The run's id. |
| `--no-register` | Install the model but do not add it to the config (and do not benchmark it) |
| `--no-benchmark` | Add the model to the config but do not benchmark it |

### `blue-onyx-prism train remove-env`

Delete the training environment (tools/train-env, its base weights and settings)

### `blue-onyx-prism list-devices`

Show detected GPUs, every device option (runnable or why not) and what `auto` picks

| Option | Meaning |
|---|---|
| `--model <MODEL>` | Also show the load plan for this model file (repeatable; default: the enabled models in the config file). |

### `blue-onyx-prism service`

Start, stop, restart or query the installed background service (Windows service, launchd daemon or systemd unit)

### `blue-onyx-prism service start`

Start the installed background service (needs administrator rights / sudo)

### `blue-onyx-prism service stop`

Stop the installed background service until the next start or reboot (needs administrator rights / sudo)

### `blue-onyx-prism service restart`

Restart the installed background service (needs administrator rights / sudo)

### `blue-onyx-prism service status`

Show the service state; exits 0 when running, 3 when stopped or not installed

### `blue-onyx-prism hf-login`

Sign in to Hugging Face for gated downloads (SAM 3): asks for a token without echoing it (or reads it from stdin when piped), checks it, saves it under `<data root>/tools/hf` and says whether the account has SAM 3 access. A read-only token is enough. `--config` goes before the subcommand; run it as the service's account

### `blue-onyx-prism hf-logout`

Delete the token saved by `hf-login`. `HF_TOKEN` and the `hf` CLI's own login stay

### `blue-onyx-prism admin-token`

Print the API token scripts send as `Authorization: Bearer` to the HTTPS port (made if there is none), or with `--metrics` the metrics token, which opens `GET /prometheus` only (for a Prometheus scraper). Run it as the service's account, with the service's config. Stdout holds the token and nothing else

| Option | Meaning |
|---|---|
| `--rotate` | Replace the token. A running service uses the new one at once (scripts need the new one; browsers signed in with an account are not affected) |
| `--metrics` | The metrics token instead of the API token: accepted on `/prometheus` only, and made by the first `admin-token --metrics` (never at start) |
| `--config <CONFIG>` | The service's config file, which says where the token lives (default: \<exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too). |

### `blue-onyx-prism user`

Manage the web UI's accounts (all are administrators): add, remove, list, reset a password, unlock after too many wrong passwords. Run it on the server as the service's account, with the service's config. Passwords are asked without echo (twice), or read as one line from stdin when it is not a terminal; never from the command line

| Option | Meaning |
|---|---|
| `--config <CONFIG>` | The service's config file (default: \<exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too). |

### `blue-onyx-prism user add`

Add an account (asks for its password). The first account may be made this way too

| Option | Meaning |
|---|---|
| `<NAME>` | 1 to 32 characters of a-z, 0-9, '.', '_', '-' (upper case is lowered). |

### `blue-onyx-prism user remove`

Remove an account; never the last one

| Option | Meaning |
|---|---|
| `<NAME>` | The account name. |

### `blue-onyx-prism user list`

List the accounts: name, created, password changed, failed attempts in a row

### `blue-onyx-prism user reset-password`

Set a new password (asks for it); ends the account's sessions and clears its wait. The way back in when a password is forgotten

| Option | Meaning |
|---|---|
| `<NAME>` | The account name. |

### `blue-onyx-prism user unlock`

Clear an account's failed attempts, so it no longer waits after wrong passwords

| Option | Meaning |
|---|---|
| `<NAME>` | The account name. |

### `blue-onyx-prism setup-code`

Print the one-time setup code that creates the first account in the web UI (made when there is none), with the HTTPS addresses and the certificate's fingerprint. Refused once an account exists. Run it as the service's account, with the service's config

| Option | Meaning |
|---|---|
| `--config <CONFIG>` | The service's config file (default: \<exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too). |

### `blue-onyx-prism tls-fingerprint`

Print the SHA-256 fingerprint of the HTTPS certificate (to compare with what the browser shows before accepting it) and the HTTPS addresses of the web UI. Makes the generated certificate when there is none yet; reads `tls_cert_path` when that is set. Run it as the service's account, with the service's config

| Option | Meaning |
|---|---|
| `--config <CONFIG>` | The service's config file (default: \<exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too). |

### `blue-onyx-prism tls-regenerate`

Replace the generated HTTPS certificate with a new one (a running service switches to it by itself; browsers ask once more). Refused when `tls_cert_path` / `tls_key_path` name files of your own. Run it as the service's account, with the service's config

| Option | Meaning |
|---|---|
| `--config <CONFIG>` | The service's config file (default: \<exe_dir>/blue_onyx_prism_config.json; `--config` before the subcommand works too). |

### `blue-onyx-prism diagnostics`

Write a diagnostics zip for a bug report: version, OS, devices, resources, the config, the newest 5 MB of logs, metrics and a benchmark summary. It is the zip of the service running on this machine; when that gives none, one made from the files, which lacks the recent log, the device options and the metrics (the command says why). Never frames, labels, datasets or tokens; camera names and paths stay. `--config` (before the subcommand) names the service's config

| Option | Meaning |
|---|---|
| `--out <OUT>` | Folder for the zip (default: the current directory). |

### `blue-onyx-prism repair-index`

Write the `index.jsonl` lines a copy of a dataset folder left out, from the sidecars of the frames (a frame with its image and sidecar and no line). Only lines are added; nothing is changed or removed. Safe while the service runs (the index lock is shared); its Review tab shows the frames after a Rescan folder. On Linux and macOS run it as the service's account, not as root

| Option | Meaning |
|---|---|
| `--dir <DIR>` | The dataset folder (default: the Review tab's folder from the config). |
| `--dry-run` | Count what would be written; write nothing |
<!-- cli:end -->
