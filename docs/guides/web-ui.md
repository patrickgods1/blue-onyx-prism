# Web UI

The pages the service serves in a browser: what each one shows and does, the Storage card that
says what is kept on disk, and how sorting works in every table. For anyone who runs the service
and manages it from a browser.

## Quick path

1. Open `https://<host>:32169/` and sign in ([Open the web UI](#open-the-web-ui)).
2. Check the first line of Home: *Ready*, or *Not ready* and why ([The pages](#the-pages)).
3. Choose models, devices and thresholds on Config; compare them on Benchmark
   ([Benchmark](benchmark.md)).
4. See what the service keeps on disk and clear the *Safe to clear* items on the Storage card
   ([Disk use: the Storage card](#disk-use-the-storage-card)).

## Open the web UI

1. Open `https://<host>:32169/` in a browser (`https://localhost:32169/` on the server). The page
   [Network and accounts](network-and-accounts.md) explains the certificate warning (*HTTPS*).
2. Sign in (*Signing in* on [Network and accounts](network-and-accounts.md)).

`http://<host>:32168/` is for Blue Iris: a browser that opens a page there is sent to the HTTPS
address. Every page below needs a sign-in.

## The pages

| Page | What it does |
|---|---|
| `/` | First line *Ready*, or *Not ready* and why: it follows the default model, which alone answers `/v1/vision/detection` (a lazy default counts as ready), so it can say *Not ready* while `/v1/status` answers ready because another model serves. When the default cannot serve, a banner says Blue Iris gets no detections and links the fix (the download it waits for on Config > Resources and *Auto download* when it is off; else the log and the model's Config row; another default when one is loaded). When the default is Ready but its device stopped answering, a banner says where it runs meanwhile; any such model's row says the same ([Devices](devices.md#how-auto-ranks-devices)). Then what runs (the devices in use, written as their spec such as `openvino:gpu.0`, and how many models are loaded), uptime, the dataset (collected, to review, reviewed: the Train area's counts and terms), hardware and runtimes behind *More*, and the models (state badge with download progress; a failed model one line plus *More* with its message and fix; device (its spec, the adapter's name under it), requests, queue), API usage; warns when *Force CPU* overrides the device; shows a hint when a newer release exists |
| `/stats` | Per-model state (one word; its detail behind a `?`, a failed model links Home for the fix), runtime, device (its spec such as `openvino:gpu.0`, the adapter's name under it; `/v1/stats` `deviceSpec` / `deviceDetail`, while `device` stays the runtime's name such as `GPU.0`), CPU fallback, requests, dropped, queue (each of the last three with a `?`), inference/process/round-trip avg/min/max; updates in place every 5 s from `/v1/stats`; says so when no model is enabled |
| `/test` | Pick, drop or paste an image, choose a model (one that is not loaded is marked, and the page says what Detect gets from it) and a threshold (`min_confidence`); the page posts to `/v1/test/detect?model=<name>` (signed in, so any browser can test whatever `detection_clients` says) and draws the boxes client-side, with a detections table and the raw JSON (same code path and metrics as the API, but uploads never enter the dataset; without JavaScript the form posts to `/test` and the server draws the image) |
| `/config` | Models card (which models load, the default model, device and threshold per model; enabled models first, the disabled ones behind *Show N disabled models*; *Running* for enabled models; a disabled entry's *Remove and delete files…* in its row menu; **Save models** applies thresholds at once and reloads only a changed model, *Save models and restart* also restarts), Resources (long descriptions one line plus *More*; a runtime this server loaded says *in use*, the ONNX Runtime flavor the next start loads *next start*; *Delete files…* in a row's menu), Server (inference, network and logging settings with *applies on save* / *applies after restart* / *applies after a process restart* tags beside each group's or field's name, a "?" on the jargon; *Save server settings*), Accounts (the accounts and the API token) and the `models` list as JSON under *Advanced*; **Restart server** reloads the file and recompiles the enabled models without restarting the process; the listener stays up and the old models answer until the new ones are swapped in (it does not apply what is tagged *applies after a process restart*, such as `port` or `log_path`: restart the service or the program for that) |
| `/benchmark` | Three steps at their own addresses (`/benchmark` opens Compare once results exist, else Run): **Run** (`/benchmark/run`: Your cameras first, built-in sets with their download, folders; models; devices with the CPU reference ticked for you when two or more devices and no CPU are ticked; options (the burst test among them, off by default); estimate; progress per model and device, Cancel), **Compare** (`/benchmark/compare`: every model on every device ranked for the goal with intervals, chips, optional columns, details, the scatter of the goal metric against p95, Day / Night / IR, Classes, Cameras and Speed, Save report, Download CSV), **Tune & save** (`/benchmark/tune`: the threshold curve and slider, the suggested value, the misses and false alerts at it, Save per device with Undo, Save all); **History** (`/benchmark/history`: runs, pin, delete, A/B, trend) and **Images** (`/benchmark/images`: every scored frame with its boxes, filters, Open in Review). The goal chip on every step opens the Goal dialog (try without saving, or save). The steps in detail: [Benchmark](benchmark.md) |
| `/train` | The Train area: nine tabs at their own URLs, each an item of the side rail every signed-in page shows, a status strip and one suggested next action where it leads somewhere (`GET /v1/train/summary`). `/train` opens the most useful tab. The rail and the strip: [The Train area](#the-train-area) |
| `/train/collect` | Dataset collector (`collect`): on/off and the caps (applied at once), with per-bucket toggles, rates, intervals, near-threshold margin and dHash distance under Advanced; frames collected and to review (with the frames not sent to review, which link to Review's `source=all` list; an unavailable folder under review is said, never counted as 0), frames per detected class and per camera, disk use in GB (and the frames retention never deletes: reviewed, or with boxes waiting for a decision), the newest frames per bucket with their sidecars, and **Send to review** (adds the ticked frames to the Review list, `review-queue.jsonl`; it waits for a tick). A note at the top says what each frame keeps and when frames are deleted. Collection stops on its own on low disk space or a full disk; **Resume** re-arms it |
| `/train/import` | Import footage (videos, Blue Iris folders, a URL, pinned MEVA clips), optionally auto-labelling the new frames. As on Auto-label, Refine and Train, the main button stays in a bar at the bottom of the screen with one line saying what it will do; one line names the last or running import and links to it on the Jobs tab |
| `/train/autolabel` | Auto-label dataset frames: pick classes and press one button; labelers, the VLM check, thresholds, which frames and run options are under Advanced, above the button. `?status=&scene=&camera=&label=&auto=&bucket=&source=&import=&limit=` fill the frames (Review's *Auto-label these frames* uses them). One line names the last or running auto-label run and links to it on the Jobs tab |
| `/train/review` | Review the collected frames one at a time, most uncertain first (filters fold to one line and take the same keys in the URL, for example `?auto=overlaps`): accept / reject / relabel each box, restore wrongly suppressed boxes, draw missed ones, confirm empty frames (keyboard, on the home row: `a` accept, `d` reject, digits pick a class, `Shift+E` empty, `z` undo, `s` save & next, `g` next, `?` every key), with the bulk tools under *Bulk tools*. Labels: `<stem>.labels.json` beside each frame ([Review labels](../training/review.md)) |
| `/train/dataset` | Export the reviewed frames as YOLO, COCO, X-AnyLabeling and a benchmark `dir:` set split by camera and day; the exports with their frame counts; reviewed boxes by class, scene and camera; import X-AnyLabeling edits; edit `collect.classes` |
| `/train/train` | Train a custom model (needs an NVIDIA GPU or Apple silicon): what this machine can train and why not, review export folders (`?dataset=<folder>` ticks one), family x size picker with VRAM / time estimates and hardware fit, *Before you train*, runs queued one at a time (one line names the last or running run; its progress, charts and controls are on the Jobs tab); epochs, learning rate, metric selection, night augmentation, paths under Advanced ([Training runs](../training/train.md)) |
| `/train/models` | *Trained models* (the rail's *Trained* on Review's narrow rail): the current default (its night model, verifier and benchmark results, else its earlier runs on Benchmark History when only those are kept; or that the configured default is disabled and what serves, if anything), then the trained models in groups scored on the same held-out frames, one row each (the model with its date and status chips, Person R and Vehicle R on held-out frames, AP50-95, speed, **Use as default** with a preview of what changes, and Revert; Remove in the row menu), **Details** under it (the full benchmark, files, **night model of** / **verifier of**, the training charts), and Comparison |
| `/train/jobs` | What runs now (every job still working, with time left: the queue's jobs, dataset exports and imports, a benchmark, model exports), then the history of the queue's jobs: busy ones first with Pause / Resume / Finish now / Cancel, a training run's charts under its row, finished ones newest first, one line each with their outcome, log and the rest behind More, Retry export and a row menu (Remove from list, and for a failed or cancelled run Remove and delete files; both ask first). `?kind=import\|autolabel\|overlaps\|refine\|training`, `?failed=1` (both applied on change), `?shown=<n>` (*Show 25 more*: the newest n, 25 by default), `?all=1` (*Show all*); a row's action answers under the same filter |
| `/logs` | The last 2,000 log events of this process, live (polls `/v1/logs`), with level filter, search, pause/follow, Copy and Download .txt (this page only), and, apart from them, the server log level (saved in the config and applies immediately; `POST /v1/logs/level` with `level=debug`, form or query) |
| `/prometheus` | Prometheus metrics (`blue_onyx_prism_*{model="..."}`), linked in the footer with the JSON endpoints. Every metric: [Prometheus metrics](../reference/metrics.md) |

Every route these pages call, with its method: [HTTP API](../reference/http-api.md#routes).

### The Train area

The Train area has nine tabs at their own URLs, each an item of the side rail every signed-in page
shows. How to use each tab: [Train area](../training/README.md#train-area).

- **Jobs** lists every running and queued job with its step, percent, time left and a link to it:
  imports, auto-label runs, overlap and refine checks and training runs on the queue, and beside
  it dataset exports, X-AnyLabeling imports, a benchmark run and model exports. The rail's Jobs
  badge says whether any of them runs, is paused or waits.
- **The status strip** shows frames collected, to review, not sent to review, reviewed, exports,
  runs and models. Each word has one definition, and its number is the same wherever it shows;
  each has a `?` that says what it counts:
  - *frames collected*: the frames the dataset folder's index lists, as on Home and Collect;
  - *frames to review*: the unreviewed frames in the Review list, the Review tab's default list
    (frames whose details file is missing or unreadable count too; Review lists them as
    unreadable); unreviewed frames never sent to that list show apart as *not sent to review*;
  - *frames reviewed*: every reviewed frame of the folder under review;
  - *boxes reviewed*: the accepted and drawn boxes of every reviewed frame by class in your class
    list, unsure ones left out (an export can train on fewer: it leaves out reopened frames,
    frames it cannot read and boxes under the size floor);
  - *exports*: the dataset folders the Train tab offers.

  *Files or folders not read* shows after the review numbers when the count could not read some: these numbers
  may then be too low.
- **One suggested next action**, where it leads somewhere (`GET /v1/train/summary`).

`/train` opens the most useful tab.

## Disk use: the Storage card

The Storage card (Config page, Resources tab; live JSON at `GET /v1/storage`) lists what the
service keeps on disk, with sizes, in two groups:

- **Safe to clear**, each with a *Clear*:
  - the compiled-model caches (OpenVINO, TensorRT, CoreML; the OpenVINO and TensorRT rows list
    their compiled models, superseded ones first);
  - the uv package cache a failed setup left;
  - leftover staging (training runs, review exports, model exports);
  - the work folders of crashed jobs;
  - old log files.

  A cleared cache makes the next model load slower once. What cannot be deleted, for example a log file open in
  another program, is named under the card. The service also removes these by itself
  once a day: caches unused for 60 days, compiled models whose model file is gone or was compiled
  again, staging and crashed jobs' folders, a day-old uv cache, and temporary files a crash left
  (after an hour).
- **Your data**, never deleted automatically:
  - the dataset and review folders;
  - review exports (each with a *Remove*, refused while a training run uses the export or may use it) and
    unfinished review exports;
  - training runs, the checkpoints failed runs keep for a retry, and run folders no record names (the row says
    whether you can delete them, or which file to look at first);
  - models;
  - the model export toolchain and the training environment (removed from the Resources card and
    the Train tab);
  - ONNX Runtime builds this config does not load.

  The toolchain, the training environment and those runtimes are marked *rebuilt when needed* and
  left out of the total, which names them apart (*plus 17.3 GB rebuilt or downloaded again when
  needed*; `/v1/storage` `rebuilt_bytes`, each row's `rebuilt`).

Rows sort by size, largest first; sizes use the pages' one byte rule (SI units).

An export's images are, where the disk allows, the dataset's own files under a second name (hard links), and
a training run's are the export's: they take the space once. So the card counts:

- **The total** counts every byte once, and so can be less than the rows added up, or more: an image that only
  two exports still have is in the total, but in neither export's row, because removing one of them frees
  nothing.
- **The dataset and review folders**, *Models*, the toolchain and the runtimes show all they hold. Exporting a
  frame does not change the dataset's size.
- **An export, the training runs and work folders** show what deleting them frees. Their text says how much
  more they share with the dataset or with another export or run.
- A folder inside another row's folder, such as a training folder inside the dataset folder, says
  *included in ...*. What is *Safe to clear* counts only there, wherever it lies.
- A dataset, review, training or models folder that is not available, for example because its drive is unplugged, shows
  *unknown* and why. The total then says that it is without it (`bytes` is `null` in `/v1/storage`).

After a crash or `kill -9` the next start ends the export or training processes the old one left
running (only ones whose process id, start time and program all still match) and removes their
leftovers; Python helpers also stop by themselves within a second of the service going away.

## Sorting tables

1. Click a column header to sort a table by it, and click it again for the other direction.
2. Shift-click another header to add it as the next sort key; the headers then show the rank of
   each key (1, 2, ...).
3. On a phone, where the tables show as cards without headers, a **Sort by** list above the table
   does the same.
4. **Default order** (or **Best first**, on tables whose own order ranks the rows) puts the table
   back in its own order.

Each browser remembers the sort of each table (in its local storage; a private window forgets it);
tables the page updates live keep it. Rows that belong to another (a run's training details) move
with it, and summary rows stay at the end.

What **Best first** means, table by table (the server decides it; the page only sorts by it):

- **Home** and **Stats** models: the goal's rank on the default Compare set (`benchmark.goal`:
  not too slow and the target met first, by the cross-validated goal metric; see
  *Goal, cross-validation and ranks* on [Benchmark](benchmark.md)), each model at the place of its
  recommended device's combo (else its best combo); models the Compare set does not hold follow by
  the grades (overall grade, then accuracy, then speed, on the recommended device), models without
  benchmark results in config order.
- **Config → Models**: no best order; the config order (the load order) is the table's own order.
- **Benchmark → Compare** (every model on every device on one image set): the goal's rank (rows
  within the speed budget and the target met first, by the cross-validated goal metric, rows that
  are not clearly different, or cannot be told apart, sharing a rank; then too slow, also for refusing
  over 5% of the burst requests, then target not met; models that trained on these images last), the
  server's order of `GET /v1/benchmark/compare`.
- **Benchmark → Tune & save, All models and devices**: the same Compare order of the image set the
  step shows.
- **Benchmark → History**: newest run first.
- **Train → Models → Comparison**: person recall, then vehicle recall, then AP50-95 on every
  held-out frame (missing values last); routed and seed-summary rows stay at the bottom. Runs that do not
  compare are in the order they were queued.
- **Train → Models → Use a trained model**: grouped by held-out set (runs scored on the same
  held-out frames with the same classes and merges), newest group first; inside a group, best
  first by the Comparison's rule. A sort by a column sorts inside each group.
- The **HTML benchmark report** sorts too (opened from disk); its tables start in their own order
  (the ranking in rank order).

## Related

- [Benchmark](benchmark.md): the Benchmark pages step by step and how results are computed
- [Network and accounts](network-and-accounts.md): HTTPS, the certificate warning and signing in
- [Monitoring](monitoring.md): status, logs and metrics
- [Configuration reference](../reference/config.md): every setting the Config page edits
- [HTTP API](../reference/http-api.md): every route
- [Prometheus metrics](../reference/metrics.md)
- [Training on your own cameras](../training/README.md): the Train area's tabs in use
