# Training on your own cameras

Blue Onyx Prism can fine-tune a detection model on frames from your own cameras. This page is for anyone
who wants a model that knows their scenes: what training gives you, the loop from collecting frames to
using the trained model, whether this machine can train, and how the Train area guides you through it.

## Quick path

1. Check that this machine can train: `blue-onyx-prism train capability`, or the top of the Train tab
   ([Can this machine train?](#can-this-machine-train)).
2. Collect frames, or import footage ([Collect](collect.md), [Footage import](import.md)).
3. Let the labelers propose boxes, then review them ([Auto-label](autolabel.md), [Review](review.md)).
4. Run the dataset check, export the reviewed frames and train ([The training loop](#the-training-loop)).
5. Benchmark the new model and make it the default, the night model or the verifier.
6. Follow the *Suggested next* line at the top of each Train tab: it names the next step
   ([Next step](#next-step)).

## What training gives you

You train on frames the [dataset collector](collect.md) saved (or that you imported), reviewed on the
**Review** page and exported in YOLO format. The result is:

- a static ONNX model next to the others, added to the config;
- benchmarked on frames it did not train on: whole camera days when there are several (other days of the
  same camera may train), a share of the frames when there is only one.

Use it as the default model, as the `night_model` of another model (IR and dark frames, see
[Night / IR detection](../guides/night-ir.md)) or as a `verify` model
([Verifier cascade](../guides/night-ir.md#verifier-cascade-verify)).

Training runs only when you start it (the Train area's Train tab or `blue-onyx-prism train run`), never
from `auto_download`.

## The training loop

Frames go from collection through labelling and review to an export, a training run, a benchmark and a
model in use; new frames then start the next round.

```mermaid
flowchart LR
    accTitle: The training loop
    accDescr: Collect frames or import footage, auto-label them, review the boxes, run the dataset check, export the reviewed frames, train, benchmark the model and use it. New frames start the loop again.
    C["Collect frames (collect.md)"] --> A["Auto-label (autolabel.md)"]
    I["Import footage (import.md)"] --> A
    A --> R["Review (review.md)"]
    R --> D["Dataset check (dataset-check.md)"]
    D --> E["Export (export.md)"]
    E --> T["Train (train.md)"]
    T --> B["Benchmark (../guides/benchmark.md)"]
    B --> U["Use the model (trained-models.md)"]
    U -.->|new frames| C
```

| Step | Train tab (address) | Page |
|---|---|---|
| Collect frames | Collect (`/train/collect`) | [Collect](collect.md) |
| Import footage | Import (`/train/import`) | [Footage import](import.md) |
| Auto-label | Auto-label (`/train/autolabel`) | [Auto-label](autolabel.md) |
| Review | Review (`/train/review`) | [Review](review.md) |
| Dataset check | Refine (`/train/refine`) | [Dataset check](dataset-check.md), [Refine tab](dataset-check.md#refine-tab) |
| Export | Dataset (`/train/dataset`) | [Export](export.md#export) |
| Train | Train (`/train/train`) | [Training runs](train.md), [Dataset](export.md#dataset) |
| Benchmark | none: *Benchmark it* opens `/benchmark/run` | [Benchmark](../guides/benchmark.md), [Your cameras](../guides/benchmark.md#your-cameras) |
| Use the model | Trained models (`/train/models`) | [Use as](trained-models.md#use-as), [Comparing day, night/IR and mixed models](trained-models.md#comparing-day-nightir-and-mixed-models) |
| Every job | Jobs (`/train/jobs`) | [Jobs tab](#jobs-tab) |

Every `train` command and its options: [Training commands](../reference/cli.md#training-commands).

## Can this machine train?

`blue-onyx-prism train capability` and the top of the Train tab answer this. Training needs one of:

| Hardware | PyTorch build | Notes |
|---|---|---|
| NVIDIA GPU, compute capability 6.1-9.0 (GTX 10xx Pascal to Hopper), Windows or Linux x86_64 | CUDA 12.6 (`cu126`) | Any driver that supports CUDA 12. The 12.6 wheels carry kernels for 5.0, 6.0, (6.1 on Windows), 7.0, 7.5, 8.0, 8.6, 9.0; a GPU uses the kernels of its major version with the highest minor not above its own (8.9 Ada runs the 8.6 kernels). |
| NVIDIA GPU, compute capability 10.0 / 12.0 (Blackwell, RTX 50xx) | CUDA 13.0 (`cu130`) | Needs a CUDA 13 driver; the 12.6 build has no Blackwell kernels. |
| Apple silicon, macOS 14+ | PyPI (MPS) | The families that passed a 1-epoch MPS smoke run ([Apple MPS smoke runs](../research/training-m1-2026-10.md#apple-mps-smoke-runs-m1-macos-pytorch-2140-1-epoch)). |

Not supported: Intel and AMD GPUs (no pinned PyTorch build), Intel Macs, Linux arm64, CPU-only machines.
When training is not available, the page and the CLI say why for every GPU and give the by-hand path
below.

Sizes whose estimated memory does not fit the GPU even at batch 1 are shown but cannot be ticked.

### Collect here, train elsewhere

A machine that cannot train still collects, reviews and exports; Home, the Collect tab and *Suggested next* say
so before you turn collecting on. Blue Onyx Prism on another machine that can train takes over from the export:

1. **Here:** export the reviewed frames on the **Dataset** tab ([Export](export.md#export)) and copy the export
   to a USB stick. It is one folder, named by its date and time: `EXPORT` below.
2. **On the other machine:** install Blue Onyx Prism and copy the folder in. The Train tab lists it the next
   time you open the page: tick it and train ([Dataset](export.md#dataset)). Then copy the trained model to the
   stick, two files: `NAME.onnx` and `NAME.yaml`. The `.yaml` holds the class names and the model's family.
3. **Here:** copy both files in and open the Config page, *Models* tab: *Add to config* under *Local models
   (not in config)*. Then tick *Load* in the model's row and press **Save models**.

An RF-DETR model trained with 0.3.0 or earlier has no family in its `NAME.yaml`: before step 3, add the line
`family: rfdetr` at the end of that file.

Put your own names in place of `EXPORT`, `NAME` and the stick's. Started by hand, the program has `training` and
`models` in its own folder: copy as usual, without the commands. If you set `training.dir`, `exports` is in that
folder.

**Windows**, in PowerShell started as administrator (right-click Start, then *Terminal (Admin)* or *Windows
PowerShell (Admin)*). `E:` is the stick; Explorer shows its letter. The export out, on this machine:

```powershell
Copy-Item -Recurse "C:\ProgramData\BlueOnyxPrism\training\exports\EXPORT" E:\
```

On the other machine, the export in, and after the training the model out:

```powershell
New-Item -ItemType Directory -Force "C:\ProgramData\BlueOnyxPrism\training\exports"
Copy-Item -Recurse "E:\EXPORT" "C:\ProgramData\BlueOnyxPrism\training\exports\"
```

```powershell
Copy-Item "C:\ProgramData\BlueOnyxPrism\models\NAME.onnx", "C:\ProgramData\BlueOnyxPrism\models\NAME.yaml" E:\
```

The model in, on this machine:

```powershell
Copy-Item "E:\NAME.onnx", "E:\NAME.yaml" "C:\ProgramData\BlueOnyxPrism\models\"
```

**Linux and macOS**, in a terminal. In every terminal you open for this, first go to the stick. On Linux (`lsblk`
shows its folder in the last column, mostly `/media/YOU/STICK` or `/run/media/YOU/STICK`):

```sh
cd "/media/YOU/STICK" && DATA=/var/lib/blue-onyx-prism SERVICE=blueonyx
```

On macOS (`ls /Volumes` shows its name):

```sh
cd "/Volumes/STICK" && DATA=/usr/local/var/blue-onyx-prism SERVICE=_blueonyx
```

The export out, on this machine:

```sh
sudo cp -R "${DATA:?}/training/exports/EXPORT" .
```

On the other machine, the export in, and after the training the model out:

```sh
sudo mkdir -p "${DATA:?}/training/exports" && sudo cp -R "EXPORT" "$DATA/training/exports/" &&
  sudo chown -hR "$SERVICE:$SERVICE" "$DATA/training/"
```

```sh
sudo cp "${DATA:?}/models/NAME.onnx" "$DATA/models/NAME.yaml" .
```

The model in, on this machine:

```sh
sudo install -o "$SERVICE" -g "$SERVICE" -m 640 "NAME.onnx" "NAME.yaml" "${DATA:?}/models/"
```

**Docker** can only be the machine that collects: the image has no NVIDIA support. In the stick's folder on the
machine that runs Docker, `docker cp "blue-onyx-prism:/app/data/training/exports/EXPORT" .` takes the export out.
`docker cp "NAME.onnx" blue-onyx-prism:/app/models/`, and the same with `NAME.yaml`, brings the model in; on Linux
and macOS run `sudo chmod a+r "NAME.onnx" "NAME.yaml"` first, so that the container may read it.

### Training by hand

Use this path on another machine with a GPU without Blue Onyx Prism on it, or, slowly, on this machine's CPU.
Make `prepared` on the machine that trains, or, after copying it, set the `path:` line of its `data.yaml` to
where it is now.

1. Get the scripts: they are in the `scripts` folder of the release archives and installers. Docker
   images do not hold them. The service does not read those copies: it runs the ones embedded in the
   binary.
2. Prepare the data, make the environment and train:

   ```sh
   blue-onyx-prism train prepare --out prepared   # the same data options as `train run`
   uv venv --python 3.13 .venv
   uv pip install -r scripts/requirements-model-train.txt
   # yolo26n.pt from https://github.com/ultralytics/assets/releases (AGPL-3.0, so is the result)
   .venv/bin/python scripts/train_model.py --trainer ultralytics --family yolo26 --size n --name my-model \
     --weights yolo26n.pt --data prepared --out-dir models --work train-work \
     --export-script scripts/export_model.py --allow-cpu    # Windows: .venv\Scripts\python.exe
   ```

3. Add `models/my-model.onnx` with its `.yaml` on the Config page (*Add a model by path*; see
   [Adding a model by path](../guides/models.md#adding-a-model-by-path)).

`--allow-cpu` lets the run fall back to the CPU and changes nothing when PyTorch sees a GPU.

- The path ran end to end on a small synthetic set: 18 images, 1 epoch at 640 px, ONNX export and its
  check, 9 s on an Apple M-series CPU with `--device cpu`.
- A real dataset on a CPU takes far longer than that suggests, and the pinned environment is a large
  download.

### Several NVIDIA GPUs

Every qualifying GPU is an option (`cuda_options` in `GET /v1/train` and `train capability --json`, the
one with the most VRAM first); that first one is the automatic pick.

**Choosing one.** With more than one GPU:

- the Auto-label tab shows a **GPU** select under Advanced (labelers mode);
- the Train tab shows one under Advanced;
- the CLI takes `--gpu cuda:N` (`train run`, `train autolabel`; `train capability` lists them).

On Apple silicon and with one GPU there is nothing to choose (`mps` / empty only).

**When the choice is checked.** When the run is queued. An unknown ordinal, a GPU PyTorch cannot run on
(with its reason) or a CUDA ordinal on a Mac is an error naming the usable GPUs.

**What the run does with it.**

- It records the device it resolved to (`gpu` in `runs.json` / the task's request; the auto-label title
  says `auto-label on cuda:N`).
- It trains with `--device cuda:N`, and the self-check runs its test kernel on that GPU.
- RT-DETRv2 and D-FINE would train on every GPU they see, so the script shows them only the chosen one
  (`CUDA_VISIBLE_DEVICES`, for that process alone).
- A GPU on the other PyTorch build (a Blackwell `cu130` card next to a `cu126` one) sets up that build's
  environment, which replaces the other one in `tools/train-env` (the large-download confirmation names
  it).
- The batch is suggested for the chosen GPU's memory; the page's size grid shows the automatic pick's
  estimates.

`N` is the CUDA driver's ordinal, which is PyTorch's because the child process inherits the service's
`CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` (the only GPU variables the export runner passes
through).

## Train area

The Train area has nine tabs: Collect, Import, Auto-label, Review, Refine, Dataset, Train, Trained models
and Jobs (the table under [The training loop](#the-training-loop) maps them to the steps). A strip at the
top of each tab shows the counts and one suggested next step.

### Counts

Each count word means one thing wherever it shows (the strip, the rail's badge, Collect, Dataset, Refine,
`GET /v1/train/summary`), and each has a `?` from the glossary (`assets/glossary.js`, `frames_*` keys; see
[Training and labels](../reference/glossary.md#training-and-labels)):

| Word | What it counts | Computed by |
|---|---|---|
| Frames collected | frames the dataset folder's index files list (collected and imported) | `collect::global().brief_of(dir).summary.frames` (Home and Collect too) |
| Frames to review | unreviewed frames in the Review list (`review-queue.jsonl`), the Review tab's default list, including frames whose details file (sidecar) is missing or unreadable, which Review lists as unreadable | `queue::Tally::queued_to_review`; a test pins it to Review's *Left in this view* without filters plus those frames (the walk reads no sidecar) |
| Not sent to review | unreviewed frames that are not in the Review list (Review lists them with `source=all`) | `Tally::to_review - queued_to_review` |
| Frames reviewed | every reviewed frame of the folder under review, whatever brought it there | `Tally::reviewed` |
| Boxes reviewed | accepted and drawn boxes of every reviewed frame, unsure ones left out, by class in the class list (aliases merged, unwanted and hidden classes out); an export can train on fewer (it leaves out reopened frames, frames it cannot read and boxes under the size floor) | `Tally::coverage` mapped through `bulk::Wanted` (Dataset), Refine's Coverage card likewise |
| Exports | the dataset folders the Train tab offers: `training.datasets` plus the newest 20 exports under the training folder | `training::offered_exports` |

A count specific to one page has another name:

- Review's counts are *Reviewed, these filters* and *Left, these filters* (its filters apply); its
  Counts details also say *Reviewed in the folder*, the strip's number.
- Collect's disk line names the frames retention never deletes (reviewed, or with boxes waiting for a
  decision).

Label files, index files and folders that could not be read are left out of the review counts, as are frames
that could not be looked at (a folder without rights, a drive that went away). The strip then shows *N files
or folders not read* after the review counts. It links the Dataset tab's coverage, which says that its counts
may be too low.

The counts can still differ for a moment after a save: the strip keeps the last walk (at most one every
5 minutes for the rail) and the collector's brief summary is kept briefly.

### Forms

The main button of Import, Auto-label, Refine and Train sits in a bar that stays at the bottom of the
screen while its form scrolls (`.action-bar`). One line beside it says what pressing it does with what the
form holds:

- Import: *Up to 200 frames from D:\Clips, then auto-label them.*
- Auto-label: *Looks at up to 200 unreviewed frames in D:\dataset, most uncertain first ...*
- Refine: *Full check: trains 5 fold models of 30 epochs each on night frames; about 5 hours, changes no
  box.*
- Train (the Train tab's one line of its runs): *Queues 2 runs: day-yolo26s, night-yolo26s (compared on
  the same held-out frames).*

These lines come from `TrainArea.importLine` / `refineLine` / `trainLine` (node-tested); the Auto-label
line is `train-autolabel.js`'s scope line.

A button that cannot act yet says why on that line and waits:

- Import, until a file, folder or URL is given and its licence confirmed, a video's licence also stated
  (*Choose a file or folder and confirm the licence.*; pinned footage needs no confirmation).
- Queue training, until a dataset is ticked or given and a model is ticked:
  - *No dataset yet: export your reviewed frames first.*, also in the page as served when none is listed;
  - *The listed exports are missing: ...* when every listed one is gone.
- The Collect tab's Send to review, until a frame is ticked.

Only the page's script makes a button wait: the server serves it enabled and refuses the same requests
itself, so without JS a form still sends (an *Another folder* path, for one).

Other details of the forms:

- The full check's time scales the Refine card's figure (4 folds of 8 epochs, about an hour on a
  mid-range GPU) by folds times epochs.
- Auto-label's Advanced section is above its button, and its class picker is the drop-down at every
  width.
- On the Train tab, Enter in a text field queues training: the saved folders' Remove buttons post a form
  of their own (`form="train-datasets-form"`).

### Text on the tabs

- A card's long explanation is one line with a **More** that opens the rest (`details.more-line`:
  Collect's privacy note, Refine's cards).
- A card still reading or counting says what it is doing beside a small spinner (`.working`) instead of
  *Loading...*.
- Frames whose label file or sidecar does not read are one line on Refine, with the errors under
  **Details** (Windows' `\\?\` path prefix taken out):
  *1 label file could not be read; its frame was left out*
- An empty table says what fills it and links there (Collect: collection or Import; Dataset's coverage:
  Review; an empty Jobs tab: Import or Auto-label).
- Collect's *Frames by detected class* shows two spellings of one class as one row under its COCO name (a
  VOC-spelled model's `motorbike` is `motorcycle`, `coco::same_class`).

### Next step

The strip at the top of each Train tab (`GET /v1/train/summary`, `server::train::next_step`) shows the
counts and one suggested action: the first rule below that applies.

**Before the numbered rules**, in this order:

1. A job on the queue.
2. The folder under review missing, then the training folder missing.
3. A finished model nobody decided about. A finished model nobody uses is the newest run's model when it
   is not the default, not a night model and not a verifier. It is first *Benchmark it* (`benchmark_model`,
   linking `/benchmark/run`, the one step that leads out of the area, `tab` `benchmark`; `GET /train`
   opens the Trained models tab then) while `benchmark.json` holds no result of it. The benchmark at the
   end of a run writes one, so this shows when it was turned off, failed or was cancelled. Then it is
   *Make it the default* (`use_model`, linking its row, `/train/models#run-<id>`).
4. Nothing collected yet.

**The numbered rules:**

1. **Answer the dataset check** (`answer_check`): open `relabel` and `add` suggestions (every label
   file's live ones, as the Refine tab counts them), linking `/train/review?auto=refine`. For example:
   *The refine check found 5 likely fixes (2 wrong classes, 3 missing boxes). Answer them before you
   export: wrong classes hurt a model most.* (a zero part is left out).
   - It comes before both export rules: a wrong class costs a model the most per error, a missing box is
     the commonest error, and both would reach the export as they are. Verify and tighten suggestions get
     no nudge.
   - The count is the Refine tab's `open` (`server::refine::open_cached`): the strip never waits for its
     walk. It takes a kept count up to 10 minutes old (`STRIP_OPEN_TTL`; the strip polls every 30 s on
     every Train tab).
   - It shows none once a review save changed a frame's unanswered suggestions (`save_changes_open` drops
     the kept counts) or a check started or ended.
   - An older or missing count starts a walk on its own thread (one per folder and class list, at most
     one started a minute, never two walks at once), so the step appears on a later poll.
2. **Auto-label where the camera's model is blind** (`autolabel_gap`, only when this machine can run the
   labelers):
   - 200 or more frames to review that the labelers never looked at are night or IR
     (`ENOUGH_NIGHT_TO_AUTOLABEL`, one default run's worth). For example *240 night and IR frames have no
     proposed boxes yet (40 night, 200 IR) ...*, linking `/train/autolabel?scene=ir` (the scene with more
     of them, so the run takes those first, where the enhanced copy and MegaDetector apply: see
     [Night and IR frames](autolabel.md#night-and-ir-frames)).
   - Else 200 or more such frames arrived since the last auto-label run that finished
     (`ENOUGH_NEW_TO_AUTOLABEL`; the time in the frame's name after that run's start, so imported footage
     counts at its capture time; every such frame when none has run), linking `/train/autolabel`.
   - Only the labelers' `auto_run` marker counts as looked at: a run with a model (its `model:` marker,
     its votes) does not, since the labelers are what finds what the camera's model missed.
   - The queue's `auto=none` counts any marker or auto evidence as labelled, so the links leave it out and
     let the run's own marker check skip the frames the labelers looked at.
   - It comes before the export rules: only a labeler's box brings a frame the camera's model missed up in
     the Review queue.
   - The counts come from the same background walk as the strip's other counts
     (`server::train::counts::auto_gap`, after `queue::tally`, kept with it), never from the request.
   - The link only fills the Auto-label tab; a run still starts only when you press it.
3. Enough new reviewed frames to export (50), then frames to auto-label or review.
   - When the newest export's `export.json` is there but cannot be read or gives no frame count, how many
     frames are new is not known: an export is not suggested, and the Dataset and Train tabs mark that one
     *export.json gives no frame count*. An export without an `export.json` counts as holding none.
   - The review step counts the Review list's frames and effort in boxes:
     *M boxes on N frames to review.* when every frame to review has a label file, else
     *N frames (M boxes) to review.*, since boxes only a sidecar proposes are not counted
     (`Tally.queued_unfiled`).
   - With an empty Review list it says *N unreviewed frames were never sent to the Review list.* and
     links `/train/review?source=all`.
4. **Run the dataset check** (`run_check`), once nothing is left to review, when all of these hold:
   - this machine can train;
   - at least `refine::MIN_FRAMES` (40) reviewed frames on 2 camera days or more
     (`Tally::reviewed_camera_days`, (camera, date) from the frame's path as the check groups them);
   - no check yet, or the last one judged under three quarters of the reviewed frames (`frames_checked`
     of the newer of `refine/report.json` and `refine/report-quick.json` by `created`: a quick check
     judges only the frames its model never saw, a cancelled check only its finished folds; the reports
     are read again only when one changes).

   The text:
   *N reviewed frames the last refine check did not judge. A check finds some wrong labels before you train.*
   With a model trained here that the quick check can use, the link is *Quick check*
   (`/train/refine#quick-check` opens the form on it) and the text adds that it takes minutes; else
   *Run the check* (`/train/refine#refine-check`).
5. Any reviewed frames not exported, a failed run, an export not trained on, the newest export's `export.json`
   that gives no frame count (`export_unread`), and otherwise *All caught up*.
   - To get rid of `export_unread`, export again: the new export's `export.json` counts from then on. Or
     delete that export's folder, when nothing trains on it.

**Where the line shows.** The *Suggested next* line shows only where it leads somewhere
(`TrainArea.nextShown`):

- not on the tab it links to, unless it asks for a list or card the page is not on (Review's
  `?auto=refine`, Refine's `#quick-check`);
- not on the Jobs tab for a job (the tab shows it);
- not a model decision (*benchmark it*, *make it the default*) on Collect, Import, Auto-label or Refine,
  whose work it does not continue;
- never on Review (the frame keeps the room).

### Jobs tab

The Jobs tab (`/train/jobs`) is where the queue's jobs live: their controls, logs and charts.

**The Last line on Import, Auto-label and Train.** Each shows one line of its own jobs at the top
(*Import running: ...*, *Last training run: queued <time>, done: made <model>.*, *No import yet.*),
linking to the Jobs tab filtered to that kind (`?kind=import`, at the job's row while one is busy).

- Auto-label's line also names a busy overlap check, which Review starts (`?kind=overlaps`).
- The line holds the outcome's first sentence, a long one cut at a clause boundary (or a space) with "…",
  never inside a word (`history::first_line`).
- A task record has no field for the dataset or review folder it ran on (only a finished import's summary
  names its folder in words and a finished dataset check's result its report's path; auto-label, overlap
  checks and failed jobs say nothing), so a job of another folder is not marked as such.
- While that line names a busy job the tab asks the job list every 3 s (memory only on the server; the
  strip's summary does not poll while a job runs, and costs more) and reloads once the job has left it,
  so an import's new frames show.

**Running and queued** (top, `GET /v1/train/jobs`, `server/train/jobs.rs`) lists every job a person
started that is still working, with its step, percent, time left and a link to where it lives.

- The side rail's Jobs badge, on every signed-in page, says whether any of them runs, is paused or waits
  (`jobs` of `GET /v1/train/summary`, counted from the same list).
- Everything is read from memory. The page asks every 3 s; while the history follows a busy job it asks
  in the same 3 s tick (`TrainArea.ride`), so the tab runs one poll.

| Kind | Source | Link |
|---|---|---|
| Import, Auto-label, Overlap check, Training | the one-at-a-time queue (`runs.json`, `tasks.json`), running, paused or queued | the job's row in the history below, `/train/jobs#job-<id>` |
| Refine check | the same queue | the Refine tab's check card, `/train/refine#job-<id>` (the card follows the check by this link) |
| Dataset export, X-AnyLabeling import | side jobs (`server/side_jobs.rs`): the Dataset tab's `POST /v1/review/export` and `/import`, registered while they work | the Dataset tab's Export or Import card |
| Benchmark | the benchmark runner's progress (`GET /v1/benchmark`): run *n* of *m* (model x device), the runner's own estimate | `/benchmark` |
| Model export | the exporter's state (Config page, Resources), queued or running | `/config#res-models-export` |

Side jobs:

- A side job runs inside its request, never behind the queue: the answer still comes when it is done,
  and a browser that leaves the page does not stop it, so the Jobs tab shows it until it ends (a guard
  removes it then, also after an error).
- An export moves through *selecting frames* (label files read), *writing files* (every image placed and
  per-frame label file written) and *publishing*; an import counts its files. While it waits, the
  Dataset tab shows the same line under its form.
- A training run's own benchmark step uses the benchmark runner, so it also shows as a Benchmark line
  with its progress.

**History** (`server/train/runs/history.rs`) is one table of the queue's jobs, runs and tasks alike, read
from the records the queue holds (`runs.json`, `tasks.json`).

- Order: the busy ones first (running and paused, then queued, each in queue order) with Pause / Resume /
  Finish now / Cancel, then the finished ones, newest end first.
- A busy row names the kind, what it is and when it was queued; a training run also its model, dataset
  split, warnings, run files and *Training charts* (open while it runs; a queued run has none yet, and its
  row shows once it starts).
- A finished row is one line (kind, what, when it ended, the outcome's first sentence and a chip counting
  its warnings) until its *More* opens the rest: the outcome, model, dataset split, queued time, id,
  warnings, run files and Log (a training run's charts row shows only while it is open).
- A finished row keeps its Log, *Retry export* for a failed run with a checkpoint
  ([Retry export](train.md#retry-export)), and a row menu (**...**) with:
  - *Remove from list* (asks first: *Remove run X from the list? Its files stay.*);
  - for a failed or cancelled run with files, *Remove and delete files* (asks first, naming the size when it
    is known; only those runs' folders are measured, a finished model's files are the Trained models tab's).
- A run that made a model links to its row on the Trained models tab.
- A finished row's Progress is the outcome's first sentence with the rest behind *More*
  (`history::outcome`), without the "done:" the State column already says.
- A failed row's State is a red chip and its line the cause: the trainer's last output line when the
  message joins its lines with " | ", else the first sentence, followed by the next sentence (the
  messages say what happened, then what to do). The whole message, one output line per line, and the
  stage it failed in are behind *More*.

Filters and paging:

- `?kind=import|autolabel|overlaps|refine|training` keeps one kind, `?failed=1` the failed jobs only (the
  Kind and Failed only fields apply on change; *Show* is there for a browser without scripts).
- The newest 25 finished jobs are listed (`HISTORY_SHOWN`); *Show 25 more* adds the next 25
  (`?shown=50`, ...), and `?all=1` (*Show all*) lists every one.
- The rows' forms post `tab=jobs` and the filter (`shown` too), so their answer is this tab under the
  same filter (the address bar keeps it, and so does the reload when a job ends).

### Review pace in boxes

The Review tab's session line counts effort in boxes, since active-learning gains largely vanish when
effort is counted in boxes rather than images: *Session 23 frames · 64 boxes, 2.8 a minute · 82% accepted
· 37 min*.

- Boxes are: boxes pending when the frame was served that the save decides, a box made by accepting a
  suggestion, and boxes drawn by hand (`ReviewRules.boxDecisions`, node-tested).
- No decision: a box decided before the visit (a frame seen again with `Shift+G`), a duplicate, a
  too-small box, a dismissal, a parked spot's accept, and a "don't want" box the save rejects unseen.
- A minute is the frames' own time (load to save, at most 10 min each), so breaks do not count.
- *% accepted* is over the same decided boxes.
- The *Going fast* note (the last 10 frames much faster while accepting more) and the break note every
  45 min still show.

## Related

- [Collect](collect.md), [Footage import](import.md), [Auto-label](autolabel.md), [Review](review.md):
  the first steps of the loop.
- [Training commands](../reference/cli.md#training-commands): every `train` command.
- [`/v1/train/summary` and the other Train routes](../reference/http-api.md#routes).
- [`training.datasets` and the other training keys](../reference/config.md#the-config-file).
- [Benchmark](../guides/benchmark.md): grading the trained model on your cameras.
- [Night / IR detection](../guides/night-ir.md): using a trained model as a night model or verifier.
- [Web UI](../guides/web-ui.md#the-train-area): the Train area among the other pages.
