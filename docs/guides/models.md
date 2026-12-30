# Models

How to serve several models at once, get models from the catalog, add your own by path, export more models
on demand or by hand, and convert ONNX models to OpenVINO IR. For anyone choosing what the service detects
with.

## Quick path

1. Download a catalog model and add it to the config:
   `blue-onyx-prism download-models --name IPcam-general --add-to-config`
   ([Catalog models](#catalog-models)).
2. Or export one on this machine: Config page, *Resources*, *Export* next to the model
   ([Exporting models](#exporting-models)).
3. Or add a model file you already have: *Add a model by path* or `blue-onyx-prism add-model`
   ([Adding a model by path](#adding-a-model-by-path)).
4. Choose which models load and which one is the default on the Config page's **Models** card
   ([Multiple models](#multiple-models)).

## Multiple models

List any number of models in `models[]` of the config file:

```json
{
  "default_model": "yolo26s",
  "models": [
    { "name": "yolo26s", "path": "models/yolo26s.xml", "family": "yolo26" },
    { "path": "models/IPcam-general.onnx", "family": "yolo5", "device": "CPU",
      "confidence_threshold": 0.4, "object_filter": ["person", "car"] },
    { "path": "models/rt-detrv2-s.onnx", "family": "rtdetr", "lazy": true, "gpu_precision": "f32" },
    { "path": "models/ipcam-animal.onnx", "family": "yolo5", "enabled": false }
  ]
}
```

Every per-model key, its default and when a change applies is in the configuration reference,
[Model entries](../reference/config.md#model-entries). The Models card on the Config page edits the common
per-model settings (load, default, device, threshold per device, night model, classes); every key is in
the *Models JSON* under it.

### Choosing which models load

- Only models with `enabled: true` (the default) are compiled and served.
- Pick them on the Config page: the **Models** card has a *Load* checkbox and a *Default* radio per model.
  **Save models** applies the selection at once; only the models that changed are loaded or stopped.
- Disabled models stay listed, so switching is a click.
- `--model <path>` always enables that model: an entry whose path resolves to the same file is enabled,
  otherwise the model is appended as a new enabled entry. Other entries are left as they are.

### Names and the default model

- A model's name is `name`, else the file stem. Matching is case-insensitive and a `.onnx`/`.xml` suffix is
  ignored, so `/v1/vision/custom/IPcam-General.onnx` reaches `IPcam-general`.
- `default_model` (or `--default-model <name>`) serves `/v1/vision/detection`. The default is the first
  enabled entry; that is also used when `default_model` names a disabled model.
- `GET`/`POST /v1/vision/custom/list` returns the loaded (enabled) model names.
- An unknown model name returns HTTP 200 with `success: false` and an error message.

The routes are in the [HTTP API reference](../reference/http-api.md#routes).

### Per-model overrides

A model entry can override `device`, `confidence_threshold`, `object_filter`, `lazy`, `gpu_precision` and
`inflight` (see [Model entries](../reference/config.md#model-entries)). How devices are chosen is in
[Devices and hardware](devices.md).

### Memory

Each model gets its own worker thread and compiled copy in memory. Expect a few hundred MB per model on the
iGPU (shared system RAM). Use `lazy` for rarely used models and `device: "CPU"` to keep the GPU free for the
primary model.

## Catalog models

`blue-onyx-prism download-models --name IPcam-general --add-to-config` downloads and appends the model
(family and classes file filled in) to the config, skipping names or paths already present.

- Paths under the data root (`download_dir`, default the exe dir) are written relative to it, as the
  service reads them.
- New entries are added disabled when the config already has an enabled model (otherwise the first one is
  enabled), so `download-models --all --add-to-config` does not load every model.

`list-models` lists the downloadable models; both commands are in the
[command line reference](../reference/cli.md).

**Your own model under a catalog name.** Give a model you trained a name of its own: a file called
`IPcam-general.onnx` is taken for the catalog's. If yours has such a name, no download replaces it:

- With its class file beside it (`IPcam-general.yaml`), it is used as it is.
- Without the class file, it is used with the 80 COCO class names, and its row on the *Resources* tab says so.
  Put the class file there if your model has other classes. A file of exactly the catalog's size is taken for
  a damaged download instead: the model does not load, and the message says what to do.
- A download of that model stops before it starts and names the file in the way. The same happens when you
  changed the class file of a downloaded model: it gets no update, and the model you have goes on working.
  `fetch` and `download-models` still get the other models and end with an error.

To get the catalog's model, rename the files the message lists (`IPcam-general.onnx`, its `.yaml` and its
`.provenance.json`) to one new name, change `path` in the config entry (and `classes`, if it names the renamed
file), and download again. If the message is about a damaged download, delete that file instead. If the
message names only a class file or a `.provenance.json` left without its model, rename or delete what it
names; to go on using your class file, enter its new name as `classes` of the model.

*Remove and delete files…* and a catalog model's *Delete files…* keep `<model>.yaml` while the same model is
still there in the other format (`.onnx` beside `.xml`). *Delete files…* deletes only what was downloaded, and
a `<model>.provenance.json` left without a class file of yours:

- A model of your own under the name of a downloaded one stays, with its class file.
- A class file that another model in the config names in `classes` stays.
- A class file you edited stays. The next download of that model then stops until you move the file away or
  delete it.
- D-FINE and RF-DETR models are downloaded without a class file. A `<model>.yaml` beside one stays too. The
  next download uses the class names in it, or stops when a `<model>.provenance.json` (of a model you trained)
  is there as well.

## Adding a model by path

A model anywhere on the machine (e.g. a fine-tuned RF-DETR `inference_model.onnx`) can be added by path,
in one of three ways:

- the Config page's *Add a model by path* form;
- `POST /v1/models/add` (form fields `path`, `name`, `family`, `classes`);
- `blue-onyx-prism add-model --path <file|dir> [--name n] [--family rfdetr] [--classes c.yaml]`.

Rules:

- `path` is a `.onnx` / `.xml` file or a directory holding exactly one model (a Hugging Face `onnx/`
  subfolder is searched too).
- A `<model>.yaml`, or a lone `classes.yaml` / `data.yaml` / `names.yaml` beside it, supplies the class
  names.
- A classes file chosen in the web UI (this form, its route, or a new or changed `classes` in the
  *Models JSON*) must end in `.yaml` or `.yml` and may not lie inside the data folder's `auth`, `tools`,
  `openvino` or `onnxruntime` (`config_form::check_classes_file`). `add-model` and the config file take any
  file name, and an entry that already names another kind of file keeps working.
- A classes file that cannot be read is reported with the line or the entry at fault, never with its text.
- A fine-tuned RF-DETR looks like D-FINE from outside, so `auto` needs a record beside the model file to know
  it: the line `family: rfdetr` in `<model>.yaml`, else `<model>.provenance.json`. Training writes both. The
  file must have the model's own name: one chosen as `classes` is read for the class names only.
- Without a record (a model from elsewhere, or one trained with 0.3.0 or earlier and copied or renamed without
  its `.provenance.json`), choose the family `rfdetr` in the model's row. That is enough for the detection, but
  not for the [half precision](#exportable-models) of a model you trained: for that, add the line
  `family: rfdetr` at the end of `<model>.yaml`. The file must have its class names under `NAMES:` or `names:`
  (in a plain list the line is an error), and the line may be there only once. In the installed service's
  `models` folder this needs an editor with administrator rights
  ([Troubleshooting](troubleshooting.md) shows how to open one), then a restart.
- When you replace a model file by another under the same name, replace its `.yaml` too and delete the old
  `.provenance.json`: a D-FINE model beside the record of an RF-DETR would run as one.
- Duplicate names or files are refused.

## Exporting models

You can export more models on this machine, from the Config page or the command line (on demand), or with a
Python environment of your own (by hand).

**On demand (no repo or Python needed).** On the Config page, *Resources*, section
*Models · exported on this machine*: click *Export* next to a model. The confirmation names the download,
what runs and the license.

1. The first export sets up a private toolchain (see [The export toolchain](#the-export-toolchain)).
2. It downloads the model's official weights and runs the export
   (see [What an export does](#what-an-export-does)).
3. The row shows the stage (1/6 ... 6/6) and a progress bar; the output goes to the Logs page.
4. A running export can be cancelled. One export runs at a time.
5. *and add to config* (checked by default) appends the model to `models` when it is done (enabled when no
   other model is; restart to load it).

Later exports reuse the toolchain: only the weights are downloaded (the first export took 60 s on an M1,
later ones 3-30 s).

Headless: `blue-onyx-prism fetch --resource model:yolo11s --allow-large` (`--allow-large`, or
`allow_large_downloads`, is only needed while the toolchain is not installed). This only puts the model's files into the models folder. To
use it, press *Add to config* in the model's row on the Config page's *Resources* tab, tick its *Load* on the
*Models* tab and press **Save models**, or add it to `models` in the config file. Then [restart the
service](install.md#controlling-the-service).

### Exportable models

Each is the resource `model:<name>`:

| Models | Recipe | Family | License |
|---|---|---|---|
| `yolov8{n,s,m,l,x}`, `yolov9{t,s,m,c,e}`, `yolo11{n,s,m,l,x}`, `yolo12{n,s,m,l,x}` | Ultralytics exporter, official `.pt` (assets v8.4.0) | `yolo8` (NMS in the service) | AGPL-3.0 |
| `yolov10{n,s,m,b,l,x}`, `yolo26{n,s,m,l,x}` | same | `yolo26` (end-to-end `[1,300,6]`) | AGPL-3.0 |
| `rfdetr-large` (RF-DETR L, 704x704) | transformers `RfDetrForObjectDetection` + `torch.onnx`, `Roboflow/rf-detr-large` safetensors | `rfdetr` | Apache-2.0 |
| `deimv2-{atto,femto,pico,n,s,m,l,x}` (320 / 416 / 640 px) | official DEIMv2 code (commit `add5bcd`) + `torch.onnx`, `Intellindust/DEIMv2_*_COCO` safetensors | `rtdetr` | Non-commercial / personal use (see [Licences](#licences)) |
| `mdv6-rtdetr-c` (MegaDetector v6 RT-DETR compact, 640 px; `animal`, `person`, `vehicle`) | RT-DETRv2 modules of the same DEIMv2 code + `torch.onnx`, Microsoft's `MDV6-apa-rtdetr-c.pth` (Zenodo 15398270, 322 MB with training state) | `rtdetr` | Apache-2.0 |
| `mdv6-yolov9-c`, `mdv6-yolov10-c` (MegaDetector v6, 640 px; `animal`, `person`, `vehicle`) | Ultralytics exporter, Microsoft's `.pt` (Zenodo 15398270) | `yolo8` / `yolo26` | AGPL-3.0 |
| `exdark-rfdetr-small`, `exdark-rfdetr-nano` (RF-DETR fine-tuned on ExDark, 512 / 384 px, 12 classes) | transformers `RfDetrForObjectDetection` + `torch.onnx`, `dronefreak/exdark-rfdetr-*` rfdetr checkpoints | `rfdetr` | Non-commercial / personal use (ExDark) |

MegaDetector (camera-trap animal / person / vehicle detector) and the ExDark fine-tunes are night-model
candidates; see [Night and IR](night-ir.md) for what they score on the night sets. MegaDetector's `vehicle`
is its own class, not COCO's `car`.

**Half precision.** OpenVINO's f16 is the default on a GPU and on an ARM CPU. These models run in f32, which
is slower, so prefer the smaller DEIMv2 / RF-DETR models on an iGPU:

- RF-DETR large and DEIMv2 L/X: f16 gives NaN or garbage.
- The ExDark RF-DETRs, and every RF-DETR you trained: fine-tuned ones can lose most of their confidence in
  f16. A trained one is known by its [record](#adding-a-model-by-path), not by the family `rfdetr`, which the
  downloaded RF-DETR nano to base have too; those run in f16.

On a GPU, a model's `gpu_precision` in the config wins over this. On an ARM CPU it does nothing.

### The export toolchain

The first export sets up a private toolchain: about 375 MB download and 1.3 GB on disk on macOS arm64, up
to ~495 MB / 1.7 GB on Linux x86_64. It holds:

- the pinned [uv](https://github.com/astral-sh/uv) release (SHA-256 checked);
- Python 3.13 installed by uv;
- the hashed package locks in `scripts/model-export/locks/` (Ultralytics, PyTorch CPU, ONNX, transformers;
  installed with `--require-hashes --only-binary :all:`).

The YOLO26-only toolchain of earlier versions (`yolo26-env/` ...) is replaced by the first export.

Supported where PyTorch 2.14 has CPU wheels: Windows x86_64, Linux x86_64 / aarch64, macOS arm64 (14+).

**Where things live.** Everything is under `<download_dir or exe dir>/tools/`:

| Folder | Holds |
|---|---|
| `uv/` | the pinned uv |
| `python/` | Python 3.13 |
| `export-env/` | the virtual environment |
| `export-weights/<name>/` | each model's downloaded weights |
| `export-work/` | scratch space of a running export |
| `export-config/` | Ultralytics / Hugging Face settings |
| `deimv2-src/` | the DEIMv2 source |

**Removing it.** *Remove export toolchain* on the `tool:uv` row (or deleting `tools/` while nothing runs)
frees it; exported models stay.

- It is refused while an export, a training or its environment setup runs (in the service or a `fetch` /
  `train` command).
- It leaves the two zero-byte lock files `tools/.model-export.lock` and `tools/.train.lock`.

**Removing an exported model.** *Delete files…* in its row deletes what the export made and the weights it
downloaded. A model of your own under that name stays, and so do one you exported by hand, an OpenVINO model
(`.xml`, `.bin`), a class file you edited and one that another model in the config names in `classes`. It is
refused while an export (also of another model), a training or another job of the Train area runs. A class
file that stays [stops the next export](#what-an-export-does) of that model until you move it away or delete
it.

### What an export does

1. It downloads the model's official weights (SHA-256 pinned). DEIMv2 also downloads the SHA-256 pinned
   source archive, of which only `engine/**/*.py` and the training configs `configs/**/*.yml` are extracted.
2. It runs the embedded `scripts/export_model.py` offline (Ultralytics and Hugging Face network access and
   auto-install off).
3. It checks the output against the PyTorch model with ONNX Runtime.
4. It moves `<name>.onnx` + `.yaml` into `models_dir`.

**Your own model under the name of an export.** An export never replaces it. It stops before it downloads
anything and names the file in the way. The same happens when you edited the class file of an exported model
that has to be exported again.

- To keep your model, rename the files the message lists to one new name, change the config entry that uses
  them, and export again.
- If only the class file (`.yaml`) is in the way, rename or delete it and export again. To go on using it,
  enter its new name as `classes` of the model.
- If the files were left by an interrupted export (a power cut), delete them and export again.

### Security of exports

This is the one feature that runs downloaded code (everything else is data loaded by whitelist). It only
runs when you click *Export* or name the resource on the command line.

- Export subprocesses run with a minimal environment: `PATH`, `HOME`, the temp dir, locale,
  `HTTP(S)_PROXY`/`NO_PROXY` and, if you set them, `SSL_CERT_FILE`/`SSL_CERT_DIR`. Nothing else from the
  service's environment reaches uv or Python.
- Cancelling an export kills every helper process it started.
- Runtime libraries (OpenVINO, ONNX Runtime, CUDA) are loaded only from the configured runtime directories
  (`openvino_dir`, `onnxruntime_dir`, `<download root>/openvino`, `onnxruntime/<flavor>`,
  `onnxruntime/cuda-libs`) or the OS library directories, never from the working directory. Anyone who can
  write those directories can run code as the service, so keep them writable by the service account and
  administrators only.

### Licences

- YOLO (Ultralytics) exports and the MegaDetector YOLO models are AGPL-3.0; RF-DETR L and the MegaDetector
  RT-DETR are Apache-2.0; the ExDark fine-tunes are non-commercial / personal use (ExDark). The
  [Exportable models](#exportable-models) table lists each.
- DEIMv2 license: **non-commercial / personal use only.** The DEIMv2 repository moved from Apache-2.0 to the
  non-commercial DEIMv2 License (2026-08-24), which also covers the model weights. The export pins the last
  Apache-2.0 source commit (`add5bcd`) and weights published in 2025-10, but treat DEIMv2 as personal use
  (e.g. your own cameras); commercial use needs a license from Intellindust. The DINOv3-based variants
  (`deimv2-s/m/l/x`) also carry Meta's DINOv3 License for the backbone.
- Weights are never committed (YOLO weights are AGPL-3.0); `models/`, `cache/` and `openvino/` are
  git-ignored.

### Exporting by hand

**By hand** (also makes OpenVINO IR): from a repository checkout, make a virtual environment from the
service's hashed lock and run the export script.

```sh
uv venv --python 3.13 .venv
# The service's lock, every package checked against its SHA-256 (Linux and Windows; on macOS arm64
# use scripts/model-export/locks/macos-arm64.txt and drop --torch-backend cpu):
uv pip install --require-hashes --no-deps --only-binary :all: --torch-backend cpu -r scripts/model-export/locks/torch-cpu-index.txt
uv pip install openvino==2026.5.0                         # the OpenVINO IR step (not in the lock; --no-openvino skips it)
.venv/bin/python scripts/export_model.py --name yolo26n yolo26s   # Linux / macOS (Windows: .venv/Scripts/python.exe)
.venv/bin/python scripts/export_model.py --name deimv2-n --weights <dir with model.safetensors + config.json> --source <DEIMv2 checkout>
```

1. This writes `<name>.{xml,bin,onnx,yaml}` and prints the `"models"` snippet for the config file (`--help`
   lists the recipes and options).
2. The output directory is `--out-dir`: by default `target/release/models` when it exists (that is, next to
   the release exe), else `models/`. Point it at the `models` directory next to the exe you run (the Config
   page names it).
3. The files then appear under *Local models (not in config)* with an *Add to config* button. The `.onnx` is
   preferred: it also runs on ONNX Runtime, incl. CoreML.

To change the pinned export packages, edit `scripts/requirements-model-export.txt` and regenerate the locks
with `scripts/model-export/gen_locks.sh <path to the pinned uv>`.

## Converting ONNX models to OpenVINO IR

ONNX models (the YOLOv5 ipcam and RT-DETRv2 catalogs) load directly. If one fails on the ONNX frontend, or to
ship FP16 weights, convert it with the same venv as [Exporting by hand](#exporting-by-hand):

```sh
.venv/bin/python scripts/convert_onnx_to_ir.py models/rt-detrv2-s.onnx   # -> models/rt-detrv2-s.{xml,bin}
```

## Related

- [Devices and hardware](devices.md): which device each model runs on
- [Benchmark](benchmark.md): comparing models and devices on your images
- [Night and IR](night-ir.md): night models, night thresholds and verifiers
- [Configuration reference, Model entries](../reference/config.md#model-entries): every per-model key
- [Command line reference](../reference/cli.md): `download-models`, `list-models`, `add-model`, `fetch`
- [Training on your own cameras](../training/README.md): training a model on your own reviewed frames
