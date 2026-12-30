<p align="center">
  <img src="assets/icons/icon-192.png" width="96" height="96" alt="">
</p>

<h1 align="center">Blue Onyx Prism</h1>

<p align="center">
  Object detection for Blue Iris on the GPU or CPU you already have, and models trained on your own cameras.
</p>

<p align="center">
  <a href="https://github.com/patrickgods1/blue-onyx-prism/actions/workflows/ci.yml"><img src="https://github.com/patrickgods1/blue-onyx-prism/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status"></a>
  <a href="https://github.com/patrickgods1/blue-onyx-prism/releases"><img src="https://img.shields.io/github/v/release/patrickgods1/blue-onyx-prism" alt="Latest release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="License: MIT"></a>
  <img src="https://img.shields.io/badge/platforms-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey" alt="Platforms: Windows, Linux, macOS">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/review-dark.png">
  <img src="docs/images/screenshots/review-light.png" alt="The Review page: a frame from a public MEVA clip of a station passageway, with proposed person boxes. The panel on the right asks 'Is this a person?' for the selected box, with buttons to accept, reject, relabel or mark it unsure, and shows which auto-label models agreed.">
</picture>

Blue Onyx Prism is an object detection service for [Blue Iris](https://blueirissoftware.com/). It answers the
same HTTP API as CodeProject.AI, so Blue Iris uses it as it is. It runs models on Intel GPUs through
[OpenVINO](https://github.com/openvinotoolkit/openvino), on NVIDIA, DirectX 12 and Apple GPUs through
[ONNX Runtime](https://onnxruntime.ai/), and on the CPU everywhere. The default device, `auto`, picks one for
each model from a ranking of the hardware it finds, or from your benchmark results. It can also keep frames
from your cameras, help you label them, and train a model on them that then serves Blue Iris like any other.

It is modeled on [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT), and adds several models served at
once (`/v1/vision/custom/{model}`), YOLO26 end-to-end models and native OpenVINO inference on Intel GPUs on
Windows. It was formerly **Blue Onyx OpenVINO**:
[Coming from Blue Onyx OpenVINO](docs/guides/install.md#coming-from-blue-onyx-openvino) says what changes on
the first start.

## Quick start

### Install

Download the installer for your system from the
[releases page](https://github.com/patrickgods1/blue-onyx-prism/releases). It registers a background service.
On its first start the service downloads the runtimes this machine needs and the default model, so the machine
needs internet access once; the web UI shows the progress.

| System | Installer |
|---|---|
| Windows 10/11 x64 | `blue-onyx-prism-<version>-windows-x86_64.msi` |
| Debian / Ubuntu 22.04+ | `blue-onyx-prism_<version>-1_amd64.deb` |
| Fedora / RHEL 9+ | `blue-onyx-prism-<version>-1.x86_64.rpm` |
| macOS 14+ (Apple silicon) | `blue-onyx-prism-<version>-macos-aarch64.pkg` |

- The installers are not code-signed yet.
  [Install with an installer](docs/guides/install.md#install-with-an-installer) says how to get past each
  system's warning, and where the program and its data go.
- Without an installer: the portable [archive](docs/guides/install.md#quick-start-archive) or
  [Docker](docs/guides/install.md#docker).
- Each download has a `.sha256` file and a build attestation:
  [Verifying a download](docs/RELEASE_CHECKLIST.md#verifying-a-download-for-users-link-it-from-the-release-notes).
- To upgrade with an installer, install the new version over the old one; it keeps your data. Archive, Docker
  and how to go back: [Upgrading](docs/guides/install.md#upgrading).
- Upgrading a Windows MSI install of 0.2.0 or earlier needs one step by hand first:
  [Upgrading from 0.2.0 or earlier](#upgrading-from-020-or-earlier).

### First sign-in

1. Open `https://localhost:32169/` on the server, or `https://<server address>:32169/` on another computer of
   your network. The browser warns once that it does not know the certificate: that is expected, go on to the
   page (*Advanced*, then the link to continue).
2. The page shows a command for your system, with a Copy button, and says how to run it. Run it on the server. It
   prints a one-time setup code and the certificate's fingerprint. Without the page: the
   [command for each system](docs/guides/troubleshooting.md#config-file-log-and-commands-on-each-system).
3. Check that the fingerprint your browser shows is the one printed ([where to
   click](docs/guides/troubleshooting.md#the-browser-warns-about-the-certificate)), then enter the
   code and create the first account ([The first start](docs/guides/network-and-accounts.md#the-first-start)).

### Blue Iris setup

1. In Blue Iris, *Settings* -> *AI*: enable the AI server, choose CodeProject.AI Server, address `127.0.0.1`
   (or the machine running this service) and port `32168`.
2. Per camera, *Alerts* -> *Artificial Intelligence*: leave the custom models field empty to use the default
   model, or enter configured model names, such as `ipcam-general,yolo26s`.
3. Blue Iris on another machine: add its address to `detection_clients` in the config file. By default only
   this machine may call the detection API (in Docker, the whole local network)
   ([Detection clients](docs/guides/network-and-accounts.md#detection-clients)).

Every step, and how to check that detections arrive:
[Blue Iris setup](docs/guides/install.md#blue-iris-setup).

> [!NOTE]
> A fresh config uses the blue-onyx `IPcam-general` model, whose weights are AGPL-3.0. For private use on
> your own cameras that asks nothing extra; see [License](#license) for what it means and for Apache-2.0
> models you can choose instead.

## Highlights

- **Drop-in for Blue Iris.** The CodeProject.AI / DeepStack API (`/v1/vision/detection`,
  `/v1/vision/custom/{model}`, `/v1/vision/custom/list`), with the same response fields.
- **Your hardware, picked for you.** OpenVINO for Intel integrated and discrete GPUs and the CPU; ONNX Runtime
  for NVIDIA (CUDA, TensorRT), any DirectX 12 GPU (DirectML), Apple silicon (CoreML) and the CPU. A model
  whose compile or warm-up fails on a GPU falls back to the CPU; with `auto` it tries each candidate in turn
  and always ends on the CPU.
- **Several models at once.** Each has its own worker, device, threshold, class filter and metrics. A night
  model can take the dark and infrared frames of another ([Night / IR detection](docs/guides/night-ir.md)).
- **Many detector families.** YOLO26, YOLOv5, YOLOv8 to YOLO12, RT-DETRv2, DEIMv2, D-FINE and RF-DETR, as ONNX
  or OpenVINO IR; models that need an export are exported on your machine when you ask.
- **A benchmark that answers "which model, which device, which threshold".** It scores every model on every
  device on public or your own images, and saves a threshold per device
  ([Benchmark](docs/guides/benchmark.md)).
- **Training on your own cameras.** Collect frames from Blue Iris or import footage, let auto-labelling
  propose boxes, review them, and fine-tune YOLO26, YOLO11, YOLOv8, RF-DETR, RT-DETRv2 or D-FINE on an
  NVIDIA GPU or Apple silicon (D-FINE on NVIDIA only;
  [Training on your own cameras](docs/training/README.md)).
- **A web UI** for status, a test page, the config, the benchmark and the whole training loop, in light and
  dark, on a desktop or a phone. Prometheus metrics for monitoring.
- **Runs as a service**: a Windows service, a systemd unit, a launchd daemon or a Docker container.
- **Local and private.** Only the local network is answered, people sign in over HTTPS, and no telemetry is
  sent. Every outbound connection is listed, with how to turn it off ([Privacy](#privacy)).

## Screenshots

**Home**: the models, their device and state, and how to point Blue Iris at the service.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/home-dark.png">
  <img src="docs/images/screenshots/home-light.png" alt="The Home page: version 0.3.0, Ready, running on ort:coreml; a table of five models (rfdetr-small as the default, dfine-s, rt-detrv2-s, rfdetr-nano, IPcam-general), each Ready on ort:coreml with its request count and queue; below it, the usage notes for Blue Iris.">
</picture>

**Test**: send an image to any model and see its boxes and timings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/test-dark.png">
  <img src="docs/images/screenshots/test-light.png" alt="The Test page's result: five objects from rfdetr-small on ONNX Runtime CoreML (inference 106 ms) drawn on a public MEVA frame: three people and two benches, with a table of label, confidence and box.">
</picture>

**Benchmark, Compare**: every model on every device, ranked for your goal.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/compare-dark.png">
  <img src="docs/images/screenshots/compare-light.png" alt="The Benchmark Compare step on 340 public images: rfdetr-small ranks first on F1 (0.73) on ort:coreml, ort:cpu and openvino:cpu; the table lists recall, precision, false alerts per 100 empty frames, the suggested threshold and the p95 time of each model and device.">
</picture>

**Benchmark, Tune**: pick the threshold from the curves, and see what you would miss and what would alert.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/tune-dark.png">
  <img src="docs/images/screenshots/tune-light.png" alt="The Benchmark Tune step for rfdetr-small on ort:coreml: F1, recall, precision and false alerts plotted against the threshold, with a suggested threshold of 0.40 (F1 0.72, recall 0.68, precision 0.77) and a button to save it for that model and device.">
</picture>

**Trained models**: a run's metrics and curves, and *Use as* to put the model to work.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/trained-dark.png">
  <img src="docs/images/screenshots/trained-light.png" alt="A trained yolo26n model on the Trained models page: tiles for epoch, time, best mAP, loss, learning rate and peak memory, charts of training and validation loss and of the quality metrics per epoch, and a 'Use as' control set to night model of rfdetr-small.">
</picture>

**Config, Models**: which models load, the default, the device and the threshold of each.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/screenshots/models-dark.png">
  <img src="docs/images/screenshots/models-light.png" alt="The Config page's Models tab: rfdetr-small and rfdetr-nano, each with its family and Apache-2.0 licence, a Load checkbox, a Default choice, the device (auto, resolved to ort:coreml with its benchmark time and threshold), the threshold, the night model and the classes.">
</picture>

The screenshots show public data only: frames of the [MEVA](https://mevadata.org) clips (CC BY 4.0) and the
public benchmark image sets. Every page: [Web UI](docs/guides/web-ui.md).

## Supported platforms

| System | Devices | Notes |
|---|---|---|
| Windows 11 x86_64 | Intel GPU (`openvino:gpu`), NVIDIA (`ort:cuda`, `ort:tensorrt`), any DirectX 12 GPU (`ort:directml`), CPU | The primary target. Windows 10 22H2 should work but is untested. |
| Linux x86_64 | Intel GPU (`openvino:gpu`), NVIDIA (`ort:cuda`, `ort:tensorrt`), CPU | Intel GPUs need `intel-opencl-icd` and the `render` group. AMD GPUs run on the CPU. |
| macOS 14+ arm64 | Apple GPU and Neural Engine (`ort:coreml`), CPU | OpenVINO has no GPU plugin for Apple silicon; CoreML runs through ONNX Runtime. |

`blue-onyx-prism list-devices` shows what this machine can run and what `auto` picks. What it picks for each
system and GPU, and the setup each needs: [Devices and hardware](docs/guides/devices.md).

## Models

Catalog models download by name (`blue-onyx-prism download-models --name rfdetr-small --add-to-config`, or the
Config page's *Resources* tab). Models that are published only as PyTorch weights are exported to ONNX on your
machine, on request, by a pinned toolchain. Any other ONNX or OpenVINO IR model of a supported family can be
added by path.

| Family | Models | How you get them | Licence |
|---|---|---|---|
| `yolo5` | blue-onyx IPcam models (`IPcam-general`, the default, and others) | Download | AGPL-3.0 |
| `rtdetr` | RT-DETRv2 | Download | Apache-2.0 |
| `detr` | D-FINE | Download | Apache-2.0 |
| `rfdetr` | RF-DETR nano, small, base, medium | Download | Apache-2.0 |
| `rfdetr` | RF-DETR large | Export | Apache-2.0 |
| `yolo26` | YOLO26, YOLOv10 | Export (Ultralytics) | AGPL-3.0 |
| `yolo8` | YOLOv8, YOLOv9, YOLO11, YOLO12 | Export (Ultralytics) | AGPL-3.0 |
| `rtdetr` | DEIMv2 | Export | Non-commercial / personal use |
| `rtdetr`, `yolo8`, `yolo26` | MegaDetector v6 (animal, person, vehicle) | Export | Apache-2.0 (RT-DETR), AGPL-3.0 (YOLO) |
| `yolo26`, `yolo8`, `rfdetr`, `detr` | Models you train on your own cameras | Train | The base model's licence |

Every exportable model, its source and its licence: [Models](docs/guides/models.md). What each family
expects and returns: [Families and their tensors](docs/ARCHITECTURE.md#families-and-their-tensors).

## Performance

The Apple M1 charts come from the built-in benchmark, which times each model on each device and scores its
detections on labelled images. Each chart compares models on one machine and names its device and source.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/speed-m1-dark.svg">
  <img src="docs/images/charts/speed-m1-light.svg" alt="Bar chart of the p50 time per image on an Apple M1. On ort:coreml: IPcam-general 24 ms, D-FINE-S 50 ms, RF-DETR nano 53 ms, RT-DETRv2-S 66 ms, RF-DETR small 89 ms. On openvino:cpu: 42, 91, 90, 111 and 151 ms. On ort:cpu: 83, 140, 130, 259 and 233 ms.">
</picture>

On an Apple M1, CoreML (GPU and Neural Engine) takes 54-60% of the time `openvino:cpu` takes, and
`openvino:cpu` is faster than `ort:cpu` for every model.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/accuracy-speed-m1-dark.svg">
  <img src="docs/images/charts/accuracy-speed-m1-light.svg" alt="Scatter chart of AP50 on COCO-CCTV against the p50 time per image on an Apple M1 with ort:coreml: IPcam-general 0.64 at 24 ms (scored on person and vehicle only), D-FINE-S 0.76 at 50 ms, RF-DETR nano 0.76 at 53 ms, RT-DETRv2-S 0.75 at 66 ms, RF-DETR small 0.80 at 89 ms.">
</picture>

Tables, both image sets and the method:
[Speed and accuracy on an Apple M1](docs/research/performance-m1-2026-12.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/speed-uhd630-dark.svg">
  <img src="docs/images/charts/speed-uhd630-light.svg" alt="Bar chart of the time per image on an Intel UHD 630 with openvino:gpu and OpenVINO 2026.5.0, as reported in the CHANGELOG (statistic and image set not recorded): YOLO26s 46 ms, D-FINE-S 79 ms, RT-DETRv2-S 115 ms, MegaDetector v6 RT-DETR 127 ms.">
</picture>

On an Intel UHD 630 integrated GPU (`openvino:gpu`, f16, OpenVINO 2026.5.0), as reported in the
[CHANGELOG](CHANGELOG.md): YOLO26s 46 ms, D-FINE-S 79 ms, RT-DETRv2-S 115 ms. The CHANGELOG gives one time per
model; its statistic and image set are not recorded, so these do not compare with the M1 p50 figures.

Under load: on an Apple M1 (a release build of November 2026, before 0.3.0; IPcam-general on
`openvino:cpu`), the load-test client's 10 requests per second for 5 minutes were answered at p50 51 ms and
p99 65 ms; memory peaked at 269 MB (262 MB before the load)
([closing measurement](docs/history/PRODUCTION_REVIEW.md#audit-2026-11-phase-11-notes-closing)).

**Measure your own.** Your hardware and cameras decide which model and device fit best. Run
`blue-onyx-prism benchmark --all-devices`, or the web UI's *Benchmark* page, on the public image sets or on
your own frames. `--apply` writes each model's recommended device, and the *Tune & save* step saves a
threshold per device ([Benchmark](docs/guides/benchmark.md)).

## Train on your own cameras

A model trained on your own cameras is trained on your scenes, your lighting and your infrared. Blue Onyx
Prism runs the whole loop: frames come from collection or imported footage, through auto-labelling and your
review, to a training run, a benchmark on frames it never trained on, and a model in use. New frames start the
next round.

```mermaid
flowchart LR
    accTitle: The training loop
    accDescr: Collect frames from Blue Iris or import footage, auto-label them, review the boxes, run the dataset check, export the reviewed frames, train, benchmark the model and use it. New frames start the loop again.
    C["Collect frames"] --> A["Auto-label"]
    I["Import footage"] --> A
    A --> R["Review"]
    R --> D["Dataset check"]
    D --> E["Export"]
    E --> T["Train"]
    T --> B["Benchmark"]
    B --> U["Use the model"]
    U -.->|new frames| C
```

Auto-labelling proposes boxes with MM-Grounding-DINO and RF-DETR, checked by Qwen3-VL and SigLIP 2. The boxes
wait for you: you review them, or accept in one go the frames whose boxes were all triaged `accept`. Training
needs an NVIDIA GPU (Windows or Linux) or Apple silicon, and sets up its own pinned Python environment on the
first run.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/charts/fine-tune-dark.svg">
  <img src="docs/images/charts/fine-tune-light.svg" alt="Bar chart: stock RF-DETR nano against the same model fine-tuned on one home's cameras, scored on 318 held-out frames from those cameras. AP50 0.63 to 0.91, AP50-95 0.50 to 0.74, F1 0.61 to 0.86.">
</picture>

In-domain: one home's 4 cameras, 318 held-out frames of camera days the model never trained on, scored on an
Apple M1 with `ort:coreml`. Fine-tuning RF-DETR nano raised AP50 from 0.628 to 0.909. It measures what
fine-tuning does for the cameras it was trained on, not for other cameras
([Fine-tuning on one camera setup](docs/research/fine-tune-own-cameras-2026-11.md)).

The steps, what each needs and the Train area's pages:
[Training on your own cameras](docs/training/README.md).

## How it works

One process serves the detection API to Blue Iris over plain HTTP and the web pages to people over HTTPS.
Each enabled model has its own worker on a GPU or the CPU. After a reply, the frame can be kept for the
dataset. Python runs only as child processes you start: model export, footage import, auto-labelling, the
dataset checks and training.

```mermaid
flowchart LR
    accTitle: How Blue Onyx Prism fits together
    accDescr: Blue Iris sends alert images over plain HTTP and people use the web pages over HTTPS. Each model's worker runs on a GPU or the CPU through OpenVINO or ONNX Runtime. After the reply the worker can keep the frame in the dataset folder. The Train area reviews it and starts Python child processes, which read the frames and labels and return an ONNX file; the Train area adds the trained model to the config and it is served like any other.
    U[Browser] -->|HTTPS, signed in| UI[Web UI<br/>and Train area]
    BI[Blue Iris] -->|plain HTTP<br/>/v1/vision/*| W[Model workers<br/>one per model]
    UI -->|config, tests,<br/>trained models| W
    W --> RT[OpenVINO or<br/>ONNX Runtime]
    RT --> D[GPU / NPU / CPU]
    W -->|after the reply| DS[(Dataset folder)]
    UI -->|review| DS
    UI -->|starts jobs| PY[Python child processes:<br/>auto-label, training]
    DS -->|frames, labels| PY
    PY -.->|ONNX file| UI
```

The components, the rules each area keeps and the design decisions: [Architecture](docs/ARCHITECTURE.md).

## Security and privacy

- Only the local network is answered; other addresses are refused
  ([Local network only](docs/guides/network-and-accounts.md#local-network-only)).
- People sign in over HTTPS (port 32169, a self-signed certificate you check once). Plain HTTP (port 32168)
  serves Blue Iris's routes only; the detection API answers only this machine by default (the whole local
  network in Docker)
  ([HTTPS, network access and accounts](docs/guides/network-and-accounts.md)).
- Security problems: see [SECURITY.md](SECURITY.md).

### Privacy

Blue Onyx Prism sends no telemetry, usage statistics or images anywhere. These are all the outbound
connections it makes, and how to turn each off:

| Connection | When | Turn off |
|---|---|---|
| `api.github.com` (latest release of this project) | The server asks once an hour at most, only while the web UI home page is open in a browser. Only the version check; nothing is downloaded or installed from it. | Set `check_updates` to `false` in the config: no request is made and the home page shows no update note. Applies at once. |
| Runtime downloads: OpenVINO (`storage.openvinotoolkit.org`), ONNX Runtime and DirectML (`api.nuget.org`; the CUDA flavor from `aiinfra.pkgs.visualstudio.com`, Microsoft's `onnxruntime-cuda-12` feed, which redirects to `*.vsblob.vsassets.io`), NVIDIA CUDA libraries (PyPI wheels, `files.pythonhosted.org`) | At startup for what the config and the hardware need, and when you press Download. Each file is checked against a pinned SHA-256. | `"auto_download": false` (then only the Download button and `fetch` download). Large files also need `allow_large_downloads`. |
| Model downloads (`huggingface.co` for the IPcam models and RT-DETRv2, GitHub releases for exportable weights) | At startup for configured models, `download-models`, `fetch`, or the Download / Export buttons. | `"auto_download": false`. Models on disk are never fetched again. |
| Model export and training tools (`github.com`, PyPI, `huggingface.co`, `download.pytorch.org`) | Only when you start an export, an auto-label or a training run (never by `auto_download`). | Do not start them. |
| Benchmark datasets, import samples, video URLs (`storage.googleapis.com`, `zenodo.org`, `mevadata-public-01.s3.amazonaws.com`, the site of a URL you give to `train import`) | Only when you pick a built-in dataset or import source. | `benchmark.auto_download_datasets: false`; do not use the import sources. |
| `huggingface.co` with your token (gated SAM 3 weights) | Only after you run `blue-onyx-prism hf-login` and press the Auto-label tab's download. The token goes to huggingface.co only. | `blue-onyx-prism hf-logout`. |

For a machine with no internet, set `"auto_download": false` and `"check_updates": false`, prepare the files
elsewhere with `fetch --for-config` and copy them over (see [First run](docs/guides/install.md#first-run));
the service then makes no outbound connection at all.

## Upgrading from 0.2.0 or earlier

Windows MSI only. Versions 0.1.0 and 0.2.0 left `C:\ProgramData\BlueOnyxPrism` writable by every
account on the PC, and the service loads DLLs and models from it, so a newer installer does not use
that folder. With 0.2.0 or earlier installed (or a development build from before this rule, also
numbered 0.2.0) and that folder there, or a file of that name, setup stops before it changes
anything, with a message that starts "Blue Onyx Prism setup stopped:"; a folder like that without
the old version installed stops setup the same way, with "Setup ended because of an error; nothing
was changed". Either way the version you have keeps running. The one step: set the old folder
aside, then install. In an elevated PowerShell (Start, type *PowerShell*, *Run as administrator*):

```powershell
Stop-Service BlueOnyxPrismService
Rename-Item C:\ProgramData\BlueOnyxPrism BlueOnyxPrism.old
```

Then run the installer again. If you installed the old version into a folder other than
`C:\Program Files\Blue Onyx Prism`, setup stops with a message naming that folder: this version
installs only there, and a failed upgrade would write the old files back into a folder other
accounts may be able to change. Set the data folder aside first, as above (the old version's
uninstall deletes it), then uninstall the old version (*Settings*, *Apps*), then run the installer.
It makes a new `C:\ProgramData\BlueOnyxPrism` and the service starts
from scratch: it downloads OpenVINO, ONNX Runtime and the default model again (the tools for
exporting and training too, when you use them) and rebuilds its cache, which takes a few minutes;
the web UI asks you to create the first account, and the HTTPS certificate is new.

Anything in `BlueOnyxPrism.old` may have been changed by another account, so bring back only what
cannot hurt the new install:

- **Not the config file.** Do not copy `blue_onyx_prism_config_service.json` back, and do not paste
  it into the new one: a single line someone else added is enough to take the new install over.
  `tls_cert_path` / `tls_key_path` can name a certificate whose key they hold (they can then read
  every sign-in on your network); `allowed_networks`, `detection_clients` and `allowed_hosts` widen
  who may connect; a model's `path` or `classes`, `night_model` and `verify` can load model files
  from a folder others can write; `save_image_path` and the `collect` folders can send camera
  frames where others can read them; `download_dir`, `cache_dir`, `log_path`, `models_dir`,
  `openvino_dir` and `onnxruntime_dir` can move what the service loads. Newer versions also read
  keys 0.2.0 did not know, so a line that did nothing before can act now. Open the old file in
  Notepad only to read your settings, and set them again in the web UI (*Config*) or by typing
  them into the new file: plain values such as `port`, `request_timeout_secs` and
  `confidence_threshold`, and the names of the models you used.
- **Not models.** Add them again by name: catalog models download again and exported ones are
  exported again (the Config page's *Resources* card, *Add to config*), and a model of your own
  comes from your original file (`blue-onyx-prism.exe --config
  C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json add-model --path <file>`, elevated),
  never from the old folder: a file you recognize by name can hold other bytes.
- `dataset`, if you collected frames (pre-release builds only): frames and label files, which the
  service reads as data. Copy it back with this command, which skips junctions and symbolic links,
  to folders and to files (`/XJD /XJF`: another account could have planted one that leads to your
  own files) and takes no permissions
  along (`/COPY:DAT`), in an elevated PowerShell with the service stopped. First check that the
  `dataset` folder itself is no link (the first line prints nothing for a real folder):

  ```powershell
  (Get-Item -Force C:\ProgramData\BlueOnyxPrism.old\dataset).LinkType
  Stop-Service BlueOnyxPrismService
  robocopy C:\ProgramData\BlueOnyxPrism.old\dataset C:\ProgramData\BlueOnyxPrism\dataset /E /XJD /XJF /COPY:DAT
  Start-Service BlueOnyxPrismService
  ```

  Not `training`: its runs hold checkpoints and models that the training tools and the service
  load; train again from the dataset.
- Never `openvino`, `onnxruntime`, `tools`, `cache` or `auth`: they come back by themselves, and a
  copy would bring along whatever another account put there.

When the service works, delete `C:\ProgramData\BlueOnyxPrism.old`.

The tray / menu bar icon and the installers' checksums:
[Install with an installer](docs/guides/install.md#install-with-an-installer).

## Documentation

The [documentation index](docs/README.md) lists every page. Where to start:

| You want to | Start at |
|---|---|
| Install it, run it as a service, connect Blue Iris | [Installing and running](docs/guides/install.md) |
| Choose devices and models | [Devices and hardware](docs/guides/devices.md), [Models](docs/guides/models.md) |
| Set up HTTPS, accounts and who may connect | [HTTPS, network access and accounts](docs/guides/network-and-accounts.md) |
| Compare models and tune thresholds | [Benchmark](docs/guides/benchmark.md) |
| Handle night and infrared cameras | [Night / IR detection](docs/guides/night-ir.md) |
| Train a model on your own cameras | [Training on your own cameras](docs/training/README.md) |
| Look up a config key, a route or a command | [Configuration](docs/reference/config.md), [HTTP API](docs/reference/http-api.md), [Command line](docs/reference/cli.md) |
| Monitor it, or fix a problem | [Monitoring](docs/guides/monitoring.md), [Troubleshooting](docs/guides/troubleshooting.md) |
| Read the measurements behind the numbers | [Measurements](docs/README.md#measurements); the Performance sources above |

## For developers

It is written in Rust (edition 2024) on the `openvino` and `ort` crates; Python runs only for model export and
the training jobs.

```sh
cargo build --release
cargo run --release -- setup-openvino              # OpenVINO runtime next to the executable
cargo run --release -- download-models --name IPcam-general --add-to-config
cargo run --release                                # serve on 32168 (HTTP) and 32169 (HTTPS)
cargo test                                         # unit tests need no OpenVINO
```

- [Development](docs/DEVELOPMENT.md): prerequisites, building, tests and CI, conventions, repository layout.
- [Architecture](docs/ARCHITECTURE.md): how the parts fit, the rules of each area, the design decisions.
- [Writing the docs](docs/WRITING_DOCS.md) and the [release checklist](docs/RELEASE_CHECKLIST.md).
- AI coding agents start from [`CLAUDE.md`](CLAUDE.md) (the map of the code and its rules); other tools read
  [`AGENTS.md`](AGENTS.md).

## Reporting problems and security issues

Bug reports and feature requests go to the GitHub issue tracker (the templates ask for
`blue-onyx-prism --version`, your OS, the `list-devices` output and the `diagnostics` output).
Security problems: see [SECURITY.md](SECURITY.md). Changes per version: [CHANGELOG.md](CHANGELOG.md).

## License

MIT. Portions derived from [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT, Marcus Asteborg). See
`LICENSE`; third-party code in the archives and binaries (OpenVINO, ONNX Runtime, DirectML, the embedded font
and the Rust crates) is listed with its licenses in `THIRD_PARTY_LICENSES.md`. Ultralytics YOLO weights and
the Ultralytics exporter are AGPL-3.0 and are not distributed with this project: the on-demand export
downloads the official weights from Ultralytics' GitHub release on your request and exports them on your
machine ([Exporting models](docs/guides/models.md#exporting-models)), as it does for RF-DETR large
(Apache-2.0) and DEIMv2 (non-commercial / personal use, see [Licences](docs/guides/models.md#licences)). The
blue-onyx IPcam models, RT-DETRv2, D-FINE and RF-DETR models are downloaded from their own Hugging Face
repositories under their own licenses.

**The default model is AGPL-3.0.** The blue-onyx `IPcam-general` weights (also the other IPcam
models in the catalog) are licensed AGPL-3.0, and a fresh config uses `IPcam-general`. The project
downloads them on your request and does not ship them. That license has conditions for people who
redistribute the model or offer it as a network service to others; for private use on your own
cameras it asks nothing extra. This is a plain summary, not legal advice. To avoid it, choose an Apache-2.0
model (RF-DETR, RT-DETRv2, D-FINE; the Config page's Resources list shows each model's license) or your own.

**Credits.** The demo frames in the screenshots come from MEVA (Multiview Extended Video with Activities),
Kitware Inc. and IARPA DIVA, [mevadata.org](https://mevadata.org), CC BY 4.0; the footage import can fetch
them as a sample. The benchmark image sets and their licences:
[Benchmark image sets](docs/reference/bench-images.md).

## Moved sections

This page used to hold the whole manual. Links into its old sections land here; each points at the section's
new home.

### Configuration

[Configuration reference](docs/reference/config.md): every key of the config file.

### Upgrading an archive install

[Upgrading an archive install](docs/guides/install.md#upgrading-an-archive-install) in the install guide.

### Running as a service

[Running as a service](docs/guides/install.md#running-as-a-service) in the install guide.

### Docker

[Docker](docs/guides/install.md#docker) in the install guide.

### Exporting models

[Exporting models](docs/guides/models.md#exporting-models) in the models guide.

### Local network only

[Local network only](docs/guides/network-and-accounts.md#local-network-only) in the network and accounts
guide.

### Detection clients

[Detection clients](docs/guides/network-and-accounts.md#detection-clients) in the network and accounts guide.

### Signing in

[Signing in](docs/guides/network-and-accounts.md#signing-in) in the network and accounts guide.

### Commands run as administrator or root

[Commands run as administrator or root](docs/guides/network-and-accounts.md#commands-run-as-administrator-or-root)
in the network and accounts guide.
