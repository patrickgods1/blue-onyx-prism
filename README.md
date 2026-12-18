# Blue Onyx Prism

Blue Iris / CodeProject.AI compatible object detection service, written in Rust on native
[OpenVINO](https://github.com/openvinotoolkit/openvino) and [ONNX Runtime](https://onnxruntime.ai/).
Runs on Intel integrated and discrete GPUs (OpenVINO), NVIDIA GPUs (CUDA/TensorRT), any DirectX 12 GPU on
Windows (DirectML), Apple silicon (CoreML) and on CPU everywhere (Windows x86_64, Linux x86_64, macOS arm64).
The default device `auto` picks the best option for the detected hardware; see
[Hardware and device selection](docs/guides/devices.md#hardware-and-device-selection) and [docs/history/PLAN.md](docs/history/PLAN.md).

Formerly **Blue Onyx OpenVINO**: [Coming from Blue Onyx OpenVINO](docs/guides/install.md#coming-from-blue-onyx-openvino)
says what changes on the first start.

Modeled on [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT), adding multi-model serving
(`/v1/vision/custom/{model}`), YOLO26 end-to-end models and Intel GPU inference on Windows.

## Features

- Drop-in CodeProject.AI / DeepStack compatible API for Blue Iris (`/v1/vision/detection`, `/v1/vision/custom/{model}`, `/v1/vision/custom/list`).
- Native OpenVINO inference: Intel integrated/discrete GPU on Windows and Linux, CPU everywhere, automatic GPU -> CPU fallback.
- ONNX Runtime as a second runtime (NVIDIA CUDA/TensorRT, DirectML, CoreML, CPU) with `auto` device selection by detected hardware.
- Several models served at once, each with its own worker and metrics; per-model device, threshold, class filter and lazy loading.
- Model families: YOLO26 / YOLOv10 (end-to-end), YOLOv5 (the blue-onyx IPcam models), YOLOv8/9/11/12, RT-DETRv2 and DEIMv2, D-FINE, RF-DETR. ONNX or OpenVINO IR.
- Compiled-model cache (fast restarts), HTTP served while models compile, web UI (stats, test page, config editor), Prometheus metrics.
- In-app training of custom models on your own reviewed frames (YOLO26 / YOLO11 / YOLOv8, RF-DETR, RT-DETRv2, D-FINE) on an NVIDIA GPU or Apple silicon, with a held-out benchmark ([docs/training/](docs/training/README.md)).
- Footage import (videos, Blue Iris clip and alert folders, a video URL with a licence confirmation, pinned MEVA clips) with scene-change, dHash and SigLIP 2 k-center frame selection, and auto-labelling for review (MM-Grounding-DINO + RF-DETR L fused, checked by Qwen3-VL and SigLIP 2; self-training re-label with a trained model). SAM 3 is an opt-in alternative to MM-Grounding-DINO: its weights are gated on Hugging Face, so the Auto-label tab walks you through requesting access and `blue-onyx-prism hf-login`. Night and IR frames are also labelled on an enhanced copy, and MegaDetector v6 (opt-in, AGPL-3.0 weights) adds a camera-trap detector whose animals SigLIP 2 names ([Night and IR frames](docs/training/autolabel.md#night-and-ir-frames)). Auto-labelling can be rerun on a chosen subset (for example reviewed frames with overlapping boxes) with a preview first; reviewed boxes are never changed ([SAM 3](docs/training/autolabel.md#sam-3-as-the-open-vocabulary-labeler)).
- Runs as a Windows service, systemd unit, launchd daemon or Docker container.

## Supported platforms

Platforms, runtimes and GPUs: see [Supported platforms](docs/guides/devices.md#supported-platforms).

## Hardware and device selection

How the device is chosen, and every device spec: see [Hardware and device selection](docs/guides/devices.md#hardware-and-device-selection).

## First run

What the first start downloads, and offline installs: see [First run](docs/guides/install.md#first-run).

## Install with an installer

The installers for Windows, Linux and macOS: see [Install with an installer](docs/guides/install.md#install-with-an-installer).

### Uninstalling keeps your data

What uninstalling removes and keeps: see [Uninstalling keeps your data](docs/guides/install.md#uninstalling-keeps-your-data).

### Upgrading from 0.2.0 or earlier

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
uninstall deletes it), then uninstall the old version (*Settings*, *Apps*), then run the installer. It makes a new `C:\ProgramData\BlueOnyxPrism` and the service starts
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

The tray / menu bar icon and the installers' checksums: [Install with an installer](docs/guides/install.md#install-with-an-installer).

## Quick start

Running from a release archive: see [Quick start (archive)](docs/guides/install.md#quick-start-archive).

## Configuration

Every setting of the config file, with its default, its values and when a change applies, is in the [configuration reference](docs/reference/config.md).

## Blue Iris setup

Connecting Blue Iris: see [Blue Iris setup](docs/guides/install.md#blue-iris-setup).

## Developer setup

### Prerequisites

| | Windows | Linux (x86_64 / aarch64) | macOS (Apple silicon) |
|---|---|---|---|
| Rust | `winget install Rustlang.Rustup` (stable, MSVC) | `curl https://sh.rustup.rs -sSf \| sh` | `curl https://sh.rustup.rs -sSf \| sh` |
| C/C++ toolchain | Visual Studio 2022 Build Tools with the "Desktop development with C++" workload (`winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --quiet --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"`) | `sudo apt install build-essential pkg-config` | `xcode-select --install` |
| Intel GPU (optional) | Intel graphics driver (OpenCL comes with it) | `sudo apt install intel-opencl-icd` and access to `/dev/dri` (`render` group) | not available (CPU only) |
| Python 3.10-3.12 (only for exporting models by hand; the Config page export brings its own) | `winget install astral-sh.uv` then `uv venv --python 3.11 .venv` | `uv venv --python 3.11 .venv` or `python3 -m venv .venv` | same |

The pinned Rust channel is in `rust-toolchain.toml`; `rustup` picks it up automatically. No `build.rs`,
no system OpenVINO install is needed to build: the `openvino` crate loads the runtime at run time.

### Build and run

```sh
git clone https://github.com/patrickgods1/blue-onyx-prism.git
cd blue-onyx-prism
cargo build --release

# 1. Fetch the OpenVINO runtime (~100 MB) into ./target/release/openvino (next to the exe).
cargo run --release -- setup-openvino
# 1b. Optional, for NVIDIA / DirectML / CoreML: ONNX Runtime into ./target/release/onnxruntime.
cargo run --release -- setup-onnxruntime        # --flavor auto|cpu|cuda|directml
cargo run --release -- list-devices             # what can run here and what `auto` picks

# 2. Get a model. Either download a ready-made ONNX model from Hugging Face ...
cargo run --release -- download-models --name IPcam-general
# ... or export a model (YOLO26, YOLO11, DEIMv2, ...) to OpenVINO IR by hand (needs the Python env, see below).

# 3. Run the server (CPU) and test it.
cargo run --release -- --model models/IPcam-general.onnx --family yolo5 --force-cpu
curl -F image=@test.jpg -F min_confidence=0.4 http://127.0.0.1:32168/v1/vision/detection
```

Drop `--force-cpu` to let `--device auto` (the default) pick the best device, e.g. the Intel GPU. The first GPU start compiles the
model (20-60 s on an iGPU); later starts load from `cache/`.

Development loop:

```sh
cargo test                                  # unit + synthetic post-processing tests, no OpenVINO needed
cargo build --no-default-features           # OpenVINO-only build without ONNX Runtime
cargo clippy --all-targets -- -D warnings
cargo fmt --all
```

### Exporting models

Exporting models on demand or by hand: see [Exporting models](docs/guides/models.md#exporting-models).

### Converting ONNX models to OpenVINO IR

Converting ONNX models to OpenVINO IR: see [Converting ONNX models to OpenVINO IR](docs/guides/models.md#converting-onnx-models-to-openvino-ir).

### Repository layout

- `src/` Rust crate (see CLAUDE.md for the module map)
- `scripts/` service install and uninstall scripts (Windows PowerShell, systemd, launchd), the model export script, and the training and auto-label scripts for running by hand (the service runs copies embedded in the binary)
- `deploy/` systemd unit, launchd plist, docker-compose and the container entrypoint; `Dockerfile` at the root
- `docs/PLAN.md` implementation plan and phase checklist
- `.github/workflows/ci.yml` build, lint, test and a CPU smoke test on Windows, Linux and macOS; `release.yml` builds the per-OS archives, attests their provenance and creates a draft release; `check-urls.yml` checks the pinned download URLs weekly and opens an issue when one fails
- `.claude/` Claude Code project configuration (agent definitions)

## Multiple models

Serving several models: see [Multiple models](docs/guides/models.md#multiple-models).

### Per-model devices and benchmarking

Per-model devices and the benchmark: see [docs/guides/benchmark.md](docs/guides/benchmark.md).

## Web UI

The web pages: see [docs/guides/web-ui.md](docs/guides/web-ui.md).

#### Disk use: the Storage card

The Storage card: see [Disk use: the Storage card](docs/guides/web-ui.md#disk-use-the-storage-card).

#### Sorting tables

Sorting tables: see [Sorting tables](docs/guides/web-ui.md#sorting-tables).

#### Prometheus metrics

Every metric and its labels: [Prometheus metrics](docs/reference/metrics.md).

### HTTPS

HTTPS and the certificate: see [HTTPS](docs/guides/network-and-accounts.md#https).

### Local network only

Which networks may connect: see [Local network only](docs/guides/network-and-accounts.md#local-network-only).

### Detection clients

Who may call the detection API: see [Detection clients](docs/guides/network-and-accounts.md#detection-clients).

### Accounts

Accounts: see [Accounts](docs/guides/network-and-accounts.md#accounts).

### Signing in

Signing in, sessions and tokens: see [Signing in](docs/guides/network-and-accounts.md#signing-in).

#### Library folders: config file or command line only

Library folders: see [Library folders: config file or command line only](docs/guides/network-and-accounts.md#library-folders-config-file-or-command-line-only).

#### Commands run as administrator or root

Commands run as administrator or root: see [Commands run as administrator or root](docs/guides/network-and-accounts.md#commands-run-as-administrator-or-root).

### Using it from a phone

Using it from a phone: see [Using it from a phone](docs/guides/network-and-accounts.md#using-it-from-a-phone).

## Running as a service

Running as a service on Windows, Linux, macOS and Docker: see [Running as a service](docs/guides/install.md#running-as-a-service).

## HTTP API

Every route, with its fields and answers: [HTTP API reference](docs/reference/http-api.md).

## Benchmark

The standalone benchmark program: see [The blue-onyx-prism-benchmark program](docs/guides/benchmark.md#the-blue-onyx-prism-benchmark-program).

## Training

```sh
blue-onyx-prism train capability                      # can this machine train, and what fits
blue-onyx-prism train estimate --model rfdetr-small --images 2000 --epochs 100
blue-onyx-prism train classes --dataset <review export> --scene night+ir              # classes, boxes per scene
blue-onyx-prism train prepare --dataset <review export> --scene night+ir --out prep   # dataset only
blue-onyx-prism train prepare --dataset <review export> --balance class,scene --dry-run   # the plan and the balance report, nothing written
blue-onyx-prism train run --model yolo26n --model rfdetr-nano --dataset <review export> \
    --scene night+ir --night-aug --allow-large                  # epochs / --patience: the family's recommendation
blue-onyx-prism train run --model yolo26s --dataset <review export> \
    --scene day --scene night+ir --scene all --excluded drop-frame   # one run per scene, compared on the same held-out frames
blue-onyx-prism train run --model yolo26s --dataset <review export> \
    --balance class,scene --balance-strength 0.5 --balance-max-repeat 4 --balance-cap 3   # repeat frames of rare groups; the cap drops frames of dominant ones
blue-onyx-prism train import --path D:\BlueIris\Clips --confirm-license --allow-large   # frames into the dataset
blue-onyx-prism train import --dataset meva-sample                                    # pinned MEVA clips (CC BY 4.0)
blue-onyx-prism train autolabel --frames "import=any,limit=200" --allow-large         # pending auto boxes for review
blue-onyx-prism train autolabel --with-model night-yolo26n-20261023-1200              # self-training re-label
blue-onyx-prism train autolabel --with-model night-yolo26n-20261023-1200 --missing-only   # real objects with no box on reviewed frames
blue-onyx-prism train list
blue-onyx-prism train retry-export <run>   # a failed run: make the model from its best checkpoint, without training again
blue-onyx-prism train remove-env
```

Fine-tunes a model on the frames reviewed on the Review tab (export them in YOLO format on the Dataset tab), exports a
static ONNX (checked against PyTorch with ONNX Runtime), installs `models/<name>.onnx` + `.yaml` +
`<name>.provenance.json`, adds it to the config (disabled until you enable it or use it) and benchmarks
it on the held-out frames. The pinned training environment (PyTorch CUDA 12.6 / 13.0 or macOS, the
trainers; about 3 GB with CUDA) is set up under `<data root>/tools/train-env` on the first run. Families,
licences, the dataset layout and the MPS results: [Training runs](docs/training/train.md). A run stops
once the validation mAP has not improved for `--patience` epochs (`--epochs` is a cap; both default to
the family's recommendation) and keeps its best checkpoint; Finish now on the page, or the file
`<run dir>/work/stop-request`, ends it early. `--scene night` is night frames only and `--scene ir` IR
only (`night+ir` = both); several `--scene` values queue one run each and print an AP-per-scene
comparison on the same held-out frames. `--balance class,scene,camera,camera-day` (comma-separated and/or
repeated; `off`) repeats the existing frames of rare groups so they count more (`--balance-strength` 0..1,
default 0.5 = square root; `--balance-max-repeat` 1..10, default 4); `--balance-cap <ratio>` also drops
frames of groups above that many times the median size. Held-out and validation frames are never balanced;
`train prepare --dry-run` prints the before / after report without writing (default: `training.balance`).
`train import`
puts frames of your videos and image folders (or a URL whose licence you confirm, or the pinned MEVA
sample) into the dataset folder and the Review queue; `train autolabel` proposes boxes for them
(pending, triaged `accept` / `review`; nothing is accepted for you); both run on the training queue.
Sites that list unsecured cameras are refused.

## Releasing

Tagging steps and the manual NVIDIA (CUDA/TensorRT), Intel iGPU and YOLO26 checks are in
[docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md). Release binaries carry the commit and build
date (`blue-onyx-prism --version`, `build_info` metric). Each archive ships `LICENSE` and
`THIRD_PARTY_LICENSES.md` (OpenVINO, ONNX Runtime, DirectML, the embedded font and the Rust
crates) and has a `.sha256` file and a build-provenance attestation. Verify a download with:

```sh
sha256sum -c blue-onyx-prism-<version>-linux-x86_64.tar.gz.sha256   # macOS: shasum -a 256 -c ...
gh attestation verify blue-onyx-prism-<version>-linux-x86_64.tar.gz --repo patrickgods1/blue-onyx-prism
```

(Windows: compare `Get-FileHash <zip>` with the `.sha256` file, then the same `gh attestation
verify`.)

## Test client

The load-test client: see [Test client](docs/guides/monitoring.md#test-client).

## Troubleshooting

Troubleshooting: see [docs/guides/troubleshooting.md](docs/guides/troubleshooting.md).

## Privacy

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

For a machine with no internet, set `"auto_download": false` and `"check_updates": false`, prepare
the files elsewhere with `fetch --for-config` and copy them over (see [First run](docs/guides/install.md#first-run)); the
service then makes no outbound connection at all.

## Reporting problems and security issues

Bug reports and feature requests go to the GitHub issue tracker (the templates ask for
`blue-onyx-prism --version`, your OS, the `list-devices` output and the `diagnostics` output).
Security problems: see [SECURITY.md](SECURITY.md). Changes per version: [CHANGELOG.md](CHANGELOG.md).

## License

MIT. Portions derived from [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT, Marcus Asteborg).
See `LICENSE`; third-party code in the archives and binaries is listed with its licenses in
`THIRD_PARTY_LICENSES.md`. Ultralytics YOLO weights and the Ultralytics exporter are AGPL-3.0 and are not
distributed with this project: the on-demand export downloads the official weights from
Ultralytics' GitHub release on your request and exports them on your machine (see above), as it
does for RF-DETR large (Apache-2.0) and DEIMv2 (non-commercial / personal use, see the license note above). The blue-onyx IPcam models and RT-DETRv2 models are downloaded from their own
Hugging Face repositories under their own licenses.

**The default model is AGPL-3.0.** The blue-onyx `IPcam-general` weights (also the other IPcam
models in the catalog) are licensed AGPL-3.0, and a fresh config uses `IPcam-general`. The project
downloads them on your request and does not ship them. That license has conditions for people who
redistribute the model or offer it as a network service to others; for private use on your own
cameras it asks nothing extra. This is a plain summary, not legal advice. To avoid it, choose
an Apache-2.0 model (RF-DETR, RT-DETRv2; the Config page's Resources list shows each model's license) or your own.
