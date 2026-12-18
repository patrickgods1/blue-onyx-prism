# Blue Onyx Prism

Blue Iris / CodeProject.AI compatible object detection service, written in Rust on native
[OpenVINO](https://github.com/openvinotoolkit/openvino) and [ONNX Runtime](https://onnxruntime.ai/).
Runs on Intel integrated and discrete GPUs (OpenVINO), NVIDIA GPUs (CUDA/TensorRT), any DirectX 12 GPU on
Windows (DirectML), Apple silicon (CoreML) and on CPU everywhere (Windows x86_64, Linux x86_64, macOS arm64).
The default device `auto` picks the best option for the detected hardware; see
[Hardware and device selection](#hardware-and-device-selection) and [docs/history/PLAN.md](docs/history/PLAN.md).

Formerly **Blue Onyx OpenVINO**. Existing `blue_onyx_openvino_config*.json` files are renamed to
the new names on first start, and `scripts/install_service.ps1` removes the old
`BlueOnyxOpenVINOService`. Prometheus metrics are now prefixed `blue_onyx_prism_`.

Modeled on [blue-onyx](https://github.com/xnorpx/blue-onyx) (MIT), adding multi-model serving
(`/v1/vision/custom/{model}`), YOLO26 end-to-end models and Intel GPU inference on Windows.

## Features

- Drop-in CodeProject.AI / DeepStack compatible API for Blue Iris (`/v1/vision/detection`, `/v1/vision/custom/{model}`, `/v1/vision/custom/list`).
- Native OpenVINO inference: Intel integrated/discrete GPU on Windows and Linux, CPU everywhere, automatic GPU -> CPU fallback.
- ONNX Runtime as a second runtime (NVIDIA CUDA/TensorRT, DirectML, CoreML, CPU) with `auto` device selection by detected hardware.
- Several models served at once, each with its own worker and metrics; per-model device, threshold, class filter and lazy loading.
- Model families: YOLO26 / YOLOv10 (end-to-end), YOLOv5 (the blue-onyx IPcam models), YOLOv8/9/11/12, RT-DETRv2 and DEIMv2, D-FINE, RF-DETR. ONNX or OpenVINO IR.
- Compiled-model cache (fast restarts), HTTP served while models compile, web UI (stats, test page, config editor), Prometheus metrics.
- In-app training of custom models on your own reviewed frames (YOLO26 / YOLO11 / YOLOv8, RF-DETR, RT-DETRv2, D-FINE) on an NVIDIA GPU or Apple silicon, with a held-out benchmark ([docs/TRAINING.md](docs/TRAINING.md)).
- Footage import (videos, Blue Iris clip and alert folders, a video URL with a licence confirmation, pinned MEVA clips) with scene-change, dHash and SigLIP 2 k-center frame selection, and auto-labelling for review (MM-Grounding-DINO + RF-DETR L fused, checked by Qwen3-VL and SigLIP 2; self-training re-label with a trained model). SAM 3 is an opt-in alternative to MM-Grounding-DINO: its weights are gated on Hugging Face, so the Auto-label tab walks you through requesting access and `blue-onyx-prism hf-login`. Night and IR frames are also labelled on an enhanced copy, and MegaDetector v6 (opt-in, AGPL-3.0 weights) adds a camera-trap detector whose animals SigLIP 2 names ([docs/TRAINING.md](docs/TRAINING.md#night-and-ir-frames)). Auto-labelling can be rerun on a chosen subset (for example reviewed frames with overlapping boxes) with a preview first; reviewed boxes are never changed ([docs/TRAINING.md](docs/TRAINING.md#sam-3-as-the-open-vocabulary-labeler)).
- Runs as a Windows service, systemd unit, launchd daemon or Docker container.

## Supported platforms

| Platform | Inference | Notes |
|---|---|---|
| Windows 11 x86_64 | Intel GPU (iGPU/Arc) + CPU | Primary target (tested); Windows service. Windows 10 22H2 should work but is untested. The Visual C++ runtime DLLs the program needs are shipped next to the executable. |
| Linux x86_64 | Intel GPU (`/dev/dri`) + CPU | Install `intel-opencl-icd`; user in the `render` group. systemd and Docker files provided. |
| macOS arm64 | CPU, CoreML | macOS 14 or later (ONNX Runtime's macOS library needs it). launchd daemon. No OpenVINO GPU plugin exists for Apple silicon; CoreML runs through ONNX Runtime. |

NVIDIA (CUDA/TensorRT) and DirectML devices use ONNX Runtime; see the matrix below.

## Hardware and device selection

`"device": "auto"` (the default) chooses per model, tries the next candidate if compile or warm-up
fails, and always ends on the CPU. Ranking: discrete GPUs first (larger VRAM first), each with its
runtimes in order: NVIDIA `ort:cuda`, `ort:tensorrt`, then `ort:directml` (Windows); Intel Arc
`openvino:gpu.N`, then `ort:directml`; AMD/other `ort:directml` (Windows). Then integrated GPUs (Intel
via OpenVINO; DirectML on Windows for the others), Apple silicon (CoreML), and the CPU (`openvino:cpu`,
else `ort:cpu`). An NVIDIA GPU the ONNX Runtime CUDA build has no kernels for skips CUDA: the 1.32.0 CUDA 12
build covers compute capability 6.1 (GTX 10-series), 7.5, 8.6, 8.9 and 12.0 on Windows, and 6.0 through
12.0 (10.0 excepted) on Linux; `list-devices` and the device dropdown show the reason, and an installed
older build that lacks the kernels is offered as an update. TensorRT 10 needs 7.5+ (Turing or newer), and
a driver that cannot run CUDA 12 (older than R525) skips both. Such a card starts at DirectML on Windows.
A GPU whose driver stopped answering (a stuck inference or warm-up) is not tried again until the stuck
work on it has been freed: the model keeps serving on the next device, and a service or machine restart
recovers the GPU.

When `benchmark.json` (written by `benchmark` next to the config) has results for a model, `auto` orders
that model's devices by measured speed instead: the devices `benchmark` would recommend (ran, agree with
the CPU reference, as accurate as the best) fastest first, then the remaining options in the ranking
above, CPU last. Results for a device that is gone or cannot run now are ignored; the file is read when
the models are (re)loaded. `list-devices` marks such a model's order "(benchmark order)".

| OS | GPU | `auto` picks | Setup | Notes |
|---|---|---|---|---|
| Windows | Intel iGPU/Arc | `openvino:gpu` | `setup-openvino` | Primary target. `ort:directml` is selectable. |
| Windows | NVIDIA | `ort:cuda` | `setup-onnxruntime --flavor cuda` | CUDA 12.8 and cuDNN 9.10 come from `nvidia-cuda-libs` (1.9 GB, `allow_large_downloads`) or your own install. Without them, or with the DirectML flavor loaded, `auto` is `ort:directml`, ahead of an Intel iGPU. GTX 10-series (Pascal, 6.1) cards run CUDA with the pinned 1.32 build; TensorRT needs Turing or newer. |
| Windows | AMD / other DX12 | `ort:directml` | `setup-onnxruntime --flavor directml` | |
| Linux | Intel | `openvino:gpu` | `setup-openvino` | `intel-opencl-icd`, `render` group. |
| Linux | NVIDIA | `ort:cuda` | `setup-onnxruntime --flavor cuda` | CUDA 12.8 + cuDNN 9.10 from `nvidia-cuda-libs` or your own install; Pascal (6.0) and newer. |
| Linux | AMD | `openvino:cpu` | `setup-openvino` | No ROCm/MIGraphX in the stock ONNX Runtime packages: CPU. |
| macOS arm64 | Apple GPU | `ort:coreml` | `setup-onnxruntime` | RT-DETRv2 runs on CoreML (~1.6-1.9x `openvino:cpu` on an M1) because its batch dimension is pinned to 1; an RT-DETR export with an unnamed dynamic dimension is refused there (MPSGraph would abort) and uses the CPU. YOLO26 needs the `.onnx` export. |
| any | none | `openvino:cpu` | `setup-openvino` | `ort:cpu` if OpenVINO is missing. OpenVINO 2026's CPU plugin needs AVX2; on an older CPU use `ort:cpu`. |

TensorRT (`ort:tensorrt`, first engine build takes minutes) follows CUDA in `auto` only when its
libraries load, so it is tried only if CUDA fails. The NPU (`openvino:npu`) can be selected but is never
chosen by `auto`. ONNX Runtime needs `.onnx` models; an IR `.xml` model uses a
sibling `<stem>.onnx` if present, otherwise its ONNX Runtime options are skipped.

Device specs: `auto`, `openvino:gpu[.N]`, `openvino:cpu`, `openvino:npu`, `ort:cuda[:N]`,
`ort:tensorrt[:N]`, `ort:directml[:N]`, `ort:coreml`, `ort:cpu`. The old `GPU`, `GPU.N` and `CPU` still
work and mean `openvino:*`. Set it globally (`device`), per model (`models[].device`) or with `--device <spec>`.

```sh
blue-onyx-prism list-devices         # detected GPUs, runnable options with reasons, and the auto pick
curl --cacert cert.pem -H "Authorization: Bearer $(blue-onyx-prism admin-token)" \
  https://localhost:32169/v1/devices     # the same as JSON (API token over HTTPS, see Signing in)
```

The Config page has a device dropdown ("Auto - currently: ...", then the runnable options; options that
cannot run are greyed out with the reason).

Measured on an Apple M1 (`inferenceMs`):

| Model | `openvino:cpu` | `ort:cpu` | `ort:coreml` |
|---|---|---|---|
| IPcam-general | 37 | 69 | 17 (104 without the rewrite) |
| rt-detrv2-s | 101 | 235 | not run (excluded) |

CoreML graph rewrite: the CoreML execution provider of ONNX Runtime 1.24 has no HardSigmoid/HardSwish
and takes `Split` only from opset 13, so the YOLOv5 models (IPcam-*, delivery, package, ipcam-bird)
used to fall apart into ~50 CoreML pieces with CPU hops between them and ran slower than the CPU. On
`ort:coreml` the service therefore loads a rewritten copy with exact equivalents
(`HardSigmoid` -> `Mul`/`Add`/`Clip`, `HardSwish` -> the same times `x`, `Split` -> `Slice`s): one
CoreML partition, ~6x faster, outputs bit-identical on the CPU. The copy is written once to
`cache/coreml/<model>-<sha256 prefix>-v<N>.onnx` (the original file is never touched, and the model is
still reported under its own path); models with external data are left alone. Set the environment
variable `BOP_COREML_REWRITE=0` to load the original instead.

## First run

A fresh install can be just the binary and a config that names a model. On start the service works
out what the config and the hardware need, downloads only what is missing in the background, and
serves HTTP right away (models answer `Model initializing` with the download progress, e.g.
`downloading OpenVINO runtime 42% (18/44 MB)`, until they are ready):

```json
{ "device": "auto", "models": [ { "path": "models/IPcam-general.onnx" } ] }
```

- **What gets downloaded:** the model files (if the name matches the catalog, `list-models`), the
  runtime of the best device for this machine (`auto`: CUDA on NVIDIA, OpenVINO GPU on Intel,
  DirectML on other Windows GPUs, CoreML on Apple silicon, else CPU) and the runtime of its CPU
  fallback. On a Mac that is the model (29 MB), ONNX Runtime CoreML (31 MB) and OpenVINO (44 MB).
- **When:** models load on a CPU option as soon as one is installed, then the server restarts its
  registry (in the same process, a few seconds) to switch to the better runtime when that arrives.
  A second ONNX Runtime flavor (a process can load only one) is downloaded next to the first and
  used after the process restarts.
- **Where:** next to the executable (`openvino/`, `onnxruntime/<flavor>/` with `active.txt` naming
  the active flavor, `onnxruntime/cuda-libs/`, `models/`), or under `download_dir`. Every file is
  pinned by URL, size and SHA-256 in the binary (`src/resources/catalog/`), downloads resume after
  an interruption, and only whitelisted files are extracted. Downloaded libraries (OpenVINO, ONNX
  Runtime, DirectML, the NVIDIA CUDA libraries) are SHA-256 pinned and loaded into the service's
  process, so they run with its rights; no downloaded program is run except by a model export you
  start (see [Exporting models](#exporting-models)).

| Setting | Default | Meaning |
|---|---|---|
| `auto_download` | `true` | Download what the config needs at startup. `false` (air-gapped, Docker): only report it; affected models are `Failed` with the command to run |
| `allow_large_downloads` | `false` | Allow downloads over 500 MB, in practice the NVIDIA CUDA libraries |
| `download_dir` | `null` | Root for runtimes and relative model paths (default: the executable's directory). Config file only: see [Library folders](#library-folders-config-file-or-command-line-only) |

Commands (the same code the service uses):

```sh
blue-onyx-prism list-resources          # what is installed, needed by the config, or available, with sizes
blue-onyx-prism fetch --for-config      # download everything the config needs now (default without flags)
blue-onyx-prism fetch --resource model:ipcam-bird --resource onnxruntime-cpu
blue-onyx-prism fetch --all-for-platform  # everything for this OS/arch (large ones need --allow-large)
```

- **Offline / air-gapped:** set `"auto_download": false`, run `fetch --for-config` on a machine with
  network (same OS/arch and config), then copy the whole directory. `list-resources` on the target
  shows anything still missing.
- **Web UI:** the Config page has a *Resources* card, grouped into Runtimes, GPU libraries, Models
  by family (YOLOv5, RT-DETRv2, D-FINE, RF-DETR) and *Local models (not in config)* (`.onnx` / `.xml`
  files in `models_dir` that no config entry uses, e.g. exports made by hand), with state, size,
  Download / Remove, a live progress bar and *Add to config*. `GET /v1/resources` returns the same as
  JSON (each row has a `group`; local files are in `localModels`).
  Device options that need a download show "will download ... (size)" in the Device dropdown;
  choosing one and saving starts the download and switches when it is installed.
- **Versions:** the `cpu`, `directml` and `coreml` flavors are ONNX Runtime 1.24.4, the last release
  Microsoft publishes with the DirectML provider (the 1.25+ Windows packages have none; DirectML itself is
  in sustained engineering). The `cuda` flavor is 1.32.0 (the CUDA 12 build of `Microsoft.ML.OnnxRuntime.Gpu.*`), whose Windows build
  has Pascal kernels again. A process loads one flavor, so the versions need not match; an installed
  flavor older than the catalog's shows *update to ...* on the Resources card and `list-resources`.
- **Sources:** all flavors are Microsoft's signed NuGet packages. `cpu` and `coreml` come from
  `Microsoft.ML.OnnxRuntime` on nuget.org (125 MB, because it holds every platform's build; only
  this platform's libraries are kept), `directml` from `Microsoft.ML.OnnxRuntime.DirectML` +
  `Microsoft.AI.DirectML`. `cuda` comes from `Microsoft.ML.OnnxRuntime.Gpu.Windows` /
  `.Gpu.Linux` on Microsoft's `onnxruntime-cuda-12` feed (`aiinfra.pkgs.visualstudio.com`, in the
  PublicPackages project whose feeds [onnxruntime.ai](https://onnxruntime.ai/docs/install/) links; 291 MB on Windows, 446 MB on Linux),
  because nuget.org only carries the CUDA 13 build, which drops GTX 10-series cards. These used to
  be GitHub release archives (github.com/microsoft/onnxruntime has answered 404 since 2026-11-18).
  An install of the same version made from those archives stays installed: nothing is downloaded
  again.
- **NVIDIA CUDA libraries (opt-in):** `ort:cuda` needs CUDA 12.8 and cuDNN 9. If they are not
  installed, the `nvidia-cuda-libs` resource (about 1.9 GB on Windows, 1.7 GB on Linux: cudart,
  cuBLAS, cuDNN 9.10 (the last with kernels for GTX 10-series cards), cuFFT, cuRAND, nvJitLink, NVRTC
  from NVIDIA's PyPI wheels) provides them. It is
  only downloaded with `allow_large_downloads`, `fetch --allow-large` or
  `fetch --resource nvidia-cuda-libs`, and the libraries are covered by the
  [NVIDIA Software License Agreement](https://docs.nvidia.com/cuda/eula/) (CUDA, cuDNN
  redistributables). TensorRT is never downloaded.
- **Exported models**: Ultralytics YOLOv8/v9/v10/11/12/26 (AGPL-3.0, cannot be redistributed),
  RF-DETR large (current 704 px release) and DEIMv2 are only published as PyTorch weights, so the
  service exports them to ONNX on request (Config page, *Models · exported on this machine*, or
  `fetch --resource model:yolo11s --allow-large`; see [Exporting models](#exporting-models)). A
  config entry pointing at such a file that is not exported yet (or is outdated, like the earlier
  `rfdetr-large` download) shows "needs export"; nothing is exported automatically.

## Install with an installer

Each [release](https://github.com/patrickgods1/blue-onyx-prism/releases) also ships native
installers that register the background service. They are small: the service downloads OpenVINO,
ONNX Runtime and the default model on its first start (`auto_download`), so the machine needs
internet access the first time, and the web UI shows the download progress.

| OS | File | Program | Config and data |
|---|---|---|---|
| Windows 10/11 x64 | `blue-onyx-prism-<version>-windows-x86_64.msi` | `C:\Program Files\Blue Onyx Prism` | `C:\ProgramData\BlueOnyxPrism` |
| Debian / Ubuntu 22.04+ | `blue-onyx-prism_<version>-1_amd64.deb` | `/opt/blue-onyx-prism` | `/var/lib/blue-onyx-prism` |
| Fedora / RHEL 9+ | `blue-onyx-prism-<version>-1.x86_64.rpm` | `/opt/blue-onyx-prism` | `/var/lib/blue-onyx-prism` |
| macOS 14+ (Apple silicon) | `blue-onyx-prism-<version>-macos-aarch64.pkg` | `/usr/local/blue-onyx-prism` | `/usr/local/var/blue-onyx-prism` |

After installing, open `https://localhost:32169/` (the browser warns once about the self-signed
certificate: see [HTTPS](#https)) and create the first account with the code `blue-onyx-prism
setup-code --config <the service's config>` prints ([Signing in](#signing-in)); Blue Iris uses
port 32168. The installers are not code-signed yet:

- **Windows:** SmartScreen may show "Windows protected your PC". Click *More info*, then *Run anyway*.
  The MSI installs the `BlueOnyxPrismService` service (runs as its own virtual account
  `NT SERVICE\BlueOnyxPrismService`, starts automatically; versions up to 0.2.x ran it as Local Service, and an
  upgrade switches it),
  firewall rules for TCP 32168 and 32169 (`msiexec /i <file>.msi PORT=<n> HTTPS_PORT=<n>` for other ports' rules; local subnet
  on Domain and Private networks only, so Blue Iris on another subnet or a PC on a Public network needs
  the manual rule in [packaging/windows/README.md](packaging/windows/README.md)), and a
  Start Menu shortcut to the web UI, and gives the service 75 s to stop at an OS shutdown (its
  preshutdown timeout; Windows' default is 10 s). Silent install: `msiexec /i <file>.msi /qn /norestart`. Uninstall from
  *Settings > Apps*; it keeps `C:\ProgramData\BlueOnyxPrism` ([what uninstalling keeps](#uninstalling-keeps-your-data)).
  Upgrading to a newer MSI keeps it too.
  The program always goes to `C:\Program Files\Blue Onyx Prism` (setup runs programs from there with
  full rights, so it must be a folder only administrators can change; an `INSTALLFOLDER=` is refused,
  and an older install in a folder you chose moves there on upgrade). Setup makes
  `C:\ProgramData\BlueOnyxPrism` so that only administrators, SYSTEM and the service can change it
  (every user can read the folder and the files directly in it, such as the config the tray reads, but
  nothing below). If that folder already exists and other accounts could have changed it (versions
  0.1.0 and 0.2.0 left it that way), setup stops, changes nothing and keeps the installed version
  running: see [Upgrading from 0.2.0 or earlier](#upgrading-from-020-or-earlier). The reason is in the
  setup log (`msiexec /i <file>.msi /l*v setup.log`, a line starting `Blue Onyx Prism setup stopped:`).
  If you installed the service earlier with `scripts\install_service.ps1`,
  run `scripts\uninstall_service.ps1` first; the MSI refuses to install over it (and the script
  refuses while the MSI is installed). Both use the same data folder and rule, so the data stays. The console
  `blue-onyx-prism.exe` in Program Files still looks for a config next to itself, so pass
  `--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json` to work on the
  service's config (stop the service first).
- **Linux:** `sudo apt install ./blue-onyx-prism_*.deb` or `sudo dnf install ./blue-onyx-prism-*.rpm`.
  The package creates the `blueonyx` user and enables `blue-onyx-prism.service`. `apt remove` and
  `dnf remove` keep the data and the user for a reinstall; `apt purge` removes everything
  ([what uninstalling keeps](#uninstalling-keeps-your-data)).
- **macOS:** macOS blocks the unsigned package on first open. Open *System Settings > Privacy &
  Security*, click *Open Anyway* next to the message about the package, and run it again. To
  uninstall, open *Uninstall Blue Onyx Prism* in *Applications*: choose *Keep My Data* or *Delete
  Everything*, and enter your password. From Terminal:
  `sudo /usr/local/blue-onyx-prism/scripts/uninstall_launchd.sh` keeps the data, and `--purge` also
  deletes it, with the logs and the `_blueonyx` account. macOS may not let the uninstaller app delete
  the hidden `_blueonyx` account; it then offers *Remove in Terminal*, where you enter your password
  once more (the account is harmless if you leave it, and a reinstall reuses it).

### Uninstalling keeps your data

An uninstall removes the program and the service. It keeps the folder in the *Config and data*
column above, and on Linux and macOS the service account too, so a reinstall carries on where you
left. That folder holds the config, the downloaded runtimes and models and, unless you pointed them
elsewhere, your dataset, reviewed labels and training runs, which no download brings back (macOS
keeps `/var/log/blue-onyx-prism` as well). To delete it too, which cannot be undone:

| OS | Delete the data |
|---|---|
| Windows | Uninstall with `msiexec /x <file>.msi REMOVEDATA=1`, using the MSI you installed. After a plain uninstall: `Remove-Item -LiteralPath C:\ProgramData\BlueOnyxPrism -Recurse -Force` in an elevated PowerShell |
| Debian / Ubuntu | `sudo apt purge blue-onyx-prism`, also after `apt remove` |
| Fedora / RHEL | After `dnf remove`, which prints this: `sudo rm -rf /var/lib/blue-onyx-prism && sudo userdel blueonyx` |
| macOS | *Delete Everything* in the uninstaller app, or the script's `--purge`. After keeping the data: `sudo rm -rf /usr/local/var/blue-onyx-prism /var/log/blue-onyx-prism; sudo dscl . -delete /Users/_blueonyx; sudo dscl . -delete /Groups/_blueonyx` |

Version 0.2.0 and older worked the other way round on two of these, and an installed version
uninstalls by its own rules: its MSI deletes the data unless you pass `KEEPDATA=1`, and `dnf remove`
deletes it with no option to keep it. Upgrade to a newer version first, then uninstall that one.
`KEEPDATA=1` is still accepted by newer MSIs, and wins over `REMOVEDATA=1`.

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

**Tray / menu bar icon (Windows and macOS).** The Windows and macOS installers also install a small
icon app that starts at login (Windows: system tray, macOS: menu bar) and shows whether the service is
running. Its menu has *Start*, *Stop* and *Restart* (each asks for administrator rights: UAC on Windows,
your password on macOS), *Open Web UI*, and *Quit Tray*, which only closes the icon and leaves the
service running. To bring it back after quitting, open *Blue Onyx Prism* from the Start Menu (Windows)
or from *Applications* (macOS). Linux has no tray; use `systemctl`.

Every installer has a `.sha256` file and a build attestation (`gh attestation verify <file> --repo
patrickgods1/blue-onyx-prism`). The archives below remain the portable option.

## Quick start

Download the archive for your OS from the [releases page](https://github.com/patrickgods1/blue-onyx-prism/releases)
(`blue-onyx-prism-<version>-<os>-<arch>.zip|tar.gz`, with a `.sha256` file). It already contains the
OpenVINO runtime in `openvino/`, the default ONNX Runtime in `onnxruntime/` (CPU on Linux, CoreML on
macOS, DirectML on Windows), the binaries and the helper scripts. Or build from source (see
[Developer setup](#developer-setup)) and run `blue-onyx-prism setup-openvino`. For NVIDIA, DirectML or
CoreML devices run `blue-onyx-prism setup-onnxruntime` (`--flavor auto|cpu|cuda|directml`, default `auto`;
installs into `onnxruntime/` next to the executable, `--dir` to change). `setup-openvino --dest` and
`setup-onnxruntime --dir` add their files to a folder that already holds other files, file by file, and
never replace that folder or delete what else is in it (the Resources card does not offer to remove it either).

Windows (PowerShell):

```powershell
Expand-Archive blue-onyx-prism-*-windows-x86_64.zip .; cd blue-onyx-prism-*-windows-x86_64
.\blue-onyx-prism.exe download-models --name IPcam-general --add-to-config
.\blue-onyx-prism.exe            # device "auto" (best GPU found); add --force-cpu to use the CPU for this run
```

Linux / macOS:

```sh
tar xzf blue-onyx-prism-*-linux-x86_64.tar.gz && cd blue-onyx-prism-*-linux-x86_64
./blue-onyx-prism download-models --name IPcam-general --add-to-config
./blue-onyx-prism                 # device "auto": CoreML on Apple silicon, Intel GPU or CUDA where present, else CPU
```

Check it: open `https://127.0.0.1:32169/` and create the first account ([Signing in](#signing-in)), or run `./test-blue-onyx-prism` (see [Test client](#test-client)).
`--model <path> --family yolo5|yolo26|yolo8|rtdetr|detr|rfdetr|auto` enables that model (adding it to the config when it is not there yet).
`blue-onyx-prism --help` lists every option; `list-models` shows the downloadable catalog.

**About the default model's license:** `IPcam-general` (the model the commands above download, and the
one a config with no models is seeded with) has AGPL-3.0 weights. In one sentence: you may run and use it
under that license, which carries conditions if you redistribute it or offer it as a network service to others;
read the license text and ask a lawyer if that matters for you, this is not legal advice. Every model
shows its license on the Config page (Resources, under each model's name). To use a
model under another license, pick it from the Resources list (RF-DETR and RT-DETRv2 are Apache-2.0; some
models are non-commercial) or add your own with `add-model`, and remove `IPcam-general` from the Models card.

The first GPU start compiles each model (20-60 s on an iGPU) and stores the result in `cache/`;
later starts take seconds. The HTTP server is up immediately and answers `Model initializing` until
the model is ready.

## Configuration

Every setting of the config file, with its default, its values and when a change applies, is in the [configuration reference](docs/reference/config.md).

## Blue Iris setup

1. Settings -> AI: enable the AI server, choose CodeProject.AI Server, address `127.0.0.1` (or the
   host running this service), port `32168`. (Older versions: the "Use AI server on IP/port" fields.)
   Blue Iris on another machine: add its address to `detection_clients` in this service's config
   file (`"detection_clients": ["this machine", "192.168.1.20"]`); by default only this machine may
   call the detection API ([Detection clients](#detection-clients)).
2. Per camera: Camera settings -> Alerts -> Artificial Intelligence. Leave the custom models field
   empty to use the default object detection (`/v1/vision/detection`, served by `default_model`), or
   enter the configured model names comma separated, e.g. `ipcam-general,yolo26s`
   (each is served via `/v1/vision/custom/<name>`; matching is case-insensitive and ignores a file extension).
3. Click "Trigger now" on the camera (or use the AI test in Blue Iris); the alert shows the label.
4. Check `https://127.0.0.1:32169/stats` (signed in): per-model request counters rise and `dropped` should stay 0.
   If it does not, lower the number of models on the GPU or move one to `"device": "CPU"`.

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

**On demand (no repo or Python needed).** On the Config page, *Resources*, section
*Models · exported on this machine*: click *Export* next to a model. The confirmation names the
download, what runs and the license. Exportable (`model:<name>`):

| Models | Recipe | Family | License |
|---|---|---|---|
| `yolov8{n,s,m,l,x}`, `yolov9{t,s,m,c,e}`, `yolo11{n,s,m,l,x}`, `yolo12{n,s,m,l,x}` | Ultralytics exporter, official `.pt` (assets v8.4.0) | `yolo8` (NMS in the service) | AGPL-3.0 |
| `yolov10{n,s,m,b,l,x}`, `yolo26{n,s,m,l,x}` | same | `yolo26` (end-to-end `[1,300,6]`) | AGPL-3.0 |
| `rfdetr-large` (RF-DETR L, 704x704) | transformers `RfDetrForObjectDetection` + `torch.onnx`, `Roboflow/rf-detr-large` safetensors | `rfdetr` | Apache-2.0 |
| `deimv2-{atto,femto,pico,n,s,m,l,x}` (320 / 416 / 640 px) | official DEIMv2 code (commit `add5bcd`) + `torch.onnx`, `Intellindust/DEIMv2_*_COCO` safetensors | `rtdetr` | Non-commercial / personal use (see below) |
| `mdv6-rtdetr-c` (MegaDetector v6 RT-DETR compact, 640 px; `animal`, `person`, `vehicle`) | RT-DETRv2 modules of the same DEIMv2 code + `torch.onnx`, Microsoft's `MDV6-apa-rtdetr-c.pth` (Zenodo 15398270, 322 MB with training state) | `rtdetr` | Apache-2.0 |
| `mdv6-yolov9-c`, `mdv6-yolov10-c` (MegaDetector v6, 640 px; `animal`, `person`, `vehicle`) | Ultralytics exporter, Microsoft's `.pt` (Zenodo 15398270) | `yolo8` / `yolo26` | AGPL-3.0 |
| `exdark-rfdetr-small`, `exdark-rfdetr-nano` (RF-DETR fine-tuned on ExDark, 512 / 384 px, 12 classes) | transformers `RfDetrForObjectDetection` + `torch.onnx`, `dronefreak/exdark-rfdetr-*` rfdetr checkpoints | `rfdetr` | Non-commercial / personal use (ExDark) |

MegaDetector (camera-trap animal / person / vehicle detector) and the ExDark fine-tunes are night-model
candidates; see [docs/NIGHT_IR.md](docs/NIGHT_IR.md) for what they score on the night sets.
MegaDetector's `vehicle` is its own class, not COCO's `car`.

The first export sets up a private toolchain (about 375 MB download and 1.3 GB on disk on macOS
arm64, up to ~495 MB / 1.7 GB on Linux x86_64): the pinned [uv](https://github.com/astral-sh/uv)
release (SHA-256 checked), Python 3.11 installed by uv, and the hashed package locks in
`scripts/model-export/locks/` (Ultralytics, PyTorch CPU, ONNX, transformers; installed with
`--require-hashes --only-binary :all:`). Then it downloads the model's official weights (SHA-256
pinned; DEIMv2 also the SHA-256 pinned source archive, of which only `engine/**/*.py` and the
training configs `configs/**/*.yml` are extracted), runs the embedded `scripts/export_model.py` offline (Ultralytics and Hugging Face
network access and auto-install off), checks the output against the PyTorch model with ONNX
Runtime, and moves `<name>.onnx` + `.yaml` into `models_dir`. The row shows the stage (1/6 ... 6/6)
and a progress bar, the output goes to the Logs page, and a running export can be cancelled; one
export runs at a time. *and add to config* (checked by default) appends the model to `models` when
it is done (enabled when no other model is; restart to load it). Later exports reuse the toolchain
(only the weights are downloaded; the first export took 60 s on an M1, later ones 3-30 s).

Headless: `blue-onyx-prism fetch --resource model:yolo11s --allow-large` (`--allow-large`, or
`allow_large_downloads`, is only needed while the toolchain is not installed).

Where things live: everything is under `<download_dir or exe dir>/tools/`: `uv/`, `python/`,
`export-env/` (the virtual environment), `export-weights/<name>/`, `export-work/`,
`export-config/` (Ultralytics / Hugging Face settings), `deimv2-src/`. *Remove export toolchain* on
the `tool:uv` row (or deleting `tools/` while nothing runs) frees it; exported models stay. It is
refused while an export, a training or its environment setup runs (in the service or a `fetch` /
`train` command), and leaves the two zero-byte lock files `tools/.model-export.lock` and
`tools/.train.lock`. Removing an exported row
deletes its `.onnx` / `.yaml`. The YOLO26-only toolchain of earlier versions (`yolo26-env/` ...) is
replaced by the first export.

This is the one feature that runs downloaded code (everything else is data loaded by whitelist); it
only runs when you click Export or name the resource on the command line. Export subprocesses run
with a minimal environment: `PATH`, `HOME`, the temp dir, locale, `HTTP(S)_PROXY`/`NO_PROXY` and, if
you set them, `SSL_CERT_FILE`/`SSL_CERT_DIR`; nothing else from the service's environment reaches uv
or Python. Cancelling an export kills every helper process it started. Runtime libraries (OpenVINO,
ONNX Runtime, CUDA) are loaded only from the configured runtime directories (`openvino_dir`,
`onnxruntime_dir`, `<download root>/openvino`, `onnxruntime/<flavor>`, `onnxruntime/cuda-libs`) or
the OS library directories, never from the working directory; anyone who can write those directories
can run code as the service, so keep them writable by the service account and administrators only. Supported where PyTorch
2.14 has CPU wheels: Windows x86_64, Linux x86_64 / aarch64, macOS arm64 (14+).

RF-DETR large and DEIMv2 L/X overflow half precision (NaN or garbage with OpenVINO's f16, the
GPU default and the CPU default on ARM): OpenVINO runs them in f32 (`gpu_precision` still
overrides on GPU), which is slower; prefer the smaller DEIMv2 / RF-DETR models on an iGPU.

DEIMv2 license: **non-commercial / personal use only.** The DEIMv2 repository moved from
Apache-2.0 to the non-commercial DEIMv2 License (2026-08-24), which also covers the model weights.
The export pins the last Apache-2.0 source commit (`add5bcd`) and weights published in 2025-10, but
treat DEIMv2 as personal use (e.g. your own cameras); commercial use needs a license from
Intellindust. The DINOv3-based variants (`deimv2-s/m/l/x`) also carry Meta's DINOv3 License for
the backbone.

**By hand** (also makes OpenVINO IR):

```sh
uv venv --python 3.11 .venv
# The service's lock, every package checked against its SHA-256 (Linux and Windows; on macOS arm64
# use scripts/model-export/locks/macos-arm64.txt and drop --torch-backend cpu):
uv pip install --require-hashes --no-deps --only-binary :all: --torch-backend cpu -r scripts/model-export/locks/torch-cpu-index.txt
uv pip install openvino==2026.5.0                         # the OpenVINO IR step (not in the lock; --no-openvino skips it)
.venv/bin/python scripts/export_model.py --name yolo26n yolo26s   # Linux / macOS (Windows: .venv/Scripts/python.exe)
.venv/bin/python scripts/export_model.py --name deimv2-n --weights <dir with model.safetensors + config.json> --source <DEIMv2 checkout>
```

This writes `<name>.{xml,bin,onnx,yaml}` and prints the `"models"` snippet for the config file
(`--help` lists the recipes and options). The output directory is `--out-dir` (default
`target/release/models` when it exists, i.e. next to the release exe, else `models/`); point it at
the `models` directory next to the exe you run (the Config page names it). The files then appear
under *Local models (not in config)* with an *Add to config* button (the `.onnx` is preferred: it
also runs on ONNX Runtime, incl. CoreML). Weights are never committed (YOLO weights are AGPL-3.0);
`models/`, `cache/` and `openvino/` are git-ignored.

A model anywhere on the machine (e.g. a fine-tuned RF-DETR `inference_model.onnx`) can be added by
path: the Config page's *Add a model by path* form, `POST /v1/models/add` (form fields `path`,
`name`, `family`, `classes`) or `blue-onyx-prism add-model --path <file|dir> [--name n]
[--family rfdetr] [--classes c.yaml]`. `path` is a `.onnx` / `.xml` file or a directory holding
exactly one model (a Hugging Face `onnx/` subfolder is searched too); a `<model>.yaml`, or a lone
`classes.yaml` / `data.yaml` / `names.yaml` beside it, supplies the class names. Fine-tuned RF-DETR
needs `--family rfdetr` (`auto` treats DETR ports as D-FINE). Duplicate names or files are refused.

### Converting ONNX models to OpenVINO IR

ONNX models (the YOLOv5 ipcam and RT-DETRv2 catalogs) load directly. If one fails on the ONNX
frontend, or to ship FP16 weights, convert it with the same venv:

```sh
.venv/bin/python scripts/convert_onnx_to_ir.py models/rt-detrv2-s.onnx   # -> models/rt-detrv2-s.{xml,bin}
```

To change the pinned export packages, edit `scripts/requirements-model-export.txt` and regenerate
the locks with `scripts/model-export/gen_locks.sh <path to the pinned uv>`.

### Repository layout

- `src/` Rust crate (see CLAUDE.md for the module map)
- `scripts/` service install and uninstall scripts (Windows PowerShell, systemd, launchd), the model export script, and the training and auto-label scripts for running by hand (the service runs copies embedded in the binary)
- `deploy/` systemd unit, launchd plist, docker-compose and the container entrypoint; `Dockerfile` at the root
- `docs/PLAN.md` implementation plan and phase checklist
- `.github/workflows/ci.yml` build, lint, test and a CPU smoke test on Windows, Linux and macOS; `release.yml` builds the per-OS archives, attests their provenance and creates a draft release; `check-urls.yml` checks the pinned download URLs weekly and opens an issue when one fails
- `.claude/` Claude Code project configuration (agent definitions)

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

Every per-model key, with its default and when a change applies, is in [Model entries](docs/reference/config.md#model-entries).

- Names: `name`, else the file stem. Matching is case-insensitive and a `.onnx`/`.xml` suffix is ignored,
  so `/v1/vision/custom/IPcam-General.onnx` reaches `IPcam-general`.
- Only models with `enabled: true` (the default) are compiled and served. Pick them on the Config
  page: the **Models** card has a *Load* checkbox and a *Default* radio per model; **Save models**
  applies the selection at once (only the models that changed are loaded or stopped). Disabled
  models stay listed so switching is a click.
- `default_model` (or `--default-model <name>`) serves `/v1/vision/detection`; default is the first
  enabled entry (also used when `default_model` names a disabled model).
- `GET`/`POST /v1/vision/custom/list` returns the loaded (enabled) model names.
- An unknown model name returns HTTP 200 with `success: false` and an error message.
- Per-model overrides: `device`, `confidence_threshold`, `object_filter`, `lazy`, `gpu_precision`
  and `inflight` (table above).
- `blue-onyx-prism download-models --name IPcam-general --add-to-config` downloads and appends the
  model (family and classes file filled in) to the config, skipping names or paths already present.
  Paths under the data root (`download_dir`, default the exe dir) are written relative to it, as the
  service reads them.
  New entries are added disabled when the config already has an enabled model (otherwise the first
  one is enabled), so `download-models --all --add-to-config` does not load every model.
- `--model <path>` always enables that model: an entry whose path resolves to the same file is
  enabled, otherwise the model is appended as a new enabled entry; other entries are left as they are.

Each model gets its own worker thread and compiled copy in memory. Expect a few hundred MB per model
on the iGPU (shared system RAM); use `lazy` for rarely used models and `device: "CPU"` to keep the GPU
free for the primary model.

### Per-model devices and benchmarking

Every model can run on its own device: `"device"` in a model entry (any spec of `list-devices`:
`openvino:cpu`, `openvino:gpu.1`, `ort:coreml`, `ort:cuda`, ...) overrides the global `device`, so
OpenVINO and ONNX Runtime models are served side by side (one ONNX Runtime flavor per process).
*Force CPU* overrides every per-model device. On the Config page the Models card has a **Device**
select per model ("Global (...)" = follow the global device), shows the execution provider in use
and links the latest benchmark recommendation.

Which device suits a model differs per model and machine (on an M1, IPcam-general runs fastest on
`openvino:cpu`, D-FINE on `ort:coreml`). The benchmark measures it: each model on each runnable device
over a set of images, graded for accuracy and speed, with a detection check against the CPU when
the run includes a CPU device:

```sh
blue-onyx-prism benchmark --all-devices                     # config models x runnable devices x configured datasets
blue-onyx-prism benchmark --all-devices --apply             # ...and write each model's recommended device
blue-onyx-prism benchmark --all-devices --report report.html  # standalone HTML (or .md) report
blue-onyx-prism benchmark --list-datasets
```

A sweep over two or more GPU devices is refused unless you add `--confirm-gpus`. Each runtime of a card counts (`openvino:gpu` and `ort:directml` on the same UHD 630 are two), because the spec does not say which share a card. Such a sweep hung a GTX 1070 Ti + UHD 630 machine twice. The web UI asks the same question before it starts. `--apply`, `--apply-threshold`, `--threshold-search` and `--report` sweep every device.

Or open **Benchmark** in the web UI: choose datasets, models, devices and settings, **Start**
(runs in the background, one run at a time, cancelable, live progress and ETA), then **Use <device>**
per row or **Apply recommended devices to all models** (offers a restart). Benchmarking while serving
competes for the CPU/GPU with live requests (each device result records them, see *What is timed*).
Results go to `benchmark.json` next to the config file;
the CLI and the UI read and write the same file (it stays there: `auto` device ordering reads it).
**Advanced > Save report** writes the same standalone HTML report as `--report` into a folder you choose
(Browse...) as `benchmark-report-<YYYYMMDD-HHMMSS>.html` (wall time in `timezone`); a folder added as a dataset must also be browsable or picked.

- **Your cameras** (`cameras`, first in `benchmark.datasets` and on the Run tab): the frames you
  reviewed on the Train tab (the folder under review: `collect.review_dir`, default `collect.dir`),
  read where they are, so models are compared and tuned on the exact uploads Blue Iris sends. The
  selection is the Review export's, in memory (nothing is exported or written, no lock is taken):
  reviewed frames only (reopened and skipped frames are out, a frame with a label outside
  `collect.classes` or a pending box is left out with a warning), unsure boxes, boxes rejected as too
  small and boxes under `collect.size_floor` are ignore regions, frames confirmed empty count as empty
  (`hard-negative` tag), every split (`split:train` and `split:val`, from the default split and
  `heldout-days.json`, read only), tagged `<scene>`, `camera:<c>`, `date:<d>`, `bucket:<b>`; each frame
  carries its camera day as its group (`group` in `benchmark.json` and `benchmark-preds.json`). The
  Run tab shows its frames, cameras, camera days, frame sizes and day / night / IR counts; it cannot
  be ticked while the folder is missing or holds no reviewed frame, and a run skips it with a note
  then (never fails). Under 4 camera days or 50 labelled objects a run warns that its figures are low
  confidence. **Trained models leave out what they saw**: a model with a training record
  (`<model>.provenance.json`) runs without the frames its run trained or validated on
  (`train.txt`, `valid.txt`, and the run's record of image sources), recorded per model as
  `left_out` (`frames`, `trained`, `validated`, or `unknown` with why when its lists do not read:
  then it is scored on every frame and never shown as best). Compare scores every listed model on the
  frames none of them saw and says how many were left out (`framesLeftOut`, `leftOutBy` of
  `GET /v1/benchmark/compare`); models without a record see every frame. **Labels snapshot**: a run stores the labels it
  scored against in `benchmark-gt.json` beside `benchmark.json` (per frame: its name, identity, size,
  boxes and the label file's revision; `benchmark.json` keeps the frames without their boxes), and
  everything that re-scores the saved results (Compare, the confidence search, a regrade, the
  threshold advice) reads it, so results stay put while you keep reviewing. `GET /v1/benchmark`
  reports `labelsChanged` (`frames`, `changed`, `left`, `joined`, `unknown`: frames whose labels
  changed, that left the reviewed set, that were reviewed since, or that the walk could not read
  this time; counted in the background, never during a poll; `stale: true` with a `message` when
  the snapshot is not the one the results were saved with, e.g. after an interrupted save), and
  **Re-score** (`POST /v1/benchmark/rescore`, CLI `benchmark --rescore`) scores the stored
  predictions against the current labels without inference and replaces the snapshot; frames
  reviewed since the run need a run, and frames that could not be read keep their labels and
  figures (listed in `unknown`). A Re-score after the folder under review or `collect.classes`
  changed is refused (409: run the benchmark again). A later run of fewer frames keeps the frames
  the earlier runs still score. The drill-down serves only frames of the snapshot.
  `benchmark --dataset cameras --config <file>` runs it from the command line.
- **Datasets** (`benchmark.datasets`, CLI `--dataset`): the built-in, pinned and SHA-256-checked sets
  `coco-cctv` (COCO val2017 CCTV-relevant subset, 180 images), `bmd45-cctv` (real 1080p CCTV,
  vehicles, 44 images) and `exdark-night` (low light, 160 images), downloaded on demand to
  `<data root>/bench/<id>/` (resource `bench:<id>`, also on the Config page's Resources card);
  `sample` (the embedded test image, offline); and folders (`dir:<path>` or
  `{"dir": "...", "gt": "...", "name": "..."}`, CLI `--images <dir> [--gt <file|dir>]`) with optional
  ground truth as COCO instances JSON or YOLO txt labels and tags in `manifest.json` (a YOLO label
  file that cannot be read, e.g. UTF-16 or no permission, skips that folder with a warning naming the
  file; a UTF-8 byte-order mark is fine; a YOLO label file with no .jpg/.jpeg/.png of the same name gives a warning naming it). Without ground
  truth a dataset is scored against a reference model (the most accurate installed one, or
  `benchmark.reference_model`); such scores are marked *relative*, and the reference model, its As
  served result and its `--variants` results are never scored on it (they would grade their own
  detections). A results, history or predictions file, or the Your cameras labels snapshot `benchmark-gt.json`, that cannot be read is never saved over; a
  damaged one is moved aside as `<name>.bad-<time>`, and a file with entries this version cannot read
  is copied aside the same way before a save drops them.
- **What is timed**: each model runs as it serves. It is compiled with its worker's settings on that
  device (the hardware profile's performance hint, in-flight requests and ONNX Runtime sessions with
  the config's `performance_hint`, `inflight` and `ort_sessions`; OpenVINO's hint is part of its cache
  key, so this is also the compiled model the service then loads), recorded per device as `tuning`.
  Its predictions use the confidence it serves on that device (its profile in `device_thresholds`,
  else its own `confidence_threshold`, else the global one), recorded as `served_threshold` and
  `served_threshold_source`. Each image goes through decode (with the frame's statistics and scene,
  as the service's decode stage), preprocess, inference and postprocess, one request at a time; the
  stage times give min / mean / p50 / p95 / p99 / max (nearest rank). The warm-up (`benchmark.warmup`
  runs, 0 = none) cycles over the first 5 images until at least that many runs and 2 s have passed, at
  most 20 s or max(warmup, 200) runs (`warmup_runs`, `warmup_ms`). The first load (`compile_ms` and
  `cache`: hit, miss, unknown, none) shows as e.g. "2.1 s, cached" or "24 s, compiled". req/s counts
  the wait for each image plus its served stages, never the benchmark's own scoring; on a GPU only
  the next image's read and decode overlap each inference, and the service can do more (a decode
  pool, several inferences in flight). A run from the web UI records the live detection requests the
  service answered during each device's timed runs (`live_requests`, `live_requests_per_min`; the CLI
  records none) and, on Windows, the GPU video-decode engine's load (`video_decode_pct`: mean and max
  of the busiest decode engine, sampled once a second: Blue Iris' Quick Sync shares the iGPU); a
  device measured beside either gets a warning on the page and in the run's warnings ("measured
  while serving 14 requests/min").
- **Scenes**: each image's scene (day, night, IR) is computed as the service computes it after decode
  (a NIR proxy set's grayscale frames are IR) and stored per image. The Day / Night / IR splits (the
  threshold curves, the Compare columns) use it, and each scene has its own `scene:<day|night|ir>`
  breakdown beside the manifest's tags; results saved before it fall back to the manifest's
  `day` / `night` / `ir` tags.
- **As served** (off by default: a run measures the bare model; `benchmark.served`, CLI
  `benchmark --served`, the page's Run settings checkbox *As served*): each model also runs with
  the serving settings Blue Iris gets it with, in the service's order: the frame's scene, its
  `preprocess` / `night_preprocess`, the threshold of the scene (`night_threshold` on night / IR
  frames when set), the filter rules (`label_thresholds`, the night rules, `person_aspect`,
  `min_box_area_frac`, `suppress_overlaps`), the object filter and the `verify` verifier
  (fail-open, as served). Night / IR frames of a model with a `night_model` are answered by the
  night model with its own settings, compiled on the same device; when the night model is not a
  served model or does not load they run on the model itself, as the service falls back, and the
  result says why (`served.night_fallback`, beside `served.night_routed`). Static-box memory is
  left out (it is per-camera history). Timing is what the request costs (enhancement, filters and
  verifier included; a night frame's inference is the night model's). The threshold curves stay
  exact at every threshold: what the service returns at each threshold is scored, so a weak
  `potted plant` box only suppresses a person below its own confidence, as it does when served.
  The results are stored as `<model>+served`, apart from the bare `<model>` results (history,
  Compare and the stored predictions treat them as one more model); `auto` device ordering, the
  device recommendation and Apply read the bare results only. A result records the fingerprint
  of the settings it ran with, and `GET /v1/benchmark` marks it `stale_rules: true` once the
  model's (or its night model's or verifier's) serving settings change; a new day threshold does
  not, since the curves already cover it. `--served` is refused together with `--variants`.
- **Burst test** (off by default; `benchmark.burst`, CLI `benchmark --burst [C,K,I]`, the Run
  page's Options *Burst test*): the timed runs send one image at a time, but a Blue Iris with
  several cameras sends them together (each trigger is 1 + "real-time images" a fixed time apart),
  and then the queue decides how long the last answer takes. After each model x device's timed
  runs, the benchmark drops its own compiled copy, then starts a temporary worker of the serving
  code on exactly that device: the same compile tuning and inferences in flight, a decode +
  preprocess pool sized as the service sizes its own, `worker_queue_size` and
  `request_timeout_secs`, and the threshold the timed run used there (the model's serving rules in
  an As served run, the bare model otherwise; the night model and the verifier are other workers
  and stay out, and nothing is saved or collected). It never joins the served models: Blue Iris
  never reaches it and the served models keep answering beside it (two copies of the model at
  most, the serving one and this one). Three bursts: in each, C cameras trigger at once and each
  sends K frames I ms apart (default 8 x 4 x 500 ms), the next burst K x I + 2 s later and at
  least 2 s after the last answer. The frames are the run's, Your cameras first, sent as their
  encoded bytes through the path an upload takes after its body is read (the queue-full and
  timeout rules included). The load is open loop: each request's latency counts from when it was
  due, so a send that ran late still counts from its intended time and queue wait is in it
  (`burst.latency_ms` p50 / p95 / p99); a trigger lasts from its first image being due to its last
  answer (`burst.trigger_ms`, "last answer"); each refused request is counted once, by the reason
  its own answer carries (`burst.refused`: `queue_full`, `timeout`, `worker_gone`, ...; `error` for
  a failed answer without one, so answered + refused = requests), with the most requests waiting at
  once, the live requests and the GPU video-decode load meanwhile, as for the timed runs.
  Afterwards the worker is stopped and waited for at most the request timeout + 5 s (its thread
  frees the device memory as it ends); a worker still compiling, or blocked in the runtime (a GPU
  reset), is left behind to end on its own and the burst's notes say so. A cancel stops a burst
  (also during its worker's load) within a fraction of a second, and a device the worker cannot
  load on, or not within 10 min, records why and the run goes on.
  The speed budget then applies to the burst p95 (Compare's *p95 (burst)*, *Burst p95* and *Last
  answer* columns, its row details and the Speed tab), the CLI prints a burst line per device, the
  HTML / Markdown report has a *Burst test* table and the history records the burst p95 (compared
  only under the same load). It is off by default because it adds 10 s to a minute per combo, more
  when the queue backs up (the Run page's estimate includes it), and loads the device like a busy
  Blue Iris: run it when choosing a device for many cameras. On an iGPU that also decodes Blue Iris' video (Quick Sync),
  a run beside the live service is the realistic one; its video-decode load is recorded.
- **Accuracy**: AP@0.5, AP@[.5:.95] (COCO 101-point), precision/recall/F1 at the confidence the model
  serves on the device, recall by object size, by dataset and by tag (day/night, complexity,
  resolution, crowd, small objects, the computed scene). Scored classes: person, bicycle, car, motorcycle, bus, truck, dog, cat, bird, horse
  as far as the model has them (IPcam `vehicle` = car/truck/bus); AP over all of a COCO model's classes
  is reported too. AP50 and AP50-95 are the average over the classes with at least 20 labelled objects
  in the scored images (`MIN_CLASS_GT`; every class with objects when none has 20, said so); rarer
  classes keep their own AP in *By class*, marked "too few to judge", and stay out of the headline
  (a set of 950 cars, 180 persons and 2 cats would otherwise let the 2 cats decide a third of it). The
  page, the CLI and the report name the averaged classes; results of older versions keep the mean
  over every class they were saved with. The frame ROC AUC's class average follows the same rule
  (20 frames with the class).
- **False alerts**: on empty frames, and per class on the frames without that class (*False alerts
  by class*; a frame whose only box of the class is an unsure region is left out). Only the classes a
  dataset labels count on its frames: an empty frame has no object of any scored class its dataset
  labels (unsure regions alone still leave it empty), and it alerts at a threshold when one of its
  detections of such a class outside every unsure region is at or above it; a vehicle-only set such
  as `bmd45-cctv` adds no frames without a person. A camera that always sees a parked car has no empty
  frame, so its false person alerts show only in the person row: frames without a person that still
  got a person detection at the threshold. The run history compares that rate between runs (lower is
  better).
- **Frame-level ROC AUC** (what Blue Iris decides: alert on this frame or not). Box-level ROC is
  undefined for detection, so each frame is one sample per scored class: positive when it has a
  non-ignored object of the class, negative when it has none (frames whose only objects of the class
  are ignore regions, and classes a dataset does not annotate, are left out); its score is the top
  confidence of the class in the frame (0 without a detection). AUC is exact (Mann-Whitney U, ties
  count half), per class, macro over classes (the headline) and micro (pooled), with the ROC curve and
  frame TPR / FPR (alert rate on frames with an object / false-alert rate on frames without) at the
  configured and best thresholds (configured: the device's confidence profile when it has one, else the
  model's threshold, else the global one). It uses the 0.05+ predictions: lower scores count as 0, which can
  only understate the AUC slightly.
- **Grades**: speed from the full-request p50 (A < 50 ms, B < 100, C < 200, D < 400, else F); accuracy
  by `benchmark.accuracy_metric` / `--accuracy-metric`: `ap50` (default; AP@0.5 over the classes with
  20 or more objects, see Accuracy, blended 20% with small-object recall, A >= 0.70, B >= 0.60,
  C >= 0.50, D >= 0.40) or `roc_auc` (macro frame ROC AUC,
  A >= 0.95, B >= 0.90, C >= 0.80, D >= 0.70; 0.5 is chance); overall = weighted grade points
  (`benchmark.weights`, default 60% accuracy / 40% speed). The metric also drives the ranking and the
  device recommendation's accuracy tie (0.015 AP50, 0.01 AUC); results kept from earlier runs are
  re-graded with the current metric when a run is saved.
- **Agreement**: when the run includes a CPU device (`openvino:cpu`, else `ort:cpu`), every other
  device of the model is compared with it image by image over the images both ran (by dataset and
  file name), both at one confidence: the checked device's served confidence, applied to both
  devices' 0.05 predictions (results reloaded from `benchmark.json`, which keeps none, use the stored
  predictions at the higher of the two served confidences). The check catches a broken device path,
  not a difference between saved confidence profiles. Per image: the matched objects (same label,
  IoU >= 0.5) over the larger of the two counts (1 when both found nothing), averaged over the
  images, plus the mean confidence difference of the matched pairs. *Agrees*: at least 0.8 and at most 0.05 apart;
  *minor*: at least 0.5 and at most 0.15; else *disagrees*. Without a CPU device in the run (the
  default: each model on the device it runs on) a device is *not checked against CPU*.
- **Recommendation**: the best-graded device that agrees with the CPU reference (or is it); a device
  with minor differences or that disagrees (e.g. a broken FP16 path) is reported, never recommended.
  An unchecked device is recommended only when it is the only device of its model that ran (so a
  default run still recommends the configured device), never over or beside another device; the
  measured `auto` order follows the same rule. Within 5% of the best p50 the configured device is
  kept. The page and the report also rank the models ("best model for this
  machine").
- **Confidence threshold**: the same low-threshold (0.05) predictions are scored at every confidence
  threshold, without extra inference: TP/FP/FN, precision, recall, F1, F2, false positives per image
  and false alerts per 100 empty frames, overall, per dataset, per tag (day, night, small objects) and
  per class. The best threshold per model is chosen on the 0.01 grid: every step from 0.05 to 1.00 is
  scored exactly (filtering 0.05-threshold output at a higher threshold equals running at it, NMS
  included); the steps scoring within 0.002 of the best one form runs, and the middle of the widest
  run is taken (the lower middle for an even count; equally wide runs: the higher one), so the pick
  is always a step that scores within 0.002 of the best. The objective is
  `benchmark.threshold_objective` / `--threshold-objective`: `f1` (default), `f2` (favor recall: fewer
  missed people), `f05` (F0.5, favor precision: fewer false alerts), `precision:<p>` (highest recall
  with precision >= p, e.g. `precision:0.9` for fewer false alerts), `recall:<r>` (highest precision
  with recall >= r), `recall_at_fa:<N>` (highest recall with at most N false alerts per 100 empty
  frames, N in (0, 100], e.g. `recall_at_fa:5`), `youden` (highest frame-level TPR - FPR, Youden's J)
  or `fpr:<x>` (highest frame alert rate with at most x of the frames without an object alerting,
  e.g. `fpr:0.05`). A target that no step reaches picks the closest step (most precise, highest
  recall, fewest false alerts) and is never applied. `youden` and `fpr:<x>` count one sample per
  frame: positive when it has an object of a scored class its dataset labels, negative when it has
  none (frames with only unsure regions are left out), scored by its most confident such detection
  outside every unsure region; the TPR / FPR shown beside their picks are these rates (the ROC curve
  and ROC AUC keep one sample per frame and class). The recommendation text adds P/R (and frame
  TPR / FPR) at the best threshold. On a dataset without ground truth the reference model is not
  scored at all (its detections are the labels), and a best threshold fitted on such a dataset is
  shown but never applied ("fitted on another model's detections, not on labels"); a value you type
  is.
  The server threshold is what a model reports: Blue Iris may send its own `min_confidence` per
  request (when it does, it replaces the server threshold for that request), and each camera's
  minimum confidence filters the returned objects again on top.

- **Goal, cross-validation and ranks** (`benchmark.goal`, `GET /v1/benchmark/compare`,
  `GET /v1/benchmark/tune`, CLI `benchmark --goal <spec> [--tune-for] [--goal-classes]
  [--speed-budget]`): one goal decides how combos (a model on a device) are compared and which
  confidence is suggested. `optimize_for` is a threshold objective (scored at each combo's
  cross-validated confidence) or a rank-only metric (`ap50`, `ap50_95`, `roc_auc`, `grade`; their
  confidence is picked for `tune_for`); `classes` limits what counts; `speed_budget_ms` marks
  slower combos "too slow".
  - **Counts**: TP / FP / FN at IoU 0.5 of the counted classes on the 0.01 grid (0.05 to 1.00, every
    value exact); an empty frame has no counted object (unsure regions alone leave it empty) and a
    false alert is an empty frame with a counted detection outside every unsure region: FA/100 =
    false alerts per 100 empty frames. Youden, `fpr:<x>` and ROC AUC use one sample per frame.
  - **Cross-validation**: the frames are grouped by camera day on Your cameras (single images on
    other sets) and dealt into K = min(5, groups) folds by the SHA-256 of the group (stable:
    the same day always lands in the same fold). Each fold's confidence is picked on the other
    folds and counted on it; the pooled counts are the reported figures (P, R, F1 / F2 / F0.5,
    FA/100, frame TPR / FPR). The suggested confidence is the pick on every frame.
  - **Targets** (`precision:p`, `recall:r`, `recall_at_fa:N`, `fpr:x`) are judged on the 95% Wilson
    bound: the pick needs precision's (recall's) lower bound >= p (r), the upper bound of the false
    alerts per empty frame x 100 <= N, the frame FPR's upper bound <= x; a target is met when that
    holds on the cross-validated counts. An unmet target is shown and never saved. (On a
    synthetic detector a `precision:0.9` pick on its bound held on fresh frames in 98.5% of 200
    trials, the point estimate in 53%.) A 100% target (`precision:1`, `recall:1`, `fpr:0`) can
    never be shown on a finite set (its bound never reaches it) and is refused: use 0.99 or lower
    (fpr 0.01 or higher). `recall_at_fa:N` needs enough empty frames: even with no false alert at
    all, the upper bound of FA/100 on E empty frames is 100 x 3.84 / (E + 3.84), so the target can
    be met only with more than about 384 / N - 3.84 empty frames of the counted classes (N = 5:
    about 73 empty frames; N = 1: about 381).
  - **Intervals**: a cluster bootstrap over the groups with a fixed seed (the same results give the
    same interval): 1,000 resamples of the groups' counts for a threshold objective, 200 for AP50,
    AP50-95, ROC AUC and the grade (recomputed from the resampled frames' matches); 95% percentile
    interval. Two combos on the same frames are compared pair by pair (the same resamples):
    "clearly better" when the interval of the difference excludes 0.
  - **Ranks**: combos within the budget with the target met first, by the goal metric; then the
    ones over the budget ("too slow"); then those whose target is not met; then models that trained
    on these frames. The first combo is rank 1; each next one is compared with the group leaders
    so far, best first, and shares the rank of the first one it is not clearly worse than; clearly
    worse than all of them, it starts a new group at its position (so a combo with a wide interval
    that is not clearly worse than the best shares rank 1). The headline names the best combo and
    exactly the combos not clearly worse than it (`vsBest`), or why nothing meets the goal.
  - **Low confidence**: under 4 groups or 50 labelled objects of the counted classes the figures
    are in-sample (at the pick on every frame), flagged `lowConfidence` with the reason; the
    interval is still computed and Save asks to confirm. A fold whose other folds hold no counted
    object is counted at the pick on every frame: the figures are partly in-sample and flagged the
    same way. A curve on which every grid value scores
    within 0.002 of the best (every scored frame answered by the night model, or a fixed night
    threshold) gives `pickInformative: false` and the pick is not savable.
  - **Breakdowns** (at each combo's cross-validated picks): per scene (metric, recall, FA/100,
    objects; under 50 objects flagged), per class (objects, P, R, F2, AP50, false alerts per 100
    frames without the class), per camera on Your cameras (frames, objects, recall, FA/100, worst
    scene, worst first), speed (stage p50s, p50 / p95 / p99 of the set's frames, first load).
  - **History** records per run and device the goal metric with its interval (`goal`) and the live
    load (`live_requests_per_min`); the A/B comparison calls a goal change only when the two runs'
    intervals do not overlap. `benchmark` prints the Compare view after a sweep (`--json`:
    `compare`); `--threshold-search` adds each combo's cross-validated pick and interval.
  - **One rule for saving**: the Tune step's Save and Save all, `POST /v1/benchmark/apply-profiles`
    and `apply-threshold` with `all=1`, and `benchmark --apply-threshold` all write the Tune view's
    suggestion (the pick on every frame for the saved goal, its target judged on the 95% bound). A
    pick that must not be saved (another model's detections, a target not met, a flat curve) is
    left alone and named; a low-confidence one is asked about on the page, needs `confirm=1` in the
    API and is written and marked by the CLI. The run's own `threshold` advice in `benchmark.json`
    is kept for the report and older readers.
- **Confidence profiles**: the best confidence differs per device (a GPU's FP16 path scores a little
  differently from the CPU), so it is saved per model and device in `device_thresholds`. The Benchmark
  is three steps at their own addresses, with the goal chip and the run's progress on each.
  **1 Run** (`/benchmark/run`) ticks images (Your cameras first, with its frames, cameras, days and
  scenes), models and devices; two GPU devices ask for a confirmation in the page, and two or more
  devices without a CPU one get the CPU reference ticked (with Undo), since without it no device is
  checked or recommended; Start benchmark and the time estimate stay at the window's foot, Your
  cameras' row links *reload for the numbers* while it counts, a device that cannot run says why
  under *More*, and a folder's *Remove from list* keeps the folder; while a run goes, each model on
  each device shows its state. **2 Compare**
  (`/benchmark/compare`, the first step once there are results) ranks every model on every device on
  one image set for the goal, under a headline naming the best combo and the ones not clearly
  different from it (listed under *Which ones* when there are two or more; a best model that is not
  enabled gets a note linking its Config row): the cross-validated goal metric with its 95%
  interval, recall, precision, false alerts per 100 empty frames (*FA/100*), the suggested
  threshold and p95 (short column heads, each with a `?`; a shade marks columns past the box's
  edge), chips (default,
  trained here, too slow, target not met, served, stale rules, low confidence), optional columns
  (remembered in the browser), details per row with links to Tune and Images, the frames left out
  and why, models not run on these images (folded away past three, with a button to run them), a scatter of the goal metric
  against p95 and the Day / Night / IR, Classes, Cameras and Speed breakdowns; Save report and
  Download CSV. **3 Tune & save** (`/benchmark/tune`) shows one model on one device: the goal metric,
  recall, precision and FA/100 against the confidence with the suggested value, its equally good
  band and the saved one, a slider with the numbers and the frames it would miss and alert on (one
  counts line: missed objects and the frames they are in, wrong boxes and their frames, empty frames
  alerting), and Save in a bar that stays at the window's foot and says what it replaces and where
  the model runs (a low-confidence pick asks first; a pick that cannot be saved says why; a model
  that is not enabled is said so, with a link to its Config row); *All models and
  devices* saves every suggestion at once (*Save all suggested and use chosen devices* or *Save
  thresholds only*), each save with Undo. **History** (`/benchmark/history`) compares runs of one
  model (it opens on the default model, else the one run last, and on its newest pair of runs that
  compare), **Images** (`/benchmark/images`) shows every scored frame with its boxes. The Goal dialog
  (the chip) tries a goal without saving it (the address carries it, a banner offers Save and Back)
  or saves it. On the Config page, choosing another device in a model's dropdown shows that device's
  saved profile, or pre-fills its benchmark best (Save keeps it). `/v1/status` shows each model's
  `threshold` and `thresholdSource` (e.g. `profile for ort:coreml`).

```sh
blue-onyx-prism benchmark --all-devices --apply-threshold    # also save each model's suggested confidence per measured device (device_thresholds; the Tune step's rule)
blue-onyx-prism benchmark --apply --apply-threshold --threshold-objective f2
blue-onyx-prism benchmark --threshold-search --tag night --threshold-objective recall:0.9   # stored predictions, no inference
blue-onyx-prism benchmark --threshold-search --dataset exdark-night --class person --iou 0.6 --json
blue-onyx-prism benchmark --all-devices --accuracy-metric roc_auc --threshold-objective youden
blue-onyx-prism benchmark --threshold-search --threshold-objective fpr:0.05   # frame ROC from stored predictions
blue-onyx-prism benchmark --threshold-search --threshold-objective recall_at_fa:5   # most found, <= 5 false alerts per 100 empty frames
```

The predictions behind the search are stored in `benchmark-preds.json` next to `benchmark.json`
(`[class, confidence, x_min, y_min, x_max, y_max]` per prediction and image, per model and device).
At most the 100 most confident predictions per image are kept: the run counts the images that had
more (`preds_capped_images`), and a search over them says so, since below their least confident kept
prediction it can differ from the run. The
Benchmark page's **Confidence search** card runs the same search (models, device, datasets, tags,
classes, objective with target, IoU) in milliseconds and shows P/R/F1(/F2) vs threshold with hover
values, the configured and best thresholds marked, the frame ROC curve (with ROC AUC per class and frame
TPR / FPR at the configured and best thresholds), a summary and a 0.05-step table, **Apply** /
**Apply all** (saves the profile of the searched device, same restart flow) and CSV copy/download.

The `benchmark` config section holds the defaults (**Save as default** on the page writes it); every key is in [Benchmark settings](docs/reference/config.md#benchmark-settings).

## Web UI

Open `https://<host>:32169/` in a browser (`https://localhost:32169/` on the server; see
[HTTPS](#https) for the certificate warning) and sign in ([Signing in](#signing-in)).
`http://<host>:32168/` is for Blue Iris: a browser that opens a page there is sent to the HTTPS
address. Every page below needs a sign-in:

| Page | What it does |
|---|---|
| `/` | First line *Ready*, or *Not ready* and why: it follows the default model, which alone answers `/v1/vision/detection` (a lazy default counts as ready), so it can say *Not ready* while `/v1/status` answers ready because another model serves. When the default cannot serve, a banner says Blue Iris gets no detections and links the fix (the download it waits for on Config > Resources and *Auto download* when it is off; else the log and the model's Config row; another default when one is loaded). Then what runs (the devices in use, written as their spec such as `openvino:gpu.0`, and how many models are loaded), uptime, the dataset (collected, to review, reviewed: the Train area's counts and terms), hardware and runtimes behind *More*, and the models (state badge with download progress; a failed model one line plus *More* with its message and fix; device (its spec, the adapter's name under it), requests, queue), API usage; warns when *Force CPU* overrides the device; shows a hint when a newer release exists |
| `/stats` | Per-model state (one word; its detail behind a `?`, a failed model links Home for the fix), runtime, device (its spec such as `openvino:gpu.0`, the adapter's name under it; `/v1/stats` `deviceSpec` / `deviceDetail`, while `device` stays the runtime's name such as `GPU.0`), CPU fallback, requests, dropped, queue (each of the last three with a `?`), inference/process/round-trip avg/min/max; updates in place every 5 s from `/v1/stats`; says so when no model is enabled |
| `/test` | Pick, drop or paste an image, choose a model (one that is not loaded is marked, and the page says what Detect gets from it) and a threshold (`min_confidence`); the page posts to `/v1/test/detect?model=<name>` (signed in, so any browser can test whatever `detection_clients` says) and draws the boxes client-side, with a detections table and the raw JSON (same code path and metrics as the API, but uploads never enter the dataset; without JavaScript the form posts to `/test` and the server draws the image) |
| `/config` | Models card (which models load, the default model, device and threshold per model; enabled models first, the disabled ones behind *Show N disabled models*; *Running* for enabled models; a disabled entry's *Remove and delete files…* in its row menu; **Save models** applies thresholds at once and reloads only a changed model, *Save models and restart* also restarts), Resources (long descriptions one line plus *More*; a runtime this server loaded says *in use*, the ONNX Runtime flavor the next start loads *next start*; *Delete files…* in a row's menu), Server (inference, network and logging settings with *applies on save* / *applies after restart* / *applies after a process restart* tags beside each group's or field's name, a "?" on the jargon; *Save server settings*), Accounts (the accounts and the API token) and the `models` list as JSON under *Advanced*; **Restart server** reloads the file and recompiles the enabled models without restarting the process; the listener stays up and the old models answer until the new ones are swapped in (a `port` or `log_path` change needs a process restart) |
| `/benchmark` | Three steps at their own addresses (`/benchmark` opens Compare once results exist, else Run): **Run** (`/benchmark/run`: Your cameras first, built-in sets with their download, folders; models; devices with the CPU reference ticked for you when two or more devices and no CPU are ticked; options (the burst test among them, off by default); estimate; progress per model and device, Cancel), **Compare** (`/benchmark/compare`: every model on every device ranked for the goal with intervals, chips, optional columns, details, the scatter of the goal metric against p95, Day / Night / IR, Classes, Cameras and Speed, Save report, Download CSV), **Tune & save** (`/benchmark/tune`: the threshold curve and slider, the suggested value, the misses and false alerts at it, Save per device with Undo, Save all); **History** (`/benchmark/history`: runs, pin, delete, A/B, trend) and **Images** (`/benchmark/images`: every scored frame with its boxes, filters, Open in Review). The goal chip on every step opens the Goal dialog (try without saving, or save) |
| `/train` | The Train area: nine tabs at their own URLs, each an item of the side rail every signed-in page shows (Jobs lists every running and queued job with its step, percent, time left and a link to it: imports, auto-label runs, overlap and refine checks and training runs on the queue, and beside it dataset exports, X-AnyLabeling imports, a benchmark run and model exports; the rail's Jobs badge says whether any of them runs, is paused or waits), a status strip (frames collected, to review, not sent to review, reviewed, exports, runs, models; one definition per word, the same number wherever it shows, each with a `?` that says what it counts: frames collected are the frames the dataset folder's index lists, as on Home and Collect; frames to review are the unreviewed frames in the Review list, the Review tab's default list (frames whose details file is missing or unreadable count too; Review lists them as unreadable), and unreviewed frames never sent to that list show apart as *not sent to review*; frames reviewed are every reviewed frame of the folder under review; boxes reviewed are the accepted and drawn boxes of every reviewed frame by class in your class list, unsure ones left out (an export can train on fewer: it leaves out reopened frames, frames it cannot read and boxes under the size floor); exports are the dataset folders the Train tab offers) and one suggested next action where it leads somewhere (`GET /v1/train/summary`). `/train` opens the most useful tab |
| `/train/collect` | Dataset collector (`collect`): on/off and the caps (applied at once), with per-bucket toggles, rates, intervals, near-threshold margin and dHash distance under Advanced; frames collected and to review (with the frames not sent to review, which link to Review's `source=all` list; an unavailable folder under review is said, never counted as 0), frames per detected class and per camera, disk use in GB (and the frames retention never deletes: reviewed, or with boxes waiting for a decision), the newest frames per bucket with their sidecars, and **Send to review** (adds the ticked frames to the Review list, `review-queue.jsonl`; it waits for a tick). A note at the top says what each frame keeps and when frames are deleted. Collection stops on its own on low disk space or a full disk; **Resume** re-arms it |
| `/train/import` | Import footage (videos, Blue Iris folders, a URL, pinned MEVA clips), optionally auto-labelling the new frames. As on Auto-label, Refine and Train, the main button stays in a bar at the bottom of the screen with one line saying what it will do; one line names the last or running import and links to it on the Jobs tab |
| `/train/autolabel` | Auto-label dataset frames: pick classes and press one button; labelers, the VLM check, thresholds, which frames and run options are under Advanced, above the button. `?status=&scene=&camera=&label=&auto=&bucket=&source=&import=&limit=` fill the frames (Review's *Auto-label these frames* uses them). One line names the last or running auto-label run and links to it on the Jobs tab |
| `/train/review` | Review the collected frames one at a time, most uncertain first (filters fold to one line and take the same keys in the URL, for example `?auto=overlaps`): accept / reject / relabel each box, restore wrongly suppressed boxes, draw missed ones, confirm empty frames (keyboard, on the home row: `a` accept, `d` reject, digits pick a class, `Shift+E` empty, `z` undo, `s` save & next, `g` next, `?` every key), with the bulk tools under *Bulk tools*. Labels: `<stem>.labels.json` beside each frame ([docs/DATASET.md](docs/DATASET.md#review-labels)) |
| `/train/dataset` | Export the reviewed frames as YOLO, COCO, X-AnyLabeling and a benchmark `dir:` set split by camera and day; the exports with their frame counts; reviewed boxes by class, scene and camera; import X-AnyLabeling edits; edit `collect.classes` |
| `/train/train` | Train a custom model (needs an NVIDIA GPU or Apple silicon): what this machine can train and why not, review export folders (`?dataset=<folder>` ticks one), family x size picker with VRAM / time estimates and hardware fit, *Before you train*, runs queued one at a time (one line names the last or running run; its progress, charts and controls are on the Jobs tab); epochs, learning rate, metric selection, night augmentation, paths under Advanced ([docs/TRAINING.md](docs/TRAINING.md)) |
| `/train/models` | *Trained models* (the rail's *Trained* on Review's narrow rail): the current default (its night model, verifier and benchmark results, else its earlier runs on Benchmark History when only those are kept; or that the configured default is disabled and what serves, if anything), then the trained models in groups scored on the same held-out frames, one row each (the model with its date and status chips, Person R and Vehicle R on held-out frames, AP50-95, speed, **Use as default** with a preview of what changes, and Revert; Remove in the row menu), **Details** under it (the full benchmark, files, **night model of** / **verifier of**, the training charts), and Comparison |
| `/train/jobs` | What runs now (every job still working, with time left: the queue's jobs, dataset exports and imports, a benchmark, model exports), then the history of the queue's jobs: busy ones first with Pause / Resume / Finish now / Cancel, a training run's charts under its row, finished ones newest first, one line each with their outcome, log and the rest behind More, Retry export and a row menu (Remove from list, and for a failed or cancelled run Remove and delete files; both ask first). `?kind=import\|autolabel\|overlaps\|refine\|training`, `?failed=1` (both applied on change), `?shown=<n>` (*Show 25 more*: the newest n, 25 by default), `?all=1` (*Show all*); a row's action answers under the same filter |
| `/logs` | The last 2,000 log events of this process, live (polls `/v1/logs`), with level filter, search, pause/follow, Copy and Download .txt (this page only), and, apart from them, the server log level (saved in the config and applies immediately; `POST /v1/logs/level` with `level=debug`, form or query) |
| `/prometheus` | Prometheus metrics (`blue_onyx_prism_*{model="..."}`), linked in the footer with the JSON endpoints |

#### Disk use: the Storage card

The Storage card (Config page, Resources tab; live JSON at `GET /v1/storage`) lists what the
service keeps on disk, with sizes, in two groups:

- **Safe to clear**, each with a *Clear*: the compiled-model caches (OpenVINO, TensorRT, CoreML;
  the OpenVINO and TensorRT rows list their compiled models, superseded ones first), the uv package
  cache a failed setup left, leftover staging (training runs, review exports, model exports), the
  work folders of crashed jobs and old log files. A cleared cache makes the next model load slower
  once. The service also removes these by itself once a day: caches unused for 60 days, compiled
  models whose model file is gone or was compiled again, staging and crashed jobs' folders, a
  day-old uv cache, and temporary files a crash left (after an hour).
- **Your data**, never deleted automatically: the dataset and review folders, review exports (each
  with a *Remove*), unfinished review exports, training runs, the checkpoints failed runs keep for a
  retry, run folders no record names, models, the model export toolchain and the training
  environment (removed from the Resources card and the Train tab), and ONNX Runtime builds this
  config does not load. The toolchain, the training environment and those runtimes are marked
  *rebuilt when needed* and left out of the total, which names them apart (*plus 17.3 GB rebuilt or
  downloaded again when needed*; `/v1/storage` `rebuilt_bytes`, each row's `rebuilt`). Rows sort by
  size, largest first; sizes use the pages' one byte rule (SI units).

After a crash or `kill -9` the next start ends the export or training processes the old one left
running (only ones whose process id, start time and program all still match) and removes their
leftovers; Python helpers also stop by themselves within a second of the service going away.

#### Sorting tables

Click a column header to sort a table by it, and click it again for the other direction.
Shift-click another header to add it as the next sort key; the headers then show the rank of
each key (1, 2, ...). On a phone, where the tables show as cards without headers, a **Sort by**
list above the table does the same. **Default order** (or **Best first**, on tables whose own order
ranks the rows) puts the table back in its own order. Each browser remembers the sort of each table
(in its local storage; a private window forgets it); tables the page updates live keep it. Rows
that belong to another (a run's training details) move with it, and summary rows stay at the end.

What **Best first** means, table by table (the server decides it; the page only sorts by it):

- **Home** and **Stats** models: the goal's rank on the default Compare set (`benchmark.goal`:
  within the speed budget and the target met first, by the cross-validated goal metric; see
  *Goal, cross-validation and ranks*), each model at the place of its recommended device's combo
  (else its best combo); models the Compare set does not hold follow by the grades (overall grade,
  then accuracy, then speed, on the recommended device), models without benchmark results in config
  order.
- **Config → Models**: no best order; the config order (the load order) is the table's own order.
- **Benchmark → Compare** (every model on every device on one image set): the goal's rank (rows
  within the speed budget and the target met first, by the cross-validated goal metric, rows that
  are not clearly different sharing a rank; then too slow, then target not met; models that
  trained on these images last), the server's order of `GET /v1/benchmark/compare`.
- **Benchmark → Tune & save, All models and devices**: the same Compare order of the image set the
  step shows.
- **Benchmark → History**: newest run first.
- **Train → Models → Comparison**: person recall, then vehicle recall, then AP50-95 on every
  held-out frame (missing values last); routed and seed-summary rows stay at the bottom.
- **Train → Models → Use a trained model**: grouped by held-out set (runs scored on the same
  held-out frames with the same classes and merges), newest group first; inside a group, best
  first by the Comparison's rule. A sort by a column sorts inside each group.
- The **HTML benchmark report** sorts too (opened from disk); its tables start in their own order
  (the ranking in rank order).

#### Prometheus metrics

Every metric and its labels: [Prometheus metrics](docs/reference/metrics.md).

### HTTPS

The service listens twice: plain HTTP on `port` (32168, Blue Iris and the detection API, which
cannot speak TLS) and HTTPS on `https_port` (32169, the web UI). The plain port serves Blue Iris's
routes only (and answers its online check, `GET /`, with a short JSON line naming the HTTPS address) and sends browsers to HTTPS ([Signing in](#signing-in)). HTTP never waits for HTTPS: if the HTTPS port is taken or its certificate does not load, the
log says why (and what holds the port), HTTP keeps serving, and HTTPS is tried again every 30 s.
The start-up log names the address and the certificate's fingerprint:
`HTTPS on https://localhost:32169/ (certificate SHA-256 AB:CD:...)`.

- **The certificate** is self-signed, made on the first start and kept in `<data root>/auth/tls/`
  (`cert.pem`, `key.pem`; the `auth` folder is readable by the service's account and
  administrators only: mode 0700/0600 on Unix, a protected ACL without Users on Windows). ECDSA
  P-256, valid two years, for `localhost`, `127.0.0.1`, `::1`, the computer's name and
  `<name>.local`, and the addresses the machine had then. It stays the same across restarts and
  address changes, so the browser asks once; it is renewed by itself 30 days before it ends (the log
  says so from 60 days), and a damaged pair is replaced with a warning.
- **Check the fingerprint once.** The browser warns about a certificate no authority signed. Before
  accepting it, compare the SHA-256 fingerprint it shows (certificate details) with the one the
  server prints: `blue-onyx-prism tls-fingerprint` (with `--config <file>` for the service's config;
  run it as the service's account), which also lists the `https://<address>:32169/` URLs. A match
  means you reached this server and nothing in between.
- `blue-onyx-prism tls-regenerate` makes a new certificate (after a rename, say, so the new name is
  in it); a running service switches to it within seconds, and browsers ask once more.
- **Your own certificate:** set `tls_cert_path` and `tls_key_path` in the config file (PEM; for
  example from your own CA, or a public one for a name that points at this machine) and restart.
  The files are used as given and never written; `tls-regenerate` refuses to run. A changed file is
  picked up without a restart. If the pair does not load, HTTPS stays down with the reason in the
  log (HTTP keeps working) and the files are read again every 30 s. The Config page shows the path
  but cannot change it.
- TLS 1.2 and 1.3, HTTP/1.1, no client certificates. No HSTS: with a self-signed certificate it
  would make the warning impossible to click through.
- Each port keeps at most 256 connections open, and 32 per address on HTTPS (an IPv6 client counts
  by its /64); on HTTP the per-address cap is at least the detection in-flight cap, so a busy Blue
  Iris gets the detection API's own 503 rather than a closed connection. A TLS handshake has 10 s.
  A client that takes no data for 30 s while an answer is being sent is disconnected, and a web UI
  request body that sends nothing for 30 s is ended (the detection API keeps its 10 s upload deadline).
- **Detection limits.** Uploads being received hold at most 1 GiB in all (every byte the parser
  buffers counts, part headers included; past it the answer is 503 `upload_budget`). Decoded frames
  kept after preprocessing (for `save_image_path`, `night_model` or `verify`) hold at most 1 GiB in
  all too; a frame past it is still answered, only without its saved image, night model or
  verifier check (a warning in the log says so). Under heavy 4K load this shared 1 GiB can run
  out, so night routing, verify and image saving may skip some frames (each is still answered;
  the log warns, throttled). When two or more clients send detections at once, each gets a fair
  share of the in-flight and upload-read slots (503 `fair_share` past it): the last free slot is
  kept for a client that was refused in the last 10 s, and a client busy only with what it
  already holds reserves nothing. One client alone, a Blue Iris sending every camera, can use
  them all. A client is one address, except that every loopback address counts as one client
  and an IPv6 address counts by its /64 (so every SLAAC address of one host is one client, and
  so is every host of that /64).
- **Browser headers.** Every answer carries `Cross-Origin-Resource-Policy: same-origin` (no other
  site embeds one), `X-Frame-Options: DENY`, `nosniff` and `Referrer-Policy: same-origin`; pages
  add a Content-Security-Policy (scripts and styles from `/static/` only, no `<base>`, no plugins)
  and `Cross-Origin-Opener-Policy: same-origin`. Signed-in answers are `Cache-Control: no-store`
  unless they set their own policy (frames keep a short private cache), and **Sign out** also
  asks the browser to clear its cache of this site (`Clear-Site-Data: "cache"`).

### Local network only

The service answers its local network and nothing else, on every route (the detection API
included): loopback, link-local (`169.254.0.0/16`, `fe80::/10`), this machine's own addresses and
the **private** subnets of its network adapters that are up (each adapter's address and prefix,
such as `192.168.1.0/24` for `192.168.1.10/24`, when it lies wholly inside `10.0.0.0/8`,
`172.16.0.0/12`, `192.168.0.0/16` or `fc00::/7`). Adapters of Hyper-V, WSL, Docker and VPNs are
adapters too, so their private subnets count as local. An IPv4 address mapped into IPv6 counts as
IPv4. Everything else is refused, including a private subnet behind another router
(`192.168.20.0/24` when this machine is on `192.168.1.0/24`), public addresses and NAT64
(`64:ff9b::/96`). So the rule never answers more than the private ranges plus `allowed_networks`
(this machine's own addresses aside).

**A public subnet needs `allowed_networks`.** An adapter on a public or carrier-grade NAT subnet
is shared with strangers: a bridge-mode modem that hands this machine a public address, a VPS on
a provider's `/24` or IPv6 `/64`, a VPN overlay in a public range or in `100.64.0.0/10`
(Tailscale). Only this machine's own address on it is answered. The log names each such subnet
once, when it appears, with the line that adds it (`"allowed_networks": ["100.64.0.0/10"]`); add
it only when the network is yours alone, such as your own VPN.

**Default gateways are refused**, every one (IPv4 and IPv6, an `fe80::` one included), even inside
an adapter's subnet: a router that forwards a port from the internet often makes those clients
arrive from its own LAN address. Only an exact single-address entry in `allowed_networks`
(`"192.168.1.1/32"`) lets a gateway in; a wider network does not.

The adapters are read at start, again every 30 s and soon after a client is refused (at most every
5 s), so a service that started before DHCP gave it an address, an adapter added later and new
IPv6 temporary addresses need no restart; the refused client's next try sees the new table. A
connection from outside is closed as soon as it is accepted, before anything is read; a request
that still gets in (e.g. through a reverse proxy) gets **403** with a short JSON answer naming its
address and the exact line to add (`"allowed_networks": ["192.168.20.5/32"]`). Refusals are logged
at most once a minute, with the same line and a count of the ones left out.

- To serve another network of your own, such as a VPN or a subnet behind a router, list it in
  `allowed_networks` in the config file (`"allowed_networks": ["100.64.0.0/10"]` for Tailscale; up
  to 32 CIDRs, a bare address is one address, `/0` is refused). It applies at once, also to open
  connections' next requests. The Config page shows it but cannot change it: whoever could widen
  it from a page could open the server to the internet.
- `X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `CF-Connecting-IP`, `True-Client-IP`,
  `X-Client-IP`, `X-Cluster-Client-IP` and `Fastly-Client-IP` only ever refuse: when one names an
  address outside the rule (every entry of every such header counts), or holds `unknown`, an
  obfuscated `_name` or anything that is no address, the request gets 403. A private address in
  them never lets a request in, since any client can send one.
- **Docker:** Docker Desktop, rootless Docker and the userland proxy replace the client's address
  with a private bridge address, so there the rule cannot tell your LAN from the internet. In the
  image (`BOP_IN_CONTAINER=1`, set by its entrypoint) the rule is therefore the private ranges
  (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, link-local, `fc00::/7`) with no gateway
  refusal, and every client shares one address for the wrong-password limit (passwords and the
  account lockout still apply). The published port is the real gate there: bind it to
  `127.0.0.1` or to a LAN address of the host (`-p 192.168.1.10:32168:32168`), never `0.0.0.0`,
  when a router forwards ports to that machine.
- **Virtual machines behind NAT:** a guest of VirtualBox or VMware in NAT mode, of WSL2, or of
  Hyper-V's Default Switch that calls the service on the host arrives from the host side of the
  virtual network, often that network's gateway address, which is refused like every gateway.
  List that exact address (`"allowed_networks": ["172.29.160.1/32"]`, the address the refusal
  names). WSL2's and the Default Switch's subnet changes at reboot, so the entry may need updating
  then; a bridged guest has its own LAN address and needs nothing.
- A reverse proxy that adds no forwarding header looks like its own address, so its clients pass
  as the proxy's network. Make it add one (see below).
- **Upgrading from an earlier version:** the blanket private ranges (`10/8`, `172.16/12`,
  `192.168/16`, `fc00::/7`) are gone. A client on another private subnet behind a router (a second
  VLAN, a camera network) is now refused until its network is in `allowed_networks`; the refusal in
  the log names the line. So is a client on a public or CGNAT subnet this machine is on (a
  bridge-mode modem, a VPS, a VPN in a public range or `100.64.0.0/10`).

### Detection clients

The detection API (`/v1/vision/detection`, `/v1/vision/custom/{model}`, `/v1/vision/custom/list`)
takes no login, since Blue Iris cannot sign in, so it has its own allowlist, `detection_clients`
in the config file, checked after the network rule and before anything else (no session or
account file is read, so a damaged `users.json` never stops detection):

```json
"detection_clients": "this machine"
"detection_clients": "lan"
"detection_clients": ["this machine", "192.168.1.20"]
```

- `"this machine"` (the default): loopback and this machine's own addresses, so Blue Iris on the
  same PC works whether it calls `127.0.0.1` or the LAN address.
- `"lan"`: every client the network rule lets in (the default in the Docker image, where every
  client comes from the bridge network).
- A list of addresses and CIDRs (up to 32), with `"this machine"` when Blue Iris also runs here.
  An address must pass the network rule too: list it in `allowed_networks` when it is outside it.

The TCP peer and every address a forwarding header names must be allowed, so a reverse proxy on
this machine does not pass its LAN clients off as "this machine". A refused caller gets **403**
with the CodeProject.AI error shape (`success: false`, `message`, `error`, `command`) naming the
entry to add. Its upload is read and dropped first (up to the upload size limit, while a few
such reads are free), so Blue Iris reads the 403 instead of a broken connection. Since a refused
Blue Iris misses alerts, the refusal is also an ERROR in the log (each new address's first
refusal, then at most once a minute; on Windows it reaches the Event Log) and a warning on the
signed-in Home page that names each refused address with the exact line to set (it goes away once
they are allowed). It applies at once; the Config page shows it read-only.

The Test page uses `POST /v1/test/detect` on HTTPS instead (signed in or the API token), so it
works from any browser whatever this list says.

### Accounts

The web UI has username-and-password accounts, all of them administrators ([Signing
in](#signing-in) says how browsers use them). They are managed in the browser on the Config page
(**Accounts** tab) or on the server with the commands below.

**The Accounts card** lists every account (name, created, password changed, wrong passwords in a
row; never a hash) and marks yours, then offers:

- **Change my password** (current, new twice). Every other browser signed in to your account is
  signed out; this one stays signed in under a new session id, and its device cookie stays.
- **Add an account** (its name and password twice, then *your* current password).
- **Unlock or remove an account** (*your* current password). Unlock forgets an account's wrong
  passwords, so it no longer waits. Remove ends that account's sessions and device
  cookies at once; the last account cannot be removed, and removing your own signs you out.
- **Sign out everywhere** (*your* current password): every session of your account ends, this one
  included.

Each of these asks for your current password and checks it the way the sign-in page does (the
per-address limit, your account's wrong-password count and delay, the same words for every wrong
password). A wrong one is counted against *your* account and answered with 403 and a message on the
card; nothing changes. Signed in with the API token, the card lists the accounts only: the token
has no password to confirm with, so account changes need an account or the commands. Every change
is logged with who made it and from which address.

Run the commands as the service's account, with `--config <file>` when the service has its own
config (the Windows service, the packages, Docker: `docker exec -it blue-onyx-prism
/app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json user list`).

- **The first account:** `blue-onyx-prism setup-code` prints a one-time setup code
  (`XXXX-XXXX-XXXX-XXXX-XXXX`, 100 random bits; case, spaces and dashes do not matter), the HTTPS
  addresses and the certificate's fingerprint. The code creates the first account once and is
  then deleted; once an account exists the command refuses. On the server,
  `blue-onyx-prism user add <name>` creates an account without a code, the first one included.
- `user add <name>`, `user remove <name>` (never the last account; its sessions and device cookies
  end, and a new account of the same name inherits none of them), `user list` (name, created,
  password changed, failed attempts in a row; never the hashes), `user reset-password <name>`,
  `user unlock <name>` (clears the wait after wrong passwords). Names are 1 to 32 characters of
  `a-z`, `0-9`, `.`, `_`, `-` (upper case
  is lowered).
- **Passwords** (NIST SP 800-63B): 15 to 128 characters, counted after Unicode normalization
  (NFC), no rules about digits or symbols; a passphrase of four or more words works well. Refused:
  a common password (a list from SecLists), one that contains the account's name, or `blueonyx` /
  `prism`. On a terminal the commands ask twice without echo; with stdin not a terminal they read
  one line from it (`printf '%s\n' "$PW" | blue-onyx-prism user add bob`). Never from the command
  line or the environment.
- Stored in `<data root>/auth/users.json` as Argon2id hashes (m = 19 MiB, t = 2, p = 1), in the
  private `auth` folder. After 10 wrong passwords in a row an account waits 1 s before the next
  try, doubling with each further one up to 15 minutes from 20 in a row on: 96 tries a day while
  the count stays there (the owner's sign-in resets it, which gives a guesser about 20 quicker
  tries again). It is never disabled: a guesser can make it wait, never shut it, and a browser
  that signed in to it before skips the wait ([Signing in](#signing-in)); `user unlock` or
  `user reset-password` clear the wait. (Earlier versions disabled an account at 100 in a row:
  such an account now just waits, and the right password after the wait signs in. The count
  stops at 99, so going back to such a version never finds an account disabled.)
- **Recovery:** a forgotten password is reset on the server with `blue-onyx-prism user
  reset-password <name>` (it also clears the account's wait and ends its sessions). If `users.json`
  cannot be read or is damaged, nobody can sign in and setup does not reopen: restore the file
  from a backup, or delete it to start over with a new setup code.

### Signing in

Blue Iris may run on another machine, so the service listens on every interface by default
(`bind_address` `0.0.0.0`, plus `[::1]` for `localhost`), and answers the local network only
([Local network only](#local-network-only)). What answers where:

- **Plain HTTP, port 32168, is for Blue Iris.** The detection API (`/v1/vision/*`, for
  `detection_clients` only: [Detection clients](#detection-clients)), `/v1/status`,
  `/v1/status/updateavailable`, the minimal `/v1/config`, the static files and the icons
  (`/favicon.ico`, `/apple-touch-icon.png`) answer there with no login, for every client of the
  local network (Blue Iris can neither sign in nor speak HTTPS).
  Anything else: a browser's GET is redirected (308) to the same page on the HTTPS port under the
  address it used; other requests get **403** with JSON naming the HTTPS address (**503** while
  the HTTPS listener is down). No credential is accepted there: a request with `Authorization` gets
  **403** on every path, the detection API included, before anything is compared (a token sent
  over plain HTTP is readable on the network; Blue Iris sends none).
- **The open routes refuse other sites' browsers.** A browser's POST to the detection API (either
  port) is refused with **403** when the browser marks it `Sec-Fetch-Site: cross-site` or its
  `Origin` is not this server's own host and port (`Origin: null` included), so a web page on
  another site cannot make a visitor's browser feed images to the models, the dataset or the saved
  images. Blue Iris, `curl` and scripts send neither header and are not affected, nor are this
  server's own pages.
- **HTTPS, port 32169, is everything else**: every page and admin action, and `/`, `/v1/stats`,
  `/prometheus` and `/v1/devices`, with a signed-in session or the API token, from every address
  alike (this machine is no exception). The open routes answer there too.

**The first start.** While no account exists the service makes a one-time setup code and logs
`no web UI accounts yet: run '<command> setup-code' on this server and open
https://localhost:32169/setup` (the code itself is never logged).

1. On the server, as the service's account: `blue-onyx-prism setup-code` (with `--config <file>`
   when the service has its own config: the Windows service, the packages, Docker). It prints the
   code, the HTTPS addresses and the certificate's fingerprint.
2. Open `https://<server address>:32169/` in a browser (`http://...:32168/` sends you there),
   open the certificate's details, compare the SHA-256 fingerprint the browser shows with the one
   printed on the server, and accept it once. Only the server's output counts: no page (the setup
   page included) shows a fingerprint, since a page put in between would show its own.
3. The browser lands on `/setup`: type the code, a username and a password twice. That creates the
   first account and signs you in; `/setup` closes for good once an account exists. (Or create it
   on the server with `blue-onyx-prism user add <name>`.) More accounts, your password and *Sign
   out everywhere*: the Config page's **Accounts** card ([Accounts](#accounts)).

**Sessions.** A sign-in sets `__Host-bop_session` (`Secure`, `HttpOnly`, `SameSite=Strict`, a new
random id every time) and `__Host-bop_device`. The session ends after an hour without use (a page
polling on its own, or a reload it makes, does not count, so a tab left open signs out), after
12 hours in any case, on **Sign out** (it ends on the server, not only in the browser), and when the password is reset or
the account removed. Sessions survive a restart of the service.

**Wrong passwords.** Every refusal reads "Wrong username or password." Five wrong attempts a
minute from one address answer **429** with `Retry-After`, the right password included. An IPv6
host can use any address of its /64, so once wrong attempts come from 4 or more addresses of one
/64, that /64 may make 10 a minute together (16 at most, whatever the order); one address alone
is limited by itself only, and link-local addresses (`fe80::`) always count one by one. An
account waits 1 s after 10 wrong passwords in a row, doubling up to 15 minutes from 20 in a row
on (96 guesses a day while the count stays there; the owner's sign-in resets it, which gives a
guesser about 20 quicker guesses again), and is never disabled; `blue-onyx-prism user unlock
<name>` clears the wait. Names without an account get the same answers. Attempts still being checked count as failures already, so guesses sent at
once from many addresses are judged as if one at a time. A browser that signed in to that
account before (its device cookie) skips the account's wait until that browser itself has sent
10 wrong passwords (counted on the server, attempts in flight included); then it waits like
everyone. It never skips the per-address limit. One address checks at most all
password-hashing slots but one at a time; one more of it (a double-click, a second tab) waits
for its turn up to 2 seconds, then answers **503**, try again. So one address cannot keep
everyone else from signing in (a machine with one hashing slot, 3 physical cores or fewer, has
none to spare). The per-address limit does not stop a guesser on the same link who changes
addresses (link-local `fe80::` addresses, or IPv4 aliases, count one by one): for that the
account's wait is the bound. A forgotten password: `blue-onyx-prism user reset-password <name>`
on the server.

**The API token, for scripts.** 256 random bits in `<data root>/auth/admin-token`
(the private `auth` folder), made at the first start. `blue-onyx-prism admin-token [--rotate]
[--config <file>]` prints it (stdout holds nothing else); `--rotate`, or *Rotate token* on the
Config page's Accounts tab in a browser on the server itself, replaces it at once. Send it as
`Authorization: Bearer <token>` to the HTTPS port; it opens every page and API a signed-in
account does. Wrong tokens are limited per address, five a minute (counted apart from passwords,
so a misconfigured scraper does not block a person's sign-in, and never by /64: one wrong scraper
does not block a correct one beside it). The certificate is self-signed: give the client
`<data root>/auth/tls/cert.pem` (copied from the server; `tls-fingerprint` names it) rather than
turning verification off.

**The metrics token, for Prometheus.** `blue-onyx-prism admin-token --metrics [--rotate]
[--config <file>]` prints a second token (made by its first run, never at start) kept in
`<data root>/auth/metrics-token`, with the same rules. It opens `GET /prometheus` and nothing else:
sent anywhere else it is refused as a wrong token (and counted as one). A scraper's config then
holds no credential that can change the server. The API token works on `/prometheus` too.

```sh
TOKEN=$(blue-onyx-prism admin-token --metrics)
curl --cacert cert.pem -H "Authorization: Bearer $TOKEN" https://localhost:32169/prometheus
```

```yaml
scrape_configs:
  - job_name: blue-onyx-prism
    scheme: https
    metrics_path: /prometheus
    authorization:
      credentials_file: /etc/prometheus/blue-onyx-prism.token   # admin-token --metrics
    tls_config:
      ca_file: /etc/prometheus/blue-onyx-prism.pem   # cert.pem of the server
      # insecure_skip_verify: true accepts any certificate, so whoever answers on that address
      # gets the token: only on a network you trust, never instead of ca_file by habit.
    static_configs:
      - targets: ["192.168.1.10:32169"]
```

The certificate names `localhost`, `127.0.0.1`, `::1`, the computer's name and the addresses it
had when it was made; a target under another address needs `tls_config.server_name` set to one of
them (or a `tls-regenerate`).

- **An upgrade from `allow_remote_admin`.** The key is ignored and dropped at the next save, with a
  warning at start. Its old `bop_admin` cookie carried the token over plain HTTP, so the first
  start of this version with `"allow_remote_admin": true` replaces the token once (a marker in
  `auth/` records it) and logs that scripts must read the new one. Browsers are asked to delete
  that cookie; it is never accepted.
- **Cross-site requests (CSRF).** A web page on another site cannot drive the admin actions
  through your browser: the session cookie is `SameSite=Strict`, and a request that changes
  something (POST, PUT, PATCH, DELETE) is also refused with 403 when the browser marks it
  `Sec-Fetch-Site: cross-site` or `same-site` (a plain-HTTP page of the same host is same-site, and
  anyone on the LAN can inject into plain HTTP), or when its `Origin` (else `Referer`) is not
  `https://` and the request's own host:port (`Origin: null` counts as foreign). Requests with none
  of these headers are allowed, so `curl` and scripts keep working; browsers always send `Origin`
  on cross-origin POSTs. `/login`, `/logout` and `/setup` are checked the same way.
- **DNS rebinding.** A web page can point a DNS name of its own at this server; then `Origin`
  matches `Host` and the check above does not help. Every admin and sign-in route therefore answers
  only under an IP address, `localhost`, or a name you list in `allowed_hosts`; any other `Host`
  gets **403** naming the host, and the plain port does not redirect to it. If you open the
  service by name (`https://nas.local:32169/`, or a name a reverse proxy passes on), add that name
  to `allowed_hosts`. Names match exactly: a subdomain needs its own entry. The detection API and
  the other open routes accept any `Host`.
- **Reverse proxies.** A proxy is one more client: its users sign in like everyone else. A proxy
  on this machine makes every request arrive from `127.0.0.1`, so they share its address for the
  wrong-password limit; forwarding headers (`X-Forwarded-For`, `Forwarded`, `X-Real-IP` and the
  CDN ones) only ever refuse ([Local network only](#local-network-only)), and a request carrying one is no request of
  this machine for the native file dialog and the token's rotation. Point the proxy at the HTTPS
  port (trusting `cert.pem`), and let it pass the browser's `Host` (nginx: `proxy_set_header Host
  $http_host;`) with that name in `allowed_hosts`.
- To keep everything on this machine (Blue Iris on the same PC), set `"bind_address": "127.0.0.1"`
  (or `--bind-address 127.0.0.1`); it applies when the process restarts.

#### Library folders: config file or command line only

`download_dir`, `onnxruntime_dir` and `openvino_dir` decide which shared libraries the service
loads, and a loaded library runs with the service's rights, so anyone who reached the admin pages
could otherwise run their own code as the service. The Config page shows
the three read-only, and `POST /config` refuses a changed value. To change one, edit the config
file (`--onnxruntime-dir` and `--openvino-dir` work too; `download_dir` has no flag), then restart.
`onnxruntime_dir` must be a folder: a file there is refused and the search goes on, while
`ORT_DYLIB_PATH`, which only whoever controls the service can set, may name a file.

#### Commands run as administrator or root

The service's account can write the folders the service downloads runtimes and tools into
(`<data root>/openvino`, `<data root>/onnxruntime` with `cuda-libs`, `<data root>/tools`), so a
command that loads those libraries or runs those programs with administrator rights would run code
that account could have changed. Each command line command is therefore one of two kinds:

- **Loads nothing** (`admin-token`, `user`, `setup-code`, `tls-fingerprint`, `tls-regenerate`,
  `hf-login`, `hf-logout`, `service ...`, `repair-index`, `list-models`, `add-model`,
  `download-models`, `setup-openvino`, `setup-onnxruntime`, `fetch` without a model export,
  `list-resources`, `diagnostics`, `benchmark --list-datasets`,
  `train capability|estimate|prepare|classes|list|remove-env`): runs anywhere, elevated or not. It
  loads no runtime and starts no tool; of the system libraries it loads only the GPU drivers'
  (the NVIDIA driver and NVML, DXGI), and it looks for a CUDA toolkit by its files only (so does a
  command that only runs tools, such as `fetch --resource model:<name>`). Such a command that ever
  reached a runtime load or a tool start stops with an "internal error ... must never" message:
  that is a bug, please report it.
- **Loads the runtimes or runs the tools**: the console server (`blue-onyx-prism` with no command),
  `list-devices`, `benchmark` and `blue-onyx-prism-benchmark`, `fetch --resource model:<name>`,
  and the `train` jobs (`run`, `retry-export`, `import`, `autolabel`, `overlaps`, `refine`). Run
  elevated (Windows: an elevated prompt or SYSTEM; Linux and macOS: root, `sudo`), it first checks
  the folders it would load from or run in, and each must be changeable by administrators and this
  account only (Windows: Administrators, SYSTEM, TrustedInstaller and your own account; Linux and
  macOS: owned by root or you and writable by neither group nor others). The runtime folders and
  `tools` are checked whole: the folder, everything in it and every folder above it; so is a
  failed run's `work` folder before `train retry-export` (the exporter unpickles the checkpoint
  kept there). A system CUDA folder is checked with the files directly in it, and the training
  folder (`train` jobs; it holds data) itself, both with the folders above. Above the checked
  folder, sticky folders such as `/tmp` may be writable by all, and under `sudo` folders owned by
  the user who ran `sudo` count as yours, and on Windows a drive root (`C:\`) may give others
  the right to delete it (Windows never deletes or renames one; some PCs give Authenticated Users
  Modify on `C:\`); a folder above that is a link (a junction or symbolic
  link) must also be one only those accounts can change. A folder that does not exist yet is
  judged by the folder it would be made in, which no one else may write (a sticky `/tmp` too).
  Otherwise it refuses before it starts, naming the folder and who else can change it; each load
  checks the folder it actually loads from (the OpenVINO library the runtime finder picks
  included). The console server checks its runtime folders before it starts; a job of its that
  would run the tools from a folder others can change is refused when it starts.

  Such a run also leaves a downloaded update waiting beside a runtime, and an install a crash set
  aside, for the next start of the service or of a command run without those rights; reads no
  compiled-model cache (OpenVINO's model cache, TensorRT engines: it compiles each model again);
  and on Windows searches only the system's own folders (System32, the Windows folder, `Wbem`,
  Windows PowerShell), the runtime folders it checked and each CUDA, cuDNN or TensorRT folder once
  it passed for programs and libraries named without a folder, and gives a tool it starts the
  system folders alone. It still finds a system CUDA, cuDNN or TensorRT install through the `PATH`
  it started with (never in System32 or the Windows folder); each such folder is checked with the
  files in it, and one that others can change is skipped with a warning (the search goes on). A
  folder `CUDA_PATH` names that others can change is refused instead.

When an elevated command is refused, use one of these instead:

- the web UI, where the service does the work as its own account: the Config page's device
  dropdown (what can run here and why), the Benchmark pages, the Train area, *Resources*;
- the command without administrator rights: on Linux and macOS as the service user (`sudo -u
  blueonyx ...`, macOS `sudo -u _blueonyx ...`); on Windows from a prompt that is not elevated,
  with a config of its own (LocalService cannot be signed in to);
- a runtime in a folder only administrators and you can change, named with `openvino_dir` /
  `onnxruntime_dir` in the config (`--openvino-dir` for `list-devices`), or a config whose
  `download_dir` is such a folder. The Linux archive install (`install_systemd.sh`) points
  `openvino_dir` and `onnxruntime_dir` at the bundled runtimes under the root-owned install folder;
  the deb and rpm packages do not (the service downloads its runtimes into the data root).
- `cuda-libs` cannot be named: it is always `<data root>/onnxruntime/cuda-libs`. An elevated
  command that would load ONNX Runtime with it there is refused; install CUDA 12 and cuDNN 9
  system-wide and remove `cuda-libs`, or use one of the ways above.

The Windows service and a service running as its own account (systemd, launchd, Docker's default
user) are never refused: they are not elevated, or (the Windows service executable) are not
checked. A container run as user 0 (`--user 0`, `user: "0"`) is root and is checked: the image's
OpenVINO (`/opt/intel/openvino`, installed by the base image as root) and `/app/onnxruntime` (made
by the image build as root) pass while root owns them and neither group nor others may write them;
`/app/data` and what the service put there belong to the image user, so `/app/data/onnxruntime/
cuda-libs`, if there, and any job's tools in `/app/data/tools` are refused. Run the container as its
image user, the default.

What the check cannot see: on macOS, ACL entries (`chmod +a`) can let other accounts write a folder
whose mode bits say otherwise, and only the mode bits and owner are read. Under `sudo`, folders
above the runtime that belong to the user who ran it are trusted as yours, so a person allowed only
a narrow `sudo` rule who owns a folder above a runtime could change what root loads from it; give
such accounts no folder above the runtimes, or run the command as root itself.

### Using it from a phone

The web UI works on a phone or tablet on the same local network, with no app to install.

1. Open `https://<server address>:32169/` (the `https_port`; `blue-onyx-prism tls-fingerprint` on
   the server lists the addresses). The browser warns about the self-signed certificate, as on a
   computer ([HTTPS](#https)): before going on, compare the SHA-256 fingerprint the phone shows
   with the one `blue-onyx-prism tls-fingerprint` prints on the server (with `--config <file>`
   for the service's config). iOS Safari: **Show Details**, then view the certificate; Android
   Chrome: the warning icon in the address bar, then the certificate. Installing the certificate
   on the phone so it stops warning is untested, and a later change may cover it.
2. Sign in ([Signing in](#signing-in)). The usual session rules apply: an hour without use, 12
   hours at most.
3. **Add to Home Screen** (iOS Safari: Share, then *Add to Home Screen*; Android Chrome: the menu,
   then *Add to Home screen* or *Install app*). It opens as an app named Prism with the service's
   icon and no address bar. It keeps its own cookies, so it signs in on its own, apart from the
   browser; if it shows the certificate warning, check the fingerprint the same way. The footer's
   JSON links are hidden there, since a raw JSON page would leave no way back.

If a session ends while you work, a sign-in dialog opens over the page and keeps it, edits
included; once you have signed in, the page goes on where it was.

**Review with a finger.** Tap a box to select it; drag its handles to resize it, or inside it to
move it. Pinch to zoom, and drag with two fingers to pan. Turn on **Draw** to add a box: drag it
out, or tap two opposite corners. **Redraw** sets the selected box's corners with the next two
taps. **View** holds zoom in and out, *Show the overview* (the whole frame over the frame while zoomed; off at
first, so the frame takes the width), *Hide boxes*, *Labels*, *Spotlight*, *Enhance*, the *Brightness* and
*Contrast* sliders, *Label size* (the boxes' tags), and *Reset image*. Under 900 px wide the frame comes first,
the box list under it, and the bar at the screen's foot holds the selected box's six answers (Yes, No, *Real,
parked*, *It's a…*, Unsure, *Too small*) under one line naming the box; once every box is decided it holds *Save &
next* instead.

## Running as a service

Once installed, control the background service with the same binary:
`blue-onyx-prism service status` prints the state (`running`, `stopped`, `starting`, `stopping`,
`not installed`) and exits 0 when it is running, 3 otherwise, so scripts can test it. Starting and
stopping need administrator rights: run `sudo blue-onyx-prism service start|stop|restart` on macOS
and Linux, or `blue-onyx-prism service start|stop|restart` from an administrator terminal on
Windows. The command waits until the service has actually started or stopped (up to 75 s for a
start and 85 s for a stop) and prints the result. It drives the platform's own service manager (the Windows service
`BlueOnyxPrismService`, the launchd daemon `com.blueonyx.prism`, the systemd unit
`blue-onyx-prism`), so `sc`/`services.msc`, `launchctl` and `systemctl` keep working as before.
On macOS `stop` unloads the daemon until the next `start` or reboot; on Linux and Windows the
service's start type is unchanged, so it starts again at boot. On Windows and macOS the tray /
menu bar icon (`blue-onyx-prism-tray`) does the same from a menu.

**Stopping.** A stop (Ctrl-C, SIGTERM, `service stop`, an OS shutdown) tells everything at once:
a running training, auto-label or model export ends its processes and keeps its checkpoint
(retry it later), a benchmark is cancelled, and Blue Iris requests in flight get up to 10 s to
finish before their connections are closed. The process then ends within 60 s even when a model
is still compiling on the GPU: past that it ends its own child processes, writes the last log
lines and exits with code 1 (the log says what was still running). A second Ctrl-C exits at once
the same way. The service managers wait 75 s before they kill it (systemd `TimeoutStopSec`,
launchd `ExitTimeOut`, Docker `stop_grace_period`, the Windows preshutdown timeout), so its own
end always runs; keep that if you edit the unit, plist or compose file.

**Windows** (elevated PowerShell, from the archive extracted as administrator into a folder only
administrators can change, such as `C:\Program Files\Blue Onyx Prism`):

```powershell
.\scripts\install_service.ps1        # service BlueOnyxPrismService, auto start, auto restart, firewall rules (local subnet; Domain and Private networks)
.\scripts\install_service.ps1 -CheckOnly   # only the checks below; changes nothing, needs no administrator rights
.\scripts\install_service.ps1 -DataRoot D:\BlueOnyxPrism   # another data root (default %ProgramData%\BlueOnyxPrism)
.\scripts\uninstall_service.ps1      # remove the service; the data root and the program stay (it prints how to delete them)
```

**Where the data lives.** The service starts with
`--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json`, the MSI's data folder
under the same rule (`-DataRoot` names another, which must also pass the name rule of the folders
the config names below: never in the Windows folder, Program Files, ProgramData or any profile Windows lists): its config, downloads, models, logs, cache,
accounts and HTTPS key, and by default the dataset and training runs are all there, and the install
dir holds only the program (the service gets no permission on it). The config's `download_dir` must
be the data root and it must name a `cache_dir` (without one the service caches beside its exe);
a new config made at the first start does both. The console `blue-onyx-prism.exe` looks
for a config next to itself, so pass that `--config` to work on the service's config (stop the
service first). The MSI and the archive's script exclude each other: the script refuses while the
MSI is installed. A data root that gives LocalService permissions is refused, because
LocalService is shared with Windows services that keep running. Every file and folder in an
existing data root is checked too (a line every 10,000 entries; paths of any length), never
entering a link: no junction or symbolic link anywhere in it except inside `tools` (uv's caches and
environments), and no permission entry of its own for another account than Administrators,
SYSTEM, TrustedInstaller, the administrators' own accounts and the service (OWNER RIGHTS only
reading permissions, CREATOR OWNER only for what is made inside), no inherited entry letting
another account change it (a file moved in keeps the entries it had), no NULL DACL and no
conditional entry. What the MSI, the script and the service write passes. An MSI install from
before the service had its own account left LocalService on folders with permissions of their
own, such as `auth\tls`: use a new `-DataRoot`, or have an administrator remove those entries (the
message names the first ones found; `icacls <path> /reset` makes one inherit the data root's). A
folder or permissions the script cannot read refuse too. `-Account` LocalService or
NetworkService is refused for the same reason (accounts Windows services share).

**Upgrading an archive install.** An earlier version of the script kept the config and the data
beside the exe, in a folder the old service could write, so neither the program nor anything else
there is trusted any more, and this version moves nothing out of it (the old service's account
could redirect a move made as administrator). The script refuses before any change when the
install dir, or the folder of the exe the installed service runs, holds a
`blue_onyx_prism_config*.json` or a `models`, `dataset`, `auth` or `training` folder with anything
in it (empty ones, such as the archive's own `models`, do not count). A config alone beside the
program with no service installed is most likely from running `blue-onyx-prism.exe` without
`--config`: move it away, or follow the steps below if it is from an earlier install. The
installed service's command line is read only when it is the full path of an `.exe` with its drive
in double quotes, with no `%`, optionally followed by arguments; any other is refused (copy what you
want to keep from its folder as below, then remove the service as administrator with
`sc.exe delete BlueOnyxPrismService`). Upgrade by hand:

1. As administrator, stop and remove the old service: run `scripts\uninstall_service.ps1` from the
   old folder (or `net stop BlueOnyxPrismService`, then `sc.exe delete BlueOnyxPrismService`). It
   keeps the old folder and its data.
2. Extract the new release to a new folder (for example `C:\Program Files\Blue Onyx Prism`, as
   administrator) and run its `scripts\install_service.ps1 -NoStart`, which makes the data root
   (`%ProgramData%\BlueOnyxPrism`, or `-DataRoot`) and leaves the service disabled: it runs as the
   same account the old one did, which can still change the old folder, so it must not start (at
   a reboot, say) while you copy from there. If the old service ran as another account (the
   refusal names it), deal with it first: a named account, disable it (`net user <name>
   /active:no` for a local one) and sign it out everywhere, so none of its programs runs while you
   copy; LocalService (or NetworkService), which Windows services that always run share, take the
   old folder from it as administrator, `icacls "<old folder>" /setowner *S-1-5-32-544 /t /c /l`
   then `icacls "<old folder>" /remove *S-1-5-19 /t /c /l` (`*S-1-5-20` for NetworkService), and
   copy only if both report no failure.
3. Check that `sc.exe query BlueOnyxPrismService` says `STOPPED`. Then, as yourself (an
   administrator), copy what you want to keep from the old folder into the data root with
   `robocopy`; `/XJD /XJF` skip every junction and symbolic link, to folders and to files, so
   nothing the old service's account linked there is copied or followed (an exit code below 8 is
   success):

   ```powershell
   robocopy "<old folder>\dataset"  "<data root>\dataset"  /E /XJD /XJF
   robocopy "<old folder>\models"   "<data root>\models"   /E /XJD /XJF
   robocopy "<old folder>\training" "<data root>\training" /E /XJD /XJF /XD work
   ```

   A run's `work` folder holds scratch files and a failed run's checkpoint (retry the export before
   upgrading if you want it). Then copy the config to
   `<data root>\blue_onyx_prism_config_service.json` and read it: set `download_dir` to the data
   root (without one the service would keep its data beside the program, which is refused),
   `cache_dir` to `<data root>\cache` and `log_path` to `<data root>\logs` (a relative value, or
   no `cache_dir` at all, names the program's folder, where the service gets no permission; without
   `log_path` the service writes no log file), change a relative `save_image_path`, which named
   the old folder, change `models[].path`, `models[].classes` and `training.datasets` that name
   files in the old folder to the copies in the data root (a file or folder the service reads
   outside the install dir and the data root must be in a folder only administrators and the
   service can change, never in a profile, or the next step refuses it, naming the key), and
   check the keys only the file sets
   (`download_dir`, `allowed_networks`, `detection_clients`, `tls_cert_path`, `tls_key_path`,
   `onnxruntime_dir`, `openvino_dir`). Keys are written as the README names them (the service
   reads `cache_dir`, never `Cache_Dir`; the script refuses another case). What
   you copy inherits the data root's permissions. Never copy `openvino`, `onnxruntime`, `tools`,
   `cache` or `auth`: the service downloads or rebuilds the first four (a download over 500 MB,
   such as the CUDA libraries or the training environment, needs `allow_large_downloads` or
   `blue-onyx-prism --config <data root>\blue_onyx_prism_config_service.json fetch --for-config
   --allow-large`; a gated model needs `hf-login` again), and sign-in data is not carried over.
4. Run `scripts\install_service.ps1 -NoStart` again: it checks every folder and file the copied
   config names. `openvino_dir` and `onnxruntime_dir` outside the install dir and the data root
   must pass the data root's rule and be in no profile, the other folder keys (`models_dir`,
   `cache_dir`, `save_image_path`, `log_path`, `collect.dir`, `collect.review_dir`,
   `training.dir`) the rule below, `models[].path`, `models[].classes`, `tls_cert_path`,
   `tls_key_path`, `training.datasets` and `benchmark.datasets` folders the rule for what the
   service reads (below), `download_dir` must be the data root and `cache_dir` must be there. It
   also walks the data root (see "Where the data lives"): a junction or symbolic link a copy made
   some other way brought along is refused. Fix what it names and run it again until it passes;
   the service stays disabled.
5. Delete the old folder, before the service first starts, with the new release's link-safe
   delete, which removes a link as the link and never what it points to (a delete by path, such
   as `Remove-Item` or `rd /s`, could be sent elsewhere by a link the old service's account made):
   `& "<new folder>\blue-onyx-prism-service.exe" --remove-data-folder "<old folder>"`. If it
   cannot delete everything, run the same command again; never delete the rest by hand.
6. Create your account again, as administrator, with
   `blue-onyx-prism.exe --config <data root>\blue_onyx_prism_config_service.json user add <name>`;
   the service makes a new HTTPS certificate and API token too, so scripts need the new token and
   browsers warn once about the new certificate.
7. Run `scripts\install_service.ps1` without `-NoStart`: after the same checks it sets the service
   to start automatically and starts it.

The script checks first and changes nothing when a check fails (the rule of the MSI's data folder,
`scripts\data_folder.ps1`; the message names the folder and the reason). `-InstallDir` and
`-DataRoot` must be full paths with their drive, written with their full names (not short 8.3
ones). The install dir is never in the users' profiles (`C:\Users`, the folder Windows keeps
them in, or any profile Windows lists, wherever it lives): the walk below trusts the administrators' own accounts, and a profile is its user's to
change. The install dir must be a real folder (no junction or link) owned by Administrators, SYSTEM, TrustedInstaller or an
administrator, and nobody else may be able to write to it: the service runs its exe and the DLLs
shipped beside it (the Visual C++ runtime) from there, so a folder in a user profile or straight
under `C:\` (every signed-in user may write there) is refused, while one an earlier run of the
script set up passes. Everything below it is checked too: no junction or link, no owner other than
those accounts, no permission entry letting another account write (an inherited one counts: a
folder made under `C:\` and moved in keeps the Modify every user had there), no exe or DLL with a
second name (a hard link) and no file with a name outside it. The script runs the service's exe
only after the install dir has passed these checks and got its permissions.
The OpenVINO and ONNX Runtime DLLs are loaded from `<data root>\openvino` and
`<data root>\onnxruntime` (downloaded there), or from the folder `openvino_dir` / `onnxruntime_dir`
names, which outside the install dir and the data root must pass the data root's rule and be in
no profile (an administrator's own programs could put DLLs in one). A file or folder the service
reads that the config names (`models[].path`, `models[].classes`, `tls_cert_path`,
`tls_key_path`, `training.datasets`, `benchmark.datasets` folders) outside the install dir and the
data root must be in no profile, and its folder must exist (a missing one, such as `C:\blue-onyx`
once deleted, could be made by anyone), be owned by Administrators, SYSTEM, TrustedInstaller or an
administrator, let nobody but those and the service write, and have no folder above it another
account could rename; a file there must be no link and writable only by them. No folder above the install dir or the data root may let another account rename or delete
it. The data root must be on a local NTFS or ReFS drive (exFAT and FAT keep no permissions), and
neither the install dir, in it nor above it, and it must hold no `blue-onyx-prism-service.exe` or
`scripts` folder (that is a program folder). One that exists must be owned by Administrators, SYSTEM
or an administrator, have a protected DACL and let nobody but those and the service write; rename
one that does not (for example to `<name>.old`), run the script again, which then makes the folder
with those permissions, and copy back what you trust. `auth`, `tools\hf` and the folders the config
names must not be junctions or links. A `models_dir`, `cache_dir`, `save_image_path`, `log_path`,
`collect.dir`, `collect.review_dir` or `training.dir` in the install dir is refused, and one outside the data root
gets Modify, so it passes the data root's rule too: never a drive root or anything in the
Windows folder, Program Files, Program Files (x86), ProgramData or a profile (`C:\Users`, or any
profile Windows lists, wherever it lives;
for example the all-users StartUp folder, which every logon runs, or a vendor's ProgramData plug-in
folder), never a path through a folder named `AppData` or `Start Menu`, nor one written with a
short (8.3) name or a trailing dot or space; no folder above it another
account could rename; and, when it exists, owned by Administrators, SYSTEM or an administrator with
nobody else able to write to it and either empty, which the script then protects, or with
permissions of its own (a protected DACL, as the data root) that already give the service Modify on
what is inside (an allow entry that files and folders inherit, with at least Modify: the grant an
earlier run gave it). One that holds files without that grant (a folder that inherits, such as
`C:\inetpub\wwwroot`, an administrators' folder a scheduled task runs from, or one whose entry for
the service is read-only or a deny) is refused, naming the key: the grant would hand the service everything in it, so name a
new or empty folder. A missing one is made with Administrators, SYSTEM and the service only. None of them may be the
install dir or the data root, or a folder above them, nor in `<data root>\auth` or
`<data root>\tools\hf`, which keep permissions of their own. One inside the data root follows its
rule, and no folder from there down to it may be a junction or link. Every
path must be a plain drive path (`D:\...`): no `\\?\`, `\\.\` or `\??\` prefix, no network path, no
`:` after the drive letter and no leading `\` or `/` without one (`\ProgramData\x` names a folder on
the drive of whichever program reads it, so the script could check one folder and the service use
another), no space at either end and no control character.
A reinstall needs the service stopped first (`net stop BlueOnyxPrismService`): the script refuses
while it runs, then waits up to 60 s for every process of the service to end (any process running
as `NT SERVICE\BlueOnyxPrismService`, and `blue-onyx-prism-service.exe` running as the account the
service runs or ran as) and refuses while one is left, so nothing of the service changes the
folders while they are checked and their permissions written.
A failure after the checks (sc.exe, icacls) is not undone, and the old service may already be
removed: fix the cause and run the script again. With `-NoStart` the service stays disabled.

The service runs as the virtual account `NT SERVICE\BlueOnyxPrismService`, not LocalSystem. The
script sets the install dir's ACL to exactly Administrators and SYSTEM full control, Users read and
execute, and an OWNER RIGHTS entry that leaves an owner only reading permissions (the service gets
nothing there), resets every file and folder below it with permissions of its own to inherit that
(a failure stops the script with the service disabled), and gives the data root the MSI's DACL: the service's SID
Modify on what is inside but not DELETE on the folder itself, an OWNER RIGHTS entry that leaves an
owner only reading permissions, and Users read on the files directly in it (the tray reads the port
from the config); `auth` and `tools\hf` get protected DACLs of their own. A `models_dir`,
`cache_dir`, `save_image_path`, `log_path`, `collect.dir`, `collect.review_dir` or `training.dir`
outside the data root gets Modify; one set later needs
the same grant (run the script again, which checks it first, or
`icacls <dir> /grant "NT SERVICE\BlueOnyxPrismService:(OI)(CI)M"` on a folder that passes the rule
above).
If GPU access fails under the virtual account, reinstall with `-Account LocalSystem` (full control of
the machine) or `-Account DOMAIN\user` (you are prompted for the password; the account needs the
"Log on as a service" right). `-Account` LocalService or NetworkService is refused: Windows
services that always run share those accounts. The service token carries the service SID (`sc.exe sidtype
unrestricted`, so the grants above apply under any account) and only `SeChangeNotifyPrivilege`
(`sc.exe privs`: every other privilege is removed, LocalSystem included). The script raises the
machine-wide `ServicesPipeTimeout` to 600000 ms (applies after a reboot; a larger value is kept) so
the first start can compile models; it records the previous value and `uninstall_service.ps1`
restores it. It also sets the service's preshutdown timeout to 75 s
(`blue-onyx-prism-service.exe --set-preshutdown-timeout`, elevated), so an OS restart waits for
the service's stop instead of Windows' default 10 s. A reinstall fails with a clear message, instead of half-registering the service,
when services.msc or Event Viewer keeps the old one open. INFO and above go to the Application event log (source
`BlueOnyxPrism`): at most one INFO or WARN line per log statement per 10 s, every ERROR, never a model
export's child-process output. With `log_path` every line goes to files.

**Linux** (systemd):

```sh
sudo cp -r blue-onyx-prism-<version>-linux-x86_64 /opt/blue-onyx-prism
sudo /opt/blue-onyx-prism/scripts/install_systemd.sh      # creates user blueonyx (render, video groups)
journalctl -u blue-onyx-prism -f
sudo /opt/blue-onyx-prism/scripts/uninstall_systemd.sh    # stop and remove the unit, keep the data (--purge: also data and user)
```

Re-running `install_systemd.sh` after copying a new release over `/opt/blue-onyx-prism` restarts the
service on the new binary.

The program in `/opt/blue-onyx-prism` stays owned by root. The service user `blueonyx` writes only
to `/var/lib/blue-onyx-prism`: the config (`blue_onyx_prism_config.json`), models, cache, downloads,
`benchmark.json` and the model-export tools. The script seeds that config with `download_dir` and
`cache_dir` pointing there and with `openvino_dir` / `onnxruntime_dir` pointing at the bundled
runtimes. Runtimes named that way are never downloaded or replaced by the service; to use another
ONNX Runtime flavor (CUDA), remove `onnxruntime_dir` from the config, and the service downloads
it into `/var/lib/blue-onyx-prism`. An existing `/opt/blue-onyx-prism/blue_onyx_prism_config.json`
and `models/` are copied over on the first install. Run other commands against that config as the
service user, e.g. `sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config
/var/lib/blue-onyx-prism/blue_onyx_prism_config.json fetch --for-config`.
On Linux the program limits glibc to two malloc arenas and fixes its mmap threshold at 8 MiB (so large
buffers go back to the system when freed) unless `MALLOC_ARENA_MAX`, `MALLOC_MMAP_THRESHOLD_` or
`GLIBC_TUNABLES` already set them; the unit and the Docker image set the same values, which a change there overrides.
The unit is sandboxed (`ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, `NoNewPrivileges`,
`DevicePolicy=closed` with only `/dev/dri`, a system-call filter); `deploy/blue-onyx-prism.service`
explains each line, which ones to relax for NVIDIA (`DeviceAllow` lines to uncomment) and where to
add a `save_image_path` or `log_path` outside `/var/lib/blue-onyx-prism` (`ReadWritePaths=`).

**macOS** (launchd):

```sh
sudo cp -r blue-onyx-prism-<version>-macos-aarch64 /usr/local/blue-onyx-prism
sudo /usr/local/blue-onyx-prism/scripts/install_launchd.sh   # KeepAlive; runs as _blueonyx
sudo /usr/local/blue-onyx-prism/scripts/uninstall_launchd.sh # unload, remove the daemon and the program dir, keep the data (--purge: also data, logs, account; --keep-program: keep the program dir)
```

The daemon runs as the hidden role account `_blueonyx` (created by the script, UID below 500). The
program in `/usr/local/blue-onyx-prism` stays owned by root; the daemon writes only to
`/usr/local/var/blue-onyx-prism` (config, models, cache, downloads; seeded like the Linux one) and
`/var/log/blue-onyx-prism`, where `log_path` writes daily files (the newest 14 are kept).
stdout/stderr go to `/var/log/blue-onyx-prism/stdout.log`, rotated by
`/etc/newsyslog.d/blue-onyx-prism.conf`.

**Docker** (Linux, Intel GPU through `/dev/dri`; image based on `openvino/ubuntu24_runtime`):

```sh
cd deploy && mkdir -p cache config
RENDER_GID=$(getent group render | cut -d: -f3) docker compose up -d --build
```

Create `cache` and `config` yourself as above: the container runs as the image's non-root
`openvino` user, and a directory docker creates for a missing bind mount is owned by root. If your
user's uid differs from the image user's (`docker run --rm --entrypoint id blue-onyx-prism:latest`
prints it), either `sudo chown -R <uid>:<gid> deploy/cache deploy/config` or set `user: "<uid>:<gid>"`
(the directories' owner) in `deploy/docker-compose.yml`. The entrypoint checks this and exits with
the uid in the message instead of starting with a config it cannot save.

The compose file runs the container with a read-only root filesystem (`read_only: true`, a tmpfs at
`/tmp`, `no-new-privileges`, all capabilities dropped). The service writes only to its volumes:
`config` (the config file and `benchmark.json`), `cache`, `models` and the named volume `data` at
`/app/data`, which the shipped config names as `download_dir` (web UI downloads, benchmark datasets,
the model-export toolchain). A config created by an older image has no `download_dir`: add
`"download_dir": "/app/data"` to it (the entrypoint warns until you do). The entrypoint needs no
network; the image's default config has `auto_download: false`.

The image contains IPcam-general; the compose file mounts it through the named volume `models`
(at `/app/models`), so it is there on first start. To bring your own models, replace
`models:/app/models` in `deploy/docker-compose.yml` with `./models:/app/models`, put the files in
`deploy/models` and name them in `deploy/config/blue_onyx_prism_config.json` (copied there from
`deploy/docker-config.json` on first start; edit it, then `docker compose restart`).

The compose file publishes both ports on the host's loopback only (`127.0.0.1:32168:32168` for
HTTP, `127.0.0.1:32169:32169` for the HTTPS web UI; the certificate lives in the `data` volume, and
`docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json tls-fingerprint`
prints its fingerprint). Inside
Docker every client, the host's browser included, arrives from the bridge network, so the web UI
is behind sign-in like everywhere ([Signing in](#signing-in)). On the first start the log says no
account exists yet; get the setup code with
`docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json setup-code`
and open `https://127.0.0.1:32169/setup` on the host. The accounts, the API token
(`... admin-token`) and the certificate live in the `data` volume, so they survive a new container.

- Blue Iris on another machine: publish 32168 on a LAN address of the host instead of `127.0.0.1`
  in `deploy/docker-compose.yml` (`"192.168.1.10:32168:32168"`, never all interfaces): detection is
  then reachable from the LAN (the image's config sets `"detection_clients": "lan"`).
- The web UI from your PC: publish 32169 on a LAN address of the host the same way, or use an SSH
  tunnel (`ssh -L 32169:127.0.0.1:32169 <docker host>`, then open `https://127.0.0.1:32169/`).
  Docker's proxy hides the client's address (see [Local network only](#local-network-only)), so
  the published binding is the gate; passwords and the lockout still apply.

The container's health check polls `/v1/status` (`docker ps` shows `healthy` once a model can serve; a
second model still downloading or compiling does not make it unhealthy).
The image starts the service under `tini`, which reaps the processes a cancelled export or
training leaves, and the compose file gives a stop 75 s (`stop_grace_period`); with plain
`docker run` / `docker stop`, pass `--stop-timeout 75` / `-t 75`, since Docker's default 10 s cuts
the service's own stop short.

## HTTP API

Every route, with its fields and answers: [HTTP API reference](docs/reference/http-api.md).

## Benchmark

```sh
blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --repeat 50 --warmup 5
blue-onyx-prism-benchmark --model models/yolo26s.xml --family yolo26 --device GPU --compare-cpu --json
blue-onyx-prism-benchmark --model models/IPcam-general.onnx --family yolo5 --all-devices
```

`blue-onyx-prism-benchmark` takes the same flags as `blue-onyx-prism benchmark` (see
[Per-model devices and benchmarking](#per-model-devices-and-benchmarking)). `--device` takes any device
spec and `--all-devices` benchmarks every runnable option for each model (grades, agreement,
recommendation, `benchmark.json`). Flags: `--model`, `--family`, `--device`, `--all-devices`, `--apply`,
`--apply-threshold`, `--threshold-objective`, `--threshold-search` (with `--tag`, `--class`, `--search-model`,
`--search-device`, `--iou`),
`--report <file.html|.md>`, `--no-save`, `--force-cpu`, `--image` (one file), `--dataset` (repeatable),
`--images <dir>`, `--gt`, `--max-images`, `--no-image-cap`, `--list-datasets`, `--reference-model`, `--accuracy-weight`,
`--repeat` (timed runs per image; 100 for a single image), `--warmup`, `--compare-cpu` (also runs on CPU
and diffs detections image by image at one threshold, so saved device profiles are not counted as differences), `--cache-dir` (`""` disables), `--threads`, `--classes`, `--min-confidence`,
`--config` (enabled models from the config when no `--model`), `--json`, `-v`.
If GPU latency is not clearly below CPU latency, the GPU was probably not used (check the log) or
the FP32 path is active.
Like a run from the web page, the command line benchmarks at most 2000 images in total (spread over the
datasets, with a warning when it cuts); `--no-image-cap` lifts that for a deliberate large run, which holds
every result in memory until it ends.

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
licences, the dataset layout and the MPS results: [docs/TRAINING.md](docs/TRAINING.md). A run stops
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

```sh
test-blue-onyx-prism                                   # embedded sample image -> /v1/vision/detection
test-blue-onyx-prism --model ipcam-general --image cam.jpg --min-confidence 0.4
test-blue-onyx-prism --repeat 50 --parallel 4          # latency summary (client, inferenceMs, processMs)
test-blue-onyx-prism --list                            # /v1/vision/custom/list
test-blue-onyx-prism --save out.jpg                    # annotated copy of the image
```

Also `--url` (default `http://127.0.0.1:32168`; another machine's address needs this one in that
server's `detection_clients`) and `--interval-ms`. Exits non-zero if any
response has `success: false` or a non-200 status. The open-loop mode (`--rate R --duration S`)
samples the server's memory from `/prometheus`, which needs the metrics token (or the API token)
over HTTPS: `--https-port` (default 32169) with `--token-file <file>` (`-` reads it from stdin:
`blue-onyx-prism admin-token --metrics | test-blue-onyx-prism --token-file - ...`; never a value
on the command line, where `ps` shows it), or `--config <the server's config>` to read the metrics
token (the API token while there is none) and pin the certificate from its files (`--cert <pem>`
names the certificate; `--insecure` accepts any,
for throwaway test servers only).

## Troubleshooting

- **GPU not used / `executionProvider` says CPU:** the log prints the available devices. On Windows
  install the current Intel graphics driver; on Linux install `intel-opencl-icd` and make sure the service
  user is in the `render` group (`ls -l /dev/dri`). If the GPU still fails the service falls back to
  CPU and reports `OpenVINO CPU (fallback)`. Under Windows services try `-Account` (see above).
- **First start is slow:** GPU kernels are compiled once (20-60 s per model) and cached in `cache/`;
  keep that directory. The Windows service reports Running as soon as its HTTP port is bound; models
  compile after that (`/v1/status` says when they are ready).
- **Port 32168 already in use:** the start-up error names the program that holds the port when the OS
  tools can tell (`netstat` / `tasklist` on Windows, `lsof` or `ss` elsewhere), e.g. a CodeProject.AI server
  still running. Stop it or set another `port`. The Windows service retries for 60 s, then stops with
  service-specific exit code 3 (4: another start failure, such as a config it cannot read; 1: the server
  thread ended unexpectedly, the panic is in the log), so its recovery actions restart it.
- **Collecting diagnostics for a bug report:** `blue-onyx-prism diagnostics [--out <dir>]` (pass the
  service's config with `--config <file>` before the subcommand), or `GET /v1/diagnostics` on this machine
  (admin), writes one zip: version and OS, devices, resources, the config, the newest 5 MB of the log files,
  metrics and a benchmark summary. It never holds camera frames, labels, datasets, model weights, the admin
  token or a Hugging Face token (their values are also scrubbed from every file). Camera names and file paths
  stay in it, because the config and the logs name them: look through it before posting it publicly.
- **macOS:** only the CPU plugin exists for OpenVINO on Apple silicon. `auto` uses CoreML through ONNX Runtime
  (run `setup-onnxruntime`); set `"device": "openvino:cpu"` if that is slower for your models. The log line
  `CoreML loads a rewritten copy (...)` shows the CoreML graph rewrite (see Hardware and device selection); `BOP_COREML_REWRITE=0`
  turns it off.
- **`ort:*` device shows as unavailable:** run `list-devices` for the reason. Usually `setup-onnxruntime` has not
  been run, or (NVIDIA) CUDA 12 / cuDNN 9 is not installed. A reason ending in `update onnxruntime-cuda ...
  and restart` means the installed CUDA build is older than the catalog's and has no kernels for the card
  (GTX 10-series needs 1.28+): press Update on the Config page's Resources card (or run
  `blue-onyx-prism fetch --resource onnxruntime-cuda`), then restart.
- **A CPU benchmark made the desktop unresponsive:** benchmarks of CPU devices run at below-normal priority
  (`benchmark.low_priority`, `benchmark --no-low-priority` to opt out) and CPU inference keeps one core
  free (`intra_threads` 0); ONNX Runtime's thread pools do not spin-wait between runs (`BOP_ORT_SPINNING=1`
  restores the default spinning).
- **cuDNN convolution search (measurement only):** CUDA sessions (`ort:cuda`, and the CUDA provider behind
  `ort:tensorrt`) use `cudnn_conv_algo_search` HEURISTIC, which avoids the memory peak of ONNX Runtime's
  exhaustive search at load. `BOP_CUDNN_CONV_ALGO_SEARCH=exhaustive|heuristic|default` replaces it for the
  whole process, to compare inference time and load memory; the log says so once. Unset (or an unknown
  value, which is warned about) keeps HEURISTIC. On a GTX 1070 Ti, EXHAUSTIVE gave the same inference time
  and memory peak as HEURISTIC for rf-detr-nano and dfine-s (docs/PRODUCTION_REVIEW.md).
- **ONNX Runtime CPU arena (measurement only):** `ort:cpu` sessions keep ONNX Runtime's CPU memory arena,
  which can hold up to about twice what a model's run needs. `BOP_ORT_CPU_ARENA=0` turns it off for the whole
  process (the log says so once), to compare private bytes and inference time; every run then allocates and
  frees its memory, which can cost time per detection. Unset (or any other value) keeps the arena.
- **GPU usage stays around 60 % with DirectML or CUDA:** Task Manager's GPU column shows the busiest engine
  and under-reports compute work; look at the *Compute_0* / *3D* engine graphs or `nvidia-smi dmon -s u`.
  The server runs two ONNX Runtime sessions per model on a discrete GPU (`ort_sessions`) so one request's
  compute overlaps the other's copy and NMS; Blue Iris sends one request per trigger, so 100 % is not
  expected, and the benchmark's timed runs measure latency one request at a time by design (compiled
  with the same sessions and in-flight requests as the service, `tuning` in its results); the
  optional burst test (`benchmark.burst`, `--burst`) measures it under several cameras at once,
  queue wait included. On an Intel iGPU
  Blue Iris' Quick Sync decode runs on the same GPU (the *Video Decode* engine in Task Manager): a
  benchmark on Windows records that engine's load during each device's run and says so beside the
  numbers when it was busy.
- **`Unable to find the openvino_c library`:** run `blue-onyx-prism setup-openvino` or set
  `openvino_dir` / `OPENVINO_INSTALL_DIR`. On Windows the release zip and the MSI ship the Visual C++ runtime next to the exe; a build of your own needs the Visual C++ redistributable.
- **Windows: crash with an illegal instruction (`0xC000001D`) on the first CPU inference:** on Xeons with AMX
  but no AMX-FP16 (Sapphire / Emerald Rapids, e.g. cloud VMs with a Xeon Platinum 8573C) OpenVINO's AMX kernels
  fault, so the service sets `ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16` (AMX off, AVX-512 kept) before OpenVINO loads.
  A value you set yourself is left untouched (for example `AVX512_CORE_AMX` to re-enable AMX).
- **Windows error 1053 / `ServicesPipeTimeout`:** the service did not report in time; reboot once after
  installing (the timeout registry value applies at boot).
- **Blue Iris shows `Unknown model`:** the name in the custom models field must match a configured model name.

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
the files elsewhere with `fetch --for-config` and copy them over (see [First run](#first-run)); the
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
