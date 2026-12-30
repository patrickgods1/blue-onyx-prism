# Devices and hardware

Which platforms Blue Onyx Prism runs on, which GPU or CPU each model runs on, and how to choose one. For
anyone setting up a machine or wondering why a model landed on a device.

## Quick path

1. See what this machine can run and what `auto` picks: `blue-onyx-prism list-devices`
   ([Checking what runs](#checking-what-runs)).
2. Install the runtime your GPU needs: the *Setup* column of
   [What `auto` picks per OS and GPU](#what-auto-picks-per-os-and-gpu).
3. Leave `device` at `auto` (the default), or set a device spec globally, per model or on the command line
   ([Device specs](#device-specs)).
4. On a Mac with an Apple GPU, read the [CoreML notes](#coreml-notes).

## Supported platforms

| Platform | Inference | Notes |
|---|---|---|
| Windows 11 x86_64 | Intel GPU (iGPU/Arc) + CPU | Primary target (tested); Windows service. Windows 10 22H2 should work but is untested. The Visual C++ runtime DLLs the program needs are shipped next to the executable. |
| Linux x86_64 | Intel GPU (`/dev/dri`) + CPU | Install `intel-opencl-icd`; user in the `render` group. systemd and Docker files provided. |
| macOS arm64 | CPU, CoreML | macOS 14 or later (ONNX Runtime's macOS library needs it). launchd daemon. No OpenVINO GPU plugin exists for Apple silicon; CoreML runs through ONNX Runtime. |

NVIDIA (CUDA/TensorRT) and DirectML devices use ONNX Runtime; see
[What `auto` picks per OS and GPU](#what-auto-picks-per-os-and-gpu).

## Hardware and device selection

`"device": "auto"` (the default) chooses a device per model. When compile or warm-up fails on one device it
tries the next candidate, and it always ends on the CPU.

### How `auto` ranks devices

1. **Discrete GPUs**, larger VRAM first, each with its runtimes in this order:
   - NVIDIA: `ort:cuda`, `ort:tensorrt`, then `ort:directml` (Windows);
   - Intel Arc: `openvino:gpu.N`, then `ort:directml`;
   - AMD / other: `ort:directml` (Windows).
2. **Integrated GPUs**: Intel via OpenVINO; DirectML on Windows for the others.
3. **Apple silicon** (CoreML).
4. **The CPU**: `openvino:cpu`, else `ort:cpu`.

Exceptions to the ranking:

- **NVIDIA GPU without CUDA kernels.** An NVIDIA GPU the ONNX Runtime CUDA build has no kernels for skips
  CUDA. The 1.32.0 CUDA 12 build covers:
  - Windows: compute capability 6.1 (GTX 10-series), 7.5, 8.6, 8.9 and 12.0;
  - Linux: 6.0 through 12.0 (10.0 excepted).

  `list-devices` and the device dropdown show the reason, and an installed older build that lacks the
  kernels is offered as an update.
- **TensorRT** 10 needs 7.5+ (Turing or newer).
- **Old NVIDIA driver.** A driver that cannot run CUDA 12 (older than R525) skips both CUDA and TensorRT.
- **Where such a card starts.** A card that skips CUDA (no kernels in the build, or a driver older than R525)
  starts at DirectML on Windows.
- **TensorRT only after CUDA.** TensorRT (`ort:tensorrt`, the first engine build takes minutes) follows CUDA
  in `auto` only when its libraries load, so it is tried only if CUDA fails.
- **NPU.** The NPU (`openvino:npu`) can be selected. `auto` does not rank it: it takes it only for a model
  whose benchmark results put it there ([Benchmark order](#benchmark-order)).
- **ONNX Runtime needs `.onnx` models.** An IR `.xml` model uses a sibling `<stem>.onnx` if present;
  otherwise its ONNX Runtime options are skipped.
- **A GPU that stopped answering.** When a GPU's driver stops answering (a stuck inference or warm-up), the
  model that was using it is loaded again on the next device, the CPU last, and stays there until the driver
  answers or the service is restarted. Another model already loaded on that GPU follows once a request of its
  own gets stuck. The model's row on Home says so meanwhile, and a banner does for the default model. The
  service does not try the GPU again before that, for a model or a benchmark, under any name (`ort:cuda:0`,
  `ort:tensorrt:0` and `ort:directml:N` on one card are one GPU). Once it answers, the service moves the
  models back by itself at its next try, usually within minutes. To try it at once, restart the service or
  program itself (*Restart server* on the web UI is not enough), or the machine if that does not help.
  - A model set to `openvino:npu` has no other device to go to and stays failed. If it had served before, the
    service keeps trying it, at most an hour apart, so it comes back by itself after the NPU answers; if its
    first load hung, restart the service.
  - Where OpenVINO lists a card that is not Intel's as `GPU.0`, a hang on `openvino:gpu` does not keep
    `openvino:gpu.1` from being tried, although it can be the same GPU. Write the number in every `device`
    there.

### Benchmark order

When `benchmark.json` (written by `benchmark` next to the config; see [Benchmark](benchmark.md)) has results
for a model, `auto` orders that model's devices by measured speed instead:

1. the devices `benchmark` would recommend (ran, agree with the CPU reference, as accurate as the best),
   fastest first. One that refused more than 5% of the requests of its
   [burst test](benchmark.md#burst-test) comes after the ones that kept up;
2. then the remaining options in the ranking above;
3. CPU last, also when it was the fastest or the only one that kept up. To run a model on the CPU, choose
   it as the model's device.

Results for a device that is gone or cannot run now are ignored. The file is read when the models are
(re)loaded. `list-devices` marks such a model's order "(benchmark order)".

### What `auto` picks per OS and GPU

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

The commands are in the [command line reference](../reference/cli.md) (`setup-openvino`,
`setup-onnxruntime`).

## Device specs

A device spec names one runtime and device:

| Spec | Runtime and device |
|---|---|
| `auto` | Ranked as above (the default) |
| `openvino:gpu[.N]` | OpenVINO, Intel GPU (index `N`) |
| `openvino:cpu` | OpenVINO, CPU |
| `openvino:npu` | OpenVINO, NPU (chosen by `auto` only from benchmark results) |
| `ort:cuda[:N]` | ONNX Runtime, NVIDIA CUDA |
| `ort:tensorrt[:N]` | ONNX Runtime, NVIDIA TensorRT |
| `ort:directml[:N]` | ONNX Runtime, DirectML (Windows) |
| `ort:coreml` | ONNX Runtime, CoreML (macOS) |
| `ort:cpu` | ONNX Runtime, CPU |

The old `GPU`, `GPU.N` and `CPU` still work and mean `openvino:*`.

A spec you set also has a fallback when the model fails to compile or warm up there (`src/backend/plan.rs`):
`openvino:gpu` falls back to `openvino:cpu`, and an `ort:*` device to the best CPU option (OpenVINO CPU, else
ONNX Runtime CPU). `openvino:cpu` and `openvino:npu` use just that device, with ONNX Runtime CPU only when
OpenVINO cannot run at all (its runtime missing).

Set it in one of three places:

- globally: the `device` key ([config reference](../reference/config.md));
- per model: `models[].device` ([Model entries](../reference/config.md#model-entries));
- for one run: `--device <spec>`.

## Checking what runs

```sh
blue-onyx-prism list-devices         # detected GPUs, runnable options with reasons, and the auto pick
curl --cacert cert.pem -H "Authorization: Bearer $(blue-onyx-prism admin-token)" \
  https://localhost:32169/v1/devices     # the same as JSON (API token over HTTPS, see Signing in)
```

The API token and HTTPS are described in [Network and accounts](network-and-accounts.md); the route is in
the [HTTP API reference](../reference/http-api.md#routes).

The Config page has a device dropdown ("Auto - currently: ...", then the runnable options, then those that
first need a download or a restart of the service, as their text says; options that cannot run are greyed out
with the reason).

## CoreML notes

**CoreML graph rewrite.** On `ort:coreml` the service loads a rewritten copy of a model that uses
HardSigmoid, HardSwish or an opset < 13 `Split`, replacing them with ops CoreML supports (a model with
none of them loads unchanged):

- **Why.** The CoreML execution provider of ONNX Runtime 1.24 has no HardSigmoid/HardSwish and takes `Split`
  only from opset 13. The YOLOv5 models (IPcam-*, delivery, package, ipcam-bird) used to fall apart into ~50
  CoreML pieces with CPU hops between them and ran slower than the CPU.
- **What changes.** The copy uses exact equivalents: `HardSigmoid` -> `Mul`/`Add`/`Clip`, `HardSwish` -> the
  same times `x`, `Split` -> `Slice`s. For the YOLOv5 models the result is one CoreML partition, ~6x faster, with outputs
  bit-identical on the CPU.
- **Where.** The copy is written once to `cache/coreml/<model>-<sha256 prefix>-v<N>.onnx`. The original file
  is never touched, and the model is still reported under its own path.
- **Not rewritten:** models with external data are left alone.
- **Turning it off:** set the environment variable `BOP_COREML_REWRITE=0` to load the original instead.

**RT-DETR on CoreML.** RT-DETRv2 runs on CoreML because its batch dimension is pinned to 1. An RT-DETR export
with an unnamed dynamic dimension is refused on CoreML (MPSGraph would abort) and uses the CPU.

**YOLO26 on CoreML.** YOLO26 needs the `.onnx` export (ONNX Runtime needs `.onnx` models).

## Measured

Measured on an Apple M1 (`inferenceMs`): with the CoreML graph rewrite, IPcam-general runs fastest on
`ort:coreml`.

| Model | `openvino:cpu` | `ort:cpu` | `ort:coreml` |
|---|---|---|---|
| IPcam-general | 37 | 69 | 17 (104 without the rewrite) |
| rt-detrv2-s | 101 | 235 | not run (excluded) |

## Related

- [Models](models.md): serving several models, per-model devices, exporting models
- [Install](install.md): getting the runtimes onto the machine
- [Benchmark](benchmark.md): measuring each device and saving the fastest
- [Configuration reference](../reference/config.md): the `device` key and
  [Model entries](../reference/config.md#model-entries)
- [Command line reference](../reference/cli.md): `list-devices`, `setup-openvino`, `setup-onnxruntime`
