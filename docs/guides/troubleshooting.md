# Troubleshooting

Common problems, each under the symptom you see, with its cause and the fix. For people running the
service and for agents diagnosing it. Start with the log: it names the devices it found, and every
error says what happened, the likely cause and what to do next.

## Quick path

1. Find your symptom in the list below and follow its fix.
2. Check readiness and the log ([monitoring.md](monitoring.md)).
3. Still stuck: collect diagnostics
   ([Collecting diagnostics for a bug report](#collecting-diagnostics-for-a-bug-report)) and open an
   issue ([Reporting problems and security issues](../../README.md#reporting-problems-and-security-issues)).

Symptoms:

- [The GPU is not used, or `executionProvider` says CPU](#the-gpu-is-not-used-or-executionprovider-says-cpu)
- [The first start is slow](#the-first-start-is-slow)
- [Port 32168 is already in use](#port-32168-is-already-in-use)
- [Windows error 1053 or `ServicesPipeTimeout`](#windows-error-1053-or-servicespipetimeout)
- [`Unable to find the openvino_c library`](#unable-to-find-the-openvino_c-library)
- [Home warns that `openvino_dir` or `onnxruntime_dir` names a folder without the
  library](#home-warns-that-openvino_dir-or-onnxruntime_dir-names-a-folder-without-the-library)
- [Windows: crash with an illegal instruction (`0xC000001D`) on the first CPU
  inference](#windows-crash-with-an-illegal-instruction-0xc000001d-on-the-first-cpu-inference)
- [An `ort:*` device shows as unavailable](#an-ort-device-shows-as-unavailable)
- [macOS: OpenVINO offers only the CPU](#macos-openvino-offers-only-the-cpu)
- [GPU usage stays around 60 % with DirectML or CUDA](#gpu-usage-stays-around-60--with-directml-or-cuda)
- [A CPU benchmark made the desktop unresponsive](#a-cpu-benchmark-made-the-desktop-unresponsive)
- [Blue Iris shows `Unknown model`](#blue-iris-shows-unknown-model)

## The GPU is not used, or `executionProvider` says CPU

**Cause.** The GPU plugin could not load the model, usually because of a missing or old driver or
missing device rights. Or the GPU's driver stopped answering while the service ran. The service then uses
another device, usually the CPU, and reports for example `OpenVINO CPU (fallback)`.

**Fix.**

1. Read the log: it prints the available devices.
2. If the model's row on Home says the GPU (or NPU) stopped answering, its driver hung: restart the service,
   or the machine if that does not help ([Devices](devices.md#how-auto-ranks-devices), "A GPU that stopped
   answering").
3. Windows: install the current Intel graphics driver.
4. Linux: install `intel-opencl-icd` and make sure the service user is in the `render` group
   (`ls -l /dev/dri` shows the group).
5. Windows service: if GPU access fails under the service's virtual account, reinstall it with
   another `-Account`, for example `-Account LocalSystem` (the service section of
   [install.md](install.md) lists the choices).

## The first start is slow

**Cause.** GPU kernels are compiled once per model (20-60 s each) and cached in `cache/`.

**Fix.** Wait for the compile, and keep the `cache/` directory so later starts skip it. The Windows
service reports Running as soon as its HTTP port is bound; models compile after that, and
`/v1/status` says when they are ready ([monitoring.md](monitoring.md)).

## Port 32168 is already in use

**Cause.** Another program holds the port, for example a CodeProject.AI server still running. The
start-up error names the program when the OS tools can tell (`netstat` / `tasklist` on Windows,
`lsof` or `ss` elsewhere).

**Fix.** Stop that program, or set another `port`.

The Windows service retries for 60 s, then stops with a service-specific exit code, so its
recovery actions restart it:

| Exit code | Meaning |
|---|---|
| 3 | The port stayed in use for 60 s. |
| 4 | Another start failure, such as a config it cannot read. |
| 1 | The server thread ended unexpectedly; the panic is in the log. |

## Windows error 1053 or `ServicesPipeTimeout`

**Cause.** The service did not report to Windows in time.

**Fix.** Reboot once after installing: the timeout registry value applies at boot.

## `Unable to find the openvino_c library`

**Cause.** The OpenVINO runtime is not where the service looks for it. The service starts all the same, so
Home and the log say this, and no model runs on OpenVINO until it is found. When the message also says
`loading ... failed`, the library is there but does not load: with no other runtime the service then does not
start, and tries again.

**Fix.** Run `blue-onyx-prism setup-openvino`, or set `openvino_dir` / `OPENVINO_INSTALL_DIR`. Then
[restart the service](install.md#controlling-the-service) or the program.
On Windows the release zip and the MSI ship the Visual C++ runtime next to the exe; a build of your
own needs the Visual C++ redistributable.

## Home warns that `openvino_dir` or `onnxruntime_dir` names a folder without the library

**Cause.** The config names a runtime folder that was deleted, is empty or is mistyped, for example the
`openvino` folder of a release archive you removed. The service starts all the same: it uses the runtime it
downloads, or until that is there an OpenVINO that is installed on the system, and the warning says which one.
With `auto_download` off, models set to OpenVINO run on the system's too, before and after you correct the key.
Where there is no other runtime, or it lacks the device a model is set to, that model does not run until you
download one (*Config*, *Resources*).

**Fix.** Correct the key in the config file, or remove it. `openvino_dir` must name the install folder, the one
that contains `runtime`, not the folder with the library itself (such as `/usr/lib/x86_64-linux-gnu`);
`onnxruntime_dir` the folder that directly holds the library. Then
[restart the service](install.md#controlling-the-service) or the program. The service never changes the key
itself. When the warning names the environment variable `OPENVINO_INSTALL_DIR`, that variable decides: correct
or unset it too.

## Windows: crash with an illegal instruction (`0xC000001D`) on the first CPU inference

**Cause.** On Xeons with AMX but no AMX-FP16 (Sapphire / Emerald Rapids, e.g. cloud VMs with a Xeon
Platinum 8573C), OpenVINO's AMX kernels fault.

**Fix.** None needed from you: the service sets `ONEDNN_MAX_CPU_ISA=AVX512_CORE_FP16` (AMX off,
AVX-512 kept) before OpenVINO loads (`backend/cpu_isa.rs`). A value you set yourself is left
untouched (for example `AVX512_CORE_AMX` to re-enable AMX).

## An `ort:*` device shows as unavailable

**Cause.** Usually `setup-onnxruntime` has not been run, or (NVIDIA) CUDA 12 / cuDNN 9 is not
installed.

**Fix.**

1. Run `list-devices`: it gives the reason.
2. Run `setup-onnxruntime`, or install CUDA 12 / cuDNN 9.
3. A reason with `update onnxruntime-cuda ... and restart the service or the program` means the
   installed CUDA build is older than the catalog's and has no kernels for the card (GTX 10-series
   needs 1.28+). Press Update on the Config page's Resources card (or run
   `blue-onyx-prism fetch --resource onnxruntime-cuda`), then
   [restart the service](install.md#controlling-the-service) or the program; **Restart server** is not
   enough.

## macOS: OpenVINO offers only the CPU

**Cause.** Only the CPU plugin exists for OpenVINO on Apple silicon.

**Fix.** `auto` uses CoreML through ONNX Runtime: run `setup-onnxruntime`. Set
`"device": "openvino:cpu"` if that is slower for your models.

The log line `CoreML loads a rewritten copy (...)` shows the CoreML graph rewrite (see
[devices.md](devices.md)); `BOP_COREML_REWRITE=0` turns it off.

## GPU usage stays around 60 % with DirectML or CUDA

**Cause.** Mostly how Task Manager counts, and how Blue Iris sends work:

- Task Manager's GPU column shows the busiest engine and under-reports compute work.
- On a discrete GPU the server runs two ONNX Runtime sessions per model (`ort_sessions`), so one
  request's compute overlaps the other's copy and NMS. Blue Iris sends one request per trigger, so
  100 % is not expected.

**Fix.** Look at the *Compute_0* / *3D* engine graphs, or `nvidia-smi dmon -s u`.

- The benchmark's timed runs measure latency one request at a time by design (compiled with the
  same sessions and in-flight requests as the service, `tuning` in its results). The optional burst
  test (`benchmark.burst`, `--burst`) measures it under several cameras at once, queue wait
  included ([benchmark.md](benchmark.md)).
- On an Intel iGPU, Blue Iris' Quick Sync decode runs on the same GPU (the *Video Decode* engine in
  Task Manager). A benchmark on Windows records that engine's load during each device's run and says
  so beside the numbers when it was busy.

## A CPU benchmark made the desktop unresponsive

**Cause and fix.** These defaults keep the desktop responsive; check none of them was turned off:

- Benchmarks of CPU devices run at below-normal priority (`benchmark.low_priority`;
  `benchmark --no-low-priority` opts out).
- CPU inference keeps one core free (`intra_threads` 0).
- ONNX Runtime's thread pools do not spin-wait between runs (`BOP_ORT_SPINNING=1` restores the
  default spinning).

## Blue Iris shows `Unknown model`

**Cause.** The name in Blue Iris' custom models field matches no configured model name.

**Fix.** Enter the name of a configured model (`test-blue-onyx-prism --list` prints them;
[monitoring.md](monitoring.md)).

## Collecting diagnostics for a bug report

Run `blue-onyx-prism diagnostics [--out <dir>]`; for a service, pass its config with
`--config <file>` before the subcommand. Or call `GET /v1/diagnostics` on this machine (admin).
Either writes one zip, which only the account that ran the command can read. On Linux and macOS run it as the
service's account, not as root, and into a folder that account may write to:

```sh
sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json diagnostics --out /tmp
sudo chown -h "$USER" /tmp/blue-onyx-prism-diagnostics-*.zip    # yours, to attach it
```

(macOS: `sudo -u _blueonyx /usr/local/blue-onyx-prism/blue-onyx-prism --config
/usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json diagnostics --out /tmp`.)

- **It holds**: version and OS, devices, resources, the config, the newest 5 MB of the log files,
  metrics and a benchmark summary.
- **It never holds**: camera frames, labels, datasets, model weights, the admin token or a Hugging
  Face token (their values are also scrubbed from every file).
- **Check before posting**: camera names and file paths stay in it, because the config and the logs
  name them. Look through it before posting it publicly.

## Switches for measurements

These environment variables exist to compare inference time and memory, not to fix a problem. Each
applies to the whole process, and the log says so once.

**cuDNN convolution search (measurement only):** CUDA sessions (`ort:cuda`, and the CUDA provider
behind `ort:tensorrt`) use `cudnn_conv_algo_search` HEURISTIC, which avoids the memory peak of ONNX
Runtime's exhaustive search at load. `BOP_CUDNN_CONV_ALGO_SEARCH=exhaustive|heuristic|default`
replaces it, to compare inference time and load memory. Unset (or an unknown value, which is warned
about) keeps HEURISTIC. On a GTX 1070 Ti, EXHAUSTIVE gave the same inference time and memory peak
as HEURISTIC for rf-detr-nano and dfine-s ([history/PRODUCTION_REVIEW.md](../history/PRODUCTION_REVIEW.md)).

**ONNX Runtime CPU arena (measurement only):** `ort:cpu` sessions keep ONNX Runtime's CPU memory
arena, which can hold up to about twice what a model's run needs. `BOP_ORT_CPU_ARENA=0` turns it
off, to compare private bytes and inference time; every run then allocates and frees its memory,
which can cost time per detection. Unset (or any other value) keeps the arena.

## Related

- [Monitoring](monitoring.md): readiness, logs, metrics and the test client
- [Devices](devices.md): device specs and the `auto` pick
- [Install](install.md): services, accounts and runtimes
- [Command line reference](../reference/cli.md)
- [Reporting problems and security issues](../../README.md#reporting-problems-and-security-issues)
