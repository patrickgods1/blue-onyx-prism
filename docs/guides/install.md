# Installing and running

How to get Blue Onyx Prism running and answering Blue Iris: the native installers, the portable archive, what
the first start downloads, connecting Blue Iris, uninstalling, running it as a background service on Windows,
Linux, macOS or Docker, and upgrading to a new version. For anyone setting up the service, and for agents that
script an install.

## Quick path

1. Install: the [installer](#install-with-an-installer) for your OS registers a background service; the
   [archive](#quick-start-archive) is the portable option, and [Docker](#docker) has steps of its own.
2. Open `https://localhost:32169/` on the server, or `https://<server address>:32169/` from another machine,
   and create the first account with the code that the command `setup-code` prints on the server ([the full
   command](troubleshooting.md#config-file-log-and-commands-on-each-system), with `setup-code` at its end).
3. Let the [first run](#first-run) download what the config and the hardware need; the web UI shows the
   progress.
4. [Connect Blue Iris](#blue-iris-setup) to port `32168`.
5. With the archive: [run it as a service](#running-as-a-service).

Already installed, and a new version is out: [Upgrading](#upgrading).

## Install with an installer

Each [release](https://github.com/patrickgods1/blue-onyx-prism/releases) also ships native installers that
register the background service. They are small: the service downloads the runtimes this machine needs and the
default model on its first start (`auto_download`, see [First run](#first-run)), so the machine needs internet
access the first time, and the web UI shows the download progress.

| OS | File | Program | Config and data |
|---|---|---|---|
| Windows 10/11 x64 | `blue-onyx-prism-<version>-windows-x86_64.msi` | `C:\Program Files\Blue Onyx Prism` | `C:\ProgramData\BlueOnyxPrism` |
| Debian / Ubuntu 22.04+ | `blue-onyx-prism_<version>-1_amd64.deb` | `/opt/blue-onyx-prism` | `/var/lib/blue-onyx-prism` |
| Fedora / RHEL 9+ | `blue-onyx-prism-<version>-1.x86_64.rpm` | `/opt/blue-onyx-prism` | `/var/lib/blue-onyx-prism` |
| macOS 14+ (Apple silicon) | `blue-onyx-prism-<version>-macos-aarch64.pkg` | `/usr/local/blue-onyx-prism` | `/usr/local/var/blue-onyx-prism` |

After installing:

1. Open `https://localhost:32169/` on the server, or `https://<server address>:32169/`. The browser warns once
   about the self-signed certificate (HTTPS in [Network and accounts](network-and-accounts.md) explains it).
2. Create the first account with the code that `setup-code` prints on the server ([the full
   command](troubleshooting.md#config-file-log-and-commands-on-each-system), with `setup-code` at its end;
   *Signing in* in [Network and accounts](network-and-accounts.md)).
3. Point Blue Iris at port 32168 ([Blue Iris setup](#blue-iris-setup)).

The installers are not code-signed yet; each OS below says how to get past its warning. The Windows and macOS
installers also add a tray / menu bar icon ([Tray / menu bar icon](#tray--menu-bar-icon)).

Every installer has a `.sha256` file and a build attestation (`gh attestation verify <file> --repo
patrickgods1/blue-onyx-prism`). The archives ([Quick start (archive)](#quick-start-archive)) remain the
portable option. To install a newer version over the one you have: [Upgrading](#upgrading).

### Windows installer (MSI)

1. Run `blue-onyx-prism-<version>-windows-x86_64.msi`. SmartScreen may show "Windows protected your PC":
   click *More info*, then *Run anyway*.
2. Or install silently: `msiexec /i <file>.msi /qn /norestart`.

What the MSI installs:

- The `BlueOnyxPrismService` service. It runs as its own virtual account `NT SERVICE\BlueOnyxPrismService`
  and starts automatically. Versions up to 0.2.x ran it as Local Service; an upgrade switches it.
- Firewall rules for TCP 32168 and 32169, for the service's program only, and for the local subnet on Domain
  and Private networks only. For other ports' rules install with
  `msiexec /i <file>.msi PORT=<n> HTTPS_PORT=<n>`; an upgrade keeps them unless you pass others. Versions up to
  0.2.0 did not remember the port, so pass it once more when you upgrade from one. Blue Iris on another subnet, or
  a PC on a Public network, needs the manual rule in
  [packaging/windows/README.md](../../packaging/windows/README.md).
- A Start Menu shortcut to the web UI.
- 75 s for the service to stop at an OS shutdown (its preshutdown timeout; Windows' default is 10 s).

Uninstall from *Settings > Apps*; it keeps `C:\ProgramData\BlueOnyxPrism`
([Uninstalling keeps your data](#uninstalling-keeps-your-data)). Upgrading to a newer MSI keeps it too, and
so does installing another build of the same version, which replaces the installed one.

**Program folder.** The program always goes to `C:\Program Files\Blue Onyx Prism`. Setup runs programs from
there with full rights, so it must be a folder only administrators can change: an `INSTALLFOLDER=` is
refused, and an older install in a folder you chose moves there on upgrade.

**Data folder.** Setup makes `C:\ProgramData\BlueOnyxPrism` so that only administrators, SYSTEM and the
service can change it. Every user can read the folder and the files directly in it, such as the config the
tray reads, but nothing below. If that folder already exists and other accounts could have changed it
(versions 0.1.0 and 0.2.0 left it that way), setup stops, changes nothing and keeps the installed version
running: see [Upgrading from 0.2.0 or earlier](../../README.md#upgrading-from-020-or-earlier). The reason
is in the setup log (`msiexec /i <file>.msi /l*v setup.log`), on a line starting
`Blue Onyx Prism setup stopped:`.

**Over a script install.** If you installed the service earlier with `scripts\install_service.ps1`, run
`scripts\uninstall_service.ps1` first: the MSI refuses to install over it, and the script refuses while the
MSI is installed. Both use the same data folder and rule, so the data stays.

**Console program.** The console `blue-onyx-prism.exe` in Program Files still looks for a config next to
itself, so pass `--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json` to work on the
service's config. The service may keep running: a command that needs it stopped, such as `train import`, says
so.

### Linux packages (deb, rpm)

Install with `sudo apt install ./blue-onyx-prism_*.deb` (Debian, Ubuntu) or
`sudo dnf install ./blue-onyx-prism-*.rpm` (Fedora, RHEL). The package creates the `blueonyx` user and
enables `blue-onyx-prism.service`.

Another build of the version you already have (a test build before the release, say) is not an upgrade to
the package manager, which may leave the installed one in place. Ask for a reinstall, with
`sudo apt install --reinstall ./blue-onyx-prism_*.deb` (Debian, Ubuntu) or
`sudo dnf reinstall ./blue-onyx-prism-*.rpm` (Fedora, RHEL); the data stays.

`apt remove` and `dnf remove` keep the data and the user for a reinstall; `apt purge` removes everything
([Uninstalling keeps your data](#uninstalling-keeps-your-data)).

### macOS package

1. macOS blocks the unsigned package on first open. Open *System Settings > Privacy & Security*.
2. Click *Open Anyway* next to the message about the package, and run it again.

To uninstall, open *Uninstall Blue Onyx Prism* in *Applications*: choose *Keep My Data* or
*Delete Everything*, and enter your password. From Terminal:
`sudo /usr/local/blue-onyx-prism/scripts/uninstall_launchd.sh` keeps the data, and `--purge` also deletes
it, with the logs and the `_blueonyx` account.

macOS may not let the uninstaller app delete the hidden `_blueonyx` account; it then offers
*Remove in Terminal*, where you enter your password once more. The account is harmless if you leave it,
and a reinstall reuses it.

### Tray / menu bar icon

The Windows and macOS installers also install a small icon app that starts at login (Windows: system tray,
macOS: menu bar) and shows whether the service is running. Its menu has *Start Service*, *Stop Service* and
*Restart Service* (each asks for administrator rights: UAC on Windows, your password on macOS), *Open Web UI*,
and *Quit Tray*, which only closes the icon and leaves the service running. To bring it back after quitting,
open *Blue Onyx Prism* from the Start Menu (Windows) or from *Applications* (macOS). Linux has no tray; use
`systemctl`.

**When it says that nothing answers at an address**, the service has been running or starting for a minute
without an answer there. With *status unreadable at* an address something does answer there, usually another
program that has that port. Either the service has a problem, which its
[log](troubleshooting.md#config-file-log-and-commands-on-each-system) names, or it uses another port than the
one shown. The icon takes the port from the service's config, but on macOS your account may not read that
file, and on Windows the icon does not know a data folder you chose with `-DataRoot`. Choose *Quit Tray*, then
start it with the port of your service (here 4000):

- Windows (PowerShell; with the program's own folder if it is another one):
  `& "C:\Program Files\Blue Onyx Prism\blue-onyx-prism-tray.exe" --port 4000`
- macOS (Terminal): `open -a "Blue Onyx Prism" --args --port 4000`

At the next sign-in it starts without `--port` again. When `bind_address` in the config names one address of
this computer, `--port` does not help an icon that cannot read the config: it asks `127.0.0.1`, where nothing
answers then. Open the web UI in the browser instead, at `https://<that address>:32169/`.

**When its tooltip names two versions**, the service and the icon app are of different versions, for example
because the app stayed open during an update. If the service is the newer one, quit the app and open the new
one: after an upgrade from an archive that is the one in the new program folder. If the service is the older
one, restart it, and if that changes nothing, install the [update](#upgrading) again.

### Uninstalling keeps your data

An uninstall removes the program and the service. It keeps the folder in the *Config and data* column of the
[installer table](#install-with-an-installer), and on Linux and macOS the service account too, so a
reinstall carries on where you left. That folder holds the config, the downloaded runtimes and models and,
unless you pointed them elsewhere, your dataset, reviewed labels and training runs, which no download brings
back (macOS keeps `/var/log/blue-onyx-prism` and `/var/log/blue-onyx-prism-launchd` as well).

To delete it too, which cannot be undone:

| OS | Delete the data |
|---|---|
| Windows | Uninstall with `msiexec /x <file>.msi REMOVEDATA=1`, using the MSI you installed. After a plain uninstall: `Remove-Item -LiteralPath C:\ProgramData\BlueOnyxPrism -Recurse -Force` in an elevated PowerShell |
| Debian / Ubuntu | `sudo apt purge blue-onyx-prism`, also after `apt remove` |
| Fedora / RHEL | After `dnf remove`, which prints this: `sudo rm -rf /var/lib/blue-onyx-prism && sudo userdel blueonyx` |
| macOS | *Delete Everything* in the uninstaller app, or the script's `--purge`. After keeping the data: `sudo rm -rf /usr/local/var/blue-onyx-prism /var/log/blue-onyx-prism /var/log/blue-onyx-prism-launchd; sudo dscl . -delete /Users/_blueonyx; sudo dscl . -delete /Groups/_blueonyx` |

**Version 0.2.0 and older** worked the other way round on two of these, and an installed version uninstalls
by its own rules: its MSI deletes the data unless you pass `KEEPDATA=1`, and `dnf remove` deletes it with no
option to keep it. Upgrade to a newer version first, then uninstall that one. `KEEPDATA=1` is still
accepted by newer MSIs, and wins over `REMOVEDATA=1`.

## Quick start (archive)

The archive is the portable option: no installer, nothing registered until you
[install the service](#running-as-a-service).

1. Download the archive for your OS from the
   [releases page](https://github.com/patrickgods1/blue-onyx-prism/releases)
   (`blue-onyx-prism-<version>-<os>-<arch>.zip|tar.gz`, with a `.sha256` file). It already contains the
   OpenVINO runtime in `openvino/`, the default ONNX Runtime in `onnxruntime/` (CPU on Linux, CoreML on
   macOS, DirectML on Windows), the binaries and the helper scripts.
2. Extract it, download the default model and start the service.

   Windows (PowerShell):

   ```powershell
   Expand-Archive blue-onyx-prism-*-windows-x86_64.zip .; cd blue-onyx-prism-*-windows-x86_64
   .\blue-onyx-prism.exe download-models --name IPcam-general --add-to-config
   .\blue-onyx-prism.exe
   ```

   Linux:

   ```sh
   tar xzf blue-onyx-prism-*-linux-x86_64.tar.gz && cd blue-onyx-prism-*-linux-x86_64 &&
     ./blue-onyx-prism download-models --name IPcam-general --add-to-config &&
     ./blue-onyx-prism
   ```

   macOS (the `xattr` line removes the mark that browsers put on a download; with it macOS does not run these
   programs, which are not notarized):

   ```sh
   tar xzf blue-onyx-prism-*-macos-aarch64.tar.gz && cd blue-onyx-prism-*-macos-aarch64 &&
     xattr -dr com.apple.quarantine . &&
     ./blue-onyx-prism download-models --name IPcam-general --add-to-config &&
     ./blue-onyx-prism
   ```

   It picks the best GPU it finds, else the CPU (`"device": "auto"`); `--force-cpu` uses the CPU for this run.

3. Check it: open `https://127.0.0.1:32169/` and create the first account (*Signing in* in
   [Network and accounts](network-and-accounts.md)), or run `./test-blue-onyx-prism` (*Test client* in
   [Monitoring](monitoring.md)).

The first GPU start compiles each model (20-60 s on an iGPU) and stores the result in `cache/`; later
starts take seconds. The HTTP server is up immediately and answers `Model initializing` until the model is
ready.

**Other ways in.**

- Build from source instead (see [Development](../DEVELOPMENT.md)) and run
  `blue-onyx-prism setup-openvino`.
- For NVIDIA, DirectML or CoreML devices run `blue-onyx-prism setup-onnxruntime`
  (`--flavor auto|cpu|cuda|directml`, default `auto`; installs into `onnxruntime/` next to the executable,
  `--dir` to change).
- `setup-openvino --dest` and `setup-onnxruntime --dir` add their files to a folder that already holds other
  files, file by file, and never replace that folder or delete what else is in it (the Resources card does
  not offer to remove it either).
- `--model <path> --family yolo5|yolo26|yolo8|rtdetr|detr|rfdetr|auto` enables that model (adding it to the
  config when it is not there yet).
- `blue-onyx-prism --help` lists every option (all of them are in the
  [command line reference](../reference/cli.md)); `list-models` shows the downloadable catalog.

**About the default model's license:** `IPcam-general` (the model the commands above download, and the
one a config with no models is seeded with) has AGPL-3.0 weights. In one sentence: you may run and use it
under that license, which carries conditions if you redistribute it or offer it as a network service to
others; read the license text and ask a lawyer if that matters for you, this is not legal advice. Every
model shows its license on the Config page (Resources, under each model's name). To use a model under
another license, pick it from the Resources list (RF-DETR and RT-DETRv2 are Apache-2.0; some models are
non-commercial) or add your own with `add-model`, and remove `IPcam-general` from the Models card.

## First run

A fresh install can be just the binary and a config that names a model:

```json
{ "device": "auto", "models": [ { "path": "models/IPcam-general.onnx" } ] }
```

On start the service works out what the config and the hardware need, downloads only what is missing in the
background, and serves HTTP right away. Until they are ready, models answer `Model initializing` with the
download progress, e.g. `downloading OpenVINO runtime 42% (18/44 MB)`.

- **What gets downloaded:** the model files (if the name matches the catalog, `list-models`), the
  runtime of the best device for this machine (`auto`: CUDA on NVIDIA, OpenVINO GPU on Intel,
  DirectML on other Windows GPUs, CoreML on Apple silicon, else CPU) and the runtime of its CPU
  fallback. On a Mac that is the model (29 MB), ONNX Runtime CoreML (31 MB) and OpenVINO (44 MB).
  Device selection is explained in [Devices](devices.md).
- **When:** models load on a CPU option as soon as one is installed, then the server restarts its
  registry (in the same process, a few seconds) to switch to the better runtime when that arrives.
  The same happens when you switch a model to a runtime that is already downloaded.
  A second ONNX Runtime flavor (a process can load only one) is downloaded next to the first and
  used after the process restarts.
- **Where:** next to the executable (`openvino/`, `onnxruntime/<flavor>/` with `active.txt` naming
  the active flavor, `onnxruntime/cuda-libs/`, `models/`), or under `download_dir`. Every file is
  pinned by URL, size and SHA-256 in the binary (`src/resources/catalog/`), downloads resume after
  an interruption, and only whitelisted files are extracted. Downloaded libraries (OpenVINO, ONNX
  Runtime, DirectML, the NVIDIA CUDA libraries) are SHA-256 pinned and loaded into the service's
  process, so they run with its rights; no downloaded program is run except by a model export you
  start (*Exporting models* in [Models](models.md)).

The settings that control it (all rows: [config reference](../reference/config.md#the-config-file)):

| Setting | Default | Meaning |
|---|---|---|
| `auto_download` | `true` | Download what the config needs at startup. `false` (air-gapped, Docker): only report it; affected models are `Failed` with the command to run. Also with `false`, switching a model on or giving it another device downloads what the config lacks. |
| `allow_large_downloads` | `false` | Allow downloads over 500 MB, in practice the NVIDIA CUDA libraries |
| `download_dir` | `null` | Root for runtimes and relative model paths (default: the executable's directory). Config file only: see *Library folders* in [Network and accounts](network-and-accounts.md) |

### Downloading ahead and offline installs

The commands use the same code the service uses:

- `blue-onyx-prism list-resources`: what is installed, needed by the config, or available, with sizes.
- `blue-onyx-prism fetch --for-config`: download everything the config needs now (also without a flag).
- `blue-onyx-prism fetch --resource model:ipcam-bird --resource onnxruntime-cpu`: only these.
- `blue-onyx-prism fetch --all-for-platform`: everything for this OS (large ones need `--allow-large`).
- **A running service does not notice what a command downloads.** After `fetch`,
  [restart the service](#controlling-the-service) (Docker: `docker restart blue-onyx-prism`). When a missing
  runtime or model is downloaded on the web UI's Config page instead, the service loads it by itself; an update
  of a runtime in use waits for a restart, and the page says so.
- **Offline / air-gapped:** set `"auto_download": false` in the config file and copy the file to a machine with
  network, the same OS and architecture, and the same version of the program. In the copy, set `download_dir` to a
  new, empty folder there (in the config of an installed service it names the service's data folder), and make a
  `models_dir` or a model's `path` that is a full path relative. Run `fetch --for-config` with
  `--config <the copy>`; without it nothing is downloaded. With `auto` as the device it goes by the graphics card
  of the machine it runs on, so name the device if the two differ. Then copy everything from that folder into the
  data folder of the offline machine (a program started by hand: into its own folder) and
  [restart the service](#controlling-the-service). If the service may not read the files:
  [give them to it](troubleshooting.md#the-service-may-not-read-its-own-files). `list-resources` there shows
  anything still missing.
- **Web UI:** the Config page has a *Resources* card, grouped into Runtimes, GPU libraries, Models
  by family (YOLOv5, RT-DETRv2, D-FINE, RF-DETR) and *Local models (not in config)* (`.onnx` / `.xml`
  files in `models_dir` that no config entry uses, e.g. exports made by hand), with state, size,
  Download / Remove, a live progress bar and *Add to config*. `GET /v1/resources` returns the same as
  JSON (each row has a `group`; local files are in `localModels`). Device options that need a download
  show "will download ... (size)" in the Device dropdown; choosing one and saving starts the download and
  switches when it is installed.

### Runtime versions and sources

- **Versions:** the `cpu`, `directml` and `coreml` flavors are ONNX Runtime 1.24.4, the last release
  Microsoft publishes with the DirectML provider (the 1.25+ Windows packages have none; DirectML itself is
  in sustained engineering). The `cuda` flavor is 1.32.0 (the CUDA 12 build of
  `Microsoft.ML.OnnxRuntime.Gpu.*`), whose Windows build has Pascal kernels again. A process loads one
  flavor, so the versions need not match; an installed flavor older than the catalog's shows
  *update to ...* on the Resources card and `list-resources`.
- **Sources:** all flavors are Microsoft's signed NuGet packages.
  - `cpu` and `coreml` come from `Microsoft.ML.OnnxRuntime` on nuget.org (125 MB, because it holds every
    platform's build; only this platform's libraries are kept).
  - `directml` comes from `Microsoft.ML.OnnxRuntime.DirectML` + `Microsoft.AI.DirectML`.
  - `cuda` comes from `Microsoft.ML.OnnxRuntime.Gpu.Windows` / `.Gpu.Linux` on Microsoft's
    `onnxruntime-cuda-12` feed (`aiinfra.pkgs.visualstudio.com`, in the PublicPackages project whose feeds
    [onnxruntime.ai](https://onnxruntime.ai/docs/install/) links; 291 MB on Windows, 446 MB on Linux),
    because nuget.org only carries the CUDA 13 build, which drops GTX 10-series cards.

  These used to be GitHub release archives (github.com/microsoft/onnxruntime answered 404 from 2026-11-18
  until mid-December 2026; the pins stay on NuGet and the CUDA 12 feed). An install of the same version made
  from those archives stays installed: nothing is downloaded again.
- **NVIDIA CUDA libraries (opt-in):** `ort:cuda` needs CUDA 12.8 and cuDNN 9. If they are not
  installed, the `nvidia-cuda-libs` resource (about 1.9 GB on Windows, 1.7 GB on Linux: cudart,
  cuBLAS, cuDNN 9.10 (the last with kernels for GTX 10-series cards), cuFFT, cuRAND, nvJitLink, NVRTC
  from NVIDIA's PyPI wheels) provides them. It is only downloaded with `allow_large_downloads`,
  `fetch --allow-large`, `fetch --resource nvidia-cuda-libs` or its Download button on the Config page, and
  the libraries are covered by the
  [NVIDIA Software License Agreement](https://docs.nvidia.com/cuda/eula/) (CUDA, cuDNN
  redistributables). TensorRT is never downloaded.

### Models that need an export

- **Exported models**: Ultralytics YOLOv8/v9/v10/11/12/26 (AGPL-3.0, cannot be redistributed),
  RF-DETR large (current 704 px release) and DEIMv2 are only published as PyTorch weights, so the
  service exports them to ONNX on request (Config page, *Models · exported on this machine*, or
  `fetch --resource model:yolo11s --allow-large`; see *Exporting models* in [Models](models.md)). A
  config entry pointing at such a file that is not exported yet (or is outdated, like the earlier
  `rfdetr-large` download) shows "needs export"; nothing is exported automatically.

## Blue Iris setup

1. In Blue Iris, Settings -> AI: enable the AI server, choose CodeProject.AI Server, address `127.0.0.1`
   (or the host running this service), port `32168`. (Older versions: the "Use AI server on IP/port"
   fields.)

   Blue Iris on another machine is refused until you allow its address: [how to allow
   it](troubleshooting.md#blue-iris-on-another-machine-is-refused-403). With Docker there is nothing to allow.
2. Per camera: Camera settings -> Alerts -> Artificial Intelligence.
   - Leave the custom models field empty to use the default object detection (`/v1/vision/detection`,
     served by `default_model`).
   - Or enter the configured model names comma separated, e.g. `ipcam-general,yolo26s`. Each is served via
     `/v1/vision/custom/<name>`; matching is case-insensitive and ignores a file extension.
3. Click "Trigger now" on the camera (or use the AI test in Blue Iris); the alert shows the label.
4. Check `https://127.0.0.1:32169/stats` (signed in): per-model request counters rise and `dropped` should
   stay 0. If it does not, lower the number of models on the GPU or move one to `"device": "CPU"`.

The detection routes are in the [HTTP API reference](../reference/http-api.md#routes).

## Running as a service

The installers register the service for you. With the archive, the scripts below install it on Windows,
Linux (systemd) and macOS (launchd), and the same binary then controls it; Docker is started and stopped
with `docker compose` ([Docker](#docker)).

### Controlling the service

| System | Start, stop or restart |
|---|---|
| Windows | The tray icon's menu: *Start Service*, *Stop Service*, *Restart Service*. Or in PowerShell started with *Run as administrator*: `Restart-Service BlueOnyxPrismService` (`Start-Service`, `Stop-Service`) |
| macOS | The menu bar icon's menu, the same entries. Without it: the command below |
| Linux | `sudo systemctl restart blue-onyx-prism` (`start`, `stop`, `status`) |
| Docker | In the `deploy` folder: `docker compose restart` (`stop`, `start`) |

The program can do it too, on every system but Docker. It is not on the `PATH`, so give its full path
([where it is](troubleshooting.md#config-file-log-and-commands-on-each-system); no `--config` needed), for
example on macOS `sudo /usr/local/blue-onyx-prism/blue-onyx-prism service restart`:

- `service status` prints the state (`running`, `stopped`, `starting`, `stopping`, `not installed`) and exits
  0 when it is running, 3 otherwise, so scripts can test it.
- `service start`, `service stop` and `service restart` need administrator rights: `sudo`, or an administrator
  terminal on Windows.

The command waits until the service has actually started or stopped (up to 75 s for a start and 85 s for a
stop) and prints the result. It drives the platform's own service manager, so `sc`/`services.msc`,
`launchctl` and `systemctl` keep working as before:

| Platform | Service manager entry | `stop` |
|---|---|---|
| Windows | the Windows service `BlueOnyxPrismService` | start type unchanged: it starts again at boot |
| macOS | the launchd daemon `com.blueonyx.prism` | unloads the daemon until the next `start` or reboot |
| Linux | the systemd unit `blue-onyx-prism` | start type unchanged: it starts again at boot |

Every option is in the [command line reference](../reference/cli.md#blue-onyx-prism-service).

### Stopping

A stop (Ctrl-C, SIGTERM, `service stop`, an OS shutdown) tells everything at once:

- a running training, auto-label or model export ends its processes and keeps its checkpoint (retry it
  later);
- a benchmark is cancelled;
- Blue Iris requests in flight get up to 10 s to finish before their connections are closed.

The process then ends within 60 s (`runner::SHUTDOWN_DEADLINE`) even when a model is still compiling on the
GPU: past that it ends its own child processes, writes the last log lines and exits with code 1 (the log
says what was still running). A second Ctrl-C exits at once the same way.

The service managers wait 75 s (`runner::SERVICE_MANAGER_STOP`) before they kill it (systemd
`TimeoutStopSec`, launchd `ExitTimeOut`, Docker `stop_grace_period`, the Windows preshutdown timeout), so its
own end always runs. Keep that if you edit the unit, plist or compose file.

### Windows service (archive)

If you ran the program by hand before, stop it first (Ctrl-C): it holds the port the service needs. The service
does not see that program's data: to keep it, follow
[Upgrading an archive install](#upgrading-an-archive-install) instead of the commands here.

In PowerShell started with *Run as administrator*, from the archive extracted as administrator into a folder
only administrators can change, such as `C:\Program Files\Blue Onyx Prism`:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force
.\scripts\install_service.ps1
```

The first line lets this window, and only this one, run scripts: Windows blocks them by default. The second
registers the service `BlueOnyxPrismService`, which starts with Windows and again after a failure, and opens
the firewall for it (the service's program only, local subnet, Domain and Private networks), then starts it.

- `-CheckOnly` runs only the checks below; it changes nothing and needs no administrator rights.
- `-DataRoot D:\BlueOnyxPrism` names another data root (default `%ProgramData%\BlueOnyxPrism`).
- To remove the service: `.\scripts\uninstall_service.ps1`. The data root and the program stay; it prints how
  to delete them.

The script checks first and changes nothing when a check fails; the message names the folder and the reason.
[What the script checks](#what-the-script-checks) lists every check.

#### Where the data lives

The service starts with `--config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json`. That
folder is the data root: the MSI's data folder, under the same rule. `-DataRoot` names another, which must
also pass the name rule of the folders the config names
([Folders the service writes](#folders-the-service-writes)): never in the Windows folder, Program Files,
ProgramData or any profile Windows lists.

| Folder | Holds |
|---|---|
| Data root | Its config, downloads, models, logs, cache, accounts and HTTPS key, and by default the dataset and training runs |
| Install dir | Only the program; the service gets no permission on it |

- The config's `download_dir` must be the data root and it must name a `cache_dir` (without one the
  service caches beside its exe). A new config made at the first start does both.
- The console `blue-onyx-prism.exe` looks for a config next to itself, so pass that `--config` to work on
  the service's config, as with the [MSI](#windows-installer-msi) ("Console program").
- The MSI and the archive's script exclude each other: the script refuses while the MSI is installed.

Refusals about the data root:

- A data root that gives LocalService permissions is refused, because LocalService is shared with Windows
  services that keep running. `-Account` LocalService or NetworkService is refused for the same reason
  (accounts Windows services share).
- Every file and folder in an existing data root is checked too (a line every 10,000 entries; paths of any
  length), never entering a link (`Get-BopDataRootWalk`, `Get-BopUntrustedEntry`):
  - no junction or symbolic link anywhere in it except inside `tools` (uv's caches and environments);
  - no permission entry of its own for another account than Administrators, SYSTEM, TrustedInstaller, the
    administrators' own accounts and the service (OWNER RIGHTS only reading permissions, CREATOR OWNER only
    for what is made inside);
  - no inherited entry letting another account change it (a file moved in keeps the entries it had);
  - no NULL DACL and no conditional entry.

  What the MSI, the script and the service write passes.
- An MSI install from before the service had its own account left LocalService on folders with permissions
  of their own, such as `auth\tls`: use a new `-DataRoot`, or have an administrator remove those entries (the
  message names the first ones found; `icacls <path> /reset` makes one inherit the data root's).
- A folder or permissions the script cannot read refuse too.

#### Upgrading an archive install

For an install made by the script of version 0.2.0 or earlier, and for a program folder in which you ran the
program by hand. The new script does not install into such a folder, nor over a service that runs from one. For
a program run by hand there is no old service: step 1 is only to stop the program (Ctrl-C). For every other
archive: [Upgrade an archive](#upgrade-an-archive).

An earlier version of the script kept the config and the data beside the exe, in a folder the old service
could write, so neither the program nor anything else there is trusted any more. This version moves nothing
out of it: the old service's account could redirect a move made as administrator.

**When the script refuses.** It refuses before any change when the install dir, or the folder of the exe
the installed service runs, holds a `blue_onyx_prism_config*.json` or a `models`, `dataset`, `auth` or
`training` folder with anything in it (`Get-BopOldLayout`). Empty ones, such as the archive's own `models`,
do not count.

- A config alone beside the program with no service installed is most likely from running
  `blue-onyx-prism.exe` without `--config`: move it away, or follow the steps below if it is from an earlier
  install.
- The installed service's command line is read only when it is the full path of an `.exe` with its drive in
  double quotes, with no `%`, optionally followed by arguments (`Get-BopImagePathExe`). Any other is
  refused: copy what you want to keep from its folder as below, then remove the service as administrator
  with `sc.exe delete BlueOnyxPrismService`.

Upgrade by hand, in PowerShell started with *Run as administrator*. In each new window first run
`Set-ExecutionPolicy -Scope Process Bypass -Force`, or Windows refuses to run the scripts:

1. As administrator, stop and remove the old service: run `scripts\uninstall_service.ps1` from the old
   folder (or `net stop BlueOnyxPrismService`, then `sc.exe delete BlueOnyxPrismService`). It keeps the old
   folder and its data.
2. Extract the new release to a new folder (for example `C:\Program Files\Blue Onyx Prism`, as
   administrator) and run its `scripts\install_service.ps1 -NoStart`. It makes the data root
   (`%ProgramData%\BlueOnyxPrism`, or `-DataRoot`) and leaves the service disabled: it runs as the same
   account the old one did, which can still change the old folder, so it must not start (at a reboot, say)
   while you copy from there.

   If the old service ran as another account (the refusal names it), deal with it first:
   - a named account: disable it (`net user <name> /active:no` for a local one) and sign it out everywhere,
     so none of its programs runs while you copy;
   - LocalService (or NetworkService), which Windows services that always run share: take the old folder
     from it as administrator, `icacls "<old folder>" /setowner *S-1-5-32-544 /t /c /l` then
     `icacls "<old folder>" /remove *S-1-5-19 /t /c /l` (`*S-1-5-20` for NetworkService), and copy only if
     both report no failure.
3. Check that `sc.exe query BlueOnyxPrismService` says `STOPPED`. Then, as yourself (an administrator),
   copy what you want to keep from the old folder into the data root with `robocopy`. `/XJD /XJF` skip every
   junction and symbolic link, to folders and to files, so nothing the old service's account linked there is
   copied or followed (an exit code below 8 is success):

   ```powershell
   robocopy "<old folder>\dataset"  "<data root>\dataset"  /E /XJD /XJF
   robocopy "<old folder>\models"   "<data root>\models"   /E /XJD /XJF
   robocopy "<old folder>\training" "<data root>\training" /E /XJD /XJF /XD work
   robocopy "<old folder>" "<data root>" benchmark*.json /XJF
   ```

   Copy in the same way any other folder in it that the config names, such as `collect.dir`, `training.dir`
   or `save_image_path`: step 5 deletes what you leave behind. A run's `work` folder holds scratch files and
   a failed run's checkpoint (retry the export before upgrading if you want it). In
   `<data root>\training\runs.json` put the data root in place of the old folder's path, with every `\`
   written as `\\`, or the runs lose their charts.

   Then copy the config to `<data root>\blue_onyx_prism_config_service.json` and read it:
   - set `download_dir` to the data root (without one the service would keep its data beside the program,
     which is refused);
   - set `cache_dir` to `<data root>\cache` and `log_path` to `<data root>\logs` (a relative value, or no
     `cache_dir` at all, names the program's folder, where the service gets no permission; without
     `log_path` the service writes no log file);
   - change a relative `save_image_path`, which named the old folder;
   - change `models[].path`, `models[].classes` and `training.datasets` that name files in the old folder to
     the copies in the data root (a file or folder the service reads outside the install dir and the data
     root must be in a folder only administrators and the service can change, never in a profile, or the
     next step refuses it, naming the key);
   - check the keys only the file sets (`download_dir`, `allowed_networks`, `detection_clients`,
     `tls_cert_path`, `tls_key_path`, `onnxruntime_dir`, `openvino_dir`).

   Keys are written as the [config reference](../reference/config.md#the-config-file) names them (the
   service reads `cache_dir`, never `Cache_Dir`; the script refuses another case). What you copy inherits
   the data root's permissions.

   Never copy `openvino`, `onnxruntime`, `tools`, `cache` or `auth`: the service downloads or rebuilds the
   first four, and sign-in data is not carried over. A download over 500 MB, such as the CUDA libraries or the
   training environment, needs `allow_large_downloads` or
   `blue-onyx-prism --config <data root>\blue_onyx_prism_config_service.json fetch --for-config --allow-large`;
   a gated model needs `hf-login` again.
4. Run `scripts\install_service.ps1 -NoStart` again: it checks every folder and file the copied config
   names.
   - `openvino_dir` and `onnxruntime_dir` outside the install dir and the data root must pass the data
     root's rule and be in no profile ([Runtime folders](#runtime-folders)).
   - The other folder keys (`models_dir`, `cache_dir`, `save_image_path`, `log_path`, `collect.dir`,
     `collect.review_dir`, `training.dir`) follow [Folders the service writes](#folders-the-service-writes).
   - `models[].path`, `models[].classes`, `tls_cert_path`, `tls_key_path`, `training.datasets` and
     `benchmark.datasets` folders follow [Files the service reads](#files-the-service-reads).
   - `download_dir` must be the data root and `cache_dir` must be there.
   - It also walks the data root (see [Where the data lives](#where-the-data-lives)): a junction or symbolic
     link a copy made some other way brought along is refused.

   Fix what it names and run it again until it passes; the service stays disabled.
5. Delete the old folder, before the service first starts, with the new release's link-safe delete, which
   removes a link as the link and never what it points to (a delete by path, such as `Remove-Item` or
   `rd /s`, could be sent elsewhere by a link the old service's account made):
   `& "<new folder>\blue-onyx-prism-service.exe" --remove-data-folder "<old folder>"`. If it cannot delete
   everything, run the same command again; never delete the rest by hand.
6. Create your account again, as administrator, with
   `& "<new folder>\blue-onyx-prism.exe" --config "<data root>\blue_onyx_prism_config_service.json" user add <name>`.
   The service makes a new HTTPS certificate and API token too, so scripts need the new token and browsers warn
   once about the new certificate.
7. Run `scripts\install_service.ps1` without `-NoStart`: after the same checks it sets the service to start
   automatically and starts it.

#### What the script checks

The script checks first and changes nothing when a check fails (the rule of the MSI's data folder,
`scripts\data_folder.ps1`; the message names the folder and the reason). `-CheckOnly` runs only the checks.
Fix what a refusal names and run the script again.

##### Paths

- `-InstallDir` and `-DataRoot` must be full paths with their drive, written with their full names (not
  short 8.3 ones).
- Every path must be a plain drive path (`D:\...`), checked by `Get-BopPathProblem`:
  - no `\\?\`, `\\.\` or `\??\` prefix and no network path;
  - no `:` after the drive letter;
  - no leading `\` or `/` without one (`\ProgramData\x` names a folder on the drive of whichever program
    reads it, so the script could check one folder and the service use another);
  - no space at either end and no control character.

##### The install dir

- It is never in the users' profiles (`C:\Users`, the folder Windows keeps them in, or any profile Windows
  lists, wherever it lives; `Get-BopProfileRoots`): the walk below trusts the administrators' own accounts,
  and a profile is its user's to change.
- It must be a real folder (no junction or link) owned by Administrators, SYSTEM, TrustedInstaller or an
  administrator, and nobody else may be able to write to it. The service runs its exe and the DLLs shipped
  beside it (the Visual C++ runtime) from there, so a folder in a user profile or straight under `C:\`
  (every signed-in user may write there) is refused, while one an earlier run of the script set up passes.
- Everything below it is checked too (`Get-BopProgramTreeProblems`): no junction or link, no owner other
  than those accounts, no permission entry letting another account write (an inherited one counts: a folder
  made under `C:\` and moved in keeps the Modify every user had there), no exe or DLL with a second name (a
  hard link) and no file with a name outside it.
- The script runs the service's exe only after the install dir has passed these checks and got its
  permissions.
- No folder above the install dir or the data root may let another account rename or delete it.

##### The data root

- It must be on a local NTFS or ReFS drive (exFAT and FAT keep no permissions).
- It is neither the install dir, in it nor above it, and it must hold no `blue-onyx-prism-service.exe` or
  `scripts` folder (that is a program folder).
- One that exists must be owned by Administrators, SYSTEM or an administrator, have a protected DACL and let
  nobody but those and the service write. Rename one that does not (for example to `<name>.old`), run the
  script again, which then makes the folder with those permissions, and copy back what you trust.
- `auth`, `tools\hf` and the folders the config names must not be junctions or links.
- Its contents are walked as [Where the data lives](#where-the-data-lives) says.

##### Runtime folders

The OpenVINO and ONNX Runtime DLLs are loaded from `<data root>\openvino` and `<data root>\onnxruntime`
(downloaded there), or from the folder `openvino_dir` / `onnxruntime_dir` names. Such a folder outside the
install dir and the data root must pass the data root's rule and be in no profile (an administrator's own
programs could put DLLs in one).

##### Files the service reads

A file or folder the service reads that the config names (`models[].path`, `models[].classes`,
`tls_cert_path`, `tls_key_path`, `training.datasets`, `benchmark.datasets` folders), outside the install
dir and the data root:

- must be in no profile;
- its folder must exist (a missing one, such as `C:\blue-onyx` once deleted, could be made by anyone), be
  owned by Administrators, SYSTEM, TrustedInstaller or an administrator, let nobody but those and the
  service write, and have no folder above it another account could rename;
- a file there must be no link and writable only by them.

##### Folders the service writes

A `models_dir`, `cache_dir`, `save_image_path`, `log_path`, `collect.dir`, `collect.review_dir` or
`training.dir`:

- in the install dir is refused;
- inside the data root follows its rule, and no folder from there down to it may be a junction or link
  (`Assert-BopNoLinkSoFar`);
- outside the data root gets Modify, so it passes the data root's rule too (`Get-BopNamedFolderProblem`):
  - never a drive root or anything in the Windows folder, Program Files, Program Files (x86), ProgramData or
    a profile (`C:\Users`, or any profile Windows lists, wherever it lives; for example the all-users StartUp
    folder, which every logon runs, or a vendor's ProgramData plug-in folder);
  - never a path through a folder named `AppData` or `Start Menu`, nor one written with a short (8.3) name or
    a trailing dot or space;
  - no folder above it another account could rename;
  - when it exists: owned by Administrators, SYSTEM or an administrator with nobody else able to write to it,
    and either empty, which the script then protects, or with permissions of its own (a protected DACL, as
    the data root) that already give the service Modify on what is inside (an allow entry that files and
    folders inherit, with at least Modify: the grant an earlier run gave it; `Test-BopServiceGranted`);
  - one that holds files without that grant is refused, naming the key: a folder that inherits, such as
    `C:\inetpub\wwwroot`, an administrators' folder a scheduled task runs from, or one whose entry for the
    service is read-only or a deny. The grant would hand the service everything in it, so name a new or
    empty folder;
  - a missing one is made with Administrators, SYSTEM and the service only.
- None of them may be the install dir or the data root, or a folder above them, nor in `<data root>\auth`
  or `<data root>\tools\hf`, which keep permissions of their own.

##### Reinstalling and failures

- A reinstall needs the service stopped first (`net stop BlueOnyxPrismService`). The script refuses while
  it runs, then waits up to 60 s for every process of the service to end (any process running as
  `NT SERVICE\BlueOnyxPrismService`, and `blue-onyx-prism-service.exe` running as the account the service
  runs or ran as) and refuses while one is left, so nothing of the service changes the folders while they
  are checked and their permissions written.
- A reinstall fails with a clear message, instead of half-registering the service, when services.msc or
  Event Viewer keeps the old one open.
- A failure after the checks (sc.exe, icacls) is not undone, and the old service may already be removed:
  fix the cause and run the script again. With `-NoStart` the service stays disabled.

#### Service account and permissions

The service runs as the virtual account `NT SERVICE\BlueOnyxPrismService`, not LocalSystem. The script
sets these permissions:

| Folder | Permissions the script sets |
|---|---|
| Install dir | Exactly Administrators and SYSTEM full control, Users read and execute, and an OWNER RIGHTS entry that leaves an owner only reading permissions (the service gets nothing there). Every file and folder below it with permissions of its own is reset to inherit that; a failure stops the script with the service disabled |
| Data root | The MSI's DACL: the service's SID Modify on what is inside but not DELETE on the folder itself, an OWNER RIGHTS entry that leaves an owner only reading permissions, and Users read on the files directly in it (the tray reads the port from the config) |
| `auth`, `tools\hf` | Protected DACLs of their own |
| A `models_dir`, `cache_dir`, `save_image_path`, `log_path`, `collect.dir`, `collect.review_dir` or `training.dir` outside the data root | Modify |

Such a folder set later needs the same grant: run the script again, which checks it first, or
`icacls <dir> /grant "NT SERVICE\BlueOnyxPrismService:(OI)(CI)M"` on a folder that passes the rule in
[Folders the service writes](#folders-the-service-writes).

**Another account.** If GPU access fails under the virtual account, reinstall with `-Account LocalSystem`
(full control of the machine) or `-Account DOMAIN\user` (you are prompted for the password; the account
needs the "Log on as a service" right). `-Account` LocalService or NetworkService is refused: Windows
services that always run share those accounts.

**Token.** The service token carries the service SID (`sc.exe sidtype unrestricted`, so the grants above
apply under any account) and only `SeChangeNotifyPrivilege` (`sc.exe privs`: every other privilege is
removed, LocalSystem included).

**Timeouts.** The script raises the machine-wide `ServicesPipeTimeout` to 600000 ms (applies after a
reboot; a larger value is kept) so the first start can compile models; it records the previous value and
`uninstall_service.ps1` restores it. It also sets the service's preshutdown timeout to 75 s
(`blue-onyx-prism-service.exe --set-preshutdown-timeout`, elevated), so an OS restart waits for the
service's stop instead of Windows' default 10 s.

**Event log.** INFO and above go to the Application event log (source `BlueOnyxPrism`): at most one INFO or
WARN line per log statement per 10 s, every ERROR, never a model export's child-process output. With
`log_path` every line goes to files.

### Linux service (systemd)

If you ran the program by hand before, stop it first (Ctrl-C): it holds the port the service needs. If a
training run failed there and you want its model, do *Retry export* before you stop it: it does not work once
the data has moved. Then, in the folder with the downloaded archive and its `.sha256` file, with their version
in place of `0.3.2`:

```sh
V=0.3.2
N=blue-onyx-prism-$V-linux-x86_64
sha256sum -c $N.tar.gz.sha256 &&
  tar -xzf $N.tar.gz &&
  test -x $N/blue-onyx-prism &&
  { test ! -e /opt/blue-onyx-prism ||
    sudo mv /opt/blue-onyx-prism /opt/blue-onyx-prism.old-$(date +%Y%m%d-%H%M%S); } &&
  sudo cp -r $N /opt/blue-onyx-prism &&
  sudo /opt/blue-onyx-prism/scripts/install_systemd.sh
```

It checks and extracts the archive, moves a program folder that is already there aside, puts the new one in
its place and installs the service. It deletes nothing. If a step fails, the rest does not run: correct what
it says and paste the whole block again.

**The old program folder** is then `/opt/blue-onyx-prism.old-<date and time>`, with everything you ever put
there. Once the new version runs, look what is there, and look inside:

```sh
ls -d /opt/blue-onyx-prism.old-*
ls -a /opt/blue-onyx-prism.old-<date and time>
```

- A `dataset`, `training` or `auth` folder, or a config whose settings you miss: someone ran the program by hand
  there. First move that data (next paragraph).
- A file of your own that the service's config names, such as a model's `path` or a certificate (search the
  config for `/opt/blue-onyx-prism/`): copy it to `/var/lib/blue-onyx-prism`, correct the path and restart the
  service. Leave `openvino_dir` and `onnxruntime_dir` as they are, since the new program folder has those; only
  an `onnxruntime_dir` that ends in `cuda` you remove, and the service downloads that one.

Then delete the folder by its full name:
`sudo rm -rf /opt/blue-onyx-prism.old-<date and time>`.

**Data from running the program by hand** lies in the folder that program ran in, and the service does not see
it: its own data is in `/var/lib/blue-onyx-prism`. These steps are only for a service that you have not used
yet: the copy replaces files of the same name, so a service in use would lose accounts, labels or training runs
of its own. If yours is in use, copy nothing and keep the old folder.

1. Stop the service and copy the data, with that folder as `OLD`, and in the same way any other folder in it
   that its config names, such as `save_image_path`. An error about a file or folder that is not there does no
   harm:

   ```sh
   OLD=/opt/blue-onyx-prism.old-<date and time>
   sudo systemctl stop blue-onyx-prism
   sudo cp -a $OLD/dataset $OLD/training $OLD/auth $OLD/models $OLD/.training-runs.json /var/lib/blue-onyx-prism/
   sudo cp -a $OLD/benchmark*.json /var/lib/blue-onyx-prism/
   ```
2. Put the old config where the script looks for one, and the service's new config aside, since the script
   never replaces one:

   ```sh
   sudo cp $OLD/blue_onyx_prism_config.json /opt/blue-onyx-prism/ &&
     sudo mv /var/lib/blue-onyx-prism/blue_onyx_prism_config.json /var/lib/blue-onyx-prism/config-before.json
   ```
3. With `sudo nano`, search `/opt/blue-onyx-prism/blue_onyx_prism_config.json` and
   `/var/lib/blue-onyx-prism/training/runs.json` for full paths into the folder the program ran in, by the
   name it had then, and put `/var/lib/blue-onyx-prism` in that folder's place. A `save_image_path` or
   `log_path` in the config that does not begin with `/` gets `/var/lib/blue-onyx-prism/` in front.
4. Run `sudo /opt/blue-onyx-prism/scripts/install_systemd.sh` again. It takes over the config with the
   service's own folders in it (or prints what you must still change), gives the files to `blueonyx` and
   starts the service. Delete the old folder once Home, *Train* and *Benchmark* show your
   data.

The script creates the user `blueonyx` (in the `render` and `video` groups), and enables and starts the
service. Its log: `journalctl -u blue-onyx-prism -f`. To remove the service:
`sudo /opt/blue-onyx-prism/scripts/uninstall_systemd.sh`, which keeps the data (`--purge` deletes the data and
the user too).

A newer version: the same block ([Upgrade an archive](#upgrade-an-archive)). The script, like the deb and rpm
packages:

- stops the service first and ends anything else that runs as `blueonyx`, such as a command you started with
  `sudo -u blueonyx` (those are not started again). A package upgrade starts the service again only if it was running;
- gives the files in the data folder to `blueonyx` when some belong to another account (the user was made again, or
  you copied files in with `sudo`). A file that also has a name outside the data folder (a hard link, as some
  backup tools make) keeps its owner, and the script prints how many there are and the first five.
  It changes no owner while something still runs as the system account the files belong to, and names it. After a
  restore on another machine that can be an unrelated service with the same id: stop it while you run the script,
  then start it again;
- warns about a folder that `blueonyx` cannot use, such as `models` linked to a disk that is not mounted, and goes on.

**Folders.** The program in `/opt/blue-onyx-prism` stays owned by root. The service user `blueonyx` writes
only to `/var/lib/blue-onyx-prism`: the config (`blue_onyx_prism_config.json`), models, cache, downloads,
`benchmark.json` and the model-export tools.

- The script seeds that config with `download_dir` and `cache_dir` pointing there and with `openvino_dir` /
  `onnxruntime_dir` pointing at the bundled runtimes. Runtimes named that way are never downloaded or
  replaced by the service, as long as their library is in the folder.
- To use another ONNX Runtime flavor (CUDA), remove `onnxruntime_dir` from the config, and the service
  downloads it into `/var/lib/blue-onyx-prism`.
- If you ran the program by hand in the extracted folder before, the first install takes over its
  `blue_onyx_prism_config.json` and `models/`; for the rest see "Data from running the program by hand" above.
- To change from the archive to the deb or rpm package, install the package over it. The archive's unit file in
  `/etc/systemd/system` would hide the package's, so the package renames it to
  `blue-onyx-prism.service.from-archive`. One that is a link or whose settings differ from the package's (you
  edited it, or it is from another release) stays: the package prints a warning with the commands that put it
  aside. A masked unit stays masked. Removing
  or purging the package leaves the `.from-archive` file; systemd does not read it, so you can delete it at any
  time. If the config still names runtime folders of the archive that you delete later, the service downloads
  its own; Home then warns until you remove `openvino_dir` / `onnxruntime_dir`.
- Run other commands against that config as the service user, e.g.
  `sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json fetch --for-config`,
  then restart the service.

**Memory.** On Linux the program limits glibc to two malloc arenas and fixes its mmap threshold at 8 MiB (so
large buffers go back to the system when freed) unless `MALLOC_ARENA_MAX`, `MALLOC_MMAP_THRESHOLD_` or
`GLIBC_TUNABLES` already set them; the unit and the Docker image set the same values, which a change there
overrides.

**Sandbox.** The unit is sandboxed (`ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, `NoNewPrivileges`,
`DevicePolicy=closed` with only `/dev/dri`, a system-call filter). `deploy/blue-onyx-prism.service` explains
each line. Do not edit the unit file: the script and the packages write it anew at every upgrade. Put your own
lines in a drop-in, which stays, with `sudo systemctl edit blue-onyx-prism`, under a line `[Service]`:

- NVIDIA: the three `DeviceAllow=char-nvidia-...` lines that the unit file has commented out, without the `#`;
- a folder outside `/var/lib/blue-onyx-prism` that the service writes in (`save_image_path`, `log_path`,
  `collect.dir`, `collect.review_dir`, `training.dir`, `models_dir`, `cache_dir`): `ReadWritePaths=<that folder>`.
  Also give it to the service's account: `sudo chown -R blueonyx: <that folder>`. A folder under `/home` does
  not work.

Then restart the service.

### macOS service (launchd)

If you ran the program by hand before, stop it first (Ctrl-C): it holds the port the service needs. If a
training run failed there and you want its model, do *Retry export* before you stop it: it does not work once
the data has moved. Then, in the folder with the downloaded archive and its `.sha256` file, with their version
in place of `0.3.2`:

```sh
V=0.3.2
N=blue-onyx-prism-$V-macos-aarch64
shasum -a 256 -c $N.tar.gz.sha256 &&
  tar -xzf $N.tar.gz &&
  test -x $N/blue-onyx-prism &&
  chmod -R u+w $N &&
  xattr -dr com.apple.quarantine $N &&
  { test ! -e /usr/local/blue-onyx-prism ||
    sudo mv /usr/local/blue-onyx-prism /usr/local/blue-onyx-prism.old-$(date +%Y%m%d-%H%M%S); } &&
  sudo cp -r $N /usr/local/blue-onyx-prism &&
  sudo /usr/local/blue-onyx-prism/scripts/install_launchd.sh
```

This is the [Linux block](#linux-service-systemd) for macOS, and what is said there holds here: paste it again
after a failure and for a newer version, look into the `.old-` folder before you delete it, and move data from
running the program by hand. The folders here are `/usr/local/blue-onyx-prism` and
`/usr/local/var/blue-onyx-prism`, the script is `install_launchd.sh`, and
`sudo /usr/local/blue-onyx-prism/blue-onyx-prism service stop` stops the service.

If you find a `.tar` file or a folder instead of the `.tar.gz`, Safari has unpacked the download: switch off
*Open "safe" files after downloading* in its settings (*General*) and download it again. The `xattr` line
removes the mark that browsers put on a download; with it macOS does not run these programs, which are not
notarized. It needs the `chmod` line when you ran the program in that folder before, since compiled models in
its cache are read-only. The service starts now and at every boot.

To remove it: `sudo /usr/local/blue-onyx-prism/scripts/uninstall_launchd.sh` removes the daemon and the
program folder with everything in it (`--keep-program` keeps that) and keeps the service's data (`--purge`
deletes the data, the logs and the account too).

- The daemon runs as the hidden role account `_blueonyx` (created by the script, UID below 500).
- The program in `/usr/local/blue-onyx-prism` stays owned by root.
- The daemon writes only to `/usr/local/var/blue-onyx-prism` (config, models, cache, downloads; seeded like
  the Linux one) and `/var/log/blue-onyx-prism`, where `log_path` writes daily files (the newest 14 are
  kept).
- What it prints before logging starts goes to `/var/log/blue-onyx-prism-launchd/stdout.log`, rotated by
  `/etc/newsyslog.d/blue-onyx-prism.conf`. The folder belongs to root, so the daemon cannot make the file again:
  if you delete it and the daemon does not start, `service start` prints the commands that put it back.
  Versions up to 0.2.0 wrote `stdout.log` in `/var/log/blue-onyx-prism`; an upgrade leaves that old file there, and you
  can delete it.
- The script stops the daemon, ends what else runs as `_blueonyx` and treats the data folder as the
  [Linux one](#linux-service-systemd) does.

### Docker

On a Linux host (x86_64) with Docker, its Compose plugin and `git`. The compose file expects a GPU in
`/dev/dri`: on a host without one the container does not start until you change one line (step 1 tells). There
is no ready-made image: you build it once from the source of a release; it is based on
`openvino/ubuntu24_runtime`.

1. **Check the host.**

   ```sh
   docker ps
   ls -ln /dev/dri
   ```

   - `docker ps` must print a table, which may be empty. If it says `permission denied`, your user may not use
     Docker: open a root shell with `sudo -i` and do all the steps there.
   - `ls` should list `renderD128`. If it says that there is no `/dev/dri`, the service will run on the CPU:
     add the line that "The GPU" below names when you open the ports.
2. **Get the files** of the newest release. Its number is on the [releases
   page](https://github.com/patrickgods1/blue-onyx-prism/releases); put it in place of `<version>`, such as
   `0.3.0`. Do not leave `--branch` out: you would get `main`, which holds work that is not released yet.

   ```sh
   git clone --branch <version> https://github.com/patrickgods1/blue-onyx-prism.git
   cd blue-onyx-prism/deploy
   ```

   git says that you are in "detached HEAD" state. That is expected. All later commands belong in this folder,
   `deploy`.
3. **Set the GPU group.** Write the number of the host's `render` group, which may use the GPU, to the file
   `.env`. Docker Compose reads that file at every start, so you do this once:

   ```sh
   echo "RENDER_GID=$(getent group render | cut -d: -f3)" > .env
   cat .env
   ```

   It should print `RENDER_GID=` and a number. Without a number, or with 44, see "The GPU" below.
4. **Open the ports** to your network. Without this only the Docker host itself reaches the service, while
   Blue Iris and your browser are usually on other machines. Make a file `docker-compose.override.yml`
   (`nano docker-compose.override.yml`) with these lines, and the host's own address on your network
   (`hostname -I` lists it, before Docker's own) in place of `192.168.1.10`:

   ```yaml
   services:
     blue-onyx-prism:
       ports:
         - "192.168.1.10:32168:32168"
         - "192.168.1.10:32169:32169"
   ```

   Docker Compose adds them to the ports in `docker-compose.yml`, so `127.0.0.1` goes on working on the host.
   Never leave the address out: Docker would open the ports on every network the host is on ("Ports and
   sign-in" below). Any other change of yours belongs in this file too: an upgrade replaces
   `docker-compose.yml` and leaves this one alone.
5. **Build and start.** This builds the image, gives the folders `cache` and `config` to the user it runs as,
   `openvino`, who must be able to write there, and starts it:

   ```sh
   mkdir -p cache config &&
     docker compose build &&
     sudo chown -R "$(docker run --rm --entrypoint id blue-onyx-prism:latest -u):$(docker run --rm --entrypoint id blue-onyx-prism:latest -g)" cache config &&
     docker compose up -d
   ```

   If a step fails, correct what it says and paste the block again. If the container does not stay up,
   `docker logs blue-onyx-prism` says why.
6. **Create the first account.** Print the setup code on the host:

   ```sh
   docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json setup-code
   ```

   Then open `https://<the host's address>:32169/setup` in a browser on your PC. The browser warns about the
   certificate: [compare its fingerprint](troubleshooting.md#the-browser-warns-about-the-certificate) first.
7. **Check it.** `docker ps` shows `healthy` once a model can serve (the health check polls `/v1/status`; a
   second model still downloading or compiling does not make it unhealthy). Blue Iris uses the host's address
   and port `32168` ([Blue Iris setup](#blue-iris-setup)).

A newer release: [Upgrade a Docker install](#upgrade-a-docker-install).

**The GPU.** The compose file hands `/dev/dri`, the folder of the host's GPU devices, to the container, and
`RENDER_GID` lets the service open them.

- **The host has no `render` group** (`.env` has no number after `RENDER_GID=`). Run `ls -ln /dev/dri`: the
  fourth column of the line that ends in `renderD128` is the number of the group that owns the GPU. Write it
  to `.env` (`RENDER_GID=<number>`). With a wrong number the service cannot open the GPU and runs on the CPU.
- **The number is 44.** Leave it out (`RENDER_GID=`): the compose file already adds 44, the usual number of
  the group `video`, and Docker Compose refuses the same number twice
  (`group_add items at 0 and 1 are equal`).
- **The host has no `/dev/dri`** (no GPU, or a virtual machine without one). The container does not start:
  `error gathering device information while adding custom device "/dev/dri": no such file or directory`. Add
  the line `devices: !reset []` to `docker-compose.override.yml`, under `blue-onyx-prism:` and as far in as
  `ports:` (Docker Compose 2.24 or newer). The service then runs on the CPU.
- After a change to `.env` or a compose file, run `docker compose up -d` again: `docker compose restart` does
  not read them.

**Volumes.** The compose file runs the container with a read-only root filesystem (`read_only: true`, a
tmpfs at `/tmp`, `no-new-privileges`, all capabilities dropped). The service writes only to its volumes:
`config` (the config file and `benchmark.json`), `cache`, `models` and the named volume `data` at
`/app/data`, which the shipped config names as `download_dir` (web UI downloads, benchmark datasets, the
model-export toolchain).

- A config created by an older image has no `download_dir`: add `"download_dir": "/app/data"` to it (the
  entrypoint warns until you do).
- The entrypoint needs no network; the image's default config has `auto_download: false`.
- The accounts, the API token (`... admin-token`) and the certificate live in the `data` volume, so they
  survive a new container.

**Models.** The image contains IPcam-general; the compose file mounts it through the named volume `models`
(at `/app/models`), so it is there on first start. To bring your own models:

1. While the container runs, copy the built-in model to a folder `models` in `deploy`. That folder will take
   the volume's place, and the config still names this model:

   ```sh
   mkdir -p models &&
     docker cp blue-onyx-prism:/app/models/. models/ &&
     sudo chown -R --reference=config models
   ```
2. Put your files into `models` too, with `sudo`: the folder now belongs to the container's user.
3. Add these lines to `docker-compose.override.yml` under `blue-onyx-prism:`, then run `docker compose up -d`:

   ```yaml
       volumes:
         - ./models:/app/models
   ```
4. Name your files in `config/blue_onyx_prism_config.json` (made on the first start from
   `docker-config.json`), also with `sudo`, then run `docker compose restart`.

**Ports and sign-in.** The compose file publishes both ports on the host's loopback only
(`127.0.0.1:32168:32168` for HTTP, `127.0.0.1:32169:32169` for the HTTPS web UI). The certificate lives in the
`data` volume, and
`docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json tls-fingerprint`
prints its fingerprint. Inside Docker every client, the host's browser included, arrives from the bridge
network, so the web UI is behind sign-in like everywhere (*Signing in* in
[Network and accounts](network-and-accounts.md)).

- Other machines: publish the ports on a LAN address of the host too ("Open the ports" above), never on all
  interfaces. Docker's proxy hides the client's address (*Local network only* in
  [Network and accounts](network-and-accounts.md)), so the published binding is the gate; passwords and the
  lockout still apply. Detection is then open to the whole LAN (the image's config sets
  `"detection_clients": "lan"`).
- The web UI without publishing 32169: an SSH tunnel (`ssh -L 32169:127.0.0.1:32169 <docker host>`, then open
  `https://127.0.0.1:32169/`).

**Stopping the container.** The image starts the service under `tini`, which reaps the processes a
cancelled export or training leaves, and the compose file gives a stop 75 s (`stop_grace_period`). With
plain `docker run` / `docker stop`, pass `--stop-timeout 75` / `-t 75`, since Docker's default 10 s cuts the
service's own stop short.

## Upgrading

An upgrade replaces the program and keeps your data: the config, the accounts, the certificate, the models,
the dataset with its labels, and the training runs. The exception is a Windows install of 0.2.0 or earlier:
follow [Upgrading from 0.2.0 or earlier](../../README.md#upgrading-from-020-or-earlier) (MSI) or [Upgrading an
archive install](#upgrading-an-archive-install) instead. Do not uninstall first. Blue Iris gets no answers
while the service restarts.

1. Read the [CHANGELOG](../../CHANGELOG.md) entries of every version newer than yours (yours is in Home's
   title), and follow each part named *Upgrading*.
2. Let a running training, auto-label or model export finish: the upgrade stops it ([Stopping](#stopping)).
3. Copy the config, so that you can go back: an old version may not start with a config that a newer one has
   saved.

   | System | Copy the config |
   |---|---|
   | Windows, PowerShell as administrator | `copy C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json $HOME\bop-config.json` |
   | Linux | `sudo cp /var/lib/blue-onyx-prism/blue_onyx_prism_config.json ~/bop-config.json` |
   | macOS | `sudo cp /usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json ~/bop-config.json` |
   | Docker, in `deploy` | `sudo cp config/blue_onyx_prism_config.json ~/bop-config.json` |

   **To put it back**, stop the service ([Controlling the service](#controlling-the-service)) and run the same
   command with the two files swapped.
4. Follow the part for your kind of install: [installer](#upgrade-with-an-installer),
   [archive](#upgrade-an-archive) or [Docker](#upgrade-a-docker-install). Each also says how to go back.
5. Check that the new version runs ([After an upgrade](#after-an-upgrade)).

### Upgrade with an installer

Download the new file from the [releases page](https://github.com/patrickgods1/blue-onyx-prism/releases) and
install it over the old version:

| System | What to do | Does the service start again? |
|---|---|---|
| Windows | Run the new `.msi`, as at the first install ([Windows installer (MSI)](#windows-installer-msi)) | Yes, always. The tray icon closes; it comes back when you next sign in to Windows, or open *Blue Onyx Prism* from the Start Menu |
| macOS | Open the new `.pkg`, as at the first install ([macOS package](#macos-package)) | Yes, always, and the menu bar icon too |
| Debian / Ubuntu | `sudo apt install ./blue-onyx-prism_<version>-1_amd64.deb` | Only if it was running before |
| Fedora / RHEL | `sudo dnf install ./blue-onyx-prism-<version>-1.x86_64.rpm` | Only if it was running before |

If the Windows setup ends with an error, it has changed nothing; if the old version does not run, start it
from the tray icon (if that is gone, open *Blue Onyx Prism* from the Start Menu). One cause is a service that
needs more than 30 s to stop, for example while it compiles a model: wait until Home says *Ready*, then run
setup again.

**To go back**, but not to 0.2.0 or earlier: uninstall the new version, which [keeps your
data](#uninstalling-keeps-your-data), put your copy of the config back, and install the old version's file
from the releases page. If you gave the MSI a `PORT=` or `HTTPS_PORT=`, give it again.

### Upgrade an archive

**A Linux or macOS service.** Download the new archive and its `.sha256` file, and paste the block of the
first install with the new version in it: [Linux](#linux-service-systemd), [macOS](#macos-service-launchd). If
you edited the Linux unit file, first move your lines to a drop-in ("Sandbox" there): the script writes that
file anew. The old program folder is kept; "The old program folder" there says when to delete it.

**To go back**, but not to 0.2.0 or earlier, which has no sign-in, put your copy of the config back and do the
same with the old version's archive.

**A Windows service.** Each version has its own program folder, so the old one stays until you delete it. If
you gave the script options the first time (`-DataRoot`, `-Account`, `-Port`, `-HttpsPort`), give them every
time: it does not remember them.

1. In PowerShell started with *Run as administrator*, in the folder with the new `.zip`, allow scripts for
   this window and extract the archive:

   ```powershell
   Set-ExecutionPolicy -Scope Process Bypass -Force
   Expand-Archive blue-onyx-prism-<version>-windows-x86_64.zip "C:\Program Files"
   cd "C:\Program Files\blue-onyx-prism-<version>-windows-x86_64"
   ```
2. Let the script check, while the old version still runs:

   ```powershell
   .\scripts\install_service.ps1 -CheckOnly
   ```

   Go on when it says `Checks passed` (it also says that the service runs and must be stopped: that is step
   3). Otherwise it names the reason: correct that and check again.
3. Stop the old version and install the new one, which then starts:

   ```powershell
   net stop BlueOnyxPrismService
   .\scripts\install_service.ps1
   ```

   If it says `stopped before changing anything`, correct what it names and run it again (the service may need
   a minute to stop), or start the old version again with `net start BlueOnyxPrismService`. After any other
   message the old service may be gone: correct the cause and run it again, or go back.
4. Check that the new version runs. Only then delete the old program folder, and only if the config names
   nothing in it: search the config file for the folder's name, for example in `openvino_dir`,
   `onnxruntime_dir` or a model's `path`.

**To go back**, in a new PowerShell window started with *Run as administrator*, with the old program folder's
name in the third line:

```powershell
net stop BlueOnyxPrismService
copy $HOME\bop-config.json C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json
cd "C:\Program Files\<old program folder>"
Set-ExecutionPolicy -Scope Process Bypass -Force
.\scripts\install_service.ps1
```

**An archive you start by hand**, without a service, keeps its config and data beside the program. The new
program must get the old folder's exact name and place, because the config and the list of training runs can
hold full paths:

1. Stop the program and rename its folder: add `.old` to the name.
2. Extract the new archive (macOS: with the `xattr` line of the [quick start](#quick-start-archive)) and give
   its folder the name the old one had.
3. Copy these from the `.old` folder into it, as far as they are there: `blue_onyx_prism_config.json`,
   `benchmark*.json`, `.training-runs.json` (a hidden file), the folders `models`, `dataset`, `training` and
   `auth`, and any other folder in it that the config names. The rest is downloaded or made again; a saved
   Hugging Face token you enter again with `hf-login`.
4. Start it. Keep the `.old` folder until the new version runs with your data; to go back, swap the names.

### Upgrade a Docker install

In the `deploy` folder of your copy of the repository, where the install left you:

1. If you installed before version 0.3.1, look at two things once:
   - You gave `RENDER_GID` on the command line: write it to the file `.env`, with the command under "Set the
     GPU group" in [Docker](#docker).
   - You edited `docker-compose.yml`, for example its ports: `git diff` shows your changes. Put them into
     `docker-compose.override.yml` ("Open the ports" there), then undo them with
     `git restore docker-compose.yml`. Otherwise git refuses the next step
     (`would be overwritten by checkout`). A port line without an address, such as `"32168:32168"`, opens the
     port on every network: write the host's address in front, and add the line for 32169, as shown there.
     Leave out a `user:` line, with which the web UI would not start; run the `chown` command of
     [Docker](#docker) instead, so that the container's own user can write to `cache` and `config`.
     The override only adds to `docker-compose.yml`. So if you had changed the host's port, the first of two in
     a line such as `"127.0.0.1:42168:32168"`, write `ports: !override` instead of `ports:` and list all your
     ports (Docker Compose 2.24.4 or newer). If you had removed the `devices:` lines, add
     `devices: !reset []`, as [Docker](#docker) says for a host without `/dev/dri`.
2. Get the new version, build it and start it:

   ```sh
   git fetch --tags && git checkout <version> && docker compose up -d --build
   ```

   The old container runs until the new image is built.

**If git says `not a git repository`**, you downloaded the source as an archive. Then:

1. Clone the new version into another place (step 2 of [Docker](#docker)).
2. In the old `deploy` folder, stop the old container with `docker compose down`. With `sudo mv`, move the
   folders `config` and `cache` from there into the new `deploy`, and `models` if you made one.
3. In the new `deploy`, do steps 3 and 4 of [Docker](#docker). What you had changed in the old
   `docker-compose.yml` goes into the new `docker-compose.override.yml`, as step 1 above says; for a `models`
   folder that is step 3 of "Models" in [Docker](#docker).
4. Do step 5 of [Docker](#docker). Your volumes are found again, because their names come from the name of the
   folder, `deploy`.

**To go back**, but not to 0.2.0 or earlier, which has no sign-in: put your copy of the config back, empty the
cache, which is made again, and do step 2 with the old version's number. The build of 0.3.0 reads that
folder too, and can stop at files in it that only the container may read:

```sh
docker compose stop && sudo find cache -mindepth 1 -delete
```

- **What stays:** the folders `config` and `cache`, `.env`, your override file, and the volumes `data`
  (accounts, certificate, downloads, dataset, training runs) and `models`. **Never run
  `docker compose down -v`**: the `-v` deletes the two volumes.
- The new image brings its own OpenVINO and ONNX Runtime. The models in the `models` volume stay as they are.
- The previous image stays on the disk. `docker image prune` deletes every image on the host that has lost its
  name this way.

### After an upgrade

- **The version** is in Home's title. Without signing in: open `http://127.0.0.1:32168/v1/status` on the
  server, or `http://<server address>:32168/v1/status` from a PC, and look for `version`. Reload pages that
  were open during the upgrade.
- **A newer OpenVINO or ONNX Runtime.** When a version comes with one, a service that downloads its own
  runtimes (the installers and the Windows archive service) goes on with the one it has and downloads the new
  one meanwhile. It uses it after one more [restart of the service](#controlling-the-service); *Config* >
  *Resources* says when that is due.
- **A slow first start.** After a new OpenVINO each GPU model is compiled once more
  ([The first start is slow](troubleshooting.md#the-first-start-is-slow)).

## Coming from Blue Onyx OpenVINO

Formerly **Blue Onyx OpenVINO**. Existing `blue_onyx_openvino_config*.json` files are renamed to the new
names on first start, and `scripts/install_service.ps1` removes the old `BlueOnyxOpenVINOService`.
Prometheus metrics are now prefixed `blue_onyx_prism_` ([metrics reference](../reference/metrics.md)).

## Reference

- Commands: [command line reference](../reference/cli.md), in particular
  [`service`](../reference/cli.md#blue-onyx-prism-service),
  [`fetch`](../reference/cli.md#blue-onyx-prism-fetch),
  [`list-resources`](../reference/cli.md#blue-onyx-prism-list-resources),
  [`setup-openvino`](../reference/cli.md#blue-onyx-prism-setup-openvino),
  [`setup-onnxruntime`](../reference/cli.md#blue-onyx-prism-setup-onnxruntime) and
  [`download-models`](../reference/cli.md#blue-onyx-prism-download-models).
- Config keys: [config reference](../reference/config.md#the-config-file) (`auto_download`,
  `allow_large_downloads`, `download_dir`, `cache_dir`, `log_path`, `detection_clients`, `default_model`).
- Routes: [HTTP API reference](../reference/http-api.md#routes) (`/v1/status`, `/v1/resources`,
  `/v1/vision/detection`, `/v1/vision/custom/<name>`).

## Related

- [Devices](devices.md): which device `auto` picks and why.
- [Models](models.md): catalog models, your own models, exports.
- [Network and accounts](network-and-accounts.md): HTTPS, the local-network rule, detection clients,
  sign-in.
- [Monitoring](monitoring.md): the Stats page, metrics and the test client.
- [Troubleshooting](troubleshooting.md).
