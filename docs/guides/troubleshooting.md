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

Symptoms, the ones a new install meets first:

- [Blue Iris gets no detections, or says the AI server is
  offline](#blue-iris-gets-no-detections-or-says-the-ai-server-is-offline)
- [Blue Iris on another machine is refused (403)](#blue-iris-on-another-machine-is-refused-403)
- [Blue Iris shows `Unknown model`](#blue-iris-shows-unknown-model)
- [The browser warns about the certificate](#the-browser-warns-about-the-certificate)
- [The password is forgotten, or the sign-in page says to
  wait](#the-password-is-forgotten-or-the-sign-in-page-says-to-wait)
- [The GPU is not used, or `executionProvider` says CPU](#the-gpu-is-not-used-or-executionprovider-says-cpu)
- [A page says the config file cannot be used](#a-page-says-the-config-file-cannot-be-used)
- [A page says the config file has a setting it does not
  know](#a-page-says-the-config-file-has-a-setting-it-does-not-know)
- [The service may not read its own files](#the-service-may-not-read-its-own-files)
- [The service does not start after a change to the config
  file](#the-service-does-not-start-after-a-change-to-the-config-file)
- [The first start is slow](#the-first-start-is-slow)
- [Port 32168 is already in use](#port-32168-is-already-in-use)
- [The server's IP address changed](#the-servers-ip-address-changed)
- [The disk is full](#the-disk-is-full)
- A new version is out: [Upgrading](install.md#upgrading)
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

## Config file, log and commands on each system

Several fixes below need the config file, the log or a command on the server (the machine the service runs
on). They are here for the installers and Docker:

| System | Config file | Log |
|---|---|---|
| Windows | `C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json` | `C:\ProgramData\BlueOnyxPrism\logs`, one file per day; also Event Viewer, *Windows Logs*, *Application*, source `BlueOnyxPrism` |
| Linux | `/var/lib/blue-onyx-prism/blue_onyx_prism_config.json` | `sudo journalctl -u blue-onyx-prism` |
| macOS | `/usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json` | `sudo sh -c 'tail -n 200 /var/log/blue-onyx-prism/*'`: the folder has one file per day |
| Docker | `deploy/config/blue_onyx_prism_config.json` in the folder you cloned | `docker logs blue-onyx-prism` |

- **The log** is also on the *Logs* page of the web UI, once you are signed in.
- **To change the config file**, open it in an editor with administrator rights and save it. Windows, in
  PowerShell started with *Run as administrator*:
  `notepad C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json`. Linux, macOS and Docker:
  `sudo nano <file>`. The running service reads it again within a few seconds. **Then look at the log.** If it
  says the file has a mistake, correct it at once: until then the service goes on with the settings it had,
  but it would not start with that file, and a save in the web UI replaces your change.
- **To run a command on the service's config**, take the line for your system and put the command in place of
  `tls-fingerprint` at its end, for example `... user reset-password NAME`. The web UI shows some of these
  lines whole, for your install, with a **Copy** button: the setup page (`setup-code`), Config's *Accounts* tab
  (`user reset-password NAME`, `admin-token`).

Windows, in PowerShell started as administrator (right-click Start, then *Terminal (Admin)* or *Windows
PowerShell (Admin)*). An archive install: with the program's own folder:

```powershell
& "C:\Program Files\Blue Onyx Prism\blue-onyx-prism.exe" --config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json tls-fingerprint
```

Linux, in a terminal; `sudo` asks for your own password:

```sh
sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json tls-fingerprint
```

macOS:

```sh
sudo -u _blueonyx /usr/local/blue-onyx-prism/blue-onyx-prism --config /usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json tls-fingerprint
```

Docker, on the machine that runs it. A command that asks you something (`user ...`, `hf-login`) needs
`docker exec -it` instead of `docker exec`. If your container has another name, put that in. If Docker
answers "permission denied", put `sudo` in front:

```sh
docker exec blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json tls-fingerprint
```

An archive you start by hand, without a service, has `blue_onyx_prism_config.json` beside the program: leave
`--config` out.

## Blue Iris gets no detections, or says the AI server is offline

**Cause.** Blue Iris does not reach the service, the service has no model ready yet, or it refuses the machine
Blue Iris runs on.

**Fix.** Check in this order:

1. **Is the service running and ready?** On the server, open `http://127.0.0.1:32168/v1/status` in a browser.
   It needs no sign-in. On a server without a screen: `curl http://127.0.0.1:32168/v1/status`.
   - No answer: the service is not running. Start it ([Controlling the
     service](install.md#controlling-the-service)); if it stops again, the log says why.
   - Another page, or an error page: another program has the port, often CodeProject.AI ([Port 32168 is
     already in use](#port-32168-is-already-in-use)).
   - `"ready":true`: at least one model can detect. If Home says *Not ready* all the same, the default model
     cannot: follow Home's banner. Else go on with step 2.
   - `"status":"initializing"`: it is still downloading or compiling, which can take minutes the first time.
     Home shows the progress.
   - `"status":"failed"`: no model could load. Home and the log say why.
2. **Is the address right?** In Blue Iris, *Settings* > *AI*, the port is `32168`, the plain HTTP one. Not
   `32169`: that is the web UI over HTTPS, which Blue Iris does not speak. On the same machine the address is
   `127.0.0.1`, else the server's IP address: the command `tls-fingerprint` lists it ([the full
   command](#config-file-log-and-commands-on-each-system)), with Docker `hostname -I` on the host. Blue Iris
   needs no account.
3. **Blue Iris on another machine: does it reach the server?** On the Blue Iris machine, open
   `http://<server address>:32168/v1/status` in a browser. If the same text comes as in step 1, go on with
   step 4. If not, something between the two is closed:
   - *The server's firewall.* The Windows installer opens the port for the server's own subnet, on networks
     Windows calls Domain or Private. On a Public network, or for a machine on another subnet, see
     [Firewall](../../packaging/windows/README.md#firewall). The Linux and macOS installers open no port: if
     a firewall runs there, allow TCP 32168 in it.
   - *Another network.* The service answers only its own local network. If it refused the address, the log
     says so, with the line to add to `allowed_networks` ([Local network
     only](network-and-accounts.md#local-network-only)).
   - *`bind_address`.* With `127.0.0.1` the service answers only the server itself. The default is `0.0.0.0`.
   - *Docker.* The compose file alone opens the port on the Docker host only: [Docker](install.md#docker),
     "Open the ports", opens it to your network.
4. **Is Blue Iris refused?** The detection API answers only the server itself until you add the other machine:
   see [the next entry](#blue-iris-on-another-machine-is-refused-403). Step 3 works also for a refused
   machine, because `/v1/status` answers the whole local network.
5. **Do requests arrive?** On the *Stats* page a model's *Requests* rise with each alert Blue Iris sends. If
   they do not, check the camera's AI settings and use "Trigger now" ([Blue Iris
   setup](install.md#blue-iris-setup)).

## Blue Iris on another machine is refused (403)

**Cause.** Blue Iris cannot sign in, so the detection API has a list of who may use it, `detection_clients`.
By default that is only the machine the service runs on. (In Docker it is the whole local network.)

**Fix.**

1. Sign in to the web UI. Home names each refused address with the line to set for it, and so does the log:

   ```json
   "detection_clients": ["this machine", "192.168.1.20/32"]
   ```

   Go on only if you know the address: it should be the machine Blue Iris runs on. (`/32` means this one
   address; without it the entry means the same.)
2. Open the config file on the server ([where it is and
   how](#config-file-log-and-commands-on-each-system)) and search it for `detection_clients`:
   - Not there: put Home's line directly under the first `{`, with a comma at its end.
   - There: replace the whole entry and keep the comma after it. The entry ends at its `]`, which can be
     several lines further down; a value without `[`, such as `"lan"`, ends at its closing quote. Home's line
     contains the addresses you allowed before.

   The Config page shows this setting but cannot change it.
3. Save. It applies within a few seconds, without a restart, and Home's message goes away.

Give the Blue Iris machine a fixed address in your router, or it is refused again when its address changes.
`"detection_clients": "lan"` allows every machine on the local network instead.
Details: [Detection clients](network-and-accounts.md#detection-clients).

## Blue Iris shows `Unknown model`

**Cause.** The name in the camera's custom models field is not the name of a model that is loaded.

**Fix.** Look the names up on *Config* > *Models*: the *Name* column, for the models with *Load* ticked. If
the one you want is not in the list, tick *Show ... disabled models* under it, then the model's *Load*, and
press **Save models**. Then enter the name in Blue Iris, or leave the field empty to use the default model.
Upper and lower case do not matter, nor does a file ending such as `.onnx`.

On the server, `http://127.0.0.1:32168/v1/vision/custom/list` shows the same names in a browser, without
signing in.

## The browser warns about the certificate

**Cause.** This is expected. The service makes its own certificate, and browsers trust only certificates that
an authority they know has signed. The connection is encrypted all the same; what the browser cannot tell is
whether it reached your server. You check that once, by comparing the certificate's fingerprint.

**Fix.**

1. On the server, run `tls-fingerprint`
   ([the full command](#config-file-log-and-commands-on-each-system)). It prints a line
   `SHA-256 fingerprint:`.
2. In the browser, open the certificate from the warning page:
   - Chrome and Edge: click *Not secure* left of the address, then the entry about the certificate.
   - Firefox: *Advanced...*, then *View Certificate*.
3. Compare its SHA-256 fingerprint, the one of the *certificate*, not of the *public key*. Colons and upper or
   lower case do not matter.
4. If the two are the same, go on to the page (*Advanced*, then the link or button to continue).

**When to stop.** If the two differ, do not go on and do not type your password: the page is not from the
server you ran the command on. Check the address you opened.

The warning comes back with a new certificate and under another address, and some browsers ask again after a
while. As long as the fingerprint is the same, it is still your server.

How the certificate works, when it is renewed, and how to use one of your own:
[Trusting the certificate](network-and-accounts.md#trusting-the-certificate).

## The password is forgotten, or the sign-in page says to wait

**A forgotten password.** Set a new one on the server: take the line for your system, with your account's name
for `NAME`.

Windows, in PowerShell started as administrator (right-click Start, then *Terminal (Admin)* or *Windows
PowerShell (Admin)*):

```powershell
& "C:\Program Files\Blue Onyx Prism\blue-onyx-prism.exe" --config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json user reset-password NAME
```

Windows, unpacked and started by hand: right-click an empty place in the program's folder, then *Open in
Terminal* (Windows 10: Shift and right-click, then *Open PowerShell window here*):

```powershell
.\blue-onyx-prism.exe user reset-password NAME
```

Linux, in a terminal; `sudo` asks for your own password first:

```sh
sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json user reset-password NAME
```

macOS, in the Terminal app; `sudo` asks for your own password first:

```sh
sudo -u _blueonyx /usr/local/blue-onyx-prism/blue-onyx-prism --config /usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json user reset-password NAME
```

Linux or macOS, unpacked and started by hand: in a terminal in the program's folder, as the user who starts it:

```sh
./blue-onyx-prism user reset-password NAME
```

Docker, on the machine that runs it:

```sh
docker exec -it blue-onyx-prism /app/blue-onyx-prism --config /app/config/blue_onyx_prism_config.json user reset-password NAME
```

It asks for the new password twice (at least 15 characters; nothing shows while you type), signs the account
out everywhere and clears its wait. If you forgot the name too, `user list` shows the accounts.

**"Too many attempts. Wait ... s, then try again."** Wrong passwords, someone else's too, make the next try
wait, up to 15 minutes. Nothing is locked for good: wait and use the right password, or end the account's wait
on the server with `user unlock NAME`. (A wait of up to a minute can be for your address instead; `unlock` does
not end that one.) Every limit:
[Wrong passwords](network-and-accounts.md#wrong-passwords).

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
5. Docker: the container needs the number of the host's `render` group ([Docker](install.md#docker), "The
   GPU").
6. Windows, installed from the archive with `scripts\install_service.ps1`: if GPU access fails under the
   service's own account, stop the service (`net stop BlueOnyxPrismService`) and run the script again, as in
   [Windows service (archive)](install.md#windows-service-archive), with another `-Account`, for example
   `-Account LocalSystem` ([Service account and permissions](install.md#service-account-and-permissions) lists
   the choices).
7. Windows, installed with the MSI: its setup has no such option, and its service always runs under its own
   account. If the current driver and a restart of the PC do not help, please report it with the
   [diagnostics](#collecting-diagnostics-for-a-bug-report). If you need another account, change to the
   archive's script: uninstall the MSI, which from version 0.3.0 on [keeps your
   data](install.md#uninstalling-keeps-your-data), then follow [Windows service
   (archive)](install.md#windows-service-archive) and use step 6. `LocalSystem` gives the service full control
   of the PC, so take it only if nothing else helps.

## A page says the config file cannot be used

**Cause.** The config file was edited, and the service cannot use it as it is: a comma or a quote is missing,
or a setting has a value it does not take. The service keeps running with the settings it had. *More* in the
red box names the reason, with the line for most mistakes, and the file.

**Fix.** Correct the file and save it. The service reads it again within 2 s and the box goes away. You need
no restart.

- **Do it before the service stops.** It does not start again with such a file, for example when the computer
  restarts ([below](#the-service-does-not-start-after-a-change-to-the-config-file)).
- **A save on a page replaces the file** with the settings in use plus that change; the Config page asks
  first. Your edited file is kept beside it as `<config file>.bad-<date>-<time>`. The log names it, and so
  does a grey box on every page for 10 minutes. Only the account the service runs as can read that copy (and
  root; on Windows it gets the folder's permissions). To get your edits back, copy them from there into the
  config file. Delete the copy when you no longer need it: the service never does.
- **"comes from a later version"**: an older version is running on the newer one's file. No setting can be
  saved. Install the later version again, or put back a copy of the file from before the upgrade.
- **"cannot read its config file"**: the account the service runs as has no right to read the file, or
  another program holds it. No setting can be saved.
  [Give the file back to the service](#the-service-may-not-read-its-own-files).

## A page says the config file has a setting it does not know

**Cause.** A name in the config file is misspelled (`confidence_treshold`), stands in the wrong section, or
belongs to a later version. The service uses the rest of the file and ignores that setting, so its default
applies. *More* in the grey box shows the setting that was probably meant. The log says the same, also when a
command reads the file.

**Fix.** Correct the name in the file and save it. The service reads it again within 2 s and the box goes away.
Every setting is in the [configuration reference](../reference/config.md). Do it before you save something on a
page: the next save that changes a setting removes the unknown name, and its value, from the file.

## The service may not read its own files

**Cause.** The log or a page says "Permission denied" or "Access is denied" for a file in the data folder. The
file belongs to another account, mostly because it was put there by hand: a restored backup, a file edited as
another user, a moved folder. A command you ran says the same when it lacked the service's rights: then only run
it as the message says.

**Fix.** Give everything in the data folder back to the service, then
[restart it](install.md#controlling-the-service). If you chose another account or data folder at the
installation, put yours in.

Linux:

```sh
sudo chown -hR blueonyx: /var/lib/blue-onyx-prism/
```

macOS:

```sh
sudo chown -hR _blueonyx:_blueonyx /usr/local/var/blue-onyx-prism/
```

If a backup program keeps its copies as hard links on the same disk, install the same version again instead (deb
and rpm: with the [reinstall command](install.md#linux-packages-deb-rpm)): the installer gives the files back
too, and leaves hard-linked ones alone.

Windows, in PowerShell started as administrator:

- **The log names a file.** Put its path from the log in place of `FILE`. It then gets the rights of its folder; a
  file in `auth` stays closed to everybody but the service and administrators:

  ```powershell
  icacls "FILE" /reset /L
  ```

- **The whole `dataset`, `training` or `models` folder in the data folder.** Put its path in place of `FOLDER`. Use
  this only for these three, never for the data folder itself, `auth` or `tools`, which have rights of their own,
  and not for a folder that the config puts somewhere else, such as `D:\dataset`: the service would lose its
  right to it ([how to give it again](install.md#service-account-and-permissions)).

  ```powershell
  Stop-Service BlueOnyxPrismService
  icacls "FOLDER" /reset /T /C /L
  Start-Service BlueOnyxPrismService
  ```

- **The log names the data folder itself or `auth`.** Run the installer (`.msi`) of your version again and choose
  *Repair*. Installed from the archive: `Stop-Service BlueOnyxPrismService`, then `scripts\install_service.ps1`
  with the same options as the first time. Both set the rights of these two folders again. If they stop with an
  error instead, because the data folder was put there by hand, the error (for the `.msi`, its log) says what to
  do.

Docker, on the machine that runs it (with `sudo` in front if Docker answers "permission denied"):

```sh
docker run --rm --user 0 --volumes-from blue-onyx-prism --entrypoint chown blue-onyx-prism:latest -hR openvino: /app/config /app/cache /app/data /app/models
```

Unpacked and started by hand: the files belong to the user who starts the program. On Linux and macOS, files of
another user are there mostly after one start with `sudo`. Go to the program's folder in a terminal (`cd`); the
line does nothing anywhere else:

```sh
test -f blue-onyx-prism && sudo chown -hR "$(id -un):" .
```

## The service does not start after a change to the config file

**Cause.** The service refuses to start with a config file it cannot use, rather than run with other settings
than yours.

**Fix.**

1. Read the reason in the log. It names the file, what is wrong and mostly the line.

   | System | Config file | Where the reason is | What the service does |
   |---|---|---|---|
   | Windows | `C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json` | Event Viewer, *Windows Logs*, *Application*, source `BlueOnyxPrism` (not in the files of `log_path`: that setting is in the file it cannot use) | tries again for 60 s, then stops with service-specific exit code 4; Windows starts it again |
   | Linux | `/var/lib/blue-onyx-prism/blue_onyx_prism_config.json` | `journalctl -u blue-onyx-prism -n 50` | ends with exit code 1; systemd starts it again after 5 s |
   | macOS | `/usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json` | `/var/log/blue-onyx-prism-launchd/stdout.log` (read it with `sudo`) | ends with exit code 1; launchd starts it again after 10 s |
   | Docker | `deploy/config/blue_onyx_prism_config.json` | `docker compose logs` | ends with exit code 1; Docker starts it again |

2. Correct the file in a text editor, as administrator or with `sudo`. Or put a working copy over it, for
   example one from your backup: on Linux and macOS `sudo cp <copy> <config file>` (it keeps the file's
   owner), on Windows `Copy-Item <copy> <config file>` in an administrator PowerShell. A file named
   `<config file>.bad-<date>-<time>` is an edit that was not in use when a page saved over it, mostly because
   the service could not use it: step 3 shows whether it is good.
3. Check the file. This command only reads it: it prints the reason and ends with exit code 1, or lists the
   models and downloads when the file is good.

   Windows, in PowerShell started as administrator:

   ```powershell
   & "C:\Program Files\Blue Onyx Prism\blue-onyx-prism.exe" --config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json list-resources
   ```

   Linux:

   ```sh
   sudo -u blueonyx /opt/blue-onyx-prism/blue-onyx-prism --config /var/lib/blue-onyx-prism/blue_onyx_prism_config.json list-resources
   ```

   macOS:

   ```sh
   sudo -u _blueonyx /usr/local/blue-onyx-prism/blue-onyx-prism --config /usr/local/var/blue-onyx-prism/blue_onyx_prism_config.json list-resources
   ```
4. The service starts by itself at its next try, on Windows within about 2 minutes. To start it at once:
   [Controlling the service](install.md#controlling-the-service).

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

## The server's IP address changed

**Cause.** Most routers hand out addresses that can change. The service itself follows the change without a
restart, but everything that names the old address has to be told.

**Fix.** Give the server a fixed address in your router (often called a DHCP reservation), so it happens only
once. Then change the address where it is used:

| Where | What to do |
|---|---|
| Blue Iris on another machine | *Settings* > *AI*: enter the new address. On the same machine it uses `127.0.0.1` and nothing changes. |
| Bookmarks and the icon on a phone's home screen | Open `https://<new address>:32169/`, sign in and make them again. |
| `bind_address` | Only if you set it to the old address (the default is `0.0.0.0`): enter the new one in the config file and [restart the service](install.md#controlling-the-service). |
| Docker | The address in `docker-compose.override.yml` ([Docker](install.md#docker), "Open the ports"): change it, then `docker compose up -d`. |
| `allowed_hosts` | Nothing: it holds names, and the web UI answers under any IP address. |
| The certificate | Nothing: it stays the same. The browser may warn again, because the address is new to it: [compare the fingerprint](#the-browser-warns-about-the-certificate), which has not changed. |
| Scripts and Prometheus that check the certificate | The certificate names the addresses the server had when it was made. Run `tls-regenerate` and give them the new `cert.pem` ([The metrics token, for Prometheus](network-and-accounts.md#the-metrics-token-for-prometheus)). Browsers ask once more then. |

**If the Blue Iris machine's address changed instead**, only `detection_clients` needs the new address:
[Blue Iris on another machine is refused](#blue-iris-on-another-machine-is-refused-403). The same goes for
`allowed_networks`, if you listed that machine there by its address.

## The disk is full

**What stops.** Detection goes on. With less than 1 GB free:

- the log warns `low disk space under ...`;
- collecting frames stops, and Home says so. It starts again by itself once 1.25 GB is free;
- annotated images (`save_image_path`) are no longer saved;
- logs and caches may fail.

A download stops before it would leave less than 1 GB free: before it starts or, for an archive, before it is
unpacked. Its row on the *Resources* card says how much to free, and in which folder. Then press *Download*
(or *Export*) again; what is downloaded already is kept for that. Until then an installed version stays in
use. A footage import stops before the disk is full, and says so.

A model export or a job on the *Train* pages that has to set up its Python environment first stops before it
downloads anything when that would leave less than 1 GB free, and says how much to free. What a failed or
cancelled setup downloaded takes space too. The next try uses it, so clearing it does not help that try. (A
training run asks for the whole room before it starts, also after such a setup.) If you need the space for
something else, press *Clear* on *uv package cache* (below); the packages are then downloaded again.

**Fix.** First look at what fills the disk, with your system's own tools (Windows: *Settings* > *System* >
*Storage*). Often it is not this service: Blue Iris's recordings can be the largest part, and Blue Iris has
its own limits for them. What the service keeps is listed, with sizes, on *Config* > *Resources* > *Storage*:

1. Under *Safe to clear*, press *Clear* where it is worth it. These files are made or downloaded again when
   needed.
2. Under *Your data*, press *Remove* on review exports you no longer need. The model export toolchain, the
   training environment and runtimes you do not use are removed on the *Resources* card and the *Train* tab.
3. On *Train* > *Collect*, lower *Max size (GiB)* and press **Save**. This deletes the oldest collected frames
   beyond it for good, but none you worked on and none with boxes waiting for review.
4. Docker: old images take space too ([Upgrade a Docker install](install.md#upgrade-a-docker-install)).

The service also deletes by itself what it can make again, old log files, and collected frames and saved
images past their limits; never your labels, exports, models or training runs: [Disk use: the Storage
card](web-ui.md#disk-use-the-storage-card) and the dataset's [Disk](../training/collect.md#disk) rules.

## Windows error 1053 or `ServicesPipeTimeout`

**Cause.** The service did not report to Windows in time.

**Fix.** Reboot once after installing: the timeout registry value applies at boot.

## `Unable to find the openvino_c library`

**Cause.** The OpenVINO runtime is not where the service looks for it. The service starts all the same, so
Home and the log say this, and no model runs on OpenVINO until it is found. When the message also says
`loading ... failed`, the library is there but does not load: with no other runtime the service then does not
start, and tries again. When it says `This process holds ...`, that library was loaded but does not work: repair
or replace it before you restart.

**Fix.** Run `blue-onyx-prism setup-openvino`, or set `openvino_dir` / `OPENVINO_INSTALL_DIR`. Then
[restart the service](install.md#controlling-the-service) or the program.
On Windows the release zip and the MSI ship the Visual C++ runtime next to the exe; a build of your
own needs the Visual C++ redistributable.

## Home warns that `openvino_dir` or `onnxruntime_dir` names a folder without the library

**Cause.** The config names a runtime folder that was deleted, is empty or is mistyped, for example the
`openvino` folder of a release archive you removed. The service starts all the same: it uses the runtime it
downloads, or until that is there an OpenVINO that is installed on the system, and the warning says which one.
With `auto_download` off and no other runtime there, no model runs until you download one (*Config*,
*Resources*).

**Fix.** Correct the key in the config file, or remove it. `openvino_dir` must name the install folder, the one
that contains `runtime`, not the folder with the library itself (such as `/usr/lib/x86_64-linux-gnu`);
`onnxruntime_dir` the folder that directly holds the library. Then
[restart the service](install.md#controlling-the-service) or the program. The service never changes the key
itself. When the warning names the environment variable `OPENVINO_INSTALL_DIR`, that variable decides, with or
without the key, and an OpenVINO that the service downloads is not used: correct or unset it too.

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
4. A reason that starts with `installed: set the default model to it` means that the service runs on another
   ONNX Runtime package, for example DirectML while CUDA is installed too. A process holds only one, and the
   first model that uses ONNX Runtime decides which, the default model before the others. Set the default model
   to the device (*Config*, *Models*), save, then restart the service or the program. Until then that model runs
   on the CPU.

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

## Collecting diagnostics for a bug report

Signed in to the web UI, open `https://<server address>:32169/v1/diagnostics`: the browser downloads one zip.

When the web UI does not open, make the zip with the command `diagnostics`
([the full command](#config-file-log-and-commands-on-each-system)):

| System | The command at the end of the line | Then |
|---|---|---|
| Windows | `diagnostics --out $HOME\bop-report` | The zip is in the folder `bop-report` of your user folder |
| Linux, macOS | `diagnostics --out /tmp` | Only the service's account can read it: `sudo chown -h "$USER" /tmp/blue-onyx-prism-diagnostics-*.zip` makes it yours |
| Docker | `diagnostics --out /app/config` | The same, in `deploy`: `sudo chown -h "$USER" config/blue-onyx-prism-diagnostics-*.zip` |

While the service runs, this is the same zip as that of the web UI, with the service's recent log. When the
service does not answer, the command makes the zip from the files and says why. On Linux and Docker that one
holds no log unless the config sets `log_path`. Attach the log too:
`sudo journalctl -u blue-onyx-prism --since "2 days ago" > bop-log.txt`, or
`docker logs blue-onyx-prism > bop-log.txt 2>&1`. When the container does not run, that log is all there is.

- **It holds**: version and OS, devices, resources, the config, the newest 5 MB of the log files,
  metrics and a benchmark summary.
- **It never holds**: camera frames, labels, datasets, model weights, the admin token or a Hugging
  Face token. Their values are also scrubbed from every file. A zip that the command made without the
  service is scrubbed only of those in the data folder that the config file names.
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
- [Install](install.md): services, accounts, runtimes and [upgrading](install.md#upgrading)
- [Command line reference](../reference/cli.md)
- [Reporting problems and security issues](../../README.md#reporting-problems-and-security-issues)
