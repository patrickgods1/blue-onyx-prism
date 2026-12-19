# Windows installer (MSI)

Per-machine MSI built with WiX Toolset v7 (pinned 7.0.0; v4+ schema in `main.wxs`).

## Build locally

```powershell
cargo build --release --locked --bins
.\packaging\windows\build-msi.ps1 -Version 0.1.0 -BinDir target\release -OutFile dist\blue-onyx-prism-0.1.0.msi
```

`build-msi.ps1` needs the built `blue-onyx-prism.exe` in `-BinDir` (it fetches the runtime DLLs with it), installs the `wix` dotnet tool and the Util/Firewall/UI extensions (all 7.0.0) when
`wix` is missing or another version, generates `obj\License.rtf` from `LICENSE`, and runs `wix build -acceptEula wix7`
(WiX 7 requires accepting its OSMF EULA). Needs a .NET SDK (8+). `-Version` must be numeric `x.y.z`.

## What it installs

- `C:\Program Files\Blue Onyx Prism`: service exe, CLI, tray exe (`blue-onyx-prism-tray.exe`), benchmark exe, LICENSE, THIRD_PARTY_LICENSES.md, README.md,
  and the Visual C++ runtime (`vcruntime140.dll`, `vcruntime140_1.dll`, `msvcp140.dll`), so no VC++ redistributable is
  needed. `stage-vcruntime.ps1 -Cli <blue-onyx-prism.exe>` takes them from the pinned `tool:vc-runtime` wheel (`src/resources/catalog/tools.rs`),
  fetched by that exe into a temp folder, not from the build machine's Visual Studio (Microsoft-signed, exactly the pinned
  14.44.35211.0, versions and SHA-256 in the build log); the release zip has the same files. Windows looks in the program
  folder before System32, so the exes and the OpenVINO / ONNX Runtime DLLs they load use these copies; `smoke-test.ps1`
  checks the running service loaded them from there.
- Service `BlueOnyxPrismService` (auto start, its virtual account `NT SERVICE\BlueOnyxPrismService`, its own SID
  (`sc sidtype ... unrestricted`, custom action `SetServiceSidType`); every version before S1d ran it as
  `NT AUTHORITY\LocalService` with that SID in its token, and an upgrade switches it), started `--config "C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json"`;
  restarts after 5 s / 30 s / 120 s (count reset after 1 h). Its only required privilege is `SeChangeNotifyPrivilege`:
  the SCM removes every other one from the process, as `scripts\install_service.ps1` does.
- `C:\ProgramData\BlueOnyxPrism`: config, models, cache, logs. It fails closed (`scripts\data_folder.ps1`, installed
  into the program folder and run as SYSTEM by the deferred custom action `BopDataFolder` after InstallFiles, before
  the service is installed or started; WixQuietExec copies its lines into the MSI log):
  - **A new folder** is made in one call with its owner (Administrators) and a protected DACL, so it is never writable
    by another account, not even for an instant (`ProgramData`'s inherited entries let every user create files and
    turn an empty folder into a junction). There is no `CreateFolder` for it: Windows Installer would make it with
    those inherited entries first.
  - **An existing folder** is used only when it is a real folder (not a junction or other reparse point), owned by
    Administrators or SYSTEM, its DACL protected and no allow entry giving a write, delete or permission right to
    anyone but Administrators, SYSTEM and the service (its SID; LocalService on a folder of an install from before the
    service had its own SID, whose DACL is then rewritten as below) (a NULL DACL fails). Anything else (0.1.0 and 0.2.0 left it
    inherited and writable by Users) stops the install with exit code 1603, a line starting `Blue Onyx Prism setup
    stopped:` in the log, the error dialog pointing at README "Upgrading from 0.2.0 or earlier" (`en-us.wxl`), and
    nothing changed in the folder. Nothing is repaired or moved aside. `MajorUpgrade Schedule="afterInstallInitialize"`
    puts the old version's removal inside the transaction, so a refused upgrade leaves it installed and running.
    `AllowSameVersionUpgrades="yes"` makes an MSI of the installed version an upgrade too: WiX gives every build its own
    ProductCode, so without it a rebuilt MSI was installed beside the first one.
    With 0.2.0 or earlier installed (an `Upgrade` row, `BOP_OLD_RELEASE`; a development build numbered 0.2.0 too,
    unless it wrote the marker `HKLM\SOFTWARE\BlueOnyxPrism` `DataFolderRule` = 1 that every build with this rule
    writes, `BOP_RULE_MARKER`), two launch conditions stop setup before InstallInitialize instead, so no old version's
    removal is ever rolled back (its rollback would put files back as SYSTEM): anything at the data folder's place, a
    folder (`DirectorySearch`, `BOP_OLD_DATADIR`) or a file any user can make there (`FileSearch`,
    `BOP_OLD_DATAFILE`), with the README's step in the message; and the old service exe outside
    `C:\Program Files\Blue Onyx Prism` (`ComponentSearch` on its component GUID, the same in 0.1.0 and 0.2.0,
    `BOP_OLD_PROGRAM`), whose setup let you choose a folder other accounts may change: uninstall it first, with the
    data folder set aside, because its uninstall deletes it. The marker keeps the next build, still numbered 0.2.0,
    from stopping over an install of this one.
  - No folder above it may let another account rename or delete it, and the program folder must pass the same
    owner and write check (it is fixed at `C:\Program Files\Blue Onyx Prism`: the custom action runs from there).
    The custom actions pass the folders Windows Installer resolved (`-BopRoot "[DATADIR]\"`, the folder of the
    config the service starts with, and `-BopProgramFolder "[ProgramFiles64Folder]Blue Onyx Prism"`); the script stops
    unless they are the folders Windows knows and it runs from `<program folder>\scripts`, a folder it can name (a
    `DATADIR=` or `CommonAppDataFolder=` on the command line would otherwise have it check one folder while the
    service uses another). As SYSTEM it loads only Windows
    PowerShell's own modules (`PSModulePath` set first: a folder of the machine's path others can write could
    otherwise plant one).
  - Its DACL is then made exactly: Administrators/SYSTEM full control; the service's SID modify on what is inside
    (inherit-only) and, on the folder itself, modify without DELETE (it cannot rename the folder away); OWNER RIGHTS
    read-permissions only, inherited by everything (what the service creates is owned by its account, and an owner may
    otherwise always rewrite a DACL; what a version before S1d made is owned by LocalService, so without the entry
    every other service running as LocalService could give itself the HTTPS key); Users read and execute on the folder and the files directly in it only
    (`(OI)(NP)`: the tray reads the port from the config; the service replaces that file on every save, so a grant on
    the file itself would not last). Subfolders have no entry for Users. `auth` (the HTTPS key, the accounts; made the
    same way when missing) has its own protected DACL: the same without Users; `tools\hf` (the Hugging Face token of
    `hf-login`) too, the service's SID read. A folder of an earlier install (LocalService modify) is rewritten to this,
    and what is inside follows through inheritance. What that install's service made for LocalService itself, which
    inheritance does not reach (a folder it gave a protected DACL, such as `training`, and explicit entries on files
    such as the config), and anything another LocalService process could have re-permissioned there, is reset first:
    every file and folder with an explicit entry, a protected DACL or a NULL DACL inherits again with no explicit entry
    (`icacls /reset`), by a walk that never enters or changes a link (`Reset-BopLocalServiceBelow`). An entry it cannot
    reset is named in a `Blue Onyx Prism data folder WARNING:` line of the MSI log (the smoke test fails on one) and
    left, and so is a file that needs a reset and also has a name outside the root (a hard link: a reset would change it
    there too), all of them on one WARNING line with their count; hard links with every name inside the root (training
    runs, review exports) are reset like any file (`fsutil hardlink list`, by path, best effort); no later setup walks again. Since S1d the service runs as
    its virtual account, in a logon session of its own: another process running as LocalService can no longer open
    the service's process (under LocalService it could, and the SID was only defence in depth). Commands that write here, such as `hf-login` or a `fetch` by hand,
    need an elevated terminal. `smoke-test.ps1` checks each DACL entry by SID and mask (`Get-Acl`), the SID type, that
    the service's process belongs to its virtual account (`BopWaitServiceExit` counts it by that SID), and, from a
    scheduled task running as LocalService (no service SID), that `auth\tls\key.pem` can be neither read nor opened
    for WRITE_DAC, with a control file that task owns, which it can open for WRITE_DAC, and that the service's process
    cannot be opened for PROCESS_VM_READ (the task's own process can, the control). Round 8 installs a copy of this
    MSI whose service runs as LocalService (`msi-edit.ps1`: StartName, version 0.0.1, new product and package codes),
    then upgrades it with this MSI; the account switches, the data and the HTTPS key stay.
  - What a folder that passes holds is not checked: only the accounts above could have written it. A folder that a
    pre-release build protected after making it (mkdir, then icacls) could have been changed in between; set such a
    folder aside the way the README describes for 0.2.0.
  - Windows PowerShell must run in Full Language mode; under an application control policy that forces Constrained
    Language the install stops and says so.
- Application event log source `BlueOnyxPrism`, firewall rules `Blue Onyx Prism (<PORT>)` and
  `Blue Onyx Prism HTTPS (<HTTPS_PORT>)` (see below), Start Menu shortcuts "Blue Onyx Prism" (the tray icon app) and
  "Blue Onyx Prism Web UI" (`https://localhost:32169/`; the browser warns once about the self-signed certificate, compare
  its SHA-256 fingerprint with `blue-onyx-prism.exe --config C:\ProgramData\BlueOnyxPrism\blue_onyx_prism_config_service.json tls-fingerprint`;
  the first account is created there with the one-time code that the same command with `setup-code` prints, from an
  administrator terminal).
- Tray app: `HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Run\BlueOnyxPrismTray` starts it at login for every user.
  A running tray is terminated (WiX `CloseApplication`) before an upgrade or uninstall replaces/removes its exe. The
  installer does not launch it at the end (it starts at the next login or from the Start Menu).

## Firewall

The rules `Blue Onyx Prism (<PORT>)` (plain HTTP, Blue Iris) and `Blue Onyx Prism HTTPS (<HTTPS_PORT>)` (the web UI)
allow their TCP port for the service's program (`blue-onyx-prism-service.exe`) only, from the local subnet only, on
the Domain and Private network profiles. Another program that listens on the port, the console `blue-onyx-prism.exe`
included, gets no rule from setup. A Blue Iris on the same subnet, or on the same PC, needs nothing more. Two cases do:

- **Blue Iris on another subnet or VLAN.** Add your own rule, for that machine's address, in an elevated PowerShell:

  ```powershell
  New-NetFirewallRule -DisplayName "Blue Onyx Prism (Blue Iris)" -Direction Inbound -Action Allow `
      -Protocol TCP -LocalPort 32168 -RemoteAddress 192.168.20.5 -Profile Domain,Private `
      -Program "C:\Program Files\Blue Onyx Prism\blue-onyx-prism-service.exe"
  ```

  An uninstall does not remove this rule: `Remove-NetFirewallRule -DisplayName "Blue Onyx Prism (Blue Iris)"`.
- **This PC's network is set to Public.** Windows often picks Public for a new network, and the rule does not apply
  there. Check with `Get-NetConnectionProfile`, and make a trusted network Private:
  `Set-NetConnectionProfile -InterfaceAlias Ethernet -NetworkCategory Private`.

## Properties

`PORT` (default 32168) and `HTTPS_PORT` (default 32169): firewall rule ports only; also set `port` / `https_port` in the
config if you change them. They must differ (the install refuses otherwise).

- Setup remembers both ports (`HKLM\SOFTWARE\BlueOnyxPrism`, `Port` and `HttpsPort`). An upgrade keeps them; one given
  on its command line wins, each port for itself. An uninstall removes the rules of the remembered ports.
- A repair (`msiexec /f`) keeps the remembered ports and ignores `PORT` and `HTTPS_PORT`. To change a port without
  upgrading, uninstall (the data stays) and install again with the new one.
- 0.2.0 and earlier did not remember `PORT`. If you installed one with a port of your own, pass `PORT` once more when you
  install this version: the old version's rule is then replaced. Otherwise it stays, open to any program on that
  port: `Remove-NetFirewallRule -DisplayName "Blue Onyx Prism (<port>)"`.

Example:
`msiexec /i blue-onyx-prism.msi /qn /norestart PORT=8080 HTTPS_PORT=8443` (without `/norestart`, a silent install that finds a file in use may restart the machine). The install folder cannot be changed: `INSTALLFOLDER=` is refused before anything is installed (`RefuseInstallFolder`), and an upgrade of an install in a folder an older version let you pick goes to `C:\Program Files\Blue Onyx Prism`. `MsiLogging` is on (`voicewarmup`), so even an install without `/l*v` leaves a log (`%TEMP%\MSI*.LOG`) that the error dialog names.

`REMOVEDATA=1` on uninstall deletes the data folder (below), and only when it passes the same check; a folder that
fails stays, with a line in the log. The delete is `blue-onyx-prism-service.exe --remove-data-folder <folder>`, run as
SYSTEM from the program folder before its files go: it opens every entry by handle relative to its parent and deletes
a junction, symbolic link or mount point as the link, never entering it (Rust's `std::fs::remove_dir_all`), so the
service's account, which may change the folder, cannot steer it elsewhere by swapping a subfolder for a link during
the delete, as it could with `rd /s` (which lists a folder, then works by path). A file the stopping service still
holds is tried again for 10 s, then left with a line in the log. Without the exe the folder stays (never `rd`). Only
the value `1` does. `KEEPDATA=1` asked for keeping
that folder before it became the default: it is still accepted, so old scripts work, and wins over `REMOVEDATA=1`.

## Uninstall

An uninstall removes the program files, the service, both firewall rules, the event source, the Run
value, the shortcuts, `HKLM\SOFTWARE\BlueOnyxPrism` and, when the program folder is the default
`C:\Program Files\Blue Onyx Prism`, anything the program created there (a folder the user picked
keeps files the MSI did not install).

It keeps the data folder `C:\ProgramData\BlueOnyxPrism`: config, downloaded runtimes, models, logs
and, unless they were pointed elsewhere, the dataset, reviewed labels and training runs, which no
download brings back. A reinstall picks the folder up when it passes the check above. To delete it too,
which cannot be undone:

```powershell
msiexec /x <file>.msi REMOVEDATA=1    # the MSI of the installed version; then nothing is left behind
Remove-Item -LiteralPath C:\ProgramData\BlueOnyxPrism -Recurse -Force    # or by hand, after an uninstall (elevated)
```

Removing the old version during an upgrade keeps both folders' data. The tray's lock file in the
user's temp folder is deleted when the tray exits (also when the uninstall terminates it).

An installed version uninstalls by its own rules, from the MSI Windows cached for it. Up to 0.2.0
that means the data folder goes unless `KEEPDATA=1` is passed: upgrade first, then uninstall the new
version. `smoke-test.ps1` checks all of this for the current MSI: a plain uninstall, `KEEPDATA=1`
and `REMOVEDATA=1`.

## Coexistence with scripts\install_service.ps1

The MSI refuses to install when the service exists and was not installed by this MSI (marker value
`HKLM\SOFTWARE\BlueOnyxPrism\Installer`). Run `scripts\uninstall_service.ps1` first. Upgrades of the MSI itself are not blocked.
The MSI does not change `ServicesPipeTimeout`.

## CI smoke test

`smoke-test.ps1 -Msi <path> [-Port 32168] [-HttpsPort 32169] [-Rounds 1,2,3,4,5,6,7,8] [-RebuiltDir <dir>]` (elevated): installs, checks service/account/HTTP/config, the
data folder's owner, reparse attribute and exact DACL (read with icacls and `Get-Acl`, not with the script under test), the
`auth` folder's protected DACL (no Users), the required privileges, both firewall rules' program, port, scope and profiles and the tray
exe, Run value and shortcuts (the tray is not run), uninstalls, checks cleanup.

- Refused with exit 1603, the reason in the log, no product and the folder unchanged (owner, DACL and SHA-256 of every
  file): another `INSTALLFOLDER`; another `DATADIR`; a data folder a non-admin made first, with a file in it; a data
  folder that is a junction a non-admin made (its target unchanged).
- A fresh install while a non-admin (`junction-racer.ps1`: the runner's token with Administrators deny-only, no
  privileges, Medium integrity) tries `FSCTL_SET_REPARSE_POINT` on the data folder as fast as it can. It must see the
  folder and fail with access denied (5) on every try. A control run first, in the same job, shows the racer converts a
  `ProgramData` folder made with `New-Item` (as main's MSI made the data folder before setting its ACL). This shows the
  folder never has inherited permissions while the racer looks; it is not a proof for every timing, which follows from
  `CreateDirectory` with a security descriptor applying it as the folder is created.
- Install, repair (`/fa`), plain uninstall: the data stays. An install over that folder keeps it. The folder given a
  0.2.0 ACL and a token is refused and unchanged; the README's manual step (rename to `BlueOnyxPrism.old`, install,
  copy the dataset back with `robocopy /E /XJ /COPY:DAT`, which leaves a junction planted in it behind, never the
  config) then succeeds, and `KEEPDATA=1` keeps the data. A token in `tools\hf` of a trusted
  folder gets its protected DACL. The delete `REMOVEDATA=1` runs is raced first: an account with Administrators
  removed from its token turns 50 empty subfolders into mount points to an administrators-only canary and back, over
  and over, while the delete runs; `rd /s /q` must be caught at least once (or the race proves nothing), the installed
  exe never, in 5 runs. Then `REMOVEDATA=1` removes everything, and the log holds the exe's line.

These are nine rounds (1: refusals and the racer; 2: install; 3: plain uninstall; 4: the 0.2.0 folder and the manual
step; 5: the token folder; 6 and 7: a repair each, from nothing to nothing: 6 with the service stopped first, 7 with
the service running, as a user would run it; 8: an upgrade from a LocalService build of this MSI, from nothing to
nothing; 9: a second build of the same version over this MSI, from nothing to nothing: one product, the second build's
program files and the data are left). Round 9 takes the second build from `-RebuiltDir` (`SMOKE_REBUILT_DIR`), so it is
not in the default list. Rounds 2 to 5 start from what the one before left on disk.

Every install checks that there are exactly the two firewall rules, for the expected ports, and that the registry
remembers them; every uninstall, which is never given a port, that no rule is left. Round 2 installs without ports (the
defaults); 6 and 7 repair an install with ports of its own, 6 with other ports on its command line and 7 with none,
and both keep the installed ones; 8 upgrades without ports and keeps the old version's; 9 passes `PORT` only, which
wins over the remembered one, while the HTTPS port stays.
`packaging.yml` runs each round as a step of its own (`SMOKE_ROUNDS`), the repairs last, after the upgrade test, so a lost
runner still shows its round in the step list; each round and its sub-steps also print a timed `::notice::` line.
`release.yml` runs rounds 1 to 7 in one step and round 8 in the next, and not round 9, since it makes one build. Round 7 guards the stop's wait (`BlueOnyxPrismServiceStop`, `Wait="yes"`)
and the wait for the process after it (`BopWaitServiceExit`, which waits only for processes of that name whose token
user (`GetOwnerSid`, no name lookup, so it also works once the old service is deleted) is LocalService or the service's own
SID (or whose owner cannot be read: counted while it runs), plus, while that SID still has a name, every process
`Get-Process -IncludeUserName` lists under it (a list it cannot make stops an install; an uninstall names it in the line,
which fails the smoke test), so another account's process of the same name cannot hold up a repair or an upgrade; its
`Blue Onyx Prism stop wait:` line is required in the repair's log; before the repair, round 7 runs that line from
`main.wxs` against the running service with a 2 s limit, which must count its process and exit 1): without them the repair replaced the program's files while the stopping service was still exiting,
started the service inside the same transaction and took the hosted runner down ("lost communication", no log). An
uninstall (also the old version's removal inside an upgrade) runs the same line as `BopWaitServiceExitOnRemove`, after
the stop and before `BopDataFolderRemove` and RemoveFiles, which never stops it (`Return="ignore"`). The line bounds
every CIM call (`-OperationTimeoutSec 30`) and itself (90 s, then it ends: exit 1 on an install, 0 on an uninstall), as
WixQuietExec never kills it. Every uninstall of this MSI in the smoke and upgrade tests must log its
`Blue Onyx Prism stop wait:` line (round 5 also before the data folder's delete), saying `0 still running`; when the
service's process ran before `msiexec /x`, it must have ended before msiexec returned, and the line must have counted it
or listed after it ended (the line names when it listed; `Get-BopUninstallWait`). After every uninstall and `Stop-Service` the tests themselves wait at most 60 s for the service's
process, held by a handle opened before (`bounded.ps1`: `Get-ServiceProcess`, `Wait-ServiceProcessEnd`), fail when it
still runs, and say in a `::notice::` when it ended, measured from the moment the uninstall or stop returned (before
it: while it still ran). A racer is held by its process handle, so stopping it never reaches a process that got its id
later.

`zip-smoke-test.ps1` (`packaging.yml` after the rounds, and `release.yml`) tests the release archive's service
install the same way: an install in the layout of an earlier `install_service.ps1` (config and data beside the exe,
the service's grants on that folder, a file the service made there, the service registered without `--config`) and
this release extracted to a new folder. Every refused run must leave the machine as it was: the owner, DACL,
attributes, size and time of every entry of both folders, the data root's place and a junction's target, the
service's registry key and what `sc.exe` shows of it, the firewall rules, the script's registry state and the event
log source. Refused: the run from the old folder; the run from the new folder (the old layout beside the exe the
service runs), whose message gives the steps by hand; the same with data but no config; three service command
lines that are not a quoted full `.exe` path (`\??\`, an unquoted path, an unclosed quote), each naming
`sc.exe delete`; after the old folder's
`uninstall_service.ps1` (which must leave that folder as it was), an install dir holding a folder moved in from one
that let Authenticated Users modify (an inherited entry) and one holding a junction. Then a fresh install: the data
root, `auth` and the install dir exactly their DACLs, both firewall rules for the service's exe only (one of them made
before for any program), nothing below the install dir with an entry of its own, the old
folder unchanged, the service disabled (`-NoStart`) with `--config`. Then README's steps: `sc.exe query` says
STOPPED; a probe copies the old dataset's junction, directory symbolic link and file symbolic link with
`robocopy /E /XJ` and with `/E /XJD /XJF` and prints (`::notice`) which of them each copied; `robocopy /E /XJD /XJF` of
`dataset`, `models` and `training` (`/XD work`) inherits the data root's DACL, copies none of the three links nor the
file they point at, and leaves out a run's `work`; a directory symbolic link planted in the copied dataset is refused
by the next run, naming it; the old config copied in is refused (no `download_dir`, then a relative `cache_dir` that
names the install dir) and passes once fixed, the service still disabled; `--remove-data-folder` deletes the old
folder without touching what its links pointed at; the run without `-NoStart` sets the service automatic and it
starts as its virtual account and writes its config in the data root; a second run, whose walk now covers what the
service wrote, passes and leaves that config alone; `uninstall_service.ps1` keeps the data root and names
`--remove-data-folder`, which then deletes it.

`test-service-layout.ps1` (run by `tests/it/service_layout_script.rs`, no administrator rights, nothing outside its
temporary folder changed) runs `scripts\service_layout.ps1` in both PowerShells: the reading of a service's command
line (only a quoted full drive path of an `.exe` without `%`, optionally with arguments; everything else refused),
the `--config` argument and the uninstall script's pattern for it, the earlier layout's signs (empty folders do not
count), the refusal's steps and the stray CLI config's message, which permission entries count as open (inherited and inherit-only ones included, over
SDDL text) and the install dir walk on a temporary tree (an inherited entry, hard links inside and outside, by the
short name too, a junction refused and its target kept), which entries count as the service's grant (an allow entry
that files and folders inherit with at least Modify; read-only, deny, inherited, container-only or another account's
entries do not), the refusal's account note (none for the virtual account or LocalSystem, `icacls` for LocalService and
NetworkService, disable and sign out for a named account), which permission entries below the data root let another
account in (`Get-BopUntrustedEntry` over the DACLs the MSI, this script and the service write, which pass, and
LocalService, Users' own read, an inherited Modify, OWNER RIGHTS or CREATOR OWNER beyond their limits, another account,
a NULL DACL and a conditional entry, which do not), the profile folders (the long name of this user's profile among
them) and the data root walk on a tree past 260 characters (a junction anywhere named, one inside `tools` not, none
entered).

`test-data-folder.ps1` (run by `tests/it/data_folder_script.rs`, no administrator rights) tests the rule over SDDL text,
the install and remove entry points on temporary folders and `install_service.ps1 -CheckOnly` (install dirs in a
profile, relative or by a short name refused; a folder the config names that holds files granted only when its DACL
already grants the service Modify (a read-only entry refused); `collect.dir`, `collect.review_dir`, `training.dir`; a
folder in `auth` or `tools\hf` refused; a key in another case, and two keys differing only in case, refused; a
junction in the copied dataset refused, one elsewhere in the root too, one inside `tools` passing; a data root naming LocalService, on
itself, on a protected `auth\tls` or on a file; permissions the walk cannot read; `-Account` LocalService and
NetworkService, by either name; a copied config's `openvino_dir` in an open folder or in a profile; a model, its
classes, a TLS file, a training or benchmark image folder in a folder every user can write or that does not exist, a
model file every user can change, and a model in an administrators' folder, which passes). `upgrade-test.ps1`
installs a published release (packaging.yml: the latest, then 0.2.0); when it is 0.2.0 or earlier, the upgrade must be refused by the launch condition before
any change (its message in the log, no InstallInitialize, the old service's process untouched, the data unchanged),
also with a file where the data folder was, then the manual step (without the config, whose one edit is typed in
again; the dataset through robocopy past a planted junction) must make it succeed. Then the old release installed
into a folder of its own (`INSTALLFOLDER=C:\BopOld-...`) must stop the upgrade at the other launch condition, and,
when this build is numbered like the old release (so the upgrade uses a stand-in one patch above it), an install of
this build must upgrade to that stand-in: the `DataFolderRule` marker.

Every program the smoke and upgrade tests start (msiexec, icacls, the CLI) runs through `bounded.ps1`'s `Invoke-Bounded`:
stdin closed and a time limit (msiexec 5 min); a hang prints `Show-Diagnostics` (service and Windows Installer state, whether
an installation holds the `_MSIExecute` mutex, processes, free memory, who holds the ports, the msiexec log and the service log
tails, recent events), ends the program with every process it started through the Job object it runs in (also one whose
parent already ended; never by a process id, which Windows reuses) and fails naming what hung. The smoke and upgrade
tests also put themselves in a kill-on-close job (`Enter-BopJob`), so killing one ends everything it started.
`packaging/smoke-test-installers.sh` runs the smoke test (or the rounds of one step) with its output in
`dist/smoke-<rounds>.log`, copied to the step's output every 2 s, and a deadline (`SMOKE_TEST_TIMEOUT`, default 10 min
for one round, 20 for more, under the step's 25): past it, it kills pwsh (by the id of the child it has not reaped yet,
so still its own) and that job ends the rest (a process left behind could hold the step's output open), then
`diagnose.ps1` writes `dist/smoke-diagnostics-<rounds>.log`. `test-bounded.ps1` (run by `tests/it/bounded_script.rs`,
no administrator rights) checks the job kills and the wait. None of this helps when the runner itself dies ("The hosted runner lost communication with
the server": no step log, no artifacts), which is how the stuck Windows smoke tests of 2026-11-09, -14 and -16 ended.
