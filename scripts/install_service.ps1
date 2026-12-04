#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs Blue Onyx Prism as a Windows service (BlueOnyxPrismService).
.DESCRIPTION
    Trust checks first, before anything on the machine changes (an existing service is only
    stopped, so nothing holds files in the folders checked); a refusal throws and leaves the rest
    as it was. Owners are compared as SIDs; trusted are Administrators, SYSTEM and you (the account
    running this script), plus the service account for what it created. The shared rules live in
    data_folder_trust.ps1 beside this script (the MSI runs the same file):
    - The install dir: refused when it is a link, owned by anyone else, or writable by Users,
      Authenticated Users, Everyone or INTERACTIVE (e.g. a folder made under C:\, which inherits
      Authenticated Users Modify: another account could have changed the programs in it). Then its
      ACL is reset: protected, Administrators and SYSTEM full control, Users read and execute on the
      folder and the files directly in it only (the exes, the config the tray reads), nothing in the
      folders below. Then every entry directly in it that is a link or has another owner is moved
      aside (<name>.untrusted-<time>-<random>, nothing deleted); an .exe or .dll with another owner
      is refused instead (it sits beside the programs).
    - download_dir, when it names another folder: refused when it is a network path or a folder
      that is not this program's own (a drive root, Windows' folders, a profile, the install dir or
      a folder above it), or when it exists without this program's data (auth\ or .installed.json)
      and is not empty or not yours. Otherwise it is made or adopted like the MSI's data folder:
      moved aside and made again when it is a link or owned by anyone else, its rebuildable folders
      (openvino, onnxruntime, tools, cache, auth) moved aside when its DACL was not protected, then
      protected, then every entry directly in it with another owner moved aside.
    Then:
    - Creates the Application event log source "BlueOnyxPrism"
    - Raises ServicesPipeTimeout to 600000 ms so the service has time to compile models on first start
      (machine-wide; the previous value is recorded under HKLM:\SOFTWARE\BlueOnyxPrism and
      uninstall_service.ps1 restores it)
    - Registers the service (auto start) pointing at blue-onyx-prism-service.exe, running as the
      virtual account "NT SERVICE\BlueOnyxPrismService" by default (no password, no rights beyond
      what this script grants). A failure from here to the firewall rules removes the service again.
    - The service account gets Modify only on its data: models, cache, tools, the runtime
      download dirs (openvino, onnxruntime, .downloads), the service config file and the files it
      keeps next to it, plus any download_dir / models_dir / cache_dir / save_image_path /
      log_path the config names (never a shared folder, see download_dir above: warned instead).
      It can create new files in the install dir (staging dirs, the config's temp file) but cannot
      change the exe or the files shipped with it. Data folders this script creates get a
      protected DACL (no Users).
    - Restricts the service token: service SID type "unrestricted" (the NT SERVICE\BlueOnyxPrismService
      SID is in the token, so the ACL grants above apply under any account) and required
      privileges SeChangeNotifyPrivilege only (every other privilege is removed from the process)
    - Creates <data root>\auth (the HTTPS certificate's key) with a protected DACL of its own:
      Administrators and SYSTEM full control, the service account Modify, no Users
    - Configures automatic restart on failure and firewall rules for the HTTP and HTTPS ports,
      both limited to the local subnet and the Domain and Private network profiles
    - Sets the preshutdown timeout to 75 s (blue-onyx-prism-service.exe --set-preshutdown-timeout),
      so an OS restart gives the service time for its bounded stop
.PARAMETER InstallDir
    Directory containing blue-onyx-prism-service.exe (default: the parent of this script's folder).
.PARAMETER Port
    Plain HTTP port (Blue Iris) to open in Windows Firewall (default 32168).
.PARAMETER HttpsPort
    HTTPS port of the web UI to open in Windows Firewall (default 32169). Both only name the
    firewall rules: set `port` / `https_port` in the config to the same values.
.PARAMETER Account
    Account to run the service as. Default: the virtual account NT SERVICE\BlueOnyxPrismService.
    "LocalSystem" restores the old behavior (full control of the machine; only if GPU access fails
    under the virtual account). "DOMAIN\user" or ".\user": you are prompted for the password; the
    account needs the "Log on as a service" right.
.PARAMETER NoStart
    Do not start the service after installing.
#>
param(
    [string]$InstallDir = (Split-Path -Parent $PSScriptRoot),
    [int]$Port = 32168,
    [int]$HttpsPort = 32169,
    [string]$Account = "",
    [switch]$NoStart
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ServiceName = "BlueOnyxPrismService"
$DisplayName = "Blue Onyx Prism"
$EventSource = "BlueOnyxPrism"
$VirtualAccount = "NT SERVICE\$ServiceName"
$ConfigName = "blue_onyx_prism_config_service.json"
if ($HttpsPort -eq $Port) {
    throw "-Port and -HttpsPort are both $Port; the service needs two ports (plain HTTP for Blue Iris, HTTPS for the web UI). Pass two different values."
}

# The trust rules shared with the MSI (Test-BopLink, Test-BopTrusted, Test-BopBroadWrite,
# Invoke-BopBefore, Invoke-BopAfter, ...). Dot-sourced: its param block defines $Root and $Phase
# here (empty), so this script uses neither name.
$TrustScript = Join-Path $PSScriptRoot "data_folder_trust.ps1"
if (-not (Test-Path -LiteralPath $TrustScript)) {
    throw "$TrustScript is missing; it ships beside this script. Unpack the whole release archive again."
}
. $TrustScript

# Run sc.exe and fail on a non-zero exit code (sc.exe never throws on its own; it reports
# errors on stdout, so stderr is not redirected: under "Stop" Windows PowerShell would throw on
# the first stderr line before the exit code could be read).
function Invoke-Sc {
    $out = & sc.exe @args
    if ($LASTEXITCODE -ne 0) {
        throw "sc.exe $($args -join ' ') failed (exit $LASTEXITCODE): $out"
    }
}

# Run icacls and fail on a non-zero exit code.
function Invoke-Icacls {
    $out = & icacls.exe @args
    if ($LASTEXITCODE -ne 0) {
        throw "icacls $($args -join ' ') failed (exit $LASTEXITCODE): $out"
    }
}

# Stop and delete a service if present; wait until the SCM has really removed it. While
# services.msc, Event Viewer or another tool holds a handle, `sc.exe delete` only marks the
# service for deletion and a new `sc.exe create` would fail with 1072, so this throws instead.
function Remove-ServiceIfPresent([string]$Name) {
    $svc = Get-Service -Name $Name -ErrorAction SilentlyContinue
    if (-not $svc) { return }
    if ($svc.Status -ne "Stopped") { Stop-Service $Name -Force; Start-Sleep -Seconds 2 }
    Invoke-Sc delete $Name
    for ($i = 0; $i -lt 60 -and (Get-Service -Name $Name -ErrorAction SilentlyContinue); $i++) {
        Start-Sleep -Milliseconds 500
    }
    if (Get-Service -Name $Name -ErrorAction SilentlyContinue) {
        throw "Service $Name is marked for deletion but still registered after 30 s. Another program (services.msc, Event Viewer, Task Manager) probably holds it open. Close those windows (or reboot) and run this script again."
    }
}

# A full path without a trailing backslash ("." or "D:/x" name the same folder as the install dir
# or "D:\x"); compare the results case-insensitively.
function Get-FullDir([string]$Path) { return [System.IO.Path]::GetFullPath($Path).TrimEnd('\') }

# Why $Full is a folder this script must not take over or open to the service ($null when it may):
# a network path, a drive or share root, Windows' own folders, C:\Users or a profile folder in it,
# or the install folder or one above it.
function Get-SharedReason([string]$Full) {
    if ($Full -like "\\*") { return "a network path (its permissions are the file server's, which this script cannot check)" }
    if ($Full -match '^[A-Za-z]:$') { return "a drive root" }
    $usersDir = Get-FullDir "$env:SystemDrive\Users"
    $exact = @($env:SystemRoot, $env:ProgramFiles, ${env:ProgramFiles(x86)}, $env:ProgramData, $env:PUBLIC, $usersDir) |
        Where-Object { $_ } | ForEach-Object { Get-FullDir $_ }
    if ($exact -contains $Full) { return "a folder Windows or every user shares" }
    $parent = Split-Path -Parent $Full
    if ($parent -and (Get-FullDir $parent) -ieq $usersDir) { return "a user profile folder" }
    if ($InstallFull -ieq $Full -or $InstallFull.StartsWith("$Full\", [System.StringComparison]::OrdinalIgnoreCase)) {
        return "the install folder or a folder above it"
    }
    return $null
}

# Reset the ACL of everything below $Dir to what it inherits (explicit grants of earlier installs
# dropped). Not icacls's recursive /T switch: that follows junctions (measured: it reset files behind a
# junction two levels down), and this runs as an administrator. So one icacls per folder for the
# entries directly in it (/L: a link's own ACL, never its target's), descending into real folders
# only.
function Reset-InheritedTree([string]$Dir) {
    $todo = [System.Collections.Generic.List[string]]::new()
    $todo.Add($Dir)
    for ($i = 0; $i -lt $todo.Count; $i++) {
        $children = @(Get-ChildItem -LiteralPath $todo[$i] -Force)
        if ($children.Count -eq 0) { continue }
        Invoke-Icacls (Join-Path $todo[$i] "*") /reset /C /L /Q
        foreach ($c in $children) {
            if ($c.PSIsContainer -and -not ($c.Attributes -like "*ReparsePoint*")) { $todo.Add($c.FullName) }
        }
    }
}

$InstallDir = (Resolve-Path $InstallDir).Path.TrimEnd('\')
$exe = Join-Path $InstallDir "blue-onyx-prism-service.exe"
if (-not (Test-Path $exe)) {
    throw "blue-onyx-prism-service.exe not found in '$InstallDir'. Pass -InstallDir."
}
if (-not (Test-Path (Join-Path $InstallDir "openvino"))) {
    Write-Warning "No 'openvino' folder next to the service exe. Run 'blue-onyx-prism setup-openvino' first."
}
if ($InstallDir -like "$env:SystemDrive\Users\*") {
    Write-Warning "The install dir is under a user profile; its ACL is reset to Administrators/SYSTEM full and Users read-only. Prefer e.g. C:\Program Files\BlueOnyxPrism."
}
$InstallFull = Get-FullDir $InstallDir

$useSystem = $Account -ieq "LocalSystem" -or $Account -ieq "NT AUTHORITY\SYSTEM"
$runAs = if ($Account -and -not $useSystem) { $Account } elseif ($useSystem) { "LocalSystem" } else { $VirtualAccount }

# --- Trust checks -------------------------------------------------------------------------------
# Well-known SIDs, so the script works on non-English Windows.
$Admins = "*S-1-5-32-544"; $System = "*S-1-5-18"; $Users = "*S-1-5-32-545"; $CreatorOwner = "*S-1-3-0"

# A folder's owner may always change its DACL (implicit WRITE_DAC), so a folder owned by an
# account without admin rights (one it created, or an archive it unpacked) could undo everything
# below and plant DLLs the service loads. Trusted owners, as SIDs: Administrators, SYSTEM and the
# account running this script; for what the service writes (its config, downloads), also the
# service's own account. "sc.exe showsid" derives a virtual account's SID from the service name,
# before the service exists.
$CurrentUserSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$ServiceSid = $null
if ($useSystem) {
    $ServiceSid = "S-1-5-18"
} elseif ($Account) {
    try {
        $ServiceSid = ([System.Security.Principal.NTAccount]$Account).Translate([System.Security.Principal.SecurityIdentifier]).Value
    } catch { Write-Warning "Could not read the SID of $Account ($_); what it created in the data folders will be moved aside." }
} else {
    $showSid = (& sc.exe showsid $ServiceName) -join " "
    if ($showSid -match "SERVICE SID:\s*(S-1-5-80-[0-9-]+)") { $ServiceSid = $Matches[1] }
}
$Owners = @($BopAdminSids + @($CurrentUserSid))
$ServiceOwners = @(@($Owners + @($ServiceSid)) | Where-Object { $_ })
function Show-Owner([string]$Path) {
    $o = Get-BopOwnerSid $Path
    if ($o) { return $o }
    return "an owner that cannot be read"
}

# Stop (not delete) a running service first: it holds DLLs in the folders checked below, and a
# folder with an open file cannot be moved aside.
foreach ($name in @("BlueOnyxOpenVINOService", $ServiceName)) {
    $svc = Get-Service -Name $name -ErrorAction SilentlyContinue
    if ($svc -and $svc.Status -ne "Stopped") {
        Write-Host "Stopping $name for the checks ..."
        Stop-Service $name -Force
        Start-Sleep -Seconds 2
    }
}

# The install folder holds the exes the service and you run, so it cannot be moved aside: a link,
# another owner, or a folder other accounts could write in (one made under C:\ inherits
# Authenticated Users Modify) is refused, since the programs in it may have been changed already.
if (Test-BopLink $InstallDir) {
    throw "$InstallDir is a link (junction or symlink): the programs the service runs would live wherever it points. Copy the files into a folder you create as administrator (for example C:\Program Files\BlueOnyxPrism) and run this script from there."
}
if (-not (Test-BopTrusted $InstallDir $Owners)) {
    throw "$InstallDir is owned by $(Show-Owner $InstallDir), not Administrators, SYSTEM or you: that account could change the programs the service runs. Copy the files into a folder you create as administrator (for example C:\Program Files\BlueOnyxPrism) and run this script from there."
}
if (Test-BopBroadWrite $InstallDir) {
    throw "Other accounts (Users, Authenticated Users or Everyone) can write in $InstallDir, so the programs in it may have been changed. Unpack the release archive again into a folder only administrators can write (for example C:\Program Files\BlueOnyxPrism, not a folder made directly under C:\) and run this script from there."
}

# Users read and execute on the folder itself and the files directly in it ((OI)(NP): the exes, the
# DLLs next to them, the config the tray reads its port from), nothing in any folder below it:
# frames, labels, logs, downloaded runtimes and tools stay closed to other accounts.
Write-Host "Resetting the ACL of $InstallDir (Administrators/SYSTEM full, Users read+execute on its own files) ..."
Invoke-Icacls $InstallDir /inheritance:r /grant:r "${Admins}:(OI)(CI)F" "${System}:(OI)(CI)F" "${Users}:(OI)(NP)RX" /Q
# Now that no one else can add entries: a program file beside the exes with another owner is
# refused; any other entry that is a link or has another owner is moved aside.
foreach ($item in @(Get-ChildItem -LiteralPath $InstallDir -Force -File)) {
    if (@(".exe", ".dll") -contains $item.Extension.ToLowerInvariant() -and -not (Test-BopTrusted $item.FullName $Owners)) {
        throw "$($item.FullName) is owned by $(Show-Owner $item.FullName), not Administrators, SYSTEM or you, or is a link: it sits beside the programs and may be loaded by them. Unpack the release archive again into a new folder (for example C:\Program Files\BlueOnyxPrism) and run this script from there."
    }
}
Invoke-BopAfter $InstallDir $ServiceOwners
# Everything below inherits that ACL again (explicit grants from earlier installs are dropped).
Reset-InheritedTree $InstallDir

# The data root: download_dir (relative to the install dir), else the install dir.
$dataRoot = $InstallDir
$cfgFile = Join-Path $InstallDir $ConfigName
if (Test-Path $cfgFile) {
    try {
        $cfgJson = Get-Content -Raw $cfgFile | ConvertFrom-Json
        $dl = $cfgJson.PSObject.Properties["download_dir"]
        if ($dl -and $dl.Value) {
            $dataRoot = if ([System.IO.Path]::IsPathRooted($dl.Value)) { $dl.Value } else { Join-Path $InstallDir $dl.Value }
        }
    } catch { Write-Warning "Could not read $cfgFile ($_); protecting $InstallDir\auth." }
}
$dataRoot = Get-FullDir $dataRoot

# A data root elsewhere: protected like the MSI's data folder, but only a folder this script makes,
# one that already holds this program's data (auth\ or .installed.json), or an empty one of yours:
# taking over another folder would change who can read the files in it, and opening a shared
# one to the service would let a compromised service change them.
if ($dataRoot -ine $InstallFull) {
    $why = Get-SharedReason $dataRoot
    if ($why) {
        throw "download_dir $dataRoot is ${why}: this script neither protects it nor lets the service write there. Set download_dir to a local folder of its own (for example D:\BlueOnyxPrism) and run this script again."
    }
    if (Test-BopExists $dataRoot) {
        $ours = (Test-BopExists (Join-Path $dataRoot "auth")) -or (Test-BopExists (Join-Path $dataRoot ".installed.json"))
        if (-not $ours) {
            if (-not (Test-BopTrusted $dataRoot $Owners)) {
                throw "download_dir $dataRoot is owned by $(Show-Owner $dataRoot), not Administrators, SYSTEM or you, or is a link, and holds no Blue Onyx Prism data: that account could change what the service loads from it. Point download_dir at a new folder and run this script again."
            }
            if (@(Get-ChildItem -LiteralPath $dataRoot -Force).Count -gt 0) {
                throw "download_dir $dataRoot already holds other files and no Blue Onyx Prism data (no auth folder or .installed.json); protecting it would change who can read them. Point download_dir at a new or empty folder and run this script again."
            }
        }
    }
    # Moved aside and made again when a link or another owner's; its rebuildable folders moved
    # aside when its DACL was not protected (an older install). A new one is made with its parents.
    if (-not (Test-BopExists $dataRoot)) { New-Item -ItemType Directory -Force -Path $dataRoot | Out-Null }
    Invoke-BopBefore $dataRoot $Owners
    Invoke-Icacls $dataRoot /inheritance:r /grant:r "${Admins}:(OI)(CI)F" "${System}:(OI)(CI)F" "${Users}:(OI)(NP)RX" /Q
    Invoke-BopAfter $dataRoot $ServiceOwners
    Write-Host "Protected $dataRoot (Administrators and SYSTEM, the service account below; Users read its own files only)."
}

# --- Install ------------------------------------------------------------------------------------
# From here on a failure removes the service again, so no half-configured service stays behind.
try {
    Write-Host "Creating event log source $EventSource ..."
    try {
        if (-not [System.Diagnostics.EventLog]::SourceExists($EventSource)) {
            New-EventLog -LogName Application -Source $EventSource
        }
    } catch { Write-Warning "Could not create event log source: $_" }

    # ServicesPipeTimeout is machine-wide (every service's start timeout). Record the value found
    # before the first install (-1 = not set) so uninstall_service.ps1 can put it back, and never
    # lower a larger value someone else set.
    $ControlKey = "HKLM:\SYSTEM\CurrentControlSet\Control"
    $StateKey = "HKLM:\SOFTWARE\BlueOnyxPrism"
    $PipeTimeoutMs = 600000
    $current = (Get-ItemProperty -Path $ControlKey -Name ServicesPipeTimeout -ErrorAction SilentlyContinue).ServicesPipeTimeout
    if (-not (Test-Path $StateKey)) { New-Item -Path $StateKey -Force | Out-Null }
    if ($null -eq (Get-ItemProperty -Path $StateKey -Name PreviousServicesPipeTimeout -ErrorAction SilentlyContinue)) {
        $previous = if ($null -eq $current) { -1 } else { [int64]$current }
        New-ItemProperty -Path $StateKey -Name PreviousServicesPipeTimeout -Value $previous -PropertyType QWord -Force | Out-Null
    }
    if ($null -eq $current -or [int64]$current -lt $PipeTimeoutMs) {
        Write-Host "Setting ServicesPipeTimeout to $PipeTimeoutMs ms (takes effect after reboot; uninstall restores the previous value) ..."
        Set-ItemProperty -Path $ControlKey -Name ServicesPipeTimeout -Value $PipeTimeoutMs -Type DWord
    } else {
        Write-Host "ServicesPipeTimeout is already $current ms; left as is."
    }

    # Pre-rename service (Blue Onyx OpenVINO): remove it so the two don't fight over the port.
    if (Get-Service -Name "BlueOnyxOpenVINOService" -ErrorAction SilentlyContinue) {
        Write-Host "Removing the old BlueOnyxOpenVINOService ..."
        Remove-ServiceIfPresent "BlueOnyxOpenVINOService"
    }
    if (Get-Service -Name $ServiceName -ErrorAction SilentlyContinue) {
        Write-Host "Service already exists; deleting it first ..."
        Remove-ServiceIfPresent $ServiceName
    }

    Write-Host "Registering service $ServiceName (account: $runAs) ..."
    $binPath = "`"$exe`""
    if ($Account -and -not $useSystem) {
        # The password goes to the SCM through a credential object, never on a command line.
        $cred = Get-Credential -UserName $Account -Message "Password for $Account (service logon)"
        New-Service -Name $ServiceName -BinaryPathName $binPath -DisplayName $DisplayName `
            -StartupType Automatic -Credential $cred | Out-Null
        Write-Host "Make sure $Account has the 'Log on as a service' right (secpol.msc > Local Policies > User Rights Assignment)."
    } else {
        Invoke-Sc create $ServiceName binPath= $binPath start= auto DisplayName= $DisplayName obj= LocalSystem
        Invoke-Sc sidtype $ServiceName unrestricted
        if (-not $useSystem) {
            # Virtual account: created by the SCM for this service, no password.
            Invoke-Sc config $ServiceName obj= $VirtualAccount
        }
    }
    Invoke-Sc config $ServiceName type= own
    # Service SID in the token. "unrestricted", not "restricted": a restricted token would need an
    # explicit grant on every file, registry key and device (GPU driver) the process opens. Set
    # again here so the -Account path gets it too.
    Invoke-Sc sidtype $ServiceName unrestricted
    # Required privileges: the SCM removes every privilege not listed from the service process, so
    # even under LocalSystem it runs without SeDebug, SeImpersonate, SeBackup, ... SeChangeNotify
    # (bypass traverse checking) is the one the process needs to open files below folders it
    # cannot list. If a future Windows/driver needs another one, the service fails to start with an
    # access-denied error in the event log: add it here, separated by '/'.
    Invoke-Sc privs $ServiceName SeChangeNotifyPrivilege
    Invoke-Sc description $ServiceName "Blue Iris / CodeProject.AI compatible object detection (OpenVINO / ONNX Runtime)"
    # Restart on every failure (the SCM keeps applying the last action): at once, then after 30 s,
    # then every 2 min; the failure count resets after an hour without one.
    Invoke-Sc failure $ServiceName reset= 3600 actions= restart/5000/restart/30000/restart/120000
    # ...also when the service stops itself with an error code (a start that gave up on a busy port).
    Invoke-Sc failureflag $ServiceName 1
    # Stop timeout at an OS shutdown: the service accepts PRESHUTDOWN, and the SCM then waits for it
    # up to this timeout (Windows' default is 10 s). The service binary sets it to 75 s
    # (runner::SERVICE_MANAGER_STOP), above the service's own 60 s stop bound, through
    # ChangeServiceConfig2 (sc.exe has no such option). A failure only warns: Stop still works.
    & $exe --set-preshutdown-timeout
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "Could not set the preshutdown timeout (exit $LASTEXITCODE); an OS shutdown gives the service 10 s to stop."
    }

    # --- Permissions ----------------------------------------------------------------------------
    if (-not $useSystem) {
        $svcAcct = $runAs
        # The install dir itself: read, plus create files (WD) and folders (AD), this folder only.
        # With CREATOR OWNER Modify (inherit only), what the service creates (staging dirs, the
        # config's temp file, .installed.json, .downloads.lock, benchmark.json) stays writable for
        # it, while the exe and the shipped files remain read-only.
        Invoke-Icacls $InstallDir /grant "${svcAcct}:(OI)(CI)RX" "${svcAcct}:(WD,AD)" "${CreatorOwner}:(OI)(CI)(IO)M" /Q

        # Data dirs (created when missing) and files: Modify, inherited by everything inside.
        $dataDirs = [System.Collections.Generic.List[string]]::new()
        foreach ($d in @("models", "cache", "tools", "openvino", "onnxruntime", ".downloads")) {
            $dataDirs.Add((Join-Path $InstallDir $d))
        }
        # Paths the service config names (relative ones resolve against the install dir; models_dir
        # against download_dir).
        if (Test-Path $cfgFile) {
            try {
                $cfg = Get-Content -Raw $cfgFile | ConvertFrom-Json
                # A key the config omits reads as $null (strict mode would otherwise throw on it).
                $key = { param($n) $m = $cfg.PSObject.Properties[$n]; if ($m) { $m.Value } else { $null } }
                $resolve = {
                    param($p, $base)
                    if (-not $p) { return $null }
                    if ([System.IO.Path]::IsPathRooted($p)) { return $p }
                    return (Join-Path $base $p)
                }
                $cfgRoot = & $resolve (& $key "download_dir") $InstallDir
                if (-not $cfgRoot) { $cfgRoot = $InstallDir }
                foreach ($p in @(
                        (& $resolve (& $key "download_dir") $InstallDir),
                        (& $resolve (& $key "models_dir") $cfgRoot),
                        (& $resolve (& $key "cache_dir") $InstallDir),
                        (& $resolve (& $key "save_image_path") $InstallDir),
                        (& $resolve (& $key "log_path") $InstallDir))) {
                    if ($p) { $dataDirs.Add($p) }
                }
            } catch { Write-Warning "Could not read $cfgFile ($_); grant Modify on its data paths by hand." }
        }
        $granted = [System.Collections.Generic.List[string]]::new()
        foreach ($d in ($dataDirs | Select-Object -Unique)) {
            # Never a shared folder (a network path, a drive root, a profile, the install folder or
            # a folder above it, "." or ".." in the config): the service must not change the exes
            # it runs or files other accounts rely on.
            $why = Get-SharedReason (Get-FullDir $d)
            if ($why) {
                Write-Warning "$d is ${why}: no Modify grant for the service there. Point that setting at a folder of its own."
                continue
            }
            if (-not (Test-Path $d)) {
                # A folder made here: a protected DACL of its own (Administrators and SYSTEM full
                # control, the service account Modify, nothing inherited, nothing for Users).
                New-Item -ItemType Directory -Force -Path $d | Out-Null
                Invoke-Icacls $d /inheritance:r /grant:r "${Admins}:(OI)(CI)F" "${System}:(OI)(CI)F" "${svcAcct}:(OI)(CI)M" /Q
            } else {
                # A folder of yours (a save_image_path or log_path elsewhere): only the grant it needs.
                Invoke-Icacls $d /grant "${svcAcct}:(OI)(CI)M" /C /Q
            }
            $granted.Add($d)
        }
        foreach ($f in @($ConfigName, "benchmark.json", ".installed.json", ".downloads.lock")) {
            $p = Join-Path $InstallDir $f
            if (Test-Path $p) { Invoke-Icacls $p /grant "${svcAcct}:M" /Q }
        }
        Write-Host "Granted $svcAcct Modify on: $($granted -join ', ') and the config file."
        Write-Host "A save_image_path or log_path added later needs: icacls <dir> /grant `"${svcAcct}:(OI)(CI)M`""
    }

    # <data root>\auth (src/private_dir.rs): the HTTPS certificate's private key, later the
    # accounts. The install dir lets Users read, so this folder gets a protected DACL of its own
    # (after the reset above, which would otherwise undo it): Administrators and SYSTEM full
    # control, the service account Modify (it writes its certificate there), no Users. A link in
    # its place was moved aside above; one that appeared since is refused here.
    $authDir = Join-Path $dataRoot "auth"
    if (-not (Test-BopExists $authDir)) { New-Item -ItemType Directory -Path $authDir | Out-Null }
    if (Test-BopLink $authDir) { throw "$authDir is a link (junction or symlink); move it away and run this script again." }
    $authGrants = @("${Admins}:(OI)(CI)F", "${System}:(OI)(CI)F")
    if (-not $useSystem) { $authGrants += "${runAs}:(OI)(CI)M" }
    Invoke-Icacls $authDir /inheritance:r /grant:r @authGrants /Q
    Write-Host "Protected $authDir (Administrators, SYSTEM and the service account only)."

    # Both ports, the local subnet only, on the Domain and Private profiles (never Public: a laptop
    # on a cafe's network keeps the ports closed). An existing rule of an older install gets that
    # scope and those profiles too.
    foreach ($rule in @(
            @{ Name = "Blue Onyx Prism ($Port)"; Port = $Port },
            @{ Name = "Blue Onyx Prism HTTPS ($HttpsPort)"; Port = $HttpsPort })) {
        Write-Host "Firewall rule for TCP $($rule.Port) (local subnet, Domain and Private profiles) ..."
        $existing = Get-NetFirewallRule -DisplayName $rule.Name -ErrorAction SilentlyContinue
        if ($existing) {
            $existing | Set-NetFirewallRule -RemoteAddress LocalSubnet -Profile Domain,Private
        } else {
            New-NetFirewallRule -DisplayName $rule.Name -Direction Inbound -Protocol TCP -LocalPort $rule.Port -RemoteAddress LocalSubnet -Profile Domain,Private -Action Allow | Out-Null
        }
    }
} catch {
    $failure = $_
    Write-Warning "Install failed ($failure); removing the service so no half-configured one stays behind ..."
    try { Remove-ServiceIfPresent $ServiceName } catch { Write-Warning "Could not remove $ServiceName ($_); remove it with uninstall_service.ps1." }
    throw $failure
}

if (-not $NoStart) {
    Write-Host "Starting service ..."
    Start-Service $ServiceName
    Start-Sleep -Seconds 3
    Get-Service $ServiceName | Format-Table -AutoSize
    Write-Host "First start compiles the models; watch https://localhost:$HttpsPort/ (the web UI; the browser warns once"
    Write-Host "about the self-signed certificate: compare its SHA-256 with 'blue-onyx-prism tls-fingerprint') and the"
    Write-Host "Application event log. Blue Iris uses http://<this machine's IP>:$Port/ (plain HTTP, no account)."
    $cli = Join-Path $InstallDir "blue-onyx-prism.exe"
    Write-Host "The first visit creates the first web UI account with the one-time code this prints (as administrator):"
    Write-Host "  & '$cli' --config '$cfgFile' setup-code"
    Write-Host "If the GPU is not used under $runAs, reinstall with -Account LocalSystem."
}

Write-Host ""
Write-Host "Manage with:  net start $ServiceName | net stop $ServiceName | .\scripts\uninstall_service.ps1"
Write-Host "Config file:  $(Join-Path $InstallDir $ConfigName)"
