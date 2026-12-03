#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Installs Blue Onyx Prism as a Windows service (BlueOnyxPrismService).
.DESCRIPTION
    - Creates the Application event log source "BlueOnyxPrism"
    - Raises ServicesPipeTimeout to 600000 ms so the service has time to compile models on first start
      (machine-wide; the previous value is recorded under HKLM:\SOFTWARE\BlueOnyxPrism and
      uninstall_service.ps1 restores it)
    - Registers the service (auto start) pointing at blue-onyx-prism-service.exe, running as the
      virtual account "NT SERVICE\BlueOnyxPrismService" by default (no password, no rights beyond
      what this script grants)
    - Refuses an install dir owned by another account than Administrators, SYSTEM or you (an
      owner can always change the permissions), then resets its ACL: protected, Administrators and
      SYSTEM full control, Users read and execute on the folder and the files directly in it only
      (the exes, the config the tray reads), nothing in the folders below. A runtime folder
      (openvino, onnxruntime, tools) or a download_dir holding this program's data with another
      owner, or a link in its place, is moved aside (<name>.untrusted-<time>, nothing deleted).
      A download_dir elsewhere is protected like the install dir when this script makes it or it
      holds this program's data; a drive root, a profile or a folder above the install dir is
      left as it is (warned). Data folders this script creates get a protected DACL (no Users).
      The service account gets Modify only on its data: models, cache, tools, the runtime
      download dirs (openvino, onnxruntime, .downloads), the service config file and the files it
      keeps next to it, plus any download_dir / models_dir / cache_dir / save_image_path /
      log_path the config names. It can create new files in the install dir (staging dirs, the
      config's temp file) but cannot change the exe or the files shipped with it.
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

$useSystem = $Account -ieq "LocalSystem" -or $Account -ieq "NT AUTHORITY\SYSTEM"
$runAs = if ($Account -and -not $useSystem) { $Account } elseif ($useSystem) { "LocalSystem" } else { $VirtualAccount }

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
    Write-Host "Service already exists; stopping and deleting it first ..."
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
# explicit grant on every file, registry key and device (GPU driver) the process opens. Set again
# here so the -Account path gets it too.
Invoke-Sc sidtype $ServiceName unrestricted
# Required privileges: the SCM removes every privilege not listed from the service process, so
# even under LocalSystem it runs without SeDebug, SeImpersonate, SeBackup, ... SeChangeNotify
# (bypass traverse checking) is the one the process needs to open files below folders it cannot
# list. If a future Windows/driver needs another one, the service fails to start with an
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

# --- Permissions --------------------------------------------------------------------------------
# Well-known SIDs, so the script works on non-English Windows.
$Admins = "*S-1-5-32-544"; $System = "*S-1-5-18"; $Users = "*S-1-5-32-545"; $CreatorOwner = "*S-1-3-0"

# A folder's owner may always change its DACL (implicit WRITE_DAC), so a folder owned by an
# account without admin rights (one it created, or an archive it unpacked) could undo everything
# below and plant DLLs the service loads. Owners are read from the SDDL text (O:BA, O:SY, O:<SID>:
# language-neutral, no account names); trusted are Administrators, SYSTEM and the account running
# this script, plus, for the runtime folders, the service's own account (it downloads them). Nothing
# is taken over recursively (an owner could plant a junction while a walk runs): a data folder with
# another owner, or a junction or symlink in its place, is moved aside as a whole (renamed to
# <name>.untrusted-<time> beside it, nothing deleted; renaming a link renames the link itself, not
# what it points to) and made again. Same rule as the MSI's MoveAsideUntrusted.
$Stamp = Get-Date -Format yyyyMMddHHmmss
$CurrentUserSid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
$ServiceSid = $null
if ($useSystem) {
    $ServiceSid = "S-1-5-18"
} elseif ($Account) {
    try {
        $ServiceSid = ([System.Security.Principal.NTAccount]$Account).Translate([System.Security.Principal.SecurityIdentifier]).Value
    } catch { Write-Warning "Could not read the SID of $Account ($_); runtime folders it created will be moved aside." }
} else {
    $showSid = (& sc.exe showsid $ServiceName) -join " "
    if ($showSid -match "SERVICE SID:\s*(S-1-5-80-[0-9-]+)") { $ServiceSid = $Matches[1] }
}

# The owner of $Dir from its SDDL ("BA", "SY", "LS" or "S-1-..."), $null when it cannot be read.
function Get-OwnerText([string]$Dir) {
    try { $sddl = (Get-Acl -LiteralPath $Dir).Sddl } catch { return $null }
    if ($sddl -match '^O:([^:]+?)[GDS]:') { return $Matches[1] }
    return $null
}

# Whether $Dir is a real folder (no junction or symlink) owned by one of $Trusted.
function Test-TrustedFolder([string]$Dir, [string[]]$Trusted) {
    try { $item = Get-Item -LiteralPath $Dir -Force } catch { return $false }
    if ($item.Attributes -like "*ReparsePoint*") { return $false }
    $owner = Get-OwnerText $Dir
    return ($null -ne $owner -and $Trusted -contains $owner)
}

$RootOwners = @("BA", "SY", "S-1-5-32-544", "S-1-5-18", $CurrentUserSid)
$RuntimeOwners = @(@($RootOwners + @($ServiceSid)) | Where-Object { $_ })

# Rename $Dir to <name>.untrusted-<time> beside it (the folder itself only; a link is renamed as
# the link). $Recreate: make an empty folder in its place.
function Move-Aside([string]$Dir, [bool]$Recreate) {
    $name = (Split-Path -Leaf $Dir) + ".untrusted-" + $Stamp
    Write-Warning "$Dir is not owned by Administrators, SYSTEM or you (owner: $(Get-OwnerText $Dir)), or is a link: moving it aside to $name (nothing is deleted; check it and delete it yourself)."
    Rename-Item -LiteralPath $Dir -NewName $name
    if ($Recreate) { New-Item -ItemType Directory -Path $Dir | Out-Null }
}

# The runtime folders of a data root (programs the service loads or runs: openvino, onnxruntime,
# tools): one with another owner, from an install whose folders Users could write, is moved aside
# and downloaded again later.
function Move-AsideUntrustedRuntimes([string]$Root) {
    foreach ($d in @("openvino", "onnxruntime", "tools")) {
        $p = Join-Path $Root $d
        if ((Test-Path -LiteralPath $p) -and -not (Test-TrustedFolder $p $RuntimeOwners)) { Move-Aside $p $false }
    }
}

# The install folder holds the exes the service runs, so it cannot be moved aside: one owned by
# another account is refused (its owner could replace them).
if (-not (Test-TrustedFolder $InstallDir $RootOwners)) {
    throw "$InstallDir is owned by $(Get-OwnerText $InstallDir), not Administrators, SYSTEM or you (or is a link): that account could change the programs the service runs. Copy the files into a folder you create as administrator (for example C:\Program Files\BlueOnyxPrism) and run this script from there."
}
Move-AsideUntrustedRuntimes $InstallDir

# Users read and execute on the folder itself and the files directly in it ((OI)(NP): the exes, the
# DLLs next to them, the config the tray reads its port from), nothing in any folder below it:
# frames, labels, logs, downloaded runtimes and tools stay closed to other accounts.
Write-Host "Resetting the ACL of $InstallDir (Administrators/SYSTEM full, Users read+execute on its own files) ..."
Invoke-Icacls $InstallDir /inheritance:r /grant:r "${Admins}:(OI)(CI)F" "${System}:(OI)(CI)F" "${Users}:(OI)(NP)RX" /Q
# Everything below inherits that ACL again (explicit grants from earlier installs are dropped).
Invoke-Icacls "$InstallDir\*" /reset /T /C /Q

# --- Data root -----------------------------------------------------------------------------------
# download_dir (relative to the install dir), else the install dir. Paths are compared full and
# case-insensitively ("." or "D:/x" name the same folder as the install dir or "D:\x").
function Get-FullDir([string]$Path) { return [System.IO.Path]::GetFullPath($Path).TrimEnd('\') }
$InstallFull = Get-FullDir $InstallDir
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

# Why $Full is a folder this script must not take over ($null when it may): a drive or share root,
# Windows' own folders, C:\Users or a profile folder in it, or the install folder or one above it.
function Get-SharedReason([string]$Full) {
    if ($Full -match '^[A-Za-z]:$' -or $Full -match '^\\\\[^\\]+\\[^\\]+$') { return "a drive or share root" }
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

# A data root elsewhere: protected like the install folder (Administrators and SYSTEM full
# control, the service account Modify, Users read on its own files only), but only a folder this
# script makes now or one that already holds this program's data (auth\ or .installed.json); one
# with another owner, or a link in its place, is moved aside first. A shared folder (a drive root,
# a profile, ...) keeps its permissions: only the service account's Modify grant below.
if ($dataRoot -ine $InstallFull) {
    $why = Get-SharedReason $dataRoot
    if ($why) {
        Write-Warning "download_dir $dataRoot is $why, so its permissions are left as they are (other accounts may read or change the data there). Set download_dir to a folder of its own (for example D:\BlueOnyxPrism) and run this script again."
    } else {
        $made = $false
        if (-not (Test-Path -LiteralPath $dataRoot)) {
            New-Item -ItemType Directory -Force -Path $dataRoot | Out-Null
            $made = $true
        }
        $ours = $made -or (Test-Path -LiteralPath (Join-Path $dataRoot "auth")) -or (Test-Path -LiteralPath (Join-Path $dataRoot ".installed.json"))
        if (-not $ours) {
            Write-Warning "download_dir $dataRoot holds no Blue Onyx Prism data yet (no auth folder or .installed.json), so its permissions are left as they are. Point download_dir at a new folder to have it protected."
        } else {
            if (-not $made -and -not (Test-TrustedFolder $dataRoot $RootOwners)) { Move-Aside $dataRoot $true }
            Move-AsideUntrustedRuntimes $dataRoot
            $rootGrants = @("${Admins}:(OI)(CI)F", "${System}:(OI)(CI)F", "${Users}:(OI)(NP)RX")
            if (-not $useSystem) { $rootGrants += "${runAs}:(OI)(CI)M" }
            Invoke-Icacls $dataRoot /inheritance:r /grant:r @rootGrants /Q
            Write-Host "Protected $dataRoot (Administrators, SYSTEM and the service account; Users read its own files only)."
        }
    }
}

if (-not $useSystem) {
    $svcAcct = $runAs
    # The install dir itself: read, plus create files (WD) and folders (AD), this folder only. With
    # CREATOR OWNER Modify (inherit only), what the service creates (staging dirs, the config's
    # temp file, .installed.json, .downloads.lock, benchmark.json) stays writable for it, while the
    # exe and the shipped files remain read-only.
    Invoke-Icacls $InstallDir /grant "${svcAcct}:(OI)(CI)RX" "${svcAcct}:(WD,AD)" "${CreatorOwner}:(OI)(CI)(IO)M" /Q

    # Data dirs (created when missing) and files: Modify, inherited by everything inside.
    $dataDirs = [System.Collections.Generic.List[string]]::new()
    foreach ($d in @("models", "cache", "tools", "openvino", "onnxruntime", ".downloads")) {
        $dataDirs.Add((Join-Path $InstallDir $d))
    }
    # Paths the service config names (relative ones resolve against the install dir; models_dir
    # against download_dir).
    $configPath = Join-Path $InstallDir $ConfigName
    if (Test-Path $configPath) {
        try {
            $cfg = Get-Content -Raw $configPath | ConvertFrom-Json
            # A key the config omits reads as $null (strict mode would otherwise throw on it).
            $key = { param($n) $m = $cfg.PSObject.Properties[$n]; if ($m) { $m.Value } else { $null } }
            $resolve = {
                param($p, $base)
                if (-not $p) { return $null }
                if ([System.IO.Path]::IsPathRooted($p)) { return $p }
                return (Join-Path $base $p)
            }
            $root = & $resolve (& $key "download_dir") $InstallDir
            if (-not $root) { $root = $InstallDir }
            foreach ($p in @(
                    (& $resolve (& $key "download_dir") $InstallDir),
                    (& $resolve (& $key "models_dir") $root),
                    (& $resolve (& $key "cache_dir") $InstallDir),
                    (& $resolve (& $key "save_image_path") $InstallDir),
                    (& $resolve (& $key "log_path") $InstallDir))) {
                if ($p) { $dataDirs.Add($p) }
            }
        } catch { Write-Warning "Could not read $configPath ($_); grant Modify on its data paths by hand." }
    }
    foreach ($d in ($dataDirs | Select-Object -Unique)) {
        # Never the install folder or a folder above it ("." or ".." in the config): the service
        # must not change the exes it runs.
        $full = Get-FullDir $d
        if ($InstallFull -ieq $full -or $InstallFull.StartsWith("$full\", [System.StringComparison]::OrdinalIgnoreCase)) {
            Write-Warning "$d is the install folder or a folder above it: no Modify grant for the service there."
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
    }
    foreach ($f in @($ConfigName, "benchmark.json", ".installed.json", ".downloads.lock")) {
        $p = Join-Path $InstallDir $f
        if (Test-Path $p) { Invoke-Icacls $p /grant "${svcAcct}:M" /Q }
    }
    Write-Host "Granted $svcAcct Modify on: $(($dataDirs | Select-Object -Unique) -join ', ') and the config file."
    Write-Host "A save_image_path or log_path added later needs: icacls <dir> /grant `"${svcAcct}:(OI)(CI)M`""
}

# <data root>\auth (src/private_dir.rs): the HTTPS certificate's private key, later the accounts.
# The install dir lets Users read, so this folder gets a protected DACL of its own (after the
# reset above, which would otherwise undo it): Administrators and SYSTEM full control, the service
# account Modify (it writes its certificate there), no Users.
$authDir = Join-Path $dataRoot "auth"
if (-not (Test-Path $authDir)) { New-Item -ItemType Directory -Force -Path $authDir | Out-Null }
$authGrants = @("${Admins}:(OI)(CI)F", "${System}:(OI)(CI)F")
if (-not $useSystem) { $authGrants += "${runAs}:(OI)(CI)M" }
Invoke-Icacls $authDir /inheritance:r /grant:r @authGrants /Q
Write-Host "Protected $authDir (Administrators, SYSTEM and the service account only)."

# Both ports, the local subnet only, on the Domain and Private profiles (never Public: a laptop on
# a cafe's network keeps the ports closed). An existing rule of an older install gets that scope
# and those profiles too.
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
