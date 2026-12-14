<#
.SYNOPSIS
    Installs Blue Onyx Prism as a Windows service (BlueOnyxPrismService).
.DESCRIPTION
    First it checks, and changes nothing until every check passed (the rule of
    scripts\data_folder.ps1, which the MSI uses too; a refusal names the folder and the reason):
    - No process of the service runs (a running service could change the folders while they are
      checked): the service must be stopped (net stop BlueOnyxPrismService) and every process of
      its account gone, waited for up to 60 s: blue-onyx-prism-service.exe running as the
      account the service runs or ran as (its virtual account NT SERVICE\BlueOnyxPrismService,
      LocalSystem, a user's), and while the service exists every process running as the virtual
      account, whatever its name. Checked again after the old service is deleted, before any
      permission is written.
    - The install dir (the folder of blue-onyx-prism-service.exe) is a real folder (no junction or
      link), owned by Administrators, SYSTEM, TrustedInstaller or an administrator's account, and
      nobody else can write to it: the service runs the exe from there and loads the OpenVINO /
      ONNX Runtime DLLs below it. C:\Program Files\BlueOnyxPrism, extracted as administrator,
      passes, and so does a folder an earlier run of this script set up; a folder in a user
      profile or a new one straight under C:\ (where every signed-in user may write) does not.
    - No folder above it (or above the data root) lets anyone else rename or delete it, so
      nobody can put another folder in its place.
    - The data root (download_dir from the config when it names one, else the install dir) is on
      a local NTFS or ReFS drive. A download_dir that exists must be a real folder owned by
      Administrators, SYSTEM or an administrator, its DACL protected, and nobody but those and
      the service account able to write to it; one that does not exist yet is made by this
      script with that DACL (the folder above it must exist). Nothing is repaired or moved: a
      folder that fails stays as it is and the script stops.
    - The folders the service writes (models, cache, tools, openvino, onnxruntime, .downloads,
      auth, tools\hf and the models_dir / cache_dir / save_image_path / log_path the config
      names) are not junctions or links, and the files beside the exe the service gets Modify on
      (the config, benchmark.json, .installed.json, .downloads.lock) are no links and have no
      other name (a hard link shares its permissions with the file under every other name).
    - Each models_dir / cache_dir / save_image_path / log_path the config names gets Modify, so
      one outside the install dir and the data root passes the data root's rule. It is never a
      drive root or anywhere in the Windows folder, Program Files, Program Files (x86),
      ProgramData or the profiles folder (C:\Users), and no folder in its path is named AppData
      or Start Menu, or carries a short (8.3) name or a trailing dot or space. It has no folder
      above it that another account could rename, and, when it exists, it is a real folder owned
      by Administrators, SYSTEM or an administrator that nobody else can write to (a missing one
      is made with a protected DACL: Administrators, SYSTEM, the service account). An existing one
      must have a protected DACL, as the data root, or be empty (it then gets that DACL); one that
      inherits and holds files is refused. None may be the install dir or the data root, or a
      folder above them; one inside either follows that folder's rule instead, and no folder from
      there down to it may be a junction or link (checked again right before each folder is made
      and each grant).
    - Every path (the install dir, download_dir and the folders above) must be a plain drive path:
      a letter, ':\', then names with no further ':' (no \\?\, \\.\, \??\ or network path).
    Then it changes, in this order. A failure from here on is not undone (the old service may
    already be deleted): fix its cause and run the script again, which starts over.
    - Creates the Application event log source "BlueOnyxPrism"
    - Raises ServicesPipeTimeout to 600000 ms so the service has time to compile models on first start
      (machine-wide; the previous value is recorded under HKLM:\SOFTWARE\BlueOnyxPrism and
      uninstall_service.ps1 restores it)
    - Stops and deletes an existing service of this name (and the pre-rename
      BlueOnyxOpenVINOService), then registers the service (auto start) pointing at
      blue-onyx-prism-service.exe, running as the virtual account "NT SERVICE\BlueOnyxPrismService"
      by default (no password, no rights beyond what this script grants)
    - Sets the install dir's own DACL: Administrators and SYSTEM full control, Users read and
      execute. The service account gets Modify only on its data: models, cache, tools, the runtime
      download dirs (openvino, onnxruntime, .downloads), the service config file and the files it
      keeps next to it, plus any download_dir / models_dir / cache_dir / save_image_path /
      log_path the config names. It can create new files in the install dir (staging dirs, the
      config's temp file) but cannot change the exe or the files shipped with it. Nothing below
      is reset: auth and tools\hf keep their own DACLs.
    - Restricts the service token: service SID type "unrestricted" (the NT SERVICE\BlueOnyxPrismService
      SID is in the token, so the ACL grants above apply under any account) and required
      privileges SeChangeNotifyPrivilege only (every other privilege is removed from the process)
    - Gives <data root>\auth (the HTTPS certificate's key, the accounts; made when missing) and
      <data root>\tools\hf (a Hugging Face token) protected DACLs of their own: Administrators and
      SYSTEM full control, the service account Modify (tools\hf: read), no Users
    - Configures automatic restart on failure and firewall rules for the HTTP and HTTPS ports,
      both limited to the local subnet and the Domain and Private network profiles
    - Sets the preshutdown timeout to 75 s (blue-onyx-prism-service.exe --set-preshutdown-timeout),
      so an OS restart gives the service time for its bounded stop
    Needs Windows PowerShell 5.1, or PowerShell 7.2 or later, in Full Language mode.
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
.PARAMETER CheckOnly
    Run the checks only and change nothing (needs no administrator rights): says whether this
    install dir and data root would be accepted.
#>
param(
    [string]$InstallDir = (Split-Path -Parent $PSScriptRoot),
    [int]$Port = 32168,
    [int]$HttpsPort = 32169,
    [string]$Account = "",
    [switch]$NoStart,
    [switch]$CheckOnly
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ServiceName = "BlueOnyxPrismService"
$DisplayName = "Blue Onyx Prism"
$EventSource = "BlueOnyxPrism"
$VirtualAccount = "NT SERVICE\$ServiceName"
$ConfigName = "blue_onyx_prism_config_service.json"

# The data-folder rule (the Bop* functions and SIDs), shared with the MSI.
$ruleScript = Join-Path $PSScriptRoot "data_folder.ps1"
if (-not (Test-Path -LiteralPath $ruleScript)) {
    throw "$ruleScript is missing; extract the whole release archive and run this script from its scripts folder."
}
. $ruleScript

# A refusal: nothing has been changed yet.
function Stop-Install([string]$Why) {
    throw "Blue Onyx Prism install stopped before changing anything: $Why"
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

# The account name of $Sid as Windows prints it (localized), $null when it has none (a virtual
# account of a service that does not exist).
function Get-AccountName([string]$Sid) {
    try {
        return (New-Object System.Security.Principal.SecurityIdentifier($Sid)).Translate([System.Security.Principal.NTAccount]).Value
    } catch {
        return $null
    }
}

# The SID of a service's logon account (Win32_Service.StartName), $null when it cannot be read.
# The Service Control Manager keeps a local account as .\name, which NTAccount does not resolve:
# that is this computer's name.
function Get-StartNameSid([string]$StartName) {
    if (-not $StartName) { return $null }
    if ($StartName -ieq 'LocalSystem') { return $BopSY }
    if ($StartName.StartsWith('.\')) { $StartName = "$env:COMPUTERNAME\" + $StartName.Substring(2) }
    try {
        return (New-Object System.Security.Principal.NTAccount($StartName)).Translate([System.Security.Principal.SecurityIdentifier]).Value
    } catch {
        return $null
    }
}

# The processes of the service: blue-onyx-prism-service.exe running as one of $Sids (the accounts
# the service runs or ran as, and its virtual account; compared by SID through GetOwnerSid, which
# needs no name lookup, so this works after the service is deleted), and, while the virtual account
# NT SERVICE\BlueOnyxPrismService has a name (only while the service exists), every process
# running as it whatever its name: nothing else runs as it (Get-Process -IncludeUserName, which
# needs an elevated process). A listed process whose owner cannot be read (GetOwnerSid failing,
# answering no SID or past its timeout) counts as the service's while it still runs: a timeout
# never lets the install go on past a live process. A process that ended after the list is left
# out, and so is a process that got a listed id after its holder ended (its start time is not the
# listed one); one whose start time cannot be read is kept (waited for).
function Get-ServiceProcesses([string[]]$Sids) {
    $found = @(foreach ($listed in @(Get-CimInstance -ClassName Win32_Process -Filter "Name = 'blue-onyx-prism-service.exe'" -OperationTimeoutSec 30 -ErrorAction Stop)) {
            $r = $null
            try { $r = Invoke-CimMethod -InputObject $listed -MethodName GetOwnerSid -OperationTimeoutSec 30 -ErrorAction Stop } catch { $r = $null }
            $sid = if ($r -and $r.PSObject.Properties['Sid']) { $r.Sid } else { $null }
            if ($sid -and $Sids -notcontains $sid) { continue }
            Get-Process -Id $listed.ProcessId -ErrorAction SilentlyContinue | Where-Object {
                $started = $null
                try { $started = $_.StartTime } catch { $started = $null }
                $null -eq $started -or $null -eq $listed.CreationDate -or ($started - $listed.CreationDate).Duration().TotalSeconds -lt 1
            }
        })
    $ids = @($found | ForEach-Object { $_.Id })
    $own = Get-AccountName (Get-BopServiceSid $ServiceName)
    if ($own) {
        $found += @(Get-Process -IncludeUserName -ErrorAction Stop | Where-Object { $_.UserName -eq $own -and $ids -notcontains $_.Id })
    }
    return $found
}

# Waits up to $Seconds for every process of the service (Get-ServiceProcesses) to end; returns
# the ones still running.
function Wait-ServiceProcesses([string[]]$Sids, [int]$Seconds = 60) {
    $p = @(Get-ServiceProcesses $Sids)
    if ($p.Count -eq 0) { return @() }
    Write-Host "Waiting up to $Seconds s for $($p.Count) process(es) of the service to end: $(($p | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', ') ..."
    $p | Wait-Process -Timeout $Seconds -ErrorAction SilentlyContinue
    return @($p | Where-Object { -not $_.HasExited })
}

# ---- Checks: nothing up to "Changes" alters the machine ----------------------------------------

$elevated = (New-Object System.Security.Principal.WindowsPrincipal([System.Security.Principal.WindowsIdentity]::GetCurrent())).IsInRole([System.Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $elevated -and -not $CheckOnly) {
    throw "Run this script in an elevated PowerShell (right-click PowerShell, Run as administrator), or pass -CheckOnly to only check."
}
try {
    Assert-BopFullLanguage
} catch {
    Stop-Install $_.Exception.Message
}
if ($HttpsPort -eq $Port) {
    Stop-Install "-Port and -HttpsPort are both $Port; the service needs two ports (plain HTTP for Blue Iris, HTTPS for the web UI). Pass two different values."
}

# Only a plain drive path (Get-BopPathProblem, audit S1c S4): every rule below compares names.
$why = Get-BopPathProblem $InstallDir
if ($why) { Stop-Install "the install dir $InstallDir $why." }
$InstallDir = [System.IO.Path]::GetFullPath($InstallDir).TrimEnd('\')
$exe = Join-Path $InstallDir "blue-onyx-prism-service.exe"
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    Stop-Install "blue-onyx-prism-service.exe not found in '$InstallDir'. Pass -InstallDir."
}
if (-not (Test-Path -LiteralPath (Join-Path $InstallDir "openvino"))) {
    Write-Warning "No 'openvino' folder next to the service exe. Run 'blue-onyx-prism setup-openvino' first."
}

# The service's account as a SID: the virtual account's is known before the service exists.
$useSystem = $Account -ieq "LocalSystem" -or $Account -ieq "NT AUTHORITY\SYSTEM"
$runAs = if ($Account -and -not $useSystem) { $Account } elseif ($useSystem) { "LocalSystem" } else { $VirtualAccount }
if ($useSystem) {
    $svcSid = $BopSY
} elseif ($Account) {
    try {
        $svcSid = (New-Object System.Security.Principal.NTAccount($Account)).Translate([System.Security.Principal.SecurityIdentifier]).Value
    } catch {
        Stop-Install "the account '$Account' was not found ($($_.Exception.Message))."
    }
} else {
    $svcSid = Get-BopServiceSid $ServiceName
}

# No process of the service while the folders are checked and their permissions written (a
# running service could swap a folder for a link between a check and the write that follows it).
# Its account now and the one it ran as so far. -CheckOnly (no administrator rights) only looks.
$existing = Get-CimInstance Win32_Service -Filter "Name='$ServiceName'" -OperationTimeoutSec 30
$ranAs = @(@($svcSid, (Get-BopServiceSid $ServiceName), $(if ($existing) { Get-StartNameSid $existing.StartName })) | Where-Object { $_ } | Select-Object -Unique)
if ($existing -and $existing.State -ne 'Stopped') {
    if ($CheckOnly) {
        Write-Host "The service $ServiceName is $($existing.State): stop it (net stop $ServiceName) before installing."
    } else {
        Stop-Install "the service $ServiceName is $($existing.State). Stop it first, as administrator (net stop $ServiceName), then run this script again: its process could change the folders while this script checks them."
    }
}
if (-not $CheckOnly) {
    try {
        $left = @(Wait-ServiceProcesses $ranAs)
    } catch {
        Stop-Install "the processes of the service could not be listed ($(Get-BopOneLine $_.Exception.Message))."
    }
    if ($left.Count -gt 0) {
        Stop-Install "$($left.Count) process(es) of the service still run 60 s after the service stopped: $(($left | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', '). Restart Windows, then run this script again."
    }
}

# Who may own and change what the service runs and loads: Administrators, SYSTEM,
# TrustedInstaller (Program Files) and the administrators' own accounts.
$admins = @(Get-BopAdminAccounts)
$trusted = @($BopBA, $BopSY, $BopTI) + $admins

$p = @(Get-BopFolderProblems -Path $InstallDir -Owners $trusted -Writers ($trusted + $BopCO + $svcSid))
if ($p.Count -gt 0) {
    Stop-Install "the install dir $InstallDir cannot be used safely: it $($p -join '; it '). Other accounts could have put DLLs in it that the service would load. Extract the release archive again, as administrator, into a folder only administrators can change, such as C:\Program Files\BlueOnyxPrism, and run this script from there."
}
$p = @(Get-BopAncestorProblems -Path $InstallDir -Trusted $trusted)
if ($p.Count -gt 0) {
    Stop-Install "the install dir $InstallDir could be replaced by another account: $($p -join '; '). Move it into a folder only administrators can change, such as C:\Program Files\BlueOnyxPrism."
}

# The config next to the exe names the data root and the folders the service writes. One that
# cannot be read is a refusal: this script would not know which folders to check.
$cfgFile = Join-Path $InstallDir $ConfigName
$cfg = $null
if (Test-Path -LiteralPath $cfgFile) {
    try {
        $cfg = Get-Content -LiteralPath $cfgFile -Raw | ConvertFrom-Json
    } catch {
        Stop-Install "$cfgFile cannot be read as JSON ($($_.Exception.Message)). Fix it (or move it away to start from defaults) and run this script again."
    }
}
# A config path as a full path ($Base for a relative one), $null when the config omits it. Only a
# plain drive path passes (Get-BopPathProblem, audit S1c S4).
function Get-ConfigPath([string]$Name, [string]$Base) {
    if ($null -eq $cfg) { return $null }
    $m = $cfg.PSObject.Properties[$Name]
    if (-not $m -or -not $m.Value) { return $null }
    $v = [string]$m.Value
    $why = Get-BopPathProblem $v
    if (-not $why -and -not [System.IO.Path]::IsPathRooted($v)) {
        $v = Join-Path $Base $v
        $why = Get-BopPathProblem $v
    }
    if ($why) { Stop-Install "$Name $v $why." }
    return [System.IO.Path]::GetFullPath($v).TrimEnd('\')
}
$dataRoot = Get-ConfigPath "download_dir" $InstallDir
if (-not $dataRoot) { $dataRoot = $InstallDir }
$separateRoot = $dataRoot -ine $InstallDir

foreach ($dir in @($InstallDir, $dataRoot) | Select-Object -Unique) {
    $v = Get-BopVolumeProblem $dir
    if ($v) { Stop-Install "$v (without permissions every account could change what the service loads)." }
}

$makeRoot = $false
if ($separateRoot) {
    $p = @(Get-BopAncestorProblems -Path $dataRoot -Trusted $trusted)
    if ($p.Count -gt 0) {
        Stop-Install "download_dir $dataRoot could be replaced by another account: $($p -join '; '). Choose a download_dir in a folder only administrators can change."
    }
    if ($null -eq (Get-BopAttributes $dataRoot)) {
        $parent = [System.IO.Path]::GetDirectoryName($dataRoot)
        if ($null -eq (Get-BopAttributes $parent)) {
            Stop-Install "the folder above download_dir $dataRoot ($parent) does not exist. Create it, as administrator, somewhere only administrators can change, and run this script again (it makes $dataRoot itself)."
        }
        $makeRoot = $true
    } else {
        $p = @(Get-BopFolderProblems -Path $dataRoot -Owners $trusted -Writers (@($BopBA, $BopSY, $svcSid) + $admins) -Protected)
        if ($p.Count -gt 0) {
            Stop-Install "download_dir $dataRoot cannot be used safely: it $($p -join '; it '). Other accounts may have put files in it that the service would load. Rename it (for example to $(Split-Path -Leaf $dataRoot).old), run this script again (it then makes a new $dataRoot), and copy back what you trust."
        }
    }
}

# Folders the service writes, which this script grants it Modify on. A link there would send the
# grant, and the service's writes, somewhere else.
$dataDirs = [System.Collections.Generic.List[string]]::new()
foreach ($d in @("models", "cache", "tools", "openvino", "onnxruntime", ".downloads")) {
    $dataDirs.Add((Join-Path $InstallDir $d))
}
# $Path is $Folder or below it.
function Test-BopWithin([string]$Path, [string]$Folder) {
    $p = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    $f = [System.IO.Path]::GetFullPath($Folder).TrimEnd('\')
    return ($p -ieq $f) -or $p.StartsWith($f + '\', [System.StringComparison]::OrdinalIgnoreCase)
}
# Paths the service config names (relative ones resolve against the install dir; models_dir
# against download_dir). Each gets Modify, so one outside the install dir and the data root must
# pass the data root's rule first (audit S1c L6). Refused by name: a drive root; anything in the
# Windows folder, Program Files, Program Files (x86), ProgramData or the profiles folder (their
# owner and writers pass the rule below, yet Modify there reaches what Windows, other programs or
# other users run: C:\ProgramData\Microsoft\Windows\Start Menu\Programs\StartUp is owned by
# SYSTEM and only SYSTEM and Administrators write in it, and every user's logon runs what is in
# it; a vendor's ProgramData plug-in folder is the same); a path with a folder named AppData or
# Start Menu (per-user programs and settings, wherever the profile lives); and a folder named by a
# short (8.3) name or with a trailing dot or space, which could name one of those folders without
# matching its name here. Any other must have no folder above it that someone else could rename
# and, when it exists, be a real folder owned by Administrators, SYSTEM or an administrator that
# nobody else can write to, with a protected DACL or empty (audit S1c review S3: an empty one gets
# the protected DACL; one that inherits and holds files is refused); a missing one is made with a
# protected DACL (Administrators, SYSTEM, the service). The install dir and the data root
# themselves, or a folder above them, are refused: Modify there would let the service write beside
# its own exe and the CLI. One inside either (the data root may be under ProgramData: the MSI's
# is) follows that folder's rule, and no folder from there down to it may be a link
# (Assert-BopNoLinkSoFar, audit S1c review B1).
$systemTrees = @($env:SystemRoot, ${env:ProgramFiles}, ${env:ProgramFiles(x86)}, ${env:ProgramW6432}, $env:ProgramData, (Split-Path -Parent $env:PUBLIC)) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\') } | Select-Object -Unique
# The install dir or the data root $Path is in (the outer one when it is in both), $null when it is
# in neither.
function Get-BopOwnRoot([string]$Path) {
    return @(@($InstallDir, $dataRoot) | Where-Object { Test-BopWithin $Path $_ } | Sort-Object Length) | Select-Object -First 1
}
# Throws when a folder from $Root down to $Path is a link or a file (Assert-BopNoLink), checking
# only the part that exists: a missing folder cannot be a link, a link above it can (audit S1c
# review B1: the service may create folders in the install dir and the data root, so it could put
# a junction partway down a folder the config names, and the grant would follow it to, say, the
# all-users StartUp folder).
function Assert-BopNoLinkSoFar([string]$Root, [string]$Path) {
    $top = [System.IO.Path]::GetFullPath($Root).TrimEnd('\')
    $p = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    while ($p.Length -gt $top.Length -and $null -eq (Get-BopAttributes $p)) { $p = [System.IO.Path]::GetDirectoryName($p) }
    # A data root still to be made: nothing in it exists yet.
    if ($null -eq (Get-BopAttributes $p)) { return }
    Assert-BopNoLink $top $p
}
# Whether the DACL of the folder $Path is protected (inherits nothing from the folder above).
function Test-BopProtected([string]$Path) {
    try {
        $sd = New-Object System.Security.AccessControl.RawSecurityDescriptor((Get-BopSddl $Path))
    } catch {
        return $false
    }
    return ($sd.ControlFlags -band [System.Security.AccessControl.ControlFlags]::DiscretionaryAclProtected) -ne 0
}
# Whether the folder $Path holds nothing.
function Test-BopEmpty([string]$Path) {
    $e = [System.IO.Directory]::EnumerateFileSystemEntries($Path).GetEnumerator()
    try { return -not $e.MoveNext() } finally { $e.Dispose() }
}
# Why the folder $Path is refused by name (see above), $null when it is not.
function Get-BopNamedFolderProblem([string]$Path) {
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    if (-not [System.IO.Path]::GetDirectoryName($full)) { return 'is a drive root' }
    $tree = @($systemTrees | Where-Object { Test-BopWithin $full $_ }) | Select-Object -First 1
    if ($tree) { return "is in $tree, a folder of Windows, of all programs or of the users" }
    $parts = @($full.Substring([System.IO.Path]::GetPathRoot($full).Length).Split('\') | Where-Object { $_ })
    $user = @($parts | Where-Object { $_ -ieq 'AppData' -or $_ -ieq 'Start Menu' }) | Select-Object -First 1
    if ($user) { return "has a folder named $user in its path, which holds a user's programs or settings" }
    $odd = @($parts | Where-Object { $_ -match '~\d' -or $_ -match '[. ]$' }) | Select-Object -First 1
    if ($odd) { return "has the folder name '$odd', a short (8.3) name or one with a trailing dot or space; name it by its full name" }
    return $null
}
$makeDirs = [System.Collections.Generic.List[string]]::new()
$protectDirs = [System.Collections.Generic.List[string]]::new()
foreach ($named in @(
        @("models_dir", (Get-ConfigPath "models_dir" $dataRoot)),
        @("cache_dir", (Get-ConfigPath "cache_dir" $InstallDir)),
        @("save_image_path", (Get-ConfigPath "save_image_path" $InstallDir)),
        @("log_path", (Get-ConfigPath "log_path" $InstallDir)))) {
    $key, $d = $named
    if (-not $d) { continue }
    if ((Test-BopWithin $InstallDir $d) -or (Test-BopWithin $dataRoot $d)) {
        Stop-Install "$key $d is the install dir or the data root, or a folder above one of them: the service would get Modify on the folder of its own exe. Name a folder of its own in the config (for example logs) and run this script again."
    }
    $dataDirs.Add($d)
    $own = Get-BopOwnRoot $d
    if ($own) {
        # Inside the install dir or the data root: that folder's rule, and no link on the way down.
        try {
            Assert-BopNoLinkSoFar $own $d
        } catch {
            Stop-Install "$key $d cannot be used safely: $($_.Exception.Message) The service would get Modify wherever the link leads; rmdir removes a link and leaves its target alone."
        }
        continue
    }
    $named = Get-BopNamedFolderProblem $d
    if ($named) {
        Stop-Install "$key $d $named, so it is refused: the service would get Modify on it. A drive root, anything in the Windows folder, Program Files, ProgramData or the profiles folder, and a path through AppData or Start Menu are refused. Name a folder of its own (for example D:\BlueOnyxPrism\logs, or one inside the data root) in the config and run this script again."
    }
    $v = Get-BopVolumeProblem $d
    if ($v) { Stop-Install "$key`: $v." }
    $missing = $null -eq (Get-BopAttributes $d)
    if ($missing -and $null -eq (Get-BopAttributes ([System.IO.Path]::GetDirectoryName($d)))) {
        Stop-Install "the folder above $key $d does not exist. Create it, as administrator, somewhere only administrators can change, and run this script again (it makes $d itself)."
    }
    $p = @(Get-BopAncestorProblems -Path $d -Trusted $trusted)
    if ($p.Count -gt 0) { Stop-Install "$key $d could be replaced by another account: $($p -join '; '). Name a folder in a place only administrators can change." }
    if ($missing) {
        $makeDirs.Add($d)
    } else {
        $p = @(Get-BopFolderProblems -Path $d -Owners $trusted -Writers (@($BopBA, $BopSY, $svcSid) + $admins))
        if ($p.Count -gt 0) {
            Stop-Install "$key $d cannot be used safely: it $($p -join '; it '). The service would get Modify on it. Name a folder only administrators can change (or a new one, which this script makes) and run this script again."
        }
        # The data root's rule (audit S1c review S3): its DACL protected, or empty, which this
        # script then protects. A folder that inherits and holds files (C:\inetpub\wwwroot, say)
        # is someone else's: its files would become the service's to change.
        if (-not (Test-BopProtected $d)) {
            if (Test-BopEmpty $d) {
                $protectDirs.Add($d)
                Write-Host "$key $d is empty and takes its permissions from the folder above: it is to be protected (Administrators, SYSTEM and the service account only)."
            } else {
                Stop-Install "$key $d is not protected (it takes its permissions from the folder above) and holds files, so it is another program's or user's folder: the service would get Modify on all of it. Name a new folder in the config (this script makes it with permissions of its own) and run this script again."
            }
        }
    }
}
$dataDirs = @($dataDirs | Where-Object { $_ -ine $dataRoot } | Select-Object -Unique)
$authDir = Join-Path $dataRoot "auth"
$tokenDir = Join-Path $dataRoot "tools\hf"
foreach ($d in @($dataDirs) + @($authDir, $tokenDir)) {
    $own = Get-BopOwnRoot $d
    if ($own) {
        # The folders above it (its own entry is checked below, with its own message).
        try {
            Assert-BopNoLinkSoFar $own ([System.IO.Path]::GetDirectoryName($d))
        } catch {
            Stop-Install "$($_.Exception.Message) The service would get Modify wherever the link leads; rmdir removes a link and leaves its target alone."
        }
    }
    $a = Get-BopAttributes $d
    if ($null -eq $a) { continue }
    if (Test-BopLink $a) { Stop-Install "$d is a junction or symbolic link. Remove the link (rmdir removes a link and leaves its target alone) and run this script again." }
    if (($a -band [System.IO.FileAttributes]::Directory) -eq 0) { Stop-Install "$d is a file, not a folder. Move it away and run this script again." }
}
# The files beside the exe that get Modify (see Changes): a link would carry the grant elsewhere.
$grantFiles = @($ConfigName, "benchmark.json", ".installed.json", ".downloads.lock")
foreach ($f in $grantFiles) {
    $fp = Join-Path $InstallDir $f
    $a = Get-BopAttributes $fp
    if ($null -eq $a) { continue }
    if ((Test-BopLink $a) -or ($a -band [System.IO.FileAttributes]::Directory) -ne 0) { Stop-Install "$fp is a link or a folder, not a file. Remove it and run this script again." }
    if (Test-BopHardLinked $fp) { Stop-Install "$fp has another name (a hard link), which shares its permissions: the service's Modify on it would reach that file too. Replace it with a copy (copy it elsewhere, delete it, copy it back) and run this script again." }
}
$made = if ($makeRoot) { " (to be made)" } else { "" }
Write-Host "Checks passed: install dir $InstallDir, data root $dataRoot$made, service account $runAs ($svcSid)."
if ($CheckOnly) {
    Write-Host "-CheckOnly: nothing was changed."
    return
}

# ---- Changes -----------------------------------------------------------------------------------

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
# Again, before the service is deleted (stopped first if something started it since the checks):
# none of its processes while the permissions are written. While it is still registered its
# virtual account has a name, so its processes of any name are found too, and a refusal here
# leaves it as it was.
$current = Get-Service -Name $ServiceName -ErrorAction SilentlyContinue
if ($current -and $current.Status -ne 'Stopped') {
    Write-Host "Stopping the service $ServiceName ..."
    Stop-Service -Name $ServiceName -Force
}
$left = @(Wait-ServiceProcesses $ranAs)
if ($left.Count -gt 0) {
    throw "$($left.Count) process(es) of the service still run 60 s after it stopped: $(($left | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', '). The service is still registered, stopped, and nothing else has changed but the event log source and ServicesPipeTimeout. Restart Windows, then run this script again."
}
if ($current) {
    Write-Host "Service already exists; deleting it first ..."
    Remove-ServiceIfPresent $ServiceName
}
# A process that started in between (the service deleted now: nothing can start it again).
$left = @(Wait-ServiceProcesses $ranAs)
if ($left.Count -gt 0) {
    throw "$($left.Count) process(es) of the service still run 60 s after it was deleted: $(($left | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', '). The service $ServiceName is deleted; your config and data are untouched. Restart Windows, then run this script again: it registers the service anew."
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
# SIDs, so the script works on non-English Windows (and before the virtual account resolves).
$Admins = "*$BopBA"; $System = "*$BopSY"; $Users = "*S-1-5-32-545"; $CreatorOwner = "*$BopCO"; $Svc = "*$svcSid"

Write-Host "Setting the ACL of $InstallDir (Administrators/SYSTEM full, Users read+execute) ..."
# The folder itself; what is below inherits it, except folders with a protected DACL of their own
# (auth, tools\hf), which keep it. Never `icacls <dir>\* /reset /T`: that resets those too.
Invoke-Icacls $InstallDir /inheritance:r /grant:r "${Admins}:(OI)(CI)F" "${System}:(OI)(CI)F" "${Users}:(OI)(CI)RX" /Q

if ($makeRoot) {
    New-BopProtectedFolder $dataRoot ("O:$BopBA" + (Get-BopRootDacl $svcSid))
    $p = @(Get-BopFolderProblems -Path $dataRoot -Owners @($BopBA) -Writers @($BopBA, $BopSY, $svcSid) -Protected)
    if ($p.Count -gt 0) {
        throw "download_dir $dataRoot was made by another account at the moment this script made it: it $($p -join '; it '). Delete it and run this script again."
    }
    Write-Host "Made $dataRoot (Administrators, SYSTEM and the service account only)."
} elseif ($separateRoot -and -not $useSystem) {
    # Modify inside, the folder itself without DELETE (as Get-BopModifyAces): the service cannot
    # rename or delete the data root. `/remove:g` first drops a plain Modify an earlier install
    # granted; the service is stopped while this runs.
    if (Test-BopLink (Get-BopAttributes $dataRoot)) { throw "$dataRoot became a junction or symbolic link while this script ran. Remove the link and run this script again." }
    Invoke-Icacls $dataRoot /remove:g $Svc /Q
    Invoke-Icacls $dataRoot /grant "${Svc}:(OI)(CI)(IO)M" "${Svc}:(RD,WD,AD,REA,WEA,X,RA,WA,RC,S)" "*${BopOW}:(OI)(CI)(RC)" /Q
}

if (-not $useSystem) {
    # The install dir itself: read, plus create files (WD) and folders (AD), this folder only. With
    # CREATOR OWNER Modify (inherit only), what the service creates (staging dirs, the config's
    # temp file, .installed.json, .downloads.lock, benchmark.json) stays writable for it, while the
    # exe and the shipped files remain read-only.
    Invoke-Icacls $InstallDir /grant "${Svc}:(OI)(CI)RX" "${Svc}:(WD,AD)" "${CreatorOwner}:(OI)(CI)(IO)M" /Q

    # Data dirs (made when missing) and files: Modify, inherited by everything inside. A folder
    # the config names outside the install dir and the data root is made with its protected DACL
    # in one step, and checked again before the grant; an empty one that inherits gets that DACL
    # now. One inside the install dir or the data root is checked for links from that folder down
    # right before it is made and again right before the grant (Assert-BopNoLink; by path, as the
    # other re-checks: a swap in the moment between check and write is not caught).
    foreach ($d in $dataDirs) {
        $own = Get-BopOwnRoot $d
        if ($null -eq (Get-BopAttributes $d)) {
            if ($makeDirs -contains $d) {
                Assert-BopNoLink ([System.IO.Path]::GetDirectoryName($d)) ([System.IO.Path]::GetDirectoryName($d))
                New-BopProtectedFolder $d ("O:$BopBA" + (Get-BopRootDacl $svcSid))
                $p = @(Get-BopFolderProblems -Path $d -Owners @($BopBA) -Writers @($BopBA, $BopSY, $svcSid) -Protected)
                if ($p.Count -gt 0) { throw "$d was made by another account at the moment this script made it: it $($p -join '; it '). Delete it and run this script again." }
            } else {
                if ($own) { Assert-BopNoLinkSoFar $own $d }
                [void][System.IO.Directory]::CreateDirectory($d)
            }
        } elseif ($protectDirs -contains $d) {
            Assert-BopNoLink $d $d
            if (-not (Test-BopEmpty $d)) { throw "$d is no longer empty; it was not protected. Name a new folder in the config and run this script again." }
            Set-BopDacl $d (Get-BopRootDacl $svcSid)
            Write-Host "Protected $d (Administrators, SYSTEM and the service account only)."
        }
        if ($own) { Assert-BopNoLink $own $d }
        if (Test-BopLink (Get-BopAttributes $d)) { throw "$d became a junction or symbolic link while this script ran. Remove the link and run this script again." }
        Invoke-Icacls $d /grant "${Svc}:(OI)(CI)M" /C /Q
    }
    foreach ($f in $grantFiles) {
        $p = Join-Path $InstallDir $f
        $a = Get-BopAttributes $p
        if ($null -eq $a) { continue }
        if (Test-BopLink $a) { throw "$p is a link (a symbolic link or other reparse point); remove it and run this script again." }
        if (Test-BopHardLinked $p) { throw "$p has another name (a hard link), which shares its permissions; replace it with a copy and run this script again." }
        Invoke-Icacls $p /grant "${Svc}:M" /Q
    }
    Write-Host "Granted $runAs Modify on: $((@($dataDirs) + $(if ($separateRoot) { @($dataRoot) } else { @() })) -join ', ') and the config file."
    Write-Host "A save_image_path or log_path added later needs: icacls <dir> /grant `"${runAs}:(OI)(CI)M`""
}

# <data root>\auth (src/private_dir.rs): the HTTPS certificate's private key, the accounts. The
# install dir lets Users read, so this folder has a protected DACL of its own: Administrators and
# SYSTEM full control, the service account Modify (it writes its certificate there), no Users.
# <data root>\tools\hf (hf-login's token): the same, the service account read only.
Initialize-BopSubfolder $dataRoot $authDir (Get-BopAuthDacl $svcSid) $BopBA -Create
Initialize-BopSubfolder $dataRoot $tokenDir (Get-BopTokenDacl $svcSid) $BopBA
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
Write-Host "Config file:  $cfgFile"
