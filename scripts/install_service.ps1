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
      nobody else can write to it, and so is everything below it (one walk: no link, no other
      owner, no entry of its own or protected list letting another account write, no exe or DLL
      with a second name, no file with a name outside it; every permission entry counts, inherited
      ones too: a tree extracted straight under C:\ and then moved keeps the Modify it inherited
      there): the service runs the exe and loads the
      DLLs shipped beside it from there (the OpenVINO / ONNX Runtime DLLs it loads from
      <data root>\openvino and <data root>\onnxruntime, or the folder openvino_dir /
      onnxruntime_dir names). C:\Program Files\Blue Onyx Prism, extracted as administrator,
      passes, and so does a folder an earlier run of this script set up; a folder in the users'
      profiles (C:\Users, the profile list's folder and every profile it names, wherever it
      lives; an administrator's own too) or a new one
      straight under C:\ (where every signed-in user may write) does not. It is given as a full
      drive path with its long names (no 8.3 name).
    - No folder above it (or above the data root) lets anyone else rename or delete it, so
      nobody can put another folder in its place.
    - Blue Onyx Prism's MSI is not installed (its service is this service, run from that install).
    - The data root, -DataRoot (default %ProgramData%\BlueOnyxPrism, the MSI's folder under the
      same rule; never taken from a config), is not the install dir, in it or above it, and is
      on a local NTFS or ReFS drive, and holds no blue-onyx-prism-service.exe or scripts folder
      (that is a program folder). Any other folder passes the name rule of the folders the
      config names (below: never in the Windows folder, Program Files, ProgramData, a
      profile, ...). One
      that exists must be a real folder owned by Administrators, SYSTEM or an administrator, its
      DACL protected, and nobody but those and the service able to write to it (LocalService,
      which an MSI install from before the virtual account named, is refused: pass a new
      -DataRoot or have an administrator remove its entries); one that does
      not exist yet is made by this script (the folder above it must exist). Nothing is
      repaired: a folder that fails stays as it is and the script stops. The service starts with
      --config <data root>\blue_onyx_prism_config_service.json, so its config, downloads,
      models, logs, cache, accounts and HTTPS key, dataset and training runs are all in the data
      root, whose download_dir must be the data root itself and which must name a cache_dir
      (without one the service caches beside its exe); the install dir holds only the program,
      and the service gets no permission there.
    - No install in an earlier version's layout, which kept its config and data beside the exe
      (a blue_onyx_prism_config*.json; models, dataset, auth or training holding anything): not
      in the install dir, and not beside the exe the existing service runs (its command line must
      start with the exe's full drive path in double quotes, with no %; any other is refused,
      with sc.exe delete as the step). A config alone in the install dir with no service is
      named as what it most likely is, the CLI run without --config. This
      script moves none of it (a move made as administrator over files the old service's account
      could still change could be redirected): it stops before any change and names the steps to
      take by hand (docs/guides/install.md "Upgrading an archive install"): remove the old service, extract this
      release to a new folder, run this script from there with -NoStart (the service stays
      disabled while the old folder is read), copy what you keep into the data root yourself
      (robocopy /XJD /XJF, which copies and follows no link), run this script with -NoStart
      again, so the copied config's folders are checked, delete the old folder with
      blue-onyx-prism-service.exe --remove-data-folder (link-safe), and run it once more without
      -NoStart. When the old service ran as LocalService, NetworkService or a named account, the
      refusal says what to do first (take the old folder from that account; disable and sign out
      a named one), since that account's programs could change the old folder during the copy.
      An existing service started with --config naming another file is refused (pass -DataRoot
      with that file's folder).
    - The data root, when it exists, holds no junction, symbolic link or other reparse point
      anywhere but inside tools, and no file or folder below it has a permission entry of its own
      for an account other than Administrators, SYSTEM, TrustedInstaller, the administrators' own
      accounts and the service (OWNER RIGHTS only reading permissions, CREATOR OWNER only
      inherit-only), an inherited one letting another account change it, a conditional entry or a
      NULL DACL (one walk through \\?\ paths that never enters a link; a line every 10,000
      entries; what cannot be read refuses).
    - -Account is not LocalService or NetworkService (accounts Windows services share).
    - The files and folders the service reads that the config names (models[].path,
      models[].classes, tls_cert_path, tls_key_path, training.datasets, benchmark.datasets dir
      entries) outside the install dir and the data root are in no profile, and their folder
      exists, is owned by and writable only by administrators, SYSTEM and the service, with no
      folder above it another account could rename; such a file is no link and writable only by
      those accounts.
    - The config's keys are written in the service's case (it reads cache_dir, never Cache_Dir).
    - Each openvino_dir / onnxruntime_dir the config names outside the install dir and the data
      root passes the data root's rule and is in no profile (the service loads DLLs from it).
    - auth, tools\hf and the folders the config names (below) are not junctions or links, and no
      folder the config names is in auth or tools\hf.
    - Each models_dir / cache_dir / save_image_path / log_path / collect.dir /
      collect.review_dir / training.dir the config names gets Modify, so one outside the data
      root passes the data root's rule, and one in the install dir is refused (relative
      cache_dir, save_image_path and log_path resolve against the install dir, the collect and
      training ones against the data root). It is never a
      drive root or anywhere in the Windows folder, Program Files, Program Files (x86),
      ProgramData or a profile (C:\Users, or any profile Windows lists), and no folder in its path is named AppData
      or Start Menu, or carries a short (8.3) name or a trailing dot or space. It has no folder
      above it that another account could rename, and, when it exists, it is a real folder owned
      by Administrators, SYSTEM or an administrator that nobody else can write to (a missing one
      is made with a protected DACL: Administrators, SYSTEM, the service account). An existing one
      is granted only when it is empty (one that inherits then gets that DACL) or when it has a
      protected DACL that already gives the service Modify on what is inside (an Allow entry,
      inherited by files and folders, with at least Modify: an earlier run's grant); one holding
      files otherwise is refused, a read-only or deny entry naming the service included. None may be the install dir or the data root, or a
      folder above them; one inside the data root follows its rule instead, and no folder from
      there down to it may be a junction or link (checked again right before each folder is made
      and each grant).
    - Every path (the install dir, the data root, download_dir and the folders above) must be a plain drive path:
      a letter, ':\', then names with no further ':' (no \\?\, \\.\, \??\ or network path).
    Then it changes, in this order. A failure from here on is not undone (the old service may
    already be deleted): fix its cause and run the script again.
    - Creates the Application event log source "BlueOnyxPrism"
    - Raises ServicesPipeTimeout to 600000 ms so the service has time to compile models on first start
      (machine-wide; the previous value is recorded under HKLM:\SOFTWARE\BlueOnyxPrism and
      uninstall_service.ps1 restores it)
    - Makes the data root when missing
    - Stops and deletes an existing service of this name (and the pre-rename
      BlueOnyxOpenVINOService), then registers the service (disabled until the last step) as
      "<install dir>\blue-onyx-prism-service.exe" --config "<data root>\blue_onyx_prism_config_service.json",
      running as the virtual account "NT SERVICE\BlueOnyxPrismService" by default (no password,
      no rights beyond what this script grants)
    - Gives the data root the MSI's DACL: Administrators and SYSTEM full control, the service's
      SID Modify inside it but not on the folder itself, OWNER RIGHTS read-permissions, Users read
      on the files directly in it (the tray reads the port from the config)
    - Sets the install dir's DACL to exactly Administrators and SYSTEM full control, Users read and
      execute, OWNER RIGHTS read-permissions only, and resets every entry below it with permissions
      of its own to inherit that (a failure stops the script): the service gets nothing there. The
      service account gets Modify on each models_dir /
      cache_dir / save_image_path / log_path the config names outside the data root.
    - Restricts the service token: service SID type "unrestricted" (the NT SERVICE\BlueOnyxPrismService
      SID is in the token, so the ACL grants above apply under any account) and required
      privileges SeChangeNotifyPrivilege only (every other privilege is removed from the process)
    - Gives <data root>\auth (the HTTPS certificate's key, the accounts; made when missing) and
      <data root>\tools\hf (a Hugging Face token) protected DACLs of their own: Administrators and
      SYSTEM full control, the service's SID Modify (tools\hf: read), no Users
    - Configures automatic restart on failure and firewall rules for the HTTP and HTTPS ports,
      both limited to the service's exe, the local subnet and the Domain and Private network
      profiles
    - Sets the preshutdown timeout to 75 s (blue-onyx-prism-service.exe --set-preshutdown-timeout,
      the first time this script runs the exe, after the install dir has its permissions),
      so an OS restart gives the service time for its bounded stop
    - Sets the service to start automatically and starts it (with -NoStart it stays disabled)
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
.PARAMETER DataRoot
    The folder of the service's config and data (default %ProgramData%\BlueOnyxPrism; see above).
.PARAMETER NoStart
    Leave the service disabled: not started now, nor at the next boot (the first steps of an
    upgrade by hand). A run without it sets the service to start automatically and starts it.
.PARAMETER CheckOnly
    Run the checks only and change nothing (needs no administrator rights): says whether this
    install dir and data root would be accepted.
#>
param(
    [string]$InstallDir = (Split-Path -Parent $PSScriptRoot),
    [int]$Port = 32168,
    [int]$HttpsPort = 32169,
    [string]$Account = "",
    [string]$DataRoot = "",
    [switch]$NoStart,
    [switch]$CheckOnly
)
# First, before any module loads: PowerShell loads a cmdlet's module from the first folder of
# PSModulePath that has one, and a folder some installer added there may be one other accounts
# can write. This shell's own modules, then Windows PowerShell's (NetSecurity, CimCmdlets,
# Microsoft.PowerShell.LocalAccounts), both writable by administrators only. Strings only: a
# cmdlet here would load its module from the old path.
$bopWinPsModules = [Environment]::GetFolderPath('System') + '\WindowsPowerShell\v1.0\Modules'
if ("$PSHOME\Modules" -ieq $bopWinPsModules) { $env:PSModulePath = $bopWinPsModules } else { $env:PSModulePath = "$PSHOME\Modules;$bopWinPsModules" }

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
$ServiceName = "BlueOnyxPrismService"
$DisplayName = "Blue Onyx Prism"
$EventSource = "BlueOnyxPrism"
$VirtualAccount = "NT SERVICE\$ServiceName"

# The data-folder rule (the Bop* functions and SIDs), shared with the MSI.
$ruleScript = Join-Path $PSScriptRoot "data_folder.ps1"
if (-not (Test-Path -LiteralPath $ruleScript)) {
    throw "$ruleScript is missing; extract the whole release archive and run this script from its scripts folder."
}
. $ruleScript
# Where the program and the data live, and how an earlier version's install is recognised.
$layoutScript = Join-Path $PSScriptRoot "service_layout.ps1"
if (-not (Test-Path -LiteralPath $layoutScript)) {
    throw "$layoutScript is missing; extract the whole release archive and run this script from its scripts folder."
}
. $layoutScript
$ConfigName = $BopConfigName

# A refusal: nothing has been changed yet.
function Stop-Install([string]$Why) {
    throw "Blue Onyx Prism install stopped before changing anything: $Why"
}

# $Path is $Folder or below it (by name: the install dir and an existing data root are refused
# when written with a short 8.3 name, so both spellings are the long ones).
function Test-BopWithin([string]$Path, [string]$Folder) {
    $p = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    $f = [System.IO.Path]::GetFullPath($Folder).TrimEnd('\')
    return ($p -ieq $f) -or $p.StartsWith($f + '\', [System.StringComparison]::OrdinalIgnoreCase)
}

# A folder given on the command line: a full drive path (never relative to the current folder),
# a plain one (Get-BopPathProblem), and, when it exists, written with its long names. Returns it
# full, without a trailing \.
function Get-BopGivenFolder([string]$What, [string]$Path) {
    $why = Get-BopPathProblem $Path
    if ($why) { Stop-Install "the $What $Path $why." }
    if ($Path -notmatch '^[A-Za-z]:\\') { Stop-Install "the $What $Path is not a full path; pass it with its drive, such as C:\Program Files\Blue Onyx Prism." }
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    if ($null -ne (Get-BopAttributes $full)) {
        $long = $null
        try { $long = [BopFiles]::LongPath($full).TrimEnd('\') } catch { Stop-Install "the long name of the $What $full cannot be read ($(Get-BopOneLine $_.Exception.Message))." }
        # Windows PowerShell's GetFullPath already spells a short name long, so the text given is
        # compared too (a ~ and a digit, and not the long name).
        $given = $Path.TrimEnd('\')
        if ($long -ine $full -or ($given -match '~[0-9]' -and $given -ine $long)) { Stop-Install "the $What $given is written with a short (8.3) name; pass its full name, $long." }
    }
    return $full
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

# The MSI's install runs this service from its own program folder; this script would replace it.
try {
    $msi = @(Get-BopMsiProducts)
} catch {
    Stop-Install "Windows Installer could not be asked whether Blue Onyx Prism's MSI is installed ($(Get-BopOneLine $_.Exception.Message))."
}
if ($msi.Count -gt 0) {
    Stop-Install "Blue Onyx Prism is installed from its MSI ($($msi -join ', ')), which runs this service. Keep that install (a newer MSI updates it), or uninstall it in Settings > Apps first (its data folder stays unless you asked to delete it) and run this script again."
}

# Only a plain drive path (Get-BopPathProblem, audit S1c S4): every rule below compares names.
$InstallDir = Get-BopGivenFolder 'install dir' $InstallDir
$exe = Join-Path $InstallDir "blue-onyx-prism-service.exe"
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    Stop-Install "blue-onyx-prism-service.exe not found in '$InstallDir'. Pass -InstallDir."
}
# Never in the users' profiles, wherever they live (Get-BopProfileRoots): the walk below trusts
# the administrators' own accounts, and a profile is its user's to change (an administrator's
# too, from any of their programs).
$profileRoots = @(Get-BopProfileRoots)
foreach ($r in $profileRoots) {
    if (Test-BopWithin $InstallDir $r) {
        Stop-Install "the install dir $InstallDir is in $r, the users' profiles: a profile is its user's to change. Extract the release archive, as administrator, into a folder only administrators can change, such as C:\Program Files\Blue Onyx Prism, and run this script from there."
    }
}

# The service's account as a SID: the virtual account's is known before the service exists.
$useSystem = $Account -ieq "LocalSystem" -or $Account -ieq "NT AUTHORITY\SYSTEM"
# LocalService and NetworkService are shared: every Windows service running as one (several always
# run) would hold the service's Modify on the data root, its accounts and HTTPS key, and what it
# loads; the data root's walk refuses their entries on a rerun too. LocalSystem stays allowed.
$sharedAccount = "-Account $Account is an account Windows services share (several of them always run): each would get the service's permissions on the data root, the accounts and HTTPS key in it, and what the service loads. Leave -Account out (the service then runs as its own virtual account, NT SERVICE\$ServiceName), or pass LocalSystem or an account of its own."
if ($Account -match '^(NT AUTHORITY\\)?(LOCAL ?SERVICE|NETWORK ?SERVICE)$') { Stop-Install $sharedAccount }
$runAs = if ($Account -and -not $useSystem) { $Account } elseif ($useSystem) { "LocalSystem" } else { $VirtualAccount }
if ($useSystem) {
    $svcSid = $BopSY
} elseif ($Account) {
    try {
        $svcSid = (New-Object System.Security.Principal.NTAccount($Account)).Translate([System.Security.Principal.SecurityIdentifier]).Value
    } catch {
        Stop-Install "the account '$Account' was not found ($($_.Exception.Message))."
    }
    if ($svcSid -eq $BopLS -or $svcSid -eq 'S-1-5-20') { Stop-Install $sharedAccount }
} else {
    $svcSid = Get-BopServiceSid $ServiceName
}

# No process of the service while the folders are checked and their permissions written (a
# running service could swap a folder for a link between a check and the write that follows it).
# Its account now and the one it ran as so far. -CheckOnly (no administrator rights) only looks.
$existing = Get-CimInstance Win32_Service -Filter "Name='$ServiceName'" -OperationTimeoutSec 30
$ranAs = @(@($svcSid, (Get-BopServiceSid $ServiceName), $(if ($existing) { Get-StartNameSid $existing.StartName })) | Where-Object { $_ } | Select-Object -Unique)

# An install in an earlier version's layout (Get-BopOldLayout): its config and data beside the exe,
# here or beside the exe the existing service runs (its command line, Get-BopImagePathExe: only a
# quoted full path is read, any other is refused). Nothing of it is moved: the steps by hand
# (Get-BopOldLayoutRefusal; docs/guides/install.md "Upgrading an archive install"). A config alone in the install
# dir with no service is named as what it most likely is (Get-BopStrayConfigRefusal).
$defaultRoot = Join-Path ([Environment]::GetFolderPath('CommonApplicationData')) 'BlueOnyxPrism'
$shownRoot = if ($DataRoot) { $DataRoot } else { $defaultRoot }
$oldArgs = ''
$oldDirs = @($InstallDir)
# The account the existing service runs as (the refusal says what to do about it before copying).
$oldStart = if ($existing -and $existing.StartName) { [string]$existing.StartName } else { '' }
if ($existing) {
    try {
        $image = Get-BopImagePathExe ([string]$existing.PathName)
    } catch {
        Stop-Install "the service $ServiceName exists, and its command line (ImagePath) $($_.Exception.Message), so this script cannot tell which folder it runs from (an earlier install's config and data could be there). Copy what you want to keep from that folder as docs/guides/install.md ""Upgrading an archive install"" says, then remove the service as administrator (sc.exe delete $ServiceName) and run this script again."
    }
    $oldArgs = $image.Args
    $oldDirs += [System.IO.Path]::GetDirectoryName($image.Exe).TrimEnd('\')
}
foreach ($d in @($oldDirs | Select-Object -Unique)) {
    try {
        $found = @(Get-BopOldLayout $d)
    } catch {
        Stop-Install "$d cannot be listed ($(Get-BopOneLine $_.Exception.Message)), so this script cannot tell whether an earlier install keeps its config and data there."
    }
    if ($found.Count -eq 0) { continue }
    # Only a config, here, with no service: most likely the CLI run without --config.
    if (-not $existing -and $d -ieq $InstallDir -and @($found | Where-Object { $_ -notlike 'blue_onyx_prism_config*.json' }).Count -eq 0) {
        Stop-Install (Get-BopStrayConfigRefusal $d $found $shownRoot)
    }
    Stop-Install (Get-BopOldLayoutRefusal $d $found $shownRoot $ServiceName $oldStart)
}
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

$p = @(Get-BopFolderProblems -Path $InstallDir -Owners $trusted -Writers ($trusted + $BopCO))
if ($p.Count -gt 0) {
    Stop-Install "the install dir $InstallDir cannot be used safely: it $($p -join '; it '). Other accounts could have put DLLs in it that the service would load. Extract the release archive again, as administrator, into a folder only administrators can change, such as C:\Program Files\Blue Onyx Prism, and run this script from there."
}
$p = @(Get-BopAncestorProblems -Path $InstallDir -Trusted $trusted)
if ($p.Count -gt 0) {
    Stop-Install "the install dir $InstallDir could be replaced by another account: $($p -join '; '). Move it into a folder only administrators can change, such as C:\Program Files\Blue Onyx Prism."
}
# Everything below it too (audit S1d B2): no link, owned by those accounts, no entry letting
# another account change it, no program file with a second name. Its permissions are then
# written anew, every entry below reset to inherit them.
$p = @(Get-BopProgramTreeProblems -Dir $InstallDir -Owners $trusted -Writers ($trusted + $BopCO))
if ($p.Count -gt 0) {
    Stop-Install "the install dir $InstallDir cannot be used safely: $($p -join '; '). Other accounts could have changed what the service runs. Extract the release archive again, as administrator, into a new folder only administrators can change, such as C:\Program Files\Blue Onyx Prism, and run this script from there."
}

# ---- Where the config and the data live ----------------------------------------------------------
# Folders that are Windows', every program's or the users': no folder the service gets Modify on
# may be in them (see the folders the config names, below), and no data root but
# %ProgramData%\BlueOnyxPrism itself.
# The users' profiles are every profile Windows lists, wherever it lives (Get-BopProfileRoots).
$profileTrees = @($profileRoots | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\') } | Select-Object -Unique)
$systemTrees = @(@($env:SystemRoot, ${env:ProgramFiles}, ${env:ProgramFiles(x86)}, ${env:ProgramW6432}, $env:ProgramData, (Split-Path -Parent $env:PUBLIC)) | Where-Object { $_ } | ForEach-Object { [System.IO.Path]::GetFullPath($_).TrimEnd('\') }) + $profileTrees | Select-Object -Unique
# Why the folder $Path is refused by name (see the folders the config names), $null when it is not.
# -Read: a file or folder the service only reads or loads from (openvino_dir, a model): only the
# users' part of the rule (a profile, AppData, Start Menu, a short name), since the service gets no
# Modify there and an administrators' folder in Program Files is a fine place for a runtime.
function Get-BopNamedFolderProblem([string]$Path, [switch]$Read) {
    $full = [System.IO.Path]::GetFullPath($Path).TrimEnd('\')
    if (-not $Read -and -not [System.IO.Path]::GetDirectoryName($full)) { return 'is a drive root' }
    $trees = if ($Read) { $profileTrees } else { $systemTrees }
    $tree = @($trees | Where-Object { Test-BopWithin $full $_ }) | Select-Object -First 1
    if ($tree) { return "is in $tree, a folder of Windows, of all programs or of the users" }
    $parts = @($full.Substring([System.IO.Path]::GetPathRoot($full).Length).Split('\') | Where-Object { $_ })
    $user = @($parts | Where-Object { $_ -ieq 'AppData' -or $_ -ieq 'Start Menu' }) | Select-Object -First 1
    if ($user) { return "has a folder named $user in its path, which holds a user's programs or settings" }
    $odd = @($parts | Where-Object { $_ -match '~\d' -or $_ -match '[. ]$' }) | Select-Object -First 1
    if ($odd) { return "has the folder name '$odd', a short (8.3) name or one with a trailing dot or space; name it by its full name" }
    return $null
}

# The data root: -DataRoot, else %ProgramData%\BlueOnyxPrism; never taken from a config (audit
# S1d B1). Any other folder passes the name rule the folders the config names pass: the service
# gets Modify inside it.
$rootGiven = [bool]$DataRoot
if (-not $rootGiven) { $DataRoot = $defaultRoot }
$dataRoot = Get-BopGivenFolder 'data root' $DataRoot
if ((Test-BopWithin $dataRoot $InstallDir) -or (Test-BopWithin $InstallDir $dataRoot)) {
    Stop-Install "the data root $dataRoot is the install dir $InstallDir, in it or above it: the service writes in the data root, and the install dir holds the program. Pass another -DataRoot (by default %ProgramData%\BlueOnyxPrism)."
}
if (-not (Test-BopSamePath $dataRoot $defaultRoot)) {
    $named = Get-BopNamedFolderProblem $dataRoot
    if ($named) {
        Stop-Install "the data root $dataRoot $named, so it is refused: the service gets Modify inside it. Of those folders only $defaultRoot itself is accepted; pass a -DataRoot of its own (for example D:\BlueOnyxPrism), or none."
    }
}
$cfgFile = Join-Path $dataRoot $ConfigName
# A data root holding the program is an install dir (of an earlier install, say): the service
# writes in the data root, so it would write beside an exe and the scripts.
foreach ($n in @('blue-onyx-prism-service.exe', 'scripts')) {
    if ($null -ne (Get-BopAttributes (Join-Path $dataRoot $n))) {
        Stop-Install "the data root $dataRoot holds $n, so it is a program folder, not a data root: the service writes in the data root. Pass another -DataRoot (by default %ProgramData%\BlueOnyxPrism), a folder of its own."
    }
}

# An existing service started with another config keeps its data where that config is.
if ($oldArgs -match '--config') {
    $svcCfg = Get-BopConfigArg $oldArgs ([System.IO.Path]::GetDirectoryName($image.Exe))
    if (-not $svcCfg -or (Get-BopPathProblem $svcCfg) -or -not (Test-BopSamePath $svcCfg $cfgFile)) {
        Stop-Install "the service $ServiceName runs with --config $svcCfg, not $cfgFile, and keeps its data where that config is. Pass -DataRoot with the folder of that config and run this script again."
    }
}

# The config the service will start with, the data root's. One that cannot be read is a refusal:
# this script would not know which folders to check.
$cfg = $null
if ($null -ne (Get-BopAttributes $cfgFile)) {
    try {
        $cfg = [System.IO.File]::ReadAllText($cfgFile) | ConvertFrom-Json
    } catch {
        Stop-Install "$cfgFile cannot be read as JSON ($(Get-BopOneLine $_.Exception.Message)). Fix it (or move it away to start from defaults) and run this script again."
    }
}
# The data root's config: the service may change it, and so the file under any other name.
if ($null -ne (Get-BopAttributes $cfgFile)) {
    $a = Get-BopAttributes $cfgFile
    if ((Test-BopLink $a) -or ($a -band [System.IO.FileAttributes]::Directory) -ne 0) { Stop-Install "$cfgFile is a link or a folder, not a file. Remove it and run this script again." }
    if (Test-BopHardLinked $cfgFile) { Stop-Install "$cfgFile has another name (a hard link), which shares its permissions: the service's Modify on it would reach that file too. Replace it with a copy (copy it elsewhere, delete it, copy it back) and run this script again." }
}
# A config path as a full path ($Base for a relative one), $null when the config omits it; a
# dotted name is a key of a section (collect.dir). Only a plain drive path passes
# (Get-BopPathProblem, audit S1c S4).
# The member $Key of the config object $Obj, $null when absent. PowerShell finds a member in any
# case, the service only by its exact name (another case is no key to it: the service would use
# its default where this script checked the value), so a key in another case is refused.
function Get-ConfigMember($Obj, [string]$Key) {
    $m = $Obj.PSObject.Properties[$Key]
    if ($m -and $m.Name -cne $Key) {
        Stop-Install "$cfgFile names $($m.Name), which the service does not read (keys are case-sensitive; it would use its default for $Key). Write it as $Key and run this script again."
    }
    return $m
}
function Get-ConfigPath([string]$Name, [string]$Base) {
    if ($null -eq $cfg) { return $null }
    $obj = $cfg
    $keys = $Name.Split('.')
    for ($i = 0; $i -lt $keys.Count - 1; $i++) {
        if ($obj -isnot [System.Management.Automation.PSCustomObject]) { return $null }
        $m = Get-ConfigMember $obj $keys[$i]
        if (-not $m -or $null -eq $m.Value) { return $null }
        $obj = $m.Value
    }
    if ($obj -isnot [System.Management.Automation.PSCustomObject]) { return $null }
    $m = Get-ConfigMember $obj $keys[-1]
    if (-not $m -or -not $m.Value) { return $null }
    return Resolve-ConfigValue $Name ([string]$m.Value) $Base
}
# The config value $Value of $Name as a full path ($Base for a relative one); refused unless a plain
# drive path (Get-BopPathProblem).
function Resolve-ConfigValue([string]$Name, [string]$Value, [string]$Base) {
    $v = $Value
    $why = Get-BopPathProblem $v
    if (-not $why -and -not [System.IO.Path]::IsPathRooted($v)) {
        $v = Join-Path $Base $v
        $why = Get-BopPathProblem $v
    }
    if ($why) { Stop-Install "$Name $v $why." }
    return [System.IO.Path]::GetFullPath($v).TrimEnd('\')
}
if ($cfg) {
    # download_dir must be the data root, or the service would keep its data elsewhere (without
    # one, beside its exe).
    $dd = Get-ConfigPath "download_dir" $InstallDir
    if (-not $dd -or -not (Test-BopSamePath $dd $dataRoot)) {
        $named = if ($dd) { "names the download_dir $dd" } else { "names no download_dir (the service would keep its data in the install dir)" }
        Stop-Install "$cfgFile $named, not the data root $dataRoot. Set download_dir to $dataRoot in it (or move it away to start from defaults) and run this script again."
    }
    # Without a cache_dir key the service uses cache beside its exe, in the install dir, where it
    # gets no permission (and writes that default back into the config). An empty one turns the
    # cache off; any other is checked with the folders below.
    if ($null -eq (Get-ConfigMember $cfg 'cache_dir')) {
        Stop-Install "$cfgFile names no cache_dir, so the service would keep its model cache in the install dir $InstallDir, where it gets no permission. Set cache_dir to $(Join-Path $dataRoot 'cache') in it and run this script again."
    }
    # The runtime folders the config names (relative ones against the install dir, as the service
    # resolves them): the service loads DLLs from them. One in the install dir or the data root
    # follows that folder's rule; any other must pass the data root's (owned by Administrators,
    # SYSTEM or an administrator, its DACL protected, nobody but those and the service able to
    # write to it, no folder above it another account could rename). Without the key the runtime
    # is downloaded into the data root.
    foreach ($key in @('openvino_dir', 'onnxruntime_dir')) {
        $d = Get-ConfigPath $key $InstallDir
        if (-not $d -or (Test-BopWithin $d $InstallDir) -or (Test-BopWithin $d $dataRoot)) { continue }
        $named = Get-BopNamedFolderProblem $d -Read
        if ($named) {
            Stop-Install "$key $d $named, so it is refused: the service loads DLLs from it, and a user's folder is that user's programs' to change. Remove $key from the config (the runtime then downloads into $dataRoot), or name a folder only administrators can change, and run this script again."
        }
        $p = @(Get-BopFolderProblems -Path $d -Owners $trusted -Writers (@($BopBA, $BopSY, $svcSid, $BopSvc) + $admins) -Protected) + @(Get-BopAncestorProblems -Path $d -Trusted $trusted)
        if ($p.Count -gt 0) {
            Stop-Install "$key $d, a folder the service loads DLLs from, cannot be used safely: it $($p -join '; it '). Remove $key from the config (the runtime then downloads into $dataRoot), or give that folder the data root's permissions, and run this script again."
        }
    }
    # The files and folders the service reads that the config names (a model and its classes, the
    # HTTPS certificate and key, training and benchmark image sets): one outside the install dir and
    # the data root must not be in a user's folder (Get-BopNamedFolderProblem -Read), and its folder
    # (a folder itself) must exist, be owned by and writable only by administrators, SYSTEM and the
    # service, with no folder above it another account could rename (a missing one, such as
    # C:\blue-onyx once deleted, could be made by anyone, who would then pick what the service reads);
    # a file there must not be a link, nor writable by another account.
    $readWriters = @($BopBA, $BopSY, $BopTI, $BopCO, $svcSid, $BopSvc) + $admins
    $reads = New-Object System.Collections.Generic.List[object]
    $mm = Get-ConfigMember $cfg 'models'
    if ($mm -and $mm.Value) {
        $i = 0
        foreach ($e in @($mm.Value)) {
            if ($e -is [System.Management.Automation.PSCustomObject]) {
                foreach ($k in @('path', 'classes')) {
                    $v = Get-ConfigMember $e $k
                    if ($v -and $v.Value) { $reads.Add(@("models[$i].$k", (Resolve-ConfigValue "models[$i].$k" ([string]$v.Value) $InstallDir), $false)) }
                }
            }
            $i++
        }
    }
    foreach ($k in @('tls_cert_path', 'tls_key_path')) {
        $v = Get-ConfigPath $k $dataRoot
        if ($v) { $reads.Add(@($k, $v, $false)) }
    }
    foreach ($section in @('training', 'benchmark')) {
        $sm = Get-ConfigMember $cfg $section
        if (-not $sm -or $sm.Value -isnot [System.Management.Automation.PSCustomObject]) { continue }
        $dm = Get-ConfigMember $sm.Value 'datasets'
        if (-not $dm -or -not $dm.Value) { continue }
        $i = 0
        foreach ($e in @($dm.Value)) {
            $name = "$section.datasets[$i]"
            if ($e -is [string]) {
                # training: a folder; benchmark: an image set's id, or dir:<folder>.
                if ($section -eq 'training') { $reads.Add(@($name, (Resolve-ConfigValue $name $e $dataRoot), $true)) }
                elseif ($e.Trim() -like 'dir:*') { $reads.Add(@($name, (Resolve-ConfigValue $name $e.Trim().Substring(4).Trim() $dataRoot), $true)) }
            } elseif ($e -is [System.Management.Automation.PSCustomObject]) {
                $dv = Get-ConfigMember $e 'dir'
                if ($dv -and $dv.Value) { $reads.Add(@("$name.dir", (Resolve-ConfigValue "$name.dir" ([string]$dv.Value) $dataRoot), $true)) }
                $gv = Get-ConfigMember $e 'gt'
                if ($gv -and $gv.Value) {
                    $g = Resolve-ConfigValue "$name.gt" ([string]$gv.Value) $dataRoot
                    $ga = Get-BopAttributes $g
                    $reads.Add(@("$name.gt", $g, ($null -ne $ga -and ($ga -band [System.IO.FileAttributes]::Directory) -ne 0)))
                }
            }
            $i++
        }
    }
    foreach ($r in $reads) {
        $key, $path, $isFolder = $r
        if ((Test-BopWithin $path $InstallDir) -or (Test-BopWithin $path $dataRoot)) { continue }
        $named = Get-BopNamedFolderProblem $path -Read
        if ($named) {
            Stop-Install "$key $path $named, so it is refused: the service reads it, and a user's folder is that user's programs' to change. Copy it into the data root $dataRoot, name the copy in $cfgFile, and run this script again."
        }
        $folder = if ($isFolder) { $path } else { [System.IO.Path]::GetDirectoryName($path) }
        if ($null -eq (Get-BopAttributes $folder)) {
            Stop-Install "$key $path is in $folder, which does not exist: whoever makes it would choose what the service reads. Copy it into the data root $dataRoot and name the copy in $cfgFile (or create that folder, as administrator, somewhere only administrators can change), and run this script again."
        }
        $p = @(Get-BopFolderProblems -Path $folder -Owners $trusted -Writers $readWriters | ForEach-Object { "$folder $_" }) + @(Get-BopAncestorProblems -Path $folder -Trusted $trusted)
        if (-not $isFolder) {
            $fa = Get-BopAttributes $path
            if ($null -ne $fa) {
                if (Test-BopLink $fa) {
                    $p += "$path is a link (a junction, symbolic link or other reparse point), so it may lead anywhere"
                } else {
                    $p += @(Get-BopSddlProblems -Sddl ((Get-BopEntrySd $path).GetSddlForm([System.Security.AccessControl.AccessControlSections]'Owner, Access')) -Owners ($trusted + @($svcSid, $BopSvc)) -Writers $readWriters | ForEach-Object { "$path $_" })
                }
            }
        }
        if ($p.Count -gt 0) {
            Stop-Install "$key $path, which the service reads, cannot be used safely: $($p -join '; '). Another account could change what the service loads. Copy it into the data root $dataRoot, name the copy in $cfgFile, and run this script again."
        }
    }
}

foreach ($dir in @($InstallDir, $dataRoot) | Select-Object -Unique) {
    $v = Get-BopVolumeProblem $dir
    if ($v) { Stop-Install "$v (without permissions every account could change what the service loads)." }
}

$makeRoot = $false
$p = @(Get-BopAncestorProblems -Path $dataRoot -Trusted $trusted)
if ($p.Count -gt 0) {
    Stop-Install "the data root $dataRoot could be replaced by another account: $($p -join '; '). Choose a -DataRoot in a folder only administrators can change."
}
if ($null -eq (Get-BopAttributes $dataRoot)) {
    $parent = [System.IO.Path]::GetDirectoryName($dataRoot)
    if ($null -eq (Get-BopAttributes $parent)) {
        Stop-Install "the folder above the data root $dataRoot ($parent) does not exist. Create it, as administrator, somewhere only administrators can change, and run this script again (it makes $dataRoot itself)."
    }
    $makeRoot = $true
} else {
    # LocalService (the MSI's service account before it ran as its own virtual account): shared
    # with Windows services that run all the time, so this script never rewrites a folder they may
    # write (its writes go by path). The MSI resets such a folder on its own upgrade.
    if ((Get-BopSddl $dataRoot) -match ";(LS|$BopLS)\)") {
        Stop-Install "the data root $dataRoot gives LocalService permissions (an MSI install from before the service had its own account, or a grant by hand): LocalService is shared with Windows services that keep running, so this script does not rewrite that folder. Pass a new -DataRoot, or have an administrator remove LocalService's entries from $dataRoot and everything in it, and run this script again."
    }
    $p = @(Get-BopFolderProblems -Path $dataRoot -Owners $trusted -Writers (@($BopBA, $BopSY, $svcSid, $BopSvc) + $admins) -Protected)
    if ($p.Count -gt 0) {
        Stop-Install "the data root $dataRoot cannot be used safely: it $($p -join '; it '). Other accounts may have put files in it that the service would load. Rename it (for example to $(Split-Path -Leaf $dataRoot).old), run this script again (it then makes a new $dataRoot), and copy back what you trust."
    }
}

# Folders the service writes, which this script grants it Modify on. A link there would send the
# grant, and the service's writes, somewhere else.
$dataDirs = [System.Collections.Generic.List[string]]::new()
# Paths the service config names (relative ones resolve against the install dir; models_dir
# against download_dir). Each gets Modify, so one in the install dir is refused and one outside the
# data root must pass the data root's rule first (audit S1c L6). Refused by name: a drive root; anything in the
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
# its own exe and the CLI. One inside the data root (which may be under ProgramData: it is by
# default) follows its rule, and no folder from there down to it may be a link
# (Assert-BopNoLinkSoFar, audit S1c review B1).
# The data root when $Path is in it, else $null.
function Get-BopOwnRoot([string]$Path) {
    if (Test-BopWithin $Path $dataRoot) { return $dataRoot }
    return $null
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
# Whether the folder $Path holds nothing (foreach: PowerShell 7 finds no GetEnumerator on the
# enumerable EnumerateFileSystemEntries returns).
function Test-BopEmpty([string]$Path) {
    foreach ($x in [System.IO.Directory]::EnumerateFileSystemEntries($Path)) { return $false }
    return $true
}
$makeDirs = [System.Collections.Generic.List[string]]::new()
$protectDirs = [System.Collections.Generic.List[string]]::new()
foreach ($named in @(
        @("models_dir", (Get-ConfigPath "models_dir" $dataRoot)),
        @("cache_dir", (Get-ConfigPath "cache_dir" $InstallDir)),
        @("save_image_path", (Get-ConfigPath "save_image_path" $InstallDir)),
        @("log_path", (Get-ConfigPath "log_path" $InstallDir)),
        @("collect.dir", (Get-ConfigPath "collect.dir" $dataRoot)),
        @("collect.review_dir", (Get-ConfigPath "collect.review_dir" $dataRoot)),
        @("training.dir", (Get-ConfigPath "training.dir" $dataRoot)))) {
    $key, $d = $named
    if (-not $d) { continue }
    if ((Test-BopWithin $InstallDir $d) -or (Test-BopWithin $dataRoot $d)) {
        Stop-Install "$key $d is the install dir or the data root, or a folder above one of them: the service would get Modify on the folder of its own exe. Name a folder of its own in the config (for example logs) and run this script again."
    }
    if (Test-BopWithin $d $InstallDir) {
        Stop-Install "$key $d is in the install dir $InstallDir, which holds only the program: the service gets no permission there. Name a folder in the data root $dataRoot (a full path) in $cfgFile and run this script again."
    }
    foreach ($private in @((Join-Path $dataRoot 'auth'), (Join-Path $dataRoot 'tools\hf'))) {
        if (Test-BopWithin $d $private) {
            Stop-Install "$key $d is in $private, which holds the accounts, the HTTPS key or the Hugging Face token and gets permissions of its own. Name another folder in the data root $dataRoot in $cfgFile and run this script again."
        }
    }
    $dataDirs.Add($d)
    $own = Get-BopOwnRoot $d
    if ($own) {
        # Inside the data root: its rule, and no link on the way down.
        try {
            Assert-BopNoLinkSoFar $dataRoot $d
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
        # Granted only when it is empty (protected now when it inherits) or its DACL names the
        # service already (this script's grant on an earlier run): a folder holding files that
        # never was the service's is someone else's, inheriting (C:\inetpub\wwwroot, audit S1c
        # review S3) or protected (one a SYSTEM task runs from, say), and its files would become
        # the service's to change.
        if (Test-BopEmpty $d) {
            if (-not (Test-BopProtected $d)) {
                $protectDirs.Add($d)
                Write-Host "$key $d is empty and takes its permissions from the folder above: it is to be protected (Administrators, SYSTEM and the service account only)."
            }
        } elseif (-not (Test-BopProtected $d)) {
            Stop-Install "$key $d is not protected (it takes its permissions from the folder above) and holds files, so it is another program's or user's folder: the service would get Modify on all of it. Name a new folder in the config (this script makes it with permissions of its own) and run this script again."
        } elseif (-not (Test-BopServiceGranted (Get-BopEntrySd $d) $svcSid)) {
            Stop-Install "$key $d holds files and its permissions do not name the service ($runAs), so it is not a folder this script gave the service: Modify would hand it everything in it. Name a new or empty folder in the config (this script makes and protects it) and run this script again."
        }
    }
}
# The data root as it is now (it exists from a second run on, after data was copied in), walked
# without entering a link (Get-BopDataRootWalk): no junction, symbolic link or other reparse point
# anywhere below it but inside tools (uv's caches and environments, rebuilt by the service): a copy
# into it, the service or this script's grant would follow one (robocopy's /XJD /XJF copies none;
# this catches a copy made otherwise). And no permissions below it that let an account in other
# than administrators, SYSTEM, TrustedInstaller and the service (Get-BopUntrustedEntry, the rule of
# src/backend/acl.rs only_trusted): an MSI install from before the service's own account left
# LocalService on protected folders such as auth\tls, which the data root's DACL does not reach.
# What this script, scripts\data_folder.ps1 and the service write passes: the data root's, auth's
# and tools\hf's entries (Administrators, SYSTEM, the service, OWNER RIGHTS read-permissions), the
# grant on a folder the config names, and a CLI command's private folder (the administrator who ran
# it). A folder or permissions that cannot be read refuse.
if (-not $makeRoot) {
    Write-Host "Checking every file and folder in $dataRoot ..."
    try {
        $walk = Get-BopDataRootWalk $dataRoot (@($trusted) + @($svcSid, $BopSvc)) (Join-Path $dataRoot 'tools')
    } catch {
        Stop-Install "$dataRoot could not be read through ($(Get-BopOneLine $_.Exception.Message)): this script checks every file and folder in it before the service gets permissions there. Fix that (an administrator must be able to list every folder and read every permission in it), or pass a new -DataRoot, and run this script again."
    }
    Write-Host "Checked $($walk.Count) files and folders in $dataRoot."
    if ($walk.Links.Count -gt 0) {
        Stop-Install "$dataRoot holds a junction, symbolic link or other reparse point: $($walk.Links -join '; ') (the first $($walk.Links.Count) found; only tools may hold them). A copy into it, the service or this script's grant would follow it. See where each leads, remove it (rmdir removes a link and leaves its target alone), copy that data again with robocopy /E /XJD /XJF, and run this script again."
    }
    if ($walk.Open.Count -gt 0) {
        Stop-Install "$dataRoot holds files or folders whose permissions let other accounts than administrators, SYSTEM and the service in (LocalService from an MSI install before the service had its own account, or a grant by hand): $($walk.Open -join '; ') (the first $($walk.Open.Count) found). Accounts Windows services share keep running, so this script does not rewrite them. Pass a new -DataRoot, or have an administrator remove those entries (icacls <path> /reset makes one inherit the data root's) and run this script again."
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
$rootNote = if ($makeRoot) { " (to be made)" } else { "" }
Write-Host "Checks passed: install dir $InstallDir, data root $dataRoot$rootNote, config $cfgFile, service account $runAs ($svcSid)."
if ($CheckOnly) {
    Write-Host "-CheckOnly: nothing was changed."
    return
}
# The password of a named account, asked before anything changes (a cancelled prompt leaves the
# old service as it was).
$cred = $null
if ($Account -and -not $useSystem) {
    $cred = Get-Credential -UserName $Account -Message "Password for $Account (service logon)"
    if (-not $cred) { Stop-Install "no password was given for $Account." }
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
$sofar = 'the event log source and ServicesPipeTimeout'

# The data root first: made when missing, with the MSI's DACL (Get-BopRootDacl: the service's
# SID, which is in its token whatever account it runs as, sidtype unrestricted).
$rootDacl = Get-BopRootDacl $BopSvc -UsersReadFiles
if ($makeRoot) {
    New-BopProtectedFolder $dataRoot ("O:$BopBA" + $rootDacl)
    $p = @(Get-BopFolderProblems -Path $dataRoot -Owners @($BopBA) -Writers @($BopBA, $BopSY, $BopSvc) -Protected)
    if ($p.Count -gt 0) {
        throw "The data root $dataRoot was made by another account at the moment this script made it: it $($p -join '; it '). This script changed $sofar. Delete it and run this script again."
    }
    Write-Host "Made $dataRoot (Administrators, SYSTEM and the service only)."
    $sofar += ", the data root $dataRoot (made, empty)"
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
    throw "$($left.Count) process(es) of the service still run 60 s after it stopped: $(($left | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', '). The service is still registered and stopped; this script changed $sofar. Restart Windows, then run this script again."
}
if ($current) {
    Write-Host "Service already exists; deleting it first ..."
    Remove-ServiceIfPresent $ServiceName
}
# A process that started in between (the service deleted now: nothing can start it again).
$left = @(Wait-ServiceProcesses $ranAs)
if ($left.Count -gt 0) {
    throw "$($left.Count) process(es) of the service still run 60 s after it was deleted: $(($left | ForEach-Object { "$($_.ProcessName) ($($_.Id))" }) -join ', '). The service $ServiceName is deleted; this script changed $sofar. Restart Windows, then run this script again: it registers the service anew."
}

Write-Host "Registering service $ServiceName (account: $runAs) ..."
# Through New-Service (the SCM's API), never sc.exe's command line: a binPath= value with quotes
# inside is split there. Disabled until every step below is done (a reboot half way must not start
# it before its folders have their permissions); set to Automatic at the end.
$binPath = "`"$exe`" --config `"$cfgFile`""
if ($Account -and -not $useSystem) {
    # The password goes to the SCM through a credential object, never on a command line.
    New-Service -Name $ServiceName -BinaryPathName $binPath -DisplayName $DisplayName `
        -StartupType Disabled -Credential $cred | Out-Null
    Write-Host "Make sure $Account has the 'Log on as a service' right (secpol.msc > Local Policies > User Rights Assignment)."
} else {
    New-Service -Name $ServiceName -BinaryPathName $binPath -DisplayName $DisplayName -StartupType Disabled | Out-Null
    Invoke-Sc sidtype $ServiceName unrestricted
    if (-not $useSystem) {
        # Virtual account: created by the SCM for this service, no password.
        Invoke-Sc config $ServiceName obj= $VirtualAccount
    }
}
Invoke-Sc config $ServiceName type= own
$registered = (Get-CimInstance Win32_Service -Filter "Name='$ServiceName'" -OperationTimeoutSec 30).PathName
if ($registered -ne $binPath) {
    throw "The service was registered with the command line $registered, not $binPath. Run this script again; if it repeats, report it."
}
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

# --- Permissions --------------------------------------------------------------------------------
# SIDs, so the script works on non-English Windows (and before the virtual account resolves).
$Svc = "*$svcSid"

$rootSddl = Get-BopSddl $dataRoot
if (-not (Test-BopSddlExact -Sddl $rootSddl -Dacl $rootDacl)) {
    Assert-BopNoLink $dataRoot $dataRoot
    Set-BopDacl $dataRoot $rootDacl
    Write-Host "Set the permissions of $dataRoot (Administrators and SYSTEM full control, the service Modify inside it, Users read on its own files)."
}
# <data root>\auth (src/private_dir.rs): the HTTPS certificate's private key, the accounts: a
# protected DACL of its own, Administrators and SYSTEM full control, the service Modify (it writes
# its certificate there), no Users. <data root>\tools\hf (hf-login's token): the same, the service
# read only.
Initialize-BopSubfolder $dataRoot $authDir (Get-BopAuthDacl $BopSvc) $BopBA -Create
Initialize-BopSubfolder $dataRoot $tokenDir (Get-BopTokenDacl $BopSvc) $BopBA
Write-Host "Protected $authDir (Administrators, SYSTEM and the service only)."

# The install dir: the program only. Exactly Administrators and SYSTEM full control, Users read and
# execute, OWNER RIGHTS read-permissions only; every file and folder below inherits it
# (Set-BopInstallDir: an entry of its own, an earlier install's grant to the service included, is
# reset; a failure stops here).
Write-Host "Setting the ACL of $InstallDir (Administrators/SYSTEM full, Users read+execute, nothing for the service) ..."
Set-BopInstallDir $InstallDir

# Stop timeout at an OS shutdown: the service accepts PRESHUTDOWN, and the SCM then waits for it
# up to this timeout (Windows' default is 10 s). The service binary sets it to 75 s
# (runner::SERVICE_MANAGER_STOP), above the service's own 60 s stop bound, through
# ChangeServiceConfig2 (sc.exe has no such option). A failure only warns: Stop still works. The
# first time this script runs the exe, as administrator: only now that the install dir passed
# its walk and has its permissions.
& $exe --set-preshutdown-timeout
if ($LASTEXITCODE -ne 0) {
    Write-Warning "Could not set the preshutdown timeout (exit $LASTEXITCODE); an OS shutdown gives the service 10 s to stop."
}

if (-not $useSystem) {
    # The folders the config names outside the data root (made when missing) and in it: Modify,
    # inherited by everything inside. One outside the data root is made with its protected DACL
    # in one step, and checked again before the grant; an empty one that inherits gets that DACL
    # now. One inside the data root is checked for links from it down right before it is made and
    # again right before the grant (Assert-BopNoLink; by path, as the other re-checks: a swap in
    # the moment between check and write is not caught).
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
    if ($dataDirs.Count -gt 0) { Write-Host "Granted $runAs Modify on: $($dataDirs -join ', ')." }
    Write-Host "A save_image_path or log_path outside $dataRoot added later needs: icacls <dir> /grant `"${runAs}:(OI)(CI)M`""
}

# Both ports, for the service's exe only (another program on the port gets no rule), the local
# subnet only, on the Domain and Private profiles (never Public: a laptop on a cafe's network
# keeps the ports closed). An existing rule of an older install gets that program, scope and those
# profiles too.
foreach ($rule in @(
        @{ Name = "Blue Onyx Prism ($Port)"; Port = $Port },
        @{ Name = "Blue Onyx Prism HTTPS ($HttpsPort)"; Port = $HttpsPort })) {
    Write-Host "Firewall rule for TCP $($rule.Port) (local subnet, Domain and Private profiles) ..."
    $existing = Get-NetFirewallRule -DisplayName $rule.Name -ErrorAction SilentlyContinue
    if ($existing) {
        $existing | Set-NetFirewallRule -RemoteAddress LocalSubnet -Profile Domain,Private -Program $exe
    } else {
        New-NetFirewallRule -DisplayName $rule.Name -Direction Inbound -Protocol TCP -LocalPort $rule.Port -RemoteAddress LocalSubnet -Profile Domain,Private -Action Allow -Program $exe | Out-Null
    }
}

# -NoStart leaves the service Disabled (it was registered so): during an upgrade by hand it runs
# as the same virtual account the old one did, which can still change the old folder, so it must
# not start (at a reboot, say) while data is copied out of there. A run without -NoStart, after
# every check passed, sets it to start automatically and starts it.
if ($NoStart) {
    Write-Host "Service $ServiceName left disabled (-NoStart). Run scripts\install_service.ps1 again without -NoStart to start it."
} else {
    Set-Service -Name $ServiceName -StartupType Automatic
    Write-Host "Service $ServiceName set to start automatically."
    Write-Host "Starting service ..."
    Start-Service $ServiceName
    Start-Sleep -Seconds 3
    Get-Service $ServiceName | Format-Table -AutoSize
    Write-Host "First start compiles the models; watch https://localhost:$HttpsPort/ (the web UI; the browser warns once"
    Write-Host "about the self-signed certificate: compare its SHA-256 with 'blue-onyx-prism tls-fingerprint') and the"
    Write-Host "Application event log. Blue Iris uses http://<this machine's IP>:$Port/ (plain HTTP, no account)."
    $cli = Join-Path $InstallDir "blue-onyx-prism.exe"
    Write-Host "The first visit creates the first web UI account with the one-time code this prints (as administrator):"
    Write-Host "  & '$($cli.Replace("'", "''"))' --config '$($cfgFile.Replace("'", "''"))' setup-code"
    Write-Host "If the GPU is not used under $runAs, reinstall with -Account LocalSystem."
}

Write-Host ""
Write-Host "Manage with:  net start $ServiceName | net stop $ServiceName | .\scripts\uninstall_service.ps1"
Write-Host "Config file:  $cfgFile"
