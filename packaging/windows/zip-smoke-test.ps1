<#
.SYNOPSIS
    Elevated test of the release archive's service install (scripts\install_service.ps1): an
    install in an earlier version's layout is refused before any change, with the steps by hand;
    so is a service command line the script cannot read, and an install dir another account could
    change (an entry a file inherited) or holding a junction; a fresh install makes the data root,
    writes the install dir's DACL and starts the service from the data root's config;
    uninstall_service.ps1 keeps the data. It changes the machine (a service, Program Files,
    ProgramData, firewall rules): CI only, in the installers job after smoke-test.ps1's rounds,
    which leave the machine clean.
.DESCRIPTION
    The earlier layout is made by hand, as that script left it (no published archive is needed):
    the exes and scripts in C:\Program Files\BopZipSmokeOld with Administrators and SYSTEM full
    control, Users read, the service's read plus create-files and CREATOR OWNER Modify on the
    folder, Modify on its data folders and config; a file the service made beside the exe (owned
    by its SID); the service registered without --config. This release goes to
    C:\Program Files\BopZipSmoke. Every refused run is checked to leave everything as it was: the
    owner, DACL, attributes, size and time of every entry of both folders, the data root's place
    and a junction's target, the service's registry key and what sc.exe shows of it, the firewall
    rules, the script's registry state and the event log source.
    1. Run from the old folder: refused (an earlier layout in the install dir).
    2. Run from the new folder: refused (an earlier layout beside the exe the registered service
       runs), the message giving the steps by hand; data without a config too.
    3. A service command line that is not a quoted full .exe path without % (\??\..., an
       unquoted path, a quote never closed) is refused, naming sc.exe delete.
    4. The steps by hand: the old folder's uninstall_service.ps1 removes the service and leaves
       the old folder as it was.
    5. An install dir with a folder moved in from a folder every user could change (it keeps an
       inherited Modify for Authenticated Users), and one with a junction, are refused.
    6. A fresh install: the data root and auth exactly their DACLs, the install dir exactly its
       DACL with no entry of its own below it, the old folder as it was, the service disabled
       with --config (-NoStart). Then the steps of docs/guides/install.md "Upgrading an archive install": robocopy /E /XJD /XJF of dataset, models
       and training (/XD work) inherits the data root's DACL and copies or follows none of a
       junction, a directory and a file symbolic link (what /XJ alone does is printed); the old
       config copied in is refused by the next run (no download_dir, then a relative cache_dir,
       then none), and a symbolic link planted in the copied dataset by its walk; once fixed it
       passes and the service stays disabled. Then --remove-data-folder deletes the old folder
       (its links as links, their targets kept).
    7. A run without -NoStart sets it to start automatically and starts it as its virtual
       account from the data root's config (the one those steps copied in); a second install
       run passes and leaves that config alone.
    8. uninstall_service.ps1 removes the service and keeps the data root; --remove-data-folder
       deletes the data root; the test then deletes the other folders.
.PARAMETER Bin
    The folder with this build's blue-onyx-prism-service.exe and blue-onyx-prism.exe.
#>
param(
    [Parameter(Mandatory)][string]$Bin,
    [int]$Port = 32168,
    [int]$HttpsPort = 32169
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'bounded.ps1')
Enter-BopJob
$Repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
. (Join-Path $Repo 'scripts\data_folder.ps1')
. (Join-Path $Repo 'scripts\service_layout.ps1')

$Service = 'BlueOnyxPrismService'
$Old = Join-Path ${env:ProgramFiles} 'BopZipSmokeOld'
$Inst = Join-Path ${env:ProgramFiles} 'BopZipSmoke'
$Root = Join-Path $env:ProgramData 'BlueOnyxPrism'
$Stale = Join-Path $env:SystemDrive 'BopZipStale'
$ProbeTarget = Join-Path $env:ProgramData 'BopZipProbeTarget'
$Cfg = $BopConfigName
$Log = Join-Path (Get-Location) 'zip-smoke.log'
$PowerShell = Join-Path ([Environment]::GetFolderPath('System')) 'WindowsPowerShell\v1.0\powershell.exe'

function Fail([string]$Message) {
    Write-Host "::error::archive install: $Message"
    Show-Diagnostics -Logs @($Log)
    exit 1
}
function Step([string]$Text) { Write-Host "::notice::archive install: $Text ($((Get-Date).ToString('HH:mm:ss')))" }
# A script of the folder $From (default: this release's), in Windows PowerShell, at most 5
# minutes; its output is appended to the log and returned.
function Invoke-Script([string]$Name, [string[]]$Arguments, [string]$From = $Inst) {
    $r = Invoke-Bounded -What $Name -File $PowerShell -Arguments (@('-NoLogo', '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', (Join-Path $From "scripts\$Name")) + $Arguments) -Seconds 300 -Logs @($Log) -Capture
    $text = (@($r.Output) + @($r.Errors)) -join "`n"
    Add-Content -LiteralPath $Log -Value "==== $From\scripts\$Name $($Arguments -join ' ') (exit $($r.ExitCode))`n$text"
    if ($r.TimedOut) { Fail "$Name did not end within 300 s" }
    # On one line: Windows PowerShell wraps a thrown message at the console width, so a phrase
    # the checks look for can span a line break.
    return [pscustomobject]@{ Code = $r.ExitCode; Text = (Get-BopOneLine $text) }
}
function Invoke-Icacls-Or-Fail([string[]]$Arguments) {
    $out = & icacls.exe @Arguments 2>&1
    if ($LASTEXITCODE -ne 0) { Fail "icacls $($Arguments -join ' ') failed: $out" }
}
# The SIDs with explicit entries on $Path. Call it inside @(): a return unrolls the array, and
# StrictMode finds no Count on $null or a single string.
function Get-Explicit([string]$Path) { return @(Get-BopExplicitSids (Get-BopEntrySd $Path)) }
function Get-Svc { return Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30 }
# The service's command line, through the Service Control Manager (it reads the registry value at
# boot only).
function Set-ImagePath([string]$PathName) {
    $r = Invoke-CimMethod -InputObject (Get-Svc) -MethodName Change -Arguments @{ PathName = $PathName }
    if ($r.ReturnValue -ne 0) { Fail "Win32_Service.Change(PathName) returned $($r.ReturnValue)" }
    if ((Get-Svc).PathName -cne $PathName) { Fail "the service's command line is $((Get-Svc).PathName), not $PathName" }
}
$installArgs = @('-NoStart', '-Port', "$Port", '-HttpsPort', "$HttpsPort")
$oldBin = "`"$(Join-Path $Old 'blue-onyx-prism-service.exe')`""

# --- What a refused run must leave as it was ------------------------------------------------------
# Every entry from $Top down (never through a link): owner and DACL, attributes, size, time.
function Get-TreeLines([string]$Top) {
    if ($null -eq (Get-BopAttributes $Top)) { return @("$Top (none)") }
    $out = New-Object System.Collections.Generic.List[string]
    $stack = New-Object System.Collections.Generic.Stack[string]
    $stack.Push($Top)
    $out.Add("$Top $((Get-BopEntrySd $Top).GetSddlForm('Owner, Access'))")
    while ($stack.Count -gt 0) {
        $d = $stack.Pop()
        foreach ($e in [System.IO.Directory]::GetFileSystemEntries($d)) {
            $a = [System.IO.File]::GetAttributes($e)
            $isDir = ($a -band [System.IO.FileAttributes]::Directory) -ne 0
            $info = if ($isDir) { New-Object System.IO.DirectoryInfo($e) } else { New-Object System.IO.FileInfo($e) }
            $len = if ($isDir) { '-' } else { $info.Length }
            $out.Add("$e [$a] $len $($info.LastWriteTimeUtc.Ticks) $((Get-BopEntrySd $e).GetSddlForm('Owner, Access'))")
            if ($isDir -and -not (Test-BopLink $a)) { $stack.Push($e) }
        }
    }
    return @($out | Sort-Object)
}
# Every value of a registry key and its subkeys.
function Get-KeyLines([string]$Key) {
    if (-not (Test-Path -LiteralPath $Key)) { return @("$Key (none)") }
    $out = @()
    foreach ($k in @(Get-Item -LiteralPath $Key) + @(Get-ChildItem -LiteralPath $Key -Recurse)) {
        foreach ($n in @($k.GetValueNames() | Sort-Object)) {
            $v = $k.GetValue($n, $null, 'DoNotExpandEnvironmentNames')
            if ($v -is [array]) { $v = $v -join ',' }
            $out += "$($k.Name)\$n = $v"
        }
    }
    return $out
}
function Get-Snapshot {
    $ErrorActionPreference = 'Continue'
    $lines = @()
    foreach ($t in @($Old, $Inst, $Root, $ProbeTarget)) { $lines += Get-TreeLines $t }
    $lines += Get-KeyLines "HKLM:\SYSTEM\CurrentControlSet\Services\$Service"
    foreach ($q in @('qc', 'qsidtype', 'qfailure', 'qfailureflag', 'qprivs', 'sdshow')) {
        $lines += "sc $q`: $((& sc.exe $q $Service 2>&1 | ForEach-Object { "$_" }) -join ' | ')"
    }
    $lines += Get-KeyLines 'HKLM:\SOFTWARE\BlueOnyxPrism'
    $lines += "ServicesPipeTimeout = $((Get-ItemProperty -Path 'HKLM:\SYSTEM\CurrentControlSet\Control' -Name ServicesPipeTimeout -ErrorAction SilentlyContinue).ServicesPipeTimeout)"
    $lines += "event source: $([System.Diagnostics.EventLog]::SourceExists('BlueOnyxPrism'))"
    $lines += @(Get-NetFirewallRule -DisplayName 'Blue Onyx Prism*' -ErrorAction SilentlyContinue | ForEach-Object { "firewall: $($_.DisplayName) $($_.Enabled)" })
    return $lines
}
function Get-Changes($Before, $After) {
    $diff = @(Compare-Object -ReferenceObject @($Before) -DifferenceObject @($After) -CaseSensitive)
    return (@($diff | Select-Object -First 8 | ForEach-Object { "$($_.SideIndicator) $($_.InputObject)" }) -join ' ;; ')
}
# A refused run: an exit code other than 0, its text matching every pattern, nothing changed.
function Assert-Refused($Result, [string[]]$Patterns, $Before, [string]$What) {
    if ($Result.Code -eq 0) { Fail "$What was not refused: $($Result.Text)" }
    foreach ($p in $Patterns) {
        if ($Result.Text -notmatch $p) { Fail "$What was refused without '$p': $($Result.Text)" }
    }
    $changes = Get-Changes $Before (Get-Snapshot)
    if ($changes) { Fail "$What changed the machine: $changes" }
}

Set-Content -LiteralPath $Log -Value "archive install test $((Get-Date).ToString('o'))"
if (Get-Service -Name $Service -ErrorAction SilentlyContinue) { Fail "the service $Service is installed before the test" }
foreach ($p in @($Root, $Old, $Inst, $Stale, $ProbeTarget)) { if (Test-Path -LiteralPath $p) { Fail "$p exists before the test" } }

# --- The earlier layout ------------------------------------------------------------------------
Step 'the layout of an earlier install_service.ps1'
New-Item -ItemType Directory -Path (Join-Path $Old 'scripts') | Out-Null
foreach ($exe in @('blue-onyx-prism-service.exe', 'blue-onyx-prism.exe')) { Copy-Item -LiteralPath (Join-Path $Bin $exe) -Destination $Old }
Copy-Item -Path (Join-Path $Repo 'scripts\*.ps1') -Destination (Join-Path $Old 'scripts')
$Svc = "*$BopSvc"
Invoke-Icacls-Or-Fail @($Old, '/inheritance:r', '/grant:r', "*${BopBA}:(OI)(CI)F", "*${BopSY}:(OI)(CI)F", '*S-1-5-32-545:(OI)(CI)RX', '/Q')
Invoke-Icacls-Or-Fail @($Old, '/grant', "${Svc}:(OI)(CI)RX", "${Svc}:(WD,AD)", "*${BopCO}:(OI)(CI)(IO)M", '/Q')
foreach ($d in @('models', 'cache', 'logs', 'auth', 'tools\hf', 'training\r1', 'dataset\smoke')) {
    New-Item -ItemType Directory -Path (Join-Path $Old $d) -Force | Out-Null
}
foreach ($d in @('models', 'cache', 'logs', 'tools', 'training', 'dataset')) {
    Invoke-Icacls-Or-Fail @((Join-Path $Old $d), '/grant', "${Svc}:(OI)(CI)M", '/Q')
}
$config = @"
{
  "port": $Port,
  "https_port": $HttpsPort,
  "log_level": "info",
  "log_path": "logs",
  "cache_dir": "cache"
}
"@
[System.IO.File]::WriteAllText((Join-Path $Old $Cfg), $config, (New-Object System.Text.UTF8Encoding($false)))
Invoke-Icacls-Or-Fail @((Join-Path $Old $Cfg), '/grant', "${Svc}:M", '/Q')
Set-Content -LiteralPath (Join-Path $Old 'models\IPcam-general.onnx') -Value 'not a model'
Set-Content -LiteralPath (Join-Path $Old 'dataset\smoke\frame.labels.json') -Value 'reviewed labels'
Set-Content -LiteralPath (Join-Path $Old 'auth\users.json') -Value '{}'
New-Item -ItemType Directory -Path (Join-Path $Old 'training\r1\work') | Out-Null
Set-Content -LiteralPath (Join-Path $Old 'training\r1\work\last.pt') -Value 'a pickled checkpoint'
Set-Content -LiteralPath (Join-Path $Old 'training\r1\history.jsonl') -Value '{}'
# What the earlier service could have made beside its exe (CREATOR OWNER Modify): owned by its SID.
Set-Content -LiteralPath (Join-Path $Old 'version.dll') -Value 'not a dll'
Invoke-Icacls-Or-Fail @((Join-Path $Old 'version.dll'), '/setowner', $Svc, '/Q')
if ((Get-BopEntrySd (Join-Path $Old 'version.dll')).Owner.Value -ne $BopSvc) { Fail 'version.dll is not owned by the service SID for the test' }
New-Service -Name $Service -BinaryPathName $oldBin -StartupType Manual | Out-Null
$out = & sc.exe config $Service obj= "NT SERVICE\$Service"
if ($LASTEXITCODE -ne 0) { Fail "sc.exe config obj= failed: $out" }
$out = & sc.exe sidtype $Service unrestricted
if ($LASTEXITCODE -ne 0) { Fail "sc.exe sidtype failed: $out" }
# This release, extracted as administrator into a new folder under Program Files (its models
# folder empty, as the archive has it).
New-Item -ItemType Directory -Path (Join-Path $Inst 'scripts') | Out-Null
foreach ($exe in @('blue-onyx-prism-service.exe', 'blue-onyx-prism.exe')) { Copy-Item -LiteralPath (Join-Path $Bin $exe) -Destination $Inst }
Copy-Item -Path (Join-Path $Repo 'scripts\*.ps1') -Destination (Join-Path $Inst 'scripts')
New-Item -ItemType Directory -Path (Join-Path $Inst 'models') | Out-Null
# The target of the junction in case 5, inheriting under a protected folder: a permission written
# through the junction would show there.
New-BopProtectedFolder $ProbeTarget ("O:$BopBA" + "D:PAI(A;OICI;FA;;;$BopBA)(A;OICI;FA;;;$BopSY)")
New-Item -ItemType Directory -Path (Join-Path $ProbeTarget 'inherits') | Out-Null
Set-Content -LiteralPath (Join-Path $ProbeTarget 'inherits\theirs.txt') -Value 'x'
# A junction, a directory symbolic link and a file symbolic link in the old dataset (what the old
# service's account could have made there), all to what an administrator can read and the service
# cannot: the README's robocopy (/XJD /XJF) must copy none of them and follow none.
$oldLinks = @(
    @('j', '/J', (Join-Path $ProbeTarget 'inherits')),
    @('dlink', '/D', (Join-Path $ProbeTarget 'inherits')),
    @('flink.txt', '', (Join-Path $ProbeTarget 'inherits\theirs.txt')))
foreach ($l in $oldLinks) {
    $at = Join-Path $Old "dataset\smoke\$($l[0])"
    $out = if ($l[1]) { & cmd.exe /d /c mklink $l[1] "$at" "$($l[2])" 2>&1 } else { & cmd.exe /d /c mklink "$at" "$($l[2])" 2>&1 }
    $a = Get-BopAttributes $at
    if ($null -eq $a -or -not (Test-BopLink $a)) { Fail "the link $at was not made: $out" }
}

$found = [regex]::Escape("$Old holds $Cfg, models, dataset, auth, training: the config and data of an install made by an earlier version")
$byHand = @('This version moves nothing', 'uninstall_service\.ps1', 'says STOPPED', '/E /XJD /XJF', '/XD work', '--remove-data-folder', 'Never copy openvino, onnxruntime, tools, cache or auth', 'install_service\.ps1 -NoStart again', 'user add', 'Upgrading an archive install')

# --- 1. Never from the old folder ------------------------------------------------------------------
Step '1: the old folder is no install dir'
$before = Get-Snapshot
$r = Invoke-Script 'install_service.ps1' $installArgs $Old
Assert-Refused $r @($found) $before 'the run from the old folder'

# --- 2. The registered service's folder -------------------------------------------------------------
Step '2: an earlier layout beside the exe the service runs'
$r = Invoke-Script 'install_service.ps1' $installArgs
Assert-Refused $r (@($found) + $byHand) $before 'the run from the new folder'
# Data alone is an earlier layout too (its config moved away by hand, say).
Rename-Item -LiteralPath (Join-Path $Old $Cfg) -NewName 'config.json.kept'
$before = Get-Snapshot
$r = Invoke-Script 'install_service.ps1' $installArgs
Assert-Refused $r @([regex]::Escape("$Old holds models, dataset, auth, training:")) $before 'the run with data beside the old exe'
Rename-Item -LiteralPath (Join-Path $Old 'config.json.kept') -NewName $Cfg

# --- 3. A command line the script cannot read --------------------------------------------------------
Step '3: a service command line that cannot be read'
# Only a quoted full drive path of an .exe is read; anything else is refused with the steps. (A
# line with %...% is test-service-layout.ps1's: Win32_Service.Change hands it back expanded.)
foreach ($case in @(
        "\??\$Old\blue-onyx-prism-service.exe",
        "$Old\blue-onyx-prism-service.exe --config x",
        "`"$Old\blue-onyx-prism-service.exe")) {
    Set-ImagePath $case
    $before = Get-Snapshot
    $r = Invoke-Script 'install_service.ps1' $installArgs
    Assert-Refused $r @('its command line \(ImagePath\)', 'in double quotes', "sc\.exe delete $Service", 'Upgrading an archive install') $before "the run with the command line $case"
}
Set-ImagePath $oldBin

# --- 4. The steps by hand: the old service goes, its folder stays ------------------------------------
Step '4: the old folder''s uninstall_service.ps1 removes the old service'
$oldBefore = Get-TreeLines $Old
$r = Invoke-Script 'uninstall_service.ps1' @('-Port', "$Port", '-HttpsPort', "$HttpsPort") $Old
if ($r.Code -ne 0) { Fail "the old folder's uninstall_service.ps1 failed (exit $($r.Code)): $($r.Text)" }
if (Get-Service -Name $Service -ErrorAction SilentlyContinue) { Fail 'the old service is still installed' }
if ($r.Text -notmatch [regex]::Escape("Kept ${Old}:")) { Fail "the uninstall does not say it kept $Old`: $($r.Text)" }
if ($r.Text -notmatch '--remove-data-folder') { Fail "the uninstall does not name the link-safe delete of $Old`: $($r.Text)" }
$changes = Get-Changes $oldBefore (Get-TreeLines $Old)
if ($changes) { Fail "the uninstall changed the old folder: $changes" }

# --- 5. An install dir another account could change ---------------------------------------------------
Step '5: an inherited open entry below the install dir, and a junction in it'
# Made where every user may change what is made, then moved in: a move on one volume keeps the
# security descriptor, the inherited entry included.
New-Item -ItemType Directory -Path (Join-Path $Stale 'lib') | Out-Null
Invoke-Icacls-Or-Fail @($Stale, '/grant', '*S-1-5-11:(OI)(CI)M', '/Q')
Set-Content -LiteralPath (Join-Path $Stale 'lib\extra.dll') -Value 'not a dll'
Move-Item -LiteralPath (Join-Path $Stale 'lib') -Destination (Join-Path $Inst 'lib')
$moved = Get-BopSddl (Join-Path $Inst 'lib\extra.dll')
if ($moved -notmatch '\(A;ID;0x1301bf;;;AU\)') { Fail "the moved file does not keep the inherited entry for the test: $moved" }
$before = Get-Snapshot
$r = Invoke-Script 'install_service.ps1' $installArgs
Assert-Refused $r @('lib\\extra\.dll lets .* change it \(rights 0x1301BF, an entry it inherited\)', 'install dir') $before 'the run with an inherited open entry below the install dir'
Remove-Item -LiteralPath (Join-Path $Inst 'lib') -Recurse -Force
New-Item -ItemType Directory -Path (Join-Path $Inst 'lib') | Out-Null
& cmd.exe /d /c mklink /J "$(Join-Path $Inst 'lib\j')" "$(Join-Path $ProbeTarget 'inherits')" | Out-Null
$before = Get-Snapshot
$r = Invoke-Script 'install_service.ps1' $installArgs
Assert-Refused $r @('lib\\j is a junction, symbolic link or other reparse point', 'install dir') $before 'the run with a junction in the install dir'
& cmd.exe /d /c rmdir "$(Join-Path $Inst 'lib\j')" | Out-Null
Remove-Item -LiteralPath (Join-Path $Inst 'lib') -Force

# --- 6. A fresh install ---------------------------------------------------------------------------
Step '6: a fresh install'
# A rule of an earlier install, for any program: the install must bind it to the service's exe.
New-NetFirewallRule -DisplayName "Blue Onyx Prism ($Port)" -Direction Inbound -Protocol TCP -LocalPort $Port -RemoteAddress LocalSubnet -Profile Domain,Private -Action Allow | Out-Null
$oldBefore = Get-TreeLines $Old
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -ne 0) { Fail "the install failed (exit $($r.Code)): $($r.Text)" }
if ($r.Text -match 'WARNING') { Fail "the install warned: $($r.Text)" }
$problem = Get-BopFirewallProblem $Port $HttpsPort (Join-Path $Inst 'blue-onyx-prism-service.exe')
if ($problem) { Fail "after the install $problem" }
if ((Get-BopEntrySd $Root).Owner.Value -ne $BopBA) { Fail "the data root is owned by $((Get-BopEntrySd $Root).Owner.Value), not Administrators" }
if (-not (Test-BopSddlExact -Sddl (Get-BopSddl $Root) -Dacl (Get-BopRootDacl $BopSvc -UsersReadFiles))) { Fail "the data root's DACL is not the MSI's: $(Get-BopSddl $Root)" }
if (-not (Test-BopSddlExact -Sddl (Get-BopSddl (Join-Path $Root 'auth')) -Dacl (Get-BopAuthDacl $BopSvc))) { Fail "auth's DACL is not exact: $(Get-BopSddl (Join-Path $Root 'auth'))" }
if (-not (Test-BopSddlExact -Sddl (Get-BopSddl $Inst) -Dacl $BopInstallDacl)) { Fail "the install dir's DACL is not exact: $(Get-BopSddl $Inst)" }
foreach ($e in [System.IO.Directory]::EnumerateFileSystemEntries($Inst, '*', [System.IO.SearchOption]::AllDirectories)) {
    $x = @(Get-Explicit $e)
    if ($x.Count -gt 0) { Fail "$e in the install dir keeps entries of its own ($($x -join ', ')): $(Get-BopSddl $e)" }
}
$changes = Get-Changes $oldBefore (Get-TreeLines $Old)
if ($changes) { Fail "the install changed the old folder: $changes" }
$s = Get-Svc
$want = "`"$(Join-Path $Inst 'blue-onyx-prism-service.exe')`" --config `"$(Join-Path $Root $Cfg)`""
if ($s.PathName -ne $want) { Fail "the service runs $($s.PathName), not $want" }
# -NoStart leaves it disabled: it must not start (a reboot) while the old folder is copied.
if ($s.StartMode -ne 'Disabled') { Fail "after -NoStart the service starts $($s.StartMode), not Disabled" }
if ($r.Text -notmatch 'left disabled \(-NoStart\)') { Fail "the -NoStart run does not say the service stays disabled: $($r.Text)" }
if (Test-Path -LiteralPath (Join-Path $Inst $Cfg)) { Fail 'the install wrote a config in the install dir' }
# What robocopy does with each kind of link, recorded for the README's switches: /XJ alone and
# /XJD /XJF, into folders of their own.
$probe = Join-Path $env:TEMP 'bop-robocopy-probe'
foreach ($sw in @(@('/XJ'), @('/XJD', '/XJF'))) {
    $name = ($sw -join '').Replace('/', '')
    $dst = Join-Path $probe $name
    $null = & robocopy.exe (Join-Path $Old 'dataset\smoke') $dst /E @sw /NP /NFL /NDL 2>&1
    $code = $LASTEXITCODE
    $seen = @(foreach ($l in $oldLinks) {
        $a = Get-BopAttributes (Join-Path $dst $l[0])
        $what = if ($null -eq $a) { 'skipped' } elseif (Test-BopLink $a) { 'copied as a link' } else { 'followed (its target copied)' }
        "$($l[0]) $what"
    })
    Write-Host "::notice::robocopy /E $($sw -join ' ') (exit $code): j (junction), dlink (directory symbolic link), flink.txt (file symbolic link): $($seen -join '; ')"
}
# Deleted without following anything it may hold.
$null = & (Join-Path $Inst 'blue-onyx-prism-service.exe') --remove-data-folder $probe
if (Test-Path -LiteralPath $probe) { Fail "$probe was not deleted" }
# README's step 3, after sc.exe query says STOPPED: robocopy /E /XJD /XJF as administrator
# (training without its work folders): what is copied inherits the data root's DACL, no link is
# copied or followed, no checkpoint comes along.
$q = & sc.exe query $Service
if (($q -join ' ') -notmatch 'STATE\s*:\s*1\s+STOPPED') { Fail "sc.exe query does not say STOPPED: $q" }
foreach ($c in @(@('dataset', @()), @('models', @()), @('training', @('/XD', 'work')))) {
    $n, $extra = $c
    $out = & robocopy.exe (Join-Path $Old $n) (Join-Path $Root $n) /E /XJD /XJF /NP /NFL /NDL @extra 2>&1
    if ($LASTEXITCODE -ge 8) { Fail "robocopy of $n failed (exit $LASTEXITCODE): $out" }
}
foreach ($l in $oldLinks) {
    if ($null -ne (Get-BopAttributes (Join-Path $Root "dataset\smoke\$($l[0])"))) { Fail "robocopy /XJD /XJF copied the link dataset\smoke\$($l[0])" }
}
$theirs = @([System.IO.Directory]::EnumerateFiles((Join-Path $Root 'dataset'), 'theirs.txt', [System.IO.SearchOption]::AllDirectories))
if ($theirs.Count -gt 0) { Fail "robocopy followed a link: $($theirs -join ', ')" }
foreach ($n in @('dataset', 'dataset\smoke', 'dataset\smoke\frame.labels.json', 'models\IPcam-general.onnx', 'training\r1\history.jsonl')) {
    $x = @(Get-Explicit (Join-Path $Root $n))
    if ($x.Count -gt 0) { Fail "$n copied into the data root has entries of its own ($($x -join ', ')): $(Get-BopSddl (Join-Path $Root $n))" }
}
if (Test-Path -LiteralPath (Join-Path $Root 'training\r1\work')) { Fail 'robocopy /XD work copied a run''s work folder' }
# The test's models file is no model: the service is to start on the one it downloads.
Remove-Item -LiteralPath (Join-Path $Root 'models\IPcam-general.onnx')
# The config copied as it was, then the second run (step 4 of docs/guides/install.md "Upgrading an archive install") checks what it names: no
# download_dir (the service would keep its data in the install dir), then a relative cache_dir and
# log_path (the old folder's, now the install dir's), and then no cache_dir (the service's default
# is beside its exe), are refused; with both in the data root it passes.
Copy-Item -LiteralPath (Join-Path $Old $Cfg) -Destination (Join-Path $Root $Cfg)
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -eq 0 -or $r.Text -notmatch 'names no download_dir') { Fail "the copied config without download_dir was not refused (exit $($r.Code)): $($r.Text)" }
$c = Get-Content -LiteralPath (Join-Path $Root $Cfg) -Raw | ConvertFrom-Json
$c | Add-Member -NotePropertyName download_dir -NotePropertyValue $Root
[System.IO.File]::WriteAllText((Join-Path $Root $Cfg), ($c | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -eq 0 -or $r.Text -notmatch 'cache_dir .* is in the install dir') { Fail "the copied config's relative cache_dir was not refused (exit $($r.Code)): $($r.Text)" }
$c.PSObject.Properties.Remove('cache_dir')
[System.IO.File]::WriteAllText((Join-Path $Root $Cfg), ($c | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -eq 0 -or $r.Text -notmatch 'names no cache_dir') { Fail "the copied config without cache_dir was not refused (exit $($r.Code)): $($r.Text)" }
$c | Add-Member -NotePropertyName cache_dir -NotePropertyValue (Join-Path $Root 'cache')
$c.log_path = Join-Path $Root 'logs'
[System.IO.File]::WriteAllText((Join-Path $Root $Cfg), ($c | ConvertTo-Json), (New-Object System.Text.UTF8Encoding($false)))
# A link a copy made some other way brought in (here a directory symbolic link) is refused by
# that run's walk of the data root.
$planted = Join-Path $Root 'dataset\smoke\planted'
$out = & cmd.exe /d /c mklink /D "$planted" "$(Join-Path $ProbeTarget 'inherits')" 2>&1
if (-not (Test-BopLink (Get-BopAttributes $planted))) { Fail "the planted link was not made: $out" }
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -eq 0 -or $r.Text -notmatch 'holds a junction, symbolic link or other reparse point:' -or $r.Text -notmatch [regex]::Escape($planted)) { Fail "a symbolic link in the copied dataset was not refused (exit $($r.Code)): $($r.Text)" }
& cmd.exe /d /c rmdir "$planted" | Out-Null
if (-not (Test-Path -LiteralPath (Join-Path $ProbeTarget 'inherits\theirs.txt'))) { Fail 'removing the planted link removed its target' }
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -ne 0) { Fail "the run with the reviewed config failed (exit $($r.Code)): $($r.Text)" }
if ($r.Text -match 'WARNING') { Fail "the run with the reviewed config warned: $($r.Text)" }
if ((Get-Svc).StartMode -ne 'Disabled') { Fail "after the second -NoStart run the service starts $((Get-Svc).StartMode), not Disabled" }
$x = @(Get-Explicit (Join-Path $Root $Cfg))
if ($x.Count -gt 0) { Fail "the copied config has entries of its own ($($x -join ', '))" }
# Step 5 of docs/guides/install.md "Upgrading an archive install", before the service first starts: the old folder goes through the new program's
# link-safe delete; its links are deleted as links, their targets stay.
& (Join-Path $Inst 'blue-onyx-prism-service.exe') --remove-data-folder $Old | ForEach-Object { Write-Host $_ }
if (Test-Path -LiteralPath $Old) { Fail "$Old was not deleted" }
if (-not (Test-Path -LiteralPath (Join-Path $ProbeTarget 'inherits\theirs.txt'))) { Fail 'deleting the old folder deleted what its links pointed to' }

# --- 7. The service --------------------------------------------------------------------------------
Step '7: a run without -NoStart starts the service from the data root; a second run leaves its config alone'
$r = Invoke-Script 'install_service.ps1' @('-Port', "$Port", '-HttpsPort', "$HttpsPort")
if ($r.Code -ne 0) { Fail "the run without -NoStart failed (exit $($r.Code)): $($r.Text)" }
if ((Get-Svc).StartMode -ne 'Auto') { Fail "after the run without -NoStart the service starts $((Get-Svc).StartMode), not Auto" }
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Service $Service).Status -ne 'Running' -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
if ((Get-Service $Service).Status -ne 'Running') { Fail "the service is $((Get-Service $Service).Status), expected Running within 60 s" }
$code = 0
$deadline = (Get-Date).AddSeconds(120)
while ((Get-Date) -lt $deadline) {
    try { $code = [int](Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/status" -UseBasicParsing -TimeoutSec 5).StatusCode } catch { $code = if ($_.Exception.Response) { [int]$_.Exception.Response.StatusCode } else { 0 } }
    if ($code -eq 200 -or $code -eq 503) { break }
    Start-Sleep -Seconds 2
}
if ($code -ne 200 -and $code -ne 503) { Fail "/v1/status did not answer within 120 s (last: $code)" }
$proc = Get-CimInstance Win32_Process -Filter "ProcessId = $((Get-Svc).ProcessId)" -OperationTimeoutSec 30
$owner = (Invoke-CimMethod -InputObject $proc -MethodName GetOwnerSid).Sid
if ($owner -ne $BopSvc) { Fail "the service's token user is $owner, not its virtual account $BopSvc" }
$w = Stop-ServiceAndWait $Service 'archive install stop'
Write-Host "::notice::$($w.Text)"
if (-not $w.Ended) { Fail $w.Text }
if (-not (Test-Path -LiteralPath (Join-Path $Root $Cfg))) { Fail "the service wrote no config in $Root" }
$c = Get-Content -LiteralPath (Join-Path $Root $Cfg) -Raw | ConvertFrom-Json
if (-not $c.download_dir -or -not (Test-BopSamePath ([string]$c.download_dir) $Root)) { Fail "the service's config names download_dir $($c.download_dir), not $Root" }
if (Test-Path -LiteralPath (Join-Path $Inst $Cfg)) { Fail 'the service made a config in the install dir' }
$cfgBefore = Get-Content -LiteralPath (Join-Path $Root $Cfg) -Raw
$r = Invoke-Script 'install_service.ps1' $installArgs
if ($r.Code -ne 0) { Fail "the second run failed (exit $($r.Code)): $($r.Text)" }
if ($r.Text -match 'WARNING') { Fail "the second run warned: $($r.Text)" }
if ((Get-Content -LiteralPath (Join-Path $Root $Cfg) -Raw) -cne $cfgBefore) { Fail 'the second run changed the config' }

# --- 8. Uninstall --------------------------------------------------------------------------------
Step '8: uninstall keeps the data root'
$r = Invoke-Script 'uninstall_service.ps1' @('-Port', "$Port", '-HttpsPort', "$HttpsPort")
if ($r.Code -ne 0) { Fail "uninstall_service.ps1 failed (exit $($r.Code)): $($r.Text)" }
if (Get-Service -Name $Service -ErrorAction SilentlyContinue) { Fail 'the service is still installed' }
if (@(Get-NetFirewallRule -DisplayName 'Blue Onyx Prism*' -ErrorAction SilentlyContinue).Count -gt 0) { Fail 'the uninstall left a firewall rule' }
if (-not (Test-Path -LiteralPath (Join-Path $Root 'dataset\smoke\frame.labels.json'))) { Fail 'the uninstall did not keep the data root' }
if ($r.Text -notmatch '--remove-data-folder') { Fail "the uninstall does not say how to delete the data root: $($r.Text)" }
$exe = Join-Path $Inst 'blue-onyx-prism-service.exe'
& $exe --remove-data-folder $Root | ForEach-Object { Write-Host $_ }
if (Test-Path -LiteralPath $Root) { Fail "$Root was not deleted" }
Remove-Item -LiteralPath $Inst -Recurse -Force
Remove-Item -LiteralPath $Stale -Recurse -Force
Remove-Item -LiteralPath $ProbeTarget -Recurse -Force
Step 'done'
Write-Host 'archive install: all ok'
exit 0
