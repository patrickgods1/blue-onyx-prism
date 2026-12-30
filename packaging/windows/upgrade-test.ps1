#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Upgrade test for the MSI (CI only; modifies the machine). Installs the published OldMsi, seeds
    what a user has (a config edit, allow_remote_admin: true, a reviewed label file and its frame,
<<<<<<< HEAD
    a training runs.json) and upgrades to NewMsi. With 0.2.0 or earlier installed (its data
=======
    a training runs.json) and upgrades to NewMsi, of a higher version or of the same one (main
    between releases). With 0.2.0 or earlier installed (its data
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
    folder inherits ProgramData's permissions, writable by every local account) the upgrade must
    stop at the MSI's launch condition, before any change: exit 1603, the message in the log, no
    InstallInitialize, the old service's process untouched, the data unchanged; the same with the
    folder set aside and a file in its place. The README's manual step ("Upgrading from 0.2.0 or
    earlier": stop the service, rename the folder to BlueOnyxPrism.old, install, type the config
    edit in again instead of copying the config, copy the dataset back with robocopy /XJ, past a
    junction planted in it, start the service) then makes it succeed. Either way it checks: the service
    runs the new exe, the web UI answers over HTTPS in setup mode and the plain port sends browsers
    there, it answers a detection, the config edit and the seeded files that came along are
    unchanged, and the Visual C++ runtime the new MSI ships is in the program folder. An upgrade
    from a later version (no manual step) also checks that the retired allow_remote_admin is no
<<<<<<< HEAD
    reason to refuse the config and that the API token was rotated once for it. Then an
    uninstall with REMOVEDATA=1. Over 0.2.0 or earlier, two more cases follow: the old version in a
    program folder of its own (its setup let you choose one) stops the upgrade at the other launch
    condition, even with its data folder set aside; and with -ThisMsi (this build, numbered like
    the old release, NewMsi being a stand-in above it), an install of this build upgrades to NewMsi
=======
    reason to refuse the config and that the API token was rotated once for it (by OldMsi's own
    service when that version has the rotation already). Then an
    uninstall with REMOVEDATA=1. Over 0.2.0 or earlier, two more cases follow: the old version in a
    program folder of its own (its setup let you choose one) stops the upgrade at the other launch
    condition, even with its data folder set aside. With -ThisMsi (this build, numbered 0.2.0 or
    earlier, NewMsi being a stand-in above it), an install of this build upgrades to NewMsi
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
    although its version is not above 0.2.0: the DataFolderRule marker. Called by
    packaging/upgrade-test.sh.
.PARAMETER OldMsi
    The published MSI to upgrade from.
.PARAMETER NewMsi
<<<<<<< HEAD
    The MSI to upgrade to (a higher version: an MSI of the same version is no upgrade).
.PARAMETER ThisMsi
    This build's own MSI when NewMsi is a stand-in of a higher version built from the same
    binaries (this build's version is not above the old release's); empty otherwise.
=======
    The MSI to upgrade to: a higher version than OldMsi's, or the same one (main.wxs,
    AllowSameVersionUpgrades). A lower one is refused as a downgrade.
.PARAMETER ThisMsi
    This build's own MSI when its version is 0.2.0 or earlier and NewMsi is a stand-in of a higher
    version built from the same binaries (this build is older than the old release); empty
    otherwise.
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
.PARAMETER NewServiceExe
    The blue-onyx-prism-service.exe NewMsi was built from (to check the upgrade replaced it).
.PARAMETER RepoRoot
    Repository root (test image and runs.json fixture under tests/data).
.PARAMETER LogDir
    Folder for the msiexec logs (default: the current folder).
#>
param(
    [Parameter(Mandatory)][string]$OldMsi,
    [Parameter(Mandatory)][string]$NewMsi,
    [Parameter(Mandatory)][string]$NewServiceExe,
    [string]$ThisMsi = '',
    [string]$RepoRoot = (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)),
    [int]$Port = 32168,
    # The new MSI's HTTPS port (its default).
    [int]$HttpsPort = 32169,
    # Where the msiexec logs go (the workflow uploads dist/*.log).
    [string]$LogDir = (Get-Location).Path
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"
# Invoke-Bounded, Show-Diagnostics: msiexec runs with a time limit (smoke-test.ps1 does the same).
# Enter-BopJob: a process this test started ends with it.
. (Join-Path $PSScriptRoot "bounded.ps1")
Enter-BopJob

$OldMsi = (Resolve-Path $OldMsi).Path
$NewMsi = (Resolve-Path $NewMsi).Path
$NewServiceExe = (Resolve-Path $NewServiceExe).Path
$Service = "BlueOnyxPrismService"
$ProgDir = Join-Path ${env:ProgramFiles} "Blue Onyx Prism"
$DataDir = Join-Path $env:ProgramData "BlueOnyxPrism"
$Config = Join-Path $DataDir "blue_onyx_prism_config_service.json"
$Labels = Join-Path $DataDir "dataset\upgrade-test\frame.labels.json"
$Frame = Join-Path $DataDir "dataset\upgrade-test\frame.jpg"
$Runs = Join-Path $DataDir "training\runs.json"
$Image = Join-Path $RepoRoot "tests\data\dog_bike_car.jpg"
$RunsFixture = Join-Path $RepoRoot "tests\data\runs-v0-with-history.json"
$TimeoutEdit = 23 # request_timeout_secs: not the default (15), so a reset to defaults shows
$Url = "http://127.0.0.1:$Port"
$Logs = @()

function Fail([string]$Message) {
    Write-Host "UPGRADE TEST FAILED: $Message"
    foreach ($l in $Logs) {
        if (Test-Path $l) {
            Write-Host "---- tail of $l ----"
            Get-Content $l -Tail 60 -ErrorAction SilentlyContinue | ForEach-Object { Write-Host $_ }
        }
    }
    Show-Diagnostics -Service $Service -Ports @($Port, $HttpsPort) -DataDir $DataDir
    exit 1
}

# msiexec, at most $MsiexecSeconds (a normal run takes seconds): a hang gets the diagnostics, is
# killed, and fails the test naming it.
$MsiexecSeconds = 300
function Invoke-Msiexec([string]$What, [string[]]$MsiArgs, [string]$Log) {
    $r = Invoke-Bounded -What "msiexec $What" -File "msiexec.exe" -Arguments $MsiArgs -Seconds $MsiexecSeconds -Logs @($Log)
    if ($r.TimedOut) { Fail "msiexec $What did not finish within $MsiexecSeconds s (killed; the machine's state is above)" }
    $code = [int]$r.ExitCode
    if ($code -ne 0 -and $code -ne 3010) { Fail "msiexec $What exited with $code $(Get-MsiexecMeaning $code)" }
}

function Get-HttpCode($err) {
    $r = $err.Exception.PSObject.Properties["Response"]
    if ($r -and $r.Value) { return [int]$r.Value.StatusCode }
    return 0
}

function Wait-Ready([string]$When) {
    $deadline = (Get-Date).AddMinutes(8)
    $code = 0
    while ((Get-Date) -lt $deadline) {
        try {
            $code = [int](Invoke-WebRequest -Uri "$Url/v1/status" -UseBasicParsing -TimeoutSec 5).StatusCode
        } catch {
            $code = Get-HttpCode $_
        }
        if ($code -eq 200) { Write-Host "/v1/status 200 ($When)"; return }
        Start-Sleep -Seconds 2
    }
    Fail "/v1/status not ready (200) within 8 min $When (last: $code)"
}

function Install-Msi([string]$Msi, [string]$Log, [string[]]$Extra = @()) {
    $script:Logs += $Log
    Write-Host "Installing $Msi $($Extra -join ' ') ..."
    Invoke-Msiexec "/i $Msi" (@("/i", $Msi, "/qn", "/norestart", "/l*v", $Log, "PORT=$Port") + $Extra) $Log
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running" -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
    if ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running") { Fail "service not Running within 60 s after installing $Msi" }
}

function Get-ServicePid { return (Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30).ProcessId }

# Stop-Service, then at most 60 s for the service's process to end (the next install would
# otherwise replace files under it); a notice says when it ended.
function Stop-TheService([string]$When) {
    $end = Stop-ServiceAndWait $Service "Stop-Service ($When)"
    if (-not $end.Ended) { Fail $end.Text }
    Write-Host "::notice::$($end.Text)"
}

# msiexec /x of $Msi, then the same wait. -Ours: an MSI of this build's sources, whose uninstall
# waits for the process itself (BopWaitServiceExitOnRemove): its line must be in the log.
function Uninstall-Msi([string]$Msi, [string]$Log, [string[]]$Extra = @(), [switch]$Ours) {
    $script:Logs += $Log
    $proc = Get-ServiceProcess $Service
    Invoke-Msiexec "/x $Msi" (@("/x", $Msi, "/qn", "/norestart", "/l*v", $Log) + $Extra) $Log
    $end = Wait-ServiceProcessEnd $proc "msiexec /x $(Split-Path -Leaf $Msi)" (Get-Date)
    if (-not $end.Ended) { Fail $end.Text }
    $said = ""
    if ($Ours) {
        # The MSI's own wait: its line, and that it waited for the process seen before /x.
        $wait = Get-BopUninstallWait $Log $end
        if ($wait.Problem) { Fail "$(Split-Path -Leaf $Log): $($wait.Problem)" }
        $said = "$($wait.Line); "
    }
<<<<<<< HEAD
=======
    if ($Ours) {
        $left = @(Get-NetFirewallRule -DisplayName "Blue Onyx Prism*" -ErrorAction SilentlyContinue | ForEach-Object { $_.DisplayName })
        if ($left.Count -gt 0) { Fail "firewall rules still present after the uninstall ($(Split-Path -Leaf $Log)): $($left -join ', ')" }
    }
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
    Write-Host "::notice::$(Split-Path -Leaf $Log): $said$($end.Text)"
}

function Get-TimeoutValue {
    $m = [regex]::Match((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*(\d+)')
    if ($m.Success) { return [int]$m.Groups[1].Value }
    return $null
}

function Get-Sha([string]$Path) { return (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash }

function Get-Products {
    return @(Get-ItemProperty "HKLM:\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*", "HKLM:\SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\*" -ErrorAction SilentlyContinue |
        Where-Object { $_.PSObject.Properties["DisplayName"] -and $_.DisplayName -like "Blue Onyx Prism*" })
}

# The start of both launch-condition messages for an installed version without the data-folder
# rule (main.wxs): $Stopped + ", and <data folder> exists" or + " in <its program folder>".
$Stopped = "Blue Onyx Prism setup stopped: version 0.2.0 or earlier (or a development build from before this rule) is installed"

# msiexec /i $NewMsi must stop at a launch condition (exit 1603) with $Expect in its log, before
# the transaction (InstallInitialize, the old version's removal, the stop) began, leaving only the
# old version installed.
function Assert-Refused([string]$What, [string]$Log, [string]$Expect) {
    Write-Host "== $What"
    $script:Logs += $Log
    $r = Invoke-Bounded -What "msiexec /i $NewMsi ($What)" -File "msiexec.exe" -Arguments @("/i", $NewMsi, "/qn", "/norestart", "/l*v", $Log, "PORT=$Port") -Seconds $MsiexecSeconds -Logs @($Log)
    if ($r.TimedOut) { Fail "msiexec /i $NewMsi ($What) did not finish within $MsiexecSeconds s (killed)" }
    if ([int]$r.ExitCode -ne 1603) { Fail "msiexec /i $NewMsi ($What) exited with $($r.ExitCode) $(Get-MsiexecMeaning ([int]$r.ExitCode)), expected 1603 (refused)" }
    $hit = @(Select-String -LiteralPath $Log -SimpleMatch $Expect)
    if ($hit.Count -eq 0) { Fail "the log of the refused upgrade ($What) has no '$Expect' (the launch condition)" }
    Write-Host "Refused (1603): $($hit[0].Line.Trim())"
    $started = @(Select-String -LiteralPath $Log -Pattern 'Action start [\d:]+: (InstallInitialize|RemoveExistingProducts|StopServices)\.')
    if ($started.Count -gt 0) { Fail "the refused upgrade ($What) got to $($started[0].Line.Trim()): it must stop before any change" }
    foreach ($m in @(Select-String -LiteralPath $Log -Pattern 'PROPERTY CHANGE: Adding (BOP_OLD_RELEASE|BOP_OLD_DATADIR|BOP_OLD_DATAFILE|BOP_OLD_PROGRAM|BOP_RULE_MARKER|BOP_DEFAULT_INSTALLFOLDER) property' | Select-Object -First 12)) {
        Write-Host "  $($m.Line.Trim())"
    }
    $products = @(Get-Products)
    if ($products.Count -ne 1 -or $products[0].DisplayVersion -ne $oldVersion) {
        Fail "after the refused upgrade ($What) the installed products are '$(($products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')', expected only the old $oldVersion"
    }
}

# README "Upgrading from 0.2.0 or earlier": the dataset back with robocopy, which skips junctions
# and links (/XJ) and copies no permissions (/COPY:DAT). A junction planted in the old dataset (any
# account could, there) must not bring its target along.
function Copy-Dataset([string]$From, [string]$To) {
    $planted = Join-Path ([System.IO.Path]::GetTempPath()) "bop-planted-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
    New-Item -ItemType Directory -Path $planted | Out-Null
    Set-Content -LiteralPath (Join-Path $planted "secret.txt") -Value "not for the dataset"
    & cmd.exe /d /c mklink /J "$(Join-Path $From 'planted')" "$planted" | Out-Null
    if (-not (Test-Path -LiteralPath (Join-Path $From 'planted\secret.txt'))) { Fail "could not plant a junction in $From" }
    $r = Invoke-Bounded -What "robocopy (README)" -File "robocopy.exe" -Arguments @($From, $To, "/E", "/XJ", "/COPY:DAT") -Seconds 120 -Capture
    if ($r.TimedOut -or $r.ExitCode -ge 8) { Fail "robocopy of the dataset failed (exit $($r.ExitCode)): $($r.Output + $r.Errors)" }
    if (Test-Path -LiteralPath (Join-Path $To "planted")) { Fail "robocopy brought the planted junction (or its target) into $To" }
    & cmd.exe /d /c rmdir "$(Join-Path $From 'planted')"
    Remove-Item -LiteralPath $planted -Recurse -Force
    Write-Host "Dataset copied with robocopy /XJ; the planted junction stayed behind."
}

$here = $LogDir
Install-Msi $OldMsi (Join-Path $here "msi-upgrade-old.log")
Write-Host "Installed: $((Get-Products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')"
Wait-Ready "on the old version"

Write-Host "== seed a user's data (the service stopped)"
Stop-TheService "the old version, to seed its data"
if ($null -eq (Get-TimeoutValue)) { Fail "$Config has no request_timeout_secs to edit (the old service writes every key on its first start)" }
$text = [regex]::Replace((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*\d+', "`"request_timeout_secs`": $TimeoutEdit")
# Remote admin on, as many 0.2 installs have it: the new version retires the key (read, warned,
# never written) and must still start.
if ($text -match '"allow_remote_admin":\s*(true|false)') {
    $text = [regex]::Replace($text, '"allow_remote_admin":\s*(true|false)', '"allow_remote_admin": true')
} else {
    $text = [regex]::Replace($text, '^\s*\{', '{ "allow_remote_admin": true,')
}
if ($text -notmatch '"allow_remote_admin":\s*true') { Fail "could not set allow_remote_admin in $Config" }
[System.IO.File]::WriteAllText($Config, $text)
New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Labels), (Split-Path -Parent $Runs) | Out-Null
Copy-Item -LiteralPath $Image -Destination $Frame
Copy-Item -LiteralPath $RunsFixture -Destination $Runs
Set-Content -LiteralPath $Labels -Value '{"version":1,"status":"reviewed","boxes":[{"label":"vehicle","bbox":[10,20,110,220],"state":"accepted"}],"note":"upgrade test"}'
Start-Service $Service
Wait-Ready "on the old version, with the seeded data"
if ((Get-TimeoutValue) -ne $TimeoutEdit) { Fail "the old version dropped the config edit before the upgrade (request_timeout_secs is '$(Get-TimeoutValue)')" }
$before = @{}
foreach ($f in $Labels, $Frame, $Runs) {
    if (-not (Test-Path -LiteralPath $f)) { Fail "the old version removed the seeded $f before the upgrade" }
    $before[$f] = Get-Sha $f
}
$oldPid = Get-ServicePid
$oldVersion = @(Get-Products)[0].DisplayVersion

# 0.2.0 or earlier (main.wxs: the Upgrade row BOP_OLD_RELEASE and its launch condition).
$refused = [version]$oldVersion -le [version]"0.2.0"
if ($refused) {
    # Stopped at LaunchConditions: the transaction (InstallInitialize, the old version's removal)
    # never started, so nothing was rolled back.
    Assert-Refused "upgrade to $NewMsi over $oldVersion and its data folder: refused before any change" (Join-Path $here "msi-upgrade-refused.log") "$Stopped, and "
    if ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running") { Fail "the old version's service is not Running after the refused upgrade" }
    if ((Get-ServicePid) -ne $oldPid) { Fail "the old version's service process changed ($oldPid -> $(Get-ServicePid)): the refused upgrade stopped it" }
    Wait-Ready "on the old version after the refused upgrade"
    if ((Get-TimeoutValue) -ne $TimeoutEdit) { Fail "the refused upgrade changed the config (request_timeout_secs is '$(Get-TimeoutValue)')" }
    foreach ($f in $Labels, $Frame, $Runs) {
        if (-not (Test-Path -LiteralPath $f) -or (Get-Sha $f) -ne $before[$f]) { Fail "the refused upgrade changed or removed $f" }
    }
    Write-Host "The old version $oldVersion is still installed and serving; the data is unchanged."

    Write-Host "== the README's manual step"
    Stop-TheService "the old version, for the manual step"
    $old = "$DataDir.old"
    Rename-Item -LiteralPath $DataDir -NewName (Split-Path -Leaf $old)
    # A file in the folder's place (any local account can make one in ProgramData): stopped too.
    Set-Content -LiteralPath $DataDir -Value "planted"
    Assert-Refused "upgrade with a file where the data folder was: refused before any change" (Join-Path $here "msi-upgrade-refused-file.log") "$Stopped, and "
    Remove-Item -LiteralPath $DataDir -Force
    Install-Msi $NewMsi (Join-Path $here "msi-upgrade-new.log")
    Stop-TheService "the new version, to copy the dataset back"
    # Not the old config: the setting is typed into the new one, and only the dataset is copied.
    if ($null -eq (Get-TimeoutValue)) { Fail "the new $Config has no request_timeout_secs to set" }
    [System.IO.File]::WriteAllText($Config, [regex]::Replace((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*\d+', "`"request_timeout_secs`": $TimeoutEdit"))
    Copy-Dataset (Join-Path $old "dataset") (Join-Path $DataDir "dataset")
    Start-Service $Service
    & cmd.exe /d /c rd /s /q "$old"
} else {
    Write-Host "== upgrade to $NewMsi"
    Install-Msi $NewMsi (Join-Path $here "msi-upgrade-new.log")
}
$products = @(Get-Products)
Write-Host "Installed: $(($products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')"
if ($products.Count -ne 1) { Fail "$($products.Count) Blue Onyx Prism products installed after the upgrade, expected 1 (the old one was not removed)" }
$exe = Join-Path $ProgDir "blue-onyx-prism-service.exe"
if ((Get-Sha $exe) -ne (Get-Sha $NewServiceExe)) { Fail "$exe is not the new service exe $NewServiceExe" }
<<<<<<< HEAD
=======
# Given PORT only; HTTPS_PORT is the remembered or the default one. 0.2.0's rule, for any program,
# is gone or now the service's.
$problem = Get-BopFirewallProblem $Port $HttpsPort $exe
if ($problem) { Fail "after the upgrade $problem" }
Write-Host "Firewall rules: TCP $Port and $HttpsPort, for $exe only."
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
foreach ($name in "vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll") {
    if (-not (Test-Path (Join-Path $ProgDir $name))) { Fail "$name missing from $ProgDir after the upgrade" }
}
Wait-Ready "after the upgrade"
$newPid = Get-ServicePid
if ($newPid -eq $oldPid) { Fail "the service process is still ${oldPid}: the upgrade did not restart it" }
Start-Sleep -Seconds 5
if ((Get-ServicePid) -ne $newPid) { Fail "the service process changed again after the upgrade ($newPid -> $(Get-ServicePid)): it was restarted" }
Write-Host "Service up on the new exe (pid $oldPid -> $newPid)."

Write-Host "== the retired allow_remote_admin, the API token and the web UI"
# No account exists, so the service is in setup mode (setup code made). Carried over by an upgrade
# (not by the manual step, which leaves the old config behind): the token the old version may have
<<<<<<< HEAD
# sent over plain HTTP was rotated once (marker), into the protected auth folder.
=======
# sent over plain HTTP was rotated once (marker), into the protected auth folder. An old version
# after 0.2.0 did that itself when it started with the seeded key, and the files stay.
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
$AuthDir = Join-Path $DataDir "auth"
$expected = if ($refused) { @("setup-code") } else { @(".token-rotated-v1", "admin-token", "setup-code") }
foreach ($name in $expected) {
    if (-not (Test-Path -LiteralPath (Join-Path $AuthDir $name))) { Fail "$AuthDir\$name missing after the upgrade (allow_remote_admin token rotation / setup mode)" }
}
$tls = "https://127.0.0.1:$HttpsPort"
$code = ""
$deadline = (Get-Date).AddSeconds(60)
while ((Get-Date) -lt $deadline) {
    # The service's own self-signed certificate: no certificate check (-k).
    $code = "$(& curl.exe -sk -L --max-redirs 3 --max-time 20 -H "Accept: text/html" -o NUL -w "%{http_code}" "$tls/login")"
    if ($code -eq "200") { break }
    Start-Sleep -Seconds 2
}
if ($code -ne "200") { Fail "$tls/login answered '$code' after the upgrade, expected 200 (the setup page)" }
$redirect = "$(& curl.exe -s --max-time 20 -H "Accept: text/html" -o NUL -w "%{http_code} %{redirect_url}" "$Url/config")"
if ($redirect -ne "308 $tls/config") { Fail "$Url/config answered '$redirect', expected '308 $tls/config'" }
Write-Host "Token rotated once; $tls/login 200; $Url/config -> $redirect."

Write-Host "== a detection"
$out = & curl.exe -s --max-time 60 -F "image=@$Image" -F "min_confidence=0.2" "$Url/v1/vision/detection"
Write-Host "detection: $out"
if ("$out" -notmatch '"success":true') { Fail "the detection did not succeed" }
if ("$out" -notmatch '"label":"vehicle"') { Fail "the detection found no vehicle on the test image" }

Write-Host "== the user's data"
if ((Get-TimeoutValue) -ne $TimeoutEdit) { Fail "the config edit is gone: request_timeout_secs is '$(Get-TimeoutValue)', was $TimeoutEdit" }
# The manual step brings back the dataset only (README: not training, whose runs hold models).
$kept = if ($refused) { @($Labels, $Frame) } else { @($Labels, $Frame, $Runs) }
foreach ($f in $kept) {
    if (-not (Test-Path -LiteralPath $f)) { Fail "$f is gone after the upgrade" }
    if ((Get-Sha $f) -ne $before[$f]) { Fail "$f changed over the upgrade" }
}
$aside = @(Get-ChildItem -LiteralPath (Split-Path -Parent $Runs) -Filter "*corrupt*" -ErrorAction SilentlyContinue)
if ($aside.Count -gt 0) { Fail "the new version set runs.json aside as damaged: $($aside.Name -join ', ')" }
Write-Host "Config edit kept; $(($kept | ForEach-Object { Split-Path -Leaf $_ }) -join ', ') unchanged."

Write-Host "== uninstall (REMOVEDATA=1)"
Uninstall-Msi $NewMsi (Join-Path $here "msi-upgrade-uninstall.log") @("REMOVEDATA=1") -Ours

if ($refused) {
    # The old version in a program folder of its own (0.1.0 / 0.2.0 let you choose one): stopped
    # at the other launch condition, also with its data folder set aside.
    Write-Host "== $oldVersion in a program folder of its own"
    # No space in it: msiexec reads a quoted value ending in \ its own way.
    $ownFolder = "C:\BopOld-$([guid]::NewGuid().ToString('N').Substring(0, 8))\"
    Install-Msi $OldMsi (Join-Path $here "msi-upgrade-old-own-folder.log") @("INSTALLFOLDER=$ownFolder")
    if (-not (Test-Path -LiteralPath (Join-Path $ownFolder "blue-onyx-prism-service.exe"))) { Fail "the old version did not install into $ownFolder" }
    Stop-TheService "the old version in its own folder"
    $aside = "$DataDir.aside"
    Rename-Item -LiteralPath $DataDir -NewName (Split-Path -Leaf $aside)
    Assert-Refused "upgrade over $oldVersion in $ownFolder (its data folder set aside): refused before any change" (Join-Path $here "msi-upgrade-refused-own-folder.log") "$Stopped in $ownFolder"
    if (-not (Test-Path -LiteralPath (Join-Path $ownFolder "blue-onyx-prism-service.exe"))) { Fail "the refused upgrade changed $ownFolder" }
    # Back in place before the old version's uninstall, which deletes it, as it expects.
    Rename-Item -LiteralPath $aside -NewName (Split-Path -Leaf $DataDir)
    Uninstall-Msi $OldMsi (Join-Path $here "msi-upgrade-old-own-folder-uninstall.log")
    foreach ($leftover in @($DataDir, $aside, $ownFolder)) {
        if (Test-Path -LiteralPath $leftover) { & cmd.exe /d /c rd /s /q "$leftover" }
    }
    Write-Host "The old version in its own folder stopped the upgrade; uninstalled."
}

if ($ThisMsi) {
<<<<<<< HEAD
    # An install of this build (version $oldVersion too, with the DataFolderRule marker) upgrades
    # to the next build: without the marker the launch condition would take it for 0.2.0.
=======
    # An install of this build (version 0.2.0 or earlier, with the DataFolderRule marker) upgrades
    # to the next build: without the marker the launch condition would stop it as it stops 0.2.0.
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
    Write-Host "== this build ($ThisMsi) upgraded to the next ($NewMsi)"
    $ThisMsi = (Resolve-Path $ThisMsi).Path
    Install-Msi $ThisMsi (Join-Path $here "msi-upgrade-this.log")
    $rule = (Get-ItemProperty -Path "HKLM:\SOFTWARE\BlueOnyxPrism" -Name DataFolderRule -ErrorAction SilentlyContinue).DataFolderRule
    if ($rule -ne 1) { Fail "this build wrote no DataFolderRule = 1 (found '$rule')" }
    if (-not (Test-Path -LiteralPath $DataDir)) { Fail "this build made no $DataDir" }
    $log = Join-Path $here "msi-upgrade-this-to-next.log"
    Install-Msi $NewMsi $log
    foreach ($m in @(Select-String -LiteralPath $log -Pattern 'PROPERTY CHANGE: Adding (BOP_OLD_RELEASE|BOP_OLD_DATADIR|BOP_RULE_MARKER) property')) {
        Write-Host "  $($m.Line.Trim())"
    }
    foreach ($name in "BOP_OLD_RELEASE", "BOP_OLD_DATADIR", "BOP_RULE_MARKER") {
        if (-not (Select-String -LiteralPath $log -Pattern "PROPERTY CHANGE: Adding $name property" -Quiet)) { Fail "the upgrade from this build did not find $name (the case it tests did not happen)" }
    }
    $products = @(Get-Products)
    if ($products.Count -ne 1 -or $products[0].DisplayVersion -eq $oldVersion) {
        Fail "after the upgrade from this build the installed products are '$(($products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')', expected only the next build"
    }
    # This build's removal inside that upgrade runs its own wait (BopWaitServiceExitOnRemove); how
    # many wait lines the log holds (the new version's BopWaitServiceExit is one) says whether
    # Windows Installer logs that removal here. Printed, not asserted, until a CI log shows it.
    Write-Host "Stop-wait lines in $(Split-Path -Leaf $log): $(@(Select-String -LiteralPath $log -Pattern 'Blue Onyx Prism stop wait: \d+ process').Count)"
    Wait-Ready "after the upgrade from this build"
    Uninstall-Msi $NewMsi (Join-Path $here "msi-upgrade-this-uninstall.log") @("REMOVEDATA=1") -Ours
<<<<<<< HEAD
    Write-Host "This build upgraded to the next although both are numbered up to $oldVersion."
=======
    Write-Host "This build upgraded to the next although its version is not above 0.2.0."
>>>>>>> e47b48301b395d911373398c555f490a5fd4cba4
}
Write-Host "UPGRADE TEST PASSED ($(Split-Path -Leaf $OldMsi) -> $(Split-Path -Leaf $NewMsi))"
