#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Upgrade test for the MSI (CI only; modifies the machine). Installs the published OldMsi, seeds
    what a user has (a config edit, allow_remote_admin: true, a reviewed label file and its frame,
    a training runs.json) and upgrades to NewMsi. With 0.2.0 or earlier installed (its data
    folder inherits ProgramData's permissions, writable by every local account) the upgrade must
    stop at the MSI's launch condition, before any change: exit 1603, the message in the log, no
    InstallInitialize, the old service's process untouched, the data unchanged. The README's
    manual step ("Upgrading from 0.2.0 or earlier": stop the service, rename the folder to
    BlueOnyxPrism.old, install, type the config edit in again instead of copying the config, copy
    the dataset back, start the service) then makes it succeed. Either way it checks: the service
    runs the new exe, the web UI answers over HTTPS in setup mode and the plain port sends browsers
    there, it answers a detection, the config edit and the seeded files that came along are
    unchanged, and the Visual C++ runtime the new MSI ships is in the program folder. An upgrade
    from a later version (no manual step) also checks that the retired allow_remote_admin is no
    reason to refuse the config and that the API token was rotated once for it. Ends with an
    uninstall with REMOVEDATA=1. Called by packaging/upgrade-test.sh.
.PARAMETER OldMsi
    The published MSI to upgrade from.
.PARAMETER NewMsi
    The MSI to upgrade to (a higher version: an MSI of the same version is no upgrade).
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
. (Join-Path $PSScriptRoot "bounded.ps1")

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

function Install-Msi([string]$Msi, [string]$Log) {
    $script:Logs += $Log
    Write-Host "Installing $Msi ..."
    Invoke-Msiexec "/i $Msi" @("/i", $Msi, "/qn", "/norestart", "/l*v", $Log, "PORT=$Port") $Log
    $deadline = (Get-Date).AddSeconds(60)
    while ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running" -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 2 }
    if ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running") { Fail "service not Running within 60 s after installing $Msi" }
}

function Get-ServicePid { return (Get-CimInstance Win32_Service -Filter "Name='$Service'" -OperationTimeoutSec 30).ProcessId }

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

$here = $LogDir
Install-Msi $OldMsi (Join-Path $here "msi-upgrade-old.log")
Write-Host "Installed: $((Get-Products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')"
Wait-Ready "on the old version"

Write-Host "== seed a user's data (the service stopped)"
Stop-Service $Service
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
    Write-Host "== upgrade to $NewMsi over $oldVersion and its data folder: refused before any change"
    $log = Join-Path $here "msi-upgrade-refused.log"
    $script:Logs += $log
    $r = Invoke-Bounded -What "msiexec /i $NewMsi (refused)" -File "msiexec.exe" -Arguments @("/i", $NewMsi, "/qn", "/norestart", "/l*v", $log, "PORT=$Port") -Seconds $MsiexecSeconds -Logs @($log)
    if ($r.TimedOut) { Fail "msiexec /i $NewMsi did not finish within $MsiexecSeconds s (killed)" }
    if ([int]$r.ExitCode -ne 1603) { Fail "msiexec /i $NewMsi exited with $($r.ExitCode) $(Get-MsiexecMeaning ([int]$r.ExitCode)), expected 1603: the old version and its data folder must stop the upgrade" }
    $hit = @(Select-String -LiteralPath $log -SimpleMatch "Blue Onyx Prism setup stopped: version 0.2.0 or earlier is installed")
    if ($hit.Count -eq 0) { Fail "the refused upgrade's log has no 'Blue Onyx Prism setup stopped: version 0.2.0 or earlier is installed' line (the launch condition)" }
    Write-Host "Refused (1603): $($hit[0].Line.Trim())"
    # Stopped at LaunchConditions: the transaction (InstallInitialize, the old version's removal)
    # never started, so nothing was rolled back.
    $started = @(Select-String -LiteralPath $log -Pattern 'Action start [\d:]+: (InstallInitialize|RemoveExistingProducts|StopServices)\.')
    if ($started.Count -gt 0) { Fail "the refused upgrade got to $($started[0].Line.Trim()): it must stop before any change" }
    $products = @(Get-Products)
    if ($products.Count -ne 1 -or $products[0].DisplayVersion -ne $oldVersion) {
        Fail "after the refused upgrade the installed products are '$(($products | ForEach-Object { "$($_.DisplayName) $($_.DisplayVersion)" }) -join ', ')', expected only the old $oldVersion"
    }
    if ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne "Running") { Fail "the old version's service is not Running after the refused upgrade" }
    if ((Get-ServicePid) -ne $oldPid) { Fail "the old version's service process changed ($oldPid -> $(Get-ServicePid)): the refused upgrade stopped it" }
    Wait-Ready "on the old version after the refused upgrade"
    if ((Get-TimeoutValue) -ne $TimeoutEdit) { Fail "the refused upgrade changed the config (request_timeout_secs is '$(Get-TimeoutValue)')" }
    foreach ($f in $Labels, $Frame, $Runs) {
        if (-not (Test-Path -LiteralPath $f) -or (Get-Sha $f) -ne $before[$f]) { Fail "the refused upgrade changed or removed $f" }
    }
    Write-Host "The old version $oldVersion is still installed and serving; the data is unchanged."

    Write-Host "== the README's manual step"
    Stop-Service $Service
    $old = "$DataDir.old"
    Rename-Item -LiteralPath $DataDir -NewName (Split-Path -Leaf $old)
    Install-Msi $NewMsi (Join-Path $here "msi-upgrade-new.log")
    Stop-Service $Service
    # Not the old config: the setting is typed into the new one, and only the dataset is copied.
    if ($null -eq (Get-TimeoutValue)) { Fail "the new $Config has no request_timeout_secs to set" }
    [System.IO.File]::WriteAllText($Config, [regex]::Replace((Get-Content -LiteralPath $Config -Raw), '"request_timeout_secs":\s*\d+', "`"request_timeout_secs`": $TimeoutEdit"))
    New-Item -ItemType Directory -Force -Path (Join-Path $DataDir "dataset") | Out-Null
    Copy-Item -Path (Join-Path $old "dataset\*") -Destination (Join-Path $DataDir "dataset") -Recurse -Force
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
# sent over plain HTTP was rotated once (marker), into the protected auth folder.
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
$log = Join-Path $here "msi-upgrade-uninstall.log"
$script:Logs += $log
Invoke-Msiexec "/x $NewMsi" @("/x", $NewMsi, "/qn", "/norestart", "/l*v", $log, "REMOVEDATA=1") $log
Write-Host "UPGRADE TEST PASSED ($(Split-Path -Leaf $OldMsi) -> $(Split-Path -Leaf $NewMsi))"
