#Requires -RunAsAdministrator
<#
    DIAGNOSTIC (S1d, draft PR never merged): uninstall and install the MSI again and again, the
    next install right after the uninstall returns, never waiting for the service's process here
    (the MSI's own wait, BopWaitServiceExitOnRemove, is the variable). -Variant without deletes that
    action's InstallExecuteSequence row from a copy of the MSI (same binaries). Each cycle records
    whether the service's process outlived msiexec /x (and its RemoveFiles action), measured with a
    handle held from before the uninstall. Commit statuses before each msiexec run say where a lost
    runner was.
#>
param(
    [Parameter(Mandatory)][string]$Msi,
    [Parameter(Mandatory)][ValidateSet('with', 'without')][string]$Variant,
    [Parameter(Mandatory)][string]$LogDir,
    [Parameter(Mandatory)][string]$Repo,
    [Parameter(Mandatory)][string]$Sha,
    [Parameter(Mandatory)][string]$Context,
    [int]$Minutes = 40,
    [int]$Port = 32168
)
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot '..\..\packaging\windows\bounded.ps1')
Enter-BopJob
$Service = 'BlueOnyxPrismService'
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
$csv = Join-Path $LogDir "stress-$Variant.csv"

function Post([string]$Text, [string]$State = 'pending') {
    $t = if ($Text.Length -gt 138) { $Text.Substring(0, 138) } else { $Text }
    Write-Host "status: $t"
    & gh api "repos/$Repo/statuses/$Sha" -f state=$State -f context=$Context -f description=$t 2>&1 | Out-Null
}

# A failure ends the status too (a lost runner leaves it pending).
trap { Post "$Variant failed: $($_.Exception.Message)" 'failure'; break }

# The MSI of this variant.
$work = Join-Path $LogDir "msi-$Variant.msi"
Copy-Item -LiteralPath $Msi -Destination $work -Force
# By InvokeMember: PowerShell 7 sees no methods on the Windows Installer COM objects.
function Invoke-Com($Object, [string]$Name, [object[]]$Arguments = @(), [switch]$Get) {
    $how = if ($Get) { [System.Reflection.BindingFlags]::GetProperty } else { [System.Reflection.BindingFlags]::InvokeMethod }
    $plain = [object[]]@($Arguments | ForEach-Object { if ($_ -is [psobject]) { $_.PSObject.BaseObject } else { $_ } })
    return $Object.GetType().InvokeMember($Name, $how, $null, $Object, $plain)
}
$installer = New-Object -ComObject WindowsInstaller.Installer
$db = Invoke-Com $installer 'OpenDatabase' @($work, 1)
if ($Variant -eq 'without') {
    $v = Invoke-Com $db 'OpenView' @("DELETE FROM ``InstallExecuteSequence`` WHERE ``Action``='BopWaitServiceExitOnRemove'")
    [void](Invoke-Com $v 'Execute'); [void](Invoke-Com $v 'Close'); [void](Invoke-Com $db 'Commit')
}
$v = Invoke-Com $db 'OpenView' @("SELECT ``Action``, ``Condition``, ``Sequence`` FROM ``InstallExecuteSequence``")
[void](Invoke-Com $v 'Execute')
$rows = @()
while ($r = Invoke-Com $v 'Fetch') {
    $action = Invoke-Com $r 'StringData' @(1) -Get
    if ($action -match 'BopWait|StopServices|RemoveFiles|InstallFiles|BopDataFolderRemove') { $rows += "$(Invoke-Com $r 'StringData' @(3) -Get) $action [$(Invoke-Com $r 'StringData' @(2) -Get)]" }
}
[void](Invoke-Com $v 'Close')
[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($v)
[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($db)
[void][System.Runtime.InteropServices.Marshal]::FinalReleaseComObject($installer)
[GC]::Collect(); [GC]::WaitForPendingFinalizers()
Write-Host "Sequence of $Variant`:"; $rows | Sort-Object { [int]($_ -split ' ')[0] } | ForEach-Object { Write-Host "  $_" }
# The action itself, not SetBopWaitServiceExitOnRemove (its property setter, which stays).
$hasWait = [bool]($rows -match '^\d+ BopWaitServiceExitOnRemove \[')
if ($hasWait -ne ($Variant -eq 'with')) { throw "variant $Variant, but BopWaitServiceExitOnRemove in the sequence: $hasWait" }

function Run-Msiexec([string]$What, [string[]]$MsiArgs, [string]$Log) {
    $r = Invoke-Bounded -What "msiexec $What" -File 'msiexec.exe' -Arguments $MsiArgs -Seconds 300 -Logs @($Log)
    if ($r.TimedOut) { throw "msiexec $What hung" }
    if ($r.ExitCode -ne 0 -and $r.ExitCode -ne 3010) { Show-FileTail $Log 60; throw "msiexec $What exited $($r.ExitCode)" }
}
function Wait-Running([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Service $Service -ErrorAction SilentlyContinue).Status -ne 'Running' -and (Get-Date) -lt $deadline) { Start-Sleep -Milliseconds 250 }
    return (Get-Service $Service -ErrorAction SilentlyContinue).Status -eq 'Running'
}
function Wait-Ready([int]$Seconds) {
    $deadline = (Get-Date).AddSeconds($Seconds)
    while ((Get-Date) -lt $deadline) {
        try { if ([int](Invoke-WebRequest -Uri "http://127.0.0.1:$Port/v1/status" -UseBasicParsing -TimeoutSec 5).StatusCode -eq 200) { return $true } } catch { }
        Start-Sleep -Seconds 1
    }
    return $false
}
# The second-resolution time of "Action start hh:mm:ss: RemoveFiles." in a verbose log, as a date.
function Get-ActionTime([string]$Log, [string]$Action, [datetime]$Day) {
    $m = Select-String -LiteralPath $Log -Pattern "Action start (\d\d):(\d\d):(\d\d): $Action\." | Select-Object -First 1
    if (-not $m) { return $null }
    $g = $m.Matches[0].Groups
    return $Day.Date.AddHours([int]$g[1].Value).AddMinutes([int]$g[2].Value).AddSeconds([int]$g[3].Value)
}

Post "$Variant first install"
Run-Msiexec '/i (first)' @('/i', $work, '/qn', '/norestart', '/l*v', (Join-Path $LogDir 'stress-i-0.log'), "PORT=$Port") (Join-Path $LogDir 'stress-i-0.log')
if (-not (Wait-Running 60)) { throw 'not Running after the first install' }
if (-not (Wait-Ready 480)) { throw 'not ready after the first install' }
Set-Content -LiteralPath $csv -Value 'cycle,state_before_x,x_seconds,exit_vs_x_return_s,exit_after_removefiles,still_running_at_return,wait_line'
$stopAt = (Get-Date).AddMinutes($Minutes)
$cycle = 0
$outlived = 0
$afterRemove = 0
while ((Get-Date) -lt $stopAt) {
    $cycle++
    $state = if ($cycle % 2 -eq 0) { 'ready' } else { 'running' }
    $xlog = Join-Path $LogDir "stress-x-$cycle.log"
    $ilog = Join-Path $LogDir "stress-i-$cycle.log"
    $proc = Get-ServiceProcess $Service
    Post "$Variant c$cycle /x ($state) outlived=$outlived afterRF=$afterRemove"
    $t0 = Get-Date
    Run-Msiexec "/x c$cycle" @('/x', $work, '/qn', '/norestart', '/l*v', $xlog) $xlog
    $returned = Get-Date
    $stillAtReturn = $proc -and -not $proc.HasExited
    Post "$Variant c$cycle /i (svc proc alive at /x return: $stillAtReturn)"
    Run-Msiexec "/i c$cycle" @('/i', $work, '/qn', '/norestart', '/l*v', $ilog, "PORT=$Port") $ilog
    $exitVs = ''
    $afterRf = ''
    if ($proc) {
        if ($proc.WaitExit(60000)) {
            $exit = $proc.ExitTimeUtc.ToLocalTime()
            $exitVs = ($exit - $returned).TotalSeconds.ToString('0.000', [System.Globalization.CultureInfo]::InvariantCulture)
            $rf = Get-ActionTime $xlog 'RemoveFiles' $t0
            if ($rf) { $afterRf = [string]($exit -ge $rf.AddSeconds(1)) }
            if ($exit -gt $returned) { $outlived++ }
            if ($afterRf -eq 'True') { $afterRemove++ }
        } else { $exitVs = 'never' }
        $proc.Dispose()
    }
    $wait = @(Select-String -LiteralPath $xlog -Pattern 'Blue Onyx Prism stop wait: \d+ process.*' | Select-Object -First 1 | ForEach-Object { $_.Matches[0].Value -replace ',', ';' })
    Add-Content -LiteralPath $csv -Value "$cycle,$state,$((($returned - $t0).TotalSeconds).ToString('0.0', [System.Globalization.CultureInfo]::InvariantCulture)),$exitVs,$afterRf,$stillAtReturn,$($wait -join '')"
    Write-Host "cycle $cycle ($state): /x $((($returned - $t0).TotalSeconds).ToString('0.0')) s; process exit vs /x return: $exitVs s; after RemoveFiles: $afterRf; alive at return: $stillAtReturn; $($wait -join '')"
    if (-not (Wait-Running 90)) { throw "not Running after install $cycle" }
    if ($cycle % 2 -eq 1 -and -not (Wait-Ready 180)) { throw "not ready after install $cycle" }
    # Keep the disk: only the last 6 logs of each kind.
    Get-ChildItem -Path (Join-Path $LogDir 'stress-[xi]-*.log') | Sort-Object LastWriteTime -Descending | Select-Object -Skip 12 | Remove-Item -Force -ErrorAction SilentlyContinue
}
$summary = "$Variant $cycle cycles: process outlived /x return $outlived, outlived RemoveFiles $afterRemove"
Write-Host "::notice::$summary"
Get-Content -LiteralPath $csv | ForEach-Object { Write-Host $_ }
Post $summary 'success'
